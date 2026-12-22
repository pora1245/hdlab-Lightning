#![deny(warnings)]
//! OpenAI gateway. The offline deployment uses a byte-level mock model and
//! supervises separate CPU workers. No CUDA ownership in the HTTP process.
mod model;
mod request;
mod response;
pub mod vision;
use anyhow::{Context, Result, ensure};
use axum::{
    Json, Router,
    body::Bytes,
    extract::{DefaultBodyLimit, Query, Request as AxumRequest, State},
    http::{HeaderMap, HeaderName, HeaderValue, Method, StatusCode},
    middleware::{self, Next},
    response::{IntoResponse, Response},
    routing::{get, post},
};
use hdlab_core::{
    launch::Launch, planner::Profile, scheduler::ConfidenceThrottle, state::Namespace,
};
use hdlab_worker::{
    Admission, BatchStats, Checkpoint, Worker,
    profile::{QWEN_DRAFT_K, profile_kv},
    timetable,
};
use model::Model;
use request::Request;
use response::Generation;
use serde::Deserialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    collections::HashMap,
    path::Path,
    sync::{
        Arc, Mutex, RwLock, Weak,
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::Relaxed},
    },
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

pub const MOCK_MODEL: &str = "hdlab-mock";
type Key = [u8; 32];
fn hash(bytes: &[u8]) -> Key {
    Sha256::digest(bytes).into()
}
struct Entry {
    ns: Arc<Namespace>,
    checkpoint: Option<Arc<Checkpoint>>,
    pin: Option<Instant>,
    used: Instant,
}
struct Tenant {
    ns: Namespace,
    entries: HashMap<String, Entry>,
    // Only in-flight work and retained entries keep a scoped salt alive.
    scopes: HashMap<Key, Weak<Namespace>>,
}
#[derive(Clone)]
struct Owner {
    key: Key,
    scope: Option<Key>,
    ns: Arc<Namespace>,
}
impl Tenant {
    fn current(&self, owner: &Owner) -> bool {
        match owner.scope {
            None => self.ns == *owner.ns,
            Some(scope) => self
                .scopes
                .get(&scope)
                .is_some_and(|w| w.ptr_eq(&Arc::downgrade(&owner.ns))),
        }
    }
}
#[derive(Default)]
struct Metrics {
    waiting_queue_depth: AtomicUsize,
    active: AtomicU64,
    rows: AtomicU64,
    tokens: AtomicU64,
    ttft_us: AtomicU64,
    itl_us: AtomicU64,
    hits: AtomicU64,
    draft_accepted: AtomicU64,
    pressure: AtomicU64,
    faults: AtomicU64,
    finish: [AtomicU64; 5],
}
struct DraftControl {
    gate: hdlab_worker::DraftGate,
    pipe_restore: bool,
    throttle: ConfidenceThrottle,
    shadows: Vec<Arc<tokio::sync::Semaphore>>,
}
#[derive(Clone)]
struct ReplicaSnapshot {
    ready: bool,
    restarting: bool,
    generation: u64,
    last_ok_epoch_ms: u64,
    active: u32,
    free_ratio: f64,
    failure_reason: Option<String>,
    batch_stats: BatchStats,
}

impl ReplicaSnapshot {
    // Only atomic loads here. Exit probes and all IPC run outside the snapshot lock.
    fn sample(worker: &Worker, restarting: bool) -> Self {
        let ready = !restarting && worker.is_live();
        Self {
            ready,
            restarting,
            generation: worker.generation(),
            last_ok_epoch_ms: worker.last_ok_epoch_ms(),
            active: worker.active(),
            free_ratio: worker.free_ratio(),
            failure_reason: if restarting {
                Some("restarting".into())
            } else if !ready {
                Some("fenced or exited".into())
            } else {
                None
            },
            batch_stats: worker.batch_stats(),
        }
    }
}

struct Replica {
    worker: RwLock<Arc<Worker>>,
    snapshot: Mutex<ReplicaSnapshot>,
}

impl Replica {
    fn new(worker: Worker) -> Self {
        Self {
            snapshot: Mutex::new(ReplicaSnapshot::sample(&worker, false)),
            worker: RwLock::new(Arc::new(worker)),
        }
    }

    fn refresh(&self, worker: &Worker) -> ReplicaSnapshot {
        let mut snapshot = self.snapshot.lock().unwrap();
        // Old streams may release their lease after a replacement was installed.
        if snapshot.generation == worker.generation() {
            *snapshot = ReplicaSnapshot::sample(worker, snapshot.restarting);
        }
        snapshot.clone()
    }

    fn observe(&self) -> ReplicaSnapshot {
        if let Ok(worker) = self.worker.try_read() {
            worker.is_ready(); // Probe for process exit before sampling the live flag.
            self.refresh(&worker)
        } else {
            self.snapshot.lock().unwrap().clone()
        }
    }
}

struct Inner {
    tenants: Mutex<HashMap<Key, Tenant>>,
    // RPCs share a generation. Only supervision needs exclusive access.
    workers: Vec<Arc<Replica>>,
    supervising: Mutex<()>,
    draining: AtomicBool,
    model: Model,
    context: usize,
    public: bool,
    pm_enabled: bool,
    capabilities: Value,
    slots_per_worker: u32,
    start_epoch: u64,
    bounds: vision::Bounds,
    drafter: Option<DraftControl>,
    next: AtomicU64,
    req_seq: AtomicU64,
    metrics: Metrics,
    start: Instant,
    capacity: usize,
    preprocessing: tokio::sync::Semaphore,
}
#[derive(Clone)]
pub struct Gateway(Arc<Inner>);
struct ApiError(StatusCode, &'static str, String);
type ApiResult<T> = std::result::Result<T, ApiError>;
impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let kind = match self.0.as_u16() {
            401 => "authentication_error",
            429 => "rate_limit_error",
            503 => "server_error",
            _ => "invalid_request_error",
        };
        let mut resp = (
            self.0,
            Json(json!({"error":{"type":kind,"code":self.1,"message":self.2}})),
        )
            .into_response();
        if self.0 == StatusCode::TOO_MANY_REQUESTS {
            resp.headers_mut()
                .insert("retry-after", HeaderValue::from_static("1"));
        }
        resp
    }
}
fn bad(msg: impl ToString) -> ApiError {
    let m = msg.to_string();
    let code = if m.contains("context_length_exceeded") || m.contains("context exceeded") {
        "context_length_exceeded"
    } else if m.contains("unsupported modality") || m.contains("live image") {
        "unsupported_modality"
    } else {
        "invalid_request"
    };
    ApiError(StatusCode::BAD_REQUEST, code, m)
}
fn unavailable() -> ApiError {
    ApiError(
        StatusCode::SERVICE_UNAVAILABLE,
        "worker_unavailable",
        "worker unavailable".into(),
    )
}
fn pressure() -> ApiError {
    ApiError(
        StatusCode::TOO_MANY_REQUESTS,
        "capacity_exhausted",
        "capacity exhausted".into(),
    )
}
impl Gateway {
    pub fn mock(
        path: &Path,
        keys: &[&str],
        replicas: usize,
        slots: u32,
        bounds: vision::Bounds,
    ) -> Result<Self> {
        Self::configured(
            path,
            keys,
            replicas,
            slots,
            bounds,
            Launch::Mock(Default::default()),
            Model::mock()?,
        )
    }
    pub fn mock_with_profile(
        path: &Path,
        keys: &[&str],
        replicas: usize,
        profile: &Profile,
    ) -> Result<Self> {
        Self::from_launch(
            path,
            keys,
            replicas,
            Launch::Profile {
                profile: Box::new(profile.clone()),
                checkpoint: None,
            },
            None,
        )
    }
    pub fn from_launch(
        path: &Path,
        keys: &[&str],
        replicas: usize,
        launch: Launch,
        alias: Option<String>,
    ) -> Result<Self> {
        let mut model = match &launch {
            Launch::Profile {
                profile,
                checkpoint: Some(dir),
            } => Model::checkpoint(profile.model.clone(), dir)?,
            _ => Model::mock()?,
        };
        if let Some(alias) = alias {
            ensure!(!alias.trim().is_empty());
            model.name = alias;
        }
        let (slots, bounds) = if let Some(profile) = launch.profile() {
            profile.validate_build()?;
            ensure!(
                (profile.model == "qwen4-35b-a3b" && cfg!(feature = "model-qwen4-35b"))
                    || (profile.model == "qwen38-fn" && cfg!(feature = "model-qwen38-fn"))
                    || matches!(
                        profile.model.as_str(),
                        "muse-glimmer-1.5" | "muse_glimmer15" | "muse-glimmer-1.5-30b"
                    )
            );
            profile_kv(profile)?;
            (
                profile.n_active,
                vision::Bounds {
                    max_pixels: u64::from(profile.max_vision_pixels),
                    max_tiles: u64::from(profile.max_image_tiles),
                    ..Default::default()
                },
            )
        } else {
            (16, vision::Bounds::default())
        };
        Self::configured(path, keys, replicas, slots, bounds, launch, model)
    }
    fn configured(
        path: &Path,
        keys: &[&str],
        replicas: usize,
        slots: u32,
        bounds: vision::Bounds,
        launch: Launch,
        mut model: Model,
    ) -> Result<Self> {
        let profile = launch.profile();
        let public = keys.is_empty() && launch.live();
        let keys = if public { &[""][..] } else { keys };
        ensure!(!keys.is_empty() && (1..=16).contains(&replicas) && (1..=256).contains(&slots));
        let now = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos() as u64;
        let mut tenants = HashMap::new();
        for (i, key) in keys.iter().enumerate() {
            ensure!(public || !key.trim().is_empty());
            let digest = hash(key.as_bytes());
            let ns = Namespace {
                cache_salt: now.checked_add(i as u64 + 1).context("salt overflow")?,
                namespace_epoch: 1,
                nonce: now,
            };
            ensure!(
                tenants
                    .insert(
                        digest,
                        Tenant {
                            ns,
                            scopes: HashMap::new(),
                            entries: HashMap::new()
                        }
                    )
                    .is_none()
            );
        }
        let mut workers = Vec::new();
        let mut context = usize::MAX;
        for i in 0..replicas {
            let mut worker = Worker::spawn_launch(
                path,
                now + i as u64,
                profile.map_or(1, |p| p.tp as usize),
                slots,
                launch.clone(),
                profile.map(|p| p.watermarks).unwrap_or_default(),
            )?;
            if model.live {
                if i == 0 {
                    model.bind_width(worker.vocab() as usize)?;
                } else {
                    ensure!(
                        model.width == worker.vocab() as usize,
                        "inconsistent replica vocabularies"
                    );
                }
                if !model.valid_ids.is_empty() {
                    worker.set_cached_mask_shared(Arc::clone(&model.valid_ids))?;
                }
            }
            context = context.min(worker.context() as usize);
            workers.push(Arc::new(Replica::new(worker)));
        }
        Ok(Self(Arc::new(Inner {
            workers,
            supervising: Mutex::new(()),
            draining: AtomicBool::new(false),
            tenants: Mutex::new(tenants),
            next: AtomicU64::new(now + keys.len() as u64 + 1),
            req_seq: AtomicU64::new(1),
            capabilities: model_capabilities(&model, &launch),
            model,
            context,
            public,
            pm_enabled: profile.is_none_or(|p| p.n_pm > 0),
            slots_per_worker: slots,
            start_epoch: SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_secs(),
            bounds,
            drafter: profile
                .filter(|p| !launch.live() || p.dspark())
                .and_then(|p| {
                    p.throttle(if p.dspark() {
                        p.draft_max_k
                    } else {
                        QWEN_DRAFT_K
                    })
                    .map(|throttle| (p, throttle))
                })
                .map(|(p, throttle)| DraftControl {
                    gate: hdlab_worker::DraftGate::new(p),
                    pipe_restore: response::pipe_restore(
                        std::env::var("HDLAB_DRAFT_PIPE_RESTORE").ok().as_deref(),
                    ),
                    throttle,
                    shadows: (0..replicas)
                        .map(|_| {
                            Arc::new(tokio::sync::Semaphore::new(
                                throttle.limits.shadows as usize,
                            ))
                        })
                        .collect(),
                }),
            metrics: Metrics::default(),
            start: Instant::now(),
            capacity: slots as usize * replicas,
            preprocessing: tokio::sync::Semaphore::new(
                replicas * (slots + profile.map_or(1, |p| p.n_pm)) as usize,
            ),
        })))
    }
    pub fn router(self) -> Router {
        let max_mib = std::env::var("HDLAB_MAX_BODY_MIB")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(64)
            .clamp(1, 512);
        let state = self.clone();
        Router::new()
            .route("/v1/chat/completions", post(chat))
            .route("/v1/completions", post(completion))
            .route("/v1/models", get(models))
            .route("/v1/admin/kv/stats", get(stats))
            .route("/v1/admin/kv/pin", post(pin))
            .route("/v1/admin/kv/drop", post(drop_entry))
            .route("/v1/admin/kv/reset", post(reset))
            .route("/health", get(health))
            .route("/health/live", get(health_live))
            .route("/health/ready", get(health_ready))
            .route("/metrics", get(metrics))
            .layer(DefaultBodyLimit::max(max_mib << 20))
            .layer(middleware::from_fn_with_state(state, cors_and_request_id))
            .with_state(self)
    }
    fn auth(&self, headers: &HeaderMap) -> ApiResult<Owner> {
        let err = || {
            ApiError(
                StatusCode::UNAUTHORIZED,
                "invalid_api_key",
                "invalid bearer token".into(),
            )
        };
        let key = if self.0.public {
            hash(b"")
        } else {
            let token = headers
                .get("authorization")
                .and_then(|h| h.to_str().ok())
                .and_then(|s| s.strip_prefix("Bearer "))
                .ok_or_else(err)?;
            hash(token.as_bytes())
        };
        let ns = self.0.tenants.lock().unwrap().get(&key).ok_or_else(err)?.ns;
        Ok(Owner {
            key,
            ns: Arc::new(ns),
            scope: None,
        })
    }
    fn scoped(&self, mut owner: Owner, salt: &str) -> ApiResult<Owner> {
        if salt.is_empty() || salt.len() > 4096 {
            return Err(bad("invalid cache_salt"));
        }
        let mut tenants = self.0.tenants.lock().unwrap();
        let t = tenants.get_mut(&owner.key).unwrap();
        if !t.current(&owner) {
            return Err(unavailable());
        }
        let key = hash(salt.as_bytes());
        if t.scopes.len() > self.0.capacity * 3 {
            t.scopes.retain(|_, w| w.strong_count() != 0);
        }
        let scope = t.scopes.entry(key).or_default();
        owner.ns = if let Some(ns) = scope.upgrade() {
            ns
        } else {
            let serial = self
                .0
                .next
                .try_update(Relaxed, Relaxed, |x| x.checked_add(1))
                .map_err(|_| unavailable())?;
            let ns = Arc::new(Namespace {
                cache_salt: serial,
                nonce: serial,
                ..t.ns
            });
            *scope = Arc::downgrade(&ns);
            ns
        };
        owner.scope = Some(key);
        Ok(owner)
    }
    fn current(&self, owner: &Owner) -> bool {
        self.0
            .tenants
            .lock()
            .unwrap()
            .get(&owner.key)
            .is_some_and(|t| t.current(owner))
    }
    fn available(&self) -> bool {
        !self.0.draining.load(std::sync::atomic::Ordering::Acquire)
            && self.0.workers.iter().any(|w| w.observe().ready)
    }
    pub fn begin_drain(&self) {
        self.0
            .draining
            .store(true, std::sync::atomic::Ordering::Release);
    }
    /// A fenced generation is never reused. New requests can use the next
    /// sealed generation. Existing streams retain their original lease.
    pub fn supervise(&self) {
        // Heartbeats share stream zero. Coalesce concurrent monitors.
        let Ok(_monitor) = self.0.supervising.try_lock() else {
            return;
        };
        for w in &self.0.workers {
            if self.0.draining.load(std::sync::atomic::Ordering::Acquire) {
                return;
            }
            let worker = Arc::clone(&w.worker.read().unwrap());
            let generation = worker.generation();
            if worker.is_ready() && worker.ping().is_ok() {
                w.refresh(&worker);
                continue;
            }
            w.refresh(&worker);
            let Some(next) = generation.checked_add(self.0.workers.len() as u64) else {
                continue;
            };
            if w.worker.read().unwrap().generation() != generation {
                continue;
            }
            self.0.metrics.faults.fetch_add(1, Relaxed);
            // Fence and bootstrap outside the lock, including mask upload.
            if self.0.draining.load(std::sync::atomic::Ordering::Acquire) {
                return;
            }
            *w.snapshot.lock().unwrap() = ReplicaSnapshot::sample(&worker, true);
            match worker.replacement(next) {
                Ok(replacement) => {
                    let mut current = w.worker.write().unwrap();
                    *current = Arc::new(replacement);
                    *w.snapshot.lock().unwrap() = ReplicaSnapshot::sample(&current, false);
                }
                Err(_) => {
                    *w.snapshot.lock().unwrap() = ReplicaSnapshot::sample(&worker, false);
                }
            }
        }
    }
    fn evict_checkpoint(&self, generation: u64) {
        let mut tenants = self.0.tenants.lock().unwrap();
        let now = Instant::now();
        // Hits create aliases. Evict only if all references are idle,
        // unpinned catalog entries, using the most recent access of any alias.
        let mut groups = HashMap::new();
        for e in tenants.values().flat_map(|t| t.entries.values()) {
            if let Some(p) = &e.checkpoint
                && p.generation() == generation
            {
                let (remaining, used) = groups
                    .entry(Arc::as_ptr(p))
                    .or_insert((Arc::strong_count(p), e.used));
                if e.pin.is_none_or(|until| until <= now) {
                    *remaining -= 1;
                }
                *used = (*used).max(e.used);
            }
        }
        if let Some((ptr, _)) = groups
            .into_iter()
            .filter(|(_, (remaining, _))| *remaining == 0)
            .min_by_key(|(_, (_, used))| *used)
        {
            for e in tenants.values_mut().flat_map(|t| t.entries.values_mut()) {
                if e.checkpoint.as_ref().is_some_and(|p| Arc::as_ptr(p) == ptr) {
                    e.checkpoint = None;
                }
            }
        }
    }
    fn admit(
        &self,
        owner: Owner,
        r: request::Prepared,
        received: u64,
        req_start: Instant,
        cancel: &AtomicBool,
    ) -> ApiResult<Generation> {
        if self.0.draining.load(std::sync::atomic::Ordering::Acquire) {
            return Err(unavailable());
        }
        let id = self
            .0
            .next
            .try_update(Relaxed, Relaxed, |x| x.checked_add(1))
            .map_err(|_| unavailable())?;
        let index = r.affinity.as_ref().map_or(id, |s| {
            u64::from_le_bytes(hash(s.as_bytes())[..8].try_into().unwrap())
        }) as usize;
        let mut busy = false;

        for offset in 0..self.0.workers.len() {
            let i = index.wrapping_add(offset) % self.0.workers.len();
            let replica = &self.0.workers[i];
            let w = Arc::clone(&replica.worker.read().unwrap());
            if !w.is_ready() {
                replica.refresh(&w);
                continue;
            }
            let previous = {
                let mut tenants = self.0.tenants.lock().unwrap();
                let t = tenants.get_mut(&owner.key).unwrap();
                if !t.current(&owner) {
                    return Err(unavailable());
                }
                t.entries
                    .values_mut()
                    .filter(|e| {
                        e.checkpoint
                            .as_ref()
                            .is_some_and(|p| p.matches(&w, *owner.ns, &r.prompt))
                    })
                    .max_by_key(|e| e.checkpoint.as_ref().unwrap().len_tokens())
                    .and_then(|e| {
                        e.used = Instant::now();
                        e.checkpoint.clone()
                    })
            };
            let prefill_start = Instant::now();
            let result = w.begin_request_cancellable(
                id,
                *owner.ns,
                &r.prompt,
                previous,
                r.sampler.remaining_tokens,
                r.priority && self.0.pm_enabled,
                cancel,
                || {
                    self.evict_checkpoint(w.generation());
                },
            );
            replica.refresh(&w);
            match result {
                Ok(Some(admission)) => {
                    let prefill = prefill_start.elapsed();
                    timetable::record("gw_req_recv", received, admission.leased, 0, id, 1, "");
                    let lease = Generation::new(
                        self.clone(),
                        owner.clone(),
                        i,
                        w,
                        id,
                        r,
                        admission,
                        response::RequestTiming::new(req_start, prefill),
                    );
                    if !self.current(&owner) {
                        return Err(unavailable());
                    }
                    return Ok(lease);
                }
                Ok(None) => busy = true,
                Err(_) if cancel.load(Relaxed) => return Err(unavailable()),
                Err(_) => {
                    self.0.metrics.faults.fetch_add(1, Relaxed);
                }
            }
        }
        if busy {
            self.0.metrics.pressure.fetch_add(1, Relaxed);
            Err(pressure())
        } else {
            Err(unavailable())
        }
    }
}
async fn chat(State(g): State<Gateway>, h: HeaderMap, body: Bytes) -> ApiResult<Response> {
    inference(g, h, body, true).await
}
async fn completion(State(g): State<Gateway>, h: HeaderMap, body: Bytes) -> ApiResult<Response> {
    inference(g, h, body, false).await
}
async fn inference(g: Gateway, h: HeaderMap, body: Bytes, chat: bool) -> ApiResult<Response> {
    let req_start = Instant::now();
    let owner = g.auth(&h)?;
    let r: Request = serde_json::from_slice(&body).map_err(bad)?;
    let received = timetable::now();
    if r.model != g.0.model.name {
        return Err(ApiError(
            StatusCode::NOT_FOUND,
            "model_not_found",
            format!("unknown model: {}", r.model),
        ));
    }
    let owner = match r.cache_salt.as_deref() {
        Some(salt) => g.scoped(owner, salt)?,
        None => owner,
    };
    struct CancelAdmission(Arc<AtomicBool>);
    impl Drop for CancelAdmission {
        fn drop(&mut self) {
            self.0.store(true, std::sync::atomic::Ordering::Release);
        }
    }
    struct Waiting {
        gateway: Gateway,
    }
    impl Drop for Waiting {
        fn drop(&mut self) {
            self.gateway
                .0
                .metrics
                .waiting_queue_depth
                .fetch_sub(1, Relaxed);
        }
    }
    let cancel = Arc::new(AtomicBool::new(false));
    let _guard = CancelAdmission(cancel.clone());
    g.0.metrics.waiting_queue_depth.fetch_add(1, Relaxed);
    let waiting = Waiting { gateway: g.clone() };
    let job = tokio::task::spawn_blocking(move || {
        let _waiting = waiting;
        let permit = g.0.preprocessing.try_acquire().map_err(|_| {
            g.0.metrics.pressure.fetch_add(1, Relaxed);
            pressure()
        })?;
        let prepared =
            request::prepare(r, chat, &g.0.model, g.0.bounds, g.0.context).map_err(bad)?;
        drop(permit);
        g.admit(owner, prepared, received, req_start, &cancel)
    })
    .await
    .map_err(|_| unavailable())??;
    job.respond().await
}
async fn cors_and_request_id(State(g): State<Gateway>, req: AxumRequest, next: Next) -> Response {
    let req_id = req
        .headers()
        .get("x-request-id")
        .and_then(|v| v.to_str().ok())
        .filter(|s| !s.is_empty() && s.len() <= 128)
        .map(str::to_owned)
        .unwrap_or_else(|| {
            let seq = g.0.req_seq.fetch_add(1, Relaxed);
            format!("req_{:x}_{:x}", g.0.start_epoch, seq)
        });
    let mut resp = if req.method() == Method::OPTIONS {
        StatusCode::NO_CONTENT.into_response()
    } else {
        next.run(req).await
    };
    let headers = resp.headers_mut();
    headers.insert(
        HeaderName::from_static("access-control-allow-origin"),
        HeaderValue::from_static("*"),
    );
    headers.insert(
        HeaderName::from_static("access-control-allow-methods"),
        HeaderValue::from_static("GET, POST, OPTIONS"),
    );
    headers.insert(
        HeaderName::from_static("access-control-allow-headers"),
        HeaderValue::from_static("authorization, content-type, x-request-id"),
    );
    headers.insert(
        HeaderName::from_static("access-control-expose-headers"),
        HeaderValue::from_static("x-request-id, retry-after"),
    );
    if let Ok(val) = HeaderValue::from_str(&req_id) {
        headers.insert(HeaderName::from_static("x-request-id"), val);
    }
    resp
}
fn model_capabilities(m: &Model, launch: &Launch) -> Value {
    let vision_enabled =
        launch.profile().is_some_and(|p| p.vision) && cfg!(feature = "capability-vision");
    let reasoning = m.supports_chat() && m.thinking_template;
    json!({
        "vision": !m.live && vision_enabled,
        "tools": m.supports_chat(),
        "reasoning": reasoning,
        "reasoning_efforts": if reasoning { m.reasoning_efforts.as_slice() } else { &[] },
        "structured_outputs": true,
        "prefix_cache": launch.supports_checkpoint_offload()
    })
}

#[test]
fn template_capabilities_match_chat_requests() -> Result<()> {
    use hdlab_core::grammar::Vocabulary;

    let bytes = Vocabulary::byte_level()?
        .tokenizer
        .to_string(false)
        .unwrap();
    let mock = Launch::Mock(Default::default());
    let chatml = "<|im_start|>user<|im_end|>";
    let thinking_chatml = "<|im_start|>user<|im_end|>{% if enable_thinking %}<think>{% endif %}";
    let muse = concat!(
        "<|start|>system<|message|>Reasoning strength: ",
        r#"{% if reasoning_effort == "xhigh" %}512{% elif reasoning_effort == 'low' %}8"#,
        "{% elif reasoning_effort == 'high' %}256{% elif reasoning_effort == 'medium' %}32{% endif %}",
        "<|eot|><|start|>assistant<|channel|>analysis"
    );
    let unsupported = "{% if reasoning_effort == 'low' %}<think>{% endif %}";
    for (template, tools, reasoning, efforts) in [
        (thinking_chatml, true, true, json!([])),
        (muse, true, true, json!(["low", "medium", "high", "xhigh"])),
        (chatml, true, false, json!([])),
        ("{{ message.content }}", false, false, json!([])),
        (unsupported, false, false, json!([])),
    ] {
        let config = json!({"chat_template": template});
        let model = Model::from_bytes("public-alias".into(), bytes.as_bytes(), &config)?;
        let caps = model_capabilities(&model, &mock);
        assert_eq!(caps["tools"], tools, "{template}");
        assert_eq!(caps["reasoning"], reasoning, "{template}");
        assert_eq!(caps["reasoning_efforts"], efforts, "{template}");

        let req = serde_json::from_value(json!({
            "messages": [{"role":"user","content":"hello"}],
            "tools": [{"type":"function","function":{"name":"f","parameters":{"type":"object"}}}],
            "reasoning_effort":"high"
        }))?;
        let prepared = request::prepare(req, true, &model, vision::Bounds::default(), 4096);
        assert_eq!(prepared.is_ok(), tools, "{template}");
        if let Ok(prepared) = prepared {
            assert!(prepared.auto_tools);
            assert_eq!(prepared.thinking_enabled, reasoning, "{template}");
        }
    }
    Ok(())
}

async fn models(State(g): State<Gateway>, h: HeaderMap) -> ApiResult<Json<Value>> {
    g.auth(&h)?;
    let data = if g.available() {
        vec![json!({
            "id": g.0.model.name,
            "object": "model",
            "created": g.0.start_epoch,
            "owned_by": "hdlab",
            "max_model_len": g.0.context,
            "max_concurrency": g.0.capacity,
            "capabilities": g.0.capabilities
        })]
    } else {
        vec![]
    };
    Ok(Json(json!({"object":"list","data":data})))
}
fn health_payload(g: &Gateway) -> (bool, Value) {
    let mut ready = false;
    let mut last_ok = 0;
    let mut total_active = 0usize;
    let mut total_free = 0usize;
    let mut kv_sum = 0.0f64;
    let mut kv_cnt = 0usize;
    let replicas: Vec<_> =
        g.0.workers
            .iter()
            .map(|worker| {
                let worker = worker.observe();
                if worker.restarting {
                    return json!({"ready":false,"failure_reason":worker.failure_reason});
                }
                last_ok = last_ok.max(worker.last_ok_epoch_ms);
                let ok = worker.ready;
                let active = worker.active as usize;
                let max_slots = g.0.slots_per_worker as usize;
                let free_slots = if ok {
                    max_slots.saturating_sub(active)
                } else {
                    0
                };
                total_free += free_slots;
                let kv_free = worker.free_ratio;
                ready |= ok;
                total_active += active;
                if ok {
                    kv_sum += kv_free;
                    kv_cnt += 1;
                }
                json!({
                    "generation": worker.generation,
                    "last_ok_epoch_ms": worker.last_ok_epoch_ms,
                    "ready": ok,
                    "active_requests": active,
                    "free_slots": free_slots,
                    "max_slots": max_slots,
                    "kv_free_ratio": kv_free,
                    "failure_reason": worker.failure_reason
                })
            })
            .collect();
    ready &= !g.0.draining.load(std::sync::atomic::Ordering::Acquire);
    let free_slots = total_free;
    let kv_free_ratio = if kv_cnt > 0 {
        kv_sum / kv_cnt as f64
    } else {
        0.0
    };
    (
        ready,
        json!({
            "ready": ready,
            "max_slots": g.0.capacity,
            "active_requests": total_active,
            "free_slots": free_slots,
            "queue_depth": g.0.metrics.waiting_queue_depth.load(Relaxed),
            "last_ok_epoch_ms": last_ok,
            "kv_free_ratio": kv_free_ratio,
            "uptime_seconds": g.0.start.elapsed().as_secs(),
            "replicas": replicas
        }),
    )
}
async fn health(State(g): State<Gateway>) -> Json<Value> {
    Json(health_payload(&g).1)
}
async fn health_live() -> Json<Value> {
    Json(json!({"live": true}))
}
async fn health_ready(State(g): State<Gateway>) -> Response {
    let (ready, body) = health_payload(&g);
    let status = if ready {
        StatusCode::OK
    } else {
        StatusCode::SERVICE_UNAVAILABLE
    };
    (status, Json(body)).into_response()
}
async fn metrics(State(g): State<Gateway>) -> String {
    let m = &g.0.metrics;
    let tokens = m.tokens.load(Relaxed);
    let mut result = format!(
        "hdlab_queue_depth {}\nhdlab_admitted_rows_total {}\nhdlab_tokens_total {tokens}\nhdlab_tokens_per_second {}\nhdlab_ttft_us_sum {}\nhdlab_itl_us_sum {}\nhdlab_cache_hits_total {}\nhdlab_pressure_total {}\nhdlab_faults_total {}\nhdlab_dma_bytes_total 0\nhdlab_draft_accepted_total {}\n",
        m.waiting_queue_depth.load(Relaxed),
        m.rows.load(Relaxed),
        tokens as f64 / g.0.start.elapsed().as_secs_f64().max(0.001),
        m.ttft_us.load(Relaxed),
        m.itl_us.load(Relaxed),
        m.hits.load(Relaxed),
        m.pressure.load(Relaxed),
        m.faults.load(Relaxed),
        m.draft_accepted.load(Relaxed)
    );
    let mut free_slots = 0usize;
    for (i, worker) in g.0.workers.iter().enumerate() {
        let worker = worker.observe();
        if worker.ready {
            free_slots += (g.0.slots_per_worker as usize).saturating_sub(worker.active as usize);
        }
        let stats = worker.batch_stats;
        result.push_str(&format!(
            "hdlab_kv_free_ratio{{replica=\"{i}\"}} {}\n",
            worker.free_ratio
        ));
        for (name, value) in [
            ("max_prefill_slots", stats.max_prefill_slots),
            ("max_prefill_rows", stats.max_prefill_rows),
            ("max_decode_slots", stats.max_decode_slots),
            ("max_decode_rows", stats.max_decode_rows),
            ("max_pm_first_decode_slots", stats.max_pm_decode_slots),
            ("decode_steps_total", stats.decode_steps),
            ("decode_collect_us_sum", stats.decode_collect_us),
            (
                "decode_collect_timeouts_total",
                stats.decode_collect_timeouts,
            ),
        ] {
            result.push_str(&format!("hdlab_{name}{{replica=\"{i}\"}} {value}\n"));
        }
    }
    result.push_str(&format!("hdlab_free_slots {free_slots}\n"));
    for (i, reason) in ["stop", "length", "tool_calls", "abort", "error"]
        .iter()
        .enumerate()
    {
        result.push_str(&format!(
            "hdlab_finish_total{{reason=\"{reason}\"}} {}\n",
            m.finish[i].load(Relaxed)
        ));
    }
    result
}
#[derive(Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct Admin {
    id: Option<String>,
    cache_salt: Option<String>,
    ttl_seconds: Option<u64>,
}
impl Admin {
    fn matches(&self, t: &Tenant, id: &str, e: &Entry) -> bool {
        self.id.as_ref().is_none_or(|wanted| wanted == id)
            && self.cache_salt.as_ref().is_none_or(|salt| {
                t.scopes
                    .get(&hash(salt.as_bytes()))
                    .is_some_and(|w| w.ptr_eq(&Arc::downgrade(&e.ns)))
            })
    }
}
async fn stats(
    State(g): State<Gateway>,
    h: HeaderMap,
    Query(query): Query<Admin>,
    b: Bytes,
) -> ApiResult<Json<Value>> {
    let o = g.auth(&h)?;
    let filter = if b.is_empty() || b == "null" {
        query
    } else {
        serde_json::from_slice(&b).map_err(bad)?
    };
    let lock = g.0.tenants.lock().unwrap();
    let t = &lock[&o.key];
    let mut ids = Vec::new();
    let mut pinned = 0;
    let now = Instant::now();
    for (id, e) in &t.entries {
        if filter.matches(t, id, e) {
            ids.push(id);
            pinned += usize::from(e.pin.is_some_and(|p| p > now));
        }
    }
    Ok(Json(
        json!({"namespace_epoch":t.ns.namespace_epoch,"entries":ids.len(),"pinned":pinned,"ids":ids}),
    ))
}
async fn pin(State(g): State<Gateway>, h: HeaderMap, b: Bytes) -> ApiResult<Json<Value>> {
    let o = g.auth(&h)?;
    let a: Admin = serde_json::from_slice(&b).map_err(bad)?;
    let ttl = a.ttl_seconds.unwrap_or(60);
    if !(1..=3600).contains(&ttl) || (a.id.is_none() && a.cache_salt.is_none()) {
        return Err(bad("expected id or cache_salt and valid TTL"));
    }
    let mut tenants = g.0.tenants.lock().unwrap();
    let t = tenants.get_mut(&o.key).unwrap();
    let now = Instant::now();
    let mut ids = Vec::new();
    let mut pinned = 0;
    for (id, e) in &t.entries {
        let selected = a.matches(t, id, e);
        pinned += usize::from(selected || e.pin.is_some_and(|until| until > now));
        if selected {
            ids.push(id.clone());
        }
    }
    if ids.is_empty() {
        return Err(ApiError(
            StatusCode::NOT_FOUND,
            "not_found",
            "unknown entry".into(),
        ));
    }
    if pinned > g.0.capacity {
        return Err(pressure());
    }
    for id in &ids {
        t.entries.get_mut(id).unwrap().pin = Some(now + Duration::from_secs(ttl));
    }
    Ok(Json(json!({"pinned":true,"count":ids.len()})))
}
async fn drop_entry(State(g): State<Gateway>, h: HeaderMap, b: Bytes) -> ApiResult<Json<Value>> {
    revoke(&g, &h, &b, false)
}
fn revoke(g: &Gateway, h: &HeaderMap, b: &[u8], tombstone: bool) -> ApiResult<Json<Value>> {
    let o = g.auth(h)?;
    let a: Admin = if b.is_empty() {
        Admin::default()
    } else {
        serde_json::from_slice(b).map_err(bad)?
    };
    let mut lock = g.0.tenants.lock().unwrap();
    let t = lock.get_mut(&o.key).unwrap();
    let before = t.entries.len();
    if let Some(id) = &a.id {
        let e = t
            .entries
            .get(id)
            .filter(|e| a.matches(t, id, e))
            .ok_or_else(|| ApiError(StatusCode::NOT_FOUND, "not_found", "unknown entry".into()))?;
        t.scopes.retain(|_, w| !w.ptr_eq(&Arc::downgrade(&e.ns)));
        t.ns.namespace_epoch =
            t.ns.namespace_epoch
                .checked_add(1)
                .ok_or_else(unavailable)?;
        t.entries.remove(id);
    } else if let Some(salt) = &a.cache_salt {
        if let Some(ns) = t
            .scopes
            .remove(&hash(salt.as_bytes()))
            .and_then(|w| w.upgrade())
        {
            t.entries.retain(|_, e| !Arc::ptr_eq(&ns, &e.ns));
        }
    } else if tombstone
        && (b.is_empty() || serde_json::from_slice::<Value>(b).map_err(bad)? == json!({}))
    {
        reset_tenant(t)?;
    } else {
        return Err(bad("expected id or cache_salt"));
    }
    Ok(Json(
        json!({"tombstoned":true,"dropped":true,"count":before - t.entries.len(),"namespace_epoch":t.ns.namespace_epoch}),
    ))
}
fn reset_tenant(t: &mut Tenant) -> ApiResult<()> {
    t.ns.namespace_epoch =
        t.ns.namespace_epoch
            .checked_add(1)
            .ok_or_else(unavailable)?;
    t.scopes.clear();
    t.entries.clear();
    Ok(())
}
async fn reset(State(g): State<Gateway>, h: HeaderMap, b: Bytes) -> ApiResult<Json<Value>> {
    if b.is_empty() {
        let o = g.auth(&h)?;
        let mut lock = g.0.tenants.lock().unwrap();
        let t = lock.get_mut(&o.key).unwrap();
        reset_tenant(t)?;
        return Ok(Json(json!({"namespace_epoch":t.ns.namespace_epoch})));
    }
    revoke(&g, &h, &b, true)
}
