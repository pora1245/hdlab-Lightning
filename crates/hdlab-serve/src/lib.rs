#![deny(warnings)]
//! OpenAI gateway. The offline deployment uses a byte-level mock model and
//! supervises separate CPU workers. No CUDA ownership in the HTTP process.
mod deepseek;
pub mod lora;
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
    launch::{Launch, PrefixCacheMode},
    planner::Profile,
    scheduler::ConfidenceThrottle,
    state::Namespace,
};
use hdlab_worker::{
    Admission, BatchStats, Checkpoint, HostMemoryStatus, Worker,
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
    vram_ref: Option<(u64, u64)>,
    cut_ref: Option<(u64, u64)>,
    ns: Arc<Namespace>,
    checkpoint: Option<Arc<Checkpoint>>,
    pin: Option<Instant>,
    used: Instant,
}
struct Tenant {
    ns: Namespace,
    entries: HashMap<String, Entry>,
    // Only in-flight work and retained entries keep a scoped salt alive.
    scopes: HashMap<Key, (Option<Key>, Weak<Namespace>)>,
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
                .is_some_and(|(_, w)| w.ptr_eq(&Arc::downgrade(&owner.ns))),
        }
    }
}
const DEFAULT_CHECKPOINT_IDLE_TTL_SECS: u64 = 300;
const DEFAULT_CHECKPOINT_ANCESTOR_TTL_SECS: u64 = 60;
const DEFAULT_CHECKPOINT_PRESSURE_MIN_FREE_MIB: u64 = 16384;
const DEFAULT_CHECKPOINT_PRESSURE_MIN_FREE_PCT: u64 = 15;

#[derive(Clone, Copy, Debug)]
struct CheckpointReclaimPolicy {
    idle_ttl: Option<Duration>,
    ancestor_ttl: Option<Duration>,
    pressure_min_free_bytes: u64,
    pressure_min_free_pct: u64,
}

impl CheckpointReclaimPolicy {
    fn from_env(profile: Option<&Profile>, live: bool) -> Self {
        let env_u64 = |name: &str| -> Option<u64> {
            let raw = std::env::var(name).ok()?;
            match raw.trim().parse::<u64>() {
                Ok(v) => Some(v),
                Err(_) => {
                    eprintln!("hdlab-serve: ignoring invalid {name}={raw:?}");
                    None
                }
            }
        };
        let to_ttl = |secs: u64| -> Option<Duration> {
            if secs == 0 {
                None
            } else {
                Some(Duration::from_secs(secs))
            }
        };
        let idle_secs = env_u64("HDLAB_CHECKPOINT_IDLE_TTL_SECS")
            .or_else(|| profile.and_then(|p| p.checkpoint_idle_ttl_secs))
            .unwrap_or(DEFAULT_CHECKPOINT_IDLE_TTL_SECS);
        let ancestor_secs = env_u64("HDLAB_CHECKPOINT_ANCESTOR_TTL_SECS")
            .or_else(|| profile.and_then(|p| p.checkpoint_ancestor_ttl_secs))
            .unwrap_or(DEFAULT_CHECKPOINT_ANCESTOR_TTL_SECS);
        let min_free_mib = env_u64("HDLAB_CHECKPOINT_PRESSURE_MIN_FREE_MIB");
        let min_free_pct = env_u64("HDLAB_CHECKPOINT_PRESSURE_MIN_FREE_PCT");
        let pressure_min_free_bytes = min_free_mib
            .unwrap_or(if live {
                DEFAULT_CHECKPOINT_PRESSURE_MIN_FREE_MIB
            } else {
                0
            })
            .saturating_mul(1 << 20);
        let pressure_min_free_pct = min_free_pct
            .unwrap_or(if live {
                DEFAULT_CHECKPOINT_PRESSURE_MIN_FREE_PCT
            } else {
                0
            })
            .min(95);
        Self {
            idle_ttl: to_ttl(idle_secs),
            ancestor_ttl: to_ttl(ancestor_secs),
            pressure_min_free_bytes,
            pressure_min_free_pct,
        }
    }

    fn pressure_deficit(&self, status: HostMemoryStatus) -> u64 {
        self.shortfall(status, false)
    }

    fn is_recovered(&self, status: HostMemoryStatus) -> bool {
        self.shortfall(status, true) == 0
    }

    fn shortfall(&self, status: HostMemoryStatus, recovery: bool) -> u64 {
        if self.pressure_min_free_bytes == 0 && self.pressure_min_free_pct == 0 {
            return 0;
        }
        let mut deficit = 0;
        if let Some(avail) = status.host_available_bytes {
            let total = status.host_total_bytes.unwrap_or(0);
            let mut threshold = self
                .pressure_min_free_bytes
                .max(total.saturating_mul(self.pressure_min_free_pct) / 100);
            if recovery {
                let margin = (2u64 << 30).max(total.saturating_mul(2) / 100);
                threshold = threshold
                    .saturating_add(margin)
                    .min(status.host_total_bytes.unwrap_or(u64::MAX));
            }
            deficit = threshold.saturating_sub(avail);
        }
        if let (Some(avail), Some(limit)) =
            (status.cgroup_available_bytes, status.cgroup_limit_bytes)
            && limit > 0
        {
            let mut threshold = self
                .pressure_min_free_bytes
                .min(limit / 2)
                .max(limit.saturating_mul(self.pressure_min_free_pct) / 100);
            if recovery {
                let margin = (2u64 << 30)
                    .min(limit / 10)
                    .max(limit.saturating_mul(2) / 100);
                threshold = threshold.saturating_add(margin).min(limit);
            }
            deficit = deficit.max(threshold.saturating_sub(avail));
        }
        deficit
    }
}

fn is_linear_ancestor(
    cp: &Arc<Checkpoint>,
    groups: &HashMap<*const Checkpoint, (usize, Instant, Arc<Checkpoint>)>,
) -> bool {
    let mut maximal: Option<&Arc<Checkpoint>> = None;
    for (_, _, other) in groups.values() {
        if !Arc::ptr_eq(cp, other) && cp.is_strict_prefix_of(other) {
            if maximal.is_none_or(|m| other.len_tokens() > m.len_tokens()) {
                maximal = Some(other);
            }
        }
    }
    let Some(m) = maximal else {
        return false;
    };
    groups.values().all(|(_, _, other)| {
        Arc::ptr_eq(cp, other)
            || !cp.is_strict_prefix_of(other)
            || Arc::ptr_eq(other, m)
            || other.is_strict_prefix_of(m)
    })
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
    checkpoint_ttl_reclaims: AtomicU64,
    checkpoint_pressure_reclaims: AtomicU64,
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
    effective_free_ratio: f64,
    vram: hdlab_worker::VramStats,
    mode: PrefixCacheMode,
    failure_reason: Option<String>,
    batch_stats: BatchStats,
    checkpoint_stats: hdlab_worker::CheckpointStats,
}

impl ReplicaSnapshot {
    // Exit probes and all IPC run outside the snapshot lock.
    fn sample(worker: &Worker, restarting: bool) -> Self {
        let ready = !restarting && worker.is_live();
        Self {
            ready,
            restarting,
            generation: worker.generation(),
            last_ok_epoch_ms: worker.last_ok_epoch_ms(),
            active: worker.active(),
            free_ratio: worker.free_ratio(),
            effective_free_ratio: worker.effective_free_ratio(),
            vram: worker.vram_stats(),
            mode: worker.prefix_cache_mode(),
            failure_reason: if restarting {
                Some("restarting".into())
            } else if !ready {
                Some("fenced or exited".into())
            } else {
                None
            },
            batch_stats: worker.batch_stats(),
            checkpoint_stats: worker.checkpoint_stats(),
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
    loras: Vec<lora::Adapter>,
    slots_per_worker: u32,
    start_epoch: u64,
    bounds: vision::Bounds,
    drafter: Option<DraftControl>,
    next: AtomicU64,
    req_seq: AtomicU64,
    metrics: Metrics,
    start: Instant,
    capacity: usize,
    pressure_active: AtomicBool,
    reclaim_policy: CheckpointReclaimPolicy,
    preprocessing: tokio::sync::Semaphore,
    #[allow(dead_code)]
    queue_timeout: Duration,
    cors_origin: Option<HeaderValue>,
    max_pin_ttl_secs: u64,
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
fn vision_bounds(profile: &Profile) -> vision::Bounds {
    let mut bounds = vision::Bounds {
        max_pixels: u64::from(profile.max_vision_pixels),
        max_tiles: u64::from(profile.max_image_tiles),
        ..Default::default()
    };
    if profile.model == "qwen38-fn" && !hdlab_worker::profile::qwen38_vision(profile) {
        bounds.max_tiles = 0;
    }
    if profile.glimmer() {
        let defaults = vision::Bounds::default();
        if bounds.max_pixels == 0 {
            bounds.max_pixels = defaults.max_pixels;
        }
        // Match Glimmer's plan_vision even when only the sidecar path enables it.
        bounds.max_tiles = if !hdlab_worker::profile::glimmer_vision(profile) {
            0
        } else if bounds.max_tiles == 0 {
            defaults.max_tiles
        } else {
            bounds.max_tiles.min(defaults.max_tiles)
        };
    }
    bounds
}

#[cfg(all(test, feature = "capability-vision", any(target_os = "linux", windows)))]
#[test]
fn glimmer_sidecar_limits() -> Result<()> {
    // Isolate the environment override from concurrent gateway tests.
    if std::env::var_os("HDLAB_TEST_SIDECAR_LIMITS").is_none() {
        let status = std::process::Command::new(std::env::current_exe()?)
            .args(["--exact", "glimmer_sidecar_limits"])
            .env("HDLAB_TEST_SIDECAR_LIMITS", "1")
            .env("HDLAB_GLIMMER_VISION_DIR", "test-sidecar")
            .status()?;
        ensure!(status.success());
        return Ok(());
    }
    let mut profile = Profile::load(include_str!(
        "../../../configs/glimmer15_bf16_dflash2_tp1_e1.toml"
    ))?;
    for enabled in [false, true] {
        profile.vision = enabled;
        for (tiles, pixels, expected_tiles, expected_pixels) in [
            (0, 0, 4096, 16_777_216),
            (128, 0, 128, 16_777_216),
            (8192, 123456, 4096, 123456),
        ] {
            profile.max_image_tiles = tiles;
            profile.max_vision_pixels = pixels;
            profile.validate()?;
            let bounds = vision_bounds(&profile);
            assert_eq!(
                (bounds.max_tiles, bounds.max_pixels),
                (expected_tiles, expected_pixels)
            );
        }
    }
    Ok(())
}

impl Gateway {
    pub fn mock(
        path: &Path,
        keys: &[&str],
        replicas: usize,
        slots: u32,
        bounds: vision::Bounds,
    ) -> Result<Self> {
        Self::mock_with_mode(path, keys, replicas, slots, bounds, PrefixCacheMode::Vram)
    }
    pub fn mock_with_mode(
        path: &Path,
        keys: &[&str],
        replicas: usize,
        slots: u32,
        bounds: vision::Bounds,
        mode: PrefixCacheMode,
    ) -> Result<Self> {
        Self::configured(
            path,
            keys,
            replicas,
            slots,
            bounds,
            Launch::MockWithMode(Default::default(), mode),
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
                    || (profile.deepseek_v41() && cfg!(feature = "model-deepseek-v41-flash"))
                    || (profile.gemma4() && cfg!(feature = "model-gemma4"))
                    || (profile.model == "qwen38-fn" && cfg!(feature = "model-qwen38-fn"))
                    || matches!(
                        profile.model.as_str(),
                        "muse-glimmer-1.5" | "muse_glimmer15" | "muse-glimmer-1.5-30b"
                    )
            );
            profile_kv(profile)?;
            if profile.deepseek_v41() {
                model.bind_deepseek()?;
            }
            model.qwen38 = profile.model == "qwen38-fn";
            (profile.n_active, vision_bounds(profile))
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
        let loras = match std::env::var_os("HDLAB_LORA_REGISTRY") {
            None => Vec::new(),
            Some(spec) => {
                ensure!(
                    launch.live() && launch.profile().is_some_and(|p| p.model == "qwen38-fn"),
                    "LoRA requires live Qwen 3.8"
                );
                lora::registry(spec.to_str().context("invalid registry encoding")?)?
            }
        };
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
            if replicas > 1 {
                let total = worker.checkpoint_stats().budget_bytes;
                if total != u64::MAX {
                    let per = total / replicas as u64;
                    worker.set_checkpoint_budget(per);
                    eprintln!(
                        "hdlab-serve: per-replica checkpoint_budget_mib={} ({replicas} replicas)",
                        per >> 20
                    );
                }
            }
            context = context.min(worker.context() as usize);
            workers.push(Arc::new(Replica::new(worker)));
        }
        let mut capabilities = model_capabilities(&model, &launch);
        capabilities["loras"] = json!(&loras);
        if workers
            .iter()
            .all(|r| r.observe().mode == PrefixCacheMode::Off)
        {
            capabilities["prefix_cache"] = json!(false);
        }
        Ok(Self(Arc::new(Inner {
            workers,
            supervising: Mutex::new(()),
            draining: AtomicBool::new(false),
            tenants: Mutex::new(tenants),
            next: AtomicU64::new(now + keys.len() as u64 + 1),
            req_seq: AtomicU64::new(1),
            capabilities,
            loras,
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
            pressure_active: AtomicBool::new(false),
            reclaim_policy: CheckpointReclaimPolicy::from_env(profile, launch.live()),
            preprocessing: tokio::sync::Semaphore::new(
                replicas * (slots + profile.map_or(1, |p| p.n_pm)) as usize,
            ),
            queue_timeout: Duration::from_secs(
                std::env::var("HDLAB_QUEUE_TIMEOUT_SECS")
                    .ok()
                    .and_then(|v| v.trim().parse::<u64>().ok())
                    .map(|s| s.min(3600))
                    .unwrap_or(2),
            ),
            cors_origin: match std::env::var("HDLAB_CORS_ORIGIN") {
                Ok(raw) => {
                    let s = raw.trim();
                    if s.is_empty()
                        || s.eq_ignore_ascii_case("off")
                        || s.eq_ignore_ascii_case("none")
                    {
                        None
                    } else {
                        Some(HeaderValue::from_str(s).context("invalid HDLAB_CORS_ORIGIN")?)
                    }
                }
                Err(_) => Some(HeaderValue::from_static("*")),
            },
            max_pin_ttl_secs: std::env::var("HDLAB_MAX_PIN_TTL_SECS")
                .ok()
                .and_then(|v| v.trim().parse::<u64>().ok())
                .filter(|&v| v >= 1)
                .unwrap_or(3600),
        })))
    }
    pub fn router(self) -> Router {
        let max_mib = std::env::var("HDLAB_MAX_BODY_MIB")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(64)
            .clamp(1, 2048);
        let state = self.clone();
        Router::new()
            .route("/v1/chat/completions", post(chat))
            .route("/v1/completions", post(completion))
            .route("/v1/loras", get(list_loras))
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
    fn scoped(&self, mut owner: Owner, salt: Option<&str>, lora: Option<&str>) -> ApiResult<Owner> {
        let user_salt = salt.map(|s| hash(s.as_bytes()));
        let key = if let Some(adapter) = lora {
            // Invalid UTF-8 domain byte prevents collisions with any user salt.
            hash(
                &[
                    &[0xff][..],
                    adapter.as_bytes(),
                    &[0],
                    salt.unwrap_or_default().as_bytes(),
                ]
                .concat(),
            )
        } else if let Some(key) = user_salt {
            key
        } else {
            return Ok(owner);
        };
        let mut tenants = self.0.tenants.lock().unwrap();
        let t = tenants.get_mut(&owner.key).unwrap();
        if !t.current(&owner) {
            return Err(unavailable());
        }
        if t.scopes.len() > self.0.capacity * 3 {
            t.scopes.retain(|_, (_, w)| w.strong_count() != 0);
        }
        let (_, scope) = t
            .scopes
            .entry(key)
            .or_insert_with(|| (user_salt, Weak::new()));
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
            worker.vram_refresh_expired_pins();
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
                    let n = self.0.workers.len().max(1) as u64;
                    if n > 1 {
                        let total = replacement.checkpoint_stats().budget_bytes;
                        if total != u64::MAX {
                            let per = total / n;
                            replacement.set_checkpoint_budget(per);
                            eprintln!(
                                "hdlab-serve: per-replica checkpoint_budget_mib={} ({n} replicas)",
                                per >> 20
                            );
                        }
                    }
                    let mut current = w.worker.write().unwrap();
                    *current = Arc::new(replacement);
                    current.set_checkpoint_pressure_paused(self.0.pressure_active.load(Relaxed));
                    *w.snapshot.lock().unwrap() = ReplicaSnapshot::sample(&current, false);
                }
                Err(_) => {
                    *w.snapshot.lock().unwrap() = ReplicaSnapshot::sample(&worker, false);
                }
            }
        }
        if !self.0.draining.load(std::sync::atomic::Ordering::Acquire) {
            self.reclaim_checkpoints_at(Instant::now(), hdlab_worker::host_memory_status());
        }
    }
    /// Evaluate idle TTL, linear ancestor short TTL, and dynamic host/cgroup
    /// memory pressure, dropping eligible unpinned checkpoints and returning
    /// freed backing pages to the OS immediately.
    #[doc(hidden)]
    pub fn reclaim_checkpoints_at(&self, now: Instant, mem: HostMemoryStatus) -> (u64, u64) {
        self.reclaim_checkpoints_with(
            now,
            mem,
            self.0.reclaim_policy.idle_ttl,
            self.0.reclaim_policy.ancestor_ttl,
            self.0.reclaim_policy.pressure_min_free_bytes,
            self.0.reclaim_policy.pressure_min_free_pct,
        )
    }
    #[doc(hidden)]
    pub fn reclaim_checkpoints_with(
        &self,
        now: Instant,
        mem: HostMemoryStatus,
        idle_ttl: Option<Duration>,
        ancestor_ttl: Option<Duration>,
        pressure_min_free_bytes: u64,
        pressure_min_free_pct: u64,
    ) -> (u64, u64) {
        let policy = CheckpointReclaimPolicy {
            idle_ttl,
            ancestor_ttl,
            pressure_min_free_bytes,
            pressure_min_free_pct,
        };
        let deficit = policy.pressure_deficit(mem);
        if deficit > 0 {
            self.0.pressure_active.store(true, Relaxed);
        } else if policy.is_recovered(mem) {
            self.0.pressure_active.store(false, Relaxed);
        }
        let (ttl_reclaimed, pressure_reclaimed) = {
            let mut tenants = self.0.tenants.lock().unwrap();
            let mut groups: HashMap<*const Checkpoint, (usize, Instant, Arc<Checkpoint>)> =
                HashMap::new();
            // Fenced generations cannot restore or release backing in a live worker.
            let generations: Vec<_> = self
                .0
                .workers
                .iter()
                .map(|r| r.worker.read().unwrap().generation())
                .collect();
            for e in tenants.values_mut().flat_map(|t| t.entries.values_mut()) {
                if e.checkpoint
                    .as_ref()
                    .is_some_and(|p| !generations.contains(&p.generation()))
                {
                    e.checkpoint = None;
                }
                if let Some(p) = &e.checkpoint {
                    let ptr = Arc::as_ptr(p);
                    let base_count = Arc::strong_count(p);
                    let entry = groups
                        .entry(ptr)
                        .or_insert_with(|| (base_count, e.used, Arc::clone(p)));
                    if e.pin.is_none_or(|until| until <= now) {
                        entry.0 -= 1;
                    }
                    entry.1 = entry.1.max(e.used);
                }
            }
            let mut drop_ptrs: Vec<*const Checkpoint> = Vec::new();
            let eligible = groups.values().filter(|(remaining, _, _)| *remaining == 0);
            if deficit > 0 {
                let mut victims: Vec<_> = eligible.collect();
                victims
                    .sort_by_cached_key(|(_, used, cp)| (!is_linear_ancestor(cp, &groups), *used));
                let mut evicted_bytes = 0u64;
                for (_, _, cp) in victims {
                    drop_ptrs.push(Arc::as_ptr(cp));
                    evicted_bytes = evicted_bytes.saturating_add(cp.shm_bytes());
                    if evicted_bytes >= deficit {
                        break;
                    }
                }
            } else {
                for (_, last_used, cp) in eligible {
                    let idle = now.saturating_duration_since(*last_used);
                    if policy.idle_ttl.is_some_and(|ttl| idle >= ttl)
                        || (policy.ancestor_ttl.is_some_and(|ttl| idle >= ttl)
                            && is_linear_ancestor(cp, &groups))
                    {
                        drop_ptrs.push(Arc::as_ptr(cp));
                    }
                }
            }
            if !drop_ptrs.is_empty() {
                for e in tenants.values_mut().flat_map(|t| t.entries.values_mut()) {
                    if e.checkpoint
                        .as_ref()
                        .is_some_and(|p| drop_ptrs.contains(&Arc::as_ptr(p)))
                    {
                        e.checkpoint = None;
                    }
                }
            }
            let count = drop_ptrs.len() as u64;
            if deficit > 0 { (0, count) } else { (count, 0) }
        };
        if ttl_reclaimed > 0 {
            self.0
                .metrics
                .checkpoint_ttl_reclaims
                .fetch_add(ttl_reclaimed, Relaxed);
        }
        if pressure_reclaimed > 0 {
            self.0
                .metrics
                .checkpoint_pressure_reclaims
                .fetch_add(pressure_reclaimed, Relaxed);
        }
        for r in &self.0.workers {
            let worker = Arc::clone(&r.worker.read().unwrap());
            if worker.is_ready() {
                worker.set_checkpoint_pressure_paused(self.0.pressure_active.load(Relaxed));
                let freed = worker.reclaim_dead_checkpoints().unwrap_or_else(|e| {
                    eprintln!("hdlab-serve: checkpoint reclaim failed: {e}");
                    0
                });
                if ttl_reclaimed > 0 || pressure_reclaimed > 0 || freed > 0 {
                    r.refresh(&worker);
                }
            }
        }
        (ttl_reclaimed, pressure_reclaimed)
    }
    fn evict_checkpoint(&self, generation: u64, deficit: u64) -> bool {
        let mut tenants = self.0.tenants.lock().unwrap();
        let now = Instant::now();
        // Hits create aliases. Evict only if all references are idle,
        // unpinned catalog entries, using the most recent access of any alias.
        let mut groups: HashMap<*const Checkpoint, (usize, Instant, Arc<Checkpoint>)> =
            HashMap::new();
        for e in tenants.values().flat_map(|t| t.entries.values()) {
            if let Some(p) = &e.checkpoint
                && p.generation() == generation
            {
                let ptr = Arc::as_ptr(p);
                let base_count = Arc::strong_count(p);
                let entry = groups
                    .entry(ptr)
                    .or_insert_with(|| (base_count, e.used, Arc::clone(p)));
                if e.pin.is_none_or(|until| until <= now) {
                    entry.0 -= 1;
                }
                entry.1 = entry.1.max(e.used);
            }
        }
        // P1-1: never wipe the cache if even evicting every idle checkpoint cannot fit.
        if deficit > 0 {
            let evictable_bytes: u64 = groups
                .values()
                .filter(|(remaining, _, _)| *remaining == 0)
                .map(|(_, _, cp)| cp.shm_bytes())
                .fold(0u64, u64::saturating_add);
            if evictable_bytes < deficit {
                return false;
            }
        }
        // Prefer linear ancestors (all descendants lie on one chain) over tips or shared roots; break ties by LRU.
        let target = groups
            .iter()
            .filter(|(_, (remaining, _, _))| *remaining == 0)
            .min_by_key(|(_, (_, used, cp))| (!is_linear_ancestor(cp, &groups), *used))
            .map(|(ptr, _)| *ptr);
        if let Some(ptr) = target {
            for e in tenants.values_mut().flat_map(|t| t.entries.values_mut()) {
                if e.checkpoint.as_ref().is_some_and(|p| Arc::as_ptr(p) == ptr) {
                    e.checkpoint = None;
                }
            }
            true
        } else {
            false
        }
    }
    fn schedule_reclaim(&self) {
        let workers: Vec<Arc<Worker>> = self
            .0
            .workers
            .iter()
            .map(|r| Arc::clone(&r.worker.read().unwrap()))
            .collect();
        let run = move || {
            for w in workers {
                if w.is_ready() {
                    let _ = w.reclaim_dead_checkpoints();
                }
            }
        };
        if let Ok(handle) = tokio::runtime::Handle::try_current() {
            handle.spawn_blocking(run);
        } else {
            run();
        }
    }
    fn admit(
        &self,
        owner: Owner,
        mut r: request::Prepared,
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
        let media: Vec<hdlab_worker::MediaTag> = r
            .images
            .iter()
            .map(hdlab_worker::ImageSpan::media_tag)
            .collect();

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
                            .is_some_and(|p| p.matches(&w, *owner.ns, &r.prompt, &media))
                    })
                    .max_by_key(|e| e.checkpoint.as_ref().unwrap().len_tokens())
                    .and_then(|e| {
                        e.used = Instant::now();
                        e.checkpoint.clone()
                    })
            };
            let prefill_start = Instant::now();
            let result = w.begin_media_request(
                &r.images,
                r.lora_pack,
                id,
                *owner.ns,
                &r.prompt,
                previous,
                r.sampler.remaining_tokens,
                r.priority && self.0.pm_enabled,
                cancel,
                |deficit| self.evict_checkpoint(w.generation(), deficit),
            );
            replica.refresh(&w);
            match result {
                Ok(Some(admission)) => {
                    // The worker has consumed all patch rows. Do not keep
                    // image payloads alive for the duration of a slow stream.
                    r.images.clear();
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
    let salt = r.cache_salt.clone();
    if salt
        .as_ref()
        .is_some_and(|s| s.is_empty() || s.len() > 4096)
    {
        return Err(bad("invalid cache_salt"));
    }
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
            request::prepare_with_loras(&g.0.loras, r, chat, &g.0.model, g.0.bounds, g.0.context)
                .map_err(bad)?;
        drop(permit);
        let owner = g.scoped(owner, salt.as_deref(), prepared.lora_key.as_deref())?;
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
    if let Some(origin) = &g.0.cors_origin {
        headers.insert(
            HeaderName::from_static("access-control-allow-origin"),
            origin.clone(),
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
    }
    if let Ok(val) = HeaderValue::from_str(&req_id) {
        headers.insert(HeaderName::from_static("x-request-id"), val);
    }
    resp
}
fn model_capabilities(m: &Model, launch: &Launch) -> Value {
    let vision_enabled = if m.live {
        launch.profile().is_some_and(|p| {
            (m.muse_glimmer && hdlab_worker::profile::glimmer_vision(p))
                || hdlab_worker::profile::qwen38_vision(p)
        })
    } else {
        launch.profile().is_some_and(|p| p.vision) && cfg!(feature = "capability-vision")
    };
    let reasoning = m.supports_chat() && m.thinking_template;
    json!({
        "vision": vision_enabled,
        "tools": m.supports_chat(),
        "reasoning": reasoning,
        "reasoning_efforts": if reasoning { m.reasoning_efforts.as_slice() } else { &[] },
        "structured_outputs": true,
        "prefix_cache": launch.supports_checkpoint_offload()
    })
}

#[cfg(all(test, feature = "capability-vision", any(target_os = "linux", windows)))]
#[test]
fn qwen38_live_vision_capabilities() -> Result<()> {
    let mut model = Model::mock()?;
    model.live = true;
    model.name = "qwen38-fn".into();
    for enabled in [true, false] {
        let mut profile = Profile::load(include_str!(
            "../../../configs/qwen38_fitq10_tp1_p3_vision.toml"
        ))?;
        if !enabled {
            profile.vision = false;
            profile.max_image_tiles = 0;
            profile.max_vision_pixels = 0;
        }
        assert_eq!(vision_bounds(&profile).max_tiles > 0, enabled);
        let launch = Launch::Profile {
            profile: Box::new(profile),
            checkpoint: Some("/model".into()),
        };
        assert_eq!(model_capabilities(&model, &launch)["vision"], enabled);
    }
    Ok(())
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

async fn list_loras(State(g): State<Gateway>, h: HeaderMap) -> ApiResult<Json<Value>> {
    g.auth(&h)?;
    Ok(Json(json!(&g.0.loras)))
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
        "hdlab_queue_depth {}\nhdlab_admitted_rows_total {}\nhdlab_tokens_total {tokens}\nhdlab_tokens_per_second {}\nhdlab_ttft_us_sum {}\nhdlab_itl_us_sum {}\nhdlab_cache_hits_total {}\nhdlab_pressure_total {}\nhdlab_faults_total {}\nhdlab_dma_bytes_total 0\nhdlab_draft_accepted_total {}\nhdlab_checkpoint_ttl_reclaims_total {}\nhdlab_checkpoint_pressure_reclaims_total {}\nhdlab_checkpoint_pressure_paused {}\n",
        m.waiting_queue_depth.load(Relaxed),
        m.rows.load(Relaxed),
        tokens as f64 / g.0.start.elapsed().as_secs_f64().max(0.001),
        m.ttft_us.load(Relaxed),
        m.itl_us.load(Relaxed),
        m.hits.load(Relaxed),
        m.pressure.load(Relaxed),
        m.faults.load(Relaxed),
        m.draft_accepted.load(Relaxed),
        m.checkpoint_ttl_reclaims.load(Relaxed),
        m.checkpoint_pressure_reclaims.load(Relaxed),
        u8::from(g.0.pressure_active.load(Relaxed))
    );
    let mut free_slots = 0usize;
    for (i, worker) in g.0.workers.iter().enumerate() {
        let worker = worker.observe();
        let v = worker.vram;
        result.push_str(&format!("hdlab_kv_effective_free_ratio{{replica=\"{i}\"}} {}\nhdlab_prefix_cache_mode{{replica=\"{i}\",mode=\"{}\"}} 1\n",worker.effective_free_ratio,worker.mode.as_str()));
        for (name, value) in [
            ("pages", v.pages),
            ("entries", v.entries),
            ("hits_total", v.hits),
            ("evictions_total", v.evictions),
        ] {
            result.push_str(&format!(
                "hdlab_vram_prefix_{name}{{replica=\"{i}\"}} {value}\n"
            ));
        }
        if worker.ready {
            free_slots += (g.0.slots_per_worker as usize).saturating_sub(worker.active as usize);
        }
        let stats = worker.batch_stats;
        let ckpt = worker.checkpoint_stats;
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
            ("checkpoint_bytes", ckpt.live_bytes),
            ("checkpoint_budget_bytes", ckpt.budget_bytes),
            ("checkpoint_slots_used", ckpt.slots_used),
            ("checkpoint_evictions_total", ckpt.evictions),
            ("checkpoint_skipped_budget_total", ckpt.skipped_budget),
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
                let key = hash(salt.as_bytes());
                t.scopes.values().any(|(user, w)| {
                    *user == Some(key) && std::ptr::eq(w.as_ptr(), Arc::as_ptr(&e.ns))
                })
            })
    }
}
impl Entry {
    fn refs(&self) -> impl Iterator<Item = (u64, u64)> {
        self.vram_ref.into_iter().chain(self.cut_ref)
    }
}
impl Gateway {
    fn reset_vram(&self, ns: Namespace) {
        for r in &self.0.workers {
            r.worker.read().unwrap().vram_reset_ns(ns);
        }
    }
    fn drop_vram(&self, e: &Entry) {
        for (generation, id) in e.refs() {
            for r in &self.0.workers {
                let w = r.worker.read().unwrap();
                if w.generation() == generation {
                    w.vram_drop(generation, id, *e.ns);
                }
            }
        }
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
    let mut vram = 0;
    let mut ram = 0;
    let now = Instant::now();
    for (id, e) in &t.entries {
        if filter.matches(t, id, e) {
            ids.push(id);
            ram += usize::from(e.checkpoint.is_some());
            vram += usize::from(e.refs().any(|(generation, id)| {
                g.0.workers.iter().any(|r| {
                    r.worker
                        .read()
                        .unwrap()
                        .vram_contains(generation, id, *e.ns)
                })
            }));
            pinned += usize::from(e.pin.is_some_and(|p| p > now));
        }
    }
    Ok(Json(
        json!({"namespace_epoch":t.ns.namespace_epoch,"entries":ids.len(),"vram_entries":vram,"ram_entries":ram,"pinned":pinned,"ids":ids}),
    ))
}
async fn pin(State(g): State<Gateway>, h: HeaderMap, b: Bytes) -> ApiResult<Json<Value>> {
    let o = g.auth(&h)?;
    let a: Admin = serde_json::from_slice(&b).map_err(bad)?;
    let ttl = a.ttl_seconds.unwrap_or(60);
    if !(1..=g.0.max_pin_ttl_secs).contains(&ttl) || (a.id.is_none() && a.cache_salt.is_none()) {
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
    let until = now + Duration::from_secs(ttl);
    let mut changed: Vec<(Arc<Worker>, u64, Namespace, Instant)> = Vec::new();
    for key in &ids {
        let e = &t.entries[key];
        for (generation, id) in e.refs() {
            for r in &g.0.workers {
                let w = r.worker.read().unwrap().clone();
                if !w.vram_contains(generation, id, *e.ns) {
                    continue;
                }
                if !w.vram_pin(generation, id, *e.ns, until) {
                    for (worker, id, ns, prev) in changed.into_iter().rev() {
                        worker.vram_pin(worker.generation(), id, ns, prev);
                    }
                    return Err(pressure());
                }
                changed.push((w, id, *e.ns, e.pin.unwrap_or(now)));
            }
        }
    }
    for id in &ids {
        t.entries.get_mut(id).unwrap().pin = Some(until);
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
    let (removed, epoch) = {
        let mut lock = g.0.tenants.lock().unwrap();
        let t = lock.get_mut(&o.key).unwrap();
        let before = t.entries.len();
        if let Some(id) = &a.id {
            let e = t
                .entries
                .get(id)
                .filter(|e| a.matches(t, id, e))
                .ok_or_else(|| {
                    ApiError(StatusCode::NOT_FOUND, "not_found", "unknown entry".into())
                })?;
            g.drop_vram(e);
            t.scopes
                .retain(|_, (_, w)| !w.ptr_eq(&Arc::downgrade(&e.ns)));
            t.ns.namespace_epoch =
                t.ns.namespace_epoch
                    .checked_add(1)
                    .ok_or_else(unavailable)?;
            t.entries.remove(id);
        } else if let Some(salt) = &a.cache_salt {
            let key = hash(salt.as_bytes());
            let mut revoked = std::collections::HashSet::new();
            t.scopes.retain(|_, (user, w)| {
                if *user != Some(key) {
                    return true;
                }
                if let Some(ns) = w.upgrade() {
                    g.reset_vram(*ns);
                    revoked.insert(*ns);
                }
                false
            });
            t.entries.retain(|_, e| !revoked.contains(e.ns.as_ref()));
        } else if tombstone
            && (b.is_empty() || serde_json::from_slice::<Value>(b).map_err(bad)? == json!({}))
        {
            reset_tenant(g, t)?;
        } else {
            return Err(bad("expected id or cache_salt"));
        }
        (before - t.entries.len(), t.ns.namespace_epoch)
    };
    if removed > 0 {
        g.schedule_reclaim();
    }
    Ok(Json(
        json!({"tombstoned":true,"dropped":true,"count":removed,"namespace_epoch":epoch}),
    ))
}
fn reset_tenant(g: &Gateway, t: &mut Tenant) -> ApiResult<()> {
    g.reset_vram(t.ns);
    for ns in t.scopes.values().filter_map(|(_, w)| w.upgrade()) {
        g.reset_vram(*ns)
    }
    for e in t.entries.values() {
        if *e.ns != t.ns {
            g.reset_vram(*e.ns)
        }
    }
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
        let epoch = {
            let mut lock = g.0.tenants.lock().unwrap();
            let t = lock.get_mut(&o.key).unwrap();
            reset_tenant(&g, t)?;
            t.ns.namespace_epoch
        };
        g.schedule_reclaim();
        return Ok(Json(json!({"namespace_epoch":epoch})));
    }
    revoke(&g, &h, &b, true)
}

#[cfg(test)]
mod stage1_reclaim_tests {
    use super::*;

    #[test]
    fn pressure_policy_checks_host_and_cgroup_thresholds() {
        let policy = CheckpointReclaimPolicy {
            idle_ttl: Some(Duration::from_secs(300)),
            ancestor_ttl: Some(Duration::from_secs(60)),
            pressure_min_free_bytes: 16 << 30,
            pressure_min_free_pct: 15,
        };
        let gib = 1u64 << 30;
        // 300 GiB total, 15% = 45 GiB > 16 GiB floor.
        assert_eq!(
            policy.pressure_deficit(HostMemoryStatus {
                host_available_bytes: Some(40 * gib),
                host_total_bytes: Some(300 * gib),
                cgroup_available_bytes: None,
                cgroup_limit_bytes: None,
            }),
            5 * gib
        );
        assert_eq!(
            policy.pressure_deficit(HostMemoryStatus {
                host_available_bytes: Some(50 * gib),
                host_total_bytes: Some(300 * gib),
                cgroup_available_bytes: None,
                cgroup_limit_bytes: None,
            }),
            0
        );
        // 64 GiB total, 15% = 9.6 GiB < 16 GiB floor -> 16 GiB floor triggers.
        assert_eq!(
            policy.pressure_deficit(HostMemoryStatus {
                host_available_bytes: Some(15 * gib),
                host_total_bytes: Some(64 * gib),
                cgroup_available_bytes: None,
                cgroup_limit_bytes: None,
            }),
            gib
        );
        // Cgroup pressure triggers even when host RAM is abundant.
        assert_eq!(
            policy.pressure_deficit(HostMemoryStatus {
                host_available_bytes: Some(200 * gib),
                host_total_bytes: Some(300 * gib),
                cgroup_available_bytes: Some(2 * gib),
                cgroup_limit_bytes: Some(20 * gib),
            }),
            8 * gib
        );
        // Both zero disables pressure check completely.
        let off = CheckpointReclaimPolicy {
            pressure_min_free_bytes: 0,
            pressure_min_free_pct: 0,
            ..policy
        };
        assert_eq!(
            off.pressure_deficit(HostMemoryStatus {
                host_available_bytes: Some(1),
                host_total_bytes: Some(300 * gib),
                cgroup_available_bytes: Some(1),
                cgroup_limit_bytes: Some(20 * gib),
            }),
            0
        );
    }

    #[test]
    fn reclaim_policy_defaults_are_sensible() {
        let p = CheckpointReclaimPolicy::from_env(None, true);
        assert!(p.idle_ttl.is_some());
        assert!(p.ancestor_ttl.is_some());
        assert!(p.pressure_min_free_bytes > 0 || p.pressure_min_free_pct > 0);
        let m = CheckpointReclaimPolicy::from_env(None, false);
        assert!(m.idle_ttl.is_some());
        assert!(m.ancestor_ttl.is_some());
    }
}

#[cfg(test)]
mod lora_admin_tests {
    use super::*;

    #[tokio::test]
    async fn salt_selects_base_images_and_all_adapter_scales() {
        // Exercise the handlers with metadata-only entries and no worker RPCs.
        let tenant = Tenant {
            ns: Namespace {
                cache_salt: 1,
                namespace_epoch: 1,
                nonce: 1,
            },
            scopes: HashMap::new(),
            entries: HashMap::new(),
        };
        let g = Gateway(Arc::new(Inner {
            tenants: Mutex::new(HashMap::from([(hash(b""), tenant)])),
            workers: vec![],
            supervising: Mutex::new(()),
            draining: AtomicBool::new(false),
            model: Model::mock().unwrap(),
            context: 4096,
            public: true,
            pm_enabled: true,
            capabilities: Value::Null,
            loras: vec![],
            slots_per_worker: 8,
            start_epoch: 0,
            bounds: vision::Bounds::default(),
            drafter: None,
            next: AtomicU64::new(2),
            req_seq: AtomicU64::new(1),
            metrics: Metrics::default(),
            start: Instant::now(),
            capacity: 8,
            pressure_active: AtomicBool::new(false),
            reclaim_policy: CheckpointReclaimPolicy::from_env(None, false),
            preprocessing: tokio::sync::Semaphore::new(1),
            queue_timeout: Duration::from_secs(2),
            cors_origin: Some(HeaderValue::from_static("*")),
            max_pin_ttl_secs: 3600,
        }));
        let image = |offset, digest| {
            hdlab_worker::ImageSpan {
                first_token: offset,
                token_count: 1,
                grid: [1, 2, 2],
                sha256: [digest; 32],
                patches: vec![],
            }
            .media_tag()
        };
        for salt in [None, Some("images")] {
            let owner = g
                .scoped(g.auth(&HeaderMap::new()).ok().unwrap(), salt, None)
                .ok()
                .unwrap();
            let ns = *owner.ns;
            let mut index = hdlab_core::state::PrefixIndex::default();
            let tokens = [200092; 65];
            index.insert_with_media(ns, 1, &tokens[..64], &[image(4, 1)], 99);
            assert_eq!(
                index.longest_with_media(ns, 1, &tokens, &[image(4, 2)]),
                None
            );
            assert_eq!(
                index.longest_with_media(ns, 1, &tokens, &[image(5, 1)]),
                None
            );
            assert_eq!(
                index.longest_with_media(ns, 1, &tokens, &[image(4, 1), image(64, 2)]),
                Some(99)
            );
            let tenants = g.0.tenants.lock().unwrap();
            let tenant = &tenants[&owner.key];
            let e = Entry {
                vram_ref: None,
                cut_ref: None,
                ns: owner.ns,
                checkpoint: None,
                pin: None,
                used: Instant::now(),
            };
            for (salt, expected) in [("images", salt.is_some()), ("other", false)] {
                let admin = Admin {
                    cache_salt: Some(salt.into()),
                    ..Default::default()
                };
                assert_eq!(admin.matches(tenant, "image", &e), expected);
            }
        }
        let insert = |salt| {
            [None, Some("__lora:a:500"), Some("__lora:a:1000")].map(|adapter| {
                let owner = g.auth(&HeaderMap::new()).ok().unwrap();
                let owner = g.scoped(owner, Some(salt), adapter).ok().unwrap();
                g.0.tenants
                    .lock()
                    .unwrap()
                    .get_mut(&owner.key)
                    .unwrap()
                    .entries
                    .insert(
                        format!("{salt}{adapter:?}"),
                        Entry {
                            vram_ref: None,
                            cut_ref: None,
                            ns: owner.ns.clone(),
                            checkpoint: None,
                            pin: None,
                            used: Instant::now(),
                        },
                    );
                owner
            })
        };
        let y = insert("Y");
        let state = || State(g.clone());
        let query = |salt| {
            stats(
                state(),
                HeaderMap::new(),
                Query(Admin::default()),
                Bytes::from(json!({"cache_salt":salt}).to_string()),
            )
        };
        let body = || Bytes::from_static(br#"{"cache_salt":"X"}"#);
        for reset_salt in [false, true] {
            let x = insert("X");
            assert_eq!(query("X").await.ok().unwrap().0["entries"], 3);
            assert_eq!(
                pin(state(), HeaderMap::new(), body()).await.ok().unwrap().0["count"],
                3
            );
            assert_eq!(query("X").await.ok().unwrap().0["pinned"], 3);
            let result = if reset_salt {
                reset(state(), HeaderMap::new(), body()).await
            } else {
                drop_entry(state(), HeaderMap::new(), body()).await
            };
            assert_eq!(result.ok().unwrap().0["count"], 3);
            assert!(x.iter().all(|o| !g.current(o)));
            assert!(y.iter().all(|o| g.current(o)));
            assert_eq!(query("X").await.ok().unwrap().0["entries"], 0);
            let other = query("Y").await.ok().unwrap().0;
            assert_eq!(other["entries"], 3);
            assert_eq!(other["pinned"], 0);
        }
    }
}
