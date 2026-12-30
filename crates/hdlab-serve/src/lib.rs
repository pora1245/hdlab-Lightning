#![deny(warnings)]
//! OpenAI gateway. The offline deployment uses a byte-level mock model and
//! supervises separate CPU workers. No CUDA ownership in the HTTP process.
// @card model_deepseek_v41_flash
mod deepseek;
// @end
pub mod lora;
mod model;
mod request;
mod response;
#[derive(Clone, Copy)]
pub struct Bounds {
    pub max_pixels: u64,
    pub max_tiles: u64,
    pub max_encoded: usize,
}
impl Default for Bounds {
    fn default() -> Self {
        Self {
            max_pixels: 16_777_216,
            max_tiles: 4096,
            max_encoded: 16 << 20,
        }
    }
}
#[cfg(feature = "capability-vision")]
pub mod vision;
#[cfg(not(feature = "capability-vision"))]
pub mod vision {
    pub use super::Bounds;
}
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
        Arc, Condvar, Mutex, RwLock, Weak,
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
// The generic throttle disables PM speculation. A DeepSeek priority lane
// owns a separate slot and can verify a solo chain without a shared shadow.
#[derive(Clone, Copy)]
struct ServeLimits {
    base: hdlab_core::scheduler::Throttle,
    priority_chain: bool,
}
impl std::ops::Deref for ServeLimits {
    type Target = hdlab_core::scheduler::Throttle;
    fn deref(&self) -> &Self::Target {
        &self.base
    }
}
impl ServeLimits {
    fn depth(self, active: u32, verifying: u32, priority: bool) -> u32 {
        self.base
            .depth(active, verifying, priority && !self.priority_chain)
    }
}
#[derive(Clone, Copy)]
struct ServeThrottle {
    limits: ServeLimits,
    base: ConfidenceThrottle,
}
impl std::ops::Deref for ServeThrottle {
    type Target = ConfidenceThrottle;
    fn deref(&self) -> &Self::Target {
        &self.base
    }
}
struct DraftControl {
    gate: hdlab_worker::DraftGate,
    pipe_restore: bool,
    throttle: ServeThrottle,
    shadows: Vec<Arc<tokio::sync::Semaphore>>,
}
#[derive(Clone)]
struct ReplicaSnapshot {
    ready: bool,
    green_ctx_active: bool,
    prior_hbm_bytes: u64,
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
    fn update(&mut self, worker: &Worker, restarting: bool) {
        let mut next = Self::sample(worker, restarting);
        next.prior_hbm_bytes = self.prior_hbm_bytes;
        if next.generation != self.generation {
            next.prior_hbm_bytes += self.batch_stats.hbm_bytes;
        }
        *self = next;
    }

    // Exit probes and all IPC run outside the snapshot lock.
    fn sample(worker: &Worker, restarting: bool) -> Self {
        let ready = !restarting && worker.is_live();
        Self {
            ready,
            green_ctx_active: worker.green_ctx_active(),
            prior_hbm_bytes: 0,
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
            let restarting = snapshot.restarting;
            snapshot.update(worker, restarting);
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

#[derive(Default)]
struct Teardowns {
    state: Mutex<TeardownState>,
    released: Condvar,
    #[cfg(test)]
    waiting: Mutex<Option<tokio::sync::oneshot::Sender<()>>>,
    #[cfg(test)]
    gate: Mutex<Option<tokio::sync::oneshot::Receiver<()>>>,
}

#[derive(Default)]
struct TeardownState {
    pending: usize,
    completed: u64,
}

struct Teardown<'a>(&'a Teardowns);

impl Drop for Teardown<'_> {
    fn drop(&mut self) {
        let mut state = self.0.state.lock().unwrap();
        state.pending -= 1;
        state.completed = state.completed.wrapping_add(1);
        self.0.released.notify_all();
    }
}

impl Teardowns {
    fn start(&self) -> Teardown<'_> {
        self.state.lock().unwrap().pending += 1;
        Teardown(self)
    }

    // Admission runs on the blocking pool. A completion during the replica
    // scan also warrants a retry, even if the last teardown has finished.
    fn retry(&self, observed: u64, deadline: Instant, cancel: &AtomicBool) -> bool {
        let mut state = self.state.lock().unwrap();
        while !cancel.load(Relaxed) && Instant::now() < deadline {
            if state.completed != observed {
                return true;
            }
            if state.pending == 0 {
                break;
            }
            #[cfg(test)]
            if let Some(waiting) = self.waiting.lock().unwrap().take() {
                let _ = waiting.send(());
            }
            let remaining = deadline.saturating_duration_since(Instant::now());
            (state, _) = self
                .released
                .wait_timeout(state, remaining.min(Duration::from_millis(25)))
                .unwrap();
        }
        false
    }
}

#[derive(serde::Serialize)]
struct RuntimeConfig {
    active_route: String,
    drafter_roles: Vec<&'static str>,
    green_ctx_configured: bool,
    prefill_ced_mode: Option<hdlab_core::prefill::CedMode>,
    bucket_b: Value,
    draft_k: u32,
    n_verify_cap: u32,
}
impl RuntimeConfig {
    fn from_profile(profile: Option<&Profile>) -> Self {
        let route = match profile {
            // @card model_deepseek_v41_flash
            Some(p) if p.draft == "dflash2" && p.drafter_batch.is_some() => "dflash2+eagle3",
            Some(p) if p.draft == "eagle3" && p.drafter_ko.is_some() => "dflash2+eagle3",
            Some(p) if p.deepseek_v41() && matches!(p.draft.as_str(), "dspark" | "block-tap") => {
                "native-dspark"
            }
            // @end
            Some(p) if p.draft != "off" => &p.draft,
            Some(p) if p.no_learn() => "nolearn",
            _ => "off",
        };
        let mut drafter_roles = Vec::new();
        if let Some(p) = profile.filter(|p| p.draft != "off") {
            if p.drafter_path.is_none()
                || (p.drafter_path != p.drafter_ko && p.drafter_path != p.drafter_batch)
            {
                drafter_roles.push("general");
            }
            if p.drafter_ko.is_some() {
                drafter_roles.push("korean");
            }
            if p.drafter_batch.is_some() {
                drafter_roles.push("batch");
            }
        }
        Self {
            active_route: route.into(),
            drafter_roles,
            green_ctx_configured: profile.is_some_and(|p| p.green_ctx),
            prefill_ced_mode: profile.map(|p| p.ced_mode()),
            bucket_b: json!({
                "relax_thinking_only": profile.is_some_and(|p| p.relax_thinking_only),
                "relax_topk": profile.map_or(0, |p| p.relax_topk),
                "moe_mass_threshold": profile.map_or(0., |p| p.moe_mass_threshold),
                "moe_min_experts": profile.map_or(0, |p| p.moe_min_experts),
                "moe_relative_drop": profile.map_or(0., |p| p.moe_relative_drop),
                "sere_threshold": profile.map_or(0., |p| p.sere_threshold),
                "yoco_replay_tokens": profile.map_or(0, |p| p.yoco_replay_tokens),
            }),
            draft_k: profile
                .filter(|_| route != "off")
                .map_or(0, |p| p.draft_max_k),
            n_verify_cap: profile.map_or(0, Profile::verify_slots),
        }
    }
}

// @card capability_drafter
#[test]
fn health_reports_effective_drafting_settings() -> Result<()> {
    let native = Profile::load(include_str!(
        "../../../configs/deepseek_v41_fitq_hybrid_tp3.toml"
    ))?;
    let runtime = RuntimeConfig::from_profile(Some(&native));
    assert_eq!(runtime.active_route, "native-dspark");
    assert_eq!((runtime.draft_k, runtime.n_verify_cap), (5, 8));

    let mut p = Profile::load(include_str!(
        "../../../configs/deepseek_v41_fitq20_tp2.toml"
    ))?;
    p.green_ctx = true;
    p.prompt_lookup = true;
    let runtime = RuntimeConfig::from_profile(Some(&p));
    assert!(runtime.green_ctx_configured);
    assert!(runtime.drafter_roles.is_empty());
    assert_eq!(runtime.active_route, "nolearn");
    assert_eq!(runtime.n_verify_cap, 8);

    p.drafter_ko = Some("ko".into());
    p.drafter_batch = Some("batch".into());
    p.resolve_drafters();
    p.validate()?;
    let runtime = RuntimeConfig::from_profile(Some(&p));
    assert_eq!(runtime.active_route, "dflash2+eagle3");
    assert_eq!(runtime.drafter_roles, ["korean", "batch"]);
    p.drafter_path = Some("main".into());
    p.relax_topk = 4;
    let runtime = RuntimeConfig::from_profile(Some(&p));
    assert_eq!(runtime.drafter_roles, ["general", "korean", "batch"]);
    assert_eq!(runtime.bucket_b["relax_topk"], 4);
    Ok(())
}
// @end

struct Inner {
    runtime: RuntimeConfig,
    tenants: Mutex<HashMap<Key, Tenant>>,
    // RPCs share a generation. Only supervision needs exclusive access.
    workers: Vec<Arc<Replica>>,
    supervising: Mutex<()>,
    draining: AtomicBool,
    teardowns: Teardowns,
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
    admit_queue: Arc<tokio::sync::Semaphore>,
    preprocessing: Arc<tokio::sync::Semaphore>,
    admit_notify: Arc<tokio::sync::Notify>,
    queue_timeout_ms: AtomicU64,
    max_tools: usize,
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
    // @card internal
    if profile.model == "qwen38-fn" && !hdlab_worker::profile::qwen38_vision(profile) {
        bounds.max_tiles = 0;
    }
    // @end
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
        #[allow(unused_mut)]
        mut launch: Launch,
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
                // @card internal
                (profile.model == "qwen4-35b-a3b" && cfg!(feature = "model-qwen4-35b"))
                    || (profile.deepseek_v41() && cfg!(feature = "model-deepseek-v41-flash"))
                    || (profile.gemma4() && cfg!(feature = "model-gemma4"))
                    || (profile.model == "qwen38-fn" && cfg!(feature = "model-qwen38-fn"))
                    || matches!(
                // @end matches!(
                        profile.model.as_str(),
                        "muse-glimmer-1.5" | "muse_glimmer15" | "muse-glimmer-1.5-30b"
                    )
            );
            profile_kv(profile)?;
            // @card model_deepseek_v41_flash
            if profile.deepseek_v41() {
                model.bind_deepseek()?;
            }
            // @end
            // @card internal
            model.qwen38 = profile.model == "qwen38-fn";
            // @end
            (profile.n_active, vision_bounds(profile))
        } else {
            (16, vision::Bounds::default())
        };
        // @card model_deepseek_v41_flash
        if let Launch::Profile { profile, .. } = &mut launch
            && profile.deepseek_v41()
            && model.live
        {
            let token = |s: &str| model.vocab.tokenizer.token_to_id(s);
            profile.spec_boundaries = hdlab_core::spec_relax::Boundaries {
                begin_thinking_token: token("<think>"),
                end_thinking_token: model.think_end,
                tools: ["｜DSML｜", "<tool_call>", deepseek::CALLS]
                    .into_iter()
                    .filter_map(token)
                    .collect(),
            };
        }
        // @end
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
            // @card internal
            Some(spec) => {
                ensure!(
                    launch.live() && launch.profile().is_some_and(|p| p.model == "qwen38-fn"),
                    "LoRA requires live Qwen 3.8"
                );
                lora::registry(spec.to_str().context("invalid registry encoding")?)?
            }
            // @end Some(_) => anyhow::bail!("LoRA unavailable in this pack"),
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
        let mut actual_slots = slots;
        let mut actual_pm = profile.map_or(1, |p| p.n_pm);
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
            actual_slots = actual_slots.min(worker.capacity());
            actual_pm = actual_pm.min(worker.pm_slots());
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
            runtime: RuntimeConfig::from_profile(profile),
            workers,
            supervising: Mutex::new(()),
            draining: AtomicBool::new(false),
            teardowns: Teardowns::default(),
            tenants: Mutex::new(tenants),
            next: AtomicU64::new(now + keys.len() as u64 + 1),
            req_seq: AtomicU64::new(1),
            capabilities,
            loras,
            model,
            context,
            public,
            pm_enabled: actual_pm > 0,
            slots_per_worker: actual_slots,
            start_epoch: SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_secs(),
            bounds,
            drafter: profile
                .filter(|p| !launch.live() || p.dspark() || p.no_learn())
                .and_then(|p| {
                    // The offline token recycler has a fixed-size candidate buffer.
                    // Live worker chains use the model's configured verification depth.
                    p.throttle(if launch.live() && (p.dspark() || p.no_learn()) {
                        p.verify_depth()
                    } else {
                        QWEN_DRAFT_K
                    })
                    .map(|throttle| (p, throttle))
                })
                .map(|(p, throttle)| DraftControl {
                    gate: hdlab_worker::DraftGate::gateway(p),
                    pipe_restore: response::pipe_restore(
                        std::env::var("HDLAB_DRAFT_PIPE_RESTORE").ok().as_deref(),
                    ),
                    throttle: ServeThrottle {
                        base: throttle,
                        limits: ServeLimits {
                            base: throttle.limits,
                            priority_chain: launch.live() && p.priority_chain(),
                        },
                    },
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
            capacity: actual_slots as usize * replicas,
            pressure_active: AtomicBool::new(false),
            reclaim_policy: CheckpointReclaimPolicy::from_env(profile, launch.live()),
            admit_queue: Arc::new(tokio::sync::Semaphore::new(
                ((actual_slots as usize * replicas) * 4).clamp(16, 128),
            )),
            preprocessing: Arc::new(tokio::sync::Semaphore::new(
                replicas * (actual_slots + actual_pm) as usize,
            )),
            admit_notify: Arc::new(tokio::sync::Notify::new()),
            queue_timeout_ms: AtomicU64::new(
                std::env::var("HDLAB_QUEUE_TIMEOUT_SECS")
                    .ok()
                    .and_then(|v| v.trim().parse::<u64>().ok())
                    .map(|s| s.min(3600).saturating_mul(1000))
                    .unwrap_or(0),
            ),
            max_tools: request::parse_max_tools_env()?,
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
        self.0.admit_queue.close();
        self.0.preprocessing.close();
        self.0.admit_notify.notify_waiters();
    }
    pub fn set_queue_timeout(&self, timeout: Duration) {
        let ms = u64::try_from(timeout.as_millis())
            .unwrap_or(u64::MAX)
            .min(3_600_000);
        self.0.queue_timeout_ms.store(ms, Relaxed);
    }
    fn queue_timeout(&self) -> Duration {
        Duration::from_millis(self.0.queue_timeout_ms.load(Relaxed))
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
            w.snapshot.lock().unwrap().update(&worker, true);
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
                    w.snapshot.lock().unwrap().update(&current, false);
                }
                Err(_) => {
                    w.snapshot.lock().unwrap().update(&worker, false);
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
    #[cfg(test)]
    fn admit(
        &self,
        owner: Owner,
        r: request::Prepared,
        received: u64,
        req_start: Instant,
        cancel: &AtomicBool,
    ) -> ApiResult<Generation> {
        let id = self
            .0
            .next
            .try_update(Relaxed, Relaxed, |x| x.checked_add(1))
            .map_err(|_| unavailable())?;
        match self.try_admit_once(id, owner, r, received, req_start, cancel, None)? {
            AdmitAttempt::Admitted(lease) => Ok(lease),
            AdmitAttempt::Busy(_) => {
                self.0.metrics.pressure.fetch_add(1, Relaxed);
                Err(pressure())
            }
        }
    }

    fn try_admit_once(
        &self,
        id: u64,
        owner: Owner,
        mut r: request::Prepared,
        received: u64,
        req_start: Instant,
        cancel: &AtomicBool,
        deadline: Option<Instant>,
    ) -> ApiResult<AdmitAttempt> {
        if self.0.draining.load(std::sync::atomic::Ordering::Acquire) || cancel.load(Relaxed) {
            return Err(unavailable());
        }
        if let Some(dl) = deadline
            && Instant::now() >= dl
        {
            return Ok(AdmitAttempt::Busy(Box::new(r)));
        }
        let index = r.affinity.as_ref().map_or(id, |s| {
            u64::from_le_bytes(hash(s.as_bytes())[..8].try_into().unwrap())
        }) as usize;
        let media: Vec<hdlab_worker::MediaTag> = r
            .images
            .iter()
            .map(hdlab_worker::ImageSpan::media_tag)
            .collect();

        let teardowns = &self.0.teardowns;
        let mut teardown_deadline = None;
        loop {
            if self.0.draining.load(std::sync::atomic::Ordering::Acquire) || cancel.load(Relaxed) {
                return Err(unavailable());
            }
            if let Some(dl) = deadline
                && Instant::now() >= dl
            {
                return Ok(AdmitAttempt::Busy(Box::new(r)));
            }
            let observed = teardowns.state.lock().unwrap().completed;
            let mut busy = false;
            for offset in 0..self.0.workers.len() {
                if self.0.draining.load(std::sync::atomic::Ordering::Acquire)
                    || cancel.load(Relaxed)
                {
                    return Err(unavailable());
                }
                if let Some(dl) = deadline
                    && Instant::now() >= dl
                {
                    return Ok(AdmitAttempt::Busy(Box::new(r)));
                }
                let i = index.wrapping_add(offset) % self.0.workers.len();
                let replica = &self.0.workers[i];
                let w = Arc::clone(&replica.worker.read().unwrap());
                if !w.is_ready() {
                    replica.refresh(&w);
                    continue;
                }
                let (matched_key, previous) = {
                    let tenants = self.0.tenants.lock().unwrap();
                    let t = tenants.get(&owner.key).unwrap();
                    if !t.current(&owner) {
                        return Err(unavailable());
                    }
                    match t
                        .entries
                        .iter()
                        .filter(|(_, e)| {
                            e.checkpoint
                                .as_ref()
                                .is_some_and(|p| p.matches(&w, *owner.ns, &r.prompt, &media))
                        })
                        .max_by_key(|(_, e)| e.checkpoint.as_ref().unwrap().len_tokens())
                    {
                        Some((k, e)) => (Some(k.clone()), e.checkpoint.clone()),
                        None => (None, None),
                    }
                };
                let prefill_start = Instant::now();
                let result = w.begin_media_request_with_invalidation_and_deadline(
                    &r.images,
                    r.lora_pack,
                    id,
                    *owner.ns,
                    &r.prompt,
                    previous,
                    r.sampler.remaining_tokens,
                    r.priority && self.0.pm_enabled,
                    cancel,
                    Some(&self.0.draining),
                    deadline,
                    |deficit| self.evict_checkpoint(w.generation(), deficit),
                    |stale| {
                        // A backend eviction invalidates all aliases, even pinned
                        // ones. Preserve unrelated VRAM state and newer saves.
                        let mut tenants = self.0.tenants.lock().unwrap();
                        if let Some(t) = tenants.get_mut(&owner.key) {
                            for e in t.entries.values_mut() {
                                if e.checkpoint.as_ref().is_some_and(|p| Arc::ptr_eq(p, stale)) {
                                    e.checkpoint = None;
                                }
                            }
                        }
                    },
                );
                replica.refresh(&w);
                match result {
                    Ok(Some(admission)) => {
                        if let Some(key) = matched_key {
                            let mut tenants = self.0.tenants.lock().unwrap();
                            if let Some(t) = tenants.get_mut(&owner.key)
                                && let Some(e) = t.entries.get_mut(&key)
                            {
                                e.used = Instant::now();
                            }
                        }
                        // The worker has consumed all patch rows. Do not keep
                        // image payloads alive for the duration of a slow stream.
                        r.images.clear();
                        let prefill = prefill_start.elapsed();
                        timetable::record("gw_req_recv", received, admission.leased, 0, id, 1, "");
                        let mut lease = Generation::new(
                            self.clone(),
                            owner.clone(),
                            i,
                            w,
                            id,
                            r,
                            admission,
                            response::RequestTiming::new(req_start, prefill),
                        );
                        if cancel.load(std::sync::atomic::Ordering::Acquire)
                            || !self.current(&owner)
                            || self.0.draining.load(std::sync::atomic::Ordering::Acquire)
                        {
                            lease.release();
                            return Err(unavailable());
                        }
                        return Ok(AdmitAttempt::Admitted(lease));
                    }
                    Ok(None) => busy = true,
                    Err(_)
                        if cancel.load(Relaxed)
                            || self.0.draining.load(std::sync::atomic::Ordering::Acquire) =>
                    {
                        return Err(unavailable());
                    }
                    Err(_) => {
                        self.0.metrics.faults.fetch_add(1, Relaxed);
                    }
                }
            }
            if !busy {
                return Err(unavailable());
            }
            // If an already-completed SSE stream is currently running post-[DONE] slot
            // teardown, wait boundedly for that teardown before surfacing Busy/429.
            // When no teardown is in flight (`pending == 0`), `retry` returns immediately
            // without sleeping on the blocking pool.
            let until = *teardown_deadline.get_or_insert_with(|| {
                let cap = Instant::now() + Duration::from_secs(2);
                deadline.map_or(cap, |dl| dl.min(cap))
            });
            let retry = teardowns.retry(observed, until, cancel);
            if cancel.load(Relaxed)
                || self.0.draining.load(std::sync::atomic::Ordering::Acquire)
            {
                return Err(unavailable());
            }
            if !retry {
                return Ok(AdmitAttempt::Busy(Box::new(r)));
            }
        }
    }
}

enum AdmitAttempt {
    Admitted(Generation),
    Busy(Box<request::Prepared>),
}

#[derive(Debug, PartialEq, Eq)]
enum BlockingStartError {
    TimedOut,
    Failed,
}

/// Run `op` on Tokio's blocking pool while bounding ONLY the wait for a
/// blocking thread to start executing `op`. Once `op` claims ownership
/// (`STARTED`), `deadline` is NOT enforced by an outer timer (preserving
/// post-reservation prefill semantics while `op` itself checks `deadline`
/// during slot reservation). Ownership transfer uses an explicit two-way
/// handoff (`Handoff<T>`): whether the caller drops before `op()` completes OR
/// after `op()` publishes `Ready(value)` before consumption, the producer
/// blocking thread reclaims `value` and runs `on_abandoned(value)`
/// synchronously before exiting (never deferring cleanup onto a saturated
/// blocking pool).
async fn run_blocking_before_start<T, F, C>(
    deadline: Option<Instant>,
    op: F,
    on_abandoned: C,
) -> std::result::Result<T, BlockingStartError>
where
    T: Send + 'static,
    F: FnOnce() -> T + Send + 'static,
    C: FnOnce(T) + Send + 'static,
{
    run_blocking_before_start_with_hook(deadline, op, on_abandoned, || {}).await
}

async fn run_blocking_before_start_with_hook<T, F, C, H>(
    deadline: Option<Instant>,
    op: F,
    on_abandoned: C,
    on_published: H,
) -> std::result::Result<T, BlockingStartError>
where
    T: Send + 'static,
    F: FnOnce() -> T + Send + 'static,
    C: FnOnce(T) + Send + 'static,
    H: FnOnce() + Send + 'static,
{
    use std::sync::{
        Condvar,
        atomic::{AtomicU8, Ordering},
    };
    const PENDING: u8 = 0;
    const STARTED: u8 = 1;
    const TIMED_OUT: u8 = 2;

    enum Handoff<T> {
        Waiting,
        Ready(T),
        Claimed,
        Abandoned(Option<T>),
        Failed,
    }

    fn abandon_handoff<T>(handoff: &(Mutex<Handoff<T>>, Condvar)) {
        let mut guard = handoff.0.lock().unwrap_or_else(|e| e.into_inner());
        match std::mem::replace(&mut *guard, Handoff::Abandoned(None)) {
            Handoff::Ready(value) => *guard = Handoff::Abandoned(Some(value)),
            Handoff::Claimed => *guard = Handoff::Claimed,
            Handoff::Failed => *guard = Handoff::Failed,
            Handoff::Abandoned(val) => *guard = Handoff::Abandoned(val),
            Handoff::Waiting => {}
        }
        drop(guard);
        handoff.1.notify_one();
    }

    struct ShutdownGuard<T> {
        handoff: Arc<(Mutex<Handoff<T>>, Condvar)>,
        notify: Arc<tokio::sync::Notify>,
    }
    impl<T> Drop for ShutdownGuard<T> {
        fn drop(&mut self) {
            abandon_handoff(&self.handoff);
            self.notify.notify_one();
        }
    }

    struct ClaimGuard<T> {
        handoff: Arc<(Mutex<Handoff<T>>, Condvar)>,
        watch: tokio::task::JoinHandle<()>,
        armed: bool,
    }
    impl<T> Drop for ClaimGuard<T> {
        fn drop(&mut self) {
            if self.armed {
                abandon_handoff(&self.handoff);
            }
            self.watch.abort();
        }
    }

    struct CompletionGuard<T> {
        handoff: Arc<(Mutex<Handoff<T>>, Condvar)>,
        notify: Arc<tokio::sync::Notify>,
        armed: bool,
    }
    impl<T> Drop for CompletionGuard<T> {
        fn drop(&mut self) {
            if !self.armed {
                return;
            }
            let mut guard = self.handoff.0.lock().unwrap_or_else(|e| e.into_inner());
            if matches!(*guard, Handoff::Waiting) {
                *guard = Handoff::Failed;
            }
            drop(guard);
            self.notify.notify_one();
        }
    }

    if let Some(dl) = deadline
        && Instant::now() >= dl
    {
        return Err(BlockingStartError::TimedOut);
    }

    let state = Arc::new(AtomicU8::new(PENDING));
    let (started_tx, started_rx) = tokio::sync::oneshot::channel::<()>();
    let handoff = Arc::new((Mutex::new(Handoff::Waiting), Condvar::new()));
    let result_notify = Arc::new(tokio::sync::Notify::new());

    // Runtime-owned shutdown sentinel: constructed OUTSIDE the async block so
    // even an unpolled task dropped during Runtime::drop runs ShutdownGuard
    // and returns an unconsumed Ready(T) to the producer without deadlock.
    let shutdown_guard = ShutdownGuard {
        handoff: Arc::clone(&handoff),
        notify: Arc::clone(&result_notify),
    };
    let watch = tokio::spawn(async move {
        let _guard = shutdown_guard;
        std::future::pending::<()>().await;
    });
    let mut claim = ClaimGuard {
        handoff: Arc::clone(&handoff),
        watch,
        armed: true,
    };

    let worker_state = Arc::clone(&state);
    let worker_handoff = Arc::clone(&handoff);
    let worker_notify = Arc::clone(&result_notify);
    // Constructed OUTSIDE the blocking closure so dropping an unstarted
    // closure during shutdown still marks Handoff::Failed and wakes receiver.
    let completion_guard = CompletionGuard {
        handoff: Arc::clone(&worker_handoff),
        notify: Arc::clone(&worker_notify),
        armed: true,
    };
    let task = tokio::task::spawn_blocking(move || {
        let mut completion_guard = completion_guard;
        if worker_state
            .compare_exchange(PENDING, STARTED, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            return;
        }
        let _ = started_tx.send(());
        let value = op();
        let (published, mut abandoned) = {
            let mut guard = worker_handoff.0.lock().unwrap_or_else(|e| e.into_inner());
            completion_guard.armed = false;
            if matches!(*guard, Handoff::Abandoned(_)) {
                (false, Some(value))
            } else {
                *guard = Handoff::Ready(value);
                (true, None)
            }
        };
        if published {
            // Wake consumer strictly AFTER releasing the handoff mutex.
            worker_notify.notify_one();
            on_published();
            let mut guard = worker_handoff.0.lock().unwrap_or_else(|e| e.into_inner());
            guard = worker_handoff
                .1
                .wait_while(guard, |s| matches!(s, Handoff::Ready(_)))
                .unwrap_or_else(|e| e.into_inner());
            abandoned = match std::mem::replace(&mut *guard, Handoff::Claimed) {
                Handoff::Abandoned(val) => {
                    *guard = Handoff::Abandoned(None);
                    val
                }
                Handoff::Claimed => None,
                other => {
                    *guard = other;
                    None
                }
            };
        }
        if let Some(unclaimed) = abandoned {
            on_abandoned(unclaimed);
        }
    });

    if let Some(dl) = deadline {
        let remaining = dl.saturating_duration_since(Instant::now());
        let timed_out = if remaining.is_zero() {
            true
        } else {
            match tokio::time::timeout(remaining, started_rx).await {
                Ok(Ok(())) => false,
                Ok(Err(_)) => {
                    claim.armed = false;
                    return Err(BlockingStartError::Failed);
                }
                Err(_) => true,
            }
        };
        if timed_out
            && state
                .compare_exchange(PENDING, TIMED_OUT, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
        {
            claim.armed = false;
            task.abort();
            return Err(BlockingStartError::TimedOut);
        }
    }

    loop {
        let notified = result_notify.notified();
        tokio::pin!(notified);
        notified.as_mut().enable();
        {
            let mut guard = handoff.0.lock().unwrap_or_else(|e| e.into_inner());
            match std::mem::replace(&mut *guard, Handoff::Waiting) {
                Handoff::Ready(value) => {
                    *guard = Handoff::Claimed;
                    drop(guard);
                    claim.armed = false;
                    handoff.1.notify_one();
                    return Ok(value);
                }
                Handoff::Failed => {
                    *guard = Handoff::Failed;
                    drop(guard);
                    claim.armed = false;
                    return Err(BlockingStartError::Failed);
                }
                Handoff::Abandoned(val) => {
                    *guard = Handoff::Abandoned(val);
                    drop(guard);
                    claim.armed = false;
                    return Err(BlockingStartError::Failed);
                }
                other => *guard = other,
            }
        }
        notified.await;
    }
}
async fn acquire_with_deadline(
    g: &Gateway,
    sem: &Arc<tokio::sync::Semaphore>,
    deadline: Option<Instant>,
) -> ApiResult<tokio::sync::OwnedSemaphorePermit> {
    if g.0.draining.load(std::sync::atomic::Ordering::Acquire) {
        return Err(unavailable());
    }
    match deadline {
        None => sem.clone().try_acquire_owned().map_err(|e| match e {
            tokio::sync::TryAcquireError::Closed => unavailable(),
            tokio::sync::TryAcquireError::NoPermits => {
                g.0.metrics.pressure.fetch_add(1, Relaxed);
                pressure()
            }
        }),
        Some(dl) => {
            let remaining = dl.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                g.0.metrics.pressure.fetch_add(1, Relaxed);
                return Err(pressure());
            }
            match tokio::time::timeout(remaining, sem.clone().acquire_owned()).await {
                Ok(Ok(permit)) => {
                    if g.0.draining.load(std::sync::atomic::Ordering::Acquire) {
                        return Err(unavailable());
                    }
                    Ok(permit)
                }
                Ok(Err(_)) => Err(unavailable()),
                Err(_) => {
                    g.0.metrics.pressure.fetch_add(1, Relaxed);
                    Err(pressure())
                }
            }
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
    let mut r: Request = serde_json::from_slice(&body).map_err(bad)?;
    r.route_priority(&h, &g.0.model.name).map_err(bad)?;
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
    // Hard-cap concurrent waiting/preparing requests without allowing an unbounded
    // secondary waiter queue to accumulate parsed request bodies in RAM.
    let queue_permit = acquire_with_deadline(&g, &g.0.admit_queue, None).await?;
    let queue_timeout = g.queue_timeout();
    let deadline = (!queue_timeout.is_zero()).then(|| Instant::now() + queue_timeout);
    let prep_permit = acquire_with_deadline(&g, &g.0.preprocessing, deadline).await?;
    let prepared = {
        let g_prep = g.clone();
        match run_blocking_before_start(
            deadline,
            move || {
                let _prep = prep_permit;
                request::prepare_with_loras_and_limit(
                    &g_prep.0.loras,
                    r,
                    chat,
                    &g_prep.0.model,
                    g_prep.0.bounds,
                    g_prep.0.context,
                    g_prep.0.max_tools,
                )
            },
            |_| {},
        )
        .await
        {
            Ok(res) => res.map_err(bad)?,
            Err(BlockingStartError::TimedOut) => {
                g.0.metrics.pressure.fetch_add(1, Relaxed);
                return Err(pressure());
            }
            Err(BlockingStartError::Failed) => return Err(unavailable()),
        }
    };
    let owner = g.scoped(owner, salt.as_deref(), prepared.lora_key.as_deref())?;
    let id = g
        .0
        .next
        .try_update(Relaxed, Relaxed, |x| x.checked_add(1))
        .map_err(|_| unavailable())?;
    let mut pending = Some(prepared);
    let job = loop {
        if g.0.draining.load(std::sync::atomic::Ordering::Acquire) || cancel.load(Relaxed) {
            return Err(unavailable());
        }
        if let Some(dl) = deadline
            && Instant::now() >= dl
        {
            g.0.metrics.pressure.fetch_add(1, Relaxed);
            return Err(pressure());
        }
        let notified = g.0.admit_notify.notified();
        tokio::pin!(notified);
        notified.as_mut().enable();
        let prepared = pending.take().unwrap();
        let attempt = {
            let g_admit = g.clone();
            let owner = owner.clone();
            let cancel_task = cancel.clone();
            match run_blocking_before_start(
                deadline,
                move || {
                    g_admit.try_admit_once(
                        id,
                        owner,
                        prepared,
                        received,
                        req_start,
                        &cancel_task,
                        deadline,
                    )
                },
                |res| {
                    if let Ok(AdmitAttempt::Admitted(mut lease)) = res {
                        lease.release();
                    }
                },
            )
            .await
            {
                Ok(res) => res?,
                Err(BlockingStartError::TimedOut) => {
                    g.0.metrics.pressure.fetch_add(1, Relaxed);
                    return Err(pressure());
                }
                Err(BlockingStartError::Failed) => return Err(unavailable()),
            }
        };
        match attempt {
            AdmitAttempt::Admitted(lease) => break lease,
            AdmitAttempt::Busy(prepared) => {
                pending = Some(*prepared);
                if g.0.draining.load(std::sync::atomic::Ordering::Acquire) || cancel.load(Relaxed)
                {
                    return Err(unavailable());
                }
                let Some(dl) = deadline else {
                    g.0.metrics.pressure.fetch_add(1, Relaxed);
                    return Err(pressure());
                };
                let now = Instant::now();
                if now >= dl {
                    g.0.metrics.pressure.fetch_add(1, Relaxed);
                    return Err(pressure());
                }
                let wait_for = dl
                    .saturating_duration_since(now)
                    .min(Duration::from_millis(50));
                tokio::select! {
                    () = notified.as_mut() => {}
                    () = tokio::time::sleep(wait_for) => {}
                }
            }
        }
    };
    drop(queue_permit);
    drop(waiting);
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
            HeaderValue::from_static("authorization, content-type, x-request-id, x-hdlab-priority"),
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
            // @card internal
            (m.muse_glimmer && hdlab_worker::profile::glimmer_vision(p))
                || hdlab_worker::profile::qwen38_vision(p)
            // @end m.muse_glimmer && hdlab_worker::profile::glimmer_vision(p)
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
    let mut green_ctx_active = false;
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
                    green_ctx_active |= worker.green_ctx_active;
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
    let mut runtime = json!(g.0.runtime);
    runtime["green_ctx_active"] = json!(green_ctx_active);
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
            "active_route": g.0.runtime.active_route,
            "green_ctx_active": green_ctx_active,
            "runtime": runtime,
            "draft_k": g.0.runtime.draft_k,
            "n_verify_cap": g.0.runtime.n_verify_cap,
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
        "hdlab_queue_depth {}\nhdlab_admitted_rows_total {}\nhdlab_tokens_total {tokens}\nhdlab_tokens_per_second {}\nhdlab_ttft_us_sum {}\nhdlab_itl_us_sum {}\nhdlab_cache_hits_total {}\nhdlab_pressure_total {}\nhdlab_faults_total {}\nhdlab_draft_accepted_total {}\nhdlab_checkpoint_ttl_reclaims_total {}\nhdlab_checkpoint_pressure_reclaims_total {}\nhdlab_checkpoint_pressure_paused {}\n",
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
    let mut hbm_bytes = 0u64;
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
        hbm_bytes += worker.prior_hbm_bytes + stats.hbm_bytes;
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
            ("slot_verify_steps_total", stats.slot_verify_steps),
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
            ("checkpoint_save_rejected_total", ckpt.save_rejected),
        ] {
            result.push_str(&format!("hdlab_{name}{{replica=\"{i}\"}} {value}\n"));
        }
    }
    result.push_str(&format!("hdlab_hbm_bytes_total {hbm_bytes}\n"));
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
            teardowns: Teardowns::default(),
            model: Model::mock().unwrap(),
            context: 4096,
            public: true,
            pm_enabled: true,
            runtime: RuntimeConfig::from_profile(None),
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
            admit_queue: Arc::new(tokio::sync::Semaphore::new(16)),
            preprocessing: Arc::new(tokio::sync::Semaphore::new(1)),
            admit_notify: Arc::new(tokio::sync::Notify::new()),
            queue_timeout_ms: AtomicU64::new(0),
            max_tools: 256,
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

#[cfg(test)]
mod blocking_start_tests {
    use super::{
        BlockingStartError, run_blocking_before_start, run_blocking_before_start_with_hook,
    };
    use std::sync::{
        Arc, Barrier, Mutex,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    };
    use std::time::{Duration, Instant};

    #[test]
    fn blocking_start_times_out_when_pool_saturated_without_running_op() {
        let rt = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(1)
            .max_blocking_threads(1)
            .enable_all()
            .build()
            .unwrap();
        rt.block_on(async {
            let entered = Arc::new(Barrier::new(2));
            let release = Arc::new(Barrier::new(2));
            let e = Arc::clone(&entered);
            let r = Arc::clone(&release);
            let hog = tokio::task::spawn_blocking(move || {
                e.wait();
                r.wait();
            });
            entered.wait();

            let ran = Arc::new(AtomicBool::new(false));
            let ran_w = Arc::clone(&ran);
            let deadline = Some(Instant::now() + Duration::from_millis(80));
            let start = Instant::now();
            let res = run_blocking_before_start(
                deadline,
                move || {
                    ran_w.store(true, Ordering::SeqCst);
                    1usize
                },
                |_| {},
            )
            .await;
            assert_eq!(res, Err(BlockingStartError::TimedOut));
            assert!(start.elapsed() < Duration::from_millis(500));

            release.wait();
            hog.await.unwrap();
            tokio::time::sleep(Duration::from_millis(20)).await;
            assert!(!ran.load(Ordering::SeqCst), "timed-out op must never execute");
        });
    }

    #[test]
    fn blocking_start_does_not_abort_long_execution_after_start() {
        let rt = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(1)
            .max_blocking_threads(2)
            .enable_all()
            .build()
            .unwrap();
        rt.block_on(async {
            let deadline = Some(Instant::now() + Duration::from_millis(60));
            let res = run_blocking_before_start(
                deadline,
                || {
                    std::thread::sleep(Duration::from_millis(180));
                    42usize
                },
                |_| panic!("completed operation must not be treated as abandoned"),
            )
            .await;
            assert_eq!(res, Ok(42));
        });
    }

    #[test]
    fn blocking_start_abandoned_before_delivery_runs_sync_before_exit() {
        let rt = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(1)
            .max_blocking_threads(1)
            .enable_all()
            .build()
            .unwrap();
        rt.block_on(async {
            let started = Arc::new(Barrier::new(2));
            let proceed = Arc::new(Barrier::new(2));
            let cleaned = Arc::new(AtomicBool::new(false));
            let cleaned_before_next_task = Arc::new(AtomicBool::new(false));

            let s = Arc::clone(&started);
            let p = Arc::clone(&proceed);
            let c = Arc::clone(&cleaned);
            let mut fut = Box::pin(run_blocking_before_start(
                Some(Instant::now() + Duration::from_secs(5)),
                move || {
                    s.wait();
                    p.wait();
                    1usize
                },
                move |_| {
                    c.store(true, Ordering::SeqCst);
                },
            ));

            let waker = std::task::Waker::noop();
            let mut cx = std::task::Context::from_waker(waker);
            assert!(fut.as_mut().poll(&mut cx).is_pending());
            started.wait();

            let c_check = Arc::clone(&cleaned);
            let order_ok = Arc::clone(&cleaned_before_next_task);
            let sentinel = tokio::task::spawn_blocking(move || {
                order_ok.store(c_check.load(Ordering::SeqCst), Ordering::SeqCst);
            });

            drop(fut);
            proceed.wait();
            sentinel.await.unwrap();
            assert!(
                cleaned_before_next_task.load(Ordering::SeqCst),
                "cleanup must complete synchronously before producer exits blocking thread"
            );
        });
    }

    #[test]
    fn blocking_start_abandoned_after_delivery_before_consume_runs_sync_before_exit() {
        let rt = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(1)
            .max_blocking_threads(1)
            .enable_all()
            .build()
            .unwrap();
        rt.block_on(async {
            let op_gate = Arc::new(Barrier::new(2));
            let published = Arc::new(Barrier::new(2));
            let producer_tid = Arc::new(Mutex::new(None));
            let cleanup_tid = Arc::new(Mutex::new(None));
            let cleaned = Arc::new(AtomicBool::new(false));
            let cleaned_before_next_task = Arc::new(AtomicBool::new(false));

            let gate_w = Arc::clone(&op_gate);
            let prod_tid_w = Arc::clone(&producer_tid);
            let clean_tid_w = Arc::clone(&cleanup_tid);
            let c = Arc::clone(&cleaned);
            let pub_w = Arc::clone(&published);
            let mut fut = Box::pin(run_blocking_before_start_with_hook(
                None,
                move || {
                    *prod_tid_w.lock().unwrap() = Some(std::thread::current().id());
                    gate_w.wait();
                    7usize
                },
                move |v| {
                    assert_eq!(v, 7);
                    *clean_tid_w.lock().unwrap() = Some(std::thread::current().id());
                    c.store(true, Ordering::SeqCst);
                },
                move || {
                    pub_w.wait();
                },
            ));

            // Poll once while op() is blocked on op_gate: guaranteed Pending.
            let waker = std::task::Waker::noop();
            let mut cx = std::task::Context::from_waker(waker);
            assert!(fut.as_mut().poll(&mut cx).is_pending());

            // Release op() and synchronize strictly on post-Ready publication.
            op_gate.wait();
            published.wait();

            let c_check = Arc::clone(&cleaned);
            let order_ok = Arc::clone(&cleaned_before_next_task);
            let sentinel = tokio::task::spawn_blocking(move || {
                order_ok.store(c_check.load(Ordering::SeqCst), Ordering::SeqCst);
            });

            drop(fut);
            tokio::time::timeout(Duration::from_secs(2), sentinel)
                .await
                .expect("producer hung after post-delivery cancellation")
                .unwrap();
            assert!(
                cleaned_before_next_task.load(Ordering::SeqCst),
                "post-delivery cancellation must synchronously release on producer thread before exit"
            );
            assert_eq!(
                *cleanup_tid.lock().unwrap(),
                *producer_tid.lock().unwrap(),
                "post-delivery cleanup must execute on the exact producer blocking thread"
            );
        });
    }

    fn verify_runtime_shutdown_reclaims_unconsumed(multi_thread: bool) {
        let rt = if multi_thread {
            tokio::runtime::Builder::new_multi_thread()
                .worker_threads(1)
                .max_blocking_threads(1)
                .enable_all()
                .build()
                .unwrap()
        } else {
            tokio::runtime::Builder::new_current_thread()
                .max_blocking_threads(1)
                .enable_all()
                .build()
                .unwrap()
        };

        let op_gate = Arc::new(Barrier::new(2));
        let published = Arc::new(Barrier::new(2));
        let producer_tid = Arc::new(Mutex::new(None));
        let cleanup_tid = Arc::new(Mutex::new(None));
        let cleanup_count = Arc::new(AtomicUsize::new(0));

        let gate_w = Arc::clone(&op_gate);
        let prod_tid_w = Arc::clone(&producer_tid);
        let clean_tid_w = Arc::clone(&cleanup_tid);
        let count_w = Arc::clone(&cleanup_count);
        let pub_w = Arc::clone(&published);

        let mut fut = rt.block_on(async move {
            let mut fut = Box::pin(run_blocking_before_start_with_hook(
                None,
                move || {
                    *prod_tid_w.lock().unwrap() = Some(std::thread::current().id());
                    gate_w.wait();
                    9usize
                },
                move |v| {
                    assert_eq!(v, 9);
                    *clean_tid_w.lock().unwrap() = Some(std::thread::current().id());
                    count_w.fetch_add(1, Ordering::SeqCst);
                },
                move || {
                    pub_w.wait();
                },
            ));
            let waker = std::task::Waker::noop();
            let mut cx = std::task::Context::from_waker(waker);
            assert!(fut.as_mut().poll(&mut cx).is_pending());
            fut
        });

        // Allow op() to complete and publish Handoff::Ready(9) while `fut` is
        // retained without polling or dropping.
        op_gate.wait();
        published.wait();

        // Drop the Tokio runtime BEFORE dropping `fut`. Runtime destruction must
        // reclaim Ready(9) via ShutdownGuard and finish promptly without hang.
        let (done_tx, done_rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            drop(rt);
            let _ = done_tx.send(());
        });
        done_rx
            .recv_timeout(Duration::from_secs(3))
            .expect("Runtime::drop hung waiting on blocking producer with retained future");

        assert_eq!(cleanup_count.load(Ordering::SeqCst), 1);
        assert_eq!(*cleanup_tid.lock().unwrap(), *producer_tid.lock().unwrap());

        // Polling or dropping the retained future afterwards must fail closed
        // without double-releasing ownership.
        let waker = std::task::Waker::noop();
        let mut cx = std::task::Context::from_waker(waker);
        assert_eq!(
            fut.as_mut().poll(&mut cx),
            std::task::Poll::Ready(Err(BlockingStartError::Failed))
        );
        drop(fut);
        assert_eq!(cleanup_count.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn blocking_start_reclaims_unconsumed_value_on_multithread_shutdown() {
        verify_runtime_shutdown_reclaims_unconsumed(true);
    }

    #[test]
    fn blocking_start_reclaims_unconsumed_value_on_current_thread_shutdown() {
        verify_runtime_shutdown_reclaims_unconsumed(false);
    }

    #[test]
    fn blocking_start_reports_failure_when_op_panics() {
        let rt = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(1)
            .max_blocking_threads(1)
            .enable_all()
            .build()
            .unwrap();
        rt.block_on(async {
            let res = run_blocking_before_start(
                Some(Instant::now() + Duration::from_secs(2)),
                || -> usize { panic!("intentional blocking panic") },
                |_| panic!("panicking op produced no value"),
            )
            .await;
            assert_eq!(res, Err(BlockingStartError::Failed));
        });
    }
}
