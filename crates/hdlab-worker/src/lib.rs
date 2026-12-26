#![deny(warnings)]
pub use hdlab_sys::timetable;
mod adaptive;
use adaptive::AdaptiveDraftController;
pub use adaptive::DraftGate;
mod batch;
mod bundles;
mod connection;
pub mod dspark;
mod guard;
pub mod profile;
mod ring;
mod vram;
#[cfg(windows)]
mod win32;
mod wire;
use anyhow::{Context, Result, bail, ensure};
use batch::{Delivery, Input};
use bundles::Bundles;
use connection::Connection;
pub use hdlab_core::state::MediaTag;
use hdlab_core::state::{media_for_prefix, media_prefix_matches};
use hdlab_core::{
    launch::{HDLAB_FEATURE_VRAM_PREFIX_CACHE, Launch, PrefixCacheMode},
    sampling::Draw,
    scheduler::{KvAdmission, KvWatermarks, Lane, Scheduler, Work},
    state::{BundleHeader, Execution, Identity, Namespace},
};
use hdlab_sys::files::{self, FileExt};
use hdlab_sys::{
    Backend, ChaosMockBackend, HDLAB_NO_POS, OffloadC, PageRefC, SamplerC, SlotStepDescC,
};
pub use ring::BatchStats;
use ring::{Endpoint, MAX_BYTES, Message};
use std::fs::File;
#[cfg(windows)]
use std::os::windows::process::CommandExt;
#[cfg(unix)]
use std::os::{
    fd::{AsFd, AsRawFd},
    unix::process::CommandExt,
};
use std::{
    collections::{HashMap, HashSet},
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    sync::{
        Arc, Mutex, Weak,
        atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering},
    },
    time::{Duration, Instant},
};
pub use vram::VramStats;
use vram::{VramEntry, VramPrefixCache};
pub use wire::ImageSpan;

const READY: u64 = 1;
const HEARTBEAT: u64 = 2;
const BEGIN: u64 = 3;
const PREFILL: u64 = 4;
const TOKEN: u64 = 5;
const ABORT: u64 = 6;
const SHUTDOWN: u64 = 7;
const PRESSURE: u64 = 8;
const STALL: u64 = 9;
const SAVE: u64 = 10;
const RESTORE: u64 = 11;
const SEED: u64 = 12;
const BEGIN_PM: u64 = 13;
const CHAIN: u64 = 14;
const CACHE_MASK: u64 = 15;
const PIPE: u64 = 16;
const CREDIT: u64 = 17;
const RECLAIM: u64 = 18;
const VRAM_SAVE: u64 = 19;
const VRAM_RESTORE: u64 = 20;
const VRAM_INFO: u64 = 21;
const POSITION: u64 = 22;
const VRAM_RECLAIM: u64 = 23;
pub const HDLAB_FEATURE_VRAM_STATE_RAM: u64 = 1 << 12;
const DEFAULT_CHECKPOINT_BUDGET_BYTES: u64 = 8 << 30;
fn operation(op: u64) -> &'static str {
    match op {
        TOKEN | PIPE | CREDIT => "op=TOKEN",
        CHAIN => "op=CHAIN",
        PREFILL => "op=PREFILL",
        BEGIN | BEGIN_PM => "op=BEGIN",
        ABORT => "op=ABORT",
        SHUTDOWN => "op=SHUTDOWN",
        SAVE => "op=SAVE",
        VRAM_SAVE => "op=VRAM_SAVE",
        VRAM_RESTORE => "op=VRAM_RESTORE",
        RESTORE => "op=RESTORE",
        SEED => "op=SEED",
        RECLAIM => "op=RECLAIM",
        VRAM_RECLAIM => "op=VRAM_RECLAIM",
        _ => "op=CONTROL",
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct CheckpointStats {
    pub live_bytes: u64,
    pub budget_bytes: u64,
    pub slots_used: u64,
    pub evictions: u64,
    pub skipped_budget: u64,
}

#[derive(Clone)]
struct CheckpointSlot {
    /// `None` while reserved by an in-flight `SAVE` or `RECLAIM` RPC.
    weak: Option<Weak<Checkpoint>>,
    /// Backing bytes currently allocated (or reserved) in the memfd for this slot.
    bytes: u64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HostMemoryStatus {
    pub host_available_bytes: Option<u64>,
    pub host_total_bytes: Option<u64>,
    pub cgroup_available_bytes: Option<u64>,
    pub cgroup_limit_bytes: Option<u64>,
}

#[cfg(target_os = "linux")]
fn cgroup_mem_status() -> Option<(u64, u64)> {
    let read_u64 = |path: &str| -> Option<u64> {
        let s = std::fs::read_to_string(path).ok()?;
        let t = s.trim();
        if t == "max" {
            return None;
        }
        t.parse::<u64>().ok()
    };
    let read_stat_key = |path: &str, key: &str| -> u64 {
        let Ok(text) = std::fs::read_to_string(path) else {
            return 0;
        };
        for line in text.lines() {
            let mut it = line.split_whitespace();
            if it.next() == Some(key) {
                return it.next().and_then(|v| v.parse::<u64>().ok()).unwrap_or(0);
            }
        }
        0
    };
    if let Some(limit) = read_u64("/sys/fs/cgroup/memory.max") {
        let cur = read_u64("/sys/fs/cgroup/memory.current").unwrap_or(0);
        let reclaimable = read_stat_key("/sys/fs/cgroup/memory.stat", "inactive_file");
        let avail = limit
            .saturating_sub(cur)
            .saturating_add(reclaimable)
            .min(limit);
        return Some((avail, limit));
    }
    if let Some(limit) = read_u64("/sys/fs/cgroup/memory/memory.limit_in_bytes") {
        if limit < (1u64 << 60) {
            let cur = read_u64("/sys/fs/cgroup/memory/memory.usage_in_bytes").unwrap_or(0);
            let reclaimable =
                read_stat_key("/sys/fs/cgroup/memory/memory.stat", "total_inactive_file");
            let avail = limit
                .saturating_sub(cur)
                .saturating_add(reclaimable)
                .min(limit);
            return Some((avail, limit));
        }
    }
    None
}

#[cfg(target_os = "linux")]
pub fn host_memory_status() -> HostMemoryStatus {
    let mut host_available_bytes = None;
    let mut host_total_bytes = None;
    if let Ok(text) = std::fs::read_to_string("/proc/meminfo") {
        for line in text.lines() {
            if let Some(rest) = line.strip_prefix("MemTotal:") {
                if let Some(kb) = rest
                    .split_whitespace()
                    .next()
                    .and_then(|s| s.parse::<u64>().ok())
                {
                    host_total_bytes = kb.checked_mul(1024);
                }
            } else if let Some(rest) = line.strip_prefix("MemAvailable:") {
                if let Some(kb) = rest
                    .split_whitespace()
                    .next()
                    .and_then(|s| s.parse::<u64>().ok())
                {
                    host_available_bytes = kb.checked_mul(1024);
                }
            }
            if host_total_bytes.is_some() && host_available_bytes.is_some() {
                break;
            }
        }
    }
    let (cgroup_available_bytes, cgroup_limit_bytes) = match cgroup_mem_status() {
        Some((avail, limit)) => (Some(avail), Some(limit)),
        None => (None, None),
    };
    HostMemoryStatus {
        host_available_bytes,
        host_total_bytes,
        cgroup_available_bytes,
        cgroup_limit_bytes,
    }
}

#[cfg(not(target_os = "linux"))]
pub fn host_memory_status() -> HostMemoryStatus {
    HostMemoryStatus::default()
}

fn host_mem_available_bytes() -> Option<u64> {
    let st = host_memory_status();
    match (st.host_available_bytes, st.cgroup_available_bytes) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (a, b) => a.or(b),
    }
}

fn wants_vram_state_ram(launch: &Launch) -> bool {
    if !launch.vram_prefix_cache_enabled() {
        return false;
    }
    if let Ok(raw) = std::env::var("HDLAB_VRAM_STATE_OFFLOAD") {
        match raw.trim().to_ascii_lowercase().as_str() {
            "0" | "false" | "off" | "no" => return false,
            "1" | "true" | "on" | "yes" => return true,
            _ => {}
        }
    }
    launch.profile().is_some_and(|p| p.glimmer())
}

fn resolve_checkpoint_budget(launch: &Launch) -> u64 {
    if !launch.ram_checkpoint_offload_enabled() && !wants_vram_state_ram(launch) {
        return 0;
    }
    if let Ok(raw) = std::env::var("HDLAB_CHECKPOINT_BUDGET_MIB") {
        match raw.trim().parse::<u64>() {
            Ok(mib) => {
                let budget = mib.saturating_mul(1 << 20);
                eprintln!(
                    "hdlab-worker: checkpoint_budget_mib={} (env override)",
                    budget >> 20
                );
                return budget;
            }
            Err(_) => {
                eprintln!("hdlab-worker: ignoring invalid HDLAB_CHECKPOINT_BUDGET_MIB={raw:?}");
            }
        }
    }
    if !launch.live() {
        return launch
            .profile()
            .and_then(|p| p.checkpoint_budget_bytes)
            .unwrap_or(u64::MAX);
    }
    let base = launch
        .profile()
        .and_then(|p| p.checkpoint_budget_bytes)
        .unwrap_or(DEFAULT_CHECKPOINT_BUDGET_BYTES);
    let mem_avail = host_mem_available_bytes();
    let budget = match mem_avail {
        Some(avail) if avail < (2 << 30) => 0,
        Some(avail) => base.min(avail / 4),
        None => base,
    };
    eprintln!(
        "hdlab-worker: checkpoint_budget_mib={} mem_avail_mib={}",
        budget >> 20,
        mem_avail.map_or(0, |v| v >> 20)
    );
    budget
}

const PUNCH_CHUNK_BYTES: u64 = 64 << 20;

#[derive(Clone, Copy)]
struct PunchJob {
    req_id: u64,
    opcode: u64,
    slot: u64,
    offset: u64,
    len: u64,
    prev_bytes: u64,
    last: bool,
}

#[derive(Clone, Copy)]
struct PunchDone {
    req_id: u64,
    opcode: u64,
    slot: u64,
    ok: bool,
    freed: u64,
    last: bool,
}

struct Puncher {
    tx: std::sync::mpsc::SyncSender<PunchJob>,
    rx: std::sync::mpsc::Receiver<PunchDone>,
    in_flight: usize,
    reply_freed: u64,
    failed_slots: Vec<u64>,
}

impl Puncher {
    fn start(file: File, cap: usize) -> Self {
        let cap = cap.max(16);
        let (tx, job_rx) = std::sync::mpsc::sync_channel::<PunchJob>(cap);
        let (done_tx, rx) = std::sync::mpsc::sync_channel::<PunchDone>(cap);
        std::thread::spawn(move || {
            while let Ok(job) = job_rx.recv() {
                let mut ok = true;
                let mut pos = 0u64;
                while pos < job.len {
                    let span = (job.len - pos).min(PUNCH_CHUNK_BYTES);
                    if let Err(err) = hdlab_sys::files::punch_hole(&file, job.offset + pos, span) {
                        eprintln!(
                            "hdlab-worker: async punch_hole failed (slot={}, off={}, len={}): {err}",
                            job.slot,
                            job.offset + pos,
                            span
                        );
                        ok = false;
                        break;
                    }
                    pos += span;
                }
                let freed = if ok { job.prev_bytes } else { 0 };
                let _ = done_tx.send(PunchDone {
                    req_id: job.req_id,
                    opcode: job.opcode,
                    slot: job.slot,
                    ok,
                    freed,
                    last: job.last,
                });
            }
        });
        Self {
            tx,
            rx,
            in_flight: 0,
            reply_freed: 0,
            failed_slots: Vec::new(),
        }
    }

    fn send(&mut self, job: PunchJob) -> Result<()> {
        self.tx.send(job).context("puncher stopped")?;
        self.in_flight += 1;
        Ok(())
    }

    fn drain(
        &mut self,
        mut bundles: Option<&mut Bundles>,
        mut state_pool: Option<&mut bundles::StatePool>,
        ep: &mut Endpoint,
    ) -> Result<()> {
        while let Ok(done) = self.rx.try_recv() {
            self.in_flight = self.in_flight.saturating_sub(1);
            if done.slot != u64::MAX {
                if done.opcode == VRAM_RECLAIM {
                    if let Some(pool) = state_pool.as_deref_mut() {
                        pool.finish_reclaim(done.slot, done.ok);
                    }
                } else if let Some(b) = bundles.as_deref_mut() {
                    b.finish_reclaim(done.slot, done.ok);
                }
                if done.ok {
                    self.reply_freed = self.reply_freed.saturating_add(done.freed);
                } else {
                    self.failed_slots.push(done.slot);
                }
            }
            if done.last {
                let freed = self.reply_freed;
                self.reply_freed = 0;
                if self.failed_slots.is_empty() {
                    ep.respond(done.req_id, done.opcode, &freed.to_le_bytes())?;
                } else {
                    let mut reply = Vec::with_capacity((1 + self.failed_slots.len()) * 8);
                    reply.extend_from_slice(&freed.to_le_bytes());
                    for slot in self.failed_slots.drain(..) {
                        reply.extend_from_slice(&slot.to_le_bytes());
                    }
                    ep.respond(done.req_id, done.opcode, &reply)?;
                }
            }
        }
        Ok(())
    }
}
const CONTEXT: u64 = 1_048_576;
/// The catalog owns the strong references. A slot in the SHM store cannot
/// be overwritten while a reader or a pinned entry still references it.
pub struct Checkpoint {
    generation: u64,
    header: BundleHeader,
    owner: Namespace,
    index: usize,
    version: u64,
    prefix: Box<[u32]>,
    media: Box<[MediaTag]>,
    shm_bytes: u64,
}
impl Checkpoint {
    pub fn header(&self) -> BundleHeader {
        self.header
    }
    pub fn shm_bytes(&self) -> u64 {
        self.shm_bytes
    }
    pub fn generation(&self) -> u64 {
        self.generation
    }
    pub fn len_tokens(&self) -> usize {
        self.prefix.len()
    }
    pub fn matches(
        &self,
        worker: &Worker,
        ns: Namespace,
        prompt: &[u32],
        media: &[MediaTag],
    ) -> bool {
        self.generation == worker.generation
            && self.header.same_layout(worker.header)
            && self.owner == ns
            && self.prefix.len() < prompt.len()
            && prompt.starts_with(&self.prefix)
            && media_prefix_matches(&self.media, self.prefix.len(), media)
    }
    pub fn is_strict_prefix_of(&self, other: &Checkpoint) -> bool {
        self.generation == other.generation
            && self.owner == other.owner
            && self.header.same_layout(other.header)
            && self.prefix.len() < other.prefix.len()
            && other.prefix.starts_with(&self.prefix)
            && media_prefix_matches(&self.media, self.prefix.len(), &other.media)
    }
    fn wire(&self) -> [u8; 33] {
        let mut dst = [0u8; 33];
        dst[..8].copy_from_slice(&(self.index as u64).to_le_bytes());
        dst[8..16].copy_from_slice(&self.version.to_le_bytes());
        dst[16..24].copy_from_slice(&(self.prefix.len() as u64).to_le_bytes());
        dst[32] = self.header.root_parity();
        // The backend persists and checks bundle_id in every rank image.
        let key = self.header.prefix_identity(Identity::digest(&[
            &dst[..24],
            &wire::encode(&self.prefix),
            &dst[32..],
        ]));
        let id = u64::from_le_bytes(key.0[..8].try_into().unwrap()).max(1);
        dst[24..32].copy_from_slice(&id.to_le_bytes());
        dst
    }
}
const TIMEOUT: Duration = Duration::from_millis(90);
const LIVE_TIMEOUT: Duration = Duration::from_secs(120);
pub const CHILD_FLAG: &str = "--backend-worker";

const MAX_PREFILL_CHUNK: u32 = 4096;

fn live_timeout() -> Duration {
    let secs = std::env::var("HDLAB_WORKER_TIMEOUT_SECS")
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        .map(|s| s.clamp(5, 86_400))
        .unwrap_or(LIVE_TIMEOUT.as_secs());
    Duration::from_secs(secs)
}

fn resolved_prefill_chunk(launch: &Launch) -> u32 {
    let raw = launch
        .profile()
        .map_or(ChaosMockBackend::MAX_ROWS.min(512), |p| p.chunk_tokens);
    let ipc_cap = (MAX_BYTES / 4) as u32;
    let max_chunk = std::env::var("HDLAB_MAX_PREFILL_CHUNK")
        .ok()
        .and_then(|v| v.trim().parse::<u32>().ok())
        .filter(|&v| v >= 64)
        .unwrap_or_else(|| if launch.live() && raw > MAX_PREFILL_CHUNK { raw } else { MAX_PREFILL_CHUNK });
    let cap = if launch.live() {
        max_chunk.min(ipc_cap)
    } else {
        max_chunk.min(ChaosMockBackend::MAX_ROWS).min(ipc_cap)
    };
    (raw.min(cap) / 64 * 64).max(64)
}

struct Rollback<F: FnOnce()>(Option<F>);
impl<F: FnOnce()> Rollback<F> {
    fn commit(mut self) {
        self.0.take();
    }
}
impl<F: FnOnce()> Drop for Rollback<F> {
    fn drop(&mut self) {
        if let Some(f) = self.0.take() {
            f()
        }
    }
}
fn reap_failed(process: &mut Child) {
    let _ = process.kill();
    let _ = process.wait();
}

fn apply_ready_features(launch: &mut Launch, ready: &[u8]) -> Result<()> {
    let features = match ready.len() {
        48 => 0,
        56 => u64::from_le_bytes(ready[48..].try_into()?),
        _ => bail!("invalid ready length"),
    };
    if launch.vram_prefix_cache_enabled() && features & HDLAB_FEATURE_VRAM_PREFIX_CACHE == 0 {
        launch.set_mode(if launch.prefix_cache_mode() == PrefixCacheMode::VramRam {
            PrefixCacheMode::Ram
        } else {
            PrefixCacheMode::Off
        })
    }
    Ok(())
}
#[test]
fn legacy_ready_preserves_requested_ram() -> Result<()> {
    for n in [48, 56] {
        let mut launch = Launch::Mock(Default::default());
        apply_ready_features(&mut launch, &vec![0; n])?;
        assert_eq!(launch.prefix_cache_mode(), PrefixCacheMode::Off);
        launch.set_mode(PrefixCacheMode::VramRam);
        apply_ready_features(&mut launch, &vec![0; n])?;
        assert_eq!(launch.prefix_cache_mode(), PrefixCacheMode::Ram);
    }
    let mut launch = Launch::Mock(Default::default());
    let mut ready = [0; 56];
    ready[48..].copy_from_slice(&HDLAB_FEATURE_VRAM_PREFIX_CACHE.to_le_bytes());
    apply_ready_features(&mut launch, &ready)?;
    assert!(launch.vram_prefix_cache_enabled());
    assert!(apply_ready_features(&mut launch, &ready[..52]).is_err());
    Ok(())
}

pub struct Worker {
    tail_pages: u64,
    vision_page_bytes: u64,
    connection: Connection,
    path: PathBuf,
    generation: u64,
    tp: usize,
    capacity: u32,
    launch: Launch,
    lookahead: bool,
    vocab: u32,
    context: u32,
    watermarks: KvWatermarks,
    vram_cache: Mutex<VramPrefixCache>,
    state_count: usize,
    state_ram_slots: usize,
    state_ram_slot_bytes: u64,
    admission: Mutex<KvAdmission>,
    active_count: AtomicU32,
    free_pages: AtomicU32,
    total_pages: AtomicU32,
    header: BundleHeader,
    checkpoints: Mutex<Vec<CheckpointSlot>>,
    checkpoint_base_bytes: u64,
    checkpoint_page_bytes: u64,
    checkpoint_budget_bytes: AtomicU64,
    checkpoint_pressure_paused: AtomicBool,
    checkpoint_evictions: AtomicU64,
    checkpoint_skipped_budget: AtomicU64,
    reclaim_lock: Mutex<()>,
    reclaim_seq: AtomicU64,
    cached_mask: Arc<[u32]>,
}
impl Worker {
    pub fn spawn(path: &Path, generation: u64, tp: usize, capacity: u32) -> Result<Self> {
        Self::spawn_configured(
            path,
            generation,
            tp,
            capacity,
            Execution::default(),
            KvWatermarks::default(),
        )
    }
    pub fn spawn_configured(
        path: &Path,
        generation: u64,
        tp: usize,
        capacity: u32,
        execution: Execution,
        watermarks: KvWatermarks,
    ) -> Result<Self> {
        Self::spawn_launch(
            path,
            generation,
            tp,
            capacity,
            Launch::Mock(execution),
            watermarks,
        )
    }
    pub fn spawn_launch(
        path: &Path,
        generation: u64,
        tp: usize,
        capacity: u32,
        launch: Launch,
        watermarks: KvWatermarks,
    ) -> Result<Self> {
        let mut launch = launch;
        launch.set_mode(
            launch
                .prefix_cache_mode()
                .for_topology(tp, launch.execution().cp_kv_degree),
        );
        launch.validate(tp.try_into()?, capacity)?;
        #[cfg(windows)]
        ensure!(
            !needs_device_ring(&launch),
            "qwen38 DeviceRing (non-dflash2) is unsupported on Windows"
        );
        ensure!(
            !launch.live() || hdlab_sys::NATIVE_BACKEND,
            "live serving requires a build linked with HDLAB_BACKEND_LIB_DIR"
        );
        let execution = launch.execution();
        watermarks.validate()?;
        #[cfg(windows)]
        win32::join_job()?;
        let (mut endpoint, file) = Endpoint::fresh(generation)?;
        let mut command = Command::new(path);
        #[cfg(unix)]
        command.process_group(0).stdin(Stdio::from(file));
        #[cfg(windows)]
        command
            .creation_flags(win32::CREATE_NEW_PROCESS_GROUP)
            .stdin(Stdio::piped());
        let mut process = command
            .arg(CHILD_FLAG)
            .arg(std::process::id().to_string())
            .arg(generation.to_string())
            .arg(tp.to_string())
            .arg(capacity.to_string())
            .arg(launch.encode()?)
            .env_remove("HDLAB_API_KEY")
            .spawn()?;
        #[cfg(windows)]
        win32::verify_in_job(&process)
            .and_then(|()| win32::bootstrap(&mut process, &file))
            .inspect_err(|_| reap_failed(&mut process))?;
        let timeout = Duration::from_secs(if launch.live() {
            std::env::var("HDLAB_BOOT_TIMEOUT_SECS")
                .ok()
                .and_then(|value| value.parse::<u64>().ok())
                .unwrap_or(900)
                .max(5)
        } else {
            5
        });
        let handshake = Self::wait(&mut endpoint, &mut process, timeout).and_then(|msg| {
            ensure!(
                msg.id == 0
                    && msg.opcode == READY
                    && matches!(msg.data.len(), 48 | 56 | 64)
                    && msg.data[..8] == generation.to_le_bytes(),
                "invalid ready handshake"
            );
            apply_ready_features(&mut launch, &msg.data[..msg.data.len().min(56)])?;
            let (tail_pages, vision_page_bytes) = if msg.data.len() == 64 {
                (
                    u64::from(u32::from_le_bytes(msg.data[56..60].try_into()?)),
                    u64::from(u32::from_le_bytes(msg.data[60..64].try_into()?)),
                )
            } else {
                (0, 0)
            };
            let layout = u64::from_le_bytes(msg.data[8..16].try_into()?);
            let pages = u64::from_le_bytes(msg.data[16..24].try_into()?);
            let vocab = u32::from_le_bytes(msg.data[24..28].try_into()?);
            let context = u32::from_le_bytes(msg.data[28..32].try_into()?);
            let ckpt_base = u64::from_le_bytes(msg.data[32..40].try_into()?);
            let ckpt_page = u64::from_le_bytes(msg.data[40..48].try_into()?);
            ensure!(
                vocab > 0
                    && context > 0
                    && tail_pages <= pages
                    && (tail_pages == 0 || vision_page_bytes > 0)
            );
            ensure!(layout != 0);
            let header = BundleHeader::new(layout, generation, tp as u32, execution);
            Ok((
                header,
                KvAdmission::for_layout(pages, watermarks, header)?,
                tail_pages,
                vision_page_bytes,
                vocab,
                context,
                ckpt_base,
                ckpt_page,
            ))
        });
        let (
            header,
            admission,
            tail_pages,
            vision_page_bytes,
            vocab,
            context,
            checkpoint_base_bytes,
            checkpoint_page_bytes,
        ) = handshake.inspect_err(|_| reap_failed(&mut process))?;
        let checkpoint_budget = resolve_checkpoint_budget(&launch);
        let connection = Connection::new(
            endpoint,
            process,
            if launch.live() { live_timeout() } else { TIMEOUT },
        )?;
        let (state_count, state_ram_slots, state_ram_slot_bytes) =
            if launch.vram_prefix_cache_enabled() {
                let reply = connection.call(0, VRAM_INFO, &[])?;
                match reply.data.len() {
                    8 => (
                        usize::try_from(u64::from_le_bytes(reply.data.as_slice().try_into()?))?,
                        0,
                        0,
                    ),
                    24 => (
                        usize::try_from(u64::from_le_bytes(reply.data[..8].try_into()?))?,
                        usize::try_from(u64::from_le_bytes(reply.data[8..16].try_into()?))?,
                        u64::from_le_bytes(reply.data[16..24].try_into()?),
                    ),
                    _ => bail!("invalid VRAM_INFO reply length"),
                }
            } else {
                (0, 0, 0)
            };
        let checkpoint_budget = if launch.ram_checkpoint_offload_enabled() || state_ram_slots > 0 {
            checkpoint_budget
        } else {
            0
        };
        Ok(Self {
            connection,
            tail_pages,
            vision_page_bytes,
            state_count,
            state_ram_slots,
            state_ram_slot_bytes,
            vram_cache: Mutex::new(VramPrefixCache::with_state_config(
                header.layout_id(),
                state_count as u64,
                state_ram_slots,
                state_ram_slot_bytes,
            )),
            path: path.into(),
            generation,
            tp,
            capacity,
            lookahead: !launch
                .profile()
                .is_some_and(|p| p.dspark() && (!launch.live() || !DraftGate::new(p).enabled())),
            launch,
            vocab,
            context,
            watermarks,
            free_pages: AtomicU32::new(admission.free_pages().try_into()?),
            total_pages: AtomicU32::new(admission.free_pages().try_into()?),
            active_count: AtomicU32::new(admission.active()),
            admission: Mutex::new(admission),
            header,
            checkpoints: Mutex::new(vec![
                CheckpointSlot {
                    weak: Some(Weak::new()),
                    bytes: 0,
                };
                capacity as usize * 2
            ]),
            checkpoint_base_bytes,
            checkpoint_page_bytes,
            checkpoint_budget_bytes: AtomicU64::new(checkpoint_budget),
            checkpoint_pressure_paused: AtomicBool::new(false),
            checkpoint_evictions: AtomicU64::new(0),
            checkpoint_skipped_budget: AtomicU64::new(0),
            reclaim_lock: Mutex::new(()),
            reclaim_seq: AtomicU64::new(1),
            cached_mask: Arc::from([]),
        })
    }
    fn wait(endpoint: &mut Endpoint, process: &mut Child, timeout: Duration) -> Result<Message> {
        let start = Instant::now();
        let mut spins = 0u32;
        loop {
            if let Some(m) = endpoint.result()? {
                return Ok(m);
            }
            std::hint::spin_loop();
            spins = spins.wrapping_add(1);
            if spins.is_multiple_of(256) {
                ensure!(start.elapsed() < timeout, "worker watchdog");
                ensure!(process.try_wait()?.is_none(), "worker exited");
                if timeout > TIMEOUT && start.elapsed() > Duration::from_millis(1) {
                    std::thread::sleep(Duration::from_micros(100));
                }
            }
        }
    }
    pub fn vocab(&self) -> u32 {
        self.vocab
    }
    pub fn context(&self) -> u32 {
        self.context
    }
    pub fn generation(&self) -> u64 {
        self.generation
    }
    /// Exclusive inspection keeps borrowed page paths stable. Shared callers
    /// can sample active() and free_ratio() while other slots advance.
    pub fn kv(&mut self) -> &KvAdmission {
        self.admission.get_mut().unwrap()
    }
    pub fn active(&self) -> u32 {
        self.active_count.load(Ordering::Acquire)
    }
    pub fn free_ratio(&self) -> f64 {
        f64::from(self.free_pages.load(Ordering::Acquire))
            / f64::from(self.total_pages.load(Ordering::Relaxed))
    }
    pub fn batch_stats(&self) -> BatchStats {
        self.connection.stats()
    }
    pub fn pid(&self) -> u32 {
        self.connection.pid()
    }
    pub fn last_ok_epoch_ms(&self) -> u64 {
        self.connection.last_ok_epoch_ms()
    }
    pub fn is_ready(&self) -> bool {
        self.connection.is_ready()
    }
    pub fn is_live(&self) -> bool {
        self.connection.is_live()
    }
    pub fn set_cached_mask_shared(&mut self, mask: Arc<[u32]>) -> Result<()> {
        ensure!(
            mask.is_empty()
                || (mask.len() == self.vocab.div_ceil(32) as usize && mask.iter().any(|&v| v != 0))
        );
        self.connection.call(0, CACHE_MASK, &wire::encode(&mask))?;
        self.cached_mask = mask;
        Ok(())
    }
    pub fn set_cached_mask(&mut self, mask: &[u32]) -> Result<()> {
        self.set_cached_mask_shared(Arc::from(mask))
    }
    pub fn supports_lookahead(&self, mask: &[u32]) -> bool {
        self.lookahead && (mask.is_empty() || self.matches_cached_mask(mask))
    }
    fn matches_cached_mask(&self, mask: &[u32]) -> bool {
        if mask.is_empty() || self.cached_mask.len() != mask.len() {
            return false;
        }
        std::ptr::eq(self.cached_mask.as_ptr(), mask.as_ptr()) || self.cached_mask.as_ref() == mask
    }
    pub fn ping(&self) -> Result<()> {
        self.connection.call(0, HEARTBEAT, &[])?;
        Ok(())
    }
    pub fn begin(&mut self, id: u64, ns: Namespace, prompt: &[u32]) -> Result<bool> {
        if !self.bind(0, id, ns, prompt, 0, None, false, None, &Arc::from([]))? {
            return Ok(false);
        }
        let guard = Rollback(Some(|| {
            let _ = self.finish(id);
        }));
        self.prefill(id, prompt, &AtomicBool::new(false))?;
        guard.commit();
        Ok(true)
    }
    fn bind(
        &self,
        lora_pack: u32,
        id: u64,
        ns: Namespace,
        prompt: &[u32],
        output: u32,
        saved: Option<BundleHeader>,
        priority: bool,
        hit: Option<&VramEntry>,
        media: &Arc<[MediaTag]>,
    ) -> Result<bool> {
        ensure!(id != 0 && ns.cache_salt > 0 && ns.namespace_epoch > 0);
        ensure!(prompt.len() as u64 + u64::from(output) <= u64::from(self.context));
        ensure!(
            prompt.iter().all(|&id| id < self.vocab),
            "input ID out of range"
        );
        let prompt = prompt.len();
        let mut cache = self.vram_cache.lock().unwrap();
        let mut kv = self.admission.lock().unwrap();
        let shared = hit.map_or(&[][..], VramEntry::shared);
        let tokens = prompt as u64 + u64::from(output);
        let long_ctx = self
            .launch
            .profile()
            .and_then(|p| p.long_context_tokens)
            .unwrap_or_else(hdlab_core::scheduler::long_context_tokens);
        let floor = if tokens >= long_ctx {
            kv.low()
        } else {
            kv.high()
        };
        let required = (tokens.div_ceil(64) - shared.len() as u64).saturating_add(floor);
        // An eviction converts reclaimable to physical free space. It cannot
        // increase effective free space enough to clear a remaining pause.
        if kv.paused() {
            cache.refresh(&mut kv);
        }
        if kv.paused() || !cache.make_room(&mut kv, required) {
            return Ok(false);
        }
        // reserve_path takes every page after the shared blocks atomically,
        // including a private writable tail for a partial anchor.
        let reserved = if hit.is_some() {
            kv.reserve_vram_restored(id, prompt as u64, output.into(), shared, None, 0)?
        } else {
            match saved {
                Some(header) => {
                    kv.reserve_restored(id, prompt as u64, u64::from(output), header)?
                }
                None => kv.reserve(id, prompt as u64, u64::from(output))?,
            }
        };
        if !reserved {
            return Ok(false);
        }
        self.free_pages
            .store(kv.free_pages() as u32, Ordering::Release);
        cache.owners.insert(id, (ns, media.clone()));
        self.active_count.fetch_add(1, Ordering::Release);
        // Send allocated IDs once. The child must use the same page map
        // for prefill, decode and restore.
        let pages = kv.page_ids(id)?;
        let mut data = Vec::with_capacity(wire::BEGIN_BYTES + 4 * pages.len());
        data.extend_from_slice(&ns.cache_salt.to_le_bytes());
        data.extend_from_slice(&ns.namespace_epoch.to_le_bytes());
        data.extend((shared.len() as u32).to_le_bytes());
        data.extend(lora_pack.to_le_bytes());
        for &page in pages {
            data.extend_from_slice(&u32::try_from(page)?.to_le_bytes());
        }
        drop(kv);
        drop(cache);
        let reply = self
            .connection
            .call(id, if priority { BEGIN_PM } else { BEGIN }, &data);
        if !matches!(&reply, Ok(m) if matches!(m.opcode, BEGIN | BEGIN_PM)) {
            self.with_cache(|c, kv| {
                c.release(id, kv);
            });
            self.active_count.fetch_sub(1, Ordering::Release);
        }
        Ok(reply?.opcode != PRESSURE)
    }
    fn validate_images(&self, images: &[ImageSpan], prefill: &[u32]) -> Result<Arc<[MediaTag]>> {
        ensure!(images.len() <= 16, "too many images");
        let live = self.launch.live();
        let qwen = self.launch.profile().is_some_and(profile::qwen38_vision);
        if live && !images.is_empty() {
            ensure!(
                qwen || self.launch.profile().is_some_and(profile::glimmer_vision),
                "vision unavailable"
            );
        }
        let mut prev = 0;
        for image in images {
            let start = image.first_token as usize;
            let end = image
                .first_token
                .checked_add(image.token_count)
                .context("image end overflow")? as usize;
            ensure!(
                start >= prev && image.token_count > 0 && end <= prefill.len(),
                "invalid image span"
            );
            prev = end;
            let [t, h, w] = image.grid;
            let patches = image
                .token_count
                .checked_mul(4)
                .context("image grid overflow")?;
            ensure!(
                t == 1
                    && h > 0
                    && w > 0
                    && h % 2 == 0
                    && w % 2 == 0
                    && h.checked_mul(w) == Some(patches),
                "invalid image grid"
            );
            let len = image.patches.len() as u64;
            let glimmer_len = u64::from(patches) * 1176;
            let qwen_len = u64::from(patches) * 1536;
            if live {
                let (expected, pad) = if qwen {
                    (qwen_len, 248056)
                } else {
                    (glimmer_len, 200092)
                };
                ensure!(len == expected, "image patch length mismatch");
                ensure!(
                    prefill[start..end].iter().all(|&id| id == pad),
                    "image pad mismatch"
                );
            } else {
                ensure!(
                    len == 0 || len == glimmer_len || len == qwen_len,
                    "invalid mock image patches"
                );
            }
        }
        Ok(images.iter().map(ImageSpan::media_tag).collect())
    }
    fn checkpoint_cut(&self, tokens: usize) -> usize {
        let boundary = self.launch.profile().map_or(4096, |p| p.boundary as usize);
        tokens / boundary * boundary
    }
    fn prefill_chunk_tokens(&self) -> usize {
        resolved_prefill_chunk(&self.launch) as usize
    }
    fn prefill(&self, id: u64, prompt: &[u32], cancel: &AtomicBool) -> Result<()> {
        ensure!(!cancel.load(Ordering::Acquire), "request cancelled");
        for chunk in prompt.chunks(self.prefill_chunk_tokens()) {
            self.connection.call(id, PREFILL, &wire::encode(chunk))?;
            ensure!(!cancel.load(Ordering::Acquire), "request cancelled");
        }
        Ok(())
    }
    fn ram_checkpoint_live_bytes(&self) -> u64 {
        if !self.launch.ram_checkpoint_offload_enabled() {
            return 0;
        }
        self.checkpoints
            .lock()
            .unwrap()
            .iter()
            .map(|s| s.bytes)
            .fold(0u64, u64::saturating_add)
    }
    pub fn set_checkpoint_budget(&self, bytes: u64) {
        if self.launch.ram_checkpoint_offload_enabled() || self.state_ram_enabled() {
            self.checkpoint_budget_bytes.store(bytes, Ordering::Relaxed);
        }
    }
    pub fn set_checkpoint_pressure_paused(&self, paused: bool) {
        self.checkpoint_pressure_paused
            .store(paused, Ordering::Relaxed);
    }
    pub fn estimate_checkpoint_bytes(&self, cut_tokens: usize) -> u64 {
        let pages = (cut_tokens as u64).div_ceil(64);
        self.checkpoint_base_bytes
            .saturating_add(pages.saturating_mul(self.checkpoint_page_bytes))
    }
    pub fn checkpoint_stats(&self) -> CheckpointStats {
        let (state_bytes, state_slots) = if self.state_ram_enabled() {
            let st = self.vram_stats();
            (st.state_ram_bytes, st.state_ram_slots)
        } else {
            (0, 0)
        };
        let slots = self.checkpoints.lock().unwrap();
        let mut live_bytes = state_bytes;
        let mut slots_used = state_slots;
        for s in slots.iter() {
            live_bytes = live_bytes.saturating_add(s.bytes);
            if s.bytes > 0
                || s.weak.is_none()
                || s.weak.as_ref().is_some_and(|w| w.strong_count() > 0)
            {
                slots_used += 1;
            }
        }
        CheckpointStats {
            live_bytes,
            budget_bytes: self.checkpoint_budget_bytes.load(Ordering::Relaxed),
            slots_used,
            evictions: self.checkpoint_evictions.load(Ordering::Relaxed),
            skipped_budget: self.checkpoint_skipped_budget.load(Ordering::Relaxed),
        }
    }
    /// Punch holes in the child worker's memfd for every dead checkpoint slot
    /// and any evicted 2-tier VRAM state-ring slots.
    pub fn reclaim_dead_checkpoints(&self) -> Result<u64> {
        let state_freed = self.reclaim_dead_vram_states()?;
        if !self.launch.ram_checkpoint_offload_enabled() {
            return Ok(state_freed);
        }
        let _reclaim_guard = self.reclaim_lock.lock().unwrap();
        let dead: Vec<(usize, u64)> = {
            let mut slots = self.checkpoints.lock().unwrap();
            let mut out = Vec::new();
            for (idx, slot) in slots.iter_mut().enumerate() {
                if slot.bytes > 0 && slot.weak.as_ref().is_some_and(|w| w.strong_count() == 0) {
                    slot.weak = None;
                    out.push((idx, slot.bytes));
                }
            }
            out
        };
        if dead.is_empty() {
            return Ok(0);
        }
        let mut payload = Vec::with_capacity(dead.len() * 8);
        for &(idx, _) in &dead {
            payload.extend_from_slice(&(idx as u64).to_le_bytes());
        }
        let restore = Rollback(Some(|| {
            let mut slots = self.checkpoints.lock().unwrap();
            for &(idx, bytes) in &dead {
                slots[idx].weak = Some(Weak::new());
                slots[idx].bytes = bytes;
            }
        }));
        let req_id = (1u64 << 63) | self.reclaim_seq.fetch_add(1, Ordering::Relaxed);
        let reply = self.connection.call(req_id, RECLAIM, &payload)?;
        ensure!(
            reply.data.len() >= 8 && reply.data.len().is_multiple_of(8),
            "invalid RECLAIM reply length"
        );
        let freed = u64::from_le_bytes(reply.data[..8].try_into()?);
        let failed: Vec<usize> = reply.data[8..]
            .as_chunks::<8>()
            .0
            .iter()
            .filter_map(|raw| usize::try_from(u64::from_le_bytes(*raw)).ok())
            .collect();
        {
            let mut slots = self.checkpoints.lock().unwrap();
            for &(idx, orig_bytes) in &dead {
                slots[idx].weak = Some(Weak::new());
                slots[idx].bytes = if failed.contains(&idx) { orig_bytes } else { 0 };
            }
        }
        restore.commit();
        Ok(freed.saturating_add(state_freed))
    }
    #[cfg(test)]
    fn reserve_checkpoint(&self) -> Option<usize> {
        self.reserve_checkpoint_for(0, u64::MAX)
            .ok()
            .map(|(idx, _)| idx)
    }
    /// Returns `Ok((slot_idx, prev_bytes))` when reserved, or `Err(Some(deficit))`
    /// with the exact byte shortfall to free (`Err(None)` if disabled).
    fn reserve_checkpoint_for(
        &self,
        needed: u64,
        budget: u64,
    ) -> std::result::Result<(usize, u64), Option<u64>> {
        if !self.launch.ram_checkpoint_offload_enabled() {
            return Err(None);
        }
        let state_bytes = if self.state_ram_enabled() {
            self.vram_cache.lock().unwrap().state_ram_occupied_bytes()
        } else {
            0
        };
        let mut slots = self.checkpoints.lock().unwrap();
        let free_index = slots
            .iter()
            .position(|slot| slot.weak.as_ref().is_some_and(|w| w.strong_count() == 0));
        let Some(index) = free_index else {
            // No free slot; ask caller to evict at least one idle checkpoint.
            let total: u64 = slots
                .iter()
                .map(|s| s.bytes)
                .fold(state_bytes, u64::saturating_add);
            return Err(Some(total.saturating_add(needed).saturating_sub(budget)));
        };
        let other_bytes: u64 = slots
            .iter()
            .enumerate()
            .filter(|(i, _)| *i != index)
            .map(|(_, s)| s.bytes)
            .fold(state_bytes, u64::saturating_add);
        let projected = other_bytes.saturating_add(needed);
        if projected > budget {
            return Err(Some(projected - budget));
        }
        let prev_bytes = slots[index].bytes;
        // Reserve across the SAVE RPC without blocking another stream.
        slots[index].weak = None;
        slots[index].bytes = needed;
        Ok((index, prev_bytes))
    }
    /// Exact-length prefixes without a saved continuation must replay. A
    /// nonempty suffix starts at t, even for a single new input token.
    pub fn begin_cached(
        &mut self,
        id: u64,
        ns: Namespace,
        prompt: &[u32],
        previous: Option<Arc<Checkpoint>>,
    ) -> Result<Option<Admission>> {
        self.begin_cached_with_limit(id, ns, prompt, previous, 0)
    }
    pub fn begin_cached_with_limit(
        &mut self,
        id: u64,
        ns: Namespace,
        prompt: &[u32],
        previous: Option<Arc<Checkpoint>>,
        max_tokens: u32,
    ) -> Result<Option<Admission>> {
        self.begin_request(id, ns, prompt, previous, max_tokens, false)
    }
    pub fn begin_request(
        &self,
        id: u64,
        ns: Namespace,
        prompt: &[u32],
        previous: Option<Arc<Checkpoint>>,
        max_tokens: u32,
        priority: bool,
    ) -> Result<Option<Admission>> {
        self.begin_request_cancellable(
            id,
            ns,
            prompt,
            previous,
            max_tokens,
            priority,
            &AtomicBool::new(false),
            |_| false,
        )
    }
    pub fn begin_request_cancellable(
        &self,
        id: u64,
        ns: Namespace,
        prompt: &[u32],
        previous: Option<Arc<Checkpoint>>,
        max_tokens: u32,
        priority: bool,
        cancel: &AtomicBool,
        evict: impl FnMut(u64) -> bool,
    ) -> Result<Option<Admission>> {
        self.begin_lora_request(
            0, id, ns, prompt, previous, max_tokens, priority, cancel, evict,
        )
    }
    pub fn begin_lora_request(
        &self,
        lora_pack: u32,
        id: u64,
        ns: Namespace,
        prompt: &[u32],
        previous: Option<Arc<Checkpoint>>,
        max_tokens: u32,
        priority: bool,
        cancel: &AtomicBool,
        evict: impl FnMut(u64) -> bool,
    ) -> Result<Option<Admission>> {
        self.begin_media_request(
            &[],
            lora_pack,
            id,
            ns,
            prompt,
            previous,
            max_tokens,
            priority,
            cancel,
            evict,
        )
    }
    pub fn begin_media_request(
        &self,
        images: &[ImageSpan],
        lora_pack: u32,
        id: u64,
        ns: Namespace,
        prompt: &[u32],
        previous: Option<Arc<Checkpoint>>,
        max_tokens: u32,
        priority: bool,
        cancel: &AtomicBool,
        mut evict: impl FnMut(u64) -> bool,
    ) -> Result<Option<Admission>> {
        ensure!(!cancel.load(Ordering::Acquire), "request cancelled");
        let slot = lora_pack & 0xffff;
        let scale = lora_pack >> 16;
        ensure!(slot <= 16 && scale <= 2000, "invalid LoRA selection");
        let lora_pack = if slot == 0 || scale == 0 {
            0
        } else {
            ensure!(
                self.launch.live()
                    && self
                        .launch
                        .profile()
                        .is_some_and(|p| p.model == "qwen38-fn"),
                "LoRA requires live Qwen 3.8"
            );
            lora_pack
        };
        // A live first draw consumes the final prompt ID exactly once.
        let prefill_len = prompt
            .len()
            .checked_sub(usize::from(self.launch.live()))
            .context("empty live prompt")?;
        let media = self.validate_images(images, &prompt[..prefill_len])?;
        let mut checkpoint = previous.filter(|p| {
            self.launch.ram_checkpoint_offload_enabled() && p.matches(self, ns, prompt, &media)
        });
        let output = max_tokens
            .checked_add(u32::from(self.launch.live()))
            .context("output overflow")?;
        let prompt = &prompt[..prefill_len];
        let mut candidate = self.matching(ns, prompt, &media);
        let (guard, leased, restored, hit_id) = loop {
            let hit = candidate.take();
            let hold = Rollback(Some(|| {
                if let Some(e) = &hit {
                    self.unhold(e.id)
                }
            }));
            if !self.bind(
                lora_pack,
                id,
                ns,
                prompt,
                output,
                checkpoint.as_deref().map(Checkpoint::header),
                priority,
                hit.as_deref(),
                &media,
            )? {
                return Ok(None);
            }
            let guard = Rollback(Some(|| {
                let _ = self.finish(id);
            }));
            ensure!(!cancel.load(Ordering::Acquire), "request cancelled");
            let leased = timetable::now();
            let restored = if let Some(e) = &hit {
                if let Err(err) = self.restore_vram(id, e) {
                    eprintln!("VRAM restore failed for {id}, retrying cold: {err}");
                    drop(guard);
                    drop(hold);
                    ensure!(!cancel.load(Ordering::Acquire), "request cancelled");
                    checkpoint = None;
                    continue;
                }
                // Teardown now owns the hold, including on cancellation during SEED.
                hold.commit();
                for ids in e.prefix.chunks(self.prefill_chunk_tokens()) {
                    ensure!(!cancel.load(Ordering::Acquire), "request cancelled");
                    self.connection.call(id, SEED, &wire::encode(ids))?;
                }
                e.prefix.len()
            } else if let Some(p) = &checkpoint {
                let reply = self.connection.call(id, RESTORE, &p.wire())?;
                ensure!(
                    reply.data == p.shm_bytes().to_le_bytes(),
                    "checkpoint extent changed"
                );
                if self.launch.live() {
                    let chunk = self.prefill_chunk_tokens();
                    for ids in p.prefix.chunks(chunk) {
                        ensure!(!cancel.load(Ordering::Acquire), "request cancelled");
                        self.connection.call(id, SEED, &wire::encode(ids))?;
                    }
                }
                p.prefix.len()
            } else {
                0
            };
            break (guard, leased, restored, hit.as_ref().map(|e| e.id));
        };
        // Images often fit entirely before the first text checkpoint.
        // VRAM supports a private partial page, so retain the last image
        // through its final row. RAM bundles use whole 64-token pages.
        let boundary_cut = if !images.is_empty() && self.launch.ram_checkpoint_offload_enabled() {
            prompt.len() / 64 * 64
        } else {
            self.checkpoint_cut(prompt.len())
        };
        let cut = if let Some(image) = images.last()
            && self.launch.vram_prefix_cache_enabled()
            && !self.launch.ram_checkpoint_offload_enabled()
        {
            let end = image.first_token as usize + image.token_count as usize;
            ensure!(end <= prompt.len(), "image outside prefill");
            boundary_cut.max(end.max(64).min(prompt.len()))
        } else if boundary_cut == 0 && self.launch.vram_prefix_cache_enabled() {
            prompt.len() / 64 * 64
        } else {
            boundary_cut
        }
        .max(restored);
        let prefill_start = timetable::now();
        let staging = if self.launch.live()
            && images
                .iter()
                .any(|i| i.first_token as usize + i.token_count as usize > restored)
        {
            Some(wire::Staging::new(images)?)
        } else {
            None
        };
        // A streaming continuation must outlive the scratch lease. Borrow
        // ordinary low pages just for this request's longest projection.
        // Fragmented or saturated pools use the host continuation buffer.
        let cache_pages = if staging.is_some() && self.tail_pages != 0 {
            let max = images
                .iter()
                .map(|i| u64::from(i.token_count))
                .max()
                .unwrap();
            let count = (max * 6656 * 2).div_ceil(self.vision_page_bytes);
            let limit = u64::from(self.total_pages.load(Ordering::Acquire)) - self.tail_pages;
            self.with_cache(|_, kv| kv.vision_cache_pages(count as usize, limit))?
        } else {
            Vec::new()
        };
        let cache_base = cache_pages.first().map_or(0, |p| (*p + 1) as u32);
        let _release_cache = Rollback((!cache_pages.is_empty()).then_some(|| {
            self.with_cache(|_, kv| kv.release_retained_pages(&cache_pages));
        }));
        let prefill = |start: usize, end: usize| -> Result<()> {
            let Some(stage) = &staging else {
                return self.prefill(id, &prompt[start..end], cancel);
            };
            let mut pos = start;
            for chunk in prompt[start..end].chunks(self.prefill_chunk_tokens()) {
                ensure!(!cancel.load(Ordering::Acquire), "request cancelled");
                let next = pos + chunk.len();
                if !images.iter().any(|i| {
                    (i.first_token as usize) < next
                        && i.first_token as usize + i.token_count as usize > pos
                }) {
                    self.connection.call(id, PREFILL, &wire::encode(chunk))?;
                } else if self.tail_pages == 0 {
                    self.connection
                        .call(id, PREFILL, &stage.frame(chunk, false, 0))?;
                } else {
                    // The admission lock leases the band until the synchronous
                    // prefill reply. The child serializes all device operations.
                    self.with_cache(|cache, kv| {
                        let total = u64::from(self.total_pages.load(Ordering::Acquire));
                        let swap = cache.borrow_tail(kv, total - self.tail_pages..total);
                        self.connection
                            .call(id, PREFILL, &stage.frame(chunk, swap, cache_base))
                    })?;
                }
                pos = next;
            }
            ensure!(!cancel.load(Ordering::Acquire), "request cancelled");
            Ok(())
        };
        if cut > restored {
            let step = self.intermediate_vram_step();
            let mut pos = restored;
            if step >= 64 {
                let mut next = (pos / step + 1) * step;
                while next < cut {
                    prefill(pos, next)?;
                    let _ = self.best_effort_save_vram_intermediate(id, &prompt[..next]);
                    pos = next;
                    next = next.saturating_add(step);
                }
            }
            if pos < cut {
                prefill(pos, cut)?;
            }
        }
        let vram_id = if cut > restored {
            self.best_effort_save_vram(id, &prompt[..cut])
        } else {
            hit_id
        };
        if self.launch.ram_checkpoint_offload_enabled()
            && cut > restored
            && (vram_id.is_none() || cut == boundary_cut)
        {
            let budget = self.checkpoint_budget_bytes.load(Ordering::Relaxed);
            let pressure_paused = self.checkpoint_pressure_paused.load(Ordering::Relaxed);
            let needed = self.estimate_checkpoint_bytes(cut);
            if pressure_paused || budget == 0 || needed > budget {
                self.checkpoint_skipped_budget
                    .fetch_add(1, Ordering::Relaxed);
            } else {
                let _ = self.reclaim_dead_checkpoints();
                let reserved = loop {
                    match self.reserve_checkpoint_for(needed, budget) {
                        Ok(pair) => break Some(pair),
                        Err(None) => break None,
                        Err(Some(deficit)) => {
                            if !evict(deficit) {
                                if self.evict_vram_states_for_budget(deficit) {
                                    continue;
                                }
                                let _ = self.reclaim_dead_checkpoints();
                                break self.reserve_checkpoint_for(needed, budget).ok();
                            }
                            self.checkpoint_evictions.fetch_add(1, Ordering::Relaxed);
                            let _ = self.reclaim_dead_checkpoints();
                        }
                    }
                };
                if let Some((index, prev_bytes)) = reserved {
                    // On failure, conservatively keep max(prev_bytes, needed) so the next
                    // reclaim_dead_checkpoints punches any partially written pages in the slot.
                    let rollback_bytes = prev_bytes.max(needed);
                    let reservation = Rollback(Some(|| {
                        let mut slots = self.checkpoints.lock().unwrap();
                        slots[index].weak = Some(Weak::new());
                        slots[index].bytes = rollback_bytes;
                    }));
                    let mut fresh = Checkpoint {
                        generation: self.generation,
                        header: self.admission.lock().unwrap().bundle_header(id)?,
                        owner: ns,
                        index,
                        version: id,
                        prefix: prompt[..cut].into(),
                        media: media_for_prefix(&media, cut),
                        shm_bytes: 0,
                    };
                    let reply = self.connection.call(id, SAVE, &fresh.wire())?;
                    fresh.shm_bytes = u64::from_le_bytes(reply.data.as_slice().try_into()?);
                    let fresh = Arc::new(fresh);
                    {
                        let mut slots = self.checkpoints.lock().unwrap();
                        slots[index].weak = Some(Arc::downgrade(&fresh));
                        slots[index].bytes = fresh.shm_bytes;
                    }
                    reservation.commit();
                    checkpoint = Some(fresh);
                } else {
                    self.checkpoint_skipped_budget
                        .fetch_add(1, Ordering::Relaxed);
                }
            }
        }
        prefill(cut, prompt.len())?;
        guard.commit();
        Ok(Some(Admission {
            leased,
            prefill_start,
            checkpoint,
            restored,
            vram_id,
        }))
    }
    pub fn token(&self, id: u64, input: u32) -> Result<u32> {
        self.masked_token(id, input, &[])
    }
    pub fn masked_token(&self, id: u64, input: u32, mask: &[u32]) -> Result<u32> {
        self.masked_token_with(id, input, mask, || {})
    }

    /// Same callback contract as [Self::sample_with] for the mock sampler.
    pub fn masked_token_with(
        &self,
        id: u64,
        input: u32,
        mask: &[u32],
        submitted: impl FnOnce(),
    ) -> Result<u32> {
        let sampler = SamplerC {
            top_p: 1.,
            repetition_penalty: 1.,
            remaining_tokens: 1,
            ..Default::default()
        };
        Ok(self
            .sample_with(id, input, &sampler, mask, submitted)?
            .token)
    }
    pub fn sample(&self, id: u64, input: u32, sampler: &SamplerC, mask: &[u32]) -> Result<Draw> {
        self.sample_with(id, input, sampler, mask, || {})
    }

    /// Run bounded, nonblocking work after publication and before waiting.
    /// The callback must not reenter this worker (it may be the ring reader).
    pub fn sample_with(
        &self,
        id: u64,
        input: u32,
        sampler: &SamplerC,
        mask: &[u32],
        submitted: impl FnOnce(),
    ) -> Result<Draw> {
        ensure!(input < self.vocab);
        let use_cached = self.matches_cached_mask(mask);
        ensure!(
            use_cached
                || mask.is_empty()
                || (mask.len() == self.vocab.div_ceil(32) as usize && mask.iter().any(|&v| v != 0))
        );
        let page = self.advance_with_page(id)?.map(u32::try_from).transpose()?;
        let m = if use_cached {
            let data = wire::Sample::pack_cached_bytes(input, page, sampler)?;
            self.connection.call_with(id, TOKEN, &data, submitted)?
        } else {
            let data = wire::Sample::pack(input, page, sampler, mask)?;
            self.connection.call_with(id, TOKEN, &data, submitted)?
        };
        wire::draw(&m.data, self.vocab)
    }
    /// Start an ordinary decode with a fixed vocabulary mask and stop IDs.
    /// Each subsequent credit claims exactly one draw. finish discards any
    /// unclaimed draw before releasing the parent KV reservation.
    pub fn start_decode(
        &self,
        id: u64,
        input: u32,
        sampler: &SamplerC,
        mask: &[u32],
        eos: &[u32],
        submitted: impl FnOnce(),
    ) -> Result<Draw> {
        ensure!(
            input < self.vocab
                && sampler.remaining_tokens > 0
                && sampler.stop_flags <= 1
                && sampler.lang_guard_flags == 0
                && self.supports_lookahead(mask)
        );
        let mut data = if mask.is_empty() {
            wire::Sample::pack(input, None, sampler, &[])?
        } else {
            wire::Sample::pack_cached_bytes(input, None, sampler)?.to_vec()
        };
        for token in eos {
            data.extend_from_slice(&token.to_le_bytes());
        }
        self.decode_call(id, PIPE, &data, submitted)
    }

    pub fn credit_decode(&self, id: u64, submitted: impl FnOnce()) -> Result<Draw> {
        self.decode_call(id, CREDIT, &[], submitted)
    }

    fn decode_call(&self, id: u64, op: u64, data: &[u8], submitted: impl FnOnce()) -> Result<Draw> {
        ensure!(
            self.advance_with_page(id)?.is_none(),
            "decode exceeded reserved pages"
        );
        let reply = self.connection.call_with(id, op, data, submitted)?;
        wire::draw(&reply.data, self.vocab)
    }

    /// The live admission already reserved prompt + output pages and sent the
    /// full map at BEGIN. Advance the parent lease only after reconciliation.
    pub fn sample_chain(
        &self,
        id: u64,
        input: u32,
        sampler: &SamplerC,
        valid_ids: &[u32],
        eos: &[u32],
        depth: u32,
    ) -> Result<Vec<Draw>> {
        self.sample_chain_with(id, input, sampler, valid_ids, eos, depth, || {})
    }

    /// Same callback contract as [Self::sample_with]. Reconcile all draws
    /// before releasing the lease to the caller.
    #[allow(clippy::too_many_arguments)]
    pub fn sample_chain_with(
        &self,
        id: u64,
        input: u32,
        sampler: &SamplerC,
        valid_ids: &[u32],
        eos: &[u32],
        depth: u32,
        submitted: impl FnOnce(),
    ) -> Result<Vec<Draw>> {
        self.sample_chain_counted(id, input, sampler, valid_ids, eos, depth, submitted)
            .map(|(draws, _)| draws)
    }
    pub fn sample_chain_counted(
        &self,
        id: u64,
        input: u32,
        sampler: &SamplerC,
        valid_ids: &[u32],
        eos: &[u32],
        depth: u32,
        submitted: impl FnOnce(),
    ) -> Result<(Vec<Draw>, usize)> {
        ensure!(self.launch.live() && self.launch.profile().is_some_and(|p| p.dspark()));
        let limit = dspark::draft_mode_code(&self.launch.profile().unwrap().draft)?.max_k;
        ensure!(input < self.vocab && (1..=limit).contains(&depth));
        ensure!(depth < sampler.remaining_tokens && sampler.lang_guard_flags == 0);
        let use_cached = self.matches_cached_mask(valid_ids);
        ensure!(
            use_cached
                || valid_ids.is_empty()
                || (valid_ids.len() == self.vocab.div_ceil(32) as usize
                    && valid_ids.iter().any(|&v| v != 0))
        );
        let mut data = Vec::with_capacity(
            8 + eos.len() * 4
                + wire::Sample::HEADER_BYTES
                + if use_cached { 0 } else { valid_ids.len() * 4 },
        );
        data.extend_from_slice(&depth.to_le_bytes());
        data.extend_from_slice(&u32::try_from(eos.len())?.to_le_bytes());
        for &id in eos {
            data.extend_from_slice(&id.to_le_bytes());
        }
        if use_cached {
            data.extend_from_slice(&wire::Sample::pack_cached_bytes(input, None, sampler)?);
        } else {
            data.extend(wire::Sample::pack(input, None, sampler, valid_ids)?);
        }
        ensure!(data.len() <= MAX_BYTES);
        let reply = self.connection.call_with(id, CHAIN, &data, submitted)?;
        let draws = wire::chain_draws(&reply.data, self.vocab, depth)?;
        let mut kv = self.admission.lock().unwrap();
        for _ in &draws {
            ensure!(
                kv.advance_with_page(id)?.is_none(),
                "chain exceeded reserved pages"
            );
        }
        Ok((draws, usize::from(reply.data[0])))
    }
    /// Stop a leased decode without waiting for IPC. The owner must
    /// still call finish once after its last outstanding draw returns.
    pub fn cancel_decode(&self, id: u64) {
        let active = self.admission.lock().unwrap().page_ids(id).is_ok();
        if active && self.connection.cancel(id) {
            self.active_count.fetch_sub(1, Ordering::Release);
        }
    }
    pub fn finish(&self, id: u64) -> Result<()> {
        self.finish_with_prefix(id, &[], false).map(|_| ())
    }
    pub fn finish_with_prefix(
        &self,
        id: u64,
        committed_tokens: &[u32],
        normal_completion: bool,
    ) -> Result<Option<u64>> {
        let mut retained = None;
        if normal_completion
            && committed_tokens.len() >= 64
            && self.launch.vram_prefix_cache_enabled()
        {
            match self.connection.call(id, POSITION, &[]) {
                Ok(reply) => {
                    let len = committed_tokens.len();
                    // Live sampling may leave the last accepted token outside KV.
                    let prefix =
                        if self.launch.live() && reply.data == ((len - 1) as u64).to_le_bytes() {
                            &committed_tokens[..len - 1]
                        } else {
                            committed_tokens
                        };
                    if prefix.len() >= 64 && reply.data == (prefix.len() as u64).to_le_bytes() {
                        retained = self.best_effort_save_vram(id, prefix);
                    }
                }
                Err(err) => eprintln!("VRAM position failed for {id}: {err}"),
            }
        }
        self.teardown(id)?;
        Ok(retained)
    }
    fn teardown(&self, id: u64) -> Result<()> {
        let (result, cancelled) = self.connection.finish(id);
        let mut c = self.vram_cache.lock().unwrap();
        let mut kv = self.admission.lock().unwrap();

        if !cancelled && kv.page_ids(id).is_ok() {
            self.active_count.fetch_sub(1, Ordering::Release);
        }
        c.release(id, &mut kv);
        self.free_pages
            .store(kv.free_pages() as u32, Ordering::Release);
        let has_dead = !c.dead_state_slots.is_empty();
        drop(kv);
        drop(c);
        if result.is_ok() && has_dead {
            let _ = self.reclaim_dead_vram_states();
        }
        result
    }
    pub fn restart(&mut self, generation: u64) -> Result<()> {
        *self = self.replacement(generation)?;
        Ok(())
    }
    pub fn replacement(&self, generation: u64) -> Result<Self> {
        ensure!(generation > self.generation);
        self.connection.fence();
        let mut next = Self::spawn_launch(
            &self.path,
            generation,
            self.tp,
            self.capacity,
            self.launch.clone(),
            self.watermarks,
        )?;
        ensure!(
            (next.vocab, next.context) == (self.vocab, self.context),
            "backend limits changed on restart"
        );
        if !self.cached_mask.is_empty() {
            next.set_cached_mask_shared(Arc::clone(&self.cached_mask))?;
        }
        Ok(next)
    }
    pub fn fence(&mut self) {
        self.connection.fence();
    }
    pub fn simulate_stall(&mut self) -> Result<()> {
        self.connection.call(0, STALL, &[])?;
        Ok(())
    }
}
pub struct Admission {
    pub leased: u64,
    pub prefill_start: u64,
    pub checkpoint: Option<Arc<Checkpoint>>,
    pub restored: usize,
    pub vram_id: Option<u64>,
}
fn prefill_budget(rows: u32, active_decodes: usize) -> u32 {
    if active_decodes == 0 {
        rows
    } else {
        rows.min(2048)
    }
}

// Earlier first publication starts the deadline earlier too. Protect an
// intact wide decode batch from a delayed peer up to the 3 ms CHAIN / 1 ms
// TOKEN+PIPE ceiling. All ready streams
// always dispatch immediately, regardless of the ceiling.
fn collection_window_us(occupied: usize, _last_decode_width: usize, opcode: u64) -> u64 {
    if opcode == CHAIN && occupied >= 2 {
        3000
    } else if matches!(opcode, TOKEN | PIPE) && occupied >= 2 {
        1000
    } else {
        (100 + 32 * occupied as u64).min(1000)
    }
}

// Keep uncredited work out of Scheduler::next_batch while prefill is
// pending. Even an unselected decode there would cap prefill at 640 rows.
// After one admission, requested draws can compete with long prompts.
fn pipeline_ready(
    legacy_draft: bool,
    pipeline: &[Work],
    pending: &HashMap<u64, Input>,
    decoding: &HashSet<u64>,
    admitted: bool,
) -> bool {
    !legacy_draft
        && !pipeline.is_empty()
        && (pipeline.len() == pending.len()
            || pending.keys().all(|id| decoding.contains(id))
            || (admitted
                && pipeline
                    .iter()
                    .any(|w| pending[&w.id].delivery != Delivery::Ahead)))
}

struct PageGenerations {
    page_gen: Vec<u64>,
    next_page_gen: u64,
}
impl PageGenerations {
    fn reference(&mut self, id: u64, fresh: bool) -> Result<PageRefC> {
        let g = self
            .page_gen
            .get_mut(usize::try_from(id)?)
            .context("invalid page")?;
        if fresh {
            self.next_page_gen = self
                .next_page_gen
                .checked_add(1)
                .context("page generation exhausted")?;
            *g = self.next_page_gen
        }
        ensure!(*g != 0);
        Ok(PageRefC {
            id,
            generation: *g,
            ..Default::default()
        })
    }
    fn run(
        &mut self,
        group: &mut hdlab_sys::GroupHandle,
        s: hdlab_sys::Step<'_>,
        out: hdlab_sys::Output<'_>,
    ) -> Result<(usize, usize, usize)> {
        if s.pages.is_empty() && s.copies.is_empty() {
            return Ok(group.run(s, out)?);
        }
        let pages = s
            .pages
            .iter()
            .map(|p| self.reference(p.id, true))
            .collect::<Result<Vec<_>>>()?;
        let mut copies = s.copies.to_vec();
        for op in &mut copies {
            op.src = self.reference(op.src.id, false)?;
            op.dst = self.reference(op.dst.id, true)?;
        }
        Ok(group.run(
            hdlab_sys::Step {
                pages: &pages,
                copies: &copies,
                ..s
            },
            out,
        )?)
    }
}
struct Coordinator<'a> {
    boundary: u64,
    stream: Option<ring::DeviceRing>,
    bundles: Option<Bundles>,
    vram_state_pool: Option<bundles::StatePool>,
    puncher: Option<Puncher>,
    gens: PageGenerations,
    shared: Vec<usize>,
    lora: Vec<u32>,
    packed: u64,
    state_count: usize,
    pages: Vec<Vec<u64>>,
    backend: &'a mut Backend,
    vocab: u32,
    live: bool,
    draft: Option<AdaptiveDraftController>,
    legacy_draft: bool,
    batched_draft: bool,
    is_dflash2: bool,
    draft_tree: Option<String>,
    dspark_skip_multi_ingest: bool,
    dspark_ring_stale: Vec<bool>,
    verify_slot_cap: usize,
    verify_row_cap: usize,
    draft_max_k: u32,
    draft_confidence_threshold: f32,
    draft_cumulative_confidence_threshold: f32,
    decoding: HashSet<u64>,
    tails: Vec<profile::Tail>,
    slots: Vec<Option<SlotStepDescC>>,
    ordinary: usize,
    lease: u64,
    scheduler: Scheduler,
    pending: HashMap<u64, Input>,
    held: HashMap<u64, (Input, Draw)>,
    // PIPE work stays cancellable in pending, outside the D,D,P scheduler
    // until admission has had a turn. Preserve submission order.
    pipeline: Vec<Work>,
    admitted: bool,
    cached_mask: Vec<u32>,
    prefill_rows: u32,
    clock: Instant,
}
impl Coordinator<'_> {
    fn now(&self) -> u64 {
        self.clock.elapsed().as_micros() as u64
    }
    fn vram_transfer(&mut self, d: SlotStepDescC, m: &Message) -> Result<u64> {
        let save = m.opcode == VRAM_SAVE;
        let slot = d.slot_id as usize;
        let b = &m.data;
        ensure!(b.len() >= 32);
        let bundle_id = u64::from_le_bytes(b[..8].try_into()?);
        let version = u64::from_le_bytes(b[8..16].try_into()?);
        let t = u64::from_le_bytes(b[16..24].try_into()?);
        ensure!((64..=CONTEXT).contains(&t));
        if save && d.committed_pos != t {
            return Ok(0);
        }
        let full = (t / 64) as usize;
        let k = t.div_ceil(64) as usize;
        let tail = k != full;
        let n = u32::from_le_bytes(b[24..28].try_into()?) as usize;
        let extra = u32::from_le_bytes(b[28..32].try_into()?);
        ensure!(tail == (extra != u32::MAX));
        let path = self.pages[slot].get(..k).context("short path")?;
        let mut refs = Vec::new();
        let words = wire::decode(&b[32..])?;
        let shm_offset = if let Some(pool) = self.vram_state_pool.as_mut() {
            ensure!(self.state_count == 0);
            let state_slot = if save {
                ensure!(n == 0 && words.len() == 1);
                if tail {
                    refs.push(self.gens.reference(path[full], false)?);
                    refs.push(self.gens.reference(extra.into(), true)?);
                }
                words[0]
            } else {
                ensure!(
                    d.committed_pos == 0
                        && self.shared[slot] == full
                        && n == k
                        && words.len() == k + 2
                        && words[0] == 0
                );
                for (i, &id) in path.iter().enumerate() {
                    ensure!(id == u64::from(words[i + 1]));
                    refs.push(self.gens.reference(id, i == full)?);
                }
                if tail {
                    refs.push(self.gens.reference(extra.into(), false)?);
                }
                words[k + 1]
            };
            let off = pool.slot_offset(state_slot)?;
            if save {
                pool.mark_dirty(state_slot)?;
            }
            off
        } else {
            let states = if save {
                ensure!(n == self.state_count);
                if tail {
                    refs.push(self.gens.reference(path[full], false)?);
                    refs.push(self.gens.reference(extra.into(), true)?);
                }
                &words[..]
            } else {
                ensure!(
                    d.committed_pos == 0
                        && self.shared[slot] == full
                        && n == k
                        && words.len() > k
                        && words[0] as usize == self.state_count
                );
                for (i, &id) in path.iter().enumerate() {
                    ensure!(id == u64::from(words[i + 1]));
                    refs.push(self.gens.reference(id, i == full)?);
                }
                if tail {
                    refs.push(self.gens.reference(extra.into(), false)?);
                }
                &words[k + 1..]
            };
            ensure!(states.len() == self.state_count);
            for &id in states {
                refs.push(self.gens.reference(id.into(), save)?);
            }
            if save { u64::from(tail) } else { k as u64 }
        };
        let o = OffloadC {
            direction: if save { 2 } else { 3 },
            slot_id: d.slot_id,
            state_slot_id: d.state_slot_id,
            slot_generation: d.slot_generation,
            state_generation: d.state_generation,
            cache_salt: d.cache_salt,
            namespace_epoch: d.namespace_epoch,
            anchor_pos: t,
            bundle_id,
            bundle_generation: version,
            shm_offset,
            shm_bytes: self.packed,
            ..Default::default()
        };
        let op = self.backend.group.enqueue(o, &refs)?;
        let deadline = Instant::now() + if self.live { LIVE_TIMEOUT } else { TIMEOUT };
        loop {
            let c = self.backend.group.poll(&op)?;
            if c.state == 0 {
                ensure!(Instant::now() < deadline);
                std::hint::spin_loop();
                continue;
            }
            ensure!(
                c.state == 1
                    && c.result.code == 0
                    && c.bundle_generation == version
                    && c.bundle_id == bundle_id
                    && c.bytes_done == self.packed
            );
            break;
        }
        if !save {
            self.dspark_ring_stale[slot] = false;
            self.slots[slot] = Some(SlotStepDescC {
                committed_pos: t,
                rollback_token_cursor: t,
                state_restore_cursor: t,
                ..d
            });
        }
        Ok(self.packed)
    }
    fn transfer(&mut self, d: SlotStepDescC, m: &Message) -> Result<u64> {
        ensure!(m.data.len() == 33);
        let index = u64::from_le_bytes(m.data[..8].try_into()?);
        let version = u64::from_le_bytes(m.data[8..16].try_into()?);
        let t = u64::from_le_bytes(m.data[16..24].try_into()?);
        let bundle_id = u64::from_le_bytes(m.data[24..32].try_into()?);
        let bundles = self.bundles.as_mut().context("RAM disabled")?;
        let header = bundles.header.with_root_parity(m.data[32])?;
        ensure!(
            index < 2 * self.ordinary as u64
                && t > 0
                && t <= CONTEXT
                && t.is_multiple_of(self.boundary)
        );
        let path = self.pages[d.slot_id as usize]
            .get(..(t / 64) as usize)
            .context("short KV path")?;
        header.validate_pages(path)?;
        let pages = path
            .iter()
            .map(|&id| self.gens.reference(id, m.opcode == RESTORE))
            .collect::<Result<Vec<_>>>()?;
        let mut o = OffloadC {
            direction: u32::from(m.opcode == RESTORE),
            slot_id: d.slot_id,
            state_slot_id: d.state_slot_id,
            slot_generation: d.slot_generation,
            state_generation: d.state_generation,
            cache_salt: d.cache_salt,
            namespace_epoch: d.namespace_epoch,
            anchor_pos: t,
            bundle_id,
            bundle_generation: version,
            ..Default::default()
        };
        let (offset, bytes) = bundles.prepare(index, &mut o, path)?;
        let op = self.backend.group.enqueue(o, &pages)?;
        let deadline = Instant::now() + if self.live { LIVE_TIMEOUT } else { TIMEOUT };
        loop {
            let c = self.backend.group.poll(&op)?;
            if c.state == 0 {
                ensure!(Instant::now() < deadline);
                std::hint::spin_loop();
                continue;
            }
            ensure!(
                c.state == 1
                    && c.result.code == 0
                    && c.bundle_generation == version
                    && c.bundle_id == bundle_id
                    && c.bytes_done == o.shm_bytes
            );
            break;
        }
        bundles.complete(index, &o, path, offset, bytes)?;
        if m.opcode == RESTORE {
            self.dspark_ring_stale[d.slot_id as usize] = false;
            self.slots[d.slot_id as usize] = Some(SlotStepDescC {
                committed_pos: t,
                rollback_token_cursor: t,
                state_restore_cursor: t,
                ..d
            });
        }
        Ok(bytes)
    }
    fn handle(
        &mut self,
        m: &Message,
        controls: &mut Vec<Input>,
        credits: &mut Vec<(u64, Draw)>,
        ep: &mut Endpoint,
    ) -> Result<()> {
        let id = m.id;
        let existing = self
            .slots
            .iter()
            .flatten()
            .find(|d| d.seq_id == id)
            .copied();
        match m.opcode {
            HEARTBEAT | SHUTDOWN => return ep.respond(id, m.opcode, &[]),
            STALL => std::thread::sleep(Duration::from_secs(1)),
            CACHE_MASK => {
                let mask = wire::decode(&m.data)?;
                ensure!(
                    mask.is_empty()
                        || (mask.len() == self.vocab.div_ceil(32) as usize
                            && mask.iter().any(|&w| w != 0))
                );
                self.cached_mask = mask;
                return ep.respond(id, CACHE_MASK, &[]);
            }
            BEGIN | BEGIN_PM => {
                ensure!(
                    m.data.len() >= wire::BEGIN_BYTES
                        && m.data.len().is_multiple_of(4)
                        && existing.is_none()
                );
                let mut range = if m.opcode == BEGIN_PM {
                    self.ordinary..self.slots.len()
                } else {
                    0..self.ordinary
                };
                let Some(slot) = range.find(|&i| self.slots[i].is_none()) else {
                    return ep.respond(id, PRESSURE, &[]);
                };
                let shared_prefix_pages = u32::from_le_bytes(m.data[16..20].try_into()?) as usize;
                ensure!(shared_prefix_pages <= (m.data.len() - wire::BEGIN_BYTES) / 4);
                self.shared[slot] = shared_prefix_pages;
                self.lora[slot] = u32::from_le_bytes(m.data[20..wire::BEGIN_BYTES].try_into()?);
                self.pages[slot] = m.data[wire::BEGIN_BYTES..]
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|bytes| u64::from(u32::from_le_bytes(*bytes)))
                    .collect();
                self.lease = self.lease.checked_add(1).context("generation exhausted")?;
                let d = SlotStepDescC {
                    op: 1,
                    role: u32::from(m.opcode == BEGIN_PM),
                    last_eos: HDLAB_NO_POS,
                    slot_id: slot as u32,
                    conv_state_slot: slot as u32,
                    state_slot_id: slot as u32,
                    seq_id: id,
                    state_generation: self.lease,
                    slot_generation: self.lease,
                    cache_salt: u64::from_le_bytes(m.data[..8].try_into()?),
                    namespace_epoch: u64::from_le_bytes(m.data[8..16].try_into()?),
                    sampler: SamplerC {
                        top_p: 1.,
                        repetition_penalty: 1.,
                        remaining_tokens: CONTEXT as u32,
                        ..Default::default()
                    },
                    ..Default::default()
                };
                // Reserve the slot before draining another BEGIN. Its owner
                // receives the lease only after the control step succeeds.
                self.dspark_ring_stale[slot] = false;
                self.slots[slot] = Some(d);
                controls.push(Input::new(d));
            }
            ABORT => {
                self.held.remove(&id);
                if !self.legacy_draft {
                    self.pipeline.retain(|w| w.id != id);
                }
                self.scheduler.cancel(id);
                self.decoding.remove(&id);
                self.pending.remove(&id);
                if let Some(d) = existing {
                    controls.push(Input::new(SlotStepDescC { op: 2, ..d }));
                } else {
                    return ep.respond(id, ABORT, &[]);
                }
            }
            POSITION => {
                return ep.respond(
                    id,
                    m.opcode,
                    &existing
                        .context("missing lease")?
                        .committed_pos
                        .to_le_bytes(),
                );
            }
            VRAM_INFO => {
                if let Some(pool) = &self.vram_state_pool {
                    let mut reply = [0u8; 24];
                    reply[..8].copy_from_slice(&(self.state_count as u64).to_le_bytes());
                    reply[8..16].copy_from_slice(&(pool.slot_count() as u64).to_le_bytes());
                    reply[16..24].copy_from_slice(&pool.slot_stride().to_le_bytes());
                    return ep.respond(id, m.opcode, &reply);
                }
                return ep.respond(id, m.opcode, &(self.state_count as u64).to_le_bytes());
            }
            VRAM_SAVE | VRAM_RESTORE => {
                let bytes = self
                    .vram_transfer(existing.context("missing lease")?, m)
                    .unwrap_or_else(|err| {
                        eprintln!("VRAM transfer failed: {err}");
                        u64::MAX
                    });
                return ep.respond(id, m.opcode, &bytes.to_le_bytes());
            }
            RESTORE | SAVE => {
                let bytes = self.transfer(existing.context("missing checkpoint owner")?, m)?;
                return ep.respond(id, m.opcode, &bytes.to_le_bytes());
            }
            RECLAIM => {
                let (Some(puncher), Some(bundles)) = (&mut self.puncher, &mut self.bundles) else {
                    return ep.respond(id, RECLAIM, &0u64.to_le_bytes());
                };
                ensure!(m.data.len().is_multiple_of(8));
                let (chunks, _) = m.data.as_chunks::<8>();
                let mut jobs: Vec<(u64, u64, u64, u64)> = Vec::with_capacity(chunks.len());
                for raw in chunks {
                    let idx = u64::from_le_bytes(*raw);
                    ensure!(idx < 2 * self.ordinary as u64);
                    if jobs.iter().any(|&(seen, _, _, _)| seen == idx) {
                        continue;
                    }
                    if let Some((offset, len, prev_bytes)) = bundles.reclaim_range(idx)? {
                        jobs.push((idx, offset, len, prev_bytes));
                    }
                }
                if jobs.is_empty() {
                    return ep.respond(id, RECLAIM, &0u64.to_le_bytes());
                }
                let queued = jobs.len();
                for (sent, (idx, offset, len, prev_bytes)) in jobs.into_iter().enumerate() {
                    let job = PunchJob {
                        req_id: id,
                        opcode: RECLAIM,
                        slot: idx,
                        offset,
                        len,
                        prev_bytes,
                        last: sent + 1 == queued,
                    };
                    puncher.send(job)?;
                }
                return Ok(());
            }
            VRAM_RECLAIM => {
                ensure!(m.data.len().is_multiple_of(8));
                let (chunks, _) = m.data.as_chunks::<8>();
                let (Some(puncher), Some(pool)) = (&mut self.puncher, &mut self.vram_state_pool)
                else {
                    return ep.respond(id, VRAM_RECLAIM, &0u64.to_le_bytes());
                };
                let mut jobs: Vec<(u64, u64, u64, u64)> = Vec::with_capacity(chunks.len());
                for raw in chunks {
                    let idx = u32::try_from(u64::from_le_bytes(*raw))?;
                    if jobs.iter().any(|&(seen, _, _, _)| seen == u64::from(idx)) {
                        continue;
                    }
                    if let Some((offset, len, prev_bytes)) = pool.begin_reclaim(idx)? {
                        jobs.push((u64::from(idx), offset, len, prev_bytes));
                    }
                }
                if jobs.is_empty() {
                    return ep.respond(id, VRAM_RECLAIM, &0u64.to_le_bytes());
                }
                let queued = jobs.len();
                for (sent, (idx, offset, len, prev_bytes)) in jobs.into_iter().enumerate() {
                    let job = PunchJob {
                        req_id: id,
                        opcode: VRAM_RECLAIM,
                        slot: idx,
                        offset,
                        len,
                        prev_bytes,
                        last: sent + 1 == queued,
                    };
                    puncher.send(job)?;
                }
                return Ok(());
            }
            SEED => {
                let d = existing.context("missing restore lease")?;
                let ids = wire::decode(&m.data)?;
                ensure!(!ids.is_empty() && ids.iter().all(|&id| id < self.vocab));
                let mut seed = Input::new(SlotStepDescC { op: 3, ..d });
                seed.ids = ids;
                self.execute(ep, 0, &[seed])?;
                return ep.respond(id, SEED, &[]);
            }
            CREDIT => {
                ensure!(existing.is_some() && m.data.is_empty());
                if let Some(input) = self.pending.get_mut(&id) {
                    ensure!(input.delivery == Delivery::Ahead);
                    input.delivery = Delivery::Credited;
                } else {
                    let (input, draw) = self.held.remove(&id).context("missing pipelined draw")?;
                    self.continue_decode(input, &draw)?;
                    credits.push((id, draw));
                }
            }
            PREFILL | TOKEN | PIPE | CHAIN => {
                let d = existing.context("invalid lease")?;
                let mut input = Input::new(d);
                let lane = if m.opcode != PREFILL {
                    let mut bytes = m.data.as_slice();
                    if m.opcode == PIPE {
                        ensure!(
                            !self.legacy_draft
                                && d.role == 0
                                && bytes.len() >= wire::Sample::HEADER_BYTES
                        );
                        input.delivery = Delivery::Initial;
                        input.eos = wire::decode(&bytes[wire::Sample::HEADER_BYTES..])?;
                        bytes = &bytes[..wire::Sample::HEADER_BYTES];
                    }
                    if m.opcode == CHAIN {
                        ensure!(self.draft.is_some() && d.role == 0 && bytes.len() >= 8);
                        input.chain_reply = true;
                        input.depth = u32::from_le_bytes(bytes[..4].try_into()?);
                        let n = u32::from_le_bytes(bytes[4..8].try_into()?) as usize;
                        ensure!(
                            (1..=dspark::DFLASH2_MAX_K).contains(&input.depth)
                                && n <= (bytes.len() - 8) / 4
                        );
                        input.depth = input.depth.min(self.draft_max_k);
                        input.min_confidence = self.draft_confidence_threshold;
                        input.min_cumulative_confidence =
                            self.draft_cumulative_confidence_threshold;
                        input.eos = wire::decode(&bytes[8..8 + n * 4])?;
                        bytes = &bytes[8 + n * 4..];
                    }
                    let sample = wire::Sample::unpack_with_cache(
                        bytes,
                        self.vocab,
                        !self.cached_mask.is_empty(),
                    )?;
                    if m.opcode == PIPE {
                        ensure!(
                            sample.page.is_none()
                                && sample.sampler.remaining_tokens > 0
                                && d.committed_pos + u64::from(sample.sampler.remaining_tokens)
                                    <= CONTEXT
                                        .min(self.pages[d.slot_id as usize].len() as u64 * 64)
                        );
                    }
                    if input.depth > 0 {
                        ensure!(
                            input.depth < sample.sampler.remaining_tokens && sample.page.is_none()
                        );
                    }
                    if let Some(page) = sample.page {
                        let pages = &mut self.pages[d.slot_id as usize];
                        ensure!(
                            d.committed_pos == pages.len() as u64 * 64 && d.committed_pos < CONTEXT
                        );
                        pages.push(page.into());
                    }
                    input.desc.sampler = sample.sampler;
                    input.ids.push(sample.input);
                    input.mask = sample.mask;
                    input.use_cached_mask = sample.use_cached_mask;
                    if d.role == 1 {
                        Lane::Priority
                    } else {
                        Lane::Decode
                    }
                } else {
                    input.ids = wire::decode(&m.data)?;
                    if input.ids.first() == Some(&u32::MAX) {
                        input.images = Some(Arc::new(wire::Images::parse(&mut input.ids)?));
                    }
                    ensure!(input.ids.iter().all(|&id| id < self.vocab));
                    if d.role == 1 {
                        Lane::PriorityPrefill
                    } else {
                        Lane::Prefill
                    }
                };
                // Keep the slot active between token requests, even when
                // there is no decode command in the current scheduler pass.
                if lane.is_prefill() {
                    self.decoding.remove(&id);
                } else {
                    self.decoding.insert(id);
                }
                let work = Work {
                    id,
                    lane,
                    remaining: input.ids.len().try_into()?,
                    position: d.committed_pos,
                    queued_at: self.now(),
                };
                if !self.legacy_draft && m.opcode == PIPE {
                    self.pipeline.push(work);
                } else {
                    self.scheduler.push(work)?;
                }
                ensure!(
                    self.pending.insert(id, input).is_none(),
                    "duplicate command"
                );
            }
            _ => bail!("unknown opcode"),
        }
        Ok(())
    }

    // Only publication grants one step of lookahead. A slow or disconnected
    // stream can hold one result, but can never recursively schedule more.
    fn continue_decode(&mut self, mut input: Input, draw: &Draw) -> Result<()> {
        let d = input.desc;
        if d.sampler.remaining_tokens <= 1 || input.eos.contains(&draw.token) {
            return Ok(());
        }
        ensure!(
            draw.token < self.vocab
                && (!input.use_cached_mask
                    || hdlab_core::sampling::allowed(&self.cached_mask, draw.token))
        );
        input.desc = self.slots[d.slot_id as usize].context("missing decode slot")?;
        input.desc.sampler = SamplerC {
            remaining_tokens: d.sampler.remaining_tokens - 1,
            rng_offset: draw.next_offset,
            ..d.sampler
        };
        input.ids[0] = draw.token;
        input.delivery = Delivery::Ahead;
        // Only PIPE and CREDIT can reach here. A credit received before
        // dispatch changes delivery in pending without duplicating work.
        self.pipeline.push(Work {
            id: d.seq_id,
            lane: Lane::Decode,
            remaining: 1,
            position: input.desc.committed_pos,
            queued_at: self.now(),
        });
        ensure!(self.pending.insert(d.seq_id, input).is_none());
        Ok(())
    }

    /// Return the number of decode streams served together (zero for prefill).
    fn run_pass(&mut self, ep: &mut Endpoint) -> Result<usize> {
        if pipeline_ready(
            self.legacy_draft,
            &self.pipeline,
            &self.pending,
            &self.decoding,
            self.admitted,
        ) {
            for w in self.pipeline.drain(..) {
                self.scheduler.push(w)?;
            }
        }
        let budget = prefill_budget(self.prefill_rows, self.decoding.len());
        let work = self
            .scheduler
            .next_batch(self.now(), 1000, self.slots.len(), budget);
        let Some(first) = work.first() else {
            bail!("empty scheduler pass")
        };
        let prefill = first.lane.is_prefill();
        if !self.legacy_draft {
            self.admitted = prefill && !self.pipeline.is_empty();
        }
        let mut inputs = Vec::with_capacity(work.len());
        for w in work {
            let mut input = self.pending.remove(&w.id).context("missing command")?;
            input.lora_pack = self.lora[input.desc.slot_id as usize];
            let d = self.slots[input.desc.slot_id as usize].context("invalidated lease")?;
            ensure!(d.seq_id == w.id && d.committed_pos == w.position);
            if prefill {
                input.desc = d;
                if input.ids.len() > w.remaining as usize {
                    let mut rest = Input::new(d);
                    rest.images = input.images.clone();
                    rest.ids = input.ids.split_off(w.remaining as usize);
                    self.pending.insert(w.id, rest);
                }
            }
            ensure!(input.ids.len() == w.remaining as usize);
            inputs.push(input);
        }
        let width = inputs.len();
        let active = self.decoding.len() as u32;
        // Mixed PIPE/TOKEN batches retain the normal batched path. CHAIN
        // framing also supports a single draw on a baseline or skipped pass.
        let started = (!prefill && self.draft.is_some()).then(Instant::now);
        let cap = inputs.iter().map(|i| i.depth).min().unwrap_or(0);
        if !prefill && let Some(draft) = self.draft.as_mut() {
            let has_lora = inputs
                .iter()
                .any(|i| i.lora_pack & 0xffff != 0 && i.lora_pack >> 16 != 0);
            draft.select(
                active,
                (inputs.len() == 1).then_some(inputs[0].desc.seq_id),
                has_lora,
            );
        }
        if cap > 0 {
            let exact = std::env::var("HDLAB_VERIFY_EXACT").as_deref() == Ok("1");
            let with_lora = std::env::var("HDLAB_DSPARK_WITH_LORA").as_deref() == Ok("1");
            for input in &mut inputs {
                if self.dspark_skip_multi_ingest
                    && self.dspark_ring_stale[input.desc.slot_id as usize]
                {
                    input.depth = 0;
                }
                input.configure_draft(self.batched_draft, exact, with_lora);
            }
        }
        if cap > 0 && inputs.iter().any(|i| i.depth > 0) {
            let ctrl_depth = self
                .draft
                .as_mut()
                .context("missing draft controller")?
                .depth(active, cap, width == active as usize);
            let (depth, roots) = if self.is_dflash2 {
                dspark::draft_layout(ctrl_depth, self.draft_tree.as_deref(), true)
            } else {
                (ctrl_depth, 0)
            };
            for input in &mut inputs {
                input.tree_roots = dspark::trim_tree_roots(roots, input.depth.min(depth));
            }
            if depth > 0 {
                let mut proposed_total = 0u32;
                let (chains, accepted) = if self.batched_draft && inputs.len() > 1 {
                    let result = self.verify_chains_batched(ep, &mut inputs, depth)?;
                    proposed_total = result
                        .0
                        .iter()
                        .map(|(_, reply)| reply.proposed_count())
                        .sum();
                    result
                } else {
                    // Each backend call has tx=0 and one persistent slot_id.
                    // Finish commit and poll the device prefix before reusing
                    // shadow zero. Publish together so the next round coalesces.
                    let mut chains = Vec::with_capacity(width);
                    let mut accepted = 0;
                    for input in &mut inputs {
                        input.depth = input.depth.min(depth);
                        let mut proposed = 0;
                        let verified = if input.depth > 0 {
                            let verified = self.verify_chain(ep, input, &mut proposed)?;
                            if proposed > 0 {
                                proposed_total += proposed;
                            } else if verified.is_none() && self.dspark_skip_multi_ingest {
                                self.dspark_ring_stale[input.desc.slot_id as usize] = true;
                            }
                            verified
                        } else {
                            None
                        };
                        let reply = if let Some((reply, n)) = verified {
                            accepted += n;
                            reply
                        } else {
                            let draw = self
                                .execute(ep, 2, std::slice::from_ref(input))?
                                .pop()
                                .context("missing fallback draw")?;
                            let mut reply = wire::ChainReply::new();
                            reply.proposed(proposed);
                            reply.push(
                                &draw,
                                draw.top.iter().map(|&(id, score)| (id, score as f32)),
                            )?;
                            reply
                        };
                        chains.push((input.desc.seq_id, reply));
                    }
                    (chains, accepted)
                };
                let elapsed = started.unwrap().elapsed().as_secs_f64();
                let draft = self.draft.as_mut().unwrap();
                if proposed_total > 0 {
                    draft.observe(active, ctrl_depth, width, accepted, elapsed);
                } else {
                    draft.plain(active, width, elapsed);
                }
                let mut replies = ep.replies();
                for (id, reply) in chains {
                    replies.push(id, CHAIN, reply.bytes())?;
                }
                return Ok(width);
            }
        }
        let draws = self.execute(ep, if prefill { 1 } else { 2 }, &inputs)?;
        if !prefill && self.dspark_skip_multi_ingest && inputs.len() > 1 {
            for input in &inputs {
                self.dspark_ring_stale[input.desc.slot_id as usize] = true;
            }
        }
        if let Some(start) = started {
            self.draft
                .as_mut()
                .unwrap()
                .plain(active, width, start.elapsed().as_secs_f64());
        }
        let mut replies = ep.replies();
        let mut data = [0; 16 + 20 * 8];
        let mut draws = draws.into_iter();
        for input in inputs {
            let id = input.desc.seq_id;
            let draw = draws.next();
            if input.chain_reply {
                let draw = &draw.context("missing chain draw")?;
                let mut reply = wire::ChainReply::new();
                reply.push(draw, draw.top.iter().map(|&(id, score)| (id, score as f32)))?;
                replies.push(id, CHAIN, reply.bytes())?;
            } else if !prefill {
                let draw = draw.context("missing decode draw")?;
                match input.delivery {
                    Delivery::Normal => replies.push(id, TOKEN, wire::result(&draw, &mut data)?)?,
                    Delivery::Ahead => ensure!(self.held.insert(id, (input, draw)).is_none()),
                    Delivery::Initial | Delivery::Credited => {
                        let op = if input.delivery == Delivery::Initial {
                            PIPE
                        } else {
                            CREDIT
                        };
                        self.continue_decode(input, &draw)?;
                        replies.push(id, op, wire::result(&draw, &mut data)?)?;
                    }
                }
            } else if !self.pending.contains_key(&id) {
                replies.push(id, PREFILL, &[])?;
            }
        }
        Ok(if prefill { 0 } else { width })
    }

    fn serve<const TRACE: bool>(&mut self, ep: &mut Endpoint) -> Result<()> {
        // Select once at startup. In particular, do not poll an atomic or
        // read the clock on every empty-ring spin in the normal build.
        let timestamp = || if TRACE { timetable::now() } else { 0 };
        let mut idle = Instant::now();
        let mut controls = Vec::new();
        let mut credits = Vec::with_capacity(self.slots.len());
        let mut last_decode_width = 0;
        let mut idle_start = timestamp();
        let mut recheck = None;
        loop {
            // Bound both command collection and the wait for slower streams.
            // A single occupied slot and already queued quanta run immediately.
            if TRACE && timetable::stopping() {
                return Ok(());
            }
            let mut pass = if TRACE && !self.pending.is_empty() {
                idle_start
            } else {
                0
            };
            let mut collect_start = 0;
            let mut collect_until = None;
            let mut expected = 0;
            let mut decode_start = None;
            let mut timed_out = false;
            for _ in 0..self.slots.len() {
                let msg = loop {
                    if let Some(p) = &mut self.puncher {
                        p.drain(self.bundles.as_mut(), self.vram_state_pool.as_mut(), ep)?;
                    }
                    let recv = timestamp();
                    if let Some(msg) = ep.receive()? {
                        if recv != 0 {
                            let end = timestamp();
                            if pass == 0 {
                                pass = recv;
                                timetable::record(
                                    "wk_idle_wait",
                                    idle_start,
                                    pass,
                                    0,
                                    0,
                                    0,
                                    "kind=spin",
                                );
                                idle_start = 0;
                            }
                            timetable::record(
                                "wk_ipc_recv",
                                recv,
                                end,
                                timetable::step() + 1,
                                msg.id,
                                1,
                                operation(msg.opcode),
                            );
                        }
                        break Some(msg);
                    }
                    // After BEGIN, collect the newly enabled PREFILLs.
                    // A partial held batch can also receive late CREDITs
                    // here. Never wait with unpublished credit replies.
                    if !self.legacy_draft
                        && let Some(limit) = recheck
                        && credits.is_empty()
                        && controls.is_empty()
                        && self.pending.len() < self.slots.iter().flatten().count()
                        && Instant::now() < limit
                    {
                        std::hint::spin_loop();
                        continue;
                    }
                    let Some(limit) = collect_until else {
                        break None;
                    };
                    if self.pending.len() >= expected {
                        break None;
                    }
                    if Instant::now() >= limit {
                        timed_out = true;
                        break None;
                    }
                    std::hint::spin_loop();
                };
                let Some(msg) = msg else { break };
                if self.pending.is_empty() && matches!(msg.opcode, TOKEN | PIPE | CHAIN | PREFILL) {
                    let occupied = self.slots.iter().flatten().count();
                    // BEGIN and ABORT both occupy a slot until the control
                    // pass below. Neither can submit work before that reply.
                    // Keep the entire window for every other lease, including
                    // slow streams and those switching from prefill to decode.
                    expected = occupied
                        .checked_sub(controls.len())
                        .context("invalid controls")?;
                    let wait_us = collection_window_us(occupied, last_decode_width, msg.opcode);
                    let start = Instant::now();
                    collect_start = timestamp();
                    collect_until = Some(start + Duration::from_micros(wait_us));
                    decode_start = (msg.opcode != PREFILL).then_some(start);
                }
                let before = controls.len();
                self.handle(&msg, &mut controls, &mut credits, ep)?;
                // Later BEGINs were never in the snapshot. Only subtract
                // ABORT if it actually queued the release of an owned slot.
                if collect_until.is_some() && msg.opcode == ABORT && controls.len() > before {
                    expected = expected.checked_sub(1).context("invalid abort count")?;
                }
                if msg.opcode == SHUTDOWN {
                    return Ok(());
                }
                idle = Instant::now();
            }
            // Credits normally arrived during the preceding forward. Drain
            // only what is ready and publish the entire group in one wake.
            if !credits.is_empty() {
                let mut replies = ep.replies();
                let mut data = [0; 16 + 20 * 8];
                for (id, draw) in credits.drain(..) {
                    replies.push(id, CREDIT, wire::result(&draw, &mut data)?)?;
                }
            }
            if collect_start != 0 {
                timetable::record(
                    "wk_collect_wait",
                    collect_start,
                    timestamp(),
                    timetable::step() + 1,
                    0,
                    self.pending.len() as u32,
                    if timed_out {
                        "timed_out=1"
                    } else {
                        "timed_out=0"
                    },
                );
            }
            if let Some(start) = decode_start {
                ep.record_collection(start.elapsed(), timed_out);
            }
            let width = if TRACE {
                self.pending.len().max(controls.len()) as u32
            } else {
                0
            };
            let admitting = !self.legacy_draft
                && !self.pipeline.is_empty()
                && controls.iter().any(|input| input.desc.op == 1);
            if !controls.is_empty() {
                controls.sort_by_key(|input| std::cmp::Reverse(input.desc.role));
                last_decode_width = 0;
                self.execute(ep, 0, &controls)?;
                let mut replies = ep.replies();
                for input in controls.drain(..) {
                    let d = input.desc;
                    let op = if d.op == 2 {
                        ABORT
                    } else if d.role == 1 {
                        BEGIN_PM
                    } else {
                        BEGIN
                    };
                    replies.push(d.seq_id, op, &[])?;
                }
            }
            if !self.legacy_draft && !self.pipeline.is_empty() {
                if admitting {
                    self.admitted = false;
                }
                // One shared deadline per pass. A complete batch takes
                // neither the clock read nor a second collection round.
                let partial = self.pipeline.len() == self.pending.len()
                    && ((!self.held.is_empty() && self.decoding.len() >= 16)
                        || (self.admitted
                            && self.pending.len() < self.slots.iter().flatten().count()));
                if admitting || partial {
                    let limit =
                        *recheck.get_or_insert_with(|| Instant::now() + Duration::from_micros(100));
                    if Instant::now() < limit {
                        continue;
                    }
                }
            }
            recheck = None;
            let ran_pass = !self.pending.is_empty();
            if ran_pass {
                last_decode_width = self.run_pass(ep)?;
                idle = Instant::now();
            }
            if pass != 0 {
                let end = timestamp();
                timetable::record(
                    "wk_pass_total",
                    pass,
                    end,
                    timetable::step(),
                    0,
                    width,
                    "kind=coordinator",
                );
                idle_start = end;
            }
            // Charge the post-decode spin to idle time, outside the completed pass.
            if ran_pass {
                if last_decode_width != 0 && self.pending.is_empty() {
                    ep.spin_command(Duration::from_micros(200));
                }
            } else if self.puncher.as_ref().is_some_and(|p| p.in_flight > 0) {
                ep.wait_command(Duration::from_millis(1));
            } else if last_decode_width != 0 || idle.elapsed() > Duration::from_millis(5) {
                let sleep = timestamp();
                if sleep != 0 {
                    timetable::record("wk_idle_wait", idle_start, sleep, 0, 0, 0, "kind=spin");
                }
                ep.wait_command(Duration::from_millis(5));
                if sleep != 0 {
                    idle_start = timestamp();
                    timetable::record("wk_idle_wait", sleep, idle_start, 0, 0, 0, "kind=futex");
                }
            } else {
                std::hint::spin_loop();
            }
        }
    }
}
// Tiered fallback and image prompts can save short, page-aligned cuts.
fn coordinator_boundary(launch: &Launch) -> u64 {
    let p = launch.profile();
    if launch.vram_prefix_cache_enabled()
        || p.is_some_and(profile::glimmer_vision)
        || p.is_some_and(profile::qwen38_vision)
    {
        64
    } else {
        p.map_or(4096, |p| p.boundary)
    }
}

fn needs_device_ring(launch: &Launch) -> bool {
    launch.live()
        && launch
            .profile()
            .is_some_and(|p| p.dspark() && p.draft != "dflash2" && !p.deepseek_v41())
}

struct CheckpointMapping {
    file: Option<std::fs::File>,
    ram_budget: u64,
    state_base: u64,
    state_extent: u64,
    bundle_budget: u64,
}

fn checkpoint_mapping(
    launch: &Launch,
    capacity: u32,
    device_ring: bool,
) -> Result<CheckpointMapping> {
    let ram = launch.ram_checkpoint_offload_enabled();
    let vram_state_ram = wants_vram_state_ram(launch);
    let ram_budget = if !ram {
        0
    } else if launch.live() {
        bundles::mapping_budget(launch.profile().context("missing live profile")?, capacity)?
    } else {
        u64::from(capacity) * (32 << 20)
    };
    let state_base = ram_budget
        .checked_next_multiple_of(4096)
        .context("VRAM state base overflow")?;
    let state_extent = if !vram_state_ram {
        0
    } else {
        let raw_budget = resolve_checkpoint_budget(launch);
        if launch.live() {
            let est_stride = launch
                .profile()
                .filter(|p| p.glimmer())
                .map(bundles::glimmer_state_slot_stride)
                .transpose()?
                .unwrap_or(0);
            if est_stride == 0 || raw_budget < est_stride {
                0
            } else {
                let slots = (raw_budget / est_stride).clamp(1, 512);
                slots
                    .checked_mul(est_stride)
                    .context("VRAM state mapping overflow")?
            }
        } else {
            let est_stride = 4096u64;
            if raw_budget < est_stride {
                0
            } else {
                let slots = (raw_budget / est_stride).clamp(1, 256);
                slots * est_stride
            }
        }
    };
    if !ram && state_extent == 0 && !device_ring {
        return Ok(CheckpointMapping {
            file: None,
            ram_budget: 0,
            state_base: 0,
            state_extent: 0,
            bundle_budget: 0,
        });
    }
    let name = if ram || device_ring {
        c"hdlab-checkpoints"
    } else {
        c"hdlab-vram-states"
    };
    let file = files::temporary(name)?;
    let bundle_budget = if !ram && state_extent == 0 {
        ring::DeviceRing::BYTES
    } else {
        state_base
            .checked_add(state_extent)
            .context("checkpoint mapping extent overflow")?
    };
    // Only the checkpoint + 2-tier state extent is advertised to the offload API.
    file.set_len(
        bundle_budget
            .checked_add(if device_ring {
                ring::DeviceRing::BYTES
            } else {
                0
            })
            .context("checkpoint trailer overflow")?,
    )?;
    #[cfg(unix)]
    ensure!(
        unsafe {
            libc::fcntl(
                file.as_raw_fd(),
                libc::F_ADD_SEALS,
                libc::F_SEAL_SHRINK | libc::F_SEAL_GROW,
            )
        } == 0
    );
    Ok(CheckpointMapping {
        file: Some(file),
        ram_budget,
        state_base,
        state_extent,
        bundle_budget,
    })
}
#[cfg(target_os = "linux")]
#[test]
fn sparse_device_ring_without_checkpoints() -> Result<()> {
    use std::os::unix::fs::MetadataExt;
    let launch = Launch::Mock(Default::default());
    let mapping = checkpoint_mapping(&launch, 1, true)?;
    let file = mapping.file.unwrap();
    let budget = mapping.bundle_budget;
    assert_eq!(budget, ring::DeviceRing::BYTES);
    assert_eq!(file.metadata()?.len(), 2 * budget);
    assert_eq!(file.metadata()?.blocks(), 0);
    let _ring = ring::DeviceRing::attach(&file, budget, 1)?;
    assert_eq!(file.metadata()?.blocks() * 512, budget);
    Ok(())
}

/// Invoked on the worker's main OS thread, before constructing an async runtime.
pub fn child(args: &[String]) -> Result<()> {
    #[cfg(windows)]
    let file = win32::receive()?;
    #[cfg(unix)]
    // systemd can signal every process in the cgroup directly. Drain via
    // the parent’s SHUTDOWN message. Parent death still delivers SIGKILL.
    // SAFETY: single-threaded worker startup, no user signal callbacks.
    unsafe {
        for sig in [libc::SIGTERM, libc::SIGINT] {
            ensure!(libc::signal(sig, libc::SIG_IGN) != libc::SIG_ERR);
        }
    }
    let trace = timetable::init(true)?;
    ensure!(args.len() == 5);
    #[cfg(windows)]
    wire::set_image_parent(args[0].parse()?)?;
    #[cfg(unix)]
    let parent = args[0].parse::<i32>()?;
    #[cfg(unix)]
    // Arm before opening the rings, then close the fork-to-prctl race.
    ensure!(
        unsafe { libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGKILL) } == 0
            && unsafe { libc::getppid() } == parent
    );
    let generation = args[1].parse()?;
    let tp = args[2].parse()?;
    let capacity = args[3].parse::<u32>()?;
    let launch = Launch::decode(&args[4])?;
    launch.validate(u32::try_from(tp)?, capacity)?;
    let execution = launch.execution();
    let skip_multi_ingest = launch.profile().is_some_and(adaptive::skip_multi_ingest);
    let json = launch.manifest_with_dspark(skip_multi_ingest)?;
    let manifest = files::temporary(c"hdlab-manifest")?;
    manifest.write_all_at(&json, 0)?;
    #[cfg(unix)]
    ensure!(
        unsafe {
            libc::fcntl(
                manifest.as_raw_fd(),
                libc::F_ADD_SEALS,
                libc::F_SEAL_WRITE | libc::F_SEAL_SHRINK | libc::F_SEAL_GROW | libc::F_SEAL_SEAL,
            )
        } == 0
    );
    #[cfg(unix)]
    let file = File::from(std::io::stdin().as_fd().try_clone_to_owned()?);
    let mut ep = Endpoint::attach(&file, generation)?;
    let ram = launch.ram_checkpoint_offload_enabled();
    let device_ring = needs_device_ring(&launch);
    let dspark = launch.live() && launch.profile().is_some_and(|p| p.dspark());
    let mapping = checkpoint_mapping(&launch, capacity, device_ring)?;
    let stream = device_ring
        .then(|| {
            ring::DeviceRing::attach(
                mapping.file.as_ref().unwrap(),
                mapping.bundle_budget,
                generation,
            )
        })
        .transpose()?;
    let manifest_fd = (files::borrow(&manifest), json.len() as u64);
    let bundle_fd = mapping
        .file
        .as_ref()
        .map(|f| (files::borrow(f), mapping.bundle_budget));
    let pm = launch.profile().map_or(1, |p| p.n_pm);
    let opening = timetable::now();
    timetable::record("cb_worker_init", trace.start, opening, 0, 0, 0, "");
    let (mut backend, caps) = if launch.live() {
        let manifest = timetable::Span::new("cb_manifest_open", 0, 0, 0, "kind=backend");
        let mut backend = Backend::with_manifest(generation, tp, manifest_fd, bundle_fd)?;
        drop(manifest);
        let caps = profile::initialize(&mut backend.group, launch.profile().unwrap())?;
        (backend, caps)
    } else {
        let _mock = timetable::Span::new("cb_arena_alloc", 0, 0, 0, "kind=mock");
        let (mock, caps) = ChaosMockBackend::with_slots(
            generation,
            tp,
            capacity,
            pm,
            Some(manifest_fd),
            bundle_fd,
            execution.cp_kv_degree,
        )?;
        (Backend { group: mock.group }, caps)
    };
    // Both initialization paths return a sealed group. Keep the group
    // outside the coordinator so the guard drops before backend shutdown,
    // including when setup or a later step fails.
    let sealed = timetable::now();
    let _guard = guard::AllocGuard::arm();
    ensure!(
        caps.vocab.div_ceil(32) as usize * 4 + wire::Sample::HEADER_BYTES <= MAX_BYTES,
        "vocabulary exceeds mask capacity"
    );
    let (_, ranks) = backend.group.stats()?;
    let pages = ranks
        .iter()
        .map(|rank| rank.page_count)
        .min()
        .context("missing rank")?;
    let slots = (capacity + pm) as usize;
    let prefill_rows = if launch.live() || launch.profile().is_some() {
        if let Some(prof) = launch.profile() {
            ensure!(prof.chunk_tokens >= 64, "chunk_tokens must be >= 64");
        }
        resolved_prefill_chunk(&launch)
    } else {
        ChaosMockBackend::MAX_ROWS
    };
    // The mock advertises raw state. Live bundle sizes include their own
    // directory, which reserves at least the VRAM header space.
    let packed = if launch.live() {
        caps.bundle_state_bytes[0]
    } else {
        caps.bundle_state_bytes[0]
            .checked_add(256)
            .context("state overflow")?
    };
    ensure!(ranks[0].page_bytes > 0);
    let vram_state_pool = if mapping.state_extent > 0
        && caps.feature_bits & HDLAB_FEATURE_VRAM_STATE_RAM != 0
    {
        let f = mapping.file.as_ref().context("missing state mapping")?;
        let align = caps.bundle_align[0].max(4096);
        match bundles::StatePool::new(
            f,
            mapping.state_base,
            mapping.state_base + mapping.state_extent,
            packed,
            align,
        ) {
            Ok(pool) => Some(pool),
            Err(err) => {
                eprintln!("hdlab-worker: 2-tier VRAM state pool unavailable, falling back: {err}");
                None
            }
        }
    } else {
        None
    };
    let state_count = if vram_state_pool.is_some() {
        0
    } else {
        usize::try_from(packed.div_ceil(ranks[0].page_bytes))?
    };
    let puncher_cap = (2 * capacity as usize)
        + vram_state_pool
            .as_ref()
            .map_or(0, bundles::StatePool::slot_count);
    let (puncher, bundles) = match (ram, vram_state_pool.is_some()) {
        (true, _) => {
            let f = mapping.file.context("missing mapping")?;
            (
                Some(Puncher::start(f.try_clone()?, puncher_cap)),
                Some(Bundles::new(
                    f,
                    caps,
                    execution,
                    capacity,
                    pages,
                    mapping.ram_budget,
                )?),
            )
        }
        (false, true) => {
            let f = mapping.file.context("missing state mapping")?;
            (Some(Puncher::start(f, puncher_cap)), None)
        }
        (false, false) => (None, None),
    };
    let mut coordinator = Coordinator {
        backend: &mut backend,
        pending: HashMap::with_capacity(slots),
        held: HashMap::with_capacity(slots),
        pipeline: Vec::new(),
        admitted: false,
        cached_mask: Vec::new(),
        clock: Instant::now(),
        prefill_rows,
        dspark_skip_multi_ingest: skip_multi_ingest,
        dspark_ring_stale: vec![false; slots],
        batched_draft: launch.profile().is_some_and(|p| p.draft == "dflash2"),
        is_dflash2: launch.profile().is_some_and(|p| p.draft == "dflash2"),
        draft_tree: launch.profile().and_then(|p| p.draft_tree.clone()),
        verify_slot_cap: launch.profile().map_or(1, |p| {
            if p.draft == "dflash2" && p.n_verify_cap > 0 {
                p.n_verify_cap as usize
            } else {
                slots
            }
        }),
        verify_row_cap: launch
            .profile()
            .map_or(prefill_rows as usize, |p| p.chunk_tokens as usize)
            .max(dspark::CHAIN_ROWS as usize),
        ordinary: capacity as usize,
        boundary: coordinator_boundary(&launch),
        vocab: caps.vocab,
        live: launch.live(),
        decoding: HashSet::with_capacity(slots),
        draft_max_k: launch
            .profile()
            .map_or(dspark::DSPARK_MAX_K, |p| p.draft_max_k),
        draft_confidence_threshold: launch
            .profile()
            .map_or(0.0, |p| p.draft_confidence_threshold),
        draft_cumulative_confidence_threshold: cumulative_confidence_threshold(
            launch
                .profile()
                .map_or(0.0, |p| p.draft_cumulative_confidence_threshold),
        ),
        legacy_draft: dspark && !DraftGate::new(launch.profile().unwrap()).enabled(),
        draft: launch
            .profile()
            .filter(|_| dspark)
            .map(AdaptiveDraftController::new),
        stream,
        tails: {
            let mut tail = profile::Tail::default();
            tail.deepseek = launch.profile().is_some_and(|p| p.deepseek_v41());
            vec![tail; slots]
        },
        puncher,
        bundles,
        vram_state_pool,
        packed,
        state_count,
        shared: vec![0; slots],
        lora: vec![0; slots],
        gens: PageGenerations {
            page_gen: vec![0; pages as usize],
            next_page_gen: 1,
        },
        pages: vec![Vec::new(); slots],
        slots: vec![None; slots],
        lease: 0,
        scheduler: Scheduler::new(
            (prefill_rows.min(MAX_PREFILL_CHUNK) / 64 * 64).max(64),
            10000,
            100,
            launch.profile().map_or(4096, |p| p.boundary),
        )?,
    };
    let (ckpt_base, ckpt_page) = coordinator
        .bundles
        .as_ref()
        .map(Bundles::base_and_page_bytes)
        .transpose()?
        .unwrap_or_default();
    let mut ready = [0u8; 64];
    ready[48..56].copy_from_slice(&caps.feature_bits.to_le_bytes());
    let tail_pages = if launch.profile().is_some_and(profile::glimmer_vision) {
        caps.host_transit_bytes.div_ceil(ranks[0].page_bytes)
    } else {
        0
    };
    ensure!(tail_pages <= pages);
    ready[56..60].copy_from_slice(&u32::try_from(tail_pages)?.to_le_bytes());
    if tail_pages > 0 {
        ready[60..64].copy_from_slice(&u32::try_from(ranks[0].page_bytes)?.to_le_bytes());
    }
    ready[..8].copy_from_slice(&generation.to_le_bytes());
    ready[8..16].copy_from_slice(&caps.layout_id.to_le_bytes());
    ready[16..24].copy_from_slice(&pages.to_le_bytes());
    ready[24..28].copy_from_slice(&caps.vocab.to_le_bytes());
    // A single request cannot exceed the model limit, the smallest rank's KV pool,
    // or an optional user-selected --max-model-len cap.
    let mut context = CONTEXT
        .min(u64::from(caps.context_tokens))
        .min(pages.saturating_mul(64));
    if let Some(limit) = launch
        .profile()
        .and_then(|p| p.max_model_len)
        .filter(|&v| v > 0)
    {
        context = context.min(limit);
    }
    ready[28..32].copy_from_slice(&(context as u32).to_le_bytes());
    ready[32..40].copy_from_slice(&ckpt_base.to_le_bytes());
    ready[40..48].copy_from_slice(&ckpt_page.to_le_bytes());
    ensure!(ep.reply(0, READY, &ready)?);
    if trace.start != 0 {
        let ready = timetable::now();
        timetable::record("cb_arena_seal", sealed, ready, 0, 0, 0, "kind=guard_ready");
        timetable::record("cb_total", trace.start, ready, 0, 0, 0, "");
        coordinator.serve::<true>(&mut ep)
    } else {
        coordinator.serve::<false>(&mut ep)
    }
}

fn cumulative_confidence_threshold(profile: f32) -> f32 {
    std::env::var("HDLAB_DRAFT_CONF_CUM")
        .ok()
        .and_then(|s| s.parse::<f32>().ok())
        .filter(|v| (0.0..=1.0).contains(v))
        .unwrap_or(profile)
}

#[test]
fn cumulative_confidence_override() {
    if let Ok(expected) = std::env::var("HDLAB_TEST_CONF_EXPECTED") {
        assert_eq!(
            cumulative_confidence_threshold(0.2),
            expected.parse::<f32>().unwrap()
        );
        return;
    }
    for (value, expected) in [
        ("0", 0.0),
        ("0.7", 0.7),
        ("1", 1.0),
        ("bad", 0.2),
        ("NaN", 0.2),
        ("-0.1", 0.2),
        ("1.1", 0.2),
    ] {
        assert!(
            Command::new(std::env::current_exe().unwrap())
                .args(["--exact", "cumulative_confidence_override"])
                .env("HDLAB_DRAFT_CONF_CUM", value)
                .env("HDLAB_TEST_CONF_EXPECTED", expected.to_string())
                .status()
                .unwrap()
                .success()
        );
    }
}

#[cfg(test)]
fn fixture_child(sleep: bool) -> std::io::Result<Child> {
    Command::new(std::env::current_exe()?)
        .args(["--exact", "fixture_process"])
        .env("HDLAB_FIXTURE_SLEEP", if sleep { "1" } else { "0" })
        .stdout(Stdio::null())
        .spawn()
}

#[test]
fn fixture_process() {
    if std::env::var("HDLAB_FIXTURE_SLEEP").as_deref() == Ok("1") {
        std::thread::sleep(Duration::from_secs(30));
    }
}

#[cfg(test)]
mod chunk_tests {
    use super::*;

    fn test_worker() -> Result<(Worker, Endpoint)> {
        let (endpoint, file) = Endpoint::fresh(1)?;
        let peer = Endpoint::attach(&file, 1)?;
        let child = fixture_child(true)?;
        let header = BundleHeader::new(1, 1, 1, Execution::default());
        let worker = Worker {
            tail_pages: 0,
            vision_page_bytes: 0,
            state_count: 2,
            state_ram_slots: 0,
            state_ram_slot_bytes: 0,
            vram_cache: Mutex::default(),
            connection: Connection::new(endpoint, child, Duration::from_secs(2))?,
            path: Default::default(),
            generation: 1,
            tp: 1,
            capacity: 1,
            launch: Launch::MockWithMode(Default::default(), PrefixCacheMode::Ram),
            lookahead: false,
            vocab: 256,
            context: 8192,
            watermarks: Default::default(),
            admission: Mutex::new(KvAdmission::for_layout(128, Default::default(), header)?),
            active_count: AtomicU32::new(0),
            free_pages: AtomicU32::new(128),
            total_pages: AtomicU32::new(128),
            header,
            checkpoints: Mutex::new(vec![CheckpointSlot {
                weak: Some(Weak::new()),
                bytes: 0,
            }]),
            checkpoint_base_bytes: 0,
            checkpoint_page_bytes: 0,
            checkpoint_budget_bytes: AtomicU64::new(u64::MAX),
            checkpoint_pressure_paused: AtomicBool::new(false),
            checkpoint_evictions: AtomicU64::new(0),
            checkpoint_skipped_budget: AtomicU64::new(0),
            reclaim_lock: Mutex::new(()),
            reclaim_seq: AtomicU64::new(1),
            cached_mask: Arc::from([]),
        };
        Ok((worker, peer))
    }

    const IMAGE_NS: Namespace = Namespace {
        cache_salt: 1,
        namespace_epoch: 1,
        nonce: 1,
    };
    fn image(first_token: u32, digest: u8) -> ImageSpan {
        ImageSpan {
            first_token,
            token_count: 4,
            grid: [1, 4, 4],
            sha256: [digest; 32],
            patches: vec![],
        }
    }

    // Exercise the real parent-side lease, save and retry paths with a scripted peer.
    fn image_turn(
        w: &Worker,
        peer: &mut Endpoint,
        id: u64,
        images: &[ImageSpan],
        prompt: &[u32],
        fail_restore: bool,
    ) -> Result<Admission> {
        std::thread::scope(|scope| {
            let job = scope.spawn(|| -> Result<Admission> {
                let a = w
                    .begin_media_request(
                        images,
                        0,
                        id,
                        IMAGE_NS,
                        prompt,
                        None,
                        1,
                        false,
                        &AtomicBool::new(false),
                        |_| false,
                    )?
                    .unwrap();
                w.finish_with_prefix(id, prompt, true)?;
                Ok(a)
            });
            let start = Instant::now();
            let mut begins = 0;
            let mut failed = false;
            while !job.is_finished() {
                assert!(start.elapsed() < Duration::from_secs(4));
                let Some(m) = peer.receive()? else {
                    std::thread::yield_now();
                    continue;
                };
                let data = match m.opcode {
                    BEGIN => {
                        begins += 1;
                        vec![]
                    }
                    PREFILL | SEED | ABORT => vec![],
                    POSITION => (prompt.len() as u64).to_le_bytes().to_vec(),
                    VRAM_RESTORE if fail_restore => {
                        failed = true;
                        u64::MAX.to_le_bytes().to_vec()
                    }
                    VRAM_SAVE | VRAM_RESTORE => 384u64.to_le_bytes().to_vec(),
                    SAVE => {
                        let cut = u64::from_le_bytes(m.data[16..24].try_into()?);
                        assert!(cut.is_multiple_of(coordinator_boundary(&w.launch)));
                        assert!(!cut.is_multiple_of(4096));
                        740u64.to_le_bytes().to_vec()
                    }
                    op => panic!("unexpected opcode {op}"),
                };
                peer.respond(m.id, m.opcode, &data)?;
            }
            let a = job.join().unwrap()?;
            assert_eq!(failed, fail_restore);
            assert_eq!(begins, 1 + usize::from(failed));
            assert!(w.vram_cache.lock().unwrap().owners.is_empty());
            Ok(a)
        })
    }

    #[test]
    fn image_restore_retry_rebinds_media() -> Result<()> {
        let (mut w, mut peer) = test_worker()?;
        w.launch = Launch::Mock(Default::default());
        let prompt = [1; 256];
        for (id, len, images, restored) in [
            (1, 64, vec![image(4, 1)], 0),
            (2, 128, vec![image(4, 1)], 0),
            (3, 128, vec![image(4, 9)], 0),
            (4, 192, vec![image(4, 1), image(128, 2)], 128),
            (5, 256, vec![image(4, 1), image(128, 2), image(192, 3)], 192),
            (6, 128, vec![], 0),
        ] {
            let a = image_turn(&w, &mut peer, id, &images, &prompt[..len], id == 2)?;
            assert_eq!(a.restored, restored, "turn {id}");
            assert!(a.vram_id.is_some());
        }
        w.vram_reset_ns(IMAGE_NS);
        assert_eq!(w.vram_stats().entries, 0);
        w.connection.fence();
        Ok(())
    }

    #[cfg(all(feature = "capability-vision", any(target_os = "linux", windows)))]
    fn vision_launch(qwen: bool) -> Result<Launch> {
        let mut p = hdlab_core::planner::Profile::load(if qwen {
            include_str!("../../../configs/qwen38_fitq10_tp1_p3_vision.toml")
        } else {
            include_str!("../../../configs/glimmer15_bf16_tp1_e1.toml")
        })?;
        p.vision = true;
        p.prefix_cache_mode = Some(PrefixCacheMode::Ram);
        Ok(Launch::Profile {
            profile: Box::new(p),
            checkpoint: Some("test".into()),
        })
    }

    #[cfg(all(feature = "capability-vision", any(target_os = "linux", windows)))]
    #[test]
    fn qwen_ram_image_checkpoint_alignment_and_identity() -> Result<()> {
        let (mut w, mut peer) = test_worker()?;
        w.launch = vision_launch(true)?;
        w.vocab = 250000;
        assert!(!w.launch.vram_prefix_cache_enabled());
        assert_eq!(coordinator_boundary(&w.launch), 64);
        w.checkpoints.lock().unwrap().push(CheckpointSlot {
            weak: Some(Weak::new()),
            bytes: 0,
        });
        let prompt = [248056; 210];
        let images = [62, 130, 198].map(|pos| ImageSpan {
            patches: vec![0; 4 * 4 * 1536],
            ..image(pos, pos as u8)
        });
        let mut tags = images.each_ref().map(ImageSpan::media_tag);
        let a = image_turn(&w, &mut peer, 1, &images[..1], &prompt[..75], false)?
            .checkpoint
            .unwrap();
        let b = image_turn(&w, &mut peer, 2, &images, &prompt, false)?
            .checkpoint
            .unwrap();
        assert_eq!((a.len_tokens(), b.len_tokens()), (64, 192));
        assert_eq!(&*a.media, &tags[..1]);
        assert_eq!(&*b.media, &tags[..2]);
        assert!(a.is_strict_prefix_of(&b));
        assert!(a.matches(&w, IMAGE_NS, &prompt, &tags));
        assert!(b.matches(&w, IMAGE_NS, &prompt, &tags));
        assert!(!a.matches(&w, IMAGE_NS, &prompt, &[]));
        tags[1].sha256 = [0; 32];
        assert!(a.matches(&w, IMAGE_NS, &prompt, &tags));
        assert!(!b.matches(&w, IMAGE_NS, &prompt, &tags));
        tags[0].sha256 = [0; 32];
        assert!(!a.matches(&w, IMAGE_NS, &prompt, &tags));
        let mut b = Arc::try_unwrap(b).ok().unwrap();
        b.media[0] = tags[0];
        assert!(!a.is_strict_prefix_of(&b));
        w.connection.fence();
        Ok(())
    }

    #[test]
    fn invalid_images_never_bind() -> Result<()> {
        let (mut w, mut peer) = test_worker()?;
        w.vocab = 250000;
        let mut reject = |w: &Worker, images: &[ImageSpan], prompt: &[u32]| -> Result<()> {
            assert!(
                w.begin_media_request(
                    images,
                    0,
                    1,
                    IMAGE_NS,
                    prompt,
                    None,
                    1,
                    false,
                    &AtomicBool::new(false),
                    |_| false
                )
                .is_err()
            );
            assert!(peer.receive()?.is_none());
            assert_eq!(w.active(), 0);
            assert!(w.vram_cache.lock().unwrap().owners.is_empty());
            Ok(())
        };
        for images in [
            vec![image(8, 1), image(0, 2)],
            vec![image(4, 1), image(7, 2)],
            vec![image(70, 1)],
            vec![image(u32::MAX, 1)],
            vec![ImageSpan {
                token_count: 0,
                ..image(0, 1)
            }],
            vec![ImageSpan {
                grid: [1, 1, 16],
                ..image(0, 1)
            }],
            vec![ImageSpan {
                grid: [1, 4, 6],
                ..image(0, 1)
            }],
            vec![ImageSpan {
                patches: vec![0],
                ..image(0, 1)
            }],
            (0..17).map(|i| image(i * 4, 1)).collect(),
        ] {
            reject(&w, &images, &[1; 72])?;
        }
        #[cfg(all(feature = "capability-vision", any(target_os = "linux", windows)))]
        for (qwen, pad, width) in [(true, 248056, 1536), (false, 200092, 1176)] {
            w.launch = vision_launch(qwen)?;
            let mut img = ImageSpan {
                patches: vec![0; 4 * 4 * width],
                ..image(0, 1)
            };
            w.validate_images(std::slice::from_ref(&img), &[pad; 4])?;
            reject(&w, std::slice::from_ref(&img), &[pad, pad, 0, pad, 1])?;
            reject(&w, std::slice::from_ref(&img), &[pad; 4])?;
            if qwen {
                if let Launch::Profile { profile, .. } = &mut w.launch {
                    profile.vision = false;
                }
                reject(&w, std::slice::from_ref(&img), &[pad; 5])?;
                w.launch = vision_launch(qwen)?;
            }
            img.patches.resize(4 * 4 * (1536 + 1176 - width), 0);
            reject(&w, &[img], &[pad; 5])?;
        }
        w.connection.fence();
        Ok(())
    }

    #[test]
    fn failed_vram_saves_release_pages_and_restore_retries_cold() -> Result<()> {
        let (mut w, mut peer) = test_worker()?;
        w.launch = Launch::Mock(Default::default());
        let ns = Namespace {
            cache_salt: 1,
            namespace_epoch: 1,
            nonce: 1,
        };
        for id in 1..=3 {
            let prompt = vec![1; 65 + usize::from(id == 3)];
            std::thread::scope(|scope| {
                let job = scope.spawn(|| -> Result<()> {
                    if id == 2 {
                        assert!(w.bind(
                            0,
                            id,
                            ns,
                            &prompt,
                            0,
                            None,
                            false,
                            None,
                            &Arc::from([])
                        )?);
                    } else {
                        let a = w.begin_request(id, ns, &prompt, None, 1, false)?.unwrap();
                        assert_eq!(a.restored, 0);
                        assert!(a.vram_id.is_none());
                        assert_eq!(
                            w.admission.lock().unwrap().free_pages(),
                            if id == 1 { 126 } else { 122 }
                        );
                    }
                    assert_eq!(w.finish_with_prefix(id, &prompt, true)?.is_some(), id == 2);
                    Ok(())
                });
                let start = Instant::now();
                let mut aborted = 0;
                let mut saves = 0;
                let mut prefilled = 0;
                loop {
                    assert!(start.elapsed() < Duration::from_secs(3));
                    let Some(m) = peer.receive().unwrap() else {
                        std::thread::yield_now();
                        continue;
                    };
                    let response = match m.opcode {
                        BEGIN => {
                            assert_eq!(
                                u32::from_le_bytes(m.data[16..20].try_into().unwrap()),
                                u32::from(id == 3 && aborted == 0)
                            );
                            vec![]
                        }
                        PREFILL => {
                            prefilled += m.data.len() / 4;
                            vec![]
                        }
                        POSITION => (prompt.len() as u64).to_le_bytes().to_vec(),
                        VRAM_SAVE => {
                            saves += 1;
                            (if id == 2 { 384 } else { u64::MAX })
                                .to_le_bytes()
                                .to_vec()
                        }
                        VRAM_RESTORE => u64::MAX.to_le_bytes().to_vec(),
                        ABORT => {
                            aborted += 1;
                            vec![]
                        }
                        _ => panic!("unexpected opcode {}", m.opcode),
                    };
                    peer.respond(id, m.opcode, &response).unwrap();
                    if aborted == 1 + usize::from(id == 3) {
                        break;
                    }
                }
                job.join().unwrap().unwrap();
                assert_eq!(prefilled, if id == 2 { 0 } else { prompt.len() });
                assert_eq!(saves, if id == 2 { 1 } else { 2 });
            });
            assert_eq!(w.active(), 0);
            assert_eq!(w.kv().free_pages(), if id == 1 { 128 } else { 124 });
            assert_eq!(w.effective_free_ratio(), 1.);
        }
        w.vram_reset_ns(ns);
        assert_eq!(w.free_ratio(), 1.);
        w.connection.fence();
        Ok(())
    }
    #[test]
    fn checkpoint_budget_caps_bytes_and_reclaims_evicted() -> Result<()> {
        let (mut worker, mut peer) = test_worker()?;
        worker.checkpoints = Mutex::new(vec![
            CheckpointSlot {
                weak: Some(Weak::new()),
                bytes: 0,
            };
            4
        ]);
        worker.checkpoint_base_bytes = 100;
        worker.checkpoint_page_bytes = 10;
        // Cut=4096 => 64 pages => 740 bytes estimate. Budget fits exactly 2 checkpoints.
        worker.set_checkpoint_budget(1500);
        let ns = Namespace {
            cache_salt: 1,
            namespace_epoch: 1,
            nonce: 1,
        };
        let mut live_cps: Vec<Arc<Checkpoint>> = Vec::new();
        let cancel = AtomicBool::new(false);
        let run_one = |id: u64,
                       peer: &mut Endpoint,
                       live_cps: &mut Vec<Arc<Checkpoint>>|
         -> Result<Option<Arc<Checkpoint>>> {
            let evicted_ref = Mutex::new(std::mem::take(live_cps));
            let res = std::thread::scope(|scope| {
                let evicted_ref = &evicted_ref;
                let worker = &worker;
                let cancel = &cancel;
                let req = scope.spawn(move || {
                    worker.begin_request_cancellable(
                        id,
                        ns,
                        &[1; 4096],
                        None,
                        1,
                        false,
                        cancel,
                        |deficit| {
                            let mut v = evicted_ref.lock().unwrap();
                            let avail: u64 = v.iter().map(|c| c.shm_bytes()).sum();
                            if avail < deficit && deficit > 0 {
                                return false;
                            }
                            if !v.is_empty() {
                                v.remove(0);
                                true
                            } else {
                                false
                            }
                        },
                    )
                });
                let start = Instant::now();
                let mut reclaimed_idx = Vec::new();
                loop {
                    assert!(start.elapsed() < Duration::from_secs(3));
                    if req.is_finished() {
                        break;
                    }
                    let Some(m) = peer.receive().unwrap() else {
                        std::thread::yield_now();
                        continue;
                    };
                    match m.opcode {
                        BEGIN | PREFILL => {
                            peer.respond(id, m.opcode, &[]).unwrap();
                        }
                        SAVE => {
                            peer.respond(id, SAVE, &740u64.to_le_bytes()).unwrap();
                        }
                        RECLAIM => {
                            for raw in m.data.as_chunks::<8>().0 {
                                reclaimed_idx.push(u64::from_le_bytes(*raw));
                            }
                            peer.respond(m.id, RECLAIM, &740u64.to_le_bytes()).unwrap();
                        }
                        _ => peer.respond(m.id, m.opcode, &[]).unwrap(),
                    }
                }
                let adm = req.join().unwrap()?.unwrap();
                Ok((adm.checkpoint, reclaimed_idx))
            })
            .map(|(cp, _)| cp);
            *live_cps = evicted_ref.into_inner().unwrap();
            res
        };
        let finish_one = |id: u64, peer: &mut Endpoint| -> Result<()> {
            std::thread::scope(|scope| {
                let worker = &worker;
                let fin = scope.spawn(move || worker.finish(id));
                let start = Instant::now();
                while !fin.is_finished() {
                    assert!(start.elapsed() < Duration::from_secs(3));
                    if let Some(m) = peer.receive().unwrap() {
                        peer.respond(m.id, m.opcode, &[]).unwrap();
                    } else {
                        std::thread::yield_now();
                    }
                }
                fin.join().unwrap()
            })
        };
        let cp1 = run_one(1, &mut peer, &mut live_cps)?.expect("first save");
        finish_one(1, &mut peer)?;
        live_cps.push(cp1);
        let cp2 = run_one(2, &mut peer, &mut live_cps)?.expect("second save");
        finish_one(2, &mut peer)?;
        live_cps.push(cp2);
        assert_eq!(worker.checkpoint_stats().live_bytes, 1480);
        // Third save must evict slot 0, reclaim it, and keep live_bytes == 1480 <= 1500.
        let cp3 = run_one(3, &mut peer, &mut live_cps)?.expect("third save after eviction");
        finish_one(3, &mut peer)?;
        live_cps.push(cp3);
        let st = worker.checkpoint_stats();
        assert_eq!(st.live_bytes, 1480);
        assert!(st.evictions >= 1);
        // Budget smaller than a single checkpoint gracefully skips SAVE without failing.
        worker.set_checkpoint_budget(500);
        let cp4 = run_one(4, &mut peer, &mut live_cps)?;
        finish_one(4, &mut peer)?;
        assert!(cp4.is_none());
        assert_eq!(worker.checkpoint_stats().skipped_budget, 1);
        // P1-1: when deficit exceeds evictable bytes, do NOT wipe the other checkpoints!
        worker.set_checkpoint_budget(1500);
        let ev_before = worker.checkpoint_stats().evictions;
        assert_eq!(live_cps.len(), 2);
        // Simulate one 900-byte non-evictable holder so deficit (900+740-1500=140) is smaller than
        // live_cps total only when evictable >= deficit; set budget=1000 so evict(480) sees 0 evictable
        // once we make budget=1400 with live_cps empty vs huge needed.
        worker.set_checkpoint_budget(1000);
        let _pinned = live_cps.remove(0); // 740 bytes un-evictable, 1x740 evictable (total=1480)
        // needed=740, other=740+740=1480, deficit=1220 > evictable(740) -> MUST NOT evict live_cps[0]!
        let cp5 = run_one(5, &mut peer, &mut live_cps)?;
        finish_one(5, &mut peer)?;
        assert!(cp5.is_none());
        assert_eq!(
            live_cps.len(),
            1,
            "un-satisfiable deficit must not wipe cache"
        );
        assert_eq!(worker.checkpoint_stats().evictions, ev_before);
        Ok(())
    }

    #[test]
    fn muse_glimmer_reserves_checkpoint() -> Result<()> {
        let (mut worker, _peer) = test_worker()?;
        worker.connection.fence();
        let mut profile = hdlab_core::planner::Profile::load(include_str!(
            "../../../configs/glimmer15_bf16_tp1_e1.toml"
        ))?;
        for model in ["muse-glimmer-1.5", "muse_glimmer15", "muse-glimmer-1.5-30b"] {
            profile.model = model.into();
            profile.boundary = 1024;
            profile.prefix_cache_mode = Some(PrefixCacheMode::Ram);
            worker.launch = Launch::Profile {
                profile: Box::new(profile.clone()),
                checkpoint: Some("test".into()),
            };
            assert!(worker.launch.supports_checkpoint_offload(), "{model}");
            assert_eq!(worker.checkpoint_cut(3071), 2048);
            assert_eq!(worker.reserve_checkpoint(), Some(0), "{model}");
            worker.checkpoints.lock().unwrap()[0] = CheckpointSlot {
                weak: Some(Weak::new()),
                bytes: 0,
            };
        }
        worker.launch = Launch::MockWithMode(Default::default(), PrefixCacheMode::Ram);
        assert!(worker.launch.supports_checkpoint_offload());
        assert_eq!(worker.reserve_checkpoint(), Some(0));
        Ok(())
    }

    #[test]
    fn cancelled_prefill_and_malformed_save_release_every_lease() -> Result<()> {
        let (worker, mut peer) = test_worker()?;
        let ns = Namespace {
            cache_salt: 1,
            namespace_epoch: 1,
            nonce: 1,
        };
        for id in 1..=2 {
            let cancel = AtomicBool::new(false);
            std::thread::scope(|scope| {
                let request = scope.spawn(|| {
                    worker.begin_request_cancellable(
                        id,
                        ns,
                        &[1; 4096],
                        None,
                        1,
                        false,
                        &cancel,
                        |_| false,
                    )
                });
                let mut chunks = 0;
                let start = Instant::now();
                loop {
                    assert!(start.elapsed() < Duration::from_secs(3));
                    let Some(m) = peer.receive().unwrap() else {
                        std::thread::yield_now();
                        continue;
                    };
                    match m.opcode {
                        BEGIN => assert_eq!(worker.active(), 1),
                        PREFILL => {
                            chunks += 1;
                            if id == 1 {
                                cancel.store(true, Ordering::Release);
                            }
                        }
                        SAVE => assert!(worker.checkpoints.lock().unwrap()[0].weak.is_none()),
                        ABORT => {}
                        _ => panic!("unexpected operation"),
                    }
                    // Empty SAVE acknowledgement deliberately fails decoding.
                    peer.respond(id, m.opcode, &[]).unwrap();
                    if m.opcode == ABORT {
                        break;
                    }
                }
                assert!(request.join().unwrap().is_err());
                assert_eq!(
                    chunks,
                    if id == 1 {
                        1
                    } else {
                        4096 / worker.prefill_chunk_tokens()
                    }
                );
            });
            assert_eq!(worker.active(), 0);
            assert_eq!(worker.free_ratio(), 1.);
            assert_eq!(worker.admission.lock().unwrap().active(), 0);
            assert_eq!(
                worker.checkpoints.lock().unwrap()[0]
                    .weak
                    .as_ref()
                    .unwrap()
                    .strong_count(),
                0
            );
        }
        worker.connection.fence();
        Ok(())
    }
    #[test]
    fn collection_never_shortens_the_window_for_a_slow_peer() {
        for width in 1..=32 {
            let normal = (100 + width as u64 * 32).min(1000);
            assert_eq!(collection_window_us(width, width, PREFILL), normal);
            for op in [TOKEN, CHAIN] {
                let expected = if width >= 2 {
                    if op == CHAIN { 3000 } else { 1000 }
                } else {
                    normal
                };
                assert_eq!(collection_window_us(width, width - 1, op), expected);
                assert_eq!(collection_window_us(width, width, op), expected);
            }
        }
    }

    #[test]
    fn lookahead_yields_to_admission_and_bypasses_legacy_draft() {
        let mut pending = HashMap::new();
        let decoding = HashSet::from([1]);
        let work = [Work {
            id: 1,
            lane: Lane::Decode,
            position: 0,
            remaining: 1,
            queued_at: 0,
        }];
        let mut input = Input::new(SlotStepDescC::default());
        input.delivery = Delivery::Ahead;
        pending.insert(1, input);
        pending.insert(2, Input::new(SlotStepDescC::default()));
        for admitted in [false, true] {
            assert!(!pipeline_ready(false, &work, &pending, &decoding, admitted));
        }
        pending.get_mut(&1).unwrap().delivery = Delivery::Credited;
        assert!(!pipeline_ready(false, &work, &pending, &decoding, false));
        assert!(pipeline_ready(false, &work, &pending, &decoding, true));
        pending.remove(&2);
        for admitted in [false, true] {
            assert!(pipeline_ready(false, &work, &pending, &decoding, admitted));
            assert!(!pipeline_ready(true, &work, &pending, &decoding, admitted));
        }
    }

    #[test]
    fn prefill_budget_tracks_competing_decodes() {
        assert_eq!(prefill_budget(4096, 0), 4096);
        assert_eq!(prefill_budget(4096, 1), 2048);
        assert_eq!(prefill_budget(4096, 8), 2048);
        assert_eq!(prefill_budget(512, 1), 512);
    }

    #[test]
    fn resolved_prefill_chunk_caps_and_aligns() {
        assert_eq!(
            resolved_prefill_chunk(&Launch::Mock(Execution::default())),
            512
        );
        assert!(wire::encode(&vec![0u32; MAX_PREFILL_CHUNK as usize]).len() <= MAX_BYTES);
        assert!(MAX_PREFILL_CHUNK <= 6553 && MAX_PREFILL_CHUNK % 64 == 0);
        let s = Scheduler::new(2048, 10000, 100, 4096).unwrap();
        drop(s);
    }
}
