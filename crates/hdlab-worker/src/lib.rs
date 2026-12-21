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
#[cfg(windows)]
mod win32;
mod wire;
use anyhow::{Context, Result, bail, ensure};
use batch::{Delivery, Input};
use bundles::Bundles;
use connection::Connection;
use hdlab_core::{
    launch::Launch,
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
#[cfg(windows)]
use std::os::windows::process::CommandExt;
use std::{
    collections::{HashMap, HashSet},
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    sync::{
        Arc, Mutex, Weak,
        atomic::{AtomicBool, AtomicU32, Ordering},
    },
    time::{Duration, Instant},
};
#[cfg(unix)]
use std::{
    fs::File,
    os::{
        fd::{AsFd, AsRawFd},
        unix::process::CommandExt,
    },
};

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
fn operation(op: u64) -> &'static str {
    match op {
        TOKEN | PIPE | CREDIT => "op=TOKEN",
        CHAIN => "op=CHAIN",
        PREFILL => "op=PREFILL",
        BEGIN | BEGIN_PM => "op=BEGIN",
        ABORT => "op=ABORT",
        SHUTDOWN => "op=SHUTDOWN",
        SAVE => "op=SAVE",
        RESTORE => "op=RESTORE",
        SEED => "op=SEED",
        _ => "op=CONTROL",
    }
}
const CONTEXT: u64 = 262144;
/// The catalog owns the strong references. A slot in the SHM store cannot
/// be overwritten while a reader or a pinned entry still references it.
pub struct Checkpoint {
    generation: u64,
    header: BundleHeader,
    owner: Namespace,
    index: usize,
    version: u64,
    prefix: Box<[u32]>,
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
    pub fn matches(&self, worker: &Worker, ns: Namespace, prompt: &[u32]) -> bool {
        self.generation == worker.generation
            && self.header.same_layout(worker.header)
            && self.owner == ns
            && self.prefix.len() < prompt.len()
            && prompt.starts_with(&self.prefix)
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

fn resolved_prefill_chunk(launch: &Launch) -> u32 {
    let raw = launch
        .profile()
        .map_or(ChaosMockBackend::MAX_ROWS.min(512), |p| p.chunk_tokens);
    let cap = if launch.live() {
        MAX_PREFILL_CHUNK.min((MAX_BYTES / 4) as u32)
    } else {
        MAX_PREFILL_CHUNK
            .min(ChaosMockBackend::MAX_ROWS)
            .min((MAX_BYTES / 4) as u32)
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

pub struct Worker {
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
    admission: Mutex<KvAdmission>,
    active_count: AtomicU32,
    free_pages: AtomicU32,
    total_pages: AtomicU32,
    header: BundleHeader,
    checkpoints: Mutex<Vec<Option<Weak<Checkpoint>>>>,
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
                    && msg.data.len() == 32
                    && msg.data[..8] == generation.to_le_bytes(),
                "invalid ready handshake"
            );
            let layout = u64::from_le_bytes(msg.data[8..16].try_into()?);
            let pages = u64::from_le_bytes(msg.data[16..24].try_into()?);
            let vocab = u32::from_le_bytes(msg.data[24..28].try_into()?);
            let context = u32::from_le_bytes(msg.data[28..32].try_into()?);
            ensure!(vocab > 0 && context > 0);
            ensure!(layout != 0);
            let header = BundleHeader::new(layout, generation, tp as u32, execution);
            Ok((
                header,
                KvAdmission::for_layout(pages, watermarks, header)?,
                vocab,
                context,
            ))
        });
        let (header, admission, vocab, context) =
            handshake.inspect_err(|_| reap_failed(&mut process))?;
        Ok(Self {
            connection: Connection::new(
                endpoint,
                process,
                if launch.live() { LIVE_TIMEOUT } else { TIMEOUT },
            )?,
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
            checkpoints: Mutex::new(vec![Some(Weak::new()); capacity as usize * 2]),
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
        if !self.bind(id, ns, prompt, 0, None, false)? {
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
        id: u64,
        ns: Namespace,
        prompt: &[u32],
        output: u32,
        saved: Option<BundleHeader>,
        priority: bool,
    ) -> Result<bool> {
        ensure!(id != 0 && ns.cache_salt > 0 && ns.namespace_epoch > 0);
        ensure!(prompt.len() as u64 + u64::from(output) <= u64::from(self.context));
        ensure!(
            prompt.iter().all(|&id| id < self.vocab),
            "input ID out of range"
        );
        let prompt = prompt.len();
        let mut kv = self.admission.lock().unwrap();
        let reserved = match saved {
            Some(header) => kv.reserve_restored(id, prompt as u64, u64::from(output), header)?,
            None => kv.reserve(id, prompt as u64, u64::from(output))?,
        };
        if !reserved {
            return Ok(false);
        }
        self.free_pages
            .store(kv.free_pages() as u32, Ordering::Release);
        self.active_count.fetch_add(1, Ordering::Release);
        // Send allocated IDs once. The child must use the same page map
        // for prefill, decode and restore.
        let pages = kv.page_ids(id)?;
        let mut data = Vec::with_capacity(16 + 4 * pages.len());
        data.extend_from_slice(&ns.cache_salt.to_le_bytes());
        data.extend_from_slice(&ns.namespace_epoch.to_le_bytes());
        for &page in pages {
            data.extend_from_slice(&u32::try_from(page)?.to_le_bytes());
        }
        drop(kv);
        let reply = self
            .connection
            .call(id, if priority { BEGIN_PM } else { BEGIN }, &data);
        if !matches!(&reply, Ok(m) if matches!(m.opcode, BEGIN | BEGIN_PM)) {
            let mut kv = self.admission.lock().unwrap();
            kv.release(id);
            self.free_pages
                .store(kv.free_pages() as u32, Ordering::Release);
            self.active_count.fetch_sub(1, Ordering::Release);
        }
        Ok(reply?.opcode != PRESSURE)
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
    fn reserve_checkpoint(&self) -> Option<usize> {
        if !self.launch.supports_checkpoint_offload() {
            return None;
        }
        let mut slots = self.checkpoints.lock().unwrap();
        let index = slots
            .iter()
            .position(|slot| slot.as_ref().is_some_and(|w| w.strong_count() == 0))?;
        // Reserve across the SAVE RPC without blocking another stream.
        slots[index] = None;
        Some(index)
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
            || {},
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
        evict: impl FnOnce(),
    ) -> Result<Option<Admission>> {
        ensure!(!cancel.load(Ordering::Acquire), "request cancelled");
        // A live first draw consumes the final prompt ID exactly once.
        let prefill_len = prompt
            .len()
            .checked_sub(usize::from(self.launch.live()))
            .context("empty live prompt")?;
        let mut checkpoint = previous.filter(|p| p.matches(self, ns, prompt));
        let output = max_tokens
            .checked_add(u32::from(self.launch.live()))
            .context("output overflow")?;
        let prompt = &prompt[..prefill_len];
        if !self.bind(
            id,
            ns,
            prompt,
            output,
            checkpoint.as_deref().map(Checkpoint::header),
            priority,
        )? {
            return Ok(None);
        }
        let guard = Rollback(Some(|| {
            let _ = self.finish(id);
        }));
        ensure!(!cancel.load(Ordering::Acquire), "request cancelled");
        let leased = timetable::now();
        let restored = if let Some(p) = &checkpoint {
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
        let cut = self.checkpoint_cut(prompt.len());
        let prefill_start = timetable::now();
        self.prefill(id, &prompt[restored..cut], cancel)?;
        if cut > restored
            && let Some(index) = self.reserve_checkpoint().or_else(|| {
                evict();
                self.reserve_checkpoint()
            })
        {
            let reservation = Rollback(Some(|| {
                self.checkpoints.lock().unwrap()[index] = Some(Weak::new())
            }));
            let mut fresh = Checkpoint {
                generation: self.generation,
                header: self.admission.lock().unwrap().bundle_header(id)?,
                owner: ns,
                index,
                version: id,
                prefix: prompt[..cut].into(),
                shm_bytes: 0,
            };
            let reply = self.connection.call(id, SAVE, &fresh.wire())?;
            fresh.shm_bytes = u64::from_le_bytes(reply.data.as_slice().try_into()?);
            let fresh = Arc::new(fresh);
            self.checkpoints.lock().unwrap()[index] = Some(Arc::downgrade(&fresh));
            reservation.commit();
            checkpoint = Some(fresh);
        }
        self.prefill(id, &prompt[cut..], cancel)?;
        guard.commit();
        Ok(Some(Admission {
            leased,
            prefill_start,
            checkpoint,
            restored,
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
        let page = {
            let mut kv = self.admission.lock().unwrap();
            let page = kv.advance_with_page(id)?.map(u32::try_from).transpose()?;
            self.free_pages
                .store(kv.free_pages() as u32, Ordering::Release);
            page
        };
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
            self.admission
                .lock()
                .unwrap()
                .advance_with_page(id)?
                .is_none(),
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
        let kv = self.admission.lock().unwrap();
        if kv.page_ids(id).is_ok() && self.connection.cancel(id) {
            self.active_count.fetch_sub(1, Ordering::Release);
        }
    }
    pub fn finish(&self, id: u64) -> Result<()> {
        let (result, cancelled) = self.connection.finish(id);
        let mut kv = self.admission.lock().unwrap();

        if !cancelled && kv.page_ids(id).is_ok() {
            self.active_count.fetch_sub(1, Ordering::Release);
        }
        kv.release(id);
        self.free_pages
            .store(kv.free_pages() as u32, Ordering::Release);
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

struct Coordinator<'a> {
    boundary: u64,
    stream: Option<ring::DeviceRing>,
    bundles: Bundles,
    pages: Vec<Vec<u64>>,
    backend: &'a mut Backend,
    vocab: u32,
    live: bool,
    draft: Option<AdaptiveDraftController>,
    legacy_draft: bool,
    batched_draft: bool,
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
    fn transfer(&mut self, d: SlotStepDescC, m: &Message) -> Result<u64> {
        ensure!(m.data.len() == 33);
        let index = u64::from_le_bytes(m.data[..8].try_into()?);
        let version = u64::from_le_bytes(m.data[8..16].try_into()?);
        let t = u64::from_le_bytes(m.data[16..24].try_into()?);
        let bundle_id = u64::from_le_bytes(m.data[24..32].try_into()?);
        let header = self.bundles.header.with_root_parity(m.data[32])?;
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
        let pages: Vec<_> = path
            .iter()
            .map(|&id| PageRefC {
                id,
                generation: d.slot_generation,
                ..Default::default()
            })
            .collect();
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
        let (offset, bytes) = self.bundles.prepare(index, &mut o, path)?;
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
        self.bundles.complete(&o, path, offset, bytes)?;
        if m.opcode == RESTORE {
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
                ensure!(m.data.len() >= 16 && m.data.len().is_multiple_of(4) && existing.is_none());
                let mut range = if m.opcode == BEGIN_PM {
                    self.ordinary..self.slots.len()
                } else {
                    0..self.ordinary
                };
                let Some(slot) = range.find(|&i| self.slots[i].is_none()) else {
                    return ep.respond(id, PRESSURE, &[]);
                };
                self.pages[slot] = m.data[16..]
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
            RESTORE | SAVE => {
                let bytes = self.transfer(existing.context("missing checkpoint owner")?, m)?;
                return ep.respond(id, m.opcode, &bytes.to_le_bytes());
            }
            SEED => {
                let d = existing.context("missing restore lease")?;
                let ids = wire::decode(&m.data)?;
                ensure!(self.live && !ids.is_empty() && ids.iter().all(|&id| id < self.vocab));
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
            let d = self.slots[input.desc.slot_id as usize].context("invalidated lease")?;
            ensure!(d.seq_id == w.id && d.committed_pos == w.position);
            if prefill {
                input.desc = d;
                if input.ids.len() > w.remaining as usize {
                    let mut rest = Input::new(d);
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
        if cap > 0 {
            let depth = self
                .draft
                .as_mut()
                .context("missing draft controller")?
                .depth(active, cap, width == active as usize);
            if depth > 0 {
                let (chains, accepted) = if self.batched_draft && inputs.len() > 1 {
                    self.verify_chains_batched(ep, &mut inputs, depth)?
                } else {
                    // Each backend call has tx=0 and one persistent slot_id.
                    // Finish commit and poll the device prefix before reusing
                    // shadow zero. Publish together so the next round coalesces.
                    let mut chains = Vec::with_capacity(width);
                    let mut accepted = 0;
                    for input in &mut inputs {
                        input.depth = depth;
                        let mut proposed = 0;
                        let reply = if let Some((reply, n)) =
                            self.verify_chain(ep, input, &mut proposed)?
                        {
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
                self.draft.as_mut().unwrap().observe(
                    active,
                    depth,
                    width,
                    accepted,
                    started.unwrap().elapsed().as_secs_f64(),
                );
                let mut replies = ep.replies();
                for (id, reply) in chains {
                    replies.push(id, CHAIN, reply.bytes())?;
                }
                return Ok(width);
            }
        }
        let draws = self.execute(ep, if prefill { 1 } else { 2 }, &inputs)?;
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
            if input.depth > 0 {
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
fn needs_device_ring(launch: &Launch) -> bool {
    launch.live()
        && launch
            .profile()
            .is_some_and(|p| p.dspark() && p.draft != "dflash2")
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
    let json = launch.manifest()?;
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
    let bundles = files::temporary(c"hdlab-checkpoints")?;
    let budget = if launch.live() {
        bundles::mapping_budget(launch.profile().context("missing live profile")?, capacity)?
    } else {
        u64::from(capacity) * (32 << 20)
    };
    let dspark = launch.live() && launch.profile().is_some_and(|p| p.dspark());
    let device_ring = needs_device_ring(&launch);
    // Only the checkpoint extent is advertised to the offload API.
    bundles.set_len(
        budget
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
                bundles.as_raw_fd(),
                libc::F_ADD_SEALS,
                libc::F_SEAL_SHRINK | libc::F_SEAL_GROW,
            )
        } == 0
    );
    let stream = device_ring
        .then(|| ring::DeviceRing::attach(&bundles, budget, generation))
        .transpose()?;
    let manifest_fd = (files::borrow(&manifest), json.len() as u64);
    let bundle_fd = (files::borrow(&bundles), budget);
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
            Some(bundle_fd),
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
    let mut coordinator = Coordinator {
        backend: &mut backend,
        pending: HashMap::with_capacity(slots),
        held: HashMap::with_capacity(slots),
        pipeline: Vec::new(),
        admitted: false,
        cached_mask: Vec::new(),
        clock: Instant::now(),
        prefill_rows,
        batched_draft: launch.profile().is_some_and(|p| p.draft == "dflash2"),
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
        boundary: launch.profile().map_or(4096, |p| p.boundary),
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
        tails: vec![profile::Tail::default(); slots],
        bundles: Bundles::new(bundles, caps, execution, capacity, pages, budget)?,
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
    let mut ready = [0u8; 32];
    ready[..8].copy_from_slice(&generation.to_le_bytes());
    ready[8..16].copy_from_slice(&caps.layout_id.to_le_bytes());
    ready[16..24].copy_from_slice(&pages.to_le_bytes());
    ready[24..28].copy_from_slice(&caps.vocab.to_le_bytes());
    // A single request cannot exceed the smallest rank's entire KV pool.
    let context = CONTEXT
        .min(u64::from(caps.context_tokens))
        .min(pages.saturating_mul(64));
    ready[28..].copy_from_slice(&(context as u32).to_le_bytes());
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
            connection: Connection::new(endpoint, child, Duration::from_secs(2))?,
            path: Default::default(),
            generation: 1,
            tp: 1,
            capacity: 1,
            launch: Launch::Mock(Default::default()),
            lookahead: false,
            vocab: 256,
            context: 8192,
            watermarks: Default::default(),
            admission: Mutex::new(KvAdmission::for_layout(128, Default::default(), header)?),
            active_count: AtomicU32::new(0),
            free_pages: AtomicU32::new(128),
            total_pages: AtomicU32::new(128),
            header,
            checkpoints: Mutex::new(vec![Some(Weak::new())]),
            cached_mask: Arc::from([]),
        };
        Ok((worker, peer))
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
            worker.launch = Launch::Profile {
                profile: Box::new(profile.clone()),
                checkpoint: Some("test".into()),
            };
            assert!(worker.launch.supports_checkpoint_offload(), "{model}");
            assert_eq!(worker.checkpoint_cut(3071), 2048);
            assert_eq!(worker.reserve_checkpoint(), Some(0), "{model}");
            worker.checkpoints.lock().unwrap()[0] = Some(Weak::new());
        }
        worker.launch = Launch::Mock(Default::default());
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
                        || {},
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
                        SAVE => assert!(worker.checkpoints.lock().unwrap()[0].is_none()),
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
