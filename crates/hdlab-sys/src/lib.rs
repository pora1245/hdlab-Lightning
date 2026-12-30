#![deny(warnings)]
//! 64-bit ABI and synchronous, thread-affine group ownership.
#[cfg(not(all(
    any(target_os = "linux", target_os = "windows"),
    target_pointer_width = "64",
    target_endian = "little"
)))]
compile_error!("v1 requires little-endian 64-bit Linux or Windows");
mod bindings;
pub mod files;
pub mod timetable;
pub use bindings::*;

/// Internal Verify result bit, set alongside the accepted-token bit.
pub const HDLAB_TOKEN_FLAG_RELAXED: u32 = 1 << 3;

/// Width of the rank-indexed arrays in the current backend ABI.
pub const fn supported_abi_ranks(n: u32) -> bool {
    matches!(n, 1..=4)
}
#[cfg(unix)]
pub use std::os::fd::BorrowedFd as BorrowedOsHandle;
#[cfg(windows)]
pub use std::os::windows::io::BorrowedHandle as BorrowedOsHandle;
use std::{marker::PhantomData, ptr, rc::Rc};

// The backend reconstructs HANDLEs by sign-extending the frozen int32_t.
#[cfg(any(windows, test))]
fn checked_handle(h: isize) -> Result<i32> {
    if matches!(h, 0 | -1) || h != h as i32 as isize {
        return Err(invalid(1));
    }
    Ok(h as i32)
}

#[test]
fn win64_handles_must_round_trip_through_the_frozen_abi() {
    assert_eq!(abi_file(None).unwrap(), (-1, 0));
    for value in [1, i32::MAX, i32::MIN, -2] {
        assert_eq!(checked_handle(value as isize).unwrap(), value);
    }
    for value in [0, -1, u32::MAX as isize, 1 << 32, i32::MIN as isize - 1] {
        assert!(checked_handle(value).is_err());
    }
}

fn abi_file(file: Option<(BorrowedOsHandle<'_>, u64)>) -> Result<(i32, u64)> {
    let Some((handle, bytes)) = file else {
        return Ok((-1, 0));
    };
    #[cfg(unix)]
    let fd = std::os::fd::AsRawFd::as_raw_fd(&handle);
    #[cfg(windows)]
    let fd = {
        use std::os::windows::io::AsRawHandle;
        checked_handle(handle.as_raw_handle() as isize)?
    };
    Ok((fd, bytes))
}

#[derive(Debug)]
pub struct Error(pub Box<StatusC>);
impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let msg: Vec<_> = self
            .0
            .message
            .iter()
            .take_while(|&&b| b != 0)
            .map(|&b| b as u8)
            .collect();
        write!(
            f,
            "backend {} (generation {}, step {}): {}",
            self.0.code,
            self.0.generation,
            self.0.step_epoch,
            String::from_utf8_lossy(&msg)
        )
    }
}
impl std::error::Error for Error {}
pub type Result<T> = std::result::Result<T, Error>;
fn invalid(code: u32) -> Error {
    Error(Box::new(StatusC {
        code,
        status_class: if code >= 10 { 2 } else { 1 },
        rank: HDLAB_NONE,
        slot_id: HDLAB_NONE,
        ..Default::default()
    }))
}
fn call(f: impl FnOnce() -> StatusC) -> Result<()> {
    let s = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).map_err(|_| invalid(13))?;
    if s.abi_version != 1 || s.struct_size as usize != size_of::<StatusC>() || s.reserved0 != 0 {
        return Err(invalid(13));
    }
    if s.status_class != HDLAB_OK || s.code != 0 {
        return Err(Error(Box::new(s)));
    }
    Ok(())
}
fn len<T>(s: &[T]) -> Result<u32> {
    s.len().try_into().map_err(|_| invalid(1))
}
fn input<T>(s: &[T]) -> *const T {
    if s.is_empty() {
        ptr::null()
    } else {
        s.as_ptr()
    }
}
fn output<T>(s: &mut [T]) -> *mut T {
    if s.is_empty() {
        ptr::null_mut()
    } else {
        s.as_mut_ptr()
    }
}

pub struct GroupHandle {
    raw: GroupC,
    devices: Vec<DeviceC>,
    probe_features: u64,
    layout: u64,
    page_owner_mask: u64,
    sequence: u64,
    epoch: u64,
    fenced: bool,
    _thread: PhantomData<Rc<()>>,
}
/// Borrow host payloads separately. Any pointer values in metadata are replaced
/// by validated slice pointers for the duration of the synchronous call.
pub struct VisionInput<'a> {
    pub meta: VisionSpanC,
    pub bf16: &'a [u16],
    pub positions: &'a [i32],
}
pub struct TapInput<'a> {
    pub meta: TapC,
    pub layers: &'a [u32],
}
fn host_buffer<T>(data: &[T]) -> BufferC {
    BufferC {
        rank: HDLAB_NONE,
        bytes: size_of_val(data) as u64,
        ptr: input(data).cast(),
        ..Default::default()
    }
}
#[derive(Default)]
pub struct Step<'a> {
    pub kind: u32,
    pub bucket_rows: u32,
    /// Length of the contiguous live prefix, including slot anchors.
    pub active_rows: Option<u32>,
    pub draft_strategy: u32,
    pub slots: &'a [SlotStepDescC],
    pub rows: &'a [RowC],
    pub ids: &'a [i32],
    pub pages: &'a [PageRefC],
    pub copies: &'a [CopyBlockOp],
    pub tail: &'a [i32],
    pub history: &'a [i32],
    pub stops: &'a [i32],
    pub masks: &'a [&'a [u32]],
    pub verify_words: &'a [u32],
    pub vision: &'a [VisionInput<'a>],
    pub tap: Option<TapInput<'a>>,
}
pub struct Output<'a> {
    pub slots: &'a mut [SlotResultC],
    pub tokens: &'a mut [TokenResultC],
    pub scores: &'a mut [LogprobC],
}

impl GroupHandle {
    pub fn open(
        generation: u64,
        ids: &[i32],
        features: u64,
        manifest: Option<(BorrowedOsHandle<'_>, u64)>,
        bundle: Option<(BorrowedOsHandle<'_>, u64)>,
    ) -> Result<Self> {
        Self::probe(generation, ids, features, manifest, bundle)
    }
    pub fn probe(
        generation: u64,
        ids: &[i32],
        features: u64,
        manifest: Option<(BorrowedOsHandle<'_>, u64)>,
        bundle: Option<(BorrowedOsHandle<'_>, u64)>,
    ) -> Result<Self> {
        // SAFETY: all calls in this module use initialized ABI records. Pointers come
        // from live borrows, and probe duplicates descriptors before returning.
        if unsafe { hdlab_abi_version() } != HDLAB_ABI_VERSION || !supported_abi_ranks(len(ids)?) {
            return Err(invalid(1));
        }
        let (manifest_fd, manifest_bytes) = abi_file(manifest)?;
        let (bundle_fd, bundle_bytes) = abi_file(bundle)?;
        let o = OpenC {
            generation,
            required_features: features,
            manifest_fd,
            manifest_bytes,
            bundle_fd,
            bundle_bytes,
            device_ids: input(ids),
            device_count: len(ids)?,
            ..Default::default()
        };
        let mut devices = vec![DeviceC::default(); ids.len()];
        let mut p = ProbeC {
            devices: devices.as_mut_ptr(),
            device_capacity: len(ids)?,
            ..Default::default()
        };
        let mut raw = GroupC::default();
        call(|| unsafe { hdlab_backend_probe(&o, &mut raw, &mut p) })?;
        let h = Self {
            raw,
            devices,
            probe_features: p.feature_bits,
            layout: 0,
            page_owner_mask: 0,
            sequence: 0,
            epoch: 0,
            fenced: false,
            _thread: PhantomData,
        };
        if raw.generation != generation
            || p.device_count != o.device_count
            || p.feature_bits & features != features
        {
            return Err(invalid(13));
        }
        Ok(h)
    }
    /// Static capabilities advertised before model initialization.
    pub fn probe_features(&self) -> u64 {
        self.probe_features
    }
    pub fn devices(&self) -> &[DeviceC] {
        &self.devices
    }
    pub fn generation(&self) -> u64 {
        self.raw.generation
    }
    fn invoke(&mut self, f: impl FnOnce(*const GroupC) -> StatusC) -> Result<()> {
        if self.fenced {
            return Err(invalid(13));
        }
        let r = call(|| f(&self.raw));
        if r.as_ref()
            .is_err_and(|e| e.0.status_class == HDLAB_FATAL_STICKY_CUDA)
        {
            self.fenced = true
        }
        r
    }
    pub fn query(&mut self, a: &ArenaConfigC) -> Result<(ModelCapsC, Vec<RankCapsC>)> {
        let mut ranks = vec![RankCapsC::default(); self.devices.len()];
        let mut c = ModelCapsC {
            ranks: ranks.as_mut_ptr(),
            rank_capacity: len(&ranks)?,
            ..Default::default()
        };
        self.invoke(|g| unsafe { hdlab_query_model_caps(g, a, &mut c) })?;
        if c.generation != self.raw.generation
            || c.rank_count as usize != ranks.len()
            || c.layout_id == 0
        {
            return Err(invalid(13));
        }
        c.ranks = ptr::null_mut();
        Ok((c, ranks))
    }
    fn layout_call(
        &mut self,
        init: Option<(&ArenaConfigC, u64)>,
    ) -> Result<(ArenaLayoutC, Vec<RankCapsC>)> {
        let mut ranks = vec![RankCapsC::default(); self.devices.len()];
        let mut l = ArenaLayoutC {
            ranks: ranks.as_mut_ptr(),
            rank_capacity: len(&ranks)?,
            ..Default::default()
        };
        self.invoke(|g| unsafe {
            match init {
                Some((a, id)) => hdlab_arena_init(g, a, id, &mut l),
                None => hdlab_arena_stats(g, &mut l),
            }
        })?;
        if l.generation != self.raw.generation
            || l.rank_count as usize != ranks.len()
            || l.layout_id != init.map_or(self.layout, |(_, id)| id)
        {
            self.fenced = true;
            return Err(invalid(13));
        }
        self.layout = l.layout_id;
        self.sequence = l.collective_seq;
        l.ranks = ptr::null_mut();
        Ok((l, ranks))
    }
    pub fn stats(&mut self) -> Result<(ArenaLayoutC, Vec<RankCapsC>)> {
        self.layout_call(None)
    }
    pub fn init_and_seal(&mut self, a: &ArenaConfigC, id: u64) -> Result<()> {
        self.init_and_seal_with_degree(a, id, 1)
    }
    pub fn init_and_seal_with_degree(
        &mut self,
        a: &ArenaConfigC,
        id: u64,
        degree: u8,
    ) -> Result<()> {
        if !matches!(degree, 1 | 2 | 4) || usize::from(degree) > self.devices.len() {
            return Err(invalid(1));
        }
        self.layout_call(Some((a, id)))?;
        let (_, ranks) = self.stats()?;
        for r in ranks {
            if r.page_count != a.pages
                || r.init_peak_bytes
                    .max(r.serve_peak_bytes)
                    .checked_add(r.G)
                    .is_none_or(|x| x > r.usable_bytes)
            {
                return Err(invalid(3));
            }
        }
        self.invoke(|g| unsafe { hdlab_arena_seal(g) })?;
        if self.stats()?.0.sealed != 1 {
            return Err(invalid(14));
        }
        self.page_owner_mask = u64::from(degree - 1);
        Ok(())
    }
    pub fn run(&mut self, s: Step<'_>, out: Output<'_>) -> Result<(usize, usize, usize)> {
        // Reject invalid replacements before consuming a step epoch.
        if s.active_rows.is_some_and(|n| n as usize > s.rows.len()) {
            return Err(invalid(1));
        }
        if s.copies
            .iter()
            .any(|op| op.src.id == op.dst.id || (op.src.id ^ op.dst.id) & self.page_owner_mask != 0)
        {
            return Err(invalid(1));
        }
        // A DSpark chain shares one immutable vocabulary mask across all rows.
        let single;
        let many;
        let masks: &[BufferC] = match s.masks {
            [] => &[],
            [mask] => {
                single = host_buffer(mask);
                std::slice::from_ref(&single)
            }
            _ => {
                many = s.masks.iter().map(|m| host_buffer(m)).collect::<Vec<_>>();
                &many
            }
        };
        // @card capability_vision
        let mut vision = Vec::with_capacity(s.vision.len());
        for v in s.vision {
            let mut span = v.meta;
            let n = span.token_count as usize;
            if n == 0
                || span.hidden == 0
                || v.bf16.is_empty()
                || s.kind != 1
                || match span.encoding {
                    0 => {
                        n.checked_mul(span.hidden as usize) != Some(v.bf16.len())
                            || n.checked_mul(3) != Some(v.positions.len())
                    }
                    1 => {
                        !v.positions.is_empty()
                            || span.grid_t == 0
                            || span.grid_w == 0
                            || span.grid_h == 0
                    }
                    _ => true,
                }
            {
                return Err(invalid(1));
            }
            // Preserve the integer lease for raw patch staging. Never forward
            // a caller-supplied address, memory space, rank or byte count.
            let lease = if span.encoding == 1 {
                span.data.lease
            } else {
                0
            };
            span.data = host_buffer(v.bf16);
            span.data.lease = lease;
            span.positions = host_buffer(v.positions);
            vision.push(span);
        }
        // @end let vision: Vec<VisionSpanC> = Vec::new();
        let tap = if let Some(t) = s.tap {
            if t.layers.is_empty() {
                return Err(invalid(1));
            }
            Some(TapC {
                layer_count: len(t.layers)?,
                layer_ids: input(t.layers),
                ..t.meta
            })
        } else {
            None
        };
        let epoch = self.epoch.checked_add(1).ok_or_else(|| invalid(13))?;
        let p = StepPlanC {
            generation: self.raw.generation,
            layout_id: self.layout,
            group_epoch: 1,
            step_epoch: epoch,
            collective_seq: self.sequence,
            step_kind: s.kind,
            active_rows: s.active_rows.unwrap_or(len(s.rows)?),
            bucket_rows: s.bucket_rows,
            draft_strategy: s.draft_strategy,
            num_slots: len(s.slots)?,
            slots: input(s.slots),
            num_rows: len(s.rows)?,
            rows: input(s.rows),
            input_tokens_len: len(s.ids)?,
            input_token_ids: input(s.ids),
            flat_page_ids_len: len(s.pages)?,
            flat_page_ids: input(s.pages),
            num_copies: len(s.copies)?,
            copies: input(s.copies),
            tail_ids_len: len(s.tail)?,
            tail_ids: input(s.tail),
            history_len: len(s.history)?,
            history: input(s.history),
            stop_ids_len: len(s.stops)?,
            stop_ids: input(s.stops),
            num_grammar_masks: len(masks)?,
            grammar_masks: input(masks),
            verify_words_len: len(s.verify_words)?,
            verify_words: input(s.verify_words),
            num_vision_spans: len(&vision)?,
            vision_spans: input(&vision),
            tap_enabled: u32::from(tap.is_some()),
            tap: input(tap.as_slice()),
            ..Default::default()
        };
        let mut r = StepResultC {
            capacity: len(out.slots)?,
            results: output(out.slots),
            token_capacity: len(out.tokens)?,
            tokens: output(out.tokens),
            topk_capacity: len(out.scores)?,
            topk: output(out.scores),
            ..Default::default()
        };
        self.epoch = epoch;
        // SAFETY: the call is synchronous, with disjoint output borrows. No
        // caller-supplied raw pointer is forwarded through this safe interface.
        if let Err(e) = self.invoke(|g| {
            if timetable::enabled() {
                timetable::planned(epoch, p.num_rows, p.step_kind);
                let _call = timetable::Span::new("wk_cpp_run_step", epoch, 0, p.num_rows, "");
                unsafe { hdlab_run_step(g, &p, &mut r) }
            } else {
                unsafe { hdlab_run_step(g, &p, &mut r) }
            }
        }) {
            if e.0.code == 9 {
                self.stats()?;
            }
            return Err(e);
        }
        let counts = (
            r.num_results as usize,
            r.num_tokens as usize,
            r.num_topk as usize,
        );
        let valid = r.generation == p.generation
            && r.step_epoch == epoch
            && r.group_epoch == 1
            && r.next_collective_seq >= self.sequence
            && counts.0 == s.slots.len()
            && counts.0 <= out.slots.len()
            && counts.1 <= out.tokens.len()
            && counts.2 <= out.scores.len()
            && out.slots[..counts.0].iter().zip(s.slots).all(|(a, b)| {
                a.abi_version == HDLAB_ABI_VERSION
                    && a.struct_size as usize == size_of::<SlotResultC>()
                    && a.finish_reason <= 7
                    && (a.slot_error == 0 || a.token_count == 0)
                    && a.slot_id == b.slot_id
                    && a.seq_id == b.seq_id
                    && a.slot_generation == b.slot_generation
                    && a.cache_salt == b.cache_salt
                    && a.reserved == 0
                    && a.token_start as usize + a.token_count as usize <= counts.1
                    && (a.pending_index == HDLAB_NONE
                        || (a.pending_index >= a.token_start
                            && a.pending_index < a.token_start + a.token_count))
            })
            && out.tokens[..counts.1].iter().all(|t| {
                t.abi_version == HDLAB_ABI_VERSION
                    && t.struct_size as usize == size_of::<TokenResultC>()
                    && (t.flags & !7 == 0
                        || (p.step_kind == 4 && t.flags == (1 | HDLAB_TOKEN_FLAG_RELAXED)))
                    && t.logprob.is_finite()
                    && t.topk_offset as usize + t.topk_count as usize <= counts.2
                    && t.source_row < p.num_rows
            })
            && out.scores[..counts.2].iter().all(|v| {
                v.abi_version == HDLAB_ABI_VERSION
                    && v.struct_size as usize == size_of::<LogprobC>()
                    && v.logprob.is_finite()
            });
        if !valid {
            self.fenced = true;
            return Err(invalid(13));
        }
        self.sequence = r.next_collective_seq;
        Ok(counts)
    }
    pub fn enqueue(&mut self, mut o: OffloadC, pages: &[PageRefC]) -> Result<TransferIdC> {
        o.pages = input(pages);
        o.page_count = len(pages)?;
        o.layout_id = self.layout;
        let mut id = TransferIdC::default();
        self.invoke(|g| unsafe { hdlab_offload_enqueue(g, &o, &mut id) })?;
        Ok(id)
    }
    pub fn poll(&mut self, id: &TransferIdC) -> Result<CompletionC> {
        let mut c = CompletionC::default();
        self.invoke(|g| unsafe { hdlab_offload_poll(g, id, &mut c) })?;
        if c.id.generation != self.raw.generation
            || c.id.op_id != id.op_id
            || c.id.slot_generation != id.slot_generation
            || c.id.namespace_epoch != id.namespace_epoch
            || c.state > 3
            || (c.state == 1 && c.completed_rank_mask != (1 << self.devices.len()) - 1)
        {
            return Err(invalid(13));
        }
        Ok(c)
    }
    pub fn cancel(&mut self, id: &TransferIdC) -> Result<()> {
        self.invoke(|g| unsafe { hdlab_offload_cancel(g, id) })
    }
}
impl Drop for GroupHandle {
    fn drop(&mut self) {
        let _ = call(|| unsafe { hdlab_backend_shutdown(&self.raw) });
    }
}

/// The in-tree fixture never satisfies a live launch. The native library
/// is selected at link time using HDLAB_BACKEND_LIB_DIR.
pub const NATIVE_BACKEND: bool = cfg!(hdlab_native);

pub struct Backend {
    pub group: GroupHandle,
}
impl Backend {
    pub fn with_manifest(
        generation: u64,
        tp: usize,
        manifest: (BorrowedOsHandle<'_>, u64),
        bundle: Option<(BorrowedOsHandle<'_>, u64)>,
    ) -> Result<Self> {
        if !NATIVE_BACKEND || manifest.1 == 0 {
            return Err(invalid(2));
        }
        let ids = [0, 1, 2, 3];
        let group = GroupHandle::probe(
            generation,
            ids.get(..tp).ok_or_else(|| invalid(1))?,
            0,
            Some(manifest),
            bundle,
        )?;
        Ok(Self { group })
    }
}

pub struct ChaosMockBackend {
    pub group: GroupHandle,
    pub fail_next: Option<u32>,
}
impl ChaosMockBackend {
    pub const MAX_ROWS: u32 = 4096;
    pub fn new(generation: u64, tp: usize, n: u32) -> Result<Self> {
        Ok(Self::with_bundle(generation, tp, n, None)?.0)
    }
    pub fn with_bundle(
        generation: u64,
        tp: usize,
        n: u32,
        bundle: Option<(BorrowedOsHandle<'_>, u64)>,
    ) -> Result<(Self, ModelCapsC)> {
        Self::with_manifest(generation, tp, n, None, bundle, 1)
    }
    pub fn with_manifest(
        generation: u64,
        tp: usize,
        n: u32,
        manifest: Option<(BorrowedOsHandle<'_>, u64)>,
        bundle: Option<(BorrowedOsHandle<'_>, u64)>,
        degree: u8,
    ) -> Result<(Self, ModelCapsC)> {
        Self::with_slots(generation, tp, n, 1, manifest, bundle, degree)
    }
    pub fn with_slots(
        generation: u64,
        tp: usize,
        n: u32,
        n_pm: u32,
        manifest: Option<(BorrowedOsHandle<'_>, u64)>,
        bundle: Option<(BorrowedOsHandle<'_>, u64)>,
        degree: u8,
    ) -> Result<(Self, ModelCapsC)> {
        let ids = [0, 1, 2, 3];
        let mut group = GroupHandle::open(
            generation,
            ids.get(..tp).ok_or_else(|| invalid(1))?,
            0,
            manifest,
            bundle,
        )?;
        let a = ArenaConfigC {
            n_active: n,
            n_pm,
            n_transit: 1,
            bucket_rows: Self::MAX_ROWS,
            chunk_tokens: Self::MAX_ROWS,
            logprobs_k: 20,
            pages: u64::from(n) * 1024,
            ..Default::default()
        };
        let (caps, _) = group.query(&a)?;
        group.init_and_seal_with_degree(&a, caps.layout_id, degree)?;
        Ok((
            Self {
                group,
                fail_next: None,
            },
            caps,
        ))
    }
    pub fn run(&mut self, s: Step<'_>, out: Output<'_>) -> Result<(usize, usize, usize)> {
        if let Some(code) = self.fail_next.take() {
            self.group.fenced |= code >= 10;
            return Err(invalid(code));
        }
        self.group.run(s, out)
    }
}
