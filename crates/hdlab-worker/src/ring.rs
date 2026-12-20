//! Linux memfd, with one writer and one reader per lane. The record header
//! and payload use only integers. Even untrusted bytes have a valid bit pattern.
use anyhow::{Context, Result, ensure};
use memmap2::{MmapMut, MmapOptions};
use std::{
    fs::File,
    os::fd::FromRawFd,
    sync::{
        Arc,
        atomic::{
            AtomicU32, AtomicU64,
            Ordering::{Acquire, Relaxed, Release, SeqCst},
        },
    },
    time::Duration,
};

const VERSION: u64 = 7; // CHAIN replies include the proposed token count.
// Holds a full 248,320-bit vocabulary mask plus the sampler and page ID.
pub const MAX_BYTES: usize = 32 * 1024;
pub(crate) const CAP: usize = 32;
#[repr(C, align(64))]
struct Record {
    version: AtomicU64,
    generation: AtomicU64,
    sequence: AtomicU64,
    id: AtomicU64,
    opcode: AtomicU64,
    offset: AtomicU64,
    length: AtomicU64,
    data: [AtomicU64; MAX_BYTES / 8],
}
#[repr(C, align(64))]
struct Cursor(AtomicU64);
#[repr(C)]
struct Lane {
    head: Cursor,
    tail: Cursor,
    records: [Record; CAP],
}
#[repr(C, align(64))]
#[derive(Default)]
pub(crate) struct FutexPair {
    seq: AtomicU32,
    waiters: AtomicU32,
}
impl FutexPair {
    fn notify(&self, count: i32) {
        self.seq.fetch_add(1, SeqCst);
        if self.waiters.load(SeqCst) != 0 {
            // SAFETY: 4-byte-aligned AtomicU32 in MAP_SHARED memfd. Non-private
            // FUTEX_WAKE wakes cross-process waiters sharing this mapping.
            unsafe {
                libc::syscall(
                    libc::SYS_futex,
                    self.seq.as_ptr(),
                    libc::FUTEX_WAKE,
                    count,
                    std::ptr::null::<libc::timespec>(),
                    std::ptr::null::<u32>(),
                    0_u32,
                );
            }
        }
    }
    fn notify_one(&self) {
        self.notify(1);
    }
    pub(crate) fn notify_all(&self) {
        self.notify(i32::MAX);
    }
    pub(crate) fn wait_while(&self, timeout: Duration, has_work: impl FnOnce() -> bool) {
        let expected = self.seq.load(Acquire);
        self.waiters.fetch_add(1, SeqCst);
        if !has_work() && self.seq.load(SeqCst) == expected {
            let ts = libc::timespec {
                tv_sec: timeout.as_secs().min(i64::MAX as u64) as libc::time_t,
                tv_nsec: timeout.subsec_nanos() as libc::c_long,
            };
            // SAFETY: 4-byte-aligned AtomicU32 in MAP_SHARED memfd; relative timeout in ts.
            unsafe {
                libc::syscall(
                    libc::SYS_futex,
                    self.seq.as_ptr(),
                    libc::FUTEX_WAIT,
                    expected,
                    &ts as *const libc::timespec,
                    std::ptr::null::<u32>(),
                    0_u32,
                );
            }
        }
        self.waiters.fetch_sub(1, Release);
    }
}
#[repr(C)]
struct Shared {
    commands: Lane,
    results: Lane,
    control: Lane,
    max_prefill_slots: AtomicU64,
    max_prefill_rows: AtomicU64,
    max_decode_slots: AtomicU64,
    max_decode_rows: AtomicU64,
    max_pm_decode_slots: AtomicU64,
    decode_steps: AtomicU64,
    // Fill the padding before the cache-line aligned futex pair.
    decode_collect_us: AtomicU64,
    decode_collect_timeouts: AtomicU64,
    result_futex: FutexPair,
    cmd_futex: FutexPair,
}

/// High-water marks and step count in the current worker generation.
#[derive(Clone, Copy, Debug)]
pub struct BatchStats {
    pub max_prefill_slots: u64,
    pub max_prefill_rows: u64,
    pub max_decode_slots: u64,
    pub max_decode_rows: u64,
    pub max_pm_decode_slots: u64,
    pub decode_steps: u64,
    /// From the first TOKEN/CHAIN until collection ends, excluding prefill-led passes.
    pub decode_collect_us: u64,
    pub decode_collect_timeouts: u64,
}

#[derive(Debug, PartialEq)]
pub struct Message {
    pub id: u64,
    pub opcode: u64,
    pub data: Vec<u8>,
}
impl Lane {
    fn has_pending(&self) -> bool {
        self.head.0.load(Relaxed) != self.tail.0.load(Acquire)
    }
    fn send(&self, generation: u64, id: u64, opcode: u64, data: &[u8]) -> Result<bool> {
        let seq = self.tail.0.load(Relaxed);
        if !self.write(seq, generation, id, opcode, data)? {
            return Ok(false);
        }
        self.tail.0.store(seq + 1, Release);
        Ok(true)
    }
    fn write(&self, seq: u64, generation: u64, id: u64, opcode: u64, data: &[u8]) -> Result<bool> {
        ensure!(data.len() <= MAX_BYTES);
        seq.checked_add(1).context("sequence exhausted")?;
        if seq
            .checked_sub(self.head.0.load(Acquire))
            .context("invalid cursor")?
            >= CAP as u64
        {
            return Ok(false);
        }
        let index = seq as usize % CAP;
        let r = &self.records[index];
        r.version.store(VERSION, Relaxed);
        r.generation.store(generation, Relaxed);
        r.sequence.store(seq, Relaxed);
        r.id.store(id, Relaxed);
        r.opcode.store(opcode, Relaxed);
        r.offset.store((index * MAX_BYTES) as u64, Relaxed);
        r.length.store(data.len() as u64, Relaxed);
        for (dst, chunk) in r.data.iter().zip(data.chunks(8)) {
            let mut word = [0; 8];
            word[..chunk.len()].copy_from_slice(chunk);
            dst.store(u64::from_le_bytes(word), Relaxed);
        }
        Ok(true)
    }
    fn recv(&self, generation: u64) -> Result<Option<Message>> {
        let seq = self.head.0.load(Relaxed);
        let tail = self.tail.0.load(Acquire);
        if seq == tail {
            return Ok(None);
        }
        ensure!(
            tail > seq && tail - seq <= CAP as u64,
            "invalid ring cursors"
        );
        let index = seq as usize % CAP;
        let r = &self.records[index];
        let n = r.length.load(Relaxed) as usize;
        ensure!(
            r.version.load(Relaxed) == VERSION
                && r.generation.load(Relaxed) == generation
                && r.sequence.load(Relaxed) == seq
                && r.offset.load(Relaxed) == (index * MAX_BYTES) as u64
                && n <= MAX_BYTES,
            "invalid or stale SHM record"
        );
        let mut data = Vec::with_capacity(n.div_ceil(8) * 8);
        for word in &r.data[..n.div_ceil(8)] {
            data.extend_from_slice(&word.load(Relaxed).to_le_bytes())
        }
        data.truncate(n);
        let msg = Message {
            id: r.id.load(Relaxed),
            opcode: r.opcode.load(Relaxed),
            data,
        };
        self.head.0.store(seq + 1, Release);
        Ok(Some(msg))
    }
}
#[derive(Clone)]
pub(crate) struct ResultSignal {
    map: Arc<MmapMut>,
}
impl ResultSignal {
    pub fn stats(&self) -> BatchStats {
        let s = self.shared();
        BatchStats {
            max_prefill_slots: s.max_prefill_slots.load(Relaxed),
            max_prefill_rows: s.max_prefill_rows.load(Relaxed),
            max_decode_slots: s.max_decode_slots.load(Relaxed),
            max_decode_rows: s.max_decode_rows.load(Relaxed),
            max_pm_decode_slots: s.max_pm_decode_slots.load(Relaxed),
            decode_steps: s.decode_steps.load(Relaxed),
            decode_collect_us: s.decode_collect_us.load(Relaxed),
            decode_collect_timeouts: s.decode_collect_timeouts.load(Relaxed),
        }
    }

    fn shared(&self) -> &Shared {
        // SAFETY: validated, fixed-length MAP_SHARED memfd mapping.
        unsafe { &*self.map.as_ptr().cast::<Shared>() }
    }
    pub fn has_results(&self) -> bool {
        self.shared().results.has_pending()
    }
    pub fn wait_results(&self, timeout: Duration, is_live: impl Fn() -> bool) {
        let s = self.shared();
        s.result_futex
            .wait_while(timeout, || s.results.has_pending() || !is_live());
    }
    pub fn wake_results(&self) {
        self.shared().result_futex.notify_all();
    }
}
pub(crate) struct Endpoint {
    map: Arc<MmapMut>,
    generation: u64,
}
// The consumer sees the complete pass with one release store and wake.
// Flush partial batches before waiting for credit on an already busy ring.
pub(crate) struct ReplyBatch<'a> {
    endpoint: &'a mut Endpoint,
    cursor: u64,
    start: u64,
}
impl ReplyBatch<'_> {
    fn flush(&self) {
        let s = self.endpoint.shared();
        let first = s.results.tail.0.load(Relaxed);
        if self.cursor != first {
            s.results.tail.0.store(self.cursor, Release);
            s.result_futex.notify_one();
            if self.start != 0 {
                // Only this producer can reuse these records. Each request
                // shares the batch publication and the single wake.
                let end = crate::timetable::now();
                for seq in first..self.cursor {
                    let r = &s.results.records[seq as usize % CAP];
                    crate::timetable::record(
                        "wk_ipc_reply",
                        self.start,
                        end,
                        crate::timetable::step(),
                        r.id.load(Relaxed),
                        (self.cursor - first) as u32,
                        crate::operation(r.opcode.load(Relaxed)),
                    );
                }
            }
        }
    }
    pub fn push(&mut self, id: u64, op: u64, data: &[u8]) -> Result<()> {
        let lane = &self.endpoint.shared().results;
        while !lane.write(self.cursor, self.endpoint.generation, id, op, data)? {
            self.flush();
            if self.start != 0 {
                self.start = crate::timetable::now();
            }
            std::thread::yield_now();
        }
        self.cursor += 1;
        Ok(())
    }
}
impl Drop for ReplyBatch<'_> {
    fn drop(&mut self) {
        self.flush();
    }
}
impl Endpoint {
    pub fn fresh(generation: u64) -> Result<(Self, File)> {
        ensure!(generation != 0);
        // SAFETY: successful memfd_create returns a new owned descriptor.
        let fd = unsafe {
            libc::memfd_create(
                c"hdlab-rings".as_ptr(),
                libc::MFD_CLOEXEC | libc::MFD_ALLOW_SEALING,
            )
        };
        if fd < 0 {
            return Err(std::io::Error::last_os_error().into());
        }
        let file = unsafe { File::from_raw_fd(fd) };
        file.set_len(size_of::<Shared>() as u64)?;
        let seals = libc::F_SEAL_SHRINK | libc::F_SEAL_GROW | libc::F_SEAL_SEAL;
        if unsafe { libc::fcntl(fd, libc::F_ADD_SEALS, seals) } < 0 {
            return Err(std::io::Error::last_os_error().into());
        }
        Ok((Self::attach(&file, generation)?, file))
    }
    pub fn attach(file: &File, generation: u64) -> Result<Self> {
        use std::os::fd::AsRawFd;
        let seals = unsafe { libc::fcntl(file.as_raw_fd(), libc::F_GET_SEALS) };
        ensure!(
            seals >= 0
                && seals & libc::F_SEAL_SHRINK != 0
                && file.metadata()?.len() == size_of::<Shared>() as u64
        );
        // SAFETY: sealed, fixed-length shared mapping. All access is atomic.
        let map = unsafe { MmapOptions::new().map_mut(file)? };
        ensure!(map.as_ptr().align_offset(align_of::<Shared>()) == 0);
        Ok(Self {
            map: Arc::new(map),
            generation,
        })
    }
    pub fn signal(&self) -> ResultSignal {
        ResultSignal {
            map: Arc::clone(&self.map),
        }
    }
    pub fn replies(&mut self) -> ReplyBatch<'_> {
        let cursor = self.shared().results.tail.0.load(Relaxed);
        ReplyBatch {
            endpoint: self,
            cursor,
            start: crate::timetable::now(),
        }
    }
    pub fn spin_command(&self, timeout: Duration) {
        let s = self.shared();
        let start = std::time::Instant::now();
        while !s.control.has_pending() && !s.commands.has_pending() && start.elapsed() < timeout {
            std::hint::spin_loop();
        }
    }
    pub fn wait_command(&self, timeout: Duration) {
        let s = self.shared();
        s.cmd_futex.wait_while(timeout, || {
            s.control.has_pending() || s.commands.has_pending()
        });
    }
    fn shared(&self) -> &Shared {
        // SAFETY: zero-filled memfd, exact size and alignment checked in attach.
        unsafe { &*self.map.as_ptr().cast::<Shared>() }
    }
    pub fn command(&mut self, id: u64, op: u64, data: &[u8], control: bool) -> Result<bool> {
        let s = self.shared();
        let sent =
            (if control { &s.control } else { &s.commands }).send(self.generation, id, op, data)?;
        if sent {
            s.cmd_futex.notify_one();
        }
        Ok(sent)
    }
    pub fn receive(&mut self) -> Result<Option<Message>> {
        let s = self.shared();
        if let Some(m) = s.control.recv(self.generation)? {
            return Ok(Some(m));
        }
        s.commands.recv(self.generation)
    }
    pub fn reply(&mut self, id: u64, op: u64, data: &[u8]) -> Result<bool> {
        let s = self.shared();
        let sent = s.results.send(self.generation, id, op, data)?;
        if sent {
            s.result_futex.notify_all();
        }
        Ok(sent)
    }
    pub fn respond(&mut self, id: u64, op: u64, data: &[u8]) -> Result<()> {
        let _reply = crate::timetable::enabled().then(|| {
            crate::timetable::Span::new(
                "wk_ipc_reply",
                crate::timetable::step(),
                id,
                1,
                crate::operation(op),
            )
        });
        // A completed pass can be wider than the result ring.
        while !self.reply(id, op, data)? {
            std::thread::yield_now();
        }
        Ok(())
    }
    pub fn record_collection(&self, elapsed: Duration, timed_out: bool) {
        let s = self.shared();
        s.decode_collect_us
            .fetch_add(elapsed.as_micros() as u64, Relaxed);
        if timed_out {
            s.decode_collect_timeouts.fetch_add(1, Relaxed);
        }
    }
    pub fn record_step(&self, prefill: bool, slots: usize, rows: usize, pm_first: bool) {
        let s = self.shared();
        if prefill {
            s.max_prefill_slots.fetch_max(slots as u64, Relaxed);
            s.max_prefill_rows.fetch_max(rows as u64, Relaxed);
        } else {
            s.max_decode_slots.fetch_max(slots as u64, Relaxed);
            s.max_decode_rows.fetch_max(rows as u64, Relaxed);
            if pm_first {
                s.max_pm_decode_slots.fetch_max(slots as u64, Relaxed);
            }
            s.decode_steps.fetch_add(1, Relaxed);
        }
    }
    pub fn result(&mut self) -> Result<Option<Message>> {
        self.shared().results.recv(self.generation)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn wide_pass_publishes_once_and_wraps() {
        let (mut gateway, file) = Endpoint::fresh(7).unwrap();
        let mut worker = Endpoint::attach(&file, 7).unwrap();
        for pass in 1..=3 {
            let mut batch = worker.replies();
            for id in 0..32 {
                batch.push(id, 1, &[pass]).unwrap();
                assert!(gateway.result().unwrap().is_none());
            }
            drop(batch);
            assert_eq!(
                gateway.shared().result_futex.seq.load(Acquire),
                u32::from(pass)
            );
            for id in 0..32 {
                let m = gateway.result().unwrap().unwrap();
                assert_eq!((m.id, m.data), (id, vec![pass]));
            }
        }
    }
    #[test]
    fn bounded_priority_and_stale() {
        let (mut gateway, file) = Endpoint::fresh(7).unwrap();
        let mut worker = Endpoint::attach(&file, 7).unwrap();
        for id in 0..CAP {
            assert!(gateway.command(id as u64, 1, b"abc", false).unwrap())
        }
        assert!(!gateway.command(77, 1, &[], false).unwrap());
        assert!(gateway.command(78, 2, &[], true).unwrap());
        assert_eq!(worker.receive().unwrap().unwrap().id, 78);
        assert!(Endpoint::attach(&file, 8).unwrap().receive().is_err());
        for id in 0..CAP {
            assert_eq!(
                worker.receive().unwrap().unwrap(),
                Message {
                    id: id as u64,
                    opcode: 1,
                    data: b"abc".to_vec()
                }
            )
        }
        assert!(gateway.command(0, 0, &[0; MAX_BYTES + 1], false).is_err());
        gateway.command(99, 1, &[], false).unwrap();
        gateway.shared().commands.records[0]
            .offset
            .store(u64::MAX, Release);
        assert!(worker.receive().is_err());
    }
    #[test]
    fn futex_signal_wakes_waiter_immediately() {
        let (mut gateway, file) = Endpoint::fresh(9).unwrap();
        let mut worker = Endpoint::attach(&file, 9).unwrap();
        let sig = gateway.signal();
        let handle = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(5));
            worker.reply(3, 5, b"ok").unwrap();
        });
        let start = std::time::Instant::now();
        sig.wait_results(Duration::from_secs(2), || true);
        assert!(start.elapsed() < Duration::from_millis(500));
        assert!(sig.has_results());
        assert_eq!(gateway.result().unwrap().unwrap().data, b"ok");
        handle.join().unwrap();
    }
}

// Mirrors ds::Ring in qwen38_dsampler.cuh. The producer owns each entry
// through its system release store. Only the worker publishes consumed.
pub(crate) struct DeviceRing {
    map: MmapMut,
    consumed: u64,
    epoch: u64,
}

impl DeviceRing {
    pub const BYTES: u64 = 4096;

    pub fn attach(file: &File, offset: u64, generation: u64) -> Result<Self> {
        use std::os::fd::AsRawFd;
        let seals = unsafe { libc::fcntl(file.as_raw_fd(), libc::F_GET_SEALS) };
        ensure!(
            seals >= 0
                && seals & libc::F_SEAL_SHRINK != 0
                && offset.is_multiple_of(Self::BYTES)
                && file.metadata()?.len().checked_sub(offset) == Some(Self::BYTES)
        );
        // SAFETY: private trailer of a newly created, shrink-sealed memfd.
        // The backend is opened only after initialization.
        let mut map = unsafe {
            MmapOptions::new()
                .offset(offset)
                .len(Self::BYTES as usize)
                .map_mut(file)?
        };
        map.fill(0);
        map[..8].copy_from_slice(&0x48444c4453500001_u64.to_le_bytes());
        map[8..16].copy_from_slice(&generation.to_le_bytes());
        Ok(Self {
            map,
            consumed: 0,
            epoch: 0,
        })
    }

    fn word(&self, offset: usize) -> &AtomicU64 {
        assert!(offset.is_multiple_of(8) && offset <= self.map.len() - 8);
        // SAFETY: page-aligned mapping, checked word offsets. Payload words
        // are stable from publication until the worker releases the entry.
        unsafe { &*self.map.as_ptr().add(offset).cast::<AtomicU64>() }
    }

    pub fn poll(
        &mut self,
        result: &hdlab_sys::SlotResultC,
        tokens: &[hdlab_sys::TokenResultC],
    ) -> Result<bool> {
        let ticket = self
            .consumed
            .checked_add(1)
            .context("device ring exhausted")?;
        let base = 128 + (self.consumed % 16) as usize * 128;
        let ready = self.word(base).load(Acquire);
        if ready < ticket {
            // Strict, unsupported samplers and systems without host mapping.
            return Ok(false);
        }
        let read = |offset| self.word(base + offset).load(Relaxed);
        let epoch = read(8);
        let counts = read(48);
        ensure!(
            ready == ticket
                && epoch > self.epoch
                && read(16) == result.seq_id
                && read(24) == result.slot_generation
                && read(32) == result.new_committed_pos
                && read(40) == result.next_rng_offset
                && counts as u32 == result.accepted_count
                && counts >> 32 == tokens.len() as u64
                && read(56) == u64::from(result.finish_reason)
                && (1..=crate::dspark::DSPARK_BLOCK_ROWS as usize).contains(&tokens.len()),
            "stale or inconsistent device prefix"
        );
        for (i, t) in tokens.iter().enumerate() {
            let token = (read(64 + (i / 2) * 8) >> ((i % 2) * 32)) as u32;
            ensure!(t.token_id as u32 == token, "device token mismatch");
        }
        self.word(16).store(ticket, Release);
        self.consumed = ticket;
        self.epoch = epoch;
        Ok(true)
    }
}

#[cfg(test)]
mod device_tests {
    use super::*;
    use hdlab_sys::{SlotResultC, TokenResultC};

    #[test]
    fn publication_wrap_and_stale_generation() -> Result<()> {
        let mut ring = DeviceRing {
            map: MmapMut::map_anon(DeviceRing::BYTES as usize)?,
            consumed: 0,
            epoch: 0,
        };
        let mut result = SlotResultC {
            slot_generation: 3,
            seq_id: 91,
            new_committed_pos: 65,
            next_rng_offset: 11,
            accepted_count: 1,
            token_count: 2,
            ..Default::default()
        };
        let tokens = [7, 9].map(|token_id| TokenResultC {
            token_id,
            ..Default::default()
        });
        for ticket in 1..=34 {
            let base = 128 + ((ticket - 1) % 16) as usize * 128;
            for (offset, value) in [
                (8, ticket * 2),
                (16, 91),
                (24, 3),
                (32, 65),
                (40, 11),
                (48, 2 << 32 | 1),
                (64, 9 << 32 | 7),
            ] {
                ring.word(base + offset).store(value, Relaxed);
            }
            assert!(!ring.poll(&result, &tokens)?);
            ring.word(base).store(ticket, Release);
            result.slot_generation = 4;
            assert!(ring.poll(&result, &tokens).is_err());
            assert_eq!(ring.word(16).load(Acquire), ticket - 1);
            result.slot_generation = 3;
            assert!(ring.poll(&result, &tokens)?);
            assert!(!ring.poll(&result, &tokens)?);
        }
        Ok(())
    }
}
