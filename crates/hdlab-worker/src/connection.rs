//! One producer and consumer per SHM lane. Only publication and draining
//! hold the connection lock. Requests may complete out of submission order.
use crate::{ABORT, BEGIN, BEGIN_PM, HEARTBEAT, PRESSURE, SHUTDOWN, TIMEOUT, ring::*};
use anyhow::{Context, Result, bail, ensure};
use std::{
    collections::HashMap,
    process::Child,
    sync::{
        Mutex,
        atomic::{AtomicBool, Ordering},
        mpsc,
    },
    time::{Duration, Instant},
};

enum Wake {
    Read,
    Reply(Message),
}

#[derive(Default)]
struct Replies {
    completed: Vec<(mpsc::Sender<Wake>, Message)>,
    readers: Vec<mpsc::Sender<Wake>>,
}

impl Replies {
    fn forward(&mut self, followers: &LocalSignal) -> Result<()> {
        if self.readers.is_empty() && self.completed.is_empty() {
            return Ok(());
        }
        if !self.readers.is_empty() {
            ensure!(
                self.readers.drain(..).any(|tx| tx.send(Wake::Read).is_ok()),
                "worker reader dropped"
            );
        }
        for (tx, message) in self.completed.drain(..) {
            let _ = tx.send(Wake::Reply(message));
        }
        // Followers only try_recv, so enqueueing costs no per-thread wake.
        // Publish the entire drain (including reader handoff) in one wake.
        followers.notify_all();
        Ok(())
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Cancellation {
    Deferred,
    Sent,
    Acknowledged,
}

struct State {
    endpoint: Endpoint,
    process: Option<Child>,
    ready: bool,
    cancelled: HashMap<u64, Cancellation>,
    pending: HashMap<u64, (u64, mpsc::Sender<Wake>)>,
}
impl State {
    fn fence(&mut self, conn: &Connection) -> Option<Child> {
        self.ready = false;
        conn.ready.store(false, Ordering::SeqCst);
        conn.signal.wake_results();
        self.pending.clear();
        conn.followers.notify_all();
        self.process.take()
    }

    fn drain(&mut self, id: u64, replies: &mut Replies) -> Result<Option<Message>> {
        let mut own = None;

        while let Some(m) = self.endpoint.result()? {
            if !self.cancelled.is_empty()
                && let Some(cancel @ Cancellation::Sent) = self.cancelled.get_mut(&m.id)
            {
                // A completed draw can precede the ordered ABORT. Keep
                // its waiter registered until the acknowledgement.
                if matches!(
                    m.opcode,
                    crate::TOKEN | crate::CHAIN | crate::PIPE | crate::CREDIT
                ) {
                    continue;
                }
                if m.opcode != ABORT {
                    eprintln!(
                        "discarding opcode {} for cancelled stream {}",
                        m.opcode, m.id
                    );
                    continue;
                }
                *cancel = Cancellation::Acknowledged;
                // Another reader can drain an idle stream's ABORT before
                // the owner reaches finish.
                if !self.pending.contains_key(&m.id) {
                    continue;
                }
            }
            let (op, reply) = self.pending.remove(&m.id).context("unexpected reply ID")?;
            ensure!(
                op == m.opcode || (matches!(op, BEGIN | BEGIN_PM) && m.opcode == PRESSURE),
                "unexpected reply opcode"
            );
            if m.id == id {
                own = Some(m);
            } else {
                replies.completed.push((reply, m));
            }
        }
        if own.is_some() {
            // While pending is nonempty, new publishers cannot elect
            // themselves. Snapshot candidates here and wake after unlock.
            replies
                .readers
                .extend(self.pending.values().map(|(_, tx)| tx.clone()));
        }
        Ok(own)
    }
}

pub(crate) struct Connection {
    state: Mutex<State>,
    signal: ResultSignal,
    followers: LocalSignal,
    ready: AtomicBool,
    pid: u32,
    #[cfg(windows)]
    exit: std::os::windows::io::OwnedHandle,
    last_ok: std::sync::atomic::AtomicU64,
    timeout: Duration,
}

fn epoch_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64
}
impl Connection {
    pub fn last_ok_epoch_ms(&self) -> u64 {
        self.last_ok.load(Ordering::Relaxed)
    }
    pub fn new(endpoint: Endpoint, process: Child, timeout: Duration) -> Result<Self> {
        let signal = endpoint.signal();
        #[cfg(windows)]
        let mut process = process;
        #[cfg(windows)]
        let exit = crate::win32::child_exit(&process).inspect_err(|_| {
            crate::reap_failed(&mut process);
        })?;
        Ok(Self {
            #[cfg(windows)]
            exit,
            pid: process.id(),
            last_ok: std::sync::atomic::AtomicU64::new(epoch_ms()),
            state: Mutex::new(State {
                endpoint,
                process: Some(process),
                ready: true,
                cancelled: HashMap::new(),
                pending: HashMap::new(),
            }),
            signal,
            followers: LocalSignal::default(),
            ready: AtomicBool::new(true),
            timeout,
        })
    }

    pub fn stats(&self) -> BatchStats {
        self.signal.stats()
    }
    pub fn pid(&self) -> u32 {
        self.pid
    }
    pub fn is_live(&self) -> bool {
        self.ready.load(Ordering::SeqCst)
    }
    pub fn is_ready(&self) -> bool {
        // Non-reaping, nonblocking exit probe. Only fence owns the child.
        if self.is_live() {
            #[cfg(windows)]
            if crate::win32::exited(&self.exit) {
                self.ready.store(false, Ordering::Release);
            }
            #[cfg(unix)]
            unsafe {
                let mut info = std::mem::zeroed();
                if libc::waitid(
                    libc::P_PID,
                    self.pid,
                    &mut info,
                    libc::WEXITED | libc::WNOWAIT | libc::WNOHANG,
                ) == 0
                    && info.si_pid() != 0
                {
                    self.ready.store(false, Ordering::Release);
                }
            }
        }
        self.is_live()
    }
    pub fn fence(&self) {
        self.fence_locked(self.state.lock().unwrap());
    }
    fn fence_locked(&self, mut state: std::sync::MutexGuard<'_, State>) {
        let child = state.fence(self);
        drop(state);
        if let Some(mut child) = child {
            let _ = child.kill();
            let _ = child.wait();
        }
    }

    pub fn cancel(&self, id: u64) -> bool {
        let mut s = self.state.lock().unwrap();
        if s.cancelled.contains_key(&id) {
            return false;
        }
        // Control traffic overtakes normal commands. Use the FIFO data
        // lane so ABORT cannot run before the draw it cancels. If full,
        // finish sends ABORT after the outstanding call unwinds.
        let idle = !s.pending.contains_key(&id);
        let status = if s.ready && matches!(s.endpoint.command(id, ABORT, &[], idle), Ok(true)) {
            if let Some((op, _)) = s.pending.get_mut(&id) {
                *op = ABORT;
            }
            Cancellation::Sent
        } else {
            Cancellation::Deferred
        };
        s.cancelled.insert(id, status);
        true
    }

    /// Only the lease owner calls this, once its last draw has returned.
    /// Return whether cancellation already removed it from the active count.
    pub fn finish(&self, id: u64) -> (Result<()>, bool) {
        let result = self.call(id, ABORT, &[]);
        let cancelled = self.state.lock().unwrap().cancelled.remove(&id).is_some();
        (result.map(|_| ()), cancelled)
    }

    pub fn call(&self, id: u64, opcode: u64, data: &[u8]) -> Result<Message> {
        self.call_with(id, opcode, data, || {})
    }

    pub fn call_with(
        &self,
        id: u64,
        opcode: u64,
        data: &[u8],
        submitted: impl FnOnce(),
    ) -> Result<Message> {
        let reply = self.exchange(id, opcode, data, submitted)?;
        ensure!(reply.opcode != ABORT || opcode == ABORT, "decode cancelled");
        self.last_ok.fetch_max(epoch_ms(), Ordering::Relaxed);
        Ok(reply)
    }

    fn exchange(
        &self,
        id: u64,
        opcode: u64,
        data: &[u8],
        submitted: impl FnOnce(),
    ) -> Result<Message> {
        let send = crate::timetable::now();
        let limit = record_limit(opcode);
        ensure!(
            data.len() <= limit,
            "IPC opcode {opcode} payload {} exceeds {limit} bytes",
            data.len()
        );
        let start = Instant::now();
        let control = matches!(opcode, ABORT | HEARTBEAT | SHUTDOWN);
        let (tx, rx) = mpsc::channel();
        // A stream submits its next operation only after consuming its reply.
        // Retry a full ring without holding the lock needed to return credits.
        let reader = loop {
            let mut s = self.state.lock().unwrap();
            ensure!(
                s.ready && !s.pending.contains_key(&id),
                "invalid or busy stream"
            );
            let mut sent = false;
            if !s.cancelled.is_empty()
                && let Some(status) = s.cancelled.get(&id)
            {
                ensure!(opcode == ABORT, "decode cancelled");
                match status {
                    Cancellation::Acknowledged => {
                        return Ok(Message {
                            id,
                            opcode,
                            data: Vec::new(),
                        });
                    }
                    Cancellation::Sent => sent = true,
                    Cancellation::Deferred => {}
                }
            }
            if sent || s.endpoint.command(id, opcode, data, control)? {
                s.pending.insert(id, (opcode, tx));
                break s.pending.len() == 1;
            }
            if start.elapsed() >= self.timeout {
                self.fence_locked(s);
                bail!("worker command ring stalled");
            }
            drop(s);
            std::thread::yield_now();
        };
        if send != 0 {
            crate::timetable::record(
                "gw_ipc_send",
                send,
                crate::timetable::now(),
                0,
                id,
                1,
                crate::operation(opcode),
            );
        }
        // No connection mutex held. Never strand the elected reader if
        // application code panics during the publication callback.
        if let Err(payload) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(submitted)) {
            self.fence();
            std::panic::resume_unwind(payload);
        }
        let _wait = (send != 0).then(|| {
            crate::timetable::Span::new("gw_ipc_wait", 0, id, 1, crate::operation(opcode))
        });
        // The first publisher drains the reply ring. Before returning it
        // hands responsibility to one of the remaining pending callers.
        if !reader {
            loop {
                let remaining = self.timeout.saturating_sub(start.elapsed());
                let mut wake = Err(mpsc::TryRecvError::Empty);
                // Register before checking the mailbox to avoid losing a
                // concurrent batch wake. Other streams may finish first.
                self.followers.wait_while(remaining, || {
                    wake = rx.try_recv();
                    !matches!(wake, Err(mpsc::TryRecvError::Empty))
                        || remaining.is_zero()
                        || !self.is_live()
                });
                match wake {
                    Ok(Wake::Reply(m)) => return Ok(m),
                    Ok(Wake::Read) => break,
                    Err(mpsc::TryRecvError::Empty) if !remaining.is_zero() && self.is_live() => {
                        continue;
                    }
                    Err(_) => {
                        self.fence();
                        bail!("worker generation fenced");
                    }
                }
            }
        }
        let watchdog_interval = if self.timeout > TIMEOUT {
            Duration::from_millis(250)
        } else {
            Duration::from_millis(5)
        };
        let mut last_watchdog = Instant::now();
        let mut replies = Replies::default();
        // Allocate notification space outside the mutex, once per reader.
        replies.completed.reserve(crate::ring::CAP);
        loop {
            {
                let mut s = self.state.lock().unwrap();
                ensure!(s.ready, "worker generation fenced");
                let own = match s.drain(id, &mut replies) {
                    Ok(own) => own,
                    Err(e) => {
                        self.fence_locked(s);
                        return Err(e);
                    }
                };
                // Unlock before the batch wake so peers can immediately publish.
                if let Some(m) = own {
                    drop(s);
                    if let Err(e) = replies.forward(&self.followers) {
                        self.fence();
                        return Err(e);
                    }
                    return Ok(m);
                }
                if start.elapsed() >= self.timeout {
                    self.fence_locked(s);
                    bail!("worker watchdog");
                }
                if last_watchdog.elapsed() >= watchdog_interval {
                    last_watchdog = Instant::now();
                    if !matches!(s.process.as_mut().unwrap().try_wait(), Ok(None)) {
                        self.fence_locked(s);
                        bail!("worker watchdog");
                    }
                }
            }
            if !replies.completed.is_empty() {
                replies.forward(&self.followers)?;
                continue;
            }
            let mut ready = false;
            for _ in 0..256 {
                if self.signal.has_results() || !self.is_live() {
                    ready = true;
                    break;
                }
                std::hint::spin_loop();
            }
            if ready {
                continue;
            }
            let remaining = self.timeout.saturating_sub(start.elapsed());
            if remaining.is_zero() {
                self.fence();
                bail!("worker watchdog");
            }
            self.signal
                .wait_results(remaining.min(watchdog_interval), || self.is_live());
        }
    }
}

impl Drop for Connection {
    fn drop(&mut self) {
        if self.is_ready() && self.call(0, SHUTDOWN, &[]).is_ok() {
            let start = Instant::now();
            let s = self.state.get_mut().unwrap();
            while start.elapsed() < self.timeout {
                if matches!(s.process.as_mut().unwrap().try_wait(), Ok(Some(_))) {
                    return;
                }
                std::thread::yield_now();
            }
        }
        self.fence();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fixture_child;

    #[test]
    fn wait_results_wakes_immediately_when_dead() {
        let (ep, _file) = Endpoint::fresh(1).unwrap();
        let signal = ep.signal();
        let live = AtomicBool::new(false);
        let t0 = Instant::now();
        signal.wait_results(Duration::from_secs(2), || live.load(Ordering::SeqCst));
        assert!(t0.elapsed() < Duration::from_millis(100));
    }

    #[test]
    fn publication_hook_runs_unlocked_before_the_reply() {
        let (parent, file) = Endpoint::fresh(1).unwrap();
        let mut peer = Endpoint::attach(&file, 1).unwrap();
        let process = fixture_child(false).unwrap();
        let conn = Connection::new(parent, process, Duration::from_secs(1)).unwrap();
        for op in [crate::TOKEN, crate::CHAIN] {
            let reply = conn
                .call_with(7, op, &[1], || {
                    assert!(conn.state.try_lock().unwrap().pending.contains_key(&7));
                    let cmd = peer.receive().unwrap().unwrap();
                    assert_eq!((cmd.id, cmd.opcode), (7, op));
                    peer.respond(7, op, &[2]).unwrap();
                })
                .unwrap();
            assert_eq!(reply.data, [2]);
        }
        conn.fence();
        assert!(
            conn.call_with(7, crate::TOKEN, &[], || panic!("unpublished"))
                .is_err()
        );
    }

    #[test]
    fn cancel_orders_abort_after_draw_and_drains_only_one_ack() {
        let (parent, file) = Endpoint::fresh(1).unwrap();
        let mut peer = Endpoint::attach(&file, 1).unwrap();
        let process = fixture_child(true).unwrap();
        let conn = Connection::new(parent, process, Duration::from_secs(1)).unwrap();
        for op in [crate::TOKEN, crate::CHAIN, crate::PIPE, crate::CREDIT] {
            for completed in [false, true] {
                let reply = conn.call_with(7, op, &[], || {
                    assert!(conn.cancel(7));
                    assert!(!conn.cancel(7));
                    assert_eq!(peer.receive().unwrap().unwrap().opcode, op);
                    assert_eq!(peer.receive().unwrap().unwrap().opcode, ABORT);
                    assert!(peer.receive().unwrap().is_none());
                    if completed {
                        peer.respond(7, op, &[1]).unwrap();
                    }
                    peer.respond(7, crate::PREFILL, &[]).unwrap();
                    peer.respond(7, ABORT, &[]).unwrap();
                });
                assert!(reply.is_err());
                let (result, cancelled) = conn.finish(7);
                result.unwrap();
                assert!(cancelled);
                assert!(peer.receive().unwrap().is_none());
            }
        }
        for other_reader in [false, true] {
            assert!(conn.cancel(7));
            assert!(conn.call(7, crate::TOKEN, &[]).is_err());
            assert_eq!(peer.receive().unwrap().unwrap().opcode, ABORT);
            peer.respond(7, ABORT, &[]).unwrap();
            if other_reader {
                conn.call_with(8, crate::TOKEN, &[], || {
                    assert_eq!(peer.receive().unwrap().unwrap().id, 8);
                    peer.respond(8, crate::TOKEN, &[1]).unwrap();
                })
                .unwrap();
            }
            let (result, cancelled) = conn.finish(7);
            result.unwrap();
            assert!(cancelled);
            assert!(peer.receive().unwrap().is_none());
        }
        conn.fence();
    }

    #[test]
    fn full_lane_defers_abort_until_draw_returns() {
        let (parent, file) = Endpoint::fresh(1).unwrap();
        let mut peer = Endpoint::attach(&file, 1).unwrap();
        let process = fixture_child(true).unwrap();
        let conn = Connection::new(parent, process, Duration::from_secs(1)).unwrap();
        conn.call_with(7, crate::TOKEN, &[], || {
            let mut s = conn.state.lock().unwrap();
            for _ in 1..CAP {
                assert!(s.endpoint.command(8, crate::TOKEN, &[], false).unwrap());
            }
            drop(s);
            assert!(conn.cancel(7));
            assert_eq!(peer.receive().unwrap().unwrap().opcode, crate::TOKEN);
            peer.respond(7, crate::TOKEN, &[1]).unwrap();
        })
        .unwrap();
        std::thread::scope(|scope| {
            scope.spawn(|| {
                peer.wait_command(Duration::from_secs(1));
                loop {
                    if let Some(msg) = peer.receive().unwrap()
                        && msg.opcode == ABORT
                    {
                        peer.respond(7, ABORT, &[]).unwrap();
                        return;
                    }
                    assert!(conn.is_live());
                    std::thread::yield_now();
                }
            });
            let (result, cancelled) = conn.finish(7);
            result.unwrap();
            assert!(cancelled);
        });
        conn.fence();
    }

    #[test]
    fn full_pass_wakes_all_followers_and_reuses_stream_ids() {
        let (parent, file) = Endpoint::fresh(1).unwrap();
        let mut peer = Endpoint::attach(&file, 1).unwrap();
        let child = fixture_child(true).unwrap();
        let conn = Connection::new(parent, child, Duration::from_secs(3)).unwrap();
        std::thread::scope(|scope| {
            for id in 1..=CAP as u64 {
                let conn = &conn;
                scope.spawn(move || {
                    for pass in 0..16 {
                        let result = conn.call(id, crate::TOKEN, &[pass]).unwrap();
                        assert_eq!((result.id, result.data), (id, vec![pass]));
                    }
                });
            }
            for pass in 0..16 {
                let mut ids = Vec::with_capacity(CAP);
                let start = Instant::now();
                while ids.len() < CAP {
                    if let Some(cmd) = peer.receive().unwrap() {
                        assert_eq!(cmd.data, [pass]);
                        ids.push(cmd.id);
                    } else {
                        assert!(start.elapsed() < Duration::from_secs(3));
                        std::thread::yield_now();
                    }
                }
                let mut replies = peer.replies();
                for id in ids.into_iter().rev() {
                    replies.push(id, crate::TOKEN, &[pass]).unwrap();
                }
            }
        });
        conn.fence();
    }

    #[test]
    fn drain_skips_dropped_waiter_and_hands_off_to_live_reader() {
        let (parent, file) = Endpoint::fresh(1).unwrap();
        let mut child_ep = Endpoint::attach(&file, 1).unwrap();
        let child = fixture_child(false).unwrap();
        let mut replies = Replies::default();
        let mut state = State {
            endpoint: parent,
            process: Some(child),
            ready: true,
            cancelled: HashMap::new(),
            pending: HashMap::new(),
        };
        let (tx1, _rx1) = mpsc::channel();
        let (tx2, rx2) = mpsc::channel();
        let (tx3, rx3) = mpsc::channel();
        let (tx4, rx4) = mpsc::channel();
        drop(rx3); // Simulate a dropped waiter in pending.
        state.pending.insert(1, (crate::TOKEN, tx1));
        state.pending.insert(2, (crate::TOKEN, tx2));
        state.pending.insert(3, (crate::TOKEN, tx3));
        state.pending.insert(4, (crate::TOKEN, tx4));
        child_ep.respond(2, crate::TOKEN, &[7]).unwrap();
        child_ep.respond(1, crate::TOKEN, &[9]).unwrap();
        let own = state.drain(1, &mut replies).unwrap().unwrap();
        assert_eq!(own.data, vec![9]);
        assert!(rx4.try_recv().is_err());
        replies.forward(&LocalSignal::default()).unwrap();
        assert!(matches!(rx2.try_recv(), Ok(Wake::Reply(m)) if m.data == vec![7]));
        assert!(matches!(rx4.try_recv(), Ok(Wake::Read)));
        let _ = state.process.unwrap().wait();
    }
}
