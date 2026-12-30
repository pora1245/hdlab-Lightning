//! Process-wide MPSC recorder. Producers reserve one cell, then publish it with
//! release ordering. Only the consumer touches files or formats numeric details.
use std::{
    borrow::Cow,
    cell::UnsafeCell,
    ffi::CStr,
    fs::{File, OpenOptions},
    io::{self, BufWriter, Write},
    mem::MaybeUninit,
    path::PathBuf,
    sync::{
        OnceLock,
        atomic::{AtomicBool, AtomicU64, Ordering::*},
    },
    thread,
    time::Duration,
};

const CAP: u64 = 262144;
const HEADER: &str = "lane\tstart_ns\tend_ns\tphase\tspan\tstep_id\treq_id\tn_rows\tdetail";
static STARTED: AtomicBool = AtomicBool::new(false);
static LOG: OnceLock<Log> = OnceLock::new();
static STOP: AtomicBool = AtomicBool::new(false);
static SIGNAL: AtomicBool = AtomicBool::new(false);
static STEP: AtomicU64 = AtomicU64::new(0);

struct Event {
    name: Cow<'static, str>,
    detail: Cow<'static, str>,
    start: u64,
    end: u64,
    step: u64,
    req: u64,
    rows: u32,
}
struct Cell {
    ready: AtomicBool,
    value: UnsafeCell<MaybeUninit<Event>>,
}
// SAFETY: tail grants exclusive write access until publication. No cell
// can be reserved again until head advances past the consumer's read.
unsafe impl Sync for Cell {}
struct Log {
    cells: Box<[Cell]>,
    head: AtomicU64,
    tail: AtomicU64,
    lost: AtomicU64,
}
impl Log {
    fn push(&self, event: Event) {
        let i = loop {
            let head = self.head.load(Acquire);
            let tail = self.tail.load(Relaxed);
            if tail - head >= CAP {
                if head != self.head.load(Acquire) {
                    continue;
                }
                self.lost.fetch_add(1, Relaxed);
                return;
            }
            if self
                .tail
                .compare_exchange_weak(tail, tail + 1, Relaxed, Relaxed)
                .is_ok()
            {
                break tail;
            }
        };
        let cell = &self.cells[(i % CAP) as usize];
        // SAFETY: this producer owns the reservation.
        unsafe { (*cell.value.get()).write(event) };
        cell.ready.store(true, Release);
    }
    fn drain(&self, files: &mut [(File, bool)]) -> io::Result<()> {
        let start = self.head.load(Relaxed);
        let mut end = start;
        while end < start + CAP && self.cells[(end % CAP) as usize].ready.load(Acquire) {
            end += 1;
        }
        for (file, driver) in files {
            file.lock()?;
            let mut out = BufWriter::new(&*file);
            if file.metadata()?.len() == 0 {
                writeln!(out, "{HEADER}")?;
            }
            for i in start..end {
                // SAFETY: published cells stay immutable until head is released.
                let e = unsafe { (*self.cells[(i % CAP) as usize].value.get()).assume_init_ref() };
                let (lane, phase) = match e.name.as_bytes() {
                    [b'g', b'w', ..] => ("GATEWAY", "req"),
                    [b'w', b'k', ..] => ("WORKER", "step"),
                    b"cb_cpu_sha256" => ("CPU_SHA", "coldboot"),
                    [b'c', b'b', ..] => ("COLDBOOT", "coldboot"),
                    [b'g', b'p', ..] => ("GPU_EVT", "step"),
                    _ => ("DRIVER", "step"),
                };
                if *driver != matches!(lane, "CPU_SHA" | "COLDBOOT" | "DRIVER" | "GPU_EVT") {
                    continue;
                }
                write!(
                    out,
                    "{lane}\t{}\t{}\t{phase}\t{}\t{}\t{}\t{}\t",
                    e.start, e.end, e.name, e.step, e.req, e.rows
                )?;
                if e.name == "wk_collect_wait" {
                    write!(out, "width={},", e.rows)?;
                }
                let detail = if e.detail.is_empty() {
                    "kind=total"
                } else {
                    e.detail.as_ref()
                };
                writeln!(out, "{detail}")?;
            }
            out.flush()?;
            file.unlock()?;
        }
        for i in start..end {
            let cell = &self.cells[(i % CAP) as usize];
            // SAFETY: all readers finished and head still excludes reuse.
            unsafe { (*cell.value.get()).assume_init_drop() };
            cell.ready.store(false, Relaxed);
        }
        self.head.store(end, Release);
        let lost = self.lost.swap(0, Relaxed);
        if lost != 0 {
            eprintln!("timetable dropped {lost} events");
        }
        Ok(())
    }
}

#[inline]
pub fn enabled() -> bool {
    LOG.get().is_some()
}
#[inline]
pub fn now() -> u64 {
    if !enabled() {
        return 0;
    }
    raw()
}
#[cfg(windows)]
use win32::raw;

#[cfg(windows)]
mod win32 {
    use super::*;
    use std::ffi::{c_char, c_void};

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn QueryPerformanceCounter(counter: *mut i64) -> i32;
        fn QueryPerformanceFrequency(frequency: *mut i64) -> i32;
        fn GetModuleHandleW(name: *const u16) -> *mut c_void;
        fn GetProcAddress(module: *mut c_void, name: *const c_char) -> *mut c_void;
        fn SetConsoleCtrlHandler(handler: Option<extern "system" fn(u32) -> i32>, add: i32) -> i32;
    }

    pub(super) fn raw() -> u64 {
        static FREQUENCY: OnceLock<i64> = OnceLock::new();
        let f = *FREQUENCY.get_or_init(|| {
            let mut frequency = 0;
            // SAFETY: the output is a writable LARGE_INTEGER.
            assert_ne!(unsafe { QueryPerformanceFrequency(&mut frequency) }, 0);
            frequency
        });
        let mut q = 0;
        // SAFETY: same clock and units as the native backend.
        assert_ne!(unsafe { QueryPerformanceCounter(&mut q) }, 0);
        ((q as u128 * 1_000_000_000) / f as u128) as u64
    }

    pub(super) fn installer() -> *mut c_void {
        let dll: Vec<_> = "hdlab_backend.dll\0".encode_utf16().collect();
        // SAFETY: both names are terminated and the linked DLL stays loaded.
        unsafe {
            let module = GetModuleHandleW(dll.as_ptr());
            if module.is_null() {
                return std::ptr::null_mut();
            }
            GetProcAddress(module, c"hdlab_timetable_install".as_ptr())
        }
    }

    extern "system" fn stop(event: u32) -> i32 {
        if matches!(event, 0 | 1 | 2 | 6) {
            SIGNAL.store(true, Relaxed);
            return 1;
        }
        0
    }

    pub(super) fn install_stop() -> io::Result<()> {
        // SAFETY: process-lifetime callback touches only the atomic stop flag.
        if unsafe { SetConsoleCtrlHandler(Some(stop), 1) } == 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(())
    }
}

#[cfg(unix)]
fn raw() -> u64 {
    let mut ts = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: ts is a writable timespec.
    unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC_RAW, &mut ts) };
    ts.tv_sec as u64 * 1_000_000_000 + ts.tv_nsec as u64
}
#[inline]
pub fn record(
    name: &'static str,
    start: u64,
    end: u64,
    step: u64,
    req: u64,
    rows: u32,
    detail: &'static str,
) {
    if start != 0
        && let Some(log) = LOG.get()
    {
        log.push(Event {
            name: name.into(),
            start,
            end,
            step,
            req,
            rows,
            detail: detail.into(),
        });
    }
}
pub struct Span(Event);
impl Span {
    #[inline]
    pub fn new(name: &'static str, step: u64, req: u64, rows: u32, detail: &'static str) -> Self {
        Self(Event {
            name: name.into(),
            start: now(),
            end: 0,
            step,
            req,
            rows,
            detail: detail.into(),
        })
    }
}
impl Drop for Span {
    #[inline]
    fn drop(&mut self) {
        if self.0.start != 0 {
            self.0.end = raw();
            if let Some(log) = LOG.get() {
                log.push(Event {
                    name: self.0.name.clone(),
                    detail: self.0.detail.clone(),
                    ..self.0
                });
            }
        }
    }
}
#[inline]
pub fn step() -> u64 {
    STEP.load(Relaxed)
}

fn native_labels(name: &CStr, detail: &CStr) -> (Cow<'static, str>, Cow<'static, str>) {
    (
        Cow::Owned(name.to_str().unwrap_or("drv_unknown").to_owned()),
        Cow::Owned(detail.to_str().unwrap_or("").to_owned()),
    )
}

#[test]
fn native_labels_survive_source_drop() {
    let (name, detail) = {
        let label = std::ffi::CString::new("gpu_한글").unwrap();
        let info = std::ffi::CString::new("rank=1").unwrap();
        native_labels(&label, &info)
    };
    assert_eq!(name, "gpu_한글");
    assert_eq!(detail, "rank=1");
    assert_eq!(
        native_labels(c"\xff", c"\xff"),
        ("drv_unknown".into(), "".into())
    );
}

// Native spans and dynamic GPU labels are borrowed only for this call.
unsafe extern "C" fn native(
    name: *const std::ffi::c_char,
    start: u64,
    end: u64,
    step: u64,
    rows: u32,
    detail: *const std::ffi::c_char,
) {
    if start != 0
        && let Some(log) = LOG.get()
    {
        // SAFETY: both NUL-terminated strings live through this callback.
        let (name, detail) = unsafe { native_labels(CStr::from_ptr(name), CStr::from_ptr(detail)) };
        log.push(Event {
            name,
            detail,
            start,
            end,
            step,
            req: 0,
            rows,
        });
    }
}
#[cfg(unix)]
extern "C" fn stop(_: libc::c_int) {
    SIGNAL.store(true, Relaxed);
}
pub fn stopping() -> bool {
    SIGNAL.load(Relaxed)
}
pub struct Session {
    pub start: u64,
    writer: Option<thread::JoinHandle<io::Result<()>>>,
}
impl Drop for Session {
    fn drop(&mut self) {
        if let Some(writer) = self.writer.take() {
            STOP.store(true, Release);
            writer.thread().unpark();
            if !matches!(writer.join(), Ok(Ok(()))) {
                eprintln!("timetable flush failed");
            }
        }
    }
}
pub fn init(worker: bool) -> io::Result<Session> {
    // SAFETY: called during startup, after setting the worker environment.
    #[cfg(unix)]
    let env = unsafe { libc::getenv(c"HDLAB_TIMETABLE".as_ptr()) };
    #[cfg(unix)]
    let disabled = env.is_null() || unsafe { CStr::from_ptr(env) } != c"1";
    #[cfg(windows)]
    let disabled =
        std::env::var_os("HDLAB_TIMETABLE").as_deref() != Some(std::ffi::OsStr::new("1"));
    if disabled {
        return Ok(Session {
            start: 0,
            writer: None,
        });
    }
    // A single consumer owns head. Never start a second one, even if a
    // caller tries to initialize the session again during teardown.
    if STARTED.swap(true, AcqRel) {
        return Err(io::Error::other("timetable already initialized"));
    }
    let start = raw();
    #[cfg(unix)]
    let temp = PathBuf::from("/ram/tmp");
    #[cfg(windows)]
    let temp = std::env::temp_dir();
    let dump = temp.join("timetable_dump_now");
    let dir = std::env::var_os("HDLAB_TIMETABLE_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| temp.join("tt_run"));
    std::fs::create_dir_all(&dir)?;
    let open = |name| {
        let mut options = OpenOptions::new();
        // LockFileEx needs read or write access in addition to append.
        #[cfg(windows)]
        options.read(true);
        options.create(true).append(true).open(dir.join(name))
    };
    let mut files = if worker {
        vec![(open("worker.tsv")?, false), (open("driver.tsv")?, true)]
    } else {
        vec![(open("serve.tsv")?, false)]
    };
    let log = LOG.get_or_init(|| Log {
        cells: (0..CAP)
            .map(|_| Cell {
                ready: AtomicBool::new(false),
                value: UnsafeCell::new(MaybeUninit::uninit()),
            })
            .collect(),
        head: 0.into(),
        tail: 0.into(),
        lost: 0.into(),
    });
    if worker {
        // SAFETY: only the native backend exports this optional sink installer.
        unsafe {
            #[cfg(windows)]
            let ptr = win32::installer();
            #[cfg(unix)]
            let ptr = libc::dlsym(libc::RTLD_DEFAULT, c"hdlab_timetable_install".as_ptr());
            if ptr.is_null() && crate::NATIVE_BACKEND {
                return Err(io::Error::other("backend missing timetable installer"));
            }
            if !ptr.is_null() {
                type Sink = unsafe extern "C" fn(
                    *const std::ffi::c_char,
                    u64,
                    u64,
                    u64,
                    u32,
                    *const std::ffi::c_char,
                );
                std::mem::transmute::<*mut std::ffi::c_void, unsafe extern "C" fn(Sink)>(ptr)(
                    native,
                );
            }
        }
    }
    // Workers must retain SIG_IGN during a process-group drain.
    if !worker {
        #[cfg(windows)]
        win32::install_stop()?;
        #[cfg(unix)]
        // SAFETY: the gateway installs an atomic-only handler before serving.
        unsafe {
            for sig in [libc::SIGTERM, libc::SIGINT] {
                libc::signal(sig, stop as *const () as libc::sighandler_t);
            }
        }
    }
    log.drain(&mut files)?;
    let writer = thread::Builder::new()
        .name("timetable".into())
        .spawn(move || {
            loop {
                thread::park_timeout(Duration::from_millis(50));
                let done = STOP.load(Acquire);
                if done
                    || stopping()
                    || log.tail.load(Relaxed) - log.head.load(Relaxed) >= CAP / 4
                    || dump.exists()
                {
                    log.drain(&mut files)?;
                }
                if done {
                    return Ok(());
                }
            }
        })?;
    Ok(Session {
        start,
        writer: Some(writer),
    })
}

// One coordinator owns the group, including proposal and verification passes.
static PLAN: AtomicU64 = AtomicU64::new(0);
#[inline]
pub fn plan() {
    if enabled() {
        PLAN.store(raw(), Relaxed);
    }
}
pub(crate) fn planned(epoch: u64, rows: u32, kind: u32) {
    STEP.store(epoch, Relaxed);
    let detail = match kind {
        1 => "op=PREFILL",
        2 => "op=TOKEN",
        3 => "op=PROPOSE",
        4 => "op=VERIFY",
        _ => "op=CONTROL",
    };
    record(
        "wk_plan_build",
        PLAN.swap(0, Relaxed),
        raw(),
        epoch,
        0,
        rows,
        detail,
    );
}
