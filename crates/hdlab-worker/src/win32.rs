//! Win64 process supervision and pagefile-backed IPC. Kernel handles are
//! process-local. Only DuplicateHandle's target values cross the pipe.
use anyhow::{Context, Result, ensure};
use std::{
    ffi::c_void,
    io::{self, Read, Write},
    os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle, RawHandle},
    process::Child,
    ptr::{null, null_mut},
    sync::{Arc, OnceLock},
    time::Duration,
};

pub const CREATE_NEW_PROCESS_GROUP: u32 = 0x200;
const JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE: u32 = 0x2000;
const JOB_OBJECT_EXTENDED_LIMIT_INFORMATION: i32 = 9;
const INVALID_HANDLE_VALUE: RawHandle = -1isize as RawHandle;
const PAGE_READWRITE: u32 = 4;
const FILE_MAP_WRITE: u32 = 2;
// @card capability_vision
const FILE_MAP_READ: u32 = 4;
// @end
const ERROR_ALREADY_EXISTS: i32 = 183;
const FILE_MAP_ALL_ACCESS: u32 = 0x000f_001f;
const DUPLICATE_SAME_ACCESS: u32 = 2;
const SYNCHRONIZE: u32 = 0x0010_0000;
const WAIT_OBJECT_0: u32 = 0;
const WAIT_TIMEOUT: u32 = 258;
const INFINITE: u32 = u32::MAX;

#[repr(C)]
struct SecurityAttributes {
    length: u32,
    descriptor: *mut c_void,
    inherit: i32,
}

#[repr(C)]
#[derive(Default)]
struct BasicLimits {
    process_time: i64,
    job_time: i64,
    flags: u32,
    min_working_set: usize,
    max_working_set: usize,
    active_processes: u32,
    affinity: usize,
    priority: u32,
    scheduling: u32,
}

#[repr(C)]
#[derive(Default)]
struct IoCounters {
    read_ops: u64,
    write_ops: u64,
    other_ops: u64,
    read_bytes: u64,
    write_bytes: u64,
    other_bytes: u64,
}

#[repr(C)]
#[derive(Default)]
struct ExtendedLimits {
    basic: BasicLimits,
    io: IoCounters,
    process_memory: usize,
    job_memory: usize,
    peak_process: usize,
    peak_job: usize,
}

#[repr(C)]
#[derive(Default)]
struct MemoryBasicInformation {
    base: *mut c_void,
    allocation_base: *mut c_void,
    allocation_protect: u32,
    partition_id: u16,
    region_size: usize,
    state: u32,
    protect: u32,
    kind: u32,
}

const _: () = {
    assert!(size_of::<SecurityAttributes>() == 24);
    assert!(size_of::<BasicLimits>() == 64);
    assert!(std::mem::offset_of!(BasicLimits, flags) == 16);
    assert!(size_of::<IoCounters>() == 48);
    assert!(size_of::<ExtendedLimits>() == 144);
    assert!(size_of::<MemoryBasicInformation>() == 48);
    assert!(std::mem::offset_of!(MemoryBasicInformation, region_size) == 24);
};

#[link(name = "kernel32")]
unsafe extern "system" {
    fn CreateJobObjectW(attrs: *mut SecurityAttributes, name: *const u16) -> RawHandle;
    fn SetInformationJobObject(job: RawHandle, class: i32, info: *mut c_void, len: u32) -> i32;
    fn AssignProcessToJobObject(job: RawHandle, process: RawHandle) -> i32;
    fn IsProcessInJob(process: RawHandle, job: RawHandle, in_job: *mut i32) -> i32;
    fn GetCurrentProcess() -> RawHandle;
    fn TerminateProcess(process: RawHandle, code: u32) -> i32;
    fn SetConsoleCtrlHandler(handler: Option<extern "system" fn(u32) -> i32>, add: i32) -> i32;
    fn DuplicateHandle(
        source_process: RawHandle,
        source: RawHandle,
        target_process: RawHandle,
        target: *mut RawHandle,
        access: u32,
        inherit: i32,
        options: u32,
    ) -> i32;
    fn GetHandleInformation(handle: RawHandle, flags: *mut u32) -> i32;
    fn WaitForSingleObject(handle: RawHandle, ms: u32) -> u32;
    fn CreateEventW(
        attrs: *mut SecurityAttributes,
        manual: i32,
        initial: i32,
        name: *const u16,
    ) -> RawHandle;
    fn SetEvent(event: RawHandle) -> i32;
    fn CreateFileMappingW(
        file: RawHandle,
        attrs: *mut SecurityAttributes,
        protect: u32,
        high: u32,
        low: u32,
        name: *const u16,
    ) -> RawHandle;
    // @card capability_vision
    fn OpenFileMappingW(access: u32, inherit: i32, name: *const u16) -> RawHandle;
    // @end
    fn MapViewOfFile(
        section: RawHandle,
        access: u32,
        high: u32,
        low: u32,
        bytes: usize,
    ) -> *mut c_void;
    fn VirtualQuery(address: *const c_void, info: *mut MemoryBasicInformation, len: usize)
    -> usize;
    fn UnmapViewOfFile(address: *const c_void) -> i32;
}

fn check(success: i32) -> io::Result<()> {
    if success == 0 {
        Err(io::Error::last_os_error())
    } else {
        Ok(())
    }
}

// SAFETY: caller passes the result of a kernel object constructor returning NULL on failure.
unsafe fn owned(raw: RawHandle) -> io::Result<OwnedHandle> {
    if raw.is_null() {
        return Err(io::Error::last_os_error());
    }
    Ok(unsafe { OwnedHandle::from_raw_handle(raw) })
}

fn create_job() -> io::Result<OwnedHandle> {
    let mut limits = ExtendedLimits::default();
    limits.basic.flags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
    // SAFETY: null security attributes create a non-inheritable handle. The
    // kernel copies the complete limit record before returning.
    unsafe {
        let job = owned(CreateJobObjectW(null_mut(), null()))?;
        check(SetInformationJobObject(
            job.as_raw_handle(),
            JOB_OBJECT_EXTENDED_LIMIT_INFORMATION,
            (&raw mut limits).cast(),
            size_of::<ExtendedLimits>() as u32,
        ))?;
        check(AssignProcessToJobObject(
            job.as_raw_handle(),
            GetCurrentProcess(),
        ))?;
        Ok(job)
    }
}

pub fn join_job() -> Result<&'static OwnedHandle> {
    // Assignment precedes every spawn. The last job handle closes at parent exit.
    static JOB: OnceLock<io::Result<OwnedHandle>> = OnceLock::new();
    JOB.get_or_init(create_job)
        .as_ref()
        .map_err(|e| anyhow::anyhow!("worker job setup failed: {e}"))
}

pub fn verify_in_job(process: &Child) -> Result<()> {
    let job = join_job()?;
    let mut in_job = 0;
    // SAFETY: both handles remain open and in_job is writable for the call.
    check(unsafe { IsProcessInJob(process.as_raw_handle(), job.as_raw_handle(), &mut in_job) })
        .context("checking worker job membership")?;
    ensure!(in_job != 0, "worker escaped the gateway job");
    Ok(())
}

#[derive(Clone)]
pub struct Event(Arc<OwnedHandle>);

fn wait_ms(timeout: Duration) -> u32 {
    timeout
        .as_nanos()
        .div_ceil(1_000_000)
        .min(u128::from(INFINITE - 1)) as u32
}

impl Event {
    fn new() -> io::Result<Self> {
        // SAFETY: unnamed, non-inheritable, auto-reset and initially unsignaled.
        Ok(Self(Arc::new(unsafe {
            owned(CreateEventW(null_mut(), 0, 0, null()))?
        })))
    }

    pub fn set(&self) {
        // SAFETY: the Arc keeps the event open through SetEvent.
        assert_ne!(
            unsafe { SetEvent(self.0.as_raw_handle()) },
            0,
            "SetEvent failed"
        );
    }

    pub fn wait(&self, timeout: Duration) {
        // SAFETY: the Arc keeps the event open throughout this finite wait.
        let status = unsafe { WaitForSingleObject(self.0.as_raw_handle(), wait_ms(timeout)) };
        assert!(
            matches!(status, WAIT_OBJECT_0 | WAIT_TIMEOUT),
            "event wait failed"
        );
    }
}

pub struct Resources {
    section: OwnedHandle,
    pub cmd_event: Event,
    pub result_event: Event,
}

impl Resources {
    pub fn new(len: usize) -> Result<Self> {
        // SAFETY: INVALID_HANDLE_VALUE selects the paging file. Null security
        // attributes disable inheritance, including during concurrent spawns.
        let section = unsafe {
            owned(CreateFileMappingW(
                INVALID_HANDLE_VALUE,
                null_mut(),
                PAGE_READWRITE,
                0,
                len.try_into()?,
                null(),
            ))?
        };
        Ok(Self {
            section,
            cmd_event: Event::new()?,
            result_event: Event::new()?,
        })
    }
}

pub struct View(*mut c_void);
// SAFETY: the mapping is process-wide. Shared ring access uses atomics.
// Image writes finish before publication and worker views are read-only.
// Arc<View> keeps the mapping alive across all endpoint and signal users.
unsafe impl Send for View {}
unsafe impl Sync for View {}

impl View {
    pub fn map(resources: &Resources, len: usize) -> Result<Self> {
        // SAFETY: map the entire section at offset zero. Check its actual
        // extent before allowing any dereference, even in the child.
        let ptr = unsafe {
            MapViewOfFile(
                resources.section.as_raw_handle(),
                FILE_MAP_ALL_ACCESS,
                0,
                0,
                0,
            )
        };
        if ptr.is_null() {
            return Err(io::Error::last_os_error().into());
        }
        let view = Self(ptr);
        let mut info = MemoryBasicInformation::default();
        let size = size_of::<MemoryBasicInformation>();
        ensure!(
            unsafe { VirtualQuery(ptr, &mut info, size) } == size
                && info.base == ptr
                && info.region_size >= len
                && info.protect == PAGE_READWRITE,
            "invalid shared ring mapping"
        );
        Ok(view)
    }

    pub fn as_ptr(&self) -> *const u8 {
        self.0.cast()
    }
}

impl Drop for View {
    fn drop(&mut self) {
        // SAFETY: unique owner of a successful MapViewOfFile result.
        unsafe { UnmapViewOfFile(self.0) };
    }
}

fn image_name(pid: u32, id: u32) -> Vec<u16> {
    format!("Local\\hdlab-img-{pid}-{id}\0")
        .encode_utf16()
        .collect()
}

fn image_view(section: &OwnedHandle, access: u32, len: usize) -> io::Result<View> {
    // SAFETY: the OS checks that the requested extent fits the section.
    let ptr = unsafe { MapViewOfFile(section.as_raw_handle(), access, 0, 0, len) };
    if ptr.is_null() {
        return Err(io::Error::last_os_error());
    }
    Ok(View(ptr))
}

pub(crate) fn stage_images(
    images: &[crate::wire::ImageSpan],
    len: u32,
) -> Result<(OwnedHandle, u32)> {
    use std::sync::atomic::{AtomicU32, Ordering};
    static NEXT: AtomicU32 = AtomicU32::new(1);
    let id = NEXT.fetch_add(1, Ordering::Relaxed);
    let name = image_name(std::process::id(), id);
    // SAFETY: non-inheritable pagefile section, with a NUL-terminated name.
    let section = unsafe {
        owned(CreateFileMappingW(
            INVALID_HANDLE_VALUE,
            null_mut(),
            PAGE_READWRITE,
            0,
            len,
            name.as_ptr(),
        ))?
    };
    ensure!(
        io::Error::last_os_error().raw_os_error() != Some(ERROR_ALREADY_EXISTS),
        "image section already exists"
    );
    let view = image_view(&section, FILE_MAP_WRITE, len as usize)?;
    // SAFETY: this new view is exclusively writable until it is unmapped.
    let mut dst = unsafe { std::slice::from_raw_parts_mut(view.0.cast::<u16>(), len as usize / 2) };
    for image in images {
        let (words, rest) = dst.split_at_mut(image.patches.len());
        words.copy_from_slice(&image.patches);
        dst = rest;
    }
    drop(view);
    Ok((section, id))
}

// @card capability_vision
pub(crate) struct MappedRegion {
    view: View,
    len: usize,
    _section: OwnedHandle,
}
impl MappedRegion {
    pub(crate) fn open(pid: u32, id: u32, len: usize) -> Result<Self> {
        let name = image_name(pid, id);
        // SAFETY: valid NUL-terminated name, read-only non-inheritable handle.
        let section = unsafe { owned(OpenFileMappingW(FILE_MAP_READ, 0, name.as_ptr()))? };
        let view = image_view(&section, FILE_MAP_READ, len)?;
        Ok(Self {
            view,
            len,
            _section: section,
        })
    }
    pub(crate) fn as_ptr(&self) -> *const u8 {
        self.view.as_ptr()
    }
    pub(crate) fn len(&self) -> usize {
        self.len
    }
}
// @end

fn duplicate(source: RawHandle, target: RawHandle, access: u32) -> io::Result<RawHandle> {
    let mut copy = null_mut();
    let options = if access == 0 {
        DUPLICATE_SAME_ACCESS
    } else {
        0
    };
    // SAFETY: source belongs to this process, target is a live process
    // handle and copy receives a handle valid only in that target.
    check(unsafe {
        DuplicateHandle(
            GetCurrentProcess(),
            source,
            target,
            &mut copy,
            access,
            0,
            options,
        )
    })?;
    Ok(copy)
}

pub fn child_exit(child: &Child) -> io::Result<OwnedHandle> {
    // SAFETY: the duplicate is owned by this process.
    unsafe {
        owned(duplicate(
            child.as_raw_handle(),
            GetCurrentProcess(),
            SYNCHRONIZE,
        )?)
    }
}

pub fn exited(child: &OwnedHandle) -> bool {
    // SAFETY: child is a live SYNCHRONIZE handle, even after reaping.
    unsafe { WaitForSingleObject(child.as_raw_handle(), 0) == WAIT_OBJECT_0 }
}

const MAGIC: &[u8; 8] = b"HDLABW01";

pub fn bootstrap(child: &mut Child, resources: &Resources) -> Result<()> {
    let mut payload = [0u8; 40];
    payload[..8].copy_from_slice(MAGIC);
    let handles = [
        (resources.section.as_raw_handle(), 0),
        (resources.cmd_event.0.as_raw_handle(), 0),
        (resources.result_event.0.as_raw_handle(), 0),
        (unsafe { GetCurrentProcess() }, SYNCHRONIZE),
    ];
    for (chunk, (source, access)) in payload[8..].chunks_exact_mut(8).zip(handles) {
        let remote = duplicate(source, child.as_raw_handle(), access)?;
        chunk.copy_from_slice(&(remote as u64).to_le_bytes());
    }
    let mut pipe = child
        .stdin
        .take()
        .context("worker bootstrap pipe missing")?;
    pipe.write_all(&payload)?;
    pipe.flush()?;
    Ok(())
}

extern "system" fn console_ctrl_handler(ctrl: u32) -> i32 {
    // The gateway drains workers via SHUTDOWN on Ctrl+C or Ctrl+Break.
    const CTRL_C_EVENT: u32 = 0;
    const CTRL_BREAK_EVENT: u32 = 1;
    i32::from(matches!(ctrl, CTRL_C_EVENT | CTRL_BREAK_EVENT))
}

pub fn receive() -> Result<Resources> {
    // SAFETY: the callback has the system ABI and lives for the entire process.
    check(unsafe { SetConsoleCtrlHandler(Some(console_ctrl_handler), 1) })?;
    let mut payload = [0u8; 40];
    io::stdin().read_exact(&mut payload)?;
    ensure!(&payload[..8] == MAGIC, "invalid worker bootstrap");
    let mut handles = [null_mut(); 4];
    for (i, chunk) in payload[8..].chunks_exact(8).enumerate() {
        let h = u64::from_le_bytes(chunk.try_into()?) as RawHandle;
        ensure!(
            !h.is_null() && h != INVALID_HANDLE_VALUE && !handles[..i].contains(&h),
            "invalid bootstrap handle"
        );
        let mut flags = 0;
        // SAFETY: kernel validates the handle and writes to our local DWORD.
        check(unsafe { GetHandleInformation(h, &mut flags) })?;
        ensure!(flags & 1 == 0, "inheritable bootstrap handle");
        handles[i] = h;
    }
    // SAFETY: the parent transfers four distinct, freshly duplicated handles
    // to this private startup path. Each is adopted once.
    let [section, cmd, result, parent] =
        handles.map(|h| unsafe { OwnedHandle::from_raw_handle(h) });
    std::thread::Builder::new()
        .name("parent-watchdog".into())
        .spawn(move || {
            // SAFETY: the thread owns the parent handle. Fail closed on a wait error.
            unsafe {
                WaitForSingleObject(parent.as_raw_handle(), INFINITE);
                TerminateProcess(GetCurrentProcess(), 1);
            }
        })?;
    Ok(Resources {
        section,
        cmd_event: Event(Arc::new(cmd)),
        result_event: Event(Arc::new(result)),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finite_timeouts_round_up() {
        assert_eq!(wait_ms(Duration::ZERO), 0);
        assert_eq!(wait_ms(Duration::from_micros(200)), 1);
        assert_eq!(wait_ms(Duration::from_micros(1001)), 2);
        assert_eq!(wait_ms(Duration::MAX), INFINITE - 1);
    }

    #[test]
    fn rejects_short_section() {
        let resources = Resources::new(4096).unwrap();
        assert!(View::map(&resources, 1 << 20).is_err());
    }
}
