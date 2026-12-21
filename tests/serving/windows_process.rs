//! Hold a specific process across parent death or worker shutdown so PID
//! reuse cannot make the lifetime assertions pass.
use std::os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle, RawHandle};

#[link(name = "kernel32")]
unsafe extern "system" {
    fn OpenProcess(access: u32, inherit: i32, pid: u32) -> RawHandle;
    fn WaitForSingleObject(handle: RawHandle, ms: u32) -> u32;
}

pub fn observe(pid: u32) -> OwnedHandle {
    const SYNCHRONIZE: u32 = 0x0010_0000;
    // SAFETY: the test owns the live worker and takes ownership of this new handle.
    let handle = unsafe { OpenProcess(SYNCHRONIZE, 0, pid) };
    assert!(!handle.is_null(), "{}", std::io::Error::last_os_error());
    unsafe { OwnedHandle::from_raw_handle(handle) }
}

pub fn assert_exited(process: &OwnedHandle, timeout_ms: u32) {
    assert_eq!(
        unsafe { WaitForSingleObject(process.as_raw_handle(), timeout_ms) },
        0
    );
}
