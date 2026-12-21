//! The preload library is optional.
use std::ffi::CStr;

type CallsFn = unsafe extern "C" fn() -> u64;
type Hook = unsafe extern "C" fn();

#[cfg(windows)]
fn hook(_: &CStr) -> Option<Hook> {
    None
}

#[cfg(windows)]
fn counter() -> Option<CallsFn> {
    None
}

#[cfg(unix)]
fn hook(name: &CStr) -> Option<Hook> {
    // SAFETY: the name is NUL terminated. A preloaded hook remains loaded
    // for the lifetime of the worker and implements the guard's C interface.
    let addr = unsafe { libc::dlsym(libc::RTLD_DEFAULT, name.as_ptr()) };
    (!addr.is_null()).then(|| unsafe { std::mem::transmute::<*mut libc::c_void, Hook>(addr) })
}

#[cfg(unix)]
fn counter() -> Option<CallsFn> {
    // SAFETY: the optional preload exports this counter for the process lifetime.
    let addr = unsafe { libc::dlsym(libc::RTLD_DEFAULT, c"hdlab_alloc_guard_calls".as_ptr()) };
    (!addr.is_null()).then(|| unsafe { std::mem::transmute::<*mut libc::c_void, CallsFn>(addr) })
}

pub(crate) struct AllocGuard(Option<Hook>, Option<CallsFn>, u64);

impl AllocGuard {
    pub fn arm() -> Self {
        let arm = hook(c"hdlab_alloc_guard_arm");
        let disarm = hook(c"hdlab_alloc_guard_disarm");
        let calls = counter();
        let mut pre = 0;
        if let Some(arm) = arm {
            // SAFETY: called on the coordinator thread immediately after sealing.
            unsafe { arm() };
            if let Some(calls) = calls {
                pre = unsafe { calls() };
                eprintln!("hdlab-worker: preload_alloc_guard ARMED (pre_seal_calls={pre})");
            }
        }
        Self(disarm, calls, pre)
    }
}

impl Drop for AllocGuard {
    fn drop(&mut self) {
        if let Some(disarm) = self.0 {
            // SAFETY: synchronous execution has stopped, the group is still alive.
            unsafe { disarm() };
            if let Some(calls) = self.1 {
                let post = unsafe { calls() };
                eprintln!(
                    "hdlab-worker: preload_alloc_guard DISARMED (total_calls={post}, post_seal_calls={})",
                    post.saturating_sub(self.2)
                );
            }
        }
    }
}
