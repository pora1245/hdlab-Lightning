//! File-backed ABI inputs. Only the creating worker writes the manifest.
//! Windows has no memfd seals, so immutability there relies on that ownership.
use crate::BorrowedOsHandle;
use std::{ffi::CStr, fs::File, io};

#[cfg(unix)]
pub use std::os::unix::fs::FileExt;

pub fn borrow(file: &File) -> BorrowedOsHandle<'_> {
    #[cfg(unix)]
    {
        std::os::fd::AsFd::as_fd(file)
    }
    #[cfg(windows)]
    {
        std::os::windows::io::AsHandle::as_handle(file)
    }
}

#[cfg(unix)]
pub fn temporary(name: &CStr) -> io::Result<File> {
    use std::os::fd::FromRawFd;
    // SAFETY: name is terminated and success transfers ownership of a fresh fd.
    let fd =
        unsafe { libc::memfd_create(name.as_ptr(), libc::MFD_CLOEXEC | libc::MFD_ALLOW_SEALING) };
    if fd < 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(unsafe { File::from_raw_fd(fd) })
}

#[cfg(windows)]
pub use win32::{FileExt, temporary};

#[cfg(windows)]
mod win32 {
    use super::*;
    use std::{
        ffi::c_void,
        fs::OpenOptions,
        io::ErrorKind,
        os::windows::{
            fs::{FileExt as WindowsFileExt, OpenOptionsExt},
            io::{AsRawHandle, RawHandle},
        },
        ptr::null_mut,
        sync::atomic::{AtomicU64, Ordering},
    };

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn DeviceIoControl(
            file: RawHandle,
            code: u32,
            input: *mut c_void,
            input_len: u32,
            output: *mut c_void,
            output_len: u32,
            returned: *mut u32,
            overlapped: *mut c_void,
        ) -> i32;
    }

    pub fn temporary(name: &CStr) -> io::Result<File> {
        const FILE_ATTRIBUTE_TEMPORARY: u32 = 0x100;
        const FILE_FLAG_DELETE_ON_CLOSE: u32 = 0x0400_0000;
        const FSCTL_SET_SPARSE: u32 = 0x0009_00c4;
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let dir = std::env::temp_dir();
        let label = name.to_str().map_err(io::Error::other)?;
        if !label
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-')
        {
            return Err(ErrorKind::InvalidInput.into());
        }
        let file = loop {
            let id = NEXT.fetch_add(1, Ordering::Relaxed);
            let path = dir.join(format!("{label}-{}-{id}.tmp", std::process::id()));
            match OpenOptions::new()
                .read(true)
                .write(true)
                .create_new(true)
                .share_mode(1 | 2 | 4) // FILE_SHARE_READ | WRITE | DELETE
                .attributes(FILE_ATTRIBUTE_TEMPORARY)
                .custom_flags(FILE_FLAG_DELETE_ON_CLOSE)
                .open(path)
            {
                Err(e) if e.kind() == ErrorKind::AlreadyExists => continue,
                result => break result?,
            }
        };
        // SAFETY: synchronous file, no input means mark sparse, no output buffer.
        let mut returned = 0;
        if unsafe {
            DeviceIoControl(
                file.as_raw_handle(),
                FSCTL_SET_SPARSE,
                null_mut(),
                0,
                null_mut(),
                0,
                &mut returned,
                null_mut(),
            )
        } == 0
        {
            let error = io::Error::last_os_error();
            // FAT and exFAT may reject sparse files. Keep the ordinary file.
            const ERROR_INVALID_FUNCTION: i32 = 1;
            const ERROR_NOT_SUPPORTED: i32 = 50;
            if !matches!(
                error.raw_os_error(),
                Some(ERROR_INVALID_FUNCTION | ERROR_NOT_SUPPORTED)
            ) {
                return Err(error);
            }
        }
        Ok(file)
    }

    pub trait FileExt {
        fn read_exact_at(&self, buf: &mut [u8], offset: u64) -> io::Result<()>;
        fn write_all_at(&self, buf: &[u8], offset: u64) -> io::Result<()>;
    }

    impl FileExt for File {
        fn read_exact_at(&self, mut buf: &mut [u8], mut offset: u64) -> io::Result<()> {
            while !buf.is_empty() {
                let n = match self.seek_read(buf, offset) {
                    Err(e) if e.kind() == ErrorKind::Interrupted => continue,
                    Ok(0) => return Err(ErrorKind::UnexpectedEof.into()),
                    n => n?,
                };
                buf = &mut buf[n..];
                offset = offset
                    .checked_add(n as u64)
                    .ok_or(ErrorKind::InvalidInput)?;
            }
            Ok(())
        }
        fn write_all_at(&self, mut buf: &[u8], mut offset: u64) -> io::Result<()> {
            while !buf.is_empty() {
                let n = match self.seek_write(buf, offset) {
                    Err(e) if e.kind() == ErrorKind::Interrupted => continue,
                    Ok(0) => return Err(ErrorKind::WriteZero.into()),
                    n => n?,
                };
                buf = &buf[n..];
                offset = offset
                    .checked_add(n as u64)
                    .ok_or(ErrorKind::InvalidInput)?;
            }
            Ok(())
        }
    }
}
