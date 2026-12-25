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

/// Release backing pages for `[offset, offset + len)` while preserving file size.
/// Aligns strictly inward to page boundaries so adjacent live bytes are never cleared.
#[cfg(target_os = "linux")]
pub fn punch_hole(file: &File, offset: u64, len: u64) -> io::Result<()> {
    use std::os::fd::AsRawFd;
    if len == 0 {
        return Ok(());
    }
    // SAFETY: querying a POSIX system constant has no side effects.
    let raw_page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    let page = if raw_page > 0 { raw_page as u64 } else { 4096 };
    let end = offset
        .checked_add(len)
        .ok_or_else(|| io::Error::from(io::ErrorKind::InvalidInput))?;
    let start = offset.checked_next_multiple_of(page).unwrap_or(u64::MAX);
    let aligned_end = end - (end % page);
    if aligned_end <= start {
        return Ok(());
    }
    let off =
        libc::off_t::try_from(start).map_err(|_| io::Error::from(io::ErrorKind::InvalidInput))?;
    let span = libc::off_t::try_from(aligned_end - start)
        .map_err(|_| io::Error::from(io::ErrorKind::InvalidInput))?;
    // SAFETY: fd belongs to `file` and arguments are validated non-negative ranges.
    let rc = unsafe {
        libc::fallocate(
            file.as_raw_fd(),
            libc::FALLOC_FL_PUNCH_HOLE | libc::FALLOC_FL_KEEP_SIZE,
            off,
            span,
        )
    };
    if rc < 0 {
        let err = io::Error::last_os_error();
        if matches!(err.raw_os_error(), Some(libc::EOPNOTSUPP | libc::ENOSYS)) {
            return Ok(());
        }
        return Err(err);
    }
    Ok(())
}

#[cfg(all(unix, not(target_os = "linux")))]
pub fn punch_hole(_file: &File, _offset: u64, _len: u64) -> io::Result<()> {
    Ok(())
}

#[cfg(windows)]
pub use win32::{FileExt, punch_hole, temporary};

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

    pub fn punch_hole(file: &File, offset: u64, len: u64) -> io::Result<()> {
        const FSCTL_SET_ZERO_DATA: u32 = 0x0009_80c8;
        const ERROR_INVALID_FUNCTION: i32 = 1;
        const ERROR_NOT_SUPPORTED: i32 = 50;
        if len == 0 {
            return Ok(());
        }
        #[repr(C)]
        struct FileZeroDataInformation {
            file_offset: i64,
            beyond_final_zero: i64,
        }
        let end = offset
            .checked_add(len)
            .ok_or_else(|| io::Error::from(io::ErrorKind::InvalidInput))?;
        let mut info = FileZeroDataInformation {
            file_offset: i64::try_from(offset)
                .map_err(|_| io::Error::from(io::ErrorKind::InvalidInput))?,
            beyond_final_zero: i64::try_from(end)
                .map_err(|_| io::Error::from(io::ErrorKind::InvalidInput))?,
        };
        let mut returned = 0u32;
        // SAFETY: synchronous sparse file ioctl with valid input struct size.
        let ok = unsafe {
            DeviceIoControl(
                file.as_raw_handle(),
                FSCTL_SET_ZERO_DATA,
                (&mut info as *mut FileZeroDataInformation).cast(),
                std::mem::size_of::<FileZeroDataInformation>() as u32,
                null_mut(),
                0,
                &mut returned,
                null_mut(),
            )
        };
        if ok == 0 {
            let err = io::Error::last_os_error();
            if !matches!(
                err.raw_os_error(),
                Some(ERROR_INVALID_FUNCTION | ERROR_NOT_SUPPORTED)
            ) {
                return Err(err);
            }
        }
        Ok(())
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

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use super::*;
    use std::os::fd::AsRawFd;
    use std::os::unix::fs::MetadataExt;

    #[test]
    fn punch_hole_reclaims_memfd_blocks() -> io::Result<()> {
        let file = temporary(c"hdlab-punch-test")?;
        file.set_len(16 << 20)?;
        // SAFETY: sealing a freshly created memfd with shrink/grow flags.
        let rc = unsafe {
            libc::fcntl(
                file.as_raw_fd(),
                libc::F_ADD_SEALS,
                libc::F_SEAL_SHRINK | libc::F_SEAL_GROW,
            )
        };
        assert_eq!(rc, 0);
        let chunk = vec![0x55u8; 4 << 20];
        file.write_all_at(&chunk, 0)?;
        file.write_all_at(&chunk, 4 << 20)?;
        assert!(file.metadata()?.blocks() * 512 >= (8 << 20));
        // Punch half the region (4..8 MiB) -> preserves 0..4 MiB, reclaims tail.
        punch_hole(&file, 4 << 20, 4 << 20)?;
        let after_half = file.metadata()?.blocks() * 512;
        assert!(
            after_half <= (4 << 20) + (512 << 10),
            "after_half={after_half}"
        );
        assert_eq!(file.metadata()?.len(), 16 << 20);
        let mut head = [0u8; 4];
        file.read_exact_at(&mut head, 0)?;
        assert_eq!(head, [0x55; 4]);
        // Unaligned inward punch inside 0..8 KiB leaves first and last byte intact.
        punch_hole(&file, 1, 4094)?;
        file.read_exact_at(&mut head, 0)?;
        assert_eq!(head, [0x55; 4]);
        // Full reclaim frees all allocated blocks.
        punch_hole(&file, 0, 8 << 20)?;
        assert_eq!(file.metadata()?.blocks() * 512, 0);
        Ok(())
    }
}
