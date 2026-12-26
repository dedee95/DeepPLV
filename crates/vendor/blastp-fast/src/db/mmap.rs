//! Read-only memory mapping of database files (libc `mmap`, no crates).

use std::fs::File;
use std::os::raw::{c_int, c_long, c_void};
use std::os::unix::io::AsRawFd;
use std::path::Path;

extern "C" {
    fn mmap(addr: *mut c_void, len: usize, prot: c_int, flags: c_int, fd: c_int, off: c_long) -> *mut c_void;
    fn munmap(addr: *mut c_void, len: usize) -> c_int;
}

const PROT_READ: c_int = 1;
const MAP_PRIVATE: c_int = 2;

/// A read-only private mapping of a whole file. Empty files map to an empty slice.
pub struct Mmap {
    ptr: *const u8,
    len: usize,
}

// SAFETY: the mapping is read-only and never mutated after creation.
unsafe impl Send for Mmap {}
unsafe impl Sync for Mmap {}

impl Mmap {
    pub fn open(path: &Path) -> Result<Mmap, String> {
        let file = File::open(path).map_err(|e| format!("cannot open {}: {}", path.display(), e))?;
        let len = file
            .metadata()
            .map_err(|e| format!("cannot stat {}: {}", path.display(), e))?
            .len() as usize;
        if len == 0 {
            return Ok(Mmap { ptr: std::ptr::null(), len: 0 });
        }
        // SAFETY: fd is valid for the duration of the call; the mapping outlives the fd by POSIX rules.
        let p = unsafe { mmap(std::ptr::null_mut(), len, PROT_READ, MAP_PRIVATE, file.as_raw_fd(), 0) };
        if p as isize == -1 {
            return Err(format!("mmap failed for {}: {}", path.display(), std::io::Error::last_os_error()));
        }
        Ok(Mmap { ptr: p as *const u8, len })
    }

    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        if self.len == 0 {
            return &[];
        }
        // SAFETY: ptr/len describe a live read-only mapping owned by self.
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
}

impl Drop for Mmap {
    fn drop(&mut self) {
        if self.len != 0 {
            // SAFETY: unmapping exactly the region returned by mmap.
            unsafe {
                munmap(self.ptr as *mut c_void, self.len);
            }
        }
    }
}
