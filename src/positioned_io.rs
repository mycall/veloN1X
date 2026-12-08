//! Positioned tensor reads. Offsets in safetensors packs are 64-bit on both host ABIs.

#[cfg(unix)]
pub use std::os::unix::fs::{FileExt, symlink as symlink_file};
#[cfg(windows)]
pub use std::os::windows::fs::symlink_file;

pub(crate) unsafe fn cuda_symbol(name: *const std::ffi::c_char) -> *mut std::ffi::c_void {
    #[cfg(unix)]
    { libc::dlsym(libc::RTLD_DEFAULT, name) }
    #[cfg(windows)]
    {
        extern "system" {
            fn GetModuleHandleA(name: *const std::ffi::c_char) -> *mut std::ffi::c_void;
            fn GetProcAddress(module: *mut std::ffi::c_void, name: *const std::ffi::c_char) -> *mut std::ffi::c_void;
        }
        GetProcAddress(GetModuleHandleA(c"nvcuda.dll".as_ptr()), name)
    }
}

#[cfg(windows)]
pub trait FileExt {
    fn read_at(&self, dst: &mut [u8], offset: u64) -> std::io::Result<usize>;

    fn read_exact_at(&self, mut dst: &mut [u8], mut offset: u64) -> std::io::Result<()> {
        use std::io::{Error, ErrorKind};
        while !dst.is_empty() {
            match self.read_at(dst, offset) {
                Ok(0) => return Err(ErrorKind::UnexpectedEof.into()),
                Ok(n) => {
                    dst = &mut dst[n..];
                    offset = offset.checked_add(n as u64)
                        .ok_or_else(|| Error::new(ErrorKind::InvalidInput, "tensor offset overflow"))?;
                }
                Err(e) if e.kind() == ErrorKind::Interrupted => continue,
                Err(e) => return Err(e),
            }
        }
        Ok(())
    }
}

#[cfg(windows)]
impl FileExt for std::fs::File {
    fn read_at(&self, dst: &mut [u8], offset: u64) -> std::io::Result<usize> {
        std::os::windows::fs::FileExt::seek_read(self, dst, offset)
    }
}
