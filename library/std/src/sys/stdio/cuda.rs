//! Standard output and error on NVPTX, through LLVM's GPU libc, which forwards them to the host
//! over its RPC interface. Standard input is not supported.

use crate::ffi::c_void;
use crate::io::{self, BorrowedCursor, IoSliceMut};

#[allow(non_camel_case_types)]
type FILE = c_void;

#[link(name = "c")]
unsafe extern "C" {
    static stdout: *mut FILE;
    static stderr: *mut FILE;
    fn fwrite(ptr: *const c_void, size: usize, nmemb: usize, stream: *mut FILE) -> usize;
    fn fflush(stream: *mut FILE) -> i32;
}

pub struct Stdin;
pub struct Stdout;
pub struct Stderr;

impl Stdin {
    pub const fn new() -> Stdin {
        Stdin
    }
}

impl io::Read for Stdin {
    fn read(&mut self, _buf: &mut [u8]) -> io::Result<usize> {
        Ok(0)
    }

    fn read_buf(&mut self, _cursor: BorrowedCursor<'_, u8>) -> io::Result<()> {
        Ok(())
    }

    fn read_vectored(&mut self, _bufs: &mut [IoSliceMut<'_>]) -> io::Result<usize> {
        Ok(0)
    }
}

fn write(stream: *mut FILE, buf: &[u8]) -> io::Result<usize> {
    // SAFETY: `buf` is valid for `buf.len()` bytes and `stream` is a libc stream.
    let n = unsafe { fwrite(buf.as_ptr().cast(), 1, buf.len(), stream) };
    if n == 0 && !buf.is_empty() { Err(io::const_error!(io::ErrorKind::Other, "fwrite failed")) } else { Ok(n) }
}

fn flush(stream: *mut FILE) -> io::Result<()> {
    // SAFETY: `stream` is a libc stream.
    if unsafe { fflush(stream) } == 0 {
        Ok(())
    } else {
        Err(io::const_error!(io::ErrorKind::Other, "fflush failed"))
    }
}

impl Stdout {
    pub const fn new() -> Stdout {
        Stdout
    }
}

impl io::Write for Stdout {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        // SAFETY: reading libc's `stdout` pointer.
        write(unsafe { stdout }, buf)
    }

    fn flush(&mut self) -> io::Result<()> {
        // SAFETY: reading libc's `stdout` pointer.
        flush(unsafe { stdout })
    }
}

impl Stderr {
    pub const fn new() -> Stderr {
        Stderr
    }
}

impl io::Write for Stderr {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        // SAFETY: reading libc's `stderr` pointer.
        write(unsafe { stderr }, buf)
    }

    fn flush(&mut self) -> io::Result<()> {
        // SAFETY: reading libc's `stderr` pointer.
        flush(unsafe { stderr })
    }
}

pub const STDIN_BUF_SIZE: usize = 0;

pub fn is_ebadf(_err: &io::Error) -> bool {
    false
}

pub fn panic_output() -> Option<impl io::Write> {
    Some(Stderr::new())
}
