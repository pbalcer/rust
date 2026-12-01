//! The global allocator on NVPTX, using LLVM's GPU libc. On NVPTX, libc's `malloc` and `free` are
//! the CUDA driver's device allocator.

use super::{MIN_ALIGN, realloc_fallback};
use crate::alloc::Layout;
use crate::ffi::c_void;

#[link(name = "c")]
unsafe extern "C" {
    fn malloc(size: usize) -> *mut c_void;
    fn calloc(nmemb: usize, size: usize) -> *mut c_void;
    fn aligned_alloc(align: usize, size: usize) -> *mut c_void;
    #[link_name = "realloc"]
    fn libc_realloc(ptr: *mut c_void, size: usize) -> *mut c_void;
    fn free(ptr: *mut c_void);
}

#[inline]
pub unsafe fn alloc(layout: Layout) -> *mut u8 {
    // SAFETY: plain libc calls; `aligned_alloc` needs a size that is a multiple of the alignment.
    unsafe {
        if layout.align() <= MIN_ALIGN && layout.align() <= layout.size() {
            malloc(layout.size()).cast()
        } else {
            let size = layout.size().next_multiple_of(layout.align());
            aligned_alloc(layout.align(), size).cast()
        }
    }
}

#[inline]
pub unsafe fn alloc_zeroed(layout: Layout) -> *mut u8 {
    if layout.align() <= MIN_ALIGN && layout.align() <= layout.size() {
        // SAFETY: plain libc call.
        unsafe { calloc(layout.size(), 1).cast() }
    } else {
        // SAFETY: the caller upholds `alloc`'s requirements.
        let ptr = unsafe { alloc(layout) };
        if !ptr.is_null() {
            // SAFETY: `ptr` is valid for `layout.size()` bytes.
            unsafe { ptr.write_bytes(0, layout.size()) };
        }
        ptr
    }
}

#[inline]
pub unsafe fn dealloc(ptr: *mut u8, _layout: Layout) {
    // SAFETY: `ptr` was allocated by `alloc` or `alloc_zeroed`.
    unsafe { free(ptr.cast()) }
}

#[inline]
pub unsafe fn realloc(ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
    // SAFETY: as for the `GlobalAlloc` method.
    unsafe {
        if layout.align() <= MIN_ALIGN && layout.align() <= new_size {
            libc_realloc(ptr.cast(), new_size).cast()
        } else {
            realloc_fallback(ptr, layout, new_size)
        }
    }
}
