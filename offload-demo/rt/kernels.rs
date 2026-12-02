// Kernels shared by the demos, `include!`d into each demo crate.

#[cfg(any(target_arch = "nvptx64", target_arch = "spirv"))]
use core::gpu::{Dim::X, block_id, num_threads, thread_id};

const N: usize = 1024;
/// Work-group size of the launches (the kernels read it back with `num_threads`).
#[cfg_attr(any(target_arch = "nvptx64", target_arch = "spirv"), allow(dead_code))]
const BLOCK: u32 = 256;

/// y = a * x + y
#[core::offload::offload_kernel]
fn saxpy(a: f32, x: *const [f32; N], y: *mut [f32; N]) {
    let i = (block_id(X) * num_threads(X) + thread_id(X)) as usize;
    if i < N {
        unsafe { (*y)[i] = a * (*x)[i] + (*y)[i] };
    }
}

/// One parameter: the tuple is a single pointer, passed directly.
#[core::offload::offload_kernel]
fn iota(out: *mut u32) {
    let i = (block_id(X) * num_threads(X) + thread_id(X)) as usize;
    unsafe { *out.add(i) = i as u32 };
}

/// Mixed-size parameters, which Rust lays out with reordering and padding.
#[core::offload::offload_kernel]
fn mixed(flag: u8, base: u64, out: *mut u64) {
    let i = (block_id(X) * num_threads(X) + thread_id(X)) as usize;
    unsafe { *out.add(i) = base + i as u64 * flag as u64 };
}

/// out[i] += k
#[core::offload::offload_kernel]
fn add_slice(out: &mut [u32], k: u32) {
    let i = (block_id(X) * num_threads(X) + thread_id(X)) as usize;
    if i < out.len() {
        out[i] += k;
    }
}
