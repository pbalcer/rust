// Kernels shared by the demos, `include!`d into each demo crate.

#[cfg(any(target_arch = "nvptx64", target_arch = "spirv"))]
#[panic_handler]
fn panic(_: &core::panic::PanicInfo) -> ! {
    loop {}
}

#[cfg(target_arch = "nvptx64")]
use core::arch::nvptx::{_block_idx_x as block_idx_x, _thread_idx_x as thread_idx_x};
#[cfg(target_arch = "spirv")]
unsafe extern "C" {
    #[link_name = "_Z12get_local_idj"]
    fn get_local_id(dim: u32) -> u64;
    #[link_name = "_Z12get_group_idj"]
    fn get_group_id(dim: u32) -> u64;
}
#[cfg(target_arch = "spirv")]
unsafe fn thread_idx_x() -> u64 { unsafe { get_local_id(0) } }
#[cfg(target_arch = "spirv")]
unsafe fn block_idx_x() -> u64 { unsafe { get_group_id(0) } }

const N: usize = 1024;
const BLOCK: u32 = 256;

/// y = a * x + y
#[core::offload::offload_kernel]
fn saxpy(a: f32, x: *const [f32; N], y: *mut [f32; N]) {
    unsafe {
        let i = (thread_idx_x() as u32 + block_idx_x() as u32 * BLOCK) as usize;
        if i < N {
            (*y)[i] = a * (*x)[i] + (*y)[i];
        }
    }
}

/// One parameter: the tuple is a single pointer, passed directly.
#[core::offload::offload_kernel]
fn iota(out: *mut u32) {
    unsafe {
        let i = (thread_idx_x() as u32 + block_idx_x() as u32 * BLOCK) as usize;
        *out.add(i) = i as u32;
    }
}

/// Mixed-size parameters, which Rust lays out with reordering and padding.
#[core::offload::offload_kernel]
fn mixed(flag: u8, base: u64, out: *mut u64) {
    unsafe {
        let i = (thread_idx_x() as u32 + block_idx_x() as u32 * BLOCK) as usize;
        *out.add(i) = base + i as u64 * flag as u64;
    }
}

/// out[i] += k
#[core::offload::offload_kernel]
fn add_slice(out: &mut [u32], k: u32) {
    unsafe {
        let i = (thread_idx_x() as u32 + block_idx_x() as u32 * BLOCK) as usize;
        if i < out.len() {
            out[i] += k;
        }
    }
}
