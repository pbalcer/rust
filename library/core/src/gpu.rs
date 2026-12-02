//! Portable work-item intrinsics for GPU kernels.
//!
//! These mirror clang's `gpuintrin.h` (used by LLVM's libc and the OpenMP device runtime): the
//! same vocabulary and 32-bit results on every GPU target, implemented with the target's own
//! intrinsics (`core::arch::nvptx`, `core::arch::spirv`).
//!
//! A *thread* is a work-item, a *block* a work-group (CUDA thread block), and a *lane* a
//! work-item within its SIMD group (warp, sub-group).


/// A dimension of the launch grid.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Dim {
    /// The first (fastest varying) dimension.
    X,
    /// The second dimension.
    Y,
    /// The third dimension.
    Z,
}

#[cfg(target_arch = "nvptx64")]
mod imp {
    use super::Dim::{self, *};
    use crate::arch::nvptx::*;

    unsafe extern "llvm-intrinsic" {
        #[link_name = "llvm.nvvm.read.ptx.sreg.laneid"]
        safe fn laneid() -> i32;
        #[link_name = "llvm.nvvm.activemask"]
        safe fn activemask() -> i32;
        #[link_name = "llvm.nvvm.vote.any.sync"]
        safe fn vote_any_sync(mask: i32, predicate: bool) -> bool;
    }

    #[inline]
    pub(super) fn thread_id(dim: Dim) -> u32 {
        // SAFETY: reads of special registers.
        unsafe {
            match dim {
                X => _thread_idx_x(),
                Y => _thread_idx_y(),
                Z => _thread_idx_z(),
            }
        }
    }
    #[inline]
    pub(super) fn block_id(dim: Dim) -> u32 {
        // SAFETY: reads of special registers.
        unsafe {
            match dim {
                X => _block_idx_x(),
                Y => _block_idx_y(),
                Z => _block_idx_z(),
            }
        }
    }
    #[inline]
    pub(super) fn num_threads(dim: Dim) -> u32 {
        // SAFETY: reads of special registers.
        unsafe {
            match dim {
                X => _block_dim_x(),
                Y => _block_dim_y(),
                Z => _block_dim_z(),
            }
        }
    }
    #[inline]
    pub(super) fn num_blocks(dim: Dim) -> u32 {
        // SAFETY: reads of special registers.
        unsafe {
            match dim {
                X => _grid_dim_x(),
                Y => _grid_dim_y(),
                Z => _grid_dim_z(),
            }
        }
    }
    #[inline]
    pub(super) fn lane_id() -> u32 {
        laneid() as u32
    }
    #[inline]
    pub(super) fn num_lanes() -> u32 {
        32
    }
    #[inline]
    pub(super) fn any_lane(predicate: bool) -> bool {
        vote_any_sync(activemask(), predicate)
    }
    #[inline]
    pub(super) unsafe fn sync_threads() {
        // SAFETY: the caller guarantees that all threads of the block reach this barrier.
        unsafe { _syncthreads() }
    }
}

#[cfg(target_arch = "spirv")]
mod imp {
    use super::Dim::{self, *};
    use crate::arch::spirv::*;

    #[inline]
    pub(super) fn thread_id(dim: Dim) -> u32 {
        match dim {
            X => local_invocation_id_x(),
            Y => local_invocation_id_y(),
            Z => local_invocation_id_z(),
        }
    }
    #[inline]
    pub(super) fn block_id(dim: Dim) -> u32 {
        match dim {
            X => workgroup_id_x(),
            Y => workgroup_id_y(),
            Z => workgroup_id_z(),
        }
    }
    #[inline]
    pub(super) fn num_threads(dim: Dim) -> u32 {
        match dim {
            X => workgroup_size_x(),
            Y => workgroup_size_y(),
            Z => workgroup_size_z(),
        }
    }
    #[inline]
    pub(super) fn num_blocks(dim: Dim) -> u32 {
        match dim {
            X => num_workgroups_x(),
            Y => num_workgroups_y(),
            Z => num_workgroups_z(),
        }
    }
    #[inline]
    pub(super) fn lane_id() -> u32 {
        subgroup_local_invocation_id()
    }
    #[inline]
    pub(super) fn num_lanes() -> u32 {
        subgroup_size()
    }
    #[inline]
    pub(super) fn any_lane(predicate: bool) -> bool {
        subgroup_any(predicate)
    }
    #[inline]
    pub(super) unsafe fn sync_threads() {
        // SAFETY: the caller guarantees that all work-items of the work-group reach this barrier.
        unsafe { workgroup_barrier() }
    }
}

/// The index of the current thread within its block, in dimension `dim`.
#[inline]
pub fn thread_id(dim: Dim) -> u32 {
    imp::thread_id(dim)
}

/// The index of the current block within the grid, in dimension `dim`.
#[inline]
pub fn block_id(dim: Dim) -> u32 {
    imp::block_id(dim)
}

/// The number of threads in a block, in dimension `dim`.
#[inline]
pub fn num_threads(dim: Dim) -> u32 {
    imp::num_threads(dim)
}

/// The number of blocks in the grid, in dimension `dim`.
#[inline]
pub fn num_blocks(dim: Dim) -> u32 {
    imp::num_blocks(dim)
}

/// The index of the current thread within its SIMD group (warp, sub-group).
#[inline]
pub fn lane_id() -> u32 {
    imp::lane_id()
}

/// The number of lanes in the current SIMD group.
#[inline]
pub fn num_lanes() -> u32 {
    imp::num_lanes()
}

/// Whether `predicate` holds for any active lane of the current SIMD group.
///
/// The lanes of a SIMD group need not make independent progress (e.g. on Intel GPUs), so a lane
/// must not wait in a loop for another lane of its group. Such a loop must run while any lane
/// still waits (`while any_lane(!done) { if !done { .. } }`), so that all lanes leave it together.
#[inline]
pub fn any_lane(predicate: bool) -> bool {
    imp::any_lane(predicate)
}

/// Waits until all threads of the block reach this point, and orders their accesses to the
/// block's shared memory.
///
/// # Safety
///
/// All threads of the block must reach the same call.
#[inline]
pub unsafe fn sync_threads() {
    // SAFETY: forwarded to the caller.
    unsafe { imp::sync_threads() }
}
