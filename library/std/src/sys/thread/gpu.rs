//! GPU work-item ("lane") helpers.

use core::gpu::Dim::{X, Y, Z};
use core::gpu::{block_id, num_blocks, num_threads, thread_id};

/// The index of the current work-item, unique among the work-items of a kernel launch.
pub fn lane_index() -> u64 {
    let global = |d| block_id(d) as u64 * num_threads(d) as u64 + thread_id(d) as u64;
    let size = |d| num_blocks(d) as u64 * num_threads(d) as u64;
    global(X) + size(X) * (global(Y) + size(Y) * global(Z))
}

pub use core::gpu::any_lane;
