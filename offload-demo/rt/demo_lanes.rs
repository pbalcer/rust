//! Std synchronization used by all lanes of a SIMD group at once: `println!`, `stdout().write_all`,
//! `writeln!(stderr())` and a `LazyLock` (on Intel GPUs, lanes of a sub-group don't make
//! independent progress, so naive spin locks among them deadlock).
#![feature(gpu_offload)]
#![allow(internal_features)]
#![cfg_attr(any(target_arch = "nvptx64", target_arch = "spirv"), feature(abi_gpu_kernel, gpu_intrinsics, restricted_std))]

#[cfg(any(target_arch = "nvptx64", target_arch = "spirv"))]
fn gid() -> u64 {
    use core::gpu::{Dim::X, block_id, num_threads, thread_id};
    (block_id(X) * num_threads(X) + thread_id(X)) as u64
}

#[core::offload::offload_kernel]
fn lanes(out: *mut [u64; 4], step: u32) {
    use std::io::Write;
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    static INITS: AtomicU64 = AtomicU64::new(0);
    static L: std::sync::LazyLock<u64> = std::sync::LazyLock::new(|| {
        INITS.fetch_add(1, Relaxed);
        (1..=10u64).sum()
    });
    let g = gid();
    let r: u64 = match step {
        0 => *L,
        1 => {
            println!("[gpu] println from lane {g}");
            1
        }
        2 => std::io::stdout().write_all(format!("[gpu] write_all from lane {g}\n").as_bytes()).is_ok() as u64,
        _ => writeln!(std::io::stderr(), "[gpu] stderr from lane {g}").is_ok() as u64,
    };
    if g == 0 {
        unsafe { *out = [42, r, INITS.load(Relaxed), step as u64] };
    }
}

#[cfg(not(any(target_arch = "nvptx64", target_arch = "spirv")))]
fn main() -> offload_rt::Result<()> {
    use offload_rt::{Device, NdRange, Queue, launch_sync};
    let devices = Device::get_devices()?;
    let queue = Queue::new(&devices[0])?;
    let steps: Vec<u32> = std::env::args().skip(1).map(|s| s.parse().unwrap()).collect();
    for step in steps {
        let mut out = queue.alloc_shared::<u64>(4)?;
        let r = launch_sync!(queue, NdRange::new([64], [64]), lanes, &mut out, step);
        println!("step {step}: {r:?} out = {:?}", &out[..]);
    }
    Ok(())
}
