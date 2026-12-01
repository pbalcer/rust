//! Kernels using `std` on the device (NVPTX only): `Vec`, `HashMap`, `String`/`format!`,
//! `Box<dyn Fn>`, `Instant`, and `println!`, which LLVM's GPU libc forwards to the host.
#![feature(gpu_offload)]
#![allow(internal_features)]
#![cfg_attr(target_arch = "nvptx64", feature(stdarch_nvptx, abi_gpu_kernel, restricted_std))]

#[cfg(target_arch = "nvptx64")]
use core::arch::nvptx::{_block_idx_x as block_idx_x, _thread_idx_x as thread_idx_x};

const N: usize = 256;
const BLOCK: u32 = 64;

/// Per work-item: allocate, compute with iterators and a hash map, format a string, call through
/// a trait object, time it, and print from a few work-items.
#[core::offload::offload_kernel]
fn std_kernel(sums: *mut u64, lens: *mut u64, nanos: *mut u64) {
    use std::collections::HashMap;
    use std::time::Instant;
    unsafe {
        let i = (thread_idx_x() as u32 + block_idx_x() as u32 * BLOCK) as usize;
        if i >= N {
            return;
        }
        let start = Instant::now();

        // Vec + iterators (device malloc).
        let squares: Vec<u64> = (0..=i as u64).map(|k| k * k).collect();
        let sum: u64 = squares.iter().sum();

        // HashMap: count residues mod 7.
        let mut counts: HashMap<u64, u64> = HashMap::new();
        for &s in &squares {
            *counts.entry(s % 7).or_default() += 1;
        }

        // String formatting and a trait object.
        let msg = format!("work-item {i}: {} squares, sum {sum}, {} residues", squares.len(), counts.len());
        let scale: Box<dyn Fn(u64) -> u64> = if i % 2 == 0 { Box::new(|x| x * 2) } else { Box::new(|x| x + 1) };

        *sums.add(i) = scale(sum);
        *lens.add(i) = msg.len() as u64;
        *nanos.add(i) = start.elapsed().as_nanos() as u64;

        if i % 100 == 0 {
            println!("[gpu] {msg}");
        }
        if i == N - 1 {
            eprintln!("[gpu] last work-item reporting on stderr");
        }
    }
}

#[cfg(not(target_arch = "nvptx64"))]
fn main() -> offload_rt::Result<()> {
    use offload_rt::{Device, NdRange, Queue, launch_sync};

    let devices = Device::get_devices()?;
    for device in &devices {
        println!("== {}", device.name());
        let queue = Queue::new(device)?;
        let mut sums = queue.alloc_shared::<u64>(N)?;
        let mut lens = queue.alloc_shared::<u64>(N)?;
        let mut nanos = queue.alloc_shared::<u64>(N)?;
        launch_sync!(queue, NdRange::new([N as u32], [BLOCK]), std_kernel, &mut sums, &mut lens, &mut nanos)?;

        let mut bad = 0;
        for i in 0..N {
            let sum: u64 = (0..=i as u64).map(|k| k * k).sum();
            let want = if i % 2 == 0 { sum * 2 } else { sum + 1 };
            let residues = (0..=i as u64).map(|k| k * k % 7).collect::<std::collections::HashSet<_>>().len();
            let msg = format!("work-item {i}: {} squares, sum {sum}, {residues} residues", i + 1);
            if sums[i] != want || lens[i] != msg.len() as u64 {
                bad += 1;
            }
        }
        let max_ns = nanos.iter().max().unwrap();
        println!("checked {N} work-items: {bad} mismatches, slowest took {max_ns} ns on the device");
        if bad != 0 {
            std::process::exit(1);
        }
    }
    println!("all checks passed on {} device(s)", devices.len());
    Ok(())
}
