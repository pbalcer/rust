//! std::offload kernels launched with blocking calls through `offload_rt`: no async executor.
#![feature(gpu_offload)]
#![allow(internal_features)]
#![cfg_attr(target_arch = "nvptx64", feature(stdarch_nvptx, abi_gpu_kernel))]
#![cfg_attr(target_arch = "spirv", feature(abi_gpu_kernel))]
#![cfg_attr(any(target_arch = "nvptx64", target_arch = "spirv"), no_std)]
#![cfg_attr(any(target_arch = "nvptx64", target_arch = "spirv"), no_main)]

include!("kernels.rs");

#[cfg(not(any(target_arch = "nvptx64", target_arch = "spirv")))]
fn main() -> offload_rt::Result<()> {
    use offload_rt::{Device, NdRange, Queue, launch_sync};

    let devices = Device::get_devices()?;
    for device in &devices {
        println!("== {}", device.name());
        let queue = Queue::new(device)?;
        let range = NdRange::new([N as u32], [BLOCK]);
        let mut bad = 0;

        // Shared USM, written and read on the host.
        let mut x = queue.alloc_shared::<f32>(N)?;
        let mut y = queue.alloc_shared::<f32>(N)?;
        for i in 0..N {
            x[i] = i as f32;
            y[i] = 2.0;
        }
        launch_sync!(queue, range, saxpy, 3.0, &x, &mut y)?;
        bad += (0..N).filter(|&i| y[i] != 3.0 * i as f32 + 2.0).count();
        println!("saxpy (shared USM): y[0..4] = {:?}", &y[0..4]);

        // Device USM: stays on the device across launches, copied to host USM at the end.
        let mut xd = queue.alloc_device::<f32>(N)?;
        let mut yd = queue.alloc_device::<f32>(N)?;
        queue.copy(&x, &mut xd)?.wait()?;
        for _ in 0..4 {
            launch_sync!(queue, range, saxpy, 1.0, &xd, &mut yd)?;
        }
        let mut yh = queue.alloc_host::<f32>(N)?;
        queue.copy(&yd, &mut yh)?.wait()?;
        bad += (0..N).filter(|&i| yh[i] != 4.0 * i as f32).count();
        println!("saxpy x4 (device USM): yh[0..4] = {:?}", &yh[0..4]);

        // Single-pointer parameter tuple.
        let mut v = queue.alloc_shared::<u32>(N)?;
        launch_sync!(queue, range, iota, &mut v)?;
        bad += (0..N).filter(|&i| v[i] != i as u32).count();

        // Reordered, padded parameter tuple.
        let mut w = queue.alloc_shared::<u64>(N)?;
        launch_sync!(queue, range, mixed, 3, 1_000_000_007, &mut w)?;
        bad += (0..N).filter(|&i| w[i] != 1_000_000_007 + 3 * i as u64).count();
        println!("iota/mixed: v[N-1] = {}, w[N-1] = {}", v[N - 1], w[N - 1]);

        // Runtime-sized slice.
        let mut s = queue.alloc_shared::<u32>(1000)?;
        for (i, e) in s.iter_mut().enumerate() {
            *e = i as u32;
        }
        launch_sync!(queue, NdRange::new([1024], [BLOCK]), add_slice, &mut s, 5)?;
        bad += s.iter().enumerate().filter(|&(i, &e)| e != i as u32 + 5).count();
        println!("add_slice: s[999] = {}", s[999]);

        if bad != 0 {
            println!("{bad} mismatches");
            std::process::exit(1);
        }
    }
    println!("all checks passed on {} device(s)", devices.len());
    Ok(())
}
