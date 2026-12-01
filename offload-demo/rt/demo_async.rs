//! std::offload kernels launched with async/await through `offload_rt`, one task per device.
#![feature(gpu_offload)]
#![allow(internal_features)]
#![cfg_attr(target_arch = "nvptx64", feature(stdarch_nvptx, abi_gpu_kernel))]
#![cfg_attr(target_arch = "spirv", feature(abi_gpu_kernel))]
#![cfg_attr(any(target_arch = "nvptx64", target_arch = "spirv"), no_std)]
#![cfg_attr(any(target_arch = "nvptx64", target_arch = "spirv"), no_main)]

include!("kernels.rs");

#[cfg(not(any(target_arch = "nvptx64", target_arch = "spirv")))]
fn main() -> offload_rt::Result<()> {
    let devices = offload_rt::Device::get_devices()?;
    // One task per device, all driven by the same (minimal) executor.
    let results = block_on(join_all(devices.iter().map(run)));
    for r in results {
        r?;
    }
    println!("all checks passed on {} device(s)", devices.len());
    Ok(())
}

#[cfg(not(any(target_arch = "nvptx64", target_arch = "spirv")))]
async fn run(device: &offload_rt::Device) -> offload_rt::Result<()> {
    use offload_rt::{NdRange, Queue, launch};

    let queue = Queue::new(device)?;
    let range = NdRange::new([N as u32], [BLOCK]);
    let mut bad = 0;
    let mut out = format!("== {}\n", device.name());

    // SAFETY (for every `launch` below): the arguments outlive the awaited launch, and aren't
    // touched by the host until it has completed.

    // Shared USM, written and read on the host.
    let mut x = queue.alloc_shared::<f32>(N)?;
    let mut y = queue.alloc_shared::<f32>(N)?;
    for i in 0..N {
        x[i] = i as f32;
        y[i] = 2.0;
    }
    unsafe { launch!(queue, range, saxpy, 3.0, &x, &mut y) }?.await?;
    bad += (0..N).filter(|&i| y[i] != 3.0 * i as f32 + 2.0).count();
    out += &format!("saxpy (shared USM): y[0..4] = {:?}\n", &y[0..4]);

    // Device USM: launches are enqueued back to back on the in-order queue, and only the last
    // one is awaited.
    let mut xd = queue.alloc_device::<f32>(N)?;
    let mut yd = queue.alloc_device::<f32>(N)?;
    queue.copy(&x, &mut xd)?.await?;
    for _ in 0..3 {
        drop(unsafe { launch!(queue, range, saxpy, 1.0, &xd, &mut yd) }?);
    }
    unsafe { launch!(queue, range, saxpy, 1.0, &xd, &mut yd) }?.await?;
    let mut yh = queue.alloc_host::<f32>(N)?;
    queue.copy(&yd, &mut yh)?.await?;
    bad += (0..N).filter(|&i| yh[i] != 4.0 * i as f32).count();
    out += &format!("saxpy x4 (device USM): yh[0..4] = {:?}\n", &yh[0..4]);

    // Single-pointer and reordered, padded parameter tuples.
    let mut v = queue.alloc_shared::<u32>(N)?;
    let mut w = queue.alloc_shared::<u64>(N)?;
    unsafe { launch!(queue, range, iota, &mut v) }?.await?;
    unsafe { launch!(queue, range, mixed, 3, 1_000_000_007, &mut w) }?.await?;
    bad += (0..N).filter(|&i| v[i] != i as u32).count();
    bad += (0..N).filter(|&i| w[i] != 1_000_000_007 + 3 * i as u64).count();
    out += &format!("iota/mixed: v[N-1] = {}, w[N-1] = {}\n", v[N - 1], w[N - 1]);

    // Runtime-sized slice.
    let mut s = queue.alloc_shared::<u32>(1000)?;
    for (i, e) in s.iter_mut().enumerate() {
        *e = i as u32;
    }
    unsafe { launch!(queue, NdRange::new([1024], [BLOCK]), add_slice, &mut s, 5) }?
        .await?;
    bad += s.iter().enumerate().filter(|&(i, &e)| e != i as u32 + 5).count();
    out += &format!("add_slice: s[999] = {}", s[999]);

    println!("{out}");
    if bad != 0 {
        println!("{bad} mismatches");
        std::process::exit(1);
    }
    Ok(())
}

/// Polls all futures until each has completed, on the current task.
#[cfg(not(any(target_arch = "nvptx64", target_arch = "spirv")))]
async fn join_all<F: std::future::Future>(futures: impl Iterator<Item = F>) -> Vec<F::Output> {
    use std::task::Poll;
    let mut futures: Vec<_> = futures.map(|f| Some(Box::pin(f))).collect();
    let mut results: Vec<_> = futures.iter().map(|_| None).collect();
    std::future::poll_fn(|cx| {
        for (f, r) in futures.iter_mut().zip(&mut results) {
            if let Some(fut) = f
                && let Poll::Ready(v) = fut.as_mut().poll(cx)
            {
                *r = Some(v);
                *f = None;
            }
        }
        if futures.iter().all(Option::is_none) { Poll::Ready(()) } else { Poll::Pending }
    })
    .await;
    results.into_iter().map(Option::unwrap).collect()
}

/// A minimal executor, so the demo needs no async runtime crate.
#[cfg(not(any(target_arch = "nvptx64", target_arch = "spirv")))]
fn block_on<F: std::future::Future>(f: F) -> F::Output {
    use std::sync::Arc;
    use std::task::{Context, Poll, Wake};
    struct Unpark(std::thread::Thread);
    impl Wake for Unpark {
        fn wake(self: Arc<Self>) {
            self.0.unpark();
        }
    }
    let waker = Arc::new(Unpark(std::thread::current())).into();
    let mut cx = Context::from_waker(&waker);
    let mut f = std::pin::pin!(f);
    loop {
        match f.as_mut().poll(&mut cx) {
            Poll::Ready(v) => return v,
            Poll::Pending => std::thread::park(),
        }
    }
}
