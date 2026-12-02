//! Closures as kernels: in a `Queue::scope`, `for_each` and `for_each_mut` launch a `move`
//! closure on the device, one work-item per index, without waiting; the scope waits for them when
//! it ends. Closures capture scope-checked handles: views of USM memory, and, on devices that can
//! access it, host memory shared in place. The crate is single source: it is compiled for the
//! device as a whole, so the closures' bodies (which may use std) end up in the device image.
#![feature(restricted_std)]

use offload_rt::{Device, Queue};

const N: usize = 100_000;

fn main() -> offload_rt::Result<()> {
    let devices = Device::get_devices()?;
    let mut bad = 0;
    for device in &devices {
        println!("== {}", device.name());
        let queue = Queue::new(device)?;
        let mut x = queue.alloc_shared::<f32>(N)?;
        let mut y = queue.alloc_shared::<f32>(N)?;
        for i in 0..N {
            x[i] = i as f32;
            y[i] = 0.5;
        }
        // Ordinary host memory: a `Vec` on the heap.
        let offsets: Vec<f32> = (0..N).map(|i| (i % 3) as f32).collect();

        let a = 2.0f32;
        queue.scope(|s| {
            // Two launches through the same handle: the queue runs them in order. Each work-item
            // gets `&mut y[i]`, and the second one reads `x` through a view (SAXPY).
            let xs = s.view(&x)?;
            let ys = s.view_mut(&mut y)?;
            s.for_each_mut(ys, |_, yi| *yi *= 2.0)?;
            s.for_each_mut(ys, move |i, yi| *yi = a * xs[i] + *yi)?;
            Ok(())
        })?; // waits for both launches
        let saxpy_bad = (0..N).filter(|&i| y[i] != a * i as f32 + 1.0).count();
        println!("saxpy over {N} elements: {saxpy_bad} mismatches");
        bad += saxpy_bad;

        // Any std code runs in the closure, here formatting and printing. (Integers only: float
        // formatting needs 128-bit integer arithmetic, which Intel's GPU compiler can't do yet.)
        queue.scope(|s| {
            let ys = s.view(&y)?;
            let printed = s.for_each(3, move |i| {
                let j = i * (ys.len() - 1) / 2;
                println!("[gpu] work-item {i}: y[{j}] = {}", ys[j] as u64);
            })?;
            printed.wait() // waits for this launch only
        })?;

        // Scopes don't nest: handles of the outer scope could reach kernels of the inner one.
        let nested = queue.scope(|_| queue.scope(|_| Ok(())));
        assert!(nested.is_err(), "nested scopes must be rejected");
        println!("nested scope rejected: {:?}", nested.unwrap_err());

        // Reading the host `Vec` in place, on devices that can access host memory.
        let shared = queue.scope(|s| {
            let off = s.share(offsets.as_slice())?;
            s.for_each_mut(s.view_mut(&mut y)?, move |i, yi| *yi += off[i])?;
            Ok(())
        });
        match shared {
            Ok(()) => {
                let shared_bad =
                    (0..N).filter(|&i| y[i] != a * i as f32 + 1.0 + (i % 3) as f32).count();
                println!("host memory read in place: {shared_bad} mismatches");
                bad += shared_bad;
            }
            Err(e) => println!("host memory read in place: skipped ({e:?})"),
        }
    }
    if bad != 0 {
        std::process::exit(1);
    }
    println!("all checks passed on {} device(s)", devices.len());
    Ok(())
}
