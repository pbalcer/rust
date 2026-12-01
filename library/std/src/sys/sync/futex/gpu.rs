//! Futexes on GPUs, which have no way to block a thread: waiting spins until the value changes.
//!
//! This is enough for the futex-based locks, which always re-check the futex value after waking.
//! Note that GPU threads in the same warp may not make independent progress (e.g. before NVIDIA
//! Volta), in which case contending for a lock from within one warp can deadlock.

use crate::sync::atomic::Atomic;
use crate::sync::atomic::Ordering::Relaxed;
use crate::time::{Duration, Instant};

/// An atomic for use as a futex that is at least 32-bits but may be larger
pub type Futex = Atomic<Primitive>;
/// Must be the underlying type of Futex
pub type Primitive = u32;

/// An atomic for use as a futex that is at least 8-bits but may be larger.
pub type SmallFutex = Atomic<SmallPrimitive>;
/// Must be the underlying type of SmallFutex
pub type SmallPrimitive = u32;

/// Waits until the futex no longer holds `expected`, or the timeout elapses.
///
/// Returns false on timeout, and true in all other cases.
pub fn futex_wait(futex: &Atomic<u32>, expected: u32, timeout: Option<Duration>) -> bool {
    let deadline = timeout.and_then(|t| Instant::now().checked_add(t));
    while futex.load(Relaxed) == expected {
        if deadline.is_some_and(|d| Instant::now() >= d) {
            return false;
        }
        crate::hint::spin_loop();
    }
    true
}

/// Waiters poll the futex, so there is nothing to wake. Report a woken thread, so that callers
/// don't skip wake-ups they would otherwise do.
pub fn futex_wake(_futex: &Atomic<u32>) -> bool {
    true
}

pub fn futex_wake_all(_futex: &Atomic<u32>) {}
