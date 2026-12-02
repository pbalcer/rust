//! Futexes on GPUs, which have no way to block a thread: waiting spins briefly and then returns,
//! as a spurious wake-up.
//!
//! The lanes of a SIMD group (a warp or sub-group) need not make independent progress (Intel and
//! AMD GPUs, NVIDIA before Volta): a lane spinning here until another lane of its group changes
//! the value never lets that lane run. Returning instead keeps the callers' retry loops going, so
//! e.g. a `Once` initializer that one lane runs inside that loop completes before the others
//! retry. Guard-based locks (`Mutex::lock`) contended within one group can still deadlock.

use crate::sync::atomic::Atomic;
use crate::sync::atomic::Ordering::Relaxed;
use crate::time::Duration;

/// An atomic for use as a futex that is at least 32-bits but may be larger
pub type Futex = Atomic<Primitive>;
/// Must be the underlying type of Futex
pub type Primitive = u32;

/// An atomic for use as a futex that is at least 8-bits but may be larger.
pub type SmallFutex = Atomic<SmallPrimitive>;
/// Must be the underlying type of SmallFutex
pub type SmallPrimitive = u32;

/// Spins until the futex no longer holds `expected`, for a bounded time.
///
/// Always returns true: like a spurious wake-up, an early return is not reported as a timeout,
/// and the callers, which re-check the futex in a loop, handle their own deadlines.
pub fn futex_wait(futex: &Atomic<u32>, expected: u32, _timeout: Option<Duration>) -> bool {
    for _ in 0..64 {
        if futex.load(Relaxed) != expected {
            break;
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
