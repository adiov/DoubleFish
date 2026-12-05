//! Port of modules/DoubleFish.Crx/tests/DoubleFish.Crx.Tests: one Rust test per `[Fact]`, one per
//! `[Theory]` (looping over its rows). The tests live inside the crate because several of them use
//! internal types, as the C# test assembly does through `InternalsVisibleTo`.

use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

mod clip;
mod clip_regression_tests;
mod clip_tests;
mod dotnet_random;
mod oracle_tests;
mod regression_tests;
mod synthetic_tests;

/// xunit `Assert.Equal(expected, actual, precision)`: equal after rounding to `precision` decimals.
pub(crate) fn assert_equal_precision(expected: f64, actual: f64, precision: i32) {
    let power = 10f64.powi(precision);
    let round = |v: f64| (v * power).round_ties_even() / power;
    assert!(
        round(expected) == round(actual),
        "expected {expected}, actual {actual} (precision {precision})"
    );
}

/// xunit `Assert.InRange`.
pub(crate) fn assert_in_range<T: PartialOrd + std::fmt::Debug>(actual: T, low: T, high: T) {
    assert!(
        actual >= low && actual <= high,
        "{actual:?} is not in the range {low:?} .. {high:?}"
    );
}

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// A unique file name in the system's temporary folder (the C# uses a GUID).
pub(crate) fn temp_file() -> PathBuf {
    std::env::temp_dir().join(unique_name("crx-test", "bin"))
}

pub(crate) fn unique_name(prefix: &str, extension: &str) -> String {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let count = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    format!(
        "{prefix}-{}-{nanos:x}-{count}.{extension}",
        std::process::id()
    )
}

/// Bytes allocated by the current thread (`GC.GetAllocatedBytesForCurrentThread`), counted by the
/// allocator below. Test builds only.
#[allow(unsafe_code)]
pub(crate) mod allocation {
    use std::alloc::{GlobalAlloc, Layout, System};
    use std::cell::Cell;

    thread_local! {
        static ALLOCATED: Cell<u64> = const { Cell::new(0) };
    }

    pub(crate) struct CountingAllocator;

    // SAFETY: forwards every call unchanged to the system allocator; the only addition is a
    // thread-local byte counter without a destructor.
    unsafe impl GlobalAlloc for CountingAllocator {
        unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
            let _ = ALLOCATED.try_with(|a| a.set(a.get() + layout.size() as u64));
            // SAFETY: same contract as the caller's.
            unsafe { System.alloc(layout) }
        }

        unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
            let _ = ALLOCATED.try_with(|a| a.set(a.get() + layout.size() as u64));
            // SAFETY: same contract as the caller's.
            unsafe { System.alloc_zeroed(layout) }
        }

        unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
            let _ = ALLOCATED.try_with(|a| a.set(a.get() + new_size as u64));
            // SAFETY: same contract as the caller's.
            unsafe { System.realloc(ptr, layout, new_size) }
        }

        unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
            // SAFETY: same contract as the caller's.
            unsafe { System.dealloc(ptr, layout) }
        }
    }

    #[global_allocator]
    static GLOBAL: CountingAllocator = CountingAllocator;

    pub(crate) fn allocated_bytes_for_current_thread() -> u64 {
        ALLOCATED.with(|a| a.get())
    }
}
