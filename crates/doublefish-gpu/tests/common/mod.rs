//! What the kernel tests share: a fixed pseudo-random sequence, the device and the comparison.
#![allow(dead_code)]

use doublefish_gpu::GpuContext;
use std::fmt::Debug;

/// xorshift64*: any fixed sequence will do, the two sides see the same data.
pub struct Sequence(pub u64);

impl Sequence {
    pub fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    pub fn below(&mut self, limit: u64) -> u64 {
        self.next() % limit
    }

    /// Uniform in [low, high).
    pub fn float(&mut self, low: f32, high: f32) -> f32 {
        low + (high - low) * (self.below(1 << 24) as f32 / (1u32 << 24) as f32)
    }

    /// Codes below `limit`: both extremes, a smooth ramp and noise.
    pub fn codes(&mut self, length: usize, limit: u64) -> Vec<u16> {
        (0..length)
            .map(|index| match self.below(16) {
                0 => 0,
                1 => (limit - 1) as u16,
                2..=5 => ((index as u64 * 37) % limit) as u16,
                _ => self.below(limit) as u16,
            })
            .collect()
    }

    /// Signed samples over the whole 16-bit range, with both extremes.
    pub fn signed(&mut self, length: usize) -> Vec<i16> {
        (0..length)
            .map(|_| match self.below(16) {
                0 => i16::MIN,
                1 => i16::MAX,
                2..=8 => self.below(2048) as i16 - 1024,
                _ => self.below(65536) as u16 as i16,
            })
            .collect()
    }
}

pub fn context() -> Option<GpuContext> {
    match GpuContext::new() {
        Ok(context) => {
            println!("GPU: {} ({})", context.adapter_name(), context.backend());
            Some(context)
        }
        Err(error) => {
            println!("skipped: {error}");
            None
        }
    }
}

/// The number of elements that differ; the first few are printed.
pub fn differing<T: PartialEq + Debug>(what: &str, expected: &[T], actual: &[T]) -> usize {
    assert_eq!(expected.len(), actual.len(), "{what}: lengths");
    let mut count = 0;
    for (index, (x, y)) in expected.iter().zip(actual).enumerate() {
        if x != y {
            if count < 8 {
                println!("  {what}[{index}]: expected {x:?}, device {y:?}");
            }
            count += 1;
        }
    }
    count
}
