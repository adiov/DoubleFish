#![allow(dead_code)]
//! `System.Random` with a seed, as the C# tests use it: the legacy seeded algorithm of .NET
//! (`Random.Net5CompatSeedImpl` / `CompatPrng`, Knuth's subtractive generator). The expected values of the
//! ported tests depend on its exact sequence, so it is implemented here instead of substituting another
//! generator. A copy of `doublefish-stabilizer/src/tests/dotnet_random.rs` (the crates stay independent),
//! which is checked against .NET 10 there.

pub(crate) struct DotNetRandom {
    seed_array: [i32; 56],
    inext: usize,
    inextp: usize,
}

impl DotNetRandom {
    /// `new Random(seed)`.
    pub(crate) fn new(seed: i32) -> DotNetRandom {
        let mut seed_array = [0i32; 56];
        let subtraction = if seed == i32::MIN {
            i32::MAX
        } else {
            seed.abs()
        };
        let mut mj = 161803398 - subtraction;
        seed_array[55] = mj;
        let mut mk = 1i32;
        let mut ii = 0usize;
        for _ in 1..55 {
            // The range [1..55] is special (Knuth) and so the 0'th position is wasted.
            ii += 21;
            if ii >= 55 {
                ii -= 55;
            }

            seed_array[ii] = mk;
            mk = mj.wrapping_sub(mk);
            if mk < 0 {
                mk = mk.wrapping_add(i32::MAX);
            }

            mj = seed_array[ii];
        }

        for _ in 1..5 {
            for i in 1..56 {
                let mut n = i + 30;
                if n >= 55 {
                    n -= 55;
                }

                seed_array[i] = seed_array[i].wrapping_sub(seed_array[1 + n]);
                if seed_array[i] < 0 {
                    seed_array[i] = seed_array[i].wrapping_add(i32::MAX);
                }
            }
        }

        DotNetRandom {
            seed_array,
            inext: 0,
            inextp: 21,
        }
    }

    fn internal_sample(&mut self) -> i32 {
        let mut inext = self.inext + 1;
        if inext >= 56 {
            inext = 1;
        }

        let mut inextp = self.inextp + 1;
        if inextp >= 56 {
            inextp = 1;
        }

        let mut value = self.seed_array[inext].wrapping_sub(self.seed_array[inextp]);
        if value == i32::MAX {
            value -= 1;
        }

        if value < 0 {
            value = value.wrapping_add(i32::MAX);
        }

        self.seed_array[inext] = value;
        self.inext = inext;
        self.inextp = inextp;
        value
    }

    /// `Random.Next()`.
    pub(crate) fn next(&mut self) -> i32 {
        self.internal_sample()
    }

    /// `Random.NextDouble()`.
    pub(crate) fn next_double(&mut self) -> f64 {
        self.internal_sample() as f64 * (1.0 / i32::MAX as f64)
    }

    /// `Random.Next(maxValue)`.
    pub(crate) fn next_below(&mut self, max_value: i32) -> i32 {
        (self.next_double() * max_value as f64) as i32
    }

    /// `Random.Next(minValue, maxValue)` for ranges that fit an `int` (all the tests use).
    pub(crate) fn next_between(&mut self, min_value: i32, max_value: i32) -> i32 {
        let range = max_value as i64 - min_value as i64;
        assert!(range <= i32::MAX as i64, "large ranges are not ported");
        (self.next_double() * range as f64) as i32 + min_value
    }

    /// `Random.NextBytes(buffer)`.
    pub(crate) fn next_bytes(&mut self, buffer: &mut [u8]) {
        for byte in buffer.iter_mut() {
            *byte = self.internal_sample() as u8;
        }
    }
}
