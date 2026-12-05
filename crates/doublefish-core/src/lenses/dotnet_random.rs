//! `System.Random` with a seed: the legacy seeded algorithm of .NET (`Random.Net5CompatSeedImpl` /
//! `CompatPrng`, Knuth's subtractive generator).
//!
//! Not a port of a file of the Lenses folder. `RobustCircleFitter` picks its trial points with
//! `new Random(180)`, so the circle it finds depends on the exact sequence, and the tests paint
//! their noise with it. Same algorithm as `doublefish-stabilizer/src/tests/dotnet_random.rs`
//! (crates stay independent); checked against .NET 10 by `matches_dotnet` below, whose values
//! were printed by a C# program.

pub(crate) struct DotNetRandom {
    seed_array: [i32; 56],
    inext: usize,
    inextp: usize,
}

impl DotNetRandom {
    /// `new Random(seed)`.
    pub(crate) fn new(seed: i32) -> DotNetRandom {
        let mut seed_array = [0i32; 56];
        let subtraction = if seed == i32::MIN { i32::MAX } else { seed.abs() };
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

        DotNetRandom { seed_array, inext: 0, inextp: 21 }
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

    /// `Random.NextDouble()`. (Called directly by the tests only.)
    pub(crate) fn next_double(&mut self) -> f64 {
        f64::from(self.internal_sample()) * (1.0 / f64::from(i32::MAX))
    }

    /// `Random.Next(maxValue)`.
    pub(crate) fn next_below(&mut self, max_value: i32) -> i32 {
        (self.next_double() * f64::from(max_value)) as i32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_dotnet() {
        // new Random(seed): NextDouble() after two Next(), Next(300), Next(40), NextDouble(); printed by .NET 10.
        for (seed, first, below_300, below_40, second) in [
            (4, 0.5639746513049931, 123, 0, 0.05447602134872043),
            (1, 0.46701067987224587, 231, 26, 0.43278260130099144),
            (0, 0.7680226893946634, 167, 8, 0.5588847946184151),
            (-7, 0.6609386227377405, 15, 14, 0.6761694413964494),
            (i32::MIN, 0.7680226921886312, 167, 8, 0.5588847936870925),
        ] {
            let mut random = DotNetRandom::new(seed);
            random.internal_sample();
            random.internal_sample();
            assert_eq!(first, random.next_double());
            assert_eq!(below_300, random.next_below(300));
            assert_eq!(below_40, random.next_below(40));
            assert_eq!(second, random.next_double());
        }
    }
}
