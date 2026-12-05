//! `System.Random` with a seed, as the C# tests use it: the legacy seeded algorithm of .NET
//! (`Random.Net5CompatSeedImpl` / `CompatPrng`, Knuth's subtractive generator). The expected values of the
//! ported tests depend on its exact sequence, so it is implemented here instead of substituting another
//! generator. Checked against .NET 10 by `matches_dotnet` below (values printed by a C# program).

pub(crate) struct DotNetRandom {
    seed_array: [i32; 56],
    inext: usize,
    inextp: usize,
}

impl DotNetRandom {
    /// `new Random(seed)`.
    pub fn new(seed: i32) -> DotNetRandom {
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
    pub fn next(&mut self) -> i32 {
        self.internal_sample()
    }

    /// `Random.NextDouble()`.
    pub fn next_double(&mut self) -> f64 {
        self.internal_sample() as f64 * (1.0 / i32::MAX as f64)
    }

    /// `Random.Next(maxValue)`.
    pub fn next_below(&mut self, max_value: i32) -> i32 {
        (self.next_double() * max_value as f64) as i32
    }

    /// `Random.Next(minValue, maxValue)` for ranges that fit an `int` (all the tests use).
    pub fn next_between(&mut self, min_value: i32, max_value: i32) -> i32 {
        let range = max_value as i64 - min_value as i64;
        assert!(range <= i32::MAX as i64, "large ranges are not ported");
        (self.next_double() * range as f64) as i32 + min_value
    }

    /// `Random.NextBytes(buffer)`.
    pub fn next_bytes(&mut self, buffer: &mut [u8]) {
        for byte in buffer.iter_mut() {
            *byte = self.internal_sample() as u8;
        }
    }
}

#[test]
fn matches_dotnet() {
    // new Random(seed): Next(), Next(), NextDouble(), Next(300), Next(40), NextDouble(), NextBytes(6), Next(-5, 17)
    // printed by .NET 10.
    #[allow(clippy::type_complexity)]
    let expected: [(i32, i32, i32, f64, i32, i32, f64, [u8; 6], i32); 5] = [
        (
            4,
            1752227528,
            2128155929,
            0.5639746513049931,
            123,
            0,
            0.05447602134872043,
            [226, 6, 74, 8, 204, 152],
            3,
        ),
        (
            1,
            534011718,
            237820880,
            0.46701067987224587,
            231,
            26,
            0.43278260130099144,
            [228, 163, 149, 207, 255, 70],
            2,
        ),
        (
            0,
            1559595546,
            1755192844,
            0.7680226893946634,
            167,
            8,
            0.5588847946184151,
            [228, 216, 173, 103, 101, 213],
            8,
        ),
        (
            -7,
            822959691,
            1871007331,
            0.6609386227377405,
            15,
            14,
            0.6761694413964494,
            [225, 104, 255, 65, 153, 234],
            4,
        ),
        (
            i32::MIN,
            1559595546,
            1755192844,
            0.7680226921886312,
            167,
            8,
            0.5588847936870925,
            [228, 216, 173, 91, 101, 213],
            8,
        ),
    ];
    for (seed, a, b, c, d, e, f, bytes, g) in expected {
        let mut random = DotNetRandom::new(seed);
        assert_eq!(a, random.next());
        assert_eq!(b, random.next());
        assert_eq!(c, random.next_double());
        assert_eq!(d, random.next_below(300));
        assert_eq!(e, random.next_below(40));
        assert_eq!(f, random.next_double());
        let mut buffer = [0u8; 6];
        random.next_bytes(&mut buffer);
        assert_eq!(bytes, buffer);
        assert_eq!(g, random.next_between(-5, 17));
    }
}
