//! Checks of `crate::dotnet` against values printed by a C# program on .NET 10 (not ports of xUnit tests).

use crate::dotnet::{cmath, format_fixed, format_general, format_r, intro_sort_by};

#[test]
fn number_formats_match_dotnet() {
    // value, "R", "F2", "F0", "F5", "G4", "F1"
    let rows: [(f64, &str, &str, &str, &str, &str, &str); 14] = [
        (0.125, "0.125", "0.12", "0", "0.12500", "0.125", "0.1"),
        (2.5, "2.5", "2.50", "2", "2.50000", "2.5", "2.5"),
        (0.15, "0.15", "0.15", "0", "0.15000", "0.15", "0.1"),
        (1.005, "1.005", "1.00", "1", "1.00500", "1.005", "1.0"),
        (
            -0.125, "-0.125", "-0.12", "-0", "-0.12500", "-0.125", "-0.1",
        ),
        (1e-5, "1E-05", "0.00", "0", "0.00001", "1E-05", "0.0"),
        (0.0001, "0.0001", "0.00", "0", "0.00010", "0.0001", "0.0"),
        (
            123456789012345.0,
            "123456789012345",
            "123456789012345.00",
            "123456789012345",
            "123456789012345.00000",
            "1.235E+14",
            "123456789012345.0",
        ),
        (
            1e15,
            "1E+15",
            "1000000000000000.00",
            "1000000000000000",
            "1000000000000000.00000",
            "1E+15",
            "1000000000000000.0",
        ),
        (
            1.5e20,
            "1.5E+20",
            "150000000000000000000.00",
            "150000000000000000000",
            "150000000000000000000.00000",
            "1.5E+20",
            "150000000000000000000.0",
        ),
        (-0.0, "-0", "-0.00", "-0", "-0.00000", "-0", "-0.0"),
        (
            0.1 + 0.2,
            "0.30000000000000004",
            "0.30",
            "0",
            "0.30000",
            "0.3",
            "0.3",
        ),
        (3.5, "3.5", "3.50", "4", "3.50000", "3.5", "3.5"),
        (
            12345.678,
            "12345.678",
            "12345.68",
            "12346",
            "12345.67800",
            "1.235E+04",
            "12345.7",
        ),
    ];
    for (value, r, f2, f0, f5, g4, f1) in rows {
        assert_eq!(r, format_r(value));
        assert_eq!(f2, format_fixed(value, 2));
        assert_eq!(f0, format_fixed(value, 0));
        assert_eq!(f5, format_fixed(value, 5));
        assert_eq!(g4, format_general(value, 4));
        assert_eq!(f1, format_fixed(value, 1));
    }

    let general: [(f64, &str); 10] = [
        (0.000123456, "0.0001235"),
        (123456.0, "1.235E+05"),
        (1234.5, "1234"),
        (0.5, "0.5"),
        (1e-10, "1E-10"),
        (99995.0, "1E+05"),
        (0.00001234, "1.234E-05"),
        (f64::NAN, "NaN"),
        (12.0, "12"),
        (0.0, "0"),
    ];
    for (value, expected) in general {
        assert_eq!(expected, format_general(value, 4));
    }

    assert_eq!("1.2", format_general(1.25, 2));
    assert_eq!("1.4", format_general(1.35, 2));
    assert_eq!("1E-07", format_r(1e-7));
}

/// Not an assertion of equality: prints where the C runtime functions of this build differ from the ones .NET
/// used on Windows x64 (PORTING.md expects last-bit differences here).
#[test]
fn c_runtime_functions_against_dotnet() {
    let rows: [(&str, f64, f64); 7] = [
        ("sin(1.0)", cmath::sin(1.0), 0.8414709848078965),
        ("cos(2.5)", cmath::cos(2.5), -0.8011436155469337),
        ("exp(-1.3)", cmath::exp(-1.3), 0.2725317930340126),
        ("acos(0.3)", cmath::acos(0.3), 1.2661036727794992),
        (
            "atan2(0.3, -0.9)",
            cmath::atan2(0.3, -0.9),
            2.819842099193151,
        ),
        ("ln(0.37)", cmath::ln(0.37), -0.9942522733438669),
        ("asin(0.77)", cmath::asin(0.77), 0.8788411516685797),
    ];
    for (name, ours, dotnet) in rows {
        let ulps = (ours.to_bits() as i64 - dotnet.to_bits() as i64).abs();
        println!("{name}: {ours:?} (.NET {dotnet:?}, {ulps} ulp)");
        assert!(ulps <= 1, "{name}");
    }

    let log = cmath::ln_f32(3.7);
    println!("logf(3.7): {log:?} (.NET 1.3083328)");
    assert!((log.to_bits() as i64 - 1.3083328f32.to_bits() as i64).abs() <= 1);
}

#[test]
fn intro_sort_sorts_and_keeps_every_element() {
    let mut state = 12345u32;
    for length in [0usize, 1, 2, 3, 5, 16, 17, 40, 1000, 5000] {
        let mut keys: Vec<(u32, usize)> = (0..length)
            .map(|i| {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                ((state >> 24) % 7, i)
            })
            .collect();
        intro_sort_by(&mut keys, &|a: &(u32, usize), b: &(u32, usize)| {
            a.0.cmp(&b.0)
        });
        assert!(keys.windows(2).all(|w| w[0].0 <= w[1].0));
        let mut seen: Vec<usize> = keys.iter().map(|k| k.1).collect();
        seen.sort_unstable();
        assert!(seen.iter().copied().eq(0..length));
    }
}

/// Prints how often std's math functions differ from the ones `cmath` uses (the .NET ones on Windows).
#[test]
fn std_functions_against_cmath() {
    println!(
        "cmath uses the .NET runtime functions: {}",
        cmath::uses_dotnet_runtime_functions()
    );
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    let mut uniform = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 11) as f64 / 9007199254740992.0
    };
    let mut differ = [0usize; 8];
    const SAMPLES: usize = 200_000;
    for _ in 0..SAMPLES {
        let (a, b) = (uniform(), uniform());
        let angle = (a - 0.5) * 8.0;
        differ[0] += usize::from(angle.sin() != cmath::sin(angle));
        differ[1] += usize::from(angle.cos() != cmath::cos(angle));
        differ[2] += usize::from((2.0 * a - 1.0).asin() != cmath::asin(2.0 * a - 1.0));
        differ[3] += usize::from((2.0 * a - 1.0).acos() != cmath::acos(2.0 * a - 1.0));
        differ[4] += usize::from((a - 0.5).atan2(b - 0.5) != cmath::atan2(a - 0.5, b - 0.5));
        differ[5] += usize::from((-10.0 * a).exp() != cmath::exp(-10.0 * a));
        differ[6] += usize::from((a + 1e-9).ln() != cmath::ln(a + 1e-9));
        let f = (a * 1e6 + 1e-3) as f32;
        differ[7] += usize::from(f.ln() != cmath::ln_f32(f));
    }

    for (name, count) in [
        "sin", "cos", "asin", "acos", "atan2", "exp", "ln", "ln (f32)",
    ]
    .iter()
    .zip(differ)
    {
        println!("{name}: std differs from cmath for {count} of {SAMPLES} arguments");
    }
}

/// `Array.Sort(T[], Comparison<T>)` is not stable; the order it leaves equal keys in was printed by .NET 10 for
/// these inputs (as an FNV-1a hash over the original indices in sorted order).
#[test]
fn intro_sort_leaves_equal_keys_in_the_order_of_dotnet() {
    let expected: [(usize, u32); 9] = [
        (2, 0xEB741D64),
        (3, 0x57CF393E),
        (5, 0xDF2118C5),
        (16, 0xC4E6DE93),
        (17, 0xDE486B0B),
        (40, 0x04771C25),
        (1000, 0x39B668FB),
        (5000, 0xE10E8331),
        (70000, 0x832799F3),
    ];
    let mut state = 12345u32;
    for (length, hash) in expected {
        let mut keys: Vec<(u32, u32)> = (0..length as u32)
            .map(|i| {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                ((state >> 24) % (if length > 6000 { 1000 } else { 7 }), i)
            })
            .collect();
        intro_sort_by(&mut keys, &|a: &(u32, u32), b: &(u32, u32)| a.0.cmp(&b.0));
        let mut h = 0x811C_9DC5u32;
        for key in &keys {
            h ^= key.1;
            h = h.wrapping_mul(0x0100_0193);
        }

        assert_eq!(hash, h, "length {length}");
    }
}
