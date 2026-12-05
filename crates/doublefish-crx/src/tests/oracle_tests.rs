//! Not a port of a C# test file: checks of this port against output of the C# module itself.
//!
//! The expected hashes below (64-bit FNV-1a of the file bytes; of the text with plain line feeds
//! for the two text files) were computed from files that a small C# program wrote with the
//! original `DoubleFish.Crx.dll` (the linearisation table, two Canon Log 2 tables, previews of a
//! synthetic mosaic using identity body trim, values of the seeded `System.Random`, bit patterns of doubles). When those files
//! are supplied in `CRX_TEST_TABLES`, the tests also compare
//! every value and name the first difference.
//!
//! The floating-point values depend on `ln`, `exp` and `pow` of the platform's C library. They were
//! measured equal on Windows x64 (.NET 10 against this crate built for x86_64-pc-windows-gnu). On
//! another platform a table entry may differ by one count where a result lies on a rounding
//! boundary; PORTING.md allows a 1-ulp tolerance there, and a failure of these tests on such a
//! platform is to be judged by that rule, not as a decoder defect.

use super::dotnet_random::DotnetRandom;
use crate::internal::cpu;
use crate::internal::entropy_decoder::decode_qp_table;
use crate::internal::wavelet;
use crate::*;

fn fnv(bytes: &[u8]) -> u64 {
    let mut h = 1469598103934665603u64;
    for &b in bytes {
        h = (h ^ b as u64).wrapping_mul(1099511628211);
    }
    h
}

fn le_bytes(values: &[u16]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn oracle_file(name: &str) -> Option<Vec<u8>> {
    let folder = super::clip::configured_path("CRX_TEST_TABLES")?;
    Some(std::fs::read(folder.join(name)).unwrap_or_else(|e| panic!("CRX_TEST_TABLES: cannot read {name}: {e}")))
}

/// Compares with the C# file when it is there, and with the hash of that file always.
fn assert_matches_oracle(name: &str, actual: &[u8], expected_hash: u64) {
    if let Some(expected) = oracle_file(name) {
        assert_eq!(expected.len(), actual.len(), "{name}: length");
        if let Some(at) = (0..actual.len()).find(|&i| expected[i] != actual[i]) {
            panic!(
                "{name}: first difference at byte {at}: C# {}, Rust {}",
                expected[at], actual[at]
            );
        }
    }
    assert_eq!(
        expected_hash,
        fnv(actual),
        "{name}: hash {:#018X}",
        fnv(actual)
    );
}

#[test]
fn linearisation_table_equals_the_csharp_table() {
    let table = CrxLinearization::default_table();
    assert_matches_oracle(
        "linearization.raw16",
        &le_bytes(table.table()),
        HASH_LINEARIZATION,
    );
}

#[test]
fn canon_log2_tables_equal_the_csharp_tables() {
    assert_matches_oracle(
        "canonlog2-36.raw16",
        &le_bytes(&CrxPreview::build_canon_log2_table(36)),
        HASH_CANON_LOG2_36,
    );
    assert_matches_oracle(
        "canonlog2-24.raw16",
        &le_bytes(&CrxPreview::build_canon_log2_table(24)),
        HASH_CANON_LOG2_24,
    );
}

#[test]
fn previews_of_a_synthetic_mosaic_equal_the_csharp_previews() {
    const W: i32 = 64;
    const H: i32 = 48;
    let mosaic: Vec<u16> = (0..(W * H) as u32)
        .map(|i| (i.wrapping_mul(2654435761) >> 20) as u16)
        .collect();
    let mut n = 0;
    for layout in [
        CrxCfaLayout::Rggb,
        CrxCfaLayout::Grbg,
        CrxCfaLayout::Gbrg,
        CrxCfaLayout::Bggr,
    ] {
        for gain in [1.0, 1.37] {
            let mut rgb = vec![0u16; (3 * (W / 2) * (H / 2)) as usize];
            CrxPreview::new(&CrxPreviewOptions {
                gain,
                ..Default::default()
            })
            .unwrap()
            .develop(&mosaic, W, H, layout, None, &mut rgb)
            .unwrap();
            assert_matches_oracle(
                &format!("preview-{n}.raw16"),
                &le_bytes(&rgb),
                HASH_PREVIEWS[n],
            );
            n += 1;
        }
    }
    let mut window = vec![0u16; 3 * 10 * 8];
    CrxPreview::new(&CrxPreviewOptions::default())
        .unwrap()
        .develop(
            &mosaic,
            W,
            H,
            CrxCfaLayout::Rggb,
            Some(CrxRect::new(6, 4, 20, 16)),
            &mut window,
        )
        .unwrap();
    assert_matches_oracle(
        "preview-window.raw16",
        &le_bytes(&window),
        HASH_PREVIEW_WINDOW,
    );
}

#[test]
fn seeded_generator_equals_system_random() {
    let mut text = String::new();
    for seed in [1, 7, 1234, 20261121] {
        let mut r = DotnetRandom::new(seed);
        let mut parts: Vec<String> = Vec::new();
        for _ in 0..40 {
            parts.push(r.next(256).to_string());
        }
        for _ in 0..40 {
            parts.push(r.next_range(-3000, 3000).to_string());
        }
        for _ in 0..20 {
            parts.push(r.next_range(872, 5000000).to_string());
        }
        text.push_str(&format!("{seed}:{}\n", parts.join(",")));
    }
    let expected = oracle_file("random.txt").map(|bytes| normalise(&bytes));
    if let Some(expected) = &expected {
        assert_eq!(expected, &text);
    }
    assert_eq!(
        HASH_RANDOM,
        fnv(text.as_bytes()),
        "hash {:#018X}",
        fnv(text.as_bytes())
    );
}

#[test]
fn doubles_equal_the_csharp_bit_patterns() {
    let mut text = String::new();
    for v in CrxPreview::default_camera_to_cinema_gamut() {
        text.push_str(&format!("{:016X}\n", v.to_bits()));
    }
    for x in [0.0, 0.18, 1.0, 15.999, -0.02] {
        text.push_str(&format!("{:016X}\n", CrxPreview::canon_log2(x).to_bits()));
    }
    for index in [0, 12, 36] {
        text.push_str(&format!(
            "{:016X}\n",
            CrxPreview::scene_value(16383.0, index).to_bits()
        ));
    }
    let expected = oracle_file("doubles.txt").map(|bytes| normalise(&bytes));
    if let Some(expected) = &expected {
        assert_eq!(expected, &text);
    }
    assert_eq!(
        HASH_DOUBLES,
        fnv(text.as_bytes()),
        "hash {:#018X}",
        fnv(text.as_bytes())
    );
}

/// Text of a C# file without the byte order mark and with plain line feeds.
fn normalise(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes)
        .trim_start_matches('\u{FEFF}')
        .replace("\r\n", "\n")
}

const HASH_LINEARIZATION: u64 = 0xD7B4D138A8AA7D25;
const HASH_CANON_LOG2_36: u64 = 0xC585A4F67E99F266;
const HASH_CANON_LOG2_24: u64 = 0x3918EB51DFA2F915;
const HASH_PREVIEWS: [u64; 8] = [
    0x7FF0D4BC7B7B60F6,
    0x2A9E7EC8CA05C048,
    0x917CCF6C8B554142,
    0xA001F16E08CD81E9,
    0x5614ACBF5901C775,
    0x84972D4E540EE08C,
    0x8381A77F111A95D7,
    0x24060EBB5B813058,
];
const HASH_PREVIEW_WINDOW: u64 = 0xAD931908B58EDB2C;
const HASH_RANDOM: u64 = 0x258933A49DD4AE32;
const HASH_DOUBLES: u64 = 0x7E8D21ED418327D5;

// ---- the two builds of the hot loops (see `internal::cpu`) ----------------------------------------

/// Serialises the tests that switch the fast builds off and on.
static BUILD_SWITCH: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Runs `body` with the baseline builds and again with the fast builds (where the processor has them).
pub(crate) fn with_both_builds<T: PartialEq + std::fmt::Debug>(mut body: impl FnMut() -> T) -> T {
    let _guard = BUILD_SWITCH
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    cpu::set_fast_path_enabled(false);
    let baseline = body();
    cpu::set_fast_path_enabled(true);
    let fast = body();
    assert!(
        baseline == fast,
        "the baseline build and the fast build of a loop disagree"
    );
    fast
}

#[test]
fn both_builds_of_the_kernels_agree() {
    let mut random = DotnetRandom::new(4711);
    for width in [1usize, 2, 3, 15, 16, 17, 64, 257, 1028] {
        let n_low = width.div_ceil(2);
        let n_high = width / 2;
        let mut line =
            |n: usize| -> Vec<i32> { (0..n).map(|_| random.next_range(-40000, 40000)).collect() };
        let (low, high) = (line(n_low), line(n_high + 2));
        let (a, b, c, d) = (line(width), line(width), line(width), line(width));
        with_both_builds(|| {
            let mut out = vec![0i32; 6 * width];
            let mut tmp = vec![0i32; n_low + 1];
            let (h, rest) = out.split_at_mut(width);
            let (first, rest) = rest.split_at_mut(width);
            let (even, rest) = rest.split_at_mut(width);
            let (odd, rest) = rest.split_at_mut(width);
            let (even2, odd2) = rest.split_at_mut(width);
            wavelet::horizontal_inverse(&low, &high, h, width, &mut tmp);
            wavelet::vertical_first(&a, &b, first, width);
            wavelet::vertical_step(&a, &b, &c, &d, even, odd, width);
            wavelet::vertical_last_odd(&a, &b, &d, even2, odd2, width);
            let mut last = vec![0i32; width];
            wavelet::vertical_last_even(&a, &b, &mut last, width);
            let mut narrow = vec![0i16; width];
            wavelet::narrow(&a, &mut narrow, width);
            (out, last, narrow)
        });
    }

    // The quantiser table decoder on pseudo-random bytes: the same table or the same failure.
    let mut stream = vec![0u8; 4096 + 64];
    for byte in stream[..4096].iter_mut() {
        *byte = (random.next(256) | 0x40) as u8;
    }
    let _ = with_both_builds(|| {
        let mut lines = vec![0i32; 2 * (64 + 2)];
        let mut table = vec![0i32; 64 * 40];
        let outcome = decode_qp_table(
            &stream,
            4096,
            64,
            40,
            &mut lines,
            &mut table,
            &CancellationToken::none(),
        );
        (outcome, table)
    });
}
