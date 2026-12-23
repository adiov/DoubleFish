//! The device must give the same words as the scalar transliteration of the CUDA kernels.
//! Without a GPU the tests print a note and pass.

use doublefish_gpu::{reference, DpxProjector, DpxSample, GpuContext, MapSample, Packing444, RgbProjector};

/// xorshift64*: any fixed sequence will do, the two sides see the same data.
struct Sequence(u64);

impl Sequence {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    fn below(&mut self, limit: u64) -> u64 {
        self.next() % limit
    }
}

struct Case {
    source: Vec<u16>,
    map: Vec<MapSample>,
    weights: Vec<f32>,
}

/// Catmull-Rom-like weights for 256 phases; the real kernel's table comes from doublefish-core.
fn phase_weights() -> Vec<f32> {
    let mut weights = Vec::with_capacity(4 * 256);
    for phase in 0..256 {
        let t = phase as f32 / 256.0;
        let a = -0.5f32;
        let outer = |x: f32| ((a * x - 5.0 * a) * x + 8.0 * a) * x - 4.0 * a;
        let inner = |x: f32| ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0;
        weights.extend_from_slice(&[outer(1.0 + t), inner(t), inner(1.0 - t), outer(2.0 - t)]);
    }
    weights
}

fn case(width: usize, height: usize, out_pixels: usize, seed: u64) -> Case {
    let mut random = Sequence(seed);
    let source: Vec<u16> = (0..3 * width * height)
        .map(|index| match random.below(16) {
            0 => 0,
            1 => 65535,
            // A smooth part too, so that sums near x.5 occur.
            2..=5 => ((index * 37) % 65536) as u16,
            _ => random.below(65536) as u16,
        })
        .collect();
    let map = (0..out_pixels)
        .map(|_| MapSample {
            // Beyond every edge on purpose: the kernel clamps the taps.
            column: random.below(width as u64 + 12) as i16 - 6,
            row: random.below(height as u64 + 12) as i16 - 6,
            phase_x: random.below(256) as u8,
            phase_y: random.below(256) as u8,
            opacity: match random.below(8) {
                0 => 0,
                1 | 2 => random.below(65536) as u16,
                _ => 65535,
            },
        })
        .collect();
    Case { source, map, weights: phase_weights() }
}

fn context() -> Option<GpuContext> {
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

fn differing(a: &[u16], b: &[u16]) -> usize {
    let plane = a.len() / 3;
    for (index, (x, y)) in a.iter().zip(b).enumerate().filter(|(_, (x, y))| x != y).take(8) {
        println!("  word {index} (plane {}, pixel {}): expected {x}, device {y}", index / plane, index % plane);
    }
    a.iter().zip(b).filter(|(x, y)| x != y).count()
}

// Full-range BT.709 to 10 bits, 2^30-scaled, the offsets with the rounding half: the shape of YuvCode's
// matrices (the real values come from doublefish-core).
fn bt709_matrix() -> [i64; 12] {
    let scale = (1u64 << 30) as f64;
    let (kr, kg, kb) = (0.2126f64, 0.7152f64, 0.0722f64);
    let luma = 1023.0 / 65535.0;
    let chroma = 1023.0 / 65535.0;
    let half = 1i64 << 29;
    let q = |v: f64| (v * scale).round() as i64;
    [
        q(kr * luma), q(kg * luma), q(kb * luma), half,
        q(-kr / (2.0 * (1.0 - kb)) * chroma), q(-kg / (2.0 * (1.0 - kb)) * chroma), q(0.5 * chroma), (512i64 << 30) + half,
        q(0.5 * chroma), q(-kg / (2.0 * (1.0 - kr)) * chroma), q(-kb / (2.0 * (1.0 - kr)) * chroma), (512i64 << 30) + half,
    ]
}

#[test]
fn project_equals_the_reference() {
    let Some(context) = context() else { return };
    for (width, height, out_pixels, seed) in [(64, 48, 1000, 1), (253, 131, 4097, 2), (1920, 1080, 600_000, 3)] {
        let case = case(width, height, out_pixels, seed);
        let matrix = bt709_matrix();
        let mut projector =
            RgbProjector::new(&context, width, height, case.source.len(), &case.map, &case.weights, &matrix).unwrap();
        let expected = reference::project(&case.source, &case.map, &case.weights, width, height);
        let mut actual = vec![0u16; expected.len()];
        projector.project(&case.source, &mut actual).unwrap();
        assert_eq!(differing(&expected, &actual), 0, "{width} x {height}, {out_pixels} pixels");
    }
}

#[test]
fn project_yuv_integer_matrix_equals_the_reference() {
    let Some(context) = context() else { return };
    let matrix = bt709_matrix();
    for (packed, pixels) in [(false, 50_001), (true, 50_001), (false, 50_000), (true, 50_000)] {
        let case = case(320, 200, pixels, 4 + packed as u64);
        let mut projector =
            RgbProjector::new(&context, 320, 200, case.source.len(), &case.map, &case.weights, &matrix).unwrap();
        let expected =
            reference::project_yuv(&case.source, &case.map, &case.weights, &matrix, 320, 200, packed, None);
        let mut actual = vec![0u16; expected.len()];
        projector.project_yuv(&case.source, packed, None, &mut actual).unwrap();
        assert_eq!(differing(&expected, &actual), 0, "packed = {packed}, pixels = {pixels}");
    }
}

#[test]
fn project_yuv_float_packing_equals_the_reference() {
    let Some(context) = context() else { return };
    let matrix = bt709_matrix();
    for (coefficients, full_range) in [(1, true), (1, false), (9, true), (9, false)] {
        let packing = Packing444 { matrix_coefficients: coefficients, full_range };
        let case = case(320, 200, 50_000, 10 + coefficients as u64);
        let mut projector =
            RgbProjector::new(&context, 320, 200, case.source.len(), &case.map, &case.weights, &matrix).unwrap();
        let expected =
            reference::project_yuv(&case.source, &case.map, &case.weights, &matrix, 320, 200, true, Some(packing));
        let mut actual = vec![0u16; expected.len()];
        projector.project_yuv(&case.source, true, Some(packing), &mut actual).unwrap();
        // The CUDA kernel asks for fused multiply-adds (`__fmaf_rn`) and correctly rounded divisions. The
        // device's own `fma` and `/` do not promise either (an earlier version of the kernel was one 10-bit
        // code off in one word of about 150,000 on an RTX 5080 with Vulkan), so project.wgsl builds both
        // from exact pieces (`fused`, `divide`), and the words are equal.
        assert_eq!(differing(&expected, &actual), 0, "matrix {coefficients}, full range {full_range}");
    }
}

/// Gains over the whole range a clip can have, on codes up to the limit, and one projector whose gains change.
#[test]
fn project_yuv_with_matched_eyes_equals_the_reference() {
    let Some(context) = context() else { return };
    let matrix = bt709_matrix();
    let packings = [None, Some(Packing444 { matrix_coefficients: 1, full_range: false }), Some(Packing444 { matrix_coefficients: 9, full_range: true })];
    let case = case(320, 200, 50_000, 31);
    let mut projector =
        RgbProjector::new(&context, 320, 200, case.source.len(), &case.map, &case.weights, &matrix).unwrap();
    for gains in [[1.0, 1.0, 1.0], [1.0 / 1.5, 1.0, 0.98], [1.5, 1.0123457, 1.25], [0.999_999_94, 0.8, 1.02]] {
        projector.set_eye_match(gains, 400);
        for (packed, packing) in packings.iter().flat_map(|&packing| [(false, packing), (true, packing)]) {
            let expected = reference::project_matched_yuv(
                &case.source, &case.map, &case.weights, &matrix, 320, 200, packed, packing, Some((gains, 400)),
            );
            let mut actual = vec![0u16; expected.len()];
            projector.project_yuv(&case.source, packed, packing, &mut actual).unwrap();
            assert_eq!(differing(&expected, &actual), 0, "gains {gains:?}, packed = {packed}, {packing:?}");
        }
    }
}

#[test]
fn a_new_map_replaces_the_old_one() {
    let Some(context) = context() else { return };
    let first = case(100, 80, 5000, 20);
    let second = case(100, 80, 5000, 21);
    let matrix = bt709_matrix();
    let mut projector =
        RgbProjector::new(&context, 100, 80, first.source.len(), &first.map, &first.weights, &matrix).unwrap();
    projector.set_map(&second.map).unwrap();
    let expected = reference::project(&first.source, &second.map, &first.weights, 100, 80);
    let mut actual = vec![0u16; expected.len()];
    projector.project(&first.source, &mut actual).unwrap();
    assert_eq!(differing(&expected, &actual), 0);
}

#[test]
fn project_packed_rgb24_equals_the_reference() {
    let Some(context) = context() else { return };
    // Pixel counts with every remainder of four: the kernel writes four pixels per invocation.
    for (width, height, out_pixels, seed) in
        [(64, 48, 1000, 30), (253, 131, 4097, 31), (9, 5, 1, 32), (40, 30, 1002, 33), (1920, 1080, 600_003, 34)]
    {
        let case = case(width, height, out_pixels, seed);
        let matrix = bt709_matrix();
        let mut projector =
            RgbProjector::new(&context, width, height, case.source.len(), &case.map, &case.weights, &matrix).unwrap();
        let expected = reference::project_packed_rgb24(&case.source, &case.map, &case.weights, width, height);
        let mut actual = vec![0u8; expected.len()];
        projector.project_packed_rgb24(&case.source, &mut actual).unwrap();
        let count = expected.iter().zip(&actual).filter(|(x, y)| x != y).count();
        for (index, (x, y)) in expected.iter().zip(&actual).enumerate().filter(|(_, (x, y))| x != y).take(8) {
            println!("  byte {index} (pixel {}): expected {x}, device {y}", index / 3);
        }
        assert_eq!(count, 0, "{width} x {height}, {out_pixels} pixels");
    }
}

fn dpx_map(width: usize, height: usize, out_pixels: usize, random: &mut Sequence) -> Vec<DpxSample> {
    let coordinate = |length: usize, random: &mut Sequence| {
        let whole = random.below(length as u64 + 12) as f32 - 6.0;
        match random.below(8) {
            // On a sample, between two samples, and anywhere.
            0 => whole,
            1 => whole + 0.5,
            _ => whole + random.below(1 << 20) as f32 / (1u32 << 20) as f32,
        }
    };
    (0..out_pixels)
        .map(|_| DpxSample {
            x: coordinate(width, random),
            y: coordinate(height, random),
            opacity: match random.below(8) {
                0 => 0.0,
                1 => -0.25,
                2 | 3 => random.below(1 << 16) as f32 / 65536.0,
                _ => 1.0,
            },
        })
        .collect()
}

#[test]
fn project_dpx_rgb16_equals_the_reference() {
    let Some(context) = context() else { return };
    for (width, height, out_pixels, seed) in [(64, 48, 1000, 40), (253, 131, 4097, 41), (4, 1, 333, 42), (1920, 1080, 600_001, 43)] {
        let mut random = Sequence(seed);
        let source = case(width, height, 1, seed).source;
        let map = dpx_map(width, height, out_pixels, &mut random);
        let mut projector = DpxProjector::new(&context, width, height, &map).unwrap();
        let expected = reference::project_dpx_rgb16(&source, &map, width, height);
        let mut actual = vec![0u16; expected.len()];
        projector.project(&source, &mut actual).unwrap();
        assert_eq!(differing(&expected, &actual), 0, "{width} x {height}, {out_pixels} pixels");

        // A moving map replaces the first one.
        let moved = dpx_map(width, height, out_pixels, &mut random);
        projector.set_map(&moved).unwrap();
        let expected = reference::project_dpx_rgb16(&source, &moved, width, height);
        projector.project(&source, &mut actual).unwrap();
        assert_eq!(differing(&expected, &actual), 0, "{width} x {height}, {out_pixels} pixels, second map");
    }
}

#[test]
fn project_yuv444p10_equals_the_reference() {
    let Some(context) = context() else { return };
    let mut cases = 0;
    for (width, height, out_pixels, seed) in [(64, 48, 1000, 50), (253, 131, 4097, 51), (4, 1, 333, 52), (1920, 1080, 600_000, 53)] {
        for (coefficients, full_range) in [(1, true), (1, false), (9, true), (9, false)] {
            // The large frame once: the kernel does not depend on the packing before its last step.
            if out_pixels > 100_000 && (coefficients, full_range) != (1, false) {
                continue;
            }
            let packing = Packing444 { matrix_coefficients: coefficients, full_range };
            let mut random = Sequence(seed);
            let source = case(width, height, 1, seed).source;
            let map = dpx_map(width, height, out_pixels, &mut random);
            let mut projector = DpxProjector::new(&context, width, height, &map).unwrap().with_packing(packing);
            let expected = reference::project_yuv444p10(&source, &map, width, height, packing);
            let mut actual = vec![0u16; expected.len()];
            projector.project(&source, &mut actual).unwrap();
            assert_eq!(
                differing(&expected, &actual),
                0,
                "{width} x {height}, {out_pixels} pixels, matrix {coefficients}, full range {full_range}"
            );
            cases += expected.len();
        }
    }
    println!("project_yuv444p10: {cases} words compared, 0 differing");
}