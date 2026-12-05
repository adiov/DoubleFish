//! The device's .cube stage must give the same words as the scalar transliteration of ApplyCube.cu, once
//! the pixel pairs it names have been computed on the processor. Without a GPU the tests print a note and pass.

mod common;

use common::{context, differing, Sequence};
use doublefish_gpu::{reference, CubeLutStage};

/// A table of values between -0.25 and 1.25: smooth along each axis with noise on top, so that the
/// interpolation is exercised and both clamps are reached.
fn table(size: usize, random: &mut Sequence) -> Vec<f64> {
    let mut values = Vec::with_capacity(3 * size * size * size);
    for blue in 0..size {
        for green in 0..size {
            for red in 0..size {
                let at = |index: usize| index as f64 / (size - 1) as f64;
                let noise = |random: &mut Sequence| random.below(1 << 30) as f64 / (1u64 << 30) as f64 * 0.2 - 0.1;
                values.push(-0.25 + 1.5 * at(red) + noise(random));
                values.push((1.3 * at(green) * at(green) - 0.1 * at(blue) + noise(random)).clamp(-0.25, 1.25));
                values.push(1.25 - 1.5 * at(blue) * at(red) + 0.5 * noise(random));
            }
        }
    }
    values
}

#[test]
fn apply_cube_equals_the_reference() {
    let Some(context) = context() else { return };
    let (mut compared, mut patched, mut undecided) = (0, 0, 0);
    for (size, pixels, domain_max, seed) in [
        (2, 1, [1.0, 1.0, 1.0], 60),
        (17, 4097, [1.0, 1.0, 1.0], 61),
        (33, 500_001, [1.0, 0.75, 2.0], 62),
        (33, 8_000_000, [1.0, 1.0, 1.0], 63),
        (65, 8_000_000, [1.0, 1.0, 1.0], 64),
    ] {
        let name = format!("{size} points, {pixels} pixels");
        let mut random = Sequence(seed);
        let table = table(size, &mut random);
        let (cells, weights) = reference::cube_axis(size, domain_max);
        let source = random.codes(3 * pixels, 65536);
        let expected = reference::apply_cube(&source, &table, domain_max, size);

        let mut stage = CubeLutStage::new(&context, size, &table, &cells, &weights, pixels).unwrap();
        let flagged = stage.apply_words(&source).unwrap().to_vec();
        let samples: Vec<u16> = flagged
            .iter()
            .flat_map(|pair| {
                let first = reference::apply_cube_pixel([pair.source[0], pair.source[1], pair.source[2]], &table, &cells, &weights, size);
                let second = reference::apply_cube_pixel([pair.source[3], pair.source[4], pair.source[5]], &table, &cells, &weights, size);
                [first, second].concat()
            })
            .collect();
        stage.patch(&samples).unwrap();
        let mut actual = vec![0u16; expected.len()];
        stage.read_frame(&mut actual).unwrap();
        assert_eq!(differing(&name, &expected, &actual), 0, "{name}");
        compared += expected.len();
        patched += flagged.len();

        // How far the kernel is from the processor: without a margin nothing is left to the processor, and
        // the words that differ are those whose value lay closer to a rounding step than the kernel's error.
        stage.set_margin(0.0);
        assert!(stage.apply_words(&source).unwrap().is_empty());
        stage.read_frame(&mut actual).unwrap();
        undecided += expected.iter().zip(&actual).filter(|(x, y)| x != y).count();
    }
    println!(
        "apply_cube: {compared} words compared, 0 differing, {patched} pixel pairs decided by the processor; \
         without a margin {undecided} words differ"
    );
}