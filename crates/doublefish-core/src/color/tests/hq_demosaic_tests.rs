//! Port of tests/DoubleFish.Core.Tests/Color/HqDemosaicTests.cs.

use sha2::{Digest, Sha256};

use crate::color::{hq_chroma_median, hq_color_differences, hq_green_interpolation, hq_sharpness};

#[test]
fn signed_detail_keeps_unity_shadow_gain_at_zero_clipping_range() {
    let detail = hq_sharpness::Composite::new(1.0, 0);

    assert_eq!(100, detail.apply(300, -100));
    assert_eq!(500, detail.apply(300, 100));
    assert_eq!(300, detail.apply(300, 0));
}

#[test]
fn detail_uses_the_selected_exposure_rounding_order() {
    for (round_before_exposure, centre, above) in [(false, 92_i16, -8_i16), (true, 75, -6)] {
        const WIDTH: usize = 11;
        let mut luma = vec![603_u16; WIDTH * WIDTH];
        let mut detail = vec![0_i16; luma.len()];
        luma[5 * WIDTH + 5] = 615;
        let exposure = hq_sharpness::Composite::new(0.65, 0).exposure_factor();

        hq_sharpness::apply(
            &luma,
            &mut detail,
            WIDTH as i32,
            WIDTH as i32,
            (2, 1, 7, 9),
            10,
            5,
            0,
            exposure,
            &[0_u16; hq_sharpness::THRESHOLD_SAMPLES],
            round_before_exposure,
        )
        .unwrap();

        assert_eq!(centre, detail[5 * WIDTH + 5], "round_before_exposure = {round_before_exposure}");
        assert_eq!(above, detail[4 * WIDTH + 5], "round_before_exposure = {round_before_exposure}");
    }
}

#[test]
fn signed_chroma_median_preserves_noise_stage_borders_and_vector_tails() {
    const STRIDE: usize = 71;
    const FILTERED: usize = 69;
    let mut source = vec![0_i16; 3 * STRIDE];
    for (i, sample) in source.iter_mut().enumerate() {
        let i = i as i32;
        *sample = (-2048 + (i * i * 223 + i * 353) % 4096) as i16;
    }
    let mut destination = vec![i16::MAX; STRIDE];
    hq_chroma_median::apply_row(
        &source[..STRIDE],
        &source[STRIDE..2 * STRIDE],
        &source[2 * STRIDE..],
        &mut destination,
        0,
        FILTERED as i32,
    );

    let mut window = [0_i16; 9];
    for x in 0..FILTERED {
        for y in 0..3 {
            window[y * 3] = source[y * STRIDE + x.saturating_sub(1)];
            window[y * 3 + 1] = source[y * STRIDE + x];
            window[y * 3 + 2] = source[y * STRIDE + x + 1];
        }
        window.sort_unstable();
        assert_eq!(window[4], destination[x], "x = {x}");
    }
    for &value in &destination[FILTERED..] {
        assert_eq!(i16::MAX, value);
    }
}

#[test]
fn baseline_hq_rgb_passes_match_the_original_on_a_working_bayer_pattern() {
    const WIDTH: usize = 32;
    const HEIGHT: usize = 18;
    let (width, height) = (WIDTH as i32, HEIGHT as i32);
    let mut bayer = vec![0_u16; WIDTH * HEIGHT];
    let mut green = vec![0_u16; bayer.len()];
    let mut red = vec![0_u16; bayer.len()];
    let mut blue = vec![0_u16; bayer.len()];
    for y in 0..height {
        for x in 0..width {
            bayer[(y * width + x) as usize] =
                (1700 + (37 * x * x + 77 * y * y + 80 * (x & 1) + 240 * (y & 1) + 73 * x * y) % 14200) as u16;
        }
    }

    // Digests from the isolated CPU stages on this deterministic input.
    hq_green_interpolation::apply(&bayer, &mut green, width, (2, 2, width - 4, height - 4), 1, false).unwrap();
    assert_eq!("A1414C5C5D6F4AED429ED76C622CF1A24E1A2D5713247732FCA5E0A311AD00FA", digest(&green, 2));

    hq_color_differences::apply(&bayer, &green, &mut red, &mut blue, width, (3, 3, width - 6, height - 6), 1).unwrap();
    assert_eq!("E6384844CEE744F93C6D924E28BE084EACD1A7C3ABD629C9E67242AA07B4319D", digest(&red, 3));
    assert_eq!("C6AD6719AB49950E54BD54D1DF8EA34D4F8DF2A5AE17CB7C42F32E315ACC3B70", digest(&blue, 3));

    hq_green_interpolation::refine(&bayer, &mut green, width, (2, 2, width - 4, height - 4), 1).unwrap();
    assert_eq!("08EC33F1F2895651754DF620F62ECCE63CB68C042A9DCF13DCF61825D1DD3C32", digest(&green, 2));

    /// SHA-256 over the samples inside the margin, as the bytes .NET sees on a little-endian machine.
    fn digest(plane: &[u16], margin: usize) -> String {
        let mut hash = Sha256::new();
        for y in margin..HEIGHT - margin {
            for &sample in &plane[y * WIDTH + margin..(y + 1) * WIDTH - margin] {
                hash.update(sample.to_le_bytes());
            }
        }

        hash.finalize().iter().map(|byte| format!("{byte:02X}")).collect()
    }
}
