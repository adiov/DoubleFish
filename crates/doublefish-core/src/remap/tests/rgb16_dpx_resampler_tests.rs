//! Port of tests/DoubleFish.Core.Tests/Remap/Rgb16DpxResamplerTests.cs.
//!
//! The settings of the C# tests carry the stabilization path (`Stabilization = ...`); the helper
//! `resampler` puts it there. The `useDevice: true` row of the
//! first test drives the CUDA projector, which is not ported (its replacement is doublefish-gpu).

use super::fixtures;
use super::remap_test_support::{bytes_of, calibrated_settings};
use crate::api::{ConversionSettings, LensMaskMode, MediaInfo, ProjectionMode, Rational, Rotation, StabilizationPath};
use crate::remap::rgb16_dpx_resampler::{DpxSample, Rgb16DpxResampler};
use crate::remap::theater_geometry::TheaterGeometry;
use crate::remap::yuv_code::Packing444;
use crate::remap::Error;
use crate::{CancellationToken, TimeSpan};

const WIDTH: i32 = 256;
const HEIGHT: i32 = 135;

fn media(path: &str, video_codec: &str, pixel_format: &str, bit_depth: i32) -> MediaInfo {
    MediaInfo {
        path: path.to_string(),
        width: WIDTH,
        height: HEIGHT,
        frame_rate: Rational::new(60000, 1001),
        duration: TimeSpan::from_seconds(1.0),
        video_codec: video_codec.to_string(),
        pixel_format: pixel_format.to_string(),
        has_audio: false,
        bit_depth,
        ..MediaInfo::default()
    }
}

#[allow(clippy::too_many_arguments)]
fn resampler(
    settings: &ConversionSettings,
    path: &StabilizationPath,
    theater: Option<TheaterGeometry>,
    first_source_frame: i64,
    frame_count: i64,
    stabilize_theater: bool,
) -> Rgb16DpxResampler {
    Rgb16DpxResampler::new(
        &ConversionSettings { stabilization: Some(path.clone()), ..settings.clone() },
        theater,
        false,
        WIDTH,
        HEIGHT,
        &CancellationToken::none(),
        first_source_frame,
        frame_count,
        None,
        stabilize_theater,
    )
    .unwrap()
}

#[test]
fn moving_resampling_starts_at_the_trim_and_applies_the_independent_mask() {
    let media = media("fixture.CRM", "crx", "bayer_rggb16le", 12);
    let model = fixtures::design_52mm_256x135();
    let picture = Rotation::new(2.5, 0.5, 3.0);
    let masks =
        [Rotation::new(-1.0, 2.5, 0.0), Rotation::new(3.0, 3.0, 1.0), Rotation::new(6.0, -2.0, 0.0), Rotation::new(-3.0, 1.0, 2.0)];
    let settings = ConversionSettings {
        lens_mask: LensMaskMode::Off,
        output_eye_size_pixels: 128,
        ..calibrated_settings(&media, &model, ProjectionMode::Precise)
    };
    let mut mask_path = vec![Rotation::NONE, Rotation::NONE];
    mask_path.extend_from_slice(&masks);
    let path = StabilizationPath::new(
        4,
        &[Rotation::NONE, Rotation::NONE, picture, picture, picture, picture],
        Some(&mask_path),
    )
    .unwrap();
    let mut moving = resampler(&settings, &path, None, 6, masks.len() as i64, false);
    assert_eq!(0, moving.map_bytes());

    let word_count = moving.source_frame_bytes() / 2;
    let source = bytes_of(&(0..word_count).map(|index| (100 + index % 50000) as u16).collect::<Vec<_>>());

    let mut actual = vec![0_u8; moving.output_frame_bytes()];
    let mut expected: Vec<Vec<u8>> = Vec::new();
    for (offset, mask) in masks.iter().enumerate() {
        let fixed_path = StabilizationPath::new(6 + offset as i64, &[picture], Some(&[*mask])).unwrap();
        let mut fixed_resampler = resampler(&settings, &fixed_path, None, 6 + offset as i64, 1, false);
        assert!(fixed_resampler.map_bytes() > 0);
        let mut frame = vec![0_u8; actual.len()];
        fixed_resampler.resample(&source, &mut frame, None).unwrap();
        moving.resample(&source, &mut actual, None).unwrap();
        assert!(frame == actual, "frame {offset}");
        expected.push(frame);
    }

    assert!(expected[0] != expected[1]);
}

#[test]
fn moving_theater_with_separate_masks_matches_individual_cpu_maps() {
    const FIRST_FRAME: i64 = 6;
    let media = media("fixture.MP4", "hevc", "yuv422p10le", 10);
    let model = fixtures::design_52mm_256x135();
    let picture = Rotation::new(2.5, 0.5, 3.0);
    let settings = ConversionSettings {
        output_eye_size_pixels: 96,
        lens_mask: LensMaskMode::Feathered,
        ..calibrated_settings(&media, &model, ProjectionMode::Precise)
    };
    let path = StabilizationPath::new(
        FIRST_FRAME,
        &[picture, picture],
        Some(&[Rotation::new(-48.0, 0.0, 0.0), Rotation::new(48.0, 0.0, 0.0)]),
    )
    .unwrap();
    let theater = TheaterGeometry::new(96, 54, false, &model.lens_name);
    let mut moving = resampler(&settings, &path, Some(theater.clone()), FIRST_FRAME, 2, true);
    assert_eq!(0, moving.map_bytes());
    // `Assert.Null(moving.TryCreateCudaProjector())` in the C#: no device projector for a moving Theater picture.
    assert!(moving.is_moving() && moving.has_theater());

    let word_count = moving.source_frame_bytes() / 2;
    let source = bytes_of(&(0..word_count).map(|index| (10000 + index % 40000) as u16).collect::<Vec<_>>());

    let mut actual = vec![0_u8; moving.output_frame_bytes()];
    let mut first = vec![0_u8; actual.len()];
    moving.resample(&source, &mut first, None).unwrap();
    moving.resample(&source, &mut actual, None).unwrap();
    assert!(actual != first);
    for offset in 0..2 {
        let mut fixed_map = resampler(&settings, &path, Some(theater.clone()), FIRST_FRAME + offset, 1, true);
        assert!(fixed_map.map_bytes() > 0);
        let mut expected = vec![0_u8; actual.len()];
        fixed_map.resample(&source, &mut expected, None).unwrap();
        assert!(expected == *if offset == 0 { &first } else { &actual }, "frame {offset}");
    }
}

#[test]
fn unknown_or_overestimated_frame_count_defers_validation_until_a_frame_is_rendered() {
    for frame_count in [0_i64, 3] {
        let media = media("fixture.MP4", "hevc", "yuv422p10le", 10);
        let model = fixtures::design_52mm_256x135();
        let correction = Rotation::new(1.0, 2.0, 3.0);
        let settings = ConversionSettings {
            output_eye_size_pixels: 64,
            ..calibrated_settings(&media, &model, ProjectionMode::Precise)
        };
        let path = StabilizationPath::new(6, &[correction, correction], None).unwrap();
        let mut moving = resampler(&settings, &path, None, 6, frame_count, false);
        assert_eq!(0, moving.map_bytes());
        let source = vec![0_u8; moving.source_frame_bytes()];
        let mut output = vec![0_u8; moving.output_frame_bytes()];
        moving.resample(&source, &mut output, None).unwrap();
        moving.resample(&source, &mut output, None).unwrap();
        assert!(matches!(moving.resample(&source, &mut output, None), Err(Error::ArgumentOutOfRange { .. })));
    }
}

#[test]
fn samples_planar_words_in_stencil_order_and_truncates_the_faded_value() {
    for (x, y, opacity, first, second, third) in [
        (2.75_f32, 2.50_f32, 1.0_f32, 2343_u16, 12343_u16, 52343_u16),
        (0.25, 0.50, 1.0, 609, 10609, 50609),
        (0.25, 0.50, 0.5, 304, 5304, 25304),
        (4.75, 4.50, 1.0, 4140, 14140, 54140),
    ] {
        const SIDE: i32 = 5;
        const PLANE_SAMPLES: usize = (SIDE * SIDE) as usize;
        let mut source = vec![0_u16; 3 * PLANE_SAMPLES];
        for index in 0..PLANE_SAMPLES {
            let ramp = (index % SIDE as usize) * 1000;
            source[index] = ramp as u16;
            source[index + PLANE_SAMPLES] = (ramp + 10000) as u16;
            source[index + 2 * PLANE_SAMPLES] = (ramp + 50000) as u16;
        }
        let source = bytes_of(&source);

        let expected = (first, second, third);
        assert_eq!(expected, Rgb16DpxResampler::interpolate(&source, x, y, opacity, SIDE, SIDE, PLANE_SAMPLES, false));
        assert_eq!(expected, Rgb16DpxResampler::interpolate(&source, x, y, opacity, SIDE, SIDE, PLANE_SAMPLES, true));
    }
}

#[test]
fn packed444_clips_the_stencil_and_applies_opacity_after_rgb_truncation() {
    for (x, y, opacity, luma, cb, cr) in [
        (0.0_f32, 0.0_f32, 0.0_f32, 64_u16, 512_u16, 512_u16),
        (0.2, 0.7, 1.0, 161, 511, 717),
        (17.8, 11.9, 0.82, 677, 518, 419),
        (2.73, 9.36, 0.3, 240, 482, 434),
        (4.19, 3.67, 1.0, 380, 590, 468),
    ] {
        const WIDTH: i32 = 18;
        const HEIGHT: i32 = 12;
        const PLANE: usize = (WIDTH * HEIGHT) as usize;
        // `unchecked((ushort)(197 * i + 203 * i * i))` in the C#.
        let values: Vec<u16> = (0..3 * PLANE as i32).map(|i| (197 * i + 203 * i * i) as u16).collect();
        let values = bytes_of(&values);

        let sample = DpxSample::new(x, y, opacity);
        let packing = Packing444::new(1, false).unwrap();
        assert_eq!((luma, cb, cr), Rgb16DpxResampler::interpolate_444(&values, sample, WIDTH, HEIGHT, PLANE, &packing));
    }
}
