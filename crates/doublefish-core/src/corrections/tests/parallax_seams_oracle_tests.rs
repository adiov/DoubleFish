//! Not a port of a C# test file: `AutomaticParallax.EstimateAsync` on a Cinema RAW Light clip
//! (`EstimateClipAsync`, `TryEstimateFromCalibratedDevelopmentAsync`,
//! `EstimateFromReducedDevelopmentAsync` and the `RawAnalysisFrameReader` path), run against
//! in-memory stand-ins for the decoder and compared with the C# engine bit for bit.
//!
//! The frames are made from the luma of the recorded picture the parallax oracle decoded. The C#
//! classes behind the seams cannot be replaced in the C#, so its side
//! (command `parallax-seams`) composes each
//! member from the members it calls, on the same frames: `FillCalibratedAnalysisLuma`,
//! `ReferenceLuma`, `EstimateReferenceAsync` and `EstimateProxy` through reflection, and
//! `RawAnalysisFrameReader.BuildProxy`.

use std::sync::Arc;

use rayon::prelude::*;

use super::parallax_test_support::oracle::{self, Comparison};
use super::seam_fakes::{Calls, FakeFullDevelopment, FakeReducedDevelopment, FakeSessions};
use crate::api::{CalibrationSource, FactoryLensModel, MediaInfo, Rational};
use crate::corrections::automatic_parallax::{self, AutomaticParallaxResult};
use crate::{CancellationToken, TimeSpan};

fn code(value: f32) -> u16 {
    ((value * 65535.0_f32 + 0.5_f32) as i32).clamp(0, 65535) as u16
}

/// The numbers the oracle writes for a result (after the frames it asked for).
fn result_numbers(result: Option<&AutomaticParallaxResult>) -> Vec<f64> {
    let Some(result) = result else {
        return vec![0.0];
    };
    let mut numbers = vec![1.0];
    numbers.extend_from_slice(&oracle::eye(&result.lens_model.left_eye));
    numbers.extend_from_slice(&oracle::eye(&result.lens_model.right_eye));
    numbers.extend_from_slice(&[
        f64::from(u8::from(result.lens_model.has_reference_parallax_correction)),
        f64::from(result.matched_features),
        result.before_degrees,
        result.after_degrees,
        f64::from(result.analysis_version),
    ]);
    match result.reference_quality {
        Some(quality) => numbers.extend_from_slice(&[
            1.0,
            quality.source_frame as f64,
            f64::from(u8::from(quality.passed_gate)),
            quality.detection_ratio,
            quality.score,
            quality.reprojection_error_pixels,
        ]),
        None => numbers.push(0.0),
    }

    numbers
}

/// One record of the reference: (supported, the frames asked for, the numbers of the result).
fn next_record(expected: &[f64], position: &mut usize) -> (bool, Vec<i64>, Vec<f64>) {
    let supported = expected[*position] != 0.0;
    let frames = expected[*position + 1] as usize;
    let asked: Vec<i64> = expected[*position + 2..*position + 2 + frames].iter().map(|&frame| frame as i64).collect();
    *position += 2 + frames;
    let length = if expected[*position] == 0.0 {
        1
    } else {
        let quality = *position + 1 + 16 + 5;
        quality + if expected[quality] == 0.0 { 1 } else { 6 } - *position
    };
    let numbers = expected[*position..*position + length].to_vec();
    *position += length;
    (supported, asked, numbers)
}

#[test]
fn the_raw_members_of_the_parallax_match_the_csharp_engine() {
    const NAME: &str = "the_raw_members_of_the_parallax_match_the_csharp_engine";
    let Some((_, luma, width, height, model)) = oracle::still(NAME) else {
        return;
    };
    let reference = crate::support::test_support::reference_dir().unwrap().join("corrections/ffmpeg-pass/data");
    if !reference.join("parallax_seams.bin").is_file() {
        println!("{NAME} skipped: parallax seam reference missing.");
        return;
    }

    let expected = oracle::read_f64(&reference, "parallax_seams.bin");
    let model = FactoryLensModel { source: CalibrationSource::ClipMetadata, ..model };
    let source = MediaInfo {
        path: "seam.CRM".to_string(),
        width,
        height,
        frame_rate: Rational::new(30, 1),
        duration: TimeSpan::from_seconds(35.0),
        video_codec: "craw".to_string(),
        bit_depth: 12,
        has_audio: false,
        ..MediaInfo::default()
    };
    let none = CancellationToken::none();
    let mut comparison = Comparison::default();
    comparison.f64s("frames of the clip", &expected[..1], &[source.estimated_frame_count() as f64]);
    // `expected[1]` is the independent analysis version; it is part of every result below.
    let mut position = 2;
    let stride = width as usize;

    // ---- TryEstimateFromCalibratedDevelopmentAsync: packed frames through the BT.709 table ----
    let mut packed = vec![0_u16; 3 * luma.len()];
    packed.par_chunks_mut(3).zip(luma.par_iter()).for_each(|(pixel, &luma)| pixel.fill(code(luma)));
    let packed = Arc::new(packed);
    let blank_packed = Arc::new(vec![0_u16; packed.len()]);
    for blank_middle in [false, true] {
        let (supported, asked, numbers) = next_record(&expected, &mut position);
        assert!(supported);
        let calls = Calls::default();
        let mut sessions = FakeSessions::new(&calls);
        sessions.open_full = Box::new(|_, settings, _| {
            assert!(!settings.quick_development, "the calibrated development answers, so no analysis reader is opened");
            let (packed, blank_packed) = (Arc::clone(&packed), Arc::clone(&blank_packed));
            Some(FakeFullDevelopment::new(
                width,
                height,
                1050,
                &calls,
                Box::new(move |frame| Some(Arc::clone(if blank_middle && frame == 525 { &blank_packed } else { &packed }))),
            ))
        });
        let result = automatic_parallax::estimate_for_with_sessions(&source, &model, TimeSpan::ZERO, &none, &sessions).unwrap();
        // The clip is not an R5 C recording of 8192 x 4320: no lens and no rendering calibration.
        assert_eq!(
            vec!["full full quick=false lens=false fuse=false r5c=false rendering=false bands=false forward=false".to_string()],
            calls.all().into_iter().filter(|call| call.starts_with("full ")).collect::<Vec<_>>()
        );
        assert_eq!(asked.iter().map(|frame| frame.to_string()).collect::<Vec<_>>(), calls.starting_with("develop "));
        comparison.f64s(
            &format!("calibrated development (blank middle {blank_middle})"),
            &numbers,
            &result_numbers(result.as_ref()),
        );
        assert!(result.is_some());
    }

    // ---- EstimateFromReducedDevelopmentAsync: planar frames of half the size ----
    let reduced_width = 4096.min(width);
    let reduced_height = (f64::from(height) * f64::from(reduced_width) / f64::from(width)).round_ties_even() as i32;
    let reduced_pixels = (reduced_width * reduced_height) as usize;
    let mut plane = vec![0_u16; reduced_pixels];
    for y in 0..reduced_height as usize {
        for x in 0..reduced_width as usize {
            let index = 2 * y * stride + 2 * x;
            plane[y * reduced_width as usize + x] =
                code((luma[index] + luma[index + 1] + luma[index + stride] + luma[index + stride + 1]) * 0.25_f32);
        }
    }

    let plane_bytes: Vec<u8> = plane.iter().flat_map(|word| word.to_le_bytes()).collect();
    let planar: Arc<Vec<u8>> = Arc::new([plane_bytes.as_slice(), plane_bytes.as_slice(), plane_bytes.as_slice()].concat());
    let blank_planar = Arc::new(vec![0_u8; planar.len()]);

    // The quarter-size session of the analysis reader, for the clip whose reduced development finds nothing.
    let (quarter_width, quarter_height) = (width / 4, height / 4);
    let mut quarter = Vec::with_capacity((3 * quarter_width * quarter_height) as usize);
    for y in 0..quarter_height as usize {
        for x in 0..quarter_width as usize {
            let green = code(luma[4 * y * stride + 4 * x]);
            quarter.extend_from_slice(&[green / 2, green, green / 4]);
        }
    }

    let quarter = Arc::new(quarter);
    let (_, reduced_asked, reduced_numbers) = next_record(&expected, &mut position);
    let (_, blank_asked, blank_numbers) = next_record(&expected, &mut position);
    let (_, _, proxy_numbers) = next_record(&expected, &mut position);
    assert_eq!(expected.len(), position, "the reference has no more records");
    assert_eq!(vec![0.0], blank_numbers, "blank frames give the reduced development no result");
    for blank in [false, true] {
        let calls = Calls::default();
        let mut sessions = FakeSessions::new(&calls);
        sessions.preview_frame_index = 7;
        sessions.open_full = Box::new(|_, settings, options| {
            // No calibrated development; the analysis reader gets a quarter-size session.
            (settings.quick_development && options.processing_scale == doublefish_crx::CrxScale::Quarter).then(|| {
                let quarter = Arc::clone(&quarter);
                FakeFullDevelopment::new(quarter_width, quarter_height, 1050, &calls, Box::new(move |_| Some(Arc::clone(&quarter))))
            })
        });
        sessions.open_reduced = Box::new(|_, _| {
            let frame = Arc::clone(if blank { &blank_planar } else { &planar });
            FakeReducedDevelopment { frames: Box::new(move |_| Some(Arc::clone(&frame))), calls: calls.clone() }
        });
        let result = automatic_parallax::estimate_for_with_sessions(&source, &model, TimeSpan::from_seconds(2.0), &none, &sessions).unwrap();
        assert_eq!(vec![format!("{reduced_width}x{reduced_height}")], calls.starting_with("reduced "));
        let asked = if blank { &blank_asked } else { &reduced_asked };
        assert_eq!(asked.iter().map(|frame| frame.to_string()).collect::<Vec<_>>(), calls.starting_with("planar "));
        let reduced_has_result = !blank && reduced_numbers != [0.0];
        if reduced_has_result {
            assert!(calls.starting_with("develop ").is_empty());
            comparison.f64s("reduced development", &reduced_numbers, &result_numbers(result.as_ref()));
        } else {
            // `EstimateClipAsync` goes on to the analysis reader and the independent estimate.
            assert_eq!(vec!["at 20000000 ticks".to_string()], calls.starting_with("preview frame "));
            assert_eq!(vec!["7".to_string()], calls.starting_with("develop "));
            comparison.f64s(&format!("analysis reader (blank {blank})"), &proxy_numbers, &result_numbers(result.as_ref()));
        }
    }

    comparison.finish(NAME);
}

#[test]
fn estimate_for_checks_its_arguments_like_the_csharp() {
    let none = CancellationToken::none();
    let model = FactoryLensModel {
        source: CalibrationSource::ClipMetadata,
        ..super::parallax_test_support::design_52mm()
    };
    let source = MediaInfo {
        path: "seam.CRM".to_string(),
        width: 8192,
        height: 4320,
        frame_rate: Rational::new(30, 1),
        duration: TimeSpan::from_seconds(2.0),
        video_codec: "craw".to_string(),
        bit_depth: 12,
        ..MediaInfo::default()
    };
    // `ArgumentOutOfRangeException.ThrowIfLessThan(time, TimeSpan.Zero)`, with .NET's text.
    let error = automatic_parallax::estimate_for(&source, &model, TimeSpan::from_ticks(-15_000_000), &none).unwrap_err();
    assert_eq!(
        "time ('-00:00:01.5000000') must be greater than or equal to '00:00:00'. (Parameter 'time')",
        error.to_string()
    );
    let cancelled = crate::CancellationTokenSource::new();
    cancelled.cancel();
    assert!(automatic_parallax::estimate_for(&source, &model, TimeSpan::ZERO, &cancelled.token()).unwrap_err().is_cancelled());

    // A model that is not the clip's own, a small frame, a clip without a frame rate: no estimate, no decoder call.
    let calls = Calls::default();
    let sessions = FakeSessions::new(&calls);
    let preset = FactoryLensModel { source: CalibrationSource::LensDefault, ..model.clone() };
    assert!(automatic_parallax::estimate_for_with_sessions(&source, &preset, TimeSpan::ZERO, &none, &sessions).unwrap().is_none());
    let small = MediaInfo { width: 500, ..source.clone() };
    assert!(automatic_parallax::estimate_for_with_sessions(&small, &model, TimeSpan::ZERO, &none, &sessions).unwrap().is_none());
    let unknown_rate = MediaInfo { frame_rate: Rational::new(0, 1), duration: TimeSpan::ZERO, ..source.clone() };
    assert!(automatic_parallax::estimate_for_with_sessions(&unknown_rate, &model, TimeSpan::ZERO, &none, &sessions).unwrap().is_none());
    assert!(calls.all().is_empty());
}
