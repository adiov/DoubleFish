//! Not a port of a C# test file: the entry points that decode with FFmpeg
//! (`AutomaticParallax.EstimateAsync`, `AutomaticStabilization.AnalyzeBothAsync`) on recorded
//! media, compared with the C# engine: every number of the results, bit for bit.
//!
//! The C# side (commands `e2e-parallax` and
//! `e2e-stab`) probed each file, read its lens model, ran the entry point with the FFmpeg of this
//! machine and wrote the result. Here the file is probed and read again by the port, so the
//! probe and the calibration are part of what is compared. The external cases.json groups
//! reference basenames by scenario. Each listed case needs its media, reference text and binary.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use super::parallax_test_support::oracle;
use super::stabilization_oracle::Comparison as WordComparison;
use crate::api::{FactoryLensModel, MediaInfo, StabilizationPath};
use crate::calibration::clip_calibration;
use crate::corrections::automatic_stabilization::{self, StabilizationDetectionMode};
use crate::corrections::{automatic_parallax, mp4_stabilization_luma};
use crate::ffmpeg::{ffmpeg_installation, media_probe};
use crate::{CancellationToken, TimeSpan};

fn cases(test_name: &str, group: &str) -> Vec<PathBuf> {
    let Some(folder) = crate::support::test_support::reference_dir().map(|root| root.join("corrections/ffmpeg-pass/data")) else {
        return Vec::new();
    };
    let manifest = folder.join("cases.json");
    if !manifest.is_file() {
        println!("{test_name} skipped: missing end-to-end correction case manifest.");
        return Vec::new();
    }
    let mut groups: BTreeMap<String, Vec<String>> =
        serde_json::from_slice(&std::fs::read(manifest).expect("read correction cases")).expect("map of scenarios to reference basenames");
    let names = groups.remove(group).unwrap_or_else(|| panic!("missing correction scenario {group}"));
    assert!(!names.is_empty(), "empty correction scenario {group}");
    names.into_iter().map(|name| folder.join(name)).collect()
}

/// Each reference records the source path and length; its companion binary holds the expected numbers.
fn reference(case: &Path) -> (PathBuf, Vec<String>) {
    let data = case.with_extension("bin");
    assert!(data.is_file(), "missing binary for a configured correction case");
    let lines: Vec<String> = std::fs::read_to_string(case.with_extension("txt")).expect("read correction case").lines().map(str::to_string).collect();
    let length: u64 = lines[1].parse().expect("the length of the file");
    assert_eq!(std::fs::metadata(&lines[0]).expect("read configured correction clip").len(), length, "reference clip length");
    (data, lines)
}

/// The file as the port probes it, with the lens model it carries.
fn probe(path: &str) -> (MediaInfo, FactoryLensModel) {
    let none = CancellationToken::none();
    let source = media_probe::probe(path, &none).unwrap();
    let calibration = clip_calibration::read(path, &source, &none).unwrap();
    (source, calibration.model.expect("the file carries its lens data"))
}

#[test]
fn the_parallax_of_recorded_media_is_that_of_the_csharp_engine() {
    const NAME: &str = "the_parallax_of_recorded_media_is_that_of_the_csharp_engine";
    if ffmpeg_installation::try_locate().is_none() {
        println!("{NAME} skipped: FFmpeg (ffmpeg and ffprobe) was not found on this machine.");
        return;
    }

    let none = CancellationToken::none();
    for (index, case) in cases(NAME, "parallax").iter().enumerate() {
        let (data, lines) = reference(case);
        let expected = oracle::read_f64_file(&data);
        let (source, model) = probe(&lines[0]);
        let result = automatic_parallax::estimate_for(&source, &model, TimeSpan::ZERO, &none).unwrap();
        let mut numbers = vec![
            f64::from(source.width),
            f64::from(source.height),
            f64::from(u8::from(source.is_still_image)),
            source.estimated_frame_count() as f64,
            f64::from(u8::from(automatic_parallax::supports_video(&source, &model))),
        ];
        numbers.extend(oracle::model(&model));
        match &result {
            None => numbers.push(0.0),
            Some(result) => {
                numbers.push(1.0);
                numbers.extend(oracle::model(&result.lens_model));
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
            }
        }

        let mut comparison = oracle::Comparison::default();
        comparison.f64s("parallax", &expected, &numbers);
        comparison.finish(&format!("{NAME} (case {}, result {})", index + 1, result.is_some()));
    }
}

fn path(c: &mut WordComparison, path: Option<&StabilizationPath>, what: &str) {
    c.integer(i64::from(path.is_some()), what);
    let Some(path) = path else {
        return;
    };
    c.integer(path.first_source_frame(), what);
    c.integer(i64::from(path.frame_count()), what);
    for frame in path.first_source_frame()..=path.last_source_frame() {
        let picture = path.get_correction(frame).unwrap();
        c.number(picture.yaw_degrees, what);
        c.number(picture.pitch_degrees, what);
        c.number(picture.roll_degrees, what);
        let mask = path.get_mask_correction(frame).unwrap();
        c.integer(i64::from(mask.is_some()), what);
        if let Some(mask) = mask {
            c.number(mask.yaw_degrees, what);
            c.number(mask.pitch_degrees, what);
            c.number(mask.roll_degrees, what);
        }
    }
}

fn compare_stabilization(test_name: &str, case: &Path, index: usize) {
    let (data, lines) = reference(case);
    let none = CancellationToken::none();
    let (source, model) = probe(&lines[0]);
    let detection = if lines[2] == "accuracy" {
        StabilizationDetectionMode::PrioritizeAccuracy
    } else {
        StabilizationDetectionMode::PrioritizeSpeed
    };
    let mut progress: Vec<f64> = Vec::new();
    let (standard, stability) = automatic_stabilization::analyze_both_with_detection(
        &source,
        &model,
        detection,
        Some(&mut |value| progress.push(value)),
        &none,
    )
    .unwrap();
    let mut c = WordComparison::open(&data);
    c.integer(i64::from(automatic_stabilization::can_analyze(&source, &model)), "CanAnalyze");
    c.integer(mp4_stabilization_luma::get_transfer(&source, &model).map_or(0, |transfer| transfer as i64), "the transfer");
    path(&mut c, standard.as_ref(), "Standard");
    path(&mut c, stability.as_ref(), "Prioritize Stability");
    c.integer(progress.len() as i64, "progress reports");
    for &value in &progress {
        c.number(value, "progress");
    }

    c.finish(&format!("{test_name} (case {index}, {} frames)", standard.as_ref().map_or(0, StabilizationPath::frame_count)));
}

/// The clips of one test; each test is one long analysis, so that they run side by side.
fn compare_stabilizations(test_name: &str, group: &str) {
    if ffmpeg_installation::try_locate().is_none() {
        println!("{test_name} skipped: FFmpeg (ffmpeg and ffprobe) was not found on this machine.");
        return;
    }

    for (index, case) in cases(test_name, group).iter().enumerate() {
        compare_stabilization(test_name, case, index + 1);
    }
}

/// An EOS R50 V movie with a recorded gyroscope path, anchored about six times per second
/// (`RecordedLogStabilizationLuma`), and one too short to analyze.
#[test]
fn the_hybrid_stabilization_of_a_recorded_log_movie_is_that_of_the_csharp_engine() {
    compare_stabilizations(
        "the_hybrid_stabilization_of_a_recorded_log_movie_is_that_of_the_csharp_engine",
        "gyro-speed",
    );
}

/// The same movie anchored at every frame.
#[test]
fn the_accurate_hybrid_stabilization_of_a_recorded_log_movie_is_that_of_the_csharp_engine() {
    compare_stabilizations(
        "the_accurate_hybrid_stabilization_of_a_recorded_log_movie_is_that_of_the_csharp_engine",
        "gyro-accuracy",
    );
}

/// An EOS R5 C HEVC movie in ten bits (`Mp4StabilizationLuma`, the PQ transfer).
#[test]
fn the_image_stabilization_of_a_ten_bit_r5c_movie_is_that_of_the_csharp_engine() {
    compare_stabilizations("the_image_stabilization_of_a_ten_bit_r5c_movie_is_that_of_the_csharp_engine", "image-10bit");
}

/// An EOS R5 C AVC movie in eight bits (`Mp4StabilizationLuma`, the vertical filter of the AVC recording).
#[test]
fn the_image_stabilization_of_an_eight_bit_r5c_movie_is_that_of_the_csharp_engine() {
    compare_stabilizations("the_image_stabilization_of_an_eight_bit_r5c_movie_is_that_of_the_csharp_engine", "image-8bit");
}
