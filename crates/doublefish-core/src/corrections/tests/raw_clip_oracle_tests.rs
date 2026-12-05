//! Not a port of a C# test file: the analysis of a real Cinema RAW Light clip with the sessions of
//! the FFmpeg folder themselves (`seams::FFmpegSessions`), compared with the C# engine bit for bit.
//!
//! The C# engine probed the clip,
//! read its lens model and ran, on the processor (`CudaProgram.ProcessorScope(useCpu: true)`; it
//! stops when CUDA developed a frame anyway), once for each source of the R5 C colour tables:
//!
//! - `AutomaticParallax.EstimateAsync(source, model, 0)`: every number of the result;
//! - the first frames of `AutomaticStabilization.AnalyzeR5CAsync`: the luma plane of each frame
//!   from `StabilizationLuma.TryReadIntoAsync` (its SHA-256 and every 4099th sample), the path
//!   of `StabilizationAnalysis` over them, and the two corrections `AnalyzeBothAsync` makes of
//!   such a path (the entry point itself analyses every frame of the clip, see the last test);
//! - on request, `AutomaticStabilization.AnalyzeBothAsync` on the whole clip.
//!
//! Here the clip is probed and read again by the port, so the probe and the calibration are part
//! of what is compared. A test prints a note and returns when `DOUBLEFISH_TEST_R5C_CLIP` does not
//! name a clip, or when the independent references are missing.

use std::path::{Path, PathBuf};
use std::sync::RwLockWriteGuard;

use sha2::{Digest, Sha256};

use super::parallax_test_support::oracle;
use super::stabilization_oracle::Comparison as WordComparison;
use crate::api::{FactoryLensModel, MediaInfo, StabilizationPath};
use crate::calibration::clip_calibration;
use crate::color::raw_color_tables::{self, test_state, RawColorTableSource};
use crate::color::raw_profile_lut::RawProfileLut;
use crate::corrections::automatic_stabilization::{self, StabilizationDetectionMode, StabilizationStrength};
use crate::corrections::seams::FFmpegSessions;
use crate::corrections::stabilization_analysis::StabilizationAnalysis;
use crate::corrections::stabilization_luma::{self, StabilizationLuma};
use crate::corrections::automatic_parallax;
use crate::ffmpeg::{ffmpeg_installation, media_probe};
use crate::{CancellationToken, TimeSpan};

const CLIP_VARIABLE: &str = "DOUBLEFISH_TEST_R5C_CLIP";

/// Set to `1`, the stabilization of the whole clip runs too (every frame is developed: minutes).
const WHOLE_CLIP_VARIABLE: &str = "DOUBLEFISH_TEST_R5C_WHOLE_CLIP_STABILIZATION";

/// The engine-wide colour choice of one run of the oracle, put back when it is dropped.
struct Choice {
    // Dropped in this order: the choice goes back before the other tests may read it.
    _saved: test_state::SavedChoice,
    _state: RwLockWriteGuard<'static, ()>,
}

/// One run of the oracle: its folder, the clip as the port reads it, and the number of
/// stabilization frames. `None` (after a note) when it cannot be compared on this machine.
struct Reference {
    folder: PathBuf,
    source: MediaInfo,
    model: FactoryLensModel,
    stabilization_frames: i32,
    _choice: Choice,
}

fn source_of(config: &str) -> RawColorTableSource {
    match config {
        "tables" => RawColorTableSource::VerifiedTables,
        "formulas" => RawColorTableSource::Formulas,
        "model" => RawColorTableSource::ColourModel,
        _ => panic!("{config} is not a run of the oracle"),
    }
}

fn open(test_name: &str, config: &'static str, data_file: &str) -> Option<Reference> {
    let Some(clip) = crate::support::test_support::file_text(CLIP_VARIABLE) else {
        println!("{test_name} skipped: {CLIP_VARIABLE} names no clip.");
        return None;
    };
    if ffmpeg_installation::try_locate().is_none() {
        println!("{test_name} skipped: FFmpeg (ffmpeg and ffprobe) was not found on this machine.");
        return None;
    }

    let folder = crate::support::test_support::reference_dir()?.join("integration/data");
    let (text, data) = (folder.join(format!("{config}.txt")), folder.join(data_file));
    if !text.is_file() || !data.is_file() {
        println!("{test_name} skipped: missing {config} reference {data_file}.");
        return None;
    }

    // The clip, its length, the stabilization frames, whether the tables of EOS VR Utility were found.
    let lines: Vec<String> = std::fs::read_to_string(&text).unwrap().lines().map(str::to_string).collect();
    let length: u64 = lines[1].parse().expect("the length of the clip");
    assert_eq!(std::fs::metadata(&clip).expect("read configured clip").len(), length, "clip length differs from its reference");

    let model_file = Path::new(env!("CARGO_MANIFEST_DIR")).join("assets").join(raw_color_tables::COLOUR_MODEL_FILE_NAME);
    if !model_file.is_file() {
        println!("{test_name} skipped: the shipped colour model is missing.");
        return None;
    }

    // The oracle names the repository's colour model and one source; the tests keep that model
    // out (`test_state`), so this one names it for its duration.
    let state = test_state::exclusive();
    let saved = test_state::SavedChoice::save();
    let choice = Choice { _saved: saved, _state: state };
    raw_color_tables::set_explicit_colour_model_path(Some(&model_file.to_string_lossy())).unwrap();
    raw_color_tables::set_source(source_of(config));
    let installed = format!(
        "installed-tables parallax={} stabilization={}",
        RawProfileLut::installed_r5c_parallax_table().is_some(),
        RawProfileLut::installed_r5c_stabilization_table().is_some()
    );
    if lines[3] != installed {
        println!("{test_name} skipped: the oracle ran with other tables of EOS VR Utility ({}; here {installed}).", lines[3]);
        return None;
    }

    let none = CancellationToken::none();
    let source = media_probe::probe(&clip, &none).unwrap();
    let model = clip_calibration::read(&clip, &source, &none).unwrap().model.expect("the clip carries its lens data");
    Some(Reference {
        folder,
        source,
        model,
        stabilization_frames: lines[2].parse().expect("the stabilization frames"),
        _choice: choice,
    })
}

// ---- AutomaticParallax.EstimateAsync ----

fn compare_parallax(test_name: &str, config: &'static str) {
    let file = format!("parallax_{config}.bin");
    let Some(reference) = open(test_name, config, &file) else {
        return;
    };
    let (source, model) = (&reference.source, &reference.model);
    let expected = oracle::read_f64(&reference.folder, &file);
    let result = automatic_parallax::estimate_for(source, model, TimeSpan::ZERO, &CancellationToken::none()).unwrap();
    let mut numbers = vec![
        f64::from(source.width),
        f64::from(source.height),
        f64::from(u8::from(source.is_still_image)),
        source.estimated_frame_count() as f64,
        f64::from(u8::from(automatic_parallax::supports_video(source, model))),
    ];
    numbers.extend(oracle::model(model));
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

    for (index, (expected, actual)) in expected.iter().zip(&numbers).enumerate() {
        if expected.to_bits() != actual.to_bits() && !(expected.is_nan() && actual.is_nan()) {
            println!("{test_name} ({config}): value {index} is {actual:?} here and {expected:?} in the C#");
        }
    }

    let mut comparison = oracle::Comparison::default();
    comparison.f64s(config, &expected, &numbers);
    comparison.finish(&format!("{test_name} ({config}, result {})", result.is_some()));
}

/// The tables of an installed EOS VR Utility (the R5 C parallax table when it is there).
#[test]
fn the_raw_parallax_of_a_clip_with_verified_tables_is_that_of_the_csharp_engine() {
    compare_parallax("the_raw_parallax_of_a_clip_with_verified_tables_is_that_of_the_csharp_engine", "tables");
}

#[test]
fn the_raw_parallax_of_a_clip_with_the_formulas_is_that_of_the_csharp_engine() {
    compare_parallax("the_raw_parallax_of_a_clip_with_the_formulas_is_that_of_the_csharp_engine", "formulas");
}

#[test]
fn the_raw_parallax_of_a_clip_with_the_colour_model_is_that_of_the_csharp_engine() {
    compare_parallax("the_raw_parallax_of_a_clip_with_the_colour_model_is_that_of_the_csharp_engine", "model");
}

// ---- AutomaticStabilization on the first frames ----

fn path(c: &mut WordComparison, path: &StabilizationPath, what: &str) {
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

/// The SHA-256 of the samples as the oracle writes it: four little-endian 64-bit words.
fn plane_hash(plane: &[f32]) -> [u64; 4] {
    let mut hasher = Sha256::new();
    let mut bytes = Vec::with_capacity(4 << 16);
    for part in plane.chunks(1 << 16) {
        bytes.clear();
        bytes.extend(part.iter().flat_map(|sample| sample.to_le_bytes()));
        hasher.update(&bytes);
    }

    let hash = hasher.finalize();
    std::array::from_fn(|word| u64::from_le_bytes(hash[8 * word..8 * word + 8].try_into().unwrap()))
}

fn compare_stabilization(test_name: &str, config: &'static str) {
    let file = format!("stab_{config}.bin");
    let Some(reference) = open(test_name, config, &file) else {
        return;
    };
    let (source, model) = (&reference.source, &reference.model);
    let none = CancellationToken::none();
    let mut c = WordComparison::open(&reference.folder.join(&file));
    c.integer(i64::from(automatic_stabilization::can_analyze(source, model)), "CanAnalyze");
    c.integer(i64::from(stabilization_luma::get_r5c_analysis_version(source, Some(model)).unwrap()), "the analysis version");

    // `AnalyzeR5CAsync` on the first frames: the reader it opens, with the sessions it opens it with.
    assert!(automatic_stabilization::uses_r5c_development(source) && automatic_stabilization::can_analyze_r5c(source, model));
    let mut analysis = StabilizationAnalysis::new(model, source.frame_rate_fps()).unwrap();
    let reader = StabilizationLuma::try_open(source, &none, Some(model), &FFmpegSessions).unwrap();
    c.integer(i64::from(reader.is_some()), "the reader opens");
    let mut reader = reader.expect("a reader");
    c.integer(i64::from(reader.frame_count()), "the frames of the clip");
    c.integer(i64::from(reader.plane_length().unwrap()), "the plane length");
    c.integer(i64::from(reference.stabilization_frames), "the frames of the reference");
    let mut hashed_samples = 0_usize;
    let mut planes_that_differ = Vec::new();
    let mut plane = vec![0.0_f32; reader.plane_length().unwrap() as usize];
    for frame in 0..reference.stabilization_frames {
        let read = reader.try_read_into(i64::from(frame), &mut plane, &none).unwrap();
        c.integer(i64::from(read), "the frame is developed");
        let expected_hash: [u64; 4] = std::array::from_fn(|_| c.words.next());
        hashed_samples += plane.len();
        if expected_hash != plane_hash(&plane) {
            planes_that_differ.push(frame);
        }

        for index in (0..plane.len()).step_by(4099) {
            c.single(plane[index], &format!("luma sample {index} of frame {frame}"));
        }

        analysis.add_frame(&plane, &none, None).unwrap();
    }

    let tracked = analysis.path();
    c.integer(tracked.len() as i64, "the entries of the tracked path");
    for (frame, angles) in tracked.iter().enumerate() {
        c.angles(*angles, &format!("the tracked path at frame {frame}"));
    }

    // The end of `AnalyzeR5CAsync` and what `AnalyzeBothAsync` makes of its path.
    let trajectory = automatic_stabilization::r5c_trajectory(&analysis, source).unwrap();
    for (strength, what) in
        [(StabilizationStrength::Standard, "Standard"), (StabilizationStrength::PrioritizeStability, "Prioritize Stability")]
    {
        path(&mut c, &automatic_stabilization::apply_trajectory_correction(&trajectory, strength, &none, None).unwrap(), what);
    }

    println!(
        "{test_name} ({config}): {hashed_samples} luma samples of {} planes compared through their SHA-256, planes that differ: {planes_that_differ:?}",
        reference.stabilization_frames
    );
    c.finish(&format!("{test_name} ({config}, {} frames)", reference.stabilization_frames));
    assert!(planes_that_differ.is_empty(), "{test_name} ({config}): the luma planes of frames {planes_that_differ:?} differ");
}

/// The stabilization table of an installed EOS VR Utility when it is there.
#[test]
fn the_raw_stabilization_of_the_first_frames_with_verified_tables_is_that_of_the_csharp_engine() {
    compare_stabilization("the_raw_stabilization_of_the_first_frames_with_verified_tables_is_that_of_the_csharp_engine", "tables");
}

#[test]
fn the_raw_stabilization_of_the_first_frames_with_the_formulas_is_that_of_the_csharp_engine() {
    compare_stabilization("the_raw_stabilization_of_the_first_frames_with_the_formulas_is_that_of_the_csharp_engine", "formulas");
}

#[test]
fn the_raw_stabilization_of_the_first_frames_with_the_colour_model_is_that_of_the_csharp_engine() {
    compare_stabilization("the_raw_stabilization_of_the_first_frames_with_the_colour_model_is_that_of_the_csharp_engine", "model");
}

// ---- AutomaticStabilization.AnalyzeBothAsync on the whole clip ----

/// Develops every frame of the clip: runs on request only.
#[test]
fn the_raw_stabilization_of_the_whole_clip_is_that_of_the_csharp_engine() {
    const NAME: &str = "the_raw_stabilization_of_the_whole_clip_is_that_of_the_csharp_engine";
    if std::env::var(WHOLE_CLIP_VARIABLE).ok().as_deref() != Some("1") {
        println!("{NAME} skipped: runs with {WHOLE_CLIP_VARIABLE}=1 (it develops every frame of the clip).");
        return;
    }

    const CONFIG: &str = "tables";
    let file = format!("stabfull_{CONFIG}.bin");
    let Some(reference) = open(NAME, CONFIG, &file) else {
        return;
    };
    let (source, model) = (&reference.source, &reference.model);
    let mut progress: Vec<f64> = Vec::new();
    let (standard, stability) = automatic_stabilization::analyze_both_with_detection(
        source,
        model,
        StabilizationDetectionMode::PrioritizeSpeed,
        Some(&mut |value| progress.push(value)),
        &CancellationToken::none(),
    )
    .unwrap();
    let mut c = WordComparison::open(&Path::new(&reference.folder).join(&file));
    c.integer(i64::from(automatic_stabilization::can_analyze(source, model)), "CanAnalyze");
    for (result, what) in [(&standard, "Standard"), (&stability, "Prioritize Stability")] {
        c.integer(i64::from(result.is_some()), what);
        if let Some(result) = result {
            path(&mut c, result, what);
        }
    }

    c.integer(progress.len() as i64, "progress reports");
    for &value in &progress {
        c.number(value, "progress");
    }

    c.finish(&format!("{NAME} ({} frames)", standard.as_ref().map_or(0, StabilizationPath::frame_count)));
}
