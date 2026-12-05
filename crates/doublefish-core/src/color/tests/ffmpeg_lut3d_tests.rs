//! Port of tests/DoubleFish.Core.Tests/Color/FFmpegLut3dTests.cs.
//!
//! Runs generated LUTs through the real FFmpeg lut3d filter. The test clip is one raw 10-bit
//! frame, 1024 pixels wide, whose luma equals the column number: column x holds 10-bit code x,
//! chroma is neutral. So the output pixel in column x shows exactly what FFmpeg makes of code
//! value x. Skipped when ffmpeg is not installed.

use super::ffmpeg_for_color_tests;
use super::lut_provider_tests::ALL_BUILT_INS;
use super::temporary_directory::TemporaryDirectory;
use crate::api::{BuiltInColorTransform, ColorTransform};
use crate::color::log_to_rec709_look::LogToRec709Look;
use crate::color::matrix3x3::Vector3;
use crate::color::{bt709_transfer_function, built_in_luts, log_to_rec709_lut_generator, lut_provider};

const RAMP_WIDTH_PIXELS: usize = 1024;
const RAMP_HEIGHT_PIXELS: usize = 2;
const NEUTRAL_CHROMA_CODE: u16 = 512;

const RAMP_FILE_NAME: &str = "ramp.yuv";
const LUT_FILE_NAME: &str = "lut.cube";
const OUTPUT_FILE_NAME: &str = "out.raw";

/// Largest allowed difference, in 10-bit codes, between FFmpeg's interpolated LUT output and the
/// exact formula. Measured worst case for the 33-point LUTs is 3.8 codes (0.4%), right at the
/// highlight knee where the curve bends most; the 65-point LUTs stay within 1.2 codes.
const MAX_INTERPOLATION_ERROR_CODES: f64 = 5.0;

/// Writes the ramp frame as planar yuv444p10le: Y plane, then U, then V, 16-bit little endian samples.
fn write_luma_ramp(path: &std::path::Path) {
    let samples_per_plane = RAMP_WIDTH_PIXELS * RAMP_HEIGHT_PIXELS;
    let mut bytes = Vec::with_capacity(samples_per_plane * 3 * 2);

    for _row in 0..RAMP_HEIGHT_PIXELS {
        for column in 0..RAMP_WIDTH_PIXELS {
            bytes.extend_from_slice(&(column as u16).to_le_bytes());
        }
    }

    for _chroma_sample in 0..samples_per_plane * 2 {
        bytes.extend_from_slice(&NEUTRAL_CHROMA_CODE.to_le_bytes());
    }

    std::fs::write(path, bytes).unwrap();
}

/// One row of 10-bit R, G, B codes read from FFmpeg's gbrp10le output (planes in the order G, B, R).
struct RgbRow {
    red: Vec<i32>,
    green: Vec<i32>,
    blue: Vec<i32>,
}

/// Applies a LUT to the ramp with FFmpeg and returns the first output row.
///
/// `folder`: working folder; receives the ramp, a copy of the LUT and the output. `lut_path`: the
/// .cube file to apply. `filters_before_lut`: filters that tag (or re-tag) the ramp before lut3d,
/// e.g. "setparams=range=pc:colorspace=bt709".
fn apply_lut_to_ramp(folder: &TemporaryDirectory, lut_path: &str, filters_before_lut: &str) -> RgbRow {
    write_luma_ramp(&folder.file(RAMP_FILE_NAME));
    std::fs::copy(lut_path, folder.file(LUT_FILE_NAME)).unwrap();

    ffmpeg_for_color_tests::run(
        folder.path(),
        &[
            "-f",
            "rawvideo",
            "-pix_fmt",
            "yuv444p10le",
            "-s",
            &format!("{RAMP_WIDTH_PIXELS}x{RAMP_HEIGHT_PIXELS}"),
            "-i",
            RAMP_FILE_NAME,
            "-vf",
            &format!("{filters_before_lut},lut3d={LUT_FILE_NAME}"),
            "-frames:v",
            "1",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "gbrp10le",
            OUTPUT_FILE_NAME,
        ],
    );

    let bytes = std::fs::read(folder.file(OUTPUT_FILE_NAME)).unwrap();
    let samples_per_plane = RAMP_WIDTH_PIXELS * RAMP_HEIGHT_PIXELS;
    assert_eq!(samples_per_plane * 3 * 2, bytes.len());

    let read_first_row_of_plane = |plane_index: usize| -> Vec<i32> {
        (0..RAMP_WIDTH_PIXELS)
            .map(|column| {
                let offset = (plane_index * samples_per_plane + column) * 2;
                i32::from(u16::from_le_bytes([bytes[offset], bytes[offset + 1]]))
            })
            .collect()
    };

    RgbRow { red: read_first_row_of_plane(2), green: read_first_row_of_plane(0), blue: read_first_row_of_plane(1) }
}

fn built_in_lut_path(built_in: BuiltInColorTransform, cache: &TemporaryDirectory, size: i32) -> String {
    lut_provider::get_lut_path_using_cache(&ColorTransform::from_built_in(built_in), &cache.path_text(), size)
        .unwrap()
        .expect("a path")
}

#[test]
fn every_built_in_lut_loads_in_ffmpeg_and_turns_a_grey_ramp_into_a_monotonic_neutral_ramp() {
    if ffmpeg_for_color_tests::skip_because_ffmpeg_is_missing(
        "every_built_in_lut_loads_in_ffmpeg_and_turns_a_grey_ramp_into_a_monotonic_neutral_ramp",
    ) {
        return;
    }

    let cache = TemporaryDirectory::new();

    for built_in in ALL_BUILT_INS {
        let work = TemporaryDirectory::new();
        let lut_path = built_in_lut_path(built_in, &cache, log_to_rec709_lut_generator::DEFAULT_SIZE);

        let output = apply_lut_to_ramp(&work, &lut_path, "setparams=range=pc:colorspace=bt709");

        for column in 0..RAMP_WIDTH_PIXELS {
            // Neutral in, neutral out (one code of rounding slack).
            assert!((-1..=1).contains(&(output.red[column] - output.green[column])));
            assert!((-1..=1).contains(&(output.blue[column] - output.green[column])));

            if column > 0 {
                assert!(
                    output.green[column] >= output.green[column - 1],
                    "{built_in:?}: output must not get darker from code {} to {column}.",
                    column - 1
                );
            }
        }

        assert_eq!(0, output.green[0]);
        assert!((960..=1023).contains(&output.green[RAMP_WIDTH_PIXELS - 1]));
    }
}

#[test]
fn full_range_tagged_input_reaches_the_lut_as_code_over_1023_so_ffmpeg_matches_the_maths() {
    if ffmpeg_for_color_tests::skip_because_ffmpeg_is_missing(
        "full_range_tagged_input_reaches_the_lut_as_code_over_1023_so_ffmpeg_matches_the_maths",
    ) {
        return;
    }

    let cache = TemporaryDirectory::new();
    let work = TemporaryDirectory::new();
    const BUILT_IN: BuiltInColorTransform = BuiltInColorTransform::CanonLog3CinemaGamutToRec709;
    let lut_path = built_in_lut_path(BUILT_IN, &cache, log_to_rec709_lut_generator::DEFAULT_SIZE);
    let look = LogToRec709Look::new(&built_in_luts::get_source_format(BUILT_IN).unwrap());

    let output = apply_lut_to_ramp(&work, &lut_path, "setparams=range=pc:colorspace=bt709");

    for (column, green) in output.green.iter().enumerate() {
        let code = column as f64 / 1023.0;
        let expected = look.convert(Vector3::new(code, code, code)).y * 1023.0;

        // Slack: the LUT has 33 points and FFmpeg interpolates between them.
        let difference = f64::from(*green) - expected;
        assert!(
            (-MAX_INTERPOLATION_ERROR_CODES..=MAX_INTERPOLATION_ERROR_CODES).contains(&difference),
            "column {column}: {difference}"
        );
    }

    // The published anchor, end to end: 18% grey (code 351) comes out at
    // the Rec.709 mid-grey level of about 41% (10-bit code 418).
    let mid_grey = bt709_transfer_function::encode(0.18) * 1023.0;
    let difference = f64::from(output.green[351]) - mid_grey;
    assert!((-MAX_INTERPOLATION_ERROR_CODES..=MAX_INTERPOLATION_ERROR_CODES).contains(&difference), "{difference}");
}

#[test]
fn limited_range_tagged_input_needs_setrange_pc_to_reach_the_lut_as_code_over_1023() {
    if ffmpeg_for_color_tests::skip_because_ffmpeg_is_missing(
        "limited_range_tagged_input_needs_setrange_pc_to_reach_the_lut_as_code_over_1023",
    ) {
        return;
    }

    let cache = TemporaryDirectory::new();
    let full_range_work = TemporaryDirectory::new();
    let overridden_work = TemporaryDirectory::new();
    let limited_range_work = TemporaryDirectory::new();
    let lut_path = built_in_lut_path(
        BuiltInColorTransform::CanonLog3Rec709ToRec709,
        &cache,
        log_to_rec709_lut_generator::DEFAULT_SIZE,
    );

    let full_range = apply_lut_to_ramp(&full_range_work, &lut_path, "setparams=range=pc:colorspace=bt709");
    let overridden = apply_lut_to_ramp(&overridden_work, &lut_path, "setparams=range=tv:colorspace=bt709,setrange=pc");
    let limited_range = apply_lut_to_ramp(&limited_range_work, &lut_path, "setparams=range=tv:colorspace=bt709");

    // With the override, a "tv" tagged clip is treated exactly like a "pc" tagged one.
    assert_eq!(full_range.green, overridden.green);

    // Without it, FFmpeg stretches 64..940 to 0..1 before the LUT: the
    // mid-grey code 351 reaches the LUT as about (351 - 64) / 876 = 0.328
    // instead of 0.343 and comes out clearly darker. This is the mistake
    // lut_provider::expects_full_range_code_values exists to prevent.
    assert!(
        limited_range.green[351] < full_range.green[351] - 15,
        "Expected a clearly darker mid-grey without the override, got {} vs {}.",
        limited_range.green[351],
        full_range.green[351]
    );
}

#[test]
fn high_precision_lut_also_loads_in_ffmpeg() {
    if ffmpeg_for_color_tests::skip_because_ffmpeg_is_missing("high_precision_lut_also_loads_in_ffmpeg") {
        return;
    }

    let cache = TemporaryDirectory::new();
    let work = TemporaryDirectory::new();
    let lut_path = built_in_lut_path(
        BuiltInColorTransform::CanonLog3Rec2020ToRec709,
        &cache,
        log_to_rec709_lut_generator::HIGH_PRECISION_SIZE,
    );

    let output = apply_lut_to_ramp(&work, &lut_path, "setparams=range=pc:colorspace=bt709");

    assert!(output.green[1023] > output.green[512] && output.green[512] > output.green[128]);
}
