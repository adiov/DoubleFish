//! Port of tests/DoubleFish.Core.Tests/Projection/LensMaskFFmpegTests.cs.
//!
//! Outside a lens's field of view the output must be black, whatever the
//! sensor recorded there.
//!
//! Regression: FFmpeg's v360 takes the whole cropped square for fisheye
//! picture and repeats its edge pixels beyond it. With a 144 degree lens (or
//! a rotated 190 degree one) the output showed the square's corners and a
//! smear of its edges instead of black. The test frame is plain white
//! everywhere, the worst case: every output pixel that is not black comes
//! from the source.

use super::support::marker_frames;
use crate::api::{ConversionSettings, EyeCalibration, MediaInfo, Rotation};
use crate::projection::filter_graph_builder::{self, OUTPUT_LABEL};
use crate::projection::filter_graph_purpose::FilterGraphPurpose;
use crate::projection::mask_pixel_format::MaskPixelFormat;
use crate::support::test_support::{ffmpeg_for_geometry_tests, ScratchFolder};

const FRAME_WIDTH_PIXELS: i32 = 800;
const FRAME_HEIGHT_PIXELS: i32 = 400;
const EYE_SIZE_PIXELS: i32 = 180; // one output pixel per degree
const FRAME_COUNT: i32 = 4;

#[test]
fn lens_of_144_degrees_is_white_inside_its_field_of_view_and_black_outside() {
    if ffmpeg_for_geometry_tests::skip_because_ffmpeg_is_missing(
        "lens_of_144_degrees_is_white_inside_its_field_of_view_and_black_outside",
    ) {
        return;
    }

    for (pixel_format, bit_depth, color_range) in [
        ("yuv420p", 8, Some("tv")),
        ("yuv420p", 8, Some("pc")),
        ("yuvj420p", 8, None),
        ("yuv422p10le", 10, Some("tv")),
        ("yuv422p10le", 10, Some("pc")),
        ("yuv444p12le", 12, Some("tv")),
        ("rgb24", 8, None),
        ("gray", 8, None),
        ("nv12", 8, Some("tv")),
    ] {
        let settings = create_settings(144.0, Rotation::NONE);

        let gray = convert(pixel_format, bit_depth, color_range, &settings, FilterGraphPurpose::EXPORT);

        for frame in 0..FRAME_COUNT {
            // Centre and 60 degrees to the side: inside the 72 degree half angle.
            assert_level(&gray, frame, 90, 90, true, pixel_format);
            assert_level(&gray, frame, 90 + 60, 90, true, pixel_format);
            assert_level(&gray, frame, 180 + 90, 90 - 60, true, pixel_format);

            // 80 degrees to the side, and the corner: outside.
            assert_level(&gray, frame, 90 + 80, 90, false, pixel_format);
            assert_level(&gray, frame, 90, 90 + 80, false, pixel_format);
            assert_level(&gray, frame, 2, 2, false, pixel_format);
            assert_level(&gray, frame, 180 + 177, 177, false, pixel_format);
        }
    }
}

#[test]
fn lens_190_degrees_turned_by_30_is_black_where_the_output_looks_past_the_lens() {
    if ffmpeg_for_geometry_tests::skip_because_ffmpeg_is_missing(
        "lens_190_degrees_turned_by_30_is_black_where_the_output_looks_past_the_lens",
    ) {
        return;
    }

    // The view is turned 30 degrees to the right, so its right edge looks
    // 120 degrees off the lens axis; the lens sees 95.
    let settings = create_settings(190.0, Rotation::new(30.0, 0.0, 0.0));

    let gray = convert("yuv420p", 8, Some("tv"), &settings, FilterGraphPurpose::EXPORT);

    assert_level(&gray, 0, 90, 90, true, "yuv420p"); // 30 degrees off axis
    assert_level(&gray, 0, 90 + 60, 90, true, "yuv420p"); // 90 degrees
    assert_level(&gray, 0, 90 + 70, 90, false, "yuv420p"); // 100 degrees
    assert_level(&gray, 0, 90 + 87, 90, false, "yuv420p"); // 117 degrees
    assert_level(&gray, 0, 3, 90, true, "yuv420p"); // 57 degrees on the other side
}

#[test]
fn preview_is_masked_like_the_export() {
    if ffmpeg_for_geometry_tests::skip_because_ffmpeg_is_missing("preview_is_masked_like_the_export") {
        return;
    }

    let settings = ConversionSettings { output_eye_size_pixels: 720, ..create_settings(144.0, Rotation::NONE) };

    let gray = convert("yuv422p10le", 10, Some("pc"), &settings, FilterGraphPurpose::preview(2 * EYE_SIZE_PIXELS).unwrap());

    assert_level(&gray, 0, 90 + 60, 90, true, "preview");
    assert_level(&gray, 0, 90 + 80, 90, false, "preview");
    assert_level(&gray, 0, 2, 2, false, "preview");
}

#[test]
fn mask_pixel_format_keeps_camera_formats_and_knows_their_black() {
    for (source_pixel_format, color_range, expected_name, expected_black, expected_neutral, expected_max) in [
        ("yuv420p", Some("tv"), "yuv420p", 16, 128, 255),
        ("yuv420p", None, "yuv420p", 16, 128, 255), // FFmpeg treats untagged video as limited range
        ("yuv420p", Some("pc"), "yuv420p", 0, 128, 255),
        ("yuvj422p", None, "yuvj422p", 0, 128, 255), // full range by definition of the format
        ("yuv422p10le", Some("tv"), "yuv422p10le", 64, 512, 1023),
        ("yuv444p12le", Some("pc"), "yuv444p12le", 0, 2048, 4095),
        ("gray", None, "gray", 0, 128, 255),
        ("rgb24", None, "gbrp", 0, 128, 255),
        ("gbrp10le", None, "gbrp10le", 0, 512, 1023),
        ("nv12", Some("tv"), "yuv444p", 16, 128, 255), // not planar: converted
        ("p010le", Some("tv"), "yuv444p10le", 64, 512, 1023),
        ("yuv420p10be", Some("tv"), "yuv444p10le", 64, 512, 1023),
    ] {
        let bit_depth = match expected_max {
            255 => 8,
            1023 => 10,
            _ => 12,
        };
        let source = MediaInfo {
            color_range: color_range.map(str::to_string),
            ..marker_frames::create_source(800, 400, source_pixel_format, bit_depth, None)
        };

        let format = MaskPixelFormat::for_source(&source);

        assert_eq!(expected_name, format.name, "{source_pixel_format} {color_range:?}");
        assert_eq!(expected_black, format.black_code_value(), "{source_pixel_format} {color_range:?}");
        assert_eq!(expected_neutral, format.neutral_chroma_code_value(), "{source_pixel_format} {color_range:?}");
        assert_eq!(expected_max, format.max_code_value(), "{source_pixel_format} {color_range:?}");
    }
}

fn create_settings(fov_degrees: f64, horizon: Rotation) -> ConversionSettings {
    ConversionSettings {
        left_eye: EyeCalibration::new(200.4, 199.7, 190.0, fov_degrees),
        right_eye: EyeCalibration::new(600.0, 200.0, 190.0, fov_degrees),
        swap_eyes: false,
        horizon,
        output_eye_size_pixels: EYE_SIZE_PIXELS,
        ..ConversionSettings::default()
    }
}

/// Converts a few frames of plain white and returns all output frames as 8 bit grey levels.
fn convert(
    pixel_format: &str,
    bit_depth: i32,
    color_range: Option<&str>,
    settings: &ConversionSettings,
    purpose: FilterGraphPurpose,
) -> Vec<u8> {
    let source = MediaInfo {
        color_range: color_range.map(str::to_string),
        ..marker_frames::create_source(FRAME_WIDTH_PIXELS, FRAME_HEIGHT_PIXELS, pixel_format, bit_depth, Some("bt709"))
    };
    let graph = filter_graph_builder::build(&source, settings, purpose, None, false).unwrap();
    assert!(graph.contains("maskedmerge"), "{graph}");

    // The frames are tagged the way the stand-in MediaInfo says, so that
    // the graph's idea of black is the one the final conversion uses.
    let range_tag = color_range.map_or_else(String::new, |range| format!(",setrange={range}"));
    let white_source = format!("color=c=white:s={FRAME_WIDTH_PIXELS}x{FRAME_HEIGHT_PIXELS}:r=10,format={pixel_format}{range_tag}");

    let scratch = ScratchFolder::new("LensMaskFFmpegTests");
    let output_path = scratch.path_text_of("out.gray");
    ffmpeg_for_geometry_tests::run(&[
        "-f",
        "lavfi",
        "-i",
        &white_source,
        "-filter_complex",
        &graph,
        "-map",
        OUTPUT_LABEL,
        "-frames:v",
        &FRAME_COUNT.to_string(),
        "-f",
        "rawvideo",
        "-pix_fmt",
        "gray",
        &output_path,
    ]);

    // Every requested frame must arrive: the mask is a one-frame input
    // and must neither end the output early nor hold it up.
    let gray = std::fs::read(&output_path).unwrap();
    assert_eq!((FRAME_COUNT * 2 * EYE_SIZE_PIXELS * EYE_SIZE_PIXELS) as usize, gray.len());
    gray
}

#[track_caller]
fn assert_level(gray: &[u8], frame: i32, column: i32, row: i32, expect_white: bool, case_name: &str) {
    let frame_width_pixels = 2 * EYE_SIZE_PIXELS;
    let level = i32::from(gray[((frame * frame_width_pixels * EYE_SIZE_PIXELS) + (row * frame_width_pixels) + column) as usize]);
    let place = format!("{case_name}, frame {frame}, pixel ({column}, {row}): level {level}");
    if expect_white {
        assert!(level >= 225, "{place}, expected white");
    } else {
        assert!(level <= 2, "{place}, expected black");
    }
}
