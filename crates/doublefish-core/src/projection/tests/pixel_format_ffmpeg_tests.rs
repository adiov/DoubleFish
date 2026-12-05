//! Port of tests/DoubleFish.Core.Tests/Projection/PixelFormatFFmpegTests.cs.
//!
//! The graph must not damage colour, whatever pixel format the camera
//! recorded. Camera files store colour at reduced resolution (4:2:2 or
//! 4:2:0) and often with 10 bits, and FFmpeg's crop and pad filters have
//! restrictions there. (An earlier version of the graph cropped at odd
//! pixel offsets, which turned 10 bit 4:2:2 footage orange and green.)
//!
//! The test converts a frame of one flat colour, with circles placed at
//! deliberately awkward positions, and checks that the same colour comes out.

use super::support::marker_frames;
use crate::api::{ConversionSettings, EyeCalibration};
use crate::projection::filter_graph_builder::{self, OUTPUT_LABEL};
use crate::projection::filter_graph_purpose::FilterGraphPurpose;
use crate::support::test_support::{ffmpeg_for_geometry_tests, ScratchFolder};

const FRAME_WIDTH_PIXELS: i32 = 802;
const FRAME_HEIGHT_PIXELS: i32 = 402;
const EYE_SIZE_PIXELS: i32 = 256;

/// The flat colour of the test frame: a muted violet, so that all three channels differ.
const FRAME_COLOR: (i32, i32, i32) = (0x80, 0x60, 0xC0);

#[test]
fn export_keeps_the_colour_and_pads_with_black() {
    if ffmpeg_for_geometry_tests::skip_because_ffmpeg_is_missing("export_keeps_the_colour_and_pads_with_black") {
        return;
    }

    for (pixel_format, bit_depth) in
        [("yuv420p", 8), ("yuv422p", 8), ("yuv420p10le", 10), ("yuv422p10le", 10), ("yuv444p10le", 10), ("rgb24", 8)]
    {
        let (rgb, eye_size_pixels) = convert(pixel_format, bit_depth, FilterGraphPurpose::EXPORT);

        assert_colours(&rgb, eye_size_pixels, pixel_format);
    }
}

#[test]
fn preview_keeps_the_colour_and_pads_with_black() {
    if ffmpeg_for_geometry_tests::skip_because_ffmpeg_is_missing("preview_keeps_the_colour_and_pads_with_black") {
        return;
    }

    for (pixel_format, bit_depth) in [("yuv420p", 8), ("yuv422p10le", 10)] {
        let (rgb, eye_size_pixels) = convert(pixel_format, bit_depth, FilterGraphPurpose::preview(200).unwrap());

        assert_eq!(100, eye_size_pixels);
        assert_colours(&rgb, eye_size_pixels, pixel_format);
    }
}

/// Returns the picture and the eye size (the C# `out int eyeSizePixels`).
fn convert(pixel_format: &str, bit_depth: i32, purpose: FilterGraphPurpose) -> (Vec<u8>, i32) {
    // Odd, fractional centres and radii. The circle in the right half
    // reaches about 40 px below the frame, so its crop needs padding.
    let settings = ConversionSettings {
        left_eye: EyeCalibration::new(201.4, 199.6, 187.3, 190.0),
        right_eye: EyeCalibration::new(599.2, 240.9, 201.7, 190.0),
        swap_eyes: false,
        output_eye_size_pixels: EYE_SIZE_PIXELS,
        ..ConversionSettings::default()
    };
    let source = marker_frames::create_source(FRAME_WIDTH_PIXELS, FRAME_HEIGHT_PIXELS, pixel_format, bit_depth, Some("bt709"));
    let graph = filter_graph_builder::build(&source, &settings, purpose, None, false).unwrap();
    let eye_size_pixels = filter_graph_builder::get_output_eye_size_pixels(&settings, purpose);

    let scratch = ScratchFolder::new("PixelFormatFFmpegTests");
    let output_path = scratch.path_text_of("out.rgb");
    let color_source = format!(
        "color=c=0x{:02X}{:02X}{:02X}:s={FRAME_WIDTH_PIXELS}x{FRAME_HEIGHT_PIXELS},format={pixel_format}",
        FRAME_COLOR.0, FRAME_COLOR.1, FRAME_COLOR.2
    );
    ffmpeg_for_geometry_tests::run(&[
        "-f",
        "lavfi",
        "-i",
        &color_source,
        "-filter_complex",
        &graph,
        "-map",
        OUTPUT_LABEL,
        "-frames:v",
        "1",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        &output_path,
    ]);

    let rgb = std::fs::read(&output_path).unwrap();
    assert_eq!((2 * eye_size_pixels * eye_size_pixels * 3) as usize, rgb.len());
    (rgb, eye_size_pixels)
}

fn assert_colours(rgb: &[u8], eye_size_pixels: i32, pixel_format: &str) {
    let middle = eye_size_pixels / 2;

    // Centre of each eye, and a point 60 degrees to the side: the frame colour.
    let sideways = middle + (eye_size_pixels / 3);
    assert_pixel(rgb, eye_size_pixels, middle, middle, FRAME_COLOR, pixel_format);
    assert_pixel(rgb, eye_size_pixels, sideways, middle, FRAME_COLOR, pixel_format);
    assert_pixel(rgb, eye_size_pixels, eye_size_pixels + middle, middle, FRAME_COLOR, pixel_format);
    assert_pixel(rgb, eye_size_pixels, eye_size_pixels + sideways, middle, FRAME_COLOR, pixel_format);

    // Straight down in the right half's eye lies beyond the bottom of
    // the frame: the padding, which must be black (not green, as zeroed
    // YUV planes would be).
    assert_pixel(rgb, eye_size_pixels, eye_size_pixels + middle, eye_size_pixels - 3, (0, 0, 0), pixel_format);
}

#[track_caller]
fn assert_pixel(rgb: &[u8], eye_size_pixels: i32, column: i32, row: i32, expected: (i32, i32, i32), pixel_format: &str) {
    const TOLERANCE: i32 = 6; // YUV round trips are not bit exact
    let index = (((row * 2 * eye_size_pixels) + column) * 3) as usize;
    let place = format!(
        "{pixel_format}, pixel ({column}, {row}): got ({}, {}, {}), expected ({}, {}, {})",
        rgb[index],
        rgb[index + 1],
        rgb[index + 2],
        expected.0,
        expected.1,
        expected.2
    );
    assert!((i32::from(rgb[index]) - expected.0).abs() <= TOLERANCE, "{place}");
    assert!((i32::from(rgb[index + 1]) - expected.1).abs() <= TOLERANCE, "{place}");
    assert!((i32::from(rgb[index + 2]) - expected.2).abs() <= TOLERANCE, "{place}");
}
