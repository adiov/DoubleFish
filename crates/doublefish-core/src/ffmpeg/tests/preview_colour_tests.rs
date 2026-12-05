//! Port of tests/DoubleFish.Core.Tests/FFmpeg/PreviewColourTests.cs.
//!
//! The 8 bit RGB values a preview shows for a clip of one exactly known colour (see
//! `flat_clips`), without a LUT.
//!
//! The colour is Y 500, Cb 400, Cr 650 (10 bit, limited range). With the BT.709 matrix that is
//! R'G'B' (0.7403, 0.4490, 0.2658), in 8 bit (188.8, 114.5, 67.8). With BT.601 it would be about
//! (182, 110, 70).
//!
//! Two regressions:
//!
//! - A clip without a matrix tag was converted with FFmpeg's BT.601 default in the no-LUT
//!   preview, but with BT.709 as soon as any LUT was chosen, and players assume BT.709 for the
//!   exported HD file.
//! - The converter FFmpeg inserted for `-pix_fmt rgb24` rounded down: (187, 112, 66) instead of
//!   (189, 115, 68).

use crate::api::MediaInfo;
use crate::ffmpeg::preview_renderer;
use crate::ffmpeg::tests::ffmpeg_test_support;
use crate::support::test_support::{ffmpeg_for_geometry_tests, ScratchFolder};
use crate::{CancellationToken, TimeSpan};

// The helpers of tests/DoubleFish.Core.Tests/Projection/Support live in the tests of the
// `projection` module, which other modules cannot name; their files are compiled here once more.
// TODO(port): use `crate::projection::tests::support::flat_clips` once that module is `pub(crate)`.
#[allow(dead_code)]
#[path = "../../projection/tests/support/flat_clips.rs"]
pub(super) mod flat_clips;
#[allow(dead_code)]
#[path = "../../projection/tests/support/marker_frames.rs"]
mod marker_frames;

/// A graph with the real input and output labels that passes the picture through untouched.
const PASS_THROUGH_GRAPH: &str = "[0:v]null[vout]";

fn render_pass_through(clip: &MediaInfo) -> Vec<u8> {
    preview_renderer::render_graph_frame(
        ffmpeg_test_support::tools().unwrap(),
        clip,
        TimeSpan::ZERO,
        PASS_THROUGH_GRAPH,
        &CancellationToken::none(),
        true,
    )
    .unwrap()
}

#[test]
fn no_lut_preview_converts_with_bt709_exactly_also_when_the_clip_has_no_matrix_tag() {
    if ffmpeg_test_support::skip_because_ffmpeg_is_missing(
        "no_lut_preview_converts_with_bt709_exactly_also_when_the_clip_has_no_matrix_tag",
    ) {
        return;
    }

    for color_matrix in [Some("bt709"), None] {
        let scratch = ScratchFolder::new("PreviewColourTests");
        let clip = flat_clips::create(&scratch, "colour", 500, 400, 650, Some("tv"), color_matrix);

        let png = render_pass_through(&clip);

        let (red, green, blue) = read_centre_pixel(&scratch, &png);
        let got = format!("({red}, {green}, {blue})");
        assert!((red - 189).abs() <= 1 && (f64::from(green) - 114.5).abs() <= 1.0 && (blue - 68).abs() <= 1, "{got}");
    }
}

#[test]
fn no_lut_preview_of_a_clip_tagged_bt601_still_follows_its_tag() {
    if ffmpeg_test_support::skip_because_ffmpeg_is_missing("no_lut_preview_of_a_clip_tagged_bt601_still_follows_its_tag") {
        return;
    }

    // BT.601 limited: R'G'B' = (0.7133, 0.4300, 0.2748) -> (181.9, 109.7, 70.1).
    let scratch = ScratchFolder::new("PreviewColourTests");
    let clip = flat_clips::create(&scratch, "colour", 500, 400, 650, Some("tv"), Some("smpte170m"));

    let png = render_pass_through(&clip);

    let (red, green, blue) = read_centre_pixel(&scratch, &png);
    let got = format!("({red}, {green}, {blue})");
    assert!((red - 182).abs() <= 1 && (green - 110).abs() <= 1 && (blue - 70).abs() <= 1, "{got}");
}

/// Decodes the PNG with ffmpeg and returns the pixel in the middle of the picture.
fn read_centre_pixel(scratch: &ScratchFolder, png: &[u8]) -> (i32, i32, i32) {
    let (width, height) = ffmpeg_test_support::read_png_size(png);
    let png_path = scratch.path_text_of("preview.png");
    let raw_path = scratch.path_text_of("preview.rgb");
    std::fs::write(&png_path, png).unwrap();
    ffmpeg_for_geometry_tests::run(&["-i", &png_path, "-f", "rawvideo", "-pix_fmt", "rgb24", &raw_path]);

    let rgb = std::fs::read(&raw_path).unwrap();
    assert_eq!((width * height * 3) as usize, rgb.len());
    let index = ((((height / 2) * width) + (width / 2)) * 3) as usize;
    (i32::from(rgb[index]), i32::from(rgb[index + 1]), i32::from(rgb[index + 2]))
}
