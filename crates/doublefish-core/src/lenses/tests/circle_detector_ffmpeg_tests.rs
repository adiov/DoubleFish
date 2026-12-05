//! Port of tests/DoubleFish.Core.Tests/Lenses/CircleDetectorFFmpegTests.cs.
//!
//! `CircleDetector.DetectAsync` from end to end: a real video file, decoded and reduced by
//! ffmpeg, circles reported in source pixels.
//!
//! `circle_detector::detect` exists only with the `ffmpeg` feature, and so do these tests.

#![cfg(feature = "ffmpeg")]

use super::assert_in_range;
use crate::api::{EyeCircle, EyeCircles};
use crate::lenses::circle_detector;
use crate::support::test_support::{ffmpeg_for_geometry_tests, ScratchFolder};
use crate::{CancellationToken, TimeSpan};

const FRAME_WIDTH_PIXELS: i32 = 2560;
const FRAME_HEIGHT_PIXELS: i32 = 1280;

#[test]
fn detect_async_finds_the_circles_of_a_synthetic_clip_in_source_pixels() {
    if ffmpeg_for_geometry_tests::skip_because_ffmpeg_is_missing("detect_async_finds_the_circles_of_a_synthetic_clip_in_source_pixels") {
        return;
    }

    let truth = EyeCircles::new(EyeCircle::new(628.0, 655.0, 590.0), EyeCircle::new(1931.0, 622.0, 596.0));
    let scratch = ScratchFolder::new("CircleDetectorFFmpegTests");
    let clip_path = create_clip(&scratch, &truth);

    let found = circle_detector::detect(&clip_path, TimeSpan::from_seconds(0.1), &CancellationToken::none()).unwrap();

    println!("truth: {truth:?}");
    println!("found: {found:?}");

    // The frame is analysed at half size (1280 px wide), and the video codec softens the rim, so
    // allow two source pixels.
    assert_close(&truth.left, &found.left, 2.0);
    assert_close(&truth.right, &found.right, 2.0);
}

#[test]
fn detect_async_past_the_end_of_the_clip_reports_that_no_frame_was_decoded() {
    if ffmpeg_for_geometry_tests::skip_because_ffmpeg_is_missing("detect_async_past_the_end_of_the_clip_reports_that_no_frame_was_decoded") {
        return;
    }

    let circles = EyeCircles::new(EyeCircle::new(640.0, 640.0, 600.0), EyeCircle::new(1920.0, 640.0, 600.0));
    let scratch = ScratchFolder::new("CircleDetectorFFmpegTests");
    let clip_path = create_clip(&scratch, &circles);

    let outcome = circle_detector::detect(&clip_path, TimeSpan::from_seconds(30.0), &CancellationToken::none());

    assert!(matches!(&outcome, Err(error) if error.as_ffmpeg_failed().is_some()), "{outcome:?}");
}

#[track_caller]
fn assert_close(expected: &EyeCircle, actual: &EyeCircle, tolerance_pixels: f64) {
    assert_in_range(actual.center_x_pixels, expected.center_x_pixels - tolerance_pixels, expected.center_x_pixels + tolerance_pixels);
    assert_in_range(actual.center_y_pixels, expected.center_y_pixels - tolerance_pixels, expected.center_y_pixels + tolerance_pixels);
    assert_in_range(actual.radius_pixels, expected.radius_pixels - tolerance_pixels, expected.radius_pixels + tolerance_pixels);
}

/// Makes a half-second H.264 clip showing two lit discs (a moving test pattern inside each) on
/// black, like a dual fisheye recording.
fn create_clip(scratch: &ScratchFolder, circles: &EyeCircles) -> String {
    let path = scratch.path_text_of("dual-fisheye.mp4");

    // "geq" computes each pixel from a formula: keep the picture where the pixel is inside the
    // circle of its half of the frame, else black.
    let inside = |circle: &EyeCircle| {
        format!("lte(hypot(X+0.5-{},Y+0.5-{}),{})", circle.center_x_pixels, circle.center_y_pixels, circle.radius_pixels)
    };
    let mask = format!("if(lt(X,W/2),{},{})", inside(&circles.left), inside(&circles.right));
    let graph =
        format!("testsrc2=s={FRAME_WIDTH_PIXELS}x{FRAME_HEIGHT_PIXELS}:r=10,format=gray,geq=lum='lum(X,Y)*{mask}',format=yuv420p");

    ffmpeg_for_geometry_tests::run(&["-f", "lavfi", "-i", &graph, "-t", "0.5", "-c:v", "libx264", "-preset", "ultrafast", "-crf", "18", &path]);
    path
}
