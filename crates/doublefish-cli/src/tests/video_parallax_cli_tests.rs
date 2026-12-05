//! Port of the command-line test of tests/DoubleFish.Core.Tests/FFmpeg/VideoParallaxTests.cs
//! (`RawSourcePreviewChecksParallaxCalibrationForEitherOpticalCorrection`). Needs FFmpeg.

use doublefish_core::CancellationToken;

use super::test_support::{ffmpeg_or_skip, run_ffmpeg, usage_message, TemporaryDirectory};
use crate::commands::preview_command;

#[test]
fn raw_source_preview_checks_parallax_calibration_for_either_optical_correction() {
    let Some(tools) = ffmpeg_or_skip("raw_source_preview_checks_parallax_calibration_for_either_optical_correction") else {
        return;
    };

    // Probing an ordinary container with the CRM suffix exercises the RAW command before development.
    let folder = TemporaryDirectory::new();
    let silent_clip = folder.file("silent.mp4");
    // `SyntheticClipFixture.SilentClipPath`: H.264 4:2:0 8 bit, 25 fps, no colour tags, no audio.
    run_ffmpeg(
        &tools,
        &[
            "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
            "-f", "lavfi", "-i", "testsrc2=size=640x320:rate=25:duration=3,format=yuv420p",
            "-c:v", "libx264", "-preset", "ultrafast", "-g", "25",
            &silent_clip,
        ],
    );
    let path = folder.file("source.CRM");
    let preview = folder.file("preview.png");
    std::fs::copy(&silent_clip, &path).unwrap();

    for optics in ["--raw-chromatic-aberration", "--raw-peripheral-illumination"] {
        let message = usage_message(preview_command::run(
            &[path.as_str(), preview.as_str(), "--source", "--auto-parallax", "--calibration", "preset", optics],
            &CancellationToken::none(),
        ));
        assert!(message.contains("requires the source's stereo lens calibration"), "{message}");
    }

    assert!(!std::path::Path::new(&preview).exists());
}
