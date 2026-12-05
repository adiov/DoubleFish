//! Port of tests/DoubleFish.Core.Tests/FFmpeg/VideoParallaxTests.cs.
//!
//! The test runs FFmpeg; like the C# `[FFmpegFact]` it prints a note and returns when FFmpeg is
//! not installed.
//!
//! Not ported:
//! - `RawSourcePreviewChecksParallaxCalibrationForEitherOpticalCorrection`: it runs the preview
//!   command of the command-line program (`DoubleFish.Cli`), which is another crate.

use crate::api::{CalibrationSource, FactoryLensModel, MediaInfo};
use crate::calibration::factory_lens_defaults;
use crate::corrections::automatic_parallax;
use crate::corrections::Error;
use crate::ffmpeg::{ffmpeg_installation, ffmpeg_process, media_probe};
use crate::{CancellationToken, TimeSpan};

/// `SyntheticClipFixture.NewOutputPath`: a path in a folder of this test process that no file has yet.
fn new_output_path(name: &str) -> String {
    let folder = std::env::temp_dir().join(format!("doublefish-corrections-tests-{}", std::process::id()));
    std::fs::create_dir_all(&folder).expect("the folder for test output can be made");
    folder.join(name).to_string_lossy().into_owned()
}

#[test]
fn calibrated_video_decodes_without_a_sidecar_and_rejects_featureless_frames() {
    const NAME: &str = "calibrated_video_decodes_without_a_sidecar_and_rejects_featureless_frames";
    let Some(tools) = ffmpeg_installation::try_locate() else {
        println!("{NAME} skipped: FFmpeg (ffmpeg and ffprobe) was not found on this machine.");
        return;
    };
    let none = CancellationToken::none();
    let path = new_output_path("video-parallax.mp4");
    let arguments = [
        "-hide_banner",
        "-loglevel",
        "error",
        "-nostdin",
        "-y",
        "-f",
        "lavfi",
        "-i",
        "color=c=gray:size=2048x960:rate=25:duration=0.2",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        path.as_str(),
    ]
    .map(str::to_string);
    let run = ffmpeg_process::run_and_capture_output(&tools.ffmpeg_path, &arguments, &none).unwrap();
    assert_eq!(0, run.exit_code, "ffmpeg failed: {}", run.standard_error);
    let source = media_probe::probe(&path, &none).unwrap();
    let lens = FactoryLensModel {
        source: CalibrationSource::ClipMetadata,
        ..factory_lens_defaults::create_model(factory_lens_defaults::rf_s_39mm_dual_fisheye(), source.width, source.height, None, None)
            .unwrap()
    };

    assert!(automatic_parallax::supports_video(&source, &lens));
    assert!(!automatic_parallax::supports_video(
        &source,
        &FactoryLensModel { source: CalibrationSource::LensDefault, ..lens.clone() }
    ));
    assert!(automatic_parallax::estimate_for(&source, &lens, TimeSpan::ZERO, &none).unwrap().is_none());
    let missing_video = MediaInfo { path: new_output_path("video-parallax-missing.mp4"), ..source.clone() };
    match automatic_parallax::estimate_for(&missing_video, &lens, TimeSpan::ZERO, &none) {
        Err(Error::Api(crate::api::Error::FFmpegFailed { message, .. })) => {
            assert!(message.starts_with("FFmpeg could not decode the frame for parallax analysis (exit code "), "{message}");
        }
        other => panic!("an FFmpegFailedException was expected, not {other:?}"),
    }

    let _ = std::fs::remove_file(&path);
}
