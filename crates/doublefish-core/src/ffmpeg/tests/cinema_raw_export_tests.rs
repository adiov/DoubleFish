//! Not a port of a C# test file: written for the port. The C# tests have no export of a real
//! Cinema RAW Light clip through `Exporter.RunAsync`, so nothing else runs
//! `precise_export::run_raw_pipeline` (the development session feeding FFmpeg's encoder).
//!
//! It runs only when `DOUBLEFISH_TEST_R5C_CLIP` names a local EOS R5 C RF5.2mm Cinema RAW Light
//! clip and FFmpeg is installed; otherwise each test prints a note and returns. Each develops two 8K
//! frames.

use std::path::Path;
use std::process::{Command, Stdio};

use crate::api::{
    AudioMode, ConversionSettings, EncoderOptions, EncoderSpeed, ExportProgress, ExportRequest, ExportStage, ProjectionMode,
    RawDevelopmentSettings, TrimRange, VideoCodec,
};
use crate::calibration::{calibrated_settings, clip_calibration};
use crate::color::raw_color_tables;
use crate::ffmpeg::tests::ffmpeg_test_support::{probe_stream_fields, skip_because_ffmpeg_is_missing, tools};
use crate::ffmpeg::{cinema_raw_frame_source, exporter, media_probe};
use crate::support::test_support::ScratchFolder;
use crate::{CancellationToken, TimeSpan};

const CLIP_VARIABLE: &str = "DOUBLEFISH_TEST_R5C_CLIP";

/// The repository's copy of the shipped colour model (the tests keep the model out otherwise;
/// see `cinema_raw_oracle_tests`), when it is there.
pub(super) fn repository_model_path() -> Option<String> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("assets").join(raw_color_tables::COLOUR_MODEL_FILE_NAME);
    path.is_file().then(|| path.to_string_lossy().into_owned())
}

/// The number of pictures ffprobe decodes from the file.
pub(super) fn count_decoded_frames(path: &str) -> String {
    let output = Command::new(&tools().expect("FFmpeg was not found.").ffprobe_path)
        .args(["-v", "error", "-select_streams", "v:0", "-count_frames", "-show_entries", "stream=nb_read_frames", "-of", "default=noprint_wrappers=1:nokey=1", path])
        .stdin(Stdio::null())
        .output()
        .expect("ffprobe could not be started");
    assert!(output.status.success(), "ffprobe failed: {}", String::from_utf8_lossy(&output.stderr));
    String::from_utf8_lossy(&output.stdout).trim().to_string()
}

/// Exports the first two frames of the clip and checks what ffprobe reads back.
fn export_two_frames(name: &str, eye_size: i32, encoder: EncoderOptions, expected_codec: &str, expected_pixel_format: &str) {
    if skip_because_ffmpeg_is_missing(name) {
        return;
    }

    let Some(clip) = crate::support::test_support::file_text(CLIP_VARIABLE) else {
        println!("{name} skipped: {CLIP_VARIABLE} names no clip.");
        return;
    };

    let _state = raw_color_tables::test_state::exclusive();
    let _saved = raw_color_tables::test_state::SavedChoice::save();
    if let Some(model) = repository_model_path() {
        raw_color_tables::set_explicit_colour_model_path(Some(&model)).unwrap();
    }

    let none = CancellationToken::none();
    let source = media_probe::probe(&clip, &none).unwrap();
    assert!(cinema_raw_frame_source::is_cinema_raw(&source));
    let lens = clip_calibration::read(&clip, &source, &none).unwrap().model.unwrap();

    // IN <= t < OUT keeps the frames at 0 and at one frame time: 1.5 frame times end before the third.
    let out_point = TimeSpan::from_seconds(1.5 / source.frame_rate_fps());
    let settings = ConversionSettings {
        output_eye_size_pixels: eye_size,
        raw_development: Some(RawDevelopmentSettings::default()),
        trim: TrimRange::new(None, Some(out_point)),
        ..calibrated_settings::create(&source, &lens, ProjectionMode::Precise).unwrap()
    };

    let scratch = ScratchFolder::new("CinemaRawExportTests");
    let output_path = scratch.path_text_of("raw.mp4");
    let mut reports: Vec<ExportProgress> = Vec::new();
    let result = exporter::run(
        &ExportRequest::new(clip.clone(), output_path.clone(), settings, encoder),
        Some(&mut |report: &ExportProgress| reports.push(report.clone())),
        &none,
    )
    .unwrap();

    assert_eq!(2, result.frames_written);
    assert_eq!(Some(ExportStage::Done), reports.last().map(|report| report.stage));
    assert_eq!("2", count_decoded_frames(&output_path));
    let fields = probe_stream_fields(&output_path, "v:0", "codec_name,width,height,pix_fmt");
    assert_eq!(expected_codec, fields["codec_name"]);
    assert_eq!((eye_size * 2).to_string(), fields["width"]);
    assert_eq!(eye_size.to_string(), fields["height"]);
    assert_eq!(expected_pixel_format, fields["pix_fmt"]);
}

/// Ten-bit H.265 at a small size: the frames go through `FrameResampler` as 16-bit planes (the
/// last road of `run_raw_pipeline`).
#[test]
fn two_frames_of_a_cinema_raw_light_clip_are_exported_through_the_exporter() {
    let encoder = EncoderOptions {
        codec: VideoCodec::H265,
        bit_depth: 10,
        speed: EncoderSpeed::Fast,
        audio: AudioMode::None,
        ..EncoderOptions::default()
    };
    export_two_frames("two_frames_of_a_cinema_raw_light_clip_are_exported_through_the_exporter", 1024, encoder, "hevc", "yuv420p10le");
}

/// Eight-bit H.264 at 4096 x 2048: the viewing road of `run_raw_pipeline`, which samples RGB24 and
/// packs 4:2:0 itself. Cinema Gamut with Canon Log 2 is written in full range there (ffprobe's
/// `yuvj420p`).
#[test]
fn two_frames_of_a_cinema_raw_light_clip_are_exported_on_the_eight_bit_viewing_road() {
    let encoder = EncoderOptions {
        codec: VideoCodec::H264,
        bit_depth: 8,
        speed: EncoderSpeed::Fast,
        audio: AudioMode::None,
        ..EncoderOptions::default()
    };
    export_two_frames("two_frames_of_a_cinema_raw_light_clip_are_exported_on_the_eight_bit_viewing_road", 2048, encoder, "h264", "yuvj420p");
}