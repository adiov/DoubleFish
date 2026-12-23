//! Port of tests/DoubleFish.Core.Tests/FFmpeg/ExportJobRunnerTests.cs.
//!
//! Runs real exports through `export_job_runner` with a stand-in filter graph (a plain scale to
//! 512 x 256), then inspects the written files with ffprobe. This covers everything the exporter
//! does around FFmpeg: the command for each codec, trim, audio, colour tags, progress, the
//! temporary file, cancellation and failure. The real geometry graph and the real metadata writer
//! belong to other modules and are replaced here.

use std::path::Path;
use std::time::Duration;

use crate::api::{
    self, AudioMode, BuiltInColorTransform, ColorTransform, ConversionSettings, EncoderOptions, EncoderSpeed, ExportProgress,
    ExportRequest, ExportResult, ExportStage, EyeCalibration, MediaInfo, RateControlMode, SettingsProblem, TrimRange, VideoCodec,
};
use crate::ffmpeg::export_progress_calculator::ExportProgressCalculator;
use crate::ffmpeg::tests::ffmpeg_test_support::{
    probe_stream_fields, skip_because_ffmpeg_is_missing, skip_because_nvenc_is_not_usable, tools, SyntheticClipFixture,
};
use crate::ffmpeg::{export_job_runner, exporter, media_probe, Error, Result};
use crate::metadata::{vr180_metadata_injector, vr180_metadata_reader};
use crate::{CancellationToken, CancellationTokenSource, TimeSpan};

const STAND_IN_GRAPH: &str = "[0:v]scale=512:256[vout]";

/// Like [`STAND_IN_GRAPH`] but ending in RGB, as a graph with a LUT does.
const STAND_IN_RGB_GRAPH: &str = "[0:v]scale=512:256,format=gbrp10le[vout]";

/// Repeats the first second of the clip for ever: an export that only ends when cancelled.
const ENDLESS_GRAPH: &str = "[0:v]loop=loop=-1:size=25:start=0,scale=512:256[vout]";

/// Records what the metadata step was asked to do, without touching the file.
#[derive(Default)]
struct RecordingInjector {
    paths: Vec<String>,
    file_existed_when_called: bool,
}

impl RecordingInjector {
    fn inject(&mut self, path: &str) -> Result<()> {
        self.paths.push(path.to_string());
        self.file_existed_when_called = std::fs::metadata(path).is_ok_and(|file| file.is_file() && file.len() > 0);
        Ok(())
    }
}

fn clips() -> &'static SyntheticClipFixture {
    SyntheticClipFixture::shared()
}

fn create_settings(trim: Option<TrimRange>, color: Option<ColorTransform>) -> ConversionSettings {
    ConversionSettings {
        left_eye: EyeCalibration::new(160.0, 160.0, 150.0, 190.0),
        right_eye: EyeCalibration::new(480.0, 160.0, 150.0, 190.0),
        output_eye_size_pixels: 256,
        trim: trim.unwrap_or(TrimRange::WHOLE_CLIP),
        color: color.unwrap_or_else(ColorTransform::none),
        ..ConversionSettings::default()
    }
}

fn probe(path: &str) -> MediaInfo {
    media_probe::probe(path, &CancellationToken::none()).unwrap()
}

fn export_with(
    input_path: &str,
    output_path: &str,
    encoder: EncoderOptions,
    settings: Option<ConversionSettings>,
    graph: &str,
    overwrite: bool,
) -> Result<(ExportResult, Vec<ExportProgress>, RecordingInjector)> {
    let source = probe(input_path);
    let request = ExportRequest {
        overwrite_existing_output: overwrite,
        ..ExportRequest::new(input_path, output_path, settings.unwrap_or_else(|| create_settings(None, None)), encoder)
    };
    let mut reports: Vec<ExportProgress> = Vec::new();
    let mut injector = RecordingInjector::default();

    let result = export_job_runner::run(
        tools().unwrap(),
        &source,
        &request,
        graph,
        &mut |path| injector.inject(path),
        Some(&mut |report: &ExportProgress| reports.push(report.clone())),
        &CancellationToken::none(),
        None,
    )?;

    Ok((result, reports, injector))
}

fn export(input_path: &str, output_path: &str, encoder: EncoderOptions) -> (ExportResult, Vec<ExportProgress>, RecordingInjector) {
    export_with(input_path, output_path, encoder, None, STAND_IN_GRAPH, false).unwrap()
}

/// The temporary files an export of `output_path` may have left behind.
fn find_partial_files(output_path: &str) -> Vec<String> {
    let path = Path::new(output_path);
    let prefix = format!("{}.partial-", path.file_stem().unwrap().to_string_lossy());
    let mut files: Vec<String> = std::fs::read_dir(path.parent().unwrap())
        .unwrap()
        .map(|entry| entry.unwrap())
        .filter(|entry| entry.file_name().to_string_lossy().starts_with(&prefix) && entry.path().is_file())
        .map(|entry| entry.path().to_string_lossy().into_owned())
        .collect();
    files.sort();
    files
}

fn parse_seconds(text: &str) -> f64 {
    text.parse().unwrap()
}

#[track_caller]
fn assert_in_range(actual: f64, low: f64, high: f64) {
    assert!((low..=high).contains(&actual), "{actual} is not in the range {low} to {high}");
}

fn file_length(path: &str) -> i64 {
    std::fs::metadata(path).unwrap().len() as i64
}

#[track_caller]
fn invalid_settings_problems(error: &Error) -> &[SettingsProblem] {
    match error {
        Error::Api(api::Error::InvalidSettings { problems }) => problems,
        other => panic!("expected InvalidSettings, got {other:?}"),
    }
}

/// Message, kept file path and "metadata written" of an `ExportNotFinalized` error.
#[track_caller]
fn export_not_finalized(error: &Error) -> (&str, &str, bool) {
    match error {
        Error::Api(api::Error::ExportNotFinalized { message, kept_file_path, vr180_metadata_written, .. }) => {
            (message, kept_file_path, *vr180_metadata_written)
        }
        other => panic!("expected ExportNotFinalized, got {other:?}"),
    }
}

fn h264(audio: AudioMode) -> EncoderOptions {
    EncoderOptions { codec: VideoCodec::H264, audio, ..EncoderOptions::default() }
}

// ------------------------------------------------------ the happy path

#[test]
fn export_h264_writes_the_file_reports_progress_and_cleans_up() {
    if skip_because_ffmpeg_is_missing("export_h264_writes_the_file_reports_progress_and_cleans_up") {
        return;
    }

    let output_path = clips().new_output_path(".mp4");
    let encoder = EncoderOptions { codec: VideoCodec::H264, bit_depth: 8, audio: AudioMode::Copy, ..EncoderOptions::default() };

    let (result, reports, injector) = export(&clips().ten_bit_clip_with_audio_path, &output_path, encoder);

    // The file.
    assert!(Path::new(&output_path).is_file());
    assert!(find_partial_files(&output_path).is_empty());
    let video = probe_stream_fields(&output_path, "v:0", "codec_name,width,height,pix_fmt,duration,avg_frame_rate");
    assert_eq!("h264", video["codec_name"]);
    assert_eq!("512", video["width"]);
    assert_eq!("256", video["height"]);
    assert_eq!("30000/1001", video["avg_frame_rate"]);
    assert_in_range(parse_seconds(&video["duration"]), 2.9, 3.1);

    // The source is full range, so 8 bit 4:2:0 full range ("yuvj420p" is
    // FFmpeg's name for exactly that).
    assert_eq!("yuvj420p", video["pix_fmt"]);

    let audio = probe_stream_fields(&output_path, "a:0", "codec_name,sample_rate");
    assert_eq!("aac", audio["codec_name"]);
    assert_eq!("48000", audio["sample_rate"]);

    // The result.
    assert_eq!(output_path, result.output_path);
    assert!((89..=90).contains(&result.frames_written));
    assert_eq!(file_length(&output_path), result.file_size_bytes);
    assert!(result.vr180_metadata_written);
    assert!(result.elapsed > TimeSpan::ZERO);

    // The metadata step saw the finished temporary file, before the rename.
    assert_eq!(1, injector.paths.len());
    let injected_path = &injector.paths[0];
    assert!(injected_path.contains(".partial-"));
    assert!(injected_path.ends_with(".mp4"));
    assert!(injector.file_existed_when_called);

    // The progress: encoding, then metadata, then done; never backwards.
    assert_eq!(ExportStage::Encoding, reports[0].stage);
    assert_eq!(ExportStage::WritingMetadata, reports[reports.len() - 2].stage);
    assert_eq!(ExportStage::Done, reports[reports.len() - 1].stage);
    assert_eq!(1.0, reports[reports.len() - 1].fraction);
    assert_eq!(1, reports.iter().filter(|report| report.stage == ExportStage::Done).count());
    for index in 1..reports.len() {
        assert!(reports[index].fraction >= reports[index - 1].fraction, "The fraction went backwards.");
        assert!(reports[index].stage as i32 >= reports[index - 1].stage as i32, "The stage went backwards.");
    }

    let last_encoding = reports.iter().rev().find(|report| report.stage == ExportStage::Encoding).unwrap();
    assert_in_range(last_encoding.fraction, 0.9, ExportProgressCalculator::ENCODING_FRACTION_LIMIT);
    assert!((89..=90).contains(&last_encoding.total_frames));
    assert!((89..=90).contains(&last_encoding.frames_done));
}

#[test]
fn export_h265_ten_bit_is_tagged_hvc1_and_keeps_the_source_colour_tags() {
    if skip_because_ffmpeg_is_missing("export_h265_ten_bit_is_tagged_hvc1_and_keeps_the_source_colour_tags") {
        return;
    }

    let output_path = clips().new_output_path(".mp4");
    let encoder = EncoderOptions {
        codec: VideoCodec::H265,
        bit_depth: 10,
        audio: AudioMode::None,
        speed: EncoderSpeed::Fast,
        ..EncoderOptions::default()
    };

    export(&clips().ten_bit_clip_with_audio_path, &output_path, encoder);

    let video = probe_stream_fields(
        &output_path,
        "v:0",
        "codec_name,codec_tag_string,pix_fmt,color_range,color_space,color_transfer,color_primaries",
    );
    assert_eq!("hevc", video["codec_name"]);
    assert_eq!("hvc1", video["codec_tag_string"]);
    assert_eq!("yuv420p10le", video["pix_fmt"]);
    assert_eq!("pc", video["color_range"]);
    assert_eq!("bt709", video["color_space"]);
    assert_eq!("bt709", video["color_transfer"]);
    assert_eq!("bt709", video["color_primaries"]);
}

#[test]
fn export_h265_nvenc_ten_bit_is_tagged_hvc1() {
    if skip_because_nvenc_is_not_usable("export_h265_nvenc_ten_bit_is_tagged_hvc1") {
        return;
    }

    let output_path = clips().new_output_path(".mp4");
    let encoder =
        EncoderOptions { codec: VideoCodec::H265Nvenc, bit_depth: 10, audio: AudioMode::None, ..EncoderOptions::default() };

    export(&clips().ten_bit_clip_with_audio_path, &output_path, encoder);

    let video = probe_stream_fields(&output_path, "v:0", "codec_name,codec_tag_string,pix_fmt,color_range,color_primaries");
    assert_eq!("hevc", video["codec_name"]);
    assert_eq!("hvc1", video["codec_tag_string"]);
    assert_eq!("yuv420p10le", video["pix_fmt"]);
    assert_eq!("pc", video["color_range"]);
    assert_eq!("bt709", video["color_primaries"]);
}

#[test]
fn export_h265_nvenc_eight_bit_with_bitrate_works() {
    if skip_because_nvenc_is_not_usable("export_h265_nvenc_eight_bit_with_bitrate_works") {
        return;
    }

    let output_path = clips().new_output_path(".mov");
    let encoder = EncoderOptions {
        codec: VideoCodec::H265Nvenc,
        bit_depth: 8,
        rate_control: RateControlMode::TargetBitrate,
        video_bitrate_kbps: 2000,
        speed: EncoderSpeed::Fast,
        audio: AudioMode::Aac,
        ..EncoderOptions::default()
    };

    export(&clips().ten_bit_clip_with_audio_path, &output_path, encoder);

    let video = probe_stream_fields(&output_path, "v:0", "codec_name,pix_fmt");
    assert_eq!("hevc", video["codec_name"]);
    assert!(video["pix_fmt"].starts_with("yuv"));
}

#[test]
fn export_pro_res_writes_422_hq_ten_bit_into_mov() {
    if skip_because_ffmpeg_is_missing("export_pro_res_writes_422_hq_ten_bit_into_mov") {
        return;
    }

    let output_path = clips().new_output_path(".mov");
    let encoder =
        EncoderOptions { codec: VideoCodec::ProRes422HQ, bit_depth: 8, audio: AudioMode::Copy, ..EncoderOptions::default() };

    export(&clips().ten_bit_clip_with_audio_path, &output_path, encoder);

    let video = probe_stream_fields(&output_path, "v:0", "codec_name,codec_tag_string,profile,pix_fmt,color_primaries");
    assert_eq!("prores", video["codec_name"]);
    assert_eq!("apch", video["codec_tag_string"]); // "apch" is the code of ProRes 422 HQ
    assert_eq!("HQ", video["profile"]);
    assert_eq!("yuv422p10le", video["pix_fmt"]);
    assert_eq!("bt709", video["color_primaries"]);
    assert_eq!("aac", probe_stream_fields(&output_path, "a:0", "codec_name")["codec_name"]);
}

#[test]
fn export_h264_ten_bit_with_bitrate_works() {
    if skip_because_ffmpeg_is_missing("export_h264_ten_bit_with_bitrate_works") {
        return;
    }

    let output_path = clips().new_output_path(".mp4");
    let encoder = EncoderOptions {
        codec: VideoCodec::H264,
        bit_depth: 10,
        rate_control: RateControlMode::TargetBitrate,
        video_bitrate_kbps: 1500,
        audio: AudioMode::None,
        ..EncoderOptions::default()
    };

    export(&clips().silent_clip_path, &output_path, encoder);

    let video = probe_stream_fields(&output_path, "v:0", "codec_name,pix_fmt,color_range,color_space,color_primaries");
    assert_eq!("h264", video["codec_name"]);
    assert_eq!("yuv420p10le", video["pix_fmt"]);

    // The source carries no colour tags, and none are invented.
    assert_eq!("unknown", video["color_space"]);
    assert_eq!("unknown", video["color_primaries"]);
}

// -------------------------------------------------------------- colour

#[test]
fn export_with_colour_transform_is_tagged_rec709_limited_range() {
    if skip_because_ffmpeg_is_missing("export_with_colour_transform_is_tagged_rec709_limited_range") {
        return;
    }

    let output_path = clips().new_output_path(".mp4");
    let encoder = EncoderOptions { codec: VideoCodec::H264, bit_depth: 8, audio: AudioMode::None, ..EncoderOptions::default() };
    let settings =
        create_settings(None, Some(ColorTransform::from_built_in(BuiltInColorTransform::CanonLog3CinemaGamutToRec709)));

    // The clip is full range; after a colour transform the output must
    // be ordinary limited range Rec.709 whatever the source said.
    export_with(&clips().ten_bit_clip_with_audio_path, &output_path, encoder, Some(settings), STAND_IN_RGB_GRAPH, false).unwrap();

    let video = probe_stream_fields(&output_path, "v:0", "pix_fmt,color_range,color_space,color_transfer,color_primaries");
    assert_eq!("yuv420p", video["pix_fmt"]);
    assert_eq!("tv", video["color_range"]);
    assert_eq!("bt709", video["color_space"]);
    assert_eq!("bt709", video["color_transfer"]);
    assert_eq!("bt709", video["color_primaries"]);
}

// ---------------------------------------------------------- trim, audio

#[test]
fn export_trimmed_copied_audio_and_video_have_the_same_start_and_length() {
    if skip_because_ffmpeg_is_missing("export_trimmed_copied_audio_and_video_have_the_same_start_and_length") {
        return;
    }

    let output_path = clips().new_output_path(".mp4");
    let encoder = h264(AudioMode::Copy);
    let settings =
        create_settings(Some(TrimRange::new(Some(TimeSpan::from_seconds(1.0)), Some(TimeSpan::from_seconds(2.0)))), None);

    let (result, reports, _) =
        export_with(&clips().ten_bit_clip_with_audio_path, &output_path, encoder, Some(settings), STAND_IN_GRAPH, false).unwrap();

    let video = probe_stream_fields(&output_path, "v:0", "start_time,duration,nb_frames");
    let audio = probe_stream_fields(&output_path, "a:0", "start_time,duration");

    // One second at 30000/1001 fps is 30 frames.
    assert_eq!("30", video["nb_frames"]);
    assert_eq!(30, result.frames_written);
    assert_in_range(parse_seconds(&video["duration"]), 0.95, 1.05);
    assert_in_range(parse_seconds(&audio["duration"]), 0.95, 1.05);

    // Both streams start together: within one AAC packet (1024 samples at
    // 48 kHz is 21 ms) of each other.
    let start_difference_seconds = (parse_seconds(&video["start_time"]) - parse_seconds(&audio["start_time"])).abs();
    assert_in_range(start_difference_seconds, 0.0, 0.025);

    // Progress is measured against the trimmed length, not the clip's.
    let last_encoding = reports.iter().rev().find(|report| report.stage == ExportStage::Encoding).unwrap();
    assert_eq!(30, last_encoding.total_frames);
    assert_in_range(last_encoding.fraction, 0.9, ExportProgressCalculator::ENCODING_FRACTION_LIMIT);
}

#[test]
fn export_trim_in_only_runs_to_the_end_of_the_clip() {
    if skip_because_ffmpeg_is_missing("export_trim_in_only_runs_to_the_end_of_the_clip") {
        return;
    }

    let output_path = clips().new_output_path(".mp4");
    let settings = create_settings(Some(TrimRange::new(Some(TimeSpan::from_seconds(2.0)), None)), None);

    export_with(&clips().silent_clip_path, &output_path, h264(AudioMode::None), Some(settings), STAND_IN_GRAPH, false).unwrap();

    // 3 s clip at 25 fps, from 2 s: 25 frames.
    assert_eq!("25", probe_stream_fields(&output_path, "v:0", "nb_frames")["nb_frames"]);
}

#[test]
fn export_audio_aac_reencodes_the_audio() {
    if skip_because_ffmpeg_is_missing("export_audio_aac_reencodes_the_audio") {
        return;
    }

    let output_path = clips().new_output_path(".mp4");
    let encoder =
        EncoderOptions { codec: VideoCodec::H264, audio: AudioMode::Aac, audio_bitrate_kbps: 128, ..EncoderOptions::default() };

    export(&clips().ten_bit_clip_with_audio_path, &output_path, encoder);

    let audio = probe_stream_fields(&output_path, "a:0", "codec_name,duration");
    assert_eq!("aac", audio["codec_name"]);
    assert_in_range(parse_seconds(&audio["duration"]), 2.9, 3.1);
}

#[test]
fn export_audio_none_writes_no_audio_stream() {
    if skip_because_ffmpeg_is_missing("export_audio_none_writes_no_audio_stream") {
        return;
    }

    let output_path = clips().new_output_path(".mp4");

    export(&clips().ten_bit_clip_with_audio_path, &output_path, h264(AudioMode::None));

    assert!(probe_stream_fields(&output_path, "a:0", "codec_name").is_empty());
}

#[test]
fn export_audio_copy_from_a_silent_clip_simply_has_no_audio() {
    if skip_because_ffmpeg_is_missing("export_audio_copy_from_a_silent_clip_simply_has_no_audio") {
        return;
    }

    let output_path = clips().new_output_path(".mp4");

    export(&clips().silent_clip_path, &output_path, h264(AudioMode::Copy));

    assert!(probe_stream_fields(&output_path, "a:0", "codec_name").is_empty());
    assert_eq!("75", probe_stream_fields(&output_path, "v:0", "nb_frames")["nb_frames"]);
}

// ------------------------------------------------------------ metadata

#[test]
fn export_without_metadata_skips_the_metadata_stage() {
    if skip_because_ffmpeg_is_missing("export_without_metadata_skips_the_metadata_stage") {
        return;
    }

    let output_path = clips().new_output_path(".mp4");
    let encoder = EncoderOptions { inject_vr180_metadata: false, ..h264(AudioMode::None) };

    let (result, reports, injector) = export(&clips().silent_clip_path, &output_path, encoder);

    assert!(!result.vr180_metadata_written);
    assert!(injector.paths.is_empty());
    assert!(!reports.iter().any(|report| report.stage == ExportStage::WritingMetadata));
    assert_eq!(ExportStage::Done, reports.last().unwrap().stage);
}

#[test]
fn export_when_the_metadata_step_fails_no_output_is_left() {
    if skip_because_ffmpeg_is_missing("export_when_the_metadata_step_fails_no_output_is_left") {
        return;
    }

    let output_path = clips().new_output_path(".mp4");
    let source = probe(&clips().silent_clip_path);
    let request = ExportRequest::new(&clips().silent_clip_path, &output_path, create_settings(None, None), h264(AudioMode::None));

    let error = export_job_runner::run(
        tools().unwrap(),
        &source,
        &request,
        STAND_IN_GRAPH,
        &mut |_| Err(Error::invalid_data("metadata writer failed")),
        None,
        &CancellationToken::none(),
        None,
    )
    .unwrap_err();

    assert!(matches!(error, Error::InvalidData(_)), "{error:?}");
    assert!(!Path::new(&output_path).exists());
    assert!(find_partial_files(&output_path).is_empty());
}

// --------------------------------------------- cancellation and failure

#[test]
fn export_cancelled_kills_ffmpeg_and_removes_the_partial_file() {
    if skip_because_ffmpeg_is_missing("export_cancelled_kills_ffmpeg_and_removes_the_partial_file") {
        return;
    }

    let output_path = clips().new_output_path(".mp4");
    let source = probe(&clips().silent_clip_path);
    let request = ExportRequest::new(&clips().silent_clip_path, &output_path, create_settings(None, None), h264(AudioMode::None));
    let cancellation = CancellationTokenSource::new();
    let mut unfinished = Vec::new();
    let mut partial_file_existed_while_running = false;
    let mut reports: Vec<ExportProgress> = Vec::new();
    let mut injector = RecordingInjector::default();

    let error = export_job_runner::run(
        tools().unwrap(),
        &source,
        &request,
        ENDLESS_GRAPH,
        &mut |path| injector.inject(path),
        Some(&mut |report: &ExportProgress| {
            reports.push(report.clone());
            let partial_files = find_partial_files(&output_path);
            partial_file_existed_while_running |= partial_files.len() == 1;
            unfinished.extend(partial_files.iter().map(|path| exporter::is_unfinished_output(path)));
            cancellation.cancel();
        }),
        &cancellation.token(),
        None,
    )
    .unwrap_err();

    assert!(error.is_cancelled(), "{error:?}");
    assert!(!reports.is_empty());
    assert!(partial_file_existed_while_running, "FFmpeg should have been writing to a .partial file.");
    assert!(unfinished.iter().all(|unfinished| *unfinished), "a file being written is an unfinished output");
    assert!(!Path::new(&output_path).exists());

    // The partial file could only be deleted because FFmpeg, which holds
    // it open while encoding, was really gone.
    assert!(find_partial_files(&output_path).is_empty());
    assert!(injector.paths.is_empty());
    assert!(!reports.iter().any(|report| report.stage == ExportStage::Done));
}

#[test]
fn export_bad_filter_graph_throws_ffmpeg_failed_with_the_log_and_leaves_no_file() {
    if skip_because_ffmpeg_is_missing("export_bad_filter_graph_throws_ffmpeg_failed_with_the_log_and_leaves_no_file") {
        return;
    }

    let output_path = clips().new_output_path(".mp4");
    let source = probe(&clips().silent_clip_path);
    let request = ExportRequest::new(&clips().silent_clip_path, &output_path, create_settings(None, None), h264(AudioMode::None));

    let error = export_job_runner::run(
        tools().unwrap(),
        &source,
        &request,
        "[0:v]nosuchfilter=1[vout]",
        &mut |_| Ok(()),
        None,
        &CancellationToken::none(),
        None,
    )
    .unwrap_err();

    let (message, exit_code, error_output) = error.as_ffmpeg_failed().unwrap_or_else(|| panic!("{error:?}"));
    assert_ne!(0, exit_code);
    assert!(message.starts_with("FFmpeg could not convert the clip (exit code"), "{message}");
    assert!(error_output.contains("nosuchfilter"));
    assert!(!Path::new(&output_path).exists());
    assert!(find_partial_files(&output_path).is_empty());
}

#[test]
fn export_failed_attempt_does_not_destroy_the_file_it_was_allowed_to_overwrite() {
    if skip_because_ffmpeg_is_missing("export_failed_attempt_does_not_destroy_the_file_it_was_allowed_to_overwrite") {
        return;
    }

    let output_path = clips().new_output_path(".mp4");
    std::fs::write(&output_path, "the previous export").unwrap();
    let source = probe(&clips().silent_clip_path);
    let request = ExportRequest {
        overwrite_existing_output: true,
        ..ExportRequest::new(&clips().silent_clip_path, &output_path, create_settings(None, None), h264(AudioMode::None))
    };

    let error = export_job_runner::run(
        tools().unwrap(),
        &source,
        &request,
        "[0:v]nosuchfilter=1[vout]",
        &mut |_| Ok(()),
        None,
        &CancellationToken::none(),
        None,
    )
    .unwrap_err();

    assert!(error.as_ffmpeg_failed().is_some(), "{error:?}");
    assert_eq!("the previous export", std::fs::read_to_string(&output_path).unwrap());
}

#[test]
fn export_overwrite_allowed_replaces_the_existing_file() {
    if skip_because_ffmpeg_is_missing("export_overwrite_allowed_replaces_the_existing_file") {
        return;
    }

    let output_path = clips().new_output_path(".mp4");
    std::fs::write(&output_path, "the previous export").unwrap();

    export_with(&clips().silent_clip_path, &output_path, h264(AudioMode::None), None, STAND_IN_GRAPH, true).unwrap();

    assert_eq!("h264", probe_stream_fields(&output_path, "v:0", "codec_name")["codec_name"]);
    assert!(find_partial_files(&output_path).is_empty());
}

#[test]
fn export_overwrite_not_allowed_keeps_the_existing_file() {
    if skip_because_ffmpeg_is_missing("export_overwrite_not_allowed_keeps_the_existing_file") {
        return;
    }

    let output_path = clips().new_output_path(".mp4");
    std::fs::write(&output_path, "the previous export").unwrap();

    // Refused before FFmpeg is started, so nothing is encoded in vain.
    let error = export_with(&clips().silent_clip_path, &output_path, h264(AudioMode::None), None, STAND_IN_GRAPH, false)
        .err()
        .expect("the export is refused");

    assert!(invalid_settings_problems(&error).iter().any(|problem| problem.is_error() && problem.field == "OutputPath"));
    assert_eq!("the previous export", std::fs::read_to_string(&output_path).unwrap());
    assert!(find_partial_files(&output_path).is_empty());
}

// ------------------------- files held by other programs (regressions)

/// Short waits, so that a test of "the file stays locked" does not take eight seconds.
const SHORT_RETRY_DELAYS: &[Duration] = &[Duration::from_millis(20), Duration::from_millis(40)];

fn run_with_injector(
    source: &MediaInfo,
    output_path: &str,
    injector: &mut dyn FnMut(&str) -> Result<()>,
    overwrite: bool,
    progress: Option<&mut (dyn FnMut(&ExportProgress) + Send)>,
    trim: Option<TrimRange>,
    inject_metadata: bool,
) -> Result<ExportResult> {
    let encoder = EncoderOptions { inject_vr180_metadata: inject_metadata, ..h264(AudioMode::Copy) };
    let request = ExportRequest {
        overwrite_existing_output: overwrite,
        ..ExportRequest::new(&source.path, output_path, create_settings(trim, None), encoder)
    };
    export_job_runner::run(
        tools().unwrap(),
        source,
        &request,
        STAND_IN_GRAPH,
        injector,
        progress,
        &CancellationToken::none(),
        Some(SHORT_RETRY_DELAYS),
    )
}

#[test]
fn export_metadata_step_finds_the_file_locked_for_a_moment_retries_and_succeeds() {
    if skip_because_ffmpeg_is_missing("export_metadata_step_finds_the_file_locked_for_a_moment_retries_and_succeeds") {
        return;
    }

    // A virus scanner or sync client opens the new file right after
    // FFmpeg closes it. This used to fail the export and delete the encode.
    let output_path = clips().new_output_path(".mp4");
    let source = probe(&clips().silent_clip_path);
    let mut attempts = 0;

    let result = run_with_injector(
        &source,
        &output_path,
        &mut |_| {
            attempts += 1;
            if attempts < 3 {
                return Err(Error::Io(std::io::Error::other(
                    "The process cannot access the file because it is being used by another process.",
                )));
            }

            Ok(())
        },
        false,
        None,
        None,
        true,
    )
    .unwrap();

    assert_eq!(3, attempts);
    assert!(result.vr180_metadata_written);
    assert!(Path::new(&output_path).is_file());
    assert!(find_partial_files(&output_path).is_empty());
}

#[test]
fn export_metadata_step_finds_the_file_locked_for_good_keeps_the_encode_and_says_where() {
    if skip_because_ffmpeg_is_missing("export_metadata_step_finds_the_file_locked_for_good_keeps_the_encode_and_says_where") {
        return;
    }

    let output_path = clips().new_output_path(".mp4");
    let source = probe(&clips().silent_clip_path);

    let error = run_with_injector(
        &source,
        &output_path,
        &mut |_| {
            Err(Error::Io(std::io::Error::new(std::io::ErrorKind::PermissionDenied, "Access to the path is denied.")))
        },
        false,
        None,
        None,
        true,
    )
    .unwrap_err();

    let (message, kept_file_path, vr180_metadata_written) = export_not_finalized(&error);
    assert!(!vr180_metadata_written);
    assert!(!Path::new(&output_path).exists());
    assert_eq!(vec![kept_file_path.to_string()], find_partial_files(&output_path));
    assert!(message.contains(kept_file_path));

    // The kept file is the complete video: 3 s at 25 fps.
    assert_eq!("75", probe_stream_fields(kept_file_path, "v:0", "nb_frames")["nb_frames"]);
}

#[test]
fn export_real_lock_on_the_new_file_is_outwaited_by_the_real_metadata_writer() {
    if skip_because_ffmpeg_is_missing("export_real_lock_on_the_new_file_is_outwaited_by_the_real_metadata_writer") {
        return;
    }

    if !cfg!(windows) {
        // Another program's open handle stops a writer only on Windows.
        println!("export_real_lock_on_the_new_file_is_outwaited_by_the_real_metadata_writer skipped: needs Windows file sharing rules.");
        return;
    }

    // The real injector against a real lock: another handle with the
    // most permissive sharing a scanner would use, released after 150 ms.
    let output_path = clips().new_output_path(".mp4");
    let source = probe(&clips().silent_clip_path);
    let delays = [Duration::from_millis(100), Duration::from_millis(200), Duration::from_millis(400)];
    let request = ExportRequest::new(&source.path, &output_path, create_settings(None, None), h264(AudioMode::None));
    let mut scanner_opened = false;
    let mut first_attempt_failed = false;

    let mut inject_while_a_scanner_looks = |path: &str| -> Result<()> {
        if !scanner_opened {
            scanner_opened = true;
            // `File::open` shares the file for reading, writing and deleting, like
            // `FileShare.ReadWrite | FileShare.Delete`.
            let scanner_handle = std::fs::File::open(path).unwrap();
            std::thread::spawn(move || {
                std::thread::sleep(Duration::from_millis(150));
                drop(scanner_handle);
            });
            return match vr180_metadata_injector::inject(Path::new(path)).map_err(Error::from) {
                Err(error @ Error::Io(_)) => {
                    first_attempt_failed = true;
                    Err(error)
                }
                other => other,
            };
        }

        Ok(vr180_metadata_injector::inject(Path::new(path))?)
    };

    let result = export_job_runner::run(
        tools().unwrap(),
        &source,
        &request,
        STAND_IN_GRAPH,
        &mut inject_while_a_scanner_looks,
        None,
        &CancellationToken::none(),
        Some(&delays),
    )
    .unwrap();

    assert!(first_attempt_failed, "The lock should have made the first attempt fail.");
    assert!(result.vr180_metadata_written);
    vr180_metadata_reader::read(Path::new(&output_path)).unwrap();
    assert!(find_partial_files(&output_path).is_empty());
}

/// `new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.ReadWrite)`: a reader that
/// lets others read and write but not replace the file.
#[cfg(windows)]
fn open_as_a_player_does(path: &str) -> std::fs::File {
    use std::os::windows::fs::OpenOptionsExt;

    const FILE_SHARE_READ_WRITE: u32 = 3;
    std::fs::OpenOptions::new().read(true).share_mode(FILE_SHARE_READ_WRITE).open(path).unwrap()
}

/// Off Windows .NET holds the shared advisory lock of a file opened like this.
#[cfg(not(windows))]
fn open_as_a_player_does(path: &str) -> std::fs::File {
    let file = std::fs::File::open(path).unwrap();
    file.lock_shared().unwrap();
    file
}

#[test]
fn export_over_existing_file_open_in_another_program_is_refused_before_encoding() {
    if skip_because_ffmpeg_is_missing("export_over_existing_file_open_in_another_program_is_refused_before_encoding") {
        return;
    }

    // A player that still has the old export open. This used to be found
    // only after the whole encode, which was then deleted.
    let output_path = clips().new_output_path(".mp4");
    std::fs::write(&output_path, "the previous export").unwrap();
    let source = probe(&clips().silent_clip_path);
    let mut reports: Vec<ExportProgress> = Vec::new();

    let error = {
        let _player = open_as_a_player_does(&output_path);
        run_with_injector(
            &source,
            &output_path,
            &mut |_| Ok(()),
            true,
            Some(&mut |report: &ExportProgress| reports.push(report.clone())),
            None,
            true,
        )
        .unwrap_err()
    };

    assert!(invalid_settings_problems(&error)
        .iter()
        .any(|problem| problem.is_error() && problem.field == "OutputPath" && problem.message.contains("open in another program")));
    assert!(reports.is_empty());
    assert_eq!("the previous export", std::fs::read_to_string(&output_path).unwrap());
    assert!(find_partial_files(&output_path).is_empty());
}

fn set_read_only(path: &str, read_only: bool) {
    let mut permissions = std::fs::metadata(path).unwrap().permissions();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        permissions.set_mode(if read_only { 0o444 } else { 0o644 });
    }
    #[cfg(not(unix))]
    permissions.set_readonly(read_only);
    std::fs::set_permissions(path, permissions).unwrap();
}

#[test]
fn export_over_read_only_file_is_refused_before_encoding() {
    if skip_because_ffmpeg_is_missing("export_over_read_only_file_is_refused_before_encoding") {
        return;
    }

    let output_path = clips().new_output_path(".mp4");
    std::fs::write(&output_path, "the previous export").unwrap();
    set_read_only(&output_path, true);
    let source = probe(&clips().silent_clip_path);
    let mut reports: Vec<ExportProgress> = Vec::new();

    let outcome = run_with_injector(
        &source,
        &output_path,
        &mut |_| Ok(()),
        true,
        Some(&mut |report: &ExportProgress| reports.push(report.clone())),
        None,
        true,
    );
    set_read_only(&output_path, false);

    let error = outcome.unwrap_err();
    assert!(invalid_settings_problems(&error)
        .iter()
        .any(|problem| problem.is_error() && problem.field == "OutputPath" && problem.message.contains("read-only")));
    assert!(reports.is_empty());
    assert!(find_partial_files(&output_path).is_empty());
}

#[test]
fn export_file_appears_at_the_output_name_during_the_encode_keeps_both_files() {
    if skip_because_ffmpeg_is_missing("export_file_appears_at_the_output_name_during_the_encode_keeps_both_files") {
        return;
    }

    let output_path = clips().new_output_path(".mp4");
    let source = probe(&clips().silent_clip_path);

    let error = run_with_injector(
        &source,
        &output_path,
        &mut |_| Ok(()),
        false,
        Some(&mut |_: &ExportProgress| std::fs::write(&output_path, "somebody else's file").unwrap()),
        None,
        true,
    )
    .unwrap_err();

    let (_, kept_file_path, vr180_metadata_written) = export_not_finalized(&error);
    assert!(vr180_metadata_written);
    assert_eq!("somebody else's file", std::fs::read_to_string(&output_path).unwrap());
    assert_eq!("75", probe_stream_fields(kept_file_path, "v:0", "nb_frames")["nb_frames"]);
}

// ----------------------------------- a trim range without video frames

#[test]
fn export_trim_range_without_any_video_frame_fails_clearly_and_leaves_no_file() {
    if skip_because_ffmpeg_is_missing("export_trim_range_without_any_video_frame_fails_clearly_and_leaves_no_file") {
        return;
    }

    assert_empty_trim_range_fails(true);
}

#[test]
fn export_trim_range_without_any_video_frame_is_not_delivered_as_an_audio_only_file_when_metadata_is_off() {
    if skip_because_ffmpeg_is_missing(
        "export_trim_range_without_any_video_frame_is_not_delivered_as_an_audio_only_file_when_metadata_is_off",
    ) {
        return;
    }

    assert_empty_trim_range_fails(false);
}

fn assert_empty_trim_range_fails(inject_metadata: bool) {
    // The clip's last frame starts at 2.97 s. From 2.99 s on there is
    // only audio; FFmpeg exits with code 0 and writes an audio-only file.
    // This used to be reported as success (without metadata) or as
    // "The file has no video track" from the metadata writer.
    let output_path = clips().new_output_path(".mp4");
    let source = probe(&clips().ten_bit_clip_with_audio_path);
    let mut injector = RecordingInjector::default();

    let error = run_with_injector(
        &source,
        &output_path,
        &mut |path| injector.inject(path),
        false,
        None,
        Some(TrimRange::new(Some(TimeSpan::from_seconds(2.99)), None)),
        inject_metadata,
    )
    .unwrap_err();

    let (message, exit_code, _) = error.as_ffmpeg_failed().unwrap_or_else(|| panic!("{error:?}"));
    assert!(message.contains("trim range contains no frames"), "{message}");
    assert_eq!(0, exit_code);
    assert!(injector.paths.is_empty());
    assert!(!Path::new(&output_path).exists());
    assert!(find_partial_files(&output_path).is_empty());
}

#[test]
fn export_onto_the_source_clip_is_refused_and_the_source_is_untouched() {
    if skip_because_ffmpeg_is_missing("export_onto_the_source_clip_is_refused_and_the_source_is_untouched") {
        return;
    }

    // A private copy of the clip, so that a bug here cannot damage the
    // clip the other tests use.
    let clip_path = clips().new_output_path(".mp4");
    std::fs::copy(&clips().silent_clip_path, &clip_path).unwrap();
    let original_bytes = std::fs::read(&clip_path).unwrap();
    let source = probe(&clip_path);
    let request = ExportRequest {
        overwrite_existing_output: true,
        ..ExportRequest::new(&clip_path, clip_path.to_uppercase(), create_settings(None, None), h264(AudioMode::None))
    };

    let error = export_job_runner::run(
        tools().unwrap(),
        &source,
        &request,
        STAND_IN_GRAPH,
        &mut |_| Ok(()),
        None,
        &CancellationToken::none(),
        None,
    )
    .unwrap_err();

    assert!(invalid_settings_problems(&error).iter().any(|problem| problem.is_error() && problem.field == "OutputPath"));
    assert_eq!(original_bytes, std::fs::read(&clip_path).unwrap());
    assert!(find_partial_files(&clip_path).is_empty());
}

// --------------------------------------------------- the public Exporter

#[test]
fn exporter_refuses_to_overwrite_the_input_before_doing_anything() {
    if skip_because_ffmpeg_is_missing("exporter_refuses_to_overwrite_the_input_before_doing_anything") {
        return;
    }

    let request = ExportRequest {
        overwrite_existing_output: true,
        ..ExportRequest::new(
            &clips().silent_clip_path,
            &clips().silent_clip_path,
            create_settings(None, None),
            EncoderOptions { codec: VideoCodec::H264, ..EncoderOptions::default() },
        )
    };
    let size_before = file_length(&clips().silent_clip_path);

    let error = exporter::run(&request, None, &CancellationToken::none()).unwrap_err();

    assert!(invalid_settings_problems(&error).iter().any(|problem| problem.is_error() && problem.field == "OutputPath"));
    assert_eq!(size_before, file_length(&clips().silent_clip_path));
}

#[test]
fn exporter_missing_input_is_a_settings_problem_not_a_crash() {
    let folder = Path::new(&clips().folder);
    let request = ExportRequest::new(
        folder.join("missing.mp4").to_string_lossy(),
        folder.join("never written.mp4").to_string_lossy(),
        create_settings(None, None),
        EncoderOptions::default(),
    );

    let error = exporter::run(&request, None, &CancellationToken::none()).unwrap_err();

    assert!(invalid_settings_problems(&error).iter().any(|problem| problem.is_error() && problem.field == "InputPath"));
}

#[test]
fn temporary_output_path_stays_in_the_folder_and_keeps_the_extension() {
    // The C# test names a Windows path; elsewhere `\` is not a separator.
    let (output_path, folder) =
        if cfg!(windows) { (r"D:\videos\my clip.mov", r"D:\videos") } else { ("/videos/my clip.mov", "/videos") };
    let first = export_job_runner::create_temporary_output_path(output_path);
    let second = export_job_runner::create_temporary_output_path(output_path);

    assert_eq!(Some(folder), Path::new(&first).parent().and_then(Path::to_str));
    assert!(Path::new(&first).file_name().unwrap().to_string_lossy().starts_with("my clip.partial-"));
    assert_eq!(".mov", crate::support::dotnet_path::get_extension(&first));
    assert_ne!(first, second);

    // Unfinished until the export ends, however the folder is written; then the file is the user's.
    let unfinished = export_job_runner::UnfinishedOutput::new(&first);
    assert!(exporter::is_unfinished_output(&first) && exporter::is_unfinished_output(&first.replace("videos", "VIDEOS")));
    assert!(!exporter::is_unfinished_output(&second) && !exporter::is_unfinished_output(output_path));
    drop(unfinished);
    assert!(!exporter::is_unfinished_output(&first));
}
