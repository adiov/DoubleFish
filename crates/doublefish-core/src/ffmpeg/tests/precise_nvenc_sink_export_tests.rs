//! Not a port of a C# test file: written for the port. The C# tests never run
//! `PreciseNvencExport.TryOpenSink` and `RunAsync` (they need a Cinema RAW Light clip and an NVIDIA card).
//!
//! These export a few frames of a real Cinema RAW Light clip as 4:4:4 10-bit H.265 on the hardware
//! encoder with a target bitrate, the export the encoder sink of this process takes
//! (`precise_nvenc_export`), and check that the sink wrote the pictures
//! (`ExportResult::encoder_road`), what ffprobe reads from the file, and that FFmpeg's encoder
//! (the other road of the same export, `DOUBLEFISH_NVENC_IN_PROCESS=0`) writes the same kind of
//! file with the same picture.
//!
//! They run only when `DOUBLEFISH_TEST_R5C_CLIP` names a local EOS R5 C RF5.2mm Cinema RAW Light
//! clip, FFmpeg is installed and the NVIDIA encoder opens (Windows); otherwise each prints a note
//! and returns. The macOS road (`VideoToolboxPipe`) has no test that encodes: it has never run.

use std::process::{Command, Stdio};

use super::cinema_raw_export_tests::{count_decoded_frames, repository_model_path};
use crate::api::{
    AudioMode, ConversionSettings, EncoderOptions, EncoderRoad, EncoderSpeed, ExportProgress, ExportRequest, ExportResult, ExportStage,
    LensMaskMode, MediaInfo, ProjectionMode, RateControlMode, RawDevelopmentSettings, TrimRange, VideoCodec,
};
use crate::calibration::{calibrated_settings, clip_calibration};
use crate::color::raw_color_tables;
use crate::ffmpeg::precise_nvenc_export::{self, test_state::KeepFFmpegsEncoder};
use crate::ffmpeg::tests::ffmpeg_test_support::{probe_stream_fields, skip_because_ffmpeg_is_missing, tools};
use crate::ffmpeg::{cinema_raw_frame_source, exporter, media_probe, precise_export, Error};
use crate::sink::tests::sink_test_support;
use crate::support::test_support::ScratchFolder;
use crate::{CancellationToken, CancellationTokenSource, TimeSpan};

const CLIP_VARIABLE: &str = "DOUBLEFISH_TEST_R5C_CLIP";

/// The stream fields both roads must agree on.
const STREAM_FIELDS: &str = "codec_name,profile,codec_tag_string,width,height,pix_fmt,color_range,color_space,color_primaries,color_transfer,r_frame_rate";

/// The clip of the tests, or `None` (after a printed note) when a test cannot run here.
fn clip_or_skip(test_name: &str) -> Option<String> {
    if skip_because_ffmpeg_is_missing(test_name) || sink_test_support::skip_because_nvenc_is_missing(test_name) {
        return None;
    }

    let clip = crate::support::test_support::file_text(CLIP_VARIABLE);
    if clip.is_none() {
        println!("{test_name} skipped: {CLIP_VARIABLE} names no clip.");
    }

    clip
}

/// The clip, probed, and the editing export of its first `frames` frames at an eye size.
fn editing_request(clip: &str, output_path: &str, eye_size: i32, frames: i32, encoder: &dyn Fn(&MediaInfo) -> EncoderOptions) -> (MediaInfo, ExportRequest) {
    let none = CancellationToken::none();
    let source = media_probe::probe(clip, &none).unwrap();
    assert!(cinema_raw_frame_source::is_cinema_raw(&source));
    let lens = clip_calibration::read(clip, &source, &none).unwrap().model.unwrap();

    // IN <= t < OUT: half a frame time after the last frame that is kept.
    let out_point = TimeSpan::from_seconds((f64::from(frames) - 0.5) / source.frame_rate_fps());
    let settings = ConversionSettings {
        output_eye_size_pixels: eye_size,
        raw_development: Some(RawDevelopmentSettings::default()),
        lens_mask: LensMaskMode::Feathered,
        trim: TrimRange::new(None, Some(out_point)),
        ..calibrated_settings::create(&source, &lens, ProjectionMode::Precise).unwrap()
    };
    let encoder = encoder(&source);
    (source, ExportRequest::new(clip.to_string(), output_path.to_string(), settings, encoder))
}

fn export(request: &ExportRequest) -> (ExportResult, Vec<ExportProgress>) {
    let mut reports: Vec<ExportProgress> = Vec::new();
    let result = exporter::run(request, Some(&mut |report: &ExportProgress| reports.push(report.clone())), &CancellationToken::none()).unwrap();
    (result, reports)
}

/// The average PSNR, in dB, of the pictures of two files, as FFmpeg's `psnr` filter measures it.
fn average_psnr(first: &str, second: &str) -> f64 {
    let output = Command::new(&tools().expect("FFmpeg was not found.").ffmpeg_path)
        .args(["-hide_banner", "-nostdin", "-i", first, "-i", second, "-lavfi", "[0:v][1:v]psnr", "-f", "null", "-"])
        .stdin(Stdio::null())
        .output()
        .expect("ffmpeg could not be started");
    let log = String::from_utf8_lossy(&output.stderr).into_owned();
    assert!(output.status.success(), "ffmpeg failed: {log}");
    let average = log.rsplit("average:").next().and_then(|rest| rest.split_whitespace().next()).unwrap_or_else(|| panic!("no PSNR in: {log}"));
    if average == "inf" { f64::INFINITY } else { average.parse().unwrap_or_else(|_| panic!("no PSNR in: {log}")) }
}

/// The colour model of the repository for the duration of a test (see `cinema_raw_oracle_tests`).
struct RepositoryModel {
    // Dropped in this order: the choice is put back before the lock is let go.
    _saved: raw_color_tables::test_state::SavedChoice,
    _state: std::sync::RwLockWriteGuard<'static, ()>,
}

impl RepositoryModel {
    fn choose() -> RepositoryModel {
        let state = raw_color_tables::test_state::exclusive();
        let saved = raw_color_tables::test_state::SavedChoice::save();
        if let Some(model) = repository_model_path() {
            raw_color_tables::set_explicit_colour_model_path(Some(&model)).unwrap();
        }

        RepositoryModel { _saved: saved, _state: state }
    }
}

/// 2048 x 1024, three frames: the sink takes the export (no verified packing at this size, so the
/// frames are converted with the matrix `try_open_sink` gives), and FFmpeg's encoder writes the
/// same kind of file with the same picture.
#[test]
fn a_cinema_raw_editing_export_goes_through_the_encoder_sink_and_matches_ffmpegs_road() {
    let name = "a_cinema_raw_editing_export_goes_through_the_encoder_sink_and_matches_ffmpegs_road";
    let Some(clip) = clip_or_skip(name) else {
        return;
    };

    let _model = RepositoryModel::choose();
    let _gpu = sink_test_support::gpu();
    let scratch = ScratchFolder::new("PreciseNvencSinkExportTests");
    let encoder = |_: &MediaInfo| EncoderOptions {
        codec: VideoCodec::H265Nvenc,
        rate_control: RateControlMode::TargetBitrate,
        video_bitrate_kbps: 60_000,
        bit_depth: 10,
        hevc444: true,
        speed: EncoderSpeed::Fast,
        audio: AudioMode::None,
        ..EncoderOptions::default()
    };

    // The road of the sink.
    let sink_path = scratch.path_text_of("sink.mp4");
    let (source, sink_request) = editing_request(&clip, &sink_path, 1024, 3, &encoder);
    let raw = precise_export::get_raw_export_settings(&source, &sink_request.settings);
    assert!(precise_nvenc_export::get_verified_raw_packing(&source, &sink_request, &raw).is_none(), "1024 is not a verified size");
    let (sink_result, sink_reports) = export(&sink_request);

    assert_eq!(EncoderRoad::Sink, sink_result.encoder_road);
    assert!(sink_result.encoder_description.starts_with("NVENC API in process, 1 session, input from "), "{}", sink_result.encoder_description);
    assert!(sink_result.encoder_description.contains("preset p2"), "{}", sink_result.encoder_description);
    println!("{name}: the sink was {:?}, notes {:?}", sink_result.encoder_description, sink_result.encoder_notes);
    assert_eq!(3, sink_result.frames_written);
    assert_eq!(Some(ExportStage::Done), sink_reports.last().map(|report| report.stage));
    assert!(sink_reports.iter().any(|report| report.stage == ExportStage::Encoding && report.frames_done == 3));
    assert_eq!("3", count_decoded_frames(&sink_path));
    let sink_fields = probe_stream_fields(&sink_path, "v:0", STREAM_FIELDS);
    assert_eq!("hevc", sink_fields["codec_name"]);
    assert_eq!("Rext", sink_fields["profile"]);
    assert_eq!("hvc1", sink_fields["codec_tag_string"]);
    assert_eq!(("2048", "1024"), (sink_fields["width"].as_str(), sink_fields["height"].as_str()));
    assert_eq!("yuv444p10le", sink_fields["pix_fmt"]);
    assert_eq!("60000/1001", sink_fields["r_frame_rate"]);

    // Cinema Gamut with Canon Log 2: full range, BT.709 matrix, primaries and transfer unspecified.
    assert_eq!("pc", sink_fields["color_range"]);
    assert_eq!("bt709", sink_fields["color_space"]);
    assert_eq!("unknown", sink_fields["color_primaries"]);
    assert_eq!("unknown", sink_fields["color_transfer"]);

    // The road of FFmpeg's encoder, for the same request.
    let ffmpeg_path = scratch.path_text_of("ffmpeg.mp4");
    let (_, ffmpeg_request) = editing_request(&clip, &ffmpeg_path, 1024, 3, &encoder);
    let (ffmpeg_result, _) = {
        let _keep = KeepFFmpegsEncoder::on_this_thread();
        export(&ffmpeg_request)
    };
    assert_eq!(EncoderRoad::FFmpeg, ffmpeg_result.encoder_road);
    assert_eq!("", ffmpeg_result.encoder_description);
    assert!(ffmpeg_result.encoder_notes.is_empty());
    assert_eq!(3, ffmpeg_result.frames_written);
    assert_eq!("3", count_decoded_frames(&ffmpeg_path));
    let ffmpeg_fields = probe_stream_fields(&ffmpeg_path, "v:0", STREAM_FIELDS);
    for field in STREAM_FIELDS.split(',') {
        assert_eq!(ffmpeg_fields[field], sink_fields[field], "{field}");
    }

    // The same picture: both encode the same projected frame at the same bitrate; the two conversions to
    // Y'CbCr differ by a code at most. (Planes in the wrong order or other levels give less than 30 dB.)
    let psnr = average_psnr(&sink_path, &ffmpeg_path);
    println!("{name}: PSNR between the two roads {psnr} dB; {} and {} bytes", sink_result.file_size_bytes, ffmpeg_result.file_size_bytes);
    assert!(psnr > 45.0, "the two roads differ: {psnr} dB");
}

/// 4096 x 2048 with the options of Canon's editing export and the sound of the clip: a verified
/// size, so the sink's frames are packed by `yuv_code::from_planar_rgb_to_444` from the developed
/// frame at its own size.
#[test]
fn a_verified_editing_size_takes_the_verified_packing_and_the_sound_on_the_sink_road() {
    let name = "a_verified_editing_size_takes_the_verified_packing_and_the_sound_on_the_sink_road";
    let Some(clip) = clip_or_skip(name) else {
        return;
    };

    let _model = RepositoryModel::choose();
    let _gpu = sink_test_support::gpu();
    let scratch = ScratchFolder::new("PreciseNvencSinkExportTests");
    let output_path = scratch.path_text_of("editing.mp4");
    let (source, request) = editing_request(&clip, &output_path, 2048, 2, &|source: &MediaInfo| EncoderOptions {
        video_bitrate_kbps: 200_000,
        speed: EncoderSpeed::Fast,
        ..EncoderOptions::create_nvidia_editing_default(source)
    });
    let raw = precise_export::get_raw_export_settings(&source, &request.settings);
    let packing = precise_nvenc_export::get_verified_raw_packing(&source, &request, &raw);
    if (source.width, source.height, source.bit_depth) == (8192, 4320, 12) && source.frame_rate == crate::api::Rational::new(60000, 1001) {
        assert!(packing.is_some(), "the verified packing applies to an as-shot 8K 59.94 clip at 2048");
    } else {
        println!("{name}: the clip is not 8192 x 4320 at 59.94, so the packing branch is {}", if packing.is_some() { "taken" } else { "not taken" });
    }

    let (result, _) = export(&request);

    assert_eq!(EncoderRoad::Sink, result.encoder_road);
    assert_eq!(2, result.frames_written);
    assert_eq!("2", count_decoded_frames(&output_path));
    let fields = probe_stream_fields(&output_path, "v:0", STREAM_FIELDS);
    assert_eq!(("hevc", "Rext", "hvc1"), (fields["codec_name"].as_str(), fields["profile"].as_str(), fields["codec_tag_string"].as_str()));
    assert_eq!(("4096", "2048"), (fields["width"].as_str(), fields["height"].as_str()));
    assert_eq!("yuv444p10le", fields["pix_fmt"]);
    assert_eq!(("pc", "bt709"), (fields["color_range"].as_str(), fields["color_space"].as_str()));
    if source.has_audio {
        let audio = probe_stream_fields(&output_path, "a:0", "codec_name,sample_rate");
        assert_eq!("aac", audio["codec_name"]);
    }

    println!("{name}: {} bytes, sink {:?}, packing {packing:?}", result.file_size_bytes, result.encoder_description);
}

/// A cancel while the sink encodes ends the export with "cancelled" and leaves no file behind.
#[test]
fn a_cancelled_sink_export_leaves_nothing_behind() {
    let name = "a_cancelled_sink_export_leaves_nothing_behind";
    let Some(clip) = clip_or_skip(name) else {
        return;
    };

    let _model = RepositoryModel::choose();
    let _gpu = sink_test_support::gpu();
    let scratch = ScratchFolder::new("PreciseNvencSinkExportTests");
    let output_path = scratch.path_text_of("cancelled.mp4");
    let (_, request) = editing_request(&clip, &output_path, 1024, 30, &|source: &MediaInfo| EncoderOptions {
        video_bitrate_kbps: 60_000,
        speed: EncoderSpeed::Fast,
        audio: AudioMode::None,
        ..EncoderOptions::create_nvidia_editing_default(source)
    });

    let cancellation = CancellationTokenSource::new();
    let cancel = cancellation.clone();
    let mut frames_seen = 0_i64;
    let outcome = exporter::run(
        &request,
        Some(&mut |report: &ExportProgress| {
            frames_seen = frames_seen.max(report.frames_done);
            if report.frames_done >= 1 {
                cancel.cancel();
            }
        }),
        &cancellation.token(),
    );

    assert!(matches!(outcome, Err(Error::Cancelled)), "{outcome:?}");
    assert!((1..30).contains(&frames_seen), "{frames_seen} frames were reported before the cancel took effect");
    let left: Vec<String> = std::fs::read_dir(std::path::Path::new(&output_path).parent().unwrap())
        .unwrap()
        .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    assert!(left.is_empty(), "left behind: {left:?}");
}
