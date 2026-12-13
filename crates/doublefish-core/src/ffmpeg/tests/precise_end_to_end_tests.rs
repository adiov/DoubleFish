//! Port of tests/DoubleFish.Core.Tests/FFmpeg/PreciseEndToEndTests.cs.
//!
//! Precise projection through the public entry points, on small synthetic clips: the export
//! writes the same kind of file as the fast export (frame count, time stamps, colour tags, sound,
//! VR180 marking), fails and cleans up the same way, and the preview comes from the same engine.
//!
//! The lens model is the built-in RF-S 3.9mm design scaled to the 640 x 320 test frame. The
//! pictures are test patterns, not fisheye footage; what the geometry does to real footage is
//! checked elsewhere (the remap tests and the acceptance run against a reference export).

use std::path::Path;

use crate::api::{
    self, AudioMode, BuiltInColorTransform, ColorTransform, ConversionSettings, EncoderOptions, EncoderSpeed, ExportProgress,
    ExportRequest, ExportResult, ExportStage, LensMaskMode, MediaInfo, ProjectionMode, Rotation, TheaterCrop, TheaterDisplayMode,
    TrimRange, VideoCodec, VideoOutputLayout,
};
use crate::calibration::{calibrated_settings, factory_lens_defaults};
use crate::ffmpeg::tests::ffmpeg_test_support::{self, probe_stream_fields, run_ffmpeg, SyntheticClipFixture};
use crate::ffmpeg::{exporter, media_probe, precise_preview, preview_renderer, Error};
use crate::lenses::lens_presets;
use crate::metadata::spherical_video_metadata::StereoLayout;
use crate::metadata::vr180_metadata_reader;
use crate::remap::RemapPlanCache;
use crate::{CancellationToken, CancellationTokenSource, TimeSpan};

const EYE_SIZE: i32 = 256;

fn clips() -> &'static SyntheticClipFixture {
    SyntheticClipFixture::shared()
}

/// (`mask` defaults to `LensMaskMode.Feathered` in the C#.)
fn precise_settings(source: &MediaInfo, mask: LensMaskMode) -> ConversionSettings {
    let model =
        factory_lens_defaults::create_model(factory_lens_defaults::rf_s_39mm_dual_fisheye(), source.width, source.height, None, None)
            .unwrap();
    ConversionSettings {
        output_eye_size_pixels: EYE_SIZE,
        lens_mask: mask,
        ..calibrated_settings::create(source, &model, ProjectionMode::Precise).unwrap()
    }
}

fn probe(path: &str) -> MediaInfo {
    media_probe::probe(path, &CancellationToken::none()).unwrap()
}

fn export(request: &ExportRequest) -> ExportResult {
    exporter::run(request, None, &CancellationToken::none()).unwrap()
}

/// The presentation times of the video frames of a file, in the stream's time units, in order.
fn frame_times(path: &str) -> Vec<String> {
    let list_path = format!("{path}.times.txt");
    run_ffmpeg(&[
        "-hide_banner", "-loglevel", "error", "-nostdin", "-y", "-i", path, "-map", "0:v:0", "-c", "copy", "-f", "framecrc", &list_path,
    ]);

    // framecrc lines: stream, dts, pts, duration, size, crc. The header lines start with '#'.
    let text = std::fs::read_to_string(&list_path).unwrap();
    let mut times: Vec<String> =
        text.lines().filter(|line| !line.starts_with('#')).map(|line| line.split(',').nth(2).unwrap().trim().to_string()).collect();
    times.sort_by_key(|pts| pts.parse::<i64>().unwrap());
    times
}

/// The files of the fixture folder whose name starts with `prefix`.
fn files_starting_with(prefix: &str) -> Vec<String> {
    let mut files: Vec<String> = std::fs::read_dir(&clips().folder)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .filter(|path| path.file_name().unwrap().to_string_lossy().starts_with(prefix))
        .map(|path| path.to_string_lossy().into_owned())
        .collect();
    files.sort();
    files
}

fn file_name_without_extension(path: &str) -> String {
    Path::new(path).file_stem().unwrap().to_string_lossy().into_owned()
}

#[test]
fn video_layouts_preserve_eye_order_and_padding_with_fast_projection() {
    if ffmpeg_test_support::skip_because_ffmpeg_is_missing("video_layouts_preserve_eye_order_and_padding_with_fast_projection") {
        return;
    }

    verify_video_layouts(ProjectionMode::Fast);
}

#[test]
fn video_layouts_preserve_eye_order_and_padding_with_precise_projection() {
    if ffmpeg_test_support::skip_because_ffmpeg_is_missing("video_layouts_preserve_eye_order_and_padding_with_precise_projection") {
        return;
    }

    verify_video_layouts(ProjectionMode::Precise);
}

fn verify_video_layouts(projection: ProjectionMode) {
    let source = probe(&clips().ten_bit_clip_with_audio_path);
    let settings = ConversionSettings {
        projection,
        trim: TrimRange::new(None, Some(TimeSpan::from_seconds(0.020))),
        ..precise_settings(&source, LensMaskMode::Feathered)
    };
    let encoder = EncoderOptions { codec: VideoCodec::H264, audio: AudioMode::None, quality: 0, ..EncoderOptions::default() };
    let request = ExportRequest::new(source.path.clone(), clips().new_output_path(".mp4"), settings, encoder);

    let export_and_read_luma = |layout: VideoOutputLayout, stereo: StereoLayout, horizontal_bound: f64| -> Vec<u8> {
        let path = clips().new_output_path(".mp4");
        let result = export(&ExportRequest { output_path: path.clone(), layout, ..request.clone() });
        assert_eq!(1, result.frames_written, "{layout:?}");
        assert!(result.vr180_metadata_written, "{layout:?}");
        let metadata = vr180_metadata_reader::read(Path::new(&path)).unwrap();
        assert_eq!(Some(stereo), metadata.stereo(), "{layout:?}");
        assert_eq!(Some(layout), metadata.detected_layout());
        assert_eq!(Some("equi"), metadata.projection_type.as_deref(), "{layout:?}");
        assert_eq!(Some(horizontal_bound), metadata.bounds_left_fraction, "{layout:?}");
        assert_eq!(Some(horizontal_bound), metadata.bounds_right_fraction, "{layout:?}");
        assert_eq!(Some(0.0), metadata.bounds_top_fraction, "{layout:?}");
        assert_eq!(Some(0.0), metadata.bounds_bottom_fraction, "{layout:?}");
        let (width, height) = layout.get_dimensions(EYE_SIZE, TheaterCrop::Wide);
        let fields = probe_stream_fields(&path, "v:0", "width,height,color_range");
        assert_eq!(width, fields["width"].parse::<i32>().unwrap(), "{layout:?}");
        assert_eq!(height, fields["height"].parse::<i32>().unwrap(), "{layout:?}");
        assert_eq!("pc", fields["color_range"], "{layout:?}");

        let raw_path = clips().new_output_path(".raw");
        run_ffmpeg(&[
            "-hide_banner", "-loglevel", "error", "-nostdin", "-y", "-i", &path,
            "-frames:v", "1", "-threads:v", "1", "-f", "rawvideo", &raw_path,
        ]);
        let mut luma = std::fs::read(&raw_path).unwrap();
        luma.truncate((width * height) as usize);
        luma
    };

    let stereo180 = export_and_read_luma(VideoOutputLayout::Stereo180, StereoLayout::LeftRight, 0.25);
    let stereo360 = export_and_read_luma(VideoOutputLayout::Stereo360, StereoLayout::TopBottom, 0.0);
    let mono180 = export_and_read_luma(VideoOutputLayout::Mono180, StereoLayout::Monoscopic, 0.25);
    let mono360 = export_and_read_luma(VideoOutputLayout::Mono360, StereoLayout::Monoscopic, 0.0);

    const EYE: usize = EYE_SIZE as usize;
    const PACKED_WIDTH: usize = EYE * 2;
    const PAD: usize = EYE / 2;
    assert_eq!(PACKED_WIDTH * EYE, stereo180.len());
    assert_eq!(PACKED_WIDTH * PACKED_WIDTH, stereo360.len());
    assert_eq!(EYE * EYE, mono180.len());
    assert_eq!(PACKED_WIDTH * EYE, mono360.len());
    for row in 0..EYE {
        let left_eye = &stereo180[row * PACKED_WIDTH..row * PACKED_WIDTH + EYE];
        let right_eye = &stereo180[row * PACKED_WIDTH + EYE..row * PACKED_WIDTH + 2 * EYE];
        assert!(left_eye == &stereo360[row * PACKED_WIDTH + PAD..row * PACKED_WIDTH + PAD + EYE], "{projection:?}, row {row}");
        assert!(
            right_eye == &stereo360[(EYE + row) * PACKED_WIDTH + PAD..(EYE + row) * PACKED_WIDTH + PAD + EYE],
            "{projection:?}, row {row}"
        );
        assert!(left_eye == &mono180[row * EYE..(row + 1) * EYE], "{projection:?}, row {row}");
        assert!(left_eye == &mono360[row * PACKED_WIDTH + PAD..row * PACKED_WIDTH + PAD + EYE], "{projection:?}, row {row}");
        assert!(mono360[row * PACKED_WIDTH..row * PACKED_WIDTH + PAD].iter().all(|value| *value == 0), "{projection:?}, row {row}");
        let after_right_eye = (EYE + row) * PACKED_WIDTH + PAD + EYE;
        assert!(stereo360[after_right_eye..after_right_eye + PAD].iter().all(|value| *value == 0), "{projection:?}, row {row}");
    }
}

#[test]
fn theater_exports_use_rectilinear_eye_dimensions_without_spherical_metadata() {
    if ffmpeg_test_support::skip_because_ffmpeg_is_missing("theater_exports_use_rectilinear_eye_dimensions_without_spherical_metadata")
    {
        return;
    }

    let source = probe(&clips().ten_bit_clip_with_audio_path);
    let settings = ConversionSettings {
        trim: TrimRange::new(None, Some(TimeSpan::from_seconds(0.020))),
        ..precise_settings(&source, LensMaskMode::Feathered)
    };
    let encoder = EncoderOptions { codec: VideoCodec::H264, audio: AudioMode::None, ..EncoderOptions::default() };
    let request = ExportRequest {
        layout: VideoOutputLayout::StereoTheater,
        theater_crop: TheaterCrop::Tall,
        ..ExportRequest::new(source.path.clone(), clips().new_output_path(".mp4"), settings, encoder)
    };

    let stereo = export(&request);
    let mono = export(&ExportRequest {
        layout: VideoOutputLayout::MonoTheater,
        theater_crop: TheaterCrop::Portrait,
        output_path: clips().new_output_path(".mp4"),
        ..request.clone()
    });

    assert!(!stereo.vr180_metadata_written);
    assert!(!mono.vr180_metadata_written);
    let stereo_metadata = vr180_metadata_reader::read(Path::new(&stereo.output_path)).unwrap();
    assert!(!stereo_metadata.has_spherical_box);
    assert_eq!(Some(StereoLayout::LeftRight), stereo_metadata.stereo());
    assert!(!vr180_metadata_reader::read(Path::new(&mono.output_path)).unwrap().has_spherical_box);
    let stereo_fields = probe_stream_fields(&stereo.output_path, "v:0", "width,height");
    let mono_fields = probe_stream_fields(&mono.output_path, "v:0", "width,height");
    assert_eq!("512", stereo_fields["width"]);
    assert_eq!("288", stereo_fields["height"]);
    assert_eq!("256", mono_fields["width"]);
    assert_eq!("454", mono_fields["height"]);
}

#[test]
fn theater_mode2_changes_display_aspect_without_changing_pixels() {
    if ffmpeg_test_support::skip_because_ffmpeg_is_missing("theater_mode2_changes_display_aspect_without_changing_pixels") {
        return;
    }

    let source = probe(&clips().ten_bit_clip_with_audio_path);
    let settings = ConversionSettings {
        trim: TrimRange::new(None, Some(TimeSpan::from_seconds(0.020))),
        ..precise_settings(&source, LensMaskMode::Feathered)
    };
    let encoder = EncoderOptions { codec: VideoCodec::H264, quality: 0, audio: AudioMode::None, ..EncoderOptions::default() };
    let request = ExportRequest {
        layout: VideoOutputLayout::StereoTheater,
        ..ExportRequest::new(source.path.clone(), clips().new_output_path(".mp4"), settings, encoder)
    };
    let square = export(&request);
    let narrow = export(&ExportRequest {
        theater_mode: TheaterDisplayMode::Mode2,
        output_path: clips().new_output_path(".mp4"),
        ..request.clone()
    });

    let decode_pixels = |path: &str, expected_ratio: &str| -> Vec<u8> {
        let fields = probe_stream_fields(path, "v:0", "width,height,sample_aspect_ratio");
        assert_eq!("512", fields["width"]);
        assert_eq!("144", fields["height"]);
        assert_eq!(expected_ratio, fields["sample_aspect_ratio"]);
        let metadata = vr180_metadata_reader::read(Path::new(path)).unwrap();
        assert_eq!(Some(StereoLayout::LeftRight), metadata.stereo());
        assert!(!metadata.has_spherical_box);

        let raw_path = clips().new_output_path(".raw");
        run_ffmpeg(&[
            "-hide_banner", "-loglevel", "error", "-y", "-i", path, "-frames:v", "1", "-threads:v", "1", "-f", "rawvideo", &raw_path,
        ]);
        std::fs::read(&raw_path).unwrap()
    };

    assert!(decode_pixels(&square.output_path, "1:1") == decode_pixels(&narrow.output_path, "1:2"));
}

/// Takes the luma plane of a video as it is stored (no range or matrix conversion); 8-bit files only.
const STORED_LUMA: &str = "extractplanes=y";

/// Brightness of an RGB picture (a PNG) on the full 0..255 scale.
const RGB_BRIGHTNESS: &str = "format=gray";

/// The same brightness for a limited-range BT.709 video: convert to RGB exactly as the preview does, then as for a PNG.
const LIMITED_RANGE_VIDEO_BRIGHTNESS: &str =
    "scale=in_color_matrix=bt709:in_range=tv:flags=accurate_rnd+full_chroma_int,format=rgb24,format=gray";

/// Mean value (8-bit scale) of a rectangle of the first frame of a file, after the given filter.
fn mean_luma(path: &str, luma_filter: &str, x: i32, y: i32, width: i32, height: i32) -> f64 {
    let raw_path = clips().new_output_path(".raw");
    run_ffmpeg(&[
        "-hide_banner", "-loglevel", "error", "-nostdin", "-y", "-i", path,
        "-vf", &format!("{luma_filter},crop={width}:{height}:{x}:{y}"), "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "gray", &raw_path,
    ]);
    let bytes = std::fs::read(&raw_path).unwrap();
    bytes.iter().map(|value| f64::from(*value)).sum::<f64>() / bytes.len() as f64
}

#[test]
fn export_writes_the_same_kind_of_file_as_the_fast_export() {
    if ffmpeg_test_support::skip_because_ffmpeg_is_missing("export_writes_the_same_kind_of_file_as_the_fast_export") {
        return;
    }

    let source = probe(&clips().ten_bit_clip_with_audio_path);
    let trim = TrimRange::new(Some(TimeSpan::from_seconds(0.5)), Some(TimeSpan::from_seconds(2.5)));
    let encoder = EncoderOptions {
        codec: VideoCodec::H265,
        bit_depth: 10,
        speed: EncoderSpeed::Fast,
        audio: AudioMode::Copy,
        ..EncoderOptions::default()
    };
    let precise = ConversionSettings { trim, ..precise_settings(&source, LensMaskMode::Feathered) };
    let precise_path = clips().new_output_path(".mp4");
    let fast_path = clips().new_output_path(".mp4");
    let mut reports: Vec<ExportProgress> = Vec::new();

    let result = exporter::run(
        &ExportRequest::new(&clips().ten_bit_clip_with_audio_path, &precise_path, precise.clone(), encoder.clone()),
        Some(&mut |report: &ExportProgress| reports.push(report.clone())),
        &CancellationToken::none(),
    )
    .unwrap();
    export(&ExportRequest::new(
        &clips().ten_bit_clip_with_audio_path,
        &fast_path,
        ConversionSettings { projection: ProjectionMode::Fast, ..precise },
        encoder,
    ));

    assert_eq!(60, result.frames_written); // 2 s at 30000/1001 fps, the frames the fast export keeps
    assert!(result.vr180_metadata_written);
    assert_eq!(ExportStage::Done, reports.last().unwrap().stage);
    assert!(reports.iter().any(|report| report.stage == ExportStage::WritingMetadata));

    const FIELDS: &str = "codec_name,codec_tag_string,width,height,pix_fmt,nb_frames,avg_frame_rate,r_frame_rate,color_range,color_space,color_transfer,color_primaries";
    let video = probe_stream_fields(&precise_path, "v:0", FIELDS);
    let fast_video = probe_stream_fields(&fast_path, "v:0", FIELDS);
    assert_eq!("512", video["width"]);
    assert_eq!("256", video["height"]);
    assert_eq!("30000/1001", video["avg_frame_rate"]);
    assert_eq!("pc", video["color_range"]); // no colour transform: the source's tags pass through
    for field in FIELDS.split(',') {
        assert_eq!(fast_video[field], video[field], "{field}");
    }

    // Frame for frame the same time stamps, exact multiples of 1001/30000 s.
    let times = frame_times(&precise_path);
    assert_eq!(60, times.len());
    assert_eq!(frame_times(&fast_path).len(), times.len());
    let time_base = probe_stream_fields(&precise_path, "v:0", "time_base,start_time,duration");
    assert_eq!("1/30000", time_base["time_base"]);
    assert_eq!((0..60).map(|frame| (frame * 1001_i64).to_string()).collect::<Vec<String>>(), times);

    // Sound is there, starts with the picture, and is as long as the fast export's to within a frame.
    let audio = probe_stream_fields(&precise_path, "a:0", "codec_name,duration");
    let fast_audio = probe_stream_fields(&fast_path, "a:0", "codec_name,duration");
    assert_eq!("aac", audio["codec_name"]);
    let audio_seconds: f64 = audio["duration"].parse().unwrap();
    let fast_audio_seconds: f64 = fast_audio["duration"].parse().unwrap();
    assert!((fast_audio_seconds - 0.05..=fast_audio_seconds + 0.05).contains(&audio_seconds), "{audio_seconds} {fast_audio_seconds}");

    // The file decodes without complaint and carries the VR180 boxes.
    run_ffmpeg(&["-hide_banner", "-loglevel", "error", "-nostdin", "-i", &precise_path, "-f", "null", "-"]);
    let file_bytes = std::fs::read(&precise_path).unwrap();
    assert!(file_bytes.windows(4).any(|window| window == b"st3d"));
    assert!(file_bytes.windows(4).any(|window| window == b"sv3d"));

    // Nothing but the finished file is left behind.
    let left_behind: Vec<String> = files_starting_with(&format!("{}.", file_name_without_extension(&precise_path)))
        .into_iter()
        .filter(|path| path.ends_with(".mp4"))
        .collect();
    assert_eq!(vec![precise_path], left_behind);
}

#[test]
fn export_shows_picture_inside_the_lens_field_and_black_outside_it() {
    if ffmpeg_test_support::skip_because_ffmpeg_is_missing("export_shows_picture_inside_the_lens_field_and_black_outside_it") {
        return;
    }

    let source = probe(&clips().silent_clip_path);
    let output_path = clips().new_output_path(".mp4");
    let encoder = EncoderOptions {
        codec: VideoCodec::H264,
        bit_depth: 8,
        audio: AudioMode::None,
        inject_vr180_metadata: false,
        ..EncoderOptions::default()
    };

    let result = export(&ExportRequest::new(
        &clips().silent_clip_path,
        &output_path,
        precise_settings(&source, LensMaskMode::Feathered),
        encoder,
    ));

    assert_eq!(75, result.frames_written); // 3 s at 25 fps, whole clip
    assert!(!result.vr180_metadata_written);

    // The lens sees 70 degrees to each side; each eye's square spans 90. The middle of each eye is
    // picture, the corners (beyond 90 degrees diagonally) are the mask's black. The clip is limited
    // range, so black is code 16.
    const PROBE: i32 = 16;
    for eye_start in [0, EYE_SIZE] {
        let centre =
            mean_luma(&output_path, STORED_LUMA, eye_start + (EYE_SIZE / 2) - (PROBE / 2), (EYE_SIZE / 2) - (PROBE / 2), PROBE, PROBE);
        let corner = mean_luma(&output_path, STORED_LUMA, eye_start, 0, PROBE, PROBE);
        assert!(centre > 40.0, "The centre of the eye at column {eye_start} is dark ({centre:.1}).");
        assert!((15.0..=17.5).contains(&corner), "{corner}");
    }
}

#[test]
fn export_with_a_colour_transform_is_tagged_rec709_limited_range_and_still_black_outside_the_field() {
    if ffmpeg_test_support::skip_because_ffmpeg_is_missing(
        "export_with_a_colour_transform_is_tagged_rec709_limited_range_and_still_black_outside_the_field",
    ) {
        return;
    }

    let source = probe(&clips().ten_bit_clip_with_audio_path);
    let output_path = clips().new_output_path(".mp4");
    let settings = ConversionSettings {
        color: ColorTransform::from_built_in(BuiltInColorTransform::CanonLog3CinemaGamutToRec709),
        trim: TrimRange::new(None, Some(TimeSpan::from_seconds(0.5))),
        ..precise_settings(&source, LensMaskMode::Feathered)
    };
    let encoder = EncoderOptions {
        codec: VideoCodec::H264,
        bit_depth: 8,
        audio: AudioMode::None,
        inject_vr180_metadata: false,
        ..EncoderOptions::default()
    };

    let result = export(&ExportRequest::new(&clips().ten_bit_clip_with_audio_path, &output_path, settings, encoder));

    assert_eq!(15, result.frames_written); // frames 0..14 are before 0.5 s
    let video = probe_stream_fields(&output_path, "v:0", "color_range,color_space,color_transfer,color_primaries");
    assert_eq!("tv", video["color_range"]);
    assert_eq!("bt709", video["color_space"]);
    assert_eq!("bt709", video["color_transfer"]);
    assert_eq!("bt709", video["color_primaries"]);
    let corner = mean_luma(&output_path, STORED_LUMA, 0, 0, 16, 16);
    assert!((15.0..=17.5).contains(&corner), "{corner}");
}

#[test]
fn export_of_a_range_without_frames_fails_like_the_fast_export_and_leaves_no_file() {
    if ffmpeg_test_support::skip_because_ffmpeg_is_missing("export_of_a_range_without_frames_fails_like_the_fast_export_and_leaves_no_file")
    {
        return;
    }

    let source = probe(&clips().silent_clip_path);
    let output_path = clips().new_output_path(".mp4");

    // 25 fps: frames at 1.00 and 1.04 s; this range lies between them.
    let settings = ConversionSettings {
        trim: TrimRange::new(Some(TimeSpan::from_seconds(1.01)), Some(TimeSpan::from_seconds(1.03))),
        ..precise_settings(&source, LensMaskMode::Feathered)
    };
    let encoder = EncoderOptions { codec: VideoCodec::H264, bit_depth: 8, audio: AudioMode::None, ..EncoderOptions::default() };

    let error = exporter::run(
        &ExportRequest::new(&clips().silent_clip_path, &output_path, settings, encoder),
        None,
        &CancellationToken::none(),
    )
    .unwrap_err();

    let (message, _, _) = error.as_ffmpeg_failed().unwrap_or_else(|| panic!("expected FFmpegFailed, got {error:?}"));
    assert!(message.contains("trim range contains no frames"), "{message}");
    assert_eq!(Vec::<String>::new(), files_starting_with(&file_name_without_extension(&output_path)));
}

#[test]
fn export_cancelled_removes_the_partial_file() {
    if ffmpeg_test_support::skip_because_ffmpeg_is_missing("export_cancelled_removes_the_partial_file") {
        return;
    }

    let source = probe(&clips().ten_bit_clip_with_audio_path);
    let output_path = clips().new_output_path(".mp4");
    let cancellation = CancellationTokenSource::new();
    let mut cancel_on_first_frames = |report: &ExportProgress| {
        if report.frames_done > 0 {
            cancellation.cancel();
        }
    };

    // A large output and the slow preset, so that the export is still running when the first progress arrives.
    let settings = ConversionSettings { output_eye_size_pixels: 1024, ..precise_settings(&source, LensMaskMode::Feathered) };
    let encoder = EncoderOptions {
        codec: VideoCodec::H265,
        bit_depth: 10,
        speed: EncoderSpeed::Slow,
        audio: AudioMode::Copy,
        ..EncoderOptions::default()
    };

    let error = exporter::run(
        &ExportRequest::new(&clips().ten_bit_clip_with_audio_path, &output_path, settings, encoder),
        Some(&mut cancel_on_first_frames),
        &cancellation.token(),
    )
    .unwrap_err();
    assert!(error.is_cancelled(), "{error:?}");

    assert_eq!(Vec::<String>::new(), files_starting_with(&file_name_without_extension(&output_path)));
}

#[test]
fn export_without_a_lens_model_is_refused_before_anything_starts() {
    if ffmpeg_test_support::skip_because_ffmpeg_is_missing("export_without_a_lens_model_is_refused_before_anything_starts") {
        return;
    }

    let source = probe(&clips().silent_clip_path);
    let output_path = clips().new_output_path(".mp4");
    let settings = ConversionSettings {
        output_eye_size_pixels: EYE_SIZE,
        projection: ProjectionMode::Precise,
        ..ConversionSettings::create_default(&source, &lens_presets::all()[0])
    };

    let error = exporter::run(
        &ExportRequest::new(
            &clips().silent_clip_path,
            &output_path,
            settings,
            EncoderOptions { audio: AudioMode::None, ..EncoderOptions::default() },
        ),
        None,
        &CancellationToken::none(),
    )
    .unwrap_err();

    let Error::Api(api::Error::InvalidSettings { problems }) = &error else {
        panic!("expected InvalidSettings, got {error:?}");
    };
    assert!(problems.iter().any(|problem| problem.is_error() && problem.field == "Settings.Projection"));
    assert!(!Path::new(&output_path).exists());
}

#[test]
fn preview_is_a_side_by_side_png_the_same_through_both_entry_points() {
    if ffmpeg_test_support::skip_because_ffmpeg_is_missing("preview_is_a_side_by_side_png_the_same_through_both_entry_points") {
        return;
    }

    let source = probe(&clips().ten_bit_clip_with_audio_path);
    let settings = precise_settings(&source, LensMaskMode::Feathered);
    let token = CancellationToken::none();

    let first = preview_renderer::render_frame(&source, &settings, TimeSpan::from_seconds(1.0), 400, &token).unwrap();
    let direct = preview_renderer::render_preview(&source, &settings, TimeSpan::from_seconds(1.0), 400, None, &token).unwrap();
    assert!(matches!(&direct, preview_renderer::PreviewFrame::Rgb24 { width: 400, height: 200, rows } if rows.len() == 400 * 200 * 3));
    let again = direct.into_png().unwrap();
    let from_path =
        preview_renderer::render_frame_of_path(&clips().ten_bit_clip_with_audio_path, &settings, TimeSpan::from_seconds(1.0), 400, &token)
            .unwrap();

    let (width, height) = ffmpeg_test_support::read_png_size(&first);
    assert_eq!(400, width);
    assert_eq!(200, height);
    assert!(first == again);
    assert!(first == from_path);

    // The PNG is a real one: FFmpeg decodes it, picture in the middle of each eye, black in the corners.
    let png_path = clips().new_output_path(".png");
    std::fs::write(&png_path, &first).unwrap();
    assert!(mean_luma(&png_path, RGB_BRIGHTNESS, 92, 92, 16, 16) > 40.0);
    assert!(mean_luma(&png_path, RGB_BRIGHTNESS, 292, 92, 16, 16) > 40.0);
    assert!((0.0..=1.0).contains(&mean_luma(&png_path, RGB_BRIGHTNESS, 0, 0, 8, 8)));
    assert!((0.0..=1.0).contains(&mean_luma(&png_path, RGB_BRIGHTNESS, 392, 192, 8, 8)));
}

#[test]
fn preview_builds_its_two_maps_once_and_reuses_them_for_the_same_geometry() {
    if ffmpeg_test_support::skip_because_ffmpeg_is_missing("preview_builds_its_two_maps_once_and_reuses_them_for_the_same_geometry")
    {
        return;
    }

    let source = probe(&clips().ten_bit_clip_with_audio_path);
    let settings = precise_settings(&source, LensMaskMode::Feathered);
    let tools = ffmpeg_test_support::tools().unwrap();

    // An own cache: the shared one is used by other tests at the same time.
    let cache = RemapPlanCache::new(8, i64::MAX).unwrap();
    let render = |settings: &ConversionSettings, seconds: f64| {
        precise_preview::render(
            tools,
            &source,
            settings,
            TimeSpan::from_seconds(seconds),
            400,
            &CancellationToken::none(),
            Some(&cache),
            None,
            None,
        )
        .unwrap()
    };

    render(&settings, 1.0);
    assert_eq!(2, cache.count()); // one map per eye

    // Another frame and another colour: the same geometry, no new map.
    render(&settings, 2.0);
    render(
        &ConversionSettings {
            color: ColorTransform::from_built_in(BuiltInColorTransform::CanonLog3CinemaGamutToRec709),
            ..settings.clone()
        },
        1.0,
    );
    assert_eq!(2, cache.count());

    // Another horizon: two new maps.
    render(&ConversionSettings { horizon: Rotation::new(0.0, 0.0, 3.0), ..settings.clone() }, 1.0);
    assert_eq!(4, cache.count());
}

#[test]
fn preview_past_the_end_shows_the_last_frame() {
    if ffmpeg_test_support::skip_because_ffmpeg_is_missing("preview_past_the_end_shows_the_last_frame") {
        return;
    }

    let source = probe(&clips().ten_bit_clip_with_audio_path);
    let settings = precise_settings(&source, LensMaskMode::Feathered);
    let token = CancellationToken::none();

    // The clip is 3 s at 30000/1001 fps: frames 0..89, the last one at 2.97 s. Its neighbour differs.
    let last_frame_time = TimeSpan::from_seconds(89.0 * 1001.0 / 30000.0);
    let frame_before_time = TimeSpan::from_seconds(88.0 * 1001.0 / 30000.0);
    let past_the_end = preview_renderer::render_frame(&source, &settings, TimeSpan::from_seconds(100.0), 256, &token).unwrap();
    let last_frame = preview_renderer::render_frame(&source, &settings, last_frame_time, 256, &token).unwrap();
    let frame_before = preview_renderer::render_frame(&source, &settings, frame_before_time, 256, &token).unwrap();

    assert_eq!((256, 128), ffmpeg_test_support::read_png_size(&past_the_end));
    assert!(last_frame == past_the_end);
    assert!(frame_before != past_the_end);
}

#[test]
fn preview_with_a_colour_transform_shows_what_the_export_with_it_writes() {
    if ffmpeg_test_support::skip_because_ffmpeg_is_missing("preview_with_a_colour_transform_shows_what_the_export_with_it_writes") {
        return;
    }

    let source = probe(&clips().ten_bit_clip_with_audio_path);
    let plain = precise_settings(&source, LensMaskMode::Feathered);
    let graded = ConversionSettings {
        color: ColorTransform::from_built_in(BuiltInColorTransform::CanonLog3CinemaGamutToRec709),
        ..plain.clone()
    };
    let export_path = clips().new_output_path(".mov");
    let graded_path = clips().new_output_path(".png");
    let plain_path = clips().new_output_path(".png");
    let token = CancellationToken::none();

    let encoder = EncoderOptions {
        codec: VideoCodec::ProRes422HQ,
        audio: AudioMode::None,
        inject_vr180_metadata: false,
        ..EncoderOptions::default()
    };
    export(&ExportRequest::new(
        &clips().ten_bit_clip_with_audio_path,
        &export_path,
        ConversionSettings { trim: TrimRange::new(None, Some(TimeSpan::from_seconds(0.1))), ..graded.clone() },
        encoder,
    ));
    std::fs::write(&graded_path, preview_renderer::render_frame(&source, &graded, TimeSpan::ZERO, 2 * EYE_SIZE, &token).unwrap())
        .unwrap();
    std::fs::write(&plain_path, preview_renderer::render_frame(&source, &plain, TimeSpan::ZERO, 2 * EYE_SIZE, &token).unwrap()).unwrap();

    // The transform does something (the log curve lifts and stretches the test pattern), and the
    // preview with it agrees with the export with it: the export is limited range BT.709 after a
    // colour transform, brought to the PNG's scale for the comparison.
    let patches = [(100, 100), (140, 60), (60, 160), (EYE_SIZE + 100, 100), (EYE_SIZE + 150, 150)];
    let mut largest_effect: f64 = 0.0;
    for (x, y) in patches {
        let preview = mean_luma(&graded_path, RGB_BRIGHTNESS, x, y, 16, 16);
        let exported = mean_luma(&export_path, LIMITED_RANGE_VIDEO_BRIGHTNESS, x, y, 16, 16);
        let ungraded = mean_luma(&plain_path, RGB_BRIGHTNESS, x, y, 16, 16);
        assert!(
            (preview - exported).abs() < 2.5,
            "Patch at {x},{y}: graded preview {preview:.1}, graded export {exported:.1}."
        );
        largest_effect = largest_effect.max((preview - ungraded).abs());
    }

    assert!(largest_effect > 10.0, "The colour transform changed the preview by at most {largest_effect:.1} of 255.");
}

/// The first frame of a file as 8-bit brightness, after the given filter.
fn brightness_of_first_frame(path: &str, luma_filter: &str) -> Vec<u8> {
    let raw_path = clips().new_output_path(".raw");
    run_ffmpeg(&[
        "-hide_banner", "-loglevel", "error", "-nostdin", "-y", "-i", path,
        "-vf", luma_filter, "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "gray", &raw_path,
    ]);
    std::fs::read(&raw_path).unwrap()
}

/// Peak signal-to-noise ratio (dB, 8-bit scale) between two pictures of the same size over the
/// middle of both eyes (the central half of each eye's width and height, well inside the lens's
/// field), the second picture moved `shift_pixels` to the right first.
fn psnr_over_eye_centres(first: &[u8], second: &[u8], shift_pixels: i32) -> f64 {
    const WIDTH: i32 = 2 * EYE_SIZE;
    let mut sum_of_squares = 0.0;
    let mut count: i64 = 0;
    for eye_left in [0, EYE_SIZE] {
        for row in EYE_SIZE / 4..3 * EYE_SIZE / 4 {
            for column in eye_left + (EYE_SIZE / 4)..eye_left + (3 * EYE_SIZE / 4) {
                let difference =
                    f64::from(first[((row * WIDTH) + column) as usize]) - f64::from(second[((row * WIDTH) + column - shift_pixels) as usize]);
                sum_of_squares += difference * difference;
                count += 1;
            }
        }
    }

    let mean_square = (sum_of_squares / count as f64).max(1e-6);
    10.0 * (255.0 * 255.0 / mean_square).log10()
}

#[test]
fn preview_and_export_of_the_same_size_show_the_same_picture_pixel_for_pixel() {
    if ffmpeg_test_support::skip_because_ffmpeg_is_missing("preview_and_export_of_the_same_size_show_the_same_picture_pixel_for_pixel")
    {
        return;
    }

    let source = probe(&clips().silent_clip_path);
    let settings = precise_settings(&source, LensMaskMode::Feathered);
    let export_path = clips().new_output_path(".mov");
    let preview_path = clips().new_output_path(".png");

    // A lightly compressed export, so that what is compared is the remap and not the encoder.
    // An eye of 256 pixels shows less detail than this 640 pixel wide clip holds, so both the
    // export and the preview work from a reduced frame.
    let encoder = EncoderOptions {
        codec: VideoCodec::ProRes422HQ,
        audio: AudioMode::None,
        inject_vr180_metadata: false,
        ..EncoderOptions::default()
    };
    export(&ExportRequest::new(
        &clips().silent_clip_path,
        &export_path,
        ConversionSettings { trim: TrimRange::new(None, Some(TimeSpan::from_seconds(0.2))), ..settings.clone() },
        encoder,
    ));
    std::fs::write(
        &preview_path,
        preview_renderer::render_frame(&source, &settings, TimeSpan::ZERO, 2 * EYE_SIZE, &CancellationToken::none()).unwrap(),
    )
    .unwrap();

    // Both as brightness on the PNG's full scale (the export is limited range).
    let preview = brightness_of_first_frame(&preview_path, RGB_BRIGHTNESS);
    let exported = brightness_of_first_frame(&export_path, LIMITED_RANGE_VIDEO_BRIGHTNESS);
    assert_eq!((2 * EYE_SIZE * EYE_SIZE) as usize, preview.len());
    assert_eq!(preview.len(), exported.len());

    let aligned = psnr_over_eye_centres(&exported, &preview, 0);
    let shifted_by_one_pixel = psnr_over_eye_centres(&exported, &preview, 1);

    // Pixel for pixel the two agree closely, and the measure would notice a displacement of a
    // single pixel (the test pattern has sharp edges).
    assert!(aligned > 36.0, "Preview and export differ: PSNR {aligned:.1} dB over the eye centres.");
    assert!(
        shifted_by_one_pixel < aligned - 6.0,
        "The comparison is not sensitive to position: {aligned:.1} dB aligned, {shifted_by_one_pixel:.1} dB shifted by one pixel."
    );
}
