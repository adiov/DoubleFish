//! Port of tests/DoubleFish.Core.Tests/FFmpeg/PublicApiEndToEndTests.cs.
//!
//! Drives the public entry points exactly as the desktop app does: probe, default settings from
//! a lens preset, preview, export. Unlike the other tests in this folder these use the real
//! projection graph, the real LUT generator and the real VR180 metadata writer, so they prove
//! that the modules fit together.

use std::path::Path;

use crate::api::{
    self, AudioMode, BuiltInColorTransform, ColorTransform, ConversionSettings, EncoderOptions, EncoderSpeed, ExportProgress,
    ExportRequest, ExportStage, MediaInfo, TrimRange, VideoCodec,
};
use crate::ffmpeg::tests::ffmpeg_test_support::{probe_stream_fields, run_ffmpeg, skip_because_ffmpeg_is_missing, SyntheticClipFixture};
use crate::ffmpeg::tests::ffmpeg_test_support;
use crate::ffmpeg::{exporter, media_probe, preview_renderer, still_image_exporter, Error};
use crate::lenses::lens_presets;
use crate::{CancellationToken, TimeSpan};

fn clips() -> &'static SyntheticClipFixture {
    SyntheticClipFixture::shared()
}

fn create_small_settings(source: &MediaInfo) -> ConversionSettings {
    ConversionSettings { output_eye_size_pixels: 256, ..ConversionSettings::create_default(source, &lens_presets::all()[0]) }
}

fn probe(path: &str) -> MediaInfo {
    media_probe::probe(path, &CancellationToken::none()).unwrap()
}

fn contains(haystack: &[u8], needle: &[u8]) -> bool {
    haystack.windows(needle.len()).any(|window| window == needle)
}

#[test]
fn export_with_trim_colour_transform_and_metadata_writes_a_playable_vr180_file() {
    if skip_because_ffmpeg_is_missing("export_with_trim_colour_transform_and_metadata_writes_a_playable_vr180_file") {
        return;
    }

    let output_path = clips().new_output_path(".mp4");
    let source = probe(&clips().ten_bit_clip_with_audio_path);
    let settings = ConversionSettings {
        trim: TrimRange::new(Some(TimeSpan::from_seconds(0.5)), Some(TimeSpan::from_seconds(2.5))),
        color: ColorTransform::from_built_in(BuiltInColorTransform::CanonLog3CinemaGamutToRec709),
        ..create_small_settings(&source)
    };
    let encoder = EncoderOptions {
        codec: VideoCodec::H265,
        bit_depth: 10,
        speed: EncoderSpeed::Fast,
        audio: AudioMode::Copy,
        inject_vr180_metadata: true,
        ..EncoderOptions::default()
    };
    let mut reports: Vec<ExportProgress> = Vec::new();

    let result = exporter::run(
        &ExportRequest::new(&clips().ten_bit_clip_with_audio_path, &output_path, settings, encoder),
        Some(&mut |report: &ExportProgress| reports.push(report.clone())),
        &CancellationToken::none(),
    )
    .unwrap();

    assert!(result.vr180_metadata_written);
    assert_eq!(60, result.frames_written); // 2 s at 30000/1001 fps
    assert_eq!(ExportStage::Done, reports.last().unwrap().stage);
    assert!(reports.iter().any(|report| report.stage == ExportStage::WritingMetadata));

    // The file still opens and decodes after the metadata was written.
    let video = probe_stream_fields(
        &output_path,
        "v:0",
        "codec_name,codec_tag_string,width,height,pix_fmt,nb_frames,color_range,color_space,color_transfer,color_primaries",
    );
    assert_eq!("hevc", video["codec_name"]);
    assert_eq!("hvc1", video["codec_tag_string"]);
    assert_eq!("512", video["width"]);
    assert_eq!("256", video["height"]);
    assert_eq!("yuv420p10le", video["pix_fmt"]);
    assert_eq!("60", video["nb_frames"]);
    assert_eq!("tv", video["color_range"]);
    assert_eq!("bt709", video["color_space"]);
    assert_eq!("bt709", video["color_transfer"]);
    assert_eq!("bt709", video["color_primaries"]);
    assert_eq!("aac", probe_stream_fields(&output_path, "a:0", "codec_name")["codec_name"]);
    run_ffmpeg(&["-hide_banner", "-loglevel", "error", "-nostdin", "-i", &output_path, "-f", "null", "-"]);

    // The VR180 boxes of the Spherical Video V2 specification are present.
    let file_bytes = std::fs::read(&output_path).unwrap();
    assert!(contains(&file_bytes, b"st3d"));
    assert!(contains(&file_bytes, b"sv3d"));

    // Nothing but the finished file is left behind.
    let prefix = format!("{}.", Path::new(&output_path).file_stem().unwrap().to_string_lossy());
    let files_of_this_export: Vec<String> = std::fs::read_dir(&clips().folder)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .filter(|path| path.file_name().unwrap().to_string_lossy().starts_with(&prefix))
        .map(|path| path.to_string_lossy().into_owned())
        .collect();
    assert_eq!(vec![output_path], files_of_this_export);
}

#[test]
fn export_existing_output_is_refused_unless_overwrite_is_allowed() {
    if skip_because_ffmpeg_is_missing("export_existing_output_is_refused_unless_overwrite_is_allowed") {
        return;
    }

    let output_path = clips().new_output_path(".mp4");
    std::fs::write(&output_path, "an earlier export").unwrap();
    let source = probe(&clips().silent_clip_path);
    let request = ExportRequest::new(
        &clips().silent_clip_path,
        &output_path,
        create_small_settings(&source),
        EncoderOptions { codec: VideoCodec::H264, audio: AudioMode::None, inject_vr180_metadata: false, ..EncoderOptions::default() },
    );

    let error = exporter::run(&request, None, &CancellationToken::none()).unwrap_err();
    let Error::Api(api::Error::InvalidSettings { problems }) = &error else {
        panic!("expected InvalidSettings, got {error:?}");
    };
    assert!(problems.iter().any(|problem| problem.is_error() && problem.field == "OutputPath"));
    assert_eq!("an earlier export", std::fs::read_to_string(&output_path).unwrap());

    let result =
        exporter::run(&ExportRequest { overwrite_existing_output: true, ..request }, None, &CancellationToken::none()).unwrap();

    assert_eq!(75, result.frames_written);
    assert!(!result.vr180_metadata_written);
    assert_eq!("h264", probe_stream_fields(&output_path, "v:0", "codec_name")["codec_name"]);
}

#[test]
fn preview_returns_a_side_by_side_png_no_wider_than_asked() {
    if skip_because_ffmpeg_is_missing("preview_returns_a_side_by_side_png_no_wider_than_asked") {
        return;
    }

    let source = probe(&clips().ten_bit_clip_with_audio_path);
    let settings = create_small_settings(&source);
    let token = CancellationToken::none();

    let from_path =
        preview_renderer::render_frame_of_path(&clips().ten_bit_clip_with_audio_path, &settings, TimeSpan::from_seconds(1.0), 400, &token)
            .unwrap();
    let from_info = preview_renderer::render_frame(&source, &settings, TimeSpan::from_seconds(1.0), 400, &token).unwrap();

    let (width, height) = ffmpeg_test_support::read_png_size(&from_path);
    assert!((2..=400).contains(&width), "{width}");
    assert_eq!(width, height * 2);
    assert!(from_path == from_info);
}

/// A JPEG of the first frame of the silent clip.
fn create_original_jpeg() -> String {
    let original = clips().new_output_path(".jpg");
    run_ffmpeg(&["-hide_banner", "-loglevel", "error", "-y", "-i", &clips().silent_clip_path, "-frames:v", "1", "-update", "1", &original]);
    original
}

#[test]
fn single_fisheye_previews_one_view_and_writes_monoscopic_jpeg() {
    use still_image_exporter::{StillImageExportRequest, StillImageLayout};

    if skip_because_ffmpeg_is_missing("single_fisheye_previews_one_view_and_writes_monoscopic_jpeg") {
        return;
    }

    let original = create_original_jpeg();
    let source = probe(&original);
    let preset = lens_presets::find_by_id(lens_presets::RF_714MM_WIDE_ID).unwrap();
    let settings = ConversionSettings { output_eye_size_pixels: 256, ..ConversionSettings::create_default(&source, preset) };

    let preview = preview_renderer::render_frame(&source, &settings, TimeSpan::ZERO, 256, &CancellationToken::none()).unwrap();
    assert_eq!((256, 256), ffmpeg_test_support::read_png_size(&preview));

    let output = clips().new_output_path(".jpg");
    let request = StillImageExportRequest {
        extend_to_360: true,
        layout: StillImageLayout::Mono180,
        ..StillImageExportRequest::new(source, output.clone(), settings)
    };
    still_image_exporter::run(&request, &CancellationToken::none()).unwrap();
    let result = probe(&output);
    assert_eq!((512, 256), (result.width, result.height));
}

#[test]
fn calibrated_single_fisheye_uses_one_view_for_precise_preview_playback_and_export() {
    use crate::api::{ProjectionMode, VideoOutputLayout};
    use crate::calibration::sensor_area_tag::SensorAreaTag;
    use crate::calibration::{calibrated_settings, rf_714mm_single_fisheye};
    use crate::ffmpeg::video_playback::VideoPlayback;

    if skip_because_ffmpeg_is_missing("calibrated_single_fisheye_uses_one_view_for_precise_preview_playback_and_export") {
        return;
    }

    let token = CancellationToken::none();
    let video = probe(&clips().silent_clip_path);
    let sensor = SensorAreaTag {
        sensor_width_nanometres: 36_000_000,
        sensor_height_nanometres: 36_000_000_i64 * i64::from(video.height) / i64::from(video.width),
        camera_roll_degrees: None,
        camera_tilt_degrees: None,
    };
    let model = rf_714mm_single_fisheye::create("RF7-14mm F2.8-3.5 L FISHEYE STM", &sensor, video.width, video.height);
    let settings = ConversionSettings {
        output_eye_size_pixels: 256,
        trim: TrimRange::new(None, Some(TimeSpan::from_seconds(0.020))),
        ..calibrated_settings::create(&video, &model, ProjectionMode::Precise).unwrap()
    };
    assert!(settings.is_single_fisheye);

    let preview = preview_renderer::render_frame(&video, &settings, TimeSpan::ZERO, 256, &token).unwrap();
    assert_eq!((256, 256), ffmpeg_test_support::read_png_size(&preview));

    {
        let mut playback = VideoPlayback::open(&video, Some(&settings), &settings.trim, 256, &token).unwrap();
        assert_eq!((256, 256), (playback.width(), playback.height()));
        assert!(playback.read_next_frame(&mut vec![0_u8; 256 * 256 * 3]).unwrap());
    }

    let movie_path = clips().new_output_path(".mp4");
    let movie = ExportRequest {
        layout: VideoOutputLayout::Mono180,
        ..ExportRequest::new(
            &clips().silent_clip_path,
            &movie_path,
            settings,
            EncoderOptions { codec: VideoCodec::H264, audio: AudioMode::None, ..EncoderOptions::default() },
        )
    };
    exporter::run(&movie, None, &token).unwrap();
    let rendered = probe(&movie_path);
    assert_eq!((256, 256), (rendered.width, rendered.height));
}

#[test]
fn single_fisheye_uses_edited_lens_for_theater_movie_and_jpeg() {
    use crate::api::{EyeCalibration, TheaterCrop, VideoOutputLayout};
    use still_image_exporter::{StillImageExportRequest, StillImageLayout};

    if skip_because_ffmpeg_is_missing("single_fisheye_uses_edited_lens_for_theater_movie_and_jpeg") {
        return;
    }

    let token = CancellationToken::none();
    let original = create_original_jpeg();
    let source = probe(&original);
    let preset = lens_presets::find_by_id(lens_presets::RF_714MM_WIDE_ID).unwrap();
    let base_settings = ConversionSettings::create_default(&source, preset);
    let settings = ConversionSettings {
        left_eye: EyeCalibration { center_x_pixels: 302.0, ..base_settings.left_eye },
        output_eye_size_pixels: 256,
        ..base_settings.clone()
    };

    const CROP: TheaterCrop = TheaterCrop::Tall;
    let preview =
        still_image_exporter::render_theater_preview_with_crop(&source, &settings, 256, StillImageLayout::MonoTheater, CROP, &token)
            .unwrap();
    let centered_preview = still_image_exporter::render_theater_preview_with_crop(
        &source,
        &ConversionSettings { left_eye: base_settings.left_eye, ..settings.clone() },
        256,
        StillImageLayout::MonoTheater,
        CROP,
        &token,
    )
    .unwrap();
    assert_eq!((256, 288), ffmpeg_test_support::read_png_size(&preview));
    assert!(preview != centered_preview);

    let photo_path = clips().new_output_path(".jpg");
    let still = StillImageExportRequest {
        layout: StillImageLayout::MonoTheater,
        mono_theater_crop: CROP,
        ..StillImageExportRequest::new(source.clone(), photo_path.clone(), settings.clone())
    };
    still_image_exporter::run(&still, &token).unwrap();
    let photo = probe(&photo_path);
    assert_eq!((256, 288), (photo.width, photo.height));

    let movie_path = clips().new_output_path(".mp4");
    let movie = ExportRequest {
        layout: VideoOutputLayout::MonoTheater,
        theater_crop: CROP,
        ..ExportRequest::new(
            &clips().silent_clip_path,
            &movie_path,
            ConversionSettings { trim: TrimRange::new(None, Some(TimeSpan::from_seconds(0.020))), ..settings },
            EncoderOptions { codec: VideoCodec::H264, audio: AudioMode::None, ..EncoderOptions::default() },
        )
    };
    assert!(!movie.validate(None).iter().any(|problem| problem.is_error()));
    let rendered = exporter::run(&movie, None, &token).unwrap();
    assert_eq!(1, rendered.frames_written);
    assert!(!rendered.vr180_metadata_written);
    let output = probe(&movie_path);
    assert_eq!((256, 288), (output.width, output.height));
}

#[test]
fn preview_ignores_an_invalid_trim_but_rejects_other_invalid_settings() {
    if skip_because_ffmpeg_is_missing("preview_ignores_an_invalid_trim_but_rejects_other_invalid_settings") {
        return;
    }

    let source = probe(&clips().silent_clip_path);
    let backwards_trim = ConversionSettings {
        trim: TrimRange::new(Some(TimeSpan::from_seconds(2.0)), Some(TimeSpan::from_seconds(1.0))),
        ..create_small_settings(&source)
    };
    let odd_size = ConversionSettings { output_eye_size_pixels: 257, ..create_small_settings(&source) };
    let token = CancellationToken::none();

    let png = preview_renderer::render_frame(&source, &backwards_trim, TimeSpan::ZERO, 256, &token).unwrap();

    assert_eq!(256, ffmpeg_test_support::read_png_size(&png).0);
    let outcome = preview_renderer::render_frame(&source, &odd_size, TimeSpan::ZERO, 256, &token);
    assert!(matches!(outcome, Err(Error::Api(api::Error::InvalidSettings { .. }))), "{outcome:?}");
}