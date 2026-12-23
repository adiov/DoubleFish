//! Port of tests/DoubleFish.Core.Tests/FFmpeg/PreviewRendererTests.cs.
//!
//! Renders real preview frames. The converted preview is exercised through
//! `PreviewRenderer.RenderGraphFrameAsync` with a stand-in filter graph, so these tests cover the
//! process handling (seek, PNG on standard output, end of clip, cancellation) independently of
//! the projection module.

use crate::api::{CalibrationSource, ColorTransform, FactoryLensModel, MediaInfo};
use crate::calibration::factory_lens_defaults;
use crate::ffmpeg::preview_command_builder;
use crate::support::test_support::ScratchFolder;
use crate::TimeSpan;

use crate::api::{BuiltInColorTransform, ConversionSettings, ProjectionMode, Rational};
use crate::calibration::calibrated_settings;
use crate::ffmpeg::tests::ffmpeg_test_support::{self, SyntheticClipFixture};
use crate::ffmpeg::{media_probe, preview_renderer, r5c_mp4_source_preview, Error};
use crate::{CancellationToken, CancellationTokenSource};

/// A graph with the same input and output labels as the real one, producing a 2:1 frame.
const STAND_IN_GRAPH: &str = "[0:v]scale=320:160[vout]";

fn index_of(arguments: &[String], option: &str) -> usize {
    arguments.iter().position(|argument| argument == option).unwrap_or_else(|| panic!("{option} is missing"))
}

fn value_after<'a>(arguments: &'a [String], option: &str) -> &'a str {
    &arguments[index_of(arguments, option) + 1]
}

#[test]
fn converted_frame_arguments_seek_before_the_input_and_write_one_png_to_standard_output() {
    let list = preview_command_builder::build_converted_frame_arguments(
        r"C:\clips\my clip.mp4",
        TimeSpan::from_seconds(12.5),
        STAND_IN_GRAPH,
        Some("bt2020nc"),
        true,
        false,
    )
    .unwrap();

    assert!(index_of(&list, "-ss") < index_of(&list, "-i"), "-ss must be an input option.");
    assert_eq!("12.5", value_after(&list, "-ss"));
    assert_eq!(r"C:\clips\my clip.mp4", value_after(&list, "-i"));

    // The conversion to 8 bit RGB is part of the graph: the clip's own
    // matrix under the scale filter's name for it, and exact rounding.
    assert_eq!(
        format!("{STAND_IN_GRAPH};[vout]scale=in_color_matrix=bt2020:flags=bilinear+accurate_rnd+full_chroma_int,format=rgb24[vpng]"),
        value_after(&list, "-filter_complex")
    );
    assert_eq!("[vpng]", value_after(&list, "-map"));
    assert_eq!("1", value_after(&list, "-frames:v"));
    assert_eq!("image2pipe", value_after(&list, "-f"));
    assert_eq!("png", value_after(&list, "-c:v"));
    assert_eq!("rgb24", value_after(&list, "-pix_fmt"));
    assert_eq!("pipe:1", list.last().unwrap());
    assert!(list.iter().any(|argument| argument == "-noautorotate"));
    assert!(list.iter().any(|argument| argument == "-nostdin"));
}

#[test]
fn converted_frame_arguments_name_the_matrix_for_the_conversion_to_rgb() {
    for (source_color_matrix, expected_scale_start) in [
        (None, "scale=in_color_matrix=bt709:flags="), // untagged: BT.709, like the LUT step and HD players
        (Some("smpte170m"), "scale=in_color_matrix=smpte170m:flags="),
        (Some("ycgco"), "scale=flags="), // the scale filter cannot name it: follow the frames' tag
    ] {
        let arguments = preview_command_builder::build_converted_frame_arguments(
            r"C:\clips\a.mp4",
            TimeSpan::ZERO,
            STAND_IN_GRAPH,
            source_color_matrix,
            true,
            false,
        )
        .unwrap();

        let graph = value_after(&arguments, "-filter_complex");
        assert!(graph.contains(&format!("[vout]{expected_scale_start}")), "{graph}");
    }
}

#[test]
fn converted_frame_arguments_name_no_matrix_when_the_graph_already_ends_in_rgb() {
    for source_color_matrix in [Some("bt709"), None] {
        // After a LUT (or for an RGB clip) the picture is RGB. FFmpeg 7.1 does not ignore a YCbCr
        // matrix named for it: it converts to YCbCr and back with two matrices and shifts the colours.
        let arguments = preview_command_builder::build_converted_frame_arguments(
            r"C:\clips\a.mp4",
            TimeSpan::ZERO,
            STAND_IN_GRAPH,
            source_color_matrix,
            false,
            false,
        )
        .unwrap();

        let graph = value_after(&arguments, "-filter_complex");
        assert!(graph.ends_with("[vout]scale=flags=bilinear+accurate_rnd+full_chroma_int,format=rgb24[vpng]"), "{graph}");
        assert!(!graph.contains("in_color_matrix"));
    }
}

#[test]
fn source_frame_arguments_scale_down_but_never_up() {
    let list = preview_command_builder::build_source_frame_arguments(r"C:\clips\a.mp4", TimeSpan::from_seconds(-3.0), 1280, "").unwrap();

    assert_eq!("0", value_after(&list, "-ss"));
    assert_eq!(
        "[0:v]scale=w='min(iw,1280)':h=-2:flags=bilinear+accurate_rnd+full_chroma_int,format=rgb24[vpng]",
        value_after(&list, "-filter_complex")
    );
    assert_eq!("[vpng]", value_after(&list, "-map"));

    // One decoder thread for the first picture only, as an option of the input; none for a still.
    let input = list.iter().position(|argument| argument == "-i").unwrap();
    assert_eq!(["-threads", "1"], list[input - 2..input]);
    for (path, seconds) in [(r"C:\clips\a.mp4", 0.5), (r"C:\clips\a.JPG", 0.0)] {
        let other = preview_command_builder::build_source_frame_arguments(path, TimeSpan::from_seconds(seconds), 1280, "").unwrap();
        assert!(!other.iter().any(|argument| argument == "-threads"), "{path} at {seconds}");
    }
    assert!(matches!(
        preview_command_builder::build_source_frame_arguments(r"C:\clips\a.mp4", TimeSpan::ZERO, 1, ""),
        Err(crate::ffmpeg::Error::Api(crate::api::Error::ArgumentOutOfRange { .. }))
    ));
}

/// The C# test takes its clip description from `SyntheticClip.Info` (a helper of the Calibration
/// tests) and its folder from `TemporaryDirectory` (Color tests); here both are made in place.
#[test]
fn source_preview_lut_runs_before_scaling_only_for_recorded_r5c_dual_fisheye() {
    let source = MediaInfo {
        path: "clip.MP4".to_string(),
        width: 3840,
        height: 2160,
        video_codec: "hevc".to_string(),
        pixel_format: "yuv422p10le".to_string(),
        bit_depth: 10,
        color_matrix: Some("bt709".to_string()),
        ..MediaInfo::default()
    };
    let lens = FactoryLensModel {
        is_eos_r5c: true,
        source: CalibrationSource::ClipMetadata,
        ..factory_lens_defaults::create_model(factory_lens_defaults::rf_52mm_dual_fisheye(), source.width, source.height, None, None)
            .unwrap()
    };
    let folder = ScratchFolder::new("source_preview_lut_runs_before_scaling");
    let lut_path = folder.path_text_of("preview.cube");
    std::fs::write(&lut_path, "LUT_3D_SIZE 2\n0 0 0\n1 0 0\n0 1 0\n1 1 0\n0 0 1\n1 0 1\n0 1 1\n1 1 1").unwrap();
    let color = ColorTransform::from_cube_lut(&lut_path).unwrap();

    let prefix = preview_command_builder::get_source_filter_prefix(&source, Some(&lens), Some(&color)).unwrap();
    assert!(prefix.starts_with("scale=in_chroma_loc=left:in_color_matrix=bt709,format=gbrp16le,lut3d="), "{prefix}");
    assert!(preview_command_builder::build_sized_source_rgb_graph(640, 360, &prefix).contains(":interp=tetrahedral,scale=w=640"));
    assert_eq!("", preview_command_builder::get_source_filter_prefix(&source, Some(&lens), Some(&ColorTransform::none())).unwrap());
    assert_eq!(
        "",
        preview_command_builder::get_source_filter_prefix(&source, Some(&FactoryLensModel { is_eos_r5c: false, ..lens.clone() }), Some(&color))
            .unwrap()
    );
    assert_eq!(
        "",
        preview_command_builder::get_source_filter_prefix(
            &source,
            Some(&FactoryLensModel { source: CalibrationSource::LensDefault, ..lens.clone() }),
            Some(&color)
        )
        .unwrap()
    );
}

/// `SyntheticClip.Info(path, width, height)` of the Calibration tests.
fn synthetic_clip_info(path: &str, width: i32, height: i32) -> MediaInfo {
    MediaInfo {
        path: path.to_string(),
        width,
        height,
        frame_rate: Rational::new(30000, 1001),
        duration: TimeSpan::from_seconds(1.0),
        video_codec: "hevc".to_string(),
        pixel_format: "yuv422p10le".to_string(),
        bit_depth: 10,
        has_audio: false,
        ..MediaInfo::default()
    }
}

fn probe(path: &str) -> MediaInfo {
    media_probe::probe(path, &CancellationToken::none()).unwrap()
}

#[test]
fn paused_mp4_cache_preserves_pixels_after_horizon_changes() {
    let Some(path) = crate::support::test_support::file_text("DOUBLEFISH_TEST_R5C_MP4_CLIP") else {
        println!("paused_mp4_cache skipped: set DOUBLEFISH_TEST_R5C_MP4_CLIP.");
        return;
    };
    if ffmpeg_test_support::skip_because_ffmpeg_is_missing("paused_mp4_cache") {
        return;
    }
    let token = CancellationToken::none();
    let source = probe(&path);
    let lens = crate::calibration::clip_calibration::read(&path, &source, &token).unwrap().model;
    if !source.is_r5c_dual_fisheye_mp4(lens.as_ref()) {
        println!("paused_mp4_cache skipped: needs a calibrated R5 C MP4.");
        return;
    }
    let mut settings = calibrated_settings::create(&source, &lens.unwrap(), ProjectionMode::Precise).unwrap();
    if r5c_mp4_source_preview::try_create_converter(&source, settings.lens_model.as_ref(), Some(&settings.color), &token).0.is_none() {
        println!("paused_mp4_cache skipped: this clip requires the FFmpeg colour conversion path.");
        return;
    }
    let cache = preview_renderer::PreviewFrameCache::default();
    let time = TimeSpan::from_seconds(2.0);
    let render = |settings: &ConversionSettings, cache: Option<&preview_renderer::PreviewFrameCache>| {
        let frame = preview_renderer::render_preview_with_cache(&source, settings, time, 1000, None, &token, cache).unwrap();
        let preview_renderer::PreviewFrame::Rgb24 { rows, .. } = frame else { panic!("expected RGB24") };
        rows
    };
    render(&settings, Some(&cache));
    assert!(cache.may_reuse(&source, time));
    settings.horizon = crate::api::Rotation::new(0.0, 0.0, 1.0);
    let cached = render(&settings, Some(&cache));
    assert!(cached == render(&settings, None));
}

#[test]
fn managed_avc_preview_assist_requires_both_the_recorded_profile_and_selected_transform() {
    let source = MediaInfo {
        video_codec: "h264".to_string(),
        pixel_format: "yuv420p".to_string(),
        bit_depth: 8,
        color_range: Some("tv".to_string()),
        color_primaries: Some("bt2020".to_string()),
        color_matrix: Some("bt2020nc".to_string()),
        color_transfer: Some("smpte2084".to_string()),
        ..synthetic_clip_info("clip.MP4", 3840, 2160)
    };
    let lens = FactoryLensModel {
        is_eos_r5c: true,
        source: CalibrationSource::ClipMetadata,
        ..factory_lens_defaults::create_model(factory_lens_defaults::rf_52mm_dual_fisheye(), source.width, source.height, None, None)
            .unwrap()
    };
    let pq = ColorTransform::from_built_in(BuiltInColorTransform::Bt2020PqToRec709);
    let hlg = ColorTransform::from_built_in(BuiltInColorTransform::Bt2020HlgToRec709);
    let none = ColorTransform::none();
    let token = CancellationToken::none();
    let try_create_converter = |source: &MediaInfo, lens: &FactoryLensModel, color: &ColorTransform| {
        r5c_mp4_source_preview::try_create_converter(source, Some(lens), Some(color), &token)
    };

    let (converter, assist) = try_create_converter(&source, &lens, &pq);
    assert!(converter.is_some());
    assert!(assist.is_some());
    let (converter, assist) = try_create_converter(&source, &lens, &none);
    assert!(converter.is_some());
    assert!(assist.is_none());
    assert!(try_create_converter(&source, &lens, &hlg).0.is_none());
    assert!(try_create_converter(&source, &lens, &ColorTransform::from_cube_lut("custom.cube").unwrap()).0.is_none());
    assert!(try_create_converter(&source, &FactoryLensModel { is_eos_r5c: false, ..lens.clone() }, &pq).0.is_none());

    let hevc = MediaInfo { video_codec: "hevc".to_string(), pixel_format: "yuv422p10le".to_string(), bit_depth: 10, ..source.clone() };
    let (converter, assist) = try_create_converter(&hevc, &lens, &pq);
    assert!(converter.is_some());
    assert!(assist.is_some());
    let (converter, assist) = try_create_converter(&hevc, &lens, &none);
    assert!(converter.is_some());
    assert!(assist.is_none());
}

#[test]
fn clamp_to_last_frame_keeps_times_inside_the_clip() {
    let source = MediaInfo {
        path: "clip.mp4".to_string(),
        width: 640,
        height: 320,
        frame_rate: Rational::new(25, 1),
        duration: TimeSpan::from_seconds(3.0),
        video_codec: "h264".to_string(),
        pixel_format: "yuv420p".to_string(),
        bit_depth: 8,
        has_audio: false,
        ..MediaInfo::default()
    };

    assert_eq!(TimeSpan::ZERO, preview_renderer::clamp_to_last_frame(&source, TimeSpan::from_seconds(-1.0)));
    assert_eq!(TimeSpan::from_seconds(1.0), preview_renderer::clamp_to_last_frame(&source, TimeSpan::from_seconds(1.0)));

    // The last frame starts at 2.96 s; the clamp aims half a frame earlier.
    crate::support::test_support::assert_equal_precision(
        2.94,
        preview_renderer::clamp_to_last_frame(&source, TimeSpan::from_seconds(99.0)).total_seconds(),
        6,
    );

    let unknown_length = MediaInfo { duration: TimeSpan::ZERO, ..source.clone() };
    assert_eq!(TimeSpan::from_seconds(99.0), preview_renderer::clamp_to_last_frame(&unknown_length, TimeSpan::from_seconds(99.0)));
}

#[test]
fn render_graph_frame_returns_a_png_of_the_graphs_size() {
    if ffmpeg_test_support::skip_because_ffmpeg_is_missing("render_graph_frame_returns_a_png_of_the_graphs_size") {
        return;
    }
    let clips = SyntheticClipFixture::shared();
    let source = probe(&clips.ten_bit_clip_with_audio_path);

    let png = preview_renderer::render_graph_frame(
        ffmpeg_test_support::tools().unwrap(),
        &source,
        TimeSpan::from_seconds(1.5),
        STAND_IN_GRAPH,
        &CancellationToken::none(),
        true,
    )
    .unwrap();

    assert_eq!((320, 160), ffmpeg_test_support::read_png_size(&png));

    // Byte 24 of a PNG is the bit depth, byte 25 the colour type (2 = RGB).
    assert_eq!(8, png[24]);
    assert_eq!(2, png[25]);
}

#[test]
fn render_graph_frame_different_times_give_different_frames() {
    if ffmpeg_test_support::skip_because_ffmpeg_is_missing("render_graph_frame_different_times_give_different_frames") {
        return;
    }
    let clips = SyntheticClipFixture::shared();
    let source = probe(&clips.silent_clip_path);
    let render = |seconds: f64| {
        preview_renderer::render_graph_frame(
            ffmpeg_test_support::tools().unwrap(),
            &source,
            TimeSpan::from_seconds(seconds),
            STAND_IN_GRAPH,
            &CancellationToken::none(),
            true,
        )
        .unwrap()
    };

    let early = render(0.2);
    let late = render(2.2);
    let early_again = render(0.2);

    assert_ne!(early, late);
    assert_eq!(early, early_again);
}

#[test]
fn render_graph_frame_time_past_the_end_gives_the_last_frame() {
    if ffmpeg_test_support::skip_because_ffmpeg_is_missing("render_graph_frame_time_past_the_end_gives_the_last_frame") {
        return;
    }
    let clips = SyntheticClipFixture::shared();
    let source = probe(&clips.silent_clip_path);
    let render = |seconds: f64| {
        preview_renderer::render_graph_frame(
            ffmpeg_test_support::tools().unwrap(),
            &source,
            TimeSpan::from_seconds(seconds),
            STAND_IN_GRAPH,
            &CancellationToken::none(),
            true,
        )
        .unwrap()
    };

    let past_the_end = render(500.0);

    // The clip has 75 frames at 25 fps; the last one starts at 2.96 s.
    let last_frame = render(2.96);

    assert_eq!((320, 160), ffmpeg_test_support::read_png_size(&past_the_end));
    assert_eq!(last_frame, past_the_end);
}

#[test]
fn render_graph_frame_bad_graph_surfaces_ffmpegs_error() {
    if ffmpeg_test_support::skip_because_ffmpeg_is_missing("render_graph_frame_bad_graph_surfaces_ffmpegs_error") {
        return;
    }
    let clips = SyntheticClipFixture::shared();
    let source = probe(&clips.silent_clip_path);

    let error = preview_renderer::render_graph_frame(
        ffmpeg_test_support::tools().unwrap(),
        &source,
        TimeSpan::ZERO,
        "[0:v]nosuchfilter=1[vout]",
        &CancellationToken::none(),
        true,
    )
    .unwrap_err();

    let (message, exit_code, error_output) = error.as_ffmpeg_failed().expect("an FFmpegFailedException");
    assert_ne!(0, exit_code);
    assert!(error_output.contains("nosuchfilter"), "{error_output}");
    assert!(message.starts_with("FFmpeg could not render the preview frame"), "{message}");
}

#[test]
fn render_graph_frame_cancelled_token_throws() {
    if ffmpeg_test_support::skip_because_ffmpeg_is_missing("render_graph_frame_cancelled_token_throws") {
        return;
    }
    let clips = SyntheticClipFixture::shared();
    let source = probe(&clips.silent_clip_path);
    let cancellation = CancellationTokenSource::new();
    cancellation.cancel();

    let outcome = preview_renderer::render_graph_frame(
        ffmpeg_test_support::tools().unwrap(),
        &source,
        TimeSpan::ZERO,
        STAND_IN_GRAPH,
        &cancellation.token(),
        true,
    );
    assert!(matches!(outcome, Err(Error::Cancelled)), "{outcome:?}");
}

#[test]
fn jpeg_renders_its_only_picture_in_source_fast_and_precise_views() {
    if ffmpeg_test_support::skip_because_ffmpeg_is_missing("jpeg_renders_its_only_picture_in_source_fast_and_precise_views") {
        return;
    }
    let clips = SyntheticClipFixture::shared();
    let jpeg = clips.new_output_path(".JPG");
    ffmpeg_test_support::run_ffmpeg(&[
        "-hide_banner", "-loglevel", "error", "-nostdin", "-y", "-i", &clips.silent_clip_path,
        "-frames:v", "1", "-update", "1", &jpeg,
    ]);

    let source = probe(&jpeg);
    assert!(source.is_still_image);
    assert!(!probe(&clips.silent_clip_path).is_still_image);

    let model =
        factory_lens_defaults::create_model(factory_lens_defaults::rf_s_39mm_dual_fisheye(), source.width, source.height, None, None)
            .unwrap();
    let settings = calibrated_settings::create(&source, &model, ProjectionMode::Precise).unwrap();
    let any_time = TimeSpan::from_seconds(99.0);
    let token = CancellationToken::none();

    assert_eq!(
        (320, 160),
        ffmpeg_test_support::read_png_size(&preview_renderer::render_source_frame_of_path(&jpeg, any_time, 320, &token).unwrap())
    );
    assert_eq!(
        (320, 160),
        ffmpeg_test_support::read_png_size(
            &preview_renderer::render_frame(
                &source,
                &ConversionSettings { projection: ProjectionMode::Fast, ..settings.clone() },
                any_time,
                320,
                &token
            )
            .unwrap()
        )
    );
    assert_eq!(
        (320, 160),
        ffmpeg_test_support::read_png_size(&preview_renderer::render_frame(&source, &settings, any_time, 320, &token).unwrap())
    );
}

#[test]
fn render_source_frame_scales_down_keeping_the_aspect_ratio() {
    if ffmpeg_test_support::skip_because_ffmpeg_is_missing("render_source_frame_scales_down_keeping_the_aspect_ratio") {
        return;
    }
    let clips = SyntheticClipFixture::shared();
    let png = preview_renderer::render_source_frame_of_path(
        &clips.ten_bit_clip_with_audio_path,
        TimeSpan::from_seconds(1.0),
        320,
        &CancellationToken::none(),
    )
    .unwrap();

    assert_eq!((320, 160), ffmpeg_test_support::read_png_size(&png));
}

#[test]
fn render_source_frame_never_scales_up() {
    if ffmpeg_test_support::skip_because_ffmpeg_is_missing("render_source_frame_never_scales_up") {
        return;
    }
    let clips = SyntheticClipFixture::shared();
    let png =
        preview_renderer::render_source_frame_of_path(&clips.silent_clip_path, TimeSpan::from_seconds(1.0), 4000, &CancellationToken::none())
            .unwrap();

    assert_eq!((SyntheticClipFixture::CLIP_WIDTH, SyntheticClipFixture::CLIP_HEIGHT), ffmpeg_test_support::read_png_size(&png));
}

#[test]
fn render_source_frame_time_past_the_end_gives_the_last_frame() {
    if ffmpeg_test_support::skip_because_ffmpeg_is_missing("render_source_frame_time_past_the_end_gives_the_last_frame") {
        return;
    }
    let clips = SyntheticClipFixture::shared();
    let token = CancellationToken::none();
    let past_the_end =
        preview_renderer::render_source_frame_of_path(&clips.silent_clip_path, TimeSpan::from_seconds(500.0), 320, &token).unwrap();
    let last_frame =
        preview_renderer::render_source_frame_of_path(&clips.silent_clip_path, TimeSpan::from_seconds(2.96), 320, &token).unwrap();

    assert_eq!(last_frame, past_the_end);
}

#[test]
fn render_source_frame_missing_file_throws_file_not_found() {
    if ffmpeg_test_support::skip_because_ffmpeg_is_missing("render_source_frame_missing_file_throws_file_not_found") {
        return;
    }
    let clips = SyntheticClipFixture::shared();
    let missing = std::path::Path::new(&clips.folder).join("missing.mp4").to_string_lossy().into_owned();
    let outcome = preview_renderer::render_source_frame_of_path(&missing, TimeSpan::ZERO, 320, &CancellationToken::none());
    assert!(matches!(outcome, Err(Error::FileNotFound { .. })), "{outcome:?}");
}

#[test]
fn jpeg_export_writes_the_selected_stereo_layout() {
    use crate::ffmpeg::still_image_exporter::{self, StillImageExportRequest, StillImageLayout};

    if ffmpeg_test_support::skip_because_ffmpeg_is_missing("jpeg_export_writes_the_selected_stereo_layout") {
        return;
    }

    let clips = SyntheticClipFixture::shared();
    let jpeg = clips.new_output_path(".JPG");
    ffmpeg_test_support::run_ffmpeg(&[
        "-hide_banner", "-loglevel", "error", "-nostdin", "-y", "-i", &clips.silent_clip_path, "-frames:v", "1", "-update", "1", &jpeg,
    ]);

    let source = media_probe::probe(&jpeg, &CancellationToken::none()).unwrap();
    let model =
        factory_lens_defaults::create_model(factory_lens_defaults::rf_s_39mm_dual_fisheye(), source.width, source.height, None, None)
            .unwrap();
    let settings = ConversionSettings {
        output_eye_size_pixels: 256,
        ..calibrated_settings::create(&source, &model, ProjectionMode::Precise).unwrap()
    };
    let cases = [
        (StillImageLayout::Stereo180, false, 256),
        (StillImageLayout::Stereo180, true, 512),
        (StillImageLayout::Theater16x9, false, 144),
        (StillImageLayout::Theater8x9, false, 288),
        (StillImageLayout::TheaterUncropped, false, 288),
    ];

    for (layout, extend_to_360, height) in cases {
        let path = clips.new_output_path(".JPG");
        let request = StillImageExportRequest {
            image_quality: 5,
            extend_to_360,
            layout,
            ..StillImageExportRequest::new(source.clone(), path.clone(), settings.clone())
        };
        still_image_exporter::run(&request, &CancellationToken::none()).unwrap();

        let output = media_probe::probe(&path, &CancellationToken::none()).unwrap();
        assert!(output.is_still_image, "{layout:?}");
        assert_eq!((512, height), (output.width, output.height), "{layout:?}");
        assert_eq!("yuvj422p", output.pixel_format, "{layout:?}");
        assert!(request.validate().iter().any(|problem| problem.is_error() && problem.field == "OutputPath"), "{layout:?}");
    }
}
