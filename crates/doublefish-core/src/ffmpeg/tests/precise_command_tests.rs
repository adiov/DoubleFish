//! Port of tests/DoubleFish.Core.Tests/FFmpeg/PreciseCommandTests.cs.
//!
//! The pure parts of the precise export: which frames a trim range means, which raw frame layout
//! is chosen, and the two FFmpeg command lines. No process is started here.
//!
//! Not ported yet:
// TODO(port): needs the bundled shader beside the test executable (ExportRequest.ActiveNeuralShaderPath, Api): NeuralUpscaleCanUseTheBundledShaderOrSelectACustomShader


use crate::api::{
    AudioMode, BuiltInColorTransform, CalibrationSource, ColorTransform, ConversionSettings, EncoderOptions, ExportRequest,
    FactoryLensModel, MediaInfo, ProjectionMode, Rational, TheaterCrop, TheaterDisplayMode, TrimRange, VideoCodec, VideoOutputLayout,
};
use crate::calibration::{calibrated_settings, factory_lens_defaults};
use crate::ffmpeg::export_command_builder::EncoderPlatform;
use crate::ffmpeg::precise_export_command_builder::{self, EncoderArgumentOptions};
use crate::ffmpeg::precise_frame_format::{self, PreciseFrameFormat};
use crate::ffmpeg::precise_frame_window::{self, PreciseFrameWindow};
use crate::ffmpeg::{export_command_builder, ffprobe_json_parser, precise_decode_command};
use crate::lenses::lens_presets;
use crate::projection::filter_graph_text;
use crate::remap::PlaneBlackLevels;
use crate::support::dotnet_path;
use crate::support::test_support::assert_equal_precision;
use crate::TimeSpan;

const NTSC_RATE: Rational = Rational::new(30000, 1001);
const NO_TIME_BASE: Rational = Rational::new(0, 0);

fn clip_with(pixel_format: &str, range: Option<&str>, matrix: Option<&str>, has_audio: bool) -> MediaInfo {
    MediaInfo {
        path: r"C:\clips\in put.mp4".to_string(),
        width: 3840,
        height: 2160,
        frame_rate: NTSC_RATE,
        duration: TimeSpan::from_seconds(10.0),
        video_codec: "hevc".to_string(),
        pixel_format: pixel_format.to_string(),
        bit_depth: 10,
        color_matrix: matrix.map(str::to_string),
        color_range: range.map(str::to_string),
        has_audio,
        audio_codec: has_audio.then(|| "aac".to_string()),
        ..MediaInfo::default()
    }
}

fn clip() -> MediaInfo {
    clip_with("yuv422p10le", Some("pc"), Some("bt709"), true)
}

fn clip_of_range(range: Option<&str>) -> MediaInfo {
    clip_with("yuv422p10le", range, Some("bt709"), true)
}

fn settings(clip: &MediaInfo) -> ConversionSettings {
    ConversionSettings { output_eye_size_pixels: 2048, ..ConversionSettings::create_default(clip, &lens_presets::all()[0]) }
}

fn frame_time_seconds(frame_index: f64) -> f64 {
    frame_index * 1001.0 / 30000.0
}

fn seconds(seconds: f64) -> Option<TimeSpan> {
    Some(TimeSpan::from_seconds(seconds))
}

/// `PreciseFrameWindow.Create(rate, trim)` with the C# defaults of the other two parameters.
fn window(frame_rate: Rational, trim: TrimRange) -> PreciseFrameWindow {
    PreciseFrameWindow::create(frame_rate, &trim, NO_TIME_BASE, TimeSpan::ZERO).unwrap()
}

fn r5c_lens(clip: &MediaInfo, is_eos_r5c: bool) -> FactoryLensModel {
    FactoryLensModel {
        is_eos_r5c,
        source: CalibrationSource::ClipMetadata,
        ..factory_lens_defaults::create_model(factory_lens_defaults::rf_52mm_dual_fisheye(), clip.width, clip.height, None, None).unwrap()
    }
}

fn index_of(arguments: &[String], option: &str) -> Option<usize> {
    arguments.iter().position(|argument| argument == option)
}

#[track_caller]
fn value_after<'a>(arguments: &'a [String], option: &str) -> &'a str {
    let index = index_of(arguments, option).unwrap_or_else(|| panic!("Option {option} is missing from: {}", arguments.join(" ")));
    &arguments[index + 1]
}

fn contains(arguments: &[String], argument: &str) -> bool {
    index_of(arguments, argument).is_some()
}

fn encoder_arguments(
    clip: &MediaInfo,
    settings: &ConversionSettings,
    encoder: &EncoderOptions,
    format: PreciseFrameFormat,
    window: &PreciseFrameWindow,
    output: &str,
    options: EncoderArgumentOptions,
) -> Vec<String> {
    precise_export_command_builder::build_encoder_arguments_for(EncoderPlatform::Nvidia, clip, settings, encoder, format, window, output, &options).unwrap()
}

// ---- PreciseFrameWindow ---------------------------------------------------

#[test]
fn whole_clip_needs_no_seek_and_no_length() {
    let window = window(NTSC_RATE, TrimRange::WHOLE_CLIP);

    assert_eq!(0, window.first_frame_index);
    assert_eq!(None, window.frame_count);
    assert_eq!(None, window.decoder_seek);
    assert_eq!(None, window.decoder_duration);
    assert_eq!(None, window.audio_seek);
    assert_eq!(None, window.audio_duration);
}

#[test]
fn trim_keeps_the_frames_whose_time_is_at_or_after_the_start_and_before_the_end() {
    // 0.5 s lies between frame 14 (0.467 s) and frame 15 (0.5005 s); 2.5 s between frames 74 and 75.
    let trim = TrimRange::new(seconds(0.5), seconds(2.5));

    let window = window(NTSC_RATE, trim);

    assert_eq!(15, window.first_frame_index);
    assert_eq!(Some(60), window.frame_count);

    // The decoder starts half a frame before frame 15 and stops half a frame after frame 74.
    assert_equal_precision(frame_time_seconds(14.5), window.decoder_seek.unwrap().total_seconds(), 6);
    assert_equal_precision(frame_time_seconds(60.0), window.decoder_duration.unwrap().total_seconds(), 6);

    // The sound starts at frame 15's own time and ends at the trim end.
    assert_equal_precision(frame_time_seconds(15.0), window.audio_seek.unwrap().total_seconds(), 6);
    assert_equal_precision(2.5 - frame_time_seconds(15.0), window.audio_duration.unwrap().total_seconds(), 6);
}

#[test]
fn trim_start_exactly_on_a_frame_selects_that_frame_not_the_next() {
    // Frame 30 is at exactly 1.001 s.
    let window = window(NTSC_RATE, TrimRange::new(seconds(1.001), None));

    assert_eq!(30, window.first_frame_index);
    assert_eq!(None, window.frame_count);
}

#[test]
fn trim_end_only_counts_from_the_first_frame_and_stops_the_decoder_half_a_frame_after_the_last() {
    // Frames 0..31 are before 1.06 s; frame 32 is at 1.0677 s.
    let window = window(NTSC_RATE, TrimRange::new(None, seconds(1.06)));

    assert_eq!(0, window.first_frame_index);
    assert_eq!(Some(32), window.frame_count);
    assert_eq!(None, window.decoder_seek);
    assert_equal_precision(frame_time_seconds(31.5), window.decoder_duration.unwrap().total_seconds(), 6);
    assert_eq!(None, window.audio_seek);
    assert_equal_precision(1.06, window.audio_duration.unwrap().total_seconds(), 6);
}

#[test]
fn when_the_clips_time_unit_is_one_frame_the_decoder_starts_and_stops_on_whole_units() {
    // In an MXF file FFmpeg counts video time in whole frames, so half a frame is half a unit
    // and FFmpeg's rounding of it goes either way. Frames 15..74 as above.
    let one_frame = Rational::new(1001, 30000);
    let trim = TrimRange::new(seconds(0.5), seconds(2.5));

    let window = PreciseFrameWindow::create(NTSC_RATE, &trim, one_frame, TimeSpan::ZERO).unwrap();

    assert_eq!(15, window.first_frame_index);
    assert_eq!(Some(60), window.frame_count);
    assert_equal_precision(frame_time_seconds(15.0), window.decoder_seek.unwrap().total_seconds(), 6);
    assert_equal_precision(frame_time_seconds(60.0), window.decoder_duration.unwrap().total_seconds(), 6);
    assert_equal_precision(frame_time_seconds(15.0), window.audio_seek.unwrap().total_seconds(), 6);

    // Without a trim start the decoder reads 32 whole units, not 31.5.
    let from_the_start = PreciseFrameWindow::create(NTSC_RATE, &TrimRange::new(None, seconds(1.06)), one_frame, TimeSpan::ZERO).unwrap();
    assert_eq!(Some(32), from_the_start.frame_count);
    assert_equal_precision(frame_time_seconds(32.0), from_the_start.decoder_duration.unwrap().total_seconds(), 6);
}

#[test]
fn when_the_clips_time_unit_is_fine_the_decoder_start_moves_by_less_than_one_unit() {
    // MP4 written by FFmpeg: units of 1/30000 s. Half a frame before frame 15 is 14514.5 units.
    let window =
        PreciseFrameWindow::create(NTSC_RATE, &TrimRange::new(seconds(0.5), seconds(2.5)), Rational::new(1, 30000), TimeSpan::ZERO)
            .unwrap();

    assert_equal_precision(14515.0 / 30000.0, window.decoder_seek.unwrap().total_seconds(), 6);
    assert_equal_precision(frame_time_seconds(60.0), window.decoder_duration.unwrap().total_seconds(), 6);
}

#[test]
fn a_time_unit_that_is_unknown_or_finer_than_ten_microseconds_leaves_the_decoder_times_alone() {
    let half_a_frame_before_15 = TimeSpan::from_seconds(frame_time_seconds(14.5));

    assert_eq!(
        half_a_frame_before_15,
        precise_frame_window::at_or_after_on_the_video_clock(half_a_frame_before_15, NO_TIME_BASE).unwrap()
    );
    assert_eq!(
        half_a_frame_before_15,
        precise_frame_window::at_or_after_on_the_video_clock(half_a_frame_before_15, Rational::new(1, 1_000_000)).unwrap()
    );
}

#[test]
fn a_picture_that_starts_half_a_frame_late_moves_the_slot_grid_by_that_fraction() {
    // 23.976 fps, picture 0.021 s after the file: 0.5035 frame durations. One whole slot comes
    // before the first picture, and the pictures sit 0.4965 frames (0.020708 s) before the slot times.
    let rate = Rational::new(24000, 1001);
    let video_start = TimeSpan::from_seconds(0.021);
    let frame_seconds = 1001.0 / 24000.0;

    assert_eq!(1, precise_frame_window::get_whole_slots_before_first_picture(rate, video_start));

    let from_the_start = PreciseFrameWindow::create(rate, &TrimRange::new(None, seconds(1.0)), NO_TIME_BASE, video_start).unwrap();
    assert_equal_precision(0.021 - frame_seconds, from_the_start.slot_grid_offset.total_seconds(), 6);
    assert_eq!(
        "fps=fps=24000/1001:round=near:start_time=-0.020708",
        precise_decode_command::build_constant_rate_filter(rate, from_the_start.seek_is_half_a_frame_early(), from_the_start.slot_grid_offset)
    );

    // Slot 10 shows picture 9, which is at 0.021 + 9 frames; the decoder starts half a frame before it.
    let trimmed =
        PreciseFrameWindow::create(rate, &TrimRange::new(seconds(10.0 * frame_seconds), None), NO_TIME_BASE, video_start).unwrap();
    assert_eq!(10, trimmed.first_frame_index);
    assert_equal_precision(0.021 + (8.5 * frame_seconds), trimmed.decoder_seek.unwrap().total_seconds(), 6);
    assert_equal_precision(10.0 * frame_seconds, trimmed.audio_seek.unwrap().total_seconds(), 6);
    assert_eq!(
        "fps=fps=24000/1001:round=down:start_time=0",
        precise_decode_command::build_constant_rate_filter(rate, trimmed.seek_is_half_a_frame_early(), trimmed.slot_grid_offset)
    );
}

#[test]
fn a_picture_that_starts_with_the_file_or_whole_frames_late_leaves_the_slot_grid_alone() {
    for (video_start_seconds, whole_slots) in [
        (0.0, 0),
        (0.52, 13),      // 25 fps: exactly 13 frame durations
        (0.5200004, 13), // as ffprobe might print it
    ] {
        let rate = Rational::new(25, 1);
        let video_start = TimeSpan::from_seconds(video_start_seconds);

        let window = PreciseFrameWindow::create(rate, &TrimRange::new(seconds(0.6), None), NO_TIME_BASE, video_start).unwrap();

        assert_eq!(whole_slots, precise_frame_window::get_whole_slots_before_first_picture(rate, video_start));
        assert_eq!(TimeSpan::ZERO, window.slot_grid_offset);
        assert_equal_precision(14.5 / 25.0, window.decoder_seek.unwrap().total_seconds(), 6);
        assert_eq!(
            "fps=fps=25/1:round=near:start_time=0",
            precise_decode_command::build_constant_rate_filter(rate, false, window.slot_grid_offset)
        );
    }
}

#[test]
fn range_between_two_frames_holds_no_frame() {
    // Both ends lie between frame 14 and frame 15.
    let trim = TrimRange::new(seconds(0.48), seconds(0.49));

    assert_eq!(Some(0), window(NTSC_RATE, trim).frame_count);
}

#[test]
fn trim_at_23976_frames_per_second_keeps_exactly_the_frames_inside_the_range() {
    // Frame n is at n x 1001 / 24000 s. 1.3 s lies between frames 31 (1.2930 s) and 32 (1.3347 s);
    // 3.7 s between frames 88 (3.6703 s) and 89 (3.7120 s). Frames 32..88 are inside: 57 of them.
    // (The fast export of the same range was measured to write 58 frames, starting 0.04 s late;
    // the two modes are documented as differing by up to one frame here.)
    let trim = TrimRange::new(seconds(1.3), seconds(3.7));

    let window = window(Rational::new(24000, 1001), trim);

    assert_eq!(32, window.first_frame_index);
    assert_eq!(Some(57), window.frame_count);
    assert_equal_precision(32.0 * 1001.0 / 24000.0, window.audio_seek.unwrap().total_seconds(), 6);
}

#[test]
fn only_a_seeking_window_puts_the_frames_half_way_between_the_output_slots() {
    assert!(!PreciseFrameWindow::WHOLE_CLIP.seek_is_half_a_frame_early());
    assert!(!window(NTSC_RATE, TrimRange::new(None, seconds(1.06))).seek_is_half_a_frame_early());
    assert!(window(NTSC_RATE, TrimRange::new(seconds(0.5), None)).seek_is_half_a_frame_early());
}

#[test]
fn unknown_frame_rate_is_refused() {
    let result = PreciseFrameWindow::create(Rational::new(0, 1), &TrimRange::WHOLE_CLIP, NO_TIME_BASE, TimeSpan::ZERO);

    assert!(matches!(result, Err(crate::ffmpeg::Error::Api(crate::api::Error::Argument { .. }))));
}

// ---- PreciseFrameFormat ---------------------------------------------------

#[test]
fn without_colour_transform_y_cb_cr_clips_stay_y_cb_cr_others_become_rgb() {
    for (pixel_format, range, expected_format, expected_rgb) in [
        ("yuv422p10le", Some("pc"), "yuv444p16le", false),
        ("yuv420p", Some("tv"), "yuv444p16le", false),
        ("yuv420p", None, "yuv444p16le", false),
        ("yuvj420p", Some("pc"), "yuv444p16le", false),
        ("p010le", Some("tv"), "yuv444p16le", false),
        ("yuyv422", Some("tv"), "yuv444p16le", false),
        ("uyvy422", Some("tv"), "yuv444p16le", false),
        ("yvyu422", Some("tv"), "yuv444p16le", false),
        ("gbrp10le", Some("pc"), "gbrp16le", true),
        ("rgb24", None, "gbrp16le", true),
    ] {
        let format = PreciseFrameFormat::for_export(&clip_with(pixel_format, range, Some("bt709"), true), &ColorTransform::none());

        assert_eq!(expected_format, format.pixel_format_name(), "{pixel_format}");
        assert_eq!(expected_rgb, format.is_rgb(), "{pixel_format}");
    }
}

#[test]
fn black_follows_the_range() {
    let full = PreciseFrameFormat::for_export(&clip_of_range(Some("pc")), &ColorTransform::none());
    let limited = PreciseFrameFormat::for_export(&clip_of_range(Some("tv")), &ColorTransform::none());
    let untagged = PreciseFrameFormat::for_export(&clip_of_range(None), &ColorTransform::none());

    // 10-bit codes arrive multiplied by 64: black is 0 (full range) or 64 x 64 (limited range).
    assert_eq!(0, full.black_levels().get(0));
    assert_eq!(64 * 64, limited.black_levels().get(0));
    assert_eq!(64 * 64, untagged.black_levels().get(0));
    assert_eq!(PlaneBlackLevels::NEUTRAL_CHROMA, full.black_levels().get(1));
    assert_eq!(PlaneBlackLevels::NEUTRAL_CHROMA, limited.black_levels().get(2));
}

#[test]
fn any_colour_transform_means_rgb_with_black_at_zero() {
    let log = ColorTransform::from_built_in(BuiltInColorTransform::CanonLog3CinemaGamutToRec709);

    let format = PreciseFrameFormat::for_export(&clip(), &log);

    assert!(format.is_rgb());
    assert_eq!("gbrp16le", format.pixel_format_name());
    assert_eq!([0, 0, 0], [format.black_levels().get(0), format.black_levels().get(1), format.black_levels().get(2)]);
}

#[test]
fn frame_bytes_are_six_per_pixel_and_huge_frames_are_refused() {
    assert_eq!(3840 * 2160 * 6, precise_frame_format::get_frame_bytes(3840, 2160).unwrap());
    assert!(matches!(
        precise_frame_format::get_frame_bytes(32768, 16384),
        Err(crate::ffmpeg::Error::Api(crate::api::Error::Argument { .. }))
    ));
}

// ---- Decoder command ------------------------------------------------------

#[test]
fn decoder_y_cb_cr_evens_the_timing_names_chroma_position_and_both_ranges_alike_and_writes_raw_frames_to_the_given_target() {
    let clip = clip_of_range(Some("pc"));
    let format = PreciseFrameFormat::for_export(&clip, &ColorTransform::none());

    let arguments = precise_export_command_builder::build_decoder_arguments(
        &clip,
        format,
        &PreciseFrameWindow::WHOLE_CLIP,
        None,
        false,
        clip.width,
        clip.height,
        r"\\.\pipe\frames",
        None,
        false,
    )
    .unwrap();

    let expected = [
        "-hide_banner",
        "-loglevel",
        "error",
        "-nostdin",
        "-y",
        "-noautorotate",
        "-i",
        &clip.path,
        "-filter_complex",
        "[0:v]fps=fps=30000/1001:round=near:start_time=0,\
         scale=in_chroma_loc=left:in_range=pc:out_range=pc:flags=bicubic+accurate_rnd+full_chroma_int,format=yuv444p16le[vraw]",
        "-map",
        "[vraw]",
        "-an",
        "-sn",
        "-dn",
        "-fps_mode",
        "passthrough",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "yuv444p16le",
        r"\\.\pipe\frames",
    ];
    assert_eq!(expected.as_slice(), arguments);
}

#[test]
fn decoder_limited_or_untagged_range_is_named_tv() {
    let clip = clip_of_range(None);
    let format = PreciseFrameFormat::for_export(&clip, &ColorTransform::none());

    let graph = precise_decode_command::build_conversion_to_raw_frames(&clip, format, None, false, clip.width, clip.height, false).unwrap();

    assert!(graph.starts_with("scale=in_chroma_loc=left:in_range=tv:out_range=tv:"), "{graph}");
}

#[test]
fn neural_upscale_runs_after_timing_and_before_conversion_to_the_remapper_format() {
    let clip = clip_of_range(Some("pc"));
    let shader_path = dotnet_path::get_full_path("ArtCNN proof shader.glsl").unwrap();
    let arguments = precise_export_command_builder::build_decoder_arguments(
        &clip,
        PreciseFrameFormat::YuvFullRange,
        &PreciseFrameWindow::WHOLE_CLIP,
        None,
        false,
        clip.width * 2,
        clip.height * 2,
        "pipe:1",
        Some(&shader_path),
        false,
    )
    .unwrap();

    assert_eq!("vulkan=doublefish", value_after(&arguments, "-init_hw_device"));
    let graph = value_after(&arguments, "-filter_complex");
    assert!(graph.contains("fps=30000/1001:round=near:start_time=0,libplacebo=w=iw*2:h=ih*2:format=yuv444p16le:"), "{graph}");
    assert!(
        graph.contains(&format!(
            "custom_shader_path={},scale=in_chroma_loc=left",
            filter_graph_text::quote_path_for_filter_option(&shader_path).unwrap()
        )),
        "{graph}"
    );
}

#[test]
fn decoder_for_a_smaller_output_reduces_the_frame_in_the_same_step() {
    let clip = clip_of_range(Some("pc"));

    let graph =
        precise_decode_command::build_conversion_to_raw_frames(&clip, PreciseFrameFormat::YuvFullRange, None, false, 1885, 1060, false)
            .unwrap();

    assert_eq!(
        "scale=w=1885:h=1060:in_chroma_loc=left:in_range=pc:out_range=pc:flags=bicubic+accurate_rnd+full_chroma_int,format=yuv444p16le",
        graph
    );
}

#[test]
fn decoder_of_an_rgb_clip_names_neither_matrix_nor_chroma_position() {
    // Naming a YCbCr matrix for an RGB picture makes FFmpeg convert it there and back with two matrices.
    let clip = clip_with("gbrp10le", Some("pc"), Some("bt709"), true);

    let plain =
        precise_decode_command::build_conversion_to_raw_frames(&clip, PreciseFrameFormat::Rgb, None, false, clip.width, clip.height, false)
            .unwrap();
    let with_lut = precise_decode_command::build_conversion_to_raw_frames(
        &clip,
        PreciseFrameFormat::Rgb,
        Some(r"C:\luts\look.cube"),
        false,
        clip.width,
        clip.height,
        false,
    )
    .unwrap();

    assert_eq!("scale=flags=bicubic+accurate_rnd+full_chroma_int,format=gbrp16le", plain);
    assert!(with_lut.starts_with("format=gbrp16le,lut3d=file="), "{with_lut}");
}

#[test]
fn decoder_trim_seeks_and_limits_before_the_input_rounds_down_and_stops_after_the_ranges_frames() {
    let clip = clip();
    let window = window(NTSC_RATE, TrimRange::new(seconds(0.5), seconds(2.5)));

    let arguments = precise_export_command_builder::build_decoder_arguments(
        &clip,
        PreciseFrameFormat::YuvFullRange,
        &window,
        None,
        false,
        clip.width,
        clip.height,
        "pipe:1",
        None,
        false,
    )
    .unwrap();

    let input = index_of(&arguments, "-i").unwrap();
    assert_eq!(["-ss", "0.483817", "-t", "2.002"].as_slice(), &arguments[input - 4..input]);

    // After a seek placed half a frame early the frames sit between the output slots: rounding down.
    assert!(value_after(&arguments, "-filter_complex").starts_with("[0:v]fps=fps=30000/1001:round=down:start_time=0,"));
    assert_eq!("60", value_after(&arguments, "-frames:v"));
}

#[test]
fn decoder_with_lut_converts_to_sixteen_bit_rgb_with_named_matrix_range_and_chroma_position_then_applies_the_lut() {
    let clip = clip_of_range(Some("tv"));

    let graph = precise_decode_command::build_conversion_to_raw_frames(
        &clip,
        PreciseFrameFormat::Rgb,
        Some(r"C:\luts\look.cube"),
        true,
        clip.width,
        clip.height,
        false,
    )
    .unwrap();

    assert!(
        graph.starts_with("setrange=pc,scale=in_range=pc:in_chroma_loc=left:in_color_matrix=bt709,format=gbrp16le,lut3d=file="),
        "{graph}"
    );
    assert!(graph.ends_with(":interp=tetrahedral"), "{graph}");
}

// ---- Encoder command ------------------------------------------------------

#[test]
fn encoder_aligned_r5c_stereo_aac_uses_the_absolute_picture_window_in_mp4() {
    for (time_scale, audio_start_pts, extension, mode, is_r5c, seek, duration, movie_scale) in [
        (60000, "0", "mp4", AudioMode::Copy, true, "0.216875", "0.350354", "240000"),
        (30000, "0", "mp4", AudioMode::Aac, true, "0.43375", "0.700708", "240000"),
        (30000, "1", "mp4", AudioMode::Copy, true, "0.433767", "0.7007", "30000"),
        (30000, "null", "mp4", AudioMode::Copy, true, "0.433767", "0.7007", "30000"),
        (30000, "0", "mov", AudioMode::Copy, true, "0.433767", "0.7007", "30000"),
        (30000, "0", "mp4", AudioMode::Copy, false, "0.433767", "0.7007", "30000"),
    ] {
        let probe = format!(
            r#"
            {{ "streams": [
                {{ "codec_name":"hevc", "codec_type":"video", "width":3840, "height":2160,
                  "r_frame_rate":"{time_scale}/1001", "avg_frame_rate":"{time_scale}/1001", "time_base":"1/{time_scale}",
                  "color_range":"tv", "color_primaries":"bt709", "color_transfer":"bt709", "color_space":"bt709" }},
                {{ "codec_name":"aac", "codec_type":"audio", "channels":2, "sample_rate":"48000", "start_pts":{audio_start_pts} }}
            ] }}
            "#
        );
        let clip = ffprobe_json_parser::parse(&probe, r"C:\clips\stereo.mp4").unwrap();
        assert_eq!(audio_start_pts == "0", clip.first_audio_starts_at_zero);
        let lens = r5c_lens(&clip, is_r5c);
        let frame_time = |frame: i32| TimeSpan::from_seconds(f64::from(frame) * 1001.0 / f64::from(time_scale));
        let trim = TrimRange::new(Some(frame_time(13)), Some(frame_time(34)));
        let settings = ConversionSettings { lens_model: Some(lens), projection: ProjectionMode::Precise, trim, ..settings(&clip) };
        let window = PreciseFrameWindow::create(clip.frame_rate, &trim, clip.video_time_base, TimeSpan::ZERO).unwrap();
        let encoder = EncoderOptions { codec: VideoCodec::H265, audio: mode, ..EncoderOptions::default() };
        let arguments = encoder_arguments(
            &clip,
            &settings,
            &encoder,
            PreciseFrameFormat::Rgb,
            &window,
            &format!(r"C:\out\stereo.{extension}"),
            EncoderArgumentOptions::default(),
        );

        assert_eq!(seek, value_after(&arguments, "-ss"));
        assert_eq!(duration, value_after(&arguments, "-t"));
        assert_eq!(movie_scale, value_after(&arguments, "-movie_timescale"));
    }
}

#[test]
fn encoder_four_capture_mono_tracks_pair_for_aac_and_stay_separate_for_copy() {
    for (is_r5c, four_mono_tracks, audio_mode, uses_stereo_pair) in [
        (true, true, AudioMode::Aac, true),
        (true, false, AudioMode::Aac, false),
        (false, true, AudioMode::Aac, false),
        (true, true, AudioMode::Copy, false),
    ] {
        let clip = MediaInfo { audio_codec: Some("pcm_s16le".to_string()), has_four_mono_pcm_48k_tracks: four_mono_tracks, ..clip() };
        let lens = r5c_lens(&clip, is_r5c);
        let settings = ConversionSettings { lens_model: Some(lens), ..settings(&clip) };
        let encoder = EncoderOptions { audio: audio_mode, ..EncoderOptions::default() };
        const OUTPUT: &str = r"C:outour-mono.mp4";
        let check = |arguments: Vec<String>, input_index: i32| {
            let graph = value_after(&arguments, "-filter_complex");
            assert_eq!(
                uses_stereo_pair,
                graph.contains(&format!(
                    "[{input_index}:a:0][{input_index}:a:1]join=inputs=2:channel_layout=stereo:map=0.0-FL|1.0-FR"
                ))
            );
            let expected_mapping = if uses_stereo_pair {
                "[stereoaudio]".to_string()
            } else if is_r5c && four_mono_tracks && audio_mode == AudioMode::Copy {
                format!("{input_index}:a")
            } else {
                format!("{input_index}:a:0")
            };
            let last_map = arguments.iter().rposition(|argument| argument == "-map").unwrap();
            assert_eq!(expected_mapping, arguments[last_map + 1]);
        };
        check(export_command_builder::build_for(EncoderPlatform::Nvidia, &clip, &settings, &encoder, "[0:v]null[vout]", OUTPUT).unwrap(), 0);
        check(
            encoder_arguments(
                &clip,
                &settings,
                &encoder,
                PreciseFrameFormat::Rgb,
                &PreciseFrameWindow::WHOLE_CLIP,
                OUTPUT,
                EncoderArgumentOptions::default(),
            ),
            1,
        );
    }
}

#[test]
fn encoder_reads_raw_frames_at_the_exact_rate_takes_sound_from_the_clip_and_shares_the_fast_exports_tail() {
    let clip = clip_of_range(Some("pc"));
    let settings = settings(&clip);
    let encoder = EncoderOptions { codec: VideoCodec::H265, bit_depth: 10, audio: AudioMode::Copy, ..EncoderOptions::default() };
    let window = window(NTSC_RATE, TrimRange::new(seconds(0.5), seconds(2.5)));

    let arguments = encoder_arguments(
        &clip,
        &settings,
        &encoder,
        PreciseFrameFormat::YuvFullRange,
        &window,
        r"C:\out\clip.partial-1234abcd.mp4",
        EncoderArgumentOptions::default(),
    );

    let expected_start = [
        "-hide_banner", "-loglevel", "error", "-y",
        "-f", "image2pipe", "-frame_size", "50331648", "-codec:v", "rawvideo", "-pixel_format", "yuv444p16le", "-video_size", "4096x2048", "-framerate", "30000/1001", "-i", "pipe:0",
        "-ss", "0.5005", "-t", "1.9995", "-vn", "-i", &clip.path,
        "-filter_complex",
        "[0:v]setparams=range=pc:colorspace=bt709[vout];[vout]scale=out_color_matrix=bt709:out_range=pc:out_chroma_loc=left,format=yuv420p10le,setparams=range=pc:colorspace=bt709[vfinal]",
        "-map", "[vfinal]", "-movie_timescale", "30000", "-map", "1:a:0", "-c:a", "copy", "-sn", "-dn",
    ];
    assert_eq!(expected_start.as_slice(), &arguments[..expected_start.len()]);

    // From the codec on, the arguments are those of the fast export for the same job.
    let fast_export =
        export_command_builder::build_for(EncoderPlatform::Nvidia, &clip, &settings, &encoder, "[0:v]null[vout]", r"C:\out\clip.partial-1234abcd.mp4").unwrap();
    let codec_in_fast = index_of(&fast_export, "-c:v").unwrap();
    assert_eq!(&fast_export[codec_in_fast..], &arguments[expected_start.len()..]);
}

#[test]
fn encoder_without_sound_has_no_second_input() {
    let clip = clip_with("yuv422p10le", Some("pc"), Some("bt709"), false);
    let encoder = EncoderOptions { codec: VideoCodec::H264, bit_depth: 8, audio: AudioMode::Copy, ..EncoderOptions::default() };

    let arguments = encoder_arguments(
        &clip,
        &settings(&clip),
        &encoder,
        PreciseFrameFormat::YuvFullRange,
        &PreciseFrameWindow::WHOLE_CLIP,
        r"C:\out\x.mp4",
        EncoderArgumentOptions::default(),
    );

    assert_eq!(1, arguments.iter().filter(|argument| *argument == "-i").count());
    assert!(contains(&arguments, "-an"));
    assert!(!contains(&arguments, &clip.path));
}

#[test]
fn encoder_prepacked420_preserves_samples_and_labels_left_chroma() {
    for codec in [VideoCodec::H264, VideoCodec::H265, VideoCodec::H265Nvenc] {
        let clip = MediaInfo {
            color_primaries: Some("bt709".to_string()),
            color_transfer: Some("bt709".to_string()),
            ..clip_of_range(Some("tv"))
        };
        let encoder = EncoderOptions { codec, bit_depth: 8, audio: AudioMode::None, ..EncoderOptions::default() };
        let arguments = encoder_arguments(
            &clip,
            &settings(&clip),
            &encoder,
            PreciseFrameFormat::YuvLimitedRange,
            &PreciseFrameWindow::WHOLE_CLIP,
            r"C:\out\x.mp4",
            EncoderArgumentOptions { prepacked420: true, ..EncoderArgumentOptions::default() },
        );

        assert_eq!("yuv420p", value_after(&arguments, "-pixel_format"));
        assert_eq!("yuv420p", value_after(&arguments, "-pix_fmt"));
        assert_eq!("left", value_after(&arguments, "-chroma_sample_location"));
        assert_eq!(
            "[0:v]setparams=range=tv:color_primaries=bt709:color_trc=bt709:colorspace=bt709[vout];[vout]null[vfinal]",
            value_after(&arguments, "-filter_complex")
        );
    }
}

#[test]
fn encoder_prepacked_display_assist_labels_the_converted_rec709_samples() {
    for codec in [VideoCodec::H264, VideoCodec::H265, VideoCodec::H265Nvenc] {
        let clip = MediaInfo {
            color_primaries: Some("bt2020".to_string()),
            color_transfer: Some("smpte2084".to_string()),
            ..clip_with("yuv422p10le", Some("tv"), Some("bt2020nc"), true)
        };
        let encoder = EncoderOptions { codec, bit_depth: 8, audio: AudioMode::None, ..EncoderOptions::default() };
        let settings =
            ConversionSettings { color: ColorTransform::from_built_in(BuiltInColorTransform::Bt2020PqToRec709), ..settings(&clip) };
        let arguments = encoder_arguments(
            &clip,
            &settings,
            &encoder,
            PreciseFrameFormat::Rgb,
            &PreciseFrameWindow::WHOLE_CLIP,
            r"C:\out\x.mp4",
            EncoderArgumentOptions { prepacked420: true, ..EncoderArgumentOptions::default() },
        );

        assert_eq!(
            "[0:v]setparams=range=tv:color_primaries=bt709:color_trc=bt709:colorspace=bt709[vout];[vout]null[vfinal]",
            value_after(&arguments, "-filter_complex")
        );
    }
}

#[test]
fn encoder_prepacked444_labels_native_dci_codes_without_rescaling() {
    let clip = MediaInfo {
        color_primaries: Some("smpte431".to_string()),
        color_transfer: Some("smpte428".to_string()),
        ..clip_of_range(Some("pc"))
    };
    let encoder =
        EncoderOptions { codec: VideoCodec::H265, hevc444: true, bit_depth: 10, audio: AudioMode::None, ..EncoderOptions::default() };
    let arguments = encoder_arguments(
        &clip,
        &settings(&clip),
        &encoder,
        PreciseFrameFormat::Rgb,
        &PreciseFrameWindow::WHOLE_CLIP,
        r"C:\out\dci.mp4",
        EncoderArgumentOptions { prepacked444: true, ..EncoderArgumentOptions::default() },
    );

    assert_eq!("yuv444p10le", value_after(&arguments, "-pixel_format"));
    assert_eq!("yuv444p10le", value_after(&arguments, "-pix_fmt"));
    assert_eq!(
        "[0:v]setparams=range=pc:color_primaries=smpte431:color_trc=smpte428:colorspace=bt709[vout];[vout]null[vfinal]",
        value_after(&arguments, "-filter_complex")
    );
}

#[test]
fn encoder_short_r5c_h265_movie_with_sound_disables_picture_reordering() {
    for (trim_count, total_pictures, audio, disables_reordering) in [
        (1, 300_u32, AudioMode::Copy, true),
        (2, 300, AudioMode::Aac, true),
        (3, 300, AudioMode::Copy, false),
        (0, 2, AudioMode::Copy, true),
        (1, 300, AudioMode::None, false),
    ] {
        let source = MediaInfo {
            width: 8192,
            height: 4320,
            reported_video_frame_count: Some(total_pictures),
            has_matching_video_frame_rates: true,
            ..clip()
        };
        let model = r5c_lens(&source, true);
        let trim = if trim_count == 0 {
            TrimRange::WHOLE_CLIP
        } else {
            TrimRange::new(Some(TimeSpan::ZERO), seconds(frame_time_seconds(f64::from(trim_count) - 0.05)))
        };
        let settings =
            ConversionSettings { trim, ..calibrated_settings::create(&source, &model, ProjectionMode::Precise).unwrap() };
        let encoder = EncoderOptions { codec: VideoCodec::H265, bit_depth: 8, audio, ..EncoderOptions::default() };
        let arguments = encoder_arguments(
            &source,
            &settings,
            &encoder,
            PreciseFrameFormat::Rgb,
            &window(source.frame_rate, trim),
            r"C:\out\clip.mp4",
            EncoderArgumentOptions { prepacked420: true, ..EncoderArgumentOptions::default() },
        );

        let index = index_of(&arguments, "-bf");
        assert_eq!(disables_reordering, index.is_some(), "{trim_count} of {total_pictures}");
        if let Some(index) = index {
            assert_eq!("0", arguments[index + 1]);
        }
    }
}

#[test]
fn mono_exports_feed_one_full_eye_to_the_encoder() {
    let clip = clip();
    let settings = settings(&clip);
    for layout in [VideoOutputLayout::Mono180, VideoOutputLayout::Mono360] {
        let arguments = encoder_arguments(
            &clip, &settings, &EncoderOptions::default(), PreciseFrameFormat::YuvFullRange,
            &PreciseFrameWindow::WHOLE_CLIP, "out.mp4", EncoderArgumentOptions { layout, ..Default::default() },
        );
        assert_eq!("2048x2048", value_after(&arguments, "-video_size"));
        let graph = value_after(&arguments, "-filter_complex");
        assert!(!graph.contains("crop="), "{graph}");
        assert_eq!(layout == VideoOutputLayout::Mono360, graph.contains("pad=w=iw*2"), "{graph}");
    }
}

#[test]
fn encoder_prepacked420_can_pack_stereo_eyes_without_resampling_chroma() {
    const TAGS: &str = "setparams=range=tv:color_primaries=bt709:color_trc=bt709:colorspace=bt709";
    const PADDED: &str = "vstack,pad=w=iw*2:h=ih:x=iw/2:y=0:color=black";
    for (layout, crop, packing, output_filter, display_assist) in [
        (VideoOutputLayout::Stereo360, TheaterCrop::Wide, PADDED, TAGS, false),
        (VideoOutputLayout::Stereo360, TheaterCrop::Wide, PADDED, TAGS, true),
        (VideoOutputLayout::StereoTheater, TheaterCrop::Wide, ",setsar=1/2", "null", false),
        (VideoOutputLayout::StereoTheater, TheaterCrop::Wide, ",setsar=1/2", "null", true),
        (VideoOutputLayout::StereoTheater, TheaterCrop::Portrait, ",setsar=1/1", "null", true),
    ] {
        let mut clip = MediaInfo {
            color_primaries: Some("bt709".to_string()),
            color_transfer: Some("bt709".to_string()),
            ..clip_of_range(Some("tv"))
        };
        let encoder = EncoderOptions { codec: VideoCodec::H264, bit_depth: 8, audio: AudioMode::None, ..EncoderOptions::default() };
        if display_assist {
            clip.color_primaries = Some("bt2020".to_string());
            clip.color_matrix = Some("bt2020nc".to_string());
            clip.color_transfer = Some("smpte2084".to_string());
        }
        let settings = ConversionSettings {
            color: if display_assist {
                ColorTransform::from_built_in(BuiltInColorTransform::Bt2020PqToRec709)
            } else {
                ColorTransform::none()
            },
            ..settings(&clip)
        };
        let arguments = encoder_arguments(
            &clip,
            &settings,
            &encoder,
            PreciseFrameFormat::YuvLimitedRange,
            &PreciseFrameWindow::WHOLE_CLIP,
            r"C:\out\x.mp4",
            EncoderArgumentOptions {
                layout,
                theater_crop: crop,
                theater_mode: TheaterDisplayMode::Mode2,
                prepacked420: true,
                ..EncoderArgumentOptions::default()
            },
        );

        assert_eq!("yuv420p", value_after(&arguments, "-pixel_format"));
        assert_eq!("left", value_after(&arguments, "-chroma_sample_location"));
        let graph = value_after(&arguments, "-filter_complex");
        assert!(graph.ends_with(&format!("{packing}[vout];[vout]{output_filter}[vfinal]")), "{graph}");
    }
}

#[test]
fn codec_limited_large_padded_360_uses_half_height() {
    for (eye_size, codec, extension, is_r5c_dual_fisheye, expected) in [
        (2880, VideoCodec::H264, ".mp4", true, false),
        (2984, VideoCodec::H264, ".mp4", true, false),
        (2988, VideoCodec::H264, ".mp4", true, true),
        (3072, VideoCodec::H265, ".mp4", true, true),
        (4096, VideoCodec::H265Nvenc, ".MP4", true, true),
        (4096, VideoCodec::H264, ".mov", true, false),
        (4096, VideoCodec::ProRes422HQ, ".mov", true, false),
        (4096, VideoCodec::DpxSequence, "", true, false),
        (4096, VideoCodec::H264, ".mp4", false, false),
    ] {
        assert_eq!(
            expected,
            ExportRequest::uses_half_height_stereo_360_for(
                VideoOutputLayout::Stereo360,
                eye_size,
                codec,
                Some(extension),
                is_r5c_dual_fisheye
            ),
            "{eye_size} {codec:?} {extension}"
        );
        assert!(!ExportRequest::uses_half_height_stereo_360_for(
            VideoOutputLayout::Stereo180,
            eye_size,
            codec,
            Some(extension),
            is_r5c_dual_fisheye
        ));
    }
}

#[test]
fn encoder_large_padded_360_extracts_even_rows_before_chroma_reduction() {
    for (codec, prepacked420, input_size, graph_part) in [
        (VideoCodec::H264, false, "8192x4096", "[packedeyes]field=top,split"),
        (VideoCodec::H264, true, "8192x2048", "[packedeyes]split"),
        (VideoCodec::H265Nvenc, false, "8192x4096", "[packedeyes]field=top,split"),
        (VideoCodec::H265Nvenc, true, "8192x2048", "[packedeyes]split"),
    ] {
        let clip = MediaInfo {
            color_primaries: Some("bt709".to_string()),
            color_transfer: Some("bt709".to_string()),
            ..clip_of_range(Some("tv"))
        };
        let encoder = EncoderOptions { codec, bit_depth: 8, audio: AudioMode::None, ..EncoderOptions::default() };
        let settings = ConversionSettings { output_eye_size_pixels: 4096, ..settings(&clip) };
        let arguments = encoder_arguments(
            &clip,
            &settings,
            &encoder,
            PreciseFrameFormat::YuvLimitedRange,
            &PreciseFrameWindow::WHOLE_CLIP,
            r"C:\out\x.mp4",
            EncoderArgumentOptions {
                layout: VideoOutputLayout::Stereo360,
                prepacked420,
                half_height_stereo360: true,
                ..EncoderArgumentOptions::default()
            },
        );

        assert_eq!(input_size, value_after(&arguments, "-video_size"));
        assert!(value_after(&arguments, "-filter_complex").contains(graph_part));
        if codec == VideoCodec::H265Nvenc {
            assert_eq!("hevc_nvenc", value_after(&arguments, "-c:v"));
        }
        if prepacked420 {
            assert_eq!("yuv420p", value_after(&arguments, "-pixel_format"));
            assert_eq!("left", value_after(&arguments, "-chroma_sample_location"));
        }
    }
}

#[test]
fn encoder_untagged_y_cb_cr_and_rgb_frames_get_no_labels() {
    let untagged = clip_with("yuv422p10le", None, None, true);

    assert_eq!("null", precise_export_command_builder::build_raw_frame_label_filter(&untagged, PreciseFrameFormat::YuvLimitedRange));
    assert_eq!("null", precise_export_command_builder::build_raw_frame_label_filter(&clip(), PreciseFrameFormat::Rgb));
}

#[test]
fn encoder_cinema_raw_with_nvenc444_uses_the_verified_editing_gop_and_tier() {
    let clip = MediaInfo { path: r"C:\clips\raw.CRM".to_string(), frame_rate: Rational::new(60000, 1001), ..clip() };
    let settings = ConversionSettings { output_eye_size_pixels: 4096, ..settings(&clip) };
    let encoder =
        EncoderOptions { codec: VideoCodec::H265Nvenc, hevc444: true, bit_depth: 10, audio: AudioMode::None, ..EncoderOptions::default() };

    let arguments = encoder_arguments(
        &clip,
        &settings,
        &encoder,
        PreciseFrameFormat::Rgb,
        &PreciseFrameWindow::WHOLE_CLIP,
        r"C:\out\raw.mp4",
        EncoderArgumentOptions::default(),
    );

    assert_eq!("rext", value_after(&arguments, "-profile:v"));
    assert_eq!("high", value_after(&arguments, "-tier"));
    assert_eq!("6.2", value_after(&arguments, "-level"));
    assert_eq!("15", value_after(&arguments, "-g"));
    assert_eq!("0", value_after(&arguments, "-bf"));
}

#[test]
fn encoder_after_a_colour_transform_converts_rgb_to_tagged_rec709() {
    let clip = clip();
    let settings = ConversionSettings {
        color: ColorTransform::from_built_in(BuiltInColorTransform::CanonLog3CinemaGamutToRec709),
        ..settings(&clip)
    };
    let encoder = EncoderOptions { codec: VideoCodec::H265, bit_depth: 10, audio: AudioMode::None, ..EncoderOptions::default() };

    let arguments = encoder_arguments(
        &clip,
        &settings,
        &encoder,
        PreciseFrameFormat::Rgb,
        &PreciseFrameWindow::WHOLE_CLIP,
        r"C:\out\x.mp4",
        EncoderArgumentOptions::default(),
    );

    assert_eq!("gbrp16le", value_after(&arguments, "-pixel_format"));
    assert_eq!(
        "[0:v]null[vout];[vout]scale=out_color_matrix=bt709:out_range=tv:out_chroma_loc=left,format=yuv420p10le,setparams=range=tv:color_primaries=bt709:color_trc=bt709:colorspace=bt709[vfinal]",
        value_after(&arguments, "-filter_complex")
    );
}

// ---- PreciseExport.GetMp4Packing ------------------------------------------

/// `Clip(range: range, matrix: matrix)`.
fn clip_of(range: &str, matrix: &str) -> MediaInfo {
    clip_with("yuv422p10le", Some(range), Some(matrix), true)
}

/// `R5CMp4RgbConverter.TryCreate(source, ColorTransform.None, CancellationToken.None, promoteSdrAvc)`.
fn mp4_converter(source: &MediaInfo, promote_sdr_avc: bool) -> Option<crate::color::r5c_mp4_rgb_converter::R5CMp4RgbConverter> {
    crate::color::r5c_mp4_rgb_converter::R5CMp4RgbConverter::try_create(
        source,
        &ColorTransform::none(),
        &crate::CancellationToken::none(),
        promote_sdr_avc,
        false,
        false,
    )
}

/// `PreciseExport.GetMp4Packing(source, request, converter)`.
fn mp4_packing(
    source: &MediaInfo,
    request: &ExportRequest,
    converter: Option<&crate::color::r5c_mp4_rgb_converter::R5CMp4RgbConverter>,
) -> Option<crate::remap::Packing444> {
    crate::ffmpeg::precise_export::get_mp4_packing(source, request, converter).unwrap()
}

#[test]
fn encoder_mp4_fused444_selects_the_measured_source_profiles() {
    use crate::api::{CanonLog3Mp4Gamut, Rotation, StabilizationPath};

    for (avc, range, matrix, primaries, transfer, cinema_log, expected_matrix, width, height) in [
        (false, "tv", "bt709", Some("bt709"), Some("bt709"), false, 1, 3840, 2160),
        (true, "tv", "bt709", Some("bt709"), Some("bt709"), false, 1, 3840, 2160),
        (true, "tv", "bt2020nc", Some("bt2020"), Some("smpte2084"), false, 9, 3840, 2160),
        (true, "tv", "bt2020nc", Some("bt2020"), Some("arib-std-b67"), false, 9, 3840, 2160),
        (false, "tv", "bt2020nc", Some("bt2020"), Some("arib-std-b67"), false, 9, 3840, 2160),
        (false, "tv", "bt2020nc", Some("bt2020"), Some("smpte2084"), false, 9, 3840, 2160),
        (false, "pc", "bt709", None, None, true, 1, 3840, 2160),
        (true, "pc", "bt709", None, None, true, 1, 3840, 2160),
        (false, "pc", "bt709", Some("bt709"), None, false, 1, 3840, 2160),
        (false, "pc", "bt2020nc", Some("bt2020"), None, false, 9, 3840, 2160),
        (false, "pc", "bt709", None, None, true, 1, 4096, 2160),
        (false, "pc", "bt709", None, None, true, 1, 7680, 4320),
    ] {
        let row = format!("{avc} {range} {matrix} {primaries:?} {transfer:?} {cinema_log} {width}x{height}");
        let recorded_log = range == "pc" && transfer.is_none();
        let source = MediaInfo {
            width,
            height,
            video_codec: if avc { "h264" } else { "hevc" }.to_string(),
            bit_depth: if avc { 8 } else { 10 },
            pixel_format: if avc { "yuv420p" } else { "yuv422p10le" }.to_string(),
            color_primaries: primaries.map(str::to_string),
            color_transfer: transfer.map(str::to_string),
            has_recorded_canon_log3: recorded_log,
            has_recorded_canon_log3_cinema_gamut: cinema_log,
            recorded_canon_log3_mp4_gamut: if recorded_log && !cinema_log {
                Some(if matrix == "bt2020nc" { CanonLog3Mp4Gamut::Bt2020 } else { CanonLog3Mp4Gamut::Bt709 })
            } else {
                None
            },
            ..clip_of(range, matrix)
        };
        let model = r5c_lens(&source, true);
        let settings = ConversionSettings {
            output_eye_size_pixels: if height == 2160 { 2048 } else { 4096 },
            ..calibrated_settings::create(&source, &model, ProjectionMode::Precise).unwrap()
        };
        let encoder = EncoderOptions { codec: VideoCodec::H265, hevc444: true, bit_depth: 10, ..EncoderOptions::default() };
        let request = ExportRequest::new(source.path.clone(), r"C:\out\fused.mp4", settings.clone(), encoder.clone());
        let converter = mp4_converter(&source, true);
        assert!(converter.is_some(), "{row}");
        let converter = converter.as_ref();

        let packing = mp4_packing(&source, &request, converter);
        assert_eq!(expected_matrix, packing.map_or(0, |packing| packing.matrix_coefficients()), "{row}");
        if let Some(yuv) = packing {
            assert_eq!(range == "pc", yuv.full_range(), "{row}");
        }

        let arguments = encoder_arguments(
            &source,
            &settings,
            &encoder,
            PreciseFrameFormat::for_export(&source, &settings.color),
            &PreciseFrameWindow::WHOLE_CLIP,
            &request.output_path,
            EncoderArgumentOptions { prepacked444: true, ..EncoderArgumentOptions::default() },
        );
        assert_eq!(recorded_log, arguments.iter().any(|argument| argument.contains("+write_colr")), "{row}");
        assert_eq!(
            None,
            mp4_packing(&source, &ExportRequest { layout: VideoOutputLayout::StereoTheater, ..request.clone() }, converter),
            "{row}"
        );
        assert_eq!(
            None,
            mp4_packing(
                &source,
                &ExportRequest {
                    settings: ConversionSettings { output_eye_size_pixels: 1024, ..settings.clone() },
                    ..request.clone()
                },
                converter
            ),
            "{row}"
        );
        assert_eq!(None, mp4_packing(&source, &request, None), "{row}");
        let motion = StabilizationPath::new(0, &[Rotation::new(0.0, 0.0, 0.0), Rotation::new(1.0, 0.0, 0.0)], None).unwrap();
        assert_eq!(
            packing,
            mp4_packing(
                &source,
                &ExportRequest { settings: ConversionSettings { stabilization: Some(motion), ..settings.clone() }, ..request.clone() },
                converter
            ),
            "{row}"
        );
    }
}

#[test]
fn encoder_mp4_nvenc_fused444_selects_the_measured_stereo180_rasters() {
    use crate::api::{LensMaskMode, Rotation, StabilizationPath};

    for (width, height, full_range, eye_size) in
        [(3840, 2160, false, 2048), (4096, 2160, true, 2048), (7680, 4320, true, 4096), (8192, 4320, true, 4096)]
    {
        let row = format!("{width}x{height}");
        let source = MediaInfo {
            width,
            height,
            video_codec: "hevc".to_string(),
            bit_depth: 10,
            pixel_format: "yuv422p10le".to_string(),
            color_primaries: if full_range { None } else { Some("bt2020".to_string()) },
            color_transfer: if full_range { None } else { Some("smpte2084".to_string()) },
            has_recorded_canon_log3: full_range,
            has_recorded_canon_log3_cinema_gamut: full_range,
            ..clip_of(if full_range { "pc" } else { "tv" }, if full_range { "bt709" } else { "bt2020nc" })
        };
        let model = r5c_lens(&source, true);
        let settings = ConversionSettings {
            output_eye_size_pixels: eye_size,
            lens_mask: LensMaskMode::Feathered,
            ..calibrated_settings::create(&source, &model, ProjectionMode::Precise).unwrap()
        };
        let encoder = EncoderOptions { codec: VideoCodec::H265Nvenc, hevc444: true, bit_depth: 10, ..EncoderOptions::default() };
        let request = ExportRequest::new(source.path.clone(), r"C:\out\fused.mp4", settings.clone(), encoder.clone());
        let converter = mp4_converter(&source, false);
        assert!(converter.is_some(), "{row}");
        let converter = converter.as_ref();
        let with_settings = |settings: ConversionSettings| ExportRequest { settings, ..request.clone() };

        let packing = mp4_packing(&source, &request, converter);
        assert_eq!(Some(if full_range { 1 } else { 9 }), packing.map(|packing| packing.matrix_coefficients()), "{row}");
        assert_eq!(Some(full_range), packing.map(|packing| packing.full_range()), "{row}");
        let software_request =
            ExportRequest { encoder: EncoderOptions { codec: VideoCodec::H265, ..encoder.clone() }, ..request.clone() };
        assert_eq!(packing, mp4_packing(&source, &software_request, converter), "{row}");
        let arguments = encoder_arguments(
            &source,
            &settings,
            &encoder,
            PreciseFrameFormat::Rgb,
            &PreciseFrameWindow::WHOLE_CLIP,
            &request.output_path,
            EncoderArgumentOptions { prepacked444: true, ..EncoderArgumentOptions::default() },
        );
        assert_eq!("hevc_nvenc", value_after(&arguments, "-c:v"), "{row}");
        assert_eq!("yuv444p10le", value_after(&arguments, "-pixel_format"), "{row}");
        assert_eq!("yuv444p16le", value_after(&arguments, "-pix_fmt"), "{row}");
        let graph = value_after(&arguments, "-filter_complex");
        assert!(graph.contains("format=yuv444p16le"), "{graph}");
        assert!(!graph.contains("lutyuv"), "{graph}");
        assert!(!graph.contains("scale="), "{graph}");
        assert_eq!(full_range, arguments.iter().any(|argument| argument.contains("+write_colr")), "{row}");

        assert_eq!(None, mp4_packing(&source, &ExportRequest { layout: VideoOutputLayout::Stereo360, ..request.clone() }, converter));
        assert_eq!(None, mp4_packing(&source, &ExportRequest { layout: VideoOutputLayout::StereoTheater, ..request.clone() }, converter));
        assert_eq!(
            None,
            mp4_packing(&source, &ExportRequest { output_path: r"C:\out\fused.mov".to_string(), ..request.clone() }, converter)
        );
        assert_eq!(
            None,
            mp4_packing(&source, &with_settings(ConversionSettings { output_eye_size_pixels: 1024, ..settings.clone() }), converter)
        );
        assert_eq!(
            None,
            mp4_packing(
                &source,
                &with_settings(ConversionSettings { horizon: Rotation::new(1.0, 0.0, 0.0), ..settings.clone() }),
                converter
            )
        );
        let motion = StabilizationPath::new(0, &[Rotation::NONE], None).unwrap();
        assert_eq!(
            None,
            mp4_packing(&source, &with_settings(ConversionSettings { stabilization: Some(motion), ..settings.clone() }), converter)
        );
        let different_range = MediaInfo { color_range: Some(if full_range { "tv" } else { "pc" }.to_string()), ..source.clone() };
        assert_eq!(None, mp4_packing(&different_range, &request, converter), "{row}");
        let different_profile =
            MediaInfo { color_transfer: Some(if full_range { "bt709" } else { "arib-std-b67" }.to_string()), ..source.clone() };
        assert_eq!(None, mp4_packing(&different_profile, &request, converter), "{row}");
        if !full_range {
            assert_eq!(packing, mp4_packing(&different_profile, &software_request, converter), "{row}");
        }

        let different_sampling = MediaInfo { pixel_format: "yuv420p10le".to_string(), ..source.clone() };
        assert_eq!(None, mp4_packing(&different_sampling, &request, converter), "{row}");
    }
}

#[test]
fn encoder_mp4_nvenc_fused444_with_stabilization_requires_verified_raster_and_independent_feather_mask() {
    use crate::api::{LensMaskMode, Rotation, StabilizationPath};

    for (width, height, transfer, cinema_log3, expected) in [
        (3840, 2160, Some("smpte2084"), false, true),
        (3840, 2160, Some("arib-std-b67"), false, true),
        (8192, 4320, None, true, true),
        (7680, 4320, None, true, false),
        (3840, 2160, None, true, false),
    ] {
        let row = format!("{width}x{height} {transfer:?} {cinema_log3}");
        let source = MediaInfo {
            width,
            height,
            video_codec: "hevc".to_string(),
            bit_depth: 10,
            pixel_format: "yuv422p10le".to_string(),
            color_primaries: if cinema_log3 { None } else { Some("bt2020".to_string()) },
            color_transfer: transfer.map(str::to_string),
            has_recorded_canon_log3: cinema_log3,
            has_recorded_canon_log3_cinema_gamut: cinema_log3,
            ..clip_of(if cinema_log3 { "pc" } else { "tv" }, if cinema_log3 { "bt709" } else { "bt2020nc" })
        };
        let model = r5c_lens(&source, true);
        let motion = StabilizationPath::new(0, &[Rotation::new(1.0, 2.0, 3.0)], Some(&[Rotation::new(2.0, 3.0, 4.0)])).unwrap();
        let settings = ConversionSettings {
            output_eye_size_pixels: if height == 2160 { 2048 } else { 4096 },
            lens_mask: LensMaskMode::Feathered,
            stabilization: Some(motion),
            ..calibrated_settings::create(&source, &model, ProjectionMode::Precise).unwrap()
        };
        let encoder = EncoderOptions { codec: VideoCodec::H265Nvenc, hevc444: true, bit_depth: 10, ..EncoderOptions::default() };
        let request = ExportRequest::new(source.path.clone(), r"C:\out\fused.mp4", settings.clone(), encoder.clone());
        let converter = mp4_converter(&source, false);
        assert!(converter.is_some(), "{row}");
        let converter = converter.as_ref();
        let packing = mp4_packing(&source, &request, converter);
        assert_eq!(expected, packing.is_some(), "{row}");
        assert_eq!(
            None,
            mp4_packing(
                &source,
                &ExportRequest {
                    settings: ConversionSettings { lens_mask: LensMaskMode::HardEdge, ..settings.clone() },
                    ..request.clone()
                },
                converter
            ),
            "{row}"
        );
        if expected {
            assert_eq!(
                mp4_packing(
                    &source,
                    &ExportRequest { encoder: EncoderOptions { codec: VideoCodec::H265, ..encoder.clone() }, ..request.clone() },
                    converter
                ),
                packing,
                "{row}"
            );
        }
    }
}

#[test]
fn encoder_mp4_fused444_keeps_padded360_range_and_mask_corrections() {
    use crate::api::{LensMaskMode, Rotation, StabilizationPath};

    for (full_range, width, height, eye_size, expected_matrix, transfer) in [
        (false, 3840, 2160, 2048, 9, Some("arib-std-b67")),
        (false, 3840, 2160, 2048, 9, Some("smpte2084")),
        (true, 8192, 4320, 4096, 1, None),
    ] {
        let row = format!("{full_range} {width}x{height} {transfer:?}");
        let range = if full_range { "pc" } else { "tv" };
        let source = MediaInfo {
            width,
            height,
            color_primaries: if full_range { None } else { Some("bt2020".to_string()) },
            color_transfer: transfer.map(str::to_string),
            has_recorded_canon_log3: full_range,
            has_recorded_canon_log3_cinema_gamut: full_range,
            ..clip_of(range, if full_range { "bt709" } else { "bt2020nc" })
        };
        let model = r5c_lens(&source, true);
        let motion = StabilizationPath::new(12, &[Rotation::new(1.0, 0.0, 0.0)], Some(&[Rotation::new(0.0, 1.0, 0.0)])).unwrap();
        let settings = ConversionSettings {
            output_eye_size_pixels: eye_size,
            stabilization: Some(motion),
            ..calibrated_settings::create(&source, &model, ProjectionMode::Precise).unwrap()
        };
        let encoder = EncoderOptions { codec: VideoCodec::H265, hevc444: true, bit_depth: 10, ..EncoderOptions::default() };
        let request = ExportRequest {
            layout: VideoOutputLayout::Stereo360,
            ..ExportRequest::new(source.path.clone(), r"C:\out\fused.mp4", settings.clone(), encoder.clone())
        };
        let converter = mp4_converter(&source, false);
        let converter = converter.as_ref();

        let packing = mp4_packing(&source, &request, converter);
        assert_eq!(Some(expected_matrix), packing.map(|packing| packing.matrix_coefficients()), "{row}");
        assert_eq!(Some(full_range), packing.map(|packing| packing.full_range()), "{row}");
        let nvenc = ExportRequest {
            encoder: EncoderOptions { codec: VideoCodec::H265Nvenc, ..encoder.clone() },
            settings: ConversionSettings { lens_mask: LensMaskMode::Feathered, ..settings.clone() },
            ..request.clone()
        };
        assert_eq!(packing, mp4_packing(&source, &nvenc, converter), "{row}");
        assert_eq!(
            None,
            mp4_packing(
                &source,
                &ExportRequest {
                    settings: ConversionSettings { horizon: Rotation::new(1.0, 0.0, 0.0), ..nvenc.settings.clone() },
                    ..nvenc.clone()
                },
                converter
            ),
            "{row}"
        );
        assert_eq!(
            None,
            mp4_packing(
                &source,
                &ExportRequest {
                    settings: ConversionSettings {
                        stabilization: Some(StabilizationPath::new(12, &[Rotation::NONE], None).unwrap()),
                        ..settings.clone()
                    },
                    ..request.clone()
                },
                converter
            ),
            "{row}"
        );
        assert_eq!(
            None,
            mp4_packing(&source, &ExportRequest { output_path: r"C:\out\fused.mov".to_string(), ..request.clone() }, converter),
            "{row}"
        );
        let other_profile = MediaInfo { color_transfer: Some("bt709".to_string()), ..source.clone() };
        assert_eq!(None, mp4_packing(&other_profile, &request, converter), "{row}");

        let arguments = encoder_arguments(
            &source,
            &settings,
            &encoder,
            PreciseFrameFormat::Rgb,
            &PreciseFrameWindow::WHOLE_CLIP,
            &request.output_path,
            EncoderArgumentOptions {
                layout: request.layout,
                half_height_stereo360: request.uses_half_height_stereo_360(Some(&source)),
                prepacked444: true,
                ..EncoderArgumentOptions::default()
            },
        );
        let graph = value_after(&arguments, "-filter_complex");
        assert_eq!("yuv444p10le", value_after(&arguments, "-pixel_format"), "{row}");
        assert!(graph.contains(&format!("[vout];[vout]setparams=range={range}")), "{graph}");
        if full_range {
            assert!(graph.contains("[packedeyes]field=top,split"), "{graph}");
            assert!(graph.contains("vstack,pad=w=iw*2:h=ih:x=iw/2:y=0:color=black"), "{graph}");
        } else {
            assert!(!graph.contains("field=top"), "{graph}");
            assert!(graph.contains("lutyuv=y=64:u=512:v=512"), "{graph}");
        }
    }
}

#[test]
fn encoder_mp4_fused444_uses_theater_editing_mode_with_mask_corrections() {
    use crate::api::{LensMaskMode, Rotation, StabilizationPath};

    for transfer in ["smpte2084", "arib-std-b67"] {
        let source = MediaInfo {
            color_primaries: Some("bt2020".to_string()),
            color_transfer: Some(transfer.to_string()),
            ..clip_of("tv", "bt2020nc")
        };
        let model = r5c_lens(&source, true);
        let motion = StabilizationPath::new(12, &[Rotation::new(1.0, 0.0, 0.0)], Some(&[Rotation::new(0.0, 1.0, 0.0)])).unwrap();
        let settings = ConversionSettings {
            output_eye_size_pixels: 1920,
            stabilization: Some(motion),
            ..calibrated_settings::create(&source, &model, ProjectionMode::Precise).unwrap()
        };
        let encoder = EncoderOptions { codec: VideoCodec::H265, hevc444: true, bit_depth: 10, ..EncoderOptions::default() };
        let request = ExportRequest {
            layout: VideoOutputLayout::StereoTheater,
            theater_crop: TheaterCrop::Wide,
            theater_mode: TheaterDisplayMode::Mode1,
            ..ExportRequest::new(source.path.clone(), r"C:\out\theater.mp4", settings.clone(), encoder.clone())
        };
        let converter = mp4_converter(&source, false);
        let converter = converter.as_ref();

        let packing = mp4_packing(&source, &request, converter);
        assert_eq!(Some(9), packing.map(|packing| packing.matrix_coefficients()), "{transfer}");
        assert_eq!(Some(false), packing.map(|packing| packing.full_range()), "{transfer}");
        let nvenc = ExportRequest {
            encoder: EncoderOptions { codec: VideoCodec::H265Nvenc, ..encoder.clone() },
            settings: ConversionSettings { lens_mask: LensMaskMode::Feathered, ..settings.clone() },
            ..request.clone()
        };
        assert_eq!(packing, mp4_packing(&source, &nvenc, converter), "{transfer}");
        assert_eq!(
            None,
            mp4_packing(
                &source,
                &ExportRequest {
                    settings: ConversionSettings { lens_mask: LensMaskMode::HardEdge, ..nvenc.settings.clone() },
                    ..nvenc.clone()
                },
                converter
            ),
            "{transfer}"
        );
        assert_eq!(None, mp4_packing(&source, &ExportRequest { theater_mode: TheaterDisplayMode::Mode2, ..nvenc.clone() }, converter));
        assert_eq!(None, mp4_packing(&source, &ExportRequest { theater_mode: TheaterDisplayMode::Mode2, ..request.clone() }, converter));
        assert_eq!(None, mp4_packing(&source, &ExportRequest { theater_crop: TheaterCrop::Tall, ..request.clone() }, converter));
        assert_eq!(
            None,
            mp4_packing(
                &source,
                &ExportRequest { settings: ConversionSettings { stabilization: None, ..settings.clone() }, ..request.clone() },
                converter
            ),
            "{transfer}"
        );

        let arguments = encoder_arguments(
            &source,
            &settings,
            &encoder,
            PreciseFrameFormat::Rgb,
            &PreciseFrameWindow::WHOLE_CLIP,
            &request.output_path,
            EncoderArgumentOptions {
                layout: request.layout,
                theater_crop: request.theater_crop,
                theater_mode: request.theater_mode,
                prepacked444: true,
                ..EncoderArgumentOptions::default()
            },
        );
        assert_eq!("3840x1080", value_after(&arguments, "-video_size"), "{transfer}");
        assert_eq!("yuv444p10le", value_after(&arguments, "-pixel_format"), "{transfer}");
        let graph = value_after(&arguments, "-filter_complex");
        assert!(graph.contains(&format!("color_trc={transfer}:colorspace=bt2020nc,setsar=1/1[vout];[vout]null[vfinal]")), "{graph}");
    }
}
