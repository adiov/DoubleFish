//! Port of tests/DoubleFish.Core.Tests/FFmpeg/EncodeRoundingBitrateTests.cs.
//!
//! The hevc_nvenc 4:4:4 hand-over: 16-bit samples are made into 10-bit values before the encoder
//! drops the low bits, an average bitrate comes with a buffer size the HEVC levels allow, and a
//! Cinema RAW Light clip is encoded with the rate control and RAW export settings measured
//! against Canon.

use crate::api::{
    AudioMode, CalibrationSource, ConversionSettings, EncoderOptions, EncoderSpeed, ExportRequest, FactoryLensModel, LensMaskMode,
    MediaInfo, ProjectionMode, RateControlMode, Rational, RawColorSpace, RawDevelopmentSettings, RawGamma, Rotation, Timecode,
    TheaterCrop, TrimRange, VideoCodec, VideoOutputLayout,
};
use crate::calibration::raw_camera_profile::RawCameraProfile;
use crate::calibration::{calibrated_settings, factory_lens_defaults};
use crate::ffmpeg::output_color_tags::OutputColorTags;
use crate::ffmpeg::export_command_builder::EncoderPlatform;
use crate::ffmpeg::precise_export_command_builder::{self, EncoderArgumentOptions};
use crate::ffmpeg::precise_frame_format::PreciseFrameFormat;
use crate::ffmpeg::precise_frame_window::PreciseFrameWindow;
use crate::ffmpeg::tests::ffmpeg_test_support;
use crate::ffmpeg::{
    dpx_export_command, export_command_builder, ffmpeg_process, ffprobe_json_parser, precise_nvenc_export,
};
use crate::lenses::lens_presets;
use crate::metadata::movie_file_layout::MovieFileLayout;
use crate::metadata::{box_parser, movie_box_navigator, visual_sample_entry};
use crate::support::test_support::ScratchFolder;
use crate::{CancellationToken, TimeSpan};

const FPS_5994: Rational = Rational::new(60000, 1001);

fn clip_at(path: &str) -> MediaInfo {
    MediaInfo {
        path: path.to_string(),
        width: 8192,
        height: 4320,
        frame_rate: FPS_5994,
        duration: TimeSpan::from_seconds(10.0),
        video_codec: "hevc".to_string(),
        pixel_format: "yuv422p10le".to_string(),
        bit_depth: 10,
        color_matrix: Some("bt709".to_string()),
        color_range: Some("pc".to_string()),
        has_audio: true,
        audio_codec: Some("pcm_s24be".to_string()),
        ..MediaInfo::default()
    }
}

fn clip() -> MediaInfo {
    clip_at(r"C:\clips\raw.CRM")
}

fn settings(clip: &MediaInfo) -> ConversionSettings {
    ConversionSettings { output_eye_size_pixels: 4096, ..ConversionSettings::create_default(clip, &lens_presets::all()[0]) }
}

const DEFAULT_OUTPUT: &str = r"C:\out\raw.partial-1.mp4";

fn encoder_arguments(clip: &MediaInfo, encoder: &EncoderOptions, output: &str) -> Vec<String> {
    precise_export_command_builder::build_encoder_arguments_for(EncoderPlatform::Nvidia, clip,
        &settings(clip),
        encoder,
        PreciseFrameFormat::Rgb,
        &PreciseFrameWindow::WHOLE_CLIP,
        output,
        &EncoderArgumentOptions::default(),
    )
    .unwrap()
}

#[track_caller]
fn value_after<'a>(arguments: &'a [String], option: &str) -> &'a str {
    match arguments.iter().position(|argument| argument == option) {
        Some(index) if index + 1 < arguments.len() => &arguments[index + 1],
        _ => panic!("Option {option} is missing from: {}", arguments.join(" ")),
    }
}

fn contains(arguments: &[String], argument: &str) -> bool {
    arguments.iter().any(|candidate| candidate == argument)
}

fn rf_52mm_lens(clip: &MediaInfo) -> FactoryLensModel {
    factory_lens_defaults::create_model(factory_lens_defaults::rf_52mm_dual_fisheye(), clip.width, clip.height, None, None).unwrap()
}

fn r5c_profile() -> RawCameraProfile {
    let mut maker_note = [0_u8; 66];
    let directory: [u8; 34] = [
        73, 73, 42, 0, 8, 0, 0, 0, 2, 0, 16, 0, 4, 0, 1, 0, 0, 0, 0x18, 0x02, 0, 0x40, 0x34, 0x40, 3, 0, 14, 0, 0, 0, 38, 0, 0, 0,
    ];
    maker_note[..directory.len()].copy_from_slice(&directory);
    RawCameraProfile::from_maker_note(&maker_note).expect("the maker note names an EOS R5 C")
}

/// The located ffmpeg, or `None` after printing the note of the C# `[FFmpegFact]` skip.
fn ffmpeg_path_or_skip(test_name: &str) -> Option<String> {
    if ffmpeg_test_support::skip_because_ffmpeg_is_missing(test_name) {
        return None;
    }

    ffmpeg_test_support::tools().map(|tools| tools.ffmpeg_path.clone())
}

// ---- 16 bit to 10 bit ------------------------------------------------------

#[test]
fn full_range_is_scaled_to_white_1023_colour_differences_around_their_middle() {
    assert_eq!(
        "lutyuv=y=round(val*1023/65535)*64:u=(round((val-32768)*1023/65535)+512)*64:v=(round((val-32768)*1023/65535)+512)*64",
        export_command_builder::build_ten_bit_reduction_filter(Some("pc"))
    );
}

#[test]
fn limited_or_unknown_range_adds_half_a_step_and_cannot_wrap_round() {
    for range in [Some("tv"), None] {
        assert_eq!(
            r"lutyuv=y=min(val+32\,65535):u=min(val+32\,65535):v=min(val+32\,65535)",
            export_command_builder::build_ten_bit_reduction_filter(range)
        );
    }
}

/// The arithmetic of both filters, worked here the way FFmpeg works it, followed by the encoder's
/// "keep the top ten bits". FFmpeg's round() rounds halves away from zero; neither expression can
/// land on a half.
#[test]
fn both_filters_give_the_nearest_ten_bit_value() {
    fn top_ten_bits(sixteen_bit: f64) -> i32 {
        (sixteen_bit as i32) >> 6
    }

    for (sample, full_range_luma, full_range_colour_difference, limited_range) in [
        (0, 0, 0, 0),
        (31, 0, 1, 0),
        (32, 0, 1, 1), // 0.4995 of a full-range step, half a limited-range step
        (33, 1, 1, 1),
        (32768, 512, 512, 512), // the middle stays the middle
        (65439, 1022, 1022, 1022),
        (65440, 1022, 1022, 1023),
        (65503, 1023, 1023, 1023),
        (65535, 1023, 1023, 1023), // the top value stays the top value
    ] {
        assert_eq!(full_range_luma, top_ten_bits((f64::from(sample) * 1023.0 / 65535.0).round() * 64.0), "{sample}");
        assert_eq!(
            full_range_colour_difference,
            top_ten_bits(((f64::from(sample - 32768) * 1023.0 / 65535.0).round() + 512.0) * 64.0),
            "{sample}"
        );
        assert_eq!(limited_range, top_ten_bits(f64::from((sample + 32).min(65535))), "{sample}");
    }
}

#[test]
fn output_chain_reduces_after_the_conversion_and_before_the_tags() {
    for range in ["pc", "tv"] {
        let tags = OutputColorTags::new(None, None, Some("bt709"), Some(range));

        let chain = export_command_builder::build_output_format_chain("yuv444p16le", &tags, Some("left"), true);

        let reduction = export_command_builder::build_ten_bit_reduction_filter(Some(range));
        assert_eq!(
            format!(
                "[vout]scale=out_color_matrix=bt709:out_range={range},format=yuv444p16le,{reduction},setparams=range={range}:colorspace=bt709[vfinal]"
            ),
            chain
        );
    }
}

#[test]
fn output_chain_of_every_other_format_is_unchanged() {
    for pixel_format in ["yuv444p10le", "p010le", "yuv420p10le", "yuv420p", "yuv422p10le"] {
        let chain = export_command_builder::build_output_format_chain(
            pixel_format,
            &OutputColorTags::new(None, None, Some("bt709"), Some("pc")),
            None,
            false,
        );

        assert!(!chain.contains("lutyuv"));
        assert_eq!(
            format!("[vout]scale=out_color_matrix=bt709:out_range=pc,format={pixel_format},setparams=range=pc:colorspace=bt709[vfinal]"),
            chain
        );
    }
}

/// A clip's own samples reach 16 bits by a shift (FFmpeg: 10-bit 1023 is 65472), so they go back
/// by the shift whatever their range. Scaling them by 1023/65535 would lower every full-range
/// luma code above 520 by one (measured: a flat 800 came out as 799).
#[test]
fn output_chain_of_a_clips_own_samples_only_rounds() {
    for range in [Some("pc"), Some("tv"), None] {
        let chain =
            export_command_builder::build_output_format_chain("yuv444p16le", &OutputColorTags::new(None, None, Some("bt709"), range), None, false);

        assert!(chain.contains(r",format=yuv444p16le,lutyuv=y=min(val+32\,65535):u=min(val+32\,65535):v=min(val+32\,65535)"), "{chain}");
        assert!(!chain.contains("1023/65535"));
    }
}

/// The C# test writes its two files with `Path.GetTempFileName` and gives FFmpeg 20 seconds; here
/// the files are in a scratch folder and there is no time limit.
#[test]
fn r5c_dual_fisheye_viewing_and_editing_exports_use_nominal_limited_range() {
    let Some(ffmpeg_path) = ffmpeg_path_or_skip("r5c_dual_fisheye_viewing_and_editing_exports_use_nominal_limited_range") else {
        return;
    };
    let clip = MediaInfo {
        has_audio: false,
        raw_camera_profile: Some(r5c_profile()),
        color_range: Some("tv".to_string()),
        color_primaries: Some("bt709".to_string()),
        color_transfer: Some("bt709".to_string()),
        ..clip()
    };
    let lens = rf_52mm_lens(&clip);
    let settings =
        ConversionSettings { output_eye_size_pixels: 64, ..calibrated_settings::create(&clip, &lens, ProjectionMode::Precise).unwrap() };
    let viewing = EncoderOptions { codec: VideoCodec::H264, bit_depth: 8, quality: 0, audio: AudioMode::None, ..EncoderOptions::default() };
    let editing = EncoderOptions { codec: VideoCodec::H265, hevc444: true, bit_depth: 10, ..viewing.clone() };
    let scratch = ScratchFolder::new("r5c_dual_fisheye_viewing_and_editing_exports_use_nominal_limited_range");
    let rgb_path = scratch.path_text_of("frame.rgb");
    let video_path = scratch.path_text_of("frame.mp4");

    const WIDTH: usize = 128;
    const HEIGHT: usize = 64;
    let mut rgb = vec![0_u8; WIDTH * HEIGHT * 3 * 2];
    for row in 0..HEIGHT * 3 {
        let start = (row * WIDTH + WIDTH / 2) * 2;
        rgb[start..start + WIDTH].fill(u8::MAX);
    }
    std::fs::write(&rgb_path, &rgb).unwrap();
    for encoder in [viewing, editing] {
        let ten_bit = encoder.bit_depth == 10;
        let mut args = precise_export_command_builder::build_encoder_arguments_for(EncoderPlatform::Nvidia, &clip,
            &settings,
            &encoder,
            PreciseFrameFormat::Rgb,
            &PreciseFrameWindow::WHOLE_CLIP,
            &video_path,
            &EncoderArgumentOptions::default(),
        )
        .unwrap();
        let pipe = args.iter().position(|argument| argument == "pipe:0").unwrap();
        args[pipe] = rgb_path.clone();
        let encode = ffmpeg_process::run_and_capture_output(&ffmpeg_path, &args, &CancellationToken::none()).unwrap();
        assert!(encode.exit_code == 0, "{}", encode.standard_error);
        let decode_arguments: Vec<String> = [
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            &video_path,
            "-frames:v",
            "1",
            "-pix_fmt",
            if ten_bit { "yuv444p10le" } else { "yuv420p" },
            "-threads:v",
            "1",
            "-f",
            "rawvideo",
            "pipe:1",
        ]
        .map(str::to_string)
        .to_vec();
        let decode = ffmpeg_process::run_and_capture_output(&ffmpeg_path, &decode_arguments, &CancellationToken::none()).unwrap();
        assert!(decode.exit_code == 0, "{}", decode.standard_error);
        assert_eq!(if ten_bit { rgb.len() } else { WIDTH * HEIGHT * 3 / 2 }, decode.standard_output.len());
        let code = |column: usize| -> i32 {
            let index = HEIGHT / 2 * WIDTH + column;
            if ten_bit {
                i32::from(u16::from_le_bytes([decode.standard_output[index * 2], decode.standard_output[index * 2 + 1]]))
            } else {
                i32::from(decode.standard_output[index])
            }
        };
        assert_eq!(if ten_bit { 64 } else { 16 }, code(WIDTH / 4));
        assert_eq!(if ten_bit { 940 } else { 235 }, code(WIDTH * 3 / 4));
    }
}

#[test]
fn r5c_raw_nvenc_viewing_writes_calibrated_mp4_metadata_only_when_prepacked() {
    for (prepacked420, output, writes_metadata) in [(true, "output.mp4", true), (false, "output.mp4", false), (true, "output.mov", false)] {
        let clip = MediaInfo { raw_camera_profile: Some(r5c_profile()), ..clip() };
        let lens = rf_52mm_lens(&clip);
        let settings = calibrated_settings::create(&clip, &lens, ProjectionMode::Precise).unwrap();
        let encoder = EncoderOptions { codec: VideoCodec::H265Nvenc, bit_depth: 8, audio: AudioMode::None, ..EncoderOptions::default() };
        let args = precise_export_command_builder::build_encoder_arguments_for(EncoderPlatform::Nvidia, &clip,
            &settings,
            &encoder,
            PreciseFrameFormat::Rgb,
            &PreciseFrameWindow::WHOLE_CLIP,
            output,
            &EncoderArgumentOptions { prepacked420, ..EncoderArgumentOptions::default() },
        )
        .unwrap();

        assert_eq!(if prepacked420 { "yuv420p" } else { "gbrp16le" }, value_after(&args, "-pixel_format"));
        assert_eq!(writes_metadata, contains(&args, "mp42"));
        assert_eq!(writes_metadata, args.iter().any(|argument| argument.contains("+write_colr")));
    }
}

#[test]
fn r5c_raw_viewing_writes_known_color_fields_when_the_description_is_partial() {
    for (primaries, transfer, matrix, prepacked420, writes_metadata) in [
        (Some("bt709"), None, "bt709", true, true),
        (Some("bt2020"), None, "bt2020nc", true, true),
        (Some("smpte431"), None, "bt709", true, true),
        (None, Some("smpte428"), "bt709", true, true),
        (Some("bt2020"), None, "bt2020nc", false, false),
    ] {
        let clip = MediaInfo { raw_camera_profile: Some(r5c_profile()), ..clip() };
        let lens = rf_52mm_lens(&clip);
        let settings = calibrated_settings::create(&clip, &lens, ProjectionMode::Precise).unwrap();
        let encoder = EncoderOptions { codec: VideoCodec::H264, bit_depth: 8, audio: AudioMode::None, ..EncoderOptions::default() };
        let tags = OutputColorTags::new(primaries, transfer, Some(matrix), Some("pc"));
        let mut args: Vec<String> = vec!["-movflags".to_string(), "+faststart".to_string()];

        precise_export_command_builder::add_r5c_log_mp4_metadata(&mut args, &clip, &settings, &encoder, &tags, "output.mp4", false, prepacked420);

        let expected: &[&str] =
            if writes_metadata { &["-movflags", "+faststart+write_colr", "-brand", "mp42"] } else { &["-movflags", "+faststart"] };
        assert_eq!(expected, args);
    }
}

/// As above: scratch files instead of `Path.GetTempFileName`, and no time limit.
#[test]
fn r5c_dual_fisheye_log_mp4_writes_full_range_matrix_with_unspecified_primaries_and_transfer() {
    let Some(ffmpeg_path) =
        ffmpeg_path_or_skip("r5c_dual_fisheye_log_mp4_writes_full_range_matrix_with_unspecified_primaries_and_transfer")
    else {
        return;
    };
    for (recorded_mp4, codec, bit_depth) in
        [(false, VideoCodec::H265, 10), (true, VideoCodec::H265, 10), (false, VideoCodec::H264, 8), (false, VideoCodec::H265, 8)]
    {
        let clip = MediaInfo {
            has_audio: false,
            has_recorded_canon_log3: recorded_mp4,
            raw_camera_profile: if recorded_mp4 { None } else { Some(r5c_profile()) },
            ..(if recorded_mp4 { clip_at("recording.MP4") } else { clip() })
        };
        let mut lens = rf_52mm_lens(&clip);
        if recorded_mp4 {
            lens.is_eos_r5c = true;
            lens.source = CalibrationSource::ClipMetadata;
        }
        let settings = ConversionSettings {
            output_eye_size_pixels: 64,
            ..calibrated_settings::create(&clip, &lens, ProjectionMode::Precise).unwrap()
        };
        let encoder = EncoderOptions {
            codec,
            hevc444: bit_depth == 10,
            bit_depth,
            audio: AudioMode::None,
            inject_vr180_metadata: false,
            ..EncoderOptions::default()
        };

        let mut mux_arguments: Vec<String> = vec!["-movflags".to_string(), "+faststart".to_string()];
        precise_export_command_builder::add_r5c_log_mp4_metadata(
            &mut mux_arguments,
            &clip,
            &settings,
            &encoder,
            &OutputColorTags::for_export(&clip, &settings.color),
            "output.mp4",
            false,
            false,
        );
        let expected: &[&str] =
            if bit_depth == 8 { &["-movflags", "+faststart+write_colr", "-brand", "mp42"] } else { &["-movflags", "+faststart+write_colr"] };
        assert_eq!(expected, mux_arguments);

        let scratch = ScratchFolder::new("r5c_dual_fisheye_log_mp4_writes_full_range_matrix");
        let rgb_path = scratch.path_text_of("frame.rgb");
        let video_path = scratch.path_text_of("frame.mp4");
        std::fs::write(&rgb_path, vec![0_u8; (settings.output_width_pixels() * settings.output_height_pixels() * 6) as usize]).unwrap();
        let mut arguments = precise_export_command_builder::build_encoder_arguments_for(EncoderPlatform::Nvidia, &clip,
            &settings,
            &encoder,
            PreciseFrameFormat::Rgb,
            &PreciseFrameWindow::WHOLE_CLIP,
            &video_path,
            &EncoderArgumentOptions::default(),
        )
        .unwrap();
        let pipe = arguments.iter().position(|argument| argument == "pipe:0").unwrap();
        arguments[pipe] = rgb_path.clone();
        let encoded = ffmpeg_process::run_and_capture_output(&ffmpeg_path, &arguments, &CancellationToken::none()).unwrap();
        assert!(encoded.exit_code == 0, "{}", encoded.standard_error);
        let mut file = std::fs::File::open(&video_path).unwrap();
        let movie = MovieFileLayout::read(&mut file).unwrap().read_movie_box(&mut file).unwrap();
        let description = movie_box_navigator::find_first_video_sample_description(&movie).unwrap().sample_description_box;
        let samples = box_parser::read_boxes(&movie, description.payload_offset() + 8, description.end_offset()).unwrap();
        assert_eq!(1, samples.len());
        let sample_box = box_parser::slice_box(&movie, samples[0]).to_vec();
        let (children, _) = visual_sample_entry::read_child_boxes(&sample_box).unwrap();
        let colors: Vec<_> = children.iter().filter(|child| child.box_type == "colr").collect();
        assert_eq!(1, colors.len());
        assert_eq!(
            [0x6E, 0x63, 0x6C, 0x78, 0x00, 0x02, 0x00, 0x02, 0x00, 0x01, 0x80].as_slice(),
            box_parser::slice_payload(&sample_box, *colors[0])
        );
        assert!(!children.iter().any(|child| child.box_type == "st3d" || child.box_type == "sv3d"));
    }
}

fn frame_time(frame: i32) -> TimeSpan {
    TimeSpan::from_seconds(f64::from(frame) * 1001.0 / 60000.0)
}

#[test]
fn r5c_raw_dpx_audio_uses_absolute_boundaries_for_aligned_mono_pcm24() {
    for (first_frame, last_audio_start_pts, seek, duration) in [
        (0, 0, None, "0.033354"),
        (687, 0, Some("11.461438"), "0.033375"),
        (1048, 0, Some("17.484125"), "0.033375"),
        (687, 1, Some("11.46145"), "0.033367"),
    ] {
        let clip = r5c_raw_pcm24_clip(last_audio_start_pts);
        assert_eq!(last_audio_start_pts == 0, clip.has_four_zero_start_mono_pcm24_tracks_at_48khz);
        let lens = rf_52mm_lens(&clip);
        let trim = TrimRange::new(Some(frame_time(first_frame)), Some(frame_time(first_frame + 2)));
        let window = PreciseFrameWindow::create(clip.frame_rate, &trim, clip.video_time_base, TimeSpan::ZERO).unwrap();
        let encoder = EncoderOptions { codec: VideoCodec::DpxSequence, bit_depth: 16, audio: AudioMode::Copy, ..EncoderOptions::default() };
        let arguments = dpx_export_command::build(
            &clip,
            &ConversionSettings { lens_model: Some(lens), ..settings(&clip) },
            &encoder,
            &window,
            r"C:\out",
            "raw",
            VideoOutputLayout::Stereo180,
            TheaterCrop::Wide,
            false,
        )
        .unwrap().arguments;

        match seek {
            None => assert!(!contains(&arguments, "-ss")),
            Some(seek) => assert_eq!(seek, value_after(&arguments, "-ss")),
        }
        assert_eq!(duration, value_after(&arguments, "-t"));
        assert_eq!(4, arguments.iter().filter(|value| *value == "pcm_s24le").count());
    }
}

#[test]
fn r5c_raw_mp4_audio_uses_absolute_boundaries_for_aligned_mono_pcm24() {
    for (first_frame, stop_frame, last_audio_start_pts, codec, audio, extension, seek, duration, movie_time_scale) in [
        (0, Some(2), 0, VideoCodec::H264, AudioMode::Copy, "mp4", None, "0.033354", "240000"),
        (687, Some(689), 0, VideoCodec::H264, AudioMode::Copy, "mp4", Some("11.461438"), "0.033375", "240000"),
        (687, Some(689), 0, VideoCodec::H265, AudioMode::Aac, "mp4", Some("11.461438"), "0.033375", "240000"),
        (1048, None, 0, VideoCodec::H265, AudioMode::Aac, "mp4", Some("17.484125"), "0.033375", "240000"),
        (687, Some(689), 1, VideoCodec::H264, AudioMode::Copy, "mp4", Some("11.46145"), "0.033367", "60000"),
        (687, Some(689), 0, VideoCodec::H264, AudioMode::Copy, "mov", Some("11.46145"), "0.033367", "60000"),
        (687, Some(689), 0, VideoCodec::H265Nvenc, AudioMode::Copy, "mp4", Some("11.461438"), "0.033375", "240000"),
        (1048, None, 0, VideoCodec::H265Nvenc, AudioMode::Aac, "mp4", Some("17.484125"), "0.033375", "240000"),
        (687, Some(689), 1, VideoCodec::H265Nvenc, AudioMode::Copy, "mp4", Some("11.46145"), "0.033367", "60000"),
        (687, Some(689), 0, VideoCodec::H265Nvenc, AudioMode::Copy, "mov", Some("11.46145"), "0.033367", "60000"),
    ] {
        let clip = r5c_raw_pcm24_clip(last_audio_start_pts);
        let lens = rf_52mm_lens(&clip);
        let trim = TrimRange::new(Some(frame_time(first_frame)), stop_frame.map(frame_time));
        let settings = ConversionSettings { lens_model: Some(lens), projection: ProjectionMode::Precise, trim, ..settings(&clip) };
        let window = PreciseFrameWindow::create(clip.frame_rate, &trim, clip.video_time_base, TimeSpan::ZERO).unwrap();
        let encoder = EncoderOptions { codec, audio, ..EncoderOptions::default() };
        let arguments = precise_export_command_builder::build_encoder_arguments_for(EncoderPlatform::Nvidia, &clip,
            &settings,
            &encoder,
            PreciseFrameFormat::Rgb,
            &window,
            &format!(r"C:\out\raw.{extension}"),
            &EncoderArgumentOptions::default(),
        )
        .unwrap();

        match seek {
            None => assert!(!contains(&arguments, "-ss")),
            Some(seek) => assert_eq!(seek, value_after(&arguments, "-ss")),
        }
        assert_eq!(duration, value_after(&arguments, "-t"));
        assert_eq!(movie_time_scale, value_after(&arguments, "-movie_timescale"));
    }
}

#[test]
fn r5c_raw_direct_nvenc_mux_clamps_its_audio_to_the_picture_window() {
    for (first_frame, stop_frame, frame_count, last_audio_start_pts, extension, audio, seek, duration, exact_movie_clock) in [
        (687, Some(689), 1, 0, "mp4", AudioMode::Copy, "11.461438", "0.016688", true),
        (1048, None, 4, 0, "mp4", AudioMode::Aac, "17.484125", "0.033375", true),
        (687, Some(689), 2, 1, "mp4", AudioMode::Copy, "11.46145", "0.033367", false),
        (687, Some(689), 2, 0, "mov", AudioMode::Copy, "11.46145", "0.033367", false),
    ] {
        let clip = r5c_raw_pcm24_clip(last_audio_start_pts);
        let lens = rf_52mm_lens(&clip);
        let trim = TrimRange::new(Some(frame_time(first_frame)), stop_frame.map(frame_time));
        let settings = ConversionSettings { lens_model: Some(lens), projection: ProjectionMode::Precise, trim, ..settings(&clip) };
        let window = PreciseFrameWindow::create(clip.frame_rate, &trim, clip.video_time_base, TimeSpan::ZERO).unwrap();
        let encoder = EncoderOptions { codec: VideoCodec::H265Nvenc, audio, ..EncoderOptions::default() };
        let mux = precise_export_command_builder::get_mux_arguments(
            &clip,
            &settings,
            &encoder,
            &window,
            &format!(r"C:\out\raw.{extension}"),
            frame_count,
        )
        .unwrap();

        assert_eq!(seek, value_after(&mux.input_arguments, "-ss"));
        assert_eq!(duration, value_after(&mux.input_arguments, "-t"));
        if exact_movie_clock {
            assert_eq!("240000", value_after(&mux.output_arguments, "-movie_timescale"));
        } else {
            assert!(!contains(&mux.output_arguments, "-movie_timescale"));
        }
    }
}

fn r5c_raw_pcm24_clip(last_audio_start_pts: i32) -> MediaInfo {
    const AUDIO: &str = r#"{ "codec_name":"pcm_s24be", "codec_type":"audio", "channels":1, "sample_rate":"48000", "start_pts":0 }"#;
    let last_audio = AUDIO.replace("start_pts\":0", &format!("start_pts\":{last_audio_start_pts}"));
    let probe = format!(
        r#"
        {{ "streams": [
            {{ "codec_tag_string":"CRAW", "codec_type":"video", "width":8192, "height":4320,
              "r_frame_rate":"60000/1001", "avg_frame_rate":"60000/1001", "time_base":"1/60000", "nb_frames":"1050" }},
            {AUDIO}, {AUDIO}, {AUDIO}, {last_audio}
        ] }}
        "#
    );
    MediaInfo { raw_camera_profile: Some(r5c_profile()), ..ffprobe_json_parser::parse(&probe, r"C:\clips\raw.CRM").unwrap() }
}

#[test]
fn dpx_r5c_raw_trim_numbers_pictures_from_the_source_frame() {
    let source = MediaInfo {
        path: "source.CRM".to_string(),
        raw_camera_profile: Some(r5c_profile()),
        frame_rate: Rational::new(60000, 1001),
        start_timecode: Some(Timecode::new(0, 27, 57, 10, true).unwrap()),
        ..clip()
    };
    let request = r5c_raw_444_request(&source);
    let encoder = EncoderOptions { codec: VideoCodec::DpxSequence, bit_depth: 16, ..EncoderOptions::default() };
    let window = PreciseFrameWindow { first_frame_index: 687, frame_count: Some(2), ..PreciseFrameWindow::WHOLE_CLIP };

    assert_eq!(688, dpx_export_command::first_picture_number(&source, &request.settings, &encoder, &window));
    assert_eq!(
        1,
        dpx_export_command::first_picture_number(&MediaInfo { start_timecode: None, ..source.clone() }, &request.settings, &encoder, &window)
    );
    assert_eq!(
        1,
        dpx_export_command::first_picture_number(
            &MediaInfo { raw_camera_profile: None, ..source.clone() },
            &request.settings,
            &encoder,
            &window
        )
    );
}

fn r5c_raw_444_request(source: &MediaInfo) -> ExportRequest {
    let lens = FactoryLensModel { source: CalibrationSource::ClipMetadata, ..rf_52mm_lens(source) };
    ExportRequest::new(
        source.path.clone(),
        r"C:\out\444.mp4",
        calibrated_settings::create(source, &lens, ProjectionMode::Precise).unwrap(),
        EncoderOptions { codec: VideoCodec::H265, hevc444: true, bit_depth: 10, audio: AudioMode::None, ..EncoderOptions::default() },
    )
}

fn r5c_raw_viewing_request(source: &MediaInfo) -> ExportRequest {
    let lens = FactoryLensModel { source: CalibrationSource::ClipMetadata, ..rf_52mm_lens(source) };
    let settings = ConversionSettings {
        output_eye_size_pixels: 2048,
        lens_mask: LensMaskMode::Feathered,
        ..calibrated_settings::create(source, &lens, ProjectionMode::Precise).unwrap()
    };
    ExportRequest::new(
        source.path.clone(),
        r"C:\out\viewing.mp4",
        settings,
        EncoderOptions { codec: VideoCodec::H265Nvenc, speed: EncoderSpeed::Fast, ..EncoderOptions::default() },
    )
}

fn raw_source() -> MediaInfo {
    MediaInfo { bit_depth: 12, video_codec: "craw".to_string(), raw_camera_profile: Some(r5c_profile()), ..clip() }
}

#[test]
fn r5c_raw_nvenc_exact_editing_packing_uses_only_the_verified_transport_and_looks() {
    for (color, gamma, verified) in [
        (RawColorSpace::CinemaGamut, RawGamma::CanonLog2, true),
        (RawColorSpace::DciP3, RawGamma::Dci, true),
        (RawColorSpace::CinemaGamut, RawGamma::CanonLog3, false),
        (RawColorSpace::Bt709, RawGamma::Bt709, false),
        (RawColorSpace::Bt2020, RawGamma::Hlg, false),
    ] {
        let source = raw_source();
        let viewing = r5c_raw_viewing_request(&source);
        let editing = ExportRequest {
            settings: ConversionSettings { output_eye_size_pixels: 4096, ..viewing.settings.clone() },
            encoder: EncoderOptions::create_nvidia_editing_default(&source),
            ..viewing.clone()
        };
        let raw = RawDevelopmentSettings { color_space: color, gamma, ..RawDevelopmentSettings::default() };
        let packing = precise_nvenc_export::get_verified_raw_packing(&source, &editing, &raw);
        assert_eq!(verified, packing.is_some(), "{color:?} {gamma:?}");
        if let Some(selected) = packing {
            assert_eq!(1, selected.matrix_coefficients());
            assert!(selected.full_range());
        }

        assert!(precise_nvenc_export::get_verified_raw_packing(&source, &viewing, &raw).is_none());
        assert!(precise_nvenc_export::get_verified_raw_packing(
            &source,
            &ExportRequest { layout: VideoOutputLayout::Stereo360, ..editing.clone() },
            &raw
        )
        .is_none());
        assert!(precise_nvenc_export::get_verified_raw_packing(
            &MediaInfo { frame_rate: Rational::new(30000, 1001), ..source.clone() },
            &editing,
            &raw
        )
        .is_none());
        assert!(precise_nvenc_export::get_verified_raw_packing(&MediaInfo { raw_camera_profile: None, ..source.clone() }, &editing, &raw)
            .is_none());
    }
}

#[test]
fn r5c_raw_nvenc_lower_editing_sizes_select_the_measured_as_shot_packing() {
    for (eye, bitrate) in [(2048, 500_000), (2880, 988_770), (3072, 1_125_000)] {
        let source = raw_source();
        let viewing = r5c_raw_viewing_request(&source);
        let editing = ExportRequest {
            settings: ConversionSettings { output_eye_size_pixels: eye, ..viewing.settings.clone() },
            encoder: EncoderOptions { video_bitrate_kbps: bitrate, ..EncoderOptions::create_nvidia_editing_default(&source) },
            ..viewing.clone()
        };
        let raw = RawDevelopmentSettings::default();
        let packing = precise_nvenc_export::get_verified_raw_packing(&source, &editing, &raw).expect("the packing is verified");
        assert_eq!(1, packing.matrix_coefficients());
        assert!(packing.full_range());

        assert!(precise_nvenc_export::get_verified_raw_packing(
            &source,
            &ExportRequest { settings: ConversionSettings { output_eye_size_pixels: 2400, ..editing.settings.clone() }, ..editing.clone() },
            &raw
        )
        .is_none());
        assert!(precise_nvenc_export::get_verified_raw_packing(
            &source,
            &ExportRequest {
                settings: ConversionSettings { horizon: Rotation::new(0.0, 1.0, 0.0), ..editing.settings.clone() },
                ..editing.clone()
            },
            &raw
        )
        .is_none());
        assert!(precise_nvenc_export::get_verified_raw_packing(
            &source,
            &editing,
            &RawDevelopmentSettings { color_space: RawColorSpace::DciP3, gamma: RawGamma::Dci, ..raw.clone() }
        )
        .is_none());
        assert!(precise_nvenc_export::get_verified_raw_packing(
            &source,
            &editing,
            &RawDevelopmentSettings { brightness_stops: 0.25, ..raw.clone() }
        )
        .is_none());
    }
}

// ---- bitrate and buffer ----------------------------------------------------

#[test]
fn nvenc_bitrate_comes_with_a_buffer_the_levels_allow() {
    for (bitrate_kbps, expected_buffer) in [
        (80_000, "160000k"), // twice the bitrate: what FFmpeg asks for when nothing is said
        (1_000_000, "2000000k"),
        (1_200_000, "2000000k"), // failed before: FFmpeg asked for 2400 Mbit, "Invalid Level"
        (2_000_000, "2000000k"),
    ] {
        let mut arguments = Vec::new();

        export_command_builder::add_video_encoder_arguments_for(EncoderPlatform::Nvidia, &mut arguments,
            &EncoderOptions {
                codec: VideoCodec::H265Nvenc,
                rate_control: RateControlMode::TargetBitrate,
                video_bitrate_kbps: bitrate_kbps,
                ..EncoderOptions::default()
            },
            None,
        )
        .unwrap();

        assert_eq!(format!("{bitrate_kbps}k"), value_after(&arguments, "-b:v"));
        assert_eq!(expected_buffer, value_after(&arguments, "-bufsize"));
    }
}

#[test]
fn nvenc_constant_quality_and_the_software_encoders_get_no_buffer() {
    for encoder in [
        EncoderOptions { codec: VideoCodec::H265Nvenc, ..EncoderOptions::default() },
        EncoderOptions { codec: VideoCodec::H265, rate_control: RateControlMode::TargetBitrate, ..EncoderOptions::default() },
        EncoderOptions { codec: VideoCodec::H264, rate_control: RateControlMode::TargetBitrate, ..EncoderOptions::default() },
    ] {
        let mut arguments = Vec::new();
        export_command_builder::add_video_encoder_arguments_for(EncoderPlatform::Nvidia, &mut arguments, &encoder, None).unwrap();
        assert!(!contains(&arguments, "-bufsize"));
    }
}

// ---- Canon's editing export --------------------------------------------------

#[test]
fn nvidia_editing_default_uses_measured_export_settings() {
    let encoder = EncoderOptions::create_nvidia_editing_default(&clip());

    assert_eq!(VideoCodec::H265Nvenc, encoder.codec);
    assert!(encoder.hevc444);
    assert_eq!(10, encoder.bit_depth);
    assert_eq!(RateControlMode::TargetBitrate, encoder.rate_control);
    assert_eq!(2_000_000, encoder.video_bitrate_kbps);
    assert_eq!(AudioMode::Aac, encoder.audio);
    assert_eq!(192, encoder.audio_bitrate_kbps);
    // On the NVIDIA system this default is for; a Mac adds its 4:2:2 warning (`video_toolbox_warning_tests`).
    assert!(encoder.validate_for(false).is_empty());
    assert_eq!(
        AudioMode::None,
        EncoderOptions::create_nvidia_editing_default(&MediaInfo { has_audio: false, audio_codec: None, ..clip() }).audio
    );
}

/// Measured on 180 frames: 2005.2 Mbit/s against Canon's 2004.8, first frame 10 062 159 bytes
/// against 10 067 199, every later GOP within 1 % of 2000 Mbit/s. With FFmpeg's buffer of twice
/// the bitrate the same export does not start at all.
#[test]
fn nvidia_editing_default_on_a_cinema_raw_clip_uses_measured_rate_control() {
    let clip = clip();

    let arguments = encoder_arguments(&clip, &EncoderOptions::create_nvidia_editing_default(&clip), DEFAULT_OUTPUT);

    assert_eq!("hevc_nvenc", value_after(&arguments, "-c:v"));
    assert_eq!("rext", value_after(&arguments, "-profile:v"));
    assert_eq!("2000000k", value_after(&arguments, "-b:v"));
    assert_eq!("100000k", value_after(&arguments, "-bufsize"));
    assert_eq!(1, arguments.iter().filter(|argument| *argument == "-bufsize").count());
    assert_eq!("high", value_after(&arguments, "-tier"));
    assert_eq!("6.2", value_after(&arguments, "-level"));
    assert_eq!("15", value_after(&arguments, "-g"));
    assert_eq!("0", value_after(&arguments, "-bf"));
    assert_eq!("192k", value_after(&arguments, "-b:a"));
    assert_eq!("mp42", value_after(&arguments, "-brand"));
    assert!(value_after(&arguments, "-filter_complex").contains(",format=yuv444p16le,lutyuv=y=round(val*1023/65535)*64:"));
}

#[test]
fn mp42_brand_is_not_written_into_a_quick_time_file() {
    let clip = clip();

    let arguments = encoder_arguments(&clip, &EncoderOptions::create_nvidia_editing_default(&clip), r"C:\out\raw.partial-1.mov");

    assert!(!contains(&arguments, "-brand"));
}

#[test]
fn ordinary_clip_with_nvenc444_keeps_the_general_buffer_and_brand() {
    let clip = clip_at(r"C:\clips\movie.mp4");
    let encoder = EncoderOptions {
        codec: VideoCodec::H265Nvenc,
        hevc444: true,
        bit_depth: 10,
        audio: AudioMode::None,
        rate_control: RateControlMode::TargetBitrate,
        video_bitrate_kbps: 200_000,
        ..EncoderOptions::default()
    };

    let arguments = encoder_arguments(&clip, &encoder, DEFAULT_OUTPUT);

    assert_eq!("400000k", value_after(&arguments, "-bufsize"));
    assert!(!contains(&arguments, "-brand"));
    assert!(!contains(&arguments, "-tier"));
}

// ---- PreciseExport: the pure choices of a Cinema RAW Light export ----------

/// `CinemaRawDevelopmentSession.GetDevelopedMediaInfo`, which only forwards to the colour folder.
fn developed_media_info(source: &MediaInfo, raw: &RawDevelopmentSettings) -> MediaInfo {
    crate::color::raw_color_development::RawColorDevelopment::get_developed_media_info(source, raw)
}

/// `Clip() with { BitDepth = 12, VideoCodec = "craw", RawCameraProfile = R5CProfile() }`.
fn r5c_raw_viewing_source() -> MediaInfo {
    MediaInfo { bit_depth: 12, video_codec: "craw".to_string(), raw_camera_profile: Some(r5c_profile()), ..clip() }
}

#[test]
fn r5c_dual_fisheye_export_uses_the_saved_noise_level() {
    use crate::ffmpeg::precise_export::get_raw_export_settings;

    for (selected, developed) in [(0, 0), (1, 0), (2, 1), (3, 2)] {
        let clip = MediaInfo { raw_camera_profile: Some(r5c_profile()), ..clip() };
        let lens = rf_52mm_lens(&clip);
        let preview = RawDevelopmentSettings { noise_reduction: selected, quick_development: true, ..RawDevelopmentSettings::default() };
        let settings = ConversionSettings {
            raw_development: Some(preview.clone()),
            ..calibrated_settings::create(&clip, &lens, ProjectionMode::Precise).unwrap()
        };

        assert_eq!(
            RawDevelopmentSettings { noise_reduction: developed, quick_development: false, ..preview.clone() },
            get_raw_export_settings(&clip, &settings)
        );
        assert_eq!(
            selected,
            get_raw_export_settings(&clip, &ConversionSettings { lens_model: None, ..settings.clone() }).noise_reduction
        );
        assert_eq!(
            selected,
            get_raw_export_settings(&MediaInfo { raw_camera_profile: None, ..clip.clone() }, &settings).noise_reduction
        );
        assert_eq!(selected, settings.raw_development.as_ref().unwrap().noise_reduction);
    }
}

#[test]
fn r5c_dpx_packing_retains_the_upper_ten_bits_of_every_word() {
    let words: Vec<u16> = (0..=u16::MAX).chain([31, 32, 63]).collect();
    let expected: Vec<u16> = words.iter().map(|word| word >> 6).collect();
    let mut bytes: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
    crate::ffmpeg::precise_export::truncate_dpx_rgb_to_10_bits(&mut bytes);
    let words: Vec<u16> = bytes.chunks_exact(2).map(|word| u16::from_le_bytes([word[0], word[1]])).collect();
    assert_eq!(expected, words);
}

#[test]
fn r5c_raw_prepacked444_keeps_the_profile_matrix_range_and_transfer() {
    use crate::ffmpeg::precise_export::get_raw444_packing;
    use RawColorSpace::{Bt2020, Bt709, CinemaGamut, DciP3};

    for (space, gamma, matrix, full, labels) in [
        (CinemaGamut, RawGamma::CanonLog2, 1, true, "range=pc:colorspace=bt709"),
        (CinemaGamut, RawGamma::CanonLog3, 1, true, "range=pc:colorspace=bt709"),
        (CinemaGamut, RawGamma::Bt709, 1, true, "range=pc:color_trc=bt709:colorspace=bt709"),
        (CinemaGamut, RawGamma::WideDr, 1, true, "range=pc:color_trc=bt709:colorspace=bt709"),
        (CinemaGamut, RawGamma::Dci, 1, true, "range=pc:color_trc=smpte428:colorspace=bt709"),
        (DciP3, RawGamma::CanonLog2, 1, true, "range=pc:color_primaries=smpte431:colorspace=bt709"),
        (DciP3, RawGamma::CanonLog3, 1, true, "range=pc:color_primaries=smpte431:colorspace=bt709"),
        (DciP3, RawGamma::Dci, 1, true, "range=pc:color_primaries=smpte431:color_trc=smpte428:colorspace=bt709"),
        (Bt709, RawGamma::CanonLog2, 1, true, "range=pc:color_primaries=bt709:colorspace=bt709"),
        (Bt709, RawGamma::CanonLog3, 1, true, "range=pc:color_primaries=bt709:colorspace=bt709"),
        (Bt709, RawGamma::Bt709, 1, false, "range=tv:color_primaries=bt709:color_trc=bt709:colorspace=bt709"),
        (Bt709, RawGamma::WideDr, 1, false, "range=tv:color_primaries=bt709:color_trc=bt709:colorspace=bt709"),
        (Bt709, RawGamma::Cmt709, 1, false, "range=tv:color_primaries=bt709:color_trc=bt709:colorspace=bt709"),
        (Bt709, RawGamma::Canon709, 1, false, "range=tv:color_primaries=bt709:color_trc=bt709:colorspace=bt709"),
        (Bt2020, RawGamma::CanonLog2, 9, true, "range=pc:color_primaries=bt2020:colorspace=bt2020nc"),
        (Bt2020, RawGamma::CanonLog3, 9, true, "range=pc:color_primaries=bt2020:colorspace=bt2020nc"),
        (Bt2020, RawGamma::Bt2020, 9, true, "range=pc:color_primaries=bt2020:color_trc=bt709:colorspace=bt2020nc"),
        (Bt2020, RawGamma::WideDr, 9, true, "range=pc:color_primaries=bt2020:color_trc=bt709:colorspace=bt2020nc"),
        (Bt2020, RawGamma::Pq, 9, true, "range=pc:color_primaries=bt2020:color_trc=smpte2084:colorspace=bt2020nc"),
        (Bt2020, RawGamma::Hlg, 9, true, "range=pc:color_primaries=bt2020:color_trc=arib-std-b67:colorspace=bt2020nc"),
    ] {
        let source = MediaInfo { raw_camera_profile: Some(r5c_profile()), ..clip() };
        let request = r5c_raw_444_request(&source);
        let raw = RawDevelopmentSettings { color_space: space, gamma, ..RawDevelopmentSettings::default() };

        let developed = developed_media_info(&source, &raw);
        assert_eq!(Some((matrix, full)), get_raw444_packing(&developed, &request, Some(&raw)), "{space:?} {gamma:?}");
        let args = precise_export_command_builder::build_encoder_arguments_for(EncoderPlatform::Nvidia, &developed,
            &request.settings,
            &request.encoder,
            PreciseFrameFormat::Rgb,
            &PreciseFrameWindow::WHOLE_CLIP,
            &request.output_path,
            &EncoderArgumentOptions { prepacked444: true, ..EncoderArgumentOptions::default() },
        )
        .unwrap();
        assert_eq!("yuv444p10le", value_after(&args, "-pixel_format"));
        assert_eq!(format!("[0:v]setparams={labels}[vout];[vout]null[vfinal]"), value_after(&args, "-filter_complex"));
        let missing_description = !labels.contains("color_primaries=") || !labels.contains("color_trc=");
        assert_eq!(missing_description, args.iter().any(|argument| argument.contains("+write_colr")), "{space:?} {gamma:?}");
    }
}

#[test]
fn r5c_raw_prepacked444_leaves_other_inputs_profiles_and_encoders_on_their_existing_routes() {
    use crate::api::{BuiltInColorTransform, ColorTransform};
    use crate::ffmpeg::precise_export::get_raw444_packing;

    let source = MediaInfo { raw_camera_profile: Some(r5c_profile()), ..clip() };
    let request = r5c_raw_444_request(&source);
    let raw = RawDevelopmentSettings {
        color_space: RawColorSpace::CinemaGamut,
        gamma: RawGamma::CanonLog2,
        ..RawDevelopmentSettings::default()
    };

    assert_eq!(None, get_raw444_packing(&source, &request, Some(&RawDevelopmentSettings { gamma: RawGamma::Pq, ..raw.clone() })));
    assert_eq!(None, get_raw444_packing(&MediaInfo { color_matrix: None, ..source.clone() }, &request, Some(&raw)));
    assert_eq!(None, get_raw444_packing(&source, &request, None));
    assert_eq!(None, get_raw444_packing(&MediaInfo { raw_camera_profile: None, ..source.clone() }, &request, Some(&raw)));
    assert_eq!(
        None,
        get_raw444_packing(&source, &ExportRequest { layout: VideoOutputLayout::StereoTheater, ..request.clone() }, Some(&raw))
    );
    assert_eq!(
        None,
        get_raw444_packing(
            &source,
            &ExportRequest {
                encoder: EncoderOptions { codec: VideoCodec::H265Nvenc, ..request.encoder.clone() },
                ..request.clone()
            },
            Some(&raw)
        )
    );
    assert_eq!(
        None,
        get_raw444_packing(
            &source,
            &ExportRequest { encoder: EncoderOptions { hevc444: false, ..request.encoder.clone() }, ..request.clone() },
            Some(&raw)
        )
    );
    let with_lut = ConversionSettings {
        color: ColorTransform::from_built_in(BuiltInColorTransform::CanonLog2CinemaGamutToRec709),
        ..request.settings.clone()
    };
    assert_eq!(None, get_raw444_packing(&source, &ExportRequest { settings: with_lut, ..request.clone() }, Some(&raw)));
    let estimated = ConversionSettings {
        lens_model: Some(FactoryLensModel { source: CalibrationSource::LensDefault, ..request.settings.lens_model.clone().unwrap() }),
        ..request.settings.clone()
    };
    assert_eq!(None, get_raw444_packing(&source, &ExportRequest { settings: estimated, ..request.clone() }, Some(&raw)));
}

/// `BuildEncoderArguments(developed, request.Settings, request.Encoder, Rgb, WholeClip, request.OutputPath, ...)`.
fn raw_viewing_arguments(developed: &MediaInfo, request: &ExportRequest, options: EncoderArgumentOptions) -> Vec<String> {
    precise_export_command_builder::build_encoder_arguments_for(EncoderPlatform::Nvidia, developed,
        &request.settings,
        &request.encoder,
        PreciseFrameFormat::Rgb,
        &PreciseFrameWindow::WHOLE_CLIP,
        &request.output_path,
        &options,
    )
    .unwrap()
}

#[test]
fn r5c_raw_viewing_nvenc_uses_the_verified_high_tier_level() {
    use crate::ffmpeg::precise_export::get_raw_viewing_nvenc_level;

    for (layout, eye, half_height, prepacked, expected_level, speed, quality) in [
        (VideoOutputLayout::Stereo180, 2048, false, true, "5.1", EncoderSpeed::Fast, 18),
        (VideoOutputLayout::Stereo360, 2048, false, true, "6.0", EncoderSpeed::Fast, 18),
        (VideoOutputLayout::Stereo180, 2880, false, true, "6.0", EncoderSpeed::Fast, 18),
        (VideoOutputLayout::Stereo360, 2880, false, true, "6.1", EncoderSpeed::Fast, 18),
        (VideoOutputLayout::Stereo180, 4096, false, true, "6.1", EncoderSpeed::Fast, 18),
        (VideoOutputLayout::Stereo360, 4096, true, true, "6.1", EncoderSpeed::Fast, 18),
        (VideoOutputLayout::Stereo180, 2048, false, true, "5.1", EncoderSpeed::Balanced, 23),
        (VideoOutputLayout::Stereo360, 4096, true, true, "6.1", EncoderSpeed::Slow, 20),
    ] {
        let row = format!("{layout:?} {eye} {speed:?}");
        let source = r5c_raw_viewing_source();
        let request = r5c_raw_viewing_request(&source);
        let request = ExportRequest {
            layout,
            settings: ConversionSettings { output_eye_size_pixels: eye, ..request.settings.clone() },
            encoder: EncoderOptions { speed, quality, ..request.encoder.clone() },
            ..request
        };
        assert_eq!(half_height, request.uses_half_height_stereo_360(Some(&source)), "{row}");

        let level = get_raw_viewing_nvenc_level(&source, &request, true);
        assert_eq!(Some(expected_level), level, "{row}");
        let developed = developed_media_info(&source, &RawDevelopmentSettings::default());
        let options = EncoderArgumentOptions {
            layout,
            prepacked420: prepacked,
            half_height_stereo360: half_height,
            ..EncoderArgumentOptions::default()
        };
        let common = raw_viewing_arguments(&developed, &request, options.clone());
        let mut tiered = raw_viewing_arguments(
            &developed,
            &request,
            EncoderArgumentOptions { raw_viewing_nvenc_level: level.map(str::to_string), ..options },
        );
        let tier = tiered.iter().position(|argument| argument == "-tier").expect("-tier");
        assert_eq!(["-tier", "high", "-level", expected_level], tiered[tier..tier + 4], "{row}");
        tiered.drain(tier..tier + 4);
        // Not in the C#: both carry the peak rate of the level, which is the level of the picture.
        assert_eq!(common, tiered, "{row}");
        let peak = match expected_level {
            "5.1" => "160000k",
            "6.0" => "240000k",
            _ => "480000k",
        };
        let maxrate = common.iter().position(|argument| argument == "-maxrate").expect("-maxrate");
        assert_eq!(peak, common[maxrate + 1], "{row}");
    }
}

// ---- Not in the C#: the peak rate of a constant-quality hevc_nvenc export ----

#[test]
fn the_hevc_level_is_the_lowest_that_holds_the_picture() {
    use crate::api::Rational;
    let ntsc60 = Rational::new(60000, 1001);
    for (width, height, rate, level) in [
        (1024, 512, ntsc60, Some("3.1")),
        (2048, 1024, Rational::new(30000, 1001), Some("4")),
        (2048, 1024, ntsc60, Some("4.1")),
        (4096, 2048, Rational::new(30000, 1001), Some("5")),
        (4096, 2048, ntsc60, Some("5.1")),
        (4096, 4096, ntsc60, Some("6")),
        (5760, 2880, ntsc60, Some("6")),
        (5760, 5760, ntsc60, Some("6.1")),
        (8192, 4096, Rational::new(30000, 1001), Some("6")),
        (8192, 4096, ntsc60, Some("6.1")),
        (8192, 4096, Rational::new(120, 1), Some("6.2")),
        (8192, 8192, ntsc60, None),
        // A long thin picture: the side decides, not the area.
        (8192, 256, ntsc60, Some("5")),
        (0, 1024, ntsc60, None),
        (2048, 1024, Rational::new(0, 1), None),
    ] {
        assert_eq!(level, export_command_builder::get_hevc_level(width, height, rate), "{width} x {height} at {rate:?}");
    }
}

#[test]
fn nvenc_constant_quality_gets_the_peak_rate_of_its_level_and_nothing_else_does() {
    use crate::api::Rational;
    let ntsc60 = Rational::new(60000, 1001);
    let peak = |encoder: &EncoderOptions, width, height, level| {
        let mut arguments = Vec::new();
        export_command_builder::add_nvenc_constant_quality_peak(&mut arguments, encoder, width, height, ntsc60, level);
        arguments
    };
    let quality = EncoderOptions { codec: VideoCodec::H265Nvenc, ..EncoderOptions::default() };
    assert_eq!(vec!["-maxrate", "480000k"], peak(&quality, 8192, 4096, None));
    assert_eq!(vec!["-maxrate", "160000k"], peak(&quality, 4096, 2048, None));
    assert_eq!(vec!["-maxrate", "10000k"], peak(&quality, 1024, 512, None));
    // The level the command names decides.
    assert_eq!(vec!["-maxrate", "800000k"], peak(&quality, 8192, 4096, Some("6.2")));
    assert_eq!(vec!["-maxrate", "240000k"], peak(&quality, 4096, 4096, Some("6.0")));
    // No level holds the picture: as before.
    assert!(peak(&quality, 8192, 8192, None).is_empty());

    let bitrate = EncoderOptions { rate_control: RateControlMode::TargetBitrate, ..quality.clone() };
    assert!(peak(&bitrate, 8192, 4096, None).is_empty());
    for codec in [VideoCodec::H265, VideoCodec::H264, VideoCodec::ProRes422HQ] {
        assert!(peak(&EncoderOptions { codec, ..quality.clone() }, 8192, 4096, None).is_empty());
    }
}

#[test]
fn r5c_raw_viewing_nvenc_leaves_other_presets_and_sources_on_automatic_tier() {
    use crate::ffmpeg::precise_export::get_raw_viewing_nvenc_level;

    let source = r5c_raw_viewing_source();
    let request = r5c_raw_viewing_request(&source);
    let settings = request.settings.clone();
    let encoder = request.encoder.clone();
    let assert_automatic = |candidate: ExportRequest| assert_eq!(None, get_raw_viewing_nvenc_level(&source, &candidate, true));
    let with_settings = |settings: ConversionSettings| ExportRequest { settings, ..request.clone() };
    let with_encoder = |encoder: EncoderOptions| ExportRequest { encoder, ..request.clone() };

    assert_eq!(None, get_raw_viewing_nvenc_level(&source, &request, false));
    assert_eq!(
        None,
        get_raw_viewing_nvenc_level(&MediaInfo { frame_rate: Rational::new(60, 1), ..source.clone() }, &request, true)
    );
    assert_eq!(None, get_raw_viewing_nvenc_level(&MediaInfo { bit_depth: 10, ..source.clone() }, &request, true));
    assert_eq!(None, get_raw_viewing_nvenc_level(&MediaInfo { raw_camera_profile: None, ..source.clone() }, &request, true));
    assert_automatic(ExportRequest { output_path: r"C:\out\viewing.mov".to_string(), ..request.clone() });
    assert_automatic(ExportRequest { layout: VideoOutputLayout::Mono180, ..request.clone() });
    assert_automatic(with_settings(ConversionSettings { output_eye_size_pixels: 3072, ..settings.clone() }));
    assert_automatic(ExportRequest {
        layout: VideoOutputLayout::Stereo360,
        ..with_settings(ConversionSettings { output_eye_size_pixels: 3072, ..settings.clone() })
    });
    assert_automatic(with_settings(ConversionSettings { output_eye_size_pixels: 2560, ..settings.clone() }));
    assert_automatic(with_settings(ConversionSettings { projection: ProjectionMode::Fast, ..settings.clone() }));
    assert_automatic(with_settings(ConversionSettings { lens_mask: LensMaskMode::Off, ..settings.clone() }));
    assert_automatic(with_settings(ConversionSettings {
        lens_model: Some(FactoryLensModel { source: CalibrationSource::LensDefault, ..settings.lens_model.clone().unwrap() }),
        ..settings.clone()
    }));
    assert_automatic(with_encoder(EncoderOptions { rate_control: RateControlMode::TargetBitrate, ..encoder.clone() }));
    assert_automatic(with_encoder(EncoderOptions { codec: VideoCodec::H265, ..encoder.clone() }));
    assert_automatic(with_encoder(EncoderOptions { bit_depth: 10, hevc444: true, ..encoder.clone() }));
}

#[test]
fn r5c_raw_padded_nvenc_at_4096_qualifies_only_the_verified_full_height_viewing_preset() {
    use crate::ffmpeg::precise_export::uses_raw_padded_hevc_viewing;

    let source = r5c_raw_viewing_source();
    let request = ExportRequest { layout: VideoOutputLayout::Stereo360, ..r5c_raw_viewing_request(&source) };
    assert!(uses_raw_padded_hevc_viewing(&request, FPS_5994));
    assert!(!request.uses_half_height_stereo_360(Some(&source)));
    assert_eq!((4096, 4096), request.get_encoded_dimensions(Some(&source)));
    assert!(!uses_raw_padded_hevc_viewing(&request, Rational::new(30000, 1001)));
    assert!(!uses_raw_padded_hevc_viewing(&ExportRequest { layout: VideoOutputLayout::Mono360, ..request.clone() }, FPS_5994));
    assert!(!uses_raw_padded_hevc_viewing(
        &ExportRequest {
            settings: ConversionSettings { lens_mask: LensMaskMode::HardEdge, ..request.settings.clone() },
            ..request.clone()
        },
        FPS_5994
    ));
    assert!(!uses_raw_padded_hevc_viewing(
        &ExportRequest {
            encoder: EncoderOptions { rate_control: RateControlMode::TargetBitrate, ..request.encoder.clone() },
            ..request.clone()
        },
        FPS_5994
    ));
    assert!(uses_raw_padded_hevc_viewing(
        &ExportRequest {
            settings: ConversionSettings { output_eye_size_pixels: 2880, ..request.settings.clone() },
            ..request.clone()
        },
        FPS_5994
    ));
}

#[test]
fn r5c_raw_viewing_nvenc_gop_does_not_change_tier_rate_or_speed() {
    use crate::ffmpeg::precise_export::{get_raw_viewing_nvenc_level, uses_raw_viewing_nvenc_gop};

    for (eye, layout, expected_level) in [
        (2048, VideoOutputLayout::Stereo180, Some("5.1")),
        (3072, VideoOutputLayout::Stereo180, None),
        (2880, VideoOutputLayout::Stereo360, Some("6.1")),
        (3072, VideoOutputLayout::Stereo360, None),
        (4096, VideoOutputLayout::Stereo180, Some("6.1")),
    ] {
        let row = format!("{eye} {layout:?}");
        let source = r5c_raw_viewing_source();
        let request = r5c_raw_viewing_request(&source);
        let request = ExportRequest {
            layout,
            settings: ConversionSettings { output_eye_size_pixels: eye, ..request.settings.clone() },
            encoder: EncoderOptions { quality: 23, speed: EncoderSpeed::Balanced, ..request.encoder.clone() },
            ..request
        };
        assert!(!uses_raw_viewing_nvenc_gop(&source, &request, false), "{row}");
        assert!(uses_raw_viewing_nvenc_gop(&source, &request, true), "{row}");
        assert!(
            !uses_raw_viewing_nvenc_gop(&MediaInfo { frame_rate: Rational::new(60, 1), ..source.clone() }, &request, true),
            "{row}"
        );
        assert!(
            !uses_raw_viewing_nvenc_gop(
                &source,
                &ExportRequest {
                    encoder: EncoderOptions { rate_control: RateControlMode::TargetBitrate, ..request.encoder.clone() },
                    ..request.clone()
                },
                true
            ),
            "{row}"
        );
        assert!(
            !uses_raw_viewing_nvenc_gop(
                &source,
                &ExportRequest {
                    settings: ConversionSettings { output_eye_size_pixels: 2560, ..request.settings.clone() },
                    ..request.clone()
                },
                true
            ),
            "{row}"
        );
        let level = get_raw_viewing_nvenc_level(&source, &request, true);
        assert_eq!(expected_level, level, "{row}");
        let developed = developed_media_info(&source, &RawDevelopmentSettings::default());
        let command = |use_gop: bool| {
            raw_viewing_arguments(
                &developed,
                &request,
                EncoderArgumentOptions {
                    layout,
                    prepacked420: true,
                    half_height_stereo360: request.uses_half_height_stereo_360(Some(&source)),
                    raw_viewing_nvenc_level: level.map(str::to_string),
                    raw_viewing_nvenc_gop: use_gop,
                    ..EncoderArgumentOptions::default()
                },
            )
        };

        let mut args = command(true);
        if layout == VideoOutputLayout::Stereo360 {
            assert_eq!(if eye == 2880 { "5760x2880" } else { "6144x1536" }, value_after(&args, "-video_size"), "{row}");
            assert!(value_after(&args, "-filter_complex").contains("vstack"), "{row}");
            assert!(!value_after(&args, "-filter_complex").contains("field=top"), "{row}");
        }

        let gop = args.iter().position(|argument| argument == "-g").expect("-g");
        assert_eq!(["-g", "30", "-bf", "2", "-b_ref_mode", "middle"], args[gop..gop + 6], "{row}");
        args.drain(gop..gop + 6);
        assert_eq!(command(false), args, "{row}");
    }
}

#[test]
fn r5c_raw_viewing_nvenc_uses_pts_as_dts_only_for_known_one_or_two_picture_exports() {
    for (use_gop, count, normalize) in [
        (true, Some(1_i64), true),
        (true, Some(2), true),
        (true, Some(3), false),
        (true, Some(120), false),
        (true, None, false),
        (false, Some(1), false),
        (false, Some(2), false),
    ] {
        let source = r5c_raw_viewing_source();
        let request = r5c_raw_viewing_request(&source);
        let developed = developed_media_info(&source, &RawDevelopmentSettings::default());
        let command = |picture_count: Option<i64>| {
            raw_viewing_arguments(
                &developed,
                &request,
                EncoderArgumentOptions {
                    prepacked420: true,
                    raw_viewing_nvenc_level: Some("5.1".to_string()),
                    raw_viewing_nvenc_gop: use_gop,
                    raw_frame_count: picture_count,
                    ..EncoderArgumentOptions::default()
                },
            )
        };

        let mut args = command(count);
        if normalize {
            let bsf = args.iter().position(|argument| argument == "-bsf:v").expect("-bsf:v");
            assert_eq!("setts=pts=PTS:dts=PTS", args[bsf + 1]);
            args.drain(bsf..bsf + 2);
        }

        assert_eq!(command(None), args, "{use_gop} {count:?}");
    }
}
