//! Port of tests/DoubleFish.Core.Tests/FFmpeg/PreciseNvencExportRoadsTests.cs.
//!
//! The Cinema RAW 4:4:4 NVENC export has two roads: FFmpeg's encoder fed through a pipe
//! (`precise_export_command_builder::build_encoder_arguments`) and the encoder in this process
//! (`precise_nvenc_export`), for which FFmpeg only writes the file.
//! Both must ask for the same rate-control buffer and write the same container brand. Only
//! arguments are checked here.
//!
//! The C# file ends with `MuxCommand_OfAQuickTimeFile_KeepsItsOwnBrand`. The tests after it are
//! written for the port (the C# has no test of `TryOpenSink`): what the sink is asked for, and when
//! it is not asked. `precise_nvenc_sink_export_tests.rs` runs the road for real.

use crate::api::{ColorTransform, ConversionSettings, EncoderOptions, EncoderSpeed, MediaInfo, RateControlMode, Rational, VideoCodec};
use crate::ffmpeg::export_command_builder::EncoderPlatform;
use crate::ffmpeg::precise_export_command_builder::{self, EncoderArgumentOptions};
use crate::ffmpeg::precise_frame_format::PreciseFrameFormat;
use crate::ffmpeg::precise_frame_window::PreciseFrameWindow;
use crate::ffmpeg::{ffmpeg_argument_format, precise_nvenc_export};
use crate::lenses::lens_presets;
use crate::remap::yuv_code;
use crate::sink::{VideoSinkKind, VideoSinkSettings, VideoToolboxCodec};
use crate::TimeSpan;

fn clip() -> MediaInfo {
    MediaInfo {
        path: r"C:\clips\raw.CRM".to_string(),
        width: 8192,
        height: 4320,
        frame_rate: Rational::new(60000, 1001),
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

fn mux_output_arguments(output_file_path: &str) -> Vec<String> {
    let clip = clip();
    let settings = ConversionSettings::create_default(&clip, &lens_presets::all()[0]);
    precise_export_command_builder::get_mux_arguments(
        &clip,
        &settings,
        &EncoderOptions::create_nvidia_editing_default(&clip),
        &PreciseFrameWindow::WHOLE_CLIP,
        output_file_path,
        1,
    )
    .unwrap()
    .output_arguments
}

#[track_caller]
fn value_after<'a>(arguments: &'a [String], option: &str) -> &'a str {
    let index = arguments.iter().position(|argument| argument == option).unwrap_or_else(|| panic!("{option} is missing"));
    &arguments[index + 1]
}

#[test]
fn both_roads_ask_for_the_same_buffer() {
    for (bitrate_kbps, buffer_kbps) in [(2_000_000, 100_000), (800_000, 40_000), (10, 1)] {
        let clip = clip();
        let encoder = EncoderOptions { video_bitrate_kbps: bitrate_kbps, ..EncoderOptions::create_nvidia_editing_default(&clip) };
        let settings =
            ConversionSettings { output_eye_size_pixels: 4096, ..ConversionSettings::create_default(&clip, &lens_presets::all()[0]) };

        let arguments = precise_export_command_builder::build_encoder_arguments_for(EncoderPlatform::Nvidia, &clip,
            &settings,
            &encoder,
            PreciseFrameFormat::Rgb,
            &PreciseFrameWindow::WHOLE_CLIP,
            r"C:\out\raw.partial-1.mp4",
            &EncoderArgumentOptions::default(),
        )
        .unwrap();

        assert_eq!(buffer_kbps, precise_export_command_builder::get_nvidia_editing_buffer_kilobits(&encoder), "{bitrate_kbps}");
        assert_eq!(ffmpeg_argument_format::kilobits(buffer_kbps), value_after(&arguments, "-bufsize"), "{bitrate_kbps}");
    }
}

#[test]
fn mux_command_of_an_mp4_file_states_mp42_brand_as_the_encoder_command_does() {
    let outputs = mux_output_arguments(r"C:\out\raw.partial-1.mp4");

    assert_eq!("hvc1", value_after(&outputs, "-tag:v"));
    assert_eq!("mp42", value_after(&outputs, "-brand"));
}

#[test]
fn mux_command_of_a_quick_time_file_keeps_its_own_brand() {
    assert!(!mux_output_arguments(r"C:\out\raw.partial-1.mov").iter().any(|argument| argument == "-brand"));
}

// ---- Written for the port: `get_sink_settings` (the part of `TryOpenSink` before an encoder is opened). ----

const FFMPEG: &str = r"C:\tools\ffmpeg.exe";
const OUTPUT: &str = r"C:\out\raw.partial-1.mp4";

fn sink_settings_with(
    clip: &MediaInfo,
    settings: &ConversionSettings,
    encoder: &EncoderOptions,
    frame_count: i64,
    limited_range_and_bt2020: bool,
) -> Option<(VideoSinkSettings, [i64; 12])> {
    precise_nvenc_export::get_sink_settings(
        FFMPEG,
        clip,
        settings,
        encoder,
        &PreciseFrameWindow::WHOLE_CLIP,
        OUTPUT,
        frame_count,
        limited_range_and_bt2020,
    )
    .unwrap()
}

fn settings_of(clip: &MediaInfo, eye_size: i32) -> ConversionSettings {
    ConversionSettings { output_eye_size_pixels: eye_size, ..ConversionSettings::create_default(clip, &lens_presets::all()[0]) }
}

fn sink_settings(eye_size: i32, encoder: &EncoderOptions) -> Option<(VideoSinkSettings, [i64; 12])> {
    let clip = clip();
    sink_settings_with(&clip, &settings_of(&clip, eye_size), encoder, 180, true)
}

#[test]
fn the_sink_is_asked_for_what_the_csharp_asks_for() {
    let clip = clip();
    let encoder = EncoderOptions::create_nvidia_editing_default(&clip);
    let (sink, matrix) = sink_settings(4096, &encoder).expect("this is the export the sink takes");

    assert_eq!((8192, 4096), (sink.width, sink.height));
    assert_eq!((60000, 1001), (sink.frame_rate_numerator, sink.frame_rate_denominator));
    assert_eq!(OUTPUT, sink.output_path);
    assert_eq!("mp4", sink.container_format);
    assert_eq!(FFMPEG, sink.ffmpeg_path);
    assert_eq!(None, sink.cuda_device_ordinal);
    assert_eq!(7, sink.preset);

    // 2000 Mbit/s at level 6.2: the peak stays at 2000, the buffer is a twentieth of a second.
    assert_eq!(Some(2000.0), sink.bitrate_mbps);
    assert_eq!(Some(2000.0), sink.max_bitrate_mbps);
    assert_eq!(Some(100.0), sink.vbv_buffer_megabits);
    assert_eq!(Some(186), sink.hevc_level_idc);

    // Full range, BT.709 matrix, primaries and transfer unspecified: the tags of the clip.
    assert_eq!((2, 2, 1, true), (sink.colour_primaries, sink.transfer_characteristics, sink.matrix_coefficients, sink.full_range));
    assert_eq!(yuv_code::get_matrix(1, true, false, false).unwrap(), matrix);
    assert_eq!(15, sink.gop_frames);
    assert_eq!(Some(180), sink.frame_count);

    // The kind is chosen by `try_open_sink`; everything the C# leaves at its default is the default.
    let defaults = VideoSinkSettings::default();
    assert_eq!(VideoSinkKind::Auto, sink.kind);
    assert_eq!(VideoToolboxCodec::Hevc, sink.video_toolbox_codec);
    assert_eq!(
        (defaults.constant_qp, defaults.lossless, defaults.parallelism, defaults.split_encode, defaults.buffers_per_session),
        (sink.constant_qp, sink.lossless, sink.parallelism, sink.split_encode, sink.buffers_per_session)
    );
    assert_eq!(
        (defaults.max_queued_megabytes, defaults.vbv_initial_fullness, defaults.writer_stall_timeout_seconds, defaults.video_toolbox_quality),
        (sink.max_queued_megabytes, sink.vbv_initial_fullness, sink.writer_stall_timeout_seconds, sink.video_toolbox_quality)
    );

    // The muxing command: the sound of the clip as a second input, the tag, the brand, the track's time scale last.
    let mux = precise_export_command_builder::get_mux_arguments(
        &clip,
        &settings_of(&clip, 4096),
        &encoder,
        &PreciseFrameWindow::WHOLE_CLIP,
        OUTPUT,
        180,
    )
    .unwrap();
    assert_eq!(mux.input_arguments, sink.mux_input_arguments);
    assert_eq!(mux.map_arguments, sink.mux_map_arguments);
    let mut outputs = mux.output_arguments;
    outputs.extend(["-video_track_timescale", "60000"].map(str::to_string));
    assert_eq!(outputs, sink.mux_output_arguments);
    assert_eq!("hvc1", value_after(&sink.mux_output_arguments, "-tag:v"));
    assert_eq!("mp42", value_after(&sink.mux_output_arguments, "-brand"));
}

#[test]
fn both_roads_ask_for_the_same_buffer_also_in_the_sinks_settings() {
    for (bitrate_kbps, buffer_kbps) in [(2_000_000, 100_000), (800_000, 40_000), (10, 1)] {
        let encoder = EncoderOptions { video_bitrate_kbps: bitrate_kbps, ..EncoderOptions::create_nvidia_editing_default(&clip()) };
        let (sink, _) = sink_settings(4096, &encoder).expect("this is the export the sink takes");
        assert_eq!(Some(f64::from(buffer_kbps) / 1000.0), sink.vbv_buffer_megabits, "{bitrate_kbps}");
        assert_eq!(Some(f64::from(bitrate_kbps) / 1000.0), sink.bitrate_mbps, "{bitrate_kbps}");
    }
}

#[test]
fn the_peak_is_a_quarter_above_the_target_except_at_the_top_of_level_6_2() {
    let with_rate = |eye_size: i32, kbps: i32| {
        sink_settings(eye_size, &EncoderOptions { video_bitrate_kbps: kbps, ..EncoderOptions::create_nvidia_editing_default(&clip()) })
            .map(|(sink, _)| (sink.bitrate_mbps.unwrap(), sink.max_bitrate_mbps.unwrap(), sink.hevc_level_idc))
    };

    // 8192 x 4096 at 59.94: level 6.2, the peak is held at 2000 Mbit/s and never below the target.
    assert_eq!(Some((800.0, 1000.0, Some(186))), with_rate(4096, 800_000));
    assert_eq!(Some((1800.0, 2000.0, Some(186))), with_rate(4096, 1_800_000));
    assert_eq!(Some((2100.0, 2100.0, Some(186))), with_rate(4096, 2_100_000));
    assert_eq!(None, with_rate(4096, 2_147_001));

    // Another size: the encoder chooses the level, the peak is 1.25 times the target, up to 2147 Mbit/s.
    assert_eq!(Some((800.0, 1000.0, None)), with_rate(2048, 800_000));
    assert_eq!(Some((0.01, 0.0125, None)), with_rate(2048, 10));
    assert_eq!(Some((1717.6, 2147.0, None)), with_rate(2048, 1_717_600));
    assert_eq!(None, with_rate(2048, 1_717_601));
    assert_eq!(None, with_rate(2048, 2_000_000));
}

#[test]
fn the_speed_chooses_the_preset_and_the_frame_rate_the_time_scale() {
    for (speed, preset) in [(EncoderSpeed::Fast, 2), (EncoderSpeed::Balanced, 4), (EncoderSpeed::Slow, 7)] {
        let encoder = EncoderOptions { speed, ..EncoderOptions::create_nvidia_editing_default(&clip()) };
        assert_eq!(preset, sink_settings(4096, &encoder).unwrap().0.preset, "{speed:?}");
    }

    // The numerator, doubled until it is at least 10000 (what FFmpeg gives a track it encodes itself).
    for ((numerator, denominator), time_scale) in [((60000, 1001), "60000"), ((30000, 1001), "30000"), ((25, 1), "12800"), ((24, 1), "12288"), ((10000, 1), "10000")] {
        // (800 Mbit/s: the 2000 Mbit/s of the editing default fit the peak of level 6.2 only.)
        let clip = MediaInfo { frame_rate: Rational::new(numerator, denominator), ..clip() };
        let encoder = EncoderOptions { video_bitrate_kbps: 800_000, ..EncoderOptions::create_nvidia_editing_default(&clip) };
        let (sink, _) = sink_settings_with(&clip, &settings_of(&clip, 4096), &encoder, 3, true).unwrap();
        assert_eq!(time_scale, value_after(&sink.mux_output_arguments, "-video_track_timescale"), "{numerator}/{denominator}");
        assert_eq!((numerator as i32, denominator as i32), (sink.frame_rate_numerator, sink.frame_rate_denominator));

        // Level 6.2 belongs to 59.94 frames per second only.
        assert_eq!((numerator, denominator) == (60000, 1001), sink.hevc_level_idc.is_some(), "{numerator}/{denominator}");
    }
}

#[test]
fn every_other_export_keeps_ffmpegs_encoder() {
    let clip = clip();
    let editing = EncoderOptions::create_nvidia_editing_default(&clip);
    assert!(sink_settings(4096, &editing).is_some());

    // The encoder: the hardware choice, 4:4:4, 10 bit, a target bitrate; nothing else.
    for other in [
        EncoderOptions { codec: VideoCodec::H265, ..editing.clone() },
        EncoderOptions { hevc444: false, ..editing.clone() },
        EncoderOptions { bit_depth: 8, ..editing.clone() },
        EncoderOptions { rate_control: RateControlMode::ConstantQuality, ..editing.clone() },
    ] {
        assert!(sink_settings(4096, &other).is_none(), "{other:?}");
    }

    // The frame: at most 8192 on a side, and at least one of them.
    assert!(sink_settings(4098, &editing).is_none());
    assert!(sink_settings_with(&clip, &settings_of(&clip, 4096), &editing, 0, true).is_none());
    assert!(sink_settings_with(&clip, &settings_of(&clip, 4096), &editing, 1, true).is_some());

    // The frame rate: a rate, with a numerator that can be doubled and a denominator that fits 31 bits.
    for (numerator, denominator, taken) in [
        (0, 1, false),
        (60000, 0, false),
        (i64::from(i32::MAX / 2), 1, true),
        (i64::from(i32::MAX / 2) + 1, 1, false),
        (60000, i64::from(i32::MAX), true),
        (60000, i64::from(i32::MAX) + 1, false),
    ] {
        // (800 Mbit/s: the 2000 Mbit/s of the editing default fit the peak of level 6.2 only, so at another
        // frame rate the editing default itself keeps FFmpeg's encoder.)
        let clip = MediaInfo { frame_rate: Rational::new(numerator, denominator), ..clip.clone() };
        let encoder = EncoderOptions { video_bitrate_kbps: 800_000, ..editing.clone() };
        assert_eq!(
            taken,
            sink_settings_with(&clip, &settings_of(&clip, 4096), &encoder, 1, true).is_some(),
            "{numerator}/{denominator}"
        );
    }

    let slower = MediaInfo { frame_rate: Rational::new(30000, 1001), ..clip.clone() };
    assert!(sink_settings_with(&slower, &settings_of(&slower, 4096), &editing, 1, true).is_none());

    // The colour: a matrix and a range this road writes, primaries and a transfer it has a code for.
    let tagged = |primaries: Option<&str>, transfer: Option<&str>, matrix: Option<&str>, range: Option<&str>| MediaInfo {
        color_primaries: primaries.map(str::to_string),
        color_transfer: transfer.map(str::to_string),
        color_matrix: matrix.map(str::to_string),
        color_range: range.map(str::to_string),
        ..clip.clone()
    };
    let taken = |clip: &MediaInfo, limited_range_and_bt2020: bool| {
        sink_settings_with(clip, &settings_of(clip, 4096), &editing, 1, limited_range_and_bt2020)
            .map(|(sink, _)| (sink.colour_primaries, sink.transfer_characteristics, sink.matrix_coefficients, sink.full_range))
    };
    assert_eq!(Some((9, 16, 9, true)), taken(&tagged(Some("bt2020"), Some("smpte2084"), Some("bt2020nc"), Some("pc")), true));
    assert_eq!(Some((1, 1, 1, false)), taken(&tagged(Some("bt709"), Some("bt709"), Some("bt709"), Some("tv")), true));
    assert_eq!(Some((11, 17, 1, true)), taken(&tagged(Some("smpte431"), Some("smpte428"), Some("bt709"), Some("pc")), true));
    assert_eq!(None, taken(&tagged(None, None, Some("smpte170m"), Some("tv")), true));
    assert_eq!(None, taken(&tagged(None, None, Some("bt709"), None), true));
    assert_eq!(None, taken(&tagged(Some("smpte170m"), None, Some("bt709"), Some("pc")), true));
    assert_eq!(None, taken(&tagged(None, Some("linear"), Some("bt709"), Some("pc")), true));

    // DOUBLEFISH_NVENC_COLOUR=0: full range with the BT.709 matrix only.
    assert_eq!(Some((2, 2, 1, true)), taken(&clip, false));
    assert_eq!(None, taken(&tagged(Some("bt709"), Some("bt709"), Some("bt709"), Some("tv")), false));
    assert_eq!(None, taken(&tagged(Some("bt2020"), Some("smpte2084"), Some("bt2020nc"), Some("pc")), false));

    // A LUT makes Rec.709 video of the clip: limited range, which this road takes unless the switch says no.
    let with_lut = ConversionSettings { color: ColorTransform::from_cube_lut("look.cube").unwrap(), ..settings_of(&clip, 4096) };
    let lut = |limited_range_and_bt2020: bool| {
        sink_settings_with(&clip, &with_lut, &editing, 1, limited_range_and_bt2020)
            .map(|(sink, matrix)| (sink.colour_primaries, sink.transfer_characteristics, sink.matrix_coefficients, sink.full_range, matrix))
    };
    assert_eq!(Some((1, 1, 1, false, yuv_code::get_matrix(1, false, false, false).unwrap())), lut(true));
    assert_eq!(None, lut(false));
}

#[test]
fn the_sink_kinds_are_the_nvidia_ones_on_windows_and_the_videotoolbox_one_on_macos() {
    assert_eq!(
        [VideoSinkKind::NvencCuda, VideoSinkKind::NvencSystemMemory].as_slice(),
        precise_nvenc_export::sink_kinds(EncoderPlatform::Nvidia)
    );
    assert_eq!([VideoSinkKind::VideoToolboxPipe].as_slice(), precise_nvenc_export::sink_kinds(EncoderPlatform::VideoToolbox));
    assert_eq!(
        "The clip could not be encoded and written with the NVIDIA encoder.",
        precise_nvenc_export::encoder_failure_message(EncoderPlatform::Nvidia)
    );
}
