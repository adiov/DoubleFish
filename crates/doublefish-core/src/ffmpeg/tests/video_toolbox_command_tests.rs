//! Not a port of a C# test file: written for the port. The C# knows the NVIDIA encoders only.
//!
//! The command lines the export builders write for macOS (`EncoderPlatform::VideoToolbox`): the
//! hardware choice of the API (`VideoCodec::H265Nvenc`) and ProRes name Apple's encoders, the two
//! software choices stay what they are, and the commands of every other system
//! (`EncoderPlatform::Nvidia`, the C#) are untouched. The platform is an argument of the builders,
//! so these run on Windows.
//!
//! They check what the port writes, not that FFmpeg or VideoToolbox accept it: nothing here has
//! run on a Mac, and the names come from `sink::video_toolbox`, which says that they are
//! unverified. The one test that runs FFmpeg checks the single assumption that can be checked
//! without a Mac: that FFmpeg converts the picture when `-pix_fmt` names another format than the
//! filter graph ends in.

use crate::api::{
    AudioMode, ConversionSettings, EncoderOptions, EncoderSpeed, EyeCalibration, MediaInfo, RateControlMode, Rational, VideoCodec,
};
use crate::ffmpeg::export_command_builder::{self, EncoderPlatform};
use crate::ffmpeg::precise_export_command_builder::{self, EncoderArgumentOptions};
use crate::ffmpeg::precise_frame_format::PreciseFrameFormat;
use crate::ffmpeg::precise_frame_window::PreciseFrameWindow;
use crate::ffmpeg::tests::ffmpeg_test_support::{skip_because_ffmpeg_is_missing, tools};
use crate::lenses::lens_presets;
use crate::sink::video_toolbox;
use crate::TimeSpan;

const GEOMETRY_GRAPH: &str = "[0:v]scale=512:256[vout]";
const MP4: &str = r"D:\out\clip.partial-1.mp4";
const MOV: &str = r"D:\out\clip.partial-1.mov";

fn source() -> MediaInfo {
    MediaInfo {
        path: r"C:\clips\clip.mp4".to_string(),
        width: 8192,
        height: 4096,
        frame_rate: Rational::new(30000, 1001),
        duration: TimeSpan::from_seconds(10.0),
        video_codec: "hevc".to_string(),
        pixel_format: "yuv422p10le".to_string(),
        bit_depth: 10,
        color_primaries: Some("bt709".to_string()),
        color_transfer: Some("bt709".to_string()),
        color_matrix: Some("bt709".to_string()),
        color_range: Some("tv".to_string()),
        has_audio: false,
        ..MediaInfo::default()
    }
}

fn settings() -> ConversionSettings {
    ConversionSettings {
        left_eye: EyeCalibration::new(2048.0, 2048.0, 1900.0, 190.0),
        right_eye: EyeCalibration::new(6144.0, 2048.0, 1900.0, 190.0),
        output_eye_size_pixels: 256,
        ..ConversionSettings::default()
    }
}

fn fast(platform: EncoderPlatform, encoder: &EncoderOptions, output: &str) -> Vec<String> {
    export_command_builder::build_for(platform, &source(), &settings(), encoder, GEOMETRY_GRAPH, output).expect("the command can be built")
}

/// The arguments from `-c:v` up to (not including) `-pix_fmt`: what chooses and sets up the encoder.
fn encoder_part(arguments: &[String]) -> Vec<&str> {
    let start = arguments.iter().position(|argument| argument == "-c:v").expect("-c:v");
    let end = arguments.iter().rposition(|argument| argument == "-pix_fmt").expect("-pix_fmt");
    arguments[start..end].iter().map(String::as_str).collect()
}

#[track_caller]
fn value_after<'a>(arguments: &'a [String], option: &str) -> &'a str {
    let index = arguments.iter().position(|argument| argument == option).unwrap_or_else(|| panic!("{option} is missing from: {}", arguments.join(" ")));
    &arguments[index + 1]
}

fn contains(arguments: &[String], argument: &str) -> bool {
    arguments.iter().any(|candidate| candidate == argument)
}

fn every_encoder() -> Vec<(EncoderOptions, &'static str)> {
    let base = EncoderOptions { audio: AudioMode::None, ..EncoderOptions::default() };
    let mut encoders = Vec::new();
    for codec in [VideoCodec::H264, VideoCodec::H265, VideoCodec::H265Nvenc] {
        for bit_depth in [8, 10] {
            for rate_control in [RateControlMode::ConstantQuality, RateControlMode::TargetBitrate] {
                for speed in [EncoderSpeed::Fast, EncoderSpeed::Balanced, EncoderSpeed::Slow] {
                    encoders.push((EncoderOptions { codec, bit_depth, rate_control, speed, ..base.clone() }, MP4));
                    if bit_depth == 10 && codec != VideoCodec::H264 {
                        encoders.push((EncoderOptions { codec, bit_depth, rate_control, speed, hevc444: true, ..base.clone() }, MP4));
                    }
                }
            }
        }
    }

    encoders.push((EncoderOptions { codec: VideoCodec::ProRes422HQ, bit_depth: 10, ..base }, MOV));
    encoders
}

#[test]
fn the_platform_of_this_system_is_the_one_the_plain_builders_use() {
    let expected = if cfg!(target_os = "macos") { EncoderPlatform::VideoToolbox } else { EncoderPlatform::Nvidia };
    assert_eq!(expected, EncoderPlatform::current());

    for (encoder, output) in every_encoder() {
        assert_eq!(
            fast(EncoderPlatform::current(), &encoder, output),
            export_command_builder::build(&source(), &settings(), &encoder, GEOMETRY_GRAPH, output).unwrap(),
            "{encoder:?}"
        );
        assert_eq!(
            export_command_builder::get_pixel_format_for(EncoderPlatform::current(), &encoder).unwrap(),
            export_command_builder::get_pixel_format(&encoder).unwrap(),
            "{encoder:?}"
        );
    }
}

#[test]
fn the_nvidia_platform_names_no_videotoolbox_encoder_and_hands_the_encoder_the_format_of_the_graph() {
    for (encoder, output) in every_encoder() {
        let arguments = fast(EncoderPlatform::Nvidia, &encoder, output);
        assert!(!arguments.iter().any(|argument| argument.contains("videotoolbox") || argument == video_toolbox::ALLOW_SOFTWARE_OPTION), "{encoder:?}");
        assert_eq!(
            export_command_builder::get_pixel_format_for(EncoderPlatform::Nvidia, &encoder).unwrap(),
            export_command_builder::get_encoder_pixel_format_for(EncoderPlatform::Nvidia, &encoder).unwrap(),
            "{encoder:?}"
        );
    }
}

#[test]
fn a_software_codec_choice_is_the_same_command_on_macos() {
    for (encoder, output) in every_encoder() {
        if matches!(encoder.codec, VideoCodec::H264 | VideoCodec::H265) {
            assert_eq!(fast(EncoderPlatform::Nvidia, &encoder, output), fast(EncoderPlatform::VideoToolbox, &encoder, output), "{encoder:?}");
        }
    }

    let x264 = fast(EncoderPlatform::VideoToolbox, &EncoderOptions { codec: VideoCodec::H264, audio: AudioMode::None, ..EncoderOptions::default() }, MP4);
    assert_eq!("libx264", value_after(&x264, "-c:v"));
    let x265 = fast(EncoderPlatform::VideoToolbox, &EncoderOptions { codec: VideoCodec::H265, audio: AudioMode::None, ..EncoderOptions::default() }, MP4);
    assert_eq!("libx265", value_after(&x265, "-c:v"));
}

#[test]
fn the_hardware_choice_is_hevc_videotoolbox_on_macos() {
    let base = EncoderOptions { codec: VideoCodec::H265Nvenc, audio: AudioMode::None, ..EncoderOptions::default() };

    // 8 bit, constant quality 18: the hardware encoder only, VideoToolbox's quality scale, the hvc1 tag.
    let eight_bit = fast(EncoderPlatform::VideoToolbox, &base, MP4);
    assert_eq!(
        vec!["-c:v", "hevc_videotoolbox", "-allow_sw", "0", "-profile:v", "main", "-q:v", "71", "-tag:v", "hvc1", "-g", "250"],
        encoder_part(&eight_bit)
    );
    assert_eq!("yuv420p", value_after(&eight_bit, "-pix_fmt"));
    assert!(value_after(&eight_bit, "-filter_complex").contains("format=yuv420p,"));

    // 10 bit with a bitrate, whatever the speed: the speed, the buffer and the card have no counterpart.
    for speed in [EncoderSpeed::Fast, EncoderSpeed::Balanced, EncoderSpeed::Slow] {
        let ten_bit = fast(
            EncoderPlatform::VideoToolbox,
            &EncoderOptions { bit_depth: 10, rate_control: RateControlMode::TargetBitrate, video_bitrate_kbps: 150_000, speed, ..base.clone() },
            MP4,
        );
        assert_eq!(
            vec!["-c:v", "hevc_videotoolbox", "-allow_sw", "0", "-profile:v", "main10", "-b:v", "150000k", "-tag:v", "hvc1", "-g", "250"],
            encoder_part(&ten_bit)
        );
        assert_eq!("p010le", value_after(&ten_bit, "-pix_fmt"));
        for nvidia_only in ["-preset", "-rc", "-bufsize", "-cq", "-gpu"] {
            assert!(!contains(&ten_bit, nvidia_only), "{nvidia_only}");
        }
    }

    // The names are the ones of the single place.
    assert_eq!(video_toolbox::HEVC_ENCODER, value_after(&eight_bit, "-c:v"));
    assert_eq!("0", value_after(&eight_bit, video_toolbox::ALLOW_SOFTWARE_OPTION));
    assert_eq!(video_toolbox::quality_from_constant_qp(18).to_string(), value_after(&eight_bit, video_toolbox::QUALITY_OPTION));
}

#[test]
fn a_444_export_on_the_hardware_choice_is_written_as_422_ten_bit_on_macos() {
    let encoder = EncoderOptions {
        codec: VideoCodec::H265Nvenc,
        bit_depth: 10,
        hevc444: true,
        rate_control: RateControlMode::TargetBitrate,
        video_bitrate_kbps: 400_000,
        audio: AudioMode::None,
        ..EncoderOptions::default()
    };

    let nvidia = fast(EncoderPlatform::Nvidia, &encoder, MP4);
    assert_eq!("rext", value_after(&nvidia, "-profile:v"));
    assert_eq!("yuv444p16le", value_after(&nvidia, "-pix_fmt"));

    // The graph is the one of the C# (16-bit planes, rounded to ten bits); the encoder is handed 4:2:2.
    let apple = fast(EncoderPlatform::VideoToolbox, &encoder, MP4);
    assert_eq!(value_after(&nvidia, "-filter_complex"), value_after(&apple, "-filter_complex"));
    assert_eq!(
        vec!["-c:v", "hevc_videotoolbox", "-allow_sw", "0", "-profile:v", "main42210", "-b:v", "400000k", "-tag:v", "hvc1", "-g", "250"],
        encoder_part(&apple)
    );
    assert_eq!("p210le", value_after(&apple, "-pix_fmt"));
    assert_eq!("yuv444p16le", export_command_builder::get_pixel_format_for(EncoderPlatform::VideoToolbox, &encoder).unwrap());
    assert_eq!("p210le", export_command_builder::get_encoder_pixel_format_for(EncoderPlatform::VideoToolbox, &encoder).unwrap());

    // The first candidate of the sink's own trial, so both roads of a 4:4:4 export ask for the same thing.
    let first = video_toolbox::candidate_formats(crate::sink::VideoToolboxCodec::Hevc)[0];
    assert_eq!((first.profile, first.pixel_format), (value_after(&apple, "-profile:v"), value_after(&apple, "-pix_fmt")));
}

#[test]
fn pro_res_is_prores_videotoolbox_on_macos_with_the_same_profile_and_sampling() {
    let encoder = EncoderOptions { codec: VideoCodec::ProRes422HQ, bit_depth: 10, audio: AudioMode::None, ..EncoderOptions::default() };

    // Windows: prores_ks, profile 3 = 422 HQ, 4:2:2 10 bit in three planes.
    let nvidia = fast(EncoderPlatform::Nvidia, &encoder, MOV);
    assert_eq!(vec!["-c:v", "prores_ks", "-profile:v", "3", "-vendor", "apl0"], encoder_part(&nvidia));
    assert_eq!("yuv422p10le", value_after(&nvidia, "-pix_fmt"));

    // macOS: Apple's encoder, profile "hq" = 422 HQ, the same 4:2:2 10 bit in two planes; software allowed,
    // because not every Apple chip has a ProRes encoder.
    let apple = fast(EncoderPlatform::VideoToolbox, &encoder, MOV);
    assert_eq!(vec!["-c:v", "prores_videotoolbox", "-allow_sw", "1", "-profile:v", "hq"], encoder_part(&apple));
    assert_eq!("p210le", value_after(&apple, "-pix_fmt"));
    assert!(value_after(&apple, "-filter_complex").contains("format=p210le,"), "{}", value_after(&apple, "-filter_complex"));
    assert_eq!("mov", value_after(&apple, "-f"));
    assert_eq!(video_toolbox::PRORES_ENCODER, value_after(&apple, "-c:v"));
    assert_eq!(video_toolbox::PRORES_PROFILE_422_HQ, value_after(&apple, "-profile:v"));
    assert_eq!(video_toolbox::PIXEL_FORMAT_422_10, value_after(&apple, "-pix_fmt"));

    // Everything but the encoder and the layout of the samples is the command of the C#.
    let without_encoder = |arguments: &[String]| -> Vec<String> {
        let start = arguments.iter().position(|argument| argument == "-c:v").unwrap();
        let end = arguments.iter().rposition(|argument| argument == "-pix_fmt").unwrap() + 2;
        arguments[..start].iter().chain(&arguments[end..]).map(|argument| argument.replace("yuv422p10le", "p210le")).collect()
    };
    assert_eq!(without_encoder(&nvidia), without_encoder(&apple));
}

fn raw_clip() -> MediaInfo {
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
        has_audio: false,
        ..MediaInfo::default()
    }
}

fn precise(platform: EncoderPlatform, clip: &MediaInfo, encoder: &EncoderOptions, options: &EncoderArgumentOptions) -> Vec<String> {
    let settings = ConversionSettings { output_eye_size_pixels: 4096, ..ConversionSettings::create_default(clip, &lens_presets::all()[0]) };
    precise_export_command_builder::build_encoder_arguments_for(
        platform,
        clip,
        &settings,
        encoder,
        PreciseFrameFormat::Rgb,
        &PreciseFrameWindow::WHOLE_CLIP,
        r"C:\out\raw.partial-1.mp4",
        options,
    )
    .expect("the command can be built")
}

#[test]
fn the_precise_encoder_command_of_this_system_is_the_plain_one() {
    let clip = raw_clip();
    let settings = ConversionSettings { output_eye_size_pixels: 4096, ..ConversionSettings::create_default(&clip, &lens_presets::all()[0]) };
    for (encoder, _) in every_encoder().into_iter().filter(|(encoder, _)| encoder.codec != VideoCodec::ProRes422HQ) {
        assert_eq!(
            precise(EncoderPlatform::current(), &clip, &encoder, &EncoderArgumentOptions::default()),
            precise_export_command_builder::build_encoder_arguments(
                &clip,
                &settings,
                &encoder,
                PreciseFrameFormat::Rgb,
                &PreciseFrameWindow::WHOLE_CLIP,
                r"C:\out\raw.partial-1.mp4",
                &EncoderArgumentOptions::default(),
            )
            .unwrap(),
            "{encoder:?}"
        );

        // A software choice is the same command on both.
        if encoder.codec != VideoCodec::H265Nvenc {
            assert_eq!(
                precise(EncoderPlatform::Nvidia, &clip, &encoder, &EncoderArgumentOptions::default()),
                precise(EncoderPlatform::VideoToolbox, &clip, &encoder, &EncoderArgumentOptions::default()),
                "{encoder:?}"
            );
        }
    }
}

#[test]
fn the_precise_editing_export_keeps_its_gop_and_drops_the_nvidia_options_on_macos() {
    let clip = raw_clip();
    let encoder = EncoderOptions::create_nvidia_editing_default(&clip);

    let nvidia = precise(EncoderPlatform::Nvidia, &clip, &encoder, &EncoderArgumentOptions::default());
    assert_eq!("hevc_nvenc", value_after(&nvidia, "-c:v"));
    assert_eq!("6.2", value_after(&nvidia, "-level"));
    assert_eq!("high", value_after(&nvidia, "-tier"));

    let apple = precise(EncoderPlatform::VideoToolbox, &clip, &encoder, &EncoderArgumentOptions::default());
    assert_eq!(
        vec![
            "-c:v", "hevc_videotoolbox", "-allow_sw", "0", "-profile:v", "main42210", "-b:v", "2000000k", "-tag:v", "hvc1", "-g", "15", "-bf", "0",
            "-brand", "mp42",
        ],
        encoder_part(&apple)
    );
    assert_eq!("p210le", value_after(&apple, "-pix_fmt"));
    for nvidia_only in ["-preset", "-rc", "-bufsize", "-tune", "-tier", "-level", "-rc-lookahead", "-spatial-aq", "-temporal-aq", "-b_ref_mode", "-gpu"] {
        assert!(contains(&nvidia, nvidia_only) || matches!(nvidia_only, "-b_ref_mode" | "-gpu"), "{nvidia_only}");
        assert!(!contains(&apple, nvidia_only), "{nvidia_only}");
    }

    // The rest of the command (input, graph, sound, timecode, container) is the same.
    let before_encoder = |arguments: &[String]| arguments[..arguments.iter().position(|argument| argument == "-c:v").unwrap()].to_vec();
    assert_eq!(before_encoder(&nvidia), before_encoder(&apple));
}

#[test]
fn the_precise_viewing_export_keeps_its_gop_and_drops_tier_and_level_on_macos() {
    let clip = raw_clip();
    let encoder = EncoderOptions { codec: VideoCodec::H265Nvenc, bit_depth: 8, audio: AudioMode::None, ..EncoderOptions::default() };
    let options = EncoderArgumentOptions {
        prepacked420: true,
        raw_viewing_nvenc_level: Some("6.1".to_string()),
        raw_viewing_nvenc_gop: true,
        raw_frame_count: Some(2),
        ..EncoderArgumentOptions::default()
    };

    let nvidia = precise(EncoderPlatform::Nvidia, &clip, &encoder, &options);
    assert_eq!("middle", value_after(&nvidia, "-b_ref_mode"));
    assert_eq!("6.1", value_after(&nvidia, "-level"));

    let apple = precise(EncoderPlatform::VideoToolbox, &clip, &encoder, &options);
    assert_eq!("hevc_videotoolbox", value_after(&apple, "-c:v"));
    assert_eq!("main", value_after(&apple, "-profile:v"));
    assert_eq!("30", value_after(&apple, "-g"));
    assert_eq!("2", value_after(&apple, "-bf"));
    assert_eq!("setts=pts=PTS:dts=PTS", value_after(&apple, "-bsf:v"));
    assert_eq!("yuv420p", value_after(&apple, "-pix_fmt"));
    for nvidia_only in ["-b_ref_mode", "-tier", "-level", "-preset", "-rc", "-cq"] {
        assert!(!contains(&apple, nvidia_only), "{nvidia_only}");
    }
}

/// The macOS commands lean on FFmpeg converting the picture when `-pix_fmt` names another format
/// than the filter graph ends in (a 4:4:4 graph, a 4:2:2 encoder input), and on the two-plane
/// 4:2:2 10-bit format being one the `format` filter knows. Both are properties of FFmpeg, not of
/// VideoToolbox, so the FFmpeg of this machine can say.
#[test]
fn ffmpeg_converts_the_graph_output_to_the_pixel_format_the_encoder_is_handed() {
    if skip_because_ffmpeg_is_missing("ffmpeg_converts_the_graph_output_to_the_pixel_format_the_encoder_is_handed") {
        return;
    }

    let encoder = EncoderOptions {
        codec: VideoCodec::H265Nvenc,
        bit_depth: 10,
        hevc444: true,
        rate_control: RateControlMode::TargetBitrate,
        audio: AudioMode::None,
        ..EncoderOptions::default()
    };
    let hevc = fast(EncoderPlatform::VideoToolbox, &encoder, MP4);
    let prores = fast(
        EncoderPlatform::VideoToolbox,
        &EncoderOptions { codec: VideoCodec::ProRes422HQ, bit_depth: 10, audio: AudioMode::None, ..EncoderOptions::default() },
        MOV,
    );
    for (name, command) in [("hevc", hevc), ("prores", prores)] {
        // The graph and the `-pix_fmt` of the macOS command, with an encoder this machine has.
        let graph = value_after(&command, "-filter_complex").replace("[0:v]scale=512:256[vout]", "[0:v]scale=512:256,setparams=range=tv[vout]");
        let pixel_format = value_after(&command, "-pix_fmt");
        assert_eq!("p210le", pixel_format, "{name}");
        let output = std::process::Command::new(&tools().expect("FFmpeg was not found.").ffmpeg_path)
            .args([
                "-hide_banner", "-loglevel", "info", "-nostdin", "-y",
                "-f", "lavfi", "-i", "testsrc2=size=640x320:rate=25:duration=0.2",
                "-filter_complex", &graph, "-map", "[vfinal]", "-c:v", "rawvideo", "-pix_fmt", pixel_format, "-f", "null", "-",
            ])
            .stdin(std::process::Stdio::null())
            .output()
            .expect("ffmpeg could not be started");
        let log = String::from_utf8_lossy(&output.stderr).into_owned();
        assert!(output.status.success(), "{name}: ffmpeg failed: {log}");

        // What the encoder was handed, as FFmpeg describes its output stream.
        let described = log.split("Output #0").nth(1).unwrap_or_else(|| panic!("{name}: no output in: {log}"));
        let stream = described.lines().find(|line| line.contains("Video:")).unwrap_or_else(|| panic!("{name}: no video stream in: {log}"));
        assert!(stream.contains(" p210le(") && stream.contains("512x256"), "{name}: {stream}");
    }
}
