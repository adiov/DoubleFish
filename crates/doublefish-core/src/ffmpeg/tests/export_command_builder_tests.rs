//! Port of tests/DoubleFish.Core.Tests/FFmpeg/ExportCommandBuilderTests.cs.
//!
//! Checks the ffmpeg command line of an export for every codec, trim, audio mode and bit depth,
//! without running FFmpeg. The option names asserted here were each tried against FFmpeg 7.1.1
//! while the builder was written; the tests in `export_job_runner_tests` run the commands for real.
//!
//! Not ported: `Build_UnknownCodec_Throws` casts the number 99 to `VideoCodec`, which a Rust enum
//! cannot hold. `build_dpx_codec_is_refused` below checks the same error with the one codec the
//! builder does not encode.

use crate::api::{
    AudioMode, BuiltInColorTransform, ColorTransform, ColorTransformKind, ConversionSettings, EncoderOptions, EncoderSpeed,
    EyeCalibration, MediaInfo, RateControlMode, Rational, TrimRange, VideoCodec,
};
use crate::ffmpeg::export_command_builder::EncoderPlatform;
use crate::ffmpeg::{export_command_builder, Error};
use crate::TimeSpan;

const GEOMETRY_GRAPH: &str = "[0:v]scale=512:256[vout]";
const INPUT_PATH: &str = r"C:\clips\my clip.mp4";
const OUTPUT_PATH: &str = r"D:\out\my clip.partial-12345678.mp4";

fn create_source_with_tags(
    has_audio: bool,
    primaries: Option<&str>,
    transfer: Option<&str>,
    matrix: Option<&str>,
    range: Option<&str>,
) -> MediaInfo {
    MediaInfo {
        path: INPUT_PATH.to_string(),
        width: 8192,
        height: 4096,
        frame_rate: Rational::new(30000, 1001),
        duration: TimeSpan::from_seconds(10.0),
        video_codec: "hevc".to_string(),
        pixel_format: "yuv422p10le".to_string(),
        bit_depth: 10,
        color_primaries: primaries.map(str::to_string),
        color_transfer: transfer.map(str::to_string),
        color_matrix: matrix.map(str::to_string),
        color_range: range.map(str::to_string),
        has_audio,
        audio_codec: has_audio.then(|| "aac".to_string()),
        ..MediaInfo::default()
    }
}

fn create_source() -> MediaInfo {
    create_source_with_tags(true, Some("bt709"), Some("bt709"), Some("bt709"), Some("pc"))
}

fn create_settings(trim: Option<TrimRange>, color: Option<ColorTransform>) -> ConversionSettings {
    ConversionSettings {
        left_eye: EyeCalibration::new(2048.0, 2048.0, 1900.0, 190.0),
        right_eye: EyeCalibration::new(6144.0, 2048.0, 1900.0, 190.0),
        output_eye_size_pixels: 256,
        trim: trim.unwrap_or(TrimRange::WHOLE_CLIP),
        color: color.unwrap_or_else(ColorTransform::none),
        ..ConversionSettings::default()
    }
}

fn build_with(
    encoder: Option<EncoderOptions>,
    source: Option<MediaInfo>,
    settings: Option<ConversionSettings>,
    output_path: &str,
) -> Vec<String> {
    export_command_builder::build_for(EncoderPlatform::Nvidia, &source.unwrap_or_else(create_source),
        &settings.unwrap_or_else(|| create_settings(None, None)),
        &encoder.unwrap_or_default(),
        GEOMETRY_GRAPH,
        output_path,
    )
    .expect("the command can be built")
}

fn build() -> Vec<String> {
    build_with(None, None, None, OUTPUT_PATH)
}

fn build_encoder(encoder: EncoderOptions) -> Vec<String> {
    build_with(Some(encoder), None, None, OUTPUT_PATH)
}

fn build_source(source: MediaInfo) -> Vec<String> {
    build_with(None, Some(source), None, OUTPUT_PATH)
}

fn build_settings(settings: ConversionSettings) -> Vec<String> {
    build_with(None, None, Some(settings), OUTPUT_PATH)
}

fn index_of(arguments: &[String], option: &str) -> Option<usize> {
    arguments.iter().position(|argument| argument == option)
}

/// The argument that follows an option, for example the "18" after "-crf".
#[track_caller]
fn value_after<'a>(arguments: &'a [String], option: &str) -> &'a str {
    let index = index_of(arguments, option).unwrap_or_else(|| panic!("Option {option} is missing from: {}", arguments.join(" ")));
    assert!(index + 1 < arguments.len(), "Option {option} has no value.");
    &arguments[index + 1]
}

fn contains(arguments: &[String], argument: &str) -> bool {
    index_of(arguments, argument).is_some()
}

// ---------------------------------------------------------------- shape

#[test]
fn build_passes_paths_as_single_unquoted_arguments() {
    let arguments = build();

    assert_eq!(INPUT_PATH, value_after(&arguments, "-i"));
    assert_eq!(OUTPUT_PATH, arguments.last().unwrap());
    assert!(!arguments.iter().any(|argument| argument.contains('"')));
}

#[test]
fn build_always_asks_for_machine_readable_progress_and_no_prompts() {
    let arguments = build();

    assert_eq!("pipe:1", value_after(&arguments, "-progress"));
    assert!(contains(&arguments, "-nostats"));
    assert!(contains(&arguments, "-nostdin"));
    assert!(contains(&arguments, "-y"));
    assert_eq!("error", value_after(&arguments, "-loglevel"));
}

#[test]
fn build_decodes_without_auto_rotation_before_the_input() {
    let arguments = build();

    assert!(index_of(&arguments, "-noautorotate").unwrap() < index_of(&arguments, "-i").unwrap());
}

#[test]
fn build_maps_the_formatted_video_and_drops_subtitle_and_data_tracks() {
    let arguments = build();

    assert_eq!("[vfinal]", value_after(&arguments, "-map"));
    assert!(contains(&arguments, "-sn"));
    assert!(contains(&arguments, "-dn"));
}

#[test]
fn build_appends_the_output_chain_to_the_geometry_graph() {
    let arguments = build();

    let graph = value_after(&arguments, "-filter_complex");
    assert!(graph.starts_with(&format!("{GEOMETRY_GRAPH};[vout]")));
    assert!(graph.ends_with("[vfinal]"));
}

#[test]
fn build_uses_the_full_chroma_hevc_profile_and_encoder_input_format() {
    for (codec, profile, pixel_format) in
        [(VideoCodec::H265, "main444-10", "yuv444p10le"), (VideoCodec::H265Nvenc, "rext", "yuv444p16le")]
    {
        let encoder = EncoderOptions { codec, bit_depth: 10, hevc444: true, ..EncoderOptions::default() };
        let arguments = build_encoder(encoder);

        assert_eq!(profile, value_after(&arguments, "-profile:v"));
        assert_eq!(pixel_format, value_after(&arguments, "-pix_fmt"));
        assert!(value_after(&arguments, "-filter_complex").contains(&format!("format={pixel_format}")));
    }
}

#[test]
fn build_tolerates_a_trailing_separator_on_the_geometry_graph() {
    let arguments = export_command_builder::build_for(EncoderPlatform::Nvidia, &create_source(),
        &create_settings(None, None),
        &EncoderOptions::default(),
        &format!("{GEOMETRY_GRAPH}; \n"),
        OUTPUT_PATH,
    )
    .unwrap();

    let graph = value_after(&arguments, "-filter_complex");
    assert!(!graph.contains(";;"));
    assert!(graph.starts_with(&format!("{GEOMETRY_GRAPH};[vout]")));
}

#[test]
fn build_chooses_the_container_from_the_extension() {
    for (output_path, expected_format) in [
        (r"D:\out\a.mp4", "mp4"),
        (r"D:\out\a.MP4", "mp4"),
        (r"D:\out\a.mov", "mov"),
        (r"D:\out\a.partial-1234abcd.MOV", "mov"),
    ] {
        let arguments = build_with(None, None, None, output_path);

        assert_eq!(expected_format, value_after(&arguments, "-f"));
        assert_eq!(output_path, arguments.last().unwrap());
    }
}

// ----------------------------------------------------------------- trim

#[test]
fn build_whole_clip_adds_no_seek_and_no_duration() {
    let arguments = build();

    assert!(!contains(&arguments, "-ss"));
    assert!(!contains(&arguments, "-t"));
}

#[test]
fn build_trim_in_and_out_seeks_and_limits_the_input() {
    let trim = TrimRange::new(Some(TimeSpan::from_seconds(1.5)), Some(TimeSpan::from_seconds(4.25)));

    let arguments = build_settings(create_settings(Some(trim), None));

    assert_eq!("1.5", value_after(&arguments, "-ss"));
    assert_eq!("2.75", value_after(&arguments, "-t"));

    // Both must be input options (before -i), which is what makes the cut
    // frame accurate and keeps copied audio in step with the video.
    assert!(index_of(&arguments, "-ss").unwrap() < index_of(&arguments, "-i").unwrap());
    assert!(index_of(&arguments, "-t").unwrap() < index_of(&arguments, "-i").unwrap());
}

#[test]
fn build_trim_in_only_seeks_without_duration() {
    let trim = TrimRange::new(Some(TimeSpan::from_seconds(2.0)), None);

    let arguments = build_settings(create_settings(Some(trim), None));

    assert_eq!("2", value_after(&arguments, "-ss"));
    assert!(!contains(&arguments, "-t"));
}

#[test]
fn build_trim_out_only_limits_duration_without_seeking() {
    let trim = TrimRange::new(None, Some(TimeSpan::from_seconds(2.5)));

    let arguments = build_settings(create_settings(Some(trim), None));

    assert!(!contains(&arguments, "-ss"));
    assert_eq!("2.5", value_after(&arguments, "-t"));
}

/// The C# test switches the current culture to German, which writes one and a half as "1,5";
/// Rust has no current culture, so this only checks the numbers.
#[test]
fn build_trim_times_use_a_decimal_point_in_every_culture() {
    let trim = TrimRange::new(Some(TimeSpan::from_ticks(1500 * 10_000)), Some(TimeSpan::from_ticks(2001 * 10_000)));

    let arguments = build_settings(create_settings(Some(trim), None));

    assert_eq!("1.5", value_after(&arguments, "-ss"));
    assert_eq!("0.501", value_after(&arguments, "-t"));
}

// ---------------------------------------------------------------- audio

#[test]
fn build_audio_copy_maps_the_first_audio_stream_and_copies_it() {
    let arguments = build_encoder(EncoderOptions { audio: AudioMode::Copy, ..EncoderOptions::default() });

    assert!(contains(&arguments, "0:a:0"));
    assert_eq!("copy", value_after(&arguments, "-c:a"));
    assert!(!contains(&arguments, "-b:a"));
    assert!(!contains(&arguments, "-an"));
}

#[test]
fn build_audio_aac_reencodes_at_the_requested_bitrate() {
    let arguments = build_encoder(EncoderOptions { audio: AudioMode::Aac, audio_bitrate_kbps: 192, ..EncoderOptions::default() });

    assert!(contains(&arguments, "0:a:0"));
    assert_eq!("aac", value_after(&arguments, "-c:a"));
    assert_eq!("192k", value_after(&arguments, "-b:a"));
}

#[test]
fn build_audio_none_writes_no_audio() {
    let arguments = build_encoder(EncoderOptions { audio: AudioMode::None, ..EncoderOptions::default() });

    assert!(contains(&arguments, "-an"));
    assert!(!contains(&arguments, "-c:a"));
    assert!(!contains(&arguments, "0:a:0"));
}

#[test]
fn build_source_without_audio_never_maps_audio() {
    for mode in [AudioMode::Copy, AudioMode::Aac, AudioMode::None] {
        let arguments = build_with(
            Some(EncoderOptions { audio: mode, ..EncoderOptions::default() }),
            Some(create_source_with_tags(false, Some("bt709"), Some("bt709"), Some("bt709"), Some("pc"))),
            None,
            OUTPUT_PATH,
        );

        assert!(contains(&arguments, "-an"));
        assert!(!contains(&arguments, "0:a:0"));
        assert!(!contains(&arguments, "-c:a"));
    }
}

// --------------------------------------------------------------- codecs

#[test]
fn build_h264_uses_libx264_with_crf() {
    for (bit_depth, expected_pixel_format) in [(8, "yuv420p"), (10, "yuv420p10le")] {
        let arguments = build_encoder(EncoderOptions { codec: VideoCodec::H264, quality: 20, bit_depth, ..EncoderOptions::default() });

        assert_eq!("libx264", value_after(&arguments, "-c:v"));
        assert_eq!("20", value_after(&arguments, "-crf"));
        assert_eq!("medium", value_after(&arguments, "-preset"));
        assert_eq!(expected_pixel_format, value_after(&arguments, "-pix_fmt"));
        assert!(value_after(&arguments, "-filter_complex").contains(&format!("format={expected_pixel_format}")));
        assert!(!contains(&arguments, "-b:v"));
        assert!(!contains(&arguments, "-tag:v"));
    }
}

#[test]
fn build_h265_uses_libx265_with_crf_and_the_hvc1_tag() {
    for (bit_depth, expected_pixel_format) in [(8, "yuv420p"), (10, "yuv420p10le")] {
        let arguments = build_encoder(EncoderOptions { codec: VideoCodec::H265, quality: 18, bit_depth, ..EncoderOptions::default() });

        assert_eq!("libx265", value_after(&arguments, "-c:v"));
        assert_eq!("18", value_after(&arguments, "-crf"));
        assert_eq!("hvc1", value_after(&arguments, "-tag:v"));
        assert_eq!("log-level=error", value_after(&arguments, "-x265-params"));
        assert_eq!(expected_pixel_format, value_after(&arguments, "-pix_fmt"));
        assert!(value_after(&arguments, "-filter_complex").contains(&format!("format={expected_pixel_format}")));
    }
}

#[test]
fn build_h265_nvenc_uses_constant_quality_vbr_and_the_hvc1_tag() {
    for (bit_depth, expected_pixel_format) in [(8, "yuv420p"), (10, "p010le")] {
        let arguments =
            build_encoder(EncoderOptions { codec: VideoCodec::H265Nvenc, quality: 22, bit_depth, ..EncoderOptions::default() });

        assert_eq!("hevc_nvenc", value_after(&arguments, "-c:v"));
        assert_eq!("vbr", value_after(&arguments, "-rc"));
        assert_eq!("22", value_after(&arguments, "-cq"));
        assert_eq!("0", value_after(&arguments, "-b:v"));
        assert_eq!("p4", value_after(&arguments, "-preset"));
        assert_eq!("hvc1", value_after(&arguments, "-tag:v"));
        assert_eq!(expected_pixel_format, value_after(&arguments, "-pix_fmt"));
        assert!(!contains(&arguments, "-crf"));
    }
}

#[test]
fn build_h265_nvenc_quality_zero_becomes_one_because_zero_means_automatic() {
    let arguments = build_encoder(EncoderOptions { codec: VideoCodec::H265Nvenc, quality: 0, ..EncoderOptions::default() });

    assert_eq!("1", value_after(&arguments, "-cq"));
}

#[test]
fn build_pro_res_is_always_422_ten_bit_hq_whatever_the_settings_say() {
    for bit_depth in [8, 10] {
        let arguments = build_with(
            Some(EncoderOptions {
                codec: VideoCodec::ProRes422HQ,
                bit_depth,
                rate_control: RateControlMode::TargetBitrate,
                ..EncoderOptions::default()
            }),
            None,
            None,
            r"D:\out\clip.partial-1.mov",
        );

        assert_eq!("prores_ks", value_after(&arguments, "-c:v"));
        assert_eq!("3", value_after(&arguments, "-profile:v"));
        assert_eq!("apl0", value_after(&arguments, "-vendor"));
        assert_eq!("yuv422p10le", value_after(&arguments, "-pix_fmt"));
        assert_eq!("mov", value_after(&arguments, "-f"));
        assert!(!contains(&arguments, "-crf"));
        assert!(!contains(&arguments, "-b:v"));
        assert!(!contains(&arguments, "-preset"));
    }
}

#[test]
fn build_target_bitrate_replaces_the_quality_option() {
    for codec in [VideoCodec::H264, VideoCodec::H265, VideoCodec::H265Nvenc] {
        let arguments = build_encoder(EncoderOptions {
            codec,
            rate_control: RateControlMode::TargetBitrate,
            video_bitrate_kbps: 80_000,
            ..EncoderOptions::default()
        });

        assert_eq!("80000k", value_after(&arguments, "-b:v"));
        assert!(!contains(&arguments, "-crf"));
        assert!(!contains(&arguments, "-cq"));
    }
}

#[test]
fn build_speed_chooses_the_encoder_preset() {
    for (codec, speed, expected_preset) in [
        (VideoCodec::H264, EncoderSpeed::Fast, "fast"),
        (VideoCodec::H264, EncoderSpeed::Balanced, "medium"),
        (VideoCodec::H264, EncoderSpeed::Slow, "slow"),
        (VideoCodec::H265, EncoderSpeed::Fast, "fast"),
        (VideoCodec::H265, EncoderSpeed::Slow, "slow"),
        (VideoCodec::H265Nvenc, EncoderSpeed::Fast, "p2"),
        (VideoCodec::H265Nvenc, EncoderSpeed::Balanced, "p4"),
        (VideoCodec::H265Nvenc, EncoderSpeed::Slow, "p7"),
    ] {
        let arguments = build_encoder(EncoderOptions { codec, speed, ..EncoderOptions::default() });

        assert_eq!(expected_preset, value_after(&arguments, "-preset"));
    }
}

/// Stands in for `Build_UnknownCodec_Throws` (see the file comment).
#[test]
fn build_dpx_codec_is_refused() {
    let result = export_command_builder::build_for(EncoderPlatform::Nvidia, &create_source(),
        &create_settings(None, None),
        &EncoderOptions { codec: VideoCodec::DpxSequence, ..EncoderOptions::default() },
        GEOMETRY_GRAPH,
        OUTPUT_PATH,
    );

    assert!(matches!(result, Err(Error::Api(crate::api::Error::ArgumentOutOfRange { .. }))));
}

// --------------------------------------------------------------- colour

#[test]
fn build_no_color_transform_passes_the_source_tags_through() {
    let source = create_source_with_tags(true, Some("bt2020"), Some("arib-std-b67"), Some("bt2020nc"), Some("tv"));

    let arguments = build_source(source);
    let graph = value_after(&arguments, "-filter_complex");

    assert!(graph.contains("scale=out_color_matrix=bt2020:out_range=tv,"));
    assert!(graph.contains("setparams=range=tv:color_primaries=bt2020:color_trc=arib-std-b67:colorspace=bt2020nc[vfinal]"));
}

#[test]
fn build_no_color_transform_keeps_full_range_sources_full_range() {
    let arguments = build_source(create_source_with_tags(true, Some("bt709"), Some("bt709"), Some("bt709"), Some("pc")));
    let graph = value_after(&arguments, "-filter_complex");

    assert!(graph.contains("out_range=pc"));
    assert!(graph.contains("range=pc"));
}

#[test]
fn build_untagged_source_adds_no_colour_filters_at_all() {
    let source = create_source_with_tags(true, None, None, None, None);

    let arguments = build_source(source);
    let graph = value_after(&arguments, "-filter_complex");

    assert_eq!(format!("{GEOMETRY_GRAPH};[vout]format=yuv420p[vfinal]"), graph);
}

#[test]
fn build_partly_tagged_source_passes_only_the_known_tags() {
    let source = create_source_with_tags(true, None, None, Some("bt709"), Some("pc"));

    let arguments = build_source(source);
    let graph = value_after(&arguments, "-filter_complex");

    assert_eq!(
        format!("{GEOMETRY_GRAPH};[vout]scale=out_color_matrix=bt709:out_range=pc,format=yuv420p,setparams=range=pc:colorspace=bt709[vfinal]"),
        graph
    );
}

#[test]
fn build_tag_names_ffmpeg_would_reject_are_dropped() {
    let source = create_source_with_tags(true, Some("made-up"), Some("reserved"), Some("nonsense"), Some("weird"));

    let arguments = build_source(source);
    let graph = value_after(&arguments, "-filter_complex");

    assert_eq!(format!("{GEOMETRY_GRAPH};[vout]format=yuv420p[vfinal]"), graph);
}

#[test]
fn build_with_color_transform_converts_to_and_tags_rec709_limited_range() {
    for kind in [ColorTransformKind::BuiltIn, ColorTransformKind::CustomCubeLut] {
        // A log clip as a camera tags it: wide gamut, full range.
        let source = create_source_with_tags(true, Some("bt2020"), Some("unknown-log"), Some("bt2020nc"), Some("pc"));
        let color = if kind == ColorTransformKind::BuiltIn {
            ColorTransform::from_built_in(BuiltInColorTransform::CanonLog3CinemaGamutToRec709)
        } else {
            ColorTransform::from_cube_lut(r"C:\luts\look.cube").unwrap()
        };

        let arguments = build_with(None, Some(source), Some(create_settings(None, Some(color))), OUTPUT_PATH);
        let graph = value_after(&arguments, "-filter_complex");

        assert_eq!(
            format!(
                "{GEOMETRY_GRAPH};[vout]scale=out_color_matrix=bt709:out_range=tv,format=yuv420p,\
                 setparams=range=tv:color_primaries=bt709:color_trc=bt709:colorspace=bt709[vfinal]"
            ),
            graph
        );
    }
}

#[test]
fn build_does_not_rely_on_encoder_colour_options() {
    // FFmpeg ignores -color_primaries / -color_trc when the frames come
    // from a filter graph; the builder must not pretend otherwise.
    let arguments = build();

    assert!(!contains(&arguments, "-color_primaries"));
    assert!(!contains(&arguments, "-color_trc"));
    assert!(!contains(&arguments, "-colorspace"));
    assert!(!contains(&arguments, "-color_range"));
}
