//! Port of tests/DoubleFish.Core.Tests/FFmpeg/FastProjectionTenBitReductionTests.cs.
//!
//! Fast projection, hevc_nvenc 4:4:4: which of the two 16-bit to 10-bit rules a clip gets. FFmpeg
//! 7.1 widens a full-range YCbCr 4:4:4 clip to full scale (10-bit 800 becomes 51250) and every
//! other clip by a shift (51200). Measured on an RTX 5080: with the shift rule a full-range
//! yuv444p10le clip came out one luma code high for the 511 codes above 512 (flat 800 became 801).

use crate::api::{BuiltInColorTransform, ColorTransform, ConversionSettings, EncoderOptions, MediaInfo, Rational, VideoCodec};
use crate::ffmpeg::export_command_builder::EncoderPlatform;
use crate::ffmpeg::export_command_builder;
use crate::lenses::lens_presets;
use crate::TimeSpan;

fn clip(pixel_format: &str, range: Option<&str>) -> MediaInfo {
    MediaInfo {
        path: r"C:\clips\plain.mp4".to_string(),
        width: 3840,
        height: 1920,
        frame_rate: Rational::new(30, 1),
        duration: TimeSpan::from_seconds(1.0),
        video_codec: "hevc".to_string(),
        pixel_format: pixel_format.to_string(),
        bit_depth: 10,
        color_matrix: Some("bt709".to_string()),
        color_range: range.map(str::to_string),
        has_audio: false,
        ..MediaInfo::default()
    }
}

fn filter_graph(clip: &MediaInfo, color: ColorTransform) -> String {
    let settings = ConversionSettings { color, ..ConversionSettings::create_default(clip, &lens_presets::all()[0]) };
    let encoder = EncoderOptions { codec: VideoCodec::H265Nvenc, hevc444: true, bit_depth: 10, ..EncoderOptions::default() };
    let arguments = export_command_builder::build_for(EncoderPlatform::Nvidia, clip, &settings, &encoder, "[0:v]null[vout]", r"C:\out\plain.mp4").unwrap();
    let index = arguments.iter().position(|argument| argument == "-filter_complex").unwrap();
    arguments[index + 1].clone()
}

#[test]
fn full_range_444_is_reduced_at_full_scale() {
    for pixel_format in ["yuv444p10le", "yuv444p", "yuvj444p", "yuv444p12le"] {
        let clip = clip(pixel_format, Some("pc"));
        assert!(export_command_builder::is_widened_to_full_scale(&clip, &ColorTransform::none()), "{pixel_format}");
        assert!(
            filter_graph(&clip, ColorTransform::none()).contains(&export_command_builder::build_ten_bit_reduction_filter(Some("pc"))),
            "{pixel_format}"
        );
    }
}

#[test]
fn every_other_clip_keeps_the_shift_rule() {
    for (pixel_format, range) in [
        ("yuv444p10le", Some("tv")),
        ("yuv444p10le", None),
        ("yuv420p10le", Some("pc")),
        ("yuv422p10le", Some("pc")),
        ("yuv420p", Some("pc")),
        ("gbrp10le", Some("pc")),
    ] {
        let clip = clip(pixel_format, range);
        assert!(!export_command_builder::is_widened_to_full_scale(&clip, &ColorTransform::none()), "{pixel_format}");
        assert!(
            filter_graph(&clip, ColorTransform::none()).contains(&export_command_builder::build_ten_bit_reduction_filter(None)),
            "{pixel_format}"
        );
    }
}

#[test]
fn a_colour_transform_keeps_the_shift_rule() {
    let clip = clip("yuv444p10le", Some("pc"));
    let color = ColorTransform::from_built_in(BuiltInColorTransform::CanonLog3CinemaGamutToRec709);
    assert!(!export_command_builder::is_widened_to_full_scale(&clip, &color));
}