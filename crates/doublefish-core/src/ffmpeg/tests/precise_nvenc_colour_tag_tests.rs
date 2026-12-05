//! Port of tests/DoubleFish.Core.Tests/FFmpeg/PreciseNvencColourTagTests.cs.
//!
//! The colour tags the in-process NVIDIA encoder writes for a developed Cinema RAW clip: every tag
//! `RawColorDevelopment.GetDevelopedMediaInfo` can produce has its H.273 code, so a colour space
//! or gamma alone never sends an export back to FFmpeg's encoder.

use crate::ffmpeg::output_color_tags::OutputColorTags;
use crate::ffmpeg::precise_nvenc_export;

#[test]
fn primaries_have_their_h273_code() {
    for (tag, code) in [(None, 2), (Some("bt709"), 1), (Some("bt2020"), 9), (Some("smpte431"), 11)] {
        assert_eq!(Some(code), precise_nvenc_export::get_primaries_code(tag));
    }
}

#[test]
fn transfers_have_their_h273_code() {
    for (tag, code) in [(None, 2), (Some("bt709"), 1), (Some("smpte2084"), 16), (Some("smpte428"), 17), (Some("arib-std-b67"), 18)] {
        assert_eq!(Some(code), precise_nvenc_export::get_transfer_code(tag));
    }
}

#[test]
fn matrices_have_their_h273_code() {
    for (tag, code) in [("bt709", 1), ("bt2020nc", 9)] {
        assert_eq!(Some(code), precise_nvenc_export::get_matrix_code(Some(tag)));
    }
}

#[test]
fn range_and_matrix_go_to_the_encoder_unless_the_switch_keeps_the_old_rule() {
    let tags = |primaries, transfer, matrix, range| OutputColorTags::new(primaries, transfer, matrix, range);

    // A LUT, and the BT.709 space with a BT.709-type gamma: Rec.709 video, limited range.
    assert_eq!(Some((1, false)), precise_nvenc_export::get_sink_colour(&OutputColorTags::rec709_limited(), true));
    assert_eq!(Some((1, true)), precise_nvenc_export::get_sink_colour(&tags(None, None, Some("bt709"), Some("pc")), true));
    assert_eq!(
        Some((9, true)),
        precise_nvenc_export::get_sink_colour(&tags(Some("bt2020"), Some("smpte2084"), Some("bt2020nc"), Some("pc")), true)
    );
    assert_eq!(
        Some((9, false)),
        precise_nvenc_export::get_sink_colour(&tags(Some("bt2020"), Some("bt709"), Some("bt2020nc"), Some("tv")), true)
    );

    // DOUBLEFISH_NVENC_COLOUR=0: full range with the BT.709 matrix only, as before.
    assert_eq!(Some((1, true)), precise_nvenc_export::get_sink_colour(&tags(None, None, Some("bt709"), Some("pc")), false));
    assert_eq!(None, precise_nvenc_export::get_sink_colour(&OutputColorTags::rec709_limited(), false));
    assert_eq!(
        None,
        precise_nvenc_export::get_sink_colour(&tags(Some("bt2020"), Some("smpte2084"), Some("bt2020nc"), Some("pc")), false)
    );

    // What this road has no matrix for, or no range, stays with FFmpeg's encoder.
    assert_eq!(None, precise_nvenc_export::get_sink_colour(&tags(None, None, Some("smpte170m"), Some("tv")), true));
    assert_eq!(None, precise_nvenc_export::get_sink_colour(&tags(None, None, Some("bt2020c"), Some("pc")), true));
    assert_eq!(None, precise_nvenc_export::get_sink_colour(&tags(None, None, None, Some("pc")), true));
    assert_eq!(None, precise_nvenc_export::get_sink_colour(&tags(None, None, Some("bt709"), None), true));
}

#[test]
fn an_unknown_tag_keeps_ffmpegs_encoder() {
    assert_eq!(None, precise_nvenc_export::get_primaries_code(Some("smpte170m")));
    assert_eq!(None, precise_nvenc_export::get_transfer_code(Some("linear")));
}
/// `Clip`: an EOS R5 C Cinema RAW Light clip.
fn clip() -> crate::api::MediaInfo {
    crate::api::MediaInfo {
        path: "test.CRM".to_string(),
        width: 8192,
        height: 4320,
        frame_rate: crate::api::Rational::new(60000, 1001),
        duration: crate::TimeSpan::ZERO,
        pixel_format: String::new(),
        video_codec: "craw".to_string(),
        bit_depth: 12,
        has_audio: false,
        ..crate::api::MediaInfo::default()
    }
}

/// `Enum.GetValues<RawColorSpace>()` and `Enum.GetValues<RawGamma>()`.
fn every_developed_look() -> Vec<crate::api::RawDevelopmentSettings> {
    use crate::api::{RawColorSpace, RawDevelopmentSettings, RawGamma};

    let spaces = [RawColorSpace::CinemaGamut, RawColorSpace::Bt709, RawColorSpace::Bt2020, RawColorSpace::DciP3];
    let gammas = [
        RawGamma::CanonLog2,
        RawGamma::CanonLog3,
        RawGamma::WideDr,
        RawGamma::Bt709,
        RawGamma::Dci,
        RawGamma::Bt2020,
        RawGamma::Pq,
        RawGamma::Hlg,
        RawGamma::Cmt709,
        RawGamma::Canon709,
    ];
    spaces
        .into_iter()
        .flat_map(|color_space| gammas.into_iter().map(move |gamma| RawDevelopmentSettings { color_space, gamma, ..RawDevelopmentSettings::default() }))
        .collect()
}

#[test]
fn every_developed_colour_space_and_gamma_with_and_without_a_lut_has_a_range_and_a_matrix_for_the_encoder() {
    use crate::api::{ColorTransform, RawColorSpace};
    use crate::color::raw_color_development::RawColorDevelopment;

    for settings in every_developed_look() {
        let developed = RawColorDevelopment::get_developed_media_info(&clip(), &settings);
        let plain = precise_nvenc_export::get_sink_colour(&OutputColorTags::for_export(&developed, &ColorTransform::none()), true);
        let (matrix_coefficients, full_range) = plain.expect("a range and a matrix");
        assert_eq!(if settings.color_space == RawColorSpace::Bt2020 { 9 } else { 1 }, matrix_coefficients);
        assert_eq!(developed.color_range.as_deref() == Some("pc"), full_range);
        assert_eq!(
            Some((1, false)),
            precise_nvenc_export::get_sink_colour(
                &OutputColorTags::for_export(&developed, &ColorTransform::from_cube_lut("look.cube").unwrap()),
                true
            )
        );
    }
}

#[test]
fn every_developed_colour_space_and_gamma_has_codes() {
    use crate::color::raw_color_development::RawColorDevelopment;

    for settings in every_developed_look() {
        let developed = RawColorDevelopment::get_developed_media_info(&clip(), &settings);
        assert!(precise_nvenc_export::get_primaries_code(developed.color_primaries.as_deref()).is_some());
        assert!(precise_nvenc_export::get_transfer_code(developed.color_transfer.as_deref()).is_some());
    }
}