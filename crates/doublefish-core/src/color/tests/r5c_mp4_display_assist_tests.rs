//! Port of tests/DoubleFish.Core.Tests/Color/R5CMp4DisplayAssistTests.cs.

use crate::api::{BuiltInColorTransform, CalibrationSource, CanonLog3Mp4Gamut, FactoryLensModel, MediaInfo, Rational};
use crate::calibration::factory_lens_defaults;
use crate::color::r5c_mp4_display_assist::resolve;
use crate::TimeSpan;

fn text(value: &str) -> Option<String> {
    Some(value.to_string())
}

fn lens() -> FactoryLensModel {
    FactoryLensModel {
        source: CalibrationSource::ClipMetadata,
        is_eos_r5c: true,
        ..factory_lens_defaults::create_model(factory_lens_defaults::rf_52mm_dual_fisheye(), 3840, 2160, None, None)
            .unwrap()
    }
}

/// `SyntheticClip.Info("clip.MP4", 3840, 2160)` with the colour of the C# `Hevc()`.
fn hevc() -> MediaInfo {
    MediaInfo {
        path: "clip.MP4".to_string(),
        width: 3840,
        height: 2160,
        frame_rate: Rational::new(30000, 1001),
        duration: TimeSpan::from_seconds(1.0),
        video_codec: "hevc".to_string(),
        pixel_format: "yuv422p10le".to_string(),
        bit_depth: 10,
        has_audio: false,
        color_range: text("tv"),
        color_primaries: text("bt709"),
        color_matrix: text("bt709"),
        color_transfer: text("bt709"),
        ..MediaInfo::default()
    }
}

fn avc(source: &MediaInfo) -> MediaInfo {
    MediaInfo { video_codec: "h264".to_string(), pixel_format: "yuv420p".to_string(), bit_depth: 8, ..source.clone() }
}

#[test]
fn recognizes_limited_hdr_on_hevc_and_avc() {
    let lens = lens();
    let lens = Some(&lens);
    for (transfer, expected) in [
        ("smpte2084", BuiltInColorTransform::Bt2020PqToRec709),
        ("arib-std-b67", BuiltInColorTransform::Bt2020HlgToRec709),
    ] {
        let source = MediaInfo {
            color_primaries: text("bt2020"),
            color_matrix: text("bt2020nc"),
            color_transfer: text(transfer),
            ..hevc()
        };

        assert_eq!(Some(expected), resolve(&source, lens));
        assert_eq!(Some(expected), resolve(&avc(&source), lens));
        assert_eq!(None, resolve(&MediaInfo { color_range: text("pc"), ..source.clone() }, lens));
        assert_eq!(None, resolve(&MediaInfo { color_matrix: text("bt709"), ..avc(&source) }, lens));
        assert_eq!(None, resolve(&MediaInfo { width: 8192, height: 4320, ..avc(&source) }, lens));
        assert_eq!(None, resolve(&MediaInfo { pixel_format: "yuvj420p".to_string(), ..avc(&source) }, lens));
    }
}

#[test]
fn resolves_canon_log3_from_the_recorded_gamut() {
    let lens = lens();
    let lens = Some(&lens);
    let cinema = MediaInfo {
        color_range: text("pc"),
        color_transfer: None,
        color_primaries: None,
        has_recorded_canon_log3: true,
        has_recorded_canon_log3_cinema_gamut: true,
        ..hevc()
    };
    assert_eq!(Some(BuiltInColorTransform::CanonLog3CinemaGamutViewAssist), resolve(&cinema, lens));
    assert_eq!(
        Some(BuiltInColorTransform::CanonLog3CinemaGamutViewAssist),
        resolve(&MediaInfo { pixel_format: "yuvj420p".to_string(), ..avc(&cinema) }, lens)
    );
    assert_eq!(None, resolve(&MediaInfo { has_recorded_canon_log3: false, ..cinema.clone() }, lens));

    let bt709 = MediaInfo {
        has_recorded_canon_log3_cinema_gamut: false,
        recorded_canon_log3_mp4_gamut: Some(CanonLog3Mp4Gamut::Bt709),
        color_primaries: text("bt709"),
        ..cinema.clone()
    };
    let bt2020 = MediaInfo {
        recorded_canon_log3_mp4_gamut: Some(CanonLog3Mp4Gamut::Bt2020),
        color_primaries: text("bt2020"),
        color_matrix: text("bt2020nc"),
        ..bt709.clone()
    };
    assert_eq!(Some(BuiltInColorTransform::CanonLog3Rec709ViewAssist), resolve(&bt709, lens));
    assert_eq!(Some(BuiltInColorTransform::CanonLog3Rec2020ViewAssist), resolve(&bt2020, lens));
    assert_eq!(None, resolve(&avc(&bt2020), lens));
    assert_eq!(None, resolve(&MediaInfo { recorded_canon_log3_mp4_gamut: None, ..bt2020.clone() }, lens));
}

#[test]
fn leaves_sdr_raw_and_sources_without_the_required_factory_lens_in_source_colour() {
    let lens = lens();
    let source = MediaInfo {
        color_primaries: text("bt2020"),
        color_matrix: text("bt2020nc"),
        color_transfer: text("smpte2084"),
        ..hevc()
    };

    assert_eq!(None, resolve(&hevc(), Some(&lens)));
    assert_eq!(
        None,
        resolve(
            &MediaInfo { path: "clip.CRM".to_string(), video_codec: "craw".to_string(), ..source.clone() },
            Some(&lens)
        )
    );
    assert_eq!(None, resolve(&source, None));
    assert_eq!(None, resolve(&source, Some(&FactoryLensModel { is_eos_r5c: false, ..lens.clone() })));
    assert_eq!(
        None,
        resolve(&source, Some(&FactoryLensModel { source: CalibrationSource::LensDefault, ..lens.clone() }))
    );
    assert_eq!(
        None,
        resolve(
            &source,
            Some(&FactoryLensModel { lens_name: "RF-S3.9mm F3.5 STM DUAL FISHEYE".to_string(), ..lens.clone() })
        )
    );
}
