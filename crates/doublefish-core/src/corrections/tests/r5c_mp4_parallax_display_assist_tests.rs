//! Port of tests/DoubleFish.Core.Tests/Calibration/R5CMp4ParallaxDisplayAssistTests.cs.

use crate::api::{BuiltInColorTransform, CalibrationSource, CanonLog3Mp4Gamut, ColorTransform, FactoryLensModel, MediaInfo};
use crate::calibration::factory_lens_defaults;
use crate::calibration::tests::synthetic_clip;
use crate::color::r5c_mp4_view_assist::R5CMp4ViewAssist;
use crate::corrections::automatic_parallax::get_analysis_version;
use crate::CancellationToken;

fn recorded_lens(width: i32, height: i32) -> FactoryLensModel {
    FactoryLensModel {
        source: CalibrationSource::ClipMetadata,
        is_eos_r5c: true,
        ..factory_lens_defaults::create_model(factory_lens_defaults::rf_52mm_dual_fisheye(), width, height, None, None).unwrap()
    }
}

fn lens() -> FactoryLensModel {
    recorded_lens(3840, 2160)
}

fn text(value: &str) -> Option<String> {
    Some(value.to_owned())
}

fn r5c_mp4() -> MediaInfo {
    MediaInfo {
        video_codec: "hevc".to_owned(),
        bit_depth: 10,
        pixel_format: "yuv422p10le".to_owned(),
        color_range: text("tv"),
        color_matrix: text("bt709"),
        color_primaries: text("bt709"),
        color_transfer: text("bt709"),
        ..synthetic_clip::info("clip.MP4", 3840, 2160)
    }
}

#[test]
fn versions_the_hdr_raster_and_serial_search_together() {
    for (transfer, pixel_format) in [("smpte2084", "yuv422p10le"), ("arib-std-b67", "yuv420p10le")] {
        let lens = lens();
        let source = MediaInfo {
            pixel_format: pixel_format.to_owned(),
            color_transfer: text(transfer),
            color_matrix: text("bt2020nc"),
            color_primaries: text("bt2020"),
            ..r5c_mp4()
        };

        assert_eq!(12, get_analysis_version(&source, &lens));
        assert_eq!(4, get_analysis_version(&MediaInfo { color_matrix: text("bt2020c"), ..source.clone() }, &lens));
        assert_eq!(4, get_analysis_version(&MediaInfo { color_primaries: None, ..source.clone() }, &lens));
        assert_eq!(4, get_analysis_version(&MediaInfo { color_range: text("pc"), ..source.clone() }, &lens));
        assert_eq!(4, get_analysis_version(&MediaInfo { has_recorded_canon_log3: true, ..source.clone() }, &lens));
        let wide_lens = recorded_lens(8192, 4320);
        let wide = MediaInfo { width: 8192, height: 4320, pixel_format: "yuv420p10le".to_owned(), ..source.clone() };
        assert_eq!(12, get_analysis_version(&wide, &wide_lens));
        assert_eq!(
            12,
            get_analysis_version(&MediaInfo { pixel_format: "yuv422p10le".to_owned(), ..wide.clone() }, &wide_lens)
        );
        assert_eq!(12, get_analysis_version(&MediaInfo { width: 7680, ..wide.clone() }, &wide_lens));
        assert_eq!(12, get_analysis_version(&MediaInfo { width: 4096, ..source.clone() }, &lens));
        assert_eq!(4, get_analysis_version(&MediaInfo { width: 7680, height: 4096, ..wide.clone() }, &wide_lens));
        assert_eq!(0, get_analysis_version(&source, &FactoryLensModel { is_eos_r5c: false, ..lens.clone() }));
        assert_eq!(
            0,
            get_analysis_version(&source, &FactoryLensModel { source: CalibrationSource::LensDefault, ..lens.clone() })
        );
    }
}

#[test]
fn hevc_display_analysis_preserves_the_measured_quantization() {
    for (transform, transfer) in
        [(BuiltInColorTransform::Bt2020PqToRec709, "smpte2084"), (BuiltInColorTransform::Bt2020HlgToRec709, "arib-std-b67")]
    {
        let source = MediaInfo {
            color_transfer: text(transfer),
            color_matrix: text("bt2020nc"),
            color_primaries: text("bt2020"),
            ..r5c_mp4()
        };
        let assist = R5CMp4ViewAssist::try_create(&source, Some(&ColorTransform::from_built_in(transform)));
        let assist = assist.expect("a view assist");
        const WIDTH: i32 = 13;
        let input: [u16; 39] = [
            0, 512, 1023, 507, 696, 444, 492, 262, 499, 64, 500, 886, 742,
            0, 512, 1023, 461, 799, 393, 518, 100, 503, 64, 511, 859, 799,
            0, 512, 1023, 601, 263, 411, 407, 1023, 504, 64, 516, 948, 771,
        ];
        let expected: [u16; 39] = if transfer == "smpte2084" {
            [
                0, 165, 255, 152, 238, 132, 158, 0, 158, 0, 158, 255, 245,
                0, 165, 255, 133, 255, 96, 169, 0, 160, 0, 165, 255, 255,
                0, 165, 255, 217, 0, 97, 21, 255, 162, 0, 171, 255, 255,
            ]
        } else {
            [
                0, 136, 255, 131, 190, 119, 134, 0, 133, 0, 133, 227, 196,
                0, 136, 255, 120, 214, 99, 139, 0, 134, 0, 136, 223, 213,
                0, 136, 255, 171, 0, 100, 81, 255, 135, 0, 140, 255, 208,
            ]
        };
        let mut frame: Vec<u8> = input.iter().flat_map(|value| (value << 6).to_le_bytes()).collect();
        let expected_frame: Vec<u8> = expected.iter().flat_map(|value| (value << 8).to_le_bytes()).collect();

        // `new ParallelOptions()`: no cancellation.
        assist.apply_in_place(&mut frame, WIDTH, 1, &CancellationToken::none(), false).unwrap();

        assert_eq!(expected_frame, frame);
    }
}

#[test]
fn full_range_log3_requires_recorded_cinema_gamut() {
    let lens = lens();
    let log3 = MediaInfo {
        color_range: text("pc"),
        color_primaries: None,
        color_transfer: None,
        has_recorded_canon_log3: true,
        has_recorded_canon_log3_cinema_gamut: true,
        ..r5c_mp4()
    };

    assert_eq!(12, get_analysis_version(&log3, &lens));
    assert_eq!(
        4,
        get_analysis_version(&MediaInfo { has_recorded_canon_log3_cinema_gamut: false, ..log3.clone() }, &lens)
    );
    assert_eq!(4, get_analysis_version(&MediaInfo { color_primaries: text("bt709"), ..log3.clone() }, &lens));
    assert_eq!(4, get_analysis_version(&MediaInfo { color_transfer: text("bt709"), ..log3.clone() }, &lens));
    assert_eq!(4, get_analysis_version(&MediaInfo { color_range: text("tv"), ..log3.clone() }, &lens));
    let wide_lens = recorded_lens(8192, 4320);
    assert_eq!(
        12,
        get_analysis_version(
            &MediaInfo { width: 8192, height: 4320, pixel_format: "yuv420p10le".to_owned(), ..log3.clone() },
            &wide_lens
        )
    );
}

#[test]
fn versions_qualified_sdr_avc_picture_analysis() {
    let lens = lens();
    let hevc = r5c_mp4();
    let avc = MediaInfo { video_codec: "h264".to_owned(), bit_depth: 8, pixel_format: "yuv420p".to_owned(), ..hevc.clone() };
    let dci_lens = recorded_lens(4096, 2160);

    assert_eq!(4, get_analysis_version(&hevc, &lens));
    assert_eq!(7, get_analysis_version(&avc, &lens));
    assert_eq!(7, get_analysis_version(&MediaInfo { width: 4096, ..avc.clone() }, &dci_lens));
    assert_eq!(0, get_analysis_version(&avc, &FactoryLensModel { is_eos_r5c: false, ..lens.clone() }));
}

#[test]
fn recorded_avc_display_profiles_invalidate_the_unassisted_analysis() {
    for transfer in [Some("smpte2084"), Some("arib-std-b67"), None] {
        let lens = lens();
        let log3 = transfer.is_none();
        let avc = MediaInfo {
            video_codec: "h264".to_owned(),
            bit_depth: 8,
            pixel_format: if log3 { "yuvj420p" } else { "yuv420p" }.to_owned(),
            color_range: text(if log3 { "pc" } else { "tv" }),
            color_matrix: text(if log3 { "bt709" } else { "bt2020nc" }),
            color_primaries: if log3 { None } else { text("bt2020") },
            color_transfer: transfer.map(str::to_owned),
            has_recorded_canon_log3: log3,
            has_recorded_canon_log3_cinema_gamut: log3,
            ..r5c_mp4()
        };

        assert_eq!(12, get_analysis_version(&avc, &lens));
        assert_eq!(4, get_analysis_version(&MediaInfo { color_range: None, ..avc.clone() }, &lens));
        assert_eq!(0, get_analysis_version(&avc, &FactoryLensModel { is_eos_r5c: false, ..lens.clone() }));
    }
}

#[test]
fn recorded_r5c_raw_fit_invalidates_the_earlier_search_cache() {
    let raw = synthetic_clip::info("clip.CRM", 8192, 4320);
    let lens = recorded_lens(8192, 4320);

    assert_eq!(4, get_analysis_version(&raw, &lens));
    assert_eq!(0, get_analysis_version(&raw, &FactoryLensModel { is_eos_r5c: false, ..lens.clone() }));
}

#[test]
fn full_range_log3_alternatives_require_recorded_gamut_and_factory_calibration() {
    let lens = lens();
    let source = MediaInfo { color_range: text("pc"), color_transfer: None, has_recorded_canon_log3: true, ..r5c_mp4() };
    assert_eq!(4, get_analysis_version(&source, &lens));
    // `Enum.GetValues<CanonLog3Mp4Gamut>()`.
    for gamut in [CanonLog3Mp4Gamut::Bt709, CanonLog3Mp4Gamut::Bt2020] {
        let recorded = MediaInfo { recorded_canon_log3_mp4_gamut: Some(gamut), ..source.clone() };
        assert_eq!(12, get_analysis_version(&recorded, &lens));
        assert_eq!(0, get_analysis_version(&recorded, &FactoryLensModel { is_eos_r5c: false, ..lens.clone() }));
    }
}
