//! Port of tests/DoubleFish.Core.Tests/Calibration/Mp4StabilizationLumaTests.cs.

use crate::api::{CalibrationSource, CanonLog3Mp4Gamut, FactoryLensModel, MediaInfo};
use crate::calibration::factory_lens_defaults;
use crate::calibration::tests::synthetic_clip;
use crate::color::log_curves;
use crate::corrections::mp4_stabilization_luma::{decode, get_transfer, Transfer};

#[test]
fn decodes_limited_range_luma_at_observed_float_precision() {
    for (sample, expected_bits) in [
        (64, 0x0000_0000_u32),
        (65, 0x3985_0021),
        (134, 0x3c91_7825),
        (135, 0x3c93_18c7),
        (400, 0x3e24_6dc8),
        (939, 0x3f7f_68d2),
        (940, 0x3f80_0000),
        (1023, 0x3f80_0000),
    ] {
        assert_eq!(expected_bits, decode(sample, Transfer::Bt709).to_bits(), "sample {sample}");
    }
}

#[test]
fn normalizes_and_clips_codes_before_applying_the_canon_log3_inverse() {
    for (sample, signal) in [(54, 0.0_f32), (64, 0.0), (502, 0.5), (940, 1.0), (1023, 1.0)] {
        assert_eq!(
            log_curves::decode_canon_log3_camera_luma(signal),
            decode(sample, Transfer::CanonLog3),
            "sample {sample}"
        );
    }
}

#[test]
fn matches_observed_full_range_canon_log3_tracking_luma() {
    for (sample, expected_bits) in [
        (123, 0xbb22_24f8_u32),
        (125, 0xbac2_92b0),
        (502, 0x3f1a_e39f),
        (940, 0x411c_5fc5),
        (1023, 0x4182_628c),
    ] {
        assert_eq!(expected_bits, decode(sample, Transfer::CanonLog3Full).to_bits(), "sample {sample}");
        assert_eq!(expected_bits, decode(sample, Transfer::CanonLog3FullAvc).to_bits(), "sample {sample}");
    }
}

#[test]
fn matches_observed_hdr_tracking_transfers() {
    for (sample, pq_bits, hlg_bits) in [
        (63, 0x3544_36e8_u32, 0x0000_0000_u32),
        (400, 0x3dda_1d8c, 0x3d48_de02),
        (502, 0x3df0_8ed9, 0x3daa_aaab),
        (503, 0x3df0_c204, 0x3dab_72cf),
        (1023, 0x3e19_8b4d, 0x3f80_0001),
    ] {
        assert_eq!(pq_bits, decode(sample, Transfer::Pq).to_bits(), "sample {sample}");
        assert_eq!(hlg_bits, decode(sample, Transfer::Hlg).to_bits(), "sample {sample}");
    }
}

fn text(value: &str) -> Option<String> {
    Some(value.to_string())
}

#[test]
fn selects_only_the_observed_r5c_mp4_profiles_and_geometries() {
    let source = MediaInfo {
        video_codec: "hevc".to_string(),
        bit_depth: 10,
        pixel_format: "yuv422p10le".to_string(),
        color_range: text("tv"),
        color_matrix: text("bt709"),
        color_transfer: text("bt709"),
        color_primaries: text("bt709"),
        has_matching_video_frame_rates: true,
        reported_video_frame_count: Some(990),
        ..synthetic_clip::info("clip.MP4", 3840, 2160)
    };
    let lens = FactoryLensModel {
        source: CalibrationSource::ClipMetadata,
        is_eos_r5c: true,
        ..factory_lens_defaults::create_model(
            factory_lens_defaults::rf_52mm_dual_fisheye(),
            source.width,
            source.height,
            None,
            None,
        )
        .unwrap()
    };
    let pixel_format = |source: &MediaInfo, format: &str| MediaInfo { pixel_format: format.to_string(), ..source.clone() };
    let size = |source: &MediaInfo, width: i32, height: i32| MediaInfo { width, height, ..source.clone() };

    assert_eq!(Some(Transfer::Bt709), get_transfer(&source, &lens));
    assert_eq!(Some(Transfer::Bt709), get_transfer(&pixel_format(&source, "yuv420p10le"), &lens));
    let avc = MediaInfo {
        video_codec: "h264".to_string(),
        bit_depth: 8,
        pixel_format: "yuv420p".to_string(),
        ..source.clone()
    };
    assert_eq!(Some(Transfer::Bt709Avc), get_transfer(&avc, &lens));
    assert_eq!(Some(Transfer::Bt709Avc), get_transfer(&MediaInfo { width: 4096, ..avc.clone() }, &lens));
    assert_eq!(None, get_transfer(&pixel_format(&avc, "yuv422p"), &lens));
    assert_eq!(None, get_transfer(&size(&avc, 8192, 4320), &lens));
    assert_eq!(None, get_transfer(&MediaInfo { color_range: text("pc"), ..source.clone() }, &lens));
    assert_eq!(None, get_transfer(&MediaInfo { color_transfer: text("smpte2084"), ..source.clone() }, &lens));
    assert_eq!(None, get_transfer(&MediaInfo { reported_video_frame_count: None, ..source.clone() }, &lens));
    assert_eq!(None, get_transfer(&source, &FactoryLensModel { is_eos_r5c: false, ..lens.clone() }));
    assert_eq!(
        None,
        get_transfer(&source, &FactoryLensModel { source: CalibrationSource::LensDefault, ..lens.clone() })
    );

    let log3 = MediaInfo { has_recorded_canon_log3: true, ..source.clone() };
    assert_eq!(Some(Transfer::CanonLog3), get_transfer(&log3, &lens));
    assert_eq!(Some(Transfer::CanonLog3), get_transfer(&pixel_format(&log3, "yuv420p10le"), &lens));
    assert_eq!(None, get_transfer(&MediaInfo { has_recorded_canon_log3: true, ..avc.clone() }, &lens));
    assert_eq!(None, get_transfer(&MediaInfo { color_range: text("pc"), ..log3.clone() }, &lens));
    assert_eq!(None, get_transfer(&MediaInfo { color_matrix: text("bt2020nc"), ..log3.clone() }, &lens));

    let full_log3 = MediaInfo { color_range: text("pc"), color_transfer: None, color_primaries: None, ..log3.clone() };
    assert_eq!(Some(Transfer::CanonLog3Full), get_transfer(&full_log3, &lens));
    assert_eq!(Some(Transfer::CanonLog3Full), get_transfer(&pixel_format(&full_log3, "yuv420p10le"), &lens));
    assert_eq!(None, get_transfer(&MediaInfo { has_recorded_canon_log3: false, ..full_log3.clone() }, &lens));
    assert_eq!(None, get_transfer(&MediaInfo { color_matrix: text("bt2020nc"), ..full_log3.clone() }, &lens));
    assert_eq!(
        Some(Transfer::CanonLog3Full),
        get_transfer(
            &MediaInfo {
                color_primaries: text("bt709"),
                recorded_canon_log3_mp4_gamut: Some(CanonLog3Mp4Gamut::Bt709),
                ..full_log3.clone()
            },
            &lens
        )
    );
    assert_eq!(
        Some(Transfer::CanonLog3Full),
        get_transfer(
            &MediaInfo {
                color_primaries: text("bt2020"),
                color_matrix: text("bt2020nc"),
                recorded_canon_log3_mp4_gamut: Some(CanonLog3Mp4Gamut::Bt2020),
                ..full_log3.clone()
            },
            &lens
        )
    );
    let wide_full_log3 =
        MediaInfo { width: 8192, height: 4320, pixel_format: "yuv420p10le".to_string(), ..full_log3.clone() };
    assert_eq!(Some(Transfer::CanonLog3Full), get_transfer(&wide_full_log3, &lens));
    assert_eq!(Some(Transfer::CanonLog3Full), get_transfer(&pixel_format(&wide_full_log3, "yuv422p10le"), &lens));
    assert_eq!(None, get_transfer(&MediaInfo { has_recorded_canon_log3: false, ..wide_full_log3.clone() }, &lens));
    assert_eq!(
        None,
        get_transfer(&full_log3, &FactoryLensModel { source: CalibrationSource::LensDefault, ..lens.clone() })
    );

    let avc_log3 = MediaInfo {
        video_codec: "h264".to_string(),
        bit_depth: 8,
        pixel_format: "yuvj420p".to_string(),
        has_recorded_canon_log3_cinema_gamut: true,
        ..full_log3.clone()
    };
    assert_eq!(Some(Transfer::CanonLog3FullAvc), get_transfer(&avc_log3, &lens));
    assert_eq!(Some(Transfer::CanonLog3FullAvc), get_transfer(&pixel_format(&avc_log3, "yuv420p"), &lens));
    assert_eq!(
        None,
        get_transfer(&MediaInfo { has_recorded_canon_log3_cinema_gamut: false, ..avc_log3.clone() }, &lens)
    );
    assert_eq!(None, get_transfer(&MediaInfo { color_range: text("tv"), ..avc_log3.clone() }, &lens));
    assert_eq!(None, get_transfer(&MediaInfo { color_primaries: text("bt709"), ..avc_log3.clone() }, &lens));
    assert_eq!(
        None,
        get_transfer(
            &MediaInfo { color_primaries: text("bt2020"), color_matrix: text("bt2020nc"), ..avc_log3.clone() },
            &lens
        )
    );
    assert_eq!(Some(Transfer::CanonLog3FullAvc), get_transfer(&MediaInfo { width: 4096, ..avc_log3.clone() }, &lens));

    let hdr = MediaInfo {
        color_transfer: text("smpte2084"),
        color_matrix: text("bt2020nc"),
        color_primaries: text("bt2020"),
        ..source.clone()
    };
    let hlg = |source: &MediaInfo| MediaInfo { color_transfer: text("arib-std-b67"), ..source.clone() };
    assert_eq!(Some(Transfer::Pq), get_transfer(&hdr, &lens));
    assert_eq!(Some(Transfer::Hlg), get_transfer(&hlg(&hdr), &lens));
    assert_eq!(None, get_transfer(&MediaInfo { has_recorded_canon_log3: true, ..hdr.clone() }, &lens));
    assert_eq!(None, get_transfer(&MediaInfo { color_range: text("pc"), ..hdr.clone() }, &lens));
    assert_eq!(None, get_transfer(&MediaInfo { color_matrix: text("bt2020c"), ..hdr.clone() }, &lens));

    let avc_hdr = MediaInfo {
        video_codec: "h264".to_string(),
        bit_depth: 8,
        pixel_format: "yuv420p".to_string(),
        ..hdr.clone()
    };
    assert_eq!(Some(Transfer::Pq), get_transfer(&avc_hdr, &lens));
    assert_eq!(Some(Transfer::Hlg), get_transfer(&hlg(&avc_hdr), &lens));
    assert_eq!(Some(Transfer::Pq), get_transfer(&MediaInfo { width: 4096, ..avc_hdr.clone() }, &lens));
    assert_eq!(None, get_transfer(&size(&avc_hdr, 1920, 1080), &lens));
    assert_eq!(None, get_transfer(&MediaInfo { color_range: text("pc"), ..avc_hdr.clone() }, &lens));
    assert_eq!(None, get_transfer(&MediaInfo { color_matrix: text("bt709"), ..avc_hdr.clone() }, &lens));
    assert_eq!(None, get_transfer(&MediaInfo { has_recorded_canon_log3: true, ..avc_hdr.clone() }, &lens));
    assert_eq!(None, get_transfer(&avc_hdr, &FactoryLensModel { is_eos_r5c: false, ..lens.clone() }));

    let wide = MediaInfo { width: 8192, height: 4320, pixel_format: "yuv420p10le".to_string(), ..source.clone() };
    assert_eq!(Some(Transfer::Bt709), get_transfer(&pixel_format(&wide, "yuv422p10le"), &lens));
    assert_eq!(Some(Transfer::Bt709), get_transfer(&MediaInfo { width: 7680, ..wide.clone() }, &lens));
    assert_eq!(Some(Transfer::Bt709), get_transfer(&MediaInfo { width: 4096, ..source.clone() }, &lens));
    assert_eq!(None, get_transfer(&size(&source, 4096, 2048), &lens));
    assert_eq!(
        Some(Transfer::CanonLog3),
        get_transfer(&MediaInfo { has_recorded_canon_log3: true, ..wide.clone() }, &lens)
    );
    assert_eq!(
        Some(Transfer::CanonLog3),
        get_transfer(
            &MediaInfo { has_recorded_canon_log3: true, pixel_format: "yuv422p10le".to_string(), ..wide.clone() },
            &lens
        )
    );
    assert_eq!(
        Some(Transfer::Pq),
        get_transfer(
            &MediaInfo { width: wide.width, height: wide.height, pixel_format: wide.pixel_format.clone(), ..hdr.clone() },
            &lens
        )
    );
    assert_eq!(Some(Transfer::Pq), get_transfer(&size(&hdr, wide.width, wide.height), &lens));
}
