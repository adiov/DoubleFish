//! Port of tests/DoubleFish.Core.Tests/Color/R5CMp4RgbConverterTests.cs.

use crate::api::{CanonLog3Mp4Gamut, ColorTransform, MediaInfo, Rational};
use crate::color::r5c_mp4_rgb_converter::R5CMp4RgbConverter;
use crate::color::Error;
use crate::{CancellationToken, TimeSpan};

fn text(value: &str) -> Option<String> {
    Some(value.to_string())
}

/// `R5CMp4RgbConverter.TryCreate` with the C# defaults of the three flags written out.
fn try_create(
    source: &MediaInfo,
    color: &ColorTransform,
    promote_sdr_avc: bool,
    preview_rgb24: bool,
) -> Option<R5CMp4RgbConverter> {
    R5CMp4RgbConverter::try_create(source, color, &CancellationToken::none(), promote_sdr_avc, preview_rgb24, false)
}

fn create(source: &MediaInfo) -> Option<R5CMp4RgbConverter> {
    try_create(source, &ColorTransform::none(), false, false)
}

fn to_words(bytes: &[u8]) -> Vec<u16> {
    bytes.chunks_exact(2).map(|pair| u16::from_le_bytes([pair[0], pair[1]])).collect()
}

fn to_bytes(words: &[u16]) -> Vec<u8> {
    words.iter().flat_map(|word| word.to_le_bytes()).collect()
}

fn convert(input: &MediaInfo, yuv: &[u8]) -> Vec<u16> {
    let converter = create(input).unwrap();
    let mut destination = vec![0_u8; converter.destination_frame_bytes()];
    converter.convert(yuv, &mut destination).unwrap();
    to_words(&destination)
}

fn clip(codec: &str, format: &str, bit_depth: i32, width: i32, height: i32) -> MediaInfo {
    MediaInfo {
        path: "clip.mp4".to_string(),
        width,
        height,
        frame_rate: Rational::new(60000, 1001),
        duration: TimeSpan::from_seconds(1.0),
        video_codec: codec.to_string(),
        pixel_format: format.to_string(),
        bit_depth,
        color_range: text("tv"),
        color_matrix: text("bt709"),
        color_primaries: text("bt709"),
        color_transfer: text("bt709"),
        has_audio: false,
        ..MediaInfo::default()
    }
}

fn log3_clip(pixel_format: &str) -> MediaInfo {
    MediaInfo {
        color_range: text("pc"),
        color_primaries: None,
        color_transfer: None,
        has_recorded_canon_log3: true,
        ..clip("hevc", pixel_format, 10, 4, 4)
    }
}

#[test]
fn h264_uses_eight_bit_rgb_and_nearest_even_vertical_chroma() {
    let yuv: [u8; 12] = [16, 235, 128, 130, 128, 130, 0, 255, 128, 134, 128, 144];
    let expected: [u16; 24] = [
        0, 65280, 32768, 33280, 31488, 32000, 0, 65280, 0, 65280, 34560, 35072, 35584, 36096, 0, 65280, 0, 65280,
        35328, 35840, 38912, 39424, 2560, 65280,
    ];

    assert_eq!(expected.to_vec(), convert(&clip("h264", "yuv420p", 8, 2, 4), &yuv));
}

#[test]
fn hevc_422_expands_luma_and_chroma_before_the_matrix() {
    let yuv: [u16; 12] = [63, 64, 502, 940, 941, 1023, 64, 612, 960, 960, 612, 64];
    let expected: [u16; 18] =
        [0, 0, 27968, 60672, 65472, 65472, 0, 0, 46336, 65472, 65472, 65472, 51520, 51520, 44288, 65472, 13888, 13888];

    let source = clip("hevc", "yuv422p10le", 10, 6, 1);
    assert_eq!(1, create(&source).unwrap().matrix_coefficients());
    assert_eq!(expected.to_vec(), convert(&source, &to_bytes(&yuv)));
}

#[test]
fn hevc_packed_preview_uses_the_high_bytes_of_the_same_rgb_planes() {
    for (format, log3) in [("yuv420p10le", false), ("yuv422p10le", false), ("yuv422p10le", true)] {
        const WIDTH: usize = 6;
        const HEIGHT: usize = 4;
        const PIXELS: usize = WIDTH * HEIGHT;
        let base = if log3 { log3_clip(format) } else { clip("hevc", format, 10, WIDTH as i32, HEIGHT as i32) };
        let source = MediaInfo { width: WIDTH as i32, height: HEIGHT as i32, ..base };
        let converter = try_create(&source, &ColorTransform::none(), false, true).unwrap();
        let samples: Vec<u16> =
            (0..converter.source_frame_bytes() / 2).map(|i| ((491 + 179 * i) % 1024) as u16).collect();
        let yuv = to_bytes(&samples);

        let mut planar = vec![0_u8; converter.destination_frame_bytes()];
        let mut packed = vec![0_u8; PIXELS * 3];
        converter.convert(&yuv, &mut planar).unwrap();
        converter.convert_packed_rgb24(&yuv, &mut packed).unwrap();

        let planes = to_words(&planar);
        for i in 0..PIXELS {
            assert_eq!((planes[2 * PIXELS + i] >> 8) as u8, packed[3 * i]);
            assert_eq!((planes[i] >> 8) as u8, packed[3 * i + 1]);
            assert_eq!((planes[PIXELS + i] >> 8) as u8, packed[3 * i + 2]);
        }
    }
}

#[test]
fn hevc_hdr_keeps_its_transfer_and_uses_the_measured_bt2020_matrix() {
    for transfer in ["smpte2084", "arib-std-b67"] {
        let yuv: [u16; 32] = [
            0, 63, 64, 65, 502, 940, 941, 1023, 118, 234, 457, 513, 530, 550, 600, 616, 0, 64, 612, 1023, 512, 641,
            349, 940, 960, 64, 612, 512, 737, 490, 761, 90,
        ];
        let expected: [u16; 48] = [
            0, 0, 24128, 24192, 27392, 60096, 60096, 60096, 0, 3392, 28800, 32960, 26432, 27968, 52544, 53760, 0, 0, 0,
            0, 46464, 65472, 65472, 65472, 4032, 12736, 47104, 51264, 12288, 13824, 65472, 65472, 48256, 48256, 0, 0,
            43520, 65472, 65472, 65472, 28160, 36864, 26944, 31104, 61632, 63168, 0, 0,
        ];
        let source = MediaInfo {
            color_primaries: text("bt2020"),
            color_matrix: text("bt2020nc"),
            color_transfer: text(transfer),
            ..clip("hevc", "yuv422p10le", 10, 8, 2)
        };
        assert_eq!(9, create(&source).unwrap().matrix_coefficients());
        assert_eq!(expected.to_vec(), convert(&source, &to_bytes(&yuv)));
    }
}

#[test]
fn hevc_420_matches_mirrored_chroma_siting_and_replicates_boundaries() {
    let yuv: [u16; 24] = [
        0, 64, 495, 502, 504, 512, 562, 582, 512, 512, 512, 512, 940, 1023, 940, 1023, 512, 800, 246, 512, 512, 612,
        555, 512,
    ];
    let expected: [u16; 48] = [
        512, 512, 30464, 31040, 26368, 26944, 31424, 32896, 33728, 33728, 35904, 35904, 65472, 65472, 65344, 65344, 0,
        0, 41792, 42368, 65472, 65472, 62784, 64256, 11008, 11008, 0, 0, 56320, 56320, 65472, 65472, 0, 0, 34688,
        35264, 42496, 43072, 48256, 49728, 40320, 40320, 36928, 36928, 65472, 65472, 65088, 65088,
    ];

    assert_eq!(expected.to_vec(), convert(&clip("hevc", "yuv420p10le", 10, 2, 8), &to_bytes(&yuv)));
}

#[test]
fn full_range_log3_hevc_422_uses_floored_horizontal_chroma_and_keeps_the_range() {
    let yuv: [u16; 32] = [
        0, 63, 64, 65, 502, 600, 940, 941, 0, 63, 64, 65, 502, 600, 940, 1023, 512, 515, 512, 515, 518, 521, 518, 521,
        512, 509, 512, 509, 504, 501, 504, 501,
    ];
    let expected: [u16; 48] = [
        0, 4096, 4160, 4224, 32128, 38464, 60224, 60288, 192, 4224, 4288, 4352, 32320, 38592, 60352, 65472, 0, 4160,
        4480, 4544, 32128, 38528, 60544, 60608, 704, 4864, 5184, 5248, 32832, 39232, 61248, 65472, 0, 3840, 3776, 3840,
        32128, 38208, 59840, 59904, 0, 3008, 3008, 3072, 31296, 37376, 59072, 64384,
    ];
    let source = log3_clip("yuv422p10le");
    assert_eq!(1, create(&source).unwrap().matrix_coefficients());
    assert_eq!(expected.to_vec(), convert(&source, &to_bytes(&yuv)));
}

#[test]
fn full_range_log3_hevc_420_combines_vertical_and_horizontal_reconstruction() {
    let yuv: [u16; 24] = [
        0, 63, 64, 65, 502, 600, 940, 941, 0, 63, 64, 65, 502, 600, 940, 1023, 512, 515, 518, 521, 512, 509, 504, 501,
    ];
    let expected: [u16; 48] = [
        0, 4032, 4096, 4160, 32192, 38464, 60288, 60352, 128, 4224, 4288, 4352, 32320, 38656, 60416, 65472, 0, 4160,
        4480, 4544, 32256, 38656, 60608, 60672, 576, 4736, 5056, 5120, 32832, 39232, 61248, 65472, 128, 3904, 3904,
        3968, 31936, 38016, 59648, 59712, 0, 3200, 3200, 3264, 31232, 37312, 58944, 64256,
    ];
    assert_eq!(expected.to_vec(), convert(&log3_clip("yuv420p10le"), &to_bytes(&yuv)));
}

#[test]
fn recorded_log3_gamut_selects_its_measured_full_range_matrix() {
    for (bt2020, green, red) in [(false, 136_u16, 659_u16), (true, 110, 633)] {
        let source = MediaInfo {
            width: 2,
            height: 1,
            color_primaries: text(if bt2020 { "bt2020" } else { "bt709" }),
            color_matrix: text(if bt2020 { "bt2020nc" } else { "bt709" }),
            recorded_canon_log3_mp4_gamut: Some(if bt2020 { CanonLog3Mp4Gamut::Bt2020 } else { CanonLog3Mp4Gamut::Bt709 }),
            ..log3_clip("yuv422p10le")
        };
        let yuv: [u16; 4] = [256, 256, 512, 768];
        let expected: [u16; 6] = [green << 6, green << 6, 256 << 6, 256 << 6, red << 6, red << 6];

        assert_eq!(expected.to_vec(), convert(&source, &to_bytes(&yuv)));
    }
}

#[test]
fn unsupported_input_keeps_the_general_conversion_path() {
    let source = clip("hevc", "yuv420p10le", 10, 8, 4);
    assert!(create(&source).is_some());
    assert!(create(&MediaInfo { color_transfer: text("smpte2084"), ..source.clone() }).is_none());
    assert!(create(&MediaInfo { has_recorded_canon_log3: true, ..source.clone() }).is_none());
    assert!(create(&MediaInfo { color_range: text("pc"), ..source.clone() }).is_none());
    assert!(create(&MediaInfo { height: 3, ..source.clone() }).is_none());
    assert!(create(&MediaInfo { video_codec: "h264".to_string(), ..source.clone() }).is_none());
    assert!(create(&MediaInfo { width: i32::MAX - 1, ..source.clone() }).is_none());
    assert!(try_create(&source, &ColorTransform::from_cube_lut("custom.cube").unwrap(), false, false).is_none());
    let hdr = MediaInfo {
        color_primaries: text("bt2020"),
        color_matrix: text("bt2020nc"),
        color_transfer: text("smpte2084"),
        ..source.clone()
    };
    assert!(create(&MediaInfo { color_matrix: text("bt2020c"), ..hdr.clone() }).is_none());
    assert!(create(&MediaInfo { color_transfer: text("bt709"), ..hdr.clone() }).is_none());
    assert!(create(&MediaInfo {
        video_codec: "h264".to_string(),
        pixel_format: "yuv420p".to_string(),
        bit_depth: 8,
        ..hdr.clone()
    })
    .is_none());
    let log3 = log3_clip("yuv420p10le");
    assert!(create(&MediaInfo { has_recorded_canon_log3: false, ..log3.clone() }).is_none());
    assert!(create(&MediaInfo { color_primaries: text("bt709"), ..log3.clone() }).is_none());
    assert!(create(&MediaInfo { color_transfer: text("bt709"), ..log3.clone() }).is_none());
    assert!(create(&MediaInfo { color_range: text("tv"), ..log3.clone() }).is_none());
    assert!(create(&MediaInfo {
        video_codec: "h264".to_string(),
        pixel_format: "yuv420p".to_string(),
        bit_depth: 8,
        ..log3.clone()
    })
    .is_none());
}

#[test]
fn conversion_validates_both_frame_buffers() {
    let converter = create(&clip("h264", "yuv420p", 8, 2, 2)).unwrap();
    assert_eq!(6, converter.source_frame_bytes());
    assert_eq!(24, converter.destination_frame_bytes());
    assert!(matches!(converter.convert(&[0_u8; 5], &mut [0_u8; 24]), Err(Error::Argument(_))));
    assert!(matches!(converter.convert(&[0_u8; 6], &mut [0_u8; 23]), Err(Error::Argument(_))));
    // The third C# assertion passes overlapping buffers, which a shared and an exclusive slice
    // cannot be.
}

#[test]
fn native_avc_profiles_keep_their_original_input_size_and_use_ten_bit_rgb() {
    for (transfer, format, matrix) in [
        (Some("bt709"), "yuv420p", 1),
        (Some("smpte2084"), "yuv420p", 9),
        (Some("arib-std-b67"), "yuv420p", 9),
        (None, "yuv420p", 1),
        (None, "yuvj420p", 1),
    ] {
        let log3 = transfer.is_none();
        let sdr = transfer == Some("bt709");
        const WIDTH: usize = 3840;
        const HEIGHT: usize = 2160;
        const PIXELS: usize = WIDTH * HEIGHT;
        let source = MediaInfo {
            color_range: text(if log3 { "pc" } else { "tv" }),
            color_primaries: if log3 { None } else { text(if sdr { "bt709" } else { "bt2020" }) },
            color_matrix: text(if log3 || sdr { "bt709" } else { "bt2020nc" }),
            color_transfer: transfer.map(str::to_string),
            has_recorded_canon_log3: log3,
            has_recorded_canon_log3_cinema_gamut: log3,
            ..clip("h264", format, 8, WIDTH as i32, HEIGHT as i32)
        };
        let converter = try_create(&source, &ColorTransform::none(), true, false).unwrap();
        assert_eq!(matrix, converter.matrix_coefficients());
        let mut yuv = vec![128_u8; PIXELS * 3 / 2];
        assert_eq!(yuv.len(), converter.source_frame_bytes());
        let mut rgb = vec![0_u8; PIXELS * 6];
        yuv[0] = 0;
        converter.convert(&yuv, &mut rgb).unwrap();

        let output = to_words(&rgb);
        assert_eq!(0, output[0]);
        assert_eq!((if log3 { 513_u16 } else { 523 }) << 6, output[1]);
        assert_eq!((if log3 { 518_u16 } else { 523 }) << 6, output[PIXELS + 1]);
        assert_eq!((if log3 { 517_u16 } else { 523 }) << 6, output[output.len() - 1]);
    }
}

#[test]
fn full_range_log3_avc_preview_shares_chroma_where_rgb16_export_interpolates() {
    const WIDTH: usize = 3840;
    const HEIGHT: usize = 2160;
    const PIXELS: usize = WIDTH * HEIGHT;
    let source = MediaInfo {
        video_codec: "h264".to_string(),
        bit_depth: 8,
        width: WIDTH as i32,
        height: HEIGHT as i32,
        has_recorded_canon_log3_cinema_gamut: true,
        ..log3_clip("yuvj420p")
    };
    let preview = try_create(&source, &ColorTransform::none(), true, true).unwrap();
    let export = create(&source).unwrap();
    let mut yuv = vec![128_u8; preview.source_frame_bytes()];
    for row in 0..HEIGHT / 2 {
        yuv[PIXELS + row * WIDTH / 2] = 100;
        yuv[PIXELS + row * WIDTH / 2 + 1] = 150;
    }
    let mut rgb = vec![0_u8; preview.destination_frame_bytes()];
    let blue = |rgb: &[u8], index: usize| -> u16 {
        u16::from_le_bytes([rgb[2 * (PIXELS + index)], rgb[2 * (PIXELS + index) + 1]])
    };

    preview.convert(&yuv, &mut rgb).unwrap();
    assert_eq!(308 << 6, blue(&rgb, 0));
    assert_eq!(308 << 6, blue(&rgb, 1));

    export.convert(&yuv, &mut rgb).unwrap();
    assert_eq!(308 << 6, blue(&rgb, 0));
    assert_eq!(494 << 6, blue(&rgb, 1));
}
