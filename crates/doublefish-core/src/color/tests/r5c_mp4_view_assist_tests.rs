//! Port of tests/DoubleFish.Core.Tests/Color/R5CMp4ViewAssistTests.cs.

use super::r5c_avc_vertical_filter_tests::DotnetRandom;
use crate::api::{BuiltInColorTransform, CanonLog3Mp4Gamut, ColorTransform, MediaInfo, Rational};
use crate::color::numeric;
use crate::color::r5c_mp4_view_assist::R5CMp4ViewAssist;
use crate::color::Error;
use crate::{CancellationToken, TimeSpan};

fn text(value: &str) -> Option<String> {
    Some(value.to_string())
}

fn to_words(bytes: &[u8]) -> Vec<u16> {
    bytes.chunks_exact(2).map(|pair| u16::from_le_bytes([pair[0], pair[1]])).collect()
}

fn to_bytes(words: &[u16]) -> Vec<u8> {
    words.iter().flat_map(|word| word.to_le_bytes()).collect()
}

fn built_in(look: BuiltInColorTransform) -> ColorTransform {
    ColorTransform::from_built_in(look)
}

fn try_create(source: &MediaInfo, color: &ColorTransform) -> Option<&'static R5CMp4ViewAssist> {
    R5CMp4ViewAssist::try_create(source, Some(color))
}

/// `SyntheticClip.Info("clip.MP4", width, 2160)` with the colour of the C# `MakeSource`.
fn make_source(transfer: Option<&str>, width: i32) -> MediaInfo {
    let log3 = transfer.is_none();
    MediaInfo {
        path: "clip.MP4".to_string(),
        width,
        height: 2160,
        frame_rate: Rational::new(30000, 1001),
        duration: TimeSpan::from_seconds(1.0),
        has_audio: false,
        video_codec: "h264".to_string(),
        pixel_format: if log3 { "yuvj420p" } else { "yuv420p" }.to_string(),
        bit_depth: 8,
        color_range: text(if log3 { "pc" } else { "tv" }),
        color_matrix: text(if log3 { "bt709" } else { "bt2020nc" }),
        color_primaries: if log3 { None } else { text("bt2020") },
        color_transfer: transfer.map(str::to_string),
        has_recorded_canon_log3: log3,
        has_recorded_canon_log3_cinema_gamut: log3,
        ..MediaInfo::default()
    }
}

fn hevc(source: MediaInfo) -> MediaInfo {
    MediaInfo { video_codec: "hevc".to_string(), pixel_format: "yuv422p10le".to_string(), bit_depth: 10, ..source }
}

fn make_log3_hevc(look: BuiltInColorTransform, width: i32, height: i32) -> MediaInfo {
    let cinema = look == BuiltInColorTransform::CanonLog3CinemaGamutViewAssist;
    let bt2020 = look == BuiltInColorTransform::CanonLog3Rec2020ViewAssist;
    MediaInfo {
        height,
        color_primaries: if cinema { None } else { text(if bt2020 { "bt2020" } else { "bt709" }) },
        color_matrix: text(if bt2020 { "bt2020nc" } else { "bt709" }),
        has_recorded_canon_log3_cinema_gamut: cinema,
        recorded_canon_log3_mp4_gamut: if cinema {
            None
        } else if bt2020 {
            Some(CanonLog3Mp4Gamut::Bt2020)
        } else {
            Some(CanonLog3Mp4Gamut::Bt709)
        },
        ..hevc(make_source(None, width))
    }
}

#[test]
fn selects_only_the_matching_avc_profile_and_transform() {
    for (look, transfer, width) in [
        (BuiltInColorTransform::Bt2020PqToRec709, Some("smpte2084"), 3840),
        (BuiltInColorTransform::Bt2020HlgToRec709, Some("arib-std-b67"), 4096),
        (BuiltInColorTransform::CanonLog3CinemaGamutViewAssist, None, 3840),
    ] {
        let source = make_source(transfer, width);
        let color = built_in(look);
        assert!(try_create(&source, &color).is_some());
        assert!(try_create(&source, &ColorTransform::none()).is_none());
        assert!(try_create(&source, &ColorTransform::from_cube_lut("look.cube").unwrap()).is_none());
        assert!(try_create(&MediaInfo { width: 1920, ..source.clone() }, &color).is_none());
        assert!(try_create(&MediaInfo { video_codec: "hevc".to_string(), ..source.clone() }, &color).is_none());
        assert!(try_create(&MediaInfo { color_transfer: text("bt709"), ..source.clone() }, &color).is_none());
        assert!(try_create(&MediaInfo { color_range: None, ..source.clone() }, &color).is_none());

        let other = built_in(if look == BuiltInColorTransform::Bt2020PqToRec709 {
            BuiltInColorTransform::Bt2020HlgToRec709
        } else {
            BuiltInColorTransform::Bt2020PqToRec709
        });
        assert!(try_create(&source, &other).is_none());
    }
}

#[test]
fn selects_the_verified_ten_bit_hevc_hdr_response() {
    for (look, transfer) in [
        (BuiltInColorTransform::Bt2020PqToRec709, "smpte2084"),
        (BuiltInColorTransform::Bt2020HlgToRec709, "arib-std-b67"),
    ] {
        let source = hevc(make_source(Some(transfer), 3840));
        let color = built_in(look);
        let assist = try_create(&source, &color);

        assert!(assist.is_some());
        assert!(assist.unwrap().create_converter(&source, &CancellationToken::none()).is_some());
        assert!(try_create(&MediaInfo { color_range: text("pc"), ..source.clone() }, &color).is_none());
        assert!(try_create(&MediaInfo { has_recorded_canon_log3: true, ..source.clone() }, &color).is_none());
    }
}

#[test]
fn selects_only_the_recorded_ten_bit_hevc_log3_gamut() {
    for (look, width, height) in [
        (BuiltInColorTransform::CanonLog3CinemaGamutViewAssist, 3840, 2160),
        (BuiltInColorTransform::CanonLog3CinemaGamutViewAssist, 8192, 4320),
        (BuiltInColorTransform::CanonLog3Rec709ViewAssist, 3840, 2160),
        (BuiltInColorTransform::CanonLog3Rec2020ViewAssist, 3840, 2160),
    ] {
        let source = make_log3_hevc(look, width, height);
        let color = built_in(look);
        let assist = try_create(&source, &color);

        assert!(assist.is_some());
        assert!(assist.unwrap().create_converter(&source, &CancellationToken::none()).is_some());
        assert!(try_create(&MediaInfo { color_range: text("tv"), ..source.clone() }, &color).is_none());
        assert!(try_create(&source, &ColorTransform::none()).is_none());

        let other = if look == BuiltInColorTransform::CanonLog3Rec709ViewAssist {
            BuiltInColorTransform::CanonLog3Rec2020ViewAssist
        } else {
            BuiltInColorTransform::CanonLog3Rec709ViewAssist
        };
        assert!(try_create(&source, &built_in(other)).is_none());
    }
}

#[test]
fn packs_display_codes_in_the_high_byte_and_preserves_the_neutral_axis() {
    for (look, transfer) in [
        (BuiltInColorTransform::Bt2020PqToRec709, Some("smpte2084")),
        (BuiltInColorTransform::Bt2020HlgToRec709, Some("arib-std-b67")),
        (BuiltInColorTransform::CanonLog3CinemaGamutViewAssist, None),
    ] {
        let source = make_source(transfer, 3840);
        let assist = try_create(&source, &built_in(look)).unwrap();
        const BLACK: u16 = 0;
        const MIDDLE: u16 = 1 << 15;
        let white: u16 = if transfer.is_none() { 4095 << 4 } else { 1023 << 6 };
        let input = [BLACK, MIDDLE, white, BLACK, MIDDLE, white, BLACK, MIDDLE, white];
        let mut frame = to_bytes(&input);
        let none = CancellationToken::none();

        assist.apply_in_place(&mut frame, 3, 1, &none, false).unwrap();

        let result = to_words(&frame);
        assert_eq!(0, result[0]);
        assert_eq!(255 << 8, result[2]);
        assert_eq!(result[1], result[4]);
        assert_eq!(result[1], result[7]);
        assert!((120..=180).contains(&(i32::from(result[1]) >> 8)), "{}", result[1]);
        for value in &result {
            assert_eq!(0, value & 255);
        }
        assert!(matches!(assist.apply_in_place(&mut frame, 2, 1, &none, false), Err(Error::Argument(_))));
    }
}

#[test]
fn wide_rows_use_the_same_display_codes_as_single_pixels() {
    for (look, transfer) in [
        (BuiltInColorTransform::Bt2020PqToRec709, Some("smpte2084")),
        (BuiltInColorTransform::Bt2020HlgToRec709, Some("arib-std-b67")),
        (BuiltInColorTransform::CanonLog3CinemaGamutViewAssist, None),
    ] {
        let assist = try_create(&make_source(transfer, 3840), &built_in(look)).unwrap();
        const WIDTH: usize = 35;
        const HEIGHT: usize = 2;
        const PIXELS: usize = WIDTH * HEIGHT;
        let mut random = DotnetRandom::new(8831);
        let shift = if transfer.is_none() { 4 } else { 6 };
        let samples: Vec<u16> =
            (0..3 * PIXELS).map(|_| (random.next(1 << (16 - shift)) << shift) as u16).collect();
        let mut frame = to_bytes(&samples);
        let mut reference = vec![0_u16; samples.len()];
        let none = CancellationToken::none();
        for index in 0..PIXELS {
            let pixel: Vec<u16> = (0..3).map(|component| samples[component * PIXELS + index]).collect();
            let mut individual = to_bytes(&pixel);
            assist.apply_in_place(&mut individual, 1, 1, &none, false).unwrap();
            let pixel = to_words(&individual);
            for component in 0..3 {
                reference[component * PIXELS + index] = pixel[component];
            }
        }

        assist.apply_in_place(&mut frame, WIDTH as i32, HEIGHT as i32, &none, false).unwrap();

        assert_eq!(reference, to_words(&frame));
    }
}

#[test]
fn avc_log3_reconstruction_keeps_twelve_bit_rgb_for_display_assist() {
    let source = make_source(None, 3840);
    let assist = try_create(&source, &built_in(BuiltInColorTransform::CanonLog3CinemaGamutViewAssist));
    assert!(assist.is_some());
    let converter = assist.unwrap().create_converter(&source, &CancellationToken::none());
    assert!(converter.is_some());
    let converter = converter.unwrap();
    let pixels = (source.width * source.height) as usize;
    let mut yuv = vec![0_u8; converter.source_frame_bytes()];
    yuv[..pixels].fill(128);
    yuv[pixels..pixels + pixels / 4].fill(130);
    yuv[pixels + pixels / 4..].fill(126);
    let mut rgb = vec![0_u8; converter.destination_frame_bytes()];

    converter.convert(&yuv, &mut rgb).unwrap();

    // The two fractional channels distinguish a twelve-bit CSC from widened ten-bit words.
    let word = |index: usize| i32::from(u16::from_le_bytes([rgb[2 * index], rgb[2 * index + 1]]));
    assert_eq!(2062 << 4, word(0));
    assert_eq!(2130 << 4, word(pixels));
    assert_eq!(2012 << 4, word(2 * pixels));
}

#[test]
fn full_display_precision_preserves_preview_high_bytes_and_matches_scalar_packing() {
    for (look, transfer, shift) in [
        (BuiltInColorTransform::Bt2020PqToRec709, Some("smpte2084"), 6),
        (BuiltInColorTransform::Bt2020HlgToRec709, Some("arib-std-b67"), 6),
        (BuiltInColorTransform::CanonLog3CinemaGamutViewAssist, None, 4),
        (BuiltInColorTransform::CanonLog3Rec709ViewAssist, None, 4),
        (BuiltInColorTransform::CanonLog3Rec2020ViewAssist, None, 4),
    ] {
        let source = match transfer {
            None => make_log3_hevc(look, 3840, 2160),
            Some(_) => hevc(make_source(transfer, 3840)),
        };
        let assist = try_create(&source, &built_in(look)).unwrap();
        const WIDTH: usize = 35;
        let mut random = DotnetRandom::new(56993);
        let input: Vec<u16> = (0..3 * WIDTH).map(|_| (random.next(1 << (16 - shift)) << shift) as u16).collect();
        let mut preview = to_bytes(&input);
        let mut precise = preview.clone();
        let none = CancellationToken::none();

        assist.apply_in_place(&mut preview, WIDTH as i32, 1, &none, false).unwrap();
        assist.apply_in_place(&mut precise, WIDTH as i32, 1, &none, true).unwrap();

        let preview_codes = to_words(&preview);
        let precise_codes = to_words(&precise);
        let (decode, tone, gamut) = assist.get_device_preview_response();
        assert_eq!(1 << (16 - shift), decode.len());
        assert_eq!(if shift == 4 { 4.0_f32 } else { 1.0_f32 }, gamut[9]);
        for x in 0..WIDTH {
            let pixel: Vec<u16> = (0..3).map(|channel| input[channel * WIDTH + x]).collect();
            let mut one_pixel = to_bytes(&pixel);
            assist.apply_in_place(&mut one_pixel, 1, 1, &none, true).unwrap();
            let pixel = to_words(&one_pixel);
            let green = decode[usize::from(input[x] >> shift)];
            let blue = decode[usize::from(input[WIDTH + x] >> shift)];
            let red = decode[usize::from(input[2 * WIDTH + x] >> shift)];
            for channel in 0..3 {
                let index = channel * WIDTH + x;
                let row = (channel + 1) % 3 * 3;
                let linear = gamut[row] * red + gamut[row + 1] * green + gamut[row + 2] * blue;
                let position = numeric::clamp_f32(linear, 0.0, (tone.len() - 1) as f32).round_ties_even() as i32;
                assert_eq!(i32::from(preview_codes[index]) >> 8, i32::from(tone[position as usize]));
                assert_eq!(pixel[channel], precise_codes[index]);
                assert_eq!(preview_codes[index], precise_codes[index] & 65280);
                assert_eq!(0, precise_codes[index] & ((1 << shift) - 1));
            }
        }
        assert!(precise_codes.iter().any(|code| (code & 255) != 0));
    }
}

#[test]
fn recorded_hevc_log3_uses_measured_twelve_bit_display_stages() {
    for look in [
        BuiltInColorTransform::CanonLog3CinemaGamutViewAssist,
        BuiltInColorTransform::CanonLog3Rec709ViewAssist,
        BuiltInColorTransform::CanonLog3Rec2020ViewAssist,
    ] {
        let source = make_log3_hevc(look, 3840, 2160);
        let assist = try_create(&source, &built_in(look));
        assert!(assist.is_some());
        const WIDTH: i32 = 9;
        let input: [u16; 27] = [
            0, 512, 1023, 1983, 2820, 1660, 1761, 1050, 1997, 0, 512, 1023, 1854, 3190, 1530, 1860, 400, 2011, 0, 512,
            1023, 2301, 2490, 1581, 1574, 4095, 2018,
        ];
        let expected: [u16; 27] = match look {
            BuiltInColorTransform::CanonLog3Rec709ViewAssist => [
                0, 0, 59, 160, 219, 129, 139, 62, 161, 0, 0, 59, 148, 237, 115, 149, 0, 162, 0, 0, 59, 185, 199, 121,
                120, 255, 163,
            ],
            BuiltInColorTransform::CanonLog3Rec2020ViewAssist => [
                0, 0, 59, 155, 221, 130, 141, 0, 161, 0, 0, 59, 146, 238, 113, 150, 0, 162, 0, 0, 59, 196, 161, 115,
                101, 255, 164,
            ],
            _ => [
                0, 0, 59, 155, 214, 134, 139, 0, 160, 0, 0, 59, 140, 242, 108, 153, 0, 162, 0, 0, 59, 200, 116, 113,
                90, 255, 164,
            ],
        };
        let shifted: Vec<u16> = input.iter().map(|value| value << 4).collect();
        let mut frame = to_bytes(&shifted);

        assist.unwrap().apply_in_place(&mut frame, WIDTH, 1, &CancellationToken::none(), false).unwrap();

        let expected: Vec<u16> = expected.iter().map(|value| value << 8).collect();
        assert_eq!(expected, to_words(&frame), "{look:?}");
    }
}
