//! Port of the tests of tests/DoubleFish.Core.Tests/Remap/PreciseIntegrationUnitTests.cs that test
//! `precise_decode_size` and `precise_preview` (the rest of that file is in `remap::tests`).

use crate::api::{MediaInfo, ProjectionMode, Rational};
use crate::calibration::{calibrated_settings, factory_lens_defaults};
use crate::ffmpeg::precise_decode_size;
use crate::TimeSpan;

const FRAME_WIDTH: i32 = 3840;
const FRAME_HEIGHT: i32 = 2160;

fn clip() -> MediaInfo {
    MediaInfo {
        path: r"C:\clips\in.mp4".to_string(),
        width: FRAME_WIDTH,
        height: FRAME_HEIGHT,
        frame_rate: Rational::new(30000, 1001),
        duration: TimeSpan::from_seconds(10.0),
        video_codec: "hevc".to_string(),
        pixel_format: "yuv422p10le".to_string(),
        bit_depth: 10,
        has_audio: false,
        ..MediaInfo::default()
    }
}

#[test]
fn decode_size_is_reduced_only_when_the_output_shows_much_less_than_the_source_holds() {
    let clip = clip();
    let design = factory_lens_defaults::create_model(factory_lens_defaults::rf_s_39mm_dual_fisheye(), FRAME_WIDTH, FRAME_HEIGHT, None, None)
        .unwrap();
    let model = calibrated_settings::create(&clip, &design, ProjectionMode::Precise).unwrap().lens_model.unwrap();

    // This lens puts 180 degrees on about 2086 source pixels.
    assert_eq!((FRAME_WIDTH, FRAME_HEIGHT), precise_decode_size::get_decode_size_pixels(&clip, &model, 2048));
    assert_eq!((FRAME_WIDTH, FRAME_HEIGHT), precise_decode_size::get_decode_size_pixels(&clip, &model, 4096));

    let (width, height) = precise_decode_size::get_decode_size_pixels(&clip, &model, 960);
    assert!((1760..=1775).contains(&width), "{width}"); // 3840 x 960 / 2086
    assert!((990..=998).contains(&height), "{height}");

    // Whatever size comes out, the lens model can be scaled to it.
    for eye_size in (2..=1900).step_by(7) {
        let (w, h) = precise_decode_size::get_decode_size_pixels(&clip, &model, eye_size);
        assert_eq!(w, model.scale_to(w, h).unwrap().frame_width_pixels);
    }
}

fn value_after<'a>(arguments: &'a [String], option: &str) -> &'a str {
    &arguments[arguments.iter().position(|argument| argument == option).unwrap_or_else(|| panic!("{option} is missing")) + 1]
}

#[test]
fn preview_decode_command_converts_to_rgb_in_one_named_step() {
    use crate::ffmpeg::precise_preview;

    let arguments =
        precise_preview::build_decode_arguments(&clip(), TimeSpan::from_seconds(1.5), 1767, 994, None, false, "pipe:1", false, None).unwrap();

    let graph = value_after(&arguments, "-filter_complex");
    assert_eq!(
        "[0:v]scale=w=1767:h=994:in_chroma_loc=left:in_color_matrix=bt709:flags=bicubic+accurate_rnd+full_chroma_int,format=gbrp16le[vraw]",
        graph
    );
    assert_eq!("1.5", value_after(&arguments, "-ss"));
    assert_eq!("1", value_after(&arguments, "-frames:v"));
    assert_eq!(["-f", "rawvideo", "-pix_fmt", "gbrp16le", "pipe:1"], arguments[arguments.len() - 5..]);
}

#[test]
fn preview_decode_command_with_lut_shrinks_in_the_clips_own_format_first() {
    use crate::ffmpeg::precise_preview;

    let arguments =
        precise_preview::build_decode_arguments(&clip(), TimeSpan::ZERO, 1767, 994, Some(r"C:\luts\look.cube"), true, "pipe:1", false, None)
            .unwrap();

    let graph = value_after(&arguments, "-filter_complex");
    assert!(
        graph.starts_with(
            "[0:v]scale=w=1767:h=994:flags=bicubic,format=yuv422p10le,setrange=pc,scale=in_range=pc:in_chroma_loc=left:in_color_matrix=bt709,format=gbrp16le,lut3d="
        ),
        "{graph}"
    );
}

#[test]
fn avc_preview_filters_the_full_calibrated_raster_before_reduction() {
    use crate::api::{CalibrationSource, FactoryLensModel};
    use crate::ffmpeg::precise_preview;

    let source = MediaInfo {
        pixel_format: "yuv420p".to_string(),
        video_codec: "h264".to_string(),
        bit_depth: 8,
        color_range: Some("tv".to_string()),
        color_matrix: Some("bt709".to_string()),
        color_transfer: Some("bt709".to_string()),
        color_primaries: Some("bt709".to_string()),
        ..clip()
    };
    let lens = FactoryLensModel {
        is_eos_r5c: true,
        source: CalibrationSource::ClipMetadata,
        ..factory_lens_defaults::create_model(factory_lens_defaults::rf_52mm_dual_fisheye(), source.width, source.height, None, None)
            .unwrap()
    };
    let graph = |source: &MediaInfo, model: &FactoryLensModel| {
        precise_preview::build_video_conversion(source, Some(model), 1767, 994, None, false, false).unwrap()
    };

    let filtered = graph(&source, &lens);
    assert!(filtered.starts_with("pad=iw:ih+4:0:2,fillborders=top=2:bottom=2:mode=smear,convolution="), "{filtered}");
    assert!(filtered.contains(",crop=iw:ih-4:0:2,scale=w=1767:h=994:"), "{filtered}");
    assert!(graph(&source, &FactoryLensModel { source: CalibrationSource::LensDefault, ..lens.clone() }).starts_with("scale="));
    assert!(graph(&source, &FactoryLensModel { is_eos_r5c: false, ..lens.clone() }).starts_with("scale="));
    assert!(graph(&MediaInfo { color_range: Some("pc".to_string()), ..source.clone() }, &lens).starts_with("scale="));
    assert!(graph(&MediaInfo { has_recorded_canon_log3: true, ..source.clone() }, &lens).starts_with("scale="));
}

#[test]
fn planar_sixteen_bit_rgb_becomes_eight_bit_rows_on_ffmpegs_scale_where_white_is_255_times_256() {
    use crate::ffmpeg::precise_preview;

    // Two pixels. Planes in the order green, blue, red. 65283 is what FFmpeg 7.1 delivers for
    // limited-range white (10-bit luma 940): it must show as 255, not 254.
    let green: [u16; 2] = [0, 65283];
    let blue: [u16; 2] = [127, 32639];
    let red: [u16; 2] = [128, 65535];
    let frame: Vec<u8> = green.iter().chain(&blue).chain(&red).flat_map(|code| code.to_le_bytes()).collect();

    let rows = precise_preview::convert_planar_rgb16_to_rows8(&frame, 2, 1);

    // 127/256 = 0.496 rounds to 0, 128/256 = 0.5 rounds to 1; 32639/256 = 127.496; codes above
    // 255 x 256 (overshoot of the bicubic kernel, or a LUT's own full scale) are limited to 255.
    assert_eq!(vec![1_u8, 0, 0, 255, 255, 127], rows);
}

#[test]
fn half_height_stereo360_mp4_projects_exactly_the_rows_used_by_the_420_packer() {
    use crate::api::{BuiltInColorTransform, ColorTransform, LensMaskMode, Rotation, StabilizationPath};
    use crate::color::r5c_mp4_view_assist::R5CMp4ViewAssist;
    use crate::ffmpeg::precise_preview::Mp4Projection;
    use crate::remap::yuv_code;
    use crate::CancellationToken;

    // Select the real 8K Log 3 response, then exercise it on a small synthetic 4:2:2 frame.
    let camera = MediaInfo {
        width: 8192,
        height: 4320,
        color_range: Some("pc".into()),
        color_matrix: Some("bt709".into()),
        has_recorded_canon_log3: true,
        has_recorded_canon_log3_cinema_gamut: true,
        ..clip()
    };
    let color = ColorTransform::from_built_in(BuiltInColorTransform::CanonLog3CinemaGamutViewAssist);
    let assist = R5CMp4ViewAssist::try_create(&camera, Some(&color)).unwrap();
    let source = MediaInfo { width: 256, height: 136, ..camera };
    let lens = factory_lens_defaults::create_model(factory_lens_defaults::rf_52mm_dual_fisheye(), source.width, source.height, None, None).unwrap();
    let mut settings = calibrated_settings::create(&source, &lens, ProjectionMode::Precise).unwrap();
    settings.lens_mask = LensMaskMode::Feathered;
    settings.output_eye_size_pixels = 128;
    settings.color = color;
    let token = CancellationToken::none();
    let picture = [Rotation::NONE, Rotation::new(0.3, -1.2, 0.6)];
    let mask = [Rotation::NONE, Rotation::new(-0.2, 0.3, 0.1)];
    for path in [None, Some(StabilizationPath::new(7, &picture, Some(&mask)).unwrap())] {
        settings.stabilization = path;
        let [mut full, mut half] = [false, true].map(|even_only| {
            let converter = assist.create_converter(&source, &token).unwrap();
            Mp4Projection::new(&source, &settings, 128, None, false, even_only, converter, Some(assist), &token).unwrap()
        });
        assert_eq!((full.width(), full.height()), (256, 128));
        assert_eq!((half.width(), half.height()), (256, 64));
        let input: Vec<u8> = (0..full.source_frame_bytes() / 2)
            .flat_map(|i| (((i * 43 + i / 17) % 1024) as u16).to_le_bytes())
            .collect();
        let mut full_rgb = vec![0; 256 * 128 * 3];
        let mut half_rgb = vec![0; 256 * 64 * 3];
        let mut expected = vec![0; 256 * 64 * 3 / 2];
        let mut actual = vec![0; expected.len()];
        for frame in [7, 8] {
            full.render(&input, &mut full_rgb, frame).unwrap();
            half.render(&input, &mut half_rgb, frame).unwrap();
            assert!(half_rgb.windows(2).any(|p| p[0] != p[1]));
            assert!(half_rgb.chunks_exact(256 * 3).eq(full_rgb.chunks_exact(256 * 3).step_by(2)));
            yuv_code::from_packed_rgb24_to_limited_420(&full_rgb, &mut expected, 256, 128, &token, true).unwrap();
            yuv_code::from_packed_rgb24_to_limited_420(&half_rgb, &mut actual, 256, 64, &token, false).unwrap();
            assert!(expected == actual, "packed 4:2:0 differs on frame {frame}");
        }
    }
}
