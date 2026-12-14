//! Port of tests/DoubleFish.Core.Tests/FFmpeg/PrecisePictureFidelityTests.cs.
//!
//! Pictures of the precise projection and of the previews, on clips whose correct result is
//! known beforehand: flat colours (one right value per pixel) and stripes too fine for the
//! output (the right picture is flat). Each test is the regression test of a defect a review
//! found:
//!
//! - A precise export smaller than the source's detail sampled the full-size frame and turned
//!   fine detail into full-contrast moire; the preview did not, so the two disagreed.
//! - Every fast preview with a LUT named a YCbCr matrix for a picture that was already RGB, which
//!   shifted saturated colours by up to 9 of 255.
//! - The precise preview read FFmpeg's 16-bit RGB as a 0..65535 scale and was half a step too
//!   dark (white shown as 254).

use std::sync::atomic::{AtomicU32, Ordering};

use super::preview_colour_tests::flat_clips;
use crate::api::{ColorTransform, ConversionSettings, LensMaskMode, MediaInfo, ProjectionMode};
use crate::calibration::{calibrated_settings, factory_lens_defaults};
use crate::ffmpeg::preview_renderer;
use crate::ffmpeg::tests::ffmpeg_test_support;
use crate::support::test_support::{ffmpeg_for_geometry_tests, ScratchFolder};
use crate::{CancellationToken, TimeSpan};

/// Settings in precise projection for a flat or striped 1024 x 512 test clip, with the built-in RF-S 3.9mm design.
fn precise_settings(clip: &MediaInfo, eye_size_pixels: i32) -> ConversionSettings {
    ConversionSettings {
        output_eye_size_pixels: eye_size_pixels,
        lens_mask: LensMaskMode::Off,
        ..calibrated_settings::create(
            clip,
            &factory_lens_defaults::create_model(factory_lens_defaults::rf_s_39mm_dual_fisheye(), clip.width, clip.height, None, None)
                .unwrap(),
            ProjectionMode::Precise,
        )
        .unwrap()
    }
}

/// Decodes a PNG to rows of 8-bit red, green, blue.
fn decode_png(scratch: &ScratchFolder, png: &[u8]) -> Vec<u8> {
    // Stands in for the eight characters of a GUID in the C# file name: unique within the folder.
    static COUNTER: AtomicU32 = AtomicU32::new(0);
    let png_path = scratch.path_text_of(&format!("picture-{:08x}.png", COUNTER.fetch_add(1, Ordering::Relaxed)));
    let raw_path = format!("{png_path}.rgb");
    std::fs::write(&png_path, png).unwrap();
    ffmpeg_for_geometry_tests::run(&["-i", &png_path, "-f", "rawvideo", "-pix_fmt", "rgb24", &raw_path]);
    std::fs::read(&raw_path).unwrap()
}

fn pixel_at(rgb_rows: &[u8], width_pixels: i32, column: i32, row: i32) -> (i32, i32, i32) {
    let index = (((row * width_pixels) + column) * 3) as usize;
    (i32::from(rgb_rows[index]), i32::from(rgb_rows[index + 1]), i32::from(rgb_rows[index + 2]))
}

fn render_frame(clip: &MediaInfo, settings: &ConversionSettings, max_width_pixels: i32) -> Vec<u8> {
    preview_renderer::render_frame(clip, settings, TimeSpan::ZERO, max_width_pixels, &CancellationToken::none()).unwrap()
}

#[test]
fn eye_matching_agrees_between_preview_and_ten_bit_video_in_both_projections() {
    use crate::api::{AudioMode, EncoderOptions, ExportRequest, VideoCodec, VideoOutputLayout};
    use crate::color::eye_match::EyeMatch;
    use crate::ffmpeg::exporter;

    if ffmpeg_test_support::skip_because_ffmpeg_is_missing("eye_matching_agrees_between_preview_and_ten_bit_video_in_both_projections") {
        return;
    }
    let scratch = ScratchFolder::new("EyeMatching");
    let clip = flat_clips::create(&scratch, "grey", 502, 512, 512, Some("tv"), Some("bt709"));
    let lut = scratch.path_text_of("identity.cube");
    std::fs::write(&lut, flat_clips::identity_cube_text()).unwrap();

    // Both eyes start at 127.5. Verify the reference remains grey and only the viewer's
    // right eye is adjusted, after eye swap and before packing for 180 or 360 degrees.
    for (projection, layout, swap_eyes, use_lut) in [
        (ProjectionMode::Fast, VideoOutputLayout::Stereo180, true, false),
        (ProjectionMode::Fast, VideoOutputLayout::Stereo360, false, true),
        (ProjectionMode::Precise, VideoOutputLayout::Stereo360, true, false),
        (ProjectionMode::Precise, VideoOutputLayout::Stereo180, false, true),
    ] {
        let settings = ConversionSettings {
            projection,
            swap_eyes,
            color: if use_lut { ColorTransform::from_cube_lut(&lut).unwrap() } else { ColorTransform::none() },
            eye_match: EyeMatch::new([1.25, 1.0, 0.875]),
            ..precise_settings(&clip, 256)
        };
        let preview = decode_png(&scratch, &render_frame(&clip, &settings, 512));
        let name = format!("{projection:?}-{layout:?}");
        let path = scratch.path_text_of(&format!("{name}.mp4"));
        let raw = scratch.path_text_of(&format!("{name}.rgb"));
        let encoder = EncoderOptions {
            codec: VideoCodec::H264, bit_depth: 10, quality: 0, audio: AudioMode::None, ..Default::default()
        };
        let request = ExportRequest { layout, ..ExportRequest::new(&clip.path, &path, settings, encoder) };
        exporter::run(&request, None, &CancellationToken::none()).unwrap();
        assert_eq!(ffmpeg_test_support::probe_stream_fields(&path, "v:0", "pix_fmt")["pix_fmt"], "yuv420p10le");
        ffmpeg_for_geometry_tests::run(&["-i", &path, "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", &raw]);
        let video = std::fs::read(raw).unwrap();
        for (x, expected) in [(128, (128, 128, 128)), (384, (159, 128, 112))] {
            let shown = pixel_at(&preview, 512, x, 128);
            let encoded = if layout == VideoOutputLayout::Stereo360 {
                pixel_at(&video, 512, 256, x)
            } else {
                pixel_at(&video, 512, x, 128)
            };
            for value in [shown, encoded] {
                assert!(
                    (value.0 - expected.0).abs() <= 3 && (value.1 - expected.1).abs() <= 3 && (value.2 - expected.2).abs() <= 3,
                    "{name} at {x}: expected {expected:?}, preview {shown:?}, export {encoded:?}"
                );
            }
        }
    }
}

#[test]
fn preview_with_a_neutral_lut_shows_a_saturated_colour_unchanged() {
    if ffmpeg_test_support::skip_because_ffmpeg_is_missing("preview_with_a_neutral_lut_shows_a_saturated_colour_unchanged") {
        return;
    }

    for projection in [ProjectionMode::Fast, ProjectionMode::Precise] {
        let scratch = ScratchFolder::new(&format!("PreviewWithANeutralLut_ShowsASaturatedColourUnchanged{projection:?}"));

        // Y 600, Cb 400, Cr 700, 10 bit full range, BT.709. FFmpeg's own direct conversion of this
        // colour to 8-bit RGB is (224, 133, 98); the defect showed (232, 140, 95) in the fast preview.
        let clip = flat_clips::create(&scratch, "colour", 600, 400, 700, Some("pc"), Some("bt709"));
        let lut_path = scratch.path_text_of("identity.cube");
        std::fs::write(&lut_path, flat_clips::identity_cube_text()).unwrap();
        let with_lut =
            ConversionSettings { projection, color: ColorTransform::from_cube_lut(&lut_path).unwrap(), ..precise_settings(&clip, 256) };
        let without_lut = ConversionSettings { color: ColorTransform::none(), ..with_lut.clone() };

        const PREVIEW_WIDTH: i32 = 512;
        let lut_picture = decode_png(&scratch, &render_frame(&clip, &with_lut, PREVIEW_WIDTH));
        let plain_picture = decode_png(&scratch, &render_frame(&clip, &without_lut, PREVIEW_WIDTH));

        // The middle of the left eye: inside the lens's field in both modes.
        let lut = pixel_at(&lut_picture, PREVIEW_WIDTH, 128, 128);
        let plain = pixel_at(&plain_picture, PREVIEW_WIDTH, 128, 128);

        let got = format!("{projection:?}: with LUT {}, without {}", flat_clips::describe(lut), flat_clips::describe(plain));
        assert!((lut.0 - 224).abs() <= 2 && (lut.1 - 133).abs() <= 2 && (lut.2 - 98).abs() <= 2, "{got}");
        assert!(
            (lut.0 - plain.0).abs() <= 2 && (lut.1 - plain.1).abs() <= 2 && (lut.2 - plain.2).abs() <= 2,
            "A neutral LUT changed the colour: {got}"
        );
    }
}

#[test]
fn precise_preview_shows_limited_range_grey_at_its_exact_eight_bit_value() {
    if ffmpeg_test_support::skip_because_ffmpeg_is_missing("precise_preview_shows_limited_range_grey_at_its_exact_eight_bit_value") {
        return;
    }

    for (luma_code, expected_grey) in [
        (940, 255), // limited-range white
        (64, 0),    // limited-range black
        (502, 128), // (502 - 64) / 876 x 255 = 127.5
    ] {
        let scratch = ScratchFolder::new(&format!("PrecisePreview_ShowsLimitedRangeGreyAtItsExactEightBitValue{luma_code}"));
        let clip = flat_clips::create(&scratch, "grey", luma_code, 512, 512, Some("tv"), Some("bt709"));
        let settings = precise_settings(&clip, 256);

        const PREVIEW_WIDTH: i32 = 512;
        let picture = decode_png(&scratch, &render_frame(&clip, &settings, PREVIEW_WIDTH));
        let fast_picture = decode_png(
            &scratch,
            &render_frame(&clip, &ConversionSettings { projection: ProjectionMode::Fast, ..settings.clone() }, PREVIEW_WIDTH),
        );

        let precise = pixel_at(&picture, PREVIEW_WIDTH, 128, 128);
        let fast = pixel_at(&fast_picture, PREVIEW_WIDTH, 128, 128);

        // White must be white: the defect showed 254. Mid grey may round either way.
        let tolerance = if expected_grey == 0 || expected_grey == 255 { 0 } else { 1 };
        assert!((expected_grey - tolerance..=expected_grey + tolerance).contains(&precise.1), "luma {luma_code}: {precise:?}");
        assert_eq!(precise.1, precise.0, "luma {luma_code}");
        assert_eq!(precise.1, precise.2, "luma {luma_code}");
        assert!((-1..=1).contains(&(precise.1 - fast.1)), "luma {luma_code}: precise {precise:?}, fast {fast:?}");
    }
}

/// The stored luma (no range or matrix conversion) of the first frame of a video, 8 bits per pixel.
fn stored_luma_of_first_frame(scratch: &ScratchFolder, video_path: &str) -> Vec<u8> {
    static COUNTER: AtomicU32 = AtomicU32::new(0);
    let raw_path = scratch.path_text_of(&format!("luma-{:08x}.gray", COUNTER.fetch_add(1, Ordering::Relaxed)));
    ffmpeg_for_geometry_tests::run(&[
        "-i", video_path, "-vf", "extractplanes=y", "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "gray", &raw_path,
    ]);
    std::fs::read(&raw_path).unwrap()
}

/// Standard deviation of a square block of an 8-bit picture.
fn standard_deviation(gray: &[u8], width_pixels: i32, left: i32, top: i32, side_pixels: i32) -> f64 {
    let mut sum = 0.0;
    let mut sum_of_squares = 0.0;
    for row in top..top + side_pixels {
        for column in left..left + side_pixels {
            let value = f64::from(gray[((row * width_pixels) + column) as usize]);
            sum += value;
            sum_of_squares += value * value;
        }
    }

    let count = f64::from(side_pixels) * f64::from(side_pixels);
    let mean = sum / count;
    0.0_f64.max((sum_of_squares / count) - (mean * mean)).sqrt()
}

#[test]
fn export_smaller_than_the_source_detail_averages_fine_stripes_as_the_preview_does() {
    use crate::api::{AudioMode, EncoderOptions, ExportRequest, VideoCodec};
    use crate::ffmpeg::{exporter, media_probe};

    if ffmpeg_test_support::skip_because_ffmpeg_is_missing("export_smaller_than_the_source_detail_averages_fine_stripes_as_the_preview_does")
    {
        return;
    }

    let scratch = ScratchFolder::new("ExportSmallerThanTheSourceDetail_AveragesFineStripes_AsThePreviewDoes");

    // Vertical stripes with a period of 2.5 source pixels, +-80 around mid grey, stored without loss.
    const WIDTH: i32 = 1280;
    const HEIGHT: i32 = 640;
    let clip_path = scratch.path_text_of("stripes.mkv");
    ffmpeg_for_geometry_tests::run(&[
        "-f", "lavfi", "-i",
        &format!("color=c=gray:s={WIDTH}x{HEIGHT}:r=25:d=0.2,format=gray,geq=lum='128+80*sin(2*PI*X/2.5)',format=yuv420p"),
        "-c:v", "libx264", "-qp", "0", "-preset", "ultrafast", &clip_path,
    ]);
    let clip = media_probe::probe(&clip_path, &CancellationToken::none()).unwrap();

    // The fixture really holds the stripes.
    let source_luma = stored_luma_of_first_frame(&scratch, &clip_path);
    assert!(
        standard_deviation(&source_luma, WIDTH, (WIDTH / 4) - 20, (HEIGHT / 2) - 20, 40) > 40.0,
        "The test clip has lost its stripes."
    );

    // This lens puts 180 degrees on about 695 pixels of a 1280 pixel wide frame; a 256 pixel eye
    // shows 0.37 of that detail, so one output pixel covers more than a whole stripe period.
    const EYE_SIZE: i32 = 256;
    let settings = precise_settings(&clip, EYE_SIZE);
    let export_path = scratch.path_text_of("export.mp4");
    let encoder = EncoderOptions {
        codec: VideoCodec::H264,
        bit_depth: 8,
        quality: 4,
        audio: AudioMode::None,
        inject_vr180_metadata: false,
        ..EncoderOptions::default()
    };
    exporter::run(&ExportRequest::new(&clip_path, &export_path, settings.clone(), encoder), None, &CancellationToken::none()).unwrap();
    let preview = decode_png(&scratch, &render_frame(&clip, &settings, 2 * EYE_SIZE));
    let preview_green: Vec<u8> = (0..(2 * EYE_SIZE * EYE_SIZE) as usize).map(|pixel| preview[(pixel * 3) + 1]).collect();
    let export_luma = stored_luma_of_first_frame(&scratch, &export_path);

    // The middle of each eye is flat grey in the export and in the preview. Sampling the full-size
    // frame gave a standard deviation of about 45 here (full-contrast moire).
    const BLOCK: i32 = 40;
    for eye_left in [0, EYE_SIZE] {
        let left = eye_left + ((EYE_SIZE - BLOCK) / 2);
        let top = (EYE_SIZE - BLOCK) / 2;
        let export_spread = standard_deviation(&export_luma, 2 * EYE_SIZE, left, top, BLOCK);
        let preview_spread = standard_deviation(&preview_green, 2 * EYE_SIZE, left, top, BLOCK);
        assert!(
            export_spread < 4.0,
            "Export, eye at column {eye_left}: the stripes were not averaged (standard deviation {export_spread:.1})."
        );
        assert!(
            preview_spread < 4.0,
            "Preview, eye at column {eye_left}: the stripes were not averaged (standard deviation {preview_spread:.1})."
        );
    }
}
