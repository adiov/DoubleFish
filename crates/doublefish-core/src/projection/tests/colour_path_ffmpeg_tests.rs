//! Port of tests/DoubleFish.Core.Tests/Projection/ColourPathFFmpegTests.cs.
//!
//! What numbers reach the 3D LUT, checked by running the real graph on clips
//! of one exactly known colour (see `flat_clips`) through a LUT
//! that changes nothing.
//!
//! Regression for a built-in log LUT on a clip **tagged limited range**:
//! the LUT is defined on full-range code values (code / 1023), but FFmpeg was
//! free to convert to RGB anywhere in front of the "treat as full range"
//! label, and did so whenever the graph shrinks the picture (every preview,
//! and exports at reduced size). The LUT then received (code - 64) / 876:
//! code 513 arrived as 524 instead of 513.

use super::support::flat_clips;
use crate::api::{ConversionSettings, EyeCalibration, MediaInfo};
use crate::projection::filter_graph_builder::{self, OUTPUT_LABEL};
use crate::projection::filter_graph_purpose::FilterGraphPurpose;
use crate::support::test_support::{ffmpeg_for_geometry_tests, ScratchFolder};

const EYE_SIZE_PIXELS: i32 = 256;

/// Mid grey: Y 513, no colour.
const GREY_CODE: i32 = 513;

#[test]
fn lut_defined_on_full_range_codes_receives_the_code_values_unstretched_whatever_the_clips_tags() {
    if ffmpeg_for_geometry_tests::skip_because_ffmpeg_is_missing(
        "lut_defined_on_full_range_codes_receives_the_code_values_unstretched_whatever_the_clips_tags",
    ) {
        return;
    }

    // range tag, matrix tag, lens angle, preview?
    for (color_range, color_matrix, fov_degrees, as_preview) in [
        (Some("tv"), Some("bt709"), 190.0, false), // export with the shrink step: the reported failure
        (Some("tv"), Some("bt709"), 190.0, true),  // preview: failed at every size
        (Some("tv"), Some("bt709"), 144.0, false), // with the lens mask in the chain as well
        (Some("tv"), Some("bt709"), 144.0, true),
        (Some("pc"), Some("bt709"), 190.0, true),
        (Some("tv"), None, 190.0, true), // untagged matrix
        (None, None, 144.0, false),      // nothing tagged at all
    ] {
        let scratch = ScratchFolder::new("ColourPathFFmpegTests");
        let clip = flat_clips::create(&scratch, "grey", GREY_CODE, 512, 512, color_range, color_matrix);
        let (red, green, blue) = convert_and_read_centre_of_left_eye(&scratch, &clip, fov_degrees, as_preview, true);

        // Full range: 513 / 1023 goes in, the identity LUT hands it back.
        let got = flat_clips::describe((red, green, blue));
        assert!(
            (green - GREY_CODE).abs() <= 2 && (red - GREY_CODE).abs() <= 2 && (blue - GREY_CODE).abs() <= 2,
            "{got} ({color_range:?}, {color_matrix:?}, {fov_degrees}, {as_preview})"
        );
    }
}

#[test]
fn user_lut_on_a_limited_range_clip_gets_the_normal_stretch_to_full_scale() {
    if ffmpeg_for_geometry_tests::skip_because_ffmpeg_is_missing(
        "user_lut_on_a_limited_range_clip_gets_the_normal_stretch_to_full_scale",
    ) {
        return;
    }

    // A LUT written for ordinary video expects black at 0 and white at 1:
    // (513 - 64) / 876 x 1023 = 524.
    let scratch = ScratchFolder::new("ColourPathFFmpegTests");
    let clip = flat_clips::create(&scratch, "grey", GREY_CODE, 512, 512, Some("tv"), Some("bt709"));

    let (red, green, blue) = convert_and_read_centre_of_left_eye(&scratch, &clip, 190.0, true, false);

    let got = flat_clips::describe((red, green, blue));
    assert!((green - 524).abs() <= 2 && (red - 524).abs() <= 2 && (blue - 524).abs() <= 2, "{got}");
}

#[test]
fn lut_on_an_untagged_clip_is_converted_with_bt709_not_ffmpegs_bt601_default() {
    if ffmpeg_for_geometry_tests::skip_because_ffmpeg_is_missing(
        "lut_on_an_untagged_clip_is_converted_with_bt709_not_ffmpegs_bt601_default",
    ) {
        return;
    }

    // Y 500, Cb 400, Cr 650, limited range. BT.709 gives R'G'B' of about
    // (0.740, 0.449, 0.266), in 10 bit (757, 459, 272). BT.601 would give
    // about (729, 440, 281).
    let scratch = ScratchFolder::new("ColourPathFFmpegTests");
    let clip = flat_clips::create(&scratch, "colour", 500, 400, 650, Some("tv"), None);

    let (red, green, blue) = convert_and_read_centre_of_left_eye(&scratch, &clip, 190.0, true, false);

    let got = flat_clips::describe((red, green, blue));
    assert!((red - 757).abs() <= 3 && (green - 459).abs() <= 3 && (blue - 272).abs() <= 3, "{got}");
}

fn convert_and_read_centre_of_left_eye(
    scratch: &ScratchFolder,
    clip: &MediaInfo,
    fov_degrees: f64,
    as_preview: bool,
    lut_expects_full_range_code_values: bool,
) -> (i32, i32, i32) {
    let lut_path = scratch.path_text_of("identity.cube");
    std::fs::write(&lut_path, flat_clips::identity_cube_text()).unwrap();

    // 480 pixel circles and 256 pixel eyes: the output is much smaller
    // than the source, so the shrink step is part of the graph.
    let settings = ConversionSettings {
        left_eye: EyeCalibration::new(256.0, 256.0, 240.0, fov_degrees),
        right_eye: EyeCalibration::new(768.0, 256.0, 240.0, fov_degrees),
        swap_eyes: false,
        output_eye_size_pixels: if as_preview { 1024 } else { EYE_SIZE_PIXELS },
        ..ConversionSettings::default()
    };
    let purpose = if as_preview { FilterGraphPurpose::preview(2 * EYE_SIZE_PIXELS).unwrap() } else { FilterGraphPurpose::EXPORT };
    let graph = filter_graph_builder::build(clip, &settings, purpose, Some(&lut_path), lut_expects_full_range_code_values).unwrap();
    assert!(graph.contains("scale=w="), "{graph}");

    flat_clips::read_pixel_after_graph(
        scratch,
        clip,
        &graph,
        OUTPUT_LABEL,
        2 * EYE_SIZE_PIXELS,
        EYE_SIZE_PIXELS,
        EYE_SIZE_PIXELS / 2,
        EYE_SIZE_PIXELS / 2,
    )
}
