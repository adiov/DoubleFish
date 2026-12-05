//! Port of tests/DoubleFish.Core.Tests/Projection/RoundTripFFmpegTests.cs.
//!
//! End-to-end proof of the geometry with a real ffmpeg:
//!
//! 1. Take a known side-by-side VR180 picture (a test pattern; the right-eye view is the
//!    left-eye view turned upside down, so mixing up the eyes cannot go unnoticed).
//! 2. Turn it into a synthetic dual fisheye frame the way a camera with crossed optical paths
//!    would record it: each eye as a 190 degree fisheye circle, the viewer's left eye in the
//!    RIGHT half of the frame.
//! 3. Convert that frame with the graph from `filter_graph_builder`.
//! 4. Compare the result with the picture from step 1.
//!
//! The numbers are printed to the test output. Each picture is resampled
//! twice (to fisheye and back), so a perfect match is not possible; a wrong
//! sign, a wrong eye order or a misplaced crop drops the PSNR to around
//! 10 to 15 dB, far below the thresholds asserted here.

use super::support::marker_frames;
use crate::api::{ConversionSettings, EyeCalibration, MediaInfo, Rotation};
use crate::projection::filter_graph_builder::{self, OUTPUT_LABEL};
use crate::projection::filter_graph_purpose::FilterGraphPurpose;
use crate::projection::v360_rotation::V360Rotation;
use crate::support::dotnet_text;
use crate::support::test_support::ffmpeg_for_geometry_tests::{self, PictureSimilarity};
use crate::support::test_support::ScratchFolder;

/// Width and height of one eye of the reference picture and of the converted result.
const EYE_SIZE_PIXELS: i32 = 512;

/// Angle of the synthetic lens.
const LENS_FOV_DEGREES: f64 = 190.0;

/// The middle half of the left eye and of the right eye, as crop filters on the side-by-side frame.
const CENTRE_OF_LEFT_EYE: &str = "crop=256:256:128:128";
const CENTRE_OF_RIGHT_EYE: &str = "crop=256:256:640:128";

/// Where one eye's fisheye circle is put in the synthetic camera frame.
#[derive(Clone, Copy, Debug, PartialEq)]
struct LensPlacement {
    /// Left edge of the square holding the circle (may place part of it outside the frame).
    square_left_pixels: i32,
    /// Top edge of that square.
    square_top_pixels: i32,
    /// Diameter of the circle = side of the square.
    diameter_pixels: i32,
    /// Pointing error of this lens, in the application's convention, that the conversion has to undo.
    offset: Rotation,
}

impl LensPlacement {
    const fn new(square_left_pixels: i32, square_top_pixels: i32, diameter_pixels: i32, offset: Rotation) -> LensPlacement {
        LensPlacement { square_left_pixels, square_top_pixels, diameter_pixels, offset }
    }

    fn to_calibration(self) -> EyeCalibration {
        EyeCalibration {
            center_x_pixels: f64::from(self.square_left_pixels) + (f64::from(self.diameter_pixels) / 2.0),
            center_y_pixels: f64::from(self.square_top_pixels) + (f64::from(self.diameter_pixels) / 2.0),
            radius_pixels: f64::from(self.diameter_pixels) / 2.0,
            fov_degrees: LENS_FOV_DEGREES,
            yaw_degrees: self.offset.yaw_degrees,
            pitch_degrees: self.offset.pitch_degrees,
            roll_degrees: self.offset.roll_degrees,
        }
    }
}

struct RoundTripResult {
    whole_frame: PictureSimilarity,
    left_centre: PictureSimilarity,
    right_centre: PictureSimilarity,
}

#[test]
fn centred_circles_no_rotation_reproduce_the_original() {
    if ffmpeg_for_geometry_tests::skip_because_ffmpeg_is_missing("centred_circles_no_rotation_reproduce_the_original") {
        return;
    }

    let result = run_round_trip(
        1200,
        600,
        LensPlacement::new(30, 30, 540, Rotation::NONE),
        LensPlacement::new(630, 30, 540, Rotation::NONE),
        Rotation::NONE,
        2.0,
        true,
        "CentredCircles_NoRotation_ReproduceTheOriginal",
    );

    // The whole frame includes the rim of the hemisphere, where the
    // synthetic camera has nothing sensible to record beyond 90 degrees.
    assert!(result.whole_frame.psnr_decibels > 26.0, "Whole frame PSNR {}", result.whole_frame.psnr_decibels);
    assert_centres_match(&result, 45.0, 0.99);
}

#[test]
fn sharp_test_pattern_still_matches_closely() {
    if ffmpeg_for_geometry_tests::skip_because_ffmpeg_is_missing("sharp_test_pattern_still_matches_closely") {
        return;
    }

    // No blur: one-pixel lines and hard edges, the worst case for
    // resampling twice.
    let result = run_round_trip(
        1200,
        600,
        LensPlacement::new(30, 30, 540, Rotation::NONE),
        LensPlacement::new(630, 30, 540, Rotation::NONE),
        Rotation::NONE,
        0.0,
        true,
        "SharpTestPattern_StillMatchesClosely",
    );

    assert_centres_match(&result, 30.0, 0.97);
}

#[test]
fn off_centre_circles_one_cut_off_by_the_frame_reproduce_the_original() {
    if ffmpeg_for_geometry_tests::skip_because_ffmpeg_is_missing("off_centre_circles_one_cut_off_by_the_frame_reproduce_the_original") {
        return;
    }

    // Neither circle is in the middle of its half, and the one in the
    // right half reaches 20 px below the 560 px high frame, which
    // exercises the black padding.
    let result = run_round_trip(
        1200,
        560,
        LensPlacement::new(37, 3, 540, Rotation::NONE),
        LensPlacement::new(655, 40, 540, Rotation::NONE),
        Rotation::NONE,
        2.0,
        true,
        "OffCentreCircles_OneCutOffByTheFrame_ReproduceTheOriginal",
    );

    assert_centres_match(&result, 45.0, 0.99);
}

#[test]
fn per_eye_offsets_and_horizon_undo_the_rotations_the_synthetic_camera_applied() {
    if ffmpeg_for_geometry_tests::skip_because_ffmpeg_is_missing(
        "per_eye_offsets_and_horizon_undo_the_rotations_the_synthetic_camera_applied",
    ) {
        return;
    }

    // Each synthetic lens points slightly wrong (differently per eye) and
    // the whole camera is tilted. The settings name exactly those
    // rotations, so the conversion must give back the original picture.
    // Any error in combining the two rotations would shift the picture
    // and show up as a much lower PSNR.
    let horizon = Rotation::new(8.0, -5.0, 10.0);
    let result = run_round_trip(
        1200,
        560,
        LensPlacement::new(37, 3, 540, Rotation::new(3.0, -2.0, 4.0)),
        LensPlacement::new(655, 40, 540, Rotation::new(-2.5, 1.5, -3.0)),
        horizon,
        2.0,
        true,
        "PerEyeOffsetsAndHorizon_UndoTheRotationsTheSyntheticCameraApplied",
    );

    assert_centres_match(&result, 42.0, 0.99);
}

#[test]
fn circle_centred_between_pixels_costs_at_most_half_a_source_pixel() {
    if ffmpeg_for_geometry_tests::skip_because_ffmpeg_is_missing("circle_centred_between_pixels_costs_at_most_half_a_source_pixel") {
        return;
    }

    // Diameter 541 puts the circle centres and the radius on half
    // pixels. FFmpeg's crop works in whole pixels, so the crop is centred
    // half a source pixel off (see EyeCropPlan). On this small, detailed
    // test picture that is visible in the PSNR; the match is still close.
    let horizon = Rotation::new(8.0, -5.0, 10.0);
    let result = run_round_trip(
        1200,
        560,
        LensPlacement::new(37, 3, 541, Rotation::new(3.0, -2.0, 4.0)),
        LensPlacement::new(655, 40, 541, Rotation::new(-2.5, 1.5, -3.0)),
        horizon,
        2.0,
        true,
        "CircleCentredBetweenPixels_CostsAtMostHalfASourcePixel",
    );

    assert_centres_match(&result, 31.0, 0.975);
}

#[test]
fn wrong_eye_order_is_caught_by_this_test() {
    if ffmpeg_for_geometry_tests::skip_because_ffmpeg_is_missing("wrong_eye_order_is_caught_by_this_test") {
        return;
    }

    // Sanity check of the test itself: without the eye swap the two
    // views land in the wrong halves and the comparison must fail badly.
    let result = run_round_trip(
        1200,
        600,
        LensPlacement::new(30, 30, 540, Rotation::NONE),
        LensPlacement::new(630, 30, 540, Rotation::NONE),
        Rotation::NONE,
        2.0,
        false,
        "WrongEyeOrder_IsCaughtByThisTest",
    );

    assert!(result.left_centre.psnr_decibels < 20.0, "Left centre PSNR {}", result.left_centre.psnr_decibels);
}

#[test]
fn wrong_roll_sign_is_caught_by_this_test() {
    if ffmpeg_for_geometry_tests::skip_because_ffmpeg_is_missing("wrong_roll_sign_is_caught_by_this_test") {
        return;
    }

    // Sanity check of the test itself: tell the conversion the opposite
    // roll of what the synthetic camera had (5 degrees), and the centre
    // of the picture no longer matches.
    let camera_horizon = Rotation::new(0.0, 0.0, 5.0);
    let lens_in_left_half = LensPlacement::new(30, 30, 540, Rotation::NONE);
    let lens_in_right_half = LensPlacement::new(630, 30, 540, Rotation::NONE);
    let scratch = ScratchFolder::new("RoundTripFFmpegTests");
    let original_path = create_original(&scratch, 2.0);
    let fisheye_path = create_dual_fisheye(&scratch, &original_path, 1200, 600, lens_in_left_half, lens_in_right_half, &camera_horizon);
    let wrong_settings = create_settings(lens_in_left_half, lens_in_right_half, Rotation::new(0.0, 0.0, -5.0), true);
    let converted_path = convert(
        &scratch,
        &fisheye_path,
        &marker_frames::create_source(1200, 600, "rgb24", 8, None),
        &wrong_settings,
        FilterGraphPurpose::EXPORT,
        "converted.png",
    );

    let similarity =
        ffmpeg_for_geometry_tests::compare(&converted_path, &create_reference(&scratch, &original_path), Some(CENTRE_OF_LEFT_EYE));
    println!("Roll with the wrong sign: PSNR {:.2} dB, SSIM {:.4}", similarity.psnr_decibels, similarity.ssim);

    assert!(similarity.psnr_decibels < 20.0, "PSNR {}", similarity.psnr_decibels);
}

#[test]
fn preview_shows_the_same_picture_as_the_export_only_smaller() {
    if ffmpeg_for_geometry_tests::skip_because_ffmpeg_is_missing("preview_shows_the_same_picture_as_the_export_only_smaller") {
        return;
    }

    let scratch = ScratchFolder::new("RoundTripFFmpegTests");
    let lens_in_left_half = LensPlacement::new(37, 3, 540, Rotation::new(3.0, -2.0, 4.0));
    let lens_in_right_half = LensPlacement::new(655, 40, 540, Rotation::new(-2.5, 1.5, -3.0));
    let horizon = Rotation::new(8.0, -5.0, 10.0);
    let original_path = create_original(&scratch, 6.0);
    let fisheye_path = create_dual_fisheye(&scratch, &original_path, 1200, 560, lens_in_left_half, lens_in_right_half, &horizon);
    let settings = create_settings(lens_in_left_half, lens_in_right_half, horizon, true);
    let source = marker_frames::create_source(1200, 560, "rgb24", 8, None);

    let export_path = convert(&scratch, &fisheye_path, &source, &settings, FilterGraphPurpose::EXPORT, "export.png");
    let preview_path = convert(&scratch, &fisheye_path, &source, &settings, FilterGraphPurpose::preview(512).unwrap(), "preview.png");

    // Shrink the export to the preview's size and compare the middle of
    // each eye (the picture is 512 x 256, each eye 256 x 256).
    let shrunk_export_path = scratch.path_text_of("export-small.png");
    ffmpeg_for_geometry_tests::run(&["-i", &export_path, "-vf", "scale=512:256:flags=area", "-frames:v", "1", &shrunk_export_path]);
    let left_eye = ffmpeg_for_geometry_tests::compare(&preview_path, &shrunk_export_path, Some("crop=128:128:64:64"));
    let right_eye = ffmpeg_for_geometry_tests::compare(&preview_path, &shrunk_export_path, Some("crop=128:128:320:64"));
    println!(
        "Preview (512x256) vs. export scaled down, left eye centre:  PSNR {:.2} dB, SSIM {:.4}",
        left_eye.psnr_decibels, left_eye.ssim
    );
    println!(
        "Preview (512x256) vs. export scaled down, right eye centre: PSNR {:.2} dB, SSIM {:.4}",
        right_eye.psnr_decibels, right_eye.ssim
    );

    assert!(
        left_eye.psnr_decibels > 38.0 && right_eye.psnr_decibels > 38.0,
        "PSNR {} / {}",
        left_eye.psnr_decibels,
        right_eye.psnr_decibels
    );
    assert!(left_eye.ssim > 0.98 && right_eye.ssim > 0.98, "SSIM {} / {}", left_eye.ssim, right_eye.ssim);
}

#[track_caller]
fn assert_centres_match(result: &RoundTripResult, min_psnr_decibels: f64, min_ssim: f64) {
    assert!(result.left_centre.psnr_decibels > min_psnr_decibels, "Left eye centre PSNR {}", result.left_centre.psnr_decibels);
    assert!(result.right_centre.psnr_decibels > min_psnr_decibels, "Right eye centre PSNR {}", result.right_centre.psnr_decibels);
    assert!(result.left_centre.ssim > min_ssim, "Left eye centre SSIM {}", result.left_centre.ssim);
    assert!(result.right_centre.ssim > min_ssim, "Right eye centre SSIM {}", result.right_centre.ssim);
}

/// `case_name` is the C# `[CallerMemberName]`: the name of the calling test, for the printed
/// numbers. The C# default of `swap_eyes` is true.
#[allow(clippy::too_many_arguments)] // the parameter list of the C# helper
fn run_round_trip(
    frame_width_pixels: i32,
    frame_height_pixels: i32,
    lens_in_left_half: LensPlacement,
    lens_in_right_half: LensPlacement,
    horizon: Rotation,
    blur_sigma: f64,
    swap_eyes: bool,
    case_name: &str,
) -> RoundTripResult {
    let scratch = ScratchFolder::new("RoundTripFFmpegTests");
    let original_path = create_original(&scratch, blur_sigma);
    let fisheye_path = create_dual_fisheye(
        &scratch,
        &original_path,
        frame_width_pixels,
        frame_height_pixels,
        lens_in_left_half,
        lens_in_right_half,
        &horizon,
    );

    let settings = create_settings(lens_in_left_half, lens_in_right_half, horizon, swap_eyes);
    let source = marker_frames::create_source(frame_width_pixels, frame_height_pixels, "rgb24", 8, None);
    let converted_path = convert(&scratch, &fisheye_path, &source, &settings, FilterGraphPurpose::EXPORT, "converted.png");

    let reference_path = create_reference(&scratch, &original_path);

    let result = RoundTripResult {
        whole_frame: ffmpeg_for_geometry_tests::compare(&converted_path, &reference_path, None),
        left_centre: ffmpeg_for_geometry_tests::compare(&converted_path, &reference_path, Some(CENTRE_OF_LEFT_EYE)),
        right_centre: ffmpeg_for_geometry_tests::compare(&converted_path, &reference_path, Some(CENTRE_OF_RIGHT_EYE)),
    };
    let left_centre_against_untouched_original =
        ffmpeg_for_geometry_tests::compare(&converted_path, &original_path, Some(CENTRE_OF_LEFT_EYE));

    println!("{case_name}");
    println!(
        "  (left eye centre against the untouched original: PSNR {:.2} dB, SSIM {:.4})",
        left_centre_against_untouched_original.psnr_decibels, left_centre_against_untouched_original.ssim
    );
    println!("  whole frame:         PSNR {:.2} dB, SSIM {:.4}", result.whole_frame.psnr_decibels, result.whole_frame.ssim);
    println!("  left eye, centre:    PSNR {:.2} dB, SSIM {:.4}", result.left_centre.psnr_decibels, result.left_centre.ssim);
    println!("  right eye, centre:   PSNR {:.2} dB, SSIM {:.4}", result.right_centre.psnr_decibels, result.right_centre.ssim);
    result
}

fn create_settings(
    lens_in_left_half: LensPlacement,
    lens_in_right_half: LensPlacement,
    horizon: Rotation,
    swap_eyes: bool,
) -> ConversionSettings {
    ConversionSettings {
        left_eye: lens_in_left_half.to_calibration(),
        right_eye: lens_in_right_half.to_calibration(),
        swap_eyes,
        horizon,
        output_eye_size_pixels: EYE_SIZE_PIXELS,
        ..ConversionSettings::default()
    }
}

/// Step 1: the reference side-by-side picture. Left eye: FFmpeg's
/// "testsrc2" pattern. Right eye: the same pattern turned upside down.
fn create_original(scratch: &ScratchFolder, blur_sigma: f64) -> String {
    let path = scratch.path_text_of("original.png");
    let blur = if blur_sigma > 0.0 { format!(",gblur=sigma={blur_sigma}") } else { String::new() };
    let graph = format!(
        "testsrc2=s={EYE_SIZE_PIXELS}x{EYE_SIZE_PIXELS},format=gbrp,split=2[l][r0];[r0]hflip,vflip[r];[l][r]hstack=inputs=2{blur},format=rgb24"
    );
    ffmpeg_for_geometry_tests::run(&["-f", "lavfi", "-i", &graph, "-frames:v", "1", &path]);
    path
}

/// The picture the converted result is compared with: the original as
/// v360 reads it.
///
/// When v360 reads a half-equirectangular *input* it takes the 180
/// degrees to span from the centre of the first pixel to the centre of
/// the last one, while it writes an *output* with the 180 degrees
/// spanning the full pixel width (both measured, FFmpeg 7.1). The
/// synthetic camera reads the original through v360, so it sees the
/// original enlarged by 512/511, a quarter of a pixel at 45 degrees.
/// That belongs to the test's camera, not to the conversion under test,
/// so the reference gets the same treatment: one pass through v360 with
/// no change of projection.
fn create_reference(scratch: &ScratchFolder, original_path: &str) -> String {
    let path = scratch.path_text_of("reference.png");
    const READ_AS_V360_DOES: &str = "v360=input=hequirect:output=hequirect:interp=lanczos";
    let graph = format!("[0:v]format=gbrp,split=2[a][b];[a]crop={EYE_SIZE_PIXELS}:{EYE_SIZE_PIXELS}:0:0,{READ_AS_V360_DOES}[l];")
        + &format!(
            "[b]crop={EYE_SIZE_PIXELS}:{EYE_SIZE_PIXELS}:{EYE_SIZE_PIXELS}:0,{READ_AS_V360_DOES}[r];[l][r]hstack=inputs=2,format=rgb24[out]"
        );
    ffmpeg_for_geometry_tests::run(&["-i", original_path, "-filter_complex", &graph, "-map", "[out]", "-frames:v", "1", &path]);
    path
}

/// Step 2: the synthetic camera. Each eye's view is projected to a
/// fisheye circle with v360 and pasted onto a black frame, crossed: the
/// viewer's left eye goes to the lens in the right half of the frame.
///
/// The camera's rotation is the exact opposite of what the conversion
/// will apply (eye offset x horizon), so that a correct conversion gives
/// the original back.
fn create_dual_fisheye(
    scratch: &ScratchFolder,
    original_path: &str,
    frame_width_pixels: i32,
    frame_height_pixels: i32,
    lens_in_left_half: LensPlacement,
    lens_in_right_half: LensPlacement,
    horizon: &Rotation,
) -> String {
    let path = scratch.path_text_of("dual-fisheye.png");

    let project_to_fisheye = |lens: LensPlacement| -> String {
        let camera_rotation =
            V360Rotation::from_matrix(&V360Rotation::combine_eye_and_horizon(&lens.to_calibration(), horizon).inverse());
        format!(
            "v360=input=hequirect:output=fisheye:h_fov={LENS_FOV_DEGREES}:v_fov={LENS_FOV_DEGREES}:w={diameter}:h={diameter}:interp=lanczos\
             :yaw={}:pitch={}:roll={}:rorder=ypr",
            dotnet_text::format_double_custom(camera_rotation.yaw_degrees, 6),
            dotnet_text::format_double_custom(camera_rotation.pitch_degrees, 6),
            dotnet_text::format_double_custom(camera_rotation.roll_degrees, 6),
            diameter = lens.diameter_pixels
        )
    };

    let graph = format!(
        "[0:v]format=gbrp,split=2[a][b];\
         [a]crop={EYE_SIZE_PIXELS}:{EYE_SIZE_PIXELS}:0:0,{}[viewer_left];\
         [b]crop={EYE_SIZE_PIXELS}:{EYE_SIZE_PIXELS}:{EYE_SIZE_PIXELS}:0,{}[viewer_right];\
         color=c=black:s={frame_width_pixels}x{frame_height_pixels},format=gbrp[frame];\
         [frame][viewer_right]overlay=x={}:y={}:format=gbrp[half];\
         [half][viewer_left]overlay=x={}:y={}:format=gbrp,format=rgb24[out]",
        project_to_fisheye(lens_in_right_half),
        project_to_fisheye(lens_in_left_half),
        lens_in_left_half.square_left_pixels,
        lens_in_left_half.square_top_pixels,
        lens_in_right_half.square_left_pixels,
        lens_in_right_half.square_top_pixels
    );

    ffmpeg_for_geometry_tests::run(&["-i", original_path, "-filter_complex", &graph, "-map", "[out]", "-frames:v", "1", &path]);
    path
}

/// Step 3: the conversion under test.
fn convert(
    scratch: &ScratchFolder,
    fisheye_path: &str,
    source: &MediaInfo,
    settings: &ConversionSettings,
    purpose: FilterGraphPurpose,
    output_file_name: &str,
) -> String {
    let path = scratch.path_text_of(output_file_name);
    let graph = filter_graph_builder::build(source, settings, purpose, None, false).unwrap();
    ffmpeg_for_geometry_tests::run(&[
        "-i",
        fisheye_path,
        "-filter_complex",
        &graph,
        "-map",
        OUTPUT_LABEL,
        "-frames:v",
        "1",
        "-pix_fmt",
        "rgb24",
        &path,
    ]);
    path
}
