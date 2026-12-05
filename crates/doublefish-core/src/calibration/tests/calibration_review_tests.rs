//! Port of tests/DoubleFish.Core.Tests/Calibration/CalibrationReviewTests.cs.
//!
//! One test (or a small group) per defect found when the calibration code was reviewed, so that
//! none of them can come back unnoticed: the coordinate convention of the factory centres,
//! scaling to other frame sizes, lens data that is damaged but still "in range", lens data that
//! belongs to a frame of another shape, and a few promises of the public types.

use super::synthetic_clip::{self, BlockValues, ExifOptions, FRAME_HEIGHT, FRAME_WIDTH, LENS_NAME_39};
use crate::api::{
    self, CalibrationSource, ClipCalibrationResult, DistortionCoefficients, FactoryEyeModel, FactoryLensDesign,
    FactoryLensModel, MediaInfo, ProjectionMode, SettingsProblem, SourcePixel, ViewerEye,
};
use crate::calibration::camera_exif_facts::CameraExifFacts;
use crate::calibration::{calibrated_settings, clip_calibration, factory_lens_defaults, Error};
use crate::support::test_support::{assert_equal_precision, ScratchFolder};
use crate::CancellationToken;

/// The C# test class: a folder of its own for the clip files of one test, deleted afterwards.
struct ClipFolder {
    folder: ScratchFolder,
    clip_count: u32,
}

impl ClipFolder {
    fn new(test_name: &str) -> ClipFolder {
        ClipFolder { folder: ScratchFolder::new(test_name), clip_count: 0 }
    }

    /// `ReadAsync(clipBytes, width, height)`: writes the bytes to a new file and reads its calibration.
    fn read(&mut self, clip_bytes: &[u8], width: i32, height: i32) -> ClipCalibrationResult {
        self.clip_count += 1;
        let path = self.folder.path_text_of(&format!("clip-{}.mp4", self.clip_count));
        std::fs::write(&path, clip_bytes).unwrap();
        clip_calibration::read(&path, &synthetic_clip::info(&path, width, height), &CancellationToken::none()).unwrap()
    }

    /// `ReadAsync(clipBytes)` with the default frame size.
    fn read_default(&mut self, clip_bytes: &[u8]) -> ClipCalibrationResult {
        self.read(clip_bytes, FRAME_WIDTH, FRAME_HEIGHT)
    }
}

/// The decision step alone, on Exif data built around the given lens data block.
fn resolve_block(lens_data_block: Vec<u8>, lens_name: Option<&str>) -> ClipCalibrationResult {
    let mut notes = Vec::new();
    let exif = synthetic_clip::exif(&ExifOptions {
        lens_name: lens_name.map(str::to_string),
        lens_data_block: Some(lens_data_block),
        ..ExifOptions::default()
    });
    let facts = CameraExifFacts::try_read_from_jpeg(&synthetic_clip::jpeg(&exif), &mut notes);
    clip_calibration::resolve(facts.as_ref(), FRAME_WIDTH, FRAME_HEIGHT, &mut notes)
}

fn resolve_values(values: &BlockValues, lens_name: Option<&str>) -> ClipCalibrationResult {
    resolve_block(synthetic_clip::lens_data_block(values), lens_name)
}

fn clip_info(path: &str) -> MediaInfo {
    synthetic_clip::info(path, FRAME_WIDTH, FRAME_HEIGHT)
}

fn rf_s_39_model(width: i32, height: i32) -> FactoryLensModel {
    factory_lens_defaults::create_model(factory_lens_defaults::rf_s_39mm_dual_fisheye(), width, height, None, None).unwrap()
}

fn any_note_contains(result: &ClipCalibrationResult, part: &str) -> bool {
    result.notes.iter().any(|note| note.contains(part))
}

fn is_argument_error<T>(result: &Result<T, Error>) -> bool {
    matches!(result, Err(Error::Api(api::Error::Argument { .. })))
}

// ---- Coordinate convention (the half pixel) ----------------------------------

#[test]
fn factory_centres_are_frame_coordinates_from_the_corner_so_the_design_is_symmetric_about_the_frame_middle() {
    // The design puts the circles 5.9 mm either side of the sensor middle.
    // Measured from the frame's left edge, the middle of a 3840 px frame is 1920.0
    // (as a pixel index it would be 1919.5).
    let model =
        factory_lens_defaults::create_model(factory_lens_defaults::rf_s_39mm_dual_fisheye(), 3840, 2160, Some(22.32), Some(12.15))
            .unwrap();

    assert_equal_precision(1920.0, (model.left_eye.center_x_pixels + model.right_eye.center_x_pixels) / 2.0, 9);

    // A centred design on a sensor area exactly as tall as the frame sits at mid height: 1080.0.
    let square_pixels = rf_s_39_model(3840, 2160);
    assert_equal_precision(1080.0, square_pixels.left_eye.center_y_pixels, 9);
}

#[test]
fn fast_path_settings_take_the_factory_centre_unchanged_and_a_resampler_subtracts_half_a_pixel() {
    let eye = FactoryEyeModel::new(2887.65, 1055.72, 1043.07, 1.0, 1.0, 0.0, 0.0, 0.0);
    let model = FactoryLensModel { left_eye: eye, ..rf_s_39_model(3840, 2160) };

    // EyeCalibration counts from the frame corner too: no half pixel in between.
    let fast_path = model.equivalent_ideal_fisheye(ViewerEye::Left);
    assert_eq!(2887.65, fast_path.center_x_pixels);
    assert_eq!(1055.72, fast_path.center_y_pixels);

    // Straight ahead lands on the optical centre; as a pixel index that is half a pixel less.
    let centre: SourcePixel = model.project_to_source(ViewerEye::Left, 0.0, 0.0);
    assert_equal_precision(2887.65, centre.x_pixels, 9);
    assert_equal_precision(1055.72, centre.y_pixels, 9);
    assert_equal_precision(2887.15, centre.x_pixel_index(), 9);
    assert_equal_precision(1055.22, centre.y_pixel_index(), 9);
    assert_eq!(0.5, FactoryLensModel::PIXEL_INDEX_TO_FRAME_COORDINATE_OFFSET_PIXELS);
}

// ---- Scaling -----------------------------------------------------------------

#[test]
fn reading_at_half_size_and_scaling_the_full_size_model_give_the_same_model() {
    let mut folder = ClipFolder::new("reading_at_half_size");
    let clip = synthetic_clip::mp4_with_default_lens_data();
    let read_at_half_size = folder.read(&clip, 1920, 1080).model.unwrap();
    let scaled_to_half_size = folder.read_default(&clip).model.unwrap().scale_to(1920, 1080).unwrap();

    for eye in [ViewerEye::Left, ViewerEye::Right] {
        assert_equal_precision(read_at_half_size.get_eye(eye).center_x_pixels, scaled_to_half_size.get_eye(eye).center_x_pixels, 9);
        assert_equal_precision(read_at_half_size.get_eye(eye).center_y_pixels, scaled_to_half_size.get_eye(eye).center_y_pixels, 9);
        assert_equal_precision(read_at_half_size.get_eye(eye).radius_90_pixels, scaled_to_half_size.get_eye(eye).radius_90_pixels, 9);
        assert_eq!(read_at_half_size.get_eye(eye).magnify_vertical, scaled_to_half_size.get_eye(eye).magnify_vertical);
    }
}

#[test]
fn scale_to_refuses_a_padded_or_cropped_frame() {
    let model = rf_s_39_model(3840, 2160);

    // 1920 x 1088 is 8 rows more than the half-size picture: padding or a crop, we cannot know which.
    assert!(matches!(model.scale_to(1920, 1088), Err(api::Error::Argument { .. })));
    assert!(matches!(model.scale_to(1920, 1082), Err(api::Error::Argument { .. })));
    assert!(is_argument_error(&calibrated_settings::create(
        &synthetic_clip::info("padded.mp4", 1920, 1088),
        &model,
        ProjectionMode::Fast
    )));

    // Scaling up is judged in the pixels of the smaller frame, so it is as tolerant as scaling down.
    let small = model.scale_to(854, 480).unwrap();
    assert_eq!(3840, small.scale_to(3840, 2160).unwrap().frame_width_pixels);
}

#[test]
fn scale_to_a_size_rounded_by_less_than_a_pixel_stretches_the_model_exactly() {
    // 3840 x 2160 at width 854 would be 480.375 rows high; 480 is that picture squeezed a little.
    let eye = FactoryEyeModel::new(2887.65, 1055.72, 1043.07, 1.0257, 1.0262, 0.1, 0.3, -0.1);
    let model = FactoryLensModel { left_eye: eye, ..rf_s_39_model(3840, 2160) };
    let small = model.scale_to(854, 480).unwrap();

    const SCALE_X: f64 = 854.0 / 3840.0;
    const SCALE_Y: f64 = 480.0 / 2160.0;
    assert_equal_precision(1055.72 * SCALE_Y, small.left_eye.center_y_pixels, 9);
    assert_equal_precision(1043.07 * SCALE_X, small.left_eye.radius_90_pixels, 9);
    assert_eq!(1.0257, small.left_eye.magnify_horizontal);

    // Every direction lands on the same point of the (squeezed) picture.
    for (longitude, latitude) in [(0.0, 0.0), (25.0, 40.0), (-50.0, -20.0), (5.0, -65.0)] {
        let full = model.project_to_source(ViewerEye::Left, longitude, latitude);
        let scaled = small.project_to_source(ViewerEye::Left, longitude, latitude);
        assert_equal_precision(full.x_pixels * SCALE_X, scaled.x_pixels, 9);
        assert_equal_precision(full.y_pixels * SCALE_Y, scaled.y_pixels, 9);
    }
}

// ---- Lens data damaged inside the old "accepted" ranges -------------------------

#[test]
fn damaged_distortion_coefficient_falls_back_to_the_design_with_a_note() {
    // One flipped bit in the exponent of k1: a finite number, so the old check passed it.
    let values = BlockValues {
        coefficients: vec![1.0099580702085716E+36_f32, -6.548597, 0.381183, 2.281880, 1.585225, -0.586418],
        ..BlockValues::default()
    };

    let result = resolve_values(&values, Some(LENS_NAME_39));

    assert_eq!(CalibrationSource::LensDefault, result.source);
    assert!(result.notes.iter().any(|note| note.contains("failed validation") && note.contains("distortion")));
    assert!(any_note_contains(&result, "built-in design values"));
    let settings = calibrated_settings::create(&clip_info("clip.mp4"), result.model.as_ref().unwrap(), ProjectionMode::Fast).unwrap();
    assert!(!settings.validate(Some(&clip_info("clip.mp4"))).iter().any(SettingsProblem::is_error));
}

#[test]
fn damaged_field_of_view_is_not_accepted_as_this_units_data() {
    // 140000 with one bit flipped: 8.9 degrees, which would enlarge the picture scale fifteen times.
    let values = BlockValues { fov_millidegrees: 8928, ..BlockValues::default() };

    let known_lens = resolve_values(&values, Some(LENS_NAME_39));
    assert_eq!(CalibrationSource::LensDefault, known_lens.source);
    assert_eq!(140.0, known_lens.model.as_ref().unwrap().fov_degrees);
    assert!(any_note_contains(&known_lens, "field of view"));

    let unknown_lens = resolve_values(&values, None);
    assert_eq!(CalibrationSource::None, unknown_lens.source);
    assert!(any_note_contains(&unknown_lens, "field of view"));
}

#[test]
fn field_of_view_of_another_lens_disagrees_with_the_named_lens() {
    for fov_millidegrees in [
        100_000, // 100 degrees: a possible lens, but not the one the clip names
        190_000,
    ] {
        let values = BlockValues { fov_millidegrees, ..BlockValues::default() };
        let result = resolve_values(&values, Some(LENS_NAME_39));

        assert_eq!(CalibrationSource::LensDefault, result.source);
        assert!(any_note_contains(&result, "does not match the lens it names"));

        // Without a name to compare with, an in-range value has to be believed.
        assert_eq!(CalibrationSource::ClipMetadata, resolve_values(&values, None).source);
    }
}

#[test]
fn design_values_far_from_the_named_lens_are_treated_as_damage() {
    let wrong_diameter = BlockValues { diameter: 9_431_080 / 2, ..BlockValues::default() };
    let wrong_centre = BlockValues { left_center_x: 4_000_000, ..BlockValues::default() };
    let wrong_centre_height = BlockValues { right_center_y: 1_500_000, ..BlockValues::default() };
    let wrong_distortion = BlockValues {
        coefficients: vec![0.002968, -16.548597, 0.381183, 2.281880, 1.585225, -0.586418],
        ..BlockValues::default()
    };

    for values in [wrong_diameter, wrong_centre, wrong_centre_height, wrong_distortion] {
        let result = resolve_values(&values, Some(LENS_NAME_39));
        assert_eq!(CalibrationSource::LensDefault, result.source);
        assert!(any_note_contains(&result, "does not match the lens it names"));
    }

    // Small differences, as a retuned production revision might have, are accepted.
    let slightly_different = BlockValues {
        diameter: 9_500_000,
        fov_millidegrees: 141_000,
        left_center_x: 5_950_000,
        coefficients: vec![0.002968, -6.4, 0.381183, 2.281880, 1.585225, -0.586418],
        ..BlockValues::default()
    };
    let accepted = resolve_values(&slightly_different, Some(LENS_NAME_39));
    assert_eq!(CalibrationSource::ClipMetadata, accepted.source);
    assert!(accepted.notes.is_empty());
}

#[test]
fn both_circles_in_the_same_half_of_the_frame_are_refused() {
    // Lens unknown, so nothing to compare with: design centre just left of the middle,
    // unit offset carries it across. The finished model has both centres in the right half.
    let values = BlockValues { right_center_x: -100_000, right_x0: 500_000, ..BlockValues::default() };

    let result = resolve_values(&values, None);

    assert_eq!(CalibrationSource::None, result.source);
    assert!(any_note_contains(&result, "same half"));

    // And design centres on the same side are refused by the block check itself.
    let same_side = resolve_values(&BlockValues { right_center_x: 3_000_000, ..BlockValues::default() }, None);
    assert_eq!(CalibrationSource::None, same_side.source);
    assert!(any_note_contains(&same_side, "opposite sides"));
}

#[test]
fn every_single_bit_flip_in_the_lens_values_is_either_reported_or_harmless() {
    // The fields the projection uses: design section 0x60..0x93 and per-unit section 0xB0..0xE7.
    let good = synthetic_clip::lens_data_block(&BlockValues::default());
    let reference = resolve_block(good.clone(), Some(LENS_NAME_39)).model.unwrap();
    let info = clip_info("clip.mp4");
    let mut reported = 0;
    let mut accepted = 0;

    for (start, end) in [(0x60_usize, 0x94_usize), (0xB0, 0xE8)] {
        for bit in start * 8..end * 8 {
            let mut damaged = good.clone();
            damaged[bit / 8] ^= 1 << (bit % 8);
            let result = resolve_block(damaged, Some(LENS_NAME_39));
            let position = format!("bit {} of block byte 0x{:02X}", bit % 8, bit / 8);

            if result.source != CalibrationSource::ClipMetadata {
                // The lens is known, so the fallback is its design, and the user is told.
                reported += 1;
                assert!(result.source == CalibrationSource::LensDefault, "{position}");
                assert!(!result.notes.is_empty());
                continue;
            }

            // Accepted as this unit's data: then it must still be a usable description of this lens.
            accepted += 1;
            let model = result.model.unwrap();
            assert!((model.fov_degrees - reference.fov_degrees).abs() <= reference.fov_degrees * 0.05, "{position}");
            assert!(((model.left_eye.radius_90_pixels / reference.left_eye.radius_90_pixels) - 1.0).abs() <= 0.11, "{position}");
            assert!(model.left_eye.center_x_pixels > 1920.0 && model.right_eye.center_x_pixels < 1920.0, "{position}");
            let mut angle = 5.0;
            while angle <= 70.0 {
                let factor_difference = model.distortion_percent_coefficients.distortion_factor(angle / 90.0)
                    - reference.distortion_percent_coefficients.distortion_factor(angle / 90.0);
                assert!(factor_difference.abs() <= 0.02, "{position}");
                angle += 5.0;
            }

            let settings = calibrated_settings::create(&info, &model, ProjectionMode::Fast).unwrap();
            assert!(settings.validate(Some(&info)).iter().all(|problem| !problem.is_error()), "{position}");
        }
    }

    // Both outcomes occur: high bits are caught, the lowest bits change nothing that matters.
    assert!(reported >= 300, "reported {reported}");
    assert!(accepted >= 1, "accepted {accepted}");
}

// ---- Lens data of another frame shape ---------------------------------------------

#[test]
fn frame_of_another_shape_than_the_recorded_sensor_area_gives_no_model() {
    let mut folder = ClipFolder::new("frame_of_another_shape");
    for (width, height) in [
        (2160, 3840), // portrait
        (4096, 2160), // wider than the 16:9 sensor area
        (3840, 2400), // taller
        (i32::MAX, i32::MAX),
    ] {
        let result = folder.read(&synthetic_clip::mp4_with_default_lens_data(), width, height);

        assert_eq!(CalibrationSource::None, result.source);
        assert!(result.model.is_none());
        assert!(any_note_contains(&result, "different shape"));
        assert_eq!(Some(LENS_NAME_39), result.lens_name.as_deref());
    }
}

#[test]
fn frame_of_the_same_shape_is_accepted() {
    let mut folder = ClipFolder::new("frame_of_the_same_shape");
    for (width, height) in [
        (3840, 2160), // the sensor area implies 2159.4 rows
        (1920, 1080),
        (1280, 720),
        (854, 480),
    ] {
        let result = folder.read(&synthetic_clip::mp4_with_default_lens_data(), width, height);

        assert_eq!(CalibrationSource::ClipMetadata, result.source);
        assert!(result.notes.is_empty());
    }
}

// ---- Promises of the public types ---------------------------------------------------

#[test]
fn model_says_which_eye_is_in_which_half_of_the_frame() {
    let crossed = rf_s_39_model(3840, 2160);
    assert_eq!(ViewerEye::Right, crossed.eye_in_left_half_of_frame());
    assert_eq!(ViewerEye::Left, crossed.eye_in_right_half_of_frame());
    assert!(crossed.get_eye(crossed.eye_in_left_half_of_frame()).center_x_pixels < 1920.0);
    assert!(crossed.get_eye(crossed.eye_in_right_half_of_frame()).center_x_pixels > 1920.0);

    // The way to fill ConversionSettings by hand, and what CalibratedSettings.Create does.
    let settings = calibrated_settings::create(&clip_info("clip.mp4"), &crossed, ProjectionMode::Fast).unwrap();
    assert_eq!(crossed.equivalent_ideal_fisheye(crossed.eye_in_left_half_of_frame()), settings.left_eye);
    assert_eq!(crossed.equivalent_ideal_fisheye(crossed.eye_in_right_half_of_frame()), settings.right_eye);

    let uncrossed = FactoryLensModel {
        left_eye: crossed.right_eye,
        right_eye: crossed.left_eye,
        left_eye_is_right_half_of_frame: false,
        ..crossed
    };
    assert_eq!(ViewerEye::Left, uncrossed.eye_in_left_half_of_frame());
    assert_eq!(ViewerEye::Right, uncrossed.eye_in_right_half_of_frame());
}

#[test]
fn built_in_design_list_cannot_be_changed_through_a_cast() {
    // The C# also checks that the list is not an array and that writing through `IList` throws;
    // the Rust list is a shared slice, which the compiler does not let anyone write to.
    assert!(std::ptr::eq(
        factory_lens_defaults::rf_52mm_dual_fisheye(),
        factory_lens_defaults::find_by_lens_name(Some("RF5.2mm F2.8 L DUAL FISHEYE")).unwrap()
    ));
}

#[test]
fn two_reads_of_the_same_clip_are_equal_and_the_notes_are_read_only() {
    let mut folder = ClipFolder::new("two_reads_of_the_same_clip");

    // A clip without sensor area: the result carries a note, so the notes take part in the comparison.
    let clip = synthetic_clip::mp4(&synthetic_clip::jpeg(&synthetic_clip::exif(&ExifOptions {
        include_sensor_area: false,
        ..ExifOptions::default()
    })));
    let first = folder.read_default(&clip);
    let second = folder.read_default(&clip);

    // The C# also checks that the two note lists are different objects, that the hash codes agree
    // and that the list cannot be written to through a cast; none of that exists for a `Vec` owned
    // by each result.
    assert!(!first.notes.is_empty());
    assert_eq!(first, second);
    assert!(first == second);

    assert_ne!(first, ClipCalibrationResult { notes: vec!["Something else.".to_string()], ..first.clone() });
    assert_ne!(first, ClipCalibrationResult { notes: Vec::new(), ..first.clone() });
    assert_ne!(first, ClipCalibrationResult { lens_name: Some("Another lens".to_string()), ..first.clone() });

    // Also for a clean read (no notes at all).
    let clean = folder.read_default(&synthetic_clip::mp4_with_default_lens_data());
    assert_eq!(clean, folder.read_default(&synthetic_clip::mp4_with_default_lens_data()));
}

#[test]
fn a_device_path_gives_none_with_a_note_not_an_undocumented_exception() {
    if !cfg!(windows) {
        return; // "NUL" is the Windows null device; elsewhere it would be an ordinary missing file.
    }

    let result = clip_calibration::read("NUL", &clip_info("NUL"), &CancellationToken::none()).unwrap();

    assert_eq!(CalibrationSource::None, result.source);
    assert!(any_note_contains(&result, "not an ordinary file"));
}

#[test]
fn create_model_refuses_a_design_with_an_impossible_field_of_view() {
    for fov_degrees in [
        0.0,
        -5.0,
        f64::NAN,
        f64::INFINITY,
        1e9,
        5.0,   // below the smallest field of view of a dual lens
        340.0, // beyond what the lens model can describe
    ] {
        let design = FactoryLensDesign { fov_degrees, ..factory_lens_defaults::rf_s_39mm_dual_fisheye().clone() };

        let result = factory_lens_defaults::create_model(&design, 3840, 2160, None, None);
        assert!(is_argument_error(&result), "{fov_degrees}");
        assert!(result.unwrap_err().to_string().contains("not usable"), "{fov_degrees}");
    }
}

#[test]
fn create_model_refuses_other_impossible_design_values_with_a_readable_message() {
    let good = factory_lens_defaults::rf_s_39mm_dual_fisheye();
    let impossible = [
        FactoryLensDesign { image_circle_diameter_millimetres: 5000.0, ..good.clone() },
        FactoryLensDesign { image_circle_diameter_millimetres: 0.0, ..good.clone() },
        FactoryLensDesign { image_circle_diameter_millimetres: f64::NAN, ..good.clone() },
        FactoryLensDesign { circle_center_offset_millimetres: 0.0, ..good.clone() },
        FactoryLensDesign { circle_center_offset_millimetres: 1e12, ..good.clone() },
        FactoryLensDesign { baseline_millimetres: -1.0, ..good.clone() },
        FactoryLensDesign {
            distortion_percent_coefficients: DistortionCoefficients::new(&[0.0, -400.0, 0.0, 0.0, 0.0, 0.0]).unwrap(),
            ..good.clone()
        },
        FactoryLensDesign { lens_name: " ".to_string(), ..good.clone() },
    ];

    for design in &impossible {
        let result = factory_lens_defaults::create_model(design, 3840, 2160, None, None);
        assert!(is_argument_error(&result), "{design:?}");
        assert!(result.unwrap_err().to_string().contains("not usable"), "{design:?}");
    }

    // The built-in designs pass at any sensible frame size.
    for design in factory_lens_defaults::all() {
        assert_eq!(design.fov_degrees, factory_lens_defaults::create_model(design, 1920, 1080, None, None).unwrap().fov_degrees);
    }
}
