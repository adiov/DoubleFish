//! Port of tests/DoubleFish.Core.Tests/Calibration/Rf52SampleClipTests.cs.
//!
//! The calibration code on a real RF 5.2mm clip (EOS R5 C, Cinema RAW Light, 8192 x 4320).
//!
//! Supply the clip with DOUBLEFISH_RF52_SAMPLE_CLIP. For an exact comparison with independent
//! per-unit measurements, also supply DOUBLEFISH_RF52_REFERENCE (a local JSON reference).

use super::synthetic_clip::{self, assert_near, ANGLE_TOLERANCE_DEGREES};
use crate::api::{CalibrationSource, ClipCalibrationResult, ViewerEye};
use crate::calibration::camera_exif_facts::CameraExifFacts;
use crate::calibration::{clip_calibration, factory_lens_defaults, lens_data_block_parser, lens_design_agreement};
use crate::support::test_support::assert_equal_precision;
use crate::CancellationToken;

/// Finds the RF 5.2mm sample clip and reads its metadata boxes (the C# class `Rf52SampleClip`).
pub(crate) mod rf52_sample_clip {
    use std::io::Read;

    use crate::calibration::camera_exif_facts::CameraExifFacts;
    use crate::calibration::maker_note_tags;
    use crate::calibration::tiff_reader::{TiffDirectory, TiffReader};

    /// Environment variable that may hold the full path of the clip.
    pub(crate) const PATH_VARIABLE: &str = "DOUBLEFISH_RF52_SAMPLE_CLIP";

    pub(crate) const FRAME_WIDTH_PIXELS: i32 = 8192;
    pub(crate) const FRAME_HEIGHT_PIXELS: i32 = 4320;

    /// Size of a box header: 4 bytes length (counting the header) and 4 bytes type.
    const BOX_HEADER_SIZE_BYTES: usize = 8;

    /// Length of the identifier at the start of a "uuid" box's payload.
    const EXTENSION_IDENTIFIER_SIZE_BYTES: usize = 16;

    /// The clip's metadata lies in the first tens of kilobytes; this much of the file is loaded
    /// instead of buffering the recording.
    const HEADER_BYTES_TO_LOAD: usize = 64 * 1024;

    /// Identifier of the camera maker's metadata container, 85c0b687-820f-11e0-8111-f4ce462b6a48.
    const CAMERA_METADATA_CONTAINER_IDENTIFIER: [u8; 16] =
        [0x85, 0xC0, 0xB6, 0x87, 0x82, 0x0F, 0x11, 0xE0, 0x81, 0x11, 0xF4, 0xCE, 0x46, 0x2B, 0x6A, 0x48];

    pub(crate) fn path_or_skip(test_name: &str) -> Option<String> {
        let path = crate::support::test_support::file(PATH_VARIABLE);
        if path.is_none() {
            assert!(std::env::var_os("DOUBLEFISH_RF52_REFERENCE").is_none(), "set {PATH_VARIABLE} with DOUBLEFISH_RF52_REFERENCE");
            println!("{test_name} skipped: set {PATH_VARIABLE}.");
        }
        path.map(|p| p.to_string_lossy().into_owned())
    }

    pub(super) fn measurements() -> Option<serde_json::Value> {
        let Some(reference) = crate::support::test_support::file("DOUBLEFISH_RF52_REFERENCE") else {
            println!("Per-unit comparison skipped: set DOUBLEFISH_RF52_REFERENCE.");
            return None;
        };
        let bytes = std::fs::read(reference).expect("cannot read DOUBLEFISH_RF52_REFERENCE");
        Some(serde_json::from_slice(&bytes).expect("expected a JSON object of RF52 reference measurements"))
    }

    /// Reads what the calibration needs straight from this container variant, which keeps the
    /// Exif directories as separate boxes instead of inside a thumbnail picture:
    ///
    /// ```text
    /// moov / uuid (camera maker's container) / CMT1 = main directory (camera model)
    ///                                        / CMT2 = Exif directory (lens model)
    ///                                        / CMT3 = maker note directory (lens data block, sensor area)
    /// ```
    ///
    /// Each box payload is a complete TIFF structure of its own: byte order mark, first directory
    /// at 8, value positions counted from the start of that payload.
    pub(crate) fn read_facts_from_metadata_boxes(path: &str) -> CameraExifFacts {
        let mut head = vec![0_u8; HEADER_BYTES_TO_LOAD];
        std::fs::File::open(path).unwrap().read_exact(&mut head).unwrap();

        let movie = find_box(&head, "moov").expect("No moov box in the first 64 kB.");
        let container = find_camera_metadata_container(movie);

        let (main_reader, main_directory) = open_directory(container, "CMT1");
        let (exif_reader, exif_directory) = open_directory(container, "CMT2");
        let (maker_reader, maker_directory) = open_directory(container, "CMT3");

        const MAX_SENSOR_TAG_ITEMS: usize = 64;
        let lens_block_bytes = maker_reader.try_get_value_bytes(maker_directory[&maker_note_tags::LENS_DATA_BLOCK]);
        let lens_block_bytes = lens_block_bytes.expect("the lens data block is readable");
        CameraExifFacts {
            camera_model_name: main_reader.read_text(main_directory[&maker_note_tags::CAMERA_MODEL]),
            lens_name: exif_reader.read_text(exif_directory[&maker_note_tags::LENS_MODEL]),
            lens_data_block_bytes: Some(lens_block_bytes.to_vec()),
            sensor_area_tag_items: maker_reader
                .read_u32_values(maker_directory[&maker_note_tags::SENSOR_AREA_AND_ATTITUDE], MAX_SENSOR_TAG_ITEMS),
            ..CameraExifFacts::default()
        }
    }

    fn open_directory<'data>(container: &'data [u8], box_type: &str) -> (TiffReader<'data>, TiffDirectory) {
        let payload = find_box(container, box_type).unwrap_or_else(|| panic!("No {box_type} box."));
        let reader = TiffReader::try_create(payload).unwrap_or_else(|| panic!("{box_type} is not TIFF data."));
        let directory = reader.try_read_directory(reader.first_directory_offset()).expect("the directory is read");
        (reader, directory)
    }

    fn find_camera_metadata_container(movie: &[u8]) -> &[u8] {
        let mut rest = movie;
        loop {
            let (extension, end_offset) = find_box_and_end(rest, "uuid");
            let extension = extension.expect("No camera metadata container in moov.");
            if extension.starts_with(&CAMERA_METADATA_CONTAINER_IDENTIFIER) {
                return &extension[EXTENSION_IDENTIFIER_SIZE_BYTES..];
            }

            rest = &rest[end_offset..];
        }
    }

    fn find_box<'data>(boxes: &'data [u8], r#type: &str) -> Option<&'data [u8]> {
        find_box_and_end(boxes, r#type).0
    }

    /// Payload of the first box of a type among boxes stored back to back (compact 32-bit sizes
    /// only), and the position just past that box (the length of `boxes` when there is none).
    fn find_box_and_end<'data>(boxes: &'data [u8], r#type: &str) -> (Option<&'data [u8]>, usize) {
        let mut offset = 0;
        while boxes.len() - offset >= BOX_HEADER_SIZE_BYTES {
            let header = &boxes[offset..offset + BOX_HEADER_SIZE_BYTES];
            let size = u32::from_be_bytes([header[0], header[1], header[2], header[3]]) as usize;
            if size < BOX_HEADER_SIZE_BYTES || offset + size > boxes.len() {
                break;
            }

            if &header[4..] == r#type.as_bytes() {
                return (Some(&boxes[offset + BOX_HEADER_SIZE_BYTES..offset + size]), offset + size);
            }

            offset += size;
        }

        (None, boxes.len())
    }
}

/// The stored block, decoded by the same parser the reader uses, is this lens's design (bit for
/// bit the built-in table once the coefficients are rounded to the 32-bit floats the camera
/// stores) plus this unit's factory measurements, and passes the plausibility and design checks.
#[test]
fn lens_data_block_is_the_built_in_design_plus_this_units_measurements() {
    let Some(path) =
        rf52_sample_clip::path_or_skip("lens_data_block_is_the_built_in_design_plus_this_units_measurements")
    else {
        return;
    };
    let facts = rf52_sample_clip::read_facts_from_metadata_boxes(&path);
    const BLOCK_LENGTH_BYTES: usize = 800;
    let block_bytes = facts.lens_data_block_bytes.as_ref().expect("a lens data block");
    assert_eq!(BLOCK_LENGTH_BYTES, block_bytes.len());

    let mut notes = Vec::new();
    let block = lens_data_block_parser::try_parse(block_bytes, &mut notes).expect("the block is decoded");
    assert!(notes.is_empty(), "{notes:?}"); // layout version 0x012D (the 3.9mm sample has 0x013D) is a known one

    let design = factory_lens_defaults::find_by_lens_name(facts.lens_name.as_deref()).expect("a known lens");
    assert!(std::ptr::eq(factory_lens_defaults::rf_52mm_dual_fisheye(), design));
    assert_eq!(None, lens_design_agreement::find_disagreement(&block, design));

    let built_in = factory_lens_defaults::to_lens_data_block(design);
    assert_eq!(built_in.left_circle_center_x_nanometres, block.left_circle_center_x_nanometres);
    assert_eq!(built_in.right_circle_center_x_nanometres, block.right_circle_center_x_nanometres);
    assert_eq!(0, block.left_circle_center_y_nanometres);
    assert_eq!(0, block.right_circle_center_y_nanometres);
    assert_eq!(built_in.image_circle_diameter_nanometres, block.image_circle_diameter_nanometres);
    assert_eq!(built_in.fov_millidegrees, block.fov_millidegrees);
    assert_eq!(built_in.baseline_nanometres, block.baseline_nanometres);
    for index in 0..built_in.distortion_percent_coefficients.len() {
        assert_eq!(
            built_in.distortion_percent_coefficients[index] as f32,
            block.distortion_percent_coefficients[index] as f32
        );
    }

    if let Some(expected) = rf52_sample_clip::measurements() {
        let compare = |side: &str, offsets: serde_json::Value, angles: serde_json::Value, magnification: serde_json::Value| {
            assert!(expected[side]["offset_nm"] == offsets, "{side} unit offsets differ");
            assert!(expected[side]["roll_psi_lambda"] == angles, "{side} unit rotation differs");
            assert!(expected[side]["magnify_raw"] == magnification, "{side} unit magnification differs");
        };
        compare(
            "left",
            serde_json::json!([block.left_center_offset_x_nanometres, block.left_center_offset_y_nanometres]),
            serde_json::json!([block.left_roll_millidegrees, block.left_psi_millidegrees, block.left_lambda_millidegrees]),
            serde_json::json!([block.left_magnify_horizontal_raw, block.left_magnify_vertical_raw]),
        );
        compare(
            "right",
            serde_json::json!([block.right_center_offset_x_nanometres, block.right_center_offset_y_nanometres]),
            serde_json::json!([block.right_roll_millidegrees, block.right_psi_millidegrees, block.right_lambda_millidegrees]),
            serde_json::json!([block.right_magnify_horizontal_raw, block.right_magnify_vertical_raw]),
        );
    }
}

/// The decision step, given the facts as they stand in the file, uses the clip's own block and
/// gives these pixel values.
#[test]
fn facts_from_the_metadata_boxes_resolve_to_this_units_factory_calibration() {
    let Some(path) =
        rf52_sample_clip::path_or_skip("facts_from_the_metadata_boxes_resolve_to_this_units_factory_calibration")
    else {
        return;
    };
    let facts: CameraExifFacts = rf52_sample_clip::read_facts_from_metadata_boxes(&path);

    let result = clip_calibration::resolve(
        Some(&facts),
        rf52_sample_clip::FRAME_WIDTH_PIXELS,
        rf52_sample_clip::FRAME_HEIGHT_PIXELS,
        &mut Vec::new(),
    );

    assert_is_this_units_calibration(&result);
}

/// The public reader on the file itself. This container variant has no embedded thumbnail
/// picture; the reader finds the Exif directories in the boxes CMT1, CMT2 and CMT3 instead and
/// must give this unit's calibration (falling back to the built-in design would lose the unit's
/// data).
#[test]
fn read_gives_this_units_calibration() {
    let Some(path) = rf52_sample_clip::path_or_skip("read_gives_this_units_calibration") else {
        return;
    };
    let info = synthetic_clip::info(&path, rf52_sample_clip::FRAME_WIDTH_PIXELS, rf52_sample_clip::FRAME_HEIGHT_PIXELS);

    let result = clip_calibration::read(&path, &info, &CancellationToken::none()).unwrap();

    assert_is_this_units_calibration(&result);
}

#[track_caller]
fn assert_is_this_units_calibration(result: &ClipCalibrationResult) {
    assert_eq!(CalibrationSource::ClipMetadata, result.source);
    assert_eq!(Some("RF5.2mm F2.8 L DUAL FISHEYE"), result.lens_name.as_deref());
    assert_eq!(Some("Canon EOS R5 C"), result.camera_model_name.as_deref());
    assert!(result.notes.is_empty(), "{:?}", result.notes);

    let model = result.model.as_ref().expect("a model");
    assert_eq!(190.0, model.fov_degrees);
    assert!(model.left_eye_is_right_half_of_frame);
    assert_equal_precision(36.0448, model.sensor_width_millimetres, 6);
    assert_equal_precision(19.008, model.sensor_height_millimetres, 6);
    assert_equal_precision(60.0, model.baseline_millimetres, 6);

    if let Some(expected) = rf52_sample_clip::measurements() {
        for (side, eye) in [("left", &model.left_eye), ("right", &model.right_eye)] {
            let reference = &expected[side];
            let number = |value: &serde_json::Value| value.as_f64().expect("missing numeric eye measurement");
            assert_equal_precision(number(&reference["center_pixels"][0]), eye.center_x_pixels, 3);
            assert_equal_precision(number(&reference["center_pixels"][1]), eye.center_y_pixels, 3);
            assert_equal_precision(number(&reference["radius90_pixels"]), eye.radius_90_pixels, 3);
            assert_equal_precision(number(&reference["magnify"][0]), eye.magnify_horizontal, 6);
            assert_equal_precision(number(&reference["magnify"][1]), eye.magnify_vertical, 6);
            for (index, actual) in [eye.yaw_degrees, eye.pitch_degrees, eye.roll_degrees].into_iter().enumerate() {
                assert_near(number(&reference["yaw_pitch_roll"][index]), actual, ANGLE_TOLERANCE_DEGREES);
            }
        }
        let attitude = &expected["camera_roll_tilt"];
        assert_equal_precision(attitude[0].as_f64().expect("missing reference roll"), model.camera_roll_degrees.unwrap(), 9);
        assert_equal_precision(attitude[1].as_f64().expect("missing reference tilt"), model.camera_tilt_degrees.unwrap(), 9);
    }

    // Image radius from the polynomial alone, from our Python restatement: this lens stays within
    // 0.4 % of "radius proportional to angle" out to the edge of its field.
    assert_near(611.083, model.image_radius_pixels(ViewerEye::Left, 30.0), 0.001);
    assert_near(1219.776, model.image_radius_pixels(ViewerEye::Left, 60.0), 0.001);
    assert_near(1838.142, model.image_radius_pixels(ViewerEye::Left, 90.0), 0.001);
    assert_near(1940.268, model.image_radius_pixels(ViewerEye::Left, 95.0), 0.001);
}
