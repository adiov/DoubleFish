//! Port of tests/DoubleFish.Core.Tests/Calibration/LensDataParsingTests.cs.
//!
//! The byte-level readers on small synthetic inputs: the lens data block, the sensor area tag,
//! TIFF directories and the JPEG wrapper, including damaged and hostile data. None of them may
//! fail.

use super::synthetic_clip::{self, BlockValues, Entry, ExifOptions, TiffBuilder};
use crate::calibration::camera_exif_facts::CameraExifFacts;
use crate::calibration::sensor_area_tag::SensorAreaTag;
use crate::calibration::tiff_reader::TiffReader;
use crate::calibration::{factory_lens_defaults, jpeg_exif_locator, lens_data_block_parser};
use crate::support::test_support::assert_equal_precision;

fn default_block() -> Vec<u8> {
    synthetic_clip::lens_data_block(&BlockValues::default())
}

// ---- Lens data block -------------------------------------------------------

#[test]
fn lens_data_block_is_decoded_field_by_field() {
    let mut notes = Vec::new();

    let block = lens_data_block_parser::try_parse(&default_block(), &mut notes);

    let block = block.expect("the block is decoded");
    assert!(notes.is_empty());
    assert_eq!(5_900_000, block.left_circle_center_x_nanometres);
    assert_eq!(0, block.left_circle_center_y_nanometres);
    assert_eq!(-5_900_000, block.right_circle_center_x_nanometres);
    assert_eq!(9_431_080, block.image_circle_diameter_nanometres);
    assert_eq!(140_000, block.fov_millidegrees);
    assert_eq!(60_000_000, block.baseline_nanometres);
    assert_eq!(6, block.distortion_percent_coefficients.len());
    assert_equal_precision(0.002968, block.distortion_percent_coefficients[0], 7);
    assert_equal_precision(-6.548597, block.distortion_percent_coefficients[1], 6);
    assert_equal_precision(-0.586418, block.distortion_percent_coefficients[5], 6);
    assert_eq!(-275_549, block.left_center_offset_x_nanometres);
    assert_eq!(139_289, block.left_center_offset_y_nanometres);
    assert_eq!(-13_361, block.right_center_offset_x_nanometres);
    assert_eq!(-59_532, block.right_center_offset_y_nanometres);
    assert_eq!(-93, block.left_roll_millidegrees);
    assert_eq!(304, block.left_psi_millidegrees);
    assert_eq!(3, block.left_lambda_millidegrees);
    assert_eq!(-82, block.right_roll_millidegrees);
    assert_eq!(502, block.right_psi_millidegrees);
    assert_eq!(-79, block.right_lambda_millidegrees);
    assert_eq!(16805_u32, block.left_magnify_horizontal_raw);
    assert_eq!(16813_u32, block.left_magnify_vertical_raw);
    assert_eq!(16768_u32, block.right_magnify_horizontal_raw);
    assert_eq!(16768_u32, block.right_magnify_vertical_raw);
}

#[test]
fn lens_data_block_reads_calibration_shifts_only_inside_the_declared_block() {
    for (used_bytes, lx, ly, rx, ry) in [(320_u32, 12345, -23456, -34567, 45678), (0xE8_u32, 0, 0, 0, 0)] {
        let mut data = default_block();
        synthetic_clip::write_u32(&mut data, 0x20, used_bytes);
        synthetic_clip::write_u32(&mut data, 0x2C, used_bytes - 0xB0);
        synthetic_clip::write_i32(&mut data, 0xE8, 12345);
        synthetic_clip::write_i32(&mut data, 0xEC, -23456);
        synthetic_clip::write_i32(&mut data, 0xF0, -34567);
        synthetic_clip::write_i32(&mut data, 0xF4, 45678);

        let block = lens_data_block_parser::try_parse(&data, &mut Vec::new());

        let block = block.expect("the block is decoded");
        assert_eq!((lx, ly), block.left_calibration_shift_nanometres);
        assert_eq!((rx, ry), block.right_calibration_shift_nanometres);
    }
}

#[test]
fn lens_data_block_truncated_is_refused() {
    let block = default_block()[..lens_data_block_parser::MINIMUM_BLOCK_LENGTH_BYTES - 1].to_vec();
    assert_refused(&block, "too short");
    assert_refused(&[], "too short");
}

#[test]
fn lens_data_block_wrong_marker_is_refused() {
    let mut block = default_block();
    block[0] = 0x12;
    block[1] = 0x34;
    assert_refused(&block, "marker");
}

#[test]
fn lens_data_block_unknown_version_is_accepted_with_a_remark() {
    let mut block = default_block();
    block[3] = 0x3E;
    let mut notes = Vec::new();

    assert!(lens_data_block_parser::try_parse(&block, &mut notes).is_some());
    assert!(notes.iter().any(|note| note.contains("layout version 0x013E")));
}

#[test]
fn lens_data_block_inconsistent_header_is_refused() {
    for (offset, value) in [
        (0x20, 321_u32),        // total does not equal the sum of the parts
        (0x20, 0_u32),          // nothing in use
        (0x20, 0xFFFF_FFFF_u32), // absurd total
        (0x28, 0xFFFF_FF00_u32), // absurd section length
        (0x24, 0x8000_0000_u32), // absurd section position
    ] {
        let mut block = default_block();
        synthetic_clip::write_u32(&mut block, offset, value);
        assert_refused(&block, "header is inconsistent");
    }
}

#[test]
fn lens_data_block_consistent_but_unknown_layout_is_refused() {
    // Sections that add up, but sit elsewhere: 100 + 76 + 144 = 320.
    let mut block = default_block();
    synthetic_clip::write_u32(&mut block, 0x24, 100);
    synthetic_clip::write_u32(&mut block, 0x28, 76);
    assert_refused(&block, "unknown layout");
}

#[test]
fn lens_data_block_used_length_beyond_the_block_is_refused() {
    // A block cut to its minimum length whose header claims more: 96 + 80 + 400 = 576.
    let mut block = default_block()[..lens_data_block_parser::MINIMUM_BLOCK_LENGTH_BYTES].to_vec();
    synthetic_clip::write_u32(&mut block, 0x20, 576);
    synthetic_clip::write_u32(&mut block, 0x2C, 400);
    assert_refused(&block, "header is inconsistent");
}

#[test]
fn lens_data_block_values_outside_what_a_lens_can_have_are_refused() {
    let block_of = synthetic_clip::lens_data_block;
    let defaults = BlockValues::default;
    assert_refused(&block_of(&BlockValues { left_x0: 1_000_001, ..defaults() }), "optical centre offset");
    assert_refused(&block_of(&BlockValues { right_y0: i32::MIN, ..defaults() }), "optical centre offset");
    assert_refused(&block_of(&BlockValues { right_lambda: 5_001, ..defaults() }), "per-eye angle");
    assert_refused(&block_of(&BlockValues { left_roll: -5_001, ..defaults() }), "per-eye angle");
    assert_refused(&block_of(&BlockValues { fov_millidegrees: 0, ..defaults() }), "field of view");
    assert_refused(&block_of(&BlockValues { fov_millidegrees: 360_001, ..defaults() }), "field of view");
    assert_refused(&block_of(&BlockValues { diameter: -5, ..defaults() }), "diameter");
    assert_refused(&block_of(&BlockValues { left_magnify_x: 0, ..defaults() }), "magnification");
    assert_refused(&block_of(&BlockValues { right_magnify_y: 0xFFFF_FFFF, ..defaults() }), "magnification");
    assert_refused(
        &block_of(&BlockValues { coefficients: vec![0.0, f32::NAN, 0.0, 0.0, 0.0, 0.0], ..defaults() }),
        "distortion coefficient",
    );
}

#[test]
fn lens_data_block_values_exactly_on_the_limits_are_accepted() {
    let block = synthetic_clip::lens_data_block(&BlockValues {
        left_x0: 1_000_000,
        right_y0: -1_000_000,
        left_psi: 5_000,
        right_roll: -5_000,
        ..BlockValues::default()
    });
    assert!(lens_data_block_parser::try_parse(&block, &mut Vec::new()).is_some());

    let design_limits = synthetic_clip::lens_data_block(&BlockValues {
        fov_millidegrees: lens_data_block_parser::MIN_FOV_MILLIDEGREES,
        left_magnify_x: lens_data_block_parser::MIN_MAGNIFY_RAW,
        right_magnify_y: lens_data_block_parser::MAX_MAGNIFY_RAW,
        baseline: lens_data_block_parser::MAX_BASELINE_NANOMETRES,
        ..BlockValues::default()
    });
    assert!(lens_data_block_parser::try_parse(&design_limits, &mut Vec::new()).is_some());
}

#[test]
fn lens_data_block_design_values_no_dual_lens_can_have_are_refused() {
    use lens_data_block_parser as parser;
    let block_of = synthetic_clip::lens_data_block;
    let defaults = BlockValues::default;

    // These all lie inside "any finite number", which is why each needs its own range.
    assert_refused(&block_of(&BlockValues { fov_millidegrees: parser::MIN_FOV_MILLIDEGREES - 1, ..defaults() }), "field of view");
    assert_refused(&block_of(&BlockValues { fov_millidegrees: parser::MAX_FOV_MILLIDEGREES + 1, ..defaults() }), "field of view");
    assert_refused(&block_of(&BlockValues { diameter: parser::MAX_SENSOR_DISTANCE_NANOMETRES + 1, ..defaults() }), "diameter");
    assert_refused(&block_of(&BlockValues { baseline: 0, ..defaults() }), "baseline");
    assert_refused(&block_of(&BlockValues { baseline: parser::MAX_BASELINE_NANOMETRES + 1, ..defaults() }), "baseline");
    assert_refused(&block_of(&BlockValues { left_center_y: i32::MIN, ..defaults() }), "design circle centre");
    assert_refused(&block_of(&BlockValues { right_center_x: 5_900_000, ..defaults() }), "opposite sides");
    assert_refused(&block_of(&BlockValues { left_center_x: 0, ..defaults() }), "opposite sides");
    assert_refused(&block_of(&BlockValues { left_magnify_x: parser::MIN_MAGNIFY_RAW - 1, ..defaults() }), "magnification");
    assert_refused(&block_of(&BlockValues { right_magnify_x: parser::MAX_MAGNIFY_RAW + 1, ..defaults() }), "magnification");

    // Coefficients that are finite but describe no lens: a factor far from 1 ...
    assert_refused(
        &block_of(&BlockValues { coefficients: vec![1.0e36, 0.0, 0.0, 0.0, 0.0, 0.0], ..defaults() }),
        "distortion coefficients give a factor",
    );
    assert_refused(
        &block_of(&BlockValues { coefficients: vec![-80.0, 0.0, 0.0, 0.0, 0.0, 0.0], ..defaults() }),
        "distortion coefficients give a factor",
    );

    // ... or an image radius that turns back inside the field (t x D(t) peaks near 58 degrees here).
    assert_refused(
        &block_of(&BlockValues { coefficients: vec![0.0, -80.0, 0.0, 0.0, 0.0, 0.0], ..defaults() }),
        "stop growing",
    );
}

#[test]
fn built_in_designs_pass_the_same_checks_as_clip_data_over_the_whole_modelled_field() {
    for design in factory_lens_defaults::all() {
        assert_eq!(None, lens_data_block_parser::find_problem(&factory_lens_defaults::to_lens_data_block(design)));
    }
}

#[track_caller]
fn assert_refused(block: &[u8], expected_note_part: &str) {
    let mut notes = Vec::new();
    assert!(lens_data_block_parser::try_parse(block, &mut notes).is_none());
    // `StringComparison.OrdinalIgnoreCase`.
    let expected = expected_note_part.to_uppercase();
    assert!(notes.iter().any(|note| note.to_uppercase().contains(&expected)), "{notes:?}");
}

// ---- Sensor area tag -------------------------------------------------------

#[test]
fn sensor_area_tag_gives_area_and_signed_attitude() {
    let mut notes = Vec::new();

    let tag = SensorAreaTag::try_parse(&synthetic_clip::sensor_area_items(3598, 25), &mut notes);

    let tag = tag.expect("the tag is decoded");
    assert!(notes.is_empty());
    assert_eq!(22_320_000, tag.sensor_width_nanometres);
    assert_eq!(12_551_280, tag.sensor_height_nanometres);
    assert_equal_precision(-0.2, tag.camera_roll_degrees.unwrap(), 9);
    assert_equal_precision(2.5, tag.camera_tilt_degrees.unwrap(), 9);
}

#[test]
fn sensor_area_tag_negative_tilt_stored_as_twos_complement_is_read() {
    let tag = SensorAreaTag::try_parse(&synthetic_clip::sensor_area_items(0, -30_i32 as u32), &mut Vec::new());
    assert_equal_precision(-3.0, tag.unwrap().camera_tilt_degrees.unwrap(), 9);
}

#[test]
fn sensor_area_tag_bad_content_is_handled() {
    let mut notes = Vec::new();

    assert!(SensorAreaTag::try_parse(&[40, 0, 22_320_000], &mut notes).is_none()); // too short
    assert!(SensorAreaTag::try_parse(&[40, 0, 0, 12_551_280, 0, 0], &mut notes).is_none()); // zero width
    assert!(SensorAreaTag::try_parse(&[40, 0, 22_320_000, 0xFFFF_FFFF, 0, 0], &mut notes).is_none()); // absurd height
    assert_eq!(3, notes.len());

    // Area without attitude items: usable, attitude unknown.
    let area_only = SensorAreaTag::try_parse(&[40, 0, 22_320_000, 12_551_280], &mut notes);
    let area_only = area_only.expect("the area is usable");
    assert!(area_only.camera_roll_degrees.is_none());

    // Attitude out of range: area kept, attitude dropped with a remark.
    let bad_attitude = SensorAreaTag::try_parse(&synthetic_clip::sensor_area_items(99_999, 0), &mut notes);
    let bad_attitude = bad_attitude.expect("the area is kept");
    assert!(bad_attitude.camera_roll_degrees.is_none());
    assert!(bad_attitude.camera_tilt_degrees.is_none());
    assert_eq!(4, notes.len());
}

// ---- TIFF ------------------------------------------------------------------

#[test]
fn tiff_reads_entries_in_both_byte_orders() {
    for little_endian in [true, false] {
        let mut tiff = TiffBuilder::new(little_endian);
        let entries = [
            tiff.text(0x0110, "A camera"),
            tiff.uint32_values(0x4059, &[1, 2, 3, 0xFFFF_FFF0]),
            tiff.uint32_values(0x8769, &[77]),
            tiff.opaque(0x4033, &[9, 8, 7, 6, 5, 4]),
            Entry::new(0x0112, 3, 1, tiff.uint16(6)),
        ];
        let directory = tiff.append_directory(&entries);
        tiff.set_main_directory_offset(directory as u32);

        let data = tiff.to_array();
        let reader = TiffReader::try_create(&data);

        let reader = reader.expect("the header is read");
        assert_eq!(little_endian, reader.is_little_endian());
        let entries = reader.try_read_directory(reader.first_directory_offset()).expect("the directory is read");
        assert_eq!(5, entries.len());
        assert_eq!(Some("A camera".to_string()), reader.read_text(entries[&0x0110]));
        assert_eq!(Some(vec![1, 2, 3, 0xFFFF_FFF0]), reader.read_u32_values(entries[&0x4059], 10));
        assert_eq!(Some(vec![1, 2]), reader.read_u32_values(entries[&0x4059], 2));
        assert_eq!(Some(77_i64), reader.read_directory_pointer(entries[&0x8769]));
        assert_eq!(Some(vec![6]), reader.read_u32_values(entries[&0x0112], 10));
        let opaque = reader.try_get_value_bytes(entries[&0x4033]).expect("the bytes are found");
        assert_eq!([9, 8, 7, 6, 5, 4], opaque);
        assert_eq!(None, reader.read_u32_values(entries[&0x0110], 10)); // text is not a number list
    }
}

#[test]
fn tiff_bad_headers_are_refused() {
    assert!(TiffReader::try_create(&[]).is_none());
    assert!(TiffReader::try_create(&[b'I', b'I', 42, 0]).is_none()); // too short
    assert!(TiffReader::try_create(&[b'X', b'X', 42, 0, 8, 0, 0, 0]).is_none()); // no byte order mark
    assert!(TiffReader::try_create(&[b'I', b'I', 43, 0, 8, 0, 0, 0]).is_none()); // wrong magic number
    assert!(TiffReader::try_create(&[b'M', b'M', 42, 0, 0, 0, 0, 8]).is_none()); // magic in the wrong byte order
}

#[test]
fn tiff_directory_outside_the_data_is_refused() {
    let mut tiff = TiffBuilder::new(true);
    tiff.set_main_directory_offset(0xFFFF_FFF0);
    let data = tiff.to_array();
    let reader = TiffReader::try_create(&data).unwrap();

    assert!(reader.try_read_directory(reader.first_directory_offset()).is_none());
    assert!(reader.try_read_directory(-1).is_none());
    assert!(reader.try_read_directory(7).is_none()); // the count would run past the 8 bytes
}

#[test]
fn tiff_absurd_entry_count_is_refused() {
    let mut tiff = TiffBuilder::new(true);
    let count = tiff.uint16(0xFFFF);
    let directory = tiff.append_raw(&count); // 65535 entries claimed, none present
    tiff.set_main_directory_offset(directory as u32);
    let data = tiff.to_array();
    let reader = TiffReader::try_create(&data).unwrap();

    assert!(reader.try_read_directory(directory as i64).is_none());
}

#[test]
fn tiff_entry_count_that_does_not_fit_is_refused() {
    let mut tiff = TiffBuilder::new(false);
    let raw = synthetic_clip::concat(&[&tiff.uint16(3), &[0; 12]]);
    let directory = tiff.append_raw(&raw); // 3 entries claimed, room for 1
    tiff.set_main_directory_offset(directory as u32);
    let data = tiff.to_array();
    let reader = TiffReader::try_create(&data).unwrap();

    assert!(reader.try_read_directory(directory as i64).is_none());
}

#[test]
fn tiff_values_outside_the_data_are_refused() {
    let mut tiff = TiffBuilder::new(true);
    let raw = synthetic_clip::concat(&[
        &tiff.uint16(3),
        // position far outside
        &tiff.uint16(0x4033),
        &tiff.uint16(7),
        &tiff.uint32(1000),
        &tiff.uint32(0xFFFF_FF00),
        // count that overflows 32 bits in bytes
        &tiff.uint16(0x4059),
        &tiff.uint16(4),
        &tiff.uint32(0xFFFF_FFFF),
        &tiff.uint32(8),
        // unknown type
        &tiff.uint16(0x0110),
        &tiff.uint16(99),
        &tiff.uint32(1),
        &tiff.uint32(0),
        &tiff.uint32(0),
    ]);
    let directory = tiff.append_raw(&raw);
    tiff.set_main_directory_offset(directory as u32);
    let data = tiff.to_array();
    let reader = TiffReader::try_create(&data).unwrap();

    let entries = reader.try_read_directory(directory as i64).expect("the directory is read");
    assert!(reader.try_get_value_bytes(entries[&0x4033]).is_none());
    assert!(reader.try_get_value_offset(entries[&0x4033]).is_none());
    assert_eq!(None, reader.read_u32_values(entries[&0x4059], 10));
    assert_eq!(None, reader.read_text(entries[&0x0110]));
    assert_eq!(None, reader.read_directory_pointer(entries[&0x0110]));
}

#[test]
fn tiff_a_directory_can_be_opened_only_once_so_loops_end() {
    let mut tiff = TiffBuilder::new(true);
    let entries = [tiff.uint32_values(0x8769, &[8])]; // the "Exif directory" is this same directory
    let directory = tiff.append_directory(&entries);
    tiff.set_main_directory_offset(directory as u32);
    let data = tiff.to_array();
    let reader = TiffReader::try_create(&data).unwrap();

    let entries = reader.try_read_directory(directory as i64).expect("the directory is read");
    let pointer = reader.read_directory_pointer(entries[&0x8769]).unwrap();
    assert_eq!(directory as i64, pointer);
    assert!(reader.try_read_directory(pointer).is_none());
}

// ---- Exif facts ------------------------------------------------------------

#[test]
fn exif_facts_are_found_through_the_three_directories() {
    for little_endian in [true, false] {
        let mut notes = Vec::new();
        let jpeg = synthetic_clip::jpeg(&synthetic_clip::exif(&ExifOptions { little_endian, ..ExifOptions::default() }));

        let facts = CameraExifFacts::try_read_from_jpeg(&jpeg, &mut notes);

        let facts = facts.expect("the facts are read");
        assert!(notes.is_empty());
        assert_eq!(Some(synthetic_clip::CAMERA_NAME), facts.camera_model_name.as_deref());
        assert_eq!(Some(synthetic_clip::LENS_NAME_39), facts.lens_name.as_deref());
        assert_eq!(Some(default_block()), facts.lens_data_block_bytes);
        assert_eq!(Some(synthetic_clip::sensor_area_items(synthetic_clip::CAMERA_ROLL_RAW, 0)), facts.sensor_area_tag_items);
    }
}

#[test]
fn exif_facts_cyclic_directories_end_with_a_remark() {
    // Main directory whose Exif pointer points back at the main directory.
    let mut tiff = TiffBuilder::new(true);
    let entries = [tiff.text(0x0110, "Loop camera"), tiff.uint32_values(0x8769, &[8])];
    let main = tiff.append_directory(&entries);
    tiff.set_main_directory_offset(main as u32);
    let mut notes = Vec::new();

    let facts = CameraExifFacts::try_read_from_jpeg(&synthetic_clip::jpeg(&tiff.to_array()), &mut notes);

    let facts = facts.expect("the facts are read");
    assert_eq!(Some("Loop camera"), facts.camera_model_name.as_deref());
    assert!(facts.lens_data_block_bytes.is_none());
    assert_eq!(1, notes.len());
}

#[test]
fn exif_facts_maker_note_pointing_at_its_parent_ends_with_a_remark() {
    // Exif directory whose maker note "value" is the Exif directory itself.
    let mut tiff = TiffBuilder::new(true);
    let exif = tiff.append_directory(&[Entry::new(0x927C, 7, 64, Vec::new())]);
    let exif_position = tiff.uint32(exif as u32);
    tiff.patch(exif + 2 + 8, &exif_position);
    tiff.append_raw(&[0; 64]);
    let entries = [tiff.uint32_values(0x8769, &[exif as u32])];
    let main = tiff.append_directory(&entries);
    tiff.set_main_directory_offset(main as u32);
    let mut notes = Vec::new();

    let facts = CameraExifFacts::try_read_from_jpeg(&synthetic_clip::jpeg(&tiff.to_array()), &mut notes);

    let facts = facts.expect("the facts are read");
    assert!(facts.lens_data_block_bytes.is_none());
    assert!(notes.iter().any(|note| note.contains("maker note")));
}

// ---- JPEG ------------------------------------------------------------------

#[test]
fn jpeg_exif_is_found_after_other_segments() {
    let tiff_data = [b'I', b'I', 42, 0, 8, 0, 0, 0];
    let jpeg = synthetic_clip::concat(&[
        &[0xFF, 0xD8],
        &[0xFF, 0xE0, 0x00, 0x04, 0x11, 0x22],          // an unrelated segment
        &[0xFF, 0xFF, 0xFF],                            // fill bytes before a marker
        &[0xE1, 0x00, 0x06, b'h', b't', b't', b'p'],    // APP1 that is not Exif
        &synthetic_clip::jpeg(&tiff_data)[2..],         // the Exif APP1 and the end marker
    ]);

    let found = jpeg_exif_locator::try_find_exif(&jpeg).expect("the Exif data is found");
    assert_eq!(tiff_data, found);
}

#[test]
fn jpeg_damaged_or_without_exif_is_refused() {
    assert!(jpeg_exif_locator::try_find_exif(&[]).is_none());
    assert!(jpeg_exif_locator::try_find_exif(&[0x89, b'P', b'N', b'G']).is_none()); // not a JPEG
    assert!(jpeg_exif_locator::try_find_exif(&[0xFF, 0xD8, 0xFF, 0xD9]).is_none()); // empty picture
    assert!(jpeg_exif_locator::try_find_exif(&[0xFF, 0xD8, 0xFF, 0xE1, 0xFF, 0xFF, 1, 2, 3]).is_none()); // segment longer than the file
    assert!(jpeg_exif_locator::try_find_exif(&[0xFF, 0xD8, 0xFF, 0xE1, 0x00, 0x01, 1, 2, 3]).is_none()); // impossible length
    assert!(jpeg_exif_locator::try_find_exif(&[0xFF, 0xD8, 0x00, 0x01, 0x02, 0x03]).is_none()); // no marker where one must be
    assert!(jpeg_exif_locator::try_find_exif(&[0xFF, 0xD8, 0xFF, 0xDA, 0x00, 0x02]).is_none()); // picture data starts before any Exif

    let truncated = synthetic_clip::jpeg(&synthetic_clip::exif(&ExifOptions::default()))[..40].to_vec();
    assert!(jpeg_exif_locator::try_find_exif(&truncated).is_none());
}
