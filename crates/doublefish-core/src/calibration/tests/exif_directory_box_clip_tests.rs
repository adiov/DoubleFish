//! Port of tests/DoubleFish.Core.Tests/Calibration/ExifDirectoryBoxClipTests.cs.
//!
//! The calibration reader on the container variant that Cinema RAW Light clips use: no thumbnail
//! picture, the Exif directories stored as three boxes (CMT1, CMT2, CMT3) in the camera maker's
//! container, each a TIFF structure of its own. The clips here are synthetic and a few hundred
//! bytes long; `rf52_sample_clip_tests` covers a real one when present.

use super::synthetic_clip::{self, BlockValues, Entry, ExifOptions, TiffBuilder};
use crate::api::{CalibrationSource, ClipCalibrationResult};
use crate::calibration::clip_calibration::{self, RecordedLensLayout};
use crate::support::test_support::{assert_equal_precision, ScratchFolder};
use crate::CancellationToken;

const CAMERA_MODEL_TAG: u16 = 0x0110;
const LENS_MODEL_TAG: u16 = 0xA434;
const MAKER_LENS_MODEL_TAG: u16 = 0x0095;
const LENS_DATA_BLOCK_TAG: u16 = 0x4033;
const SENSOR_AREA_TAG: u16 = 0x4059;

/// The folder of one test (the C# class makes one per test and deletes it afterwards).
fn test_folder() -> ScratchFolder {
    ScratchFolder::new("exif-directory-box-clip")
}

/// A TIFF structure that holds one directory, placed right after the 8-byte header.
fn single_directory_tiff(little_endian: bool, entries: impl Fn(&TiffBuilder) -> Vec<Entry>) -> Vec<u8> {
    let mut tiff = TiffBuilder::new(little_endian);
    let entries = entries(&tiff);
    let directory_offset = tiff.append_directory(&entries);
    tiff.set_main_directory_offset(directory_offset as u32);
    tiff.to_array()
}

fn main_directory(little_endian: bool) -> Vec<u8> {
    single_directory_tiff(little_endian, |tiff| vec![tiff.text(CAMERA_MODEL_TAG, synthetic_clip::CAMERA_NAME)])
}

fn exif_directory(little_endian: bool) -> Vec<u8> {
    single_directory_tiff(little_endian, |tiff| vec![tiff.text(LENS_MODEL_TAG, synthetic_clip::LENS_NAME_39)])
}

fn maker_note_directory(little_endian: bool, maker_lens_name: Option<&str>) -> Vec<u8> {
    single_directory_tiff(little_endian, |tiff| {
        let mut entries = Vec::new();
        if let Some(maker_lens_name) = maker_lens_name {
            entries.push(tiff.text(MAKER_LENS_MODEL_TAG, maker_lens_name));
        }

        entries.push(tiff.opaque(LENS_DATA_BLOCK_TAG, &synthetic_clip::lens_data_block(&BlockValues::default())));
        entries.push(tiff.uint32_values(SENSOR_AREA_TAG, &synthetic_clip::sensor_area_items(synthetic_clip::CAMERA_ROLL_RAW, 0)));
        entries
    })
}

/// A clip whose camera container holds the given child boxes and no thumbnail.
fn clip_with_container_boxes(child_boxes: &[&[u8]]) -> Vec<u8> {
    synthetic_clip::concat(&[
        &synthetic_clip::box_of("ftyp", &[b"crx ", &[0; 4]]),
        &synthetic_clip::box_of(
            "moov",
            &[
                &synthetic_clip::box_of(
                    "uuid",
                    &[
                        &synthetic_clip::METADATA_CONTAINER_IDENTIFIER,
                        &synthetic_clip::box_of("CNCV", &[b"test"]),
                        &synthetic_clip::concat(child_boxes),
                    ],
                ),
                &synthetic_clip::box_of("mvhd", &[&[0; 100]]),
            ],
        ),
        &synthetic_clip::box_of("mdat", &[&[0; 64]]),
    ])
}

fn read(folder: &ScratchFolder, clip_bytes: &[u8]) -> ClipCalibrationResult {
    let path = folder.path_text_of("clip.crm");
    std::fs::write(&path, clip_bytes).unwrap();
    let info = synthetic_clip::info(&path, synthetic_clip::FRAME_WIDTH, synthetic_clip::FRAME_HEIGHT);
    clip_calibration::read(&path, &info, &CancellationToken::none()).unwrap()
}

#[test]
fn recorded_lens_layout_reads_the_crm_maker_note_without_video_data() {
    let folder = test_folder();
    let path = folder.path_text_of("dual.crm");
    let maker_note = maker_note_directory(true, Some(synthetic_clip::LENS_NAME_39));
    std::fs::write(&path, clip_with_container_boxes(&[&synthetic_clip::box_of("CMT3", &[&maker_note])])).unwrap();

    assert_eq!(RecordedLensLayout::Dual, clip_calibration::read_recorded_lens_layout(&path, &CancellationToken::none()).unwrap());
}

#[test]
fn directories_stored_as_boxes_give_the_same_calibration_as_the_thumbnail_route() {
    for little_endian in [true, false] {
        let folder = test_folder();
        let clip = clip_with_container_boxes(&[
            &synthetic_clip::box_of("CMT1", &[&main_directory(little_endian)]),
            &synthetic_clip::box_of("CMT2", &[&exif_directory(little_endian)]),
            &synthetic_clip::box_of("CMT3", &[&maker_note_directory(little_endian, None)]),
        ]);

        let result = read(&folder, &clip);

        assert_eq!(CalibrationSource::ClipMetadata, result.source);
        assert!(result.notes.is_empty(), "{:?}", result.notes);
        assert_eq!(Some(synthetic_clip::LENS_NAME_39), result.lens_name.as_deref());
        assert_eq!(Some(synthetic_clip::CAMERA_NAME), result.camera_model_name.as_deref());

        // The same numbers ClipCalibrationTests expects from the same lens data in a thumbnail.
        let model = result.model.expect("a model");
        assert_equal_precision(2887.64748, model.left_eye.center_x_pixels, 3);
        assert_equal_precision(1043.0688, model.left_eye.radius_90_pixels, 3);
        assert!(model.camera_roll_degrees.is_some());
    }
}

#[test]
fn lens_name_in_the_maker_note_only_is_used_when_the_other_directories_are_missing() {
    let folder = test_folder();
    let maker_note = maker_note_directory(true, Some(synthetic_clip::LENS_NAME_39));
    let clip = clip_with_container_boxes(&[&synthetic_clip::box_of("CMT3", &[&maker_note])]);

    let result = read(&folder, &clip);

    assert_eq!(CalibrationSource::ClipMetadata, result.source);
    assert_eq!(Some(synthetic_clip::LENS_NAME_39), result.lens_name.as_deref());
    assert_eq!(None, result.camera_model_name);
}

#[test]
fn container_with_neither_thumbnail_nor_directory_boxes_gives_no_calibration_and_says_what_is_missing() {
    let folder = test_folder();
    let result = read(&folder, &clip_with_container_boxes(&[]));

    assert_eq!(CalibrationSource::None, result.source);
    assert!(result.model.is_none());
    assert_eq!(1, result.notes.len(), "{:?}", result.notes);
    assert!(result.notes[0].contains("holds no thumbnail picture"));
}

#[test]
fn damaged_maker_note_box_gives_no_calibration_and_says_so() {
    let folder = test_folder();
    let not_tiff_data = b"this is not a TIFF structure";
    let clip = clip_with_container_boxes(&[
        &synthetic_clip::box_of("CMT1", &[&main_directory(true)]),
        &synthetic_clip::box_of("CMT2", &[&exif_directory(true)]),
        &synthetic_clip::box_of("CMT3", &[not_tiff_data]),
    ]);

    let result = read(&folder, &clip);

    assert_eq!(CalibrationSource::None, result.source);
    assert!(result.notes.iter().any(|note| note.contains("maker note directory box")), "{:?}", result.notes);
}

#[test]
fn thumbnail_wins_when_a_clip_has_both() {
    // The thumbnail names the lens; the directory boxes are incomplete on purpose.
    let folder = test_folder();
    let thumbnail = synthetic_clip::jpeg(&synthetic_clip::exif(&ExifOptions::default()));
    let clip = synthetic_clip::concat(&[
        &synthetic_clip::box_of("ftyp", &[b"mp42", &[0; 4]]),
        &synthetic_clip::box_of(
            "moov",
            &[&synthetic_clip::box_of(
                "uuid",
                &[
                    &synthetic_clip::METADATA_CONTAINER_IDENTIFIER,
                    &synthetic_clip::box_of("CMT3", &[b"broken"]),
                    &synthetic_clip::box_of("CNTH", &[&synthetic_clip::box_of("CNDA", &[&thumbnail])]),
                ],
            )],
        ),
    ]);

    let result = read(&folder, &clip);

    assert_eq!(CalibrationSource::ClipMetadata, result.source);
    assert!(result.notes.is_empty(), "{:?}", result.notes);
}
