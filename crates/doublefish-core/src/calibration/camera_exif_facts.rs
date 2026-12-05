//! Port of src/DoubleFish.Core/Calibration/CameraExifFacts.cs.

use std::io::{Read, Seek};

use super::clip_thumbnail_reader::ExifDirectoryBoxes;
use super::tiff_reader::{TiffDirectory, TiffReader};
use super::{jpeg_exif_locator, maker_note_tags, Result};
use crate::CancellationToken;

/// The few things the calibration needs from a clip's Exif metadata, already taken out of their
/// directories but not yet interpreted.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct CameraExifFacts {
    /// Camera model name as written by the camera, or `None`.
    pub(crate) camera_model_name: Option<String>,

    /// Lens model name as written by the camera, or `None`.
    pub(crate) lens_name: Option<String>,

    /// Focal length recorded in the Exif directory, in millimetres.
    pub(crate) focal_length_millimetres: Option<f64>,

    /// Raw bytes of the dual-lens data block, or `None` when the clip has none.
    pub(crate) lens_data_block_bytes: Option<Vec<u8>>,

    /// The numbers of the sensor area and attitude tag, or `None` when the clip has none.
    pub(crate) sensor_area_tag_items: Option<Vec<u32>>,
}

impl CameraExifFacts {
    /// Reads the facts from the Exif data of the thumbnail picture that the camera embeds in a
    /// clip.
    ///
    /// Path through the data: main directory (camera model, pointer to the Exif directory) ->
    /// Exif directory (lens model, maker note) -> maker note. The maker note of these cameras is
    /// a plain directory that starts right at the maker note value, uses the byte order of the
    /// surrounding data, and refers to its values by position from the start of the TIFF data
    /// (not from the start of the maker note).
    ///
    /// * `jpeg`: the thumbnail JPEG.
    /// * `notes`: receives readable remarks about anything missing or damaged.
    ///
    /// Returns the facts found; missing parts are `None`. `None` when there is no readable Exif
    /// at all.
    pub(crate) fn try_read_from_jpeg(jpeg: &[u8], notes: &mut Vec<String>) -> Option<CameraExifFacts> {
        let Some(tiff_data) = jpeg_exif_locator::try_find_exif(jpeg) else {
            notes.push("The clip's embedded thumbnail carries no readable Exif data.".to_string());
            return None;
        };

        try_read_from_tiff(tiff_data, notes, "the clip's thumbnail", "The clip's")
    }

    /// Reads the same camera facts from a standalone JPEG after its start marker.
    /// `jpeg_header_limit` is `long.MaxValue` by default in the C#.
    pub(crate) fn try_read_from_still<S: Read + Seek + ?Sized>(
        jpeg: &mut S,
        notes: &mut Vec<String>,
        cancellation_token: &CancellationToken,
        jpeg_header_limit: i64,
    ) -> Result<Option<CameraExifFacts>> {
        let tiff_data = jpeg_exif_locator::read_exif_after_start(jpeg, cancellation_token, jpeg_header_limit)?;
        if tiff_data.is_empty() {
            notes.push("The JPEG carries no readable Exif data.".to_string());
            return Ok(None);
        }

        Ok(try_read_from_tiff(&tiff_data, notes, "the JPEG", "The JPEG's"))
    }

    /// Reads the facts from Exif directories that a clip stores as separate boxes instead of
    /// inside a thumbnail picture (`clip_thumbnail_reader::try_read_exif_directory_boxes`).
    ///
    /// The same three directories as in [`CameraExifFacts::try_read_from_jpeg`], but each is a
    /// TIFF structure of its own: nothing points from one to the next, and the maker note's
    /// values are found by position from the start of the maker note's own data.
    ///
    /// * `boxes`: the box payloads.
    /// * `notes`: receives readable remarks about anything missing or damaged.
    ///
    /// Returns the facts found; missing parts are `None`. `None` when the maker note directory
    /// cannot be read at all.
    pub(crate) fn try_read_from_directory_boxes(boxes: &ExifDirectoryBoxes, notes: &mut Vec<String>) -> Option<CameraExifFacts> {
        let Some((maker_reader, maker_directory)) = try_open_first_directory(&boxes.maker_note_directory_tiff) else {
            notes.push("The clip's camera metadata (maker note directory box) is damaged.".to_string());
            return None;
        };

        let mut facts = CameraExifFacts::default();
        if let Some(main_data) = &boxes.main_directory_tiff {
            if let Some((main_reader, main_directory)) = try_open_first_directory(main_data) {
                if let Some(model) = main_directory.get(&maker_note_tags::CAMERA_MODEL) {
                    facts.camera_model_name = main_reader.read_text(*model);
                }
            }
        }

        if let Some(exif_data) = &boxes.exif_directory_tiff {
            if let Some((exif_reader, exif_directory)) = try_open_first_directory(exif_data) {
                facts = read_exif_directory(&exif_reader, &exif_directory, facts);
            }
        }

        Some(read_maker_note(&maker_reader, &maker_directory, facts))
    }
}

fn try_read_from_tiff(
    tiff_data: &[u8],
    notes: &mut Vec<String>,
    source_name: &str,
    source_possessive: &str,
) -> Option<CameraExifFacts> {
    let Some((reader, main_directory)) = try_open_first_directory(tiff_data) else {
        notes.push(format!("The Exif data of {source_name} is damaged."));
        return None;
    };

    let mut facts = CameraExifFacts {
        camera_model_name: main_directory.get(&maker_note_tags::CAMERA_MODEL).and_then(|model| reader.read_text(*model)),
        ..CameraExifFacts::default()
    };

    let exif_directory = main_directory
        .get(&maker_note_tags::EXIF_DIRECTORY_POINTER)
        .and_then(|exif_pointer| reader.read_directory_pointer(*exif_pointer))
        .and_then(|exif_offset| reader.try_read_directory(exif_offset));
    let Some(exif_directory) = exif_directory else {
        notes.push(format!("{source_possessive} Exif data has no readable camera settings section."));
        return Some(facts);
    };

    facts = read_exif_directory(&reader, &exif_directory, facts);

    let maker_directory = exif_directory
        .get(&maker_note_tags::MAKER_NOTE)
        .and_then(|maker_note| reader.try_get_value_offset(*maker_note))
        .and_then(|maker_note_offset| reader.try_read_directory(maker_note_offset));
    let Some(maker_directory) = maker_directory else {
        notes.push(format!("{source_possessive} Exif data has no readable maker note, so it carries no lens data."));
        return Some(facts);
    };

    Some(read_maker_note(&reader, &maker_directory, facts))
}

fn read_exif_directory(reader: &TiffReader<'_>, directory: &TiffDirectory, facts: CameraExifFacts) -> CameraExifFacts {
    CameraExifFacts {
        lens_name: directory.get(&maker_note_tags::LENS_MODEL).and_then(|lens| reader.read_text(*lens)),
        focal_length_millimetres: directory
            .get(&maker_note_tags::FOCAL_LENGTH)
            .and_then(|focal| reader.read_unsigned_rational(*focal)),
        ..facts
    }
}

/// Opens a TIFF structure and reads its first directory; `None` when either fails.
fn try_open_first_directory(tiff_data: &[u8]) -> Option<(TiffReader<'_>, TiffDirectory)> {
    let reader = TiffReader::try_create(tiff_data)?;
    let directory = reader.try_read_directory(reader.first_directory_offset())?;
    Some((reader, directory))
}

fn read_maker_note(reader: &TiffReader<'_>, maker_directory: &TiffDirectory, mut facts: CameraExifFacts) -> CameraExifFacts {
    // More items exist in the sensor tag than we use; this is simply a sane upper limit.
    const MAX_SENSOR_TAG_ITEMS: usize = 64;

    if facts.lens_name.is_none() {
        if let Some(maker_lens) = maker_directory.get(&maker_note_tags::MAKER_LENS_MODEL) {
            facts.lens_name = reader.read_text(*maker_lens);
        }
    }

    if let Some(lens_block_bytes) = maker_directory
        .get(&maker_note_tags::LENS_DATA_BLOCK)
        .and_then(|lens_block| reader.try_get_value_bytes(*lens_block))
    {
        facts.lens_data_block_bytes = Some(lens_block_bytes.to_vec());
    }

    if let Some(sensor_area) = maker_directory.get(&maker_note_tags::SENSOR_AREA_AND_ATTITUDE) {
        facts.sensor_area_tag_items = reader.read_u32_values(*sensor_area, MAX_SENSOR_TAG_ITEMS);
    }

    facts
}
