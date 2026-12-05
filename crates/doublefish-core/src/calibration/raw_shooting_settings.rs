//! Port of src/DoubleFish.Core/Calibration/RawShootingSettings.cs.

use std::path::Path;

use super::clip_thumbnail_reader;
use super::raw_camera_profile::RawCameraProfile;
use super::tiff_reader::TiffReader;
use super::Result;
use crate::CancellationToken;

// Exif 2.3 ISO Speed first, then the older Photographic Sensitivity tag.
const ISO_SPEED_TAG: u16 = 0x8833;
const STANDARD_OUTPUT_SENSITIVITY_TAG: u16 = 0x8831;
const RECOMMENDED_EXPOSURE_INDEX_TAG: u16 = 0x8832;
const PHOTOGRAPHIC_SENSITIVITY_TAG: u16 = 0x8827;
const CAMERA_PROCESSING_INFO_TAG: u16 = 0x00A0;
const RECORDED_TEMPERATURE_INDEX: usize = 9;

/// Recorded exposure and white-balance metadata, when present in the CRM header.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct RawShootingSettings {
    pub(crate) iso_speed: Option<i32>,
    pub(crate) color_temperature_kelvin: Option<i32>,
    pub(crate) camera_profile: Option<RawCameraProfile>,
}

impl RawShootingSettings {
    pub(crate) fn read(path: &Path, cancellation_token: &CancellationToken) -> Result<RawShootingSettings> {
        // FileShare.ReadWrite in the C#: std opens with full sharing on Windows by default.
        let mut file = std::fs::File::open(path)?;
        let boxes = clip_thumbnail_reader::try_read_exif_directory_boxes(&mut file, cancellation_token)?;
        let maker_note = boxes.as_ref().map(|boxes| boxes.maker_note_directory_tiff.as_slice());
        Ok(RawShootingSettings {
            iso_speed: read_iso_speed(boxes.as_ref().and_then(|boxes| boxes.exif_directory_tiff.as_deref())),
            color_temperature_kelvin: read_color_temperature(maker_note),
            camera_profile: maker_note.and_then(RawCameraProfile::from_maker_note),
        })
    }
}

pub(crate) fn read_color_temperature(tiff_data: Option<&[u8]>) -> Option<i32> {
    let tiff = TiffReader::try_create(tiff_data?)?;
    let entries = tiff.try_read_directory(tiff.first_directory_offset())?;
    let entry = *entries.get(&CAMERA_PROCESSING_INFO_TAG)?;
    let values = tiff.read_u32_values(entry, RECORDED_TEMPERATURE_INDEX + 1)?;
    if values.len() != RECORDED_TEMPERATURE_INDEX + 1 {
        return None;
    }

    let kelvin = values[RECORDED_TEMPERATURE_INDEX];
    (2000..=15000).contains(&kelvin).then_some(kelvin as i32)
}

pub(crate) fn read_iso_speed(tiff_data: Option<&[u8]>) -> Option<i32> {
    let tiff = TiffReader::try_create(tiff_data?)?;
    let entries = tiff.try_read_directory(tiff.first_directory_offset())?;

    let read_positive = |tag: u16| -> Option<i32> {
        let entry = *entries.get(&tag)?;
        let values = tiff.read_u32_values(entry, 1)?;
        if values.len() != 1
            || values[0] == 0
            || values[0] > i32::MAX as u32
            || (tag == PHOTOGRAPHIC_SENSITIVITY_TAG && values[0] == u32::from(u16::MAX))
        {
            return None;
        }

        Some(values[0] as i32)
    };

    read_positive(ISO_SPEED_TAG)
        .or_else(|| read_positive(RECOMMENDED_EXPOSURE_INDEX_TAG))
        .or_else(|| read_positive(STANDARD_OUTPUT_SENSITIVITY_TAG))
        .or_else(|| read_positive(PHOTOGRAPHIC_SENSITIVITY_TAG))
}
