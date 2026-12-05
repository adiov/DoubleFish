//! Port of src/DoubleFish.Core/Calibration/RawFrameMetadata.cs.

use std::path::Path;

use super::raw_lens_profile::RawLensProfile;
use super::tiff_reader::TiffReader;
use super::{Error, Result};
#[cfg(feature = "color")]
use crate::color::raw_color_development::RawWhiteBalanceGains;
use crate::metadata::movie_frame_metadata_track::MovieFrameMetadataTrack;
use crate::CancellationToken;

#[rustfmt::skip]
const DYNAMIC_RANGE_BY_INDEX: [i32; 37] = [
    2000, 2120, 2250, 2380, 2518, 2670, 2828, 2990, 3178, 3364, 3560, 3779,
    4000, 4234, 4494, 4757, 5035, 5344, 5657, 5988, 6355, 6727, 7121, 7558,
    8000, 8468, 8988, 9514, 10070, 10688, 11314, 11976, 12711, 13454, 14241, 15116, 16000,
];

#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct RawFrameMetadata {
    pub(crate) iso_speed: Option<i32>,
    pub(crate) dynamic_range_tenths_percent: Option<i32>,
    pub(crate) color_temperature_kelvin: Option<i32>,
    pub(crate) white_balance: Option<RawWhiteBalanceMetadata>,
    pub(crate) lens_profile: Option<RawLensProfile>,
    pub(crate) base_iso: Option<i32>,
}

impl RawFrameMetadata {
    pub(crate) fn range_index(&self) -> Option<i32> {
        let range = self.dynamic_range_tenths_percent?;
        for i in 1..DYNAMIC_RANGE_BY_INDEX.len() {
            if range <= (DYNAMIC_RANGE_BY_INDEX[i - 1] + DYNAMIC_RANGE_BY_INDEX[i]) / 2 {
                return Some(i as i32 - 1);
            }
        }

        Some(DYNAMIC_RANGE_BY_INDEX.len() as i32 - 1)
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) struct RawWhiteBalanceMetadata {
    pub(crate) current_red: u16,
    pub(crate) current_blue: u16,
    pub(crate) baked_red: u16,
    pub(crate) baked_blue: u16,
    pub(crate) tungsten_red: u16,
    pub(crate) tungsten_blue: u16,
    pub(crate) daylight_red: u16,
    pub(crate) daylight_blue: u16,
}

impl RawWhiteBalanceMetadata {
    // The recorder has already applied BakedRed/BakedBlue. The as-shot
    // development multiplies by the requested/current ratios at unit 1024.

    /// Compiled with the `color` feature only: `RawWhiteBalanceGains` is in Color.
    ///
    /// # Panics
    /// When a baked gain is zero (`DivideByZeroException` in the C#).
    #[cfg(feature = "color")]
    pub(crate) fn as_shot_gains(&self) -> RawWhiteBalanceGains {
        RawWhiteBalanceGains::new(
            relative(i32::from(self.current_red), i32::from(self.baked_red)),
            1.0,
            relative(i32::from(self.current_blue), i32::from(self.baked_blue)),
        )
    }
}

#[cfg(feature = "color")]
fn relative(requested: i32, baked: i32) -> f64 {
    f64::from(requested * 1024 / baked) / 1024.0
}

const CTMD_RECORD_HEADER_BYTES: usize = 12;

/// One frame-aligned CTMD track from a Cinema RAW Light clip. Reads its sample index once and
/// reads only the requested frame's small metadata packet.
///
/// The file stays open until the value is dropped (the C# class is `IDisposable`).
#[derive(Debug)]
pub(crate) struct RawMetadataTrack {
    track: MovieFrameMetadataTrack,
}

impl RawMetadataTrack {
    pub(crate) fn count(&self) -> i32 {
        self.track.count()
    }

    pub(crate) fn try_open(path: &Path, cancellation_token: &CancellationToken) -> Result<Option<RawMetadataTrack>> {
        let track = MovieFrameMetadataTrack::try_open(path, "CTMD", cancellation_token).map_err(from_metadata_error)?;
        Ok(track.map(|track| RawMetadataTrack { track }))
    }

    /// The C# default of `read_lens_profile` is false.
    pub(crate) fn read_frame(&self, frame_index: i64, cancellation_token: &CancellationToken, read_lens_profile: bool) -> Result<Option<RawFrameMetadata>> {
        self.track.read(frame_index, |sample| parse_sample(sample, read_lens_profile), cancellation_token).map_err(from_metadata_error)
    }
}

/// `RawMetadataTrack.ParseSample`; the C# default of `read_lens_profile` is false.
pub(crate) fn parse_sample(mut sample: &[u8], read_lens_profile: bool) -> Option<RawFrameMetadata> {
    let mut iso = None;
    let mut dynamic_range = None;
    let mut kelvin = None;
    let mut white_balance = None;
    let mut lens_profile = None;
    let mut base_iso = None;
    while !sample.is_empty() {
        if sample.len() < CTMD_RECORD_HEADER_BYTES {
            return None;
        }

        let length = u32_at(sample, 0) as usize;
        if length < CTMD_RECORD_HEADER_BYTES || length > sample.len() {
            return None;
        }

        let key = u32_at(sample, 4);
        let record = &sample[..length];
        match key {
            5 if record.len() >= 40 => {
                let sensitivity = u32_at(record, 0x14);
                let divisor = u32_at(record, 0x18);
                if record[0x26] == 1 && divisor != 0 && sensitivity > 0x8000_0000 {
                    iso = Some(((sensitivity - 0x8000_0000) / divisor) as i32);
                }

                let range = u32_at(record, 0x20);
                dynamic_range = Some(if range == u32::MAX { 16000 } else { (u64::from(range) * 10 / 256) as i32 });
            }
            0x0001_0009 if read_lens_profile && record.len() > 20 => {
                lens_profile = read_lens_profile_packet(&record[20..]);
            }
            0x0400_0006 if record.len() >= 20 => {
                let temperature = u16_at(record, 0x10);
                kelvin = (2000..=15000).contains(&temperature).then_some(i32::from(temperature));
            }
            0x0400_0007 if record.len() >= 0x6c => {
                // Menu settings identify the selected sensor base ISO.
                // Off uses the regular ISO 800 response.
                let menu_iso = u32_at(record, 0x68);
                base_iso = match record[0x67] {
                    0 => Some(800),
                    1 if matches!(menu_iso, 800 | 3200 | 6400 | 12800) => Some(menu_iso as i32),
                    _ => None,
                };
            }
            0x0401_0008 if record.len() >= 100 => {
                let current_red = u16_at(record, 0x50);
                let current_blue = u16_at(record, 0x52);
                let baked_red = u16_at(record, 0x54);
                let baked_blue = u16_at(record, 0x56);
                if current_red != 0 && current_blue != 0 && baked_red != 0 && baked_blue != 0 {
                    white_balance = Some(RawWhiteBalanceMetadata {
                        current_red,
                        current_blue,
                        baked_red,
                        baked_blue,
                        tungsten_red: u16_at(record, 0x58),
                        tungsten_blue: u16_at(record, 0x5a),
                        daylight_red: u16_at(record, 0x5c),
                        daylight_blue: u16_at(record, 0x5e),
                    });
                }
            }
            0x0101_0008 if record.len() > 20 => {
                white_balance = read_linear_white_balance(&record[20..]).or(white_balance);
            }
            _ => {}
        }

        sample = &sample[length..];
    }

    if iso.is_none() && dynamic_range.is_none() && kelvin.is_none() && white_balance.is_none() && lens_profile.is_none() && base_iso.is_none() {
        None
    } else {
        Some(RawFrameMetadata {
            iso_speed: iso,
            dynamic_range_tenths_percent: dynamic_range,
            color_temperature_kelvin: kelvin,
            white_balance,
            lens_profile,
            base_iso,
        })
    }
}

fn read_linear_white_balance(maker_note: &[u8]) -> Option<RawWhiteBalanceMetadata> {
    const COLOR_DATA_MAKER_NOTE_TAG: u16 = 0x4001;
    let color = try_read_maker_data(maker_note, COLOR_DATA_MAKER_NOTE_TAG)?;
    if color.len() < size_of::<u16>() {
        return None;
    }

    // ColorData stores separate R, G1, G2, B entries. The corresponding linear
    // profiles record unbalanced Bayer samples and use unit baked gains.
    let (shot_index, daylight_index, tungsten_index) = match u16_at(color, 0) {
        33 => (0x55, 0x96, 0xa5),
        64 | 65 => (0x69, 0x6e, 0x7d),
        _ => (0, 0, 0),
    };
    if shot_index == 0 || color.len() < (tungsten_index + 4) * size_of::<u16>() {
        return None;
    }

    let shot = read_gain_pair(color, shot_index);
    let daylight = read_gain_pair(color, daylight_index);
    let tungsten = read_gain_pair(color, tungsten_index);
    if shot.0 == 0 || shot.1 == 0 {
        None
    } else {
        Some(RawWhiteBalanceMetadata {
            current_red: shot.0,
            current_blue: shot.1,
            baked_red: 1024,
            baked_blue: 1024,
            tungsten_red: tungsten.0,
            tungsten_blue: tungsten.1,
            daylight_red: daylight.0,
            daylight_blue: daylight.1,
        })
    }
}

/// Returns (red, blue).
fn read_gain_pair(color_data: &[u8], word_offset: usize) -> (u16, u16) {
    let coefficients = &color_data[2 * word_offset..];
    (u16_at(coefficients, 0), u16_at(coefficients, 6))
}

/// The C# `ReadLensProfile`.
fn read_lens_profile_packet(maker_note: &[u8]) -> Option<RawLensProfile> {
    const LENS_PACKET_MAKER_NOTE_TAG: u16 = 0x4015;
    RawLensProfile::try_read(try_read_maker_data(maker_note, LENS_PACKET_MAKER_NOTE_TAG)?)
}

fn try_read_maker_data(maker_note: &[u8], tag: u16) -> Option<&[u8]> {
    let tiff = TiffReader::try_create(maker_note)?;
    let entries = tiff.try_read_directory(tiff.first_directory_offset())?;
    let entry = *entries.get(&tag)?;
    tiff.try_get_value_bytes(entry)
}

fn u16_at(bytes: &[u8], offset: usize) -> u16 {
    u16::from_le_bytes([bytes[offset], bytes[offset + 1]])
}

fn u32_at(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes([bytes[offset], bytes[offset + 1], bytes[offset + 2], bytes[offset + 3]])
}

/// The exceptions of the Metadata reader, as this module's error.
fn from_metadata_error(error: crate::metadata::Error) -> Error {
    match error {
        crate::metadata::Error::Cancelled => Error::Cancelled,
        crate::metadata::Error::Io(error) => Error::Io(error),
        crate::metadata::Error::FileNotFound { message, .. } => Error::Io(std::io::Error::new(std::io::ErrorKind::NotFound, message)),
        other => Error::invalid_data(other.to_string()),
    }
}
