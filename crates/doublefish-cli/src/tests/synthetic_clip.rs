//! Port of tests/DoubleFish.Core.Tests/Calibration/SyntheticClip.cs.
//!
//! A copy of `doublefish-core/src/calibration/tests/synthetic_clip.rs` (test code of another crate
//! cannot be imported); only the two `use` lines differ.
//!
//! Builds, byte by byte, the pieces of a camera clip that the calibration reader looks at: a lens
//! data block, the Exif (TIFF) data around it, the JPEG thumbnail around that and the MP4 boxes
//! around the thumbnail. Everything is made here from numbers written in the tests; no bytes of a
//! real clip are stored in the test tree.
//!
//! C# optional parameters: `lens_data_block` and `sensor_area_items` take every argument (pass
//! `&BlockValues::default()`, `CAMERA_ROLL_RAW` and `0` for the C# defaults), and `exif` takes an
//! [`ExifOptions`] whose `Default` holds the C# defaults.

// A helper for several test modules; not every one of them uses every item.
#![allow(dead_code)]

use doublefish_core::api::{MediaInfo, Rational};
use doublefish_core::TimeSpan;

pub(crate) const LENS_NAME_39: &str = "RF-S3.9mm F3.5 STM DUAL FISHEYE";
pub(crate) const CAMERA_NAME: &str = "Test Camera 1";

/// Frame size and sensor area used by most tests (the values of a 3840 x 2160 APS-C recording).
pub(crate) const FRAME_WIDTH: i32 = 3840;
pub(crate) const FRAME_HEIGHT: i32 = 2160;
pub(crate) const SENSOR_WIDTH_NANOMETRES: u32 = 22_320_000;
pub(crate) const SENSOR_HEIGHT_NANOMETRES: u32 = 12_551_280;

/// Raw camera roll of 359.8 degrees, in tenths of a degree.
pub(crate) const CAMERA_ROLL_RAW: u32 = 3598;

/// The 16 bytes that identify the camera maker's metadata container box.
pub(crate) const METADATA_CONTAINER_IDENTIFIER: [u8; 16] =
    [0x85, 0xC0, 0xB6, 0x87, 0x82, 0x0F, 0x11, 0xE0, 0x81, 0x11, 0xF4, 0xCE, 0x46, 0x2B, 0x6A, 0x48];

// ---- Lens data block -------------------------------------------------------

/// The values that go into a lens data block, with defaults that describe a plausible RF-S 3.9mm unit.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct BlockValues {
    pub(crate) left_center_x: i32,
    pub(crate) left_center_y: i32,
    pub(crate) right_center_x: i32,
    pub(crate) right_center_y: i32,
    pub(crate) diameter: i32,
    pub(crate) fov_millidegrees: i32,
    pub(crate) baseline: i32,
    pub(crate) coefficients: Vec<f32>,
    pub(crate) left_x0: i32,
    pub(crate) left_y0: i32,
    pub(crate) right_x0: i32,
    pub(crate) right_y0: i32,
    pub(crate) left_roll: i32,
    pub(crate) left_psi: i32,
    pub(crate) left_lambda: i32,
    pub(crate) right_roll: i32,
    pub(crate) right_psi: i32,
    pub(crate) right_lambda: i32,
    pub(crate) left_magnify_x: u32,
    pub(crate) left_magnify_y: u32,
    pub(crate) right_magnify_x: u32,
    pub(crate) right_magnify_y: u32,
}

impl Default for BlockValues {
    fn default() -> BlockValues {
        BlockValues {
            left_center_x: 5_900_000,
            left_center_y: 0,
            right_center_x: -5_900_000,
            right_center_y: 0,
            diameter: 9_431_080,
            fov_millidegrees: 140_000,
            baseline: 60_000_000,
            coefficients: vec![0.002968, -6.548597, 0.381183, 2.281880, 1.585225, -0.586418],
            left_x0: -275_549,
            left_y0: 139_289,
            right_x0: -13_361,
            right_y0: -59_532,
            left_roll: -93,
            left_psi: 304,
            left_lambda: 3,
            right_roll: -82,
            right_psi: 502,
            right_lambda: -79,
            left_magnify_x: 16805,
            left_magnify_y: 16813,
            right_magnify_x: 16768,
            right_magnify_y: 16768,
        }
    }
}

/// A 1000-byte lens data block (big-endian) holding the given values.
pub(crate) fn lens_data_block(values: &BlockValues) -> Vec<u8> {
    let mut block = vec![0_u8; 1000];

    block[0] = 0xFE;
    block[1] = 0xEE;
    block[2] = 0x01;
    block[3] = 0x3D;
    write_u32(&mut block, 0x20, 320); // bytes in use
    write_u32(&mut block, 0x24, 96); // design section position
    write_u32(&mut block, 0x28, 80); // design section length
    write_u32(&mut block, 0x2C, 144); // per-unit section length

    write_i32(&mut block, 0x60, values.left_center_x);
    write_i32(&mut block, 0x64, values.left_center_y);
    write_i32(&mut block, 0x68, values.right_center_x);
    write_i32(&mut block, 0x6C, values.right_center_y);
    write_i32(&mut block, 0x70, values.diameter);
    write_i32(&mut block, 0x74, values.fov_millidegrees);
    write_i32(&mut block, 0x78, values.baseline);
    for (index, coefficient) in values.coefficients.iter().enumerate() {
        let offset = 0x7C + (4 * index);
        block[offset..offset + 4].copy_from_slice(&coefficient.to_be_bytes());
    }

    write_i32(&mut block, 0xB0, values.left_x0);
    write_i32(&mut block, 0xB4, values.left_y0);
    write_i32(&mut block, 0xB8, values.right_x0);
    write_i32(&mut block, 0xBC, values.right_y0);
    write_i32(&mut block, 0xC0, values.left_roll);
    write_i32(&mut block, 0xC4, values.left_psi);
    write_i32(&mut block, 0xC8, values.left_lambda);
    write_i32(&mut block, 0xCC, values.right_roll);
    write_i32(&mut block, 0xD0, values.right_psi);
    write_i32(&mut block, 0xD4, values.right_lambda);
    write_u32(&mut block, 0xD8, values.left_magnify_x);
    write_u32(&mut block, 0xDC, values.left_magnify_y);
    write_u32(&mut block, 0xE0, values.right_magnify_x);
    write_u32(&mut block, 0xE4, values.right_magnify_y);
    block
}

pub(crate) fn write_i32(block: &mut [u8], offset: usize, value: i32) {
    block[offset..offset + 4].copy_from_slice(&value.to_be_bytes());
}

pub(crate) fn write_u32(block: &mut [u8], offset: usize, value: u32) {
    block[offset..offset + 4].copy_from_slice(&value.to_be_bytes());
}

/// The ten numbers of the sensor area tag for the standard test frame. The C# defaults are
/// [`CAMERA_ROLL_RAW`] and 0.
pub(crate) fn sensor_area_items(roll_raw: u32, tilt_raw: u32) -> Vec<u32> {
    vec![40, 0xFFFF_FF80, SENSOR_WIDTH_NANOMETRES, SENSOR_HEIGHT_NANOMETRES, roll_raw, tilt_raw, 0, 39, 39, 39]
}

// ---- TIFF / Exif -----------------------------------------------------------

/// One directory entry to be written by [`TiffBuilder`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Entry {
    pub(crate) tag: u16,
    pub(crate) r#type: u16,
    pub(crate) count: u32,
    pub(crate) value: Vec<u8>,
}

impl Entry {
    pub(crate) fn new(tag: u16, r#type: u16, count: u32, value: Vec<u8>) -> Entry {
        Entry { tag, r#type, count, value }
    }
}

/// Writes TIFF-structured data in either byte order: a header, then directories and their
/// out-of-line values appended one after another.
#[derive(Clone, Debug)]
pub(crate) struct TiffBuilder {
    bytes: Vec<u8>,
    little_endian: bool,
}

impl TiffBuilder {
    pub(crate) fn new(little_endian: bool) -> TiffBuilder {
        let mut builder = TiffBuilder { bytes: Vec::new(), little_endian };
        builder.bytes.extend_from_slice(if little_endian { b"II" } else { b"MM" });
        builder.bytes.extend_from_slice(&builder.uint16(42));
        builder.bytes.extend_from_slice(&builder.uint32(0)); // position of the main directory, patched later
        builder
    }

    pub(crate) fn little_endian(&self) -> bool {
        self.little_endian
    }

    pub(crate) fn length(&self) -> usize {
        self.bytes.len()
    }

    pub(crate) fn uint16(&self, value: u16) -> Vec<u8> {
        if self.little_endian { value.to_le_bytes().to_vec() } else { value.to_be_bytes().to_vec() }
    }

    pub(crate) fn uint32(&self, value: u32) -> Vec<u8> {
        if self.little_endian { value.to_le_bytes().to_vec() } else { value.to_be_bytes().to_vec() }
    }

    pub(crate) fn text(&self, tag: u16, text: &str) -> Entry {
        let mut value = latin1_bytes(text);
        value.push(0);
        Entry::new(tag, 2, value.len() as u32, value)
    }

    pub(crate) fn opaque(&self, tag: u16, value: &[u8]) -> Entry {
        Entry::new(tag, 7, value.len() as u32, value.to_vec())
    }

    pub(crate) fn uint32_values(&self, tag: u16, values: &[u32]) -> Entry {
        Entry::new(tag, 4, values.len() as u32, values.iter().flat_map(|&value| self.uint32(value)).collect())
    }

    pub(crate) fn set_main_directory_offset(&mut self, offset: u32) {
        let value = self.uint32(offset);
        self.patch(4, &value);
    }

    pub(crate) fn patch(&mut self, position: usize, value: &[u8]) {
        self.bytes[position..position + value.len()].copy_from_slice(value);
    }

    pub(crate) fn append_raw(&mut self, raw: &[u8]) -> usize {
        let position = self.bytes.len();
        self.bytes.extend_from_slice(raw);
        position
    }

    /// Appends a directory followed by the values that do not fit in their entries. Returns the
    /// directory's position.
    pub(crate) fn append_directory(&mut self, entries: &[Entry]) -> usize {
        let directory_offset = self.bytes.len();
        let values_offset = directory_offset + 2 + (12 * entries.len()) + 4;
        let mut entry_bytes = Vec::new();
        let mut value_bytes = Vec::new();

        entry_bytes.extend_from_slice(&self.uint16(entries.len() as u16));
        for entry in entries {
            entry_bytes.extend_from_slice(&self.uint16(entry.tag));
            entry_bytes.extend_from_slice(&self.uint16(entry.r#type));
            entry_bytes.extend_from_slice(&self.uint32(entry.count));
            if entry.value.len() <= 4 {
                let mut inline = [0_u8; 4];
                inline[..entry.value.len()].copy_from_slice(&entry.value);
                entry_bytes.extend_from_slice(&inline);
            } else {
                entry_bytes.extend_from_slice(&self.uint32((values_offset + value_bytes.len()) as u32));
                value_bytes.extend_from_slice(&entry.value);
            }
        }

        entry_bytes.extend_from_slice(&self.uint32(0)); // no next directory
        self.bytes.extend_from_slice(&entry_bytes);
        self.bytes.extend_from_slice(&value_bytes);
        directory_offset
    }

    pub(crate) fn to_array(&self) -> Vec<u8> {
        self.bytes.clone()
    }
}

/// The optional parameters of the C# `SyntheticClip.Exif`, with its defaults.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ExifOptions {
    /// Byte order of the TIFF structure.
    pub(crate) little_endian: bool,
    /// Lens name for the Exif lens tag, or `None` to leave the tag out.
    pub(crate) lens_name: Option<String>,
    /// The lens data block, or `None` for the default block.
    pub(crate) lens_data_block: Option<Vec<u8>>,
    /// The sensor area tag's numbers, or `None` for the default numbers.
    pub(crate) sensor_area_items: Option<Vec<u32>>,
    pub(crate) include_lens_data_block: bool,
    pub(crate) include_sensor_area: bool,
}

impl Default for ExifOptions {
    fn default() -> ExifOptions {
        ExifOptions {
            little_endian: true,
            lens_name: Some(LENS_NAME_39.to_string()),
            lens_data_block: None,
            sensor_area_items: None,
            include_lens_data_block: true,
            include_sensor_area: true,
        }
    }
}

/// Complete Exif data shaped like a camera's: main directory -> Exif directory -> maker note
/// directory holding the lens data.
pub(crate) fn exif(options: &ExifOptions) -> Vec<u8> {
    let mut tiff = TiffBuilder::new(options.little_endian);

    // Maker note first, so its position is known when the Exif directory is written.
    let mut maker_entries = Vec::new();
    if options.include_lens_data_block {
        let block = options.lens_data_block.clone().unwrap_or_else(|| lens_data_block(&BlockValues::default()));
        maker_entries.push(tiff.opaque(0x4033, &block));
    }

    if options.include_sensor_area {
        let items = options.sensor_area_items.clone().unwrap_or_else(|| sensor_area_items(CAMERA_ROLL_RAW, 0));
        maker_entries.push(tiff.uint32_values(0x4059, &items));
    }

    let maker_note_offset = tiff.append_directory(&maker_entries);
    let maker_note_length = tiff.length() - maker_note_offset;

    let mut exif_entries = vec![
        // The maker note entry refers to bytes already written, so its value field is the position.
        Entry::new(0x927C, 7, maker_note_length as u32, Vec::new()),
    ];
    if let Some(lens_name) = &options.lens_name {
        exif_entries.push(tiff.text(0xA434, lens_name));
    }

    let exif_offset = tiff.append_directory(&exif_entries);
    let maker_note_position = tiff.uint32(maker_note_offset as u32);
    tiff.patch(exif_offset + 2 + 8, &maker_note_position);

    let main_entries = [tiff.text(0x0110, CAMERA_NAME), tiff.uint32_values(0x8769, &[exif_offset as u32])];
    let main_offset = tiff.append_directory(&main_entries);
    tiff.set_main_directory_offset(main_offset as u32);
    tiff.to_array()
}

// ---- JPEG ------------------------------------------------------------------

/// A JPEG that consists of a start marker, an Exif segment and an end marker.
pub(crate) fn jpeg(exif_tiff_data: &[u8]) -> Vec<u8> {
    let content = concat(&[b"Exif\0\0", exif_tiff_data]);
    // `checked((ushort)...)` in the C#.
    let length = u16::try_from(content.len() + 2).expect("the Exif data fits one JPEG segment").to_be_bytes();
    concat(&[&[0xFF, 0xD8, 0xFF, 0xE1], &length, &content, &[0xFF, 0xD9]])
}

// ---- MP4 -------------------------------------------------------------------

pub(crate) fn concat(parts: &[&[u8]]) -> Vec<u8> {
    parts.concat()
}

/// A box with the usual 8-byte header (`SyntheticClip.Box` in the C#).
pub(crate) fn box_of(r#type: &str, payload_parts: &[&[u8]]) -> Vec<u8> {
    let payload = concat(payload_parts);
    let size = ((8 + payload.len()) as u32).to_be_bytes();
    concat(&[&size, &latin1_bytes(r#type), &payload])
}

/// A small but complete clip file: ftyp, moov (maker's container with the thumbnail, then a dummy
/// movie header) and an mdat that stands for the video data.
pub(crate) fn mp4(thumbnail_jpeg: &[u8]) -> Vec<u8> {
    concat(&[
        &box_of("ftyp", &[b"mp42", &[0; 4]]),
        &box_of(
            "moov",
            &[
                &box_of(
                    "uuid",
                    &[
                        &METADATA_CONTAINER_IDENTIFIER,
                        &box_of("CNCV", &[b"test"]),
                        &box_of("CNTH", &[&box_of("CNDA", &[thumbnail_jpeg])]),
                    ],
                ),
                &box_of("mvhd", &[&[0; 100]]),
            ],
        ),
        &box_of("mdat", &[&[0; 64]]),
    ])
}

/// How closely a converted per-eye angle must match the camera's value with the simple sign rule
/// applied. The exact conversion differs from that rule by the product of two small angles, under
/// 0.001 degrees for the lens data used in the tests.
pub(crate) const ANGLE_TOLERANCE_DEGREES: f64 = 0.001;

/// Passes when two numbers differ by no more than the tolerance.
#[track_caller]
pub(crate) fn assert_near(expected: f64, actual: f64, tolerance: f64) {
    assert!((expected - actual).abs() <= tolerance, "Expected {expected} within {tolerance}, got {actual}.");
}

/// A complete synthetic clip with default lens data.
pub(crate) fn mp4_with_default_lens_data() -> Vec<u8> {
    mp4(&jpeg(&exif(&ExifOptions::default())))
}

/// A [`MediaInfo`] for a synthetic or sample clip; only path and frame size matter to the
/// calibration. The C# defaults for the size are [`FRAME_WIDTH`] and [`FRAME_HEIGHT`].
pub(crate) fn info(path: &str, width: i32, height: i32) -> MediaInfo {
    MediaInfo {
        path: path.to_string(),
        width,
        height,
        frame_rate: Rational::new(30000, 1001),
        duration: TimeSpan::from_seconds(1.0),
        video_codec: "hevc".to_string(),
        pixel_format: "yuv422p10le".to_string(),
        bit_depth: 10,
        has_audio: false,
        ..MediaInfo::default()
    }
}

/// `Encoding.Latin1.GetBytes`: a character above 255 becomes a question mark.
fn latin1_bytes(text: &str) -> Vec<u8> {
    text.chars().map(|character| u8::try_from(u32::from(character)).unwrap_or(b'?')).collect()
}
