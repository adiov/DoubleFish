//! Port of src/DoubleFish.Core/Calibration/MakerNoteTags.cs.
//!
//! Tag numbers of the Exif data that the calibration reader looks at. The first group is standard
//! Exif/TIFF; the second group is private to the camera maker and lives in the maker note
//! directory.

// ---- Standard TIFF / Exif ------------------------------------------------

/// Main directory: camera model name, text.
pub(crate) const CAMERA_MODEL: u16 = 0x0110;

/// Main directory: position of the Exif sub-directory.
pub(crate) const EXIF_DIRECTORY_POINTER: u16 = 0x8769;

/// Exif directory: the maker note, an opaque value that here holds one more directory.
pub(crate) const MAKER_NOTE: u16 = 0x927C;

/// Exif directory: lens model name, text.
pub(crate) const LENS_MODEL: u16 = 0xA434;

/// Exif directory: actual focal length in millimetres, unsigned rational.
pub(crate) const FOCAL_LENGTH: u16 = 0x920A;

// ---- Maker note ----------------------------------------------------------

/// Maker note: lens model name, text (used when the standard lens tag is missing).
pub(crate) const MAKER_LENS_MODEL: u16 = 0x0095;

/// Maker note: the dual-lens data block (see `lens_data_block_parser`).
pub(crate) const LENS_DATA_BLOCK: u16 = 0x4033;

/// Maker note: recorded sensor area and camera attitude (see `sensor_area_tag`).
pub(crate) const SENSOR_AREA_AND_ATTITUDE: u16 = 0x4059;
