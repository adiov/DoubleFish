//! Port of src/DoubleFish.Core/Calibration/SensorAreaTag.cs.

use super::camera_attitude;

/// The content of the maker note tag that tells which part of the sensor the recording used and
/// how the camera body was held.
///
/// The sensor area is what converts the lens data (in nanometres on the sensor) into pixels:
/// `pixel pitch = area width / frame width`. It depends on the recording mode (a cropped mode
/// uses a smaller area), which is why circle positions can never be fixed pixel numbers per lens.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct SensorAreaTag {
    /// Width of the sensor area covered by the frame, nanometres. Never zero.
    pub(crate) sensor_width_nanometres: i64,
    /// Height of the sensor area covered by the frame, nanometres. Never zero.
    pub(crate) sensor_height_nanometres: i64,
    /// Roll of the camera body in degrees, -180 (exclusive) to 180, or `None` when missing or implausible.
    pub(crate) camera_roll_degrees: Option<f64>,
    /// Tilt of the camera body in degrees, or `None` when missing or implausible.
    pub(crate) camera_tilt_degrees: Option<f64>,
}

// The tag is a list of 32-bit unsigned numbers; these are the positions we use.

/// Item holding the sensor area width in nanometres.
const SENSOR_WIDTH_INDEX: usize = 2;

/// Item holding the sensor area height in nanometres.
const SENSOR_HEIGHT_INDEX: usize = 3;

/// Item holding the camera roll in tenths of a degree, 0 to 3600.
const CAMERA_ROLL_INDEX: usize = 4;

/// Item holding the camera tilt in tenths of a degree.
const CAMERA_TILT_INDEX: usize = 5;

/// A sensor area wider than this (100 mm) is not a camera this program knows.
const MAX_SENSOR_SIZE_NANOMETRES: i64 = 100_000_000;

impl SensorAreaTag {
    /// Interprets the tag's numbers.
    ///
    /// * `items`: the tag's 32-bit items in file order.
    /// * `notes`: receives a readable reason when the tag is refused.
    ///
    /// Returns the decoded tag, or `None` when the sensor area is missing or zero.
    pub(crate) fn try_parse(items: &[u32], notes: &mut Vec<String>) -> Option<SensorAreaTag> {
        if items.len() <= SENSOR_HEIGHT_INDEX {
            notes.push(format!("The sensor area tag is too short ({} items).", items.len()));
            return None;
        }

        let width = i64::from(items[SENSOR_WIDTH_INDEX]);
        let height = i64::from(items[SENSOR_HEIGHT_INDEX]);
        if width == 0 || height == 0 || width > MAX_SENSOR_SIZE_NANOMETRES || height > MAX_SENSOR_SIZE_NANOMETRES {
            notes.push(format!("The sensor area tag holds an unusable size ({width} x {height} nm)."));
            return None;
        }

        let mut roll_degrees = None;
        let mut tilt_degrees = None;
        if items.len() > CAMERA_TILT_INDEX {
            roll_degrees = to_signed_degrees_or_null(items[CAMERA_ROLL_INDEX]);
            tilt_degrees = to_signed_degrees_or_null(items[CAMERA_TILT_INDEX]);
            if roll_degrees.is_none() || tilt_degrees.is_none() {
                notes.push("The camera attitude recorded with the clip is out of range and is ignored.".to_string());
                roll_degrees = None;
                tilt_degrees = None;
            }
        }

        Some(SensorAreaTag {
            sensor_width_nanometres: width,
            sensor_height_nanometres: height,
            camera_roll_degrees: roll_degrees,
            camera_tilt_degrees: tilt_degrees,
        })
    }
}

/// Converts a raw angle in tenths of a degree to signed degrees. The camera writes roll as
/// 0..3600; a small negative angle might also be stored as a negative 32-bit number, so both
/// readings are accepted. Anything beyond a full turn either way is refused.
fn to_signed_degrees_or_null(raw_tenths_of_degree: u32) -> Option<f64> {
    let mut signed_raw = raw_tenths_of_degree as i32;
    if !(-camera_attitude::RAW_FULL_TURN..=camera_attitude::RAW_FULL_TURN).contains(&signed_raw) {
        return None;
    }

    // Wrap while the value is still a whole number, so that 3598 becomes
    // exactly -2 tenths and not 359.8 - 360 with rounding dust.
    const RAW_HALF_TURN: i32 = camera_attitude::RAW_FULL_TURN / 2;
    if signed_raw > RAW_HALF_TURN {
        signed_raw -= camera_attitude::RAW_FULL_TURN;
    } else if signed_raw <= -RAW_HALF_TURN {
        signed_raw += camera_attitude::RAW_FULL_TURN;
    }

    Some(f64::from(signed_raw) * camera_attitude::DEGREES_PER_RAW_UNIT)
}
