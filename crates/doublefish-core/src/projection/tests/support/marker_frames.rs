//! Port of tests/DoubleFish.Core.Tests/Projection/Support/MarkerFrames.cs.
//!
//! Synthetic pictures with one bright dot, for measuring where the remap puts a known direction.

use crate::api::{EyeCalibration, MediaInfo, Rational};
use crate::projection::view_direction::ViewDirection;
use crate::TimeSpan;

/// A grey frame (one byte per pixel) that is black except for a soft dot where an ideal
/// equidistant fisheye with the given calibration images `direction`.
pub(crate) fn draw_fisheye_marker(
    frame_width_pixels: i32,
    frame_height_pixels: i32,
    eye: &EyeCalibration,
    direction: ViewDirection,
) -> Vec<u8> {
    // Equidistant fisheye: distance from the circle centre is
    // proportional to the angle from the optical axis; the rim
    // (RadiusPixels) is FovDegrees / 2 off axis.
    let length =
        ((direction.right * direction.right) + (direction.up * direction.up) + (direction.forward * direction.forward)).sqrt();
    let angle_off_axis_degrees = (direction.forward / length).acos() * 180.0 / std::f64::consts::PI;
    let distance_pixels = eye.radius_pixels * angle_off_axis_degrees / (eye.fov_degrees / 2.0);

    let sideways = ((direction.right * direction.right) + (direction.up * direction.up)).sqrt();
    let unit_right = if sideways > 0.0 { direction.right / sideways } else { 0.0 };
    let unit_up = if sideways > 0.0 { direction.up / sideways } else { 0.0 };

    // Picture y runs downwards, "up" in the scene is towards smaller y.
    let marker_x = eye.center_x_pixels + (distance_pixels * unit_right);
    let marker_y = eye.center_y_pixels - (distance_pixels * unit_up);

    let mut pixels = vec![0_u8; (frame_width_pixels * frame_height_pixels) as usize];
    const DOT_SIGMA_PIXELS: f64 = 2.5;
    let reach = (DOT_SIGMA_PIXELS * 4.0).ceil() as i32;
    for row in (marker_y as i32 - reach).max(0)..frame_height_pixels.min(marker_y as i32 + reach + 1) {
        for column in (marker_x as i32 - reach).max(0)..frame_width_pixels.min(marker_x as i32 + reach + 1) {
            let dx = f64::from(column) + 0.5 - marker_x;
            let dy = f64::from(row) + 0.5 - marker_y;
            let brightness = 255.0 * (-((dx * dx) + (dy * dy)) / (2.0 * DOT_SIGMA_PIXELS * DOT_SIGMA_PIXELS)).exp();
            pixels[((row * frame_width_pixels) + column) as usize] = brightness.round_ties_even() as u8;
        }
    }

    pixels
}

/// The direction of the dot in one eye of a side-by-side half-equirectangular grey picture:
/// the brightness-weighted centre of everything brighter than a threshold.
pub(crate) fn measure_marker_direction(gray_pixels: &[u8], eye_size_pixels: i32, use_right_half: bool) -> ViewDirection {
    let frame_width_pixels = 2 * eye_size_pixels;
    let first_column = if use_right_half { eye_size_pixels } else { 0 };
    const DARKEST_COUNTED_LEVEL: i32 = 40;

    let (mut weight_sum, mut weighted_x, mut weighted_y) = (0.0, 0.0, 0.0);
    for row in 0..eye_size_pixels {
        for column in 0..eye_size_pixels {
            let level = i32::from(gray_pixels[((row * frame_width_pixels) + first_column + column) as usize]);
            if level < DARKEST_COUNTED_LEVEL {
                continue;
            }

            weight_sum += f64::from(level);
            weighted_x += f64::from(level) * (f64::from(column) + 0.5);
            weighted_y += f64::from(level) * (f64::from(row) + 0.5);
        }
    }

    assert!(weight_sum > 0.0, "No marker was found in the output picture.");

    // Half-equirectangular: x spans -90..+90 degrees of longitude from
    // left to right, y spans +90..-90 degrees of latitude from top to bottom.
    let longitude_degrees = ((weighted_x / weight_sum / f64::from(eye_size_pixels)) - 0.5) * 180.0;
    let latitude_degrees = (0.5 - (weighted_y / weight_sum / f64::from(eye_size_pixels))) * 180.0;
    ViewDirection::from_longitude_latitude(longitude_degrees, latitude_degrees)
}

/// The angle between two directions, in degrees.
pub(crate) fn angle_between_degrees(a: ViewDirection, b: ViewDirection) -> f64 {
    let dot = (a.right * b.right) + (a.up * b.up) + (a.forward * b.forward);
    let lengths = ((a.right * a.right) + (a.up * a.up) + (a.forward * a.forward)).sqrt()
        * ((b.right * b.right) + (b.up * b.up) + (b.forward * b.forward)).sqrt();
    (dot / lengths).clamp(-1.0, 1.0).acos() * 180.0 / std::f64::consts::PI
}

/// "WxH", the way FFmpeg takes a frame size.
pub(crate) fn size_text(width_pixels: i32, height_pixels: i32) -> String {
    format!("{width_pixels}x{height_pixels}")
}

/// A `MediaInfo` for a synthetic clip. The C# defaults are pixel format "gray", bit depth 8 and
/// no colour matrix tag.
pub(crate) fn create_source(
    width_pixels: i32,
    height_pixels: i32,
    pixel_format: &str,
    bit_depth: i32,
    color_matrix: Option<&str>,
) -> MediaInfo {
    MediaInfo {
        path: "synthetic".to_string(),
        width: width_pixels,
        height: height_pixels,
        frame_rate: Rational::new(30, 1),
        duration: TimeSpan::from_seconds(1.0),
        video_codec: "rawvideo".to_string(),
        pixel_format: pixel_format.to_string(),
        bit_depth,
        color_matrix: color_matrix.map(str::to_string),
        has_audio: false,
        ..MediaInfo::default()
    }
}
