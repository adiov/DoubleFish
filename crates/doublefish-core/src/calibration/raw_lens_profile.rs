//! Port of src/DoubleFish.Core/Calibration/RawLensProfile.cs.

#[cfg(feature = "color")]
use rayon::prelude::*;

#[cfg(feature = "color")]
use super::raw_calibration_tables::RawCalibrationTables;
use super::{Error, Result};
use crate::support::dotnet_math;
#[cfg(feature = "color")]
use crate::CancellationToken;

const SENSOR_PITCH_OFFSET: usize = 0x20;
const SHADING_COUNT_OFFSET: usize = 0x80;
const ABERRATION_COUNT_OFFSET: usize = 0x82;
const SHADING_VALUES_OFFSET: usize = 0x86;
const SHADING_RADII_OFFSET: usize = 0x16c;
const RED_VALUES_OFFSET: usize = 0x252;
const BLUE_VALUES_OFFSET: usize = 0x280;
const ABERRATION_RADII_OFFSET: usize = 0x2ae;
const FLAGS_OFFSET: usize = 0x3d8;
const EXTENDED_TABLE_BIT: u16 = 0x40;
const MAX_NODES: usize = 23; // distance between the extended R/B tables is 46 bytes.
const RADIUS_UNITS_PER_MILLIMETRE: f64 = 4095.0 / 21.635;
const SHADING_UNITY: i32 = 8191;
const UNSET_ABERRATION: u16 = 0x1000;
const ABERRATION_UNITY: i32 = 0x4000;
const LINEAR_BAYER_BLACK: i32 = 512;
const LINEAR_BAYER_MAXIMUM: i32 = 16383;

/// Nodes in one row of [`RawLensProfile::copy_worker_tables`]: the packet's most plus the aberration prefix.
pub(crate) const WORKER_TABLE_ROW: usize = MAX_NODES + 1;

/// The timed lens packet's radial shading and channel-shift profiles.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct RawLensProfile {
    pitch_millimetres: f64,
    shading: Option<Profile>,
    red_shift: Option<Profile>,
    blue_shift: Option<Profile>,
}

impl RawLensProfile {
    pub(crate) fn pitch_millimetres(&self) -> f64 {
        self.pitch_millimetres
    }

    pub(crate) fn has_peripheral_illumination(&self) -> bool {
        self.shading.is_some()
    }

    pub(crate) fn has_chromatic_aberration(&self) -> bool {
        self.red_shift.is_some() && self.blue_shift.is_some()
    }

    /// Reads a timed lens packet with calibrated radial responses.
    pub(crate) fn try_read(packet: &[u8]) -> Option<RawLensProfile> {
        if packet.len() < size_of::<u16>() {
            return None;
        }

        let pitch_nanometres: i32;
        let (shading, red, blue);
        match u16_at(packet, 0) {
            0x3061 if packet.len() >= FLAGS_OFFSET + size_of::<u16>() && (u16_at(packet, FLAGS_OFFSET) & EXTENDED_TABLE_BIT) != 0 => {
                pitch_nanometres = i32::from(u16_at(packet, SENSOR_PITCH_OFFSET));
                let shading_count = usize::from(u16_at(packet, SHADING_COUNT_OFFSET));
                let aberration_count = usize::from(u16_at(packet, ABERRATION_COUNT_OFFSET));
                shading = read_profile(packet, shading_count, SHADING_RADII_OFFSET, SHADING_VALUES_OFFSET, true);
                red = read_profile(packet, aberration_count, ABERRATION_RADII_OFFSET, RED_VALUES_OFFSET, false);
                blue = read_profile(packet, aberration_count, ABERRATION_RADII_OFFSET, BLUE_VALUES_OFFSET, false);
            }
            0x5002 if packet.len() >= 0x442 => {
                // The wider packet carries extended shading and aberration profiles at separate offsets.
                pitch_nanometres = i32::from(u16_at(packet, 0x184));
                let radial_node_count = usize::from(u16_at(packet, 0x1e6));
                shading = read_profile(packet, radial_node_count, 0x2d2, 0x1ec, true);
                red = read_profile(packet, radial_node_count, 0x414, 0x3b8, false);
                blue = read_profile(packet, radial_node_count, 0x414, 0x3e6, false);
            }
            _ => return None,
        }

        if pitch_nanometres == 0 || (shading.is_none() && (red.is_none() || blue.is_none())) {
            None
        } else {
            Some(RawLensProfile {
                pitch_millimetres: f64::from(pitch_nanometres) / 1_000_000.0,
                shading,
                red_shift: red,
                blue_shift: blue,
            })
        }
    }

    /// Multiplier for the linear sensor signal at this source radius.
    pub(crate) fn get_illumination_gain(&self, radius_pixels: f64) -> f64 {
        match &self.shading {
            None => 1.0,
            Some(shading) => f64::from(SHADING_UNITY) / shading.interpolate(self.radius_units(radius_pixels)),
        }
    }

    /// Positive values move backwards sampling farther out from the lens centre. Returns (red, blue).
    pub(crate) fn get_chromatic_shifts_pixels(&self, radius_pixels: f64) -> (f64, f64) {
        let radius = self.radius_units(radius_pixels);
        (
            self.red_shift.as_ref().map_or(0.0, |profile| profile.interpolate(radius)) / self.pitch_millimetres,
            self.blue_shift.as_ref().map_or(0.0, |profile| profile.interpolate(radius)) / self.pitch_millimetres,
        )
    }

    /// Corrects one 12-bit sensor code before demosaicing. The inverse table contains the target
    /// camera's 14-bit pre-compression codes, with the low two bits discarded when returning to
    /// the 12-bit mosaic. It must be the camera response table, not a nearest search in the
    /// forward table.
    pub(crate) fn correct_illumination_code(&self, source_code: u16, radius_pixels: f64, forward: &[u16], inverse: &[u16]) -> Result<u16> {
        let Some(shading) = &self.shading else {
            return Ok(source_code);
        };
        if forward.len() != 4096 || inverse.len() != (LINEAR_BAYER_MAXIMUM + 1) as usize {
            return Err(Error::invalid_data("The optics stage requires the paired RAW linearization tables."));
        }

        Ok(correct_illumination_sample(source_code, radius_pixels as f32, self.pitch_millimetres as f32, forward, inverse, shading))
    }

    /// Applies the Quick developer's peripheral illumination to Bayer codes before interpolation.
    /// Both centres use absolute full-scale sensor indices and are ordered by source half.
    /// `rectangle` is (x, y, width, height); the C# default of `decode_scale` is 1.
    #[cfg(feature = "color")]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn apply_peripheral_illumination(
        &self,
        mosaic: &mut [u16],
        stride: i32,
        rectangle: (i32, i32, i32, i32),
        first_half_centre: (f32, f32),
        second_half_centre: (f32, f32),
        tables: &RawCalibrationTables,
        cancellation_token: &CancellationToken,
        decode_scale: i32,
    ) -> Result<()> {
        let Some(profile) = &self.shading else {
            return Ok(());
        };

        let (x, y, width, height) = rectangle;
        if stride <= 0
            || mosaic.len() % stride as usize != 0
            || x < 0
            || y < 0
            || width <= 0
            || height <= 0
            || i64::from(x) + i64::from(width) > i64::from(stride)
            || i64::from(y) + i64::from(height) > (mosaic.len() / stride as usize) as i64
        {
            return Err(crate::api::Error::argument("The correction rectangle does not fit in the Bayer mosaic.", "rectangle").into());
        }
        if !first_half_centre.0.is_finite() || !first_half_centre.1.is_finite() {
            return Err(argument_out_of_range("firstHalfCentre"));
        }
        if !second_half_centre.0.is_finite() || !second_half_centre.1.is_finite() {
            return Err(argument_out_of_range("secondHalfCentre"));
        }
        if !matches!(decode_scale, 1 | 2 | 4) {
            return Err(argument_out_of_range("decodeScale"));
        }

        let pitch = self.pitch_millimetres as f32;
        let first = (first_half_centre.0 / decode_scale as f32, first_half_centre.1 / decode_scale as f32);
        let second = (second_half_centre.0 / decode_scale as f32, second_half_centre.1 / decode_scale as f32);
        let end_x = x + width;
        let split_x = (stride / 2).clamp(x, end_x);
        let forward = tables.forward();
        let inverse = tables.inverse();
        let stride = stride as usize;
        // Parallel.For over the rows; every row is independent of the others.
        mosaic[y as usize * stride..(y + height) as usize * stride].par_chunks_mut(stride).enumerate().try_for_each(|(index, samples)| {
            if cancellation_token.is_cancellation_requested() {
                return Err(Error::Cancelled);
            }

            let row = y + index as i32;
            apply_half(samples, x, split_x, row, first, forward, inverse, profile, pitch, decode_scale);
            apply_half(samples, split_x, end_x, row, second, forward, inverse, profile, pitch, decode_scale);
            Ok(())
        })
    }

    #[cfg(feature = "color")]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn prepare_hq_illumination_row(
        &self,
        source: &[u16],
        linear_destination: &mut [u16],
        first_column: i32,
        row: i32,
        full_width: i32,
        first_half_centre: (f32, f32),
        second_half_centre: (f32, f32),
        calibration: &RawCalibrationTables,
        first_gain: i32,
        second_gain: i32,
    ) -> Result<()> {
        let profile = self.shading.as_ref().ok_or_else(|| Error::invalid_data("The clip has no timed shading profile."))?;
        let split = (full_width / 2 - first_column).clamp(0, source.len() as i32) as usize;
        let forward = calibration.forward();
        let pitch = self.pitch_millimetres as f32;
        let mut prepare_half = |left: usize, right: usize, centre: (f32, f32)| {
            let dy = row as f32 - centre.1;
            let dy_squared = dy * dy;
            for column in left..right {
                let dx = (first_column + column as i32) as f32 - centre.0;
                let radius = f64::from(dx * dx + dy_squared).sqrt() as f32;
                let shading_gain = get_illumination_gain_for_worker(radius, pitch, profile);
                let linear = i32::from(forward[usize::from(source[column])]) - LINEAR_BAYER_BLACK;
                let white_balance_gain = if (column & 1) == 0 { first_gain } else { second_gain };
                let adjusted = (linear as f32 * shading_gain * white_balance_gain as f32 / 1024.0 + LINEAR_BAYER_BLACK as f32) as i32;
                linear_destination[column] = adjusted.clamp(0, LINEAR_BAYER_MAXIMUM) as u16;
            }
        };
        prepare_half(0, split, first_half_centre);
        prepare_half(split, source.len(), second_half_centre);
        Ok(())
    }

    /// The profiles as the single-precision workers read them, for the GPU optics kernels: five
    /// rows of [`WORKER_TABLE_ROW`] values (shading radii, shading values, shift radii, red
    /// shifts, blue shifts). Returns (shading count, shift count); a count of zero means the clip
    /// has no such profile.
    pub(crate) fn copy_worker_tables(&self, destination: &mut [f32]) -> Result<(i32, i32)> {
        if destination.len() != 5 * WORKER_TABLE_ROW {
            return Err(crate::api::Error::argument("The worker tables need five rows.", "destination").into());
        }

        destination.fill(0.0);
        let (shading_rows, shift_rows) = destination.split_at_mut(2 * WORKER_TABLE_ROW);
        let shading_count = self.shading.as_ref().map_or(0, |shading| shading.radii.len() as i32);
        if let Some(shading) = &self.shading {
            let (radii, values) = shading_rows.split_at_mut(WORKER_TABLE_ROW);
            shading.copy_for_worker(radii, values);
        }

        let (Some(red_shift), Some(blue_shift)) = (&self.red_shift, &self.blue_shift) else {
            return Ok((shading_count, 0));
        };

        let (radii, values) = shift_rows.split_at_mut(WORKER_TABLE_ROW);
        let (red_values, blue_values) = values.split_at_mut(WORKER_TABLE_ROW);
        red_shift.copy_for_worker(radii, red_values);
        blue_shift.copy_for_worker(radii, blue_values);
        Ok((shading_count, red_shift.radii.len() as i32))
    }

    /// Corrects one red or blue site from the uncorrected interpolated camera colour/green
    /// planes. The caller replaces only that Bayer site and uses the factory optical centre on
    /// its corresponding source half. The C# default of `sensor_origin_x` is 0.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn correct_chromatic_site(
        &self,
        channel: &[u16],
        green: &[u16],
        stride: i32,
        x: i32,
        y: i32,
        centre_x: f64,
        centre_y: f64,
        red: bool,
        decode_scale: i32,
        sensor_origin_x: i32,
    ) -> Result<u16> {
        if stride < 3 || channel.len() % stride as usize != 0 || channel.len() != green.len() || decode_scale <= 0 {
            return Err(Error::invalid_data("The RAW aberration planes do not have matching dimensions."));
        }

        let height = (channel.len() / stride as usize) as i32;
        if height < 3 || x < 0 || x >= stride || y < 0 || y >= height {
            return Err(argument_out_of_range("x"));
        }

        let dx = (x + sensor_origin_x) as f32 - centre_x as f32;
        let dy = y as f32 - centre_y as f32;
        let radius = f64::from(dx * dx + dy * dy).sqrt() as f32;
        let shift_profile = if red { &self.red_shift } else { &self.blue_shift };
        let Some(shift_profile) = shift_profile else {
            return Ok(channel[(y * stride + x) as usize]);
        };
        if radius == 0.0 {
            return Ok(channel[(y * stride + x) as usize]);
        }

        let pitch = self.pitch_millimetres as f32 * decode_scale as f32;
        let radius_units = radius * pitch / 21.635_f32 * 4095.0_f32;
        let relative_scale = (shift_profile.interpolate_for_worker(radius_units) / pitch + radius) / radius;
        let sample_x = relative_scale * dx + centre_x as f32;
        let sample_y = relative_scale * dy + centre_y as f32;
        Ok(correct_chromatic_sample(channel, green, stride, height, x, y, sample_x, sample_y, sensor_origin_x))
    }

    fn radius_units(&self, radius_pixels: f64) -> f64 {
        radius_pixels * self.pitch_millimetres * RADIUS_UNITS_PER_MILLIMETRE
    }
}

/// `new ArgumentOutOfRangeException(nameof(parameter))`, with the message .NET gives it.
fn argument_out_of_range(parameter_name: &'static str) -> Error {
    Error::Api(crate::api::Error::ArgumentOutOfRange {
        message: "Specified argument was out of the range of valid values.".to_string(),
        parameter_name,
    })
}

#[cfg(feature = "color")]
#[allow(clippy::too_many_arguments)]
fn apply_half(
    samples: &mut [u16],
    start: i32,
    end: i32,
    row: i32,
    centre: (f32, f32),
    forward: &[u16],
    inverse: &[u16],
    profile: &Profile,
    pitch: f32,
    decode_scale: i32,
) {
    let dy = row as f32 - centre.1;
    let dy_squared = dy * dy;
    for column in start..end {
        let dx = column as f32 - centre.0;
        let radius = (f64::from(dx * dx + dy_squared).sqrt() * f64::from(decode_scale)) as f32;
        let sample = &mut samples[column as usize];
        *sample = correct_illumination_sample(*sample, radius, pitch, forward, inverse, profile);
    }
}

fn correct_illumination_sample(source_code: u16, radius_pixels: f32, pitch: f32, forward: &[u16], inverse: &[u16], shading: &Profile) -> u16 {
    let linear = i32::from(forward[usize::from(source_code).min(forward.len() - 1)]);
    let gain = get_illumination_gain_for_worker(radius_pixels, pitch, shading);
    let adjusted = (((linear - LINEAR_BAYER_BLACK) as f32 * gain + LINEAR_BAYER_BLACK as f32) as i32).clamp(0, LINEAR_BAYER_MAXIMUM) as usize;
    if forward.len() == 4096 {
        inverse[adjusted] >> 2
    } else {
        inverse[adjusted]
    }
}

fn get_illumination_gain_for_worker(radius_pixels: f32, pitch: f32, shading: &Profile) -> f32 {
    let radius = pitch * radius_pixels / 21.635_f32 * 4095.0_f32;
    1.0_f32 / (shading.interpolate_for_worker(radius) / SHADING_UNITY as f32)
}

#[allow(clippy::too_many_arguments)]
fn correct_chromatic_sample(
    channel: &[u16],
    green: &[u16],
    stride: i32,
    height: i32,
    x: i32,
    y: i32,
    sample_x: f32,
    sample_y: f32,
    sensor_origin_x: i32,
) -> u16 {
    let (x0, x1, fx) = prepare_shifted_axis(x, sample_x, stride, sensor_origin_x);
    let (y0, y1, fy) = prepare_shifted_axis(y, sample_y, height, 0);
    let stride = stride as usize;
    let x = x as usize;
    let y = y as usize;
    let height = height as usize;
    let at = |plane: &[u16], index: usize| i32::from(plane[index]);
    let shifted = bilinear(
        at(channel, y0 * stride + x0),
        at(channel, y0 * stride + x1),
        at(channel, y1 * stride + x0),
        at(channel, y1 * stride + x1),
        fx,
        fy,
    );

    let left = x.saturating_sub(1);
    let right = (stride - 1).min(x + 1);
    let above = y.saturating_sub(1) * stride;
    let middle = y * stride;
    let below = (height - 1).min(y + 1) * stride;
    let inverse_x = 1.0_f32 - fx;
    let inverse_y = 1.0_f32 - fy;

    // Four reverse samples restore detail lost by the lateral resample.
    // The original truncates each of these samples before the final blend.
    let lower_right = bilinear(at(green, below + right), at(green, below + x), at(green, middle + right), at(green, middle + x), inverse_x, inverse_y);
    let lower_left = bilinear(at(green, below + x), at(green, below + left), at(green, middle + x), at(green, middle + left), inverse_x, inverse_y);
    let upper_right = bilinear(at(green, middle + right), at(green, middle + x), at(green, above + right), at(green, above + x), inverse_x, inverse_y);
    let upper_left = bilinear(at(green, middle + x), at(green, middle + left), at(green, above + x), at(green, above + left), inverse_x, inverse_y);
    let smoothed = bilinear(lower_right, lower_left, upper_right, upper_left, 1.0_f32 - inverse_x, 1.0_f32 - inverse_y);
    (shifted + at(green, middle + x) - smoothed).clamp(0, 32767) as u16
}

fn bilinear(upper_left: i32, upper_right: i32, lower_left: i32, lower_right: i32, fx: f32, fy: f32) -> i32 {
    ((lower_right - upper_right - lower_left + upper_left) as f32 * fx * fy
        + (upper_right - upper_left) as f32 * fx
        + (lower_left - upper_left) as f32 * fy
        + upper_left as f32) as i32
}

/// Returns (first, second, fraction).
fn prepare_shifted_axis(origin: i32, sample: f32, length: i32, sensor_origin: i32) -> (usize, usize, f32) {
    let mut target = sample as i32;
    let mut fraction = sample - target as f32;
    if target < 0 {
        target = 0;
        fraction = 0.0;
    } else if target > length - 2 {
        target = length - 2;
        fraction = 1.0;
    }

    let corrected = origin + (target - origin - sensor_origin).clamp(-6, 6);
    (corrected.clamp(0, length - 1) as usize, (corrected + 1).clamp(0, length - 1) as usize, fraction)
}

fn read_profile(packet: &[u8], count: usize, radii_offset: usize, values_offset: usize, attenuation: bool) -> Option<Profile> {
    if !(2..=MAX_NODES).contains(&count) || radii_offset + count * 2 > packet.len() || values_offset + count * 2 > packet.len() {
        return None;
    }

    let prefix = if attenuation || u16_at(packet, radii_offset) == 0 { 0 } else { 1 };
    let mut nodes = vec![0_u16; count + prefix];
    let mut values = vec![0_u16; count + prefix];
    if prefix != 0 {
        values[0] = ABERRATION_UNITY as u16;
    }

    for i in 0..count {
        let index = i + prefix;
        nodes[index] = u16_at(packet, radii_offset + i * 2);
        let value = u16_at(packet, values_offset + i * 2);
        if (index > 0 && nodes[index] <= nodes[index - 1]) || (attenuation && value == 0) {
            return None;
        }

        values[index] = value;
    }

    Some(Profile { radii: nodes, values, is_attenuation: attenuation })
}

fn u16_at(bytes: &[u8], offset: usize) -> u16 {
    u16::from_le_bytes([bytes[offset], bytes[offset + 1]])
}

#[derive(Clone, Debug, PartialEq)]
struct Profile {
    radii: Vec<u16>,
    values: Vec<u16>,
    is_attenuation: bool,
}

impl Profile {
    fn interpolate(&self, radius: f64) -> f64 {
        let mut end = 1;
        while end < self.radii.len() - 1 && radius > f64::from(self.radii[end]) {
            end += 1;
        }

        let first_radius = i32::from(self.radii[end - 1]);
        let fraction = dotnet_math::clamp((radius - f64::from(first_radius)) / f64::from(i32::from(self.radii[end]) - first_radius), 0.0, 1.0);
        let first = self.as_physical_value(self.values[end - 1]);
        let last = self.as_physical_value(self.values[end]);
        first + fraction * (last - first)
    }

    fn interpolate_for_worker(&self, radius: f32) -> f32 {
        let mut end = 1;
        while end < self.radii.len() - 1 && radius >= f32::from(self.radii[end]) {
            end += 1;
        }

        let first_radius = i32::from(self.radii[end - 1]);
        let fraction = max_with_zero((radius - first_radius as f32) / (i32::from(self.radii[end]) - first_radius) as f32);
        self.as_worker_value(self.values[end - 1]) * (1.0_f32 - fraction) + self.as_worker_value(self.values[end]) * fraction
    }

    fn copy_for_worker(&self, radii: &mut [f32], values: &mut [f32]) {
        for index in 0..self.radii.len() {
            radii[index] = f32::from(self.radii[index]);
            values[index] = self.as_worker_value(self.values[index]);
        }
    }

    fn as_physical_value(&self, value: u16) -> f64 {
        if self.is_attenuation {
            f64::from(value)
        } else if value == UNSET_ABERRATION {
            0.0
        } else {
            0.2 * f64::from(i32::from(value) - ABERRATION_UNITY) / f64::from(ABERRATION_UNITY)
        }
    }

    fn as_worker_value(&self, value: u16) -> f32 {
        if self.is_attenuation {
            f32::from(value)
        } else if value == UNSET_ABERRATION {
            0.0
        } else {
            (i32::from(value) - ABERRATION_UNITY) as f32 * 0.2_f32 / ABERRATION_UNITY as f32
        }
    }
}

/// `Math.Max(0, value)` for `float`: NaN stays NaN, and either zero gives positive zero.
fn max_with_zero(value: f32) -> f32 {
    if value != 0.0 {
        if value < 0.0 {
            0.0
        } else {
            value
        }
    } else {
        0.0
    }
}
