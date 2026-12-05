//! Port of modules/DoubleFish.Stabilizer/src/DoubleFish.Stabilizer/LensModel.cs.

use std::f64::consts::PI;

use crate::dotnet::{clamp_f64, cmath};
use crate::error::{argument, StabilizerError};
use crate::mat3::Mat3;

/// One eye of a dual-fisheye lens, in the terms of note 03 section 1.5.
/// All pixel values refer to the FULL-RESOLUTION source frame (pixel-index convention: an integer
/// coordinate is a pixel centre, no half-pixel term, as in note 03 1.1).
#[derive(Clone, Debug, PartialEq)]
pub struct FisheyeEyeLens {
    /// Optical centre, source pixels (cx, cy of note 03 1.1).
    pub center_x: f64,
    pub center_y: f64,

    /// Radius in source pixels that the ideal equidistant law gives at 90 degrees (R90 of note 03 1.1).
    pub r90: f64,

    /// Polynomial coefficients k1..k6 in percent: D(t) = 1 + (k1 t + ... + k6 t^6) / 100, t = theta / 90 deg,
    /// image radius r = R90 * t * D(t) (note 03 1.5). Empty or `None` = plain equidistant.
    pub distortion_percent: Option<Vec<f64>>,

    /// Per-eye scale of the X term (magnify_v / 16384 of note 03).
    pub magnify_x: f64,

    /// Per-eye scale of the Y term (magnify_h / 16384 of note 03).
    pub magnify_y: f64,

    /// Full field angle of the image circle in degrees (FOV of note 03; 190 for the 5.2 mm lens).
    pub field_of_view_degrees: f64,

    /// Rotation from this eye's lens frame to the common rig frame the analysis works in.
    /// Identity = analyse in the lens frame.
    pub lens_to_rig: Mat3,
}

impl FisheyeEyeLens {
    /// The required members of the C# record; the others get its defaults (magnify 1, field of view 190
    /// degrees, no distortion, identity rotation).
    pub fn new(center_x: f64, center_y: f64, r90: f64) -> FisheyeEyeLens {
        FisheyeEyeLens {
            center_x,
            center_y,
            r90,
            distortion_percent: None,
            magnify_x: 1.0,
            magnify_y: 1.0,
            field_of_view_degrees: 190.0,
            lens_to_rig: Mat3::IDENTITY,
        }
    }
}

/// Both eyes. Left eye = the image circle on the RIGHT half of the camera frame (note 03 1.2).
#[derive(Clone, Debug, PartialEq)]
pub struct StereoFisheyeLens {
    pub left: FisheyeEyeLens,
    pub right: FisheyeEyeLens,
}

impl StereoFisheyeLens {
    /// Builds the description from design data in the units of note 03 1.1 (nanometres on the sensor,
    /// +X right, +Y up, relative to the sensor-area centre). The C# defaults: no distortion, magnify 1.
    #[allow(clippy::too_many_arguments)]
    pub fn from_sensor_geometry(
        frame_width: i32,
        sensor_width_nm: f64,
        sensor_height_nm: f64,
        left_center_x_nm: f64,
        left_center_y_nm: f64,
        right_center_x_nm: f64,
        right_center_y_nm: f64,
        image_circle_diameter_nm: f64,
        field_of_view_degrees: f64,
        distortion_percent: Option<&[f64]>,
        left_magnify_x: f64,
        left_magnify_y: f64,
        right_magnify_x: f64,
        right_magnify_y: f64,
    ) -> StereoFisheyeLens {
        let pitch = sensor_width_nm / frame_width as f64;
        let r90 = image_circle_diameter_nm * 90.0 / field_of_view_degrees / pitch;
        let eye = |cx_nm: f64, cy_nm: f64, mx: f64, my: f64| FisheyeEyeLens {
            center_x: (sensor_width_nm / 2.0 + cx_nm) / pitch,
            center_y: (sensor_height_nm / 2.0 - cy_nm) / pitch,
            r90,
            distortion_percent: distortion_percent.map(|d| d.to_vec()),
            magnify_x: mx,
            magnify_y: my,
            field_of_view_degrees,
            lens_to_rig: Mat3::IDENTITY,
        };
        StereoFisheyeLens {
            left: eye(
                left_center_x_nm,
                left_center_y_nm,
                left_magnify_x,
                left_magnify_y,
            ),
            right: eye(
                right_center_x_nm,
                right_center_y_nm,
                right_magnify_x,
                right_magnify_y,
            ),
        }
    }

    /// Plain equidistant pair with the circles centred in the two frame halves.
    pub fn equidistant(
        frame_width: i32,
        frame_height: i32,
        r90_pixels: f64,
        field_of_view_degrees: f64,
    ) -> StereoFisheyeLens {
        let eye = |cx: f64| FisheyeEyeLens {
            field_of_view_degrees,
            ..FisheyeEyeLens::new(cx, (frame_height - 1) as f64 / 2.0, r90_pixels)
        };
        StereoFisheyeLens {
            left: eye(frame_width as f64 * 0.75 - 0.5),
            right: eye(frame_width as f64 * 0.25 - 0.5),
        }
    }
}

const TABLE_SIZE: usize = 8192;

/// Evaluates one eye's projection (note 03 1.5) in both directions. Immutable and thread-safe.
/// Rays are unit vectors in the note-03 frame: x right, y up, forward = -z.
#[derive(Clone, Debug)]
pub struct EyeProjection {
    lens: FisheyeEyeLens,
    k: [f64; 6],
    theta_of_radius: Vec<f64>, // radius (source px, before magnify) -> theta, uniform in radius
    radius_step: f64,
    max_radius: f64,
    lens_to_rig: Mat3,
    rig_to_lens: Mat3,
    max_theta_radians: f64,
}

impl EyeProjection {
    #[allow(clippy::neg_cmp_op_on_partial_ord)]
    pub fn new(lens: &FisheyeEyeLens) -> Result<EyeProjection, StabilizerError> {
        if !(lens.r90 > 0.0)
            || !(lens.magnify_x > 0.0)
            || !(lens.magnify_y > 0.0)
            || !(lens.field_of_view_degrees > 0.0)
        {
            return argument("R90, the magnify factors and the field of view must be positive. (Parameter 'lens')");
        }

        let mut k = [0f64; 6];
        if let Some(coefficients) = &lens.distortion_percent {
            if coefficients.len() > 6 {
                return argument(
                    "At most six distortion coefficients (k1..k6). (Parameter 'lens')",
                );
            }

            k[..coefficients.len()].copy_from_slice(coefficients);
        }

        let mut projection = EyeProjection {
            lens: lens.clone(),
            k,
            theta_of_radius: Vec::new(),
            radius_step: 0.0,
            max_radius: 0.0,
            lens_to_rig: lens.lens_to_rig,
            rig_to_lens: lens.lens_to_rig.transpose(),
            // Field clamp of note 03 1.5: (FOV + 8 deg) / 2. Stop earlier if the polynomial stops being monotonic.
            max_theta_radians: (lens.field_of_view_degrees + 8.0) / 2.0 * PI / 180.0,
        };

        const PROBE: i32 = 4096;
        let mut previous = 0.0;
        for i in 1..=PROBE {
            let theta = projection.max_theta_radians * i as f64 / PROBE as f64;
            let r = projection.radius_of_theta(theta);
            if r <= previous {
                projection.max_theta_radians =
                    projection.max_theta_radians * (i - 1) as f64 / PROBE as f64;
                break;
            }

            previous = r;
        }

        projection.max_radius = projection.radius_of_theta(projection.max_theta_radians);
        projection.radius_step = projection.max_radius / (TABLE_SIZE - 1) as f64;
        let mut table = vec![0f64; TABLE_SIZE];
        let mut lo = 0.0;
        for (i, entry) in table.iter_mut().enumerate().skip(1) {
            let target = i as f64 * projection.radius_step;
            let (mut a, mut b) = (lo, projection.max_theta_radians);
            for _ in 0..60 {
                let mid = 0.5 * (a + b);
                if projection.radius_of_theta(mid) < target {
                    a = mid;
                } else {
                    b = mid;
                }
            }

            *entry = 0.5 * (a + b);
            lo = a;
        }

        projection.theta_of_radius = table;
        Ok(projection)
    }

    pub fn lens(&self) -> &FisheyeEyeLens {
        &self.lens
    }

    /// Largest angle from the lens axis the model is evaluated for.
    pub fn max_theta_radians(&self) -> f64 {
        self.max_theta_radians
    }

    /// Image radius in source pixels (before the per-eye magnify) at angle theta from the axis.
    pub fn radius_of_theta(&self, theta_radians: f64) -> f64 {
        let k = &self.k;
        let t = theta_radians / (PI / 2.0);
        let poly = t * (k[0] + t * (k[1] + t * (k[2] + t * (k[3] + t * (k[4] + t * k[5])))));
        self.lens.r90 * t * (1.0 + poly / 100.0)
    }

    /// Source pixels per radian at the optical axis (R90 / (pi/2)).
    pub fn pixels_per_radian_at_center(&self) -> f64 {
        self.lens.r90 / (PI / 2.0) * 0.5 * (self.lens.magnify_x + self.lens.magnify_y)
    }

    /// Source pixel to unit ray in the rig frame: (rx, ry, rz, theta from the axis in radians).
    /// `None` when the pixel lies outside the modelled field.
    pub fn try_pixel_to_ray(&self, x: f64, y: f64) -> Option<(f64, f64, f64, f64)> {
        let u = (x - self.lens.center_x) / self.lens.magnify_x;
        let v = (self.lens.center_y - y) / self.lens.magnify_y; // +y up
        let r = (u * u + v * v).sqrt();
        if r > self.max_radius {
            return None;
        }

        let f = r / self.radius_step;
        let mut i = f as i32;
        if i >= TABLE_SIZE as i32 - 1 {
            i = TABLE_SIZE as i32 - 2;
        }

        let table = &self.theta_of_radius;
        let iu = i as usize;
        let theta = table[iu] + (table[iu + 1] - table[iu]) * (f - i as f64);
        let (s, c) = (cmath::sin(theta), cmath::cos(theta));
        let (dx, dy) = if r < 1e-12 {
            (0.0, 0.0)
        } else {
            (s * u / r, s * v / r)
        };
        let (rx, ry, rz) = self.lens_to_rig.apply(dx, dy, -c);
        Some((rx, ry, rz, theta))
    }

    /// Unit ray in the rig frame to source pixel. `None` beyond the modelled field.
    pub fn try_ray_to_pixel(&self, rx: f64, ry: f64, rz: f64) -> Option<(f64, f64)> {
        let (dx, dy, dz) = self.rig_to_lens.apply(rx, ry, rz);
        let norm = (dx * dx + dy * dy + dz * dz).sqrt();
        let theta = cmath::acos(clamp_f64(-dz / norm, -1.0, 1.0));
        #[allow(clippy::neg_cmp_op_on_partial_ord)]
        if theta > self.max_theta_radians {
            return None;
        }

        let r = self.radius_of_theta(theta);
        let h = (dx * dx + dy * dy).sqrt();
        let (cos, sin) = if h < 1e-15 {
            (1.0, 0.0)
        } else {
            (dx / h, dy / h)
        };
        Some((
            self.lens.center_x + r * cos * self.lens.magnify_x,
            self.lens.center_y - r * sin * self.lens.magnify_y,
        ))
    }
}
