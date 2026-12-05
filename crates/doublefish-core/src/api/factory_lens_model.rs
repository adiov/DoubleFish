//! Port of src/DoubleFish.Core/Api/FactoryLensModel.cs.

use super::{
    CalibrationSource, DistortionCoefficients, Error, EyeCalibration, FactoryEyeModel, Rotation, SourcePixel, ViewerEye,
};
use crate::calibration::{camera_attitude, factory_eye_rotation};
use crate::projection::view_direction::{angles, ViewDirection};
use crate::support::{cmath, dotnet_math};

/// Optical geometry for a particular clip. It maps each viewing direction to a source pixel.
/// Obtain a model from `ClipCalibration.ReadAsync` or from the dual lens designs in
/// `FactoryLensDefaults`.
///
/// **The lens model**, for a ray that makes the angle theta with the lens axis and lies in the
/// direction phi around it (phi = 0 to the right, 90 degrees = up):
///
/// ```text
/// t      = theta / 90 degrees                              (normalised angle)
/// radius = Radius90Pixels x t x D(t)                       (D: see DistortionCoefficients)
/// x      = CenterXPixels + radius x cos(phi) x MagnifyHorizontal
/// y      = CenterYPixels - radius x sin(phi) x MagnifyVertical     (y grows downwards)
/// ```
///
/// Before that, the direction is turned by the eye's factory rotation
/// (`FactoryEyeModel::yaw_degrees` and so on). All pixel positions are frame coordinates,
/// measured in pixels from the top-left corner of the frame, exactly like `EyeCircle` (see
/// [`FactoryEyeModel`]).
///
/// **Left and right.** `left_eye` and `right_eye` here are named by the *viewer's eye*.
/// `ConversionSettings::left_eye` and `right_eye` are named by the *half of the frame*. On these
/// lenses the two are opposite. Do not copy one to the other by name: use
/// `CalibratedSettings.Create`, or [`Self::eye_in_left_half_of_frame`] /
/// [`Self::eye_in_right_half_of_frame`].
///
/// The model belongs to one frame size (`frame_width_pixels` x `frame_height_pixels`); use
/// [`Self::scale_to`] for a proxy or another size of the same picture.
///
/// The fields marked "internal in the C#" are public (and hidden from the documentation) only so
/// that a value can be built with `FactoryLensModel { .., ..Default::default() }` outside this crate.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct FactoryLensModel {
    /// Lens name as the camera wrote it (or the built-in name for [`CalibrationSource::LensDefault`]).
    pub lens_name: String,

    /// Whether one optical model serves a single source circle.
    pub is_single_fisheye: bool,

    /// Full field of view the lens is specified for, in degrees (for example 140: rays up to 70
    /// degrees off axis). The image is valid inside this field; the nominal image circle is the
    /// circle at half this angle.
    pub fov_degrees: f64,

    /// The six percent coefficients of the distortion polynomial, shared by both eyes.
    pub distortion_percent_coefficients: DistortionCoefficients,

    /// Optics of the lens that serves the viewer's left eye (wherever it is in the frame).
    pub left_eye: FactoryEyeModel,

    /// Optics of the lens that serves the viewer's right eye.
    pub right_eye: FactoryEyeModel,

    /// True when the left eye's image circle is in the right half of the source frame (the usual
    /// layout of these lenses, whose optical paths cross). Equals `ConversionSettings::swap_eyes`
    /// for this clip.
    pub left_eye_is_right_half_of_frame: bool,

    /// Width of the sensor area that the frame covers, in millimetres. With `frame_width_pixels` it gives the pixel pitch.
    pub sensor_width_millimetres: f64,

    /// Height of the sensor area that the frame covers, in millimetres.
    pub sensor_height_millimetres: f64,

    // Design centres on the sensor, before the per-unit offsets. Canon's
    // clip sidecar replaces those offsets and uses these centres as its origin.
    /// Internal in the C# (x, y).
    #[doc(hidden)]
    pub left_design_centre_nanometres: Option<(i32, i32)>,

    /// Internal in the C# (x, y).
    #[doc(hidden)]
    pub right_design_centre_nanometres: Option<(i32, i32)>,

    /// Internal in the C#.
    #[doc(hidden)]
    pub has_reference_parallax_correction: bool,

    /// Internal in the C#.
    #[doc(hidden)]
    pub is_eos_r5c: bool,

    // Direction shear from the per-unit lens data, used by auto parallax scoring.
    /// Internal in the C# (x, y).
    #[doc(hidden)]
    pub left_calibration_shift_nanometres: (i32, i32),

    /// Internal in the C# (x, y).
    #[doc(hidden)]
    pub right_calibration_shift_nanometres: (i32, i32),

    /// Distance between the two lens axes, in millimetres (about 60 for the fisheye lenses). Informational; the projection does not use it.
    pub baseline_millimetres: f64,

    /// Roll of the camera body when the clip was recorded, in degrees, as the camera reported
    /// it, brought into the range -180 (exclusive) to 180. One value per clip. `None` when the
    /// clip does not carry it. Use `GetAutoHorizon` rather than interpreting the sign yourself.
    pub camera_roll_degrees: Option<f64>,

    /// Tilt (nose up/down) of the camera body when the clip was recorded, in degrees, as the
    /// camera reported it. `None` when the clip does not carry it. Use `GetAutoHorizon` rather
    /// than interpreting the sign yourself.
    pub camera_tilt_degrees: Option<f64>,

    /// Where the numbers came from.
    pub source: CalibrationSource,

    /// Width of the source frame, in pixels, that the pixel values of this model refer to.
    pub frame_width_pixels: i32,

    /// Height of the source frame, in pixels, that the pixel values of this model refer to.
    pub frame_height_pixels: i32,
}

/// The field angle at which `FactoryEyeModel::radius_90_pixels` is defined.
const QUARTER_TURN_DEGREES: f64 = 90.0;

/// Step, in degrees of field angle, at which the lens curve is sampled when fitting an ideal fisheye to it.
const FIT_SAMPLE_STEP_DEGREES: f64 = 0.1;

/// `scale_to` accepts a new frame whose height differs from the exactly proportional height by at
/// most this much: the one pixel that rounding a proxy's size to whole (or even) pixels can cost.
/// Anything more is a crop or padding, not the same picture.
const SCALED_HEIGHT_TOLERANCE_PIXELS: f64 = 1.0;

impl FactoryLensModel {
    /// What to add to a continuous pixel index (whole number = pixel centre, the form in which a
    /// resampler looks pixels up) to get a frame coordinate measured from the top-left corner of
    /// the frame (used by this model, `EyeCircle` and `EyeCalibration`, where the first pixel's
    /// centre is at 0.5). Subtract it from a [`SourcePixel`] before sampling; nothing in this
    /// model adds or removes it.
    pub const PIXEL_INDEX_TO_FRAME_COORDINATE_OFFSET_PIXELS: f64 = 0.5;

    /// The lens model is evaluated up to this many degrees beyond the nominal field of view (in
    /// total, so half of it on each side); further out the field angle is held at that limit.
    /// The polynomial is only meaningful near the field the lens was designed for.
    pub const FIELD_ANGLE_CLAMP_MARGIN_DEGREES: f64 = 8.0;

    /// True when the camera reported a roll of more than 90 degrees either way, i.e. it was
    /// mounted upside down. For the supported R5 C equirectangular view, use
    /// `ConversionSettings.WithAutoHorizon(MediaInfo, bool, bool)`.
    pub fn camera_is_upside_down(&self) -> bool {
        self.camera_roll_degrees.is_some_and(|roll| roll > QUARTER_TURN_DEGREES || roll <= -QUARTER_TURN_DEGREES)
    }

    /// The viewer's eye whose image circle is in the **left half** of the source frame, i.e. the
    /// eye that `ConversionSettings::left_eye` describes for this clip.
    pub fn eye_in_left_half_of_frame(&self) -> ViewerEye {
        if self.left_eye_is_right_half_of_frame { ViewerEye::Right } else { ViewerEye::Left }
    }

    /// The viewer's eye whose image circle is in the **right half** of the source frame, i.e. the
    /// eye that `ConversionSettings::right_eye` describes for this clip.
    pub fn eye_in_right_half_of_frame(&self) -> ViewerEye {
        if self.left_eye_is_right_half_of_frame { ViewerEye::Left } else { ViewerEye::Right }
    }

    /// The optics of the given eye.
    pub fn get_eye(&self, eye: ViewerEye) -> &FactoryEyeModel {
        match eye {
            ViewerEye::Left => &self.left_eye,
            ViewerEye::Right => &self.right_eye,
        }
    }

    /// Distance from the optical centre, in source pixels, at which the lens images a ray
    /// `field_angle_degrees` off axis, before the per-unit magnification:
    /// `Radius90Pixels x t x D(t)` with t = angle / 90. The angle is not clamped.
    pub fn image_radius_pixels(&self, eye: ViewerEye, field_angle_degrees: f64) -> f64 {
        let normalised_field_angle = field_angle_degrees / QUARTER_TURN_DEGREES;
        self.get_eye(eye).radius_90_pixels
            * normalised_field_angle
            * self.distortion_percent_coefficients.distortion_factor(normalised_field_angle)
    }

    /// The source pixel that shows a given direction of the **rig** for one eye: the eye's
    /// factory rotation is applied, then the lens model.
    ///
    /// The direction is given the way an equirectangular VR180 picture is laid out, so with no
    /// horizon correction these are exactly the angles of an output pixel: longitude 0, latitude
    /// 0 is straight ahead. `longitude_degrees` is the angle to the right of straight ahead
    /// (negative = left), `latitude_degrees` the angle above the horizon (negative = below).
    pub fn project_to_source(&self, eye: ViewerEye, longitude_degrees: f64, latitude_degrees: f64) -> SourcePixel {
        let eye_model = self.get_eye(eye);
        let rig_direction = ViewDirection::from_longitude_latitude(longitude_degrees, latitude_degrees);
        let lens_direction = factory_eye_rotation::to_matrix(eye_model).apply(rig_direction);
        self.project_lens_direction_to_source(eye, lens_direction.right, lens_direction.up, lens_direction.forward)
    }

    /// The source pixel that shows a direction given in the **lens's own frame** (no rotation is
    /// applied): the lens model alone. For callers that combine the eye rotation with their own
    /// rotations beforehand. The vector need not have length 1: `right` is its component towards
    /// the right of the lens axis, `up` towards the sky, `forward` along the lens axis into the scene.
    pub fn project_lens_direction_to_source(&self, eye: ViewerEye, right: f64, up: f64, forward: f64) -> SourcePixel {
        let eye_model = self.get_eye(eye);

        let length = ((right * right) + (up * up) + (forward * forward)).sqrt();
        // The C# test is `!(length > 0.0) || !double.IsFinite(length)`.
        if length.is_nan() || length <= 0.0 || length.is_infinite() {
            return SourcePixel::new(f64::NAN, f64::NAN, f64::NAN);
        }

        // theta: angle from the lens axis. phi: direction around the axis.
        let field_angle_degrees = angles::to_degrees(cmath::acos(dotnet_math::clamp(forward / length, -1.0, 1.0)));
        let around_axis_radians = cmath::atan2(up, right);

        let clamped_field_angle_degrees = dotnet_math::min(field_angle_degrees, self.max_modelled_field_angle_degrees());
        let radius_pixels = self.image_radius_pixels(eye, clamped_field_angle_degrees);

        let x = eye_model.center_x_pixels + (radius_pixels * cmath::cos(around_axis_radians) * eye_model.magnify_horizontal);
        let y = eye_model.center_y_pixels - (radius_pixels * cmath::sin(around_axis_radians) * eye_model.magnify_vertical);
        SourcePixel::new(x, y, field_angle_degrees)
    }

    /// The inverse of [`Self::project_to_source`]: the rig direction (longitude, latitude in
    /// degrees: to the right of straight ahead, above the horizon) that a source pixel shows for
    /// one eye. `x_pixels` and `y_pixels` are frame coordinates: pixels from the frame's left and
    /// top edges (the centre of pixel index i is i + 0.5).
    ///
    /// `None` when the pixel lies outside the part of the image the model covers (further from
    /// the centre than the field of view plus [`Self::FIELD_ANGLE_CLAMP_MARGIN_DEGREES`]).
    pub fn try_unproject_from_source(&self, eye: ViewerEye, x_pixels: f64, y_pixels: f64) -> Option<(f64, f64)> {
        let eye_model = self.get_eye(eye);

        // Undo centre and magnification: back to the plane where the image is round.
        let offset_right = (x_pixels - eye_model.center_x_pixels) / eye_model.magnify_horizontal;
        let offset_up = -(y_pixels - eye_model.center_y_pixels) / eye_model.magnify_vertical;
        let radius_pixels = ((offset_right * offset_right) + (offset_up * offset_up)).sqrt();
        if !radius_pixels.is_finite() {
            return None;
        }

        let field_angle_degrees = self.try_find_field_angle_degrees(eye, radius_pixels)?;

        let around_axis_radians = cmath::atan2(offset_up, offset_right);
        let field_angle_radians = angles::to_radians(field_angle_degrees);
        let lens_direction = ViewDirection::new(
            cmath::sin(field_angle_radians) * cmath::cos(around_axis_radians),
            cmath::sin(field_angle_radians) * cmath::sin(around_axis_radians),
            cmath::cos(field_angle_radians),
        );

        let rig_direction = factory_eye_rotation::to_matrix(eye_model).inverse().apply(lens_direction);
        Some((rig_direction.longitude_degrees(), rig_direction.latitude_degrees()))
    }

    /// True when a position lies on the source frame, i.e. a pixel exists there: from 0 to the
    /// frame width and from 0 to the frame height, edges included.
    pub fn is_inside_frame(&self, pixel: SourcePixel) -> bool {
        pixel.x_pixels >= 0.0
            && pixel.y_pixels >= 0.0
            && pixel.x_pixels <= f64::from(self.frame_width_pixels)
            && pixel.y_pixels <= f64::from(self.frame_height_pixels)
    }

    /// The ideal equidistant fisheye that comes closest to this eye's real lens, in the form the
    /// existing fast (FFmpeg) path takes.
    ///
    /// Centre: the factory optical centre, unchanged (both use frame coordinates from the
    /// top-left corner). Field of view: `fov_degrees`. Radius: chosen so that the largest
    /// difference in image radius between the ideal fisheye and the real lens (distortion and
    /// mean magnification included), anywhere from the centre to the edge of the field, is as
    /// small as possible. Angles: the eye's factory yaw, pitch and roll.
    ///
    /// What is lost: the real radial law (a few source pixels of smooth radial error remain,
    /// about 4.9 px on the RF-S 3.9mm at 3840 wide) and the small difference between horizontal
    /// and vertical magnification.
    ///
    /// **Where the result belongs.** `eye` is the viewer's eye, but
    /// `ConversionSettings::left_eye` and `right_eye` are halves of the frame. Assign
    /// `equivalent_ideal_fisheye(eye_in_left_half_of_frame())` to `ConversionSettings::left_eye`
    /// and `equivalent_ideal_fisheye(eye_in_right_half_of_frame())` to `right_eye`, with
    /// `swap_eyes` = `left_eye_is_right_half_of_frame`; `CalibratedSettings.Create` does exactly that.
    pub fn equivalent_ideal_fisheye(&self, eye: ViewerEye) -> EyeCalibration {
        let eye_model = self.get_eye(eye);
        let pixels_per_degree = self.fit_equidistant_pixels_per_degree(eye);
        let half_fov_degrees = self.fov_degrees / 2.0;

        EyeCalibration {
            center_x_pixels: eye_model.center_x_pixels,
            center_y_pixels: eye_model.center_y_pixels,
            radius_pixels: pixels_per_degree * half_fov_degrees,
            fov_degrees: self.fov_degrees,
            yaw_degrees: eye_model.yaw_degrees,
            pitch_degrees: eye_model.pitch_degrees,
            roll_degrees: eye_model.roll_degrees,
        }
    }

    /// The same model for the same picture at another pixel size, for example a half-size proxy.
    /// Frame coordinates count from the frame's corner, so positions and the radius are simply
    /// multiplied by the size ratio (a point of the picture stays the same point of the picture);
    /// sensor size, angles and distortion do not change.
    ///
    /// The new frame must be the whole picture resized. Its height may differ from the exactly
    /// proportional height by at most one pixel (measured in the smaller of the two frames),
    /// which covers sizes rounded to whole or even pixels, such as 854 x 480 for a 16:9 picture.
    /// In that case the picture is taken to be stretched to the new size and the slight stretch
    /// is folded into `FactoryEyeModel::magnify_vertical`, so the model stays exact. A frame that
    /// was cropped or padded (for example 1920 x 1088 holding a 1080-line picture) is refused:
    /// this method cannot know where the picture sits in it.
    ///
    /// Fails with [`Error::Argument`] when the new size has a different shape, so it is not the
    /// same picture resized, and with [`Error::ArgumentOutOfRange`] for a size below 1.
    pub fn scale_to(&self, frame_width_pixels: i32, frame_height_pixels: i32) -> Result<FactoryLensModel, Error> {
        Error::throw_if_less_than(frame_width_pixels, 1, "frameWidthPixels")?;
        Error::throw_if_less_than(frame_height_pixels, 1, "frameHeightPixels")?;
        if frame_width_pixels == self.frame_width_pixels && frame_height_pixels == self.frame_height_pixels {
            return Ok(self.clone());
        }

        let scale_x = f64::from(frame_width_pixels) / f64::from(self.frame_width_pixels);
        let scale_y = f64::from(frame_height_pixels) / f64::from(self.frame_height_pixels);

        // How far the new height is from "same shape", in pixels of whichever frame is smaller.
        let height_mismatch_pixels = (f64::from(frame_height_pixels) - (f64::from(self.frame_height_pixels) * scale_x)).abs()
            / dotnet_math::max(1.0, scale_x);
        if height_mismatch_pixels > SCALED_HEIGHT_TOLERANCE_PIXELS {
            return Err(Error::argument(
                format!(
                    "A lens model for a {} x {} frame cannot be scaled to {frame_width_pixels} x {frame_height_pixels}: the frame has a different shape (cropped or padded pictures are not supported).",
                    self.frame_width_pixels, self.frame_height_pixels
                ),
                "frameHeightPixels",
            ));
        }

        Ok(FactoryLensModel {
            left_eye: scale_eye(&self.left_eye, scale_x, scale_y),
            right_eye: scale_eye(&self.right_eye, scale_x, scale_y),
            frame_width_pixels,
            frame_height_pixels,
            ..self.clone()
        })
    }

    /// The horizon correction that levels the picture using the camera attitude recorded with
    /// the clip, ready to assign to `ConversionSettings::horizon`. It is the shortest turn that
    /// brings the camera's "up" back to vertical, so it never pans.
    ///
    /// Returns `None` when the clip carries no attitude, or when the camera was upside down
    /// ([`Self::camera_is_upside_down`]). The supported inverted view also needs eye selection,
    /// which is handled by `ConversionSettings::with_auto_horizon_for`. The signs of roll and tilt
    /// have each been checked against a Canon export.
    ///
    /// `level_tilt`: use the recorded tilt; when false the tilt is taken as zero. `level_roll`:
    /// use the recorded roll; when false the roll is taken as zero. (Both default to true in the C#.)
    pub fn get_auto_horizon(&self, level_tilt: bool, level_roll: bool) -> Option<Rotation> {
        let (Some(camera_roll_degrees), Some(camera_tilt_degrees)) = (self.camera_roll_degrees, self.camera_tilt_degrees) else {
            return None;
        };
        if self.camera_is_upside_down() {
            return None;
        }

        let roll_degrees = if level_roll { camera_roll_degrees } else { 0.0 };
        let tilt_degrees = if level_tilt { camera_tilt_degrees } else { 0.0 };
        Some(camera_attitude::levelling_rotation(roll_degrees, tilt_degrees))
    }

    /// Half of the widest field the model is evaluated for; beyond it the field angle is held.
    fn max_modelled_field_angle_degrees(&self) -> f64 {
        (self.fov_degrees + Self::FIELD_ANGLE_CLAMP_MARGIN_DEGREES) / 2.0
    }

    /// Finds the scale (pixels per degree of field angle) of the equidistant fisheye whose
    /// largest radial error against the real lens is smallest.
    ///
    /// For a trial scale s the error at angle a is realRadius(a) - s x a. Raising s lowers every
    /// error, so the best s is the one where the largest positive error equals the largest
    /// negative one; it is found by halving an interval that is known to contain it.
    fn fit_equidistant_pixels_per_degree(&self, eye: ViewerEye) -> f64 {
        let magnification = mean_magnification(self.get_eye(eye));
        let half_fov_degrees = self.fov_degrees / 2.0;
        let sample_count = ((half_fov_degrees / FIT_SAMPLE_STEP_DEGREES).ceil() as i32).max(2);

        let mut angles_degrees = vec![0.0_f64; sample_count as usize];
        let mut radii_pixels = vec![0.0_f64; sample_count as usize];
        let mut lowest_scale = f64::INFINITY;
        let mut highest_scale = f64::NEG_INFINITY;
        for index in 0..sample_count {
            let angle_degrees = half_fov_degrees * f64::from(index + 1) / f64::from(sample_count);
            angles_degrees[index as usize] = angle_degrees;
            radii_pixels[index as usize] = self.image_radius_pixels(eye, angle_degrees) * magnification;

            let scale_through_this_sample = radii_pixels[index as usize] / angle_degrees;
            lowest_scale = dotnet_math::min(lowest_scale, scale_through_this_sample);
            highest_scale = dotnet_math::max(highest_scale, scale_through_this_sample);
        }

        // At lowestScale no error is negative, at highestScale none is positive.
        const HALVING_STEPS: i32 = 60;
        for _ in 0..HALVING_STEPS {
            let trial_scale = (lowest_scale + highest_scale) / 2.0;
            let mut largest_positive_error = 0.0;
            let mut largest_negative_error = 0.0;
            for index in 0..sample_count as usize {
                let error = radii_pixels[index] - (trial_scale * angles_degrees[index]);
                largest_positive_error = dotnet_math::max(largest_positive_error, error);
                largest_negative_error = dotnet_math::min(largest_negative_error, error);
            }

            if largest_positive_error + largest_negative_error > 0.0 {
                lowest_scale = trial_scale;
            } else {
                highest_scale = trial_scale;
            }
        }

        (lowest_scale + highest_scale) / 2.0
    }

    /// Solves `image_radius_pixels(angle) = radius` for the angle by halving, which needs the
    /// radius to grow with the angle (true for every real lens inside its field).
    fn try_find_field_angle_degrees(&self, eye: ViewerEye, radius_pixels: f64) -> Option<f64> {
        let mut low_degrees = 0.0;
        let mut high_degrees = self.max_modelled_field_angle_degrees();
        if radius_pixels > self.image_radius_pixels(eye, high_degrees) {
            return None;
        }

        const HALVING_STEPS: i32 = 60;
        for _ in 0..HALVING_STEPS {
            let middle_degrees = (low_degrees + high_degrees) / 2.0;
            if self.image_radius_pixels(eye, middle_degrees) < radius_pixels {
                low_degrees = middle_degrees;
            } else {
                high_degrees = middle_degrees;
            }
        }

        Some((low_degrees + high_degrees) / 2.0)
    }
}

fn scale_eye(eye: &FactoryEyeModel, scale_x: f64, scale_y: f64) -> FactoryEyeModel {
    // Frame coordinates count from the frame corner, about which the
    // picture scales, so positions are multiplied and nothing else.
    // The radius follows the horizontal scale. If the vertical scale
    // differs by a rounding pixel, y distances from the centre must grow
    // by scaleY while the radius grew by scaleX: the ratio goes into the
    // vertical magnification. For an exactly proportional size the ratio
    // is exactly 1 and the magnification is left untouched.
    FactoryEyeModel {
        center_x_pixels: eye.center_x_pixels * scale_x,
        center_y_pixels: eye.center_y_pixels * scale_y,
        radius_90_pixels: eye.radius_90_pixels * scale_x,
        magnify_vertical: if scale_x == scale_y { eye.magnify_vertical } else { eye.magnify_vertical * (scale_y / scale_x) },
        ..*eye
    }
}

/// Mean of the two magnifications: the single scale an ideal (round) fisheye can have.
fn mean_magnification(eye: &FactoryEyeModel) -> f64 {
    (eye.magnify_horizontal + eye.magnify_vertical) / 2.0
}
