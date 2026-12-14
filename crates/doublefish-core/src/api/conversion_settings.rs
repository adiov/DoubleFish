//! Port of src/DoubleFish.Core/Api/ConversionSettings.cs.

use super::{
    ColorTransform, ColorTransformKind, EyeCalibration, EyeCircles, FactoryEyeModel, FactoryLensModel, LensMaskMode,
    LensPreset, MediaInfo, ProjectionMode, RawDevelopmentSettings, Rotation, SettingsProblem, StabilizationPath,
    TrimRange, ViewerEye,
};
use crate::calibration::camera_attitude::{self, Orientation};
use crate::color::eye_match::EyeMatch;
use crate::support::{dotnet_path, dotnet_text};
use crate::TimeSpan;

/// Everything that decides what the converted picture looks like: where the two image circles
/// are, how they are rotated, the output size, the colour processing and the part of the clip to
/// convert. The same value drives both the preview renderer and the exporter, which is what
/// guarantees that the preview matches the export.
///
/// Encoding choices (codec, bitrate, audio) are not here; they are in `EncoderOptions` because
/// they do not change the preview.
///
/// **Output layout.** Each eye becomes a square half-equirectangular image of
/// `output_eye_size_pixels` by `output_eye_size_pixels` covering 180 by 180 degrees. The two
/// squares are placed side by side, the viewer's left eye on the left, giving a frame of 2W by W.
///
/// `left_eye`, `right_eye` and `output_eye_size_pixels` are `required` in the C#; `Default`
/// leaves them at zero, which `validate` reports.
#[derive(Clone, Debug, PartialEq)]
pub struct ConversionSettings {
    /// Calibration of the image circle found in the **left half of the source frame**. This is
    /// about position in the frame, not about the viewer's eyes: see `swap_eyes`.
    pub left_eye: EyeCalibration,

    /// Calibration of the image circle found in the **right half of the source frame**.
    pub right_eye: EyeCalibration,

    /// True when the source has one fisheye circle described by `left_eye`.
    pub is_single_fisheye: bool,

    /// When true, the circle from the left half of the source frame is shown to the viewer's
    /// **right** eye and the other way round. The default is true because on dual fisheye lenses
    /// of this kind the two optical paths cross inside the lens, so the left half of the frame
    /// holds the right-eye view. When false, the left half goes to the left eye.
    pub swap_eyes: bool,

    /// Rotation applied to both eyes together, after the per-eye offsets in `left_eye` and
    /// `right_eye`. Used to level the horizon and to re-centre the view. Sign convention: see
    /// [`Rotation`].
    pub horizon: Rotation,

    /// Internal in the C#: the recorded orientation of an inverted EOS R5 C clip, set by
    /// [`Self::with_auto_horizon_for`].
    #[doc(hidden)]
    pub recorded_equirectangular_orientation: Option<Orientation>,

    /// Width and height, in pixels, of the square image made for each eye. The output frame is
    /// twice this wide and this high. Must be even and between
    /// [`Self::MIN_OUTPUT_EYE_SIZE_PIXELS`] and [`Self::MAX_OUTPUT_EYE_SIZE_PIXELS`].
    pub output_eye_size_pixels: i32,

    /// Colour processing. Default: none. Fast projection applies it after the geometric remap,
    /// precise projection before it (on the camera's own pixels, so that interpolation and the
    /// lens mask work on the finished colours); preview and export of one mode always agree.
    pub color: ColorTransform,

    /// Optional per-clip RGB gains on the projected viewer's right eye. Independent of the LUT.
    pub eye_match: Option<EyeMatch>,

    /// The settings used to develop a Cinema RAW Light source. `None` uses the default
    /// development settings for CRM and leaves ordinary video alone.
    pub raw_development: Option<RawDevelopmentSettings>,

    /// Per-source-frame rotation from image stabilization. Requires Precise video projection.
    pub stabilization: Option<StabilizationPath>,

    /// The part of the clip to convert. Default: the whole clip.
    pub trim: TrimRange,

    /// The manufacturer's lens model for this clip, or `None` (the default) for "manual
    /// circles": the picture is then described by `left_eye` and `right_eye` alone.
    ///
    /// The model must be for the clip's frame size (`CalibratedSettings.Create` scales it). When
    /// it is set, the other settings mean the following, **identically in both projection
    /// modes**, so nothing is counted twice:
    ///
    /// - **Per-eye angles.** `EyeCalibration::yaw_degrees`, `pitch_degrees` and `roll_degrees`
    ///   are the **complete** rotation of that lens relative to the rig.
    ///   `CalibratedSettings.Create` seeds them with the factory angles; a parallax edit changes
    ///   them. The angles stored in the model are not applied a second time.
    /// - **Horizon.** `horizon` is applied on top, to both eyes.
    /// - **Circle centres.** `EyeCalibration::center_x_pixels` and `center_y_pixels` are where
    ///   the optical centre of that frame half is taken to be. They start at the model's centre,
    ///   so moving a centre by some pixels shifts the model's centre by the same pixels.
    /// - **Radius and field of view.** Used by [`ProjectionMode::Fast`] only (they are the ideal
    ///   fisheye). [`ProjectionMode::Precise`] takes the image scale from the model, so editing
    ///   them there changes nothing and `validate` warns.
    /// - **Eye swap.** `swap_eyes` decides which frame half the viewer's left eye sees, also when
    ///   it disagrees with `FactoryLensModel::left_eye_is_right_half_of_frame`.
    ///
    /// [`Self::get_lens_model_with_edits`] returns the model with all of this folded in.
    pub lens_model: Option<FactoryLensModel>,

    /// Which lens geometry is used. Default [`ProjectionMode::Fast`], the FFmpeg ideal-fisheye
    /// path that needs no lens model. [`ProjectionMode::Precise`] needs `lens_model`.
    pub projection: ProjectionMode,

    /// How the picture ends at the edge of each lens's field of view. Default
    /// [`LensMaskMode::Automatic`]: a sharp edge, built only when the output can see past the lens.
    pub lens_mask: LensMaskMode,
}

impl Default for ConversionSettings {
    fn default() -> Self {
        ConversionSettings {
            left_eye: EyeCalibration::default(),
            right_eye: EyeCalibration::default(),
            is_single_fisheye: false,
            swap_eyes: true,
            horizon: Rotation::NONE,
            recorded_equirectangular_orientation: None,
            output_eye_size_pixels: 0,
            color: ColorTransform::none(),
            eye_match: None,
            raw_development: None,
            stabilization: None,
            trim: TrimRange::WHOLE_CLIP,
            lens_model: None,
            projection: ProjectionMode::Fast,
            lens_mask: LensMaskMode::Automatic,
        }
    }
}

/// In precise projection a circle radius may differ from the lens model's equivalent radius by
/// this many pixels before `validate` warns that the edit has no effect. Far below anything a
/// user would type on purpose, far above rounding noise from saving and loading.
const IGNORED_RADIUS_TOLERANCE_PIXELS: f64 = 0.01;

/// Like [`IGNORED_RADIUS_TOLERANCE_PIXELS`], for the field of view, in degrees.
const IGNORED_FOV_TOLERANCE_DEGREES: f64 = 0.001;

impl ConversionSettings {
    /// Smallest accepted `output_eye_size_pixels`.
    pub const MIN_OUTPUT_EYE_SIZE_PIXELS: i32 = 256;

    /// Largest accepted `output_eye_size_pixels` (a 16384 x 8192 frame).
    pub const MAX_OUTPUT_EYE_SIZE_PIXELS: i32 = 8192;

    /// Largest eye size that [`Self::create_default`] proposes. 4096 gives an 8192 x 4096 frame,
    /// the size commonly quoted as the upper limit of H.265 hardware decoders in current headsets
    /// (not measured by this project: no headset was available for testing). The user may still
    /// choose more.
    pub const MAX_RECOMMENDED_OUTPUT_EYE_SIZE_PIXELS: i32 = 4096;

    /// Output sizes proposed by [`Self::recommend_output_eye_size_pixels`] are multiples of this,
    /// which keeps video encoders efficient (their block sizes divide it).
    pub const OUTPUT_EYE_SIZE_STEP_PIXELS: i32 = 16;

    /// Largest accepted circle radius, and largest accepted distance of a circle centre from the
    /// frame's top-left corner, in pixels. Far beyond any video frame; the limit only keeps
    /// absurd numbers (a typing slip such as 1e12) from reaching the pixel arithmetic.
    pub const MAX_CIRCLE_PIXELS: f64 = 100_000.0;

    /// The feathered lens mask ([`LensMaskMode::Feathered`]) fades over the outermost this many
    /// degrees of the lens's **full** field of view, i.e. over half of it (2 degrees) on each
    /// side of the axis: the picture is complete up to (FOV - 4) / 2 degrees off axis and black
    /// from FOV / 2. The width is the one measured on the camera maker's own exports, so that our
    /// soft edge sits where users expect it.
    pub const LENS_MASK_FEATHER_FOV_DEGREES: f64 = 4.0;

    /// Field name under which `validate` reports a clip whose video FFmpeg cannot decode.
    pub const SOURCE_VIDEO_PROBLEM_FIELD: &'static str = "Source.VideoCodec";

    /// Width of the whole side-by-side output frame: two eye squares.
    pub fn output_width_pixels(&self) -> i32 {
        self.output_eye_size_pixels.wrapping_mul(2)
    }

    /// Height of the output frame: one eye square.
    pub fn output_height_pixels(&self) -> i32 {
        self.output_eye_size_pixels
    }

    /// There is no second eye to correct in a single-fisheye or mono projection.
    /// A balanced pair should keep its usual path, including any direct YUV conversion.
    pub fn projected_eye_match(&self, mono: bool) -> Option<EyeMatch> {
        self.eye_match.filter(|correction| !self.is_single_fisheye && !mono && correction.gains() != [1.0; 3])
    }

    /// Builds starting settings for a clip from a lens preset: the preset's circles scaled to the
    /// clip's frame size, its field of view and eye swap, no rotation, no colour processing, no
    /// trim, and an output size that keeps the source's detail (see
    /// [`Self::recommend_output_eye_size_pixels`]).
    pub fn create_default(source: &MediaInfo, preset: &LensPreset) -> ConversionSettings {
        let circles = preset.to_pixels(source.width, source.height);
        let left_eye = EyeCalibration::from_circle(&circles.left, preset.fov_degrees);
        let right_eye = EyeCalibration::from_circle(&circles.right, preset.fov_degrees);

        ConversionSettings {
            left_eye,
            right_eye,
            is_single_fisheye: preset.is_single_fisheye,
            swap_eyes: preset.swap_eyes,
            output_eye_size_pixels: Self::recommend_output_eye_size_pixels(&left_eye, &right_eye),
            ..ConversionSettings::default()
        }
    }

    /// Proposes an output eye size that neither throws away source detail nor invents any. A
    /// circle of diameter 2R pixels covers FovDegrees; the output square covers 180 degrees, so
    /// the matching size is 2R x 180 / FovDegrees (averaged over both eyes). The result is
    /// rounded to a multiple of [`Self::OUTPUT_EYE_SIZE_STEP_PIXELS`] and limited to between
    /// [`Self::MIN_OUTPUT_EYE_SIZE_PIXELS`] and [`Self::MAX_RECOMMENDED_OUTPUT_EYE_SIZE_PIXELS`].
    ///
    /// This reads only the circles' radius and field of view, which precise projection ignores.
    /// For settings in [`ProjectionMode::Precise`] do not recompute the size after the user edits
    /// a radius or a field of view: keep the size `CalibratedSettings.Create` proposed (it comes
    /// from the lens model's own image scale).
    pub fn recommend_output_eye_size_pixels(left_eye: &EyeCalibration, right_eye: &EyeCalibration) -> i32 {
        const OUTPUT_FOV_DEGREES: f64 = 180.0;
        let left_size = source_pixels_across(left_eye, OUTPUT_FOV_DEGREES);
        let right_size = source_pixels_across(right_eye, OUTPUT_FOV_DEGREES);
        let average_size = (left_size + right_size) / 2.0;

        if average_size.is_nan() || average_size.is_infinite() {
            return Self::MIN_OUTPUT_EYE_SIZE_PIXELS;
        }

        // The C# casts to long unchecked and multiplies unchecked; .NET 9 and later saturate the
        // cast like Rust does.
        let step = f64::from(Self::OUTPUT_EYE_SIZE_STEP_PIXELS);
        let rounded = ((average_size / step).round_ties_even() as i64).wrapping_mul(i64::from(Self::OUTPUT_EYE_SIZE_STEP_PIXELS));
        rounded.clamp(
            i64::from(Self::MIN_OUTPUT_EYE_SIZE_PIXELS),
            i64::from(Self::MAX_RECOMMENDED_OUTPUT_EYE_SIZE_PIXELS),
        ) as i32
    }

    /// Returns a copy with the position and size of both circles replaced, keeping fields of view
    /// and angle offsets. Use it to apply the result of circle detection to settings made from a
    /// lens preset.
    ///
    /// **Not for settings that carry a `lens_model`.** There the radius belongs to the factory
    /// field of view (the model's equivalent ideal fisheye). A detected circle is the edge of the
    /// lit area, which is larger: for the RF-S 3.9mm sample 892 px against 813 px, so fast
    /// projection would magnify the picture by about 10 %, and precise projection ignores the
    /// radius (with a warning from `validate`). The detected centres would also replace the
    /// factory's optical centres, see [`Self::with_circle_centers`].
    pub fn with_circles(&self, circles: &EyeCircles) -> ConversionSettings {
        ConversionSettings {
            left_eye: self.left_eye.with_circle(&circles.left),
            right_eye: self.right_eye.with_circle(&circles.right),
            ..self.clone()
        }
    }

    /// Returns a copy with only the **centres** of both circles replaced, keeping their radii,
    /// fields of view and angle offsets. Use it to apply the result of circle detection for a
    /// lens that lights the sensor beyond its nominal field of view (the RF-S 3.9mm preset is
    /// one, see its notes): the detector finds the edge of the lit area, which is then a good
    /// measure of where the lens sits but not of the radius that belongs to the preset's field of
    /// view.
    ///
    /// With a `lens_model` in the settings the centres are the optical centres of the two lenses
    /// in both projection modes, so this **replaces the factory-measured centres** by the
    /// detected ones (5.9 px apart on the RF-S 3.9mm sample). That is a deliberate manual edit,
    /// not a refinement: the factory values are normally the better ones.
    pub fn with_circle_centers(&self, circles: &EyeCircles) -> ConversionSettings {
        ConversionSettings {
            left_eye: EyeCalibration {
                center_x_pixels: circles.left.center_x_pixels,
                center_y_pixels: circles.left.center_y_pixels,
                ..self.left_eye
            },
            right_eye: EyeCalibration {
                center_x_pixels: circles.right.center_x_pixels,
                center_y_pixels: circles.right.center_y_pixels,
                ..self.right_eye
            },
            ..self.clone()
        }
    }

    /// Returns a copy whose `horizon` levels the picture from the camera attitude recorded with
    /// the clip (`FactoryLensModel::get_auto_horizon` of `lens_model`). The previous horizon is
    /// **replaced**, not added to; the result is an ordinary horizon value that the user may go
    /// on editing. It applies to both eyes and to both projection modes.
    ///
    /// With both switches off the horizon becomes [`Rotation::NONE`]. When there is nothing to
    /// level from (no `lens_model`, a clip without recorded attitude, or a camera that was upside
    /// down) the settings are returned unchanged; ask
    /// `lens_model.and_then(|model| model.get_auto_horizon(true, true)).is_some()` to know
    /// beforehand.
    ///
    /// `level_tilt`: undo the recorded nose-up / nose-down tilt of the camera. `level_roll`: undo
    /// the recorded sideways roll of the camera. (Both default to true in the C#.)
    pub fn with_auto_horizon(&self, level_tilt: bool, level_roll: bool) -> ConversionSettings {
        match self.lens_model.as_ref().and_then(|model| model.get_auto_horizon(level_tilt, level_roll)) {
            None => self.clone(),
            Some(levelling) => {
                ConversionSettings { horizon: levelling, recorded_equirectangular_orientation: None, ..self.clone() }
            }
        }
    }

    /// Levels the recorded axes and applies the recorded equirectangular orientation for
    /// calibrated EOS R5 C clips. (The C# overload `WithAutoHorizon(MediaInfo, bool, bool)`.)
    pub fn with_auto_horizon_for(&self, source: &MediaInfo, level_tilt: bool, level_roll: bool) -> ConversionSettings {
        if self.can_apply_recorded_orientation(Some(source)) {
            self.with_recorded_horizon(Some(source), &Rotation::NONE, level_tilt, level_roll, None)
        } else {
            self.with_auto_horizon(level_tilt, level_roll)
        }
    }

    pub fn can_apply_recorded_orientation(&self, source: Option<&MediaInfo>) -> bool {
        self.projection == ProjectionMode::Precise
            && !self.is_single_fisheye
            && camera_attitude::supports_inverted_r5c(source, self.lens_model.as_ref())
    }

    /// `attitude_source` is `None` by default in the C#: the attitude then comes from `lens_model`.
    pub fn with_recorded_horizon(
        &self,
        source: Option<&MediaInfo>,
        manual: &Rotation,
        level_tilt: bool,
        level_roll: bool,
        attitude_source: Option<&FactoryLensModel>,
    ) -> ConversionSettings {
        let attitude = attitude_source.or(self.lens_model.as_ref());
        if let Some(attitude) = attitude
            .filter(|_| self.can_apply_recorded_orientation(source) && camera_attitude::supports_inverted_r5c(source, attitude))
        {
            return ConversionSettings {
                horizon: *manual,
                recorded_equirectangular_orientation: Some(camera_attitude::resolve_inverted(attitude, level_tilt, level_roll)),
                ..self.clone()
            };
        }

        ConversionSettings {
            horizon: attitude
                .and_then(|attitude| attitude.get_auto_horizon(level_tilt, level_roll))
                .map_or(*manual, |levelling| levelling.compose(manual)),
            recorded_equirectangular_orientation: None,
            ..self.clone()
        }
    }

    /// The lens model that precise projection renders: `lens_model` with the user's edits folded
    /// in, or `None` when no model is set.
    ///
    /// What is folded in, per frame half (see `lens_model`):
    ///
    /// - the optical centre becomes the centre of that half's [`EyeCalibration`] (model centre plus the user's shift);
    /// - the eye's yaw, pitch and roll become those of the [`EyeCalibration`] (the complete per-eye rotation);
    /// - the eyes are named by `swap_eyes`: the result's `left_eye` is the lens the viewer's left
    ///   eye will see, and its `left_eye_is_right_half_of_frame` equals `swap_eyes`.
    ///
    /// Radius and field of view of the [`EyeCalibration`] values are not used: scale, distortion
    /// and field of view stay the model's. `horizon` is not folded in, because it is not a
    /// property of a lens. A renderer finds the source pixel of an output direction d of one
    /// viewer's eye as
    ///
    /// ```text
    /// lensDirection = eyeRotation(yaw, pitch, roll of that eye) x horizonRotation x d
    /// sourcePixel   = model.ProjectLensDirectionToSource(eye, lensDirection)
    /// ```
    ///
    /// which is the order the fast path uses too (per-eye rotation applied to the picture first,
    /// horizon on top).
    pub fn get_lens_model_with_edits(&self) -> Option<FactoryLensModel> {
        let model = self.lens_model.as_ref()?;

        let left_half = apply_edits(model.get_eye(model.eye_in_left_half_of_frame()), &self.left_eye);
        let right_half = if self.is_single_fisheye {
            left_half
        } else {
            apply_edits(model.get_eye(model.eye_in_right_half_of_frame()), &self.right_eye)
        };

        Some(FactoryLensModel {
            left_eye: if self.swap_eyes { right_half } else { left_half },
            right_eye: if self.swap_eyes { left_half } else { right_half },
            left_eye_is_right_half_of_frame: self.swap_eyes,
            ..model.clone()
        })
    }

    /// Checks the settings and returns everything that is wrong with them. An empty list means
    /// the settings are fine. Entries with `ProblemSeverity::Error` make the preview renderer and
    /// the exporter refuse to run; warnings do not.
    ///
    /// The only file access this does is checking that a custom LUT file exists.
    ///
    /// `source` is the clip the settings are for. When given, the circles and the trim range are
    /// also checked against the clip's frame size and length. Pass `None` to check only what can
    /// be judged without a clip.
    ///
    /// The C# also reports enum values that are not defined ("Unknown lens mask mode.", "Unknown
    /// projection mode.", "Unknown built-in colour conversion.", "Unknown kind of colour
    /// processing."); a Rust enum cannot hold such a value.
    pub fn validate(&self, source: Option<&MediaInfo>) -> Vec<SettingsProblem> {
        let mut problems = Vec::new();

        if let Some(source_issue) = get_source_video_issue(source, self.raw_development.as_ref()) {
            problems.push(source_issue);
        }

        validate_eye(
            &mut problems,
            "LeftEye",
            &self.left_eye,
            source,
            if self.is_single_fisheye { None } else { Some(true) },
        );
        if !self.is_single_fisheye {
            validate_eye(&mut problems, "RightEye", &self.right_eye, source, Some(false));
        }

        validate_angles(
            &mut problems,
            "Horizon",
            self.horizon.yaw_degrees,
            self.horizon.pitch_degrees,
            self.horizon.roll_degrees,
        );
        self.validate_projection(&mut problems, source);
        self.validate_output_size(&mut problems);
        self.validate_color(&mut problems);
        self.validate_raw_development(&mut problems, source);
        if self.stabilization.is_some()
            && (self.projection != ProjectionMode::Precise || source.is_some_and(|source| source.is_still_image))
        {
            problems.push(SettingsProblem::error(
                "Stabilization",
                "Image stabilization requires Precise projection of a video clip.",
            ));
        }

        self.validate_trim(&mut problems, source);

        problems
    }

    /// True when [`Self::validate`] reports no errors (warnings are allowed).
    pub fn is_valid(&self, source: Option<&MediaInfo>) -> bool {
        !self.validate(source).iter().any(SettingsProblem::is_error)
    }

    /// A clip can be probed (frame size, frame rate, even its lens calibration) without FFmpeg
    /// being able to decode its pictures: camera RAW recordings such as Cinema RAW Light (.CRM)
    /// are the usual case. The probe then reports no pixel format. Saying so here gives a clear
    /// message before any process is started, instead of FFmpeg's "decoder not found" afterwards.
    pub fn get_source_video_issue(source: Option<&MediaInfo>) -> Option<SettingsProblem> {
        get_source_video_issue(source, None)
    }

    fn validate_raw_development(&self, problems: &mut Vec<SettingsProblem>, source: Option<&MediaInfo>) {
        let is_cinema_raw_source = source.is_some_and(is_cinema_raw);
        if let Some(development) = &self.raw_development {
            problems.extend(development.validate().into_iter().map(|problem| problem.with_field_prefix("RawDevelopment.")));
            if is_cinema_raw_source {
                // Without the `ffmpeg` feature nothing is added here: the C# adds the settings the tool developer cannot apply
                // when the managed developer cannot take the clip.
                #[cfg(feature = "ffmpeg")]
                if let Some(source) = source {
                    if !crate::ffmpeg::cinema_raw_full_development_session::can_consider(source, development) {
                        problems.extend(
                            crate::color::raw_color_development::get_unsupported_settings(
                                development,
                                source.raw_shooting_iso_speed,
                                true,
                            )
                            .into_iter()
                            .map(|problem| problem.with_field_prefix("RawDevelopment.")),
                        );
                    }
                }
            } else if source.is_some() {
                problems.push(SettingsProblem::error("RawDevelopment", "RAW development requires a Cinema RAW Light clip."));
            }
        }

        if is_cinema_raw_source && self.projection != ProjectionMode::Precise {
            problems.push(SettingsProblem::error("Projection", "Cinema RAW Light conversion requires Precise projection."));
        }
    }

    /// Rules for `projection`, `lens_mask` and `lens_model`. Fast projection never looks at the
    /// model's geometry, so the model is only checked for precise projection.
    fn validate_projection(&self, problems: &mut Vec<SettingsProblem>, source: Option<&MediaInfo>) {
        if self.projection != ProjectionMode::Precise {
            return;
        }

        let Some(model) = &self.lens_model else {
            problems.push(SettingsProblem::error(
                "Projection",
                "Precise projection needs the lens's factory calibration, and these settings have none. Use fast projection, or start from the clip's calibration.",
            ));
            return;
        };

        if let Some(source) = source {
            if model.frame_width_pixels != source.width || model.frame_height_pixels != source.height {
                problems.push(SettingsProblem::error(
                    "LensModel",
                    format!(
                        "The lens calibration is for a {} x {} frame, but the clip is {} x {}.",
                        model.frame_width_pixels, model.frame_height_pixels, source.width, source.height
                    ),
                ));
                return;
            }

            validate_source_for_precise_projection(problems, source);
        }

        warn_about_ignored_circle_size(problems, "LeftEye", &self.left_eye, model, model.eye_in_left_half_of_frame());
        if !self.is_single_fisheye {
            warn_about_ignored_circle_size(problems, "RightEye", &self.right_eye, model, model.eye_in_right_half_of_frame());
        }
    }

    fn validate_output_size(&self, problems: &mut Vec<SettingsProblem>) {
        if self.output_eye_size_pixels < Self::MIN_OUTPUT_EYE_SIZE_PIXELS
            || self.output_eye_size_pixels > Self::MAX_OUTPUT_EYE_SIZE_PIXELS
        {
            problems.push(SettingsProblem::error(
                "OutputEyeSizePixels",
                format!(
                    "The output eye size must be between {} and {} pixels.",
                    Self::MIN_OUTPUT_EYE_SIZE_PIXELS,
                    Self::MAX_OUTPUT_EYE_SIZE_PIXELS
                ),
            ));
        } else if self.output_eye_size_pixels % 2 != 0 {
            problems.push(SettingsProblem::error(
                "OutputEyeSizePixels",
                "The output eye size must be an even number of pixels (video encoders need even frame sizes).",
            ));
        }
    }

    fn validate_color(&self, problems: &mut Vec<SettingsProblem>) {
        match self.color.kind {
            ColorTransformKind::None | ColorTransformKind::BuiltIn => {}
            ColorTransformKind::CustomCubeLut => {
                let path = self.color.custom_cube_lut_path.as_deref();
                if dotnet_text::is_null_or_white_space(path) {
                    problems.push(SettingsProblem::error("Color.CustomCubeLutPath", "Choose a .cube LUT file."));
                } else if let Some(path) = path.filter(|path| !dotnet_path::file_exists(path)) {
                    problems.push(SettingsProblem::error(
                        "Color.CustomCubeLutPath",
                        format!("The LUT file was not found: {path}"),
                    ));
                }
            }
        }
    }

    fn validate_trim(&self, problems: &mut Vec<SettingsProblem>, source: Option<&MediaInfo>) {
        if self.trim.r#in.is_some_and(|trim_in| trim_in < TimeSpan::ZERO) {
            problems.push(SettingsProblem::error("Trim.In", "The trim start cannot be negative."));
        }

        if self.trim.out.is_some_and(|trim_out| trim_out <= self.trim.r#in.unwrap_or(TimeSpan::ZERO)) {
            problems.push(SettingsProblem::error("Trim.Out", "The trim end must be later than the trim start."));
        }

        if let (Some(source), Some(start)) = (source.filter(|source| source.duration > TimeSpan::ZERO), self.trim.r#in) {
            if start >= source.duration {
                problems.push(SettingsProblem::error("Trim.In", "The trim start is at or past the end of the clip."));
            }
        }
    }
}

// `CinemaRawFrameSource.IsCinemaRaw` (also reached as `PreviewRenderer.IsCinemaRaw`): true for a
// Cinema RAW Light clip.
#[cfg(feature = "ffmpeg")]
pub(crate) use crate::ffmpeg::cinema_raw_frame_source::is_cinema_raw;

/// True for a Cinema RAW Light clip.
///
/// A copy of `ffmpeg::cinema_raw_frame_source::is_cinema_raw` (`CinemaRawFrameSource.IsCinemaRaw`),
/// used only when this module is built without the `ffmpeg` feature.
#[cfg(not(feature = "ffmpeg"))]
pub(crate) fn is_cinema_raw(source: &MediaInfo) -> bool {
    dotnet_text::equals_ordinal_ignore_case(&source.video_codec, "craw")
        || dotnet_text::equals_ordinal_ignore_case(&source.video_codec, "crx")
        || dotnet_text::equals_ordinal_ignore_case(dotnet_path::get_extension(&source.path), ".crm")
}

/// `CinemaRawFrameSource.IsDecoderAvailable || CinemaRawFullDevelopmentSession.CanConsider(source, settings ?? new RawDevelopmentSettings())`.
///
/// Without the `ffmpeg` feature the first half answers what the C# answers on a machine without
/// a Cinema RAW Light decoder, and the second half what the C# answers for settings the managed
/// developer cannot take.
fn cinema_raw_decoding_is_available(source: &MediaInfo, settings: Option<&RawDevelopmentSettings>) -> bool {
    #[cfg(feature = "ffmpeg")]
    if crate::ffmpeg::cinema_raw_frame_source::is_decoder_available() {
        return true;
    }

    #[cfg(feature = "ffmpeg")]
    {
        let default_settings;
        let settings = match settings {
            Some(settings) => settings,
            None => {
                default_settings = RawDevelopmentSettings::default();
                &default_settings
            }
        };
        crate::ffmpeg::cinema_raw_full_development_session::can_consider(source, settings)
    }
    #[cfg(not(feature = "ffmpeg"))]
    {
        let _ = (source, settings);
        false
    }
}

// `CinemaRawFrameSource.DecoderInstallationHint`.
#[cfg(feature = "ffmpeg")]
use crate::ffmpeg::cinema_raw_frame_source::DECODER_INSTALLATION_HINT;

/// A copy of `ffmpeg::cinema_raw_frame_source::DECODER_INSTALLATION_HINT`
/// (`CinemaRawFrameSource.DecoderInstallationHint`), used only when this module is built without
/// the `ffmpeg` feature.
#[cfg(not(feature = "ffmpeg"))]
const DECODER_INSTALLATION_HINT: &str = "Set DOUBLEFISH_CRM_NATIVE_PATH to the DoubleFish CRM decoder library, or install DNGLab and LibRaw's dcraw_emu and set DOUBLEFISH_DNGLAB_PATH and DOUBLEFISH_DCRAW_EMU_PATH to their executables.";

/// `Remap.RemapSample.MaxSourceSizePixels`.
#[cfg(feature = "remap")]
const REMAP_SAMPLE_MAX_SOURCE_SIZE_PIXELS: i32 = crate::remap::RemapSample::MAX_SOURCE_SIZE_PIXELS;

/// A copy of `remap::RemapSample::MAX_SOURCE_SIZE_PIXELS` (`short.MaxValue`), used only when this
/// module is built without the `remap` feature.
#[cfg(not(feature = "remap"))]
const REMAP_SAMPLE_MAX_SOURCE_SIZE_PIXELS: i32 = i16::MAX as i32;

/// `Array.MaxLength`: the largest buffer .NET can hold.
const DOTNET_ARRAY_MAX_LENGTH: i64 = 0x7FFF_FFC7;

fn get_source_video_issue(source: Option<&MediaInfo>, settings: Option<&RawDevelopmentSettings>) -> Option<SettingsProblem> {
    let source = source?;

    if is_cinema_raw(source) {
        return if cinema_raw_decoding_is_available(source, settings) {
            None
        } else {
            Some(SettingsProblem::error(
                ConversionSettings::SOURCE_VIDEO_PROBLEM_FIELD,
                format!("Cinema RAW Light decoding is unavailable for these settings. {DECODER_INSTALLATION_HINT}"),
            ))
        };
    }

    if !dotnet_text::is_null_or_white_space(Some(&source.pixel_format)) {
        return None;
    }

    Some(SettingsProblem::error(
        ConversionSettings::SOURCE_VIDEO_PROBLEM_FIELD,
        format!(
            "FFmpeg cannot decode the video of this clip (codec \"{}\"). Camera RAW recordings such as Cinema RAW Light (.CRM) must first be developed into an ordinary video file (for example ProRes or H.265) with the camera maker's software; their lens calibration can still be read.",
            source.video_codec
        ),
    ))
}

/// Number of source pixels that span `angle_degrees` through the centre of an eye's circle.
fn source_pixels_across(eye: &EyeCalibration, angle_degrees: f64) -> f64 {
    if eye.fov_degrees > 0.0 { 2.0 * eye.radius_pixels * angle_degrees / eye.fov_degrees } else { f64::NAN }
}

fn validate_eye(
    problems: &mut Vec<SettingsProblem>,
    eye_name: &str,
    eye: &EyeCalibration,
    source: Option<&MediaInfo>,
    expected_in_left_half: Option<bool>,
) {
    let max_circle_pixels = dotnet_text::format_double_custom(ConversionSettings::MAX_CIRCLE_PIXELS, 0);
    let center_is_usable = eye.center_x_pixels.is_finite()
        && eye.center_y_pixels.is_finite()
        && eye.center_x_pixels.abs() <= ConversionSettings::MAX_CIRCLE_PIXELS
        && eye.center_y_pixels.abs() <= ConversionSettings::MAX_CIRCLE_PIXELS;
    if !center_is_usable {
        problems.push(SettingsProblem::error(
            format!("{eye_name}.CenterXPixels"),
            format!("The circle centre must be a number within {max_circle_pixels} pixels of the frame's corner."),
        ));
    }

    if !eye.radius_pixels.is_finite() || eye.radius_pixels <= 0.0 || eye.radius_pixels > ConversionSettings::MAX_CIRCLE_PIXELS {
        problems.push(SettingsProblem::error(
            format!("{eye_name}.RadiusPixels"),
            format!("The circle radius must be greater than zero and at most {max_circle_pixels} pixels."),
        ));
    }

    if !eye.fov_degrees.is_finite() || eye.fov_degrees <= 0.0 || eye.fov_degrees > 360.0 {
        problems.push(SettingsProblem::error(
            format!("{eye_name}.FovDegrees"),
            "The field of view must be greater than 0 and at most 360 degrees.",
        ));
    }

    validate_angles(problems, eye_name, eye.yaw_degrees, eye.pitch_degrees, eye.roll_degrees);

    let Some(source) = source.filter(|_| center_is_usable) else {
        return;
    };

    let center_inside_frame = eye.center_x_pixels >= 0.0
        && eye.center_x_pixels <= f64::from(source.width)
        && eye.center_y_pixels >= 0.0
        && eye.center_y_pixels <= f64::from(source.height);
    if !center_inside_frame {
        problems.push(SettingsProblem::error(
            format!("{eye_name}.CenterXPixels"),
            format!("The circle centre must lie inside the {} x {} source frame.", source.width, source.height),
        ));
        return;
    }

    let frame_middle_x = f64::from(source.width) / 2.0;
    let is_in_left_half = eye.center_x_pixels < frame_middle_x;
    if let Some(left_half) = expected_in_left_half.filter(|left_half| is_in_left_half != *left_half) {
        let expected_half = if left_half { "left" } else { "right" };
        problems.push(SettingsProblem::warning(
            format!("{eye_name}.CenterXPixels"),
            format!("{eye_name} describes the circle in the {expected_half} half of the source frame, but its centre is in the other half."),
        ));
    }
}

fn validate_angles(problems: &mut Vec<SettingsProblem>, owner_name: &str, yaw_degrees: f64, pitch_degrees: f64, roll_degrees: f64) {
    if !yaw_degrees.is_finite() || yaw_degrees.abs() > 180.0 {
        problems.push(SettingsProblem::error(format!("{owner_name}.YawDegrees"), "Yaw must be between -180 and 180 degrees."));
    }

    if !pitch_degrees.is_finite() || pitch_degrees.abs() > 90.0 {
        problems.push(SettingsProblem::error(format!("{owner_name}.PitchDegrees"), "Pitch must be between -90 and 90 degrees."));
    }

    if !roll_degrees.is_finite() || roll_degrees.abs() > 180.0 {
        problems.push(SettingsProblem::error(format!("{owner_name}.RollDegrees"), "Roll must be between -180 and 180 degrees."));
    }
}

/// The factory optics of one frame half with that half's manual edits: centre and angles replaced.
fn apply_edits(factory_eye: &FactoryEyeModel, edited: &EyeCalibration) -> FactoryEyeModel {
    FactoryEyeModel {
        center_x_pixels: edited.center_x_pixels,
        center_y_pixels: edited.center_y_pixels,
        yaw_degrees: edited.yaw_degrees,
        pitch_degrees: edited.pitch_degrees,
        roll_degrees: edited.roll_degrees,
        ..*factory_eye
    }
}

/// What precise projection needs from the clip itself, beyond a lens model. Reported under
/// "Projection", so that the application hears about it before anything is started (and can
/// offer fast projection instead) rather than through an error from the middle of the export.
///
/// - A frame rate: the frames lose their time stamps on the way through the remap engine and are
///   timed again from the rate.
/// - A frame the remap engine can address: at most `RemapSample.MaxSourceSizePixels` pixels on a
///   side, and at most 2 GB as three 16-bit planes (6 bytes per pixel), the largest buffer .NET
///   can hold.
fn validate_source_for_precise_projection(problems: &mut Vec<SettingsProblem>, source: &MediaInfo) {
    if !source.frame_rate.is_valid() {
        problems.push(SettingsProblem::error(
            "Projection",
            "The clip does not state its frame rate, which precise projection needs to time the frames. Use fast projection for this clip.",
        ));
    }

    const BYTES_PER_PIXEL_AS_SIXTEEN_BIT_PLANES: i64 = 6;
    let frame_bytes = i64::from(source.width)
        .wrapping_mul(i64::from(source.height))
        .wrapping_mul(BYTES_PER_PIXEL_AS_SIXTEEN_BIT_PLANES);
    if source.width > REMAP_SAMPLE_MAX_SOURCE_SIZE_PIXELS
        || source.height > REMAP_SAMPLE_MAX_SOURCE_SIZE_PIXELS
        || frame_bytes > DOTNET_ARRAY_MAX_LENGTH
    {
        problems.push(SettingsProblem::error(
            "Projection",
            format!(
                "A {} x {} frame is too large for precise projection (at most {REMAP_SAMPLE_MAX_SOURCE_SIZE_PIXELS} pixels on a side and 2 GB per frame in memory). Use fast projection for this clip.",
                source.width, source.height
            ),
        ));
    }
}

/// Precise projection takes the image scale from the lens model. A radius or field of view that
/// no longer equals the model's equivalent ideal fisheye (the values `CalibratedSettings.Create`
/// filled in) is an edit that will not show, which the user should be told.
fn warn_about_ignored_circle_size(
    problems: &mut Vec<SettingsProblem>,
    eye_name: &str,
    eye: &EyeCalibration,
    model: &FactoryLensModel,
    model_eye: ViewerEye,
) {
    let equivalent = model.equivalent_ideal_fisheye(model_eye);

    if eye.radius_pixels.is_finite() && (eye.radius_pixels - equivalent.radius_pixels).abs() > IGNORED_RADIUS_TOLERANCE_PIXELS {
        problems.push(SettingsProblem::warning(
            format!("{eye_name}.RadiusPixels"),
            format!(
                "Precise projection takes the image size from the lens calibration ({} px); the radius of {} px is ignored.",
                dotnet_text::format_double_custom(equivalent.radius_pixels, 2),
                dotnet_text::format_double_custom(eye.radius_pixels, 2)
            ),
        ));
    }

    if eye.fov_degrees.is_finite() && (eye.fov_degrees - equivalent.fov_degrees).abs() > IGNORED_FOV_TOLERANCE_DEGREES {
        problems.push(SettingsProblem::warning(
            format!("{eye_name}.FovDegrees"),
            format!(
                "Precise projection takes the field of view from the lens calibration ({} degrees); the value {} is ignored.",
                dotnet_text::format_double_custom(equivalent.fov_degrees, 3),
                dotnet_text::format_double_custom(eye.fov_degrees, 3)
            ),
        ));
    }
}
