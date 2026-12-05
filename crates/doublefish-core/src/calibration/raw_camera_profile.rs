//! Port of src/DoubleFish.Core/Calibration/RawCameraProfile.cs.

use std::path::Path;

use super::clip_thumbnail_reader;
use super::tiff_reader::TiffReader;
use super::Result;
#[cfg(feature = "color")]
use crate::color::raw_color_development::RawWhiteBalanceGains;
#[cfg(feature = "color")]
use crate::color::raw_exposure;
#[cfg(feature = "color")]
use crate::color::raw_white_balance::LinearSensorTint;
use crate::CancellationToken;

/// The C# default of the two Kelvin offsets of a `LinearSensorTint`.
#[cfg(feature = "color")]
const NO_KELVIN_LOG_OFFSET: (f64, f64) = (0.0, 0.0);

const MATRIX_SIDE: usize = 3;

/// A row-major 3 x 3 colour matrix.
pub(crate) type CameraMatrix = [f64; MATRIX_SIDE * MATRIX_SIDE];

/// Opening-time camera colour calibration selected by the clip's maker notes.
///
/// The C# class has reference identity and keeps one shared instance per linear-sensor camera;
/// here it is a plain value (two profiles of the same camera compare equal).
#[derive(Clone, Debug, PartialEq)]
pub struct RawCameraProfile {
    pub(crate) camera_to_cinema_gamut: CameraMatrix,
    pub(crate) high_quality_camera_to_cinema_gamut: Option<CameraMatrix>,
    pub(crate) bit_depth: i32,
    pub is_eos_r5c: bool,
    pub(crate) round_to_nominal_bayer: bool,
    pub(crate) white_balance_relative_to_shot: bool,
    pub(crate) preserve_recorded_range_overflow: bool,
    pub(crate) supports_calibrated_hq_exposure_adjustments: bool,
    pub(crate) add_hq_cpu_black_before_truncation: bool,
    pub(crate) use_fused_hq_cuda_matrix: bool,
    /// Compiled with the `color` feature only: the type is `RawWhiteBalance.LinearSensorTint` (Color).
    #[cfg(feature = "color")]
    pub(crate) white_balance_tint: LinearSensorTint,
    high_quality_bayer_base_gain: Option<f64>,
}

impl RawCameraProfile {
    /// The C# private constructor: the matrix, and every other property at its default.
    pub(super) fn new(matrix: CameraMatrix) -> RawCameraProfile {
        RawCameraProfile {
            camera_to_cinema_gamut: matrix,
            high_quality_camera_to_cinema_gamut: None,
            bit_depth: 12,
            is_eos_r5c: false,
            round_to_nominal_bayer: false,
            white_balance_relative_to_shot: false,
            preserve_recorded_range_overflow: false,
            supports_calibrated_hq_exposure_adjustments: false,
            add_hq_cpu_black_before_truncation: false,
            use_fused_hq_cuda_matrix: false,
            #[cfg(feature = "color")]
            white_balance_tint: LinearSensorTint::default(),
            high_quality_bayer_base_gain: None,
        }
    }

    pub(crate) fn has_calibrated_hq_bayer(&self) -> bool {
        self.bit_depth == 14 && self.high_quality_camera_to_cinema_gamut.is_some()
    }

    pub(crate) fn has_calibrated_hq_companded_response(&self) -> bool {
        self.bit_depth == 12 && self.high_quality_camera_to_cinema_gamut.is_some()
    }

    pub(crate) fn get_high_quality_camera_matrix(&self, use_calibrated_hq: bool) -> &CameraMatrix {
        let high_quality = if use_calibrated_hq || self.high_quality_bayer_base_gain.is_some() {
            self.high_quality_camera_to_cinema_gamut.as_ref()
        } else {
            None
        };
        high_quality.unwrap_or(&self.camera_to_cinema_gamut)
    }

    /// The C# defaults: `high_quality` false, `recorded_range_tenths_percent` null.
    ///
    /// Compiled with the `color` feature only: `RawWhiteBalanceGains` and `RawExposure` are in Color.
    #[cfg(feature = "color")]
    pub(crate) fn get_bayer_white_balance(
        &self,
        requested: RawWhiteBalanceGains,
        as_shot: RawWhiteBalanceGains,
        high_quality: bool,
        recorded_range_tenths_percent: Option<i32>,
    ) -> RawWhiteBalanceGains {
        if let (true, Some(base_gain)) = (high_quality, self.high_quality_bayer_base_gain) {
            let range_scale = f64::max(
                1.0,
                f64::from(recorded_range_tenths_percent.unwrap_or(0)) / f64::from(raw_exposure::LAST_RANGE_TENTHS_PERCENT),
            );
            let gain = base_gain * range_scale;
            return RawWhiteBalanceGains::new(
                gain * requested.red / as_shot.red,
                gain * requested.green / as_shot.green,
                gain * requested.blue / as_shot.blue,
            );
        }

        if self.white_balance_relative_to_shot {
            RawWhiteBalanceGains::new(requested.red / as_shot.red, requested.green / as_shot.green, requested.blue / as_shot.blue)
        } else {
            requested
        }
    }

    pub(crate) fn try_read(path: &Path, cancellation_token: &CancellationToken) -> Result<Option<RawCameraProfile>> {
        // FileShare.ReadWrite in the C#: std opens with full sharing on Windows by default.
        let mut input = std::fs::File::open(path)?;
        let boxes = clip_thumbnail_reader::try_read_exif_directory_boxes(&mut input, cancellation_token)?;
        Ok(boxes.and_then(|boxes| RawCameraProfile::from_maker_note(&boxes.maker_note_directory_tiff)))
    }

    pub fn from_maker_note(tiff: &[u8]) -> Option<RawCameraProfile> {
        let reader = TiffReader::try_create(tiff)?;
        let entries = reader.try_read_directory(reader.first_directory_offset())?;
        let model = *entries.get(&CAMERA_MODEL_ID)?;
        let model_id = match reader.read_u32_values(model, 1)?.as_slice() {
            [model_id] => *model_id,
            _ => return None,
        };

        match model_id {
            R5_MARK_II => return Some(r5_mark_ii_linear_profile()),
            R5 => return Some(r5_linear_profile()),
            R6_V => return Some(r6_v_linear_profile()),
            R6_MARK_III => return Some(r6_mark_iii_linear_profile()),
            _ => {}
        }

        let cinema_gamut = match model_id {
            R5C => &R5C_TO_CINEMA_GAMUT,
            C400 | C80 => &C400_AND_C80_TO_CINEMA_GAMUT,
            C50 => &C50_TO_CINEMA_GAMUT,
            _ => return None,
        };
        let trim_words: u32 = if model_id == C50 { 46 } else { 14 };
        let matrix = *entries.get(&CRX_COLOR_ADJUST)?;
        if matrix.r#type != UNSIGNED_SHORT_TIFF_TYPE || matrix.count != trim_words {
            return None;
        }
        let data = reader.read_u32_values(matrix, trim_words as usize)?;

        let mut trim = [0.0_f32; MATRIX_SIDE * MATRIX_SIDE];
        for (i, value) in trim.iter_mut().enumerate() {
            // `unchecked((short)data[i])`: the low 16 bits as a signed number.
            *value = TRIM_SCALE * f32::from(data[i] as i16);
        }

        let high_quality = match model_id {
            C400 | C80 => Some(&R5C_TO_CINEMA_GAMUT),
            C50 => Some(&C50_HIGH_QUALITY_TO_CINEMA_GAMUT),
            _ => None,
        };
        Some(RawCameraProfile {
            is_eos_r5c: model_id == R5C,
            high_quality_camera_to_cinema_gamut: high_quality.map(|matrix| apply_body_trim(matrix, &trim)),
            use_fused_hq_cuda_matrix: high_quality.is_some(),
            ..RawCameraProfile::new(apply_body_trim(cinema_gamut, &trim))
        })
    }
}

type SingleMatrix = [f32; MATRIX_SIDE * MATRIX_SIDE];

const CAMERA_MODEL_ID: u16 = 0x0010;
const R5C: u32 = 0x4000_0218;
const C400: u32 = 0x4000_0224;
const C80: u32 = 0x4000_0226;
const C50: u32 = 0x4000_0227;
const R5: u32 = 0x8000_0421;
const R5_MARK_II: u32 = 0x8000_0496;
const R6_V: u32 = 0x8000_0517;
const R6_MARK_III: u32 = 0x8000_0518;
const CRX_COLOR_ADJUST: u16 = 0x4034;
const UNSIGNED_SHORT_TIFF_TYPE: u16 = 3;
const TRIM_SCALE: f32 = 1.0 / 2048.0;

#[rustfmt::skip]
const R5C_TO_CINEMA_GAMUT: SingleMatrix = [
    0.986328, -0.157710, 0.171387,
    0.038086, 0.953613, 0.007813,
    0.045410, -0.023440, 0.978027,
];

// The legacy profiles are also used for Quick and detail or lens corrections.
#[rustfmt::skip]
const C400_AND_C80_TO_CINEMA_GAMUT: SingleMatrix = [
    0.984468, -0.155412, 0.171372,
    0.038969, 0.954274, 0.008900,
    0.045564, -0.020299, 0.975942,
];

#[rustfmt::skip]
const C50_TO_CINEMA_GAMUT: SingleMatrix = [
    0.970556, -0.143843, 0.174035,
    0.042225, 0.953939, 0.005866,
    0.056752, -0.010021, 0.954662,
];

#[rustfmt::skip]
const C50_HIGH_QUALITY_TO_CINEMA_GAMUT: SingleMatrix = [
    1987.0 / 2048.0, -298.0 / 2048.0, 359.0 / 2048.0,
    85.0 / 2048.0, 1953.0 / 2048.0, 10.0 / 2048.0,
    113.0 / 2048.0, -25.0 / 2048.0, 1960.0 / 2048.0,
];

// The Quick profile folds the measured CFA gains into the colour matrix.
#[rustfmt::skip]
fn r5_mark_ii_linear_profile() -> RawCameraProfile {
    RawCameraProfile {
        bit_depth: 14,
        // Full-quality development clips each adjusted photosite before interpolation.
        // The measured camera-linear matrix has coefficients in steps of 1/2048.
        high_quality_camera_to_cinema_gamut: Some([
            1999.0 / 2048.0, -285.0 / 2048.0, 335.0 / 2048.0,
            90.0 / 2048.0, 1896.0 / 2048.0, 62.0 / 2048.0,
            116.0 / 2048.0, -104.0 / 2048.0, 2035.0 / 2048.0,
        ]),
        high_quality_bayer_base_gain: Some(1.4282),
        #[cfg(feature = "color")]
        white_balance_tint: LinearSensorTint::new(
            (0.2450092, -0.08820616, 0.05382934, -0.01375692),
            (0.35632157, 0.10663058, -0.0624307, 0.01481787),
            (0.22749305, -0.17633319, 0.01958866, -0.00422698),
            (0.37935937, 0.20432578, -0.02397254, 0.00594997),
            NO_KELVIN_LOG_OFFSET,
            NO_KELVIN_LOG_OFFSET,
        ),
        ..RawCameraProfile::new([
            0.8439575, -0.2519362, 0.2263481,
            0.0384157, 1.6927312, 0.0420829,
            0.0495322, -0.0901104, 1.3727709,
        ])
    }
}

#[rustfmt::skip]
fn r5_linear_profile() -> RawCameraProfile {
    RawCameraProfile {
        bit_depth: 14,
        round_to_nominal_bayer: true,
        use_fused_hq_cuda_matrix: true,
        high_quality_camera_to_cinema_gamut: Some([
            1.071635008, -0.204103768, 0.132468805,
            0.041004330, 1.006817698, -0.047822125,
            0.072520688, -0.131938219, 1.059417367,
        ]),
        #[cfg(feature = "color")]
        white_balance_tint: LinearSensorTint::new(
            (0.2338097, -0.07394349, 0.06924554, -0.01716166),
            (0.34311495, 0.08944525, -0.08280892, 0.01978912),
            (0.20965505, -0.1788579, 0.02073978, -0.00486742),
            (0.37047446, 0.21015885, -0.02281965, 0.00563963),
            NO_KELVIN_LOG_OFFSET,
            NO_KELVIN_LOG_OFFSET,
        ),
        ..RawCameraProfile::new([
            1.07009215, -0.20205665, 0.13238890,
            0.04145526, 1.00690149, -0.04745908,
            0.07307893, -0.12992623, 1.05673527,
        ])
    }
}

#[rustfmt::skip]
fn r6_mark_iii_linear_profile() -> RawCameraProfile {
    RawCameraProfile {
        bit_depth: 14,
        supports_calibrated_hq_exposure_adjustments: true,
        add_hq_cpu_black_before_truncation: true,
        use_fused_hq_cuda_matrix: true,
        high_quality_camera_to_cinema_gamut: Some([
            1832.0 / 2048.0, -150.0 / 2048.0, 365.0 / 2048.0,
            50.0 / 2048.0, 1946.0 / 2048.0, 52.0 / 2048.0,
            91.0 / 2048.0, -74.0 / 2048.0, 2032.0 / 2048.0,
        ]),
        #[cfg(feature = "color")]
        white_balance_tint: LinearSensorTint::new(
            (0.20972468, -0.10084284, 0.05428873, -0.01401300),
            (0.31669695, 0.12820151, -0.06596700, 0.01578997),
            (0.19865514, -0.13931238, 0.02768633, -0.00573499),
            (0.33011361, 0.16356144, -0.03523894, 0.00881514),
            NO_KELVIN_LOG_OFFSET,
            NO_KELVIN_LOG_OFFSET,
        ),
        ..RawCameraProfile::new([
            0.86656966, -0.13067267, 0.16970861,
            0.02357851, 1.73592503, 0.02383171,
            0.04264766, -0.06255518, 0.94883816,
        ])
    }
}

// Quick and the full-quality fallback fold photosite gain into the colour matrix.
#[rustfmt::skip]
fn r6_v_linear_profile() -> RawCameraProfile {
    RawCameraProfile {
        bit_depth: 14,
        white_balance_relative_to_shot: true,
        preserve_recorded_range_overflow: true,
        supports_calibrated_hq_exposure_adjustments: true,
        add_hq_cpu_black_before_truncation: true,
        use_fused_hq_cuda_matrix: true,
        // The measured DCI and Open Gate camera-linear coefficients use steps of 1/2048.
        high_quality_camera_to_cinema_gamut: Some([
            1856.0 / 2048.0, -150.0 / 2048.0, 342.0 / 2048.0,
            56.0 / 2048.0, 1957.0 / 2048.0, 36.0 / 2048.0,
            86.0 / 2048.0, -35.0 / 2048.0, 1996.0 / 2048.0,
        ]),
        #[cfg(feature = "color")]
        white_balance_tint: LinearSensorTint::new(
            (0.21469642, -0.11134222, 0.05170662, -0.01270194),
            (0.32914550, 0.14252263, -0.06288908, 0.01215826),
            (0.19843714, -0.14019466, 0.02557328, -0.00592064),
            (0.34461534, 0.17241481, -0.03076577, 0.00740584),
            (0.00331359, 0.00752477),
            (0.03530282, -0.01325841),
        ),
        ..RawCameraProfile::new([
            1.29294994, -0.10163440, 0.23859881,
            0.04014836, 1.36472199, 0.02550294,
            0.06082860, -0.02137683, 1.38853066,
        ])
    }
}

fn apply_body_trim(cinema_gamut: &SingleMatrix, trim: &SingleMatrix) -> CameraMatrix {
    // The developer forms model x body trim and keeps the result in single precision.
    let mut output = [0.0_f64; MATRIX_SIDE * MATRIX_SIDE];
    for row in 0..MATRIX_SIDE {
        for column in 0..MATRIX_SIDE {
            let first = row * MATRIX_SIDE;
            let value: f32 = cinema_gamut[first] * trim[column]
                + cinema_gamut[first + 1] * trim[column + MATRIX_SIDE]
                + cinema_gamut[first + 2] * trim[column + 2 * MATRIX_SIDE];
            output[first + column] = f64::from(value);
        }
    }

    output
}
