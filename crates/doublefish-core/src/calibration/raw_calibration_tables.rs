//! Port of src/DoubleFish.Core/Calibration/RawCalibrationTables.cs.
//!
//! Compiled with the `color` feature only: the tables are built with `Color/MonotoneCurve`.
//! The C# `Lazy<RawCalibrationTables>` statics are `OnceLock`s here, so every `for_*` function
//! returns the same `&'static` instance each time, as the C# does.

use std::borrow::Cow;
use std::sync::OnceLock;

use super::raw_camera_profile::RawCameraProfile;
use super::Result;
use crate::color::hq_sharpness;
use crate::color::monotone_curve::MonotoneCurve;
use crate::support::cmath;

const CAMERA_CODE_COUNT: usize = 4096;
const LINEAR_CODE_COUNT: usize = 16384;
const BLACK: i32 = 512;
const LINEAR_14_BLACK: i32 = 1024;
const GAIN_UNIT: i32 = 1024;
const COMPANDED_FIT_START: usize = 896;
// A neutral ramp follows the integer linear response through code 904.
const R5C_RENDERING_LINEAR_TOE_END: usize = 904;
const SENSOR_INVERSE_LOG_SLOPE: f64 = 2951.15;
const SENSOR_INVERSE_LOG_SHIFT: f64 = -12250.21;
const SENSOR_INVERSE_LOG_TOE: f64 = 458.45;
// Joint fit of the rounded HQ working response in both directions.
const WORKING_LOG_SLOPE: f64 = 2951.19715;
const WORKING_LOG_SHIFT: f64 = -12250.66091;
const WORKING_LOG_TOE: f64 = 458.41169;
const WORKING_TOE_END: usize = 832;

/// Generated sensor and high-quality working-code responses.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct RawCalibrationTables {
    forward: Vec<u16>,
    inverse: Vec<u16>,
    hq_encode: Vec<u16>,
    hq_bayer_working: Vec<u16>,
    hq_working_to_linear: Vec<u16>,
    hq_sharpening_threshold: Vec<u16>,
    uses_r5c_detail_calibration: bool,
}

impl RawCalibrationTables {
    pub(crate) fn new(
        forward: Vec<u16>,
        inverse: Vec<u16>,
        hq_encode: Vec<u16>,
        hq_decode: Vec<u16>,
        hq_sharpening_threshold: Vec<u16>,
    ) -> RawCalibrationTables {
        let hq_bayer: Vec<u16> = forward.iter().map(|&linear| hq_encode[usize::from(linear)]).collect();
        RawCalibrationTables {
            forward,
            inverse,
            hq_encode,
            hq_bayer_working: hq_bayer,
            hq_working_to_linear: hq_decode,
            hq_sharpening_threshold,
            uses_r5c_detail_calibration: false,
        }
    }

    /// Stored code to 14-bit camera-linear code, with black at 512.
    pub(crate) fn forward(&self) -> &[u16] {
        &self.forward
    }

    /// 14-bit camera-linear code to the sensor's uncompressed code.
    pub(crate) fn inverse(&self) -> &[u16] {
        &self.inverse
    }

    /// The sensor code mapped to the baseline HQ demosaicer's 14-bit working code.
    pub(crate) fn hq_bayer_working(&self) -> &[u16] {
        &self.hq_bayer_working
    }

    pub(crate) fn hq_linear_to_working(&self) -> &[u16] {
        &self.hq_encode
    }

    /// The baseline HQ working code mapped back to a camera-linear value.
    pub(crate) fn hq_working_to_linear(&self) -> &[u16] {
        &self.hq_working_to_linear
    }

    /// The HQ detail filter's response to its eleven-bit brightness coordinates, paired by two.
    pub(crate) fn hq_sharpening_threshold(&self) -> &[u16] {
        &self.hq_sharpening_threshold
    }

    pub(crate) fn uses_r5c_detail_calibration(&self) -> bool {
        self.uses_r5c_detail_calibration
    }

    /// Applies the original fixed-point Bayer gain before encoding a working code.
    pub(crate) fn get_hq_bayer_working(&self, gain_1024: i32) -> Result<Cow<'_, [u16]>> {
        self.get_hq_bayer_map(gain_1024, true)
    }

    pub(crate) fn get_hq_bayer_linear(&self, gain_1024: i32) -> Result<Cow<'_, [u16]>> {
        self.get_hq_bayer_map(gain_1024, false)
    }

    fn get_hq_bayer_map(&self, gain_1024: i32, encode_working: bool) -> Result<Cow<'_, [u16]>> {
        crate::api::Error::throw_if_negative(gain_1024, "gain1024")?;
        if gain_1024 == GAIN_UNIT {
            return Ok(Cow::Borrowed(if encode_working { &self.hq_bayer_working } else { &self.forward }));
        }

        let result = self
            .forward
            .iter()
            .map(|&forward| {
                let adjusted = ((i64::from(i32::from(forward) - BLACK) * i64::from(gain_1024)) >> 10) + i64::from(BLACK);
                let linear = adjusted.clamp(0, LINEAR_CODE_COUNT as i64 - 1) as usize;
                if encode_working {
                    self.hq_encode[linear]
                } else {
                    linear as u16
                }
            })
            .collect();
        Ok(Cow::Owned(result))
    }

    /// The C# default of `use_calibrated_hq` is false.
    pub(crate) fn for_camera(camera: Option<&RawCameraProfile>, bit_depth: i32, use_calibrated_hq: bool) -> Option<&'static RawCalibrationTables> {
        let camera = camera?;
        match (camera.bit_depth, bit_depth) {
            (12, 12) if use_calibrated_hq && camera.has_calibrated_hq_companded_response() => Some(calibrated_companded_12()),
            (12, 12) => Some(r5c()),
            (14, 14) if camera.round_to_nominal_bayer => Some(if use_calibrated_hq { calibrated_nominal_12_in_14() } else { nominal_12_in_14() }),
            (14, 14) if camera.has_calibrated_hq_bayer() => Some(calibrated_linear_14()),
            (14, 14) => Some(linear_14()),
            _ => None,
        }
    }

    pub(crate) fn round_to_nominal_code(code: i32) -> u16 {
        ((code + 2) & !3).min(LINEAR_CODE_COUNT as i32 - 4) as u16
    }

    pub(crate) fn for_r5c_detail() -> &'static RawCalibrationTables {
        static TABLES: OnceLock<RawCalibrationTables> = OnceLock::new();
        TABLES.get_or_init(|| create_r5c_detail(calibrated_companded_12(), create_r5c_detail_threshold()))
    }

    pub(crate) fn for_r5c_rendering_detail() -> &'static RawCalibrationTables {
        static TABLES: OnceLock<RawCalibrationTables> = OnceLock::new();
        TABLES.get_or_init(|| create_r5c_detail(Self::for_r5c_rendering_response(), create_r5c_rendering_detail_threshold()))
    }

    pub(crate) fn for_r5c_measured_response() -> &'static RawCalibrationTables {
        static TABLES: OnceLock<RawCalibrationTables> = OnceLock::new();
        TABLES.get_or_init(create_r5c_measured_response)
    }

    pub(crate) fn for_r5c_rendering_response() -> &'static RawCalibrationTables {
        static TABLES: OnceLock<RawCalibrationTables> = OnceLock::new();
        TABLES.get_or_init(create_r5c_rendering_response)
    }

    pub(crate) fn for_r5c_stabilization_with_rendering_forward() -> &'static RawCalibrationTables {
        static TABLES: OnceLock<RawCalibrationTables> = OnceLock::new();
        TABLES.get_or_init(create_r5c_stabilization_with_rendering_forward)
    }

    pub(crate) fn r5c_click_response(full_frame: bool) -> &'static [u16] {
        if full_frame {
            Self::for_r5c_rendering_response().forward()
        } else {
            Self::for_r5c_measured_response().forward()
        }
    }
}

fn r5c() -> &'static RawCalibrationTables {
    static TABLES: OnceLock<RawCalibrationTables> = OnceLock::new();
    TABLES.get_or_init(create_r5c)
}

fn calibrated_companded_12() -> &'static RawCalibrationTables {
    static TABLES: OnceLock<RawCalibrationTables> = OnceLock::new();
    TABLES.get_or_init(create_calibrated_companded_12_response)
}

fn linear_14() -> &'static RawCalibrationTables {
    static TABLES: OnceLock<RawCalibrationTables> = OnceLock::new();
    TABLES.get_or_init(|| create_linear_14(false, false))
}

fn calibrated_linear_14() -> &'static RawCalibrationTables {
    static TABLES: OnceLock<RawCalibrationTables> = OnceLock::new();
    TABLES.get_or_init(|| create_linear_14(false, true))
}

fn nominal_12_in_14() -> &'static RawCalibrationTables {
    static TABLES: OnceLock<RawCalibrationTables> = OnceLock::new();
    TABLES.get_or_init(|| create_linear_14(true, false))
}

fn calibrated_nominal_12_in_14() -> &'static RawCalibrationTables {
    static TABLES: OnceLock<RawCalibrationTables> = OnceLock::new();
    TABLES.get_or_init(|| create_linear_14(true, true))
}

fn create_r5c_stabilization_with_rendering_forward() -> RawCalibrationTables {
    // The verified 8K analysis recipe uses the full-quality rendering forward response.
    let measured = RawCalibrationTables::for_r5c_measured_response();
    RawCalibrationTables::new(
        RawCalibrationTables::for_r5c_rendering_response().forward.clone(),
        measured.inverse.clone(),
        measured.hq_encode.clone(),
        measured.hq_working_to_linear.clone(),
        measured.hq_sharpening_threshold.clone(),
    )
}

/// The C# `CreateCalibratedCompanded12()` without arguments.
fn create_calibrated_companded_12_response() -> RawCalibrationTables {
    // Fit of the logarithmic sensor response measured on alternating step-chart codes.
    #[rustfmt::skip]
    let coefficients = [
        7.513897353334052, 2.174928396665382, -0.011117846307939319, -0.004727036854770224,
        0.004329336621289091, -0.0011623869351006717, 0.0002372012327542861, -3.931686930687038e-05,
    ];
    create_calibrated_companded_12(464.0, &coefficients, COMPANDED_FIT_START, None)
}

fn create_r5c_measured_response() -> RawCalibrationTables {
    // Fit constrained by the rounding intervals of alternating sensor codes.
    #[rustfmt::skip]
    let coefficients = [
        7.521665184826637, 2.1636771322758612, -0.005938600115098176, -0.0064075720385912156,
        0.004721537154169724, -0.001209529957280933, 0.00022345800932414869, -2.330338125915657e-05,
    ];
    create_calibrated_companded_12(SENSOR_INVERSE_LOG_TOE, &coefficients, COMPANDED_FIT_START, None)
}

fn create_r5c_rendering_response() -> RawCalibrationTables {
    // Intersect the rounding intervals observed on neutral tiles at several
    // fixed Bayer gains, then fit a smooth response in logarithmic light.
    #[rustfmt::skip]
    let coefficients = [
        7.5216664186507725, 2.1636731566171474, -0.005933644455439214, -0.006419803645208202,
        0.004738637220474086, -0.001223781119038698, 0.0002306786159257318, -2.5502457345523727e-05,
    ];
    create_calibrated_companded_12(SENSOR_INVERSE_LOG_TOE, &coefficients, R5C_RENDERING_LINEAR_TOE_END, Some(create_r5c_rendering_inverse()))
}

/// The C# defaults are `linearToeEnd = CompandedFitStart` and `inverse = null`.
fn create_calibrated_companded_12(pedestal: f64, coefficients: &[f64], linear_toe_end: usize, inverse: Option<Vec<u16>>) -> RawCalibrationTables {
    const SATURATION: usize = 4076;
    const MIDDLE: f64 = (COMPANDED_FIT_START + SATURATION) as f64 / 2.0;
    const HALF_WIDTH: f64 = (SATURATION - COMPANDED_FIT_START) as f64 / 2.0;
    let mut forward = vec![0_u16; CAMERA_CODE_COUNT];
    for (code, value) in forward.iter_mut().enumerate().take(linear_toe_end + 1) {
        *value = (448 + (code + 2) / 4) as u16;
    }
    for (code, value) in forward.iter_mut().enumerate().take(SATURATION).skip(linear_toe_end + 1) {
        let x = (code as f64 - MIDDLE) / HALF_WIDTH;
        *value = round(pedestal + cmath::exp(evaluate_chebyshev(x, coefficients)));
    }
    forward[SATURATION..].fill((LINEAR_CODE_COUNT - 1) as u16);

    let (encode, decode) = create_working_response(WORKING_LOG_SLOPE, WORKING_LOG_SHIFT, WORKING_LOG_TOE);
    let fallback = r5c();
    RawCalibrationTables::new(
        forward,
        inverse.unwrap_or_else(|| fallback.inverse.clone()),
        encode,
        decode,
        fallback.hq_sharpening_threshold.clone(),
    )
}

fn create_r5c_rendering_inverse() -> Vec<u16> {
    // Quick optics returns to the 12-bit mosaic by removing two low bits after rounding.
    // Its compander shares the HQ logarithm but starts it at a lower linear code.
    const LINEAR_TOE_END: usize = 674;
    let mut inverse = vec![0_u16; LINEAR_CODE_COUNT];
    for (code, value) in inverse.iter_mut().enumerate().take(LINEAR_TOE_END + 1) {
        *value = (16 * (code as i32 - 448).max(0)) as u16;
    }
    for (code, value) in inverse.iter_mut().enumerate().skip(LINEAR_TOE_END + 1) {
        *value = round(WORKING_LOG_SLOPE * cmath::ln(code as f64 - WORKING_LOG_TOE) + WORKING_LOG_SHIFT);
    }
    inverse
}

fn create_r5c_detail(response: &RawCalibrationTables, threshold: Vec<u16>) -> RawCalibrationTables {
    RawCalibrationTables {
        uses_r5c_detail_calibration: true,
        ..RawCalibrationTables::new(
            response.forward.clone(),
            response.inverse.clone(),
            response.hq_encode.clone(),
            response.hq_working_to_linear.clone(),
            threshold,
        )
    }
}

fn create_r5c_detail_threshold() -> Vec<u16> {
    // Independent fit to measured sharpening thresholds, trained on alternating levels.
    #[rustfmt::skip]
    let coefficients = [
        68.47403907612862, 66.1079973424338, 0.07585012164097611, -0.874784824712282,
        -0.26718930999267265, -0.5527645025864047, 0.2849927367427804, 0.19926938028671776,
        -0.029563786782658478, -0.08479626164117814, 0.026842085865530513,
    ];
    const SCALE: f64 = 112.0;
    let mut threshold = vec![0_u16; hq_sharpness::THRESHOLD_SAMPLES];
    let extent = cmath::ln(1.0 + (threshold.len() - 1) as f64 / SCALE);
    for (i, value) in threshold.iter_mut().enumerate() {
        let x = 2.0 * cmath::ln(1.0 + i as f64 / SCALE) / extent - 1.0;
        *value = round(evaluate_chebyshev(x, &coefficients)).clamp(4, 134);
    }

    threshold
}

fn create_r5c_rendering_detail_threshold() -> Vec<u16> {
    // Fit a cubic spline to the integer activation intervals measured on generated
    // edge tiles. The curve is uniform in logarithmic luma and clamped at both ends.
    #[rustfmt::skip]
    let controls = [
        3.8156007262730354, 4.861452316094029, 9.155318346517154, 15.655261098074469,
        23.7313746234018, 32.50569239819252, 41.81174281979351, 51.21880448674261,
        60.52243574448449, 69.74754746099465, 80.10066569111645, 91.46588034145329,
        103.1991143914607, 114.30501443126424, 124.24939561871972, 130.25838296455674,
        133.5000028490452_f64,
    ];
    const DEGREE: usize = 3;
    const SCALE: f64 = 64.0;
    let intervals = (controls.len() - DEGREE) as i32;
    let mut threshold = vec![0_u16; hq_sharpness::THRESHOLD_SAMPLES];
    let extent = cmath::ln(1.0 + (threshold.len() - 1) as f64 / SCALE);
    let mut values = [0.0_f64; DEGREE + 1];
    for (i, result) in threshold.iter_mut().enumerate() {
        let position = f64::from(intervals) * cmath::ln(1.0 + i as f64 / SCALE) / extent;
        let interval = (position as i32).min(intervals - 1);
        values.copy_from_slice(&controls[interval as usize..interval as usize + DEGREE + 1]);
        for pass in 1..=DEGREE as i32 {
            for control in (pass..=DEGREE as i32).rev() {
                let left = f64::from((interval + control - DEGREE as i32).max(0));
                let right = f64::from(intervals.min(interval + control - pass + 1));
                let weight = (position - left) / (right - left);
                let control = control as usize;
                values[control] = values[control - 1] * (1.0 - weight) + values[control] * weight;
            }
        }
        *result = round(values[DEGREE]);
    }
    threshold
}

fn evaluate_chebyshev(x: f64, coefficients: &[f64]) -> f64 {
    let (mut previous, mut current) = (1.0, x);
    let mut value = coefficients[0] + x * coefficients[1];
    for coefficient in &coefficients[2..] {
        (previous, current) = (current, 2.0 * x * current - previous);
        value += coefficient * current;
    }
    value
}

/// The C# default of `refined_working` is false.
fn create_linear_14(round_to_nominal: bool, refined_working: bool) -> RawCalibrationTables {
    let mut forward = vec![0_u16; LINEAR_CODE_COUNT];
    let mut inverse = vec![0_u16; LINEAR_CODE_COUNT];
    for code in 0..LINEAR_CODE_COUNT as i32 {
        let raw = if round_to_nominal { i32::from(RawCalibrationTables::round_to_nominal_code(code)) } else { code };
        forward[code as usize] = (raw - LINEAR_14_BLACK + BLACK).max(0) as u16;
        inverse[code as usize] = (LINEAR_CODE_COUNT as i32 - 1).min(code + LINEAR_14_BLACK - BLACK) as u16;
    }

    let companded = r5c();
    let (encode, decode) = if refined_working {
        create_working_response(WORKING_LOG_SLOPE, WORKING_LOG_SHIFT, WORKING_LOG_TOE)
    } else {
        (companded.hq_encode.clone(), companded.hq_working_to_linear.clone())
    };
    RawCalibrationTables::new(forward, inverse, encode, decode, companded.hq_sharpening_threshold.clone())
}

fn create_r5c() -> RawCalibrationTables {
    // Measured response at sparse code intervals, documented in reference note 07.
    // Interpolation in logarithmic light follows the exponential part of the sensor curve.
    #[rustfmt::skip]
    let points: [(f64, f64); 27] = [
        (896.0, 672.0), (1024.0, 710.0), (1152.0, 757.0), (1280.0, 813.0), (1408.0, 880.0),
        (1536.0, 962.0), (1664.0, 1059.0), (1792.0, 1175.0), (1920.0, 1314.0), (2048.0, 1480.0),
        (2176.0, 1678.0), (2304.0, 1913.0), (2432.0, 2192.0), (2560.0, 2524.0), (2688.0, 2919.0),
        (2816.0, 3386.0), (2944.0, 3941.0), (3072.0, 4599.0), (3200.0, 5379.0), (3328.0, 6303.0),
        (3456.0, 7400.0), (3584.0, 8700.0), (3712.0, 10243.0), (3840.0, 12075.0), (3968.0, 14250.0),
        (4040.0, 15648.0), (4075.0, 16379.0),
    ];
    const PEDESTAL: f64 = 400.0;
    let sensor = MonotoneCurve::new(points.iter().map(|&(code, linear)| (code, cmath::ln(linear - PEDESTAL))).collect());
    let mut forward = vec![0_u16; CAMERA_CODE_COUNT];
    for (code, value) in forward.iter_mut().enumerate() {
        let linear = match code {
            0..=896 => 448.0 + code as f64 / 4.0,
            897..=4075 => PEDESTAL + cmath::exp(sensor.evaluate(code as f64)),
            _ => (LINEAR_CODE_COUNT - 1) as f64,
        };
        *value = round(linear);
    }

    let mut inverse = vec![0_u16; LINEAR_CODE_COUNT];
    let inverse_toe = MonotoneCurve::new(vec![(652.0, 3264.0), (672.0, 3584.0), (676.0, 3634.0), (710.0, 4063.0), (739.0, 4385.0)]);
    for (code, value) in inverse.iter_mut().enumerate() {
        *value = round(match code {
            0..=672 => f64::from(((code as i32 - 448) * 16).max(0)),
            673..=709 => inverse_toe.evaluate(code as f64),
            _ => SENSOR_INVERSE_LOG_SLOPE * cmath::ln(code as f64 - SENSOR_INVERSE_LOG_TOE) + SENSOR_INVERSE_LOG_SHIFT,
        });
    }

    let threshold_curve = MonotoneCurve::new(vec![
        (0.0, 4.0),
        (16.0, 10.0),
        (64.0, 28.0),
        (128.0, 46.0),
        (256.0, 70.0),
        (512.0, 102.0),
        (768.0, 121.0),
        (1023.0, 134.0),
    ]);
    let threshold: Vec<u16> = (0..hq_sharpness::THRESHOLD_SAMPLES).map(|i| round(threshold_curve.evaluate(i as f64))).collect();

    let (encode, decode) = create_working_response(SENSOR_INVERSE_LOG_SLOPE, SENSOR_INVERSE_LOG_SHIFT, SENSOR_INVERSE_LOG_TOE);
    RawCalibrationTables::new(forward, inverse, encode, decode, threshold)
}

/// Returns (encode, decode).
fn create_working_response(slope: f64, shift: f64, toe: f64) -> (Vec<u16>, Vec<u16>) {
    let mut encode = vec![0_u16; LINEAR_CODE_COUNT];
    let mut decode = vec![0_u16; LINEAR_CODE_COUNT];
    for code in 0..LINEAR_CODE_COUNT {
        encode[code] = round(if code <= WORKING_TOE_END {
            f64::from((8 * code as i32 - 1426).max(0))
        } else {
            slope * cmath::ln(code as f64 - toe) + shift
        });
        // Integer transitions on the decoding toe are two work codes later
        // than rounding the analytical inverse of the encoder.
        decode[code] = if code < 5194 { ((code + 1428) >> 3) as u16 } else { round(toe + cmath::exp((code as f64 - shift) / slope)) };
    }

    (encode, decode)
}

/// `(ushort)Math.Floor(value + 0.5)`: .NET converts to a 32-bit integer and keeps the low 16 bits.
fn round(value: f64) -> u16 {
    (value + 0.5).floor() as i32 as u16
}
