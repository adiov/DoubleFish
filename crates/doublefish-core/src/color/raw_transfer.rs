//! Port of src/DoubleFish.Core/Color/RawTransfer.cs.
//!
//! The transfer curves of the RAW developer: scene linear light to the 16-bit code values of each
//! output gamma, and the tables built from them.

use std::sync::OnceLock;

use super::numeric::{sign, to_u16};
use super::raw_profile_lut;
use super::{Error, Result};
use crate::api::RawGamma;
use crate::support::{cmath, dotnet_math};

const CANON_LOG2_OFFSET: f64 = 0.035388128;
const CANON_LOG2_SLOPE: f64 = 0.122411586;
const CANON_LOG2_GAIN: f64 = 87.09937546;
const WIDE_DR_SHOULDER_OFFSET: f64 = 0.119326;
pub(crate) const DCI_TOE_EDGE: f64 = 0.022;
const DCI_EXPONENT: f64 = 1.0 / 2.6;
const DCI_HIGHLIGHT_START: f64 = 0.5;
const DCI_HIGHLIGHT_END: f64 = 1.064;
const DCI_SCENE_MAXIMUM: f64 = 400.0;
const DCI_LOG_SCALE: f64 = 0.2;
const HDR_REFERENCE_DIFFUSE_WHITE: f64 = 2.03;
const HDR_NORMALIZED_SCENE_WHITE: f64 = 1.1111111111111112;
const HDR_BT709_EXPOSURE: f64 = 59.5208;
const HDR_BT709_TOE: f64 = 267.84;

/// The C# `static readonly` fields that are computed with `Math.Pow` and `Math.Log` when the
/// class is first used, in the order of the C# initializers.
struct Derived {
    wide_dr_knee: f64,
    wide_dr_shoulder_slope: f64,
    wide_dr_shoulder_intercept: f64,
    wide_dr_log_scale: f64,
    dci_power_offset: f64,
    dci_power_scale: f64,
    dci_toe_slope: f64,
    dci_knee: f64,
    dci_shoulder_last: f64,
    dci_log_shoulder_width: f64,
    dci_highlight_span: f64,
    dci_shoulder_exponent: f64,
    dci_shoulder_scale: f64,
    pq_scene_gain: f64,
    hlg_scene_gain: f64,
}

fn derived() -> &'static Derived {
    static DERIVED: OnceLock<Derived> = OnceLock::new();
    DERIVED.get_or_init(|| {
        let wide_dr_knee = cmath::pow(0.5450409463148317, 2.2222222222222223);
        let wide_dr_shoulder_slope =
            cmath::pow(wide_dr_knee, -0.55) * 0.49455 * (wide_dr_knee - WIDE_DR_SHOULDER_OFFSET);
        let wide_dr_shoulder_intercept =
            0.5 - cmath::ln(wide_dr_knee - WIDE_DR_SHOULDER_OFFSET) * wide_dr_shoulder_slope;
        let wide_dr_log_scale = 255.0 / (1.0 - cmath::pow(10.0, -1.9666666666666666));
        let dci_toe_power = cmath::pow(DCI_TOE_EDGE, DCI_EXPONENT);
        let dci_power_offset =
            (dci_toe_power * DCI_EXPONENT - dci_toe_power) / (1.0 - dci_toe_power + dci_toe_power * DCI_EXPONENT);
        let dci_power_scale = 1.0 - dci_power_offset;
        let dci_toe_slope = cmath::pow(DCI_TOE_EDGE, DCI_EXPONENT - 1.0) * dci_power_scale * DCI_EXPONENT;
        let dci_knee = cmath::pow((DCI_HIGHLIGHT_START - dci_power_offset) / dci_power_scale, 2.6);
        let dci_shoulder_last = cmath::log2(DCI_SCENE_MAXIMUM / DCI_LOG_SCALE);
        let dci_log_shoulder_width = dci_shoulder_last - cmath::log2(dci_knee / DCI_LOG_SCALE);
        let dci_highlight_span = DCI_HIGHLIGHT_END - DCI_HIGHLIGHT_START;
        let dci_shoulder_exponent =
            cmath::pow(dci_knee, DCI_EXPONENT) * dci_power_scale * cmath::ln(2.0) * DCI_EXPONENT
                * dci_log_shoulder_width
                / dci_highlight_span;
        let dci_shoulder_scale = dci_highlight_span / cmath::pow(dci_log_shoulder_width, dci_shoulder_exponent);
        let pq_scene_gain = cmath::pow(
            (cmath::pow(HDR_REFERENCE_DIFFUSE_WHITE, 1.0 / 2.4) + 0.099) / 1.099,
            1.0 / 0.45,
        ) / HDR_BT709_EXPOSURE
            / HDR_NORMALIZED_SCENE_WHITE;
        let hlg_scene_gain = cmath::pow(0.203, 1.0 / 1.2) / HDR_NORMALIZED_SCENE_WHITE;
        Derived {
            wide_dr_knee,
            wide_dr_shoulder_slope,
            wide_dr_shoulder_intercept,
            wide_dr_log_scale,
            dci_power_offset,
            dci_power_scale,
            dci_toe_slope,
            dci_knee,
            dci_shoulder_last,
            dci_log_shoulder_width,
            dci_highlight_span,
            dci_shoulder_exponent,
            dci_shoulder_scale,
            pq_scene_gain,
            hlg_scene_gain,
        }
    })
}

/// The 65536-entry table from 16-bit camera samples to the code values of `gamma`, for the
/// recorded range `range_index` (0..=36, twelfths of a stop).
///
/// # Errors
/// [`Error::ArgumentOutOfRange`] for a range index outside 0..=36 or a gamma that has no
/// Cinema Gamut table.
pub(crate) fn create_cinema_gamut_table(range_index: i32, gamma: RawGamma, use_v2: bool) -> Result<Vec<u16>> {
    if !(0..=36).contains(&range_index) {
        return Err(Error::argument_out_of_range("rangeIndex"));
    }
    if !matches!(
        gamma,
        RawGamma::CanonLog2 | RawGamma::CanonLog3 | RawGamma::Bt709 | RawGamma::WideDr | RawGamma::Dci
    ) {
        return Err(Error::argument_out_of_range("gamma"));
    }

    let gain = camera_linear_gain(range_index);
    let mut table = vec![0_u16; 65536];
    for (index, entry) in table.iter_mut().enumerate() {
        *entry = encode_camera_sample(index as i32, gain, gamma, use_v2);
    }

    Ok(table)
}

/// # Panics
/// For a gamma without a scene transfer (see [`encode_scene`]).
pub(crate) fn get_shadow_clipping_range(range_index: i32, gamma: RawGamma) -> i32 {
    let gain = camera_linear_gain(range_index);
    let mut index = 512;
    while index > 0 && pack_scene_signal(to_signal(camera_sample_to_scene(index, gain), gamma), gamma) != 0 {
        index -= 1;
    }
    512 - index
}

fn camera_linear_gain(range_index: i32) -> f64 {
    2.0 * cmath::pow(2.0, f64::from(range_index) / 12.0)
}

fn camera_sample_to_scene(index: i32, gain: f64) -> f64 {
    (f64::from(index) - 512.0) / 15872.0 * gain
}

fn encode_camera_sample(index: i32, gain: f64, gamma: RawGamma, use_v2: bool) -> u16 {
    encode_scene(camera_sample_to_scene(index, gain), gamma, !use_v2, use_v2)
}

/// `stretch_dci` is false in the C# default.
///
/// # Panics
/// For a gamma other than Canon Log 2, Canon Log 3, BT.709, BT.2020, Wide DR and DCI (the C#
/// throws `ArgumentOutOfRangeException` from the default arm of its switch), and for a scene
/// value that is not a number with Canon Log 2 or BT.709 (`Math.Sign` throws in the C#).
pub(crate) fn encode_scene(scene: f64, gamma: RawGamma, stretch_bt709: bool, stretch_dci: bool) -> u16 {
    let code = pack_scene_signal(to_signal(scene, gamma), gamma);
    if gamma == RawGamma::WideDr
        || (stretch_bt709 && matches!(gamma, RawGamma::Bt709 | RawGamma::Bt2020))
        || (stretch_dci && gamma == RawGamma::Dci)
    {
        raw_profile_lut::expand_video_range(code)
    } else {
        code as u16
    }
}

fn to_signal(scene: f64, gamma: RawGamma) -> f64 {
    match gamma {
        RawGamma::CanonLog2 => {
            CANON_LOG2_OFFSET
                + sign(scene) * CANON_LOG2_SLOPE * cmath::ln(1.0 + CANON_LOG2_GAIN * scene.abs())
        }
        RawGamma::CanonLog3 => encode_log3(scene),
        RawGamma::Bt709 | RawGamma::Bt2020 => encode_bt709(scene),
        RawGamma::WideDr => encode_wide_dr(scene),
        RawGamma::Dci => encode_dci(scene),
        _ => panic!("{}", Error::argument_out_of_range("gamma")),
    }
}

fn pack_scene_signal(signal: f64, gamma: RawGamma) -> i32 {
    let value = if gamma == RawGamma::Dci { 65535.0 * signal } else { 4096.0 + 56064.0 * signal };
    dotnet_math::clamp(value + 0.5, 0.0, 65535.0) as i32
}

fn encode_log3(scene: f64) -> f64 {
    if scene < -0.014 {
        0.07623209 - 0.42889912 * cmath::log10(1.0 - 14.98325 * scene)
    } else if scene < 0.014 {
        2.3069815 * scene + 0.073059361
    } else {
        0.42889912 * cmath::log10(14.98325 * scene + 1.0) + 0.069886632
    }
}

fn encode_bt709(scene: f64) -> f64 {
    if scene.abs() < 0.018 {
        4.5 * scene
    } else {
        sign(scene) * (1.099 * cmath::pow(scene.abs(), 0.45) - 0.099)
    }
}

// The direct Cinema Gamut profile. Wide DR in BT.709 or BT.2020 is a
// different operation: the corresponding 3-D table also changes hue.
pub(crate) fn encode_wide_dr(scene: f64) -> f64 {
    if scene == 0.0 {
        return 0.0;
    }

    let derived = derived();
    let level = scene.abs();
    let logarithmic_code =
        cmath::log10((level * 255.0 + derived.wide_dr_log_scale - 255.0) / derived.wide_dr_log_scale);
    let coordinate = 300.0 * logarithmic_code + 685.0;
    let mut correction = (((((1.585517e-14 * coordinate - 4.235799e-11) * coordinate + 3.904891e-8) * coordinate
        - 0.00001584447)
        * coordinate
        + 0.004399267)
        * coordinate
        - 0.1050862)
        * coordinate
        + 45.0;
    correction = (correction - 64.0) / (219.0 * 4.0);
    let curve = if level < derived.wide_dr_knee {
        encode_bt709(level)
    } else {
        cmath::ln(level - WIDE_DR_SHOULDER_OFFSET) * derived.wide_dr_shoulder_slope + derived.wide_dr_shoulder_intercept
    };
    sign(scene) * (curve + correction) * 0.5
}

fn encode_dci(scene: f64) -> f64 {
    let derived = derived();
    // The mirrored negative branches clamp to zero in 16-bit RGB.
    if scene <= 0.0 {
        return 0.0;
    }
    if scene < DCI_TOE_EDGE {
        return scene * derived.dci_toe_slope;
    }
    if scene < derived.dci_knee {
        return derived.dci_power_scale * cmath::pow(scene, DCI_EXPONENT) + derived.dci_power_offset;
    }
    if scene < DCI_SCENE_MAXIMUM {
        let remaining = derived.dci_shoulder_last - cmath::log2(scene / DCI_LOG_SCALE);
        return DCI_HIGHLIGHT_END - derived.dci_shoulder_scale * cmath::pow(remaining, derived.dci_shoulder_exponent);
    }

    DCI_HIGHLIGHT_END
}

pub(crate) fn encode_signed_dci(scene: f64) -> f64 {
    encode_dci(scene.abs()).copysign(scene)
}

pub(crate) fn decode_signed_dci(signal: f64) -> f64 {
    let derived = derived();
    let magnitude = signal.abs();
    let scene = if magnitude <= 0.0 {
        0.0
    } else if magnitude < DCI_HIGHLIGHT_START && magnitude <= DCI_TOE_EDGE * derived.dci_toe_slope {
        magnitude / derived.dci_toe_slope
    } else if magnitude < DCI_HIGHLIGHT_START {
        cmath::pow((magnitude - derived.dci_power_offset) / derived.dci_power_scale, 2.6)
    } else if magnitude >= DCI_HIGHLIGHT_END {
        DCI_SCENE_MAXIMUM
    } else {
        DCI_SCENE_MAXIMUM
            * cmath::pow(
                2.0,
                -derived.dci_log_shoulder_width
                    * cmath::pow(
                        (DCI_HIGHLIGHT_END - magnitude) / derived.dci_highlight_span,
                        1.0 / derived.dci_shoulder_exponent,
                    ),
            )
    };
    scene.copysign(signal)
}

/// The table that prepares camera Log 2 code values for the PQ or HLG output table.
///
/// # Panics
/// For a gamma other than PQ and HLG (the C# throws `ArgumentOutOfRangeException` from the
/// default arm of its switch).
pub(crate) fn get_hdr_pre_table(gamma: RawGamma) -> &'static [u16] {
    static PQ_PRE_TABLE: OnceLock<Vec<u16>> = OnceLock::new();
    static HLG_PRE_TABLE: OnceLock<Vec<u16>> = OnceLock::new();
    match gamma {
        RawGamma::Pq => PQ_PRE_TABLE.get_or_init(|| build_hdr_pre_table(RawGamma::Pq)),
        RawGamma::Hlg => HLG_PRE_TABLE.get_or_init(|| build_hdr_pre_table(RawGamma::Hlg)),
        _ => panic!("{}", Error::argument_out_of_range("gamma")),
    }
}

fn build_hdr_pre_table(gamma: RawGamma) -> Vec<u16> {
    let mut table = vec![0_u16; 65536];
    for (index, entry) in table.iter_mut().enumerate() {
        let delta = index as f64 / 65535.0 - 0.092864125;
        let scene = sign(delta) * (cmath::pow(10.0, delta.abs() / 0.24136077) - 1.0) / 87.099375;
        let signal = encode_hdr_scene(scene, gamma);
        let white_limit = if gamma == RawGamma::Hlg { 0xeb00 } else { i32::from(u16::MAX) };
        *entry = to_u16(dotnet_math::clamp((signal * 876.0 + 64.0) * 64.0 + 0.5, 0.0, f64::from(white_limit)));
    }

    table
}

/// # Panics
/// For a gamma other than PQ and HLG (the C# throws `ArgumentOutOfRangeException` from the
/// default arm of its switch).
pub(crate) fn encode_hdr_scene(scene: f64, gamma: RawGamma) -> f64 {
    match gamma {
        RawGamma::Pq => encode_pq(scene),
        RawGamma::Hlg => encode_hlg(scene),
        _ => panic!("{}", Error::argument_out_of_range("gamma")),
    }
}

/// # Panics
/// As [`encode_hdr_scene`].
pub(crate) fn encode_hdr_video_code(scene: f64, gamma: RawGamma) -> u16 {
    to_u16(dotnet_math::clamp(4096.0 + 56064.0 * encode_hdr_scene(scene, gamma) + 0.5, 0.0, f64::from(u16::MAX)))
}

/// # Errors
/// [`Error::ArgumentOutOfRange`] for a code outside 0..=65536.
///
/// # Panics
/// As [`encode_hdr_scene`].
pub(crate) fn decode_hdr_video_code(code: i32, gamma: RawGamma) -> Result<f64> {
    if code as u32 > u32::from(u16::MAX) + 1 {
        return Err(Error::argument_out_of_range("code"));
    }
    let signal = f64::from(code - 4096) / 56064.0;
    if signal == 0.0 {
        return Ok(0.0);
    }

    // Invert the same transfer used by the pre-table when preparing the 33 cube nodes.
    let magnitude = signal.abs();
    let mut upper = 1.0;
    while encode_hdr_scene(upper, gamma) < magnitude {
        upper *= 2.0;
    }
    let mut lower = 0.0;
    for _ in 0..40 {
        let middle = (lower + upper) * 0.5;
        if encode_hdr_scene(middle, gamma) < magnitude {
            lower = middle;
        } else {
            upper = middle;
        }
    }

    Ok(((lower + upper) * 0.5).copysign(signal))
}

fn encode_pq(scene: f64) -> f64 {
    let level = (scene * derived().pq_scene_gain).abs();
    let gamma = if level <= 0.0003024 {
        level * HDR_BT709_TOE
    } else {
        1.099 * cmath::pow(level * HDR_BT709_EXPOSURE, 0.45) - 0.099
    };
    let power = cmath::pow(cmath::pow(gamma, 2.4) / 100.0, 0.1593017578125);
    let signal = cmath::pow((0.8359375 + 18.8515625 * power) / (1.0 + 18.6875 * power), 78.84375);
    if scene < 0.0 { -signal } else { signal }
}

fn encode_hlg(scene: f64) -> f64 {
    let level = (scene * derived().hlg_scene_gain).abs();
    let signal = if level < 1.0 / 12.0 {
        (3.0 * level).sqrt()
    } else {
        0.17883277 * cmath::ln(12.0 * level - 0.28466892) + 0.55991073
    };
    if scene < 0.0 { -signal } else { signal }
}
