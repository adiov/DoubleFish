//! Port of src/DoubleFish.Core/Color/RawOutputTransform.cs.
//!
//! Builds the RAW output look from colourimetry, transfer equations and measured tone landmarks.

use std::sync::{LazyLock, OnceLock};

use super::log_curves::{self, LogCurve};
use super::matrix3x3::{Matrix3x3, Vector3};
use super::monotone_curve::MonotoneCurve;
use super::numeric::to_u16;
use super::r5c_gamut_compression::R5CGamutCompression;
use super::rgb_color_space::{Chromaticity, RgbColorSpace};
use super::{r5c_bt709_gamut, r5c_bt709_highlights, r5c_bt709_shadows, r5c_dci_gamut, r5c_output_color, raw_transfer};
use super::{Error, Result};
use crate::api::{RawColorSpace, RawGamma};
use crate::support::cmath;
use crate::support::dotnet_math::{clamp, max, min};

const U16_MAX: f64 = 65535.0;

const DCI_P3: RgbColorSpace = RgbColorSpace {
    name: "DCI-P3",
    red: Chromaticity::new(0.680, 0.320),
    green: Chromaticity::new(0.265, 0.690),
    blue: Chromaticity::new(0.150, 0.060),
    white: Chromaticity::new(0.314, 0.351),
};

static CINEMA_GAMUT_TO_XYZ: LazyLock<Matrix3x3> =
    LazyLock::new(|| RgbColorSpace::CINEMA_GAMUT.create_rgb_to_xyz_matrix());

// The first neutral P3 lattice node has the same negative scene value in both log curves.
// At Cinema Gamut input zero, the measured outputs are Log 2 code 169 and Log 3 code 6171.
static R5C_DCI_LOG_NEGATIVE_LIMIT: LazyLock<f64> =
    LazyLock::new(|| log_curves::decode(LogCurve::CanonLog2, 169.0 / U16_MAX) / 0.9);
static R5C_DCI_LOG_TOE_END: LazyLock<f64> = LazyLock::new(|| log_curves::decode(LogCurve::CanonLog2, 5.0 / 32.0) / 0.9);
static R5C_DCI_LOG3_WHITE: LazyLock<f64> = LazyLock::new(|| log_curves::decode(LogCurve::CanonLog3, 1.0) / 0.9);

// Input is the normalized Log 2 coordinate. For CMT 709
// the black, mid-grey and white levels also appear in Canon's white paper.
static CMT709: LazyLock<MonotoneCurve> = LazyLock::new(|| {
    MonotoneCurve::new(vec![
        (0.0, 0.0),
        (0.093, 0.019),
        (0.25, 0.138),
        (0.398, 0.399),
        (0.56, 0.712),
        (0.69, 0.91),
        (0.817, 0.987),
        (1.0, 1.0),
    ])
});
static WIDE_DR: LazyLock<MonotoneCurve> = LazyLock::new(|| {
    MonotoneCurve::new(vec![
        (0.092864125, 0.0),
        (0.125, 0.021),
        (0.1875, 0.078),
        (0.25, 0.158),
        (0.3125, 0.257),
        (0.375, 0.381),
        (0.4375, 0.531),
        (0.50, 0.673),
        (0.5625, 0.800),
        (0.625, 0.908),
        (0.6875, 0.993),
        (0.71, 1.0),
        (1.0, 1.0),
    ])
});
static DCI: LazyLock<MonotoneCurve> = LazyLock::new(|| {
    MonotoneCurve::new(vec![
        (0.092864125, 0.0),
        (0.13666, 0.02859),
        (0.22202, 0.12863),
        (0.34453, 0.34192),
        (0.41379, 0.49985),
        (0.48414, 0.65848),
        (0.55566, 0.78284),
        (0.62770, 0.87776),
        (0.70004, 0.94687),
        (0.79587, 1.0),
        (1.0, 1.0),
    ])
});

// Neutral axis of the CMT 709 look at the 33 Canon Log 2 codes k / 32, measured on the table (note 09, 4.8).
// No closed form was found for it; the curve between the landmarks is a monotone cubic.
static CMT709_NEUTRAL: LazyLock<MonotoneCurve> = LazyLock::new(|| {
    MonotoneCurve::new(create_landmarks(&[
        0.0, 0.0, 0.00769, 0.01975, 0.03200, 0.04869, 0.07109, 0.10054, 0.13819, 0.18474, 0.23929, 0.29621, 0.35456,
        0.41396, 0.47402, 0.53431, 0.59440, 0.65388, 0.71235, 0.76944, 0.82480, 0.87239, 0.90842, 0.93513, 0.95462,
        0.96866, 0.97870, 0.98582, 0.99088, 0.99443, 0.99693, 0.99870, 1.0,
    ]))
});

fn create_landmarks(outputs: &[f64]) -> Vec<(f64, f64)> {
    let mut points = Vec::with_capacity(outputs.len());
    for (node, output) in outputs.iter().enumerate() {
        points.push((node as f64 / (outputs.len() as f64 - 1.0), *output));
    }
    points
}

const SUPER_WHITE_SIGNAL: f64 = (65535 - 4096) as f64 / 56064.0;

fn packed_video_level(signal: f64) -> f64 {
    (4096.0 + 56064.0 * signal) / U16_MAX
}

// ITU-R BT.709 camera curve with the continuous junction of BT.2020-2 Table 4 (the constants measured in
// the R5 C SDR tables), continued above 100 % and mirrored below black.
const BT709_ALPHA: f64 = 1.09929682680944;
const BT709_BETA: f64 = 0.018053968510807;

fn bt709_signal(light: f64) -> f64 {
    let level = light.abs();
    (if level < BT709_BETA { 4.5 * level } else { BT709_ALPHA * cmath::pow(level, 0.45) - (BT709_ALPHA - 1.0) })
        .copysign(light)
}

fn bt709_light(signal: f64) -> f64 {
    let level = signal.abs();
    (if level < 4.5 * BT709_BETA {
        level / 4.5
    } else {
        cmath::pow((level + BT709_ALPHA - 1.0) / BT709_ALPHA, 1.0 / 0.45)
    })
    .copysign(signal)
}

/// The C# `visibleEncode` delegate: output code of a linear destination value on a 0..1 scale,
/// unclamped; the compression works against it.
#[derive(Clone, Copy, Debug, PartialEq)]
enum VisibleEncode {
    CanonLog2,
    CanonLog3,
    Bt709,
    WideDr,
    Dci,
    /// PQ or HLG.
    Hdr(RawGamma),
}

impl VisibleEncode {
    fn encode(self, scene: f64) -> f64 {
        match self {
            VisibleEncode::CanonLog2 => log_curves::encode(LogCurve::CanonLog2, scene * 0.9),
            VisibleEncode::CanonLog3 => log_curves::encode(LogCurve::CanonLog3, scene * 0.9),
            VisibleEncode::Bt709 => bt709_signal(scene),
            VisibleEncode::WideDr => packed_video_level(bt709_signal(scene)),
            VisibleEncode::Dci => packed_video_level(cmath::pow(scene.abs(), 1.0 / 2.6).copysign(scene)),
            VisibleEncode::Hdr(gamma) => packed_video_level(raw_transfer::encode_hdr_scene(scene, gamma)),
        }
    }
}

/// The output look of one (colour space, gamma) pair. All encoders take a linear Cinema Gamut
/// scene colour (1 = a 90 % white card) and return (red, green, blue) 16-bit codes.
pub(crate) struct RawOutputTransform {
    matrix: Matrix3x3,
    rgb_to_xyz: Matrix3x3,
    gamma: RawGamma,
    apply_wide_dr_chroma: bool,
    apply_bt709_shoulder: bool,
    destination_to_cinema_gamut: Matrix3x3,
    visible_encode: VisibleEncode,
    // The arguments of the compression (the C# closure captures them).
    white: f64,
    floor: f64,
    source_white: f64,
    /// For the looks whose white is not code 1: the code of white, by which the gamut step divides.
    gamut_white_code: Option<f64>,
    // Built on first use: its hue table takes a moment and only the R5 C formula profiles need it.
    visible_compression: OnceLock<R5CGamutCompression>,
}

impl RawOutputTransform {
    /// # Errors
    /// [`Error::ArgumentOutOfRange`] for a colour space other than BT.709, BT.2020 and DCI-P3.
    pub(crate) fn new(space: RawColorSpace, gamma: RawGamma) -> Result<RawOutputTransform> {
        let destination = match space {
            RawColorSpace::Bt709 => RgbColorSpace::BT709,
            RawColorSpace::Bt2020 => RgbColorSpace::BT2020,
            RawColorSpace::DciP3 => DCI_P3,
            _ => return Err(Error::argument_out_of_range("space")),
        };

        let apply_wide_dr_chroma = space == RawColorSpace::Bt709 && gamma == RawGamma::WideDr;
        let apply_bt709_shoulder = matches!(gamma, RawGamma::Bt709 | RawGamma::Bt2020);
        let rgb_to_xyz = destination.create_rgb_to_xyz_matrix();
        let matrix = if space == RawColorSpace::DciP3 {
            rgb_to_xyz
                .invert()?
                .multiply(create_cat02(RgbColorSpace::D65, destination.white)?)
                .multiply(RgbColorSpace::CINEMA_GAMUT.create_rgb_to_xyz_matrix())
        } else {
            RgbColorSpace::create_conversion_matrix(&RgbColorSpace::CINEMA_GAMUT, &destination)
        };
        let destination_to_cinema_gamut = matrix.invert()?;

        // The code range each table works against: full range for the log curves, the BT.709 gamma and the
        // two BT.709 looks, the packed video range (up to 109 %) for Wide DR and DCI. The white of a look is
        // where its own tone curve ends at the brightest input, and never above 109 % (note 09, 4.14): under
        // code 65535 for DCI, above it for Canon 709 (and CMT 709, which shares that white), at 109 % for Wide DR.
        let input_top = log_curves::decode(LogCurve::CanonLog2, 1.0) / 0.9;
        let (visible_encode, white) = match gamma {
            RawGamma::CanonLog3 => (VisibleEncode::CanonLog3, log_curves::decode(LogCurve::CanonLog3, 1.0) / 0.9),
            RawGamma::Bt709 | RawGamma::Bt2020 => (VisibleEncode::Bt709, 1.0),
            // CMT 709, whose own curve ends at code 65535, works against the white of Canon 709 as well.
            RawGamma::Canon709 | RawGamma::Cmt709 => {
                (VisibleEncode::Bt709, bt709_light(min(canon709_curve(1.0), SUPER_WHITE_SIGNAL)))
            }
            RawGamma::WideDr => (VisibleEncode::WideDr, bt709_light(SUPER_WHITE_SIGNAL)),
            RawGamma::Dci => (
                VisibleEncode::Dci,
                cmath::pow(min(raw_transfer::encode_signed_dci(input_top), SUPER_WHITE_SIGNAL), 2.6),
            ),
            // These tables take PQ or HLG coded input and their neutral axis runs to code 65535.
            RawGamma::Pq | RawGamma::Hlg => {
                (VisibleEncode::Hdr(gamma), raw_transfer::decode_hdr_video_code(i32::from(u16::MAX), gamma)?)
            }
            // The C# default arm.
            RawGamma::CanonLog2 => (VisibleEncode::CanonLog2, log_curves::decode(LogCurve::CanonLog2, 1.0) / 0.9),
        };

        // The input of every table is Canon Log 2 coded, so no reference gamut reaches below that curve's code 0.
        let floor = log_curves::decode(LogCurve::CanonLog2, 0.0) / 0.9;
        // With a plain output curve the brightest input can end above white: far above it for Canon Log 3 and
        // the BT.709 gamma, a little for Canon Log 2, PQ and HLG, whose own top is the input's and only the
        // smaller gamut puts a channel above it. Those keep room below white (note 09, 4.13). The looks are
        // tone-mapped under white first.
        let source_white = match gamma {
            RawGamma::CanonLog2 | RawGamma::CanonLog3 | RawGamma::Bt709 | RawGamma::Bt2020 => input_top,
            RawGamma::Pq | RawGamma::Hlg => white,
            _ => f64::INFINITY,
        };
        // The gamut step sees a look's white as its code 1, wherever the packing puts it.
        let gamut_white_code = if matches!(gamma, RawGamma::Dci | RawGamma::Canon709 | RawGamma::Cmt709) {
            Some(visible_encode.encode(white))
        } else {
            None
        };

        Ok(RawOutputTransform {
            matrix,
            rgb_to_xyz,
            gamma,
            apply_wide_dr_chroma,
            apply_bt709_shoulder,
            destination_to_cinema_gamut,
            visible_encode,
            white,
            floor,
            source_white,
            gamut_white_code,
            visible_compression: OnceLock::new(),
        })
    }

    fn visible_compression(&self) -> &R5CGamutCompression {
        self.visible_compression.get_or_init(|| {
            let packed = self.visible_encode;
            let gamut_white_code = self.gamut_white_code;
            let gamut_encode = move |scene: f64| match gamut_white_code {
                Some(white_code) => packed.encode(scene) / white_code,
                None => packed.encode(scene),
            };
            // The C# leaves `sourceTop` at its default, not-a-number.
            R5CGamutCompression::new(self.matrix, gamut_encode, self.white, self.floor, self.source_white, f64::NAN)
        })
    }

    /// Encodes a colour by the rules measured on the tables (note 09, 4.6 to 4.10): clip to the visible colours,
    /// the profile's look if it has one, the compression against the profile's own code range. Neutral colours,
    /// colours with no light above black and the few the rules cannot place are left to the older fits (`None`),
    /// as are two zones where a rule is still missing and those fits are closer on developed frames of five
    /// clips: below `dark_limit` (brightest Cinema Gamut channel) and colours within `edge_margin` of the edge
    /// of the real output gamut. Colours that had to be clipped to the visible ones are only held back below
    /// `far_dark_limit`. The three limits are 0 in the C# default.
    fn try_encode_visible(
        &self,
        cinema_gamut: Vector3,
        dark_limit: f64,
        edge_margin: f64,
        far_dark_limit: f64,
    ) -> Option<(u16, u16, u16)> {
        let peak = max3(cinema_gamut);
        if peak <= dark_limit || (cinema_gamut.x == cinema_gamut.y && cinema_gamut.y == cinema_gamut.z) {
            return None;
        }
        let (toned, far) = self.try_apply_look(clamp_negative_channels(cinema_gamut));
        let toned = toned?;
        if far && peak <= far_dark_limit {
            return None;
        }

        let plain = self.matrix.transform(toned);
        let highest = max3(plain);
        let lowest = min3(plain);

        if !far && edge_margin > 0.0 && peak < 1.0 && lowest < edge_margin * highest {
            return None;
        }

        let mapped = if toned.x == toned.y && toned.y == toned.z {
            toned
        } else {
            self.visible_compression().try_map(toned)?.0
        };

        Some((self.pack_visible(mapped.x), self.pack_visible(mapped.y), self.pack_visible(mapped.z)))
    }

    fn pack_visible(&self, light: f64) -> u16 {
        to_code(self.visible_encode.encode(light))
    }

    /// What the rules of `try_encode_visible` find for a colour, for the colour model (note 09, 4.17): the
    /// numbers of [`R5CGamutCompression::try_map_with_details`] in `details` (at least
    /// [`R5CGamutCompression::DETAIL_COUNT`] numbers; cleared first) and whether the colour had to be clipped
    /// to the visible ones.
    ///
    /// Returns (placed, far): the C# result and its `out bool far`. `placed` is false, with zeros in
    /// `details`, for a colour the rules cannot place or a neutral one; `far` can be true then.
    pub(crate) fn try_explain_visible(&self, cinema_gamut: Vector3, details: &mut [f64]) -> (bool, bool) {
        details.fill(0.0);
        let (toned, far) = self.try_apply_look(clamp_negative_channels(cinema_gamut));
        let Some(toned) = toned else {
            return (false, far);
        };
        if toned.x == toned.y && toned.y == toned.z {
            return (false, far);
        }

        (self.visible_compression().try_map_with_details(toned, Some(details)).is_some(), far)
    }

    /// The curve of the tone look on one Cinema Gamut channel, read back as linear light; `None` for the
    /// profiles without a look.
    fn look_curve(&self, light: f64) -> Option<f64> {
        match self.gamma {
            RawGamma::WideDr => Some(bt709_light(raw_transfer::encode_wide_dr(light))),
            RawGamma::Dci => Some(cmath::pow(raw_transfer::encode_signed_dci(light), 2.6)),
            RawGamma::Canon709 => {
                Some(bt709_light(canon709_curve(log_curves::encode(LogCurve::CanonLog2, light * 0.9))))
            }
            RawGamma::Cmt709 => {
                Some(bt709_light(CMT709_NEUTRAL.evaluate(log_curves::encode(LogCurve::CanonLog2, light * 0.9))))
            }
            _ => None,
        }
    }

    /// The tone looks (note 09, 4.8): the look's curve on each Cinema Gamut channel, read back as a BT.709
    /// camera signal (gamma 2.6 for DCI); for the two BT.709 looks a saturation about luminance in the output
    /// primaries; then the hue of the original colour is put back in ICtCp. The profiles without
    /// a look pass through. Colours outside the visible ones are first clipped to their edge (note 09, 4.10).
    ///
    /// Returns (toned, far): `toned` is `None` when the clip is not possible, which is left to the older fits;
    /// `far` (the colour had to be clipped) is valid in both cases, as the C# `out bool far`.
    fn try_apply_look(&self, source: Vector3) -> (Option<Vector3>, bool) {
        let Some(lifted) = R5CGamutCompression::try_clip_to_visible(source) else {
            return (None, false);
        };
        let far = lifted.x != source.x || lifted.y != source.y || lifted.z != source.z;
        // The curve acts on the colour as it came; both it and the result are clipped to the visible colours
        // before the hue is restored.
        let (Some(x), Some(y), Some(z)) = (self.look_curve(source.x), self.look_curve(source.y), self.look_curve(source.z))
        else {
            return (Some(lifted), far);
        };
        let mapped = Vector3::new(x, y, z);
        if !matches!(self.gamma, RawGamma::Canon709 | RawGamma::Cmt709) {
            let toned = R5CGamutCompression::try_clip_to_visible(mapped)
                .and_then(|lifted_tone| R5CGamutCompression::try_restore_hue(lifted, lifted_tone, None));
            return (toned, far);
        }

        // 1.025 and 0.95 hold to four digits below mid grey; above it both looks add the same chroma.
        let saturation = if self.gamma == RawGamma::Canon709 { 1.025 } else { 0.95 };
        let rgb = self.matrix.transform(mapped);
        let luma = self.luma(rgb);
        let saturated = Vector3::new(
            luma + saturation * (rgb.x - luma),
            luma + saturation * (rgb.y - luma),
            luma + saturation * (rgb.z - luma),
        );
        let toned = R5CGamutCompression::try_clip_to_visible(self.destination_to_cinema_gamut.transform(saturated))
            .and_then(|lifted_look| {
                R5CGamutCompression::try_restore_hue(lifted, lifted_look, Some(&highlight_chroma))
            });
        return (toned, far);

        // Measured against the log of the neutral scene level; it starts at mid grey (0.18).
        fn highlight_chroma(intensity: f64) -> f64 {
            1.0 + 0.1961
                * cmath::pow(
                    max(
                        0.0,
                        cmath::ln(1.0 + 26.8 * max(0.0, R5CGamutCompression::neutral_level(intensity)))
                            - cmath::ln(1.0 + 26.8 * 0.18),
                    ),
                    2.0981,
                )
        }
    }

    /// The general formulas of an output profile.
    ///
    /// # Panics
    /// For a scene value that is not a number with the BT.709 and BT.2020 gammas (`Math.Sign` throws in
    /// the C#, see [`raw_transfer::encode_scene`]).
    pub(crate) fn encode(&self, cinema_gamut: Vector3) -> (u16, u16, u16) {
        let mut rgb = self.matrix.transform(cinema_gamut);
        let luma = self.rgb_to_xyz.m21 * rgb.x + self.rgb_to_xyz.m22 * rgb.y + self.rgb_to_xyz.m23 * rgb.z;
        let minimum = min3(rgb);
        let mut chroma = gamut_chroma(minimum, luma, 0.93);

        if matches!(self.gamma, RawGamma::WideDr | RawGamma::Cmt709 | RawGamma::Canon709) {
            let saturation = match self.gamma {
                RawGamma::Cmt709 => 0.85,
                RawGamma::Canon709 => 1.0,
                _ => 0.94,
            };
            let highlight = clamp((luma - 0.5) / 3.0, 0.0, 1.0);
            chroma = min(1.0, chroma * saturation * (1.0 - 0.20 * highlight));
        }

        if self.apply_wide_dr_chroma && luma > 0.0 && minimum < 0.0 {
            chroma = preserve_wide_dr_chroma(rgb, minimum, luma, chroma);
        }

        rgb = move_to_luma(rgb, luma, chroma);
        if self.apply_bt709_shoulder {
            rgb = apply_bt709_highlight_shoulder(rgb, luma, 4.0);
        }
        let red = self.encode_channel(rgb.x);
        let green = self.encode_channel(rgb.y);
        let blue = self.encode_channel(rgb.z);
        if self.apply_wide_dr_chroma { apply_wide_dr_chroma(red, green, blue) } else { (red, green, blue) }
    }

    pub(crate) fn encode_r5c_bt709(&self, cinema_gamut: Vector3) -> (u16, u16, u16) {
        // The darkest colours stay with the shadow fit: the tables desaturate them by a rule that is not
        // established (note 09, 4.8), and on developed frames the fit is closer there.
        if let Some(measured) = self.try_encode_visible(cinema_gamut, 0.055, 0.0, 0.11) {
            return measured;
        }

        let linear = self.matrix.transform(clamp_negative_channels(cinema_gamut));
        let luma = self.rgb_to_xyz.m21 * linear.x + self.rgb_to_xyz.m22 * linear.y + self.rgb_to_xyz.m23 * linear.z;
        let minimum = min3(linear);
        let mut rgb = move_to_luma(linear, luma, gamut_chroma(minimum, luma, 0.85));
        rgb = apply_bt709_highlight_shoulder(rgb, luma, 2.0);
        rgb = r5c_bt709_gamut::refine(cinema_gamut, linear, rgb, luma, minimum);
        rgb = r5c_bt709_shadows::refine(cinema_gamut, linear, rgb, luma, minimum);
        let output = (encode_r5c_sdr_channel(rgb.x), encode_r5c_sdr_channel(rgb.y), encode_r5c_sdr_channel(rgb.z));
        r5c_bt709_highlights::refine(linear, luma, minimum, output)
    }

    pub(crate) fn encode_r5c_bt2020_sdr(&self, cinema_gamut: Vector3) -> (u16, u16, u16) {
        if let Some(measured) = self.try_encode_visible(cinema_gamut, 0.0, 0.0, 0.0) {
            return measured;
        }

        let rgb = self.matrix.transform(clamp_negative_channels(cinema_gamut));
        let luma = self.rgb_to_xyz.m21 * rgb.x + self.rgb_to_xyz.m22 * rgb.y + self.rgb_to_xyz.m23 * rgb.z;
        let minimum = min3(rgb);
        let mut chroma = gamut_chroma(minimum, luma, 0.93);
        if luma > 0.0 {
            // Retain more chroma on the far side of the BT.2020 gamut boundary.
            let distance = (luma - minimum) / luma;
            let retention = 0.4 * clamp((distance - 1.30) / 0.65, 0.0, 1.0);
            chroma += (1.0 - chroma) * retention;
        }

        let mut mapped = move_to_luma(rgb, luma, chroma);
        mapped = self.adjust_bt2020_sdr_shadow_gamut(rgb, mapped, luma, minimum);
        mapped = apply_bt709_highlight_shoulder(mapped, luma, 4.0);
        (encode_r5c_sdr_channel(mapped.x), encode_r5c_sdr_channel(mapped.y), encode_r5c_sdr_channel(mapped.z))
    }

    fn adjust_bt2020_sdr_shadow_gamut(&self, rgb: Vector3, mapped: Vector3, luma: f64, minimum: f64) -> Vector3 {
        const SHADOW_END: f64 = 0.038;
        if luma <= 0.0 || luma >= SHADOW_END || minimum >= 0.0 {
            return mapped;
        }

        let depth = -minimum / max(0.0005, luma);
        let weight = smooth_step(-minimum / 0.002)
            * smooth_step((SHADOW_END - luma) / (SHADOW_END * 0.7))
            * smooth_step(luma / 0.0025)
            * smooth_step((1.4 - depth) / 0.65);
        let spread = (0.70 - (0.70 - 0.34414873516166655) * smooth_step((depth - 0.15) / 0.22)) * weight;

        // At the shadow gamut boundary, move away from the proportional floor at the same luminance.
        let positive = clamp_negative_channels(rgb);
        let scale = luma / self.luma(positive);
        let adjust = |value: f64, floor: f64| value + spread * (value - scale * floor);
        Vector3::new(adjust(mapped.x, positive.x), adjust(mapped.y, positive.y), adjust(mapped.z, positive.z))
    }

    /// `tone_axis` and `neutral_tone` are the neutral Wide DR tone of the table generator
    /// (`RawProfileLut.GenerateR5CWideDr`): scene values by rising value and their packed codes.
    ///
    /// # Panics
    /// When the tone tables are empty or of different lengths, or a toe value lies below the first
    /// positive entry of an axis that does not start at 0 (the C# throws `IndexOutOfRangeException`).
    pub(crate) fn encode_r5c_wide_dr(
        &self,
        scene: Vector3,
        color_space: RawColorSpace,
        tone_axis: &[f64],
        neutral_tone: &[u16],
    ) -> (u16, u16, u16) {
        if scene.x == scene.y && scene.y == scene.z && scene.x > 0.0 {
            // The neutral axis is the maker's own Wide DR curve, kept up to 109 % as in the table.
            let grey = to_code(packed_video_level(raw_transfer::encode_wide_dr(scene.x)));
            return (grey, grey, grey);
        }

        if let Some(measured) = self.try_encode_visible(scene, 0.0, 0.0, 0.0) {
            return measured;
        }

        let peak = max3(scene);
        if peak < 0.0 {
            // Preserve the measured below-black signal until after interpolation.
            let signed = self.matrix.transform(scene);
            let toe = move_to_luma(signed, self.luma(signed), 0.8);
            return (
                quantize(wide_dr_toe(toe.x, tone_axis, neutral_tone)),
                quantize(wide_dr_toe(toe.y, tone_axis, neutral_tone)),
                quantize(wide_dr_toe(toe.z, tone_axis, neutral_tone)),
            );
        }

        let prior = r5c_output_color::refine_wide_dr(color_space, scene, self.encode(scene));
        let packed = (
            r5c_output_color::pack_wide_dr_video_level(prior.0),
            r5c_output_color::pack_wide_dr_video_level(prior.1),
            r5c_output_color::pack_wide_dr_video_level(prior.2),
        );
        let bt709 = color_space == RawColorSpace::Bt709;
        let shadow_end = if bt709 { 0.11 } else { 0.16 };
        if peak >= shadow_end || min3(scene) >= 0.0 {
            return packed;
        }

        let rgb = self.matrix.transform(clamp_negative_channels(scene));
        let luma = self.luma(rgb);
        let minimum = min3(rgb);
        let chroma = if bt709 { 0.82 } else { 1.0 / (1.0 + 0.15 * max(0.0, -minimum) / max(0.003, luma)) };
        let mapped = move_to_luma(rgb, luma, chroma);
        let weight = smooth_step((shadow_end - peak) / (0.75 * shadow_end));
        return (
            quantize(
                f64::from(packed.0) + (wide_dr_toe(mapped.x, tone_axis, neutral_tone) - f64::from(packed.0)) * weight,
            ),
            quantize(
                f64::from(packed.1) + (wide_dr_toe(mapped.y, tone_axis, neutral_tone) - f64::from(packed.1)) * weight,
            ),
            quantize(
                f64::from(packed.2) + (wide_dr_toe(mapped.z, tone_axis, neutral_tone) - f64::from(packed.2)) * weight,
            ),
        );

        fn wide_dr_toe(scene_value: f64, axis: &[f64], tone: &[u16]) -> f64 {
            if scene_value < 0.0 {
                return f64::from(tone[0]) + 295000.0 * scene_value * (1.0 - 8.0 * scene_value.abs());
            }

            let coordinate = min(scene_value, axis[axis.len() - 1]);
            let node = binary_search(axis, coordinate);
            if node >= 0 {
                return f64::from(tone[node as usize]);
            }
            let right = !node;
            let left = right - 1;
            let fraction =
                (coordinate - axis[left as usize]) / (axis[right as usize] - axis[left as usize]);
            f64::from(tone[left as usize]) + code_difference(tone[right as usize], tone[left as usize]) * fraction
        }

        fn quantize(code: f64) -> u16 {
            to_u16(clamp((code + 0.5).floor(), 0.0, U16_MAX))
        }
    }

    /// `tone_axis` and `neutral_tone` are the neutral CMT 709 tone of the table generator
    /// (`RawProfileLut.GenerateR5CCmt709`): the scene values of the 33 lattice positions and their codes.
    ///
    /// # Panics
    /// When the tone tables are empty or of different lengths (the C# throws
    /// `IndexOutOfRangeException`), and as [`RawOutputTransform::encode`].
    pub(crate) fn encode_r5c_cmt709(
        &self,
        scene: Vector3,
        tone_axis: &[f64],
        neutral_tone: &[u16],
    ) -> (u16, u16, u16) {
        if scene.x == scene.y && scene.y == scene.z {
            let grey = to_code(
                CMT709_NEUTRAL.evaluate(clamp(log_curves::encode(LogCurve::CanonLog2, scene.x * 0.9), 0.0, 1.0)),
            );
            return (grey, grey, grey);
        }

        if let Some(measured) = self.try_encode_visible(scene, 0.0, 0.0, 0.0) {
            return measured;
        }

        let output = self.encode_r5c_cmt709_base(scene, tone_axis, neutral_tone);
        if scene.x <= 0.0 || scene.y <= 0.0 || scene.z <= 0.0 {
            return output;
        }

        let rgb = self.matrix.transform(scene);
        let luma = self.luma(rgb);
        if luma <= 0.075 || luma >= 3.4 || rgb.z <= 0.0 || rgb.z >= rgb.y || rgb.y >= rgb.x {
            return output;
        }

        let warmth = cmath::log2(max(0.0003, rgb.x) / max(0.0003, rgb.y));
        let relative_blue = rgb.z / max(0.001, rgb.y);
        let mut weight = smooth_step((luma - 0.075) / (0.075 * 0.75))
            * smooth_step((3.4 - luma) / (3.4 * 0.40))
            * smooth_step((warmth - 0.94) / 0.50)
            * smooth_step((3.1 - warmth) / 0.75)
            * smooth_step((1.0 - relative_blue) / 0.29)
            * smooth_step((relative_blue - 0.01) / 0.13)
            * smooth_step(f64::from(i32::from(u16::MAX) - i32::from(output.0)) / 2100.0);
        // Soften the transition into signed blue to limit overshoot when the picture is projected.
        weight *= smooth_step((rgb.z / luma - 0.035) / 0.13);
        if weight == 0.0 {
            return output;
        }

        // Restore part of the red lost when the warm colour is compressed around luminance.
        let compression = 0.85 * (1.0 - 0.20 * clamp((luma - 0.45) / 2.7, 0.0, 1.0));
        let compressed_red = luma + (rgb.x - luma) * compression;
        let lost_red = evaluate_linear_tone(rgb.x, tone_axis, neutral_tone)
            - evaluate_linear_tone(compressed_red, tone_axis, neutral_tone);
        let hue = clamp(warmth, 0.15, 2.9) / 1.5;
        let exposure = clamp(cmath::log2(luma / 0.25), -2.8, 2.7) / 2.0;
        let blue = clamp(relative_blue, 0.0, 1.4);
        let response = 1.0347143219 + 1.1327749802 * hue + 0.7403606649 * exposure - 5.7615256982 * blue
            + 0.9495052604 * hue * hue
            + 0.7350464560 * hue * exposure
            - 3.8465733806 * hue * blue
            + 0.7009318757 * exposure * exposure
            - 1.2181867362 * exposure * blue
            + 10.0990774672 * blue * blue;
        let delta = 1024.0 * clamp(response * weight * max(0.0, lost_red) / 1000.0, -2.0, 4.5);
        let red = to_u16(clamp((f64::from(output.0) + delta + 0.5).floor(), 0.0, U16_MAX));
        (red, output.1, output.2)
    }

    fn encode_r5c_cmt709_base(&self, scene: Vector3, tone_axis: &[f64], neutral_tone: &[u16]) -> (u16, u16, u16) {
        const SOURCE_FLOOR: f64 = 0.001;
        const SHADOW_END: f64 = 0.16;
        const TOE_END: f64 = 0.055;
        let minimum = min3(scene);
        let peak = max3(scene);
        if minimum == peak || minimum >= SOURCE_FLOOR || peak >= SHADOW_END {
            return self.encode_cmt709(scene, neutral_tone);
        }

        // Signed source channels below black do not retain their chroma in the measured CMT709 shadows.
        if peak < 0.0 {
            return (0, 0, 0);
        }

        let baseline = self.encode_cmt709(scene, neutral_tone);
        let floored =
            Vector3::new(max(scene.x, SOURCE_FLOOR), max(scene.y, SOURCE_FLOOR), max(scene.z, SOURCE_FLOOR));
        let lifted = self.encode_cmt709(floored, neutral_tone);
        let shadow_weight = smooth_step((SHADOW_END - peak) / (SHADOW_END - TOE_END));
        let mix = |baseline: u16, lifted: u16| {
            to_u16((f64::from(baseline) + code_difference(lifted, baseline) * shadow_weight).round_ties_even())
        };
        let output = (mix(baseline.0, lifted.0), mix(baseline.1, lifted.1), mix(baseline.2, lifted.2));
        if peak >= TOE_END {
            return output;
        }

        // Within the darkest mixed-sign region, a matrix and the neutral tone retain the measured channel balance.
        let rgb = self.matrix.transform(clamp_negative_channels(scene));
        let toe = move_to_luma(rgb, self.luma(rgb), 0.75);
        let toe_weight = smooth_step((TOE_END - peak) / (TOE_END - 0.02));
        return (
            blend_toe(output.0, toe.x, toe_weight, tone_axis, neutral_tone),
            blend_toe(output.1, toe.y, toe_weight, tone_axis, neutral_tone),
            blend_toe(output.2, toe.z, toe_weight, tone_axis, neutral_tone),
        );

        fn blend_toe(code: u16, scene: f64, weight: f64, axis: &[f64], tone: &[u16]) -> u16 {
            let signal = evaluate_linear_tone(scene, axis, tone);
            to_u16((f64::from(code) + (signal - f64::from(code)) * weight + 0.5).floor())
        }
    }

    fn encode_cmt709(&self, scene: Vector3, neutral_tone: &[u16]) -> (u16, u16, u16) {
        self.adjust_cmt709_chroma(
            scene,
            self.adjust_cmt709_tone_for_luma(
                scene,
                r5c_output_color::refine_cmt709(scene, self.encode(scene)),
                neutral_tone,
            ),
        )
    }

    fn adjust_cmt709_tone_for_luma(
        &self,
        scene: Vector3,
        output: (u16, u16, u16),
        neutral_tone: &[u16],
    ) -> (u16, u16, u16) {
        if scene.x == scene.y && scene.y == scene.z {
            return output;
        }

        // Work in scene reflectance so the limit also applies to the Canon Log 2 tone lookup.
        let rgb = self.matrix.transform(Vector3::new(0.9 * scene.x, 0.9 * scene.y, 0.9 * scene.z));
        let luma = self.luma(rgb);
        let minimum = min3(rgb);
        if minimum <= 0.0 || luma <= 0.0 {
            return output;
        }

        let highlight = clamp((luma - 0.45) / 2.7, 0.0, 1.0);
        let saturation = 0.85 * (1.0 - 0.20 * highlight);
        let mapped = move_to_luma(rgb, luma, gamut_chroma(minimum, luma, 0.93) * saturation);
        let tone = Vector3::new(
            evaluate_neutral_tone(mapped.x, neutral_tone),
            evaluate_neutral_tone(mapped.y, neutral_tone),
            evaluate_neutral_tone(mapped.z, neutral_tone),
        );
        let shared = evaluate_neutral_tone(luma, neutral_tone);

        // Keep the luminance correction inside the physical gamut and away from the output rails.
        let tone_min = min3(tone);
        let tone_max = max3(tone);
        let normalizer = max(0.001, luma);
        let distance = chroma_distance(rgb, luma) / normalizer;
        let mapped_distance = chroma_distance(mapped, luma) / normalizer;
        let display_weight = smooth_step(tone_min / 0.08) * smooth_step((1.0 - tone_max) / 0.12);
        let gamut_weight = smooth_step(luma / 0.005)
            * (1.0 - smooth_step((mapped_distance - 0.65) / 0.35))
            * smooth_step((1.2 - distance) / 0.6)
            * smooth_step(minimum / (0.04 * normalizer));
        const SHADOW_GAIN: f64 = 0.26572224913440246;
        const HIGHLIGHT_GAIN: f64 = 0.9572489283097372;
        let gain = SHADOW_GAIN + (HIGHLIGHT_GAIN - SHADOW_GAIN) * smooth_step((shared - 0.18) / 0.65);
        let shift =
            ((shared - self.luma(tone)) * display_weight * gamut_weight * gain * U16_MAX + 0.5).floor() as i32;

        return (shift_code(output.0, shift), shift_code(output.1, shift), shift_code(output.2, shift));

        fn shift_code(value: u16, delta: i32) -> u16 {
            // C# int arithmetic wraps; `delta` saturates for an infinite shift.
            i32::from(value).wrapping_add(delta).clamp(0, i32::from(u16::MAX)) as u16
        }
    }

    fn adjust_cmt709_chroma(&self, scene: Vector3, output: (u16, u16, u16)) -> (u16, u16, u16) {
        if scene.x == scene.y && scene.y == scene.z {
            return output;
        }

        // The scene thresholds use the camera's normalization, where 1 is a 90% white card.
        let rgb = self.matrix.transform(scene);
        let luma = self.luma(rgb);
        let minimum = min3(rgb);
        const TOE_START: f64 = 0.018;
        const TOE_END: f64 = 0.080;
        if minimum <= 0.0 || luma <= TOE_START {
            return output;
        }

        let chroma = chroma_distance(rgb, luma) / luma;
        let gamut_weight = smooth_step(minimum / (0.10 * luma)) * smooth_step((0.90 - chroma) / 0.45);
        let output_minimum = f64::from(output.0.min(output.1.min(output.2))) / U16_MAX;
        let output_maximum = f64::from(output.0.max(output.1.max(output.2))) / U16_MAX;
        let rail_weight = smooth_step(output_minimum / 0.035) * smooth_step((1.0 - output_maximum) / 0.09);
        let chroma_weight = gamut_weight * rail_weight;
        if chroma_weight == 0.0 {
            return output;
        }

        // Fit two display-luminance anchors to measured chart and camera-original colours.
        // Each response gives red and blue chroma relative to luminance, then a common code shift.
        let display_luma = self.luma(Vector3::new(f64::from(output.0), f64::from(output.1), f64::from(output.2)));
        let high = smooth_step((display_luma / U16_MAX - 0.17) / 0.59);
        let red_response = interpolate(
            Vector3::new(0.09963211, 0.05792511, -0.05869678),
            Vector3::new(0.20599378, 0.08658737, -0.09729246),
            high,
        );
        let blue_response = interpolate(
            Vector3::new(0.06075822, 0.03140571, -0.01652989),
            Vector3::new(0.17932035, 0.05776013, -0.14654274),
            high,
        );
        let red_chroma = (f64::from(output.0) - display_luma) * chroma_weight;
        let blue_chroma = (f64::from(output.2) - display_luma) * chroma_weight;
        let red_shift = red_response.x * red_chroma + blue_response.x * blue_chroma;
        let blue_shift = red_response.y * red_chroma + blue_response.y * blue_chroma;
        let green_shift =
            -(self.rgb_to_xyz.m21 * red_shift + self.rgb_to_xyz.m23 * blue_shift) / self.rgb_to_xyz.m22;
        let shared_shift = red_response.z * red_chroma + blue_response.z * blue_chroma;
        let toe_weight = smooth_step((luma - TOE_START) / (TOE_END - TOE_START));

        let adjust = |original: u16, shift: f64| {
            let adjusted = clamp((f64::from(original) + shift + shared_shift).round_ties_even(), 0.0, U16_MAX);
            to_u16((f64::from(original) + (adjusted - f64::from(original)) * toe_weight).round_ties_even())
        };
        return (adjust(output.0, red_shift), adjust(output.1, green_shift), adjust(output.2, blue_shift));

        fn interpolate(low: Vector3, high: Vector3, weight: f64) -> Vector3 {
            Vector3::new(
                low.x + (high.x - low.x) * weight,
                low.y + (high.y - low.y) * weight,
                low.z + (high.z - low.z) * weight,
            )
        }
    }

    fn luma(&self, rgb: Vector3) -> f64 {
        self.rgb_to_xyz.m21 * rgb.x + self.rgb_to_xyz.m22 * rgb.y + self.rgb_to_xyz.m23 * rgb.z
    }

    /// # Panics
    /// As [`RawOutputTransform::encode`].
    pub(crate) fn encode_r5c_bt709_log2(&self, cinema_gamut: Vector3) -> (u16, u16, u16) {
        if let Some(visible) = self.try_encode_visible(cinema_gamut, 0.0, 0.0, 0.0) {
            return visible;
        }

        // This shadow fit uses the scene domain of the normalized Log 2 transfer.
        const SHADOW_END: f64 = 0.35;
        let scene = Vector3::new(0.9 * cinema_gamut.x, 0.9 * cinema_gamut.y, 0.9 * cinema_gamut.z);
        let source_peak = max3(scene);
        if source_peak <= 0.0 || source_peak >= SHADOW_END {
            return self.encode(cinema_gamut);
        }

        let crosses_source_black = min3(scene) < 0.0;
        let rgb = self.matrix.transform(if crosses_source_black { clamp_negative_channels(scene) } else { scene });
        let minimum = min3(rgb);
        let peak = max3(rgb);
        if !crosses_source_black && (minimum >= 0.0 || peak <= 0.0) {
            return self.encode(cinema_gamut);
        }

        // Compress out-of-gamut shadows around a point between luma and the strongest channel.
        let luma = self.luma(rgb);
        let depth = max(0.0, -minimum) / max(0.0005, luma + 0.20 * peak);
        let corrected = move_to_luma(rgb, luma + 0.16 * (peak - luma), cmath::pow(1.0 + 0.5 * depth, -0.65));
        let adapted = (encode_log2(corrected.x), encode_log2(corrected.y), encode_log2(corrected.z));
        let weight = smooth_step((SHADOW_END - source_peak) / (0.7 * SHADOW_END));
        if weight == 1.0 {
            return adapted;
        }

        let original = self.encode(cinema_gamut);
        return (
            blend_codes(original.0, adapted.0, weight),
            blend_codes(original.1, adapted.1, weight),
            blend_codes(original.2, adapted.2, weight),
        );

        fn encode_log2(value: f64) -> u16 {
            to_code(log_curves::encode(LogCurve::CanonLog2, value))
        }
    }

    /// # Panics
    /// As [`RawOutputTransform::encode`].
    pub(crate) fn encode_r5c_bt2020_log2(&self, cinema_gamut: Vector3) -> (u16, u16, u16) {
        // Cinema Gamut lies close to BT.2020 for many hues and the compression there is narrower than the
        // general rule, so only bright compressed colours use it.
        if let Some(visible) = self.try_encode_visible(cinema_gamut, 0.0, 0.0, 0.0) {
            return visible;
        }

        const SHADOW_END: f64 = 0.75;
        const SHOULDER_START: f64 = 0.16;
        let encode_log2 = |value: Vector3| {
            (self.encode_channel(value.x), self.encode_channel(value.y), self.encode_channel(value.z))
        };
        let blend = |original: (u16, u16, u16), adjusted: (u16, u16, u16), weight: f64| {
            (
                blend_codes(original.0, adjusted.0, weight),
                blend_codes(original.1, adjusted.1, weight),
                blend_codes(original.2, adjusted.2, weight),
            )
        };

        let source_peak = max3(cinema_gamut);
        let source_minimum = min3(cinema_gamut);
        let linear = self.matrix.transform(cinema_gamut);
        let linear_minimum = min3(linear);
        if source_minimum >= 0.0 && linear_minimum >= 0.0 {
            return encode_log2(linear);
        }

        let mut output = self.encode(cinema_gamut);
        if source_peak <= 0.0 {
            return output;
        }

        // Signed Cinema Gamut shadows approach the destination after the source black point is applied.
        let crosses_black = source_minimum < 0.0;
        let shadow =
            if crosses_black { self.matrix.transform(clamp_negative_channels(cinema_gamut)) } else { linear };
        let peak = max3(shadow);
        if source_peak < SHADOW_END && (crosses_black || peak > 0.0) {
            let luma = self.luma(shadow);
            let minimum = min3(shadow);
            let depth = max(0.0, -minimum) / max(0.0005, luma + 0.20 * peak);
            let anchor = luma + 0.20 * (peak - luma);
            let compressed = move_to_luma(shadow, anchor, cmath::pow(1.0 + 1.5 * depth, -0.40));
            let weight = smooth_step((SHADOW_END - source_peak) / (0.7 * SHADOW_END));
            output = blend(output, encode_log2(compressed), weight);
        }

        // The brighter part of the signed destination can retain more of the direct channel response.
        if !crosses_black && source_peak > SHOULDER_START {
            let depth = -linear_minimum / max(0.0003, self.luma(linear));
            let weight = 0.75
                * smooth_step((source_peak - SHOULDER_START) / (0.7 * SHOULDER_START))
                * smooth_step(depth / 0.035);
            output = blend(output, encode_log2(linear), weight);
        }

        output
    }

    /// `bt709`: the output primaries are BT.709 (the caller passes `color_space == Bt709`).
    pub(crate) fn encode_r5c_log3(&self, cinema_gamut: Vector3, bt709: bool) -> (u16, u16, u16) {
        if let Some(measured) = self.try_encode_visible(cinema_gamut, 0.0, 0.0, 0.0) {
            return measured;
        }

        if cinema_gamut.x == cinema_gamut.y && cinema_gamut.y == cinema_gamut.z {
            let grey = encode_log3_channel(cinema_gamut.x);
            return (grey, grey, grey);
        }

        let peak = max3(cinema_gamut);
        if bt709 && peak <= 0.2 {
            // Positive BT.709 shadow nodes follow the matrix and transfer directly.
            let positive = self.matrix.transform(cinema_gamut);
            if positive.x >= 0.0 && positive.y >= 0.0 && positive.z >= 0.0 {
                return (
                    encode_log3_channel(positive.x),
                    encode_log3_channel(positive.y),
                    encode_log3_channel(positive.z),
                );
            }
        }

        // The fitted adjustment acts in the Log 3 toe and tapers away in brighter colours.
        let shadow = clamp((0.060 - peak) / (0.060 - 0.014), 0.0, 1.0);
        let source_luma = CINEMA_GAMUT_TO_XYZ.m21 * cinema_gamut.x
            + CINEMA_GAMUT_TO_XYZ.m22 * cinema_gamut.y
            + CINEMA_GAMUT_TO_XYZ.m23 * cinema_gamut.z;
        let floor = shadow * clamp(source_luma / 0.008, 0.0, 1.0);
        let adjust_negative = |channel: f64| channel + floor * max(0.0, -channel);
        let mut rgb = self.matrix.transform(Vector3::new(
            adjust_negative(cinema_gamut.x),
            adjust_negative(cinema_gamut.y),
            adjust_negative(cinema_gamut.z),
        ));
        let luma = self.rgb_to_xyz.m21 * rgb.x + self.rgb_to_xyz.m22 * rgb.y + self.rgb_to_xyz.m23 * rgb.z;
        let minimum = min3(rgb);
        let mut chroma = gamut_chroma(minimum, luma, if bt709 { 0.93 + 0.05 * shadow } else { 0.93 });
        if bt709 {
            chroma += (1.0 - chroma) * 0.25 * shadow;
        }
        if luma <= 0.0 {
            let destination_peak = max(0.0, max3(rgb));
            let desaturation =
                if bt709 { 0.4 } else { 0.3 * clamp((0.03 - destination_peak) / 0.03, 0.0, 1.0) };
            chroma *= 1.0 - desaturation * shadow;
        }

        rgb = move_to_luma(rgb, luma, chroma);
        if bt709 {
            rgb = self.adjust_bt709_log3_toe(cinema_gamut, peak, rgb);
        }
        (encode_log3_channel(rgb.x), encode_log3_channel(rgb.y), encode_log3_channel(rgb.z))
    }

    fn adjust_bt709_log3_toe(&self, scene: Vector3, peak: f64, output: Vector3) -> Vector3 {
        const CORRECTION_START: f64 = -0.0035;
        if peak <= CORRECTION_START || peak >= 0.09 {
            return output;
        }

        let destination = self.matrix.transform(scene);
        let minimum = min3(destination);
        if minimum >= 0.0 {
            return output;
        }

        // The measured shadow lift follows channel depth below the local black level.
        let luma = self.luma(destination);
        let negative_ceiling = min(0.0, max3(destination));
        let lift = self.luma(Vector3::new(
            max(0.0, negative_ceiling - destination.x),
            max(0.0, negative_ceiling - destination.y),
            max(0.0, negative_ceiling - destination.z),
        ));

        let positive = smooth_step((luma + 0.010) / 0.025);
        let brighter = smooth_step((peak - 0.002) / 0.024);
        let dark_weight = (1.0 - positive) * (1.0 - brighter);
        let light_weight = positive * (1.0 - brighter);
        let luminance_gain =
            0.2858309504730247 * dark_weight + 0.0014271915747286904 * light_weight + 0.8080109915332503 * brighter;
        let chroma_gain =
            -0.16068975097358207 * dark_weight - 0.025606248534065377 * light_weight + 0.22450100759565828 * brighter;
        // Preserve the deep signed shadows, then fade out again above the linear toe.
        let weight = smooth_step((peak - CORRECTION_START) / 0.004)
            * (1.0 - smooth_step((peak - 0.014) / 0.076))
            * (1.0 - smooth_step((luma.abs() - 0.025) / 0.055))
            * smooth_step(-minimum / 0.003);

        let adjust = |value: f64, channel: f64| {
            value + weight * (luminance_gain * lift + chroma_gain * clamp(channel - luma, -0.04, 0.04))
        };
        Vector3::new(
            adjust(output.x, destination.x),
            adjust(output.y, destination.y),
            adjust(output.z, destination.z),
        )
    }

    /// The DCI-P3 tables with a log output: Canon Log 2 when the gamma of the transform is Canon Log 2,
    /// Canon Log 3 otherwise.
    pub(crate) fn encode_r5c_dci_log(&self, cinema_gamut: Vector3) -> (u16, u16, u16) {
        let log2 = self.gamma == RawGamma::CanonLog2;
        let transfer = if log2 { LogCurve::CanonLog2 } else { LogCurve::CanonLog3 };
        let local = DciLog { transform: self, cinema_gamut, log2, transfer };
        if cinema_gamut.x == cinema_gamut.y && cinema_gamut.y == cinema_gamut.z {
            let neutral = local.encode_normalized(max(cinema_gamut.x, *R5C_DCI_LOG_NEGATIVE_LIMIT));
            return (neutral, neutral, neutral);
        }

        // Inside the gate the shadow fit below stays: on real footage it is closer than the plain matrix.
        if let Some(visible) = self.try_encode_visible(cinema_gamut, 0.0, 0.0, 0.0) {
            return visible;
        }

        const FULL_SHADOW_CORRECTION: f64 = 0.014;
        const END_SHADOW_CORRECTION: f64 = 0.20;
        let peak = max3(cinema_gamut);
        let source_minimum = min3(cinema_gamut);
        if peak > 0.0 && peak <= *R5C_DCI_LOG_TOE_END {
            // The first three positive lattice steps floor the signed source before CAT02 adaptation.
            if source_minimum < 0.0 {
                return local.encode_shadow(self.matrix.transform(clamp_negative_channels(cinema_gamut)));
            }

            // These steps retain a single negative red or green result after CAT02 adaptation.
            let adapted = self.matrix.transform(cinema_gamut);
            if adapted.z >= 0.0 && (adapted.x < 0.0) != (adapted.y < 0.0) {
                return local.encode_mapped(adapted);
            }
        }

        if peak < 0.0 {
            let negative_limit = *R5C_DCI_LOG_NEGATIVE_LIMIT;
            let adapted = self.matrix.transform(cinema_gamut);
            if adapted.x < 0.0 && adapted.y < 0.0 && adapted.z < 0.0 {
                let minimum_adapted = min3(adapted);
                if source_minimum >= negative_limit && minimum_adapted >= negative_limit {
                    return local.encode_mapped(adapted);
                }

                // Deep negative patches reach the shared floor when luma and multiple primaries cross it.
                let below_floor = i32::from(adapted.x < negative_limit)
                    + i32::from(adapted.y < negative_limit)
                    + i32::from(adapted.z < negative_limit);
                if below_floor >= 2 && self.luma(adapted) <= negative_limit {
                    let bottom = local.encode_normalized(negative_limit);
                    return (bottom, bottom, bottom);
                }
            }
        }

        let shadow =
            clamp((END_SHADOW_CORRECTION - peak) / (END_SHADOW_CORRECTION - FULL_SHADOW_CORRECTION), 0.0, 1.0);
        let source_luma = CINEMA_GAMUT_TO_XYZ.m21 * cinema_gamut.x
            + CINEMA_GAMUT_TO_XYZ.m22 * cinema_gamut.y
            + CINEMA_GAMUT_TO_XYZ.m23 * cinema_gamut.z;
        let floor = shadow * clamp(source_luma / 0.008, 0.0, 1.0);
        let adjust_negative = |channel: f64| channel + floor * max(0.0, -channel);
        let rgb = self.matrix.transform(Vector3::new(
            adjust_negative(cinema_gamut.x),
            adjust_negative(cinema_gamut.y),
            adjust_negative(cinema_gamut.z),
        ));
        let luma = self.rgb_to_xyz.m21 * rgb.x + self.rgb_to_xyz.m22 * rgb.y + self.rgb_to_xyz.m23 * rgb.z;
        let minimum = min3(rgb);
        let bright_knee = if log2 { 1.0 } else { 0.91 };
        let mut chroma = gamut_chroma(minimum, luma, bright_knee + (0.98 - bright_knee) * shadow);
        chroma += (1.0 - chroma) * 0.25 * shadow;
        if luma <= 0.0 {
            chroma *= 1.0 - 0.30 * shadow;
        }

        let output = local.encode_shadow(move_to_luma(rgb, luma, chroma));
        if !log2 && source_minimum >= 0.0 && minimum > 0.0 {
            local.refine_log3_highlights(rgb, luma, minimum, output)
        } else {
            output
        }
    }

    pub(crate) fn encode_r5c_dci(&self, cinema_gamut: Vector3) -> (u16, u16, u16) {
        // Colours with a channel under 3 % of the largest stay with the older fit: without that limit the table's
        // nodes get closer but developed frames get much worse (note 09, 4.14). The 3 % was picked on three clips
        // and checked on two others.
        if let Some(measured) = self.try_encode_visible(cinema_gamut, 0.0, 0.03, 0.0) {
            return measured;
        }

        if cinema_gamut.x == cinema_gamut.y && cinema_gamut.y == cinema_gamut.z {
            let neutral = r5c_output_color::encode_limited_dci(cinema_gamut.x);
            return (neutral, neutral, neutral);
        }

        let rgb = self.matrix.transform(cinema_gamut);
        let weights = Vector3::new(self.rgb_to_xyz.m21, self.rgb_to_xyz.m22, self.rgb_to_xyz.m23);
        let luma = weights.x * rgb.x + weights.y * rgb.y + weights.z * rgb.z;
        let minimum = min3(rgb);
        let compressed = move_to_luma(rgb, luma, gamut_chroma(minimum, luma, 0.93));
        let baseline = r5c_output_color::refine_dci(rgb, compressed, luma, weights);
        let refined = r5c_dci_gamut::refine(rgb, weights, luma, minimum, baseline);
        let restored = r5c_dci_gamut::restore_signed_highlight(rgb, luma, minimum, refined);
        r5c_dci_gamut::refine_warm_blue(cinema_gamut, rgb, luma, minimum, restored)
    }

    pub(crate) fn encode_r5c_canon709(&self, cinema_gamut: Vector3) -> (u16, u16, u16) {
        if let Some(measured) = self.try_encode_visible(cinema_gamut, 0.0, 0.0, 0.0) {
            return measured;
        }

        const FLOOR_FADE_START: f64 = 0.22;
        const FLOOR_FADE_END: f64 = 0.64;
        let minimum = min3(cinema_gamut);
        let peak = max3(cinema_gamut);
        if minimum == peak || minimum >= 0.0 || peak >= FLOOR_FADE_END {
            return self.encode_canon709(cinema_gamut);
        }

        // Negative Cinema Gamut primaries do not retain colour in Canon 709 shadows.
        if peak < 0.0 {
            return (0, 0, 0);
        }

        let floored = self.encode_canon709(clamp_negative_channels(cinema_gamut));
        if peak <= FLOOR_FADE_START {
            return floored;
        }

        let original = self.encode_canon709(cinema_gamut);
        let weight = smooth_step((FLOOR_FADE_END - peak) / (FLOOR_FADE_END - FLOOR_FADE_START));
        (
            blend_codes(original.0, floored.0, weight),
            blend_codes(original.1, floored.1, weight),
            blend_codes(original.2, floored.2, weight),
        )
    }

    fn encode_canon709(&self, cinema_gamut: Vector3) -> (u16, u16, u16) {
        if cinema_gamut.x == cinema_gamut.y && cinema_gamut.y == cinema_gamut.z {
            // Mixed colours use the gamut transform.
            let toned = to_code(canon709_tone(log_curves::encode(LogCurve::CanonLog2, 0.9 * cinema_gamut.x)));
            return (toned, toned, toned);
        }

        let rgb = self.matrix.transform(cinema_gamut);
        let weights = Vector3::new(self.rgb_to_xyz.m21, self.rgb_to_xyz.m22, self.rgb_to_xyz.m23);
        let luma = weights.x * rgb.x + weights.y * rgb.y + weights.z * rgb.z;
        let minimum = min3(rgb);
        let span = max3(rgb) - minimum;
        let highlight_saturation = 1.0 - 0.20 * clamp((luma - 0.5) / 3.0, 0.0, 1.0);
        let saturation = gamut_chroma(minimum, luma, 0.93) * highlight_saturation;
        let display = canon709_channels(move_to_luma(rgb, luma, saturation));
        let uncompressed = canon709_channels(move_to_luma(rgb, luma, highlight_saturation));
        let softened = canon709_channels(move_to_luma(rgb, luma, saturation * 0.8));
        let output = r5c_output_color::refine_canon709(
            (to_code(display.x), to_code(display.y), to_code(display.z)),
            uncompressed,
            softened,
            luma,
            span,
            weights,
        );
        let balanced = adjust_canon709_weak_blue(cinema_gamut, rgb, luma, minimum, output);
        adjust_canon709_warm_red(cinema_gamut, rgb, luma, minimum, balanced)
    }

    /// # Panics
    /// When the gamma of the transform is neither PQ nor HLG (the C# throws
    /// `ArgumentOutOfRangeException` from the default arm of `RawTransfer.EncodeHdrScene`).
    pub(crate) fn encode_r5c_hdr(&self, cinema_gamut: Vector3) -> (u16, u16, u16) {
        if let Some(measured) = self.try_encode_visible(cinema_gamut, 0.0, 0.0, 0.0) {
            return measured;
        }

        let mut cinema_gamut = cinema_gamut;
        let has_signed_shadow = min3(cinema_gamut) < 0.0 && max3(cinema_gamut) >= 0.0;
        // A visible HLG shadow uses the zero scene value for source channels below black.
        if self.gamma == RawGamma::Hlg && has_signed_shadow {
            cinema_gamut = clamp_negative_channels(cinema_gamut);
        }

        let mut rgb = self.matrix.transform(cinema_gamut);
        let mut output = self.encode_hdr_gamut(rgb);
        if self.gamma != RawGamma::Pq {
            return output;
        }

        if has_signed_shadow {
            rgb = self.matrix.transform(clamp_negative_channels(cinema_gamut));
            output = blend_video_levels(output, self.encode_hdr_gamut(rgb), 0.85);
        }

        // Near black, magenta outside the BT.2020 gamut retains more red and blue before clipping green.
        if rgb.x <= 0.0 || rgb.z <= 0.0 || rgb.y >= 0.0 || self.luma(rgb) <= 0.0 {
            return output;
        }

        let peak = max(rgb.x, rgb.z);
        let normalizer = max(0.0002, peak);
        let balance = min(rgb.x, rgb.z) / normalizer;
        let depth = -rgb.y / normalizer;
        let weight = clamp((balance - 0.10) / 0.40, 0.0, 1.0)
            * smooth_step((0.10 - peak) / (0.10 - 0.042))
            * smooth_step((depth - 0.05) / (0.24 - 0.05));
        return if weight == 0.0 { output } else { blend_video_levels(output, self.encode_hdr_channels(rgb), weight) };

        fn blend_video_levels(
            current: (u16, u16, u16),
            replacement: (u16, u16, u16),
            weight: f64,
        ) -> (u16, u16, u16) {
            (
                blend_codes(current.0, replacement.0, weight),
                blend_codes(current.1, replacement.1, weight),
                blend_codes(current.2, replacement.2, weight),
            )
        }
    }

    fn encode_hdr_gamut(&self, rgb: Vector3) -> (u16, u16, u16) {
        let mut rgb = rgb;
        let luma = self.luma(rgb);
        let minimum = min3(rgb);
        if luma > 0.0 && minimum < 0.0 {
            // Preserve part of the original chroma beyond the BT.2020 boundary before clipping.
            const RETAINED: f64 = 0.4;
            rgb = move_to_luma(rgb, luma, RETAINED + (1.0 - RETAINED) * luma / (luma - minimum));
        }

        self.encode_hdr_channels(rgb)
    }

    fn encode_hdr_channels(&self, rgb: Vector3) -> (u16, u16, u16) {
        (
            raw_transfer::encode_hdr_video_code(rgb.x, self.gamma),
            raw_transfer::encode_hdr_video_code(rgb.y, self.gamma),
            raw_transfer::encode_hdr_video_code(rgb.z, self.gamma),
        )
    }

    fn encode_channel(&self, scene: f64) -> u16 {
        if self.gamma == RawGamma::Canon709 {
            return to_code(canon709_signal(scene));
        }

        let look: Option<&MonotoneCurve> = match self.gamma {
            RawGamma::Cmt709 => Some(&CMT709),
            RawGamma::WideDr => Some(&WIDE_DR),
            RawGamma::Dci => Some(&DCI),
            _ => None,
        };
        if let Some(look) = look {
            return to_code(look.evaluate(log_curves::encode(LogCurve::CanonLog2, scene * 0.9)));
        }
        if matches!(self.gamma, RawGamma::Pq | RawGamma::Hlg) {
            return to_code(raw_transfer::encode_hdr_scene(scene, self.gamma));
        }
        if self.gamma == RawGamma::CanonLog2 {
            return to_code(log_curves::encode(LogCurve::CanonLog2, scene * 0.9));
        }

        // Canon Log 3, BT.709 and BT.2020 are left: gammas `encode_scene` knows.
        raw_transfer::encode_scene(scene, self.gamma, true, false)
    }
}

/// The local functions of the C# `EncodeR5CDciLog` and what they capture.
struct DciLog<'a> {
    transform: &'a RawOutputTransform,
    cinema_gamut: Vector3,
    log2: bool,
    transfer: LogCurve,
}

impl DciLog<'_> {
    fn encode_mapped(&self, rgb: Vector3) -> (u16, u16, u16) {
        (self.encode_normalized(rgb.x), self.encode_normalized(rgb.y), self.encode_normalized(rgb.z))
    }

    fn encode_normalized(&self, scene: f64) -> u16 {
        to_code(log_curves::encode(self.transfer, 0.9 * scene))
    }

    fn refine_log3_highlights(
        &self,
        linear: Vector3,
        luminance: f64,
        weakest: f64,
        baseline: (u16, u16, u16),
    ) -> (u16, u16, u16) {
        let log3_white = *R5C_DCI_LOG3_WHITE;
        let high = max3(linear);
        let peak = high / log3_white;
        if peak <= 0.79 {
            return baseline;
        }

        // Compress the upper chroma excursion towards the Log 3 code limit and
        // approach white when the scene luminance itself crosses that limit.
        let saturation = 1.0 - weakest / high;
        let mix = smooth_step((peak - 0.79) / 0.14) * smooth_step((saturation - 0.025) / 0.10);
        if mix == 0.0 {
            return baseline;
        }

        let light = luminance / log3_white;
        let level = min(light, 1.0)
            * (1.0 - 0.055 * smooth_step((peak - 1.06) / 1.12) * smooth_step((saturation - 0.19) / 0.60));
        let headroom = 1.0 - level;
        let excursion = (peak - level) / max(0.005, headroom);
        let maximum = if excursion < 0.80 {
            peak
        } else {
            level + headroom * (1.0 - 0.20 / (1.0 + (excursion - 0.80) / 0.32))
        };
        let gain = clamp((maximum - level) / max(0.0002, peak - light), 0.0, 1.0);
        let white_mix = smooth_step((light - 1.015) / 0.025);
        let blend = |channel: f64, original: u16| {
            let normalized = level + gain * (channel / log3_white - light);
            let scene = log3_white * (normalized + white_mix * (1.0 - normalized));
            let adjusted = self.encode_normalized(scene);
            to_u16((f64::from(original) + mix * code_difference(adjusted, original) + 0.5).floor())
        };
        (blend(linear.x, baseline.0), blend(linear.y, baseline.1), blend(linear.z, baseline.2))
    }

    fn encode_shadow(&self, mapped: Vector3) -> (u16, u16, u16) {
        let baseline = self.encode_mapped(mapped);
        let (red, green) = (self.cinema_gamut.x, self.cinema_gamut.y);
        if red < 0.0 || green < 0.0 {
            let primary = self.refine_shadow_primary(baseline);
            return if self.log2 { self.refine_log2_shadow_primary(primary) } else { primary };
        }

        let intensity = red + green;
        if self.cinema_gamut.z >= 0.0 || intensity <= 0.001 || intensity >= 0.066 {
            return baseline;
        }

        // A negative Cinema Gamut blue contributes no light in this range. The red/green
        // balance sets the measured chroma and luminance adjustment before white adaptation.
        let ratio = red / intensity;
        let inverse = 1.0 - ratio;
        let (green_weight, mixed_weight, red_weight) = (inverse * inverse, 2.0 * ratio * inverse, ratio * ratio);
        let adapted = self.transform.matrix.transform(Vector3::new(
            red + intensity * (green_weight * 0.125006 - mixed_weight * 0.170948 - red_weight * 0.033901),
            green + intensity * (-green_weight * 0.361169 + mixed_weight * 0.056799 + red_weight * 0.007588),
            intensity * (green_weight * 0.127508 + mixed_weight * 0.100753 + red_weight * 0.015690),
        ));
        let mix = smooth_step((intensity - 0.001) / 0.0025) * smooth_step((0.066 - intensity) / 0.032);
        self.blend_shadow(baseline, adapted, mix)
    }

    fn refine_shadow_primary(&self, baseline: (u16, u16, u16)) -> (u16, u16, u16) {
        let matrix = &self.transform.matrix;
        let positive = clamp_negative_channels(self.cinema_gamut);
        let green = positive.y >= positive.z;
        let dominant = if green { positive.y } else { positive.z };
        let correction_end = if green { 0.047 } else { 0.016 };
        if dominant <= 0.001 || dominant >= correction_end || dominant <= positive.x {
            return baseline;
        }

        let secondary_ratio = (positive.x + positive.y + positive.z - dominant) / dominant;
        if secondary_ratio >= 0.15 {
            return baseline;
        }

        // Use the measured direction of the dominant primary while retaining CAT02 for
        // the other contributions. The correction fades as the colour moves off that ray.
        let column = if green {
            Vector3::new(matrix.m12, matrix.m22, matrix.m32)
        } else {
            Vector3::new(matrix.m13, matrix.m23, matrix.m33)
        };
        let primary = if green { Vector3::new(-0.149, 0.861, -0.036) } else { Vector3::new(0.028, -0.075, 1.041) };
        let adapted = matrix.transform(positive);
        let full_correction = if green { 0.020 } else { 0.0055 };
        let mix = smooth_step((dominant - 0.001) / 0.0025)
            * smooth_step((correction_end - dominant) / (correction_end - full_correction))
            * smooth_step((0.15 - secondary_ratio) / 0.105);
        self.blend_shadow(
            baseline,
            Vector3::new(
                adapted.x + (primary.x - column.x) * dominant,
                adapted.y + (primary.y - column.y) * dominant,
                adapted.z + (primary.z - column.z) * dominant,
            ),
            mix,
        )
    }

    fn refine_log2_shadow_primary(&self, baseline: (u16, u16, u16)) -> (u16, u16, u16) {
        // With signed Cinema input near a primary, the measured Log 2 response
        // follows the positive channels independently of the negative channel depth.
        const END: f64 = 0.39;
        let positive = clamp_negative_channels(self.cinema_gamut);
        let dominant = max3(positive);
        if dominant <= 0.0 || dominant >= END {
            return baseline;
        }

        let red = dominant == positive.x;
        let green = !red && dominant == positive.y;
        let start = if green { 0.016 } else { 0.0035 };
        let full = if green { 0.075 } else { 0.12 };
        let limit = if green { 0.36 } else { 0.50 };
        let secondary = positive.x + positive.y + positive.z - dominant;
        let ratio = secondary / dominant;
        if dominant <= start || ratio >= limit {
            return baseline;
        }

        let source_primary = if red {
            Vector3::new(dominant, 0.0, 0.0)
        } else if green {
            Vector3::new(0.0, dominant, 0.0)
        } else {
            Vector3::new(0.0, 0.0, dominant)
        };
        let remaining = self.transform.matrix.transform(Vector3::new(
            positive.x - source_primary.x,
            positive.y - source_primary.y,
            positive.z - source_primary.z,
        ));
        let response = if red {
            Vector3::new(1.60, -0.110, 0.010)
        } else if green {
            Vector3::new(-0.144, 0.846, -0.0346)
        } else {
            Vector3::new(0.026, -0.075, 1.043)
        };
        let companion = if red { secondary } else { 0.0 };
        let proposed = Vector3::new(
            remaining.x + response.x * dominant + 0.26 * companion,
            remaining.y + response.y * dominant - 0.19 * companion,
            remaining.z + response.z * dominant + 0.034 * companion,
        );
        let mix = smooth_step((dominant - start) / start)
            * smooth_step((END - dominant) / (END - full))
            * smooth_step((limit - ratio) / (0.7 * limit));
        self.blend_shadow(baseline, proposed, mix)
    }

    fn blend_shadow(&self, baseline: (u16, u16, u16), adapted: Vector3, mix: f64) -> (u16, u16, u16) {
        let blend = |code: u16, proposed: f64| {
            let scene = log_curves::decode(self.transfer, f64::from(code) / U16_MAX) / 0.9;
            self.encode_normalized(scene + mix * (proposed - scene))
        };
        (blend(baseline.0, adapted.x), blend(baseline.1, adapted.y), blend(baseline.2, adapted.z))
    }
}

/// `Math.Min(rgb.X, Math.Min(rgb.Y, rgb.Z))`.
fn min3(rgb: Vector3) -> f64 {
    min(rgb.x, min(rgb.y, rgb.z))
}

/// `Math.Max(rgb.X, Math.Max(rgb.Y, rgb.Z))`.
fn max3(rgb: Vector3) -> f64 {
    max(rgb.x, max(rgb.y, rgb.z))
}

/// `first - second` of two codes as the C# computes it (in `int`), as a double.
fn code_difference(first: u16, second: u16) -> f64 {
    f64::from(i32::from(first) - i32::from(second))
}

/// The C# local functions `Blend` / `Mix`:
/// `(ushort)Math.Floor(original + (adjusted - original) * weight + 0.5)`.
fn blend_codes(original: u16, adjusted: u16, weight: f64) -> u16 {
    to_u16((f64::from(original) + code_difference(adjusted, original) * weight + 0.5).floor())
}

/// `ReadOnlySpan<double>.BinarySearch(value)`: the index of an equal element, or the bitwise
/// complement of the index of the first larger one. Not-a-number sorts below every number, as
/// `double.CompareTo` has it.
fn binary_search(span: &[f64], value: f64) -> i32 {
    fn compare_to(this: f64, other: f64) -> i32 {
        if this < other {
            -1
        } else if this > other {
            1
        } else if this == other {
            0
        } else if this.is_nan() {
            if other.is_nan() { 0 } else { -1 }
        } else {
            1
        }
    }

    let mut lo = 0_i32;
    let mut hi = span.len() as i32 - 1;
    while lo <= hi {
        let i = ((hi as u32 + lo as u32) >> 1) as i32;
        let c = compare_to(value, span[i as usize]);
        if c == 0 {
            return i;
        } else if c > 0 {
            lo = i + 1;
        } else {
            hi = i - 1;
        }
    }
    !lo
}

fn evaluate_linear_tone(scene: f64, axis: &[f64], tone: &[u16]) -> f64 {
    let coordinate = clamp(scene, axis[0], axis[axis.len() - 1]);
    let node = binary_search(axis, coordinate);
    if node >= 0 {
        return f64::from(tone[node as usize]);
    }

    let right = !node;
    let left = right - 1;
    let fraction = (coordinate - axis[left as usize]) / (axis[right as usize] - axis[left as usize]);
    f64::from(tone[left as usize]) + code_difference(tone[right as usize], tone[left as usize]) * fraction
}

fn chroma_distance(rgb: Vector3, luma: f64) -> f64 {
    max((rgb.x - luma).abs(), max((rgb.y - luma).abs(), (rgb.z - luma).abs()))
}

fn smooth_step(progress: f64) -> f64 {
    let x = clamp(progress, 0.0, 1.0);
    x * x * (3.0 - 2.0 * x)
}

fn evaluate_neutral_tone(reflectance: f64, tone: &[u16]) -> f64 {
    let position = clamp(log_curves::encode(LogCurve::CanonLog2, reflectance), 0.0, 1.0) * (tone.len() as i32 - 1) as f64;
    let left = (position as i32).min(tone.len() as i32 - 2);
    (f64::from(tone[left as usize])
        + code_difference(tone[left as usize + 1], tone[left as usize]) * (position - f64::from(left)))
        / U16_MAX
}

// Keep negative source channels from contributing colour in the black toe.
fn clamp_negative_channels(rgb: Vector3) -> Vector3 {
    Vector3::new(max(0.0, rgb.x), max(0.0, rgb.y), max(0.0, rgb.z))
}

fn encode_r5c_sdr_channel(scene: f64) -> u16 {
    // Continuous junction from ITU-R BT.2020-2 Table 4, measured in both R5 C SDR profiles.
    const ALPHA: f64 = 1.09929682680944;
    const BETA: f64 = 0.018053968510807;
    let signal = if scene < BETA { 4.5 * scene } else { ALPHA * cmath::pow(scene, 0.45) - (ALPHA - 1.0) };
    to_code(signal)
}

fn encode_log3_channel(scene: f64) -> u16 {
    to_code(log_curves::encode(LogCurve::CanonLog3, 0.9 * scene))
}

fn adjust_canon709_weak_blue(
    cinema_gamut: Vector3,
    rgb: Vector3,
    luma: f64,
    minimum: f64,
    output: (u16, u16, u16),
) -> (u16, u16, u16) {
    const LOW: f64 = 0.035;
    const HIGH: f64 = 2.9;
    if luma <= LOW
        || luma >= HIGH
        || minimum != rgb.z
        || rgb.z <= 0.0
        || cinema_gamut.x <= 0.0
        || cinema_gamut.y <= 0.0
        || cinema_gamut.z <= 0.0
    {
        return output;
    }

    let output_blue = i32::from(output.2);
    let warmth = cmath::log2(max(0.0003, rgb.x) / max(0.0003, rgb.y));
    let relative_blue = rgb.z / luma;
    let mut weight = smooth_step((luma - LOW) / (LOW * 0.69))
        * smooth_step((HIGH - luma) / (HIGH * 0.42))
        * smooth_step((warmth + 0.18) / 0.43)
        * smooth_step((2.6 - warmth) / 0.52)
        * smooth_step((0.75 - relative_blue) / 0.27)
        * smooth_step((relative_blue - 0.06) / 0.13)
        * smooth_step(f64::from(output_blue - 100) / 2500.0)
        * smooth_step(f64::from(60000 - output_blue) / 6000.0);
    // Preserve the established response in low-light colours with nearly equal red and green.
    let lit = smooth_step((luma - 0.10) / 0.10);
    let warm = smooth_step((warmth - 0.30) / 0.50);
    weight *= 1.0 - (1.0 - lit) * (1.0 - warm);
    if weight == 0.0 {
        return output;
    }

    let hue = clamp(warmth, -0.2, 2.5) / 1.35;
    let exposure = clamp(cmath::log2(luma / 0.29), -3.0, 3.0) / 2.0;
    let blue = clamp(relative_blue, 0.0, 1.0);
    let signal = f64::from(output.2) / 40000.0;
    // The measured weak-blue channel crosses from a lift to a reduction with light and colour balance.
    let correction = -0.9346188547 - 0.3983009639 * hue - 1.4621834057 * exposure + 0.8439018640 * blue
        - 0.8104780081 * signal
        + 2.4922726988 * hue * hue
        + 2.2626742266 * hue * exposure
        - 5.1879274028 * hue * blue
        + 1.9818093743 * hue * signal
        - 0.0386791432 * exposure * exposure
        + 2.2330696765 * exposure * blue
        - 0.8820156582 * exposure * signal
        + 13.2430715727 * blue * blue
        - 4.4577078808 * blue * signal
        - 1.8515690838 * signal * signal;
    let code = f64::from(output.2) + 1024.0 * clamp(weight * correction, -3.15, 3.15);
    (output.0, output.1, to_u16(clamp((code + 0.5).floor(), 0.0, U16_MAX)))
}

fn adjust_canon709_warm_red(
    cinema_gamut: Vector3,
    rgb: Vector3,
    luma: f64,
    minimum: f64,
    output: (u16, u16, u16),
) -> (u16, u16, u16) {
    const LOW: f64 = 0.22;
    const HIGH: f64 = 3.3;
    if luma <= LOW
        || luma >= HIGH
        || minimum != rgb.z
        || rgb.x <= rgb.y
        || rgb.z <= 0.0
        || cinema_gamut.x <= 0.0
        || cinema_gamut.y <= 0.0
        || cinema_gamut.z <= 0.0
    {
        return output;
    }

    let warmth = cmath::log2(max(0.0003, rgb.x) / max(0.0003, rgb.y));
    let relative_blue = rgb.z / luma;
    let weight = smooth_step((luma - LOW) / (LOW * 0.65))
        * smooth_step((HIGH - luma) / 1.12)
        * smooth_step((warmth - 0.02) / 0.55)
        * smooth_step((2.8 - warmth) / 0.60)
        * smooth_step((relative_blue - 0.04) / 0.13)
        * smooth_step((0.80 - relative_blue) / 0.23)
        * smooth_step(f64::from(i32::from(u16::MAX) - i32::from(output.0)) / 1000.0);
    if weight == 0.0 {
        return output;
    }

    let hue = clamp(warmth, 0.0, 2.5) / 1.4;
    let exposure = clamp(cmath::log2(luma / 0.45), -3.0, 2.5) / 2.0;
    let blue = clamp(relative_blue, 0.0, 1.0);
    let signal = f64::from(output.0) / U16_MAX;
    // The response tapers at the red rail and the positive gamut boundary.
    let correction = -2.1852958869 + 2.6694164824 * hue + 2.7239446632 * exposure + 2.5994542402 * blue
        - 1.9838021393 * signal
        - 1.5200920197 * hue * hue
        - 5.1149324089 * hue * exposure
        + 4.7294414267 * hue * blue
        + 2.5287125779 * hue * signal
        - 1.0105786862 * exposure * exposure
        + 2.5058381726 * exposure * blue
        + 2.9486462167 * exposure * signal
        - 4.0011375677 * blue * blue
        + 4.6871696281 * blue * signal
        - 1.7426039095 * signal * signal;
    let code = f64::from(output.0) + 1024.0 * clamp(weight * correction, -3.8, 3.8);
    (to_u16(clamp((code + 0.5).floor(), 0.0, U16_MAX)), output.1, output.2)
}

fn canon709_channels(rgb: Vector3) -> Vector3 {
    Vector3::new(canon709_signal(rgb.x), canon709_signal(rgb.y), canon709_signal(rgb.z))
}

fn canon709_signal(channel: f64) -> f64 {
    canon709_tone(log_curves::encode(LogCurve::CanonLog2, channel * 0.9))
}

/// The Canon 709 tone curve: a logistic function of the Canon Log 2 code, clipped to the code range. It
/// meets every neutral node of the camera maker's table within one 16-bit code (note 09, section 4.7).
pub(crate) fn canon709_tone(log2_code: f64) -> f64 {
    min(canon709_curve(log2_code), 1.0)
}

/// The same curve without the clip at code 1: at the brightest input it ends at 1.0336, and the look works
/// against that white before the result is packed (note 09, 4.14).
pub(crate) fn canon709_curve(log2_code: f64) -> f64 {
    const FLOOR: f64 = -0.038076;
    const CEILING: f64 = 1.038661;
    const STEEPNESS: f64 = 9.28559;
    const CENTRE: f64 = 0.424053;
    max(FLOOR + (CEILING - FLOOR) / (1.0 + cmath::exp(-STEEPNESS * (log2_code - CENTRE))), 0.0)
}

/// `knee` is 0.93 in the C# default.
fn gamut_chroma(minimum: f64, luma: f64, knee: f64) -> f64 {
    // The shoulder compresses toward neutral near the gamut boundary.
    if luma > 0.0 {
        let distance = (luma - minimum) / luma;
        if distance > knee {
            return (1.0 - (1.0 - knee) / (1.0 + (distance - knee) / (1.0 - knee))) / distance;
        }
    }

    1.0
}

fn move_to_luma(rgb: Vector3, luma: f64, chroma: f64) -> Vector3 {
    Vector3::new(luma + (rgb.x - luma) * chroma, luma + (rgb.y - luma) * chroma, luma + (rgb.z - luma) * chroma)
}

fn preserve_wide_dr_chroma(rgb: Vector3, minimum: f64, luma: f64, chroma: f64) -> f64 {
    // Saturated primaries retain more chroma in Wide DR beyond the BT.709 gamut.
    // The transition starts at the gamut boundary and leaves close-to-neutral values alone.
    let peak = max3(rgb);
    let spread = peak - minimum;
    let primary_bias = (0.50 * max(0.0, rgb.x - max(rgb.y, rgb.z))
        + 0.68 * max(0.0, rgb.y - max(rgb.x, rgb.z))
        + 0.55 * max(0.0, rgb.z - max(rgb.x, rgb.y)))
        / spread;
    let t = min(1.0, -minimum / (0.50 * luma));
    chroma + (1.0 - chroma) * primary_bias * t * t * (3.0 - 2.0 * t)
}

/// `strength` is 4.0 in the C# default.
fn apply_bt709_highlight_shoulder(rgb: Vector3, luma: f64, strength: f64) -> Vector3 {
    let peak = max3(rgb);
    const KNEE: f64 = 0.78;
    if peak <= KNEE {
        return rgb;
    }

    // Move saturated highlights toward a luminance-weighted median before the display transfer.
    // The compression leaves neutral highlights and lower exposures on the original curve.
    let minimum = min3(rgb);
    let median = rgb.x + rgb.y + rgb.z - peak - minimum;
    let anchor = 0.6 * median + 0.4 * luma;
    let shoulder = strength * cmath::pow(peak - KNEE, 1.5);
    let compress = |channel: f64| {
        anchor + (channel - anchor) / (1.0 + shoulder * (if channel > anchor { 1.3 } else { 1.0 }))
    };
    Vector3::new(compress(rgb.x), compress(rgb.y), compress(rgb.z))
}

fn apply_wide_dr_chroma(red: u16, green: u16, blue: u16) -> (u16, u16, u16) {
    const SCALE: f64 = 1.0 / U16_MAX;
    let (r, g, b) = (f64::from(red) * SCALE, f64::from(green) * SCALE, f64::from(blue) * SCALE);
    let luma = 0.21264 * r + 0.71517 * g + 0.07219 * b;
    let span = max(r, max(g, b)) - min(r, min(g, b));
    let fade = clamp((0.45 - span) / 0.23, 0.0, 1.0);

    // Fit the mid-gamut chroma residual with a neutral-preserving correction.
    // Fade it out toward the gamut boundary, where the fit is less reliable.
    let (rg, bg) = ((r - g) * fade, (b - g) * fade);
    (
        to_code(r + (0.11357 - 0.32337 * luma) * rg + (-0.01970 + 0.11134 * luma) * bg),
        to_code(g + (-0.02750 + 0.03393 * luma) * rg + (-0.00964 + 0.06283 * luma) * bg),
        to_code(b + (-0.00293 - 0.03947 * luma) * rg + (0.04998 + 0.05038 * luma) * bg),
    )
}

fn to_code(value: f64) -> u16 {
    to_u16(clamp(value * U16_MAX + 0.5, 0.0, U16_MAX))
}

fn create_cat02(source: Chromaticity, destination: Chromaticity) -> Result<Matrix3x3> {
    let cone = Matrix3x3::new(0.7328, 0.4296, -0.1624, -0.7036, 1.6975, 0.0061, 0.0030, 0.0136, 0.9834);
    let from = cone.transform(source.to_xyz_with_unit_luminance());
    let to = cone.transform(destination.to_xyz_with_unit_luminance());
    Ok(cone.invert()?.multiply(Matrix3x3::diagonal(to.x / from.x, to.y / from.y, to.z / from.z)).multiply(cone))
}

/// Shared readers for the reference points generated by the .NET colour engine.
#[cfg(test)]
pub(super) mod oracle_support {
    use std::path::{Path, PathBuf};

    use rayon::prelude::*;

    use super::Vector3;

    /// The folder with the oracle's files, or `None` (with a printed note) when it is missing.
    pub(crate) fn oracle_folder() -> Option<PathBuf> {
        crate::support::test_support::reference_folder("color-raw/data")
    }

    pub(crate) fn read_doubles(folder: &Path, name: &str) -> Vec<f64> {
        let bytes = std::fs::read(folder.join(name)).unwrap_or_else(|error| panic!("{name}: {error}"));
        bytes.chunks_exact(8).map(|chunk| f64::from_le_bytes(chunk.try_into().unwrap())).collect()
    }

    pub(crate) fn read_words(folder: &Path, name: &str) -> Vec<u16> {
        let bytes = std::fs::read(folder.join(name)).unwrap_or_else(|error| panic!("{name}: {error}"));
        bytes.chunks_exact(2).map(|chunk| u16::from_le_bytes(chunk.try_into().unwrap())).collect()
    }

    pub(crate) fn read_points(folder: &Path, name: &str) -> Vec<Vector3> {
        read_doubles(folder, name).chunks_exact(3).map(|point| Vector3::new(point[0], point[1], point[2])).collect()
    }

    /// Compares the codes of `encode` on `points` with the file `name` (three little-endian words per
    /// point); prints the count and the first differences and returns the number of points that differ.
    pub(crate) fn compare_codes(
        folder: &Path,
        name: &str,
        points: &[Vector3],
        encode: &(dyn Fn(Vector3) -> (u16, u16, u16) + Sync),
    ) -> usize {
        let expected = read_words(folder, name);
        assert_eq!(points.len() * 3, expected.len(), "{name}: length");
        let actual: Vec<(u16, u16, u16)> = points.par_iter().map(|point| encode(*point)).collect();
        let mut mismatches = 0;
        for (index, codes) in actual.iter().enumerate() {
            let wanted = (expected[index * 3], expected[index * 3 + 1], expected[index * 3 + 2]);
            if *codes != wanted {
                mismatches += 1;
                if mismatches <= 5 {
                    println!("{name}: point {index} {:?}: C# {wanted:?}, Rust {codes:?}", points[index]);
                }
            }
        }

        println!("{name}: {} points, {mismatches} mismatches", points.len());
        mismatches
    }
}

#[cfg(test)]
mod oracle_tests {
    use rayon::prelude::*;

    use super::oracle_support::{compare_codes, oracle_folder, read_doubles, read_points, read_words};
    use super::*;

    const SIZE: usize = 33;
    const SPACES: [RawColorSpace; 3] = [RawColorSpace::Bt709, RawColorSpace::Bt2020, RawColorSpace::DciP3];
    const GAMMAS: [RawGamma; 10] = [
        RawGamma::CanonLog2,
        RawGamma::CanonLog3,
        RawGamma::WideDr,
        RawGamma::Bt709,
        RawGamma::Dci,
        RawGamma::Bt2020,
        RawGamma::Pq,
        RawGamma::Hlg,
        RawGamma::Cmt709,
        RawGamma::Canon709,
    ];

    fn transform(space: RawColorSpace, gamma: RawGamma) -> RawOutputTransform {
        RawOutputTransform::new(space, gamma).unwrap()
    }

    /// The lattice of `RawProfileLut.Generate`: blue outermost, red innermost.
    fn lattice(axis_value: impl Fn(usize) -> f64) -> Vec<Vector3> {
        let axis: Vec<f64> = (0..SIZE).map(axis_value).collect();
        let mut points = Vec::with_capacity(SIZE * SIZE * SIZE);
        for blue in &axis {
            for green in &axis {
                for red in &axis {
                    points.push(Vector3::new(*red, *green, *blue));
                }
            }
        }
        points
    }

    /// The extra points of the oracle (its `Extras`): fixed levels, then a 64-bit LCG.
    fn extras() -> Vec<Vector3> {
        let mut points = Vec::new();
        for level in [0.0, -0.5, -0.02, -0.001, 0.0005, 0.01, 0.18, 0.5, 1.0, 2.5, 8.0, 16.0, 70.0, 500.0] {
            points.push(Vector3::new(level, level, level));
            points.push(Vector3::new(level, 0.0, 0.0));
            points.push(Vector3::new(0.0, level, 0.0));
            points.push(Vector3::new(0.0, 0.0, level));
            points.push(Vector3::new(level, level, 0.0));
            points.push(Vector3::new(0.0, level, level));
            points.push(Vector3::new(level, 0.0, level));
            points.push(Vector3::new(level, -level, 0.25 * level));
        }

        let mut state = 0x243F_6A88_85A3_08D3_u64;
        let mut next = || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (state >> 11) as f64 * (1.0 / 9007199254740992.0)
        };
        for index in 0..6000 {
            let (a, b, c) = (next(), next(), next());
            points.push(match index % 6 {
                0 => Vector3::new(a * 1.3 - 0.1, b * 1.3 - 0.1, c * 1.3 - 0.1),
                1 => Vector3::new(a * a * a * 60.0 - 0.02, b * b * b * 60.0 - 0.02, c * c * c * 60.0 - 0.02),
                2 => Vector3::new((a - 0.5) * 0.05, (b - 0.5) * 0.05, (c - 0.5) * 0.05),
                3 => {
                    let level = a * a * 4.0;
                    Vector3::new(level, level + (b - 0.5) * 0.02, level + (c - 0.5) * 0.02)
                }
                4 => Vector3::new(a * a * 0.4 - 0.01, b * b * 0.4 - 0.01, c * c * 0.4 - 0.01),
                _ => Vector3::new(a * a * 300.0 - 3.0, b * b * 300.0 - 3.0, c * c * 300.0 - 3.0),
            });
        }
        points
    }

    fn bits(points: &[Vector3]) -> Vec<[u64; 3]> {
        points.iter().map(|point| [point.x.to_bits(), point.y.to_bits(), point.z.to_bits()]).collect()
    }

    /// The scene values of the oracle for a gamma (its `PointsFor`), built here and checked against
    /// its files bit for bit.
    struct Points {
        log: Vec<Vector3>,
        pq: Vec<Vector3>,
        hlg: Vec<Vector3>,
    }

    impl Points {
        fn load(folder: &std::path::Path) -> Points {
            let mut log =
                lattice(|i| log_curves::decode(LogCurve::CanonLog2, i as f64 / (SIZE as f64 - 1.0)) / 0.9);
            log.extend(extras());
            let pq = lattice(|i| raw_transfer::decode_hdr_video_code((i as i32) << 11, RawGamma::Pq).unwrap());
            let hlg = lattice(|i| raw_transfer::decode_hdr_video_code((i as i32) << 11, RawGamma::Hlg).unwrap());
            assert_eq!(bits(&read_points(folder, "points-log.bin")), bits(&log), "points-log.bin");
            assert_eq!(bits(&read_points(folder, "points-pq.bin")), bits(&pq), "points-pq.bin");
            assert_eq!(bits(&read_points(folder, "points-hlg.bin")), bits(&hlg), "points-hlg.bin");
            Points { log, pq, hlg }
        }

        fn of(&self, gamma: RawGamma) -> Vec<Vector3> {
            match gamma {
                RawGamma::Pq => [self.pq.as_slice(), self.log.as_slice()].concat(),
                RawGamma::Hlg => [self.hlg.as_slice(), self.log.as_slice()].concat(),
                _ => self.log.clone(),
            }
        }
    }

    #[test]
    fn the_struct_can_be_shared_between_threads() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<RawOutputTransform>();
    }

    #[test]
    fn the_constructor_rejects_cinema_gamut() {
        assert!(matches!(
            RawOutputTransform::new(RawColorSpace::CinemaGamut, RawGamma::CanonLog2),
            Err(Error::ArgumentOutOfRange(_))
        ));
    }

    /// `Encode` for every pair the constructor accepts.
    #[test]
    fn encode_matches_the_csharp_oracle() {
        let Some(folder) = oracle_folder() else {
            return;
        };
        let points = Points::load(&folder);
        let mut mismatches = 0;
        for space in SPACES {
            for gamma in GAMMAS {
                let transform = transform(space, gamma);
                let name = format!("encode-{space:?}-{gamma:?}.bin");
                mismatches += compare_codes(&folder, &name, &points.of(gamma), &|scene| transform.encode(scene));
            }
        }
        assert_eq!(0, mismatches);
    }

    /// The R5 C encoders, for the pairs `RawProfileLut` uses them with.
    #[test]
    fn the_r5c_encoders_match_the_csharp_oracle() {
        let Some(folder) = oracle_folder() else {
            return;
        };
        let points = Points::load(&folder);
        let log = &points.log;
        let mut mismatches = 0;

        let bt709 = transform(RawColorSpace::Bt709, RawGamma::Bt709);
        mismatches += compare_codes(&folder, "r5c-bt709.bin", log, &|scene| bt709.encode_r5c_bt709(scene));
        let bt2020 = transform(RawColorSpace::Bt2020, RawGamma::Bt2020);
        mismatches += compare_codes(&folder, "r5c-bt2020-sdr.bin", log, &|scene| bt2020.encode_r5c_bt2020_sdr(scene));
        let bt709_log2 = transform(RawColorSpace::Bt709, RawGamma::CanonLog2);
        mismatches +=
            compare_codes(&folder, "r5c-bt709-log2.bin", log, &|scene| bt709_log2.encode_r5c_bt709_log2(scene));
        let bt2020_log2 = transform(RawColorSpace::Bt2020, RawGamma::CanonLog2);
        mismatches +=
            compare_codes(&folder, "r5c-bt2020-log2.bin", log, &|scene| bt2020_log2.encode_r5c_bt2020_log2(scene));

        for space in [RawColorSpace::Bt709, RawColorSpace::Bt2020] {
            let log3 = transform(space, RawGamma::CanonLog3);
            mismatches += compare_codes(&folder, &format!("r5c-log3-{space:?}.bin"), log, &|scene| {
                log3.encode_r5c_log3(scene, space == RawColorSpace::Bt709)
            });

            // As RawProfileLut.GenerateR5CWideDr.
            let wide_dr = transform(space, RawGamma::WideDr);
            const FIRST_TONE_NODE_ABOVE_TOE: usize = 4;
            let mut tone_axis = vec![0.0; SIZE - FIRST_TONE_NODE_ABOVE_TOE + 1];
            let mut neutral_tone = vec![0_u16; tone_axis.len()];
            neutral_tone[0] = r5c_output_color::pack_wide_dr_video_level(0);
            for node in FIRST_TONE_NODE_ABOVE_TOE..SIZE {
                let index = node - FIRST_TONE_NODE_ABOVE_TOE + 1;
                let reflectance =
                    log_curves::decode(LogCurve::CanonLog2, node as f64 / (SIZE as f64 - 1.0)) / 0.9;
                tone_axis[index] = reflectance;
                let neutral = Vector3::new(reflectance, reflectance, reflectance);
                neutral_tone[index] = r5c_output_color::pack_wide_dr_video_level(wide_dr.encode(neutral).0);
            }
            let wanted_axis = read_doubles(&folder, &format!("r5c-wide-dr-{space:?}-axis.bin"));
            assert_eq!(
                wanted_axis.iter().map(|value| value.to_bits()).collect::<Vec<_>>(),
                tone_axis.iter().map(|value| value.to_bits()).collect::<Vec<_>>()
            );
            assert_eq!(read_words(&folder, &format!("r5c-wide-dr-{space:?}-tone.bin")), neutral_tone);
            mismatches += compare_codes(&folder, &format!("r5c-wide-dr-{space:?}.bin"), log, &|scene| {
                wide_dr.encode_r5c_wide_dr(scene, space, &tone_axis, &neutral_tone)
            });
        }

        {
            // As RawProfileLut.GenerateR5CCmt709.
            let cmt709 = transform(RawColorSpace::Bt709, RawGamma::Cmt709);
            let mut tone_axis = vec![0.0; SIZE];
            let mut neutral_tone = vec![0_u16; SIZE];
            let mut previous = 0_u16;
            for i in 0..SIZE {
                let reflectance = log_curves::decode(LogCurve::CanonLog2, i as f64 / (SIZE as f64 - 1.0)) / 0.9;
                tone_axis[i] = reflectance;
                let neutral = Vector3::new(reflectance, reflectance, reflectance);
                previous = previous.max(r5c_output_color::refine_cmt709(neutral, cmt709.encode(neutral)).0);
                neutral_tone[i] = previous;
            }
            let wanted_axis = read_doubles(&folder, "r5c-cmt709-axis.bin");
            assert_eq!(
                wanted_axis.iter().map(|value| value.to_bits()).collect::<Vec<_>>(),
                tone_axis.iter().map(|value| value.to_bits()).collect::<Vec<_>>()
            );
            assert_eq!(read_words(&folder, "r5c-cmt709-tone.bin"), neutral_tone);
            mismatches += compare_codes(&folder, "r5c-cmt709.bin", log, &|scene| {
                cmt709.encode_r5c_cmt709(scene, &tone_axis, &neutral_tone)
            });
        }

        let canon709 = transform(RawColorSpace::Bt709, RawGamma::Canon709);
        mismatches += compare_codes(&folder, "r5c-canon709.bin", log, &|scene| canon709.encode_r5c_canon709(scene));
        let dci = transform(RawColorSpace::DciP3, RawGamma::Dci);
        mismatches += compare_codes(&folder, "r5c-dci.bin", log, &|scene| dci.encode_r5c_dci(scene));
        let dci_log2 = transform(RawColorSpace::DciP3, RawGamma::CanonLog2);
        mismatches += compare_codes(&folder, "r5c-dci-log2.bin", log, &|scene| dci_log2.encode_r5c_dci_log(scene));
        let dci_log3 = transform(RawColorSpace::DciP3, RawGamma::CanonLog3);
        mismatches += compare_codes(&folder, "r5c-dci-log3.bin", log, &|scene| dci_log3.encode_r5c_dci_log(scene));
        for gamma in [RawGamma::Pq, RawGamma::Hlg] {
            let hdr = transform(RawColorSpace::Bt2020, gamma);
            mismatches += compare_codes(&folder, &format!("r5c-hdr-{gamma:?}.bin"), &points.of(gamma), &|scene| {
                hdr.encode_r5c_hdr(scene)
            });
        }

        assert_eq!(0, mismatches);
    }

    /// `TryExplainVisible` for the fifteen R5 C profiles: the result, `far` and the twelve details, bit
    /// for bit.
    #[test]
    fn try_explain_visible_matches_the_csharp_oracle() {
        let Some(folder) = oracle_folder() else {
            return;
        };
        let points = Points::load(&folder);
        let profiles = [
            (RawColorSpace::Bt709, RawGamma::Bt709),
            (RawColorSpace::Bt2020, RawGamma::Bt2020),
            (RawColorSpace::Bt709, RawGamma::CanonLog2),
            (RawColorSpace::Bt2020, RawGamma::CanonLog2),
            (RawColorSpace::Bt709, RawGamma::CanonLog3),
            (RawColorSpace::Bt2020, RawGamma::CanonLog3),
            (RawColorSpace::Bt709, RawGamma::WideDr),
            (RawColorSpace::Bt2020, RawGamma::WideDr),
            (RawColorSpace::Bt709, RawGamma::Cmt709),
            (RawColorSpace::Bt709, RawGamma::Canon709),
            (RawColorSpace::DciP3, RawGamma::Dci),
            (RawColorSpace::DciP3, RawGamma::CanonLog2),
            (RawColorSpace::DciP3, RawGamma::CanonLog3),
            (RawColorSpace::Bt2020, RawGamma::Pq),
            (RawColorSpace::Bt2020, RawGamma::Hlg),
        ];
        const COUNT: usize = R5CGamutCompression::DETAIL_COUNT;
        const RECORD: usize = 2 + 8 * COUNT;
        let mut total = 0;
        for (space, gamma) in profiles {
            let transform = transform(space, gamma);
            let points = points.of(gamma);
            let name = format!("explain-{space:?}-{gamma:?}.bin");
            let expected = std::fs::read(folder.join(&name)).unwrap();
            assert_eq!(points.len() * RECORD, expected.len(), "{name}: length");
            let mismatches: Vec<usize> = points
                .par_iter()
                .enumerate()
                .filter(|(index, point)| {
                    let mut details = [0.0; COUNT];
                    let (placed, far) = transform.try_explain_visible(**point, &mut details);
                    let mut record = vec![u8::from(placed), u8::from(far)];
                    for detail in details {
                        record.extend_from_slice(&detail.to_le_bytes());
                    }
                    record != expected[index * RECORD..(index + 1) * RECORD]
                })
                .map(|(index, _)| index)
                .collect();
            for index in mismatches.iter().take(5) {
                let mut details = [0.0; COUNT];
                let result = transform.try_explain_visible(points[*index], &mut details);
                let record = &expected[index * RECORD..(index + 1) * RECORD];
                let wanted: Vec<f64> =
                    record[2..].chunks_exact(8).map(|chunk| f64::from_le_bytes(chunk.try_into().unwrap())).collect();
                println!(
                    "{name}: point {index} {:?}: C# ({}, {}) {wanted:?}, Rust {result:?} {details:?}",
                    points[*index], record[0], record[1]
                );
            }
            println!("{name}: {} points, {} mismatches", points.len(), mismatches.len());
            total += mismatches.len();
        }
        assert_eq!(0, total);
    }

    /// `Canon709Tone` and `Canon709Curve`, bit for bit.
    #[test]
    fn the_canon709_tone_matches_the_csharp_oracle() {
        let Some(folder) = oracle_folder() else {
            return;
        };
        let values = read_doubles(&folder, "canon709-tone.bin");
        let mut mismatches = 0;
        for (index, value) in values.chunks_exact(3).enumerate() {
            let code = (index as f64 - 1000.0) / 2000.0;
            assert_eq!(value[0].to_bits(), code.to_bits());
            if canon709_tone(code).to_bits() != value[1].to_bits()
                || canon709_curve(code).to_bits() != value[2].to_bits()
            {
                mismatches += 1;
            }
        }
        println!("canon709-tone.bin: {} points, {mismatches} mismatches", values.len() / 3);
        assert_eq!(0, mismatches);
    }
}
