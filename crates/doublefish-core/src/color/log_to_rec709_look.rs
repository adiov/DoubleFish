//! Port of src/DoubleFish.Core/Color/LogToRec709Look.cs.

use super::log_curves::{self, LogCurve};
use super::matrix3x3::{Matrix3x3, Vector3};
use super::rgb_color_space::RgbColorSpace;
use super::{bt709_transfer_function, highlight_roll_off};
use crate::support::dotnet_math;

/// How a log clip was recorded: which transfer curve and which colour gamut were selected in the camera.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct LogSourceFormat {
    /// The log transfer function of the recording.
    pub(crate) curve: LogCurve,
    /// The RGB primaries of the recording.
    pub(crate) gamut: RgbColorSpace,
}

impl LogSourceFormat {
    pub(crate) const fn new(curve: LogCurve, gamut: RgbColorSpace) -> LogSourceFormat {
        LogSourceFormat { curve, gamut }
    }
}

/// DoubleFish's own conversion from log camera footage to a standard dynamic range Rec.709
/// picture, for one pixel at a time. The 3D LUT generator samples this function on a grid.
///
/// This is our own look, built only from published transfer functions and primaries. It does not
/// reproduce and does not claim to match any vendor LUT.
///
/// INPUT: R, G, B as full-range code value fractions (10-bit code / 1023), i.e. exactly the
/// numbers the log curve's definition uses. See `lut_provider` for how FFmpeg has to be driven so
/// that this is what the LUT receives.
/// OUTPUT: Rec.709 R'G'B' in 0..1 (full range), BT.709 primaries, ready to be shown on a BT.1886
/// display.
///
/// STEPS, in order:
///
/// 1. Decode each channel with the log curve to scene linear light (0.18 = mid-grey).
/// 2. Convert from the camera gamut to BT.709 primaries with a 3x3 matrix derived from the primaries.
/// 3. Gamut clip: colours the BT.709 triangle cannot hold come out with a negative component;
///    negative components are set to 0. (Simple and hue-shifting for extremely saturated colours;
///    a smarter gamut compression is a possible later refinement.)
/// 4. Encode with the Rec.709 camera curve (`bt709_transfer_function`). Mid-grey lands at about
///    41% signal, like a normally exposed Rec.709 camera.
/// 5. Highlight roll-off (`highlight_roll_off`), per channel: everything above 75% signal is
///    compressed towards, but never reaches, 100%. Because it works per channel, very bright
///    colours also fade gently towards white, as film and most camera renderings do.
/// 6. Clamp to 0..1 as a last safety net (after steps 3 and 5 nothing should be outside).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct LogToRec709Look {
    curve: LogCurve,
    source_gamut_to_bt709: Matrix3x3,
}

impl LogToRec709Look {
    /// Prepares the conversion for one recording format (derives the gamut matrix once).
    pub(crate) fn new(source: &LogSourceFormat) -> LogToRec709Look {
        LogToRec709Look {
            curve: source.curve,
            source_gamut_to_bt709: RgbColorSpace::create_conversion_matrix(&source.gamut, &RgbColorSpace::BT709),
        }
    }

    /// Converts one pixel: log-encoded R, G, B as full-range code value fractions (code / 1023)
    /// to Rec.709 display R'G'B', each component within 0..1.
    pub(crate) fn convert(&self, log_code_values: Vector3) -> Vector3 {
        let scene_linear_in_source_gamut = Vector3::new(
            log_curves::decode(self.curve, log_code_values.x),
            log_curves::decode(self.curve, log_code_values.y),
            log_curves::decode(self.curve, log_code_values.z),
        );

        let scene_linear_bt709 = self.source_gamut_to_bt709.transform(scene_linear_in_source_gamut);

        Vector3::new(
            render_channel(scene_linear_bt709.x),
            render_channel(scene_linear_bt709.y),
            render_channel(scene_linear_bt709.z),
        )
    }
}

/// Steps 3 to 6 for one channel of scene linear BT.709 light.
fn render_channel(scene_linear: f64) -> f64 {
    let inside_gamut = dotnet_math::max(scene_linear, 0.0);
    let rec709_signal = bt709_transfer_function::encode(inside_gamut);
    let rolled_off = highlight_roll_off::apply(rec709_signal);
    dotnet_math::clamp(rolled_off, 0.0, 1.0)
}
