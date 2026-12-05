//! Port of src/DoubleFish.Core/Color/Bt709TransferFunction.cs.
//!
//! The Rec.709 camera transfer function (OETF): how a standard HDTV camera turns scene linear
//! light into a video signal.
//!
//! Why this one for the output of our log conversions: Rec.709 video is watched on a display
//! that follows Recommendation ITU-R BT.1886 (a 2.4 power law). Encoding the scene with this
//! roughly 0.45 power curve and showing it on such a display gives an end-to-end gamma of about
//! 1.2, the slight contrast boost that makes pictures look right in a dim living room. So a
//! picture encoded with this function is "what a Rec.709 camera would have recorded", and it
//! needs no further tagging beyond BT.709.
//!
//! Source: Recommendation ITU-R BT.709-6, item 1.2 "Overall opto-electronic transfer
//! characteristics at source": V = 4.5 L below the break point and V = 1.099 L^0.45 - 0.099 above
//! it. The constants used below are the same two numbers carried to more digits (as written out
//! in Recommendation ITU-R BT.2020-2, table 4), which makes the two pieces meet exactly instead
//! of leaving a jump of about 0.0003 at the break point.

use crate::support::cmath;

/// "alpha" in BT.2020's notation; BT.709 rounds it to 1.099.
const ALPHA: f64 = 1.09929682680944;

/// "beta" in BT.2020's notation: the linear light level where the straight toe ends; BT.709 rounds it to 0.018.
const BETA: f64 = 0.018053968510807;

const TOE_SLOPE: f64 = 4.5;
const EXPONENT: f64 = 0.45;

/// Encodes scene linear light (1.0 = reference white) as a video signal (1.0 = peak). Inputs
/// above 1.0 give signals above 1.0; negative inputs continue down the straight toe.
pub(crate) fn encode(scene_linear: f64) -> f64 {
    if scene_linear < BETA {
        TOE_SLOPE * scene_linear
    } else {
        ALPHA * cmath::pow(scene_linear, EXPONENT) - (ALPHA - 1.0)
    }
}

/// The exact inverse of [`encode`].
pub(crate) fn decode(signal: f64) -> f64 {
    if signal < TOE_SLOPE * BETA {
        signal / TOE_SLOPE
    } else {
        cmath::pow((signal + (ALPHA - 1.0)) / ALPHA, 1.0 / EXPONENT)
    }
}
