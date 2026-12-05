//! Port of src/DoubleFish.Core/Color/HighlightRollOff.cs.
//!
//! A "knee": squeezes the part of a video signal that would exceed 1.0 into the room left under
//! 1.0, so that highlights fade smoothly to white instead of clipping.
//!
//! Log footage holds scene values far above reference white (many times brighter than a white
//! card). A Rec.709 signal has no room for them. This curve leaves everything below
//! [`KNEE_START_SIGNAL`] untouched, so shadows, skin and mid-tones are exactly the plain Rec.709
//! rendering, and bends everything above it:
//!
//! ```text
//! t      = (signal - knee) / (1 - knee)        how far past the knee, in units of the remaining headroom
//! output = knee + (1 - knee) * t / (1 + t)
//! ```
//!
//! Properties (all unit-tested): the output equals the input at the knee and leaves it with
//! slope 1 (no visible kink); it rises forever but never reaches 1.0, so no input, however
//! bright, is clipped; it is strictly increasing, so highlight detail keeps its order.
//!
//! This is DoubleFish's own, deliberately simple look. It is not derived from and does not try to
//! match any camera maker's LUT.

/// The signal level (0..1, after Rec.709 encoding) where compression starts. 0.75 corresponds to
/// a scene reflectance of about 56%: above typical skin tones, below a white shirt.
pub(crate) const KNEE_START_SIGNAL: f64 = 0.75;

/// Applies the knee to a Rec.709-encoded signal where 1.0 is peak white (it may be far above
/// 1.0): the signal unchanged below the knee, compressed into [knee, 1) above it.
pub(crate) fn apply(signal: f64) -> f64 {
    if signal <= KNEE_START_SIGNAL {
        return signal;
    }

    let headroom = 1.0 - KNEE_START_SIGNAL;
    let distance_past_knee = (signal - KNEE_START_SIGNAL) / headroom;
    KNEE_START_SIGNAL + headroom * distance_past_knee / (1.0 + distance_past_knee)
}
