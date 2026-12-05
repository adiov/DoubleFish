//! Port of src/DoubleFish.Core/Remap/BicubicKernel.cs.

use std::sync::OnceLock;

use super::remap_sample::RemapSample;
use super::{Error, Result};

/// The interpolation kernel of the resampler: cubic convolution ("bicubic" when used along x and
/// y), in the family described by Keys (1981).
///
/// **The kernel.** A value between pixels is a weighted sum of the four nearest pixels in a line
/// (two on each side). The weight of a pixel at distance d (in pixels) from the wanted position is
///
/// ```text
/// K(d) = (a + 2)|d|^3 - (a + 3)|d|^2 + 1          for |d| <= 1
/// K(d) = a|d|^3 - 5a|d|^2 + 8a|d| - 4a            for 1 < |d| < 2
/// K(d) = 0                                        otherwise
/// ```
///
/// with the one free number a ([`Self::sharpness`]). For every a the four weights add up to 1 and
/// the kernel passes exactly through the pixel values.
///
/// **Which a.** The default is a = -1 ([`Self::default_kernel`]): the value that reproduces the
/// camera maker's own export (see the C# file for the measurements). [`Self::catmull_rom`]
/// (a = -0.5) is the numerically most accurate member of the family.
///
/// **Weight table.** The remap map stores positions to 1/256 pixel
/// ([`RemapSample::PHASE_STEPS_PER_PIXEL`]), so only 256 different sets of four weights can occur;
/// they are computed once here.
#[derive(Clone, Debug, PartialEq)]
pub struct BicubicKernel {
    sharpness: f64,
    phase_weights: Vec<f32>,
}

impl BicubicKernel {
    /// Number of neighbouring pixels that contribute along one axis.
    pub const TAP_COUNT: usize = 4;

    /// The default a = -1: the value that reproduces the reference export.
    pub const DEFAULT_SHARPNESS: f64 = -1.0;

    /// a = -0.5, the numerically most accurate member of the family.
    pub const CATMULL_ROM_SHARPNESS: f64 = -0.5;

    /// Creates a kernel with the given free parameter a of the formula; sensible values lie
    /// between -1 and 0.
    pub fn new(sharpness: f64) -> Result<BicubicKernel> {
        if !sharpness.is_finite() {
            return Err(Error::argument_out_of_range("The kernel parameter must be a finite number.", "sharpness"));
        }

        let steps = RemapSample::PHASE_STEPS_PER_PIXEL as usize;
        let mut phase_weights = vec![0.0_f32; steps * Self::TAP_COUNT];
        for phase in 0..steps {
            let fraction = phase as f64 / RemapSample::PHASE_STEPS_PER_PIXEL as f64;

            // The four taps sit at pixel offsets -1, 0, +1, +2 from the pixel
            // at or before the position; their distances from the position:
            phase_weights[phase * Self::TAP_COUNT] = Self::weight(1.0 + fraction, sharpness) as f32;
            phase_weights[(phase * Self::TAP_COUNT) + 1] = Self::weight(fraction, sharpness) as f32;
            phase_weights[(phase * Self::TAP_COUNT) + 2] = Self::weight(1.0 - fraction, sharpness) as f32;
            phase_weights[(phase * Self::TAP_COUNT) + 3] = Self::weight(2.0 - fraction, sharpness) as f32;
        }

        Ok(BicubicKernel { sharpness, phase_weights })
    }

    /// `BicubicKernel.Default`: the kernel with a = -1, shared. Used by `FrameResampler` unless
    /// another is given.
    pub fn default_kernel() -> &'static BicubicKernel {
        static KERNEL: OnceLock<BicubicKernel> = OnceLock::new();
        KERNEL.get_or_init(|| BicubicKernel::new(Self::DEFAULT_SHARPNESS).expect("a finite parameter"))
    }

    /// `BicubicKernel.CatmullRom`: the kernel with a = -0.5, shared.
    pub fn catmull_rom() -> &'static BicubicKernel {
        static KERNEL: OnceLock<BicubicKernel> = OnceLock::new();
        KERNEL.get_or_init(|| BicubicKernel::new(Self::CATMULL_ROM_SHARPNESS).expect("a finite parameter"))
    }

    /// The free parameter a of the kernel formula.
    pub fn sharpness(&self) -> f64 {
        self.sharpness
    }

    /// The four weights for a sample that lies `phase`/256 pixel after a pixel centre, for the
    /// pixels at offsets -1, 0, +1 and +2 from that pixel, in this order. `phase` is 0 to 255.
    pub fn weights_for_phase(&self, phase: usize) -> &[f32] {
        &self.phase_weights[phase * Self::TAP_COUNT..(phase + 1) * Self::TAP_COUNT]
    }

    /// All weights, four per phase: entry `phase x 4 + tap`. This is the table the GPU projector
    /// takes (`RgbProjector::new(.., weights, ..)` of doublefish-gpu).
    pub fn phase_weights(&self) -> &[f32] {
        &self.phase_weights
    }

    /// The kernel formula K(d) of the type description. `distance` is the distance between the
    /// pixel and the wanted position, in pixels (the sign does not matter); `sharpness` is a.
    pub fn weight(distance: f64, sharpness: f64) -> f64 {
        let d = distance.abs();
        if d <= 1.0 {
            return (((sharpness + 2.0) * d) - (sharpness + 3.0)) * d * d + 1.0;
        }

        if d < 2.0 {
            return ((((d - 5.0) * d) + 8.0) * d - 4.0) * sharpness;
        }

        0.0
    }
}
