//! Port of modules/DoubleFish.Crx/src/DoubleFish.Crx/CrxReducedScaleCorrection.cs.

use crate::crx_types::{CrxError, CrxScale};

/// Level correction for the reduced decode scales.
///
/// Why it exists: a reduced decode returns the low-pass band the stream stores. That band was made
/// with integer lifting steps that round downwards, and for noisy picture content the rounding leaves
/// each skipped wavelet level a fraction of a code above the mean of the samples it stands for. The
/// colour transform multiplies the offsets of the two colour-difference planes by 1.47 and 1.88, so
/// uncorrected reduced pictures can be brighter in red and blue than the full decode.
///
/// What it is: one offset per skipped level and component plane, in sample codes, subtracted inside
/// the colour transform (with fractional precision) by `CrxDecoder::decode_bayer` and
/// `decode_bayer_planes`. `decode_components` is never corrected.
///
/// The offsets depend on the quantiser the camera chose and on the noise of the
/// picture. The default applies no correction. `CrxDecoder::measure_reduced_scale_correction`
/// measures appropriate offsets on a supplied frame. The correction is a
/// mean: in perfectly flat areas (which have no rounding offset) it darkens by its own amount.
#[derive(Clone, Debug, PartialEq)]
pub struct CrxReducedScaleCorrection {
    offsets: [f64; CrxReducedScaleCorrection::VALUE_COUNT],
    is_none: bool,
}

impl CrxReducedScaleCorrection {
    /// Number of values: three reduced scales times four component planes.
    pub const VALUE_COUNT: usize = 12;

    /// `offsets`: twelve offsets in sample codes: planes 0..3 at [`CrxScale::Half`], then at
    /// [`CrxScale::Quarter`], then at [`CrxScale::Eighth`]. Each is the mean of the reduced component
    /// plane minus the mean of the full-size plane.
    pub fn new(offsets: &[f64]) -> Result<CrxReducedScaleCorrection, CrxError> {
        if offsets.len() != Self::VALUE_COUNT {
            return Err(CrxError::Argument(format!(
                "{} offsets are needed (3 scales x 4 planes).",
                Self::VALUE_COUNT
            )));
        }
        for &v in offsets {
            // Written so that NaN fails, as in the C#.
            #[allow(clippy::neg_cmp_op_on_partial_ord)]
            if !(v.abs() <= 64.0) {
                return Err(CrxError::ArgumentOutOfRange(
                    "Every offset must be a number between -64 and 64 codes.".to_string(),
                ));
            }
        }
        let mut values = [0.0; Self::VALUE_COUNT];
        values.copy_from_slice(offsets);
        Ok(CrxReducedScaleCorrection {
            offsets: values,
            is_none: values.iter().all(|&v| v == 0.0),
        })
    }

    /// No correction: the reduced output is the plain colour transform of the low-pass bands.
    pub fn none() -> CrxReducedScaleCorrection {
        CrxReducedScaleCorrection {
            offsets: [0.0; Self::VALUE_COUNT],
            is_none: true,
        }
    }

    /// The twelve offsets in constructor order.
    pub fn offsets(&self) -> &[f64] {
        &self.offsets
    }

    /// True when every offset is zero.
    pub fn is_none(&self) -> bool {
        self.is_none
    }

    /// Offset of component plane `plane` (0..3) at a scale; 0 at [`CrxScale::Full`].
    pub fn get_offset(&self, scale: CrxScale, plane: i32) -> Result<f64, CrxError> {
        if !(0..=3).contains(&plane) {
            return Err(CrxError::ArgumentOutOfRange("plane".to_string()));
        }
        let plane = plane as usize;
        Ok(match scale {
            CrxScale::Full => 0.0,
            CrxScale::Half => self.offsets[plane],
            CrxScale::Quarter => self.offsets[4 + plane],
            CrxScale::Eighth => self.offsets[8 + plane],
        })
    }

    /// The element-wise mean of several measurements.
    pub fn average(
        items: &[CrxReducedScaleCorrection],
    ) -> Result<CrxReducedScaleCorrection, CrxError> {
        if items.is_empty() {
            return Err(CrxError::Argument(
                "At least one measurement is needed.".to_string(),
            ));
        }
        let mut sum = [0.0f64; Self::VALUE_COUNT];
        for item in items {
            for (total, &offset) in sum.iter_mut().zip(&item.offsets) {
                *total += offset;
            }
        }
        for total in &mut sum {
            *total /= items.len() as f64;
        }
        CrxReducedScaleCorrection::new(&sum)
    }
}

impl Default for CrxReducedScaleCorrection {
    fn default() -> Self {
        Self::none()
    }
}
