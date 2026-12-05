//! Port of modules/DoubleFish.Crx/src/DoubleFish.Crx/CrxLinearization.cs.

use std::sync::OnceLock;

use crate::crx_types::CrxError;

/// Optional step after decoding: maps the 12-bit sample codes of a Cinema RAW Light clip (which are
/// coded with a camera transfer curve, black at code 256) to 14-bit linear values (black 512, top 16383).
///
/// The reference table is static data without a known formula; this module holds only the sample
/// points listed in [`samples`](Self::samples) (reference note 07, section 3) and builds the default
/// table from them (see `build_default_table`). It hits all sample points; between them it is an
/// interpolation, measured to be within 1 count of the reference table at every one of the 4096 codes
/// (README, "Linearisation"). Still OPEN in that sense: pass your own 4096-entry table to the
/// constructor when an exact one is available.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CrxLinearization {
    table: Vec<u16>,
}

static SAMPLE_POINTS: [(i32, i32); 34] = [
    (0, 448),
    (128, 480),
    (256, 512),
    (384, 544),
    (512, 576),
    (640, 608),
    (768, 640),
    (896, 672),
    (1024, 710),
    (1152, 757),
    (1280, 813),
    (1408, 880),
    (1536, 962),
    (1664, 1059),
    (1792, 1175),
    (1920, 1314),
    (2048, 1480),
    (2176, 1678),
    (2304, 1913),
    (2432, 2192),
    (2560, 2524),
    (2688, 2919),
    (2816, 3386),
    (2944, 3941),
    (3072, 4599),
    (3200, 5379),
    (3328, 6303),
    (3456, 7400),
    (3584, 8700),
    (3712, 10243),
    (3840, 12075),
    (3968, 14250),
    (4040, 15648),
    (4076, 16383),
];

static DEFAULT_INSTANCE: OnceLock<CrxLinearization> = OnceLock::new();

impl CrxLinearization {
    /// Black level of the stored 12-bit codes.
    pub const CODE_BLACK: i32 = 256;
    /// Black level of the linear values.
    pub const LINEAR_BLACK: i32 = 512;
    /// Linear value at which the table saturates.
    pub const LINEAR_MAX: i32 = 16383;
    /// Linear range from black to full scale (16384 - 512).
    pub const LINEAR_RANGE: i32 = 15872;
    /// Codes up to this value follow the straight line 448 + round(code / 4) exactly.
    pub const LINEAR_TOE_END: i32 = 904;
    /// Last sample point that lies on the curve (the point at 4076 is where the curve is cut off).
    pub const LAST_CURVE_SAMPLE: i32 = 4040;
    /// First code that maps to `LINEAR_MAX`.
    pub const SATURATION_CODE: i32 = 4076;

    /// `table`: 4096 linear values, one per 12-bit code.
    pub fn new(table: &[u16]) -> Result<CrxLinearization, CrxError> {
        if table.len() != 4096 {
            return Err(CrxError::Argument(
                "The linearisation table must have 4096 entries.".to_string(),
            ));
        }
        Ok(CrxLinearization {
            table: table.to_vec(),
        })
    }

    /// The table built from the construction of reference note 07 (see the type remarks): the C#
    /// `CrxLinearization.Default`.
    pub fn default_table() -> &'static CrxLinearization {
        DEFAULT_INSTANCE.get_or_init(|| CrxLinearization {
            table: build_default_table(),
        })
    }

    /// The sample points (code, linear value) the default table is required to reproduce exactly.
    pub fn samples() -> &'static [(i32, i32)] {
        &SAMPLE_POINTS
    }

    pub fn table(&self) -> &[u16] {
        &self.table
    }

    /// Linear value (black 512) for a 12-bit code; codes above 4095 are clamped.
    pub fn get(&self, code: i32) -> i32 {
        self.table[code.clamp(0, 4095) as usize] as i32
    }

    /// Maps codes to 14-bit linear values (black still at 512).
    pub fn apply(&self, codes: &[u16], linear: &mut [u16]) -> Result<(), CrxError> {
        if linear.len() < codes.len() {
            return Err(CrxError::Argument(
                "The destination is shorter than the source.".to_string(),
            ));
        }
        let t = &self.table[..4096];
        for (out, &code) in linear.iter_mut().zip(codes) {
            *out = t[(code as usize).min(4095)];
        }
        Ok(())
    }

    /// Maps codes to linear values and subtracts black (512). The result is signed: codes below
    /// black give down to -64, full scale is 15871.
    pub fn apply_subtract_black(&self, codes: &[u16], linear: &mut [i16]) -> Result<(), CrxError> {
        self.apply_subtract_black_level(codes, linear, Self::LINEAR_BLACK)
    }

    /// As [`apply_subtract_black`](Self::apply_subtract_black) with another black level.
    pub fn apply_subtract_black_level(
        &self,
        codes: &[u16],
        linear: &mut [i16],
        black: i32,
    ) -> Result<(), CrxError> {
        if linear.len() < codes.len() {
            return Err(CrxError::Argument(
                "The destination is shorter than the source.".to_string(),
            ));
        }
        let t = &self.table[..4096];
        for (out, &code) in linear.iter_mut().zip(codes) {
            *out = (t[(code as usize).min(4095)] as i32).wrapping_sub(black) as i16;
        }
        Ok(())
    }
}

/// Construction:
/// - codes 0..904: the straight line 448 + round(code / 4) (rounding half up);
/// - above: a cubic spline (continuous second derivative, not-a-knot ends) of ln(L) through the end
///   of the line (code 904, L 674) and the sample points of codes 1024..4040, continued beyond 4040
///   with its last cubic and cut off at 16383. The point (4076, 16383) is not a knot: it is where the
///   curve is cut off, not a point of the curve.
pub(crate) fn build_default_table() -> Vec<u16> {
    let toe_end = CrxLinearization::LINEAR_TOE_END;
    let mut table = vec![0u16; 4096];
    for c in 0..=toe_end {
        table[c as usize] = (448 + ((c + 2) >> 2)) as u16;
    }

    let mut x: Vec<f64> = vec![toe_end as f64];
    let mut y: Vec<f64> = vec![((448 + ((toe_end + 2) >> 2)) as f64).ln()];
    for &(code, linear) in &SAMPLE_POINTS {
        if (1024..=CrxLinearization::LAST_CURVE_SAMPLE).contains(&code) {
            x.push(code as f64);
            y.push((linear as f64).ln());
        }
    }
    let slope = not_a_knot_slopes(&x, &y);

    let mut seg = 0usize;
    for c in toe_end + 1..4096 {
        let cf = c as f64;
        while seg < x.len() - 2 && cf >= x[seg + 1] {
            seg += 1;
        }
        let h = x[seg + 1] - x[seg];
        let t = (cf - x[seg]) / h; // above 1 beyond the last knot: the last cubic is continued
        let t2 = t * t;
        let t3 = t2 * t;
        let v = (2.0 * t3 - 3.0 * t2 + 1.0) * y[seg]
            + (t3 - 2.0 * t2 + t) * h * slope[seg]
            + (-2.0 * t3 + 3.0 * t2) * y[seg + 1]
            + (t3 - t2) * h * slope[seg + 1];
        table[c as usize] =
            ((v.exp() + 0.5).floor() as i32).clamp(0, CrxLinearization::LINEAR_MAX) as u16;
    }
    table
}

/// First derivatives at the knots of the cubic spline with not-a-knot end conditions.
fn not_a_knot_slopes(x: &[f64], y: &[f64]) -> Vec<f64> {
    let n = x.len();
    let mut a = vec![0.0f64; n];
    let mut b = vec![0.0f64; n];
    let mut c = vec![0.0f64; n];
    let mut r = vec![0.0f64; n];
    let mut m = vec![0.0f64; n];
    for i in 1..n - 1 {
        let h0 = x[i] - x[i - 1];
        let h1 = x[i + 1] - x[i];
        a[i] = h1;
        b[i] = 2.0 * (h0 + h1);
        c[i] = h0;
        r[i] = 3.0 * (h1 * (y[i] - y[i - 1]) / h0 + h0 * (y[i + 1] - y[i]) / h1);
    }
    {
        let h0 = x[1] - x[0];
        let h1 = x[2] - x[1];
        b[0] = h1;
        c[0] = h0 + h1;
        r[0] = ((3.0 * h0 + 2.0 * h1) * h1 * (y[1] - y[0]) / h0 + h0 * h0 * (y[2] - y[1]) / h1)
            / (h0 + h1);
    }
    {
        let h0 = x[n - 2] - x[n - 3];
        let h1 = x[n - 1] - x[n - 2];
        a[n - 1] = h0 + h1;
        b[n - 1] = h0;
        r[n - 1] = (h1 * h1 * (y[n - 2] - y[n - 3]) / h0
            + (2.0 * h0 + 3.0 * h1) * h0 * (y[n - 1] - y[n - 2]) / h1)
            / (h0 + h1);
    }
    for i in 1..n {
        let w = a[i] / b[i - 1];
        b[i] -= w * c[i - 1];
        r[i] -= w * r[i - 1];
    }
    m[n - 1] = r[n - 1] / b[n - 1];
    for i in (0..n - 1).rev() {
        m[i] = (r[i] - c[i] * m[i + 1]) / b[i];
    }
    m
}
