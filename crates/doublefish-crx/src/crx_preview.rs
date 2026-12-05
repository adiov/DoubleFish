//! Port of modules/DoubleFish.Crx/src/DoubleFish.Crx/CrxPreview.cs.

use crate::crx_linearization::CrxLinearization;
use crate::crx_types::{CrxCfaLayout, CrxError, CrxRect, CrxSize};

/// Parameters of the preview development.
#[derive(Clone, Debug, PartialEq)]
pub struct CrxPreviewOptions {
    /// Sample linearisation; `None` uses [`CrxLinearization::default_table`].
    pub linearization: Option<CrxLinearization>,

    /// Camera RGB to Cinema Gamut, row-major 3 x 3. The default uses the camera family's
    /// model matrix. Apply the source's `CrmVideoInfo::color_adjust` with [`CrxPreview::camera_to_cinema_gamut`]
    /// when the recording provides a per-body trim.
    pub camera_to_cinema_gamut: Option<Vec<f64>>,

    /// Dynamic-range index n in 1/12 stops (scene value = linear / 15872 * 2 * 2^(n / 12)).
    /// The nominal preview setting is 36 (1600%). Callers can supply the recorded index.
    pub range_index: i32,

    /// Linear gain applied before the matrix (1 = as recorded).
    pub gain: f64,
}

impl Default for CrxPreviewOptions {
    fn default() -> Self {
        CrxPreviewOptions {
            linearization: None,
            camera_to_cinema_gamut: None,
            range_index: 36,
            gain: 1.0,
        }
    }
}

/// "Develop to preview": a picture good enough to look at and to check levels, not a final demosaic.
/// One RGB pixel per 2 x 2 Bayer cell (the two greens averaged after linearisation), black subtraction,
/// 3 x 3 matrix to Cinema Gamut, scene scaling, Canon Log 2, 16-bit video-range codes
/// (4096 + 56064 * y). No white-balance gain is applied: the stored samples of these clips are already
/// white balanced by the camera (reference note 08, fact 1).
#[derive(Clone, Debug)]
pub struct CrxPreview {
    linear: Vec<u16>,
    curve: Vec<u16>,
    matrix: [f64; 9],
    gain: f64,
}

impl CrxPreview {
    /// Camera-family model matrix before applying an individual unit's colour trim.
    pub const MODEL_MATRIX: [f64; 9] = [
        0.986328, -0.157710, 0.171387, 0.038086, 0.953613, 0.007813, 0.045410, -0.023440, 0.978027,
    ];

    /// Neutral per-body trim (2048 = 1.0). Use the recording's trim when available.
    #[deprecated(note = "Use the recording's color_adjust or default_camera_to_cinema_gamut")]
    pub const REFERENCE_COLOR_ADJUST: [i16; 9] = [2048, 0, 0, 0, 2048, 0, 0, 0, 2048];

    /// Matrix for a recording without a per-body trim.
    pub fn default_camera_to_cinema_gamut() -> [f64; 9] {
        Self::MODEL_MATRIX
    }

    pub fn new(options: &CrxPreviewOptions) -> Result<CrxPreview, CrxError> {
        let linear = match &options.linearization {
            Some(l) => l.table().to_vec(),
            None => CrxLinearization::default_table().table().to_vec(),
        };
        let matrix = match &options.camera_to_cinema_gamut {
            Some(m) => {
                if m.len() != 9 {
                    return Err(CrxError::Argument(
                        "The colour matrix must have nine values.".to_string(),
                    ));
                }
                let mut values = [0.0; 9];
                values.copy_from_slice(m);
                values
            }
            None => Self::default_camera_to_cinema_gamut(),
        };
        Ok(CrxPreview {
            linear,
            curve: Self::build_canon_log2_table(options.range_index),
            matrix,
            gain: options.gain,
        })
    }

    /// Model matrix times a per-body trim (nine values, 2048 = 1.0, row-major): F * A.
    pub fn camera_to_cinema_gamut(color_adjust: &[i16]) -> Result<[f64; 9], CrxError> {
        if color_adjust.len() < 9 {
            return Err(CrxError::Argument(
                "Nine trim values are needed.".to_string(),
            ));
        }
        Ok(Self::multiply_model(color_adjust))
    }

    fn multiply_model(color_adjust: &[i16]) -> [f64; 9] {
        let mut result = [0.0f64; 9];
        for r in 0..3 {
            for c in 0..3 {
                let mut sum = 0.0f64;
                for k in 0..3 {
                    sum +=
                        Self::MODEL_MATRIX[r * 3 + k] * (color_adjust[k * 3 + c] as f64 / 2048.0);
                }
                result[r * 3 + c] = sum;
            }
        }
        result
    }

    /// Scene value (1.0 = 100 % reflectance) of a linear code (black 512) for a range index.
    pub fn scene_value(linear_code: f64, range_index: i32) -> f64 {
        (linear_code - CrxLinearization::LINEAR_BLACK as f64)
            / CrxLinearization::LINEAR_RANGE as f64
            * 2.0
            * 2.0f64.powf(range_index as f64 / 12.0)
    }

    /// Canon Log 2 in its 0..1 "IRE" form, mirrored for negative input.
    pub fn canon_log2(x: f64) -> f64 {
        if x >= 0.0 {
            0.035388128 + 0.122411586 * (87.09937546 * x + 1.0).ln()
        } else {
            0.035388128 - 0.122411586 * (1.0 - 87.09937546 * x).ln()
        }
    }

    /// 16-bit video-range code of a curve value: 4096 + 56064 * y, rounded and clamped.
    pub fn video_range16(y: f64) -> u16 {
        // `Math.Clamp` passes NaN through and the C# cast of NaN is unspecified; here NaN gives 0.
        (4096.0 + 56064.0 * y).round_ties_even().clamp(0.0, 65535.0) as u16
    }

    /// The 65536-entry table from 16-bit linear code (black 512) to Canon Log 2 video-range code.
    pub fn build_canon_log2_table(range_index: i32) -> Vec<u16> {
        (0..65536)
            .map(|i| {
                Self::video_range16(Self::canon_log2(Self::scene_value(i as f64, range_index)))
            })
            .collect()
    }

    /// Size of the preview for a mosaic (or a window of it): half in each direction.
    pub fn get_size(mosaic_width: i32, mosaic_height: i32) -> CrxSize {
        CrxSize::new(mosaic_width / 2, mosaic_height / 2)
    }

    /// Develops a Bayer mosaic (as returned by `CrxDecoder::decode_bayer`) to interleaved 16-bit RGB.
    /// `window` selects a part of the mosaic (even offsets and sizes are required so the CFA phase is
    /// kept); `None` develops everything.
    pub fn develop(
        &self,
        mosaic: &[u16],
        mosaic_width: i32,
        mosaic_height: i32,
        layout: CrxCfaLayout,
        window: Option<CrxRect>,
        rgb: &mut [u16],
    ) -> Result<(), CrxError> {
        let w = window.unwrap_or(CrxRect::new(0, 0, mosaic_width, mosaic_height));
        if w.x < 0
            || w.y < 0
            || w.width <= 0
            || w.height <= 0
            || w.x as i64 + w.width as i64 > mosaic_width as i64
            || w.y as i64 + w.height as i64 > mosaic_height as i64
            || ((w.x | w.y | w.width | w.height) & 1) != 0
        {
            return Err(CrxError::Argument(
                "The window must lie inside the mosaic and have even offsets and sizes."
                    .to_string(),
            ));
        }
        if (mosaic.len() as i64) < mosaic_width as i64 * mosaic_height as i64 {
            return Err(CrxError::Argument(
                "The mosaic buffer is smaller than its stated size.".to_string(),
            ));
        }
        let (out_w, out_h) = ((w.width / 2) as usize, (w.height / 2) as usize);
        let needed = 3 * out_w as i64 * out_h as i64;
        if (rgb.len() as i64) < needed {
            return Err(CrxError::Argument(format!(
                "The RGB buffer needs {needed} values."
            )));
        }

        // Offsets of R, G (twice) and B inside the cell.
        let mw = mosaic_width as usize;
        let (r, ga, gb, b) = match layout {
            CrxCfaLayout::Rggb => (0, 1, mw, mw + 1),
            CrxCfaLayout::Grbg => (1, 0, mw + 1, mw),
            CrxCfaLayout::Gbrg => (mw, 0, mw + 1, 1),
            CrxCfaLayout::Bggr => (mw + 1, 1, mw, 0),
        };
        let lin = &self.linear[..4096];
        let curve = &self.curve[..65536];
        let m = &self.matrix;
        let gain = self.gain;
        let black = CrxLinearization::LINEAR_BLACK;
        let linear = |code: u16| lin[(code as usize).min(4095)] as i32;
        let code16 = |value: f64| curve[(value.round_ties_even() as i32).clamp(0, 65535) as usize];

        for y in 0..out_h {
            let mut src = (w.y as usize + 2 * y) * mw + w.x as usize;
            let dst = &mut rgb[3 * y * out_w..][..3 * out_w];
            for x in 0..out_w {
                let red = (linear(mosaic[src + r]) - black) as f64 * gain;
                let green = ((linear(mosaic[src + ga]) + linear(mosaic[src + gb])) as f64 * 0.5
                    - black as f64)
                    * gain;
                let blue = (linear(mosaic[src + b]) - black) as f64 * gain;
                let or = m[0] * red + m[1] * green + m[2] * blue + black as f64;
                let og = m[3] * red + m[4] * green + m[5] * blue + black as f64;
                let ob = m[6] * red + m[7] * green + m[8] * blue + black as f64;
                dst[3 * x] = code16(or);
                dst[3 * x + 1] = code16(og);
                dst[3 * x + 2] = code16(ob);
                src += 2;
            }
        }
        Ok(())
    }
}
