//! Port of src/DoubleFish.Core/Color/LinearHqBayer.cs.
//!
//! Recorded white and spatial rounding for a calibrated linear RAW mosaic.

use std::sync::OnceLock;

use super::numeric::{clamp_f32, max_f32};
use super::raw_exposure;
use crate::calibration::raw_calibration_tables::RawCalibrationTables;

pub(crate) const CODE_COUNT: usize = 16384;
pub(crate) const NOMINAL_CODE_COUNT: usize = 4096;
pub(crate) const CASES: usize = 3;
pub(crate) const NOMINAL_CASES: usize = 7;
const RECORDED_GREEN_WHITE: i32 = 717;
const SENSOR_BLACK: i32 = 1024;
const WORKING_BLACK: i32 = 512;
const GAIN_UNIT: i32 = 1024;

/// The working codes of every sensor code, for each Bayer colour and each dither offset.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct LinearHqBayer {
    code_count: usize,
    cases: usize,
    use_nominal_bayer: bool,
    dither: &'static [u8],
    /// `None` when the processor uses the same codes as the GPU (in the C# both fields then
    /// refer to one array).
    cpu_working_codes: Option<Vec<u16>>,
    cuda_working_codes: Vec<u16>,
}

/// The 4096 dither offsets (`LinearHqBayer.GetDither`): 0..3 for the linear sensors, 0..7 for the
/// nominal Bayer of the original EOS R5. Also what the GPU developer takes as its dither table.
pub(crate) fn get_dither(use_nominal_bayer: bool) -> &'static [u8] {
    static LINEAR_DITHER: OnceLock<Vec<u8>> = OnceLock::new();
    static NOMINAL_DITHER: OnceLock<Vec<u8>> = OnceLock::new();
    if use_nominal_bayer {
        NOMINAL_DITHER.get_or_init(|| create_dither(NOMINAL_CASES as u32))
    } else {
        LINEAR_DITHER.get_or_init(|| create_dither(CASES as u32))
    }
}

impl LinearHqBayer {
    /// C# defaults: `add_cpu_black_before_truncation` and `use_nominal_bayer` are false.
    ///
    /// # Panics
    /// When `calibration.hq_linear_to_working()` has fewer than 16384 codes
    /// (`IndexOutOfRangeException` in the C#); the tables of every camera have that many.
    pub(crate) fn new(
        calibration: &RawCalibrationTables,
        range_tenths_percent: i32,
        red_gain: i32,
        blue_gain: i32,
        add_cpu_black_before_truncation: bool,
        use_nominal_bayer: bool,
    ) -> LinearHqBayer {
        let code_count = if use_nominal_bayer { NOMINAL_CODE_COUNT } else { CODE_COUNT };
        let cases = if use_nominal_bayer { NOMINAL_CASES } else { CASES };
        let mut cuda_working_codes = vec![0_u16; cases * 3 * code_count];
        let mut cpu_working_codes =
            (!use_nominal_bayer && add_cpu_black_before_truncation).then(|| vec![0_u16; cuda_working_codes.len()]);
        let encode = calibration.hq_linear_to_working();
        let gains = [red_gain, GAIN_UNIT, blue_gain];
        if use_nominal_bayer {
            prepare_nominal_tables(&mut cuda_working_codes, encode, &gains);
        } else {
            let scale = max_f32(1.0, range_tenths_percent as f32 / raw_exposure::LAST_RANGE_TENTHS_PERCENT as f32);
            for (channel, &gain) in gains.iter().enumerate() {
                let white = (f64::from(RECORDED_GREEN_WHITE) * (f64::from(gain) / f64::from(GAIN_UNIT))).round_ties_even() as i32;
                for code in 0..CODE_COUNT {
                    let normalized: f32 = (code as i32 - SENSOR_BLACK) as f32 * GAIN_UNIT as f32 / white as f32;
                    let signal = (f64::from(normalized) + 0.5) as i32;
                    for offset in 0..CASES {
                        // The C# sum wraps when a gain of zero made the signal saturate.
                        let adjusted: f32 =
                            signal.wrapping_add(offset as i32).wrapping_sub(1) as f32 * scale * gain as f32 / GAIN_UNIT as f32;
                        let linear = clamp_f32(adjusted, -WORKING_BLACK as f32, (CODE_COUNT as i32 - 1 - WORKING_BLACK) as f32) as i32
                            + WORKING_BLACK;
                        let index = (channel * CASES + offset) * CODE_COUNT + code;
                        cuda_working_codes[index] = encode[linear as usize];
                        // Adding the working black first changes truncation of fractional negative signal.
                        if let Some(cpu_working_codes) = &mut cpu_working_codes {
                            cpu_working_codes[index] =
                                encode[clamp_f32(adjusted + WORKING_BLACK as f32, 0.0, (CODE_COUNT - 1) as f32) as i32 as usize];
                        }
                    }
                }
            }
        }

        LinearHqBayer {
            code_count,
            cases,
            use_nominal_bayer,
            dither: get_dither(use_nominal_bayer),
            cpu_working_codes,
            cuda_working_codes,
        }
    }

    /// The tables as the GPU developer takes them (`CudaWorkingCodes`): for each of red, green and
    /// blue, one table of working codes per dither offset. They truncate the signal before the
    /// working black is added.
    pub(crate) fn cuda_working_codes(&self) -> &[u16] {
        &self.cuda_working_codes
    }

    /// Prepares `source.len()` samples of sensor row `row`, the first of them at sensor column `left`.
    ///
    /// # Panics
    /// When `target` is shorter than `source`, or a sample is not a code of the sensor
    /// (`IndexOutOfRangeException` in the C#).
    pub(crate) fn prepare_row(&self, source: &[u16], target: &mut [u16], left: i32, row: i32) {
        let working_codes = self.cpu_working_codes.as_deref().unwrap_or(&self.cuda_working_codes);
        let cases = self.cases as i32;
        let even = (row & 1) * cases;
        let odd = even + cases;
        let step = row.wrapping_add(1);
        let mut position = step.wrapping_mul(left);
        for (column, &sample) in source.iter().enumerate() {
            let phase = if ((left.wrapping_add(column as i32)) & 1) == 0 { even } else { odd };
            let mut code = i32::from(sample);
            if self.use_nominal_bayer {
                code = i32::from(RawCalibrationTables::round_to_nominal_code(code)) >> 2;
            }
            let noise = i32::from(self.dither[(code.wrapping_add(position) & (self.dither.len() as i32 - 1)) as usize]);
            target[column] = working_codes[(phase + noise) as usize * self.code_count + code as usize];
            position = position.wrapping_add(step);
        }
    }
}

fn prepare_nominal_tables(working_codes: &mut [u16], encode: &[u16], gains: &[i32; 3]) {
    for (channel, &gain) in gains.iter().enumerate() {
        for offset in 0..NOMINAL_CASES {
            for code in 0..NOMINAL_CODE_COUNT {
                let signal = code as i32 * 4 - SENSOR_BLACK + offset as i32 - NOMINAL_CASES as i32 / 2;
                let adjusted = i64::from(signal) * i64::from(gain) / i64::from(GAIN_UNIT);
                let linear = (adjusted + i64::from(WORKING_BLACK)).clamp(0, CODE_COUNT as i64 - 1) as usize;
                let index = (channel * NOMINAL_CASES + offset) * NOMINAL_CODE_COUNT + code;
                working_codes[index] = encode[linear];
            }
        }
    }
}

fn create_dither(cases: u32) -> Vec<u8> {
    // The measured sequence is produced by the standard 15-bit MSVCRT rand
    // recurrence. Store the offsets with zero-based indices.
    let mut result = vec![0_u8; 4096];
    let mut state: u32 = 1;
    for entry in &mut result {
        state = state.wrapping_mul(214013).wrapping_add(2531011);
        *entry = (((state >> 16) & 0x7fff) % cases) as u8;
    }
    result
}

#[cfg(test)]
mod oracle_tests {
    use super::*;
    use crate::color::hq_frame_developer::oracle_support::{preparation, tables, Expected, PREPARATIONS};
    use crate::color::quick_demosaic::oracle_support::u16_words;

    #[test]
    fn tables_and_rows_match_the_oracle() {
        let Some(mut expected) = Expected::open("bayer.bin") else { return };
        expected.expect_u8(get_dither(false), "the dither of the linear sensors");
        expected.expect_u8(get_dither(true), "the nominal dither");
        let mut seed = 6000;
        for (index, case) in PREPARATIONS.iter().enumerate() {
            let prepared = preparation(index, tables(case.0));
            expected.expect_u16(prepared.cuda_working_codes(), &format!("preparation {index}, working codes"));
            for (left, row) in [(23, 119), (24, 120), (1, 0), (4000, 2999)] {
                let source = u16_words(seed, 512, 16383);
                seed += 1;
                let mut target = vec![0_u16; source.len()];
                prepared.prepare_row(&source, &mut target, left, row);
                expected.expect_u16(&target, &format!("preparation {index}, row {row} from column {left}"));
            }
        }
        expected.finish();
    }
}
