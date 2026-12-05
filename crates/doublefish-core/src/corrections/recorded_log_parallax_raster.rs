//! Port of src/DoubleFish.Core/Corrections/RecordedLogParallaxRaster.cs.
//!
//! Prepares the stereo feature raster for the measured R50 V XF-HEVC Log 3 profile.

use std::sync::OnceLock;

use rayon::prelude::*;

use super::{parallax_descriptor, throw_if_cancellation_requested, Result};
use crate::api::MediaInfo;
use crate::calibration::{clip_calibration, clip_thumbnail_reader};
use crate::color::log_curves::{self, LogCurve};
use crate::support::dotnet_math;
use crate::CancellationToken;

const MAX_SIGNAL_CODE: i32 = 4095;
const MAX_LINEAR_CODE: i32 = 16383;
// LogCurves returns reflectance, while the recorded transform uses 90 % white as one unit.
const LOG3_REFLECTANCE_SCALE: f64 = 991.9443 / 0.9;

fn linear_by_code() -> &'static [f32] {
    static TABLE: OnceLock<Vec<f32>> = OnceLock::new();
    TABLE.get_or_init(build_linear_decode)
}

fn display_by_code() -> &'static [u8] {
    static TABLE: OnceLock<Vec<u8>> = OnceLock::new();
    TABLE.get_or_init(build_display_transfer)
}

// Sparse one-code rounding differences from the published Log 3 expression, measured with
// the same synthetic chart. The sign gives the direction of each correction.
const DECODE_ADJUSTMENTS: [i16; 82] = [
    1399, 1509, 2318, 2342, 2360, 2364, 2416, 2538, 2572, 2579,
    2592, 2594, 2596, 2598, 2611, 2634, 2640, 2707, 2721, 2736,
    2765, 2776, 2796, 2827, 2863, 2940, 2944, 2954, 2984, 3015,
    3046, 3047, 3048, 3049, 3050, 3090, 3137, 3141, 3152, 3166,
    3167, 3196, 3208, 3230, 3374, 3381, 3410, -3825, -3829, -3834,
    -3843, -3876, -3884, -3885, -3899, -3905, -3911, -3917, -3918, -3922,
    -3934, -3940, -3943, -3947, -3959, -3966, -3978, -3998, -4002, -4014,
    -4015, -4016, -4017, -4023, -4043, -4044, -4045, -4046, -4052, -4055,
    -4077, -4081,
];

// Advance in linear codes to the next 8-bit display value. Measured with synthetic 10-bit
// planar charts through the camera profile and reproduced on a second, independently seeded chart.
// The chart procedure and real-frame holdouts are documented in reference note 04.
const DISPLAY_THRESHOLD_ADVANCES: [u8; 255] = [
    1, 1, 0, 1, 1, 0, 1, 1, 0, 1, 1, 0, 1, 1, 1, 0, 1,
    1, 1, 0, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 2, 1, 1, 1, 1, 1, 2, 1, 1, 2, 1, 1, 2, 1,
    2, 1, 1, 2, 1, 2, 1, 2, 2, 1, 2, 2, 1, 2, 2, 1, 2,
    2, 2, 2, 2, 2, 2, 1, 3, 1, 2, 3, 2, 2, 2, 2, 2, 3,
    2, 2, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 3, 2, 3,
    3, 2, 3, 3, 3, 3, 3, 3, 3, 3, 3, 4, 3, 3, 3, 4, 3,
    3, 4, 4, 4, 3, 4, 4, 4, 4, 5, 4, 4, 5, 5, 4, 5, 5,
    5, 5, 6, 5, 6, 5, 6, 6, 6, 6, 7, 6, 6, 7, 7, 7, 7,
    7, 8, 7, 9, 7, 8, 9, 8, 9, 10, 8, 10, 10, 10, 10, 10, 11,
    10, 11, 12, 12, 11, 13, 12, 13, 13, 14, 14, 14, 15, 15, 15, 17, 15,
    17, 17, 19, 17, 19, 19, 20, 20, 21, 22, 22, 23, 25, 24, 26, 26, 26,
    27, 30, 30, 29, 32, 35, 33, 37, 35, 39, 39, 43, 41, 46, 46, 48, 52,
    50, 55, 60, 58, 63, 65, 71, 69, 79, 78, 84, 87, 94, 98, 101, 109, 114,
    118, 127, 132, 143, 149, 155, 167, 175, 182, 196, 198, 214, 216, 232, 235, 244, 254,
];

fn matches_input_format(source: &MediaInfo) -> bool {
    source.width == 3840
        && source.height == 2160
        && source.video_codec == "hevc"
        && source.bit_depth == 10
        && source.pixel_format == "yuv422p10le"
        && source.color_range.as_deref() == Some("pc")
        && source.color_matrix.as_deref() == Some("bt709")
}

/// `RecordedLogParallaxRaster.SupportsAsync`: whether the clip is an EOS R50 V XF-HEVC recording
/// in Canon Log 3 and Cinema Gamut. Fails when the file cannot be opened or read.
pub(crate) fn supports(source: &MediaInfo, cancellation_token: &CancellationToken) -> Result<bool> {
    if !matches_input_format(source) {
        return Ok(false);
    }

    {
        let mut file = std::fs::File::open(&source.path)?;
        if !clip_thumbnail_reader::has_canon_log3_profile(&mut file, cancellation_token, true)? {
            return Ok(false);
        }
    }

    let calibration = clip_calibration::read(&source.path, source, cancellation_token)?;
    Ok(matches!(calibration.camera_model_name.as_deref(), Some("Canon EOS R50 V" | "EOS R50 V")))
}

/// `RecordedLogParallaxRaster.TryReadAsync`: the luma of the frame at `seek` (the first frame
/// for `None`), decoded by FFmpeg, or `None` when FFmpeg fails or the frame is not complete.
pub(crate) fn try_read(
    source: &MediaInfo,
    seek: Option<crate::TimeSpan>,
    cancellation_token: &CancellationToken,
) -> Result<Option<Vec<f32>>> {
    use crate::ffmpeg::{ffmpeg_argument_format, ffmpeg_installation, ffmpeg_process};

    let expected_bytes = source.width.checked_mul(source.height).and_then(|pixels| pixels.checked_mul(4)).ok_or(super::Error::Overflow)?;
    let seek_arguments: Vec<String> = match seek {
        Some(start) => vec!["-ss".to_string(), ffmpeg_argument_format::seconds(start)],
        None => Vec::new(),
    };
    let frame = ffmpeg_process::run_and_capture_raw_video(
        &ffmpeg_installation::locate()?.ffmpeg_path,
        |output| {
            let mut arguments: Vec<String> =
                ["-hide_banner", "-loglevel", "error", "-nostdin", "-y", "-noautorotate"].map(str::to_string).to_vec();
            arguments.extend(seek_arguments);
            arguments.extend(
                [
                    "-i",
                    source.path.as_str(),
                    "-map",
                    "0:v:0",
                    "-frames:v",
                    "1",
                    "-f",
                    "rawvideo",
                    "-pix_fmt",
                    "yuv422p10le",
                    "-threads:v",
                    "1",
                    output,
                ]
                .map(str::to_string),
            );
            arguments
        },
        expected_bytes,
        cancellation_token,
    )?;

    if frame.exit_code == 0 && frame.standard_output.len() as i64 == i64::from(expected_bytes) {
        Ok(Some(convert_to_luma(&frame.standard_output, source.width, source.height, cancellation_token)?))
    } else {
        Ok(None)
    }
}

/// `RecordedLogParallaxRaster.ConvertToLuma`: the linear luma of a planar 4:2:2 frame of
/// little-endian 16-bit words holding 10-bit codes.
pub(crate) fn convert_to_luma(source: &[u8], width: i32, height: i32, cancellation_token: &CancellationToken) -> Result<Vec<f32>> {
    let pixels = (width * height) as usize;
    let mut luma = vec![0_f32; pixels];
    throw_if_cancellation_requested(cancellation_token)?;
    if width <= 0 || height <= 0 {
        return Ok(luma);
    }

    // `MemoryMarshal.Cast<byte, ushort>` on the little-endian machines the engine runs on.
    let sample = |index: usize| u16::from_le_bytes([source[2 * index], source[2 * index + 1]]);
    let stride = width as usize;
    luma.par_chunks_mut(stride).enumerate().try_for_each(|(row, output)| {
        throw_if_cancellation_requested(cancellation_token)?;
        let first = row * stride;
        let mut x = first;
        while x < first + stride {
            let cb = (i32::from(sample(pixels + x / 2)) - 512) as f32;
            let cr = (i32::from(sample(pixels + pixels / 2 + x / 2)) - 512) as f32;
            output[x - first] = display_luma(f32::from(sample(x)), cb, cr);
            output[x + 1 - first] = display_luma(f32::from(sample(x + 1)), cb, cr);
            x += 2;
        }

        Ok::<(), super::Error>(())
    })?;
    Ok(luma)
}

fn display_luma(y: f32, cb: f32, cr: f32) -> f32 {
    let linear = linear_by_code();
    let display = display_by_code();
    let red = linear[signal_code(y + 1.5748_f32 * cr)];
    let green = linear[signal_code(y - 0.1873_f32 * cb - 0.4681_f32 * cr)];
    let blue = linear[signal_code(y + 1.8556_f32 * cb)];

    let r = linear_code(1.9238_f32 * red - 0.7987_f32 * green - 0.1251_f32 * blue);
    let g = linear_code(1.4958_f32 * green - 0.2043_f32 * red - 0.2916_f32 * blue);
    let b = linear_code(-0.4202_f32 * green - 0.0237_f32 * red + 1.4438_f32 * blue);
    parallax_descriptor::linear_luma(i32::from(display[r]), i32::from(display[g]), i32::from(display[b]))
}

fn signal_code(value: f32) -> usize {
    ((4.0 * value).round_ties_even() as i32).clamp(0, MAX_SIGNAL_CODE) as usize
}

fn linear_code(value: f32) -> usize {
    (value.round_ties_even() as i32).clamp(0, MAX_LINEAR_CODE) as usize
}

fn build_linear_decode() -> Vec<f32> {
    let mut values = vec![0_f32; MAX_SIGNAL_CODE as usize + 1];
    for (code, value) in values.iter_mut().enumerate() {
        let linear = log_curves::decode(LogCurve::CanonLog3, code as f64 / f64::from(MAX_SIGNAL_CODE));
        *value = dotnet_math::clamp((LOG3_REFLECTANCE_SCALE * linear).round_ties_even(), 0.0, f64::from(u16::MAX)) as f32;
    }

    for adjustment in DECODE_ADJUSTMENTS {
        values[usize::from(adjustment.unsigned_abs())] += f32::from(adjustment.signum());
    }

    values
}

fn build_display_transfer() -> Vec<u8> {
    let mut values = vec![0_u8; MAX_LINEAR_CODE as usize + 1];
    let mut start = 0_usize;
    let mut output = 0_i32;
    for advance in DISPLAY_THRESHOLD_ADVANCES {
        values[start..start + usize::from(advance)].fill(output as u8);
        output += 1;
        start += usize::from(advance);
    }

    values[start..].fill(u8::MAX);
    values
}

/// The tables and a frame of every kind of code against reference files written by the C# engine
/// (see `tests/parallax_oracle_tests.rs`).
#[cfg(test)]
mod oracle_tests {
    use super::*;
    use crate::corrections::tests::parallax_test_support::oracle::{self, Comparison};

    #[test]
    fn the_tables_and_a_frame_are_those_of_the_csharp_engine() {
        const NAME: &str = "the_tables_and_a_frame_are_those_of_the_csharp_engine";
        let Some(folder) = oracle::folder(NAME, "raster_luma.bin") else {
            return;
        };
        let mut comparison = Comparison::default();
        comparison.f32s("linear by code", &oracle::read_f32(&folder, "raster_linear.bin"), linear_by_code());
        comparison.bytes("display by code", &oracle::read(&folder, "raster_display.bin"), display_by_code());

        // x = 1664525 x + 1013904223 (mod 2^32), the top ten bits of each: as in the oracle.
        const WIDTH: i32 = 256;
        const HEIGHT: i32 = 64;
        let mut state = 20_260_607_u32;
        let mut planes: Vec<u8> = Vec::with_capacity((WIDTH * HEIGHT * 4) as usize);
        for _ in 0..WIDTH * HEIGHT * 2 {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            planes.extend_from_slice(&((state >> 22) as u16).to_le_bytes());
        }

        let luma = convert_to_luma(&planes, WIDTH, HEIGHT, &CancellationToken::none()).unwrap();
        comparison.f32s("luma", &oracle::read_f32(&folder, "raster_luma.bin"), &luma);
        comparison.finish(NAME);
    }
}
