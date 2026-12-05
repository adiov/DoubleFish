//! Port of src/DoubleFish.Core/Corrections/Mp4StabilizationLuma.cs.
//!
//! Streams the decoded luma of a supported R5 C MP4 into the image-only tracker.

use std::io::Read;
use std::sync::OnceLock;

use super::parallel::{self, SharedSlice};
use super::stabilization_analysis::StabilizationAnalysis;
use super::{throw_if_cancellation_requested, Error, Result};
use crate::api::{FactoryLensModel, MediaInfo};
use crate::color::{log_curves, r5c_avc_vertical_filter};
use crate::support::cmath;
use crate::CancellationToken;

/// These values are also stored with the desktop clip's saved stabilization path.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(i32)]
pub enum Transfer {
    Bt709 = 1,
    CanonLog3 = 2,
    Pq = 3,
    Hlg = 4,
    CanonLog3Full = 5,
    Bt709Avc = 6,
    CanonLog3FullAvc = 7,
}

impl Transfer {
    /// `Enum.GetValues<Transfer>()`.
    pub(crate) const VALUES: [Transfer; 7] = [
        Transfer::Bt709,
        Transfer::CanonLog3,
        Transfer::Pq,
        Transfer::Hlg,
        Transfer::CanonLog3Full,
        Transfer::Bt709Avc,
        Transfer::CanonLog3FullAvc,
    ];
}

/// `LinearLuma[transfer]`: the decoded value of each of the 1024 codes.
pub(crate) fn linear_luma(transfer: Transfer) -> &'static [f32] {
    static TABLES: [OnceLock<Vec<f32>>; 7] = [const { OnceLock::new() }; 7];
    TABLES[transfer as usize - 1].get_or_init(|| (0..1024).map(|code| decode(code, transfer)).collect())
}

pub(crate) fn is_supported(source: &MediaInfo, lens: &FactoryLensModel) -> bool {
    get_transfer(source, lens).is_some()
}

pub fn get_transfer(source: &MediaInfo, lens: &FactoryLensModel) -> Option<Transfer> {
    if !source.is_r5c_dual_fisheye_mp4(Some(lens))
        || !source.has_standard_r5c_mp4_dimensions()
        || !(source.has_matching_video_frame_rates
            && source.reported_video_frame_count.is_some_and(|count| count >= 2 && count <= i32::MAX as u32))
    {
        return None;
    }

    let color_matrix = source.color_matrix.as_deref();
    let color_transfer = source.color_transfer.as_deref();
    let color_primaries = source.color_primaries.as_deref();
    let color_range = source.color_range.as_deref();
    let pixel_format = source.pixel_format.as_str();

    let bt709 = color_matrix == Some("bt709") && color_transfer == Some("bt709") && color_primaries == Some("bt709");
    let limited = color_range == Some("tv");
    let hdr = if limited
        && !source.has_recorded_canon_log3
        && color_matrix == Some("bt2020nc")
        && color_primaries == Some("bt2020")
    {
        match color_transfer {
            Some("smpte2084") => Some(Transfer::Pq),
            Some("arib-std-b67") => Some(Transfer::Hlg),
            _ => None,
        }
    } else {
        None
    };
    if source.video_codec == "hevc" && source.bit_depth == 10 && matches!(pixel_format, "yuv420p10le" | "yuv422p10le") {
        if source.recorded_canon_log3_mp4_gamut.is_some()
            || (color_range == Some("pc")
                && color_matrix == Some("bt709")
                && color_transfer.is_none()
                && color_primaries.is_none()
                && source.has_recorded_canon_log3)
        {
            return Some(Transfer::CanonLog3Full);
        }

        if !limited {
            return None;
        }

        if bt709 {
            return Some(if source.has_recorded_canon_log3 { Transfer::CanonLog3 } else { Transfer::Bt709 });
        }

        return hdr;
    }

    if r5c_avc_vertical_filter::matches_source(source) {
        return Some(Transfer::Bt709Avc);
    }

    if !(matches!(source.width, 3840 | 4096) && source.height == 2160 && source.video_codec == "h264" && source.bit_depth == 8)
    {
        return None;
    }

    if matches!(pixel_format, "yuv420p" | "yuvj420p")
        && color_range == Some("pc")
        && color_matrix == Some("bt709")
        && color_primaries.is_none()
        && color_transfer.is_none()
        && source.has_recorded_canon_log3_cinema_gamut
    {
        return Some(Transfer::CanonLog3FullAvc);
    }

    if pixel_format == "yuv420p" { hdr } else { None }
}

/// `TrackAsync`: decodes the luma of the first `frame_count` frames with FFmpeg and hands them
/// to `analysis` in display order.
///
/// The C# reads FFmpeg's log on a task of its own; here a thread does. A cancellation kills
/// FFmpeg, which ends the stream; the function then fails with [`Error::Cancelled`].
pub(crate) fn track_async(
    source: &MediaInfo,
    transfer: Transfer,
    frame_count: i32,
    analysis: &mut StabilizationAnalysis,
    progress: Option<&mut dyn FnMut(f64)>,
    cancellation_token: &CancellationToken,
) -> Result<()> {
    use crate::ffmpeg::raw_video_output_channel::RawVideoOutputChannel;
    use crate::ffmpeg::{ffmpeg_argument_format, ffmpeg_errors, ffmpeg_installation, ffmpeg_process};

    let eight_bit = source.bit_depth == 8;
    // The buffers of `track_stream`; their sizes are checked before FFmpeg starts, as in the C#.
    let pixels = source.width.checked_mul(source.height).ok_or(Error::Overflow)?;
    pixels.checked_mul(if eight_bit { 1 } else { 2 }).ok_or(Error::Overflow)?;
    let mut channel = RawVideoOutputChannel::create()?;
    // Automatic decoder threading queues several GiB of 8K frames ahead of the tracker.
    let arguments: Vec<String> = [
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-noautorotate",
        "-threads:v",
        "4",
        "-i",
        source.path.as_str(),
        "-map",
        "0:v:0",
        "-an",
        "-sn",
        "-dn",
        "-vf",
        "extractplanes=y",
        "-pix_fmt",
        if eight_bit { "gray" } else { "gray10le" },
        "-fps_mode",
        "passthrough",
        "-frames:v",
        ffmpeg_argument_format::integer(frame_count).as_str(),
        "-threads:v",
        "1",
        "-f",
        "rawvideo",
        channel.ffmpeg_target(),
    ]
    .map(str::to_string)
    .to_vec();
    let mut process = ffmpeg_process::start(&ffmpeg_installation::locate()?.ffmpeg_path, &arguments, false)?;
    let kill = {
        let killer = process.killer();
        ffmpeg_process::register_cancellation_kill(cancellation_token, move || killer.kill())
    };
    let mut error_tail = process
        .take_standard_error()
        .and_then(|stream| std::thread::Builder::new().name("ffmpeg-log".to_string()).spawn(move || ffmpeg_process::read_tail(stream)).ok());
    let mut join_error_tail = move || error_tail.take().and_then(|thread| thread.join().ok()).unwrap_or_default();
    let outcome = (|| -> Result<()> {
        let mut tracked = 0;
        if let Some(mut stream) = channel.open(&mut process) {
            tracked = match track_stream(source, transfer, frame_count, analysis, &mut stream, progress, cancellation_token) {
                Ok(tracked) => tracked,
                // The read of a cancelled token (`ReadAtLeastAsync(..., cancellationToken)`).
                Err(Error::Io(_)) if cancellation_token.is_cancellation_requested() => return Err(Error::Cancelled),
                Err(error) => return Err(error),
            };
        }

        let exit_code = process.wait()?;
        throw_if_cancellation_requested(cancellation_token)?;
        if exit_code != 0 {
            return Err(ffmpeg_errors::create("FFmpeg could not decode the stabilization luma", exit_code, &join_error_tail()).into());
        }

        if tracked != frame_count {
            return Err(Error::invalid_data("The stabilization luma stream ended before all reported frames were decoded."));
        }

        Ok(())
    })();
    // `finally`.
    if !matches!(process.try_wait(), Ok(Some(_))) {
        ffmpeg_process::kill_process_tree(&process);
    }

    let _ = process.wait();
    join_error_tail();
    kill.finish();
    outcome
}

/// The part of the C# `TrackAsync` that needs no FFmpeg type: reads up to `frame_count` luma
/// planes of the source's size from `stream` (the raw video FFmpeg writes: one byte per sample
/// for an 8-bit source, two little-endian bytes otherwise, frames in display order), linearizes
/// each and hands it to `analysis`. Returns the number of frames tracked, which is less than
/// `frame_count` when the stream ended early.
pub(crate) fn track_stream(
    source: &MediaInfo,
    transfer: Transfer,
    frame_count: i32,
    analysis: &mut StabilizationAnalysis,
    stream: &mut dyn Read,
    mut progress: Option<&mut dyn FnMut(f64)>,
    cancellation_token: &CancellationToken,
) -> Result<i32> {
    let eight_bit = source.bit_depth == 8;
    let full_range_avc = transfer == Transfer::CanonLog3FullAvc;
    let lookup = linear_luma(transfer);
    let pixels = source.width.checked_mul(source.height).ok_or(Error::Overflow)?;
    let code_bytes = pixels.checked_mul(if eight_bit { 1 } else { 2 }).ok_or(Error::Overflow)?;
    let mut codes = vec![0_u8; code_bytes.max(0) as usize];
    let mut luma = vec![0.0_f32; pixels.max(0) as usize];
    let mut tracked = 0;
    while tracked < frame_count {
        // `ReadAtLeastAsync(codes, codes.Length, throwOnEndOfStream: false, cancellationToken)`.
        let mut bytes = 0;
        while bytes < codes.len() {
            throw_if_cancellation_requested(cancellation_token)?;
            match stream.read(&mut codes[bytes..]) {
                Ok(0) => break,
                Ok(read) => bytes += read,
                Err(error) if error.kind() == std::io::ErrorKind::Interrupted => {}
                Err(error) => return Err(Error::Io(error)),
            }
        }

        if bytes < codes.len() {
            break;
        }

        linearize(&codes, &mut luma, source.width, eight_bit, full_range_avc, lookup, cancellation_token)?;
        analysis.add_frame(&luma, cancellation_token, None)?;
        tracked += 1;
        if tracked < frame_count {
            if let Some(progress) = progress.as_mut() {
                progress(f64::from(tracked) / f64::from(frame_count));
            }
        }
    }

    Ok(tracked)
}

/// Turns the decoded codes of one frame into linear luma. Ten-bit codes are two bytes each,
/// low byte first (the C# reads them in the processor's order, which is little-endian on every
/// supported system).
pub(crate) fn linearize(
    codes: &[u8],
    luma: &mut [f32],
    width: i32,
    eight_bit: bool,
    full_range_avc: bool,
    lookup: &[f32],
    cancellation_token: &CancellationToken,
) -> Result<()> {
    let height = luma.len() as i32 / width;
    let width = width as usize;
    let shared = SharedSlice::new(luma);
    parallel::for_range(0, height, cancellation_token, |row| {
        let row = row as usize;
        let start = row * width;
        // SAFETY: every row writes only its own `width` elements.
        let destination = unsafe { shared.part(start, width) };
        if eight_bit {
            let above = &codes[row.saturating_sub(1) * width..][..width];
            let center = &codes[start..][..width];
            let below = &codes[(height as usize - 1).min(row + 1) * width..][..width];
            for x in 0..width {
                let code = if full_range_avc {
                    r5c_avc_vertical_filter::luma_code_10bit_full_range(above[x], center[x], below[x])
                } else {
                    r5c_avc_vertical_filter::luma_code_10bit(above[x], center[x], below[x])
                };
                destination[x] = lookup[code as usize];
            }

            return Ok(());
        }

        let source = &codes[start * 2..][..width * 2];
        for (x, value) in destination.iter_mut().enumerate() {
            let sample = u16::from_le_bytes([source[2 * x], source[2 * x + 1]]);
            *value = lookup[usize::from(sample & 1023)];
        }

        Ok(())
    })
}

/// `Math.Clamp(float, float, float)` for bounds in order.
fn clamp(value: f32, low: f32, high: f32) -> f32 {
    if value < low {
        low
    } else if value > high {
        high
    } else {
        value
    }
}

pub(crate) fn decode(code: i32, transfer: Transfer) -> f32 {
    // Keep full Float32 luma until the tracker splits and, for 8K, box-averages the eyes.
    if matches!(transfer, Transfer::CanonLog3Full | Transfer::CanonLog3FullAvc) {
        return log_curves::decode_canon_log3_camera_luma(code as f32 / 1023.0_f32);
    }

    let signal = clamp((code - 64) as f32 / 876.0_f32, 0.0, 1.0);
    match transfer {
        Transfer::Bt709 | Transfer::Bt709Avc => {
            if signal < 0.081_f32 {
                signal * ((1.0_f64 / 4.5) as f32)
            } else {
                cmath::pow(
                    f64::from((signal + 0.099_f32) * ((1.0_f64 / 1.099) as f32)),
                    f64::from((1.0_f64 / 0.45) as f32),
                ) as f32
            }
        }
        Transfer::CanonLog3 => log_curves::decode_canon_log3_camera_luma(signal),
        Transfer::Pq => convert_pq(signal),
        Transfer::Hlg => {
            if signal <= 0.5_f32 {
                signal * signal * (1.0_f32 / 3.0_f32)
            } else {
                (cmath::exp(f64::from((signal - 0.55991073_f32) * ((1.0_f64 / 0.17883277) as f32))) as f32 + 0.28466892_f32)
                    * (1.0_f32 / 12.0_f32)
            }
        }
        // The C# `_ => throw new ArgumentOutOfRangeException(nameof(transfer))` is for values
        // outside the enumeration, which this type cannot hold.
        Transfer::CanonLog3Full | Transfer::CanonLog3FullAvc => unreachable!("handled above"),
    }
}

fn convert_pq(signal: f32) -> f32 {
    // The observed tracking transfer applies forward PQ with the maximum input set to one nit.
    const M1: f32 = 2610.0 / 16384.0;
    const M2: f32 = 2523.0 / 4096.0 * 128.0;
    const C1: f32 = 3424.0 / 4096.0;
    const C2: f32 = 2413.0 / 4096.0 * 32.0;
    const C3: f32 = 2392.0 / 4096.0 * 32.0;
    let powered = cmath::pow(f64::from(signal * 0.0001_f32), f64::from(M1)) as f32;
    cmath::pow(f64::from((C1 + C2 * powered) / (1.0_f32 + C3 * powered)), f64::from(M2)) as f32
}
