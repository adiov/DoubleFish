//! Port of src/DoubleFish.Core/Corrections/RecordedLogStabilizationLuma.cs.
//!
//! Feeds the stereo tracker with the full-resolution, linearized luma of a supported Log 3 movie.

use std::io::Read;
use std::sync::OnceLock;

use super::hybrid_gyro_trajectory::HybridGyroTrajectory;
use super::hybrid_optical_analysis::HybridOpticalAnalysis;
use super::numerics::Vector3;
use super::parallel::{self, SharedSlice};
use super::{throw_if_cancellation_requested, Error, Result};
use crate::api::{FactoryLensModel, MediaInfo};
use crate::calibration::clip_thumbnail_reader;
use crate::color::log_curves;
use crate::CancellationToken;

/// `DecodeLog3.Value`: the linear luma of each of the 1024 codes.
fn decode_log3() -> &'static [f32] {
    static TABLE: OnceLock<Vec<f32>> = OnceLock::new();
    TABLE.get_or_init(|| {
        (0..1024).map(|code| log_curves::decode_canon_log3_camera_luma(code as f32 / 1023.0_f32)).collect()
    })
}

/// `AnalyzeAsync`: the recorded gyroscope path of a supported Canon Log 3 movie, corrected with
/// the image tracking of its full-resolution luma, or `None` for another clip.
///
/// The C# reads FFmpeg's log on a task of its own; here a thread does. A cancellation kills
/// FFmpeg, which ends the stream; the function then fails with [`Error::Cancelled`].
pub(crate) fn analyze_async(
    source: &MediaInfo,
    lens: &FactoryLensModel,
    measured: &[Vector3],
    step: i32,
    progress: Option<&mut dyn FnMut(f64)>,
    cancellation_token: &CancellationToken,
) -> Result<Option<doublefish_stabilizer::Trajectory>> {
    use crate::ffmpeg::raw_video_output_channel::RawVideoOutputChannel;
    use crate::ffmpeg::{ffmpeg_argument_format, ffmpeg_errors, ffmpeg_installation, ffmpeg_process};

    let Some(mut tracking) = start(source, lens, measured, step, cancellation_token)? else {
        return Ok(None);
    };
    let r#final = final_frame(measured);
    let frames_to_read = frames_to_read(r#final, step);

    let mut channel = RawVideoOutputChannel::create()?;
    let select = select_filter(step, r#final);
    let arguments: Vec<String> = [
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-noautorotate",
        "-i",
        source.path.as_str(),
        "-map",
        "0:v:0",
        "-an",
        "-sn",
        "-dn",
        "-vf",
        select.as_str(),
        "-pix_fmt",
        "gray10le",
        "-fps_mode",
        "passthrough",
        "-frames:v",
        ffmpeg_argument_format::integer(frames_to_read).as_str(),
        "-f",
        "rawvideo",
        channel.ffmpeg_target(),
    ]
    .map(str::to_string)
    .to_vec();
    let mut process = ffmpeg_process::start(&ffmpeg_installation::locate()?.ffmpeg_path, &arguments, false)?;
    let cancel = {
        let killer = process.killer();
        ffmpeg_process::register_cancellation_kill(cancellation_token, move || killer.kill())
    };
    let mut error_tail = process
        .take_standard_error()
        .and_then(|stream| std::thread::Builder::new().name("ffmpeg-log".to_string()).spawn(move || ffmpeg_process::read_tail(stream)).ok());
    let mut join_error_tail = move || error_tail.take().and_then(|thread| thread.join().ok()).unwrap_or_default();
    let outcome = (|| -> Result<doublefish_stabilizer::Trajectory> {
        if let Some(mut stream) = channel.open(&mut process) {
            match analyze_stream(source, &mut tracking, step, r#final, &mut stream, progress, cancellation_token) {
                Ok(()) => {}
                // The read of a cancelled token (`ReadExactlyAsync(codes, cancellationToken)`).
                Err(Error::Io(_)) if cancellation_token.is_cancellation_requested() => return Err(Error::Cancelled),
                Err(error) => return Err(error),
            }
        } else {
            let exit_code = process.wait()?;
            throw_if_cancellation_requested(cancellation_token)?;
            return Err(ffmpeg_errors::create("FFmpeg could not open the stabilization luma stream", exit_code, &join_error_tail())
                .into());
        }

        let exit_code = process.wait()?;
        throw_if_cancellation_requested(cancellation_token)?;
        if exit_code != 0 {
            return Err(ffmpeg_errors::create("FFmpeg could not decode the stabilization luma", exit_code, &join_error_tail()).into());
        }

        tracking.motion().to_trajectory()
    })();
    // `finally`.
    if !matches!(process.try_wait(), Ok(Some(_))) {
        ffmpeg_process::kill_process_tree(&process);
    }

    let _ = process.wait();
    join_error_tail();
    cancel.finish();
    outcome.map(Some)
}

/// The part of the C# `AnalyzeAsync` before FFmpeg is started: `None` when the clip is not a
/// supported Canon Log 3 movie, otherwise the tracker over the recorded gyroscope path.
pub(crate) fn start(
    source: &MediaInfo,
    lens: &FactoryLensModel,
    measured: &[Vector3],
    step: i32,
    cancellation_token: &CancellationToken,
) -> Result<Option<HybridOpticalAnalysis>> {
    if !(source.width == 3840
        && source.height == 2160
        && source.bit_depth == 10
        && source.color_range.as_deref() == Some("pc")
        && source.pixel_format == "yuv422p10le")
    {
        return Ok(None);
    }

    {
        let mut file = std::fs::File::open(&source.path)?;
        if !clip_thumbnail_reader::has_canon_log3_profile(&mut file, cancellation_token, false)? {
            return Ok(None);
        }
    }

    let motion = HybridGyroTrajectory::start_recording(measured, source.frame_rate, step, cancellation_token)?;
    Ok(Some(HybridOpticalAnalysis::new(
        &lens.scale_to(source.width, source.height)?,
        motion,
        source.frame_rate_fps(),
        step,
    )))
}

/// `final` of the C# `AnalyzeAsync`: the last frame of the recorded path.
pub(crate) fn final_frame(measured: &[Vector3]) -> i32 {
    measured.len() as i32 - 1
}

/// `framesToRead` of the C# `AnalyzeAsync`.
pub(crate) fn frames_to_read(r#final: i32, step: i32) -> i32 {
    1 + (r#final + step - 1) / step
}

/// The filter graph of the C# `AnalyzeAsync`: every `step`-th frame and the last one, luma only.
pub(crate) fn select_filter(step: i32, r#final: i32) -> String {
    format!("select=not(mod(n\\,{step}))+eq(n\\,{}),extractplanes=y", r#final)
}

/// The part of the C# `AnalyzeAsync` that reads the stream: the frames 0, `step`, 2 x `step`, ...
/// and `final` of the clip in display order, each a plane of the source's size with two
/// little-endian bytes per sample (gray10le).
pub(crate) fn analyze_stream(
    source: &MediaInfo,
    tracking: &mut HybridOpticalAnalysis,
    step: i32,
    r#final: i32,
    stream: &mut dyn Read,
    mut progress: Option<&mut dyn FnMut(f64)>,
    cancellation_token: &CancellationToken,
) -> Result<()> {
    let pixels = source.width.checked_mul(source.height).ok_or(Error::Overflow)?;
    let mut codes = vec![0_u8; 2_i32.checked_mul(pixels).ok_or(Error::Overflow)?.max(0) as usize];
    let mut luma = vec![0.0_f32; pixels.max(0) as usize];
    let mut frame = 0;
    loop {
        // `ReadExactlyAsync`: an early end of the stream is an `EndOfStreamException`.
        throw_if_cancellation_requested(cancellation_token)?;
        stream.read_exact(&mut codes)?;
        decode(&codes, &mut luma, source.width, cancellation_token)?;
        tracking.add_frame(&luma, frame, cancellation_token)?;
        if let Some(progress) = progress.as_mut() {
            progress(f64::from(frame) / f64::from(r#final));
        }

        if frame == r#final {
            break;
        }

        frame = (frame + step).min(r#final);
    }

    Ok(())
}

/// Ten-bit codes of two bytes each, low byte first (the C# reads them in the processor's order,
/// which is little-endian on every supported system), to linear luma.
pub(crate) fn decode(source: &[u8], destination: &mut [f32], width: i32, cancellation_token: &CancellationToken) -> Result<()> {
    let transfer = decode_log3();
    let rows = destination.len() as i32 / width;
    let width = width as usize;
    let shared = SharedSlice::new(destination);
    parallel::for_range(0, rows, cancellation_token, |row| {
        let start = row as usize * width;
        let samples = &source[start * 2..][..width * 2];
        // SAFETY: every row writes only its own `width` elements.
        let output = unsafe { shared.part(start, width) };
        for (x, value) in output.iter_mut().enumerate() {
            let sample = u16::from_le_bytes([samples[2 * x], samples[2 * x + 1]]);
            *value = transfer[usize::from(sample & 1023)];
        }

        Ok(())
    })
}
