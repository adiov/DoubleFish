//! Port of src/DoubleFish.Core/Timing/SourceTimecodeReadout.cs.


use crate::api::{MediaInfo, Timecode};

/// The timecode of the clip's last picture.
pub fn end(source: &MediaInfo) -> Option<Timecode> {
    let count = source.reported_video_frame_count.filter(|count| *count > 0)?;
    let start = supported_start(source)?;
    start.advanced_by(i64::from(count) - 1, source.frame_rate)
}

/// The frames (first index, count) of the clip that a trim range selects, or `None` when the
/// clip's timing is not known well enough to count them. Fails only where the C# throws
/// `OverflowException` (a trim point beyond what a `TimeSpan` of frames can hold).
#[cfg(feature = "ffmpeg")]
pub fn selected_frames(source: &MediaInfo, trim: &crate::api::TrimRange) -> crate::ffmpeg::Result<Option<(i64, i64)>> {
    use crate::ffmpeg::precise_frame_window::PreciseFrameWindow;
    use crate::TimeSpan;

    let source_count = match source.reported_video_frame_count {
        Some(count)
            if count != 0
                && source.has_matching_video_frame_rates
                && source.frame_rate.is_valid()
                && source.video_start_time == TimeSpan::ZERO =>
        {
            i64::from(count)
        }
        _ => return Ok(None),
    };

    let window = PreciseFrameWindow::create(source.frame_rate, trim, source.video_time_base, TimeSpan::ZERO)?;
    let remaining = 0.max(source_count.wrapping_sub(window.first_frame_index));
    Ok(Some((window.first_frame_index, window.frame_count.unwrap_or(remaining).min(remaining))))
}

/// The labels (first, last) of the frames a trim range selects: the C# overload
/// `Selection(MediaInfo source, TrimRange trim)`. The out marker is exclusive. Label the last
/// frame inside the selection.
#[cfg(feature = "ffmpeg")]
pub(crate) fn selection_of_trim(source: &MediaInfo, trim: &crate::api::TrimRange) -> crate::ffmpeg::Result<Option<(Timecode, Timecode)>> {
    Ok(selection(source, selected_frames(source, trim)?))
}

/// The labels (first, last) of a selection given as (first index, count). The out marker is
/// exclusive: the last label is that of the last frame inside the selection.
pub fn selection(source: &MediaInfo, frames: Option<(i64, i64)>) -> Option<(Timecode, Timecode)> {
    let (first_index, count) = frames.filter(|(_, count)| *count > 0)?;
    let start = supported_start(source)?;

    let first = start.advanced_by(first_index, source.frame_rate)?;
    let last = start.advanced_by(first_index.wrapping_add(count).wrapping_sub(1), source.frame_rate)?;
    Some((first, last))
}

fn supported_start(source: &MediaInfo) -> Option<Timecode> {
    if !source.has_matching_video_frame_rates {
        return None;
    }

    let start = source.start_timecode?;
    (start.advanced_by(0, source.frame_rate) == Some(start)).then_some(start)
}
