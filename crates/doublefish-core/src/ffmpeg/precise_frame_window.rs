//! Port of src/DoubleFish.Core/FFmpeg/PreciseFrameWindow.cs.
//!
//! The trim range of a precise-projection export, turned into whole frames.
//!
//! **Why frames.** In precise projection the pictures travel through a pipe as bare pixels,
//! without time stamps, and the encoding process numbers them again at the clip's frame rate:
//! output frame k gets the time k / rate, exactly (30000/1001 stays 30000/1001). So the first
//! frame is at time 0, and the sound has to start at exactly that frame's time in the clip, not
//! at the trim start the user typed, or the two would be up to one frame apart.
//!
//! **Which frames.** Every frame whose time t satisfies IN <= t < OUT, where frame n of the clip
//! is at n / rate. The decoder is told to start half a frame before the first wanted frame and to
//! stop half a frame after the last, so that rounding of the times on the command line
//! (microseconds) can never gain or lose a frame. (Here "frame n" is slot n; it shows the clip's
//! picture n unless the picture starts late, see below.)
//!
//! **The clip's own time unit.** FFmpeg rounds `-ss` and `-t` to the nearest unit of the video
//! stream's time base (`MediaInfo::video_time_base`) before it compares them with the frames'
//! time stamps. In an MP4 that unit is a small fraction of a frame and changes nothing. In an MXF
//! file it is one whole frame, so "half a frame early" is half a unit, and FFmpeg rounds it down
//! for some frames and up for others. Measured at 29.97 fps on such a file: a start half a frame
//! before frames 1, 4, 7 and 10 delivered the frame before, and a length ending half a frame
//! after frames 3 and 6 lost that frame. Both times are therefore moved to the next whole unit
//! ([`at_or_after_on_the_video_clock`]), where no rounding is left to FFmpeg. That is later by
//! less than one unit, which is never later than the wanted frame itself.
//!
//! **Compared with the fast export.** For a trim start that lies on a frame, or anywhere in a
//! clip whose frame times FFmpeg reports exactly, both exports keep the same frames (checked at
//! 29.97 and 59.94 frames per second). They can differ by one frame: measured on a 23.976 fps
//! clip trimmed from 1.3 s to 3.7 s, this rule gives the 57 frames inside the range and a video
//! that starts at time 0, while the fast export wrote 58 frames and a video starting 0.04 s late.
//! The sound of a precise export starts at the first kept frame's time, so it can be up to one
//! frame shorter at its head than the fast export's.
//!
//! **Pictures that sit between the slot times.** Time slots of one frame duration are counted
//! from the start of the file, and usually the pictures sit on them. When the picture starts a
//! fraction of a frame after the file (`MediaInfo::video_start_time`; FFmpeg writes Matroska
//! files with sound that way), every picture sits that fraction off the slot times. At half a
//! frame, each picture is as near to one slot as to the next and millisecond time stamps decide:
//! measured on a 23.976 fps Matroska clip whose picture starts 0.021 s (0.50 frames) late, an
//! untrimmed precise export showed source frames 0, 0, 2, 2, 3, 4, 6, 6, 7, 9: every third
//! picture lost and another shown twice. The slot grid is therefore moved by that fraction
//! ([`PreciseFrameWindow::slot_grid_offset`], at most half a frame either way) so that pictures
//! sit on it again; the decoder's start, its length, and the constant-rate filter all use the
//! moved grid. Whole frame durations of delay are not moved: those slots are filled with repeats
//! of the first picture, so that it still appears when the sound says it should.
//!
//! **Clips that are not evenly spaced.** The frame grid n / rate is how cameras record. For
//! everything else the decoder makes the stream evenly spaced before it enters the pipe
//! (`precise_decode_command::build_constant_rate_filter`): frames the decoder had to drop in a
//! damaged clip are replaced by repeats, a picture that starts later than the sound is held from
//! time 0, and a variable frame rate is resampled to `MediaInfo::frame_rate` (its average), so
//! picture and sound stay together to within one frame. What such a clip loses in precise
//! projection is only its original, uneven frame timing; fast projection keeps that.

use super::{Error, Result};
use crate::api::{Rational, TrimRange};
use crate::support::dotnet_math;
use crate::TimeSpan;

/// A time this close to a frame's own time (in frame durations) counts as that frame's time.
/// Times arrive as multiples of 100 nanoseconds, which is 0.00003 frame durations at 300 frames
/// per second, so a trim point typed as "the time of frame 30" selects frame 30 and not frame 31.
const FRAME_TIME_TOLERANCE_FRAMES: f64 = 1e-4;

/// The decoder's start and stop lie this far (in frame durations) from the wanted frames' times.
const HALF_FRAME: f64 = 0.5;

/// A time unit shorter than this (10 microseconds) is left alone by
/// [`at_or_after_on_the_video_clock`]: times reach FFmpeg in whole microseconds, so a move to a
/// whole unit could not be written exactly, and with units this fine half a frame is thousands of
/// them anyway.
const SHORTEST_TIME_UNIT_WORTH_SNAPPING_TO_SECONDS: f64 = 10e-6;

/// A time within this fraction of a unit after a whole unit counts as that unit (floating-point noise).
const WHOLE_UNIT_TOLERANCE: f64 = 1e-6;

/// The frames of a trim range; see the module text.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct PreciseFrameWindow {
    /// Index (0 = first frame of the clip) of the first frame converted.
    pub(crate) first_frame_index: i64,

    /// Number of frames to convert; `None` = up to the end of the clip. Zero when the range holds no frame.
    pub(crate) frame_count: Option<i64>,

    /// Value for `-ss` of the decoding process: at most half a frame before the first wanted
    /// frame; `None` = start of the clip.
    pub(crate) decoder_seek: Option<TimeSpan>,

    /// Value for `-t` of the decoding process; `None` = to the end.
    pub(crate) decoder_duration: Option<TimeSpan>,

    /// Value for `-ss` of the audio input: the time of the first converted frame; `None` = start of the clip.
    pub(crate) audio_seek: Option<TimeSpan>,

    /// Value for `-t` of the audio input, ending the sound at the trim end; `None` = to the end.
    pub(crate) audio_duration: Option<TimeSpan>,

    /// How far the pictures sit from the slot times counted from the start of the file: between
    /// minus half and plus half a frame duration, and zero for a clip whose picture starts with
    /// the file or a whole number of frames after it. Slot k covers the time `k / rate` plus
    /// this. See "Pictures that sit between the slot times" in the module text.
    pub(crate) slot_grid_offset: TimeSpan,
}

impl PreciseFrameWindow {
    /// The whole clip of a file whose picture starts with the file: nothing is trimmed.
    pub(crate) const WHOLE_CLIP: PreciseFrameWindow = PreciseFrameWindow {
        first_frame_index: 0,
        frame_count: None,
        decoder_seek: None,
        decoder_duration: None,
        audio_seek: None,
        audio_duration: None,
        slot_grid_offset: TimeSpan::ZERO,
    };

    /// True when the decoder seeks to up to half a frame before the first wanted frame, so that
    /// the frames it delivers sit between the slot times of the output's grid (half way for an
    /// MP4; on the earlier slot time when the clip's time unit is a whole frame); false when it
    /// reads from the start of the clip, where frames sit on the grid. Decides how the
    /// constant-rate filter rounds (`precise_decode_command::build_constant_rate_filter`).
    pub(crate) fn seek_is_half_a_frame_early(&self) -> bool {
        self.decoder_seek.is_some()
    }

    /// Works out the frames of a trim range.
    ///
    /// - `frame_rate`: the clip's frame rate; must be valid.
    /// - `trim`: the trim range, already validated (end after start).
    /// - `video_time_base`: the video stream's time unit in seconds
    ///   (`MediaInfo::video_time_base`); when it is not known (the C# default), the decoder's
    ///   times stay half a frame from the frames.
    /// - `video_start_time`: when the clip's first picture is shown, from the start of the file
    ///   (`MediaInfo::video_start_time`; zero is the C# default). Only its fraction of a frame is
    ///   used here.
    ///
    /// Fails with an argument error when the frame rate is unknown.
    pub(crate) fn create(
        frame_rate: Rational,
        trim: &TrimRange,
        video_time_base: Rational,
        video_start_time: TimeSpan,
    ) -> Result<PreciseFrameWindow> {
        if !frame_rate.is_valid() {
            return Err(Error::argument("A valid frame rate is needed.", "frameRate"));
        }

        let frames_per_second = frame_rate.to_double();
        let frame_time = |frame_index: f64| from_seconds(frame_index / frames_per_second);
        let first_frame_at_or_after = |time: TimeSpan| -> i64 {
            0.max(((time.total_seconds() * frames_per_second) - FRAME_TIME_TOLERANCE_FRAMES).ceil() as i64)
        };

        // How far the pictures sit from the slot times, in frame durations (-0.5 .. 0.5).
        let picture_start_frames = video_start_time.total_seconds() * frames_per_second;
        let mut grid_offset_frames =
            picture_start_frames - get_whole_slots_before_first_picture(frame_rate, video_start_time) as f64;
        if grid_offset_frames.abs() < FRAME_TIME_TOLERANCE_FRAMES {
            grid_offset_frames = 0.0;
        }

        let slot_grid_offset = frame_time(grid_offset_frames)?;

        let first_frame = match trim.r#in {
            Some(trim_in) if trim_in > TimeSpan::ZERO => first_frame_at_or_after(trim_in),
            _ => 0,
        };
        let decoder_seek = if first_frame > 0 {
            Some(at_or_after_on_the_video_clock(
                frame_time(dotnet_math::max(0.0, first_frame as f64 - HALF_FRAME + grid_offset_frames))?,
                video_time_base,
            )?)
        } else {
            None
        };
        let audio_seek = if first_frame > 0 { Some(frame_time(first_frame as f64)?) } else { None };

        let Some(trim_out) = trim.out else {
            return Ok(PreciseFrameWindow {
                first_frame_index: first_frame,
                frame_count: None,
                decoder_seek,
                decoder_duration: None,
                audio_seek,
                audio_duration: None,
                slot_grid_offset,
            });
        };

        // Frames before the end: indices firstFrame .. (first frame at or after OUT) - 1.
        let frame_count = 0.max(first_frame_at_or_after(trim_out).wrapping_sub(first_frame));

        // From a start half a frame early, "count" frame durations reach half a frame past
        // the last wanted frame. From the very start of the clip the first half frame is missing.
        // (When the start was moved to a whole time unit, the end moves with it and stays
        // before the frame after the last wanted one; -frames:v is the exact limit in any case.)
        let decoder_frames = if first_frame > 0 { frame_count as f64 } else { frame_count as f64 - HALF_FRAME + grid_offset_frames };
        let decoder_duration =
            at_or_after_on_the_video_clock(frame_time(dotnet_math::max(0.0, decoder_frames))?, video_time_base)?;
        let audio_duration = trim_out - frame_time(first_frame as f64)?;

        Ok(PreciseFrameWindow {
            first_frame_index: first_frame,
            frame_count: Some(frame_count),
            decoder_seek,
            decoder_duration: Some(decoder_duration),
            audio_seek,
            audio_duration: Some(if audio_duration > TimeSpan::ZERO { audio_duration } else { TimeSpan::ZERO }),
            slot_grid_offset,
        })
    }
}

/// The number of whole slots before the clip's first picture: the picture's start time in frame
/// durations, rounded to the nearest whole number. Zero for a clip whose picture starts with the
/// file. Slot k of the output shows source frame k minus this number.
///
/// `frame_rate`: the clip's frame rate; an unknown rate gives 0. `video_start_time`: when the
/// first picture is shown, from the start of the file.
pub(crate) fn get_whole_slots_before_first_picture(frame_rate: Rational, video_start_time: TimeSpan) -> i64 {
    if frame_rate.is_valid() {
        // MidpointRounding.AwayFromZero.
        (video_start_time.total_seconds() * frame_rate.to_double()).round() as i64
    } else {
        0
    }
}

/// The first whole unit of the video stream's time base at or after `time`; `time` itself when
/// the unit is unknown or too fine to matter. See "The clip's own time unit" in the module text
/// for why the decoder's times are put there.
///
/// `time`: a start or a length for the decoding process. `video_time_base`: the video stream's
/// time unit in seconds.
pub(crate) fn at_or_after_on_the_video_clock(time: TimeSpan, video_time_base: Rational) -> Result<TimeSpan> {
    let unit_seconds = video_time_base.to_double();
    if !video_time_base.is_valid() || unit_seconds < SHORTEST_TIME_UNIT_WORTH_SNAPPING_TO_SECONDS {
        return Ok(time);
    }

    let whole_units = ((time.total_seconds() / unit_seconds) - WHOLE_UNIT_TOLERANCE).ceil();
    from_seconds(whole_units * unit_seconds)
}

/// `TimeSpan.FromSeconds`, with .NET's `OverflowException` as an error.
fn from_seconds(seconds: f64) -> Result<TimeSpan> {
    TimeSpan::try_from_seconds(seconds).ok_or(Error::Overflow)
}
