//! Port of src/DoubleFish.Core/Api/Timecode.cs.

use std::fmt;

use super::{Error, Rational};
use crate::support::dotnet_text;
use crate::timing::TimecodeCounting;

/// A timecode: the label "hours:minutes:seconds:frames" a camera gives a frame, for example
/// `00:48:50;01`. Editors use it to find the same frame again in the camera original and in
/// every export made from it.
///
/// **Two ways of counting.** At 29.97 or 59.94 frames per second a label that simply counts 30
/// (or 60) frames per second runs slow against the clock, by 3.6 seconds per hour. *Drop-frame*
/// timecode keeps to the clock by leaving out frame labels (never pictures): the first 2 labels
/// of every minute at 29.97, the first 4 at 59.94, except in minutes 00, 10, 20, 30, 40 and 50.
/// It is written with a semicolon before the frames (`00:48:50;01`); *non-drop* timecode with a
/// colon (`00:48:50:01`). [`Self::is_drop_frame`] records which of the two the source used.
///
/// A value holds the four numbers and the flavour, not a frame rate. Whether the label exists at
/// a given rate, and which label comes N frames later, is answered by [`Self::can_count_at`] and
/// [`Self::advanced_by`].
///
/// The default is `00:00:00:00`, non-drop.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Timecode {
    hours: i32,
    minutes: i32,
    seconds: i32,
    frames: i32,
    is_drop_frame: bool,
}

impl Timecode {
    /// The largest frames field accepted: the MP4/MOV timecode track stores frames per second in one byte.
    pub const MAXIMUM_FRAMES_FIELD: i32 = 254;

    /// Creates a timecode from its four fields: hours 0 to 23, minutes and seconds 0 to 59,
    /// frames 0 to [`Self::MAXIMUM_FRAMES_FIELD`] (at 29.97 fps it only reaches 29);
    /// `is_drop_frame` is true for drop-frame counting (written with ';').
    ///
    /// Fails with [`Error::ArgumentOutOfRange`] when a field is outside its range.
    pub fn new(hours: i32, minutes: i32, seconds: i32, frames: i32, is_drop_frame: bool) -> Result<Timecode, Error> {
        Error::throw_if_negative(hours, "hours")?;
        Error::throw_if_greater_than(hours, 23, "hours")?;
        Error::throw_if_negative(minutes, "minutes")?;
        Error::throw_if_greater_than(minutes, 59, "minutes")?;
        Error::throw_if_negative(seconds, "seconds")?;
        Error::throw_if_greater_than(seconds, 59, "seconds")?;
        Error::throw_if_negative(frames, "frames")?;
        Error::throw_if_greater_than(frames, Self::MAXIMUM_FRAMES_FIELD, "frames")?;

        Ok(Timecode { hours, minutes, seconds, frames, is_drop_frame })
    }

    /// Hours, 0 to 23.
    pub fn hours(&self) -> i32 {
        self.hours
    }

    /// Minutes, 0 to 59.
    pub fn minutes(&self) -> i32 {
        self.minutes
    }

    /// Seconds, 0 to 59.
    pub fn seconds(&self) -> i32 {
        self.seconds
    }

    /// Frame within the second, starting at 0.
    pub fn frames(&self) -> i32 {
        self.frames
    }

    /// True when the source counts in drop-frame (see the type's description).
    pub fn is_drop_frame(&self) -> bool {
        self.is_drop_frame
    }

    /// Reads a timecode as cameras and FFmpeg write it: `HH:MM:SS:FF` (non-drop) or
    /// `HH:MM:SS;FF` (drop-frame; a full stop before the frames means the same). The frames
    /// field has two or three digits, the others exactly two. Spaces around the text are ignored.
    ///
    /// `None` when the text is empty, has another shape, or a field is out of range (hours over
    /// 23, minutes or seconds over 59).
    pub fn try_parse(text: &str) -> Option<Timecode> {
        if dotnet_text::is_null_or_white_space(Some(text)) {
            return None;
        }

        // Positions:  H H : M M : S S ; F F [F]
        //             0 1 2 3 4 5 6 7 8 9 10 11
        const FRAMES_START: usize = 9;
        let trimmed = dotnet_text::trim(text);

        // Every accepted character is ASCII, so anything else can be refused before indexing by byte.
        let bytes = trimmed.as_bytes();
        if !trimmed.is_ascii()
            || !(bytes.len() == FRAMES_START + 2 || bytes.len() == FRAMES_START + 3)
            || bytes[2] != b':'
            || bytes[5] != b':'
        {
            return None;
        }

        let frames_separator = bytes[8];
        let is_drop_frame = frames_separator == b';' || frames_separator == b'.';
        if !is_drop_frame && frames_separator != b':' {
            return None;
        }

        let hours = dotnet_text::try_parse_digits_i32(&trimmed[0..2]).filter(|hours| *hours <= 23)?;
        let minutes = dotnet_text::try_parse_digits_i32(&trimmed[3..5]).filter(|minutes| *minutes <= 59)?;
        let seconds = dotnet_text::try_parse_digits_i32(&trimmed[6..8]).filter(|seconds| *seconds <= 59)?;
        let frames = dotnet_text::try_parse_digits_i32(&trimmed[FRAMES_START..])
            .filter(|frames| *frames <= Self::MAXIMUM_FRAMES_FIELD)?;

        Some(Timecode { hours, minutes, seconds, frames, is_drop_frame })
    }

    /// True when this label exists at `frame_rate` (for example 30000/1001): the rate is known,
    /// the frames field is below the rate's frames per second, and the label is not one that
    /// drop-frame counting leaves out (`00:01:00;00` at 29.97, for example).
    pub fn can_count_at(&self, frame_rate: Rational) -> bool {
        TimecodeCounting::for_rate(frame_rate, self.is_drop_frame)
            .is_some_and(|counting| counting.try_get_frame_number(*self).is_some())
    }

    /// The timecode of the frame that comes `frame_count` frames after this one (before it, for a
    /// negative count) in a clip that runs at `frame_rate`.
    ///
    /// - **Drop-frame** counting is used when this value is drop-frame and the rate has a
    ///   drop-frame form: 30000/1001 and its multiples (29.97, 59.94, 119.88 fps). At any other
    ///   rate, including 23.976 and every whole-number rate, the count is non-drop and the result
    ///   is non-drop, whatever this value says, because no drop-frame form exists there.
    /// - **A non-drop value stays non-drop** at 29.97 or 59.94: the flavour the source chose is
    ///   kept, not guessed from the rate.
    /// - **Midnight.** The count wraps after 23:59:59 and the last frame to 00:00:00:00, and
    ///   backwards the other way.
    ///
    /// A rate that is not a whole number counts as the nearest one (23.976 as 24). `None` when
    /// this label does not exist at that rate (see [`Self::can_count_at`]).
    pub fn advanced_by(&self, frame_count: i64, frame_rate: Rational) -> Option<Timecode> {
        let counting = TimecodeCounting::for_rate(frame_rate, self.is_drop_frame)?;
        let frame_number = counting.try_get_frame_number(*self)?;
        Some(counting.get_timecode(frame_number.wrapping_add(frame_count)))
    }
}

/// "HH:MM:SS:FF", or "HH:MM:SS;FF" for drop-frame: the form FFmpeg's `-timecode` option reads.
impl fmt::Display for Timecode {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let frames_separator = if self.is_drop_frame { ';' } else { ':' };
        write!(
            formatter,
            "{:02}:{:02}:{:02}{frames_separator}{:02}",
            self.hours, self.minutes, self.seconds, self.frames
        )
    }
}
