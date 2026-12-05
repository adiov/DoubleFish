//! Port of src/DoubleFish.Core/Timing/TimecodeCounting.cs.

use crate::api::{Rational, Timecode};

const SECONDS_PER_MINUTE: i32 = 60;
const MINUTES_PER_HOUR: i32 = 60;
const HOURS_PER_DAY: i32 = 24;
const MINUTES_PER_DROP_FRAME_CYCLE: i32 = 10;

/// The frame rate whose multiples have a drop-frame form: 30000/1001 = 29.97 fps.
const DROP_FRAME_BASE_FRAMES_PER_SECOND: f64 = 30000.0 / 1001.0;

/// Labels of the base rate, 30, and how many of them drop-frame leaves out per minute at that rate.
const DROP_FRAME_BASE_LABELS_PER_SECOND: i32 = 30;
const DROP_FRAME_BASE_LABELS_SKIPPED_PER_MINUTE: i32 = 2;

/// How close (as a fraction of the rate) a frame rate must be to a multiple of 30000/1001 to
/// count as one. Wide enough for a rate written as 2997/100, far too narrow for 30/1, which is
/// 0.1 % away.
const DROP_FRAME_RATE_TOLERANCE: f64 = 1e-4;

/// The arithmetic of timecode at one frame rate: which frame of the day a label names, and which
/// label a frame of the day gets. Pure; no I/O.
///
/// A day of timecode is treated as a numbered row of frames, frame 0 being `00:00:00:00`. Moving
/// a timecode by N frames is then: label to frame number, add N, frame number back to label
/// (`Timecode::advanced_by`).
///
/// **Non-drop.** Every second has `labels_per_second` labels, so the frame number is simply
/// `((hours x 60 + minutes) x 60 + seconds) x labelsPerSecond + frames`.
///
/// **Drop-frame** (SMPTE ST 12-1). At the start of every minute the first
/// `labels_skipped_per_minute` labels are left out (2 at 29.97 fps, 4 at 59.94), except in
/// minutes divisible by ten. After `00:00:59;29` comes `00:01:00;02`; after `00:09:59;29` comes
/// `00:10:00;00`. Ten minutes therefore hold `600 x labelsPerSecond - 9 x skipped` frames (17982
/// at 29.97), which is what ten minutes of real time hold at 30000/1001 frames per second to
/// within a hundredth of a frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct TimecodeCounting {
    /// Frame labels in one timecode second: the frame rate rounded to a whole number (30 for 29.97, 24 for 23.976).
    pub(crate) labels_per_second: i32,

    /// Labels left out at the start of each minute not divisible by ten; 0 for non-drop counting.
    pub(crate) labels_skipped_per_minute: i32,
}

impl TimecodeCounting {
    pub(crate) const fn new(labels_per_second: i32, labels_skipped_per_minute: i32) -> TimecodeCounting {
        TimecodeCounting { labels_per_second, labels_skipped_per_minute }
    }

    /// True when labels are left out, that is, for drop-frame counting.
    pub(crate) fn is_drop_frame(&self) -> bool {
        self.labels_skipped_per_minute > 0
    }

    /// Frames in a minute whose first labels are left out.
    fn frames_per_short_minute(&self) -> i64 {
        (i64::from(SECONDS_PER_MINUTE) * i64::from(self.labels_per_second)) - i64::from(self.labels_skipped_per_minute)
    }

    /// Frames in ten minutes: one full minute and nine short ones (all ten full in non-drop counting).
    fn frames_per_ten_minutes(&self) -> i64 {
        (i64::from(MINUTES_PER_DROP_FRAME_CYCLE) * i64::from(SECONDS_PER_MINUTE) * i64::from(self.labels_per_second))
            - (i64::from(MINUTES_PER_DROP_FRAME_CYCLE - 1) * i64::from(self.labels_skipped_per_minute))
    }

    /// Frames in 24 hours of timecode; the count wraps to zero after them.
    pub(crate) fn frames_per_day(&self) -> i64 {
        self.frames_per_ten_minutes() * i64::from(MINUTES_PER_HOUR / MINUTES_PER_DROP_FRAME_CYCLE) * i64::from(HOURS_PER_DAY)
    }

    /// The counting to use for a clip (`TimecodeCounting.For` in the C#; `for` is a Rust keyword).
    ///
    /// `source_is_drop_frame` is the flavour the source's timecode states. Drop-frame counting
    /// when the source is drop-frame and the rate is a multiple of 30000/1001; otherwise non-drop
    /// counting. `None` when the rate is unknown or rounds to less than 1 or more than
    /// `Timecode::MAXIMUM_FRAMES_FIELD` + 1 labels per second.
    pub(crate) fn for_rate(frame_rate: Rational, source_is_drop_frame: bool) -> Option<TimecodeCounting> {
        if !frame_rate.is_valid() {
            return None;
        }

        let frames_per_second = frame_rate.to_double();

        // MidpointRounding.AwayFromZero.
        let rounded_frames_per_second = frames_per_second.round();
        if rounded_frames_per_second < 1.0 || rounded_frames_per_second > f64::from(Timecode::MAXIMUM_FRAMES_FIELD + 1) {
            return None;
        }

        let labels_per_second = rounded_frames_per_second as i32;
        let mut labels_skipped_per_minute = 0;
        if source_is_drop_frame && labels_per_second % DROP_FRAME_BASE_LABELS_PER_SECOND == 0 {
            let multiple = labels_per_second / DROP_FRAME_BASE_LABELS_PER_SECOND;
            let exact_drop_frame_rate = f64::from(multiple) * DROP_FRAME_BASE_FRAMES_PER_SECOND;
            if (frames_per_second - exact_drop_frame_rate).abs() <= DROP_FRAME_RATE_TOLERANCE * exact_drop_frame_rate {
                labels_skipped_per_minute = multiple * DROP_FRAME_BASE_LABELS_SKIPPED_PER_MINUTE;
            }
        }

        Some(TimecodeCounting::new(labels_per_second, labels_skipped_per_minute))
    }

    /// The number of the frame a label names, counted from `00:00:00:00` = 0. The flavour of
    /// `timecode` is not looked at: this counting's own rule is applied.
    ///
    /// `None` when the label does not exist in this counting: its frames field is not below
    /// `labels_per_second`, or it is one of the labels drop-frame leaves out.
    pub(crate) fn try_get_frame_number(&self, timecode: Timecode) -> Option<i64> {
        if timecode.frames() >= self.labels_per_second {
            return None;
        }

        let is_left_out_label = self.is_drop_frame()
            && timecode.seconds() == 0
            && timecode.frames() < self.labels_skipped_per_minute
            && timecode.minutes() % MINUTES_PER_DROP_FRAME_CYCLE != 0;
        if is_left_out_label {
            return None;
        }

        let total_minutes = (i64::from(timecode.hours()) * i64::from(MINUTES_PER_HOUR)) + i64::from(timecode.minutes());
        let label_number = (((total_minutes * i64::from(SECONDS_PER_MINUTE)) + i64::from(timecode.seconds()))
            * i64::from(self.labels_per_second))
            + i64::from(timecode.frames());

        // Every minute that has gone by took its labels away, except each tenth one.
        let minutes_that_skipped_labels = total_minutes - (total_minutes / i64::from(MINUTES_PER_DROP_FRAME_CYCLE));
        Some(label_number - (minutes_that_skipped_labels * i64::from(self.labels_skipped_per_minute)))
    }

    /// The label of a frame of the day. Numbers outside one day wrap around:
    /// [`Self::frames_per_day`] is `00:00:00:00` again and -1 is the last frame before midnight.
    pub(crate) fn get_timecode(&self, frame_number: i64) -> Timecode {
        let frames_per_day = self.frames_per_day();
        let frame_of_day = ((frame_number % frames_per_day) + frames_per_day) % frames_per_day;

        // Put the left-out labels back in, which turns the frame number into
        // a plain label number that divides evenly into seconds and minutes.
        let frames_per_ten_minutes = self.frames_per_ten_minutes();
        let ten_minute_blocks = frame_of_day / frames_per_ten_minutes;
        let frame_in_block = frame_of_day % frames_per_ten_minutes;
        let frames_in_first_minute_of_block = i64::from(SECONDS_PER_MINUTE) * i64::from(self.labels_per_second);
        let short_minutes_begun = if frame_in_block < frames_in_first_minute_of_block {
            0
        } else {
            1 + ((frame_in_block - frames_in_first_minute_of_block) / self.frames_per_short_minute())
        };
        let skipped_labels_before = ((ten_minute_blocks * i64::from(MINUTES_PER_DROP_FRAME_CYCLE - 1)) + short_minutes_begun)
            * i64::from(self.labels_skipped_per_minute);
        let label_number = frame_of_day + skipped_labels_before;

        let labels_per_second = i64::from(self.labels_per_second);
        let frames = (label_number % labels_per_second) as i32;
        let total_seconds = label_number / labels_per_second;
        let seconds = (total_seconds % i64::from(SECONDS_PER_MINUTE)) as i32;
        let total_minutes = total_seconds / i64::from(SECONDS_PER_MINUTE);
        let minutes = (total_minutes % i64::from(MINUTES_PER_HOUR)) as i32;
        let hours = (total_minutes / i64::from(MINUTES_PER_HOUR) % i64::from(HOURS_PER_DAY)) as i32;
        Timecode::new(hours, minutes, seconds, frames, self.is_drop_frame())
            .expect("a frame of the day always has a label whose fields are in range")
    }
}
