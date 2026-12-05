//! Port of src/DoubleFish.Core/FFmpeg/ExportStartTimecode.cs.
//!
//! Works out the timecode an export starts at, and the FFmpeg options that write it. Pure:
//! arithmetic and strings only.
//!
//! **The rule.** Every picture keeps the timecode it has in the source. A timecode track only
//! stores the timecode of the output's first frame and counts on from there, one label per frame,
//! so the start is
//!
//! ```text
//! source start timecode  advanced by  (index of the source frame shown in output frame 0)
//! ```
//!
//! where index 0 is the clip's first video frame, the one `MediaInfo::start_timecode` belongs to.
//! Untrimmed, that index is 0 and the timecode is the source's. With a trim start it is the
//! number of frames the trim skips, and the two projection modes choose their first frame by
//! different rules, so each has its own function here: [`get_fast_first_frame_index`] restates
//! what FFmpeg does with `-ss`, and [`get_precise_first_frame_index`] reads the frame the precise
//! export already chose (`PreciseFrameWindow`).
//!
//! **A clip whose picture starts later than the file** (`MediaInfo::video_start_time` above
//! zero, sound first). The start timecode still belongs to the first picture, not to the file's
//! time zero. Fast projection writes that picture first, so an untrimmed export starts at the
//! source's timecode. Precise projection fills the time before the first picture with repeats of
//! it; so that the real pictures after them keep their own timecodes, its output starts *earlier*
//! than the source's timecode by the number of repeats (a negative index here).
//!
//! **No timecode.** When the source states none, or its timecode cannot be counted at the clip's
//! frame rate (`Timecode::can_count_at`), the export is told to write none, in both modes; FFmpeg
//! is never left to copy one on its own.
//!
//! **Limit.** Frame indices assume evenly spaced frames at `MediaInfo::frame_rate`. For a clip
//! with a variable frame rate the index, and so the timecode of a trimmed export, is an estimate
//! from the average rate.

use super::precise_frame_window::{self, PreciseFrameWindow};
use super::ffmpeg_argument_format;
use crate::api::{MediaInfo, Rational, Timecode, TrimRange};
use crate::TimeSpan;

/// Microseconds in one second.
const MICROSECONDS_PER_SECOND: i32 = 1_000_000;

/// The unit FFmpeg's `-ss` is given in: one microsecond. Used when the clip's own time unit is unknown.
const MICROSECOND_TIME_BASE: Rational = Rational::new(1, MICROSECONDS_PER_SECOND as i64);

/// The timecode of the first frame a fast-projection export writes, or `None` to write none.
/// `source`: the probed clip. `trim`: the export's trim range.
pub(crate) fn for_fast_export(source: &MediaInfo, trim: &TrimRange) -> Option<Timecode> {
    advance(source, get_fast_first_frame_index(source, trim))
}

/// The timecode of the first frame a precise-projection export writes, or `None` to write none.
/// `source`: the probed clip. `window`: the frames the export converts.
pub(crate) fn for_precise_export(source: &MediaInfo, window: &PreciseFrameWindow) -> Option<Timecode> {
    advance(source, get_precise_first_frame_index(source, window))
}

/// Index of the source frame that a fast-projection export writes first.
///
/// The fast export passes the trim start to FFmpeg as `-ss IN` before the input
/// (`export_command_builder::add_trim_arguments`). FFmpeg 7.1 then keeps the frames whose time
/// stamp is at or after IN, with both counted in the video stream's own time unit
/// (`MediaInfo::video_time_base`) from the start of the file, and IN **rounded to the nearest
/// unit**. Measured: with a unit of 1/24000 s and frame 32 at 1.334667 s, `-ss 1.334680` (0.3
/// units late) still starts on frame 32 and `-ss 1.334690` (0.6 units late) starts on frame 33.
///
/// Frame n has the time stamp `round((videoStart + n / rate) / unit)`.
///
/// **Whole numbers only.** FFmpeg converts IN from microseconds to units with integer
/// arithmetic, halves rounded up. When the unit is a whole frame (MXF), a trim start half way
/// between two frames can be exactly half a unit: 0.650650 s is 19.5 units of 1001/30000 s,
/// FFmpeg makes it 20 and starts on frame 20 (measured). The same division in floating point
/// gives a hair under 19.5 and would name frame 19, so every step here is done on whole numbers.
///
/// The C# counts with `BigInteger`. Here the whole numbers are 128 bits wide, which holds every
/// product for the rates and time units of real files (numerators and denominators below 2^31
/// with times of thousands of years).
///
/// `source`: the probed clip; needs a valid frame rate. `trim`: the export's trim range; only its
/// start is read. Returns 0 for no trim start, or one at or before the first picture; otherwise
/// the index of the first frame kept.
pub(crate) fn get_fast_first_frame_index(source: &MediaInfo, trim: &TrimRange) -> i64 {
    let Some(trim_in) = trim.r#in.filter(|trim_in| *trim_in > TimeSpan::ZERO) else {
        return 0;
    };
    if !source.frame_rate.is_valid() {
        return 0;
    }

    let time_base = if source.video_time_base.is_valid() { source.video_time_base } else { MICROSECOND_TIME_BASE };
    let frame_rate = source.frame_rate;
    let video_start_ticks = i128::from(source.video_start_time.ticks().max(0));
    let ticks_per_second = i128::from(TimeSpan::TICKS_PER_SECOND);

    // Time stamp of frame n: (videoStart + n x rateDenominator / rateNumerator) seconds, counted in
    // units of timeBase.Numerator / timeBase.Denominator seconds; videoStart is in 100 ns steps.
    let time_stamp_of_frame = |frame_index: i64| -> i128 {
        divide_rounding_half_up(
            ((video_start_ticks * i128::from(frame_rate.numerator))
                + (i128::from(frame_index) * i128::from(frame_rate.denominator) * ticks_per_second))
                * i128::from(time_base.denominator),
            ticks_per_second * i128::from(frame_rate.numerator) * i128::from(time_base.numerator),
        )
    };

    let first_kept_time_stamp = divide_rounding_half_up(
        i128::from(get_seek_microseconds(trim_in)) * i128::from(time_base.denominator),
        i128::from(MICROSECONDS_PER_SECOND) * i128::from(time_base.numerator),
    );

    // Start two frames before a floating-point estimate and walk forward:
    // the estimate and the rounding of the time stamps can each be off by one frame.
    let estimate = ((first_kept_time_stamp as f64 * time_base.to_double()) - source.video_start_time.total_seconds())
        * frame_rate.to_double();
    let mut frame_index = 0.max((estimate.floor() as i64).wrapping_sub(2));
    while time_stamp_of_frame(frame_index) < first_kept_time_stamp {
        frame_index += 1;
    }

    frame_index
}

/// The whole microseconds FFmpeg reads from a `-ss` value: taken from the very text
/// `ffmpeg_argument_format::seconds` puts on the command line, so this cannot round differently
/// from it.
///
/// The C# parses the text as a `decimal` and multiplies by a million; the text has at most six
/// decimals, so that is its digits with the decimal point moved six places.
fn get_seek_microseconds(time: TimeSpan) -> i64 {
    let text = ffmpeg_argument_format::seconds(time);
    let (negative, digits) = match text.strip_prefix('-') {
        Some(digits) => (true, digits),
        None => (false, text.as_str()),
    };
    let (whole, decimals) = digits.split_once('.').unwrap_or((digits, ""));
    const DECIMALS: usize = 6;
    let mut microseconds: i64 = 0;
    for digit in whole.bytes().chain(decimals.bytes().chain(std::iter::repeat(b'0')).take(DECIMALS)) {
        microseconds = microseconds
            .checked_mul(10)
            .and_then(|value| value.checked_add(i64::from(digit - b'0')))
            .expect("Value was either too large or too small for an Int64.");
    }

    if negative { -microseconds } else { microseconds }
}

/// A division of two whole numbers (dividend zero or more, divisor above zero) rounded to the
/// nearest whole number, halves up: how FFmpeg converts a time from one unit to another.
fn divide_rounding_half_up(dividend: i128, divisor: i128) -> i128 {
    ((2 * dividend) + divisor) / (2 * divisor)
}

/// Index of the source frame that a precise-projection export shows in its first output frame.
///
/// The precise export numbers time slots of one frame duration from the start of the file and
/// converts slots from `PreciseFrameWindow::first_frame_index` on. The decoder's constant-rate
/// filter puts each picture into the slot nearest to its time
/// (`precise_decode_command::build_constant_rate_filter`), so when the picture starts
/// `videoStart` after the file, slot k shows source frame `k - round(videoStart x rate)`
/// (`precise_frame_window::get_whole_slots_before_first_picture`). For a camera clip that offset
/// is 0 and the result is the window's first frame.
///
/// The result is negative when the export starts before the first picture: the slots up to it
/// repeat the first picture, and counting back from its timecode keeps every real picture's
/// timecode right.
pub(crate) fn get_precise_first_frame_index(source: &MediaInfo, window: &PreciseFrameWindow) -> i64 {
    let slots_before_first_picture =
        precise_frame_window::get_whole_slots_before_first_picture(source.frame_rate, source.video_start_time);
    window.first_frame_index.wrapping_sub(slots_before_first_picture)
}

/// Adds the output options that set, or rule out, the timecode track of an MP4 or MOV file. They
/// go anywhere before the output file's name.
///
/// - **With a timecode:** `-timecode HH:MM:SS;FF`. The muxer writes a `tmcd` track that the video
///   track points to, at the output's frame rate. This replaces whatever FFmpeg would have copied.
/// - **Without:** `-metadata timecode=` removes a timecode FFmpeg copied from the first input's
///   tags (it does that on its own; this is how fast exports used to inherit the un-advanced
///   timecode), and `-write_tmcd 0` tells the muxer not to write the track whatever tags are left.
///
/// `arguments`: the argument list being built. `start_timecode`: timecode of the output's first
/// frame, or `None` for none.
pub(crate) fn add_arguments(arguments: &mut Vec<String>, start_timecode: Option<Timecode>) {
    match start_timecode {
        Some(timecode) => arguments.extend(["-timecode".to_string(), timecode.to_string()]),
        None => arguments.extend(["-metadata", "timecode=", "-write_tmcd", "0"].map(str::to_string)),
    }
}

/// The source's start timecode moved to the export's first frame; `None` when there is none to write.
fn advance(source: &MediaInfo, first_frame_index: i64) -> Option<Timecode> {
    source.start_timecode.and_then(|source_start| source_start.advanced_by(first_frame_index, source.frame_rate))
}
