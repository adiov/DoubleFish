//! Port of src/DoubleFish.Core/Api/TrimRange.cs.

use crate::TimeSpan;

/// The part of the source clip to convert. Times are measured from the start of the source clip.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TrimRange {
    /// Where the output starts. `None` means the start of the clip. (`In` in the C#; `in` is a Rust keyword.)
    pub r#in: Option<TimeSpan>,

    /// Where the output ends (exclusive). `None` means the end of the clip.
    pub out: Option<TimeSpan>,
}

impl TrimRange {
    /// No trimming: convert the clip from its first to its last frame.
    pub const WHOLE_CLIP: TrimRange = TrimRange { r#in: None, out: None };

    /// Creates a range from its two ends.
    pub const fn new(r#in: Option<TimeSpan>, out: Option<TimeSpan>) -> TrimRange {
        TrimRange { r#in, out }
    }

    /// True when neither end is set.
    pub fn is_whole_clip(&self) -> bool {
        self.r#in.is_none() && self.out.is_none()
    }

    /// Length of the trimmed part for a clip of the given length. Ends that are not set, or that
    /// lie outside the clip, fall back to the clip's own start and end. Never negative.
    pub fn get_duration(&self, clip_duration: TimeSpan) -> TimeSpan {
        let mut start = self.r#in.unwrap_or(TimeSpan::ZERO);
        if start < TimeSpan::ZERO {
            start = TimeSpan::ZERO;
        }

        let mut end = self.out.unwrap_or(clip_duration);
        if end > clip_duration {
            end = clip_duration;
        }

        if end > start { end - start } else { TimeSpan::ZERO }
    }
}
