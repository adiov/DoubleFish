//! Port of src/DoubleFish.Core/FFmpeg/OutputColorTags.cs.

use crate::api::{ColorTransform, ColorTransformKind, MediaInfo};
use crate::projection::scale_filter_color_matrix;

/// The four colour tags written into the exported video stream, using FFmpeg's names. A `None`
/// tag means "leave it as the frames arrive" (untagged sources stay untagged).
///
/// The rule: without a colour transform the picture's numbers are unchanged, so the source's
/// tags are passed through. With a colour transform (built-in log conversion or a user LUT) the
/// picture has become ordinary Rec.709 video, so it is tagged as Rec.709 with limited ("tv")
/// range, whatever the source said.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct OutputColorTags {
    /// Colour primaries, for example "bt709"; `None` to leave untouched.
    pub(crate) primaries: Option<String>,
    /// Transfer characteristics, for example "bt709"; `None` to leave untouched.
    pub(crate) transfer: Option<String>,
    /// YCbCr matrix, for example "bt709" or "bt2020nc"; `None` to leave untouched.
    pub(crate) matrix: Option<String>,
    /// "tv" (limited) or "pc" (full); `None` to leave untouched.
    pub(crate) range: Option<String>,
}

// The names FFmpeg 7.1.1's setparams filter accepts ("ffmpeg -h filter=setparams"). ffprobe uses
// the same names, but a name this list does not know is dropped rather than risking a failed export.
const KNOWN_PRIMARIES: &[&str] = &[
    "bt709", "bt470m", "bt470bg", "smpte170m", "smpte240m", "film", "bt2020", "smpte428", "smpte431", "smpte432",
    "jedec-p22", "ebu3213",
];

const KNOWN_TRANSFERS: &[&str] = &[
    "bt709", "bt470m", "bt470bg", "smpte170m", "smpte240m", "linear", "log100", "log316", "iec61966-2-4", "bt1361e",
    "iec61966-2-1", "bt2020-10", "bt2020-12", "smpte2084", "smpte428", "arib-std-b67",
];

const KNOWN_MATRICES: &[&str] = &[
    "bt709", "fcc", "bt470bg", "smpte170m", "smpte240m", "ycgco", "bt2020nc", "bt2020c", "smpte2085",
    "chroma-derived-nc", "chroma-derived-c", "ictcp",
];

impl OutputColorTags {
    /// `new OutputColorTags(primaries, transfer, matrix, range)`.
    pub(crate) fn new(primaries: Option<&str>, transfer: Option<&str>, matrix: Option<&str>, range: Option<&str>) -> OutputColorTags {
        OutputColorTags {
            primaries: primaries.map(str::to_string),
            transfer: transfer.map(str::to_string),
            matrix: matrix.map(str::to_string),
            range: range.map(str::to_string),
        }
    }

    /// The tags of standard dynamic range Rec.709 video.
    pub(crate) fn rec709_limited() -> OutputColorTags {
        OutputColorTags::new(Some("bt709"), Some("bt709"), Some("bt709"), Some("tv"))
    }

    /// Chooses the output tags for an export from the source clip's tags and the colour
    /// processing of the export. (`OutputColorTags.For` in the C#.)
    pub(crate) fn for_export(source: &MediaInfo, color: &ColorTransform) -> OutputColorTags {
        if color.kind != ColorTransformKind::None {
            return OutputColorTags::rec709_limited();
        }

        OutputColorTags {
            primaries: keep_if_known(source.color_primaries.as_deref(), KNOWN_PRIMARIES),
            transfer: keep_if_known(source.color_transfer.as_deref(), KNOWN_TRANSFERS),
            matrix: keep_if_known(source.color_matrix.as_deref(), KNOWN_MATRICES),
            range: source.color_range.as_deref().filter(|range| matches!(*range, "tv" | "pc")).map(str::to_string),
        }
    }

    /// The matrix under the name FFmpeg's scale filter uses for its `out_color_matrix` option,
    /// which knows fewer names than the tags do ("ffmpeg -h filter=scale"). `None` when the scale
    /// filter has no equivalent; the conversion then keeps whatever matrix the frames carry.
    pub(crate) fn scale_filter_matrix_name(&self) -> Option<&'static str> {
        scale_filter_color_matrix::from_tag(self.matrix.as_deref())
    }
}

fn keep_if_known(tag: Option<&str>, known_names: &[&str]) -> Option<String> {
    tag.filter(|tag| known_names.contains(tag)).map(str::to_string)
}
