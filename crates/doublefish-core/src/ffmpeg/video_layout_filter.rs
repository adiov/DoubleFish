//! Port of src/DoubleFish.Core/FFmpeg/VideoLayoutFilter.cs.
//!
//! Repackages the projected eyes before the encoder's format and colour conversion.

use crate::api::{ProjectionMode, VideoOutputLayout};
use crate::projection::filter_graph_builder;

const PACKED_EYES_LABEL: &str = "[packedeyes]";

/// Appends the layout's filters to a graph that ends in the projection's output label.
///
/// # Panics
/// When `graph` is shorter than the output label (the C# throws `ArgumentOutOfRangeException`).
pub(crate) fn append(
    graph: &str,
    layout: VideoOutputLayout,
    projection: ProjectionMode,
    drop_alternate_rows: bool,
    exact_limited_10_bit_padding: bool,
) -> String {
    let projected_mono = projection == ProjectionMode::Precise && layout.is_mono();
    if layout == VideoOutputLayout::Stereo180 || layout.is_theater() || (projected_mono && layout == VideoOutputLayout::Mono180) {
        return graph.to_string();
    }

    const PROJECTED: &str = filter_graph_builder::OUTPUT_LABEL;
    let source = format!("{}{PACKED_EYES_LABEL}", &graph[..graph.len() - PROJECTED.len()]);
    const LEFT_EYE: &str = "crop=w=iw/2:h=ih:x=0:y=0:exact=1";
    const RIGHT_EYE: &str = "crop=w=iw/2:h=ih:x=ow:y=0:exact=1";
    const PAD: &str = "pad=w=iw*2:h=ih:x=iw/2:y=0:color=black";
    let stereo_split = if drop_alternate_rows { "field=top,split" } else { "split" };
    // FFmpeg's named black uses chroma 514 on limited 10-bit frames. Preserve the neutral code 512.
    let stereo_pad = if exact_limited_10_bit_padding {
        format!(
            "[eyes360];[eyes360]split[active360][padding360];[padding360]{LEFT_EYE},\
             lutyuv=y=64:u=512:v=512,split[left360][right360];[left360][active360][right360]hstack=inputs=3"
        )
    } else {
        format!(",{PAD}")
    };
    match layout {
        VideoOutputLayout::Stereo360 => format!(
            "{source};{PACKED_EYES_LABEL}{stereo_split}[leftin][rightin];[leftin]{LEFT_EYE}[left];\
             [rightin]{RIGHT_EYE}[right];[left][right]vstack{stereo_pad}{PROJECTED}"
        ),
        VideoOutputLayout::Mono180 => format!("{source};{PACKED_EYES_LABEL}{LEFT_EYE}{PROJECTED}"),
        VideoOutputLayout::Mono360 if projected_mono => format!("{source};{PACKED_EYES_LABEL}{PAD}{PROJECTED}"),
        VideoOutputLayout::Mono360 => format!("{source};{PACKED_EYES_LABEL}{LEFT_EYE},{PAD}{PROJECTED}"),
        // Stereo180 and the theater layouts returned above; an enum value outside the list
        // (ArgumentOutOfRangeException in the C#) cannot exist here.
        _ => graph.to_string(),
    }
}
