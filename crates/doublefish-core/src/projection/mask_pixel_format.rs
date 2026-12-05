//! Port of src/DoubleFish.Core/Projection/MaskPixelFormat.cs.

use crate::api::MediaInfo;

/// How a pixel format lays out its planes, which decides how the `geq` filter names them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PlaneLayout {
    Yuv,
    Rgb,
    Gray,
}

/// The pixel format in which the lens mask, the black frame and the picture are merged, and the
/// code values that mean "black", "no colour" and "fully masked" in it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct MaskPixelFormat {
    pub(crate) name: String,
    pub(crate) layout: PlaneLayout,
    pub(crate) bit_depth: i32,
    pub(crate) is_full_range: bool,
}

impl MaskPixelFormat {
    /// The largest code value of a sample.
    pub(crate) fn max_code_value(&self) -> i32 {
        (1 << self.bit_depth) - 1
    }

    /// The code value of black: 16 (scaled to the bit depth) for limited-range YCbCr, else 0.
    pub(crate) fn black_code_value(&self) -> i32 {
        if self.layout == PlaneLayout::Yuv && !self.is_full_range { 16 << (self.bit_depth - 8) } else { 0 }
    }

    /// The chroma code value that means "no colour".
    pub(crate) fn neutral_chroma_code_value(&self) -> i32 {
        1 << (self.bit_depth - 1)
    }

    /// The format to merge in for a clip (`MaskPixelFormat.For` in the C#): the clip's own when it
    /// is planar YCbCr or 8-bit grey; otherwise planar RGB or 4:4:4 YCbCr of the clip's bit depth.
    pub(crate) fn for_source(source: &MediaInfo) -> MaskPixelFormat {
        let name = source.pixel_format.as_str();
        let clip_is_full_range = source.color_range.as_deref() == Some("pc");

        if let Some((is_full_range_by_name, depth)) = match_planar_yuv_name(name) {
            return MaskPixelFormat {
                name: name.to_string(),
                layout: PlaneLayout::Yuv,
                bit_depth: depth,
                is_full_range: is_full_range_by_name || clip_is_full_range,
            };
        }

        if name == "gray" {
            return MaskPixelFormat { name: name.to_string(), layout: PlaneLayout::Gray, bit_depth: 8, is_full_range: true };
        }

        let working_depth = match source.bit_depth {
            i32::MIN..=8 => 8,
            9..=10 => 10,
            11..=12 => 12,
            _ => 16,
        };
        let depth_suffix = if working_depth == 8 { String::new() } else { format!("{working_depth}le") };

        if is_rgb_name(name) {
            MaskPixelFormat { name: format!("gbrp{depth_suffix}"), layout: PlaneLayout::Rgb, bit_depth: working_depth, is_full_range: true }
        } else {
            MaskPixelFormat {
                name: format!("yuv444p{depth_suffix}"),
                layout: PlaneLayout::Yuv,
                bit_depth: working_depth,
                is_full_range: clip_is_full_range,
            }
        }
    }
}

/// The C# regular expression `^yuv(?<j>j)?(410|411|420|422|440|444)p((?<depth>9|10|12|14|16)le)?$`:
/// (has the "j" of a full-range name, bit depth), or `None` when the name is not planar YCbCr.
fn match_planar_yuv_name(name: &str) -> Option<(bool, i32)> {
    // In a .NET regular expression `$` also matches before one final line feed.
    let name = name.strip_suffix('\n').unwrap_or(name);

    let rest = name.strip_prefix("yuv")?;
    let (is_full_range_by_name, rest) = match rest.strip_prefix('j') {
        Some(rest) => (true, rest),
        None => (false, rest),
    };
    let rest = ["410", "411", "420", "422", "440", "444"].iter().find_map(|subsampling| rest.strip_prefix(subsampling))?;
    let rest = rest.strip_prefix('p')?;
    if rest.is_empty() {
        return Some((is_full_range_by_name, 8));
    }

    let depth = rest.strip_suffix("le")?;
    matches!(depth, "9" | "10" | "12" | "14" | "16").then(|| (is_full_range_by_name, depth.parse().expect("one of the listed depths")))
}

/// The C# regular expression `^(rgb|bgr|gbr|argb|abgr|0rgb|0bgr|x2rgb|x2bgr)`.
fn is_rgb_name(name: &str) -> bool {
    ["rgb", "bgr", "gbr", "argb", "abgr", "0rgb", "0bgr", "x2rgb", "x2bgr"].iter().any(|prefix| name.starts_with(prefix))
}
