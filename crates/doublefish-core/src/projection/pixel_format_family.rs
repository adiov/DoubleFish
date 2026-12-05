//! Port of src/DoubleFish.Core/Projection/PixelFormatFamily.cs.

const Y_CB_CR_NAME_PREFIXES: [&str; 12] = ["yuv", "yuyv", "nv", "p0", "p2", "p4", "uyvy", "yvyu", "y210", "y212", "ayuv", "xv"];

/// True when FFmpeg's pixel format name says the picture is stored as YCbCr (luma and two colour
/// differences) rather than RGB or grey. Only such a picture needs a YCbCr matrix to become RGB;
/// naming one for an RGB picture makes FFmpeg convert it to YCbCr and back.
pub(crate) fn is_y_cb_cr(pixel_format_name: Option<&str>) -> bool {
    match pixel_format_name {
        None | Some("") => false,
        Some(name) => Y_CB_CR_NAME_PREFIXES.iter().any(|prefix| name.starts_with(prefix)),
    }
}
