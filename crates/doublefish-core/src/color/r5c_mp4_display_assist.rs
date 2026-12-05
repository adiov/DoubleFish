//! Port of src/DoubleFish.Core/Color/R5CMp4DisplayAssist.cs.

use crate::api::{BuiltInColorTransform, CanonLog3Mp4Gamut, FactoryLensModel, MediaInfo};

/// The display assist that fits the recorded colour of an EOS R5 C dual-fisheye MP4, or `None`
/// when the clip is shown in its source colour.
pub fn resolve(source: &MediaInfo, model: Option<&FactoryLensModel>) -> Option<BuiltInColorTransform> {
    if !source.is_r5c_dual_fisheye_mp4(model) || !source.has_standard_r5c_mp4_dimensions() {
        return None;
    }

    let codec = source.video_codec.as_str();
    let format = source.pixel_format.as_str();
    let hevc = codec == "hevc" && source.bit_depth == 10 && matches!(format, "yuv420p10le" | "yuv422p10le");
    let avc = codec == "h264"
        && source.bit_depth == 8
        && matches!(source.width, 3840 | 4096)
        && source.height == 2160
        && matches!(format, "yuv420p" | "yuvj420p");
    if !hevc && !avc {
        return None;
    }

    let range = source.color_range.as_deref();
    let matrix = source.color_matrix.as_deref();
    let primaries = source.color_primaries.as_deref();
    let transfer = source.color_transfer.as_deref();
    let limited_hdr = range == Some("tv")
        && matrix == Some("bt2020nc")
        && primaries == Some("bt2020")
        && !source.has_recorded_canon_log3
        && (hevc || format == "yuv420p");
    if limited_hdr && transfer == Some("smpte2084") {
        Some(BuiltInColorTransform::Bt2020PqToRec709)
    } else if limited_hdr && transfer == Some("arib-std-b67") {
        Some(BuiltInColorTransform::Bt2020HlgToRec709)
    } else if range == Some("pc")
        && matrix == Some("bt709")
        && primaries.is_none()
        && transfer.is_none()
        && source.has_recorded_canon_log3
        && source.has_recorded_canon_log3_cinema_gamut
    {
        Some(BuiltInColorTransform::CanonLog3CinemaGamutViewAssist)
    } else if source.recorded_canon_log3_mp4_gamut == Some(CanonLog3Mp4Gamut::Bt709) && hevc {
        Some(BuiltInColorTransform::CanonLog3Rec709ViewAssist)
    } else if source.recorded_canon_log3_mp4_gamut == Some(CanonLog3Mp4Gamut::Bt2020) && hevc {
        Some(BuiltInColorTransform::CanonLog3Rec2020ViewAssist)
    } else {
        None
    }
}
