//! Port of src/DoubleFish.Core/Projection/LensMask.cs.
//!
//! The lens mask of fast projection: a single black frame and a single mask frame per eye, made
//! by FFmpeg's `geq` filter in the size and pixel format of the picture that goes into `v360`,
//! and merged with the picture by `maskedmerge`. Where the mask is at its maximum the black frame
//! shows, where it is zero the picture does. Because the mask is applied before the remap it is
//! attached to the lens: rotating the view moves the black surround with the picture.

use super::filter_graph_text;
use super::mask_pixel_format::{MaskPixelFormat, PlaneLayout};
use crate::api::{ConversionSettings, LensMaskMode};
use crate::support::dotnet_math;

/// Width, in pixels of the masked picture, over which a sharp edge goes from picture to black,
/// so that the edge is not jagged.
pub(crate) const EDGE_RAMP_PIXELS: f64 = 2.0;

/// Each output eye reaches this far to either side of its centre.
const OUTPUT_HALF_FOV_DEGREES: f64 = 90.0;

/// The filter that merges picture, black frame and mask.
pub(crate) const MERGE_FILTER: &str = "maskedmerge";

/// Whether a mask has to be built: only when the output can look past the edge of the lens's
/// field of view (for [`LensMaskMode::Feathered`]: past the start of the fade).
/// `axis_tilt_degrees` is how far the centre of the output looks away from the lens axis.
pub(crate) fn is_needed(mode: LensMaskMode, fov_degrees: f64, axis_tilt_degrees: f64) -> bool {
    let output_reaches_degrees = OUTPUT_HALF_FOV_DEGREES + axis_tilt_degrees;
    match mode {
        LensMaskMode::Off => false,
        LensMaskMode::Automatic | LensMaskMode::HardEdge => fov_degrees / 2.0 < output_reaches_degrees,
        LensMaskMode::Feathered => (fov_degrees / 2.0) - get_fade_width_degrees(fov_degrees) < output_reaches_degrees,
    }
}

/// The angle, measured from the lens axis, over which the feathered mask fades: half of
/// `ConversionSettings::LENS_MASK_FEATHER_FOV_DEGREES`, or the whole half field for a lens
/// narrower than that.
pub(crate) fn get_fade_width_degrees(fov_degrees: f64) -> f64 {
    dotnet_math::min(ConversionSettings::LENS_MASK_FEATHER_FOV_DEGREES, fov_degrees) / 2.0
}

/// The width of the edge in pixels of the masked picture: [`EDGE_RAMP_PIXELS`] for a sharp edge;
/// for a feathered one the fade angle as a share of the edge radius (in an ideal fisheye angle
/// is proportional to radius), but never narrower than the sharp ramp.
pub(crate) fn get_fade_width_pixels(mode: LensMaskMode, fov_degrees: f64, edge_radius_pixels: f64) -> f64 {
    if mode != LensMaskMode::Feathered {
        return EDGE_RAMP_PIXELS;
    }

    let fade_fraction_of_radius = get_fade_width_degrees(fov_degrees) / (fov_degrees / 2.0);
    dotnet_math::max(EDGE_RAMP_PIXELS, edge_radius_pixels * fade_fraction_of_radius)
}

/// The two filter chains that make the black frame and the mask frame, ending in the given labels.
pub(crate) fn build_source_chains(shape: &LensMaskShape, format: &MaskPixelFormat, black_label: &str, mask_label: &str) -> Vec<String> {
    // One frame is all that is needed: r=1:d=1 is "one frame per second
    // for one second".
    let size = format!(
        "{}x{}",
        filter_graph_text::number_i32(shape.width_pixels),
        filter_graph_text::number_i32(shape.height_pixels)
    );
    let single_frame = format!("color=c=black:s={size}:r=1:d=1,format={}", format.name);

    let black = filter_graph_text::number_i32(format.black_code_value());
    let neutral = filter_graph_text::number_i32(format.neutral_chroma_code_value());
    let outside = build_outside_weight_expression(shape, format.max_code_value());

    // geq computes every sample of a plane from an expression. Each
    // layout names its planes differently.
    let (black_planes, mask_planes) = match format.layout {
        PlaneLayout::Yuv => (
            format!("lum={black}:cb={neutral}:cr={neutral}"),
            format!("lum='{outside}':cb='{outside}':cr='{outside}'"),
        ),
        PlaneLayout::Rgb => (format!("r={black}:g={black}:b={black}"), format!("r='{outside}':g='{outside}':b='{outside}'")),
        PlaneLayout::Gray => (format!("lum={black}"), format!("lum='{outside}'")),
    };

    vec![
        format!("{single_frame},geq={black_planes}{black_label}"),
        format!("{single_frame},geq={mask_planes}{mask_label}"),
    ]
}

/// The `geq` expression for "how much black": 0 inside the lens's field, the maximum code value
/// outside it, a linear ramp in between. `X/SW` and `Y/SH` are the luma-plane position of a
/// sample of any plane, so the same expression serves subsampled chroma planes.
fn build_outside_weight_expression(shape: &LensMaskShape, max_code_value: i32) -> String {
    let center_x = filter_graph_text::number(shape.axis_x_pixels);
    let center_y = filter_graph_text::number(shape.axis_y_pixels);
    let radius_x = filter_graph_text::number(shape.edge_radius_x_pixels);
    let radius_y = filter_graph_text::number(shape.edge_radius_y_pixels);

    // Converts "distance beyond the edge, in edge radii" to "in ramp
    // widths": the weight is 1 at the edge and falls to 0 one ramp width
    // inside it.
    let ramp_steepness = filter_graph_text::number(shape.mean_edge_radius_pixels() / shape.fade_width_pixels);

    let distance_in_radii = format!("hypot((X/SW-{center_x})/{radius_x},(Y/SH-{center_y})/{radius_y})");
    format!("{}*clip(({distance_in_radii}-1)*{ramp_steepness}+1,0,1)", filter_graph_text::number_i32(max_code_value))
}

/// Where the edge of the lens's field lies in the picture that is masked: the picture's size, the
/// position of the lens axis (pixel centres are whole numbers), the radius of the edge along each
/// axis (they differ when the crop was shrunk unevenly) and the width of the ramp or fade.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct LensMaskShape {
    pub(crate) width_pixels: i32,
    pub(crate) height_pixels: i32,
    pub(crate) axis_x_pixels: f64,
    pub(crate) axis_y_pixels: f64,
    pub(crate) edge_radius_x_pixels: f64,
    pub(crate) edge_radius_y_pixels: f64,
    pub(crate) fade_width_pixels: f64,
}

impl LensMaskShape {
    pub(crate) fn mean_edge_radius_pixels(&self) -> f64 {
        (self.edge_radius_x_pixels + self.edge_radius_y_pixels) / 2.0
    }
}
