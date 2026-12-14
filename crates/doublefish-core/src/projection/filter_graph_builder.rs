//! Port of src/DoubleFish.Core/Projection/FilterGraphBuilder.cs.
//!
//! Builds the FFmpeg filter graph of fast projection: split the frame, and for each circle crop
//! it (padding with black where it leaves the frame), optionally shrink it, mask it, remap it
//! with `v360` from fisheye to half-equirectangular; then stack the two eyes and apply the LUT.

use super::eye_crop_plan::EyeCropPlan;
use super::filter_graph_purpose::FilterGraphPurpose;
use super::lens_mask::{self, LensMaskShape};
use super::mask_pixel_format::MaskPixelFormat;
use super::v360_rotation::V360Rotation;
use super::{filter_graph_text, pixel_format_family, scale_filter_color_matrix, Result};
use crate::api::{ConversionSettings, EyeCalibration, LensMaskMode, MediaInfo, Rotation};
#[cfg(not(feature = "color"))]
use crate::api::{BuiltInColorTransform, ColorTransform, ColorTransformKind};

/// The graph's input pad: the first video stream of the first input.
pub(crate) const INPUT_LABEL: &str = "[0:v]";

/// The graph's output pad, to be named in `-map`.
pub(crate) const OUTPUT_LABEL: &str = "[vout]";

/// The graph for a clip and its settings. `lut_path` is the .cube file to apply after stacking
/// (`None` or empty for none); `lut_expects_full_range_code_values` says that the LUT is defined
/// on code / 1023 whatever the clip's range tag says (the C# default is false).
pub(crate) fn build(
    source: &MediaInfo,
    settings: &ConversionSettings,
    purpose: FilterGraphPurpose,
    lut_path: Option<&str>,
    lut_expects_full_range_code_values: bool,
) -> Result<String> {
    let output_eye_size_pixels = get_output_eye_size_pixels(settings, purpose);
    let single_preview = settings.is_single_fisheye && purpose.preview_max_width_pixels().is_some();

    // Names follow the source frame: "left" is the circle in the left
    // half of the frame, whichever of the viewer's eyes it belongs to.
    const LEFT_NAME: &str = "left";
    const RIGHT_NAME: &str = "right";
    let left_eye = eye_output_label(LEFT_NAME);
    let right_eye = eye_output_label(RIGHT_NAME);

    // The output always has the viewer's left eye in its left half. With
    // SwapEyes the viewer's left eye is the circle from the RIGHT half of
    // the source frame (the lens's optical paths cross).
    let stack_inputs = if settings.swap_eyes { format!("{right_eye}{left_eye}") } else { format!("{left_eye}{right_eye}") };

    let lut_path = lut_path.filter(|path| !path.is_empty());
    const STACKED: &str = "[sbs]";
    let eye_match = settings.projected_eye_match(false);
    let color_output = if eye_match.is_some() { "[beforematch]" } else { OUTPUT_LABEL };
    let stack_output = if lut_path.is_some() { STACKED } else { color_output };

    let mut graph_parts = vec![if settings.is_single_fisheye {
        format!("{INPUT_LABEL}null{}", eye_input_label(LEFT_NAME))
    } else {
        format!("{INPUT_LABEL}split=2{}{}", eye_input_label(LEFT_NAME), eye_input_label(RIGHT_NAME))
    }];
    graph_parts.extend(build_eye_chains(
        LEFT_NAME,
        source,
        &settings.left_eye,
        &settings.horizon,
        settings.lens_mask,
        output_eye_size_pixels,
        purpose.v360_interpolation,
    )?);
    if single_preview {
        graph_parts.push(format!("{left_eye}null{stack_output}"));
    } else if settings.is_single_fisheye {
        const REPEATED: &str = "[singlecopy]";
        const ORIGINAL: &str = "[singleview]";
        graph_parts.push(format!("{left_eye}split=2{ORIGINAL}{REPEATED}"));
        graph_parts.push(format!("{ORIGINAL}{REPEATED}hstack=inputs=2{stack_output}"));
    } else {
        graph_parts.extend(build_eye_chains(
            RIGHT_NAME,
            source,
            &settings.right_eye,
            &settings.horizon,
            settings.lens_mask,
            output_eye_size_pixels,
            purpose.v360_interpolation,
        )?);
        graph_parts.push(format!("{stack_inputs}hstack=inputs=2{stack_output}"));
    }

    if let Some(lut_path) = lut_path {
        let output_color =
            if purpose.preview_max_width_pixels().is_some() { preview_output_color_filter(&settings.color) } else { "" };
        graph_parts.push(format!(
            "{STACKED}{}{output_color}{color_output}",
            build_lut_chain(source, lut_path, lut_expects_full_range_code_values, None, None, false)?
        ));
    }

    if let Some(eye_match) = eye_match {
        // The two halves are now in viewing order, even after an eye swap. Do the match
        // in RGB before the encoder arranges or pads the eyes for its selected layout.
        let [r, g, b] = eye_match.gains();
        let matrix = if lut_path.is_none() && pixel_format_family::is_y_cb_cr(Some(&source.pixel_format)) {
            scale_filter_color_matrix::for_conversion_to_rgb(source.color_matrix.as_deref())
        } else {
            None
        };
        let matrix = matrix.map_or_else(String::new, |matrix| format!("in_color_matrix={matrix}:"));
        // Keep exactly the ordinary preview's RGB conversion for the reference
        // eye on both sides of Hold to compare. Preserve full precision in exports.
        let rgb = if purpose.preview_max_width_pixels().is_some() { "rgb24" } else { "gbrp16le" };
        graph_parts.push(format!(
            "{color_output}scale={matrix}flags=bilinear+accurate_rnd+full_chroma_int,format={rgb},split[refin][matchin]"
        ));
        graph_parts.push("[refin]crop=iw/2:ih:0:0[refeye]".into());
        graph_parts.push(format!(
            "[matchin]crop=iw/2:ih:iw/2:0,lutrgb=r=round(val*{r}):g=round(val*{g}):b=round(val*{b})[matcheye]"
        ));
        graph_parts.push(format!("[refeye][matcheye]hstack=inputs=2{OUTPUT_LABEL}"));
    }

    Ok(graph_parts.join(";"))
}

/// Width (and height) of one eye in the graph's output. For an export it is the setting itself.
/// For a preview it uses the allowed frame width for one eye, rounded down to an even number and
/// capped at the export size.
pub(crate) fn get_output_eye_size_pixels(settings: &ConversionSettings, purpose: FilterGraphPurpose) -> i32 {
    let Some(preview_max_width_pixels) = purpose.preview_max_width_pixels() else {
        return settings.output_eye_size_pixels;
    };

    let available_width = if settings.is_single_fisheye { preview_max_width_pixels } else { preview_max_width_pixels / 2 };
    let even_eye_size = (available_width - (available_width % 2)).max(2);
    settings.output_eye_size_pixels.min(even_eye_size)
}

fn eye_input_label(eye_name: &str) -> String {
    format!("[{eye_name}_in]")
}

fn eye_output_label(eye_name: &str) -> String {
    format!("[{eye_name}_eye]")
}

/// The chains that turn one circle of the source frame into one half-equirectangular eye.
fn build_eye_chains(
    eye_name: &str,
    source: &MediaInfo,
    eye: &EyeCalibration,
    horizon: &Rotation,
    mask_mode: LensMaskMode,
    output_eye_size_pixels: i32,
    interpolation: &str,
) -> Result<Vec<String>> {
    let number = filter_graph_text::number_i32;
    let crop = EyeCropPlan::create(eye, source.width, source.height)?;
    let mut picture_filters: Vec<String> = Vec::new();

    if crop.needs_padding() {
        let padded_width = source.width.wrapping_add(crop.pad_left_pixels).wrapping_add(crop.pad_right_pixels);
        let padded_height = source.height.wrapping_add(crop.pad_top_pixels).wrapping_add(crop.pad_bottom_pixels);
        picture_filters.push(format!(
            "pad=w={}:h={}:x={}:y={}:color=black",
            number(padded_width),
            number(padded_height),
            number(crop.pad_left_pixels),
            number(crop.pad_top_pixels)
        ));
    }

    // Offsets and sizes are even numbers (see EyeCropPlan for why), so
    // the crop filter never has to round them.
    picture_filters.push(format!(
        "crop=w={}:h={}:x={}:y={}",
        number(crop.crop_width_pixels),
        number(crop.crop_height_pixels),
        number(crop.crop_x_pixels),
        number(crop.crop_y_pixels)
    ));

    // See EyeCropPlan.GetV360InputSizePixels for when and why the crop
    // is shrunk before the remap.
    let (v360_input_width_pixels, v360_input_height_pixels) = crop.get_v360_input_size_pixels(output_eye_size_pixels);
    if v360_input_width_pixels < crop.crop_width_pixels || v360_input_height_pixels < crop.crop_height_pixels {
        picture_filters.push(format!(
            "scale=w={}:h={}:flags=bicubic",
            number(v360_input_width_pixels),
            number(v360_input_height_pixels)
        ));
    }

    let horizontal_fov_degrees =
        EyeCropPlan::get_v360_input_fov_degrees(crop.horizontal_edge_to_edge_fov_degrees, v360_input_width_pixels)?;
    let vertical_fov_degrees =
        EyeCropPlan::get_v360_input_fov_degrees(crop.vertical_edge_to_edge_fov_degrees, v360_input_height_pixels)?;
    let rotation = V360Rotation::for_eye_with_crop(eye, horizon, &crop);
    let remap_filter = build_v360_filter(horizontal_fov_degrees, vertical_fov_degrees, &rotation, output_eye_size_pixels, interpolation);

    let input = eye_input_label(eye_name);
    let output = eye_output_label(eye_name);
    if !lens_mask::is_needed(mask_mode, eye.fov_degrees, rotation.axis_tilt_degrees()) {
        picture_filters.push(remap_filter);
        return Ok(vec![format!("{input}{}{output}", picture_filters.join(","))]);
    }

    // With a mask: the picture is fixed to the mask's pixel format, then
    // merged with the black frame wherever the mask says "outside".
    let mask_format = MaskPixelFormat::for_source(source);
    picture_filters.push(format!("format={}", mask_format.name));

    let picture = format!("[{eye_name}_picture]");
    let black = format!("[{eye_name}_black]");
    let mask = format!("[{eye_name}_mask]");
    let mask_shape = get_mask_shape(eye, &crop, mask_mode, v360_input_width_pixels, v360_input_height_pixels);

    let mut chains = vec![format!("{input}{}{picture}", picture_filters.join(","))];
    chains.extend(lens_mask::build_source_chains(&mask_shape, &mask_format, &black, &mask));
    chains.push(format!("{picture}{black}{mask}{},{remap_filter}{output}", lens_mask::MERGE_FILTER));
    Ok(chains)
}

/// Where the edge of the lens's field lies in the picture that goes into `v360`.
fn get_mask_shape(
    eye: &EyeCalibration,
    crop: &EyeCropPlan,
    mask_mode: LensMaskMode,
    v360_input_width_pixels: i32,
    v360_input_height_pixels: i32,
) -> LensMaskShape {
    let scale_x = f64::from(v360_input_width_pixels) / f64::from(crop.crop_width_pixels);
    let scale_y = f64::from(v360_input_height_pixels) / f64::from(crop.crop_height_pixels);
    let edge_radius_x_pixels = eye.radius_pixels * scale_x;
    let edge_radius_y_pixels = eye.radius_pixels * scale_y;
    let mean_edge_radius_pixels = (edge_radius_x_pixels + edge_radius_y_pixels) / 2.0;

    // The middle of a picture N pixels wide is at (N - 1) / 2 when the
    // first pixel's centre is called 0.
    LensMaskShape {
        width_pixels: v360_input_width_pixels,
        height_pixels: v360_input_height_pixels,
        axis_x_pixels: (f64::from(v360_input_width_pixels - 1) / 2.0) + (crop.axis_offset_x_pixels * scale_x),
        axis_y_pixels: (f64::from(v360_input_height_pixels - 1) / 2.0) + (crop.axis_offset_y_pixels * scale_y),
        edge_radius_x_pixels,
        edge_radius_y_pixels,
        fade_width_pixels: lens_mask::get_fade_width_pixels(mask_mode, eye.fov_degrees, mean_edge_radius_pixels),
    }
}

fn build_v360_filter(
    horizontal_fov_degrees: f64,
    vertical_fov_degrees: f64,
    rotation: &V360Rotation,
    output_eye_size_pixels: i32,
    interpolation: &str,
) -> String {
    let size = filter_graph_text::number_i32(output_eye_size_pixels);
    let mut filter = format!(
        "v360=input=fisheye:ih_fov={}:iv_fov={}:output=hequirect:w={size}:h={size}:interp={interpolation}",
        filter_graph_text::number(horizontal_fov_degrees),
        filter_graph_text::number(vertical_fov_degrees)
    );

    if !rotation.is_negligible() {
        filter.push_str(&format!(
            ":yaw={}:pitch={}:roll={}:rorder={}",
            filter_graph_text::number(rotation.yaw_degrees),
            filter_graph_text::number(rotation.pitch_degrees),
            filter_graph_text::number(rotation.roll_degrees),
            V360Rotation::ROTATION_ORDER
        ));
    }

    filter
}

/// The filters that convert the picture to planar RGB and apply a 3D LUT file. The last three
/// parameters are optional in the C# (`null`, `null`, `false`).
pub(crate) fn build_lut_chain(
    source: &MediaInfo,
    lut_path: &str,
    lut_expects_full_range_code_values: bool,
    rgb_pixel_format: Option<&str>,
    input_chroma_location: Option<&str>,
    share_input_chroma_pairs: bool,
) -> Result<String> {
    let mut filters: Vec<String> = Vec::new();
    let mut conversion_options: Vec<String> = Vec::new();

    if lut_expects_full_range_code_values {
        // setrange only changes the label on the frames, not the numbers;
        // in_range tells the converter the same thing directly. Together
        // the LUT receives code / 1023 whatever the clip's tag says.
        filters.push("setrange=pc".to_string());
        conversion_options.push("in_range=pc".to_string());
    }

    if share_input_chroma_pairs {
        if source.pixel_format == "yuv420p10le" {
            filters.push("scale=in_chroma_loc=left:out_chroma_loc=left:flags=bicubic+accurate_rnd".to_string());
            filters.push("format=yuv422p10le".to_string());
        }

        // Centered point sampling uses the same chroma sample at both columns of a 4:2:2 pair.
        conversion_options.push("in_chroma_loc=center".to_string());
        conversion_options.push("flags=neighbor+accurate_rnd+full_chroma_int".to_string());
    } else if let Some(input_chroma_location) = input_chroma_location {
        conversion_options.push(format!("in_chroma_loc={input_chroma_location}"));
    }

    // A matrix is named only for a clip that is stored as YCbCr. Naming
    // one for an RGB clip makes FFmpeg convert it to YCbCr and back with
    // two different matrices (see PixelFormatFamily).
    if pixel_format_family::is_y_cb_cr(Some(&source.pixel_format)) {
        if let Some(matrix) = scale_filter_color_matrix::for_conversion_to_rgb(source.color_matrix.as_deref()) {
            conversion_options.push(format!("in_color_matrix={matrix}"));
        }
    }

    if !conversion_options.is_empty() {
        filters.push(format!("scale={}", conversion_options.join(":")));
    }

    let rgb_pixel_format = rgb_pixel_format.unwrap_or(if source.bit_depth > 8 { "gbrp10le" } else { "gbrp" });
    filters.push(format!("format={rgb_pixel_format}"));
    filters.push(format!(
        "lut3d=file={}:interp=tetrahedral",
        filter_graph_text::quote_path_for_filter_option(lut_path)?
    ));
    Ok(filters.join(","))
}

// `LutProvider.PreviewOutputColorFilter`: what a preview adds after the LUT so that the two
// full-range view-assist looks are shown as what they are.
#[cfg(feature = "color")]
use crate::color::lut_provider::preview_output_color_filter;

/// What a preview adds after the LUT so that the two full-range view-assist looks are shown as
/// what they are.
///
/// A copy of `color::lut_provider::preview_output_color_filter` (`LutProvider.PreviewOutputColorFilter`),
/// used only when this module is built without the `color` feature.
#[cfg(not(feature = "color"))]
fn preview_output_color_filter(transform: &ColorTransform) -> &'static str {
    if transform.kind == ColorTransformKind::BuiltIn
        && matches!(
            transform.built_in,
            BuiltInColorTransform::CanonLog3Rec709ViewAssist | BuiltInColorTransform::CanonLog3Rec2020ViewAssist
        )
    {
        ",setparams=range=full:color_primaries=bt709:color_trc=bt709:colorspace=gbr"
    } else {
        ""
    }
}
