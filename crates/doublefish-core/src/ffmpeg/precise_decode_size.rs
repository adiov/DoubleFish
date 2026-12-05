//! Port of src/DoubleFish.Core/FFmpeg/PreciseDecodeSize.cs.
//!
//! Decides at which size FFmpeg hands the source frames to the remap engine in precise
//! projection: the clip's own size, or a reduced copy.
//!
//! **Why reduce at all.** The resampler looks at 4 x 4 source pixels for every output pixel
//! (bicubic). When the output shows much less detail than the source holds, neighbouring output
//! pixels land several source pixels apart, the pixels in between are never looked at, and fine
//! detail turns into moire and shimmer (measured: stripes 2.5 source pixels wide came out at full
//! contrast in a half-size export, where the correct picture is flat grey). FFmpeg's scaler
//! averages over all pixels when it reduces, so it does the reduction first and the lens model is
//! scaled to the reduced frame (`FactoryLensModel::scale_to`). The frames that cross the pipe get
//! smaller too.
//!
//! **The default rule for export and preview**, the same as the fast projection's
//! (`EyeCropPlan::LARGEST_WORTHWHILE_SHRINK_FACTOR`): reduce only when that removes more than a
//! tenth. Exact export paths can request the full raster to match the camera's export sampling.

use crate::api::{FactoryLensModel, MediaInfo};
use crate::projection::eye_crop_plan::EyeCropPlan;
use crate::support::dotnet_math;

/// A 180 degree output square corresponds to this many `FactoryEyeModel::radius_90_pixels` on the
/// source (the radius reaches 90 degrees off the axis, the square spans 90 degrees to each side).
const RADIUS_90_PER_OUTPUT_EYE_WIDTH: f64 = 2.0;

/// A bicubic sample needs a few pixels around it: the shorter side of the reduced frame never
/// goes below this many pixels.
const SMALLEST_SIDE_PIXELS: f64 = 16.0;

/// The size (width, height) at which the frames are decoded for an output of the given eye size.
///
/// Near its axis the lens spreads 180 degrees over about 2 x `radius_90_pixels` source pixels,
/// and the output spreads them over the eye size; the ratio of the two is the scale. Width and
/// height are rounded to whole pixels separately, which `FactoryLensModel::scale_to` accounts for
/// exactly.
///
/// `source`: the clip; its frame size is the largest answer. `model`: the lens model of the
/// clip's frame size. `output_eye_size_pixels`: width and height of one eye's output picture
/// (export or preview). Returns the clip's own size, or a smaller size of the same shape.
pub(crate) fn get_decode_size_pixels(source: &MediaInfo, model: &FactoryLensModel, output_eye_size_pixels: i32) -> (i32, i32) {
    let mean_radius_90_pixels = (model.left_eye.radius_90_pixels + model.right_eye.radius_90_pixels) / 2.0;
    let source_pixels_across_an_eye = RADIUS_90_PER_OUTPUT_EYE_WIDTH * mean_radius_90_pixels;
    let mut scale = f64::from(output_eye_size_pixels) / source_pixels_across_an_eye;

    // The limit is put on the scale, not on the sides separately, so that
    // the frame keeps its shape.
    scale = dotnet_math::max(scale, SMALLEST_SIDE_PIXELS / f64::from(source.width.min(source.height)));

    // Written so that a NaN scale (a broken model) also means "do not reduce".
    #[allow(clippy::neg_cmp_op_on_partial_ord)]
    if !(scale < EyeCropPlan::LARGEST_WORTHWHILE_SHRINK_FACTOR) {
        return (source.width, source.height);
    }

    (
        (f64::from(source.width) * scale).round_ties_even() as i32,
        (f64::from(source.height) * scale).round_ties_even() as i32,
    )
}
