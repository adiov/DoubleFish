//! Port of src/DoubleFish.Core/Remap/PreciseRemapRequests.cs.
//!
//! Translates [`ConversionSettings`] into what the remap engine needs: one [`RemapEyeRequest`]
//! per viewer's eye. This is the one place where the settings contract meets the engine, so the
//! export and the preview cannot disagree about it.
//!
//! What is taken from the settings:
//!
//! - The lens: `ConversionSettings::get_lens_model_with_edits`, i.e. the factory model with the
//!   user's circle centres and per-eye yaw, pitch and roll already in place and the eyes named by
//!   `swap_eyes`. The engine therefore gets no separate eye rotation or centre shift.
//! - `ConversionSettings::horizon`, the same for both eyes.
//! - `ConversionSettings::lens_mask`, see [`to_remap_mask_mode`].
//!
//! Circle radius and field of view of the settings are not used: precise projection takes the
//! image scale from the lens model.

use std::sync::Arc;

use super::remap_eye_request::RemapEyeRequest;
use super::remap_map_builder;
use super::remap_mask::{self, RemapMaskMode};
use super::remap_plan::RemapPlan;
use super::remap_plan_cache::RemapPlanCache;
use super::theater_geometry::TheaterGeometry;
use super::{Error, Result};
use crate::api::{ConversionSettings, LensMaskMode, Rotation, ViewerEye};
use crate::CancellationToken;

/// Builds the two requests, the viewer's left eye first (which is also the left half of the
/// output frame).
///
/// - `settings`: settings with a lens model.
/// - `output_eye_size_pixels`: width and height of one eye's output picture: the export size, or a smaller preview size.
/// - `source_width_pixels`, `source_height_pixels`: size of the frames that will be resampled: the clip's, or a reduced copy's for a preview.
/// - `stabilization`: the correction for this source frame, or `None` without stabilization.
/// - `mask_stabilization`: the independent rotation of the enabled feathered lens mask, if provided.
/// - `use_recorded_orientation`: whether this projection uses the recorded equirectangular orientation (the C# default is true).
///
/// Fails with [`Error::InvalidOperation`] when the settings carry no lens model, and with
/// [`Error::Argument`] when the frame size is not the model's picture resized.
pub fn create(
    settings: &ConversionSettings,
    output_eye_size_pixels: i32,
    source_width_pixels: i32,
    source_height_pixels: i32,
    stabilization: Option<Rotation>,
    mask_stabilization: Option<Rotation>,
    use_recorded_orientation: bool,
) -> Result<Vec<RemapEyeRequest>> {
    let edited_model = settings
        .get_lens_model_with_edits()
        .ok_or_else(|| Error::invalid_operation("Precise projection needs settings that carry a lens model."))?;
    let model_for_these_frames = edited_model.scale_to(source_width_pixels, source_height_pixels)?;

    let mask_mode = if mask_stabilization.is_none() { to_remap_mask_mode(settings.lens_mask) } else { RemapMaskMode::Feathered };
    let hide_neighbour_lens = !settings.is_single_fisheye
        && (mask_mode == RemapMaskMode::Feathered || settings.lens_mask == LensMaskMode::Automatic)
        && remap_mask::lens_sees_its_neighbour(&model_for_these_frames);
    let orientation = if use_recorded_orientation { settings.recorded_equirectangular_orientation } else { None };

    let for_eye = |eye: ViewerEye| RemapEyeRequest {
        lens_model: model_for_these_frames.clone(),
        eye,
        output_eye_size_pixels,
        horizon: match &orientation {
            Some(orientation) => orientation.compose(&settings.horizon),
            None => settings.horizon,
        },
        reflect_output: orientation.is_some_and(|orientation| orientation.reflect_output),
        stabilization: stabilization.unwrap_or(Rotation::NONE),
        mask_stabilization: mask_stabilization.unwrap_or(Rotation::NONE),
        mask_mode,
        hide_neighbour_lens,
        ..RemapEyeRequest::default()
    };

    Ok(vec![for_eye(ViewerEye::Left), for_eye(ViewerEye::Right)])
}

/// Builds the remap maps of both eyes, the viewer's left eye first: the requests of [`create`],
/// each turned into a map by `build_plan`. The export builds them directly
/// (`remap_map_builder::build`); the preview takes them from its cache
/// (`RemapPlanCache::get_or_build`).
///
/// `single_view`: for a single-fisheye source, build only its one view for preview and playback
/// (otherwise the same map is returned twice).
#[allow(clippy::too_many_arguments)]
pub fn build_plans(
    settings: &ConversionSettings,
    output_eye_size_pixels: i32,
    source_width_pixels: i32,
    source_height_pixels: i32,
    build_plan: impl Fn(&RemapEyeRequest) -> Result<Arc<RemapPlan>>,
    stabilization: Option<Rotation>,
    mask_stabilization: Option<Rotation>,
    single_view: bool,
) -> Result<Vec<Arc<RemapPlan>>> {
    let requests = create(
        settings,
        output_eye_size_pixels,
        source_width_pixels,
        source_height_pixels,
        stabilization,
        mask_stabilization,
        true,
    )?;
    if !settings.is_single_fisheye {
        return requests.iter().map(build_plan).collect();
    }

    let plan = build_plan(&requests[0])?;
    Ok(if single_view { vec![plan] } else { vec![Arc::clone(&plan), plan] })
}

/// Builds the maps of a Theater picture: one for `mono`, else the viewer's left eye first.
#[allow(clippy::too_many_arguments)]
pub fn build_theater_plans(
    settings: &ConversionSettings,
    theater: &TheaterGeometry,
    mono: bool,
    source_width: i32,
    source_height: i32,
    cancellation_token: &CancellationToken,
    cache: Option<&RemapPlanCache>,
    stabilization: Option<Rotation>,
    mask_stabilization: Option<Rotation>,
) -> Result<Vec<Arc<RemapPlan>>> {
    let requests =
        create(settings, theater.width(), source_width, source_height, stabilization, mask_stabilization, false)?;
    let build = |request: &RemapEyeRequest| -> Result<Arc<RemapPlan>> {
        match cache {
            Some(cache) => cache.get_or_build_theater(request, Some(theater), cancellation_token),
            None => Ok(Arc::new(remap_map_builder::build_theater(request, theater, cancellation_token)?)),
        }
    };
    Ok(if mono { vec![build(&requests[0])?] } else { vec![build(&requests[0])?, build(&requests[1])?] })
}

/// The engine's mask for a mask setting. Precise projection always knows where the lens's field
/// ends, so [`LensMaskMode::Automatic`] needs no "only when visible" rule here: it is simply the
/// sharp edge. With any mask on, a lens that sees more than a half sphere also gets the sideways
/// fade that hides its neighbour lens (`remap_mask::neighbour_lens_opacity`).
pub fn to_remap_mask_mode(mode: LensMaskMode) -> RemapMaskMode {
    match mode {
        LensMaskMode::Automatic | LensMaskMode::HardEdge => RemapMaskMode::HardEdge,
        LensMaskMode::Off => RemapMaskMode::None,
        LensMaskMode::Feathered => RemapMaskMode::Feathered,
    }
}
