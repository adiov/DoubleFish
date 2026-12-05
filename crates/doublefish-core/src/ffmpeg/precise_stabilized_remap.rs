//! Port of src/DoubleFish.Core/FFmpeg/PreciseStabilizedRemap.cs.
//!
//! The remap of a precise video with a stabilisation path: every source frame has its own
//! rotation (and, when the path carries one, its own rotation of the lens mask), so every frame
//! may need its own remap map.
//!
//! **Two roads, one result.** With a device projector the map of a frame is given to the device
//! ([`StabilizedFrameProjector::try_build_map`]) and the projector's kernels are used as for an
//! export without a path. Without one, or when the device refuses a frame, the map is built and
//! applied on the processor as before. Both give the same samples. A map is rebuilt only when the
//! rotation differs from the previous frame's.
//!
//! **Where the map is built.** As in the C# (`BuildMap.cu`), the projector of the cargo feature
//! `gpu` builds the map in device memory from the mappers
//! (`remap::gpu_projectors::GpuRgbProjector::try_build_map`, the kernel `build_map.wgsl` of
//! doublefish-gpu); the few pixels the kernel cannot decide are computed on the processor, so the
//! map is the processor's. Not in the C#: when the device refuses to build a map, the projector
//! builds it on the processor with the function the processor road uses and uploads it.
//! [`PreciseStabilizedRemap::device_maps_built`] counts the maps given to the device.
//!
//! Setting the environment variable `DOUBLEFISH_STABILIZE_ON_DEVICE` to `0` keeps stabilised
//! exports on the processor.

use super::Result;
use crate::api::{Rotation, StabilizationPath};
use crate::remap::{FrameResampler, RemapEyeMapper, RemapEyeRequest};

const SWITCH_VARIABLE: &str = "DOUBLEFISH_STABILIZE_ON_DEVICE";

/// What the precise export asks of the C# `CudaRgbFrameProjector`: of one created with a map per
/// frame for a stabilised clip, and (not in the C#, which names the class) of one with a fixed map.
// GPU seam: doublefish-gpu. With the cargo feature `gpu` the implementor is
// `remap::gpu_projectors::GpuRgbProjector` (below); without it no type implements this, every
// caller passes no projector and the frames take the processor road, as in the C# on a machine
// without CUDA.
pub(crate) trait StabilizedFrameProjector {
    /// Makes the map of these eyes (left to right) the map of the next frames; false when the
    /// device refuses, and for a projector with a fixed map. `requests` are what `mappers` were
    /// made from (the C# passes the mappers alone, for its device map builder).
    fn try_build_map(&mut self, requests: &[RemapEyeRequest], mappers: &[RemapEyeMapper]) -> bool;

    /// Remaps one G, B, R frame with the map built last; false when the device refuses.
    fn try_project(&mut self, input: &[u8], output: &mut [u8]) -> bool;

    #[cfg(feature = "gpu")]
    fn try_project_resident(&mut self, _source: doublefish_gpu::ResidentRgb16<'_>, _output: &mut [u8]) -> bool { false }

    /// Projects the same frame to Y'CbCr 4:4:4 with the word alignment chosen for the encoder.
    /// The result identifies the destination or requests CPU projection for this frame.
    fn try_project_yuv(&mut self, input: crate::gpu::ProjectionInput<'_>, output: crate::gpu::YuvDestination<'_>) -> crate::gpu::YuvProjection;
}

#[cfg(feature = "gpu")]
impl StabilizedFrameProjector for crate::remap::GpuRgbProjector {
    fn try_project_resident(&mut self, source: doublefish_gpu::ResidentRgb16<'_>, output: &mut [u8]) -> bool {
        crate::remap::GpuRgbProjector::try_project_resident(self, source, output)
    }
    fn try_build_map(&mut self, requests: &[RemapEyeRequest], mappers: &[RemapEyeMapper]) -> bool {
        crate::remap::GpuRgbProjector::try_build_map(self, requests, mappers)
    }

    fn try_project(&mut self, input: &[u8], output: &mut [u8]) -> bool {
        crate::remap::GpuRgbProjector::try_project(self, input, output)
    }

    fn try_project_yuv(&mut self, input: crate::gpu::ProjectionInput<'_>, output: crate::gpu::YuvDestination<'_>) -> crate::gpu::YuvProjection {
        use crate::gpu::{ProjectionInput, YuvDestination, YuvProjection};
        let host = match output {
            YuvDestination::Host(host) => host,
            #[cfg(windows)]
            YuvDestination::Shared(surface) => return self.project_shared_yuv(input, surface),
        };
        let projected = match input {
            ProjectionInput::Planar(bytes) => crate::remap::GpuRgbProjector::try_project_yuv(self, bytes, false, host),
            ProjectionInput::Resident(frame) => self.try_project_resident_yuv(frame, host),
        };
        if projected {
            YuvProjection::Host
        } else {
            YuvProjection::Unavailable
        }
    }
}

/// `Func<Rotation?, Rotation?, IReadOnlyList<RemapEyeRequest>>`: the remap requests of both eyes
/// for a correction and a mask correction.
pub(crate) type CreateRequests<'a> = Box<dyn Fn(Option<Rotation>, Option<Rotation>) -> Result<Vec<RemapEyeRequest>> + Send + 'a>;

/// `Func<Rotation, Rotation?, FrameResampler>`: the processor's resampler for a correction and a
/// mask correction.
pub(crate) type CreateResampler<'a> = Box<dyn FnMut(Rotation, Option<Rotation>) -> Result<FrameResampler> + Send + 'a>;

/// See the module text.
pub(crate) struct PreciseStabilizedRemap<'a> {
    path: StabilizationPath,
    projector: Option<Box<dyn StabilizedFrameProjector + Send + 'a>>,
    create_requests: Option<CreateRequests<'a>>,
    create_resampler: CreateResampler<'a>,
    next_source_frame: i64,

    // The processor's resampler in use and the rotations it was built for.
    processor_resampler: FrameResampler,
    processor_correction: Rotation,
    processor_mask_correction: Option<Rotation>,

    // The rotations of the last device map that was asked for, and whether it was built.
    device_correction: Option<Rotation>,
    device_mask_correction: Option<Rotation>,
    device_map_ready: bool,

    device_maps_built: i64,
    processor_frames: i64,
}

impl<'a> PreciseStabilizedRemap<'a> {
    /// The C# constructor without a projector: the frames stay on the processor.
    pub(crate) fn new(
        path: StabilizationPath,
        first_source_frame: i64,
        unstabilized: FrameResampler,
        create_resampler: CreateResampler<'a>,
    ) -> PreciseStabilizedRemap<'a> {
        Self::with_projector(path, first_source_frame, unstabilized, None, None, create_resampler)
    }

    /// - `path`: the corrections per source frame.
    /// - `first_source_frame`: the frame of the first [`Self::transform`] call.
    /// - `unstabilized`: the resampler for a frame without correction and without a mask correction.
    /// - `projector`: a projector created with a map per frame, or `None` to stay on the processor.
    /// - `create_requests`: the remap requests of both eyes for a correction and a mask correction.
    /// - `create_resampler`: the processor's resampler for a correction and a mask correction.
    pub(crate) fn with_projector(
        path: StabilizationPath,
        first_source_frame: i64,
        unstabilized: FrameResampler,
        projector: Option<Box<dyn StabilizedFrameProjector + Send + 'a>>,
        create_requests: Option<CreateRequests<'a>>,
        create_resampler: CreateResampler<'a>,
    ) -> PreciseStabilizedRemap<'a> {
        PreciseStabilizedRemap {
            path,
            projector,
            create_requests,
            create_resampler,
            next_source_frame: first_source_frame,
            processor_resampler: unstabilized,
            processor_correction: Rotation::NONE,
            processor_mask_correction: None,
            device_correction: None,
            device_mask_correction: None,
            device_map_ready: false,
            device_maps_built: 0,
            processor_frames: 0,
        }
    }

    /// False when the environment keeps stabilised exports on the processor.
    pub(crate) fn device_road_allowed() -> bool {
        std::env::var(SWITCH_VARIABLE).ok().as_deref() != Some("0")
    }

    /// Maps built for the device so far.
    pub(crate) fn device_maps_built(&self) -> i64 {
        self.device_maps_built
    }

    /// Frames [`Self::transform`] remapped on the processor so far.
    pub(crate) fn processor_frames(&self) -> i64 {
        self.processor_frames
    }

    /// Names the source frame of the next projection and, with a projector, builds its map in
    /// device memory when the rotation changed. The projector then projects this frame, or
    /// nothing when the map could not be built. [`Self::transform`] without this call takes the
    /// frames in order.
    pub(crate) fn select_frame(&mut self, source_frame: i64) -> Result<()> {
        self.next_source_frame = source_frame;
        if self.projector.is_some() {
            let correction = self.path.get_correction(source_frame)?;
            let mask_correction = self.path.get_mask_correction(source_frame)?;
            self.prepare_device_map(correction, mask_correction)?;
        }

        Ok(())
    }

    /// Not in the C#, which calls `projector.TryProjectYuv` on the projector it shares with this
    /// class: the frame named by [`Self::select_frame`] as Y'CbCr on the device. When the
    /// projector or map is unavailable, the caller uses [`Self::transform`].
    pub(crate) fn try_project_yuv(&mut self, input: crate::gpu::ProjectionInput<'_>, output: crate::gpu::YuvDestination<'_>) -> crate::gpu::YuvProjection {
        if self.device_map_ready {
            if let Some(projector) = &mut self.projector {
                return projector.try_project_yuv(input, output);
            }
        }
        crate::gpu::YuvProjection::Unavailable
    }

    /// True when the remap was given a device projector.
    pub(crate) fn has_projector(&self) -> bool {
        self.projector.is_some()
    }

    #[cfg(feature = "gpu")]
    pub(crate) fn try_project_resident(&mut self, source: doublefish_gpu::ResidentRgb16<'_>, output: &mut [u8]) -> bool {
        self.device_map_ready && self.projector.as_mut().is_some_and(|projector| projector.try_project_resident(source, output))
    }

    /// Remaps one G, B, R frame to the planar output frame: on the device when possible, else on the processor.
    pub(crate) fn transform(&mut self, input: &[u8], output: &mut [u8]) -> Result<()> {
        let source_frame = self.next_source_frame;
        self.next_source_frame = self.next_source_frame.wrapping_add(1);
        let correction = self.path.get_correction(source_frame)?;
        let mask_correction = self.path.get_mask_correction(source_frame)?;
        if self.projector.is_some()
            && self.prepare_device_map(correction, mask_correction)?
            && self.projector.as_mut().is_some_and(|projector| projector.try_project(input, output))
        {
            return Ok(());
        }

        if correction != self.processor_correction || mask_correction != self.processor_mask_correction {
            self.processor_resampler = (self.create_resampler)(correction, mask_correction)?;
            self.processor_correction = correction;
            self.processor_mask_correction = mask_correction;
        }

        self.processor_resampler.resample(input, output)?;
        self.processor_frames += 1;
        Ok(())
    }

    fn prepare_device_map(&mut self, correction: Rotation, mask_correction: Option<Rotation>) -> Result<bool> {
        if self.device_correction == Some(correction) && mask_correction == self.device_mask_correction {
            return Ok(self.device_map_ready);
        }

        self.device_correction = Some(correction);
        self.device_mask_correction = mask_correction;
        let mut mappers = Vec::new();
        // The C# dereferences both (`createRequests!`, `projector!`): they come together.
        let create_requests = self.create_requests.as_ref().expect("a projector comes with its remap requests");
        let requests = create_requests(Some(correction), mask_correction)?;
        for request in &requests {
            mappers.push(RemapEyeMapper::new(request)?);
        }

        self.device_map_ready =
            self.projector.as_mut().expect("the device map is prepared for a projector").try_build_map(&requests, &mappers);
        if self.device_map_ready {
            self.device_maps_built += 1;
        }

        Ok(self.device_map_ready)
    }
}
