//! Port of the host side of src/DoubleFish.Core/Color/Cuda/CudaHqFrameDeveloper.cs and
//! CudaQuickFrameDeveloper.cs: which tables go to the device when. The kernels themselves are those of
//! the crate `doublefish-gpu` on wgpu (`HqFrameDeveloper`, `QuickFrameDeveloper`), which knows only
//! arrays; this file takes them from the colour types of this crate. Compiled with the cargo feature
//! `gpu` only.
//!
//! The C# compares the recipe, the colour table and the Bayer preparation it uploaded last by
//! reference. A reference to a value that was replaced in place would compare equal here, so the
//! caller hands them over in an `Arc` and the developer keeps the `Arc` it uploaded.
//!
//! The export projector can consume the HQ developer's resident packed picture. Other clients ask
//! for the RGB words in host memory. The session supplies decoded Bayer mosaics, or during playback
//! with a projector the four signed CRX component planes (`CanDevelopComponents`, kernel
//! `componentsToBayer`), which the device turns into the same mosaic.

use std::sync::Arc;

use doublefish_crx::{CrxScale, CrxStreamInfo};
use doublefish_gpu::{
    GpuContext, HqCalibratedBayer, HqComponentStream, HqCrop, HqFrameDeveloper, HqOptics, HqRecipe, HqSetup, HqTable, QuickFrameDeveloper,
};

use super::hq_color_recipe::HqColorRecipe;
use super::linear_hq_bayer::{self, LinearHqBayer};
use super::quick_color_recipe::QuickColorRecipe;
use super::raw_profile_lut::RawProfileLut;
use crate::calibration::raw_calibration_tables::RawCalibrationTables;
use crate::calibration::raw_lens_profile::WORKER_TABLE_ROW;
use crate::calibration::raw_optical_corrections::RawOpticalCorrections;

/// `ProfileLength`.
const PROFILE_LENGTH: usize = 5 * WORKER_TABLE_ROW;

/// The mosaic and the picture inside it (`CrxSize`, `CrxRect`) as the device developers take them;
/// `None` when a number is negative.
fn device_sizes(width: i32, height: i32, crop: (i32, i32, i32, i32)) -> Option<(usize, usize, HqCrop)> {
    let size = |value: i32| usize::try_from(value).ok();
    Some((size(width)?, size(height)?, HqCrop { x: size(crop.0)?, y: size(crop.1)?, width: size(crop.2)?, height: size(crop.3)? }))
}

fn is_uploaded<T>(uploaded: &Option<Arc<T>>, value: &Arc<T>) -> bool {
    uploaded.as_ref().is_some_and(|uploaded| Arc::ptr_eq(uploaded, value))
}

/// `CudaHqFrameDeveloper`: baseline HQ RAW development on the device, with optional lens and colour
/// corrections.
pub(crate) struct DeviceHqFrameDeveloper {
    developer: HqFrameDeveloper<'static>,
    calibration: &'static RawCalibrationTables,
    fuse_camera_matrix: bool,
    plane_length: usize,
    #[cfg(test)]
    picture_length: usize,
    profile_values: [f32; PROFILE_LENGTH],
    uploaded_recipe: Option<Arc<HqColorRecipe>>,
    uploaded_white_balance: Option<(i32, i32, i32)>,
    uploaded_table: Option<Arc<RawProfileLut>>,
    uploaded_bayer_preparation: Option<Arc<LinearHqBayer>>,
    usable: bool,
    /// For tests: the next development fails as a lost device would make it.
    #[cfg(test)]
    pub(crate) fail_next_development: bool,
    /// Of the last development: the time until everything was handed to the device, and the time
    /// until the picture was back (the kernels run inside the second).
    #[cfg(test)]
    pub(crate) last_times: (std::time::Duration, std::time::Duration),
}

pub(crate) enum DeviceDevelopment {
    Failed,
    ReadBack,
    Projected,
}

impl DeviceHqFrameDeveloper {
    /// `CudaHqFrameDeveloper.TryCreate`: reserves the planes and uploads what never changes (the
    /// forward table, the linear-to-working table, the dither offsets). `None` when the device cannot
    /// hold the frame or the tables do not have the lengths of the kernels. `crop` is (X, Y, width,
    /// height). The C# also uploads the camera matrix of the first recipe here; it goes with every
    /// recipe in [`Self::try_develop`].
    ///
    /// `component_stream` is the CRX stream whose component planes [`Self::develop_for_output`] may be
    /// given in place of the mosaic. As in the C#, a stream the kernel `componentsToBayer` is not made
    /// for (another encoding, plane count or bit depth, or a mosaic of another size) is dropped and the
    /// developer takes mosaics only.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn try_create(
        context: &'static GpuContext,
        width: i32,
        height: i32,
        crop: (i32, i32, i32, i32),
        calibration: &'static RawCalibrationTables,
        fuse_camera_matrix: bool,
        use_calibrated_bayer: bool,
        use_nominal_bayer: bool,
        component_stream: Option<&CrxStreamInfo>,
    ) -> Option<DeviceHqFrameDeveloper> {
        // `componentStream is not { EncodingType: 3, PlaneCount: 4, MedianBits: 12 } stream ||
        // stream.GetMosaicSize(CrxScale.Full) != size`: no component input.
        let component_stream = component_stream
            .filter(|stream| {
                let mosaic = stream.get_mosaic_size(CrxScale::Full);
                stream.encoding_type == 3 && stream.plane_count == 4 && stream.median_bits == 12 && (mosaic.width, mosaic.height) == (width, height)
            })
            .and_then(|stream| {
                Some(HqComponentStream {
                    plane_width: usize::try_from(stream.plane_width()).ok()?,
                    median_bits: u32::try_from(stream.median_bits).ok()?,
                    cfa_layout: stream.cfa_layout as u32,
                })
            });
        let (width, height, crop) = device_sizes(width, height, crop)?;
        let calibrated_bayer = use_calibrated_bayer
            .then(|| HqCalibratedBayer { nominal: use_nominal_bayer, dither: linear_hq_bayer::get_dither(use_nominal_bayer) });
        let setup = HqSetup {
            width,
            height,
            crop,
            forward: calibration.forward(),
            linear_to_working: calibration.hq_linear_to_working(),
            calibrated_bayer,
            component_stream,
        };
        let developer = HqFrameDeveloper::new(context, &setup).ok()?;
        Some(DeviceHqFrameDeveloper {
            developer,
            calibration,
            fuse_camera_matrix,
            plane_length: width * height,
            #[cfg(test)]
            picture_length: crop.width * crop.height,
            profile_values: [0.0; PROFILE_LENGTH],
            uploaded_recipe: None,
            uploaded_white_balance: None,
            uploaded_table: None,
            uploaded_bayer_preparation: None,
            usable: true,
            #[cfg(test)]
            fail_next_development: false,
            #[cfg(test)]
            last_times: Default::default(),
        })
    }

    /// True when the kernels of a developer made with `fuse_camera_matrix` are specified to write the
    /// words of `hq_frame_developer::develop` (without its detail stages) for this recipe and this
    /// preparation. They are not when
    ///
    /// - the kernel `cameraMatrix` contracts the matrix products (`fuseCameraMatrix ||
    ///   recipe.RequiresFusedCudaMatrix`), which the processor does only for its detail stages
    ///   (`UsesCudaDetailMath`), or
    /// - the frame has a calibrated Bayer preparation: the kernel `workingBayerCalibrated` takes its
    ///   dither offset at `(x + 1) * (y + 1)` ("CUDA's Bayer preparation numbers the reflected-column
    ///   staging grid one column to the right of the sensor grid"), `LinearHqBayer.PrepareRow` at
    ///   `x * (y + 1)`, and for some cameras the processor has codes of its own besides
    ///   (`AddHqCpuBlackBeforeTruncation`).
    pub(crate) fn gives_processor_words(
        fuse_camera_matrix: bool,
        recipe: &HqColorRecipe,
        bayer_preparation: Option<&LinearHqBayer>,
    ) -> bool {
        !fuse_camera_matrix && !recipe.requires_fused_cuda_matrix() && bayer_preparation.is_none()
    }

    /// `TryDevelop`: develops the mosaic and copies the packed 16-bit R, G, B picture back. The stages
    /// run in the processor developer's order: peripheral illumination and white balance on the
    /// camera-linear mosaic, chromatic aberration on that mosaic, the demosaic and colour recipe, and
    /// last the installed colour table on the developed picture. False when the device did not
    /// develop the frame; after a failure of the device every later call answers false too.
    #[allow(clippy::too_many_arguments)]
    #[cfg(test)]
    pub(crate) fn try_develop(
        &mut self,
        mosaic: &[u16],
        recipe: &Arc<HqColorRecipe>,
        white_balance: (i32, i32, i32),
        rgb: &mut [u16],
        optics: Option<&RawOpticalCorrections>,
        table: Option<&Arc<RawProfileLut>>,
        bayer_preparation: Option<&Arc<LinearHqBayer>>,
    ) -> bool {
        if rgb.len() != self.picture_length * 3 {
            return false;
        }
        matches!(
            self.develop_for_output(mosaic, recipe, white_balance, || rgb, optics, table, bayer_preparation, false, None),
            DeviceDevelopment::ReadBack
        )
    }

    /// `CanDevelopComponents`: the developer was made with a component stream and has not failed.
    pub(crate) fn can_develop_components(&self) -> bool {
        self.usable && self.developer.can_develop_components()
    }

    /// `TryDevelopOnDevice` and what the caller does with the picture: a projector takes it where it
    /// lies, or it is copied to `host_rgb`. With `components` the frame is not a mosaic but the four
    /// signed CRX component planes one after the other (`CrxDecoder.DecodeComponents`, as their 16-bit
    /// patterns); the kernel `componentsToBayer` then writes the mosaic on the device before the first
    /// development stage.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn develop_for_output<'a>(
        &mut self,
        mosaic: &[u16],
        recipe: &Arc<HqColorRecipe>,
        white_balance: (i32, i32, i32),
        host_rgb: impl FnOnce() -> &'a mut [u16],
        optics: Option<&RawOpticalCorrections>,
        table: Option<&Arc<RawProfileLut>>,
        bayer_preparation: Option<&Arc<LinearHqBayer>>,
        components: bool,
        project: Option<&mut crate::gpu::ProjectDeveloped<'_>>,
    ) -> DeviceDevelopment {
        if !self.usable || (components && !self.developer.can_develop_components()) || mosaic.len() != self.plane_length {
            return DeviceDevelopment::Failed;
        }

        #[cfg(test)]
        if std::mem::take(&mut self.fail_next_development) {
            self.usable = false;
            return DeviceDevelopment::Failed;
        }

        #[cfg(test)]
        let start = std::time::Instant::now();
        self.usable = self.prepare_settings(recipe, white_balance)
            && self.prepare_optics(optics)
            && self.prepare_table(table)
            && self.prepare_bayer(bayer_preparation)
            && self.developer.develop_on_device(mosaic, components).is_ok();
        #[cfg(test)]
        let handed_over = start.elapsed();
        if self.usable && project.is_some_and(|project| project(crate::gpu::ProjectionInput::Resident(self.developer.developed_frame()))) {
            return DeviceDevelopment::Projected;
        }
        self.usable = self.usable && self.developer.read_developed(host_rgb()).is_ok();
        #[cfg(test)]
        {
            self.last_times = (handed_over, start.elapsed());
        }

        if self.usable { DeviceDevelopment::ReadBack } else { DeviceDevelopment::Failed }
    }

    /// The C# `CudaStabilizationLuma.TryRead(packedRgb, destination)` for the picture the last
    /// development left on the device: its Float32 analysis luma through the cube `nodes` and the
    /// linear `transfer` table (kernel `stabilization_luma`), one value per pixel.
    pub(crate) fn try_read_stabilization_luma(&mut self, nodes: &[u16], transfer: &[u16], destination: &mut [f32]) -> bool {
        self.usable
            && self.developer.set_stabilization_tables(nodes, transfer).is_ok()
            && self.developer.read_stabilization_luma(destination).is_ok()
    }

    /// `PrepareBayer`.
    fn prepare_bayer(&mut self, preparation: Option<&Arc<LinearHqBayer>>) -> bool {
        let Some(preparation) = preparation else {
            // The device developer chooses its first kernel by whether calibrated codes are set.
            self.uploaded_bayer_preparation = None;
            return self.developer.set_calibrated_bayer(None).is_ok();
        };
        if is_uploaded(&self.uploaded_bayer_preparation, preparation) {
            return true;
        }

        if self.developer.set_calibrated_bayer(Some(preparation.cuda_working_codes())).is_err() {
            return false;
        }

        self.uploaded_bayer_preparation = Some(Arc::clone(preparation));
        true
    }

    /// `PrepareSettings`.
    fn prepare_settings(&mut self, recipe: &Arc<HqColorRecipe>, white_balance: (i32, i32, i32)) -> bool {
        if self.uploaded_white_balance != Some(white_balance) {
            let gains = [white_balance.0, white_balance.1, white_balance.2];
            let code_count = self.calibration.forward().len();
            let mut working = Vec::with_capacity(3 * code_count);
            // The aberration stage without peripheral illumination reads the same gains before the working encode.
            let mut linear = Vec::with_capacity(3 * code_count);
            for gain in gains {
                let (Ok(working_codes), Ok(linear_codes)) =
                    (self.calibration.get_hq_bayer_working(gain), self.calibration.get_hq_bayer_linear(gain))
                else {
                    return false;
                };
                working.extend_from_slice(&working_codes);
                linear.extend_from_slice(&linear_codes);
            }

            if self.developer.set_white_balance(&working, &linear, white_balance).is_err() {
                return false;
            }

            self.uploaded_white_balance = Some(white_balance);
        }

        if !is_uploaded(&self.uploaded_recipe, recipe) {
            let uploaded = self.developer.set_recipe(&HqRecipe {
                transfer: recipe.transfer(),
                camera_matrix: *recipe.camera_matrix(),
                working_to_linear: recipe.working_to_linear(),
                exposure_multiplier: recipe.exposure_multiplier(),
                linear_ceiling: recipe.linear_ceiling(),
                fused_matrix: self.fuse_camera_matrix || recipe.requires_fused_cuda_matrix(),
            });
            if uploaded.is_err() {
                return false;
            }

            self.uploaded_recipe = Some(Arc::clone(recipe));
        }

        true
    }

    /// `PrepareOptics`. The lens profile is timed, so its nodes are sent with every frame (480 bytes).
    fn prepare_optics(&mut self, optics: Option<&RawOpticalCorrections>) -> bool {
        let Some(optics) = optics else {
            return self.developer.set_optics(None).is_ok();
        };
        let Ok((shading_count, shift_count)) = optics.profile.copy_worker_tables(&mut self.profile_values) else {
            return false;
        };
        // The device developer refuses a profile without the nodes of an enabled correction, and one
        // without a correction, as the C# does here.
        self.developer
            .set_optics(Some(&HqOptics {
                first_half_centre: optics.first_half_centre,
                second_half_centre: optics.second_half_centre,
                pitch_millimetres: optics.profile.pitch_millimetres() as f32,
                profile: &self.profile_values,
                shading_count,
                shift_count,
                peripheral_illumination: optics.peripheral_illumination,
                chromatic_aberration: optics.chromatic_aberration,
            }))
            .is_ok()
    }

    /// `PrepareTable`.
    fn prepare_table(&mut self, table: Option<&Arc<RawProfileLut>>) -> bool {
        let Some(table) = table else {
            // The device developer applies a table whenever one is set.
            self.uploaded_table = None;
            return self.developer.set_table(None).is_ok();
        };
        if is_uploaded(&self.uploaded_table, table) {
            return true;
        }

        let (nodes, stretch, hdr_pre_table) = table.worker_tables();
        if self.developer.set_table(Some(&HqTable { nodes, stretch, hdr_pre_table })).is_err() {
            return false;
        }

        self.uploaded_table = Some(Arc::clone(table));
        true
    }
}

/// `CudaQuickFrameDeveloper`: Quick development on the device, with the Bayer stencils and the colour
/// arithmetic of the processor path.
pub(crate) struct DeviceQuickFrameDeveloper {
    developer: QuickFrameDeveloper<'static>,
    input_length: usize,
    output_length: usize,
    balanced_values: Vec<f32>,
    uploaded_recipe: Option<Arc<QuickColorRecipe>>,
    uploaded_white_balance: (i32, i32, i32, i32),
    usable: bool,
    /// Of the last development: the time until the settings were handed to the device, and the time
    /// until the picture was back (the mosaic and the kernels are inside the second).
    #[cfg(test)]
    pub(crate) last_times: (std::time::Duration, std::time::Duration),
}

impl DeviceQuickFrameDeveloper {
    /// `CudaQuickFrameDeveloper.TryCreate`. `crop` is (X, Y, width, height), `red_site` the Bayer
    /// site of red and `code_count` the length of the calibration's forward table. The C# uploads the
    /// camera matrix of the first recipe here; it goes with every recipe in [`Self::try_develop`].
    pub(crate) fn try_create(
        context: &'static GpuContext,
        width: i32,
        height: i32,
        crop: (i32, i32, i32, i32),
        red_site: i32,
        code_count: usize,
    ) -> Option<DeviceQuickFrameDeveloper> {
        let (width, height, crop) = device_sizes(width, height, crop)?;
        let developer = QuickFrameDeveloper::new(context, width, height, crop, u32::try_from(red_site).ok()?, code_count).ok()?;
        Some(DeviceQuickFrameDeveloper {
            developer,
            input_length: width * height,
            output_length: crop.width * crop.height * 3,
            balanced_values: vec![0.0; 3 * code_count],
            uploaded_recipe: None,
            uploaded_white_balance: (0, 0, 0, 0),
            usable: true,
            #[cfg(test)]
            last_times: Default::default(),
        })
    }

    /// `TryDevelop`: develops the mosaic and copies the packed 16-bit R, G, B picture back.
    /// `white_balance` is (red, green, blue, divisor). False when the device did not develop the frame.
    pub(crate) fn try_develop(
        &mut self,
        mosaic: &[u16],
        recipe: &Arc<QuickColorRecipe>,
        white_balance: (i32, i32, i32, i32),
        rgb: &mut [u16],
    ) -> bool {
        if rgb.len() != self.output_length {
            return false;
        }
        matches!(self.develop_for_output(mosaic, recipe, white_balance, || rgb, None), DeviceDevelopment::ReadBack)
    }

    pub(crate) fn develop_for_output<'a>(
        &mut self,
        mosaic: &[u16],
        recipe: &Arc<QuickColorRecipe>,
        white_balance: (i32, i32, i32, i32),
        host_rgb: impl FnOnce() -> &'a mut [u16],
        project: Option<&mut crate::gpu::ProjectDeveloped<'_>>,
    ) -> DeviceDevelopment {
        if !self.usable || mosaic.len() != self.input_length {
            return DeviceDevelopment::Failed;
        }
        #[cfg(test)]
        let start = std::time::Instant::now();
        self.usable = self.upload_settings(recipe, white_balance);
        #[cfg(test)]
        let handed_over = start.elapsed();
        self.usable = self.usable && self.developer.develop_on_device(mosaic).is_ok();
        if self.usable && project.is_some_and(|project| project(crate::gpu::ProjectionInput::Resident(self.developer.developed_frame()))) {
            return DeviceDevelopment::Projected;
        }
        self.usable = self.usable && self.developer.read_developed(host_rgb()).is_ok();
        #[cfg(test)]
        {
            self.last_times = (handed_over, start.elapsed());
        }

        if self.usable { DeviceDevelopment::ReadBack } else { DeviceDevelopment::Failed }
    }

    /// `UploadSettings`.
    fn upload_settings(&mut self, recipe: &Arc<QuickColorRecipe>, white_balance: (i32, i32, i32, i32)) -> bool {
        let new_recipe = !is_uploaded(&self.uploaded_recipe, recipe);
        if new_recipe && self.developer.set_recipe(recipe.transfer(), recipe.camera_matrix(), recipe.linear_ceiling()).is_err() {
            return false;
        }

        if new_recipe || white_balance != self.uploaded_white_balance {
            // A divisor of zero is a division by zero in the C# too.
            if white_balance.3 == 0 {
                return false;
            }

            recipe.copy_balanced_linear(&mut self.balanced_values, white_balance);
            if self.developer.set_balanced_linear(&self.balanced_values).is_err() {
                return false;
            }

            self.uploaded_recipe = Some(Arc::clone(recipe));
            self.uploaded_white_balance = white_balance;
        }

        true
    }
}

/// The developers on the device against the developers of this module on the processor, with the
/// made-up frames of the oracle tests of `hq_frame_developer` and `quick_color_recipe`: every camera
/// profile and every kernel road, which one real clip does not reach. They return after a printed
/// note when no device opens.
#[cfg(test)]
mod tests {
    use super::*;
    use crate::color::hq_frame_developer::oracle_support::{camera, code_mask, hq_recipe, mosaic, optics, preparation, tables, R5C};
    use crate::color::hq_frame_developer;
    use crate::color::hq_sharpness;
    use crate::color::quick_demosaic;
    use crate::color::raw_profile_lut::RawProfileLut;
    use crate::api::{RawColorSpace, RawGamma};
    use crate::CancellationToken;

    const WIDTH: i32 = 160;
    const HEIGHT: i32 = 128;

    fn device(name: &str) -> Option<&'static GpuContext> {
        let context = crate::gpu::context();
        if context.is_none() {
            println!("{name} skipped: no device opens (or DOUBLEFISH_GPU=0).");
        }

        context
    }

    /// (words differing, largest difference).
    fn difference(processor: &[u16], device: &[u16]) -> (usize, i32) {
        assert_eq!(processor.len(), device.len());
        let mut differing = 0;
        let mut largest = 0;
        for (a, b) in processor.iter().zip(device) {
            if a != b {
                differing += 1;
                largest = largest.max((i32::from(*a) - i32::from(*b)).abs());
            }
        }

        (differing, largest)
    }

    /// One frame: tables, recipe, crop, gains, optics kind, preparation (indices of `oracle_support`),
    /// whether the developer fuses the camera matrix, and a colour table.
    #[derive(Clone, Copy)]
    struct Frame {
        tables: i32,
        recipe: usize,
        crop: (i32, i32, i32, i32),
        gains: (i32, i32, i32),
        optics: i32,
        preparation: Option<usize>,
        table: Option<(RawColorSpace, RawGamma)>,
    }

    const fn frame(tables: i32, recipe: usize) -> Frame {
        Frame { tables, recipe, crop: (9, 8, 140, 100), gains: (1024, 1024, 1024), optics: 0, preparation: None, table: None }
    }

    #[test]
    fn the_device_develops_the_words_of_the_processor_where_the_kernels_are_specified_to() {
        let name = "the_device_develops_the_words_of_the_processor_where_the_kernels_are_specified_to";
        let Some(context) = device(name) else { return };
        let none = CancellationToken::none();
        // (frames of one developer, fuse the camera matrix). A developer keeps what it uploaded: the
        // frames of one list change the recipe, the white balance, the optics and the table under it.
        let lists: Vec<(&str, Vec<Frame>, bool)> = vec![
            (
                "R5 C, recipes, gains, optics and tables in turn",
                vec![
                    frame(0, 0),
                    Frame { gains: (1800, 1024, 1600), ..frame(0, 0) },
                    Frame { optics: 1, ..frame(0, 0) },
                    Frame { optics: 2, gains: (1800, 1024, 1600), ..frame(0, 0) },
                    Frame { optics: 3, gains: (1700, 1024, 1400), ..frame(0, 0) },
                    frame(0, 0),
                    Frame { table: Some((RawColorSpace::Bt709, RawGamma::Bt709)), ..frame(0, 0) },
                    Frame { table: Some((RawColorSpace::Bt2020, RawGamma::Pq)), optics: 3, ..frame(0, 0) },
                    Frame { table: Some((RawColorSpace::Bt2020, RawGamma::Hlg)), gains: (1500, 1024, 1300), ..frame(0, 2) },
                    frame(0, 3),
                    Frame { optics: 1, ..frame(0, 4) },
                    frame(0, 0),
                ],
                false,
            ),
            ("R5 C, the camera matrix fused (stabilization)", vec![frame(0, 0), Frame { optics: 3, ..frame(0, 0) }], true),
            ("the made-up camera with optics", vec![Frame { optics: 3, gains: (1700, 1024, 1400), ..frame(8, 10) }], false),
            (
                "R5 Mark II, calibrated Bayer (the dither grid of the kernel)",
                vec![
                    Frame { preparation: Some(0), ..frame(3, 5) },
                    Frame { preparation: Some(1), ..frame(3, 5) },
                    frame(3, 5),
                    Frame { preparation: Some(1), ..frame(3, 5) },
                ],
                false,
            ),
            ("R5 Mark II, linear tables without the preparation", vec![Frame { gains: (2100, 1024, 1400), ..frame(2, 5) }], false),
            ("R6 V, calibrated Bayer (fused matrix, processor black)", vec![Frame { preparation: Some(2), ..frame(4, 7) }], false),
            ("R5, nominal calibrated Bayer (fused matrix)", vec![Frame { preparation: Some(3), ..frame(5, 6) }], false),
            ("R6 Mark III, linear tables", vec![frame(6, 8)], false),
        ];

        let mut seed = 9000;
        for (list, frames, fuse) in lists {
            let first = frames[0];
            let calibration = tables(first.tables);
            let nominal = first.tables == 5;
            let calibrated = frames.iter().any(|frame| frame.preparation.is_some());
            let mut developer = DeviceHqFrameDeveloper::try_create(context, WIDTH, HEIGHT, first.crop, calibration, fuse, calibrated, nominal, None)
                .expect("a device developer");
            let mut recipes: Vec<(usize, Arc<HqColorRecipe>)> = Vec::new();
            let mut preparations: Vec<(usize, Arc<LinearHqBayer>)> = Vec::new();
            let mut colour_tables: Vec<((RawColorSpace, RawGamma), Arc<RawProfileLut>)> = Vec::new();
            for (index, frame) in frames.iter().enumerate() {
                assert_eq!(first.tables, frame.tables);
                let recipe = match recipes.iter().find(|(key, _)| *key == frame.recipe) {
                    Some((_, recipe)) => Arc::clone(recipe),
                    None => {
                        recipes.push((frame.recipe, Arc::new(hq_recipe(frame.recipe))));
                        Arc::clone(&recipes.last().unwrap().1)
                    }
                };
                let prepared = frame.preparation.map(|key| match preparations.iter().find(|(known, _)| *known == key) {
                    Some((_, prepared)) => Arc::clone(prepared),
                    None => {
                        preparations.push((key, Arc::new(preparation(key, calibration))));
                        Arc::clone(&preparations.last().unwrap().1)
                    }
                });
                let table = frame.table.map(|key| match colour_tables.iter().find(|(known, _)| *known == key) {
                    Some((_, table)) => Arc::clone(table),
                    None => {
                        colour_tables.push((key, RawProfileLut::for_output(key.0, key.1).expect("a colour table")));
                        Arc::clone(&colour_tables.last().unwrap().1)
                    }
                });
                let corrections = optics(frame.optics, WIDTH);
                seed += 1;
                let bayer = mosaic(seed, WIDTH, HEIGHT, code_mask(frame.tables));
                let length = (frame.crop.2 * frame.crop.3 * 3) as usize;

                let mut processor = vec![0_u16; length];
                hq_frame_developer::develop(
                    &bayer,
                    WIDTH,
                    HEIGHT,
                    frame.crop,
                    calibration,
                    &recipe,
                    &mut processor,
                    &none,
                    Some(frame.gains),
                    corrections.as_ref(),
                    hq_sharpness::Settings::default(),
                    0,
                    prepared.as_deref(),
                    false,
                )
                .unwrap();
                if let Some(table) = &table {
                    table.apply_rgb48_words(&mut processor, frame.crop.2, frame.crop.3, &none).unwrap();
                }

                let mut developed = vec![0x5a5a_u16; length];
                assert!(
                    developer.try_develop(&bayer, &recipe, frame.gains, &mut developed, corrections.as_ref(), table.as_ref(), prepared.as_ref()),
                    "{list}, frame {index}: the device did not develop"
                );
                let (differing, largest) = difference(&processor, &developed);
                let specified = DeviceHqFrameDeveloper::gives_processor_words(fuse, &recipe, prepared.as_deref());
                println!(
                    "hq synthetic | {list} | frame {index} | specified equal: {specified} | words {length} | differing {differing} | max difference {largest}"
                );
                if specified {
                    assert_eq!(0, differing, "{list}, frame {index}: {differing} of {length} words differ, by up to {largest}");
                }

                // Where a calibrated Bayer preparation makes the difference: the working plane of the
                // processor (`prepare_row`) put in the place of the one the kernel `workingBayerCalibrated`
                // wrote, and the kernels after it run again. What then still differs is not the preparation.
                if let (Some(prepared), None) = (&prepared, &table) {
                    let mut working = vec![0_u16; bayer.len()];
                    for (row, (source, target)) in bayer.chunks(WIDTH as usize).zip(working.chunks_mut(WIDTH as usize)).enumerate() {
                        prepared.prepare_row(source, target, 0, row as i32);
                    }

                    developer.developer.write_plane(doublefish_gpu::HqPlane::Working, &working).unwrap();
                    for kernel in [
                        doublefish_gpu::HqKernel::InterpolateGreen,
                        doublefish_gpu::HqKernel::WorkingYuv,
                        doublefish_gpu::HqKernel::CameraMatrix,
                        doublefish_gpu::HqKernel::FinishRgb,
                    ] {
                        developer.developer.launch(kernel).unwrap();
                    }

                    developer.developer.read_developed(&mut developed).unwrap();
                    let (differing, largest) = difference(&processor, &developed);
                    let fused = fuse || recipe.requires_fused_cuda_matrix();
                    println!(
                        "hq synthetic | {list} | frame {index} | with the processor's working plane on the device (matrix fused: {fused}) | \
                         words {length} | differing {differing} | max difference {largest}"
                    );
                    if !fused {
                        assert_eq!(0, differing, "{list}, frame {index}: the kernels after the Bayer preparation differ");
                    }
                }
            }
        }
    }

    #[test]
    fn the_device_develops_the_quick_words_of_the_processor() {
        let name = "the_device_develops_the_quick_words_of_the_processor";
        let Some(context) = device(name) else { return };
        let none = CancellationToken::none();
        const BORDER_X: i32 = quick_demosaic::WORKING_BORDER_X;
        const BORDER_Y: i32 = quick_demosaic::WORKING_BORDER_Y;
        // Table kind, camera, red site, crop.
        let cases = [
            (0, R5C, 0, (12, 10, 130, 96)),
            (0, R5C, 3, (0, 0, WIDTH, HEIGHT)),
            (2, crate::color::hq_frame_developer::oracle_support::R5_MARK_II, 1, (9, 8, 140, 100)),
            (7, crate::color::hq_frame_developer::oracle_support::R6_V, 2, (8, 6, 140, 110)),
        ];
        let mut seed = 9500;
        for (case, (table_kind, model, red_site, crop)) in cases.into_iter().enumerate() {
            let calibration = tables(table_kind);
            let mut developer =
                DeviceQuickFrameDeveloper::try_create(context, WIDTH, HEIGHT, crop, red_site, calibration.forward().len())
                    .expect("a device developer");
            let recipes = [
                Arc::new(QuickColorRecipe::new(&camera(model), calibration, 12, 0.0, RawGamma::CanonLog2).unwrap()),
                Arc::new(QuickColorRecipe::new(&camera(model), calibration, 30, 0.75, RawGamma::CanonLog3).unwrap()),
            ];
            // Recipe, white balance: a frame, the same again, other gains, another recipe, the first again.
            let frames = [
                (0, (1024, 1024, 1024, 1024)),
                (0, (1024, 1024, 1024, 1024)),
                (0, (1900, 1024, 1500, 1024)),
                (1, (1900, 1024, 1500, 1024)),
                (1, (3, 2, 5, 2)),
                (0, (1024, 1024, 1024, 1024)),
            ];
            for (index, (recipe, white_balance)) in frames.into_iter().enumerate() {
                seed += 1;
                let bayer = mosaic(seed, WIDTH, HEIGHT, code_mask(table_kind));
                let padded_width = crop.2 + BORDER_X * 2;
                let padded_height = crop.3 + BORDER_Y * 2;
                let mut packed = vec![0_u16; (padded_width * padded_height * 3) as usize];
                quick_demosaic::develop_with_working_margins(
                    &bayer,
                    WIDTH,
                    HEIGHT,
                    crop,
                    red_site,
                    &mut packed,
                    &none,
                    calibration.forward().len() as i32 - 1,
                )
                .unwrap();
                let length = (crop.2 * crop.3 * 3) as usize;
                let mut processor = vec![0_u16; length];
                recipes[recipe]
                    .apply(&packed, padded_width, padded_height, (BORDER_X, BORDER_Y, crop.2, crop.3), &mut processor, white_balance, &none)
                    .unwrap();

                let mut developed = vec![0x5a5a_u16; length];
                assert!(developer.try_develop(&bayer, &recipes[recipe], white_balance, &mut developed), "case {case}, frame {index}");
                let (differing, largest) = difference(&processor, &developed);
                println!("quick synthetic | case {case} | frame {index} | words {length} | differing {differing} | max difference {largest}");
                assert_eq!(0, differing, "case {case}, frame {index}: {differing} of {length} words differ, by up to {largest}");
            }
        }
    }
}
