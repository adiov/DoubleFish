//! Port of src/DoubleFish.Core/Color/Cuda/CudaHqFrameDeveloper.cs and CudaStabilizationLuma.cs on wgpu.
//!
//! The tables are the caller's: this crate does not know the calibration, the recipe or the lens profile
//! types of doublefish-core, only the arrays the C# class uploads from them.

use crate::device::{self, Grid, Kernel, STORAGE};
use crate::reference::develop_r5c::{Image, Optics, PROFILE_LENGTH};
use crate::{GpuContext, GpuError};

/// `TransferLength` of the C# class: one entry per 16-bit code.
pub const HQ_TRANSFER_LENGTH: usize = 65536;
/// `LinearLength` of the C# class: the working-to-linear and linear-to-working tables.
pub const HQ_LINEAR_LENGTH: usize = 16384;
/// `RawProfileLut.NodeWords`: 33 x 33 x 33 nodes of three 16-bit words.
pub const HQ_TABLE_NODE_WORDS: usize = 33 * 33 * 33 * 3;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    matrix: [[f32; 4]; 3],
    image: [i32; 7],
    row_stride: u32,
    zero: u32,
    exposure: f32,
    ceiling: i32,
    fused_matrix: i32,
    table_flags: i32,
    nominal: i32,
    centres_and_pitch: [f32; 5],
    // shadingCount, shiftCount, redGain, greenGain, blueGain, shade
    optics: [i32; 6],
    // width, cells, medianBits, cfa
    components: [i32; 4],
    pad: [u32; 3],
}

/// The planes the developer keeps on the device, each of width x height 16-bit samples.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HqPlane {
    /// The uploaded mosaic.
    Raw,
    /// The working Bayer plane the first stage leaves.
    Working,
    Green,
    /// Luma; the aberration stage borrows it for the camera-linear mosaic.
    Luma,
    /// Signed.
    Cb,
    /// Signed.
    Cr,
}

/// The kernels of DevelopR5C.cu, for [`HqFrameDeveloper::launch`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HqKernel {
    WorkingBayer,
    InterpolateGreen,
    WorkingYuv,
    CameraMatrix,
    FinishRgb,
    ShadeBayer,
    LinearBayer,
    CorrectAberration,
    ApplyTable,
    WorkingBayerCalibrated,
    ComponentsToBayer,
}

/// The active picture inside the coded mosaic (`CrxRect`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HqCrop {
    pub x: usize,
    pub y: usize,
    pub width: usize,
    pub height: usize,
}

/// The calibrated Bayer preparation (`useCalibratedBayer`, `useNominalBayer` and `LinearHqBayer.GetDither`).
#[derive(Clone, Copy, Debug)]
pub struct HqCalibratedBayer<'a> {
    pub nominal: bool,
    /// 4096 offsets.
    pub dither: &'a [u8],
}

/// The CRX component stream of `componentsToBayer` (`CrxStreamInfo`: PlaneWidth, MedianBits, CfaLayout).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HqComponentStream {
    pub plane_width: usize,
    pub median_bits: u32,
    pub cfa_layout: u32,
}

/// What does not change over the life of a developer.
#[derive(Clone, Copy, Debug)]
pub struct HqSetup<'a> {
    pub width: usize,
    pub height: usize,
    pub crop: HqCrop,
    /// `RawCalibrationTables.Forward`; its length is the number of Bayer codes.
    pub forward: &'a [u16],
    /// `RawCalibrationTables.HqLinearToWorking`, 16384 entries.
    pub linear_to_working: &'a [u16],
    pub calibrated_bayer: Option<HqCalibratedBayer<'a>>,
    pub component_stream: Option<HqComponentStream>,
}

/// The arrays and scalars the C# class takes from `HqColorRecipe`.
#[derive(Clone, Copy, Debug)]
pub struct HqRecipe<'a> {
    /// 65536 entries.
    pub transfer: &'a [u16],
    pub camera_matrix: [f32; 9],
    /// 16384 entries.
    pub working_to_linear: &'a [u16],
    pub exposure_multiplier: f32,
    pub linear_ceiling: i32,
    /// `fuseCameraMatrix || recipe.RequiresFusedCudaMatrix`.
    pub fused_matrix: bool,
}

/// The values the C# class takes from `RawOpticalCorrections` for one frame.
#[derive(Clone, Copy, Debug)]
pub struct HqOptics<'a> {
    pub first_half_centre: (f32, f32),
    pub second_half_centre: (f32, f32),
    /// `(float)Profile.PitchMillimetres`.
    pub pitch_millimetres: f32,
    /// `Profile.CopyWorkerTables`: five rows of 24 floats (shading radii, shading values, shift radii, red
    /// shifts, blue shifts) and the two node counts.
    pub profile: &'a [f32],
    pub shading_count: i32,
    pub shift_count: i32,
    pub peripheral_illumination: bool,
    pub chromatic_aberration: bool,
}

/// `RawProfileLut.WorkerTables`.
#[derive(Clone, Copy, Debug)]
pub struct HqTable<'a> {
    pub nodes: &'a [u16],
    pub stretch: bool,
    /// 65536 entries.
    pub hdr_pre_table: Option<&'a [u16]>,
}

struct Stabilization {
    kernel: Kernel,
    luma: wgpu::Buffer,
}

/// Baseline HQ RAW development with optional lens and colour corrections. The frame stays on the device
/// between the passes; [`HqFrameDeveloper::develop_on_device`] runs them in the order of the C# class.
pub struct HqFrameDeveloper<'a> {
    context: &'a GpuContext,
    module: wgpu::ShaderModule,
    kernels: Vec<Kernel>,
    grid: Grid,
    params: Params,
    params_buffer: wgpu::Buffer,
    planes: [wgpu::Buffer; 6],
    result: wgpu::Buffer,
    working_table: wgpu::Buffer,
    linear: wgpu::Buffer,
    transfer: wgpu::Buffer,
    gain_tables: wgpu::Buffer,
    profile: wgpu::Buffer,
    table_nodes: wgpu::Buffer,
    pre_table: wgpu::Buffer,
    calibrated_table: wgpu::Buffer,
    calibrated_words: usize,
    stab_nodes: wgpu::Buffer,
    stab_linear: wgpu::Buffer,
    stabilization: Option<Stabilization>,
    readback: wgpu::Buffer,
    plane_length: usize,
    picture_length: usize,
    bayer_code_count: usize,
    white_balance: Option<(i32, i32, i32)>,
    recipe_set: bool,
    optics: Option<(bool, bool)>,
    table_set: bool,
    calibrated_set: bool,
    has_calibrated: bool,
    has_components: bool,
}

impl<'a> HqFrameDeveloper<'a> {
    pub fn new(context: &'a GpuContext, setup: &HqSetup) -> Result<Self, GpuError> {
        let (width, height, crop) = (setup.width, setup.height, setup.crop);
        if width < 4 || height < 4 || crop.width == 0 || crop.height == 0 {
            return Err(GpuError::Size("the developer needs a mosaic and a picture inside it"));
        }
        if width as u64 * height as u64 > i32::MAX as u64 / 4 {
            return Err(GpuError::Size("the frame is too large for 32-bit indices"));
        }
        // workingYuv reads two samples around a one-sample border of the picture without looking at the
        // edges of the mosaic (as the CUDA kernel does): the stencil must stay inside the plane.
        let plane_length = width * height;
        let first = crop.y.saturating_sub(1) * width + crop.x.saturating_sub(1);
        let last = (crop.y + crop.height).min(height - 1) * width + (crop.x + crop.width).min(width - 1);
        if crop.x + crop.width > width
            || crop.y + crop.height > height
            || first < 2 * width + 2
            || last + 2 * width + 2 >= plane_length
        {
            return Err(GpuError::Size("the picture needs a margin of three samples inside the mosaic"));
        }
        let bayer_code_count = setup.forward.len();
        if bayer_code_count == 0 || bayer_code_count > 65536 || setup.linear_to_working.len() != HQ_LINEAR_LENGTH {
            return Err(GpuError::Size("the calibration tables do not have the expected lengths"));
        }
        let picture_length = crop.width * crop.height;

        let plane_bytes = plane_length as u64 * 2;
        // Two packed pixels are three words: a whole number of pairs.
        let result_bytes = picture_length.div_ceil(2) as u64 * 12;
        let table_bytes = bayer_code_count as u64 * 2;
        let make = |label, bytes| device::buffer(context, label, bytes, STORAGE);
        let planes = [
            make("raw", plane_bytes)?,
            make("working", plane_bytes)?,
            make("green", plane_bytes)?,
            make("luma", plane_bytes)?,
            make("cb", plane_bytes)?,
            make("cr", plane_bytes)?,
        ];
        let result = make("result", result_bytes)?;
        let working_table = make("working table", 3 * table_bytes)?;
        let linear = make("linear", HQ_LINEAR_LENGTH as u64 * 2)?;
        let transfer = make("transfer", HQ_TRANSFER_LENGTH as u64 * 2)?;
        let forward = make("forward", table_bytes)?;
        let encode = make("encode", HQ_LINEAR_LENGTH as u64 * 2)?;
        let gain_tables = make("gain tables", 3 * table_bytes)?;
        let profile = make("profile", PROFILE_LENGTH as u64 * 4)?;
        let table_nodes = make("table nodes", HQ_TABLE_NODE_WORDS as u64 * 2)?;
        let pre_table = make("pre-table", HQ_TRANSFER_LENGTH as u64 * 2)?;
        let stab_nodes = make("stabilization nodes", HQ_TABLE_NODE_WORDS as u64 * 2)?;
        let stab_linear = make("stabilization linear", HQ_TRANSFER_LENGTH as u64 * 2)?;

        let mut nominal = false;
        let mut calibrated_words = 0;
        let mut dither_bytes: &[u8] = &[];
        if let Some(calibrated) = &setup.calibrated_bayer {
            if calibrated.dither.len() != 4096 {
                return Err(GpuError::Size("the dither table holds 4096 offsets"));
            }
            nominal = calibrated.nominal;
            // LinearHqBayer: 7 cases of 4096 codes, or 3 cases of the Bayer code count, for three channels.
            calibrated_words = if nominal { 3 * 7 * 4096 } else { 3 * 3 * bayer_code_count };
            dither_bytes = calibrated.dither;
        }
        let calibrated_table = make("calibrated working table", calibrated_words as u64 * 2)?;
        let dither = make("dither", 4096)?;

        let mut components = [0i32; 4];
        if let Some(stream) = &setup.component_stream {
            if stream.plane_width * 2 != width || plane_length % 4 != 0 || !(1..=15).contains(&stream.median_bits) {
                return Err(GpuError::Size("the component stream does not fit the mosaic"));
            }
            components =
                [stream.plane_width as i32, (plane_length / 4) as i32, stream.median_bits as i32, stream.cfa_layout as i32];
        }

        let queue = &context.queue;
        device::write_words(queue, &forward, setup.forward);
        device::write_words(queue, &encode, setup.linear_to_working);
        device::write_bytes(queue, &dither, dither_bytes);

        let largest = plane_length.div_ceil(2).max(picture_length) as u64;
        let grid = Grid::new(context, largest)?;
        let params = Params {
            matrix: [[0.0; 4]; 3],
            image: [
                width as i32,
                height as i32,
                crop.x as i32,
                crop.y as i32,
                crop.width as i32,
                crop.height as i32,
                bayer_code_count as i32,
            ],
            row_stride: grid.row_stride,
            zero: 0,
            exposure: 0.0,
            ceiling: 0,
            fused_matrix: 0,
            table_flags: 0,
            nominal: nominal as i32,
            centres_and_pitch: [0.0; 5],
            optics: [0; 6],
            components,
            pad: [0; 3],
        };
        let params_buffer = device::buffer(
            context,
            "params",
            size_of::<Params>() as u64,
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        )?;

        let module = device::shader(context, "develop_r5c.wgsl", include_str!("develop_r5c.wgsl"));
        let [raw, working, green, luma, cb, cr] = &planes;
        let p = &params_buffer;
        let kernel = |entry_point, bindings: &[(u32, &wgpu::Buffer)]| Kernel::new(context, &module, entry_point, bindings);
        // In the order of HqKernel.
        let kernels = vec![
            kernel("working_bayer", &[(0, p), (1, raw), (2, working), (8, &working_table)]),
            kernel("interpolate_green", &[(0, p), (2, working), (3, green)]),
            kernel("working_yuv", &[(0, p), (2, working), (3, green), (4, luma), (5, cb), (6, cr)]),
            kernel("camera_matrix", &[(0, p), (4, luma), (5, cb), (6, cr), (9, &linear)]),
            kernel("finish_rgb", &[(0, p), (4, luma), (5, cb), (6, cr), (7, &result), (10, &transfer)]),
            kernel("shade_bayer", &[(0, p), (1, raw), (2, working), (11, &forward), (12, &encode), (14, &profile)]),
            kernel("linear_bayer", &[(0, p), (1, raw), (4, luma), (11, &forward), (13, &gain_tables), (14, &profile)]),
            kernel("correct_aberration", &[(0, p), (2, working), (4, luma), (12, &encode), (14, &profile)]),
            kernel("apply_table", &[(0, p), (7, &result), (15, &table_nodes), (16, &pre_table)]),
            kernel("working_bayer_calibrated", &[(0, p), (1, raw), (2, working), (17, &calibrated_table), (18, &dither)]),
            kernel("components_to_bayer", &[(0, p), (1, raw), (2, working)]),
        ];

        let readback = device::read_back_buffer(context, plane_bytes.max(result_bytes).max(picture_length as u64 * 4))?;
        Ok(Self {
            context,
            module,
            kernels,
            grid,
            params,
            params_buffer,
            planes,
            result,
            working_table,
            linear,
            transfer,
            gain_tables,
            profile,
            table_nodes,
            pre_table,
            calibrated_table,
            calibrated_words,
            stab_nodes,
            stab_linear,
            stabilization: None,
            readback,
            plane_length,
            picture_length,
            bayer_code_count,
            white_balance: None,
            recipe_set: false,
            optics: None,
            table_set: false,
            calibrated_set: false,
            has_calibrated: setup.calibrated_bayer.is_some(),
            has_components: setup.component_stream.is_some(),
        })
    }

    /// `Image` as the kernels see it.
    pub fn image(&self) -> Image {
        let [width, height, x, y, crop_width, crop_height, bayer_code_count] = self.params.image;
        Image { width, height, x, y, crop_width, crop_height, bayer_code_count }
    }

    /// `PrepareSettings`, the white balance part: three tables of working codes
    /// (`GetHqBayerWorking` for red, green, blue) and three of camera-linear codes (`GetHqBayerLinear`),
    /// each of the Bayer code count, and the fixed-point gains the optics stage multiplies with.
    pub fn set_white_balance(
        &mut self,
        working_tables: &[u16],
        linear_tables: &[u16],
        white_balance: (i32, i32, i32),
    ) -> Result<(), GpuError> {
        if working_tables.len() != 3 * self.bayer_code_count || linear_tables.len() != 3 * self.bayer_code_count {
            return Err(GpuError::Size("a white balance table set holds three tables of the Bayer code count"));
        }
        device::write_words(&self.context.queue, &self.working_table, working_tables);
        device::write_words(&self.context.queue, &self.gain_tables, linear_tables);
        self.white_balance = Some(white_balance);
        self.params.optics[2..5].copy_from_slice(&[white_balance.0, white_balance.1, white_balance.2]);
        Ok(())
    }

    /// `PrepareSettings`, the recipe part.
    pub fn set_recipe(&mut self, recipe: &HqRecipe) -> Result<(), GpuError> {
        if recipe.transfer.len() != HQ_TRANSFER_LENGTH || recipe.working_to_linear.len() != HQ_LINEAR_LENGTH {
            return Err(GpuError::Size("the recipe tables do not have the expected lengths"));
        }
        device::write_words(&self.context.queue, &self.transfer, recipe.transfer);
        device::write_words(&self.context.queue, &self.linear, recipe.working_to_linear);
        let m = &recipe.camera_matrix;
        self.params.matrix = [[m[0], m[1], m[2], 0.0], [m[3], m[4], m[5], 0.0], [m[6], m[7], m[8], 0.0]];
        self.params.exposure = recipe.exposure_multiplier;
        self.params.ceiling = recipe.linear_ceiling;
        self.params.fused_matrix = recipe.fused_matrix as i32;
        self.recipe_set = true;
        Ok(())
    }

    /// `PrepareOptics`: the timed lens profile of the next frames, or `None` for no optical correction.
    pub fn set_optics(&mut self, optics: Option<&HqOptics>) -> Result<(), GpuError> {
        let Some(optics) = optics else {
            self.optics = None;
            return Ok(());
        };
        if optics.profile.len() != PROFILE_LENGTH
            || (optics.peripheral_illumination && optics.shading_count < 2)
            || (optics.chromatic_aberration && optics.shift_count < 2)
            || (!optics.peripheral_illumination && !optics.chromatic_aberration)
            || optics.shading_count > 24
            || optics.shift_count > 24
        {
            return Err(GpuError::Size("the lens profile does not describe a correction"));
        }
        self.context.queue.write_buffer(&self.profile, 0, bytemuck::cast_slice(optics.profile));
        self.params.centres_and_pitch = [
            optics.first_half_centre.0,
            optics.first_half_centre.1,
            optics.second_half_centre.0,
            optics.second_half_centre.1,
            optics.pitch_millimetres,
        ];
        self.params.optics[0] = optics.shading_count;
        self.params.optics[1] = optics.shift_count;
        self.params.optics[5] = optics.peripheral_illumination as i32;
        self.optics = Some((optics.peripheral_illumination, optics.chromatic_aberration));
        Ok(())
    }

    /// `Optics` as the kernels see it.
    pub fn optics(&self) -> Optics {
        let [first_x, first_y, second_x, second_y, pitch] = self.params.centres_and_pitch;
        let [shading_count, shift_count, red_gain, green_gain, blue_gain, shade] = self.params.optics;
        Optics { first_x, first_y, second_x, second_y, pitch, shading_count, shift_count, red_gain, green_gain, blue_gain, shade }
    }

    /// `PrepareTable`: the installed colour table applied last, or `None` for none.
    pub fn set_table(&mut self, table: Option<&HqTable>) -> Result<(), GpuError> {
        let Some(table) = table else {
            self.table_set = false;
            return Ok(());
        };
        if table.nodes.len() != HQ_TABLE_NODE_WORDS || table.hdr_pre_table.is_some_and(|t| t.len() != HQ_TRANSFER_LENGTH) {
            return Err(GpuError::Size("the colour table does not have the expected lengths"));
        }
        device::write_words(&self.context.queue, &self.table_nodes, table.nodes);
        if let Some(pre_table) = table.hdr_pre_table {
            device::write_words(&self.context.queue, &self.pre_table, pre_table);
        }
        self.params.table_flags = (table.stretch as i32) | if table.hdr_pre_table.is_some() { 2 } else { 0 };
        self.table_set = true;
        Ok(())
    }

    /// `PrepareBayer`: `LinearHqBayer.CudaWorkingCodes`, or `None` for the plain working tables.
    pub fn set_calibrated_bayer(&mut self, codes: Option<&[u16]>) -> Result<(), GpuError> {
        let Some(codes) = codes else {
            self.calibrated_set = false;
            return Ok(());
        };
        if !self.has_calibrated || codes.len() != self.calibrated_words {
            return Err(GpuError::Size("the developer was not made for these calibrated Bayer codes"));
        }
        device::write_words(&self.context.queue, &self.calibrated_table, codes);
        self.calibrated_set = true;
        Ok(())
    }

    /// `CanDevelopComponents`.
    pub fn can_develop_components(&self) -> bool {
        self.has_components
    }

    /// `TryDevelopOnDevice`: develops without copying the picture back. The stages run in the processor
    /// developer's order: peripheral illumination and white balance on the camera-linear mosaic, chromatic
    /// aberration on that mosaic, the demosaic and colour recipe, and last the installed colour table.
    /// With `components` the frame holds the four signed CRX component planes in place of the mosaic.
    pub fn develop_on_device(&mut self, frame: &[u16], components: bool) -> Result<(), GpuError> {
        if frame.len() != self.plane_length || (components && !self.has_components) {
            return Err(GpuError::Size("the frame does not have the size the developer was made for"));
        }
        if self.white_balance.is_none() || !self.recipe_set {
            return Err(GpuError::Size("the developer needs a white balance and a recipe first"));
        }
        let mut steps = Vec::with_capacity(9);
        if components {
            self.write_plane(HqPlane::Working, frame)?;
            steps.push(HqKernel::ComponentsToBayer);
        } else {
            self.write_plane(HqPlane::Raw, frame)?;
        }

        // The first stage leaves the working Bayer plane; the others do not know which one wrote it.
        match self.optics {
            None => steps.push(if self.calibrated_set { HqKernel::WorkingBayerCalibrated } else { HqKernel::WorkingBayer }),
            Some((_, false)) => steps.push(HqKernel::ShadeBayer),
            Some((_, true)) => steps.extend([HqKernel::LinearBayer, HqKernel::CorrectAberration]),
        }
        steps.extend([HqKernel::InterpolateGreen, HqKernel::WorkingYuv, HqKernel::CameraMatrix, HqKernel::FinishRgb]);
        if self.table_set {
            steps.push(HqKernel::ApplyTable);
        }
        self.launch_all(&steps);
        Ok(())
    }

    /// `TryDevelop`: develops and copies the packed 16-bit R, G, B picture back.
    pub fn develop(&mut self, frame: &[u16], rgb: &mut [u16]) -> Result<(), GpuError> {
        if rgb.len() != self.picture_length * 3 {
            return Err(GpuError::Size("the picture does not have the size the developer was made for"));
        }
        self.develop_on_device(frame, false)?;
        self.read_developed(rgb)
    }

    /// Runs one kernel on what the device holds, over the number of items the C# class launches it with.
    pub fn launch(&mut self, kernel: HqKernel) -> Result<(), GpuError> {
        match kernel {
            HqKernel::WorkingBayerCalibrated if !self.has_calibrated => {
                Err(GpuError::Size("the developer was made without the calibrated Bayer preparation"))
            }
            HqKernel::ComponentsToBayer if !self.has_components => {
                Err(GpuError::Size("the developer was made without a component stream"))
            }
            _ => {
                self.launch_all(&[kernel]);
                Ok(())
            }
        }
    }

    fn launch_all(&self, kernels: &[HqKernel]) {
        self.context.queue.write_buffer(&self.params_buffer, 0, bytemuck::bytes_of(&self.params));
        let steps: Vec<(&Kernel, u64)> = kernels
            .iter()
            .map(|&kernel| {
                let invocations = match kernel {
                    // Two packed pixels per invocation.
                    HqKernel::FinishRgb | HqKernel::ApplyTable => self.picture_length.div_ceil(2),
                    HqKernel::ComponentsToBayer => self.plane_length / 4,
                    // The two samples of one word per invocation.
                    _ => self.plane_length.div_ceil(2),
                };
                (&self.kernels[kernel as usize], invocations as u64)
            })
            .collect();
        device::run(self.context, self.grid, &steps);
    }

    /// Replaces one plane on the device (signed planes as their 16-bit patterns).
    pub fn write_plane(&mut self, plane: HqPlane, samples: &[u16]) -> Result<(), GpuError> {
        if samples.len() != self.plane_length {
            return Err(GpuError::Size("a plane holds one sample per mosaic site"));
        }
        device::write_words(&self.context.queue, &self.planes[plane as usize], samples);
        Ok(())
    }

    /// Copies one plane back (signed planes as their 16-bit patterns).
    pub fn read_plane(&mut self, plane: HqPlane, samples: &mut [u16]) -> Result<(), GpuError> {
        if samples.len() != self.plane_length {
            return Err(GpuError::Size("a plane holds one sample per mosaic site"));
        }
        device::read(self.context, &self.planes[plane as usize], &self.readback, bytemuck::cast_slice_mut(samples))
    }

    /// Replaces the packed R, G, B picture on the device.
    pub fn write_developed(&mut self, rgb: &[u16]) -> Result<(), GpuError> {
        if rgb.len() != self.picture_length * 3 {
            return Err(GpuError::Size("the picture does not have the size the developer was made for"));
        }
        device::write_words(&self.context.queue, &self.result, rgb);
        Ok(())
    }

    /// Copies back the packed R, G, B picture the last development wrote.
    pub fn read_developed(&mut self, rgb: &mut [u16]) -> Result<(), GpuError> {
        if rgb.len() != self.picture_length * 3 {
            return Err(GpuError::Size("the picture does not have the size the developer was made for"));
        }
        device::read(self.context, &self.result, &self.readback, bytemuck::cast_slice_mut(rgb))
    }

    /// `DevelopedFrame`: the packed 16-bit R, G, B picture on the device, for a projector of this crate.
    pub fn developed_frame(&self) -> crate::ResidentRgb16<'_> {
        crate::ResidentRgb16 { buffer: &self.result, words: self.picture_length * 3 }
    }

    /// `CudaStabilizationLuma.TryCreate`: the nodes of a colour table (not stretched, no pre-table) and a
    /// transfer table of 65536 entries for the analysis luma.
    pub fn set_stabilization_tables(&mut self, nodes: &[u16], transfer: &[u16]) -> Result<(), GpuError> {
        if nodes.len() != HQ_TABLE_NODE_WORDS || transfer.len() != HQ_TRANSFER_LENGTH {
            return Err(GpuError::Size("the stabilization tables do not have the expected lengths"));
        }
        device::write_words(&self.context.queue, &self.stab_nodes, nodes);
        device::write_words(&self.context.queue, &self.stab_linear, transfer);
        if self.stabilization.is_none() {
            // Reserve the extra plane only when the luma is asked for.
            let luma = device::buffer(self.context, "stabilization luma", self.picture_length as u64 * 4, STORAGE)?;
            let kernel = Kernel::new(
                self.context,
                &self.module,
                "stabilization_luma",
                &[(0, &self.params_buffer), (7, &self.result), (19, &self.stab_nodes), (20, &self.stab_linear), (21, &luma)],
            );
            self.stabilization = Some(Stabilization { kernel, luma });
        }
        Ok(())
    }

    /// `CudaStabilizationLuma.TryRead`: Float32 analysis luma of the developed picture on the device.
    pub fn read_stabilization_luma(&mut self, destination: &mut [f32]) -> Result<(), GpuError> {
        let Some(stabilization) = &self.stabilization else {
            return Err(GpuError::Size("the stabilization tables were not set"));
        };
        if destination.len() != self.picture_length {
            return Err(GpuError::Size("the luma plane holds one value per picture pixel"));
        }
        self.context.queue.write_buffer(&self.params_buffer, 0, bytemuck::bytes_of(&self.params));
        device::run(self.context, self.grid, &[(&stabilization.kernel, self.picture_length as u64)]);
        device::read(self.context, &stabilization.luma, &self.readback, bytemuck::cast_slice_mut(destination))
    }
}
