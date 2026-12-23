//! Every kernel of DevelopR5C.cu: the device must give the same words as the scalar transliteration in
//! `reference::develop_r5c` (which is this port's reading of the CUDA source, not the CUDA binary).
//! Without a GPU the tests print a note and pass.

mod common;

use common::{context, differing, Sequence};
use doublefish_gpu::reference::develop_r5c as reference;
use doublefish_gpu::reference::develop_r5c::{Image, Optics};
use doublefish_gpu::{
    GpuContext, HqCalibratedBayer, HqComponentStream, HqCrop, HqFrameDeveloper, HqKernel, HqOptics, HqPlane, HqRecipe,
    HqSetup, HqTable, HQ_LINEAR_LENGTH, HQ_TABLE_NODE_WORDS, HQ_TRANSFER_LENGTH,
};

/// Pseudo-random stand-ins for everything the C# class uploads; the real contents come from doublefish-core.
struct Tables {
    width: usize,
    height: usize,
    crop: HqCrop,
    forward: Vec<u16>,
    encode: Vec<u16>,
    working_tables: Vec<u16>,
    linear_tables: Vec<u16>,
    white_balance: (i32, i32, i32),
    transfer: Vec<u16>,
    working_to_linear: Vec<u16>,
    matrix: [f32; 9],
    exposure: f32,
    ceiling: i32,
    nodes: Vec<u16>,
    pre_table: Vec<u16>,
}

impl Tables {
    fn new(width: usize, height: usize, crop: HqCrop, code_count: usize, seed: u64) -> Self {
        let mut random = Sequence(seed);
        let mut matrix = [0f32; 9];
        for value in &mut matrix {
            *value = random.float(-1.5, 2.5);
        }
        Self {
            width,
            height,
            crop,
            forward: random.codes(code_count, 16384),
            encode: random.codes(HQ_LINEAR_LENGTH, 65536),
            working_tables: random.codes(3 * code_count, 65536),
            linear_tables: random.codes(3 * code_count, 20000),
            white_balance: (1024 + random.below(1500) as i32, 1024, 1024 + random.below(1500) as i32),
            transfer: random.codes(HQ_TRANSFER_LENGTH, 65536),
            working_to_linear: random.codes(HQ_LINEAR_LENGTH, 65536),
            matrix,
            exposure: random.float(0.4, 3.0),
            ceiling: if seed.is_multiple_of(2) { 16383 } else { 65535 },
            nodes: random.codes(HQ_TABLE_NODE_WORDS, 65536),
            pre_table: random.codes(HQ_TRANSFER_LENGTH, 65536),
        }
    }

    fn plane(&self) -> usize {
        self.width * self.height
    }

    fn picture(&self) -> usize {
        self.crop.width * self.crop.height
    }

    fn developer<'a>(
        &self,
        context: &'a GpuContext,
        fused_matrix: bool,
        calibrated_bayer: Option<HqCalibratedBayer>,
        component_stream: Option<HqComponentStream>,
    ) -> HqFrameDeveloper<'a> {
        let mut developer = HqFrameDeveloper::new(
            context,
            &HqSetup {
                width: self.width,
                height: self.height,
                crop: self.crop,
                forward: &self.forward,
                linear_to_working: &self.encode,
                calibrated_bayer,
                component_stream,
            },
        )
        .unwrap();
        developer.set_white_balance(&self.working_tables, &self.linear_tables, self.white_balance).unwrap();
        developer
            .set_recipe(&HqRecipe {
                transfer: &self.transfer,
                camera_matrix: self.matrix,
                working_to_linear: &self.working_to_linear,
                exposure_multiplier: self.exposure,
                linear_ceiling: self.ceiling,
                fused_matrix,
            })
            .unwrap();
        developer
    }
}

/// A lens profile whose nodes cover four fifths of the frame, so that the last interval extrapolates.
struct Lens {
    profile: Vec<f32>,
    first: (f32, f32),
    second: (f32, f32),
    pitch: f32,
    shading_count: i32,
    shift_count: i32,
}

impl Lens {
    fn new(tables: &Tables, whole_centres: bool, shading_count: i32, shift_count: i32, seed: u64) -> Self {
        let mut random = Sequence(seed);
        let (w, h) = (tables.width as f32, tables.height as f32);
        // Whole, even centres put a corrected site exactly on the centre (radius 0).
        let jitter = if whole_centres { 0.0 } else { random.float(0.1, 0.9) };
        let first = ((tables.width / 8 * 2) as f32 + jitter, (tables.height / 4 * 2) as f32 + jitter);
        let second = ((tables.width * 3 / 8 * 2) as f32 - jitter, (tables.height / 4 * 2) as f32 + jitter * 0.5);
        let reach = ((w / 2.0) * (w / 2.0) + h * h).sqrt();
        let pitch = 21.635 / reach;
        let mut profile = vec![0f32; reference::PROFILE_LENGTH];
        let row = reference::PROFILE_ROW;
        for node in 0..shading_count as usize {
            profile[node] = 0.8 * 4095.0 * node as f32 / (shading_count - 1) as f32;
            profile[row + node] = 8191.0 - 3000.0 * node as f32 / (shading_count - 1) as f32 + random.float(-20.0, 20.0);
        }
        for node in 0..shift_count as usize {
            profile[2 * row + node] = 0.8 * 4095.0 * node as f32 / (shift_count - 1) as f32;
            // Up to eight samples either way: beyond the kernel's limit of six.
            profile[3 * row + node] = pitch * random.float(-8.0, 8.0);
            profile[4 * row + node] = pitch * random.float(-8.0, 8.0);
        }
        Self { profile, first, second, pitch, shading_count, shift_count }
    }

    fn optics(&self, peripheral_illumination: bool, chromatic_aberration: bool) -> HqOptics<'_> {
        HqOptics {
            first_half_centre: self.first,
            second_half_centre: self.second,
            pitch_millimetres: self.pitch,
            profile: &self.profile,
            shading_count: self.shading_count,
            shift_count: self.shift_count,
            peripheral_illumination,
            chromatic_aberration,
        }
    }
}

fn bits(samples: &[i16]) -> &[u16] {
    bytemuck::cast_slice(samples)
}

fn read(developer: &mut HqFrameDeveloper, plane: HqPlane, length: usize) -> Vec<u16> {
    let mut samples = vec![0u16; length];
    developer.read_plane(plane, &mut samples).unwrap();
    samples
}

fn read_picture(developer: &mut HqFrameDeveloper, length: usize) -> Vec<u16> {
    let mut rgb = vec![0u16; 3 * length];
    developer.read_developed(&mut rgb).unwrap();
    rgb
}

/// Mosaic sizes and pictures: even, odd with the smallest margins the kernels allow, wide.
fn shapes() -> [(usize, usize, HqCrop); 3] {
    [
        (64, 48, HqCrop { x: 8, y: 6, width: 40, height: 30 }),
        (67, 45, HqCrop { x: 3, y: 3, width: 61, height: 39 }),
        (322, 131, HqCrop { x: 5, y: 4, width: 311, height: 121 }),
    ]
}

#[test]
fn working_bayer_equals_the_reference() {
    let Some(context) = context() else { return };
    // The last shape needs more than one dispatch row.
    let large = (8192, 2162, HqCrop { x: 16, y: 16, width: 8000, height: 2000 });
    for (case, (width, height, crop)) in shapes().into_iter().chain([large]).enumerate() {
        let code_count = [16384, 4096, 65536, 16384][case];
        let tables = Tables::new(width, height, crop, code_count, 100 + case as u64);
        let mut developer = tables.developer(&context, false, None, None);
        let raw = Sequence(7 + case as u64).codes(tables.plane(), code_count as u64);
        let mut expected = vec![0u16; tables.plane()];
        reference::working_bayer(&raw, &mut expected, &tables.working_tables, &developer.image());

        developer.write_plane(HqPlane::Raw, &raw).unwrap();
        developer.launch(HqKernel::WorkingBayer).unwrap();
        let actual = read(&mut developer, HqPlane::Working, tables.plane());
        assert_eq!(differing("working", &expected, &actual), 0, "{width} x {height}");
    }
}

#[test]
fn working_bayer_calibrated_equals_the_reference() {
    let Some(context) = context() else { return };
    for (case, (width, height, crop)) in shapes().into_iter().enumerate() {
        for nominal in [false, true] {
            let code_count = 16384;
            let tables = Tables::new(width, height, crop, code_count, 110 + case as u64);
            let mut random = Sequence(17 + case as u64 + nominal as u64);
            let cases = if nominal { 7 } else { 3 };
            let dither: Vec<u8> = (0..4096).map(|_| random.below(cases) as u8).collect();
            let table = random.codes(3 * cases as usize * if nominal { 4096 } else { code_count }, 65536);
            let mut developer =
                tables.developer(&context, false, Some(HqCalibratedBayer { nominal, dither: &dither }), None);
            developer.set_calibrated_bayer(Some(&table)).unwrap();
            let raw = random.codes(tables.plane(), code_count as u64);
            let mut expected = vec![0u16; tables.plane()];
            reference::working_bayer_calibrated(&raw, &mut expected, &table, &dither, &developer.image(), nominal);

            developer.write_plane(HqPlane::Raw, &raw).unwrap();
            developer.launch(HqKernel::WorkingBayerCalibrated).unwrap();
            let actual = read(&mut developer, HqPlane::Working, tables.plane());
            assert_eq!(differing("working", &expected, &actual), 0, "{width} x {height}, nominal {nominal}");
        }
    }
}

#[test]
fn interpolate_green_equals_the_reference() {
    let Some(context) = context() else { return };
    for (case, (width, height, crop)) in shapes().into_iter().enumerate() {
        let tables = Tables::new(width, height, crop, 16384, 120 + case as u64);
        let mut developer = tables.developer(&context, false, None, None);
        let mut random = Sequence(27 + case as u64);
        // Codes above 16383 too: the curvature terms clamp them.
        let bayer = random.codes(tables.plane(), if case == 1 { 65536 } else { 20000 });
        // The border keeps what the plane held.
        let before = random.codes(tables.plane(), 65536);
        let mut expected = before.clone();
        reference::interpolate_green(&bayer, &mut expected, &developer.image());

        developer.write_plane(HqPlane::Working, &bayer).unwrap();
        developer.write_plane(HqPlane::Green, &before).unwrap();
        developer.launch(HqKernel::InterpolateGreen).unwrap();
        let actual = read(&mut developer, HqPlane::Green, tables.plane());
        assert_eq!(differing("green", &expected, &actual), 0, "{width} x {height}");
    }
}

#[test]
fn working_yuv_equals_the_reference() {
    let Some(context) = context() else { return };
    for (case, (width, height, crop)) in shapes().into_iter().enumerate() {
        let tables = Tables::new(width, height, crop, 16384, 130 + case as u64);
        let mut developer = tables.developer(&context, false, None, None);
        let mut random = Sequence(37 + case as u64);
        let limit = if case == 1 { 65536 } else { 16384 };
        let bayer = random.codes(tables.plane(), limit);
        let green = random.codes(tables.plane(), limit);
        let (luma, cb, cr) =
            (random.codes(tables.plane(), 65536), random.signed(tables.plane()), random.signed(tables.plane()));
        let (mut expected_luma, mut expected_cb, mut expected_cr) = (luma.clone(), cb.clone(), cr.clone());
        reference::working_yuv(&bayer, &green, &mut expected_luma, &mut expected_cb, &mut expected_cr, &developer.image());

        developer.write_plane(HqPlane::Working, &bayer).unwrap();
        developer.write_plane(HqPlane::Green, &green).unwrap();
        developer.write_plane(HqPlane::Luma, &luma).unwrap();
        developer.write_plane(HqPlane::Cb, bits(&cb)).unwrap();
        developer.write_plane(HqPlane::Cr, bits(&cr)).unwrap();
        developer.launch(HqKernel::WorkingYuv).unwrap();
        let length = tables.plane();
        assert_eq!(differing("luma", &expected_luma, &read(&mut developer, HqPlane::Luma, length)), 0);
        assert_eq!(differing("cb", bits(&expected_cb), &read(&mut developer, HqPlane::Cb, length)), 0);
        assert_eq!(differing("cr", bits(&expected_cr), &read(&mut developer, HqPlane::Cr, length)), 0);
    }
}

/// Runs `cameraMatrix` on both sides and returns (differing samples, largest difference, samples).
fn camera_matrix_case(context: &GpuContext, case: usize, fused: bool) -> (usize, i32, usize) {
    let (width, height, crop) = shapes()[case];
    let tables = Tables::new(width, height, crop, 16384, 140 + case as u64);
    let mut developer = tables.developer(context, fused, None, None);
    let mut random = Sequence(47 + case as u64);
    let length = tables.plane();
    let (luma, cb, cr) = (random.codes(length, 65536), random.signed(length), random.signed(length));
    let (mut expected_luma, mut expected_cb, mut expected_cr) = (luma.clone(), cb.clone(), cr.clone());
    reference::camera_matrix(
        &mut expected_luma,
        &mut expected_cb,
        &mut expected_cr,
        &tables.working_to_linear,
        &tables.matrix,
        tables.exposure,
        tables.ceiling,
        &developer.image(),
        fused,
    );

    developer.write_plane(HqPlane::Luma, &luma).unwrap();
    developer.write_plane(HqPlane::Cb, bits(&cb)).unwrap();
    developer.write_plane(HqPlane::Cr, bits(&cr)).unwrap();
    developer.launch(HqKernel::CameraMatrix).unwrap();
    let actual = [
        read(&mut developer, HqPlane::Luma, length),
        read(&mut developer, HqPlane::Cb, length),
        read(&mut developer, HqPlane::Cr, length),
    ];
    let expected = [expected_luma, bits(&expected_cb).to_vec(), bits(&expected_cr).to_vec()];
    let mut count = 0;
    let mut worst = 0;
    for (plane, name) in ["luma", "cb", "cr"].into_iter().enumerate() {
        count += differing(name, &expected[plane], &actual[plane]);
        for (x, y) in expected[plane].iter().zip(&actual[plane]) {
            // Chroma is signed.
            let difference =
                if plane == 0 { *x as i32 - *y as i32 } else { *x as i16 as i32 - *y as i16 as i32 };
            worst = worst.max(difference.abs());
        }
    }
    (count, worst, 3 * length)
}

#[test]
fn camera_matrix_equals_the_reference() {
    let Some(context) = context() else { return };
    for case in 0..3 {
        let (count, _, _) = camera_matrix_case(&context, case, false);
        assert_eq!(count, 0, "shape {case}");
    }
}

#[test]
fn camera_matrix_fused_equals_the_reference() {
    let Some(context) = context() else { return };
    for case in 0..3 {
        let (count, worst, samples) = camera_matrix_case(&context, case, true);
        // The kernel's fmaf is rebuilt from exact pieces in the shader (`fused`), not left to the device's fma.
        println!("fused camera matrix, shape {case}: {count} of {samples} samples differ, largest difference {worst}");
        assert_eq!(count, 0, "shape {case}");
    }
}

#[test]
fn finish_rgb_equals_the_reference() {
    let Some(context) = context() else { return };
    for (case, (width, height, crop)) in shapes().into_iter().enumerate() {
        let tables = Tables::new(width, height, crop, 16384, 150 + case as u64);
        let mut developer = tables.developer(&context, false, None, None);
        let mut random = Sequence(57 + case as u64);
        let length = tables.plane();
        let (luma, cb, cr) = (random.codes(length, 65536), random.signed(length), random.signed(length));
        let mut expected = vec![0u16; 3 * tables.picture()];
        reference::finish_rgb(&luma, &cb, &cr, &tables.transfer, &mut expected, &developer.image());

        developer.write_plane(HqPlane::Luma, &luma).unwrap();
        developer.write_plane(HqPlane::Cb, bits(&cb)).unwrap();
        developer.write_plane(HqPlane::Cr, bits(&cr)).unwrap();
        developer.launch(HqKernel::FinishRgb).unwrap();
        let actual = read_picture(&mut developer, tables.picture());
        assert_eq!(differing("rgb", &expected, &actual), 0, "{width} x {height}");
    }
}

#[test]
fn shade_bayer_equals_the_reference() {
    let Some(context) = context() else { return };
    for (case, (width, height, crop)) in shapes().into_iter().enumerate() {
        let tables = Tables::new(width, height, crop, 16384, 160 + case as u64);
        let lens = Lens::new(&tables, case == 0, [17, 2, 24][case], 11, 67 + case as u64);
        let mut developer = tables.developer(&context, false, None, None);
        developer.set_optics(Some(&lens.optics(true, false))).unwrap();
        let raw = Sequence(68 + case as u64).codes(tables.plane(), 16384);
        let mut expected = vec![0u16; tables.plane()];
        reference::shade_bayer(
            &raw,
            &mut expected,
            &tables.forward,
            &tables.encode,
            &lens.profile,
            &developer.optics(),
            &developer.image(),
        );

        developer.write_plane(HqPlane::Raw, &raw).unwrap();
        developer.launch(HqKernel::ShadeBayer).unwrap();
        let actual = read(&mut developer, HqPlane::Working, tables.plane());
        assert_eq!(differing("working", &expected, &actual), 0, "{width} x {height}");
    }
}

#[test]
fn linear_bayer_equals_the_reference() {
    let Some(context) = context() else { return };
    for (case, (width, height, crop)) in shapes().into_iter().enumerate() {
        for shade in [false, true] {
            let tables = Tables::new(width, height, crop, 16384, 170 + case as u64);
            let lens = Lens::new(&tables, case == 1, 9, 5, 77 + case as u64);
            let mut developer = tables.developer(&context, false, None, None);
            developer.set_optics(Some(&lens.optics(shade, true))).unwrap();
            let raw = Sequence(78 + case as u64).codes(tables.plane(), 16384);
            let mut expected = vec![0u16; tables.plane()];
            reference::linear_bayer(
                &raw,
                &mut expected,
                &tables.forward,
                &tables.linear_tables,
                &lens.profile,
                &developer.optics(),
                &developer.image(),
            );

            developer.write_plane(HqPlane::Raw, &raw).unwrap();
            developer.launch(HqKernel::LinearBayer).unwrap();
            let actual = read(&mut developer, HqPlane::Luma, tables.plane());
            assert_eq!(differing("linear", &expected, &actual), 0, "{width} x {height}, shade {shade}");
        }
    }
}

#[test]
fn correct_aberration_equals_the_reference() {
    let Some(context) = context() else { return };
    for (case, (width, height, crop)) in shapes().into_iter().enumerate() {
        let tables = Tables::new(width, height, crop, 16384, 180 + case as u64);
        let lens = Lens::new(&tables, case != 1, 9, [11, 24, 2][case], 87 + case as u64);
        let mut developer = tables.developer(&context, false, None, None);
        developer.set_optics(Some(&lens.optics(false, true))).unwrap();
        let mut random = Sequence(88 + case as u64);
        // Mostly the range of a camera-linear mosaic; in one case every 16-bit code.
        let linear = random.codes(tables.plane(), if case == 2 { 65536 } else { 16384 });
        let mut expected = vec![0u16; tables.plane()];
        reference::correct_aberration(
            &linear,
            &mut expected,
            &tables.encode,
            &lens.profile,
            &developer.optics(),
            &developer.image(),
        );

        developer.write_plane(HqPlane::Luma, &linear).unwrap();
        developer.launch(HqKernel::CorrectAberration).unwrap();
        let actual = read(&mut developer, HqPlane::Working, tables.plane());
        assert_eq!(differing("working", &expected, &actual), 0, "{width} x {height}");
    }
}

#[test]
fn apply_table_equals_the_reference() {
    let Some(context) = context() else { return };
    for (case, (width, height, crop)) in shapes().into_iter().enumerate() {
        for flags in 0..4 {
            let tables = Tables::new(width, height, crop, 16384, 190 + case as u64);
            let mut developer = tables.developer(&context, false, None, None);
            developer
                .set_table(Some(&HqTable {
                    nodes: &tables.nodes,
                    stretch: (flags & 1) != 0,
                    hdr_pre_table: if (flags & 2) != 0 { Some(&tables.pre_table) } else { None },
                }))
                .unwrap();
            let rgb = Sequence(97 + case as u64 + flags as u64).codes(3 * tables.picture(), 65536);
            let mut expected = rgb.clone();
            reference::apply_table(&mut expected, &tables.nodes, &tables.pre_table, flags, &developer.image());

            developer.write_developed(&rgb).unwrap();
            developer.launch(HqKernel::ApplyTable).unwrap();
            let actual = read_picture(&mut developer, tables.picture());
            assert_eq!(differing("rgb", &expected, &actual), 0, "{width} x {height}, flags {flags}");
        }
    }
}

#[test]
fn stabilization_luma_equals_the_reference() {
    let Some(context) = context() else { return };
    for (case, (width, height, crop), fused) in
        shapes().into_iter().enumerate().flat_map(|(case, shape)| [(case, shape, false), (case, shape, true)])
    {
        let tables = Tables::new(width, height, crop, 16384, 200 + case as u64);
        let mut developer = tables.developer(&context, fused, None, None);
        let mut random = Sequence(107 + case as u64);
        // A transfer table to 14-bit linear codes, as the analysis uses; in one case every 16-bit code.
        let linear = random.codes(HQ_TRANSFER_LENGTH, if case == 2 { 65536 } else { 16384 });
        let rgb = random.codes(3 * tables.picture(), 65536);
        let mut expected = vec![0f32; tables.picture()];
        reference::stabilization_luma(&rgb, &tables.nodes, &linear, &mut expected, tables.picture(), fused);

        developer.write_developed(&rgb).unwrap();
        developer.set_stabilization_tables(&tables.nodes, &linear).unwrap();
        let mut actual = vec![0f32; tables.picture()];
        developer.read_stabilization_luma(&mut actual).unwrap();
        let expected_bits: Vec<u32> = expected.iter().map(|value| value.to_bits()).collect();
        let actual_bits: Vec<u32> = actual.iter().map(|value| value.to_bits()).collect();
        let count = differing("luma bits", &expected_bits, &actual_bits);
        let worst = expected.iter().zip(&actual).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
        println!("stabilization luma, shape {case}, fused {fused}: {count} of {} values differ, largest difference {worst}", expected.len());
        assert_eq!(count, 0, "{width} x {height}, fused {fused}");
    }
}

#[test]
fn components_to_bayer_equals_the_reference() {
    let Some(context) = context() else { return };
    for (case, (width, height)) in [(64usize, 48usize), (130, 46), (322, 134)].into_iter().enumerate() {
        for cfa in 0..4 {
            let crop = HqCrop { x: 4, y: 4, width: width - 8, height: height - 8 };
            let tables = Tables::new(width, height, crop, 16384, 210 + case as u64);
            let stream = HqComponentStream { plane_width: width / 2, median_bits: 12, cfa_layout: cfa };
            let mut developer = tables.developer(&context, false, None, Some(stream));
            let mut random = Sequence(117 + case as u64 + cfa as u64);
            let components = random.signed(tables.plane());
            let before = random.codes(tables.plane(), 65536);
            let mut expected: Vec<u32> = bytemuck::cast_slice(&before).to_vec();
            let cells = (tables.plane() / 4) as i32;
            reference::components_to_bayer(&components, &mut expected, (width / 2) as i32, cells, 12, cfa as i32);

            developer.write_plane(HqPlane::Working, bits(&components)).unwrap();
            developer.write_plane(HqPlane::Raw, &before).unwrap();
            developer.launch(HqKernel::ComponentsToBayer).unwrap();
            let actual = read(&mut developer, HqPlane::Raw, tables.plane());
            assert_eq!(differing("raw", bytemuck::cast_slice::<u32, u16>(&expected), &actual), 0, "{width} x {height}, cfa {cfa}");
        }
    }
}

/// The first stage of a development, as `TryDevelopOnDevice` chooses it.
#[derive(Clone, Copy, Debug, PartialEq)]
enum First {
    Plain,
    Calibrated(bool),
    Shade,
    Aberration { shade: bool },
}

/// The passes of `TryDevelopOnDevice` on the processor, with the buffers shared as the C# class shares them.
#[allow(clippy::too_many_arguments)]
fn develop_reference(
    tables: &Tables,
    image: &Image,
    optics: &Optics,
    lens: &Lens,
    frame: &[u16],
    first: First,
    calibrated: Option<(&[u16], &[u8])>,
    table_flags: Option<i32>,
    components: Option<i32>,
) -> Vec<u16> {
    let length = tables.plane();
    let mut raw = frame.to_vec();
    let mut working = vec![0u16; length];
    let mut green = vec![0u16; length];
    let mut luma = vec![0u16; length];
    let (mut cb, mut cr) = (vec![0i16; length], vec![0i16; length]);
    if let Some(cfa) = components {
        let mut bayer = vec![0u32; length / 2];
        let planes: &[i16] = bytemuck::cast_slice(frame);
        reference::components_to_bayer(planes, &mut bayer, (tables.width / 2) as i32, (length / 4) as i32, 12, cfa);
        raw = bytemuck::cast_slice(&bayer).to_vec();
    }
    match first {
        First::Plain => reference::working_bayer(&raw, &mut working, &tables.working_tables, image),
        First::Calibrated(nominal) => {
            let (codes, dither) = calibrated.unwrap();
            reference::working_bayer_calibrated(&raw, &mut working, codes, dither, image, nominal)
        }
        First::Shade => {
            reference::shade_bayer(&raw, &mut working, &tables.forward, &tables.encode, &lens.profile, optics, image)
        }
        First::Aberration { .. } => {
            // The camera-linear mosaic borrows the luma plane.
            reference::linear_bayer(&raw, &mut luma, &tables.forward, &tables.linear_tables, &lens.profile, optics, image);
            reference::correct_aberration(&luma, &mut working, &tables.encode, &lens.profile, optics, image);
        }
    }
    reference::interpolate_green(&working, &mut green, image);
    reference::working_yuv(&working, &green, &mut luma, &mut cb, &mut cr, image);
    reference::camera_matrix(
        &mut luma,
        &mut cb,
        &mut cr,
        &tables.working_to_linear,
        &tables.matrix,
        tables.exposure,
        tables.ceiling,
        image,
        false,
    );
    let mut rgb = vec![0u16; 3 * tables.picture()];
    reference::finish_rgb(&luma, &cb, &cr, &tables.transfer, &mut rgb, image);
    if let Some(flags) = table_flags {
        reference::apply_table(&mut rgb, &tables.nodes, &tables.pre_table, flags, image);
    }
    rgb
}

#[test]
fn a_whole_development_equals_the_reference_passes() {
    let Some(context) = context() else { return };
    let variants = [
        (First::Plain, None, false),
        (First::Calibrated(false), None, false),
        (First::Calibrated(true), Some(3), false),
        (First::Shade, None, false),
        (First::Aberration { shade: false }, None, false),
        (First::Aberration { shade: true }, Some(2), false),
        (First::Plain, Some(1), true),
    ];
    for (case, (first, table_flags, components)) in variants.into_iter().enumerate() {
        let (width, height, crop) = if components {
            (130, 46, HqCrop { x: 4, y: 4, width: 121, height: 37 })
        } else {
            shapes()[case % 3]
        };
        let tables = Tables::new(width, height, crop, 16384, 300 + case as u64);
        let lens = Lens::new(&tables, case % 2 == 0, 13, 9, 310 + case as u64);
        let mut random = Sequence(320 + case as u64);

        let nominal = first == First::Calibrated(true);
        let cases = if nominal { 7 } else { 3 };
        let dither: Vec<u8> = (0..4096).map(|_| random.below(cases) as u8).collect();
        let codes = random.codes(3 * cases as usize * if nominal { 4096 } else { 16384 }, 65536);
        let calibrated = matches!(first, First::Calibrated(_));
        let stream = components.then_some(HqComponentStream { plane_width: width / 2, median_bits: 12, cfa_layout: 2 });
        let mut developer = tables.developer(
            &context,
            false,
            calibrated.then_some(HqCalibratedBayer { nominal, dither: &dither }),
            stream,
        );
        if calibrated {
            developer.set_calibrated_bayer(Some(&codes)).unwrap();
        }
        match first {
            First::Shade => developer.set_optics(Some(&lens.optics(true, false))).unwrap(),
            First::Aberration { shade } => developer.set_optics(Some(&lens.optics(shade, true))).unwrap(),
            _ => {}
        }
        if let Some(flags) = table_flags {
            developer
                .set_table(Some(&HqTable {
                    nodes: &tables.nodes,
                    stretch: (flags & 1) != 0,
                    hdr_pre_table: if (flags & 2) != 0 { Some(&tables.pre_table) } else { None },
                }))
                .unwrap();
        }

        let frame = if components {
            // Small component values, so that the reconstructed mosaic is not all clipped.
            let planes: Vec<i16> = (0..tables.plane()).map(|_| random.below(4096) as i16 - 2048).collect();
            bits(&planes).to_vec()
        } else {
            random.codes(tables.plane(), 16384)
        };
        let expected = develop_reference(
            &tables,
            &developer.image(),
            &developer.optics(),
            &lens,
            &frame,
            first,
            calibrated.then_some((&codes[..], &dither[..])),
            table_flags,
            components.then_some(2),
        );

        developer.develop_on_device(&frame, components).unwrap();
        let actual = read_picture(&mut developer, tables.picture());
        assert_eq!(differing("rgb", &expected, &actual), 0, "variant {case}: {first:?}, table {table_flags:?}");

        // The same frame again: nothing a pass left behind may change the result.
        if !components {
            let mut again = vec![0u16; expected.len()];
            developer.develop(&frame, &mut again).unwrap();
            assert_eq!(differing("rgb, second run", &expected, &again), 0, "variant {case}");
        }
    }
}

#[test]
fn a_picture_without_margin_is_refused() {
    let Some(context) = context() else { return };
    let tables = Tables::new(64, 48, HqCrop { x: 2, y: 2, width: 40, height: 30 }, 16384, 400);
    let setup = HqSetup {
        width: 64,
        height: 48,
        crop: tables.crop,
        forward: &tables.forward,
        linear_to_working: &tables.encode,
        calibrated_bayer: None,
        component_stream: None,
    };
    assert!(HqFrameDeveloper::new(&context, &setup).is_err());
    let setup = HqSetup { crop: HqCrop { x: 8, y: 6, width: 40, height: 40 }, ..setup };
    assert!(HqFrameDeveloper::new(&context, &setup).is_err());
}
