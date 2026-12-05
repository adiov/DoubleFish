//! Ports of the C# tests that compare a CUDA projector with the processor, for the projectors of the
//! cargo feature `gpu` (`remap::gpu_projectors`, kernels of the crate doublefish-gpu):
//!
//! - `CudaRgb24FrameProjectorTests.cs`: `ResidentRgb16ProjectsToTheSameRgb24AsTheHost`. The C#
//!   uploads the packed picture itself and hands the projector the device address; here the packed
//!   picture is handed over in system memory.
//! - the three `[CudaFact]` tests of `YuvCodeTests.cs`. The C# reads the Y'CbCr frame from device
//!   memory (`YuvFrame`); here the projector returns it. The test of the verified packing also runs
//!   the other three packings.
//! - `CudaDpxProjectorTests.cs`: `FixedFloatMapMatchesCpuAcrossMaskAndStencilEdges`, the row
//!   without a packing (kernel `projectDpxRgb16`) and the rows with one (`projectYuv444p10`).
//!
//! Not ports: the tests at the end, of what the wrappers add (the processor choice, the counters,
//! the refusals).
//!
//! `CudaRemapMapBuilderTests.cs` is in `ffmpeg/tests/cuda_remap_map_builder_tests.rs`, and the
//! comparisons on a developed frame of a real clip are in `ffmpeg/tests/gpu_projection_tests.rs`.
//!
//! Without a device every test prints a note and returns.

use std::collections::HashSet;
use std::sync::Arc;

use sha2::{Digest, Sha256};

use super::remap_test_support::{at_opacity, noise_frame, plan_from_function, words_of};
use crate::api::ViewerEye;
use crate::ffmpeg::precise_preview;
use crate::gpu::{self, GpuUse, ProcessorScope};
use crate::remap::remap_plan::{RemapPlan, RemapRow};
use crate::remap::remap_sample::{RemapSample, RemapSourcePosition};
use crate::remap::rgb16_dpx_resampler::Rgb16DpxResampler;
use crate::remap::{yuv_code, FrameResampler, Packing444, PlaneBlackLevels};
use crate::CancellationToken;

/// The C# `[CudaFact]` skip: true (after a printed note) when no device opens.
pub(crate) fn skip_because_there_is_no_device(test_name: &str) -> bool {
    if gpu::has_selected_device() {
        return false;
    }

    println!("{test_name} skipped: no device opens (or DOUBLEFISH_GPU=0).");
    true
}

/// What a comparison of two frames found.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Difference {
    pub(crate) compared: usize,
    pub(crate) differing: usize,
    pub(crate) largest: i64,
}

impl Difference {
    /// Compares two frames of 16-bit words and prints the counts.
    pub(crate) fn of_words(name: &str, expected: &[u8], actual: &[u8]) -> Difference {
        assert_eq!(expected.len(), actual.len(), "{name}: the frames have different sizes");
        let mut difference = Difference { compared: expected.len() / 2, ..Difference::default() };
        for (first, second) in expected.chunks_exact(2).zip(actual.chunks_exact(2)) {
            if first != second {
                let delta = i64::from(u16::from_le_bytes([first[0], first[1]])) - i64::from(u16::from_le_bytes([second[0], second[1]]));
                difference.differing += 1;
                difference.largest = difference.largest.max(delta.abs());
            }
        }

        difference.print(name, "words");
        difference
    }

    /// Compares two frames of bytes and prints the counts.
    pub(crate) fn of_bytes(name: &str, expected: &[u8], actual: &[u8]) -> Difference {
        assert_eq!(expected.len(), actual.len(), "{name}: the frames have different sizes");
        let mut difference = Difference { compared: expected.len(), ..Difference::default() };
        for (first, second) in expected.iter().zip(actual) {
            if first != second {
                difference.differing += 1;
                difference.largest = difference.largest.max((i64::from(*first) - i64::from(*second)).abs());
            }
        }

        difference.print(name, "bytes");
        difference
    }

    fn print(&self, name: &str, unit: &str) {
        println!("{name}: {} {unit} compared, {} differing, largest difference {}", self.compared, self.differing, self.largest);
    }

    #[track_caller]
    pub(crate) fn assert_none(&self, name: &str) {
        assert!(self.compared > 0, "{name}: nothing was compared");
        assert_eq!(0, self.differing, "{name}: the device differs from the processor (largest difference {})", self.largest);
    }
}

/// G, B, R planes as one R, G, B triple per pixel (what a device developer leaves).
pub(crate) fn pack_rgb16(planar: &[u8], pixel_count: usize) -> Vec<u8> {
    let mut packed = vec![0_u8; planar.len()];
    for pixel in 0..pixel_count {
        packed[6 * pixel..6 * pixel + 2].copy_from_slice(&planar[2 * (2 * pixel_count + pixel)..][..2]);
        packed[6 * pixel + 2..6 * pixel + 4].copy_from_slice(&planar[2 * pixel..][..2]);
        packed[6 * pixel + 4..6 * pixel + 6].copy_from_slice(&planar[2 * (pixel_count + pixel)..][..2]);
    }

    packed
}

#[test]
fn resident_rgb16_projects_to_the_same_rgb24_as_the_host() {
    if skip_because_there_is_no_device("resident_rgb16_projects_to_the_same_rgb24_as_the_host") {
        return;
    }

    const SOURCE_WIDTH: i32 = 13;
    const SOURCE_HEIGHT: i32 = 12;
    const EYE_WIDTH: i32 = 9;
    const OUTPUT_HEIGHT: i32 = 35;
    fn plan(eye: ViewerEye, offset: i32) -> Arc<RemapPlan> {
        let pack = |x: f64, y: f64, opacity: f64| RemapSample::pack(&RemapSourcePosition::new(x, y, opacity, 0.0)).unwrap();
        let rows = (0..OUTPUT_HEIGHT)
            .map(|row| {
                if row % 5 == 0 {
                    RemapRow::empty()
                } else {
                    RemapRow::new(
                        offset,
                        vec![
                            pack(-0.25, f64::from(row.min(10)) + 0.25, 1.0),
                            pack(3.75 + f64::from(offset), 6.5, 0.57),
                            RemapSample::default(),
                            pack(5.5 - f64::from(offset), 4.25, 1.0),
                            pack(12.2, 11.25, 0.33),
                        ],
                    )
                }
            })
            .collect();
        Arc::new(RemapPlan::new(eye, EYE_WIDTH, SOURCE_WIDTH, SOURCE_HEIGHT, rows))
    }

    let plans = [plan(ViewerEye::Left, 0), plan(ViewerEye::Right, 1)];
    let cpu = FrameResampler::new(&plans, PlaneBlackLevels::rgb(), 0, None).unwrap();
    let mut projector = cpu.try_create_gpu_rgb24_projector().expect("a projector");

    // The eyes are not square: the projector of the RGB16 planes is refused, as in the C#.
    assert!(cpu.try_create_gpu_projector(false, None, None).is_none());

    let pixel_count = (SOURCE_WIDTH * SOURCE_HEIGHT) as usize;
    let planar_source = noise_frame(SOURCE_WIDTH as usize, SOURCE_HEIGHT as usize, 3, 17);
    let packed_source = pack_rgb16(&planar_source, pixel_count);

    let mut planar_output = vec![0_u8; cpu.output_frame_bytes()];
    cpu.resample(&planar_source, &mut planar_output).unwrap();
    let expected = precise_preview::convert_planar_rgb16_to_rows8(&planar_output, 2 * EYE_WIDTH, OUTPUT_HEIGHT);
    let mut actual = vec![0xAA_u8; expected.len()];
    assert!(projector.try_project_packed_rgb24(&packed_source, &mut actual));
    assert!(expected == actual);
    assert!(actual.iter().any(|value| *value != 0));
    let mut export = cpu.try_create_static_gpu_projector(None, None).unwrap();
    let mut expected_yuv = vec![0; planar_output.len()];
    let mut actual_yuv = vec![0; planar_output.len()];
    yuv_code::from_planar_rgb(&planar_output, &mut expected_yuv, cpu.output_width_pixels(), cpu.output_height_pixels(),
        yuv_code::bt709_full_range_10()).unwrap();
    assert!(export.try_project_yuv(&planar_source, false, &mut actual_yuv));
    assert!(actual_yuv == expected_yuv, "rectangular export map produced different 4:4:4 planes");
}

/// Two eyes with fractional positions, a soft edge and an empty border, as a lens mask makes them.
fn plans(size: i32, width: i32, height: i32) -> [Arc<RemapPlan>; 2] {
    [
        plan_from_function(size, width, height, |column, row| {
            let opacity = if column < 3 {
                0.0
            } else if column < 9 {
                f64::from(column - 2) / 7.0
            } else {
                1.0
            };
            at_opacity(1.37 + (f64::from(column) * 0.83), 0.61 + (f64::from(row) * 1.71), opacity)
        }),
        plan_from_function(size, width, height, |column, row| {
            at_opacity(
                f64::from(width) - 1.2 - (f64::from(column) * 0.91),
                f64::from(height) - 0.4 - (f64::from(row) * 1.69),
                if row > size - 4 { 0.0 } else { 1.0 },
            )
        }),
    ]
}

const SIZE: i32 = 64;
const WIDTH: i32 = 120;
const HEIGHT: i32 = 112;

#[test]
fn cuda_kernel_gives_the_processors_codes_from_planes_and_from_packed_pixels() {
    if skip_because_there_is_no_device("cuda_kernel_gives_the_processors_codes_from_planes_and_from_packed_pixels") {
        return;
    }

    let source = noise_frame(WIDTH as usize, HEIGHT as usize, 3, 11);
    let resampler = FrameResampler::new(&plans(SIZE, WIDTH, HEIGHT), PlaneBlackLevels::rgb(), 0, None).unwrap();
    let mut projector = resampler.try_create_gpu_projector(false, None, None).expect("a projector");

    let mut rgb = vec![0_u8; resampler.output_frame_bytes()];
    let mut expected = vec![0_u8; resampler.output_frame_bytes()];
    resampler.resample(&source, &mut rgb).unwrap();
    yuv_code::from_planar_rgb(
        &rgb,
        &mut expected,
        resampler.output_width_pixels(),
        resampler.output_height_pixels(),
        yuv_code::bt709_full_range_10(),
    )
    .unwrap();

    let mut actual = vec![0xAA_u8; expected.len()];
    assert!(projector.try_project_yuv(&source, false, &mut actual));
    assert!(expected == actual);

    // The same picture as packed R, G, B words (what a device developer leaves).
    let packed = pack_rgb16(&source, (WIDTH * HEIGHT) as usize);
    actual.fill(0xAA);
    assert!(projector.try_project_yuv(&packed, true, &mut actual));
    assert!(expected == actual);

    // The planes of the same projector are the resampler's.
    actual.fill(0xAA);
    assert!(projector.try_project(&source, &mut actual));
    assert!(rgb == actual);
    assert_eq!(3, projector.projected_frames());
}

#[test]
fn cuda_kernel_gives_the_processors_codes_for_each_matrix_and_range() {
    if skip_because_there_is_no_device("cuda_kernel_gives_the_processors_codes_for_each_matrix_and_range") {
        return;
    }

    let source = noise_frame(WIDTH as usize, HEIGHT as usize, 3, 12);
    let resampler = FrameResampler::new(&plans(SIZE, WIDTH, HEIGHT), PlaneBlackLevels::rgb(), 0, None).unwrap();
    let mut rgb = vec![0_u8; resampler.output_frame_bytes()];
    resampler.resample(&source, &mut rgb).unwrap();
    let mut seen = HashSet::new();
    for (matrix_coefficients, full_range, ffmpeg_levels) in
        [(1, true, false), (1, false, false), (9, true, false), (9, false, false), (1, false, true), (9, false, true)]
    {
        let matrix = yuv_code::get_matrix(matrix_coefficients, full_range, ffmpeg_levels, false).unwrap();
        let mut expected = vec![0_u8; resampler.output_frame_bytes()];
        yuv_code::from_planar_rgb(&rgb, &mut expected, resampler.output_width_pixels(), resampler.output_height_pixels(), &matrix).unwrap();

        // Outside the picture (the plans leave a border empty) limited range is 64, not 0.
        let codes = words_of(&expected);
        assert_eq!(if full_range { 0 } else { 64 }, codes[0] >> 6);
        assert_eq!(512, codes[(resampler.output_width_pixels() * resampler.output_height_pixels()) as usize] >> 6);

        let mut projector = resampler.try_create_gpu_projector(false, Some(&matrix), None).expect("a projector");
        let mut actual = vec![0xAA_u8; expected.len()];
        assert!(projector.try_project_yuv(&source, false, &mut actual));
        assert!(expected == actual, "matrix {matrix_coefficients}, full range {full_range}, FFmpeg levels {ffmpeg_levels}");
        seen.insert(Sha256::digest(&actual).to_vec());
    }

    // Six matrices, six different frames: the projector used the one it was given.
    assert_eq!(6, seen.len());
}

#[test]
fn cuda_resident_projection_writes_the_verified_high_bit_codes() {
    if skip_because_there_is_no_device("cuda_resident_projection_writes_the_verified_high_bit_codes") {
        return;
    }

    let source = noise_frame(WIDTH as usize, HEIGHT as usize, 3, 12);
    let resampler = FrameResampler::new(&plans(SIZE, WIDTH, HEIGHT), PlaneBlackLevels::rgb(), 0, None).unwrap();
    let none = CancellationToken::none();

    // The C# has the first row; the kernel has the other packings too.
    for (matrix_coefficients, full_range) in [(1, true), (1, false), (9, true), (9, false)] {
        let mut projector = resampler
            .try_create_gpu_projector(false, None, Some(Packing444::new(matrix_coefficients, full_range).unwrap()))
            .expect("a projector");
        let mut expected = vec![0_u8; resampler.output_frame_bytes()];
        let mut actual = vec![0xAA_u8; expected.len()];
        assert!(projector.try_project(&source, &mut expected));
        let mut processor = vec![0_u8; expected.len()];
        resampler.resample(&source, &mut processor).unwrap();
        assert!(processor == expected);
        yuv_code::from_planar_rgb_to_444(
            &mut expected,
            resampler.output_width_pixels(),
            resampler.output_height_pixels(),
            matrix_coefficients,
            full_range,
            &none,
            true,
        )
        .unwrap();
        assert!(projector.try_project_yuv(&source, false, &mut actual));
        assert!(expected == actual, "matrix {matrix_coefficients}, full range {full_range}");
        projector.set_yuv444_left_aligned(false);
        yuv_code::from_planar_rgb_to_444(&mut processor, resampler.output_width_pixels(), resampler.output_height_pixels(),
            matrix_coefficients, full_range, &none, false).unwrap();
        assert!(projector.try_project_yuv(&source, false, &mut actual));
        assert!(processor == actual, "FFmpeg words for matrix {matrix_coefficients}, full range {full_range}");
    }
}

#[test]
fn fixed_float_map_matches_cpu_across_mask_and_stencil_edges() {
    if skip_because_there_is_no_device("fixed_float_map_matches_cpu_across_mask_and_stencil_edges") {
        return;
    }

    const WIDTH: i32 = 18;
    const HEIGHT: i32 = 12;
    const SOURCE_PLANE: usize = (WIDTH * HEIGHT) as usize;

    // The first pixel is the outside pixel the C# leaves in its cleared device map.
    let map: [f32; 18] = [0.0, 0.0, 0.0, 0.2, 0.7, 1.0, 17.8, 11.9, 0.82, 2.73, 9.36, 0.3, 4.19, 3.67, 1.0, 7.1, 6.1, 0.998];
    let pixels = map.len() / 3;
    let values: Vec<u16> = (0..SOURCE_PLANE as i32 * 3).map(|i| (197 * i + 203 * i * i) as u16).collect();
    let input: Vec<u8> = values.iter().flat_map(|value| value.to_le_bytes()).collect();

    let samples: Vec<doublefish_gpu::DpxSample> =
        map.chunks_exact(3).map(|sample| doublefish_gpu::DpxSample { x: sample[0], y: sample[1], opacity: sample[2] }).collect();
    let context = gpu::context().expect("a device");
    // `[InlineData(0, false)]`, `(1, false)`, `(1, true)`, `(9, false)`: matrix 0 is the road without a packing.
    for (matrix, full_range) in [(0, false), (1, false), (1, true), (9, false)] {
        let packing = (matrix != 0).then(|| Packing444::new(matrix, full_range).unwrap());
        let mut projector = doublefish_gpu::DpxProjector::new(context, WIDTH as usize, HEIGHT as usize, &samples).expect("a projector");
        if let Some(packing) = &packing {
            projector = projector.with_packing(doublefish_gpu::Packing444 {
                matrix_coefficients: packing.matrix_coefficients() as u32,
                full_range: packing.full_range(),
            });
        }

        let mut actual = vec![0xAAAA_u16; pixels * 3];
        projector.project(&values, &mut actual).expect("the device projects");
        for pixel in 0..pixels {
            let offset = pixel * 3;
            let expected = match &packing {
                Some(yuv) => Rgb16DpxResampler::interpolate_444(
                    &input,
                    crate::remap::DpxSample::new(map[offset], map[offset + 1], map[offset + 2]),
                    WIDTH,
                    HEIGHT,
                    SOURCE_PLANE,
                    yuv,
                ),
                None => Rgb16DpxResampler::interpolate(&input, map[offset], map[offset + 1], map[offset + 2], WIDTH, HEIGHT, SOURCE_PLANE, false),
            };
            assert_eq!(
                expected,
                (actual[pixel], actual[pixel + pixels], actual[pixel + 2 * pixels]),
                "pixel {pixel}, matrix {matrix}, full range {full_range}"
            );
        }
    }
}

/// Not a port: `CudaProgram.ProcessorScope(useCpu: true)` leaves no projector to make, and
/// `DOUBLEFISH_GPU` is not touched here (the environment belongs to all tests).
#[test]
fn a_processor_scope_keeps_the_projectors_on_the_processor() {
    if skip_because_there_is_no_device("a_processor_scope_keeps_the_projectors_on_the_processor") {
        return;
    }

    let resampler = FrameResampler::new(&plans(SIZE, WIDTH, HEIGHT), PlaneBlackLevels::rgb(), 0, None).unwrap();
    {
        let _processor = ProcessorScope::new(true);
        assert!(resampler.try_create_gpu_projector(false, None, None).is_none());
        assert!(resampler.try_create_gpu_rgb24_projector().is_none());
    }

    assert!(resampler.try_create_gpu_projector(false, None, None).is_some());
}

/// Not a port: the conditions of `TryCreateCudaProjector`, the refusals and the counters.
#[test]
fn a_projector_refuses_what_it_was_not_made_for_and_counts_what_it_projects() {
    if skip_because_there_is_no_device("a_projector_refuses_what_it_was_not_made_for_and_counts_what_it_projects") {
        return;
    }

    let source = noise_frame(WIDTH as usize, HEIGHT as usize, 3, 13);
    let resampler = FrameResampler::new(&plans(SIZE, WIDTH, HEIGHT), PlaneBlackLevels::rgb(), 0, None).unwrap();

    // A black that is not 0 (Y'CbCr planes) has no device projector.
    let yuv = FrameResampler::new(&plans(SIZE, WIDTH, HEIGHT), PlaneBlackLevels::new(&[4096, 32768, 32768]).unwrap(), 0, None).unwrap();
    assert!(yuv.try_create_gpu_projector(false, None, None).is_none());
    assert!(yuv.try_create_gpu_rgb24_projector().is_none());

    let gpu_use = Arc::new(GpuUse::default());
    let mut projector = resampler.try_create_gpu_projector(false, None, None).expect("a projector").count_in(Arc::clone(&gpu_use));
    let mut expected = vec![0_u8; resampler.output_frame_bytes()];
    resampler.resample(&source, &mut expected).unwrap();
    let mut output = vec![0_u8; resampler.output_frame_bytes()];

    // Frames of another size are refused and leave the projector usable.
    assert!(!projector.try_project(&source[2..], &mut output));
    assert!(!projector.try_project(&source, &mut output[2..]));
    assert!(!projector.try_project_yuv(&source[2..], false, &mut output));
    assert!(!projector.try_project_packed_rgb24(&source, &mut output));
    assert_eq!(0, projector.projected_frames());
    assert!(projector.try_project(&source, &mut output));
    assert!(expected == output);

    // A map of another size is refused and the map in use stays.
    assert!(!projector.try_set_map(&resampler.dense_map()[1..]));
    output.fill(0xAA);
    assert!(projector.try_project(&source, &mut output));
    assert!(expected == output);

    // Another map: the eyes exchanged.
    let both = plans(SIZE, WIDTH, HEIGHT);
    let exchanged = FrameResampler::new(&[Arc::clone(&both[1]), Arc::clone(&both[0])], PlaneBlackLevels::rgb(), 0, None).unwrap();
    exchanged.resample(&source, &mut expected).unwrap();
    assert!(projector.try_set_map(&exchanged.dense_map()));
    assert!(projector.try_project(&source, &mut output));
    assert!(expected == output);

    assert_eq!(3, projector.projected_frames());
    assert_eq!(3, gpu_use.projected_frames());

    // Frames whose bytes do not start on a word boundary go through a copy and give the same words.
    let mut shifted_source = vec![0_u8; source.len() + 1];
    shifted_source[1..].copy_from_slice(&source);
    let mut shifted_output = vec![0_u8; output.len() + 1];
    assert!(projector.try_project(&shifted_source[1..], &mut shifted_output[1..]));
    assert!(expected == shifted_output[1..]);
}
