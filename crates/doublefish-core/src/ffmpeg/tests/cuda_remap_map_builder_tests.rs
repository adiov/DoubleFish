//! Port of tests/DoubleFish.Core.Tests/Remap/CudaRemapMapBuilderTests.cs:
//!
//! - the stabilised remap on the processor (`precise_stabilized_remap`) and the parameter block of
//!   the map kernel (`DeviceParameters_HoldTheMapperMatricesAndTheLens`);
//! - with the cargo feature `gpu` and a device, the module `on_the_device`: the map built on the
//!   device (`GpuMapBuilder`, the kernel `build_map.wgsl` of doublefish-gpu) against the
//!   processor's, sample for sample, and the stabilised export's choice between the two roads.
//!   The last assertion of `Projector_WithAStaticMap_RefusesToBuildOne_AndKeepsItsMap` reads the
//!   static map from the resampler, because a projector with a fixed map keeps no way to read
//!   its map back here.
//!
//! Not ports, at the end of `on_the_device`: the same comparisons for the float map of the moving
//! DPX projector (`buildDpxMap`), the measurement of the device's distance from the processor
//! that the kernel's margins rest on, and the time of both roads at export size.
//!
//! The helpers of the C# file are private to the Remap tests (`RemapTestSupport`), so this file
//! has its own: the lens is the factory design at the small frame size (the C# scales its fixture
//! `Design52mm`), and the noise frame is drawn value by value (the C# calls `Random.NextBytes`).
//! The test compares the remap with resamplers built here from the same requests, so neither
//! changes what it checks.

use std::sync::Arc;

use crate::api::{FactoryLensModel, Rotation, StabilizationPath, ViewerEye};
use crate::calibration::factory_lens_defaults;
use crate::ffmpeg::precise_stabilized_remap::PreciseStabilizedRemap;
use crate::lenses::dotnet_random::DotNetRandom;
use crate::remap::{remap_map_builder, FrameResampler, PlaneBlackLevels, RemapEyeRequest, RemapMaskMode};
use crate::CancellationToken;

const SMALL_EYE: i32 = 128;
const SMALL_WIDTH: i32 = 1024;
const SMALL_HEIGHT: i32 = 540;

fn small_lens() -> FactoryLensModel {
    factory_lens_defaults::create_model(factory_lens_defaults::rf_52mm_dual_fisheye(), SMALL_WIDTH, SMALL_HEIGHT, None, None).unwrap()
}

fn small_requests(correction: Option<Rotation>, mask_correction: Option<Rotation>) -> Vec<RemapEyeRequest> {
    [ViewerEye::Left, ViewerEye::Right]
        .into_iter()
        .map(|eye| RemapEyeRequest {
            lens_model: small_lens(),
            eye,
            output_eye_size_pixels: SMALL_EYE,
            horizon: Rotation::new(0.0, 0.4, -0.3),
            stabilization: correction.unwrap_or(Rotation::NONE),
            mask_stabilization: mask_correction.unwrap_or(Rotation::NONE),
            mask_mode: RemapMaskMode::Feathered,
            hide_neighbour_lens: true,
            ..RemapEyeRequest::default()
        })
        .collect()
}

fn small_resampler(correction: Option<Rotation>, mask_correction: Option<Rotation>) -> FrameResampler {
    let plans: Vec<_> = small_requests(correction, mask_correction)
        .iter()
        .map(|request| Arc::new(remap_map_builder::build(request, 0, &CancellationToken::none()).unwrap()))
        .collect();
    FrameResampler::new(&plans, PlaneBlackLevels::rgb(), 0, None).unwrap()
}

/// Twelve frames: still, a constant offset, a ramp, then noise of about 0.05 degrees; the mask has its own path.
fn small_path(first_frame: i64, with_mask: bool) -> StabilizationPath {
    let mut random = DotNetRandom::new(180);
    let mut noise = || (random.next_double() - 0.5) * 0.1;
    let mut picture = Vec::new();
    let mut mask = Vec::new();
    for frame in 0..12 {
        picture.push(if frame < 2 {
            Rotation::NONE
        } else if frame < 5 {
            Rotation::new(0.3, -0.2, 0.15)
        } else if frame < 8 {
            Rotation::new(0.1 * f64::from(frame), -0.05 * f64::from(frame), 0.02 * f64::from(frame))
        } else {
            let (yaw, pitch, roll) = (noise(), noise(), noise());
            Rotation::new(yaw, pitch, roll)
        });
        mask.push(if frame < 5 {
            Rotation::NONE
        } else {
            let (yaw, pitch, roll) = (noise(), noise(), noise());
            Rotation::new(yaw, pitch, roll)
        });
    }

    StabilizationPath::new(first_frame, &picture, if with_mask { Some(&mask) } else { None }).unwrap()
}

#[test]
fn stabilized_remap_on_the_processor_uses_each_frames_rotation_and_rebuilds_only_on_a_change() {
    const FIRST: i64 = 40;
    let path = small_path(FIRST, false);
    // An atomic counter: the callback of a stabilised remap is `Send`.
    let built = std::sync::atomic::AtomicI32::new(0);
    let mut remap = PreciseStabilizedRemap::with_projector(
        path.clone(),
        FIRST,
        small_resampler(None, None),
        None,
        Some(Box::new(|_, _| panic!("no device map without a projector"))),
        Box::new(|correction, mask| {
            built.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            Ok(small_resampler(Some(correction), mask))
        }),
    );

    let mut random = DotNetRandom::new(5);
    let source: Vec<u8> = (0..SMALL_WIDTH * SMALL_HEIGHT * 3 * 2).map(|_| random.next_below(256) as u8).collect();
    let mut output = vec![0_u8; (SMALL_EYE * 2 * SMALL_EYE * 6) as usize];
    let mut expected = vec![0_u8; output.len()];
    for frame in FIRST..FIRST + 12 {
        remap.transform(&source, &mut output).unwrap();
        small_resampler(Some(path.get_correction(frame).unwrap()), None).resample(&source, &mut expected).unwrap();
        assert!(expected == output, "frame {frame}");
    }

    // Frames 0 and 1 use the resampler handed in; frame 2 starts the constant, 5, 6, 7 are the ramp, 8 to 11 noise.
    assert_eq!(8, built.load(std::sync::atomic::Ordering::Relaxed));
    assert_eq!(12, remap.processor_frames());
    assert_eq!(0, remap.device_maps_built());

    // A named frame is remapped with its own rotation, and the order continues from it.
    remap.select_frame(FIRST + 6).unwrap();
    remap.transform(&source, &mut output).unwrap();
    small_resampler(Some(path.get_correction(FIRST + 6).unwrap()), None).resample(&source, &mut expected).unwrap();
    assert!(expected == output);
    remap.transform(&source, &mut output).unwrap();
    small_resampler(Some(path.get_correction(FIRST + 7).unwrap()), None).resample(&source, &mut expected).unwrap();
    assert!(expected == output);
    // A frame the path does not cover is refused, as before.
    remap.select_frame(FIRST + 12).unwrap();
    assert!(matches!(
        remap.transform(&source, &mut output),
        Err(crate::ffmpeg::Error::Api(crate::api::Error::ArgumentOutOfRange { .. }))
    ));
}
#[test]
fn device_parameters_hold_the_mapper_matrices_and_the_lens() {
    use crate::remap::tests::remap_test_support::per_unit_39mm;
    use crate::remap::RemapEyeMapper;

    let request = RemapEyeRequest {
        lens_model: per_unit_39mm(),
        eye: ViewerEye::Right,
        output_eye_size_pixels: 64,
        horizon: Rotation::NONE,
        stabilization: Rotation::new(0.3, -0.2, 0.15),
        mask_stabilization: Rotation::NONE,
        mask_mode: RemapMaskMode::Feathered,
        hide_neighbour_lens: true,
        ..RemapEyeRequest::default()
    };
    let mut block = [0.0_f64; RemapEyeMapper::DEVICE_PARAMETERS_PER_EYE];
    RemapEyeMapper::new(&request).unwrap().write_device_parameters(&mut block).unwrap();

    let model = per_unit_39mm();
    let eye = &model.right_eye;
    assert_eq!(1.0, block[18]);
    assert_eq!(2.0, block[19]);
    assert_eq!(1.0, block[20]);
    assert_eq!(
        [eye.center_x_pixels, eye.center_y_pixels, eye.radius_90_pixels, eye.magnify_horizontal, eye.magnify_vertical],
        block[21..26]
    );
    assert_eq!(model.distortion_percent_coefficients.as_slice(), &block[26..32]);
    assert_eq!([140.0, 3840.0, 2160.0, 0.0, 0.0], block[32..37]);
    assert_eq!(74.0, block[40]);
    assert_eq!(0.5, block[41]);

    // The picture's matrix differs from the mask's by the stabilisation; both are rotations.
    assert_ne!(block[..9], block[9..18]);
    for start in [0, 9] {
        for row in 0..3 {
            let length = (0..3).map(|column| block[start + 3 * row + column] * block[start + 3 * row + column]).sum::<f64>().sqrt();
            // xUnit's `Assert.Equal(1.0, length, 12)`: equal when rounded to 12 decimals.
            assert!((length - 1.0).abs() < 5e-13, "row {row} of the matrix at {start} has length {length}");
        }
    }

    // Without a mask, and with a mask that turns with the picture, there is no second matrix.
    RemapEyeMapper::new(&RemapEyeRequest { mask_mode: RemapMaskMode::None, ..request.clone() })
        .unwrap()
        .write_device_parameters(&mut block)
        .unwrap();
    assert_eq!([0.0, 0.0, 0.0], block[18..21]);
    RemapEyeMapper::new(&RemapEyeRequest { mask_stabilization: request.stabilization, ..request.clone() })
        .unwrap()
        .write_device_parameters(&mut block)
        .unwrap();
    assert_eq!(0.0, block[18]);
    assert_eq!([0.0; 9], block[9..18]);

    let mut short = [0.0_f64; RemapEyeMapper::DEVICE_PARAMETERS_PER_EYE - 1];
    assert!(RemapEyeMapper::new(&request).unwrap().write_device_parameters(&mut short).is_err_and(|error| error.is_argument()));
}

#[cfg(feature = "gpu")]
mod on_the_device {
    use std::time::Instant;

    use super::*;
    use crate::ffmpeg::precise_stabilized_remap::StabilizedFrameProjector;
    use crate::remap::gpu_projectors::GpuMapBuilder;
    use crate::remap::tests::gpu_projector_tests::skip_because_there_is_no_device;
    use crate::remap::tests::remap_test_support::{design_39mm, design_52mm, per_unit_39mm};
    use crate::remap::{yuv_code, DpxSample, RemapEyeMapper, RemapSample, Rgb16DpxResampler};

    #[allow(clippy::too_many_arguments)]
    fn requests(
        model: &FactoryLensModel,
        eye_size: i32,
        mask: RemapMaskMode,
        hide_neighbour: bool,
        horizon: Rotation,
        stabilization: Rotation,
        mask_stabilization: Rotation,
    ) -> Vec<RemapEyeRequest> {
        [ViewerEye::Left, ViewerEye::Right]
            .into_iter()
            .map(|eye| RemapEyeRequest {
                lens_model: model.clone(),
                eye,
                output_eye_size_pixels: eye_size,
                horizon,
                stabilization,
                mask_stabilization,
                mask_mode: mask,
                hide_neighbour_lens: hide_neighbour,
                ..RemapEyeRequest::default()
            })
            .collect()
    }

    fn mappers(requests: &[RemapEyeRequest]) -> Vec<RemapEyeMapper> {
        requests.iter().map(|request| RemapEyeMapper::new(request).unwrap()).collect()
    }

    /// The processor's maps laid out as the device holds them: row by row, the eyes side by side.
    fn processor_map(requests: &[RemapEyeRequest]) -> Vec<RemapSample> {
        let size = requests[0].output_eye_size_pixels as usize;
        let mut map = vec![RemapSample::default(); size * size * requests.len()];
        for (eye, request) in requests.iter().enumerate() {
            remap_map_builder::build(request, 0, &CancellationToken::none()).unwrap().write_dense_rows(&mut map, size * requests.len(), eye * size);
        }

        map
    }

    /// Pixels at which the two maps would give a different picture (a sample without opacity is
    /// black wherever it points), and the lit pixels of the first.
    fn count_differences(expected: &[RemapSample], actual: &[RemapSample]) -> (usize, usize) {
        assert_eq!(expected.len(), actual.len());
        let lit = expected.iter().filter(|sample| sample.opacity_of_65535 != 0).count();
        let differences = expected
            .iter()
            .zip(actual)
            .filter(|(a, b)| !(a.opacity_of_65535 == 0 && b.opacity_of_65535 == 0) && a != b)
            .count();
        (differences, lit)
    }

    /// Builds the map of the requests on the device and returns it with the number of pixels the processor had to decide.
    fn device_map(requests: &[RemapEyeRequest]) -> (Vec<RemapSample>, usize) {
        let size = requests[0].output_eye_size_pixels;
        let mut builder = GpuMapBuilder::try_create(size, requests.len(), false).expect("a map builder");
        assert!(builder.try_build(&mappers(requests), &CancellationToken::none()));
        let mut map = vec![RemapSample::default(); (size * size) as usize * requests.len()];
        assert!(builder.try_download(&mut map));
        (map, builder.last_flagged_pixel_count())
    }

    /// The float map of the moving DPX road on the processor: what `Rgb16DpxResampler` samples each pixel with.
    fn processor_dpx_map(requests: &[RemapEyeRequest]) -> Vec<DpxSample> {
        let size = requests[0].output_eye_size_pixels;
        let (sin_longitude, cos_longitude) = remap_map_builder::longitude_tables(size);
        let mut map = vec![DpxSample::default(); (size * size) as usize * requests.len()];
        for (eye, mapper) in mappers(requests).iter().enumerate() {
            for row in 0..size as usize {
                let latitude = crate::projection::view_direction::angles::to_radians(
                    crate::remap::output_eye_geometry::latitude_degrees(row as f64, size),
                );
                let (sin_latitude, cos_latitude) = (crate::support::cmath::sin(latitude), crate::support::cmath::cos(latitude));
                for column in 0..size as usize {
                    let position = mapper.locate_direction(sin_longitude[column], cos_longitude[column], sin_latitude, cos_latitude);
                    if position.opacity > 0.0 {
                        map[(row * requests.len() + eye) * size as usize + column] = Rgb16DpxResampler::create_sample(&position);
                    }
                }
            }
        }

        map
    }

    fn device_dpx_map(requests: &[RemapEyeRequest]) -> (Vec<DpxSample>, usize) {
        let size = requests[0].output_eye_size_pixels;
        let mut builder = GpuMapBuilder::try_create(size, requests.len(), true).expect("a map builder");
        assert!(builder.try_build(&mappers(requests), &CancellationToken::none()));
        let mut map = vec![DpxSample::default(); (size * size) as usize * requests.len()];
        assert!(builder.try_download_dpx(&mut map));
        (map, builder.last_flagged_pixel_count())
    }

    /// Pixels the two float maps would sample differently, and the lit pixels of the first.
    fn count_dpx_differences(expected: &[DpxSample], actual: &[DpxSample]) -> (usize, usize) {
        assert_eq!(expected.len(), actual.len());
        let lit = expected.iter().filter(|sample| sample.opacity > 0.0).count();
        let same = |a: &DpxSample, b: &DpxSample| {
            a.x.to_bits() == b.x.to_bits() && a.y.to_bits() == b.y.to_bits() && a.opacity.to_bits() == b.opacity.to_bits()
        };
        #[allow(clippy::neg_cmp_op_on_partial_ord)]
        let differences =
            expected.iter().zip(actual).filter(|(a, b)| !(!(a.opacity > 0.0) && !(b.opacity > 0.0)) && !same(a, b)).count();
        (differences, lit)
    }

    /// `Cases()` of the C#: lens, mask, hide the neighbour, horizon, stabilisation, mask stabilisation.
    fn cases() -> Vec<(&'static str, RemapMaskMode, bool, [f64; 3], [f64; 3], [f64; 3])> {
        let none = [0.0, 0.0, 0.0];
        let rotations = [none, [0.05, -0.03, 0.04], [0.3, -0.2, 0.15], [-2.5, 1.75, 3.0], [12.0, -9.0, 20.0]];
        let mut cases = Vec::new();
        for lens in ["52", "39", "39unit"] {
            for mask in [RemapMaskMode::None, RemapMaskMode::HardEdge, RemapMaskMode::Feathered] {
                for rotation in rotations {
                    // The mask follows the picture, stays where it was, or has its own rotation.
                    let masked = mask != RemapMaskMode::None;
                    cases.push((lens, mask, masked, none, rotation, rotation));
                    cases.push((lens, mask, false, [1.2, -0.7, 0.4], rotation, none));
                    cases.push((lens, mask, masked, [0.0, 2.5, -1.5], rotation, [rotation[1], 0.02, -rotation[0]]));
                }
            }
        }

        cases
    }

    fn lens(name: &str) -> FactoryLensModel {
        match name {
            "52" => design_52mm(),
            "39" => design_39mm(),
            _ => per_unit_39mm(),
        }
    }

    fn rotate(angles: [f64; 3]) -> Rotation {
        Rotation::new(angles[0], angles[1], angles[2])
    }

    #[test]
    fn device_map_is_the_processors_map() {
        if skip_because_there_is_no_device("device_map_is_the_processors_map") {
            return;
        }

        let (mut compared, mut most_flagged) = (0, 0);
        for (lens_name, mask, hide_neighbour, horizon, stabilization, mask_stabilization) in cases() {
            let name = format!("{lens_name}, {mask:?}, {hide_neighbour}, {horizon:?}, {stabilization:?}, {mask_stabilization:?}");
            let requests =
                requests(&lens(lens_name), 384, mask, hide_neighbour, rotate(horizon), rotate(stabilization), rotate(mask_stabilization));

            let expected = processor_map(&requests);
            let (actual, flagged) = device_map(&requests);

            let (differences, lit) = count_differences(&expected, &actual);
            assert_eq!(0, differences, "{name}");
            assert!(lit > expected.len() / 4, "the case must light a good part of the picture: {name}");

            // The device does the work: the processor decides a few pixels in ten thousand at most.
            assert!(flagged <= expected.len() / 2000, "{name}: {flagged} pixels were left to the processor");
            compared += expected.len();
            most_flagged = most_flagged.max(flagged);
        }

        println!("device_map_is_the_processors_map: {compared} samples compared, 0 differing, at most {most_flagged} of 294912 decided by the processor");
    }

    #[test]
    fn device_map_stabilized_neighbour_lens_fade_matches_native_opacity() {
        if skip_because_there_is_no_device("device_map_stabilized_neighbour_lens_fade_matches_native_opacity") {
            return;
        }

        const SIZE: usize = 512;
        let mut requests = requests(
            &design_52mm(),
            SIZE as i32,
            RemapMaskMode::Feathered,
            true,
            Rotation::NONE,
            Rotation::new(1.0, 0.0, 0.0),
            Rotation::new(-3.0, 0.0, 0.0),
        );
        for request in &mut requests {
            request.eye_rotation = Some(Rotation::NONE);
        }

        let (actual, _) = device_map(&requests);

        // 0.663454476262 from the native ray probe, rounded to the map's Q16 opacity.
        assert_eq!(43479, actual[255 * SIZE * 2 + 487].opacity_of_65535);
        assert_eq!(43479, actual[255 * SIZE * 2 + SIZE + 487].opacity_of_65535);
        assert_eq!(0, count_differences(&processor_map(&requests), &actual).0);
    }

    /// The requests of `DeviceMap_IsTheProcessorsMap_AtExportSize_ForSmallRandomRotations`: 4096 pixels
    /// per eye from the 8192 x 4320 frame of the 5.2mm lens, 33.5 million samples per map.
    fn export_size_requests(frames: usize) -> Vec<Vec<RemapEyeRequest>> {
        let mut random = DotNetRandom::new(52);
        let mut noise = || (random.next_double() - 0.5) * 0.2;
        (0..frames)
            .map(|_| {
                let picture = Rotation::new(noise(), noise(), noise());
                let mask = Rotation::new(noise(), noise(), noise());
                requests(&design_52mm(), 4096, RemapMaskMode::Feathered, true, Rotation::new(0.0, 0.37, -0.21), picture, mask)
            })
            .collect()
    }

    #[test]
    fn device_map_is_the_processors_map_at_export_size_for_small_random_rotations() {
        if skip_because_there_is_no_device("device_map_is_the_processors_map_at_export_size_for_small_random_rotations") {
            return;
        }

        // One builder for the three frames, as an export has; the first build also compiles the kernel.
        let mut builder = GpuMapBuilder::try_create(4096, 2, false).expect("a map builder");
        for (frame, requests) in export_size_requests(3).iter().enumerate() {
            let started = Instant::now();
            let expected = processor_map(requests);
            let processor_time = started.elapsed();

            let mappers = mappers(requests);
            let started = Instant::now();
            assert!(builder.try_build(&mappers, &CancellationToken::none()));
            let device_time = started.elapsed();
            let flagged = builder.last_flagged_pixel_count();
            let mut actual = vec![RemapSample::default(); expected.len()];
            assert!(builder.try_download(&mut actual));

            let (differences, lit) = count_differences(&expected, &actual);
            println!(
                "export size, frame {frame}: {} samples compared ({lit} lit), {differences} differing, {flagged} decided by the processor; \
                 processor {:.1} ms, device {:.1} ms",
                expected.len(),
                processor_time.as_secs_f64() * 1000.0,
                device_time.as_secs_f64() * 1000.0
            );
            assert_eq!(0, differences, "frame {frame}");
            assert!(flagged <= 20_000, "frame {frame}: {flagged} pixels were left to the processor");
        }
    }

    // ---- Not ports: the float map of the moving DPX projector, and the device's distance from the processor. ----

    #[test]
    fn device_dpx_map_is_the_processors_map() {
        if skip_because_there_is_no_device("device_dpx_map_is_the_processors_map") {
            return;
        }

        let (mut compared, mut most_flagged) = (0, 0);
        for (lens_name, mask, hide_neighbour, horizon, stabilization, mask_stabilization) in cases() {
            let name = format!("{lens_name}, {mask:?}, {hide_neighbour}, {horizon:?}, {stabilization:?}, {mask_stabilization:?}");
            let requests =
                requests(&lens(lens_name), 384, mask, hide_neighbour, rotate(horizon), rotate(stabilization), rotate(mask_stabilization));

            let expected = processor_dpx_map(&requests);
            let (actual, flagged) = device_dpx_map(&requests);

            let (differences, lit) = count_dpx_differences(&expected, &actual);
            assert_eq!(0, differences, "{name}");
            assert!(lit > expected.len() / 4, "the case must light a good part of the picture: {name}");
            compared += expected.len();
            most_flagged = most_flagged.max(flagged);
        }

        println!("device_dpx_map_is_the_processors_map: {compared} samples compared, 0 differing, at most {most_flagged} of 294912 decided by the processor");
    }

    #[test]
    fn device_dpx_map_is_the_processors_map_at_export_size_for_small_random_rotations() {
        if skip_because_there_is_no_device("device_dpx_map_is_the_processors_map_at_export_size_for_small_random_rotations") {
            return;
        }

        let mut builder = GpuMapBuilder::try_create(4096, 2, true).expect("a map builder");
        for (frame, requests) in export_size_requests(2).iter().enumerate() {
            let expected = processor_dpx_map(requests);
            let mappers = mappers(requests);
            let started = Instant::now();
            assert!(builder.try_build(&mappers, &CancellationToken::none()));
            let device_time = started.elapsed();
            let flagged = builder.last_flagged_pixel_count();
            let mut actual = vec![DpxSample::default(); expected.len()];
            assert!(builder.try_download_dpx(&mut actual));

            let (differences, lit) = count_dpx_differences(&expected, &actual);
            println!(
                "export size, float map, frame {frame}: {} samples compared ({lit} lit), {differences} differing, {flagged} decided by the processor; device {:.1} ms",
                expected.len(),
                device_time.as_secs_f64() * 1000.0
            );
            assert_eq!(0, differences, "frame {frame}");
        }
    }

    /// The kernel trusts its own value wherever it lies further from a rounding step than its
    /// margins (build_map.wgsl: 1e-9 degrees, 1e-7 source pixels in a position, 1e-5 in a 1/256
    /// pixel code or a 1/65535 opacity code, 1e-10 in an opacity). This measures how far the device really is from the
    /// processor, before any rounding, over every case of the theory at 384 and 1024 pixels.
    #[test]
    fn the_device_positions_are_the_processors_within_a_fraction_of_the_margins() {
        if skip_because_there_is_no_device("the_device_positions_are_the_processors_within_a_fraction_of_the_margins") {
            return;
        }

        let (mut position, mut angle, mut opacity, mut pixels) = (0.0_f64, 0.0_f64, 0.0_f64, 0_usize);
        for size in [384, 1024] {
            let (sin_longitude, cos_longitude) = remap_map_builder::longitude_tables(size);
            let mut builder = GpuMapBuilder::try_create(size, 2, true).expect("a map builder");
            for (lens_name, mask, hide_neighbour, horizon, stabilization, mask_stabilization) in cases() {
                if size == 1024 && lens_name != "52" {
                    continue;
                }

                let requests =
                    requests(&lens(lens_name), size, mask, hide_neighbour, rotate(horizon), rotate(stabilization), rotate(mask_stabilization));
                let mappers = mappers(&requests);
                let probed = builder.probe(&mappers).expect("the probe");
                for (eye, mapper) in mappers.iter().enumerate() {
                    for row in 0..size as usize {
                        let latitude = crate::projection::view_direction::angles::to_radians(
                            crate::remap::output_eye_geometry::latitude_degrees(row as f64, size),
                        );
                        let (sin_latitude, cos_latitude) = (crate::support::cmath::sin(latitude), crate::support::cmath::cos(latitude));
                        for column in 0..size as usize {
                            let expected = mapper.locate_direction(sin_longitude[column], cos_longitude[column], sin_latitude, cos_latitude);
                            let [x, y, device_opacity, device_angle] = probed[(row * 2 + eye) * size as usize + column];

                            // Next to the lens axis the processor's arc cosine is coarse; the kernel leaves
                            // those pixels to it (AXIS_MARGIN: a sine below 0.001, which is 0.0573 degrees).
                            if expected.field_angle_degrees < 0.0574 || expected.field_angle_degrees > 179.9426 {
                                continue;
                            }

                            pixels += 1;
                            angle = angle.max((device_angle - expected.field_angle_degrees).abs());
                            position = position.max((x - expected.x_pixel_index).abs()).max((y - expected.y_pixel_index).abs());
                            // A hard edge is a step, which the angle margin covers.
                            if mask != RemapMaskMode::HardEdge && expected.opacity > 0.0 && device_opacity > 0.0 {
                                opacity = opacity.max((device_opacity - expected.opacity).abs());
                            }
                        }
                    }
                }
            }
        }

        println!(
            "device against processor over {pixels} pixels: position {position:e} source pixels, field angle {angle:e} degrees, opacity {opacity:e}"
        );
        // A hundredth of the kernel's margins: of the 1/256 pixel code (the tightest for a position),
        // of the angle, and of the opacity both as a float and as a 1/65535 code.
        assert!(position < 1e-5 / 256.0 / 100.0, "position {position:e}");
        assert!(angle < 1e-9 / 100.0, "angle {angle:e}");
        assert!(opacity < 1e-10 / 100.0 && opacity * 65535.0 < 1e-5 / 100.0, "opacity {opacity:e}");
    }

    fn noise(seed: i32) -> Vec<u8> {
        let mut random = DotNetRandom::new(seed);
        (0..SMALL_WIDTH * SMALL_HEIGHT * 3 * 2).map(|_| random.next_below(256) as u8).collect()
    }

    #[test]
    fn stabilized_remap_on_the_device_gives_the_processors_frames() {
        if skip_because_there_is_no_device("stabilized_remap_on_the_device_gives_the_processors_frames") {
            return;
        }

        for with_mask in [false, true] {
            const FIRST: i64 = 7;
            let path = small_path(FIRST, with_mask);
            let unstabilized = small_resampler(None, None);
            let (output_width, output_height) = (unstabilized.output_width_pixels(), unstabilized.output_height_pixels());
            let mut projector = unstabilized.try_create_gpu_projector(true, None, None).expect("a projector");

            let source = noise(6);
            let mut output = vec![0_u8; unstabilized.output_frame_bytes()];
            let mut expected = vec![0_u8; output.len()];
            let mut expected_yuv = vec![0_u8; output.len()];
            let mut yuv = vec![0_u8; output.len()];

            // Without a map the projector projects nothing: the frame would be the processor's.
            assert!(!projector.try_project(&source, &mut output));
            assert!(!projector.try_project_yuv(&source, false, &mut yuv));

            let mut remap = PreciseStabilizedRemap::with_projector(
                path.clone(),
                FIRST,
                unstabilized,
                Some(Box::new(projector)),
                Some(Box::new(|correction, mask| Ok(small_requests(correction, mask)))),
                Box::new(|_, _| panic!("the processor must not be needed")),
            );

            for frame in FIRST..FIRST + 12 {
                // What the processor road gives for this frame (the rule of PreciseRemapRequests for the mask path).
                small_resampler(Some(path.get_correction(frame).unwrap()), path.get_mask_correction(frame).unwrap())
                    .resample(&source, &mut expected)
                    .unwrap();
                yuv_code::from_planar_rgb(&expected, &mut expected_yuv, output_width, output_height, yuv_code::bt709_full_range_10()).unwrap();

                // The road into the encoder: the frame is named, then projected to Y'CbCr on the device.
                remap.select_frame(frame).unwrap();
                yuv.fill(0xAA);
                let projected = remap.try_project_yuv(crate::gpu::ProjectionInput::Planar(&source), crate::gpu::YuvDestination::Host(&mut yuv));
                assert!(matches!(projected, crate::gpu::YuvProjection::Host), "frame {frame}, mask {with_mask}");
                assert!(expected_yuv == yuv, "frame {frame}, mask {with_mask}");

                // The road through the pipe: planar RGB back in system memory.
                output.fill(0xAA);
                remap.transform(&source, &mut output).unwrap();
                assert!(expected == output, "frame {frame}, mask {with_mask}");
            }

            // Without a mask path: frames 0 and 1 share a map, 2 to 4 share one, then one per frame = 9.
            // With one, the mask starts to move at frame 5, where the picture changes anyway.
            assert_eq!(9, remap.device_maps_built());
            assert_eq!(0, remap.processor_frames());
        }
    }

    #[test]
    fn projector_with_a_static_map_refuses_to_build_one_and_keeps_its_map() {
        if skip_because_there_is_no_device("projector_with_a_static_map_refuses_to_build_one_and_keeps_its_map") {
            return;
        }

        let resampler = small_resampler(None, None);
        let mut projector = resampler.try_create_gpu_projector(false, None, None).expect("a projector");
        let source = noise(7);
        let mut output = vec![0_u8; resampler.output_frame_bytes()];
        let mut expected = vec![0_u8; output.len()];
        resampler.resample(&source, &mut expected).unwrap();
        assert!(projector.try_project(&source, &mut output));
        assert!(expected == output);

        let requests = small_requests(Some(Rotation::new(1.0, 2.0, 3.0)), None);
        let mappers: Vec<RemapEyeMapper> = requests.iter().map(|request| RemapEyeMapper::new(request).unwrap()).collect();
        assert!(!StabilizedFrameProjector::try_build_map(&mut projector, &requests, &mappers));
        output.fill(0);
        assert!(projector.try_project(&source, &mut output));
        assert!(expected == output);

        // The static map equals the one the device builds for the same requests.
        let static_map = resampler.dense_map();
        assert_eq!(0, count_differences(&static_map, &device_map(&small_requests(None, None)).0).0);
    }
}
