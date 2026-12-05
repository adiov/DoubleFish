//! End-to-end comparison with the C# engine, byte for byte. Not a port of a C# test file.
//!
//! The optional reference files cover packed maps of both eyes for two lenses (all
//! samples), Theater maps, the planar 16-bit resampler on a pseudo-random frame, the
//! full-precision resampler (fixed, moving, 4:4:4, Theater), the RGB24 preview map and sampler,
//! and the YUV conversions.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use super::fixtures;
use super::remap_test_support::{calibrated_settings, per_unit_39mm};
use crate::api::{ConversionSettings, FactoryLensModel, LensMaskMode, MediaInfo, ProjectionMode, Rational, Rotation, ViewerEye};
use crate::remap::bicubic_kernel::BicubicKernel;
use crate::remap::frame_resampler::FrameResampler;
use crate::api::StabilizationPath;
use crate::remap::plane_black_levels::PlaneBlackLevels;
use crate::remap::precise_remap_requests;
use crate::remap::remap_eye_request::RemapEyeRequest;
use crate::remap::remap_map_builder;
use crate::remap::remap_mask::RemapMaskMode;
use crate::remap::remap_plan::RemapPlan;
use crate::remap::remap_sample::RemapSample;
use crate::remap::rgb16_dpx_resampler::Rgb16DpxResampler;
use crate::remap::rgb24_preview_map;
use crate::remap::rgb24_preview_sampler;
use crate::remap::theater_geometry::TheaterGeometry;
use crate::remap::yuv_code::{self, Packing444};
use crate::{CancellationToken, TimeSpan};

fn reference(_test_name: &str) -> Option<PathBuf> {
    crate::support::test_support::reference_folder("remap/out")
}

fn read(folder: &Path, name: &str) -> Vec<u8> {
    std::fs::read(folder.join(name)).unwrap_or_else(|error| panic!("{name}: {error}"))
}

/// Compares with a reference file and reports the first difference instead of dumping megabytes.
#[track_caller]
fn assert_same_bytes(folder: &Path, name: &str, actual: &[u8]) {
    let expected = read(folder, name);
    assert_eq!(expected.len(), actual.len(), "{name}: length");
    let differences = expected.iter().zip(actual).filter(|(expected, actual)| expected != actual).count();
    if let Some(first) = expected.iter().zip(actual).position(|(expected, actual)| expected != actual) {
        panic!(
            "{name}: {differences} of {} bytes differ; the first at {first}: expected {}, actual {}",
            expected.len(),
            expected[first],
            actual[first]
        );
    }
}

/// The oracle program's `FillNoise` (a 32-bit xorshift; the top byte of each state).
fn fill_noise(length: usize, seed: u32) -> Vec<u8> {
    let mut state = seed;
    (0..length)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            (state >> 24) as u8
        })
        .collect()
}

/// The oracle program's `SavePlan`: row count, then per row first column, count and the samples.
fn plan_bytes(plan: &RemapPlan) -> Vec<u8> {
    let mut bytes = Vec::new();
    bytes.extend_from_slice(&plan.output_eye_height_pixels().to_le_bytes());
    for row in 0..plan.output_eye_height_pixels() as usize {
        let stored = plan.get_row(row);
        bytes.extend_from_slice(&stored.first_column.to_le_bytes());
        bytes.extend_from_slice(&(stored.samples.len() as i32).to_le_bytes());
        bytes.extend_from_slice(RemapSample::as_bytes(&stored.samples));
    }

    bytes
}

fn none() -> CancellationToken {
    CancellationToken::none()
}

fn request_a(eye: ViewerEye) -> RemapEyeRequest {
    RemapEyeRequest {
        horizon: Rotation::new(1.5, -0.7, 0.4),
        stabilization: Rotation::new(0.3, 0.2, -0.1),
        mask_stabilization: Rotation::new(-0.5, 0.1, 0.2),
        mask_mode: RemapMaskMode::Feathered,
        hide_neighbour_lens: true,
        ..RemapEyeRequest::new(fixtures::design_52mm_1024x540(), eye, 384)
    }
}

fn model_b() -> FactoryLensModel {
    per_unit_39mm().scale_to(960, 540).unwrap()
}

fn request_b(eye: ViewerEye) -> RemapEyeRequest {
    RemapEyeRequest { mask_mode: RemapMaskMode::HardEdge, ..RemapEyeRequest::new(model_b(), eye, 256) }
}

fn plans(requests: [RemapEyeRequest; 2]) -> Vec<Arc<RemapPlan>> {
    requests.iter().map(|request| Arc::new(remap_map_builder::build(request, 0, &none()).unwrap())).collect()
}

fn source_a() -> Vec<u8> {
    fill_noise(1024 * 540 * 3 * 2, 1)
}

fn settings_d() -> ConversionSettings {
    let media = MediaInfo {
        path: "fixture.MP4".to_string(),
        width: 1024,
        height: 540,
        frame_rate: Rational::new(60000, 1001),
        duration: TimeSpan::from_seconds(1.0),
        video_codec: "hevc".to_string(),
        pixel_format: "yuv422p10le".to_string(),
        has_audio: false,
        bit_depth: 10,
        ..MediaInfo::default()
    };
    ConversionSettings {
        output_eye_size_pixels: 256,
        lens_mask: LensMaskMode::Feathered,
        horizon: Rotation::new(1.0, 2.0, 3.0),
        ..calibrated_settings(&media, &fixtures::design_52mm_1024x540(), ProjectionMode::Precise)
    }
}

fn dpx_resampler(
    stabilization: Option<&StabilizationPath>,
    theater: Option<TheaterGeometry>,
    mono: bool,
    first_source_frame: i64,
    frame_count: i64,
    packing: Option<Packing444>,
) -> Rgb16DpxResampler {
    Rgb16DpxResampler::new(
        &ConversionSettings { stabilization: stabilization.cloned(), ..settings_d() },
        theater,
        mono,
        1024,
        540,
        &none(),
        first_source_frame,
        frame_count,
        packing,
        false,
    )
    .unwrap()
}

fn rgb_d() -> Vec<u8> {
    let mut resampler = dpx_resampler(None, None, false, 0, 0, None);
    let mut output = vec![0_u8; resampler.output_frame_bytes()];
    resampler.resample(&source_a(), &mut output, None).unwrap();
    output
}

fn rgb24_e() -> (Vec<u8>, Vec<u8>) {
    let requests = precise_remap_requests::create(&settings_d(), 128, 1024, 540, None, None, true).unwrap();
    let map = rgb24_preview_map::build(&requests, None, &none(), false, None, 0, None).unwrap();
    let map_bytes: Vec<u8> = map
        .iter()
        .flat_map(|sample| [sample.source_x, sample.source_y, sample.opacity])
        .flat_map(f32::to_le_bytes)
        .collect();
    let source = fill_noise(1024 * 540 * 3, 3);
    let mut output = vec![0_u8; map.len() * 3];
    rgb24_preview_sampler::resample(&source, 1024, 540, &map, 256, &mut output, &none(), false).unwrap();
    (map_bytes, output)
}

#[test]
fn packed_maps_of_both_eyes_equal_the_reference_sample_for_sample() {
    let Some(folder) = reference("packed_maps_of_both_eyes_equal_the_reference_sample_for_sample") else {
        return;
    };

    let a = plans([request_a(ViewerEye::Left), request_a(ViewerEye::Right)]);
    assert_same_bytes(&folder, "a_plan_left.bin", &plan_bytes(&a[0]));
    assert_same_bytes(&folder, "a_plan_right.bin", &plan_bytes(&a[1]));
    let b = plans([request_b(ViewerEye::Left), request_b(ViewerEye::Right)]);
    assert_same_bytes(&folder, "b_plan_left.bin", &plan_bytes(&b[0]));
    assert_same_bytes(&folder, "b_plan_right.bin", &plan_bytes(&b[1]));
}

#[test]
fn theater_maps_equal_the_reference() {
    let Some(folder) = reference("theater_maps_equal_the_reference") else {
        return;
    };

    let circular = TheaterGeometry::new(320, 180, true, &fixtures::design_52mm_1024x540().lens_name);
    let plan = remap_map_builder::build_theater(&request_a(ViewerEye::Left), &circular, &none()).unwrap();
    assert_same_bytes(&folder, "c_plan_circular.bin", &plan_bytes(&plan));
    let wide = TheaterGeometry::new(192, 108, false, &model_b().lens_name);
    let plan = remap_map_builder::build_theater(&request_b(ViewerEye::Left), &wide, &none()).unwrap();
    assert_same_bytes(&folder, "c_plan_wide.bin", &plan_bytes(&plan));
}

#[test]
fn resampled_frames_equal_the_reference_word_for_word() {
    let Some(folder) = reference("resampled_frames_equal_the_reference_word_for_word") else {
        return;
    };

    let a = plans([request_a(ViewerEye::Left), request_a(ViewerEye::Right)]);
    let source = source_a();
    let resampler = FrameResampler::new(&a, PlaneBlackLevels::yuv_limited_range(), 0, None).unwrap();
    let mut output = vec![0_u8; resampler.output_frame_bytes()];
    resampler.resample(&source, &mut output).unwrap();
    assert_same_bytes(&folder, "a_out_yuv.bin", &output);
    let resampler = FrameResampler::new(&a, PlaneBlackLevels::rgb(), 0, Some(BicubicKernel::catmull_rom())).unwrap();
    resampler.resample(&source, &mut output).unwrap();
    assert_same_bytes(&folder, "a_out_rgb_catmull.bin", &output);

    let b = plans([request_b(ViewerEye::Left), request_b(ViewerEye::Right)]);
    let source = fill_noise(960 * 540 * 3 * 2, 2);
    let resampler = FrameResampler::new(&b, PlaneBlackLevels::rgb(), 0, None).unwrap();
    let mut output = vec![0_u8; resampler.output_frame_bytes()];
    resampler.resample(&source, &mut output).unwrap();
    assert_same_bytes(&folder, "b_out_rgb.bin", &output);
}

#[test]
fn full_precision_resampler_equals_the_reference() {
    let Some(folder) = reference("full_precision_resampler_equals_the_reference") else {
        return;
    };

    let source = source_a();
    assert_same_bytes(&folder, "d_out_rgb.bin", &rgb_d());

    let mut resampler = dpx_resampler(None, None, false, 0, 0, Some(Packing444::new(1, false).unwrap()));
    let mut output = vec![0_u8; resampler.output_frame_bytes()];
    resampler.resample(&source, &mut output, None).unwrap();
    assert_same_bytes(&folder, "d_out_444.bin", &output);

    let path = StabilizationPath::new(
        4,
        &[Rotation::new(0.5, -0.25, 1.0), Rotation::new(-1.5, 0.75, -2.0)],
        Some(&[Rotation::new(3.0, 1.0, 0.0), Rotation::new(-2.0, 0.5, 1.0)]),
    )
    .unwrap();
    let mut resampler = dpx_resampler(Some(&path), None, false, 4, 2, None);
    assert!(resampler.is_moving());
    resampler.resample(&source, &mut output, None).unwrap();
    assert_same_bytes(&folder, "d_out_moving0.bin", &output);
    resampler.resample(&source, &mut output, None).unwrap();
    assert_same_bytes(&folder, "d_out_moving1.bin", &output);

    let theater = TheaterGeometry::new(256, 144, true, &fixtures::design_52mm_1024x540().lens_name);
    let mut resampler = dpx_resampler(None, Some(theater), true, 0, 0, None);
    let mut output = vec![0_u8; resampler.output_frame_bytes()];
    resampler.resample(&source, &mut output, None).unwrap();
    assert_same_bytes(&folder, "d_out_theater.bin", &output);
}

#[test]
fn rgb24_preview_map_and_sampler_equal_the_reference() {
    let Some(folder) = reference("rgb24_preview_map_and_sampler_equal_the_reference") else {
        return;
    };

    let (map, output) = rgb24_e();
    assert_same_bytes(&folder, "e_map.bin", &map);
    assert_same_bytes(&folder, "e_out.bin", &output);
    // The C#'s SSE4.1 body for sequential playback gave the same file as its scalar body.
    assert_same_bytes(&folder, "e_out_sequential.bin", &output);
}

#[test]
fn yuv_conversions_equal_the_reference() {
    let Some(folder) = reference("yuv_conversions_equal_the_reference") else {
        return;
    };

    const WIDTH: i32 = 512;
    const HEIGHT: i32 = 256;
    let rgb = rgb_d();
    let mut yuv = vec![0_u8; rgb.len()];
    yuv_code::from_planar_rgb(&rgb, &mut yuv, WIDTH, HEIGHT, yuv_code::bt709_full_range_10()).unwrap();
    assert_same_bytes(&folder, "f_yuv_bt709_full.bin", &yuv);
    yuv_code::from_planar_rgb(&rgb, &mut yuv, WIDTH, HEIGHT, &yuv_code::get_matrix(9, false, false, false).unwrap()).unwrap();
    assert_same_bytes(&folder, "f_yuv_bt2020_limited.bin", &yuv);
    yuv_code::from_planar_rgb(&rgb, &mut yuv, WIDTH, HEIGHT, &yuv_code::get_matrix(1, false, true, false).unwrap()).unwrap();
    assert_same_bytes(&folder, "f_yuv_bt709_ffmpeg.bin", &yuv);
    let mut copy = rgb.clone();
    yuv_code::from_planar_rgb_to_444(&mut copy, WIDTH, HEIGHT, 9, true, &none(), false).unwrap();
    assert_same_bytes(&folder, "f_444_bt2020_full.bin", &copy);
    let mut small = vec![0_u8; (WIDTH * HEIGHT * 3 / 2) as usize];
    yuv_code::from_planar_rgb_to_limited_420(&rgb, &mut small, WIDTH, HEIGHT, &none(), false).unwrap();
    assert_same_bytes(&folder, "f_420_planar.bin", &small);

    let (_, rgb24) = rgb24_e();
    let mut packed = vec![0_u8; 256 * 128 * 3 / 2];
    yuv_code::from_packed_rgb24_to_limited_420(&rgb24, &mut packed, 256, 128, &none(), false).unwrap();
    assert_same_bytes(&folder, "f_420_packed_limited.bin", &packed);
    yuv_code::from_packed_rgb24_to_full_420(&rgb24, &mut packed, 256, 128, &none(), 9).unwrap();
    assert_same_bytes(&folder, "f_420_packed_full_bt2020.bin", &packed);
}
