//! Not a port of a C# test file: the parallax file group against reference files written by the
//! C# engine itself, compared bit for bit.
//! Each test prints a note and returns when the files are not on this machine.
//!
//! The tests named `still_...` use a luma plane the C# decoded from a recorded RF 5.2mm picture
//! (8192 x 5464); the others rebuild the synthetic inputs of the oracle.

use std::path::Path;

use super::parallax_test_support::oracle::{self, Comparison};
use super::parallax_test_support::{design_52mm, next_single, sample};
use crate::api::{CalibrationSource, FactoryEyeModel, FactoryLensModel, ViewerEye};
use crate::calibration::factory_eye_rotation;
use crate::corrections::eos_vr_clip_sidecar::{self, try_parse_double, try_parse_i32};
use crate::corrections::parallax_feature_grid::{self, ParallaxFeatures};
use crate::corrections::parallax_fit::{self, ParallaxObservation};
use crate::corrections::parallax_reprojection::{EyeAdjustment, ParallaxPair, ParallaxReprojection};
use crate::corrections::parallax_search::{self, StereoParallaxFit};
use crate::corrections::{parallax_descriptor, parallax_sidecar};
use crate::lenses::dotnet_random::DotNetRandom;
use crate::projection::view_direction::{angles, ViewDirection};
use crate::support::cmath;
use crate::CancellationToken;

/// `Pairs` of the oracle.
fn pair_numbers(features: &ParallaxFeatures) -> Vec<f64> {
    let mut numbers = vec![f64::from(features.cell_count), features.pairs.len() as f64];
    for pair in &features.pairs {
        numbers.extend_from_slice(&[
            pair.left.x_pixels,
            pair.left.y_pixels,
            pair.right.x_pixels,
            pair.right.y_pixels,
            f64::from(pair.rank),
        ]);
    }

    numbers
}

/// `Fit` of the oracle.
fn fit_numbers(fit: Option<&StereoParallaxFit>) -> Vec<f64> {
    let Some(fit) = fit else {
        return vec![0.0];
    };
    let mut numbers = vec![1.0];
    numbers.extend_from_slice(&oracle::eye(&fit.lens_model.right_eye));
    numbers.extend_from_slice(&[
        f64::from(fit.candidate.x),
        f64::from(fit.candidate.y),
        f64::from(fit.candidate.pan),
        f64::from(fit.candidate.tilt),
        f64::from(fit.feature_count),
        fit.detection_ratio,
        fit.score,
        fit.error16,
        f64::from(u8::from(fit.passed_gate)),
        fit.before_degrees,
        fit.after_degrees,
    ]);
    numbers
}

fn synthetic_search_pairs(factory: &FactoryLensModel) -> Vec<ParallaxPair> {
    let expected = factory_eye_rotation::to_contract_angles(&factory_eye_rotation::from_camera_angles(1.10, -0.25, 0.0));
    let changed = FactoryLensModel {
        right_eye: FactoryEyeModel {
            center_x_pixels: factory.right_eye.center_x_pixels + 16.0,
            center_y_pixels: factory.right_eye.center_y_pixels - 38.0,
            yaw_degrees: expected.yaw_degrees,
            pitch_degrees: expected.pitch_degrees,
            roll_degrees: expected.roll_degrees,
            ..factory.right_eye
        },
        ..factory.clone()
    };
    let mut pairs = Vec::new();
    for y in -4..=4_i32 {
        for x in -4..=4_i32 {
            let depth = 0.5 + f64::from(x + 4 + (y + 4) % 3) * 0.4;
            pairs.push(sample(
                &changed,
                ViewDirection::new(f64::from(x) * depth / 7.0, f64::from(y) * depth / 8.0, depth),
                (x + y) & 1,
            ));
        }
    }

    pairs
}

fn hex_text(hex: &str) -> String {
    let bytes: Vec<u8> = (0..hex.len() / 2).map(|index| u8::from_str_radix(&hex[2 * index..2 * index + 2], 16).unwrap()).collect();
    String::from_utf8(bytes).unwrap()
}

#[test]
fn seeded_singles_and_number_texts_are_those_of_dotnet() {
    const NAME: &str = "seeded_singles_and_number_texts_are_those_of_dotnet";
    let Some(folder) = oracle::folder(NAME, "small.txt") else {
        return;
    };
    let text = String::from_utf8(oracle::read(&folder, "small.txt")).unwrap();
    let mut checked = 0;
    for line in text.lines() {
        let parts: Vec<&str> = line.split(' ').collect();
        match parts[0] {
            "single" => {
                let mut random = DotNetRandom::new(parts[1].parse().unwrap());
                for expected in &parts[2..] {
                    assert_eq!(*expected, format!("{:08x}", next_single(&mut random).to_bits()), "{line}");
                    checked += 1;
                }
            }
            "double" => {
                let sample = hex_text(parts[1]);
                let actual = try_parse_double(&sample);
                match parts[2] {
                    "none" => assert_eq!(None, actual, "{sample:?}"),
                    bits => {
                        let expected = f64::from_bits(u64::from_str_radix(bits, 16).unwrap());
                        let actual = actual.unwrap_or_else(|| panic!("{sample:?} parses in .NET"));
                        assert!(expected.to_bits() == actual.to_bits() || (expected.is_nan() && actual.is_nan()), "{sample:?}");
                    }
                }

                checked += 1;
            }
            "int" => {
                let sample = hex_text(parts[1]);
                let expected = if parts[2] == "none" { None } else { Some(parts[2].parse::<i32>().unwrap()) };
                assert_eq!(expected, try_parse_i32(&sample), "{sample:?}");
                checked += 1;
            }
            _ => {}
        }
    }

    println!("{NAME}: {checked} values compared with .NET, 0 different");
    assert!(checked > 60);
}

#[test]
fn linear_luma_is_that_of_the_csharp_engine() {
    const NAME: &str = "linear_luma_is_that_of_the_csharp_engine";
    let Some(folder) = oracle::folder(NAME, "linear_luma.bin") else {
        return;
    };
    let actual: Vec<f32> = (0..32 * 32 * 32)
        .map(|index: i32| parallax_descriptor::linear_luma((index & 31) * 255 / 31, ((index >> 5) & 31) * 255 / 31, (index >> 10) * 255 / 31))
        .collect();
    let mut comparison = Comparison::default();
    comparison.f32s("linear_luma", &oracle::read_f32(&folder, "linear_luma.bin"), &actual);
    comparison.finish(NAME);
}

#[test]
fn the_synthetic_search_is_that_of_the_csharp_engine() {
    const NAME: &str = "the_synthetic_search_is_that_of_the_csharp_engine";
    let Some(folder) = oracle::folder(NAME, "search_synthetic_fit.bin") else {
        return;
    };
    let factory = design_52mm();
    let mut comparison = Comparison::default();
    comparison.f64s("model", &oracle::read_f64(&folder, "model_design52.bin"), &oracle::model(&factory));
    let pairs = synthetic_search_pairs(&factory);
    let features = ParallaxFeatures { pairs: pairs.clone(), cell_count: 190 };
    comparison.f64s("pairs", &oracle::read_f64(&folder, "search_synthetic_pairs.bin"), &pair_numbers(&features));
    let token = CancellationToken::none();
    let fit = parallax_search::estimate(&factory, &pairs, 190, true, &token).unwrap();
    comparison.f64s("fit", &oracle::read_f64(&folder, "search_synthetic_fit.bin"), &fit_numbers(fit.as_ref()));
    let recorded = FactoryLensModel { is_eos_r5c: true, source: CalibrationSource::ClipMetadata, ..factory.clone() };
    let serial = parallax_search::estimate(&recorded, &pairs, 190, true, &token).unwrap();
    comparison.f64s("serial fit", &oracle::read_f64(&folder, "search_synthetic_fit_serial.bin"), &fit_numbers(serial.as_ref()));

    // Reprojection errors of every pair for a few adjustments.
    let reprojection = ParallaxReprojection::new(&factory);
    let prepared = reprojection.prepare(&pairs);
    let mut errors = Vec::new();
    for (shift_x, shift_y, pan, tilt) in
        [(0.0, 0.0, 0.0, 0.0), (16.0, -38.0, 1.1, -0.25), (-3.5, 7.25, -0.4, 0.3), (120.0, 90.0, 3.9, -3.9)]
    {
        let rotation = factory_eye_rotation::from_camera_angles(pan, tilt, 0.1);
        let adjustment = EyeAdjustment::new(shift_x, shift_y, rotation, rotation.inverse());
        for pair in &prepared {
            errors.push(pair.left_ray.right);
            errors.push(pair.left_ray.up);
            errors.push(pair.left_ray.forward);
            errors.push(reprojection.error_squared(pair, &adjustment, false));
            errors.push(reprojection.error_squared(pair, &adjustment, true));
            errors.push(reprojection.epipolar_error_degrees(pair, &adjustment));
        }
    }

    comparison.f64s("reprojection", &oracle::read_f64(&folder, "reprojection_synthetic.bin"), &errors);
    comparison.finish(NAME);
}

#[test]
fn the_synthetic_fit_is_that_of_the_csharp_engine() {
    const NAME: &str = "the_synthetic_fit_is_that_of_the_csharp_engine";
    let Some(folder) = oracle::folder(NAME, "fit_synthetic.bin") else {
        return;
    };
    let scaled = design_52mm().scale_to(2048, 1080).unwrap();
    let known = FactoryLensModel {
        right_eye: FactoryEyeModel {
            center_x_pixels: scaled.right_eye.center_x_pixels + 7.0,
            center_y_pixels: scaled.right_eye.center_y_pixels - 5.0,
            yaw_degrees: -1.5,
            pitch_degrees: -0.6,
            ..scaled.right_eye
        },
        ..scaled.clone()
    };
    let mut points: Vec<ParallaxObservation> = Vec::new();
    let mut numbers = Vec::new();
    for row in -4..=4_i32 {
        let beta = angles::to_radians(f64::from(row * 12));
        for column in -4..=4_i32 {
            let alpha = angles::to_radians(f64::from(column * 13 - (row & 3)));
            let rig = ViewDirection::new(cmath::sin(alpha), cmath::cos(alpha) * cmath::sin(beta), cmath::cos(alpha) * cmath::cos(beta));
            let observed = known.project_to_source(ViewerEye::Right, rig.longitude_degrees(), rig.latitude_degrees());
            let point = ParallaxObservation::new(observed, f64::from(row * 12), 0.7 + 0.01 * f64::from(column + 4));
            numbers.push(observed.x_pixels);
            numbers.push(observed.y_pixels);
            numbers.push(parallax_fit::residual(&scaled, &point));
            points.push(point);
        }
    }

    match parallax_fit::estimate(&scaled, &points, &CancellationToken::none()).unwrap() {
        None => numbers.push(0.0),
        Some(fitted) => {
            numbers.push(1.0);
            numbers.extend_from_slice(&oracle::eye(&fitted.right_eye));
        }
    }

    let mut comparison = Comparison::default();
    comparison.f64s("fit", &oracle::read_f64(&folder, "fit_synthetic.bin"), &numbers);
    comparison.finish(NAME);
}

#[test]
fn the_synthetic_feature_grids_are_those_of_the_csharp_engine() {
    const NAME: &str = "the_synthetic_feature_grids_are_those_of_the_csharp_engine";
    let Some(folder) = oracle::folder(NAME, "grid_scaled_pairs.bin") else {
        return;
    };
    let factory = design_52mm();
    let token = CancellationToken::none();
    let mut comparison = Comparison::default();
    {
        const WIDTH: usize = 1024;
        const HEIGHT: usize = 540;
        const HALF: usize = WIDTH / 2;
        let mut image = vec![0_f32; WIDTH * HEIGHT];
        let mut random = DotNetRandom::new(287);
        for y in 0..HEIGHT - 2 {
            for x in 11..HALF {
                let value = next_single(&mut random);
                image[y * WIDTH + HALF + x] = value;
                image[(y + 2) * WIDTH + x - 11] = value;
            }
        }

        let features = parallax_feature_grid::r#match(&image, WIDTH as i32, HEIGHT as i32, &factory, &token, 0).unwrap();
        comparison.f64s("scaled grid", &oracle::read_f64(&folder, "grid_scaled_pairs.bin"), &pair_numbers(&features));
    }

    {
        const WIDTH: usize = 1024;
        const HEIGHT: usize = 832;
        const HALF: usize = WIDTH / 2;
        let mut random = DotNetRandom::new(534);
        let mut image = vec![0_f32; WIDTH * HEIGHT];
        for y in 0..HEIGHT {
            for x in 0..HALF {
                let luma = next_single(&mut random);
                image[y * WIDTH + x] = luma;
                image[y * WIDTH + HALF + x] = luma;
            }
        }

        let lens = FactoryLensModel { frame_width_pixels: WIDTH as i32, frame_height_pixels: HEIGHT as i32, ..factory.clone() };
        let features = parallax_feature_grid::r#match(&image, WIDTH as i32, HEIGHT as i32, &lens, &token, 0).unwrap();
        comparison.f64s("native grid", &oracle::read_f64(&folder, "grid_native_pairs.bin"), &pair_numbers(&features));
    }

    comparison.finish(NAME);
}

/// `ValueTuple.ToString` and `Nullable.ToString` as the oracle prints them.
fn pair_text(first: Option<String>, second: Option<String>) -> String {
    format!("({}, {})", first.unwrap_or_default(), second.unwrap_or_default())
}

fn bool_text(value: bool) -> String {
    if value { "True" } else { "False" }.to_owned()
}

fn bits(values: &[f64]) -> String {
    values.iter().map(|value| format!("{:016x}", value.to_bits())).collect::<Vec<_>>().join(",")
}

#[test]
fn the_recorded_clip_information_files_read_as_in_the_csharp_engine() {
    const NAME: &str = "the_recorded_clip_information_files_read_as_in_the_csharp_engine";
    let Some(cases) = crate::support::test_support::file("DOUBLEFISH_TEST_SIDECAR_CASES") else {
        println!("{NAME} skipped: set DOUBLEFISH_TEST_SIDECAR_CASES to the captured sidecar expectations.");
        return;
    };
    let media = cases.parent().unwrap();
    let text = std::fs::read_to_string(&cases).expect("read sidecar cases");
    let (rolls, records) = text.split_once('\n').expect("expected lens roll angles and sidecar records");
    let [left, right]: [f64; 2] = serde_json::from_str(rolls).expect("the fixture header contains two lens roll angles");
    let factory = design_52mm();
    let recorded = FactoryLensModel {
        source: CalibrationSource::ClipMetadata,
        left_eye: FactoryEyeModel { roll_degrees: left, ..factory.left_eye },
        right_eye: FactoryEyeModel { roll_degrees: right, ..factory.right_eye },
        ..factory.clone()
    };
    let mut compared = 0;
    let mut with_parallax = 0;
    for line in records.lines() {
        let (name, expected) = line.split_once('|').expect("expected sidecar case and reference fields");
        let source = media.join(name);
        assert!(Path::new(&format!("{}.XML", source.display())).is_file(), "missing XML file for case {}", compared + 1);

        let configuration = eos_vr_clip_sidecar::read_configuration(&source.to_string_lossy());
        let configuration = configuration.as_ref();
        let masks = eos_vr_clip_sidecar::read_lens_masks(configuration);
        let horizon = eos_vr_clip_sidecar::read_automatic_horizon(configuration);
        let manual = eos_vr_clip_sidecar::read_manual_horizon(configuration);
        let layout = eos_vr_clip_sidecar::read_video_layout(configuration);
        let strength = eos_vr_clip_sidecar::read_stabilization_strength(configuration);
        let saved = parallax_sidecar::read_saved_from(configuration, &recorded);
        with_parallax += usize::from(saved.is_some());
        let actual = [
            if configuration.is_some() { "configuration" } else { "none" }.to_owned(),
            pair_text(masks.0.map(|mask| format!("{mask:?}")), masks.1.map(|mask| format!("{mask:?}"))),
            pair_text(horizon.0.map(bool_text), horizon.1.map(bool_text)),
            manual.map_or("none".to_owned(), |rotation| {
                bits(&[rotation.yaw_degrees, rotation.pitch_degrees, rotation.roll_degrees])
            }),
            pair_text(layout.0.map(|layout| format!("{layout:?}")), layout.1.map(|crop| format!("{crop:?}"))),
            strength.map_or("none".to_owned(), |strength| format!("{strength:?}")),
            saved.map_or("none".to_owned(), |saved| {
                format!(
                    "{} {} {} {} {}",
                    bool_text(saved.enabled),
                    saved.result_code,
                    saved.source_frame.map_or("none".to_owned(), |frame| frame.to_string()),
                    bits(&oracle::eye(&saved.lens_model.left_eye)),
                    bits(&oracle::eye(&saved.lens_model.right_eye))
                )
            }),
        ]
        .join("|");
        assert!(expected == actual, "sidecar case {} differs from its reference", compared + 1);
        compared += 1;
    }

    println!("{NAME}: {compared} files compared with the C#, {with_parallax} with a saved parallax result, 0 different");
    assert!(compared > 0, "the configured sidecar manifest has no cases");
}

#[test]
fn still_native_matching_and_search_are_those_of_the_csharp_engine() {
    const NAME: &str = "still_native_matching_and_search_are_those_of_the_csharp_engine";
    let Some((folder, luma, width, height, model)) = oracle::still(NAME) else {
        return;
    };
    let token = CancellationToken::none();
    let mut comparison = Comparison::default();
    let native = parallax_feature_grid::r#match(&luma, width, height, &model, &token, 0).unwrap();
    comparison.f64s("native pairs", &oracle::read_f64(&folder, "still_native_pairs.bin"), &pair_numbers(&native));
    let fit = parallax_search::estimate(&model, &native.pairs, native.cell_count, true, &token).unwrap();
    comparison.f64s("native fit", &oracle::read_f64(&folder, "still_native_fit.bin"), &fit_numbers(fit.as_ref()));
    println!("{NAME}: {} pairs in {} cells", native.pairs.len(), native.cell_count);
    assert!(native.pairs.len() > 1000 && fit.is_some());
    comparison.finish(NAME);
}

#[test]
fn still_scaled_matching_and_search_are_those_of_the_csharp_engine() {
    const NAME: &str = "still_scaled_matching_and_search_are_those_of_the_csharp_engine";
    let Some((folder, luma, width, height, model)) = oracle::still(NAME) else {
        return;
    };
    let token = CancellationToken::none();
    let half_width = width / 2;
    let half_height = height / 2;
    let mut reduced = vec![0_f32; (half_width * half_height) as usize];
    for y in 0..half_height {
        for x in 0..half_width {
            let index = (2 * y * width + 2 * x) as usize;
            let stride = width as usize;
            reduced[(y * half_width + x) as usize] =
                (luma[index] + luma[index + 1] + luma[index + stride] + luma[index + stride + 1]) * 0.25;
        }
    }

    let mut comparison = Comparison::default();
    let scaled = parallax_feature_grid::r#match(&reduced, half_width, half_height, &model, &token, 0).unwrap();
    comparison.f64s("scaled pairs", &oracle::read_f64(&folder, "still_scaled_pairs.bin"), &pair_numbers(&scaled));
    let fit = parallax_search::estimate(&model, &scaled.pairs, scaled.cell_count, true, &token).unwrap();
    comparison.f64s("scaled fit", &oracle::read_f64(&folder, "still_scaled_fit.bin"), &fit_numbers(fit.as_ref()));
    println!("{NAME}: {} pairs in {} cells", scaled.pairs.len(), scaled.cell_count);
    assert!(scaled.pairs.len() > 100 && fit.is_some());
    comparison.finish(NAME);
}
