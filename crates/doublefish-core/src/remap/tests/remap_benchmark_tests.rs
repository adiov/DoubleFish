//! Port of tests/DoubleFish.Core.Tests/Remap/RemapBenchmarkTests.cs.
//!
//! Speed of the remap engine at realistic sizes. Not a correctness test, so it runs only on
//! request: set `DOUBLEFISH_REMAP_BENCHMARK=1` (and use `--release -- --nocapture`).

use std::sync::Arc;
use std::time::Instant;

use super::remap_test_support::{design_52mm, noise_frame, per_unit_39mm};
use crate::api::{FactoryLensModel, ViewerEye};
use crate::remap::frame_resampler::FrameResampler;
use crate::remap::plane_black_levels::PlaneBlackLevels;
use crate::remap::remap_eye_request::RemapEyeRequest;
use crate::remap::remap_map_builder;
use crate::remap::remap_mask::RemapMaskMode;
use crate::remap::remap_plan::RemapPlan;
use crate::CancellationToken;

const SWITCH_VARIABLE: &str = "DOUBLEFISH_REMAP_BENCHMARK";
const PLANES: usize = 3;

#[test]
fn measure_build_and_resample_speed() {
    if std::env::var(SWITCH_VARIABLE).as_deref() != Ok("1") {
        println!("measure_build_and_resample_speed skipped: on request only, set {SWITCH_VARIABLE}=1.");
        return;
    }

    println!("Processor threads: {}", std::thread::available_parallelism().map_or(1, usize::from));
    measure("RF-S 3.9mm, 3840 x 2160 -> 4096 x 2048", per_unit_39mm(), 2048, false);
    measure("RF 5.2mm, 8192 x 4320 -> 8192 x 4096", design_52mm(), 4096, true);
}

fn measure(label: &str, model: FactoryLensModel, eye_size: i32, hide_neighbour: bool) {
    let requests: Vec<RemapEyeRequest> = [ViewerEye::Left, ViewerEye::Right]
        .into_iter()
        .map(|eye| RemapEyeRequest {
            mask_mode: RemapMaskMode::Feathered,
            hide_neighbour_lens: hide_neighbour,
            ..RemapEyeRequest::new(model.clone(), eye, eye_size)
        })
        .collect();

    println!("{label}");

    // Map build: both eyes, on all threads and on one.
    let mut plans: Vec<Arc<RemapPlan>> = Vec::new();
    for threads in [0, 1] {
        let build_timer = Instant::now();
        plans = requests
            .iter()
            .map(|request| Arc::new(remap_map_builder::build(request, threads, &CancellationToken::none()).unwrap()))
            .collect();
        println!("  map build, both eyes, {}: {:.0} ms", thread_label(threads), build_timer.elapsed().as_secs_f64() * 1000.0);
    }

    let map_bytes: i64 = plans.iter().map(|plan| plan.memory_bytes()).sum();
    let full_square_bytes = 2 * i64::from(eye_size) * i64::from(eye_size) * 8;
    println!(
        "  map memory, both eyes: {:.1} MB ({:.0} % of the {:.0} MB a full square would take)",
        map_bytes as f64 / 1e6,
        100.0 * map_bytes as f64 / full_square_bytes as f64,
        full_square_bytes as f64 / 1e6
    );

    let source = noise_frame(model.frame_width_pixels as usize, model.frame_height_pixels as usize, PLANES, 11);
    for threads in [0, 1] {
        let resampler = FrameResampler::new(&plans, PlaneBlackLevels::yuv_full_range(), threads, None).unwrap();
        let mut output_frame = vec![0_u8; resampler.output_frame_bytes()];

        // Warm-up: brings the buffers into memory.
        for _ in 0..3 {
            resampler.resample(&source, &mut output_frame).unwrap();
        }

        let mut frames = 0;
        let mut best_milliseconds = f64::MAX;
        let total = Instant::now();
        while total.elapsed().as_secs_f64() < 3.0 || frames < 5 {
            let one = Instant::now();
            resampler.resample(&source, &mut output_frame).unwrap();
            best_milliseconds = best_milliseconds.min(one.elapsed().as_secs_f64() * 1000.0);
            frames += 1;
        }

        let seconds = total.elapsed().as_secs_f64();
        let megapixels = f64::from(resampler.output_width_pixels()) * f64::from(resampler.output_height_pixels()) / 1e6;
        println!(
            "  resample, {PLANES} planes, {}: {:.1} frames/s on average ({:.1} ms per frame, best {best_milliseconds:.1} ms), {:.0} output megapixels/s",
            thread_label(threads),
            f64::from(frames) / seconds,
            seconds * 1000.0 / f64::from(frames),
            megapixels * f64::from(frames) / seconds
        );
    }
}

fn thread_label(threads: i32) -> String {
    match threads {
        i32::MIN..=0 => "all threads".to_string(),
        1 => "1 thread".to_string(),
        _ => format!("{threads} threads"),
    }
}
