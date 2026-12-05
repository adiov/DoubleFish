//! Port of tests/DoubleFish.Core.Tests/FFmpeg/PreciseBenchmarkTests.cs.
//!
//! The speed measurement of precise projection through the public entry points. It takes a few
//! minutes and more than a gigabyte of memory and proves nothing about correctness, so it only
//! runs on request: set `DOUBLEFISH_PRECISE_BENCHMARK=1` and run this file alone (the C#
//! `PreciseBenchmarkFactAttribute`).
//!
//! Measures (1) preview frames from the calibrated sample selected with DOUBLEFISH_SAMPLE_CLIP,
//! and (2) an export of a synthetic 8192 x 4320 clip to 8192 x 4096 with the built-in RF 5.2mm
//! design, for its speed and its peak memory. The figures are printed and optionally
//! written to the directory selected with DOUBLEFISH_TEST_BENCHMARK_DIR when set.

use std::time::Instant;

use crate::api::{ConversionSettings, LensMaskMode, ProjectionMode, Rotation};
use crate::calibration::{calibrated_settings, clip_calibration};
use crate::ffmpeg::tests::ffmpeg_test_support;
use crate::ffmpeg::{media_probe, preview_renderer};
use crate::{CancellationToken, TimeSpan};

const SWITCH_VARIABLE: &str = "DOUBLEFISH_PRECISE_BENCHMARK";

/// The C# `[PreciseBenchmarkFact]` skip: true (after printing the reason) unless the benchmark was asked for.
fn skip_because_the_benchmark_was_not_asked_for(test_name: &str) -> bool {
    if std::env::var(SWITCH_VARIABLE).ok().as_deref() != Some("1") {
        println!("{test_name} skipped: on request only: set {SWITCH_VARIABLE}=1.");
        return true;
    }

    ffmpeg_test_support::skip_because_ffmpeg_is_missing(test_name)
}

fn save_report(name: &str, report: &str) {
    if let Some(dir) = std::env::var_os("DOUBLEFISH_TEST_BENCHMARK_DIR").filter(|dir| !dir.is_empty()) {
        let folder = std::path::Path::new(&dir);
        std::fs::create_dir_all(folder).expect("create benchmark output directory");
        std::fs::write(folder.join(name), report).expect("write benchmark report");
    }
}

fn median(values: &[f64]) -> f64 {
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    sorted[sorted.len() / 2]
}

#[test]
fn measure_preview_frames() {
    if skip_because_the_benchmark_was_not_asked_for("measure_preview_frames") {
        return;
    }

    let mut report = String::new();
    let mut line = |text: String| {
        println!("{text}");
        report.push_str(&text);
        report.push('\n');
    };

    let Some(clip) = crate::support::test_support::file_text("DOUBLEFISH_SAMPLE_CLIP") else {
        line("Set DOUBLEFISH_SAMPLE_CLIP to measure a preview clip.".into());
        return;
    };

    let token = CancellationToken::none();
    let source = media_probe::probe(&clip, &token).unwrap();
    let calibration = clip_calibration::read(&clip, &source, &token).unwrap();
    let precise = ConversionSettings {
        lens_mask: LensMaskMode::Feathered,
        ..calibrated_settings::create(&source, calibration.model.as_ref().unwrap(), ProjectionMode::Precise).unwrap()
    };
    let fast = ConversionSettings { projection: ProjectionMode::Fast, ..precise.clone() };
    let time = |settings: &ConversionSettings, time: TimeSpan, width: i32| -> f64 {
        let watch = Instant::now();
        preview_renderer::render_frame(&source, settings, time, width, &token).unwrap();
        watch.elapsed().as_secs_f64() * 1000.0
    };

    line(format!(
        "Sample preview frames ({} x {}), milliseconds per call, times at 2 s + n x 0.5 s:",
        source.width, source.height
    ));
    for width in [1920, 4096] {
        // A new horizon each time stands for a slider being dragged: the maps cannot be reused.
        let mut dragged = Vec::new();
        for step in 0..6 {
            let moved = ConversionSettings {
                horizon: Rotation::new(0.0, 0.0, 0.1 * f64::from(step + 1) * (f64::from(width) / 1000.0)),
                ..precise.clone()
            };
            dragged.push(time(&moved, TimeSpan::from_seconds(2.0), width));
        }

        // The same settings at other times: the maps are reused.
        let mut scrubbed = Vec::new();
        let mut fast_scrubbed = Vec::new();
        for step in 0..6 {
            let frame_time = TimeSpan::from_seconds(2.0 + (0.5 * f64::from(step)));
            scrubbed.push(time(&precise, frame_time, width));
            fast_scrubbed.push(time(&fast, frame_time, width));
        }

        line(format!(
            "  {width} px wide: precise, new geometry each call (slider drag): median {:.0} ms; precise, same geometry (maps reused; first call builds them): first {:.0} ms, median of the rest {:.0} ms; fast: median {:.0} ms",
            median(&dragged),
            scrubbed[0],
            median(&scrubbed[1..]),
            median(&fast_scrubbed)
        ));
    }

    save_report("benchmark-preview.txt", &report);
}

/// `Process.GetCurrentProcess().PeakWorkingSet64`, or `None` where the system is not asked.
#[cfg(windows)]
fn peak_working_set_bytes() -> Option<u64> {
    #[repr(C)]
    struct ProcessMemoryCounters {
        cb: u32,
        page_fault_count: u32,
        peak_working_set_size: usize,
        working_set_size: usize,
        quota_peak_paged_pool_usage: usize,
        quota_paged_pool_usage: usize,
        quota_peak_non_paged_pool_usage: usize,
        quota_non_paged_pool_usage: usize,
        pagefile_usage: usize,
        peak_pagefile_usage: usize,
    }

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentProcess() -> *mut std::ffi::c_void;
        fn K32GetProcessMemoryInfo(process: *mut std::ffi::c_void, counters: *mut ProcessMemoryCounters, size: u32) -> i32;
    }

    let size = std::mem::size_of::<ProcessMemoryCounters>() as u32;
    // SAFETY: an all-zero value is a valid `ProcessMemoryCounters`.
    let mut counters: ProcessMemoryCounters = unsafe { std::mem::zeroed() };
    counters.cb = size;
    // SAFETY: the pointer is to a live value of the size that is passed, and the pseudo handle of
    // the current process needs no closing.
    let succeeded = unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut counters, size) } != 0;
    succeeded.then_some(counters.peak_working_set_size as u64)
}

#[cfg(not(windows))]
fn peak_working_set_bytes() -> Option<u64> {
    None
}

#[test]
fn measure_an_eight_k_export() {
    use crate::api::{AudioMode, EncoderOptions, EncoderSpeed, ExportRequest, VideoCodec};
    use crate::calibration::factory_lens_defaults;
    use crate::ffmpeg::exporter;
    use crate::support::test_support::ScratchFolder;

    if skip_because_the_benchmark_was_not_asked_for("measure_an_eight_k_export") {
        return;
    }

    let mut report = String::new();
    let mut line = |text: String| {
        println!("{text}");
        report.push_str(&text);
        report.push('\n');
    };

    const WIDTH: i32 = 8192;
    const HEIGHT: i32 = 4320;
    const FRAMES: i32 = 60;
    // The C# works in a folder of its own under the temporary folder and deletes it at the end.
    let folder = ScratchFolder::new("MeasureAnEightKExport");
    {
        let clip = folder.path_text_of("synthetic 8k.mp4");
        let output_path = folder.path_text_of("out.mp4");
        let nvenc = ffmpeg_test_support::is_nvenc_usable();
        let source_encoder: &[&str] = if nvenc {
            &["-c:v", "hevc_nvenc", "-preset", "p1"]
        } else {
            &["-c:v", "libx265", "-preset", "ultrafast", "-x265-params", "log-level=error"]
        };
        let input = format!("testsrc2=size={WIDTH}x{HEIGHT}:rate=60000/1001,format=yuv420p10le");
        let frames = FRAMES.to_string();
        let mut arguments = vec!["-hide_banner", "-loglevel", "error", "-nostdin", "-y", "-f", "lavfi", "-i", &input, "-frames:v", &frames];
        arguments.extend_from_slice(source_encoder);
        arguments.push(&clip);
        ffmpeg_test_support::run_ffmpeg(&arguments);

        let token = CancellationToken::none();
        let source = media_probe::probe(&clip, &token).unwrap();
        let model = factory_lens_defaults::create_model(factory_lens_defaults::rf_52mm_dual_fisheye(), WIDTH, HEIGHT, None, None).unwrap();
        let settings = ConversionSettings {
            output_eye_size_pixels: 4096,
            lens_mask: LensMaskMode::Feathered,
            ..calibrated_settings::create(&source, &model, ProjectionMode::Precise).unwrap()
        };
        let encoder = EncoderOptions {
            codec: if nvenc { VideoCodec::H265Nvenc } else { VideoCodec::H265 },
            bit_depth: 10,
            speed: EncoderSpeed::Fast,
            audio: AudioMode::None,
            ..EncoderOptions::default()
        };

        let peak_before = peak_working_set_bytes();
        let result = exporter::run(&ExportRequest::new(&clip, &output_path, settings, encoder.clone()), None, &token).unwrap();
        let peak_after = peak_working_set_bytes();

        const MEGABYTE: f64 = 1024.0 * 1024.0;
        line(format!(
            "Export of a synthetic {WIDTH} x {HEIGHT} clip ({}, {FRAMES} frames) to 8192 x 4096 with the RF 5.2mm design, feathered mask, {:?}:",
            source.pixel_format, encoder.codec
        ));
        let seconds = result.elapsed.total_seconds();
        line(format!(
            "  {} frames in {seconds:.1} s = {:.1} frames per second (map building included)",
            result.frames_written,
            result.frames_written as f64 / seconds
        ));
        match (peak_before, peak_after) {
            (Some(before), Some(after)) => line(format!(
                "  peak working set of this process: {:.0} MB (it was {:.0} MB before the export; the two FFmpeg processes are not included)",
                after as f64 / MEGABYTE,
                before as f64 / MEGABYTE
            )),
            _ => line("  peak working set of this process: not measured on this system".to_string()),
        }
    }

    save_report("benchmark-8k-export.txt", &report);
}
