//! Not a port of a C# test file: written for the port. The device projectors of the cargo feature
//! `gpu` (`remap::gpu_projectors`, connected in `precise_export`) against the processor road of this
//! engine on a real picture: every word of every projected frame has to be the same.
//!
//! The picture is frame 0 of a real Cinema RAW Light clip, developed once on the processor at its
//! full size (8192 x 4320), with the lens model, the settings and the remap maps the export uses.
//! Every test prints what it compared: words (or bytes) compared, differing, largest difference;
//! the kernel tests also print the milliseconds per frame of both roads (see `timed`).
//!
//! They run only when `DOUBLEFISH_TEST_R5C_CLIP` names a local EOS R5 C RF5.2mm Cinema RAW Light
//! clip and a device opens (the exports also need FFmpeg, and those of the encoder sink the NVIDIA
//! encoder); otherwise each prints a note and returns. The tests run one at a time: each holds
//! several frames of 200 MB in system and in device memory.

use std::process::{Command, Stdio};
use std::sync::{Arc, OnceLock};
use std::time::Instant;

use super::cinema_raw_export_tests::repository_model_path;
use crate::api::{
    AudioMode, ColorTransform, ConversionSettings, EncoderOptions, EncoderRoad, EncoderSpeed, ExportRequest, ExportResult, FactoryLensModel, LensMaskMode,
    MediaInfo, ProjectionMode, RawColorSpace, RawDevelopmentSettings, RawGamma, Rotation, StabilizationPath, TrimRange, VideoCodec,
};
use crate::calibration::{calibrated_settings, clip_calibration};
use crate::color::raw_color_tables;
use crate::ffmpeg::cinema_raw_development_session::{self, CinemaRawDevelopmentSession};
use crate::ffmpeg::precise_export::test_state::DevelopOnTheProcessor;
use crate::ffmpeg::precise_frame_format::PreciseFrameFormat;
use crate::ffmpeg::precise_nvenc_export::{self, test_state::RecordSubmittedFrames};
use crate::ffmpeg::precise_stabilized_remap::PreciseStabilizedRemap;
use crate::ffmpeg::tests::ffmpeg_test_support::{skip_because_ffmpeg_is_missing, tools};
use crate::ffmpeg::{exporter, media_probe, precise_export, precise_preview};
use crate::gpu::{self, ProcessorScope};
use crate::remap::tests::gpu_projector_tests::{pack_rgb16, skip_because_there_is_no_device, Difference};
use crate::remap::{precise_remap_requests, remap_map_builder, yuv_code, FrameResampler, Packing444, RemapEyeRequest, Rgb16DpxResampler};
use crate::sink::tests::sink_test_support;
use crate::support::test_support::ScratchFolder;
use crate::{CancellationToken, TimeSpan};

const CLIP_VARIABLE: &str = "DOUBLEFISH_TEST_R5C_CLIP";

/// The size of the export that asks for a device projector.
const EXPORT_EYE: i32 = 4096;

/// The colour model of the repository for as long as it lives (see `cinema_raw_oracle_tests`).
struct RepositoryModel {
    // Dropped in this order: the choice is put back before the lock is let go.
    _saved: raw_color_tables::test_state::SavedChoice,
    _state: std::sync::RwLockWriteGuard<'static, ()>,
}

impl RepositoryModel {
    fn choose() -> RepositoryModel {
        let state = raw_color_tables::test_state::exclusive();
        let saved = raw_color_tables::test_state::SavedChoice::save();
        if let Some(model) = repository_model_path() {
            raw_color_tables::set_explicit_colour_model_path(Some(&model)).unwrap();
        }

        RepositoryModel { _saved: saved, _state: state }
    }
}

fn clip_path() -> Option<String> {
    crate::support::test_support::file_text(CLIP_VARIABLE)
}

/// The clip and its first frame, developed on the processor as the export develops it: G, B, R
/// planes of 16-bit samples at the clip's size.
struct RealFrame {
    clip: String,
    source: MediaInfo,
    lens: FactoryLensModel,
    frame: Vec<u8>,
}

fn real_frame(test_name: &str) -> Option<&'static RealFrame> {
    static FRAME: OnceLock<Option<RealFrame>> = OnceLock::new();
    if skip_because_there_is_no_device(test_name) {
        return None;
    }

    let frame = FRAME.get_or_init(|| {
        let clip = clip_path()?;
        let _model = RepositoryModel::choose();
        let _processor = ProcessorScope::new(true);
        let none = CancellationToken::none();
        let source = media_probe::probe(&clip, &none).unwrap();
        let lens = clip_calibration::read(&clip, &source, &none).unwrap().model.unwrap();
        let settings = ConversionSettings {
            raw_development: Some(RawDevelopmentSettings::default()),
            ..calibrated_settings::create(&source, &lens, ProjectionMode::Precise).unwrap()
        };
        let development = precise_export::get_raw_export_settings(&source, &settings);
        let started = Instant::now();
        let mut raw = CinemaRawDevelopmentSession::new(
            &source,
            &development,
            &settings.color,
            source.width,
            source.height,
            false,
            Some(&lens),
            None,
            true,
        )
        .unwrap();
        raw.use_rendering_calibration = true;
        let mut frame = cinema_raw_development_session::allocate_frame(source.width, source.height).unwrap();
        raw.read_planar_frame(0, &mut frame, &none).unwrap();
        assert_eq!(0, raw.device_developed_frames(), "the frame of these tests is developed on the processor");
        println!(
            "the frame of the projection tests: {} x {}, frame 0 of {clip}, developed on the processor in {:.0} ms; the device is {}",
            source.width,
            source.height,
            started.elapsed().as_secs_f64() * 1000.0,
            gpu::device_description().unwrap_or_default()
        );
        Some(RealFrame { clip, source, lens, frame })
    });
    if frame.is_none() {
        println!("{test_name} skipped: {CLIP_VARIABLE} names no clip.");
    }

    frame.as_ref()
}

impl RealFrame {
    fn settings(&self, eye_size: i32, lens_mask: Option<LensMaskMode>) -> ConversionSettings {
        let settings = calibrated_settings::create(&self.source, &self.lens, ProjectionMode::Precise).unwrap();
        ConversionSettings {
            output_eye_size_pixels: eye_size,
            raw_development: Some(RawDevelopmentSettings::default()),
            lens_mask: lens_mask.unwrap_or(settings.lens_mask),
            ..settings
        }
    }

    /// `precise_export::create_resampler` for a picture that is not a Theater picture.
    fn resampler(&self, settings: &ConversionSettings, stabilization: Option<Rotation>, mask_stabilization: Option<Rotation>) -> FrameResampler {
        let none = CancellationToken::none();
        let plans = precise_remap_requests::build_plans(
            settings,
            settings.output_eye_size_pixels,
            self.source.width,
            self.source.height,
            |request: &RemapEyeRequest| Ok(Arc::new(remap_map_builder::build(request, 0, &none)?)),
            stabilization,
            mask_stabilization,
            false,
        )
        .unwrap();
        FrameResampler::new(&plans, PreciseFrameFormat::Rgb.black_levels(), 0, None).unwrap()
    }

    fn pixel_count(&self) -> usize {
        (self.source.width * self.source.height) as usize
    }
}

/// Runs `work` `runs` times and returns the milliseconds of the fastest run. The machine is shared
/// with other builds and tests, so the fastest run says more than the mean.
fn timed(runs: usize, mut work: impl FnMut()) -> f64 {
    let mut fastest = f64::INFINITY;
    for _ in 0..runs {
        let started = Instant::now();
        work();
        fastest = fastest.min(started.elapsed().as_secs_f64() * 1000.0);
    }

    fastest
}

/// a. `FrameResampler::resample` against `GpuRgbProjector::try_project`: the export size from the
/// full frame (with the feathered mask, so that the map has every opacity), and a smaller size.
#[test]
fn gpu_rgb16_projection_gives_the_processors_words_on_a_real_frame() {
    let name = "gpu_rgb16_projection_gives_the_processors_words_on_a_real_frame";
    let Some(real) = real_frame(name) else {
        return;
    };

    let _one_at_a_time = sink_test_support::gpu();
    for (eye, mask) in [(EXPORT_EYE, Some(LensMaskMode::Feathered)), (EXPORT_EYE, None), (1024, None)] {
        let case = format!("{name}: {} x {eye} from {} x {}, mask {mask:?}", 2 * eye, real.source.width, real.source.height);
        let settings = real.settings(eye, mask);
        let resampler = real.resampler(&settings, None, None);
        let mut expected = vec![0_u8; resampler.output_frame_bytes()];
        let processor_ms = timed(2, || resampler.resample(&real.frame, &mut expected).unwrap());

        let started = Instant::now();
        let mut projector = resampler.try_create_gpu_projector(false, None, None).expect("a projector");
        let create_ms = started.elapsed().as_secs_f64() * 1000.0;
        let mut actual = vec![0xAA_u8; expected.len()];
        let first_ms = timed(1, || assert!(projector.try_project(&real.frame, &mut actual)));
        Difference::of_words(&case, &expected, &actual).assert_none(&case);

        // Again into a buffer with other content: nothing of the first frame is kept.
        actual.fill(0x55);
        let device_ms = timed(3, || assert!(projector.try_project(&real.frame, &mut actual)));
        assert!(expected == actual, "{case}: the second frame differs");
        assert_eq!(4, projector.projected_frames());
        println!(
            "{case}: processor {processor_ms:.0} ms per frame; device {device_ms:.0} ms per frame (upload, kernel and read-back), \
             first frame {first_ms:.0} ms, projector made in {create_ms:.0} ms (the map upload is in it)"
        );
    }
}

/// b. `resample` and `yuv_code::from_planar_rgb` (the matrix of `yuv_code::get_matrix`, as
/// `precise_nvenc_export::run` does), and `resample` and `yuv_code::from_planar_rgb_to_444(.., true)`
/// (the verified packing), against `GpuRgbProjector::try_project_yuv`.
#[test]
fn gpu_yuv_projection_gives_the_processors_codes_on_a_real_frame() {
    let name = "gpu_yuv_projection_gives_the_processors_codes_on_a_real_frame";
    let Some(real) = real_frame(name) else {
        return;
    };

    let _one_at_a_time = sink_test_support::gpu();
    let none = CancellationToken::none();
    let settings = real.settings(EXPORT_EYE, Some(LensMaskMode::Feathered));
    let resampler = real.resampler(&settings, None, None);
    let (width, height) = (resampler.output_width_pixels(), resampler.output_height_pixels());
    let mut rgb = vec![0_u8; resampler.output_frame_bytes()];
    resampler.resample(&real.frame, &mut rgb).unwrap();
    let mut expected = vec![0_u8; rgb.len()];
    let mut actual = vec![0_u8; rgb.len()];
    let mut scratch = vec![0_u8; rgb.len()];

    // The matrices `try_open_sink` can give (the last two with DOUBLEFISH_NVENC_LEVELS=ffmpeg).
    for (matrix_coefficients, full_range, ffmpeg_levels) in
        [(1, true, false), (1, false, false), (9, true, false), (9, false, false), (1, false, true), (9, false, true)]
    {
        let case = format!("{name}: matrix {matrix_coefficients}, full range {full_range}, FFmpeg levels {ffmpeg_levels}");
        let matrix = yuv_code::get_matrix(matrix_coefficients, full_range, ffmpeg_levels, false).unwrap();
        yuv_code::from_planar_rgb(&rgb, &mut expected, width, height, &matrix).unwrap();
        let mut projector = resampler.try_create_gpu_projector(false, Some(&matrix), None).expect("a projector");
        actual.fill(0xAA);
        assert!(projector.try_project_yuv(&real.frame, false, &mut actual));
        Difference::of_words(&case, &expected, &actual).assert_none(&case);

        if (matrix_coefficients, full_range, ffmpeg_levels) == (1, true, false) {
            // The same picture as one R, G, B triple per pixel.
            let packed = pack_rgb16(&real.frame, real.pixel_count());
            actual.fill(0xAA);
            assert!(projector.try_project_yuv(&packed, true, &mut actual));
            let packed_case = format!("{case}, packed source");
            Difference::of_words(&packed_case, &expected, &actual).assert_none(&packed_case);

            let processor_ms = timed(2, || {
                resampler.resample(&real.frame, &mut scratch).unwrap();
                yuv_code::from_planar_rgb(&scratch, &mut expected, width, height, &matrix).unwrap();
            });
            let device_ms = timed(3, || assert!(projector.try_project_yuv(&real.frame, false, &mut actual)));
            println!(
                "{case}: processor {processor_ms:.0} ms per frame (resample and convert); device {device_ms:.0} ms per frame \
                 (upload, kernel and read-back)"
            );
        }
    }

    // The packings `Packing444` has; the export uses (1, full range).
    for (matrix_coefficients, full_range) in [(1, true), (1, false), (9, true), (9, false)] {
        let case = format!("{name}: packing {matrix_coefficients}, full range {full_range}");
        expected.copy_from_slice(&rgb);
        yuv_code::from_planar_rgb_to_444(&mut expected, width, height, matrix_coefficients, full_range, &none, true).unwrap();
        let packing = Packing444::new(matrix_coefficients, full_range).unwrap();
        let mut projector = resampler.try_create_gpu_projector(false, None, Some(packing)).expect("a projector");
        actual.fill(0xAA);
        assert!(projector.try_project_yuv(&real.frame, false, &mut actual));
        Difference::of_words(&case, &expected, &actual).assert_none(&case);

        if (matrix_coefficients, full_range) == (1, true) {
            let processor_ms = timed(2, || {
                resampler.resample(&real.frame, &mut scratch).unwrap();
                yuv_code::from_planar_rgb_to_444(&mut scratch, width, height, matrix_coefficients, full_range, &none, true).unwrap();
            });
            let device_ms = timed(3, || assert!(projector.try_project_yuv(&real.frame, false, &mut actual)));
            println!(
                "{case}: processor {processor_ms:.0} ms per frame (resample and pack); device {device_ms:.0} ms per frame \
                 (upload, kernel and read-back)"
            );
        }
    }
}

/// c. Packed RGB24, as `CudaRgb24FrameProjectorTests` states it: `resample`, then
/// `precise_preview::convert_planar_rgb16_to_rows8`, against `try_project_packed_rgb24`. The
/// caller of this projector in the C# is the playback of a RAW clip, which is not connected.
#[test]
fn gpu_rgb24_projection_gives_the_processors_bytes_on_a_real_frame() {
    let name = "gpu_rgb24_projection_gives_the_processors_bytes_on_a_real_frame";
    let Some(real) = real_frame(name) else {
        return;
    };

    let _one_at_a_time = sink_test_support::gpu();
    let settings = real.settings(EXPORT_EYE, Some(LensMaskMode::Feathered));
    let resampler = real.resampler(&settings, None, None);
    let (width, height) = (resampler.output_width_pixels(), resampler.output_height_pixels());
    let mut rgb = vec![0_u8; resampler.output_frame_bytes()];
    resampler.resample(&real.frame, &mut rgb).unwrap();
    let expected = precise_preview::convert_planar_rgb16_to_rows8(&rgb, width, height);

    let packed = pack_rgb16(&real.frame, real.pixel_count());
    let mut projector = resampler.try_create_gpu_rgb24_projector().expect("a projector");
    let mut actual = vec![0xAA_u8; expected.len()];
    assert!(projector.try_project_packed_rgb24(&packed, &mut actual));
    let case = format!("{name}: {width} x {height}");
    Difference::of_bytes(&case, &expected, &actual).assert_none(&case);
}

/// d. `Rgb16DpxResampler::resample` without and with the device projector (a fixed map), and the
/// resamplers that have no device projector.
#[test]
fn gpu_dpx_projection_gives_the_processors_words_on_a_real_frame() {
    let name = "gpu_dpx_projection_gives_the_processors_words_on_a_real_frame";
    let Some(real) = real_frame(name) else {
        return;
    };

    let _one_at_a_time = sink_test_support::gpu();
    let none = CancellationToken::none();
    let (width, height) = (real.source.width, real.source.height);
    for mask in [Some(LensMaskMode::Feathered), None] {
        let case = format!("{name}: {} x {EXPORT_EYE} from {width} x {height}, mask {mask:?}", 2 * EXPORT_EYE);
        let settings = real.settings(EXPORT_EYE, mask);
        let mut resampler = Rgb16DpxResampler::new(&settings, None, false, width, height, &none, 0, 0, None, false).unwrap();
        let mut expected = vec![0_u8; resampler.output_frame_bytes()];
        let processor_ms = timed(2, || resampler.resample(&real.frame, &mut expected, None).unwrap());

        let mut projector = resampler.try_create_gpu_projector().expect("a projector");
        let mut actual = vec![0xAA_u8; expected.len()];
        resampler.resample(&real.frame, &mut actual, Some(&mut projector)).unwrap();
        assert_eq!(1, projector.projected_frames(), "{case}: the device did not take the frame");
        Difference::of_words(&case, &expected, &actual).assert_none(&case);

        actual.fill(0x55);
        let device_ms = timed(3, || resampler.resample(&real.frame, &mut actual, Some(&mut projector)).unwrap());
        assert!(expected == actual, "{case}: the second frame differs");
        assert_eq!(4, projector.projected_frames());
        println!("{case}: processor {processor_ms:.0} ms per frame; device {device_ms:.0} ms per frame (upload, kernel and read-back)");
    }

    let settings = real.settings(256, None);


    // The processor choice of the thread.
    let fixed = Rgb16DpxResampler::new(&settings, None, false, width, height, &none, 0, 0, None, false).unwrap();
    {
        let _processor = ProcessorScope::new(true);
        assert!(fixed.try_create_gpu_projector().is_none());
    }

    assert!(fixed.try_create_gpu_projector().is_some());
}

/// d1. `Rgb16DpxResampler::resample` with a packing (the kernel `projectYuv444p10`): Y'CbCr 4:4:4 in
/// ten bits straight from the float map, the colours summed in double precision. A fixed map with
/// each packing, then rotations that change from frame to frame.
#[test]
fn gpu_packed_dpx_projection_gives_the_processors_codes_on_a_real_frame() {
    let name = "gpu_packed_dpx_projection_gives_the_processors_codes_on_a_real_frame";
    let Some(real) = real_frame(name) else {
        return;
    };

    let _one_at_a_time = sink_test_support::gpu();
    let none = CancellationToken::none();
    let (width, height) = (real.source.width, real.source.height);
    for (matrix_coefficients, full_range) in [(1, false), (1, true), (9, false), (9, true)] {
        let case = format!(
            "{name}: {} x {EXPORT_EYE} from {width} x {height}, packing {matrix_coefficients}, full range {full_range}",
            2 * EXPORT_EYE
        );
        let settings = real.settings(EXPORT_EYE, Some(LensMaskMode::Feathered));
        let packing = Packing444::new(matrix_coefficients, full_range).unwrap();
        let mut resampler = Rgb16DpxResampler::new(&settings, None, false, width, height, &none, 0, 0, Some(packing), false).unwrap();
        let mut expected = vec![0_u8; resampler.output_frame_bytes()];
        let processor_ms = timed(2, || resampler.resample(&real.frame, &mut expected, None).unwrap());

        let mut projector = resampler.try_create_gpu_projector().expect("a projector");
        let mut actual = vec![0xAA_u8; expected.len()];
        resampler.resample(&real.frame, &mut actual, Some(&mut projector)).unwrap();
        assert_eq!(1, projector.projected_frames(), "{case}: the device did not take the frame");
        Difference::of_words(&case, &expected, &actual).assert_none(&case);

        actual.fill(0x55);
        let device_ms = timed(3, || resampler.resample(&real.frame, &mut actual, Some(&mut projector)).unwrap());
        assert!(expected == actual, "{case}: the second frame differs");
        println!("{case}: processor {processor_ms:.0} ms per frame; device {device_ms:.0} ms per frame (upload, kernel and read-back)");
    }

    let picture = [Rotation::NONE, Rotation::new(0.3, -0.2, 0.15), Rotation::new(-1.25, 0.8, 2.0)];
    let mask = [Rotation::NONE, Rotation::NONE, Rotation::new(0.05, 0.02, -0.04)];
    let path = StabilizationPath::new(0, &picture, Some(&mask)).unwrap();
    let settings = ConversionSettings { stabilization: Some(path), ..real.settings(EXPORT_EYE, Some(LensMaskMode::Feathered)) };
    let packing = Packing444::new(1, false).unwrap();
    let moving =
        || Rgb16DpxResampler::new(&settings, None, false, width, height, &none, 0, picture.len() as i64, Some(packing), false).unwrap();
    let (mut processor, mut device) = (moving(), moving());
    let mut projector = device.try_create_gpu_projector().expect("a moving projector");
    let mut expected = vec![0_u8; processor.output_frame_bytes()];
    let mut actual = vec![0_u8; expected.len()];
    for frame in 0..picture.len() {
        let processor_ms = timed(1, || processor.resample(&real.frame, &mut expected, None).unwrap());
        actual.fill(0xAA);
        let device_ms = timed(1, || device.resample(&real.frame, &mut actual, Some(&mut projector)).unwrap());
        assert_eq!(frame as i64 + 1, projector.projected_frames(), "{name}: the device did not take moving frame {frame}");
        let case = format!("{name}: moving, frame {frame}");
        Difference::of_words(&case, &expected, &actual).assert_none(&case);
        println!("{case}: processor {processor_ms:.0} ms; device {device_ms:.0} ms (map build, upload, kernel and read-back)");
    }
}

/// d2. `Rgb16DpxResampler::resample` for rotations that change from frame to frame
/// (`CudaRgb16DpxProjector.TryCreateMoving`): on the processor, which locates and samples every
/// pixel anew, and with the device projector, whose map of each frame is built on the device.
#[test]
fn gpu_moving_dpx_projection_gives_the_processors_words_on_a_real_frame() {
    let name = "gpu_moving_dpx_projection_gives_the_processors_words_on_a_real_frame";
    let Some(real) = real_frame(name) else {
        return;
    };

    let _one_at_a_time = sink_test_support::gpu();
    let none = CancellationToken::none();
    let (width, height) = (real.source.width, real.source.height);
    let picture = [Rotation::NONE, Rotation::new(0.3, -0.2, 0.15), Rotation::new(-1.25, 0.8, 2.0)];
    let mask = [Rotation::NONE, Rotation::NONE, Rotation::new(0.05, 0.02, -0.04)];
    for with_mask in [false, true] {
        let path = StabilizationPath::new(0, &picture, if with_mask { Some(&mask) } else { None }).unwrap();
        let settings = ConversionSettings { stabilization: Some(path), ..real.settings(EXPORT_EYE, Some(LensMaskMode::Feathered)) };
        let moving = || Rgb16DpxResampler::new(&settings, None, false, width, height, &none, 0, picture.len() as i64, None, false).unwrap();
        let (mut processor, mut device) = (moving(), moving());
        assert!(device.is_moving());
        let mut projector = device.try_create_gpu_projector().expect("a moving projector");
        let mut expected = vec![0_u8; processor.output_frame_bytes()];
        let mut actual = vec![0_u8; expected.len()];
        let (mut processor_ms, mut device_ms, mut flagged) = (Vec::new(), Vec::new(), Vec::new());
        let mut compared = 0;
        for frame in 0..picture.len() {
            processor_ms.push(format!("{:.0}", timed(1, || processor.resample(&real.frame, &mut expected, None).unwrap())));
            actual.fill(0xAA);
            device_ms.push(format!("{:.0}", timed(1, || device.resample(&real.frame, &mut actual, Some(&mut projector)).unwrap())));
            assert_eq!(frame as i64 + 1, projector.projected_frames(), "{name}: the device did not take frame {frame}");
            flagged.push(projector.last_map_flagged_pixel_count().to_string());
            let case = format!("{name}: mask path {with_mask}, frame {frame}");
            let difference = Difference::of_words(&case, &expected, &actual);
            difference.assert_none(&case);
            compared += difference.compared;
        }

        println!(
            "{name}: mask path {with_mask}: {} frames of {} x {EXPORT_EYE}, {compared} words compared, 0 differing; map pixels the \
             processor decided per frame: {}; milliseconds per frame: processor {}, device (map build, upload, kernel and read-back) {}",
            picture.len(),
            2 * EXPORT_EYE,
            flagged.join(" "),
            processor_ms.join(" "),
            device_ms.join(" ")
        );
    }

    // A fixed projector takes no mappers, and a moving Theater picture has no device projector.
    let fixed = Rgb16DpxResampler::new(&real.settings(256, None), None, false, width, height, &none, 0, 0, None, false).unwrap();
    let mut projector = fixed.try_create_gpu_projector().expect("a projector");
    let mut small = vec![0_u8; fixed.output_frame_bytes()];
    assert!(!crate::remap::Rgb16DpxProjector::try_project_moving(&mut projector, &real.frame, &mut small, &[]));
}

/// e. A stabilised sequence at the export size: `PreciseStabilizedRemap` over frames whose
/// rotation (and mask rotation) changes, on the processor and with the device projector.
#[test]
fn gpu_stabilized_remap_gives_the_processors_frames_on_a_real_frame() {
    let name = "gpu_stabilized_remap_gives_the_processors_frames_on_a_real_frame";
    let Some(real) = real_frame(name) else {
        return;
    };

    let _one_at_a_time = sink_test_support::gpu();
    const FIRST: i64 = 3;
    let picture = [
        Rotation::NONE,
        Rotation::new(0.3, -0.2, 0.15),
        Rotation::new(0.3, -0.2, 0.15),
        Rotation::new(-1.25, 0.8, 2.0),
        Rotation::new(-1.25, 0.8, 2.0),
    ];
    let mask = [
        Rotation::NONE,
        Rotation::NONE,
        Rotation::NONE,
        Rotation::new(0.05, 0.02, -0.04),
        Rotation::new(0.06, 0.02, -0.04),
    ];
    for with_mask in [false, true] {
        let path = StabilizationPath::new(FIRST, &picture, if with_mask { Some(&mask) } else { None }).unwrap();
        let settings = real.settings(EXPORT_EYE, Some(LensMaskMode::Feathered));
        let (width, height) = (real.source.width, real.source.height);

        // The processor road, as `precise_export` sets it up.
        let unstabilized = real.resampler(&settings, None, None);
        let frame_bytes = unstabilized.output_frame_bytes();
        let mut processor = PreciseStabilizedRemap::new(
            path.clone(),
            FIRST,
            unstabilized,
            Box::new(|correction, mask_correction| Ok(real.resampler(&settings, Some(correction), mask_correction))),
        );
        let mut expected: Vec<Vec<u8>> = Vec::new();
        let mut processor_ms: Vec<String> = Vec::new();
        for _ in 0..picture.len() {
            let mut frame = vec![0_u8; frame_bytes];
            processor_ms.push(format!("{:.0}", timed(1, || processor.transform(&real.frame, &mut frame).unwrap())));
            expected.push(frame);
        }

        assert_eq!(picture.len() as i64, processor.processor_frames());
        assert_eq!(0, processor.device_maps_built());
        drop(processor);

        // The device road.
        let unstabilized = real.resampler(&settings, None, None);
        let projector = unstabilized.try_create_gpu_projector(true, None, None).expect("a projector");
        let mut device = PreciseStabilizedRemap::with_projector(
            path.clone(),
            FIRST,
            unstabilized,
            Some(Box::new(projector)),
            Some(Box::new(|correction, mask_correction| {
                Ok(precise_remap_requests::create(&settings, EXPORT_EYE, width, height, correction, mask_correction, true)?)
            })),
            Box::new(|_, _| panic!("the processor must not be needed")),
        );
        let mut actual = vec![0_u8; frame_bytes];
        let mut total = Difference::default();
        let mut device_ms: Vec<String> = Vec::new();
        for (index, expected) in expected.iter().enumerate() {
            actual.fill(0xAA);
            device_ms.push(format!("{:.0}", timed(1, || device.transform(&real.frame, &mut actual).unwrap())));
            let case = format!("{name}: mask path {with_mask}, frame {index}");
            let difference = Difference::of_words(&case, expected, &actual);
            difference.assert_none(&case);
            total.compared += difference.compared;
        }

        // Without a mask path the rotation changes at frames 0, 1 and 3; with one, also at frame 4.
        assert_eq!(if with_mask { 4 } else { 3 }, device.device_maps_built());
        assert_eq!(0, device.processor_frames());
        println!(
            "{name}: mask path {with_mask}: {} frames, {} words compared, 0 differing; {} maps built on the device; \
             milliseconds per frame, a new map included where the rotation changes: processor road {}, device road {}",
            expected.len(),
            total.compared,
            device.device_maps_built(),
            processor_ms.join(" "),
            device_ms.join(" ")
        );
    }
}

// ---- f. Whole exports of the real clip: the processor road against the device road. ----

/// What the tests need to export: the clip, FFmpeg and a device.
fn export_clip_or_skip(test_name: &str) -> Option<String> {
    if skip_because_ffmpeg_is_missing(test_name) || skip_because_there_is_no_device(test_name) {
        return None;
    }

    let clip = clip_path();
    if clip.is_none() {
        println!("{test_name} skipped: {CLIP_VARIABLE} names no clip.");
    }

    clip
}

/// The export of the first `frames` frames of the clip at the size that asks for a device projector.
fn export_request(
    clip: &str,
    output_path: &str,
    frames: i32,
    encoder: &dyn Fn(&MediaInfo) -> EncoderOptions,
    change: &dyn Fn(&mut ConversionSettings),
) -> ExportRequest {
    let none = CancellationToken::none();
    let source = media_probe::probe(clip, &none).unwrap();
    let lens = clip_calibration::read(clip, &source, &none).unwrap().model.unwrap();

    // IN <= t < OUT: half a frame time after the last frame that is kept.
    let out_point = TimeSpan::from_seconds((f64::from(frames) - 0.5) / source.frame_rate_fps());
    let mut settings = ConversionSettings {
        output_eye_size_pixels: EXPORT_EYE,
        raw_development: Some(RawDevelopmentSettings::default()),
        lens_mask: LensMaskMode::Feathered,
        trim: TrimRange::new(None, Some(out_point)),
        ..calibrated_settings::create(&source, &lens, ProjectionMode::Precise).unwrap()
    };
    change(&mut settings);
    ExportRequest::new(clip.to_string(), output_path.to_string(), settings, encoder(&source))
}

/// Which stages of an export may use the device.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Road {
    /// Everything on the processor (`ProcessorScope::new(true)`).
    Processor,
    /// The default of an engine built with the feature: the device develops and projects.
    Device,
    /// The development on the processor, the projection on the device.
    DeviceProjectionOnly,
}

/// One export on a road: its result and the frames its encoder sink was handed, if it had one.
fn export_on(road: Road, request: &ExportRequest) -> (ExportResult, Vec<(i64, String)>) {
    let _processor = ProcessorScope::new(road == Road::Processor);
    let _development = (road == Road::DeviceProjectionOnly).then(DevelopOnTheProcessor::on_this_thread);
    let recorded = RecordSubmittedFrames::on_this_thread();
    let started = Instant::now();
    let result = exporter::run(request, None, &CancellationToken::none()).unwrap();
    println!(
        "  {road:?}: {} frames in {:.1} s; gpu_projected_frames {}, gpu_developed_frames {}, gpu_device {:?}, encoder {:?}",
        result.frames_written,
        started.elapsed().as_secs_f64(),
        result.gpu_projected_frames,
        result.gpu_developed_frames,
        result.gpu_device,
        result.encoder_road
    );
    (result, recorded.frames())
}

/// The counters of `ExportResult`: nothing on the processor road, every frame projected on the device road.
fn assert_counters(road: Road, result: &ExportResult, frames: i64) {
    assert_eq!(frames, result.frames_written, "{road:?}");
    match road {
        Road::Processor => {
            assert_eq!((0, 0, None), (result.gpu_projected_frames, result.gpu_developed_frames, result.gpu_device.clone()), "{road:?}");
        }
        Road::Device | Road::DeviceProjectionOnly => {
            assert_eq!(frames, result.gpu_projected_frames, "{road:?}: every frame is projected on the device");
            assert!(result.gpu_projected_frames > 0);
            assert_eq!(gpu::device_description(), result.gpu_device, "{road:?}");
            if road == Road::DeviceProjectionOnly {
                assert_eq!(0, result.gpu_developed_frames, "{road:?}");
            }
        }
    }
}

/// Runs the export on the processor road and on the device road and has `same` compare what they
/// made. When the device road differs, the export runs once more with the development on the
/// processor, so that the failure names the stage: the projection (this step) or the development.
fn compare_roads<T>(
    name: &str,
    frames: i64,
    request: &dyn Fn(&str) -> ExportRequest,
    output_name: &str,
    outcome: &dyn Fn(&str, &[(i64, String)]) -> T,
    same: &dyn Fn(&T, &T) -> Result<String, String>,
) -> ExportResult {
    let scratch = ScratchFolder::new(name);
    let run = |road: Road| {
        let path = scratch.path_text_of(&format!("{road:?}-{output_name}"));
        let (result, submitted) = export_on(road, &request(&path));
        assert_counters(road, &result, frames);
        (result, outcome(&path, &submitted))
    };
    let (_, processor) = run(Road::Processor);
    let (device_result, device) = run(Road::Device);
    match same(&processor, &device) {
        Ok(compared) => println!("{name}: the device road equals the processor road: {compared}"),
        Err(difference) => {
            let (_, projection_only) = run(Road::DeviceProjectionOnly);
            match same(&processor, &projection_only) {
                Ok(_) => panic!(
                    "{name}: the device road differs from the processor road ({difference}); with the development on the \
                     processor it is equal, so the device development differs ({} frames were developed on the device)",
                    device_result.gpu_developed_frames
                ),
                Err(projection) => panic!("{name}: the device projection differs from the processor road: {projection}"),
            }
        }
    }
    device_result
}

/// The files of a DPX sequence, by picture number (the names start with the name of the folder,
/// which differs between the roads).
fn dpx_files(folder: &str, _submitted: &[(i64, String)]) -> Vec<(String, Vec<u8>)> {
    let mut files: Vec<(String, Vec<u8>)> = std::fs::read_dir(folder)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .filter(|path| path.extension().is_some_and(|extension| extension.eq_ignore_ascii_case("dpx")))
        .map(|path| {
            let name = path.file_name().unwrap().to_string_lossy().into_owned();
            (name.rsplit('_').next().unwrap().to_string(), std::fs::read(&path).unwrap())
        })
        .collect();
    files.sort_by(|first, second| first.0.cmp(&second.0));
    files
}

fn same_files(first: &Vec<(String, Vec<u8>)>, second: &Vec<(String, Vec<u8>)>) -> Result<String, String> {
    if first.is_empty() || first.len() != second.len() {
        return Err(format!("{} and {} files", first.len(), second.len()));
    }

    let mut bytes = 0;
    for ((first_name, first_bytes), (second_name, second_bytes)) in first.iter().zip(second) {
        if first_name != second_name || first_bytes.len() != second_bytes.len() {
            return Err(format!("{first_name} ({} bytes) and {second_name} ({} bytes)", first_bytes.len(), second_bytes.len()));
        }

        let differing = first_bytes.iter().zip(second_bytes).filter(|(first, second)| first != second).count();
        if differing != 0 {
            return Err(format!("{first_name}: {differing} of {} bytes differ", first_bytes.len()));
        }

        bytes += first_bytes.len();
    }

    Ok(format!("{} files, {bytes} bytes compared, 0 differing", first.len()))
}

/// f (i). The exact DPX road of the RAW pipeline (`Rgb16DpxResampler` and `GpuDpxProjector`): a
/// 16-bit DPX sequence, the files compared byte for byte.
#[test]
fn gpu_export_of_a_dpx_sequence_equals_the_processor_road() {
    let name = "gpu_export_of_a_dpx_sequence_equals_the_processor_road";
    let Some(clip) = export_clip_or_skip(name) else {
        return;
    };

    let _model = RepositoryModel::choose();
    let _one_at_a_time = sink_test_support::gpu();
    let encoder = |_: &MediaInfo| EncoderOptions { codec: VideoCodec::DpxSequence, bit_depth: 16, audio: AudioMode::None, ..EncoderOptions::default() };
    let result = compare_roads(name, 2, &|path| export_request(&clip, path, 2, &encoder, &|_| {}), "sequence", &dpx_files, &same_files);
    assert_eq!(result.encoder_road, EncoderRoad::FFmpeg);
    assert_resident_frame_note(&result, 2);
}

/// A stabilisation path whose picture and mask turn from frame to frame.
fn moving_path(settings: &mut ConversionSettings) {
    let picture = [Rotation::NONE, Rotation::new(0.3, -0.2, 0.15), Rotation::new(-1.25, 0.8, 2.0)];
    let mask = [Rotation::NONE, Rotation::NONE, Rotation::new(0.05, 0.02, -0.04)];
    settings.stabilization = Some(StabilizationPath::new(0, &picture, Some(&mask)).unwrap());
}

/// f (i), stabilised: the same road for rotations that change from frame to frame
/// (`CudaRgb16DpxProjector.TryCreateMoving`): the device builds the float map of every frame
/// (`GpuMapBuilder`) and projects the developer's resident picture through it.
#[test]
fn gpu_stabilized_export_of_a_dpx_sequence_equals_the_processor_road() {
    let name = "gpu_stabilized_export_of_a_dpx_sequence_equals_the_processor_road";
    let Some(clip) = export_clip_or_skip(name) else {
        return;
    };

    let _model = RepositoryModel::choose();
    let _one_at_a_time = sink_test_support::gpu();
    let encoder = |_: &MediaInfo| EncoderOptions { codec: VideoCodec::DpxSequence, bit_depth: 16, audio: AudioMode::None, ..EncoderOptions::default() };
    let result = compare_roads(name, 3, &|path| export_request(&clip, path, 3, &encoder, &moving_path), "sequence", &dpx_files, &same_files);
    assert_eq!(result.encoder_road, EncoderRoad::FFmpeg);
    assert_resident_frame_note(&result, 3);
}

/// f (i). The exact DPX road of a decoded clip (`run_decoded_pipeline`, the calibrated MP4 colour
/// conversion, then `Rgb16DpxResampler` and `GpuDpxProjector`): a 16-bit DPX sequence of an EOS R5 C
/// dual-fisheye MP4 clip, the files compared byte for byte. Runs when `DOUBLEFISH_TEST_R5C_MP4_CLIP`
/// names such a clip.
#[test]
fn gpu_export_of_a_dpx_sequence_from_a_decoded_clip_equals_the_processor_road() {
    const MP4_CLIP_VARIABLE: &str = "DOUBLEFISH_TEST_R5C_MP4_CLIP";
    let name = "gpu_export_of_a_dpx_sequence_from_a_decoded_clip_equals_the_processor_road";
    if skip_because_ffmpeg_is_missing(name) || skip_because_there_is_no_device(name) {
        return;
    }

    let clip = crate::support::test_support::file_text(MP4_CLIP_VARIABLE);
    let Some(clip) = clip else {
        println!("{name} skipped: {MP4_CLIP_VARIABLE} names no clip.");
        return;
    };
    let none = CancellationToken::none();
    let source = media_probe::probe(&clip, &none).unwrap();
    let lens = clip_calibration::read(&clip, &source, &none).unwrap().model;
    if !source.is_r5c_dual_fisheye_mp4(lens.as_ref()) {
        println!("{name} skipped: the configured clip is not an EOS R5 C dual-fisheye MP4 clip with a lens model.");
        return;
    }

    let _one_at_a_time = sink_test_support::gpu();
    let encoder = |_: &MediaInfo| EncoderOptions { codec: VideoCodec::DpxSequence, bit_depth: 16, audio: AudioMode::None, ..EncoderOptions::default() };
    let decoded = |settings: &mut ConversionSettings| settings.raw_development = None;
    println!("{name}: {} x {} {} {}", source.width, source.height, source.video_codec, source.pixel_format);
    compare_roads(name, 2, &|path| export_request(&clip, path, 2, &encoder, &decoded), "sequence", &dpx_files, &same_files);

    // The same with rotations that change from frame to frame: each frame's map is built on the device.
    let moving = |settings: &mut ConversionSettings| {
        settings.raw_development = None;
        moving_path(settings);
    };
    let moving_name = format!("{name}, stabilised");
    compare_roads(&moving_name, 3, &|path| export_request(&clip, path, 3, &encoder, &moving), "moving", &dpx_files, &same_files);
}

/// Not a comparison: the frames per second of short exports on the processor road and on the
/// device road, printed. Runs on request only (`DOUBLEFISH_GPU_BENCHMARK=1`; the number of frames
/// is `DOUBLEFISH_GPU_BENCHMARK_FRAMES`, 24 by default). The first export of each kind pays for
/// opening the device and compiling the kernels, so each road runs twice and both times are printed.
#[test]
fn gpu_export_benchmark() {
    let name = "gpu_export_benchmark";
    if std::env::var("DOUBLEFISH_GPU_BENCHMARK").ok().as_deref() != Some("1") {
        println!("{name} skipped: runs with DOUBLEFISH_GPU_BENCHMARK=1.");
        return;
    }

    let Some(clip) = export_clip_or_skip(name) else {
        return;
    };
    let frames: i32 = std::env::var("DOUBLEFISH_GPU_BENCHMARK_FRAMES").ok().and_then(|text| text.parse().ok()).unwrap_or(24);
    let mp4 = crate::support::test_support::file_text("DOUBLEFISH_TEST_R5C_MP4_CLIP");
    let _model = RepositoryModel::choose();
    let _one_at_a_time = sink_test_support::gpu();
    let scratch = ScratchFolder::new(name);
    let dpx = |_: &MediaInfo| EncoderOptions { codec: VideoCodec::DpxSequence, bit_depth: 16, audio: AudioMode::None, ..EncoderOptions::default() };
    let prores = |_: &MediaInfo| EncoderOptions { codec: VideoCodec::ProRes422HQ, bit_depth: 10, audio: AudioMode::None, ..EncoderOptions::default() };
    let nvidia = |source: &MediaInfo| EncoderOptions { audio: AudioMode::None, ..EncoderOptions::create_nvidia_editing_default(source) };
    let raw = |_: &mut ConversionSettings| {};
    let decoded = |settings: &mut ConversionSettings| settings.raw_development = None;
    type Encoder<'a> = &'a dyn Fn(&MediaInfo) -> EncoderOptions;
    type Change<'a> = &'a dyn Fn(&mut ConversionSettings);
    let mut cases: Vec<(&str, &str, &str, Encoder<'_>, Change<'_>)> = vec![
        ("CRM -> H.265 4:4:4 10 bit, NVIDIA editing default", clip.as_str(), "nvidia.mov", &nvidia, &raw),
        ("CRM -> ProRes 422 HQ", clip.as_str(), "prores.mov", &prores, &raw),
        ("CRM -> DPX 16 bit", clip.as_str(), "dpx", &dpx, &raw),
    ];
    if let Some(mp4) = mp4.as_deref() {
        cases.push(("MP4 -> DPX 16 bit", mp4, "mp4-dpx", &dpx, &decoded));
        cases.push(("MP4 -> H.265 4:4:4 10 bit, NVIDIA editing default", mp4, "mp4-nvidia.mov", &nvidia, &decoded));
    }

    for (case, (title, source, output, encoder, change)) in cases.into_iter().enumerate() {
        for run in 0..2 {
            for road in [Road::Processor, Road::Device] {
                let path = scratch.path_text_of(&format!("{case}-{run}-{road:?}-{output}"));
                let request = export_request(source, &path, frames, encoder, change);
                let _processor = ProcessorScope::new(road == Road::Processor);
                let started = Instant::now();
                let result = exporter::run(&request, None, &CancellationToken::none()).unwrap();
                let seconds = started.elapsed().as_secs_f64();
                println!(
                    "{name}: {title}; run {run}; {road:?}: {} frames in {seconds:.2} s = {:.2} fps; projected on the device {}, developed on the device {}, encoder {:?}",
                    result.frames_written,
                    result.frames_written as f64 / seconds,
                    result.gpu_projected_frames,
                    result.gpu_developed_frames,
                    result.encoder_road
                );
                let _ = std::fs::remove_file(&path);
                let _ = std::fs::remove_dir_all(&path);
            }
        }
    }
}

/// The MD5 FFmpeg computes over the encoded video packets of a file.
fn video_packets_md5(path: &str, _submitted: &[(i64, String)]) -> String {
    let output = Command::new(&tools().expect("FFmpeg was not found.").ffmpeg_path)
        .args(["-hide_banner", "-loglevel", "error", "-nostdin", "-i", path, "-map", "0:v:0", "-c", "copy", "-f", "md5", "-"])
        .stdin(Stdio::null())
        .output()
        .expect("ffmpeg could not be started");
    assert!(output.status.success(), "ffmpeg failed: {}", String::from_utf8_lossy(&output.stderr));
    String::from_utf8_lossy(&output.stdout).trim().to_string()
}

fn same_text(first: &String, second: &String) -> Result<String, String> {
    if !first.is_empty() && first == second {
        Ok(format!("the encoded video packets of both files have {first}"))
    } else {
        Err(format!("{first} and {second}"))
    }
}

/// f (i). A codec road through `FrameResampler` and FFmpeg's encoder (the last road of
/// `run_raw_pipeline`, `GpuRgbProjector::try_project`): ProRes 422 HQ, whose encoder gives the same
/// packets for the same frames. The frames themselves are not seen here (FFmpeg takes them from a
/// pipe); test a compares them.
#[test]
fn gpu_export_through_ffmpegs_encoder_equals_the_processor_road() {
    let name = "gpu_export_through_ffmpegs_encoder_equals_the_processor_road";
    let Some(clip) = export_clip_or_skip(name) else {
        return;
    };

    let _model = RepositoryModel::choose();
    let _one_at_a_time = sink_test_support::gpu();
    let encoder = |_: &MediaInfo| EncoderOptions { codec: VideoCodec::ProRes422HQ, bit_depth: 10, audio: AudioMode::None, ..EncoderOptions::default() };
    let result = compare_roads(name, 2, &|path| export_request(&clip, path, 2, &encoder, &|_| {}), "prores.mov", &video_packets_md5, &same_text);
    assert_eq!(result.encoder_road, EncoderRoad::FFmpeg);
    assert_resident_frame_note(&result, 2);
}

/// f (i). The packed 4:4:4 road of a decoded clip (`get_mp4_packing`, `Rgb16DpxResampler` with a
/// packing and the kernel `projectYuv444p10`): HEVC 4:4:4 in ten bits from an EOS R5 C dual-fisheye
/// MP4 clip through FFmpeg's software encoder, whose packets are the same for the same frames; then
/// the same with rotations that change from frame to frame. Runs when
/// `DOUBLEFISH_TEST_R5C_MP4_CLIP` names such a clip.
#[test]
fn gpu_export_of_packed_444_from_a_decoded_clip_equals_the_processor_road() {
    const MP4_CLIP_VARIABLE: &str = "DOUBLEFISH_TEST_R5C_MP4_CLIP";
    let name = "gpu_export_of_packed_444_from_a_decoded_clip_equals_the_processor_road";
    if skip_because_ffmpeg_is_missing(name) || skip_because_there_is_no_device(name) {
        return;
    }

    let clip = crate::support::test_support::file_text(MP4_CLIP_VARIABLE);
    let Some(clip) = clip else {
        println!("{name} skipped: {MP4_CLIP_VARIABLE} names no clip.");
        return;
    };
    let none = CancellationToken::none();
    let source = media_probe::probe(&clip, &none).unwrap();
    let lens = clip_calibration::read(&clip, &source, &none).unwrap().model;
    if !source.is_r5c_dual_fisheye_mp4(lens.as_ref()) {
        println!("{name} skipped: the configured clip is not an EOS R5 C dual-fisheye MP4 clip with a lens model.");
        return;
    }

    let _one_at_a_time = sink_test_support::gpu();
    let encoder = |_: &MediaInfo| EncoderOptions {
        codec: VideoCodec::H265, hevc444: true, bit_depth: 10, speed: EncoderSpeed::Fast,
        audio: AudioMode::None, ..EncoderOptions::default()
    };
    let decoded = |settings: &mut ConversionSettings| settings.raw_development = None;
    let request = export_request(&clip, "packed.mp4", 2, &encoder, &decoded);
    // As `run_decoded_pipeline` decides it: the calibrated conversion of the clip, then the packing.
    let converter = crate::color::r5c_mp4_rgb_converter::R5CMp4RgbConverter::try_create(&source, &request.settings.color, &none, true, false, false);
    let Some(packing) = precise_export::get_mp4_packing(&source, &request, converter.as_ref()).unwrap() else {
        println!("{name} skipped: the export is not packed here as 4:4:4 (FFmpeg converts it).");
        return;
    };
    println!("{name}: {} x {} {} {}, packing {packing:?}", source.width, source.height, source.video_codec, source.pixel_format);
    compare_roads(name, 2, &|path| export_request(&clip, path, 2, &encoder, &decoded), "packed.mp4", &video_packets_md5, &same_text);

    let moving = |settings: &mut ConversionSettings| {
        settings.raw_development = None;
        moving_path(settings);
    };
    let moving_name = format!("{name}, stabilised");
    compare_roads(&moving_name, 3, &|path| export_request(&clip, path, 3, &encoder, &moving), "moving.mp4", &video_packets_md5, &same_text);
}

#[test]
fn software_hevc_444_projects_resident_frames_to_low_aligned_yuv() {
    let name = "software_hevc_444_projects_resident_frames_to_low_aligned_yuv";
    let Some(clip) = export_clip_or_skip(name) else { return };
    let _model = RepositoryModel::choose();
    let _one_at_a_time = sink_test_support::gpu();
    let encoder = |_: &MediaInfo| EncoderOptions {
        codec: VideoCodec::H265, hevc444: true, bit_depth: 10, speed: EncoderSpeed::Fast,
        audio: AudioMode::None, ..EncoderOptions::default()
    };
    let smaller = |settings: &mut ConversionSettings| settings.output_eye_size_pixels = 2048;
    let result = compare_roads(name, 2, &|path| export_request(&clip, path, 2, &encoder, &smaller), "editing.mp4", &video_packets_md5, &same_text);
    assert_eq!(result.encoder_road, EncoderRoad::FFmpeg);
    assert_resident_frame_note(&result, 2);
}

#[test]
fn gpu_stabilized_raw_rgb_pipe_keeps_the_source_frame_for_each_map() {
    let name = "gpu_stabilized_raw_rgb_pipe_keeps_the_source_frame_for_each_map";
    let Some(clip) = export_clip_or_skip(name) else { return };
    let _model = RepositoryModel::choose();
    let _one_at_a_time = sink_test_support::gpu();
    let encoder = |_: &MediaInfo| EncoderOptions { codec: VideoCodec::ProRes422HQ, bit_depth: 10, audio: AudioMode::None, ..EncoderOptions::default() };
    let stabilized = |settings: &mut ConversionSettings| {
        let rotations = [Rotation::NONE, Rotation::new(0.3, -0.2, 0.15), Rotation::new(-0.4, 0.1, 0.25)];
        settings.stabilization = Some(StabilizationPath::new(0, &rotations, None).unwrap());
    };
    let result = compare_roads(name, 3, &|path| export_request(&clip, path, 3, &encoder, &stabilized), "moving.mov", &video_packets_md5, &same_text);
    assert_resident_frame_note(&result, 3);
}

/// The frames the encoder sink was handed.
fn submitted_frames(_path: &str, submitted: &[(i64, String)]) -> Vec<(i64, String)> {
    submitted.to_vec()
}

fn same_frames(first: &Vec<(i64, String)>, second: &Vec<(i64, String)>) -> Result<String, String> {
    if first.is_empty() || first.len() != second.len() {
        return Err(format!("{} and {} frames were handed to the sink", first.len(), second.len()));
    }

    let differing: Vec<i64> = first.iter().zip(second).filter(|(first, second)| first != second).map(|(first, _)| first.0).collect();
    if differing.is_empty() {
        Ok(format!("{} frames handed to the encoder sink, the SHA-256 of each equal", first.len()))
    } else {
        Err(format!("the frames {differing:?} of {} handed to the sink differ", first.len()))
    }
}

fn sink_clip_or_skip(test_name: &str) -> Option<String> {
    if sink_test_support::skip_because_nvenc_is_missing(test_name) {
        return None;
    }

    export_clip_or_skip(test_name)
}

fn sink_encoder(source: &MediaInfo) -> EncoderOptions {
    EncoderOptions { video_bitrate_kbps: 200_000, speed: EncoderSpeed::Fast, audio: AudioMode::None, ..EncoderOptions::create_nvidia_editing_default(source) }
}

fn assert_resident_frames(result: &ExportResult, expected: i64) {
    assert_eq!(EncoderRoad::Sink, result.encoder_road);
    assert_resident_frame_note(result, expected);
}

fn assert_resident_frame_note(result: &ExportResult, expected: i64) {
    let note = format!("RAW frames projected from GPU-resident RGB16: {expected}/{}", result.frames_written);
    assert!(result.encoder_notes.contains(&note), "expected {note:?}, got {:?}", result.encoder_notes);
}

#[test]
fn projected_raw_playback_matches_the_processor_with_resident_quick_and_hq_frames() {
    use crate::api::CinemaRawPreviewScale;
    use crate::ffmpeg::cinema_raw_playback::CinemaRawPlayback;
    let Some(clip) = export_clip_or_skip("projected_raw_playback") else { return };
    let _model = RepositoryModel::choose();
    let _one_at_a_time = sink_test_support::gpu();
    let token = CancellationToken::none();
    let source = media_probe::probe(&clip, &token).unwrap();
    let lens = clip_calibration::read(&clip, &source, &token).unwrap().model.unwrap();
    for (quick, scale) in [(false, CinemaRawPreviewScale::Full), (true, CinemaRawPreviewScale::Half)] {
        let mut settings = calibrated_settings::create(&source, &lens, ProjectionMode::Precise).unwrap();
        settings.raw_development = Some(RawDevelopmentSettings {
            quick_development: quick, color_space: RawColorSpace::CinemaGamut, gamma: RawGamma::CanonLog2,
            ..RawDevelopmentSettings::default()
        });
        let rotations = [Rotation::NONE, Rotation::new(0.3, -0.2, 0.15)];
        settings.stabilization = Some(StabilizationPath::new(0, &rotations, None).unwrap());
        let render = |cpu| {
            let _scope = ProcessorScope::new(cpu);
            let mut playback = CinemaRawPlayback::open_at_scale(&source, &settings, 768, false, scale, Some(&lens)).unwrap();
            let frames = (0..2).map(|i| {
                let time = TimeSpan::from_seconds(f64::from(i) / source.frame_rate_fps());
                playback.render(time, &token).unwrap().to_vec()
            }).collect::<Vec<_>>();
            assert_eq!(playback.resident_projected_frames(), if cpu { 0 } else { 2 }, "quick={quick}, cpu={cpu}");
            frames
        };
        let expected = render(true);
        let actual = render(false);
        assert!(expected == actual, "RGB24 preview pixels differ (quick={quick})");
    }
}

#[test]
fn resident_raw_viewing_export_matches_cpu_packets_at_2048_per_eye() {
    let name = "resident_raw_viewing_export_matches_cpu_packets_at_2048_per_eye";
    let Some(clip) = export_clip_or_skip(name) else { return };
    let _model = RepositoryModel::choose();
    let _one_at_a_time = sink_test_support::gpu();
    let scratch = ScratchFolder::new(name);
    let encoder = |_: &MediaInfo| EncoderOptions { codec: VideoCodec::H264, bit_depth: 8, speed: EncoderSpeed::Fast,
        audio: AudioMode::None, ..EncoderOptions::default() };
    let render = |road: Road, moving: bool| {
        let path = scratch.path_text_of(&format!("{road:?}-{moving}.mp4"));
        let request = export_request(&clip, &path, 2, &encoder, &|settings| {
            settings.output_eye_size_pixels = 2048;
            settings.recorded_equirectangular_orientation = None;
            if moving {
                let picture = [Rotation::NONE, Rotation::new(0.3, -0.2, 0.15)];
                let mask = [Rotation::NONE, Rotation::new(-0.1, 0.25, 0.05)];
                settings.stabilization = Some(StabilizationPath::new(0, &picture, Some(&mask)).unwrap());
            }
        });
        let (result, _) = export_on(road, &request);
        assert_counters(road, &result, 2);
        if road == Road::Device { assert_resident_frame_note(&result, 2); }
        video_packets_md5(&path, &[])
    };
    for moving in [false, true] {
        assert_eq!(render(Road::Processor, moving), render(Road::Device, moving));
    }
}

#[test]
fn resident_native_fisheye_and_sensor_previews_match_cpu_rgb24() {
    use crate::api::CinemaRawPreviewScale;
    use crate::ffmpeg::cinema_raw_playback::CinemaRawPlayback;
    let name = "resident_native_fisheye_and_sensor_previews_match_cpu_rgb24";
    let Some(clip) = export_clip_or_skip(name) else { return };
    let _model = RepositoryModel::choose();
    let _one_at_a_time = sink_test_support::gpu();
    let token = CancellationToken::none();
    let source = media_probe::probe(&clip, &token).unwrap();
    let lens = clip_calibration::read(&clip, &source, &token).unwrap().model.unwrap();
    let mut settings = calibrated_settings::create(&source, &lens, ProjectionMode::Precise).unwrap();
    settings.raw_development = Some(RawDevelopmentSettings { color_space: RawColorSpace::CinemaGamut, gamma: RawGamma::CanonLog2,
        ..RawDevelopmentSettings::default() });
    #[derive(Clone, Copy, Debug)]
    enum View { PlaybackFisheye, PausedFisheye, ReducedSensor, QuickPausedFisheye, QuickNativeSensor, QuickReducedSensor, QuickFixedQuarter }
    for view in [View::PlaybackFisheye, View::PausedFisheye, View::ReducedSensor, View::QuickPausedFisheye, View::QuickNativeSensor,
        View::QuickReducedSensor, View::QuickFixedQuarter] {
        settings.raw_development.as_mut().unwrap().quick_development =
            matches!(view, View::QuickPausedFisheye | View::QuickNativeSensor | View::QuickReducedSensor | View::QuickFixedQuarter);
        settings.recorded_equirectangular_orientation = None;
        settings.horizon = Rotation::NONE;
        let render = |cpu| {
            let _scope = ProcessorScope::new(cpu);
            let mut playback = match view {
                View::PlaybackFisheye | View::PausedFisheye => CinemaRawPlayback::open_native_fisheye_viewer(
                    &source, &settings, 640, CinemaRawPreviewScale::Full, Some(&lens), matches!(view, View::PlaybackFisheye)),
                View::ReducedSensor => CinemaRawPlayback::open_for_playback(&source, &settings, 640, true, CinemaRawPreviewScale::Full, Some(&lens)),
                View::QuickPausedFisheye => CinemaRawPlayback::open_native_fisheye_viewer(
                    &source, &settings, 640, CinemaRawPreviewScale::Quarter, Some(&lens), false),
                View::QuickNativeSensor => CinemaRawPlayback::open_at_scale(&source, &settings, 2048, true, CinemaRawPreviewScale::Quarter, Some(&lens)),
                View::QuickReducedSensor => CinemaRawPlayback::open_at_scale(&source, &settings, 777, true, CinemaRawPreviewScale::Quarter, Some(&lens)),
                View::QuickFixedQuarter => CinemaRawPlayback::open_fixed_quarter_projection(&source, &settings, Some(&lens)),
            }.unwrap();
            let pixels = playback.render(TimeSpan::from_seconds(0.0), &token).unwrap().to_vec();
            assert_eq!(playback.resident_projected_frames(), i64::from(!cpu), "{view:?}, cpu={cpu}");
            pixels
        };
        assert!(render(true) == render(false), "native preview RGB24 differs for {view:?}");
    }
}

/// The two-frame look-ahead of Cinema RAW playback (`HasTwoFrameLookahead`): a playback session
/// that is given predictions lets its prefetch workers decode CRX component planes, which the
/// device developer takes directly, and on 16 processors two frames ahead. Its pictures have to
/// be those of a session that renders each frame on request from a mosaic, on the device and on
/// the processor.
#[test]
fn raw_playback_with_the_two_frame_lookahead_shows_the_frames_of_the_unbuffered_road() {
    use crate::api::CinemaRawPreviewScale;
    use crate::ffmpeg::cinema_raw_playback::CinemaRawPlayback;
    let name = "raw_playback_with_the_two_frame_lookahead_shows_the_frames_of_the_unbuffered_road";
    let Some(clip) = export_clip_or_skip(name) else { return };
    let _model = RepositoryModel::choose();
    let _one_at_a_time = sink_test_support::gpu();
    let token = CancellationToken::none();
    let source = media_probe::probe(&clip, &token).unwrap();
    let lens = clip_calibration::read(&clip, &source, &token).unwrap().model.unwrap();
    let mut settings = calibrated_settings::create(&source, &lens, ProjectionMode::Precise).unwrap();
    settings.raw_development =
        Some(RawDevelopmentSettings { color_space: RawColorSpace::CinemaGamut, gamma: RawGamma::CanonLog2, ..RawDevelopmentSettings::default() });
    let processors = std::thread::available_parallelism().map_or(1, |count| count.get());
    const FRAMES: i64 = 6;
    let time = |frame: i64| {
        let time = TimeSpan::from_seconds(frame as f64 / source.frame_rate_fps());
        assert_eq!(frame, CinemaRawPlayback::preview_frame_index(&source, time));
        time
    };
    #[derive(Clone, Copy, Debug)]
    enum View { Projected, Stabilized, Look, Rec709, NativeFisheye, ReducedSensor }
    let scratch = ScratchFolder::new(name);
    let look = scratch.path_text_of("look.cube");
    write_look(&look, 17);
    for view in [View::Projected, View::Stabilized, View::Look, View::Rec709, View::NativeFisheye, View::ReducedSensor] {
        let mut settings = settings.clone();
        match view {
            View::Projected => {}
            View::Stabilized => {
                let picture: Vec<Rotation> = (0..FRAMES).map(|i| Rotation::new(0.3 * i as f64, -0.2 * i as f64, 0.15 * i as f64)).collect();
                let mask: Vec<Rotation> = (0..FRAMES).map(|i| Rotation::new(0.02 * i as f64, 0.01, -0.03 * i as f64)).collect();
                settings.stabilization = Some(StabilizationPath::new(0, &picture, Some(&mask)).unwrap());
            }
            View::Look => settings.color = ColorTransform::from_cube_lut(&look).unwrap(),
            View::Rec709 => {
                let raw = settings.raw_development.as_mut().unwrap();
                (raw.color_space, raw.gamma) = (RawColorSpace::Bt709, RawGamma::Bt709);
            }
            View::NativeFisheye | View::ReducedSensor => {
                settings.recorded_equirectangular_orientation = None;
                settings.horizon = Rotation::NONE;
            }
        }
        let open = || match view {
            View::Projected | View::Stabilized | View::Look | View::Rec709 => CinemaRawPlayback::open_for_playback(&source, &settings, 1000, false, CinemaRawPreviewScale::Full, Some(&lens)),
            View::NativeFisheye => {
                CinemaRawPlayback::open_native_fisheye_viewer(&source, &settings, 640, CinemaRawPreviewScale::Full, Some(&lens), true)
            }
            View::ReducedSensor => CinemaRawPlayback::open_for_playback(&source, &settings, 640, true, CinemaRawPreviewScale::Full, Some(&lens)),
        }
        .unwrap();

        // Playback: every frame predicts the next one.
        let mut playback = open();
        let mut looked_ahead = 0;
        let started = Instant::now();
        let played: Vec<Vec<u8>> = (0..FRAMES)
            .map(|frame| {
                let mut predict = |index: i64, _device_tail: TimeSpan| (index + 1 < FRAMES).then_some(index + 1);
                let pixels = playback.render_for_playback(time(frame), &mut predict, &token, Some(FRAMES)).unwrap().to_vec();
                looked_ahead += i64::from(playback.has_two_frame_lookahead());
                pixels
            })
            .collect();
        let played_seconds = started.elapsed().as_secs_f64();
        assert_eq!(FRAMES, playback.resident_projected_frames(), "{view:?}: frames projected from the device during playback");
        playback.discard_playback_prefetch().unwrap();
        drop(playback);

        // A device that fails at a frame whose map it has built: the processor needs that frame's own map.
        if matches!(view, View::Stabilized | View::Look) {
            let mut failing = open();
            failing.fail_projection_at_frame = Some(2);
            for frame in 0..4 {
                let mut predict = |index: i64, _device_tail: TimeSpan| (index + 1 < FRAMES).then_some(index + 1);
                let pixels = failing.render_for_playback(time(frame), &mut predict, &token, Some(FRAMES)).unwrap();
                assert!(pixels == played[frame as usize], "{view:?}: frame {frame} of a session whose device fails at frame 2");
                // The projector and its count are given up at the failure.
                assert_eq!([1, 2, 0, 0][frame as usize], failing.resident_projected_frames(), "{view:?}: frames projected after frame {frame}");
            }
        }

        // Each frame on request, from a mosaic: on the device, then on the processor.
        let on_request = |cpu: bool| {
            let _scope = ProcessorScope::new(cpu);
            let mut paused = open();
            let started = Instant::now();
            let frames: Vec<Vec<u8>> = (0..FRAMES).map(|frame| paused.render(time(frame), &token).unwrap().to_vec()).collect();
            assert!(!paused.has_two_frame_lookahead(), "{view:?}: a session without predictions looked ahead");
            assert_eq!(if cpu { 0 } else { FRAMES }, paused.resident_projected_frames(), "{view:?}, cpu={cpu}: frames projected from the device");
            (frames, started.elapsed().as_secs_f64())
        };
        let (device, device_seconds) = on_request(false);
        let (processor, processor_seconds) = on_request(true);
        let differing = |other: &[Vec<u8>]| -> usize {
            played.iter().zip(other).map(|(a, b)| a.iter().zip(b).filter(|(a, b)| a != b).count() + a.len().abs_diff(b.len())).sum()
        };
        let bytes: usize = played.iter().map(Vec::len).sum();
        println!(
            "raw playback look-ahead | {view:?} | frames {FRAMES} | frames with the two-frame look-ahead {looked_ahead} ({processors} processors) | \
             bytes compared {bytes} | differing from the unbuffered device road {} | differing from the processor {} | \
             seconds: look-ahead {played_seconds:.2}, on request on the device {device_seconds:.2}, on the processor {processor_seconds:.2}",
            differing(&device),
            differing(&processor)
        );
        // The second prefetch worker is made on 16 processors, as in the C#.
        assert_eq!(if processors >= 16 { FRAMES } else { 0 }, looked_ahead, "{view:?}: frames with has_two_frame_lookahead");
        assert!(played == device, "{view:?}: the look-ahead pictures differ from the unbuffered pictures of the device");
        assert!(played == processor, "{view:?}: the look-ahead pictures differ from the pictures of the processor");
    }
}

#[cfg(windows)]
#[test]
fn installed_optics_pause_projects_all_128_row_bands_from_resident_hq() {
    use crate::color::{raw_color_tables::RawColorTableSource, raw_profile_lut::RawProfileLut};
    use crate::ffmpeg::cinema_raw_playback::CinemaRawPlayback;
    let name = "installed_optics_pause_projects_all_128_row_bands_from_resident_hq";
    let required = std::env::var("DOUBLEFISH_TEST_REQUIRE_INSTALLED_PAUSE").ok().as_deref() == Some("1");
    let Some(clip) = export_clip_or_skip(name) else { assert!(!required, "{name}: clip or GPU unavailable"); return };
    let _tables = raw_color_tables::test_state::exclusive();
    let _saved = raw_color_tables::test_state::SavedChoice::save();
    let _one_at_a_time = sink_test_support::gpu();
    raw_color_tables::set_source(RawColorTableSource::VerifiedTables);
    raw_color_tables::set_explicit_directory(None);
    if !RawProfileLut::for_r5c_output(RawColorSpace::Bt709, RawGamma::Bt709, true).unwrap().uses_installed_data() {
        assert!(!required, "{name}: verified BT.709 calibration is unavailable");
        println!("{name} skipped: verified BT.709 calibration is unavailable");
        return;
    }
    let token = CancellationToken::none();
    let source = media_probe::probe(&clip, &token).unwrap();
    let lens = clip_calibration::read(&clip, &source, &token).unwrap().model.unwrap();
    let settings = ConversionSettings {
        output_eye_size_pixels: 4096, lens_mask: LensMaskMode::Feathered, horizon: Rotation::NONE,
        raw_development: Some(RawDevelopmentSettings {
            color_space: RawColorSpace::Bt709, gamma: RawGamma::Bt709,
            correct_chromatic_aberration: true, correct_peripheral_illumination: true, ..RawDevelopmentSettings::default()
        }),
        ..calibrated_settings::create(&source, &lens, ProjectionMode::Precise).unwrap()
    };
    let render = |cpu| {
        let _scope = ProcessorScope::new(cpu);
        let mut playback = CinemaRawPlayback::open_for_native_precise_pause(&source, &settings, 8192, Some(&lens)).unwrap();
        let frame = playback.render(TimeSpan::from_seconds(0.0), &token).unwrap().to_vec();
        assert_eq!(frame.len(), 8192 * 4096 * 3);
        assert_eq!(playback.resident_paused_band_frame_count(), Some(i64::from(!cpu)));
        frame
    };
    assert!(render(true) == render(false), "the full installed-optics RGB24 frame differs");
}

#[cfg(windows)]
#[test]
fn nvenc_interop_writes_the_same_video_packets_as_the_host_handoff() {
    const FRAMES: i32 = 3;
    let name = "nvenc_interop_writes_the_same_video_packets_as_the_host_handoff";
    let required = std::env::var("DOUBLEFISH_TEST_REQUIRE_NVENC_INTEROP").ok().as_deref() == Some("1");
    let Some(clip) = sink_clip_or_skip(name) else {
        assert!(!required, "{name}: the requested clip, FFmpeg, GPU or NVENC is unavailable");
        return;
    };
    let _model = RepositoryModel::choose();
    let _one_at_a_time = sink_test_support::gpu();
    let scratch = ScratchFolder::new(name);
    let request = |path: &str| export_request(&clip, path, FRAMES, &sink_encoder, &|_| {});
    let host_path = scratch.path_text_of("host.mp4");
    let device_path = scratch.path_text_of("interop.mp4");
    // The recorder requests frames in host memory. Without it the same projector and encoder can share the YUV input.
    let (host_result, submitted) = export_on(Road::Device, &request(&host_path));
    assert_eq!(submitted.len(), FRAMES as usize);
    assert_resident_frames(&host_result, i64::from(FRAMES));
    let result = exporter::run(&request(&device_path), None, &CancellationToken::none()).unwrap();
    assert_resident_frames(&result, i64::from(FRAMES));
    assert_eq!(result.frames_written, i64::from(FRAMES));
    assert_eq!(video_packets_md5(&host_path, &[]), video_packets_md5(&device_path, &[]));

    let prefix = "YUV frames submitted to NVENC through Vulkan/CUDA interop: ";
    let count = result.encoder_notes.iter().find_map(|note| note.strip_prefix(prefix));
    match count {
        Some("3/3") => println!("{name}: all three interop frames matched the host export"),
        Some("0/3") if !required => println!("{name}: host fallback produced identical packets; {:?}", result.encoder_notes),
        _ => panic!("{name}: expected interop for all three frames; {:?}", result.encoder_notes),
    }
}

/// f (ii). The encoder sink of this process with the verified packing (Canon Log 2 in Cinema Gamut
/// at 4096): `try_project_yuv` with the packing against `resample` and `from_planar_rgb_to_444`.
/// The frames handed to the sink are compared.
#[test]
fn gpu_export_to_the_encoder_sink_with_the_verified_packing_equals_the_processor_road() {
    let name = "gpu_export_to_the_encoder_sink_with_the_verified_packing_equals_the_processor_road";
    let Some(clip) = sink_clip_or_skip(name) else {
        return;
    };

    let _model = RepositoryModel::choose();
    let _one_at_a_time = sink_test_support::gpu();
    let request = |path: &str| {
        let request = export_request(&clip, path, 2, &sink_encoder, &|_| {});
        let source = media_probe::probe(&clip, &CancellationToken::none()).unwrap();
        let raw = precise_export::get_raw_export_settings(&source, &request.settings);
        assert!(precise_nvenc_export::get_verified_raw_packing(&source, &request, &raw).is_some(), "the verified packing applies at 4096");
        request
    };
    let result = compare_roads(name, 2, &request, "packing.mp4", &submitted_frames, &same_frames);
    assert_resident_frames(&result, 2);
}

/// f (ii). The encoder sink with a matrix (BT.709, limited range: no verified packing): `try_project_yuv`
/// with the matrix of `try_open_sink` against `resample` and `from_planar_rgb`.
#[test]
fn gpu_export_to_the_encoder_sink_with_a_matrix_equals_the_processor_road() {
    let name = "gpu_export_to_the_encoder_sink_with_a_matrix_equals_the_processor_road";
    let Some(clip) = sink_clip_or_skip(name) else {
        return;
    };

    let _model = RepositoryModel::choose();
    let _one_at_a_time = sink_test_support::gpu();
    let bt709 = |settings: &mut ConversionSettings| {
        settings.raw_development =
            Some(RawDevelopmentSettings { color_space: RawColorSpace::Bt709, gamma: RawGamma::Bt709, ..RawDevelopmentSettings::default() });
    };
    let request = |path: &str| {
        let request = export_request(&clip, path, 2, &sink_encoder, &bt709);
        let source = media_probe::probe(&clip, &CancellationToken::none()).unwrap();
        let raw = precise_export::get_raw_export_settings(&source, &request.settings);
        assert!(precise_nvenc_export::get_verified_raw_packing(&source, &request, &raw).is_none(), "BT.709 has no verified packing");
        request
    };
    let result = compare_roads(name, 2, &request, "matrix.mp4", &submitted_frames, &same_frames);
    assert_resident_frames(&result, 2);
}

#[test]
fn gpu_export_to_the_encoder_sink_applies_a_creative_lut_before_projection() {
    let name = "gpu_export_to_the_encoder_sink_applies_a_creative_lut_before_projection";
    let Some(clip) = sink_clip_or_skip(name) else { return };
    let _model = RepositoryModel::choose();
    let _one_at_a_time = sink_test_support::gpu();
    let scratch = ScratchFolder::new(name);
    let lut = scratch.path_text_of("invert-red.cube");
    std::fs::write(&lut, "LUT_3D_SIZE 2\n1 0 0\n0 0 0\n1 1 0\n0 1 0\n1 0 1\n0 0 1\n1 1 1\n0 1 1\n").unwrap();
    let with_lut = |settings: &mut ConversionSettings| settings.color = ColorTransform::from_cube_lut(&lut).unwrap();
    let request = |path: &str| export_request(&clip, path, 2, &sink_encoder, &with_lut);
    let result = compare_roads(name, 2, &request, "look.mp4", &submitted_frames, &same_frames);
    // The table runs on the device (`CudaCubeLut`), so the developed frames stay there.
    assert_resident_frames(&result, 2);
}

/// A .cube file with a look that is not linear: a toe and a shoulder, a little saturation and a
/// colour cast, a few values outside 0 to 1.
fn write_look(path: &str, size: usize) {
    let mut text = format!("TITLE \"test look\"\nLUT_3D_SIZE {size}\n");
    let at = |index: usize| index as f64 / (size - 1) as f64;
    let curve = |value: f64| (1.08 * value.max(0.0).powf(0.85) - 0.03 * (6.0 * value).sin()) - 0.02;
    for blue in 0..size {
        for green in 0..size {
            for red in 0..size {
                let (r, g, b) = (at(red), at(green), at(blue));
                let luma = 0.2126 * r + 0.7152 * g + 0.0722 * b;
                let saturate = |value: f64| curve(luma + 1.15 * (value - luma));
                text.push_str(&format!("{:.6} {:.6} {:.6}\n", saturate(r) + 0.01, saturate(g), saturate(b) - 0.015));
            }
        }
    }

    std::fs::write(path, text).unwrap();
}

/// g. `CudaCubeLut`: a .cube table on a developed frame, `write_planar_frame` (the processor stage)
/// against the device stage with the pixels it leaves to the processor, word for word.
#[test]
fn gpu_cube_lut_gives_the_processors_words_on_a_real_frame() {
    use crate::ffmpeg::cinema_raw_development_session::{write_planar_frame, DeviceCubeLut};

    let name = "gpu_cube_lut_gives_the_processors_words_on_a_real_frame";
    let Some(real) = real_frame(name) else {
        return;
    };

    let _one_at_a_time = sink_test_support::gpu();
    let none = CancellationToken::none();
    let scratch = ScratchFolder::new(name);
    let (width, height) = (real.source.width, real.source.height);
    let pixels = real.pixel_count();
    let packed_bytes = pack_rgb16(&real.frame, pixels);
    let packed: Vec<u16> = packed_bytes.chunks_exact(2).map(|word| u16::from_le_bytes([word[0], word[1]])).collect();
    for size in [2, 33, 65] {
        let path = scratch.path_text_of(&format!("look-{size}.cube"));
        write_look(&path, size);
        let lut = crate::color::cube_lut_reader::read(&path).unwrap();

        let mut expected_planar = vec![0_u8; real.frame.len()];
        let processor_ms =
            timed(2, || write_planar_frame(&packed[..], width, height, &mut expected_planar, width, height, Some(&lut), &none).unwrap());
        let expected = pack_rgb16(&expected_planar, pixels);

        let mut stage = DeviceCubeLut::try_create(&lut, pixels).expect("a device table");
        let mut actual = vec![0_u16; packed.len()];
        assert!(stage.try_apply_words(&lut, &packed, &mut actual));
        let actual_bytes: Vec<u8> = actual.iter().flat_map(|word| word.to_le_bytes()).collect();
        let case = format!("{name}: {size} points, {width} x {height}");
        Difference::of_words(&case, &expected, &actual_bytes).assert_none(&case);
        let device_ms = timed(3, || assert!(stage.try_apply_words(&lut, &packed, &mut actual)));
        let stage_ms = timed(5, || assert!(stage.try_apply_uploaded_again(&lut)));
        println!(
            "{case}: {} pixel pairs decided by the processor; processor {processor_ms:.0} ms per frame (the table and the planes); \
             device {stage_ms:.0} ms per frame as in an export (the kernel and the processor's pixels; the frame stays on the \
             device), {device_ms:.0} ms with an upload and a read-back of the frame",
            stage.last_flagged_pairs()
        );
    }
}

/// g. The same in an export: a 16-bit DPX sequence through a table, the files compared byte for
/// byte. On the device road the developed frame goes through the table and the projector without
/// leaving the device.
#[test]
fn gpu_export_of_a_dpx_sequence_through_a_lut_equals_the_processor_road() {
    let name = "gpu_export_of_a_dpx_sequence_through_a_lut_equals_the_processor_road";
    let Some(clip) = export_clip_or_skip(name) else {
        return;
    };

    let _model = RepositoryModel::choose();
    let _one_at_a_time = sink_test_support::gpu();
    let scratch = ScratchFolder::new(&format!("{name}-look"));
    let lut = scratch.path_text_of("look.cube");
    write_look(&lut, 33);
    let with_lut = |settings: &mut ConversionSettings| settings.color = ColorTransform::from_cube_lut(&lut).unwrap();
    let encoder = |_: &MediaInfo| EncoderOptions { codec: VideoCodec::DpxSequence, bit_depth: 16, audio: AudioMode::None, ..EncoderOptions::default() };
    let result = compare_roads(name, 2, &|path| export_request(&clip, path, 2, &encoder, &with_lut), "sequence", &dpx_files, &same_files);
    assert_resident_frame_note(&result, 2);
}

/// f (ii). A stabilised export to the encoder sink: the map of each rotation is built on the
/// device, the frame is named (`select_frame`) and projected to Y'CbCr on the device.
#[test]
fn gpu_stabilized_export_to_the_encoder_sink_equals_the_processor_road() {
    let name = "gpu_stabilized_export_to_the_encoder_sink_equals_the_processor_road";
    let Some(clip) = sink_clip_or_skip(name) else {
        return;
    };

    let _model = RepositoryModel::choose();
    let _one_at_a_time = sink_test_support::gpu();
    let stabilized = |settings: &mut ConversionSettings| {
        let picture = [Rotation::NONE, Rotation::new(0.3, -0.2, 0.15), Rotation::new(0.3, -0.2, 0.15), Rotation::new(-0.4, 0.1, 0.25)];
        settings.stabilization = Some(StabilizationPath::new(0, &picture, None).unwrap());
    };
    compare_roads(name, 3, &|path| export_request(&clip, path, 3, &sink_encoder, &stabilized), "stabilized.mp4", &submitted_frames, &same_frames);
}

/// Matched eyes: the device corrects the right eye between the projection and the packing, or the
/// matrix, as the processor does on its RGB planes; with one map and with a map per frame, for the
/// encoder sink and for the 4:4:4 pipe.
#[test]
fn gpu_exports_with_matched_eyes_equal_the_processor_road() {
    use crate::color::eye_match::EyeMatch;
    let name = "gpu_exports_with_matched_eyes_equal_the_processor_road";
    let Some(clip) = sink_clip_or_skip(name) else { return };
    let _model = RepositoryModel::choose();
    let _one_at_a_time = sink_test_support::gpu();
    let matched = |settings: &mut ConversionSettings| {
        settings.eye_match = EyeMatch::new([1.0423, 0.9871, 1.1307]);
        assert!(settings.eye_match.is_some());
    };
    let result = compare_roads(name, 2, &|path| export_request(&clip, path, 2, &sink_encoder, &matched), "packing.mp4", &submitted_frames, &same_frames);
    assert_resident_frames(&result, 2);

    let moving = |settings: &mut ConversionSettings| {
        matched(settings);
        moving_path(settings);
        settings.raw_development =
            Some(RawDevelopmentSettings { color_space: RawColorSpace::Bt709, gamma: RawGamma::Bt709, ..RawDevelopmentSettings::default() });
    };
    compare_roads(name, 3, &|path| export_request(&clip, path, 3, &sink_encoder, &moving), "matrix.mp4", &submitted_frames, &same_frames);

    let pipe_encoder = |_: &MediaInfo| EncoderOptions {
        codec: VideoCodec::H265, hevc444: true, bit_depth: 10, speed: EncoderSpeed::Fast,
        audio: AudioMode::None, ..EncoderOptions::default()
    };
    let smaller = |settings: &mut ConversionSettings| {
        matched(settings);
        settings.output_eye_size_pixels = 2048;
    };
    let result = compare_roads(name, 2, &|path| export_request(&clip, path, 2, &pipe_encoder, &smaller), "pipe.mp4", &video_packets_md5, &same_text);
    assert_resident_frame_note(&result, 2);
}

/// A small software HEVC export requiring host resizing reports no device projection or development
/// when only device projection is enabled.
#[test]
fn gpu_counters_are_zero_for_an_export_that_asks_for_no_device_projector() {
    let name = "gpu_counters_are_zero_for_an_export_that_asks_for_no_device_projector";
    let Some(clip) = export_clip_or_skip(name) else {
        return;
    };

    let _model = RepositoryModel::choose();
    let _one_at_a_time = sink_test_support::gpu();
    let scratch = ScratchFolder::new(name);
    let encoder = |_: &MediaInfo| EncoderOptions { codec: VideoCodec::H265, bit_depth: 10, speed: EncoderSpeed::Fast, audio: AudioMode::None, ..EncoderOptions::default() };
    let small = |settings: &mut ConversionSettings| settings.output_eye_size_pixels = 1024;
    let request = export_request(&clip, &scratch.path_text_of("small.mp4"), 2, &encoder, &small);
    let (result, _) = export_on(Road::DeviceProjectionOnly, &request);
    assert_eq!(2, result.frames_written);
    assert_eq!(EncoderRoad::FFmpeg, result.encoder_road);
    assert_eq!((0, 0, None), (result.gpu_projected_frames, result.gpu_developed_frames, result.gpu_device));
}

/// h. `CudaStabilizationLuma`: the analysis luma of a frame the device developed, read where the
/// frame lies (kernel `stabilization_luma`), against the luma the processor computes from the same
/// frame brought back to system memory (`write_luma`).
///
/// By default the device computes with the processor's arithmetic, and its luma is that of the
/// processor's own frame (the first part). The second part takes the road of
/// `DOUBLEFISH_GPU_ARITHMETIC=1`, on which the C# with CUDA is: it fuses the camera matrix and the
/// luma weights, which gives other words.
#[test]
fn gpu_stabilization_luma_is_the_processors_luma_of_the_device_frame() {
    use crate::corrections::seams::FFmpegSessions;
    use crate::corrections::stabilization_luma::{default_transform, linear_bt709, open_choice, write_luma, StabilizationLuma};
    use crate::ffmpeg::cinema_raw_full_development_session::{CinemaRawFullDevelopmentSession, StabilizationLumaRead, TryOpenOptions};

    let name = "gpu_stabilization_luma_is_the_processors_luma_of_the_device_frame";
    if skip_because_there_is_no_device(name) {
        return;
    }

    let Some(clip) = clip_path() else {
        println!("{name} skipped: {CLIP_VARIABLE} names no clip.");
        return;
    };
    let _model = RepositoryModel::choose();
    let _one_at_a_time = sink_test_support::gpu();
    let none = CancellationToken::none();
    let source = media_probe::probe(&clip, &none).unwrap();
    let lens = clip_calibration::read(&clip, &source, &none).unwrap().model.unwrap();
    let length = (source.width * source.height) as usize;
    let (mut actual, mut expected) = (vec![0.0_f32; length], vec![0.0_f32; length]);

    // By default: the device gives the words of the processor.
    if std::env::var(crate::ffmpeg::cinema_raw_full_development_session::DEVICE_ARITHMETIC_VARIABLE).is_err() {
        let mut reader = StabilizationLuma::try_open(&source, &none, Some(&lens), &FFmpegSessions).unwrap().expect("a reader");
        let mut processor = {
            let _processor = ProcessorScope::new(true);
            StabilizationLuma::try_open(&source, &none, Some(&lens), &FFmpegSessions).unwrap().expect("a reader")
        };
        for frame in [0, 1, 5] {
            assert!(reader.try_read_into(frame, &mut actual, &none).unwrap());
            assert!(reader.asks_the_device_for_luma(), "{name}: the device did not give the luma of frame {frame}");
            assert!(processor.try_read_into(frame, &mut expected, &none).unwrap());
            assert!(!processor.asks_the_device_for_luma());
            let differing = expected.iter().zip(&actual).filter(|(first, second)| first.to_bits() != second.to_bits()).count();
            assert_eq!(0, differing, "{name}: the default road, frame {frame}");
        }

        // Frames the device develops but whose luma it does not give: the processor weighs them as its own.
        reader.do_not_ask_the_device_for_luma();
        assert!(reader.try_read_into(5, &mut actual, &none).unwrap());
        assert!(expected.iter().zip(&actual).all(|(first, second)| first.to_bits() == second.to_bits()), "{name}: the luma of the processor");
    }

    // The device's own arithmetic: the session as `StabilizationLuma` opens it with that variable.
    let choice = open_choice(&source, Some(&lens)).unwrap();
    let options = TryOpenOptions {
        fuse_cuda_camera_matrix: true,
        use_r5c_stabilization_calibration: choice.use_r5c_stabilization_calibration,
        use_parallel_finest_bands: choice.use_parallel_finest_bands,
        use_rendering_forward_for_stabilization: choice.use_r5c_stabilization_calibration && choice.transform.is_some(),
        ..TryOpenOptions::default()
    };
    let settings = RawDevelopmentSettings::default();
    let mut session = CinemaRawFullDevelopmentSession::try_open(&source, &settings, &none, options).unwrap().expect("a session");
    session.take_device_arithmetic_roads();
    let transform = match choice.transform {
        Some(transform) => transform,
        None => default_transform(choice.use_r5c_stabilization_calibration, session.is_eos_r5c()).unwrap(),
    };
    let (nodes, stretch, pre_table) = transform.worker_tables();
    assert!(!stretch && pre_table.is_none(), "{name}: the table of the analysis has no stretch and no pre-table");
    let (mut device_ms, mut processor_ms) = (Vec::new(), Vec::new());
    let mut compared = 0;
    for frame in 0..4 {
        actual.fill(f32::NAN);
        device_ms.push(format!(
            "{:.0}",
            timed(1, || {
                let read = session.try_develop_stabilization_luma(frame, &none, nodes, linear_bt709(), &mut actual).unwrap();
                assert!(matches!(read, StabilizationLumaRead::Read), "{name}: the device did not give the luma of frame {frame}");
            })
        ));
        processor_ms.push(format!(
            "{:.0}",
            timed(1, || {
                let (rgb, used_cuda) = session.try_develop_reporting(frame, &none).unwrap().expect("the frame");
                assert!(used_cuda, "{name}: the device did not develop frame {frame}");
                write_luma(&transform, linear_bt709(), source.width, source.height, rgb, &mut expected, used_cuda, &none).unwrap();
            })
        ));
        let differing = expected.iter().zip(&actual).filter(|(first, second)| first.to_bits() != second.to_bits()).count();
        assert_eq!(0, differing, "{name}: frame {frame}");
        compared += length;
    }

    println!(
        "{name}: {compared} values compared, 0 differing; milliseconds per frame (development on the device included): luma on \
         the processor from the frame read back {}, luma on the device {}",
        processor_ms.join(" "),
        device_ms.join(" ")
    );
}