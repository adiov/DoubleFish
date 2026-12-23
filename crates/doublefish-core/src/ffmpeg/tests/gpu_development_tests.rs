//! Not a port of a C# test file: written for the port. The developers on the device (crate
//! `doublefish-gpu`, cargo feature `gpu`) against the developers on the processor, on the frames of a
//! real clip: every word of every developed frame has to be the same.
//!
//! Each test opens two sessions with the same settings, one inside a `ProcessorScope` that asks for
//! the processor and one without, develops the same frames with both and counts the words that
//! differ. It prints one line per case: frames, words compared, words differing, largest difference.
//!
//! They run only when `DOUBLEFISH_TEST_R5C_CLIP` names a local EOS R5 C RF5.2mm Cinema RAW Light
//! clip (8192 x 4320) and a device opens; otherwise each prints a note and returns.

use std::sync::RwLockWriteGuard;
use std::time::{Duration, Instant};

use doublefish_crx::CrxScale;

use crate::api::{
    ColorTransform, FactoryLensModel, MediaInfo, RawColorSpace, RawDevelopmentSettings, RawGamma, RawWhiteBalanceMode,
    RawWhiteBalanceSample,
};
use crate::calibration::clip_calibration;
use crate::color::raw_color_tables;
use crate::ffmpeg::cinema_raw_development_session::{self, CinemaRawDevelopmentSession};
use crate::ffmpeg::cinema_raw_full_development_session::{
    CinemaRawFullDevelopmentSession, DevelopedOutput, TryOpenOptions, CUDA_OPTICS_VARIABLE,
};
use crate::ffmpeg::media_probe;
use crate::ffmpeg::tests::cinema_raw_export_tests::repository_model_path;
use crate::gpu::ProcessorScope;
use crate::CancellationToken;

const CLIP_VARIABLE: &str = "DOUBLEFISH_TEST_R5C_CLIP";

/// The clip, with the colour model of the repository chosen for as long as it lives.
struct Clip {
    source: MediaInfo,
    lens: FactoryLensModel,
    none: CancellationToken,
    _saved: raw_color_tables::test_state::SavedChoice,
    _state: RwLockWriteGuard<'static, ()>,
}

fn open_clip(name: &str) -> Option<Clip> {
    let Some(clip) = crate::support::test_support::file_text(CLIP_VARIABLE) else {
        println!("{name} skipped: {CLIP_VARIABLE} names no clip.");
        return None;
    };
    let Some(device) = crate::gpu::device_description().filter(|_| crate::gpu::has_selected_device()) else {
        println!("{name} skipped: no device opens (or DOUBLEFISH_GPU=0).");
        return None;
    };

    let state = raw_color_tables::test_state::exclusive();
    let saved = raw_color_tables::test_state::SavedChoice::save();
    match repository_model_path() {
        Some(model) => raw_color_tables::set_explicit_colour_model_path(Some(&model)).unwrap(),
        None => println!("{name}: the colour model of the repository is missing; the output tables are the built-in ones."),
    }

    let none = CancellationToken::none();
    let source = media_probe::probe(&clip, &none).unwrap();
    let lens = clip_calibration::read(&clip, &source, &none).unwrap().model.unwrap();
    println!("{name}: {} x {}, {} bits, on {device}", source.width, source.height, source.bit_depth);
    Some(Clip { source, lens, none, _saved: saved, _state: state })
}

/// Words compared, words differing, the largest difference.
#[derive(Clone, Copy, Default)]
struct Count {
    frames: usize,
    words: usize,
    differing: usize,
    largest: i32,
}

impl Count {
    fn add(&mut self, processor: impl ExactSizeIterator<Item = u16>, device: impl ExactSizeIterator<Item = u16>) {
        assert_eq!(processor.len(), device.len());
        self.frames += 1;
        self.words += processor.len();
        for (a, b) in processor.zip(device) {
            if a != b {
                self.differing += 1;
                self.largest = self.largest.max((i32::from(a) - i32::from(b)).abs());
            }
        }
    }

    fn report(&self, name: &str) {
        println!(
            "gpu development | {name} | frames {} | words compared {} | words differing {} | max difference {}",
            self.frames, self.words, self.differing, self.largest
        );
    }
}

fn words_of(bytes: &[u8]) -> impl ExactSizeIterator<Item = u16> + '_ {
    bytes.chunks_exact(2).map(|word| u16::from_le_bytes([word[0], word[1]]))
}

/// How the frames of a case are asked for.
#[derive(Clone, Copy, PartialEq)]
enum Order {
    /// Each frame on request.
    OnRequest,
    /// `expect_frames_in_order(end)`: the decode-ahead of an export.
    Ahead(i64),
    /// With `predict_next_frame`: the prefetch of playback.
    Predicted,
}

/// Opens the session twice and develops `frames` with both. `on_device` says whether the second
/// session has to develop on the device; the words have to be the same either way.
fn compare_full(
    clip: &Clip,
    name: &str,
    settings: &RawDevelopmentSettings,
    options: TryOpenOptions<'_>,
    frames: &[i64],
    order: Order,
    on_device: bool,
) -> Count {
    let open = |use_cpu: bool| {
        let _scope = ProcessorScope::new(use_cpu);
        let mut session = CinemaRawFullDevelopmentSession::try_open(&clip.source, settings, &clip.none, options)
            .unwrap()
            .unwrap_or_else(|| panic!("{name}: no session"));
        if let Order::Ahead(end) = order {
            session.expect_frames_in_order(end, crate::ffmpeg::cinema_raw_decode_ahead::FRAMES_IN_FLIGHT);
        }

        session
    };
    let mut processor = open(true);
    let mut device = open(false);
    let mut count = Count::default();
    for &frame in frames {
        let develop = |session: &mut CinemaRawFullDevelopmentSession| {
            let mut predict = |index: i64| Some(index + 1);
            let predict_next_frame: Option<&mut dyn FnMut(i64) -> Option<i64>> =
                if order == Order::Predicted { Some(&mut predict) } else { None };
            session.try_develop(frame, &clip.none, false, false, predict_next_frame, None).unwrap().map(|_| ())
        };
        develop(&mut processor).unwrap_or_else(|| panic!("{name}: frame {frame} was not developed on the processor"));
        develop(&mut device).unwrap_or_else(|| panic!("{name}: frame {frame} was not developed"));
        assert!(!processor.last_development_used_cuda(), "{name}: frame {frame}, the processor session used the device");
        assert_eq!(on_device, device.last_development_used_cuda(), "{name}: frame {frame}, last_development_used_cuda");
        let a = processor.developed_for_test();
        let b = device.developed_for_test();
        count.add(a.iter().copied(), b.iter().copied());
    }

    assert_eq!(0, processor.device_developed_frames(), "{name}: the processor session counted device frames");
    assert_eq!(if on_device { frames.len() as i64 } else { 0 }, device.device_developed_frames(), "{name}: device_developed_frames");
    count.report(name);
    assert_eq!(0, count.differing, "{name}: {} of {} words differ, by up to {}", count.differing, count.words, count.largest);
    count
}

/// The development of the precise export (`precise_export::run_raw_pipeline`): the session of the
/// source size with the export's optics and rendering calibration, the frames decoded ahead.
fn compare_export(clip: &Clip, name: &str, settings: &RawDevelopmentSettings, frames: &[i64]) -> Count {
    let (width, height) = (clip.source.width, clip.source.height);
    let end = frames.iter().max().map_or(0, |last| last + 1);
    let open = |use_cpu: bool| {
        let _scope = ProcessorScope::new(use_cpu);
        let mut raw =
            CinemaRawDevelopmentSession::new(&clip.source, settings, &ColorTransform::none(), width, height, false, Some(&clip.lens), None, true)
                .unwrap();
        raw.end_of_frames_in_order = Some(end);
        raw.use_rendering_calibration = true;
        raw
    };
    let mut processor = open(true);
    let mut device = open(false);
    let mut first = cinema_raw_development_session::allocate_frame(width, height).unwrap();
    let mut second = cinema_raw_development_session::allocate_frame(width, height).unwrap();
    let mut count = Count::default();
    for &frame in frames {
        processor.read_planar_frame(frame, &mut first, &clip.none).unwrap();
        // The managed developer is opened here, on a thread that asks for nothing: the choice is the
        // one of the thread that made the session.
        device.read_planar_frame(frame, &mut second, &clip.none).unwrap();
        count.add(words_of(&first), words_of(&second));
    }

    assert_eq!(0, processor.device_developed_frames(), "{name}: the processor session counted device frames");
    assert_eq!(frames.len() as i64, device.device_developed_frames(), "{name}: device_developed_frames");
    count.report(name);
    assert_eq!(0, count.differing, "{name}: {} of {} words differ, by up to {}", count.differing, count.words, count.largest);
    count
}

fn plain() -> RawDevelopmentSettings {
    RawDevelopmentSettings::default()
}

fn output(color_space: RawColorSpace, gamma: RawGamma) -> RawDevelopmentSettings {
    RawDevelopmentSettings { color_space, gamma, ..plain() }
}

fn with_optics(settings: RawDevelopmentSettings, illumination: bool, aberration: bool) -> RawDevelopmentSettings {
    RawDevelopmentSettings { correct_peripheral_illumination: illumination, correct_chromatic_aberration: aberration, ..settings }
}

#[test]
fn gpu_development_of_the_precise_export_is_the_processors_word_for_word() {
    let Some(clip) = open_clip("gpu_development_of_the_precise_export_is_the_processors_word_for_word") else { return };
    compare_export(&clip, "export, Cinema Gamut / Canon Log 2", &plain(), &[0, 1]);
    compare_export(
        &clip,
        "export, BT.709 / BT.709, illumination and aberration",
        &with_optics(output(RawColorSpace::Bt709, RawGamma::Bt709), true, true),
        &[0, 1],
    );
    compare_export(
        &clip,
        "export, BT.2020 / PQ, illumination and aberration",
        &with_optics(output(RawColorSpace::Bt2020, RawGamma::Pq), true, true),
        &[0, 1],
    );
    compare_export(&clip, "export, BT.2020 / HLG", &output(RawColorSpace::Bt2020, RawGamma::Hlg), &[0]);
}

#[test]
fn gpu_development_in_full_quality_is_the_processors_word_for_word() {
    let Some(clip) = open_clip("gpu_development_in_full_quality_is_the_processors_word_for_word") else { return };
    let default_options = TryOpenOptions::default();
    let rendering = TryOpenOptions { use_rendering_calibration: true, ..default_options };
    let with_lens = TryOpenOptions { lens: Some(&clip.lens), ..rendering };
    let export = TryOpenOptions { export_optics: true, ..with_lens };
    let on_request = Order::OnRequest;

    // No colour table; two frames, the second after the first.
    compare_full(&clip, "hq, Cinema Gamut / Canon Log 2", &plain(), default_options, &[0, 1], on_request, true);
    compare_full(&clip, "hq, Cinema Gamut / Canon Log 2, rendering calibration", &plain(), rendering, &[1, 2], on_request, true);
    compare_full(
        &clip,
        "hq, Cinema Gamut / Canon Log 3",
        &output(RawColorSpace::CinemaGamut, RawGamma::CanonLog3),
        default_options,
        &[0],
        on_request,
        true,
    );
    // The colour tables: generated, installed (rendering calibration), stretched, with the HDR pre-table.
    compare_full(&clip, "hq, BT.709 / BT.709", &output(RawColorSpace::Bt709, RawGamma::Bt709), default_options, &[0], on_request, true);
    compare_full(
        &clip,
        "hq, BT.709 / BT.709, rendering calibration",
        &output(RawColorSpace::Bt709, RawGamma::Bt709),
        with_lens,
        &[0, 1],
        on_request,
        true,
    );
    compare_full(&clip, "hq, BT.709 / Wide DR, rendering calibration", &output(RawColorSpace::Bt709, RawGamma::WideDr), with_lens, &[1], on_request, true);
    compare_full(&clip, "hq, BT.709 / Canon Log 2, rendering calibration", &output(RawColorSpace::Bt709, RawGamma::CanonLog2), with_lens, &[1], on_request, true);
    compare_full(&clip, "hq, BT.2020 / HLG, rendering calibration", &output(RawColorSpace::Bt2020, RawGamma::Hlg), with_lens, &[1], on_request, true);
    compare_full(&clip, "hq, BT.2020 / PQ", &output(RawColorSpace::Bt2020, RawGamma::Pq), default_options, &[2], on_request, true);
    compare_full(&clip, "hq, DCI-P3 / DCI", &output(RawColorSpace::DciP3, RawGamma::Dci), default_options, &[2], on_request, true);
    // Other white balances and exposures: other gain tables, another recipe and ceiling.
    compare_full(
        &clip,
        "hq, DCI-P3 / DCI, click white balance, one stop darker",
        &RawDevelopmentSettings {
            white_balance: RawWhiteBalanceMode::Click,
            click_white_balance: Some(RawWhiteBalanceSample::new(0.3, 0.5, 0)),
            brightness_stops: -1.0,
            ..output(RawColorSpace::DciP3, RawGamma::Dci)
        },
        default_options,
        &[2],
        on_request,
        true,
    );
    compare_full(
        &clip,
        "hq, Cinema Gamut / Canon Log 3, 4300 K with shift, ISO 1600, half a stop brighter",
        &RawDevelopmentSettings {
            white_balance: RawWhiteBalanceMode::Custom,
            color_temperature_kelvin: 4300,
            white_balance_shift: 2.0,
            iso_speed: Some(1600),
            brightness_stops: 0.5,
            ..output(RawColorSpace::CinemaGamut, RawGamma::CanonLog3)
        },
        default_options,
        &[0, 1],
        on_request,
        true,
    );
    // The optical corrections: each kernel road, without and with a colour table.
    compare_full(&clip, "hq, illumination", &with_optics(plain(), true, false), with_lens, &[1], on_request, true);
    compare_full(&clip, "hq, aberration", &with_optics(plain(), false, true), with_lens, &[1], on_request, true);
    compare_full(&clip, "hq, illumination and aberration", &with_optics(plain(), true, true), with_lens, &[0, 1], on_request, true);
    compare_full(
        &clip,
        "hq, aberration, 4300 K (the gain tables of the aberration kernel)",
        &RawDevelopmentSettings {
            white_balance: RawWhiteBalanceMode::Custom,
            color_temperature_kelvin: 4300,
            ..with_optics(plain(), false, true)
        },
        with_lens,
        &[1],
        on_request,
        true,
    );
    compare_full(
        &clip,
        "hq, BT.709 / BT.709, illumination and aberration, rendering calibration",
        &with_optics(output(RawColorSpace::Bt709, RawGamma::Bt709), true, true),
        with_lens,
        &[1],
        on_request,
        true,
    );
    compare_full(
        &clip,
        "hq, BT.2020 / PQ, illumination and aberration, export optics, decoded ahead",
        &with_optics(output(RawColorSpace::Bt2020, RawGamma::Pq), true, true),
        export,
        &[0, 1, 2],
        Order::Ahead(3),
        true,
    );
    compare_full(&clip, "hq, Cinema Gamut / Canon Log 2, predicted frames", &plain(), default_options, &[0, 1, 2, 5], Order::Predicted, true);
}

#[test]
fn gpu_development_in_quick_quality_is_the_processors_word_for_word() {
    let Some(clip) = open_clip("gpu_development_in_quick_quality_is_the_processors_word_for_word") else { return };
    let default_options = TryOpenOptions::default();
    let with_lens = TryOpenOptions { lens: Some(&clip.lens), use_rendering_calibration: true, ..default_options };
    let quick = |settings: RawDevelopmentSettings| RawDevelopmentSettings { quick_development: true, ..settings };
    let on_request = Order::OnRequest;

    compare_full(&clip, "quick, full size", &quick(plain()), default_options, &[0, 1], on_request, true);
    compare_full(&clip, "quick, full size, rendering calibration", &quick(plain()), with_lens, &[1], on_request, true);
    compare_full(
        &clip,
        "quick, full size, Canon Log 3, 4300 K with shift, ISO 1600, half a stop brighter",
        &quick(RawDevelopmentSettings {
            white_balance: RawWhiteBalanceMode::Custom,
            color_temperature_kelvin: 4300,
            white_balance_shift: 2.0,
            iso_speed: Some(1600),
            brightness_stops: 0.5,
            ..output(RawColorSpace::CinemaGamut, RawGamma::CanonLog3)
        }),
        default_options,
        &[0, 1],
        on_request,
        true,
    );
    compare_full(
        &clip,
        "quick, full size, click white balance",
        &quick(RawDevelopmentSettings {
            white_balance: RawWhiteBalanceMode::Click,
            click_white_balance: Some(RawWhiteBalanceSample::new(0.3, 0.5, 0)),
            ..plain()
        }),
        default_options,
        &[2],
        on_request,
        true,
    );
    // The illumination on the processor before the device, the colour table on the processor after it.
    compare_full(
        &clip,
        "quick, half size, illumination, decoded ahead",
        &quick(with_optics(plain(), true, false)),
        TryOpenOptions { processing_scale: CrxScale::Half, ..with_lens },
        &[0, 1, 2, 3],
        Order::Ahead(6),
        true,
    );
    compare_full(
        &clip,
        "quick, quarter size, BT.2020 / HLG, illumination",
        &quick(with_optics(output(RawColorSpace::Bt2020, RawGamma::Hlg), true, false)),
        TryOpenOptions { processing_scale: CrxScale::Quarter, ..with_lens },
        &[2, 3],
        on_request,
        true,
    );
    compare_full(
        &clip,
        "quick, half size, BT.709 / BT.709",
        &quick(output(RawColorSpace::Bt709, RawGamma::Bt709)),
        TryOpenOptions { processing_scale: CrxScale::Half, ..default_options },
        &[1],
        on_request,
        true,
    );
    compare_full(
        &clip,
        "quick, half size, predicted frames",
        &quick(plain()),
        TryOpenOptions { processing_scale: CrxScale::Half, ..with_lens },
        &[0, 1, 2, 5, 6],
        Order::Predicted,
        true,
    );
}

/// How one frame of the component test is asked for.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Step {
    /// As `CinemaRawPlayback` asks during playback: with a projector and a prediction.
    Play,
    /// A paused render: neither.
    Pause,
    /// As `Play`, and the device fails on the frame.
    Fail,
}

/// The direct CRX components as input of the device developer (`CanDevelopComponents`, kernel
/// `componentsToBayer`): the session of playback is given a projector and a prediction, so its
/// prefetch workers decode component planes and the device writes the mosaic. The projector sees
/// the picture on the device and declines it, so the words come back and are compared with a
/// device session that decodes mosaics and with the processor. Between the playing frames: a
/// paused render, a seek, and a frame the device fails on, which all return to the mosaic.
#[test]
fn gpu_development_from_crx_components_is_the_bayer_roads_word_for_word() {
    let name = "gpu_development_from_crx_components_is_the_bayer_roads_word_for_word";
    let Some(clip) = open_clip(name) else { return };
    // What `CinemaRawPlayback::open_for_playback` opens for this clip.
    let playback =
        TryOpenOptions { lens: Some(&clip.lens), use_rendering_calibration: true, use_parallel_finest_bands: true, ..TryOpenOptions::default() };
    let processors = std::thread::available_parallelism().map_or(1, |count| count.get());
    let steps = [
        (0, Step::Play),
        (1, Step::Play),
        (2, Step::Play),
        (3, Step::Pause),
        (4, Step::Play),
        (5, Step::Play),
        // A seek: neither worker holds the frame.
        (9, Step::Play),
        (10, Step::Fail),
        // The developer is unusable after the failure, as in the C#: the processor develops.
        (11, Step::Play),
    ];
    let cases = [
        ("Cinema Gamut / Canon Log 2", plain()),
        ("BT.709 / BT.709, illumination and aberration", with_optics(output(RawColorSpace::Bt709, RawGamma::Bt709), true, true)),
    ];
    for (case, settings) in cases {
        let open = |use_cpu: bool| {
            let _scope = ProcessorScope::new(use_cpu);
            CinemaRawFullDevelopmentSession::try_open(&clip.source, &settings, &clip.none, playback)
                .unwrap()
                .unwrap_or_else(|| panic!("{name}, {case}: no session"))
        };
        let mut processor = open(true);
        let mut bayer = open(false);
        let mut components = open(false);
        let mut against_bayer = Count::default();
        let mut against_processor = Count::default();
        let mut expected_component_frames = 0;
        let mut device_lost = false;
        let mut looked_ahead = 0;
        for (frame, step) in steps {
            processor.try_develop(frame, &clip.none, false, false, None, None).unwrap().expect("a frame of the processor");
            bayer.try_develop(frame, &clip.none, false, false, None, None).unwrap().expect("a frame from the mosaic");
            assert!(bayer.last_development_used_cuda(), "{name}, {case}: frame {frame}, the mosaic session did not use the device");

            if step == Step::Fail {
                assert!(components.fail_next_device_frame_for_test(), "{name}, {case}: no device developer to fail");
            }

            let mut offered = false;
            let mut decline = |input: crate::gpu::ProjectionInput<'_>| {
                offered |= matches!(input, crate::gpu::ProjectionInput::Resident(_));
                false
            };
            let mut predict = |index: i64| Some(index + 1);
            let output = if step == Step::Pause {
                components.try_develop_for_output(frame, &clip.none, false, false, None, None, None)
            } else {
                components.try_develop_for_output(frame, &clip.none, false, false, Some(&mut predict), None, Some(&mut decline))
            };
            assert!(matches!(output.unwrap(), Some(DevelopedOutput::Pixels(_))), "{name}, {case}: frame {frame} was not developed");

            let from_components = step == Step::Play && !device_lost;
            device_lost |= step == Step::Fail;
            expected_component_frames += i64::from(from_components);
            assert_eq!(
                expected_component_frames,
                components.component_developed_frames(),
                "{name}, {case}: frame {frame} ({step:?}), frames developed from components"
            );
            assert_eq!(from_components, offered, "{name}, {case}: frame {frame} ({step:?}), the picture on the device was offered");
            assert_eq!(
                !device_lost,
                components.last_development_used_cuda(),
                "{name}, {case}: frame {frame} ({step:?}), last_development_used_cuda"
            );
            // The second prefetch worker is made on 16 processors, as in the C#.
            assert_eq!(
                from_components && processors >= 16,
                components.has_two_frame_lookahead(),
                "{name}, {case}: frame {frame} ({step:?}), has_two_frame_lookahead on {processors} processors"
            );
            looked_ahead += usize::from(components.has_two_frame_lookahead());
            against_bayer.add(bayer.developed_for_test().iter().copied(), components.developed_for_test().iter().copied());
            against_processor.add(processor.developed_for_test().iter().copied(), components.developed_for_test().iter().copied());
        }

        println!(
            "gpu development | components, {case} | frames from components {expected_component_frames} of {} | \
             frames with the two-frame look-ahead {looked_ahead} ({processors} processors)",
            steps.len()
        );
        against_bayer.report(&format!("components against the mosaic on the device, {case}"));
        against_processor.report(&format!("components against the processor, {case}"));
        assert_eq!(0, against_bayer.differing, "{name}, {case}: the component road differs from the mosaic road");
        assert_eq!(0, against_processor.differing, "{name}, {case}: the component road differs from the processor");
    }
}

/// Sets an environment variable for as long as it lives. The tests that read the variable hold the
/// lock of `raw_color_tables::test_state` like this one.
struct Variable {
    name: &'static str,
    previous: Option<String>,
}

impl Variable {
    fn set(name: &'static str, value: &str) -> Variable {
        let previous = std::env::var(name).ok();
        std::env::set_var(name, value);
        Variable { name, previous }
    }
}

impl Drop for Variable {
    fn drop(&mut self) {
        match &self.previous {
            Some(previous) => std::env::set_var(self.name, previous),
            None => std::env::remove_var(self.name),
        }
    }
}

#[test]
fn gpu_development_leaves_to_the_processor_what_the_csharp_leaves_to_it() {
    let Some(clip) = open_clip("gpu_development_leaves_to_the_processor_what_the_csharp_leaves_to_it") else { return };
    let default_options = TryOpenOptions::default();
    let with_lens = TryOpenOptions { lens: Some(&clip.lens), use_rendering_calibration: true, ..default_options };
    let on_request = Order::OnRequest;

    // The detail stages run on the processor only.
    compare_full(
        &clip,
        "hq, sharpening (processor)",
        &RawDevelopmentSettings { sharpness_enabled: true, sharpness_strength: 5, ..plain() },
        with_lens,
        &[1],
        on_request,
        false,
    );
    compare_full(&clip, "hq, noise reduction (processor)", &RawDevelopmentSettings { noise_reduction: 1, ..plain() }, with_lens, &[1], on_request, false);

    {
        // `DOUBLEFISH_CUDA_OPTICS=0`: a frame with an optical correction is developed on the processor;
        // one without is developed on the device and its colour table applied on the processor.
        let _variable = Variable::set(CUDA_OPTICS_VARIABLE, "0");
        compare_full(
            &clip,
            "hq, BT.709 / BT.709, illumination and aberration, DOUBLEFISH_CUDA_OPTICS=0 (processor)",
            &with_optics(output(RawColorSpace::Bt709, RawGamma::Bt709), true, true),
            with_lens,
            &[1],
            on_request,
            false,
        );
        compare_full(
            &clip,
            "hq, BT.709 / BT.709, DOUBLEFISH_CUDA_OPTICS=0 (device, table on the processor)",
            &output(RawColorSpace::Bt709, RawGamma::Bt709),
            with_lens,
            &[1],
            on_request,
            true,
        );
    }

    // The session of the stabilization analysis (`fuseCudaCameraMatrix`): the C# with CUDA contracts the
    // products of the camera matrix there, so the device is not used unless that arithmetic is asked for.
    let stabilization = TryOpenOptions { fuse_cuda_camera_matrix: true, ..default_options };
    compare_full(&clip, "hq, camera matrix fused for the stabilization (processor)", &plain(), stabilization, &[0], on_request, false);

    // Asked for, the device develops it, and the words are those of the fused kernel: the difference
    // to the processor is measured here, not required to be zero.
    let mut processor = {
        let _scope = ProcessorScope::new(true);
        CinemaRawFullDevelopmentSession::try_open(&clip.source, &plain(), &clip.none, stabilization).unwrap().expect("a session")
    };
    let mut device = CinemaRawFullDevelopmentSession::try_open(&clip.source, &plain(), &clip.none, stabilization).unwrap().expect("a session");
    device.take_device_arithmetic_roads();
    let (_, used_cuda) = processor.try_develop_reporting(0, &clip.none).unwrap().expect("a frame");
    assert!(!used_cuda);
    let (_, used_cuda) = device.try_develop_reporting(0, &clip.none).unwrap().expect("a frame");
    assert!(used_cuda, "the fused road was asked for");
    assert_eq!(1, device.device_developed_frames());
    let mut count = Count::default();
    count.add(processor.developed_for_test().iter().copied(), device.developed_for_test().iter().copied());
    count.report("hq, camera matrix fused, asked for with DOUBLEFISH_GPU_ARITHMETIC (a different arithmetic by design)");
}

#[test]
fn gpu_development_time_of_a_full_size_frame() {
    let Some(clip) = open_clip("gpu_development_time_of_a_full_size_frame") else { return };
    let with_lens = TryOpenOptions { lens: Some(&clip.lens), use_rendering_calibration: true, ..TryOpenOptions::default() };
    const FRAMES: std::ops::RangeInclusive<i64> = 1..=4;
    let cases = [
        ("hq, Cinema Gamut / Canon Log 2", plain()),
        ("hq, BT.709 / BT.709 with illumination and aberration", with_optics(output(RawColorSpace::Bt709, RawGamma::Bt709), true, true)),
        ("quick, full size", RawDevelopmentSettings { quick_development: true, ..plain() }),
    ];
    for (name, settings) in cases {
        let mut milliseconds = [0.0_f64; 2];
        let mut handed_over = Duration::ZERO;
        let mut back = Duration::ZERO;
        for (index, use_cpu) in [true, false].into_iter().enumerate() {
            let _scope = ProcessorScope::new(use_cpu);
            let mut session =
                CinemaRawFullDevelopmentSession::try_open(&clip.source, &settings, &clip.none, with_lens).unwrap().expect("a session");
            // The first frame builds the recipe and the tables and opens the kernels.
            session.try_develop(0, &clip.none, false, false, None, None).unwrap().expect("a frame");
            let start = Instant::now();
            for frame in FRAMES {
                session.try_develop(frame, &clip.none, false, false, None, None).unwrap().expect("a frame");
                assert_eq!(!use_cpu, session.last_development_used_cuda());
                if let Some(times) = session.last_device_times().filter(|_| !use_cpu) {
                    handed_over += times.0;
                    back += times.1;
                }
            }

            milliseconds[index] = start.elapsed().as_secs_f64() * 1000.0 / FRAMES.count() as f64;
        }

        let frames = FRAMES.count() as f64;
        println!(
            "gpu development time | {name} | per frame with the decoder: processor {:.0} ms, device {:.0} ms | of the device frame: \
             handed to the device after {:.0} ms, picture back after {:.0} ms",
            milliseconds[0],
            milliseconds[1],
            handed_over.as_secs_f64() * 1000.0 / frames,
            back.as_secs_f64() * 1000.0 / frames,
        );
    }
}
