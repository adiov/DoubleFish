//! Not a port of a C# test file: the Cinema RAW Light sessions of this folder against the C# on a
//! real clip.
//!
//! The reference engine develops frames of a clip with the
//! C# sessions on the processor (`CudaProgram.ProcessorScope(useCpu: true)`) and writes one line per
//! case: name with the picture size, SHA-256 of the samples, byte count. This test runs the same
//! cases and compares the lines.
//!
//! It runs only when `DOUBLEFISH_TEST_R5C_CLIP` names the clip the oracle was run on and the
//! oracle's `expected.txt` is there (it develops some twenty 8K frames); otherwise it prints a note
//! and returns.

use std::path::{Path, PathBuf};

use doublefish_crx::CrxScale;
use sha2::{Digest, Sha256};

use crate::api::{
    BuiltInColorTransform, CinemaRawPreviewScale, ColorTransform, ConversionSettings, FactoryLensModel, LensMaskMode, MediaInfo,
    ProjectionMode, RawColorSpace, RawDevelopmentSettings, RawGamma, RawWhiteBalanceMode, RawWhiteBalanceSample, TheaterCrop,
    VideoOutputLayout,
};
use crate::calibration::{calibrated_settings, clip_calibration};
use crate::color::raw_color_tables;
use crate::ffmpeg::cinema_raw_development_session::{self, CinemaRawDevelopmentSession};
use crate::ffmpeg::cinema_raw_full_development_session::{CinemaRawFullDevelopmentSession, TryOpenOptions};
use crate::ffmpeg::cinema_raw_playback::CinemaRawPlayback;
use crate::ffmpeg::media_probe;
use crate::ffmpeg::Result;
use crate::{CancellationToken, TimeSpan};

const CLIP_VARIABLE: &str = "DOUBLEFISH_TEST_R5C_CLIP";

fn expected_path() -> Option<PathBuf> {
    let path = crate::support::test_support::reference_dir()?.join("ffmpeg-raw/expected.txt");
    path.is_file().then_some(path)
}

fn line(name: &str, bytes: &[u8]) -> String {
    let hash: String = Sha256::digest(bytes).iter().map(|byte| format!("{byte:02X}")).collect();
    format!("{name} {hash} {}", bytes.len())
}

fn words_as_bytes(words: &[u16]) -> Vec<u8> {
    words.iter().flat_map(|word| word.to_le_bytes()).collect()
}

struct Cases {
    source: MediaInfo,
    lens: FactoryLensModel,
    none: CancellationToken,
    lines: Vec<String>,
}

impl Cases {
    fn add(&mut self, line: String) {
        println!("{line}");
        self.lines.push(line);
    }

    #[allow(clippy::too_many_arguments)]
    fn full(&mut self, name: &str, settings: RawDevelopmentSettings, frame: i64, options: TryOpenOptions<'_>, ahead: Option<i64>) {
        let outcome = (|| -> Result<String> {
            let Some(mut session) = CinemaRawFullDevelopmentSession::try_open(&self.source, &settings, &self.none, options)? else {
                return Ok(format!("{name} null"));
            };
            if let Some(end) = ahead {
                session.expect_frames_in_order(end, crate::ffmpeg::cinema_raw_decode_ahead::FRAMES_IN_FLIGHT);
            }

            let first = if ahead.is_none() { frame } else { 0 };
            let (width, height) = (session.width(), session.height());
            let mut result = format!("{name} nodev");
            for index in first..=frame {
                let developed = session.try_develop(index, &self.none, false, false, None, None)?;
                if index == frame {
                    if let Some(developed) = developed {
                        result = line(&format!("{name}:{width}x{height}"), &words_as_bytes(developed));
                    }
                }
            }

            Ok(result)
        })();
        self.add(outcome.unwrap_or_else(|error| format!("{name} error {error}")));
    }

    #[allow(clippy::too_many_arguments)]
    fn dev(&mut self, name: &str, settings: RawDevelopmentSettings, color: ColorTransform, width: i32, height: i32, frame: i64, end: Option<i64>) {
        let outcome = (|| -> Result<String> {
            let mut raw =
                CinemaRawDevelopmentSession::new(&self.source, &settings, &color, width, height, false, Some(&self.lens), None, false)?;
            raw.use_rendering_calibration = true;
            raw.end_of_frames_in_order = end;
            let mut planar = cinema_raw_development_session::allocate_frame(width, height)?;
            raw.read_planar_frame(frame, &mut planar, &self.none)?;
            Ok(line(name, &planar))
        })();
        self.add(outcome.unwrap_or_else(|error| format!("{name} error {error}")));
    }

    fn play(&mut self, name: &str, open: impl FnOnce(&MediaInfo) -> Result<CinemaRawPlayback>, seconds: f64) {
        let outcome = (|| -> Result<String> {
            let mut playback = open(&self.source)?;
            let (width, height) = (playback.width(), playback.height());
            let rgb = playback.render(TimeSpan::from_seconds(seconds), &self.none)?;
            Ok(line(&format!("{name}:{width}x{height}"), rgb))
        })();
        self.add(outcome.unwrap_or_else(|error| format!("{name} error {error}")));
    }
}

#[test]
fn the_sessions_develop_the_frames_the_csharp_develops() {
    let Some(clip) = crate::support::test_support::file_text(CLIP_VARIABLE) else {
        println!("the_sessions_develop_the_frames_the_csharp_develops skipped: {CLIP_VARIABLE} names no clip.");
        return;
    };
    let Some(expected_path) = expected_path() else {
        println!("the_sessions_develop_the_frames_the_csharp_develops skipped: the oracle has not been run.");
        return;
    };

    // The oracle runs with the shipped colour model beside it; the tests keep that model out
    // (`test_state`), so this one names the repository's copy for its duration.
    let model = Path::new(env!("CARGO_MANIFEST_DIR")).join("assets").join(raw_color_tables::COLOUR_MODEL_FILE_NAME);
    if !model.is_file() {
        println!("the_sessions_develop_the_frames_the_csharp_develops skipped: the shipped colour model is missing.");
        return;
    }

    let _state = raw_color_tables::test_state::exclusive();
    let _saved = raw_color_tables::test_state::SavedChoice::save();
    raw_color_tables::set_explicit_colour_model_path(Some(&model.to_string_lossy())).unwrap();

    let none = CancellationToken::none();
    let source = media_probe::probe(&clip, &none).unwrap();
    let lens = clip_calibration::read(&clip, &source, &none).unwrap().model.unwrap();
    let mut cases = Cases { source: source.clone(), lens: lens.clone(), none: none.clone(), lines: Vec::new() };
    let default_options = TryOpenOptions::default();
    let rendering = TryOpenOptions { use_rendering_calibration: true, ..default_options };
    let with_lens = TryOpenOptions { lens: Some(&lens), ..rendering };

    cases.full("hq-default", RawDevelopmentSettings::default(), 0, default_options, None);
    cases.full("hq-default-rendering", RawDevelopmentSettings::default(), 1, rendering, None);
    cases.full(
        "hq-709-detail",
        RawDevelopmentSettings {
            color_space: RawColorSpace::Bt709,
            gamma: RawGamma::Bt709,
            correct_peripheral_illumination: true,
            correct_chromatic_aberration: true,
            sharpness_enabled: true,
            sharpness_strength: 5,
            noise_reduction: 1,
            ..RawDevelopmentSettings::default()
        },
        1,
        with_lens,
        None,
    );
    cases.full(
        "hq-2020-pq-export",
        RawDevelopmentSettings {
            color_space: RawColorSpace::Bt2020,
            gamma: RawGamma::Pq,
            correct_peripheral_illumination: true,
            correct_chromatic_aberration: true,
            ..RawDevelopmentSettings::default()
        },
        5,
        TryOpenOptions { export_optics: true, ..with_lens },
        Some(8),
    );
    cases.full(
        "quick-quarter-hlg",
        RawDevelopmentSettings {
            quick_development: true,
            color_space: RawColorSpace::Bt2020,
            gamma: RawGamma::Hlg,
            correct_peripheral_illumination: true,
            ..RawDevelopmentSettings::default()
        },
        2,
        TryOpenOptions { processing_scale: CrxScale::Quarter, ..with_lens },
        None,
    );
    cases.full(
        "quick-half-ahead",
        RawDevelopmentSettings { quick_development: true, correct_peripheral_illumination: true, ..RawDevelopmentSettings::default() },
        3,
        TryOpenOptions { processing_scale: CrxScale::Half, ..with_lens },
        Some(6),
    );
    cases.full(
        "quick-full-custom",
        RawDevelopmentSettings {
            quick_development: true,
            gamma: RawGamma::CanonLog3,
            white_balance: RawWhiteBalanceMode::Custom,
            color_temperature_kelvin: 4300,
            white_balance_shift: 2.0,
            iso_speed: Some(1600),
            brightness_stops: 0.5,
            ..RawDevelopmentSettings::default()
        },
        0,
        default_options,
        None,
    );
    cases.full(
        "hq-click-dci",
        RawDevelopmentSettings {
            color_space: RawColorSpace::DciP3,
            gamma: RawGamma::Dci,
            white_balance: RawWhiteBalanceMode::Click,
            click_white_balance: Some(RawWhiteBalanceSample::new(0.3, 0.5, 0)),
            brightness_stops: -1.0,
            ..RawDevelopmentSettings::default()
        },
        2,
        default_options,
        None,
    );

    cases.dev("dev-hq-2048", RawDevelopmentSettings::default(), ColorTransform::none(), 2048, 1080, 1, None);
    cases.dev(
        "dev-hq-lut-1000",
        RawDevelopmentSettings::default(),
        ColorTransform::from_built_in(BuiltInColorTransform::CanonLog2CinemaGamutToRec709),
        1000,
        527,
        1,
        None,
    );
    cases.dev(
        "dev-hq-full-ahead",
        RawDevelopmentSettings { color_space: RawColorSpace::Bt709, gamma: RawGamma::WideDr, ..RawDevelopmentSettings::default() },
        ColorTransform::none(),
        source.width,
        source.height,
        0,
        Some(4),
    );
    cases.dev(
        "dev-quick-half",
        RawDevelopmentSettings { quick_development: true, ..RawDevelopmentSettings::default() },
        ColorTransform::none(),
        1024,
        540,
        2,
        None,
    );

    let calibrated = calibrated_settings::create(&source, &lens, ProjectionMode::Precise).unwrap();
    let quick = RawDevelopmentSettings { quick_development: true, ..RawDevelopmentSettings::default() };
    let with_raw =
        |raw_development: &RawDevelopmentSettings| ConversionSettings { raw_development: Some(raw_development.clone()), ..calibrated.clone() };
    let quick_settings = with_raw(&quick);
    let hq_settings = with_raw(&RawDevelopmentSettings::default());
    cases.play("play-fixed-quarter", |source| CinemaRawPlayback::open_fixed_quarter_projection(source, &quick_settings, None), 0.1);
    cases.play("play-precise-1024", |source| CinemaRawPlayback::open(source, &hq_settings, 1024, false), 0.0);
    cases.play(
        "play-precise-quarter",
        |source| CinemaRawPlayback::open_at_scale(source, &quick_settings, 2048, false, CinemaRawPreviewScale::Quarter, None),
        0.05,
    );
    cases.play(
        "play-fisheye-quarter",
        |source| CinemaRawPlayback::open_at_scale(source, &quick_settings, 1024, true, CinemaRawPreviewScale::Quarter, None),
        0.0,
    );
    cases.play(
        "play-fisheye-full-hq",
        |source| CinemaRawPlayback::open_at_scale(source, &hq_settings, 2048, true, CinemaRawPreviewScale::Full, None),
        0.0,
    );
    cases.play(
        "play-fisheye-native-packing",
        |source| CinemaRawPlayback::open_at_scale(source, &quick_settings, 4096, true, CinemaRawPreviewScale::Half, None),
        0.0,
    );
    cases.play(
        "play-native-viewer",
        |source| CinemaRawPlayback::open_native_fisheye_viewer(source, &hq_settings, 1600, CinemaRawPreviewScale::Full, None, false),
        0.0,
    );
    cases.play(
        "play-theater",
        |source| {
            CinemaRawPlayback::open_theater(
                source,
                &quick_settings,
                1024,
                VideoOutputLayout::StereoTheater,
                TheaterCrop::Wide,
                CinemaRawPreviewScale::Quarter,
                None,
            )
        },
        0.0,
    );
    let pause_settings = ConversionSettings {
        output_eye_size_pixels: 4096,
        lens_mask: LensMaskMode::Feathered,
        raw_development: Some(RawDevelopmentSettings {
            color_space: RawColorSpace::Bt709,
            gamma: RawGamma::Bt709,
            correct_peripheral_illumination: true,
            correct_chromatic_aberration: true,
            ..RawDevelopmentSettings::default()
        }),
        ..calibrated.clone()
    };
    cases.play("play-pause-8k", |source| CinemaRawPlayback::open_for_native_precise_pause(source, &pause_settings, 8192, None), 0.0);

    let capabilities = RawDevelopmentSettings::get_capabilities_for_lens(&source, Some(&lens), &none).unwrap();
    cases.add(format!(
        "capabilities {} {} {} {} {} {} {} {} {} {}",
        capabilities.available,
        capabilities.uses_reference_developer,
        capabilities.quick_development,
        capabilities.chromatic_aberration,
        capabilities.peripheral_illumination,
        capabilities.wide_dr,
        capabilities.click_white_balance,
        capabilities.custom_iso,
        capabilities.sharpness,
        capabilities.noise_reduction
    ));
    let can_open = CinemaRawPlayback::can_open_fixed_quarter_projection(&source, &quick_settings, None, &none).unwrap();
    cases.add(format!("can-open-fixed-quarter {can_open}"));

    // The single stages of the two combined cases above.
    let r709 = RawDevelopmentSettings { color_space: RawColorSpace::Bt709, gamma: RawGamma::Bt709, ..RawDevelopmentSettings::default() };
    let sharp = |settings: &RawDevelopmentSettings| RawDevelopmentSettings { sharpness_enabled: true, sharpness_strength: 5, ..settings.clone() };
    let noise = |settings: &RawDevelopmentSettings| RawDevelopmentSettings { noise_reduction: 1, ..settings.clone() };
    let optics = |settings: &RawDevelopmentSettings| RawDevelopmentSettings {
        correct_peripheral_illumination: true,
        correct_chromatic_aberration: true,
        ..settings.clone()
    };
    let plain = RawDevelopmentSettings::default();
    cases.full("b1-709", r709.clone(), 1, with_lens, None);
    cases.full("b2-sharp", sharp(&plain), 1, with_lens, None);
    cases.full("b3-nr", noise(&plain), 1, with_lens, None);
    cases.full("b4-709-sharp", sharp(&r709), 1, with_lens, None);
    cases.full("b5-709-nr", noise(&r709), 1, with_lens, None);
    cases.full("b6-optics-sharp", sharp(&optics(&plain)), 1, with_lens, None);
    cases.full("b7-optics-nr", noise(&optics(&plain)), 1, with_lens, None);
    cases.full("b8-709-optics", optics(&r709), 1, with_lens, None);
    let click = RawDevelopmentSettings {
        white_balance: RawWhiteBalanceMode::Click,
        click_white_balance: Some(RawWhiteBalanceSample::new(0.3, 0.5, 0)),
        ..RawDevelopmentSettings::default()
    };
    let dci = RawDevelopmentSettings { color_space: RawColorSpace::DciP3, gamma: RawGamma::Dci, ..RawDevelopmentSettings::default() };
    cases.full("c1-click", click.clone(), 2, default_options, None);
    cases.full("c2-dci", dci.clone(), 2, default_options, None);
    cases.full("c3-dark", RawDevelopmentSettings { brightness_stops: -1.0, ..RawDevelopmentSettings::default() }, 2, default_options, None);
    cases.full("c4-dci-dark", RawDevelopmentSettings { brightness_stops: -1.0, ..dci }, 2, default_options, None);
    cases.full("c5-click-quick", RawDevelopmentSettings { quick_development: true, ..click }, 2, default_options, None);

    {
        // The playback prefetch: frames 0, 1, 2, then a jump to 5 (a wrong guess), then 6.
        let quick_half = RawDevelopmentSettings { quick_development: true, ..RawDevelopmentSettings::default() };
        let mut session = CinemaRawFullDevelopmentSession::try_open(
            &source,
            &quick_half,
            &none,
            TryOpenOptions { processing_scale: CrxScale::Half, ..with_lens },
        )
        .unwrap()
        .expect("a session");
        for frame in [0, 1, 2, 5, 6] {
            let mut predict = |index: i64| Some(index + 1);
            let developed = session.try_develop(frame, &none, false, false, Some(&mut predict), None).unwrap().expect("a developed frame");
            let developed_line = line(&format!("predict-{frame}"), &words_as_bytes(developed));
            cases.add(developed_line);
        }
    }

    let expected: Vec<String> = std::fs::read_to_string(expected_path).unwrap().lines().map(str::to_string).collect();
    let differences: Vec<String> = expected
        .iter()
        .zip(&cases.lines)
        .filter(|(expected, actual)| expected != actual)
        .map(|(expected, actual)| format!("expected {expected}\n  actual {actual}"))
        .collect();
    assert!(differences.is_empty(), "{} of {} cases differ:\n{}", differences.len(), expected.len(), differences.join("\n"));
    assert_eq!(expected.len(), cases.lines.len());
}
