//! Port of the C# tests of the colour model (`tests/DoubleFish.Core.Tests/Color`).
//!
//! The colour model is chosen by the engine-wide switch, so these tests share the state of
//! the `RawColorTables` tests (the xUnit collection `RawColorTablesCollection` in the C#): each
//! holds `raw_color_tables::test_state::exclusive`.
//!
//! `RawParallaxReusesLocalFitsOnlyWithTheSameApplicableModel` needs corrections
//! (`AutomaticParallax.GetAnalysisVersion` and `CanRestoreAnalysisVersion`); it is at the end of
//! the file and compiled with that module.
//!
//! Not ported:
//! - `TheCommandLineChoosesTheColourModelAndItsFile` tests `DoubleFish.Cli` (`GlobalOptions.Apply`),
//!   which is the crate `doublefish-cli`.

use std::sync::{Arc, RwLockWriteGuard};

use super::temporary_directory::TemporaryDirectory;
use crate::api::{RawColorSpace, RawGamma};
use crate::color::numeric::clamp_f32;
use crate::color::colour_model::ColourModel;
use crate::color::raw_color_tables::test_state::{self, SavedChoice};
use crate::color::raw_color_tables::{self, RawColorTableSource};
use crate::color::raw_profile_lut::RawProfileLut;

const LAYOUT: i32 = 3;
const INPUTS: usize = ColourModel::INPUTS;

/// The constructor of the C# test class: tables built in these tests are not kept in the user's own cache.
fn set_up() -> RwLockWriteGuard<'static, ()> {
    let state = test_state::exclusive();
    ColourModel::set_cache_directory(None);
    state
}

/// One layer of a network in a model file: the C# `(float[,] Weights, float[] Biases)`, the weights
/// input by input.
#[derive(Clone)]
struct Layer {
    from: usize,
    to: usize,
    weights: Vec<f32>,
    biases: Vec<f32>,
}

impl Layer {
    /// `(new float[from, to], biases)`.
    fn new(from: usize, to: usize, biases: &[f32]) -> Layer {
        Layer { from, to, weights: vec![0.0; from * to], biases: biases.to_vec() }
    }

    /// `weights[input, output] = value`.
    fn with(mut self, input: usize, output: usize, value: f32) -> Layer {
        self.weights[input * self.to + output] = value;
        self
    }
}

/// The optional arguments of the C# `Model`.
struct ModelOptions<'a> {
    keeper: Option<&'a [Layer]>,
    layout: i32,
    second: Option<&'a [Layer]>,
    half: bool,
}

impl Default for ModelOptions<'_> {
    fn default() -> Self {
        ModelOptions { keeper: None, layout: LAYOUT, second: None, half: false }
    }
}

/// `(Half)value`: the nearest half-precision number, ties to even.
fn f32_to_half(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exponent = ((bits >> 23) & 0xff) as i32;
    let mantissa = bits & 0x7f_ffff;
    if exponent == 0xff {
        return sign | 0x7c00 | if mantissa != 0 { 0x200 } else { 0 };
    }

    let unbiased = exponent - 127;
    if unbiased > 15 {
        return sign | 0x7c00;
    }
    if unbiased >= -14 {
        let mut half = (((unbiased + 15) as u32) << 10) | (mantissa >> 13);
        let rest = mantissa & 0x1fff;
        if rest > 0x1000 || (rest == 0x1000 && half & 1 == 1) {
            half += 1;
        }
        return sign | half as u16;
    }
    if unbiased < -25 {
        return sign;
    }

    let full = mantissa | 0x80_0000;
    let shift = (-14 - unbiased) as u32 + 13;
    let mut half = full >> shift;
    let rest = full & ((1 << shift) - 1);
    let halfway = 1 << (shift - 1);
    if rest > halfway || (rest == halfway && half & 1 == 1) {
        half += 1;
    }
    sign | half as u16
}

/// The formula table of a profile, whatever the engine-wide choice is.
fn formula_table(color_space: RawColorSpace, gamma: RawGamma) -> Arc<RawProfileLut> {
    let source = raw_color_tables::source();
    raw_color_tables::set_source(RawColorTableSource::Formulas);
    let table = RawProfileLut::for_r5c_output(color_space, gamma, false);
    raw_color_tables::set_source(source);
    table.unwrap()
}

fn formulas(color_space: RawColorSpace, gamma: RawGamma) -> Vec<u16> {
    formula_table(color_space, gamma).worker_tables().0.to_vec()
}

fn with_source(model_path: Option<&str>, test: impl FnOnce()) {
    let _saved = SavedChoice::save();
    raw_color_tables::set_explicit_colour_model_path(model_path).unwrap();
    raw_color_tables::set_source(RawColorTableSource::ColourModel);
    test();
}

type Deltas<'a> = &'a [(u16, i16, i16, i16)];

fn with_residuals(model: &[u8], profiles: &[(i32, i32, Deltas<'_>)]) -> Vec<u8> {
    let mut bytes = model.to_vec();
    bytes.extend_from_slice(&0x3144_5352_u32.to_le_bytes());
    bytes.extend_from_slice(&(profiles.len() as i32).to_le_bytes());
    for (gamut, curve, deltas) in profiles {
        bytes.extend_from_slice(&gamut.to_le_bytes());
        bytes.extend_from_slice(&curve.to_le_bytes());
        bytes.extend_from_slice(&(deltas.len() as i32).to_le_bytes());
        for (node, red, green, blue) in *deltas {
            bytes.extend_from_slice(&node.to_le_bytes());
            bytes.extend_from_slice(&red.to_le_bytes());
            bytes.extend_from_slice(&green.to_le_bytes());
            bytes.extend_from_slice(&blue.to_le_bytes());
        }
    }
    bytes
}

/// A model file: the formula tables it was made with, each as its gamut, its curve and its probes; then the
/// correctors and, when given, the keeper. A network's layers store their weights input by input, then the biases.
fn model(tables: &[(RawColorSpace, RawGamma)], corrector: &[Layer], options: ModelOptions<'_>) -> Vec<u8> {
    let mut bytes = Vec::new();
    bytes.extend_from_slice(&0x314D_4344_u32.to_le_bytes());
    bytes.extend_from_slice(&options.layout.to_le_bytes());
    bytes.extend_from_slice(&(if options.half { 2_i32 } else { 4 }).to_le_bytes());
    bytes.extend_from_slice(&(tables.len() as i32).to_le_bytes());
    for (space, gamma) in tables {
        let (gamut, curve) = ColourModel::profile(*space, *gamma).unwrap();
        bytes.extend_from_slice(&gamut.to_le_bytes());
        bytes.extend_from_slice(&curve.to_le_bytes());
        for probe in ColourModel::probes(&formulas(*space, *gamma)) {
            bytes.extend_from_slice(&probe.to_le_bytes());
        }
    }

    let mut networks: Vec<(&[Layer], bool)> = vec![(corrector, false)];
    if let Some(second) = options.second {
        networks.push((second, false));
    }
    bytes.extend_from_slice(&(networks.len() as i32).to_le_bytes());
    if let Some(keeper) = options.keeper {
        networks.push((keeper, true));
    }
    for (network, is_keeper) in networks {
        if is_keeper {
            bytes.extend_from_slice(&1_i32.to_le_bytes());
        }

        bytes.extend_from_slice(&(network.len() as i32).to_le_bytes());
        for layer in network {
            bytes.extend_from_slice(&(layer.from as i32).to_le_bytes());
            bytes.extend_from_slice(&(layer.to as i32).to_le_bytes());
            for value in layer.weights.iter().chain(&layer.biases) {
                if options.half {
                    bytes.extend_from_slice(&f32_to_half(*value).to_le_bytes());
                } else {
                    bytes.extend_from_slice(&value.to_le_bytes());
                }
            }
        }
    }

    if options.keeper.is_none() {
        bytes.extend_from_slice(&0_i32.to_le_bytes());
    }

    bytes
}

fn load(path: &str) -> ColourModel {
    ColourModel::try_load(path).expect("the file is a model")
}

fn correct(model: &ColourModel, nodes: &[u16], color_space: RawColorSpace, gamma: RawGamma) -> Option<Vec<u16>> {
    model.correct(nodes, color_space, gamma).unwrap()
}

/// `Assert.InRange(value, -1.5f, 1.5f)`.
#[track_caller]
fn assert_within_one_and_a_half(value: f32) {
    assert!((-1.5..=1.5).contains(&value), "{value}");
}

#[test]
fn without_a_model_file_the_model_source_is_the_formulas() {
    let _state = set_up();
    let directory = TemporaryDirectory::new();
    with_source(Some(&directory.file_text("missing.bin")), || {
        assert!(!raw_color_tables::colour_model_available());
        let corrected = RawProfileLut::for_r5c_output(RawColorSpace::Bt709, RawGamma::Bt709, true).unwrap();
        raw_color_tables::set_source(RawColorTableSource::Formulas);
        assert!(Arc::ptr_eq(&RawProfileLut::for_r5c_output(RawColorSpace::Bt709, RawGamma::Bt709, false).unwrap(), &corrected));
    });
}

#[test]
fn a_model_adds_its_correction_to_the_formulas_at_every_node() {
    let _state = set_up();
    let directory = TemporaryDirectory::new();
    let path = directory.file_text("model.bin");
    // The first layer passes the formulas' first channel on, once as it is and once negated; the second adds a
    // tenth of the first to the first channel and the second, which is negative and so leaks through at one
    // hundredth, to the second channel. The third channel only gets a constant.
    let first = Layer::new(INPUTS, 2, &[0.0, 0.0]).with(3, 0, 1.0).with(3, 1, -1.0);
    let second = Layer::new(2, 3, &[0.0, 0.0, 0.01]).with(0, 0, 0.1).with(1, 1, 1.0);
    std::fs::write(
        &path,
        model(&[(RawColorSpace::Bt2020, RawGamma::CanonLog3)], &[first, second], ModelOptions::default()),
    )
    .unwrap();

    with_source(Some(&path), || {
        assert!(raw_color_tables::colour_model_available());
        let corrected = RawProfileLut::for_r5c_output(RawColorSpace::Bt2020, RawGamma::CanonLog3, false).unwrap();
        assert!(!corrected.uses_installed_data());
        assert!(Arc::ptr_eq(
            &corrected,
            &RawProfileLut::for_r5c_output(RawColorSpace::Bt2020, RawGamma::CanonLog3, false).unwrap()
        ));
        // The model was not made with this profile's table, so that one stays as the formulas have it.
        let other = RawProfileLut::for_r5c_output(RawColorSpace::Bt709, RawGamma::CanonLog3, false).unwrap();

        raw_color_tables::set_source(RawColorTableSource::Formulas);
        assert!(Arc::ptr_eq(
            &RawProfileLut::for_r5c_output(RawColorSpace::Bt709, RawGamma::CanonLog3, false).unwrap(),
            &other
        ));
        let formulas = RawProfileLut::for_r5c_output(RawColorSpace::Bt2020, RawGamma::CanonLog3, false).unwrap();
        assert!(!Arc::ptr_eq(&formulas, &corrected));
        assert_eq!(formulas.worker_tables().1, corrected.worker_tables().1);

        let before = formulas.worker_tables().0;
        let after = corrected.worker_tables().0;
        assert_eq!(before.len(), after.len());
        for node in (3 * 5..before.len()).step_by(3 * 997) {
            let a = f32::from(before[node]) / 65535.0;
            assert_within_one_and_a_half(f32::from(after[node]) - clamp_f32(1.1 * a * 65535.0, 0.0, 65535.0));
            assert_within_one_and_a_half(
                f32::from(after[node + 1]) - clamp_f32(f32::from(before[node + 1]) - 0.01 * a * 65535.0, 0.0, 65535.0),
            );
            assert_within_one_and_a_half(
                f32::from(after[node + 2]) - clamp_f32(f32::from(before[node + 2]) + 655.35, 0.0, 65535.0),
            );
        }

        // Greys stay the formulas' own, whatever the model would add.
        for grey in 0..33 {
            let node = (grey * 33 * 33 + grey * 33 + grey) * 3;
            assert_eq!(before[node..node + 3], after[node..node + 3]);
        }
    });
}

#[test]
fn the_default_source_falls_back_to_the_model_and_then_to_the_formulas() {
    let _state = set_up();
    let directory = TemporaryDirectory::new();
    let path = directory.file_text("model.bin");
    std::fs::write(
        &path,
        model(
            &[(RawColorSpace::Bt709, RawGamma::CanonLog3)],
            &[Layer::new(INPUTS, 3, &[0.01, 0.01, 0.01])],
            ModelOptions::default(),
        ),
    )
    .unwrap();
    // `with_source` puts the folder back too (the inner `try`/`finally` of the C#).
    with_source(Some(&path), || {
        // A folder without verified tables: the default order goes on to the model.
        raw_color_tables::set_explicit_directory(Some(&directory.path_text()));
        let formulas = formula_table(RawColorSpace::Bt709, RawGamma::CanonLog3);

        raw_color_tables::set_source(RawColorTableSource::VerifiedTables);
        let automatic = RawProfileLut::for_r5c_output(RawColorSpace::Bt709, RawGamma::CanonLog3, true).unwrap();
        assert!(!automatic.uses_installed_data());
        assert!(!Arc::ptr_eq(&formulas, &automatic));

        raw_color_tables::set_source(RawColorTableSource::ColourModel);
        assert!(Arc::ptr_eq(
            &automatic,
            &RawProfileLut::for_r5c_output(RawColorSpace::Bt709, RawGamma::CanonLog3, true).unwrap()
        ));

        // A profile the model was not made with, and the formulas source, stay with the formulas.
        raw_color_tables::set_source(RawColorTableSource::VerifiedTables);
        assert!(Arc::ptr_eq(
            &formula_table(RawColorSpace::Bt2020, RawGamma::Hlg),
            &RawProfileLut::for_r5c_output(RawColorSpace::Bt2020, RawGamma::Hlg, true).unwrap()
        ));
        raw_color_tables::set_source(RawColorTableSource::Formulas);
        assert!(Arc::ptr_eq(
            &formulas,
            &RawProfileLut::for_r5c_output(RawColorSpace::Bt709, RawGamma::CanonLog3, true).unwrap()
        ));
    });
}

#[test]
fn a_model_made_with_other_formulas_is_not_used() {
    let _state = set_up();
    let directory = TemporaryDirectory::new();
    let nodes = formulas(RawColorSpace::Bt709, RawGamma::CanonLog2);
    let corrector = [Layer::new(INPUTS, 3, &[0.01, 0.01, 0.01])];

    std::fs::write(
        directory.file("same.bin"),
        model(&[(RawColorSpace::Bt709, RawGamma::CanonLog2)], &corrector, ModelOptions::default()),
    )
    .unwrap();
    let same = load(&directory.file_text("same.bin"));
    assert!(correct(&same, &nodes, RawColorSpace::Bt709, RawGamma::CanonLog2).is_some());
    assert!(correct(
        &same,
        &formulas(RawColorSpace::Bt709, RawGamma::CanonLog3),
        RawColorSpace::Bt709,
        RawGamma::CanonLog3
    )
    .is_none());

    // Another machine may round a code differently; that is still the same table.
    let mut rounded = nodes.clone();
    for (index, code) in rounded.iter_mut().enumerate() {
        *code = (i32::from(*code) + (index % 3) as i32).min(65535) as u16;
    }
    assert!(correct(&same, &rounded, RawColorSpace::Bt709, RawGamma::CanonLog2).is_some());

    // Formulas that changed somewhere, here in one of every forty nodes, are not what the model was made with.
    let mut changed = nodes.clone();
    for node in (0..changed.len() / 3).step_by(40) {
        changed[node * 3 + node % 3] ^= 0x0100;
    }
    assert!(correct(&same, &changed, RawColorSpace::Bt709, RawGamma::CanonLog2).is_none());
}

#[test]
fn sparse_residuals_change_only_the_named_profile_and_node() {
    let _state = set_up();
    let directory = TemporaryDirectory::new();
    let profiles = [(RawColorSpace::Bt709, RawGamma::Bt709), (RawColorSpace::Bt2020, RawGamma::Hlg)];
    let bytes = model(&profiles, &[Layer::new(INPUTS, 3, &[1.0, -1.0, 0.0])], ModelOptions::default());
    std::fs::write(directory.file("base.bin"), &bytes).unwrap();
    std::fs::write(directory.file("corrected.bin"), with_residuals(&bytes, &[(0, 2, &[(1, 30, -31, 32)])])).unwrap();

    let baseline = load(&directory.file_text("base.bin"));
    let corrected = load(&directory.file_text("corrected.bin"));
    let bt709 = formulas(RawColorSpace::Bt709, RawGamma::Bt709);
    let mut expected = correct(&baseline, &bt709, RawColorSpace::Bt709, RawGamma::Bt709).unwrap();
    assert!(expected[5] <= u16::MAX - 32);
    expected[5] += 32;

    assert_ne!(baseline.identity(), corrected.identity());
    assert!(Some(&expected) == correct(&corrected, &bt709, RawColorSpace::Bt709, RawGamma::Bt709).as_ref());
    assert_eq!(u16::MAX, expected[3]);
    assert_eq!(0, expected[4]);

    let hlg = formulas(RawColorSpace::Bt2020, RawGamma::Hlg);
    assert!(
        correct(&baseline, &hlg, RawColorSpace::Bt2020, RawGamma::Hlg)
            == correct(&corrected, &hlg, RawColorSpace::Bt2020, RawGamma::Hlg)
    );
}

#[test]
fn malformed_residual_sections_are_refused() {
    let _state = set_up();
    let directory = TemporaryDirectory::new();
    let model = model(
        &[(RawColorSpace::Bt709, RawGamma::Bt709), (RawColorSpace::Bt2020, RawGamma::Hlg)],
        &[Layer::new(INPUTS, 3, &[0.0, 0.0, 0.0])],
        ModelOptions::default(),
    );
    let valid = with_residuals(&model, &[(0, 2, &[(1, 2, 3, 4)])]);
    // The valid section is one (the C# does not check that; the malformed ones are measured against it).
    std::fs::write(directory.file("valid.bin"), &valid).unwrap();
    assert!(ColourModel::try_load(&directory.file_text("valid.bin")).is_some());
    let mut longer = valid.clone();
    longer.push(0);
    let malformed: [Vec<u8>; 9] = [
        valid[..valid.len() - 1].to_vec(),
        longer,
        with_residuals(&model, &[(0, 2, &[(1, 2, 3, 4), (1, 4, 6, 8)])]),
        with_residuals(&model, &[(0, 2, &[(2, 2, 3, 4), (1, 4, 6, 8)])]),
        with_residuals(&model, &[(0, 2, &[(1, 2, 3, 4)]), (0, 2, &[(2, 4, 6, 8)])]),
        with_residuals(&model, &[(2, 8, &[(1, 2, 3, 4)])]),
        with_residuals(&model, &[(0, 2, &[(1123, 2, 3, 4)])]),
        with_residuals(&model, &[(0, 2, &[(35937, 2, 3, 4)])]),
        with_residuals(&model, &[(0, 2, &[])]),
    ];

    for (index, bytes) in malformed.iter().enumerate() {
        let file = directory.file_text(&format!("invalid-{index}.bin"));
        std::fs::write(&file, bytes).unwrap();
        assert!(ColourModel::try_load(&file).is_none(), "invalid-{index}");
    }
}

#[test]
fn a_file_that_is_not_a_model_is_refused() {
    let _state = set_up();
    let directory = TemporaryDirectory::new();
    let tables = [(RawColorSpace::Bt709, RawGamma::CanonLog2)];
    let layer = Layer::new(INPUTS, 3, &[0.0; 3]);
    let good = model(&tables, &[layer.clone()], ModelOptions::default());
    let write = |name: &str, bytes: &[u8]| -> String {
        let file = directory.file_text(name);
        std::fs::write(&file, bytes).unwrap();
        file
    };
    assert!(ColourModel::try_load(&write("good.bin", &good)).is_some());
    assert!(ColourModel::try_load(&directory.file_text("missing.bin")).is_none());

    let layout = model(&tables, &[layer.clone()], ModelOptions { layout: LAYOUT + 1, ..ModelOptions::default() });
    assert!(ColourModel::try_load(&write("layout.bin", &layout)).is_none());

    assert!(ColourModel::try_load(&write("short.bin", &good[..good.len() - 4])).is_none());

    let mut magic = good.clone();
    magic[0] ^= 1;
    assert!(ColourModel::try_load(&write("magic.bin", &magic)).is_none());

    let inputs = model(&tables, &[Layer::new(INPUTS - 1, 3, &[0.0; 3])], ModelOptions::default());
    assert!(ColourModel::try_load(&write("inputs.bin", &inputs)).is_none());

    let outputs = model(&tables, &[Layer::new(INPUTS, 4, &[0.0; 4])], ModelOptions::default());
    assert!(ColourModel::try_load(&write("outputs.bin", &outputs)).is_none());

    // A file that goes on after the keeper is not a model, and a keeper has to be told the corrections.
    let keeper = Layer::new(INPUTS + 3, 3, &[0.0; 3]);
    let pair = model(
        &tables,
        &[layer.clone()],
        ModelOptions { keeper: Some(std::slice::from_ref(&keeper)), ..ModelOptions::default() },
    );
    assert!(ColourModel::try_load(&write("pair.bin", &pair)).is_some());
    let mut long = pair.clone();
    long.extend_from_slice(&[0, 0, 0, 0]);
    assert!(ColourModel::try_load(&write("long.bin", &long)).is_none());
    let untold = model(
        &tables,
        &[layer.clone()],
        ModelOptions { keeper: Some(std::slice::from_ref(&layer)), ..ModelOptions::default() },
    );
    assert!(ColourModel::try_load(&write("untold.bin", &untold)).is_none());
}

#[test]
fn the_keeper_leaves_the_formulas_alone_where_its_output_is_positive() {
    let _state = set_up();
    let directory = TemporaryDirectory::new();
    // The corrector would add 0.01 to every channel. The keeper holds the first channel back in the lower half
    // of the first lattice axis, the second everywhere, the third nowhere. It is also told the correction.
    let keeper = Layer::new(INPUTS + 3, 3, &[0.5, 1.0, -1.0]).with(0, 0, -1.0);
    std::fs::write(
        directory.file("model.bin"),
        model(
            &[(RawColorSpace::Bt709, RawGamma::CanonLog2)],
            &[Layer::new(INPUTS, 3, &[0.01, 0.01, 0.01])],
            ModelOptions { keeper: Some(&[keeper]), ..ModelOptions::default() },
        ),
    )
    .unwrap();
    let model = load(&directory.file_text("model.bin"));

    let before = formulas(RawColorSpace::Bt709, RawGamma::CanonLog2);
    let after = correct(&model, &before, RawColorSpace::Bt709, RawGamma::CanonLog2).unwrap();
    const SIZE: usize = 33;
    for node in (5..SIZE * SIZE * SIZE).step_by(211) {
        if node % (SIZE * SIZE + SIZE + 1) == 0 {
            continue; // A grey, which no model changes.
        }

        let first = node / (SIZE * SIZE);
        let index = node * 3;
        if first < 16 {
            assert_eq!(before[index], after[index]);
        } else if first > 16 {
            assert_within_one_and_a_half(
                f32::from(after[index]) - crate::color::numeric::min_f32(f32::from(before[index]) + 655.35, 65535.0),
            );
        }

        assert_eq!(before[index + 1], after[index + 1]);
        assert_within_one_and_a_half(
            f32::from(after[index + 2]) - crate::color::numeric::min_f32(f32::from(before[index + 2]) + 655.35, 65535.0),
        );
    }
}

#[test]
fn two_correctors_are_averaged_and_the_keeper_sees_where_they_disagree() {
    let _state = set_up();
    let directory = TemporaryDirectory::new();
    // One corrector adds 0.03 to the first channel and 0.02 to the second, the other 0.01 and -0.02. The keeper
    // holds a channel back where the two differ by more than 0.03.
    let first = [Layer::new(INPUTS, 3, &[0.03, 0.02, 0.0])];
    let second = [Layer::new(INPUTS, 3, &[0.01, -0.02, 0.0])];
    let mut keeper = Layer::new(INPUTS + 6, 2 * 3, &[0.0; 6]);
    for channel in 0..3 {
        keeper = keeper.with(INPUTS + channel, channel, 1.0).with(INPUTS + 3 + channel, channel, -1.0);
    }

    // The scale the keeper is told corrections at is 16: 0.03 is 0.48.
    let mut decide = Layer::new(2 * 3, 3, &[-0.48, -0.48, -0.48]);
    for channel in 0..3 {
        decide = decide.with(channel, channel, 1.0);
    }
    std::fs::write(
        directory.file("model.bin"),
        model(
            &[(RawColorSpace::Bt709, RawGamma::CanonLog2)],
            &first,
            ModelOptions { keeper: Some(&[keeper, decide]), second: Some(&second), ..ModelOptions::default() },
        ),
    )
    .unwrap();
    let model = load(&directory.file_text("model.bin"));

    let before = formulas(RawColorSpace::Bt709, RawGamma::CanonLog2);
    let after = correct(&model, &before, RawColorSpace::Bt709, RawGamma::CanonLog2).unwrap();
    for node in (5..before.len() / 3).step_by(211) {
        if node % (33 * 33 + 33 + 1) == 0 {
            continue; // A grey, which no model changes.
        }

        // The mean of 0.03 and 0.01 is added; 0.02 and -0.02 disagree by 0.04, so the formulas stay.
        assert_within_one_and_a_half(
            f32::from(after[node * 3])
                - crate::color::numeric::min_f32(f32::from(before[node * 3]) + 0.02 * 65535.0, 65535.0),
        );
        assert_eq!(before[node * 3 + 1], after[node * 3 + 1]);
        assert_eq!(before[node * 3 + 2], after[node * 3 + 2]);
    }
}

#[test]
fn weights_may_be_stored_as_half_precision_floats() {
    let _state = set_up();
    let directory = TemporaryDirectory::new();
    let tables = [(RawColorSpace::Bt709, RawGamma::CanonLog2)];
    // 0.015625 is exact in both sizes, so both files have to give the same table.
    let corrector = [Layer::new(INPUTS, 3, &[0.015625, -0.015625, 0.0])];
    std::fs::write(directory.file("single.bin"), model(&tables, &corrector, ModelOptions::default())).unwrap();
    std::fs::write(
        directory.file("half.bin"),
        model(&tables, &corrector, ModelOptions { half: true, ..ModelOptions::default() }),
    )
    .unwrap();
    assert!(
        std::fs::metadata(directory.file("half.bin")).unwrap().len()
            < std::fs::metadata(directory.file("single.bin")).unwrap().len()
    );

    let nodes = formulas(RawColorSpace::Bt709, RawGamma::CanonLog2);
    let single =
        correct(&load(&directory.file_text("single.bin")), &nodes, RawColorSpace::Bt709, RawGamma::CanonLog2).unwrap();
    let half =
        correct(&load(&directory.file_text("half.bin")), &nodes, RawColorSpace::Bt709, RawGamma::CanonLog2).unwrap();
    assert!(single == half);
    assert!(nodes != half);
}

#[test]
fn a_built_table_is_kept_and_read_back_for_the_same_model_and_formulas() {
    /// The `finally` of the C# test.
    struct CacheOff;
    impl Drop for CacheOff {
        fn drop(&mut self) {
            ColourModel::set_cache_directory(None);
        }
    }

    let _state = set_up();
    let directory = TemporaryDirectory::new();
    let tables = [(RawColorSpace::Bt709, RawGamma::CanonLog2)];
    let model_path = directory.file_text("model.bin");
    std::fs::write(&model_path, model(&tables, &[Layer::new(INPUTS, 3, &[0.01, 0.0, 0.0])], ModelOptions::default()))
        .unwrap();
    let nodes = formulas(RawColorSpace::Bt709, RawGamma::CanonLog2);
    let cache = directory.path().join("cache");
    let files = |folder: &std::path::Path| -> Vec<std::path::PathBuf> {
        std::fs::read_dir(folder).unwrap().map(|file| file.unwrap().path()).collect()
    };
    let as_bytes = |words: &[u16]| -> Vec<u8> { words.iter().flat_map(|word| word.to_le_bytes()).collect() };

    let _cache_off = CacheOff;
    ColourModel::set_cache_directory(Some(cache.clone()));
    let first = correct(&load(&model_path), &nodes, RawColorSpace::Bt709, RawGamma::CanonLog2).unwrap();
    let kept = files(&cache);
    assert_eq!(1, kept.len());
    let kept = &kept[0];

    // What is read back is the kept table, whatever it holds; a file of another size is not a table.
    let mut marked = first.clone();
    marked[100] ^= 1;
    std::fs::write(kept, as_bytes(&marked)).unwrap();
    assert!(Some(&marked) == correct(&load(&model_path), &nodes, RawColorSpace::Bt709, RawGamma::CanonLog2).as_ref());
    std::fs::write(kept, [0_u8; 10]).unwrap();
    assert!(Some(&first) == correct(&load(&model_path), &nodes, RawColorSpace::Bt709, RawGamma::CanonLog2).as_ref());

    // Another model has its own files.
    let other_path = directory.file_text("other.bin");
    std::fs::write(&other_path, model(&tables, &[Layer::new(INPUTS, 3, &[0.02, 0.0, 0.0])], ModelOptions::default()))
        .unwrap();
    let other = correct(&load(&other_path), &nodes, RawColorSpace::Bt709, RawGamma::CanonLog2).unwrap();
    assert!(first != other);
    assert_eq!(2, files(&cache).len());
}

// TODO(port): the cfg flag goes when the two file groups of corrections are merged (see corrections/mod.rs).
#[cfg(feature = "corrections")]
#[test]
fn raw_parallax_reuses_local_fits_only_with_the_same_applicable_model() {
    use crate::api::{CalibrationSource, FactoryLensModel, MediaInfo};
    use crate::calibration::factory_lens_defaults;
    use crate::calibration::raw_camera_profile::RawCameraProfile;
    use crate::calibration::tests::synthetic_clip::{self, Entry, TiffBuilder};
    use crate::corrections::automatic_parallax::{can_restore_analysis_version, get_analysis_version};

    let _state = set_up();
    let directory = TemporaryDirectory::new();
    let first = directory.file_text("first.bin");
    let second = directory.file_text("second.bin");
    let unrelated = directory.file_text("unrelated.bin");
    std::fs::write(
        &first,
        model(&[(RawColorSpace::Bt709, RawGamma::Bt709)], &[Layer::new(INPUTS, 3, &[0.01, 0.0, 0.0])], ModelOptions::default()),
    )
    .unwrap();
    std::fs::write(
        &second,
        model(&[(RawColorSpace::Bt709, RawGamma::Bt709)], &[Layer::new(INPUTS, 3, &[0.02, 0.0, 0.0])], ModelOptions::default()),
    )
    .unwrap();
    std::fs::write(
        &unrelated,
        model(&[(RawColorSpace::Bt709, RawGamma::CanonLog2)], &[Layer::new(INPUTS, 3, &[0.01, 0.0, 0.0])], ModelOptions::default()),
    )
    .unwrap();

    let mut note = TiffBuilder::new(true);
    let trim: [u16; 14] = [2048, 0, 0, 0, 2048, 0, 0, 0, 2048, 0, 0, 0, 0, 0];
    let trim_bytes: Vec<u8> = trim.iter().flat_map(|word| note.uint16(*word)).collect();
    let entries = [note.uint32_values(0x0010, &[0x4000_0218]), Entry::new(0x4034, 3, trim.len() as u32, trim_bytes)];
    let offset = note.append_directory(&entries);
    note.set_main_directory_offset(offset as u32);
    let source = MediaInfo {
        video_codec: "craw".to_string(),
        bit_depth: 12,
        raw_camera_profile: Some(RawCameraProfile::from_maker_note(&note.to_array()).expect("a camera profile")),
        ..synthetic_clip::info("clip.CRM", 8192, 4320)
    };
    let lens = FactoryLensModel {
        source: CalibrationSource::ClipMetadata,
        is_eos_r5c: true,
        ..factory_lens_defaults::create_model(factory_lens_defaults::rf_52mm_dual_fisheye(), 8192, 4320, None, None).unwrap()
    };

    with_source(Some(&first), || {
        let first_version = get_analysis_version(&source, &lens);
        assert!(can_restore_analysis_version(&source, &lens, first_version, false));

        raw_color_tables::set_explicit_colour_model_path(Some(&second)).unwrap();
        assert_ne!(first_version, get_analysis_version(&source, &lens));
        assert!(!can_restore_analysis_version(&source, &lens, first_version, false));
        assert!(can_restore_analysis_version(&source, &lens, first_version, true));
        assert!(!can_restore_analysis_version(&MediaInfo { bit_depth: 14, ..source.clone() }, &lens, first_version, true));

        raw_color_tables::set_explicit_colour_model_path(Some(&unrelated)).unwrap();
        let fallback_version = get_analysis_version(&source, &lens);
        assert_ne!(first_version, fallback_version);
        raw_color_tables::set_explicit_colour_model_path(Some(&first)).unwrap();
        raw_color_tables::set_source(RawColorTableSource::Formulas);
        assert_eq!(fallback_version, get_analysis_version(&source, &lens));
        assert!(can_restore_analysis_version(&source, &lens, first_version, true));
    });
}