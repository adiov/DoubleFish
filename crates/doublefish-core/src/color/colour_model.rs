//! The colour model (a port of the C# class of the colour model in `src/DoubleFish.Core/Color`).
//!
//! A correction of the formula tables toward the reference tables (reference note 09,
//! 4.17). It is the same for every output profile. For each lattice node it is given the node's
//! position, where the node's colour sits in the working space and outside the output gamut, the
//! formulas' result and which gamut and curve the table is for. One or more networks, the
//! correctors, each return what to add to the formulas' result, and their mean is what is added.
//! A last one, the keeper, is also told what each corrector returned and says channel by channel
//! where the formulas are the better choice, which includes where the correctors disagree; there
//! the value stays exactly as the formulas have it. The weights were trained on the reference tables and
//! ship with DoubleFish. A model only suits the formulas it was made with, so the model file
//! carries a sample of each formula table and a table that has changed since is left uncorrected.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, LazyLock, Mutex, OnceLock, PoisonError};

use rayon::prelude::*;
use sha2::{Digest, Sha256};

use super::log_curves::{self, LogCurve};
use super::matrix3x3::{Matrix3x3, Vector3};
use super::numeric::{clamp_f32, max_f32, min_f32, to_u16_f32};
use super::r5c_gamut_compression::R5CGamutCompression;
use super::raw_output_transform::RawOutputTransform;
use super::raw_profile_lut::{ordinal_ignore_case_key, to_hex_string};
use super::rgb_color_space::{Chromaticity, RgbColorSpace};
use super::{raw_color_tables, raw_transfer};
use super::{Error, Result};
use crate::api::{RawColorSpace, RawGamma};
use crate::support::cmath;
use crate::support::dotnet_math::{clamp, max, min};
use crate::support::user_folders;

const SIZE: usize = 33;
const MAGIC: u32 = 0x314D_4344; // "DCM1"
const RESIDUAL_MAGIC: u32 = 0x3144_5352; // "RSD1"
const INPUT_LAYOUT: i32 = 3;
const LEAK: f32 = 0.01;
const GAMUTS: usize = 3;
const CURVES: usize = 9;
const DESCRIBED: usize = 17;
const MORE: usize = 23;

// The lift of the working space's cone signals (note 09, 4.10), used here for the ratios of the channels.
const LIFT: f64 = 0.0192;
const CHANNELS: usize = 3;
const NODE_COUNT: usize = SIZE * SIZE * SIZE;
const NEUTRAL_STRIDE: usize = SIZE * SIZE + SIZE + 1;

// Every 35th node of a formula table, one channel each in turn, is stored with the model.
const PROBE_STRIDE: usize = 35 * CHANNELS;
const PROBE_COUNT: usize = (SIZE * SIZE * SIZE * CHANNELS + PROBE_STRIDE - 1) / PROBE_STRIDE;

// The same formulas give the same codes; a code or two may differ where another machine rounds differently.
const PROBE_TOLERANCE: i32 = 2;

// The keeper is given the correctors' results at this scale, which puts a correction of 4096 codes at 1.
const CORRECTION_SCALE: f32 = 16.0;
const MOST_CORRECTORS: i32 = 8;

// What a node is told about itself, and which of those numbers it is also told of its six lattice neighbours,
// as the difference from its own: the formulas' codes, the place in the working space, the share the visible
// edge left, whether the colour was clipped, and what the compression found (reaches, shares, room).
const OWN: usize = DESCRIBED + MORE + GAMUTS + CURVES;
const NEIGHBOUR_COUNT: usize = 14;
const NEIGHBOUR: [usize; NEIGHBOUR_COUNT] = [3, 4, 5, 8, 9, 10, 12, 27, 33, 35, 36, 37, 38, 39];

/// The values the C# keeps in `static readonly` fields.
struct Shared {
    cinema_gamut_to_xyz: Matrix3x3,
    // Only how far a colour lies outside each output gamut is taken from these, so the plain primaries with a D65
    // white are enough.
    to_gamut: [Matrix3x3; GAMUTS],
}

fn shared() -> &'static Shared {
    static SHARED: OnceLock<Shared> = OnceLock::new();
    SHARED.get_or_init(|| Shared {
        cinema_gamut_to_xyz: RgbColorSpace::CINEMA_GAMUT.create_rgb_to_xyz_matrix(),
        to_gamut: [
            RgbColorSpace::create_conversion_matrix(&RgbColorSpace::CINEMA_GAMUT, &RgbColorSpace::BT709),
            RgbColorSpace::create_conversion_matrix(&RgbColorSpace::CINEMA_GAMUT, &RgbColorSpace::BT2020),
            RgbColorSpace::create_conversion_matrix(
                &RgbColorSpace::CINEMA_GAMUT,
                &RgbColorSpace {
                    name: "P3",
                    red: Chromaticity::new(0.680, 0.320),
                    green: Chromaticity::new(0.265, 0.690),
                    blue: Chromaticity::new(0.150, 0.060),
                    white: RgbColorSpace::D65,
                },
            ),
        ],
    })
}

/// The models that were read, by the path of their file (compared without regard to case).
static LOADED: Mutex<Option<HashMap<String, Arc<ColourModel>>>> = Mutex::new(None);
static BUNDLED: OnceLock<Option<Arc<ColourModel>>> = OnceLock::new();

/// The default is `colour-model` in the per-user cache folder (the C# used another folder name there). Here the per-user cache
/// folder of the system decides ([`user_folders::cache_folder`]). Where the system names no such
/// folder the C# would end up with the relative path `DoubleFish/colour-model`, that is a folder
/// in whatever the working directory happens to be; the port keeps no tables then (`None`).
static CACHE_DIRECTORY: LazyLock<Mutex<Option<PathBuf>>> =
    LazyLock::new(|| Mutex::new(user_folders::cache_folder().map(|folder| folder.join("colour-model"))));

#[derive(Clone, Copy)]
struct Residual {
    node: u16,
    red: i16,
    green: i16,
    blue: i16,
}

type Profile = (i32, i32);

pub(crate) struct ColourModel {
    made_with: HashMap<Profile, Vec<u16>>,
    correctors: Vec<Network>,
    keeper: Option<Network>,
    residuals: HashMap<Profile, Vec<Residual>>,
    identity: String,
}

fn read_u16(span: &[u8], offset: usize) -> u16 {
    u16::from_le_bytes([span[offset], span[offset + 1]])
}

fn read_i16(span: &[u8], offset: usize) -> i16 {
    i16::from_le_bytes([span[offset], span[offset + 1]])
}

fn read_i32(span: &[u8], offset: usize) -> i32 {
    i32::from_le_bytes([span[offset], span[offset + 1], span[offset + 2], span[offset + 3]])
}

fn read_u32(span: &[u8], offset: usize) -> u32 {
    read_i32(span, offset) as u32
}

impl ColourModel {
    /// How many numbers describe one node to the networks (see [`ColourModel::describe`]).
    pub(crate) const INPUTS: usize = OWN + 2 * 3 * NEIGHBOUR_COUNT;

    /// The first 24 hexadecimal digits of the SHA-256 of the model file.
    pub(crate) fn identity(&self) -> &str {
        &self.identity
    }

    /// Where the tables built with a model are kept between runs, so that the few seconds a table
    /// takes are spent once: files named after the model file's hash, the profile and the hash of
    /// the formula table. `None` turns this off.
    pub(crate) fn cache_directory() -> Option<PathBuf> {
        CACHE_DIRECTORY.lock().unwrap_or_else(PoisonError::into_inner).clone()
    }

    /// Sets [`ColourModel::cache_directory`].
    pub(crate) fn set_cache_directory(value: Option<PathBuf>) {
        *CACHE_DIRECTORY.lock().unwrap_or_else(PoisonError::into_inner) = value;
    }

    /// The selected model file, or the bundled model when no file was selected.
    pub(crate) fn active() -> Option<Arc<ColourModel>> {
        let explicit_path = raw_color_tables::explicit_colour_model_path();
        if let Some(path) = explicit_path {
            return Self::load_file(&path);
        }

        Self::load_file(&raw_color_tables::default_colour_model_path()).or_else(|| {
            BUNDLED.get_or_init(|| Self::from_bytes(include_bytes!("../../assets/colour-model.bin")).map(Arc::new)).clone()
        })
    }

    fn load_file(path: &str) -> Option<Arc<ColourModel>> {
        let key = ordinal_ignore_case_key(path);
        if let Some(model) = LOADED.lock().unwrap_or_else(PoisonError::into_inner).get_or_insert_with(HashMap::new).get(&key)
        {
            return Some(Arc::clone(model));
        }

        // A file that is missing or unreadable is looked for again next time, so that it can be added later.
        let loaded = Arc::new(Self::try_load(path)?);
        let mut models = LOADED.lock().unwrap_or_else(PoisonError::into_inner);
        Some(Arc::clone(models.get_or_insert_with(HashMap::new).entry(key).or_insert(loaded)))
    }

    /// Reads a model file: the magic, the input layout and the size of a stored weight; the number
    /// of formula tables the model was made with and, for each, its gamut, its curve and its
    /// probes (see [`ColourModel::probes`]); the number of correctors and the correctors; then
    /// whether there is a keeper (1 or 0) and the keeper. Each network is its number of layers
    /// followed by every layer's size, weights and biases. An optional RSD1 section lists profiles
    /// with sparse, signed RGB corrections to the corrected table, ordered by lattice node within each
    /// profile.
    ///
    /// `None` for a file that is missing, cannot be read or is not a model.
    pub(crate) fn try_load(path: &str) -> Option<ColourModel> {
        if !Path::new(path).is_file() {
            return None;
        }

        Self::from_bytes(&std::fs::read(path).ok()?)
    }

    fn from_bytes(span: &[u8]) -> Option<ColourModel> {
        let identity = to_hex_string(&Sha256::digest(span))[..24].to_string();
        if span.len() < 8 || read_u32(span, 0) != MAGIC || read_i32(span, 4) != INPUT_LAYOUT {
            return None;
        }

        if span.len() < 16 {
            return None;
        }

        // Weights are stored as 32-bit or as 16-bit floats; the fit loses nothing with the shorter ones.
        let weight_bytes = read_i32(span, 8);
        if weight_bytes != 4 && weight_bytes != 2 {
            return None;
        }
        let weight_bytes = weight_bytes as usize;

        let tables = read_i32(span, 12);
        let mut offset = 16_usize;
        if tables < 0 || tables > (GAMUTS * CURVES) as i32 {
            return None;
        }

        let mut made_with = HashMap::new();
        for _ in 0..tables {
            if span.len() < offset + 8 + PROBE_COUNT * size_of::<u16>() {
                return None;
            }

            let gamut = read_i32(span, offset);
            let curve = read_i32(span, offset + 4);
            offset += 8;
            let mut probes = vec![0_u16; PROBE_COUNT];
            for probe in &mut probes {
                *probe = read_u16(span, offset);
                offset += size_of::<u16>();
            }

            made_with.insert((gamut, curve), probes);
        }

        if span.len() < offset + 4 {
            return None;
        }

        let count = read_i32(span, offset);
        offset += 4;
        if !(1..=MOST_CORRECTORS).contains(&count) {
            return None;
        }
        let count = count as usize;

        let mut correctors = Vec::with_capacity(count);
        for _ in 0..count {
            correctors.push(Network::try_read(span, &mut offset, Self::INPUTS, weight_bytes)?);
        }

        if span.len() < offset + 4 {
            return None;
        }

        let keepers = read_i32(span, offset);
        offset += 4;
        let mut keeper = None;
        if keepers == 1 {
            keeper = Network::try_read(span, &mut offset, Self::INPUTS + count * CHANNELS, weight_bytes);
        }

        if !(keepers == 0 || keepers == 1) || (keepers == 1 && keeper.is_none()) {
            return None;
        }

        let residuals = Self::read_residuals(&span[offset..], &made_with)?;
        Some(ColourModel { made_with, correctors, keeper, residuals, identity })
    }

    fn read_residuals(span: &[u8], made_with: &HashMap<Profile, Vec<u16>>) -> Option<HashMap<Profile, Vec<Residual>>> {
        let mut profiles = HashMap::new();
        if span.is_empty() {
            return Some(profiles);
        }
        if span.len() < 8 || read_u32(span, 0) != RESIDUAL_MAGIC {
            return None;
        }

        let count = read_i32(span, 4);
        if count < 1 || count as usize > made_with.len() {
            return None;
        }

        let mut offset = 8_usize;
        const RECORD_SIZE: usize = size_of::<u16>() + CHANNELS * size_of::<i16>();
        for _ in 0..count {
            if span.len() - offset < 12 {
                return None;
            }

            let profile = (read_i32(span, offset), read_i32(span, offset + 4));
            let nodes = read_i32(span, offset + 8);
            offset += 12;
            if !made_with.contains_key(&profile)
                || profiles.contains_key(&profile)
                || nodes < 1
                || nodes as usize > NODE_COUNT
                || span.len() - offset < nodes as usize * RECORD_SIZE
            {
                return None;
            }

            let mut deltas = Vec::with_capacity(nodes as usize);
            let mut previous_node = -1_i32;
            for _ in 0..nodes {
                let delta = Residual {
                    node: read_u16(span, offset),
                    red: read_i16(span, offset + 2),
                    green: read_i16(span, offset + 4),
                    blue: read_i16(span, offset + 6),
                };
                if i32::from(delta.node) <= previous_node
                    || usize::from(delta.node) >= NODE_COUNT
                    || usize::from(delta.node) % NEUTRAL_STRIDE == 0
                {
                    return None;
                }

                deltas.push(delta);
                previous_node = i32::from(delta.node);
                offset += RECORD_SIZE;
            }
            profiles.insert(profile, deltas);
        }

        if offset == span.len() {
            Some(profiles)
        } else {
            None
        }
    }

    /// What the networks are told about every node of a profile's formula table,
    /// [`ColourModel::INPUTS`] numbers each, in the order of the table: the three lattice
    /// positions; the formulas' three codes, the smallest of them and their spread; the intensity
    /// and the two colour axes of the node's colour at the edge of the visible colours (BT.2100
    /// ICtCp as the formulas use it), its chroma, how much of its distance from white the edge left
    /// it, and whether an input channel is below black; its three channels in the output gamut
    /// before anything is compressed, on a signed logarithmic scale; the chromaticity of the input
    /// and the logarithms of the ratios of its channels, before and after the clip to the visible
    /// colours; whether the formulas' rules place the colour and whether it had to be clipped, and
    /// what their compression found for it (intensity, chroma, the weight of the cusp, the focus,
    /// the cusp's intensity, the reaches of the output range, of the source colours and of the
    /// floor faces, the share after the knee, the room below white there and the room wanted, and
    /// the final share); fourteen of these numbers for each of the six lattice neighbours, as the
    /// difference from the node's own; then one flag for the gamut and one for the curve.
    ///
    /// # Errors
    /// [`Error::ArgumentOutOfRange`] for a colour space other than BT.709, BT.2020 and DCI-P3.
    ///
    /// # Panics
    /// When `nodes` is shorter than a table.
    pub(crate) fn describe(nodes: &[u16], color_space: RawColorSpace, gamma: RawGamma) -> Result<Vec<f32>> {
        let (gamut, curve) = Self::profile(color_space, gamma)?;
        let (gamut, curve) = (gamut as usize, curve as usize);
        const COUNT: usize = OWN;
        let transform = RawOutputTransform::new(color_space, gamma)?;

        // The scene value of each lattice position, as the tables are generated (RawProfileLut.Generate).
        let mut axis = [0.0_f64; SIZE];
        for (i, value) in axis.iter_mut().enumerate() {
            *value = if matches!(gamma, RawGamma::Pq | RawGamma::Hlg) {
                raw_transfer::decode_hdr_video_code((i as i32) << 11, gamma)?
            } else {
                log_curves::decode(LogCurve::CanonLog2, i as f64 / (SIZE as f64 - 1.0)) / 0.9
            };
        }

        let shared = shared();
        let to_gamut = shared.to_gamut[gamut];
        let mut described = vec![0.0_f32; SIZE * SIZE * SIZE * COUNT];
        described.par_chunks_mut(SIZE * SIZE * COUNT).enumerate().for_each_init(
            || [0.0_f64; R5CGamutCompression::DETAIL_COUNT],
            |details, (blue, plane)| {
                for green in 0..SIZE {
                    for red in 0..SIZE {
                        let node = (blue * SIZE + green) * SIZE + red;
                        let inputs = &mut plane[(green * SIZE + red) * COUNT..][..COUNT];
                        let a = f32::from(nodes[node * CHANNELS]) / 65535.0;
                        let b = f32::from(nodes[node * CHANNELS + 1]) / 65535.0;
                        let c = f32::from(nodes[node * CHANNELS + 2]) / 65535.0;
                        let smallest = min_f32(a, min_f32(b, c));
                        inputs[0] = blue as f32 / (SIZE as f32 - 1.0);
                        inputs[1] = green as f32 / (SIZE as f32 - 1.0);
                        inputs[2] = red as f32 / (SIZE as f32 - 1.0);
                        inputs[3] = a;
                        inputs[4] = b;
                        inputs[5] = c;
                        inputs[6] = smallest;
                        inputs[7] = max_f32(a, max_f32(b, c)) - smallest;

                        let scene = Vector3::new(axis[red], axis[green], axis[blue]);
                        let (located, opponent, kept) = R5CGamutCompression::try_locate(scene);
                        if located {
                            inputs[8] = opponent.x as f32;
                            inputs[9] = opponent.y as f32;
                            inputs[10] = opponent.z as f32;
                            inputs[11] = (opponent.y * opponent.y + opponent.z * opponent.z).sqrt() as f32;
                        }

                        inputs[12] = kept as f32;
                        inputs[13] = if min(scene.x, min(scene.y, scene.z)) < 0.0 { 1.0 } else { 0.0 };
                        let unclipped = to_gamut.transform(scene);
                        inputs[14] = signed_log(unclipped.x);
                        inputs[15] = signed_log(unclipped.y);
                        inputs[16] = signed_log(unclipped.z);
                        inputs[DESCRIBED + MORE + gamut] = 1.0;
                        inputs[DESCRIBED + MORE + GAMUTS + curve] = 1.0;

                        // The chromaticity of the input and how its channels stand to each other, before and after
                        // the clip to the visible colours; then what the formulas' compression found for it.
                        let extra = &mut inputs[DESCRIBED..DESCRIBED + MORE];
                        let positive = Vector3::new(max(0.0, scene.x), max(0.0, scene.y), max(0.0, scene.z));
                        let xyz = shared.cinema_gamut_to_xyz.transform(positive);
                        let sum = xyz.x + xyz.y + xyz.z;
                        extra[0] = if sum > 0.0 { (xyz.x / sum) as f32 } else { 0.3127 };
                        extra[1] = if sum > 0.0 { (xyz.y / sum) as f32 } else { 0.3290 };
                        let mut log_red = cmath::ln(positive.x + LIFT);
                        let mut log_green = cmath::ln(positive.y + LIFT);
                        let mut log_blue = cmath::ln(positive.z + LIFT);
                        let mut top = max(log_red, max(log_green, log_blue));
                        let bottom = min(log_red, min(log_green, log_blue));
                        extra[2] = ((log_red - log_green) / 8.0) as f32;
                        extra[3] = ((log_green - log_blue) / 8.0) as f32;
                        extra[4] = ((bottom - top) / 8.0) as f32;
                        extra[5] = ((log_red + log_green + log_blue - top - bottom - top) / 8.0) as f32;
                        let lifted = R5CGamutCompression::try_clip_to_visible(scene).unwrap_or(scene);

                        log_red = cmath::ln(max(0.0, lifted.x) + LIFT);
                        log_green = cmath::ln(max(0.0, lifted.y) + LIFT);
                        log_blue = cmath::ln(max(0.0, lifted.z) + LIFT);
                        top = max(log_red, max(log_green, log_blue));
                        extra[6] = ((log_red - top) / 8.0) as f32;
                        extra[7] = ((log_green - top) / 8.0) as f32;
                        extra[8] = ((log_blue - top) / 8.0) as f32;
                        let (placed, far) = transform.try_explain_visible(scene, details);
                        extra[9] = if placed { 1.0 } else { 0.0 };
                        extra[10] = if far { 1.0 } else { 0.0 };
                        extra[11] = details[0] as f32;
                        extra[12] = details[1] as f32;
                        extra[13] = details[2] as f32;
                        extra[14] = details[3] as f32;
                        extra[15] = details[4] as f32;
                        extra[16] = (details[5] / 2.0) as f32;
                        extra[17] = (details[6] / 2.0) as f32;
                        extra[18] = (details[7] / 2.0) as f32;
                        extra[19] = details[8] as f32;
                        extra[20] = clamp(4.0 * details[9], -1.0, 1.0) as f32;
                        extra[21] = clamp(4.0 * details[10], -1.0, 1.0) as f32;
                        extra[22] = details[11] as f32;
                    }
                }
            },
        );

        // Then the neighbours along each lattice axis, the one before and the one after (the node itself at an
        // end of the axis), placed before the flags.
        const INPUTS: usize = ColourModel::INPUTS;
        let mut told = vec![0.0_f32; SIZE * SIZE * SIZE * INPUTS];
        let flags = GAMUTS + CURVES;
        let described = &described;
        told.par_chunks_mut(SIZE * SIZE * INPUTS).enumerate().for_each(|(blue, plane)| {
            let mut position = [0_usize; 3];
            for green in 0..SIZE {
                for red in 0..SIZE {
                    let node = (blue * SIZE + green) * SIZE + red;
                    let own = &described[node * OWN..][..OWN];
                    let inputs = &mut plane[(green * SIZE + red) * INPUTS..][..INPUTS];
                    inputs[..OWN - flags].copy_from_slice(&own[..OWN - flags]);
                    inputs[INPUTS - flags..].copy_from_slice(&own[OWN - flags..]);
                    let mut at = OWN - flags;
                    for axis in 0..3 {
                        for step in [-1_i32, 1] {
                            position[0] = blue;
                            position[1] = green;
                            position[2] = red;
                            position[axis] = (position[axis] as i32 + step).clamp(0, SIZE as i32 - 1) as usize;
                            let other = &described[((position[0] * SIZE + position[1]) * SIZE + position[2]) * OWN..][..OWN];
                            for index in NEIGHBOUR {
                                inputs[at] = other[index] - own[index];
                                at += 1;
                            }
                        }
                    }
                }
            }
        });
        return Ok(told);

        // About linear below 0.02 and logarithmic above, with the sign kept; 65.8 (the top of Canon Log 2) is 0.98.
        fn signed_log(value: f64) -> f32 {
            (cmath::asinh(50.0 * value) / 9.0) as f32
        }
    }

    /// The numbers a profile's gamut and curve have in the model and in its file: (gamut, curve).
    ///
    /// # Errors
    /// [`Error::ArgumentOutOfRange`] for a colour space other than BT.709, BT.2020 and DCI-P3.
    pub(crate) fn profile(color_space: RawColorSpace, gamma: RawGamma) -> Result<(i32, i32)> {
        Ok((
            match color_space {
                RawColorSpace::Bt709 => 0,
                RawColorSpace::Bt2020 => 1,
                RawColorSpace::DciP3 => 2,
                _ => return Err(Error::argument_out_of_range("colorSpace")),
            },
            match gamma {
                RawGamma::CanonLog2 => 0,
                RawGamma::CanonLog3 => 1,
                RawGamma::Bt709 | RawGamma::Bt2020 => 2,
                RawGamma::WideDr => 3,
                RawGamma::Cmt709 => 4,
                RawGamma::Canon709 => 5,
                RawGamma::Pq => 6,
                RawGamma::Hlg => 7,
                RawGamma::Dci => 8,
            },
        ))
    }

    /// The sample of a formula table that is stored with a model made for it: every 35th node,
    /// its three channels in turn.
    ///
    /// # Panics
    /// When `nodes` is shorter than a table.
    pub(crate) fn probes(nodes: &[u16]) -> Vec<u16> {
        (0..PROBE_COUNT).map(|probe| nodes[probe * PROBE_STRIDE + probe % CHANNELS]).collect()
    }

    /// The formula table of a profile with the corrector's result added to every value the keeper
    /// does not hold back; the nodes of the neutral axis are never changed. `None` when the model
    /// was not made with this table: for another profile, or for formulas that have changed since.
    ///
    /// # Errors
    /// [`Error::ArgumentOutOfRange`] for a colour space other than BT.709, BT.2020 and DCI-P3.
    ///
    /// # Panics
    /// When `nodes` is shorter than a table.
    pub(crate) fn correct(&self, nodes: &[u16], color_space: RawColorSpace, gamma: RawGamma) -> Result<Option<Vec<u16>>> {
        if !self.matches(nodes, color_space, gamma)? {
            return Ok(None);
        }

        let cached = self.cache_path(nodes, color_space, gamma)?;
        if let Some(kept) = try_read_cached(cached.as_deref(), nodes.len()) {
            return Ok(Some(kept));
        }

        let mut built = self.build(nodes, color_space, gamma)?;
        if let Some(profile_residuals) = self.residuals.get(&Self::profile(color_space, gamma)?) {
            for residual in profile_residuals {
                let index = usize::from(residual.node) * CHANNELS;
                let add = |code: u16, delta: i16| (i32::from(code) + i32::from(delta)).clamp(0, i32::from(u16::MAX)) as u16;
                built[index] = add(built[index], residual.red);
                built[index + 1] = add(built[index + 1], residual.green);
                built[index + 2] = add(built[index + 2], residual.blue);
            }
        }
        try_write_cached(cached.as_deref(), &built);
        Ok(Some(built))
    }

    /// Whether the model was made with this formula table of the profile.
    ///
    /// # Errors
    /// [`Error::ArgumentOutOfRange`] for a colour space other than BT.709, BT.2020 and DCI-P3.
    ///
    /// # Panics
    /// When `nodes` is shorter than a table.
    pub(crate) fn matches(&self, nodes: &[u16], color_space: RawColorSpace, gamma: RawGamma) -> Result<bool> {
        let Some(expected) = self.made_with.get(&Self::profile(color_space, gamma)?) else {
            return Ok(false);
        };

        for probe in 0..PROBE_COUNT {
            if (i32::from(nodes[probe * PROBE_STRIDE + probe % CHANNELS]) - i32::from(expected[probe])).abs() > PROBE_TOLERANCE {
                return Ok(false);
            }
        }
        Ok(true)
    }

    fn cache_path(&self, nodes: &[u16], color_space: RawColorSpace, gamma: RawGamma) -> Result<Option<PathBuf>> {
        let Some(directory) = Self::cache_directory() else {
            return Ok(None);
        };

        let (gamut, curve) = Self::profile(color_space, gamma)?;
        // The C# hashes the words as they lie in memory, which is little-endian on every machine it runs on.
        let formulas = &to_hex_string(&Sha256::digest(words_to_bytes(nodes)))[..24];
        Ok(Some(directory.join(format!("{}-{gamut}-{curve}-{formulas}.bin", self.identity))))
    }

    fn build(&self, nodes: &[u16], color_space: RawColorSpace, gamma: RawGamma) -> Result<Vec<u16>> {
        const INPUTS: usize = ColourModel::INPUTS;
        let described = Self::describe(nodes, color_space, gamma)?;
        let mut corrected = vec![0_u16; nodes.len()];
        let widest = self
            .correctors
            .iter()
            .map(Network::widest)
            .max()
            .unwrap_or(0)
            .max(self.keeper.as_ref().map_or(0, Network::widest));
        let told = INPUTS + self.correctors.len() * CHANNELS;
        let corrector_count = self.correctors.len() as f32;
        let described = &described;
        corrected.par_chunks_mut(SIZE * SIZE * CHANNELS).enumerate().for_each_init(
            || (vec![0.0_f32; widest], vec![0.0_f32; widest], [0.0_f32; CHANNELS], vec![0.0_f32; told]),
            |(current, next, correction, for_keeper), (first, plane)| {
                for node in first * SIZE * SIZE..(first + 1) * SIZE * SIZE {
                    let output = &mut plane[(node - first * SIZE * SIZE) * CHANNELS..][..CHANNELS];
                    if node % NEUTRAL_STRIDE == 0 {
                        // Greys are the formulas' own (they follow the tables' neutral axis); the model never tints them.
                        output.copy_from_slice(&nodes[node * CHANNELS..][..CHANNELS]);
                        continue;
                    }

                    let inputs = &described[node * INPUTS..][..INPUTS];
                    for_keeper[..INPUTS].copy_from_slice(inputs);
                    correction.fill(0.0);
                    for (index, corrector) in self.correctors.iter().enumerate() {
                        let result = corrector.run(inputs, current, next);
                        for channel in 0..CHANNELS {
                            correction[channel] += result[channel] / corrector_count;
                            for_keeper[INPUTS + index * CHANNELS + channel] = result[channel] * CORRECTION_SCALE;
                        }
                    }

                    let keep = self.keeper.as_ref().map(|keeper| keeper.run(for_keeper, current, next));
                    for channel in 0..CHANNELS {
                        // Where the keeper takes the formulas to be the better of the two, the value stays theirs.
                        let formula = nodes[node * CHANNELS + channel];
                        output[channel] = if keep.is_some_and(|keep| keep[channel] > 0.0) {
                            formula
                        } else {
                            pack(f32::from(formula) / 65535.0 + correction[channel])
                        };
                    }
                }
            },
        );
        return Ok(corrected);

        fn pack(value: f32) -> u16 {
            to_u16_f32(clamp_f32((value * 65535.0).round_ties_even(), 0.0, 65535.0))
        }
    }
}

fn words_to_bytes(words: &[u16]) -> Vec<u8> {
    words.iter().flat_map(|word| word.to_le_bytes()).collect()
}

fn try_read_cached(path: Option<&Path>, words: usize) -> Option<Vec<u16>> {
    let path = path?;
    if !path.is_file() {
        return None;
    }

    // A file that cannot be read is no table (the C# catches `IOException` and `UnauthorizedAccessException`).
    let bytes = std::fs::read(path).ok()?;
    if bytes.len() != words * size_of::<u16>() {
        return None;
    }

    Some(bytes.chunks_exact(size_of::<u16>()).map(|word| u16::from_le_bytes([word[0], word[1]])).collect())
}

fn try_write_cached(path: Option<&Path>, table: &[u16]) {
    let Some(path) = path else {
        return;
    };

    // The C# names the temporary file with a GUID; the process, the time and a counter are as unique.
    static COUNTER: AtomicU32 = AtomicU32::new(0);
    let nanoseconds =
        std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |duration| duration.as_nanos());
    let mut temporary = path.as_os_str().to_owned();
    temporary.push(format!(
        ".{:08x}{:016x}{:08x}.tmp",
        std::process::id(),
        nanoseconds as u64,
        COUNTER.fetch_add(1, Ordering::Relaxed)
    ));
    let temporary = PathBuf::from(temporary);
    let written = (|| -> std::io::Result<()> {
        if let Some(folder) = path.parent() {
            std::fs::create_dir_all(folder)?;
        }
        std::fs::write(&temporary, words_to_bytes(table))?;
        // Replaces a file that is already there, as `File.Move(.., overwrite: true)`.
        std::fs::rename(&temporary, path)
    })();
    if written.is_err() {
        // Without the file the table is built again next time.
        let _ = std::fs::remove_file(&temporary);
    }
}

/// `(float)BinaryPrimitives.ReadHalfLittleEndian(..)`: the value of an IEEE 754 half-precision number.
fn half_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits >> 15) << 31;
    let exponent = u32::from(bits >> 10) & 0x1f;
    let fraction = u32::from(bits) & 0x3ff;
    let magnitude = match exponent {
        // Zero and the subnormal numbers: fraction * 2^-24, which a float holds exactly.
        0 => (fraction as f32 * (1.0 / 16_777_216.0)).to_bits(),
        0x1f if fraction == 0 => 0x7f80_0000,
        // Not a number: .NET keeps the payload and makes it quiet.
        0x1f => 0x7fc0_0000 | (fraction << 13),
        _ => ((exponent + 127 - 15) << 23) | (fraction << 13),
    };
    f32::from_bits(sign | magnitude)
}

/// Fully connected layers with a leaky rectifier between them, with one output per channel.
struct Network {
    weights: Vec<Vec<f32>>,
    biases: Vec<Vec<f32>>,
    widths: Vec<usize>,
}

impl Network {
    fn widest(&self) -> usize {
        self.widths.iter().copied().max().unwrap_or(0)
    }

    fn try_read(span: &[u8], offset: &mut usize, inputs: usize, weight_bytes: usize) -> Option<Network> {
        if span.len() < *offset + 4 {
            return None;
        }

        let layers = read_i32(span, *offset);
        *offset += 4;
        if !(1..=16).contains(&layers) {
            return None;
        }
        let layers = layers as usize;

        let mut weights = Vec::with_capacity(layers);
        let mut biases = Vec::with_capacity(layers);
        let mut widths = vec![0_usize; layers + 1];
        for layer in 0..layers {
            if span.len() < *offset + 8 {
                return None;
            }

            let from = read_i32(span, *offset);
            let to = read_i32(span, *offset + 4);
            *offset += 8;
            if !(1..=4096).contains(&from) || !(1..=4096).contains(&to) {
                return None;
            }
            let (from, to) = (from as usize, to as usize);
            if (layer > 0 && from != widths[layer]) || span.len() < *offset + (from + 1) * to * weight_bytes {
                return None;
            }

            widths[layer] = from;
            widths[layer + 1] = to;
            // Stored input by input; kept output by output, so that each output is one dot product.
            let mut matrix = vec![0.0_f32; from * to];
            for input in 0..from {
                for output in 0..to {
                    matrix[output * from + input] = Self::read(span, offset, weight_bytes);
                }
            }

            let mut bias = vec![0.0_f32; to];
            for value in &mut bias {
                *value = Self::read(span, offset, weight_bytes);
            }

            weights.push(matrix);
            biases.push(bias);
        }

        if widths[0] == inputs && widths[layers] == CHANNELS {
            Some(Network { weights, biases, widths })
        } else {
            None
        }
    }

    fn read(span: &[u8], offset: &mut usize, weight_bytes: usize) -> f32 {
        let value = if weight_bytes == 2 {
            half_to_f32(read_u16(span, *offset))
        } else {
            f32::from_bits(read_u32(span, *offset))
        };
        *offset += weight_bytes;
        value
    }

    /// The outputs for one node. `current` and `next` are work buffers of at least
    /// [`Network::widest`] numbers (the C# returns a span into one of them).
    fn run(&self, inputs: &[f32], current: &mut [f32], next: &mut [f32]) -> [f32; CHANNELS] {
        current[..inputs.len()].copy_from_slice(inputs);
        let (mut current, mut next) = (current, next);
        for layer in 0..self.weights.len() {
            let from = self.widths[layer];
            let to = self.widths[layer + 1];
            let matrix = &self.weights[layer];
            let bias = &self.biases[layer];
            let last = layer == self.weights.len() - 1;
            let input = &current[..from];
            for output in 0..to {
                let sum = bias[output] + dot(&matrix[output * from..][..from], input);
                next[output] = if last || sum > 0.0 { sum } else { LEAK * sum };
            }

            std::mem::swap(&mut current, &mut next);
        }

        [current[0], current[1], current[2]]
    }
}

/// The dot product as the C# computes it with `Vector<float>` on a machine with 256-bit vectors
/// (`Vector<float>.Count == 8`; the C# result depends on that width, the port always uses 8):
///
/// - one accumulator of eight lanes; block after block of eight elements, each lane adds its
///   product, which is rounded to a float before it is added (no fused multiply-add);
/// - `Vector.Sum` of the accumulator, which .NET 10 reduces in pairs:
///   `((t0 + t1) + (t2 + t3)) + ((t4 + t5) + (t6 + t7))`;
/// - then the remaining elements in order, each product added to the sum.
///
/// Measured with .NET 10 on AVX2. Of seven candidate orders only this one gave the bits of `Vector.Sum` for all of
/// 200 000 random vectors, in tiered and in fully optimised code, and this scalar model gave the
/// bits of the C# loop for 20 000 random pairs of every length up to 300.
fn dot(left: &[f32], right: &[f32]) -> f32 {
    const WIDTH: usize = 8;
    let mut total = [0.0_f32; WIDTH];
    let blocks = left.len() / WIDTH;
    for (left, right) in left.chunks_exact(WIDTH).zip(right.chunks_exact(WIDTH)) {
        for lane in 0..WIDTH {
            total[lane] += left[lane] * right[lane];
        }
    }

    let mut sum = ((total[0] + total[1]) + (total[2] + total[3])) + ((total[4] + total[5]) + (total[6] + total[7]));
    for index in blocks * WIDTH..left.len() {
        sum += left[index] * right[index];
    }

    sum
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn half_precision_numbers_have_their_value() {
        assert_eq!(0.0, half_to_f32(0x0000));
        assert!(half_to_f32(0x8000).is_sign_negative());
        assert_eq!(1.0, half_to_f32(0x3c00));
        assert_eq!(-2.0, half_to_f32(0xc000));
        assert_eq!(0.015625, half_to_f32(0x2400));
        assert_eq!(65504.0, half_to_f32(0x7bff));
        // The smallest subnormal and the largest one.
        assert_eq!(2.0_f32.powi(-24), half_to_f32(0x0001));
        assert_eq!(1023.0 * 2.0_f32.powi(-24), half_to_f32(0x03ff));
        assert_eq!(f32::INFINITY, half_to_f32(0x7c00));
        assert_eq!(f32::NEG_INFINITY, half_to_f32(0xfc00));
        assert!(half_to_f32(0x7e00).is_nan());
    }

    #[test]
    fn the_dot_product_adds_eight_lanes_in_pairs_and_then_the_tail() {
        // 2^24 + 1 is not a float: the order of the additions shows in the result.
        let big = 16_777_216.0_f32;
        let ones = [1.0_f32; 11];
        // Lanes 0 and 1 hold big and -big, which cancel first; the ones survive.
        let left = [big, -big, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0];
        assert_eq!(9.0, dot(&left, &ones));
        // Lanes 0 and 2: (big + 1) loses the one, (-big + 1) keeps it, their sum is 1... then four more and the tail.
        let left = [big, 1.0, -big, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0];
        assert_eq!(8.0, dot(&left, &ones));
        assert_eq!(0.0, dot(&[], &[]));
    }
}

/// Compare the bundled model against reference tables generated with 256-bit vectors.
#[cfg(test)]
mod oracle_tests {
    use std::path::{Path, PathBuf};

    use super::*;
    use crate::color::raw_color_tables::test_state;
    use crate::color::raw_profile_lut::RawProfileLut;
    use crate::support::test_support::ScratchFolder;

    const PROFILES: [(RawColorSpace, RawGamma); 15] = [
        (RawColorSpace::Bt709, RawGamma::Bt709),
        (RawColorSpace::Bt2020, RawGamma::Bt2020),
        (RawColorSpace::Bt709, RawGamma::CanonLog2),
        (RawColorSpace::Bt2020, RawGamma::CanonLog2),
        (RawColorSpace::Bt709, RawGamma::CanonLog3),
        (RawColorSpace::Bt2020, RawGamma::CanonLog3),
        (RawColorSpace::Bt709, RawGamma::WideDr),
        (RawColorSpace::Bt2020, RawGamma::WideDr),
        (RawColorSpace::Bt709, RawGamma::Cmt709),
        (RawColorSpace::Bt709, RawGamma::Canon709),
        (RawColorSpace::DciP3, RawGamma::Dci),
        (RawColorSpace::DciP3, RawGamma::CanonLog2),
        (RawColorSpace::DciP3, RawGamma::CanonLog3),
        (RawColorSpace::Bt2020, RawGamma::Pq),
        (RawColorSpace::Bt2020, RawGamma::Hlg),
    ];

    /// The oracle's folder and the shipped model, or `None` (with a printed note) when one is missing.
    fn oracle_folder_and_model() -> Option<(PathBuf, String)> {
        let data = crate::support::test_support::reference_folder("color-tables/data")?;
        let model = Path::new(env!("CARGO_MANIFEST_DIR")).join("assets").join(raw_color_tables::COLOUR_MODEL_FILE_NAME);
        Some((data, model.to_string_lossy().into_owned()))
    }

    fn read_words(path: &Path) -> Vec<u16> {
        let bytes = std::fs::read(path).unwrap_or_else(|error| panic!("{}: {error}", path.display()));
        bytes.chunks_exact(2).map(|chunk| u16::from_le_bytes([chunk[0], chunk[1]])).collect()
    }

    /// The formula table of a profile, whatever the engine-wide choice is.
    fn formulas(color_space: RawColorSpace, gamma: RawGamma) -> Arc<RawProfileLut> {
        let source = raw_color_tables::source();
        raw_color_tables::set_source(raw_color_tables::RawColorTableSource::Formulas);
        let table = RawProfileLut::for_r5c_output(color_space, gamma, false);
        raw_color_tables::set_source(source);
        table.unwrap()
    }

    #[test]
    fn the_description_of_the_nodes_is_that_of_the_csharp_engine() {
        let Some((folder, _)) = oracle_folder_and_model() else { return };
        let _state = test_state::exclusive();
        let mut mismatches = 0;
        for (space, gamma) in [
            (RawColorSpace::Bt709, RawGamma::Bt709),
            (RawColorSpace::Bt2020, RawGamma::Pq),
            (RawColorSpace::DciP3, RawGamma::Dci),
        ] {
            let name = format!("describe-{}-{}.bin", space as i32, gamma as i32);
            let bytes = std::fs::read(folder.join(&name)).unwrap();
            let expected: Vec<u32> =
                bytes.chunks_exact(4).map(|chunk| u32::from_le_bytes(chunk.try_into().unwrap())).collect();
            let actual = ColourModel::describe(formulas(space, gamma).nodes(), space, gamma).unwrap();
            assert_eq!(expected.len(), actual.len(), "{name}: length");
            let mut different = 0;
            for (index, (wanted, got)) in expected.iter().zip(&actual).enumerate() {
                if *wanted != got.to_bits() {
                    different += 1;
                    if different <= 5 {
                        println!(
                            "{name}: node {} input {}: C# {}, Rust {got}",
                            index / ColourModel::INPUTS,
                            index % ColourModel::INPUTS,
                            f32::from_bits(*wanted)
                        );
                    }
                }
            }

            println!("{name}: {} numbers, {different} mismatches", expected.len());
            mismatches += different;
        }

        assert_eq!(0, mismatches);
    }

    #[test]
    fn the_tables_corrected_by_the_shipped_model_are_those_of_the_csharp_engine() {
        let Some((folder, model_path)) = oracle_folder_and_model() else { return };
        let _state = test_state::exclusive();
        let cache = ColourModel::cache_directory();
        ColourModel::set_cache_directory(None);
        let model = Arc::new(ColourModel::try_load(&model_path).expect("the shipped model is a model"));
        let mut mismatches = 0;
        for (space, gamma) in PROFILES {
            let name = format!("model-{}-{}.bin", space as i32, gamma as i32);
            let expected = read_words(&folder.join(&name));
            let plain = formulas(space, gamma);
            let corrected = RawProfileLut::model_output(space, gamma, &model).unwrap().expect("the model covers the profile");
            let actual = corrected.nodes();
            assert_eq!(expected.len(), actual.len(), "{name}: length");
            let different = expected.iter().zip(actual).filter(|(wanted, got)| wanted != got).count();
            let changed = plain.nodes().iter().zip(actual).filter(|(formula, got)| formula != got).count();
            println!(
                "{name}: {} words, {different} mismatches ({changed} words differ from the formulas)",
                expected.len()
            );
            mismatches += different;
        }

        ColourModel::set_cache_directory(cache);
        assert_eq!(0, mismatches);
    }

    #[test]
    fn the_kept_tables_have_the_names_and_the_bytes_of_the_csharp_engine() {
        let Some((folder, model_path)) = oracle_folder_and_model() else { return };
        let kept_by_csharp: Vec<PathBuf> = match std::fs::read_dir(folder.join("cache-cs")) {
            Ok(files) => files.map(|file| file.unwrap().path()).collect(),
            Err(_) => {
                println!("skipped: the oracle has not written its cache file");
                return;
            }
        };
        assert_eq!(1, kept_by_csharp.len());
        let name = kept_by_csharp[0].file_name().unwrap().to_owned();
        let csharp_bytes = std::fs::read(&kept_by_csharp[0]).unwrap();

        let _state = test_state::exclusive();
        let cache = ColourModel::cache_directory();
        let (space, gamma) = (RawColorSpace::Bt709, RawGamma::Bt709);
        let plain = formulas(space, gamma);
        let model = ColourModel::try_load(&model_path).expect("the shipped model is a model");

        // The file the port writes is the file the C# wrote.
        let written = ScratchFolder::new("colour-model-cache-written");
        ColourModel::set_cache_directory(Some(written.folder_path().join("cache")));
        let built = model.correct(plain.nodes(), space, gamma).unwrap().unwrap();
        let files: Vec<PathBuf> =
            std::fs::read_dir(written.folder_path().join("cache")).unwrap().map(|file| file.unwrap().path()).collect();
        assert_eq!(1, files.len());
        assert_eq!(Some(name.as_os_str()), files[0].file_name());
        let rust_bytes = std::fs::read(&files[0]).unwrap();
        let different = csharp_bytes.iter().zip(&rust_bytes).filter(|(wanted, got)| wanted != got).count();
        println!(
            "{}: {} bytes written by the C#, {} by the port, {different} mismatches",
            name.to_string_lossy(),
            csharp_bytes.len(),
            rust_bytes.len()
        );
        assert_eq!(csharp_bytes.len(), rust_bytes.len());
        assert_eq!(0, different);

        // The port reads the file the C# wrote, whatever it holds: here with one word marked.
        let read = ScratchFolder::new("colour-model-cache-read");
        let mut marked = csharp_bytes.clone();
        marked[200] ^= 1;
        std::fs::write(read.folder_path().join(&name), &marked).unwrap();
        ColourModel::set_cache_directory(Some(read.folder_path().to_path_buf()));
        let kept = model.correct(plain.nodes(), space, gamma).unwrap().unwrap();
        ColourModel::set_cache_directory(cache);
        let mut expected = built;
        expected[100] ^= 1;
        assert!(expected == kept, "the table kept by the C# was not read back");
        assert_eq!(1, std::fs::read_dir(read.folder_path()).unwrap().count());
    }
}
