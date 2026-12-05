//! Port of src/DoubleFish.Core/Color/RawProfileLut.cs.
//!
//! A camera colour transform. The RAW developer consumes RGB48 log codes with 64 units per 10-bit
//! code. Its cube uses the upper eleven input bits and floors the weighted integer sum (reference
//! note 09).
//!
//! The tables the C# keeps in `Lazy<RawProfileLut>` statics and `ConcurrentDictionary` caches are
//! shared here as `Arc<RawProfileLut>`: what the C# tests compare with `Assert.Same` is
//! `Arc::ptr_eq`. The static members of the C# class are associated functions.

use std::collections::HashMap;
use std::io::Read;
use std::sync::{Arc, Mutex, PoisonError};

use rayon::prelude::*;
use sha2::{Digest, Sha256};

use super::log_curves::{self, LogCurve};
use super::matrix3x3::Vector3;
use super::numeric::{clamp_f32, to_u16_f32};
use super::colour_model::ColourModel;
use super::raw_color_tables::{self, RawColorTableSource};
use super::raw_output_transform::RawOutputTransform;
use super::{r5_mark_ii_analysis_gamut, r5c_output_color, raw_transfer};
use super::{throw_if_cancellation_requested, Error, Result};
use crate::api::{RawColorSpace, RawGamma};
use crate::CancellationToken;

const SIZE: usize = 33;
const CHANNELS: usize = 3;
const ENTRY_SIZE: usize = CHANNELS * size_of::<u16>();
const TABLE_BYTES: usize = SIZE * SIZE * SIZE * ENTRY_SIZE;
const LOCAL_R5C_PARALLAX_TABLE_SHA256: &str = "F61992FE6D811F532F3B5504D6D67742C0F4D641CE8D8A515F6142B279AD6D96";

/// The C# delegate `Func<Vector3, (ushort Red, ushort Green, ushort Blue)>` of the table generator.
type Encode<'a> = &'a (dyn Fn(Vector3) -> (u16, u16, u16) + Sync);

/// Matches the developer's float32 stretch and truncation.
pub(crate) fn expand_video_range(code: i32) -> u16 {
    to_u16_f32(clamp_f32((code as f32 - 4096.0) / 56064.0 * 65535.0, 0.0, 65535.0))
}

/// One of Canon's files in the user's `CanonLUTs` folder and how its cube is used.
#[derive(Clone, Copy)]
struct LocalTable {
    file_name: &'static str,
    sha256: &'static str,
    stretch: bool,
    hdr_gamma: Option<RawGamma>,
}

/// The C# `InstalledTable(fileName, expectedSha256, stretch: false, hdrGamma: null)`.
const fn installed_table(
    file_name: &'static str,
    expected_sha256: &'static str,
    stretch: bool,
    hdr_gamma: Option<RawGamma>,
) -> LocalTable {
    LocalTable { file_name, sha256: expected_sha256, stretch, hdr_gamma }
}

const LOCAL_STABILIZATION_ANALYSIS: LocalTable = installed_table(
    "CinemaGamut_CanonLog2-to-BT709_CanonLog2_V2.bin",
    RawProfileLut::LOCAL_R5C_STABILIZATION_TABLE_SHA256,
    false,
    None,
);
const LOCAL_PARALLAX_ANALYSIS: LocalTable =
    installed_table("CinemaGamut_CanonLog2-to-BT709_BT709_V2.bin", LOCAL_R5C_PARALLAX_TABLE_SHA256, false, None);

const LOCAL_R5C_OUTPUT: [((RawColorSpace, RawGamma), LocalTable); 15] = [
    ((RawColorSpace::Bt709, RawGamma::CanonLog2), LOCAL_STABILIZATION_ANALYSIS),
    ((RawColorSpace::Bt709, RawGamma::Bt709), LOCAL_PARALLAX_ANALYSIS),
    (
        (RawColorSpace::Bt709, RawGamma::CanonLog3),
        installed_table(
            "CinemaGamut_CanonLog2-to-BT709_CanonLog3_V2.bin",
            "8BACE35A58C819C9BD48F7E582B15B8AC84C9165318387D8333881ECE92274DA",
            false,
            None,
        ),
    ),
    (
        (RawColorSpace::Bt709, RawGamma::WideDr),
        installed_table(
            "CinemaGamut_CanonLog2-to-BT709_WideDR_V2.bin",
            "BD69409560EC1D1C093B94686EB25D1036273E9C0EA3792582ED93CEE0269C1F",
            true,
            None,
        ),
    ),
    (
        (RawColorSpace::Bt709, RawGamma::Cmt709),
        installed_table(
            "CinemaGamut_CanonLog2-to-BT709_CMT709.bin",
            "59AD2C370C93F97B47E5F87C7FB06E6682D802B075990C60A2D013D7CEBF0D7D",
            false,
            None,
        ),
    ),
    (
        (RawColorSpace::Bt709, RawGamma::Canon709),
        installed_table(
            "CinemaGamut_CanonLog2-to-BT709_Canon709.bin",
            "88B7A9B482EFA69DDB8EFB038B18345909DCFA1DF0909136BAEB95812358DFD2",
            false,
            None,
        ),
    ),
    (
        (RawColorSpace::Bt2020, RawGamma::CanonLog2),
        installed_table(
            "CinemaGamut_CanonLog2-to-BT2020_CanonLog2_V2.bin",
            "AE48AB0D27B74BD6AF23BC5A4FC2BAD5D28AA0B69491143B869634C9D2CFBD18",
            false,
            None,
        ),
    ),
    (
        (RawColorSpace::Bt2020, RawGamma::CanonLog3),
        installed_table(
            "CinemaGamut_CanonLog2-to-BT2020_CanonLog3_V2.bin",
            "A80B5D71208E19786E33F686CAC9463E636487BAF6E3F88EBEE38E116F912748",
            false,
            None,
        ),
    ),
    (
        (RawColorSpace::Bt2020, RawGamma::Bt2020),
        installed_table(
            "CinemaGamut_CanonLog2-to-BT2020_BT709_V2.bin",
            "634C26957EBB8204EBC419EA8089D6B284A9F23C02BC30ED45A596C278A6CF1C",
            false,
            None,
        ),
    ),
    (
        (RawColorSpace::Bt2020, RawGamma::WideDr),
        installed_table(
            "CinemaGamut_CanonLog2-to-BT2020_WideDR_V2.bin",
            "0676F7BB149AF82BCDAE6E658084E6C4ADD4B78D88EEF605BB449652F2A6E7EC",
            true,
            None,
        ),
    ),
    (
        (RawColorSpace::Bt2020, RawGamma::Pq),
        installed_table(
            "CinemaGamut_BT2100PQ-to-BT2020_BT2100PQ_V2.bin",
            "5A4BE501A65EDCBC26617FFCCE5FE9D98D1D545DC028AEB9DC5D92A42E4B6FD0",
            true,
            Some(RawGamma::Pq),
        ),
    ),
    (
        (RawColorSpace::Bt2020, RawGamma::Hlg),
        installed_table(
            "CinemaGamut_BT2100HLG-to-BT2020_BT2100HLG_V2.bin",
            "9863F11D8582EBCA2FA3B7490DBA4652E965FE6660C4439FA4CD82A09CC6D6D6",
            true,
            Some(RawGamma::Hlg),
        ),
    ),
    (
        (RawColorSpace::DciP3, RawGamma::CanonLog2),
        installed_table(
            "CinemaGamut_CanonLog2-to-DCIP3_CanonLog2_V2.bin",
            "38D8DD6C72A64A3F19BD1D5360EB8AC31C8D95B0126D3F5E93643672FCABA466",
            false,
            None,
        ),
    ),
    (
        (RawColorSpace::DciP3, RawGamma::CanonLog3),
        installed_table(
            "CinemaGamut_CanonLog2-to-DCIP3_CanonLog3_V2.bin",
            "F60666245AF0DEC5E4326FFCB29DB58BAEE3404931CE450BC2146D21027150C0",
            false,
            None,
        ),
    ),
    (
        (RawColorSpace::DciP3, RawGamma::Dci),
        installed_table(
            "CinemaGamut_CanonLog2-to-DCIP3_DCI_V2.bin",
            "DB0E035454D1B43443E64A9FE47E97095F7A12E620928380D3D26E91FE321C28",
            true,
            None,
        ),
    ),
];

/// A C# `Lazy<RawProfileLut>`: the table is built by the first caller while the others wait. A
/// build that fails is tried again by the next caller.
struct LazyTable(Mutex<Option<Arc<RawProfileLut>>>);

impl LazyTable {
    const fn new() -> LazyTable {
        LazyTable(Mutex::new(None))
    }

    fn value(&self, build: impl FnOnce() -> Result<RawProfileLut>) -> Result<Arc<RawProfileLut>> {
        let mut table = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(table) = table.as_ref() {
            return Ok(Arc::clone(table));
        }

        let built = Arc::new(build()?);
        *table = Some(Arc::clone(&built));
        Ok(built)
    }
}

/// The key of the caches the C# declares with `StringComparer.OrdinalIgnoreCase`: the text with
/// every character in its simple upper case.
pub(super) fn ordinal_ignore_case_key(text: &str) -> String {
    text.chars()
        .map(|character| {
            let mut upper = character.to_uppercase();
            match (upper.next(), upper.next()) {
                (Some(single), None) => single,
                _ => character,
            }
        })
        .collect()
}

static GENERATED: Mutex<Option<HashMap<(RawColorSpace, RawGamma), Arc<LazyTable>>>> = Mutex::new(None);
static STABILIZATION_ANALYSIS: LazyTable = LazyTable::new();
// Keyed by folder and file, so a changed folder is read afresh. A table that
// did not verify stays `None` for that folder until the program restarts.
static LOCAL_TABLES: Mutex<Option<HashMap<String, Option<Arc<RawProfileLut>>>>> = Mutex::new(None);
/// The C# key is (space, gamma, model) with the model compared by reference: here the address of
/// the model, which the entry keeps alive.
type ModelTables = HashMap<(RawColorSpace, RawGamma, usize), (Arc<ColourModel>, Arc<RawProfileLut>)>;
static MODEL_TABLES: Mutex<Option<ModelTables>> = Mutex::new(None);

static R5C_BT709: LazyTable = LazyTable::new();
static R5C_BT2020_SDR: LazyTable = LazyTable::new();
static R5C_BT709_LOG2: LazyTable = LazyTable::new();
static R5C_BT2020_LOG2: LazyTable = LazyTable::new();
static R5C_BT709_LOG3: LazyTable = LazyTable::new();
static R5C_BT2020_LOG3: LazyTable = LazyTable::new();
static R5C_WIDE_DR_BT709: LazyTable = LazyTable::new();
static R5C_WIDE_DR_BT2020: LazyTable = LazyTable::new();
static R5C_CMT709: LazyTable = LazyTable::new();
static R5C_CANON709: LazyTable = LazyTable::new();
static R5C_DCI: LazyTable = LazyTable::new();
static R5C_DCI_LOG2: LazyTable = LazyTable::new();
static R5C_DCI_LOG3: LazyTable = LazyTable::new();
static R5C_PQ: LazyTable = LazyTable::new();
static R5C_HLG: LazyTable = LazyTable::new();

/// A 33 x 33 x 33 cube of output codes, red fastest, with what [`RawProfileLut::sample`] needs to use it.
pub(crate) struct RawProfileLut {
    nodes: Vec<u16>,
    stretch: bool,
    hdr_pre_table: Option<&'static [u16]>,
    uses_installed_data: bool,
}

impl RawProfileLut {
    pub(crate) const LOCAL_R5C_STABILIZATION_TABLE_SHA256: &'static str =
        "0D727B04408C59AEF954D95A6A371B65064F9FDBE6065C6FA20D2753223BC5AC";
    /// How many 16-bit words a cube has.
    pub(crate) const NODE_WORDS: usize = TABLE_BYTES / size_of::<u16>();

    /// The C# defaults are `stretch: false` and `hdrGamma: null`.
    ///
    /// # Panics
    /// For an `hdr_gamma` other than PQ and HLG (the C# throws `ArgumentOutOfRangeException` from
    /// `RawTransfer.GetHdrPreTable`).
    pub(crate) fn new(nodes: Vec<u16>, stretch: bool, hdr_gamma: Option<RawGamma>) -> RawProfileLut {
        RawProfileLut {
            nodes,
            stretch,
            hdr_pre_table: hdr_gamma.map(raw_transfer::get_hdr_pre_table),
            uses_installed_data: false,
        }
    }

    /// Whether the cube is one of Canon's own files.
    pub(crate) fn uses_installed_data(&self) -> bool {
        self.uses_installed_data
    }

    /// The general formulas of an output profile.
    ///
    /// # Errors
    /// [`Error::ArgumentOutOfRange`] for a colour space other than BT.709, BT.2020 and DCI-P3.
    pub(crate) fn for_output(color_space: RawColorSpace, gamma: RawGamma) -> Result<Arc<RawProfileLut>> {
        let table = {
            let mut generated = GENERATED.lock().unwrap_or_else(PoisonError::into_inner);
            Arc::clone(
                generated.get_or_insert_with(HashMap::new).entry((color_space, gamma)).or_insert_with(|| Arc::new(LazyTable::new())),
            )
        };
        table.value(|| {
            let transform = RawOutputTransform::new(color_space, gamma)?;
            Ok(Self::generate(&|rgb| transform.encode(rgb), false, None))
        })
    }

    pub(crate) fn for_r5_mark_ii_accuracy() -> Arc<RawProfileLut> {
        STABILIZATION_ANALYSIS
            .value(|| Ok(Self::generate(&r5_mark_ii_analysis_gamut::encode, false, None)))
            .expect("the analysis table has no way to fail")
    }

    pub(crate) fn for_r5c_stabilization() -> Arc<RawProfileLut> {
        Self::for_r5_mark_ii_accuracy()
    }

    pub(crate) fn installed_r5c_stabilization_table() -> Option<Arc<RawProfileLut>> {
        Self::load_local_r5c_table(LOCAL_STABILIZATION_ANALYSIS, raw_color_tables::active_directory().as_deref())
    }

    pub(crate) fn installed_r5c_parallax_table() -> Option<Arc<RawProfileLut>> {
        Self::load_local_r5c_table(LOCAL_PARALLAX_ANALYSIS, raw_color_tables::active_directory().as_deref())
    }

    /// How many external tables DoubleFish supports.
    pub(crate) fn local_r5c_table_count() -> i32 {
        LOCAL_R5C_OUTPUT.len() as i32
    }

    /// How many expected tables are present and verified in a folder.
    pub(crate) fn count_local_r5c_tables(directory: &str) -> i32 {
        LOCAL_R5C_OUTPUT
            .iter()
            .filter(|(_, table)| Self::load_local_r5c_table(*table, Some(directory)).is_some())
            .count() as i32
    }

    /// The verified table for an output profile, or `None` when no matching table verifies.
    pub(crate) fn local_r5c_output_table(
        color_space: RawColorSpace,
        gamma: RawGamma,
        directory: Option<&str>,
    ) -> Option<Arc<RawProfileLut>> {
        let (_, table) = LOCAL_R5C_OUTPUT.iter().find(|(profile, _)| *profile == (color_space, gamma))?;
        Self::load_local_r5c_table(*table, directory)
    }

    fn load_local_r5c_table(table: LocalTable, directory: Option<&str>) -> Option<Arc<RawProfileLut>> {
        let directory = directory.filter(|text| !text.is_empty())?;
        let path = std::path::Path::new(directory).join(table.file_name).to_string_lossy().into_owned();
        let key = ordinal_ignore_case_key(&path);
        if let Some(known) =
            LOCAL_TABLES.lock().unwrap_or_else(PoisonError::into_inner).get_or_insert_with(HashMap::new).get(&key)
        {
            return known.clone();
        }

        // As `ConcurrentDictionary.GetOrAdd` with a factory: the file is read outside the lock, and
        // of two callers that read at once, both get the table that was stored first.
        let read =
            Self::read_local_r5c_table(&path, table.sha256, table.stretch, table.hdr_gamma).map(Arc::new);
        LOCAL_TABLES
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .get_or_insert_with(HashMap::new)
            .entry(key)
            .or_insert(read)
            .clone()
    }

    /// Reads one of Canon's cubes: `None` unless the file has the size of a cube and the expected
    /// SHA-256 (upper-case hexadecimal). The C# defaults are `stretch: false` and `hdrGamma: null`.
    ///
    /// # Panics
    /// As [`RawProfileLut::new`].
    pub(crate) fn read_local_r5c_table(
        path: &str,
        expected_sha256: &str,
        stretch: bool,
        hdr_gamma: Option<RawGamma>,
    ) -> Option<RawProfileLut> {
        // A file that cannot be opened or read is no table (the C# catches `IOException` and
        // `UnauthorizedAccessException`).
        let mut file = std::fs::File::open(path).ok()?;
        if file.metadata().ok()?.len() != TABLE_BYTES as u64 {
            return None;
        }

        let mut bytes = vec![0_u8; TABLE_BYTES];
        file.read_exact(&mut bytes).ok()?;
        if to_hex_string(&Sha256::digest(&bytes)) != expected_sha256 {
            return None;
        }

        let words = bytes.chunks_exact(size_of::<u16>()).map(|word| u16::from_le_bytes([word[0], word[1]])).collect();
        let mut table = RawProfileLut::new(words, stretch, hdr_gamma);
        table.uses_installed_data = true;
        Some(table)
    }

    /// The table of an output profile as Canon's RAW development has it for every body of the V2
    /// class, which is every body DoubleFish develops (reference note 09, 2.4). In order: the
    /// verified table when the caller may use it and the user's copy verifies; the formulas with the
    /// colour model's correction when its file is there; the formulas.
    /// [`RawColorTableSource::Formulas`] stops at the formulas and
    /// [`RawColorTableSource::ColourModel`] uses DoubleFish's own data.
    ///
    /// The C# default of `use_installed_tables` is `false`.
    ///
    /// # Errors
    /// [`Error::Argument`] for an output profile without an R5 C calibration.
    pub(crate) fn for_r5c_output(
        color_space: RawColorSpace,
        gamma: RawGamma,
        use_installed_tables: bool,
    ) -> Result<Arc<RawProfileLut>> {
        if use_installed_tables {
            if let Some(local) =
                Self::local_r5c_output_table(color_space, gamma, raw_color_tables::active_directory().as_deref())
            {
                return Ok(local);
            }
        }

        if let Some(corrected) = Self::active_model_output(color_space, gamma)? {
            return Ok(corrected);
        }

        Self::generated_r5c_output(color_space, gamma)
    }

    /// The formula table of a profile corrected by the colour model, or `None` when there is no
    /// model file or the model was not made with this formula table. (The private two-argument
    /// `ModelOutput` of the C#.)
    fn active_model_output(color_space: RawColorSpace, gamma: RawGamma) -> Result<Option<Arc<RawProfileLut>>> {
        if raw_color_tables::source() != RawColorTableSource::Formulas {
            if let Some(model) = ColourModel::active() {
                return Self::model_output(color_space, gamma, &model);
            }
        }

        Ok(None)
    }

    /// The formula table of a profile corrected by `model`, or `None` when the model was not made
    /// with this formula table.
    ///
    /// # Errors
    /// [`Error::Argument`] for an output profile without an R5 C calibration.
    pub(crate) fn model_output(
        color_space: RawColorSpace,
        gamma: RawGamma,
        model: &Arc<ColourModel>,
    ) -> Result<Option<Arc<RawProfileLut>>> {
        let key = (color_space, gamma, Arc::as_ptr(model) as usize);
        if let Some((_, corrected)) =
            MODEL_TABLES.lock().unwrap_or_else(PoisonError::into_inner).get_or_insert_with(HashMap::new).get(&key)
        {
            return Ok(Some(Arc::clone(corrected)));
        }

        let formulas = Self::generated_r5c_output(color_space, gamma)?;
        let Some(corrected) = model.correct(&formulas.nodes, color_space, gamma)? else {
            return Ok(None);
        };
        let table = Arc::new(RawProfileLut {
            nodes: corrected,
            stretch: formulas.stretch,
            // The C# passes the gamma again when the formulas have a pre-table: the same table.
            hdr_pre_table: formulas.hdr_pre_table,
            uses_installed_data: false,
        });
        let mut corrected = MODEL_TABLES.lock().unwrap_or_else(PoisonError::into_inner);
        let (_, stored) =
            corrected.get_or_insert_with(HashMap::new).entry(key).or_insert_with(|| (Arc::clone(model), table));
        Ok(Some(Arc::clone(stored)))
    }

    /// Selects the applicable sidecar without evaluating its networks.
    ///
    /// # Errors
    /// [`Error::Argument`] for an output profile without an R5 C calibration, when a model is active.
    pub(crate) fn compatible_output_colour_model(
        color_space: RawColorSpace,
        gamma: RawGamma,
    ) -> Result<Option<Arc<ColourModel>>> {
        if raw_color_tables::source() != RawColorTableSource::Formulas {
            if let Some(model) = ColourModel::active() {
                if model.matches(&Self::generated_r5c_output(color_space, gamma)?.nodes, color_space, gamma)? {
                    return Ok(Some(model));
                }
            }
        }

        Ok(None)
    }

    fn generated_r5c_output(color_space: RawColorSpace, gamma: RawGamma) -> Result<Arc<RawProfileLut>> {
        match (color_space, gamma) {
            (RawColorSpace::Bt709, RawGamma::Bt709) => R5C_BT709.value(|| {
                let transform = RawOutputTransform::new(RawColorSpace::Bt709, RawGamma::Bt709)?;
                Ok(Self::generate(&|rgb| transform.encode_r5c_bt709(rgb), false, None))
            }),
            (RawColorSpace::Bt2020, RawGamma::Bt2020) => R5C_BT2020_SDR.value(|| {
                let transform = RawOutputTransform::new(RawColorSpace::Bt2020, RawGamma::Bt2020)?;
                Ok(Self::generate(&|rgb| transform.encode_r5c_bt2020_sdr(rgb), false, None))
            }),
            (RawColorSpace::Bt709, RawGamma::CanonLog2) => R5C_BT709_LOG2.value(|| {
                let transform = RawOutputTransform::new(RawColorSpace::Bt709, RawGamma::CanonLog2)?;
                Ok(Self::generate(&|rgb| transform.encode_r5c_bt709_log2(rgb), false, None))
            }),
            (RawColorSpace::Bt2020, RawGamma::CanonLog2) => R5C_BT2020_LOG2.value(|| {
                let transform = RawOutputTransform::new(RawColorSpace::Bt2020, RawGamma::CanonLog2)?;
                Ok(Self::generate(&|rgb| transform.encode_r5c_bt2020_log2(rgb), false, None))
            }),
            (RawColorSpace::Bt709, RawGamma::CanonLog3) => {
                R5C_BT709_LOG3.value(|| Self::generate_r5c_log3(RawColorSpace::Bt709))
            }
            (RawColorSpace::Bt2020, RawGamma::CanonLog3) => {
                R5C_BT2020_LOG3.value(|| Self::generate_r5c_log3(RawColorSpace::Bt2020))
            }
            (RawColorSpace::Bt709, RawGamma::WideDr) => {
                R5C_WIDE_DR_BT709.value(|| Self::generate_r5c_wide_dr(RawColorSpace::Bt709))
            }
            (RawColorSpace::Bt2020, RawGamma::WideDr) => {
                R5C_WIDE_DR_BT2020.value(|| Self::generate_r5c_wide_dr(RawColorSpace::Bt2020))
            }
            (RawColorSpace::Bt709, RawGamma::Cmt709) => R5C_CMT709.value(Self::generate_r5c_cmt709),
            (RawColorSpace::Bt709, RawGamma::Canon709) => R5C_CANON709.value(|| {
                let transform = RawOutputTransform::new(RawColorSpace::Bt709, RawGamma::Canon709)?;
                Ok(Self::generate(&|rgb| transform.encode_r5c_canon709(rgb), false, None))
            }),
            (RawColorSpace::DciP3, RawGamma::Dci) => R5C_DCI.value(|| {
                let transform = RawOutputTransform::new(RawColorSpace::DciP3, RawGamma::Dci)?;
                Ok(Self::generate(&|rgb| transform.encode_r5c_dci(rgb), true, None))
            }),
            (RawColorSpace::DciP3, RawGamma::CanonLog2) => R5C_DCI_LOG2.value(|| {
                let transform = RawOutputTransform::new(RawColorSpace::DciP3, RawGamma::CanonLog2)?;
                Ok(Self::generate(&|rgb| transform.encode_r5c_dci_log(rgb), false, None))
            }),
            (RawColorSpace::DciP3, RawGamma::CanonLog3) => R5C_DCI_LOG3.value(|| {
                let transform = RawOutputTransform::new(RawColorSpace::DciP3, RawGamma::CanonLog3)?;
                Ok(Self::generate(&|rgb| transform.encode_r5c_dci_log(rgb), false, None))
            }),
            (RawColorSpace::Bt2020, RawGamma::Pq) => R5C_PQ.value(|| Self::generate_r5c_hdr(RawGamma::Pq)),
            (RawColorSpace::Bt2020, RawGamma::Hlg) => R5C_HLG.value(|| Self::generate_r5c_hdr(RawGamma::Hlg)),
            _ => Err(Error::Argument("This output profile has no R5 C calibration.".to_string())),
        }
    }

    fn generate_r5c_wide_dr(color_space: RawColorSpace) -> Result<RawProfileLut> {
        let transform = RawOutputTransform::new(color_space, RawGamma::WideDr)?;
        const FIRST_TONE_NODE_ABOVE_TOE: usize = 4;
        let mut tone_axis = vec![0.0_f64; SIZE - FIRST_TONE_NODE_ABOVE_TOE + 1];
        let mut neutral_tone = vec![0_u16; tone_axis.len()];
        neutral_tone[0] = r5c_output_color::pack_wide_dr_video_level(0);
        for node in FIRST_TONE_NODE_ABOVE_TOE..SIZE {
            let index = node - FIRST_TONE_NODE_ABOVE_TOE + 1;
            let reflectance = log_curves::decode(LogCurve::CanonLog2, node as f64 / (SIZE as f64 - 1.0)) / 0.9;
            tone_axis[index] = reflectance;
            let neutral = Vector3::new(reflectance, reflectance, reflectance);
            neutral_tone[index] = r5c_output_color::pack_wide_dr_video_level(transform.encode(neutral).0);
        }

        Ok(Self::generate(
            &|rgb| transform.encode_r5c_wide_dr(rgb, color_space, &tone_axis, &neutral_tone),
            true,
            None,
        ))
    }

    fn generate_r5c_cmt709() -> Result<RawProfileLut> {
        let transform = RawOutputTransform::new(RawColorSpace::Bt709, RawGamma::Cmt709)?;
        let mut tone_axis = vec![0.0_f64; SIZE];
        let mut neutral_tone = vec![0_u16; SIZE];
        let mut previous = 0_u16;
        for i in 0..neutral_tone.len() {
            let reflectance = log_curves::decode(LogCurve::CanonLog2, i as f64 / (SIZE as f64 - 1.0)) / 0.9;
            tone_axis[i] = reflectance;
            let neutral = Vector3::new(reflectance, reflectance, reflectance);
            previous = previous.max(r5c_output_color::refine_cmt709(neutral, transform.encode(neutral)).0);
            neutral_tone[i] = previous;
        }

        Ok(Self::generate(&|rgb| transform.encode_r5c_cmt709(rgb, &tone_axis, &neutral_tone), false, None))
    }

    fn generate_r5c_log3(color_space: RawColorSpace) -> Result<RawProfileLut> {
        let transform = RawOutputTransform::new(color_space, RawGamma::CanonLog3)?;
        Ok(Self::generate(&|rgb| transform.encode_r5c_log3(rgb, color_space == RawColorSpace::Bt709), false, None))
    }

    fn generate_r5c_hdr(gamma: RawGamma) -> Result<RawProfileLut> {
        let transform = RawOutputTransform::new(RawColorSpace::Bt2020, gamma)?;
        Ok(Self::generate(&|rgb| transform.encode_r5c_hdr(rgb), true, Some(gamma)))
    }

    /// Evaluates `encode` at every node of the lattice, blue outermost and red fastest. The C#
    /// walks the nodes in order; here the blue planes are spread over the threads, which gives the
    /// same table whatever their number because `encode` depends on its argument only.
    ///
    /// # Panics
    /// As [`RawProfileLut::new`], and when `encode` panics.
    fn generate(encode: Encode<'_>, stretch: bool, hdr_gamma: Option<RawGamma>) -> RawProfileLut {
        let mut nodes = vec![0_u16; Self::NODE_WORDS];
        let mut axis = [0.0_f64; SIZE];
        // HDR samples the packed video range after the pre-table. Its axis also includes
        // the low and high guard nodes so it can interpolate across the nominal endpoints.
        for (i, value) in axis.iter_mut().enumerate() {
            *value = match hdr_gamma {
                Some(gamma) => raw_transfer::decode_hdr_video_code((i as i32) << 11, gamma)
                    .expect("the codes of the lattice are inside the 16-bit range"),
                None => log_curves::decode(LogCurve::CanonLog2, i as f64 / (SIZE as f64 - 1.0)) / 0.9,
            };
        }

        // Threads of their own, not the shared pool of `rayon`: the callers hold the lock of a
        // `LazyTable` here, and a pool thread that waits for its planes takes up other work of the
        // pool meanwhile, which could be a request for this very table.
        let threads = std::thread::available_parallelism().map_or(1, usize::from).min(SIZE);
        let mut shares: Vec<Vec<(usize, &mut [u16])>> = (0..threads).map(|_| Vec::new()).collect();
        for (blue_index, plane) in nodes.chunks_mut(SIZE * SIZE * CHANNELS).enumerate() {
            shares[blue_index % threads].push((blue_index, plane));
        }
        let axis = &axis;
        std::thread::scope(|scope| {
            for share in shares {
                scope.spawn(move || {
                    for (blue_index, plane) in share {
                        let blue = axis[blue_index];
                        let mut index = 0;
                        for &green in axis {
                            for &red in axis {
                                (plane[index], plane[index + 1], plane[index + 2]) = encode(Vector3::new(red, green, blue));
                                index += CHANNELS;
                            }
                        }
                    }
                });
            }
        });

        RawProfileLut::new(nodes, stretch, hdr_gamma)
    }

    /// The cube's nodes, the stretch flag and the HDR pre-table, as [`RawProfileLut::sample`] uses
    /// them (for the GPU table kernel: `color::device_frame_developers` with the cargo feature `gpu`).
    pub fn worker_tables(&self) -> (&[u16], bool, Option<&'static [u16]>) {
        (&self.nodes, self.stretch, self.hdr_pre_table)
    }

    /// The cube: `NODE_WORDS` output codes, three per node, red fastest and blue slowest.
    // GPU seam: doublefish-gpu
    pub fn nodes(&self) -> &[u16] {
        &self.nodes
    }

    /// Whether the interpolated codes are video levels that are expanded to the full range.
    // GPU seam: doublefish-gpu
    pub fn stretch(&self) -> bool {
        self.stretch
    }

    /// The 65536-entry table the input codes go through before the cube, for the PQ and HLG profiles.
    // GPU seam: doublefish-gpu
    pub fn hdr_pre_table(&self) -> Option<&'static [u16]> {
        self.hdr_pre_table
    }

    /// Looks one colour up: tetrahedral interpolation between the four nodes around it, with
    /// six-bit weights and a floored integer sum. `output` takes the three codes.
    ///
    /// # Panics
    /// When `output` has fewer than three elements.
    pub(crate) fn sample(&self, mut red: u16, mut green: u16, mut blue: u16, output: &mut [u16]) {
        if let Some(hdr_pre_table) = self.hdr_pre_table {
            red = hdr_pre_table[usize::from(red)];
            green = hdr_pre_table[usize::from(green)];
            blue = hdr_pre_table[usize::from(blue)];
        }

        let corner = (usize::from(blue >> 11) * SIZE * SIZE + usize::from(green >> 11) * SIZE + usize::from(red >> 11))
            * CHANNELS;
        // (weight, stride)
        let mut first = (i32::from((red >> 5) & 63), CHANNELS);
        let mut middle = (i32::from((green >> 5) & 63), SIZE * CHANNELS);
        let mut last = (i32::from((blue >> 5) & 63), SIZE * SIZE * CHANNELS);
        if first.0 < middle.0 {
            (first, middle) = (middle, first);
        }
        if middle.0 < last.0 {
            (middle, last) = (last, middle);
        }
        if first.0 < middle.0 {
            (first, middle) = (middle, first);
        }

        let b = corner + first.1;
        let c = b + middle.1;
        let d = c + last.1;
        let wa = 64 - first.0;
        let wb = first.0 - middle.0;
        let wc = middle.0 - last.0;
        let nodes = &self.nodes;
        for channel in 0..CHANNELS {
            let value = (i32::from(nodes[corner + channel]) * wa
                + i32::from(nodes[b + channel]) * wb
                + i32::from(nodes[c + channel]) * wc
                + i32::from(nodes[d + channel]) * last.0)
                >> 6;
            output[channel] = if self.stretch { expand_video_range(value) } else { value as u16 };
        }
    }

    /// Converts packed RGB48 camera Log 2 code values in place: six bytes per pixel, each channel
    /// a little-endian word. (`ApplyRgb48(Memory<byte>, ..)`.)
    ///
    /// # Errors
    /// [`Error::Overflow`] when the row length does not fit an `i32`, [`Error::Argument`] when the
    /// buffer does not have `width * height` pixels, [`Error::Cancelled`].
    pub(crate) fn apply_rgb48(
        &self,
        packed: &mut [u8],
        width: i32,
        height: i32,
        cancellation_token: &CancellationToken,
    ) -> Result<()> {
        let row_length = check_packed(packed.len(), width, height, ENTRY_SIZE as i32)?;
        throw_if_cancellation_requested(cancellation_token)?;
        packed.par_chunks_mut(row_length).try_for_each(|row| {
            throw_if_cancellation_requested(cancellation_token)?;
            let mut output = [0_u16; CHANNELS];
            for pixel in row.chunks_exact_mut(ENTRY_SIZE) {
                self.sample(
                    u16::from_le_bytes([pixel[0], pixel[1]]),
                    u16::from_le_bytes([pixel[2], pixel[3]]),
                    u16::from_le_bytes([pixel[4], pixel[5]]),
                    &mut output,
                );
                for (channel, value) in output.iter().enumerate() {
                    pixel[channel * 2..channel * 2 + 2].copy_from_slice(&value.to_le_bytes());
                }
            }

            Ok(())
        })
    }

    /// Converts the managed RAW developer's packed RGB48 buffer without an intermediate copy: three
    /// words per pixel. (`ApplyRgb48(Memory<ushort>, ..)`; Rust has no overloads.)
    ///
    /// # Errors
    /// As [`RawProfileLut::apply_rgb48`].
    pub(crate) fn apply_rgb48_words(
        &self,
        packed: &mut [u16],
        width: i32,
        height: i32,
        cancellation_token: &CancellationToken,
    ) -> Result<()> {
        let row_length = check_packed(packed.len(), width, height, CHANNELS as i32)?;
        throw_if_cancellation_requested(cancellation_token)?;
        packed.par_chunks_mut(row_length).try_for_each(|row| {
            throw_if_cancellation_requested(cancellation_token)?;
            for pixel in row.chunks_exact_mut(CHANNELS) {
                let (red, green, blue) = (pixel[0], pixel[1], pixel[2]);
                self.sample(red, green, blue, pixel);
            }

            Ok(())
        })
    }

    /// Matches the developer's float32 stretch and truncation.
    pub(crate) fn expand_video_range(code: i32) -> u16 {
        expand_video_range(code)
    }
}

/// The argument checks of the C# `ApplyPacked`; returns the number of elements in a row. (The C#
/// also refuses a big-endian runtime, because it reads the bytes as words in place; the port
/// reads little-endian words on every machine.)
fn check_packed(length: usize, width: i32, height: i32, elements_per_pixel: i32) -> Result<usize> {
    let row_length = width.checked_mul(elements_per_pixel).ok_or(Error::Overflow)?;
    if width <= 0 || height <= 0 || length as u64 != (i64::from(row_length) * i64::from(height)) as u64 {
        return Err(Error::Argument(
            "The RGB48 frame length does not match its dimensions. (Parameter 'packed')".to_string(),
        ));
    }

    Ok(row_length as usize)
}

/// `Convert.ToHexString`: upper-case hexadecimal digits.
pub(super) fn to_hex_string(bytes: &[u8]) -> String {
    use std::fmt::Write;

    let mut text = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        write!(text, "{byte:02X}").expect("writing to a String cannot fail");
    }

    text
}

/// What the ported test files of the output tables share.
#[cfg(test)]
pub(crate) mod test_support {
    use super::*;

    /// `RawProfileLut.ForR5COutput(colorSpace, gamma)` with the C# default `useInstalledTables: false`.
    /// The caller holds `raw_color_tables::test_state` (the result depends on the engine-wide choice).
    pub(crate) fn r5c_output(color_space: RawColorSpace, gamma: RawGamma) -> Arc<RawProfileLut> {
        RawProfileLut::for_r5c_output(color_space, gamma, false).expect("the profile has an R5 C calibration")
    }

    /// `Sample` into a `stackalloc ushort[3]`.
    pub(crate) fn sample(table: &RawProfileLut, red: u16, green: u16, blue: u16) -> [u16; 3] {
        let mut output = [0_u16; 3];
        table.sample(red, green, blue, &mut output);
        output
    }

    /// `Assert.InRange(Math.Abs(actual - expected), 0, tolerance)`.
    #[track_caller]
    pub(crate) fn assert_distance(actual: u16, expected: i32, tolerance: i32) {
        let distance = (i32::from(actual) - expected).abs();
        assert!(distance <= tolerance, "{actual} is {distance} from {expected}, more than {tolerance}");
    }

    /// `Assert.InRange(Math.Abs(output[i] - expected[i]), 0, tolerance)` for the three channels.
    #[track_caller]
    pub(crate) fn assert_distances(actual: [u16; 3], expected: [i32; 3], tolerance: i32) {
        for channel in 0..3 {
            assert_distance(actual[channel], expected[channel], tolerance);
        }
    }

    /// `MemoryMarshal.AsBytes(words.AsSpan())` on a little-endian machine.
    pub(crate) fn words_as_bytes(words: &[u16]) -> Vec<u8> {
        words.iter().flat_map(|word| word.to_le_bytes()).collect()
    }

    /// `Convert.ToHexString(SHA256.HashData(bytes))`.
    pub(crate) fn sha256_hex(bytes: &[u8]) -> String {
        to_hex_string(&Sha256::digest(bytes))
    }

    /// The installed table of a profile, as the C# tests ask for it:
    /// `RawColorTables.InstalledDirectory is { } directory && RawProfileLut.LocalR5COutputTable(space,
    /// gamma, directory) is { } table`. `None`, with a printed note, without a verified EOS VR Utility.
    pub(crate) fn installed_table(test: &str, color_space: RawColorSpace, gamma: RawGamma) -> Option<Arc<RawProfileLut>> {
        let table = raw_color_tables::installed_directory()
            .and_then(|directory| RawProfileLut::local_r5c_output_table(color_space, gamma, Some(&directory)));
        match &table {
            Some(_) => println!("{test}: {color_space:?} {gamma:?} ran against the installed table"),
            None => println!("{test}: {color_space:?} {gamma:?} skipped, no verified table of EOS VR Utility is installed"),
        }
        table
    }
}

/// Compare every table against the reference engine when the fixtures are supplied.
#[cfg(test)]
mod oracle_tests {
    use std::path::{Path, PathBuf};

    use super::*;
    use crate::color::raw_color_tables::test_state;

    pub(crate) const SPACES: [RawColorSpace; 3] = [RawColorSpace::Bt709, RawColorSpace::Bt2020, RawColorSpace::DciP3];
    pub(crate) const GAMMAS: [RawGamma; 10] = [
        RawGamma::CanonLog2,
        RawGamma::CanonLog3,
        RawGamma::WideDr,
        RawGamma::Bt709,
        RawGamma::Dci,
        RawGamma::Bt2020,
        RawGamma::Pq,
        RawGamma::Hlg,
        RawGamma::Cmt709,
        RawGamma::Canon709,
    ];

    /// The folder with the oracle's files, or `None` (with a printed note) when it is missing.
    pub(crate) fn oracle_folder() -> Option<PathBuf> {
        crate::support::test_support::reference_folder("color-tables/data")
    }

    pub(crate) fn read_words(path: &Path) -> Vec<u16> {
        let bytes = std::fs::read(path).unwrap_or_else(|error| panic!("{}: {error}", path.display()));
        bytes.chunks_exact(2).map(|chunk| u16::from_le_bytes([chunk[0], chunk[1]])).collect()
    }

    /// Prints the count and the first differences; returns the number of words that differ.
    pub(crate) fn compare_words(name: &str, expected: &[u16], actual: &[u16]) -> usize {
        assert_eq!(expected.len(), actual.len(), "{name}: length");
        let mut mismatches = 0;
        for (index, (wanted, got)) in expected.iter().zip(actual).enumerate() {
            if wanted != got {
                mismatches += 1;
                if mismatches <= 5 {
                    println!("{name}: word {index} (node {}): C# {wanted}, Rust {got}", index / 3);
                }
            }
        }

        println!("{name}: {} words, {mismatches} mismatches", expected.len());
        mismatches
    }

    #[test]
    fn the_general_formula_tables_are_those_of_the_csharp_engine() {
        let Some(folder) = oracle_folder() else { return };
        let mut mismatches = 0;
        for space in SPACES {
            for gamma in GAMMAS {
                let name = format!("output-{}-{}.bin", space as i32, gamma as i32);
                let table = RawProfileLut::for_output(space, gamma).unwrap();
                mismatches += compare_words(&name, &read_words(&folder.join(&name)), table.nodes());
            }
        }

        let analysis = RawProfileLut::for_r5_mark_ii_accuracy();
        mismatches += compare_words("analysis.bin", &read_words(&folder.join("analysis.bin")), analysis.nodes());
        assert_eq!(0, mismatches);
    }

    #[test]
    fn the_r5c_formula_tables_are_those_of_the_csharp_engine() {
        let Some(folder) = oracle_folder() else { return };
        let _state = test_state::exclusive();
        let source = raw_color_tables::source();
        raw_color_tables::set_source(RawColorTableSource::Formulas);
        let mut mismatches = 0;
        for ((space, gamma), _) in LOCAL_R5C_OUTPUT {
            let name = format!("r5c-{}-{}.bin", space as i32, gamma as i32);
            let table = RawProfileLut::for_r5c_output(space, gamma, false).unwrap();
            mismatches += compare_words(&name, &read_words(&folder.join(&name)), table.nodes());
        }

        raw_color_tables::set_source(source);
        assert_eq!(0, mismatches);
    }

    /// `ApplyRgb48` of the C# on a buffer from the same linear congruential generator.
    #[test]
    fn applying_a_table_to_a_frame_gives_the_bytes_of_the_csharp_engine() {
        let Some(folder) = oracle_folder() else { return };
        let _state = test_state::exclusive();
        let source = raw_color_tables::source();
        raw_color_tables::set_source(RawColorTableSource::Formulas);
        let tables = [
            ("output-1-2", RawProfileLut::for_output(RawColorSpace::Bt709, RawGamma::WideDr).unwrap()),
            ("output-2-7", RawProfileLut::for_output(RawColorSpace::Bt2020, RawGamma::Hlg).unwrap()),
            ("r5c-1-2", RawProfileLut::for_r5c_output(RawColorSpace::Bt709, RawGamma::WideDr, false).unwrap()),
            ("r5c-2-6", RawProfileLut::for_r5c_output(RawColorSpace::Bt2020, RawGamma::Pq, false).unwrap()),
            ("r5c-3-4", RawProfileLut::for_r5c_output(RawColorSpace::DciP3, RawGamma::Dci, false).unwrap()),
            ("r5c-1-0", RawProfileLut::for_r5c_output(RawColorSpace::Bt709, RawGamma::CanonLog2, false).unwrap()),
        ];
        raw_color_tables::set_source(source);
        drop(_state);

        const WIDTH: i32 = 257;
        const HEIGHT: i32 = 64;
        let mut mismatches = 0;
        for (name, table) in tables {
            let mut bytes = vec![0_u8; (WIDTH * HEIGHT * 6) as usize];
            let mut state = 12345_u32;
            for byte in &mut bytes {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                *byte = (state >> 24) as u8;
            }

            let mut words: Vec<u16> = bytes.chunks_exact(2).map(|pair| u16::from_le_bytes([pair[0], pair[1]])).collect();
            table.apply_rgb48(&mut bytes, WIDTH, HEIGHT, &CancellationToken::none()).unwrap();
            table.apply_rgb48_words(&mut words, WIDTH, HEIGHT, &CancellationToken::none()).unwrap();
            let from_bytes: Vec<u16> = bytes.chunks_exact(2).map(|pair| u16::from_le_bytes([pair[0], pair[1]])).collect();
            assert_eq!(from_bytes, words, "{name}: the byte and the word form differ");
            let file = format!("apply-{name}.bin");
            mismatches += compare_words(&file, &read_words(&folder.join(&file)), &words);
        }

        assert_eq!(0, mismatches);
    }

    #[test]
    fn a_frame_whose_length_does_not_match_is_refused() {
        let table = RawProfileLut::new(vec![0; RawProfileLut::NODE_WORDS], false, None);
        let none = CancellationToken::none();
        assert!(matches!(table.apply_rgb48(&mut [0; 12], 1, 1, &none), Err(Error::Argument(_))));
        assert!(matches!(table.apply_rgb48(&mut [0; 12], 0, 2, &none), Err(Error::Argument(_))));
        assert!(matches!(table.apply_rgb48(&mut [0; 12], 2, -1, &none), Err(Error::Argument(_))));
        assert!(matches!(table.apply_rgb48(&mut [0; 12], i32::MAX, 1, &none), Err(Error::Overflow)));
        assert!(matches!(table.apply_rgb48_words(&mut [0; 6], 1, 1, &none), Err(Error::Argument(_))));
        assert!(table.apply_rgb48(&mut [0; 12], 2, 1, &none).is_ok());
        assert!(table.apply_rgb48_words(&mut [0; 6], 2, 1, &none).is_ok());

        let source = crate::CancellationTokenSource::new();
        source.cancel();
        assert!(matches!(table.apply_rgb48(&mut [0; 12], 2, 1, &source.token()), Err(Error::Cancelled)));
    }
}
