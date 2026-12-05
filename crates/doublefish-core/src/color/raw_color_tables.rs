//! Port of src/DoubleFish.Core/Color/RawColorTables.cs.
//!
//! Configures the source of RAW colour and locates external tables when selected. The C# class is
//! static (namespace `DoubleFish.Core.Api`); its properties are the functions of this module, a
//! setter being `set_<name>`.
//!
//! Search order for [`RawColorTableSource::VerifiedTables`]: [`explicit_directory`], then
//! `%ProgramFiles%\Canon\EOS VR Utility\CanonLUTs`.

use std::path::Path;
use std::sync::atomic::{AtomicI32, Ordering};
use std::sync::Mutex;

use super::colour_model::ColourModel;
use super::raw_profile_lut::RawProfileLut;
use super::{Error, Result};
use crate::support::dotnet_path;

/// Where the colour of full-quality Cinema RAW Light development comes from, for every camera and lens.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(i32)]
pub enum RawColorTableSource {
    /// Uses external tables from EOS VR Utility or [`explicit_directory`]. Each file is checked by
    /// size and SHA-256. For other profiles, uses the colour model when
    /// available and the formulas otherwise.
    #[default]
    VerifiedTables = 0,

    /// DoubleFish's generated formulas.
    Formulas = 1,

    /// DoubleFish's formulas with the correction of the bundled or explicitly selected colour model.
    /// Falls back to [`RawColorTableSource::Formulas`] when the model is unavailable.
    ColourModel = 2,
}

/// What [`inspect`] found in a folder.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RawColorTableStatus {
    /// The folder that was checked, or `None` when none could be resolved.
    pub directory: Option<String>,
    /// How many of the expected tables are present with the expected size and SHA-256.
    pub verified: i32,
    /// How many tables DoubleFish can use.
    pub expected: i32,
}

impl RawColorTableStatus {
    /// Every table DoubleFish can use was found and verified.
    pub fn is_complete(&self) -> bool {
        self.expected > 0 && self.verified == self.expected
    }
}

/// The name of the folder inside an EOS VR Utility installation that holds the tables.
pub const FOLDER_NAME: &str = "CanonLUTs";

/// The name of the model file looked for next to the program.
pub const COLOUR_MODEL_FILE_NAME: &str = "colour-model.bin";

// The C# fields are `static volatile`.
static SOURCE: AtomicI32 = AtomicI32::new(RawColorTableSource::VerifiedTables as i32);
static EXPLICIT_DIRECTORY: Mutex<Option<String>> = Mutex::new(None);
static COLOUR_MODEL_PATH: Mutex<Option<String>> = Mutex::new(None);

fn read(setting: &Mutex<Option<String>>) -> Option<String> {
    setting.lock().unwrap_or_else(std::sync::PoisonError::into_inner).clone()
}

fn write(setting: &Mutex<Option<String>>, value: Option<String>) {
    *setting.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = value;
}

/// `string.IsNullOrWhiteSpace`.
fn is_null_or_white_space(value: Option<&str>) -> bool {
    value.is_none_or(|text| text.chars().all(char::is_whitespace))
}

/// `Path.Combine` for a folder and a name that is not rooted.
fn combine(folder: &str, name: &str) -> String {
    if folder.is_empty() {
        return name.to_string();
    }

    Path::new(folder).join(name).to_string_lossy().into_owned()
}

/// The user's own file with the colour model. `None` uses the model next to the program or the
/// bundled model.
pub fn explicit_colour_model_path() -> Option<String> {
    read(&COLOUR_MODEL_PATH)
}

/// Sets [`explicit_colour_model_path`]; `None` or a blank text restores the default model selection.
/// The path is stored in its full form (`Path.GetFullPath`).
///
/// # Errors
/// [`Error::Argument`] for a path `Path.GetFullPath` refuses (a NUL character); nothing is changed then.
pub fn set_explicit_colour_model_path(value: Option<&str>) -> Result<()> {
    let path = match value {
        Some(text) if !is_null_or_white_space(value) => {
            Some(dotnet_path::get_full_path(text).map_err(Error::Argument)?)
        }
        _ => None,
    };
    write(&COLOUR_MODEL_PATH, path);
    Ok(())
}

/// The selected external model path, or the optional override next to the running executable.
pub fn colour_model_path() -> String {
    explicit_colour_model_path().unwrap_or_else(default_colour_model_path)
}

pub(super) fn default_colour_model_path() -> String {
    let folder = std::env::current_exe().ok().and_then(|program| program.parent().map(Path::to_path_buf));
    match folder {
        Some(folder) => folder.join(COLOUR_MODEL_FILE_NAME).to_string_lossy().into_owned(),
        None => COLOUR_MODEL_FILE_NAME.to_string(),
    }
}

/// Whether a usable colour model is available from the selected source.
pub fn colour_model_available() -> bool {
    ColourModel::active().is_some()
}

/// The source for new work. It is read when a clip is opened, analysed or exported; work that is
/// already running keeps the source it started with.
pub fn source() -> RawColorTableSource {
    match SOURCE.load(Ordering::SeqCst) {
        1 => RawColorTableSource::Formulas,
        2 => RawColorTableSource::ColourModel,
        _ => RawColorTableSource::VerifiedTables,
    }
}

/// Sets [`source`]. (The C# setter turns a value that is not a member of the enumeration into
/// `VerifiedTables`; a Rust value always is one.)
pub fn set_source(value: RawColorTableSource) {
    SOURCE.store(value as i32, Ordering::SeqCst);
}

/// The user's folder with external tables: either the `CanonLUTs` folder itself or the EOS VR
/// Utility folder that contains it. `None` means the installed EOS VR Utility.
pub fn explicit_directory() -> Option<String> {
    read(&EXPLICIT_DIRECTORY)
}

/// Sets [`explicit_directory`]; `None` or a blank text means the installed EOS VR Utility.
pub fn set_explicit_directory(value: Option<&str>) {
    write(&EXPLICIT_DIRECTORY, if is_null_or_white_space(value) { None } else { value.map(str::to_string) });
}

/// The `CanonLUTs` folder of an installed EOS VR Utility, whether or not it exists. EOS VR Utility
/// installs there on Windows only: `None` on every other system.
///
/// The C# asks `Environment.GetFolderPath(Environment.SpecialFolder.ProgramFiles)`; here the
/// `ProgramFiles` environment variable gives the folder.
pub fn installed_directory() -> Option<String> {
    #[cfg(windows)]
    {
        let program_files = std::env::var_os("ProgramFiles")?;
        if program_files.is_empty() {
            return None;
        }

        let folder = Path::new(&program_files).join("Canon").join("EOS VR Utility").join(FOLDER_NAME);
        Some(folder.to_string_lossy().into_owned())
    }
    #[cfg(not(windows))]
    {
        None
    }
}

/// The folder used when [`source`] selects external tables, or `None` when unavailable.
pub fn active_directory() -> Option<String> {
    resolve(source(), explicit_directory().as_deref())
}

/// Counts the verified tables in `directory`, or in the configured external table folder when it
/// is `None` (the C# default). This works whatever [`source`] is, so a folder can be checked
/// before it is used.
pub fn inspect(directory: Option<&str>) -> RawColorTableStatus {
    let configured = explicit_directory();
    let folder = resolve(RawColorTableSource::VerifiedTables, directory.or(configured.as_deref()));
    let verified = folder.as_deref().map_or(0, RawProfileLut::count_local_r5c_tables);
    RawColorTableStatus { directory: folder, verified, expected: RawProfileLut::local_r5c_table_count() }
}

pub(crate) fn resolve(source: RawColorTableSource, explicit_directory: Option<&str>) -> Option<String> {
    if source != RawColorTableSource::VerifiedTables {
        return None;
    }

    let Some(explicit_directory) = explicit_directory.filter(|_| !is_null_or_white_space(explicit_directory)) else {
        return installed_directory();
    };

    // A path that cannot be made absolute resolves to nothing (the exceptions the C# catches).
    let folder = dotnet_path::get_full_path(explicit_directory).ok()?;
    let nested = combine(&folder, FOLDER_NAME);
    Some(if dotnet_path::directory_exists(&nested) { nested } else { folder })
}

/// What the tests share that touch the engine-wide choice (the source, the folders, the model file
/// and the model's cache folder), which is process state.
///
/// The C# puts those test classes into one xUnit collection that runs beside no other test, and its
/// `TestSetup` module initializer keeps the shipped model out of every test. Here a test that
/// changes the state takes [`exclusive`](test_state::exclusive) and a test that only reads it (any
/// test that asks for an R5 C table) takes [`shared`](test_state::shared).
#[cfg(test)]
pub(crate) mod test_state {
    use std::sync::{Once, PoisonError, RwLock, RwLockReadGuard, RwLockWriteGuard};

    static STATE: RwLock<()> = RwLock::new(());

    /// Port of tests/DoubleFish.Core.Tests/TestSetup.cs: the colour model that builds put
    /// beside the program is not part of the tests. Tests of the model name their own file.
    fn keep_the_shipped_colour_model_out() {
        static ONCE: Once = Once::new();
        ONCE.call_once(|| {
            let missing = std::env::temp_dir().join("doublefish-tests-no-colour-model.bin");
            super::set_explicit_colour_model_path(Some(&missing.to_string_lossy()))
                .expect("the temporary folder has a usable path");
        });
    }

    /// For a test that reads the engine-wide choice; several of them run side by side.
    pub(crate) fn shared() -> RwLockReadGuard<'static, ()> {
        keep_the_shipped_colour_model_out();
        STATE.read().unwrap_or_else(PoisonError::into_inner)
    }

    /// For a test that changes the engine-wide choice; it runs beside no other test of the two kinds.
    pub(crate) fn exclusive() -> RwLockWriteGuard<'static, ()> {
        keep_the_shipped_colour_model_out();
        STATE.write().unwrap_or_else(PoisonError::into_inner)
    }

    /// The `try { .. } finally { .. }` of the C# tests: puts the source, the folder and the model file
    /// back when it is dropped, also when the test fails. Taken while [`exclusive`] is held.
    pub(crate) struct SavedChoice {
        source: super::RawColorTableSource,
        explicit_directory: Option<String>,
        explicit_colour_model_path: Option<String>,
    }

    impl SavedChoice {
        pub(crate) fn save() -> SavedChoice {
            SavedChoice {
                source: super::source(),
                explicit_directory: super::explicit_directory(),
                explicit_colour_model_path: super::explicit_colour_model_path(),
            }
        }
    }

    impl Drop for SavedChoice {
        fn drop(&mut self) {
            super::set_explicit_directory(self.explicit_directory.as_deref());
            // The saved path was accepted before.
            let _ = super::set_explicit_colour_model_path(self.explicit_colour_model_path.as_deref());
            super::set_source(self.source);
        }
    }
}
