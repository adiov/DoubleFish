//! Port of tests/DoubleFish.Core.Tests/Color/RawColorTablesTests.cs.
//!
//! The engine-wide choice is process state, so these tests do not run beside others: the C# puts
//! them into the xUnit collection `RawColorTablesCollection`; here they hold
//! `raw_color_tables::test_state`.
//!
//! Not ported: `TheCommandLineChoosesTheSource` tests `DoubleFish.Cli` (`GlobalOptions.Apply`), which is
//! the crate `doublefish-cli`.

use std::sync::Arc;

use super::temporary_directory::TemporaryDirectory;
use crate::api::{RawColorSpace, RawGamma};
use crate::color::raw_color_tables::test_state::{self, SavedChoice};
use crate::color::raw_color_tables::{self, RawColorTableSource};
use crate::color::raw_profile_lut::test_support::{sha256_hex, words_as_bytes};
use crate::color::raw_profile_lut::RawProfileLut;

#[test]
fn formulas_never_resolve_a_folder() {
    let _state = test_state::shared();
    let directory = TemporaryDirectory::new();
    assert_eq!(None, raw_color_tables::resolve(RawColorTableSource::Formulas, Some(&directory.path_text())));
    assert_eq!(None, raw_color_tables::resolve(RawColorTableSource::Formulas, None));
}

#[test]
fn a_chosen_folder_may_be_the_installation_or_its_table_folder() {
    let _state = test_state::shared();
    let directory = TemporaryDirectory::new();
    let path = directory.path_text();
    assert_eq!(Some(path.clone()), raw_color_tables::resolve(RawColorTableSource::VerifiedTables, Some(&path)));

    let nested = directory.file_text(raw_color_tables::FOLDER_NAME);
    std::fs::create_dir_all(&nested).unwrap();
    assert_eq!(Some(nested.clone()), raw_color_tables::resolve(RawColorTableSource::VerifiedTables, Some(&path)));
    assert_eq!(Some(nested.clone()), raw_color_tables::resolve(RawColorTableSource::VerifiedTables, Some(&nested)));
    assert_eq!(
        raw_color_tables::installed_directory(),
        raw_color_tables::resolve(RawColorTableSource::VerifiedTables, Some(" "))
    );
}

#[test]
fn a_folder_without_verified_tables_keeps_the_formulas() {
    let _state = test_state::shared();
    let directory = TemporaryDirectory::new();
    let path = directory.path_text();
    // The size and SHA-256 digest must both match the verified table.
    std::fs::write(
        directory.file("CinemaGamut_CanonLog2-to-BT709_BT709_V2.bin"),
        vec![0_u8; RawProfileLut::NODE_WORDS * size_of::<u16>()],
    )
    .unwrap();

    let status = raw_color_tables::inspect(Some(&path));
    assert_eq!(Some(path.clone()), status.directory);
    assert_eq!(0, status.verified);
    assert_eq!(15, status.expected);
    assert!(!status.is_complete());
    assert!(RawProfileLut::local_r5c_output_table(RawColorSpace::Bt709, RawGamma::Bt709, Some(&path)).is_none());
    assert!(RawProfileLut::local_r5c_output_table(RawColorSpace::Bt709, RawGamma::Bt709, None).is_none());
    // Cinema Gamut output never uses a cube.
    assert!(RawProfileLut::local_r5c_output_table(RawColorSpace::CinemaGamut, RawGamma::CanonLog2, Some(&path)).is_none());
}

#[test]
fn the_engine_switch_selects_formulas_or_the_chosen_folder() {
    let _state = test_state::exclusive();
    let _saved = SavedChoice::save();
    let directory = TemporaryDirectory::new();
    let path = directory.path_text();

    raw_color_tables::set_explicit_directory(Some(&path));
    raw_color_tables::set_source(RawColorTableSource::VerifiedTables);
    assert_eq!(Some(path.clone()), raw_color_tables::active_directory());
    // Nothing in the folder verifies, so every profile is still generated.
    let table = RawProfileLut::for_r5c_output(RawColorSpace::Bt709, RawGamma::Bt709, true).unwrap();
    assert!(!table.uses_installed_data());
    assert!(Arc::ptr_eq(&RawProfileLut::for_r5c_output(RawColorSpace::Bt709, RawGamma::Bt709, false).unwrap(), &table));
    assert!(RawProfileLut::installed_r5c_parallax_table().is_none());
    assert!(RawProfileLut::installed_r5c_stabilization_table().is_none());

    raw_color_tables::set_source(RawColorTableSource::Formulas);
    assert_eq!(None, raw_color_tables::active_directory());
    assert_eq!(Some(path), raw_color_tables::explicit_directory());
    assert!(!RawProfileLut::for_r5c_output(RawColorSpace::Bt2020, RawGamma::Hlg, true).unwrap().uses_installed_data());

    // The C# also sets `(RawColorTableSource)99` and reads `VerifiedTables` back; a Rust value is
    // always a member of the enumeration.
    raw_color_tables::set_explicit_directory(Some("  "));
    assert_eq!(None, raw_color_tables::explicit_directory());
}

#[test]
fn a_users_verified_copy_is_used_from_the_chosen_folder() {
    let _state = test_state::shared();
    let name = "CinemaGamut_CanonLog2-to-BT709_BT709_V2.bin";
    let installed = raw_color_tables::installed_directory().map(|folder| std::path::Path::new(&folder).join(name));
    let Some(installed) = installed.filter(|file| file.is_file()) else {
        // Requires an EOS VR Utility installation with the external tables.
        println!("a_users_verified_copy_is_used_from_the_chosen_folder: skipped, EOS VR Utility is not installed");
        return;
    };

    let directory = TemporaryDirectory::new();
    let bytes = std::fs::read(installed).unwrap();
    std::fs::write(directory.file(name), &bytes).unwrap();
    let Some(table) =
        RawProfileLut::local_r5c_output_table(RawColorSpace::Bt709, RawGamma::Bt709, Some(&directory.path_text()))
    else {
        // Another EOS VR Utility version: its tables are not the verified ones.
        println!("a_users_verified_copy_is_used_from_the_chosen_folder: skipped, the installed table is not the verified one");
        return;
    };

    println!("a_users_verified_copy_is_used_from_the_chosen_folder: ran against the installed table");
    assert!(table.uses_installed_data());
    assert_eq!(1, raw_color_tables::inspect(Some(&directory.path_text())).verified);
    assert_eq!(sha256_hex(&bytes), sha256_hex(&words_as_bytes(table.worker_tables().0)));
}