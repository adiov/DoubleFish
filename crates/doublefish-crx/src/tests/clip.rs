//! Optional decoder fixtures supplied by the test operator.

use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use serde::Deserialize;

#[derive(Deserialize)]
pub(super) struct RecordingReference {
    pub container: serde_json::Value,
    pub quarter_window: [i32; 4],
    pub dark_region: [i32; 4],
    pub preview_range_index: i32,
    pub preview_max: [f64; 2],
    pub preview_fifth_percentile: [f64; 2],
    pub preview_median: [f64; 2],
    pub uncorrected_red_bias: [f64; 3],
    pub correction: [f64; 12],
}

pub(super) fn recording_reference() -> Option<&'static RecordingReference> {
    static REFERENCE: OnceLock<Option<RecordingReference>> = OnceLock::new();
    REFERENCE
        .get_or_init(|| {
            let path = configured_path("CRX_TEST_RECORDING_REFERENCE")?;
            assert!(
                clip_or_skip("recording_reference").is_some(),
                "CRX_TEST_RECORDING_REFERENCE requires CRX_TEST_CLIP"
            );
            let data = std::fs::read(path).expect("cannot read CRX_TEST_RECORDING_REFERENCE");
            Some(serde_json::from_slice(&data).expect("invalid CRX_TEST_RECORDING_REFERENCE"))
        })
        .as_ref()
}

pub(super) fn configured_path(variable: &str) -> Option<PathBuf> {
    std::env::var_os(variable)
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
}

pub(crate) fn clip_or_skip(test: &str) -> Option<&'static Path> {
    static CLIP: OnceLock<Option<PathBuf>> = OnceLock::new();
    let path = CLIP
        .get_or_init(|| configured_path("CRX_TEST_CLIP"))
        .as_deref();
    if let Some(path) = path {
        assert!(path.is_file(), "CRX_TEST_CLIP must point to a fixture file");
    } else {
        println!("{test} skipped: set CRX_TEST_CLIP to the reference recording.");
    }
    path
}

pub(crate) fn truth_or_skip(test: &str) -> Option<(&'static Path, &'static Path)> {
    static TRUTH: OnceLock<Option<PathBuf>> = OnceLock::new();
    let Some(folder) = TRUTH
        .get_or_init(|| configured_path("CRX_TEST_TRUTH"))
        .as_deref()
    else {
        println!("{test} skipped: set CRX_TEST_TRUTH to the reference decodes directory.");
        return None;
    };
    let clip = clip_or_skip(test).expect("CRX_TEST_TRUTH requires CRX_TEST_CLIP");
    assert!(
        folder.is_dir(),
        "CRX_TEST_TRUTH must point to a reference directory"
    );
    Some((clip, folder))
}
