//! Read colour adjustments saved by earlier versions and fold them into this clip's regular edits.

use super::{ColourChoice, COLOURS};
use crate::{app::AppState, raw_development};
use doublefish_core::api::{RawDevelopmentSettings, RawWhiteBalanceMode};
use serde_json::Value;

pub(super) struct LegacyColour {
    white_balance: Option<(bool, i32, f64)>,
    exposure: Option<f64>,
    transform: Option<(ColourChoice, String)>,
}

impl LegacyColour {
    pub(super) fn from_json(value: &Value) -> Option<Self> {
        let white_balance = serde_json::from_value::<Option<(bool, i32, f64)>>(value["WhiteBalance"].clone()).ok()?;
        let exposure = serde_json::from_value::<Option<f64>>(value["ExposureStops"].clone()).ok()?;
        let transform = match serde_json::from_value::<Option<(String, String)>>(value["ColourTransform"].clone()).ok()? {
            Some((key, path)) => Some((COLOURS.iter().find(|(_, choice)| choice.key() == key)?.1, path)),
            None => None,
        };
        if white_balance.is_none() && exposure.is_none() && transform.is_none() {
            return None;
        }
        let saved = Self { white_balance, exposure, transform };
        let mut raw = RawDevelopmentSettings::default();
        saved.apply_raw(&mut raw);
        (!raw.validate().iter().any(|issue| issue.is_error())).then_some(saved)
    }

    fn apply_raw(&self, raw: &mut RawDevelopmentSettings) {
        if let Some((custom, temperature, shift)) = self.white_balance {
            raw.white_balance = if custom { RawWhiteBalanceMode::Custom } else { RawWhiteBalanceMode::ShootingSettings };
            raw.color_temperature_kelvin = temperature;
            raw.white_balance_shift = shift;
        }
        if let Some(stops) = self.exposure {
            raw.brightness_stops = stops;
        }
    }
}

/// Called after saved clip settings and the camera sidecar have been restored. An explicitly
/// loaded portable file takes precedence over any older adjustment from local storage.
pub(crate) fn restore_clip_colour(state: &mut AppState, from_portable: bool) {
    let Some(session) = state.session.as_ref() else { return };
    let legacy = state.clip_edits.legacy_colour.take().filter(|_| !from_portable);
    state.clip_edits.applied_legacy_colour = legacy.is_some();
    if !session.clip.is_cinema_raw {
        let colour = state.clip_edits.get(&session.clip.media.path).and_then(|tracked| tracked.settings.colour.clone());
        if colour.is_some() || legacy.as_ref().is_some_and(|saved| saved.transform.is_some()) {
            raw_development::use_local_colour(state);
            state.clip_edits.local_colour = true;
            if let Some(colour) = colour {
                colour.apply(&mut state.colour);
            }
        }
    }
    let Some(saved) = legacy else { return };
    if let Some(raw) = state.session.as_mut().and_then(|session| session.raw_development.as_mut()) {
        saved.apply_raw(raw);
        raw_development::sync(state);
    }
    if let Some((choice, path)) = saved.transform {
        state.colour.choice = choice;
        if choice == ColourChoice::CustomCubeLut {
            state.colour.lut_path = path;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::clip_edits::{clip_edits_file_name, tests::{session_for, test_folder}, ClipEdits, ClipEditsStore, ClipSourceStamp, PortableClipOpening};
    use doublefish_core::api::BuiltInColorTransform;
    use serde_json::json;

    #[test]
    fn old_sparse_colour_becomes_an_ordinary_edit_for_the_same_recording() {
        let folder = test_folder("legacy-clip-colour");
        let path = folder.join("take.mp4");
        let (mut session, mut export) = session_for(&path);
        let source = session.clip.media.path.clone();
        let file = folder.join(clip_edits_file_name(&source));
        let stamp = ClipSourceStamp::read(&source).unwrap();
        let original = json!({
            "Source": stamp.to_json(),
            "CopiedSettings": {"WhiteBalance": null, "ExposureStops": null, "ColourTransform": ["CanonLog3CinemaGamutToRec709", ""]}
        }).to_string();
        std::fs::write(&file, &original).unwrap();
        let mut state = AppState::new(None, Default::default());
        state.clip_edits = ClipEditsStore::in_directory(folder.clone());
        state.clip_edits.restore(&mut session, &mut export, &mut state.colour);
        assert!(state.clip_edits.get(&source).is_none());
        session.trim_end = "3.4".into(); // The camera sidecar can still supply all its other edits.
        state.session = Some(session);
        restore_clip_colour(&mut state, false);
        let look = ColourChoice::BuiltIn(BuiltInColorTransform::CanonLog3CinemaGamutToRec709);
        assert_eq!(state.colour.choice, look);
        state.clip_edits.remember(state.session.as_ref().unwrap(), &export, &state.colour);
        assert!(state.clip_edits.save());
        let saved: Value = serde_json::from_slice(&std::fs::read(&file).unwrap()).unwrap();
        assert!(saved.get("CopiedSettings").is_none());
        assert_eq!(saved["Settings"]["TrimEnd"], "3.4");
        assert!(saved["Settings"]["Colour"].is_object());
        raw_development::clip_opened(&mut state);
        assert_eq!(state.colour.choice, ColourChoice::Source);

        // A portable import supersedes an unconsumed local adjustment, even for the same source.
        std::fs::write(&file, &original).unwrap();
        let (mut session, mut export) = session_for(&path);
        let mut portable = ClipEdits::capture(&session, &export, &state.colour).unwrap();
        portable.trim_end = "5".into();
        state.clip_edits = ClipEditsStore::in_directory(folder.clone());
        state.clip_edits.portable_opening = Some(PortableClipOpening {
            path: source.clone(), stamp, settings: portable, analysis_time: None, parallax: None, stabilization: None,
        });
        state.clip_edits.restore(&mut session, &mut export, &mut state.colour);
        assert!(state.clip_edits.opened_from_portable);
        assert_eq!(session.trim_end, "5");
        state.session = Some(session);
        restore_clip_colour(&mut state, true);
        assert_eq!(state.colour.choice, ColourChoice::Source);
        state.clip_edits.remember(state.session.as_ref().unwrap(), &export, &state.colour);
        assert!(state.clip_edits.save());
        let saved: Value = serde_json::from_slice(&std::fs::read(&file).unwrap()).unwrap();
        assert!(saved.get("CopiedSettings").is_none());
        assert_eq!(saved["Settings"]["TrimEnd"], "5");

        std::fs::write(&file, original).unwrap();
        std::fs::write(&path, "a different recording at the same path").unwrap();
        let (mut session, mut export) = session_for(&path);
        state.clip_edits = ClipEditsStore::in_directory(folder);
        state.clip_edits.restore(&mut session, &mut export, &mut state.colour);
        state.session = Some(session);
        restore_clip_colour(&mut state, false);
        assert_eq!(state.colour.choice, ColourChoice::Source);
    }

    #[test]
    fn old_raw_exposure_preserves_the_camera_white_balance() {
        let sparse = json!({"WhiteBalance": null, "ExposureStops": 0.9, "ColourTransform": null});
        let saved = LegacyColour::from_json(&sparse).unwrap();
        let mut raw = RawDevelopmentSettings { color_temperature_kelvin: 7100, ..Default::default() };
        saved.apply_raw(&mut raw);
        assert_eq!(raw.brightness_stops, 0.9);
        assert_eq!(raw.color_temperature_kelvin, 7100);
        assert_eq!(raw.white_balance, RawWhiteBalanceMode::ShootingSettings);
        assert!(LegacyColour::from_json(&json!({"ExposureStops": 900.0})).is_none());
    }
}
