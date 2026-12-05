//! Correction tools use the same clip settings and analysis jobs as the Correction tab.

use doublefish_core::corrections::{StabilizationDetectionMode, StabilizationStrength};
use serde_json::{json, Map, Value};

use super::tool;
use crate::app::AppState;
use crate::clip::SAVED_SIDECAR_CALIBRATION_KEY;
use crate::corrections;
use crate::session::ClipSession;

const STRENGTHS: [(&str, Option<StabilizationStrength>); 3] = [
    ("off", None),
    ("standard", Some(StabilizationStrength::Standard)),
    ("prioritize-stability", Some(StabilizationStrength::PrioritizeStability)),
];
const DETECTION: [(&str, StabilizationDetectionMode); 2] =
    [("speed", StabilizationDetectionMode::PrioritizeSpeed), ("accuracy", StabilizationDetectionMode::PrioritizeAccuracy)];

pub(super) fn tools() -> Vec<Value> {
    let axis = json!({"type":"boolean"});
    let mut horizon = tool("desktop_set_automatic_horizon",
        "Level tilt and/or roll using recorded camera attitude. Omitted axes keep their current settings. Check corrections.automatic_horizon.available first.",
        json!({"tilt":axis,"roll":axis}), &[]);
    horizon["inputSchema"]["minProperties"] = json!(1);
    let mut stabilization = tool("desktop_set_stabilization",
        "Set stabilization strength and/or motion detection for the open video. A strength starts whole-clip analysis or applies a cached result. Detection requires recorded motion. Poll corrections.stabilization until analyzing is false and check applied or status before exporting.",
        json!({
            "strength":{"type":"string","enum":STRENGTHS.map(|(name, _)| name)},
            "detection":{"type":"string","enum":DETECTION.map(|(name, _)| name)}
        }), &[]);
    stabilization["inputSchema"]["minProperties"] = json!(1);
    vec![
        horizon,
        tool("desktop_analyze_alignment",
            "Start stereo alignment with the selected factory calibration and current playhead. Poll corrections.alignment until analyzing is false. A successful fit is applied automatically.",
            json!({}), &[]),
        tool("desktop_set_alignment",
            "Enable or disable the available stereo alignment on this clip. Check corrections.alignment.can_apply before calling.",
            json!({"enabled":{"type":"boolean"}}), &["enabled"]),
        stabilization,
        tool("desktop_cancel_stabilization",
            "Cancel the active clip's queued or running stabilization analysis and turn stabilization off.",
            json!({}), &[]),
    ]
}

#[derive(Debug)]
pub(super) enum Command {
    AutomaticHorizon { tilt: Option<bool>, roll: Option<bool> },
    AnalyzeAlignment,
    SetAlignment(bool),
    Stabilization { strength: Option<Option<StabilizationStrength>>, detection: Option<StabilizationDetectionMode> },
    CancelStabilization,
}

fn option<T: Copy>(args: &Map<String, Value>, key: &str, values: &[(&str, T)]) -> Result<Option<T>, String> {
    args.get(key)
        .map(|value| {
            values.iter().find(|(name, _)| value.as_str() == Some(*name)).map(|(_, mode)| *mode).ok_or_else(|| {
                format!("{key} must be one of {}.", values.iter().map(|(name, _)| *name).collect::<Vec<_>>().join(", "))
            })
        })
        .transpose()
}

fn alignment_supported(session: &ClipSession) -> bool {
    !session.is_single_fisheye() && corrections::can_analyze_parallax(session)
}

impl Command {
    pub(super) fn parse(name: &str, args: &Map<String, Value>) -> Result<Self, String> {
        let boolean = |key: &str| {
            args.get(key).map(|value| value.as_bool().ok_or_else(|| format!("{key} must be a boolean."))).transpose()
        };
        match name {
            "desktop_set_automatic_horizon" => {
                let tilt = boolean("tilt")?;
                let roll = boolean("roll")?;
                if tilt.is_none() && roll.is_none() {
                    return Err("Supply tilt, roll or both.".into());
                }
                Ok(Self::AutomaticHorizon { tilt, roll })
            }
            "desktop_analyze_alignment" => Ok(Self::AnalyzeAlignment),
            "desktop_set_alignment" => Ok(Self::SetAlignment(boolean("enabled")?.ok_or("Supply enabled.")?)),
            "desktop_set_stabilization" => {
                let strength = option(args, "strength", &STRENGTHS)?;
                let detection = option(args, "detection", &DETECTION)?;
                if strength.is_none() && detection.is_none() {
                    return Err("Supply strength, detection or both.".into());
                }
                Ok(Self::Stabilization { strength, detection })
            }
            "desktop_cancel_stabilization" => Ok(Self::CancelStabilization),
            _ => Err(format!("Unknown correction tool: {name}")),
        }
    }

    pub(super) fn apply(self, state: &mut AppState) -> Result<(), String> {
        let session = state.session.as_mut().ok_or("Open a clip before editing corrections.")?;
        match self {
            Self::AutomaticHorizon { tilt, roll } => {
                if !session.clip.has_camera_attitude {
                    return Err("Automatic horizon requires recorded camera attitude.".into());
                }
                session.auto_tilt = tilt.unwrap_or(session.auto_tilt);
                session.auto_roll = roll.unwrap_or(session.auto_roll);
                state.schedule_preview();
            }
            Self::AnalyzeAlignment | Self::SetAlignment(_) => {
                if !alignment_supported(session) {
                    return Err(format!(
                        "Stereo alignment requires a supported stereo clip and its factory calibration. {}",
                        state.corrections.parallax_status
                    ));
                }
                if state.corrections.is_analyzing_parallax() {
                    return Err(
                        "Alignment analysis is running. Poll corrections.alignment.analyzing before retrying.".into()
                    );
                }
                if let Self::SetAlignment(enabled) = self {
                    if state.corrections.parallax_lens().is_none() {
                        return Err("Run desktop_analyze_alignment to obtain a stereo alignment first.".into());
                    }
                    corrections::set_apply_parallax(state, enabled);
                } else if !corrections::analyze_parallax(state) {
                    return Err("The editor could not start alignment analysis. Check desktop_state before retrying.".into());
                }
            }
            Self::Stabilization { strength, detection } => {
                if session.media().is_still_image || !state.corrections.stabilization_picker_enabled {
                    return Err(format!(
                        "Stabilization requires a supported video clip. {}",
                        state.corrections.stabilization_status
                    ));
                }
                if detection.is_some() && !state.corrections.has_recorded_motion {
                    return Err("Choosing a detection mode requires recorded motion. Omit detection for this clip.".into());
                }
                let strength = strength.unwrap_or(state.corrections.strength);
                let detection = detection.unwrap_or(state.corrections.detection);
                corrections::set_stabilization(state, strength, detection)?;
            }
            Self::CancelStabilization => {
                if !state.corrections.has_visible_stabilization() {
                    return Err("The open clip has no stabilization analysis to cancel.".into());
                }
                corrections::cancel_stabilization(state);
            }
        }
        Ok(())
    }
}

pub(super) fn snapshot(state: &AppState) -> Value {
    let Some(session) = &state.session else { return Value::Null };
    let corrections = &state.corrections;
    let aligned = alignment_supported(session);
    let has_alignment = corrections.parallax_lens().is_some();
    let analyzing = corrections.is_analyzing_parallax();
    let sidecar_selected =
        session.selected_choice().is_some_and(|choice| choice.saved_label == SAVED_SIDECAR_CALIBRATION_KEY);
    let available = !session.media().is_still_image && corrections.stabilization_picker_enabled;
    let strength = STRENGTHS.iter().find(|(_, value)| *value == corrections.strength).map(|(name, _)| name);
    let detection = DETECTION.iter().find(|(_, value)| *value == corrections.detection).map(|(name, _)| name);
    let fit = corrections.automatic_parallax.as_ref().map(|result| {
        json!({
            "matched_features":result.matched_features,
            "before_degrees":result.before_degrees, "after_degrees":result.after_degrees,
            "source_frame":result.reference_quality.map(|quality| quality.source_frame),
            "reprojection_error_pixels":result.reference_quality.map(|quality| quality.reprojection_error_pixels)
        })
    });
    json!({
        "automatic_horizon":{
            "available":session.clip.has_camera_attitude, "tilt":session.auto_tilt, "roll":session.auto_roll
        },
        "alignment":{
            "can_analyze":aligned && !analyzing && !state.is_detecting(),
            "can_apply":aligned && !analyzing && has_alignment,
            "analyzing":analyzing, "applied":sidecar_selected || (aligned && session.parallax_lens.is_some()),
            "status":corrections.parallax_status, "result":fit
        },
        "stabilization":{
            "available":available, "strength":strength, "detection":detection,
            "detection_available":available && corrections.has_recorded_motion,
            "analyzing":corrections.has_visible_stabilization(), "applied":session.stabilization.is_some(),
            "status":corrections.stabilization_status, "export_blocker":session.stabilization_pending
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::clip_edits::tests::{session_for, test_folder};
    use doublefish_core::api::{CalibrationSource, FactoryLensModel};
    use doublefish_core::corrections::AutomaticParallaxResult;

    fn call(state: &mut AppState, name: &str, values: Value) -> Result<(), String> {
        Command::parse(name, values.as_object().unwrap())?.apply(state)
    }

    #[test]
    fn patches_require_typed_values_and_preserve_unmentioned_axes() {
        let folder = test_folder("mcp-auto-horizon");
        let (mut session, export) = session_for(&folder.join("clip.mp4"));
        let mut state = AppState::new(None, Default::default());
        assert!(snapshot(&state).is_null());
        session.auto_roll = true;
        state.session = Some(session);
        state.export = export;
        let name = "desktop_set_automatic_horizon";
        assert!(call(&mut state, name, json!({"tilt":true})).is_err());
        state.session.as_mut().unwrap().clip.has_camera_attitude = true;
        for invalid in [json!({}), json!({"tilt":true,"roll":0}), json!({"tilt":null})] {
            assert!(call(&mut state, name, invalid).is_err());
            assert_eq!(snapshot(&state)["automatic_horizon"]["tilt"], false);
        }
        call(&mut state, name, json!({"tilt":true})).unwrap();
        assert_eq!(snapshot(&state)["automatic_horizon"], json!({"available":true,"tilt":true,"roll":true}));
        assert!(state.preview_due_in().is_some());
        std::fs::remove_dir_all(folder).unwrap();
    }

    #[test]
    fn alignment_toggles_the_measured_fit_used_by_the_session() {
        let folder = test_folder("mcp-stereo-alignment");
        let (mut session, export) = session_for(&folder.join("clip.mp4"));
        let factory = FactoryLensModel { source: CalibrationSource::ClipMetadata, ..Default::default() };
        session.clip.media.is_still_image = true;
        session.clip.calibration.model = Some(factory.clone());
        session.defaults.as_mut().unwrap().lens_model = Some(factory.clone());
        let mut state = AppState::new(None, Default::default());
        state.session = Some(session);
        state.export = export;
        let name = "desktop_set_alignment";
        assert_eq!(snapshot(&state)["alignment"]["can_analyze"], true);
        assert!(call(&mut state, name, json!({"enabled":true})).is_err());
        state.corrections.automatic_parallax = Some(AutomaticParallaxResult::new(factory.clone(), 32, 0.6, 0.05));
        call(&mut state, name, json!({"enabled":true})).unwrap();
        assert_eq!(snapshot(&state)["alignment"]["result"]["matched_features"], 32);
        assert_eq!(state.session.as_ref().unwrap().parallax_lens.as_ref(), Some(&factory));
        assert_eq!(snapshot(&state)["alignment"]["applied"], true);
        call(&mut state, name, json!({"enabled":false})).unwrap();
        assert!(state.session.as_ref().unwrap().parallax_lens.is_none());
        assert_eq!(snapshot(&state)["alignment"]["can_apply"], true);
        std::fs::remove_dir_all(folder).unwrap();
    }

    #[test]
    fn unsupported_detection_leaves_strength_and_analysis_untouched() {
        let folder = test_folder("mcp-stabilization");
        let (mut session, export) = session_for(&folder.join("clip.mp4"));
        let factory = FactoryLensModel {
            source: CalibrationSource::ClipMetadata,
            frame_width_pixels: session.media().width,
            frame_height_pixels: session.media().height,
            ..Default::default()
        };
        session.clip.media.duration = doublefish_core::TimeSpan::from_seconds(20.0);
        session.clip.media.reported_video_frame_count = Some(500);
        session.clip.calibration.model = Some(factory.clone());
        session.defaults.as_mut().unwrap().lens_model = Some(factory);
        let mut state = AppState::new(None, Default::default());
        state.session = Some(session);
        state.export = export;
        corrections::clip_opened(&mut state);
        let name = "desktop_set_stabilization";
        let baseline = snapshot(&state)["stabilization"].clone();
        assert_eq!(baseline["available"], true);
        assert_eq!(baseline["detection_available"], false);
        for invalid in [
            json!({}),
            json!({"strength":"standard","detection":"accuracy"}),
            json!({"strength":"on"}),
            json!({"strength":null}),
        ] {
            assert!(call(&mut state, name, invalid).is_err());
            assert_eq!(snapshot(&state)["stabilization"], baseline);
        }
        assert!(call(&mut state, "desktop_cancel_stabilization", json!({})).is_err());
        state.corrections.has_recorded_motion = true;
        call(&mut state, name, json!({"strength":"off","detection":"accuracy"})).unwrap();
        assert_eq!(snapshot(&state)["stabilization"]["detection"], "accuracy");
        assert!(state.corrections.queue.is_idle());
        std::fs::remove_dir_all(folder).unwrap();
    }
}
