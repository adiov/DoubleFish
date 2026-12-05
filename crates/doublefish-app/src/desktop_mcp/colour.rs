//! Live Colour and RAW Dev controls. Stage a whole request before updating the editor so that
//! a bad combination of options leaves the open clip and its preview alone.

use std::path::Path;

use doublefish_core::api::{RawColorSpace, RawDevelopmentSettings as Limits, RawWhiteBalanceMode};
use serde_json::{json, Map, Value};

use super::tool;
use crate::app::AppState;
use crate::field_values;
use crate::raw_development::{self, gamma_label, NumberField, RawPanel, COLOUR_SPACES, WHITE_BALANCE_MODES};
use crate::session::{ColourChoice, COLOURS};

pub(super) fn tools() -> Vec<Value> {
    let bounded = |kind, min: i32, max: i32| json!({"type":kind, "minimum":min, "maximum":max});
    vec![
        tool(
            "desktop_set_colour",
            "Change the editor's colour transform or where it applies. Ordinary video and JPEG clips share the editor's colour preference unless they have an imported clip-specific look. Cinema RAW keeps its own look. Use an ID from desktop_state.colour.transform_choices. Supply lut_path with CustomCubeLut. Omitted settings keep their current values.",
            json!({
                "transform":{"type":"string","enum":COLOURS.map(|(_, c)| c.key())},
                "lut_path":{"type":"string","description":"Absolute path to an existing .cube LUT."},
                "apply_to_preview":{"type":"boolean"}, "apply_to_export":{"type":"boolean"}
            }),
            &[],
        ),
        tool(
            "desktop_set_raw_development",
            "Edit Cinema RAW Light development. Read desktop_state.colour.raw_development for available controls, ISO values, white balance modes and gamma choices by colour space. Set related options together. Changing colour space can change gamma and the compatible colour transform. Quick development applies to preview only.",
            json!({
                "brightness_stops":bounded("number", Limits::MIN_BRIGHTNESS_STOPS, Limits::MAX_BRIGHTNESS_STOPS),
                "colour_space":{"type":"string","enum":COLOUR_SPACES.map(|(label, _)| label)},
                "gamma":{"type":"string","description":"Gamma label offered for the selected colour space."},
                "white_balance":{"type":"string","enum":WHITE_BALANCE_MODES.map(|(label, _)| label)},
                "temperature_kelvin":bounded("integer", Limits::MIN_COLOR_TEMPERATURE_KELVIN, Limits::MAX_COLOR_TEMPERATURE_KELVIN),
                "white_balance_shift":bounded("number", Limits::MIN_WHITE_BALANCE_SHIFT, Limits::MAX_WHITE_BALANCE_SHIFT),
                "iso_speed":{"type":["integer","null"],"description":"A supported ISO, or null for the recorded ISO."},
                "quick_development":{"type":"boolean"},
                "chromatic_aberration":{"type":"boolean"}, "peripheral_illumination":{"type":"boolean"},
                "sharpness_enabled":{"type":"boolean"},
                "sharpness_strength":bounded("integer", 0, Limits::MAX_SHARPNESS_STRENGTH),
                "sharpness_fineness":bounded("integer", 0, Limits::MAX_SHARPNESS_FINENESS),
                "sharpness_threshold":bounded("integer", 0, Limits::MAX_SHARPNESS_THRESHOLD),
                "noise_reduction":bounded("integer", 0, Limits::MAX_NOISE_REDUCTION)
            }),
            &[],
        ),
    ]
}

pub(super) enum Command {
    Colour {
        transform: Option<ColourChoice>,
        lut_path: Option<String>,
        apply_to_preview: Option<bool>,
        apply_to_export: Option<bool>,
    },
    Raw(RawPatch),
}

pub(super) struct RawPatch {
    brightness: Option<f64>,
    colour_space: Option<RawColorSpace>,
    gamma: Option<String>,
    white_balance: Option<RawWhiteBalanceMode>,
    temperature: Option<i32>,
    shift: Option<f64>,
    iso: Option<Option<i32>>,
    quick: Option<bool>,
    chromatic_aberration: Option<bool>,
    peripheral_illumination: Option<bool>,
    sharpness: Option<bool>,
    strength: Option<i32>,
    fineness: Option<i32>,
    threshold: Option<i32>,
    noise: Option<i32>,
}

fn choice<T: Copy>(key: &str, value: &str, choices: &[(&str, T)]) -> Result<T, String> {
    choices
        .iter()
        .find(|(label, _)| *label == value)
        .map(|(_, item)| *item)
        .ok_or_else(|| format!("{value:?} is unavailable for {key}. See the choices in desktop_state.colour."))
}

fn iso(value: &Value) -> Result<Option<i32>, String> {
    if value.is_null() {
        return Ok(None);
    }
    value
        .as_i64()
        .and_then(|n| i32::try_from(n).ok())
        .filter(|n| Limits::ISO_CHOICES.contains(n))
        .map(Some)
        .ok_or_else(|| "Choose an iso_speed from iso_choices, or null for the recorded ISO.".into())
}

impl Command {
    pub(super) fn parse(name: &str, args: &Map<String, Value>) -> Result<Self, String> {
        if args.is_empty() {
            return Err("Supply at least one setting to change.".into());
        }
        let boolean =
            |key: &str| args.get(key).map(|v| v.as_bool().ok_or_else(|| format!("{key} must be a boolean."))).transpose();
        let string =
            |key: &str| args.get(key).map(|v| v.as_str().ok_or_else(|| format!("{key} must be a string."))).transpose();
        let number = |key: &str, min: i32, max: i32| {
            args.get(key)
                .map(|v| {
                    v.as_f64()
                        .filter(|n| (f64::from(min)..=f64::from(max)).contains(n))
                        .ok_or_else(|| format!("{key} must be a number between {min} and {max}."))
                })
                .transpose()
        };
        let integer = |key: &str, min: i32, max: i32| {
            args.get(key)
                .map(|v| {
                    v.as_i64()
                        .and_then(|n| i32::try_from(n).ok())
                        .filter(|n| (min..=max).contains(n))
                        .ok_or_else(|| format!("{key} must be a whole number between {min} and {max}."))
                })
                .transpose()
        };
        match name {
            "desktop_set_colour" => {
                let transform = string("transform")?
                    .map(|id| choice("transform", id, &COLOURS.map(|(_, c)| (c.key(), c))))
                    .transpose()?;
                let lut_path = string("lut_path")?.map(str::to_owned);
                if let Some(path) = &lut_path {
                    validate_lut(path)?;
                }
                Ok(Self::Colour {
                    transform,
                    lut_path,
                    apply_to_preview: boolean("apply_to_preview")?,
                    apply_to_export: boolean("apply_to_export")?,
                })
            }
            "desktop_set_raw_development" => Ok(Self::Raw(RawPatch {
                brightness: number("brightness_stops", Limits::MIN_BRIGHTNESS_STOPS, Limits::MAX_BRIGHTNESS_STOPS)?,
                colour_space: string("colour_space")?
                    .map(|label| choice("colour_space", label, &COLOUR_SPACES))
                    .transpose()?,
                gamma: string("gamma")?.map(str::to_owned),
                white_balance: string("white_balance")?
                    .map(|label| choice("white_balance", label, &WHITE_BALANCE_MODES))
                    .transpose()?,
                temperature: integer(
                    "temperature_kelvin",
                    Limits::MIN_COLOR_TEMPERATURE_KELVIN,
                    Limits::MAX_COLOR_TEMPERATURE_KELVIN,
                )?,
                shift: number("white_balance_shift", Limits::MIN_WHITE_BALANCE_SHIFT, Limits::MAX_WHITE_BALANCE_SHIFT)?,
                iso: args.get("iso_speed").map(iso).transpose()?,
                quick: boolean("quick_development")?,
                chromatic_aberration: boolean("chromatic_aberration")?,
                peripheral_illumination: boolean("peripheral_illumination")?,
                sharpness: boolean("sharpness_enabled")?,
                strength: integer("sharpness_strength", 0, Limits::MAX_SHARPNESS_STRENGTH)?,
                fineness: integer("sharpness_fineness", 0, Limits::MAX_SHARPNESS_FINENESS)?,
                threshold: integer("sharpness_threshold", 0, Limits::MAX_SHARPNESS_THRESHOLD)?,
                noise: integer("noise_reduction", 0, Limits::MAX_NOISE_REDUCTION)?,
            })),
            _ => Err(format!("Unknown colour tool: {name}")),
        }
    }

    pub(super) fn apply(self, state: &mut AppState) -> Result<(), String> {
        match self {
            Self::Colour { transform, lut_path, apply_to_preview, apply_to_export } => {
                let mut next = state.colour.clone();
                if let Some(transform) = transform {
                    if !raw_development::colour_choices(state).iter().any(|(_, offered)| *offered == transform) {
                        return Err(
                            "This transform is unavailable for the clip's developed colour. See colour.transform_choices."
                                .into(),
                        );
                    }
                    next.choice = transform;
                }
                if let Some(path) = lut_path {
                    if next.choice != ColourChoice::CustomCubeLut {
                        return Err("Set transform to CustomCubeLut when supplying lut_path.".into());
                    }
                    next.lut_path = path;
                }
                next.apply_to_preview = apply_to_preview.unwrap_or(next.apply_to_preview);
                next.apply_to_export = apply_to_export.unwrap_or(next.apply_to_export);
                if next.choice == ColourChoice::CustomCubeLut && (next.apply_to_preview || next.apply_to_export) {
                    validate_lut(&next.lut_path)?;
                }
                let preview_changed = next.choice != state.colour.choice
                    || next.lut_path != state.colour.lut_path
                    || next.apply_to_preview != state.colour.apply_to_preview;
                if next.apply_to_export != state.colour.apply_to_export {
                    state.export_notice = None;
                }
                state.colour = next;
                if preview_changed {
                    state.schedule_preview();
                }
            }
            Self::Raw(patch) => {
                if !state.session.as_ref().is_some_and(|s| s.clip.is_cinema_raw) {
                    return Err("RAW development requires a Cinema RAW Light clip.".into());
                }
                let mut panel = state.raw.panel.clone();
                patch.apply(&mut panel)?;
                if panel != state.raw.panel {
                    state.raw.panel = panel;
                    raw_development::settings_changed(state);
                }
            }
        }
        Ok(())
    }
}

fn validate_lut(path: &str) -> Result<(), String> {
    let path = Path::new(path);
    if path.is_absolute()
        && path.extension().and_then(|ext| ext.to_str()).is_some_and(|ext| ext.eq_ignore_ascii_case("cube"))
        && path.is_file()
    {
        Ok(())
    } else {
        Err("Supply lut_path as the absolute path to an existing .cube file.".into())
    }
}

fn available<T>(value: Option<T>, enabled: bool, key: &str) -> Result<Option<T>, String> {
    if value.is_some() && !enabled {
        Err(format!("{key} is unavailable with the current RAW settings or decoder. See colour.raw_development."))
    } else {
        Ok(value)
    }
}

impl RawPatch {
    fn apply(self, panel: &mut RawPanel) -> Result<(), String> {
        let caps = panel.capabilities;
        if let Some(space) = self.colour_space {
            panel.select_colour_space(space);
        }
        if let Some(label) = self.gamma {
            panel.gamma = choice("gamma", &label, &panel.gamma_choices())?;
        }
        if let Some(mode) = self.white_balance {
            if !panel.white_balance_modes().iter().any(|(_, offered)| *offered == mode) {
                return Err("This white balance mode is unavailable for the clip.".into());
            }
            if panel.select_white_balance(mode) == raw_development::WhiteBalanceSelection::WhiteSampleRequested {
                return Err(
                    "Use Pick white in the editor to sample a neutral patch before selecting Sampled from clip.".into()
                );
            }
        }
        if (self.temperature.is_some() || self.shift.is_some()) && !panel.shows_custom_white_balance() {
            return Err("Set white_balance to Custom settings to edit temperature_kelvin or white_balance_shift.".into());
        }
        if let Some(value) = self.temperature {
            panel.temperature.set_number(f64::from(value));
        }
        if let Some(value) = self.shift {
            panel.white_balance_shift.set_number(value);
        }
        if let Some(value) = self.brightness {
            panel.brightness.set_number(value);
        }
        if let Some(value) = available(self.iso, caps.custom_iso, "iso_speed")? {
            panel.iso_speed = value;
        }
        for (requested, enabled, key, field) in [
            (self.quick, caps.quick_development, "quick_development", &mut panel.quick_development),
            (self.chromatic_aberration, caps.chromatic_aberration, "chromatic_aberration", &mut panel.chromatic_aberration),
            (
                self.peripheral_illumination,
                caps.peripheral_illumination,
                "peripheral_illumination",
                &mut panel.peripheral_illumination,
            ),
            (self.sharpness, caps.sharpness, "sharpness_enabled", &mut panel.sharpness_enabled),
        ] {
            if let Some(value) = available(requested, enabled, key)? {
                *field = value;
            }
        }
        let sharpness = panel.sharpness_values_enabled();
        for (requested, enabled, key, field) in [
            (self.strength, sharpness, "sharpness_strength", &mut panel.sharpness_strength),
            (self.fineness, sharpness, "sharpness_fineness", &mut panel.sharpness_fineness),
            (self.threshold, sharpness, "sharpness_threshold", &mut panel.sharpness_threshold),
            (self.noise, caps.noise_reduction, "noise_reduction", &mut panel.noise_reduction),
        ] {
            if let Some(value) = available(requested, enabled, key)? {
                field.set_number(f64::from(value));
            }
        }
        if let Some(problem) = panel.read_settings(false)?.validate().into_iter().find(|p| p.is_error()) {
            return Err(problem.message);
        }
        Ok(())
    }
}

fn raw_snapshot(panel: &RawPanel) -> Value {
    let caps = panel.capabilities;
    let number = |f: &NumberField| field_values::try_number(&f.text);
    let integer = |f: &NumberField| field_values::try_integer(&f.text);
    let colour_spaces: Map<_, _> = COLOUR_SPACES
        .iter()
        .map(|(label, space)| {
            let gammas = Limits::get_gamma_choices(*space).iter().map(|g| gamma_label(*g)).collect::<Vec<_>>();
            ((*label).into(), json!(gammas))
        })
        .collect();
    json!({
        "decoder_available":caps.available,
        "supported":{"quick_development":caps.quick_development, "chromatic_aberration":caps.chromatic_aberration,
            "peripheral_illumination":caps.peripheral_illumination, "iso_speed":caps.custom_iso,
            "sharpness_enabled":caps.sharpness, "noise_reduction":caps.noise_reduction},
        "brightness_stops":number(&panel.brightness),
        "colour_space":COLOUR_SPACES.iter().find(|(_, s)| *s == panel.color_space).map(|(label, _)| label),
        "gamma":gamma_label(panel.gamma), "gamma_choices_by_colour_space":colour_spaces,
        "white_balance":WHITE_BALANCE_MODES.iter().find(|(_, mode)| *mode == panel.white_balance).map(|(label, _)| label),
        "white_balance_choices":panel.white_balance_modes().into_iter()
            .filter(|(_, mode)| *mode != RawWhiteBalanceMode::Click || panel.white_sample.is_some()).map(|(label, _)| label).collect::<Vec<_>>(),
        "temperature_kelvin":integer(&panel.temperature), "white_balance_shift":number(&panel.white_balance_shift),
        "iso_speed":panel.iso_speed.filter(|_| caps.custom_iso), "recorded_iso_speed":panel.shooting_iso,
        "iso_choices":if caps.custom_iso { Limits::ISO_CHOICES } else { &[] },
        "quick_development":panel.is_quick_development_selected(),
        "chromatic_aberration":caps.chromatic_aberration && panel.chromatic_aberration,
        "peripheral_illumination":caps.peripheral_illumination && panel.peripheral_illumination,
        "sharpness_enabled":panel.sharpness_values_enabled(), "sharpness_strength":integer(&panel.sharpness_strength),
        "sharpness_fineness":integer(&panel.sharpness_fineness), "sharpness_threshold":integer(&panel.sharpness_threshold),
        "noise_reduction":integer(&panel.noise_reduction)
    })
}

pub(super) fn snapshot(state: &AppState) -> Value {
    let choices = raw_development::colour_choices(state)
        .into_iter()
        .map(|(label, c)| json!({"id":c.key(), "label":label}))
        .collect::<Vec<_>>();
    json!({
        "transform":state.colour.choice.key(), "transform_choices":choices, "lut_path":state.colour.lut_path,
        "apply_to_preview":state.colour.apply_to_preview, "apply_to_export":state.colour.apply_to_export,
        "raw_development":state.session.as_ref().filter(|s| s.clip.is_cinema_raw).map(|_| raw_snapshot(&state.raw.panel))
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::raw_development::tests::state_with_clip;

    fn call(state: &mut AppState, name: &str, args: Value) -> Result<(), String> {
        Command::parse(name, args.as_object().unwrap())?.apply(state)
    }

    #[test]
    fn colour_exposes_and_edits_the_active_clips_choices() {
        let mut state = state_with_clip(false, Default::default());
        let colour = "desktop_set_colour";
        assert!(snapshot(&state)["raw_development"].is_null());
        let choices = snapshot(&state)["transform_choices"].as_array().unwrap().clone();
        let transform = &choices[2]["id"];
        call(&mut state, colour, json!({"transform": transform, "apply_to_export":false})).unwrap();
        let current = snapshot(&state);
        assert_eq!(&current["transform"], transform);
        assert_eq!(current["apply_to_export"], false);
        assert_eq!(current["apply_to_preview"], true);
        assert!(call(
            &mut state,
            colour,
            json!({"transform":"CustomCubeLut", "apply_to_preview":false, "apply_to_export":true})
        )
        .is_err());
        assert_eq!(snapshot(&state), current);
        assert!(call(&mut state, "desktop_set_raw_development", json!({"brightness_stops":1})).is_err());
    }

    #[test]
    fn raw_edits_flow_to_export_and_refresh_compatible_transforms() {
        let mut state = state_with_clip(true, Default::default());
        let raw = "desktop_set_raw_development";
        call(&mut state, "desktop_set_colour", json!({"transform":"CanonLog2CinemaGamutToRec709"})).unwrap();
        call(
            &mut state,
            raw,
            json!({
                "colour_space":"BT.2020", "gamma":"HLG", "brightness_stops":0.75, "white_balance":"Custom settings",
                "temperature_kelvin":6200, "white_balance_shift":-0.4, "iso_speed":800, "quick_development":true,
                "sharpness_enabled":true, "sharpness_threshold":6, "noise_reduction":2
            }),
        )
        .unwrap();
        let result = snapshot(&state);
        assert_eq!(result["transform"], "None");
        let current = &result["raw_development"];
        assert_eq!(current["gamma"], "HLG");
        assert_eq!(current["temperature_kelvin"].as_i64(), Some(6200));
        assert_eq!(current["iso_speed"], 800);
        assert_eq!(current["quick_development"], true);
        let preview = state.session.as_ref().unwrap().raw_development.as_ref().unwrap();
        assert_eq!(preview.brightness_stops, 0.75);
        assert_eq!(preview.white_balance_shift, -0.4);
        assert_eq!(preview.sharpness_threshold, 6);
        let export = state.raw.panel.read_settings(true).unwrap();
        assert!(!export.quick_development);
        assert_eq!(export.noise_reduction, 2);
        call(&mut state, raw, json!({"iso_speed":null})).unwrap();
        assert!(snapshot(&state)["raw_development"]["iso_speed"].is_null());
    }

    #[test]
    fn incompatible_settings_and_wrong_types_leave_the_clip_untouched() {
        let mut state = state_with_clip(true, Default::default());
        state.raw.panel.capabilities.custom_iso = false;
        let initial = snapshot(&state);
        for args in [
            json!({"brightness_stops":2, "iso_speed":400}),
            json!({"colour_space":"Cinema Gamut", "gamma":"HLG"}),
            json!({"brightness_stops":2, "temperature_kelvin":6000}),
            json!({"sharpness_strength":4, "quick_development":true}),
            json!({"white_balance":"Sampled from clip"}),
            json!({"brightness_stops":3.0001}),
            json!({"temperature_kelvin":6000.5}),
            json!({"quick_development":"true"}),
            json!({}),
        ] {
            assert!(call(&mut state, "desktop_set_raw_development", args.clone()).is_err(), "{args}");
            assert_eq!(snapshot(&state), initial);
        }
        assert!(call(
            &mut state,
            "desktop_set_colour",
            json!({"transform":"CanonLog3Rec2020ToRec709", "apply_to_export":false})
        )
        .is_err());
        assert_eq!(snapshot(&state), initial);
    }
}
