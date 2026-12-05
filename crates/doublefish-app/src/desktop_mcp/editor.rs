use serde_json::{json, Map, Value};

use super::tool;
use crate::app::AppState;
use crate::session::{format_trim_seconds, read_playback_marker, ClipSession};

pub(super) fn tools() -> Vec<Value> {
    let seconds = json!({"type":["number","null"], "minimum":0});
    vec![
        tool("desktop_set_preview_view", "Switch the preview between the original fisheye image and the projected output. Wait for preview_ready before requesting the image.", json!({"view":{"type":"string","enum":["original","projected"]}}), &["view"]),
        tool("desktop_playback", "Play, pause, step one frame, or jump to the beginning or end of the current trim range.", json!({"action":{"type":"string","enum":["play","pause","previous_frame","next_frame","first_frame","last_frame"]}}), &["action"]),
        tool("desktop_set_trim", "Set video trim points in seconds. The start is inclusive and the end is exclusive. Omit a point to preserve it or pass null to clear it. Clear both to export the full clip.", json!({"start_seconds":seconds,"end_seconds":seconds}), &[]),
        tool("desktop_select_calibration", "Select a lens calibration by its exact label from clip.calibration.choices. Changing calibration reapplies the editor's lens defaults.", json!({"label":{"type":"string"}}), &["label"]),
        tool("desktop_detect_circles", "Detect lens circles at the current playhead. Poll clip.calibration.detecting until false, then check status and the preview.", json!({}), &[]),
    ]
}

pub(super) enum Command {
    View(bool),
    Playback(Playback),
    Trim { start: Marker, end: Marker },
    Calibration(String),
    DetectCircles,
}

pub(super) enum Playback {
    Play,
    Pause,
    Step(i64),
    Boundary(bool),
}

pub(super) enum Marker {
    Keep,
    Clear,
    Set(f64),
}

impl Marker {
    fn parse(value: Option<&Value>, key: &str) -> Result<Self, String> {
        match value {
            None => Ok(Self::Keep),
            Some(Value::Null) => Ok(Self::Clear),
            Some(value) => value
                .as_f64()
                .filter(|v| v.is_finite() && *v >= 0.0)
                .map(Self::Set)
                .ok_or_else(|| format!("{key} must be a nonnegative number or null.")),
        }
    }

    fn resolve(self, previous: &str, duration: f64) -> Result<String, String> {
        match self {
            Self::Keep => Ok(previous.to_owned()),
            Self::Clear => Ok(String::new()),
            Self::Set(n) if n <= duration => Ok(format_trim_seconds(n)),
            Self::Set(_) => Err(format!("Trim points must be within the clip duration of {duration} seconds.")),
        }
    }
}

impl Command {
    pub(super) fn parse(name: &str, args: &Map<String, Value>) -> Result<Self, String> {
        match name {
            "desktop_set_trim" => {
                if args.is_empty() {
                    return Err("Supply start_seconds or end_seconds.".into());
                }
                Ok(Self::Trim {
                    start: Marker::parse(args.get("start_seconds"), "start_seconds")?,
                    end: Marker::parse(args.get("end_seconds"), "end_seconds")?,
                })
            }
            "desktop_set_preview_view" => match args.get("view").and_then(Value::as_str) {
                Some("original") => Ok(Self::View(true)),
                Some("projected") => Ok(Self::View(false)),
                _ => Err("Choose original or projected for view.".into()),
            },
            "desktop_playback" => Ok(Self::Playback(match args.get("action").and_then(Value::as_str) {
                Some("play") => Playback::Play,
                Some("pause") => Playback::Pause,
                Some("previous_frame") => Playback::Step(-1),
                Some("next_frame") => Playback::Step(1),
                Some("first_frame") => Playback::Boundary(false),
                Some("last_frame") => Playback::Boundary(true),
                _ => return Err("Choose one of the listed playback actions.".into()),
            })),
            "desktop_select_calibration" => args
                .get("label")
                .and_then(Value::as_str)
                .map(|s| Self::Calibration(s.to_owned()))
                .ok_or_else(|| "Supply a calibration label.".into()),
            "desktop_detect_circles" => Ok(Self::DetectCircles),
            _ => Err(format!("Unknown editor tool {name}.")),
        }
    }

    pub(super) fn apply(self, state: &mut AppState) -> Result<(), String> {
        let session = state.session.as_ref().ok_or("Open a clip before editing.")?;
        match self {
            Self::View(source) => {
                if source != state.view.show_source {
                    state.view.show_source = source;
                    state.schedule_preview();
                }
            }
            Self::Calibration(label) => {
                let index = session
                    .clip
                    .choices
                    .iter()
                    .position(|choice| choice.label() == label)
                    .ok_or("Choose a label from clip.calibration.choices.")?;
                if index != session.choice {
                    state.select_calibration(index);
                    crate::corrections::tick(state);
                }
            }
            Self::DetectCircles => {
                if session.clip.is_cinema_raw {
                    return Err("Circle detection is unavailable for Cinema RAW.".into());
                }
                if !state.is_detecting() {
                    state.detect_circles();
                }
            }
            Self::Playback(action) => {
                if !state.has_playback_controls() {
                    return Err("Playback requires a video clip.".into());
                }
                match action {
                    Playback::Play if !state.is_playing() => {
                        let (first, last, _) = session.playback_bounds();
                        if last <= first {
                            return Err("The selected playback range contains fewer than two frames.".into());
                        }
                        state.toggle_playback();
                        if !state.is_playing() {
                            return Err(state.status.clone());
                        }
                    }
                    Playback::Pause if state.is_playing() => state.pause_playback(),
                    Playback::Step(direction) => state.step_frame(direction),
                    Playback::Boundary(end) => state.seek_boundary(end),
                    _ => {}
                }
            }
            Self::Trim { start, end } => {
                if !state.has_playback_controls() {
                    return Err("Trimming requires a video clip.".into());
                }
                let duration = session.media().duration.total_seconds();
                let start = start.resolve(&session.trim_start, duration)?;
                let end = end.resolve(&session.trim_end, duration)?;
                let read = |s: &str, default| {
                    if s.is_empty() {
                        Ok(default)
                    } else {
                        read_playback_marker(s).ok_or("Replace the invalid trim point in the editor.")
                    }
                };
                let first = read(&start, 0.0)?;
                let last = read(&end, duration)?;
                if first >= last || last > duration {
                    return Err("Trim start must precede trim end, within the clip duration.".into());
                }
                state.pause_playback();
                let session = state.session.as_mut().unwrap();
                session.trim_start = start;
                session.trim_end = end;
                state.export_notice = None;
            }
        }
        Ok(())
    }
}

pub(super) fn trim(session: &ClipSession) -> Value {
    json!({"start_seconds":read_playback_marker(&session.trim_start), "end_seconds":read_playback_marker(&session.trim_end)})
}

pub(super) fn calibration(session: &ClipSession, detecting: bool) -> Value {
    let choices: Vec<_> = session.clip.choices.iter().map(|choice| choice.label()).collect();
    json!({"selected":session.selected_choice().map(|choice| choice.label()), "choices":choices,
        "status":session.calibration_status(), "can_detect_circles":!session.clip.is_cinema_raw, "detecting":detecting})
}
