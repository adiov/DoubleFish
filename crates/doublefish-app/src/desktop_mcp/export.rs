use doublefish_core::api::{ConversionSettings, VideoCodec};
use serde_json::{json, Map, Value};

use super::tool;
use crate::app::AppState;
use crate::export_panel::{label_of, ExportPanelState, PanelEffects, CODECS, CONTAINERS, CUSTOM_SIZE};

pub(super) fn tools() -> Vec<Value> {
    vec![
        tool(
            "desktop_set_export_settings",
            "Change the active clip's export settings together. Use the labels in desktop_state.export_settings.choices. Layout and codec select the available options. This does not start an export.",
            json!({
                "layout":{"type":"string","description":"An available VR layout label."},
                "codec":{"type":"string","enum":labels(&CODECS),"description":"Video only."},
                "container":{"type":"string","enum":labels(&CONTAINERS),"description":"Movie container."},
                "eye_size":{"type":"integer","minimum":0,"maximum":ConversionSettings::MAX_OUTPUT_EYE_SIZE_PIXELS,
                    "description":"Width per eye in pixels. Zero selects automatic if available. See choices for presets and custom widths."},
                "bit_depth":{"type":"integer","enum":[0,8,10,16],"description":"Video depth. Zero selects automatic if available."},
                "audio":{"type":"string","description":"An available audio handling label, for clips with audio."},
                "jpeg_quality":{"type":"integer","minimum":1,"maximum":10,"description":"JPEG stills only. 10 is highest quality."}
            }),
            &[],
        ),
        tool(
            "desktop_cancel_export",
            "Cancel one waiting or running export by its ID from desktop_state.export_jobs. A running export may take time to stop.",
            json!({"job_id":{"type":"integer","minimum":1}}),
            &["job_id"],
        ),
    ]
}

pub(super) enum Command {
    Settings(Settings),
    Cancel(u64),
}

#[derive(Default)]
pub(super) struct Settings {
    layout: Option<String>,
    codec: Option<String>,
    container: Option<String>,
    eye_size: Option<i32>,
    bit_depth: Option<i32>,
    audio: Option<String>,
    jpeg_quality: Option<i32>,
}

impl Command {
    pub(super) fn parse(name: &str, args: &Map<String, Value>) -> Result<Self, String> {
        match name {
            "desktop_cancel_export" => {
                let id = args
                    .get("job_id")
                    .and_then(Value::as_u64)
                    .filter(|id| *id > 0 && args.len() == 1)
                    .ok_or("Supply a single positive integer job_id from desktop_state.")?;
                Ok(Self::Cancel(id))
            }
            "desktop_set_export_settings" => {
                if args.is_empty() {
                    return Err("Supply at least one export setting.".into());
                }
                let mut settings = Settings::default();
                for (key, value) in args {
                    let label =
                        || value.as_str().map(str::to_owned).ok_or_else(|| format!("{key} must be a label from export_settings.choices."));
                    let integer = || value.as_i64().and_then(|n| i32::try_from(n).ok()).ok_or_else(|| format!("{key} must be an integer."));
                    match key.as_str() {
                        "layout" => settings.layout = Some(label()?),
                        "codec" => settings.codec = Some(label()?),
                        "container" => settings.container = Some(label()?),
                        "audio" => settings.audio = Some(label()?),
                        "eye_size" => settings.eye_size = Some(integer()?),
                        "bit_depth" => settings.bit_depth = Some(integer()?),
                        "jpeg_quality" => settings.jpeg_quality = Some(integer()?),
                        _ => return Err(format!("Unknown export setting: {key}.")),
                    }
                }
                Ok(Self::Settings(settings))
            }
            _ => Err(format!("Unknown desktop tool: {name}")),
        }
    }

    pub(super) fn apply(self, state: &mut AppState) -> Result<(), String> {
        match self {
            Self::Cancel(id) => {
                let job = state.queue.job(id).ok_or_else(|| format!("No export job has ID {id}."))?;
                if !job.can_cancel {
                    return Err(format!("Export job {id} cannot be cancelled ({}).", job.status));
                }
                state.queue.cancel(id);
            }
            Self::Settings(settings) => {
                let mut panel = state.export.clone();
                let effects = settings.edit(&mut panel)?;
                state.export = panel;
                state.export_panel_changed(effects);
            }
        }
        Ok(())
    }
}

fn labels<T>(options: &[(&'static str, T)]) -> Vec<&'static str> {
    options.iter().map(|(label, _)| *label).collect()
}

fn select<T: Copy>(key: &str, label: &str, options: &[(&str, T)]) -> Result<T, String> {
    options.iter().find(|(text, _)| *text == label).map(|(_, value)| *value).ok_or_else(|| {
        let valid = options.iter().map(|(text, _)| *text).collect::<Vec<_>>().join(", ");
        format!("Invalid {key} for these export settings. Choose from {valid}.")
    })
}

fn containers(panel: &ExportPanelState) -> &'static [(&'static str, &'static str)] {
    match panel.codec {
        VideoCodec::DpxSequence => &[],
        VideoCodec::ProRes422HQ => &CONTAINERS[1..],
        _ => &CONTAINERS,
    }
}

fn fixed_depth(panel: &ExportPanelState) -> bool {
    panel.codec == VideoCodec::ProRes422HQ || (matches!(panel.codec, VideoCodec::H265 | VideoCodec::H265Nvenc) && panel.hevc444)
}

fn depths(panel: &ExportPanelState) -> Vec<i32> {
    if fixed_depth(panel) {
        vec![10]
    } else {
        panel.depth_options().iter().map(|(_, depth)| *depth).collect()
    }
}

impl Settings {
    fn edit(&self, panel: &mut ExportPanelState) -> Result<PanelEffects, String> {
        let is_still = panel.media().ok_or("Open a clip before changing export settings.")?.is_still_image;
        let mut effects = PanelEffects::default();
        if is_still {
            if self.codec.is_some() || self.container.is_some() || self.bit_depth.is_some() || self.audio.is_some() {
                return Err("JPEG stills accept layout, eye_size and jpeg_quality.".into());
            }
            if let Some(layout) = &self.layout {
                let format = select("layout", layout, &panel.still_layout_options())?;
                effects = panel.set_still_format(format);
            }
            if let Some(quality) = self.jpeg_quality {
                if !(1..=10).contains(&quality) {
                    return Err("jpeg_quality must be between 1 and 10.".into());
                }
                panel.still_quality = quality;
            }
        } else {
            if self.jpeg_quality.is_some() {
                return Err("jpeg_quality applies only to JPEG stills.".into());
            }
            if let Some(layout) = &self.layout {
                let layout = select("layout", layout, &panel.video_layout_options())?;
                effects = panel.set_video_layout(layout);
            }
            if let Some(codec) = &self.codec {
                panel.set_codec(select("codec", codec, &CODECS)?, true);
            }
            if let Some(container) = &self.container {
                if containers(panel).is_empty() {
                    return Err("DPX image sequences have no movie container.".into());
                }
                panel.container = select("container", container, containers(panel))?;
            }
            if let Some(depth) = self.bit_depth {
                let options = depths(panel);
                if !options.contains(&depth) {
                    return Err(format!("Choose a bit_depth from {options:?} for these export settings."));
                }
                if !fixed_depth(panel) {
                    panel.depth = depth;
                }
            }
            if let Some(audio) = &self.audio {
                if !panel.media().is_some_and(|media| media.has_audio) {
                    return Err("This clip has no audio.".into());
                }
                panel.audio = select("audio", audio, panel.audio_options())?;
            }
            crate::session::validate_problems(&panel.read_encoder()?.validate())?;
            panel.refresh_preset();
        }
        if let Some(size) = self.eye_size {
            let sizes = panel.size_options();
            if sizes.iter().any(|(_, value)| *value == size && size != CUSTOM_SIZE) {
                panel.size_option = size;
            } else if size > 0 && sizes.iter().any(|(_, value)| *value == CUSTOM_SIZE) {
                panel.size_option = CUSTOM_SIZE;
                panel.custom_eye_size = size.to_string();
            } else {
                return Err("Choose an eye_size offered for this layout.".into());
            }
            panel.read_eye_size()?;
        }
        Ok(effects)
    }
}

pub(super) fn snapshot(state: &AppState) -> Value {
    let panel = &state.export;
    let Some(media) = panel.media().filter(|_| state.session.is_some()) else { return Value::Null };
    let (layout, layouts) = if media.is_still_image {
        let options = panel.still_layout_options();
        (label_of(&options, panel.still_format), labels(&options))
    } else {
        let options = panel.video_layout_options();
        (label_of(&options, panel.video_layout), labels(&options))
    };
    let sizes = panel.size_options();
    let eye_size = if panel.size_option == CUSTOM_SIZE { panel.read_eye_size().ok() } else { Some(panel.size_option) };
    let mut result = json!({
        "layout":layout, "eye_size":eye_size, "resolved_eye_size":panel.read_eye_size().ok(), "dimensions":panel.dimensions_text(),
        "choices":{"layout":layouts,"eye_size":sizes.iter().map(|(_, size)| *size).filter(|size| *size != CUSTOM_SIZE).collect::<Vec<_>>()}
    });
    if sizes.iter().any(|(_, size)| *size == CUSTOM_SIZE) {
        result["choices"]["custom_eye_size"] = json!({"minimum":ConversionSettings::MIN_OUTPUT_EYE_SIZE_PIXELS,
            "maximum":ConversionSettings::MAX_OUTPUT_EYE_SIZE_PIXELS, "multipleOf":2});
    }
    if media.is_still_image {
        result["jpeg_quality"] = json!(panel.still_quality);
        result["choices"]["jpeg_quality"] = json!({"minimum":1,"maximum":10});
    } else {
        result["codec"] = json!(label_of(&CODECS, panel.codec));
        result["choices"]["codec"] = json!(labels(&CODECS));
        let containers = containers(panel);
        if !containers.is_empty() {
            result["container"] = json!(label_of(containers, panel.container));
            result["choices"]["container"] = json!(labels(containers));
        }
        result["bit_depth"] = json!(if fixed_depth(panel) { 10 } else { panel.depth });
        result["choices"]["bit_depth"] = json!(depths(panel));
        if media.has_audio {
            result["audio"] = json!(label_of(panel.audio_options(), panel.audio));
            result["choices"]["audio"] = json!(labels(panel.audio_options()));
        }
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::clip_edits::tests::{session_for, test_folder};
    use crate::export_queue::{ExportJob, ExportWork};
    use doublefish_core::api::ExportRequest;

    fn set(state: &mut AppState, args: Value) -> Result<(), String> {
        Command::parse("desktop_set_export_settings", args.as_object().unwrap())?.apply(state)
    }

    #[test]
    fn movie_changes_apply_together_and_follow_codec_and_layout_options() {
        let folder = test_folder("mcp-export-settings");
        let (mut session, mut panel) = session_for(&folder.join("clip.mp4"));
        session.clip.media.has_audio = true;
        panel.set_clip(session.media(), None);
        let mut state = AppState::new(None, Default::default());
        state.session = Some(session);
        state.export = panel;
        set(&mut state, json!({"codec":"H.264 / AVC","layout":"2D 180°","container":"MP4","bit_depth":8,"eye_size":1024,"audio":"Mute"}))
            .unwrap();
        let settings = snapshot(&state);
        assert_eq!(settings["eye_size"], 1024);
        assert_eq!(settings["resolved_eye_size"], 1024);
        assert_eq!(settings["layout"], "2D 180°");
        assert_eq!(settings["audio"], "Mute");
        assert!(set(&mut state, json!({"layout":"3D Theater","codec":"ProRes 422 HQ","container":"MP4"})).is_err());
        assert!(set(&mut state, json!({"layout":"3D Theater","eye_size":1024})).is_err());
        assert!(set(&mut state, json!({"layout":"2D 180°","eye_size":1023})).is_err());
        assert!(set(&mut state, json!({"bit_depth":null})).is_err());
        assert_eq!(snapshot(&state), settings);

        set(&mut state, json!({"layout":"3D Theater","codec":"ProRes 422 HQ","eye_size":960})).unwrap();
        let pro_res = snapshot(&state);
        assert_eq!(pro_res["choices"]["container"], json!(["MOV"]));
        assert_eq!(pro_res["choices"]["bit_depth"], json!([10]));
        assert!(pro_res["choices"].get("custom_eye_size").is_none());
        set(&mut state, json!({"codec":"DPX image sequence","bit_depth":16,"audio":"Separate WAV tracks"})).unwrap();
        let dpx = snapshot(&state);
        assert_eq!(dpx["bit_depth"], 16);
        assert!(dpx.get("container").is_none());
        assert_eq!(dpx["choices"]["audio"], json!(["Separate WAV tracks", "Mute"]));
        std::fs::remove_dir_all(folder).unwrap();
    }

    #[test]
    fn stills_only_accept_settings_for_their_geometry() {
        let folder = test_folder("mcp-still-export");
        let (mut session, mut panel) = session_for(&folder.join("still.jpg"));
        session.clip.media.is_still_image = true;
        panel.set_clip(session.media(), None);
        panel.set_source_geometry(true, true, false);
        let mut state = AppState::new(None, Default::default());
        state.session = Some(session);
        state.export = panel;
        set(&mut state, json!({"layout":"2D Theater","eye_size":1920,"jpeg_quality":7})).unwrap();
        let settings = snapshot(&state);
        assert_eq!(settings["jpeg_quality"], 7);
        assert!(settings.get("codec").is_none());
        assert!(set(&mut state, json!({"layout":"3D Theater","jpeg_quality":2})).is_err());
        assert!(set(&mut state, json!({"layout":"2D 180°","codec":"H.264 / AVC"})).is_err());
        assert!(set(&mut state, json!({"jpeg_quality":11})).is_err());
        assert_eq!(snapshot(&state), settings);
        std::fs::remove_dir_all(folder).unwrap();
    }

    #[test]
    fn cancelling_uses_the_queue_job_id_without_an_open_clip() {
        let mut state = AppState::new(None, Default::default());
        let request = ExportRequest::new("clip.mp4", "out.mp4", Default::default(), Default::default());
        let job = ExportJob::new("clip.mp4", "out.mp4", ExportWork::Video(Box::new(request)), None, false);
        let id = state.queue.enqueue(vec![job]).unwrap();
        let cancel = |id| Command::parse("desktop_cancel_export", json!({"job_id":id}).as_object().unwrap()).unwrap();
        assert!(cancel(id + 1).apply(&mut state).is_err());
        cancel(id).apply(&mut state).unwrap();
        assert_eq!(state.queue.job(id).unwrap().status, "Cancelled");
        assert!(cancel(id).apply(&mut state).is_err());
    }
}
