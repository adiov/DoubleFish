//! Port of `src/DoubleFish.App/AppPreferences.cs` (and the records it stores from
//! `ExportPanel.VideoPreferences.cs`): the preferences file `settings.json`.
//!
//! Same keys and value forms as the C# writes with `System.Text.Json` (property names as they
//! are, enums as numbers), so one file serves both apps. The file sits in
//! `support::user_folders::data_folder()`: `%LOCALAPPDATA%\DoubleFish` on Windows, as in the C#.

use std::path::{Path, PathBuf};

use serde_json::{Map, Value};
use doublefish_core::api::Rational;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HeadsetSettings {
    pub width: i32,
    pub max_fps: i32,
    pub audio: bool,
}

impl Default for HeadsetSettings {
    fn default() -> Self {
        Self { width: 2880, max_fps: 30, audio: true }
    }
}

impl HeadsetSettings {
    pub fn frame_rate(self, source: Rational) -> Rational {
        if !source.is_valid() || source.to_double() < 1.0 {
            return Rational::new(i64::from(self.max_fps), 1);
        }
        // Keep the source cadence, including fractional rates such as 59.94 → 29.97.
        let divisor = (source.to_double() / f64::from(self.max_fps)).ceil().max(1.0) as i64;
        if let Some(denominator) = source.denominator.checked_mul(divisor) {
            Rational::new(source.numerator, denominator)
        } else {
            Rational::new(i64::from(self.max_fps), 1)
        }
    }

    fn read(value: Option<&Value>) -> Self {
        let settings = Self::default();
        let Some(object) = value.and_then(Value::as_object) else { return settings };
        Self {
            width: integer(object, "Width").filter(|width| matches!(width, 1920 | 2880 | 3840)).unwrap_or(settings.width),
            max_fps: integer(object, "MaxFps").filter(|rate| matches!(rate, 30 | 60)).unwrap_or(settings.max_fps),
            audio: boolean(object, "Audio").unwrap_or(settings.audio),
        }
    }
}

/// `ExportSizeSelection`.
#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub struct ExportSizeSelection {
    pub eye_size_option: i32,
    pub custom_eye_size: String,
}

/// `VideoExportFormat`. `codec` is the number of `VideoCodec`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VideoExportFormat {
    pub size: Option<ExportSizeSelection>,
    pub codec: i32,
    pub container: String,
    pub depth: i32,
    pub hevc444: bool,
}

/// `R5CVideoExportPreferences`.
#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub struct R5CVideoExportPreferences {
    pub stereo_vr: Option<VideoExportFormat>,
    pub stereo_theater: Option<VideoExportFormat>,
}

#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub struct AppPreferences {
    pub headset: HeadsetSettings,
    pub lens_preset: Option<String>,
    pub encoder: Option<String>,
    pub color: Option<String>,
    pub output_folder: Option<String>,
    pub cube_lut_path: Option<String>,
    pub ffmpeg_directory: Option<String>,
    pub preview_colour: Option<bool>,
    pub export_colour: Option<bool>,
    pub quick_raw_development: Option<bool>,
    /// `CinemaRawPreviewScale` as its number (1, 2 or 4).
    pub raw_preview_scale: Option<i32>,
    pub working_folder: Option<String>,
    pub active_folder_clip: Option<String>,
    /// `MediaFilter`: 0 all, 1 videos, 2 photos.
    pub media_filter: i32,
    /// `LensFilter`: 0 all, 1 2D, 2 3D.
    pub lens_filter: i32,
    pub compact_media_list: bool,
    pub cpu_image_processing: bool,
    pub nvidia_processor_id: Option<String>,
    pub r5c_video_export: Option<R5CVideoExportPreferences>,
    /// `RawColorTableSource` as its number; the key is `CanonColorTableSource`.
    pub raw_color_table_source: i32,
    /// The key is `CanonTablesDirectory`.
    pub verified_tables_directory: Option<String>,
}

impl AppPreferences {
    /// Where the preferences are kept; `None` when the system names no per-user folder.
    pub fn settings_path() -> Option<PathBuf> {
        doublefish_core::support::user_folders::data_folder().map(|folder| folder.join("settings.json"))
    }

    /// The saved preferences, or the defaults when there are none or they cannot be read.
    pub fn load() -> AppPreferences {
        Self::settings_path().map(|path| Self::load_from(&path)).unwrap_or_default()
    }

    pub fn load_from(path: &Path) -> AppPreferences {
        std::fs::read_to_string(path)
            .ok()
            .and_then(|text| Self::from_json(&text))
            .unwrap_or_default()
    }

    pub fn save(&self) -> std::io::Result<()> {
        match Self::settings_path() {
            Some(path) => self.save_to(&path),
            None => Err(std::io::Error::new(std::io::ErrorKind::NotFound, "No per-user data folder is available.")),
        }
    }

    /// Writes a temporary file beside the target and moves it over, like the C#.
    pub fn save_to(&self, path: &Path) -> std::io::Result<()> {
        if let Some(folder) = path.parent() {
            std::fs::create_dir_all(folder)?;
        }
        let unique = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|elapsed| elapsed.as_nanos())
            .unwrap_or_default();
        let mut temporary = path.as_os_str().to_owned();
        temporary.push(format!(".{:x}{:x}.tmp", std::process::id(), unique));
        let temporary = PathBuf::from(temporary);
        let result = std::fs::write(&temporary, self.to_json()).and_then(|()| std::fs::rename(&temporary, path));
        if result.is_err() {
            let _ = std::fs::remove_file(&temporary);
        }
        result
    }

    pub fn from_json(text: &str) -> Option<AppPreferences> {
        let value: Value = serde_json::from_str(text).ok()?;
        let object = value.as_object()?;
        Some(AppPreferences {
            headset: HeadsetSettings::read(object.get("HeadsetPreview")),
            lens_preset: string(object, "LensPreset"),
            encoder: string(object, "Encoder"),
            color: string(object, "Color"),
            output_folder: string(object, "OutputFolder"),
            cube_lut_path: string(object, "CubeLutPath"),
            ffmpeg_directory: string(object, "FFmpegDirectory"),
            preview_colour: boolean(object, "PreviewColour"),
            export_colour: boolean(object, "ExportColour"),
            quick_raw_development: boolean(object, "QuickRawDevelopment"),
            raw_preview_scale: integer(object, "RawPreviewScale"),
            working_folder: string(object, "WorkingFolder"),
            active_folder_clip: string(object, "ActiveFolderClip"),
            media_filter: integer(object, "MediaFilter").unwrap_or(0),
            lens_filter: integer(object, "LensFilter").unwrap_or(0),
            compact_media_list: boolean(object, "CompactMediaList").unwrap_or(false),
            cpu_image_processing: boolean(object, "CpuImageProcessing").unwrap_or(false),
            nvidia_processor_id: string(object, "NvidiaProcessorId"),
            r5c_video_export: object.get("R5CVideoExport").and_then(Value::as_object).map(|formats| {
                R5CVideoExportPreferences {
                    stereo_vr: formats.get("StereoVr").and_then(read_format),
                    stereo_theater: formats.get("StereoTheater").and_then(read_format),
                }
            }),
            raw_color_table_source: integer(object, "CanonColorTableSource").unwrap_or(0),
            verified_tables_directory: string(object, "CanonTablesDirectory"),
        })
    }

    pub fn to_json(&self) -> String {
        let mut object = Map::new();
        object.insert("HeadsetPreview".into(), serde_json::json!({
            "Width": self.headset.width, "MaxFps": self.headset.max_fps, "Audio": self.headset.audio
        }));
        object.insert("LensPreset".into(), optional_string(&self.lens_preset));
        object.insert("Encoder".into(), optional_string(&self.encoder));
        object.insert("Color".into(), optional_string(&self.color));
        object.insert("OutputFolder".into(), optional_string(&self.output_folder));
        object.insert("CubeLutPath".into(), optional_string(&self.cube_lut_path));
        object.insert("FFmpegDirectory".into(), optional_string(&self.ffmpeg_directory));
        object.insert("PreviewColour".into(), optional(self.preview_colour));
        object.insert("ExportColour".into(), optional(self.export_colour));
        object.insert("QuickRawDevelopment".into(), optional(self.quick_raw_development));
        object.insert("RawPreviewScale".into(), optional(self.raw_preview_scale));
        object.insert("WorkingFolder".into(), optional_string(&self.working_folder));
        object.insert("ActiveFolderClip".into(), optional_string(&self.active_folder_clip));
        object.insert("MediaFilter".into(), Value::from(self.media_filter));
        object.insert("LensFilter".into(), Value::from(self.lens_filter));
        object.insert("CompactMediaList".into(), Value::from(self.compact_media_list));
        object.insert("CpuImageProcessing".into(), Value::from(self.cpu_image_processing));
        object.insert("NvidiaProcessorId".into(), optional_string(&self.nvidia_processor_id));
        object.insert(
            "R5CVideoExport".into(),
            self.r5c_video_export.as_ref().map_or(Value::Null, |formats| {
                let mut both = Map::new();
                both.insert("StereoVr".into(), formats.stereo_vr.as_ref().map_or(Value::Null, write_format));
                both.insert("StereoTheater".into(), formats.stereo_theater.as_ref().map_or(Value::Null, write_format));
                Value::Object(both)
            }),
        );
        object.insert("CanonColorTableSource".into(), Value::from(self.raw_color_table_source));
        object.insert("CanonTablesDirectory".into(), optional_string(&self.verified_tables_directory));
        Value::Object(object).to_string()
    }
}

fn string(object: &Map<String, Value>, key: &str) -> Option<String> {
    object.get(key).and_then(Value::as_str).map(str::to_owned)
}

fn boolean(object: &Map<String, Value>, key: &str) -> Option<bool> {
    object.get(key).and_then(Value::as_bool)
}

fn integer(object: &Map<String, Value>, key: &str) -> Option<i32> {
    object.get(key).and_then(Value::as_i64).and_then(|value| i32::try_from(value).ok())
}

fn optional_string(value: &Option<String>) -> Value {
    value.as_deref().map_or(Value::Null, Value::from)
}

fn optional<T: Into<Value>>(value: Option<T>) -> Value {
    value.map_or(Value::Null, Into::into)
}

fn read_format(value: &Value) -> Option<VideoExportFormat> {
    let object = value.as_object()?;
    Some(VideoExportFormat {
        size: object.get("Size").and_then(Value::as_object).map(|size| ExportSizeSelection {
            eye_size_option: integer(size, "EyeSizeOption").unwrap_or(0),
            custom_eye_size: string(size, "CustomEyeSize").unwrap_or_default(),
        }),
        codec: integer(object, "Codec")?,
        container: string(object, "Container")?,
        depth: integer(object, "Depth").unwrap_or(0),
        hevc444: boolean(object, "Hevc444").unwrap_or(false),
    })
}

fn write_format(format: &VideoExportFormat) -> Value {
    let mut object = Map::new();
    object.insert(
        "Size".into(),
        format.size.as_ref().map_or(Value::Null, |size| {
            let mut fields = Map::new();
            fields.insert("EyeSizeOption".into(), Value::from(size.eye_size_option));
            fields.insert("CustomEyeSize".into(), Value::from(size.custom_eye_size.as_str()));
            Value::Object(fields)
        }),
    );
    object.insert("Codec".into(), Value::from(format.codec));
    object.insert("Container".into(), Value::from(format.container.as_str()));
    object.insert("Depth".into(), Value::from(format.depth));
    object.insert("Hevc444".into(), Value::from(format.hevc444));
    Value::Object(object)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> AppPreferences {
        AppPreferences {
            headset: HeadsetSettings { width: 3840, max_fps: 60, audio: false },
            lens_preset: Some("rf-5.2mm-f2.8-l-dual-fisheye".into()),
            encoder: Some("H265".into()),
            color: Some("RecordedDisplayAssist".into()),
            output_folder: Some("D:\\Exports".into()),
            cube_lut_path: Some("D:\\Looks\\film \"A\".cube".into()),
            ffmpeg_directory: None,
            preview_colour: Some(true),
            export_colour: Some(false),
            quick_raw_development: Some(true),
            raw_preview_scale: Some(4),
            working_folder: Some("D:\\Clips".into()),
            active_folder_clip: Some("D:\\Clips\\A001.MP4".into()),
            media_filter: 1,
            lens_filter: 2,
            compact_media_list: true,
            cpu_image_processing: true,
            nvidia_processor_id: Some("0f8fad5b-d9cb-469f-a165-70867728950e".into()),
            r5c_video_export: Some(R5CVideoExportPreferences {
                stereo_vr: Some(VideoExportFormat {
                    size: Some(ExportSizeSelection { eye_size_option: -1, custom_eye_size: "3840".into() }),
                    codec: 2,
                    container: ".mp4".into(),
                    depth: 10,
                    hevc444: true,
                }),
                stereo_theater: None,
            }),
            raw_color_table_source: 2,
            verified_tables_directory: Some("C:\\Tables".into()),
        }
    }

    #[test]
    fn headset_rate_preserves_source_cadence_and_handles_old_or_invalid_settings() {
        let settings = HeadsetSettings::read(Some(&serde_json::json!({"Width": -1, "MaxFps": 999})));
        assert_eq!(settings, HeadsetSettings::default());
        assert_eq!(settings.frame_rate(Rational::default()), Rational::new(30, 1));
        assert_eq!(settings.frame_rate(Rational::new(24000, 1001)), Rational::new(24000, 1001));
        assert_eq!(settings.frame_rate(Rational::new(60000, 1001)).to_double(), 30000.0 / 1001.0);
        assert_eq!(settings.frame_rate(Rational::new(50, 1)).to_double(), 25.0);
    }

    #[test]
    fn round_trips_every_key() {
        let preferences = sample();
        assert_eq!(AppPreferences::from_json(&preferences.to_json()), Some(preferences));
        let defaults = AppPreferences::default();
        assert_eq!(AppPreferences::from_json(&defaults.to_json()), Some(defaults));
    }

    #[test]
    fn writes_the_keys_of_the_csharp_file() {
        let json: Value = serde_json::from_str(&sample().to_json()).unwrap();
        let object = json.as_object().unwrap();
        for key in [
            "LensPreset", "Encoder", "Color", "OutputFolder", "CubeLutPath", "FFmpegDirectory", "PreviewColour",
            "ExportColour", "QuickRawDevelopment", "RawPreviewScale", "WorkingFolder", "ActiveFolderClip",
            "MediaFilter", "LensFilter", "CompactMediaList", "CpuImageProcessing", "NvidiaProcessorId",
            "R5CVideoExport", "CanonColorTableSource", "CanonTablesDirectory",
        ] {
            assert!(object.contains_key(key), "{key}");
        }
        assert!(object.contains_key("HeadsetPreview"));
        assert_eq!(object["R5CVideoExport"]["StereoVr"]["Size"]["EyeSizeOption"], -1);
        assert_eq!(object["CanonColorTableSource"], 2);
    }

    #[test]
    fn reads_a_file_written_by_the_csharp_app() {
        // What System.Text.Json writes for the C# record (order of the constructor, then the properties).
        let text = r#"{"LensPreset":"generic-dual-fisheye-180","Encoder":"ProRes422HQ","Color":"None","OutputFolder":null,"CubeLutPath":null,"FFmpegDirectory":"C:\\ffmpeg\\bin","PreviewColour":true,"ExportColour":true,"QuickRawDevelopment":false,"RawPreviewScale":2,"WorkingFolder":null,"ActiveFolderClip":null,"MediaFilter":0,"LensFilter":0,"CompactMediaList":false,"CpuImageProcessing":false,"NvidiaProcessorId":null,"R5CVideoExport":null,"CanonColorTableSource":0,"CanonTablesDirectory":null}"#;
        let preferences = AppPreferences::from_json(text).unwrap();
        assert_eq!(preferences.headset, HeadsetSettings::default());
        assert_eq!(preferences.encoder.as_deref(), Some("ProRes422HQ"));
        assert_eq!(preferences.ffmpeg_directory.as_deref(), Some("C:\\ffmpeg\\bin"));
        assert_eq!(preferences.raw_preview_scale, Some(2));
        assert_eq!(preferences.r5c_video_export, None);
    }

    #[test]
    fn unreadable_text_gives_none_and_missing_keys_give_defaults() {
        assert_eq!(AppPreferences::from_json("not json"), None);
        assert_eq!(AppPreferences::from_json("[]"), None);
        assert_eq!(AppPreferences::from_json("{}"), Some(AppPreferences::default()));
    }

    #[test]
    fn saves_and_loads_a_file() {
        let folder = std::env::temp_dir().join(format!("doublefish-app-prefs-{}", std::process::id()));
        let path = folder.join("nested").join("settings.json");
        let preferences = sample();
        preferences.save_to(&path).unwrap();
        assert_eq!(AppPreferences::load_from(&path), preferences);
        // No temporary file is left behind.
        assert_eq!(std::fs::read_dir(path.parent().unwrap()).unwrap().count(), 1);
        preferences.save_to(&path).unwrap();
        assert_eq!(AppPreferences::load_from(&path), preferences);
        assert_eq!(AppPreferences::load_from(&folder.join("absent.json")), AppPreferences::default());
        let _ = std::fs::remove_dir_all(&folder);
    }
}
