//! The Tools and Clip edits menus of the top bar (`MainWindow.xaml`, `MainWindow.Settings.cs`).

use eframe::egui;

use doublefish_core::api::FFmpegSource;
use doublefish_core::color::raw_color_tables::{self, RawColorTableSource};
use doublefish_core::ffmpeg::ffmpeg_installation;

use crate::app::AppState;
use crate::clip::parent_folder;

pub fn menu_bar(ui: &mut egui::Ui, state: &mut AppState) {
    if state.editor_enabled() {
        // `ClipEditsMenu.IsEnabled = enabled && _portableClipEditsOperation is null`.
        let idle = !state.clip_edits.transfer.is_busy();
        ui.add_enabled_ui(idle, |ui| {
            ui.menu_button("Clip edits", |ui| {
                if ui.button("Save clip edits…").clicked() {
                    ui.close();
                    crate::portable_ui::save_clip_edits(state);
                }
                if ui.button("Load clip edits…").clicked() {
                    ui.close();
                    crate::portable_ui::load_clip_edits(state);
                }
                ui.separator();
                if ui.add_enabled(crate::resolve_link::can_save(state), egui::Button::new("Save Resolve link"))
                    .on_disabled_hover_text("Open a video with factory lens calibration.")
                    .clicked()
                {
                    ui.close();
                    crate::resolve_link::save(state);
                }
            });
        });
    }
    ui.menu_button("Tools", |ui| {
        let editable = !state.queue.is_busy();
        if !editable {
            ui.add_enabled(false, egui::Button::new("Settings are read-only during export"));
        }
        ui.add_enabled_ui(editable, |ui| {
            ui.menu_button("Image processing", |ui| image_processing_menu(ui, state));
            ui.menu_button("FFmpeg", |ui| ffmpeg_menu(ui, state));
            ui.menu_button("RAW colour", |ui| raw_colour_menu(ui, state));
            ui.menu_button("DaVinci Resolve plugin", |ui| resolve_plugin_menu(ui, state));
        });
        ui.separator();
        if ui.button("Copy MCP configuration")
            .on_hover_text("Copy the JSON to paste into your AI client's MCP server settings.")
            .clicked()
        {
            ui.close();
            match mcp_configuration() {
                Ok(config) => {
                    ui.ctx().copy_text(config);
                    state.set_status("Configuration copied. Paste it into your AI client's MCP server settings.");
                }
                Err(message) => state.set_status(message),
            }
        }
    });
}

fn resolve_plugin_menu(ui: &mut egui::Ui, state: &mut AppState) {
    use crate::installer::{self, Action};

    ui.label(installer::status());
    ui.separator();
    for (action, verb) in [(Action::Install, "Install"), (Action::Remove, "Remove")] {
        if !ui.add_enabled(!state.plugin_install_running, egui::Button::new(format!("{verb}…"))).clicked() {
            continue;
        }
        ui.close();
        let destination = installer::destination();
        let prompt = format!("{verb} the DoubleFish plugin for all users?\n\n{}\n\nAdministrator approval is required.", destination.display());
        let answer = rfd::MessageDialog::new()
            .set_level(rfd::MessageLevel::Warning)
            .set_title(format!("{verb} DaVinci Resolve plugin"))
            .set_description(prompt)
            .set_buttons(rfd::MessageButtons::YesNo)
            .show();
        if answer == rfd::MessageDialogResult::Yes {
            let emitter = state.jobs.emitter.clone();
            let result = std::thread::Builder::new().name("doublefish-resolve-plugin".into()).spawn(move || {
                emitter.emit(crate::jobs::AppEvent::ResolvePluginFinished(installer::run(action)));
            });
            match result {
                Ok(_) => {
                    state.plugin_install_running = true;
                    state.set_status("Waiting for the Resolve plugin installer…");
                }
                Err(error) => state.set_status(format!("Couldn’t start the Resolve plugin installer. {error}")),
            }
        }
        break;
    }
}

fn mcp_configuration() -> Result<String, String> {
    let exe = std::env::current_exe().map_err(|error| format!("Couldn’t locate DoubleFish. {error}"))?;
    let command = exe.to_str().ok_or("The DoubleFish executable path cannot be represented in JSON.")?;
    let config = serde_json::json!({"mcpServers": {"doublefish": {"command": command, "args": ["--mcp"]}}});
    Ok(format!("{config:#}"))
}

/// The device the engine uses when it may ("NVIDIA GeForce RTX 5080 (Vulkan)"), read once: the
/// first call opens the device. The engine has one device per process (the adapter wgpu ranks
/// highest), so there is no list to choose a "Preferred GPU" from as `CudaProgram.GetDevices` gives.
fn default_device() -> Option<&'static str> {
    static DEVICE: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
    DEVICE.get_or_init(doublefish_core::gpu::device_description).as_deref()
}

/// `InitializeImageProcessing`: the label and the tooltip of the automatic choice.
fn automatic_image_processing(device: Option<&str>) -> (&'static str, String) {
    match device {
        None => ("Automatic (CPU)", "Uses the CPU when a supported GPU is unavailable.".to_owned()),
        Some(device) => ("Automatic (prefer GPU)", format!("Uses a supported GPU when possible. System default: {device}.")),
    }
}

fn image_processing_menu(ui: &mut egui::Ui, state: &mut AppState) {
    let cpu_only = state.preferences.cpu_image_processing;
    let (label, tooltip) = automatic_image_processing(default_device());
    if ui.radio(!cpu_only, label).on_hover_text(tooltip).clicked() && cpu_only {
        ui.close();
        set_image_processor(state, false);
    }
    if ui.radio(cpu_only, "CPU only").clicked() && !cpu_only {
        ui.close();
        set_image_processor(state, true);
    }
}

/// `ChangeImageProcessor`.
fn set_image_processor(state: &mut AppState, cpu_only: bool) {
    state.preferences.cpu_image_processing = cpu_only;
    state.set_status(if cpu_only { "Using CPU image processing" } else { "Using automatic image processing" });
    state.save_preferences();
    state.schedule_preview();
}

fn ffmpeg_menu(ui: &mut egui::Ui, state: &mut AppState) {
    // `UpdateFFmpegChoices`.
    let tools = ffmpeg_installation::try_locate();
    let custom = tools.as_ref().is_some_and(|tools| tools.source == FFmpegSource::ExplicitDirectory);
    if !custom {
        ffmpeg_installation::set_explicit_directory(None);
    }
    let mut response = ui.radio(!custom, "Automatic");
    if let Some(folder) = tools.as_ref().filter(|_| !custom).and_then(|tools| parent_folder(&tools.ffmpeg_path)) {
        response = response.on_hover_text(folder);
    }
    if response.clicked() {
        ui.close();
        set_ffmpeg_folder(state, None);
    }
    let mut response = ui.radio(custom, "Choose folder…");
    if let Some(folder) = ffmpeg_installation::explicit_directory() {
        response = response.on_hover_text(folder);
    }
    if response.clicked() {
        ui.close();
        if let Err(message) = choose_ffmpeg_folder(state) {
            state.set_status(message);
        }
    }
    crate::ffmpeg_setup::menu(ui, state, tools.as_ref());
}

pub fn choose_ffmpeg_folder(state: &mut AppState) -> Result<bool, String> {
    let (ffmpeg, ffprobe) = if cfg!(windows) { ("ffmpeg.exe", "ffprobe.exe") } else { ("ffmpeg", "ffprobe") };
    let mut dialog = rfd::FileDialog::new().set_title(format!("Choose the folder containing {ffmpeg} and {ffprobe}"));
    if let Some(folder) = ffmpeg_installation::explicit_directory() {
        dialog = dialog.set_directory(folder);
    }
    let Some(folder) = dialog.pick_folder() else { return Ok(false) };
    if !ffmpeg_installation::contains_tools(&folder) {
        return Err(format!("Choose a folder containing both {ffmpeg} and {ffprobe} executables."));
    }
    set_ffmpeg_folder(state, Some(folder.to_string_lossy().into_owned()));
    Ok(true)
}

/// `SetFFmpegFolder`.
fn set_ffmpeg_folder(state: &mut AppState, folder: Option<String>) {
    ffmpeg_installation::set_explicit_directory(folder.as_deref());
    match ffmpeg_installation::try_locate() {
        None => state.set_status(if cfg!(windows) {
            "FFmpeg could not be found. Choose the folder containing ffmpeg.exe and ffprobe.exe."
        } else {
            "FFmpeg could not be found. Choose the folder containing ffmpeg and ffprobe."
        }),
        Some(tools) => {
            if tools.source != FFmpegSource::ExplicitDirectory {
                ffmpeg_installation::set_explicit_directory(None);
            }
            state.set_status(format!("Using FFmpeg from {}", parent_folder(&tools.ffmpeg_path).unwrap_or_default()));
            state.ffmpeg_changed();
        }
    }
    state.save_preferences();
}

/// `InitializeRawColour`: applies the saved RAW colour source at start.
pub fn initialize_raw_colour(state: &mut AppState) {
    // Both legacy built-in choices now use the shipped DoubleFish model.
    let prefer_model = matches!(state.preferences.raw_color_table_source, 1 | 2);
    raw_color_tables::set_explicit_directory(state.preferences.verified_tables_directory.as_deref());
    if raw_color_tables::explicit_directory().is_some() && raw_color_tables::inspect(None).verified == 0 {
        raw_color_tables::set_explicit_directory(None);
    }
    apply_raw_colour_source(prefer_model);
}

/// `UpdateRawColourSource`. Returns whether external tables are in use.
fn apply_raw_colour_source(prefer_model: bool) -> bool {
    let available = raw_color_tables::inspect(None).verified > 0;
    let external = available && !prefer_model;
    raw_color_tables::set_source(if external { RawColorTableSource::VerifiedTables } else { RawColorTableSource::ColourModel });
    external
}

fn raw_colour_menu(ui: &mut egui::Ui, state: &mut AppState) {
    let available = raw_color_tables::inspect(None).verified > 0;
    let prefer_model = matches!(state.preferences.raw_color_table_source, 1 | 2);
    let external = available && !prefer_model;
    if available && ui.radio(external, "External tables").clicked() {
        ui.close();
        set_raw_colour_source(state, false, raw_color_tables::explicit_directory());
    }
    if ui.radio(!external, "DoubleFish model").clicked() {
        ui.close();
        set_raw_colour_source(state, true, raw_color_tables::explicit_directory());
    }
    ui.separator();
    if ui.button("Choose external tables…").clicked() {
        ui.close();
        let mut dialog = rfd::FileDialog::new().set_title("Choose the folder containing the external colour tables");
        if let Some(folder) = raw_color_tables::inspect(None).directory.filter(|folder| std::path::Path::new(folder).is_dir()) {
            dialog = dialog.set_directory(folder);
        }
        if let Some(folder) = dialog.pick_folder() {
            let folder = folder.to_string_lossy().into_owned();
            if raw_color_tables::inspect(Some(&folder)).verified == 0 {
                state.set_status("No compatible colour tables found. Choose the folder containing the original table files.");
            } else {
                set_raw_colour_source(state, false, Some(folder));
            }
        }
    }
    let detected = raw_color_tables::explicit_directory().is_some()
        && raw_color_tables::installed_directory().is_some_and(|installed| raw_color_tables::inspect(Some(&installed)).verified > 0);
    if detected && ui.button("Use detected tables").clicked() {
        ui.close();
        set_raw_colour_source(state, false, None);
    }
}

/// `SetRawColourSource`.
fn set_raw_colour_source(state: &mut AppState, prefer_model: bool, folder: Option<String>) {
    raw_color_tables::set_explicit_directory(folder.as_deref());
    let external = apply_raw_colour_source(prefer_model);
    state.preferences.raw_color_table_source =
        if prefer_model { RawColorTableSource::ColourModel as i32 } else { RawColorTableSource::VerifiedTables as i32 };
    state.preferences.verified_tables_directory = raw_color_tables::explicit_directory();
    state.set_status(if external {
        "Using external tables for RAW colour, with the DoubleFish model for other profiles."
    } else {
        "Using the DoubleFish model for RAW colour."
    });
    state.save_preferences();
    crate::corrections::refresh_raw_stabilization_source(state);
    state.schedule_preview();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_automatic_choice_names_the_device_or_the_processor() {
        assert_eq!(
            automatic_image_processing(None),
            ("Automatic (CPU)", "Uses the CPU when a supported GPU is unavailable.".to_owned())
        );
        assert_eq!(
            automatic_image_processing(Some("NVIDIA GeForce RTX 5080 (Vulkan)")),
            (
                "Automatic (prefer GPU)",
                "Uses a supported GPU when possible. System default: NVIDIA GeForce RTX 5080 (Vulkan).".to_owned()
            )
        );
    }
}
