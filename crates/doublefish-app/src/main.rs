//! Port of `src/DoubleFish.App`: the DoubleFish desktop app, on eframe/egui.
//!
//! The WPF window is reimplemented, not translated: an application state (`app`), models that
//! turn the fields into engine settings (`session`, `export_panel`), background jobs that
//! report through a channel (`jobs`, `preview`, `playback`, `export_queue`), and the egui
//! drawing code (`ui` and the `*_ui` modules).
//!
//! Command line:
//! - no arguments: the window.
//! - `--mcp`: serve desktop controls over stdio; open the window on the first tool call.
//! - `<paths…>` or `--open <path>`: the window with media opened.
//! - `--smoke <clip> <outdir>`: no window; open, preview to PNG, export five frames, exit 0.
//! - `--screenshot <png>`: save a picture of the window once it has settled, then close.
//! - `--exit-after <seconds>`: close the window after that time.
//! - `--tab correction|raw|colour|export`: the editor tab to show.
//! - `--actual-pixels`: the preview at its natural size ("Actual pixels"), for a check run.
//! - `--data-folder <dir>` (with any of the above and the `--smoke-…` runs): saved clip edits are
//!   read from and written to `<dir>/clip-edits-v1` instead of the user's data folder (or, in a
//!   check run, instead of being kept in memory only).

// A release build has no console window on Windows; the smoke run prints through the parent's.
#![cfg_attr(all(windows, not(debug_assertions)), windows_subsystem = "windows")]

mod alignment_inspector;
mod app;
mod audio;
mod audio_ui;
mod batch;
mod batch_ui;
mod clip;
mod clip_edits;
mod corrections;
mod corrections_ui;
mod desktop_mcp;
mod export_panel;
mod export_queue;
mod ffmpeg_setup;
mod field_values;
mod headset;
mod headset_audio;
mod headset_encoder;
mod installer;
mod jobs;
mod library;
mod library_ui;
mod lookaround;
mod menus;
mod platform;
mod playback;
mod portable_clip_edits;
mod portable_ui;
mod preferences;
mod preview;
mod raw_development;
mod raw_ui;
mod resolve_link;
mod saved_analysis;
mod session;
mod smoke;
mod stereo;
mod stereo_ui;
mod ui;
mod updates;

use eframe::egui;

static DATA_FOLDER: std::sync::OnceLock<std::path::PathBuf> = std::sync::OnceLock::new();

/// The folder of `--data-folder`, when the option was given.
pub fn data_folder_override() -> Option<&'static std::path::Path> {
    DATA_FOLDER.get().map(std::path::PathBuf::as_path)
}

fn main() {
    let mut arguments: Vec<String> = std::env::args().skip(1).collect();
    // The elevated helper accepts only its exact command, before any arguments
    // can be consumed by the ordinary window and test modes.
    if let Some(result) = installer::handle_command(&arguments) {
        if let Err(message) = result {
            eprintln!("DoubleFish: {message}");
            std::process::exit(1);
        }
        return;
    }
    let register_location = resolve_link::should_register(&arguments);
    if let Some(index) = arguments.iter().position(|argument| argument == "--data-folder") {
        if index + 1 < arguments.len() {
            let folder = arguments.remove(index + 1);
            let _ = DATA_FOLDER.set(std::path::absolute(&folder).unwrap_or_else(|_| folder.into()));
        }
        arguments.remove(index);
    }
    if arguments.first().map(String::as_str) == Some("--smoke") {
        let (Some(clip), Some(out_dir)) = (arguments.get(1), arguments.get(2)) else {
            eprintln!("Usage: doublefish-app --smoke <clip> <outdir>");
            std::process::exit(2);
        };
        match smoke::run(clip, out_dir) {
            Ok(()) => std::process::exit(0),
            Err(message) => {
                eprintln!("smoke: FAILED: {message}");
                std::process::exit(1);
            }
        }
    }

    // `--smoke-batch <folder> <outdir>`, `--smoke-audio <clip>` and `--smoke-playback <clip> [options]`:
    // see batch.rs, audio.rs and playback.rs.
    let check = match (arguments.first().map(String::as_str), arguments.get(1), arguments.get(2)) {
        (Some("--smoke-batch"), Some(folder), Some(out_dir)) => Some(("smoke-batch", batch::smoke(folder, out_dir))),
        (Some("--smoke-audio"), Some(clip), _) => Some(("smoke-audio", audio::smoke(clip))),
        _ => None,
    };
    if let Some((name, result)) = check {
        if let Err(message) = &result {
            eprintln!("{name}: FAILED: {message}");
        }
        std::process::exit(i32::from(result.is_err()));
    }

    if arguments.first().map(String::as_str) == Some("--smoke-playback") {
        match playback::smoke(&arguments[1..]) {
            Ok(()) => std::process::exit(0),
            Err(message) => {
                eprintln!("smoke-playback: FAILED: {message}");
                std::process::exit(1);
            }
        }
    }

    if arguments.first().map(String::as_str) == Some("--smoke-corrections") {
        let (Some(clip), Some(out_dir)) = (arguments.get(1), arguments.get(2)) else {
            eprintln!("Usage: doublefish-app --smoke-corrections <clip> <outdir> [second clip of the folder]");
            std::process::exit(2);
        };
        match corrections::smoke(clip, out_dir, arguments.get(3).map(String::as_str)) {
            Ok(()) => std::process::exit(0),
            Err(message) => {
                eprintln!("smoke-corrections: FAILED: {message}");
                std::process::exit(1);
            }
        }
    }

    let mcp_window = if arguments.first().is_some_and(|argument| argument == "--mcp") {
        if arguments.len() != 1 {
            eprintln!("Usage: doublefish-app --mcp [--data-folder <dir>]");
            std::process::exit(2);
        }
        arguments.clear();
        match desktop_mcp::wait_for_window() {
            Ok(Some(ready)) => Some(ready),
            Ok(None) => return,
            Err(error) => {
                eprintln!("DoubleFish MCP: {error}");
                std::process::exit(1);
            }
        }
    } else {
        None
    };

    let mut options = ui::WindowOptions::default();
    let mut persist = true;
    let mut index = 0;
    while index < arguments.len() {
        let value = arguments.get(index + 1).cloned();
        match arguments[index].as_str() {
            "--open" => {
                options.open.extend(value);
                index += 1;
            }
            "--screenshot" => {
                options.screenshot = value;
                // A check run leaves the user's preferences alone.
                persist = false;
                index += 1;
            }
            "--exit-after" => {
                options.exit_after = value.and_then(|text| text.parse().ok());
                persist = false;
                index += 1;
            }
            "--actual-pixels" => options.actual_pixels = true,
            "--tab" => {
                options.tab = match value.as_deref() {
                    Some("correction") => Some(app::EditorTab::Correction),
                    Some("raw") => Some(app::EditorTab::RawDevelopment),
                    Some("colour") => Some(app::EditorTab::Colour),
                    Some("export") => Some(app::EditorTab::Export),
                    _ => None,
                };
                index += 1;
            }
            path => options.open.push(path.to_owned()),
        }
        index += 1;
    }

    let icon = eframe::icon_data::from_png_bytes(include_bytes!("../../../docs/media/doublefish.png"))
        .expect("the bundled DoubleFish icon is a valid PNG");
    let native_options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("DoubleFish")
            .with_icon(icon)
            .with_inner_size([1460.0, 860.0])
            .with_min_inner_size([1060.0, 680.0])
            .with_drag_and_drop(true),
        ..Default::default()
    };
    let result = eframe::run_native(
        "DoubleFish",
        native_options,
        Box::new(move |creation| {
            let preferences = if persist { preferences::AppPreferences::load() } else { preferences::AppPreferences::default() };
            let mut state = app::AppState::new(Some(creation.egui_ctx.clone()), preferences);
            state.persist_preferences = persist;
            state.update_resolve_links = persist;
            if persist {
                state.clip_edits.use_data_folder();
                if register_location {
                    if let Err(message) = resolve_link::register_app() {
                        state.set_status(format!("Couldn’t register DoubleFish for Resolve. {message}"));
                    }
                }
                updates::check_on_launch(&state.jobs.emitter);
            }
            if let Some(folder) = data_folder_override() {
                state.clip_edits.use_folder(folder);
            }
            menus::initialize_raw_colour(&mut state);
            if persist && mcp_window.is_none() {
                state.ffmpeg_setup.prompt_if_missing();
            }
            if let Some(ready) = mcp_window {
                let _ = ready.send(state.jobs.emitter.clone());
            }
            Ok(Box::new(ui::DoubleFishApp::new(creation, state, options)))
        }),
    );
    if let Err(error) = result {
        eprintln!("DoubleFish: the window could not be opened: {error}");
        std::process::exit(1);
    }
}
