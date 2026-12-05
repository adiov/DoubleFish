//! `--smoke <clip> <outdir>`: the app's own open, preview and export paths without a window.
//! Opens the clip, renders one preview frame to `preview.png`, exports the first five frames
//! through the export queue, and exits 0 when all of that worked.

use std::time::{Duration, Instant};

use crate::app::AppState;
use crate::preferences::AppPreferences;
use crate::preview;

fn wait_for(state: &mut AppState, what: &str, timeout: Duration, done: impl Fn(&AppState) -> bool) -> Result<(), String> {
    let started = Instant::now();
    loop {
        state.handle_events();
        state.tick();
        if done(state) {
            return Ok(());
        }
        if started.elapsed() > timeout {
            return Err(format!("Timed out while {what}. Status: {}", state.status));
        }
        std::thread::sleep(Duration::from_millis(10));
    }
}

pub fn run(clip_path: &str, out_dir: &str) -> Result<(), String> {
    let clip_path = std::path::absolute(clip_path).map_err(|error| error.to_string())?.to_string_lossy().into_owned();
    std::fs::create_dir_all(out_dir).map_err(|error| format!("Could not create {out_dir}: {error}"))?;
    let out_dir = std::path::absolute(out_dir).map_err(|error| error.to_string())?.to_string_lossy().into_owned();

    // Default preferences: the run does not depend on, or change, the user's settings.
    let mut state = AppState::new(None, AppPreferences::default());

    // 1. Open and probe.
    state.load_clip(&clip_path);
    wait_for(&mut state, "opening the clip", Duration::from_secs(120), |state| !state.is_opening())?;
    let session = state.session.as_ref().ok_or_else(|| format!("The clip did not open: {}", state.status))?;
    println!("opened: {}", state.clip_details);
    println!(
        "calibration: {} ({} choices; selected \"{}\")",
        session.clip.metadata.iter().find(|(label, _)| label == "Available calibration").map_or("?", |(_, value)| value.as_str()),
        session.clip.choices.len(),
        session.selected_choice().map_or("none", |choice| choice.label())
    );
    if !state.clip_usable() {
        return Err(format!("The clip cannot be previewed: {}", state.preview_hint.clone().unwrap_or_default()));
    }

    // 2. One preview frame, through the window's preview job.
    wait_for(&mut state, "rendering the preview", Duration::from_secs(300), |state| {
        state.status == "Preview ready" || state.preview_hint.as_deref() == Some("No preview available")
    })?;
    let picture = state.picture.as_deref().map(preview::Picture::from_display).ok_or_else(|| format!("No preview was rendered: {}", state.status))?;
    let preview_path = std::path::Path::new(&out_dir).join("preview.png");
    std::fs::write(&preview_path, preview::encode_png(&picture)?).map_err(|error| error.to_string())?;
    println!("preview: {} × {} -> {}", picture.width, picture.height, preview_path.display());

    // 3. Export five frames (a photo exports as it is).
    let is_video = !state.session.as_ref().is_some_and(|session| session.clip.media.is_still_image);
    if let Some(session) = &mut state.session {
        if is_video {
            session.trim_end = crate::session::format_trim_seconds(5.0 * session.frame_seconds() + 1e-7);
        }
        if let Some((summary, range)) = session.trim_summary() {
            println!("trim: {} | {range}", summary.replace('\n', " | "));
        }
    }
    state.export.output_folder = out_dir.clone();
    state.export.output_name = "smoke_export".to_owned();
    let expected = state.export.read_output_path()?;
    let _ = std::fs::remove_file(&expected);
    state.queue_export();
    while state.pending_export.is_some() {
        let question = state.pending_export.as_ref().map(|pending| pending.questions[0].title.clone()).unwrap_or_default();
        println!("confirming: {question}");
        state.answer_export_question(true);
    }
    if let Some(notice) = &state.export_notice {
        if state.queue.jobs.is_empty() {
            return Err(format!("The export was not queued: {notice}"));
        }
    }
    let id = state.selected_job.ok_or("The export was not queued.")?;
    wait_for(&mut state, "exporting", Duration::from_secs(900), |state| !state.queue.is_busy())?;
    let job = state.queue.job(id).ok_or("The export job disappeared.")?;
    println!("export: {} · {:.0}% -> {}", job.status, job.percent, job.output_path);
    if !job.is_complete {
        return Err(format!("The export did not complete: {}\n{}", job.status, job.failure_details.clone().unwrap_or_default()));
    }
    let size = std::fs::metadata(&job.output_path).map_err(|error| format!("The export is missing: {error}"))?.len();
    if size == 0 {
        return Err("The export is empty.".to_owned());
    }
    println!("export size: {size} bytes");

    // 4. Close as the window does.
    if !state.close_requested() {
        return Err("The app did not close cleanly.".to_owned());
    }
    println!("smoke: ok");
    Ok(())
}
