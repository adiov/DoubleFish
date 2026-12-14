//! Stereo checks share the alignment row. Only an explicit Review opens the
//! findings and timeline markers. Eye matching is independent of the LUT.

use eframe::egui::{self, pos2, vec2, Align, Button, Color32, Id, Key, Layout, Rect, RichText, ScrollArea, Ui};

use crate::app::{AppState, EditorTab};
use crate::session::format_trim_clock;
use crate::stereo;
use crate::ui::{button_label_width, MUTED};

const AMBER: Color32 = Color32::from_rgb(255, 206, 126);
pub const MARKER_HEIGHT: f32 = 18.0;

fn note(ui: &mut Ui, message: impl Into<String>) {
    ui.add(egui::Label::new(RichText::new(message.into()).color(MUTED)).wrap());
}

fn coverage(report: &stereo::ReviewReport) -> String {
    let total = report.samples;
    let inconclusive = report.inconclusive;
    if total == 0 {
        "No frames could be checked.".to_owned()
    } else if inconclusive >= total {
        "Some checks were inconclusive for every sample.".to_owned()
    } else if inconclusive > 0 {
        format!("Some checks were inconclusive for {inconclusive} of {total} samples.")
    } else if total == 1 {
        "1 frame sampled.".to_owned()
    } else {
        format!("{total} frames sampled.")
    }
}

fn moment_label(moment: &stereo::ReviewMoment) -> String {
    match moment.findings.as_slice() {
        [finding] => finding.issue.label().to_owned(),
        findings => format!("{} findings", findings.len()),
    }
}

fn clock(seconds: f64) -> String {
    let text = format_trim_clock(seconds);
    text.strip_prefix("00:").unwrap_or(&text).to_owned()
}

fn scan_label(ui: &Ui, width: f32, scanning: Option<u8>, count: Option<usize>) -> String {
    if let Some(percent) = scanning {
        return format!("Cancel · {percent}%");
    }
    let Some(n) = count else { return "Check comfort".to_owned() };
    if n == 0 {
        return "Check again".to_owned();
    }
    let full = format!("Review {n} moment{}", if n == 1 { "" } else { "s" });
    if button_label_width(ui, &full) + 2.0 * ui.spacing().button_padding.x + 2.0 <= width {
        full
    } else {
        format!("Review {n}")
    }
}

pub fn alignment_actions(ui: &mut Ui, state: &mut AppState, can_align: bool) -> bool {
    let align = |ui: &mut Ui| {
        ui.add_enabled(can_align, Button::new("Analyze alignment"))
            .on_hover_text("Find corresponding details in both eyes of the clip")
            .clicked()
    };
    if !stereo::can_scan(state) {
        return align(ui);
    }
    let progress = state.stereo.scanning;
    let count = state.stereo.report.as_ref().map(|report| report.moments.len());
    let results = count.is_some_and(|n| n > 0);
    let (analyze, clicked) = ui.horizontal(|ui| {
        let analyze = align(ui);
        // Keep the row stable even for three-digit counts in the narrowest editor.
        ui.spacing_mut().button_padding.x = 6.0;
        let width = ui.available_width().min(152.0);
        let label = scan_label(ui, width, progress, count);
        let (label, hint) = if progress.is_some() {
            (RichText::new(label), "Cancel the stereo comfort check")
        } else if results {
            (RichText::new(label).color(AMBER), "Review flagged moments on the timeline")
        } else {
            (RichText::new(label), "Sample the full clip for alignment, depth and motion changes. This does not change your edits.")
        };
        let response = ui.add_sized([width, ui.spacing().interact_size.y], Button::new(label));
        (analyze, response.on_hover_text(hint).clicked())
    }).inner;
    if clicked {
        if progress.is_some() {
            stereo::cancel_scan(state);
        } else if results {
            jump(ui, state, 0, true);
        } else {
            stereo::start_scan(state);
        }
    }
    if !state.stereo.scan_message.is_empty() {
        note(ui, &state.stereo.scan_message);
    } else if let Some(report) = &state.stereo.report {
        if report.moments.is_empty() && state.stereo.scanning.is_none() {
            let summary = coverage(report);
            if report.inconclusive == 0 && report.samples > 0 {
                note(ui, format!("No moments flagged. {summary}"));
            } else {
                note(ui, summary);
            }
        }
    }
    analyze
}

pub fn reviewing(state: &AppState) -> bool {
    state.tab == EditorTab::Correction && state.stereo.reviewing.is_some() && state.stereo.report.is_some()
}

fn jump(ui: &Ui, state: &mut AppState, index: usize, reveal_row: bool) {
    let Some(moment) = state.stereo.report.as_ref().and_then(|report| report.moments.get(index)) else { return };
    let Some(session) = &mut state.session else { return };
    session.timeline = moment.seconds.clamp(0.0, session.timeline_maximum());
    state.stereo.reviewing = Some(index);
    if reveal_row {
        ui.data_mut(|data| data.insert_temp(Id::unique("reveal_comfort_row"), index));
    }
    state.render_preview_now();
}

pub fn review(ui: &mut Ui, state: &mut AppState) {
    let Some(report) = &state.stereo.report else { return };
    let Some(selected) = state.stereo.reviewing else { return };
    let done = ui.horizontal(|ui| {
        ui.label(RichText::new("Stereo comfort").size(16.0).strong());
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| ui.button("Done").clicked()).inner
    }).inner;
    if done || ui.input(|input| input.key_pressed(Key::Escape)) {
        state.stereo.reviewing = None;
        return;
    }
    note(ui, format!("Full clip · {}", coverage(report)));
    if state.view.show_source {
        note(ui, "Select Projected to see the corrected views.");
    }
    if let Some(moment) = report.moments.get(selected) {
        ui.separator();
        // Keep the list reachable in a short window, including on frames with several issues.
        let limit = (ui.available_height() * 0.45).max(64.0);
        ScrollArea::vertical().id_salt(("comfort_details", selected)).max_height(limit).show(ui, |ui| {
            for finding in &moment.findings {
                let mut title = finding.issue.label().to_owned();
                if finding.end_seconds > moment.seconds {
                    title.push_str(&format!(" · {} – {}", clock(moment.seconds), clock(finding.end_seconds)));
                }
                ui.add(egui::Label::new(RichText::new(title).strong()).wrap());
                ui.add(egui::Label::new(finding.issue.description()).wrap());
            }
        });
    }
    ui.separator();
    let height = ui.spacing().interact_size.y;
    let mut list = ScrollArea::vertical().id_salt("comfort_moments");
    if let Some(row) = ui.data_mut(|data| data.remove_temp::<usize>(Id::unique("reveal_comfort_row"))) {
        let offset = row as f32 * (height + ui.spacing().item_spacing.y);
        list = list.vertical_scroll_offset((offset - (ui.available_height() - height) * 0.5).max(0.0));
    }
    let mut seek = None;
    list.show_rows(ui, height, report.moments.len(), |ui, rows| {
        for i in rows {
            let moment = &report.moments[i];
            let stamp = RichText::new(clock(moment.seconds)).monospace().color(AMBER);
            let row = Button::new(moment_label(moment)).left_text(stamp).selected(i == selected).truncate();
            let response = ui.add_sized([ui.available_width(), height], row);
            if response.clicked() {
                seek = Some(i);
            }
            response.on_hover_ui(|ui| {
                for finding in &moment.findings {
                    ui.label(finding.issue.description());
                }
            });
        }
    });
    if let Some(index) = seek {
        jump(ui, state, index, false);
    }
}

/// A separate hit area above the slider keeps scrubbing and the trim track untouched.
pub fn timeline_markers(ui: &mut Ui, state: &mut AppState, slider: Rect, maximum: f64) {
    if !reviewing(state) || maximum <= 0.0 {
        return;
    }
    let Some(report) = &state.stereo.report else { return };
    let band = Rect::from_min_size(slider.left_top() - vec2(0.0, MARKER_HEIGHT), vec2(slider.width(), MARKER_HEIGHT));
    let response = ui.interact(band, ui.scope_id().with("comfort_markers"), egui::Sense::click());
    let pointer = response.interact_pointer_pos().or_else(|| response.hover_pos());
    // egui's round slider handle stops one radius short of each edge.
    let rail = slider.x_range().shrink(slider.height() / 2.5);
    let x = |seconds: f64| egui::lerp(rail, (seconds / maximum).clamp(0.0, 1.0) as f32);
    let nearest = pointer.and_then(|pos| {
        report.moments.iter().enumerate()
            .map(|(i, m)| (i, (x(m.seconds) - pos.x).abs()))
            .filter(|(_, dx)| *dx <= 9.0)
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .map(|(i, _)| i)
    });
    let mut last = f32::NEG_INFINITY;
    for (i, moment) in report.moments.iter().enumerate() {
        let at = x(moment.seconds);
        let selected = Some(i) == state.stereo.reviewing || Some(i) == nearest;
        if at - last < 8.0 && !selected {
            continue;
        }
        last = at;
        let w = if selected { 6.0 } else { 4.0 };
        let y = band.center().y;
        let points = vec![pos2(at - w, y - w * 0.65), pos2(at + w, y - w * 0.65), pos2(at, y + w * 0.9)];
        ui.painter().add(egui::Shape::convex_polygon(points, AMBER, egui::Stroke::NONE));
    }
    if let Some(index) = nearest {
        let moment = &report.moments[index];
        let text = format!("{} · {}", clock(moment.seconds), moment_label(moment));
        if response.on_hover_cursor(egui::CursorIcon::PointingHand).on_hover_text(text).clicked() {
            jump(ui, state, index, true);
        }
    }
}

fn identity_match(state: &AppState) -> bool {
    state.session.as_ref().and_then(|s| s.eye_match).is_some_and(|m| m.gains() == [1.0; 3])
}

pub fn export_summary(state: &AppState) -> &'static str {
    if state.stereo.matching {
        " · Matching eye colours…"
    } else if !stereo::match_enabled(state) {
        ""
    } else if identity_match(state) {
        " · Eye colours already match"
    } else {
        " · Eye colours matched"
    }
}

pub fn eye_colour(ui: &mut Ui, state: &mut AppState) {
    if !stereo::can_match(state) {
        return;
    }
    ui.add_space(8.0);
    ui.separator();
    let mut enabled = stereo::match_enabled(state) || state.stereo.matching;
    if ui.checkbox(&mut enabled, "Match eye colours").changed() {
        stereo::set_match(state, enabled);
    }
    let matched = stereo::match_enabled(state);
    let unchanged = identity_match(state);
    let mut compare = false;
    ui.indent("eye_match", |ui| {
        if state.stereo.matching {
            note(ui, "Matching eye colours… Uncheck to cancel.");
        } else if !state.stereo.match_message.is_empty() {
            note(ui, &state.stereo.match_message);
        } else if !matched {
            note(ui, "Match the right eye to the left in projected preview and export.");
        } else if unchanged {
            note(ui, "Eye colours already match. No adjustment needed.");
        } else if state.view.show_source {
            note(ui, "Matched for export. Select Projected to compare.");
        } else {
            note(ui, "Right eye matched to left in preview and export.");
        }
        if matched && !unchanged && !state.view.show_source && !state.stereo.matching {
            let hold = ui.button("Hold to compare").on_hover_text("Hold to preview without eye matching. Export is unchanged.");
            let pointer = hold.is_pointer_button_down_on();
            let focused = hold.has_focus();
            compare = ui.input(|i| i.focused && ((pointer && i.pointer.primary_down())
                || (focused && (i.key_down(Key::Space) || i.key_down(Key::Enter)))));
        }
    });
    if compare != state.view.bypass_eye_match {
        stereo::set_compare(state, compare);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::raw_development::tests::state_with_clip;
    use doublefish_core::api::VideoOutputLayout;
    use doublefish_core::corrections::stereo_comfort::{ComfortIssue, ComfortMoment, ComfortReport};

    fn example(count: usize) -> stereo::ReviewReport {
        let moments = (0..count).map(|i| ComfortMoment {
            seconds: i as f64, end_seconds: i as f64, issue: ComfortIssue::VerticalOffset,
        }).collect();
        ComfortReport { samples: 1000, inconclusive: 0, moments }.into()
    }

    #[test]
    fn simultaneous_findings_share_a_single_marker_and_keep_their_own_ranges() {
        let offset = ComfortMoment { seconds: 1.0, end_seconds: 3.0, issue: ComfortIssue::VerticalOffset };
        let depth = ComfortMoment { seconds: 1.0, end_seconds: 1.0, issue: ComfortIssue::LargeDisparity };
        let turn = ComfortMoment { seconds: 2.0, end_seconds: 2.5, issue: ComfortIssue::RapidMotion };
        let report = stereo::ReviewReport::from(ComfortReport {
            samples: 7, inconclusive: 1, moments: vec![offset, depth, turn],
        });
        assert_eq!(report.moments.len(), 2);
        assert_eq!(report.moments[0].findings, [offset, depth]);
        assert_eq!(moment_label(&report.moments[0]), "2 findings");
        assert_eq!(moment_label(&report.moments[1]), turn.issue.label());
    }

    #[test]
    fn scan_progress_and_results_stay_on_the_alignment_row_in_a_narrow_editor() {
        let mut state = state_with_clip(false, Default::default());
        assert!(stereo::can_scan(&state));
        let ctx = egui::Context::default();
        crate::ui::apply_style(&ctx);
        ctx.run_ui(Default::default(), |ui| {
            // Minimum panel width, less margins and space for the scrollbar.
            let width = 250.0;
            ui.set_width(width);
            for (progress, report) in [(None, None), (Some(100), None), (None, Some(example(1))), (None, Some(example(999)))] {
                state.stereo.scanning = progress;
                state.stereo.report = report;
                let row = ui.scope(|ui| alignment_actions(ui, &mut state, true)).response.rect;
                assert!(row.width() <= width + 1.0 && row.height() <= ui.spacing().interact_size.y + 1.0, "{row:?}");
            }
        }).drop_without_applying_deltas();
    }

    #[test]
    fn viewing_and_dismissing_findings_leaves_the_report_and_trim_intact() {
        let mut state = state_with_clip(false, Default::default());
        state.stereo.report = Some(example(3));
        state.stereo.reviewing = Some(2);
        let session = state.session.as_mut().unwrap();
        session.trim_start = "0.5".into();
        // Keep this test independent of a real decoder.
        state.closing = true;
        let ctx = egui::Context::default();
        ctx.run_ui(Default::default(), |ui| {
            jump(ui, &mut state, 1, true);
            review(ui, &mut state);
            assert!(reviewing(&state));
            assert_eq!(state.stereo.reviewing, Some(1));
            assert_eq!(state.session.as_ref().unwrap().timeline, 1.0);
            state.tab = EditorTab::Colour;
            stereo::tick(&mut state);
            assert!(!reviewing(&state));
            assert_eq!(state.stereo.reviewing, None);
            assert_eq!(state.stereo.report, Some(example(3)));
            assert_eq!(state.session.as_ref().unwrap().trim_start, "0.5");
        }).drop_without_applying_deltas();
    }

    #[test]
    fn mono_output_has_no_eye_matching_controls() {
        let mut state = state_with_clip(false, Default::default());
        let ctx = egui::Context::default();
        ctx.run_ui(Default::default(), |ui| {
            state.export.video_layout = VideoOutputLayout::Mono180;
            assert!(!stereo::can_scan(&state));
            let panel = ui.scope(|ui| eye_colour(ui, &mut state));
            assert_eq!(panel.response.rect.height(), 0.0);
            state.export.video_layout = VideoOutputLayout::Stereo180;
            let panel = ui.scope(|ui| eye_colour(ui, &mut state));
            assert!(panel.response.rect.height() > 0.0);
        }).drop_without_applying_deltas();
    }

    #[test]
    fn focus_loss_ends_comparison_and_keeps_the_match() {
        let mut state = state_with_clip(false, Default::default());
        let correction = doublefish_core::color::eye_match::EyeMatch::new([1.1, 1.0, 0.94]).unwrap();
        state.session.as_mut().unwrap().eye_match = Some(correction);
        state.tab = EditorTab::Colour;
        state.view.bypass_eye_match = true;
        state.closing = true;
        let input = egui::RawInput { focused: false, ..Default::default() };
        egui::Context::default().run_ui(input, |ui| eye_colour(ui, &mut state)).drop_without_applying_deltas();
        assert!(!state.view.bypass_eye_match);
        assert_eq!(state.session.as_ref().unwrap().eye_match, Some(correction));
        assert_eq!(export_summary(&state), " · Eye colours matched");
        state.session.as_mut().unwrap().eye_match = doublefish_core::color::eye_match::EyeMatch::new([1.0; 3]);
        assert_eq!(export_summary(&state), " · Eye colours already match");
    }
}
