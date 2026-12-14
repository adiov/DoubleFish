//! Both tools sample the projected hemispheres off the UI thread. A comfort report
//! belongs to one geometry. The two eyes' relative colour is a per-recording edit.

use doublefish_core::api::{CinemaRawPreviewScale, ConversionSettings, RawDevelopmentSettings};
use doublefish_core::color::eye_match::{EyeMatch, EyeMatchEstimator};
use doublefish_core::corrections::stereo_comfort::{ComfortAnalyzer, ComfortMoment, ComfortReport};
use doublefish_core::ffmpeg::cinema_raw_playback::CinemaRawPlayback;
use doublefish_core::{CancellationToken, CancellationTokenSource};

use crate::app::{AppState, EditorTab};
use crate::jobs::AppEvent;
use crate::preview::{self, PreviewRequest};
use crate::session::{seek_time, ClipSession, ColourModel, PreviewView};

pub const MATCH_PENDING: &str = "Wait for eye colour matching to finish, or uncheck Match eye colours on the Colour tab.";

#[derive(Default)]
pub struct StereoState {
    pub scanning: Option<u8>,
    pub report: Option<ReviewReport>,
    pub reviewing: Option<usize>,
    pub scan_message: String,
    pub matching: bool,
    pub match_message: String,
    scan_job: Option<Job>,
    match_job: Option<Job>,
    geometry: Option<Box<ConversionSettings>>,
    match_source: Option<MatchSource>,
}

/// Group once when the scan completes. Every review row and marker has one
/// seek target, even when several independent checks flagged that frame.
#[derive(Debug, Default, PartialEq)]
pub struct ReviewReport {
    pub samples: usize,
    pub inconclusive: usize,
    pub moments: Vec<ReviewMoment>,
}

#[derive(Debug, PartialEq)]
pub struct ReviewMoment {
    pub seconds: f64,
    pub findings: Vec<ComfortMoment>,
}

impl From<ComfortReport> for ReviewReport {
    fn from(report: ComfortReport) -> Self {
        let mut moments: Vec<ReviewMoment> = Vec::new();
        for finding in report.moments {
            if let Some(last) = moments.last_mut().filter(|m| m.seconds == finding.seconds) {
                last.findings.push(finding);
            } else {
                moments.push(ReviewMoment { seconds: finding.seconds, findings: vec![finding] });
            }
        }
        Self { samples: report.samples, inconclusive: report.inconclusive, moments }
    }
}

struct Job {
    id: u64,
    cancel: CancellationTokenSource,
}

impl Drop for Job {
    fn drop(&mut self) {
        self.cancel.cancel();
    }
}

/// A gain is tied to the eye order and the developed colour, not the viewing
/// direction, trim, preview resolution, or a temporarily enabled display LUT.
struct MatchSource {
    swap: bool,
    raw: Option<RawDevelopmentSettings>,
}

impl MatchSource {
    fn new(session: &ClipSession) -> Self {
        Self { swap: session.swap_eyes, raw: session.raw_development.clone() }
    }

    fn still_applies(&self, session: &ClipSession) -> bool {
        self.swap == session.swap_eyes && self.raw == session.raw_development && !session.is_single_fisheye()
    }
}

pub enum StereoEvent {
    Progress(u64, u8),
    Scanned(u64, Result<ComfortReport, String>),
    Matched(u64, Result<Option<EyeMatch>, String>),
}

pub fn can_match(state: &AppState) -> bool {
    state.editor_enabled() && state.session.as_ref().is_some_and(|s| s.stereo_output(&state.export))
}

pub fn can_scan(state: &AppState) -> bool {
    can_match(state) && !state.export.video_layout.is_theater()
        && state.session.as_ref().is_some_and(|s| !s.media().is_still_image && s.timeline_maximum() > 0.0)
}

pub fn match_enabled(state: &AppState) -> bool {
    can_match(state) && state.session.as_ref().is_some_and(|s| s.eye_match.is_some())
}

pub fn leave_clip(state: &mut AppState) {
    state.stereo = StereoState::default();
    state.view.bypass_eye_match = false;
}

pub fn restored(state: &mut AppState) {
    state.stereo.match_source = state.session.as_ref().filter(|s| s.eye_match.is_some()).map(MatchSource::new);
}

pub fn tick(state: &mut AppState) {
    if state.stereo.matching && !can_match(state) {
        set_unmatched(state);
    }
    if state.stereo.scanning.is_some() && !can_scan(state) {
        cancel_scan(state);
    }
    if state.tab != EditorTab::Correction || !can_scan(state) {
        state.stereo.reviewing = None;
    }
    if state.view.bypass_eye_match && (state.tab != EditorTab::Colour || state.view.show_source || !match_enabled(state)) {
        set_compare(state, false);
    }
}

// Called for edits, not every frame of playback. The common path before the
// user asks for analysis allocates nothing.
pub fn edits_changed(state: &mut AppState) {
    let Some(s) = &state.session else { return };
    if state.stereo.match_source.as_ref().is_some_and(|key| !key.still_applies(s)) {
        set_unmatched(state);
        state.stereo.match_message = "Eye settings changed. Match again to update the colours.".into();
    }
    if let Some(previous) = &state.stereo.geometry {
        if analysis_settings(state).as_ref().ok() != Some(previous.as_ref()) {
            cancel_scan(state);
            state.stereo.scan_message = "Corrections changed. Check comfort again.".into();
        }
    }
}

fn analysis_settings(state: &AppState) -> Result<ConversionSettings, String> {
    let session = state.session.as_ref().ok_or("Open a clip first.")?;
    if let Some(message) = session.stabilization_pending {
        return Err(message.into());
    }
    // Measure the source without a display transform or a previous match. Neither
    // inspecting Original nor changing the preview scale must change a measurement.
    let view = PreviewView { bypass_eye_match: true, ..Default::default() };
    session.read_settings(false, &ColourModel::default(), &state.export, &view)
}

/// A bounded-memory pass over frame times. Cover both ends of a clip, and
/// never ask a still image or a short clip for the same frame repeatedly.
struct Samples {
    request: PreviewRequest,
    frame_seconds: f64,
    last_frame: i64,
    count: i64,
}

impl Samples {
    fn new(s: &ClipSession, settings: ConversionSettings, scan: bool) -> Self {
        let media = s.media().clone();
        let frame_seconds = s.frame_seconds();
        let mut last = (s.timeline_maximum() / frame_seconds + 1e-6).floor() as i64;
        if let Some(n) = media.reported_video_frame_count.filter(|n| *n > 0) {
            last = last.min(i64::from(n) - 1);
        }
        let count = if media.is_still_image {
            1
        } else if scan {
            // Sample at about 2 Hz. Quantise to source frames to make review seeks repeatable.
            ((last as f64 * frame_seconds * 2.0).ceil() as i64 + 1).min(last + 1)
        } else {
            (last + 1).min(7)
        };
        let settings = Box::new(settings);
        let width = 640;
        let time = doublefish_core::TimeSpan::ZERO;
        let request = if s.clip.is_cinema_raw {
            PreviewRequest::Raw {
                media, settings, time, width, show_source: false, native_fisheye: false, native_full: false,
                wants_native_quarter: false, theater: None, scale: CinemaRawPreviewScale::Quarter,
                optical_lens: s.raw_optical_lens().cloned().map(Box::new),
            }
        } else {
            PreviewRequest::Projected { media, settings, time, width }
        };
        Self { request, frame_seconds, last_frame: last, count }
    }

    fn time(&self, index: i64) -> f64 {
        let fraction = index as f64 / (self.count - 1).max(1) as f64;
        (fraction * self.last_frame as f64).round() * self.frame_seconds
    }

    fn run(
        mut self,
        token: &CancellationToken,
        mut collect: impl FnMut(f64, usize, usize, &[u8], u8) -> Result<(), String>,
    ) -> Result<(), String> {
        // Keep the CRX decoder, development tables and projection maps alive across seeks.
        let mut raw = match &self.request {
            PreviewRequest::Raw { media, settings, width, scale, optical_lens, .. } => Some(
                CinemaRawPlayback::open_at_scale(media, settings, *width, false, *scale, optical_lens.as_deref())
                    .map_err(|error| error.to_string())?,
            ),
            _ => None,
        };
        for i in 0..self.count {
            if token.is_cancellation_requested() {
                return Err("Analysis cancelled.".into());
            }
            let seconds = self.time(i);
            let percent = ((i + 1) * 100 / self.count) as u8;
            if let Some(decoder) = &mut raw {
                let (width, height) = (decoder.width() as usize, decoder.height() as usize);
                let rgb = decoder.render(seek_time(seconds), token).map_err(|error| error.to_string())?;
                collect(seconds, width, height, rgb, percent)?;
            } else if let PreviewRequest::Projected { time, .. } = &mut self.request {
                *time = seek_time(seconds);
                let p = preview::render(&self.request, token, None).map_err(|error| error.message)?;
                collect(seconds, p.width, p.height, &p.rgb, percent)?;
            }
        }
        Ok(())
    }
}

pub fn start_scan(state: &mut AppState) {
    if !can_scan(state) || state.stereo.scanning.is_some() {
        return;
    }
    cancel_scan(state);
    let settings = match analysis_settings(state) {
        Ok(value) => value,
        Err(message) => {
            state.stereo.scan_message = message;
            return;
        }
    };
    state.stereo.geometry = Some(Box::new(settings.clone()));
    let samples = Samples::new(state.session.as_ref().unwrap(), settings, true);
    let id = state.next_generation();
    let cancel = CancellationTokenSource::new();
    let token = cancel.token();
    state.stereo.scan_job = Some(Job { id, cancel });
    state.stereo.scanning = Some(0);
    let cpu_only = state.preferences.cpu_image_processing;
    state.jobs.emitter.spawn("stereo-comfort", move |emitter| {
        let _processor = doublefish_core::gpu::ProcessorScope::new(cpu_only);
        let mut analyzer = ComfortAnalyzer::default();
        let mut last = 0;
        let result = samples.run(&token, |seconds, width, height, rgb, percent| {
            analyzer.push_with_token(seconds, width, height, rgb, &token).map_err(|e| e.to_string())?;
            if percent != last {
                last = percent;
                emitter.emit(AppEvent::Stereo(StereoEvent::Progress(id, percent)));
            }
            Ok(())
        }).map(|()| analyzer.finish());
        emitter.emit(AppEvent::Stereo(StereoEvent::Scanned(id, result)));
    });
}

pub fn cancel_scan(state: &mut AppState) {
    state.stereo.scan_job = None;
    state.stereo.scanning = None;
    state.stereo.geometry = None;
    state.stereo.reviewing = None;
    state.stereo.report = None;
    state.stereo.scan_message.clear();
}

fn set_unmatched(state: &mut AppState) {
    state.stereo.match_job = None;
    state.stereo.matching = false;
    state.stereo.match_source = None;
    state.stereo.match_message.clear();
    state.view.bypass_eye_match = false;
    if let Some(session) = &mut state.session {
        session.eye_match = None;
    }
}

pub fn set_match(state: &mut AppState, enabled: bool) {
    state.export_notice = None;
    if !enabled {
        let redraw = match_enabled(state) && !state.view.show_source;
        set_unmatched(state);
        if redraw {
            state.render_preview_now();
        }
        return;
    }
    if !can_match(state) || match_enabled(state) || state.stereo.matching {
        return;
    }
    let settings = match analysis_settings(state) {
        Ok(value) => value,
        Err(message) => {
            state.stereo.match_message = message;
            return;
        }
    };
    let session = state.session.as_ref().unwrap();
    let samples = Samples::new(session, settings, false);
    state.stereo.match_source = Some(MatchSource::new(session));
    let id = state.next_generation();
    let cancel = CancellationTokenSource::new();
    let token = cancel.token();
    state.stereo.match_job = Some(Job { id, cancel });
    state.stereo.matching = true;
    state.stereo.match_message.clear();
    let cpu_only = state.preferences.cpu_image_processing;
    state.jobs.emitter.spawn("eye-colour", move |emitter| {
        let _processor = doublefish_core::gpu::ProcessorScope::new(cpu_only);
        let mut estimator = EyeMatchEstimator::default();
        let result = samples.run(&token, |_, width, height, rgb, _| {
            estimator.add_frame(rgb, width, height);
            Ok(())
        }).map(|()| estimator.finish());
        emitter.emit(AppEvent::Stereo(StereoEvent::Matched(id, result)));
    });
}

pub fn set_compare(state: &mut AppState, held: bool) {
    let bypass = held && match_enabled(state) && !state.view.show_source;
    if state.view.bypass_eye_match != bypass {
        state.view.bypass_eye_match = bypass;
        state.render_preview_now();
    }
}

pub fn handle_event(state: &mut AppState, event: StereoEvent) {
    let stereo = &mut state.stereo;
    match event {
        StereoEvent::Progress(id, percent) if stereo.scan_job.as_ref().is_some_and(|job| job.id == id) => {
            stereo.scanning = Some(percent);
        }
        StereoEvent::Scanned(id, result) if stereo.scan_job.as_ref().is_some_and(|job| job.id == id) => {
            stereo.scan_job = None;
            stereo.scanning = None;
            match result {
                Ok(report) => {
                    stereo.report = Some(report.into());
                    edits_changed(state);
                }
                Err(message) => {
                    stereo.geometry = None;
                    stereo.scan_message = message;
                }
            }
        }
        StereoEvent::Matched(id, result) if stereo.match_job.as_ref().is_some_and(|job| job.id == id) => {
            edits_changed(state);
            if !state.stereo.matching {
                return;
            }
            state.stereo.match_job = None;
            state.stereo.matching = false;
            state.export_notice = None;
            match result {
                Ok(Some(correction)) => {
                    if let Some(session) = &mut state.session {
                        session.eye_match = Some(correction);
                        if !state.view.show_source {
                            state.render_preview_now();
                        }
                    }
                }
                other => {
                    state.stereo.match_source = None;
                    state.stereo.match_message = other.err()
                        .unwrap_or_else(|| "Too few consistent details in both eyes. Colours unchanged.".into());
                }
            }
        }
        _ => {} // A cancelled or superseded worker can still have events in the channel.
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::raw_development::tests::state_with_clip;
    use doublefish_core::api::VideoOutputLayout;

    fn correction() -> EyeMatch {
        EyeMatch::new([1.05, 0.96, 1.02]).unwrap()
    }

    #[test]
    fn comparison_never_changes_the_queued_export_or_original() {
        let mut state = state_with_clip(false, Default::default());
        let s = state.session.as_mut().unwrap();
        s.eye_match = Some(correction());
        let read = |state: &AppState, export| {
            state.session.as_ref().unwrap().read_settings(export, &state.colour, &state.export, &state.view).unwrap().eye_match
        };
        assert_eq!(read(&state, false), Some(correction()));
        state.view.bypass_eye_match = true;
        assert_eq!(read(&state, false), None);
        assert_eq!(read(&state, true), Some(correction()));
        state.view.bypass_eye_match = false;
        state.view.show_source = true;
        assert_eq!(read(&state, false), None);
        assert_eq!(read(&state, true), Some(correction()));
        state.export.video_layout = VideoOutputLayout::Mono180;
        assert_eq!(read(&state, true), None);
        state.export.video_layout = VideoOutputLayout::Stereo360;
        assert_eq!(read(&state, true), Some(correction()));
        assert_eq!(analysis_settings(&state).unwrap().eye_match, None);
    }

    #[test]
    fn a_full_scan_keeps_the_trim_and_playhead_and_only_expires_on_relevant_edits() {
        let mut state = state_with_clip(false, Default::default());
        let s = state.session.as_mut().unwrap();
        s.trim_start = "1.5".into();
        s.trim_end = "3.5".into();
        s.timeline = 2.25;
        let settings = analysis_settings(&state).unwrap();
        let plan = Samples::new(state.session.as_ref().unwrap(), settings.clone(), true);
        assert_eq!(plan.count, 21);
        assert_eq!(plan.time(0), 0.0);
        assert!((plan.time(plan.count - 1) - 9.96).abs() < 1e-5);
        assert!((1..plan.count).all(|i| plan.time(i) > plan.time(i - 1)));
        assert_eq!(state.session.as_ref().unwrap().timeline, 2.25);
        state.stereo.geometry = Some(Box::new(settings));
        state.stereo.report = Some(Default::default());
        state.stereo.reviewing = Some(0);
        state.session.as_mut().unwrap().eye_match = Some(correction());
        restored(&mut state);
        state.view.show_source = true;
        state.clear_trim();
        edits_changed(&mut state);
        assert!(state.stereo.report.is_some());
        let s = state.session.as_mut().unwrap();
        s.horizon[0].set_angle(6.0, false);
        edits_changed(&mut state);
        assert!(state.stereo.report.is_none());
        assert!(state.stereo.reviewing.is_none());
        assert!(match_enabled(&state));
        let s = state.session.as_mut().unwrap();
        s.swap_eyes = !s.swap_eyes;
        edits_changed(&mut state);
        assert!(!match_enabled(&state));
    }

    #[test]
    fn late_results_after_cancel_or_clip_change_do_not_reach_the_editor() {
        let mut state = state_with_clip(false, Default::default());
        let scan = CancellationTokenSource::new();
        let colour = CancellationTokenSource::new();
        state.stereo.scan_job = Some(Job { id: 8, cancel: scan.clone() });
        state.stereo.match_job = Some(Job { id: 9, cancel: colour.clone() });
        state.stereo.matching = true;
        state.queue_export();
        assert_eq!(state.export_notice.as_deref(), Some(MATCH_PENDING));
        cancel_scan(&mut state);
        assert!(scan.is_cancellation_requested());
        assert!(!colour.is_cancellation_requested());
        leave_clip(&mut state);
        assert!(colour.is_cancellation_requested());
        handle_event(&mut state, StereoEvent::Progress(8, 99));
        handle_event(&mut state, StereoEvent::Scanned(8, Ok(Default::default())));
        handle_event(&mut state, StereoEvent::Matched(9, Ok(Some(correction()))));
        assert!(state.stereo.report.is_none());
        assert!(state.stereo.scanning.is_none());
        assert!(!match_enabled(&state));
        assert!(!state.stereo.matching);
    }

    #[test]
    fn insufficient_evidence_leaves_eye_colours_unchanged() {
        let mut state = state_with_clip(false, Default::default());
        state.stereo.match_job = Some(Job { id: 1, cancel: CancellationTokenSource::new() });
        state.stereo.matching = true;
        handle_event(&mut state, StereoEvent::Matched(1, Ok(None)));
        assert!(!match_enabled(&state));
        assert!(!state.stereo.matching);
        assert!(state.stereo.match_message.contains("unchanged"));
    }

    #[test]
    fn a_mismatched_movie_can_be_scanned_matched_compared_and_restored() {
        use std::time::{Duration, Instant};
        use doublefish_core::corrections::stereo_comfort::ComfortIssue;

        fn wait(state: &mut AppState, done: impl Fn(&AppState) -> bool) {
            let start = Instant::now();
            while !done(state) {
                state.handle_events();
                state.tick();
                assert!(start.elapsed() < Duration::from_secs(90), "{}", state.status);
                std::thread::sleep(Duration::from_millis(10));
            }
        }

        let Some(tools) = doublefish_core::ffmpeg::ffmpeg_installation::try_locate() else {
            println!("Skipped stereo workflow. FFmpeg unavailable.");
            return;
        };
        let folder = crate::clip_edits::tests::test_folder("stereo-workflow");
        let path = folder.join("mismatch.mp4");
        // Same texture, with a vertical offset and a brightness difference on one lens.
        let chart = concat!(
            "testsrc2=size=480x480:rate=10,format=yuv444p,eq=contrast=0.60,",
            "noise=alls=55:allf=u:all_seed=47,hue=s=0,scale=960:960,split=2[a][b];",
            "[a]lutyuv=y=val*0.83+2.7,crop=960:942:0:18,pad=960:960:0:0[c];[c][b]hstack"
        );
        assert!(std::process::Command::new(tools.ffmpeg_path)
            .args(["-v", "error", "-f", "lavfi", "-i", chart, "-t", "1", "-c:v", "mpeg4", "-q:v", "2"])
            .arg(&path).status().unwrap().success());
        let clip = crate::clip::open(path.to_str().unwrap(), None, &CancellationToken::none()).unwrap();
        let mut state = AppState::new(None, Default::default());
        state.export.set_clip(&clip.media, None);
        state.session = Some(ClipSession::new(clip, &mut state.export));
        state.tab = EditorTab::Colour;
        state.render_preview_now();
        wait(&mut state, AppState::preview_ready);
        let before = state.picture.clone().unwrap();
        start_scan(&mut state);
        set_match(&mut state, true);
        assert!(state.stereo.scanning.is_some() && state.stereo.matching);
        wait(&mut state, |s| s.stereo.scanning.is_none() && !s.stereo.matching && s.preview_ready());
        let report = state.stereo.report.as_ref().expect("comfort report");
        assert!(report.moments.iter().flat_map(|m| &m.findings).any(|f| f.issue == ComfortIssue::VerticalOffset), "{report:?}");
        assert!(match_enabled(&state), "{}", state.stereo.match_message);
        let matched = state.picture.clone().unwrap();
        assert!(before.pixels != matched.pixels);
        for (old, new) in before.pixels.chunks_exact(before.width()).zip(matched.pixels.chunks_exact(matched.width())) {
            assert!(old[..before.width() / 2] == new[..matched.width() / 2]);
        }
        for (held, expected) in [(true, &before), (false, &matched)] {
            set_compare(&mut state, held);
            wait(&mut state, AppState::preview_ready);
            assert!(state.picture.as_ref().unwrap().pixels == expected.pixels);
        }
        set_match(&mut state, false);
        wait(&mut state, AppState::preview_ready);
        assert!(state.picture.as_ref().unwrap().pixels == before.pixels);
        assert!(state.stereo.report.is_some());
        drop(state);
        let _ = std::fs::remove_dir_all(&folder);
    }

    #[test]
    fn stereo_analysis_samples_real_camera_media_when_available() {
        if doublefish_core::ffmpeg::ffmpeg_installation::try_locate().is_none() {
            println!("Skipped stereo analysis sample. FFmpeg unavailable.");
            return;
        }
        for key in ["DOUBLEFISH_TEST_R5C_CLIP", "DOUBLEFISH_TEST_R5C_MP4_CLIP", "DOUBLEFISH_TEST_STEREO_JPEG"] {
            let Ok(path) = std::env::var(key) else {
                println!("Skipped stereo analysis sample. Set {key}.");
                continue;
            };
            let token = CancellationToken::none();
            let clip = crate::clip::open(&path, None, &token).unwrap();
            let mut state = AppState::new(None, Default::default());
            state.export.set_clip(&clip.media, None);
            state.session = Some(ClipSession::new(clip, &mut state.export));
            crate::raw_development::clip_opened(&mut state);
            let session = state.session.as_ref().unwrap();
            assert!(can_match(&state));
            assert_eq!(can_scan(&state), !session.media().is_still_image);
            let mut samples = Samples::new(session, analysis_settings(&state).unwrap(), false);
            // Verify random access and both ends of a recording on the real decoder.
            samples.count = samples.count.min(3);
            let count = samples.count;
            let mut analyzer = ComfortAnalyzer::default();
            let mut estimator = EyeMatchEstimator::default();
            let mut previous = 0;
            samples.run(&token, |seconds, width, height, rgb, percent| {
                assert!(percent > previous);
                previous = percent;
                analyzer.push(seconds, width, height, rgb).unwrap();
                estimator.add_frame(rgb, width, height);
                Ok(())
            }).unwrap();
            let report = analyzer.finish();
            assert_eq!(report.samples as i64, count);
            assert_eq!(previous, 100);
            println!("{key} · {report:?} · {:?}", estimator.finish());
        }
    }
}
