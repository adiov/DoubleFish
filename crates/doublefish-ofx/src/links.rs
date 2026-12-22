//! Share a snapshot across both eyes and all instances of a recording.
//! Publish replacements atomically. In-flight frames finish on their old Arc.
use doublefish_core::api::{VideoOutputLayout, ViewerEye};
use doublefish_core::link::{link_file_path, ClipLink, FrameRenderer, RecordingCheck};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock, Weak};
use std::time::SystemTime;

pub(crate) struct Snapshot {
    pub status: String,
    pub renderer: Option<FrameRenderer>,
    pub stamp: Option<(u64, Option<SystemTime>)>,
}

impl Snapshot {
    fn problem(status: String) -> Self {
        Self {
            status,
            renderer: None,
            stamp: None,
        }
    }

    fn load(recording: &Path, path: &Path) -> Self {
        let unreadable = |reason: String| Self::problem(format!("DoubleFish: the link file cannot be read. {reason}"));
        let metadata = match path.metadata() {
            Ok(m) => m,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                let name = recording.file_name().unwrap_or_default().to_string_lossy();
                return Self::problem(format!(
                    "DoubleFish: no link for {name}. Open it in DoubleFish and save a Resolve link."
                ));
            }
            Err(e) => return unreadable(e.to_string()),
        };
        let mut snapshot = match ClipLink::read(path) {
            Err(e) => unreadable(e),
            Ok(link) => match link.check_recording(recording) {
                RecordingCheck::LengthDiffers => {
                    Self::problem("DoubleFish: the link was made for a different recording.".into())
                }
                RecordingCheck::Unreadable => Self::problem("DoubleFish: the source recording cannot be read.".into()),
                RecordingCheck::Matches => Self {
                    status: description(&link),
                    renderer: Some(FrameRenderer::new(Arc::new(link))),
                    stamp: None,
                },
            },
        };
        snapshot.stamp = Some((metadata.len(), metadata.modified().ok()));
        snapshot
    }
}

fn description(link: &ClipLink) -> String {
    use VideoOutputLayout::*;
    let layout = match link.output().layout {
        Stereo180 => "3D 180°",
        Stereo360 => "3D 360°",
        StereoTheater => "3D Theater",
        Mono180 => "2D 180°",
        Mono360 => "2D 360°",
        MonoTheater => "2D Theater",
    };
    let settings = link.settings();
    let stabilization = if settings.stabilization.is_some() {
        "stabilised"
    } else {
        "not stabilised"
    };
    let frames = link
        .source()
        .frame_count
        .map_or_else(|| "unknown frame count".into(), |n| format!("{n} frames"));
    let eye = if settings.is_single_fisheye {
        "single lens"
    } else if settings
        .get_lens_model_with_edits()
        .is_some_and(|lens| lens.eye_in_right_half_of_frame() == ViewerEye::Left)
    {
        "left eye = right half"
    } else {
        "left eye = left half"
    };
    let saved = crate::saved_time::local(link.written_utc());
    format!("Linked: {layout}, {stabilization}, {frames}, {eye}, saved {saved}")
}

type Slot = Arc<OnceLock<Arc<Snapshot>>>;
#[derive(Default)]
pub(crate) struct Store {
    slots: Mutex<HashMap<PathBuf, Slot>>,
    recent: Mutex<Vec<Weak<Snapshot>>>,
}

impl Store {
    pub fn lookup(&self, recording: Option<&Path>, reload: bool) -> Arc<Snapshot> {
        let Some(recording) = recording else {
            return Arc::new(Snapshot::problem("DoubleFish: no source clip".into()));
        };
        let path = link_file_path(recording);
        // File I/O is outside the map lock. Only first readers of the same
        // recording wait for each other. Missing links are cached too.
        if reload {
            let new = Arc::new(Snapshot::load(recording, &path));
            self.slots
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .insert(path, Arc::new(OnceLock::from(Arc::clone(&new))));
            return new;
        }
        let slot = self
            .slots
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .entry(path.clone())
            .or_default()
            .clone();
        Arc::clone(slot.get_or_init(|| Arc::new(Snapshot::load(recording, &path))))
    }

    /// Keep plans warm for the two sides of a transition. Preserve the link
    /// even for older shots, so returning to them never rereads the file.
    pub fn rendered(&self, snapshot: &Arc<Snapshot>) {
        let current = Arc::downgrade(snapshot);
        let mut recent = self.recent.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        recent.retain(|entry| entry.strong_count() > 0 && !entry.ptr_eq(&current));
        recent.push(current);
        if recent.len() > 2 {
            if let Some(old) = recent.remove(0).upgrade() {
                drop(recent);
                if let Some(renderer) = &old.renderer {
                    renderer.purge();
                }
            }
        }
    }

    pub fn purge(&self) {
        let slots: Vec<_> = self
            .slots
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .values()
            .cloned()
            .collect();
        for slot in slots {
            if let Some(renderer) = slot.get().and_then(|s| s.renderer.as_ref()) {
                renderer.purge();
            }
        }
    }
}
