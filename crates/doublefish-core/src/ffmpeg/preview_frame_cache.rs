//! One decoded R5 C MP4 frame for edits at a paused playhead. Colour conversion and projection
//! always run again. Each editor session owns its cache, shared with its render workers.

use std::sync::{Arc, Mutex};
use std::time::SystemTime;

use super::{preview_renderer, throw_if_cancellation_requested, Result};
use crate::api::MediaInfo;
use crate::{CancellationToken, TimeSpan};

#[derive(Clone, Default)]
pub struct PreviewFrameCache(Arc<Mutex<Option<Frame>>>);

struct Frame {
    source: MediaInfo,
    time: TimeSpan,
    ffmpeg: String,
    stamp: FileStamp,
    pixels: Arc<Vec<u8>>,
}

#[derive(PartialEq)]
struct FileStamp {
    length: u64,
    modified: SystemTime,
    created: Option<SystemTime>,
}

fn file_stamp(path: &str) -> Option<FileStamp> {
    let file = std::fs::metadata(path).ok()?;
    Some(FileStamp { length: file.len(), modified: file.modified().ok()?, created: file.created().ok() })
}

impl PreviewFrameCache {
    /// Scheduling hint only. The UI never waits for a decode or touches the filesystem.
    pub fn may_reuse(&self, source: &MediaInfo, time: TimeSpan) -> bool {
        self.0.try_lock().is_ok_and(|slot| {
            slot.as_ref().is_some_and(|frame| {
                frame.time == preview_renderer::clamp_to_last_frame(source, time) && frame.source.path == source.path
            })
        })
    }

    pub(super) fn get_or_decode(
        &self,
        source: &MediaInfo,
        time: TimeSpan,
        ffmpeg: &str,
        token: &CancellationToken,
        decode: impl FnOnce() -> Result<Vec<u8>>,
    ) -> Result<Arc<Vec<u8>>> {
        throw_if_cancellation_requested(token)?;
        let stamp = file_stamp(&source.path);
        {
            let slot = self.0.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some(frame) = slot.as_ref() {
                if frame.time == time && frame.ffmpeg == ffmpeg && frame.source == *source && Some(&frame.stamp) == stamp.as_ref() {
                    return Ok(Arc::clone(&frame.pixels));
                }
            }
        }

        // Never hold the lock over a seek. A newer render can start while a cancelled one exits.
        let pixels = Arc::new(decode()?);
        throw_if_cancellation_requested(token)?;
        if let Some(stamp) = stamp.filter(|stamp| !pixels.is_empty() && file_stamp(&source.path).as_ref() == Some(stamp)) {
            let mut slot = self.0.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            throw_if_cancellation_requested(token)?;
            *slot = Some(Frame { source: source.clone(), time, ffmpeg: ffmpeg.to_owned(), stamp, pixels: Arc::clone(&pixels) });
        }
        Ok(pixels)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ffmpeg::Error;
    use crate::support::test_support::ScratchFolder;
    use crate::CancellationTokenSource;

    #[test]
    fn reuses_only_the_current_frame_from_the_same_file_and_decoder() {
        let folder = ScratchFolder::new("paused-mp4");
        let mut source = MediaInfo { path: folder.path_text_of("clip.mp4"), ..Default::default() };
        std::fs::write(&source.path, [1]).unwrap();
        let cache = PreviewFrameCache::default();
        let token = CancellationToken::none();
        let first = TimeSpan::ZERO;
        let next = TimeSpan::from_seconds(1.0);
        let load = |source: &MediaInfo, time, tool: &str, value| {
            cache.get_or_decode(source, time, tool, &token, || Ok(vec![value])).unwrap()
        };
        let pixels = load(&source, first, "ffmpeg", 1);
        assert!(cache.may_reuse(&source, first));
        assert!(!cache.may_reuse(&source, next));
        assert!(Arc::ptr_eq(&pixels, &load(&source, first, "ffmpeg", 2)));
        assert_eq!(*load(&source, next, "ffmpeg", 3), [3]);
        assert_eq!(*load(&source, first, "ffmpeg", 4), [4]);
        assert_eq!(*load(&source, first, "other", 5), [5]);
        source.pixel_format = "yuv422p10le".into();
        assert_eq!(*load(&source, first, "other", 6), [6]);
        std::fs::write(&source.path, [1, 2]).unwrap();
        assert_eq!(*load(&source, first, "other", 7), [7]);
        std::fs::remove_file(&source.path).unwrap();
        assert!(cache.get_or_decode(&source, first, "other", &token, || Err(Error::Overflow)).is_err());
    }

    #[test]
    fn empty_and_cancelled_decodes_are_never_published() {
        let folder = ScratchFolder::new("paused-mp4-cancel");
        let source = MediaInfo { path: folder.path_text_of("clip.mp4"), ..Default::default() };
        std::fs::write(&source.path, [1]).unwrap();
        let cache = PreviewFrameCache::default();
        let cancel = CancellationTokenSource::new();
        let time = TimeSpan::ZERO;
        cache.get_or_decode(&source, time, "ffmpeg", &cancel.token(), || Ok(Vec::new())).unwrap();
        let result = cache.get_or_decode(&source, time, "ffmpeg", &cancel.token(), || {
            cancel.cancel();
            Ok(vec![1])
        });
        assert!(matches!(result, Err(Error::Cancelled)));
        assert!(!cache.may_reuse(&source, time));
    }
}
