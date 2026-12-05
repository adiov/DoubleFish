//! Not a port: the C# has no test of `CinemaRawNativeDecoder`. Tests of how the library is found,
//! of the answers without it, and, on request, of the decode itself.
//!
//! The decode runs when `DOUBLEFISH_TEST_CRM_NATIVE_LIBRARY` names a build of
//! `src/DoubleFish.RawNative` and `DOUBLEFISH_TEST_R5C_CLIP` a Cinema RAW Light clip. The test
//! does not go through `DOUBLEFISH_CRM_NATIVE_PATH`, which would turn every other test of the
//! process that opens a RAW clip onto the library. Its hashes were compared with those of the C#
//! class on the same library.

use std::path::Path;

use super::{configured_library, find_library, CinemaRawNativeDecoder, LIBRARY_NAME};
use crate::api::MediaInfo;

/// A new empty folder of the temporary folder, removed when dropped.
struct ScratchFolder(std::path::PathBuf);

impl ScratchFolder {
    fn new(name: &str) -> ScratchFolder {
        let folder = std::env::temp_dir().join(format!("doublefish-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&folder);
        std::fs::create_dir_all(&folder).unwrap();
        ScratchFolder(folder)
    }
}

impl Drop for ScratchFolder {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn text(path: &Path) -> String {
    path.to_string_lossy().into_owned()
}

#[test]
fn the_library_is_the_configured_file_or_the_one_in_raw_tools() {
    let scratch = ScratchFolder::new("crm-native-find");
    let base = scratch.0.join("application");
    std::fs::create_dir_all(base.join("raw-tools")).unwrap();
    let shipped = base.join("raw-tools").join(LIBRARY_NAME);
    let configured = scratch.0.join("Some Decoder.dll");

    // Nothing is there.
    assert_eq!(None, find_library(None, Some(&base)));
    assert_eq!(None, find_library(None, None));
    assert_eq!(None, find_library(Some(&text(&configured)), Some(&base)));

    // The file in the application's raw-tools folder, also for a blank variable.
    std::fs::write(&shipped, b"").unwrap();
    assert_eq!(Some(text(&shipped)), find_library(None, Some(&base)));
    assert_eq!(Some(text(&shipped)), find_library(Some(""), Some(&base)));
    assert_eq!(Some(text(&shipped)), find_library(Some(" \t"), Some(&base)));

    // A configured file wins, and a configured file that is not there is not replaced by the shipped one.
    assert_eq!(None, find_library(Some(&text(&configured)), Some(&base)));
    std::fs::write(&configured, b"").unwrap();
    assert_eq!(Some(text(&configured)), find_library(Some(&text(&configured)), Some(&base)));
    // `configured.Trim().Trim('"')`.
    assert_eq!(Some(text(&configured)), find_library(Some(&format!("  \"{}\" ", text(&configured))), Some(&base)));
    // `Path.GetFullPath` of a text that is no path is an `ArgumentException`: no library.
    assert_eq!(None, find_library(Some("a\0b"), Some(&base)));
}

#[test]
fn without_the_library_the_decoder_is_not_available() {
    let name = "without_the_library_the_decoder_is_not_available";
    if let Some(library) = configured_library() {
        println!("{name} skipped: this machine has the library {library}.");
        return;
    }

    assert!(!CinemaRawNativeDecoder::is_available());
    assert!(CinemaRawNativeDecoder::try_open(&MediaInfo { path: "clip.crm".to_string(), ..MediaInfo::default() }).is_none());
}

#[cfg(windows)]
mod library_tests {
    use sha2::{Digest, Sha256};

    use super::super::library::bindings_of;
    use super::super::CinemaRawNativeDecoder;
    use super::{text, ScratchFolder};
    use crate::ffmpeg::cinema_raw_frame_source::{CacheIdentity, CinemaRawFrameSource};
    use crate::ffmpeg::{media_probe, precise_frame_format, Error};
    use crate::support::dotnet_path;
    use crate::{CancellationToken, CancellationTokenSource};

    const LIBRARY_VARIABLE: &str = "DOUBLEFISH_TEST_CRM_NATIVE_LIBRARY";
    const CLIP_VARIABLE: &str = "DOUBLEFISH_TEST_R5C_CLIP";

    /// `NativeLibrary.TryLoad` fails for a file that is no library, and a library without the
    /// entry points is released again (`EntryPointNotFoundException`).
    #[test]
    fn a_file_that_is_no_decoder_library_gives_no_bindings() {
        let scratch = ScratchFolder::new("crm-native-load");
        let no_library = scratch.0.join("DoubleFish.CrmDecoder.dll");
        std::fs::write(&no_library, b"This is not a library.").unwrap();
        assert!(bindings_of(&text(&no_library)).is_none());
        assert!(bindings_of(&text(&scratch.0.join("missing.dll"))).is_none());

        let system = std::env::var("SystemRoot").unwrap_or_else(|_| r"C:\Windows".to_string());
        let other_library = format!(r"{system}\System32\version.dll");
        assert!(dotnet_path::file_exists(&other_library));
        assert!(bindings_of(&other_library).is_none());
    }

    fn hash(bytes: &[u8]) -> String {
        Sha256::digest(bytes).iter().map(|byte| format!("{byte:02x}")).collect()
    }

    fn sample_bytes(samples: &[u16]) -> Vec<u8> {
        samples.iter().flat_map(|sample| sample.to_le_bytes()).collect()
    }

    /// The decode through the library: developed frames (quick and half size, and full), the
    /// green plane, the failure for a frame the clip does not have, and the cancellation. With
    /// `DOUBLEFISH_CRM_NATIVE_HASHES` naming a file, the hashes are written there, in the form of
    /// the C# oracle program.
    #[test]
    fn the_library_develops_frames_and_reads_the_green_plane() {
        let name = "the_library_develops_frames_and_reads_the_green_plane";
        let existing = |variable: &str| crate::support::test_support::file_text(variable);
        let (Some(library), Some(clip)) = (existing(LIBRARY_VARIABLE), existing(CLIP_VARIABLE)) else {
            println!("{name} skipped: {LIBRARY_VARIABLE} and {CLIP_VARIABLE} name no library and clip.");
            return;
        };
        let none = CancellationToken::none();
        let source = media_probe::probe(&clip, &none).unwrap();
        let bindings = bindings_of(&library).expect("the library has the entry points");
        // The library is loaded once.
        assert!(std::ptr::eq(bindings, bindings_of(&library.to_uppercase()).unwrap()));
        let mut decoder = CinemaRawNativeDecoder::open_with(bindings, &source).expect("the library opens the clip");
        assert!(decoder.supports_bayer_analysis());
        assert_eq!(decoder.cache_identity(), CinemaRawNativeDecoder::open_with(bindings, &source).unwrap().cache_identity());

        let mut lines = Vec::new();
        let last = source.estimated_frame_count() - 1;
        for (frame, quick, half) in [(0, true, true), (last, true, true), (1, false, true), (0, false, false)] {
            let (width, height) = if half { (source.width / 2, source.height / 2) } else { (source.width, source.height) };
            let mut rgb48 = vec![0_u8; precise_frame_format::get_frame_bytes(width, height).unwrap() as usize];
            decoder.decode_frame(frame, &mut rgb48, quick, half, &none).unwrap();
            assert!(rgb48.iter().any(|&byte| byte != 0));
            lines.push(format!("develop frame {frame} quick {quick} half {half} {width} x {height} {}", hash(&rgb48)));
        }

        for (frame, width, height) in [(0, 1024, 540), (last, 512, 270)] {
            let mut green = vec![0_u16; (width * height) as usize];
            decoder.read_bayer_green(frame, &mut green, width, height, &none).unwrap();
            assert!(green.iter().any(|&sample| sample != 0));
            lines.push(format!("green frame {frame} {width} x {height} {}", hash(&sample_bytes(&green))));
        }

        // A frame the clip does not have: `FFmpegFailedException` with the library's text.
        let mut half = vec![0_u8; precise_frame_format::get_frame_bytes(source.width / 2, source.height / 2).unwrap() as usize];
        let outcome = decoder.decode_frame(last + 1000, &mut half, true, true, &none);
        let (message, status, output) = outcome.as_ref().unwrap_err().as_ffmpeg_failed().expect("a failure of the decoder");
        assert!(status != 0 && !output.is_empty());
        assert_eq!(format!("LibRaw could not develop the Cinema RAW frame: {output}"), message);
        lines.push(format!("missing frame status {status} {message}"));
        // A buffer of the wrong size is refused by the library.
        let outcome = decoder.decode_frame(0, &mut half[..600], true, true, &none);
        let (message, status, _) = outcome.as_ref().unwrap_err().as_ffmpeg_failed().expect("a failure of the decoder");
        lines.push(format!("short buffer status {status} {message}"));
        // `checked((uint)frameIndex)`.
        assert!(matches!(decoder.decode_frame(-1, &mut half, true, true, &none), Err(Error::Overflow)));
        // A cancelled token.
        let cancelled = CancellationTokenSource::new();
        cancelled.cancel();
        assert!(matches!(decoder.decode_frame(0, &mut half, true, true, &cancelled.token()), Err(Error::Cancelled)));
        let mut green = vec![0_u16; 64 * 32];
        assert!(matches!(decoder.read_bayer_green(0, &mut green, 64, 32, &cancelled.token()), Err(Error::Cancelled)));
        // A token cancelled while the library works: the library is told and gives up.
        let interrupted = CancellationTokenSource::new();
        let mut full = vec![0_u8; precise_frame_format::get_frame_bytes(source.width, source.height).unwrap() as usize];
        let started = std::time::Instant::now();
        let outcome = std::thread::scope(|scope| {
            scope.spawn(|| {
                std::thread::sleep(std::time::Duration::from_millis(100));
                interrupted.cancel();
            });
            decoder.decode_frame(1, &mut full, false, false, &interrupted.token())
        });
        assert!(matches!(outcome, Err(Error::Cancelled)), "{outcome:?}");
        println!("{name}: a full development cancelled after 0.1 s came back after {:?}", started.elapsed());
        // The decoder still works after a cancelled read.
        decoder.decode_frame(0, &mut half, true, true, &none).unwrap();
        lines.push(format!("develop after cancellation {}", hash(&half)));

        for line in &lines {
            println!("{name}: {line}");
        }
        if let Ok(path) = std::env::var("DOUBLEFISH_CRM_NATIVE_HASHES") {
            std::fs::write(path, lines.join("\n") + "\n").unwrap();
        }
    }

    /// Runs when `DOUBLEFISH_CRM_NATIVE_PATH` itself names the library (set it for a run of this
    /// test alone): `CinemaRawFrameSource` then develops through the library, as in the C#.
    #[test]
    fn the_frame_source_develops_through_the_configured_library() {
        let name = "the_frame_source_develops_through_the_configured_library";
        let clip = crate::support::test_support::file_text(CLIP_VARIABLE);
        let (Some(library), Some(clip)) = (super::configured_library(), clip) else {
            println!("{name} skipped: {} names no library, or {CLIP_VARIABLE} no clip.", super::super::ENVIRONMENT_VARIABLE_NAME);
            return;
        };
        let none = CancellationToken::none();
        let source = media_probe::probe(&clip, &none).unwrap();
        assert!(CinemaRawNativeDecoder::is_available());
        assert!(crate::ffmpeg::cinema_raw_frame_source::is_decoder_available());
        let mut frames = CinemaRawFrameSource::open(&source).unwrap();
        assert!(matches!(frames.cache_identity(), CacheIdentity::Native(_)), "{:?}", frames.cache_identity());
        assert!(frames.supports_native_bayer_analysis());

        let bytes = precise_frame_format::get_frame_bytes(source.width / 2, source.height / 2).unwrap() as usize;
        let (mut through_source, mut direct) = (vec![0_u8; bytes], vec![0_u8; bytes]);
        frames.decode_frame(2, &mut through_source, true, true, &none).unwrap();
        let mut decoder = CinemaRawNativeDecoder::open_with(bindings_of(&library).unwrap(), &source).unwrap();
        decoder.decode_frame(2, &mut direct, true, true, &none).unwrap();
        assert!(through_source == direct);
        let (mut green_through_source, mut green_direct) = (vec![0_u16; 256 * 135], vec![0_u16; 256 * 135]);
        frames.read_bayer_green(2, &mut green_through_source, 256, 135, &none).unwrap();
        decoder.read_bayer_green(2, &mut green_direct, 256, 135, &none).unwrap();
        assert_eq!(green_through_source, green_direct);
        println!("{name}: frame source frame 2 quick half {}", hash(&through_source));
        println!("{name}: frame source green 2 256 x 135 {}", hash(&sample_bytes(&green_through_source)));
    }
}
