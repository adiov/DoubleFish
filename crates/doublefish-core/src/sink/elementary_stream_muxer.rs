//! Port of `ElementaryStreamMuxer` and `HevcAccessUnitSplitter` in `src/DoubleFish.Core/Sink/VideoSink.cs`.

use std::sync::atomic::{AtomicI64, Ordering};
use std::time::Duration;

use crate::CancellationToken;

use super::ffmpeg_child::{EndedEarly, FFmpegChild};
use super::threading::ticks;
use super::video_sink::{VideoSinkError, VideoSinkSettings};

/// Wraps HEVC access units (Annex B, parameter sets with every IDR picture) into the MP4: ffmpeg with
/// `-c:v copy`, the pictures through its standard input, sound and container options from the caller.
///
/// The pictures are handed over in IVF framing (a 32-byte header, then 12 bytes of size and picture number before
/// every access unit) and not as a bare elementary stream. A bare stream has no time stamps when ffmpeg reads it,
/// and ffmpeg keeps its inputs in step by time stamp: with a second input (the sound) it then let the video run
/// ahead until the MP4 writer held ten seconds of it in memory (2.4 GB at 2000 Mbit/s) and wrote nothing for as long.
/// With the picture number in the framing, in a time base of exactly one frame, the writer gets sound and picture
/// side by side and writes as they come; and the time stamps are exact for every frame rate without arithmetic.
pub(crate) struct ElementaryStreamMuxer {
    ffmpeg: FFmpegChild,
    pictures: AtomicI64,
    bytes: AtomicI64,
    last_progress: AtomicI64,
}

const PROGRESS_PIECE: usize = 1 << 20;

impl ElementaryStreamMuxer {
    pub(crate) fn new(s: &VideoSinkSettings, ended_early: Option<EndedEarly>) -> Result<ElementaryStreamMuxer, VideoSinkError> {
        let mut a: Vec<String> = [
            "-hide_banner", "-loglevel", "error", "-nostats", "-y",
            // The codec is named because the IVF reader knows no tag for HEVC; the rate, because nothing else tells the
            // MP4 writer the frame rate of the timecode track. The time stamps come from the framing.
            "-r", &s.frame_rate_text(), "-c:v", "hevc", "-f", "ivf", "-i", "pipe:0",
        ]
        .iter()
        .map(|text| text.to_string())
        .collect();
        a.extend(s.mux_input_arguments.iter().cloned());
        a.extend(["-map".to_string(), "0:v".to_string()]);
        if s.mux_map_arguments.is_empty() {
            a.push("-an".to_string());
        } else {
            a.extend(s.mux_map_arguments.iter().cloned());
        }

        // Picture N at N ticks of 1 / rate, decode time = presentation time (no B-frames): said once more for the writer.
        a.extend(["-sn", "-dn", "-c:v", "copy", "-bsf:v", "setts=ts=N:duration=1"].iter().map(|text| text.to_string()));
        a.extend(s.mux_output_arguments.iter().cloned());
        a.extend(["-f".to_string(), s.container_format.clone(), s.output_path.clone()]);
        let ffmpeg = FFmpegChild::new(&s.ffmpeg_path, &a, ended_early)?;

        let mut header = [0_u8; 32];
        header[..4].copy_from_slice(b"DKIF");
        header[6..8].copy_from_slice(&32_u16.to_le_bytes());
        header[8..12].copy_from_slice(b"HEVC");
        header[12..14].copy_from_slice(&(s.width.min(i32::from(u16::MAX)) as u16).to_le_bytes());
        header[14..16].copy_from_slice(&(s.height.min(i32::from(u16::MAX)) as u16).to_le_bytes());
        header[16..20].copy_from_slice(&(s.frame_rate_numerator as u32).to_le_bytes()); // time base = denominator / numerator
        header[20..24].copy_from_slice(&(s.frame_rate_denominator as u32).to_le_bytes());
        if let Err(error) = ffmpeg.write(&header) {
            ffmpeg.dispose();
            return Err(error);
        }

        Ok(ElementaryStreamMuxer { ffmpeg, pictures: AtomicI64::new(0), bytes: AtomicI64::new(0), last_progress: AtomicI64::new(ticks()) })
    }

    pub(crate) fn command_line(&self) -> &str {
        self.ffmpeg.command_line()
    }

    /// The executable that runs (see [`FFmpegChild::program`]).
    pub(crate) fn program(&self) -> &str {
        self.ffmpeg.program()
    }

    pub(crate) fn process_id(&self) -> u32 {
        self.ffmpeg.process_id()
    }

    /// Bytes of video handed over (without the framing).
    pub(crate) fn bytes(&self) -> i64 {
        self.bytes.load(Ordering::SeqCst)
    }

    /// When ffmpeg last took data ([`ticks`]): after every piece of at most 1 MiB, so that a
    /// writer that is slow is told apart from one that takes nothing.
    pub(crate) fn last_progress(&self) -> i64 {
        self.last_progress.load(Ordering::SeqCst)
    }

    /// Hands over the next picture: one whole access unit. One thread at a time.
    pub(crate) fn write_access_unit(&self, access_unit: &[u8]) -> Result<(), VideoSinkError> {
        let mut frame_header = [0_u8; 12];
        frame_header[..4].copy_from_slice(&(access_unit.len() as u32).to_le_bytes());
        frame_header[4..].copy_from_slice(&self.pictures.load(Ordering::SeqCst).to_le_bytes());
        self.ffmpeg.write(&frame_header)?;
        for piece in access_unit.chunks(PROGRESS_PIECE) {
            self.ffmpeg.write(piece)?;
            self.last_progress.store(ticks(), Ordering::SeqCst);
        }

        self.pictures.fetch_add(1, Ordering::SeqCst);
        self.bytes.fetch_add(access_unit.len() as i64, Ordering::SeqCst);
        Ok(())
    }

    /// Closes ffmpeg's input and waits for the file; see [`FFmpegChild::finish`] for the token and the stall limit.
    pub(crate) fn finish(&self, cancellation: Option<&CancellationToken>, stall: Option<Duration>) -> Result<(), VideoSinkError> {
        self.ffmpeg.finish("mux", cancellation, stall)
    }

    /// Ends ffmpeg now (and whatever it started); a write that stands in its pipe fails. Safe from any thread.
    pub(crate) fn kill(&self) {
        self.ffmpeg.kill();
    }

    /// `Dispose()`; also what dropping the muxer does.
    pub(crate) fn dispose(&self) {
        self.ffmpeg.dispose();
    }
}

/// Cuts an HEVC elementary stream (Annex B) that arrives in pieces into access units. A new access unit begins at
/// the first parameter set, access unit delimiter or prefix SEI after a slice, or at a slice that is the first of
/// its picture (H.265, 7.4.2.4.4).
pub(crate) struct HevcAccessUnitSplitter {
    buffer: Vec<u8>,
    length: usize,
    /// Every start code before this offset has been looked at.
    scanned: usize,
    slice_seen: bool,
}

/// What [`HevcAccessUnitSplitter`] calls for every access unit that is complete.
pub(crate) type AccessUnit<'a> = &'a mut dyn FnMut(&[u8]) -> Result<(), VideoSinkError>;

impl HevcAccessUnitSplitter {
    pub(crate) fn new() -> HevcAccessUnitSplitter {
        HevcAccessUnitSplitter { buffer: vec![0; 1 << 22], length: 0, scanned: 0, slice_seen: false }
    }

    /// Adds bytes of the stream; `access_unit` is called for every access unit that is complete.
    pub(crate) fn add(&mut self, bytes: &[u8], access_unit: AccessUnit<'_>) -> Result<(), VideoSinkError> {
        if self.length + bytes.len() > self.buffer.len() {
            let wanted = (self.buffer.len() * 2).max(self.length + bytes.len());
            self.buffer.resize(wanted, 0);
        }

        self.buffer[self.length..self.length + bytes.len()].copy_from_slice(bytes);
        self.length += bytes.len();
        self.scan(access_unit)
    }

    /// The stream has ended: what is left is the last access unit.
    pub(crate) fn finish(&mut self, access_unit: AccessUnit<'_>) -> Result<(), VideoSinkError> {
        self.scan(access_unit)?;
        if self.length > 0 {
            access_unit(&self.buffer[..self.length])?;
            self.length = 0;
        }

        self.scanned = 0;
        self.slice_seen = false;
        Ok(())
    }

    fn scan(&mut self, access_unit: AccessUnit<'_>) -> Result<(), VideoSinkError> {
        // A unit header is looked at only when its start code and three bytes after it are in the buffer.
        loop {
            let limit = self.length as i64 - 6; // the last offset a start code can have with its unit header complete
            let scanned = self.scanned as i64;
            let found = if scanned <= limit {
                let window = &self.buffer[self.scanned..self.scanned + (limit - scanned + 3) as usize];
                window.windows(3).position(|bytes| bytes == [0, 0, 1])
            } else {
                None
            };
            let Some(found) = found else {
                self.scanned = scanned.max(limit + 1).max(0) as usize;
                return Ok(());
            };

            let at = found + self.scanned;
            let mut header = at + 3;
            let start = if at > 0 && self.buffer[at - 1] == 0 { at - 1 } else { at }; // a four-byte start code belongs to its unit
            let unit_type = (self.buffer[header] >> 1) & 0x3F;
            let slice = unit_type < 32;
            let begins = if slice {
                (self.buffer[header + 2] & 0x80) != 0
            } else {
                matches!(unit_type, 32..=35 | 39 | 41..=44 | 48..=55)
            };
            if self.slice_seen && begins && start > 0 {
                access_unit(&self.buffer[..start])?;
                self.buffer.copy_within(start..self.length, 0);
                self.length -= start;
                header -= start;
                self.slice_seen = false;
            }

            if slice {
                self.slice_seen = true;
            }

            self.scanned = header;
        }
    }
}
