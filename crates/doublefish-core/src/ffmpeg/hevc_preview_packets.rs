//! Port of src/DoubleFish.Core/FFmpeg/HevcPreviewPackets.cs.
//!
//! Reads one compressed access unit at a time from the framecrc and Annex B outputs of one FFmpeg
//! process. Dropping the reader is `Dispose`: FFmpeg is killed unless it has ended, and the drop
//! returns once the process has gone.

use std::io::{BufReader, Read};
use std::process::{ChildStderr, ChildStdout};

use super::ffmpeg_argument_format;
use super::ffmpeg_errors;
use super::ffmpeg_installation;
use super::ffmpeg_process::{self, CancellationKillRegistration, FFmpegChild};
use super::precise_frame_window::PreciseFrameWindow;
use super::{throw_if_cancellation_requested, Error, Result};
use crate::api::{MediaInfo, Rational};
use crate::support::dotnet_text;
use crate::{CancellationToken, TimeSpan};

const MAXIMUM_PACKET_BYTES: i32 = 32 * 1024 * 1024;
const MAXIMUM_LINE_LENGTH: usize = 4096;
const CLOCK_HEADER: &str = "#tb 0:";

/// `new InvalidDataException(message)`.
fn invalid(message: impl Into<String>) -> Error {
    Error::invalid_data(message)
}

/// Reads one compressed access unit at a time from the framecrc and Annex B outputs of one FFmpeg process.
pub(crate) struct HevcPreviewPackets {
    process: FFmpegChild,
    cancellation_token: CancellationToken,
    cancel_process: Option<CancellationKillRegistration>,
    /// `process.StandardError`: a text reader in the C#.
    metadata: BufReader<ChildStderr>,
    /// `process.StandardOutput.BaseStream`.
    bytes: ChildStdout,
    timeline: PacketTimeline,
    /// The bytes of the current record line and the number of UTF-16 units they stand for (the C#
    /// buffer holds `MAXIMUM_LINE_LENGTH` characters).
    line_buffer: Vec<u8>,
    buffer: Vec<u8>,
    payload_length: usize,
    ended: bool,
}

impl HevcPreviewPackets {
    /// `Open`: starts FFmpeg on the clip. Fails with [`Error::NotSupported`] for a clip or a
    /// window without a known constant-rate HEVC timeline starting at zero.
    pub(crate) fn open(source: &MediaInfo, window: &PreciseFrameWindow, cancellation_token: &CancellationToken) -> Result<HevcPreviewPackets> {
        throw_if_cancellation_requested(cancellation_token)?;
        let frame_count = source.reported_video_frame_count.filter(|&count| count > 0);
        let frame_count = match frame_count {
            Some(count)
                if source.video_codec == "hevc"
                    && source.has_matching_video_frame_rates
                    && source.video_start_time == TimeSpan::ZERO
                    && window.slot_grid_offset == TimeSpan::ZERO
                    && window.first_frame_index >= 0
                    && window.first_frame_index < i64::from(count)
                    && window.frame_count != Some(0) =>
            {
                count
            }
            _ => return Err(Error::not_supported("Compressed preview requires a known constant-rate HEVC timeline starting at zero.")),
        };

        let timeline = PacketTimeline::new(source.frame_rate, source.video_time_base, frame_count, window.first_frame_index);
        let mut arguments: Vec<String> = ["-hide_banner", "-nostdin", "-loglevel", "error", "-nostats", "-copyts"].map(str::to_string).to_vec();
        if let Some(seek) = window.decoder_seek {
            arguments.extend(["-ss".to_string(), ffmpeg_argument_format::seconds(seek)]);
        }

        // The synchronous tee flushes the size and timestamps before writing the corresponding bytes.
        // Only the consumer knows when the requested final displayed picture has finished reordering.
        arguments.extend(
            [
                "-i",
                &source.path,
                "-map",
                "0:v:0",
                "-c:v",
                "copy",
                "-bsf:v",
                "hevc_mp4toannexb",
                "-f",
                "tee",
                r"[f=framecrc:flush_packets=1]pipe\:2|[f=hevc:flush_packets=1]pipe\:1",
            ]
            .map(str::to_string),
        );
        let mut process = ffmpeg_process::start(&ffmpeg_installation::locate()?.ffmpeg_path, &arguments, false)?;
        // Dropping the process on these two roads kills it. The streams are there: the process
        // was started with all three redirected.
        let metadata = process.take_standard_error().ok_or_else(|| Error::invalid_operation("FFmpeg's error stream is not redirected."))?;
        let bytes = process.take_standard_output().ok_or_else(|| Error::invalid_operation("FFmpeg's output stream is not redirected."))?;
        let killer = process.killer();
        let cancel_process = ffmpeg_process::register_cancellation_kill(cancellation_token, move || killer.kill());
        Ok(HevcPreviewPackets {
            process,
            cancellation_token: cancellation_token.clone(),
            cancel_process: Some(cancel_process),
            metadata: BufReader::new(metadata),
            bytes,
            timeline,
            line_buffer: Vec::new(),
            buffer: Vec::new(),
            payload_length: 0,
            ended: false,
        })
    }

    /// The most recent access unit. This slice is valid until the next read.
    pub(crate) fn payload(&self) -> &[u8] {
        &self.buffer[..self.payload_length]
    }

    /// Returns the zero-based presentation ordinal of the next unit in decode order, whose bytes
    /// are then [`Self::payload`]; `None` at the end of the stream.
    pub(crate) fn read_next(&mut self) -> Result<Option<i64>> {
        self.payload_length = 0;
        if self.ended {
            return Ok(None);
        }

        let read = self.read_next_core();
        if read.is_err() {
            ffmpeg_process::kill_process_tree(&self.process);
            throw_if_cancellation_requested(&self.cancellation_token)?;
        }

        read
    }

    fn read_next_core(&mut self) -> Result<Option<i64>> {
        throw_if_cancellation_requested(&self.cancellation_token)?;
        while self.read_metadata_line()? {
            throw_if_cancellation_requested(&self.cancellation_token)?;
            let text = String::from_utf8_lossy(&self.line_buffer);
            let line = dotnet_text::trim(&text);
            if let Some(clock) = line.strip_prefix(CLOCK_HEADER) {
                let Some(clock) = Rational::try_parse(clock) else {
                    return Err(invalid("Invalid framecrc time base."));
                };
                self.timeline.set_clock(clock)?;
                continue;
            }
            if line.is_empty() || line.starts_with('#') {
                continue;
            }

            // FFmpeg diagnostics share this stream. An unexpected line aborts both pipes so a malformed
            // record cannot leave FFmpeg waiting to write a payload whose size was lost.
            let Some(packet) = try_parse_record(line) else {
                return Err(invalid(format!("Unexpected FFmpeg packet record: {line}")));
            };
            let first = self.timeline.is_empty();
            let ordinal = self.timeline.accept(packet)?;
            let size = packet.size as usize;
            if self.buffer.len() < size {
                self.buffer = vec![0_u8; size];
            }
            let payload = &mut self.buffer[..size];
            read_exactly(&mut self.bytes, payload)?;
            throw_if_cancellation_requested(&self.cancellation_token)?;
            if !has_start_code(payload) || (first && !starts_at_idr(payload)) {
                return Err(invalid("The compressed preview did not start with independently decodable Annex B packets."));
            }

            self.payload_length = size;
            return Ok(Some(ordinal));
        }

        throw_if_cancellation_requested(&self.cancellation_token)?;
        let mut one_more = [0_u8; 1];
        if read_some(&mut self.bytes, &mut one_more)? != 0 {
            return Err(invalid("FFmpeg returned compressed bytes without a packet record."));
        }
        let exit_code = self.process.wait()?;
        throw_if_cancellation_requested(&self.cancellation_token)?;
        if exit_code != 0 {
            return Err(ffmpeg_errors::create("FFmpeg could not read the compressed preview", exit_code, ""));
        }
        self.timeline.check_end()?;
        self.ended = true;
        Ok(None)
    }

    /// `ReadMetadataLine`: fills the line buffer with the next line, without its line feed; false
    /// at the end of the stream when no character was read.
    fn read_metadata_line(&mut self) -> Result<bool> {
        self.line_buffer.clear();
        let mut length = 0_usize;
        loop {
            let mut value = [0_u8; 1];
            if read_some(&mut self.metadata, &mut value)? == 0 {
                return Ok(length != 0);
            }
            if value[0] == b'\n' {
                return Ok(true);
            }
            // The C# counts characters (UTF-16 units of the UTF-8 text): one for each byte that
            // starts a sequence, and one more for a sequence of four bytes.
            let units = match value[0] {
                0x80..=0xBF => 0,
                0xF0..=0xFF => 2,
                _ => 1,
            };
            if units != 0 && length + units > MAXIMUM_LINE_LENGTH {
                return Err(invalid("FFmpeg returned an oversized compressed preview record."));
            }
            length += units;
            self.line_buffer.push(value[0]);
        }
    }
}

impl Drop for HevcPreviewPackets {
    fn drop(&mut self) {
        if !self.ended {
            ffmpeg_process::kill_process_tree(&self.process);
        }
        let _ = self.process.wait();
        if let Some(cancel_process) = self.cancel_process.take() {
            cancel_process.finish();
        }
    }
}

/// `Stream.ReadExactly`: [`Error::EndOfStream`] when the stream ends first.
fn read_exactly(stream: &mut impl Read, buffer: &mut [u8]) -> Result<()> {
    let mut filled = 0;
    while filled < buffer.len() {
        let read = read_some(stream, &mut buffer[filled..])?;
        if read == 0 {
            return Err(Error::EndOfStream("Unable to read beyond the end of the stream.".to_string()));
        }

        filled += read;
    }

    Ok(())
}

fn read_some(stream: &mut impl Read, buffer: &mut [u8]) -> Result<usize> {
    loop {
        match stream.read(buffer) {
            Ok(read) => return Ok(read),
            Err(error) if error.kind() == std::io::ErrorKind::Interrupted => {}
            // The process was killed: the pipe is broken, which .NET reports as the end.
            Err(error) if error.kind() == std::io::ErrorKind::BrokenPipe => return Ok(0),
            Err(error) => return Err(Error::Io(error)),
        }
    }
}

/// One record of the framecrc output, in the stream's clock.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Packet {
    pub(crate) dts: i64,
    pub(crate) pts: i64,
    pub(crate) duration: i64,
    pub(crate) size: i32,
}

impl Packet {
    pub(crate) const fn new(dts: i64, pts: i64, duration: i64, size: i32) -> Packet {
        Packet { dts, pts, duration, size }
    }
}

/// `TryParseRecord`: a packet record of stream 0, or `None` for anything else.
pub(crate) fn try_parse_record(line: &str) -> Option<Packet> {
    // `line.Split(fields, ',', StringSplitOptions.TrimEntries)` into seven ranges: the seventh
    // holds the rest of the line.
    let fields: Vec<&str> = line.splitn(7, ',').map(dotnet_text::trim).collect();
    if fields.len() < 6 || fields[0] != "0" {
        return None;
    }

    let dts = dotnet_text::try_parse_i64(fields[1])?;
    let pts = dotnet_text::try_parse_i64(fields[2])?;
    let duration = dotnet_text::try_parse_i64(fields[3])?;
    let size = dotnet_text::try_parse_digits_i32(fields[4])?;
    if !(5..=MAXIMUM_PACKET_BYTES).contains(&size) {
        return None;
    }

    // `uint.TryParse(checksum[2..], NumberStyles.AllowHexSpecifier, ...)` on eight characters.
    let checksum = fields[5];
    if checksum.len() != 10 || !checksum.starts_with("0x") || !checksum.bytes().skip(2).all(|byte| byte.is_ascii_hexdigit()) {
        return None;
    }

    // framecrc and the elementary stream get the same packet after the shared bitstream filter.
    // The checksum field is parsed as framing. The payload is checked for Annex B, not rehashed.
    Some(Packet::new(dts, pts, duration, size))
}

fn has_start_code(payload: &[u8]) -> bool {
    payload.len() >= 5 && payload[0] == 0 && payload[1] == 0 && (payload[2] == 1 || payload[2] == 0 && payload[3] == 1)
}

fn starts_at_idr(payload: &[u8]) -> bool {
    let mut index = 2;
    while index + 1 < payload.len() {
        if payload[index] == 1 && payload[index - 1] == 0 && payload[index - 2] == 0 {
            let unit_type = (payload[index + 1] >> 1) & 63;
            if unit_type < 32 {
                return matches!(unit_type, 19 | 20);
            }
        }

        index += 1;
    }

    false
}

/// The decode and presentation order of the packets on the source's frame grid.
#[derive(Debug)]
pub(crate) struct PacketTimeline {
    frame_rate: Rational,
    source_time_base: Rational,
    frame_count: u32,
    requested_frame: i64,
    step: i64,
    next_decode: i64,
    next_presentation: i64,
    seen: u64,
    is_empty: bool,
}

impl PacketTimeline {
    pub(crate) fn new(frame_rate: Rational, source_time_base: Rational, frame_count: u32, requested_frame: i64) -> PacketTimeline {
        PacketTimeline {
            frame_rate,
            source_time_base,
            frame_count,
            requested_frame,
            step: 0,
            next_decode: 0,
            next_presentation: 0,
            seen: 0,
            is_empty: true,
        }
    }

    /// `IsEmpty`: true until the first packet was accepted.
    pub(crate) fn is_empty(&self) -> bool {
        self.is_empty
    }

    pub(crate) fn set_clock(&mut self, clock: Rational) -> Result<()> {
        let numerator = i128::from(clock.denominator) * i128::from(self.frame_rate.denominator);
        let denominator = i128::from(clock.numerator) * i128::from(self.frame_rate.numerator);
        if self.step != 0
            || !clock.is_valid()
            || !self.frame_rate.is_valid()
            || !self.source_time_base.is_valid()
            || i128::from(clock.numerator) * i128::from(self.source_time_base.denominator)
                != i128::from(self.source_time_base.numerator) * i128::from(clock.denominator)
            || numerator % denominator != 0
            || numerator / denominator <= 0
            || numerator / denominator > i128::from(i64::MAX)
        {
            return Err(invalid("FFmpeg did not expose the source's exact constant-rate clock."));
        }

        self.step = (numerator / denominator) as i64;
        Ok(())
    }

    /// The presentation ordinal of the packet, which must be the next in decode order.
    pub(crate) fn accept(&mut self, packet: Packet) -> Result<i64> {
        // `%` of the C# does not fail for a step of -1 (the step is positive here anyway).
        if self.step == 0
            || packet.duration != self.step
            || packet.dts.wrapping_rem(self.step) != 0
            || packet.pts.wrapping_rem(self.step) != 0
        {
            return Err(invalid("An HEVC packet is off the expected frame clock."));
        }

        let decode = packet.dts / self.step;
        let presentation = packet.pts / self.step;
        if self.is_empty {
            // In these Canon clips the one-frame edit makes DTS start at -1; the first GOP can
            // present two B pictures before its decoded IDR. A seek retains the same clock.
            if decode < -1 || decode >= self.requested_frame {
                return Err(invalid("The HEVC seek did not include the requested presentation range."));
            }
            self.next_decode = decode;
            self.next_presentation = decode + 1;
            self.is_empty = false;
        }

        let offset = presentation.wrapping_sub(self.next_presentation);
        if decode != self.next_decode
            || presentation < self.next_presentation
            || presentation >= i64::from(self.frame_count)
            || offset >= 64
            || (self.seen & (1_u64 << offset)) != 0
        {
            return Err(invalid("The HEVC packet timeline contains an invalid frame or duplicate presentation slot."));
        }

        self.next_decode += 1;
        self.seen |= 1_u64 << offset;
        while (self.seen & 1) != 0 {
            self.seen >>= 1;
            self.next_presentation += 1;
        }
        Ok(presentation)
    }

    pub(crate) fn check_end(&self) -> Result<()> {
        if self.is_empty || self.next_presentation != i64::from(self.frame_count) || self.seen != 0 {
            return Err(invalid("The HEVC packet stream ended before completing the source timeline."));
        }

        Ok(())
    }
}
