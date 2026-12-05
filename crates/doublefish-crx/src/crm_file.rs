//! Port of modules/DoubleFish.Crx/src/DoubleFish.Crx/CrmFile.cs.

use std::fs::File;
use std::path::{Path, PathBuf};

use crate::cancellation::CancellationToken;
use crate::crx_types::{be, CrxError, CrxRect, CrxScale, CrxSize, CrxStreamInfo};

/// Location of one video sample (one compressed frame) in the file.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct CrmFrameEntry {
    pub offset: i64,
    pub size: i32,
}

impl CrmFrameEntry {
    pub const fn new(offset: i64, size: i32) -> CrmFrameEntry {
        CrmFrameEntry { offset, size }
    }
}

/// What the container says about the video track.
#[derive(Clone, Debug, PartialEq)]
pub struct CrmVideoInfo {
    pub stream: CrxStreamInfo,
    /// Number of frames that can be read: the frames of the sample tables that lie completely inside
    /// the file. Smaller than `declared_frame_count` when the file was cut short.
    pub frame_count: i32,
    /// Number of frames the sample tables declare, whether or not their bytes are in the file.
    pub declared_frame_count: i32,
    /// Frame rate as a fraction (media timescale over the sample duration), e.g. 60000 / 1001.
    pub frame_rate_numerator: i32,
    pub frame_rate_denominator: i32,
    /// Recorded picture inside the coded area, in Bayer samples (from `IAD1`); the whole coded area when absent.
    pub picture_window: CrxRect,
    /// Display size from the sample entry.
    pub display_size: CrxSize,
    /// Per-body colour trim (maker note tag 0x4034, nine values, 2048 = 1.0, row-major), or `None` when absent.
    pub color_adjust: Option<Vec<i16>>,
    /// The version text of the `CNCV` box, or `None`.
    pub compressor_version: Option<String>,
}

impl CrmVideoInfo {
    pub fn frame_rate(&self) -> f64 {
        if self.frame_rate_denominator == 0 {
            0.0
        } else {
            self.frame_rate_numerator as f64 / self.frame_rate_denominator as f64
        }
    }

    /// The picture window in the mosaic of a reduced decode, rounded outwards to whole 2 x 2 cells so the
    /// CFA phase is kept. Exact (no rounding) when offset and size are multiples of twice the scale.
    pub fn get_picture_window(&self, scale: CrxScale) -> CrxRect {
        let cell = 2 * scale as i32;
        let x0 = self.picture_window.x / cell * 2;
        let y0 = self.picture_window.y / cell * 2;
        let mut x1 = (self.picture_window.x + self.picture_window.width + cell - 1) / cell * 2;
        let mut y1 = (self.picture_window.y + self.picture_window.height + cell - 1) / cell * 2;
        let mosaic = self.stream.get_mosaic_size(scale);
        x1 = x1.min(mosaic.width);
        y1 = y1.min(mosaic.height);
        CrxRect::new(x0, y0, x1 - x0, y1 - y0)
    }
}

const MAX_MOOV_BYTES: i64 = 256 * 1024 * 1024;
const VENDOR_UUID: [u8; 16] = [
    0x85, 0xC0, 0xB6, 0x87, 0x82, 0x0F, 0x11, 0xE0, 0x81, 0x11, 0xF4, 0xCE, 0x46, 0x2B, 0x6A, 0x48,
];

/// Limit on the sample count a file may declare. The frame list itself only grows with the frames
/// that were found inside the file, so a false count costs no memory.
const MAX_DECLARED_FRAMES: i64 = 16_000_000;

/// Read-only view of a Cinema RAW Light file (ISO base media container with a `CRAW` video track).
/// Thread-safe: any number of threads may call [`read_frame`](Self::read_frame) at once (positional reads).
#[derive(Debug)]
pub struct CrmFile {
    handle: File,
    length: i64,
    frames: Vec<CrmFrameEntry>,
    video: CrmVideoInfo,
    path: PathBuf,
    max_frame_size: i32,
}

#[cfg(windows)]
fn open_for_random_access(path: &Path) -> std::io::Result<File> {
    use std::os::windows::fs::OpenOptionsExt;
    const FILE_FLAG_RANDOM_ACCESS: u32 = 0x1000_0000;
    const FILE_SHARE_READ: u32 = 1;
    std::fs::OpenOptions::new()
        .read(true)
        .share_mode(FILE_SHARE_READ)
        .custom_flags(FILE_FLAG_RANDOM_ACCESS)
        .open(path)
}

#[cfg(not(windows))]
fn open_for_random_access(path: &Path) -> std::io::Result<File> {
    File::open(path)
}

#[cfg(windows)]
fn read_at(file: &File, buffer: &mut [u8], offset: u64) -> std::io::Result<usize> {
    use std::os::windows::fs::FileExt;
    file.seek_read(buffer, offset)
}

#[cfg(not(windows))]
fn read_at(file: &File, buffer: &mut [u8], offset: u64) -> std::io::Result<usize> {
    use std::os::unix::fs::FileExt;
    file.read_at(buffer, offset)
}

/// One positional read that is repeated after an interruption (`RandomAccess.Read`).
fn read_once(file: &File, buffer: &mut [u8], offset: i64) -> std::io::Result<usize> {
    loop {
        match read_at(file, buffer, offset as u64) {
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            other => return other,
        }
    }
}

impl CrmFile {
    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn length(&self) -> i64 {
        self.length
    }

    pub fn video(&self) -> &CrmVideoInfo {
        &self.video
    }

    /// The readable frames (see [`frame_count`](Self::frame_count)).
    pub fn frames(&self) -> &[CrmFrameEntry] {
        &self.frames
    }

    /// Number of readable frames: those that lie completely inside the file.
    pub fn frame_count(&self) -> i32 {
        self.frames.len() as i32
    }

    /// Number of frames the sample tables declare.
    pub fn declared_frame_count(&self) -> i32 {
        self.video.declared_frame_count
    }

    /// True when the file ends before the last declared frame (an interrupted copy or recording): the
    /// frames 0 .. `frame_count` - 1 are complete and readable, the rest is missing.
    pub fn is_truncated(&self) -> bool {
        (self.frames.len() as i64) < self.video.declared_frame_count as i64
    }

    /// Size of the largest frame; a buffer of this size holds any frame of the file.
    pub fn max_frame_size(&self) -> i32 {
        self.max_frame_size
    }

    /// Opens a file. A file that was cut short after its index (the `moov` box precedes the frame
    /// data) still opens when at least one frame is complete: see [`is_truncated`](Self::is_truncated).
    /// Malformed files give [`CrxError::Format`].
    pub fn open(path: impl AsRef<Path>) -> Result<CrmFile, CrxError> {
        Self::open_with(path, false)
    }

    /// `require_complete` true: fail with [`CrxError::Format`] when any declared frame lies outside
    /// the file. False: keep the leading complete frames.
    pub fn open_with(path: impl AsRef<Path>, require_complete: bool) -> Result<CrmFile, CrxError> {
        let path = path.as_ref();
        let handle = open_for_random_access(path)?;
        let length = handle.metadata()?.len() as i64;
        let moov = read_moov(&handle, length)?;
        let (video, frames) = parse_moov(&moov, length, require_complete)?;
        let mut max = 0;
        for f in &frames {
            max = max.max(f.size);
        }
        Ok(CrmFile {
            handle,
            length,
            frames,
            video,
            path: path.to_path_buf(),
            max_frame_size: max,
        })
    }

    /// Reads compressed frame `index` into `destination`; returns its size.
    pub fn read_frame(&self, index: i32, destination: &mut [u8]) -> Result<i32, CrxError> {
        self.read_frame_cancellable(index, destination, &CancellationToken::none())
    }

    /// As [`read_frame`](Self::read_frame); the read is done in pieces of 1 MiB and `cancellation` is
    /// checked before each piece.
    pub fn read_frame_cancellable(
        &self,
        index: i32,
        destination: &mut [u8],
        cancellation: &CancellationToken,
    ) -> Result<i32, CrxError> {
        if index < 0 || index as usize >= self.frames.len() {
            return Err(CrxError::ArgumentOutOfRange(format!(
                "Frame {} is outside 0..{}.",
                index,
                self.frames.len() as i64 - 1
            )));
        }
        let f = self.frames[index as usize];
        if (destination.len() as i64) < f.size as i64 {
            return Err(CrxError::Argument(format!(
                "Destination holds {} bytes; frame {} needs {}.",
                destination.len(),
                index,
                f.size
            )));
        }
        let target = &mut destination[..f.size as usize];
        let mut done = 0usize;
        while done < target.len() {
            cancellation.check()?;
            let end = done + (target.len() - done).min(1 << 20);
            let n = read_once(&self.handle, &mut target[done..end], f.offset + done as i64)?;
            if n == 0 {
                return Err(CrxError::Format(format!(
                    "Frame {} is truncated: {} of {} bytes could be read.",
                    index, done, f.size
                )));
            }
            done += n;
        }
        Ok(f.size)
    }
}

// ---- container parsing -------------------------------------------------------------------

const fn four_cc(s: &[u8; 4]) -> u32 {
    ((s[0] as u32) << 24) | ((s[1] as u32) << 16) | ((s[2] as u32) << 8) | s[3] as u32
}

fn read_moov(handle: &File, length: i64) -> Result<Vec<u8>, CrxError> {
    let mut head = [0u8; 16];
    let mut pos: i64 = 0;
    while pos + 8 <= length {
        // Up to sixteen bytes; fewer only at the end of the file.
        let mut got = 0usize;
        while got < head.len() {
            let n = read_once(handle, &mut head[got..], pos + got as i64)?;
            if n == 0 {
                break;
            }
            got += n;
        }
        if got < 8 {
            break;
        }
        let mut size = be::u32(&head, 0) as i64;
        let box_type = be::u32(&head, 4);
        let mut header_size: i64 = 8;
        if size == 1 {
            if got < 16 {
                break;
            }
            let wide = be::u64(&head, 8);
            if wide > i64::MAX as u64 {
                return Err(CrxError::Format(format!(
                    "Box at offset {pos} has an invalid 64-bit size {wide}."
                )));
            }
            size = wide as i64;
            header_size = 16;
        } else if size == 0 {
            size = length - pos;
        }
        if size < header_size || size > length - pos {
            return Err(CrxError::Format(format!(
                "Box at offset {pos} has an invalid size {size}."
            )));
        }
        if box_type == four_cc(b"moov") {
            let payload = size - header_size;
            if payload > MAX_MOOV_BYTES {
                return Err(CrxError::Format(format!(
                    "The moov box is {payload} bytes, more than this reader accepts."
                )));
            }
            let mut moov = vec![0u8; payload as usize];
            let mut done = 0usize;
            while done < moov.len() {
                let n = read_once(handle, &mut moov[done..], pos + header_size + done as i64)?;
                if n == 0 {
                    return Err(CrxError::Format("The moov box is truncated.".to_string()));
                }
                done += n;
            }
            return Ok(moov);
        }
        pos += size;
    }
    Err(CrxError::Format(
        "No moov box found: not an ISO base media file, or truncated.".to_string(),
    ))
}

/// Parses the payload of a `moov` box into the video description and the list of readable frames.
pub(crate) fn parse_moov(
    moov: &[u8],
    file_length: i64,
    require_complete: bool,
) -> Result<(CrmVideoInfo, Vec<CrmFrameEntry>), CrxError> {
    let mut color_adjust: Option<Vec<i16>> = None;
    let mut compressor: Option<String> = None;
    let mut track: Option<(CrmVideoInfo, Vec<CrmFrameEntry>)> = None;

    let mut pos = 0usize;
    while let Some((box_type, body)) = try_next_box(moov, &mut pos) {
        if box_type == four_cc(b"uuid") && body.len() >= 16 && body[..16] == VENDOR_UUID {
            parse_vendor_box(&body[16..], &mut color_adjust, &mut compressor);
        } else if box_type == four_cc(b"trak") && track.is_none() {
            track = try_parse_track(body, file_length, require_complete)?;
        }
    }

    let Some((mut video, frames)) = track else {
        return Err(CrxError::Format(
            "No video track with a CRAW sample entry and a CMP1 box was found.".to_string(),
        ));
    };
    video.color_adjust = color_adjust;
    video.compressor_version = compressor;
    Ok((video, frames))
}

fn parse_vendor_box(
    body: &[u8],
    color_adjust: &mut Option<Vec<i16>>,
    compressor: &mut Option<String>,
) {
    let mut pos = 0usize;
    while let Some((box_type, child)) = try_next_box(body, &mut pos) {
        if box_type == four_cc(b"CNCV") {
            // ASCII decoding: bytes above 0x7F become '?'.
            let text: String = child
                .iter()
                .map(|&b| if b < 0x80 { b as char } else { '?' })
                .collect();
            *compressor = Some(text.trim_end_matches(['\0', ' ']).to_string());
        } else if box_type == four_cc(b"CMT3") {
            *color_adjust = try_read_color_adjust(child);
        }
    }
}

/// Reads tag 0x4034 (signed 16-bit values) from a TIFF-structured maker note.
pub(crate) fn try_read_color_adjust(tiff: &[u8]) -> Option<Vec<i16>> {
    if tiff.len() < 8 {
        return None;
    }
    let little = tiff[0] == b'I' && tiff[1] == b'I';
    let big = tiff[0] == b'M' && tiff[1] == b'M';
    if !little && !big {
        return None;
    }
    let length = tiff.len() as i64;
    let ifd = r32(tiff, 4, little) as i64;
    if ifd > length - 2 {
        return None;
    }
    let count = r16(tiff, ifd as usize, little) as i64;
    for i in 0..count {
        let entry = ifd + 2 + 12 * i;
        if entry + 12 > length {
            return None;
        }
        let e = entry as usize;
        if r16(tiff, e, little) != 0x4034 {
            continue;
        }
        let field_type = r16(tiff, e + 2, little);
        let n = r32(tiff, e + 4, little) as i64;
        if (field_type != 3 && field_type != 8) || !(9..=64).contains(&n) {
            return None;
        }
        let offset = r32(tiff, e + 8, little) as i64;
        if offset > length || offset + 2 * n > length {
            return None;
        }
        let mut values = vec![0i16; 9];
        for (k, value) in values.iter_mut().enumerate() {
            *value = r16(tiff, offset as usize + 2 * k, little) as i16;
        }
        return Some(values);
    }
    None
}

fn r16(s: &[u8], o: usize, little: bool) -> i32 {
    if little {
        s[o] as i32 | ((s[o + 1] as i32) << 8)
    } else {
        ((s[o] as i32) << 8) | s[o + 1] as i32
    }
}

fn r32(s: &[u8], o: usize, little: bool) -> u32 {
    if little {
        (s[o] as u32 | ((s[o + 1] as u32) << 8) | ((s[o + 2] as u32) << 16))
            | ((s[o + 3] as u32) << 24)
    } else {
        be::u32(s, o)
    }
}

/// `Ok(None)`: not a video track with a `CRAW` entry and a `CMP1` box (the C# returns false).
fn try_parse_track(
    trak: &[u8],
    file_length: i64,
    require_complete: bool,
) -> Result<Option<(CrmVideoInfo, Vec<CrmFrameEntry>)>, CrxError> {
    let Some(mdia) = try_find_box(trak, b"mdia") else {
        return Ok(None);
    };
    let Some(hdlr) = try_find_box(mdia, b"hdlr") else {
        return Ok(None);
    };
    if hdlr.len() < 12 || be::u32(hdlr, 8) != four_cc(b"vide") {
        return Ok(None);
    }
    let Some(mdhd) = try_find_box(mdia, b"mdhd") else {
        return Ok(None);
    };
    let Some(minf) = try_find_box(mdia, b"minf") else {
        return Ok(None);
    };
    let Some(stbl) = try_find_box(minf, b"stbl") else {
        return Ok(None);
    };
    let Some(stsd) = try_find_box(stbl, b"stsd") else {
        return Ok(None);
    };

    // Sample entry: version/flags, entry count, then entries (size, type, ...).
    if stsd.len() < 16 || be::u32(stsd, 12) != four_cc(b"CRAW") {
        return Ok(None);
    }
    let entry_size = be::u32(stsd, 8) as i64;
    if entry_size < 86 || 8 + entry_size > stsd.len() as i64 {
        return Err(CrxError::Format(
            "The CRAW sample entry is truncated.".to_string(),
        ));
    }
    let entry = &stsd[8..8 + entry_size as usize];
    let display = CrxSize::new(be::u16(entry, 32), be::u16(entry, 34));

    // Child boxes follow the 86-byte visual sample entry and two further 16-bit values.
    let mut cmp1: Option<&[u8]> = None;
    let mut cdi1: &[u8] = &[];
    for start in [90usize, 86] {
        if start >= entry.len() {
            continue;
        }
        let children = &entry[start..];
        if let Some(found) = try_find_box(children, b"CMP1") {
            cmp1 = Some(found);
            cdi1 = try_find_box(children, b"CDI1").unwrap_or(&[]);
            break;
        }
    }
    let Some(cmp1) = cmp1 else { return Ok(None) };
    let stream = CrxStreamInfo::parse(cmp1)?;

    let mut window = CrxRect::new(0, 0, stream.coded_width, stream.coded_height);
    // CDI1 is a full box: four bytes of version and flags precede its child IAD1.
    let iad1 = if cdi1.len() > 4 {
        try_find_box(&cdi1[4..], b"IAD1")
    } else {
        None
    };
    if let Some(iad1) = iad1 {
        if iad1.len() >= 24 {
            let (x0, y0, x1, y1) = (
                be::u16(iad1, 16),
                be::u16(iad1, 18),
                be::u16(iad1, 20),
                be::u16(iad1, 22),
            );
            if x1 >= x0 && y1 >= y0 && x1 < stream.coded_width && y1 < stream.coded_height {
                window = CrxRect::new(x0, y0, x1 - x0 + 1, y1 - y0 + 1);
            }
        }
    }

    // Timing.
    if mdhd.len() < 4 {
        return Err(CrxError::Format("The mdhd box is truncated.".to_string()));
    }
    let timescale_offset = if mdhd[0] == 1 { 20 } else { 12 };
    if mdhd.len() < timescale_offset + 4 {
        return Err(CrxError::Format("The mdhd box is truncated.".to_string()));
    }
    let timescale = be::u32(mdhd, timescale_offset) as i64;
    let mut sample_delta: i64 = 0;
    if let Some(stts) = try_find_box(stbl, b"stts") {
        if stts.len() >= 16 && be::u32(stts, 4) >= 1 {
            sample_delta = be::u32(stts, 12) as i64;
        }
    }

    let (frames, declared) = build_sample_table(
        stbl,
        file_length,
        stream.frame_header_size,
        require_complete,
    )?;
    let video = CrmVideoInfo {
        stream,
        frame_count: frames.len() as i32,
        declared_frame_count: declared,
        frame_rate_numerator: timescale.min(i32::MAX as i64) as i32,
        frame_rate_denominator: sample_delta.min(i32::MAX as i64) as i32,
        picture_window: window,
        display_size: display,
        color_adjust: None,
        compressor_version: None,
    };
    Ok(Some((video, frames)))
}

/// Builds the frame list from the sample tables. Memory use follows the frames that are really in
/// the file (each at least `min_frame_size` bytes), never the declared count. Returns the list and
/// the declared count.
fn build_sample_table(
    stbl: &[u8],
    file_length: i64,
    min_frame_size: i32,
    require_complete: bool,
) -> Result<(Vec<CrmFrameEntry>, i32), CrxError> {
    let stsz = match try_find_box(stbl, b"stsz") {
        Some(b) if b.len() >= 12 => b,
        _ => {
            return Err(CrxError::Format(
                "The video track has no stsz box.".to_string(),
            ))
        }
    };
    let stsc = match try_find_box(stbl, b"stsc") {
        Some(b) if b.len() >= 8 => b,
        _ => {
            return Err(CrxError::Format(
                "The video track has no stsc box.".to_string(),
            ))
        }
    };
    let (wide, chunk_offsets) = match try_find_box(stbl, b"co64") {
        Some(b) => (true, b),
        None => match try_find_box(stbl, b"stco") {
            Some(b) => (false, b),
            None => {
                return Err(CrxError::Format(
                    "The video track has no chunk offset box.".to_string(),
                ))
            }
        },
    };
    if chunk_offsets.len() < 8 {
        return Err(CrxError::Format(
            "The chunk offset box is truncated.".to_string(),
        ));
    }

    let fixed_size = be::u32(stsz, 4);
    let sample_count = be::u32(stsz, 8) as i64;
    if sample_count > MAX_DECLARED_FRAMES
        || (fixed_size == 0 && 12 + 4 * sample_count > stsz.len() as i64)
    {
        return Err(CrxError::Format(
            "The stsz box is truncated or implausibly large.".to_string(),
        ));
    }
    let chunk_count = be::u32(chunk_offsets, 4) as i64;
    let offset_size: i64 = if wide { 8 } else { 4 };
    if 8 + offset_size * chunk_count > chunk_offsets.len() as i64 {
        return Err(CrxError::Format(
            "The chunk offset box is truncated.".to_string(),
        ));
    }
    let run_count = be::u32(stsc, 4) as i64;
    if 8 + 12 * run_count > stsc.len() as i64 {
        return Err(CrxError::Format("The stsc box is truncated.".to_string()));
    }
    let declared_count = sample_count as i32;

    // The list grows only as frames are found inside the file.
    let mut frames: Vec<CrmFrameEntry> = Vec::with_capacity(sample_count.min(256) as usize);
    let mut sample: i64 = 0;
    let mut cut = false;
    let mut cut_message: Option<String> = None;
    let mut run: i64 = 0;
    while run < run_count && sample < sample_count && !cut {
        let first_chunk = be::u32(stsc, (8 + 12 * run) as usize) as i64;
        let per_chunk = be::u32(stsc, (12 + 12 * run) as usize) as i64;
        let next_first = if run + 1 < run_count {
            be::u32(stsc, (8 + 12 * (run + 1)) as usize) as i64
        } else {
            chunk_count + 1
        };
        if first_chunk < 1 || next_first < first_chunk || next_first > chunk_count + 1 {
            return Err(CrxError::Format(
                "The stsc box is inconsistent.".to_string(),
            ));
        }
        let mut chunk = first_chunk;
        while chunk < next_first && sample < sample_count && !cut {
            let o = (8 + (chunk - 1) * offset_size) as usize;
            // An offset beyond the file (including values of 2^63 and more) is handled below.
            let raw_offset: u64 = if wide {
                be::u64(chunk_offsets, o)
            } else {
                be::u32(chunk_offsets, o) as u64
            };
            let mut offset: i64 = if raw_offset > file_length as u64 {
                file_length
            } else {
                raw_offset as i64
            };
            let mut k: i64 = 0;
            while k < per_chunk && sample < sample_count {
                let size: i64 = if fixed_size != 0 {
                    fixed_size as i64
                } else {
                    be::u32(stsz, 12 + 4 * sample as usize) as i64
                };
                if size < min_frame_size as i64 || size > (i32::MAX - 4096) as i64 {
                    return Err(CrxError::Format(format!(
                        "Frame {sample} has an invalid size {size} (a frame holds at least its {min_frame_size}-byte header)."
                    )));
                }
                if raw_offset > file_length as u64 || size > file_length - offset {
                    cut = true;
                    let shown: u64 = if raw_offset > file_length as u64 {
                        raw_offset
                    } else {
                        offset as u64
                    };
                    cut_message = Some(format!(
                        "Frame {sample} (offset {shown}, size {size}) lies outside the file ({file_length} bytes): the file is truncated."
                    ));
                    break;
                }
                frames.push(CrmFrameEntry::new(offset, size as i32));
                sample += 1;
                offset += size;
                k += 1;
            }
            chunk += 1;
        }
        run += 1;
    }
    if cut {
        if require_complete || frames.is_empty() {
            return Err(CrxError::Format(cut_message.unwrap_or_default()));
        }
    } else if sample != sample_count {
        return Err(CrxError::Format(format!(
            "The sample tables describe {sample} of {sample_count} frames."
        )));
    }
    Ok((frames, declared_count))
}

fn try_find_box<'a>(parent: &'a [u8], name: &[u8; 4]) -> Option<&'a [u8]> {
    let wanted = four_cc(name);
    let mut pos = 0usize;
    while let Some((box_type, body)) = try_next_box(parent, &mut pos) {
        if box_type == wanted {
            return Some(body);
        }
    }
    None
}

fn try_next_box<'a>(parent: &'a [u8], pos: &mut usize) -> Option<(u32, &'a [u8])> {
    let length = parent.len() as i64;
    let at = *pos as i64;
    if at + 8 > length {
        return None;
    }
    let mut size = be::u32(parent, *pos) as i64;
    let box_type = be::u32(parent, *pos + 4);
    let mut header: i64 = 8;
    if size == 1 {
        if at + 16 > length {
            return None;
        }
        let wide = be::u64(parent, *pos + 8);
        if wide > i32::MAX as u64 {
            return None;
        }
        size = wide as i64;
        header = 16;
    } else if size == 0 {
        size = length - at;
    }
    if size < header || at + size > length {
        return None;
    }
    let body = &parent[(at + header) as usize..(at + size) as usize];
    *pos += size as usize;
    Some((box_type, body))
}
