//! Port of src/DoubleFish.Core/Metadata/JpegStillMetadata.cs.
//!
//! Carries the Exif, XMP and colour profile segments of a source JPEG over to an exported one.

use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom, Write};
use std::path::Path;

use super::{open_for_reading, read_exactly, read_u16_be, stream_length, throw_if_cancellation_requested, Error, Result};
use crate::CancellationToken;

const APP1: u8 = 0xe1;
const APP2: u8 = 0xe2;
const EXIF: &[u8] = b"Exif\0\0";
const XMP: &[u8] = b"http://ns.adobe.com/xap/1.0/\0";
const EXTENDED_XMP: &[u8] = b"http://ns.adobe.com/xmp/extension/\0";
const ICC: &[u8] = b"ICC_PROFILE\0";

/// Copies the Exif, XMP and (when `keep_color_profile` is set) colour profile segments of the
/// JPEG `source_path` into the encoded JPEG `jpeg_path`, which is `width` x `height` pixels. The
/// Exif block is rewritten for the new raster, with `encoded_thumbnail` (a JPEG) as its
/// thumbnail; `None` makes one from `jpeg_path` with ffmpeg. Does nothing when the source holds
/// none of these segments.
///
/// The entry point of this file. It runs ffmpeg, so it exists only with the `ffmpeg` feature
/// and fails with that module's error type. (`WriteAsync` in the C#; here it blocks.)
#[cfg(feature = "ffmpeg")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn write(
    tools: &crate::api::FFmpegToolPaths,
    source_path: &str,
    jpeg_path: &str,
    width: i32,
    height: i32,
    keep_color_profile: bool,
    encoded_thumbnail: Option<&[u8]>,
    cancellation_token: &CancellationToken,
) -> crate::ffmpeg::Result<()> {
    let source = read_source_segments(Path::new(source_path), keep_color_profile, cancellation_token)?;
    if source.is_empty() {
        return Ok(());
    }

    let mut metadata: Vec<u8> = Vec::new();
    let mut wrote_exif = false;
    for segment in &source {
        if segment.marker == APP1 && segment.data.starts_with(EXIF) {
            if wrote_exif {
                continue;
            }

            let created_thumbnail;
            let thumbnail: &[u8] = match encoded_thumbnail {
                Some(thumbnail) => thumbnail,
                None => {
                    created_thumbnail = create_thumbnail(tools, jpeg_path, cancellation_token)?;
                    &created_thumbnail
                }
            };
            let original_exif = &segment.data[EXIF.len()..];
            let rewritten = super::still_exif_writer::rewrite(original_exif, width, height, thumbnail)?;
            if let Some(mut rewritten) = rewritten.filter(|rewritten| !rewritten.is_empty()) {
                if EXIF.len() + rewritten.len() > usize::from(u16::MAX) - size_of::<u16>() {
                    // The C# takes the result as not null here; a null would be written as an
                    // empty block.
                    rewritten = super::still_exif_writer::rewrite(original_exif, width, height, &[])?.unwrap_or_default();
                }

                write_segment(&mut metadata, APP1, &rewritten, EXIF)?;
                wrote_exif = true;
            }
        } else {
            write_segment(&mut metadata, segment.marker, &segment.data, &[])?;
        }
    }

    if metadata.is_empty() {
        return Ok(());
    }

    throw_if_cancellation_requested(cancellation_token)?;
    let encoded = std::fs::read(jpeg_path)?;
    let insert_at = get_metadata_insert_offset(&encoded)? as usize;

    // `new FileStream(jpegPath, FileMode.Truncate, FileAccess.Write, FileShare.None)`: the file
    // must exist, and (on Windows) no other program may open it meanwhile.
    let mut options = std::fs::OpenOptions::new();
    options.write(true).truncate(true);
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        options.share_mode(0);
    }

    let mut output = options.open(jpeg_path)?;
    throw_if_cancellation_requested(cancellation_token)?;
    output.write_all(&encoded[..insert_at])?;
    throw_if_cancellation_requested(cancellation_token)?;
    output.write_all(&metadata)?;
    throw_if_cancellation_requested(cancellation_token)?;
    output.write_all(&encoded[insert_at..])?;
    output.flush()?;
    Ok(())
}

/// A small JPEG of the encoded picture (160 pixels wide) for the Exif block, made by ffmpeg.
/// Empty when ffmpeg fails: the Exif block then gets no thumbnail.
#[cfg(feature = "ffmpeg")]
fn create_thumbnail(
    tools: &crate::api::FFmpegToolPaths,
    jpeg_path: &str,
    cancellation_token: &CancellationToken,
) -> crate::ffmpeg::Result<Vec<u8>> {
    let arguments: Vec<String> = [
        "-hide_banner", "-loglevel", "error", "-nostdin", "-threads", "1", "-i", jpeg_path,
        "-vf", "scale=160:-1", "-frames:v", "1", "-c:v", "mjpeg", "-q:v", "3",
        "-pix_fmt", "yuvj422p", "-f", "image2pipe", "pipe:1",
    ]
    .iter()
    .map(|argument| (*argument).to_string())
    .collect();
    let thumbnail = crate::ffmpeg::ffmpeg_process::run_and_capture_output(&tools.ffmpeg_path, &arguments, cancellation_token)?;
    Ok(if thumbnail.exit_code == 0 { thumbnail.standard_output } else { Vec::new() })
}

/// One application segment of a JPEG file: its marker byte and its payload without the length.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Segment {
    marker: u8,
    data: Vec<u8>,
}

/// The Exif, XMP and extended XMP segments (APP1) of a JPEG file and, when `keep_color_profile`
/// is set, its ICC profile segments (APP2), in file order. Empty when the file is not a JPEG.
fn read_source_segments(source_path: &Path, keep_color_profile: bool, cancellation_token: &CancellationToken) -> Result<Vec<Segment>> {
    let mut segments = Vec::new();
    let mut file = open_for_reading(source_path)?;
    let length = stream_length(&mut file)?;
    file.seek(SeekFrom::Start(0))?;
    let mut stream = ByteStream { input: BufReader::with_capacity(65_536, file), position: 0 };
    if stream.read_byte()? != 0xff || stream.read_byte()? != 0xd8 {
        return Ok(segments);
    }

    while stream.read_byte()? == 0xff {
        throw_if_cancellation_requested(cancellation_token)?;
        let mut marker;
        loop {
            marker = stream.read_byte()?;
            if marker != 0xff {
                break;
            }
        }
        if marker < 0 || marker == 0xda || marker == 0xd9 {
            break;
        }

        // At the end of the file `read_byte` gives -1, which makes the length negative.
        let segment_length = (stream.read_byte()? << 8) | stream.read_byte()?;
        let payload_bytes = segment_length - 2;
        if payload_bytes < 0 || i64::from(payload_bytes) > length - stream.position {
            break;
        }

        if marker == i32::from(APP1) || (marker == i32::from(APP2) && keep_color_profile) {
            let mut data = vec![0_u8; payload_bytes as usize];
            read_exactly(&mut stream.input, &mut data)?;
            stream.position += i64::from(payload_bytes);
            let preserve = if marker == i32::from(APP1) {
                data.starts_with(EXIF) || data.starts_with(XMP) || data.starts_with(EXTENDED_XMP)
            } else {
                data.starts_with(ICC)
            };
            if preserve {
                segments.push(Segment { marker: marker as u8, data });
            }
        } else {
            stream.input.seek_relative(i64::from(payload_bytes))?;
            stream.position += i64::from(payload_bytes);
        }
    }

    Ok(segments)
}

/// A buffered file that counts where it is, with .NET's `Stream.ReadByte`.
struct ByteStream {
    input: BufReader<File>,
    position: i64,
}

impl ByteStream {
    /// `Stream.ReadByte`: the next byte, or -1 at the end of the file.
    fn read_byte(&mut self) -> Result<i32> {
        let mut byte = [0_u8; 1];
        loop {
            match self.input.read(&mut byte) {
                Ok(0) => return Ok(-1),
                Ok(_) => {
                    self.position += 1;
                    return Ok(i32::from(byte[0]));
                }
                Err(error) if error.kind() == std::io::ErrorKind::Interrupted => {}
                Err(error) => return Err(Error::Io(error)),
            }
        }
    }
}

/// Where in an encoded JPEG the metadata segments go: right after the start marker, or after the
/// JFIF segment when the file opens with one.
fn get_metadata_insert_offset(jpeg: &[u8]) -> Result<i32> {
    if jpeg.len() < 2 || jpeg[0] != 0xff || jpeg[1] != 0xd8 {
        return Err(Error::InvalidData("The encoded file is not a JPEG image.".to_string()));
    }

    // JFIF readers expect APP0 to be the first segment when present.
    if jpeg.len() >= 6 && jpeg[2] == 0xff && jpeg[3] == 0xe0 {
        let after_app0 = 4 + i32::from(read_u16_be(&jpeg[4..]));
        if after_app0 >= 6 && after_app0 as usize <= jpeg.len() {
            return Ok(after_app0);
        }
    }

    Ok(2)
}

/// Writes one segment: marker, length, then `identifier` and `data` (the C# default for
/// `identifier` is empty). A segment too long for the 16-bit length field is left out.
fn write_segment<W: Write + ?Sized>(output: &mut W, marker: u8, data: &[u8], identifier: &[u8]) -> Result<()> {
    let length = size_of::<u16>() + identifier.len() + data.len();
    if length > usize::from(u16::MAX) {
        return Ok(());
    }

    let mut header = [0xff, marker, 0, 0];
    header[2..].copy_from_slice(&(length as u16).to_be_bytes());
    output.write_all(&header)?;
    output.write_all(identifier)?;
    output.write_all(data)?;
    Ok(())
}

/// NOT ported from the C# (its tests reach this file only through the unported still export):
/// runs the functions above on a hand-built JPEG.
#[cfg(test)]
mod tests {
    use super::*;
    use crate::support::test_support::ScratchFolder;

    fn segment(marker: u8, payload: &[u8]) -> Vec<u8> {
        let mut bytes = vec![0xff, marker];
        bytes.extend_from_slice(&((payload.len() + 2) as u16).to_be_bytes());
        bytes.extend_from_slice(payload);
        bytes
    }

    #[test]
    fn source_segments_are_read_and_written_back_in_order() {
        let folder = ScratchFolder::new("jpeg-still-metadata");
        let path = folder.path_of("source.jpg");
        let exif = [EXIF, b"II*\0tiff"].concat();
        let xmp = [XMP, b"<x:xmpmeta/>"].concat();
        let icc = [ICC, b"\x01\x01profile"].concat();
        let jfif = segment(0xe0, b"JFIF\0\x01\x02\0\0\x01\0\x01\0\0");
        let jpeg = [
            &[0xff, 0xd8][..],
            &jfif,
            &segment(APP1, &exif),
            &segment(APP1, b"something else"),
            &segment(0xdb, &[0; 65]),
            &segment(APP2, &icc),
            &segment(APP1, &xmp),
            &[0xff, 0xda, 0, 2, 1, 2, 3, 0xff, 0xd9],
        ]
        .concat();
        std::fs::write(&path, &jpeg).unwrap();
        let none = CancellationToken::none();

        let with_profile = read_source_segments(&path, true, &none).unwrap();
        let without_profile = read_source_segments(&path, false, &none).unwrap();

        let exif_segment = Segment { marker: APP1, data: exif.clone() };
        let xmp_segment = Segment { marker: APP1, data: xmp.clone() };
        assert_eq!(vec![exif_segment.clone(), Segment { marker: APP2, data: icc }, xmp_segment.clone()], with_profile);
        assert_eq!(vec![exif_segment, xmp_segment], without_profile);

        assert_eq!(2 + jfif.len() as i32, get_metadata_insert_offset(&jpeg).unwrap());
        assert_eq!(2, get_metadata_insert_offset(&[0xff, 0xd8, 0xff, 0xdb, 0, 2]).unwrap());
        assert!(matches!(get_metadata_insert_offset(b"GIF89a"), Err(Error::InvalidData(_))));

        let mut output = Vec::new();
        write_segment(&mut output, APP1, b"II*\0tiff", EXIF).unwrap();
        write_segment(&mut output, APP1, &vec![0; 65_534], &[]).unwrap(); // too long: left out
        assert_eq!(segment(APP1, &exif), output);

        std::fs::write(&path, b"not a jpeg").unwrap();
        assert!(read_source_segments(&path, true, &none).unwrap().is_empty());
    }
}
