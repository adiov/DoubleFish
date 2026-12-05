//! Port of src/DoubleFish.Core/Calibration/ClipThumbnailReader.cs.
//!
//! Fetches the small thumbnail JPEG that the camera embeds in a clip, because that picture's Exif
//! data is where the camera puts the lens calibration.
//!
//! **Where it is.** An MP4 file is a tree of boxes (see `metadata::box_header`). The thumbnail is at
//!
//! ```text
//! moov / uuid (camera maker's metadata container) / CNTH / CNDA   = the JPEG
//! ```
//!
//! and in some files at `moov / udta / CNTH / CNDA`.
//!
//! **The variant without a thumbnail.** Cinema RAW Light clips keep the same Exif directories as
//! separate boxes in the maker's container instead ([`try_read_exif_directory_boxes`]); the
//! calibration tries that place when there is no thumbnail.
//!
//! **No bulk reading.** Clips are many gigabytes. The reader looks at box headers only and seeks
//! from one to the next; the single payload it loads is the thumbnail itself, a few tens of
//! kilobytes (and it refuses anything larger than [`MAX_THUMBNAIL_SIZE_BYTES`]).

use std::io::{Read, Seek, SeekFrom};

use super::{Error, Result};
use crate::api::CanonLog3Mp4Gamut;
use crate::metadata::box_header::BoxHeader;
use crate::metadata::box_parser;
use crate::CancellationToken;

/// What the steps inside this file fail with: the `metadata` error has the cases the C# tells
/// apart here (`InvalidDataException` from the box parser, `EndOfStreamException`, other file
/// errors, cancellation).
type ReadError = crate::metadata::Error;
type ReadResult<T> = std::result::Result<T, ReadError>;

/// Box type of the movie header tree.
const MOVIE_BOX_TYPE: &str = "moov";

/// Box type of a vendor extension box; its payload starts with a 16-byte identifier.
const EXTENSION_BOX_TYPE: &str = "uuid";

/// Box type of the standard "user data" container.
const USER_DATA_BOX_TYPE: &str = "udta";

/// Box type of the thumbnail container.
const THUMBNAIL_CONTAINER_BOX_TYPE: &str = "CNTH";

/// Box type of the thumbnail picture data.
const THUMBNAIL_DATA_BOX_TYPE: &str = "CNDA";

/// Box type of the main Exif directory stored as a box of its own (camera model).
const MAIN_DIRECTORY_BOX_TYPE: &str = "CMT1";

/// Box type of the Exif sub-directory stored as a box of its own (lens model).
const EXIF_DIRECTORY_BOX_TYPE: &str = "CMT2";

/// Box type of the maker note directory stored as a box of its own (lens data block, sensor area).
const MAKER_NOTE_DIRECTORY_BOX_TYPE: &str = "CMT3";

/// An Exif directory box larger than this is not loaded. Real ones are 0.5 to 5 kB; the limit
/// only stops a damaged size field from causing a huge read.
pub(crate) const MAX_DIRECTORY_BOX_SIZE_BYTES: i32 = 1024 * 1024;

/// Length of the identifier at the start of a `uuid` box's payload.
const EXTENSION_IDENTIFIER_SIZE_BYTES: usize = 16;

/// A thumbnail larger than this is not loaded. Real ones are 10 to 70 kB; the limit only stops a
/// damaged size field from causing a huge read.
pub(crate) const MAX_THUMBNAIL_SIZE_BYTES: i32 = 8 * 1024 * 1024;

/// A container with more child boxes than this is treated as damaged. It bounds the work done on
/// hostile input; real files have a handful.
const MAX_BOXES_PER_CONTAINER: i32 = 100_000;

/// Identifier of the camera maker's metadata container (85c0b687-820f-11e0-8111-f4ce462b6a48),
/// as the 16 bytes stored in the file.
const CAMERA_METADATA_CONTAINER_IDENTIFIER: [u8; EXTENSION_IDENTIFIER_SIZE_BYTES] =
    [0x85, 0xC0, 0xB6, 0x87, 0x82, 0x0F, 0x11, 0xE0, 0x81, 0x11, 0xF4, 0xCE, 0x46, 0x2B, 0x6A, 0x48];

/// The Exif directories of a clip that stores them as separate boxes. Each value is a complete
/// TIFF structure.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct ExifDirectoryBoxes {
    /// The main directory (camera model), or `None` when the box is missing.
    pub(crate) main_directory_tiff: Option<Vec<u8>>,
    /// The Exif directory (lens model), or `None` when the box is missing.
    pub(crate) exif_directory_tiff: Option<Vec<u8>>,
    /// The maker note directory (lens data block, sensor area).
    pub(crate) maker_note_directory_tiff: Vec<u8>,
}

/// Finds and loads the thumbnail JPEG.
///
/// * `file`: a seekable stream over the clip; its position is changed.
/// * `notes`: receives a readable reason when no thumbnail is returned.
/// * `cancellation_token`: stops the read.
///
/// Returns the JPEG bytes, or `None` when the file has none or is not a well-formed MP4.
/// [`Error::Io`] when the file could not be read, [`Error::Cancelled`] when the token was cancelled.
pub(crate) fn try_read<S: Read + Seek + ?Sized>(
    file: &mut S,
    notes: &mut Vec<String>,
    cancellation_token: &CancellationToken,
) -> Result<Option<Vec<u8>>> {
    match read_thumbnail(file, notes, cancellation_token) {
        Ok(jpeg) => Ok(jpeg),
        Err(ReadError::InvalidData(message)) => {
            notes.push(format!("The file's box structure is damaged, so its metadata could not be read: {message}"));
            Ok(None)
        }
        Err(ReadError::EndOfStream(_)) => {
            notes.push("The file ends in the middle of its metadata, so the metadata could not be read.".to_string());
            Ok(None)
        }
        Err(error) => Err(to_calibration_error(error)),
    }
}

fn read_thumbnail<S: Read + Seek + ?Sized>(
    file: &mut S,
    notes: &mut Vec<String>,
    cancellation_token: &CancellationToken,
) -> ReadResult<Option<Vec<u8>>> {
    let file_length = stream_length(file)?;
    let Some(movie) = find_child(file, 0, file_length, MOVIE_BOX_TYPE, cancellation_token)? else {
        notes.push(
            "The file has no movie header (moov box); it is not an MP4/MOV clip this program can read metadata from."
                .to_string(),
        );
        return Ok(None);
    };

    let (thumbnail_container, has_camera_container) = find_thumbnail_container(file, movie, cancellation_token)?;
    let Some(thumbnail_container) = thumbnail_container else {
        notes.push(
            if has_camera_container {
                "The clip's camera metadata container holds no thumbnail picture, so no lens data was found in it."
            } else {
                "The clip carries no camera metadata container, so it has no lens data."
            }
            .to_string(),
        );
        return Ok(None);
    };

    let thumbnail = find_child(
        file,
        thumbnail_container.payload_offset(),
        thumbnail_container.end_offset(),
        THUMBNAIL_DATA_BOX_TYPE,
        cancellation_token,
    )?;
    let Some(thumbnail) = thumbnail else {
        notes.push("The clip's camera metadata has no embedded thumbnail, so it has no lens data.".to_string());
        return Ok(None);
    };

    let thumbnail_size_bytes = thumbnail.payload_size_bytes();
    if thumbnail_size_bytes > i64::from(MAX_THUMBNAIL_SIZE_BYTES) {
        notes.push(format!(
            "The clip's embedded thumbnail claims {thumbnail_size_bytes} bytes, more than the {MAX_THUMBNAIL_SIZE_BYTES} this program accepts; it is ignored."
        ));
        return Ok(None);
    }

    let mut jpeg = vec![0_u8; thumbnail_size_bytes as usize];
    set_position(file, thumbnail.payload_offset())?;
    read_exactly(file, &mut jpeg, cancellation_token)?;
    Ok(Some(jpeg))
}

/// Finds and loads the Exif directory boxes of the container variant that has no thumbnail
/// picture (Cinema RAW Light clips, file type "crx "):
///
/// ```text
/// moov / uuid (camera maker's metadata container) / CMT1   main directory (camera model)
///                                                 / CMT2   Exif directory (lens model)
///                                                 / CMT3   maker note directory (lens data block, sensor area)
/// ```
///
/// Each payload is a complete TIFF structure of its own (byte order mark, first directory at
/// offset 8, value positions counted from the start of that payload), a few kilobytes long.
///
/// * `file`: a seekable stream over the clip; its position is changed.
/// * `cancellation_token`: stops the read.
///
/// Returns the payloads, or `None` when the file has no such boxes (at least the maker note
/// directory must be there) or its box structure is damaged. No note is written: the caller has
/// already been told by [`try_read`] why the usual place was empty.
/// [`Error::Io`] when the file could not be read, [`Error::Cancelled`] when the token was cancelled.
pub(crate) fn try_read_exif_directory_boxes<S: Read + Seek + ?Sized>(
    file: &mut S,
    cancellation_token: &CancellationToken,
) -> Result<Option<ExifDirectoryBoxes>> {
    match read_exif_directory_boxes(file, cancellation_token) {
        Ok(boxes) => Ok(boxes),
        Err(ReadError::InvalidData(_) | ReadError::EndOfStream(_)) => Ok(None),
        Err(error) => Err(to_calibration_error(error)),
    }
}

fn read_exif_directory_boxes<S: Read + Seek + ?Sized>(
    file: &mut S,
    cancellation_token: &CancellationToken,
) -> ReadResult<Option<ExifDirectoryBoxes>> {
    let file_length = stream_length(file)?;
    let Some(movie) = find_child(file, 0, file_length, MOVIE_BOX_TYPE, cancellation_token)? else {
        return Ok(None);
    };

    let (maker_note_box, container) =
        find_in_camera_containers(file, movie, MAKER_NOTE_DIRECTORY_BOX_TYPE, cancellation_token)?;
    let (Some(maker_note_box), Some(container)) = (maker_note_box, container) else {
        return Ok(None);
    };

    let children_start = container.payload_offset() + EXTENSION_IDENTIFIER_SIZE_BYTES as i64;
    let children_end = container.end_offset();
    let main_box = find_child(file, children_start, children_end, MAIN_DIRECTORY_BOX_TYPE, cancellation_token)?;
    let exif_box = find_child(file, children_start, children_end, EXIF_DIRECTORY_BOX_TYPE, cancellation_token)?;

    let Some(maker_note) = load_small_payload(file, Some(maker_note_box), cancellation_token)? else {
        return Ok(None);
    };

    Ok(Some(ExifDirectoryBoxes {
        main_directory_tiff: load_small_payload(file, main_box, cancellation_token)?,
        exif_directory_tiff: load_small_payload(file, exif_box, cancellation_token)?,
        maker_note_directory_tiff: maker_note,
    }))
}

/// Checks the recorded profile in the camera's movie options. `require_xfvc_cinema_gamut` is
/// false by default in the C#.
pub(crate) fn has_canon_log3_profile<S: Read + Seek + ?Sized>(
    file: &mut S,
    cancellation_token: &CancellationToken,
    require_xfvc_cinema_gamut: bool,
) -> Result<bool> {
    let (has_log3, has_cinema_gamut, _) = read_canon_log3_profile(file, cancellation_token, require_xfvc_cinema_gamut, false)?;
    Ok(has_log3 && (!require_xfvc_cinema_gamut || has_cinema_gamut))
}

/// The recorded Canon Log 3 profile of a clip as `(has_log3, has_cinema_gamut, mp4_gamut)`.
/// `require_xfvc_brand` and `read_full_range_gamut` are false by default in the C#.
pub(crate) fn read_canon_log3_profile<S: Read + Seek + ?Sized>(
    file: &mut S,
    cancellation_token: &CancellationToken,
    require_xfvc_brand: bool,
    read_full_range_gamut: bool,
) -> Result<(bool, bool, Option<CanonLog3Mp4Gamut>)> {
    let mut has_log3 = false;
    match read_canon_log3_profile_steps(file, cancellation_token, require_xfvc_brand, read_full_range_gamut, &mut has_log3) {
        Ok(profile) => Ok(profile),
        Err(ReadError::InvalidData(_) | ReadError::EndOfStream(_)) => Ok((has_log3, false, None)),
        Err(error) => Err(to_calibration_error(error)),
    }
}

fn read_canon_log3_profile_steps<S: Read + Seek + ?Sized>(
    file: &mut S,
    cancellation_token: &CancellationToken,
    require_xfvc_brand: bool,
    read_full_range_gamut: bool,
    has_log3: &mut bool,
) -> ReadResult<(bool, bool, Option<CanonLog3Mp4Gamut>)> {
    const NOTHING: (bool, bool, Option<CanonLog3Mp4Gamut>) = (false, false, None);

    if require_xfvc_brand {
        let file_length = stream_length(file)?;
        let Some(file_type) = find_child(file, 0, file_length, "ftyp", cancellation_token)? else {
            return Ok(NOTHING);
        };
        if file_type.payload_size_bytes() < 8 {
            return Ok(NOTHING);
        }

        let mut brand = [0_u8; 4];
        set_position(file, file_type.payload_offset())?;
        read_exactly(file, &mut brand, cancellation_token)?;
        if &brand != b"XFVC" {
            return Ok(NOTHING);
        }
    }

    let file_length = stream_length(file)?;
    let Some(movie) = find_child(file, 0, file_length, MOVIE_BOX_TYPE, cancellation_token)? else {
        return Ok(NOTHING);
    };

    let (options, _) = find_in_camera_containers(file, movie, "CNOP", cancellation_token)?;
    let Some(container) = options else {
        return Ok(NOTHING);
    };

    *has_log3 = has_movie_option(file, container, "CNLG", 3, cancellation_token)?;
    let has_cinema_gamut = *has_log3 && has_movie_option(file, container, "CNLC", 1, cancellation_token)?;
    let mp4_gamut = if *has_log3 && !has_cinema_gamut && read_full_range_gamut {
        read_canon_log3_mp4_gamut(file, movie, cancellation_token)?
    } else {
        None
    };
    Ok((*has_log3, has_cinema_gamut, mp4_gamut))
}

/// The local function `HasMovieOptionAsync` of the C# `ReadCanonLog3ProfileAsync`.
fn has_movie_option<S: Read + Seek + ?Sized>(
    file: &mut S,
    container: BoxHeader,
    r#type: &str,
    value: u32,
    cancellation_token: &CancellationToken,
) -> ReadResult<bool> {
    let option = find_child(file, container.payload_offset(), container.end_offset(), r#type, cancellation_token)?;
    let Some(option) = option.filter(|option| option.payload_size_bytes() == 8) else {
        return Ok(false);
    };

    let mut payload = [0_u8; 8];
    set_position(file, option.payload_offset())?;
    read_exactly(file, &mut payload, cancellation_token)?;
    Ok(read_u32_be(&payload) == 1 && read_u32_be(&payload[4..]) == value)
}

fn read_canon_log3_mp4_gamut<S: Read + Seek + ?Sized>(
    file: &mut S,
    movie: BoxHeader,
    cancellation_token: &CancellationToken,
) -> ReadResult<Option<CanonLog3Mp4Gamut>> {
    // The local function `ChildAsync` of the C#.
    fn child<S: Read + Seek + ?Sized>(
        file: &mut S,
        parent: BoxHeader,
        r#type: &str,
        cancellation_token: &CancellationToken,
    ) -> ReadResult<Option<BoxHeader>> {
        find_child(file, parent.payload_offset(), parent.end_offset(), r#type, cancellation_token)
    }

    let mut video: Option<BoxHeader> = None;
    let mut fields = [0_u8; 12];
    let mut next_track = movie.payload_offset();
    while let Some(track) = find_child(file, next_track, movie.end_offset(), "trak", cancellation_token)? {
        next_track = track.end_offset();
        let Some(media) = child(file, track, "mdia", cancellation_token)? else {
            continue;
        };
        let Some(handler) = child(file, media, "hdlr", cancellation_token)?.filter(|handler| handler.payload_size_bytes() >= 12)
        else {
            continue;
        };

        set_position(file, handler.payload_offset())?;
        read_exactly(file, &mut fields, cancellation_token)?;
        if &fields[8..12] != b"vide" {
            continue;
        }
        if video.is_some() {
            return Ok(None);
        }
        video = Some(media);
    }

    let Some(video_media) = video else {
        return Ok(None);
    };
    let Some(media_info) = child(file, video_media, "minf", cancellation_token)? else {
        return Ok(None);
    };
    let Some(sample_table) = child(file, media_info, "stbl", cancellation_token)? else {
        return Ok(None);
    };
    let Some(descriptions) =
        child(file, sample_table, "stsd", cancellation_token)?.filter(|descriptions| descriptions.payload_size_bytes() >= 8)
    else {
        return Ok(None);
    };

    // The stock source classifier reads the MP4 sample description's nclx.
    // A single HEVC sample entry ties that metadata to the source picture.
    set_position(file, descriptions.payload_offset())?;
    read_exactly(file, &mut fields[..8], cancellation_token)?;
    const VISUAL_SAMPLE_ENTRY_HEADER_SIZE: i64 = 78;
    if read_u32_be(&fields[4..8]) != 1 {
        return Ok(None);
    }
    let Some(sample) =
        find_child(file, descriptions.payload_offset() + 8, descriptions.end_offset(), "hvc1", cancellation_token)?
            .filter(|sample| sample.payload_size_bytes() >= VISUAL_SAMPLE_ENTRY_HEADER_SIZE)
    else {
        return Ok(None);
    };
    if sample.offset != descriptions.payload_offset() + 8 || sample.end_offset() != descriptions.end_offset() {
        return Ok(None);
    }
    let Some(color) = find_child(
        file,
        sample.payload_offset() + VISUAL_SAMPLE_ENTRY_HEADER_SIZE,
        sample.end_offset(),
        "colr",
        cancellation_token,
    )?
    .filter(|color| color.payload_size_bytes() == 11) else {
        return Ok(None);
    };
    if find_child(file, color.end_offset(), sample.end_offset(), "colr", cancellation_token)?.is_some() {
        return Ok(None);
    }

    set_position(file, color.payload_offset())?;
    read_exactly(file, &mut fields[..11], cancellation_token)?;
    if &fields[0..4] != b"nclx" || fields[10] != 0x80 || read_u16_be(&fields[6..8]) != 2 {
        return Ok(None);
    }

    let primaries = read_u16_be(&fields[4..6]);
    let matrix = read_u16_be(&fields[8..10]);
    Ok(match (primaries, matrix) {
        (1, 1) => Some(CanonLog3Mp4Gamut::Bt709),
        (9, 9) => Some(CanonLog3Mp4Gamut::Bt2020),
        _ => None,
    })
}

/// The payload of a box, or `None` when the box is absent or implausibly large for an Exif directory.
fn load_small_payload<S: Read + Seek + ?Sized>(
    file: &mut S,
    r#box: Option<BoxHeader>,
    cancellation_token: &CancellationToken,
) -> ReadResult<Option<Vec<u8>>> {
    let Some(header) = r#box.filter(|header| header.payload_size_bytes() <= i64::from(MAX_DIRECTORY_BOX_SIZE_BYTES)) else {
        return Ok(None);
    };

    let mut payload = vec![0_u8; header.payload_size_bytes() as usize];
    set_position(file, header.payload_offset())?;
    read_exactly(file, &mut payload, cancellation_token)?;
    Ok(Some(payload))
}

/// Looks for the thumbnail container in the two places cameras put it, and says whether the file
/// has a camera metadata container at all (for the wording of the note when there is no
/// thumbnail). Returns `(thumbnail_container, has_camera_container)`.
fn find_thumbnail_container<S: Read + Seek + ?Sized>(
    file: &mut S,
    movie: BoxHeader,
    cancellation_token: &CancellationToken,
) -> ReadResult<(Option<BoxHeader>, bool)> {
    // First choice: inside the maker's uuid container.
    let (inside_extension, container) =
        find_in_camera_containers(file, movie, THUMBNAIL_CONTAINER_BOX_TYPE, cancellation_token)?;
    if inside_extension.is_some() {
        return Ok((inside_extension, true));
    }

    // Second choice: inside the standard user data box.
    let user_data = find_child(file, movie.payload_offset(), movie.end_offset(), USER_DATA_BOX_TYPE, cancellation_token)?;
    let Some(user_data) = user_data else {
        return Ok((None, container.is_some()));
    };

    let inside_user_data = find_child(
        file,
        user_data.payload_offset(),
        user_data.end_offset(),
        THUMBNAIL_CONTAINER_BOX_TYPE,
        cancellation_token,
    )?;
    Ok((inside_user_data, container.is_some()))
}

/// Searches the camera maker's metadata containers of a movie box for a child box of the given
/// type. A moov box can hold several uuid boxes, so each is checked for the maker's identifier.
///
/// Returns `(child, container)`: the child and the container it was found in. When no container
/// holds such a child, the child is `None` and the container is the last camera container seen
/// (`None` when the file has none).
fn find_in_camera_containers<S: Read + Seek + ?Sized>(
    file: &mut S,
    movie: BoxHeader,
    child_type: &str,
    cancellation_token: &CancellationToken,
) -> ReadResult<(Option<BoxHeader>, Option<BoxHeader>)> {
    let mut last_camera_container = None;
    let mut search_from = movie.payload_offset();
    while let Some(extension) = find_child(file, search_from, movie.end_offset(), EXTENSION_BOX_TYPE, cancellation_token)? {
        search_from = extension.end_offset();
        if extension.payload_size_bytes() < EXTENSION_IDENTIFIER_SIZE_BYTES as i64 {
            continue;
        }

        let mut identifier = [0_u8; EXTENSION_IDENTIFIER_SIZE_BYTES];
        set_position(file, extension.payload_offset())?;
        read_exactly(file, &mut identifier, cancellation_token)?;
        if identifier != CAMERA_METADATA_CONTAINER_IDENTIFIER {
            continue;
        }

        last_camera_container = Some(extension);
        let child = find_child(
            file,
            extension.payload_offset() + EXTENSION_IDENTIFIER_SIZE_BYTES as i64,
            extension.end_offset(),
            child_type,
            cancellation_token,
        )?;
        if child.is_some() {
            return Ok((child, Some(extension)));
        }
    }

    Ok((None, last_camera_container))
}

/// Walks the boxes stored back to back between two file positions, reading only their headers,
/// and returns the first one of the wanted type.
///
/// `ReadError::InvalidData` when a box header is truncated or its size does not fit the range.
fn find_child<S: Read + Seek + ?Sized>(
    file: &mut S,
    start_offset: i64,
    end_offset: i64,
    r#type: &str,
    cancellation_token: &CancellationToken,
) -> ReadResult<Option<BoxHeader>> {
    let mut header_bytes = [0_u8; box_parser::LARGE_HEADER_SIZE_BYTES as usize];
    let mut offset = start_offset;
    let mut boxes_seen = 0;

    // Trailing bytes too few to form a header are padding, not a box.
    while end_offset - offset >= i64::from(box_parser::COMPACT_HEADER_SIZE_BYTES) {
        throw_if_cancellation_requested(cancellation_token)?;
        boxes_seen += 1;
        if boxes_seen > MAX_BOXES_PER_CONTAINER {
            return Err(ReadError::InvalidData("A container holds an implausible number of boxes.".to_string()));
        }

        set_position(file, offset)?;
        let wanted = i64::from(box_parser::LARGE_HEADER_SIZE_BYTES).min(end_offset - offset) as usize;
        let bytes_read = read_at_least(file, &mut header_bytes[..wanted])?;

        // `parse_header` guarantees the box is at least as long as its header
        // and ends inside the range, so the offset always moves forward.
        let r#box = box_parser::parse_header(&header_bytes[..bytes_read], offset, end_offset)?;
        if r#box.box_type == r#type {
            return Ok(Some(r#box));
        }

        offset = r#box.end_offset();
    }

    Ok(None)
}

/// What leaves this file when a step fails with something the C# does not catch.
fn to_calibration_error(error: ReadError) -> Error {
    match error {
        ReadError::Cancelled => Error::Cancelled,
        ReadError::Io(error) => Error::Io(error),
        other => Error::invalid_data(other.to_string()),
    }
}

/// `CancellationToken.ThrowIfCancellationRequested`.
fn throw_if_cancellation_requested(cancellation_token: &CancellationToken) -> ReadResult<()> {
    if cancellation_token.is_cancellation_requested() { Err(ReadError::Cancelled) } else { Ok(()) }
}

/// `Stream.Length`. Leaves the position at the end; every caller sets the position before it reads.
fn stream_length<S: Seek + ?Sized>(stream: &mut S) -> ReadResult<i64> {
    Ok(stream.seek(SeekFrom::End(0))? as i64)
}

/// `Stream.Position = position`.
fn set_position<S: Seek + ?Sized>(stream: &mut S, position: i64) -> ReadResult<()> {
    let position = u64::try_from(position)
        .map_err(|_| ReadError::ArgumentOutOfRange("Non-negative number required. (Parameter 'value')".to_string()))?;
    stream.seek(SeekFrom::Start(position))?;
    Ok(())
}

/// `Stream.ReadExactlyAsync`: fills the whole buffer, or fails with `ReadError::EndOfStream` when
/// the stream ends first.
fn read_exactly<S: Read + ?Sized>(
    stream: &mut S,
    buffer: &mut [u8],
    cancellation_token: &CancellationToken,
) -> ReadResult<()> {
    throw_if_cancellation_requested(cancellation_token)?;
    if read_at_least(stream, buffer)? < buffer.len() {
        return Err(ReadError::EndOfStream("Unable to read beyond the end of the stream.".to_string()));
    }

    Ok(())
}

/// `Stream.ReadAtLeastAsync(buffer, buffer.Length, throwOnEndOfStream: false)`: fills the buffer
/// unless the stream ends first, and returns the number of bytes read.
fn read_at_least<S: Read + ?Sized>(stream: &mut S, buffer: &mut [u8]) -> ReadResult<usize> {
    let mut bytes_read = 0;
    while bytes_read < buffer.len() {
        match stream.read(&mut buffer[bytes_read..]) {
            Ok(0) => break,
            Ok(count) => bytes_read += count,
            Err(error) if error.kind() == std::io::ErrorKind::Interrupted => {}
            Err(error) => return Err(ReadError::Io(error)),
        }
    }

    Ok(bytes_read)
}

fn read_u16_be(bytes: &[u8]) -> u16 {
    u16::from_be_bytes([bytes[0], bytes[1]])
}

fn read_u32_be(bytes: &[u8]) -> u32 {
    u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
}
