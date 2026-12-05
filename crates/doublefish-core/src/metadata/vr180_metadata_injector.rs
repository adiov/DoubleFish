//! Port of src/DoubleFish.Core/Metadata/Vr180MetadataInjector.cs.
//!
//! Marks a finished video file as VR180 by adding the two boxes of the public Spherical Video V2
//! specification to its video track: `st3d` (stereo layout: left-right) and `sv3d` (projection:
//! equirectangular, cropped to the front 180 degrees). Players use them to show the file in 3D on
//! a half sphere without the user choosing a mode by hand.
//!
//! How the file is changed depends on where its index (`moov`) sits:
//! * `moov` is the last box (the normal encoder output): only the tail of the file is rewritten,
//!   in place. Cheap even for huge files.
//! * anything follows `moov` (for example "faststart" files, where the media data comes after
//!   it): the file is stream-copied into a temporary file next to it with the new `moov` and
//!   corrected chunk offsets, and that file then replaces the original. This costs one full copy,
//!   so exporters should inject BEFORE any faststart step, or not use faststart.
//!
//! The media data (`mdat`) is never loaded into memory.

use std::ffi::OsString;
use std::fs::File;
use std::io::{Read, Seek, Write};
use std::path::{Path, PathBuf};

use super::movie_file_layout::MovieFileLayout;
use super::spherical_video_metadata::StereoLayout;
use super::{
    box_parser, movie_box_editor, movie_box_navigator, open_for_reading, open_for_rewriting, read_u32_be, set_length,
    set_position, spherical_video_boxes, stream_length, Error, Result,
};
use crate::api::VideoOutputLayout;

/// Suffix of the temporary file written next to the original when the whole file must be copied.
pub(crate) const TEMPORARY_FILE_SUFFIX: &str = ".vr180-tmp";

const COPY_BUFFER_SIZE_BYTES: usize = 1 << 20;

/// Read an FFmpeg fragmented MP4 initialization segment and mark its video as left-right
/// VR180. The next byte in `input` starts the media fragments. Use with an empty movie
/// index, moof-relative fragment offsets, and no absolute trailer index; this permits
/// forwarding the remaining bytes unchanged even though the initialization grows.
pub fn read_vr180_stream_init(input: &mut impl Read) -> Result<Vec<u8>> {
    const MAX_INIT: usize = 1 << 20;
    let mut init = Vec::new();
    loop {
        let mut header = [0; 16];
        input.read_exact(&mut header[..8])?;
        let header_len = match read_u32_be(&header) {
            0 => return Err(Error::InvalidData("A live MP4 initialization box must have an explicit size.".into())),
            1 => {
                input.read_exact(&mut header[8..])?;
                16
            }
            _ => 8,
        };
        let start = init.len();
        let parsed = box_parser::parse_header(&header[..header_len], 0, (MAX_INIT - start) as i64)?;
        let is_movie = parsed.box_type == "moov";
        if !is_movie && parsed.box_type != "ftyp" && parsed.box_type != "free" && parsed.box_type != "skip" {
            return Err(Error::InvalidData(format!("Unexpected '{}' before the live MP4 movie header.", parsed.box_type)));
        }
        init.extend_from_slice(&header[..header_len]);
        init.resize(start + parsed.total_size_bytes as usize, 0);
        input.read_exact(&mut init[start + header_len..])?;
        if is_movie {
            let movie = &init[start..];
            let root = movie_box_navigator::parse_movie_box(movie)?;
            if box_parser::find_child(movie, root, "mvex")?.is_none() {
                return Err(Error::InvalidData("The headset encoder must supply a fragmented MP4.".into()));
            }
            for table in movie_box_navigator::find_chunk_offset_boxes(movie)? {
                if box_parser::slice_payload(movie, table).get(4..8) != Some(&[0, 0, 0, 0]) {
                    return Err(Error::InvalidData("The live MP4 initialization must have empty chunk tables.".into()));
                }
            }
            let tagged = movie_box_editor::tag_video_sample_entries(movie, &spherical_video_boxes::build_vr180_side_by_side_boxes())?;
            init.truncate(start);
            init.extend_from_slice(&tagged);
            return Ok(init);
        }
    }
}

/// Adds the VR180 boxes to an MP4 or MOV file whose video is side-by-side half-equirectangular
/// (left eye in the left half). The file at `mp4_path` (.mp4 or .mov) is updated; the
/// implementation may rewrite it through a temporary file in the same folder, and on failure the
/// original file is left as it was. Calling it on a file that already has the boxes replaces them
/// instead of adding a second set; a file that already carries exactly these boxes is not written
/// to at all.
///
/// [`Error::FileNotFound`]: the file does not exist. [`Error::InvalidData`]: the file is not a
/// readable MP4/MOV file or has no video track. [`Error::NotSupported`]: the file is fragmented,
/// has a compressed index, or a 32-bit chunk offset would overflow; the file is left untouched.
pub(crate) fn inject(mp4_path: &Path) -> Result<()> {
    inject_with_layout(mp4_path, VideoOutputLayout::Stereo180)
}

/// Writes Spherical Video V2 boxes and the packed stereo 360° V1 companion when applicable.
/// (The C# overload `Inject(string, VideoOutputLayout)`.)
pub(crate) fn inject_with_layout(mp4_path: &Path, layout: VideoOutputLayout) -> Result<()> {
    if !mp4_path.is_file() {
        return Err(Error::FileNotFound {
            message: "The video file to tag as VR180 does not exist.".to_string(),
            path: mp4_path.to_path_buf(),
        });
    }

    let file_layout;
    let old_movie_box;
    {
        let mut file = open_for_reading(mp4_path)?;
        file_layout = MovieFileLayout::read(&mut file)?;
        old_movie_box = file_layout.read_movie_box(&mut file)?;
    }

    let stereo = match layout {
        VideoOutputLayout::Stereo180 | VideoOutputLayout::StereoTheater => StereoLayout::LeftRight,
        VideoOutputLayout::Stereo360 => StereoLayout::TopBottom,
        VideoOutputLayout::Mono180 | VideoOutputLayout::Mono360 => StereoLayout::Monoscopic,
        _ => {
            return Err(Error::ArgumentOutOfRange(
                "Specified argument was out of the range of valid values. (Parameter 'layout')".to_string(),
            ));
        }
    };
    let boxes = if layout == VideoOutputLayout::StereoTheater {
        spherical_video_boxes::build_stereo_box(stereo)
    } else {
        spherical_video_boxes::build_equirectangular_boxes(stereo, layout.extends_to_360())
    };
    let new_movie_box = movie_box_editor::add_spherical_boxes(
        &old_movie_box,
        file_layout.movie_box.offset,
        &boxes,
        layout == VideoOutputLayout::Stereo360,
    )?;
    if new_movie_box == old_movie_box {
        return Ok(()); // already tagged exactly like this
    }

    if file_layout.movie_box_is_last() {
        replace_movie_box_at_end_of_file(mp4_path, &file_layout, &old_movie_box, &new_movie_box)
    } else {
        rewrite_through_temporary_file(mp4_path, &file_layout, &new_movie_box)
    }
}

/// The `moov` box is the tail of the file: overwrite it and set the new file length. Nothing
/// before it moves, so no chunk offset changes. If writing fails the old tail is put back.
fn replace_movie_box_at_end_of_file(path: &Path, layout: &MovieFileLayout, old_movie_box: &[u8], new_movie_box: &[u8]) -> Result<()> {
    let mut file = open_for_rewriting(path)?;
    throw_if_file_changed(&mut file, layout)?;

    write_tail(&mut file, layout.movie_box.offset, new_movie_box).inspect_err(|_| {
        // When the disk refuses this write too, the first error is the useful one.
        let _ = write_tail(&mut file, layout.movie_box.offset, old_movie_box);
    })
}

fn write_tail(file: &mut File, tail_offset: i64, tail_bytes: &[u8]) -> Result<()> {
    set_position(file, tail_offset)?;
    file.write_all(tail_bytes)?;
    set_length(file, tail_offset + tail_bytes.len() as i64)?;
    file.sync_all()?;
    Ok(())
}

/// Something follows the `moov` box, and that something moves when `moov` changes size. Write
/// "bytes before moov, new moov, bytes after moov" to a temporary file in the same folder (same
/// volume, so the final rename is atomic), then rename it over the original. The original is
/// untouched until that last step.
fn rewrite_through_temporary_file(path: &Path, layout: &MovieFileLayout, new_movie_box: &[u8]) -> Result<()> {
    let mut temporary_path = OsString::from(path.as_os_str());
    temporary_path.push(TEMPORARY_FILE_SUFFIX);
    let temporary_path = PathBuf::from(temporary_path);

    let rewrite = || -> Result<()> {
        {
            let mut source = open_for_reading(path)?;
            let mut destination = File::create(&temporary_path)?;
            throw_if_file_changed(&mut source, layout)?;

            copy_range(&mut source, &mut destination, 0, layout.movie_box.offset)?;
            destination.write_all(new_movie_box)?;
            copy_range(
                &mut source,
                &mut destination,
                layout.movie_box.end_offset(),
                layout.file_length_bytes - layout.movie_box.end_offset(),
            )?;
            destination.sync_all()?;
        }

        // `File.Move(..., overwrite: true)`: `rename` replaces an existing file on every platform.
        std::fs::rename(&temporary_path, path)?;
        Ok(())
    };

    rewrite().inspect_err(|_| try_delete(&temporary_path))
}

/// Copies `byte_count` bytes starting at `start_offset` through a fixed-size buffer.
fn copy_range<S: Read + Seek, D: Write>(source: &mut S, destination: &mut D, start_offset: i64, byte_count: i64) -> Result<()> {
    let mut buffer = vec![0_u8; COPY_BUFFER_SIZE_BYTES];
    set_position(source, start_offset)?;

    let mut remaining_bytes = byte_count;
    while remaining_bytes > 0 {
        let wanted_bytes = (buffer.len() as i64).min(remaining_bytes) as usize;
        let read_bytes = match source.read(&mut buffer[..wanted_bytes]) {
            Err(error) if error.kind() == std::io::ErrorKind::Interrupted => continue,
            other => other?,
        };
        if read_bytes == 0 {
            return Err(Error::EndOfStream("The video file became shorter while it was being copied.".to_string()));
        }

        destination.write_all(&buffer[..read_bytes])?;
        remaining_bytes -= read_bytes as i64;
    }

    Ok(())
}

/// Guards against another program having rewritten the file between analysing and writing it.
fn throw_if_file_changed(file: &mut File, layout: &MovieFileLayout) -> Result<()> {
    if stream_length(file)? != layout.file_length_bytes {
        return Err(Error::Io(std::io::Error::other("The video file changed while VR180 metadata was being added to it.")));
    }

    Ok(())
}

fn try_delete(path: &Path) {
    // Like the C#, which swallows IOException and UnauthorizedAccessException here.
    let _ = std::fs::remove_file(path);
}
