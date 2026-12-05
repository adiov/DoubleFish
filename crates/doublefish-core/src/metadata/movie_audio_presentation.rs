//! Port of src/DoubleFish.Core/Metadata/MovieAudioPresentation.cs.
//!
//! Ends audio playback at a movie's picture cut without rewriting audio packets.


use std::io::Write;
use std::path::Path;

use super::box_header::{BoxHeader, FourCharacterCode};
use super::movie_file_layout::MovieFileLayout;
use super::pcm_movie_tail::PcmMovieTail;
use super::{
    box_parser, movie_box_navigator, open_for_rewriting, read_i32_be, read_i64_be, read_u32_be, read_u64_be, set_length,
    set_position, throw_if_cancellation_requested, write_u32_be, write_u64_be, Error, Result,
};
use crate::CancellationToken;

// The copy below is only the stand-in of a build without the `ffmpeg` feature.
#[cfg(feature = "ffmpeg")]
use crate::ffmpeg::r5c_mp4_audio::SAMPLE_RATE as R5C_MP4_AUDIO_SAMPLE_RATE;

// Stand-in for R5CMp4Audio.SampleRate in a build without ffmpeg.
#[cfg(not(feature = "ffmpeg"))]
const R5C_MP4_AUDIO_SAMPLE_RATE: u32 = 48000;

/// Shortens the audio tracks of the movie file at `path` so that they end with its picture.
/// (`trim_pcm_samples` and `camera_sample_count` default to false and null in the C#.)
pub(crate) fn limit_to_picture_end(
    path: &Path,
    cancellation_token: &CancellationToken,
    trim_pcm_samples: bool,
    camera_sample_count: Option<u128>,
) -> Result<()> {
    let mut file = open_for_rewriting(path)?;
    let layout = MovieFileLayout::read(&mut file)?;
    let original = layout.read_movie_box(&mut file)?;
    let Some(updated) = limit_movie_to_picture_end(&original, trim_pcm_samples && layout.movie_box_is_last(), camera_sample_count)?
    else {
        return Ok(());
    };

    throw_if_cancellation_requested(cancellation_token)?;
    let written = set_position(&mut file, layout.movie_box.offset).and_then(|()| Ok(file.write_all(&updated)?));
    if written.is_err() {
        // Put the old index back; like the C#, a failure of this replaces the first error.
        set_position(&mut file, layout.movie_box.offset)?;
        file.write_all(&original)?;
        set_length(&file, layout.file_length_bytes)?;
    }

    written
}

/// The private C# overload `LimitToPictureEnd(byte[], bool, UInt128?)`: the changed `moov` box,
/// or `None` when nothing needs to change.
fn limit_movie_to_picture_end(movie: &[u8], trim_pcm_samples: bool, camera_sample_count: Option<u128>) -> Result<Option<Vec<u8>>> {
    let root = movie_box_navigator::parse_movie_box(movie)?;
    let Some(header) = box_parser::find_child(movie, root, "mvhd")? else {
        return Ok(None);
    };
    let Some(movie_duration) = find_duration(movie, header, 16, 24) else {
        return Ok(None);
    };

    let movie_scale = read_time_scale(movie, header);
    if movie_scale == 0 {
        return Ok(None);
    }

    let mut tracks = Vec::new();
    for track in box_parser::read_children(movie, root)? {
        if track.box_type != "trak" {
            continue;
        }

        let Some(track_header) = box_parser::find_child(movie, track, "tkhd")? else {
            return Ok(None);
        };
        let Some(duration) = find_duration(movie, track_header, 20, 28) else {
            return Ok(None);
        };
        let Some(media) = box_parser::find_child(movie, track, "mdia")? else {
            return Ok(None);
        };

        tracks.push(Track { box_header: track, media, duration, handler: movie_box_navigator::read_handler_type(movie, media)? });
    }

    let Some(video) = tracks.iter().find(|track| track.handler.is_some_and(|handler| handler == movie_box_navigator::VIDEO_HANDLER_TYPE))
    else {
        return Ok(None);
    };
    if video.duration.read(movie) == 0 {
        return Ok(None);
    }

    let picture_end = video.duration.read(movie);
    let mut movie_end = 0_u64;
    let mut updated: Option<Vec<u8>> = None;
    let mut pcm_tails: Option<Vec<PcmMovieTail>> = trim_pcm_samples.then(Vec::new);
    for track in &tracks {
        let mut track_end = track.duration.read(movie);
        if let Some(edit) = find_playable_audio(movie, track, track_end, picture_end)? {
            let AudioPlayback { media_duration, audio_scale, playback, lead, media_start } = edit;

            // Whole audio samples first, then round down to the movie
            // clock. Retain the edit's lead, media start and AAC priming.
            // Precisely trimmed camera audio follows source frame
            // boundaries. On some frames that includes one more sample
            // than the isolated output picture duration would suggest.
            let audio_samples: u128 = match camera_sample_count {
                Some(source_samples) if lead == 0 && audio_scale == R5C_MP4_AUDIO_SAMPLE_RATE && movie_scale.is_multiple_of(audio_scale) => {
                    source_samples
                }
                _ => u128::from(picture_end - lead) * u128::from(audio_scale) / u128::from(movie_scale),
            };
            let available = (audio_samples.wrapping_mul(u128::from(movie_scale)) / u128::from(audio_scale)) as u64;
            let current = playback.read(movie);
            if available > 0 && available <= current {
                let media_end: u128 = u128::from(media_start as u64).wrapping_add(audio_samples);
                let shorten_edit = available < current;
                let shorten_media = media_end < u128::from(media_duration.read(movie));
                let pcm = if pcm_tails.is_some() && shorten_media {
                    PcmMovieTail::try_plan(movie, root, track.box_header, track.media, media_end as u64)?
                } else {
                    None
                };
                if shorten_edit || pcm.is_some() {
                    let changed = updated.get_or_insert_with(|| movie.to_vec());
                    track_end = lead.wrapping_add(available);
                    playback.write(changed, available)?;
                    track.duration.write(changed, track_end)?;
                    // Some PCM readers return every sample in the last chunk even when its edit ends earlier.
                    if shorten_media {
                        media_duration.write(changed, media_end as u64)?;
                    }
                    if let (Some(tails), Some(pcm)) = (pcm_tails.as_mut(), pcm) {
                        tails.push(pcm);
                    }
                }
            }
        }

        movie_end = movie_end.max(track_end);
    }

    let Some(mut updated) = updated else {
        return Ok(None);
    };
    if movie_end < movie_duration.read(movie) {
        movie_duration.write(&mut updated, movie_end)?;
    }
    if let Some(tails) = pcm_tails {
        for tail in tails.iter().rev() {
            updated = tail.apply(updated)?;
        }
    }

    Ok(Some(updated))
}

/// What the long condition in the C# track loop collects for an audio track that can be cut.
struct AudioPlayback {
    media_duration: DurationField,
    audio_scale: u32,
    playback: DurationField,
    lead: u64,
    media_start: i64,
}

/// The condition of the C# track loop, in the same order: a sound track with a media header that
/// has a duration and a time scale, whose edit list is one playable edit (after an optional
/// empty lead-in), and whose lead-in ends before the picture does.
fn find_playable_audio(movie: &[u8], track: &Track, track_end: u64, picture_end: u64) -> Result<Option<AudioPlayback>> {
    if !track.handler.is_some_and(|handler| handler == "soun") {
        return Ok(None);
    }
    let Some(media_header) = box_parser::find_child(movie, track.media, "mdhd")? else {
        return Ok(None);
    };
    let Some(media_duration) = find_duration(movie, media_header, 16, 24) else {
        return Ok(None);
    };
    let audio_scale = read_time_scale(movie, media_header);
    if audio_scale == 0 {
        return Ok(None);
    }
    let Some((playback, lead, media_start)) = find_audio_edit(movie, track.box_header, track_end)? else {
        return Ok(None);
    };
    if picture_end <= lead {
        return Ok(None);
    }

    Ok(Some(AudioPlayback { media_duration, audio_scale, playback, lead, media_start }))
}

/// The duration field of the edit that plays the track's media, with the length of an empty
/// lead-in edit before it and the media time the edit starts at (the C# `out` parameters `lead`
/// and `mediaStart`).
fn find_audio_edit(movie: &[u8], track: BoxHeader, track_end: u64) -> Result<Option<(DurationField, u64, i64)>> {
    let mut lead = 0_u64;
    let Some(edits) = box_parser::find_child(movie, track, "edts")? else {
        return Ok(None);
    };
    let Some(list) = box_parser::find_child(movie, edits, "elst")? else {
        return Ok(None);
    };

    let payload = box_parser::slice_payload(movie, list);
    if payload.len() < 8 || payload[0] > 1 {
        return Ok(None);
    }

    let value_bytes: usize = if payload[0] == 1 { 8 } else { 4 };
    let entry_bytes = 2 * value_bytes + 4;
    let entry_count = read_u32_be(&payload[4..]);
    if !(1..=2).contains(&entry_count) || payload.len() as i64 != 8 + i64::from(entry_count) * entry_bytes as i64 {
        return Ok(None);
    }

    let mut edit_start = list.payload_offset() as usize + 8;
    let first = &payload[8..8 + entry_bytes];
    if entry_count == 2 {
        if read_media_time(first, value_bytes) != -1 || !is_normal_speed(first, value_bytes) {
            return Ok(None);
        }

        lead = DurationField { offset: edit_start, bytes: value_bytes }.read(movie);
        edit_start += entry_bytes;
    }

    let playback = &payload[payload.len() - entry_bytes..];
    let media_start = read_media_time(playback, value_bytes);
    let field = DurationField { offset: edit_start, bytes: value_bytes };
    let edit_duration = field.read(movie);
    if media_start < 0 || !is_normal_speed(playback, value_bytes) || edit_duration == 0 || track_end <= lead {
        return Ok(None);
    }

    // FFmpeg can round the MOV track duration up while rounding the edit down, for example
    // when a nonzero trim copies PCM samples. The edit remains the playable duration.
    let track_playback = track_end - lead;
    Ok((track_playback >= edit_duration && track_playback - edit_duration <= 1).then_some((field, lead, media_start)))
}

fn read_media_time(edit: &[u8], bytes: usize) -> i64 {
    if bytes == 8 {
        read_i64_be(&edit[bytes..])
    } else {
        i64::from(read_i32_be(&edit[bytes..]))
    }
}

fn is_normal_speed(edit: &[u8], bytes: usize) -> bool {
    read_u32_be(&edit[2 * bytes..]) == 0x0001_0000
}

fn read_time_scale(movie: &[u8], header: BoxHeader) -> u32 {
    let payload = box_parser::slice_payload(movie, header);
    match payload.first() {
        Some(0) if payload.len() >= 16 => read_u32_be(&payload[12..]),
        Some(1) if payload.len() >= 24 => read_u32_be(&payload[20..]),
        _ => 0,
    }
}

fn find_duration(movie: &[u8], header: BoxHeader, v0: usize, v1: usize) -> Option<DurationField> {
    let payload = box_parser::slice_payload(movie, header);
    match payload.first() {
        Some(0) if payload.len() >= v0 + 4 => Some(DurationField { offset: header.payload_offset() as usize + v0, bytes: 4 }),
        Some(1) if payload.len() >= v1 + 8 => Some(DurationField { offset: header.payload_offset() as usize + v1, bytes: 8 }),
        _ => None,
    }
}

struct Track {
    /// The `trak` box (`Track.Box` in the C#).
    box_header: BoxHeader,
    media: BoxHeader,
    duration: DurationField,
    handler: Option<FourCharacterCode>,
}

/// A 32-bit or 64-bit duration at a known place in the movie box.
#[derive(Clone, Copy)]
struct DurationField {
    offset: usize,
    bytes: usize,
}

impl DurationField {
    fn read(self, movie: &[u8]) -> u64 {
        if self.bytes == 8 {
            read_u64_be(&movie[self.offset..])
        } else {
            u64::from(read_u32_be(&movie[self.offset..]))
        }
    }

    fn write(self, movie: &mut [u8], value: u64) -> Result<()> {
        if self.bytes == 8 {
            write_u64_be(&mut movie[self.offset..], value);
        } else {
            write_u32_be(&mut movie[self.offset..], u32::try_from(value).map_err(|_| Error::Overflow)?);
        }

        Ok(())
    }
}
