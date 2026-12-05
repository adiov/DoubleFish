//! NOT a port of a C# test file. The C# covers `DpxWaveAudio`, `FrameTimecodeWriter` and
//! `MovieFrameMetadataTrack` only through end-to-end export tests in its FFmpeg test folder,
//! which need the unported engine. These tests run the ported code on hand-built files so that it
//! is at least exercised here; their expected values come from the formats, not from the C#.

use super::test_boxes;
use crate::api::Rational;
use crate::metadata::movie_frame_metadata_track::MovieFrameMetadataTrack;
use crate::metadata::{box_parser, dpx_wave_audio, frame_timecode_writer, movie_box_navigator};
use crate::support::test_support::ScratchFolder;
use crate::CancellationToken;

/// The numbers of the C# test `Dpx_R5CRawPcm24WaveKeepsTheFirstSampleWhenLimitingTheTail`
/// (TimecodeEndToEndTests.cs), with the WAVE file written by hand instead of by ffmpeg.
#[test]
fn dpx_wave_audio_keeps_the_first_sample_when_limiting_the_tail() {
    let folder = ScratchFolder::new("dpx-wave-audio-window");
    const SAMPLES: usize = 1800;
    const BYTES_PER_SAMPLE: usize = 3;
    const EXPECTED_SAMPLES: usize = 1602;
    let source_pcm: Vec<u8> = (0..SAMPLES * BYTES_PER_SAMPLE).map(|index| (index * 31 % 251) as u8).collect();
    let mut format = Vec::new();
    format.extend_from_slice(&1_u16.to_le_bytes()); // PCM
    format.extend_from_slice(&1_u16.to_le_bytes()); // channels
    format.extend_from_slice(&48000_u32.to_le_bytes());
    format.extend_from_slice(&(48000_u32 * 3).to_le_bytes());
    format.extend_from_slice(&3_u16.to_le_bytes()); // block align
    format.extend_from_slice(&24_u16.to_le_bytes());
    let wave = |pcm: &[u8]| -> Vec<u8> {
        let mut body = b"WAVEfmt ".to_vec();
        body.extend_from_slice(&(format.len() as u32).to_le_bytes());
        body.extend_from_slice(&format);
        body.extend_from_slice(b"data");
        body.extend_from_slice(&(pcm.len() as u32).to_le_bytes());
        body.extend_from_slice(pcm);
        let mut file = b"RIFF".to_vec();
        file.extend_from_slice(&(body.len() as u32).to_le_bytes());
        file.extend_from_slice(&body);
        file
    };
    let wave_path = folder.path_of("track.WAV");
    std::fs::write(&wave_path, wave(&source_pcm)).unwrap();

    dpx_wave_audio::limit_sequence_duration(folder.folder_path(), Rational::new(60000, 1001), 2, &CancellationToken::none(), Some(687))
        .unwrap();

    assert_eq!(wave(&source_pcm[..EXPECTED_SAMPLES * BYTES_PER_SAMPLE]), std::fs::read(&wave_path).unwrap());
}

fn words(values: &[u32]) -> Vec<u8> {
    values.iter().flat_map(|value| value.to_be_bytes()).collect()
}

/// `mdhd` version 0 with the given time scale.
fn media_header(time_scale: u32) -> Vec<u8> {
    test_boxes::box_of("mdhd", &[&[0; 12], &test_boxes::uint32(time_scale), &[0; 8]])
}

fn track(handler: &str, time_scale: u32, sample_table_children: &[&[u8]]) -> Vec<u8> {
    test_boxes::box_of(
        "trak",
        &[&test_boxes::box_of(
            "mdia",
            &[
                &media_header(time_scale),
                &test_boxes::handler(handler),
                &test_boxes::box_of("minf", &[&test_boxes::box_of("stbl", sample_table_children)]),
            ],
        )],
    )
}

#[test]
fn frame_timecode_writer_gives_every_picture_its_own_timecode_sample() {
    let folder = ScratchFolder::new("frame-timecode-writer");
    let path = folder.path_of("clip.mov");
    const FIRST_FRAME_NUMBER: i32 = 107_892;
    const FRAME_COUNT: u32 = 5;
    let file_type = test_boxes::box_of("ftyp", &[b"qt  "]);
    let media_data = test_boxes::box_of("mdat", &[b"PICTURES", &FIRST_FRAME_NUMBER.to_be_bytes()]);
    let sample_position = (file_type.len() + 8 + 8) as u32;
    let video = track(
        "vide",
        60000,
        &[
            &test_boxes::sample_description(&[&test_boxes::video_sample_entry("apch", &[])]),
            &test_boxes::box_of("stts", &[&words(&[0, 1, FRAME_COUNT, 1001])]),
        ],
    );
    let timecode_description = test_boxes::sample_description(&[&test_boxes::box_of("tmcd", &[&[0; 26]])]);
    let timecode = track(
        "tmcd",
        60000,
        &[
            &timecode_description,
            &test_boxes::box_of("stts", &[&words(&[0, 1, 1, FRAME_COUNT * 1001])]),
            &test_boxes::box_of("stsc", &[&words(&[0, 1, 1, 1, 1])]),
            &test_boxes::box_of("stsz", &[&words(&[0, 4, 1])]),
            &test_boxes::chunk_offsets_32(&[sample_position]),
        ],
    );
    let movie = test_boxes::box_of("moov", &[&test_boxes::box_of("mvhd", &[&[0; 12]]), &video, &timecode]);
    let original = test_boxes::concat(&[&file_type, &media_data, &movie]);
    std::fs::write(&path, &original).unwrap();

    frame_timecode_writer::expand(&path, &CancellationToken::none()).unwrap();

    let expanded = std::fs::read(&path).unwrap();
    let old_movie_offset = file_type.len() + media_data.len();
    assert_eq!(original[..old_movie_offset], expanded[..old_movie_offset]);
    let top_level_boxes = box_parser::read_boxes(&expanded, 0, expanded.len() as i64).unwrap();
    assert_eq!(
        vec!["ftyp", "mdat", "mdat", "moov"],
        top_level_boxes.iter().map(|header| header.box_type.to_string()).collect::<Vec<_>>()
    );
    let new_samples = box_parser::slice_payload(&expanded, top_level_boxes[2]);
    let expected_samples: Vec<u8> = (0..FRAME_COUNT as i32).flat_map(|index| (FIRST_FRAME_NUMBER + index).to_be_bytes()).collect();
    assert_eq!(expected_samples, new_samples);

    let new_movie = box_parser::slice_box(&expanded, top_level_boxes[3]);
    let location = movie_box_navigator::find_first_sample_description(new_movie, "tmcd").unwrap().unwrap();
    let table = location.ancestors[4];
    let expected_table = test_boxes::box_of(
        "stbl",
        &[
            &timecode_description,
            &test_boxes::box_of("stts", &[&words(&[0, 1, FRAME_COUNT, 1001])]),
            &test_boxes::box_of("stsc", &[&words(&[0, 1, 1, FRAME_COUNT, 1])]),
            &test_boxes::box_of("stsz", &[&words(&[0, 4, FRAME_COUNT])]),
            &test_boxes::chunk_offsets_64(&[top_level_boxes[2].payload_offset() as u64]),
        ],
    );
    assert_eq!(expected_table, box_parser::slice_box(new_movie, table));

    // A second run finds five samples instead of one and leaves the file alone.
    frame_timecode_writer::expand(&path, &CancellationToken::none()).unwrap();
    assert_eq!(expanded, std::fs::read(&path).unwrap());
}

#[test]
fn movie_frame_metadata_track_reads_the_sample_of_each_frame() {
    let folder = ScratchFolder::new("movie-frame-metadata-track");
    let path = folder.path_of("clip.mp4");
    let file_type = test_boxes::box_of("ftyp", &[b"isom"]);
    let samples: [&[u8]; 4] = [b"one", b"second", b"3rd!", b"fourth sample"];
    let media_data = test_boxes::box_of("mdat", &[samples[0], samples[1], b"--gap--", samples[2], samples[3]]);
    let first_chunk = (file_type.len() + 8) as u32;
    let second_chunk = first_chunk + (samples[0].len() + samples[1].len() + 7) as u32;
    let sizes: Vec<u32> = samples.iter().map(|sample| sample.len() as u32).collect();
    let metadata_track = track(
        "meta",
        60000,
        &[
            &test_boxes::sample_description(&[&test_boxes::box_of("mett", &[&[0; 8]]), &test_boxes::box_of("TST1", &[&[0; 8]])]),
            &test_boxes::box_of("stsc", &[&words(&[0, 1, 1, 2, 2])]),
            &test_boxes::box_of("stsz", &[&words(&[0, 0, 4]), &words(&sizes)]),
            &test_boxes::chunk_offsets_32(&[first_chunk, second_chunk]),
        ],
    );
    let movie = test_boxes::box_of("moov", &[&metadata_track]);
    std::fs::write(&path, test_boxes::concat(&[&file_type, &media_data, &movie])).unwrap();
    let none = CancellationToken::none();

    let track = MovieFrameMetadataTrack::try_open(&path, "TST1", &none).unwrap().expect("the track is found");

    assert_eq!(4, track.count());
    for (index, expected) in samples.iter().enumerate() {
        assert_eq!(Some(expected.to_vec()), track.read(index as i64, |sample| Some(sample.to_vec()), &none).unwrap());
    }
    assert_eq!(None, track.read(4, |sample| Some(sample.to_vec()), &none).unwrap());
    assert_eq!(None, track.read(-1, |sample| Some(sample.to_vec()), &none).unwrap());
    assert!(MovieFrameMetadataTrack::try_open(&path, "NONE", &none).unwrap().is_none());

    let not_a_movie = folder.path_of("notes.mp4");
    std::fs::write(&not_a_movie, b"This is a plain text file, not a movie.").unwrap();
    assert!(MovieFrameMetadataTrack::try_open(&not_a_movie, "TST1", &none).unwrap().is_none());
}

/// Written for the port (the C# reaches `JpegStillMetadata.WriteAsync` only through the still
/// export): carries hand-made Exif and XMP segments over to a JPEG that ffmpeg encoded.
#[cfg(feature = "ffmpeg")]
mod jpeg_still_metadata_write_tests {
    use super::super::ffmpeg_for_metadata_tests;
    use crate::api::{FFmpegSource, FFmpegToolPaths};
    use crate::metadata::{jpeg_still_metadata, still_exif_writer};
    use crate::support::test_support::ScratchFolder;
    use crate::CancellationToken;

    const EXIF: &[u8] = b"Exif\0\0";

    fn segment(marker: u8, payload: &[u8]) -> Vec<u8> {
        let mut bytes = vec![0xff, marker];
        bytes.extend_from_slice(&((payload.len() + 2) as u16).to_be_bytes());
        bytes.extend_from_slice(payload);
        bytes
    }

    /// A little-endian Exif block whose main directory holds the camera maker, "Canon".
    fn source_tiff() -> Vec<u8> {
        let mut block = b"II*\0".to_vec();
        block.extend_from_slice(&8_u32.to_le_bytes()); // the main directory follows the header
        block.extend_from_slice(&1_u16.to_le_bytes()); // one entry
        block.extend_from_slice(&0x010f_u16.to_le_bytes()); // Make
        block.extend_from_slice(&2_u16.to_le_bytes()); // text
        block.extend_from_slice(&6_u32.to_le_bytes());
        block.extend_from_slice(&26_u32.to_le_bytes()); // the text follows the directory
        block.extend_from_slice(&0_u32.to_le_bytes()); // no further directory
        block.extend_from_slice(b"Canon\0");
        block
    }

    /// Where `JpegStillMetadata.GetMetadataInsertOffset` puts the segments: after the JFIF
    /// segment when the file opens with one.
    fn insert_offset(jpeg: &[u8]) -> usize {
        assert_eq!([0xff, 0xd8], jpeg[..2]);
        if jpeg[2..4] == [0xff, 0xe0] {
            4 + usize::from(u16::from_be_bytes([jpeg[4], jpeg[5]]))
        } else {
            2
        }
    }

    fn encode_test_picture(path: &str, size: &str) {
        let result = ffmpeg_for_metadata_tests::run_ffmpeg(&[
            "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
            "-f", "lavfi", "-i", &format!("testsrc2=size={size}:rate=1"),
            "-frames:v", "1", "-q:v", "4", path,
        ]);
        assert_eq!(0, result.exit_code, "{}", result.standard_error);
    }

    #[test]
    fn exif_and_xmp_of_the_source_are_carried_over_to_the_encoded_jpeg() {
        if ffmpeg_for_metadata_tests::skip_because_tools_are_missing("exif_and_xmp_of_the_source_are_carried_over_to_the_encoded_jpeg") {
            return;
        }

        let folder = ScratchFolder::new("jpeg-still-metadata-write");
        let tools = FFmpegToolPaths::new(
            ffmpeg_for_metadata_tests::ffmpeg_path().unwrap().to_string_lossy(),
            ffmpeg_for_metadata_tests::ffprobe_path().unwrap().to_string_lossy(),
            FFmpegSource::SystemPath,
        );
        let none = CancellationToken::none();

        // The source: a picture from ffmpeg with an Exif and an XMP segment put in by hand.
        let plain_source_path = folder.path_text_of("plain source.jpg");
        encode_test_picture(&plain_source_path, "320x160");
        let plain_source = std::fs::read(&plain_source_path).unwrap();
        let exif_segment = segment(0xe1, &[EXIF, &source_tiff()].concat());
        let xmp_segment = segment(0xe1, b"http://ns.adobe.com/xap/1.0/\0<x:xmpmeta/>");
        let source_path = folder.path_text_of("source.jpg");
        std::fs::write(&source_path, [&plain_source[..2], &exif_segment, &xmp_segment, &plain_source[2..]].concat()).unwrap();

        // The export: another picture from ffmpeg, of another size.
        let jpeg_path = folder.path_text_of("exported.jpg");
        encode_test_picture(&jpeg_path, "640x320");
        let encoded = std::fs::read(&jpeg_path).unwrap();
        let insert_at = insert_offset(&encoded);

        // With a given thumbnail the result is known byte for byte.
        let thumbnail = [0xff, 0xd8, 0xff, 0xd9];
        jpeg_still_metadata::write(&tools, &source_path, &jpeg_path, 640, 320, false, Some(&thumbnail), &none).unwrap();
        let rewritten = still_exif_writer::rewrite(&source_tiff(), 640, 320, &thumbnail).unwrap().unwrap();
        let expected =
            [&encoded[..insert_at], &segment(0xe1, &[EXIF, &rewritten].concat()), &xmp_segment, &encoded[insert_at..]].concat();
        assert_eq!(expected, std::fs::read(&jpeg_path).unwrap());

        // Without one, ffmpeg makes it from the encoded picture: 160 pixels wide.
        std::fs::write(&jpeg_path, &encoded).unwrap();
        jpeg_still_metadata::write(&tools, &source_path, &jpeg_path, 640, 320, false, None, &none).unwrap();
        let written = std::fs::read(&jpeg_path).unwrap();
        assert_eq!(encoded[..insert_at], written[..insert_at]);
        assert_eq!([0xff, 0xe1], written[insert_at..insert_at + 2]);
        let exif_length = usize::from(u16::from_be_bytes([written[insert_at + 2], written[insert_at + 3]]));
        let exif_payload = &written[insert_at + 4..insert_at + 2 + exif_length];
        assert!(exif_payload.starts_with(EXIF));
        let without_thumbnail = still_exif_writer::rewrite(&source_tiff(), 640, 320, &[]).unwrap().unwrap();
        let made_thumbnail = &exif_payload[EXIF.len() + without_thumbnail.len()..];
        assert!(made_thumbnail.starts_with(&[0xff, 0xd8]), "the thumbnail is a JPEG");
        let thumbnail_path = folder.path_text_of("thumbnail.jpg");
        // The thumbnail's directory follows the thumbnail in the block; a JPEG reader stops at the end marker.
        std::fs::write(&thumbnail_path, made_thumbnail).unwrap();
        assert_eq!("160,80", probe_size(&thumbnail_path));
        let after_exif = insert_at + 2 + exif_length;
        assert_eq!([&xmp_segment[..], &encoded[insert_at..]].concat(), written[after_exif..]);
        assert_eq!("640,320", probe_size(&jpeg_path));

        // A source without such segments leaves the encoded file as it is.
        std::fs::write(&jpeg_path, &encoded).unwrap();
        jpeg_still_metadata::write(&tools, &plain_source_path, &jpeg_path, 640, 320, true, None, &none).unwrap();
        assert_eq!(encoded, std::fs::read(&jpeg_path).unwrap());
    }

    fn probe_size(path: &str) -> String {
        let result = ffmpeg_for_metadata_tests::run_ffprobe(&["-v", "error", "-show_entries", "stream=width,height", "-of", "csv=p=0", path]);
        assert_eq!(0, result.exit_code, "{}", result.standard_error);
        result.standard_output.trim().to_string()
    }
}
