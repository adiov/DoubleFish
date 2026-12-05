//! Port of tests/DoubleFish.Core.Tests/Metadata/MovieAudioPresentationTests.cs.

use std::io::Cursor;
use std::path::Path;

use super::test_boxes;
use crate::metadata::{box_parser, movie_audio_presentation};
use crate::support::test_support::{ffmpeg_for_geometry_tests, ScratchFolder};
use crate::CancellationToken;

#[test]
fn pcm_trim_allows_track_header_to_round_one_tick_above_the_edit() {
    for (track_duration, speed, limit) in [(2413_u32, 0x0001_0000_u32, true), (2414, 0x0001_0000, false), (2413, 0x0000_8000, false)] {
        let folder = ScratchFolder::new("PcmTrimAllowsTrackHeaderToRoundOneTickAboveTheEdit");
        let path = folder.path_of("trimmed.mov");
        let original = build(track_duration, 2412, 2048, speed);
        std::fs::write(&path, &original).unwrap();

        movie_audio_presentation::limit_to_picture_end(&path, &CancellationToken::none(), true, None).unwrap();

        // 2,002/60,000 seconds covers 1,601 whole samples. The trim starts at media sample 118.
        let expected = if limit { build(2001, 2001, 1719, speed) } else { original };
        assert_eq!(expected, std::fs::read(&path).unwrap(), "{track_duration}, {speed:#x}, {limit}");
    }
}

#[test]
fn copied_pcm_tracks_decode_only_the_presented_samples_even_when_the_last_chunk_overruns() {
    if ffmpeg_for_geometry_tests::skip_because_ffmpeg_is_missing(
        "copied_pcm_tracks_decode_only_the_presented_samples_even_when_the_last_chunk_overruns",
    ) {
        return;
    }

    let folder = ScratchFolder::new("CopiedPcmTracksDecodeOnlyThePresentedSamplesEvenWhenTheLastChunkOverruns");
    let source = folder.path_text_of("source.mov");
    let output = folder.path_text_of("trimmed.mov");
    ffmpeg_for_geometry_tests::run(&[
        "-f", "lavfi", "-i", "anoisesrc=r=48000:d=0.08:amplitude=0.23:seed=4891",
        "-map", "0:a", "-map", "0:a", "-map", "0:a", "-map", "0:a", "-c:a", "pcm_s24be", &source,
    ]);
    ffmpeg_for_geometry_tests::run(&[
        "-f", "lavfi", "-i", "testsrc2=s=64x32:r=60000/1001:d=0.0333666667",
        "-ss", "0.002458333", "-t", "0.0333666667", "-vn", "-i", &source, "-map", "0:v:0", "-map", "1:a",
        "-c:v", "prores_ks", "-pix_fmt", "yuv422p10le", "-c:a", "copy", "-movie_timescale", "60000", &output,
    ]);

    let original_media = read_media_bytes(&output);
    movie_audio_presentation::limit_to_picture_end(Path::new(&output), &CancellationToken::none(), true, None).unwrap();

    assert_eq!(original_media, read_media_bytes(&output));
    for channel in 0..4 {
        let source_pcm = decode(&source, channel, &folder.path_text_of(&format!("source-{channel}.pcm")));
        let output_pcm = decode(&output, channel, &folder.path_text_of(&format!("output-{channel}.pcm")));
        assert_eq!(1601 * 3, output_pcm.len());
        assert_eq!(source_pcm[118 * 3..118 * 3 + 1601 * 3], output_pcm[..]);
    }
}

#[test]
fn copied_interleaved_pcm_shortens_the_existing_final_chunk_run() {
    for (sample_width, samples_trimmed) in [(8_u32, true), (6, false)] {
        let folder = ScratchFolder::new("CopiedInterleavedPcmShortensTheExistingFinalChunkRun");
        let path = folder.path_of("trimmed.mp4");
        std::fs::write(&path, interleaved_pcm(sample_width, 2067, 11264, 1024, 0)).unwrap();

        movie_audio_presentation::limit_to_picture_end(&path, &CancellationToken::none(), true, None).unwrap();

        // The playable edit starts at sample 9,610 and permits 1,601 more whole samples.
        let last_run_samples = if samples_trimmed { 971 } else { 1024 };
        assert_eq!(
            interleaved_pcm(sample_width, 2001, 11211, last_run_samples, 0),
            std::fs::read(&path).unwrap(),
            "{sample_width}, {samples_trimmed}"
        );
    }
}

#[test]
fn copied_pcm_shortens_final_chunk_after_short_interior_chunk_when_edit_already_fits() {
    let folder = ScratchFolder::new("CopiedPcmShortensFinalChunkAfterShortInteriorChunkWhenEditAlreadyFits");
    let path = folder.path_of("trimmed.mp4");
    let source = interleaved_pcm(8, 2001, 11480, 1024, 216);
    std::fs::write(&path, &source).unwrap();

    movie_audio_presentation::limit_to_picture_end(&path, &CancellationToken::none(), true, None).unwrap();

    let expected = interleaved_pcm(8, 2001, 11211, 755, 216);
    assert_eq!(expected, std::fs::read(&path).unwrap());
}

fn decode(movie: &str, channel: i32, output: &str) -> Vec<u8> {
    let stream = format!("0:a:{channel}");
    ffmpeg_for_geometry_tests::run(&["-i", movie, "-map", &stream, "-c:a", "pcm_s24be", "-f", "s24be", output]);
    std::fs::read(output).unwrap()
}

fn read_media_bytes(path: &str) -> Vec<u8> {
    let bytes = std::fs::read(path).unwrap();
    let top_level_boxes = box_parser::read_top_level_boxes(&mut Cursor::new(&bytes)).unwrap();
    let media: Vec<_> = top_level_boxes.into_iter().filter(|header| header.box_type == "mdat").collect();
    assert_eq!(1, media.len());
    box_parser::slice_payload(&bytes, media[0]).to_vec()
}

fn build(track_duration: u32, edit_duration: u32, media_duration: u32, speed: u32) -> Vec<u8> {
    const PICTURE_DURATION: u32 = 2002;
    let mut tracks: Vec<Vec<u8>> = vec![
        test_boxes::box_of(
            "mvhd",
            &[&[0; 12], &test_boxes::uint32(60000), &test_boxes::uint32(PICTURE_DURATION.max(track_duration))],
        ),
        track("vide", PICTURE_DURATION, 60000, PICTURE_DURATION, &[], None),
    ];
    for _channel in 0..4 {
        let edit = test_boxes::box_of(
            "edts",
            &[&test_boxes::box_of(
                "elst",
                &[
                    &[0; 4],
                    &test_boxes::uint32(1),
                    &test_boxes::uint32(edit_duration),
                    &test_boxes::uint32(118),
                    &test_boxes::uint32(speed),
                ],
            )],
        );
        tracks.push(track("soun", track_duration, 48000, media_duration, &edit, None));
    }
    let parts: Vec<&[u8]> = tracks.iter().map(Vec::as_slice).collect();
    test_boxes::concat(&[
        &test_boxes::box_of("ftyp", &[b"qt  "]),
        &test_boxes::box_of("mdat", &[&[1, 2, 3, 4, 5, 6, 7, 8]]),
        &test_boxes::box_of("moov", &parts),
    ])
}

fn track(handler: &str, track_duration: u32, scale: u32, media_duration: u32, edit: &[u8], information: Option<&[u8]>) -> Vec<u8> {
    test_boxes::box_of(
        "trak",
        &[
            &test_boxes::box_of("tkhd", &[&[0; 20], &test_boxes::uint32(track_duration)]),
            edit,
            &test_boxes::box_of(
                "mdia",
                &[
                    &test_boxes::box_of("mdhd", &[&[0; 12], &test_boxes::uint32(scale), &test_boxes::uint32(media_duration)]),
                    &test_boxes::handler(handler),
                    information.unwrap_or(&[]),
                ],
            ),
        ],
    )
}

fn interleaved_pcm(sample_width: u32, track_duration: u32, media_duration: u32, last_run_samples: u32, middle_run_samples: u32) -> Vec<u8> {
    const PICTURE_DURATION: u32 = 2002;
    const FIRST_CHUNK_SAMPLES: u32 = 10240;
    let samples = FIRST_CHUNK_SAMPLES + middle_run_samples + last_run_samples;
    let mut description = [0_u8; 28];
    description[6..8].copy_from_slice(&1_u16.to_be_bytes());
    description[16..18].copy_from_slice(&4_u16.to_be_bytes());
    description[18..20].copy_from_slice(&16_u16.to_be_bytes());
    description[24..28].copy_from_slice(&(48000_u32 << 16).to_be_bytes());
    let pcm = test_boxes::box_of("ipcm", &[&description, &test_boxes::box_of("pcmC", &[&[0, 0, 0, 0, 1, 16]])]);
    let sizes = test_boxes::box_of("stsz", &[&test_boxes::uint32(0), &test_boxes::uint32(sample_width), &test_boxes::uint32(samples)]);
    let times = test_boxes::box_of(
        "stts",
        &[&test_boxes::uint32(0), &test_boxes::uint32(1), &test_boxes::uint32(samples), &test_boxes::uint32(1)],
    );
    let chunks: Vec<u32> = if middle_run_samples == 0 {
        vec![FIRST_CHUNK_SAMPLES, last_run_samples]
    } else {
        vec![FIRST_CHUNK_SAMPLES, middle_run_samples, last_run_samples]
    };
    let mut mapping_rows: Vec<Vec<u8>> = vec![test_boxes::uint32(0), test_boxes::uint32(chunks.len() as u32)];
    let mut offset_rows: Vec<Vec<u8>> = vec![test_boxes::uint32(0), test_boxes::uint32(chunks.len() as u32)];
    let mut chunk_offset = 20_u32;
    for (i, &chunk_samples) in chunks.iter().enumerate() {
        mapping_rows.extend([test_boxes::uint32(i as u32 + 1), test_boxes::uint32(chunk_samples), test_boxes::uint32(1)]);
        offset_rows.push(test_boxes::uint32(chunk_offset));
        chunk_offset += sample_width * chunk_samples;
    }
    let mapping = test_boxes::box_of("stsc", &mapping_rows.iter().map(Vec::as_slice).collect::<Vec<_>>());
    let offsets = test_boxes::box_of("stco", &offset_rows.iter().map(Vec::as_slice).collect::<Vec<_>>());
    let sample_table = test_boxes::box_of(
        "stbl",
        &[
            &test_boxes::box_of("stsd", &[&test_boxes::uint32(0), &test_boxes::uint32(1), &pcm]),
            &times,
            &mapping,
            &sizes,
            &offsets,
        ],
    );
    let edit = test_boxes::box_of(
        "edts",
        &[&test_boxes::box_of(
            "elst",
            &[
                &test_boxes::uint32(0),
                &test_boxes::uint32(1),
                &test_boxes::uint32(track_duration),
                &test_boxes::uint32(9610),
                &test_boxes::uint32(0x10000),
            ],
        )],
    );
    let movie = test_boxes::box_of(
        "moov",
        &[
            &test_boxes::box_of(
                "mvhd",
                &[&[0; 12], &test_boxes::uint32(60000), &test_boxes::uint32(track_duration.max(PICTURE_DURATION))],
            ),
            &track("vide", PICTURE_DURATION, 60000, PICTURE_DURATION, &[], None),
            &track("soun", track_duration, 48000, media_duration, &edit, Some(&test_boxes::box_of("minf", &[&sample_table]))),
        ],
    );
    test_boxes::concat(&[
        &test_boxes::box_of("ftyp", &[b"isom"]),
        &test_boxes::box_of("mdat", &[&vec![0_u8; ((11264 + middle_run_samples) * sample_width) as usize]]),
        &movie,
    ])
}
