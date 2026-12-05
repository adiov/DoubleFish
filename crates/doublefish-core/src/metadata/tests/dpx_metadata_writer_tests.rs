//! Port of tests/DoubleFish.Core.Tests/Metadata/DpxMetadataWriterTests.cs.

use crate::api::{Rational, Timecode};
use crate::metadata::dpx_metadata_writer;
use crate::support::test_support::ScratchFolder;
use crate::CancellationToken;

#[test]
fn streamed_frames_match_in_place_finalization_including_extended_headers() {
    let legacy = ScratchFolder::new("dpx_original");
    let streamed = ScratchFolder::new("dpx_stream");
    let mut packets = Vec::new();
    for (index, (little, offset)) in [(true, 1664_usize), (false, 1664), (true, 2048), (false, 4096)].into_iter().enumerate() {
        let word = |value: u32| if little { value.to_le_bytes() } else { value.to_be_bytes() };
        let mut frame: Vec<u8> = (0..offset + 672).map(|i| (i + index) as u8).collect();
        let length = frame.len() as u32;
        frame[..4].copy_from_slice(if little { b"XPDS" } else { b"SDPX" });
        frame[4..8].copy_from_slice(&word(offset as u32));
        frame[16..20].copy_from_slice(&word(length));
        std::fs::write(legacy.path_of(&format!("100%_{:08}.dpx", index + 12)), &frame).unwrap();
        packets.extend_from_slice(&frame);
    }

    let token = CancellationToken::none();
    let mut completed = Vec::new();
    assert_eq!(dpx_metadata_writer::write_stream(&packets[..], streamed.folder_path(), "100%", 12,
        &token, |n| completed.push(n)).unwrap(), 4);
    assert_eq!(completed, [1, 2, 3, 4]);
    // Every file already has room before the metadata pass, including the first short packet.
    let first = std::fs::read(streamed.path_of("100%_00000012.dpx")).unwrap();
    assert_eq!(u32::from_le_bytes(first[4..8].try_into().unwrap()), 2048);
    for folder in [&legacy, &streamed] {
        dpx_metadata_writer::write_sequence(folder.folder_path(), Some(Timecode::new(1, 23, 45, 12, true).unwrap()),
            Rational::new(60000, 1001), &token, true, Some("original.CRM"), 12).unwrap();
    }
    for number in 12..16 {
        let name = format!("100%_{number:08}.dpx");
        assert_eq!(std::fs::read(legacy.path_of(&name)).unwrap(), std::fs::read(streamed.path_of(&name)).unwrap());
    }
}

#[test]
fn incomplete_dpx_packet_is_never_reported_as_a_finished_frame() {
    let folder = ScratchFolder::new("dpx_incomplete");
    let mut frame = vec![0_u8; 1665];
    frame[..4].copy_from_slice(b"XPDS");
    frame[4..8].copy_from_slice(&1664_u32.to_le_bytes());
    frame[16..20].copy_from_slice(&1800_u32.to_le_bytes());
    let result = dpx_metadata_writer::write_stream(&frame[..], folder.folder_path(), "partial", 1,
        &CancellationToken::none(), |_| panic!("incomplete frame reported"));
    assert!(matches!(result, Err(crate::metadata::Error::EndOfStream(_))));
}

#[test]
fn r5c_color_and_television_fields_apply_only_to_selected_rgb_sequences() {
    // (littleEndian, r5cDualFisheye, bitDepth, withTimecode, expected)
    for (little_endian, r5c_dual_fisheye, bit_depth, with_timecode, expected) in [
        (true, true, 16_u8, true, 4_u8),
        (false, true, 16, false, 4),
        (true, true, 10, false, 4),
        (false, true, 10, true, 4),
        (true, true, 8, true, 2),
        (true, false, 10, false, 2),
        (true, false, 16, true, 2),
    ] {
        let row = format!("{little_endian}, {r5c_dual_fisheye}, {bit_depth}, {with_timecode}, {expected}");
        let folder = ScratchFolder::new("R5CColorAndTelevisionFieldsApplyOnlyToSelectedRgbSequences");
        let path = folder.path_of("test_00000001.dpx");
        const ORIGINAL_NAME: &str = "camera-original.CRM";
        let original_path = folder.folder_path().join("camera").join(ORIGINAL_NAME).to_string_lossy().into_owned();
        const IMAGE_OFFSET: usize = 2048;
        let pixels: [u8; 12] = [0, 1, 2, 3, 4, 5, 255, 254, 253, 252, 251, 250];
        let mut frame = vec![0_u8; IMAGE_OFFSET + pixels.len()];
        frame[..4].copy_from_slice(if little_endian { b"XPDS" } else { b"SDPX" });
        if little_endian {
            frame[4..8].copy_from_slice(&(IMAGE_OFFSET as u32).to_le_bytes());
        } else {
            frame[4..8].copy_from_slice(&(IMAGE_OFFSET as u32).to_be_bytes());
        }
        frame[800] = 50; // RGB
        frame[801] = 2;
        frame[802] = 2;
        frame[803] = bit_depth;
        frame[1920..1920 + 128].fill(0xFF);
        frame[IMAGE_OFFSET..].copy_from_slice(&pixels);
        std::fs::write(&path, &frame).unwrap();

        let start = with_timecode.then(|| Timecode::new(1, 23, 45, 12, true).unwrap());
        assert_eq!(
            1,
            dpx_metadata_writer::write_sequence(
                folder.folder_path(),
                start,
                Rational::new(60000, 1001),
                &CancellationToken::none(),
                r5c_dual_fisheye,
                if r5c_dual_fisheye { Some(&original_path) } else { None },
                1,
            )
            .unwrap(),
            "{row}"
        );

        let written = std::fs::read(&path).unwrap();
        assert_eq!([50, expected, expected, bit_depth], written[800..804], "{row}");
        let source_name = String::from_utf8_lossy(&written[1432..1532]);
        assert_eq!(if r5c_dual_fisheye { ORIGINAL_NAME } else { "" }, source_name.trim_end_matches('\0'), "{row}");
        assert_eq!(pixels, written[IMAGE_OFFSET..], "{row}");
        let is_r5c_rgb = r5c_dual_fisheye && matches!(bit_depth, 10 | 16);
        let has_r5c_television_fields = with_timecode && is_r5c_rgb;
        assert_eq!(if is_r5c_rgb { [0xFF_u8; 4] } else { [0; 4] }, written[1728..1732], "{row}");
        let expected_television_fields: [u8; 8] =
            if has_r5c_television_fields { [0, 0, 0, 0, 0, 0xFF, 0xFF, 0] } else { [0xFF; 8] };
        assert_eq!(expected_television_fields, written[1924..1932], "{row}");
    }
}
