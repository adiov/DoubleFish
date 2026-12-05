//! Port of tests/DoubleFish.Core.Tests/Color/QuickDemosaicTests.cs.

use sha2::{Digest, Sha256};

use crate::color::quick_demosaic;
use crate::CancellationToken;

// Golden hashes from the stock CRM SDK's six CPU Quick workers, before its matrix.
#[test]
fn develop_matches_native_pre_matrix_codes() {
    for (red_site, expected_hash) in [
        (0, "443F057092734C04FCEC9D5EBBFDF6C69F60954577C340A582E4715D6218E599"),
        (1, "076034A448E3781B0521EC5F9E760DA8757A20C220CBD443DA35DEBE8CCB9500"),
        (2, "7CEF9D4C48BD80600F9BB7D6FDC2A4539CC5E3C1073B41F6C30DBC65C8DAF3AA"),
        (3, "039A975EBB03DDA1F182E6825EF64C0245BD3DE36CF7FD4697493BA20374AA02"),
    ] {
        const WIDTH: i32 = 96;
        const HEIGHT: i32 = 64;
        let mut bayer = vec![0_u16; (WIDTH * HEIGHT) as usize];
        let mut random: u32 = 0x8A42_DDE9;
        for y in 0..HEIGHT {
            for x in 0..WIDTH {
                random ^= random << 13;
                random ^= random >> 17;
                random ^= random << 5;
                let cfa = (((y & 1) << 1) | (x & 1)) ^ red_site;
                bayer[(y * WIDTH + x) as usize] = (random.wrapping_add((37 * x + 53 * y + 113 * cfa) as u32) & 4095) as u16;
            }
        }

        let mut rgb = vec![0_u16; bayer.len() * 3];
        quick_demosaic::develop(
            &bayer,
            WIDTH,
            HEIGHT,
            red_site,
            &mut rgb,
            &CancellationToken::none(),
            quick_demosaic::DEFAULT_MAXIMUM_CODE,
        )
        .unwrap();

        let bytes: Vec<u8> = rgb.iter().flat_map(|sample| sample.to_le_bytes()).collect();
        let hash: String = Sha256::digest(&bytes).iter().map(|byte| format!("{byte:02X}")).collect();
        assert_eq!(expected_hash, hash, "red_site = {red_site}");
    }
}

#[test]
fn working_margins_reflect_the_coded_bayer_edges_and_preserve_cfa_phase() {
    const SOURCE_WIDTH: i32 = 48;
    const SOURCE_HEIGHT: i32 = 40;
    let picture = (5, 3, 40, 32);
    const WORK_WIDTH: i32 = 72;
    const WORK_HEIGHT: i32 = 48;
    let bayer: Vec<u16> = (0..SOURCE_WIDTH * SOURCE_HEIGHT).map(|index| ((73 * index + 333) & 4095) as u16).collect();
    let mut padded = vec![0_u16; (WORK_WIDTH * WORK_HEIGHT) as usize];
    for y in 0..WORK_HEIGHT {
        for x in 0..WORK_WIDTH {
            let source_x = (x - 11).abs().min(2 * SOURCE_WIDTH - 2 - (x - 11).abs());
            let source_y = (y - 5).abs().min(2 * SOURCE_HEIGHT - 2 - (y - 5).abs());
            padded[(y * WORK_WIDTH + x) as usize] = bayer[(source_y * SOURCE_WIDTH + source_x) as usize];
        }
    }

    let mut expected = vec![0_u16; padded.len() * 3];
    let mut developed = vec![0_u16; expected.len()];
    let none = CancellationToken::none();
    quick_demosaic::develop(&padded, WORK_WIDTH, WORK_HEIGHT, 3, &mut expected, &none, quick_demosaic::DEFAULT_MAXIMUM_CODE)
        .unwrap();
    quick_demosaic::develop_with_working_margins(
        &bayer,
        SOURCE_WIDTH,
        SOURCE_HEIGHT,
        picture,
        0,
        &mut developed,
        &none,
        quick_demosaic::DEFAULT_MAXIMUM_CODE,
    )
    .unwrap();
    assert_eq!(expected, developed);
}
