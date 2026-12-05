//! Port of tests/DoubleFish.Core.Tests/Calibration/RawChromaticAberrationTests.cs.

use crate::calibration::raw_chromatic_aberration;
use crate::calibration::raw_lens_profile::RawLensProfile;
use crate::calibration::raw_optical_corrections::RawOpticalCorrections;
use crate::CancellationToken;

#[test]
fn copy_and_correct_matches_native_coded_mosaic() {
    for in_place in [false, true] {
        const WIDTH: usize = 96;
        const HEIGHT: usize = 64;
        // The native CPU worker was fed the reflected GRBG margin and source origin -1.
        const EXPECTED: &str = "5B0F7F6698DBDAFE52571C734F053CEF3E335B804D99DDA2E03357D0C9D5C852";
        let mut input = vec![0_u16; WIDTH * HEIGHT];
        let mut random: u32 = 0x8A42_DDE9;
        for value in &mut input {
            random ^= random << 13;
            random ^= random >> 17;
            random ^= random << 5;
            *value = (random & 0x7fff) as u16;
        }

        let profile = RawLensProfile::try_read(&create_profile()).expect("a lens profile");
        let optics = RawOpticalCorrections {
            profile,
            first_half_centre: (24.25, 31.75),
            second_half_centre: (72.75, 33.25),
            peripheral_illumination: false,
            chromatic_aberration: true,
        };
        let mut reflected = vec![0_u16; input.len()];
        for y in 0..HEIGHT {
            let row = y * WIDTH;
            reflected[row] = input[row + 1];
            reflected[row + 1..row + WIDTH].copy_from_slice(&input[row..row + WIDTH - 1]);
        }

        let token = CancellationToken::none();
        let (width, height) = (WIDTH as i32, HEIGHT as i32);
        let (output, reflected_output) = if in_place {
            // The C# passes the same array as source and destination.
            raw_chromatic_aberration::correct_in_place(&mut input, width, height, &optics, &token, false).unwrap();
            raw_chromatic_aberration::correct_in_place(&mut reflected, width, height, &optics, &token, true).unwrap();
            (input, reflected.clone())
        } else {
            let mut output = vec![0_u16; input.len()];
            let mut reflected_output = vec![0_u16; reflected.len()];
            raw_chromatic_aberration::copy_and_correct(&input, width, height, &mut output, &optics, &token, false).unwrap();
            raw_chromatic_aberration::copy_and_correct(&reflected, width, height, &mut reflected_output, &optics, &token, true).unwrap();
            (output, reflected_output)
        };
        for y in 0..HEIGHT {
            let row = y * WIDTH;
            assert_eq!(reflected[row], reflected_output[row]);
            assert_eq!(output[row..row + WIDTH - 1], reflected_output[row + 1..row + WIDTH]);
        }

        let bytes: Vec<u8> = output.iter().flat_map(|value| value.to_le_bytes()).collect();
        let hash: String = sha256(&bytes).iter().map(|byte| format!("{byte:02X}")).collect();
        assert_eq!(EXPECTED, hash, "in_place = {in_place}");
    }
}

fn create_profile() -> Vec<u8> {
    let radii: [u16; 5] = [17, 31, 39, 54, 78];
    let red: [u16; 5] = [0x4185, 0x4500, 0x4ae3, 0x1000, 0x3e15];
    let blue: [u16; 5] = [0x3c0a, 0x1000, 0x33d2, 0x4300, 0x5000];
    let mut packet = vec![0_u8; 0x3da];
    let mut set_word = |offset: usize, value: u16| packet[offset..offset + 2].copy_from_slice(&value.to_le_bytes());
    set_word(0, 0x3061);
    set_word(0x20, 4400);
    set_word(0x82, radii.len() as u16);
    set_word(0x3d8, 0x40);
    for i in 0..radii.len() {
        let offset = i * size_of::<u16>();
        set_word(0x252 + offset, red[i]);
        set_word(0x280 + offset, blue[i]);
        set_word(0x2ae + offset, radii[i]);
    }
    packet
}

/// `SHA256.HashData` (FIPS 180-4), for the one hash this test compares; the crate's SHA-256
/// dependency belongs to the `color` feature, which these tests must not need.
fn sha256(data: &[u8]) -> [u8; 32] {
    #[rustfmt::skip]
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
        0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
        0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
        0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
        0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
        0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
        0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
    ];
    #[rustfmt::skip]
    let mut state: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
    ];

    let mut message = data.to_vec();
    message.push(0x80);
    while message.len() % 64 != 56 {
        message.push(0);
    }
    message.extend_from_slice(&(data.len() as u64 * 8).to_be_bytes());

    for block in message.chunks_exact(64) {
        let mut w = [0_u32; 64];
        for (index, word) in block.chunks_exact(4).enumerate() {
            w[index] = u32::from_be_bytes([word[0], word[1], word[2], word[3]]);
        }
        for index in 16..64 {
            let s0 = w[index - 15].rotate_right(7) ^ w[index - 15].rotate_right(18) ^ (w[index - 15] >> 3);
            let s1 = w[index - 2].rotate_right(17) ^ w[index - 2].rotate_right(19) ^ (w[index - 2] >> 10);
            w[index] = w[index - 16].wrapping_add(s0).wrapping_add(w[index - 7]).wrapping_add(s1);
        }

        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = state;
        for index in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let choice = (e & f) ^ (!e & g);
            let first = h.wrapping_add(s1).wrapping_add(choice).wrapping_add(K[index]).wrapping_add(w[index]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let majority = (a & b) ^ (a & c) ^ (b & c);
            let second = s0.wrapping_add(majority);
            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(first);
            d = c;
            c = b;
            b = a;
            a = first.wrapping_add(second);
        }

        for (value, added) in state.iter_mut().zip([a, b, c, d, e, f, g, h]) {
            *value = value.wrapping_add(added);
        }
    }

    let mut hash = [0_u8; 32];
    for (bytes, value) in hash.chunks_exact_mut(4).zip(state) {
        bytes.copy_from_slice(&value.to_be_bytes());
    }
    hash
}

#[test]
fn sha256_of_the_standard_test_vector() {
    let hash: String = sha256(b"abc").iter().map(|byte| format!("{byte:02x}")).collect();
    assert_eq!("ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad", hash);
}
