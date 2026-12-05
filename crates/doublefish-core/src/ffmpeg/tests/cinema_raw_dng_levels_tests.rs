//! Port of tests/DoubleFish.Core.Tests/FFmpeg/CinemaRawDngLevelsTests.cs.

use crate::ffmpeg::cinema_raw_dng_levels;
use crate::support::test_support::ScratchFolder;

#[test]
fn placeholder_black_level_uses_sensor_margins() {
    for big_endian in [false, true] {
        let folder = ScratchFolder::new("placeholder_black_level_uses_sensor_margins");
        let path = folder.path_text_of("placeholder.dng");
        write_bayer_dng(&path, 0, big_endian);

        assert_eq!(Some(255), cinema_raw_dng_levels::try_read_black_level(&path, 12), "big endian: {big_endian}");
    }
}

#[test]
fn recorded_black_level_takes_precedence() {
    let folder = ScratchFolder::new("recorded_black_level_takes_precedence");
    let path = folder.path_text_of("recorded.dng");
    write_bayer_dng(&path, 300, false);

    assert_eq!(Some(300), cinema_raw_dng_levels::try_read_black_level(&path, 12));
}

struct DngWriter {
    bytes: Vec<u8>,
    big_endian: bool,
    position: usize,
}

impl DngWriter {
    fn field(&mut self, tag: u16, data_type: u16, count: u32, value: u32) {
        let position = self.position;
        self.u16(position, tag);
        self.u16(position + 2, data_type);
        self.u32(position + 4, count);
        if data_type == 3 && count == 1 {
            self.u16(position + 8, value as u16);
        } else {
            self.u32(position + 8, value);
        }

        self.position += 12;
    }

    fn u16(&mut self, offset: usize, value: u16) {
        let bytes = if self.big_endian { value.to_be_bytes() } else { value.to_le_bytes() };
        self.bytes[offset..offset + 2].copy_from_slice(&bytes);
    }

    fn u32(&mut self, offset: usize, value: u32) {
        let bytes = if self.big_endian { value.to_be_bytes() } else { value.to_le_bytes() };
        self.bytes[offset..offset + 4].copy_from_slice(&bytes);
    }
}

fn write_bayer_dng(path: &str, black_level: u16, big_endian: bool) {
    const WIDTH: usize = 64;
    const HEIGHT: usize = 32;
    const FIELD_COUNT: usize = 10;
    const IFD_OFFSET: usize = 8;
    const AREA_OFFSET: usize = IFD_OFFSET + 2 + FIELD_COUNT * 12 + 4;
    const PIXEL_OFFSET: usize = AREA_OFFSET + 8;
    let mut writer = DngWriter { bytes: vec![0_u8; PIXEL_OFFSET + WIDTH * HEIGHT * 2], big_endian, position: IFD_OFFSET + 2 };
    writer.bytes[0] = if big_endian { b'M' } else { b'I' };
    writer.bytes[1] = writer.bytes[0];
    writer.u16(2, 42);
    writer.u32(4, IFD_OFFSET as u32);
    writer.u16(IFD_OFFSET, FIELD_COUNT as u16);

    writer.field(256, 3, 1, WIDTH as u32);
    writer.field(257, 3, 1, HEIGHT as u32);
    writer.field(258, 3, 1, 16);
    writer.field(259, 3, 1, 1);
    writer.field(273, 4, 1, PIXEL_OFFSET as u32);
    writer.field(277, 3, 1, 1);
    writer.field(278, 3, 1, HEIGHT as u32);
    writer.field(279, 4, 1, (WIDTH * HEIGHT * 2) as u32);
    writer.field(50714, 3, 1, u32::from(black_level));
    writer.field(50829, 3, 4, AREA_OFFSET as u32);

    writer.u16(AREA_OFFSET, 2);
    writer.u16(AREA_OFFSET + 2, 3);
    writer.u16(AREA_OFFSET + 4, (HEIGHT - 2) as u16);
    writer.u16(AREA_OFFSET + 6, (WIDTH - 3) as u16);
    for y in 0..HEIGHT {
        for x in 0..WIDTH {
            let covered = y < 2 || y >= HEIGHT - 2 || x < 3 || x >= WIDTH - 3;
            writer.u16(PIXEL_OFFSET + (y * WIDTH + x) * 2, if covered { 255 } else { 4095 });
        }
    }

    std::fs::write(path, &writer.bytes).expect("the DNG can be written");
}
