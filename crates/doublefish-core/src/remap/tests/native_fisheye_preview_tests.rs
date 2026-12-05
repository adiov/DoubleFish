//! Port of tests/DoubleFish.Core.Tests/Remap/NativeFisheyePreviewTests.cs.

use super::fixtures;
use crate::api::{CalibrationSource, FactoryLensModel, MediaInfo, Rational};
use crate::remap::native_fisheye_preview::NativeFisheyePreview;
use crate::{CancellationToken, TimeSpan};

#[test]
fn quarter_places_reversed_fisheye_halves_in_the_measured_stereo_canvas() {
    const SOURCE_WIDTH: i32 = 3840;
    const SOURCE_HEIGHT: i32 = 2160;
    const OUTPUT_WIDTH: i32 = 1024;
    // `SyntheticClip.Info("clip.MP4", 3840, 2160) with { VideoCodec = "h264" }` in the C# (a test
    // helper of the Calibration tests): a ten-second 30000/1001 clip.
    let source = MediaInfo {
        path: "clip.MP4".to_string(),
        width: SOURCE_WIDTH,
        height: SOURCE_HEIGHT,
        frame_rate: Rational::new(30000, 1001),
        duration: TimeSpan::from_seconds(10.0),
        video_codec: "h264".to_string(),
        pixel_format: "yuv420p".to_string(),
        bit_depth: 8,
        ..MediaInfo::default()
    };
    let lens = FactoryLensModel {
        is_eos_r5c: true,
        source: CalibrationSource::ClipMetadata,
        ..fixtures::design_52mm_3840x2160_sensor_33_792()
    };
    let preview = NativeFisheyePreview::try_create(&source, Some(&lens), OUTPUT_WIDTH).expect("a preview");
    assert_eq!((OUTPUT_WIDTH, 512), (preview.width(), preview.height()));
    assert!(NativeFisheyePreview::try_create(&MediaInfo { path: "clip.CRM".to_string(), ..source.clone() }, Some(&lens), OUTPUT_WIDTH)
        .is_none());
    assert!(NativeFisheyePreview::try_create(&source, Some(&FactoryLensModel { is_eos_r5c: false, ..lens.clone() }), OUTPUT_WIDTH)
        .is_none());

    let (source_width, source_height) = (SOURCE_WIDTH as usize, SOURCE_HEIGHT as usize);
    let mut input = vec![0_u8; source_width * source_height * 3];
    for y in 0..source_height {
        for x in 0..source_width {
            let offset = (y * source_width + x) * 3;
            input[offset] = (x / 16) as u8;
            input[offset + 1] = (y / 10) as u8;
            input[offset + 2] = 127;
        }
    }

    let mut pixels = vec![0_u8; (preview.width() * preview.height() * 3) as usize];
    preview.render(&input, &mut pixels, &CancellationToken::none()).unwrap();

    // Compare both active strips and their black edge at the same scanline.
    let check = |x: usize, red: u8, green: u8, blue: u8| {
        let offset = (256 * OUTPUT_WIDTH as usize + x) * 3;
        assert_eq!((red, green, blue), (pixels[offset], pixels[offset + 1], pixels[offset + 2]), "x = {x}");
    };
    check(37, 0, 0, 0);
    check(38, 120, 107, 126);
    check(492, 238, 107, 126);
    check(493, 0, 0, 0);
    check(531, 0, 0, 0);
    check(532, 0, 107, 126);
    check(986, 119, 107, 127);
    check(987, 0, 0, 0);
}
