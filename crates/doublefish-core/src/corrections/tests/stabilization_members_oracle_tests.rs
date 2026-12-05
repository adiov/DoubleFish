//! Not a port of a C# test file: the members of `AutomaticStabilization`, `StabilizationLuma`,
//! `Mp4StabilizationLuma` and `RecordedLogStabilizationLuma` that need no decoder, compared with
//! the C# engine bit for bit on synthetic input (`Auto.cs` of the oracle project, see
//! `stabilization_oracle`). The C# side calls the private members through reflection; the loop of
//! the preview luma and the second half of `AnalyzeHybridVideoAsync`, which are parts of larger
//! methods, are copied there word for word.
//!
//! The last part is the processor half of
//! tests/DoubleFish.Core.Tests/Calibration/CudaStabilizationLumaTests.cs
//! (`ResidentLumaMatchesOrderedHostArithmeticAndKeepsTheRgbFrameUsable`): the "ordered host
//! arithmetic" that test expects of the device is what `write_luma` computes with fused luma.

use super::stabilization_chain_oracle_tests::model;
use super::stabilization_oracle::{self, hash, Comparison};
use crate::api::{MediaInfo, RawColorSpace, RawGamma, Rational, ViewerEye};
use crate::color::raw_profile_lut::RawProfileLut;
use crate::corrections::automatic_stabilization::{
    anchor_recorded_path, smooth, to_camera_path_angles, write_video_luma, Orientation, StabilizationDetectionMode,
    StabilizationStrength, TrackingView,
};
use crate::corrections::mp4_stabilization_luma::{self, Transfer};
use crate::corrections::numerics::{Quaternion, Vector3};
use crate::corrections::optical_rotation::{self, TrackedRay};
use crate::corrections::{recorded_log_stabilization_luma, stabilization_luma};
use crate::support::dotnet_math::fused_multiply_add_f32;
use crate::CancellationToken;

fn single(c: &mut Comparison) -> f32 {
    f32::from_bits(c.words.next() as u32)
}

fn vector3(c: &mut Comparison, actual: Vector3, what: &str) {
    c.single(actual.x, what);
    c.single(actual.y, what);
    c.single(actual.z, what);
}

#[test]
fn the_members_without_a_decoder_match_the_csharp_engine() {
    const TEST: &str = "the_members_without_a_decoder_match_the_csharp_engine";
    let Some(path) = stabilization_oracle::data_file(TEST, "auto.bin") else {
        return;
    };
    let mut c = Comparison::open(&path);
    let none = CancellationToken::none();

    // ---- Mp4StabilizationLuma.Decode ----
    for transfer in Transfer::VALUES {
        c.integer(transfer as i64, "transfer");
        for code in 0..1024 {
            c.single(mp4_stabilization_luma::decode(code, transfer), "Mp4StabilizationLuma.Decode");
            assert_eq!(
                mp4_stabilization_luma::decode(code, transfer).to_bits(),
                mp4_stabilization_luma::linear_luma(transfer)[code as usize].to_bits()
            );
        }
    }

    // ---- Mp4StabilizationLuma.Linearize, RecordedLogStabilizationLuma.Decode ----
    {
        const WIDTH: i32 = 64;
        const HEIGHT: i32 = 20;
        let count = (WIDTH * HEIGHT) as usize;
        let eight: Vec<u8> = (0..count).map(|i| hash(i as u32, 31) as u8).collect();
        let ten: Vec<u8> = (0..2 * count).map(|i| hash(i as u32, 32) as u8).collect();
        let mut luma = vec![0.0_f32; count];
        for (codes, eight_bit, full_range, transfer) in [
            (&eight, true, false, Transfer::Bt709Avc),
            (&eight, true, true, Transfer::CanonLog3FullAvc),
            (&ten, false, false, Transfer::Pq),
            (&ten, false, false, Transfer::CanonLog3Full),
        ] {
            luma.fill(0.0);
            mp4_stabilization_luma::linearize(
                codes,
                &mut luma,
                WIDTH,
                eight_bit,
                full_range,
                mp4_stabilization_luma::linear_luma(transfer),
                &none,
            )
            .unwrap();
            for &value in &luma {
                c.single(value, "Mp4StabilizationLuma.Linearize");
            }
        }

        luma.fill(0.0);
        recorded_log_stabilization_luma::decode(&ten, &mut luma, WIDTH, &none).unwrap();
        for &value in &luma {
            c.single(value, "RecordedLogStabilizationLuma.Decode");
        }

        let pixels: Vec<u8> = (0..3 * count).map(|i| hash(i as u32, 33) as u8).collect();
        write_video_luma(&pixels, WIDTH, HEIGHT, &mut luma, &none).unwrap();
        for &value in &luma {
            c.single(value, "the luma of a preview frame");
        }
    }

    // ---- StabilizationLuma: the linear table and WriteLuma ----
    {
        let linear = stabilization_luma::linear_bt709();
        assert_eq!(65536, linear.len());
        for &value in linear {
            c.integer(i64::from(value), "StabilizationLuma.LinearBt709");
        }

        const WIDTH: i32 = 2053;
        const HEIGHT: i32 = 3;
        let count = (WIDTH * HEIGHT) as usize;
        let mut rgb: Vec<u16> = (0..count * 3).map(|i| hash(i as u32, 41) as u16).collect();
        rgb[..3].fill(0);
        rgb[3..6].fill(u16::MAX);
        let color = RawProfileLut::for_output(RawColorSpace::Bt709, RawGamma::CanonLog2).unwrap();
        for fuse in [true, false] {
            let mut destination = vec![0.0_f32; count];
            stabilization_luma::write_luma(&color, linear, WIDTH, HEIGHT, &rgb, &mut destination, fuse, &none).unwrap();
            for &value in &destination {
                c.single(value, "StabilizationLuma.WriteLuma");
            }
        }

        // The ordered host arithmetic of CudaStabilizationLumaTests, with its identity transfer:
        // the C# expression of that test (the reference), the same expression here, and `write_luma`.
        let identity: Vec<u16> = (0..=u16::MAX).collect();
        let mut actual = vec![0.0_f32; WIDTH as usize];
        stabilization_luma::write_luma(&color, &identity, WIDTH, 1, &rgb[..WIDTH as usize * 3], &mut actual, true, &none)
            .unwrap();
        let mut mapped = [0_u16; 3];
        for pixel in 0..WIDTH as usize {
            let index = pixel * 3;
            color.sample(rgb[index], rgb[index + 1], rgb[index + 2], &mut mapped);
            let green = f32::from(mapped[1]) * 0.7152_f32;
            let code = fused_multiply_add_f32(
                f32::from(mapped[2]),
                0.0722_f32,
                fused_multiply_add_f32(f32::from(mapped[0]), 0.2126_f32, green),
            ) as i32;
            let expected = (code as f32 / 16383.0_f32).min(1.0);
            assert_eq!(expected.to_bits(), actual[pixel].to_bits(), "pixel {pixel}");
            c.single(actual[pixel], "ordered host arithmetic");
        }
    }

    // ---- A camera motion: an orientation every fifth frame, with a few large steps ----
    const FRAME_COUNT: i32 = 200;
    let samples = c.words.next() as usize;
    c.values += 1;
    let motion: Vec<Orientation> = (0..samples)
        .map(|_| {
            let frame = c.words.next() as i64;
            let pose = Quaternion::new(single(&mut c), single(&mut c), single(&mut c), single(&mut c));
            Orientation { frame, pose }
        })
        .collect();
    assert_eq!(41, motion.len());

    // ---- AutomaticStabilization.ToCameraPathAngles ----
    for orientation in &motion {
        vector3(&mut c, to_camera_path_angles(orientation.pose), "ToCameraPathAngles");
    }

    // ---- AutomaticStabilization.Smooth ----
    for fps in [30000.0 / 1001.0, 60000.0 / 1001.0] {
        for strength in [StabilizationStrength::Standard, StabilizationStrength::PrioritizeStability] {
            let result = smooth(&motion, FRAME_COUNT, fps, strength, &none).unwrap();
            c.integer(i64::from(result.frame_count()), "Smooth frames");
            for frame in 0..i64::from(result.frame_count()) {
                let rotation = result.get_correction(frame).unwrap();
                c.number(rotation.yaw_degrees, "Smooth yaw");
                c.number(rotation.pitch_degrees, "Smooth pitch");
                c.number(rotation.roll_degrees, "Smooth roll");
                assert_eq!(None, result.get_mask_correction(frame).unwrap());
            }
        }
    }

    // ---- The end of AutomaticStabilization.AnalyzeHybridVideoAsync ----
    {
        let measured: Vec<Vector3> =
            (0..FRAME_COUNT).map(|_| Vector3::new(single(&mut c), single(&mut c), single(&mut c))).collect();
        let source = MediaInfo { frame_rate: Rational::new(30000, 1001), ..MediaInfo::default() };
        for detection in [StabilizationDetectionMode::PrioritizeSpeed, StabilizationDetectionMode::PrioritizeAccuracy] {
            for tracked in [true, false] {
                let trajectory =
                    anchor_recorded_path(&source, &measured, tracked.then_some(motion.as_slice()), detection, &none).unwrap();
                c.integer(trajectory.frame_count() as i64, "anchored frames");
                for frame in 0..trajectory.frame_count() {
                    c.number(trajectory.path_pan()[frame], "anchored pan");
                    c.number(trajectory.path_tilt()[frame], "anchored tilt");
                    c.number(trajectory.path_roll()[frame], "anchored roll");
                }
            }
        }
    }

    // ---- AutomaticStabilization.TrackingView ----
    {
        let model = model().scale_to(1280, 675).unwrap();
        let source: Vec<f32> = (0..1280 * 675_u32)
            .map(|i| (hash((i % 1280) / 6, (i / 1280) / 6) & 1023) as f32 / 1023.0_f32)
            .collect();
        for eye in [ViewerEye::Left, ViewerEye::Right] {
            let view = TrackingView::new(&model, eye);
            for (x, y) in [(0.0, 0.0), (12.5, 300.25), (319.0, 319.0), (160.0, 159.5), (77.125, 3.0)] {
                vector3(&mut c, view.ray(x, y), "TrackingView.Ray");
            }

            c.integer(view.samples().len() as i64, "TrackingView samples");
            for &(offset, x, y) in view.samples() {
                c.integer(i64::from(offset), "TrackingView sample offset");
                c.single(x, "TrackingView sample x");
                c.single(y, "TrackingView sample y");
            }

            for value in view.render(&source) {
                c.single(value, "TrackingView.Render");
            }
        }
    }

    // ---- OpticalRotation.TryEstimate ----
    for test in 0..400 {
        let count = c.words.next() as usize;
        let rays: Vec<TrackedRay> = (0..count)
            .map(|_| {
                let before = Vector3::new(single(&mut c), single(&mut c), single(&mut c));
                let after = Vector3::new(single(&mut c), single(&mut c), single(&mut c));
                TrackedRay::new(before, after)
            })
            .collect();
        let (found, rotation) = optical_rotation::try_estimate(&rays);
        c.integer(i64::from(found), &format!("TryEstimate of case {test}"));
        c.single(rotation.x, "TryEstimate rotation");
        c.single(rotation.y, "TryEstimate rotation");
        c.single(rotation.z, "TryEstimate rotation");
        c.single(rotation.w, "TryEstimate rotation");
    }

    c.finish("members without a decoder");
}

/// The synthetic reduced preview of the oracle (`AutoDump.Preview`).
fn preview(frame: i32, luma: &mut Vec<f32>) {
    const WIDTH: i32 = 1280;
    const HEIGHT: i32 = 675;
    luma.clear();
    for y in 0..HEIGHT {
        for x in 0..WIDTH {
            let u = (x + 50000 + 3 * frame) as u32;
            let v = (y + 50000 + frame / 2) as u32;
            let code = 3 * (hash(u / 9, v / 9) & 255) as i32 + (hash(u / 3 + 555, v / 3) & 255) as i32;
            luma.push(code as f32 / 1020.0_f32);
        }
    }
}

#[test]
fn tracking_a_reduced_preview_matches_the_csharp_engine() {
    use crate::corrections::automatic_stabilization::track_async;
    use crate::TimeSpan;

    const TEST: &str = "tracking_a_reduced_preview_matches_the_csharp_engine";
    let Some(path) = stabilization_oracle::data_file(TEST, "track.bin") else {
        return;
    };
    let mut c = Comparison::open(&path);
    let none = CancellationToken::none();
    let model = model().scale_to(1280, 675).unwrap();
    let source = MediaInfo {
        path: "preview.mp4".to_string(),
        width: 1280,
        height: 675,
        frame_rate: Rational::new(30000, 1001),
        duration: TimeSpan::from_seconds(2.0),
        video_codec: "hevc".to_string(),
        pixel_format: "yuv420p".to_string(),
        bit_depth: 8,
        has_audio: false,
        ..MediaInfo::default()
    };
    for (frame_count, frame_step) in [(41, None), (30, Some(5))] {
        let mut progress: Vec<f64> = Vec::new();
        let result = track_async(
            &source,
            &model,
            &mut |frame, luma, _| {
                preview(frame as i32, luma);
                Ok(())
            },
            frame_count,
            Some(&mut |value| progress.push(value)),
            &none,
            frame_step,
        )
        .unwrap();
        c.integer(i64::from(result.is_some()), "TrackAsync has a result");
        c.integer(progress.len() as i64, "progress reports");
        for &value in &progress {
            c.number(value, "progress");
        }

        let Some((motion, frames)) = result else {
            continue;
        };
        c.integer(i64::from(frames), "frame count");
        c.integer(motion.len() as i64, "orientations");
        for orientation in &motion {
            c.integer(orientation.frame, "orientation frame");
            c.single(orientation.pose.x, "orientation");
            c.single(orientation.pose.y, "orientation");
            c.single(orientation.pose.z, "orientation");
            c.single(orientation.pose.w, "orientation");
        }
    }

    c.finish("tracking a reduced preview");
}
