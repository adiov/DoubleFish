//! Decoder regressions exercised with an optional recording.

use super::clip::{clip_or_skip, recording_reference};
use super::{assert_equal_precision, assert_in_range, unique_name};
use crate::*;

fn none() -> CancellationToken {
    CancellationToken::none()
}

fn samples(size: CrxSize) -> usize {
    size.width as usize * size.height as usize
}

#[test]
fn full_band_workers_preserve_bayer_at_both_scales_and_after_seeking() {
    let Some(clip) =
        clip_or_skip("full_band_workers_preserve_bayer_at_both_scales_and_after_seeking")
    else {
        return;
    };
    let file = CrmFile::open(clip).unwrap();
    let stream = &file.video().stream;
    let mut regular = CrxDecoder::new(stream, 4).unwrap();
    let mut staged = CrxDecoder::with_finest_bands(stream, 4, true).unwrap();
    let full = stream.get_mosaic_size(CrxScale::Full);
    let mut expected = vec![0u16; samples(full)];
    let mut actual = vec![0u16; expected.len()];

    let tail = file.frame_count() - 1;
    let previous = (tail - 1).max(0);
    for (frame, scale) in [
        (0, CrxScale::Quarter),
        (tail, CrxScale::Full),
        (previous, CrxScale::Quarter),
        (previous, CrxScale::Full),
        (tail, CrxScale::Full),
    ] {
        regular
            .decode_bayer_file(&file, frame, scale, &mut expected, &none())
            .unwrap();
        staged
            .decode_bayer_file(&file, frame, scale, &mut actual, &none())
            .unwrap();
        let count = samples(stream.get_mosaic_size(scale));
        assert!(
            expected[..count] == actual[..count],
            "frame {frame} at 1/{}",
            scale as i32
        );
    }
}

#[test]
fn progressive_component_workers_preserve_pixels_after_cancellation_and_seeking() {
    let Some(clip) = clip_or_skip(
        "progressive_component_workers_preserve_pixels_after_cancellation_and_seeking",
    ) else {
        return;
    };
    let file = CrmFile::open(clip).unwrap();
    let stream = &file.video().stream;
    let mut regular = CrxDecoder::with_finest_bands(stream, 4, true).unwrap();
    let mut progressive = CrxDecoder::with_options(stream, 4, true, true).unwrap();
    let size = stream.get_mosaic_size(CrxScale::Full);
    let mut expected = vec![0i16; samples(size)];
    let mut actual = vec![0i16; expected.len()];

    let mut compare_components =
        |regular: &mut CrxDecoder, progressive: &mut CrxDecoder, frame: i32| {
            regular
                .decode_components_file(&file, frame, CrxScale::Full, &mut expected, &none())
                .unwrap();
            progressive
                .decode_components_file(&file, frame, CrxScale::Full, &mut actual, &none())
                .unwrap();
            assert!(expected == actual, "components of frame {frame}");
        };

    compare_components(&mut regular, &mut progressive, 0);
    let tail = file.frame_count() - 1;
    let cancelled = CancellationToken::cancellable();
    cancelled.cancel();
    let mut scratch = vec![0i16; samples(size)];
    let cancel_error = progressive
        .decode_components_file(&file, tail, CrxScale::Full, &mut scratch, &cancelled)
        .unwrap_err();
    assert!(cancel_error.is_canceled());
    compare_components(&mut regular, &mut progressive, tail);
    compare_components(&mut regular, &mut progressive, (tail - 1).max(0));

    // Switching to ordinary Bayer must decode the same index without using the staged-row handoff.
    // (The C# reuses the component buffers reinterpreted as ushort; here they are buffers of their own.)
    let mut expected_bayer = vec![0u16; samples(size)];
    let mut actual_bayer = vec![0u16; samples(size)];
    regular
        .decode_bayer_file(&file, tail, CrxScale::Full, &mut expected_bayer, &none())
        .unwrap();
    progressive
        .decode_bayer_file(&file, tail, CrxScale::Full, &mut actual_bayer, &none())
        .unwrap();
    assert!(expected_bayer == actual_bayer);
    compare_components(&mut regular, &mut progressive, tail);
}

/// Mean code of R, G1, G2, B over the cells that lie inside a rectangle of the full Bayer frame.
fn region_means(
    decoder: &mut CrxDecoder,
    file: &CrmFile,
    frame: i32,
    scale: CrxScale,
    bayer: CrxRect,
) -> [f64; 4] {
    let s = scale as i32;
    let p = file.video().stream.get_plane_size(scale);
    let n = samples(p);
    let (mut r, mut g1, mut g2, mut b) =
        (vec![0u16; n], vec![0u16; n], vec![0u16; n], vec![0u16; n]);
    decoder
        .decode_bayer_planes_file(
            file,
            frame,
            scale,
            &mut r,
            &mut g1,
            &mut g2,
            &mut b,
            &none(),
        )
        .unwrap();
    let (x0, x1) = (
        (bayer.x / 2 + s - 1) / s,
        (bayer.x + bayer.width - 1) / 2 / s,
    );
    let (y0, y1) = (
        (bayer.y / 2 + s - 1) / s,
        (bayer.y + bayer.height - 1) / 2 / s,
    );
    let mut sum = [0.0f64; 4];
    let mut count: i64 = 0;
    for y in y0..=y1 {
        for x in x0..=x1 {
            let i = (y * p.width + x) as usize;
            sum[0] += r[i] as f64;
            sum[1] += g1[i] as f64;
            sum[2] += g2[i] as f64;
            sum[3] += b[i] as f64;
            count += 1;
        }
    }
    sum.map(|v| v / count as f64)
}

/// Check dark and whole-frame levels against the full decode, with and without calibration.
#[test]
fn reduced_scales_keep_the_level_of_the_full_decode() {
    let Some(reference) = recording_reference() else {
        return;
    };
    let Some(clip) = clip_or_skip("reduced_scales_keep_the_level_of_the_full_decode") else {
        return;
    };
    let file = CrmFile::open(clip).unwrap();
    let mut decoder = CrxDecoder::new(&file.video().stream, 4).unwrap();
    let window = file.video().picture_window;
    let [x, y, w, h] = reference.dark_region;
    let dark_region = CrxRect::new(x, y, w, h);
    let calibration = CrxReducedScaleCorrection::new(&reference.correction).unwrap();
    let last = file.frame_count() - 1;
    for frame in [0, last / 2, last] {
        let dark_full = region_means(&mut decoder, &file, frame, CrxScale::Full, dark_region);
        let window_full = region_means(&mut decoder, &file, frame, CrxScale::Full, window);
        for (scale, expected_red) in [CrxScale::Half, CrxScale::Quarter, CrxScale::Eighth]
            .into_iter()
            .zip(reference.uncorrected_red_bias)
        {
            decoder.set_reduced_scale_correction(Some(calibration.clone()));
            let dark = region_means(&mut decoder, &file, frame, scale, dark_region);
            let whole = region_means(&mut decoder, &file, frame, scale, window);
            for c in 0..4 {
                assert!(
                    (dark[c] - dark_full[c]).abs() <= 0.35,
                    "frame {frame}, 1/{}, colour {c}: dark gap {:.2} against {:.2} at full size",
                    scale as i32,
                    dark[c],
                    dark_full[c]
                );
                assert!(
                    (whole[c] - window_full[c]).abs() <= 0.15,
                    "frame {frame}, 1/{}, colour {c}: window mean {:.2} against {:.2} at full size",
                    scale as i32,
                    whole[c],
                    window_full[c]
                );
            }
            // The colour cast: red minus green and blue minus green must not move.
            let green = (dark[1] + dark[2]) / 2.0;
            let green_full = (dark_full[1] + dark_full[2]) / 2.0;
            assert_in_range((dark[0] - green) - (dark_full[0] - green_full), -0.25, 0.25);
            assert_in_range((dark[3] - green) - (dark_full[3] - green_full), -0.25, 0.25);

            decoder.set_reduced_scale_correction(Some(CrxReducedScaleCorrection::none()));
            let plain = region_means(&mut decoder, &file, frame, scale, dark_region);
            assert_in_range(
                plain[0] - dark_full[0],
                expected_red - 0.25,
                expected_red + 0.25,
            );
        }
    }
}

/// The file and buffer inputs produce identical measurements and agree with independent calibration.
#[test]
fn measured_correction_matches_the_reference() {
    let reference = recording_reference();
    let Some(clip) = clip_or_skip("measured_correction_matches_the_reference") else {
        return;
    };
    let file = CrmFile::open(clip).unwrap();
    let mut decoder = CrxDecoder::new(&file.video().stream, 4).unwrap();
    let mut sample = vec![0u8; file.max_frame_size() as usize];
    let frame = (file.frame_count() * 2 / 3).min(file.frame_count() - 1);
    let length = file.read_frame(frame, &mut sample).unwrap() as usize;
    let from_file = decoder
        .measure_reduced_scale_correction_file(&file, frame, &none())
        .unwrap();
    let from_span = decoder
        .measure_reduced_scale_correction(&sample[..length], &none())
        .unwrap();
    assert_eq!(from_file.offsets(), from_span.offsets());
    let Some(reference) = reference else { return };
    for (actual, expected) in from_file.offsets().iter().zip(reference.correction) {
        assert_in_range(actual - expected, -0.08, 0.08);
    }

    // The correction acts with the weights of the colour transform: red moves by b0 + 1510/1024 b3.
    let [x, y, w, h] = reference.dark_region;
    let dark_region = CrxRect::new(x, y, w, h);
    let mut only = [0.0f64; CrxReducedScaleCorrection::VALUE_COUNT];
    only[4] = 1.0; // plane 0 at 1/4
    only[7] = 2.0; // plane 3 at 1/4
    decoder.set_reduced_scale_correction(Some(CrxReducedScaleCorrection::none()));
    let plain = region_means(&mut decoder, &file, frame, CrxScale::Quarter, dark_region);
    decoder.set_reduced_scale_correction(Some(CrxReducedScaleCorrection::new(&only).unwrap()));
    let moved = region_means(&mut decoder, &file, frame, CrxScale::Quarter, dark_region);
    assert_equal_precision(1.0 + 2.0 * 1510.0 / 1024.0, plain[0] - moved[0], 1); // red
    assert_equal_precision(1.0, plain[3] - moved[3], 1); // blue: plane 0 only
                                                         // Greens: G moves by 1 - 2 * 585/1024; the plain transform also carries its quarter-code rounding term.
    assert_in_range(plain[1] - moved[1], -0.6, 0.3);
}

/// The corrected reduced decode is the same on every path (threads, span or file, planes or interleaved).
#[test]
fn corrected_reduced_decode_is_the_same_on_every_path() {
    let Some(clip) = clip_or_skip("corrected_reduced_decode_is_the_same_on_every_path") else {
        return;
    };
    let file = CrmFile::open(clip).unwrap();
    let s = &file.video().stream;
    let mut serial = CrxDecoder::new(s, 1).unwrap();
    let mut threaded = CrxDecoder::new(s, 4).unwrap();
    let calibration = serial
        .measure_reduced_scale_correction_file(&file, 0, &none())
        .unwrap();
    serial.set_reduced_scale_correction(Some(calibration.clone()));
    threaded.set_reduced_scale_correction(Some(calibration));
    let frame = (file.frame_count() - 1) / 2;
    for scale in [CrxScale::Half, CrxScale::Eighth] {
        let m = s.get_mosaic_size(scale);
        let p = s.get_plane_size(scale);
        let mut a = vec![0u16; samples(m)];
        let mut b = vec![0u16; a.len()];
        serial
            .decode_bayer_file(&file, frame, scale, &mut a, &none())
            .unwrap();
        threaded
            .decode_bayer_file(&file, frame, scale, &mut b, &none())
            .unwrap();
        assert!(a == b);
        let n = samples(p);
        let (mut r, mut g1, mut g2, mut bl) =
            (vec![0u16; n], vec![0u16; n], vec![0u16; n], vec![0u16; n]);
        serial
            .decode_bayer_planes_file(
                &file,
                frame,
                scale,
                &mut r,
                &mut g1,
                &mut g2,
                &mut bl,
                &none(),
            )
            .unwrap();
        let (pw, ph, mw) = (p.width as usize, p.height as usize, m.width as usize);
        for y in 0..ph {
            for x in 0..pw {
                let i = y * pw + x;
                let top = 2 * y * mw + 2 * x;
                if a[top] != r[i]
                    || a[top + 1] != g1[i]
                    || a[top + mw] != g2[i]
                    || a[top + mw + 1] != bl[i]
                {
                    panic!(
                        "interleaved and planar output differ at cell {x}, {y}, scale 1/{}",
                        scale as i32
                    );
                }
            }
        }
    }
}

/// Defect: a clip cut anywhere in the frame data could not be opened. A copy of the head of the
/// clip that ends inside frame 3 opens with three frames, and they decode like the originals.
#[test]
fn clip_cut_inside_frame_three_still_gives_its_first_three_frames() {
    use std::io::{Read, Write};

    let Some(clip) = clip_or_skip("clip_cut_inside_frame_three_still_gives_its_first_three_frames")
    else {
        return;
    };
    let file = CrmFile::open(clip).unwrap();
    assert!(!file.is_truncated());
    assert_eq!(file.frame_count(), file.declared_frame_count());
    let third = file.frames()[3];
    let cut_length = third.offset + third.size as i64 / 2;
    let path = std::env::temp_dir().join(unique_name("cut", "crm"));
    let run = || {
        {
            let mut source = std::fs::File::open(clip).unwrap();
            let mut target = std::fs::File::create(&path).unwrap();
            let mut buffer = vec![0u8; 1 << 20];
            let mut left = cut_length;
            while left > 0 {
                let want = (buffer.len() as i64).min(left) as usize;
                let got = source.read(&mut buffer[..want]).unwrap();
                assert!(got > 0);
                target.write_all(&buffer[..got]).unwrap();
                left -= got as i64;
            }
        }
        {
            let cut = CrmFile::open(&path).unwrap();
            assert!(cut.is_truncated());
            assert_eq!(3, cut.frame_count());
            assert_eq!(file.frame_count(), cut.declared_frame_count());
            assert_eq!(file.frames()[2], cut.frames()[2]);
            let mut decoder = CrxDecoder::new(&cut.video().stream, 4).unwrap();
            let m = cut.video().stream.get_mosaic_size(CrxScale::Quarter);
            let mut from_cut = vec![0u16; samples(m)];
            let mut from_whole = vec![0u16; from_cut.len()];
            decoder
                .decode_bayer_file(&cut, 2, CrxScale::Quarter, &mut from_cut, &none())
                .unwrap();
            decoder
                .decode_bayer_file(&file, 2, CrxScale::Quarter, &mut from_whole, &none())
                .unwrap();
            assert!(from_cut == from_whole);
            assert!(decoder
                .decode_bayer_file(&cut, 3, CrxScale::Quarter, &mut from_cut, &none())
                .unwrap_err()
                .is_argument_out_of_range());
        }
        let strict = CrmFile::open_with(&path, true).unwrap_err();
        assert!(strict.is_format());
        assert!(strict.message().contains("Frame 3"));
    };
    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(run));
    let _ = std::fs::remove_file(&path);
    if let Err(panic) = outcome {
        std::panic::resume_unwind(panic);
    }
}

/// Defect: a token cancelled before the call was only noticed after the file read and the
/// quantiser table (3 to 4 ms). It now stops before the frame is read; a token cancelled during
/// the decode stops it well inside one frame time.
#[test]
fn cancellation_is_prompt() {
    let Some(clip) = clip_or_skip("cancellation_is_prompt") else {
        return;
    };
    let file = CrmFile::open(clip).unwrap();
    let s = &file.video().stream;
    let m = s.get_mosaic_size(CrxScale::Full);
    let mut mosaic = vec![0u16; samples(m)];
    for plane_threads in [1, 4] {
        let mut decoder = CrxDecoder::new(s, plane_threads).unwrap();
        decoder
            .decode_bayer_file(&file, 0, CrxScale::Full, &mut mosaic, &none())
            .unwrap(); // warm
        let cancelled = CancellationToken::cancellable();
        cancelled.cancel();
        let mut times = [0.0f64; 21];
        for (i, time) in times.iter_mut().enumerate() {
            let start = std::time::Instant::now();
            let error = decoder
                .decode_bayer_file(
                    &file,
                    i as i32 % file.frame_count(),
                    CrxScale::Full,
                    &mut mosaic,
                    &cancelled,
                )
                .unwrap_err();
            *time = start.elapsed().as_secs_f64() * 1000.0;
            assert!(error.is_canceled());
        }
        times.sort_by(|a, b| a.total_cmp(b));
        // The median, so that one slow first call does not matter. Before the fix every call took
        // 3 to 4 ms (file read plus quantiser table); now it is some microseconds (README).
        assert!(
            times[10] < 0.5,
            "a cancelled token was noticed after {:.3} ms (median of 21)",
            times[10]
        );

        // The decoder is intact afterwards.
        let mut again = vec![0u16; mosaic.len()];
        decoder
            .decode_bayer_file(&file, 0, CrxScale::Full, &mut again, &none())
            .unwrap();
        assert!(mosaic == again);
    }
}
