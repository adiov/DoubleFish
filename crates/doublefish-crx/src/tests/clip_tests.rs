//! Decoder checks using an optional recording and independently supplied reference data.

use super::assert_in_range;
use super::clip::{clip_or_skip, recording_reference, truth_or_skip};
use super::dotnet_random::DotnetRandom;
use super::synthetic_tests::forward;
use crate::*;

fn none() -> CancellationToken {
    CancellationToken::none()
}

fn samples(size: CrxSize) -> usize {
    size.width as usize * size.height as usize
}

#[test]
fn container_describes_the_clip() {
    let reference = recording_reference();
    let Some(clip) = clip_or_skip("container_describes_the_clip") else {
        return;
    };
    let file = CrmFile::open(clip).unwrap();
    let video = file.video();
    let s = &video.stream;
    let w = video.picture_window;
    assert_eq!(file.frame_count(), file.declared_frame_count());
    assert!(video.frame_rate() > 0.0);
    assert!(w.x >= 0 && w.y >= 0 && w.width > 0 && w.height > 0);
    assert!(w.x + w.width <= s.coded_width && w.y + w.height <= s.coded_height);
    assert_eq!(
        Some(file.max_frame_size()),
        file.frames().iter().map(|f| f.size).max()
    );
    if let Some(reference) = reference {
        let first = file.frames()[0];
        let actual = serde_json::json!({
            "frame_count": file.frame_count(),
            "frame_rate": [video.frame_rate_numerator, video.frame_rate_denominator],
            "picture_window": [w.x, w.y, w.width, w.height],
            "version": s.version,
            "coded_size": [s.coded_width, s.coded_height],
            "bits_per_sample": s.bits_per_sample,
            "plane_count": s.plane_count,
            "encoding_type": s.encoding_type,
            "wavelet_levels": s.wavelet_levels,
            "tile_count": s.tile_count(),
            "cfa_layout": s.cfa_layout.name_upper(),
            "first_entry": [first.offset, first.size],
            "color_adjust": video.color_adjust,
            "max_frame_size": file.max_frame_size()
        });
        assert!(
            reference.container == actual,
            "container metadata differs from the reference"
        );
    }
}

#[test]
fn full_decode_equals_independent_decoder_bit_for_bit() {
    let Some((clip, truth_folder)) =
        truth_or_skip("full_decode_equals_independent_decoder_bit_for_bit")
    else {
        return;
    };
    let file = CrmFile::open(clip).unwrap();
    let mut decoder = CrxDecoder::new(&file.video().stream, 4).unwrap();
    let size = file.video().stream.get_mosaic_size(CrxScale::Full);
    let mut mosaic = vec![0u16; samples(size)];
    let last = file.frame_count() - 1;
    let mut frames = vec![0, 1.min(last), 2.min(last), last / 2, last];
    frames.sort_unstable();
    frames.dedup();
    for frame in frames {
        decoder
            .decode_bayer_file(&file, frame, CrxScale::Full, &mut mosaic, &none())
            .unwrap();
        let truth = std::fs::read(truth_folder.join(format!("libraw-{frame}.raw16"))).unwrap();
        assert_eq!(mosaic.len() * 2, truth.len());
        let same = mosaic
            .iter()
            .zip(truth.as_chunks::<2>().0)
            .all(|(&ours, theirs)| ours.to_le_bytes() == *theirs);
        assert!(same, "frame {frame} differs from the reference decode");
    }
}

#[test]
fn plane_threads_and_input_paths_give_the_same_result() {
    let Some(clip) = clip_or_skip("plane_threads_and_input_paths_give_the_same_result") else {
        return;
    };
    let file = CrmFile::open(clip).unwrap();
    let s = &file.video().stream;
    let mut serial = CrxDecoder::new(s, 1).unwrap();
    let mut threaded = CrxDecoder::new(s, 4).unwrap();
    let mut sample = vec![0u8; file.max_frame_size() as usize];
    let length = file.read_frame(3, &mut sample).unwrap() as usize;
    for scale in [CrxScale::Full, CrxScale::Quarter] {
        let m = s.get_mosaic_size(scale);
        let p = s.get_plane_size(scale);
        let mut a = vec![0u16; samples(m)];
        let mut b = vec![0u16; a.len()];
        serial
            .decode_bayer(&sample[..length], scale, &mut a, &none())
            .unwrap();
        threaded
            .decode_bayer_file(&file, 3, scale, &mut b, &none())
            .unwrap();
        assert!(
            a == b,
            "plane threads change the result at 1/{}",
            scale as i32
        );

        // The four separate colour planes are the de-interleaved mosaic (RGGB).
        let n = samples(p);
        let (mut r, mut g1, mut g2, mut bl) =
            (vec![0u16; n], vec![0u16; n], vec![0u16; n], vec![0u16; n]);
        threaded
            .decode_bayer_planes_file(&file, 3, scale, &mut r, &mut g1, &mut g2, &mut bl, &none())
            .unwrap();
        let (pw, ph, mw) = (p.width as usize, p.height as usize, m.width as usize);
        for y in (0..ph).step_by(7) {
            for x in 0..pw {
                let i = y * pw + x;
                let top = 2 * y * mw + 2 * x;
                assert_eq!(a[top], r[i]);
                assert_eq!(a[top + 1], g1[i]);
                assert_eq!(a[top + mw], g2[i]);
                assert_eq!(a[top + mw + 1], bl[i]);
            }
        }
    }
}

/// The defined relation of reduced scales: the component planes at 1/2, 1/4, 1/8 are exactly the LL
/// band of one, two, three forward 5/3 steps (vertical, then horizontal) applied to the full planes.
/// No rescaling: the LL band of the reversible 5/3 lifting has unit gain for constant signals.
#[test]
fn reduced_scales_are_the_low_pass_bands_of_the_full_decode() {
    let Some(clip) = clip_or_skip("reduced_scales_are_the_low_pass_bands_of_the_full_decode")
    else {
        return;
    };
    let file = CrmFile::open(clip).unwrap();
    let s = &file.video().stream;
    let mut decoder = CrxDecoder::new(s, 4).unwrap();
    for frame in [0, (file.frame_count() - 1) / 2] {
        let full = s.get_plane_size(CrxScale::Full);
        let full_count = samples(full);
        let mut components = vec![0i16; 4 * full_count];
        decoder
            .decode_components_file(&file, frame, CrxScale::Full, &mut components, &none())
            .unwrap();
        let mut planes: Vec<Vec<i32>> = (0..4)
            .map(|p| {
                components[p * full_count..(p + 1) * full_count]
                    .iter()
                    .map(|&v| v as i32)
                    .collect()
            })
            .collect();
        let (mut w, mut h) = (full.width as usize, full.height as usize);
        for scale in [CrxScale::Half, CrxScale::Quarter, CrxScale::Eighth] {
            let size = s.get_plane_size(scale);
            let count = samples(size);
            let mut reduced = vec![0i16; 4 * count];
            decoder
                .decode_components_file(&file, frame, scale, &mut reduced, &none())
                .unwrap();
            for p in 0..4 {
                planes[p] = forward_low_low(&planes[p], w, h);
                let actual = &reduced[p * count..(p + 1) * count];
                let expected = &planes[p];
                assert_eq!(expected.len(), actual.len());
                for i in 0..expected.len() {
                    if expected[i] != actual[i] as i32 {
                        panic!(
                            "frame {frame}, scale 1/{}, plane {p}, sample {i}: LL band {}, reduced decode {}",
                            scale as i32, expected[i], actual[i]
                        );
                    }
                }
            }
            w = size.width as usize;
            h = size.height as usize;

            // Without the level correction the reduced output is the colour transform of those planes.
            let mut mosaic = vec![0u16; 4 * count];
            decoder.set_reduced_scale_correction(Some(CrxReducedScaleCorrection::none()));
            decoder
                .decode_bayer_file(&file, frame, scale, &mut mosaic, &none())
                .unwrap();
            decoder.set_reduced_scale_correction(Some(CrxReducedScaleCorrection::default()));
            assert_mosaic_is_colour_transform(&planes, size, &mosaic, s.median_bits);
        }
    }
}

/// One forward 5/3 level: columns first, then rows; returns the LL band.
fn forward_low_low(plane: &[i32], width: usize, height: usize) -> Vec<i32> {
    let (low_h, low_w) = (height.div_ceil(2), width.div_ceil(2));
    let mut vertical = vec![0i32; width * low_h];
    let mut column = vec![0i32; height];
    let mut l = vec![0i32; low_h];
    let mut hh = vec![0i32; height / 2];
    for x in 0..width {
        for y in 0..height {
            column[y] = plane[y * width + x];
        }
        forward(&column, &mut l, &mut hh);
        for y in 0..low_h {
            vertical[y * width + x] = l[y];
        }
    }
    let mut result = vec![0i32; low_w * low_h];
    let mut high = vec![0i32; width / 2];
    for y in 0..low_h {
        forward(
            &vertical[y * width..(y + 1) * width],
            &mut result[y * low_w..(y + 1) * low_w],
            &mut high,
        );
    }
    result
}

/// Scalar re-statement of the encoding type 3 colour transform (reference note 08, section 4.4).
fn assert_mosaic_is_colour_transform(
    planes: &[Vec<i32>],
    size: CrxSize,
    mosaic: &[u16],
    bits: i32,
) {
    let median = (1i32 << (bits - 1)) << 10;
    let max = (1i32 << bits) - 1;
    let (sw, sh) = (size.width as usize, size.height as usize);
    let mw = 2 * sw;
    for y in 0..sh {
        for x in 0..sw {
            let i = y * sw + x;
            let (p0, p1, p2, p3) = (planes[0][i], planes[1][i], planes[2][i], planes[3][i]);
            let mut gr = median + (p0 << 10) - 168 * p1 - 585 * p3;
            let magnitude = ((gr.abs() + 512) >> 9) & !1;
            gr = if gr < 0 { -magnitude } else { magnitude };
            let r = ((median + (p0 << 10) + 1510 * p3 + 512) >> 10).clamp(0, max);
            let g1 = ((p2 + gr + 1) >> 1).clamp(0, max);
            let g2 = ((gr - p2 + 1) >> 1).clamp(0, max);
            let b = ((median + (p0 << 10) + 1927 * p1 + 512) >> 10).clamp(0, max);
            let top = 2 * y * mw + 2 * x;
            if mosaic[top] as i32 != r
                || mosaic[top + 1] as i32 != g1
                || mosaic[top + mw] as i32 != g2
                || mosaic[top + mw + 1] as i32 != b
            {
                panic!("colour transform differs at cell {x}, {y}");
            }
        }
    }
}

#[test]
fn frame_parallel_decoders_are_independent() {
    let Some(clip) = clip_or_skip("frame_parallel_decoders_are_independent") else {
        return;
    };
    let file = CrmFile::open(clip).unwrap();
    let s = &file.video().stream;
    let m = s.get_mosaic_size(CrxScale::Half);
    let frames: [i32; 8] = std::array::from_fn(|i| (file.frame_count() - 1) * i as i32 / 7);
    let mut sequential = [0u64; 8];
    {
        let mut decoder = CrxDecoder::new(s, 1).unwrap();
        let mut buffer = vec![0u16; samples(m)];
        for i in 0..frames.len() {
            decoder
                .decode_bayer_file(&file, frames[i], CrxScale::Half, &mut buffer, &none())
                .unwrap();
            sequential[i] = hash(&buffer);
        }
    }
    let mut parallel = [0u64; 8];
    let file = &file;
    std::thread::scope(|scope| {
        let workers: Vec<_> = (0..4usize)
            .map(|worker| {
                scope.spawn(move || {
                    let mut decoder = CrxDecoder::new(s, 1).unwrap();
                    let mut buffer = vec![0u16; samples(m)];
                    let mut hashes = Vec::new();
                    for _round in 0..2 {
                        hashes.clear();
                        for i in (worker..frames.len()).step_by(4) {
                            decoder
                                .decode_bayer_file(
                                    file,
                                    frames[i],
                                    CrxScale::Half,
                                    &mut buffer,
                                    &none(),
                                )
                                .unwrap();
                            hashes.push((i, hash(&buffer)));
                        }
                    }
                    hashes
                })
            })
            .collect();
        for worker in workers {
            for (i, value) in worker.join().unwrap() {
                parallel[i] = value;
            }
        }
    });
    assert_eq!(sequential, parallel);
    if recording_reference().is_some() {
        let mut distinct = sequential.to_vec();
        distinct.sort_unstable();
        distinct.dedup();
        assert_eq!(
            frames.len().min(file.frame_count() as usize),
            distinct.len()
        );
    }
}

fn hash(data: &[u16]) -> u64 {
    let mut h = 1469598103934665603u64;
    for &v in data {
        h = (h ^ v as u64).wrapping_mul(1099511628211);
    }
    h
}

#[test]
fn truncated_and_damaged_frames_fail_cleanly() {
    let Some(clip) = clip_or_skip("truncated_and_damaged_frames_fail_cleanly") else {
        return;
    };
    let file = CrmFile::open(clip).unwrap();
    let s = &file.video().stream;
    let mut decoder = CrxDecoder::new(s, 2).unwrap();
    let mut sample = vec![0u8; file.max_frame_size() as usize];
    let length = file.read_frame(1, &mut sample).unwrap() as usize;
    let m = s.get_mosaic_size(CrxScale::Quarter);
    let mut mosaic = vec![0u16; samples(m)];

    // Truncation at any point is reported: the header states sizes that no longer fit.
    let header = s.frame_header_size as usize;
    for cut in [
        0,
        header / 8,
        header - 1,
        header,
        header + (length - header) / 8,
        length / 2,
        length - 1,
    ] {
        let error = decoder
            .decode_bayer(&sample[..cut], CrxScale::Quarter, &mut mosaic, &none())
            .unwrap_err();
        assert!(error.is_format(), "cut at {cut}: {error:?}");
    }

    // Damaged bytes: either a format error or a (wrong) picture, never another failure.
    let mut random = DotnetRandom::new(1234);
    let mut rejected = 0;
    for trial in 0..60 {
        let mut damaged = sample[..length].to_vec();
        let burst = (if trial % 3 == 0 { 2000 } else { 8 }).min(length - header);
        // Every third trial hits the header, the others the quantiser table or the sub-band data.
        let start = if trial % 3 == 1 {
            random.next_range(0, s.frame_header_size)
        } else {
            random.next_range(s.frame_header_size, (length - burst + 1) as i32)
        } as usize;
        let mut i = 0;
        while i < burst && start + i < length {
            damaged[start + i] = random.next(256) as u8;
            i += 1;
        }
        match decoder.decode_bayer(&damaged, CrxScale::Quarter, &mut mosaic, &none()) {
            Ok(()) => {}
            Err(CrxError::Format(_)) | Err(CrxError::NotSupported(_)) => rejected += 1,
            Err(other) => panic!("trial {trial}: unexpected failure {other:?}"),
        }
    }
    assert!(
        rejected > 0,
        "at least some damaged frames must be detected"
    );

    // The decoder is still usable afterwards.
    decoder
        .decode_bayer(&sample[..length], CrxScale::Quarter, &mut mosaic, &none())
        .unwrap();
    let mut again = vec![0u16; mosaic.len()];
    let mut fresh = CrxDecoder::new(s, 1).unwrap();
    fresh
        .decode_bayer_file(&file, 1, CrxScale::Quarter, &mut again, &none())
        .unwrap();
    assert!(mosaic == again);
}

#[test]
fn cancellation_stops_the_decode() {
    let Some(clip) = clip_or_skip("cancellation_stops_the_decode") else {
        return;
    };
    let file = CrmFile::open(clip).unwrap();
    let s = &file.video().stream;
    let m = s.get_mosaic_size(CrxScale::Full);
    let mut mosaic = vec![0u16; samples(m)];
    for plane_threads in [1, 4] {
        let mut decoder = CrxDecoder::new(s, plane_threads).unwrap();
        let cancelled = CancellationToken::cancellable();
        cancelled.cancel();
        assert!(decoder
            .decode_bayer_file(&file, 0, CrxScale::Full, &mut mosaic, &cancelled)
            .unwrap_err()
            .is_canceled());

        // A token that is cancelled after 5 ms (`new CancellationTokenSource(TimeSpan.FromMilliseconds(5))`).
        let timed = CancellationToken::cancellable();
        let timer = {
            let timed = timed.clone();
            std::thread::spawn(move || {
                std::thread::sleep(std::time::Duration::from_millis(5));
                timed.cancel();
            })
        };
        let watch = std::time::Instant::now();
        let mut outcome = Ok(());
        for i in 0..50 {
            outcome = decoder.decode_bayer_file(
                &file,
                i % file.frame_count(),
                CrxScale::Full,
                &mut mosaic,
                &timed,
            );
            if outcome.is_err() {
                break;
            }
        }
        match outcome {
            Ok(()) => panic!("the decode loop ignored the cancellation"),
            Err(error) => assert!(error.is_canceled(), "{error:?}"),
        }
        assert!(
            watch.elapsed().as_millis() < 2000,
            "cancellation took too long"
        );
        timer.join().unwrap();
    }
}

#[test]
fn preview_reaches_the_predicted_clip_level() {
    let Some(reference) = recording_reference() else {
        return;
    };
    let Some(clip) = clip_or_skip("preview_reaches_the_predicted_clip_level") else {
        return;
    };
    let file = CrmFile::open(clip).unwrap();
    let s = &file.video().stream;
    let mut decoder = CrxDecoder::new(s, 4).unwrap();
    let m = s.get_mosaic_size(CrxScale::Quarter);
    let mut mosaic = vec![0u16; samples(m)];
    decoder.set_reduced_scale_correction(Some(
        CrxReducedScaleCorrection::new(&reference.correction).unwrap(),
    ));
    decoder
        .decode_bayer_file(&file, 0, CrxScale::Quarter, &mut mosaic, &none())
        .unwrap();
    let window = file.video().get_picture_window(CrxScale::Quarter);
    assert_eq!(
        reference.quarter_window,
        [window.x, window.y, window.width, window.height]
    );
    let mut rgb = vec![0u16; (3 * (window.width / 2) * (window.height / 2)) as usize];
    let matrix =
        CrxPreview::camera_to_cinema_gamut(file.video().color_adjust.as_deref().unwrap()).unwrap();
    CrxPreview::new(&CrxPreviewOptions {
        camera_to_cinema_gamut: Some(matrix.to_vec()),
        range_index: reference.preview_range_index,
        ..Default::default()
    })
    .unwrap()
    .develop(
        &mosaic,
        m.width,
        m.height,
        s.cfa_layout,
        Some(window),
        &mut rgb,
    )
    .unwrap();
    rgb.sort_unstable();
    for (sample, [low, high]) in [
        (rgb[rgb.len() - 1], reference.preview_max),
        (rgb[rgb.len() / 20], reference.preview_fifth_percentile),
        (rgb[rgb.len() / 2], reference.preview_median),
    ] {
        assert_in_range(sample as f64 / 64.0, low, high);
    }
}

/// Not in the C# suite: the baseline build and the AVX2 build of the hot loops (`internal::cpu`)
/// decode the same picture at every scale, with and without the finest-band workers.
#[test]
fn both_builds_decode_the_same_picture() {
    let Some(clip) = clip_or_skip("both_builds_decode_the_same_picture") else {
        return;
    };
    let file = CrmFile::open(clip).unwrap();
    let s = &file.video().stream;
    let mut serial = CrxDecoder::new(s, 1).unwrap();
    let mut staged = CrxDecoder::with_finest_bands(s, 4, true).unwrap();
    let mut mosaic = vec![0u16; samples(s.get_mosaic_size(CrxScale::Full))];
    let mut components = vec![0i16; mosaic.len()];
    let hashes = super::oracle_tests::with_both_builds(|| {
        let mut hashes = Vec::new();
        for scale in CrxScale::ALL {
            let count = samples(s.get_mosaic_size(scale));
            serial
                .decode_bayer_file(&file, 3, scale, &mut mosaic, &none())
                .unwrap();
            hashes.push(hash(&mosaic[..count]));
            staged
                .decode_bayer_file(&file, 3, scale, &mut mosaic, &none())
                .unwrap();
            hashes.push(hash(&mosaic[..count]));
        }
        serial
            .decode_components_file(&file, 3, CrxScale::Full, &mut components, &none())
            .unwrap();
        hashes.push(components.iter().fold(0u64, |h, &v| {
            (h ^ v as u16 as u64).wrapping_mul(1099511628211)
        }));
        hashes
    });
    // Serial and staged decodes agree with each other as well.
    for pair in hashes[..8].chunks(2) {
        assert_eq!(pair[0], pair[1]);
    }
}
