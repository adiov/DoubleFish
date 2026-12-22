//! Host-neutral checks for linked frames. The camera and all pixel values are synthetic.

use super::*;
use crate::api::{ConversionSettings, StabilizationPath, VideoOutputLayout};
use crate::calibration::camera_attitude::Orientation;
use crate::link::tests::{media, settings};
use crate::support::test_support::ScratchFolder;
use crate::CancellationTokenSource;

fn renderer(mut config: ConversionSettings, layout: VideoOutputLayout, crop: TheaterCrop, large: bool) -> FrameRenderer {
    let folder = ScratchFolder::new("frame-renderer");
    let mut source = media(&folder);
    if large {
        source.width = 8192;
        source.height = 4320;
        let model = config.lens_model.as_ref().unwrap().scale_to(source.width, source.height).unwrap();
        config.left_eye = model.equivalent_ideal_fisheye(model.eye_in_left_half_of_frame());
        config.right_eye = model.equivalent_ideal_fisheye(model.eye_in_right_half_of_frame());
        config.output_eye_size_pixels = 4096;
        config.lens_model = Some(model);
    }
    let link = ClipLink::capture(&source, Some(12), &config, layout, crop, "test").unwrap();
    let mut renderer = FrameRenderer::new(Arc::new(link));
    // Keep tests independent of the user's plugin cache preference.
    renderer.budget = 1024 * 1024 * 1024;
    renderer
}

fn stereo(config: ConversionSettings) -> FrameRenderer {
    renderer(config, VideoOutputLayout::Stereo180, TheaterCrop::Wide, false)
}

fn setup(width: i32, height: i32) -> FrameSetup {
    let bounds = PixelBounds { x1: 0, y1: 0, x2: width, y2: height };
    FrameSetup {
        host: HostFrame {
            frame_width: width.into(), frame_height: height.into(), origin_x: 0.0, origin_y: 0.0,
            render_scale_x: 1.0, render_scale_y: 1.0,
        },
        source_bounds: bounds, output_bounds: bounds, render_window: bounds,
        stereo_source: StereoSource::BothEyes, scaling: InputScaling::Fit, view: View::SideBySide, source_frame: 0,
    }
}

fn render(renderer: &FrameRenderer, setup: FrameSetup, input: &[f32]) -> (RenderReport, Vec<f32>) {
    let src = setup.source_bounds;
    let dst = setup.output_bounds;
    let source = FloatRgbaImage::from_slice(input, src.width() as usize, src.height() as usize).unwrap();
    let mut pixels = vec![-7.0; (dst.width() * dst.height() * 4) as usize];
    let mut output = FloatRgbaImageMut::from_slice(&mut pixels, dst.width() as usize, dst.height() as usize).unwrap();
    let report = renderer.render(&setup, &source, &mut output, &CancellationToken::none()).unwrap();
    (report, pixels)
}

fn pixel(data: &[f32], width: usize, x: usize, y: usize) -> &[f32] {
    let start = 4 * (y * width + x);
    &data[start..start + 4]
}

/// A half-resolution version of the 1024 x 540 camera, with one or both halves delivered.
/// These values come from the camera coordinates, independently of the renderer's window.
fn positions(first: usize, width: usize) -> Vec<f32> {
    let mut pixels = Vec::with_capacity(width * 270 * 4);
    for row in 0..270 {
        for column in first..first + width {
            pixels.extend([(2.0 * column as f32 + 0.5) / 1024.0, (2.0 * row as f32 + 0.5) / 540.0, 0.5, 1.0]);
        }
    }
    pixels
}

#[test]
fn largest_even_eye_block_fits_the_visible_picture_and_is_centered() {
    use InputScaling::{Fill, Fit, Stretch};
    use StereoSource::{BothEyes, OneEye};
    use VideoOutputLayout::{Mono180, Stereo180, StereoTheater};
    use View::{Left, Right, SideBySide};
    for (w, h, stereo_source, scaling, view, layout, expected) in [
        (3840, 1920, BothEyes, Fit, SideBySide, Stereo180, (1820, 1820, 100, 50)),
        (3840, 1920, BothEyes, Fill, SideBySide, Stereo180, (1920, 1920, 0, 0)),
        (2160, 2160, BothEyes, Fit, SideBySide, Stereo180, (1080, 1080, 0, 540)),
        (4096, 4096, OneEye(ViewerEye::Right), Fill, Right, Stereo180, (4096, 4096, 0, 0)),
        (4096, 4096, OneEye(ViewerEye::Left), Fill, Left, StereoTheater, (4096, 2304, 0, 896)),
        (1920, 1080, BothEyes, Stretch, Left, Mono180, (1080, 1080, 420, 0)),
        (1, 1, BothEyes, Fit, SideBySide, Stereo180, (0, 0, 0, 0)),
    ] {
        let renderer = renderer(settings(), layout, TheaterCrop::Wide, true);
        let setup = FrameSetup { stereo_source, scaling, view, ..setup(w, h) };
        let placement = Placement::new(renderer.link(), &setup, setup.source_bounds).unwrap();
        let eyes = renderer.eyes(&setup).len() as i64;
        assert_eq!(placement.block(renderer.link(), eyes), expected, "{setup:?} {layout:?}");
    }
    let (report, data) = render(&stereo(settings()), setup(1, 1), &[1.0; 4]);
    assert_eq!(report.plans_built, 0);
    assert_eq!(data, [0.0; 4]);
}

#[test]
fn every_cached_row_matches_the_export_builders_with_mask_and_recorded_orientation() {
    let token = CancellationToken::none();
    let turn = Rotation::new(1.0, -4.0, 0.5);
    let mask = Rotation::new(-0.2, 0.1, 0.3);
    let config = ConversionSettings {
        stabilization: Some(StabilizationPath::new(0, &[turn], Some(&[mask])).unwrap()),
        recorded_equirectangular_orientation: Some(Orientation {
            levelling: Rotation::new(0.0, 1.2, -2.0), reflect_output: true,
        }),
        ..settings()
    };
    for (layout, crop) in [
        (VideoOutputLayout::Stereo180, TheaterCrop::Wide),
        (VideoOutputLayout::StereoTheater, TheaterCrop::Wide),
        (VideoOutputLayout::StereoTheater, TheaterCrop::Uncropped),
    ] {
        let renderer = renderer(config.clone(), layout, crop, false);
        let settings = renderer.link().settings();
        let (report, _) = render(&renderer, setup(192, 108), &vec![1.0; 192 * 108 * 4]);
        assert_eq!(report.plans_built, 2);
        let expected = if layout.is_theater() {
            let geometry = TheaterGeometry::new(report.eye_width, report.eye_height, crop == TheaterCrop::Uncropped,
                &settings.lens_model.as_ref().unwrap().lens_name);
            precise_remap_requests::build_theater_plans(
                settings, &geometry, false, 1024, 540, &token, None, Some(turn), Some(mask),
            )
        } else {
            precise_remap_requests::build_plans(
                settings, report.eye_width, 1024, 540, |request| remap_map_builder::build(request, 0, &token).map(Arc::new),
                Some(turn), Some(mask), false,
            )
        }.unwrap();
        let cache = renderer.cache.lock().unwrap();
        assert_eq!(cache.len(), expected.len());
        for plan in expected {
            let (_, actual) = cache.iter().find(|(_, p)| p.eye() == plan.eye()).unwrap();
            assert_eq!(actual.output_eye_height_pixels(), plan.output_eye_height_pixels());
            for row in 0..report.eye_height as usize {
                assert_eq!(actual.get_row(row), plan.get_row(row), "{layout:?} {crop:?} {:?} row {row}", plan.eye());
            }
        }
    }
}

#[test]
fn each_host_eye_reproduces_its_half_of_the_stereo_render_for_both_swap_settings() {
    let source = positions(0, 512);
    for swap_eyes in [true, false] {
        let renderer = stereo(ConversionSettings { swap_eyes, ..settings() });
        let (report, both) = render(&renderer, setup(512, 270), &source);
        assert_eq!((report.eye_width, report.left, report.top), (256, 0, 7));
        for (index, eye) in [ViewerEye::Left, ViewerEye::Right].into_iter().enumerate() {
            let first = if (eye == ViewerEye::Left) == swap_eyes { 256 } else { 0 };
            let setup = FrameSetup { stereo_source: StereoSource::OneEye(eye), ..setup(256, 270) };
            let (report, one) = render(&renderer, setup, &positions(first, 256));
            assert_eq!(report.plans_built, 0);
            assert_eq!((report.eye_width, report.left, report.top), (256, 0, 7));
            let center = pixel(&one, 256, 128, 135);
            assert!((center[0] - if first == 256 { 0.75 } else { 0.25 }).abs() < 0.01);
            assert!((center[1] - 0.5).abs() < 0.01);
            for (row, actual) in one.chunks_exact(256 * 4).enumerate() {
                let offset = (row * 512 + index * 256) * 4;
                assert!(actual == &both[offset..offset + actual.len()], "{eye:?} swap={swap_eyes} row {row}");
            }
        }
    }
}

#[test]
fn a_single_fisheye_always_uses_the_whole_source_and_one_plan() {
    let mut config = settings();
    config.is_single_fisheye = true;
    config.left_eye.center_x_pixels = 512.0;
    let lens = config.lens_model.as_mut().unwrap();
    lens.is_single_fisheye = true;
    lens.left_eye.center_x_pixels = 512.0;
    lens.right_eye = lens.left_eye;
    let renderer = renderer(config, VideoOutputLayout::Mono180, TheaterCrop::Wide, false);
    let frame = setup(512, 270);
    let source = positions(0, 512);
    let (report, expected) = render(&renderer, frame, &source);
    assert_eq!((report.plans_built, report.eye_width, report.left), (1, 270, 121));
    assert!((pixel(&expected, 512, 256, 135)[0] - 0.5).abs() < 0.01);
    let forced = FrameSetup { stereo_source: StereoSource::OneEye(ViewerEye::Right), view: View::Right, ..frame };
    assert!(render(&renderer, forced, &source).1 == expected);
}

#[test]
fn rotations_drive_sampling_and_clamp_to_the_first_and_last_analyzed_frame() {
    let turns = [Rotation::NONE, Rotation::new(8.0, 0.0, 0.0), Rotation::new(-12.0, 0.0, 0.0)];
    let path = StabilizationPath::new(3, &turns, None).unwrap();
    let renderer = stereo(ConversionSettings { stabilization: Some(path), ..settings() });
    let input = positions(0, 512);
    let mut centers = Vec::new();
    for (requested, used, builds) in [(3, 3, 2), (4, 4, 2), (5, 5, 2), (3, 3, 0), (0, 3, 0), (99, 5, 0)] {
        let frame = FrameSetup { source_frame: requested, ..setup(512, 270) };
        let (report, data) = render(&renderer, frame, &input);
        assert_eq!((report.frame_used, report.frame_clamped, report.plans_built), (used, requested != used, builds));
        let red = pixel(&data, 512, 128, 135)[0] * 1024.0;
        let turn = turns[(used - 3) as usize];
        let request = precise_remap_requests::create(renderer.link().settings(), 256, 1024, 540, Some(turn), None, true).unwrap();
        let plan = remap_map_builder::build(&request[0], 0, &CancellationToken::none()).unwrap();
        let reference = plan.try_get_sample(128, 128).unwrap();
        assert!((f64::from(red) - reference.x_pixel_index()).abs() < 0.6);
        centers.push(red);
    }
    assert!((centers[0] - centers[1]).abs() > 5.0 && (centers[0] - centers[2]).abs() > 5.0);
    assert_eq!(centers[0], centers[3]);
    assert_eq!(centers[0], centers[4]);
    assert_eq!(centers[2], centers[5]);
}

#[test]
fn unequal_thumbnail_scales_keep_the_eyes_in_order_and_the_block_centered() {
    let renderer = stereo(settings());
    let frame = FrameSetup {
        host: HostFrame { render_scale_x: 92.0 / 4096.0, render_scale_y: 46.0 / 4096.0, ..setup(4096, 4096).host },
        ..setup(92, 46)
    };
    let mut source = vec![1.0; 92 * 46 * 4];
    for (i, rgba) in source.chunks_exact_mut(4).enumerate() {
        rgba[0] = if i % 92 < 46 { 0.25 } else { 0.75 };
    }
    let (report, data) = render(&renderer, frame, &source);
    assert!(report.draft);
    assert_eq!((report.eye_width, report.eye_height, report.top), (46, 46, 23));
    for (x, expected) in [(23, 0.75), (69, 0.25)] {
        assert!((pixel(&data, 92, x, 23)[0] - expected).abs() < 1e-5);
        let lit: Vec<_> = (0..46).filter(|&y| pixel(&data, 92, x, y)[3] > 0.5).collect();
        assert!((22..=24).contains(&lit.len()));
        assert!((44..=46).contains(&(lit[0] + lit[lit.len() - 1])));
    }
}

#[test]
fn offset_bottom_up_window_leaves_every_other_pixel_untouched() {
    let renderer = stereo(settings());
    let bounds = PixelBounds { x1: -13, y1: 5, x2: 115, y2: 101 };
    let mut frame = FrameSetup {
        host: HostFrame { origin_x: -13.0, origin_y: 5.0, ..setup(128, 96).host },
        source_bounds: bounds, output_bounds: bounds, render_window: bounds, ..setup(128, 96)
    };
    let input = vec![1.0; 128 * 96 * 4];
    let (_, complete) = render(&renderer, frame, &input);
    assert_eq!(pixel(&complete, 128, 32, 0), &[0.0; 4]);
    assert!(pixel(&complete, 128, 32, 48)[3] > 0.99);
    frame.render_window = PixelBounds { x1: 0, y1: 12, x2: 61, y2: 56 };
    let (_, partial) = render(&renderer, frame, &input);
    for y in 0..96 {
        for x in 0..128 {
            let expected = if (13..74).contains(&x) && (45..89).contains(&y) {
                pixel(&complete, 128, x, y)
            } else {
                &[-7.0; 4]
            };
            assert_eq!(pixel(&partial, 128, x, y), expected, "({x},{y})");
        }
    }
}

#[test]
fn tiny_budget_and_purge_discard_plans_without_changing_the_picture() {
    let mut renderer = stereo(settings());
    let frame = setup(128, 72);
    let input = vec![1.0; 128 * 72 * 4];
    let (report, expected) = render(&renderer, frame, &input);
    assert_eq!(report.plans_built, 2);
    assert_eq!(render(&renderer, frame, &input).0.plans_built, 0);
    renderer.purge();
    assert!(renderer.cache.lock().unwrap().is_empty());
    renderer.budget = 1;
    for _ in 0..2 {
        let (report, result) = render(&renderer, frame, &input);
        assert_eq!(report.plans_built, 2);
        assert!(expected == result);
        assert!(renderer.cache.lock().unwrap().is_empty());
    }
}

#[test]
fn framing_guide_marks_both_optical_centers_and_circles_in_every_scaling_mode() {
    let renderer = stereo(settings());
    let source = vec![0.125; 896 * 600 * 4];
    let input = FloatRgbaImage::from_slice(&source, 896, 600).unwrap();
    let mut result = vec![-7.0; source.len()];
    // At 896 x 600 Fit is limited by the width and Fill by the height.
    for (scaling, sx, sy, first_row) in [
        (InputScaling::Fit, 0.875, 0.875, 64),
        (InputScaling::Fill, 10.0 / 9.0, 10.0 / 9.0, 0),
        (InputScaling::Crop, 1.0, 1.0, 30),
        (InputScaling::Stretch, 0.875, 10.0 / 9.0, 0),
    ] {
        let frame = FrameSetup { scaling, ..setup(896, 600) };
        let mut output = FloatRgbaImageMut::from_slice(&mut result, 896, 600).unwrap();
        renderer.draw_framing_guide(&frame, &input, &mut output).unwrap();
        assert_eq!(pixel(&result, 896, 448, first_row), &[1.0; 4]);
        assert_eq!(pixel(&result, 896, 448, 120), &[0.125; 4], "untouched picture");
        let mark = |x: f64, y: f64| {
            let (x, y) = (x.floor() as usize, y.floor() as usize);
            for row in y - 1..=y + 1 {
                for col in x - 1..=x + 1 {
                    let color = pixel(&result, 896, col, row);
                    if color[3] == 1.0 {
                        return color;
                    }
                }
            }
            panic!("missing {scaling:?} guide near ({x},{y})");
        };
        let mut colors = vec![];
        for side in [-1.0, 1.0] {
            let cx = 448.0 + side * 256.0 * sx;
            let center = mark(cx, 300.0);
            assert_eq!(mark(cx + 4.0, 300.0), center);
            assert_eq!(mark(cx, 296.0), center);
            assert_eq!(mark(cx, 300.0 - 245.0 * sy), center);
            assert_eq!(mark(cx - side * 245.0 * sx, 300.0), center);
            colors.push(center);
        }
        assert_ne!(colors[0], colors[1]);
    }
}

#[test]
fn clipping_the_guide_does_not_add_borders_or_change_stroke_width() {
    let renderer = stereo(settings());
    let source = vec![0.125; 512 * 1024 * 4];
    let input = FloatRgbaImage::from_slice(&source, 512, 1024).unwrap();
    let frame = setup(512, 1024);
    let mut full = vec![0.0; source.len()];
    let mut output = FloatRgbaImageMut::from_slice(&mut full, 512, 1024).unwrap();
    renderer.draw_framing_guide(&frame, &input, &mut output).unwrap();
    // Cut through a circle, through the cross at a half-pixel centre, and
    // across the real top and bottom picture edges inside the letterbox.
    for region in [
        PixelBounds { x1: 23, y1: 430, x2: 247, y2: 595 },
        PixelBounds { x1: 128, y1: 370, x2: 304, y2: 512 },
        PixelBounds { x1: 299, y1: 511, x2: 495, y2: 661 },
    ] {
        let part = FrameSetup { output_bounds: region, render_window: region, ..frame };
        let (width, height) = (region.width() as usize, region.height() as usize);
        let mut data = vec![0.0; width * height * 4];
        let mut view = FloatRgbaImageMut::from_slice(&mut data, width, height).unwrap();
        renderer.draw_framing_guide(&part, &input, &mut view).unwrap();
        for row in 0..height {
            let expected = output.row((1024 - region.y2) as usize + row);
            assert_eq!(view.row(row), &expected[region.x1 as usize * 4..region.x2 as usize * 4], "{region:?}, row {row}");
        }
    }
}

#[test]
fn cancellation_does_not_publish_a_partial_set_of_plans() {
    let renderer = stereo(settings());
    let stop = CancellationTokenSource::new();
    stop.cancel();
    let input = vec![1.0; 128 * 72 * 4];
    let mut output = vec![0.0; input.len()];
    let result = renderer.render(&setup(128, 72), &FloatRgbaImage::from_slice(&input, 128, 72).unwrap(),
        &mut FloatRgbaImageMut::from_slice(&mut output, 128, 72).unwrap(), &stop.token());
    assert!(matches!(result, Err(Error::OperationCanceled)));
    assert!(renderer.cache.lock().unwrap().is_empty());
    assert_eq!(render(&renderer, setup(128, 72), &input).0.plans_built, 2);
}

#[test]
fn benchmark_two_4096_eyes_from_8192_by_4320() {
    if std::env::var("DOUBLEFISH_LINK_BENCH").as_deref() != Ok("1") {
        println!("benchmark_two_4096_eyes_from_8192_by_4320 skipped: set DOUBLEFISH_LINK_BENCH=1 for the 8K timing run.");
        return;
    }
    let renderer = renderer(settings(), VideoOutputLayout::Stereo180, TheaterCrop::Wide, true);
    let output = PixelBounds { x1: 0, y1: 112, x2: 8192, y2: 4208 };
    let frame = FrameSetup { output_bounds: output, render_window: output, ..setup(8192, 4320) };
    let (report, data) = render(&renderer, frame, &vec![1.0; 8192 * 4320 * 4]);
    assert_eq!((report.eye_width, report.eye_height, report.plans_built), (4096, 4096, 2));
    assert_eq!(data.len(), 8192 * 4096 * 4);
    assert!(pixel(&data, 8192, 2048, 2048)[3] > 0.99);
    println!("8192x4320 to 8192x4096: two 4096 plans in {:.2} ms, sampling in {:.2} ms",
        report.plan_time.as_secs_f64() * 1000.0, report.sample_time.as_secs_f64() * 1000.0);
}
