//! Cross the C boundary with the same shape of calls Resolve makes. Compare complete
//! frames against the host-neutral engine, including the row order and premultiplied alpha.
#[allow(dead_code)]
mod host;

use doublefish_core::api::{
    ConversionSettings, EyeCalibration, FactoryEyeModel, FactoryLensModel, MediaInfo, Rational, Rotation,
    StabilizationPath, TheaterCrop, VideoOutputLayout, ViewerEye,
};
use doublefish_core::link::{
    link_file_path, ClipLink, FrameRenderer, FrameSetup, HostFrame, InputScaling, PixelBounds, StereoSource, View,
};
use doublefish_core::remap::float_rgba::{FloatRgbaImage, FloatRgbaImageMut};
use doublefish_core::CancellationToken;
use host::{Instance, Properties, Session, SOURCE};
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

fn load() -> Session<'static> {
    // SAFETY: this is the immutable descriptor from the linked Rust library.
    let plugin = unsafe { doublefish_ofx::OfxGetPlugin(0).as_ref().unwrap() };
    let mut session = Session::new(plugin);
    assert_eq!(session.load(""), 0);
    session
}

struct Recording {
    path: String,
    file: PathBuf,
    link: PathBuf,
}

impl Recording {
    fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let id = NEXT.fetch_add(1, Ordering::Relaxed);
        let root = std::env::temp_dir().join(format!("doublefish-ofx-{}-{id}", std::process::id()));
        fs::create_dir(&root).unwrap();
        let file = root.join("test clip.mp4");
        fs::write(&file, b"recording").unwrap();
        Self {
            path: file.to_str().unwrap().into(),
            link: link_file_path(&file),
            file,
        }
    }

    fn save(&self, swap: bool, stabilized: bool) -> ClipLink {
        let media = MediaInfo {
            path: self.path.clone(),
            width: 1024,
            height: 540,
            frame_rate: Rational::new(25, 1),
            ..Default::default()
        };
        // Asymmetric centres make selecting the wrong eye observable even for a
        // square host frame containing a single lens.
        let model = FactoryLensModel {
            lens_name: "Synthetic".into(),
            fov_degrees: 180.0,
            left_eye: FactoryEyeModel::new(776.0, 269.0, 245.0, 1.0, 1.0, 0.0, 0.0, 0.0),
            right_eye: FactoryEyeModel::new(248.0, 271.0, 245.0, 1.0, 1.0, 0.0, 0.0, 0.0),
            left_eye_is_right_half_of_frame: true,
            sensor_width_millimetres: 36.0,
            sensor_height_millimetres: 19.0,
            baseline_millimetres: 60.0,
            frame_width_pixels: media.width,
            frame_height_pixels: media.height,
            ..Default::default()
        };
        let settings = ConversionSettings {
            left_eye: EyeCalibration::new(248.0, 271.0, 245.0, 180.0),
            right_eye: EyeCalibration::new(776.0, 269.0, 245.0, 180.0),
            output_eye_size_pixels: 512,
            lens_model: Some(model),
            swap_eyes: swap,
            stabilization: stabilized.then(|| {
                let mut turns = vec![Rotation::NONE; 60];
                turns[33] = Rotation::new(10.0, -2.0, 0.0);
                turns[45] = Rotation::new(-8.0, 1.0, 4.0);
                StabilizationPath::new(0, &turns, None).unwrap()
            }),
            ..Default::default()
        };
        let link = ClipLink::capture(
            &media,
            Some(60),
            &settings,
            VideoOutputLayout::Stereo180,
            TheaterCrop::Wide,
            "test",
        )
        .unwrap();
        fs::write(&self.link, link.to_json()).unwrap();
        link
    }
}

impl Drop for Recording {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.link);
        let _ = fs::remove_file(&self.file);
        let _ = fs::remove_dir(self.file.parent().unwrap());
    }
}

fn ordinary(width: i32, height: i32) -> FrameSetup {
    let bounds = PixelBounds {
        x1: 0,
        y1: 0,
        x2: width,
        y2: height,
    };
    FrameSetup {
        host: HostFrame {
            frame_width: width.into(),
            frame_height: height.into(),
            origin_x: 0.0,
            origin_y: 0.0,
            render_scale_x: 1.0,
            render_scale_y: 1.0,
        },
        source_bounds: bounds,
        output_bounds: bounds,
        render_window: bounds,
        stereo_source: StereoSource::BothEyes,
        scaling: InputScaling::Fit,
        view: View::SideBySide,
        source_frame: 45,
    }
}

fn compare(instance: &mut Instance, link: &ClipLink, setup: FrameSetup) {
    let width = setup.output_bounds.x2 as usize;
    let height = setup.output_bounds.y2 as usize;
    let stride = instance.source().len() / height;
    // Convert by hand, independently of the plugin's pointer and stride arithmetic.
    let top_down: Vec<_> = instance
        .source()
        .chunks_exact(stride)
        .rev()
        .flat_map(|line| line[..4 * width].iter().copied())
        .collect();
    let input = FloatRgbaImage::from_slice(&top_down, width, height).unwrap();
    let mut expected = vec![-17.0; top_down.len()];
    let mut output = FloatRgbaImageMut::from_slice(&mut expected, width, height).unwrap();
    let renderer = FrameRenderer::new(Arc::new(link.clone()));
    let report = renderer
        .render(&setup, &input, &mut output, &CancellationToken::none())
        .unwrap();
    assert!(report.eye_width > 0);
    assert_eq!(instance.render(), 0);
    for (row, pixels) in instance.output().chunks_exact(stride).rev().enumerate() {
        let expected = output.row(row);
        if let Some(i) = pixels.iter().zip(expected).position(|(a, b)| a != b) {
            panic!(
                "row {row}, column {}, channel {}: {} vs {} for {setup:?}",
                i / 4,
                i % 4,
                pixels[i],
                expected[i]
            );
        }
        assert!(
            pixels[4 * width..].iter().all(|&value| value == -17.0),
            "row padding was written"
        );
    }
}

#[test]
fn color_and_edit_obey_file_frame_render_window_and_padded_row_stride() {
    let session = load();
    let media = Recording::new();
    let link = media.save(true, true);
    for page in ["Color", "Edit"] {
        let mut instance = Instance::new(session.plugin, page, &media.path, 224, 126, 7);
        let setup = ordinary(224, 126);
        compare(&mut instance, &link, setup);
        assert!(instance.effect.params["view"].reads_timed > 0);
        instance.effect.clip(host::OUTPUT).pixels.fill(-17.0);
        instance.args.ints("OfxImageEffectPropRenderWindow", &[15, 8, 178, 112]);
        let render_window = PixelBounds {
            x1: 15,
            y1: 8,
            x2: 178,
            y2: 112,
        };
        compare(&mut instance, &link, FrameSetup { render_window, ..setup });
    }
}

#[test]
fn square_per_eye_color_instances_follow_the_host_eye_and_link_swap() {
    let session = load();
    for swap in [true, false] {
        let media = Recording::new();
        let link = media.save(swap, false);
        for (index, eye, view) in [(0, ViewerEye::Left, View::Left), (1, ViewerEye::Right, View::Right)] {
            let mut instance = Instance::new(session.plugin, "Color", &media.path, 124, 124, 0);
            instance.args.ints("OfxImageEffectPropEyeToRender", &[index]);
            compare(
                &mut instance,
                &link,
                FrameSetup {
                    stereo_source: StereoSource::OneEye(eye),
                    scaling: InputScaling::Fill,
                    view,
                    ..ordinary(124, 124)
                },
            );
        }
    }
}

#[test]
fn fusion_uses_second_path_value_stretch_and_fusion_time_plus_offset() {
    let session = load();
    let media = Recording::new();
    let link = media.save(true, true);
    let mut instance = Instance::new(session.plugin, "Fusion", &media.path, 224, 126, 0);
    instance.change("frameOffset", 13);
    compare(
        &mut instance,
        &link,
        FrameSetup {
            source_frame: 33,
            scaling: InputScaling::Stretch,
            ..ordinary(224, 126)
        },
    );
}

#[test]
fn thumbnail_uses_the_render_arguments_scale_instead_of_image_properties() {
    let session = load();
    let media = Recording::new();
    let link = media.save(true, false);
    let mut instance = Instance::new(session.plugin, "Color", &media.path, 92, 46, 0);
    let mut setup = ordinary(92, 46);
    setup.host.frame_width = 4096.0;
    setup.host.frame_height = 4096.0;
    setup.host.render_scale_x = 92.0 / 4096.0;
    setup.host.render_scale_y = 46.0 / 4096.0;
    setup.stereo_source = StereoSource::OneEye(ViewerEye::Left);
    setup.view = View::Left;
    setup.scaling = InputScaling::Fill;
    instance
        .effect
        .clip(SOURCE)
        .properties
        .ints("kOfxImageClipPropThumbnail", &[1]);
    instance.effect.clip(SOURCE).bounds.x2 = 4096.0;
    instance.effect.clip(SOURCE).bounds.y2 = 4096.0;
    instance.args.doubles(
        "OfxImageEffectPropRenderScale",
        &[setup.host.render_scale_x, setup.host.render_scale_y],
    );
    compare(&mut instance, &link, setup);
}

#[test]
fn recoverable_problems_pass_through_with_optional_message_and_status() {
    let session = load();
    for message in ["no source clip", "no link", "cannot be read", "different recording"] {
        let media = Recording::new();
        let path = match message {
            "no source clip" => "",
            "cannot be read" => {
                fs::write(&media.link, b"{").unwrap();
                &media.path
            }
            "different recording" => {
                media.save(true, false);
                fs::write(&media.file, b"changed").unwrap();
                &media.path
            }
            _ => &media.path,
        };
        let mut instance = Instance::new(session.plugin, "Color", path, 480, 240, 0);
        let mut out = Properties::default();
        assert_eq!(instance.action(c"OfxActionSyncPrivateData", &mut out), 0);
        let status = instance.effect.params["status"].text.to_string_lossy();
        assert!(status.contains(message), "expected '{message}' in '{status}'");
        assert_eq!(instance.render(), 0);
        assert!(instance.source() != instance.output(), "message absent for {message}");
        let lower = 480 * 4 * 180;
        assert!(instance.source()[..lower] == instance.output()[..lower]);
        instance.change("showProblems", 0);
        assert_eq!(instance.render(), 0);
        assert!(instance.source() == instance.output());
        instance.change("showProblems", 1);
        instance
            .effect
            .clip(SOURCE)
            .properties
            .ints("kOfxImageClipPropThumbnail", &[1]);
        assert_eq!(instance.render(), 0);
        assert!(instance.source() == instance.output(), "thumbnail overlay");
    }
}

#[test]
fn only_reload_switches_the_shared_link_and_increments_revision() {
    let session = load();
    let media = Recording::new();
    let link = media.save(true, false);
    let mut first = Instance::new(session.plugin, "Color", &media.path, 224, 126, 0);
    let mut second = Instance::new(session.plugin, "Edit", &media.path, 224, 126, 0);
    let setup = ordinary(224, 126);
    compare(&mut first, &link, setup);
    let original = first.output().to_vec();
    let changed = media.save(false, false);
    compare(&mut second, &link, setup);
    first.change("reload", 0);
    assert_eq!(first.effect.params["revision"].value, 1);
    compare(&mut first, &changed, setup);
    assert!(first.output() != original);
    compare(&mut second, &changed, setup);
}

#[test]
fn two_instances_can_render_the_same_recording_from_different_threads() {
    let session = load();
    let plugin = session.plugin;
    let media = Recording::new();
    let link = media.save(true, true);
    std::thread::scope(|scope| {
        let start = std::sync::Arc::new(std::sync::Barrier::new(2));
        for page in ["Edit", "Color"] {
            let start = Arc::clone(&start);
            let path = &media.path;
            let link = &link;
            scope.spawn(move || {
                start.wait();
                let mut instance = Instance::new(plugin, page, path, 224, 126, 0);
                compare(&mut instance, link, ordinary(224, 126));
            });
        }
    });
}
