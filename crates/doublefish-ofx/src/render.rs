//! Translate Resolve's image origin, render scale, time, page and eye into engine inputs.
use crate::{
    instance::{self, Instance},
    sys::{Handle, Status},
    Runtime, FAILED,
};
use doublefish_core::api::{VideoOutputLayout, ViewerEye};
use doublefish_core::link::{ClipLink, FrameSetup, HostFrame, InputScaling, RenderReport, StereoSource, View};
use doublefish_core::CancellationToken;

fn choices(
    link: Option<&ClipLink>,
    host: HostFrame,
    page: &str,
    eye: Option<i32>,
    [stereo, mode, view]: [i32; 3],
) -> (StereoSource, InputScaling, View) {
    let single = link.is_some_and(|l| l.settings().is_single_fisheye);
    let fusion = page == "Fusion";
    let per_eye = !single
        && match stereo {
            1 => false,
            2 => true,
            _ if fusion => link.is_some_and(|l| {
                let aspect = host.frame_width / host.frame_height;
                let ratio = f64::from(l.source().width) / f64::from(l.source().height);
                (aspect - ratio * 0.5).abs() < (aspect - ratio).abs()
            }),
            _ => eye == Some(1) || host.frame_width == host.frame_height,
        };
    let scaling = match mode {
        1 => InputScaling::Fit,
        2 => InputScaling::Fill,
        3 => InputScaling::Crop,
        4 => InputScaling::Stretch,
        _ if fusion => InputScaling::Stretch,
        _ if per_eye => InputScaling::Fill,
        _ => InputScaling::Fit,
    };
    if per_eye {
        let right = view == 3 || (view != 2 && eye == Some(1));
        return if right {
            (StereoSource::OneEye(ViewerEye::Right), scaling, View::Right)
        } else {
            (StereoSource::OneEye(ViewerEye::Left), scaling, View::Left)
        };
    }
    let mono = link.is_some_and(|l| {
        matches!(
            l.output().layout,
            VideoOutputLayout::Mono180 | VideoOutputLayout::Mono360 | VideoOutputLayout::MonoTheater
        )
    });
    let view = match view {
        _ if single => View::Left,
        1 => View::SideBySide,
        2 => View::Left,
        3 => View::Right,
        _ if mono => View::Left,
        _ => View::SideBySide,
    };
    (StereoSource::BothEyes, scaling, view)
}

pub fn render(rt: &Runtime, i: &Instance, props: Handle, args: Handle) -> Result<(), Status> {
    let s = rt.suites;
    for key in [
        c"OfxImageEffectPropCudaEnabled",
        c"OfxImageEffectPropOpenCLEnabled",
        c"OfxImageEffectPropMetalEnabled",
        c"OfxImageEffectPropOpenGLEnabled",
    ] {
        if s.int(args, key, 0).unwrap_or_default() != 0 {
            return Err(FAILED);
        }
    }
    let time = s.double(args, c"OfxPropTime", 0).unwrap_or(0.0);
    let mut destination = s.image(i.output, time)?;
    let bounds = destination.bounds;
    let render_window = s.bounds(args, c"OfxImageEffectPropRenderWindow").unwrap_or(bounds);
    if !destination.restrict_output(render_window) {
        return Ok(());
    }
    let input = match s.image(i.source, time) {
        Ok(image) => image,
        Err(_) => {
            // The output constructor clears the restricted area.
            drop(destination.output());
            return Err(FAILED);
        }
    };
    if input.overlaps(&destination) {
        return Err(FAILED);
    }
    let source_bounds = input.bounds;
    let output_bounds = destination.bounds;
    let scale = |axis| s.double(args, c"OfxImageEffectPropRenderScale", axis).unwrap_or(1.0);
    let (rx, ry) = (scale(0), scale(1));
    if !rx.is_finite() || !ry.is_finite() || rx <= 0.0 || ry <= 0.0 {
        return Err(FAILED);
    }
    let rod = s.rod(i.source, time).unwrap_or(crate::sys::RectD {
        x1: f64::from(source_bounds.x1) / rx,
        y1: f64::from(source_bounds.y1) / ry,
        x2: f64::from(source_bounds.x2) / rx,
        y2: f64::from(source_bounds.y2) / ry,
    });
    let host = HostFrame {
        frame_width: rod.x2 - rod.x1,
        frame_height: rod.y2 - rod.y1,
        origin_x: rod.x1,
        origin_y: rod.y1,
        render_scale_x: rx,
        render_scale_y: ry,
    };
    let page = s.string(props, c"OfxImageEffectPropResolvePage", 0).unwrap_or_default();
    let context = s.string(props, c"OfxImageEffectPropContext", 0).unwrap_or_default();
    let path = instance::recording(s, props);
    let eye = s.int(args, c"OfxImageEffectPropEyeToRender", 0);
    let frame = s.int(args, c"OfxImageEffectPropSrcFrame", 0);
    let thumbnail = s
        .clip_properties(i.source)
        .ok()
        .and_then(|p| s.int(p, c"kOfxImageClipPropThumbnail", 0))
        .unwrap_or(0)
        != 0;
    let value = |p| s.param_int(p, Some(time)).unwrap_or_default();
    let source_frame = frame
        .map(i64::from)
        .unwrap_or_else(|| (time.round() as i64).saturating_add(i64::from(value(i.offset))));
    let snapshot = rt.links.lookup(path.as_deref(), false);
    let renderer = snapshot.renderer.as_ref();
    let guide = value(i.guide) != 0;
    let problems = value(i.problems) != 0 && !thumbnail && i64::from(bounds.y2) - i64::from(bounds.y1) >= 240;
    let (stereo_source, scaling, view) = choices(
        renderer.map(|r| r.link()),
        host,
        &page,
        eye,
        [value(i.stereo), value(i.scaling), value(i.view)],
    );
    let setup = FrameSetup {
        host,
        source_bounds,
        output_bounds,
        render_window,
        stereo_source,
        scaling,
        view,
        source_frame,
    };
    let source = input.source();
    let mut output = destination.output();
    let mid = source.width() / 2 * 4 + 3;
    let alpha = (source.row(0)[mid], source.row(source.height() / 2)[mid]);
    let mut report = RenderReport::default();
    let mut problem = None;
    if let Some(renderer) = renderer {
        let result = rt.pool.install(|| {
            if guide {
                renderer
                    .draw_framing_guide(&setup, &source, &mut output)
                    .map(|_| RenderReport::default())
            } else {
                renderer.render(&setup, &source, &mut output, &CancellationToken::none())
            }
        });
        match result {
            Ok(_) if guide => {
                let requested = match eye {
                    Some(0) => "left",
                    Some(1) => "right",
                    _ => "unknown",
                };
                let text =
                    format!("{stereo_source:?} / {scaling:?} / {view:?} / host eye {requested} / frame {source_frame}");
                crate::overlay::draw(&mut output, bounds, output_bounds, &text);
            }
            Ok(rendered) => {
                rt.links.rendered(&snapshot);
                report = rendered;
            }
            Err(error) => {
                rt.log.line(format_args!("Render failed: {error}"));
                problem = Some("DoubleFish could not render this frame");
            }
        }
    } else {
        problem = Some(snapshot.status.as_str());
    }
    if let Some(text) = problem {
        rt.pool
            .install(|| setup.pass_through(&source, &mut output))
            .map_err(|_| FAILED)?;
        if problems {
            crate::overlay::draw(&mut output, bounds, output_bounds, text);
        }
    }
    rt.log.line(format_args!("page={page} context={context} input={source_bounds:?} output={bounds:?} host={host:?} eye={eye:?} srcFrame={frame:?} frame={source_frame} thumbnail={thumbnail} stereo={stereo_source:?} view={view:?} scaling={scaling:?} path={} linked={} guide={guide} alpha(top,center)={alpha:?} eyeSize={}x{} plans={} frameUsed={} clamped={} planMs={:.3} sampleMs={:.3}",
        path.is_some(),renderer.is_some(),report.eye_width,report.eye_height,report.plans_built,report.frame_used,report.frame_clamped,report.plan_time.as_secs_f64()*1000.0,report.sample_time.as_secs_f64()*1000.0));
    Ok(())
}
