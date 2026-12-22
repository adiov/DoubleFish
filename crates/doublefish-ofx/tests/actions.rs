//! Exercise the real plugin entry points against the three V1 suites, without Resolve.
mod host;

use doublefish_ofx::sys::Plugin;
use doublefish_ofx::{OfxGetNumberOfPlugins, OfxGetPlugin};
use host::{Effect, Instance, Properties, Session, FILTER, GENERAL, OUTPUT, SOURCE};

fn plugin() -> &'static Plugin {
    // SAFETY: this is the immutable descriptor from the linked Rust library.
    unsafe { OfxGetPlugin(0).as_ref().expect("plugin descriptor") }
}

fn load() -> Session<'static> {
    let mut session = Session::new(plugin());
    assert_eq!(session.load(""), 0);
    session
}

#[test]
fn scan_unload_then_create_render_destroy_in_each_context() {
    assert_eq!(OfxGetNumberOfPlugins(), 1);
    assert!(OfxGetPlugin(-1).is_null());
    assert!(OfxGetPlugin(1).is_null());
    host::smoke(plugin());
}

#[test]
fn each_required_suite_is_checked_before_load_succeeds() {
    let mut session = Session::new(plugin());
    for name in ["OfxImageEffectSuite", "OfxParameterSuite", "OfxPropertySuite"] {
        assert_eq!(session.load(name), 4, "{name}");
    }
    assert_eq!(session.load(""), 0);
    assert_eq!(session.unload(), 0);
}

#[test]
fn describe_advertises_only_the_supported_formats_and_controls() {
    let session = load();
    for context in [FILTER, GENERAL] {
        let effect = Effect::describe(session.plugin, context);
        let description = &effect.properties;
        assert_eq!(description.strings("OfxPropLabel"), ["DoubleFish"]);
        assert_eq!(description.strings("OfxImageEffectPluginPropGrouping"), ["DoubleFish"]);
        assert_eq!(
            description.strings("OfxImageEffectPropSupportedContexts"),
            [FILTER, GENERAL]
        );
        assert_eq!(
            description.strings("OfxImageEffectPropSupportedPixelDepths"),
            ["OfxBitDepthFloat"]
        );
        assert_eq!(
            description.strings("OfxImageEffectPluginRenderThreadSafety"),
            ["OfxImageEffectRenderInstanceSafe"]
        );
        for key in [
            "OfxImageEffectPluginPropHostFrameThreading",
            "OfxImageEffectPropSupportsTiles",
            "OfxImageEffectPropTemporalClipAccess",
            "OfxImageEffectPropMultipleClipDepths",
        ] {
            assert_eq!(description.int(key), Some(0), "{key}");
        }
        assert_eq!(description.int("OfxImageEffectPropSupportsMultiResolution"), Some(1));
        assert_eq!(effect.clips.len(), 2);
        for clip in [SOURCE, OUTPUT] {
            assert_eq!(
                effect.clips[clip]
                    .properties
                    .strings("OfxImageEffectPropSupportedComponents"),
                ["OfxImageComponentRGBA"]
            );
        }
        let parameters = [
            ("status", "OfxParamTypeString", None),
            ("openInApp", "OfxParamTypePushButton", None),
            ("reload", "OfxParamTypePushButton", None),
            ("revision", "OfxParamTypeInteger", Some(0)),
            ("stereoSource", "OfxParamTypeChoice", Some(0)),
            ("inputScaling", "OfxParamTypeChoice", Some(0)),
            ("view", "OfxParamTypeChoice", Some(0)),
            ("frameOffset", "OfxParamTypeInteger", Some(0)),
            ("framingGuide", "OfxParamTypeBoolean", Some(0)),
            ("showProblems", "OfxParamTypeBoolean", Some(1)),
        ];
        assert_eq!(effect.params.len(), parameters.len());
        for (name, kind, value) in parameters {
            let param = &effect.params[name];
            assert_eq!(param.kind, kind, "{name}");
            if !matches!(name, "openInApp" | "reload") {
                assert_eq!(param.properties.int("OfxParamPropAnimates"), Some(0), "{name}");
            }
            if value.is_some() {
                assert_eq!(param.properties.int("OfxParamPropDefault"), value, "{name}");
            }
        }
        let status = &effect.params["status"].properties;
        assert_eq!(status.int("OfxParamPropPersistant"), Some(0));
        assert_eq!(status.strings("OfxParamPropStringMode"), ["OfxParamStringIsSingleLine"]);
        assert_eq!(status.int("OfxParamPropEnabled"), Some(0));
        assert_eq!(effect.params["revision"].properties.int("OfxParamPropSecret"), Some(1));
        for key in ["openInApp", "reload", "status"] {
            assert_eq!(
                effect.params[key].properties.int("OfxParamPropEvaluateOnChange"),
                Some(0)
            );
        }
        let options = |name: &str| effect.params[name].properties.strings("OfxParamPropChoiceOption");
        assert_eq!(
            options("stereoSource"),
            ["Auto", "Both eyes in one frame", "One eye per frame"]
        );
        assert_eq!(
            options("inputScaling"),
            ["Auto", "Fit", "Fill", "Crop (no resize)", "Stretch"]
        );
        assert_eq!(
            options("view"),
            ["Auto", "Both eyes side by side", "Left eye", "Right eye"]
        );
    }
}

#[test]
fn requests_whole_source_and_marks_output_frame_varying() {
    let session = load();
    let mut instance = Instance::new(session.plugin, "Color", "", 64, 32, 0);
    let mut out = Properties::default();
    assert_eq!(
        instance.action(c"OfxImageEffectActionGetRegionsOfInterest", &mut out),
        0
    );
    assert_eq!(out.numbers("OfxImageClipPropRoI_Source"), [0.0, 0.0, 64.0, 32.0]);
    assert_eq!(instance.action(c"OfxImageEffectActionGetClipPreferences", &mut out), 0);
    assert_eq!(out.int("OfxImageEffectFrameVarying"), Some(1));
    for action in [
        c"OfxImageEffectActionGetRegionOfDefinition",
        c"OfxImageEffectActionIsIdentity",
        c"UnknownAction",
    ] {
        assert_eq!(instance.action(action, &mut out), 14);
    }
}

#[test]
fn pass_through_leaves_padding_and_pixels_outside_render_window_intact() {
    let session = load();
    let mut instance = Instance::new(session.plugin, "Edit", "", 40, 30, 7);
    instance.args.ints("OfxImageEffectPropRenderWindow", &[5, 6, 30, 28]);
    assert_eq!(instance.render(), 0);
    let stride = 40 * 4 + 7;
    for (i, &actual) in instance.output().iter().enumerate() {
        let (row, column) = (i / stride, i % stride / 4);
        let covered = (5..30).contains(&column) && (6..28).contains(&row);
        assert_eq!(actual, if covered { instance.source()[i] } else { -17.0 }, "{i}");
    }
}

#[test]
fn missing_input_clears_the_output_and_every_fetch_is_released_even_on_error() {
    let session = load();
    let mut instance = Instance::new(session.plugin, "Color", "", 64, 32, 0);
    instance.effect.clip(SOURCE).present = false;
    assert_eq!(instance.render(), 1);
    assert!(instance.output().iter().all(|&value| value == 0.0));
    instance.effect.clip(SOURCE).present = true;
    instance.effect.clip(OUTPUT).present = false;
    assert_ne!(instance.render(), 0);
    instance.effect.clip(OUTPUT).present = true;
    instance
        .effect
        .clip(SOURCE)
        .image
        .text("OfxImageEffectPropPixelDepth", 0, "OfxBitDepthByte");
    assert_ne!(instance.render(), 0);
    instance
        .effect
        .clip(SOURCE)
        .image
        .text("OfxImageEffectPropPixelDepth", 0, "OfxBitDepthFloat");
    instance
        .effect
        .clip(OUTPUT)
        .image
        .text("OfxImageEffectPropComponents", 0, "OfxImageComponentAlpha");
    assert_ne!(instance.render(), 0);
}
