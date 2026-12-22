//! The effect descriptor and the fixed controls persisted in Resolve projects.

use std::ffi::CStr;

use crate::host::Suites;
use crate::sys::{Handle, Status};

/// Advertise only the contexts, components and bit depth supported by the CPU renderer.
pub(crate) fn describe(s: Suites, effect: Handle) -> Result<(), Status> {
    let props = s.properties(effect)?;
    s.set_string(props, c"OfxPropLabel", 0, c"DoubleFish")?;
    s.set_string(props, c"OfxImageEffectPluginPropGrouping", 0, c"DoubleFish")?;
    s.set_string(
        props,
        c"OfxImageEffectPropSupportedContexts",
        0,
        c"OfxImageEffectContextFilter",
    )?;
    s.set_string(
        props,
        c"OfxImageEffectPropSupportedContexts",
        1,
        c"OfxImageEffectContextGeneral",
    )?;
    s.set_string(props, c"OfxImageEffectPropSupportedPixelDepths", 0, c"OfxBitDepthFloat")?;
    s.set_string(
        props,
        c"OfxImageEffectPluginRenderThreadSafety",
        0,
        c"OfxImageEffectRenderInstanceSafe",
    )?;
    s.set_int(props, c"OfxImageEffectPluginPropHostFrameThreading", 0, 0)?;
    s.set_int(props, c"OfxImageEffectPropSupportsMultiResolution", 0, 1)?;
    hint(
        c"OfxImageEffectPropSupportsTiles",
        s.set_int(props, c"OfxImageEffectPropSupportsTiles", 0, 0),
    );
    hint(
        c"OfxImageEffectPropTemporalClipAccess",
        s.set_int(props, c"OfxImageEffectPropTemporalClipAccess", 0, 0),
    );
    s.set_int(props, c"OfxImageEffectPropMultipleClipDepths", 0, 0)
}

// Some Resolve parameter types omit common presentation properties. A rejected
// hint must not suppress all of the effect controls.
fn hint(key: &CStr, result: Result<(), Status>) {
    if let Err(code) = result {
        if let Some(rt) = crate::current() {
            rt.log.line(format_args!("Optional property {key:?} returned {code}"));
        }
    }
}

/// Use identical parameter names and choice order in Filter and General.
pub(crate) fn context(s: Suites, effect: Handle) -> Result<(), Status> {
    for name in [c"Output", c"Source"] {
        let clip = s.define_clip(effect, name)?;
        s.set_string(
            clip,
            c"OfxImageEffectPropSupportedComponents",
            0,
            c"OfxImageComponentRGBA",
        )?;
        if name == c"Source" {
            hint(
                c"OfxImageEffectPropSupportsTiles",
                s.set_int(clip, c"OfxImageEffectPropSupportsTiles", 0, 0),
            );
            hint(
                c"OfxImageEffectPropTemporalClipAccess",
                s.set_int(clip, c"OfxImageEffectPropTemporalClipAccess", 0, 0),
            );
            hint(
                c"OfxImageClipPropIsMask",
                s.set_int(clip, c"OfxImageClipPropIsMask", 0, 0),
            );
        }
    }

    let set = s.parameters(effect)?;
    let define = |kind: &CStr, name: &CStr, label: &CStr| -> Result<Handle, Status> {
        let props = s.define_param(set, kind, name)?;
        s.set_string(props, c"OfxPropLabel", 0, label)?;
        hint(
            c"OfxParamPropScriptName",
            s.set_string(props, c"OfxParamPropScriptName", 0, name),
        );
        // Resolve 21.1 rejects this property on push buttons.
        if kind != c"OfxParamTypePushButton" {
            hint(c"OfxParamPropAnimates", s.set_int(props, c"OfxParamPropAnimates", 0, 0));
        }
        Ok(props)
    };

    let status = define(c"OfxParamTypeString", c"status", c"Status")?;
    s.set_string(status, c"OfxParamPropDefault", 0, c"")?;
    // Fusion accepts label mode but displays the literal label "Status"
    // instead of the current value. Use a read-only text field on all pages.
    s.set_string(status, c"OfxParamPropStringMode", 0, c"OfxParamStringIsSingleLine")?;
    s.set_int(status, c"OfxParamPropEnabled", 0, 0)?;
    // "Persistant" is the spelling in ofxParam.h.
    hint(
        c"OfxParamPropPersistant",
        s.set_int(status, c"OfxParamPropPersistant", 0, 0),
    );
    hint(
        c"OfxParamPropEvaluateOnChange",
        s.set_int(status, c"OfxParamPropEvaluateOnChange", 0, 0),
    );
    hint(c"OfxParamPropCanUndo", s.set_int(status, c"OfxParamPropCanUndo", 0, 0));
    for (name, label) in [(c"openInApp", c"Open in DoubleFish"), (c"reload", c"Reload")] {
        let button = define(c"OfxParamTypePushButton", name, label)?;
        hint(
            c"OfxParamPropEvaluateOnChange",
            s.set_int(button, c"OfxParamPropEvaluateOnChange", 0, 0),
        );
    }
    let revision = define(c"OfxParamTypeInteger", c"revision", c"Revision")?;
    s.set_int(revision, c"OfxParamPropDefault", 0, 0)?;
    s.set_int(revision, c"OfxParamPropSecret", 0, 1)?;
    hint(
        c"OfxParamPropEvaluateOnChange",
        s.set_int(revision, c"OfxParamPropEvaluateOnChange", 0, 1),
    );

    let choice = |name: &CStr, label: &CStr, options: &[&CStr]| -> Result<(), Status> {
        let props = define(c"OfxParamTypeChoice", name, label)?;
        for (index, option) in options.iter().enumerate() {
            s.set_string(props, c"OfxParamPropChoiceOption", index as i32, option)?;
        }
        s.set_int(props, c"OfxParamPropDefault", 0, 0)
    };
    choice(
        c"stereoSource",
        c"Stereo source",
        &[c"Auto", c"Both eyes in one frame", c"One eye per frame"],
    )?;
    choice(
        c"inputScaling",
        c"Input scaling",
        &[c"Auto", c"Fit", c"Fill", c"Crop (no resize)", c"Stretch"],
    )?;
    choice(
        c"view",
        c"View",
        &[c"Auto", c"Both eyes side by side", c"Left eye", c"Right eye"],
    )?;

    let offset = define(c"OfxParamTypeInteger", c"frameOffset", c"Frame offset")?;
    s.set_int(offset, c"OfxParamPropDefault", 0, 0)?;
    let guide = define(c"OfxParamTypeBoolean", c"framingGuide", c"Show framing guide")?;
    s.set_int(guide, c"OfxParamPropDefault", 0, 0)?;
    let problems = define(c"OfxParamTypeBoolean", c"showProblems", c"Show problems in the picture")?;
    s.set_int(problems, c"OfxParamPropDefault", 0, 1)
}
