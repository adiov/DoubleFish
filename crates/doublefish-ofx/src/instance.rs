//! OpenFX owns the effect. Each instance owns only its clip and parameter handles.
use crate::{
    host::Suites,
    sys::{Handle, Status},
    Runtime, FAILED,
};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};

pub struct Instance {
    pub source: Handle,
    pub output: Handle,
    status: Handle,
    revision: Handle,
    pub stereo: Handle,
    pub scaling: Handle,
    pub view: Handle,
    pub offset: Handle,
    pub guide: Handle,
    pub problems: Handle,
    updating: AtomicBool,
}

pub fn create(s: Suites, effect: Handle) -> Result<(), Status> {
    let set = s.parameters(effect)?;
    let props = s.properties(effect)?;
    let mut instance = Box::new(Instance {
        source: s.clip(effect, c"Source")?,
        output: s.clip(effect, c"Output")?,
        status: s.param(set, c"status")?,
        revision: s.param(set, c"revision")?,
        stereo: s.param(set, c"stereoSource")?,
        scaling: s.param(set, c"inputScaling")?,
        view: s.param(set, c"view")?,
        offset: s.param(set, c"frameOffset")?,
        guide: s.param(set, c"framingGuide")?,
        problems: s.param(set, c"showProblems")?,
        updating: AtomicBool::new(false),
    });
    let address = (&raw mut *instance).cast();
    s.set_pointer(props, c"OfxPropInstanceData", 0, address)?;
    let _ = Box::into_raw(instance);
    Ok(())
}

pub fn destroy(s: Suites, effect: Handle) -> Result<(), Status> {
    let props = s.properties(effect)?;
    let address = s.pointer(props, c"OfxPropInstanceData", 0).ok_or(FAILED)?;
    if address.is_null() {
        return Ok(());
    }
    let result = s.set_pointer(props, c"OfxPropInstanceData", 0, std::ptr::null_mut());
    // SAFETY: CreateInstance allocated this box. The host makes DestroyInstance its final action.
    drop(unsafe { Box::from_raw(address.cast::<Instance>()) });
    result
}

/// The caller must keep the instance alive until the returned reference is dropped.
pub unsafe fn get<'a>(s: Suites, props: Handle) -> Result<&'a Instance, Status> {
    let address = s.pointer(props, c"OfxPropInstanceData", 0).ok_or(FAILED)?;
    // SAFETY: the live effect instance owns this address until DestroyInstance.
    unsafe { address.cast::<Instance>().as_ref() }.ok_or(FAILED)
}

pub fn recording(s: Suites, props: Handle) -> Option<PathBuf> {
    let key = c"OfxImageEffectPropSrcFilePath";
    (0..s.dimension(props, key))
        .rev()
        .filter_map(|i| s.string(props, key, i))
        .find(|v| !v.is_empty())
        .map(PathBuf::from)
}

impl Instance {
    pub fn changed(&self, rt: &Runtime, props: Handle, args: Option<Handle>) -> Result<(), Status> {
        let s = rt.suites;
        let name = match args {
            Some(a) if s.string(a, c"OfxPropType", 0).as_deref() == Some("OfxTypeParameter") => {
                s.string(a, c"OfxPropName", 0).unwrap_or_default()
            }
            _ => String::new(),
        };
        // Setters can re-enter InstanceChanged before returning to us.
        if self.updating.swap(true, Ordering::AcqRel) {
            return Ok(());
        }
        struct Reset<'a>(&'a AtomicBool);
        impl Drop for Reset<'_> {
            fn drop(&mut self) {
                self.0.store(false, Ordering::Release);
            }
        }
        let _reset = Reset(&self.updating);
        rt.log.line(format_args!("changed={name}"));
        let recording = recording(s, props);
        let user_edit = args.is_some_and(|a| {
            s.string(a, c"OfxPropChangeReason", 0)
                .as_deref()
                .is_none_or(|v| v == "OfxChangeUserEdited")
        });
        let reload = name == "reload" && user_edit;
        let snapshot = rt.links.lookup(recording.as_deref(), reload);
        if reload {
            let previous = s.param_int(self.revision, None).unwrap_or(0);
            s.set_param_int(self.revision, previous.wrapping_add(1))?;
        }
        let error = recording
            .as_deref()
            .filter(|_| name == "openInApp" && user_edit)
            .and_then(|path| crate::launch::open(path).err());
        let text = error.as_deref().unwrap_or(&snapshot.status);
        if let Err(code) = s.set_param_string(self.status, text) {
            rt.log.line(format_args!("status setter returned {code}"));
        }
        Ok(())
    }
}
