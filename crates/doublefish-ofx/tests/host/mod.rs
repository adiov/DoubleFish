//! Minimal Rust OpenFX host shared by integration tests and the packaged-library smoke check.
mod properties;
mod suites;

use doublefish_ofx::sys::{Handle, Host, Plugin, RectD, Status};
pub use properties::Properties;
use std::collections::BTreeMap;
use std::ffi::{CStr, CString};
use std::ptr;
use std::sync::{Mutex, MutexGuard};

pub const GENERAL: &str = "OfxImageEffectContextGeneral";
pub const FILTER: &str = "OfxImageEffectContextFilter";
pub const SOURCE: &str = "Source";
pub const OUTPUT: &str = "Output";

/// One host owns the library at a time. A host may create concurrent instances.
static HOST_LOCK: Mutex<()> = Mutex::new(());

pub struct Session<'a> {
    _lock: MutexGuard<'static, ()>,
    _properties: Box<Properties>,
    _host: Box<Host>,
    pub plugin: &'a Plugin,
    loaded: bool,
}

impl<'a> Session<'a> {
    pub fn new(plugin: &'a Plugin) -> Self {
        let lock = HOST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mut properties = Box::new(Properties::default());
        properties.text("OfxPropName", 0, "Rust host");
        properties.ints("OfxPropVersion", &[21, 1, 0, 14]);
        let mut host = Box::new(Host {
            host: properties.handle(),
            fetch_suite: suites::fetch,
        });
        // SAFETY: the two boxes pin the host and its properties until after Unload.
        unsafe { (plugin.set_host)(&mut *host) };
        Session {
            _lock: lock,
            _properties: properties,
            _host: host,
            plugin,
            loaded: false,
        }
    }

    pub fn load(&mut self, missing_suite: &str) -> Status {
        assert!(!self.loaded);
        self._properties.text("unavailable", 0, missing_suite);
        // SAFETY: no effect or properties are associated with the global Load/Unload actions.
        let status = unsafe {
            (self.plugin.main_entry)(c"OfxActionLoad".as_ptr(), ptr::null(), ptr::null_mut(), ptr::null_mut())
        };
        self.loaded = status == 0;
        status
    }

    pub fn unload(&mut self) -> Status {
        assert!(self.loaded);
        self.loaded = false;
        unsafe {
            (self.plugin.main_entry)(
                c"OfxActionUnload".as_ptr(),
                ptr::null(),
                ptr::null_mut(),
                ptr::null_mut(),
            )
        }
    }
}

impl Drop for Session<'_> {
    fn drop(&mut self) {
        if self.loaded {
            self.unload();
        }
    }
}

#[derive(Default)]
pub struct Parameter {
    pub kind: String,
    pub properties: Properties,
    pub value: i32,
    pub text: CString,
    pub writes: usize,
    pub reads_now: usize,
    pub reads_timed: usize,
}

#[derive(Default)]
pub struct Clip {
    pub properties: Properties,
    pub image: Properties,
    pub bounds: RectD,
    pub pixels: Vec<f32>,
    pub present: bool,
}

impl Clip {
    fn allocate(&mut self, width: i32, height: i32, padding: usize, output: bool) {
        self.present = true;
        self.bounds = RectD {
            x1: 0.0,
            y1: 0.0,
            x2: width as f64,
            y2: height as f64,
        };
        let stride = width as usize * 4 + padding;
        self.pixels = vec![-17.0; stride * height as usize];
        if !output {
            for (row, line) in self.pixels.chunks_exact_mut(stride).enumerate() {
                let top = height as usize - row - 1;
                for (column, pixel) in line[..width as usize * 4].chunks_exact_mut(4).enumerate() {
                    pixel.copy_from_slice(&[column as f32 / width as f32, top as f32 / height as f32, -0.5, 1.0]);
                }
            }
        }
        self.image
            .text("OfxImageEffectPropComponents", 0, "OfxImageComponentRGBA");
        self.image.text("OfxImageEffectPropPixelDepth", 0, "OfxBitDepthFloat");
        self.image
            .text("OfxImageEffectPropPreMultiplication", 0, "OfxImageAlphaPremultiplied");
        self.image
            .ints("OfxImagePropRowBytes", &[(stride * size_of::<f32>()) as i32]);
        self.image.ints("OfxImagePropBounds", &[0, 0, width, height]);
        self.image.doubles("OfxImageEffectPropRenderScale", &[1.0, 1.0]);
    }
}

#[derive(Default)]
pub struct Effect {
    pub properties: Properties,
    // OFX handles are addresses. Keep each clip and parameter stable even if the tree grows.
    pub clips: BTreeMap<String, Box<Clip>>,
    pub params: BTreeMap<String, Box<Parameter>>,
}

impl Effect {
    fn call(&mut self, plugin: &Plugin, action: &CStr, input: Handle, output: Handle) -> Status {
        // SAFETY: self and optional property sets are alive throughout this synchronous action.
        unsafe { (plugin.main_entry)(action.as_ptr(), ptr::from_mut(self).cast(), input, output) }
    }

    pub fn describe(plugin: &Plugin, context: &str) -> Box<Self> {
        let mut effect = Box::new(Self::default());
        assert_eq!(
            effect.call(plugin, c"OfxActionDescribe", ptr::null_mut(), ptr::null_mut()),
            0
        );
        let mut args = Properties::default();
        args.text("OfxImageEffectPropContext", 0, context);
        assert_eq!(
            effect.call(
                plugin,
                c"OfxImageEffectActionDescribeInContext",
                args.handle(),
                ptr::null_mut()
            ),
            0
        );
        effect
    }

    pub fn param(&mut self, key: &str) -> &mut Parameter {
        self.params.get_mut(key).unwrap()
    }
    pub fn clip(&mut self, key: &str) -> &mut Clip {
        self.clips.get_mut(key).unwrap()
    }

    fn writes(&self) -> usize {
        self.params.values().map(|p| p.writes).sum()
    }
}

pub struct Instance<'a> {
    plugin: &'a Plugin,
    pub effect: Box<Effect>,
    pub args: Properties,
}

impl<'a> Instance<'a> {
    pub fn new(plugin: &'a Plugin, page: &str, recording: &str, width: i32, height: i32, padding: usize) -> Self {
        let context = if page == "Edit" { FILTER } else { GENERAL };
        let mut effect = Effect::describe(plugin, context);
        effect.properties.text("OfxImageEffectPropContext", 0, context);
        effect.properties.text("OfxImageEffectPropResolvePage", 0, page);
        if !recording.is_empty() {
            effect
                .properties
                .text("OfxImageEffectPropSrcFilePath", i32::from(page == "Fusion"), recording);
        }
        for param in effect.params.values_mut() {
            param.value = param.properties.int("OfxParamPropDefault").unwrap_or(0);
        }
        effect.clip(SOURCE).allocate(width, height, padding, false);
        effect.clip(OUTPUT).allocate(width, height, padding, true);
        let mut args = Properties::default();
        args.doubles("OfxPropTime", &[20.0]);
        args.doubles("OfxImageEffectPropRenderScale", &[1.0, 1.0]);
        args.ints("OfxImageEffectPropRenderWindow", &[0, 0, width, height]);
        if page != "Fusion" {
            args.ints("OfxImageEffectPropSrcFrame", &[45]);
            args.ints("OfxImageEffectPropEyeToRender", &[0]);
        }

        assert_eq!(
            effect.call(plugin, c"OfxActionCreateInstance", ptr::null_mut(), ptr::null_mut()),
            0
        );
        let instance = Self { plugin, effect, args };
        assert_eq!(instance.effect.writes(), 0, "parameter setter in CreateInstance");
        instance
    }

    pub fn action(&mut self, action: &CStr, out: &mut Properties) -> Status {
        self.effect.call(self.plugin, action, self.args.handle(), out.handle())
    }

    pub fn change(&mut self, key: &str, value: i32) {
        self.effect.param(key).value = value;
        let mut change = Properties::default();
        change.text("OfxPropType", 0, "OfxTypeParameter");
        change.text("OfxPropName", 0, key);
        change.text("OfxPropChangeReason", 0, "OfxChangeUserEdited");
        change.doubles("OfxPropTime", &[-2.0e9]);
        let result = self.effect.call(
            self.plugin,
            c"OfxActionInstanceChanged",
            change.handle(),
            ptr::null_mut(),
        );
        assert_eq!(result, 0, "parameter {key}");
    }

    pub fn render(&mut self) -> Status {
        let writes = self.effect.writes();
        let result = self.effect.call(
            self.plugin,
            c"OfxImageEffectActionRender",
            self.args.handle(),
            ptr::null_mut(),
        );
        for (name, clip) in &self.effect.clips {
            assert_eq!(
                clip.image.fetches, clip.image.releases,
                "{name} image was leaked or released twice"
            );
        }
        assert_eq!(self.effect.writes(), writes, "parameter setter in Render");
        result
    }

    pub fn source(&self) -> &[f32] {
        &self.effect.clips[SOURCE].pixels
    }
    pub fn output(&self) -> &[f32] {
        &self.effect.clips[OUTPUT].pixels
    }
}

impl Drop for Instance<'_> {
    fn drop(&mut self) {
        let result = self.effect.call(
            self.plugin,
            c"OfxActionDestroyInstance",
            ptr::null_mut(),
            ptr::null_mut(),
        );
        if !std::thread::panicking() {
            assert_eq!(result, 0);
        }
    }
}

/// Exercise a scan followed by a real instance of each Resolve context. Tiny images
/// suppress the no-link overlay, making this a byte-for-byte pass-through check.
pub fn smoke(plugin: &Plugin) {
    // SAFETY: the plugin record and its strings live until the host unloads the library.
    unsafe {
        assert_eq!(CStr::from_ptr(plugin.plugin_api), c"OfxImageEffectPluginAPI");
        assert_eq!(CStr::from_ptr(plugin.plugin_identifier), c"org.doublefish.ofx");
    }
    assert_eq!(plugin.api_version, 1);
    let mut session = Session::new(plugin);
    assert_eq!(session.load(""), 0);
    Effect::describe(plugin, GENERAL);
    assert_eq!(session.unload(), 0);
    assert_eq!(session.load(""), 0);
    for page in ["Color", "Edit", "Fusion"] {
        let mut instance = Instance::new(plugin, page, "", 64, 32, 0);
        instance.change("showProblems", 0);
        assert_eq!(instance.render(), 0);
        assert_eq!(instance.effect.clips[SOURCE].image.fetches, 1);
        assert_eq!(instance.effect.clips[OUTPUT].image.fetches, 1);
        assert!(instance.output() == instance.source(), "{page} pass-through");
    }
    assert_eq!(session.unload(), 0);
}
