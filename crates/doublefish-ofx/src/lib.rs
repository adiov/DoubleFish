//! DoubleFish's CPU OpenFX adapter. The only exported symbols are the two
//! OpenFX discovery functions. All state belongs to one Load/Unload interval.
mod describe;
mod host;
mod instance;
mod launch;
mod links;
mod log;
mod overlay;
mod render;
mod saved_time;
pub mod sys;

use host::Suites;
use std::ffi::{c_char, c_void, CStr};
use std::sync::{
    atomic::{AtomicPtr, Ordering},
    Arc, Mutex,
};
use std::thread::JoinHandle;
use sys::{Handle, Host, Plugin, Status};

const FAILED: Status = 1;
const DEFAULT: Status = 14;
static HOST: AtomicPtr<Host> = AtomicPtr::new(std::ptr::null_mut());
static ACTIVE: Mutex<Option<Arc<Runtime>>> = Mutex::new(None);

const fn version(text: &str) -> u32 {
    let mut value = 0;
    let mut i = 0;
    while i < text.len() {
        value = value * 10 + (text.as_bytes()[i] - b'0') as u32;
        i += 1;
    }
    value
}

static PLUGIN: Plugin = Plugin {
    plugin_api: c"OfxImageEffectPluginAPI".as_ptr(),
    api_version: 1,
    plugin_identifier: c"org.doublefish.ofx".as_ptr(),
    plugin_version_major: version(env!("CARGO_PKG_VERSION_MAJOR")),
    plugin_version_minor: version(env!("CARGO_PKG_VERSION_MINOR")),
    set_host,
    main_entry,
};

/// OpenFX discovery count.
#[no_mangle]
pub extern "C" fn OfxGetNumberOfPlugins() -> i32 {
    1
}

/// The single immutable OpenFX descriptor. No initialization occurs during discovery.
#[no_mangle]
pub extern "C" fn OfxGetPlugin(index: i32) -> *const Plugin {
    if index == 0 {
        &PLUGIN
    } else {
        std::ptr::null()
    }
}

unsafe extern "C" fn set_host(host: *mut Host) {
    HOST.store(host, Ordering::Release);
}

// Dropping a Rayon pool signals shutdown but does not wait for worker exit.
// The DLL must stay mapped through each worker's final thread-local destructor.
#[derive(Default)]
struct Workers(Vec<JoinHandle<()>>);
impl Drop for Workers {
    fn drop(&mut self) {
        for worker in self.0.drain(..) {
            let _ = worker.join();
        }
    }
}

struct Runtime {
    suites: Suites,
    pool: rayon::ThreadPool,
    // Struct fields drop in declaration order. Drop the pool before joining.
    _workers: Workers,
    log: log::Log,
    links: links::Store,
}

impl Runtime {
    unsafe fn load(host: *mut Host) -> Result<Self, Status> {
        if host.is_null() {
            return Err(4);
        }
        // SAFETY: OpenFX supplies a host for the lifetime of the loaded library.
        let suites = unsafe { Suites::fetch(host) }?;
        let mut workers = Workers::default();
        let pool = rayon::ThreadPoolBuilder::new()
            .spawn_handler(|thread| {
                let handle = std::thread::Builder::new()
                    .name(format!("DoubleFish {}", thread.index()))
                    .spawn(move || thread.run())?;
                workers.0.push(handle);
                Ok(())
            })
            .build()
            .map_err(|_| FAILED)?;
        let log = log::Log::open();
        // SAFETY: the host is valid throughout Load, as above.
        let props = unsafe { (*host).host };
        if !props.is_null() {
            log.line(format_args!(
                "host={:?} version={:?} workers={}",
                suites.string(props, c"OfxPropName", 0),
                suites.string(props, c"OfxPropVersionLabel", 0),
                workers.0.len()
            ));
        }
        Ok(Self {
            suites,
            pool,
            _workers: workers,
            log,
            links: links::Store::default(),
        })
    }

    fn action(&self, action: &CStr, effect: Handle, args: Handle, out: Handle) -> Result<(), Status> {
        self.log.line(format_args!("{}", action.to_string_lossy()));
        let s = self.suites;
        match action.to_bytes() {
            b"OfxActionDescribe" => describe::describe(s, effect),
            b"OfxImageEffectActionDescribeInContext" => describe::context(s, effect),
            b"OfxActionCreateInstance" => instance::create(s, effect),
            b"OfxActionDestroyInstance" => instance::destroy(s, effect),
            b"OfxImageEffectActionGetClipPreferences" => s.set_int(out, c"OfxImageEffectFrameVarying", 0, 1),
            b"OfxImageEffectActionGetRegionsOfInterest" => {
                let time = s.double(args, c"OfxPropTime", 0).unwrap_or_default();
                let clip = s.clip(effect, c"Source")?;
                let r = s.rod(clip, time).ok_or(DEFAULT)?;
                for (i, v) in [r.x1, r.y1, r.x2, r.y2].into_iter().enumerate() {
                    s.set_double(out, c"OfxImageClipPropRoI_Source", i as i32, v)?;
                }
                Ok(())
            }
            b"OfxActionInstanceChanged" | b"OfxActionSyncPrivateData" | b"OfxImageEffectActionRender" => {
                let props = s.properties(effect)?;
                // SAFETY: the host pairs Create and Destroy and does not destroy
                // the instance while an action on it is in flight.
                let instance = unsafe { instance::get(s, props) }?;
                if action == c"OfxImageEffectActionRender" {
                    render::render(self, instance, props, args)
                } else {
                    instance.changed(
                        self,
                        props,
                        if action == c"OfxActionInstanceChanged" {
                            Some(args)
                        } else {
                            None
                        },
                    )
                }
            }
            b"OfxActionPurgeCaches" => {
                self.links.purge();
                Ok(())
            }
            _ => Err(DEFAULT),
        }
    }
}

fn current() -> Option<Arc<Runtime>> {
    ACTIVE.lock().unwrap_or_else(std::sync::PoisonError::into_inner).clone()
}

unsafe extern "C" fn main_entry(name: *const c_char, effect: *const c_void, args: Handle, out: Handle) -> Status {
    let result = std::panic::catch_unwind(|| -> Result<(), Status> {
        if name.is_null() {
            return Err(FAILED);
        }
        // SAFETY: the action is a NUL-terminated OpenFX string, live until return.
        let action = unsafe { CStr::from_ptr(name) };
        if action == c"OfxActionLoad" {
            // SAFETY: setHost was invoked for this load by OpenFX.
            let runtime = unsafe { Runtime::load(HOST.load(Ordering::Acquire)) }?;
            runtime.log.line(format_args!("OfxActionLoad"));
            let previous = ACTIVE
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .replace(Arc::new(runtime));
            drop(previous);
            return Ok(());
        }
        if action == c"OfxActionUnload" {
            let previous = ACTIVE.lock().unwrap_or_else(std::sync::PoisonError::into_inner).take();
            if let Some(runtime) = previous {
                runtime.log.line(format_args!("OfxActionUnload"));
            }
            return Ok(());
        }
        #[cfg(test)]
        if action == c"test.panic" {
            panic!("test panic at C boundary");
        }
        let rt = current().ok_or(FAILED)?;
        let result = rt.action(action, effect.cast_mut(), args, out);
        if let Err(code) = result {
            if code != DEFAULT {
                rt.log.line(format_args!("Action {action:?} failed with status {code}"));
            }
        }
        result
    });
    match result {
        Ok(Ok(())) => 0,
        Ok(Err(code)) => code,
        Err(_) => {
            if let Some(runtime) = current() {
                runtime.log.line(format_args!("Panic caught at action boundary"));
            }
            FAILED
        }
    }
}

#[cfg(test)]
#[test]
fn catches_panics_at_the_action_boundary() {
    // SAFETY: the test and unload actions need no host handles.
    let action = |name: &CStr| unsafe {
        main_entry(
            name.as_ptr(),
            std::ptr::null(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
        )
    };
    assert_eq!(action(c"test.panic"), FAILED);
    assert_eq!(action(c"OfxActionUnload"), 0);
}
