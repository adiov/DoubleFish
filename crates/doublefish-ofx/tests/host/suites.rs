//! Callbacks for the subset of OFX used by DoubleFish. The caller supplies handles
//! returned by this host and output addresses valid for the duration of a callback.
use super::properties::{self, name};
use super::{Clip, Effect, Parameter, Properties};
use doublefish_ofx::sys::{Handle, ImageEffectSuite, ParameterSuite, RectD, Status};
use std::ffi::{c_char, c_void, CStr};
use std::ptr;

pub(super) unsafe extern "C" fn fetch(host: Handle, key: *const c_char, version: i32) -> *const c_void {
    if host.is_null() || version != 1 {
        return ptr::null();
    }
    let key = unsafe { name(key) };
    if unsafe { &*host.cast::<Properties>() }
        .strings("unavailable")
        .contains(&key)
    {
        return ptr::null();
    }
    match key {
        "OfxPropertySuite" => ptr::addr_of!(properties::SUITE).cast(),
        "OfxImageEffectSuite" => ptr::addr_of!(IMAGE_EFFECT).cast(),
        "OfxParameterSuite" => ptr::addr_of!(PARAMETERS).cast(),
        _ => ptr::null(),
    }
}

unsafe extern "C" fn properties(handle: Handle, out: *mut Handle) -> Status {
    if handle.is_null() || out.is_null() {
        return 9;
    }
    unsafe { out.write((*handle.cast::<Effect>()).properties.handle()) };
    0
}

unsafe extern "C" fn parameter_set(handle: Handle, out: *mut Handle) -> Status {
    if handle.is_null() || out.is_null() {
        return 9;
    }
    unsafe { out.write(handle) };
    0
}

unsafe extern "C" fn clip_define(handle: Handle, key: *const c_char, out: *mut Handle) -> Status {
    if handle.is_null() || out.is_null() {
        return 9;
    }
    let effect = unsafe { &mut *handle.cast::<Effect>() };
    let clip = effect.clips.entry(unsafe { name(key) }.to_owned()).or_default();
    unsafe { out.write(clip.properties.handle()) };
    0
}

unsafe extern "C" fn clip_get_handle(
    handle: Handle,
    key: *const c_char,
    clip: *mut Handle,
    out: *mut Handle,
) -> Status {
    if handle.is_null() || clip.is_null() {
        return 9;
    }
    let effect = unsafe { &mut *handle.cast::<Effect>() };
    let Some(value) = effect.clips.get_mut(unsafe { name(key) }) else {
        return 3;
    };
    unsafe {
        if !out.is_null() {
            out.write(value.properties.handle());
        }
        clip.write(ptr::from_mut(&mut **value).cast());
    }
    0
}

unsafe extern "C" fn clip_properties(handle: Handle, out: *mut Handle) -> Status {
    if handle.is_null() || out.is_null() {
        return 9;
    }
    unsafe { out.write((*handle.cast::<Clip>()).properties.handle()) };
    0
}

unsafe extern "C" fn clip_image(handle: Handle, _: f64, _: *const RectD, out: *mut Handle) -> Status {
    if handle.is_null() || out.is_null() {
        return 9;
    }
    let clip = unsafe { &mut *handle.cast::<Clip>() };
    if !clip.present {
        return 1;
    }
    clip.image.pointer("OfxImagePropData", clip.pixels.as_mut_ptr().cast());
    clip.image.fetches += 1;
    unsafe { out.write(clip.image.handle()) };
    0
}

unsafe extern "C" fn release(handle: Handle) -> Status {
    if handle.is_null() {
        return 9;
    }
    unsafe { (*handle.cast::<Properties>()).releases += 1 };
    0
}

unsafe extern "C" fn definition(handle: Handle, _: f64, out: *mut RectD) -> Status {
    if handle.is_null() || out.is_null() {
        return 9;
    }
    unsafe { out.write((*handle.cast::<Clip>()).bounds) };
    0
}

unsafe extern "C" fn abort(_: Handle) -> i32 {
    0
}

static IMAGE_EFFECT: ImageEffectSuite = ImageEffectSuite {
    get_property_set: properties,
    get_param_set: parameter_set,
    clip_define,
    clip_get_handle,
    clip_get_property_set: clip_properties,
    clip_get_image: clip_image,
    clip_release_image: release,
    clip_get_region_of_definition: definition,
    abort,
    image_memory_alloc: ptr::null(),
    image_memory_free: ptr::null(),
    image_memory_lock: ptr::null(),
    image_memory_unlock: ptr::null(),
};

unsafe extern "C" fn define(handle: Handle, kind: *const c_char, key: *const c_char, out: *mut Handle) -> Status {
    if handle.is_null() || out.is_null() {
        return 9;
    }
    let effect = unsafe { &mut *handle.cast::<Effect>() };
    let parameter = effect.params.entry(unsafe { name(key) }.to_owned()).or_default();
    parameter.kind = unsafe { name(kind) }.to_owned();
    unsafe { out.write(parameter.properties.handle()) };
    0
}

unsafe extern "C" fn get_handle(handle: Handle, key: *const c_char, param: *mut Handle, out: *mut Handle) -> Status {
    if handle.is_null() || param.is_null() {
        return 9;
    }
    let effect = unsafe { &mut *handle.cast::<Effect>() };
    let Some(value) = effect.params.get_mut(unsafe { name(key) }) else {
        return 3;
    };
    unsafe {
        if !out.is_null() {
            out.write(value.properties.handle());
        }
        param.write(ptr::from_mut(&mut **value).cast());
    }
    0
}

// SAFETY: integer, choice and boolean parameters take one int*, and the one
// string parameter takes a char**. The host owns the returned string.
unsafe fn read(parameter: &Parameter, mut args: std::ffi::VaList<'_>) -> Status {
    if parameter.kind == "OfxParamTypeString" {
        let out = unsafe { args.next_arg::<*mut *const c_char>() };
        if out.is_null() {
            return 9;
        }
        unsafe { out.write(parameter.text.as_ptr()) };
    } else {
        let out = unsafe { args.next_arg::<*mut i32>() };
        if out.is_null() {
            return 9;
        }
        unsafe { out.write(parameter.value) };
    }
    0
}

unsafe extern "C" fn get_value(handle: Handle, args: ...) -> Status {
    if handle.is_null() {
        return 9;
    }
    let parameter = unsafe { &mut *handle.cast::<Parameter>() };
    parameter.reads_now += 1;
    unsafe { read(parameter, args) }
}

unsafe extern "C" fn get_value_at_time(handle: Handle, _: f64, args: ...) -> Status {
    if handle.is_null() {
        return 9;
    }
    let parameter = unsafe { &mut *handle.cast::<Parameter>() };
    parameter.reads_timed += 1;
    unsafe { read(parameter, args) }
}

unsafe extern "C" fn set_value(handle: Handle, mut args: ...) -> Status {
    if handle.is_null() {
        return 9;
    }
    let parameter = unsafe { &mut *handle.cast::<Parameter>() };
    parameter.writes += 1;
    // SAFETY: setters take a pointer to a NUL-terminated string or a promoted C int by value.
    if parameter.kind == "OfxParamTypeString" {
        let text = unsafe { args.next_arg::<*const c_char>() };
        if text.is_null() {
            return 9;
        }
        parameter.text = unsafe { CStr::from_ptr(text) }.to_owned();
    } else {
        parameter.value = unsafe { args.next_arg::<i32>() };
    }
    0
}

static PARAMETERS: ParameterSuite = ParameterSuite {
    define,
    get_handle,
    set_get_property_set: ptr::null(),
    get_property_set: ptr::null(),
    get_value,
    get_value_at_time,
    get_derivative: ptr::null(),
    get_integral: ptr::null(),
    set_value,
    set_value_at_time: ptr::null(),
    get_num_keys: ptr::null(),
    get_key_time: ptr::null(),
    get_key_index: ptr::null(),
    delete_key: ptr::null(),
    delete_all_keys: ptr::null(),
    copy: ptr::null(),
    edit_begin: ptr::null(),
    edit_end: ptr::null(),
};
