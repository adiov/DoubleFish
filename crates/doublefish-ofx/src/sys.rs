//! OpenFX 1.4 ABI from ofxCore.h, ofxProperty.h, ofxImageEffect.h and ofxParam.h.
//! Copyright OpenFX and contributors to the OpenFX project. SPDX-License-Identifier: BSD-3-Clause.
//!
//! The V1 suites are positional. Unused function slots are kept as opaque pointers and
//! never called. Both supported targets use the same size for data and function pointers.
use std::ffi::{c_char, c_int, c_uint, c_void};

/// Opaque property set, effect, clip, parameter set, or parameter, owned by the host.
pub type Handle = *mut c_void;
/// OpenFX action and suite return code.
pub type Status = c_int;
/// Dispatch an action to a plugin descriptor or instance.
pub type Entry = unsafe extern "C" fn(*const c_char, *const c_void, Handle, Handle) -> Status;

/// The plugin descriptor returned by OfxGetPlugin. All strings and callbacks are static.
#[repr(C)]
pub struct Plugin {
    pub plugin_api: *const c_char,
    pub api_version: c_int,
    pub plugin_identifier: *const c_char,
    pub plugin_version_major: c_uint,
    pub plugin_version_minor: c_uint,
    pub set_host: unsafe extern "C" fn(*mut Host),
    pub main_entry: Entry,
}

// SAFETY: the descriptor is immutable. Its strings are read-only and live as long as the library.
unsafe impl Sync for Plugin {}

/// The host offers suite addresses for the lifetime of the loaded library.
#[repr(C)]
pub struct Host {
    pub host: Handle,
    pub fetch_suite: unsafe extern "C" fn(Handle, *const c_char, c_int) -> *const c_void,
}

/// Rectangle in canonical image coordinates, with the origin at bottom left.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct RectD {
    pub x1: f64,
    pub y1: f64,
    pub x2: f64,
    pub y2: f64,
}

/// OfxPropertySuiteV1. The index argument in the scalar functions becomes a count in the N forms.
#[repr(C)]
pub struct PropertySuite {
    pub set_pointer: unsafe extern "C" fn(Handle, *const c_char, c_int, Handle) -> Status,
    pub set_string: unsafe extern "C" fn(Handle, *const c_char, c_int, *const c_char) -> Status,
    pub set_double: unsafe extern "C" fn(Handle, *const c_char, c_int, f64) -> Status,
    pub set_int: unsafe extern "C" fn(Handle, *const c_char, c_int, c_int) -> Status,
    pub set_pointer_n: unsafe extern "C" fn(Handle, *const c_char, c_int, *const Handle) -> Status,
    pub set_string_n: unsafe extern "C" fn(Handle, *const c_char, c_int, *const *const c_char) -> Status,
    pub set_double_n: unsafe extern "C" fn(Handle, *const c_char, c_int, *const f64) -> Status,
    pub set_int_n: unsafe extern "C" fn(Handle, *const c_char, c_int, *const c_int) -> Status,
    pub get_pointer: unsafe extern "C" fn(Handle, *const c_char, c_int, *mut Handle) -> Status,
    pub get_string: unsafe extern "C" fn(Handle, *const c_char, c_int, *mut *mut c_char) -> Status,
    pub get_double: unsafe extern "C" fn(Handle, *const c_char, c_int, *mut f64) -> Status,
    pub get_int: unsafe extern "C" fn(Handle, *const c_char, c_int, *mut c_int) -> Status,
    pub get_pointer_n: unsafe extern "C" fn(Handle, *const c_char, c_int, *mut Handle) -> Status,
    pub get_string_n: unsafe extern "C" fn(Handle, *const c_char, c_int, *mut *mut c_char) -> Status,
    pub get_double_n: unsafe extern "C" fn(Handle, *const c_char, c_int, *mut f64) -> Status,
    pub get_int_n: unsafe extern "C" fn(Handle, *const c_char, c_int, *mut c_int) -> Status,
    pub reset: unsafe extern "C" fn(Handle, *const c_char) -> Status,
    pub get_dimension: unsafe extern "C" fn(Handle, *const c_char, *mut c_int) -> Status,
}

/// OfxImageEffectSuiteV1.
#[repr(C)]
pub struct ImageEffectSuite {
    pub get_property_set: unsafe extern "C" fn(Handle, *mut Handle) -> Status,
    pub get_param_set: unsafe extern "C" fn(Handle, *mut Handle) -> Status,
    pub clip_define: unsafe extern "C" fn(Handle, *const c_char, *mut Handle) -> Status,
    pub clip_get_handle: unsafe extern "C" fn(Handle, *const c_char, *mut Handle, *mut Handle) -> Status,
    pub clip_get_property_set: unsafe extern "C" fn(Handle, *mut Handle) -> Status,
    pub clip_get_image: unsafe extern "C" fn(Handle, f64, *const RectD, *mut Handle) -> Status,
    pub clip_release_image: unsafe extern "C" fn(Handle) -> Status,
    pub clip_get_region_of_definition: unsafe extern "C" fn(Handle, f64, *mut RectD) -> Status,
    pub abort: unsafe extern "C" fn(Handle) -> c_int,
    pub image_memory_alloc: *const c_void,
    pub image_memory_free: *const c_void,
    pub image_memory_lock: *const c_void,
    pub image_memory_unlock: *const c_void,
}

/// OfxParameterSuiteV1. The variadic parameters depend on the kind of parameter being accessed.
#[repr(C)]
pub struct ParameterSuite {
    pub define: unsafe extern "C" fn(Handle, *const c_char, *const c_char, *mut Handle) -> Status,
    pub get_handle: unsafe extern "C" fn(Handle, *const c_char, *mut Handle, *mut Handle) -> Status,
    pub set_get_property_set: *const c_void,
    pub get_property_set: *const c_void,
    pub get_value: unsafe extern "C" fn(Handle, ...) -> Status,
    pub get_value_at_time: unsafe extern "C" fn(Handle, f64, ...) -> Status,
    pub get_derivative: *const c_void,
    pub get_integral: *const c_void,
    pub set_value: unsafe extern "C" fn(Handle, ...) -> Status,
    pub set_value_at_time: *const c_void,
    pub get_num_keys: *const c_void,
    pub get_key_time: *const c_void,
    pub get_key_index: *const c_void,
    pub delete_key: *const c_void,
    pub delete_all_keys: *const c_void,
    pub copy: *const c_void,
    pub edit_begin: *const c_void,
    pub edit_end: *const c_void,
}

// SAFETY: both tables are immutable function addresses, including their unused slots.
// They contain no instance or image handles. Each call still has to respect OFX threading rules.
unsafe impl Sync for ImageEffectSuite {}
unsafe impl Sync for ParameterSuite {}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::{offset_of, size_of};

    #[test]
    fn v1_suite_layouts_match_the_headers() {
        let pointer = size_of::<Handle>();
        assert_eq!(size_of::<PropertySuite>(), 18 * pointer);
        assert_eq!(size_of::<ImageEffectSuite>(), 13 * pointer);
        assert_eq!(size_of::<ParameterSuite>(), 18 * pointer);
        assert_eq!(offset_of!(PropertySuite, get_string), 9 * pointer);
        assert_eq!(offset_of!(ImageEffectSuite, clip_get_image), 5 * pointer);
        assert_eq!(offset_of!(ParameterSuite, get_value_at_time), 5 * pointer);
        assert_eq!(offset_of!(ParameterSuite, set_value), 8 * pointer);
    }
}
