//! A sparse property array lets Fusion expose a path at index 1 while a read of index 0 fails.
use doublefish_ofx::sys::{Handle, PropertySuite, Status};
use std::collections::{BTreeMap, HashMap};
use std::ffi::{c_char, CStr, CString};
use std::ptr;

#[derive(Clone)]
enum Value {
    Int(i32),
    Double(f64),
    Pointer(Handle),
    Text(CString),
}

#[derive(Default, Clone)]
pub struct Properties {
    entries: HashMap<String, BTreeMap<i32, Value>>,
    pub fetches: usize,
    pub releases: usize,
}

impl Properties {
    pub fn handle(&mut self) -> Handle {
        ptr::from_mut(self).cast()
    }

    fn set(&mut self, name: &str, index: i32, value: Value) {
        self.entries.entry(name.to_owned()).or_default().insert(index, value);
    }

    pub fn text(&mut self, name: &str, index: i32, value: &str) {
        self.set(name, index, Value::Text(CString::new(value).unwrap()));
    }

    pub fn strings(&self, name: &str) -> Vec<&str> {
        self.entries
            .get(name)
            .into_iter()
            .flat_map(|values| values.values())
            .filter_map(|value| {
                if let Value::Text(text) = value {
                    text.to_str().ok()
                } else {
                    None
                }
            })
            .collect()
    }

    pub fn int(&self, name: &str) -> Option<i32> {
        match self.entries.get(name)?.get(&0)? {
            Value::Int(value) => Some(*value),
            _ => None,
        }
    }

    pub fn ints(&mut self, name: &str, values: &[i32]) {
        for (index, &value) in values.iter().enumerate() {
            self.set(name, index as i32, Value::Int(value));
        }
    }

    pub fn doubles(&mut self, name: &str, values: &[f64]) {
        for (index, &value) in values.iter().enumerate() {
            self.set(name, index as i32, Value::Double(value));
        }
    }

    pub fn numbers(&self, name: &str) -> Vec<f64> {
        self.entries
            .get(name)
            .into_iter()
            .flat_map(|values| values.values())
            .filter_map(|value| {
                if let Value::Double(number) = value {
                    Some(*number)
                } else {
                    None
                }
            })
            .collect()
    }

    pub fn pointer(&mut self, name: &str, value: Handle) {
        self.set(name, 0, Value::Pointer(value));
    }
}

// One implementation for every scalar and N-element pair in the OpenFX suite. Strings
// are copied when set, then borrowed by the plugin until the property changes again.
trait Field: Copy {
    type Output;
    unsafe fn store(self) -> Value;
    fn read(value: &Value) -> Option<Self::Output>;
}

macro_rules! scalar {
    ($ty:ty, $variant:ident) => {
        impl Field for $ty {
            type Output = $ty;
            unsafe fn store(self) -> Value {
                Value::$variant(self)
            }
            fn read(value: &Value) -> Option<Self> {
                if let Value::$variant(field) = value {
                    Some(*field)
                } else {
                    None
                }
            }
        }
    };
}

scalar!(i32, Int);
scalar!(f64, Double);
scalar!(Handle, Pointer);

impl Field for *const c_char {
    type Output = *mut c_char;
    unsafe fn store(self) -> Value {
        Value::Text(if self.is_null() {
            CString::default()
        } else {
            unsafe { CStr::from_ptr(self) }.to_owned()
        })
    }
    fn read(value: &Value) -> Option<Self::Output> {
        if let Value::Text(text) = value {
            Some(text.as_ptr().cast_mut())
        } else {
            None
        }
    }
}

/// All names supplied to the fake suites are OpenFX identifiers.
pub(super) unsafe fn name<'a>(key: *const c_char) -> &'a str {
    if key.is_null() {
        return "";
    }
    unsafe { CStr::from_ptr(key) }.to_str().unwrap_or("")
}

// SAFETY for the callbacks below: the caller passes a live set obtained from Properties::handle,
// a C string identifier, and, for vector arguments, room for the requested number of values.
unsafe extern "C" fn set<T: Field>(set: Handle, key: *const c_char, index: i32, value: T) -> Status {
    if set.is_null() || index < 0 {
        return 9;
    }
    unsafe { (*set.cast::<Properties>()).set(name(key), index, value.store()) };
    0
}

unsafe extern "C" fn set_n<T: Field>(handle: Handle, key: *const c_char, count: i32, values: *const T) -> Status {
    if values.is_null() || count < 0 {
        return 9;
    }
    for i in 0..count {
        let status = unsafe { set(handle, key, i, *values.add(i as usize)) };
        if status != 0 {
            return status;
        }
    }
    0
}

unsafe extern "C" fn get<T: Field>(set: Handle, key: *const c_char, index: i32, out: *mut T::Output) -> Status {
    if set.is_null() || out.is_null() {
        return 9;
    }
    let entries = unsafe { &(*set.cast::<Properties>()).entries };
    let Some(value) = entries
        .get(unsafe { name(key) })
        .and_then(|values| values.get(&index))
        .and_then(T::read)
    else {
        return 3;
    };
    unsafe { out.write(value) };
    0
}

unsafe extern "C" fn get_n<T: Field>(set: Handle, key: *const c_char, count: i32, out: *mut T::Output) -> Status {
    if out.is_null() || count < 0 {
        return 9;
    }
    for i in 0..count {
        let status = unsafe { get::<T>(set, key, i, out.add(i as usize)) };
        if status != 0 {
            return status;
        }
    }
    0
}

unsafe extern "C" fn reset(set: Handle, key: *const c_char) -> Status {
    if set.is_null() {
        return 9;
    }
    unsafe { (*set.cast::<Properties>()).entries.remove(name(key)) };
    0
}

unsafe extern "C" fn dimension(set: Handle, key: *const c_char, out: *mut i32) -> Status {
    if set.is_null() || out.is_null() {
        return 9;
    }
    let entries = unsafe { &(*set.cast::<Properties>()).entries };
    let Some(values) = entries.get(unsafe { name(key) }) else {
        return 3;
    };
    unsafe { out.write(values.keys().next_back().map_or(0, |i| i.saturating_add(1))) };
    0
}

pub(super) static SUITE: PropertySuite = PropertySuite {
    set_pointer: set::<Handle>,
    set_string: set::<*const c_char>,
    set_double: set::<f64>,
    set_int: set::<i32>,
    set_pointer_n: set_n::<Handle>,
    set_string_n: set_n::<*const c_char>,
    set_double_n: set_n::<f64>,
    set_int_n: set_n::<i32>,
    get_pointer: get::<Handle>,
    get_string: get::<*const c_char>,
    get_double: get::<f64>,
    get_int: get::<i32>,
    get_pointer_n: get_n::<Handle>,
    get_string_n: get_n::<*const c_char>,
    get_double_n: get_n::<f64>,
    get_int_n: get_n::<i32>,
    reset,
    get_dimension: dimension,
};
