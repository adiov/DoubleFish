//! OpenFX suite calls for the current host action. All handles are host-owned
//! and must stay in their defining instance and action. Copy strings before
//! calling another host function and release every fetched image on return.

use std::ffi::{CStr, CString};
use std::ptr;

use doublefish_core::link::frame_renderer::PixelBounds;
use doublefish_core::remap::float_rgba::{FloatRgbaImage, FloatRgbaImageMut};

use crate::sys::{Handle, Host, ImageEffectSuite, ParameterSuite, PropertySuite, RectD, Status};

const OK: Status = 0;
const MISSING_HOST_FEATURE: Status = 4;
const BAD_HANDLE: Status = 9;
const BAD_VALUE: Status = 11;
const IMAGE_FORMAT: Status = 1000;

fn check(status: Status) -> Result<(), Status> {
    if status == OK {
        Ok(())
    } else {
        Err(status)
    }
}

fn handle(operation: impl FnOnce(*mut Handle) -> Status) -> Result<Handle, Status> {
    let mut result = ptr::null_mut();
    check(operation(&mut result))?;
    if result.is_null() {
        Err(BAD_HANDLE)
    } else {
        Ok(result)
    }
}

/// The immutable OpenFX 1.4 suite tables shared by this load of the plugin.
#[derive(Clone, Copy)]
pub(crate) struct Suites {
    pub props: &'static PropertySuite,
    pub effects: &'static ImageEffectSuite,
    pub params: &'static ParameterSuite,
}

impl Suites {
    /// Fetch all mandatory suites, without retaining anything after Unload.
    ///
    /// # Safety
    /// The host and the three V1 tables it supplies must satisfy the OpenFX ABI
    /// and stay valid for the loaded lifetime of the plugin. A null table means
    /// that the suite is unavailable.
    pub unsafe fn fetch(host: *mut Host) -> Result<Self, Status> {
        // SAFETY: setHost supplied this host for the current load.
        let host = unsafe { host.as_ref() }.ok_or(MISSING_HOST_FEATURE)?;
        let fetch = |name: &CStr| {
            // SAFETY: name is a NUL-terminated suite identifier, version 1.
            unsafe { (host.fetch_suite)(host.host, name.as_ptr(), 1) }
        };
        // SAFETY: Each name and ABI type are paired per the OpenFX V1 headers.
        // Reject unavailable suites before making any calls through them.
        unsafe {
            Ok(Self {
                props: fetch(c"OfxPropertySuite")
                    .cast::<PropertySuite>()
                    .as_ref()
                    .ok_or(MISSING_HOST_FEATURE)?,
                effects: fetch(c"OfxImageEffectSuite")
                    .cast::<ImageEffectSuite>()
                    .as_ref()
                    .ok_or(MISSING_HOST_FEATURE)?,
                params: fetch(c"OfxParameterSuite")
                    .cast::<ParameterSuite>()
                    .as_ref()
                    .ok_or(MISSING_HOST_FEATURE)?,
            })
        }
    }

    // The effect/clip/parameter handles here come from the current host action.
    // The output pointer is live for the duration of each suite call. The
    // property-set output of get_handle and clip_get_handle is optional.
    pub fn properties(self, effect: Handle) -> Result<Handle, Status> {
        handle(|result| unsafe { (self.effects.get_property_set)(effect, result) })
    }

    pub fn parameters(self, effect: Handle) -> Result<Handle, Status> {
        handle(|result| unsafe { (self.effects.get_param_set)(effect, result) })
    }

    pub fn define_param(self, set: Handle, kind: &CStr, name: &CStr) -> Result<Handle, Status> {
        handle(|result| unsafe { (self.params.define)(set, kind.as_ptr(), name.as_ptr(), result) })
    }

    pub fn param(self, set: Handle, name: &CStr) -> Result<Handle, Status> {
        handle(|result| unsafe { (self.params.get_handle)(set, name.as_ptr(), result, ptr::null_mut()) })
    }

    pub fn define_clip(self, effect: Handle, name: &CStr) -> Result<Handle, Status> {
        handle(|result| unsafe { (self.effects.clip_define)(effect, name.as_ptr(), result) })
    }

    pub fn clip(self, effect: Handle, name: &CStr) -> Result<Handle, Status> {
        handle(|result| unsafe { (self.effects.clip_get_handle)(effect, name.as_ptr(), result, ptr::null_mut()) })
    }

    pub fn clip_properties(self, clip: Handle) -> Result<Handle, Status> {
        handle(|result| unsafe { (self.effects.clip_get_property_set)(clip, result) })
    }

    pub fn rod(self, clip: Handle, time: f64) -> Option<RectD> {
        let mut area = RectD::default();
        let status = unsafe { (self.effects.clip_get_region_of_definition)(clip, time, &mut area) };
        (status == OK
            && area.x1 < area.x2
            && area.y1 < area.y2
            && [area.x1, area.y1, area.x2, area.y2].into_iter().all(f64::is_finite))
        .then_some(area)
    }

    pub fn dimension(self, props: Handle, key: &CStr) -> i32 {
        let mut size = 0;
        if !props.is_null() && unsafe { (self.props.get_dimension)(props, key.as_ptr(), &mut size) } == OK {
            size.max(0)
        } else {
            0
        }
    }

    pub fn string(self, props: Handle, key: &CStr, index: i32) -> Option<String> {
        let mut value = ptr::null_mut();
        if props.is_null()
            || unsafe { (self.props.get_string)(props, key.as_ptr(), index, &mut value) } != OK
            || value.is_null()
        {
            return None;
        }
        // SAFETY: OFX returns a terminated string valid until the next host call.
        unsafe { CStr::from_ptr(value) }.to_str().ok().map(str::to_owned)
    }

    pub fn pointer(self, props: Handle, key: &CStr, index: i32) -> Option<Handle> {
        if props.is_null() {
            return None;
        }
        handle(|result| unsafe { (self.props.get_pointer)(props, key.as_ptr(), index, result) }).ok()
    }

    pub fn int(self, props: Handle, key: &CStr, index: i32) -> Option<i32> {
        if props.is_null() {
            return None;
        }
        let mut value = 0;
        let status = unsafe { (self.props.get_int)(props, key.as_ptr(), index, &mut value) };
        (status == OK).then_some(value)
    }

    pub fn double(self, props: Handle, key: &CStr, index: i32) -> Option<f64> {
        if props.is_null() {
            return None;
        }
        let mut value = 0.0;
        let status = unsafe { (self.props.get_double)(props, key.as_ptr(), index, &mut value) };
        (status == OK && value.is_finite()).then_some(value)
    }

    pub fn bounds(self, props: Handle, key: &CStr) -> Option<PixelBounds> {
        if props.is_null() {
            return None;
        }
        let mut values = [0; 4];
        let status = unsafe { (self.props.get_int_n)(props, key.as_ptr(), 4, values.as_mut_ptr()) };
        let [x1, y1, x2, y2] = values;
        (status == OK).then_some(PixelBounds { x1, y1, x2, y2 })
    }

    pub fn set_int(self, props: Handle, key: &CStr, index: i32, value: i32) -> Result<(), Status> {
        check(unsafe { (self.props.set_int)(props, key.as_ptr(), index, value) })
    }

    pub fn set_double(self, props: Handle, key: &CStr, index: i32, value: f64) -> Result<(), Status> {
        check(unsafe { (self.props.set_double)(props, key.as_ptr(), index, value) })
    }

    pub fn set_pointer(self, props: Handle, key: &CStr, index: i32, value: Handle) -> Result<(), Status> {
        check(unsafe { (self.props.set_pointer)(props, key.as_ptr(), index, value) })
    }

    pub fn set_string(self, props: Handle, key: &CStr, index: i32, value: &CStr) -> Result<(), Status> {
        check(unsafe { (self.props.set_string)(props, key.as_ptr(), index, value.as_ptr()) })
    }

    /// Boolean, integer and choice parameters all pass a single C int.
    pub fn param_int(self, param: Handle, time: Option<f64>) -> Option<i32> {
        let mut value = 0_i32;
        let out: *mut i32 = &mut value;
        // SAFETY: The caller selected one of the integer-backed controls.
        let status = unsafe {
            match time {
                Some(t) => (self.params.get_value_at_time)(param, t, out),
                None => (self.params.get_value)(param, out),
            }
        };
        (status == OK).then_some(value)
    }

    pub fn set_param_int(self, param: Handle, value: i32) -> Result<(), Status> {
        // SAFETY: The revision parameter takes one C int by value.
        check(unsafe { (self.params.set_value)(param, value) })
    }

    pub fn set_param_string(self, param: Handle, value: &str) -> Result<(), Status> {
        let text = CString::new(value).map_err(|_| BAD_VALUE)?;
        // SAFETY: The status parameter takes a string copied during the call.
        check(unsafe { (self.params.set_value)(param, text.as_ptr()) })
    }

    /// Acquire a CPU image for this render. The guard is in place even when
    /// validation of the host's format, bounds or row stride subsequently fails.
    pub fn image(self, clip: Handle, time: f64) -> Result<Image, Status> {
        let props = handle(|out| unsafe { (self.effects.clip_get_image)(clip, time, ptr::null(), out) })?;
        let lease = Lease {
            effects: self.effects,
            props,
        };
        if self.string(props, c"OfxImageEffectPropPixelDepth", 0).as_deref() != Some("OfxBitDepthFloat")
            || self.string(props, c"OfxImageEffectPropComponents", 0).as_deref() != Some("OfxImageComponentRGBA")
        {
            return Err(IMAGE_FORMAT);
        }
        let bounds = self.bounds(props, c"OfxImagePropBounds").ok_or(IMAGE_FORMAT)?;
        let data = self
            .pointer(props, c"OfxImagePropData", 0)
            .ok_or(IMAGE_FORMAT)?
            .cast::<f32>();
        let stride = self.int(props, c"OfxImagePropRowBytes", 0).ok_or(IMAGE_FORMAT)? as isize;
        let layout = Layout::new(data, bounds, stride)?;
        Ok(Image {
            _lease: lease,
            bounds,
            layout,
        })
    }
}

struct Lease {
    effects: &'static ImageEffectSuite,
    props: Handle,
}

impl Drop for Lease {
    fn drop(&mut self) {
        // SAFETY: Every successful clipGetImage has its own guard and is
        // released exactly once, on the host's action thread.
        unsafe { (self.effects.clip_release_image)(self.props) };
    }
}

const PIXEL_BYTES: usize = size_of::<[f32; 4]>();

struct Layout {
    top: *mut f32,
    step: isize,
    width: usize,
    height: usize,
    addresses: std::ops::Range<usize>,
}

impl Layout {
    fn new(bottom: *mut f32, bounds: PixelBounds, stride: isize) -> Result<Self, Status> {
        let width = bounds
            .x2
            .checked_sub(bounds.x1)
            .filter(|n| *n > 0)
            .ok_or(IMAGE_FORMAT)? as usize;
        let height = bounds
            .y2
            .checked_sub(bounds.y1)
            .filter(|n| *n > 0)
            .ok_or(IMAGE_FORMAT)? as usize;
        let bytes = width.checked_mul(PIXEL_BYTES).ok_or(IMAGE_FORMAT)?;
        if bottom.is_null()
            || !bottom.is_aligned()
            || stride % align_of::<f32>() as isize != 0
            || stride.unsigned_abs() < bytes
        {
            return Err(IMAGE_FORMAT);
        }
        let offset = stride.checked_mul((height - 1) as isize).ok_or(IMAGE_FORMAT)?;
        let first = bottom.addr();
        let last = first.checked_add_signed(offset).ok_or(IMAGE_FORMAT)?;
        let start = first.min(last);
        let end = first.max(last).checked_add(bytes).ok_or(IMAGE_FORMAT)?;
        if start == 0 || end - start > isize::MAX as usize {
            return Err(IMAGE_FORMAT);
        }
        Ok(Self {
            top: bottom.wrapping_byte_offset(offset),
            step: stride.checked_neg().ok_or(IMAGE_FORMAT)?,
            width,
            height,
            addresses: start..end,
        })
    }
}

/// A checked full-resolution or proxy image. Views borrow the lease, so no
/// worker can retain a pixel reference after clipReleaseImage.
pub(crate) struct Image {
    _lease: Lease,
    pub bounds: PixelBounds,
    layout: Layout,
}

impl Image {
    /// Reject any possible alias between source and output before borrowing.
    pub fn overlaps(&self, other: &Self) -> bool {
        let a = &self.layout.addresses;
        let b = &other.layout.addresses;
        a.start < b.end && b.start < a.end
    }

    /// Restrict writes to the render window, even for an uninitialized output.
    /// False indicates that no part of the window lies in this host image.
    pub fn restrict_output(&mut self, window: PixelBounds) -> bool {
        let old = self.bounds;
        let bounds = PixelBounds {
            x1: old.x1.max(window.x1),
            y1: old.y1.max(window.y1),
            x2: old.x2.min(window.x2),
            y2: old.y2.min(window.y2),
        };
        if bounds.x1 >= bounds.x2 || bounds.y1 >= bounds.y2 {
            return false;
        }
        let layout = &mut self.layout;
        let dx = (bounds.x1 - old.x1) as usize;
        let dy = (old.y2 - bounds.y2) as usize;
        layout.top = layout
            .top
            .wrapping_byte_offset(dy as isize * layout.step)
            .wrapping_add(4 * dx);
        layout.width = (bounds.x2 - bounds.x1) as usize;
        layout.height = (bounds.y2 - bounds.y1) as usize;
        self.bounds = bounds;
        true
    }

    /// Borrow the readable Source image, starting at its top scanline.
    pub fn source(&self) -> FloatRgbaImage<'_> {
        let l = &self.layout;
        // SAFETY: OpenFX supplies a readable CPU Source allocation until release.
        // Layout checks the span, stride, row separation, and float alignment.
        unsafe { FloatRgbaImage::from_raw(l.top, l.width, l.height, l.step) }
    }

    /// Clear and borrow only the writable Output region. Never read or make
    /// float references to uninitialized output pixels or the padding.
    pub fn output(&mut self) -> FloatRgbaImageMut<'_> {
        let l = &self.layout;
        // SAFETY: Output is exclusive for this action, checked for overlap
        // with Source before use. The clipped rows fit in the validated layout.
        unsafe {
            for row in 0..l.height {
                l.top.byte_offset(row as isize * l.step).write_bytes(0, l.width * 4);
            }
            FloatRgbaImageMut::from_raw(l.top, l.width, l.height, l.step)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn image_layout_handles_both_stride_signs_and_nonzero_bounds() {
        let mut pixels = [0.0_f32; 30];
        let low = pixels.as_mut_ptr();
        let high = low.wrapping_add(20);
        let bounds = PixelBounds { x1: 5, y1: -9, x2: 7, y2: -6 };
        for (start, stride, expected_top) in [(low, 40, high), (high, -40, low)] {
            let layout = Layout::new(start, bounds, stride).unwrap();
            assert_eq!(layout.top, expected_top);
            assert_eq!(layout.step, -stride);
            assert_eq!((layout.width, layout.height), (2, 3));
            assert_eq!(layout.addresses, low.addr()..low.addr() + 112);
        }
    }

    #[test]
    fn image_layout_refuses_incomplete_or_unaddressable_rows() {
        let mut pixels = [0.0_f32; 16];
        let data = pixels.as_mut_ptr();
        let bounds = PixelBounds { x1: 0, y1: 0, x2: 2, y2: 2 };
        for stride in [0, 28, -28, 33] {
            assert!(Layout::new(data, bounds, stride).is_err());
        }
        assert!(Layout::new(ptr::null_mut(), bounds, 32).is_err());
        assert!(Layout::new(data.wrapping_byte_add(1), bounds, 32).is_err());
        assert!(Layout::new(data, PixelBounds { x2: 0, ..bounds }, 32).is_err());
        assert!(Layout::new(data, PixelBounds { y1: i32::MIN, ..bounds }, 32).is_err());
        assert!(Layout::new(data, bounds, isize::MIN).is_err());
    }
}
