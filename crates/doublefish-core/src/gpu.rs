//! Not a port of one C# file: the place of `src/DoubleFish.Core/Remap/Cuda/CudaProgram.cs` in this
//! engine, as far as its callers see it. The C# runs its kernels with CUDA; here they are the
//! kernels of the crate `doublefish-gpu` on wgpu (Metal on macOS, Direct3D 12 or Vulkan on
//! Windows), behind the cargo feature `gpu`.
//!
//! **The choice between the processor and the device** (`CudaProgram.ProcessorSelection` and
//! `CudaProgram.ProcessorScope` in the C#). The device is used when there is one, unless
//!
//! - the caller asks for the processor with a [`ProcessorScope`], or
//! - the environment variable `DOUBLEFISH_GPU` is `0` (not in the C#), or
//! - the crate is built without the feature `gpu`.
//!
//! The C# keeps the selection in an `AsyncLocal`, which follows an operation onto the threads it
//! starts. Here it is a thread-local: the operations of this crate read it on the calling thread
//! when they open (an export when it starts, a development session when it is opened), and a
//! thread that an operation starts takes over the selection with [`ProcessorScope::with`].
//!
//! **What runs on the device**: see [`crate::remap::gpu_projectors`] and
//! `ffmpeg::cinema_raw_full_development_session`. Every device road gives the words of the
//! processor road (the tests of the feature compare them on real pictures), so the choice changes
//! the speed and nothing else. Eligible RAW exports project directly from the developer's packed
//! GPU buffer. On matching Windows Vulkan/CUDA devices, the projected Y'CbCr stays on the GPU
//! through submission to NVENC.
//!
//! **Reporting** (`LastDevelopmentUsedCuda` and its like in the C#): a development session counts
//! the frames the device developed (`device_developed_frames`), [`GpuUse`] counts the frames of
//! one operation that the device projected, and an export reports both in `ExportResult`.

use std::cell::Cell;
use std::sync::atomic::{AtomicI64, Ordering};

/// The environment variable that keeps everything on the processor when it is `0`.
pub const SWITCH_VARIABLE: &str = "DOUBLEFISH_GPU";

/// Input accepted by the export projector. Resident frames contain packed RGB16.
pub(crate) enum ProjectionInput<'a> {
    Planar(&'a [u8]),
    #[cfg(feature = "gpu")]
    Resident(doublefish_gpu::ResidentRgb16<'a>),
}

pub(crate) enum YuvDestination<'a> {
    Host(&'a mut [u8]),
    #[cfg(all(windows, feature = "gpu"))]
    Shared(&'a mut doublefish_gpu::SharedBuffer),
}

pub(crate) enum YuvProjection {
    Unavailable,
    Host,
    /// On success the timeline value tells CUDA when it may read this frame.
    #[cfg(all(windows, feature = "gpu"))]
    Shared(Result<u64, doublefish_gpu::GpuError>),
}

pub(crate) type ProjectFrame<'a> = dyn FnMut(ProjectionInput<'_>, YuvDestination<'_>) -> YuvProjection + 'a;
pub(crate) type ProjectDeveloped<'a> = dyn FnMut(ProjectionInput<'_>) -> bool + 'a;

/// `CudaProgram.ProcessorSelection`. The C# also carries a CUDA device ordinal; wgpu chooses the
/// high-performance adapter itself.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ProcessorSelection {
    /// True keeps the work on the processor.
    pub use_cpu: bool,
}

thread_local! {
    static PROCESSOR: Cell<ProcessorSelection> = const { Cell::new(ProcessorSelection { use_cpu: false }) };
}

/// `CudaProgram.ProcessorScope`: while it lives, the operations this thread opens use the
/// selection it was made with. Dropping it brings the previous selection back.
#[derive(Debug)]
pub struct ProcessorScope {
    previous: ProcessorSelection,
}

impl ProcessorScope {
    /// `new ProcessorScope(useCpu)`.
    pub fn new(use_cpu: bool) -> ProcessorScope {
        Self::with(ProcessorSelection { use_cpu })
    }

    /// `new ProcessorScope(selection)`.
    pub fn with(selection: ProcessorSelection) -> ProcessorScope {
        ProcessorScope { previous: PROCESSOR.with(|processor| processor.replace(selection)) }
    }
}

impl Drop for ProcessorScope {
    fn drop(&mut self) {
        PROCESSOR.with(|processor| processor.set(self.previous));
    }
}

/// The selection of the calling thread.
pub fn processor_selection() -> ProcessorSelection {
    PROCESSOR.with(Cell::get)
}

/// True when the environment keeps everything on the processor.
#[cfg(feature = "gpu")]
fn switched_off() -> bool {
    std::env::var(SWITCH_VARIABLE).ok().as_deref() == Some("0")
}

/// True when the crate was built with the device kernels (cargo feature `gpu`).
pub const fn is_built_in() -> bool {
    cfg!(feature = "gpu")
}

/// `CudaProgram.HasSelectedDevice()`: true when an operation opened now on this thread may use
/// the device. Opens the device on the first call.
pub fn has_selected_device() -> bool {
    #[cfg(feature = "gpu")]
    {
        context().is_some()
    }
    #[cfg(not(feature = "gpu"))]
    {
        false
    }
}

/// The adapter and the graphics API of the device ("NVIDIA GeForce RTX 5080 (Vulkan)"), whatever
/// the selection; `None` when there is no usable device or the feature `gpu` is off.
pub fn device_description() -> Option<String> {
    #[cfg(feature = "gpu")]
    {
        opened_context().map(|context| format!("{} ({})", context.adapter_name(), context.backend()))
    }
    #[cfg(not(feature = "gpu"))]
    {
        None
    }
}

/// The frames of one operation that a device projector projected. Shared by reference between the
/// stages of the operation; the counters only grow.
#[derive(Debug, Default)]
pub struct GpuUse {
    projected_frames: AtomicI64,
    #[cfg(feature = "gpu")]
    resident_pipe_frames: AtomicI64,
}

impl GpuUse {
    #[cfg(feature = "gpu")]
    pub(crate) fn count_resident_pipe_frame(&self) {
        self.resident_pipe_frames.fetch_add(1, Ordering::Relaxed);
    }

    #[cfg(feature = "gpu")]
    pub(crate) fn resident_pipe_frames(&self) -> i64 {
        self.resident_pipe_frames.load(Ordering::Relaxed)
    }
    /// Frames a device projector projected.
    pub fn projected_frames(&self) -> i64 {
        self.projected_frames.load(Ordering::Relaxed)
    }

    #[cfg_attr(not(feature = "gpu"), allow(dead_code))]
    pub(crate) fn count_projected(&self) {
        self.projected_frames.fetch_add(1, Ordering::Relaxed);
    }
}

#[cfg(feature = "gpu")]
fn opened_context() -> Option<&'static doublefish_gpu::GpuContext> {
    use std::sync::OnceLock;
    static CONTEXT: OnceLock<Option<doublefish_gpu::GpuContext>> = OnceLock::new();
    CONTEXT.get_or_init(|| doublefish_gpu::GpuContext::new().ok()).as_ref()
}

/// The device for an operation opened now on this thread, or `None` when it stays on the
/// processor (see the module text). The device is opened once per process and never closed.
#[cfg(feature = "gpu")]
pub(crate) fn context() -> Option<&'static doublefish_gpu::GpuContext> {
    if processor_selection().use_cpu || switched_off() {
        return None;
    }

    opened_context()
}

/// A frame of 16-bit little-endian words as the words, without a copy when the bytes are aligned
/// (both targets are little-endian).
#[cfg(feature = "gpu")]
pub(crate) fn words(bytes: &[u8]) -> std::borrow::Cow<'_, [u16]> {
    // SAFETY: every bit pattern is a valid `u16`; `align_to` returns only correctly aligned words.
    let (before, middle, after) = unsafe { bytes.align_to::<u16>() };
    if before.is_empty() && after.is_empty() && cfg!(target_endian = "little") {
        std::borrow::Cow::Borrowed(middle)
    } else {
        std::borrow::Cow::Owned(bytes.chunks_exact(2).map(|word| u16::from_le_bytes([word[0], word[1]])).collect())
    }
}

/// Runs `fill` on `bytes` seen as 16-bit words; when the bytes are not aligned, on a copy that is
/// written back when `fill` succeeded.
#[cfg(feature = "gpu")]
pub(crate) fn fill_words<E>(bytes: &mut [u8], fill: impl FnOnce(&mut [u16]) -> Result<(), E>) -> Result<(), E> {
    {
        // SAFETY: every bit pattern is a valid `u16`; `align_to_mut` returns only correctly aligned words.
        let (before, middle, after) = unsafe { bytes.align_to_mut::<u16>() };
        if before.is_empty() && after.is_empty() && cfg!(target_endian = "little") {
            return fill(middle);
        }
    }

    let mut copy = vec![0_u16; bytes.len() / 2];
    fill(&mut copy)?;
    for (word, target) in copy.iter().zip(bytes.chunks_exact_mut(2)) {
        target.copy_from_slice(&word.to_le_bytes());
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_scope_selects_the_processor_for_its_thread_and_gives_the_previous_selection_back() {
        assert!(!processor_selection().use_cpu);
        {
            let _outer = ProcessorScope::new(true);
            assert!(processor_selection().use_cpu);
            assert!(!has_selected_device());
            {
                let _inner = ProcessorScope::new(false);
                assert!(!processor_selection().use_cpu);
            }

            assert!(processor_selection().use_cpu);
            assert!(!std::thread::spawn(|| processor_selection().use_cpu).join().expect("the thread ends"));
        }

        assert!(!processor_selection().use_cpu);
    }

    #[test]
    fn without_the_feature_there_is_no_device() {
        if !is_built_in() {
            assert!(!has_selected_device());
            assert_eq!(device_description(), None);
        }
    }
}
