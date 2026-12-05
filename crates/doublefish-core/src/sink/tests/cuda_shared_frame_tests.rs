use super::*;
use crate::sink::tests::sink_test_support as support;
use doublefish_gpu::{reference, GpuContext, MapSample, RgbProjector, SharedBuffer};

#[test]
fn vulkan_frame_reaches_the_registered_cuda_slot_word_for_word() {
    let required = std::env::var("DOUBLEFISH_TEST_REQUIRE_NVENC_INTEROP").as_deref() == Ok("1");
    if let Some(reason) = support::unavailable() {
        assert!(!required, "{reason}");
        eprintln!("skipped: {reason}");
        return;
    }
    let _lock = support::gpu();
    let context = GpuContext::new().unwrap();
    let (width, height) = (256usize, 192usize);
    let words = width * height * 3;
    let bytes = words * size_of::<u16>();
    let mut surface = match SharedBuffer::new(&context, bytes as u64) {
        Ok(surface) => surface,
        Err(error) => {
            assert!(!required, "{error}");
            eprintln!("skipped: {error}");
            return;
        }
    };
    let file = support::temp_file("vulkan-input.mp4");
    let mut settings = support::settings(&file, VideoSinkKind::NvencCuda, 1, Some(2));
    settings.width = width as i32;
    settings.height = height as i32;
    let mut sink = NvencSink::new(&settings, true, &CancellationToken::none()).unwrap();
    let descriptor = surface.descriptor();
    let mut wrong_gpu = descriptor;
    wrong_gpu.device_uuid[0] ^= 1;
    assert!(matches!(
        sink.prepare_vulkan_surface(&wrong_gpu),
        Err(VideoSinkError::NotSupported(_))
    ));
    if let Err(error) = sink.prepare_vulkan_surface(&descriptor) {
        // An integrated Vulkan adapter and a separate NVENC GPU legitimately cannot share the allocation.
        if !required && matches!(error, VideoSinkError::NotSupported(_)) {
            eprintln!("skipped: {error}");
            return;
        }
        panic!("import on matching devices failed: {error}");
    }

    let map: Vec<_> = (0..width * height)
        .map(|p| MapSample {
            column: (p % width) as i16,
            row: (p / width) as i16,
            opacity: u16::MAX,
            ..MapSample::default()
        })
        .collect();
    let weights = [0., 1., 0., 0.];
    let mut matrix = [0i64; 12];
    for p in 0..3 {
        matrix[5 * p] = 1 << 24;
    }
    let mut projector = RgbProjector::new(&context, width, height, words, &map, &weights, &matrix).unwrap();
    let _scope = CudaScope::new(sink.core.driver, sink.core.context).unwrap();
    let destination = lock(&sink.core.sessions[0].slots[0]).device;
    let mut copied = vec![0u16; words];
    for frame in 0..2usize {
        let source: Vec<_> = (0..words)
            .map(|i| (i * 659 + (i / (width * height)) * 2321 + frame * 17411) as u16)
            .collect();
        let expected = reference::project_yuv(&source, &map, &weights, &matrix, width, height, false, None);
        let ready = projector.project_yuv_to_shared(&source, None, &mut surface).unwrap();
        assert_eq!(ready, 1 + 2 * frame as u64);
        sink.external_frame
            .as_mut()
            .unwrap()
            .copy_to(destination, ready)
            .unwrap();
        // SAFETY: an actual registered NVENC slot in the retained current context. CUDA completed
        // its device-to-device copy before returning. Only this test downloads the input for comparison.
        assert_eq!(
            unsafe { (sink.core.driver.cuMemcpyDtoH_v2)(copied.as_mut_ptr().cast(), destination, bytes) },
            0
        );
        assert!(
            copied == expected,
            "CUDA slot differs from the projected reference on frame {frame}"
        );
    }
    println!("Vulkan → CUDA slot equals the reference for two distinct frames ({words} words each).");
}
