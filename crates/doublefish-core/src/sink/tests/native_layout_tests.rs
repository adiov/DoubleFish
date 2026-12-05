//! Not ports: checks of the native declarations (`nvenc_native.rs`, `process_job.rs`) against the values the
//! C# uses.
//!
//! `NvencNative.cs` declares the SDK's structures as field offsets into zero-filled blocks, not as structures,
//! so there are no structure sizes to compare. What is compared: the version words, the GUID layout, and the
//! offsets of the C# against `#[repr(C)]` mirrors of the SDK structures that are small enough to write down
//! with confidence (nvEncodeAPI.h 12.1). The large ones (NV_ENC_CONFIG, NV_ENC_INITIALIZE_PARAMS,
//! NV_ENC_PIC_PARAMS, NV_ENC_LOCK_BITSTREAM) are checked by the encodes of the other test files only.
//! The two job-object structures of `VideoSink.cs` are real structures; their sizes are those of the Windows SDK.

use std::ffi::c_void;
use std::mem::{offset_of, size_of};

use crate::sink::nvenc_native::nv_enc::{self, Block};
use crate::sink::nvenc_native::Guid;
use crate::sink::process_job::native::{JobAccounting, JobObjectExtendedLimitInformation};

#[test]
fn the_job_object_structures_have_the_sizes_of_the_windows_sdk() {
    // JOBOBJECT_BASIC_AND_IO_ACCOUNTING_INFORMATION and JOBOBJECT_EXTENDED_LIMIT_INFORMATION on x64
    // (what Marshal.SizeOf gives for the C# declarations).
    assert_eq!(96, size_of::<JobAccounting>());
    assert_eq!(144, size_of::<JobObjectExtendedLimitInformation>());
    assert_eq!(16, offset_of!(JobObjectExtendedLimitInformation, limit_flags));
    assert_eq!(48, offset_of!(JobAccounting, read_operation_count));
    assert_eq!(72, offset_of!(JobAccounting, read_transfer_count));
}

#[test]
fn the_version_words_are_those_of_api_12_1() {
    assert_eq!(12 | (1 << 24), nv_enc::API_VERSION);
    // NVENCAPI_STRUCT_VERSION(ver) = NVENCAPI_VERSION | (ver << 16) | (0x7 << 28), some with bit 31.
    assert_eq!(0x7101_000C, nv_enc::struct_version(1, false));
    assert_eq!(0x7102_000C, nv_enc::struct_version(2, false));
    assert_eq!(0x7104_000C, nv_enc::struct_version(4, false));
    assert_eq!(0xF101_000C, nv_enc::struct_version(1, true));
    assert_eq!(0xF104_000C, nv_enc::struct_version(4, true));
    assert_eq!(0xF106_000C, nv_enc::struct_version(6, true));
    assert_eq!(0xF108_000C, nv_enc::struct_version(8, true));
}

#[test]
fn a_guid_has_the_layout_of_system_guid() {
    assert_eq!(16, size_of::<Guid>());
    let codec = nv_enc::CODEC_HEVC;
    assert_eq!((0x790C_DC88, 0x4522, 0x4D7B), (codec.data1, codec.data2, codec.data3));
    assert_eq!([0x94, 0x25, 0xBD, 0xA9, 0x97, 0x5F, 0x76, 0x03], codec.data4);
    assert_eq!(Guid::parse("51EC32B5-1B4C-453C-9CBD-B616BD621341"), nv_enc::PROFILE_HEVC_FREXT);
    assert_eq!(Guid::parse("90A7B826-DF06-4862-B9D2-CD6D73A08681"), nv_enc::preset(4));
    assert_ne!(nv_enc::preset(1), nv_enc::preset(7));
}

#[test]
fn a_block_is_written_at_field_offsets() {
    let mut block = Block::new(4096, nv_enc::struct_version(1, false));
    assert_eq!(4096, block.bytes());
    assert_eq!(nv_enc::struct_version(1, false), block.u32(0));
    block.set_u32(4, 0xAABB_CCDD);
    block.set_ptr(8, 0x1122_3344_5566_7788);
    block.set_id(20, nv_enc::CODEC_HEVC);
    block.set_u16(130, 0xBEEF);
    block.set_i32(136, -2);
    block.set_u64(24 + 16, 7);
    assert_eq!(0xAABB_CCDD, block.u32(4));
    assert_eq!(0x1122_3344_5566_7788, block.ptr(8));
    assert_eq!(0x790C_DC88, block.u32(20));
    assert_eq!(0xBEEF_0000, block.u32(128));
    assert_eq!(0xFFFF_FFFE, block.u32(136));
    assert_eq!(7, block.ptr(40));
    assert_eq!(block.pointer() as usize + 8, block.pointer_at(8));
    block.clear(nv_enc::struct_version(4, false));
    assert_eq!(nv_enc::struct_version(4, false), block.u32(0));
    assert_eq!(0, block.ptr(8));
}

// Mirrors of the small SDK structures, as nvEncodeAPI.h 12.1 declares them (the reserved tails left out).

#[repr(C)]
struct OpenEncodeSessionExParams {
    version: u32,
    device_type: u32,
    device: *mut c_void,
    reserved: *mut c_void,
    api_version: u32,
}

#[repr(C)]
struct CreateInputBuffer {
    version: u32,
    width: u32,
    height: u32,
    memory_heap: u32,
    buffer_fmt: u32,
    reserved: u32,
    input_buffer: *mut c_void,
    sys_mem_buffer: *mut c_void,
}

#[repr(C)]
struct CreateBitstreamBuffer {
    version: u32,
    size: u32,
    memory_heap: u32,
    reserved: u32,
    bitstream_buffer: *mut c_void,
    bitstream_buffer_ptr: *mut c_void,
}

#[repr(C)]
struct LockInputBuffer {
    version: u32,
    bit_fields: u32,
    input_buffer: *mut c_void,
    buffer_data_ptr: *mut c_void,
    pitch: u32,
}

#[repr(C)]
struct RegisterResource {
    version: u32,
    resource_type: u32,
    width: u32,
    height: u32,
    pitch: u32,
    sub_resource_index: u32,
    resource_to_register: *mut c_void,
    registered_resource: *mut c_void,
    buffer_format: u32,
    buffer_usage: u32,
}

#[repr(C)]
struct MapInputResource {
    version: u32,
    sub_resource_index: u32,
    input_resource: *mut c_void,
    registered_resource: *mut c_void,
    mapped_resource: *mut c_void,
    mapped_buffer_fmt: u32,
}

#[repr(C)]
struct CapsParam {
    version: u32,
    caps_to_query: u32,
}

#[test]
fn the_offsets_of_the_small_structures_are_those_of_the_header() {
    use nv_enc::{caps, create_bitstream, create_input, lock_input, map, open, register};

    assert_eq!(
        (open::DEVICE_TYPE, open::DEVICE, open::API_VERSION),
        (offset_of!(OpenEncodeSessionExParams, device_type), offset_of!(OpenEncodeSessionExParams, device), offset_of!(OpenEncodeSessionExParams, api_version))
    );
    assert_eq!(
        (create_input::WIDTH, create_input::HEIGHT, create_input::BUFFER_FORMAT, create_input::INPUT_BUFFER),
        (offset_of!(CreateInputBuffer, width), offset_of!(CreateInputBuffer, height), offset_of!(CreateInputBuffer, buffer_fmt), offset_of!(CreateInputBuffer, input_buffer))
    );
    assert_eq!(create_bitstream::BITSTREAM_BUFFER, offset_of!(CreateBitstreamBuffer, bitstream_buffer));
    assert_eq!(
        (lock_input::INPUT_BUFFER, lock_input::DATA_POINTER, lock_input::PITCH),
        (offset_of!(LockInputBuffer, input_buffer), offset_of!(LockInputBuffer, buffer_data_ptr), offset_of!(LockInputBuffer, pitch))
    );
    assert_eq!(
        (register::RESOURCE_TYPE, register::WIDTH, register::HEIGHT, register::PITCH),
        (offset_of!(RegisterResource, resource_type), offset_of!(RegisterResource, width), offset_of!(RegisterResource, height), offset_of!(RegisterResource, pitch))
    );
    assert_eq!(
        (register::RESOURCE_TO_REGISTER, register::REGISTERED_RESOURCE, register::BUFFER_FORMAT, register::BUFFER_USAGE),
        (
            offset_of!(RegisterResource, resource_to_register),
            offset_of!(RegisterResource, registered_resource),
            offset_of!(RegisterResource, buffer_format),
            offset_of!(RegisterResource, buffer_usage)
        )
    );
    assert_eq!(
        (map::REGISTERED_RESOURCE, map::MAPPED_RESOURCE, map::MAPPED_BUFFER_FORMAT),
        (offset_of!(MapInputResource, registered_resource), offset_of!(MapInputResource, mapped_resource), offset_of!(MapInputResource, mapped_buffer_fmt))
    );
    assert_eq!(caps::CAPS_TO_QUERY, offset_of!(CapsParam, caps_to_query));
}

/// The offsets the C# names, number by number (a slip of the keyboard in the port would otherwise only show
/// as a picture the encoder refuses, or worse, takes).
#[test]
fn the_offsets_are_the_numbers_of_the_c_sharp_file() {
    use nv_enc::{config, init, lock_output, pic, preset_config};

    assert_eq!(
        [4, 20, 36, 40, 44, 48, 52, 56, 60, 64, 68, 88, 96, 100, 136],
        [
            init::ENCODE_GUID, init::PRESET_GUID, init::WIDTH, init::HEIGHT, init::DAR_WIDTH, init::DAR_HEIGHT, init::FRAME_RATE_NUM, init::FRAME_RATE_DEN,
            init::ENABLE_ASYNC, init::ENABLE_PTD, init::BIT_FIELDS, init::ENCODE_CONFIG, init::MAX_WIDTH, init::MAX_HEIGHT, init::TUNING_INFO
        ]
    );
    assert_eq!(5, init::SPLIT_ENCODE_SHIFT);
    assert_eq!(8, preset_config::CONFIG);
    assert_eq!([4, 20, 24], [config::PROFILE_GUID, config::GOP_LENGTH, config::FRAME_INTERVAL_P]);
    assert_eq!(
        [40, 44, 48, 52, 56, 60, 64, 68, 72, 76, 130, 140],
        [
            config::RC_VERSION, config::RC_MODE, config::CONST_QP_P, config::CONST_QP_B, config::CONST_QP_I, config::AVERAGE_BIT_RATE, config::MAX_BIT_RATE,
            config::VBV_BUFFER_SIZE, config::VBV_INITIAL_DELAY, config::RC_BIT_FIELDS, config::LOOKAHEAD_DEPTH, config::MULTI_PASS
        ]
    );
    assert_eq!([168, 172, 184, 188, 232], [config::HEVC_LEVEL, config::HEVC_TIER, config::HEVC_BIT_FIELDS, config::HEVC_IDR_PERIOD, config::HEVC_VUI]);
    assert_eq!(
        [240, 244, 248, 252, 256, 260, 264, 284, 288, 292],
        [
            config::VUI_VIDEO_SIGNAL_TYPE_PRESENT, config::VUI_VIDEO_FORMAT, config::VUI_FULL_RANGE, config::VUI_COLOUR_DESCRIPTION_PRESENT, config::VUI_PRIMARIES,
            config::VUI_TRANSFER, config::VUI_MATRIX, config::VUI_TIMING_INFO_PRESENT, config::VUI_NUM_UNITS_IN_TICK, config::VUI_TIME_SCALE
        ]
    );
    assert_eq!([1 << 4, 1 << 6, 1 << 7], [config::OUTPUT_AUD, config::DISABLE_SPS_PPS, config::REPEAT_SPS_PPS]);
    assert_eq!([9, 11], [config::CHROMA_FORMAT_SHIFT, config::BIT_DEPTH_MINUS8_SHIFT]);
    assert_eq!([1 << 3, 1 << 5, 1 << 8], [config::ENABLE_AQ, config::ENABLE_LOOKAHEAD, config::ENABLE_TEMPORAL_AQ]);
    assert_eq!(
        [8, 24, 36, 40, 56, 64, 72],
        [
            lock_output::OUTPUT_BITSTREAM, lock_output::FRAME_INDEX, lock_output::SIZE_IN_BYTES, lock_output::OUTPUT_TIME_STAMP, lock_output::DATA_POINTER,
            lock_output::PICTURE_TYPE, lock_output::FRAME_AVERAGE_QP
        ]
    );
    assert_eq!(
        [4, 8, 12, 16, 20, 24, 32, 40, 48, 64, 68, 72],
        [
            pic::INPUT_WIDTH, pic::INPUT_HEIGHT, pic::INPUT_PITCH, pic::ENCODE_PIC_FLAGS, pic::FRAME_INDEX, pic::INPUT_TIME_STAMP, pic::INPUT_DURATION,
            pic::INPUT_BUFFER, pic::OUTPUT_BITSTREAM, pic::BUFFER_FORMAT, pic::PICTURE_STRUCT, pic::PICTURE_TYPE
        ]
    );
    assert_eq!((0x0010_0000, 0x0000_1000), (nv_enc::BUFFER_FORMAT_YUV444_TEN_BIT, nv_enc::BUFFER_FORMAT_YUV444));
    assert_eq!((0x2, 0x4, 0x8), (nv_enc::PIC_FLAG_FORCE_IDR, nv_enc::PIC_FLAG_OUTPUT_SPS_PPS, nv_enc::PIC_FLAG_EOS));
    assert_eq!((49, 33, 39, 16, 17), (nv_enc::CAPS_NUM_ENCODER_ENGINES, nv_enc::CAPS_SUPPORT_YUV444, nv_enc::CAPS_SUPPORT_TEN_BIT, nv_enc::CAPS_WIDTH_MAX, nv_enc::CAPS_HEIGHT_MAX));
    assert_eq!("out of memory (also: no free encoder session)", nv_enc::status_name(10));
    assert_eq!("status 99", nv_enc::status_name(99));
}
