//! Port of tests/DoubleFish.Core.Tests/Projection/Support/FlatClips.cs.
//!
//! Makes short 10 bit 4:2:2 clips in which every pixel has the same, exactly
//! known Y, Cb and Cr code values, stored losslessly (H.264 with -qp 0), with or without colour
//! tags. With such a clip a test can state the one correct output value of a
//! colour conversion and tell a wrong range or matrix from the right one.

use super::marker_frames;
use crate::api::{MediaInfo, Rational};
use crate::support::test_support::{ffmpeg_for_geometry_tests, ScratchFolder};
use crate::TimeSpan;
use std::sync::atomic::{AtomicU32, Ordering};

/// Frame width of the clips: two 512 pixel halves.
pub(crate) const WIDTH_PIXELS: i32 = 1024;

/// Frame height of the clips.
pub(crate) const HEIGHT_PIXELS: i32 = 512;

/// Number of frames in each clip.
pub(crate) const FRAME_COUNT: i32 = 3;

/// Writes the clip and returns the `MediaInfo` a probe of it would give.
///
/// `name` is the file name without extension; `y`, `cb` and `cr` are the 10 bit code values of
/// every pixel; `color_range` is "tv", "pc", or `None` for no range tag; `color_matrix` is for
/// example "bt709", or `None` for no matrix tag.
pub(crate) fn create(
    scratch: &ScratchFolder,
    name: &str,
    y: i32,
    cb: i32,
    cr: i32,
    color_range: Option<&str>,
    color_matrix: Option<&str>,
) -> MediaInfo {
    let raw_path = scratch.path_text_of(&format!("{name}.yuv"));
    let clip_path = scratch.path_text_of(&format!("{name}.mkv"));
    std::fs::write(&raw_path, build_raw_frames(y, cb, cr)).unwrap();

    // The tags are written with the setparams filter, which only labels
    // the frames. The output options -color_range / -colorspace must not
    // be used here: FFmpeg 7.1 would CONVERT the samples to the requested
    // range and matrix, and the clip would no longer hold the given codes.
    let mut tag_options: Vec<String> = Vec::new();
    if let Some(color_range) = color_range {
        tag_options.push(format!("range={color_range}"));
    }

    if let Some(color_matrix) = color_matrix {
        tag_options.push(format!("colorspace={color_matrix}"));
    }

    let size_text = marker_frames::size_text(WIDTH_PIXELS, HEIGHT_PIXELS);
    let set_params = format!("setparams={}", tag_options.join(":"));
    let mut arguments: Vec<&str> = vec!["-f", "rawvideo", "-pix_fmt", "yuv422p10le", "-s", &size_text, "-r", "5", "-i", &raw_path];
    if !tag_options.is_empty() {
        arguments.extend(["-vf", set_params.as_str()]);
    }

    arguments.extend(["-c:v", "libx264", "-qp", "0", "-preset", "ultrafast", clip_path.as_str()]);
    ffmpeg_for_geometry_tests::run(&arguments);
    assert_clip_holds_the_given_codes(&clip_path, y, cb, cr, color_range, color_matrix);

    MediaInfo {
        path: clip_path,
        width: WIDTH_PIXELS,
        height: HEIGHT_PIXELS,
        frame_rate: Rational::new(5, 1),
        duration: TimeSpan::from_seconds(f64::from(FRAME_COUNT) / 5.0),
        video_codec: "h264".to_string(),
        pixel_format: "yuv422p10le".to_string(),
        bit_depth: 10,
        color_range: color_range.map(str::to_string),
        color_matrix: color_matrix.map(str::to_string),
        has_audio: false,
        ..MediaInfo::default()
    }
}

/// Runs a filter graph on the first frame of a clip and returns the
/// 10 bit R, G, B values of one output pixel. The graph's output is
/// converted to planar RGB only if it is not RGB already.
#[allow(clippy::too_many_arguments)] // the parameter list of the C# helper
pub(crate) fn read_pixel_after_graph(
    scratch: &ScratchFolder,
    clip: &MediaInfo,
    graph: &str,
    output_label: &str,
    output_width_pixels: i32,
    output_height_pixels: i32,
    column: i32,
    row: i32,
) -> (i32, i32, i32) {
    // Stands in for the eight characters of a GUID in the C# file name: unique within the folder.
    static COUNTER: AtomicU32 = AtomicU32::new(0);
    let unique = COUNTER.fetch_add(1, Ordering::Relaxed);
    let output_path = scratch.path_text_of(&format!("pixel-{unique:08x}.raw"));
    ffmpeg_for_geometry_tests::run(&[
        "-i",
        &clip.path,
        "-filter_complex",
        graph,
        "-map",
        output_label,
        "-frames:v",
        "1",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "gbrp10le",
        &output_path,
    ]);

    let planes = std::fs::read(&output_path).unwrap();
    let samples_per_plane = output_width_pixels * output_height_pixels;
    assert_eq!((samples_per_plane * 3 * 2) as usize, planes.len());

    // gbrp10le: three planes in the order green, blue, red; two bytes per sample, low byte first.
    let read_sample = |plane_index: i32| -> i32 {
        let byte_index = (((plane_index * samples_per_plane) + (row * output_width_pixels) + column) * 2) as usize;
        i32::from(planes[byte_index]) | (i32::from(planes[byte_index + 1]) << 8)
    };

    (read_sample(2), read_sample(0), read_sample(1))
}

/// Text of a 2 x 2 x 2 .cube file that changes nothing.
pub(crate) fn identity_cube_text() -> String {
    ["LUT_3D_SIZE 2", "0 0 0", "1 0 0", "0 1 0", "1 1 0", "0 0 1", "1 0 1", "0 1 1", "1 1 1", ""].join("\n")
}

/// Guards the tests against their own fixture: reads the clip back
/// without any conversion and checks the first luma and chroma samples,
/// and that ffmpeg reports the tags that were asked for.
fn assert_clip_holds_the_given_codes(clip_path: &str, y: i32, cb: i32, cr: i32, color_range: Option<&str>, color_matrix: Option<&str>) {
    let raw_path = format!("{clip_path}.check.yuv");

    // Relabelled as limited range for writing: raw video output of a
    // full-range clip would otherwise be converted to limited range.
    let log = ffmpeg_for_geometry_tests::run(&[
        "-i",
        clip_path,
        "-vf",
        "setparams=range=tv",
        "-frames:v",
        "1",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "yuv422p10le",
        &raw_path,
    ]);
    let frame = std::fs::read(&raw_path).unwrap();
    let luma_samples = (WIDTH_PIXELS * HEIGHT_PIXELS) as usize;
    let read_sample =
        |sample_index: usize| -> i32 { i32::from(frame[sample_index * 2]) | (i32::from(frame[(sample_index * 2) + 1]) << 8) };

    assert_eq!(y, read_sample(0));
    assert_eq!(cb, read_sample(luma_samples));
    assert_eq!(cr, read_sample(luma_samples + (luma_samples / 2)));

    // ffmpeg describes the input stream as, for example,
    // "yuv422p10le(tv, bt709, progressive)".
    if let Some(color_range) = color_range {
        assert!(log.contains(&format!("yuv422p10le({color_range}")), "{log}");
    }

    if let Some(color_matrix) = color_matrix {
        assert!(log.contains(color_matrix), "{log}");
    }
}

fn build_raw_frames(y: i32, cb: i32, cr: i32) -> Vec<u8> {
    // yuv422p10le: a full-size Y plane, then Cb and Cr at half width; two bytes per sample.
    let luma_samples = (WIDTH_PIXELS * HEIGHT_PIXELS) as usize;
    let chroma_samples = luma_samples / 2;
    let mut frame = vec![0_u8; (luma_samples + (2 * chroma_samples)) * 2];
    fill_samples(&mut frame, 0, luma_samples, y);
    fill_samples(&mut frame, luma_samples, chroma_samples, cb);
    fill_samples(&mut frame, luma_samples + chroma_samples, chroma_samples, cr);

    let mut frames = vec![0_u8; frame.len() * FRAME_COUNT as usize];
    for index in 0..FRAME_COUNT as usize {
        frames[index * frame.len()..(index + 1) * frame.len()].copy_from_slice(&frame);
    }

    frames
}

fn fill_samples(buffer: &mut [u8], first_sample: usize, sample_count: usize, value: i32) {
    assert!((0..=1023).contains(&value), "{value} is not in 0..=1023");
    for sample in first_sample..first_sample + sample_count {
        buffer[sample * 2] = (value & 0xFF) as u8;
        buffer[(sample * 2) + 1] = (value >> 8) as u8;
    }
}

/// Formats a number for an assertion message without regional settings getting in the way.
pub(crate) fn describe(pixel: (i32, i32, i32)) -> String {
    format!("({}, {}, {})", pixel.0, pixel.1, pixel.2)
}
