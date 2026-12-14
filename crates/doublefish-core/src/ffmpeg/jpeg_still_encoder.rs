//! Port of src/DoubleFish.Core/FFmpeg/JpegStillEncoder.cs.

use std::io::Write;

use super::ffmpeg_argument_format;
use super::ffmpeg_errors;
use super::ffmpeg_process::{self, FFmpegRunResult};
use super::precise_preview;
use super::still_image_exporter::{StillImageExportRequest, StillImageLayout};
use super::theater_still_renderer;
use super::windows_jpeg_still_encoder;
use super::{throw_if_cancellation_requested, Error, Result};
use crate::api::{FFmpegToolPaths, ProjectionMode};
use crate::color::lut_provider;
use crate::projection::filter_graph_builder;
use crate::projection::filter_graph_purpose::FilterGraphPurpose;
use crate::remap::theater_lens_settings;
use crate::support::dotnet_text;
use crate::CancellationToken;

const INPUT_LABEL: &str = "[0:v:0]";
const OUTPUT_LABEL: &str = "[vjpeg]";

// Example baseline quantization tables from ITU-T T.81, Annex K.1.
const LUMINANCE_TABLE: [i32; 64] = [
    16, 11, 10, 16, 24, 40, 51, 61,
    12, 12, 14, 19, 26, 58, 60, 55,
    14, 13, 16, 24, 40, 57, 69, 56,
    14, 17, 22, 29, 51, 87, 80, 62,
    18, 22, 37, 56, 68, 109, 103, 77,
    24, 35, 55, 64, 81, 104, 113, 92,
    49, 64, 78, 87, 103, 121, 120, 101,
    72, 92, 95, 98, 112, 100, 103, 99,
];

const CHROMINANCE_TABLE: [i32; 64] = [
    17, 18, 24, 47, 99, 99, 99, 99,
    18, 21, 26, 66, 99, 99, 99, 99,
    24, 26, 56, 99, 99, 99, 99, 99,
    47, 66, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99,
];

/// Writes the JPEG of a still export to `output_path`. Returns the JPEG thumbnail when the
/// Windows encoder wrote the picture (the largest 360-degree size), else `None`.
pub(crate) fn encode(
    tools: &FFmpegToolPaths,
    request: &StillImageExportRequest,
    output_path: &str,
    cancellation_token: &CancellationToken,
) -> Result<Option<Vec<u8>>> {
    let mut settings = request.frame_settings();
    if request.extend_to_360 && !request.is_monoscopic() && settings.output_width_pixels() == 16_384 {
        return encode_largest_360(tools, request, output_path, cancellation_token).map(Some);
    }

    let mut arguments: Vec<String> = ["-hide_banner", "-loglevel", "error", "-nostdin", "-n", "-noautorotate"].map(str::to_string).to_vec();
    let result = if request.is_theater() || settings.projection == ProjectionMode::Precise {
        if request.layout == StillImageLayout::MonoTheater {
            settings = theater_lens_settings::prepare(&request.source, &settings);
            crate::api::Error::throw_if_any_error(&settings.validate(Some(&request.source)))?;
        }

        let (width, height, mut rows) = if request.is_theater() {
            theater_still_renderer::render(
                tools,
                &request.source,
                &settings,
                settings.output_eye_size_pixels,
                request.layout,
                request.mono_theater_crop,
                cancellation_token,
            )?
        } else {
            precise_preview::render_still_rgb(tools, &request.source, &settings, cancellation_token)?
        };
        if rows.is_empty() {
            return Err(ffmpeg_errors::failed("The source image did not contain a decodable frame.", 0, String::new()));
        }
        if let Some(correction) = settings.eye_match {
            correction.apply_stereo_rgb24(&mut rows, width as usize);
        }

        arguments.extend(["-f", "rawvideo", "-pixel_format", "rgb24", "-video_size"].map(str::to_string));
        arguments.extend([dimensions(width, height), "-i".to_string(), "pipe:0".to_string()]);
        add_encode_arguments(&mut arguments, "", INPUT_LABEL, request, output_path)?;
        encode_rgb(tools, &arguments, &rows, cancellation_token)?
    } else {
        arguments.extend(["-i".to_string(), request.source.path.clone()]);
        add_encode_arguments(&mut arguments, &build_fast_graph(request)?, filter_graph_builder::OUTPUT_LABEL, request, output_path)?;
        ffmpeg_process::run(&tools.ffmpeg_path, &arguments, None, cancellation_token)?
    };

    if result.exit_code != 0 {
        return Err(ffmpeg_errors::create("FFmpeg could not write the JPEG still", result.exit_code, &result.standard_error));
    }
    // `!File.Exists(outputPath) || new FileInfo(outputPath).Length == 0`.
    if !std::fs::metadata(output_path).is_ok_and(|file| file.is_file() && file.len() != 0) {
        return Err(ffmpeg_errors::failed("FFmpeg did not write an image.", result.exit_code, result.standard_error));
    }
    Ok(None)
}

fn build_fast_graph(request: &StillImageExportRequest) -> Result<String> {
    let settings = request.frame_settings();
    let lut_path = lut_provider::get_lut_path(&settings.color)?;
    Ok(filter_graph_builder::build(
        &request.source,
        &settings,
        FilterGraphPurpose::EXPORT,
        lut_path.as_deref(),
        lut_provider::expects_full_range_code_values(&settings.color),
    )?)
}

/// `graph.TrimEnd().TrimEnd(';')`.
fn without_trailing_separator(graph: &str) -> &str {
    graph.trim_end_matches(dotnet_text::is_white_space).trim_end_matches(';')
}

fn encode_largest_360(
    tools: &FFmpegToolPaths,
    request: &StillImageExportRequest,
    output_path: &str,
    cancellation_token: &CancellationToken,
) -> Result<Vec<u8>> {
    // FFmpeg 7.1 rejects a 16384-square encoder raster at its signed
    // stride/height guard. The unpadded 2:1 frame remains valid.
    if !cfg!(windows) {
        // `PlatformNotSupportedException`, a `NotSupportedException`.
        return Err(Error::not_supported(windows_jpeg_still_encoder::NOT_SUPPORTED_MESSAGE));
    }

    let settings = request.frame_settings();
    let width = settings.output_width_pixels();
    let eye_size = settings.output_eye_size_pixels;
    let expected_bytes = width.checked_mul(eye_size).and_then(|pixels| pixels.checked_mul(3)).ok_or(Error::Overflow)?;
    let stereo_rgb = if settings.projection == ProjectionMode::Precise {
        let (_, _, mut rows) = precise_preview::render_still_rgb(tools, &request.source, &settings, cancellation_token)?;
        if let Some(correction) = settings.eye_match {
            correction.apply_stereo_rgb24(&mut rows, width as usize);
        }
        rows
    } else {
        let graph = format!(
            "{};{}format=rgb24{OUTPUT_LABEL}",
            without_trailing_separator(&build_fast_graph(request)?),
            filter_graph_builder::OUTPUT_LABEL
        );
        let arguments = |target: &str| -> Vec<String> {
            [
                "-hide_banner", "-loglevel", "error", "-nostdin", "-y", "-noautorotate", "-i", &request.source.path,
                "-filter_complex", &graph, "-map", OUTPUT_LABEL, "-frames:v", "1", "-an", "-sn", "-dn",
                "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "rgb24", target,
            ]
            .map(str::to_string)
            .to_vec()
        };
        let capture = ffmpeg_process::run_and_capture_raw_video(&tools.ffmpeg_path, arguments, expected_bytes, cancellation_token)?;
        if capture.exit_code != 0 {
            return Err(ffmpeg_errors::create("FFmpeg could not project the source image", capture.exit_code, &capture.standard_error));
        }
        capture.standard_output
    };

    if stereo_rgb.len() as i64 != i64::from(expected_bytes) {
        return Err(ffmpeg_errors::failed("The source image did not produce a complete frame.", 0, String::new()));
    }

    windows_jpeg_still_encoder::encode_360(output_path, &stereo_rgb, width, eye_size, request.image_quality, cancellation_token)
}

/// Feeds the RGB24 rows to an FFmpeg process that reads `pipe:0`, and waits for it.
fn encode_rgb(
    tools: &FFmpegToolPaths,
    arguments: &[String],
    rows: &[u8],
    cancellation_token: &CancellationToken,
) -> Result<FFmpegRunResult> {
    let mut encoder = ffmpeg_process::start(&tools.ffmpeg_path, arguments, true)?;
    let kill_on_cancel = {
        let killer = encoder.killer();
        ffmpeg_process::register_cancellation_kill(cancellation_token, move || killer.kill())
    };
    let log = encoder
        .take_standard_error()
        .and_then(|stream| std::thread::Builder::new().name("ffmpeg-log".to_string()).spawn(move || ffmpeg_process::read_tail(stream)).ok());
    let drain = encoder.take_standard_output().and_then(|mut stream| {
        std::thread::Builder::new()
            .name("ffmpeg-discard".to_string())
            .spawn(move || {
                let _ = std::io::copy(&mut stream, &mut std::io::sink());
            })
            .ok()
    });

    // A write that the cancellation interrupts fails with the pipe: the kill closes its far end.
    let mut incomplete = cancellation_token.is_cancellation_requested();
    if let Some(mut input) = encoder.take_standard_input() {
        if !incomplete && input.write_all(rows).is_err() {
            incomplete = true;
        }
        // Dropping the stream closes it: FFmpeg sees the end of its data.
    }

    let exit_code = encoder.wait();
    let error_log = log.and_then(|thread| thread.join().ok()).unwrap_or_default();
    if let Some(drain) = drain {
        let _ = drain.join();
    }
    kill_on_cancel.finish();
    throw_if_cancellation_requested(cancellation_token)?;
    let exit_code = exit_code?;
    let result_code = if exit_code == 0 && incomplete { 1 } else { exit_code };
    Ok(FFmpegRunResult { exit_code: result_code, standard_error: error_log })
}

fn add_encode_arguments(
    arguments: &mut Vec<String>,
    graph: &str,
    stereo_label: &str,
    request: &StillImageExportRequest,
    output_path: &str,
) -> Result<()> {
    let graph_prefix = if graph.is_empty() { String::new() } else { format!("{};", without_trailing_separator(graph)) };
    let packing = match (request.layout == StillImageLayout::Mono180, request.extend_to_360) {
        (true, true) => format!("{stereo_label}crop=iw/2:ih:0:0,pad=2*iw:ih:iw/2:0:black"),
        (true, false) => format!("{stereo_label}crop=iw/2:ih:0:0"),
        (false, true) => format!(
            "{stereo_label}split=2[leftInput][rightInput];\
             [leftInput]crop=iw/2:ih:0:0,pad=2*iw:ih:iw/2:0:black[left];\
             [rightInput]crop=iw/2:ih:iw/2:0,pad=2*iw:ih:iw/2:0:black[right];\
             [left][right]vstack=inputs=2"
        ),
        _ => format!("{stereo_label}null"),
    };
    let filter_graph = format!("{graph_prefix}{packing},format=yuvj422p{OUTPUT_LABEL}");
    let jpeg_quality = request.image_quality.wrapping_mul(10);
    let scale_percent = if jpeg_quality < 50 {
        // `DivideByZeroException` in the C# for a quality of zero, which validation refuses.
        5000_i32.checked_div(jpeg_quality).ok_or_else(|| Error::invalid_operation("Attempted to divide by zero."))?
    } else {
        200_i32.wrapping_sub(2_i32.wrapping_mul(jpeg_quality))
    };
    arguments.extend(["-filter_complex", &filter_graph, "-map", OUTPUT_LABEL].map(str::to_string));
    arguments.extend(["-frames:v", "1", "-an", "-sn", "-dn", "-map_metadata", "-1"].map(str::to_string));
    arguments.extend(["-c:v", "mjpeg", "-q:v", "1", "-qmin", "1"].map(str::to_string));
    arguments.extend(["-intra_matrix".to_string(), format_quantization_matrix(&LUMINANCE_TABLE, scale_percent)]);
    arguments.extend(["-chroma_intra_matrix".to_string(), format_quantization_matrix(&CHROMINANCE_TABLE, scale_percent)]);
    arguments.extend(["-force_duplicated_matrix", "1"].map(str::to_string));
    arguments.extend(["-pix_fmt", "yuvj422p", "-f", "image2", "-update", "1", output_path].map(str::to_string));
    Ok(())
}

fn dimensions(width: i32, height: i32) -> String {
    format!("{width}x{height}")
}

// At q=1, FFmpeg divides the matrix by eight to obtain its JPEG AC
// quantization steps. Its baseline JPEG encoder always uses DC step 8.
fn format_quantization_matrix(coefficients: &[i32], scale_percent: i32) -> String {
    coefficients
        .iter()
        .map(|value| {
            ffmpeg_argument_format::integer(
                8_i32.wrapping_mul((value.wrapping_mul(scale_percent).wrapping_add(50) / 100).clamp(1, 255)),
            )
        })
        .collect::<Vec<_>>()
        .join(",")
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Not a C# test: the argument list of the C# for quality 10 and for quality 3 (the two
    /// branches of the scale), checked by hand against the formula of libjpeg that it follows.
    #[test]
    fn quantization_matrices_follow_the_quality_scale() {
        // Quality 10: scale 0 percent, every step is the smallest (1), times FFmpeg's eight.
        assert_eq!(vec!["8"; 64].join(","), format_quantization_matrix(&LUMINANCE_TABLE, 200 - 2 * 100));
        // Quality 3: 5000 / 30 = 166 percent. 16 -> (16 * 166 + 50) / 100 = 27 -> 216; 99 -> 164 -> 1312.
        let luminance = format_quantization_matrix(&LUMINANCE_TABLE, 5000 / 30);
        assert!(luminance.starts_with("216,144,136,216,320,"), "{luminance}");
        let chrominance = format_quantization_matrix(&CHROMINANCE_TABLE, 5000 / 30);
        assert!(chrominance.ends_with(",1312,1312"), "{chrominance}");
    }

    #[test]
    fn eye_match_only_changes_the_right_eye_of_a_stereo_jpeg() {
        use crate::api::ConversionSettings;
        use crate::calibration::{calibrated_settings, factory_lens_defaults};
        use crate::color::eye_match::EyeMatch;
        use crate::ffmpeg::media_probe;
        use crate::ffmpeg::tests::ffmpeg_test_support::{self, SyntheticClipFixture};

        if ffmpeg_test_support::skip_because_ffmpeg_is_missing("eye_match_only_changes_the_right_eye_of_a_stereo_jpeg") {
            return;
        }
        let clips = SyntheticClipFixture::shared();
        let tools = ffmpeg_test_support::tools().unwrap();
        let token = CancellationToken::none();
        let jpeg = clips.new_output_path(".jpg");
        ffmpeg_test_support::run_ffmpeg(&[
            "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i", "color=gray:size=640x320",
            "-frames:v", "1", "-update", "1", &jpeg,
        ]);
        let source = media_probe::probe(&jpeg, &token).unwrap();
        let model = factory_lens_defaults::create_model(
            factory_lens_defaults::rf_s_39mm_dual_fisheye(), source.width, source.height, None, None,
        ).unwrap();
        for (projection, layout) in [
            (ProjectionMode::Fast, StillImageLayout::Stereo180),
            (ProjectionMode::Precise, StillImageLayout::Stereo180),
            (ProjectionMode::Precise, StillImageLayout::Theater16x9),
            (ProjectionMode::Precise, StillImageLayout::MonoTheater),
        ] {
            let settings = ConversionSettings {
                output_eye_size_pixels: 256,
                eye_match: EyeMatch::new([0.75; 3]),
                ..calibrated_settings::create(&source, &model, projection).unwrap()
            };
            let path = clips.new_output_path(".jpg");
            let request = StillImageExportRequest {
                layout,
                ..StillImageExportRequest::new(source.clone(), path.clone(), settings)
            };
            encode(tools, &request, &path, &token).unwrap();
            let args = ["-loglevel", "error", "-i", &path, "-pix_fmt", "rgb24", "-threads:v", "1", "-f", "rawvideo", "pipe:1"]
                .map(str::to_string);
            let decoded = ffmpeg_process::run_and_capture_output(&tools.ffmpeg_path, &args, &token).unwrap();
            assert_eq!(decoded.exit_code, 0, "{}", decoded.standard_error);
            let (w, h) = request.output_dimensions();
            let sample = |x: i32| decoded.standard_output[((h / 2 * w + x) * 3) as usize];
            // Both eyes start neutral grey. In mono, check both sides of the one picture.
            let left = sample(w / 4);
            let right = sample(3 * w / 4);
            assert!(left.abs_diff(128) <= 5, "{projection:?} {layout:?} reference: {left}");
            let expected = if request.is_monoscopic() { 128 } else { 96 };
            assert!(right.abs_diff(expected) <= 5, "{projection:?} {layout:?} corrected: {right}");
        }
    }

    /// The encoder's part of the C# test `PreviewRendererTests.JpegExportWritesTheSelectedStereoLayout`
    /// (which goes through `StillImageExporter.RunAsync`; its port is in `tests/preview_renderer_tests.rs`),
    /// and the fast road beside it.
    #[test]
    fn the_encoder_writes_the_selected_stereo_layout() {
        use crate::api::ConversionSettings;
        use crate::calibration::{calibrated_settings, factory_lens_defaults};
        use crate::ffmpeg::media_probe;
        use crate::ffmpeg::tests::ffmpeg_test_support::{self, SyntheticClipFixture};

        if ffmpeg_test_support::skip_because_ffmpeg_is_missing("the_encoder_writes_the_selected_stereo_layout") {
            return;
        }
        let clips = SyntheticClipFixture::shared();
        let token = CancellationToken::none();
        let jpeg = clips.new_output_path(".JPG");
        ffmpeg_test_support::run_ffmpeg(&[
            "-hide_banner", "-loglevel", "error", "-nostdin", "-y", "-i", &clips.silent_clip_path,
            "-frames:v", "1", "-update", "1", &jpeg,
        ]);

        let source = media_probe::probe(&jpeg, &token).unwrap();
        let model =
            factory_lens_defaults::create_model(factory_lens_defaults::rf_s_39mm_dual_fisheye(), source.width, source.height, None, None)
                .unwrap();
        let settings = ConversionSettings {
            output_eye_size_pixels: 256,
            ..calibrated_settings::create(&source, &model, ProjectionMode::Precise).unwrap()
        };
        let fast = ConversionSettings { projection: ProjectionMode::Fast, ..settings.clone() };
        let cases = [
            (&settings, StillImageLayout::Stereo180, false, 512, 256),
            (&settings, StillImageLayout::Stereo180, true, 512, 512),
            (&settings, StillImageLayout::Theater16x9, false, 512, 144),
            (&settings, StillImageLayout::Theater8x9, false, 512, 288),
            (&settings, StillImageLayout::TheaterUncropped, false, 512, 288),
            (&settings, StillImageLayout::Mono180, false, 256, 256),
            (&fast, StillImageLayout::Stereo180, false, 512, 256),
            (&fast, StillImageLayout::Stereo180, true, 512, 512),
        ];

        for (settings, layout, extend_to_360, width, height) in cases {
            let path = clips.new_output_path(".JPG");
            let request = StillImageExportRequest {
                image_quality: 5,
                extend_to_360,
                layout,
                ..StillImageExportRequest::new(source.clone(), path.clone(), settings.clone())
            };
            let thumbnail = encode(ffmpeg_test_support::tools().unwrap(), &request, &path, &token).unwrap();
            assert!(thumbnail.is_none());

            let output = media_probe::probe(&path, &token).unwrap();
            assert!(output.is_still_image);
            assert_eq!((width, height), (output.width, output.height), "{layout:?}, 360: {extend_to_360}");
            assert_eq!("yuvj422p", output.pixel_format);
        }
    }
}
