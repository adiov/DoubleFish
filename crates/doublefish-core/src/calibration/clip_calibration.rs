//! Port of src/DoubleFish.Core/Calibration/ClipCalibration.cs.
//!
//! Reads the lens calibration that the camera stored in a clip. Public entry point: it lives in
//! the Calibration folder with its implementation, but in the `Api` namespace in the C#.
//!
//! Cameras that take dual lenses write a lens data block into every clip. It holds the design of
//! the lens and the factory measurements of the very unit that shot the clip, which is far more
//! exact than any preset or circle detection. [`read`] looks for it and falls back step by step:
//!
//! 1. [`CalibrationSource::ClipMetadata`]: the clip's own lens data block, if present, plausible,
//!    in agreement with the known design of the lens it names, and fitting the clip's frame.
//! 2. [`CalibrationSource::LensDefault`]: built-in design values (`factory_lens_defaults`) chosen
//!    by the lens name in the clip.
//! 3. [`CalibrationSource::None`]: nothing usable; use `lens_presets` or manual circles.
//!
//! To use the result with today's conversion, pass the model to `calibrated_settings::create`.

use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};

use super::camera_exif_facts::CameraExifFacts;
use super::lens_data_block::LensDataBlock;
use super::sensor_area_tag::SensorAreaTag;
use super::{
    clip_thumbnail_reader, factory_lens_defaults, factory_lens_model_builder, jpeg_exif_locator, lens_data_block_parser,
    lens_design_agreement, rf_714mm_single_fisheye, Error, Result,
};
use crate::api::{
    self, CalibrationSource, ClipCalibrationResult, ConversionSettings, FactoryLensDesign, FactoryLensModel, MediaInfo,
};
use crate::lenses::lens_presets;
use crate::support::dotnet_text::{self, format_double, format_double_custom};
use crate::CancellationToken;

/// How a clip's capture metadata says the lens lays its picture out.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RecordedLensLayout {
    Unknown,
    Single,
    Dual,
}

const NANOMETRES_PER_MILLIMETRE: f64 = 1_000_000.0;
const LENS_LAYOUT_JPEG_HEADER_LIMIT: i64 = 8 * 1024 * 1024;

/// The field angle at which `FactoryEyeModel::radius_90_pixels` is defined.
const QUARTER_TURN_DEGREES: f64 = 90.0;

/// How far the frame height implied by the recorded sensor area may be from the real frame
/// height, as a fraction of the frame height (1 %), for the lens data to count as belonging to
/// this picture.
const FRAME_SHAPE_TOLERANCE: f64 = 0.01;

/// The nominal image circle of one eye must be at least this fraction of the frame width across
/// (5 %). The known lenses give 42 to 47 %; a far smaller circle means the scale of the lens data
/// is wrong.
const MIN_CIRCLE_DIAMETER_FRACTION_OF_FRAME_WIDTH: f64 = 0.05;

/// The nominal image circle of one eye must be at most the frame width across: two circles side
/// by side cannot each be wider than the frame.
const MAX_CIRCLE_DIAMETER_FRACTION_OF_FRAME_WIDTH: f64 = 1.0;

/// Reads the calibration of a clip or JPEG. Only a few small pieces of the file's header are
/// read, so it is fast on files of any size. (`ClipCalibration.ReadAsync` in the C#.)
///
/// * `path`: the clip.
/// * `info`: the clip as probed by `MediaProbe.ProbeAsync`; its frame size decides the pixel
///   values of the model.
/// * `cancellation_token`: stops the read.
///
/// Always a result when the file can be read. Missing, unknown or damaged metadata is not an
/// error: the result then has a lower `ClipCalibrationResult::source` and says why in
/// `ClipCalibrationResult::notes`. The same holds for a path that opens but is not an ordinary
/// file (a device).
///
/// Fails with [`Error::Io`] when the file could not be opened or read (a missing file included),
/// with [`Error::Cancelled`] when the token was cancelled, and with `Argument` for an empty path.
pub fn read(path: &str, info: &MediaInfo, cancellation_token: &CancellationToken) -> Result<ClipCalibrationResult> {
    throw_if_empty(path)?;
    throw_if_cancellation_requested(cancellation_token)?;

    let mut notes = Vec::new();
    let facts = read_facts(path, &mut notes, cancellation_token, i64::MAX)?;
    Ok(resolve(facts.as_ref(), info.width, info.height, &mut notes))
}

/// Identifies the recorded lens layout without decoding a frame or building calibration.
pub fn read_recorded_lens_layout(path: &str, cancellation_token: &CancellationToken) -> Result<RecordedLensLayout> {
    let mut notes = Vec::new();
    let Some(facts) = read_facts(path, &mut notes, cancellation_token, LENS_LAYOUT_JPEG_HEADER_LIMIT)? else {
        return Ok(RecordedLensLayout::Unknown);
    };

    if lens_presets::is_rf_714mm(facts.lens_name.as_deref()) {
        return Ok(RecordedLensLayout::Single);
    }

    if factory_lens_defaults::find_by_lens_name(facts.lens_name.as_deref()).is_some()
        || facts.lens_data_block_bytes.as_deref().is_some_and(|data| lens_data_block_parser::try_parse(data, &mut notes).is_some())
    {
        return Ok(RecordedLensLayout::Dual);
    }

    Ok(RecordedLensLayout::Unknown)
}

/// `jpeg_header_limit` is `long.MaxValue` by default in the C#.
fn read_facts(
    path: &str,
    notes: &mut Vec<String>,
    cancellation_token: &CancellationToken,
    jpeg_header_limit: i64,
) -> Result<Option<CameraExifFacts>> {
    throw_if_cancellation_requested(cancellation_token)?;

    // Why the usual place (the thumbnail's Exif data) was empty. Only of
    // interest when the second place is empty too.
    let mut thumbnail_notes = Vec::new();
    let thumbnail_jpeg;
    let mut directory_boxes = None;

    const HEADER_SIZED_BUFFER_BYTES: usize = 4096;
    {
        let file = File::open(path)?;

        // `FileStream.CanSeek`: true for an ordinary file only.
        if !file.metadata().is_ok_and(|metadata| metadata.is_file()) {
            // A device or pipe (for example "NUL" or "CON" on Windows): it has no
            // length and no positions, so there is no box structure to walk.
            notes.push(
                "The path is not an ordinary file (it cannot be read at chosen positions), so it holds no clip metadata."
                    .to_string(),
            );
            return Ok(None);
        }

        let mut file = BufReader::with_capacity(HEADER_SIZED_BUFFER_BYTES, file);
        let mut header = [0_u8; 2];
        let header_length = read_at_least(&mut file, &mut header, cancellation_token)?;
        if jpeg_exif_locator::starts_with_jpeg(&header[..header_length]) {
            return CameraExifFacts::try_read_from_still(&mut file, notes, cancellation_token, jpeg_header_limit);
        }

        file.seek(SeekFrom::Start(0))?;
        thumbnail_jpeg = clip_thumbnail_reader::try_read(&mut file, &mut thumbnail_notes, cancellation_token)?;
        if thumbnail_jpeg.is_none() {
            // Cinema RAW Light clips carry the same directories as boxes of their own.
            directory_boxes = clip_thumbnail_reader::try_read_exif_directory_boxes(&mut file, cancellation_token)?;
        }
    }

    if let Some(thumbnail_jpeg) = thumbnail_jpeg {
        return Ok(CameraExifFacts::try_read_from_jpeg(&thumbnail_jpeg, notes));
    }

    if let Some(directory_boxes) = directory_boxes {
        return Ok(CameraExifFacts::try_read_from_directory_boxes(&directory_boxes, notes));
    }

    notes.append(&mut thumbnail_notes);
    Ok(None)
}

/// Decides the calibration from the facts taken out of a clip's Exif data. Separate from the
/// file reading so that the decision can be tested on its own.
///
/// Order of the decision: (1) the frame size and the recorded sensor area must be known and have
/// the same shape, otherwise nothing can be converted to pixels; (2) the clip's own lens data
/// block is used if it passes the range checks, agrees with the known design of the named lens
/// and gives a model that fits the frame; (3) otherwise the built-in design of the named lens is
/// used, under the same fit check; (4) otherwise there is no model. Every step down adds a note.
///
/// * `facts`: what the clip's metadata holds, or `None` when it has none.
/// * `frame_width_pixels`, `frame_height_pixels`: size of the clip's frame.
/// * `notes`: remarks collected so far; more are added and a copy of all ends up in the result.
pub(crate) fn resolve(
    facts: Option<&CameraExifFacts>,
    frame_width_pixels: i32,
    frame_height_pixels: i32,
    notes: &mut Vec<String>,
) -> ClipCalibrationResult {
    let Some(facts) = facts else {
        return no_model(None, notes);
    };

    if frame_width_pixels < 1 || frame_height_pixels < 1 {
        notes.push("The clip's frame size is unknown, so its lens data cannot be converted to pixels.".to_string());
        return no_model(Some(facts), notes);
    }

    let design = factory_lens_defaults::find_by_lens_name(facts.lens_name.as_deref());
    let sensor_area = facts.sensor_area_tag_items.as_deref().and_then(|items| SensorAreaTag::try_parse(items, notes));

    if lens_presets::is_rf_714mm_wide(facts.lens_name.as_deref(), facts.focal_length_millimetres) {
        let fitting_sensor_area = sensor_area.as_ref().filter(|sensor_area| {
            sensor_area_has_the_shape_of_the_frame(
                sensor_area.sensor_width_nanometres as f64,
                sensor_area.sensor_height_nanometres as f64,
                frame_width_pixels,
                frame_height_pixels,
            )
        });
        let Some(sensor_area) = fitting_sensor_area else {
            notes.push(
                "The RF 7–14mm model needs a recorded sensor area that matches this frame. The 7mm circle preset can be used instead."
                    .to_string(),
            );
            return no_model(Some(facts), notes);
        };

        // The lens name is known: without it the lens would not have been recognised.
        let lens_name = facts.lens_name.as_deref().unwrap_or_default();
        let single_fisheye = rf_714mm_single_fisheye::create(lens_name, sensor_area, frame_width_pixels, frame_height_pixels);
        notes.push("Using the measured 7mm lens projection with the sensor area recorded in this file.".to_string());
        return with_model(facts, single_fisheye, notes);
    }

    let clip_block = read_clip_block(facts, design, notes);

    let sensor_width_nanometres;
    let sensor_height_nanometres;
    if let Some(sensor_area) = &sensor_area {
        sensor_width_nanometres = sensor_area.sensor_width_nanometres as f64;
        sensor_height_nanometres = sensor_area.sensor_height_nanometres as f64;
        if !sensor_area_has_the_shape_of_the_frame(
            sensor_width_nanometres,
            sensor_height_nanometres,
            frame_width_pixels,
            frame_height_pixels,
        ) {
            notes.push(format!(
                "The clip's lens data belongs to a picture of a different shape: the recorded sensor area is {} x {} mm, the frame is {frame_width_pixels} x {frame_height_pixels} pixels. The clip was probably cropped, padded or rotated after recording, so the lens data is not used.",
                format_double_custom(sensor_width_nanometres / NANOMETRES_PER_MILLIMETRE, 3),
                format_double_custom(sensor_height_nanometres / NANOMETRES_PER_MILLIMETRE, 3)
            ));
            return no_model(Some(facts), notes);
        }
    } else if let Some(design) = design {
        // Without the recorded sensor area the pixel pitch has to be assumed.
        sensor_width_nanometres = design.typical_sensor_width_millimetres * NANOMETRES_PER_MILLIMETRE;
        sensor_height_nanometres = sensor_width_nanometres * f64::from(frame_height_pixels) / f64::from(frame_width_pixels);
        notes.push(format!(
            "The clip does not say which sensor area it recorded; a full-width recording ({} mm) is assumed. If the clip was shot in a cropped mode the circles will be misplaced.",
            format_double(design.typical_sensor_width_millimetres)
        ));
    } else {
        notes.push("The clip supplies no recorded sensor area, and no factory model is available to estimate it.".to_string());
        return no_model(Some(facts), notes);
    }

    let build_model = |block: &LensDataBlock, source: CalibrationSource| -> FactoryLensModel {
        factory_lens_model_builder::build(
            block,
            facts.lens_name.as_deref().or(design.map(|design| design.lens_name.as_str())).unwrap_or("Unknown dual lens"),
            sensor_width_nanometres,
            sensor_height_nanometres,
            frame_width_pixels,
            frame_height_pixels,
            source,
            sensor_area.as_ref().and_then(|sensor_area| sensor_area.camera_roll_degrees),
            sensor_area.as_ref().and_then(|sensor_area| sensor_area.camera_tilt_degrees),
        )
        // The frame and the sensor area were checked above and both blocks are validated, so the
        // builder has nothing to refuse (the C# would throw here as well).
        .expect("a validated lens data block, a frame and a sensor area of positive size")
    };

    if let Some(clip_block) = &clip_block {
        let clip_model = build_model(clip_block, CalibrationSource::ClipMetadata);
        match find_misfit(&clip_model) {
            None => return with_model(facts, clip_model, notes),
            Some(misfit) => notes.push(format!("The clip's lens data does not fit this clip and is not used: {misfit}")),
        }
    }

    let Some(design) = design else {
        notes.push(match &facts.lens_name {
            None => "The clip does not name its lens, so no built-in lens values apply.".to_string(),
            Some(lens_name) => format!("No built-in values exist for the lens \"{lens_name}\"."),
        });
        return no_model(Some(facts), notes);
    };

    let design_model = build_model(&factory_lens_defaults::to_lens_data_block(design), CalibrationSource::LensDefault);
    if let Some(design_misfit) = find_misfit(&design_model) {
        notes.push(format!("The built-in design values for {} do not fit this clip either: {design_misfit}", design.lens_name));
        return no_model(Some(facts), notes);
    }

    notes.push(format!(
        "Using built-in design values for {}; they do not include this lens unit's factory measurements.",
        design.lens_name
    ));
    with_model(facts, design_model, notes)
}

/// The clip's own lens data block, or `None` (with a note) when the clip has none, when it fails
/// the range checks, or when it contradicts the known design of the lens the clip names.
fn read_clip_block(facts: &CameraExifFacts, design: Option<&FactoryLensDesign>, notes: &mut Vec<String>) -> Option<LensDataBlock> {
    let Some(block_bytes) = facts.lens_data_block_bytes.as_deref() else {
        notes.push("The clip carries no lens data block.".to_string());
        return None;
    };

    let block = lens_data_block_parser::try_parse(block_bytes, notes)?;
    let Some(design) = design else {
        return Some(block);
    };

    let Some(disagreement) = lens_design_agreement::find_disagreement(&block, design) else {
        return Some(block);
    };

    notes.push(format!(
        "The clip's lens data block does not match the lens it names ({}) and is treated as damaged: {disagreement}",
        design.lens_name
    ));
    None
}

/// True when the recorded sensor area and the frame have the same shape, i.e. the frame height
/// that the sensor area implies (its height divided by the pixel size, which follows from the
/// widths) is within [`FRAME_SHAPE_TOLERANCE`] of the real frame height. On real clips the two
/// agree to a pixel or so (2159.4 against 2160 on the sample clip).
fn sensor_area_has_the_shape_of_the_frame(
    sensor_width_nanometres: f64,
    sensor_height_nanometres: f64,
    frame_width_pixels: i32,
    frame_height_pixels: i32,
) -> bool {
    let implied_frame_height_pixels = sensor_height_nanometres / sensor_width_nanometres * f64::from(frame_width_pixels);
    (implied_frame_height_pixels - f64::from(frame_height_pixels)).abs() <= f64::from(frame_height_pixels) * FRAME_SHAPE_TOLERANCE
}

/// A last sanity check on a finished model, whatever its source: does it describe two image
/// circles that can be on this frame? Lens data that fails belongs to another recording format,
/// or is damaged in a way the range checks could not see.
///
/// Returns a readable description of the first problem, or `None` when the model fits.
fn find_misfit(model: &FactoryLensModel) -> Option<String> {
    let frame_width_pixels = f64::from(model.frame_width_pixels);
    let frame_height_pixels = f64::from(model.frame_height_pixels);
    for eye in [&model.left_eye, &model.right_eye] {
        let centre_is_on_frame = eye.center_x_pixels >= 0.0
            && eye.center_x_pixels <= frame_width_pixels
            && eye.center_y_pixels >= 0.0
            && eye.center_y_pixels <= frame_height_pixels;
        if !centre_is_on_frame {
            return Some("it places an image circle centre outside the frame.".to_string());
        }
    }

    // One circle per half of the frame, as every side-by-side dual lens has.
    let frame_middle_x_pixels = frame_width_pixels / 2.0;
    let one_circle_per_half =
        (model.left_eye.center_x_pixels < frame_middle_x_pixels) != (model.right_eye.center_x_pixels < frame_middle_x_pixels);
    if !one_circle_per_half {
        return Some("it places both image circle centres in the same half of the frame.".to_string());
    }

    // Diameter of the nominal image circle: an ideal fisheye of this scale at the full field of view.
    let nominal_circle_diameter_pixels = model.left_eye.radius_90_pixels * model.fov_degrees / QUARTER_TURN_DEGREES;
    let smallest_diameter_pixels = frame_width_pixels * MIN_CIRCLE_DIAMETER_FRACTION_OF_FRAME_WIDTH;
    let largest_diameter_pixels = frame_width_pixels * MAX_CIRCLE_DIAMETER_FRACTION_OF_FRAME_WIDTH;
    let diameter_is_plausible =
        nominal_circle_diameter_pixels >= smallest_diameter_pixels && nominal_circle_diameter_pixels <= largest_diameter_pixels;
    if !diameter_is_plausible {
        return Some(format!(
            "its image circles would be {} pixels across on a frame {} pixels wide.",
            format_double_custom(nominal_circle_diameter_pixels, 0),
            model.frame_width_pixels
        ));
    }

    if frame_width_pixels > ConversionSettings::MAX_CIRCLE_PIXELS || frame_height_pixels > ConversionSettings::MAX_CIRCLE_PIXELS {
        return Some(format!(
            "the frame ({} x {} pixels) is larger than this program can convert.",
            model.frame_width_pixels, model.frame_height_pixels
        ));
    }

    None
}

fn with_model(facts: &CameraExifFacts, model: FactoryLensModel, notes: &[String]) -> ClipCalibrationResult {
    let is_eos_r5c = model.source == CalibrationSource::ClipMetadata
        && facts
            .camera_model_name
            .as_deref()
            .is_some_and(|camera_model_name| dotnet_text::equals_ordinal_ignore_case(camera_model_name, "Canon EOS R5 C"));
    ClipCalibrationResult {
        source: model.source,
        model: Some(if is_eos_r5c { FactoryLensModel { is_eos_r5c: true, ..model } } else { model }),
        lens_name: facts.lens_name.clone(),
        camera_model_name: facts.camera_model_name.clone(),
        focal_length_millimetres: facts.focal_length_millimetres,
        notes: freeze(notes),
    }
}

fn no_model(facts: Option<&CameraExifFacts>, notes: &[String]) -> ClipCalibrationResult {
    ClipCalibrationResult {
        source: CalibrationSource::None,
        model: None,
        lens_name: facts.and_then(|facts| facts.lens_name.clone()),
        camera_model_name: facts.and_then(|facts| facts.camera_model_name.clone()),
        focal_length_millimetres: facts.and_then(|facts| facts.focal_length_millimetres),
        notes: freeze(notes),
    }
}

/// A copy of the notes, so that the result cannot change after it is returned.
fn freeze(notes: &[String]) -> Vec<String> {
    notes.to_vec()
}

/// `ArgumentException.ThrowIfNullOrEmpty(path)`.
fn throw_if_empty(path: &str) -> Result<()> {
    if path.is_empty() {
        return Err(api::Error::argument("The value cannot be an empty string.", "path").into());
    }

    Ok(())
}

/// `CancellationToken.ThrowIfCancellationRequested`.
fn throw_if_cancellation_requested(cancellation_token: &CancellationToken) -> Result<()> {
    if cancellation_token.is_cancellation_requested() { Err(Error::Cancelled) } else { Ok(()) }
}

/// `Stream.ReadAtLeastAsync(buffer, buffer.Length, throwOnEndOfStream: false, cancellationToken)`:
/// fills the buffer unless the stream ends first, and returns the number of bytes read.
fn read_at_least<S: Read + ?Sized>(stream: &mut S, buffer: &mut [u8], cancellation_token: &CancellationToken) -> Result<usize> {
    throw_if_cancellation_requested(cancellation_token)?;
    let mut bytes_read = 0;
    while bytes_read < buffer.len() {
        match stream.read(&mut buffer[bytes_read..]) {
            Ok(0) => break,
            Ok(count) => bytes_read += count,
            Err(error) if error.kind() == std::io::ErrorKind::Interrupted => {}
            Err(error) => return Err(Error::Io(error)),
        }
    }

    Ok(bytes_read)
}
