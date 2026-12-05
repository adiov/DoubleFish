//! Port of src/DoubleFish.Core/Calibration/RawChromaticAberration.cs.
//!
//! Full-resolution lateral chromatic aberration correction before R5 C HQ demosaicing.

use rayon::prelude::*;

use super::raw_optical_corrections::RawOpticalCorrections;
use super::{Error, Result};
use crate::CancellationToken;

const SENSOR_ORIGIN_X: i32 = -1;

/// The interpolated camera colour planes of the uncorrected mosaic.
struct Planes {
    red: Vec<u16>,
    green: Vec<u16>,
    blue: Vec<u16>,
}

/// Copies a camera-linear Bayer mosaic and corrects its red and blue sites. Both buffers use the
/// full coded dimensions. The default CFA order is RGGB. A noise-reduced input (`has_reflected_column`,
/// false by default in the C#) already includes the reflected left column and has the working GRBG phase.
///
/// The C# also accepts the same buffer as source and destination; that call is [`correct_in_place`] here.
pub(crate) fn copy_and_correct(
    source: &[u16],
    width: i32,
    height: i32,
    destination: &mut [u16],
    optics: &RawOpticalCorrections,
    cancellation_token: &CancellationToken,
    has_reflected_column: bool,
) -> Result<()> {
    let planes = prepare(source, width, height, destination.len(), optics, cancellation_token, has_reflected_column)?;
    destination.copy_from_slice(source);
    correct(&planes, width, destination, optics, cancellation_token, has_reflected_column)
}

/// `CopyAndCorrect` with one buffer as both source and destination.
pub(crate) fn correct_in_place(
    mosaic: &mut [u16],
    width: i32,
    height: i32,
    optics: &RawOpticalCorrections,
    cancellation_token: &CancellationToken,
    has_reflected_column: bool,
) -> Result<()> {
    let planes = prepare(mosaic, width, height, mosaic.len(), optics, cancellation_token, has_reflected_column)?;
    correct(&planes, width, mosaic, optics, cancellation_token, has_reflected_column)
}

/// The argument checks and the first parallel loop of the C# `CopyAndCorrect`.
fn prepare(
    source: &[u16],
    width: i32,
    height: i32,
    destination_length: usize,
    optics: &RawOpticalCorrections,
    cancellation_token: &CancellationToken,
    has_reflected_column: bool,
) -> Result<Planes> {
    if width < 4
        || height < 4
        || (width & 1) != 0
        || (height & 1) != 0
        || i64::from(width) * i64::from(height) != source.len() as i64
        || destination_length != source.len()
    {
        return Err(Error::invalid_data("Chromatic aberration correction requires a full, even-sized RGGB mosaic."));
    }
    if !optics.profile.has_chromatic_aberration() {
        return Err(crate::api::Error::argument("The clip has no chromatic aberration profile.", "optics").into());
    }
    if !optics.first_half_centre.0.is_finite()
        || !optics.first_half_centre.1.is_finite()
        || !optics.second_half_centre.0.is_finite()
        || !optics.second_half_centre.1.is_finite()
    {
        return Err(crate::api::Error::argument("Chromatic aberration correction requires finite optical centres.", "optics").into());
    }
    throw_if_cancellation_requested(cancellation_token)?;

    // `checked(planeLength * 3)` for the rented buffer.
    let plane_length = source.len();
    if i32::try_from(plane_length).ok().and_then(|length| length.checked_mul(3)).is_none() {
        return Err(Error::invalid_data("Arithmetic operation resulted in an overflow."));
    }

    let mut planes = Planes { red: vec![0; plane_length], green: vec![0; plane_length], blue: vec![0; plane_length] };
    let width = width as usize;
    let height = height as usize;
    let mosaic_offset = if has_reflected_column { 0 } else { 1 };
    planes
        .red
        .par_chunks_mut(width)
        .zip(planes.green.par_chunks_mut(width))
        .zip(planes.blue.par_chunks_mut(width))
        .enumerate()
        .try_for_each(|(y, ((red, green), blue))| {
            throw_if_cancellation_requested(cancellation_token)?;
            prepare_row(source, width, height, y, red, green, blue, mosaic_offset);
            Ok::<(), Error>(())
        })?;
    Ok(planes)
}

/// The second parallel loop of the C# `CopyAndCorrect`; `destination` already holds the source.
fn correct(
    planes: &Planes,
    width: i32,
    destination: &mut [u16],
    optics: &RawOpticalCorrections,
    cancellation_token: &CancellationToken,
    has_reflected_column: bool,
) -> Result<()> {
    let mosaic_offset = if has_reflected_column { 0 } else { 1 };
    destination.par_chunks_mut(width as usize).enumerate().try_for_each(|(y, output)| {
        throw_if_cancellation_requested(cancellation_token)?;
        let red_row = (y & 1) == 0;
        let channel = if red_row { &planes.red } else { &planes.blue };
        let detail = &planes.green;
        let start = if red_row { 1 } else { 2 };

        // The original corrects up to the column before the final local sample.
        // Local x=0 is a reflected sample and is omitted from the coded output.
        let mut x = start;
        while x < width - 1 {
            let centre = if x < width / 2 { optics.first_half_centre } else { optics.second_half_centre };
            output[(x - mosaic_offset) as usize] = optics.profile.correct_chromatic_site(
                channel,
                detail,
                width,
                x,
                y as i32,
                f64::from(centre.0),
                f64::from(centre.1),
                red_row,
                1,
                SENSOR_ORIGIN_X,
            )?;
            x += 2;
        }

        Ok(())
    })
}

#[allow(clippy::too_many_arguments)]
fn prepare_row(source: &[u16], width: usize, height: usize, y: usize, red: &mut [u16], green: &mut [u16], blue: &mut [u16], mosaic_offset: usize) {
    let row = &source[y * width..(y + 1) * width];
    let reflected = 2 - mosaic_offset;
    red[0] = row[reflected];
    green[0] = row[reflected];
    blue[0] = row[reflected];
    if y == 0 || y == height - 1 {
        red[1..].copy_from_slice(&row[1 - mosaic_offset..width - mosaic_offset]);
        green[1..].copy_from_slice(&red[1..]);
        blue[1..].copy_from_slice(&red[1..]);
        return;
    }

    let last = row[width - 1 - mosaic_offset];
    red[width - 1] = last;
    green[width - 1] = last;
    blue[width - 1] = last;
    let above = &source[(y - 1) * width..y * width];
    let below = &source[(y + 1) * width..(y + 2) * width];
    let mut previous = i32::from(row[reflected]);
    let mut upper_left = i32::from(above[reflected]);
    let mut lower_left = i32::from(below[reflected]);
    let row_phase = (y & 1) << 1;
    for x in 1..width - 1 {
        let sensor = x - mosaic_offset;
        let centre = i32::from(row[sensor]);
        let upper = i32::from(above[sensor]);
        let lower = i32::from(below[sensor]);
        let horizontal = (previous + i32::from(row[sensor + 1])) >> 1;
        let vertical = (upper + lower) >> 1;
        let diagonal = (upper_left + i32::from(above[sensor + 1]) + lower_left + i32::from(below[sensor + 1])) >> 2;
        let (r, g, b) = match row_phase | (x & 1) {
            0 => (horizontal, (centre + diagonal) >> 1, vertical),
            1 => (centre, (horizontal + vertical) >> 1, diagonal),
            2 => (diagonal, (horizontal + vertical) >> 1, centre),
            _ => (vertical, (centre + diagonal) >> 1, horizontal),
        };
        red[x] = r as u16;
        green[x] = g as u16;
        blue[x] = b as u16;
        previous = centre;
        upper_left = upper;
        lower_left = lower;
    }
}

fn throw_if_cancellation_requested(cancellation_token: &CancellationToken) -> Result<()> {
    if cancellation_token.is_cancellation_requested() {
        Err(Error::Cancelled)
    } else {
        Ok(())
    }
}
