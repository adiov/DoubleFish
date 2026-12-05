//! Port of src/DoubleFish.Core/Corrections/ParallaxDetector.cs.
//!
//! Float Hessian keypoints in one native-resolution fisheye from the RENO detector.

use rayon::prelude::*;

use super::{stabilization_keypoint_order, throw_if_cancellation_requested, Error, Result};
use crate::CancellationToken;

/// The C# default of `points_per_cell`.
pub(crate) const POINTS_PER_CELL: i32 = 13;

/// A detected point: its position in the eye image, its response (at most 65535) and its grid cell.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Keypoint {
    pub(crate) x: i32,
    pub(crate) y: i32,
    pub(crate) response: i32,
    pub(crate) cell: i32,
}

/// The grid of detection cells (the C# tuple `(MarginX, MarginY, CellWidth, CellHeight, Across, Down)`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Grid {
    pub(crate) margin_x: i32,
    pub(crate) margin_y: i32,
    pub(crate) cell_width: i32,
    pub(crate) cell_height: i32,
    pub(crate) across: i32,
    pub(crate) down: i32,
}

/// `ParallaxDetector.Find`. The C# defaults of the trailing arguments are `points_per_cell`
/// [`POINTS_PER_CELL`], `minimum_response` 0 and `use_stabilization_ordering` false.
#[allow(clippy::too_many_arguments)]
pub(crate) fn find(
    source: &[u8],
    stride: i32,
    start_column: i32,
    grid: Grid,
    cancellation_token: &CancellationToken,
    points_per_cell: i32,
    minimum_response: f32,
    use_stabilization_ordering: bool,
) -> Result<Vec<Keypoint>> {
    Error::throw_if_negative_or_zero(i64::from(points_per_cell), "pointsPerCell")?;
    let columns = grid.across * grid.cell_width;
    let rows = grid.down * grid.cell_height;
    let left = start_column + grid.margin_x;
    let top = grid.margin_y;
    let step = columns + 2;
    let step_length = step.max(0) as usize;
    let length = (step * (rows + 2)).max(0) as usize;
    let mut gx = vec![0_i16; length];
    let mut gy = vec![0_i16; length];

    throw_if_cancellation_requested(cancellation_token)?;
    if step_length > 0 {
        let at = |index: i32| i32::from(source[index as usize]);
        gx.par_chunks_mut(step_length).zip(gy.par_chunks_mut(step_length)).enumerate().try_for_each(
            |(row, (gx_row, gy_row))| {
                throw_if_cancellation_requested(cancellation_token)?;
                let mut input = (top + row as i32 - 1) * stride + left - 1;
                for column in 0..step_length {
                    let tl = at(input - stride - 1);
                    let tr = at(input - stride + 1);
                    let bl = at(input + stride - 1);
                    let br = at(input + stride + 1);
                    gx_row[column] = (3 * (tr - tl + br - bl) + 10 * (at(input + 1) - at(input - 1))) as i16;
                    gy_row[column] = (3 * (bl - tl + br - tr) + 10 * (at(input + stride) - at(input - stride))) as i16;
                    input += 1;
                }

                Ok::<(), Error>(())
            },
        )?;
    }

    throw_if_cancellation_requested(cancellation_token)?;
    let cell_count = grid.across * grid.down;
    let cells: Vec<Vec<Keypoint>> = (0..cell_count.max(0))
        .into_par_iter()
        .map(|cell| {
            throw_if_cancellation_requested(cancellation_token)?;
            let x0 = (cell % grid.across) * grid.cell_width;
            let y0 = (cell / grid.across) * grid.cell_height;
            let mut bof_candidates: Vec<Keypoint> = Vec::new();
            let mut best: Vec<Keypoint> =
                if use_stabilization_ordering { Vec::new() } else { Vec::with_capacity(points_per_cell as usize) };
            let mut sorted = false;
            for y in y0..y0 + grid.cell_height {
                for x in x0..x0 + grid.cell_width {
                    let index = (y + 1) * step + x + 1;
                    let mut response = response(&gx, &gy, index as usize, step_length);
                    if response as f32 <= minimum_response {
                        continue;
                    }

                    response = response.min(i32::from(u16::MAX));
                    let candidate = Keypoint { x: grid.margin_x + x, y: grid.margin_y + y, response, cell };
                    if use_stabilization_ordering {
                        bof_candidates.push(candidate);
                        continue;
                    }

                    if (best.len() as i32) < points_per_cell {
                        best.push(candidate);
                        continue;
                    }

                    if !sorted {
                        // `OrderByDescending` is a stable sort.
                        best.sort_by(|first, second| second.response.cmp(&first.response));
                        sorted = true;
                    }

                    let last = points_per_cell as usize - 1;
                    if response <= best[last].response {
                        continue;
                    }

                    let mut slot = last;
                    while slot > 0 && best[slot - 1].response < response {
                        best[slot] = best[slot - 1];
                        slot -= 1;
                    }

                    best[slot] = candidate;
                }
            }

            Ok(if use_stabilization_ordering {
                stabilization_keypoint_order::select(&mut bof_candidates, points_per_cell)
            } else {
                best
            })
        })
        .collect::<Result<Vec<_>>>()?;

    Ok(cells.into_iter().flatten().collect())
}

fn response(gx: &[i16], gy: &[i16], index: usize, stride: usize) -> i32 {
    const CENTER: f32 = 0.3125;
    const SIDE: f32 = 0.09375;
    let smooth = |channel: &[i16], index: usize| -> f32 {
        CENTER * f32::from(channel[index]) + SIDE * (i32::from(channel[index - 1]) + i32::from(channel[index + 1])) as f32
    };
    let x = |index: usize| i32::from(gx[index]);
    let before = index - stride;
    let after = index + stride;
    let xx = CENTER * (x(index + 1) - x(index - 1)) as f32
        + SIDE * (x(before + 1) - x(before - 1) + x(after + 1) - x(after - 1)) as f32;
    let xy = smooth(gx, after) - smooth(gx, before);
    let yy = smooth(gy, after) - smooth(gy, before);
    if xx * yy - xy * xy <= 0.0 {
        return 0;
    }

    let middle = xx * 0.5 + yy * 0.5;
    let difference = xx * 0.5 - yy * 0.5;
    let distance = (difference * difference + xy * xy).sqrt();
    let strength = (middle - distance).abs().min((middle + distance).abs());
    (strength * 100.0) as i32
}
