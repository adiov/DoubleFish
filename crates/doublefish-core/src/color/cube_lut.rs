//! Port of src/DoubleFish.Core/Color/CubeLut.cs.

use super::matrix3x3::Vector3;
use super::{Error, Result};
use crate::support::{dotnet_math, dotnet_text};

/// A 3D colour lookup table as stored in a .cube file: a cube of `size` x `size` x `size` grid
/// points. Grid index i along an axis stands for the input value i / (size - 1) * domain_max on
/// that axis; each grid point holds the output R, G, B for that input.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct CubeLut {
    size: i32,
    title: Option<String>,
    domain_max: Vector3,
    values: Vec<f64>,
}

impl CubeLut {
    /// Smallest grid a 3D LUT can have (just the eight corners).
    pub(crate) const MIN_SIZE: i32 = 2;

    /// Largest grid FFmpeg's lut3d filter accepts (checked against FFmpeg 7.1.1: 256 is read, 257 is refused).
    pub(crate) const MAX_SIZE: i32 = 256;

    /// Creates a table with every output set to zero.
    ///
    /// `size`: grid points per axis, [`CubeLut::MIN_SIZE`] to [`CubeLut::MAX_SIZE`].
    /// `title`: optional text for the file's TITLE line (the C# default is null).
    ///
    /// # Errors
    /// [`Error::ArgumentOutOfRange`] for a size outside that range.
    pub(crate) fn new(size: i32, title: Option<&str>) -> Result<CubeLut> {
        if !(CubeLut::MIN_SIZE..=CubeLut::MAX_SIZE).contains(&size) {
            return Err(argument_out_of_range_with_value(
                "size",
                &size,
                &format!(
                    "A 3D LUT needs between {} and {} grid points per axis.",
                    CubeLut::MIN_SIZE,
                    CubeLut::MAX_SIZE
                ),
            ));
        }

        let grid_points = size as usize;
        Ok(CubeLut {
            size,
            title: title.map(str::to_string),
            domain_max: Vector3::new(1.0, 1.0, 1.0),
            values: vec![0.0; grid_points * grid_points * grid_points * 3],
        })
    }

    /// Grid points per axis (the number after LUT_3D_SIZE).
    pub(crate) fn size(&self) -> i32 {
        self.size
    }

    /// Text of the TITLE line; `None` when the file has none.
    pub(crate) fn title(&self) -> Option<&str> {
        self.title.as_deref()
    }

    pub(crate) fn set_title(&mut self, title: Option<&str>) {
        self.title = title.map(str::to_string);
    }

    /// The input value that the last grid point on each axis stands for (the DOMAIN_MAX line).
    /// (1, 1, 1) unless the file says otherwise. The first grid point always stands for 0.
    pub(crate) fn domain_max(&self) -> Vector3 {
        self.domain_max
    }

    pub(crate) fn set_domain_max(&mut self, domain_max: Vector3) {
        self.domain_max = domain_max;
    }

    /// Number of grid points in the whole cube: size cubed. A .cube file has exactly this many data rows.
    pub(crate) fn entry_count(&self) -> i32 {
        self.size * self.size * self.size
    }

    /// Every row's R, G, B in file order, as parsed: what [`CubeLut::sample_tetrahedral`] reads.
    pub(crate) fn values(&self) -> &[f64] {
        &self.values
    }

    /// Reads the output colour stored at a grid point (`GetEntry(int, int, int)`); each index is
    /// the grid index along the red, green or blue input axis, 0 to size - 1.
    ///
    /// # Errors
    /// [`Error::ArgumentOutOfRange`] for an index outside the grid.
    pub(crate) fn get_entry(&self, red_index: i32, green_index: i32, blue_index: i32) -> Result<Vector3> {
        Ok(self.get_entry_at(self.to_file_order_index(red_index, green_index, blue_index)?))
    }

    /// Stores the output colour for a grid point (`SetEntry(int, int, int, Vector3)`).
    ///
    /// # Errors
    /// [`Error::ArgumentOutOfRange`] for an index outside the grid.
    pub(crate) fn set_entry(&mut self, red_index: i32, green_index: i32, blue_index: i32, output: Vector3) -> Result<()> {
        let file_order_index = self.to_file_order_index(red_index, green_index, blue_index)?;
        self.set_entry_at(file_order_index, output);
        Ok(())
    }

    /// Reads an entry by its row number in the .cube file (`GetEntry(int)`: 0-based, counting data
    /// rows only). See [`CubeLut::to_file_order_index`] for the order.
    ///
    /// # Panics
    /// For a row number outside the table (`IndexOutOfRangeException` in the C#).
    pub(crate) fn get_entry_at(&self, file_order_index: i32) -> Vector3 {
        let offset = row_offset(file_order_index);
        Vector3::new(self.values[offset], self.values[offset + 1], self.values[offset + 2])
    }

    /// Stores an entry by its row number in the .cube file (`SetEntry(int, Vector3)`: 0-based,
    /// counting data rows only).
    ///
    /// # Panics
    /// For a row number outside the table (`IndexOutOfRangeException` in the C#).
    pub(crate) fn set_entry_at(&mut self, file_order_index: i32, output: Vector3) {
        let offset = row_offset(file_order_index);
        self.values[offset] = output.x;
        self.values[offset + 1] = output.y;
        self.values[offset + 2] = output.z;
    }

    /// Samples the table using tetrahedral interpolation, clipping input to its domain.
    pub(crate) fn sample_tetrahedral(&self, input: Vector3) -> Vector3 {
        let last = self.size - 1;
        let red = dotnet_math::clamp(input.x / self.domain_max.x, 0.0, 1.0) * f64::from(last);
        let green = dotnet_math::clamp(input.y / self.domain_max.y, 0.0, 1.0) * f64::from(last);
        let blue = dotnet_math::clamp(input.z / self.domain_max.z, 0.0, 1.0) * f64::from(last);
        let red_index = (red as i32).min(last - 1);
        let green_index = (green as i32).min(last - 1);
        let blue_index = (blue as i32).min(last - 1);
        let corner = (blue_index * self.size + green_index) * self.size + red_index;

        // (weight, stride), sorted so that the largest weight comes first.
        let mut first = (red - f64::from(red_index), 1);
        let mut middle = (green - f64::from(green_index), self.size);
        let mut last_axis = (blue - f64::from(blue_index), self.size * self.size);
        if first.0 < middle.0 {
            std::mem::swap(&mut first, &mut middle);
        }
        if middle.0 < last_axis.0 {
            std::mem::swap(&mut middle, &mut last_axis);
        }
        if first.0 < middle.0 {
            std::mem::swap(&mut first, &mut middle);
        }

        let a = self.get_entry_at(corner);
        let b = self.get_entry_at(corner + first.1);
        let c = self.get_entry_at(corner + first.1 + middle.1);
        let d = self.get_entry_at(corner + first.1 + middle.1 + last_axis.1);
        let wa = 1.0 - first.0;
        let wb = first.0 - middle.0;
        let wc = middle.0 - last_axis.0;
        Vector3::new(
            a.x * wa + b.x * wb + c.x * wc + d.x * last_axis.0,
            a.y * wa + b.y * wb + c.y * wc + d.y * last_axis.0,
            a.z * wa + b.z * wb + c.z * wc + d.z * last_axis.0,
        )
    }

    /// The first steps of [`CubeLut::sample_tetrahedral`], which depend on one sample alone, for
    /// every 16-bit sample of a frame with one sample per pixel: per channel (red, green, blue) and
    /// code, the grid cell and the weight within it. `None` when a weight is not a number from 0 to
    /// 1 (a DOMAIN_MAX that is zero, negative or not a number).
    // GPU seam: doublefish-gpu (`CubeLutStage` reads these two tables; the C# kernel ApplyCube.cu
    // computes the same values per pixel in double precision).
    #[cfg(feature = "gpu")]
    pub(crate) fn device_axis(&self) -> Option<(Vec<u32>, Vec<f64>)> {
        const CODES: usize = 1 << 16;
        let last = self.size - 1;
        // The input scale exactly as the processor stage computes it for one sample per pixel.
        let scale = 1.0 / (f64::from(1) * f64::from(u16::MAX));
        let mut cells = Vec::with_capacity(3 * CODES);
        let mut weights = Vec::with_capacity(3 * CODES);
        for maximum in [self.domain_max.x, self.domain_max.y, self.domain_max.z] {
            for code in 0..CODES {
                let value = dotnet_math::clamp(code as f64 * scale / maximum, 0.0, 1.0) * f64::from(last);
                let index = (value as i32).min(last - 1);
                let weight = value - f64::from(index);
                if index < 0 || !(0.0..=1.0).contains(&weight) {
                    return None;
                }

                cells.push(index as u32);
                weights.push(weight);
            }
        }

        Some((cells, weights))
    }

    /// The .cube row order: red changes fastest, then green, and blue changes slowest. (Row 0 is
    /// black input, row 1 is the first step of red.)
    ///
    /// # Errors
    /// [`Error::ArgumentOutOfRange`] for an index outside the grid.
    pub(crate) fn to_file_order_index(&self, red_index: i32, green_index: i32, blue_index: i32) -> Result<i32> {
        self.throw_if_outside_grid(red_index, "redIndex")?;
        self.throw_if_outside_grid(green_index, "greenIndex")?;
        self.throw_if_outside_grid(blue_index, "blueIndex")?;
        Ok((blue_index * self.size + green_index) * self.size + red_index)
    }

    fn throw_if_outside_grid(&self, index: i32, parameter_name: &str) -> Result<()> {
        if index < 0 || index >= self.size {
            return Err(argument_out_of_range_with_value(
                parameter_name,
                &index,
                &format!("Grid indices run from 0 to {}.", self.size - 1),
            ));
        }

        Ok(())
    }
}

/// Offset of a row in the value array; a negative row number is outside the table like a too large one.
fn row_offset(file_order_index: i32) -> usize {
    usize::try_from(file_order_index).expect("Index was outside the bounds of the array.") * 3
}

// ---- .NET argument checks shared by the LUT files (CubeLut*, LutCache, LutProvider, the generators) ----

/// `new ArgumentOutOfRangeException(paramName, actualValue, message)`, with the text .NET gives
/// `Message`: the message, the parameter and, on a new line, the value.
pub(crate) fn argument_out_of_range_with_value(
    parameter_name: &str,
    actual_value: &dyn std::fmt::Display,
    message: &str,
) -> Error {
    let new_line = if cfg!(windows) { "\r\n" } else { "\n" };
    Error::ArgumentOutOfRange(format!(
        "{message} (Parameter '{parameter_name}'){new_line}Actual value was {actual_value}."
    ))
}

/// `ArgumentException.ThrowIfNullOrWhiteSpace(value)` for a value that is not null.
pub(crate) fn throw_if_null_or_white_space(value: &str, parameter_name: &str) -> Result<()> {
    // .NET 10 gives an empty string the same message as a blank one.
    if dotnet_text::is_null_or_white_space(Some(value)) {
        return Err(Error::Argument(format!(
            "The value cannot be an empty string or composed entirely of whitespace. (Parameter '{parameter_name}')"
        )));
    }

    Ok(())
}
