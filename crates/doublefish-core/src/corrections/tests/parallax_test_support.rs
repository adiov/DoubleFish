//! What the tests of the parallax file group share. Not a port of one C# file: `design_52mm` is
//! `RemapTestSupport.Design52mm`, `sample` the private `Sample` of `ParallaxSearchTests.cs`,
//! `next_single` is `System.Random.NextSingle`, and `oracle` finds the reference files the C#
//! engine wrote for the parallax comparisons.

use crate::api::{FactoryLensModel, ViewerEye};
use crate::calibration::factory_lens_defaults;
use crate::corrections::parallax_reprojection::ParallaxPair;
use crate::lenses::dotnet_random::DotNetRandom;
use crate::projection::view_direction::ViewDirection;

/// The RF 5.2mm design (190 degrees) on an 8192 x 4320 frame.
pub(crate) fn design_52mm() -> FactoryLensModel {
    factory_lens_defaults::create_model(factory_lens_defaults::rf_52mm_dual_fisheye(), 8192, 4320, None, None).unwrap()
}

/// `Random.NextSingle()` of a seeded generator: the next double as a float, drawn again when the
/// conversion rounds it up to one. (Checked against .NET 10 by `oracle_tests`.)
pub(crate) fn next_single(random: &mut DotNetRandom) -> f32 {
    loop {
        let value = random.next_double() as f32;
        if value < 1.0 {
            return value;
        }
    }
}

/// The two source pixels that show a point of the scene, given from the middle of the rig.
pub(crate) fn sample(model: &FactoryLensModel, world: ViewDirection, rank: i32) -> ParallaxPair {
    let half_baseline = model.baseline_millimetres / 2000.0;
    let left = ViewDirection { right: world.right + half_baseline, ..world };
    let right = ViewDirection { right: world.right - half_baseline, ..world };
    ParallaxPair::new(
        model.project_to_source(ViewerEye::Left, left.longitude_degrees(), left.latitude_degrees()),
        model.project_to_source(ViewerEye::Right, right.longitude_degrees(), right.latitude_degrees()),
        rank,
    )
}

/// The reference files of the C# engine.
pub(crate) mod oracle {
    use std::path::{Path, PathBuf};

    use crate::api::{CalibrationSource, DistortionCoefficients, FactoryEyeModel, FactoryLensModel, MediaInfo};
    use crate::calibration::clip_calibration;
    use crate::CancellationToken;

    /// The folder with the reference files when it holds `file_name`, or `None` (after printing a
    /// note) when the oracle has not been run on this machine.
    pub(crate) fn folder(test_name: &str, file_name: &str) -> Option<PathBuf> {
        let folder = crate::support::test_support::reference_dir().map(|root| root.join("corrections/parallax/data"));
        match folder {
            Some(folder) if folder.join(file_name).is_file() => Some(folder),
            _ => {
                println!("{test_name} skipped: missing parallax reference {file_name}.");
                None
            }
        }
    }

    pub(crate) fn read(folder: &Path, name: &str) -> Vec<u8> {
        std::fs::read(folder.join(name)).expect("read parallax reference")
    }

    pub(crate) fn read_f32(folder: &Path, name: &str) -> Vec<f32> {
        read(folder, name).chunks_exact(4).map(|bytes| f32::from_le_bytes(bytes.try_into().unwrap())).collect()
    }

    pub(crate) fn read_f64(folder: &Path, name: &str) -> Vec<f64> {
        read_f64_file(&folder.join(name))
    }

    pub(crate) fn read_f64_file(path: &Path) -> Vec<f64> {
        let bytes = std::fs::read(path).expect("read floating-point reference");
        assert_eq!(bytes.len() % 8, 0, "truncated floating-point reference");
        bytes.chunks_exact(8).map(|word| f64::from_le_bytes(word.try_into().unwrap())).collect()
    }

    /// Counts the values compared and remembers the largest difference, for the note a test prints.
    #[derive(Default)]
    pub(crate) struct Comparison {
        pub(crate) values: usize,
        pub(crate) different: usize,
        pub(crate) largest: f64,
        first: Option<String>,
    }

    impl Comparison {
        /// Compares bit for bit (two values that are not numbers count as equal).
        pub(crate) fn f64s(&mut self, name: &str, expected: &[f64], actual: &[f64]) {
            assert_eq!(expected.len(), actual.len(), "{name}: length");
            for (index, (expected, actual)) in expected.iter().zip(actual).enumerate() {
                self.values += 1;
                if expected.to_bits() != actual.to_bits() && !(expected.is_nan() && actual.is_nan()) {
                    self.different += 1;
                    self.largest = self.largest.max((expected - actual).abs());
                    self.first.get_or_insert_with(|| {
                        format!("{name}: value {index} is {actual:?} in the port and {expected:?} in the C#")
                    });
                }
            }
        }

        pub(crate) fn f32s(&mut self, name: &str, expected: &[f32], actual: &[f32]) {
            assert_eq!(expected.len(), actual.len(), "{name}: length");
            for (index, (expected, actual)) in expected.iter().zip(actual).enumerate() {
                self.values += 1;
                if expected.to_bits() != actual.to_bits() && !(expected.is_nan() && actual.is_nan()) {
                    self.different += 1;
                    self.largest = self.largest.max(f64::from((expected - actual).abs()));
                    self.first.get_or_insert_with(|| {
                        format!("{name}: value {index} is {actual:?} in the port and {expected:?} in the C#")
                    });
                }
            }
        }

        pub(crate) fn bytes(&mut self, name: &str, expected: &[u8], actual: &[u8]) {
            assert_eq!(expected.len(), actual.len(), "{name}: length");
            for (index, (expected, actual)) in expected.iter().zip(actual).enumerate() {
                self.values += 1;
                if expected != actual {
                    self.different += 1;
                    self.largest = self.largest.max(f64::from(expected.abs_diff(*actual)));
                    self.first
                        .get_or_insert_with(|| format!("{name}: byte {index} is {actual} in the port and {expected} in the C#"));
                }
            }
        }

        /// Prints the count and fails when a value differed.
        #[track_caller]
        pub(crate) fn finish(self, test_name: &str) {
            println!(
                "{test_name}: {} values compared with the C#, {} different, largest difference {:e}",
                self.values, self.different, self.largest
            );
            if let Some(first) = self.first {
                panic!("{first} ({} of {} values differ)", self.different, self.values);
            }
        }
    }

    /// The eight numbers the oracle writes for an eye.
    pub(crate) fn eye(eye: &FactoryEyeModel) -> [f64; 8] {
        [
            eye.center_x_pixels,
            eye.center_y_pixels,
            eye.radius_90_pixels,
            eye.magnify_horizontal,
            eye.magnify_vertical,
            eye.yaw_degrees,
            eye.pitch_degrees,
            eye.roll_degrees,
        ]
    }

    fn eye_from(numbers: &[f64]) -> FactoryEyeModel {
        FactoryEyeModel::new(numbers[0], numbers[1], numbers[2], numbers[3], numbers[4], numbers[5], numbers[6], numbers[7])
    }

    /// The numbers the oracle writes for a lens model (`Model` in its Program.cs).
    pub(crate) fn model(model: &FactoryLensModel) -> Vec<f64> {
        let centre = |centre: Option<(i32, i32)>| match centre {
            Some((x, y)) => [f64::from(x), f64::from(y)],
            None => [f64::NAN, f64::NAN],
        };
        let mut numbers = vec![f64::from(model.frame_width_pixels), f64::from(model.frame_height_pixels), model.fov_degrees];
        numbers.extend_from_slice(model.distortion_percent_coefficients.as_slice());
        numbers.extend_from_slice(&eye(&model.left_eye));
        numbers.extend_from_slice(&eye(&model.right_eye));
        numbers.push(f64::from(u8::from(model.left_eye_is_right_half_of_frame)));
        numbers.push(model.sensor_width_millimetres);
        numbers.push(model.sensor_height_millimetres);
        numbers.extend_from_slice(&centre(model.left_design_centre_nanometres));
        numbers.extend_from_slice(&centre(model.right_design_centre_nanometres));
        numbers.push(f64::from(model.left_calibration_shift_nanometres.0));
        numbers.push(f64::from(model.left_calibration_shift_nanometres.1));
        numbers.push(f64::from(model.right_calibration_shift_nanometres.0));
        numbers.push(f64::from(model.right_calibration_shift_nanometres.1));
        numbers.push(model.baseline_millimetres);
        numbers.push(f64::from(model.source as i32));
        numbers.push(f64::from(u8::from(model.is_eos_r5c)));
        numbers
    }

    /// The lens model the oracle wrote. `lens_name` is not in the file.
    pub(crate) fn model_from(numbers: &[f64], lens_name: &str) -> FactoryLensModel {
        let centre = |x: f64, y: f64| if x.is_nan() { None } else { Some((x as i32, y as i32)) };
        let source = [
            CalibrationSource::None,
            CalibrationSource::LensDefault,
            CalibrationSource::ClipMetadata,
        ]
        .into_iter()
        .find(|source| f64::from(*source as i32) == numbers[37])
        .expect("a known calibration source");
        FactoryLensModel {
            lens_name: lens_name.to_owned(),
            frame_width_pixels: numbers[0] as i32,
            frame_height_pixels: numbers[1] as i32,
            fov_degrees: numbers[2],
            distortion_percent_coefficients: DistortionCoefficients::new(&numbers[3..9]).unwrap(),
            left_eye: eye_from(&numbers[9..17]),
            right_eye: eye_from(&numbers[17..25]),
            left_eye_is_right_half_of_frame: numbers[25] != 0.0,
            sensor_width_millimetres: numbers[26],
            sensor_height_millimetres: numbers[27],
            left_design_centre_nanometres: centre(numbers[28], numbers[29]),
            right_design_centre_nanometres: centre(numbers[30], numbers[31]),
            left_calibration_shift_nanometres: (numbers[32] as i32, numbers[33] as i32),
            right_calibration_shift_nanometres: (numbers[34] as i32, numbers[35] as i32),
            baseline_millimetres: numbers[36],
            source,
            is_eos_r5c: numbers[38] != 0.0,
            ..FactoryLensModel::default()
        }
    }

    /// The recorded picture the oracle decoded: its luma plane, size and lens model.
    pub(crate) fn still(test_name: &str) -> Option<(PathBuf, Vec<f32>, i32, i32, FactoryLensModel)> {
        let picture = crate::support::test_support::file_text("DOUBLEFISH_TEST_PARALLAX_STILL");
        let folder = folder(test_name, "still_luma.bin")?;
        let size = String::from_utf8(read(&folder, "still.txt")).unwrap();
        let mut size = size.split_whitespace().map(|number| number.parse::<i32>().unwrap());
        let (width, height) = (size.next().unwrap(), size.next().unwrap());
        let luma = read_f32(&folder, "still_luma.bin");
        assert_eq!((width * height) as usize, luma.len());

        // The lens model comes from the picture itself, as in the oracle; it must be the same model.
        let expected_model = read_f64(&folder, "still_model.bin");
        let lens = if let Some(path) = picture {
            let info = MediaInfo { path: path.clone(), is_still_image: true, width, height, ..MediaInfo::default() };
            let calibration = clip_calibration::read(&path, &info, &CancellationToken::none()).unwrap();
            let lens = calibration.model.expect("the picture carries its lens data");
            let mut comparison = Comparison::default();
            comparison.f64s("model", &expected_model, &model(&lens));
            comparison.finish(&format!("{test_name} (lens model read from the picture)"));
            lens
        } else {
            model_from(&expected_model, "RF5.2mm F2.8 L DUAL FISHEYE")
        };
        Some((folder, luma, width, height, lens))
    }
}
