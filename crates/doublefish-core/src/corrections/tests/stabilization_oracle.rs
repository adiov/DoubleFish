//! Not a port of a C# test file: where the comparisons with the C# engine find their reference
//! data. The reference files come from the C# engine.

use std::path::{Path, PathBuf};

/// A file the oracle wrote, or `None` (after a note) when it is not on this machine.
pub(crate) fn data_file(test_name: &str, file_name: &str) -> Option<PathBuf> {
    let path = crate::support::test_support::reference_dir()?.join("corrections/stabilization/data").join(file_name);
    if path.is_file() {
        Some(path)
    } else {
        println!("{test_name} skipped: missing stabilization reference {file_name}.");
        None
    }
}

/// Reads a file of little-endian 64-bit words.
pub(crate) fn read_u64_words(path: &Path) -> Vec<u64> {
    let bytes = std::fs::read(path).expect("the oracle file can be read");
    assert_eq!(0, bytes.len() % 8, "truncated 64-bit reference");
    bytes.chunks_exact(8).map(|word| u64::from_le_bytes(word.try_into().expect("eight bytes"))).collect()
}

/// A reader over the 64-bit words of an oracle file.
pub(crate) struct Words {
    words: Vec<u64>,
    position: usize,
}

impl Words {
    pub(crate) fn open(path: &Path) -> Words {
        Words { words: read_u64_words(path), position: 0 }
    }

    pub(crate) fn next(&mut self) -> u64 {
        let word = self.words[self.position];
        self.position += 1;
        word
    }

    pub(crate) fn next_i32(&mut self) -> i32 {
        self.next() as i64 as i32
    }

    pub(crate) fn next_f64(&mut self) -> f64 {
        f64::from_bits(self.next())
    }

    pub(crate) fn is_at_end(&self) -> bool {
        self.position == self.words.len()
    }

    pub(crate) fn position(&self) -> usize {
        self.position
    }
}

/// Reads the reference words of an oracle file and counts what was compared with them.
pub(crate) struct Comparison {
    pub(crate) words: Words,
    pub(crate) values: usize,
    pub(crate) differences: usize,
    pub(crate) largest_difference: f64,
}

impl Comparison {
    pub(crate) fn open(path: &Path) -> Comparison {
        Comparison { words: Words::open(path), values: 0, differences: 0, largest_difference: 0.0 }
    }

    fn differs(&mut self, difference: f64, what: &str, actual: &dyn std::fmt::Debug, expected: &dyn std::fmt::Debug) {
        self.differences += 1;
        // Not `difference > largest`: a not-a-number on one side only must show up as well.
        if !(difference <= self.largest_difference) {
            self.largest_difference = difference;
        }

        if self.differences <= 25 {
            println!("{what}: here {actual:?}, C# {expected:?} (word {})", self.words.position() - 1);
        }
    }

    /// An integer of the reference. Counts and indices must agree, or the rest cannot be read.
    #[track_caller]
    pub(crate) fn integer(&mut self, actual: i64, what: &str) {
        let expected = self.words.next() as i64;
        self.values += 1;
        assert_eq!(expected, actual, "{what} (word {})", self.words.position() - 1);
    }

    /// A double of the reference, compared by its bits.
    pub(crate) fn number(&mut self, actual: f64, what: &str) {
        let expected = self.words.next_f64();
        self.values += 1;
        if expected.to_bits() != actual.to_bits() {
            self.differs((expected - actual).abs(), what, &actual, &expected);
        }
    }

    /// A single of the reference, compared by its bits.
    pub(crate) fn single(&mut self, actual: f32, what: &str) {
        let expected = f32::from_bits(self.words.next() as u32);
        self.values += 1;
        if expected.to_bits() != actual.to_bits() {
            self.differs(f64::from((expected - actual).abs()), what, &actual, &expected);
        }
    }

    pub(crate) fn angles(&mut self, actual: crate::corrections::image_motion_fit::Angles, what: &str) {
        self.number(actual.pan, what);
        self.number(actual.tilt, what);
        self.number(actual.roll, what);
    }

    /// Fails when a value differed or the reference has values left; prints the totals otherwise.
    #[track_caller]
    pub(crate) fn finish(&self, label: &str) {
        assert!(self.words.is_at_end(), "{label}: the reference has more values");
        println!(
            "{label}: {} values compared with the C# engine, {} differ, largest difference {:e}",
            self.values, self.differences, self.largest_difference
        );
        assert_eq!(0, self.differences, "{label}: largest difference {:e}", self.largest_difference);
    }
}

/// The hash both sides build their synthetic inputs from.
pub(crate) fn hash(x: u32, y: u32) -> u32 {
    let mut h = x.wrapping_mul(374761393).wrapping_add(y.wrapping_mul(668265263));
    h = (h ^ (h >> 13)).wrapping_mul(1274126177);
    h ^ (h >> 16)
}
