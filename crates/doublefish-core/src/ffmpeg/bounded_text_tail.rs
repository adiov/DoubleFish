//! Port of src/DoubleFish.Core/FFmpeg/BoundedTextTail.cs.

use std::collections::VecDeque;

use super::{Error, Result};

/// `Environment.NewLine`.
pub(crate) const NEW_LINE: &str = if cfg!(windows) { "\r\n" } else { "\n" };

/// Keeps only the most recent lines of a text stream, up to a fixed number of characters. FFmpeg
/// can log for hours; the reason for a failure is always in the last few lines, so that is all
/// that is worth holding in memory.
///
/// Characters are counted as .NET counts them (UTF-16 code units), so the limits agree with the C#.
#[derive(Debug)]
pub(crate) struct BoundedTextTail {
    max_characters: usize,
    lines: VecDeque<(String, usize)>,
    stored_characters: usize,
}

impl BoundedTextTail {
    /// Creates an empty tail. `max_characters` is the upper limit of the text that is kept.
    pub(crate) fn new(max_characters: i32) -> Result<BoundedTextTail> {
        if max_characters < 1 {
            return Err(Error::argument_out_of_range(
                format!("maxCharacters ('{max_characters}') must be greater than or equal to '1'."),
                "maxCharacters",
            ));
        }

        Ok(BoundedTextTail { max_characters: max_characters as usize, lines: VecDeque::new(), stored_characters: 0 })
    }

    /// Adds one line (without its line break) and drops the oldest lines when the limit is
    /// exceeded. A single line longer than the limit is cut to its last `max_characters`
    /// characters.
    pub(crate) fn add_line(&mut self, line: &str) {
        let length = line.encode_utf16().count();
        let (kept, kept_length) = if length > self.max_characters {
            // Walk back from the end until `max_characters` UTF-16 units are covered. (.NET cuts
            // between the two halves of a surrogate pair; here the cut moves to the pair's end.)
            let mut units = 0;
            let mut start = line.len();
            for (index, character) in line.char_indices().rev() {
                if units + character.len_utf16() > self.max_characters {
                    break;
                }

                units += character.len_utf16();
                start = index;
            }

            (&line[start..], units)
        } else {
            (line, length)
        };

        self.lines.push_back((kept.to_string(), kept_length));
        self.stored_characters += kept_length;

        while self.stored_characters > self.max_characters && self.lines.len() > 1 {
            if let Some((_, dropped)) = self.lines.pop_front() {
                self.stored_characters -= dropped;
            }
        }
    }
}

/// The kept lines, oldest first, joined with line breaks (`ToString()` in the C#).
impl std::fmt::Display for BoundedTextTail {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut is_first = true;
        let mut wrote_anything = false;
        for (line, _) in &self.lines {
            // The C# appends the line break only when text was written before, so leading
            // empty lines do not produce one.
            if !is_first && wrote_anything {
                formatter.write_str(NEW_LINE)?;
            }

            formatter.write_str(line)?;
            wrote_anything |= !line.is_empty();
            is_first = false;
        }

        Ok(())
    }
}
