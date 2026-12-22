//! Single-line CPU overlay for diagnostics and the framing guide.

use doublefish_core::link::PixelBounds;
use doublefish_core::remap::float_rgba::FloatRgbaImageMut;

const PAPER: [f32; 4] = [0.018, 0.018, 0.018, 1.0];
const INK: [f32; 4] = [1.0; 4];

/// Draw relative to the whole picture. The writable view is just the portion
/// inside the render window, so neighbouring calls produce one continuous line.
pub(crate) fn draw(dst: &mut FloatRgbaImageMut<'_>, image: PixelBounds, region: PixelBounds, text: &str) {
    let width = i64::from(image.x2) - i64::from(image.x1);
    let height = i64::from(image.y2) - i64::from(image.y1);
    if text.is_empty() || width < 13 || height < 13 {
        return;
    }

    // Seven dots high, about 2.5% of the picture. Leave two dots of margin
    // and two of padding on either side, with one blank column between letters.
    let scale = ((height + 140) / 280).clamp(1, width / 13);
    let capacity = ((width / scale - 7) / 6).min(1024) as usize;
    let left = i64::from(image.x1) - i64::from(region.x1) + 2 * scale;
    let top = i64::from(region.y2) - i64::from(image.y2) + 2 * scale;
    let bottom = (top + 11 * scale).min(dst.height() as i64);
    if bottom <= 0 || top >= bottom {
        return;
    }

    let mut line: Vec<_> = text.chars().take(capacity + 1).map(glyph).collect();
    if line.len() > capacity {
        line.truncate(capacity);
        if capacity > 3 {
            line[capacity - 3..].fill(glyph('.'));
        } else {
            line.fill(glyph('!'));
        }
    }

    let right = (left + (6 * line.len() as i64 + 3) * scale).min(dst.width() as i64);
    let start = left.max(0);
    if right <= start {
        return;
    }
    for y in top.max(0)..bottom {
        let row = dst.row_mut(y as usize).as_chunks_mut::<4>().0;
        row[start as usize..right as usize].fill(PAPER);
        let dot_row = (y - top) / scale - 2;
        if !(0..7).contains(&dot_row) {
            continue;
        }
        for (index, letter) in line.iter().enumerate() {
            let origin = left + (2 + 6 * index as i64) * scale;
            for column in 0..5 {
                if letter[dot_row as usize] & (16 >> column) == 0 {
                    continue;
                }
                let x = origin + column * scale;
                let end = (x + scale).min(right);
                if end > x.max(start) {
                    row[x.max(start) as usize..end as usize].fill(INK);
                }
            }
        }
    }
}

// Five-bit rows, top down. The high bit of each row is the leftmost dot.
// Printable ASCII plus the degree mark used by layout names.
#[rustfmt::skip]
fn glyph(c: char) -> [u8; 7] {
    match c {
        ' ' | '\n' | '\r' | '\t' => [0; 7],
        '!' => [4, 4, 4, 4, 4, 0, 4],
        '"' => [10, 10, 10, 0, 0, 0, 0],
        '#' => [10, 10, 31, 10, 31, 10, 10],
        '$' => [4, 15, 20, 14, 5, 30, 4],
        '%' => [25, 26, 2, 4, 8, 11, 19],
        '&' => [12, 18, 18, 12, 21, 18, 13],
        '\'' | '’' => [4, 4, 8, 0, 0, 0, 0],
        '(' => [2, 4, 8, 8, 8, 4, 2],
        ')' => [8, 4, 2, 2, 2, 4, 8],
        '*' => [0, 4, 21, 14, 21, 4, 0],
        '+' => [0, 4, 4, 31, 4, 4, 0],
        ',' => [0, 0, 0, 0, 0, 4, 8],
        '-' | '–' | '—' => [0, 0, 0, 31, 0, 0, 0],
        '.' => [0, 0, 0, 0, 0, 0, 4],
        '/' => [1, 1, 2, 4, 8, 16, 16],
        '0' => [14, 17, 19, 21, 25, 17, 14],
        '1' => [4, 12, 4, 4, 4, 4, 14],
        '2' => [14, 17, 1, 2, 4, 8, 31],
        '3' => [30, 1, 1, 14, 1, 1, 30],
        '4' => [2, 6, 10, 18, 31, 2, 2],
        '5' => [31, 16, 16, 30, 1, 17, 14],
        '6' => [6, 8, 16, 30, 17, 17, 14],
        '7' => [31, 1, 2, 4, 8, 8, 8],
        '8' => [14, 17, 17, 14, 17, 17, 14],
        '9' => [14, 17, 17, 15, 1, 2, 12],
        ':' => [0, 0, 4, 0, 0, 4, 0],
        ';' => [0, 0, 4, 0, 0, 4, 8],
        '<' => [0, 2, 4, 8, 4, 2, 0],
        '=' => [0, 0, 31, 0, 31, 0, 0],
        '>' => [0, 8, 4, 2, 4, 8, 0],
        '@' => [14, 17, 23, 21, 23, 16, 14],
        'A' => [14, 17, 17, 31, 17, 17, 17],
        'B' => [30, 17, 17, 30, 17, 17, 30],
        'C' => [14, 17, 16, 16, 16, 17, 14],
        'D' => [28, 18, 17, 17, 17, 18, 28],
        'E' => [31, 16, 16, 30, 16, 16, 31],
        'F' => [31, 16, 16, 30, 16, 16, 16],
        'G' => [14, 17, 16, 23, 17, 17, 15],
        'H' => [17, 17, 17, 31, 17, 17, 17],
        'I' => [14, 4, 4, 4, 4, 4, 14],
        'J' => [7, 2, 2, 2, 2, 18, 12],
        'K' => [17, 18, 20, 24, 20, 18, 17],
        'L' => [16, 16, 16, 16, 16, 16, 31],
        'M' => [17, 27, 21, 21, 17, 17, 17],
        'N' => [17, 25, 25, 21, 19, 19, 17],
        'O' => [14, 17, 17, 17, 17, 17, 14],
        'P' => [30, 17, 17, 30, 16, 16, 16],
        'Q' => [14, 17, 17, 17, 21, 18, 13],
        'R' => [30, 17, 17, 30, 20, 18, 17],
        'S' => [15, 16, 16, 14, 1, 1, 30],
        'T' => [31, 4, 4, 4, 4, 4, 4],
        'U' => [17, 17, 17, 17, 17, 17, 14],
        'V' => [17, 17, 17, 17, 10, 10, 4],
        'W' => [17, 17, 17, 21, 21, 27, 17],
        'X' => [17, 17, 10, 4, 10, 17, 17],
        'Y' => [17, 17, 10, 4, 4, 4, 4],
        'Z' => [31, 1, 2, 4, 8, 16, 31],
        '[' => [14, 8, 8, 8, 8, 8, 14],
        '\\' => [16, 16, 8, 4, 2, 1, 1],
        ']' => [14, 2, 2, 2, 2, 2, 14],
        '^' => [4, 10, 17, 0, 0, 0, 0],
        '_' => [0, 0, 0, 0, 0, 0, 31],
        '\u{60}' => [8, 4, 0, 0, 0, 0, 0],
        'a' => [0, 0, 14, 1, 15, 17, 15],
        'b' => [16, 16, 30, 17, 17, 17, 30],
        'c' => [0, 0, 14, 17, 16, 17, 14],
        'd' => [1, 1, 15, 17, 17, 17, 15],
        'e' => [0, 0, 14, 17, 31, 16, 14],
        'f' => [6, 9, 8, 28, 8, 8, 8],
        'g' => [0, 15, 17, 17, 15, 1, 14],
        'h' => [16, 16, 30, 17, 17, 17, 17],
        'i' => [4, 0, 12, 4, 4, 4, 14],
        'j' => [2, 0, 6, 2, 2, 18, 12],
        'k' => [16, 16, 18, 20, 24, 20, 18],
        'l' => [12, 4, 4, 4, 4, 4, 14],
        'm' => [0, 0, 26, 21, 21, 21, 21],
        'n' => [0, 0, 30, 17, 17, 17, 17],
        'o' => [0, 0, 14, 17, 17, 17, 14],
        'p' => [0, 30, 17, 17, 30, 16, 16],
        'q' => [0, 15, 17, 17, 15, 1, 1],
        'r' => [0, 0, 22, 25, 16, 16, 16],
        's' => [0, 0, 15, 16, 14, 1, 30],
        't' => [8, 8, 28, 8, 8, 9, 6],
        'u' => [0, 0, 17, 17, 17, 17, 15],
        'v' => [0, 0, 17, 17, 17, 10, 4],
        'w' => [0, 0, 17, 17, 21, 21, 10],
        'x' => [0, 0, 17, 10, 4, 10, 17],
        'y' => [0, 17, 17, 17, 15, 1, 14],
        'z' => [0, 0, 31, 2, 4, 8, 31],
        '{' => [3, 4, 4, 8, 4, 4, 3],
        '|' => [4; 7],
        '}' => [24, 4, 4, 2, 4, 4, 24],
        '~' => [0, 0, 9, 22, 0, 0, 0],
        '°' => [4, 10, 4, 0, 0, 0, 0],
        _ => [14, 17, 1, 2, 4, 0, 4], // '?' and unsupported characters
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn printable_ascii_has_distinct_five_bit_patterns() {
        let mut seen = std::collections::HashSet::new();
        for c in ' '..='~' {
            let rows = glyph(c);
            assert!(rows.iter().all(|&row| row < 32));
            assert!(seen.insert(rows), "duplicate glyph {c}");
        }
        assert_eq!(glyph('雪'), glyph('?'));
    }

    fn render(image: PixelBounds, region: PixelBounds, text: &str) -> Vec<[f32; 4]> {
        let width = (region.x2 - region.x1) as usize;
        let height = (region.y2 - region.y1) as usize;
        let mut pixels = vec![[-2.0; 4]; width * height];
        let mut dst = FloatRgbaImageMut::from_slice(pixels.as_flattened_mut(), width, height).unwrap();
        draw(&mut dst, image, region, text);
        pixels
    }

    #[test]
    fn render_window_uses_the_same_scaled_dots_as_the_whole_frame() {
        let frame = PixelBounds {
            x1: 40,
            y1: -10,
            x2: 440,
            y2: 550,
        };
        let clip = PixelBounds {
            x1: 51,
            y1: 518,
            x2: 123,
            y2: 541,
        };
        let full = render(frame, frame, "DoubleFish");
        let tile = render(frame, clip, "DoubleFish");
        for (i, row) in tile.chunks_exact(72).enumerate() {
            let start = 400 * (9 + i) + 11;
            assert_eq!(row, &full[start..start + 72]);
        }
        assert!(tile.contains(&PAPER) && tile.contains(&INK));
        assert_eq!(full[0], [-2.0; 4]);
        assert_eq!(full[4 * 400 + 4], PAPER);
        assert_eq!(full[8 * 400 + 8], INK);
        assert_eq!(full[9 * 400 + 9], INK);
        assert_eq!(full[26 * 400 + 8], [-2.0; 4]);
    }

    #[test]
    fn long_lines_end_with_an_ellipsis_and_never_wrap() {
        let frame = PixelBounds {
            x1: 0,
            y1: 0,
            x2: 43,
            y2: 240,
        };
        let pixels = render(frame, frame, "ABCabcdef");
        assert_eq!(pixels, render(frame, frame, "ABC..."));
        assert!(pixels[13 * 43..].iter().all(|p| p == &[-2.0; 4]));
    }
}
