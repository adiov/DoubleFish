//! Read the version from the external executable the engine actually selected.

use std::io::{BufRead, BufReader, Read};
use std::sync::mpsc;
use std::time::Duration;

use doublefish_core::ffmpeg::ffmpeg_process;

pub(super) fn detect(path: &str) -> Option<String> {
    // The engine hides the console and reaps the entire process tree on drop,
    // including package-manager launchers. Never wait indefinitely for a banner.
    let mut child = ffmpeg_process::start(path, &["-version".into()], false).ok()?;
    let output = child.take_standard_output()?;
    let (send, receive) = mpsc::channel();
    std::thread::Builder::new()
        .name("doublefish-ffmpeg-banner".into())
        .spawn(move || {
            let mut line = String::new();
            if BufReader::new(output.take(512)).read_line(&mut line).is_ok() {
                let _ = send.send(line);
            }
        })
        .ok()?;
    let banner = receive.recv_timeout(Duration::from_secs(3)).ok()?;
    parse(&banner)
}

fn parse(line: &str) -> Option<String> {
    let mut fields = line.split_ascii_whitespace();
    if fields.next()? != "ffmpeg" || fields.next()? != "version" {
        return None;
    }
    let raw = fields.next()?;
    let release = raw.split('-').next()?;
    let number = release.strip_prefix('n').unwrap_or(release);
    if number.contains('.') && number.split('.').all(|part| part.parse::<u32>().is_ok()) {
        return Some(number.to_owned());
    }

    // Nightlies may use a commit count or a date instead of a release number.
    let build = raw.split('_').next()?;
    (build.len() <= 48
        && build.bytes().any(|b| b.is_ascii_digit())
        && build.bytes().all(|b| b.is_ascii_alphanumeric() || b".-+".contains(&b)))
    .then(|| build.to_owned())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn displays_release_numbers_without_vendor_names() {
        for (banner, expected) in [
            ("ffmpeg version 7.1.1-essentials_build-www.gyan.dev Copyright", "7.1.1"),
            ("ffmpeg version 9.1 Copyright", "9.1"),
            ("ffmpeg version n8.0.2-full_build-www.gyan.dev", "8.0.2"),
            ("ffmpeg version 9.1-https://www.martin-riedl.de", "9.1"),
        ] {
            assert_eq!(parse(banner).as_deref(), Some(expected));
        }
    }

    #[test]
    fn keeps_nightly_identifiers_and_rejects_bad_banners() {
        for build in ["N-118312-g12abc", "2026-12-14-git-60a52807d7", "git-2026-10-25-3fae4a"] {
            assert_eq!(parse(&format!("ffmpeg version {build} Copyright")).as_deref(), Some(build));
        }
        for banner in ["", "ffprobe version 9.1", "ffmpeg version", "ffmpeg version unknown", "ffmpeg version git-1\x1b"] {
            assert_eq!(parse(banner), None);
        }
    }
}
