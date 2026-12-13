//! One best-effort check at desktop startup. The only action offered is opening a release page.

use std::process::Command;

use crate::jobs::{AppEvent, Emitter};

const LATEST: &str = "https://api.github.com/repos/adiov/DoubleFish/releases/latest";
const CURRENT: &str = env!("CARGO_PKG_VERSION");

pub struct Release {
    tag: String,
}

impl Release {
    pub fn version(&self) -> &str {
        self.tag.strip_prefix('v').unwrap_or(&self.tag)
    }

    pub fn url(&self) -> String {
        // Only a validated version tag enters the URL. Never open a URL supplied in the response.
        format!("https://github.com/adiov/DoubleFish/releases/tag/{}", self.tag)
    }
}

pub fn check_on_launch(emitter: &Emitter) {
    emitter.spawn("update-check", |emitter| {
        if let Some(release) = fetch_latest().and_then(|body| newer_release(&body, CURRENT)) {
            emitter.emit(AppEvent::UpdateAvailable(release));
        }
    });
}

fn fetch_latest() -> Option<Vec<u8>> {
    // Use the OS HTTPS client and trust store. Disable user curl configuration and bound the
    // request so an offline launch or a slow connection never holds up the editor.
    #[cfg(windows)]
    let mut curl = {
        use std::os::windows::process::CommandExt;
        let system = std::path::PathBuf::from(std::env::var_os("SystemRoot")?).join("System32");
        let mut command = Command::new(system.join("curl.exe"));
        command.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
        command
    };
    #[cfg(not(windows))]
    let mut curl = Command::new("/usr/bin/curl");

    let response = curl.args([
        "-q", "--fail", "--silent", "--connect-timeout", "3", "--max-time", "8",
        "--max-filesize", "1048576", "--header", "Accept: application/vnd.github+json",
        "--user-agent", concat!("DoubleFish/", env!("CARGO_PKG_VERSION")), LATEST,
    ]).output().ok()?;
    response.status.success().then_some(response.stdout)
}

fn newer_release(body: &[u8], current: &str) -> Option<Release> {
    let json: serde_json::Value = serde_json::from_slice(body).ok()?;
    if json.get("draft")?.as_bool()? || json.get("prerelease")?.as_bool()? {
        return None;
    }
    let tag = json.get("tag_name")?.as_str()?;
    let version = tag.strip_prefix('v').unwrap_or(tag);
    (version_numbers(version)? > version_numbers(current)?).then(|| Release { tag: tag.to_owned() })
}

/// DoubleFish publishes stable releases as vMAJOR.MINOR.PATCH.
fn version_numbers(version: &str) -> Option<[u64; 3]> {
    let mut parts = version.split('.');
    let mut numbers = [0; 3];
    for number in &mut numbers {
        let part = parts.next()?;
        if (part.len() > 1 && part.starts_with('0')) || !part.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        *number = part.parse().ok()?;
    }
    parts.next().is_none().then_some(numbers)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn response(tag: &str) -> Vec<u8> {
        serde_json::to_vec(&serde_json::json!({
            "tag_name": tag, "prerelease": false, "draft": false, "html_url": "https://example.org/"
        })).unwrap()
    }

    #[test]
    fn compares_numbers_and_links_to_the_exact_public_release() {
        let update = newer_release(&response("v0.10.0"), "0.9.9").unwrap();
        assert_eq!(update.version(), "0.10.0");
        assert_eq!(update.url(), "https://github.com/adiov/DoubleFish/releases/tag/v0.10.0");
        assert!(newer_release(&response("1.0.0"), "0.10.9").is_some());
        assert!(newer_release(&response("v1.0.11"), "1.0.10").is_some());
        assert!(newer_release(&response("v1.0.11"), "1.0.11").is_none());
        assert!(newer_release(&response("v0.9.9"), "0.10.0").is_none());
    }

    #[test]
    fn a_release_notice_is_independent_of_editor_status() {
        let mut state = crate::app::AppState::new(None, Default::default());
        state.set_status("Opening clip");
        let release = newer_release(&response("v0.5.0"), "0.4.0").unwrap();
        state.jobs.emitter.emit(AppEvent::UpdateAvailable(release));
        state.handle_events();
        assert_eq!(state.status, "Opening clip");
        state.set_status("Ready");
        assert_eq!(state.update.as_ref().unwrap().version(), "0.5.0");
    }

    #[test]
    fn ignores_drafts_prereleases_and_invalid_responses() {
        for body in [
            r#"{"tag_name":"v9.0.0","draft":true,"prerelease":false}"#,
            r#"{"tag_name":"v9.0.0","draft":false,"prerelease":true}"#,
            r#"{"message":"Not Found"}"#,
            "unavailable",
        ] {
            assert!(newer_release(body.as_bytes(), "0.4.0").is_none());
        }
        for tag in ["v2.0", "v2.0.0.1", "v2.0.0-beta", "v2.0.0/other", "v+2.0.0", "v2.00.1", ""] {
            assert!(newer_release(&response(tag), "0.4.0").is_none());
        }
    }
}
