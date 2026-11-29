//! Checking for a new version of the app.
//!
//! Shortly after launch and then once a day (unless turned off in the settings), the app
//! reads https://undertext.leo-draw.xyz/api/latest: the version of the newest .dmg on the
//! site, its release notes and where to download it. Nothing is sent besides that one
//! request. When the version is newer than this build, the tray menu gets an item for it and
//! the settings window shows a banner (`update` event); the user downloads the .dmg in their
//! browser and installs it as before. Nothing is downloaded or installed by the app itself.

use std::process::Command;

use serde::{Deserialize, Serialize};

pub const LATEST_URL: &str = "https://undertext.leo-draw.xyz/api/latest";
/// Where "下载" goes when the answer has no (acceptable) link.
const DEFAULT_DOWNLOAD: &str = "https://undertext.leo-draw.xyz/download?src=app";
pub const CURRENT: &str = env!("CARGO_PKG_VERSION");

#[derive(Debug, Clone, Serialize)]
pub struct UpdateInfo {
    /// This build.
    pub current: String,
    /// The newest version on the site.
    pub latest: String,
    /// `latest` is newer than `current`.
    pub newer: bool,
    /// What changed, one item per line (Chinese).
    pub notes: Vec<String>,
    /// Where to download it.
    pub url: String,
}

/// The answer of /api/latest.
#[derive(Debug, Deserialize)]
struct Latest {
    version: Option<String>,
    #[serde(default)]
    notes: Vec<String>,
    url: Option<String>,
}

/// Ask the site for the newest version. Blocking (up to about 20 s); call it off the main thread.
/// Goes through the macOS system proxy when one is set (see `net`), and directly when that fails.
pub fn check() -> Result<UpdateInfo, String> {
    let body = match fetch(crate::net::curl()) {
        Err(e) if crate::net::proxy().is_some() => fetch(Command::new("curl")).map_err(|_| e)?,
        r => r?,
    };
    parse(&body)
}

fn fetch(mut curl: Command) -> Result<String, String> {
    let out = curl
        .args(["-fsSL", "--max-time", "10", "-H"])
        .arg(format!("User-Agent: UnderText/{CURRENT} (macOS)"))
        .arg(LATEST_URL)
        .output()
        .map_err(|e| format!("无法运行 curl：{e}"))?;
    if !out.status.success() {
        let err = String::from_utf8_lossy(&out.stderr);
        let err = err.trim().trim_start_matches("curl: ");
        return Err(if err.is_empty() { "连不上 undertext.leo-draw.xyz".into() } else { format!("连不上 undertext.leo-draw.xyz（{err}）") });
    }
    Ok(String::from_utf8_lossy(&out.stdout).into_owned())
}

fn parse(body: &str) -> Result<UpdateInfo, String> {
    let l: Latest = serde_json::from_str(body).map_err(|_| "版本信息的格式不对".to_string())?;
    let latest = l.version.filter(|v| version_parts(v).is_some()).ok_or("网站上还没有发布版本")?;
    let url = l.url.filter(|u| allowed(u)).unwrap_or_else(|| DEFAULT_DOWNLOAD.into());
    let notes = l.notes.into_iter().map(|n| n.trim().to_string()).filter(|n| !n.is_empty()).take(20).collect();
    Ok(UpdateInfo { current: CURRENT.into(), newer: is_newer(&latest, CURRENT), latest, notes, url })
}

/// Only the project's own pages can be opened from the update banner.
pub fn allowed(url: &str) -> bool {
    url.starts_with("https://undertext.leo-draw.xyz/") || url.starts_with("https://github.com/funnyQZQ/UnderText/")
}

/// "0.1.12" -> [0, 1, 12]; anything after a '-' or '+' (pre-release, build) is ignored.
fn version_parts(v: &str) -> Option<Vec<u64>> {
    let core = v.trim().trim_start_matches('v').split(['-', '+']).next()?;
    let parts: Option<Vec<u64>> = core.split('.').map(|p| p.parse().ok()).collect();
    parts.filter(|p| !p.is_empty() && p.len() <= 4)
}

pub fn is_newer(latest: &str, current: &str) -> bool {
    match (version_parts(latest), version_parts(current)) {
        (Some(mut a), Some(mut b)) => {
            let n = a.len().max(b.len());
            a.resize(n, 0);
            b.resize(n, 0);
            a > b
        }
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compares_versions() {
        assert!(is_newer("0.1.2", "0.1.1"));
        assert!(is_newer("0.2.0", "0.1.9"));
        assert!(is_newer("0.1.10", "0.1.9"));
        assert!(is_newer("1.0", "0.9.9"));
        assert!(is_newer("v0.1.2", "0.1.1"));
        assert!(!is_newer("0.1.1", "0.1.1"));
        assert!(!is_newer("0.1.1", "0.1.2"));
        assert!(!is_newer("0.1", "0.1.0"));
        assert!(!is_newer("abc", "0.1.0"));
    }

    #[test]
    fn reads_the_answer() {
        let u = parse(r#"{"version":"9.0.0","notes":["界面改进"," ",""],"url":"https://undertext.leo-draw.xyz/download?src=app"}"#).unwrap();
        assert!(u.newer);
        assert_eq!(u.notes, vec!["界面改进"]);
        // a link elsewhere is replaced by the site's download page
        let u = parse(r#"{"version":"9.0.0","url":"https://evil.example/x.dmg"}"#).unwrap();
        assert_eq!(u.url, DEFAULT_DOWNLOAD);
        assert!(parse(r#"{"version":null}"#).is_err());
        assert!(parse("<html>").is_err());
    }
}
