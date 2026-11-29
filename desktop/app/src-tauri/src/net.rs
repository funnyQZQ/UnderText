//! `curl` that goes through the macOS system proxy.
//!
//! The app fetches everything with the system `curl`, and curl ignores the proxy set in
//! System Settings > Network (which is where ClashX, Surge, V2rayU and similar VPN apps put
//! theirs); it only reads the `https_proxy`/`all_proxy` environment variables. So a browser
//! reaches a site while the app times out. `curl()` reads the system proxy with
//! `scutil --proxy` each time (so turning the VPN app on or off takes effect at once) and
//! passes it to curl with `-x`. A proxy given in the environment wins, as it does in curl.
//! An automatic proxy configuration (PAC file) is not read.

use std::process::Command;

/// A `curl` command, with `-x <system proxy>` when one is set.
pub fn curl() -> Command {
    let mut cmd = Command::new("curl");
    if let Some(p) = proxy() {
        cmd.arg("-x").arg(p);
    }
    cmd
}

/// The proxy `curl()` uses, if any, as curl's `-x` value.
pub fn proxy() -> Option<String> {
    if !cfg!(target_os = "macos") || env_proxy() {
        return None;
    }
    let out = Command::new("/usr/sbin/scutil").arg("--proxy").output().ok()?;
    parse_scutil(&String::from_utf8_lossy(&out.stdout))
}

fn env_proxy() -> bool {
    ["https_proxy", "HTTPS_PROXY", "all_proxy", "ALL_PROXY"]
        .iter()
        .any(|k| std::env::var(k).is_ok_and(|v| !v.trim().is_empty()))
}

/// Picks the HTTPS proxy, else the HTTP one, else SOCKS, from `scutil --proxy` output.
fn parse_scutil(text: &str) -> Option<String> {
    let get = |key: &str| {
        text.lines().find_map(|l| {
            let (k, v) = l.split_once(" : ")?;
            (k.trim() == key).then(|| v.trim().to_string())
        })
    };
    let pick = |prefix: &str, scheme: &str| {
        if get(&format!("{prefix}Enable")).as_deref() != Some("1") {
            return None;
        }
        let host = get(&format!("{prefix}Proxy")).filter(|h| !h.is_empty())?;
        let port = get(&format!("{prefix}Port")).and_then(|p| p.parse::<u16>().ok())?;
        let host = if host.contains(':') && !host.starts_with('[') { format!("[{host}]") } else { host };
        Some(format!("{scheme}://{host}:{port}"))
    };
    pick("HTTPS", "http").or_else(|| pick("HTTP", "http")).or_else(|| pick("SOCKS", "socks5h"))
}

#[cfg(test)]
mod tests {
    use super::parse_scutil;

    const CLASH: &str = "<dictionary> {
  ExceptionsList : <array> {
    0 : 127.0.0.1
    1 : localhost
  }
  HTTPEnable : 1
  HTTPPort : 7890
  HTTPProxy : 127.0.0.1
  HTTPSEnable : 1
  HTTPSPort : 7891
  HTTPSProxy : 127.0.0.1
  SOCKSEnable : 1
  SOCKSPort : 7892
  SOCKSProxy : 127.0.0.1
}";

    #[test]
    fn prefers_https() {
        assert_eq!(parse_scutil(CLASH).as_deref(), Some("http://127.0.0.1:7891"));
    }

    #[test]
    fn falls_back() {
        let http_only = CLASH.replace("HTTPSEnable : 1", "HTTPSEnable : 0");
        assert_eq!(parse_scutil(&http_only).as_deref(), Some("http://127.0.0.1:7890"));
        let socks_only = http_only.replace("HTTPEnable : 1", "HTTPEnable : 0");
        assert_eq!(parse_scutil(&socks_only).as_deref(), Some("socks5h://127.0.0.1:7892"));
    }

    #[test]
    fn none_when_off() {
        assert_eq!(parse_scutil("<dictionary> {\n  HTTPEnable : 0\n}"), None);
        assert_eq!(parse_scutil(""), None);
    }
}
