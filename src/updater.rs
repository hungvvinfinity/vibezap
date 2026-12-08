use anyhow::{Context, Result};
use core_types::APP_VERSION;
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::fs::OpenOptions;
use std::io::{Read, Write};
use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

pub const DEFAULT_GITHUB_REPO: &str = "hungvvinfinity/vibezap";
const API_TIMEOUT: Duration = Duration::from_secs(30);
const DOWNLOAD_TIMEOUT: Duration = Duration::from_secs(300);

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReleaseInfo {
    pub version: String,
    pub tag_name: String,
    pub notes: String,
    pub html_url: String,
    pub deb_url: Option<String>,
    pub deb_name: Option<String>,
    pub sha256sums_url: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InstallOutcome {
    Installed,
    Cancelled,
}

#[derive(Debug, Deserialize)]
struct GitHubRelease {
    tag_name: String,
    #[serde(default)]
    body: String,
    html_url: String,
    #[serde(default)]
    assets: Vec<GitHubAsset>,
}

#[derive(Debug, Deserialize)]
struct GitHubAsset {
    name: String,
    browser_download_url: String,
}

fn http_agent(timeout: Duration) -> ureq::Agent {
    ureq::Agent::config_builder()
        .timeout_global(Some(timeout))
        .build()
        .new_agent()
}

pub fn is_trusted_github_url(url: &str) -> bool {
    url.starts_with("https://github.com/")
        || url.starts_with("https://objects.githubusercontent.com/")
        || url.starts_with("https://release-assets.githubusercontent.com/")
}

fn sanitize_deb_filename(raw: &str) -> Option<String> {
    let name = Path::new(raw).file_name()?.to_str()?;
    let valid_chars = !name.is_empty()
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'));
    if valid_chars && name.ends_with(".deb") {
        Some(name.to_string())
    } else {
        None
    }
}

/// Parses a version string like `v0.1.8` or `0.1.8` into `(major, minor, patch)`.
pub fn parse_semver(raw: &str) -> Option<(u64, u64, u64)> {
    let trimmed = raw.trim().trim_start_matches(['v', 'V']);
    let core = trimmed.split(['-', '+']).next()?;
    let mut parts = core.split('.');
    let major = parts.next()?.parse::<u64>().ok()?;
    let minor = parts.next()?.parse::<u64>().ok()?;
    let patch = parts.next()?.parse::<u64>().ok()?;
    Some((major, minor, patch))
}

/// Returns `true` if `latest` is strictly newer than `current`.
pub fn is_newer_version(current: &str, latest: &str) -> bool {
    match (parse_semver(current), parse_semver(latest)) {
        (Some(cur), Some(lat)) => lat > cur,
        _ => false,
    }
}

/// Parses GitHub Releases `/releases/latest` JSON into `ReleaseInfo`.
pub fn parse_github_release_json(json_str: &str) -> Result<ReleaseInfo> {
    let gh: GitHubRelease =
        serde_json::from_str(json_str).context("failed to parse GitHub release JSON")?;
    let version = gh.tag_name.trim().trim_start_matches(['v', 'V']).to_string();
    let deb_asset = gh
        .assets
        .iter()
        .find(|a| a.name.ends_with("_amd64.deb"))
        .or_else(|| gh.assets.iter().find(|a| a.name.ends_with(".deb")));
    let sha_asset = gh.assets.iter().find(|a| a.name == "SHA256SUMS");

    Ok(ReleaseInfo {
        version,
        tag_name: gh.tag_name,
        notes: gh.body.trim().to_string(),
        html_url: gh.html_url,
        deb_url: deb_asset.map(|a| a.browser_download_url.clone()),
        deb_name: deb_asset.and_then(|a| sanitize_deb_filename(&a.name)),
        sha256sums_url: sha_asset.map(|a| a.browser_download_url.clone()),
    })
}

#[derive(Debug, Deserialize)]
struct LatestManifest {
    #[serde(default)]
    version: String,
    #[serde(default)]
    tag_name: String,
    #[serde(default)]
    notes: String,
    #[serde(default)]
    html_url: String,
    #[serde(default)]
    deb_url: Option<String>,
    #[serde(default)]
    deb_name: Option<String>,
    #[serde(default)]
    sha256sums_url: Option<String>,
}

fn validate_optional_github_url(raw: Option<String>, field: &str) -> Result<Option<String>> {
    match raw.map(|u| u.trim().to_string()).filter(|u| !u.is_empty()) {
        Some(url) => {
            if !is_trusted_github_url(&url) {
                anyhow::bail!("Untrusted {field} URL in latest.json: {url}");
            }
            Ok(Some(url))
        }
        None => Ok(None),
    }
}

/// Parses static `latest.json` release manifest into `ReleaseInfo`.
pub fn parse_latest_manifest_json(json_str: &str) -> Result<ReleaseInfo> {
    let manifest: LatestManifest =
        serde_json::from_str(json_str).context("failed to parse latest.json manifest")?;

    let raw_tag = manifest.tag_name.trim();
    let raw_ver = manifest.version.trim();
    if raw_tag.is_empty() && raw_ver.is_empty() {
        anyhow::bail!("latest.json missing both version and tag_name");
    }

    let version = if !raw_ver.is_empty() {
        raw_ver.trim_start_matches(['v', 'V']).to_string()
    } else {
        raw_tag.trim_start_matches(['v', 'V']).to_string()
    };
    let tag_name = if !raw_tag.is_empty() {
        raw_tag.to_string()
    } else {
        format!("v{version}")
    };

    let html_url = manifest.html_url.trim().to_string();
    if !is_trusted_github_url(&html_url) {
        anyhow::bail!("Untrusted html_url in latest.json: {html_url}");
    }

    let deb_url = validate_optional_github_url(manifest.deb_url, "deb_url")?;
    let sha256sums_url = validate_optional_github_url(manifest.sha256sums_url, "sha256sums_url")?;
    let deb_name = manifest.deb_name.as_deref().and_then(sanitize_deb_filename);

    Ok(ReleaseInfo {
        version,
        tag_name,
        notes: manifest.notes.trim().to_string(),
        html_url,
        deb_url,
        deb_name,
        sha256sums_url,
    })
}

/// Parses a GitHub `/releases/latest` redirect `Location` header into `ReleaseInfo`.
pub fn parse_release_from_redirect_location(repo: &str, location: &str) -> Result<ReleaseInfo> {
    let trimmed = location.trim();
    if trimmed.starts_with("http://") || trimmed.starts_with("https://") {
        if !is_trusted_github_url(trimmed) {
            anyhow::bail!("Untrusted redirect Location URL: {trimmed}");
        }
    } else if !trimmed.starts_with('/') {
        anyhow::bail!("Invalid redirect Location: {trimmed}");
    }

    let path = trimmed
        .split(['?', '#'])
        .next()
        .unwrap_or(trimmed)
        .trim_end_matches('/');
    let (_, tag) = path
        .rsplit_once("/releases/tag/")
        .with_context(|| format!("No release tag found in redirect Location: {trimmed}"))?;
    let tag_name = tag.trim();
    if tag_name.is_empty() || tag_name.contains('/') {
        anyhow::bail!("Invalid release tag in redirect Location: {trimmed}");
    }

    let version = tag_name.trim_start_matches(['v', 'V']).to_string();
    if version.is_empty() {
        anyhow::bail!("Empty version in release tag: {tag_name}");
    }

    let deb_name = sanitize_deb_filename(&format!("vibezap_{version}_amd64.deb"));
    let deb_url = deb_name
        .as_ref()
        .map(|name| format!("https://github.com/{repo}/releases/download/{tag_name}/{name}"));

    Ok(ReleaseInfo {
        version,
        tag_name: tag_name.to_string(),
        notes: String::new(),
        html_url: format!("https://github.com/{repo}/releases/tag/{tag_name}"),
        deb_url,
        deb_name,
        sha256sums_url: Some(format!(
            "https://github.com/{repo}/releases/download/{tag_name}/SHA256SUMS"
        )),
    })
}

fn fetch_latest_release_via_manifest(repo: &str) -> Result<ReleaseInfo> {
    let url = format!("https://github.com/{repo}/releases/latest/download/latest.json");
    let user_agent = format!("vibezap/{APP_VERSION}");
    let agent = http_agent(API_TIMEOUT);
    let mut resp = agent
        .get(&url)
        .header("User-Agent", &user_agent)
        .call()
        .with_context(|| format!("failed to fetch latest.json from {url}"))?;

    let body = resp
        .body_mut()
        .read_to_string()
        .context("failed to read latest.json response body")?;
    parse_latest_manifest_json(&body)
}

fn fetch_latest_release_via_redirect(repo: &str) -> Result<ReleaseInfo> {
    let url = format!("https://github.com/{repo}/releases/latest");
    let user_agent = format!("vibezap/{APP_VERSION}");
    let agent: ureq::Agent = ureq::Agent::config_builder()
        .timeout_global(Some(API_TIMEOUT))
        .max_redirects(0)
        .build()
        .new_agent();

    let resp = agent
        .get(&url)
        .header("User-Agent", &user_agent)
        .call()
        .with_context(|| format!("failed to query GitHub releases redirect at {url}"))?;

    let location = resp
        .headers()
        .get("Location")
        .and_then(|v| v.to_str().ok())
        .with_context(|| {
            format!(
                "missing Location header in GitHub releases redirect (status {})",
                resp.status()
            )
        })?;

    parse_release_from_redirect_location(repo, location)
}

/// Fetches the latest release metadata via GitHub CDN `latest.json`, falling back to
/// the `/releases/latest` 302 redirect to avoid GitHub API IP rate limits.
pub fn fetch_latest_release(repo: &str) -> Result<ReleaseInfo> {
    match fetch_latest_release_via_manifest(repo) {
        Ok(release) => Ok(release),
        Err(manifest_err) => fetch_latest_release_via_redirect(repo).with_context(|| {
            format!("failed to fetch latest release (manifest error: {manifest_err})")
        }),
    }
}

/// Checks if a newer release is available compared to `APP_VERSION`.
pub fn check_for_update(repo: &str) -> Result<Option<ReleaseInfo>> {
    let release = fetch_latest_release(repo)?;
    if is_newer_version(APP_VERSION, &release.version) {
        Ok(Some(release))
    } else {
        Ok(None)
    }
}

/// Returns `true` when running from the `.deb`-installed `/usr/bin/vibezap` binary.
pub fn is_installed_via_deb() -> bool {
    let exe_matches = std::env::current_exe()
        .ok()
        .and_then(|p| std::fs::canonicalize(p).ok())
        .map(|p| p == PathBuf::from("/usr/bin/vibezap"))
        .unwrap_or(false);
    if !exe_matches {
        return false;
    }
    Command::new("dpkg-query")
        .args(["-W", "-f=${Status}", "vibezap"])
        .output()
        .map(|out| {
            out.status.success()
                && String::from_utf8_lossy(&out.stdout).contains("install ok installed")
        })
        .unwrap_or(false)
}

fn format_release_notes_text(current: &str, release: &ReleaseInfo) -> String {
    let notes = if release.notes.is_empty() {
        "No release notes provided.".to_string()
    } else {
        release.notes.clone()
    };
    format!(
        "VibeZap v{new_ver} is available (currently running v{current}).\n\n\
         Release Notes:\n\
         ----------------------------------------\n\
         {notes}\n\
         ----------------------------------------\n\
         Release URL: {url}\n",
        new_ver = release.version,
        url = release.html_url
    )
}

/// Shows release notes in a native `zenity` dialog and asks the user to confirm updating.
/// Returns `Ok(true)` if the user clicked Update/Install, `Ok(false)` if cancelled.
pub fn show_release_notes_and_confirm(current: &str, release: &ReleaseInfo) -> Result<bool> {
    let content = format_release_notes_text(current, release);
    let can_install_deb = is_installed_via_deb() && release.deb_url.is_some();
    let ok_label = if can_install_deb {
        "Update Now"
    } else {
        "Open Release Page"
    };

    if let Ok(mut child) = Command::new("zenity")
        .args([
            "--text-info",
            "--title",
            &format!("VibeZap Update Available (v{})", release.version),
            "--width=560",
            "--height=420",
            "--ok-label",
            ok_label,
            "--cancel-label",
            "Later",
        ])
        .stdin(Stdio::piped())
        .spawn()
    {
        if let Some(mut stdin) = child.stdin.take() {
            let _ = stdin.write_all(content.as_bytes());
        }
        let status = child.wait().context("failed waiting on zenity dialog")?;
        return Ok(status.success());
    }

    // Fallback if zenity is missing: notify and open release page in browser.
    let _ = Command::new("notify-send")
        .args([
            "--app-name=VibeZap",
            &format!("VibeZap v{} Available", release.version),
            &format!("Current: v{current}. Opening release notes in browser."),
        ])
        .status();
    open_release_page(release);
    Ok(false)
}

fn verify_sha256_if_available(
    release: &ReleaseInfo,
    deb_name: &str,
    actual_sha256: &str,
) -> Result<()> {
    let Some(sums_url) = release.sha256sums_url.as_deref() else {
        return Ok(());
    };
    if !is_trusted_github_url(sums_url) {
        anyhow::bail!("Refusing untrusted SHA256SUMS URL: {sums_url}");
    }
    let user_agent = format!("vibezap/{APP_VERSION}");
    let mut resp = http_agent(API_TIMEOUT)
        .get(sums_url)
        .header("User-Agent", &user_agent)
        .call()
        .with_context(|| format!("failed to download SHA256SUMS from {sums_url}"))?;
    let body = resp.body_mut().read_to_string()?;
    for line in body.lines() {
        let mut parts = line.split_whitespace();
        if let (Some(expected_hash), Some(file_name)) = (parts.next(), parts.next()) {
            let clean_name = file_name.trim_start_matches('*');
            if clean_name == deb_name {
                if !expected_hash.eq_ignore_ascii_case(actual_sha256) {
                    anyhow::bail!(
                        "SHA-256 mismatch for {deb_name}: expected {expected_hash}, got {actual_sha256}"
                    );
                }
                return Ok(());
            }
        }
    }
    anyhow::bail!("SHA256SUMS did not contain an entry for {deb_name}");
}

/// Downloads the `.deb` asset and installs it via `pkexec apt-get install -y`.
pub fn download_and_install_deb<F>(
    release: &ReleaseInfo,
    mut on_progress: F,
) -> Result<InstallOutcome>
where
    F: FnMut(f32),
{
    let deb_url = release
        .deb_url
        .as_deref()
        .context("No .deb package attached to this GitHub release")?;
    if !is_trusted_github_url(deb_url) {
        anyhow::bail!("Refusing untrusted download URL: {deb_url}");
    }
    let deb_name = release
        .deb_name
        .as_deref()
        .and_then(sanitize_deb_filename)
        .unwrap_or_else(|| "vibezap_update_amd64.deb".to_string());

    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let temp_dir = std::env::temp_dir().join(format!("vibezap-update-{}-{nanos}", std::process::id()));
    std::fs::create_dir(&temp_dir)
        .with_context(|| format!("failed to create {}", temp_dir.display()))?;
    std::fs::set_permissions(&temp_dir, std::fs::Permissions::from_mode(0o755))?;
    let dest_path = temp_dir.join(&deb_name);

    let result = (|| -> Result<InstallOutcome> {
        let user_agent = format!("vibezap/{APP_VERSION}");
        let mut resp = http_agent(DOWNLOAD_TIMEOUT)
            .get(deb_url)
            .header("User-Agent", &user_agent)
            .call()
            .with_context(|| format!("failed to download {deb_url}"))?;

        let total_len = resp
            .headers()
            .get("Content-Length")
            .and_then(|v| v.to_str().ok())
            .and_then(|s| s.parse::<u64>().ok())
            .unwrap_or(0);

        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o644)
            .open(&dest_path)
            .with_context(|| format!("failed to create {}", dest_path.display()))?;
        let mut reader = resp.body_mut().as_reader();
        let mut hasher = Sha256::new();
        let mut buf = [0u8; 32 * 1024];
        let mut downloaded = 0u64;

        loop {
            let n = reader.read(&mut buf).context("error reading .deb download")?;
            if n == 0 {
                break;
            }
            file.write_all(&buf[..n])?;
            hasher.update(&buf[..n]);
            downloaded += n as u64;
            if total_len > 0 {
                on_progress((downloaded as f32 / total_len as f32).clamp(0.0, 1.0));
            }
        }
        file.flush()?;
        drop(file);

        if downloaded == 0 || (total_len > 0 && downloaded != total_len) {
            anyhow::bail!("Incomplete .deb download ({downloaded} bytes, expected {total_len})");
        }
        on_progress(1.0);

        let actual_sha256 = format!("{:x}", hasher.finalize());
        verify_sha256_if_available(release, &deb_name, &actual_sha256)?;

        let output = Command::new("pkexec")
            .args([
                "apt-get",
                "install",
                "-y",
                "-o",
                "Dpkg::Options::=--force-confdef",
                "-o",
                "Dpkg::Options::=--force-confold",
                &dest_path.to_string_lossy(),
            ])
            .stdin(Stdio::null())
            .output()
            .context("failed to launch pkexec apt-get install")?;

        if output.status.success() {
            return Ok(InstallOutcome::Installed);
        }
        if matches!(output.status.code(), Some(126) | Some(127)) {
            return Ok(InstallOutcome::Cancelled);
        }

        let stderr = String::from_utf8_lossy(&output.stderr);
        anyhow::bail!(
            "Update installation failed ({}): {}",
            output.status,
            stderr.trim()
        );
    })();

    let _ = std::fs::remove_file(&dest_path);
    let _ = std::fs::remove_dir(&temp_dir);
    result
}

/// Opens the release page in the user's default browser if it is a trusted GitHub URL.
pub fn open_release_page(release: &ReleaseInfo) {
    if is_trusted_github_url(&release.html_url) {
        let _ = Command::new("xdg-open").arg(&release.html_url).spawn();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn semver_comparison_handles_v_prefix_and_ordering() {
        assert_eq!(parse_semver("v0.1.8"), Some((0, 1, 8)));
        assert_eq!(parse_semver("0.2.0-beta.1"), Some((0, 2, 0)));
        assert!(is_newer_version("0.1.7", "v0.1.8"));
        assert!(is_newer_version("0.1.7", "0.2.0"));
        assert!(!is_newer_version("0.1.7", "v0.1.7"));
        assert!(!is_newer_version("0.2.0", "v0.1.9"));
    }

    #[test]
    fn validates_deb_filenames_and_github_urls() {
        assert_eq!(
            sanitize_deb_filename("vibezap_0.1.8_amd64.deb").as_deref(),
            Some("vibezap_0.1.8_amd64.deb")
        );
        assert_eq!(sanitize_deb_filename("../evil.deb").as_deref(), Some("evil.deb"));
        assert_eq!(sanitize_deb_filename("bad;name.deb"), None);
        assert_eq!(sanitize_deb_filename("not_a_deb.tar.gz"), None);
        assert!(is_trusted_github_url("https://github.com/hungvvinfinity/vibezap/releases/tag/v0.1.8"));
        assert!(!is_trusted_github_url("http://evil.example.com/vibezap.deb"));
    }

    #[test]
    fn parses_github_release_with_deb_asset() {
        let json = r###"{
            "tag_name": "v0.1.8",
            "body": "## Changes\n- Added Ubuntu .deb installer\n- Added auto-updater",
            "html_url": "https://github.com/hungvvinfinity/vibezap/releases/tag/v0.1.8",
            "assets": [
                {
                    "name": "vibezap-linux-x86_64.tar.gz",
                    "browser_download_url": "https://example.com/vibezap.tar.gz"
                },
                {
                    "name": "vibezap_0.1.8_amd64.deb",
                    "browser_download_url": "https://example.com/vibezap_0.1.8_amd64.deb"
                },
                {
                    "name": "SHA256SUMS",
                    "browser_download_url": "https://example.com/SHA256SUMS"
                }
            ]
        }"###;

        let info = parse_github_release_json(json).unwrap();
        assert_eq!(info.version, "0.1.8");
        assert_eq!(info.tag_name, "v0.1.8");
        assert!(info.notes.contains("Added Ubuntu .deb installer"));
        assert_eq!(info.deb_name.as_deref(), Some("vibezap_0.1.8_amd64.deb"));
        assert_eq!(
            info.deb_url.as_deref(),
            Some("https://example.com/vibezap_0.1.8_amd64.deb")
        );
        assert_eq!(
            info.sha256sums_url.as_deref(),
            Some("https://example.com/SHA256SUMS")
        );
    }

    #[test]
    fn parses_latest_manifest_json_and_validates_fields() {
        let json = r###"{
            "version": "0.2.2",
            "tag_name": "v0.2.2",
            "notes": "  ## Release v0.2.2\n- CDN updater manifest  ",
            "html_url": "https://github.com/hungvvinfinity/vibezap/releases/tag/v0.2.2",
            "deb_url": "https://github.com/hungvvinfinity/vibezap/releases/download/v0.2.2/vibezap_0.2.2_amd64.deb",
            "deb_name": "vibezap_0.2.2_amd64.deb",
            "sha256sums_url": "https://github.com/hungvvinfinity/vibezap/releases/download/v0.2.2/SHA256SUMS"
        }"###;

        let info = parse_latest_manifest_json(json).unwrap();
        assert_eq!(info.version, "0.2.2");
        assert_eq!(info.tag_name, "v0.2.2");
        assert_eq!(info.notes, "## Release v0.2.2\n- CDN updater manifest");
        assert_eq!(
            info.html_url,
            "https://github.com/hungvvinfinity/vibezap/releases/tag/v0.2.2"
        );
        assert_eq!(
            info.deb_url.as_deref(),
            Some("https://github.com/hungvvinfinity/vibezap/releases/download/v0.2.2/vibezap_0.2.2_amd64.deb")
        );
        assert_eq!(info.deb_name.as_deref(), Some("vibezap_0.2.2_amd64.deb"));
        assert_eq!(
            info.sha256sums_url.as_deref(),
            Some("https://github.com/hungvvinfinity/vibezap/releases/download/v0.2.2/SHA256SUMS")
        );

        let bad_deb_name = r###"{
            "version": "0.2.2",
            "tag_name": "v0.2.2",
            "notes": "",
            "html_url": "https://github.com/hungvvinfinity/vibezap/releases/tag/v0.2.2",
            "deb_url": "https://github.com/hungvvinfinity/vibezap/releases/download/v0.2.2/vibezap_0.2.2_amd64.deb",
            "deb_name": "bad;name.deb",
            "sha256sums_url": null
        }"###;
        let sanitized = parse_latest_manifest_json(bad_deb_name).unwrap();
        assert_eq!(sanitized.deb_name, None);

        let untrusted_url = r###"{
            "version": "0.2.2",
            "tag_name": "v0.2.2",
            "notes": "",
            "html_url": "https://github.com/hungvvinfinity/vibezap/releases/tag/v0.2.2",
            "deb_url": "https://evil.example.com/vibezap_0.2.2_amd64.deb",
            "deb_name": "vibezap_0.2.2_amd64.deb",
            "sha256sums_url": null
        }"###;
        assert!(parse_latest_manifest_json(untrusted_url).is_err());
    }

    #[test]
    fn parses_release_from_redirect_location_variants() {
        let full = parse_release_from_redirect_location(
            "hungvvinfinity/vibezap",
            "https://github.com/hungvvinfinity/vibezap/releases/tag/v0.2.1",
        )
        .unwrap();
        assert_eq!(full.version, "0.2.1");
        assert_eq!(full.tag_name, "v0.2.1");
        assert_eq!(full.notes, "");
        assert_eq!(
            full.html_url,
            "https://github.com/hungvvinfinity/vibezap/releases/tag/v0.2.1"
        );
        assert_eq!(full.deb_name.as_deref(), Some("vibezap_0.2.1_amd64.deb"));
        assert_eq!(
            full.deb_url.as_deref(),
            Some("https://github.com/hungvvinfinity/vibezap/releases/download/v0.2.1/vibezap_0.2.1_amd64.deb")
        );
        assert_eq!(
            full.sha256sums_url.as_deref(),
            Some("https://github.com/hungvvinfinity/vibezap/releases/download/v0.2.1/SHA256SUMS")
        );

        let relative = parse_release_from_redirect_location(
            "hungvvinfinity/vibezap",
            "/hungvvinfinity/vibezap/releases/tag/v0.2.1/",
        )
        .unwrap();
        assert_eq!(relative, full);

        assert!(parse_release_from_redirect_location(
            "hungvvinfinity/vibezap",
            "https://github.com/hungvvinfinity/vibezap/releases",
        )
        .is_err());
        assert!(parse_release_from_redirect_location(
            "hungvvinfinity/vibezap",
            "https://evil.example.com/hungvvinfinity/vibezap/releases/tag/v0.2.1",
        )
        .is_err());
    }
}
