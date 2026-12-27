//! Unified cross-platform host storage & configuration path resolution shared across
//! `nanocell-common`, `nanocell-engine` (L1), `nanocell-os` (L2), and `nanocell-core`.
//!
//! Supports both a single unified root directory (`rootDir` / `NANOCELL_ROOT_DIR`, deriving
//! `<root>/{config,data,state,cache}`) and per-slot XDG / Windows platform overrides:
//!
//! 1. Explicit per-slot override (`storage.{configDir,dataDir,stateDir,cacheDir}`)
//! 2. Explicit single-root override (`storage.rootDir/{config,data,state,cache}`)
//! 3. Per-slot environment variable (`NANOCELL_{CONFIG,DATA,STATE,CACHE}_DIR`)
//! 4. Unified root environment variable (`NANOCELL_ROOT_DIR/{config,data,state,cache}`)
//! 5. Legacy `NANOCELL_HOME` (for `config`, `data`, `state` — backwards-compatible with TS CLI)
//! 6. XDG Base Directory variables (`XDG_{CONFIG,DATA,STATE,CACHE}_HOME/nanocell`)
//! 7. Platform defaults:
//!    - Unix: `~/.config/nanocell`, `~/.local/share/nanocell`, `~/.local/state/nanocell`,
//!      `~/.cache/nanocell` (fallback: `<temp>/nanocell-<uid>/{config,data,state,cache}`)
//!    - Windows: `%APPDATA%\nanocell\config` (fallback `%LOCALAPPDATA%\nanocell\config`),
//!      `%LOCALAPPDATA%\nanocell\{data,state,cache}` (fallback `%USERPROFILE%\...`, then
//!      `%TEMP%\nanocell\{config,data,state,cache}`)

use std::io;
use std::path::{Component, Path, PathBuf};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

pub const ENV_ROOT_DIR: &str = "NANOCELL_ROOT_DIR";
pub const ENV_HOME: &str = "NANOCELL_HOME";
pub const ENV_CONFIG_FILE: &str = "NANOCELL_CONFIG";
pub const ENV_CONFIG_DIR: &str = "NANOCELL_CONFIG_DIR";
pub const ENV_DATA_DIR: &str = "NANOCELL_DATA_DIR";
pub const ENV_STATE_DIR: &str = "NANOCELL_STATE_DIR";
pub const ENV_CACHE_DIR: &str = "NANOCELL_CACHE_DIR";

/// Injectable unified host storage configuration accepted by `RuntimeConfig`, `SessionConfig`,
/// and programmatic SDK / harness callers.
///
/// Pass either `root_dir` (deriving `<rootDir>/{config,data,state,cache}`) or individual slot
/// overrides (`config_dir`, `data_dir`, `state_dir`, `cache_dir`). Explicit per-slot overrides
/// always win over `root_dir`.
#[derive(Debug, Default, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct NanocellStorageConfig {
    /// Single unified root directory deriving `<rootDir>/{config,data,state,cache}`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub root_dir: Option<PathBuf>,
    /// User configuration directory override (contains `config.toml`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub config_dir: Option<PathBuf>,
    /// Durable data directory override (sandboxes, toolboxes, persistent OS disks).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub data_dir: Option<PathBuf>,
    /// Runtime state directory override.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub state_dir: Option<PathBuf>,
    /// Recomputable cache directory override (`aot/`, `os-images/`, `os-images/swap/`, `os-images/aot-packs/`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_dir: Option<PathBuf>,
}

impl NanocellStorageConfig {
    /// Construct a single-root storage configuration deriving `<root>/{config,data,state,cache}`.
    pub fn from_root(root_dir: impl Into<PathBuf>) -> Self {
        Self {
            root_dir: Some(root_dir.into()),
            ..Self::default()
        }
    }

    /// Returns `true` if no root or slot override is set (after trimming whitespace).
    pub fn is_empty(&self) -> bool {
        non_empty_path(self.root_dir.as_deref()).is_none()
            && non_empty_path(self.config_dir.as_deref()).is_none()
            && non_empty_path(self.data_dir.as_deref()).is_none()
            && non_empty_path(self.state_dir.as_deref()).is_none()
            && non_empty_path(self.cache_dir.as_deref()).is_none()
    }

    /// Merge a lower-priority base storage config (e.g. `RuntimeConfig.storage`) with a
    /// higher-priority override (e.g. `SessionConfig.storage`).
    ///
    /// Matches TypeScript `mergeNanocellStorageInputs`: an override specifying a non-empty
    /// `root_dir` replaces `base` completely; slot-only overrides layer onto `base`, and
    /// empty/whitespace override slots never clobber valid `base` values.
    pub fn merge(base: Option<&Self>, override_cfg: Option<&Self>) -> Option<Self> {
        let pick = |o: Option<&PathBuf>, b: Option<&PathBuf>| -> Option<PathBuf> {
            if o.is_some_and(|p| has_non_empty_path(p)) {
                o.cloned()
            } else if b.is_some_and(|p| has_non_empty_path(p)) {
                b.cloned()
            } else {
                None
            }
        };
        match (base, override_cfg) {
            (None, None) => None,
            (Some(b), None) => Some(b.clone()),
            (None, Some(o)) => Some(o.clone()),
            (Some(b), Some(o)) => {
                if o.root_dir.as_ref().is_some_and(|p| has_non_empty_path(p)) {
                    return Some(Self {
                        root_dir: o.root_dir.clone(),
                        config_dir: o.config_dir.as_ref().filter(|p| has_non_empty_path(p)).cloned(),
                        data_dir: o.data_dir.as_ref().filter(|p| has_non_empty_path(p)).cloned(),
                        state_dir: o.state_dir.as_ref().filter(|p| has_non_empty_path(p)).cloned(),
                        cache_dir: o.cache_dir.as_ref().filter(|p| has_non_empty_path(p)).cloned(),
                    });
                }
                Some(Self {
                    root_dir: b.root_dir.as_ref().filter(|p| has_non_empty_path(p)).cloned(),
                    config_dir: pick(o.config_dir.as_ref(), b.config_dir.as_ref()),
                    data_dir: pick(o.data_dir.as_ref(), b.data_dir.as_ref()),
                    state_dir: pick(o.state_dir.as_ref(), b.state_dir.as_ref()),
                    cache_dir: pick(o.cache_dir.as_ref(), b.cache_dir.as_ref()),
                })
            }
        }
    }

    /// Returns `true` if `root_dir` or `cache_dir` is explicitly populated.
    pub fn specifies_cache_location(&self) -> bool {
        self.root_dir.as_ref().is_some_and(|p| has_non_empty_path(p))
            || self.cache_dir.as_ref().is_some_and(|p| has_non_empty_path(p))
    }

    /// Returns `true` if `root_dir` or `data_dir` is explicitly populated.
    pub fn specifies_data_location(&self) -> bool {
        self.root_dir.as_ref().is_some_and(|p| has_non_empty_path(p))
            || self.data_dir.as_ref().is_some_and(|p| has_non_empty_path(p))
    }
}

/// Concrete resolved 4-slot host storage layout for Nanocell.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct NanocellStoragePaths {
    /// User-editable configuration directory (e.g. `config.toml`).
    pub config_dir: PathBuf,
    /// Durable data directory (`sandboxes/`, `toolboxes/`, `os/`).
    pub data_dir: PathBuf,
    /// Runtime state directory across restarts.
    pub state_dir: PathBuf,
    /// Recomputable cache directory (`aot/`, `os-images/`, `os-images/swap/`, `os-images/aot-packs/`).
    pub cache_dir: PathBuf,
}

impl NanocellStoragePaths {
    /// Default user configuration file path (`<config_dir>/config.toml`).
    pub fn config_file(&self) -> PathBuf {
        self.config_dir.join("config.toml")
    }

    /// L1 Wasmtime AOT cache directory (`<cache_dir>/aot`).
    pub fn aot_cache_dir(&self) -> PathBuf {
        self.cache_dir.join("aot")
    }

    /// L2 OS Sandbox kernel & distro image cache directory (`<cache_dir>/os-images`).
    pub fn os_image_cache_dir(&self) -> PathBuf {
        self.cache_dir.join("os-images")
    }

    /// L2 OS Sandbox sparse swap backing directory (`<cache_dir>/os-images/swap`), matching
    /// `WasmOsSandbox::new` (`effective_swap_cache_dir(&os_image_cache_dir)`).
    pub fn os_swap_cache_dir(&self) -> PathBuf {
        self.os_image_cache_dir().join("swap")
    }

    /// L2 OS Sandbox precompiled AOT pack directory (`<cache_dir>/os-images/aot-packs`),
    /// matching `WasmOsSandbox::aot_pack_registry`.
    pub fn os_aot_pack_dir(&self) -> PathBuf {
        self.os_image_cache_dir().join("aot-packs")
    }

    /// L2 OS Sandbox durable persistent overlay disk path (`<data_dir>/os/<distro>-data.img`).
    pub fn os_data_disk_path(&self, distro: &str) -> PathBuf {
        resolve_os_data_disk_path(distro, Some(&self.data_dir))
    }
}

/// Expand leading `~`, `~/` (and `~\` on Windows) using `HOME` on Unix and `USERPROFILE` on Windows.
pub fn expand_tilde(path: &Path) -> PathBuf {
    let Some(raw) = path.to_str() else {
        return path.to_path_buf();
    };
    expand_tilde_with(raw, |k| std::env::var(k).ok(), cfg!(unix))
}

/// Deterministic tilde expansion helper parameterized by env lookup and platform flag.
pub fn expand_tilde_with<F>(raw: &str, get_env: F, is_unix: bool) -> PathBuf
where
    F: Fn(&str) -> Option<String>,
{
    let trimmed_raw = raw.trim();
    let rest = if trimmed_raw == "~" {
        Some("")
    } else if is_unix {
        trimmed_raw.strip_prefix("~/")
    } else {
        trimmed_raw
            .strip_prefix("~/")
            .or_else(|| trimmed_raw.strip_prefix("~\\"))
    };
    if let Some(sub) = rest {
        let home_key = if is_unix { "HOME" } else { "USERPROFILE" };
        if let Some(home) = get_env(home_key) {
            let home_trimmed = home.trim();
            if !home_trimmed.is_empty() {
                let base = PathBuf::from(home_trimmed);
                let trimmed = if is_unix {
                    sub.trim_start_matches('/')
                } else {
                    sub.trim_start_matches(['/', '\\'])
                };
                if trimmed.is_empty() {
                    return base;
                }
                let has_windows_drive_prefix = !is_unix
                    && trimmed.len() >= 2
                    && trimmed.as_bytes()[0].is_ascii_alphabetic()
                    && trimmed.as_bytes()[1] == b':';
                if !has_windows_drive_prefix
                    && matches!(
                        Path::new(trimmed).components().next(),
                        None | Some(Component::Normal(_))
                    )
                {
                    return base.join(trimmed);
                }
            }
        }
    }
    PathBuf::from(trimmed_raw)
}

fn temp_nanocell_root(is_unix: bool) -> PathBuf {
    if is_unix {
        #[cfg(unix)]
        {
            // SAFETY: `libc::geteuid` is an infallible POSIX syscall with no preconditions.
            let uid = unsafe { libc::geteuid() };
            return std::env::temp_dir().join(format!("nanocell-{uid}"));
        }
    }
    std::env::temp_dir().join("nanocell")
}

fn has_non_empty_path(path: &Path) -> bool {
    match path.to_str() {
        Some(s) => !s.trim().is_empty(),
        None => !path.as_os_str().is_empty(),
    }
}

fn non_empty_path(path: Option<&Path>) -> Option<PathBuf> {
    let p = path?;
    if !has_non_empty_path(p) {
        return None;
    }
    Some(expand_tilde(p))
}

fn non_empty_path_with<F>(path: Option<&Path>, get_env: &F, is_unix: bool) -> Option<PathBuf>
where
    F: Fn(&str) -> Option<String>,
{
    let p = path?;
    let Some(s) = p.to_str() else {
        return (!p.as_os_str().is_empty()).then(|| p.to_path_buf());
    };
    let trimmed = s.trim();
    if trimmed.is_empty() {
        return None;
    }
    Some(expand_tilde_with(trimmed, get_env, is_unix))
}

fn non_empty_env_path<F>(key: &str, get_env: &F, is_unix: bool) -> Option<PathBuf>
where
    F: Fn(&str) -> Option<String>,
{
    let v = get_env(key)?;
    let t = v.trim();
    if t.is_empty() {
        return None;
    }
    Some(expand_tilde_with(t, get_env, is_unix))
}

/// Resolve all 4 unified host storage directories (`config_dir`, `data_dir`, `state_dir`,
/// `cache_dir`) from an optional [`NanocellStorageConfig`] and current process environment.
pub fn resolve_storage_paths(input: Option<&NanocellStorageConfig>) -> NanocellStoragePaths {
    resolve_storage_paths_with(input, |k| std::env::var(k).ok(), cfg!(unix))
}

/// Deterministic variant of [`resolve_storage_paths`] parameterized by env lookup and platform flag.
pub fn resolve_storage_paths_with<F>(
    input: Option<&NanocellStorageConfig>,
    get_env: F,
    is_unix: bool,
) -> NanocellStoragePaths
where
    F: Fn(&str) -> Option<String>,
{
    let explicit_root = input.and_then(|i| non_empty_path_with(i.root_dir.as_deref(), &get_env, is_unix));
    let env_root = non_empty_env_path(ENV_ROOT_DIR, &get_env, is_unix);

    let config_dir = input
        .and_then(|i| non_empty_path_with(i.config_dir.as_deref(), &get_env, is_unix))
        .or_else(|| explicit_root.as_ref().map(|r| r.join("config")))
        .unwrap_or_else(|| resolve_config_dir_with(&get_env, is_unix, env_root.as_deref()));

    let data_dir = input
        .and_then(|i| non_empty_path_with(i.data_dir.as_deref(), &get_env, is_unix))
        .or_else(|| explicit_root.as_ref().map(|r| r.join("data")))
        .unwrap_or_else(|| resolve_data_dir_with(&get_env, is_unix, env_root.as_deref()));

    let state_dir = input
        .and_then(|i| non_empty_path_with(i.state_dir.as_deref(), &get_env, is_unix))
        .or_else(|| explicit_root.as_ref().map(|r| r.join("state")))
        .unwrap_or_else(|| resolve_state_dir_with(&get_env, is_unix, env_root.as_deref()));

    let cache_dir = input
        .and_then(|i| non_empty_path_with(i.cache_dir.as_deref(), &get_env, is_unix))
        .or_else(|| explicit_root.as_ref().map(|r| r.join("cache")))
        .unwrap_or_else(|| resolve_cache_dir_with(&get_env, is_unix, env_root.as_deref()));

    NanocellStoragePaths {
        config_dir,
        data_dir,
        state_dir,
        cache_dir,
    }
}

/// Resolve the user configuration directory (`NANOCELL_CONFIG_DIR` > `NANOCELL_ROOT_DIR/config` >
/// `NANOCELL_HOME` > `XDG_CONFIG_HOME/nanocell` > `%APPDATA%\nanocell\config` on Windows >
/// `~/.config/nanocell`).
pub fn resolve_config_dir(explicit: Option<&Path>) -> PathBuf {
    if let Some(dir) = non_empty_path(explicit) {
        return dir;
    }
    let get_env = |k: &str| std::env::var(k).ok();
    let env_root = non_empty_env_path(ENV_ROOT_DIR, &get_env, cfg!(unix));
    resolve_config_dir_with(&get_env, cfg!(unix), env_root.as_deref())
}

fn resolve_config_dir_with<F>(get_env: &F, is_unix: bool, env_root: Option<&Path>) -> PathBuf
where
    F: Fn(&str) -> Option<String>,
{
    if let Some(p) = non_empty_env_path(ENV_CONFIG_DIR, get_env, is_unix) {
        return p;
    }
    if let Some(r) = env_root {
        return r.join("config");
    }
    if let Some(p) = non_empty_env_path(ENV_HOME, get_env, is_unix) {
        return p;
    }
    if let Some(p) = non_empty_env_path("XDG_CONFIG_HOME", get_env, is_unix) {
        return p.join("nanocell");
    }
    if is_unix {
        if let Some(h) = get_env("HOME") {
            let t = h.trim();
            if !t.is_empty() {
                return PathBuf::from(t).join(".config").join("nanocell");
            }
        }
    } else {
        if let Some(ad) = get_env("APPDATA") {
            let t = ad.trim();
            if !t.is_empty() {
                return PathBuf::from(t).join("nanocell").join("config");
            }
        }
        if let Some(lad) = get_env("LOCALAPPDATA") {
            let t = lad.trim();
            if !t.is_empty() {
                return PathBuf::from(t).join("nanocell").join("config");
            }
        }
        if let Some(up) = get_env("USERPROFILE") {
            let t = up.trim();
            if !t.is_empty() {
                return PathBuf::from(t).join(".config").join("nanocell");
            }
        }
    }
    temp_nanocell_root(is_unix).join("config")
}

/// Resolve the runtime state directory (`NANOCELL_STATE_DIR` > `NANOCELL_ROOT_DIR/state` >
/// `NANOCELL_HOME` > `XDG_STATE_HOME/nanocell` > `%LOCALAPPDATA%\nanocell\state` on Windows >
/// `~/.local/state/nanocell`).
pub fn resolve_state_dir(explicit: Option<&Path>) -> PathBuf {
    if let Some(dir) = non_empty_path(explicit) {
        return dir;
    }
    let get_env = |k: &str| std::env::var(k).ok();
    let env_root = non_empty_env_path(ENV_ROOT_DIR, &get_env, cfg!(unix));
    resolve_state_dir_with(&get_env, cfg!(unix), env_root.as_deref())
}

fn resolve_state_dir_with<F>(get_env: &F, is_unix: bool, env_root: Option<&Path>) -> PathBuf
where
    F: Fn(&str) -> Option<String>,
{
    if let Some(p) = non_empty_env_path(ENV_STATE_DIR, get_env, is_unix) {
        return p;
    }
    if let Some(r) = env_root {
        return r.join("state");
    }
    if let Some(p) = non_empty_env_path(ENV_HOME, get_env, is_unix) {
        return p;
    }
    if let Some(p) = non_empty_env_path("XDG_STATE_HOME", get_env, is_unix) {
        return p.join("nanocell");
    }
    if is_unix {
        if let Some(h) = get_env("HOME") {
            let t = h.trim();
            if !t.is_empty() {
                return PathBuf::from(t)
                    .join(".local")
                    .join("state")
                    .join("nanocell");
            }
        }
    } else {
        if let Some(lad) = get_env("LOCALAPPDATA") {
            let t = lad.trim();
            if !t.is_empty() {
                return PathBuf::from(t).join("nanocell").join("state");
            }
        }
        if let Some(up) = get_env("USERPROFILE") {
            let t = up.trim();
            if !t.is_empty() {
                return PathBuf::from(t)
                    .join(".local")
                    .join("state")
                    .join("nanocell");
            }
        }
    }
    temp_nanocell_root(is_unix).join("state")
}

/// Resolve the default host cache directory for Nanocell (`NANOCELL_CACHE_DIR` >
/// `NANOCELL_ROOT_DIR/cache` > `XDG_CACHE_HOME/nanocell` > `%LOCALAPPDATA%\nanocell\cache` on
/// Windows > `~/.cache/nanocell`).
pub fn resolve_cache_dir(explicit: Option<&Path>) -> PathBuf {
    if let Some(dir) = non_empty_path(explicit) {
        return dir;
    }
    let get_env = |k: &str| std::env::var(k).ok();
    let env_root = non_empty_env_path(ENV_ROOT_DIR, &get_env, cfg!(unix));
    resolve_cache_dir_with(&get_env, cfg!(unix), env_root.as_deref())
}

/// Resolve the default host cache directory using custom env lookup, returning `None` when
/// no env or home directory is configured (allowing callers like `AotCache` to supply their
/// own temp fallback).
pub fn resolve_cache_dir_opt<F>(get_env: F, is_unix: bool) -> Option<PathBuf>
where
    F: Fn(&str) -> Option<String>,
{
    let env_root = non_empty_env_path(ENV_ROOT_DIR, &get_env, is_unix);
    resolve_cache_dir_opt_inner(&get_env, is_unix, env_root.as_deref())
}

fn resolve_cache_dir_opt_inner<F>(
    get_env: &F,
    is_unix: bool,
    env_root: Option<&Path>,
) -> Option<PathBuf>
where
    F: Fn(&str) -> Option<String>,
{
    if let Some(p) = non_empty_env_path(ENV_CACHE_DIR, get_env, is_unix) {
        return Some(p);
    }
    if let Some(r) = env_root {
        return Some(r.join("cache"));
    }
    if let Some(p) = non_empty_env_path("XDG_CACHE_HOME", get_env, is_unix) {
        return Some(p.join("nanocell"));
    }
    if is_unix {
        if let Some(h) = get_env("HOME") {
            let t = h.trim();
            if !t.is_empty() {
                return Some(PathBuf::from(t).join(".cache").join("nanocell"));
            }
        }
    } else {
        if let Some(lad) = get_env("LOCALAPPDATA") {
            let t = lad.trim();
            if !t.is_empty() {
                return Some(PathBuf::from(t).join("nanocell").join("cache"));
            }
        }
        if let Some(up) = get_env("USERPROFILE") {
            let t = up.trim();
            if !t.is_empty() {
                return Some(PathBuf::from(t).join(".cache").join("nanocell"));
            }
        }
    }
    None
}

fn resolve_cache_dir_with<F>(get_env: &F, is_unix: bool, env_root: Option<&Path>) -> PathBuf
where
    F: Fn(&str) -> Option<String>,
{
    resolve_cache_dir_opt_inner(get_env, is_unix, env_root)
        .unwrap_or_else(|| temp_nanocell_root(is_unix).join("cache"))
}

/// Resolve the default durable host data directory for Nanocell (`NANOCELL_DATA_DIR` >
/// `NANOCELL_ROOT_DIR/data` > `NANOCELL_HOME` > `XDG_DATA_HOME/nanocell` >
/// `%LOCALAPPDATA%\nanocell\data` on Windows > `~/.local/share/nanocell`).
pub fn resolve_data_dir(explicit: Option<&Path>) -> PathBuf {
    if let Some(dir) = non_empty_path(explicit) {
        return dir;
    }
    let get_env = |k: &str| std::env::var(k).ok();
    let env_root = non_empty_env_path(ENV_ROOT_DIR, &get_env, cfg!(unix));
    resolve_data_dir_with(&get_env, cfg!(unix), env_root.as_deref())
}

fn resolve_data_dir_with<F>(get_env: &F, is_unix: bool, env_root: Option<&Path>) -> PathBuf
where
    F: Fn(&str) -> Option<String>,
{
    if let Some(p) = non_empty_env_path(ENV_DATA_DIR, get_env, is_unix) {
        return p;
    }
    if let Some(r) = env_root {
        return r.join("data");
    }
    if let Some(p) = non_empty_env_path(ENV_HOME, get_env, is_unix) {
        return p;
    }
    if let Some(p) = non_empty_env_path("XDG_DATA_HOME", get_env, is_unix) {
        return p.join("nanocell");
    }
    if is_unix {
        if let Some(h) = get_env("HOME") {
            let t = h.trim();
            if !t.is_empty() {
                return PathBuf::from(t)
                    .join(".local")
                    .join("share")
                    .join("nanocell");
            }
        }
    } else {
        if let Some(lad) = get_env("LOCALAPPDATA") {
            let t = lad.trim();
            if !t.is_empty() {
                return PathBuf::from(t).join("nanocell").join("data");
            }
        }
        if let Some(up) = get_env("USERPROFILE") {
            let t = up.trim();
            if !t.is_empty() {
                return PathBuf::from(t)
                    .join(".local")
                    .join("share")
                    .join("nanocell");
            }
        }
    }
    temp_nanocell_root(is_unix).join("data")
}

/// Resolve the OS Sandbox image cache directory (`<cacheDir>/os-images`).
pub fn resolve_os_image_cache_dir(
    explicit_distro_cache: Option<&Path>,
    explicit_cache_dir: Option<&Path>,
) -> PathBuf {
    if let Some(dir) = non_empty_path(explicit_distro_cache) {
        return dir;
    }
    resolve_cache_dir(explicit_cache_dir).join("os-images")
}

/// Resolve the durable persistent overlay disk path (`<dataDir>/os/<distro>-data.img`).
pub fn resolve_os_data_disk_path(distro: &str, explicit_data_dir: Option<&Path>) -> PathBuf {
    let raw_trimmed = distro.trim();
    let safe_distro: String = raw_trimmed
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c.to_ascii_lowercase()
            } else {
                '_'
            }
        })
        .collect();
    let name = if safe_distro.is_empty() {
        "debian".to_string()
    } else if safe_distro.len() > 64 {
        let digest = Sha256::digest(raw_trimmed.as_bytes());
        format!(
            "{}_{:02x}{:02x}{:02x}{:02x}",
            &safe_distro[..55],
            digest[0],
            digest[1],
            digest[2],
            digest[3]
        )
    } else {
        safe_distro
    };
    resolve_data_dir(explicit_data_dir)
        .join("os")
        .join(format!("{name}-data.img"))
}

/// Resolve the effective `nanocell.toml` / `config.toml` file path, aligned with
/// `@nanocell/core`'s `resolveNanocellConfigPath`:
///
/// 1. Explicit `explicit_path` (error if missing)
/// 2. `NANOCELL_CONFIG` environment variable (error if missing)
/// 3. `<cwd>/nanocell.toml` (optional, if a regular file)
/// 4. `<storage.config_dir>/config.toml` (optional, if a regular file)
pub fn resolve_config_file_path(
    explicit_path: Option<&Path>,
    cwd: &Path,
    storage: Option<&NanocellStorageConfig>,
) -> io::Result<Option<PathBuf>> {
    resolve_config_file_path_with(
        explicit_path,
        cwd,
        storage,
        |k| std::env::var(k).ok(),
        cfg!(unix),
    )
}

fn resolve_config_file_path_with<F>(
    explicit_path: Option<&Path>,
    cwd: &Path,
    storage: Option<&NanocellStorageConfig>,
    get_env: F,
    is_unix: bool,
) -> io::Result<Option<PathBuf>>
where
    F: Fn(&str) -> Option<String>,
{
    if let Some(raw) = non_empty_path_with(explicit_path, &get_env, is_unix) {
        let candidate = if raw.is_absolute() {
            raw
        } else {
            cwd.join(raw)
        };
        if !candidate.is_file() {
            return Err(io::Error::new(
                io::ErrorKind::NotFound,
                format!("Nanocell config file not found: '{}'", candidate.display()),
            ));
        }
        return Ok(Some(candidate));
    }

    if let Some(env_raw) = non_empty_env_path(ENV_CONFIG_FILE, &get_env, is_unix) {
        let candidate = if env_raw.is_absolute() {
            env_raw
        } else {
            cwd.join(env_raw)
        };
        if !candidate.is_file() {
            return Err(io::Error::new(
                io::ErrorKind::NotFound,
                format!("NANOCELL_CONFIG file not found: '{}'", candidate.display()),
            ));
        }
        return Ok(Some(candidate));
    }

    let local_toml = cwd.join("nanocell.toml");
    if local_toml.is_file() {
        return Ok(Some(local_toml));
    }

    let paths = resolve_storage_paths_with(storage, get_env, is_unix);
    let user_toml = paths.config_file();
    if user_toml.is_file() {
        return Ok(Some(user_toml));
    }

    Ok(None)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    #[test]
    fn resolves_windows_and_unix_storage_precedence() {
        let mut env_win = HashMap::new();
        env_win.insert("APPDATA", r"C:\Users\dev\AppData\Roaming");
        env_win.insert("LOCALAPPDATA", r"C:\Users\dev\AppData\Local");
        env_win.insert("USERPROFILE", r"C:\Users\dev");

        let win_paths = resolve_storage_paths_with(
            None,
            |k| env_win.get(k).map(|s| (*s).to_string()),
            false,
        );
        assert_eq!(
            win_paths.config_dir,
            PathBuf::from(r"C:\Users\dev\AppData\Roaming")
                .join("nanocell")
                .join("config")
        );
        assert_eq!(
            win_paths.data_dir,
            PathBuf::from(r"C:\Users\dev\AppData\Local")
                .join("nanocell")
                .join("data")
        );
        assert_eq!(
            win_paths.state_dir,
            PathBuf::from(r"C:\Users\dev\AppData\Local")
                .join("nanocell")
                .join("state")
        );
        assert_eq!(
            win_paths.cache_dir,
            PathBuf::from(r"C:\Users\dev\AppData\Local")
                .join("nanocell")
                .join("cache")
        );

        // Single-root `NANOCELL_ROOT_DIR` unifies all 4 slots on Windows & Unix.
        env_win.insert("NANOCELL_ROOT_DIR", r"D:\nanocell-root");
        let win_root = resolve_storage_paths_with(
            None,
            |k| env_win.get(k).map(|s| (*s).to_string()),
            false,
        );
        assert_eq!(win_root.config_dir, PathBuf::from(r"D:\nanocell-root").join("config"));
        assert_eq!(win_root.data_dir, PathBuf::from(r"D:\nanocell-root").join("data"));
        assert_eq!(win_root.state_dir, PathBuf::from(r"D:\nanocell-root").join("state"));
        assert_eq!(win_root.cache_dir, PathBuf::from(r"D:\nanocell-root").join("cache"));

        // Per-slot env overrides beat NANOCELL_ROOT_DIR, and `~\` expands via USERPROFILE on Windows.
        env_win.insert("NANOCELL_CACHE_DIR", r"~\custom-cache");
        let win_slot = resolve_storage_paths_with(
            None,
            |k| env_win.get(k).map(|s| (*s).to_string()),
            false,
        );
        assert_eq!(win_slot.cache_dir, PathBuf::from(r"C:\Users\dev").join("custom-cache"));
        assert_eq!(win_slot.data_dir, PathBuf::from(r"D:\nanocell-root").join("data"));

        // Explicit `root_dir` in NanocellStorageConfig beats env vars, and explicit slot beats `root_dir`.
        let explicit = NanocellStorageConfig {
            root_dir: Some(PathBuf::from(r"E:\app-root")),
            cache_dir: Some(PathBuf::from(r"F:\fast-ssd")),
            ..NanocellStorageConfig::default()
        };
        let win_explicit = resolve_storage_paths_with(
            Some(&explicit),
            |k| env_win.get(k).map(|s| (*s).to_string()),
            false,
        );
        assert_eq!(win_explicit.config_dir, PathBuf::from(r"E:\app-root").join("config"));
        assert_eq!(win_explicit.data_dir, PathBuf::from(r"E:\app-root").join("data"));
        assert_eq!(win_explicit.state_dir, PathBuf::from(r"E:\app-root").join("state"));
        assert_eq!(win_explicit.cache_dir, PathBuf::from(r"F:\fast-ssd"));

        // Unix XDG defaults.
        let mut env_unix = HashMap::new();
        env_unix.insert("HOME", "/home/alice");
        env_unix.insert("XDG_CONFIG_HOME", "/etc/alice-cfg");
        env_unix.insert("XDG_CACHE_HOME", "/var/cache/alice");
        let unix_paths = resolve_storage_paths_with(
            None,
            |k| env_unix.get(k).map(|s| (*s).to_string()),
            true,
        );
        assert_eq!(unix_paths.config_dir, PathBuf::from("/etc/alice-cfg").join("nanocell"));
        assert_eq!(unix_paths.cache_dir, PathBuf::from("/var/cache/alice").join("nanocell"));
        assert_eq!(
            unix_paths.data_dir,
            PathBuf::from("/home/alice").join(".local").join("share").join("nanocell")
        );
        assert_eq!(
            unix_paths.state_dir,
            PathBuf::from("/home/alice").join(".local").join("state").join("nanocell")
        );

        // Unix must not strip `~\`, and long custom distro names stay bounded in length.
        assert_eq!(
            expand_tilde_with(r"~\literal", |_| Some("/home/alice".to_string()), true),
            PathBuf::from(r"~\literal")
        );
        let long_distro = format!("/very/long/path/{}/custom.erofs", "a".repeat(200));
        let disk = resolve_os_data_disk_path(&long_distro, Some(Path::new("/tmp/data")));
        let fname = disk.file_name().unwrap().to_string_lossy();
        assert!(fname.len() < 96, "filename too long: {fname}");
    }

    #[test]
    fn expand_tilde_strips_repeated_separators_and_rejects_drive_prefix() {
        let unix_home = |k: &str| (k == "HOME").then(|| "/home/alice".to_string());
        assert_eq!(
            expand_tilde_with("~//cache", unix_home, true),
            PathBuf::from("/home/alice/cache")
        );
        assert_eq!(
            expand_tilde_with("~///a/b", unix_home, true),
            PathBuf::from("/home/alice/a/b")
        );
        assert_eq!(
            expand_tilde_with("~///", unix_home, true),
            PathBuf::from("/home/alice")
        );

        let win_home = |k: &str| (k == "USERPROFILE").then(|| r"C:\Users\dev".to_string());
        assert_eq!(
            expand_tilde_with("~//cache", win_home, false),
            PathBuf::from(r"C:\Users\dev").join("cache")
        );
        assert_eq!(
            expand_tilde_with(r"~\\\a\b", win_home, false),
            PathBuf::from(r"C:\Users\dev").join(r"a\b")
        );
        assert_eq!(
            expand_tilde_with(r"~/C:\Windows", win_home, false),
            PathBuf::from(r"~/C:\Windows")
        );
        assert_eq!(
            expand_tilde_with(r"~\D:foo", win_home, false),
            PathBuf::from(r"~\D:foo")
        );
    }

    #[test]
    fn storage_config_merge_and_config_file_precedence() {
        let base = NanocellStorageConfig {
            root_dir: Some(PathBuf::from("/base-root")),
            cache_dir: Some(PathBuf::from("/base-cache")),
            ..NanocellStorageConfig::default()
        };
        let slot_override = NanocellStorageConfig {
            root_dir: Some(PathBuf::from("   ")),
            cache_dir: Some(PathBuf::from("")),
            data_dir: Some(PathBuf::from("/custom-data")),
            ..NanocellStorageConfig::default()
        };
        let merged_slot = NanocellStorageConfig::merge(Some(&base), Some(&slot_override)).unwrap();
        assert_eq!(merged_slot.root_dir, Some(PathBuf::from("/base-root")));
        assert_eq!(merged_slot.cache_dir, Some(PathBuf::from("/base-cache")));
        assert_eq!(merged_slot.data_dir, Some(PathBuf::from("/custom-data")));

        let resolved_derived = resolve_storage_paths_with(Some(&merged_slot), |_| None, true);
        assert_eq!(
            resolved_derived.os_swap_cache_dir(),
            PathBuf::from("/base-cache").join("os-images").join("swap")
        );
        assert_eq!(
            resolved_derived.os_aot_pack_dir(),
            PathBuf::from("/base-cache").join("os-images").join("aot-packs")
        );

        let root_override = NanocellStorageConfig::from_root("/override-root");
        let merged_root = NanocellStorageConfig::merge(Some(&base), Some(&root_override)).unwrap();
        assert_eq!(merged_root.root_dir, Some(PathBuf::from("/override-root")));
        assert_eq!(merged_root.cache_dir, None);

        // Config file resolution precedence: explicit > NANOCELL_CONFIG > ./nanocell.toml > <configDir>/config.toml
        let tmp = std::env::temp_dir().join(format!(
            "nanocell-cfg-path-test-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        let cwd = tmp.join("project");
        let root = tmp.join("root");
        let cfg_dir = root.join("config");
        std::fs::create_dir_all(&cwd).unwrap();
        std::fs::create_dir_all(&cfg_dir).unwrap();

        let storage = NanocellStorageConfig::from_root(&root);
        let user_toml = cfg_dir.join("config.toml");
        std::fs::write(&user_toml, "sandbox = \"user\"\n").unwrap();
        assert_eq!(
            resolve_config_file_path_with(None, &cwd, Some(&storage), |_| None, true).unwrap(),
            Some(user_toml.clone())
        );

        let local_toml = cwd.join("nanocell.toml");
        std::fs::write(&local_toml, "sandbox = \"local\"\n").unwrap();
        assert_eq!(
            resolve_config_file_path_with(None, &cwd, Some(&storage), |_| None, true).unwrap(),
            Some(local_toml.clone())
        );

        let env_toml = tmp.join("env.toml");
        std::fs::write(&env_toml, "sandbox = \"env\"\n").unwrap();
        assert_eq!(
            resolve_config_file_path_with(
                None,
                &cwd,
                Some(&storage),
                |k| (k == ENV_CONFIG_FILE).then(|| env_toml.to_string_lossy().into_owned()),
                true
            )
            .unwrap(),
            Some(env_toml.clone())
        );

        let missing = tmp.join("does-not-exist.toml");
        assert!(
            resolve_config_file_path_with(Some(&missing), &cwd, Some(&storage), |_| None, true)
                .is_err()
        );

        let _ = std::fs::remove_dir_all(&tmp);
    }
}
