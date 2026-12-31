// SPDX-License-Identifier: MIT
// Copyright (C) 2026 nanocell-labs
//! Content-addressed `.kwbin` persistent disk cache for Phase 2 direct `KWIR` native JIT
//! artifacts (`kwemu-clif`).
//!
//! Layout:
//!   `<effective_root>/kwir-cache/<isa_abi_tag>/<wire_sha256_hex>.kwbin`
//!
//! Envelope format (little-endian):
//!   - `[0..4]`   Magic: `b"KWBN"`
//!   - `[4..8]`   Format version: `u32` (`1`)
//!   - `[8..12]`  Payload length: `u32`
//!   - `[12..16]` Flags: `u32` (bit 0 = [`KWBIN_FLAG_TIER1`])
//!   - `[16..16+N]` Opaque serialized `kwemu-clif` relocatable code artifact
//!   - `[16+N..48+N]` Trailing `SHA-256(header || payload)` integrity checksum
//!
//! Every file is created privately (`0600` on Unix) via atomic temp-file rename, verified
//! on load with `O_NOFOLLOW` + owner/mode checks + full SHA-256 integrity validation, and
//! self-healed (deleted immediately) on any corruption.

use std::fs;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU8, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

use kwemu_clif::{
    CanonicalKwirMeta, FLAG_RO_SEALED, KWIR_VERSION_V2, RelocatableKwirArtifact,
    feed_canonical_kwir_bytes,
};
use rustc_hash::{FxHashMap, FxHashSet};
use sha2::{Digest, Sha256};

use crate::paths::{expand_tilde, resolve_os_image_cache_dir};
use crate::wasm_os::sync_util::{
    bytes_to_hex, condvar_wait_timeout, create_private_tempfile_for, hex_decode_32,
    lock_or_recover, open_private_read_file, set_utility_qos_self, write_atomic_private,
};

/// Optional env var to independently disable `.kwbin` disk persistence (`0|off|false|none`).
#[allow(dead_code)]
pub const ENV_KWIR_DISK_CACHE: &str = "NANOCELL_KWIR_DISK_CACHE";

/// Optional env var overriding the per-ISA `.kwbin` disk cache byte budget (default `128 MiB`).
#[allow(dead_code)]
pub const ENV_KWIR_DISK_CACHE_MAX_BYTES: &str = "NANOCELL_KWIR_DISK_CACHE_MAX_BYTES";

/// Flag bit indicating the `.kwbin` payload was compiled at Tier-1 (`OptLevel::Speed`).
///
/// Tier-1 writes atomically replace any existing Tier-0 (`flags = 0`) entry for the same
/// `(isa_abi_tag, wire_sha256)`, whereas Tier-0 writes skip when a file already exists.
pub(crate) const KWBIN_FLAG_TIER1: u32 = 1 << 0;

pub(super) const DEFAULT_KWIR_DISK_MAX_BYTES: usize = 128 * 1024 * 1024;
pub(super) const DEFAULT_KWIR_DISK_MAX_FILES: usize = 8192;
pub(super) const MAX_KWBIN_ENTRY_BYTES: usize = 16 * 1024 * 1024;

const KWIR_DISK_PRUNE_INTERVAL: u64 = 64;
const ASYNC_KWBIN_WRITER_CAP: usize = 512;

const KWBIN_MAGIC: &[u8; 4] = b"KWBN";
const KWBIN_FORMAT_VERSION: u32 = 1;
const KWBIN_HEADER_LEN: usize = 16;
const KWBIN_TRAILER_LEN: usize = 32;
const KWBIN_OVERHEAD_LEN: usize = KWBIN_HEADER_LEN + KWBIN_TRAILER_LEN;
const MAX_KWBIN_PAYLOAD_BYTES: usize = MAX_KWBIN_ENTRY_BYTES - KWBIN_OVERHEAD_LEN;
const MAX_ISA_ABI_TAG_LEN: usize = 128;

/// Verified `.kwbin` artifact payload loaded from disk.
#[allow(dead_code)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct LoadedKwbin {
    pub(crate) flags: u32,
    pub(crate) payload: Vec<u8>,
}

/// Verified `.kwbin` `RelocatableKwirArtifact` loaded from disk without copying the payload buffer.
pub(crate) struct LoadedKwbinArtifact {
    pub(crate) flags: u32,
    pub(crate) artifact: RelocatableKwirArtifact,
}

/// Process-wide telemetry counters for the `.kwbin` disk cache.
#[allow(dead_code)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct KwirDiskCacheStats {
    pub(crate) hits: u64,
    pub(crate) misses: u64,
    pub(crate) persisted: u64,
    pub(crate) corrupt_healed: u64,
    pub(crate) evictions: u64,
}

struct KwirDiskCacheCounters {
    hits: AtomicU64,
    misses: AtomicU64,
    persisted: AtomicU64,
    corrupt_healed: AtomicU64,
    evictions: AtomicU64,
}

static KWIR_DISK_STATS: KwirDiskCacheCounters = KwirDiskCacheCounters {
    hits: AtomicU64::new(0),
    misses: AtomicU64::new(0),
    persisted: AtomicU64::new(0),
    corrupt_healed: AtomicU64::new(0),
    evictions: AtomicU64::new(0),
};

static KWIR_DISK_WRITES_SINCE_PRUNE: AtomicU64 = AtomicU64::new(0);

const DISK_CACHE_FAST_UNINIT: u8 = 0;
const DISK_CACHE_FAST_DISABLED: u8 = 1;
const DISK_CACHE_FAST_ENABLED: u8 = 2;

/// Lock-free mirror of whether `.kwbin` disk caching is currently enabled
/// (`0 = Uninit`, `1 = Disabled`, `2 = Enabled`).
static KWIR_DISK_CACHE_ENABLED_FAST: AtomicU8 = AtomicU8::new(DISK_CACHE_FAST_UNINIT);

const DISK_CACHE_DIR_UNKNOWN: u8 = 0;
const DISK_CACHE_DIR_EMPTY: u8 = 1;
const DISK_CACHE_DIR_NON_EMPTY: u8 = 2;

/// Lock-free conservative mirror of whether the active `.kwbin` cache root may
/// contain any `.kwbin` files across any ISA tag
/// (`0 = Unknown`, `1 = ConfirmedEmptyForAllTags`, `2 = MayHaveEntries`).
static KWIR_DISK_CACHE_DIR_STATE: AtomicU8 = AtomicU8::new(DISK_CACHE_DIR_UNKNOWN);

#[inline]
fn is_disable_token(val: &str) -> bool {
    val.eq_ignore_ascii_case("0")
        || val.eq_ignore_ascii_case("off")
        || val.eq_ignore_ascii_case("false")
        || val.eq_ignore_ascii_case("none")
}

fn kwir_disk_cache_env_disabled() -> bool {
    static DISABLED: OnceLock<bool> = OnceLock::new();
    *DISABLED.get_or_init(|| {
        std::env::var(ENV_KWIR_DISK_CACHE)
            .ok()
            .as_deref()
            .map(str::trim)
            .is_some_and(is_disable_token)
    })
}

type IsaDirIndex = FxHashMap<String, FxHashSet<[u8; 32]>>;

enum DirIndexLookup {
    Disabled,
    Miss,
    Present(PathBuf),
}

fn scan_kwir_cache_dir(dir: &Path) -> FxHashSet<[u8; 32]> {
    let mut hashes = FxHashSet::default();
    let Ok(entries) = fs::read_dir(dir) else {
        // Directory missing (`NotFound`) or unreadable -> empty index so subsequent
        // cold misses return in 0 syscalls without repeating `read_dir`/`open`.
        return hashes;
    };
    for ent in entries.flatten() {
        let fname_os = ent.file_name();
        let Some(fname) = fname_os.to_str() else {
            continue;
        };
        if let Some(hex) = fname.strip_suffix(".kwbin")
            && let Some(hash) = hex_decode_32(hex)
        {
            hashes.insert(hash);
        }
    }
    hashes
}

fn kwir_cache_root_has_other_tag_entries(root: &Path, scanned_tag: &str) -> bool {
    let cache_dir = root.join("kwir-cache");
    let Ok(entries) = fs::read_dir(&cache_dir) else {
        return false;
    };
    for ent in entries.flatten() {
        let fname = ent.file_name();
        if fname.to_str() == Some(scanned_tag) {
            continue;
        }
        let path = ent.path();
        if path.is_dir() && !scan_kwir_cache_dir(&path).is_empty() {
            return true;
        }
    }
    false
}

#[derive(Default)]
struct KwirDiskCacheManager {
    configured_root: Option<PathBuf>,
    explicitly_disabled: bool,
    /// Lazy per-`(cache_root, isa_abi_tag)` directory index of existing `.kwbin` hashes.
    /// Populated once via `fs::read_dir` on first lookup so cold disk misses return `None`
    /// with 0 syscalls, 0 `bytes_to_hex`, and 0 `PathBuf::join` allocations.
    dir_index: FxHashMap<PathBuf, IsaDirIndex>,
}

impl KwirDiskCacheManager {
    fn resolve_root_ref(&mut self) -> Option<&Path> {
        if kwir_disk_cache_env_disabled() {
            self.explicitly_disabled = true;
            KWIR_DISK_CACHE_ENABLED_FAST.store(DISK_CACHE_FAST_DISABLED, Ordering::Release);
            return None;
        }
        if self.explicitly_disabled {
            KWIR_DISK_CACHE_ENABLED_FAST.store(DISK_CACHE_FAST_DISABLED, Ordering::Release);
            return None;
        }
        if self.configured_root.is_some() {
            KWIR_DISK_CACHE_ENABLED_FAST.store(DISK_CACHE_FAST_ENABLED, Ordering::Release);
            return self.configured_root.as_deref();
        }
        if let Ok(raw) = std::env::var("NANOCELL_JIT_CACHE_DIR") {
            let trimmed = raw.trim();
            if is_disable_token(trimmed) {
                self.explicitly_disabled = true;
                KWIR_DISK_CACHE_ENABLED_FAST.store(DISK_CACHE_FAST_DISABLED, Ordering::Release);
                return None;
            }
            if !trimmed.is_empty() {
                let root = expand_tilde(Path::new(trimmed));
                self.configured_root = Some(root);
                KWIR_DISK_CACHE_ENABLED_FAST.store(DISK_CACHE_FAST_ENABLED, Ordering::Release);
                return self.configured_root.as_deref();
            }
        }
        #[cfg(not(test))]
        {
            let root = resolve_os_image_cache_dir(None, None);
            self.configured_root = Some(root);
            KWIR_DISK_CACHE_ENABLED_FAST.store(DISK_CACHE_FAST_ENABLED, Ordering::Release);
            self.configured_root.as_deref()
        }
        #[cfg(test)]
        {
            // Keep unit tests isolated unless explicitly configured via `configure_kwir_disk_cache`.
            let _ = resolve_os_image_cache_dir;
            KWIR_DISK_CACHE_ENABLED_FAST.store(DISK_CACHE_FAST_DISABLED, Ordering::Release);
            None
        }
    }

    fn resolve_root(&mut self) -> Option<PathBuf> {
        self.resolve_root_ref().map(Path::to_path_buf)
    }

    fn lookup_indexed_root(&mut self, tag: &str, wire_sha256: &[u8; 32]) -> DirIndexLookup {
        if self.resolve_root_ref().is_none() {
            return DirIndexLookup::Disabled;
        }
        let Some(root) = self.configured_root.as_deref() else {
            return DirIndexLookup::Disabled;
        };
        if let Some(set) = self.dir_index.get(root).and_then(|by_tag| by_tag.get(tag)) {
            return if set.contains(wire_sha256) {
                DirIndexLookup::Present(root.to_path_buf())
            } else {
                DirIndexLookup::Miss
            };
        }
        let dir = root.join("kwir-cache").join(tag);
        let hashes = scan_kwir_cache_dir(&dir);
        let hit = hashes.contains(wire_sha256);
        let scanned_empty = hashes.is_empty();
        let root_buf = root.to_path_buf();
        let has_other_indexed_non_empty = self
            .dir_index
            .get(&root_buf)
            .is_some_and(|by_tag| by_tag.values().any(|s| !s.is_empty()));
        self.dir_index
            .entry(root_buf.clone())
            .or_default()
            .insert(tag.to_string(), hashes);
        if !scanned_empty
            || has_other_indexed_non_empty
            || kwir_cache_root_has_other_tag_entries(&root_buf, tag)
        {
            KWIR_DISK_CACHE_DIR_STATE.store(DISK_CACHE_DIR_NON_EMPTY, Ordering::Release);
        } else {
            let _ = KWIR_DISK_CACHE_DIR_STATE.compare_exchange(
                DISK_CACHE_DIR_UNKNOWN,
                DISK_CACHE_DIR_EMPTY,
                Ordering::Release,
                Ordering::Relaxed,
            );
        }
        if hit {
            DirIndexLookup::Present(root_buf)
        } else {
            DirIndexLookup::Miss
        }
    }

    fn note_persisted(&mut self, root: &Path, tag: &str, wire_sha256: [u8; 32]) {
        if self.configured_root.as_deref() == Some(root) {
            KWIR_DISK_CACHE_DIR_STATE.store(DISK_CACHE_DIR_NON_EMPTY, Ordering::Release);
        }
        if let Some(set) = self
            .dir_index
            .get_mut(root)
            .and_then(|by_tag| by_tag.get_mut(tag))
        {
            set.insert(wire_sha256);
        }
    }

    fn remove_indexed_hash(&mut self, root: &Path, tag: &str, wire_sha256: &[u8; 32]) {
        if let Some(set) = self
            .dir_index
            .get_mut(root)
            .and_then(|by_tag| by_tag.get_mut(tag))
        {
            set.remove(wire_sha256);
        }
    }

    fn invalidate_dir(&mut self, root: &Path, tag: &str) {
        if let Some(by_tag) = self.dir_index.get_mut(root) {
            by_tag.remove(tag);
        }
        if self.configured_root.as_deref() == Some(root) {
            KWIR_DISK_CACHE_DIR_STATE.store(DISK_CACHE_DIR_UNKNOWN, Ordering::Release);
        }
    }
}

fn kwir_disk_cache_manager() -> &'static Mutex<KwirDiskCacheManager> {
    static MGR: OnceLock<Mutex<KwirDiskCacheManager>> = OnceLock::new();
    MGR.get_or_init(|| Mutex::new(KwirDiskCacheManager::default()))
}

fn parse_kwir_disk_max_bytes(raw: Option<&str>) -> usize {
    let Some(val) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return DEFAULT_KWIR_DISK_MAX_BYTES;
    };
    val.parse::<usize>()
        .ok()
        .filter(|&n| n > 0)
        .unwrap_or(DEFAULT_KWIR_DISK_MAX_BYTES)
}

fn kwir_disk_max_bytes() -> usize {
    static MAX_BYTES: OnceLock<usize> = OnceLock::new();
    *MAX_BYTES.get_or_init(|| {
        parse_kwir_disk_max_bytes(
            std::env::var(ENV_KWIR_DISK_CACHE_MAX_BYTES).ok().as_deref(),
        )
    })
}

/// Lock-free check whether persistent `.kwbin` disk caching is currently enabled.
///
/// Returns `false` with zero mutexes, zero SHA-256 hashing, and zero filesystem syscalls
/// once initialized.
#[inline]
pub(crate) fn is_kwir_disk_cache_enabled() -> bool {
    match KWIR_DISK_CACHE_ENABLED_FAST.load(Ordering::Relaxed) {
        DISK_CACHE_FAST_DISABLED => false,
        DISK_CACHE_FAST_ENABLED => true,
        _ => {
            let mut mgr = lock_or_recover(kwir_disk_cache_manager());
            mgr.resolve_root_ref().is_some()
        }
    }
}

/// Lock-free conservative check whether the currently configured `.kwbin` cache root
/// may contain any `.kwbin` entries (for any ISA tag).
///
/// Returns `false` ONLY when a directory scan has confirmed 0 `.kwbin` files exist under
/// the active root and no `.kwbin` file has been persisted since — guaranteeing every
/// foreground read probe is a miss without computing SHA-256 or acquiring any lock.
#[inline]
pub(crate) fn kwir_disk_cache_may_have_entries() -> bool {
    KWIR_DISK_CACHE_DIR_STATE.load(Ordering::Relaxed) != DISK_CACHE_DIR_EMPTY
}

/// O(1) header pre-check matching [`canonical_kwir_disk_key`] eligibility without running
/// SHA-256 (`false` for short buffers and non-`ro_sealed` `v2` regions).
#[inline]
pub(crate) fn wire_stream_disk_cache_eligible(wire_bytes: &[u8]) -> bool {
    if wire_bytes.len() < 8 {
        return false;
    }
    let version = u16::from_le_bytes([wire_bytes[4], wire_bytes[5]]);
    let flags = u16::from_le_bytes([wire_bytes[6], wire_bytes[7]]);
    !(version == KWIR_VERSION_V2 && (flags & FLAG_RO_SEALED) == 0)
}

/// Configure the persistent `.kwbin` disk cache root at
/// `<root>/kwir-cache/<isa_abi_tag>/<sha256_hex>.kwbin`.
///
/// Passing `None` (or setting `NANOCELL_KWIR_DISK_CACHE=0|off|false|none`) disables KWIR disk
/// persistence cleanly. Flushes any pending async `.kwbin` writes before switching roots.
pub(crate) fn configure_kwir_disk_cache(root: Option<&Path>) {
    flush_pending_async_kwbin_writes();
    let mut mgr = lock_or_recover(kwir_disk_cache_manager());
    mgr.dir_index.clear();
    KWIR_DISK_CACHE_DIR_STATE.store(DISK_CACHE_DIR_UNKNOWN, Ordering::Release);
    if kwir_disk_cache_env_disabled() {
        mgr.explicitly_disabled = true;
        mgr.configured_root = None;
        KWIR_DISK_CACHE_ENABLED_FAST.store(DISK_CACHE_FAST_DISABLED, Ordering::Release);
        return;
    }
    let Some(root) = root else {
        mgr.explicitly_disabled = true;
        mgr.configured_root = None;
        KWIR_DISK_CACHE_ENABLED_FAST.store(DISK_CACHE_FAST_DISABLED, Ordering::Release);
        return;
    };
    mgr.explicitly_disabled = false;
    if mgr.configured_root.as_deref() != Some(root) {
        mgr.configured_root = Some(root.to_path_buf());
    }
    KWIR_DISK_CACHE_ENABLED_FAST.store(DISK_CACHE_FAST_ENABLED, Ordering::Release);
}

/// Compute the content-addressed SHA-256 digest of raw `KWIR` wire bytes.
#[allow(dead_code)]
pub(crate) fn kwir_wire_sha256(wire_bytes: &[u8]) -> [u8; 32] {
    Sha256::digest(wire_bytes).into()
}

/// Compute the ASLR-neutral canonical SHA-256 digest and metadata for a `KWIR` wire stream.
///
/// Returns `None` for malformed wire streams or non-`ro_sealed` `v2` regions (whose dynamic
/// `block_off`/`expected_op` fields never hit across restarts and should bypass disk I/O).
pub(crate) fn canonical_kwir_disk_key(wire_bytes: &[u8]) -> Option<([u8; 32], CanonicalKwirMeta)> {
    if wire_bytes.len() < 8 {
        return None;
    }
    let version = u16::from_le_bytes([wire_bytes[4], wire_bytes[5]]);
    let flags = u16::from_le_bytes([wire_bytes[6], wire_bytes[7]]);
    if version == KWIR_VERSION_V2 && (flags & FLAG_RO_SEALED) == 0 {
        return None;
    }
    let mut hasher = Sha256::new();
    let meta = feed_canonical_kwir_bytes(wire_bytes, |chunk| hasher.update(chunk)).ok()?;
    if meta.is_region && !meta.ro_sealed {
        return None;
    }
    Some((hasher.finalize().into(), meta))
}

/// Validate that `tag` is a safe single path segment (no empty string, leading dot, `..`,
/// or path separators).
fn validate_isa_abi_tag(tag: &str) -> Option<&str> {
    if tag.is_empty()
        || tag.len() > MAX_ISA_ABI_TAG_LEN
        || tag.starts_with('.')
        || tag.contains("..")
    {
        return None;
    }
    if !tag
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
    {
        return None;
    }
    Some(tag)
}

fn kwir_cache_dir_for(cache_root: &Path, isa_abi_tag: &str) -> Option<PathBuf> {
    let tag = validate_isa_abi_tag(isa_abi_tag)?;
    Some(cache_root.join("kwir-cache").join(tag))
}

fn kwbin_file_path_for(
    cache_root: &Path,
    isa_abi_tag: &str,
    wire_sha256: &[u8; 32],
) -> Option<PathBuf> {
    Some(kwir_cache_dir_for(cache_root, isa_abi_tag)?.join(format!("{}.kwbin", bytes_to_hex(wire_sha256))))
}

fn encode_kwbin_envelope(flags: u32, payload: &[u8]) -> std::io::Result<Vec<u8>> {
    if payload.is_empty() || payload.len() > MAX_KWBIN_PAYLOAD_BYTES {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "kwbin payload size out of bounds",
        ));
    }
    let payload_len = u32::try_from(payload.len()).map_err(|_| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "kwbin payload length exceeds u32",
        )
    })?;
    let mut out = Vec::with_capacity(KWBIN_OVERHEAD_LEN + payload.len());
    out.extend_from_slice(KWBIN_MAGIC);
    out.extend_from_slice(&KWBIN_FORMAT_VERSION.to_le_bytes());
    out.extend_from_slice(&payload_len.to_le_bytes());
    out.extend_from_slice(&flags.to_le_bytes());
    out.extend_from_slice(payload);
    let digest: [u8; 32] = Sha256::digest(&out).into();
    out.extend_from_slice(&digest);
    Ok(out)
}

fn decode_kwbin_envelope_slice(bytes: &[u8]) -> Option<(u32, &[u8])> {
    if bytes.len() < KWBIN_OVERHEAD_LEN || bytes.len() > MAX_KWBIN_ENTRY_BYTES {
        return None;
    }
    if &bytes[0..4] != KWBIN_MAGIC {
        return None;
    }
    let version = u32::from_le_bytes(bytes[4..8].try_into().ok()?);
    if version != KWBIN_FORMAT_VERSION {
        return None;
    }
    let payload_len = u32::from_le_bytes(bytes[8..12].try_into().ok()?) as usize;
    if payload_len == 0 {
        return None;
    }
    let flags = u32::from_le_bytes(bytes[12..16].try_into().ok()?);
    let body_end = KWBIN_HEADER_LEN.checked_add(payload_len)?;
    let expected_total = body_end.checked_add(KWBIN_TRAILER_LEN)?;
    if expected_total != bytes.len() {
        return None;
    }
    let body = &bytes[..body_end];
    let trailer = &bytes[body_end..];
    let expected_digest: [u8; 32] = Sha256::digest(body).into();
    if trailer != expected_digest.as_slice() {
        return None;
    }
    Some((flags, &body[KWBIN_HEADER_LEN..]))
}

/// Open `path` read-only with `O_NOFOLLOW`, verify it is a private regular file owned by the
/// current effective UID (`mode & 0o077 == 0` on Unix), and return `(file, byte_len)` using a
/// single `fstat` syscall.
fn open_private_read_file_with_len(path: &Path) -> std::io::Result<(fs::File, u64)> {
    let mut opts = fs::OpenOptions::new();
    opts.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.custom_flags(libc::O_NOFOLLOW);
    }
    let file = opts.open(path)?;
    let meta = file.metadata()?;
    if !meta.is_file() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::PermissionDenied,
            "path is not a regular file",
        ));
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::{MetadataExt, PermissionsExt};
        // SAFETY: `libc::geteuid` is an infallible POSIX syscall with no preconditions.
        let euid = unsafe { libc::geteuid() };
        if meta.uid() != euid || (meta.permissions().mode() & 0o077) != 0 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::PermissionDenied,
                "file owner or permissions are not private",
            ));
        }
    }
    Ok((file, meta.len()))
}

/// Bounded LRU eviction over `<cache_root>/kwir-cache/<isa_abi_tag>/*.kwbin` sorted oldest-mtime
/// first, skipping symlinks and temporary staging files. Returns `(evicted_files, evicted_bytes)`.
pub(super) fn prune_kwir_disk_dir_lru(
    dir: &Path,
    max_bytes: usize,
    max_files: usize,
) -> (usize, u64) {
    let Ok(entries) = fs::read_dir(dir) else {
        return (0, 0);
    };
    let mut files: Vec<(std::time::SystemTime, u64, PathBuf)> = Vec::new();
    let mut total_bytes: u64 = 0;

    for ent in entries.flatten() {
        let path = ent.path();
        let Some(fname) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if !fname.ends_with(".kwbin") || fname.starts_with('.') {
            continue;
        }
        let Ok(meta) = fs::symlink_metadata(&path) else {
            continue;
        };
        if meta.file_type().is_symlink() || !meta.is_file() {
            continue;
        }
        let len = meta.len();
        let mtime = meta.modified().unwrap_or(std::time::UNIX_EPOCH);
        total_bytes = total_bytes.saturating_add(len);
        files.push((mtime, len, path));
    }

    let max_bytes_u64 = max_bytes as u64;
    if total_bytes <= max_bytes_u64 && files.len() <= max_files {
        return (0, 0);
    }

    // Oldest mtime first (tie-broken by path for deterministic eviction).
    files.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.2.cmp(&b.2)));

    let mut remaining_files = files.len();
    let mut evicted_files = 0usize;
    let mut evicted_bytes = 0u64;
    for (_, len, path) in files {
        if total_bytes <= max_bytes_u64 && remaining_files <= max_files {
            break;
        }
        if fs::remove_file(&path).is_ok() {
            total_bytes = total_bytes.saturating_sub(len);
            remaining_files = remaining_files.saturating_sub(1);
            evicted_files += 1;
            evicted_bytes = evicted_bytes.saturating_add(len);
        }
    }
    if evicted_files > 0 {
        KWIR_DISK_STATS
            .evictions
            .fetch_add(evicted_files as u64, Ordering::Relaxed);
    }
    (evicted_files, evicted_bytes)
}

fn write_kwbin_to_root(
    root: &Path,
    isa_abi_tag: &str,
    wire_sha256: &[u8; 32],
    flags: u32,
    payload: &[u8],
) -> std::io::Result<bool> {
    let path = kwbin_file_path_for(root, isa_abi_tag, wire_sha256).ok_or_else(|| {
        std::io::Error::new(std::io::ErrorKind::InvalidInput, "invalid isa_abi_tag")
    })?;
    let overwrite_if_tier1 = (flags & KWBIN_FLAG_TIER1) != 0;
    if !overwrite_if_tier1 && open_private_read_file(&path).is_ok() {
        KWIR_DISK_CACHE_DIR_STATE.store(DISK_CACHE_DIR_NON_EMPTY, Ordering::Release);
        return Ok(false);
    }
    let envelope = encode_kwbin_envelope(flags, payload)?;
    if overwrite_if_tier1 {
        // Tier-1 upgrade: atomically replace any existing Tier-0 artifact.
        write_atomic_private(&path, &envelope, false)?;
    } else {
        // Tier-0 write: atomic no-clobber publication (`link(2)` on Unix) so a concurrent
        // Tier-0 writer NEVER overwrites and downgrades an existing Tier-1 `.kwbin`.
        let mut tmp = create_private_tempfile_for(&path)?;
        tmp.write_all(&envelope)?;
        tmp.flush()?;
        match tmp.persist_noclobber(&path) {
            Ok(_) => {}
            Err(e) if e.error.kind() == std::io::ErrorKind::AlreadyExists => {
                KWIR_DISK_CACHE_DIR_STATE.store(DISK_CACHE_DIR_NON_EMPTY, Ordering::Release);
                return Ok(false);
            }
            #[cfg(windows)]
            Err(e)
                if e.error.kind() == std::io::ErrorKind::PermissionDenied
                    && open_private_read_file(&path).is_ok() =>
            {
                KWIR_DISK_CACHE_DIR_STATE.store(DISK_CACHE_DIR_NON_EMPTY, Ordering::Release);
                return Ok(false);
            }
            Err(e) => return Err(e.error),
        }
    }
    KWIR_DISK_STATS.persisted.fetch_add(1, Ordering::Relaxed);
    let mut evicted_any = false;
    let writes = KWIR_DISK_WRITES_SINCE_PRUNE.fetch_add(1, Ordering::Relaxed) + 1;
    if writes.is_multiple_of(KWIR_DISK_PRUNE_INTERVAL)
        && let Some(dir) = kwir_cache_dir_for(root, isa_abi_tag)
    {
        let (evicted_files, _) = prune_kwir_disk_dir_lru(
            &dir,
            kwir_disk_max_bytes(),
            DEFAULT_KWIR_DISK_MAX_FILES,
        );
        evicted_any = evicted_files > 0;
    }
    {
        let mut mgr = lock_or_recover(kwir_disk_cache_manager());
        if evicted_any {
            mgr.invalidate_dir(root, isa_abi_tag);
        } else {
            mgr.note_persisted(root, isa_abi_tag, *wire_sha256);
        }
    }
    Ok(true)
}

fn try_load_kwbin_with<T>(
    isa_abi_tag: &str,
    wire_sha256: &[u8; 32],
    parse_payload: impl FnOnce(u32, &[u8]) -> Option<T>,
) -> Option<T> {
    let tag = validate_isa_abi_tag(isa_abi_tag)?;
    if !is_kwir_disk_cache_enabled() {
        return None;
    }
    if !kwir_disk_cache_may_have_entries() {
        KWIR_DISK_STATS.misses.fetch_add(1, Ordering::Relaxed);
        return None;
    }
    let root = {
        let mut mgr = lock_or_recover(kwir_disk_cache_manager());
        match mgr.lookup_indexed_root(tag, wire_sha256) {
            DirIndexLookup::Disabled => return None,
            DirIndexLookup::Miss => {
                KWIR_DISK_STATS.misses.fetch_add(1, Ordering::Relaxed);
                return None;
            }
            DirIndexLookup::Present(root) => root,
        }
    };
    let path = kwbin_file_path_for(&root, tag, wire_sha256)?;
    let (file, file_len) = match open_private_read_file_with_len(&path) {
        Ok(pair) => pair,
        Err(e) => {
            if e.kind() == std::io::ErrorKind::NotFound {
                let mut mgr = lock_or_recover(kwir_disk_cache_manager());
                mgr.remove_indexed_hash(&root, tag, wire_sha256);
            }
            KWIR_DISK_STATS.misses.fetch_add(1, Ordering::Relaxed);
            return None;
        }
    };

    // Read and close the file handle before any self-healing unlink (required on Windows).
    let decoded = {
        if !(KWBIN_OVERHEAD_LEN as u64..=MAX_KWBIN_ENTRY_BYTES as u64).contains(&file_len) {
            None
        } else {
            let mut buf = Vec::with_capacity(file_len as usize);
            let mut limited = file.take(MAX_KWBIN_ENTRY_BYTES as u64 + 1);
            match limited.read_to_end(&mut buf) {
                Ok(_) => decode_kwbin_envelope_slice(&buf)
                    .and_then(|(flags, payload)| parse_payload(flags, payload)),
                Err(_) => None,
            }
        }
    };

    if let Some(loaded) = decoded {
        KWIR_DISK_STATS.hits.fetch_add(1, Ordering::Relaxed);
        return Some(loaded);
    }

    // Self-healing corruption recovery: `path` passed private owner/mode checks but failed
    // structural, SHA-256, or payload verification. Invalidate the cached directory index for
    // `(root, tag)` so the deleted entry is gone and any subsequent file replacement is seen.
    if fs::remove_file(&path).is_ok() {
        KWIR_DISK_STATS
            .corrupt_healed
            .fetch_add(1, Ordering::Relaxed);
    }
    {
        let mut mgr = lock_or_recover(kwir_disk_cache_manager());
        mgr.invalidate_dir(&root, tag);
    }
    KWIR_DISK_STATS.misses.fetch_add(1, Ordering::Relaxed);
    None
}

/// Attempt to load and verify a persisted `.kwbin` artifact for `(isa_abi_tag, wire_sha256)`.
///
/// Self-heals corrupt private `.kwbin` files (bad magic/version/length, truncation, oversize,
/// or trailing SHA-256 mismatch) by deleting them immediately and incrementing `corrupt_healed`.
#[allow(dead_code)]
pub(crate) fn try_load_kwbin(isa_abi_tag: &str, wire_sha256: &[u8; 32]) -> Option<LoadedKwbin> {
    try_load_kwbin_with(isa_abi_tag, wire_sha256, |flags, payload| {
        Some(LoadedKwbin {
            flags,
            payload: payload.to_vec(),
        })
    })
}

/// Attempt to load, verify, and deserialize a persisted `.kwbin` `RelocatableKwirArtifact`
/// directly from the single read buffer (zero extra payload `Vec<u8>` copy).
pub(crate) fn try_load_kwbin_artifact(
    isa_abi_tag: &str,
    wire_sha256: &[u8; 32],
) -> Option<LoadedKwbinArtifact> {
    try_load_kwbin_with(isa_abi_tag, wire_sha256, |flags, payload| {
        RelocatableKwirArtifact::from_bytes(payload)
            .ok()
            .map(|artifact| LoadedKwbinArtifact { flags, artifact })
    })
}

/// Synchronously persist a `.kwbin` artifact to the currently configured cache root.
///
/// Returns `Ok(())` without writing anything when the KWIR disk cache is disabled.
/// When `flags & KWBIN_FLAG_TIER1 != 0`, atomically overwrites any existing Tier-0 entry;
/// otherwise skips writing if a private `.kwbin` file already exists.
#[allow(dead_code)]
pub(crate) fn persist_kwbin_sync(
    isa_abi_tag: &str,
    wire_sha256: &[u8; 32],
    flags: u32,
    payload: &[u8],
) -> std::io::Result<()> {
    let Some(root) = ({
        let mut mgr = lock_or_recover(kwir_disk_cache_manager());
        mgr.resolve_root()
    }) else {
        return Ok(());
    };
    write_kwbin_to_root(&root, isa_abi_tag, wire_sha256, flags, payload).map(|_| ())
}

enum AsyncKwbinPayload {
    #[allow(dead_code)]
    Bytes(Vec<u8>),
    Artifact(RelocatableKwirArtifact),
}

enum AsyncKwbinKey {
    Sha256([u8; 32]),
    DeferredWire(Box<[u8]>),
}

struct AsyncKwbinWriteJob {
    root: PathBuf,
    isa_abi_tag: String,
    key: AsyncKwbinKey,
    flags: u32,
    payload: AsyncKwbinPayload,
}

struct AsyncKwbinWriter {
    tx: std::sync::mpsc::SyncSender<AsyncKwbinWriteJob>,
    pending: Arc<(Mutex<usize>, Condvar)>,
}

static PENDING_ASYNC_KWBIN_WRITES: AtomicUsize = AtomicUsize::new(0);
static ASYNC_KWBIN_WRITER: OnceLock<Option<AsyncKwbinWriter>> = OnceLock::new();

fn async_kwbin_writer() -> Option<&'static AsyncKwbinWriter> {
    ASYNC_KWBIN_WRITER
        .get_or_init(|| {
            let (tx, rx) =
                std::sync::mpsc::sync_channel::<AsyncKwbinWriteJob>(ASYNC_KWBIN_WRITER_CAP);
            let pending = Arc::new((Mutex::new(0usize), Condvar::new()));
            let worker_pending = Arc::clone(&pending);
            std::thread::Builder::new()
                .name("nanocell-os-kwir-disk-writer".to_string())
                .spawn(move || {
                    struct PendingWriteGuard<'a>(&'a (Mutex<usize>, Condvar));
                    impl Drop for PendingWriteGuard<'_> {
                        fn drop(&mut self) {
                            PENDING_ASYNC_KWBIN_WRITES.fetch_sub(1, Ordering::Release);
                            let mut count = lock_or_recover(&self.0.0);
                            *count = count.saturating_sub(1);
                            if *count == 0 {
                                self.0.1.notify_all();
                            }
                        }
                    }

                    set_utility_qos_self();
                    while let Ok(job) = rx.recv() {
                        let _pending_guard = PendingWriteGuard(&worker_pending);
                        let AsyncKwbinWriteJob {
                            root,
                            isa_abi_tag,
                            key,
                            flags,
                            payload,
                        } = job;
                        let wire_sha256 = match key {
                            AsyncKwbinKey::Sha256(h) => h,
                            AsyncKwbinKey::DeferredWire(raw) => {
                                let Some((h, _)) = canonical_kwir_disk_key(&raw) else {
                                    continue;
                                };
                                h
                            }
                        };
                        let bytes = match payload {
                            AsyncKwbinPayload::Bytes(b) => b,
                            AsyncKwbinPayload::Artifact(artifact) => artifact.to_bytes(),
                        };
                        if !bytes.is_empty() && bytes.len() <= MAX_KWBIN_PAYLOAD_BYTES {
                            let _ = write_kwbin_to_root(
                                &root,
                                &isa_abi_tag,
                                &wire_sha256,
                                flags,
                                &bytes,
                            );
                        }
                        drop(bytes);
                    }
                })
                .ok()
                .map(|_| AsyncKwbinWriter { tx, pending })
        })
        .as_ref()
}

fn enqueue_async_kwbin_job(
    isa_abi_tag: String,
    key: AsyncKwbinKey,
    flags: u32,
    payload: AsyncKwbinPayload,
) {
    if validate_isa_abi_tag(&isa_abi_tag).is_none() {
        return;
    }
    let Some(root) = ({
        let mut mgr = lock_or_recover(kwir_disk_cache_manager());
        mgr.resolve_root()
    }) else {
        return;
    };
    let Some(writer) = async_kwbin_writer() else {
        return;
    };
    let job = AsyncKwbinWriteJob {
        root,
        isa_abi_tag,
        key,
        flags,
        payload,
    };
    {
        let mut count = lock_or_recover(&writer.pending.0);
        *count = count.saturating_add(1);
    }
    PENDING_ASYNC_KWBIN_WRITES.fetch_add(1, Ordering::AcqRel);
    if writer.tx.try_send(job).is_err() {
        PENDING_ASYNC_KWBIN_WRITES.fetch_sub(1, Ordering::Release);
        let mut count = lock_or_recover(&writer.pending.0);
        *count = count.saturating_sub(1);
        if *count == 0 {
            writer.pending.1.notify_all();
        }
    }
}

/// Non-blocking enqueue of a compiled `.kwbin` artifact to the background disk writer thread
/// (`nanocell-os-kwir-disk-writer`, bounded queue cap `512`).
///
/// When `flags & KWBIN_FLAG_TIER1 != 0`, atomically replaces any existing Tier-0 `.kwbin`;
/// otherwise skips writing if the file already exists.
#[allow(dead_code)]
pub(crate) fn enqueue_async_kwbin_persist(
    isa_abi_tag: String,
    wire_sha256: [u8; 32],
    flags: u32,
    payload: Vec<u8>,
) {
    if payload.is_empty() || payload.len() > MAX_KWBIN_PAYLOAD_BYTES {
        return;
    }
    enqueue_async_kwbin_job(
        isa_abi_tag,
        AsyncKwbinKey::Sha256(wire_sha256),
        flags,
        AsyncKwbinPayload::Bytes(payload),
    );
}

/// Non-blocking enqueue of a compiled `RelocatableKwirArtifact` to the background disk writer
/// thread (`nanocell-os-kwir-disk-writer`), offloading `artifact.to_bytes()` serialization from
/// the foreground vCPU thread.
pub(crate) fn enqueue_async_kwbin_persist_artifact(
    isa_abi_tag: String,
    wire_sha256: [u8; 32],
    flags: u32,
    artifact: RelocatableKwirArtifact,
) {
    if artifact.code_len() > MAX_KWBIN_PAYLOAD_BYTES {
        return;
    }
    enqueue_async_kwbin_job(
        isa_abi_tag,
        AsyncKwbinKey::Sha256(wire_sha256),
        flags,
        AsyncKwbinPayload::Artifact(artifact),
    );
}

/// Non-blocking enqueue of a compiled `RelocatableKwirArtifact` whose canonical SHA-256 key
/// is computed on the background writer thread (used on confirmed-empty cold directories so
/// the foreground vCPU thread skips SHA-256 completely).
pub(crate) fn enqueue_async_kwbin_persist_artifact_deferred(
    isa_abi_tag: String,
    wire_bytes: Box<[u8]>,
    flags: u32,
    artifact: RelocatableKwirArtifact,
) {
    if artifact.code_len() > MAX_KWBIN_PAYLOAD_BYTES {
        return;
    }
    enqueue_async_kwbin_job(
        isa_abi_tag,
        AsyncKwbinKey::DeferredWire(wire_bytes),
        flags,
        AsyncKwbinPayload::Artifact(artifact),
    );
}

/// Wait for any in-flight background `.kwbin` disk writes to finish (O(1) fast path when
/// no writes are queued).
pub(crate) fn flush_pending_async_kwbin_writes() {
    if PENDING_ASYNC_KWBIN_WRITES.load(Ordering::Acquire) == 0 {
        return;
    }
    let Some(writer) = ASYNC_KWBIN_WRITER.get().and_then(Option::as_ref) else {
        return;
    };
    let deadline = Instant::now() + Duration::from_secs(5);
    let mut count = lock_or_recover(&writer.pending.0);
    while *count > 0 {
        let now = Instant::now();
        if now >= deadline {
            break;
        }
        let (guard, timed_out) = condvar_wait_timeout(&writer.pending.1, count, deadline - now);
        count = guard;
        if timed_out {
            break;
        }
    }
}

/// Snapshot process-wide `.kwbin` disk cache telemetry counters.
#[allow(dead_code)]
pub(crate) fn kwir_disk_cache_stats() -> KwirDiskCacheStats {
    KwirDiskCacheStats {
        hits: KWIR_DISK_STATS.hits.load(Ordering::Relaxed),
        misses: KWIR_DISK_STATS.misses.load(Ordering::Relaxed),
        persisted: KWIR_DISK_STATS.persisted.load(Ordering::Relaxed),
        corrupt_healed: KWIR_DISK_STATS.corrupt_healed.load(Ordering::Relaxed),
        evictions: KWIR_DISK_STATS.evictions.load(Ordering::Relaxed),
    }
}

#[cfg(test)]
pub(crate) static KWIR_DISK_CACHE_TEST_LOCK: Mutex<()> = Mutex::new(());

#[cfg(test)]
mod tests {
    use super::*;

    struct ResetKwirDiskCacheGuard;

    impl Drop for ResetKwirDiskCacheGuard {
        fn drop(&mut self) {
            flush_pending_async_kwbin_writes();
            let mut mgr = lock_or_recover(kwir_disk_cache_manager());
            mgr.configured_root = None;
            mgr.explicitly_disabled = false;
            mgr.dir_index.clear();
            KWIR_DISK_CACHE_ENABLED_FAST.store(DISK_CACHE_FAST_UNINIT, Ordering::Release);
            KWIR_DISK_CACHE_DIR_STATE.store(DISK_CACHE_DIR_UNKNOWN, Ordering::Release);
        }
    }

    #[test]
    fn round_trip_sync_and_async_kwbin_persist_and_load() {
        let _lock = lock_or_recover(&KWIR_DISK_CACHE_TEST_LOCK);
        let _reset = ResetKwirDiskCacheGuard;

        let dir = tempfile::tempdir().unwrap();
        configure_kwir_disk_cache(Some(dir.path()));

        let tag = "aarch64-macos-cl0139-v1";
        let wire_sync = b"KWIR\x02\x00sync-test-region";
        let hash_sync = kwir_wire_sha256(wire_sync);
        let payload_sync = vec![0xAA, 0xBB, 0xCC, 0xDD, 0x11, 0x22, 0x33, 0x44];

        let before = kwir_disk_cache_stats();
        assert!(try_load_kwbin(tag, &hash_sync).is_none());
        assert_eq!(kwir_disk_cache_stats().misses, before.misses + 1);

        persist_kwbin_sync(tag, &hash_sync, 0, &payload_sync).unwrap();
        assert_eq!(kwir_disk_cache_stats().persisted, before.persisted + 1);

        let expected_path = dir
            .path()
            .join("kwir-cache")
            .join(tag)
            .join(format!("{}.kwbin", bytes_to_hex(&hash_sync)));
        assert!(expected_path.is_file());

        let loaded = try_load_kwbin(tag, &hash_sync).expect("sync kwbin should load");
        assert_eq!(loaded.flags, 0);
        assert_eq!(loaded.payload, payload_sync);
        assert_eq!(kwir_disk_cache_stats().hits, before.hits + 1);

        // Async round-trip with explicit flush.
        let wire_async = b"KWIR\x02\x00async-test-region";
        let hash_async = kwir_wire_sha256(wire_async);
        let payload_async = vec![0x55; 256];
        enqueue_async_kwbin_persist(
            tag.to_string(),
            hash_async,
            KWBIN_FLAG_TIER1,
            payload_async.clone(),
        );
        flush_pending_async_kwbin_writes();

        let loaded_async = try_load_kwbin(tag, &hash_async).expect("async kwbin should load");
        assert_eq!(loaded_async.flags, KWBIN_FLAG_TIER1);
        assert_eq!(loaded_async.payload, payload_async);
    }

    #[test]
    fn tier0_to_tier1_overwrite_upgrade_and_no_downgrade() {
        let _lock = lock_or_recover(&KWIR_DISK_CACHE_TEST_LOCK);
        let _reset = ResetKwirDiskCacheGuard;

        let dir = tempfile::tempdir().unwrap();
        configure_kwir_disk_cache(Some(dir.path()));

        let tag = "aarch64-linux-cl0139-t0t1";
        let hash = kwir_wire_sha256(b"KWIR-hot-loop-region");
        let tier0_payload = b"tier0-fast-baseline-code".to_vec();
        let tier1_payload = b"tier1-speed-optimized-code-longer-payload".to_vec();

        // Initial Tier-0 persist.
        persist_kwbin_sync(tag, &hash, 0, &tier0_payload).unwrap();
        let loaded_t0 = try_load_kwbin(tag, &hash).unwrap();
        assert_eq!(loaded_t0.flags, 0);
        assert_eq!(loaded_t0.payload, tier0_payload);

        // Second Tier-0 persist must skip (file already exists).
        let persisted_before = kwir_disk_cache_stats().persisted;
        persist_kwbin_sync(tag, &hash, 0, b"tier0-ignored-duplicate").unwrap();
        assert_eq!(kwir_disk_cache_stats().persisted, persisted_before);
        assert_eq!(try_load_kwbin(tag, &hash).unwrap().payload, tier0_payload);

        // Async Tier-1 upgrade must atomically replace the Tier-0 artifact.
        enqueue_async_kwbin_persist(
            tag.to_string(),
            hash,
            KWBIN_FLAG_TIER1,
            tier1_payload.clone(),
        );
        flush_pending_async_kwbin_writes();
        let loaded_t1 = try_load_kwbin(tag, &hash).unwrap();
        assert_eq!(loaded_t1.flags, KWBIN_FLAG_TIER1);
        assert_eq!(loaded_t1.payload, tier1_payload);

        // Subsequent Tier-0 async persist must NOT downgrade the Tier-1 entry.
        enqueue_async_kwbin_persist(tag.to_string(), hash, 0, b"downgrade-attempt".to_vec());
        flush_pending_async_kwbin_writes();
        let still_t1 = try_load_kwbin(tag, &hash).unwrap();
        assert_eq!(still_t1.flags, KWBIN_FLAG_TIER1);
        assert_eq!(still_t1.payload, tier1_payload);

        // Concurrent Tier-0 writers racing against a Tier-1 writer must NEVER downgrade
        // an existing Tier-1 `.kwbin` (atomic `persist_noclobber` guarantee).
        let race_hash = kwir_wire_sha256(b"KWIR-tier0-tier1-concurrent-race");
        let t1_bytes = b"tier1-atomic-winner-payload".to_vec();
        let t0_bytes = b"tier0-concurrent-loser-payload".to_vec();
        persist_kwbin_sync(tag, &race_hash, KWBIN_FLAG_TIER1, &t1_bytes).unwrap();
        let root_path = dir.path().to_path_buf();
        let handles: Vec<_> = (0..4)
            .map(|_| {
                let r = root_path.clone();
                let t0 = t0_bytes.clone();
                std::thread::spawn(move || {
                    for _ in 0..16 {
                        let wrote = write_kwbin_to_root(&r, tag, &race_hash, 0, &t0).unwrap();
                        assert!(!wrote, "Tier-0 write must never clobber existing Tier-1 .kwbin");
                    }
                })
            })
            .collect();
        for h in handles {
            h.join().unwrap();
        }
        let final_loaded = try_load_kwbin(tag, &race_hash).unwrap();
        assert_eq!(final_loaded.flags, KWBIN_FLAG_TIER1);
        assert_eq!(final_loaded.payload, t1_bytes);
    }

    #[test]
    fn corruption_self_heals_and_increments_counter() {
        let _lock = lock_or_recover(&KWIR_DISK_CACHE_TEST_LOCK);
        let _reset = ResetKwirDiskCacheGuard;

        let dir = tempfile::tempdir().unwrap();
        configure_kwir_disk_cache(Some(dir.path()));

        let tag = "x86_64-linux-cl0139";
        let hash = kwir_wire_sha256(b"KWIR-corrupt-test");
        let payload = vec![0x42; 128];
        persist_kwbin_sync(tag, &hash, 0, &payload).unwrap();

        let path = kwbin_file_path_for(dir.path(), tag, &hash).unwrap();
        assert!(path.exists());

        // 1. Flip a byte inside the payload (invalidates trailing SHA-256).
        let mut raw = fs::read(&path).unwrap();
        raw[KWBIN_HEADER_LEN + 7] ^= 0x01;
        write_atomic_private(&path, &raw, false).unwrap();

        let healed_before = kwir_disk_cache_stats().corrupt_healed;
        assert!(try_load_kwbin(tag, &hash).is_none());
        assert!(!path.exists(), "corrupt .kwbin must be deleted on load");
        assert_eq!(kwir_disk_cache_stats().corrupt_healed, healed_before + 1);

        // 2. Truncated file also self-heals.
        write_atomic_private(&path, b"KWBN\x01\x00\x00\x00short", false).unwrap();
        assert!(try_load_kwbin(tag, &hash).is_none());
        assert!(!path.exists());
        assert_eq!(kwir_disk_cache_stats().corrupt_healed, healed_before + 2);

        // 3. Wrong magic / version also self-heals.
        let mut bad_magic = encode_kwbin_envelope(0, &payload).unwrap();
        bad_magic[0] = b'X';
        write_atomic_private(&path, &bad_magic, false).unwrap();
        assert!(try_load_kwbin(tag, &hash).is_none());
        assert!(!path.exists());
        assert_eq!(kwir_disk_cache_stats().corrupt_healed, healed_before + 3);

        // Fresh persist succeeds cleanly after healing.
        persist_kwbin_sync(tag, &hash, KWBIN_FLAG_TIER1, &payload).unwrap();
        let recovered = try_load_kwbin(tag, &hash).unwrap();
        assert_eq!(recovered.flags, KWBIN_FLAG_TIER1);
        assert_eq!(recovered.payload, payload);
    }

    #[test]
    fn isa_abi_tag_isolation_and_validation() {
        let _lock = lock_or_recover(&KWIR_DISK_CACHE_TEST_LOCK);
        let _reset = ResetKwirDiskCacheGuard;

        let dir = tempfile::tempdir().unwrap();
        configure_kwir_disk_cache(Some(dir.path()));

        let hash = kwir_wire_sha256(b"KWIR-same-ir-different-isa");
        let payload_a = b"arm64-hwmmu-code".to_vec();
        let payload_b = b"arm64-swdtlb-code".to_vec();

        persist_kwbin_sync("tag-hwmmu-v1", &hash, 0, &payload_a).unwrap();
        persist_kwbin_sync("tag-swdtlb-v1", &hash, KWBIN_FLAG_TIER1, &payload_b).unwrap();

        let loaded_a = try_load_kwbin("tag-hwmmu-v1", &hash).unwrap();
        let loaded_b = try_load_kwbin("tag-swdtlb-v1", &hash).unwrap();
        assert_eq!(loaded_a.payload, payload_a);
        assert_eq!(loaded_a.flags, 0);
        assert_eq!(loaded_b.payload, payload_b);
        assert_eq!(loaded_b.flags, KWBIN_FLAG_TIER1);
        assert!(try_load_kwbin("tag-other-v1", &hash).is_none());

        // Path traversal / invalid tags are rejected.
        for bad_tag in ["", ".", "..", "../escape", "a/b", "a\\b", ".hidden"] {
            assert!(persist_kwbin_sync(bad_tag, &hash, 0, &payload_a).is_err());
            assert!(try_load_kwbin(bad_tag, &hash).is_none());
        }
    }

    #[test]
    fn bounded_lru_eviction_removes_oldest_kwbin_files() {
        let lru_dir = tempfile::tempdir().unwrap();
        let mut paths = Vec::new();
        for i in 0..5u8 {
            let p = lru_dir.path().join(format!("{i:064x}.kwbin"));
            fs::write(&p, vec![i; 4096]).unwrap();
            std::thread::sleep(Duration::from_millis(15));
            paths.push(p);
        }
        let non_kwbin = lru_dir.path().join("notes.txt");
        fs::write(&non_kwbin, b"keep-me").unwrap();
        let dot_staging = lru_dir.path().join(".nc-tmp-staging.kwbin");
        fs::write(&dot_staging, b"keep-staging").unwrap();

        let evictions_before = kwir_disk_cache_stats().evictions;

        // Evict by byte cap: 5 * 4096 = 20480 -> cap 12288 keeps 3 newest (evicts 2 oldest).
        let (evicted_files, evicted_bytes) = prune_kwir_disk_dir_lru(lru_dir.path(), 12288, 10);
        assert_eq!(evicted_files, 2);
        assert_eq!(evicted_bytes, 8192);
        assert!(!paths[0].exists());
        assert!(!paths[1].exists());
        assert!(paths[2].exists());
        assert!(paths[3].exists());
        assert!(paths[4].exists());
        assert!(non_kwbin.exists());
        assert!(dot_staging.exists());
        assert_eq!(kwir_disk_cache_stats().evictions, evictions_before + 2);

        // Evict by file-count cap: 3 remaining -> max_files = 1 evicts 2 more oldest.
        let (evicted_files2, evicted_bytes2) =
            prune_kwir_disk_dir_lru(lru_dir.path(), 1024 * 1024, 1);
        assert_eq!(evicted_files2, 2);
        assert_eq!(evicted_bytes2, 8192);
        assert!(!paths[2].exists());
        assert!(!paths[3].exists());
        assert!(paths[4].exists());
        assert!(non_kwbin.exists());
        assert!(dot_staging.exists());
        assert_eq!(kwir_disk_cache_stats().evictions, evictions_before + 4);
    }

    #[test]
    fn disabled_state_returns_none_and_writes_nothing() {
        let _lock = lock_or_recover(&KWIR_DISK_CACHE_TEST_LOCK);
        let _reset = ResetKwirDiskCacheGuard;

        let dir = tempfile::tempdir().unwrap();
        // Configure then disable to confirm `None` clears the active root.
        configure_kwir_disk_cache(Some(dir.path()));
        configure_kwir_disk_cache(None);

        let tag = "aarch64-disabled";
        let hash = kwir_wire_sha256(b"KWIR-disabled-region");
        let payload = b"must-not-be-written".to_vec();

        let stats_before = kwir_disk_cache_stats();
        persist_kwbin_sync(tag, &hash, 0, &payload).unwrap();
        enqueue_async_kwbin_persist(tag.to_string(), hash, KWBIN_FLAG_TIER1, payload);
        flush_pending_async_kwbin_writes();

        assert!(try_load_kwbin(tag, &hash).is_none());
        assert_eq!(kwir_disk_cache_stats().persisted, stats_before.persisted);
        assert!(!dir.path().join("kwir-cache").exists());
    }

    #[test]
    fn canonical_kwir_disk_key_fast_rejects_short_and_non_ro_sealed_v2() {
        // Short buffers (< 8 bytes) reject immediately without decoding.
        assert!(canonical_kwir_disk_key(b"").is_none());
        assert!(canonical_kwir_disk_key(b"KWIR\x02\x00\x00").is_none());

        // Non-ro_sealed v2 header (even with trailing garbage) rejects immediately.
        let mut v2_non_ro = [0u8; 16];
        v2_non_ro[0..4].copy_from_slice(b"KWIR");
        v2_non_ro[4..6].copy_from_slice(&KWIR_VERSION_V2.to_le_bytes());
        v2_non_ro[6..8].copy_from_slice(&0u16.to_le_bytes());
        assert!(canonical_kwir_disk_key(&v2_non_ro).is_none());
    }

    #[test]
    fn dir_index_tracks_misses_persists_and_reconfigure_reset() {
        let _lock = lock_or_recover(&KWIR_DISK_CACHE_TEST_LOCK);
        let _reset = ResetKwirDiskCacheGuard;

        let dir = tempfile::tempdir().unwrap();
        configure_kwir_disk_cache(Some(dir.path()));

        let tag = "aarch64-dir-index-test";
        let h_missing = kwir_wire_sha256(b"missing-entry");
        let h_sync = kwir_wire_sha256(b"sync-entry");
        let h_async = kwir_wire_sha256(b"async-entry");

        // First miss on nonexistent dir populates an empty index for `(dir, tag)`.
        assert!(try_load_kwbin(tag, &h_missing).is_none());
        {
            let mgr = lock_or_recover(kwir_disk_cache_manager());
            let set = mgr
                .dir_index
                .get(dir.path())
                .and_then(|by_tag| by_tag.get(tag))
                .expect("dir_index populated on first lookup");
            assert!(set.is_empty());
        }

        // Sync and async persists both update the live index.
        persist_kwbin_sync(tag, &h_sync, 0, b"sync-payload").unwrap();
        enqueue_async_kwbin_persist(tag.to_string(), h_async, 0, b"async-payload".to_vec());
        flush_pending_async_kwbin_writes();

        {
            let mgr = lock_or_recover(kwir_disk_cache_manager());
            let set = mgr
                .dir_index
                .get(dir.path())
                .and_then(|by_tag| by_tag.get(tag))
                .expect("dir_index present");
            assert!(set.contains(&h_sync));
            assert!(set.contains(&h_async));
            assert!(!set.contains(&h_missing));
        }

        assert_eq!(try_load_kwbin(tag, &h_sync).unwrap().payload, b"sync-payload");
        assert_eq!(
            try_load_kwbin(tag, &h_async).unwrap().payload,
            b"async-payload"
        );

        // Reconfiguring clears `dir_index`, and the next lookup re-scans existing files on disk.
        configure_kwir_disk_cache(Some(dir.path()));
        {
            let mgr = lock_or_recover(kwir_disk_cache_manager());
            assert!(mgr.dir_index.is_empty());
        }
        assert_eq!(try_load_kwbin(tag, &h_sync).unwrap().payload, b"sync-payload");
    }

    #[test]
    fn fast_enabled_and_empty_dir_state_preserve_multi_tag_isolation() {
        let _lock = lock_or_recover(&KWIR_DISK_CACHE_TEST_LOCK);
        let _reset = ResetKwirDiskCacheGuard;

        let dir = tempfile::tempdir().unwrap();
        configure_kwir_disk_cache(None);
        assert!(!is_kwir_disk_cache_enabled());
        assert_eq!(
            KWIR_DISK_CACHE_ENABLED_FAST.load(Ordering::Relaxed),
            DISK_CACHE_FAST_DISABLED
        );

        // Fresh empty root starts Unknown (`may_have_entries == true`), then flips to
        // ConfirmedEmpty (`may_have_entries == false`) after first empty scan.
        configure_kwir_disk_cache(Some(dir.path()));
        assert!(is_kwir_disk_cache_enabled());
        assert!(kwir_disk_cache_may_have_entries());

        let h_miss = kwir_wire_sha256(b"empty-dir-miss");
        assert!(try_load_kwbin("tag-alpha", &h_miss).is_none());
        assert!(!kwir_disk_cache_may_have_entries());
        assert_eq!(
            KWIR_DISK_CACHE_DIR_STATE.load(Ordering::Relaxed),
            DISK_CACHE_DIR_EMPTY
        );

        // Persisting into a DIFFERENT tag (`tag-beta`) immediately flips state to NonEmpty.
        let h_beta = kwir_wire_sha256(b"beta-entry");
        persist_kwbin_sync("tag-beta", &h_beta, 0, b"beta-payload").unwrap();
        assert!(kwir_disk_cache_may_have_entries());
        assert_eq!(
            try_load_kwbin("tag-beta", &h_beta).unwrap().payload,
            b"beta-payload"
        );

        // Reconfiguring onto the same root resets to Unknown. Probing an EMPTY tag (`tag-alpha`)
        // MUST NOT mark the root empty because `tag-beta` has `.kwbin` files on disk!
        configure_kwir_disk_cache(Some(dir.path()));
        assert!(kwir_disk_cache_may_have_entries());
        assert!(try_load_kwbin("tag-alpha", &h_miss).is_none());
        assert!(
            kwir_disk_cache_may_have_entries(),
            "empty scan of tag-alpha must not mask existing entries under tag-beta"
        );
        assert_eq!(
            try_load_kwbin("tag-beta", &h_beta).unwrap().payload,
            b"beta-payload"
        );
    }
}
