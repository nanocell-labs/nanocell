use super::*;

use crate::wasm_os::sync_util::{
    bytes_to_hex, open_private_read_file, write_atomic_immutable_private,
};

// ---------------------------------------------------------------------------
// Persistent File-Backed `.cwasm` Disk JIT Cache
// ---------------------------------------------------------------------------

#[derive(Default)]
pub(super) struct DiskJitCacheManager {
    pub(super) configured_root: Option<PathBuf>,
    pub(super) explicitly_disabled: bool,
}

impl DiskJitCacheManager {
    pub(super) fn resolve_root(&mut self) -> Option<PathBuf> {
        if self.explicitly_disabled {
            return None;
        }
        if let Some(ref root) = self.configured_root {
            return Some(root.clone());
        }
        if let Ok(raw) = std::env::var("NANOCELL_JIT_CACHE_DIR") {
            let trimmed = raw.trim();
            if trimmed.eq_ignore_ascii_case("0")
                || trimmed.eq_ignore_ascii_case("off")
                || trimmed.eq_ignore_ascii_case("false")
                || trimmed.eq_ignore_ascii_case("none")
            {
                self.explicitly_disabled = true;
                return None;
            }
            if !trimmed.is_empty() {
                let root = expand_tilde(Path::new(trimmed));
                self.configured_root = Some(root.clone());
                return Some(root);
            }
        }
        #[cfg(not(test))]
        {
            let root = resolve_os_image_cache_dir(None, None);
            self.configured_root = Some(root.clone());
            Some(root)
        }
        #[cfg(test)]
        {
            // Keep unit tests isolated unless explicitly configured via `configure_disk_jit_cache`.
            let _ = resolve_os_image_cache_dir;
            None
        }
    }
}

pub(super) fn disk_jit_cache_manager() -> &'static Mutex<DiskJitCacheManager> {
    static MGR: OnceLock<Mutex<DiskJitCacheManager>> = OnceLock::new();
    MGR.get_or_init(|| Mutex::new(DiskJitCacheManager::default()))
}

/// Configure the persistent file-backed `.cwasm` disk JIT cache root at
/// `<effective_root>/jit-cwasm-<compat_tag>/<hash>.cwasm`, keyed by
/// `Engine::precompile_compatibility_hash()`.
///
/// Respects an explicit `NANOCELL_JIT_CACHE_DIR` environment override (`0`/`off`/`false`/`none`
/// disables disk caching; a non-empty path overrides `cache_root` so benchmarks/sandboxes with
/// ephemeral temp `cache_root`s can still share a durable persistent JIT cache).
#[allow(dead_code)]
pub(crate) fn configure_disk_jit_cache(cache_root: &Path, _engine: &Engine) {
    flush_pending_async_cwasm_writes();
    let env_override = std::env::var("NANOCELL_JIT_CACHE_DIR").ok();
    let effective_root: Option<PathBuf> = match env_override.as_deref().map(str::trim) {
        Some(v)
            if v.eq_ignore_ascii_case("0")
                || v.eq_ignore_ascii_case("off")
                || v.eq_ignore_ascii_case("false")
                || v.eq_ignore_ascii_case("none") =>
        {
            None
        }
        Some(v) if !v.is_empty() => Some(expand_tilde(Path::new(v))),
        _ => Some(cache_root.to_path_buf()),
    };
    super::sidecar::configure_sidecar_disk_cache(effective_root.as_deref());
    super::kwir_disk_cache::configure_kwir_disk_cache(effective_root.as_deref());
    let mut mgr = lock_or_recover(disk_jit_cache_manager());
    let Some(root) = effective_root else {
        mgr.explicitly_disabled = true;
        mgr.configured_root = None;
        return;
    };
    mgr.explicitly_disabled = false;
    if mgr.configured_root.as_deref() != Some(root.as_path()) {
        mgr.configured_root = Some(root);
    }
}

// ---------------------------------------------------------------------------
// Optional Pre-Built Distro ELF AOT Pack Registry (`BuildIdAotRegistry`)
// ---------------------------------------------------------------------------

#[derive(Default)]
pub(super) struct AotPackRegistryManager {
    pub(super) configured_dir: Option<PathBuf>,
    pub(super) registry: Option<Arc<BuildIdAotRegistry>>,
    pub(super) global_shedder_id: Option<ShedderId>,
}

pub(super) fn aot_pack_registry_manager() -> &'static Mutex<AotPackRegistryManager> {
    static MGR: OnceLock<Mutex<AotPackRegistryManager>> = OnceLock::new();
    MGR.get_or_init(|| Mutex::new(AotPackRegistryManager::default()))
}

pub(super) fn resolve_aot_pack_dir(cache_root: &Path) -> Option<PathBuf> {
    if let Ok(raw) = std::env::var("NANOCELL_AOT_PACK_DIR") {
        let trimmed = raw.trim();
        if trimmed.eq_ignore_ascii_case("0")
            || trimmed.eq_ignore_ascii_case("off")
            || trimmed.eq_ignore_ascii_case("false")
            || trimmed.eq_ignore_ascii_case("none")
        {
            return None;
        }
        if !trimmed.is_empty() {
            return Some(expand_tilde(Path::new(trimmed)));
        }
    }
    Some(cache_root.join("aot-packs"))
}

/// Register a [`BuildIdAotRegistry`] as a Stage 2 (`STAGE_HOST_CACHES`) [`MemoryShedder`]
/// on `coordinator` so 256/512 MiB containers automatically evict cold unused AOT packs
/// under Stage 2/3 memory pressure.
pub(crate) fn register_aot_pack_shedder(
    registry: &Arc<BuildIdAotRegistry>,
    coordinator: &MemoryPressureCoordinator,
) -> ShedderId {
    coordinator.register_shedder(Arc::clone(registry) as Arc<dyn MemoryShedder>)
}

/// Register the currently configured process-wide [`BuildIdAotRegistry`] (if present) on
/// `coordinator`.
#[allow(dead_code)]
pub(crate) fn register_current_aot_pack_shedder(
    coordinator: &MemoryPressureCoordinator,
) -> Option<ShedderId> {
    let reg = aot_pack_registry()?;
    Some(register_aot_pack_shedder(&reg, coordinator))
}

/// Discover and index optional pre-built distro ELF AOT packs under `NANOCELL_AOT_PACK_DIR`
/// or `<cache_root>/aot-packs/`, and register the registry with [`global_memory_coordinator`]
/// for automatic Stage 2/3 LRU shedding.
///
/// Performs a single fast `is_dir()` check and returns `None` with zero boot overhead when absent.
pub(crate) fn configure_aot_pack_registry(
    cache_root: &Path,
    engine: &Engine,
) -> Option<Arc<BuildIdAotRegistry>> {
    let dir = resolve_aot_pack_dir(cache_root)?;
    if !dir.is_dir() {
        let old_shedder = {
            let mut mgr = lock_or_recover(aot_pack_registry_manager());
            if mgr.configured_dir.as_deref() != Some(dir.as_path()) {
                mgr.configured_dir = Some(dir);
                mgr.registry = None;
                mgr.global_shedder_id.take()
            } else {
                None
            }
        };
        if let Some(id) = old_shedder {
            global_memory_coordinator().unregister_shedder(id);
        }
        return None;
    }
    {
        let mgr = lock_or_recover(aot_pack_registry_manager());
        if mgr.configured_dir.as_deref() == Some(dir.as_path())
            && let Some(ref reg) = mgr.registry
        {
            return Some(Arc::clone(reg));
        }
    }
    let reg = Arc::new(BuildIdAotRegistry::new(&dir));
    let _ = reg.index_dir(engine);
    let new_shedder_id = register_aot_pack_shedder(&reg, global_memory_coordinator());
    let old_shedder = {
        let mut mgr = lock_or_recover(aot_pack_registry_manager());
        mgr.configured_dir = Some(dir);
        mgr.registry = Some(Arc::clone(&reg));
        mgr.global_shedder_id.replace(new_shedder_id)
    };
    if let Some(id) = old_shedder {
        global_memory_coordinator().unregister_shedder(id);
    }
    Some(reg)
}

#[allow(dead_code)]
pub(crate) fn aot_pack_registry() -> Option<Arc<BuildIdAotRegistry>> {
    lock_or_recover(aot_pack_registry_manager())
        .registry
        .clone()
}

#[allow(dead_code)]
pub(crate) fn lookup_aot_pack(
    engine: &Engine,
    build_id: &str,
    pc_offset: u64,
) -> Option<ResolvedAotExport> {
    let reg = aot_pack_registry()?;
    reg.resolve(engine, build_id, pc_offset).ok().flatten()
}

#[allow(dead_code)]
pub(crate) fn aot_pack_stats() -> Option<RegistryStatsSnapshot> {
    aot_pack_registry().map(|reg| reg.stats())
}

/// Optional environment variable overriding the per-engine Tier-3 `.cwasm` disk cache byte
/// budget (`NANOCELL_JIT_DISK_CACHE_MAX_BYTES`, default `128 MiB`).
pub const ENV_JIT_DISK_CACHE_MAX_BYTES: &str = "NANOCELL_JIT_DISK_CACHE_MAX_BYTES";
pub(super) const DEFAULT_DISK_CWASM_MAX_BYTES: usize = 128 * 1024 * 1024;
pub(super) const DEFAULT_DISK_CWASM_MAX_FILES: usize = 4096;
const DISK_CWASM_PRUNE_INTERVAL: u64 = 64;

static DISK_CWASM_WRITES_SINCE_PRUNE: AtomicU64 = AtomicU64::new(0);

pub(super) fn parse_disk_cwasm_max_bytes(raw: Option<&str>) -> usize {
    let Some(val) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return DEFAULT_DISK_CWASM_MAX_BYTES;
    };
    val.parse::<usize>()
        .ok()
        .filter(|&n| n > 0)
        .unwrap_or(DEFAULT_DISK_CWASM_MAX_BYTES)
}

fn disk_cwasm_max_bytes() -> usize {
    static MAX_BYTES: OnceLock<usize> = OnceLock::new();
    *MAX_BYTES.get_or_init(|| {
        parse_disk_cwasm_max_bytes(std::env::var(ENV_JIT_DISK_CACHE_MAX_BYTES).ok().as_deref())
    })
}

/// Compute a canonical codegen-only SHA-256 hash when `wasm_bytes` carries non-semantic
/// provenance/hint custom sections (`"name"`, `"metadata.code.branch_hint"`, `"kwemu.*"`) or
/// an unshared `("env", "guest_va")` memory limits flag.
///
/// Delegates to [`crate::wasm_os::super_jit::canonical_codegen_hash_bytes`] so single-block
/// `.cwasm` disk caching, process-wide in-memory sharing, and merged `.super.cwasm` packs
/// share identical canonical keys.
pub(super) fn canonical_codegen_wasm_hash(wasm_bytes: &[u8]) -> Option<[u8; 32]> {
    kwemu_meta::canonical_codegen_hash_bytes(wasm_bytes)
}

/// Always-present canonical semantic Wasm SHA-256 hash for JIT module deduplication.
#[allow(dead_code)]
pub(crate) fn canonical_jit_wasm_hash(wasm_bytes: &[u8]) -> [u8; 32] {
    kwemu_meta::canonical_jit_wasm_hash(wasm_bytes)
}

pub(super) fn hash32_hex(hash: &[u8; 32]) -> String {
    bytes_to_hex(hash)
}

pub(super) fn cwasm_dir_for(cache_root: &Path, compat_tag: &str) -> PathBuf {
    cache_root.join(format!("jit-cwasm-{compat_tag}"))
}

pub(super) fn cwasm_file_path_for(cache_root: &Path, compat_tag: &str, key: &[u8; 32]) -> PathBuf {
    cwasm_dir_for(cache_root, compat_tag).join(format!("{}.cwasm", hash32_hex(key)))
}

/// Bounded LRU eviction over `<cache_root>/jit-cwasm-<tag>/*.cwasm` sorted oldest-mtime first,
/// skipping symlinks and temporary staging files. Returns `(evicted_files, evicted_bytes)`.
pub(super) fn prune_disk_cwasm_dir_lru(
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
        if !fname.ends_with(".cwasm") || fname.starts_with('.') {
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

    // Oldest mtime first (tie-broken by path for deterministic test behavior).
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
        GLOBAL_DUAL_SPEED_TELEMETRY
            .tier3_cwasm_evictions
            .fetch_add(evicted_files as u64, Ordering::Relaxed);
    }
    (evicted_files, evicted_bytes)
}

/// Atomically persist a precompiled `.cwasm` artifact to `<cache_root>/jit-cwasm-<tag>/<hash>.cwasm`
/// with private `0600` permissions so [`Module::deserialize_file`] can map it as clean,
/// OS-reclaimable read-only file cache instead of pinning anonymous RAM.
pub(super) fn write_private_cwasm_atomic(path: &Path, precompiled: &[u8]) -> std::io::Result<()> {
    if precompiled.is_empty() || precompiled.len() > MAX_DISK_JIT_ENTRY_BYTES {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "cwasm payload size out of bounds",
        ));
    }
    // Fast path: already exists as a valid private regular file.
    if open_private_read_file(path).is_ok() {
        return Ok(());
    }
    write_atomic_immutable_private(path, precompiled, false)
}

/// Prefer loading a precompiled JIT module from a file-backed `.cwasm` via
/// [`Module::deserialize_file`] whenever a disk cache directory is configured.
///
/// Self-heals corrupted private `.cwasm` files by removing them immediately when
/// deserialization or import-layout validation fails so subsequent Tier-2 compiles can
/// cleanly persist a fresh replacement.
pub(super) fn try_load_file_backed_cwasm(
    engine: &Engine,
    wasm_hash: &[u8; 32],
    canonical_hash: Option<&[u8; 32]>,
) -> Option<(Module, JitImportLayout, usize, bool)> {
    let root = {
        let mut mgr = lock_or_recover(disk_jit_cache_manager());
        mgr.resolve_root()?
    };
    let tag = engine_compat_tag(engine);
    let candidates = [Some(wasm_hash), canonical_hash.filter(|ch| *ch != wasm_hash)];
    for cand in candidates.into_iter().flatten() {
        let path = cwasm_file_path_for(&root, &tag, cand);
        // Verify private regular non-symlink ownership and pass the opened `File` directly into
        // `Module::deserialize_open_file` to avoid double open/fstat syscalls and TOCTOU races.
        let Ok(file) = open_private_read_file(&path) else {
            continue;
        };
        // SAFETY: `file` was verified as a private `0600` owner-matched regular file inside our
        // engine-compatibility-tagged cache directory; Wasmtime validates its precompiled header
        // before mapping read-only file-backed executable pages.
        if let Ok(module) = unsafe { Module::deserialize_open_file(engine, file) }
            && let Ok(import_layout) = inspect_jit_import_layout(&module)
        {
            let native_bytes = accounted_module_native_bytes(&module, true);
            let used_canonical = cand != wasm_hash;
            FILE_BACKED_CWASM_HITS.fetch_add(1, Ordering::Relaxed);
            GLOBAL_DUAL_SPEED_TELEMETRY
                .tier3_cwasm_hits
                .fetch_add(1, Ordering::Relaxed);
            if used_canonical {
                GLOBAL_DUAL_SPEED_TELEMETRY
                    .semantic_dedup_hits
                    .fetch_add(1, Ordering::Relaxed);
            }
            return Some((module, import_layout, native_bytes, used_canonical));
        }
        // Self-healing corruption recovery: `path` passed our private ownership check but failed
        // deserialization or layout validation, so remove the corrupt file cleanly.
        if fs::remove_file(&path).is_ok() {
            GLOBAL_DUAL_SPEED_TELEMETRY
                .tier3_corrupt_healed
                .fetch_add(1, Ordering::Relaxed);
        }
    }
    None
}

/// Persist `precompiled` atomically to a `.cwasm` file when a disk cache directory is configured
/// and reload via [`Module::deserialize_open_file`] so executable pages stay OS-reclaimable file
/// cache instead of pinned anonymous RAM.
///
/// Self-heals if an existing corrupt file was skipped by the fast-path existence check, and
/// periodically enforces the bounded LRU disk budget on `<cache_root>/jit-cwasm-<tag>/`.
pub(super) fn persist_and_load_file_backed_cwasm(
    engine: &Engine,
    cache_key: &[u8; 32],
    precompiled: &[u8],
) -> Option<Module> {
    let root = {
        let mut mgr = lock_or_recover(disk_jit_cache_manager());
        mgr.resolve_root()?
    };
    let tag = engine_compat_tag(engine);
    let path = cwasm_file_path_for(&root, &tag, cache_key);
    let existing_file = open_private_read_file(&path).ok();
    let existed = existing_file.is_some();

    let module = if let Some(file) = existing_file {
        // SAFETY: `file` was verified as a private `0600` regular file inside our compat-tagged
        // cache directory; self-heal below if deserialization fails.
        match unsafe { Module::deserialize_open_file(engine, file) } {
            Ok(m) => m,
            Err(_) => {
                // Self-heal: remove corrupt pre-existing file and force atomic rewrite.
                let _ = fs::remove_file(&path);
                write_atomic_immutable_private(&path, precompiled, false).ok()?;
                GLOBAL_DUAL_SPEED_TELEMETRY
                    .tier3_corrupt_healed
                    .fetch_add(1, Ordering::Relaxed);
                let fresh = open_private_read_file(&path).ok()?;
                // SAFETY: Just atomically rewritten with valid in-process `precompiled` bytes.
                unsafe { Module::deserialize_open_file(engine, fresh) }.ok()?
            }
        }
    } else {
        write_private_cwasm_atomic(&path, precompiled).ok()?;
        let fresh = open_private_read_file(&path).ok()?;
        // SAFETY: `path` was just atomically created with `0600` permissions from `precompiled`
        // produced in-process by `engine.precompile_module`.
        match unsafe { Module::deserialize_open_file(engine, fresh) } {
            Ok(m) => m,
            Err(_) => {
                let _ = fs::remove_file(&path);
                write_atomic_immutable_private(&path, precompiled, false).ok()?;
                GLOBAL_DUAL_SPEED_TELEMETRY
                    .tier3_corrupt_healed
                    .fetch_add(1, Ordering::Relaxed);
                let healed = open_private_read_file(&path).ok()?;
                // SAFETY: Just atomically rewritten with valid in-process `precompiled` bytes.
                unsafe { Module::deserialize_open_file(engine, healed) }.ok()?
            }
        }
    };

    if !existed {
        GLOBAL_DUAL_SPEED_TELEMETRY
            .tier3_cwasm_persisted
            .fetch_add(1, Ordering::Relaxed);
        let writes = DISK_CWASM_WRITES_SINCE_PRUNE.fetch_add(1, Ordering::Relaxed) + 1;
        if writes.is_multiple_of(DISK_CWASM_PRUNE_INTERVAL) {
            let dir = cwasm_dir_for(&root, &tag);
            let _ = prune_disk_cwasm_dir_lru(
                &dir,
                disk_cwasm_max_bytes(),
                DEFAULT_DISK_CWASM_MAX_FILES,
            );
        }
    }
    Some(module)
}

const ASYNC_CWASM_WRITER_CAP: usize = 512;

struct AsyncCwasmWriteJob {
    engine: wasmtime::EngineWeak,
    root: PathBuf,
    tag: String,
    cache_key: [u8; 32],
    precompiled: Vec<u8>,
}

struct AsyncCwasmWriter {
    tx: std::sync::mpsc::SyncSender<AsyncCwasmWriteJob>,
    pending: Arc<(Mutex<usize>, Condvar)>,
}

static PENDING_ASYNC_DISK_WRITES: AtomicUsize = AtomicUsize::new(0);
static ASYNC_CWASM_WRITER: OnceLock<Option<AsyncCwasmWriter>> = OnceLock::new();

fn async_cwasm_writer() -> Option<&'static AsyncCwasmWriter> {
    ASYNC_CWASM_WRITER
        .get_or_init(|| {
            let (tx, rx) =
                std::sync::mpsc::sync_channel::<AsyncCwasmWriteJob>(ASYNC_CWASM_WRITER_CAP);
            let pending = Arc::new((Mutex::new(0usize), Condvar::new()));
            let worker_pending = Arc::clone(&pending);
            std::thread::Builder::new()
                .name("nanocell-os-jit-disk-writer".to_string())
                .spawn(move || {
                    crate::wasm_os::sync_util::set_utility_qos_self();
                    while let Ok(job) = rx.recv() {
                        let AsyncCwasmWriteJob {
                            engine: engine_weak,
                            root,
                            tag,
                            cache_key,
                            precompiled,
                        } = job;
                        let path = cwasm_file_path_for(&root, &tag, &cache_key);
                        let existed = open_private_read_file(&path).is_ok();
                        let written = if !existed {
                            write_private_cwasm_atomic(&path, &precompiled).is_ok()
                        } else {
                            false
                        };
                        // Free serialized `.cwasm` heap payload before reopening the file-backed
                        // mapping so peak RSS stays flat during background disk persistence.
                        drop(precompiled);
                        if written {
                            GLOBAL_DUAL_SPEED_TELEMETRY
                                .tier3_cwasm_persisted
                                .fetch_add(1, Ordering::Relaxed);
                            let writes =
                                DISK_CWASM_WRITES_SINCE_PRUNE.fetch_add(1, Ordering::Relaxed) + 1;
                            if writes.is_multiple_of(DISK_CWASM_PRUNE_INTERVAL) {
                                let dir = cwasm_dir_for(&root, &tag);
                                let _ = prune_disk_cwasm_dir_lru(
                                    &dir,
                                    disk_cwasm_max_bytes(),
                                    DEFAULT_DISK_CWASM_MAX_FILES,
                                );
                            }
                        }
                        // Swap `GLOBAL_JIT_CACHE`'s anonymous private-mmap `Module` for an
                        // OS-reclaimable file-backed `Module::deserialize_open_file` mapping
                        // off the foreground vCPU critical path.
                        if (existed || written)
                            && let Some(engine) = engine_weak.upgrade()
                            && let Ok(file) = open_private_read_file(&path)
                            // SAFETY: `path` is a private `0600` `.cwasm` produced by this
                            // compat-tagged engine inside our cache directory.
                            && let Ok(fb_module) =
                                unsafe { Module::deserialize_open_file(&engine, file) }
                        {
                            upgrade_global_jit_entry_to_file_backed(
                                &engine,
                                cache_key,
                                fb_module,
                            );
                        }
                        PENDING_ASYNC_DISK_WRITES.fetch_sub(1, Ordering::Release);
                        let mut count = lock_or_recover(&worker_pending.0);
                        *count = count.saturating_sub(1);
                        if *count == 0 {
                            worker_pending.1.notify_all();
                        }
                    }
                })
                .ok()
                .map(|_| AsyncCwasmWriter { tx, pending })
        })
        .as_ref()
}

/// Non-blocking enqueue of a precompiled `.cwasm` artifact to the background disk writer.
///
/// Moves `precompiled` off the foreground vCPU thread so cold compiles pay zero filesystem
/// syscalls (`mkstemp`/`write`/`chmod`/`rename`/`open`) on the critical path, then upgrades
/// the `GLOBAL_JIT_CACHE` entry in-place to a clean file-backed `.cwasm` mapping.
pub(super) fn enqueue_async_cwasm_persist(
    engine: &Engine,
    cache_key: [u8; 32],
    precompiled: Vec<u8>,
) {
    if precompiled.is_empty() || precompiled.len() > MAX_DISK_JIT_ENTRY_BYTES {
        return;
    }
    let Some(root) = ({
        let mut mgr = lock_or_recover(disk_jit_cache_manager());
        mgr.resolve_root()
    }) else {
        return;
    };
    let Some(writer) = async_cwasm_writer() else {
        return;
    };
    let tag = engine_compat_tag(engine);
    let job = AsyncCwasmWriteJob {
        engine: engine.weak(),
        root,
        tag,
        cache_key,
        precompiled,
    };
    {
        let mut count = lock_or_recover(&writer.pending.0);
        *count = count.saturating_add(1);
    }
    PENDING_ASYNC_DISK_WRITES.fetch_add(1, Ordering::AcqRel);
    if writer.tx.try_send(job).is_err() {
        PENDING_ASYNC_DISK_WRITES.fetch_sub(1, Ordering::Release);
        let mut count = lock_or_recover(&writer.pending.0);
        *count = count.saturating_sub(1);
        if *count == 0 {
            writer.pending.1.notify_all();
        }
    }
}

/// Wait for any in-flight background `.cwasm` disk writes to finish (O(1) ~1 ns fast path when
/// no writes are queued). Ensures deterministic read-your-own-writes across warm reloads and
/// clean VM shutdown.
pub(crate) fn flush_pending_async_cwasm_writes() {
    super::kwir_disk_cache::flush_pending_async_kwbin_writes();
    if PENDING_ASYNC_DISK_WRITES.load(Ordering::Acquire) == 0 {
        return;
    }
    let Some(writer) = ASYNC_CWASM_WRITER.get().and_then(Option::as_ref) else {
        return;
    };
    let deadline = Instant::now() + std::time::Duration::from_secs(5);
    let mut count = lock_or_recover(&writer.pending.0);
    while *count > 0 {
        let now = Instant::now();
        if now >= deadline {
            break;
        }
        let (guard, timed_out) =
            crate::wasm_os::sync_util::condvar_wait_timeout(&writer.pending.1, count, deadline - now);
        count = guard;
        if timed_out {
            break;
        }
    }
}

pub(super) fn try_load_from_disk_cache(
    engine: &Engine,
    wasm_hash: &[u8; 32],
    canonical_hash: Option<&[u8; 32]>,
) -> Option<(Module, JitImportLayout, usize, bool)> {
    if let Some(hit) = try_load_file_backed_cwasm(engine, wasm_hash, canonical_hash) {
        return Some(hit);
    }
    if PENDING_ASYNC_DISK_WRITES.load(Ordering::Acquire) > 0 {
        flush_pending_async_cwasm_writes();
        return try_load_file_backed_cwasm(engine, wasm_hash, canonical_hash);
    }
    None
}

