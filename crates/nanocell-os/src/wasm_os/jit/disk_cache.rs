use super::*;
use std::io::Read;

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
    pub(super) super_builders: HashMap<(String, bool), Arc<SuperJitBuilder>>,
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

pub(super) fn parse_super_jit_flag(val: Option<&str>) -> bool {
    // Default OFF: per-block Tier-3 file-backed `.cwasm` caching already provides 0-compile warm
    // restarts without multi-round background Super-Module recompilation CPU/RSS overhead.
    // Opt-in via `NANOCELL_SUPER_JIT=1` (e.g. for cross-fragment function stitching or AOT seeding).
    parse_env_bool(val, false)
}

#[cfg(test)]
static TEST_SUPER_JIT_OVERRIDE: std::sync::atomic::AtomicU8 =
    std::sync::atomic::AtomicU8::new(0);

/// RAII test guard enabling `super_jit_enabled()` across both the test thread and background
/// Tier-1 worker threads (callers hold `GLOBAL_DISK_CACHE_TEST_LOCK`).
#[cfg(test)]
pub(super) struct TestSuperJitGuard(u8);

#[cfg(test)]
impl TestSuperJitGuard {
    pub(super) fn enable() -> Self {
        let prev = TEST_SUPER_JIT_OVERRIDE.swap(2, Ordering::SeqCst);
        Self(prev)
    }
}

#[cfg(test)]
impl Drop for TestSuperJitGuard {
    fn drop(&mut self) {
        TEST_SUPER_JIT_OVERRIDE.store(self.0, Ordering::SeqCst);
    }
}

pub(super) fn super_jit_enabled() -> bool {
    #[cfg(test)]
    match TEST_SUPER_JIT_OVERRIDE.load(Ordering::SeqCst) {
        1 => return false,
        2 => return true,
        _ => {}
    }
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        parse_super_jit_flag(std::env::var("NANOCELL_SUPER_JIT").ok().as_deref())
    })
}

/// Remove a superseded/freed `kwemu` region-growth intermediate block from any already-active
/// [`SuperJitBuilder`] without spawning a new builder.
pub(super) fn discard_unbuilt_block_in_active_builders(wasm_hash: &[u8; 32]) {
    let builders: Vec<Arc<SuperJitBuilder>> = {
        let mgr = lock_or_recover(disk_jit_cache_manager());
        if mgr.super_builders.is_empty() {
            return;
        }
        mgr.super_builders.values().cloned().collect()
    };
    for builder in builders {
        builder.discard_unbuilt_block(wasm_hash);
    }
}

pub(super) fn super_jit_caps(has_hw_mmu: bool) -> u32 {
    compute_jit_caps(false, has_hw_mmu) as u32
}

pub(super) fn super_jit_builder_for_inner(
    engine: &Engine,
    has_hw_mmu: bool,
    fallback_cache_root: Option<&Path>,
) -> Option<(Arc<SuperJitBuilder>, bool)> {
    if !super_jit_enabled() {
        return None;
    }
    let tag = engine_compat_tag(engine);
    let key = (tag, has_hw_mmu);
    let root = {
        let mut mgr = lock_or_recover(disk_jit_cache_manager());
        if let Some(existing) = mgr.super_builders.get(&key) {
            return Some((Arc::clone(existing), false));
        }
        match mgr.resolve_root() {
            Some(r) => r,
            None => {
                if mgr.explicitly_disabled {
                    return None;
                }
                let fallback = fallback_cache_root?.to_path_buf();
                mgr.configured_root = Some(fallback.clone());
                fallback
            }
        }
    };
    let cfg = SuperJitBuilderConfig::new(root.clone(), super_jit_caps(has_hw_mmu));
    let spawned = Arc::new(SuperJitBuilder::spawn(engine.clone(), cfg, None).ok()?);
    // Auto-seed newly spawned builder with any compatible offline Whole-ELF AOT packs
    // BEFORE publishing into `super_builders` so concurrent readers observe seeded state.
    {
        let seeds = Arc::clone(&lock_or_recover(aot_pack_registry_manager()).seeds);
        for seed in seeds.iter().filter(|s| has_hw_mmu || !s.requires_hw_mmu) {
            spawned.seed_aot_wasm(&seed.wasm_bytes);
        }
    }
    let mut discard: Option<Arc<SuperJitBuilder>> = None;
    let out = {
        let mut mgr = lock_or_recover(disk_jit_cache_manager());
        if mgr.explicitly_disabled || mgr.configured_root.as_deref() != Some(root.as_path()) {
            discard = Some(spawned);
            None
        } else if let Some(existing) = mgr.super_builders.get(&key) {
            discard = Some(spawned);
            Some((Arc::clone(existing), false))
        } else {
            mgr.super_builders.insert(key, Arc::clone(&spawned));
            Some((spawned, true))
        }
    };
    drop(discard);
    out
}

pub(super) fn super_jit_builder_for(engine: &Engine, has_hw_mmu: bool) -> Option<Arc<SuperJitBuilder>> {
    super_jit_builder_for_inner(engine, has_hw_mmu, None).map(|(b, _)| b)
}

pub(super) fn accumulate_super_jit_stats(dst: &mut SuperJitStats, src: &SuperJitStats) {
    dst.blocks_recorded = dst.blocks_recorded.saturating_add(src.blocks_recorded);
    dst.blocks_deduped = dst.blocks_deduped.saturating_add(src.blocks_deduped);
    dst.blocks_skipped_oversized = dst
        .blocks_skipped_oversized
        .saturating_add(src.blocks_skipped_oversized);
    dst.builds_started = dst.builds_started.saturating_add(src.builds_started);
    dst.builds_succeeded = dst.builds_succeeded.saturating_add(src.builds_succeeded);
    dst.builds_failed = dst.builds_failed.saturating_add(src.builds_failed);
    dst.total_link_ms += src.total_link_ms;
    dst.total_precompile_ms += src.total_precompile_ms;
    dst.last_pack_members = dst.last_pack_members.saturating_add(src.last_pack_members);
    dst.last_pack_cwasm_bytes = dst
        .last_pack_cwasm_bytes
        .saturating_add(src.last_pack_cwasm_bytes);
    dst.pending_blocks = dst.pending_blocks.saturating_add(src.pending_blocks);
    dst.warm_pack_loaded |= src.warm_pack_loaded;
    dst.fn_groups_detected = dst
        .fn_groups_detected
        .saturating_add(src.fn_groups_detected);
    dst.fragments_reassembled = dst
        .fragments_reassembled
        .saturating_add(src.fragments_reassembled);
    dst.functions_stitched = dst
        .functions_stitched
        .saturating_add(src.functions_stitched);
    dst.hot_cold_outlined_fns = dst
        .hot_cold_outlined_fns
        .saturating_add(src.hot_cold_outlined_fns);
    dst.intra_fn_hops_eliminated = dst
        .intra_fn_hops_eliminated
        .saturating_add(src.intra_fn_hops_eliminated);
    dst.aot_seeded_modules = dst
        .aot_seeded_modules
        .saturating_add(src.aot_seeded_modules);
    dst.coalesce_epochs = dst.coalesce_epochs.saturating_add(src.coalesce_epochs);
}

/// Lightweight telemetry snapshot across active [`SuperJitBuilder`] instances for `engine`
/// without spawning any new builder thread. Returns `None` when no builder is active.
#[allow(dead_code)]
pub(crate) fn super_jit_stats(engine: &Engine) -> Option<SuperJitStats> {
    let tag = engine_compat_tag(engine);
    let builders: Vec<Arc<SuperJitBuilder>> = {
        let mgr = lock_or_recover(disk_jit_cache_manager());
        [false, true]
            .into_iter()
            .filter_map(|hw| mgr.super_builders.get(&(tag.clone(), hw)).cloned())
            .collect()
    };
    if builders.is_empty() {
        return None;
    }
    let mut agg = SuperJitStats::default();
    for b in builders {
        let snap = b.stats();
        accumulate_super_jit_stats(&mut agg, &snap);
    }
    Some(agg)
}

/// Lightweight telemetry snapshot for a specific `(engine, has_hw_mmu)` [`SuperJitBuilder`]
/// without spawning a new builder thread.
#[allow(dead_code)]
pub(crate) fn super_jit_stats_for(engine: &Engine, has_hw_mmu: bool) -> Option<SuperJitStats> {
    let tag = engine_compat_tag(engine);
    let builder = {
        let mgr = lock_or_recover(disk_jit_cache_manager());
        mgr.super_builders.get(&(tag, has_hw_mmu)).cloned()
    }?;
    Some(builder.stats())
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
    let mut old_builders: Vec<Arc<SuperJitBuilder>> = Vec::new();
    {
        let mut mgr = lock_or_recover(disk_jit_cache_manager());
        let Some(root) = effective_root else {
            mgr.explicitly_disabled = true;
            mgr.configured_root = None;
            old_builders.extend(mgr.super_builders.drain().map(|(_, b)| b));
            drop(mgr);
            drop(old_builders);
            return;
        };
        mgr.explicitly_disabled = false;
        if mgr.configured_root.as_deref() != Some(root.as_path()) {
            mgr.configured_root = Some(root);
            old_builders.extend(mgr.super_builders.drain().map(|(_, b)| b));
        }
    }
    drop(old_builders);
}

// ---------------------------------------------------------------------------
// Optional Pre-Built Distro ELF AOT Pack Registry (`BuildIdAotRegistry`)
// ---------------------------------------------------------------------------

#[derive(Clone)]
pub(super) struct DiscoveredAotSeed {
    pub(super) wasm_bytes: Vec<u8>,
    pub(super) requires_hw_mmu: bool,
}

#[derive(Default)]
pub(super) struct AotPackRegistryManager {
    pub(super) configured_dir: Option<PathBuf>,
    pub(super) registry: Option<Arc<BuildIdAotRegistry>>,
    pub(super) global_shedder_id: Option<ShedderId>,
    pub(super) seeds: Arc<Vec<DiscoveredAotSeed>>,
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

pub(super) fn sha256_hex_bytes(bytes: &[u8]) -> String {
    const LUT: &[u8; 16] = b"0123456789abcdef";
    let digest: [u8; 32] = Sha256::digest(bytes).into();
    let mut out = String::with_capacity(64);
    for b in digest {
        out.push(LUT[(b >> 4) as usize] as char);
        out.push(LUT[(b & 0x0f) as usize] as char);
    }
    out
}

pub(super) fn read_bounded_aot_wasm_file(path: &Path, max_bytes: usize) -> Option<Vec<u8>> {
    if max_bytes == 0 {
        return None;
    }
    let mut opts = OpenOptions::new();
    opts.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.custom_flags(libc::O_NOFOLLOW);
    }
    let file = opts.open(path).ok()?;
    let meta = file.metadata().ok()?;
    if !meta.is_file() {
        return None;
    }
    let len = usize::try_from(meta.len()).ok()?;
    if len == 0 || len > max_bytes {
        return None;
    }
    let mut buf = Vec::with_capacity(len);
    file.take((max_bytes as u64).saturating_add(1))
        .read_to_end(&mut buf)
        .ok()?;
    if buf.is_empty() || buf.len() > max_bytes {
        return None;
    }
    Some(buf)
}

/// Validate that a discovered offline Whole-ELF AOT `.wasm` module is structurally
/// compatible with `SuperJitBuilder` + `SharedMemory` (`env.memory`, optional
/// `env.guest_va`, optional `env.table`, no forbidden sandbox ops) and normalize
/// unshared `env.guest_va` limits flags so it unifies cleanly with HW-MMU JIT blocks.
pub(super) fn inspect_and_normalize_aot_seed_wasm(mut bytes: Vec<u8>) -> Option<DiscoveredAotSeed> {
    use wasmparser::{ExternalKind, Operator, Parser, Payload, TypeRef};

    if bytes.len() < 8 || &bytes[..4] != b"\0asm" {
        return None;
    }

    let mut has_guest_va = false;
    let mut has_exported_func = false;
    let mut guest_va_flags_to_share: Option<usize> = None;

    for payload in Parser::new(0).parse_all(&bytes) {
        let payload = payload.ok()?;
        match payload {
            Payload::ImportSection(reader) => {
                let section_range = reader.range();
                let mut mem_count = 0u32;
                let mut table_count = 0u32;
                for imp in reader.into_imports() {
                    let imp = imp.ok()?;
                    match (imp.module, imp.name, imp.ty) {
                        ("env", "memory", TypeRef::Memory(mty)) if mem_count == 0 => {
                            if !mty.shared || mty.maximum.is_none() {
                                return None;
                            }
                            mem_count += 1;
                        }
                        ("env", "guest_va", TypeRef::Memory(mty)) if mem_count == 1 => {
                            if mty.memory64 || mty.maximum.is_none() {
                                return None;
                            }
                            if !mty.shared {
                                let start = usize::try_from(section_range.start).ok()?;
                                let end = usize::try_from(section_range.end).ok()?;
                                let pos = find_guest_va_limits_flags_offset(&bytes, start..end)
                                    .filter(|&i| bytes.get(i) == Some(&0x01))?;
                                guest_va_flags_to_share = Some(pos);
                            }
                            has_guest_va = true;
                            mem_count += 1;
                        }
                        ("env", "table", TypeRef::Table(_)) if table_count == 0 => {
                            table_count += 1;
                        }
                        _ => return None,
                    }
                }
            }
            Payload::FunctionSection(reader) if reader.count() > MAX_SUPER_AOT_FUNCTIONS => {
                return None;
            }
            Payload::MemorySection(_)
            | Payload::TableSection(_)
            | Payload::ElementSection(_)
            | Payload::DataCountSection { .. }
            | Payload::DataSection(_)
            | Payload::StartSection { .. }
            | Payload::TagSection(_) => {
                return None;
            }
            Payload::ExportSection(reader) => {
                for exp in reader {
                    let exp = exp.ok()?;
                    if exp.kind == ExternalKind::Func {
                        has_exported_func = true;
                    }
                }
            }
            Payload::CodeSectionEntry(body) => {
                let mut ops = body.get_operators_reader().ok()?;
                while !ops.eof() {
                    match ops.read().ok()? {
                        Operator::MemoryGrow { .. }
                        | Operator::TableGrow { .. }
                        | Operator::TableSet { .. }
                        | Operator::TableCopy { .. }
                        | Operator::TableInit { .. }
                        | Operator::TableFill { .. }
                        | Operator::MemoryAtomicWait32 { .. }
                        | Operator::MemoryAtomicWait64 { .. } => return None,
                        _ => {}
                    }
                }
            }
            _ => {}
        }
    }

    if !has_exported_func {
        return None;
    }
    if let Some(pos) = guest_va_flags_to_share {
        bytes[pos] = 0x03;
    }
    Some(DiscoveredAotSeed {
        wasm_bytes: bytes,
        requires_hw_mmu: has_guest_va,
    })
}

/// Discover compatible `.kw-aot.wasm` (and manifest-verified `.wasm`) packs inside `dir`
/// under strict count/byte budgets for automatic seeding into [`SuperJitBuilder`].
pub(super) fn discover_aot_super_seeds(dir: &Path) -> Vec<DiscoveredAotSeed> {
    if !super_jit_enabled() {
        return Vec::new();
    }
    let Ok(read_dir) = fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut entries: Vec<(String, PathBuf)> = Vec::new();
    for entry in read_dir.flatten() {
        let path = entry.path();
        if let Some(fname) = path.file_name().and_then(|n| n.to_str()) {
            entries.push((fname.to_string(), path));
        }
    }
    entries.sort_by(|a, b| a.0.cmp(&b.0));

    let mut seeds: Vec<DiscoveredAotSeed> = Vec::new();
    let mut seen_files: HashSet<String> = HashSet::new();
    let mut total_bytes: usize = 0;

    // Pass 1: Manifest-backed packs (cryptographically verified against `manifest.wasm_sha256`).
    for (fname, path) in &entries {
        if seeds.len() >= MAX_AOT_SUPER_SEED_PACKS
            || total_bytes >= MAX_AOT_SUPER_SEED_TOTAL_BYTES
        {
            break;
        }
        if !fname.ends_with(".manifest.json") {
            continue;
        }
        let Ok(manifest) = AotPackManifest::load_from_path(path) else {
            continue;
        };
        let wasm_name = if !manifest.wasm_file.is_empty()
            && Path::new(&manifest.wasm_file).components().count() == 1
        {
            manifest.wasm_file.clone()
        } else {
            format!("pack-{}.wasm", manifest.build_id)
        };
        if !seen_files.insert(wasm_name.clone()) {
            continue;
        }
        let max_len = MAX_AOT_SUPER_SEED_SINGLE_BYTES
            .min(MAX_AOT_SUPER_SEED_TOTAL_BYTES.saturating_sub(total_bytes));
        let Some(raw) = read_bounded_aot_wasm_file(&dir.join(&wasm_name), max_len) else {
            continue;
        };
        if sha256_hex_bytes(&raw) != manifest.wasm_sha256 {
            continue;
        }
        if let Some(seed) = inspect_and_normalize_aot_seed_wasm(raw) {
            total_bytes = total_bytes.saturating_add(seed.wasm_bytes.len());
            seeds.push(seed);
        }
    }

    // Pass 2: Standalone `*.kw-aot.wasm` packs not already covered by a manifest.
    for (fname, path) in &entries {
        if seeds.len() >= MAX_AOT_SUPER_SEED_PACKS
            || total_bytes >= MAX_AOT_SUPER_SEED_TOTAL_BYTES
        {
            break;
        }
        if !fname.ends_with(".kw-aot.wasm") || !seen_files.insert(fname.clone()) {
            continue;
        }
        let max_len = MAX_AOT_SUPER_SEED_SINGLE_BYTES
            .min(MAX_AOT_SUPER_SEED_TOTAL_BYTES.saturating_sub(total_bytes));
        let Some(raw) = read_bounded_aot_wasm_file(path, max_len) else {
            continue;
        };
        if let Some(seed) = inspect_and_normalize_aot_seed_wasm(raw) {
            total_bytes = total_bytes.saturating_add(seed.wasm_bytes.len());
            seeds.push(seed);
        }
    }

    seeds
}

pub(super) fn seed_matching_super_builders(
    engine: &Engine,
    fallback_cache_root: Option<&Path>,
    seeds: &[DiscoveredAotSeed],
) {
    if seeds.is_empty() || !super_jit_enabled() {
        return;
    }
    let has_non_hw = seeds.iter().any(|s| !s.requires_hw_mmu);
    let has_hw = seeds.iter().any(|s| s.requires_hw_mmu);

    if has_non_hw
        && let Some((builder, newly_spawned)) =
            super_jit_builder_for_inner(engine, false, fallback_cache_root)
        && !newly_spawned
    {
        for seed in seeds.iter().filter(|s| !s.requires_hw_mmu) {
            builder.seed_aot_wasm(&seed.wasm_bytes);
        }
    }
    if has_hw
        && let Some((builder, newly_spawned)) =
            super_jit_builder_for_inner(engine, true, fallback_cache_root)
        && !newly_spawned
    {
        for seed in seeds {
            builder.seed_aot_wasm(&seed.wasm_bytes);
        }
    }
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
/// or `<cache_root>/aot-packs/`, register the registry with [`global_memory_coordinator`]
/// for automatic Stage 2/3 LRU shedding, and auto-seed matching [`SuperJitBuilder`] instances
/// with valid `.kw-aot.wasm` / manifest-verified packs under bounded budgets.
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
                mgr.seeds = Arc::new(Vec::new());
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
    let seeds = Arc::new(discover_aot_super_seeds(&dir));
    let new_shedder_id = register_aot_pack_shedder(&reg, global_memory_coordinator());
    let old_shedder = {
        let mut mgr = lock_or_recover(aot_pack_registry_manager());
        mgr.configured_dir = Some(dir);
        mgr.registry = Some(Arc::clone(&reg));
        mgr.seeds = Arc::clone(&seeds);
        mgr.global_shedder_id.replace(new_shedder_id)
    };
    if let Some(id) = old_shedder {
        global_memory_coordinator().unregister_shedder(id);
    }
    if !seeds.is_empty() {
        seed_matching_super_builders(engine, Some(cache_root), &seeds);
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
    crate::wasm_os::super_jit::canonical_codegen_hash_bytes(wasm_bytes)
}

/// Always-present canonical semantic Wasm SHA-256 hash for JIT module deduplication.
#[allow(dead_code)]
pub(crate) fn canonical_jit_wasm_hash(wasm_bytes: &[u8]) -> [u8; 32] {
    crate::wasm_os::super_jit::canonical_jit_wasm_hash(wasm_bytes)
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

