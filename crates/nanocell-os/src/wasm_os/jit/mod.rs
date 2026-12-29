//! Cranelift-backed `kw_host_jit_*` implementation for `unkernel`'s `kwemu` aarch64 JIT.
//!
//! Each compiled ARM64 basic block is emitted by the guest kernel as a small Wasm module
//! importing `env.memory` and `env.table` and exporting function `f`. Blocks are validated
//! structurally, compiled through a two-tier Cranelift pipeline under a bounded budget, and
//! synchronized across per-task `Store`s using a lock-free epoch check on task resume:
//!
//! - **Tier-0 Fast Baseline** (`tier0_jit_engine()`): `OptLevel::None` + `single_pass` regalloc
//!   with alias analysis and LICM disabled, precompiled and deserialized directly into the
//!   ABI-compatible `shared_engine()` (`OptLevel::Speed`) for low-latency first execution.
//! - **Tier-1 Background Optimizing Recompiler**: a lazy process-wide pool of background
//!   worker threads (`nanocell-os-jit-tier1-*`, `(avail / 2).clamp(1, 4)` workers) recompiles
//!   blocks with full `OptLevel::Speed` backtracking regalloc, upgrades the process-wide cache,
//!   persists compiled artifacts to the disk JIT packfile, and atomically swaps live matching
//!   slots via an epoch bump.
//! - **Persistent Disk JIT Cache**: append-only binary packfile keyed by
//!   `Engine::precompile_compatibility_hash()` with lazy per-hash deserialization on hit.

use std::borrow::Cow;
use std::collections::{BTreeSet, HashMap, HashSet, VecDeque};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock, RwLock, Weak};
use std::thread::ThreadId;
use std::time::Instant;

use sha2::{Digest, Sha256};
use wasmtime::{
    AsContextMut, Engine, Extern, Func, Inlining, Instance, Module, OptLevel, Ref,
    RegallocAlgorithm, Result, SharedMemory, Store, Table, format_err,
};

use crate::config::JitStatsSnapshot;
use crate::paths::{expand_tilde, resolve_os_image_cache_dir};
use crate::wasm_os::aot_pack::{
    AotPackManifest, BuildIdAotRegistry, RegistryStatsSnapshot, ResolvedAotExport,
};
use crate::wasm_os::artifacts::engine_compat_tag;
use crate::wasm_os::mem_pressure::{
    ContainerMemoryTier, FnShedder, MemoryPressureCoordinator, MemoryShedder, PressureLevel,
    STAGE_HOST_CACHES, ShedderId, global_memory_coordinator,
};
use crate::wasm_os::super_jit::{
    MAX_SUPER_AOT_FUNCTIONS, SuperJitBuilder, SuperJitBuilderConfig, SuperJitPack,
    SuperJitRuntime, SuperJitStats,
};
use crate::wasm_os::sync_util::{condvar_wait, lock_or_recover, read_or_recover, write_or_recover};
use crate::wasm_os::task_sched::{
    SlotDelta, SlotDeltaOp, TaskExecutionRole, TaskJitCursor, TaskJitSyncTracker,
};

const CAP_AVAILABLE: i32 = 1 << 0; // 1
const CAP_MEM32: i32 = 1 << 1; // 2
const CAP_SHARED: i32 = 1 << 3; // 8
const CAP_TABLE: i32 = 1 << 4; // 16
const CAP_SIMD: i32 = 1 << 5; // 32
const CAP_FMA: i32 = 1 << 6; // 64
const CAP_TAIL: i32 = 1 << 7; // 128
const CAP_V2: i32 = 1 << 8; // 256
const CAP_CHAIN: i32 = 1 << 9; // 512
const CAP_WIDE_MUL: i32 = 1 << 10; // 1024
const CAP_RELOCATABLE: i32 = 1 << 11; // 2048
const CAP_SDOT: i32 = 1 << 14; // 16384
const CAP_HW_MMU: i32 = 1 << 15; // 32768
/// Drop software `l_jl` instruction countdown in compiled loops (opt-in via `NANOCELL_OS_NO_BUDGET=1`;
/// default OFF because full Linux guests rely on `KW_EV_BUDGET` for timer ticks & `PTRACE_SINGLESTEP`).
const CAP_NO_BUDGET: i32 = 1 << 16; // 65536
/// Relaxed IEEE-754 fast-FP mode (opt-in via `NANOCELL_OS_FAST_FP=1`; default stays ARMv8 bit-exact).
const CAP_FAST_FP: i32 = 1 << 17; // 131072
/// Immutable RO `.text` zero-SMC sealing & 2-level RO leaf/mid callee inlining (default ON
/// independent of `CAP_HW_MMU`, since `kwemu` tracks RO `.text` via guest PTE `pte_x && !pte_w`
/// and software PFN bitmaps and preserves single-page RO-sealed slots across Linux `switch_mm`
/// and large `flushRange`; opt-out via `NANOCELL_OS_RO_ZERO_SMC=0`).
const CAP_RO_ZERO_SMC: i32 = 1 << 18; // 262144
/// Exact hardware-MMU mode with wider dominator spans & R+W hoist merging (default ON with `CAP_HW_MMU`).
const CAP_HW_MMU_EXACT: i32 = 1 << 19; // 524288
/// Host compiles eagerly (Wasmtime/Cranelift) and never calls `f(x, 0, irqp, jl)` to warm
/// up a lazy compiler: omit the dead `if (cpu == 0) return 0;` warmup shim from `func 0`
/// and private v2 cluster functions (`kwemu v0.3.2+`; opt-out via `NANOCELL_OS_NO_WARM=0`).
const CAP_NO_WARM: i32 = 1 << 20; // 1048576
#[cfg(test)]
const WARM_FLAG: i32 = 1;

fn parse_env_bool(val: Option<&str>, default: bool) -> bool {
    let Some(raw) = val else {
        return default;
    };
    match raw.trim().to_ascii_lowercase().as_str() {
        "" => default,
        "0" | "false" | "off" | "no" => false,
        "1" | "true" | "on" | "yes" => true,
        _ => default,
    }
}

fn ro_zero_smc_enabled() -> bool {
    parse_env_bool(
        std::env::var("NANOCELL_OS_RO_ZERO_SMC").ok().as_deref(),
        true,
    )
}

fn hw_mmu_exact_enabled() -> bool {
    let raw = std::env::var("NANOCELL_OS_HW_MMU_EXACT")
        .ok()
        .or_else(|| std::env::var("KWEMU_HW_MMU_EXACT").ok());
    parse_env_bool(raw.as_deref(), true)
}

fn no_budget_enabled() -> bool {
    parse_env_bool(std::env::var("NANOCELL_OS_NO_BUDGET").ok().as_deref(), false)
}

fn no_warm_enabled() -> bool {
    parse_env_bool(std::env::var("NANOCELL_OS_NO_WARM").ok().as_deref(), true)
}

/// Opt-in / tuning env var for Dual-Speed Cranelift Dynamic JIT Compilation (`0|1`, default OFF).
///
/// By default (`0`, single-round optimized mode), each hot block emitted by `kwemu` is compiled
/// **once** directly with the optimizing Tier-2 Cranelift engine (`OptLevel::Speed` +
/// `Backtracking` regalloc) and persisted directly to the file-backed `.cwasm` cache in a single
/// `Module::deserialize_open_file` pass—eliminating duplicate Tier-0 → Tier-2 recompilations,
/// background Cranelift CPU burn, and bimodal Tier-0 latency spikes.
///
/// When explicitly opted in (`1`), cold first-compile uses fast Tier-0 baseline (`OptLevel::None` +
/// `SinglePass` regalloc + `Inlining::No` + `branch_hinting(false)` + no alias analysis/LICM),
/// while hot blocks/regions upgrade asynchronously on the background Tier-2 optimizing pool.
pub const ENV_DUAL_SPEED_JIT: &str = "NANOCELL_OS_DUAL_SPEED_JIT";
/// Optional minimum Wasm byte size for immediate Tier-2 hot promotion on first compile
/// (`NANOCELL_OS_TIER2_MIN_BYTES`, default `512`). Smaller single-block modules stay at fast
/// Tier-0 until re-hit (`>= 2` hits) unless they carry multi-member region / `kwemu.fn` metadata.
pub const ENV_TIER2_MIN_BYTES: &str = "NANOCELL_OS_TIER2_MIN_BYTES";
pub(crate) const DEFAULT_TIER2_IMMEDIATE_MIN_BYTES: usize = 512;

fn parse_dual_speed_jit_flag(val: Option<&str>) -> bool {
    parse_env_bool(val, false)
}

fn dual_speed_jit_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        parse_dual_speed_jit_flag(std::env::var(ENV_DUAL_SPEED_JIT).ok().as_deref())
    })
}

fn parse_tier2_min_bytes(val: Option<&str>) -> usize {
    let Some(raw) = val.map(str::trim).filter(|s| !s.is_empty()) else {
        return DEFAULT_TIER2_IMMEDIATE_MIN_BYTES;
    };
    raw.parse::<usize>()
        .unwrap_or(DEFAULT_TIER2_IMMEDIATE_MIN_BYTES)
}

fn tier2_min_bytes_threshold() -> usize {
    static MIN_BYTES: OnceLock<usize> = OnceLock::new();
    *MIN_BYTES.get_or_init(|| {
        parse_tier2_min_bytes(std::env::var(ENV_TIER2_MIN_BYTES).ok().as_deref())
    })
}

thread_local! {
    /// Scoped per-thread override allowing a `SharedJitState` instance (e.g. in isolated A/B
    /// tests) to run `resolve_or_compile_jit_module` in dual-speed or single-speed mode without
    /// mutating process-wide environment variables.
    static SCOPED_DUAL_SPEED_OVERRIDE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

fn current_dual_speed_mode() -> bool {
    SCOPED_DUAL_SPEED_OVERRIDE.with(|c| c.get()).unwrap_or_else(dual_speed_jit_enabled)
}

fn with_scoped_dual_speed_mode<R>(mode: bool, f: impl FnOnce() -> R) -> R {
    struct Guard(Option<bool>);
    impl Drop for Guard {
        fn drop(&mut self) {
            SCOPED_DUAL_SPEED_OVERRIDE.with(|c| c.set(self.0));
        }
    }
    let prev = SCOPED_DUAL_SPEED_OVERRIDE.with(|c| c.replace(Some(mode)));
    let _guard = Guard(prev);
    f()
}

/// Lock-free telemetry counters for Dual-Speed Cranelift JIT compilation and Tier-3 `.cwasm`
/// persistent disk promotion.
#[allow(dead_code)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct DualSpeedJitTelemetry {
    pub dual_speed_enabled: bool,
    pub tier2_inlining_enabled: bool,
    pub tier2_min_bytes: usize,
    pub tier0_fast_compiles: u64,
    pub tier2_hot_upgrades: u64,
    pub tier2_skipped_cold: u64,
    pub tier0_total_compile_us: u64,
    pub tier2_total_compile_us: u64,
    pub single_speed_compiles: u64,
    pub single_speed_total_compile_us: u64,
    pub tier1_overflow_queued: u64,
    pub tier3_cwasm_persisted: u64,
    pub tier3_cwasm_hits: u64,
    pub tier3_cwasm_evictions: u64,
    pub tier3_corrupt_healed: u64,
    pub semantic_dedup_hits: u64,
    pub shared_cache_hits: u64,
}

#[derive(Default)]
struct DualSpeedTelemetryCounters {
    tier0_fast_compiles: AtomicU64,
    tier2_hot_upgrades: AtomicU64,
    tier2_skipped_cold: AtomicU64,
    tier0_total_compile_us: AtomicU64,
    tier2_total_compile_us: AtomicU64,
    single_speed_compiles: AtomicU64,
    single_speed_total_compile_us: AtomicU64,
    tier1_overflow_queued: AtomicU64,
    tier3_cwasm_persisted: AtomicU64,
    tier3_cwasm_hits: AtomicU64,
    tier3_cwasm_evictions: AtomicU64,
    tier3_corrupt_healed: AtomicU64,
    semantic_dedup_hits: AtomicU64,
    shared_cache_hits: AtomicU64,
}

impl DualSpeedTelemetryCounters {
    fn snapshot(&self, dual_speed_enabled: bool, tier2_min_bytes: usize) -> DualSpeedJitTelemetry {
        DualSpeedJitTelemetry {
            dual_speed_enabled,
            tier2_inlining_enabled: tier2_hot_inlining_enabled(),
            tier2_min_bytes,
            tier0_fast_compiles: self.tier0_fast_compiles.load(Ordering::Relaxed),
            tier2_hot_upgrades: self.tier2_hot_upgrades.load(Ordering::Relaxed),
            tier2_skipped_cold: self.tier2_skipped_cold.load(Ordering::Relaxed),
            tier0_total_compile_us: self.tier0_total_compile_us.load(Ordering::Relaxed),
            tier2_total_compile_us: self.tier2_total_compile_us.load(Ordering::Relaxed),
            single_speed_compiles: self.single_speed_compiles.load(Ordering::Relaxed),
            single_speed_total_compile_us: self
                .single_speed_total_compile_us
                .load(Ordering::Relaxed),
            tier1_overflow_queued: self.tier1_overflow_queued.load(Ordering::Relaxed),
            tier3_cwasm_persisted: self.tier3_cwasm_persisted.load(Ordering::Relaxed),
            tier3_cwasm_hits: self.tier3_cwasm_hits.load(Ordering::Relaxed),
            tier3_cwasm_evictions: self.tier3_cwasm_evictions.load(Ordering::Relaxed),
            tier3_corrupt_healed: self.tier3_corrupt_healed.load(Ordering::Relaxed),
            semantic_dedup_hits: self.semantic_dedup_hits.load(Ordering::Relaxed),
            shared_cache_hits: self.shared_cache_hits.load(Ordering::Relaxed),
        }
    }
}

static GLOBAL_DUAL_SPEED_TELEMETRY: DualSpeedTelemetryCounters =
    DualSpeedTelemetryCounters {
        tier0_fast_compiles: AtomicU64::new(0),
        tier2_hot_upgrades: AtomicU64::new(0),
        tier2_skipped_cold: AtomicU64::new(0),
        tier0_total_compile_us: AtomicU64::new(0),
        tier2_total_compile_us: AtomicU64::new(0),
        single_speed_compiles: AtomicU64::new(0),
        single_speed_total_compile_us: AtomicU64::new(0),
        tier1_overflow_queued: AtomicU64::new(0),
        tier3_cwasm_persisted: AtomicU64::new(0),
        tier3_cwasm_hits: AtomicU64::new(0),
        tier3_cwasm_evictions: AtomicU64::new(0),
        tier3_corrupt_healed: AtomicU64::new(0),
        semantic_dedup_hits: AtomicU64::new(0),
        shared_cache_hits: AtomicU64::new(0),
    };

/// Return process-wide Dual-Speed JIT & Tier-3 `.cwasm` promotion telemetry.
#[allow(dead_code)]
pub(crate) fn dual_speed_jit_telemetry() -> DualSpeedJitTelemetry {
    GLOBAL_DUAL_SPEED_TELEMETRY.snapshot(dual_speed_jit_enabled(), tier2_min_bytes_threshold())
}

/// Optional directory path for dumping guest-emitted `kwemu` JIT `.wasm` modules alongside
/// a `manifest.jsonl` sidecar for offline Wasm / Cranelift codegen diagnostics.
///
/// Unset by default; resolved once via [`OnceLock`] so the disabled hot path is a single
/// relaxed `Option::is_none()` check with zero runtime overhead.
pub const ENV_DUMP_HOT_WASM: &str = "NANOCELL_OS_DUMP_HOT_WASM";
const MAX_DUMPED_HOT_WASM_MODULES: usize = 500;

fn parse_dump_hot_wasm_dir(val: Option<&str>) -> Option<PathBuf> {
    let trimmed = val?.trim();
    if trimmed.is_empty() {
        return None;
    }
    Some(expand_tilde(Path::new(trimmed)))
}

#[inline]
fn dump_hot_wasm_dir() -> Option<&'static PathBuf> {
    static DUMP_DIR: OnceLock<Option<PathBuf>> = OnceLock::new();
    DUMP_DIR
        .get_or_init(|| parse_dump_hot_wasm_dir(std::env::var(ENV_DUMP_HOT_WASM).ok().as_deref()))
        .as_ref()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct HotWasmDumpMeta {
    pc: u64,
    is_region: bool,
    is_ro_sealed: bool,
    member_count: usize,
}

fn extract_hot_wasm_dump_meta(wasm_bytes: &[u8]) -> HotWasmDumpMeta {
    use crate::wasm_os::super_jit::{FnFragmentMeta, KWEMU_FN_SECTION_NAME};
    use wasmparser::{Parser, Payload};

    let mut pc = 0u64;
    let mut is_region = false;
    let mut is_ro_sealed = false;
    let mut member_count = 0usize;
    let mut defined_funcs = 0usize;
    let mut saw_fn_meta = false;

    for payload in Parser::new(0).parse_all(wasm_bytes) {
        let Ok(payload) = payload else {
            break;
        };
        match payload {
            Payload::FunctionSection(reader) => {
                defined_funcs = reader.count() as usize;
            }
            Payload::CustomSection(reader) => match reader.name() {
                name if name == KWEMU_FN_SECTION_NAME => {
                    if let Ok(meta) = FnFragmentMeta::parse_payload(reader.data()) {
                        saw_fn_meta = true;
                        pc = if meta.entry_pc != 0 {
                            meta.entry_pc
                        } else {
                            meta.fn_entry_pc
                        };
                        member_count = meta.member_pcs.len().max(1);
                        is_region = meta.member_pcs.len() > 1 || meta.is_fragment();
                        is_ro_sealed |= meta.is_ro_sealed();
                    }
                }
                "kwemu.ro" if reader.data().first().copied().unwrap_or(0) != 0 => {
                    is_ro_sealed = true;
                }
                _ => {}
            },
            _ => {}
        }
    }

    if !saw_fn_meta {
        member_count = defined_funcs.max(1);
        is_region = defined_funcs > 1;
    }

    HotWasmDumpMeta {
        pc,
        is_region,
        is_ro_sealed,
        member_count,
    }
}

#[derive(Default)]
struct HotWasmDumpState {
    seen_hashes: HashSet<[u8; 32]>,
    dumped_count: usize,
    dir_created: bool,
}

fn dump_hot_wasm_to_dir(
    dir: &Path,
    state: &mut HotWasmDumpState,
    slot: u32,
    wasm_bytes: &[u8],
    compile_us: u64,
    max_modules: usize,
) -> Option<PathBuf> {
    if wasm_bytes.is_empty() || state.dumped_count >= max_modules {
        return None;
    }
    let wasm_hash: [u8; 32] = Sha256::digest(wasm_bytes).into();
    if !state.seen_hashes.insert(wasm_hash) {
        return None;
    }
    if !state.dir_created {
        if fs::create_dir_all(dir).is_err() {
            state.seen_hashes.remove(&wasm_hash);
            return None;
        }
        state.dir_created = true;
    }

    let meta = extract_hot_wasm_dump_meta(wasm_bytes);
    let base_filename = format!("slot_{slot}_pc_{:x}_{}B.wasm", meta.pc, wasm_bytes.len());
    let (filename, wasm_path) = {
        let candidate = dir.join(&base_filename);
        if candidate.exists() {
            let short = &hash32_hex(&wasm_hash)[..8];
            let unique = format!(
                "slot_{slot}_pc_{:x}_{}B_{short}.wasm",
                meta.pc,
                wasm_bytes.len()
            );
            let path = dir.join(&unique);
            (unique, path)
        } else {
            (base_filename, candidate)
        }
    };
    if fs::write(&wasm_path, wasm_bytes).is_err() {
        state.seen_hashes.remove(&wasm_hash);
        return None;
    }

    state.dumped_count += 1;
    let manifest_path = dir.join("manifest.jsonl");
    if let Ok(mut file) = OpenOptions::new()
        .create(true)
        .append(true)
        .open(manifest_path)
    {
        let _ = writeln!(
            file,
            r#"{{"slot":{slot},"pc":"0x{:x}","wasm_bytes":{},"compile_us":{compile_us},"is_region":{},"is_ro_sealed":{},"member_count":{},"file":"{filename}"}}"#,
            meta.pc,
            wasm_bytes.len(),
            meta.is_region,
            meta.is_ro_sealed,
            meta.member_count,
        );
    }
    Some(wasm_path)
}

#[inline]
fn maybe_dump_hot_wasm(slot: u32, wasm_bytes: &[u8], started_at: Instant) {
    let Some(dir) = dump_hot_wasm_dir() else {
        return;
    };
    static STATE: OnceLock<Mutex<HotWasmDumpState>> = OnceLock::new();
    let compile_us = started_at.elapsed().as_micros() as u64;
    let mut state = lock_or_recover(STATE.get_or_init(|| Mutex::new(HotWasmDumpState::default())));
    let _ = dump_hot_wasm_to_dir(
        dir,
        &mut state,
        slot,
        wasm_bytes,
        compile_us,
        MAX_DUMPED_HOT_WASM_MODULES,
    );
}

fn fast_fp_enabled() -> bool {
    parse_env_bool(std::env::var("NANOCELL_OS_FAST_FP").ok().as_deref(), false)
}

pub(super) fn compute_jit_caps(memory64: bool, has_hw_mmu: bool) -> i32 {
    let mut caps = CAP_AVAILABLE
        | if memory64 { 0 } else { CAP_MEM32 }
        | CAP_SHARED
        | CAP_TABLE
        | probed_shared_engine_caps();
    if !memory64 && has_hw_mmu {
        caps |= CAP_HW_MMU;
        if hw_mmu_exact_enabled() {
            caps |= CAP_HW_MMU_EXACT;
        }
    }
    if ro_zero_smc_enabled() {
        caps |= CAP_RO_ZERO_SMC;
    }
    if no_warm_enabled() {
        caps |= CAP_NO_WARM;
    }
    if no_budget_enabled() {
        caps |= CAP_NO_BUDGET;
    }
    if fast_fp_enabled() {
        caps |= CAP_FAST_FP;
    }
    caps
}

pub(crate) const MAX_JIT_MODULE_BYTES: usize = 64 * 1024;
const MAX_JIT_FUNCTIONS: u32 = 256;
const MAX_LIVE_JIT_SLOTS: usize = 16_384;
const MAX_JIT_INPUT_BYTES: usize = 32 << 20;
const MAX_JIT_NATIVE_BYTES: usize = 128 << 20;
const MAX_JIT_INSTANCES: usize = 65_536;
const MAX_GLOBAL_JIT_CACHE_ENTRIES: usize = 2048;
const MAX_GLOBAL_JIT_CACHE_BYTES: usize = 64 << 20;
const MAX_NEGATIVE_JIT_CACHE_ENTRIES: usize = 256;
/// Maximum older `SuperJitRuntime` instances retained per task alongside the active `super_rt`
/// when a newer pack does not cover every currently-active `env.table` slot.
const MAX_RETAINED_SUPER_RTS: usize = 3;

/// Estimate the resident native code footprint charged to `GlobalJitModuleCache` / `JitBudget`
/// without 16 KiB host-page ELF section padding inflation (e.g., Apple Silicon macOS).
///
/// Wasmtime's `Module::image_range()` spans the entire `.cwasm` ELF image where every section
/// (header, `.text`, `.wasmtime.info`, trap/address maps) is aligned to the host page size
/// (16 KiB on Apple Silicon → 64–112 KiB even for a tiny 500 B JIT block).
///
/// - For **file-backed** `.cwasm` mappings (`Module::deserialize_open_file`), cold ELF metadata
///   pages are clean OS-reclaimable file cache and remain unfaulted on the hot path; we account
///   actual compiled machine code (`sum(func.len)`) rounded up to 4 KiB (clamped to `image_range`).
/// - For **anonymous in-memory** modules (`Module::deserialize`, e.g., Tier-0 baseline), we
///   account compiled code plus one 4 KiB metadata page (clamped to `image_range`).
pub(super) fn accounted_module_native_bytes(module: &Module, file_backed: bool) -> usize {
    let image = module.image_range();
    let image_bytes = (image.end as usize).saturating_sub(image.start as usize);
    if image_bytes == 0 {
        return 0;
    }
    let func_code_bytes: usize = module.functions().map(|f| f.len).sum();
    if file_backed {
        let rounded_code = func_code_bytes.max(1).saturating_add(4095) & !4095usize;
        return rounded_code.min(image_bytes);
    }
    let est = func_code_bytes
        .saturating_add(4096)
        .saturating_add(4095)
        & !4095usize;
    est.min(image_bytes).max(1)
}

const TIER1_QUEUE_CAP: usize = 2048;
/// Reserved high-priority overflow headroom so hot Tier-2 / Tier-3 `.cwasm` promotions are
/// never silently dropped even when `TIER1_QUEUE_CAP` is saturated during compilation bursts.
const TIER1_HOT_OVERFLOW_CAP: usize = 512;
const MAX_WAITERS_PER_HASH: usize = 64;
const MAX_HOTNESS_TRACKER_ENTRIES: usize = 4096;

const MAX_DISK_JIT_ENTRY_BYTES: usize = 4 << 20;

const MAX_AOT_SUPER_SEED_PACKS: usize = 16;
const MAX_AOT_SUPER_SEED_SINGLE_BYTES: usize = 4 << 20;
const MAX_AOT_SUPER_SEED_TOTAL_BYTES: usize = 16 << 20;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) enum JitTier {
    Tier0,
    Tier1,
}

/// Process-wide weak-reference registry assigning a stable, monotonic `u64` identifier to each
/// live Wasmtime [`Engine`] without preventing dropped engines from freeing resources.
struct EngineIdRegistry {
    next_id: u64,
    entries: Vec<(u64, wasmtime::EngineWeak)>,
}

impl Default for EngineIdRegistry {
    fn default() -> Self {
        Self {
            next_id: 1,
            entries: Vec::new(),
        }
    }
}

fn engine_id_for(engine: &Engine) -> u64 {
    static REGISTRY: OnceLock<Mutex<EngineIdRegistry>> = OnceLock::new();
    let mut reg = lock_or_recover(REGISTRY.get_or_init(|| Mutex::new(EngineIdRegistry::default())));
    let mut found: Option<u64> = None;
    reg.entries.retain(|(id, weak)| {
        let Some(live) = weak.upgrade() else {
            return false;
        };
        if found.is_none() && Engine::same(&live, engine) {
            found = Some(*id);
        }
        true
    });
    if let Some(id) = found {
        return id;
    }
    let id = reg.next_id;
    reg.next_id = reg.next_id.saturating_add(1);
    reg.entries.push((id, engine.weak()));
    id
}

/// Composite cache key isolating process-wide shared immutable [`Module`]s by `(engine_id, tier,
/// semantic_hash)` so multiple engines and compilation tiers coexist cleanly without overwriting
/// each other and with zero mutable table/slot sharing across VMs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct GlobalJitCacheKey {
    engine_id: u64,
    tier: JitTier,
    semantic_hash: [u8; 32],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum JitImportKind {
    Memory,
    GuestVa,
    Table,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct JitImportLayout {
    kinds: [Option<JitImportKind>; 3],
    len: u8,
}

impl JitImportLayout {
    #[cfg(test)]
    const NONE: Self = Self {
        kinds: [None, None, None],
        len: 0,
    };

    #[inline]
    fn as_slice(&self) -> &[Option<JitImportKind>] {
        &self.kinds[..self.len as usize]
    }
}

#[derive(Clone)]
struct CachedJitModule {
    module: Module,
    import_layout: JitImportLayout,
    native_bytes: usize,
    tier: JitTier,
    /// Raw SHA-256 of the Wasm bytes that originally populated this cache entry (used to
    /// distinguish exact hits from canonical semantic / branch-hint deduplication hits).
    raw_wasm_hash: [u8; 32],
}

struct GlobalJitEntry {
    cached: CachedJitModule,
    last_used: u64,
}

enum GlobalJitLookup {
    Hit {
        cached: CachedJitModule,
        semantic_dedup: bool,
    },
    NegativeHit,
    Miss,
}

#[derive(Default)]
struct GlobalJitModuleCache {
    map: rustc_hash::FxHashMap<GlobalJitCacheKey, GlobalJitEntry>,
    /// O(log N) LRU index `(last_used_tick, key)` replacing O(N) `min_by_key` scans.
    lru: BTreeSet<(u64, GlobalJitCacheKey)>,
    total_native_bytes: usize,
    /// Optional explicit byte budget override (e.g. `Tiny256 = 16 MiB`, `Tight512 = 32 MiB`).
    /// When `None`, derives the cap dynamically from [`global_memory_coordinator`].
    max_bytes_override: Option<usize>,
    access_clock: u64,
    lru_evictions: u64,
    /// Bounded negative compilation/validation cache (keyed by raw `wasm_hash`) so malformed
    /// or invalid Wasm blocks do not repeatedly re-enter validation or Cranelift.
    failed_hashes: HashSet<[u8; 32]>,
    failed_order: VecDeque<[u8; 32]>,
    negative_cache_hits: AtomicU64,
    shared_cache_hits: AtomicU64,
    semantic_dedup_hits: AtomicU64,
}

impl GlobalJitModuleCache {
    #[inline]
    fn effective_max_bytes(&self) -> usize {
        self.max_bytes_override
            .unwrap_or_else(|| {
                global_memory_coordinator()
                    .jit_module_cache_budget_bytes()
                    .min(MAX_GLOBAL_JIT_CACHE_BYTES)
            })
            .min(MAX_GLOBAL_JIT_CACHE_BYTES)
    }

    #[inline]
    fn next_access_tick(&mut self) -> u64 {
        self.access_clock = self.access_clock.wrapping_add(1);
        self.access_clock
    }

    fn get_exact_key(
        &mut self,
        key: GlobalJitCacheKey,
        engine: &Engine,
    ) -> Option<CachedJitModule> {
        let old_tick = {
            let entry = self.map.get(&key)?;
            if !Engine::same(engine, entry.cached.module.engine()) {
                return None;
            }
            entry.last_used
        };
        let tick = self.next_access_tick();
        self.lru.remove(&(old_tick, key));
        self.lru.insert((tick, key));
        let entry = self.map.get_mut(&key)?;
        entry.last_used = tick;
        Some(entry.cached.clone())
    }

    /// Look up `semantic_hash` for `engine`, always preferring `JitTier::Tier1` (optimized)
    /// over `JitTier::Tier0` (baseline). When `allow_tier0` is `false` (single-speed mode),
    /// only `JitTier::Tier1` entries satisfy the lookup.
    fn get_for_mode(
        &mut self,
        semantic_hash: &[u8; 32],
        engine: &Engine,
        allow_tier0: bool,
    ) -> Option<CachedJitModule> {
        let eid = engine_id_for(engine);
        let t1_key = GlobalJitCacheKey {
            engine_id: eid,
            tier: JitTier::Tier1,
            semantic_hash: *semantic_hash,
        };
        if let Some(hit) = self.get_exact_key(t1_key, engine) {
            return Some(hit);
        }
        if allow_tier0 {
            let t0_key = GlobalJitCacheKey {
                engine_id: eid,
                tier: JitTier::Tier0,
                semantic_hash: *semantic_hash,
            };
            return self.get_exact_key(t0_key, engine);
        }
        None
    }

    #[cfg(test)]
    fn get(&mut self, semantic_hash: &[u8; 32], engine: &Engine) -> Option<CachedJitModule> {
        self.get_for_mode(semantic_hash, engine, true)
    }

    fn lookup_for_mode(
        &mut self,
        raw_wasm_hash: &[u8; 32],
        semantic_hash: &[u8; 32],
        engine: &Engine,
        allow_tier0: bool,
    ) -> GlobalJitLookup {
        if let Some(cached) = self.get_for_mode(semantic_hash, engine, allow_tier0) {
            let semantic_dedup = cached.raw_wasm_hash != *raw_wasm_hash;
            self.shared_cache_hits.fetch_add(1, Ordering::Relaxed);
            GLOBAL_DUAL_SPEED_TELEMETRY
                .shared_cache_hits
                .fetch_add(1, Ordering::Relaxed);
            if semantic_dedup {
                self.semantic_dedup_hits.fetch_add(1, Ordering::Relaxed);
                GLOBAL_DUAL_SPEED_TELEMETRY
                    .semantic_dedup_hits
                    .fetch_add(1, Ordering::Relaxed);
            }
            return GlobalJitLookup::Hit {
                cached,
                semantic_dedup,
            };
        }
        if self.failed_hashes.contains(raw_wasm_hash) {
            self.negative_cache_hits.fetch_add(1, Ordering::Relaxed);
            return GlobalJitLookup::NegativeHit;
        }
        GlobalJitLookup::Miss
    }

    #[cfg(test)]
    fn lookup(&mut self, key: &[u8; 32], engine: &Engine) -> GlobalJitLookup {
        self.lookup_for_mode(key, key, engine, true)
    }

    #[cfg(test)]
    fn is_failed(&self, key: &[u8; 32]) -> bool {
        self.failed_hashes.contains(key)
    }

    #[cfg(test)]
    fn remove_semantic_hash(&mut self, semantic_hash: &[u8; 32]) {
        let keys: Vec<GlobalJitCacheKey> = self
            .map
            .keys()
            .copied()
            .filter(|k| k.semantic_hash == *semantic_hash)
            .collect();
        for key in keys {
            if let Some(ev) = self.map.remove(&key) {
                self.lru.remove(&(ev.last_used, key));
                self.total_native_bytes = self
                    .total_native_bytes
                    .saturating_sub(ev.cached.native_bytes);
            }
        }
    }

    fn record_failure(&mut self, raw_wasm_hash: [u8; 32]) {
        if self.failed_hashes.insert(raw_wasm_hash) {
            self.failed_order.push_back(raw_wasm_hash);
            while self.failed_hashes.len() > MAX_NEGATIVE_JIT_CACHE_ENTRIES {
                let Some(evict_key) = self.failed_order.pop_front() else {
                    break;
                };
                self.failed_hashes.remove(&evict_key);
            }
        }
    }

    /// Evict the single least-recently-used entry in O(log N), returning its reclaimed native bytes.
    fn evict_one_lru(&mut self) -> Option<usize> {
        while let Some((tick, evict_key)) = self.lru.pop_first() {
            if self.map.get(&evict_key).is_some_and(|e| e.last_used == tick) {
                let evicted = self.map.remove(&evict_key)?;
                self.total_native_bytes = self
                    .total_native_bytes
                    .saturating_sub(evicted.cached.native_bytes);
                self.lru_evictions += 1;
                return Some(evicted.cached.native_bytes);
            }
        }
        None
    }

    /// Evict least-recently-used entries until `total_native_bytes <= target_max_bytes` and
    /// return the total bytes reclaimed.
    fn evict_lru_to_bytes(&mut self, target_max_bytes: usize) -> usize {
        let mut reclaimed = 0usize;
        while self.total_native_bytes > target_max_bytes {
            let Some(bytes) = self.evict_one_lru() else {
                break;
            };
            reclaimed = reclaimed.saturating_add(bytes);
        }
        reclaimed
    }

    /// Reclaim at least `reclaim_target` bytes in strict LRU order (e.g. on `PressureLevel::Soft`).
    fn evict_lru_bytes(&mut self, reclaim_target: usize) -> usize {
        if reclaim_target == 0 || self.map.is_empty() {
            return 0;
        }
        let target_max = self.total_native_bytes.saturating_sub(reclaim_target);
        self.evict_lru_to_bytes(target_max)
    }

    /// Enforce strict byte budget for `tier` (`Tiny256 = 16 MiB`, `Tight512 = 32 MiB`,
    /// `Medium/Large = 64 MiB`), immediately evicting excess LRU entries if needed.
    #[allow(dead_code)]
    fn set_budget_for_tier(&mut self, tier: ContainerMemoryTier) -> usize {
        let cap = tier
            .jit_module_cache_budget_bytes()
            .min(MAX_GLOBAL_JIT_CACHE_BYTES);
        self.max_bytes_override = Some(cap);
        self.evict_lru_to_bytes(cap)
    }

    fn insert(&mut self, semantic_hash: [u8; 32], entry: CachedJitModule) {
        let mut max_bytes = self.effective_max_bytes();
        if global_memory_coordinator().cached_level() >= PressureLevel::Soft {
            max_bytes = (max_bytes / 2).max(1);
        }
        if entry.native_bytes > max_bytes {
            return;
        }
        self.failed_hashes.remove(&entry.raw_wasm_hash);
        let eid = engine_id_for(entry.module.engine());
        let key = GlobalJitCacheKey {
            engine_id: eid,
            tier: entry.tier,
            semantic_hash,
        };
        let tick = self.next_access_tick();

        // Never downgrade an existing Tier-1 entry for the same `(engine_id, semantic_hash)`.
        if entry.tier == JitTier::Tier0 {
            let t1_key = GlobalJitCacheKey {
                engine_id: eid,
                tier: JitTier::Tier1,
                semantic_hash,
            };
            if let Some(prev_t1) = self.map.get_mut(&t1_key)
                && Engine::same(prev_t1.cached.module.engine(), entry.module.engine())
            {
                let old_tick = prev_t1.last_used;
                prev_t1.last_used = tick;
                self.lru.remove(&(old_tick, t1_key));
                self.lru.insert((tick, t1_key));
                return;
            }
        } else {
            // Promoting to Tier-1 supersedes any Tier-0 baseline entry for the same
            // `(engine_id, semantic_hash)` so we never hold duplicate copies in RAM.
            let t0_key = GlobalJitCacheKey {
                engine_id: eid,
                tier: JitTier::Tier0,
                semantic_hash,
            };
            if let Some(prev_t0) = self.map.remove(&t0_key) {
                self.lru.remove(&(prev_t0.last_used, t0_key));
                self.total_native_bytes = self
                    .total_native_bytes
                    .saturating_sub(prev_t0.cached.native_bytes);
            }
        }

        let new_bytes = entry.native_bytes;
        let wrapped = GlobalJitEntry {
            cached: entry,
            last_used: tick,
        };
        if let Some(prev) = self.map.insert(key, wrapped) {
            self.lru.remove(&(prev.last_used, key));
            self.total_native_bytes = self
                .total_native_bytes
                .saturating_sub(prev.cached.native_bytes);
        }
        self.total_native_bytes = self.total_native_bytes.saturating_add(new_bytes);
        self.lru.insert((tick, key));
        while self.map.len() > MAX_GLOBAL_JIT_CACHE_ENTRIES
            || self.total_native_bytes > max_bytes
        {
            if self.evict_one_lru().is_none() {
                break;
            }
        }
    }

    /// Replace an existing Tier-1 anonymous `Module` in-place with an OS-reclaimable
    /// file-backed `Module` after async `.cwasm` disk persistence completes.
    fn upgrade_to_file_backed(
        &mut self,
        engine: &Engine,
        semantic_hash: [u8; 32],
        fb_module: Module,
    ) -> bool {
        let key = GlobalJitCacheKey {
            engine_id: engine_id_for(engine),
            tier: JitTier::Tier1,
            semantic_hash,
        };
        let Some(entry) = self.map.get_mut(&key) else {
            return false;
        };
        if !Engine::same(entry.cached.module.engine(), engine) {
            return false;
        }
        let new_bytes = accounted_module_native_bytes(&fb_module, true);
        self.total_native_bytes = self
            .total_native_bytes
            .saturating_sub(entry.cached.native_bytes)
            .saturating_add(new_bytes);
        entry.cached.module = fb_module;
        entry.cached.native_bytes = new_bytes;
        true
    }
}

pub(super) fn upgrade_global_jit_entry_to_file_backed(
    engine: &Engine,
    semantic_hash: [u8; 32],
    fb_module: Module,
) -> bool {
    lock_or_recover(global_jit_cache()).upgrade_to_file_backed(engine, semantic_hash, fb_module)
}

static GLOBAL_JIT_CACHE: OnceLock<Mutex<GlobalJitModuleCache>> = OnceLock::new();
static GLOBAL_JIT_SHEDDER_REGISTERED: OnceLock<ShedderId> = OnceLock::new();
static FILE_BACKED_CWASM_HITS: AtomicU64 = AtomicU64::new(0);

/// Register a Stage 2 (`STAGE_HOST_CACHES`) LRU [`MemoryShedder`] for `GLOBAL_JIT_CACHE` on
/// `coordinator`, enforcing `16 MiB` (`Tiny256`) / `32 MiB` (`Tight512`) budgets and evicting
/// cold JIT modules on `PressureLevel::Soft`.
#[allow(dead_code)]
pub(crate) fn register_global_jit_cache_shedder(
    coordinator: &MemoryPressureCoordinator,
) -> ShedderId {
    let tier_cap = coordinator
        .jit_module_cache_budget_bytes()
        .min(MAX_GLOBAL_JIT_CACHE_BYTES);
    let shedder = Arc::new(FnShedder::new(
        STAGE_HOST_CACHES,
        "global_jit_module_cache_lru",
        move |target_bytes| {
            let mut cache = lock_or_recover(global_jit_cache());
            // First trim down to the tier's strict cap (`16 MiB` Tiny256 / `32 MiB` Tight512).
            let mut reclaimed = cache.evict_lru_to_bytes(tier_cap);
            if reclaimed < target_bytes {
                reclaimed = reclaimed.saturating_add(
                    cache.evict_lru_bytes(target_bytes.saturating_sub(reclaimed)),
                );
            } else if target_bytes == 0 && cache.total_native_bytes > tier_cap / 2 {
                reclaimed = reclaimed.saturating_add(cache.evict_lru_to_bytes(tier_cap / 2));
            }
            reclaimed
        },
    ));
    coordinator.register_shedder(shedder)
}

fn global_jit_cache() -> &'static Mutex<GlobalJitModuleCache> {
    let cache = GLOBAL_JIT_CACHE.get_or_init(|| Mutex::new(GlobalJitModuleCache::default()));
    let _ = GLOBAL_JIT_SHEDDER_REGISTERED
        .get_or_init(|| register_global_jit_cache_shedder(global_memory_coordinator()));
    cache
}

#[allow(dead_code)]
pub(crate) fn file_backed_cwasm_hits() -> u64 {
    FILE_BACKED_CWASM_HITS.load(Ordering::Relaxed)
}

/// Fast Tier-0 Cranelift baseline [`Engine`] configured to be binary ABI-compatible with
/// `vm::shared_engine()` (`OptLevel::Speed`), using `OptLevel::None` + single-pass regalloc
/// with inlining, branch-hint layout, alias analysis, LICM, and CLIF verifier disabled to
/// minimize first-compile stall latency.
fn tier0_jit_engine() -> Result<Engine> {
    static ENGINE: OnceLock<std::result::Result<Engine, String>> = OnceLock::new();
    let cached = ENGINE.get_or_init(|| {
        let mut cfg = crate::wasm_os::vm::base_vm_config();
        cfg.parallel_compilation(false);
        cfg.cranelift_opt_level(OptLevel::None);
        cfg.cranelift_regalloc_algorithm(RegallocAlgorithm::SinglePass);
        cfg.compiler_inlining(Inlining::No);
        // Wasmtime's `serialization::check_compatible` explicitly ignores `branch_hinting` so
        // cold Tier-0 can skip parsing/applying hundreds of branch hints per multi-member region
        // while still deserializing zero-copy into `shared_engine()`.
        cfg.wasm_branch_hinting(false);
        // SAFETY: Valid Cranelift backend settings that only trade codegen optimization effort
        // for compile speed while preserving full ABI compatibility with `shared_engine()`.
        unsafe {
            cfg.cranelift_flag_set("enable_alias_analysis", "false");
            cfg.cranelift_flag_set("enable_licm", "false");
            cfg.cranelift_flag_set("enable_verifier", "false");
        }
        Engine::new(&cfg).map_err(|e| format!("failed to initialize Tier-0 JIT engine: {e}"))
    });
    cached.clone().map_err(|e| format_err!("{e}"))
}

fn parallel_jit_compile_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        parse_env_bool(
            std::env::var("NANOCELL_OS_PARALLEL_JIT_COMPILE")
                .ok()
                .as_deref(),
            true,
        )
    })
}

/// Select the bounded Rayon thread count for parallel Tier-2 guest JIT compilation.
///
/// Defaults to `2` on multi-core hosts (override via `NANOCELL_OS_JIT_COMPILE_THREADS`, or
/// fallback to `RAYON_NUM_THREADS`) so multi-function `kwemu` modules compile in parallel
/// without spawning Wasmtime's default 10-16 thread global Rayon pool and its per-thread
/// Cranelift allocator arenas.
fn select_jit_compile_rayon_threads(
    jit_threads_env: Option<&str>,
    rayon_env: Option<&str>,
    host_cpus: usize,
) -> usize {
    let cap = host_cpus.clamp(1, 16);
    for raw in [jit_threads_env, rayon_env].into_iter().flatten() {
        if let Ok(n) = raw.trim().parse::<usize>()
            && n >= 1
        {
            return n.clamp(1, cap);
        }
    }
    host_cpus.clamp(1, 2)
}

fn jit_compile_rayon_threads() -> usize {
    static THREADS: OnceLock<usize> = OnceLock::new();
    *THREADS.get_or_init(|| {
        let host_cpus = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1);
        let jit_env = std::env::var("NANOCELL_OS_JIT_COMPILE_THREADS").ok();
        let rayon_env = std::env::var("RAYON_NUM_THREADS").ok();
        select_jit_compile_rayon_threads(jit_env.as_deref(), rayon_env.as_deref(), host_cpus)
    })
}

/// Dedicated bounded Rayon pool for parallel guest JIT compilation so Wasmtime never
/// initializes the unbounded process-wide global Rayon thread pool.
fn jit_compile_rayon_pool() -> Option<&'static rayon::ThreadPool> {
    static POOL: OnceLock<Option<rayon::ThreadPool>> = OnceLock::new();
    POOL.get_or_init(|| {
        let threads = jit_compile_rayon_threads();
        if !parallel_jit_compile_enabled() || threads <= 1 {
            return None;
        }
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .thread_name(|i| format!("nanocell-jit-{i}"))
            .build()
            .ok()
    })
    .as_ref()
}

fn run_in_jit_compile_pool<R: Send>(f: impl FnOnce() -> R + Send) -> R {
    if let Some(pool) = jit_compile_rayon_pool() {
        pool.install(f)
    } else {
        f()
    }
}

fn async_cwasm_persist_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        parse_env_bool(
            std::env::var("NANOCELL_OS_ASYNC_CWASM_PERSIST")
                .ok()
                .as_deref(),
            true,
        )
    })
}

fn jit_branch_hinting_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        parse_env_bool(
            std::env::var("NANOCELL_OS_JIT_BRANCH_HINT").ok().as_deref(),
            false,
        )
    })
}

/// Optimized Tier-2 Cranelift [`Engine`] using `OptLevel::Speed` +
/// `RegallocAlgorithm::Backtracking` + `parallel_compilation(true)` (opt-out via
/// `NANOCELL_OS_PARALLEL_JIT_COMPILE=0`) + full alias analysis / LICM + spectre mitigations off,
/// probing `Inlining::Yes` compatibility against `shared_engine()`.
///
/// `wasm_branch_hinting` defaults to `false` (opt-in via `NANOCELL_OS_JIT_BRANCH_HINT=1`):
/// Wasmtime's `serialization::check_compatible` explicitly ignores `branch_hinting`, and
/// skipping `kwemu`'s per-block branch-hint outlining avoids +14% `.cwasm` bloat (`114 -> 98 KiB`
/// max) while improving both compile time (-11% ms/block) and `awk_200k` throughput (-13.6%).
fn tier2_hot_jit_engine_with_info() -> Result<(Engine, bool)> {
    static ENGINE: OnceLock<std::result::Result<(Engine, bool), String>> = OnceLock::new();
    let cached = ENGINE.get_or_init(|| {
        const PROBE_WASM: &[u8] = &[
            0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x04, 0x01, 0x60, 0x00, 0x00,
            0x03, 0x02, 0x01, 0x00, 0x07, 0x05, 0x01, 0x01, b'f', 0x00, 0x00, 0x0a, 0x04, 0x01,
            0x02, 0x00, 0x0b,
        ];
        let parallel = parallel_jit_compile_enabled() && jit_compile_rayon_pool().is_some();
        let branch_hint = jit_branch_hinting_enabled();
        let build_cfg = |inlining: Inlining| {
            let mut cfg = crate::wasm_os::vm::base_vm_config();
            cfg.parallel_compilation(parallel);
            cfg.cranelift_opt_level(OptLevel::Speed);
            cfg.cranelift_regalloc_algorithm(RegallocAlgorithm::Backtracking);
            cfg.compiler_inlining(inlining);
            cfg.wasm_branch_hinting(branch_hint);
            // SAFETY: Valid Cranelift throughput flags compatible with `shared_engine()`.
            unsafe {
                cfg.cranelift_flag_set("enable_alias_analysis", "true");
                cfg.cranelift_flag_set("enable_licm", "true");
                cfg.cranelift_flag_set("enable_verifier", "false");
                cfg.cranelift_flag_set("enable_heap_access_spectre_mitigation", "false");
                cfg.cranelift_flag_set("enable_table_access_spectre_mitigation", "false");
                #[cfg(target_arch = "aarch64")]
                cfg.cranelift_flag_set("sign_return_address", "false");
            }
            cfg
        };

        // Prefer `Inlining::Yes` if `shared_engine()` accepts deserializing it; otherwise match
        // `shared_engine()`'s `Inlining::No` so zero-copy `Module::deserialize_file` always works.
        if let Ok(shared) = crate::wasm_os::vm::shared_engine()
            && let Ok(cand) = Engine::new(&build_cfg(Inlining::Yes))
            && let Ok(pre) = run_in_jit_compile_pool(|| cand.precompile_module(PROBE_WASM))
            // SAFETY: `pre` was just produced in-process by `cand.precompile_module`.
            && unsafe { Module::deserialize(&shared, &pre) }.is_ok()
        {
            return Ok((cand, true));
        }

        let engine = Engine::new(&build_cfg(Inlining::No))
            .map_err(|e| format!("failed to initialize Tier-2 hot JIT engine: {e}"))?;
        if let Ok(shared) = crate::wasm_os::vm::shared_engine() {
            let pre = run_in_jit_compile_pool(|| engine.precompile_module(PROBE_WASM))
                .map_err(|e| format!("Tier-2 hot JIT engine probe precompile failed: {e}"))?;
            // SAFETY: `pre` was just produced in-process by `engine.precompile_module`.
            unsafe { Module::deserialize(&shared, &pre) }.map_err(|e| {
                format!("Tier-2 hot JIT engine incompatible with shared_engine: {e}")
            })?;
        }
        Ok((engine, false))
    });
    cached.clone().map_err(|e| format_err!("{e}"))
}

fn tier2_hot_inlining_enabled() -> bool {
    tier2_hot_jit_engine_with_info()
        .map(|(_, inl)| inl)
        .unwrap_or(false)
}

/// Precompile `wasm_bytes` using the optimized parallel Tier-2 hot engine whenever `engine`
/// is `shared_engine()` (binary ABI compatibility is verified at Tier-2 engine init via
/// `Module::deserialize`), falling back to `engine.precompile_module` for custom test engines.
fn precompile_tier2_hot(engine: &Engine, wasm_bytes: &[u8]) -> Result<Vec<u8>> {
    let compatible = crate::wasm_os::vm::shared_engine()
        .is_ok_and(|shared| Engine::same(&shared, engine));
    if compatible
        && let Ok((tier2, _)) = tier2_hot_jit_engine_with_info()
        && let Ok(precompiled) = run_in_jit_compile_pool(|| tier2.precompile_module(wasm_bytes))
    {
        return Ok(precompiled);
    }
    engine.precompile_module(wasm_bytes)
}

enum FirstTierCompile {
    Loaded { module: Module, tier: JitTier },
    PrecompiledTier2 { precompiled: Vec<u8> },
}

/// Fast-first vs single-speed compilation entrypoint respecting `NANOCELL_OS_DUAL_SPEED_JIT`.
///
/// For single-speed (`JitTier::Tier1`) compiles, returns the raw precompiled `.cwasm` bytes
/// WITHOUT eagerly calling `Module::deserialize` so [`resolve_or_compile_jit_module`] can
/// persist and map the file-backed `.cwasm` in **one** `Module::deserialize_open_file` pass
/// (eliminating double `mmap` + `mprotect(PROT_EXEC)` + icache flush on every cold compile).
fn compile_first_tier(engine: &Engine, wasm_bytes: &[u8]) -> Result<(FirstTierCompile, u64)> {
    let started = Instant::now();
    if current_dual_speed_mode() {
        let (module, tier) = compile_tier0(engine, wasm_bytes)?;
        let us = started.elapsed().as_micros() as u64;
        if tier == JitTier::Tier0 {
            GLOBAL_DUAL_SPEED_TELEMETRY
                .tier0_fast_compiles
                .fetch_add(1, Ordering::Relaxed);
            GLOBAL_DUAL_SPEED_TELEMETRY
                .tier0_total_compile_us
                .fetch_add(us, Ordering::Relaxed);
        } else {
            GLOBAL_DUAL_SPEED_TELEMETRY
                .single_speed_compiles
                .fetch_add(1, Ordering::Relaxed);
            GLOBAL_DUAL_SPEED_TELEMETRY
                .single_speed_total_compile_us
                .fetch_add(us, Ordering::Relaxed);
        }
        return Ok((FirstTierCompile::Loaded { module, tier }, us));
    }

    // Single-speed mode (`NANOCELL_OS_DUAL_SPEED_JIT=0`, default): compile directly with full
    // Tier-2 optimizations once and hand the `.cwasm` payload to the caller for single-pass
    // file-backed or in-memory deserialization.
    let precompiled = precompile_tier2_hot(engine, wasm_bytes)?;
    let us = started.elapsed().as_micros() as u64;
    GLOBAL_DUAL_SPEED_TELEMETRY
        .single_speed_compiles
        .fetch_add(1, Ordering::Relaxed);
    GLOBAL_DUAL_SPEED_TELEMETRY
        .single_speed_total_compile_us
        .fetch_add(us, Ordering::Relaxed);
    Ok((FirstTierCompile::PrecompiledTier2 { precompiled }, us))
}


mod cross_vcpu;
mod disk_cache;
mod probes;

#[allow(unused_imports)]
pub(crate) use cross_vcpu::{
    CrossVcpuCompiledSlot, CrossVcpuJitStats, CrossVcpuTarget, GuestCodeKey, InlineSyncOutcome,
    SharedCrossVcpuJitIndex, SyncMetricsSnapshot,
};
#[allow(unused_imports)]
pub(crate) use disk_cache::{
    ENV_JIT_DISK_CACHE_MAX_BYTES, aot_pack_registry, aot_pack_stats, configure_aot_pack_registry,
    configure_disk_jit_cache, flush_pending_async_cwasm_writes, lookup_aot_pack,
    register_aot_pack_shedder, register_current_aot_pack_shedder, super_jit_stats,
    super_jit_stats_for,
};
#[allow(unused_imports)]
use cross_vcpu::*;
#[allow(unused_imports)]
use disk_cache::*;
#[allow(unused_imports)]
use probes::*;

// ---------------------------------------------------------------------------
// Selective Dynamic Tier-2 Promotion Policy & Bounded Hotness Tracker
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Tier2PromotionDecision {
    /// Defer background optimization for small 1-shot cold blocks to avoid wasting CPU / disk I/O.
    DeferCold,
    /// Promote asynchronously in the Tier-2 optimizing pool (`high_priority = true` reserves
    /// overflow queue headroom so hot regions/re-hits are never dropped under backpressure).
    Promote { high_priority: bool },
}

/// Fast structural probe identifying multi-member regions, `kwemu.fn` fragments, RO-sealed
/// blocks, or multi-function guest Wasm modules that benefit immediately from Tier-2 + Tier-3
/// `.cwasm` persistence.
fn is_hot_region_wasm(wasm_bytes: &[u8]) -> bool {
    use crate::wasm_os::super_jit::{FnFragmentMeta, KWEMU_FN_SECTION_NAME};
    use wasmparser::{Parser, Payload};

    let mut defined_funcs = 0usize;
    for payload in Parser::new(0).parse_all(wasm_bytes) {
        let Ok(payload) = payload else {
            break;
        };
        match payload {
            Payload::FunctionSection(reader) => {
                defined_funcs = reader.count() as usize;
                if defined_funcs > 1 {
                    return true;
                }
            }
            Payload::CustomSection(reader) => match reader.name() {
                name if name == KWEMU_FN_SECTION_NAME => {
                    if let Ok(meta) = FnFragmentMeta::parse_payload(reader.data()) {
                        if meta.member_pcs.len() > 1 || meta.is_fragment() || meta.is_ro_sealed() {
                            return true;
                        }
                    } else if !reader.data().is_empty() {
                        // Legacy/compact `kwemu.fn` provenance marker attached by guest/test.
                        return true;
                    }
                }
                "kwemu.ro" if reader.data().first().copied().unwrap_or(0) != 0 => {
                    return true;
                }
                _ => {}
            },
            _ => {}
        }
    }
    defined_funcs > 1
}

/// Decide whether a Tier-0 block should be promoted immediately to Tier-2 / Tier-3 `.cwasm`.
fn classify_tier2_promotion(
    wasm_bytes: &[u8],
    hit_count: u32,
    min_bytes: usize,
) -> Tier2PromotionDecision {
    if hit_count >= 2 {
        return Tier2PromotionDecision::Promote {
            high_priority: true,
        };
    }
    if is_hot_region_wasm(wasm_bytes) {
        return Tier2PromotionDecision::Promote {
            high_priority: true,
        };
    }
    if wasm_bytes.len() >= min_bytes {
        return Tier2PromotionDecision::Promote {
            high_priority: wasm_bytes.len() >= DEFAULT_TIER2_IMMEDIATE_MIN_BYTES,
        };
    }
    Tier2PromotionDecision::DeferCold
}

#[derive(Default)]
struct Tier0HotnessTracker {
    hits: rustc_hash::FxHashMap<[u8; 32], u32>,
    order: VecDeque<[u8; 32]>,
}

impl Tier0HotnessTracker {
    fn record_hit(&mut self, key: [u8; 32]) -> u32 {
        if let Some(count) = self.hits.get_mut(&key) {
            *count = count.saturating_add(1);
            return *count;
        }
        self.hits.insert(key, 1);
        self.order.push_back(key);
        while self.hits.len() > MAX_HOTNESS_TRACKER_ENTRIES {
            let Some(oldest) = self.order.pop_front() else {
                break;
            };
            self.hits.remove(&oldest);
        }
        1
    }
}

// ---------------------------------------------------------------------------
// Tier-1 / Tier-2 Background Optimizing Recompiler
// ---------------------------------------------------------------------------

struct Tier1Job {
    wasm_hash: [u8; 32],
    semantic_hash: [u8; 32],
    engine_id: u64,
    wasm_bytes: Vec<u8>,
    engine: Engine,
    has_hw_mmu: bool,
}

type WaiterList = Vec<(Weak<SharedJitCore>, u32)>;
type InFlightMap = rustc_hash::FxHashMap<(u64, [u8; 32]), WaiterList>;

struct Tier1QueueState {
    /// High-priority hot regions / large blocks / re-hit Tier-3 promotions (dequeued first,
    /// backed by reserved `hot_overflow_cap` headroom so they never drop silently).
    hot_queue: VecDeque<Tier1Job>,
    /// Normal-priority background upgrades bounded by `normal_cap` (`TIER1_QUEUE_CAP`).
    normal_queue: VecDeque<Tier1Job>,
    in_flight: InFlightMap,
    closed: bool,
}

struct Tier1Dispatcher {
    state: Arc<(Mutex<Tier1QueueState>, Condvar)>,
    normal_cap: usize,
    hot_overflow_cap: usize,
    tier1_queue_depth: Arc<AtomicU64>,
    tier1_dropped: AtomicU64,
    tier1_deduped: AtomicU64,
    tier1_overflow_queued: AtomicU64,
}

impl Tier1Dispatcher {
    fn new_with_capacities(normal_cap: usize, hot_overflow_cap: usize) -> Self {
        let state = Arc::new((
            Mutex::new(Tier1QueueState {
                hot_queue: VecDeque::new(),
                normal_queue: VecDeque::new(),
                in_flight: rustc_hash::FxHashMap::default(),
                closed: false,
            }),
            Condvar::new(),
        ));
        Self {
            state,
            normal_cap,
            hot_overflow_cap,
            tier1_queue_depth: Arc::new(AtomicU64::new(0)),
            tier1_dropped: AtomicU64::new(0),
            tier1_deduped: AtomicU64::new(0),
            tier1_overflow_queued: AtomicU64::new(0),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn enqueue(
        &self,
        wasm_hash: [u8; 32],
        semantic_hash: [u8; 32],
        wasm_bytes: &[u8],
        engine: &Engine,
        has_hw_mmu: bool,
        slot: u32,
        core: Weak<SharedJitCore>,
        high_priority: bool,
    ) {
        let eid = engine_id_for(engine);
        let dedup_key = (eid, semantic_hash);
        let mut st = lock_or_recover(&self.state.0);
        if st.closed {
            return;
        }
        if let Some(waiters) = st.in_flight.get_mut(&dedup_key) {
            self.tier1_deduped.fetch_add(1, Ordering::Relaxed);
            if waiters.len() < MAX_WAITERS_PER_HASH
                && !waiters
                    .iter()
                    .any(|(w, s)| *s == slot && Weak::ptr_eq(w, &core))
            {
                waiters.push((core, slot));
            }
            return;
        }

        let total_queued = st.hot_queue.len() + st.normal_queue.len();
        let job = Tier1Job {
            wasm_hash,
            semantic_hash,
            engine_id: eid,
            wasm_bytes: wasm_bytes.to_vec(),
            engine: engine.clone(),
            has_hw_mmu,
        };

        if high_priority {
            let max_hot_total = self.normal_cap.saturating_add(self.hot_overflow_cap);
            if total_queued >= max_hot_total {
                // Shed one oldest lower-priority normal item if present so hot Tier-3 promotion
                // is never silently dropped under burst backpressure.
                if let Some(evicted) = st.normal_queue.pop_front() {
                    st.in_flight
                        .remove(&(evicted.engine_id, evicted.semantic_hash));
                    self.tier1_queue_depth.fetch_sub(1, Ordering::Relaxed);
                    self.tier1_dropped.fetch_add(1, Ordering::Relaxed);
                } else {
                    self.tier1_dropped.fetch_add(1, Ordering::Relaxed);
                    return;
                }
            }
            if total_queued >= self.normal_cap {
                self.tier1_overflow_queued.fetch_add(1, Ordering::Relaxed);
                GLOBAL_DUAL_SPEED_TELEMETRY
                    .tier1_overflow_queued
                    .fetch_add(1, Ordering::Relaxed);
            }
            st.in_flight.insert(dedup_key, vec![(core, slot)]);
            st.hot_queue.push_back(job);
        } else {
            if total_queued >= self.normal_cap {
                // Queue full: never block guest execution.
                self.tier1_dropped.fetch_add(1, Ordering::Relaxed);
                return;
            }
            st.in_flight.insert(dedup_key, vec![(core, slot)]);
            st.normal_queue.push_back(job);
        }

        self.tier1_queue_depth.fetch_add(1, Ordering::Relaxed);
        self.state.1.notify_one();
    }

    /// Cancel a pending queued background Tier-2 compile for `(core, slot, semantic_hash)`
    /// when `kwemu` frees or overwrites the slot (e.g. region-growth intermediate `.wasm`).
    ///
    /// Removes `(core, slot)` from `in_flight` waiters; if no waiters remain and the job has
    /// not yet been dequeued by a worker, drops the job from the queue so Cranelift never
    /// wastes CPU compiling superseded intermediate code.
    fn cancel_slot(&self, core: &Arc<SharedJitCore>, slot: u32, semantic_hash: [u8; 32]) -> bool {
        let mut st = lock_or_recover(&self.state.0);
        if st.in_flight.is_empty() {
            return false;
        }
        let matching_keys: Vec<(u64, [u8; 32])> = st
            .in_flight
            .keys()
            .filter(|(_, h)| *h == semantic_hash)
            .copied()
            .collect();
        let mut cancelled_job = false;
        for key in matching_keys {
            let remove_entry = if let Some(waiters) = st.in_flight.get_mut(&key) {
                waiters.retain(|(w, s)| !(*s == slot && w.upgrade().is_some_and(|c| Arc::ptr_eq(&c, core))));
                waiters.is_empty()
            } else {
                false
            };
            if remove_entry {
                // Only drop from `in_flight` if still queued (if already dequeued, the worker
                // will remove the key on completion).
                let mut dropped_from_queue = false;
                if let Some(pos) = st
                    .hot_queue
                    .iter()
                    .position(|j| j.engine_id == key.0 && j.semantic_hash == key.1)
                {
                    st.hot_queue.remove(pos);
                    dropped_from_queue = true;
                } else if let Some(pos) = st
                    .normal_queue
                    .iter()
                    .position(|j| j.engine_id == key.0 && j.semantic_hash == key.1)
                {
                    st.normal_queue.remove(pos);
                    dropped_from_queue = true;
                }
                if dropped_from_queue {
                    st.in_flight.remove(&key);
                    self.tier1_queue_depth.fetch_sub(1, Ordering::Relaxed);
                    cancelled_job = true;
                }
            }
        }
        cancelled_job
    }

    fn queue_depth(&self) -> u64 {
        self.tier1_queue_depth.load(Ordering::Relaxed)
    }

    fn dropped(&self) -> u64 {
        self.tier1_dropped.load(Ordering::Relaxed)
    }

    fn deduped(&self) -> u64 {
        self.tier1_deduped.load(Ordering::Relaxed)
    }

    #[cfg(test)]
    fn overflow_queued(&self) -> u64 {
        self.tier1_overflow_queued.load(Ordering::Relaxed)
    }
}

impl Drop for Tier1Dispatcher {
    fn drop(&mut self) {
        let mut st = lock_or_recover(&self.state.0);
        st.closed = true;
        self.state.1.notify_all();
    }
}

static TIER1_DISPATCHER: OnceLock<Option<Tier1Dispatcher>> = OnceLock::new();

fn tier1_dispatcher_if_init() -> Option<&'static Tier1Dispatcher> {
    TIER1_DISPATCHER.get().and_then(Option::as_ref)
}

fn set_tier1_thread_background_qos() {
    crate::wasm_os::sync_util::set_utility_qos_self();
}

#[inline]
fn tier1_worker_count(avail: usize) -> usize {
    (avail / 2).clamp(1, 4)
}

fn tier1_dispatcher() -> Option<&'static Tier1Dispatcher> {
    TIER1_DISPATCHER
        .get_or_init(|| {
            let dispatcher =
                Tier1Dispatcher::new_with_capacities(TIER1_QUEUE_CAP, TIER1_HOT_OVERFLOW_CAP);
            let avail = std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(2);
            let worker_count = tier1_worker_count(avail);
            let mut spawned_any = false;
            for idx in 0..worker_count {
                let worker_state = Arc::clone(&dispatcher.state);
                let worker_queue_depth = Arc::clone(&dispatcher.tier1_queue_depth);
                if std::thread::Builder::new()
                    .name(format!("nanocell-os-jit-tier1-{idx}"))
                    .spawn(move || {
                        set_tier1_thread_background_qos();
                        run_tier1_worker(worker_state, worker_queue_depth);
                    })
                    .is_ok()
                {
                    spawned_any = true;
                }
            }
            spawned_any.then_some(dispatcher)
        })
        .as_ref()
}

fn run_tier1_worker(
    state: Arc<(Mutex<Tier1QueueState>, Condvar)>,
    tier1_queue_depth: Arc<AtomicU64>,
) {
    loop {
        let job = {
            let mut st = lock_or_recover(&state.0);
            loop {
                if let Some(job) = st.hot_queue.pop_front() {
                    break job;
                }
                if let Some(job) = st.normal_queue.pop_front() {
                    break job;
                }
                if st.closed {
                    return;
                }
                st = condvar_wait(&state.1, st);
            }
        };
        tier1_queue_depth.fetch_sub(1, Ordering::Relaxed);
        let Tier1Job {
            wasm_hash,
            semantic_hash,
            engine_id,
            wasm_bytes,
            engine,
            has_hw_mmu,
        } = job;

        // Reuse existing Tier-1/2 module if already upgraded for this `(engine, semantic_hash)`.
        let cached_t1 = lock_or_recover(global_jit_cache())
            .get_for_mode(&semantic_hash, &engine, false);

        let compiled = if let Some(hit) = cached_t1 {
            if let Some(builder) = super_jit_builder_for(&engine, has_hw_mmu) {
                builder.record_fragment_or_block(wasm_hash, &wasm_bytes);
            }
            Ok((hit.module, hit.import_layout, 0u64))
        } else {
            compile_tier1_and_persist(wasm_hash, semantic_hash, &wasm_bytes, &engine, has_hw_mmu)
        };

        // Remove from `in_flight` AFTER updating `global_jit_cache()` so any foreground thread
        // arriving later observes `Tier1` immediately without re-enqueueing.
        let waiters = lock_or_recover(&state.0)
            .in_flight
            .remove(&(engine_id, semantic_hash))
            .unwrap_or_default();

        if let Ok((tier1_mod, import_layout, compile_us)) = compiled {
            for (weak_core, slot) in waiters {
                if let Some(core) = weak_core.upgrade() {
                    core.apply_tier1_upgrade_with_us(
                        slot,
                        semantic_hash,
                        &tier1_mod,
                        import_layout,
                        compile_us,
                    );
                }
            }
        }
    }
}

fn compile_tier1_and_persist(
    wasm_hash: [u8; 32],
    semantic_hash: [u8; 32],
    wasm_bytes: &[u8],
    engine: &Engine,
    has_hw_mmu: bool,
) -> Result<(Module, JitImportLayout, u64)> {
    let started = Instant::now();
    let normalized = if has_hw_mmu {
        validate_and_normalize_jit_wasm(wasm_bytes)?
    } else {
        Cow::Borrowed(wasm_bytes)
    };
    let precompiled = precompile_tier2_hot(engine, &normalized)?;
    let compile_us = started.elapsed().as_micros() as u64;
    GLOBAL_DUAL_SPEED_TELEMETRY
        .tier2_hot_upgrades
        .fetch_add(1, Ordering::Relaxed);
    GLOBAL_DUAL_SPEED_TELEMETRY
        .tier2_total_compile_us
        .fetch_add(compile_us, Ordering::Relaxed);

    let persist_key = canonical_codegen_wasm_hash(&normalized).unwrap_or(semantic_hash);

    // When a disk cache directory is configured, write `.cwasm` atomically and prefer
    // `Module::deserialize_open_file` so JIT code pages are OS-reclaimable read-only file cache
    // instead of pinned anonymous RAM.
    let (module, file_backed) = if let Some(file_backed_mod) =
        persist_and_load_file_backed_cwasm(engine, &persist_key, &precompiled)
    {
        (file_backed_mod, true)
    } else {
        // SAFETY: `precompiled` was just produced in-process by `precompile_tier2_hot`.
        (unsafe { Module::deserialize(engine, &precompiled)? }, false)
    };
    let import_layout = inspect_jit_import_layout(&module)?;
    let native_bytes = accounted_module_native_bytes(&module, file_backed);

    {
        let mut gcache = lock_or_recover(global_jit_cache());
        let entry = CachedJitModule {
            module: module.clone(),
            import_layout,
            native_bytes,
            tier: JitTier::Tier1,
            raw_wasm_hash: wasm_hash,
        };
        gcache.insert(persist_key, entry);
    }

    if let Some(builder) = super_jit_builder_for(engine, has_hw_mmu) {
        builder.record_fragment_or_block(wasm_hash, &normalized);
    }

    Ok((module, import_layout, compile_us))
}

#[allow(clippy::too_many_arguments)]
fn enqueue_tier1_upgrade(
    wasm_hash: [u8; 32],
    semantic_hash: [u8; 32],
    wasm_bytes: &[u8],
    engine: &Engine,
    has_hw_mmu: bool,
    slot: u32,
    core: Weak<SharedJitCore>,
    high_priority: bool,
) {
    // Fast path: if Tier-1/2 already finished concurrently for `(engine, semantic_hash)`,
    // apply it directly without enqueueing a duplicate background compile.
    if let Some(hit) =
        lock_or_recover(global_jit_cache()).get_for_mode(&semantic_hash, engine, false)
    {
        if let Some(live_core) = core.upgrade() {
            live_core.apply_tier1_upgrade_with_us(
                slot,
                semantic_hash,
                &hit.module,
                hit.import_layout,
                0,
            );
        }
        return;
    }

    let Some(dispatcher) = tier1_dispatcher() else {
        return;
    };

    dispatcher.enqueue(
        wasm_hash,
        semantic_hash,
        wasm_bytes,
        engine,
        has_hw_mmu,
        slot,
        core,
        high_priority,
    );
}

enum CompileSource {
    MemoryHit { tier: JitTier, semantic_dedup: bool },
    DiskHit { semantic_dedup: bool },
    Tier0Compiled,
    Tier1Fallback,
}

struct ResolvedJitModule {
    wasm_hash: [u8; 32],
    semantic_hash: [u8; 32],
    /// Raw SHA-256 of the Wasm bytes that originally compiled `module`.
    origin_raw_hash: [u8; 32],
    module: Module,
    import_layout: JitImportLayout,
    charge_native_bytes: usize,
    source: CompileSource,
    /// Present when `guest_va` limits flags were normalized to `shared` for `SharedMemory`
    /// binding, so background Tier-1 compilation receives the same normalized bytes.
    tier1_wasm: Option<Vec<u8>>,
}

/// Resolve a guest-emitted Wasm block through:
/// 1. Process-wide bounded in-memory `GlobalJitModuleCache` keyed by `(engine_id, tier, semantic_hash)`
///    (positive + bounded raw-hash negative cache)
/// 2. Persistent disk Tier-3 `.cwasm` cache (promotes hit directly into in-memory cache so
///    subsequent lookups never re-read disk or re-verify checksums)
/// 3. Tier-0 fast baseline Cranelift compile (`OptLevel::None` + single-pass regalloc) or
///    single-speed Tier-2 optimizing compile (`NANOCELL_OS_DUAL_SPEED_JIT=0`)
fn resolve_or_compile_jit_module(
    engine: &Engine,
    wasm_hash: [u8; 32],
    canonical_hash: Option<[u8; 32]>,
    semantic_hash: [u8; 32],
    wasm_bytes: &[u8],
) -> Result<ResolvedJitModule> {
    let allow_tier0 = current_dual_speed_mode();
    {
        let mut gcache = lock_or_recover(global_jit_cache());
        match gcache.lookup_for_mode(&wasm_hash, &semantic_hash, engine, allow_tier0) {
            GlobalJitLookup::Hit {
                cached,
                semantic_dedup,
            } => {
                // Global cache holds an already-resident shared Module Arc; do not double-charge.
                return Ok(ResolvedJitModule {
                    wasm_hash,
                    semantic_hash,
                    origin_raw_hash: cached.raw_wasm_hash,
                    module: cached.module,
                    import_layout: cached.import_layout,
                    charge_native_bytes: 0,
                    source: CompileSource::MemoryHit {
                        tier: cached.tier,
                        semantic_dedup,
                    },
                    tier1_wasm: None,
                });
            }
            GlobalJitLookup::NegativeHit => {
                return Err(format_err!(
                    "JIT block previously failed validation or compilation"
                ));
            }
            GlobalJitLookup::Miss => {}
        }
    }

    // 2. Check persistent disk Tier-3 `.cwasm` cache BEFORE running `validate_jit_wasm`:
    //    entries in the private 0600 cache directory were only persisted after passing full
    //    validation and Tier-2 compilation, so warm hits bypass `wasmparser` scanning completely.
    //    File-backed `.cwasm` mappings are read-only OS-reclaimable clean page cache bounded by
    //    `GlobalJitModuleCache`, so they do not charge anonymous `JitBudget::native_bytes`
    //    (matching `MemoryHit` and `SuperJitPack` `DiskHit`).
    if let Some((module, import_layout, bytes, used_canonical)) =
        try_load_from_disk_cache(engine, &wasm_hash, canonical_hash.as_ref())
    {
        let mut gcache = lock_or_recover(global_jit_cache());
        let entry = CachedJitModule {
            module: module.clone(),
            import_layout,
            native_bytes: bytes,
            tier: JitTier::Tier1,
            raw_wasm_hash: wasm_hash,
        };
        gcache.insert(semantic_hash, entry);
        return Ok(ResolvedJitModule {
            wasm_hash,
            semantic_hash,
            origin_raw_hash: wasm_hash,
            module,
            import_layout,
            charge_native_bytes: 0,
            source: CompileSource::DiskHit {
                semantic_dedup: used_canonical,
            },
            tier1_wasm: None,
        });
    }

    let normalized = match validate_and_normalize_jit_wasm(wasm_bytes) {
        Ok(b) => b,
        Err(err) => {
            lock_or_recover(global_jit_cache()).record_failure(wasm_hash);
            return Err(err);
        }
    };

    // 3. Direct single-round Tier-2 optimizing compile (`NANOCELL_OS_DUAL_SPEED_JIT=0`, default)
    //    or fast Tier-0 baseline compile (`NANOCELL_OS_DUAL_SPEED_JIT=1`).
    //    Original `wasm_bytes` (with branch hints intact!) is preserved for compilation.
    let (first_tier, _compile_us) = match compile_first_tier(engine, &normalized) {
        Ok(res) => res,
        Err(err) => {
            lock_or_recover(global_jit_cache()).record_failure(wasm_hash);
            return Err(err);
        }
    };
    let (module, tier, file_backed, pending_async_precompiled) = match first_tier {
        FirstTierCompile::PrecompiledTier2 { precompiled } => {
            if async_cwasm_persist_enabled() {
                // Fast foreground path: deserialize directly in-memory with zero disk syscalls
                // on the vCPU thread, then hand the precompiled bytes to the background disk
                // writer right after inserting into `GLOBAL_JIT_CACHE` so it can persist and
                // upgrade the cache entry in-place to an OS-reclaimable file-backed mapping.
                // SAFETY: `precompiled` was just produced in-process by `precompile_tier2_hot`.
                let module = match unsafe { Module::deserialize(engine, &precompiled) } {
                    Ok(m) => m,
                    Err(err) => {
                        lock_or_recover(global_jit_cache()).record_failure(wasm_hash);
                        return Err(err);
                    }
                };
                (module, JitTier::Tier1, false, Some(precompiled))
            } else if let Some(fb) =
                persist_and_load_file_backed_cwasm(engine, &semantic_hash, &precompiled)
            {
                (fb, JitTier::Tier1, true, None)
            } else {
                // SAFETY: `precompiled` was just produced in-process by `precompile_tier2_hot`.
                match unsafe { Module::deserialize(engine, &precompiled) } {
                    Ok(m) => (m, JitTier::Tier1, false, None),
                    Err(err) => {
                        lock_or_recover(global_jit_cache()).record_failure(wasm_hash);
                        return Err(err);
                    }
                }
            }
        }
        FirstTierCompile::Loaded {
            module,
            tier: JitTier::Tier1,
        } => {
            if let Ok(precompiled) = precompile_tier2_hot(engine, &normalized)
                && let Some(fb) =
                    persist_and_load_file_backed_cwasm(engine, &semantic_hash, &precompiled)
            {
                (fb, JitTier::Tier1, true, None)
            } else {
                (module, JitTier::Tier1, false, None)
            }
        }
        FirstTierCompile::Loaded {
            module,
            tier: JitTier::Tier0,
        } => (module, JitTier::Tier0, false, None),
    };
    let import_layout = match inspect_jit_import_layout(&module) {
        Ok(layout) => layout,
        Err(err) => {
            lock_or_recover(global_jit_cache()).record_failure(wasm_hash);
            return Err(err);
        }
    };
    let bytes = accounted_module_native_bytes(&module, file_backed);
    {
        let mut gcache = lock_or_recover(global_jit_cache());
        let entry = CachedJitModule {
            module: module.clone(),
            import_layout,
            native_bytes: bytes,
            tier,
            raw_wasm_hash: wasm_hash,
        };
        gcache.insert(semantic_hash, entry);
    }
    if let Some(precompiled) = pending_async_precompiled {
        enqueue_async_cwasm_persist(engine, semantic_hash, precompiled);
    }
    let source = match tier {
        JitTier::Tier0 => CompileSource::Tier0Compiled,
        JitTier::Tier1 => CompileSource::Tier1Fallback,
    };
    let tier1_wasm = match normalized {
        Cow::Owned(v) => Some(v),
        Cow::Borrowed(_) => None,
    };
    Ok(ResolvedJitModule {
        wasm_hash,
        semantic_hash,
        origin_raw_hash: wasm_hash,
        module,
        import_layout,
        charge_native_bytes: bytes,
        source,
        tier1_wasm,
    })
}


// ---------------------------------------------------------------------------
// Per-vCPU & Per-Task JIT State
// ---------------------------------------------------------------------------

/// Live Wave-18 Whole-ELF AOT slot binding installed into a `kwemu` `__indirect_function_table`
/// slot (`f(x, cpu, irqp, jl) -> i64`) without allocating a per-task Wasm `Instance`.
pub(crate) struct Wave18AotSlot {
    pub(crate) build_id: String,
    pub(crate) entry_pc: u64,
    pub(crate) invalidated: Arc<AtomicBool>,
    pub(crate) handler: Arc<dyn Fn(i64, i64, i64, i64) -> i64 + Send + Sync>,
}

impl Wave18AotSlot {
    #[inline]
    pub(crate) fn is_invalidated(&self) -> bool {
        self.invalidated.load(Ordering::Acquire)
    }

    #[inline]
    pub(crate) fn invalidate(&self) {
        self.invalidated.store(true, Ordering::Release);
    }
}

fn wrap_wave18_slot_func<T: 'static>(
    mut store: impl AsContextMut<Data = T>,
    binding: &Arc<Wave18AotSlot>,
) -> Func {
    let handler = Arc::clone(&binding.handler);
    Func::wrap(&mut store, move |x: i64, cpu: i64, irqp: i64, jl: i64| -> i64 {
        handler(x, cpu, irqp, jl)
    })
}

#[derive(Clone)]
enum JitSlotTarget {
    Single(Module, JitImportLayout),
    Super(Arc<SuperJitPack>, [u8; 32]),
    Wave18Aot(Arc<Wave18AotSlot>),
}

struct PlannedSlotUpdate {
    delta: SlotDelta,
    wasm_hash: [u8; 32],
    target: Option<JitSlotTarget>,
}

struct JitSlotEntry {
    epoch: u64,
    wasm_hash: [u8; 32],
    semantic_hash: [u8; 32],
    tier: JitTier,
    target: Option<JitSlotTarget>,
    input_bytes: usize,
    charged_native_bytes: usize,
}

struct JitInner {
    slots: rustc_hash::FxHashMap<u32, JitSlotEntry>,
    live_slots: usize,
    stats: JitStatsSnapshot,
}

/// Process-wide count of live JIT core instances currently held inside Wasmtime `Store`s.
/// Guarded against [`crate::wasm_os::vm::shared_engine_jit_instance_cap`] so JIT block
/// instantiations can never exhaust Wasmtime's pooling core-instance slots and starve
/// Linux kernel task `Store` creation (`fork`/`clone`/vCPU bringup).
static GLOBAL_JIT_LIVE_INSTANCES: AtomicUsize = AtomicUsize::new(0);

fn take_global_jit_instances(max_count: usize, cap: usize) -> usize {
    if max_count == 0 || cap == 0 {
        return 0;
    }
    let mut cur = GLOBAL_JIT_LIVE_INSTANCES.load(Ordering::Relaxed);
    loop {
        let avail = cap.saturating_sub(cur);
        if avail == 0 {
            return 0;
        }
        let grant = max_count.min(avail);
        match GLOBAL_JIT_LIVE_INSTANCES.compare_exchange_weak(
            cur,
            cur + grant,
            Ordering::AcqRel,
            Ordering::Relaxed,
        ) {
            Ok(_) => return grant,
            Err(observed) => cur = observed,
        }
    }
}

fn release_global_jit_instances(count: usize) {
    if count == 0 {
        return;
    }
    let mut cur = GLOBAL_JIT_LIVE_INSTANCES.load(Ordering::Relaxed);
    loop {
        let next = cur.saturating_sub(count);
        match GLOBAL_JIT_LIVE_INSTANCES.compare_exchange_weak(
            cur,
            next,
            Ordering::AcqRel,
            Ordering::Relaxed,
        ) {
            Ok(_) => return,
            Err(observed) => cur = observed,
        }
    }
}

pub(crate) struct JitBudget {
    live_slots: usize,
    input_bytes: usize,
    native_bytes: usize,
    instances: usize,
    global_instance_cap: usize,
    cross_vcpu_index: Arc<SharedCrossVcpuJitIndex>,
}

impl Default for JitBudget {
    fn default() -> Self {
        Self {
            live_slots: 0,
            input_bytes: 0,
            native_bytes: 0,
            instances: 0,
            global_instance_cap: crate::wasm_os::vm::shared_engine_jit_instance_cap(),
            cross_vcpu_index: Arc::new(SharedCrossVcpuJitIndex::new()),
        }
    }
}

impl JitBudget {
    #[cfg(test)]
    fn with_global_instance_cap(global_instance_cap: usize) -> Self {
        Self {
            global_instance_cap,
            ..Self::default()
        }
    }

    fn accepts(&self, len: usize) -> bool {
        len > 0
            && len <= MAX_JIT_MODULE_BYTES
            && self.live_slots < MAX_LIVE_JIT_SLOTS
            && len <= MAX_JIT_INPUT_BYTES.saturating_sub(self.input_bytes)
            && self.instances < MAX_JIT_INSTANCES
            && GLOBAL_JIT_LIVE_INSTANCES.load(Ordering::Relaxed) < self.global_instance_cap
            && self.native_bytes < MAX_JIT_NATIVE_BYTES
    }

    fn take_instance(&mut self) -> bool {
        if self.instances >= MAX_JIT_INSTANCES {
            return false;
        }
        if take_global_jit_instances(1, self.global_instance_cap) == 0 {
            return false;
        }
        self.instances += 1;
        true
    }

    /// Reserve up to `max_count` instance permits in a single mutex acquisition for batched sync.
    fn take_instances_up_to(&mut self, max_count: usize) -> usize {
        let local_avail = MAX_JIT_INSTANCES.saturating_sub(self.instances);
        let want = max_count.min(local_avail);
        let granted = take_global_jit_instances(want, self.global_instance_cap);
        self.instances += granted;
        granted
    }

    fn release_instances(&mut self, count: usize) {
        let released = count.min(self.instances);
        self.instances -= released;
        release_global_jit_instances(released);
    }

    fn release_slot(&mut self, input_bytes: usize, native_bytes: usize) {
        self.live_slots = self.live_slots.saturating_sub(1);
        self.input_bytes = self.input_bytes.saturating_sub(input_bytes);
        self.native_bytes = self.native_bytes.saturating_sub(native_bytes);
    }

    fn release_input_bytes(&mut self, bytes: usize) {
        self.input_bytes = self.input_bytes.saturating_sub(bytes);
    }

    fn release_native_bytes(&mut self, bytes: usize) {
        self.native_bytes = self.native_bytes.saturating_sub(bytes);
    }
}

struct SharedJitCore {
    vcpu_id: u32,
    enabled: bool,
    dual_speed_enabled: bool,
    tier2_min_bytes: usize,
    budget: Arc<Mutex<JitBudget>>,
    cross_vcpu_index: Arc<SharedCrossVcpuJitIndex>,
    tracker: TaskJitSyncTracker,
    sync_metrics: SyncMetrics,
    dual_speed_metrics: DualSpeedTelemetryCounters,
    hotness: Mutex<Tier0HotnessTracker>,
    inner: Mutex<JitInner>,
}

impl SharedJitCore {
    #[cfg(test)]
    fn apply_tier1_upgrade(
        &self,
        slot: u32,
        wasm_hash: [u8; 32],
        tier1_module: &Module,
        import_layout: JitImportLayout,
    ) -> bool {
        self.apply_tier1_upgrade_with_us(slot, wasm_hash, tier1_module, import_layout, 0)
    }

    fn apply_tier1_upgrade_with_us(
        &self,
        slot: u32,
        match_hash: [u8; 32],
        tier1_module: &Module,
        import_layout: JitImportLayout,
        compile_us: u64,
    ) -> bool {
        if !self.enabled {
            return false;
        }
        let native_bytes = accounted_module_native_bytes(tier1_module, true);
        self.cross_vcpu_index
            .upgrade_tier1(match_hash, tier1_module, import_layout, native_bytes);

        let mut inner = lock_or_recover(&self.inner);
        let Some(entry) = inner.slots.get_mut(&slot) else {
            return false;
        };
        if entry.target.is_none()
            || (entry.semantic_hash != match_hash && entry.wasm_hash != match_hash)
            || entry.tier == JitTier::Tier1
        {
            return false;
        }
        let (_prev_ep, next_ep) = self.tracker.publish_slot(slot);
        entry.target = Some(JitSlotTarget::Single(tier1_module.clone(), import_layout));
        entry.tier = JitTier::Tier1;
        entry.epoch = next_ep;
        inner.stats.tier1_upgraded += 1;
        self.dual_speed_metrics
            .tier2_hot_upgrades
            .fetch_add(1, Ordering::Relaxed);
        self.dual_speed_metrics
            .tier2_total_compile_us
            .fetch_add(compile_us, Ordering::Relaxed);
        true
    }

    /// Evaluate selective Tier-2 hot promotion for a Tier-0 block and enqueue if eligible.
    #[allow(clippy::too_many_arguments)]
    fn maybe_promote_tier0_block(
        self: &Arc<Self>,
        wasm_hash: [u8; 32],
        semantic_hash: [u8; 32],
        wasm_bytes: &[u8],
        engine: &Engine,
        has_hw_mmu: bool,
        slot: u32,
        force_rehit: bool,
    ) {
        let hits = {
            let mut tracker = lock_or_recover(&self.hotness);
            let h = tracker.record_hit(semantic_hash);
            if force_rehit { h.max(2) } else { h }
        };
        match classify_tier2_promotion(wasm_bytes, hits, self.tier2_min_bytes) {
            Tier2PromotionDecision::DeferCold => {
                self.dual_speed_metrics
                    .tier2_skipped_cold
                    .fetch_add(1, Ordering::Relaxed);
                GLOBAL_DUAL_SPEED_TELEMETRY
                    .tier2_skipped_cold
                    .fetch_add(1, Ordering::Relaxed);
            }
            Tier2PromotionDecision::Promote { high_priority } => {
                enqueue_tier1_upgrade(
                    wasm_hash,
                    semantic_hash,
                    wasm_bytes,
                    engine,
                    has_hw_mmu,
                    slot,
                    Arc::downgrade(self),
                    high_priority,
                );
            }
        }
    }
}

/// Per-vCPU JIT slot table synchronized across that vCPU's kernel task `Store`s.
pub(crate) struct SharedJitState {
    core: Arc<SharedJitCore>,
}

/// Per-task (`Store`-local) mirror of `__indirect_function_table` JIT slots and Super-Module
/// runtime state, carrying reusable sync scratch buffers to avoid per-switch heap allocations.
pub(crate) struct TaskJitState {
    pub table: Option<Table>,
    saved_originals: rustc_hash::FxHashMap<u32, Ref>,
    cursor: TaskJitCursor,
    budget: Option<Arc<Mutex<JitBudget>>>,
    live_instances: usize,
    retired_store_instances: usize,
    super_rt: Option<SuperJitRuntime>,
    super_pack: Option<Arc<SuperJitPack>>,
    /// Bounded ring of older `SuperJitRuntime` instances that still own active `env.table`
    /// slots not covered by the newer `super_rt` (e.g., warm-loaded pack alongside a newly
    /// built supplemental pack). Automatically pruned and budget-released as soon as their
    /// remaining active slots are migrated, overwritten, or freed.
    retained_super_rts: VecDeque<(SuperJitRuntime, Arc<SuperJitPack>)>,
    super_gen: u64,
    delta_scratch: Vec<SlotDelta>,
    update_scratch: Vec<PlannedSlotUpdate>,
}

impl Default for TaskJitState {
    fn default() -> Self {
        Self {
            table: None,
            saved_originals: rustc_hash::FxHashMap::default(),
            cursor: TaskJitCursor::new_user_active(),
            budget: None,
            live_instances: 0,
            retired_store_instances: 0,
            super_rt: None,
            super_pack: None,
            retained_super_rts: VecDeque::new(),
            super_gen: 0,
            delta_scratch: Vec::new(),
            update_scratch: Vec::new(),
        }
    }
}

impl TaskJitState {
    pub(crate) fn with_budget(budget: Arc<Mutex<JitBudget>>) -> Self {
        Self {
            table: None,
            saved_originals: rustc_hash::FxHashMap::default(),
            cursor: TaskJitCursor::new_user_active(),
            budget: Some(budget),
            live_instances: 0,
            retired_store_instances: 0,
            super_rt: None,
            super_pack: None,
            retained_super_rts: VecDeque::new(),
            super_gen: 0,
            delta_scratch: Vec::new(),
            update_scratch: Vec::new(),
        }
    }

    #[allow(dead_code)]
    pub(crate) fn live_instances(&self) -> usize {
        self.live_instances
    }

    /// Total Wasmtime core instances created inside this task's `Store` (active + retired),
    /// used by `TaskStorePool` hygiene checks when deciding whether to recycle a `Store`.
    pub(crate) fn store_instance_footprint(&self) -> usize {
        self.live_instances
            .saturating_add(self.retired_store_instances)
    }

    #[inline]
    fn has_super_member(&self, wasm_hash: &[u8; 32]) -> bool {
        self.super_rt
            .as_ref()
            .is_some_and(|rt| rt.lookup(wasm_hash).is_some())
            || self
                .retained_super_rts
                .iter()
                .any(|(rt, _)| rt.lookup(wasm_hash).is_some())
    }

    #[inline]
    fn has_any_super_member(
        &self,
        wasm_hash: &[u8; 32],
        canonical_hash: Option<&[u8; 32]>,
    ) -> bool {
        let matches_rt = |rt: &SuperJitRuntime| {
            rt.lookup(wasm_hash).is_some()
                || canonical_hash.is_some_and(|ch| rt.lookup(ch).is_some())
        };
        self.super_rt.as_ref().is_some_and(matches_rt)
            || self
                .retained_super_rts
                .iter()
                .any(|(rt, _)| matches_rt(rt))
    }

    /// Clear `slot` across `super_rt` and all retained `SuperJitRuntime`s, pruning any retained
    /// runtime whose `active_slot_count()` drops to `0` and returning how many retired instances
    /// must be released from `JitBudget`.
    fn clear_super_slot_in_rts<T>(
        &mut self,
        mut store: impl AsContextMut<Data = T>,
        slot: u32,
    ) -> usize {
        if let Some(rt) = self.super_rt.as_mut() {
            rt.clear_slot(&mut store, slot);
        }
        let mut retired = 0usize;
        let mut i = 0usize;
        while i < self.retained_super_rts.len() {
            self.retained_super_rts[i].0.clear_slot(&mut store, slot);
            if self.retained_super_rts[i].0.active_slot_count() == 0 {
                self.retained_super_rts.remove(i);
                retired += 1;
            } else {
                i += 1;
            }
        }
        retired
    }

    /// Install `wasm_hash` (or `canonical_hash`) into `table[slot]` from an already-instantiated
    /// `super_rt` or `retained_super_rts`, clearing `slot` from all other super runtimes and
    /// pruning any retained runtime that becomes empty.
    fn install_from_resident_super_rts<T>(
        &mut self,
        mut store: impl AsContextMut<Data = T>,
        table: &Table,
        slot: u32,
        wasm_hash: &[u8; 32],
        canonical_hash: Option<&[u8; 32]>,
    ) -> Option<(Arc<SuperJitPack>, [u8; 32], usize)> {
        // 1. Prefer the active `super_rt`.
        if let (Some(rt), Some(pack)) = (self.super_rt.as_mut(), self.super_pack.as_ref())
            && let Some(member_key) = pack.matching_member_key(wasm_hash, canonical_hash)
        {
            let had_orig = self.saved_originals.contains_key(&slot);
            let prev_orig = if !had_orig {
                table.get(&mut store, u64::from(slot))
            } else {
                None
            };
            match rt.install_member_in_slot(&mut store, table, slot, &member_key) {
                Ok(Some(_)) => {
                    if !had_orig
                        && let Some(orig) = prev_orig
                    {
                        self.saved_originals.insert(slot, orig);
                    }
                    // Clear `slot` from all retained runtimes and prune any that drop to 0 slots.
                    let mut retired = 0usize;
                    let mut i = 0usize;
                    while i < self.retained_super_rts.len() {
                        self.retained_super_rts[i].0.clear_slot(&mut store, slot);
                        if self.retained_super_rts[i].0.active_slot_count() == 0 {
                            self.retained_super_rts.remove(i);
                            retired += 1;
                        } else {
                            i += 1;
                        }
                    }
                    return Some((Arc::clone(pack), member_key, retired));
                }
                Ok(None) | Err(_) => {
                    rt.clear_slot(&mut store, slot);
                    return None;
                }
            }
        }

        // 2. Fall back to any retained `SuperJitRuntime` (newest first) that already has the block.
        let hit_idx = self
            .retained_super_rts
            .iter()
            .enumerate()
            .rev()
            .find_map(|(idx, (_, pack))| {
                pack.matching_member_key(wasm_hash, canonical_hash)
                    .map(|key| (idx, key))
            });
        let (idx, member_key) = hit_idx?;
        let had_orig = self.saved_originals.contains_key(&slot);
        let prev_orig = if !had_orig {
            table.get(&mut store, u64::from(slot))
        } else {
            None
        };
        let install_res = self.retained_super_rts[idx]
            .0
            .install_member_in_slot(&mut store, table, slot, &member_key);
        match install_res {
            Ok(Some(_)) => {
                if !had_orig
                    && let Some(orig) = prev_orig
                {
                    self.saved_originals.insert(slot, orig);
                }
                let pack = Arc::clone(&self.retained_super_rts[idx].1);
                if let Some(rt) = self.super_rt.as_mut() {
                    rt.clear_slot(&mut store, slot);
                }
                let mut retired = 0usize;
                let mut cur = 0usize;
                let mut target_idx = idx;
                while cur < self.retained_super_rts.len() {
                    if cur == target_idx {
                        cur += 1;
                        continue;
                    }
                    self.retained_super_rts[cur].0.clear_slot(&mut store, slot);
                    if self.retained_super_rts[cur].0.active_slot_count() == 0 {
                        self.retained_super_rts.remove(cur);
                        retired += 1;
                        if cur < target_idx {
                            target_idx -= 1;
                        }
                    } else {
                        cur += 1;
                    }
                }
                Some((pack, member_key, retired))
            }
            Ok(None) | Err(_) => {
                self.retained_super_rts[idx].0.clear_slot(&mut store, slot);
                None
            }
        }
    }

    pub(crate) fn reset_for_reused_store(&mut self) {
        self.cursor
            .reset_for_reused_store(TaskExecutionRole::UserActive);
    }

    #[cfg(test)]
    pub(crate) fn synced_epoch(&self) -> u64 {
        self.cursor.last_gen()
    }
}

impl Drop for TaskJitState {
    fn drop(&mut self) {
        if self.live_instances > 0
            && let Some(ref budget) = self.budget
        {
            lock_or_recover(budget).release_instances(self.live_instances);
            self.live_instances = 0;
        }
    }
}

fn super_pack_compatible(
    pack: &SuperJitPack,
    engine: &Engine,
    guest_va: Option<&SharedMemory>,
) -> bool {
    Engine::same(engine, pack.module().engine())
        && (!pack.manifest.has_guest_va || guest_va.is_some())
        && (!pack.manifest.has_memory || pack.manifest.is_shared_memory)
}

impl SharedJitState {
    pub(crate) fn with_budget(enabled: bool, budget: Arc<Mutex<JitBudget>>) -> Self {
        Self::with_vcpu_id_and_budget(0, enabled, budget)
    }

    /// Construct a per-vCPU [`SharedJitState`] sharing the VM's [`SharedCrossVcpuJitIndex`]
    /// embedded in `budget`.
    pub(crate) fn with_vcpu_id_and_budget(
        vcpu_id: u32,
        enabled: bool,
        budget: Arc<Mutex<JitBudget>>,
    ) -> Self {
        Self::with_full_config(
            vcpu_id,
            enabled,
            budget,
            dual_speed_jit_enabled(),
            tier2_min_bytes_threshold(),
        )
    }

    fn with_full_config(
        vcpu_id: u32,
        enabled: bool,
        budget: Arc<Mutex<JitBudget>>,
        dual_speed_enabled: bool,
        tier2_min_bytes: usize,
    ) -> Self {
        let cross_vcpu_index = Arc::clone(&lock_or_recover(&budget).cross_vcpu_index);
        Self {
            core: Arc::new(SharedJitCore {
                vcpu_id,
                enabled,
                dual_speed_enabled,
                tier2_min_bytes,
                budget,
                cross_vcpu_index,
                tracker: TaskJitSyncTracker::default(),
                sync_metrics: SyncMetrics::default(),
                dual_speed_metrics: DualSpeedTelemetryCounters::default(),
                hotness: Mutex::new(Tier0HotnessTracker::default()),
                inner: Mutex::new(JitInner {
                    slots: rustc_hash::FxHashMap::default(),
                    live_slots: 0,
                    stats: JitStatsSnapshot {
                        enabled,
                        ..JitStatsSnapshot::default()
                    },
                }),
            }),
        }
    }

    #[cfg(test)]
    pub(crate) fn with_dual_speed_config(
        enabled: bool,
        budget: Arc<Mutex<JitBudget>>,
        dual_speed_enabled: bool,
        tier2_min_bytes: usize,
    ) -> Self {
        Self::with_full_config(0, enabled, budget, dual_speed_enabled, tier2_min_bytes)
    }

    /// Snapshot per-vCPU Dual-Speed JIT telemetry counters.
    #[allow(dead_code)]
    #[inline]
    pub(crate) fn dual_speed_telemetry(&self) -> DualSpeedJitTelemetry {
        self.core
            .dual_speed_metrics
            .snapshot(self.core.dual_speed_enabled, self.core.tier2_min_bytes)
    }

    /// Access the VM-wide sharded [`SharedCrossVcpuJitIndex`] shared across all vCPUs.
    #[allow(dead_code)]
    #[inline]
    pub(crate) fn cross_vcpu_index(&self) -> &Arc<SharedCrossVcpuJitIndex> {
        &self.core.cross_vcpu_index
    }

    /// Snapshot lock-free cross-vCPU JIT index statistics.
    #[allow(dead_code)]
    #[inline]
    pub(crate) fn cross_vcpu_stats(&self) -> CrossVcpuJitStats {
        self.core.cross_vcpu_index.stats()
    }

    /// Snapshot lock-free batched sync telemetry.
    #[allow(dead_code)]
    #[inline]
    pub(crate) fn sync_metrics(&self) -> SyncMetricsSnapshot {
        self.core.sync_metrics.snapshot()
    }

    /// O(1) cross-vCPU lookup by `(guest_pc, code_epoch)` without hashing or compiling Wasm.
    #[allow(dead_code)]
    #[inline]
    pub(crate) fn lookup_shared_pc(
        &self,
        engine: &Engine,
        guest_pc: u64,
        code_epoch: u64,
    ) -> Option<CrossVcpuCompiledSlot> {
        if !self.core.enabled {
            return None;
        }
        self.core
            .cross_vcpu_index
            .lookup_pc(guest_pc, code_epoch, engine)
    }

    /// Invalidate a `(guest_pc, code_epoch)` entry in the cross-vCPU hot table (e.g. SMC / `munmap`).
    #[allow(dead_code)]
    #[inline]
    pub(crate) fn invalidate_pc(&self, guest_pc: u64, code_epoch: u64) -> bool {
        self.core
            .cross_vcpu_index
            .invalidate_pc(guest_pc, code_epoch)
    }

    pub(crate) fn accepts(&self, len: usize) -> bool {
        self.core.enabled && lock_or_recover(&self.core.budget).accepts(len)
    }

    pub(crate) fn snapshot(&self) -> JitStatsSnapshot {
        let mut snap = lock_or_recover(&self.core.inner).stats.clone();
        if self.core.enabled {
            if let Some(dispatcher) = tier1_dispatcher_if_init() {
                snap.tier1_queue_depth = dispatcher.queue_depth();
                snap.tier1_dropped = dispatcher.dropped();
                snap.tier1_deduped = dispatcher.deduped();
            }
            if let Some(cache) = GLOBAL_JIT_CACHE.get() {
                snap.negative_cache_hits =
                    lock_or_recover(cache).negative_cache_hits.load(Ordering::Relaxed);
            }
        }
        snap
    }

    /// O(1) lock-free generation check via [`TaskJitSyncTracker::needs_sync`] indicating whether
    /// `task_jit` has pending slot updates to sync.
    #[inline]
    pub(crate) fn needs_sync(&self, task_jit: &TaskJitState) -> bool {
        self.core.enabled && self.core.tracker.needs_sync(&task_jit.cursor)
    }

    /// Return the `kw_host_jit_caps()` capability bitmask.
    pub(crate) fn caps(&self, has_table: bool, memory64: bool, has_hw_mmu: bool) -> i32 {
        if !self.core.enabled || !has_table {
            return 0;
        }
        compute_jit_caps(memory64, has_hw_mmu)
    }

    #[allow(clippy::too_many_arguments)]
    fn record_installed_slot(
        &self,
        task_jit: &mut TaskJitState,
        slot: u32,
        wasm_hash: [u8; 32],
        semantic_hash: [u8; 32],
        tier: JitTier,
        target: JitSlotTarget,
        input_bytes: usize,
        charge_native_bytes: usize,
        compile_ms: f64,
        source: CompileSource,
    ) {
        let (prev_ep, new_epoch, replaced) = {
            let mut inner = lock_or_recover(&self.core.inner);
            let (prev_ep, next_ep) = self.core.tracker.publish_slot(slot);
            let prev_live = inner.slots.get(&slot).and_then(|prev| {
                prev.target.is_some().then_some((
                    prev.input_bytes,
                    prev.charged_native_bytes,
                    prev.wasm_hash,
                    prev.semantic_hash,
                ))
            });
            let replaced = match prev_live {
                Some((in_bytes, nat_bytes, prev_wh, prev_sh)) => {
                    inner.stats.freed += 1;
                    Some((in_bytes, nat_bytes, prev_wh, prev_sh))
                }
                None => {
                    inner.live_slots += 1;
                    None
                }
            };
            inner.slots.insert(
                slot,
                JitSlotEntry {
                    epoch: next_ep,
                    wasm_hash,
                    semantic_hash,
                    tier,
                    target: Some(target),
                    input_bytes,
                    charged_native_bytes: charge_native_bytes,
                },
            );
            inner.stats.compiled += 1;
            inner.stats.compile_ms += compile_ms;
            match source {
                CompileSource::MemoryHit { semantic_dedup, .. } => {
                    inner.stats.cache_hits += 1;
                    inner.stats.shared_cache_hits += 1;
                    self.core
                        .dual_speed_metrics
                        .shared_cache_hits
                        .fetch_add(1, Ordering::Relaxed);
                    if semantic_dedup {
                        inner.stats.semantic_dedup_hits += 1;
                        self.core
                            .dual_speed_metrics
                            .semantic_dedup_hits
                            .fetch_add(1, Ordering::Relaxed);
                    }
                }
                CompileSource::DiskHit { semantic_dedup } => {
                    inner.stats.cache_hits += 1;
                    inner.stats.disk_cache_hits += 1;
                    if semantic_dedup {
                        inner.stats.semantic_dedup_hits += 1;
                        self.core
                            .dual_speed_metrics
                            .semantic_dedup_hits
                            .fetch_add(1, Ordering::Relaxed);
                    }
                }
                CompileSource::Tier0Compiled => {
                    inner.stats.tier0_compiled += 1;
                }
                CompileSource::Tier1Fallback => {}
            }
            inner.stats.live = inner.live_slots as u64;
            if inner.stats.live > inner.stats.max_live {
                inner.stats.max_live = inner.stats.live;
            }
            (prev_ep, next_ep, replaced)
        };
        if let Some((prev_in, prev_nat, prev_wh, prev_sh)) = replaced {
            lock_or_recover(&self.core.budget).release_slot(prev_in, prev_nat);
            if prev_sh != semantic_hash {
                if let Some(dispatcher) = tier1_dispatcher_if_init() {
                    dispatcher.cancel_slot(&self.core, slot, prev_sh);
                }
                if prev_wh != [0u8; 32] {
                    discard_unbuilt_block_in_active_builders(&prev_wh);
                }
            }
        }
        task_jit
            .cursor
            .record_local_compile(slot, prev_ep, new_epoch);
    }

    fn plan_slot_updates_into(&self, task_jit: &mut TaskJitState) -> u64 {
        let inner = lock_or_recover(&self.core.inner);
        let target_gen = self
            .core
            .tracker
            .plan_delta_into(&task_jit.cursor, &mut task_jit.delta_scratch);
        task_jit.update_scratch.clear();
        task_jit.update_scratch.reserve(task_jit.delta_scratch.len());
        for &delta in &task_jit.delta_scratch {
            let (wasm_hash, target) = match delta.op {
                SlotDeltaOp::Install => match inner.slots.get(&delta.slot) {
                    Some(entry) => (entry.wasm_hash, entry.target.clone()),
                    None => ([0u8; 32], None),
                },
                SlotDeltaOp::Clear => ([0u8; 32], None),
            };
            task_jit.update_scratch.push(PlannedSlotUpdate {
                delta,
                wasm_hash,
                target,
            });
        }
        target_gen
    }

    /// Choose the single best compatible [`SuperJitPack`] covering the maximum number of pending
    /// `Install` slots in `updates` so a task instantiates at most **1** Super-Module instead of
    /// `M` micro-modules.
    fn select_best_super_pack(
        updates: &[PlannedSlotUpdate],
        current_pack: Option<&Arc<SuperJitPack>>,
        engine: &Engine,
        guest_va: Option<&SharedMemory>,
    ) -> Option<Arc<SuperJitPack>> {
        let mut candidates: Vec<Arc<SuperJitPack>> = Vec::with_capacity(3);
        let push_unique = |list: &mut Vec<Arc<SuperJitPack>>, pack: Arc<SuperJitPack>| {
            if super_pack_compatible(&pack, engine, guest_va)
                && !list.iter().any(|existing| Arc::ptr_eq(existing, &pack))
            {
                list.push(pack);
            }
        };

        if let Some(cur) = current_pack {
            push_unique(&mut candidates, Arc::clone(cur));
        }
        for u in updates {
            if let Some(JitSlotTarget::Super(pack, _)) = &u.target {
                push_unique(&mut candidates, Arc::clone(pack));
            }
        }
        if let Some(builder) = super_jit_builder_for(engine, guest_va.is_some())
            && builder.generation() != 0
            && let Some(pack) = builder.latest_pack()
        {
            push_unique(&mut candidates, pack);
        }

        if candidates.is_empty() {
            return None;
        }

        let mut best: Option<(Arc<SuperJitPack>, usize, bool)> = None;
        for cand in candidates {
            let covered = updates
                .iter()
                .filter(|u| u.target.is_some() && cand.contains_hash(&u.wasm_hash))
                .count();
            if covered == 0 {
                continue;
            }
            let is_current = current_pack.is_some_and(|cur| Arc::ptr_eq(cur, &cand));
            let replace = match &best {
                None => true,
                Some((_, best_cov, best_is_cur)) => {
                    covered > *best_cov || (covered == *best_cov && is_current && !*best_is_cur)
                }
            };
            if replace {
                best = Some((cand, covered, is_current));
            }
        }
        best.map(|(pack, _, _)| pack)
    }

    /// Execute a batch of `updates` synchronously when EVERY pending `Install` is already present
    /// in `task_jit.super_rt` and all other updates are `Clear`s.
    fn execute_inline_batch<T: 'static>(
        &self,
        mut store: impl AsContextMut<Data = T>,
        table: Table,
        task_jit: &mut TaskJitState,
        target_epoch: u64,
    ) -> (usize, usize) {
        let table_size = table.size(&store);
        let mut updates = std::mem::take(&mut task_jit.update_scratch);
        let mut installed_super = 0usize;
        let mut cleared = 0usize;

        for u in updates.drain(..) {
            let slot = u.delta.slot;
            let idx = u64::from(slot);
            if idx >= table_size {
                continue;
            }
            if u.target.is_none() || u.delta.op == SlotDeltaOp::Clear {
                self.clear_super_slot(&mut store, task_jit, slot);
                if let Some(orig) = task_jit.saved_originals.remove(&slot) {
                    let _ = table.set(&mut store, idx, orig);
                }
                task_jit.cursor.apply_delta_slot(SlotDelta {
                    op: SlotDeltaOp::Clear,
                    ..u.delta
                });
                cleared += 1;
            } else if let Some(JitSlotTarget::Wave18Aot(ref binding)) = u.target {
                self.clear_super_slot(&mut store, task_jit, slot);
                if binding.is_invalidated() {
                    if let Some(orig) = task_jit.saved_originals.remove(&slot) {
                        let _ = table.set(&mut store, idx, orig);
                    }
                    task_jit.cursor.apply_delta_slot(SlotDelta {
                        op: SlotDeltaOp::Clear,
                        ..u.delta
                    });
                    cleared += 1;
                } else {
                    let func = wrap_wave18_slot_func(&mut store, binding);
                    if !task_jit.saved_originals.contains_key(&slot)
                        && let Some(orig) = table.get(&mut store, idx)
                    {
                        task_jit.saved_originals.insert(slot, orig);
                    }
                    if table.set(&mut store, idx, Ref::Func(Some(func))).is_ok() {
                        task_jit.cursor.apply_delta_slot(u.delta);
                        installed_super += 1;
                    }
                }
            } else if let Some((_, _, retired)) = task_jit.install_from_resident_super_rts(
                &mut store,
                &table,
                slot,
                &u.wasm_hash,
                None,
            ) {
                self.release_retired_super_instances(task_jit, retired);
                task_jit.cursor.apply_delta_slot(u.delta);
                installed_super += 1;
            } else {
                self.clear_super_slot(&mut store, task_jit, slot);
                if let Some(orig) = task_jit.saved_originals.remove(&slot) {
                    let _ = table.set(&mut store, idx, orig);
                }
            }
        }

        task_jit.update_scratch = updates;
        task_jit.cursor.commit_gen(target_epoch);
        if installed_super > 0 {
            self.core
                .sync_metrics
                .super_slots_coalesced
                .fetch_add(installed_super as u64, Ordering::Relaxed);
        }
        if cleared > 0 {
            self.core
                .sync_metrics
                .slots_cleared
                .fetch_add(cleared as u64, Ordering::Relaxed);
        }
        (installed_super, cleared)
    }

    /// Zero-`Box::pin` synchronous fast path for task JIT synchronization.
    ///
    /// - Returns [`InlineSyncOutcome::UpToDate`] in ~1 ns when `synced_epoch == global_epoch`.
    /// - Returns [`InlineSyncOutcome::CompletedInline`] when all pending slot updates are `Clear`s
    ///   or Super-Module members already present in `task_jit.super_rt`, executing them inline
    ///   with **0 `Box::pin(ColdJitSyncFuture)`** and **0 `Instance::new_async`**!
    /// - Returns [`InlineSyncOutcome::NeedsAsyncInstantiation`] only when a new Wasm `Instance`
    ///   must actually be created via [`Self::sync_task_async`].
    #[allow(dead_code)]
    pub(crate) fn try_sync_task_inline<T: 'static>(
        &self,
        mut store: impl AsContextMut<Data = T>,
        task_jit: &mut TaskJitState,
    ) -> InlineSyncOutcome {
        self.core
            .sync_metrics
            .sync_calls
            .fetch_add(1, Ordering::Relaxed);
        if !self.core.enabled || !self.core.tracker.needs_sync(&task_jit.cursor) {
            self.core
                .sync_metrics
                .sync_up_to_date
                .fetch_add(1, Ordering::Relaxed);
            return InlineSyncOutcome::UpToDate;
        }
        let Some(table) = task_jit.table else {
            task_jit.cursor.commit_gen(self.core.tracker.current_gen());
            self.core
                .sync_metrics
                .sync_inline_completed
                .fetch_add(1, Ordering::Relaxed);
            return InlineSyncOutcome::CompletedInline {
                installed_super: 0,
                cleared: 0,
            };
        };

        let target_epoch = self.plan_slot_updates_into(task_jit);
        let mut pending_instances = 0usize;
        for u in &task_jit.update_scratch {
            if u.target.is_some() && u.delta.op == SlotDeltaOp::Install {
                let is_wave18 = matches!(u.target, Some(JitSlotTarget::Wave18Aot(_)));
                let already_in_super = task_jit.has_super_member(&u.wasm_hash);
                if !is_wave18 && !already_in_super {
                    pending_instances += 1;
                }
            }
        }

        if pending_instances == 0 {
            let (installed_super, cleared) =
                self.execute_inline_batch(&mut store, table, task_jit, target_epoch);
            self.core
                .sync_metrics
                .sync_inline_completed
                .fetch_add(1, Ordering::Relaxed);
            return InlineSyncOutcome::CompletedInline {
                installed_super,
                cleared,
            };
        }

        InlineSyncOutcome::NeedsAsyncInstantiation { pending_instances }
    }

    fn release_retired_super_instances(&self, task_jit: &mut TaskJitState, count: usize) {
        if count == 0 {
            return;
        }
        let release = count.min(task_jit.live_instances);
        if release > 0 {
            task_jit.live_instances -= release;
            task_jit.retired_store_instances =
                task_jit.retired_store_instances.saturating_add(release);
            lock_or_recover(&self.core.budget).release_instances(release);
        }
    }

    fn clear_super_slot<T>(
        &self,
        store: impl AsContextMut<Data = T>,
        task_jit: &mut TaskJitState,
        slot: u32,
    ) {
        let retired = task_jit.clear_super_slot_in_rts(store, slot);
        self.release_retired_super_instances(task_jit, retired);
    }

    /// Migrate any active `(slot, member_hash)` bindings in `old_rt` that `new_rt` can serve
    /// atomically into `new_rt` and `env.table`, clearing only migrated witness globals in
    /// `old_rt`. Active slots NOT covered by `new_rt` remain untouched in `old_rt` so `env.table`
    /// never points to a `SuperJitRuntime` whose `$slot` witness global has been zeroed.
    fn migrate_super_slots<T>(
        mut store: impl AsContextMut<Data = T>,
        table: &Table,
        old_rt: &mut SuperJitRuntime,
        new_rt: &mut SuperJitRuntime,
    ) {
        let table_size = table.size(&store);
        for (slot, member_hash) in old_rt.active_slot_hashes() {
            if u64::from(slot) >= table_size || new_rt.lookup(&member_hash).is_none() {
                continue;
            }
            if matches!(
                new_rt.install_member_in_slot(&mut store, table, slot, &member_hash),
                Ok(Some(_))
            ) {
                old_rt.clear_slot(&mut store, slot);
            }
        }
    }

    /// Activate `pack` as `task_jit.super_rt` without ever zeroing active `$slot` globals still
    /// referenced by `env.table` and without leaking `JitBudget` instance permits:
    ///
    /// 1. Instantiates `pack` BEFORE touching the previous `super_rt` (rollback-safe on failure).
    /// 2. Atomically migrates every active slot covered by `new_rt` into `new_rt` + `env.table`.
    /// 3. Immediately retires `old_rt` and releases its `JitBudget` instance permit once all of
    ///    its active slots have been migrated/cleared (`active_slot_count() == 0`).
    /// 4. If `old_rt` still owns active `env.table` slots absent from `new_rt` (e.g. a warm
    ///    disk-loaded pack alongside a newly built supplemental pack), retains `old_rt` intact
    ///    in the bounded `retained_super_rts` ring until its remaining slots are overwritten or
    ///    freed. If the ring cap is exceeded, restores `env.table` fallback stubs BEFORE clearing
    ///    the evicted runtime's witness globals and releasing its budget permit.
    #[allow(clippy::too_many_arguments)]
    async fn activate_super_pack_async<T: Send + 'static>(
        &self,
        mut store: impl AsContextMut<Data = T> + Send,
        memory: &SharedMemory,
        guest_va: Option<&SharedMemory>,
        table: Table,
        task_jit: &mut TaskJitState,
        pack: Arc<SuperJitPack>,
        new_gen: Option<u64>,
    ) -> bool {
        if task_jit
            .super_pack
            .as_ref()
            .is_some_and(|cur| Arc::ptr_eq(cur, &pack) || cur.pack_key == pack.pack_key)
        {
            if let Some(g) = new_gen {
                task_jit.super_gen = g;
            }
            return true;
        }

        // Fast path: if `pack` is already live in `retained_super_rts`, promote it back without
        // creating another Wasmtime `Instance`!
        if let Some(pos) = task_jit
            .retained_super_rts
            .iter()
            .position(|(_, p)| Arc::ptr_eq(p, &pack) || p.pack_key == pack.pack_key)
            && let Some((mut promoted_rt, promoted_pack)) = task_jit.retained_super_rts.remove(pos)
        {
            let mut retired = 0usize;
            if let (Some(mut old_rt), Some(old_pack)) =
                (task_jit.super_rt.take(), task_jit.super_pack.take())
            {
                Self::migrate_super_slots(&mut store, &table, &mut old_rt, &mut promoted_rt);
                if old_rt.active_slot_count() == 0 {
                    retired += 1;
                } else {
                    task_jit.retained_super_rts.push_back((old_rt, old_pack));
                }
            }
            task_jit.super_rt = Some(promoted_rt);
            task_jit.super_pack = Some(promoted_pack);
            if let Some(g) = new_gen {
                task_jit.super_gen = g;
            }
            self.release_retired_super_instances(task_jit, retired);
            return true;
        }

        let store_engine = store.as_context().engine().clone();
        if !super_pack_compatible(&pack, &store_engine, guest_va) {
            return false;
        }
        if !lock_or_recover(&self.core.budget).take_instance() {
            return false;
        }

        let mut new_rt = match SuperJitRuntime::instantiate_async(
            &mut store,
            &pack,
            Some(memory.clone().into()),
            guest_va.map(|g| g.clone().into()),
            Some(table),
        )
        .await
        {
            Ok(rt) => rt,
            Err(_) => {
                lock_or_recover(&self.core.budget).release_instances(1);
                if let Some(g) = new_gen {
                    task_jit.super_gen = g;
                }
                return false;
            }
        };

        task_jit.live_instances += 1;
        let mut retired = 0usize;

        // Migrate any matching active slots from the previous `super_rt` into `new_rt`.
        if let (Some(mut old_rt), Some(old_pack)) =
            (task_jit.super_rt.take(), task_jit.super_pack.take())
        {
            Self::migrate_super_slots(&mut store, &table, &mut old_rt, &mut new_rt);
            if old_rt.active_slot_count() == 0 {
                retired += 1;
            } else {
                task_jit.retained_super_rts.push_back((old_rt, old_pack));
            }
        }

        // Also migrate any matching active slots from older retained runtimes into `new_rt`,
        // immediately retiring any retained runtime whose active slots drop to zero.
        let mut i = 0usize;
        while i < task_jit.retained_super_rts.len() {
            Self::migrate_super_slots(
                &mut store,
                &table,
                &mut task_jit.retained_super_rts[i].0,
                &mut new_rt,
            );
            if task_jit.retained_super_rts[i].0.active_slot_count() == 0 {
                task_jit.retained_super_rts.remove(i);
                retired += 1;
            } else {
                i += 1;
            }
        }

        // Enforce bounded retained ring cap. If eviction is ever needed, restore `env.table`
        // fallback stubs BEFORE clearing the evicted runtime's witness globals.
        while task_jit.retained_super_rts.len() > MAX_RETAINED_SUPER_RTS {
            if let Some((mut evicted_rt, _)) = task_jit.retained_super_rts.pop_front() {
                let table_size = table.size(&store);
                for active_slot in evicted_rt.active_slots() {
                    if u64::from(active_slot) < table_size
                        && let Some(orig) = task_jit.saved_originals.remove(&active_slot)
                    {
                        let _ = table.set(&mut store, u64::from(active_slot), orig);
                    }
                }
                evicted_rt.clear_all_slots(&mut store);
                retired += 1;
            }
        }

        task_jit.super_rt = Some(new_rt);
        task_jit.super_pack = Some(pack);
        if let Some(g) = new_gen {
            task_jit.super_gen = g;
        }
        self.release_retired_super_instances(task_jit, retired);
        true
    }

    #[allow(clippy::too_many_arguments)]
    async fn try_install_from_super_builder_async<T: Send + 'static>(
        &self,
        mut store: impl AsContextMut<Data = T> + Send,
        engine: &Engine,
        memory: &SharedMemory,
        guest_va: Option<&SharedMemory>,
        table: Table,
        task_jit: &mut TaskJitState,
        slot: u32,
        wasm_hash: &[u8; 32],
        canonical_hash: Option<&[u8; 32]>,
    ) -> Option<(Arc<SuperJitPack>, [u8; 32])> {
        let builder = super_jit_builder_for(engine, guest_va.is_some())?;
        let builder_gen = builder.generation();
        if builder_gen == 0 {
            return None;
        }

        let needs_gen_check = task_jit.super_gen != builder_gen;
        let already_resident = task_jit.has_any_super_member(wasm_hash, canonical_hash);
        if (needs_gen_check || !already_resident)
            && let Some(pack) = builder.find_pack_for_hash(wasm_hash, canonical_hash)
            && super_pack_compatible(&pack, engine, guest_va)
        {
            let _ = self
                .activate_super_pack_async(
                    &mut store,
                    memory,
                    guest_va,
                    table,
                    task_jit,
                    pack,
                    Some(builder_gen),
                )
                .await;
        }

        let (pack, member_key, retired) = task_jit.install_from_resident_super_rts(
            &mut store,
            &table,
            slot,
            wasm_hash,
            canonical_hash,
        )?;
        self.release_retired_super_instances(task_jit, retired);
        Some((pack, member_key))
    }

    #[allow(clippy::too_many_arguments)]
    async fn install_super_slot_for_sync_async<T: Send + 'static>(
        &self,
        mut store: impl AsContextMut<Data = T> + Send,
        memory: &SharedMemory,
        guest_va: Option<&SharedMemory>,
        table: Table,
        task_jit: &mut TaskJitState,
        slot: u32,
        pack: &Arc<SuperJitPack>,
        wasm_hash: &[u8; 32],
    ) -> bool {
        if let Some((_, _, retired)) = task_jit.install_from_resident_super_rts(
            &mut store, &table, slot, wasm_hash, None,
        ) {
            self.release_retired_super_instances(task_jit, retired);
            return true;
        }
        if !self
            .activate_super_pack_async(
                &mut store,
                memory,
                guest_va,
                table,
                task_jit,
                Arc::clone(pack),
                None,
            )
            .await
        {
            return false;
        }
        if let Some((_, _, retired)) = task_jit.install_from_resident_super_rts(
            &mut store, &table, slot, wasm_hash, None,
        ) {
            self.release_retired_super_instances(task_jit, retired);
            return true;
        }
        false
    }

    #[cfg(test)]
    fn test_block_on<F: std::future::Future>(fut: F) -> F::Output {
        thread_local! {
            static RT: tokio::runtime::Runtime = tokio::runtime::Builder::new_current_thread()
                .build()
                .expect("jit test tokio runtime");
        }
        RT.with(|rt| rt.block_on(fut))
    }

    #[cfg(test)]
    pub(crate) fn sync_task<T: Send + 'static>(
        &self,
        store: impl AsContextMut<Data = T> + Send,
        memory: &SharedMemory,
        guest_va: Option<&SharedMemory>,
        task_jit: &mut TaskJitState,
    ) -> Result<()> {
        Self::test_block_on(self.sync_task_async(store, memory, guest_va, task_jit))
    }

    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn compile<T: Send + 'static>(
        &self,
        store: impl AsContextMut<Data = T> + Send,
        engine: &Engine,
        memory: &SharedMemory,
        guest_va: Option<&SharedMemory>,
        task_jit: &mut TaskJitState,
        wasm_bytes: &[u8],
        slot: u32,
        flags: i32,
    ) -> i32 {
        Self::test_block_on(self.compile_async(
            store, engine, memory, guest_va, task_jit, wasm_bytes, slot, flags,
        ))
    }

    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn compile_for_pc<T: Send + 'static>(
        &self,
        store: impl AsContextMut<Data = T> + Send,
        engine: &Engine,
        memory: &SharedMemory,
        guest_va: Option<&SharedMemory>,
        task_jit: &mut TaskJitState,
        guest_pc: u64,
        code_epoch: u64,
        wasm_bytes: &[u8],
        slot: u32,
        flags: i32,
    ) -> i32 {
        Self::test_block_on(self.compile_for_pc_async(
            store, engine, memory, guest_va, task_jit, guest_pc, code_epoch, wasm_bytes, slot,
            flags,
        ))
    }

    /// Async variant of [`Self::sync_task`] safe to invoke inside an active Wasmtime fiber
    /// (`call_async` / `func_wrap_async`).
    ///
    /// Executes an inline synchronous fast path whenever `synced_epoch == global_epoch` or all
    /// pending deltas are `Clear`s / already-resident Super-Module slots, coalesces Super-Module
    /// updates into **1** `SuperJitRuntime` instance per task instead of `M` micro-modules, and
    /// batches `JitBudget` reservation into a single mutex acquisition.
    pub(crate) async fn sync_task_async<T: Send + 'static>(
        &self,
        mut store: impl AsContextMut<Data = T> + Send,
        memory: &SharedMemory,
        guest_va: Option<&SharedMemory>,
        task_jit: &mut TaskJitState,
    ) -> Result<()> {
        self.core
            .sync_metrics
            .sync_calls
            .fetch_add(1, Ordering::Relaxed);
        if !self.core.enabled || !self.core.tracker.needs_sync(&task_jit.cursor) {
            self.core
                .sync_metrics
                .sync_up_to_date
                .fetch_add(1, Ordering::Relaxed);
            return Ok(());
        }
        let Some(table) = task_jit.table else {
            task_jit.cursor.commit_gen(self.core.tracker.current_gen());
            self.core
                .sync_metrics
                .sync_inline_completed
                .fetch_add(1, Ordering::Relaxed);
            return Ok(());
        };

        let target_epoch = self.plan_slot_updates_into(task_jit);
        let all_inline = task_jit.update_scratch.iter().all(|u| {
            u.target.is_none()
                || u.delta.op == SlotDeltaOp::Clear
                || matches!(u.target, Some(JitSlotTarget::Wave18Aot(_)))
                || task_jit.has_super_member(&u.wasm_hash)
        });
        if all_inline {
            let _ = self.execute_inline_batch(&mut store, table, task_jit, target_epoch);
            self.core
                .sync_metrics
                .sync_inline_completed
                .fetch_add(1, Ordering::Relaxed);
            return Ok(());
        }

        self.core
            .sync_metrics
            .sync_async_executed
            .fetch_add(1, Ordering::Relaxed);

        // Coalesce all Super-Module-covered slots into at most ONE `SuperJitRuntime` instance,
        // migrating existing active slots cleanly without zeroing live `$slot` globals.
        let store_engine = store.as_context().engine().clone();
        if let Some(best_pack) = Self::select_best_super_pack(
            &task_jit.update_scratch,
            task_jit.super_pack.as_ref(),
            &store_engine,
            guest_va,
        ) && task_jit
            .super_pack
            .as_ref()
            .is_none_or(|cur| !Arc::ptr_eq(cur, &best_pack) && cur.pack_key != best_pack.pack_key)
        {
            let before_created = task_jit.store_instance_footprint();
            self.core
                .sync_metrics
                .budget_lock_acquisitions
                .fetch_add(1, Ordering::Relaxed);
            if self
                .activate_super_pack_async(
                    &mut store,
                    memory,
                    guest_va,
                    table,
                    task_jit,
                    best_pack,
                    None,
                )
                .await
                && task_jit.store_instance_footprint() > before_created
            {
                self.core
                    .sync_metrics
                    .super_instances_created
                    .fetch_add(1, Ordering::Relaxed);
            }
        }

        let table_size = table.size(&store);
        let mut updates = std::mem::take(&mut task_jit.update_scratch);

        // Reserve budget permits for any remaining uncovered `Single` micro-modules in ONE lock!
        let uncovered_singles = updates
            .iter()
            .filter(|u| {
                u64::from(u.delta.slot) < table_size
                    && matches!(u.target, Some(JitSlotTarget::Single(..)))
                    && !task_jit.has_super_member(&u.wasm_hash)
            })
            .count();
        let mut reserved_permits = if uncovered_singles > 0 {
            self.core
                .sync_metrics
                .budget_lock_acquisitions
                .fetch_add(1, Ordering::Relaxed);
            lock_or_recover(&self.core.budget).take_instances_up_to(uncovered_singles)
        } else {
            0
        };
        let mut unused_permits = 0usize;
        let mut super_coalesced = 0u64;
        let mut single_created = 0u64;
        let mut slots_cleared = 0u64;

        for u in updates.drain(..) {
            let slot = u.delta.slot;
            let idx = u64::from(slot);
            if idx >= table_size {
                continue;
            }
            if u.target.is_none() || u.delta.op == SlotDeltaOp::Clear {
                self.clear_super_slot(&mut store, task_jit, slot);
                if let Some(orig) = task_jit.saved_originals.remove(&slot) {
                    let _ = table.set(&mut store, idx, orig);
                }
                task_jit.cursor.apply_delta_slot(SlotDelta {
                    op: SlotDeltaOp::Clear,
                    ..u.delta
                });
                slots_cleared += 1;
                continue;
            }

            if let Some((_, _, retired)) = task_jit.install_from_resident_super_rts(
                &mut store,
                &table,
                slot,
                &u.wasm_hash,
                None,
            ) {
                self.release_retired_super_instances(task_jit, retired);
                task_jit.cursor.apply_delta_slot(u.delta);
                super_coalesced += 1;
                continue;
            }

            match u.target {
                Some(JitSlotTarget::Wave18Aot(binding)) => {
                    self.clear_super_slot(&mut store, task_jit, slot);
                    if binding.is_invalidated() {
                        if let Some(orig) = task_jit.saved_originals.remove(&slot) {
                            let _ = table.set(&mut store, idx, orig);
                        }
                        task_jit.cursor.apply_delta_slot(SlotDelta {
                            op: SlotDeltaOp::Clear,
                            ..u.delta
                        });
                        slots_cleared += 1;
                    } else {
                        let func = wrap_wave18_slot_func(&mut store, &binding);
                        if !task_jit.saved_originals.contains_key(&slot)
                            && let Some(orig) = table.get(&mut store, idx)
                        {
                            task_jit.saved_originals.insert(slot, orig);
                        }
                        if table.set(&mut store, idx, Ref::Func(Some(func))).is_ok() {
                            task_jit.cursor.apply_delta_slot(u.delta);
                            super_coalesced += 1;
                        }
                    }
                }
                Some(JitSlotTarget::Super(pack, wasm_hash)) => {
                    if self
                        .install_super_slot_for_sync_async(
                            &mut store, memory, guest_va, table, task_jit, slot, &pack, &wasm_hash,
                        )
                        .await
                    {
                        task_jit.cursor.apply_delta_slot(u.delta);
                        super_coalesced += 1;
                    } else if let Some(orig) = task_jit.saved_originals.remove(&slot) {
                        let _ = table.set(&mut store, idx, orig);
                    }
                }
                Some(JitSlotTarget::Single(module, import_layout)) => {
                    self.clear_super_slot(&mut store, task_jit, slot);
                    if reserved_permits > 0 {
                        reserved_permits -= 1;
                        match instantiate_jit_module_async(
                            &mut store,
                            memory,
                            guest_va,
                            table,
                            &module,
                            import_layout,
                        )
                        .await
                        {
                            Ok(func) => {
                                if !task_jit.saved_originals.contains_key(&slot)
                                    && let Some(orig) = table.get(&mut store, idx)
                                {
                                    task_jit.saved_originals.insert(slot, orig);
                                }
                                if table.set(&mut store, idx, Ref::Func(Some(func))).is_ok() {
                                    task_jit.live_instances += 1;
                                    task_jit.cursor.apply_delta_slot(u.delta);
                                    single_created += 1;
                                } else {
                                    unused_permits += 1;
                                }
                            }
                            Err(_) => {
                                unused_permits += 1;
                                if let Some(orig) = task_jit.saved_originals.remove(&slot) {
                                    let _ = table.set(&mut store, idx, orig);
                                }
                            }
                        }
                    } else if let Some(orig) = task_jit.saved_originals.remove(&slot) {
                        let _ = table.set(&mut store, idx, orig);
                    }
                }
                None => {}
            }
        }

        let leftover = reserved_permits + unused_permits;
        if leftover > 0 {
            lock_or_recover(&self.core.budget).release_instances(leftover);
        }
        task_jit.update_scratch = updates;
        task_jit.cursor.commit_gen(target_epoch);

        if super_coalesced > 0 {
            self.core
                .sync_metrics
                .super_slots_coalesced
                .fetch_add(super_coalesced, Ordering::Relaxed);
        }
        if single_created > 0 {
            self.core
                .sync_metrics
                .single_instances_created
                .fetch_add(single_created, Ordering::Relaxed);
        }
        if slots_cleared > 0 {
            self.core
                .sync_metrics
                .slots_cleared
                .fetch_add(slots_cleared, Ordering::Relaxed);
        }
        Ok(())
    }

    /// Async variant of [`Self::compile`] safe to invoke inside an active Wasmtime fiber
    /// (`func_wrap_async`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) async fn compile_async<T: Send + 'static>(
        &self,
        store: impl AsContextMut<Data = T> + Send,
        engine: &Engine,
        memory: &SharedMemory,
        guest_va: Option<&SharedMemory>,
        task_jit: &mut TaskJitState,
        wasm_bytes: &[u8],
        slot: u32,
        flags: i32,
    ) -> i32 {
        self.compile_inner_async(
            store, engine, memory, guest_va, task_jit, wasm_bytes, slot, flags, None,
        )
        .await
    }

    /// Cross-vCPU `(guest_pc, code_epoch)`-indexed async compile safe inside an active Wasmtime
    /// fiber.
    #[allow(dead_code)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) async fn compile_for_pc_async<T: Send + 'static>(
        &self,
        store: impl AsContextMut<Data = T> + Send,
        engine: &Engine,
        memory: &SharedMemory,
        guest_va: Option<&SharedMemory>,
        task_jit: &mut TaskJitState,
        guest_pc: u64,
        code_epoch: u64,
        wasm_bytes: &[u8],
        slot: u32,
        flags: i32,
    ) -> i32 {
        self.compile_inner_async(
            store,
            engine,
            memory,
            guest_va,
            task_jit,
            wasm_bytes,
            slot,
            flags,
            Some(GuestCodeKey {
                guest_pc,
                code_epoch,
            }),
        )
        .await
    }

    #[allow(clippy::too_many_arguments)]
    async fn compile_inner_async<T: Send + 'static>(
        &self,
        mut store: impl AsContextMut<Data = T> + Send,
        engine: &Engine,
        memory: &SharedMemory,
        guest_va: Option<&SharedMemory>,
        task_jit: &mut TaskJitState,
        wasm_bytes: &[u8],
        slot: u32,
        _flags: i32,
        pc_key: Option<GuestCodeKey>,
    ) -> i32 {
        if !self.core.enabled {
            return -1;
        }
        {
            let mut budget = lock_or_recover(&self.core.budget);
            if !budget.accepts(wasm_bytes.len()) {
                return -1;
            }
            budget.live_slots += 1;
            budget.input_bytes += wasm_bytes.len();
        }
        let mut reserved_slot = true;
        let mut reserved_input_bytes = wasm_bytes.len();
        let t0 = Instant::now();
        let mut reserved_native_bytes = 0usize;
        let mut reserved_instance = false;
        let res = async {
            let table = task_jit
                .table
                .ok_or_else(|| format_err!("kernel exports no __indirect_function_table"))?;
            if wasm_bytes.is_empty() || wasm_bytes.len() > MAX_JIT_MODULE_BYTES {
                return Err(format_err!("bad jit module size {}", wasm_bytes.len()));
            }
            let idx = u64::from(slot);
            if idx >= table.size(&store) {
                return Err(format_err!("bad jit table slot {slot}"));
            }

            self.sync_task_async(&mut store, memory, guest_va, task_jit)
                .await?;

            // 0. O(1) Cross-vCPU `(guest_pc, code_epoch)` hot table lookup (~20 ns `Module::clone()`).
            if let Some(key) = pc_key
                && let Some(hit) = self
                    .core
                    .cross_vcpu_index
                    .lookup_pc(key.guest_pc, key.code_epoch, engine)
                && (self.core.dual_speed_enabled || hit.tier == JitTier::Tier1)
            {
                self.core
                    .cross_vcpu_index
                    .duplicate_compiles_avoided
                    .fetch_add(1, Ordering::Relaxed);
                match hit.target {
                    CrossVcpuTarget::Super(pack, hash) => {
                        if self
                            .install_super_slot_for_sync_async(
                                &mut store, memory, guest_va, table, task_jit, slot, &pack, &hash,
                            )
                            .await
                        {
                            reserved_input_bytes = 0;
                            reserved_slot = false;
                            let ms = t0.elapsed().as_secs_f64() * 1000.0;
                            self.record_installed_slot(
                                task_jit,
                                slot,
                                hash,
                                hit.semantic_hash,
                                JitTier::Tier1,
                                JitSlotTarget::Super(pack, hash),
                                wasm_bytes.len(),
                                0,
                                ms,
                                CompileSource::MemoryHit {
                                    tier: JitTier::Tier1,
                                    semantic_dedup: false,
                                },
                            );
                            return Ok(());
                        }
                    }
                    CrossVcpuTarget::Single(module, import_layout) => {
                        {
                            let mut budget = lock_or_recover(&self.core.budget);
                            if !budget.take_instance() {
                                return Err(format_err!("guest JIT budget exhausted"));
                            }
                            reserved_instance = true;
                        }
                        let func = instantiate_jit_module_async(
                            &mut store,
                            memory,
                            guest_va,
                            table,
                            &module,
                            import_layout,
                        )
                        .await?;
                        self.clear_super_slot(&mut store, task_jit, slot);
                        if !task_jit.saved_originals.contains_key(&slot)
                            && let Some(orig) = table.get(&mut store, idx)
                        {
                            task_jit.saved_originals.insert(slot, orig);
                        }
                        table.set(&mut store, idx, Ref::Func(Some(func)))?;
                        task_jit.live_instances += 1;
                        reserved_instance = false;
                        reserved_input_bytes = 0;
                        reserved_slot = false;
                        let ms = t0.elapsed().as_secs_f64() * 1000.0;
                        self.record_installed_slot(
                            task_jit,
                            slot,
                            hit.wasm_hash,
                            hit.semantic_hash,
                            hit.tier,
                            JitSlotTarget::Single(module, import_layout),
                            wasm_bytes.len(),
                            0,
                            ms,
                            CompileSource::MemoryHit {
                                tier: hit.tier,
                                semantic_dedup: false,
                            },
                        );
                        if hit.tier == JitTier::Tier0 {
                            let sem = canonical_codegen_wasm_hash(wasm_bytes)
                                .unwrap_or(hit.semantic_hash);
                            self.core.maybe_promote_tier0_block(
                                hit.wasm_hash,
                                sem,
                                wasm_bytes,
                                engine,
                                guest_va.is_some(),
                                slot,
                                true,
                            );
                        }
                        return Ok(());
                    }
                }
            }

            let wasm_hash: [u8; 32] = Sha256::digest(wasm_bytes).into();
            let canonical_hash = canonical_codegen_wasm_hash(wasm_bytes);
            let semantic_hash = canonical_hash.unwrap_or(wasm_hash);

            // Fast path: O(1) Super-Module lookup/install (zero single-block compile or
            // per-block instantiation; hot internal edges run via direct Wasm `return_call`).
            if let Some((pack, member_key)) = self
                .try_install_from_super_builder_async(
                    &mut store,
                    engine,
                    memory,
                    guest_va,
                    table,
                    task_jit,
                    slot,
                    &wasm_hash,
                    canonical_hash.as_ref(),
                )
                .await
            {
                let shared_entry = CrossVcpuCompiledSlot {
                    wasm_hash: member_key,
                    semantic_hash,
                    target: CrossVcpuTarget::Super(Arc::clone(&pack), member_key),
                    tier: JitTier::Tier1,
                    native_bytes: 0,
                    compiled_by_vcpu: self.core.vcpu_id,
                    code_epoch: pc_key.map_or(0, |k| k.code_epoch),
                };
                if let Some(key) = pc_key {
                    self.core.cross_vcpu_index.insert_pc(key, shared_entry);
                } else {
                    self.core
                        .cross_vcpu_index
                        .insert_hash(semantic_hash, shared_entry);
                }
                reserved_input_bytes = 0;
                reserved_slot = false;
                let ms = t0.elapsed().as_secs_f64() * 1000.0;
                let super_semantic_dedup = member_key != wasm_hash;
                self.core
                    .dual_speed_metrics
                    .tier3_cwasm_hits
                    .fetch_add(1, Ordering::Relaxed);
                GLOBAL_DUAL_SPEED_TELEMETRY
                    .tier3_cwasm_hits
                    .fetch_add(1, Ordering::Relaxed);
                if super_semantic_dedup {
                    GLOBAL_DUAL_SPEED_TELEMETRY
                        .semantic_dedup_hits
                        .fetch_add(1, Ordering::Relaxed);
                }
                self.record_installed_slot(
                    task_jit,
                    slot,
                    member_key,
                    semantic_hash,
                    JitTier::Tier1,
                    JitSlotTarget::Super(pack, member_key),
                    wasm_bytes.len(),
                    0,
                    ms,
                    CompileSource::DiskHit {
                        semantic_dedup: super_semantic_dedup,
                    },
                );
                return Ok(());
            }

            let compile_t0 = Instant::now();
            let ResolvedJitModule {
                wasm_hash,
                semantic_hash,
                origin_raw_hash,
                module,
                import_layout,
                charge_native_bytes,
                source,
                tier1_wasm,
            } = with_scoped_dual_speed_mode(self.core.dual_speed_enabled, || {
                resolve_or_compile_jit_module_shared(
                    &self.core.cross_vcpu_index,
                    self.core.vcpu_id,
                    engine,
                    wasm_hash,
                    canonical_hash,
                    wasm_bytes,
                )
            })?;
            let compile_us = compile_t0.elapsed().as_micros() as u64;

            let tier = match source {
                CompileSource::MemoryHit { tier, .. } => tier,
                CompileSource::DiskHit { .. } | CompileSource::Tier1Fallback => JitTier::Tier1,
                CompileSource::Tier0Compiled => JitTier::Tier0,
            };
            let is_rehit_tier0 = matches!(
                source,
                CompileSource::MemoryHit {
                    tier: JitTier::Tier0,
                    ..
                }
            );
            match source {
                CompileSource::Tier0Compiled => {
                    self.core
                        .dual_speed_metrics
                        .tier0_fast_compiles
                        .fetch_add(1, Ordering::Relaxed);
                    self.core
                        .dual_speed_metrics
                        .tier0_total_compile_us
                        .fetch_add(compile_us, Ordering::Relaxed);
                }
                CompileSource::Tier1Fallback => {
                    self.core
                        .dual_speed_metrics
                        .single_speed_compiles
                        .fetch_add(1, Ordering::Relaxed);
                    self.core
                        .dual_speed_metrics
                        .single_speed_total_compile_us
                        .fetch_add(compile_us, Ordering::Relaxed);
                    // Feed single-speed optimized blocks into SuperJitBuilder so persistent
                    // `.super.cwasm` packs still coalesce even when `DUAL_SPEED_JIT=0`.
                    if let Some(builder) = super_jit_builder_for(engine, guest_va.is_some()) {
                        let norm_bytes = tier1_wasm.as_deref().unwrap_or(wasm_bytes);
                        builder.record_fragment_or_block(wasm_hash, norm_bytes);
                    }
                }
                CompileSource::DiskHit { .. } => {
                    self.core
                        .dual_speed_metrics
                        .tier3_cwasm_hits
                        .fetch_add(1, Ordering::Relaxed);
                }
                CompileSource::MemoryHit { .. } => {}
            }

            if let Some(key) = pc_key {
                self.core.cross_vcpu_index.insert_pc(
                    key,
                    CrossVcpuCompiledSlot {
                        wasm_hash: origin_raw_hash,
                        semantic_hash,
                        target: CrossVcpuTarget::Single(module.clone(), import_layout),
                        tier,
                        native_bytes: charge_native_bytes,
                        compiled_by_vcpu: self.core.vcpu_id,
                        code_epoch: key.code_epoch,
                    },
                );
            }

            {
                let mut budget = lock_or_recover(&self.core.budget);
                if (charge_native_bytes > 0
                    && charge_native_bytes
                        > MAX_JIT_NATIVE_BYTES.saturating_sub(budget.native_bytes))
                    || !budget.take_instance()
                {
                    return Err(format_err!("guest JIT budget exhausted"));
                }
                budget.native_bytes += charge_native_bytes;
                reserved_native_bytes = charge_native_bytes;
                reserved_instance = true;
            }
            let func = instantiate_jit_module_async(
                &mut store,
                memory,
                guest_va,
                table,
                &module,
                import_layout,
            )
            .await?;

            // SMC safety: clear any previous super-module witness bound to `slot`.
            self.clear_super_slot(&mut store, task_jit, slot);
            if !task_jit.saved_originals.contains_key(&slot)
                && let Some(orig) = table.get(&mut store, idx)
            {
                task_jit.saved_originals.insert(slot, orig);
            }
            table.set(&mut store, idx, Ref::Func(Some(func)))?;

            task_jit.live_instances += 1;
            reserved_instance = false;
            reserved_native_bytes = 0;
            reserved_input_bytes = 0;
            reserved_slot = false;

            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            self.record_installed_slot(
                task_jit,
                slot,
                wasm_hash,
                semantic_hash,
                tier,
                JitSlotTarget::Single(module, import_layout),
                wasm_bytes.len(),
                charge_native_bytes,
                ms,
                source,
            );

            if tier == JitTier::Tier0 {
                let t1_bytes = tier1_wasm.as_deref().unwrap_or(wasm_bytes);
                self.core.maybe_promote_tier0_block(
                    wasm_hash,
                    semantic_hash,
                    t1_bytes,
                    engine,
                    guest_va.is_some(),
                    slot,
                    is_rehit_tier0,
                );
            }
            Ok(())
        }
        .await;

        match res {
            Ok(()) => {
                maybe_dump_hot_wasm(slot, wasm_bytes, t0);
                0
            }
            Err(_) => {
                if reserved_slot
                    || reserved_input_bytes > 0
                    || reserved_native_bytes > 0
                    || reserved_instance
                {
                    let mut budget = lock_or_recover(&self.core.budget);
                    if reserved_slot {
                        budget.live_slots = budget.live_slots.saturating_sub(1);
                    }
                    budget.release_input_bytes(reserved_input_bytes);
                    budget.release_native_bytes(reserved_native_bytes);
                    if reserved_instance {
                        budget.release_instances(1);
                    }
                }
                lock_or_recover(&self.core.inner).stats.failed += 1;
                -1
            }
        }
    }

    /// Install a Wave-18 Whole-ELF AOT live dispatch trampoline directly into `slot`,
    /// bypassing dynamic `kwemu` Wasm compilation and consuming zero `JitBudget` core instances.
    pub(crate) fn install_wave18_slot<T: 'static>(
        &self,
        mut store: impl AsContextMut<Data = T>,
        task_jit: &mut TaskJitState,
        slot: u32,
        binding: Arc<Wave18AotSlot>,
    ) -> Result<()> {
        if !self.core.enabled {
            return Err(format_err!("guest JIT disabled"));
        }
        let table = task_jit
            .table
            .ok_or_else(|| format_err!("kernel exports no __indirect_function_table"))?;
        let idx = u64::from(slot);
        if idx >= table.size(&store) {
            return Err(format_err!("bad jit table slot {slot}"));
        }
        {
            let mut budget = lock_or_recover(&self.core.budget);
            if budget.live_slots >= MAX_LIVE_JIT_SLOTS {
                return Err(format_err!("live JIT slot cap reached"));
            }
            budget.live_slots += 1;
        }
        let func = wrap_wave18_slot_func(&mut store, &binding);
        self.clear_super_slot(&mut store, task_jit, slot);
        if !task_jit.saved_originals.contains_key(&slot)
            && let Some(orig) = table.get(&mut store, idx)
        {
            task_jit.saved_originals.insert(slot, orig);
        }
        if let Err(err) = table.set(&mut store, idx, Ref::Func(Some(func))) {
            let mut budget = lock_or_recover(&self.core.budget);
            budget.live_slots = budget.live_slots.saturating_sub(1);
            return Err(err);
        }
        self.record_installed_slot(
            task_jit,
            slot,
            [0u8; 32],
            [0u8; 32],
            JitTier::Tier1,
            JitSlotTarget::Wave18Aot(binding),
            0,
            0,
            0.0,
            CompileSource::MemoryHit {
                tier: JitTier::Tier1,
                semantic_dedup: false,
            },
        );
        Ok(())
    }

    /// Atomically invalidate and clear all Wave-18 AOT slots matching `build_id` (and
    /// overlapping `[va_start, va_start + len)` when `len > 0`) on this vCPU, bumping
    /// the sync generation so all task `Store`s restore their fallback stubs.
    pub(crate) fn invalidate_wave18_slots(
        &self,
        build_id: Option<&str>,
        va_start: u64,
        len: u64,
    ) -> usize {
        if !self.core.enabled {
            return 0;
        }
        let req_end = va_start.saturating_add(len);
        let mut cleared_slots = 0usize;
        let mut released: Vec<(usize, usize)> = Vec::new();
        {
            let mut inner = lock_or_recover(&self.core.inner);
            let slots_to_clear: Vec<u32> = inner
                .slots
                .iter()
                .filter_map(|(&slot, entry)| {
                    let Some(JitSlotTarget::Wave18Aot(ref binding)) = entry.target else {
                        return None;
                    };
                    if let Some(bid) = build_id
                        && binding.build_id != bid
                    {
                        return None;
                    }
                    if len > 0 && !(binding.entry_pc >= va_start && binding.entry_pc < req_end) {
                        return None;
                    }
                    binding.invalidate();
                    Some(slot)
                })
                .collect();
            for slot in slots_to_clear {
                if let Some(entry) = inner.slots.get_mut(&slot)
                    && entry.target.is_some()
                {
                    let (_prev_ep, next_ep) = self.core.tracker.clear_slot(slot);
                    let input_bytes = std::mem::take(&mut entry.input_bytes);
                    let native_bytes = std::mem::take(&mut entry.charged_native_bytes);
                    entry.target = None;
                    entry.epoch = next_ep;
                    inner.live_slots = inner.live_slots.saturating_sub(1);
                    inner.stats.freed += 1;
                    inner.stats.live = inner.live_slots as u64;
                    released.push((input_bytes, native_bytes));
                    cleared_slots += 1;
                }
            }
        }
        if !released.is_empty() {
            let mut budget = lock_or_recover(&self.core.budget);
            for (in_b, nat_b) in released {
                budget.release_slot(in_b, nat_b);
            }
        }
        cleared_slots
    }

    /// Free `slot`, clearing any Super-Module SMC witness global, restoring the saved fallback
    /// table entry, and broadcasting the generation bump.
    pub(crate) fn free<T: 'static>(
        &self,
        mut store: impl AsContextMut<Data = T>,
        task_jit: &mut TaskJitState,
        slot: u32,
    ) {
        if !self.core.enabled {
            return;
        }
        self.clear_super_slot(&mut store, task_jit, slot);
        if let Some(table) = task_jit.table
            && let Some(orig) = task_jit.saved_originals.remove(&slot)
        {
            let _ = table.set(&mut store, u64::from(slot), orig);
        }
        let freed = {
            let mut inner = lock_or_recover(&self.core.inner);
            if let Some(entry) = inner.slots.get_mut(&slot)
                && entry.target.is_some()
            {
                if let Some(JitSlotTarget::Wave18Aot(ref binding)) = entry.target {
                    binding.invalidate();
                }
                let (prev_ep, next_ep) = self.core.tracker.clear_slot(slot);
                let input_bytes = std::mem::take(&mut entry.input_bytes);
                let native_bytes = std::mem::take(&mut entry.charged_native_bytes);
                let prev_wh = entry.wasm_hash;
                let prev_sh = entry.semantic_hash;
                entry.target = None;
                entry.epoch = next_ep;
                inner.live_slots = inner.live_slots.saturating_sub(1);
                inner.stats.freed += 1;
                inner.stats.live = inner.live_slots as u64;
                task_jit.cursor.record_local_clear(slot, prev_ep, next_ep);
                Some((input_bytes, native_bytes, prev_wh, prev_sh))
            } else {
                None
            }
        };
        if let Some((input_bytes, native_bytes, prev_wh, prev_sh)) = freed {
            lock_or_recover(&self.core.budget).release_slot(input_bytes, native_bytes);
            if let Some(dispatcher) = tier1_dispatcher_if_init() {
                dispatcher.cancel_slot(&self.core, slot, prev_sh);
            }
            if prev_wh != [0u8; 32] {
                discard_unbuilt_block_in_active_builders(&prev_wh);
            }
        }
    }
}

/// Merge per-vCPU JIT statistics into a single VM-wide [`JitStatsSnapshot`].
///
/// Per-vCPU counters are summed; process-wide observability counters (`tier1_queue_depth`,
/// `tier1_dropped`, `tier1_deduped`, `negative_cache_hits`) use `.max(...)` so multi-vCPU
/// snapshots do not over-count shared global state.
pub(crate) fn merge_jit_snapshots(
    iter: impl IntoIterator<Item = JitStatsSnapshot>,
) -> JitStatsSnapshot {
    iter.into_iter()
        .fold(JitStatsSnapshot::default(), |mut acc, cpu| {
            acc.enabled |= cpu.enabled;
            acc.compiled += cpu.compiled;
            acc.live += cpu.live;
            acc.max_live += cpu.max_live;
            acc.freed += cpu.freed;
            acc.failed += cpu.failed;
            acc.compile_ms += cpu.compile_ms;
            acc.tier0_compiled += cpu.tier0_compiled;
            acc.tier1_upgraded += cpu.tier1_upgraded;
            acc.cache_hits += cpu.cache_hits;
            acc.disk_cache_hits += cpu.disk_cache_hits;
            acc.tier1_queue_depth = acc.tier1_queue_depth.max(cpu.tier1_queue_depth);
            acc.tier1_dropped = acc.tier1_dropped.max(cpu.tier1_dropped);
            acc.tier1_deduped = acc.tier1_deduped.max(cpu.tier1_deduped);
            acc.negative_cache_hits = acc.negative_cache_hits.max(cpu.negative_cache_hits);
            acc.semantic_dedup_hits += cpu.semantic_dedup_hits;
            acc.shared_cache_hits += cpu.shared_cache_hits;
            acc
        })
}

#[cfg(test)]
pub(crate) fn validate_jit_wasm(wasm_bytes: &[u8]) -> Result<()> {
    let _ = validate_and_normalize_jit_wasm(wasm_bytes)?;
    Ok(())
}

/// Reject Wasm operators forbidden in untrusted guest-generated JIT micro-modules.
pub(crate) fn check_forbidden_jit_op(op: &wasmparser::Operator<'_>) -> Result<()> {
    use wasmparser::Operator;
    match op {
        Operator::MemoryGrow { .. } => Err(format_err!("JIT module forbids memory.grow")),
        Operator::TableGrow { .. } => Err(format_err!("JIT module forbids table.grow")),
        Operator::TableSet { .. }
        | Operator::TableCopy { .. }
        | Operator::TableInit { .. }
        | Operator::TableFill { .. } => Err(format_err!("JIT module forbids table mutation ops")),
        Operator::MemoryAtomicWait32 { .. } | Operator::MemoryAtomicWait64 { .. } => {
            Err(format_err!("JIT module forbids memory.atomic.wait"))
        }
        _ => Ok(()),
    }
}

/// Locate the 1-byte limits-flags offset for an `("env", "guest_va")` memory import inside
/// an already-validated Wasm import section payload using `wasmparser::BinaryReader`.
fn find_guest_va_limits_flags_offset(
    wasm: &[u8],
    section_range: std::ops::Range<usize>,
) -> Option<usize> {
    fn skip_limits(r: &mut wasmparser::BinaryReader<'_>) -> Option<()> {
        let flags = r.read_u8().ok()?;
        let _min = r.read_var_u64().ok()?;
        if (flags & 0x01) != 0 {
            let _max = r.read_var_u64().ok()?;
        }
        if (flags & 0x08) != 0 {
            let _page_size_log2 = r.read_var_u32().ok()?;
        }
        Some(())
    }

    let end = section_range.end.min(wasm.len());
    let mut r = wasmparser::BinaryReader::new(
        wasm.get(section_range.start..end)?,
        section_range.start as u64,
    );
    let count = r.read_var_u32().ok()?;
    for _ in 0..count {
        let mod_name = r.read_string().ok()?;
        let fld_name = r.read_string().ok()?;
        match r.read_u8().ok()? {
            0x00 => {
                let _ = r.read_var_u32().ok()?;
            }
            0x01 => {
                let _ = r.read_u8().ok()?;
                skip_limits(&mut r)?;
            }
            0x02 => {
                let flags_pos = usize::try_from(r.original_position()).ok()?;
                if mod_name == "env" && fld_name == "guest_va" {
                    return Some(flags_pos);
                }
                skip_limits(&mut r)?;
            }
            0x03 => {
                let _ = r.read_bytes(2).ok()?;
            }
            _ => return None,
        }
    }
    None
}

fn validate_and_normalize_jit_wasm(wasm_bytes: &[u8]) -> Result<Cow<'_, [u8]>> {
    use wasmparser::{Parser, Payload, TypeRef};

    if wasm_bytes.is_empty() || wasm_bytes.len() > MAX_JIT_MODULE_BYTES {
        return Err(format_err!(
            "JIT module size {} exceeds limit {}",
            wasm_bytes.len(),
            MAX_JIT_MODULE_BYTES
        ));
    }

    let mut defined_functions: u32 = 0;
    let mut guest_va_flags_to_share: Option<usize> = None;
    for payload in Parser::new(0).parse_all(wasm_bytes) {
        match payload? {
            Payload::ImportSection(reader) => {
                let section_range = reader.range();
                for imp in reader.into_imports() {
                    let imp = imp?;
                    match (imp.module, imp.name, imp.ty) {
                        ("env", "memory", TypeRef::Memory(_)) => {}
                        ("env", "table", TypeRef::Table(_)) => {}
                        ("env", "guest_va", TypeRef::Memory(mty)) => {
                            if mty.memory64
                                || mty.initial != 65_536
                                || mty.maximum != Some(65_536)
                            {
                                return Err(format_err!(
                                    "JIT module env.guest_va must be fixed 4 GiB memory32"
                                ));
                            }
                            if !mty.shared {
                                let start = usize::try_from(section_range.start)
                                    .map_err(|_| format_err!("import section start overflow"))?;
                                let end = usize::try_from(section_range.end)
                                    .map_err(|_| format_err!("import section end overflow"))?;
                                let pos = find_guest_va_limits_flags_offset(wasm_bytes, start..end)
                                    .filter(|&i| wasm_bytes.get(i) == Some(&0x01))
                                    .ok_or_else(|| {
                                        format_err!("cannot normalize env.guest_va limits flags")
                                    })?;
                                guest_va_flags_to_share = Some(pos);
                            }
                        }
                        (m, n, _) => {
                            return Err(format_err!("unexpected jit import {m}.{n}"));
                        }
                    }
                }
            }
            Payload::MemorySection(_) => {
                return Err(format_err!("JIT module must not define local memories"));
            }
            Payload::TableSection(_) => {
                return Err(format_err!("JIT module must not define local tables"));
            }
            Payload::ElementSection(_) => {
                return Err(format_err!("JIT module must not define element segments"));
            }
            Payload::DataCountSection { .. } => {
                return Err(format_err!(
                    "JIT module must not define a data count section"
                ));
            }
            Payload::DataSection(_) => {
                return Err(format_err!("JIT module must not define data segments"));
            }
            Payload::StartSection { .. } => {
                return Err(format_err!("JIT module must not define a start section"));
            }
            Payload::FunctionSection(reader) if reader.count() > MAX_JIT_FUNCTIONS => {
                return Err(format_err!(
                    "JIT module defines {} functions (max {MAX_JIT_FUNCTIONS})",
                    reader.count()
                ));
            }
            Payload::CodeSectionStart { count, .. } if count > MAX_JIT_FUNCTIONS => {
                return Err(format_err!(
                    "JIT module code section has {count} functions (max {MAX_JIT_FUNCTIONS})"
                ));
            }
            Payload::CodeSectionEntry(body) => {
                defined_functions = defined_functions.saturating_add(1);
                if defined_functions > MAX_JIT_FUNCTIONS {
                    return Err(format_err!(
                        "JIT module exceeds {MAX_JIT_FUNCTIONS} defined functions"
                    ));
                }
                let mut ops = body.get_operators_reader()?;
                while !ops.eof() {
                    check_forbidden_jit_op(&ops.read()?)?;
                }
            }
            _ => {}
        }
    }
    if let Some(pos) = guest_va_flags_to_share {
        let mut owned = wasm_bytes.to_vec();
        // Flip memory limits flag `0x01` (has_max) -> `0x03` (has_max | shared) so `kwemu`'s
        // 4 GiB `env.guest_va` import binds cleanly to our per-vCPU `SharedMemory` aperture.
        owned[pos] = 0x03;
        Ok(Cow::Owned(owned))
    } else {
        Ok(Cow::Borrowed(wasm_bytes))
    }
}

fn inspect_jit_import_layout(module: &Module) -> Result<JitImportLayout> {
    let mut kinds: [Option<JitImportKind>; 3] = [None, None, None];
    let mut len: usize = 0;
    for imp in module.imports() {
        let kind = match (imp.module(), imp.name()) {
            ("env", "memory") => JitImportKind::Memory,
            ("env", "guest_va") => JitImportKind::GuestVa,
            ("env", "table") => JitImportKind::Table,
            (m, n) => return Err(format_err!("unexpected jit import {m}.{n}")),
        };
        if len >= 3 || kinds[..len].contains(&Some(kind)) {
            return Err(format_err!(
                "unexpected duplicate or extra jit import {}.{}",
                imp.module(),
                imp.name()
            ));
        }
        kinds[len] = Some(kind);
        len += 1;
    }
    Ok(JitImportLayout {
        kinds,
        len: len as u8,
    })
}

fn build_jit_import_externs(
    memory: &SharedMemory,
    guest_va: Option<&SharedMemory>,
    table: Table,
    layout: JitImportLayout,
) -> Result<([Option<Extern>; 3], usize)> {
    let mut out: [Option<Extern>; 3] = [None, None, None];
    for (idx, kind) in layout.as_slice().iter().enumerate() {
        let ext = match kind {
            Some(JitImportKind::Memory) => Extern::SharedMemory(memory.clone()),
            Some(JitImportKind::GuestVa) => {
                let gva = guest_va.ok_or_else(|| {
                    format_err!(
                        "JIT module imports env.guest_va but hardware MMU aperture is inactive"
                    )
                })?;
                Extern::SharedMemory(gva.clone())
            }
            Some(JitImportKind::Table) => Extern::Table(table),
            None => unreachable!(),
        };
        out[idx] = Some(ext);
    }
    Ok((out, layout.len as usize))
}

async fn instantiate_jit_module_async<T: Send + 'static>(
    mut store: impl AsContextMut<Data = T> + Send,
    memory: &SharedMemory,
    guest_va: Option<&SharedMemory>,
    table: Table,
    module: &Module,
    layout: JitImportLayout,
) -> Result<wasmtime::Func> {
    let ([e0, e1, e2], count) = build_jit_import_externs(memory, guest_va, table, layout)?;
    let inst = match (count, e0, e1, e2) {
        (0, _, _, _) => Instance::new_async(&mut store, module, &[]).await?,
        (1, Some(a), _, _) => Instance::new_async(&mut store, module, &[a]).await?,
        (2, Some(a), Some(b), _) => Instance::new_async(&mut store, module, &[a, b]).await?,
        (3, Some(a), Some(b), Some(c)) => {
            Instance::new_async(&mut store, module, &[a, b, c]).await?
        }
        _ => unreachable!("build_jit_import_externs populates `count` externs"),
    };
    inst.get_func(&mut store, "f")
        .ok_or_else(|| format_err!("jit module exports no function 'f'"))
}


#[cfg(test)]
mod tests;
