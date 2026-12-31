// SPDX-License-Identifier: MIT
// Copyright (C) 2026 nanocell-labs
//! Phase 2 direct `KWIR` v1/v2 -> Cranelift native JIT integration (`kwemu-clif`)
//! for `nanocell-os`'s multi-`Store` cooperative fiber runtime.
//!
//! Bypasses Wasm bytecode emission, `wasmparser::Validator`, Wasmtime `Module::new`,
//! `.cwasm` ELF packaging, and per-task `Instance::new`:
//! - Detects `"KWIR"` magic (`kwemu_clif::KWIR_MAGIC`) on `kw_host_jit_compile`.
//! - Compiles directly via `kwemu_clif::NativeJitCompiler` (`CallConv::Tail`) into an
//!   executable native arena and installs a zero-`Instance` host `Func::wrap` trampoline
//!   into `__indirect_function_table[slot]`.
//! - Supports BOTH Hardware MMU (`CAP_HW_MMU=1`, `guest_va` + `hw_perm`) AND Software
//!   D-TLB (`CAP_HW_MMU=0`, `mem0` + `tlb_r`/`tlb_w` registered via `kw_host_jit_mmu` op 14),
//!   so `CAP_IR_WIRE` runs out-of-the-box on macOS 16 KiB, Windows, and Linux 4 KiB hosts.
//! - Maintains a lock-free per-vCPU `AtomicNativeSlot` dispatch table + `AtomicKwirChainMeta`
//!   so `enter()` and Native-to-Native `xfer` chaining / `TailLink` patching run with zero
//!   mutex acquisitions on the hot path and zero Wasm round-trips across closed regions.
//! - Reclaims compiled arena blocks safely via refcounted `NativeJitCompiler::free_block`
//!   across `kwir_cache`, active `native_slots`, `KwirSlot`, and every synced task `Store`'s
//!   `Func::wrap` closure (`Arc<KwirBlockLease>`) for 100% zero-UAF lifetime management.

use std::cell::{RefCell, UnsafeCell};
use std::collections::VecDeque;
use std::mem::MaybeUninit;
use std::ptr;
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU8, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock, mpsc};
use std::time::Instant;

use kwemu_clif::{
    CompiledNativeBlock, FLAG_PARTIAL_HANDBACK, KWIR_HEADER_SIZE, KWIR_MAGIC, KWIR_V2_HEADER_SIZE,
    KWIR_V2_MEMBER_SIZE, KWIR_VERSION, KWIR_VERSION_V2, NATIVE_XFER_LEN, NATIVE_XFER_WAYS,
    NativeBlockFn, NativeCtx, NativeJitCompiler, NativeJitTuning, RelocatableKwirArtifact,
    SpeedRecompiler, TailEntryTrampoline, TailLink, native_xfer_set_idx,
};
use rustc_hash::{FxHashMap, FxHashSet};
use wasmtime::{AsContextMut, Func, SharedMemory};

use super::kwir_disk_cache::{
    KWBIN_FLAG_TIER1, canonical_kwir_disk_key, enqueue_async_kwbin_persist_artifact,
    enqueue_async_kwbin_persist_artifact_deferred, is_kwir_disk_cache_enabled,
    kwir_disk_cache_may_have_entries, try_load_kwbin_artifact, wire_stream_disk_cache_eligible,
};
use crate::wasm_os::sync_util::{lock_or_recover, set_utility_qos_self};

/// Maximum unique keys tracked in each KWIR attribution site map so long
/// benchmark runs keep bounded memory overhead.
const MAX_KWIR_STATS_MAP_KEYS: usize = 16_384;

/// Maximum unique PCs tracked in the per-PC native execution time map when
/// `--stats` is enabled.
const MAX_KWIR_TIME_SITE_KEYS: usize = 65_536;

/// Hot-path gate for KWIR attribution stats.
///
/// When `false` (default unless `--stats` or `NANOCELL_OS_KWIR_STATS=1|true|on`),
/// the hot `enter()` / chaining / compile paths execute only a single relaxed
/// load and perform zero counter updates, zero timer calls, zero mutex locks,
/// zero map lookups, and zero extra guest memory reads.
static KWIR_STATS_ENABLED: AtomicBool = AtomicBool::new(false);
static KWIR_STATS_ENV_INIT: OnceLock<()> = OnceLock::new();
static KWIR_STATS_EPOCH: OnceLock<Instant> = OnceLock::new();
static KWIR_STATS_RESET_NS: AtomicU64 = AtomicU64::new(0);

#[inline]
fn stats_now_ns() -> u64 {
    let epoch = KWIR_STATS_EPOCH.get_or_init(Instant::now);
    epoch.elapsed().as_nanos().min(u64::MAX as u128) as u64
}

#[inline]
fn init_kwir_stats_from_env_once() {
    KWIR_STATS_ENV_INIT.get_or_init(|| {
        if let Ok(raw) = std::env::var("NANOCELL_OS_KWIR_STATS") {
            let s = raw.trim();
            if s == "1" || s.eq_ignore_ascii_case("true") || s.eq_ignore_ascii_case("on") {
                KWIR_STATS_RESET_NS.store(stats_now_ns(), Ordering::Relaxed);
                KWIR_STATS_ENABLED.store(true, Ordering::Relaxed);
            }
        }
    });
}

#[inline(always)]
fn kwir_stats_enabled() -> bool {
    KWIR_STATS_ENABLED.load(Ordering::Relaxed)
}

/// Enable process-wide KWIR attribution statistics (e.g. via CLI `--stats`).
pub fn enable_kwir_stats() {
    init_kwir_stats_from_env_once();
    let prev = KWIR_STATS_ENABLED.swap(true, Ordering::Relaxed);
    if !prev {
        KWIR_STATS_RESET_NS.store(stats_now_ns(), Ordering::Relaxed);
    }
}

/// Returns `true` when KWIR attribution statistics are enabled (via `--stats`
/// or `NANOCELL_OS_KWIR_STATS=1|true|on`).
pub fn is_kwir_stats_enabled() -> bool {
    init_kwir_stats_from_env_once();
    KWIR_STATS_ENABLED.load(Ordering::Relaxed)
}

struct KwirAtomicCounters {
    enter_calls: AtomicU64,
    native_hops: AtomicU64,
    host_chain_hops: AtomicU64,
    syscall_exits: AtomicU64,
    compile_total: AtomicU64,
    compile_cache_hits: AtomicU64,
    compile_disk_hits: AtomicU64,
    tier1_promotions: AtomicU64,

    // Raw return code counts from `tail_entry` (before v1 `>= 128` -> 65 normalization).
    exit_code64: AtomicU64,
    exit_code65: AtomicU64,
    exit_code_ge128: AtomicU64,

    // `stop66` (`CODE_DONE_STOP = 66`) exact breakdown.
    stop66_irq_pending: AtomicU64,
    stop66_budget_low: AtomicU64,
    stop66_non_ro_stale: AtomicU64,
    stop66_other: AtomicU64,

    // `handback` (`code < 64`, with separate `code == 0` sub-counters).
    handback_total: AtomicU64,
    handback_partial: AtomicU64,
    handback_mem_miss: AtomicU64,
    handback_host_non_ro_setup_fail: AtomicU64,
    handback_host_cur_entry_oob: AtomicU64,
    handback_host_chain_setup_fail: AtomicU64,
    handback_other: AtomicU64,
    handback_code0_total: AtomicU64,
    handback_code0_partial: AtomicU64,
    handback_code0_mem_miss: AtomicU64,
    handback_code0_other: AtomicU64,

    // `xfer` / chain break-out reasons.
    xfer_miss_not_compiled: AtomicU64,
    xfer_hit_not_kwir: AtomicU64,
    xfer_hit_mem_or_non_ro_blocked: AtomicU64,
    grow_break: AtomicU64,
    irq_break: AtomicU64,
    budget_break: AtomicU64,
    no_chain_exit_64_65: AtomicU64,

    // `TailLink` / `native_xfer` patch vs skip counters.
    taillink_patched: AtomicU64,
    taillink_already_filled_pic_miss: AtomicU64,
    native_xfer_patched: AtomicU64,
    native_xfer_collision_skip: AtomicU64,
    target_is_v1_skip: AtomicU64,
    target_not_ro_sealed_skip: AtomicU64,
    source_open_slot_skip: AtomicU64,

    // Process phase timing breakdown & total guest instructions (updated ONLY when `--stats` is ON).
    native_jit_ns: AtomicU64,
    host_loop_ns: AtomicU64,
    compile_ns: AtomicU64,
    syscall_fast_ns: AtomicU64,
    total_guest_insns: AtomicU64,
}

impl KwirAtomicCounters {
    const fn new() -> Self {
        Self {
            enter_calls: AtomicU64::new(0),
            native_hops: AtomicU64::new(0),
            host_chain_hops: AtomicU64::new(0),
            syscall_exits: AtomicU64::new(0),
            compile_total: AtomicU64::new(0),
            compile_cache_hits: AtomicU64::new(0),
            compile_disk_hits: AtomicU64::new(0),
            tier1_promotions: AtomicU64::new(0),
            exit_code64: AtomicU64::new(0),
            exit_code65: AtomicU64::new(0),
            exit_code_ge128: AtomicU64::new(0),
            stop66_irq_pending: AtomicU64::new(0),
            stop66_budget_low: AtomicU64::new(0),
            stop66_non_ro_stale: AtomicU64::new(0),
            stop66_other: AtomicU64::new(0),
            handback_total: AtomicU64::new(0),
            handback_partial: AtomicU64::new(0),
            handback_mem_miss: AtomicU64::new(0),
            handback_host_non_ro_setup_fail: AtomicU64::new(0),
            handback_host_cur_entry_oob: AtomicU64::new(0),
            handback_host_chain_setup_fail: AtomicU64::new(0),
            handback_other: AtomicU64::new(0),
            handback_code0_total: AtomicU64::new(0),
            handback_code0_partial: AtomicU64::new(0),
            handback_code0_mem_miss: AtomicU64::new(0),
            handback_code0_other: AtomicU64::new(0),
            xfer_miss_not_compiled: AtomicU64::new(0),
            xfer_hit_not_kwir: AtomicU64::new(0),
            xfer_hit_mem_or_non_ro_blocked: AtomicU64::new(0),
            grow_break: AtomicU64::new(0),
            irq_break: AtomicU64::new(0),
            budget_break: AtomicU64::new(0),
            no_chain_exit_64_65: AtomicU64::new(0),
            taillink_patched: AtomicU64::new(0),
            taillink_already_filled_pic_miss: AtomicU64::new(0),
            native_xfer_patched: AtomicU64::new(0),
            native_xfer_collision_skip: AtomicU64::new(0),
            target_is_v1_skip: AtomicU64::new(0),
            target_not_ro_sealed_skip: AtomicU64::new(0),
            source_open_slot_skip: AtomicU64::new(0),
            native_jit_ns: AtomicU64::new(0),
            host_loop_ns: AtomicU64::new(0),
            compile_ns: AtomicU64::new(0),
            syscall_fast_ns: AtomicU64::new(0),
            total_guest_insns: AtomicU64::new(0),
        }
    }

    fn reset(&self) {
        self.enter_calls.store(0, Ordering::Relaxed);
        self.native_hops.store(0, Ordering::Relaxed);
        self.host_chain_hops.store(0, Ordering::Relaxed);
        self.syscall_exits.store(0, Ordering::Relaxed);
        self.compile_total.store(0, Ordering::Relaxed);
        self.compile_cache_hits.store(0, Ordering::Relaxed);
        self.compile_disk_hits.store(0, Ordering::Relaxed);
        self.tier1_promotions.store(0, Ordering::Relaxed);
        self.exit_code64.store(0, Ordering::Relaxed);
        self.exit_code65.store(0, Ordering::Relaxed);
        self.exit_code_ge128.store(0, Ordering::Relaxed);
        self.stop66_irq_pending.store(0, Ordering::Relaxed);
        self.stop66_budget_low.store(0, Ordering::Relaxed);
        self.stop66_non_ro_stale.store(0, Ordering::Relaxed);
        self.stop66_other.store(0, Ordering::Relaxed);
        self.handback_total.store(0, Ordering::Relaxed);
        self.handback_partial.store(0, Ordering::Relaxed);
        self.handback_mem_miss.store(0, Ordering::Relaxed);
        self.handback_host_non_ro_setup_fail
            .store(0, Ordering::Relaxed);
        self.handback_host_cur_entry_oob.store(0, Ordering::Relaxed);
        self.handback_host_chain_setup_fail
            .store(0, Ordering::Relaxed);
        self.handback_other.store(0, Ordering::Relaxed);
        self.handback_code0_total.store(0, Ordering::Relaxed);
        self.handback_code0_partial.store(0, Ordering::Relaxed);
        self.handback_code0_mem_miss.store(0, Ordering::Relaxed);
        self.handback_code0_other.store(0, Ordering::Relaxed);
        self.xfer_miss_not_compiled.store(0, Ordering::Relaxed);
        self.xfer_hit_not_kwir.store(0, Ordering::Relaxed);
        self.xfer_hit_mem_or_non_ro_blocked.store(0, Ordering::Relaxed);
        self.grow_break.store(0, Ordering::Relaxed);
        self.irq_break.store(0, Ordering::Relaxed);
        self.budget_break.store(0, Ordering::Relaxed);
        self.no_chain_exit_64_65.store(0, Ordering::Relaxed);
        self.taillink_patched.store(0, Ordering::Relaxed);
        self.taillink_already_filled_pic_miss.store(0, Ordering::Relaxed);
        self.native_xfer_patched.store(0, Ordering::Relaxed);
        self.native_xfer_collision_skip.store(0, Ordering::Relaxed);
        self.target_is_v1_skip.store(0, Ordering::Relaxed);
        self.target_not_ro_sealed_skip.store(0, Ordering::Relaxed);
        self.source_open_slot_skip.store(0, Ordering::Relaxed);
        self.native_jit_ns.store(0, Ordering::Relaxed);
        self.host_loop_ns.store(0, Ordering::Relaxed);
        self.compile_ns.store(0, Ordering::Relaxed);
        self.syscall_fast_ns.store(0, Ordering::Relaxed);
        self.total_guest_insns.store(0, Ordering::Relaxed);
    }
}

static KWIR_COUNTERS: KwirAtomicCounters = KwirAtomicCounters::new();

#[derive(Debug, Clone, Copy, Default)]
struct MemberWireStatsMeta {
    start_pc: u64,
    n_insn: u16,
    partial_handback: bool,
    handback_op: u8,
    handback_h: u8,
}

#[derive(Debug, Clone)]
struct BlockWireStatsMeta {
    is_region: bool,
    members: Box<[MemberWireStatsMeta]>,
}

type TimeSiteKey = (u64, u32, bool, bool, u16);

#[derive(Clone, Copy)]
struct Hop0TimeSample {
    pc: u64,
    slot: u32,
    fn_addr: usize,
    entry_m: u32,
    is_region: bool,
    ro_sealed: bool,
    n_insn: u16,
    needs_meta_n_insn: bool,
    total_ns: u64,
    insns_or_delta: i64,
}

#[derive(Default)]
struct KwirStatsMaps {
    /// Keyed by `(pc, slot, is_region, ro_sealed)` -> `(count, sample_jl_left)`.
    stop66_sites: FxHashMap<(u64, u32, bool, bool), (u64, i64)>,
    /// Keyed by `(pc, slot, handback_op, handback_h, a64_insn)` -> `count`.
    handback_sites: FxHashMap<(u64, u32, u16, u8, Option<u32>), u64>,
    /// Keyed by `(target_pc, reason_tag)` -> `count`.
    taillink_miss_targets: FxHashMap<(u64, &'static str), u64>,
    /// Keyed by `(entry_pc, slot, is_region, ro_sealed, n_insn)` -> `(calls, total_ns, total_guest_insns)`.
    time_sites: FxHashMap<TimeSiteKey, (u64, u64, u64)>,
    /// Wire-header metadata for live compiled functions (`fn_addr -> BlockWireStatsMeta`),
    /// preserved across `reset_kwir_stats()` so blocks compiled before reset retain exact
    /// `partial_handback` / `handback_op` / `n_insn` attribution; evicted on `release_native_block`.
    fn_wire_meta: FxHashMap<usize, BlockWireStatsMeta>,
}

static KWIR_STATS_MAPS: OnceLock<Mutex<KwirStatsMaps>> = OnceLock::new();

#[inline]
fn kwir_stats_maps() -> &'static Mutex<KwirStatsMaps> {
    KWIR_STATS_MAPS.get_or_init(|| Mutex::new(KwirStatsMaps::default()))
}

#[inline]
fn parse_wire_stats_meta(wire_bytes: &[u8]) -> Option<BlockWireStatsMeta> {
    if wire_bytes.len() < 8 {
        return None;
    }
    let magic = u32::from_le_bytes([wire_bytes[0], wire_bytes[1], wire_bytes[2], wire_bytes[3]]);
    if magic != KWIR_MAGIC {
        return None;
    }
    let version = u16::from_le_bytes([wire_bytes[4], wire_bytes[5]]);
    let flags = u16::from_le_bytes([wire_bytes[6], wire_bytes[7]]);
    if version == KWIR_VERSION {
        if wire_bytes.len() < KWIR_HEADER_SIZE {
            return None;
        }
        let n_insn = u16::from_le_bytes([wire_bytes[12], wire_bytes[13]]);
        let pc_base = u64::from_le_bytes(wire_bytes[16..24].try_into().ok()?);
        let start_pc_offset = u16::from_le_bytes([wire_bytes[24], wire_bytes[25]]);
        let raw_handback = u16::from_le_bytes([wire_bytes[26], wire_bytes[27]]);
        let handback_op = (raw_handback & 0xff) as u8;
        let handback_h = (raw_handback >> 8) as u8;
        let partial_handback = (flags & FLAG_PARTIAL_HANDBACK) != 0;
        let start_pc = pc_base.wrapping_add(u64::from(start_pc_offset));
        return Some(BlockWireStatsMeta {
            is_region: false,
            members: Box::new([MemberWireStatsMeta {
                start_pc,
                n_insn,
                partial_handback,
                handback_op,
                handback_h,
            }]),
        });
    }
    if version == KWIR_VERSION_V2 {
        if wire_bytes.len() < KWIR_V2_HEADER_SIZE {
            return None;
        }
        let n_members = u16::from_le_bytes([wire_bytes[8], wire_bytes[9]]) as usize;
        let desc_end = KWIR_V2_HEADER_SIZE.checked_add(n_members.checked_mul(KWIR_V2_MEMBER_SIZE)?)?;
        if n_members == 0 || wire_bytes.len() < desc_end {
            return None;
        }
        let mut members = Vec::with_capacity(n_members);
        for m in 0..n_members {
            let base = KWIR_V2_HEADER_SIZE + m * KWIR_V2_MEMBER_SIZE;
            let m_flags = u16::from_le_bytes([wire_bytes[base], wire_bytes[base + 1]]);
            let n_insn = u16::from_le_bytes([wire_bytes[base + 6], wire_bytes[base + 7]]);
            let raw_handback = u16::from_le_bytes([wire_bytes[base + 10], wire_bytes[base + 11]]);
            let handback_op = (raw_handback & 0xff) as u8;
            let handback_h = (raw_handback >> 8) as u8;
            let start_pc = u64::from_le_bytes(wire_bytes[base + 16..base + 24].try_into().ok()?);
            members.push(MemberWireStatsMeta {
                start_pc,
                n_insn,
                partial_handback: (m_flags & FLAG_PARTIAL_HANDBACK) != 0,
                handback_op,
                handback_h,
            });
        }
        return Some(BlockWireStatsMeta {
            is_region: true,
            members: members.into_boxed_slice(),
        });
    }
    None
}

#[cold]
#[inline(never)]
fn stats_record_compile(fn_addr: usize, wire_bytes: &[u8], cache_hit: bool, disk_hit: bool) {
    KWIR_COUNTERS.compile_total.fetch_add(1, Ordering::Relaxed);
    if cache_hit {
        KWIR_COUNTERS
            .compile_cache_hits
            .fetch_add(1, Ordering::Relaxed);
    }
    if disk_hit {
        KWIR_COUNTERS
            .compile_disk_hits
            .fetch_add(1, Ordering::Relaxed);
    }
    if fn_addr == 0 {
        return;
    }
    let mut maps = lock_or_recover(kwir_stats_maps());
    if !maps.fn_wire_meta.contains_key(&fn_addr)
        && let Some(meta) = parse_wire_stats_meta(wire_bytes)
    {
        maps.fn_wire_meta.insert(fn_addr, meta);
    }
}

#[cold]
#[inline(never)]
fn stats_record_tier1_promotion(old_fn: usize, new_fn: usize) {
    KWIR_COUNTERS
        .tier1_promotions
        .fetch_add(1, Ordering::Relaxed);
    let mut maps = lock_or_recover(kwir_stats_maps());
    if let Some(meta) = maps.fn_wire_meta.get(&old_fn).cloned() {
        maps.fn_wire_meta.insert(new_fn, meta);
    }
}

#[cold]
#[inline(never)]
fn stats_remove_freed_fn(func: usize) {
    if let Some(maps_lock) = KWIR_STATS_MAPS.get() {
        let mut maps = lock_or_recover(maps_lock);
        maps.fn_wire_meta.remove(&func);
    }
}

#[derive(Clone, Copy)]
struct ExitingSlotInfo {
    slot: u32,
    fn_addr: usize,
    is_region: bool,
    ro_sealed: bool,
    n_insn: u16,
    has_mem: bool,
}

#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn resolve_exiting_slot_info(
    ctx_cur_fn: usize,
    cur_slot_ptr: *const u32,
    slots_slice: Option<&[AtomicNativeSlot]>,
    fallback_slot: u32,
    fallback_fn: usize,
    fallback_is_region: bool,
    fallback_ro_sealed: bool,
    fallback_n_insn: u16,
    fallback_has_mem: bool,
) -> ExitingSlotInfo {
    if ctx_cur_fn != 0
        && ctx_cur_fn != fallback_fn
        && !cur_slot_ptr.is_null()
        && let Some(slots) = slots_slice
    {
        let slot_word = unsafe { u32::from_le(ptr::read_unaligned(cur_slot_ptr)) };
        let live_slot = slot_word >> 16;
        if let Some(cell) = slots.get(live_slot as usize) {
            let m = cell.load();
            if m.func == ctx_cur_fn {
                return ExitingSlotInfo {
                    slot: live_slot,
                    fn_addr: m.func,
                    is_region: m.is_region,
                    ro_sealed: m.ro_sealed,
                    n_insn: m.n_insn,
                    has_mem: m.has_mem,
                };
            }
        }
    }
    ExitingSlotInfo {
        slot: fallback_slot,
        fn_addr: fallback_fn,
        is_region: fallback_is_region,
        ro_sealed: fallback_ro_sealed,
        n_insn: fallback_n_insn,
        has_mem: fallback_has_mem,
    }
}

#[cold]
#[inline(never)]
fn stats_record_stop66_site(pc: u64, slot: u32, is_region: bool, ro_sealed: bool, jl_left: i64) {
    let mut maps = lock_or_recover(kwir_stats_maps());
    let key = (pc, slot, is_region, ro_sealed);
    if let Some(entry) = maps.stop66_sites.get_mut(&key) {
        entry.0 += 1;
        entry.1 = jl_left;
    } else if maps.stop66_sites.len() < MAX_KWIR_STATS_MAP_KEYS {
        maps.stop66_sites.insert(key, (1, jl_left));
    }
}

#[derive(Clone, Copy)]
enum HostHandbackReason {
    NonRoSetupFail,
    CurEntryOob,
    ChainSetupFail,
}

#[cold]
#[inline(never)]
fn stats_record_handback_host(reason: HostHandbackReason, x_ptr: *const u8, slot: u32) {
    KWIR_COUNTERS.handback_total.fetch_add(1, Ordering::Relaxed);
    KWIR_COUNTERS.handback_other.fetch_add(1, Ordering::Relaxed);
    KWIR_COUNTERS
        .handback_code0_total
        .fetch_add(1, Ordering::Relaxed);
    KWIR_COUNTERS
        .handback_code0_other
        .fetch_add(1, Ordering::Relaxed);
    match reason {
        HostHandbackReason::NonRoSetupFail => {
            KWIR_COUNTERS
                .handback_host_non_ro_setup_fail
                .fetch_add(1, Ordering::Relaxed);
        }
        HostHandbackReason::CurEntryOob => {
            KWIR_COUNTERS
                .handback_host_cur_entry_oob
                .fetch_add(1, Ordering::Relaxed);
        }
        HostHandbackReason::ChainSetupFail => {
            KWIR_COUNTERS
                .handback_host_chain_setup_fail
                .fetch_add(1, Ordering::Relaxed);
        }
    }
    let pc = unsafe { u64::from_le(ptr::read_unaligned(x_ptr.add(256) as *const u64)) };
    let mut maps = lock_or_recover(kwir_stats_maps());
    let key = (pc, slot, 0u16, 0u8, None);
    if let Some(c) = maps.handback_sites.get_mut(&key) {
        *c += 1;
    } else if maps.handback_sites.len() < MAX_KWIR_STATS_MAP_KEYS {
        maps.handback_sites.insert(key, 1);
    }
}

#[cold]
#[inline(never)]
fn stats_record_stop66_native(
    x_ptr: *const u8,
    irqp_ptr: *const u8,
    exiting: &ExitingSlotInfo,
    jl_left: i64,
) {
    let irq_nz = !irqp_ptr.is_null()
        && unsafe { AtomicU32::from_ptr(irqp_ptr as *mut u32).load(Ordering::Relaxed) != 0 };
    if irq_nz {
        KWIR_COUNTERS
            .stop66_irq_pending
            .fetch_add(1, Ordering::Relaxed);
    } else if jl_left < i64::from(exiting.n_insn) || (exiting.is_region && jl_left < 64) {
        KWIR_COUNTERS
            .stop66_budget_low
            .fetch_add(1, Ordering::Relaxed);
    } else if !exiting.ro_sealed {
        KWIR_COUNTERS
            .stop66_non_ro_stale
            .fetch_add(1, Ordering::Relaxed);
    } else {
        KWIR_COUNTERS.stop66_other.fetch_add(1, Ordering::Relaxed);
    }
    let pc = unsafe { u64::from_le(ptr::read_unaligned(x_ptr.add(256) as *const u64)) };
    stats_record_stop66_site(pc, exiting.slot, exiting.is_region, exiting.ro_sealed, jl_left);
}

/// Safely read a 32-bit guest AArch64 instruction word at `guest_va` using either
/// Hardware MMU (`gva_ptr` + `hw_perm_ptr`) or Software D-TLB (`tlb_r_ptr` + `mem0_ptr`).
#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
unsafe fn read_guest_a64_insn_safe(
    guest_va: u64,
    gva_ptr: *const u8,
    gva_len: u64,
    hw_perm_ptr: *const u8,
    hw_va_limit: u64,
    tlb_r_ptr: *const u8,
    mem0_ptr: *const u8,
    mem0_safe_limit: u64,
    is_mem32: bool,
) -> Option<u32> {
    let end = guest_va.checked_add(4)?;
    if !gva_ptr.is_null()
        && gva_len >= (1u64 << 32)
        && !hw_perm_ptr.is_null()
        && end <= gva_len
        && end <= hw_va_limit
    {
        let first_vpn = (guest_va >> 12) as usize;
        let last_vpn = ((end - 1) >> 12) as usize;
        if first_vpn < HW_PERM_FULL_BYTES
            && last_vpn < HW_PERM_FULL_BYTES
            && (unsafe { *hw_perm_ptr.add(first_vpn) } & 0x01) != 0
            && (unsafe { *hw_perm_ptr.add(last_vpn) } & 0x01) != 0
        {
            return Some(u32::from_le(unsafe {
                ptr::read_unaligned(gva_ptr.add(guest_va as usize) as *const u32)
            }));
        }
    }
    if !tlb_r_ptr.is_null() && !mem0_ptr.is_null() && mem0_safe_limit > 0 {
        let vpn = guest_va >> 12;
        if ((end - 1) >> 12) != vpn {
            return None;
        }
        let byte_off = (((guest_va >> 8) ^ ((guest_va >> 15) & 0x3f000)) & 0x3fff0) as usize;
        let entry = unsafe { tlb_r_ptr.add(byte_off) };
        let tag = u64::from_le(unsafe { ptr::read_unaligned(entry as *const u64) });
        if tag == u64::MAX || (tag & !(1u64 << 63)) != vpn {
            return None;
        }
        let host_off = if is_mem32 {
            u32::from_le(unsafe { ptr::read_unaligned(entry.add(8) as *const u32) })
                .wrapping_add(guest_va as u32) as u64
        } else {
            u64::from_le(unsafe { ptr::read_unaligned(entry.add(8) as *const u64) })
                .wrapping_add(guest_va)
        };
        let mem0_len = mem0_safe_limit.saturating_add(16);
        if host_off.checked_add(4).is_some_and(|e| e <= mem0_len) {
            return Some(u32::from_le(unsafe {
                ptr::read_unaligned(mem0_ptr.add(host_off as usize) as *const u32)
            }));
        }
    }
    None
}

#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn stats_record_handback_host_mem_miss(
    x_ptr: *const u8,
    slot: u32,
    gva_ptr: *const u8,
    gva_len: u64,
    hw_perm_ptr: *const u8,
    hw_va_limit: u64,
    tlb_r_ptr: *const u8,
    mem0_ptr: *const u8,
    mem0_safe_limit: u64,
    is_mem32: bool,
) {
    KWIR_COUNTERS.handback_total.fetch_add(1, Ordering::Relaxed);
    KWIR_COUNTERS
        .handback_mem_miss
        .fetch_add(1, Ordering::Relaxed);
    KWIR_COUNTERS
        .handback_code0_total
        .fetch_add(1, Ordering::Relaxed);
    KWIR_COUNTERS
        .handback_code0_mem_miss
        .fetch_add(1, Ordering::Relaxed);
    let pc = unsafe { u64::from_le(ptr::read_unaligned(x_ptr.add(256) as *const u64)) };
    let insn = unsafe {
        read_guest_a64_insn_safe(
            pc,
            gva_ptr,
            gva_len,
            hw_perm_ptr,
            hw_va_limit,
            tlb_r_ptr,
            mem0_ptr,
            mem0_safe_limit,
            is_mem32,
        )
    };
    let mut maps = lock_or_recover(kwir_stats_maps());
    let key = (pc, slot, 0u16, 0u8, insn);
    if let Some(c) = maps.handback_sites.get_mut(&key) {
        *c += 1;
    } else if maps.handback_sites.len() < MAX_KWIR_STATS_MAP_KEYS {
        maps.handback_sites.insert(key, 1);
    }
}

#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn stats_record_handback_native(
    code: u32,
    x_ptr: *const u8,
    init_cur_ptr: *const i64,
    ctx_cur_entry: u32,
    exiting: &ExitingSlotInfo,
    gva_ptr: *const u8,
    gva_len: u64,
    hw_perm_ptr: *const u8,
    hw_va_limit: u64,
    tlb_r_ptr: *const u8,
    mem0_ptr: *const u8,
    mem0_safe_limit: u64,
    is_mem32: bool,
) {
    KWIR_COUNTERS.handback_total.fetch_add(1, Ordering::Relaxed);
    let is_code0 = code == 0;
    if is_code0 {
        KWIR_COUNTERS
            .handback_code0_total
            .fetch_add(1, Ordering::Relaxed);
    }
    let regs_pc = unsafe { u64::from_le(ptr::read_unaligned(x_ptr.add(256) as *const u64)) };
    let member_meta = {
        let maps = lock_or_recover(kwir_stats_maps());
        maps.fn_wire_meta.get(&exiting.fn_addr).and_then(|meta| {
            let m = if meta.is_region {
                if !init_cur_ptr.is_null() {
                    let cur_tag = unsafe { i64::from_le(ptr::read_unaligned(init_cur_ptr)) };
                    if cur_tag < 0 {
                        (-1i64).wrapping_sub(cur_tag) as usize
                    } else {
                        ctx_cur_entry as usize
                    }
                } else {
                    ctx_cur_entry as usize
                }
            } else {
                0usize
            };
            meta.members.get(m).copied()
        })
    };

    let is_partial =
        member_meta.is_some_and(|mm| mm.partial_handback && u32::from(mm.handback_op) == code);
    let handback_h = if is_partial {
        member_meta.map_or(0u8, |mm| mm.handback_h)
    } else {
        0u8
    };
    if is_partial {
        KWIR_COUNTERS
            .handback_partial
            .fetch_add(1, Ordering::Relaxed);
        if is_code0 {
            KWIR_COUNTERS
                .handback_code0_partial
                .fetch_add(1, Ordering::Relaxed);
        }
    } else if exiting.has_mem {
        KWIR_COUNTERS
            .handback_mem_miss
            .fetch_add(1, Ordering::Relaxed);
        if is_code0 {
            KWIR_COUNTERS
                .handback_code0_mem_miss
                .fetch_add(1, Ordering::Relaxed);
        }
    } else {
        KWIR_COUNTERS.handback_other.fetch_add(1, Ordering::Relaxed);
        if is_code0 {
            KWIR_COUNTERS
                .handback_code0_other
                .fetch_add(1, Ordering::Relaxed);
        }
    }

    let insn_pc = member_meta
        .map(|mm| mm.start_pc.wrapping_add(u64::from(code) * 4))
        .unwrap_or_else(|| regs_pc.wrapping_add(u64::from(code) * 4));
    let insn = unsafe {
        read_guest_a64_insn_safe(
            insn_pc,
            gva_ptr,
            gva_len,
            hw_perm_ptr,
            hw_va_limit,
            tlb_r_ptr,
            mem0_ptr,
            mem0_safe_limit,
            is_mem32,
        )
        .or_else(|| {
            if regs_pc != insn_pc {
                read_guest_a64_insn_safe(
                    regs_pc,
                    gva_ptr,
                    gva_len,
                    hw_perm_ptr,
                    hw_va_limit,
                    tlb_r_ptr,
                    mem0_ptr,
                    mem0_safe_limit,
                    is_mem32,
                )
            } else {
                None
            }
        })
    };

    let mut maps = lock_or_recover(kwir_stats_maps());
    let key = (insn_pc, exiting.slot, code as u16, handback_h, insn);
    if let Some(c) = maps.handback_sites.get_mut(&key) {
        *c += 1;
    } else if maps.handback_sites.len() < MAX_KWIR_STATS_MAP_KEYS {
        maps.handback_sites.insert(key, 1);
    }
}

#[cold]
#[inline(never)]
fn stats_record_taillink_miss_target(target_pc: u64, reason: &'static str) {
    let mut maps = lock_or_recover(kwir_stats_maps());
    let key = (target_pc, reason);
    if let Some(c) = maps.taillink_miss_targets.get_mut(&key) {
        *c += 1;
    } else if maps.taillink_miss_targets.len() < MAX_KWIR_STATS_MAP_KEYS {
        maps.taillink_miss_targets.insert(key, 1);
    }
}

#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn stats_record_non_chain_exit(
    raw_code: u32,
    jl_left: i64,
    x_ptr: *const u8,
    irqp_ptr: *const u8,
    init_cur_ptr: *const i64,
    ctx_cur_entry: u32,
    ctx_cur_fn: usize,
    slots_slice: Option<&[AtomicNativeSlot]>,
    entry_slot_idx: u32,
    entry_fn: usize,
    is_region: bool,
    ro_sealed: bool,
    n_insn: u16,
    has_mem: bool,
    gva_ptr: *const u8,
    gva_len: u64,
    hw_perm_ptr: *const u8,
    hw_va_limit: u64,
    tlb_r_ptr: *const u8,
    mem0_ptr: *const u8,
    mem0_safe_limit: u64,
    is_mem32: bool,
) {
    KWIR_COUNTERS.native_hops.fetch_add(1, Ordering::Relaxed);
    if !is_region && raw_code >= 128 {
        KWIR_COUNTERS
            .exit_code_ge128
            .fetch_add(1, Ordering::Relaxed);
        KWIR_COUNTERS
            .no_chain_exit_64_65
            .fetch_add(1, Ordering::Relaxed);
        let npc = unsafe { u64::from_le(ptr::read_unaligned(x_ptr.add(256) as *const u64)) };
        stats_record_taillink_miss_target(npc, "no_chain_setup");
    } else if raw_code == 64 {
        KWIR_COUNTERS.exit_code64.fetch_add(1, Ordering::Relaxed);
        KWIR_COUNTERS
            .no_chain_exit_64_65
            .fetch_add(1, Ordering::Relaxed);
        let npc = unsafe { u64::from_le(ptr::read_unaligned(x_ptr.add(256) as *const u64)) };
        stats_record_taillink_miss_target(npc, "no_chain_setup");
    } else if raw_code == 65 {
        KWIR_COUNTERS.exit_code65.fetch_add(1, Ordering::Relaxed);
        KWIR_COUNTERS
            .no_chain_exit_64_65
            .fetch_add(1, Ordering::Relaxed);
        let npc = unsafe { u64::from_le(ptr::read_unaligned(x_ptr.add(256) as *const u64)) };
        stats_record_taillink_miss_target(npc, "no_chain_setup");
    } else if raw_code == 66 {
        let exiting = resolve_exiting_slot_info(
            ctx_cur_fn,
            ptr::null(),
            slots_slice,
            entry_slot_idx,
            entry_fn,
            is_region,
            ro_sealed,
            n_insn,
            has_mem,
        );
        stats_record_stop66_native(x_ptr, irqp_ptr, &exiting, jl_left);
    } else if raw_code == 67 {
        KWIR_COUNTERS.syscall_exits.fetch_add(1, Ordering::Relaxed);
    } else if raw_code < 64 {
        let exiting = resolve_exiting_slot_info(
            ctx_cur_fn,
            ptr::null(),
            slots_slice,
            entry_slot_idx,
            entry_fn,
            is_region,
            ro_sealed,
            n_insn,
            has_mem,
        );
        stats_record_handback_native(
            raw_code,
            x_ptr,
            init_cur_ptr,
            ctx_cur_entry,
            &exiting,
            gva_ptr,
            gva_len,
            hw_perm_ptr,
            hw_va_limit,
            tlb_r_ptr,
            mem0_ptr,
            mem0_safe_limit,
            is_mem32,
        );
    }
}

#[cold]
#[inline(never)]
fn stats_flush_enter_time(
    hop0: Option<Hop0TimeSample>,
    extra: Option<FxHashMap<TimeSiteKey, (u64, u64, u64)>>,
) {
    let mut total_insns: u64 = 0;
    let mut maps = lock_or_recover(kwir_stats_maps());
    if let Some(h0) = hop0 {
        let member_meta = maps.fn_wire_meta.get(&h0.fn_addr).and_then(|meta| {
            let idx = if meta.is_region {
                h0.entry_m as usize
            } else {
                0
            };
            meta.members.get(idx).copied()
        });
        let resolved_n_insn = if h0.n_insn != 0 {
            h0.n_insn
        } else {
            member_meta.map_or(0, |mm| mm.n_insn)
        };
        let resolved_pc = if h0.pc != 0 {
            h0.pc
        } else {
            member_meta.map_or(0, |mm| mm.start_pc)
        };
        let insns = if h0.needs_meta_n_insn {
            (i64::from(resolved_n_insn) + h0.insns_or_delta).max(0) as u64
        } else {
            h0.insns_or_delta.max(0) as u64
        };
        total_insns = total_insns.saturating_add(insns);
        let key: TimeSiteKey = (
            resolved_pc,
            h0.slot,
            h0.is_region,
            h0.ro_sealed,
            resolved_n_insn,
        );
        if let Some(entry) = maps.time_sites.get_mut(&key) {
            entry.0 += 1;
            entry.1 = entry.1.saturating_add(h0.total_ns);
            entry.2 = entry.2.saturating_add(insns);
        } else if maps.time_sites.len() < MAX_KWIR_TIME_SITE_KEYS {
            maps.time_sites.insert(key, (1, h0.total_ns, insns));
        }
    }
    if let Some(extra_map) = extra {
        for (key, (calls, dt_ns, insns)) in extra_map {
            total_insns = total_insns.saturating_add(insns);
            if let Some(entry) = maps.time_sites.get_mut(&key) {
                entry.0 = entry.0.saturating_add(calls);
                entry.1 = entry.1.saturating_add(dt_ns);
                entry.2 = entry.2.saturating_add(insns);
            } else if maps.time_sites.len() < MAX_KWIR_TIME_SITE_KEYS {
                maps.time_sites.insert(key, (calls, dt_ns, insns));
            }
        }
    }
    drop(maps);
    if total_insns > 0 {
        KWIR_COUNTERS
            .total_guest_insns
            .fetch_add(total_insns, Ordering::Relaxed);
    }
}

/// Reset all KWIR attribution counters and top-N site tables (preserving live
/// compiled block wire-header metadata so already-compiled blocks keep exact
/// `partial_handback` / `n_insn` attribution).
pub fn reset_kwir_stats() {
    KWIR_COUNTERS.reset();
    KWIR_STATS_RESET_NS.store(stats_now_ns(), Ordering::Relaxed);
    if let Some(maps_lock) = KWIR_STATS_MAPS.get() {
        let mut maps = lock_or_recover(maps_lock);
        maps.stop66_sites.clear();
        maps.handback_sites.clear();
        maps.taillink_miss_targets.clear();
        maps.time_sites.clear();
    }
}

/// Format a human-readable KWIR attribution summary report.
pub fn format_kwir_stats_summary(label: Option<&str>) -> String {
    use std::fmt::Write as _;

    let enter_calls = KWIR_COUNTERS.enter_calls.load(Ordering::Relaxed);
    let native_hops = KWIR_COUNTERS.native_hops.load(Ordering::Relaxed);
    let host_chain_hops = KWIR_COUNTERS.host_chain_hops.load(Ordering::Relaxed);
    let syscall_exits = KWIR_COUNTERS.syscall_exits.load(Ordering::Relaxed);
    let compile_total = KWIR_COUNTERS.compile_total.load(Ordering::Relaxed);
    let compile_cache_hits = KWIR_COUNTERS.compile_cache_hits.load(Ordering::Relaxed);
    let compile_disk_hits = KWIR_COUNTERS.compile_disk_hits.load(Ordering::Relaxed);
    let tier1_promotions = KWIR_COUNTERS.tier1_promotions.load(Ordering::Relaxed);

    let exit_code64 = KWIR_COUNTERS.exit_code64.load(Ordering::Relaxed);
    let exit_code65 = KWIR_COUNTERS.exit_code65.load(Ordering::Relaxed);
    let exit_code_ge128 = KWIR_COUNTERS.exit_code_ge128.load(Ordering::Relaxed);

    let stop66_irq = KWIR_COUNTERS.stop66_irq_pending.load(Ordering::Relaxed);
    let stop66_budget = KWIR_COUNTERS.stop66_budget_low.load(Ordering::Relaxed);
    let stop66_non_ro = KWIR_COUNTERS.stop66_non_ro_stale.load(Ordering::Relaxed);
    let stop66_other = KWIR_COUNTERS.stop66_other.load(Ordering::Relaxed);
    let stop66_total = stop66_irq + stop66_budget + stop66_non_ro + stop66_other;

    let hb_total = KWIR_COUNTERS.handback_total.load(Ordering::Relaxed);
    let hb_partial = KWIR_COUNTERS.handback_partial.load(Ordering::Relaxed);
    let hb_mem_miss = KWIR_COUNTERS.handback_mem_miss.load(Ordering::Relaxed);
    let hb_host_non_ro = KWIR_COUNTERS
        .handback_host_non_ro_setup_fail
        .load(Ordering::Relaxed);
    let hb_host_ce_oob = KWIR_COUNTERS
        .handback_host_cur_entry_oob
        .load(Ordering::Relaxed);
    let hb_host_chain_fail = KWIR_COUNTERS
        .handback_host_chain_setup_fail
        .load(Ordering::Relaxed);
    let hb_other = KWIR_COUNTERS.handback_other.load(Ordering::Relaxed);
    let hb_c0_total = KWIR_COUNTERS.handback_code0_total.load(Ordering::Relaxed);
    let hb_c0_partial = KWIR_COUNTERS.handback_code0_partial.load(Ordering::Relaxed);
    let hb_c0_mem_miss = KWIR_COUNTERS
        .handback_code0_mem_miss
        .load(Ordering::Relaxed);
    let hb_c0_other = KWIR_COUNTERS.handback_code0_other.load(Ordering::Relaxed);

    let xfer_not_compiled = KWIR_COUNTERS.xfer_miss_not_compiled.load(Ordering::Relaxed);
    let xfer_not_kwir = KWIR_COUNTERS.xfer_hit_not_kwir.load(Ordering::Relaxed);
    let xfer_mem_non_ro = KWIR_COUNTERS
        .xfer_hit_mem_or_non_ro_blocked
        .load(Ordering::Relaxed);
    let grow_break = KWIR_COUNTERS.grow_break.load(Ordering::Relaxed);
    let irq_break = KWIR_COUNTERS.irq_break.load(Ordering::Relaxed);
    let budget_break = KWIR_COUNTERS.budget_break.load(Ordering::Relaxed);
    let no_chain = KWIR_COUNTERS.no_chain_exit_64_65.load(Ordering::Relaxed);
    let xfer_break_total = xfer_not_compiled
        + xfer_not_kwir
        + xfer_mem_non_ro
        + grow_break
        + irq_break
        + budget_break
        + no_chain;

    let tl_patched = KWIR_COUNTERS.taillink_patched.load(Ordering::Relaxed);
    let tl_pic_miss = KWIR_COUNTERS
        .taillink_already_filled_pic_miss
        .load(Ordering::Relaxed);
    let nx_patched = KWIR_COUNTERS.native_xfer_patched.load(Ordering::Relaxed);
    let nx_coll_skip = KWIR_COUNTERS
        .native_xfer_collision_skip
        .load(Ordering::Relaxed);
    let target_v1 = KWIR_COUNTERS.target_is_v1_skip.load(Ordering::Relaxed);
    let target_non_ro = KWIR_COUNTERS
        .target_not_ro_sealed_skip
        .load(Ordering::Relaxed);
    let target_skip_total = target_v1 + target_non_ro;
    let src_open_skip = KWIR_COUNTERS.source_open_slot_skip.load(Ordering::Relaxed);

    let reset_ns = KWIR_STATS_RESET_NS.load(Ordering::Relaxed);
    let raw_wall_ns = stats_now_ns().saturating_sub(reset_ns);
    let wall_ns = raw_wall_ns.max(1);
    let native_jit_ns = KWIR_COUNTERS.native_jit_ns.load(Ordering::Relaxed);
    let host_loop_ns = KWIR_COUNTERS.host_loop_ns.load(Ordering::Relaxed);
    let compile_ns = KWIR_COUNTERS.compile_ns.load(Ordering::Relaxed);
    let syscall_fast_ns = KWIR_COUNTERS.syscall_fast_ns.load(Ordering::Relaxed);
    let total_guest_insns = KWIR_COUNTERS.total_guest_insns.load(Ordering::Relaxed);
    let wasm_kernel_interp_ns = raw_wall_ns.saturating_sub(
        native_jit_ns
            .saturating_add(host_loop_ns)
            .saturating_add(compile_ns),
    );
    let wall_f = wall_ns as f64;
    let wall_ms = raw_wall_ns as f64 / 1e6;
    let native_jit_ms = native_jit_ns as f64 / 1e6;
    let native_jit_pct = native_jit_ns as f64 / wall_f * 100.0;
    let host_loop_ms = host_loop_ns as f64 / 1e6;
    let host_loop_pct = host_loop_ns as f64 / wall_f * 100.0;
    let compile_ms = compile_ns as f64 / 1e6;
    let compile_pct = compile_ns as f64 / wall_f * 100.0;
    let wasm_kernel_interp_ms = wasm_kernel_interp_ns as f64 / 1e6;
    let wasm_kernel_interp_pct = wasm_kernel_interp_ns as f64 / wall_f * 100.0;
    let avg_ns_per_insn = if total_guest_insns > 0 {
        native_jit_ns as f64 / total_guest_insns as f64
    } else {
        0.0
    };

    let (mut top_stop66, mut top_handback, mut top_taillink, mut top_time) =
        if let Some(maps_lock) = KWIR_STATS_MAPS.get() {
            let maps = lock_or_recover(maps_lock);
            let s66: Vec<_> = maps
                .stop66_sites
                .iter()
                .map(|(&k, &v)| (k, v))
                .collect();
            let hb: Vec<_> = maps
                .handback_sites
                .iter()
                .map(|(&k, &v)| (k, v))
                .collect();
            let tl: Vec<_> = maps
                .taillink_miss_targets
                .iter()
                .map(|(&k, &v)| (k, v))
                .collect();
            let tm: Vec<_> = maps
                .time_sites
                .iter()
                .map(|(&k, &v)| (k, v))
                .collect();
            (s66, hb, tl, tm)
        } else {
            (Vec::new(), Vec::new(), Vec::new(), Vec::new())
        };

    let top_n: usize = std::env::var("NANOCELL_OS_KWIR_STATS_TOP")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .map(|n| n.clamp(1, 500))
        .unwrap_or(50);

    top_stop66.sort_by(|a, b| b.1.0.cmp(&a.1.0).then_with(|| a.0.0.cmp(&b.0.0)));
    top_stop66.truncate(top_n);

    top_handback.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.0.cmp(&b.0.0)));
    top_handback.truncate(top_n);

    top_taillink.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.0.cmp(&b.0.0)));
    top_taillink.truncate(top_n);

    top_time.sort_by(|a, b| b.1.1.cmp(&a.1.1).then_with(|| a.0.0.cmp(&b.0.0)));
    top_time.truncate(top_n);

    let mut out = String::with_capacity(8192);
    if let Some(lbl) = label {
        let _ = writeln!(out, "=== KWIR Attribution Stats [{lbl}] ===");
    } else {
        let _ = writeln!(out, "=== KWIR Attribution Stats ===");
    }
    let trap_sites_now = kwemu_clif::registered_trap_site_count();
    let trap_hits_total = kwemu_clif::trap_hit_count();
    let _ = writeln!(
        out,
        "overview: enter={enter_calls} native_hops={native_hops} host_chain_hops={host_chain_hops} syscall67={syscall_exits} compiles={compile_total} (cache_hits={compile_cache_hits}, disk_hits={compile_disk_hits}, tier1_promos={tier1_promotions}) guard_page=(sites={trap_sites_now}, hits={trap_hits_total})"
    );
    if syscall_fast_ns > 0 {
        let syscall_fast_ms = syscall_fast_ns as f64 / 1e6;
        let _ = writeln!(
            out,
            "time_breakdown: wall_ms={wall_ms:.2} native_jit_ms={native_jit_ms:.2} ({native_jit_pct:.2}%) host_loop_ms={host_loop_ms:.2} ({host_loop_pct:.2}%) compile_ms={compile_ms:.2} ({compile_pct:.2}%) wasm_kernel_interp_ms={wasm_kernel_interp_ms:.2} ({wasm_kernel_interp_pct:.2}%) total_guest_insns={total_guest_insns} avg_ns_per_insn={avg_ns_per_insn:.2} syscall_fast_ms={syscall_fast_ms:.2}"
        );
    } else {
        let _ = writeln!(
            out,
            "time_breakdown: wall_ms={wall_ms:.2} native_jit_ms={native_jit_ms:.2} ({native_jit_pct:.2}%) host_loop_ms={host_loop_ms:.2} ({host_loop_pct:.2}%) compile_ms={compile_ms:.2} ({compile_pct:.2}%) wasm_kernel_interp_ms={wasm_kernel_interp_ms:.2} ({wasm_kernel_interp_pct:.2}%) total_guest_insns={total_guest_insns} avg_ns_per_insn={avg_ns_per_insn:.2}"
        );
    }
    if top_time.is_empty() {
        let _ = writeln!(out, "  top-{top_n} hottest PCs by native time: (none)");
    } else {
        let _ = writeln!(out, "  top-{top_n} hottest PCs by native time:");
        for (i, ((pc, slot, is_region, ro_sealed, n_insn), (calls, total_ns, guest_insns))) in
            top_time.iter().enumerate()
        {
            let total_ms = *total_ns as f64 / 1e6;
            let ns_per_insn = if *guest_insns > 0 {
                *total_ns as f64 / *guest_insns as f64
            } else {
                0.0
            };
            let pct_of_process = *total_ns as f64 / wall_f * 100.0;
            let _ = writeln!(
                out,
                "    #{:<2} pc=0x{pc:016x} slot={slot} is_region={is_region} ro_sealed={ro_sealed} n_insn={n_insn} calls={calls} guest_insns={guest_insns} total_ms={total_ms:.3} ns_per_insn={ns_per_insn:.2} pct_of_process={pct_of_process:.2}%",
                i + 1
            );
        }
    }
    let _ = writeln!(
        out,
        "exits: code64={exit_code64} code65={exit_code65} code>=128={exit_code_ge128} stop66={stop66_total} handback(<64)={hb_total} (code0={hb_c0_total}) syscall67={syscall_exits}"
    );
    let _ = writeln!(
        out,
        "stop66 (total={stop66_total}): irq_pending={stop66_irq} budget_low={stop66_budget} non_ro_stale={stop66_non_ro} other={stop66_other}"
    );
    if top_stop66.is_empty() {
        let _ = writeln!(out, "  top-{top_n} stop66 sites: (none)");
    } else {
        let _ = writeln!(out, "  top-{top_n} stop66 sites:");
        for (i, ((pc, slot, is_region, ro_sealed), (count, sample_jl))) in
            top_stop66.iter().enumerate()
        {
            let _ = writeln!(
                out,
                "    #{:<2} pc=0x{pc:016x} slot={slot} is_region={is_region} ro_sealed={ro_sealed} count={count} sample_jl_left={sample_jl}",
                i + 1
            );
        }
    }
    let _ = writeln!(
        out,
        "handback (total={hb_total}, code0={hb_c0_total}): partial_handback={hb_partial} (code0={hb_c0_partial}) mem_miss={hb_mem_miss} (code0={hb_c0_mem_miss}) host_non_ro_setup_fail={hb_host_non_ro} host_cur_entry_oob={hb_host_ce_oob} host_chain_setup_fail={hb_host_chain_fail} other={hb_other} (code0={hb_c0_other})"
    );
    if top_handback.is_empty() {
        let _ = writeln!(out, "  top-{top_n} handback sites: (none)");
    } else {
        let _ = writeln!(out, "  top-{top_n} handback sites:");
        for (i, ((pc, slot, handback_op, handback_h, insn), count)) in top_handback.iter().enumerate() {
            let insn_hex = match insn {
                Some(w) => format!("0x{w:08x}"),
                None => "unreadable".to_string(),
            };
            let _ = writeln!(
                out,
                "    #{:<2} pc=0x{pc:016x} slot={slot} handback_op={handback_op} handback_h={handback_h} a64_insn={insn_hex} count={count}",
                i + 1
            );
        }
    }
    let _ = writeln!(
        out,
        "xfer_break (total={xfer_break_total}): xfer_miss_not_compiled={xfer_not_compiled} xfer_hit_not_kwir={xfer_not_kwir} xfer_hit_mem_or_non_ro_blocked={xfer_mem_non_ro} grow_break={grow_break} irq_break={irq_break} budget_break={budget_break} no_chain={no_chain}"
    );
    let _ = writeln!(
        out,
        "taillink: patched={tl_patched} already_filled_pic_miss={tl_pic_miss} native_xfer_patched={nx_patched} native_xfer_collision_skip={nx_coll_skip} target_not_ro_or_not_region_skip={target_skip_total} (target_is_v1={target_v1}, target_not_ro_sealed={target_non_ro}) source_open_slot_skip={src_open_skip}"
    );
    if top_taillink.is_empty() {
        let _ = writeln!(out, "  top-{top_n} taillink/xfer miss targets: (none)");
    } else {
        let _ = writeln!(out, "  top-{top_n} taillink/xfer miss targets:");
        for (i, ((target_pc, reason), count)) in top_taillink.iter().enumerate() {
            let _ = writeln!(
                out,
                "    #{:<2} target_pc=0x{target_pc:016x} reason={reason} count={count}",
                i + 1
            );
        }
    }
    out
}

/// Print the process-wide KWIR attribution summary to `stderr`.
pub fn dump_kwir_stats_summary() {
    eprint!("{}", format_kwir_stats_summary(None));
}

/// Print a labeled process-wide KWIR attribution summary to `stderr`.
pub fn dump_kwir_stats_summary_labeled(label: &str) {
    eprint!("{}", format_kwir_stats_summary(Some(label)));
}

/// Maximum Wasm table slots tracked in the lock-free native KWIR dispatch table.
/// Matches `sidecar::MAX_FN_TABLE_SLOTS` and exceeds `MAX_LIVE_JIT_SLOTS` (16,384).
const MAX_NATIVE_SLOTS: usize = 32_768;

/// Default cap for the per-vCPU content-addressed KWIR compile deduplication cache (16 MiB).
const MAX_KWIR_CACHE_BYTES: usize = 16 * 1024 * 1024;

/// Size of `hw_perm` table required by `full_hw_perm = true` (`1 MiB + 2` byte sentinel).
const HW_PERM_FULL_BYTES: usize = (1 << 20) + 2;

/// Size of 2-way 2048-set `cpu.priv.jit.xfer` cache (`2048 * 2 * 16 = 64 KiB`).
const XFER_BYTES: usize = 2048 * 2 * 16;

/// Size of `struct kw_regs` (`x[0..31] + sp + pc + nzcv/fpcr/fpsr + tpidr + v[0..31] = 800 B`).
const KW_REGS_BYTES: usize = 800;

/// Expected Software D-TLB table entry count (`16384 * 16 = 256 KiB` each for `tlb_r` and `tlb_w`).
const SW_DTLB_LEN: usize = 16_384;

/// Maximum queued background Tier-1 `speed` recompilation jobs (bounded, non-blocking).
const TIER1_QUEUE_CAP: usize = 128;

/// Default execution-hit threshold before a looping `v2` region is promoted to
/// background Tier-1 `speed` recompilation (non-looping DAG regions require 4×
/// this threshold = 512).
const DEFAULT_TIER1_HOT_THRESHOLD: u32 = 128;

/// Sentinel stored in `AtomicNativeSlot::hot_hits` when a slot is ineligible for
/// Tier-1 promotion, already queued/promoted, or cleared.
const TIER1_DONE_SENTINEL: u32 = u32::MAX;

/// Minimum hit count before a Tier-1-eligible `v2` region is queued for background
/// `speed` recompilation. Defaults to `32`; set `NANOCELL_OS_KWIR_TIER1_THRESH=0`
/// for eager compile-time queuing.
#[inline]
fn tier1_hot_threshold() -> u32 {
    static THRESH: OnceLock<u32> = OnceLock::new();
    *THRESH.get_or_init(|| {
        std::env::var("NANOCELL_OS_KWIR_TIER1_THRESH")
            .ok()
            .and_then(|v| v.trim().parse::<u32>().ok())
            .map(|v| v.min(TIER1_DONE_SENTINEL - 1))
            .unwrap_or(DEFAULT_TIER1_HOT_THRESHOLD)
    })
}

/// Returns `true` when background Tier-1 `none` -> `speed` recompilation is enabled.
/// Enabled by default; opt out via `NANOCELL_OS_KWIR_TIER1=0` (or when Tier-0 is
/// already forced to `speed` via `NANOCELL_OS_KWIR_OPT=speed|speed-licm`).
#[inline]
fn tier1_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        if let Ok(v) = std::env::var("NANOCELL_OS_KWIR_TIER1") {
            let s = v.trim();
            if s == "0" || s.eq_ignore_ascii_case("false") || s.eq_ignore_ascii_case("off") {
                return false;
            }
        }
        if let Ok(opt) = std::env::var("NANOCELL_OS_KWIR_OPT")
            && matches!(opt.trim(), "speed" | "speed-licm")
        {
            return false;
        }
        true
    })
}

struct Tier1Job {
    engine: Arc<KwirEngine>,
    slot: u32,
    slot_gen: u64,
    old_fn: usize,
    wire_hash: u64,
    wire_bytes: Box<[u8]>,
    template_blk: CompiledNativeBlock,
    /// Stable contiguous base address of `template_blk.link_start..template_blk.link_end`
    /// inside `engine`'s `TailLinkPool`. Pinned alive by `engine` + `old_fn` refcount
    /// until this job drops or transfers ownership to `ReadySpeedBlock`.
    link_base_addr: usize,
    link_len: usize,
    /// Canonical disk cache key `(isa_abi_tag, canon_sha256, pc_base)` when `.kwbin`
    /// disk persistence is enabled and the wire stream is eligible (`canonical_kwir_disk_key`
    /// returned `Some`), so Tier-1 upgrades the exact same `<tier0_isa_tag>/<canon_sha256>.kwbin`
    /// file and rebases relocations to `pc_base`.
    disk_key: Option<(String, [u8; 32], u64)>,
    /// Guest `pc_base` extracted from the wire header (bytes 16..24 for both v1 & v2).
    pc_base: u64,
    /// Whether Hardware Guard Page emission is allowed for this Tier-1 compile (`false`
    /// when auto-falling back a hot 4 KiB-only trapping slot to `LoopPage` + SW D-TLB).
    allow_guard_page: bool,
    transferred: bool,
}

impl Drop for Tier1Job {
    fn drop(&mut self) {
        if !self.transferred {
            let mut st = lock_or_recover(&self.engine.compiler);
            st.tier1_in_flight.remove(&self.old_fn);
            st.release_native_block(self.old_fn);
        }
    }
}

enum ReadySpeedCode {
    Raw(Vec<u8>),
    Relocatable {
        artifact: RelocatableKwirArtifact,
        pc_base: u64,
        disk_persist: Option<(String, [u8; 32])>,
    },
}

struct ReadySpeedBlock {
    slot: u32,
    slot_gen: u64,
    old_fn: usize,
    wire_hash: u64,
    wire_bytes_len: usize,
    code: ReadySpeedCode,
    template_blk: CompiledNativeBlock,
}

/// Returns `true` when `v1_tail_links` emission is enabled (defaults to `true`;
/// opt out via `NANOCELL_OS_V1_TAIL_LINKS=0|false|off|no`).
#[inline]
fn v1_tail_links_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        if let Ok(v) = std::env::var("NANOCELL_OS_V1_TAIL_LINKS") {
            let s = v.trim();
            if s == "0"
                || s.eq_ignore_ascii_case("false")
                || s.eq_ignore_ascii_case("off")
                || s.eq_ignore_ascii_case("no")
            {
                return false;
            }
        }
        true
    })
}

fn tier1_worker_tx() -> Option<&'static mpsc::SyncSender<Tier1Job>> {
    static WORKER: OnceLock<Option<mpsc::SyncSender<Tier1Job>>> = OnceLock::new();
    WORKER
        .get_or_init(|| {
            let tuning = NativeJitTuning {
                preserve_frame_pointers: cfg!(target_arch = "x86_64"),
                full_hw_perm: true,
                va_limit_is_4gib: true,
                v1_tail_links: v1_tail_links_enabled(),
                hw_mmu_guard_page: super::hw_guard_page_enabled(),
                ..Default::default()
            };
            let mut recompiler = SpeedRecompiler::new(tuning).ok()?;
            let (tx, rx) = mpsc::sync_channel::<Tier1Job>(TIER1_QUEUE_CAP);
            let spawn_res = std::thread::Builder::new()
                .name("nanocell-kwir-tier1".into())
                .spawn(move || {
                    set_utility_qos_self();
                    while let Ok(mut job) = rx.recv() {
                        // Fast staleness check before spending CPU on Cranelift `speed` pass.
                        let still_live = job
                            .engine
                            .slots
                            .get()
                            .and_then(|s| s.get(job.slot as usize))
                            .is_some_and(|c| {
                                c.func.load(Ordering::Acquire) == job.old_fn
                                    && c.slot_gen.load(Ordering::Relaxed) == job.slot_gen
                            });
                        if !still_live {
                            continue;
                        }
                        let ready_code =
                            if let Some((isa_abi_tag, canon_sha256, pc_base)) = job.disk_key.take()
                            {
                                recompiler
                                    .recompile_relocatable_with_guard_page(
                                        &job.wire_bytes,
                                        job.allow_guard_page,
                                    )
                                    .ok()
                                    .map(|artifact| ReadySpeedCode::Relocatable {
                                        artifact,
                                        pc_base,
                                        disk_persist: if job.allow_guard_page {
                                            Some((isa_abi_tag, canon_sha256))
                                        } else {
                                            None
                                        },
                                    })
                            } else if super::hw_guard_page_enabled() || !job.allow_guard_page {
                                // Use relocatable output so Hardware Guard Page `trap_sites`
                                // (and explicit `allow_guard_page = false` fallbacks) survive
                                // Tier-1 hot-swap even when `.kwbin` disk cache is disabled.
                                recompiler
                                    .recompile_relocatable_with_guard_page(
                                        &job.wire_bytes,
                                        job.allow_guard_page,
                                    )
                                    .ok()
                                    .map(|artifact| ReadySpeedCode::Relocatable {
                                        artifact,
                                        pc_base: job.pc_base,
                                        disk_persist: None,
                                    })
                            } else {
                                recompiler
                                    .recompile_with_existing_links(
                                        &job.wire_bytes,
                                        job.link_base_addr as *mut TailLink,
                                        job.link_len,
                                    )
                                    .ok()
                                    .map(ReadySpeedCode::Raw)
                            };
                        if let Some(code) = ready_code {
                            let ready = ReadySpeedBlock {
                                slot: job.slot,
                                slot_gen: job.slot_gen,
                                old_fn: job.old_fn,
                                wire_hash: job.wire_hash,
                                wire_bytes_len: job.wire_bytes.len(),
                                code,
                                template_blk: job.template_blk,
                            };
                            let mut q = lock_or_recover(&job.engine.ready_queue);
                            q.push(ready);
                            job.engine.set_has_ready_tier1(true);
                            // Transfer ownership of the pinned `old_fn` refcount to `ReadySpeedBlock`.
                            job.transferred = true;
                        }
                    }
                });
            match spawn_res {
                Ok(_) => Some(tx),
                Err(_) => None,
            }
        })
        .as_ref()
}

/// Returns `true` when `bytes` begins with the Phase 2 `"KWIR"` little-endian magic header.
#[inline]
pub(crate) fn is_kwir_stream(bytes: &[u8]) -> bool {
    bytes.len() >= 4
        && u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) == KWIR_MAGIC
}

/// Fast 64-bit FNV-1a-style content hash for per-vCPU KWIR deduplication
/// (always verified with exact byte equality on bucket hit).
#[inline]
fn fast_wire_hash64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325 ^ (bytes.len() as u64);
    let (chunks, rem) = bytes.as_chunks::<8>();
    for &c in chunks {
        let w = u64::from_le_bytes(c);
        h = (h ^ w).wrapping_mul(0x0100_0000_01b3);
    }
    for &b in rem {
        h = (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3);
    }
    h ^ (h >> 33)
}

/// Snapshot of `jitcore.State` offsets registered once at vCPU startup via
/// `kw_host_jit_mmu(12 / 13 / 16, ...)`.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct KwirChainMeta {
    pub xfer_off: usize,
    pub cur_slot_off: usize,
    pub cur_entry_off: usize,
    pub cur_off: usize,
    pub slot_ref_off: usize,
    pub grow_thresh_off: usize,
    pub hw_perm_off: usize,
    pub block_hits_off: usize,
    pub npool_max: usize,
    pub chain_grow_shift: u32,
    pub xfer_epoch_off: usize,
}

/// Snapshot of Software D-TLB offsets registered once at vCPU startup via
/// `kw_host_jit_mmu(14, ...)`.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct KwirDtlbMeta {
    pub tlb_r_off: usize,
    pub tlb_w_off: usize,
    pub dtlb_len: usize,
    pub is_mem32: bool,
}

/// Snapshot of non-`ro_sealed` `Block`/`XTlb` layout registered once at vCPU
/// startup via `kw_host_jit_mmu(15, ...)`.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct KwirNonRoMeta {
    pub block_op_off: usize,
    pub block_tgen_off: usize,
    pub tlb_x_off: usize,
    pub xtlb_sets: usize,
    pub sizeof_block: usize,
    pub sizeof_xtlb: usize,
    pub xtlb_gen_off: usize,
}

/// Maximum guest file descriptor index accelerated by `DirectFdTable`.
pub(crate) const MAX_DIRECT_FDS: usize = 64;
/// Permission bit: guest `SYS_read` (63) fast-path allowed.
pub(crate) const DIRECT_FD_READ: u8 = 1 << 0;
/// Permission bit: guest `SYS_write` (64) fast-path allowed.
pub(crate) const DIRECT_FD_WRITE: u8 = 1 << 1;

/// Decoded snapshot of a single `DirectFdTable` entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) struct DirectFdSlot {
    pub active: bool,
    pub host_fd: i32,
    pub perms: u8,
}

/// Packed per-engine state word read with ONE `Acquire` load at the top of `enter()`:
/// - bit 0:       `has_ready_tier1`
/// - bit 1:       `linked_hw_mmu`
/// - bit 2:       `linked_sw_dtlb`
/// - bit 3:       `direct_fd_active`
/// - bit 4:       `runtime_ready` (`cold_sw_*` + `native_xfer` published)
/// - bits 5..36:  `chain_meta_gen` (31-bit wrapping counter bumped on chain / `no_grow` mutation)
/// - bits 36..64: `xfer_epoch_sat` (28-bit saturating mirror of `last_xfer_epoch`;
///   `ENTER_STATE_XFER_EPOCH_SATURATED` falls back to full 64-bit load)
const ENTER_STATE_HAS_READY_TIER1: u64 = 1 << 0;
const ENTER_STATE_LINKED_HW_MMU: u64 = 1 << 1;
const ENTER_STATE_LINKED_SW_DTLB: u64 = 1 << 2;
const ENTER_STATE_DIRECT_FD_ACTIVE: u64 = 1 << 3;
const ENTER_STATE_RUNTIME_READY: u64 = 1 << 4;
const ENTER_STATE_CHAIN_GEN_SHIFT: u32 = 5;
const ENTER_STATE_CHAIN_GEN_MASK: u64 = (1u64 << 31) - 1;
const ENTER_STATE_XFER_EPOCH_SHIFT: u32 = 36;
const ENTER_STATE_XFER_EPOCH_MASK: u64 = (1u64 << 28) - 1;
const ENTER_STATE_XFER_EPOCH_SATURATED: u64 = ENTER_STATE_XFER_EPOCH_MASK;

static NEXT_KWIR_ENGINE_ID: AtomicU64 = AtomicU64::new(1);

/// Lock-free fixed-size Direct FD table on `KwirEngine`.
///
/// Starts completely empty (`active_count == 0`, zero overhead on `enter()`) until
/// `kernel.wasm` explicitly registers safe non-blocking host FDs (preserving 100%
/// Linux `close`/`dup`/`fork`/`O_APPEND`/`ptrace` semantics).
///
/// Holds the engine's packed `enter_state_word` inline so `register_fd` / `invalidate_fd` /
/// `clear_all` keep bit 3 (`ENTER_STATE_DIRECT_FD_ACTIVE`) synchronized with zero pointer
/// indirection on `enter()`.
pub(crate) struct DirectFdTable {
    /// Packed atomic slots:
    /// - bit 0: active
    /// - bits 1..3: perms (`DIRECT_FD_READ` | `DIRECT_FD_WRITE`)
    /// - bits 32..64: `host_fd as u32`
    slots: [AtomicU64; MAX_DIRECT_FDS],
    active_count: AtomicU32,
    enter_state_word: AtomicU64,
    mutate_lock: Mutex<()>,
}

impl Default for DirectFdTable {
    fn default() -> Self {
        Self::new()
    }
}

impl DirectFdTable {
    pub(crate) fn new() -> Self {
        Self {
            slots: std::array::from_fn(|_| AtomicU64::new(0)),
            active_count: AtomicU32::new(0),
            enter_state_word: AtomicU64::new(0),
            mutate_lock: Mutex::new(()),
        }
    }

    #[inline]
    pub(crate) fn has_active(&self) -> bool {
        // Fast empty check uses `Relaxed`; when non-zero, `load_slot(fd)` performs
        // an `Acquire` load on `self.slots[fd]`.
        self.active_count.load(Ordering::Relaxed) != 0
    }

    #[inline]
    pub(crate) fn load_slot(&self, fd: usize) -> DirectFdSlot {
        if fd >= MAX_DIRECT_FDS {
            return DirectFdSlot::default();
        }
        let raw = self.slots[fd].load(Ordering::Acquire);
        if (raw & 1) == 0 {
            return DirectFdSlot::default();
        }
        DirectFdSlot {
            active: true,
            host_fd: (raw >> 32) as u32 as i32,
            perms: ((raw >> 1) & 3) as u8,
        }
    }

    #[inline]
    fn sync_direct_fd_state_bit_locked(&self) {
        if self.active_count.load(Ordering::Relaxed) != 0 {
            self.enter_state_word
                .fetch_or(ENTER_STATE_DIRECT_FD_ACTIVE, Ordering::Release);
        } else {
            self.enter_state_word
                .fetch_and(!ENTER_STATE_DIRECT_FD_ACTIVE, Ordering::Release);
        }
    }

    #[allow(dead_code)]
    pub(crate) fn register_fd(&self, fd: u32, host_fd: i32, perms: u8) -> bool {
        let idx = fd as usize;
        let masked_perms = perms & (DIRECT_FD_READ | DIRECT_FD_WRITE);
        if idx >= MAX_DIRECT_FDS || host_fd < 0 || masked_perms == 0 {
            return false;
        }
        let _guard = lock_or_recover(&self.mutate_lock);
        let packed = 1u64 | (u64::from(masked_perms) << 1) | (u64::from(host_fd as u32) << 32);
        let prev = self.slots[idx].swap(packed, Ordering::AcqRel);
        if (prev & 1) == 0 {
            self.active_count.fetch_add(1, Ordering::Release);
        }
        self.sync_direct_fd_state_bit_locked();
        true
    }

    #[allow(dead_code)]
    pub(crate) fn invalidate_fd(&self, fd: u32) {
        let idx = fd as usize;
        if idx >= MAX_DIRECT_FDS {
            return;
        }
        let _guard = lock_or_recover(&self.mutate_lock);
        let prev = self.slots[idx].swap(0, Ordering::AcqRel);
        if (prev & 1) != 0 {
            self.active_count.fetch_sub(1, Ordering::Release);
        }
        self.sync_direct_fd_state_bit_locked();
    }

    #[allow(dead_code)]
    pub(crate) fn clear_all(&self) {
        if !self.has_active() {
            return;
        }
        let _guard = lock_or_recover(&self.mutate_lock);
        for slot in &self.slots {
            let prev = slot.swap(0, Ordering::AcqRel);
            if (prev & 1) != 0 {
                self.active_count.fetch_sub(1, Ordering::Release);
            }
        }
        self.sync_direct_fd_state_bit_locked();
    }
}

#[repr(C)]
struct NanocellSyscallHostCtx {
    direct_fds: *const DirectFdTable,
    is_mem32: bool,
}

#[cfg(unix)]
unsafe extern "C" {
    #[link_name = "read"]
    fn posix_read(fd: i32, buf: *mut std::ffi::c_void, count: usize) -> isize;
    #[link_name = "write"]
    fn posix_write(fd: i32, buf: *const std::ffi::c_void, count: usize) -> isize;
}

#[inline]
unsafe fn nanocell_guest_slice_mut(
    ctx: &NativeCtx,
    va: u64,
    len: usize,
    is_write: bool,
    is_mem32: bool,
) -> Option<*mut u8> {
    if len == 0 || len > 65536 {
        return None;
    }
    if !ctx.hw_perm_ptr.is_null() && !ctx.guest_va_ptr.is_null() {
        let end = va.checked_add(len as u64)?;
        if end > ctx.hw_va_limit {
            return None;
        }
        let req_bit = if is_write { 0x02u8 } else { 0x01u8 };
        let first_vpn = (va >> 12) as usize;
        let last_vpn = ((end - 1) >> 12) as usize;
        for vpn in first_vpn..=last_vpn {
            if (unsafe { *ctx.hw_perm_ptr.add(vpn) } & req_bit) == 0 {
                return None;
            }
        }
        return Some(unsafe { ctx.guest_va_ptr.add(va as usize) });
    }
    // Single-page SW D-TLB translation (fall back cleanly on page straddle / miss / SMC).
    let tlb_ptr = if is_write {
        ctx.tlb_w_ptr
    } else {
        ctx.tlb_r_ptr
    };
    if tlb_ptr.is_null() || ctx.mem0_ptr.is_null() || ctx.mem0_safe_limit == 0 {
        return None;
    }
    let end = va.checked_add(len as u64)?;
    let vpn = va >> 12;
    if ((end - 1) >> 12) != vpn {
        return None;
    }
    let byte_off = (((va >> 8) ^ ((va >> 15) & 0x3f000)) & 0x3fff0) as usize;
    let entry = unsafe { tlb_ptr.add(byte_off) };
    let tag = u64::from_le(unsafe { ptr::read_unaligned(entry as *const u64) });
    if tag != vpn {
        return None;
    }
    let host_off = if is_mem32 {
        u32::from_le(unsafe { ptr::read_unaligned(entry.add(8) as *const u32) })
            .wrapping_add(va as u32) as u64
    } else {
        u64::from_le(unsafe { ptr::read_unaligned(entry.add(8) as *const u64) }).wrapping_add(va)
    };
    let mem0_len = ctx.mem0_safe_limit.saturating_add(16);
    if host_off
        .checked_add(len as u64)
        .is_none_or(|e| e > mem0_len)
    {
        return None;
    }
    Some(unsafe { ctx.mem0_ptr.add(host_off as usize) })
}

/// Optional Direct FD fast-path for `nanocell-os` (ONLY wired when `DirectFdTable`
/// has active registered FDs; otherwise `syscall_fast_fn == 0`).
unsafe extern "C" fn nanocell_kwir_fast_syscall(ctx_ptr: *mut NativeCtx) -> i32 {
    if !kwir_stats_enabled() {
        return unsafe { nanocell_kwir_fast_syscall_inner(ctx_ptr) };
    }
    let t0 = stats_now_ns();
    let rc = unsafe { nanocell_kwir_fast_syscall_inner(ctx_ptr) };
    KWIR_COUNTERS
        .syscall_fast_ns
        .fetch_add(stats_now_ns().saturating_sub(t0), Ordering::Relaxed);
    rc
}

#[inline]
unsafe fn nanocell_kwir_fast_syscall_inner(ctx_ptr: *mut NativeCtx) -> i32 {
    if ctx_ptr.is_null() {
        return 0;
    }
    let ctx = unsafe { &*ctx_ptr };
    if ctx.x_ptr.is_null() || ctx.syscall_host_data.is_null() {
        return 0;
    }
    if !ctx.irqp_ptr.is_null()
        && u32::from_le(unsafe { ptr::read_unaligned(ctx.irqp_ptr as *const u32) }) != 0
    {
        return 0;
    }
    let host_ctx = unsafe { &*(ctx.syscall_host_data as *const NanocellSyscallHostCtx) };
    let regs = ctx.x_ptr as *mut u64;
    let nr = u64::from_le(unsafe { ptr::read_unaligned(regs.add(8)) });
    if nr != 63 && nr != 64 {
        return 0;
    }
    let fd = u64::from_le(unsafe { ptr::read_unaligned(regs.add(0)) });
    if fd >= MAX_DIRECT_FDS as u64 {
        return 0;
    }
    let slot = unsafe { (*host_ctx.direct_fds).load_slot(fd as usize) };
    let is_read = nr == 63;
    let req_perm = if is_read {
        DIRECT_FD_READ
    } else {
        DIRECT_FD_WRITE
    };
    if !slot.active || (slot.perms & req_perm) == 0 {
        return 0;
    }
    let buf_va = u64::from_le(unsafe { ptr::read_unaligned(regs.add(1)) });
    let count_u64 = u64::from_le(unsafe { ptr::read_unaligned(regs.add(2)) });
    if count_u64 == 0 {
        unsafe {
            ptr::write_unaligned(regs.add(0), 0u64.to_le());
        }
        return 1;
    }
    if count_u64 > 65536 {
        return 0;
    }
    let count = count_u64 as usize;
    let Some(buf_ptr) =
        (unsafe { nanocell_guest_slice_mut(ctx, buf_va, count, is_read, host_ctx.is_mem32) })
    else {
        return 0;
    };

    #[cfg(unix)]
    {
        let rc = if is_read {
            unsafe { posix_read(slot.host_fd, buf_ptr as *mut std::ffi::c_void, count) }
        } else {
            unsafe { posix_write(slot.host_fd, buf_ptr as *const std::ffi::c_void, count) }
        };
        if rc < 0 {
            return 0;
        }
        unsafe {
            ptr::write_unaligned(regs.add(0), (rc as u64).to_le());
        }
        1
    }
    #[cfg(not(unix))]
    {
        let _ = buf_ptr;
        0
    }
}

/// Immutable snapshot of all registered `KwirChainMeta` / `KwirDtlbMeta` / `KwirNonRoMeta`
/// offsets plus pre-validated relative end offsets and prepacked non-RO masks, published via
/// a single `Release` pointer store so `enter()` reads the entire configuration with ONE
/// `Acquire` load and ZERO redundant `checked_add`/`checked_mul` validations.
#[derive(Clone, Copy, Default)]
struct KwirChainSnapshot {
    chain: Option<KwirChainMeta>,
    /// `max(xfer_off + XFER_BYTES, cur_slot_off + 4, slot_ref_off + npool_max, grow_thresh_off + 4)`
    chain_core_max_end: Option<usize>,
    chain_ce_end: Option<usize>,
    chain_cur_end: Option<usize>,
    chain_hw_perm_end: Option<usize>,
    xfer_epoch_off: usize,
    xfer_epoch_end: Option<usize>,
    dtlb: Option<KwirDtlbMeta>,
    /// `max(tlb_r_off + dtlb_bytes, tlb_w_off + dtlb_bytes)` when `dtlb_len == SW_DTLB_LEN`.
    dtlb_max_end: Option<usize>,
    non_ro: Option<KwirNonRoMeta>,
    /// `tlb_x_off + xtlb_sets * 2 * sizeof_xtlb`
    non_ro_xtlb_end: Option<usize>,
    non_ro_xtlb_set_mask: u64,
    non_ro_block_op_tgen_off: u64,
    non_ro_xtlb_stride_gen: u64,
}

/// Owned heap pointer for retired `KwirChainSnapshot`s kept alive until
/// `AtomicKwirChainMeta` drops (`register_*` runs at most ~5 times per VM).
struct OwnedSnapshotPtr(*mut KwirChainSnapshot);

// SAFETY: `KwirChainSnapshot` is immutable once published via `AtomicPtr::store(..., Release)`,
// and `OwnedSnapshotPtr` is only mutated/dropped inside `Mutex<ChainMetaWriteState>` / `Drop`.
unsafe impl Send for OwnedSnapshotPtr {}

impl Drop for OwnedSnapshotPtr {
    fn drop(&mut self) {
        if !self.0.is_null() {
            // SAFETY: pointer originated from `Box::into_raw` and is dropped only when
            // `AtomicKwirChainMeta` itself is dropped (no concurrent readers remain).
            unsafe {
                drop(Box::from_raw(self.0));
            }
        }
    }
}

#[derive(Default)]
struct ChainMetaWriteState {
    reg1: bool,
    reg2: bool,
    raw_chain: KwirChainMeta,
    xfer_epoch_off: usize,
    dtlb: Option<KwirDtlbMeta>,
    non_ro: Option<KwirNonRoMeta>,
    retired: Vec<OwnedSnapshotPtr>,
}

/// Lock-free atomic container for `KwirChainMeta` + `KwirDtlbMeta` + `KwirNonRoMeta`
/// (written once on op 12/13/14/15/16, read with a single `Acquire` load on every `enter`).
struct AtomicKwirChainMeta {
    snapshot: AtomicPtr<KwirChainSnapshot>,
    chain_meta_gen: AtomicU64,
    write_lock: Mutex<ChainMetaWriteState>,
}

impl Default for AtomicKwirChainMeta {
    fn default() -> Self {
        Self {
            snapshot: AtomicPtr::new(ptr::null_mut()),
            chain_meta_gen: AtomicU64::new(0),
            write_lock: Mutex::new(ChainMetaWriteState::default()),
        }
    }
}

impl AtomicKwirChainMeta {
    fn publish_locked(&self, ws: &mut ChainMetaWriteState) {
        let chain = if ws.reg1 && ws.reg2 {
            let mut c = ws.raw_chain;
            c.xfer_epoch_off = ws.xfer_epoch_off;
            Some(c)
        } else {
            None
        };
        let chain_core_max_end = chain.and_then(|c| {
            let e1 = c.xfer_off.checked_add(XFER_BYTES)?;
            let e2 = c.cur_slot_off.checked_add(4)?;
            let e3 = c.slot_ref_off.checked_add(c.npool_max)?;
            let e4 = c.grow_thresh_off.checked_add(4)?;
            Some(e1.max(e2).max(e3).max(e4))
        });
        let chain_ce_end = chain.and_then(|c| c.cur_entry_off.checked_add(4));
        let chain_cur_end = chain.and_then(|c| c.cur_off.checked_add(8));
        let chain_hw_perm_end = chain
            .filter(|c| c.hw_perm_off != 0)
            .and_then(|c| c.hw_perm_off.checked_add(16));
        let xfer_epoch_end = (ws.xfer_epoch_off != 0)
            .then(|| ws.xfer_epoch_off.checked_add(8))
            .flatten();
        let dtlb_max_end = ws
            .dtlb
            .filter(|d| d.dtlb_len == SW_DTLB_LEN)
            .and_then(|d| {
                let bytes = d.dtlb_len.saturating_mul(16);
                let er = d.tlb_r_off.checked_add(bytes)?;
                let ew = d.tlb_w_off.checked_add(bytes)?;
                Some(er.max(ew))
            });
        let mut non_ro_xtlb_end = None;
        let mut non_ro_xtlb_set_mask = 0u64;
        let mut non_ro_block_op_tgen_off = 0u64;
        let mut non_ro_xtlb_stride_gen = 0u64;
        if let Some(nr) = ws.non_ro {
            non_ro_xtlb_end = nr
                .xtlb_sets
                .checked_mul(2)
                .and_then(|n| n.checked_mul(nr.sizeof_xtlb))
                .and_then(|xb| nr.tlb_x_off.checked_add(xb));
            non_ro_xtlb_set_mask = (nr.xtlb_sets - 1) as u64;
            non_ro_block_op_tgen_off =
                (nr.block_op_off as u64) | ((nr.block_tgen_off as u64) << 32);
            non_ro_xtlb_stride_gen =
                (nr.sizeof_xtlb as u64) | ((nr.xtlb_gen_off as u64) << 32);
        }
        let snap = KwirChainSnapshot {
            chain,
            chain_core_max_end,
            chain_ce_end,
            chain_cur_end,
            chain_hw_perm_end,
            xfer_epoch_off: ws.xfer_epoch_off,
            xfer_epoch_end,
            dtlb: ws.dtlb,
            dtlb_max_end,
            non_ro: ws.non_ro,
            non_ro_xtlb_end,
            non_ro_xtlb_set_mask,
            non_ro_block_op_tgen_off,
            non_ro_xtlb_stride_gen,
        };
        let raw = Box::into_raw(Box::new(snap));
        ws.retired.push(OwnedSnapshotPtr(raw));
        self.snapshot.store(raw, Ordering::Release);
        self.chain_meta_gen.fetch_add(1, Ordering::Release);
    }

    fn register_1(&self, a: u64, b: u64, c: u64) {
        let mut ws = lock_or_recover(&self.write_lock);
        ws.raw_chain.xfer_off = (a & 0xffff_ffff) as usize;
        ws.raw_chain.cur_slot_off = (a >> 32) as usize;
        ws.raw_chain.cur_entry_off = (b & 0xffff_ffff) as usize;
        ws.raw_chain.cur_off = (b >> 32) as usize;
        ws.raw_chain.slot_ref_off = (c & 0xffff_ffff) as usize;
        ws.raw_chain.grow_thresh_off = (c >> 32) as usize;
        ws.reg1 = true;
        self.publish_locked(&mut ws);
    }

    fn register_2(&self, a: u64, b: u64, _c: u64) {
        let mut ws = lock_or_recover(&self.write_lock);
        ws.raw_chain.hw_perm_off = (a & 0xffff_ffff) as usize;
        ws.raw_chain.block_hits_off = (a >> 32) as usize;
        ws.raw_chain.npool_max = (b & 0xffff_ffff) as usize;
        ws.raw_chain.chain_grow_shift = ((b >> 32) as u32).min(16);
        ws.reg2 = true;
        self.publish_locked(&mut ws);
    }

    fn register_3(&self, a: u64, b: u64, _c: u64) {
        let mut ws = lock_or_recover(&self.write_lock);
        ws.dtlb = Some(KwirDtlbMeta {
            tlb_r_off: (a & 0xffff_ffff) as usize,
            tlb_w_off: (a >> 32) as usize,
            is_mem32: (b & 0xffff_ffff) != 0,
            dtlb_len: (b >> 32) as usize,
        });
        self.publish_locked(&mut ws);
    }

    fn register_4(&self, a: u64, b: u64, c: u64) {
        let block_op_off = (a & 0xffff_ffff) as usize;
        let block_tgen_off = (a >> 32) as usize;
        let tlb_x_off = (b & 0xffff_ffff) as usize;
        let xtlb_sets = (b >> 32) as usize;
        let sizeof_block = (c & 0xffff) as usize;
        let sizeof_xtlb = ((c >> 16) & 0xffff) as usize;
        let xtlb_gen_off = ((c >> 32) & 0xffff) as usize;
        if xtlb_sets > 0
            && xtlb_sets.is_power_of_two()
            && sizeof_block > 0
            && sizeof_xtlb > 0
            && block_op_off
                .checked_add(4)
                .is_some_and(|e| e <= sizeof_block)
            && block_tgen_off
                .checked_add(8)
                .is_some_and(|e| e <= sizeof_block)
            && xtlb_gen_off
                .checked_add(8)
                .is_some_and(|e| e <= sizeof_xtlb)
        {
            let mut ws = lock_or_recover(&self.write_lock);
            ws.non_ro = Some(KwirNonRoMeta {
                block_op_off,
                block_tgen_off,
                tlb_x_off,
                xtlb_sets,
                sizeof_block,
                sizeof_xtlb,
                xtlb_gen_off,
            });
            self.publish_locked(&mut ws);
        }
    }

    fn register_xfer_epoch(&self, off: u64) {
        let mut ws = lock_or_recover(&self.write_lock);
        ws.xfer_epoch_off = usize::try_from(off).unwrap_or(0);
        self.publish_locked(&mut ws);
    }

    /// Load the latest immutable metadata snapshot with a single `Acquire` load.
    #[inline(always)]
    fn load_snapshot(&self) -> Option<&KwirChainSnapshot> {
        let ptr = self.snapshot.load(Ordering::Acquire);
        if ptr.is_null() {
            None
        } else {
            // SAFETY: `ptr` is an immutable `Box::into_raw` snapshot kept alive in
            // `self.write_lock.retired` until `self` drops.
            Some(unsafe { &*ptr })
        }
    }

    #[inline]
    fn has_non_ro(&self) -> bool {
        self.load_snapshot().is_some_and(|s| s.non_ro.is_some())
    }

    #[cfg(test)]
    #[inline]
    fn meta_gen(&self) -> u64 {
        self.chain_meta_gen.load(Ordering::Acquire)
    }
}

/// Compute region growth-threshold scale matching `jitcore.zig::growScale`.
#[inline]
fn kwir_grow_scale(wire_len: usize, n_members: u16) -> u16 {
    let kb = ((wire_len >> 10) as u32).max(1);
    let extra_shift: u32 = if n_members >= 16 {
        2
    } else if n_members >= 6 {
        1
    } else {
        0
    };
    (kb << extra_shift).min(u16::MAX as u32) as u16
}

/// Host-side dispatch metadata for a compiled native KWIR slot (hot-path subset).
#[derive(Debug, Clone, Copy, Default)]
struct NativeSlotMeta {
    func: usize,
    n_insn: u16,
    is_region: bool,
    has_side_exit: bool,
    no_budget: bool,
    has_mem: bool,
    is_hw_mmu: bool,
    ro_sealed: bool,
    #[cfg(test)]
    has_intra_loop: bool,
    grow_scale: u16,
    max_block_off: u32,
}

/// Lock-free per-slot entry in `KwirEngine`'s native dispatch table.
///
/// Write ordering: store `meta` + `max_block_off` + `known_entry_mask` (`Relaxed`), then publish
/// `func` (`Release`).
/// Invalidation ordering: store `func = 0` (`Release`), then clear `known_entry_mask` (`Relaxed`).
/// Read ordering: load `func` (`Acquire`); if non-zero, load `meta` + `max_block_off` (`Relaxed`).
struct AtomicNativeSlot {
    func: AtomicUsize,
    /// Monotonic generation stamped on `compile_and_register_slot` (preserved across
    /// Tier-0 -> Tier-1 hot-swaps of the same logical block, bumped on overwrite/free).
    slot_gen: AtomicU64,
    /// Packed flags + instruction count + `grow_scale`:
    /// - bits 0..16:  `n_insn` (`u16`)
    /// - bit 16:      `is_region`
    /// - bit 17:      `no_budget`
    /// - bit 18:      `has_mem`
    /// - bit 19:      `is_hw_mmu`
    /// - bit 20:      `ro_sealed`
    /// - bit 21:      `has_side_exit`
    /// - bits 32..48: `grow_scale` (`u16`)
    meta: AtomicU64,
    max_block_off: AtomicU32,
    /// Bitmask of `(slot, entry_m)` entries already recorded into `KwirCompilerState::known_targets`
    /// (bits `0..32` correspond to `entry_m` in `0..32`). Reset to `0` on `store()` and `clear()`.
    known_entry_mask: AtomicU32,
    /// Demand-driven Tier-1 promotion hit counter: initialized to `0` for Tier-1-eligible
    /// `v2` regions (when `tier1_hot_threshold() > 0`), or `TIER1_DONE_SENTINEL` when
    /// ineligible, already promoted/queued, or cleared.
    hot_hits: AtomicU32,
    /// Number of Hardware Guard Page traps (`SIGBUS`/`SIGSEGV`) recorded on this slot.
    /// Once it hits `GUARD_PAGE_TRAP_FALLBACK_THRESH` (16), the slot is automatically
    /// recompiled with `allow_guard_page = false` (`LoopPage` + cold SW D-TLB) so hot
    /// 4 KiB-only pages on 16 KiB hosts incur zero steady-state OS signal overhead.
    trap_faults: AtomicU32,
}

const GUARD_PAGE_TRAP_FALLBACK_THRESH: u32 = 16;

impl AtomicNativeSlot {
    #[inline]
    fn new() -> Self {
        Self {
            func: AtomicUsize::new(0),
            slot_gen: AtomicU64::new(0),
            meta: AtomicU64::new(0),
            max_block_off: AtomicU32::new(0),
            known_entry_mask: AtomicU32::new(0),
            hot_hits: AtomicU32::new(TIER1_DONE_SENTINEL),
            trap_faults: AtomicU32::new(0),
        }
    }

    #[inline]
    fn bump_trap_faults(&self) -> bool {
        let prev = self.trap_faults.fetch_add(1, Ordering::Relaxed);
        prev + 1 == GUARD_PAGE_TRAP_FALLBACK_THRESH
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn pack_meta(
        n_insn: u16,
        is_region: bool,
        has_side_exit: bool,
        no_budget: bool,
        has_mem: bool,
        is_hw_mmu: bool,
        ro_sealed: bool,
        has_intra_loop: bool,
        grow_scale: u16,
    ) -> u64 {
        u64::from(n_insn)
            | (u64::from(is_region) << 16)
            | (u64::from(no_budget) << 17)
            | (u64::from(has_mem) << 18)
            | (u64::from(is_hw_mmu) << 19)
            | (u64::from(ro_sealed) << 20)
            | (u64::from(has_side_exit) << 21)
            | (u64::from(has_intra_loop) << 22)
            | (u64::from(grow_scale) << 32)
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn store(
        &self,
        func: usize,
        slot_gen: u64,
        n_insn: u16,
        is_region: bool,
        has_side_exit: bool,
        no_budget: bool,
        has_mem: bool,
        is_hw_mmu: bool,
        ro_sealed: bool,
        has_intra_loop: bool,
        grow_scale: u16,
        max_block_off: u32,
        eligible_tier1: bool,
    ) {
        self.meta.store(
            Self::pack_meta(
                n_insn,
                is_region,
                has_side_exit,
                no_budget,
                has_mem,
                is_hw_mmu,
                ro_sealed,
                has_intra_loop,
                grow_scale,
            ),
            Ordering::Relaxed,
        );
        self.max_block_off.store(max_block_off, Ordering::Relaxed);
        self.known_entry_mask.store(0, Ordering::Relaxed);
        self.hot_hits.store(
            if eligible_tier1 {
                0
            } else {
                TIER1_DONE_SENTINEL
            },
            Ordering::Relaxed,
        );
        self.slot_gen.store(slot_gen, Ordering::Relaxed);
        self.trap_faults.store(0, Ordering::Relaxed);
        self.func.store(func, Ordering::Release);
    }

    #[inline]
    fn clear(&self) {
        self.func.store(0, Ordering::Release);
        self.known_entry_mask.store(0, Ordering::Relaxed);
        self.hot_hits.store(TIER1_DONE_SENTINEL, Ordering::Relaxed);
        self.trap_faults.store(0, Ordering::Relaxed);
    }

    /// Bump per-slot hotness counter using a single relaxed load + store on the
    /// hot path (no RMW) and claim Tier-1 promotion via CAS once `eff_thresh` is hit.
    /// Looping `v2` regions (`has_intra_loop`, bit 22) promote at `thresh` (128);
    /// non-looping DAG regions require `4 × thresh` (512) to prevent cold-DAG Tier-1 storms.
    #[inline(always)]
    fn bump_hot_hits(&self, thresh: u32, can_claim: bool) -> bool {
        let h = self.hot_hits.load(Ordering::Relaxed);
        if h == TIER1_DONE_SENTINEL {
            return false;
        }
        let eff_thresh = if (self.meta.load(Ordering::Relaxed) & (1 << 22)) != 0 {
            thresh
        } else {
            thresh.saturating_mul(4).min(TIER1_DONE_SENTINEL - 1)
        };
        if h < eff_thresh {
            let next_h = h + 1;
            if next_h >= eff_thresh {
                if can_claim
                    && self
                        .hot_hits
                        .compare_exchange(
                            h,
                            TIER1_DONE_SENTINEL,
                            Ordering::Relaxed,
                            Ordering::Relaxed,
                        )
                        .is_ok()
                {
                    return true;
                }
            } else {
                self.hot_hits.store(next_h, Ordering::Relaxed);
            }
        }
        false
    }

    #[inline]
    fn load(&self) -> NativeSlotMeta {
        let func = self.func.load(Ordering::Acquire);
        if func == 0 {
            return NativeSlotMeta::default();
        }
        let packed = self.meta.load(Ordering::Relaxed);
        NativeSlotMeta {
            func,
            n_insn: (packed & 0xffff) as u16,
            is_region: (packed & (1 << 16)) != 0,
            has_side_exit: (packed & (1 << 21)) != 0,
            no_budget: (packed & (1 << 17)) != 0,
            has_mem: (packed & (1 << 18)) != 0,
            is_hw_mmu: (packed & (1 << 19)) != 0,
            ro_sealed: (packed & (1 << 20)) != 0,
            #[cfg(test)]
            has_intra_loop: (packed & (1 << 22)) != 0,
            grow_scale: ((packed >> 32) & 0xffff) as u16,
            max_block_off: self.max_block_off.load(Ordering::Relaxed),
        }
    }
}

/// Wrapper for `NativeJitCompiler` stored behind `Mutex<KwirCompilerState>`.
///
/// SAFETY: All mutation and compilation occurs strictly while holding `KwirEngine::compiler`
/// (`Mutex`), and emitted machine-code pointers + `TailLink` slots live inside stable-address
/// mmap slabs owned by `NativeJitCompiler` for the lifetime of `KwirEngine`.
struct SendNativeCompiler(NativeJitCompiler);
unsafe impl Send for SendNativeCompiler {}

type KwirCacheBucket = Vec<(Box<[u8]>, CompiledNativeBlock)>;

#[derive(Clone, Copy)]
enum CachedDiskKey {
    /// Not yet computed (e.g., in-memory `st.cache` hit or disk cache disabled at Tier-0).
    Unknown,
    /// Already computed at Tier-0: either ineligible (`None`) or `(canon_sha256, pc_base)`.
    Known(Option<([u8; 32], u64)>),
}

struct KwirCompilerState {
    compiler: Option<SendNativeCompiler>,
    /// Cached ISA/ABI/tuning fingerprint from `NativeJitCompiler::isa_abi_fingerprint()`
    /// used as the `<isa_abi_tag>` directory segment for `.kwbin` disk persistence.
    isa_abi_tag: Option<String>,
    /// Bounded per-vCPU content-addressed KWIR compile deduplication cache with FIFO eviction.
    cache: FxHashMap<u64, KwirCacheBucket>,
    cache_order: VecDeque<(u64, usize)>,
    cache_bytes: usize,
    cache_max_bytes: usize,
    /// Reference counts `(refcount, code_len)` across `cache`, active `native_slots`, and
    /// `KwirBlockLease`s (shared across `KwirSlot` and all synced task `Store` `Func::wrap`
    /// closures). `NativeJitCompiler::free_block` is called ONLY when refcount hits 0 (zero UAF).
    native_block_refs: FxHashMap<usize, (u32, usize)>,
    /// Function address currently retained by each installed Wasm table `slot`.
    slot_funcs: FxHashMap<u32, usize>,
    /// Monotonic generation counter and per-slot active generation so stale
    /// background Tier-1 jobs for evicted/overwritten slots are discarded cleanly.
    next_slot_gen: u64,
    slot_gen: FxHashMap<u32, u64>,
    /// Tier-0 function addresses currently queued/compiling on the Tier-1 worker.
    tier1_in_flight: FxHashSet<usize>,
    /// Function addresses already compiled at Tier-1 `speed` (skip re-enqueueing).
    tier1_promoted_fns: FxHashSet<usize>,
    /// Deferred Tier-1 metadata `(wire_hash, template_blk, cached_disk_key)` for hotness-gated
    /// slots (reuses `wire_bytes` already stored in `cache` and avoids recomputing
    /// `canonical_kwir_disk_key` on Tier-1 promotion).
    slot_tier1_meta: FxHashMap<u32, (u64, CompiledNativeBlock, CachedDiskKey)>,
    /// Per-slot outgoing `TailLink` ranges `(link_start, link_end)` cleared on overwrite/free.
    slot_link_ranges: FxHashMap<u32, (u32, u32)>,
    /// Outgoing `TailLink` pointers owned by each caller `slot` -> `Vec<(target_slot, link_ptr)>`,
    /// removed from `slot_incoming_links[target_slot]` in O(outgoing) on `unlink_slot_locked`
    /// before the caller's `TailLinkPool` range can be recycled.
    slot_outgoing_targets: FxHashMap<u32, Vec<(u32, usize)>>,
    /// Incoming direct-tail-call `TailLink` pointers targeting each Wasm table `slot` (`tidx`),
    /// cleared in O(incoming) on SMC / eviction (`free_slot` / slot overwrite).
    slot_incoming_links: FxHashMap<u32, FxHashSet<usize>>,
    /// Known live `ro_sealed` `v1`/`v2` targets (`pc -> (tidx, func, entry_m, eff_ninsn, slot_word)`)
    /// populated lazily from resolved `xfer` transitions so newly compiled blocks/regions
    /// can pre-link static `TailLink` edges immediately at compile time.
    known_targets: FxHashMap<u64, (u32, usize, u32, u32, u32)>,
    /// Reverse index `slot -> Vec<pc>` for O(1) SMC cleanup of `known_targets`.
    slot_known_pcs: FxHashMap<u32, Vec<u64>>,
    /// Wire hashes that hit >= `GUARD_PAGE_TRAP_FALLBACK_THRESH` hardware traps
    /// (e.g. hot 4 KiB-only pages on 16 KiB Apple Silicon) and should stay on
    /// software `LoopPage` + cold SW D-TLB instead of Hardware Guard Pages.
    no_guard_page_hashes: FxHashSet<u64>,
}

impl Default for KwirCompilerState {
    fn default() -> Self {
        Self {
            compiler: None,
            isa_abi_tag: None,
            cache: FxHashMap::default(),
            cache_order: VecDeque::new(),
            cache_bytes: 0,
            cache_max_bytes: MAX_KWIR_CACHE_BYTES,
            native_block_refs: FxHashMap::default(),
            slot_funcs: FxHashMap::default(),
            next_slot_gen: 1,
            slot_gen: FxHashMap::default(),
            tier1_in_flight: FxHashSet::default(),
            tier1_promoted_fns: FxHashSet::default(),
            slot_tier1_meta: FxHashMap::default(),
            slot_link_ranges: FxHashMap::default(),
            slot_outgoing_targets: FxHashMap::default(),
            slot_incoming_links: FxHashMap::default(),
            known_targets: FxHashMap::default(),
            slot_known_pcs: FxHashMap::default(),
            no_guard_page_hashes: FxHashSet::default(),
        }
    }
}

impl KwirCompilerState {
    fn alloc_slot_gen(&mut self) -> u64 {
        let g = self.next_slot_gen;
        self.next_slot_gen = self.next_slot_gen.wrapping_add(1).max(1);
        g
    }

    fn retain_native_block(&mut self, func: usize, code_len: usize) {
        if func == 0 {
            return;
        }
        let entry = self.native_block_refs.entry(func).or_insert((0, code_len));
        entry.0 = entry.0.saturating_add(1);
    }

    fn release_native_block(&mut self, func: usize) {
        if func == 0 {
            return;
        }
        let mut free_len = None;
        if let Some(entry) = self.native_block_refs.get_mut(&func) {
            if entry.0 <= 1 {
                free_len = Some(entry.1);
            } else {
                entry.0 -= 1;
            }
        }
        if let Some(code_len) = free_len {
            self.native_block_refs.remove(&func);
            self.tier1_in_flight.remove(&func);
            self.tier1_promoted_fns.remove(&func);
            if KWIR_STATS_MAPS.get().is_some() {
                stats_remove_freed_fn(func);
            }
            if let Some(ref mut c) = self.compiler {
                let fn_ptr = unsafe { std::mem::transmute::<usize, NativeBlockFn>(func) };
                c.0.free_block(fn_ptr, code_len);
            }
        }
    }

    fn unlink_slot_locked(&mut self, slot: u32) {
        self.slot_gen.remove(&slot);
        self.slot_tier1_meta.remove(&slot);
        if let Some(pcs) = self.slot_known_pcs.remove(&slot) {
            for pc in pcs {
                if self.known_targets.get(&pc).is_some_and(|&(t, ..)| t == slot) {
                    self.known_targets.remove(&pc);
                }
            }
        }
        // Remove all outgoing `TailLink` pointers owned by `slot`'s `TailLinkPool` range
        // from each target's `slot_incoming_links` before `slot`'s pool range can be recycled.
        if let Some(outgoing) = self.slot_outgoing_targets.remove(&slot) {
            for (target_slot, lptr) in outgoing {
                if let Some(inc) = self.slot_incoming_links.get_mut(&target_slot) {
                    inc.remove(&lptr);
                    if inc.is_empty() {
                        self.slot_incoming_links.remove(&target_slot);
                    }
                }
            }
        }
        let old_fn = self.slot_funcs.remove(&slot);
        if let Some(links) = self.slot_incoming_links.remove(&slot) {
            for lptr in links {
                // SAFETY: `lptr` points into either `NativeJitCompiler::tail_links` or
                // `KwirEngine::native_xfer`, both of which have stable addresses for the
                // lifetime of `KwirEngine`, and `target_fn` is field 0 of `#[repr(C)] TailLink`.
                // Verify both `slot_word >> 16 == slot` AND `old_fn` before clearing so a
                // recycled `TailLinkPool` slot or colliding `native_xfer` entry belonging to
                // another slot is never clobbered.
                unsafe {
                    let link = lptr as *mut TailLink;
                    let sw = u32::from_le(ptr::read(&raw const (*link).slot_word) as u32);
                    if (sw >> 16) != slot {
                        continue;
                    }
                    let fn_ptr = &raw mut (*link).target_fn;
                    let atomic = AtomicUsize::from_ptr(fn_ptr);
                    if let Some(ofn) = old_fn {
                        let _ = atomic.compare_exchange(
                            ofn,
                            0,
                            Ordering::AcqRel,
                            Ordering::Acquire,
                        );
                    } else {
                        atomic.store(0, Ordering::Release);
                    }
                }
            }
        }
        if let Some((ls, le)) = self.slot_link_ranges.remove(&slot)
            && ls < le
            && let Some(ref mut c) = self.compiler
        {
            c.0.clear_link_range(ls, le);
        }
        if let Some(ofn) = old_fn {
            self.release_native_block(ofn);
        }
    }
}

/// RAII lease pinning a compiled native block in `NativeCodeArena` across `KwirSlot` and
/// every task `Store`'s `Func::wrap` closure so `free_block` never causes a UAF across
/// cooperative multi-`Store` fibers.
pub(crate) struct KwirBlockLease {
    engine: Arc<KwirEngine>,
    func: usize,
    slot: u32,
    slot_gen: u64,
    grow_scale: u16,
}

impl Drop for KwirBlockLease {
    fn drop(&mut self) {
        let mut st = lock_or_recover(&self.engine.compiler);
        st.release_native_block(self.func);
    }
}

/// Compilation output returned by [`KwirEngine::compile_and_register_slot`].
pub(crate) struct KwirCompiledResult {
    pub(crate) block: CompiledNativeBlock,
    pub(crate) tail_entry: TailEntryTrampoline,
    pub(crate) cache_hit: bool,
    #[allow(dead_code)]
    pub(crate) disk_hit: bool,
    pub(crate) lease: Arc<KwirBlockLease>,
}

/// Slot binding stored inside `JitSlotTarget::Kwir` for zero-`Instance` multi-`Store` sync.
pub(crate) struct KwirSlot {
    pub(crate) engine: Arc<KwirEngine>,
    pub(crate) memory: SharedMemory,
    pub(crate) guest_va: Option<SharedMemory>,
    pub(crate) block: CompiledNativeBlock,
    pub(crate) tail_entry: TailEntryTrampoline,
    pub(crate) lease: Arc<KwirBlockLease>,
}

/// Number of direct-mapped buckets in `NativeXferTable`'s lock-free collision streak tracker.
const NATIVE_XFER_COLLIDE_SLOTS: usize = 64;
/// Consecutive `native_xfer` collisions on the same `(set, pc)` required before evicting a
/// round-robin victim way. Protects against 1..7-shot cold PCs while unblocking genuinely hot
/// colliding PCs from permanent fill-once lockout.
const NATIVE_XFER_EVICT_STREAK: u8 = 8;

/// Stable-address heap-allocated per-vCPU set-associative `TailLink` hash
/// table (`512 sets x 4 ways = NATIVE_XFER_LEN * 32 B = 64 KiB`) probed by
/// compiled native code on megamorphic 2-way PIC misses (`BR xReg`) so indirect
/// dispatch stays in native machine code without returning to the host.
///
/// SAFETY: `target_fn` is published/invalidated atomically (`Release`/`Acquire`);
/// metadata fields (`target_pc`, `entry_and_ninsn`, `slot_word`) are written only
/// after storing `target_fn = 0` on the owning vCPU thread. The backing slice is
/// initialized once inside `OnceLock` and stays at a fixed address for the entire
/// lifetime of `KwirEngine`.
struct NativeXferTable {
    entries: Box<[UnsafeCell<TailLink>]>,
    /// Round-robin victim way selector when a hot colliding PC reaches `NATIVE_XFER_EVICT_STREAK`.
    evict_rr: AtomicUsize,
    /// Direct-mapped `(set & 63)` collision PC tracker.
    collide_pc: [AtomicU64; NATIVE_XFER_COLLIDE_SLOTS],
    /// Direct-mapped `(set & 63)` consecutive collision streak counter.
    collide_cnt: [AtomicU8; NATIVE_XFER_COLLIDE_SLOTS],
}

unsafe impl Send for NativeXferTable {}
unsafe impl Sync for NativeXferTable {}

impl NativeXferTable {
    fn new() -> Self {
        let entries: Vec<UnsafeCell<TailLink>> = (0..NATIVE_XFER_LEN)
            .map(|_| UnsafeCell::new(TailLink::default()))
            .collect();
        Self {
            entries: entries.into_boxed_slice(),
            evict_rr: AtomicUsize::new(0),
            collide_pc: std::array::from_fn(|_| AtomicU64::new(0)),
            collide_cnt: std::array::from_fn(|_| AtomicU8::new(0)),
        }
    }

    #[inline]
    fn as_ptr(&self) -> *const TailLink {
        UnsafeCell::raw_get(self.entries.as_ptr()) as *const TailLink
    }

    #[inline]
    fn as_mut_ptr(&self) -> *mut TailLink {
        UnsafeCell::raw_get(self.entries.as_ptr())
    }

    /// Record a full-set `native_xfer` collision for `(set, npc)`.
    /// Returns `Some(victim_way)` once `npc` reaches `NATIVE_XFER_EVICT_STREAK` (8)
    /// consecutive collisions in `set & 63`, resetting the streak to `0`.
    #[inline]
    fn record_collision(&self, set: usize, npc: u64) -> Option<usize> {
        let idx = set & (NATIVE_XFER_COLLIDE_SLOTS - 1);
        let prev_pc = self.collide_pc[idx].load(Ordering::Relaxed);
        if prev_pc == npc {
            let cnt = self.collide_cnt[idx].load(Ordering::Relaxed).saturating_add(1);
            if cnt >= NATIVE_XFER_EVICT_STREAK {
                self.collide_cnt[idx].store(0, Ordering::Relaxed);
                let way = self.evict_rr.fetch_add(1, Ordering::Relaxed) % NATIVE_XFER_WAYS;
                return Some(way);
            }
            self.collide_cnt[idx].store(cnt, Ordering::Relaxed);
        } else {
            self.collide_pc[idx].store(npc, Ordering::Relaxed);
            self.collide_cnt[idx].store(1, Ordering::Relaxed);
        }
        None
    }

    fn clear_collisions(&self) {
        for i in 0..NATIVE_XFER_COLLIDE_SLOTS {
            self.collide_pc[i].store(0, Ordering::Relaxed);
            self.collide_cnt[i].store(0, Ordering::Relaxed);
        }
    }
}

/// Per-vCPU Phase 2 KWIR native JIT engine.
///
/// Lazily initializes `NativeJitCompiler`, the lock-free `AtomicNativeSlot` table, and the
/// 64 KiB set-associative `native_xfer` `TailLink` table on the first `KWIR` compile so non-KWIR
/// runs incur zero heap allocation and zero executable `mmap`.
pub(crate) struct KwirEngine {
    engine_id: u64,
    chain: AtomicKwirChainMeta,
    direct_fds: DirectFdTable,
    has_live_slots: AtomicBool,
    has_any_links: AtomicBool,
    has_linked_hw_mmu: AtomicBool,
    has_linked_sw_dtlb: AtomicBool,
    /// Packed mirror of `(has_linked_hw_mmu as u8) | ((has_linked_sw_dtlb as u8) << 1)`
    /// (also mirrored into `enter_state_word` bits 1..=2 for single-load `enter()`).
    linked_mmu_bits: AtomicU8,
    no_grow: AtomicBool,
    last_xfer_epoch: AtomicU64,
    has_ready_tier1: AtomicBool,
    ready_queue: Mutex<Vec<ReadySpeedBlock>>,
    cold_sw_probe_fn: AtomicUsize,
    cold_sw_straddle_fn: AtomicUsize,
    slots: OnceLock<Box<[AtomicNativeSlot]>>,
    native_xfer: OnceLock<NativeXferTable>,
    compiler: Mutex<KwirCompilerState>,
}

/// Thread-local cached `NativeCtx` template + validated chain pointers for steady-state
/// `enter()` calls (eliminates `chain.load_snapshot()`, bounds `checked_add`, and offset
/// pointer arithmetic on ~99.99% of enters).
struct EnterCtxCache {
    engine_id: u64,
    cpu_guest_addr: u64,
    data_ptr: usize,
    data_len: usize,
    state_word: u64,
    hw_perm_off: u32,
    probe_hw_mmu: bool,
    gva_ptr: usize,
    gva_len: u64,
    eff_ce_off: usize,
    eff_cur_off: usize,
    eff_hw_perm_off: usize,
    eff_hw_perm_end: Option<usize>,
    xfer_epoch_off: usize,
    xfer_epoch_valid: bool,
    chain: KwirChainMeta,
    is_mem32: bool,
    non_ro_sizeof_block: usize,
    xfer_ptr: *const u8,
    grow_thresh_ptr: *const u32,
    ctx_template: NativeCtx,
}

impl EnterCtxCache {
    fn empty() -> Self {
        Self {
            engine_id: 0,
            cpu_guest_addr: 0,
            data_ptr: 0,
            data_len: 0,
            state_word: 0,
            hw_perm_off: 0,
            probe_hw_mmu: false,
            gva_ptr: 0,
            gva_len: 0,
            eff_ce_off: 0,
            eff_cur_off: 0,
            eff_hw_perm_off: 0,
            eff_hw_perm_end: None,
            xfer_epoch_off: 0,
            xfer_epoch_valid: false,
            chain: KwirChainMeta::default(),
            is_mem32: true,
            non_ro_sizeof_block: 0,
            xfer_ptr: ptr::null(),
            grow_thresh_ptr: ptr::null(),
            ctx_template: NativeCtx::default(),
        }
    }
}

struct EnterCtxHit {
    ctx: NativeCtx,
    xfer_epoch_off: usize,
    xfer_epoch_valid: bool,
    eff_hw_perm_off: usize,
    eff_hw_perm_end: Option<usize>,
    chain: KwirChainMeta,
    is_mem32: bool,
    non_ro_sizeof_block: usize,
    xfer_ptr: *const u8,
    grow_thresh_ptr: *const u32,
}

thread_local! {
    static ENTER_CTX_CACHE: RefCell<EnterCtxCache> = RefCell::new(EnterCtxCache::empty());
}

#[inline(always)]
fn clone_native_ctx_template(src: &NativeCtx) -> NativeCtx {
    // SAFETY: `NativeCtx` is `#[repr(C)]` containing only plain scalars, raw pointers,
    // and `MaybeUninit<TailLink>` with no `Drop` impl, so bitwise copy is sound.
    unsafe { ptr::read(src as *const NativeCtx) }
}

/// Live-read and validate `hw_perm_base` + `hw_va_limit` from `Cpu` in guest `mem0`.
#[inline(always)]
unsafe fn read_hw_perm_live(
    data_ptr: *mut u8,
    data_len: usize,
    cpu_base_ptr: *mut u8,
    cpu_rem_len: usize,
    gva_len: u64,
    eff_hw_perm_off: usize,
    eff_hw_perm_end: Option<usize>,
) -> (*const u8, u64) {
    if gva_len >= (1u64 << 32) && eff_hw_perm_end.is_some_and(|e| e <= cpu_rem_len) {
        let meta_ptr = unsafe { cpu_base_ptr.add(eff_hw_perm_off) };
        let perm_base =
            unsafe { u64::from_le(ptr::read_unaligned(meta_ptr as *const u64)) } as usize;
        let va_lim = unsafe { u64::from_le(ptr::read_unaligned(meta_ptr.add(8) as *const u64)) };
        if perm_base != 0
            && va_lim == (1u64 << 32)
            && perm_base
                .checked_add(HW_PERM_FULL_BYTES)
                .is_some_and(|pe| pe <= data_len)
        {
            return (unsafe { data_ptr.add(perm_base) as *const u8 }, va_lim);
        }
    }
    (ptr::null(), 0)
}

impl Drop for KwirEngine {
    fn drop(&mut self) {
        if let Some(maps_lock) = KWIR_STATS_MAPS.get() {
            let st = lock_or_recover(&self.compiler);
            if !st.native_block_refs.is_empty() {
                let mut maps = lock_or_recover(maps_lock);
                for &func in st.native_block_refs.keys() {
                    maps.fn_wire_meta.remove(&func);
                }
            }
        }
    }
}

impl KwirEngine {
    pub(crate) fn new() -> Arc<Self> {
        init_kwir_stats_from_env_once();
        let engine_id = NEXT_KWIR_ENGINE_ID.fetch_add(1, Ordering::Relaxed);
        Arc::new(Self {
            engine_id,
            chain: AtomicKwirChainMeta::default(),
            direct_fds: DirectFdTable::new(),
            has_live_slots: AtomicBool::new(false),
            has_any_links: AtomicBool::new(false),
            has_linked_hw_mmu: AtomicBool::new(false),
            has_linked_sw_dtlb: AtomicBool::new(false),
            linked_mmu_bits: AtomicU8::new(0),
            no_grow: AtomicBool::new(super::no_grow_enabled_for_ir_wire(true)),
            last_xfer_epoch: AtomicU64::new(0),
            has_ready_tier1: AtomicBool::new(false),
            ready_queue: Mutex::new(Vec::new()),
            cold_sw_probe_fn: AtomicUsize::new(0),
            cold_sw_straddle_fn: AtomicUsize::new(0),
            slots: OnceLock::new(),
            native_xfer: OnceLock::new(),
            compiler: Mutex::new(KwirCompilerState::default()),
        })
    }

    #[inline(always)]
    fn enter_state_word(&self) -> &AtomicU64 {
        &self.direct_fds.enter_state_word
    }

    #[inline]
    fn set_has_ready_tier1(&self, ready: bool) {
        self.has_ready_tier1.store(ready, Ordering::Release);
        if ready {
            self.enter_state_word()
                .fetch_or(ENTER_STATE_HAS_READY_TIER1, Ordering::Release);
        } else {
            self.enter_state_word()
                .fetch_and(!ENTER_STATE_HAS_READY_TIER1, Ordering::Release);
        }
    }

    #[inline]
    fn bump_enter_state_chain_gen(&self) {
        let _ = self.enter_state_word().try_update(
            Ordering::Release,
            Ordering::Relaxed,
            |old| {
                let next_gen = ((old >> ENTER_STATE_CHAIN_GEN_SHIFT) & ENTER_STATE_CHAIN_GEN_MASK)
                    .wrapping_add(1)
                    & ENTER_STATE_CHAIN_GEN_MASK;
                Some(
                    (old & !(ENTER_STATE_CHAIN_GEN_MASK << ENTER_STATE_CHAIN_GEN_SHIFT))
                        | (next_gen << ENTER_STATE_CHAIN_GEN_SHIFT),
                )
            },
        );
    }

    #[inline]
    fn mark_enter_state_runtime_ready(&self) {
        if (self.enter_state_word().load(Ordering::Relaxed) & ENTER_STATE_RUNTIME_READY) == 0 {
            self.enter_state_word()
                .fetch_or(ENTER_STATE_RUNTIME_READY, Ordering::Release);
        }
    }

    /// Synchronize whether `CAP_NO_GROW` is advertised to `jitcore.zig` (when `true`,
    /// every compiled KWIR slot is installed `page_closed` so compile-time `prelink_range`
    /// can safely pre-link all static `TailLink`s and cross-region RAS `ret_link`s).
    #[inline]
    pub(crate) fn set_no_grow(&self, enabled: bool) {
        self.no_grow.store(enabled, Ordering::Release);
        self.bump_enter_state_chain_gen();
    }

    #[inline]
    fn note_linked_target_mmu(&self, has_mem: bool, is_hw_mmu: bool) {
        if has_mem {
            let bit = if is_hw_mmu { 1u8 } else { 2u8 };
            if (self.linked_mmu_bits.load(Ordering::Relaxed) & bit) == 0 {
                if is_hw_mmu {
                    self.has_linked_hw_mmu.store(true, Ordering::Release);
                } else {
                    self.has_linked_sw_dtlb.store(true, Ordering::Release);
                }
                self.linked_mmu_bits.fetch_or(bit, Ordering::Release);
                self.enter_state_word()
                    .fetch_or(u64::from(bit) << 1, Ordering::Release);
            }
        }
    }

    /// Atomically invalidate ALL live `TailLink` ranges, `native_xfer` entries,
    /// incoming/outgoing link trackers, `known_targets`, `known_entry_mask` on active
    /// slots, and linked-MMU flags while keeping `last_xfer_epoch` intact.
    pub(crate) fn invalidate_all_links(&self) {
        if !self.has_live_slots.load(Ordering::Acquire) {
            return;
        }
        if !self.has_any_links.load(Ordering::Acquire)
            && self.linked_mmu_bits.load(Ordering::Acquire) == 0
        {
            return;
        }
        let mut st = lock_or_recover(&self.compiler);
        let KwirCompilerState {
            compiler,
            slot_link_ranges,
            slot_incoming_links,
            slot_outgoing_targets,
            known_targets,
            slot_known_pcs,
            slot_funcs,
            ..
        } = &mut *st;
        if let Some(c) = compiler {
            for &(ls, le) in slot_link_ranges.values() {
                if ls < le {
                    c.0.clear_link_range(ls, le);
                }
            }
        }
        if let Some(nx) = self.native_xfer.get() {
            let base = nx.as_mut_ptr();
            for i in 0..NATIVE_XFER_LEN {
                unsafe {
                    let fn_ptr = &raw mut (*base.add(i)).target_fn;
                    AtomicUsize::from_ptr(fn_ptr).store(0, Ordering::Release);
                }
            }
            nx.clear_collisions();
        }
        slot_incoming_links.clear();
        slot_outgoing_targets.clear();
        known_targets.clear();
        slot_known_pcs.clear();
        if let Some(slots) = self.slots.get() {
            for &slot in slot_funcs.keys() {
                if let Some(cell) = slots.get(slot as usize) {
                    cell.known_entry_mask.store(0, Ordering::Relaxed);
                }
            }
        }
        self.has_linked_hw_mmu.store(false, Ordering::Release);
        self.has_linked_sw_dtlb.store(false, Ordering::Release);
        self.linked_mmu_bits.store(0, Ordering::Release);
        self.enter_state_word().fetch_and(
            !(ENTER_STATE_LINKED_HW_MMU | ENTER_STATE_LINKED_SW_DTLB),
            Ordering::Release,
        );
        self.has_any_links.store(false, Ordering::Release);
    }

    #[cold]
    #[inline(never)]
    fn sync_xfer_epoch(&self, cur_epoch: u64) {
        self.invalidate_all_links();
        self.last_xfer_epoch.store(cur_epoch, Ordering::Release);
        let encoded = cur_epoch.min(ENTER_STATE_XFER_EPOCH_SATURATED);
        let _ = self.enter_state_word().try_update(
            Ordering::Release,
            Ordering::Relaxed,
            |old| {
                Some(
                    (old & !(ENTER_STATE_XFER_EPOCH_MASK << ENTER_STATE_XFER_EPOCH_SHIFT))
                        | (encoded << ENTER_STATE_XFER_EPOCH_SHIFT),
                )
            },
        );
    }

    #[inline]
    fn ensure_native_xfer(&self) -> &NativeXferTable {
        self.native_xfer.get_or_init(NativeXferTable::new)
    }

    #[inline]
    fn native_xfer_ptr(&self) -> *const TailLink {
        self.native_xfer
            .get()
            .map_or(ptr::null(), NativeXferTable::as_ptr)
    }

    #[cfg(test)]
    #[inline]
    fn native_xfer_mut_ptr(&self) -> *mut TailLink {
        self.native_xfer
            .get()
            .map_or(ptr::null_mut(), NativeXferTable::as_mut_ptr)
    }

    /// Access the lock-free Direct FD fast-path table (starts empty until
    /// `kernel.wasm` explicitly registers safe non-blocking host FDs).
    #[allow(dead_code)]
    pub(crate) fn direct_fds(&self) -> &DirectFdTable {
        &self.direct_fds
    }

    /// Drain completed Tier-1 `speed` blocks produced by the background worker and
    /// atomically hot-swap them into `slots[slot]`, `st.cache`, live incoming
    /// `TailLink`s, and `st.known_targets`.
    fn drain_ready_tier1(&self) {
        let ready = {
            let mut q = lock_or_recover(&self.ready_queue);
            let items = std::mem::take(&mut *q);
            self.set_has_ready_tier1(false);
            items
        };
        if ready.is_empty() {
            return;
        }

        let mut pending_disk_persists: Vec<(String, [u8; 32], RelocatableKwirArtifact)> =
            Vec::new();
        {
            let mut st = lock_or_recover(&self.compiler);

            // Phase 1: Filter stale jobs and batch-install all ready Tier-1 native code
            // inside a single arena write batch (one W^X transition + icache flush).
            let mut to_install = Vec::with_capacity(ready.len());
            for job in ready {
                st.tier1_in_flight.remove(&job.old_fn);
                let is_current = st.slot_gen.get(&job.slot) == Some(&job.slot_gen)
                    && st.slot_funcs.get(&job.slot) == Some(&job.old_fn);
                if !is_current || st.compiler.is_none() {
                    st.release_native_block(job.old_fn);
                    continue;
                }
                to_install.push(job);
            }

            let mut installed = Vec::with_capacity(to_install.len());
            let mut failed_old_fns = Vec::new();
            if !to_install.is_empty()
                && let Some(ref mut c) = st.compiler
            {
                c.0.with_write_batch(|compiler| {
                    for job in to_install {
                        let (install_res, persist_item) = match job.code {
                            ReadySpeedCode::Raw(code) => (
                                compiler.install_precompiled_code(&code, job.template_blk),
                                None,
                            ),
                            ReadySpeedCode::Relocatable {
                                artifact,
                                pc_base,
                                disk_persist,
                            } => {
                                let res = compiler
                                    .install_relocatable_artifact_with_existing_links_at(
                                        &artifact,
                                        job.template_blk,
                                        pc_base,
                                    );
                                let persist = disk_persist
                                    .map(|(isa_abi_tag, canon_sha256)| {
                                        (isa_abi_tag, canon_sha256, artifact)
                                    });
                                (res, persist)
                            }
                        };
                        match install_res {
                            Ok(new_blk) => {
                                if let Some(item) = persist_item {
                                    pending_disk_persists.push(item);
                                }
                                installed.push((
                                    job.slot,
                                    job.slot_gen,
                                    job.old_fn,
                                    job.wire_hash,
                                    job.wire_bytes_len,
                                    new_blk,
                                ));
                            }
                            Err(_) => {
                                failed_old_fns.push(job.old_fn);
                            }
                        }
                    }
                });
            }
            for old_fn in failed_old_fns {
                st.release_native_block(old_fn);
            }

            // Phase 2: Now that `with_write_batch` has restored RX permissions and flushed
            // icache, atomically publish each upgraded `new_fn` into `slots`, `st.cache`,
            // live incoming `TailLink`s, and `st.known_targets`.
            for (slot, slot_gen, old_fn, wire_hash, wire_bytes_len, new_blk) in installed {
                let new_fn = new_blk.func as usize;
                st.tier1_promoted_fns.insert(new_fn);
                if kwir_stats_enabled() {
                    stats_record_tier1_promotion(old_fn, new_fn);
                }
                // Retain `new_fn` for `slot` before releasing `old_fn`'s slot ref.
                st.retain_native_block(new_fn, new_blk.code_len);

                if let Some(slots) = self.slots.get()
                    && let Some(cell) = slots.get(slot as usize)
                {
                    let grow_scale = kwir_grow_scale(wire_bytes_len, new_blk.n_members);
                    cell.store(
                        new_fn,
                        slot_gen,
                        new_blk.n_insn,
                        new_blk.is_region,
                        new_blk.has_side_exit,
                        new_blk.no_budget,
                        new_blk.has_mem,
                        new_blk.is_hw_mmu,
                        new_blk.ro_sealed,
                        new_blk.has_intra_loop,
                        grow_scale,
                        new_blk.max_block_off,
                        false,
                    );
                }
                st.slot_funcs.insert(slot, new_fn);
                st.slot_tier1_meta.remove(&slot);

                // Upgrade `st.cache` entry so future cache hits get Tier-1 `speed` directly.
                let mut replaced_in_cache = false;
                if let Some(bucket) = st.cache.get_mut(&wire_hash) {
                    for (wire_b, blk) in bucket.iter_mut() {
                        if blk.func as usize == old_fn && wire_b.len() == wire_bytes_len {
                            *blk = new_blk;
                            replaced_in_cache = true;
                            break;
                        }
                    }
                }
                if replaced_in_cache {
                    for entry in st.cache_order.iter_mut() {
                        if entry.0 == wire_hash && entry.1 == old_fn {
                            entry.1 = new_fn;
                            break;
                        }
                    }
                    st.retain_native_block(new_fn, new_blk.code_len);
                    st.release_native_block(old_fn);
                }

                // Hot-patch ALL live incoming `TailLink`s (including `native_xfer` entries)
                // still pointing to `old_fn` (verify both `slot_word >> 16 == slot` and
                // `old_fn` before storing to preserve recycled/collided entries).
                if let Some(links) = st.slot_incoming_links.get(&slot) {
                    for &lptr in links {
                        // SAFETY: `lptr` points into stable-address `TailLinkPool` owned by
                        // `st.compiler` or `KwirEngine::native_xfer`, and `target_fn` is
                        // field 0 of `#[repr(C)] TailLink`.
                        unsafe {
                            let link = lptr as *mut TailLink;
                            let sw = u32::from_le(ptr::read(&raw const (*link).slot_word) as u32);
                            if (sw >> 16) != slot {
                                continue;
                            }
                            let fn_ptr = &raw mut (*link).target_fn;
                            let atomic = AtomicUsize::from_ptr(fn_ptr);
                            let _ = atomic.compare_exchange(
                                old_fn,
                                new_fn,
                                Ordering::AcqRel,
                                Ordering::Acquire,
                            );
                        }
                    }
                }

                // Update `st.known_targets` so future compile-time pre-links target `new_fn`.
                if let Some(pcs) = st.slot_known_pcs.get(&slot).cloned() {
                    for pc in pcs {
                        if let Some(entry) = st.known_targets.get_mut(&pc)
                            && entry.0 == slot
                            && entry.1 == old_fn
                        {
                            entry.1 = new_fn;
                        }
                    }
                }

                // Release `old_fn`'s slot refcount AND this job's pinned refcount.
                // Any live `Func::wrap` / `KwirSlot` `KwirBlockLease` keeps `old_fn` alive until dropped.
                st.release_native_block(old_fn);
                st.release_native_block(old_fn);
            }
        }

        // Persist upgraded Tier-1 `.kwbin` artifacts outside `self.compiler` mutex
        // (`artifact.to_bytes()` serialization runs on the background disk writer thread).
        for (isa_abi_tag, canon_sha256, artifact) in pending_disk_persists {
            enqueue_async_kwbin_persist_artifact(
                isa_abi_tag,
                canon_sha256,
                KWBIN_FLAG_TIER1,
                artifact,
            );
        }
    }

    #[inline]
    fn ensure_slots(&self) -> &[AtomicNativeSlot] {
        self.slots.get_or_init(|| {
            (0..MAX_NATIVE_SLOTS)
                .map(|_| AtomicNativeSlot::new())
                .collect::<Vec<_>>()
                .into_boxed_slice()
        })
    }

    /// Register `jitcore.State` offsets part 1 (`kw_host_jit_mmu` op 12).
    pub(crate) fn register_chain_1(&self, a: u64, b: u64, c: u64) {
        self.chain.register_1(a, b, c);
        self.bump_enter_state_chain_gen();
    }

    /// Register `jitcore.State` offsets part 2 (`kw_host_jit_mmu` op 13).
    pub(crate) fn register_chain_2(&self, a: u64, b: u64, c: u64) {
        self.chain.register_2(a, b, c);
        self.bump_enter_state_chain_gen();
    }

    /// Register Software D-TLB offsets (`kw_host_jit_mmu` op 14).
    pub(crate) fn register_chain_3(&self, a: u64, b: u64, c: u64) {
        self.chain.register_3(a, b, c);
        self.bump_enter_state_chain_gen();
    }

    /// Register non-`ro_sealed` `Block`/`XTlb` layout (`kw_host_jit_mmu` op 15).
    pub(crate) fn register_chain_4(&self, a: u64, b: u64, c: u64) {
        self.chain.register_4(a, b, c);
        self.bump_enter_state_chain_gen();
    }

    /// Register `jitcore.State.xfer_epoch` offset (`kw_host_jit_mmu` op 16).
    pub(crate) fn register_xfer_epoch(&self, off: u64) {
        self.chain.register_xfer_epoch(off);
        self.bump_enter_state_chain_gen();
    }

    /// Compile a `KWIR` v1/v2 stream (or hit the per-vCPU dedup cache), invalidate any prior
    /// occupant of `slot`, and publish the new native entry into the lock-free dispatch table.
    #[cfg(test)]
    pub(crate) fn compile_and_register_slot(
        self: &Arc<Self>,
        slot: u32,
        wire_bytes: &[u8],
    ) -> Result<KwirCompiledResult, String> {
        self.compile_and_register_slot_with_budget(slot, wire_bytes, |_| true)
    }

    /// Compile a `KWIR` v1/v2 stream with a native-code budget reservation callback invoked
    /// BEFORE overwriting `self.slots[slot]` or unlinking the previous occupant of `slot`.
    pub(crate) fn compile_and_register_slot_with_budget(
        self: &Arc<Self>,
        slot: u32,
        wire_bytes: &[u8],
        try_reserve_native: impl FnOnce(usize) -> bool,
    ) -> Result<KwirCompiledResult, String> {
        enum PendingDiskPersist {
            Hashed {
                isa_abi_tag: String,
                wire_sha256: [u8; 32],
                flags: u32,
                artifact: RelocatableKwirArtifact,
            },
            DeferredWire {
                isa_abi_tag: String,
                flags: u32,
                artifact: RelocatableKwirArtifact,
            },
        }

        let stats_on = kwir_stats_enabled();
        let t_compile_start = if stats_on { stats_now_ns() } else { 0 };
        let fast_h = fast_wire_hash64(wire_bytes);
        let disk_cache_enabled = is_kwir_disk_cache_enabled();
        let disk_may_have_entries = disk_cache_enabled && kwir_disk_cache_may_have_entries();
        // Compute canonical SHA-256 OUTSIDE `self.compiler` Mutex when the disk cache may
        // contain entries (warm dir / initial probe), and SKIP completely on confirmed-empty
        // cold directories (canonical hashing is deferred to the async disk writer thread!).
        let precomputed_disk_key = if disk_may_have_entries {
            Some(canonical_kwir_disk_key(wire_bytes))
        } else {
            None
        };
        let mut pending_disk_persist: Option<PendingDiskPersist> = None;
        let mut st = lock_or_recover(&self.compiler);

        let cached_blk = st.cache.get(&fast_h).and_then(|bucket| {
            bucket.iter().find_map(|(b, blk)| {
                if &**b != wire_bytes {
                    return None;
                }
                // Live-slot `TailLinkPool` isolation: if this cached block owns mutable
                // `TailLink` slots (`link_start < link_end`) and another live slot `s != slot`
                // is already bound to `blk.func`, treat as a cache miss so every live slot
                // owns exclusive mutable `TailLink` storage.
                if blk.link_start < blk.link_end {
                    let fn_addr = blk.func as usize;
                    if st
                        .slot_funcs
                        .iter()
                        .any(|(&s, &f)| s != slot && f == fn_addr)
                    {
                        return None;
                    }
                }
                Some(*blk)
            })
        });

        let (blk, cache_hit, disk_hit, cached_disk_key) = if let Some(blk) = cached_blk {
            // Clear any previously patched outgoing `TailLink`s on cached reuse so
            // open-region growth accounting (`own_slot < 0x8000`) is preserved.
            if let Some(ref mut c) = st.compiler {
                c.0.clear_link_range(blk.link_start, blk.link_end);
            }
            (blk, true, false, CachedDiskKey::Unknown)
        } else {
            if st.compiler.is_none() {
                let mut tuning = NativeJitTuning {
                    preserve_frame_pointers: cfg!(target_arch = "x86_64"),
                    full_hw_perm: true,
                    va_limit_is_4gib: true,
                    v1_tail_links: v1_tail_links_enabled(),
                    hw_mmu_guard_page: super::hw_guard_page_enabled(),
                    ..Default::default()
                };
                if let Ok(opt) = std::env::var("NANOCELL_OS_KWIR_OPT") {
                    match opt.trim() {
                        "speed" => {
                            tuning.opt_level = "speed";
                            tuning.licm = false;
                        }
                        "speed-licm" => {
                            tuning.opt_level = "speed";
                            tuning.licm = true;
                        }
                        "none" => {
                            tuning.opt_level = "none";
                        }
                        _ => {}
                    }
                }
                if let Ok(ra) = std::env::var("NANOCELL_OS_KWIR_REGALLOC") {
                    match ra.trim() {
                        "single_pass" | "fast" => {
                            tuning.regalloc = "single_pass";
                        }
                        "backtracking" | "ion" => {
                            tuning.regalloc = "backtracking";
                        }
                        _ => {}
                    }
                }
                let c = NativeJitCompiler::with_tuning(tuning)
                    .map_err(|e| format!("NativeJitCompiler init failed: {e}"))?;
                let isa_abi_tag = c.isa_abi_fingerprint();
                st.compiler = Some(SendNativeCompiler(c));
                st.isa_abi_tag = Some(isa_abi_tag);
            }

            let mut loaded_from_disk: Option<(CompiledNativeBlock, bool)> = None;
            let mut disk_miss_key: Option<(String, [u8; 32])> = None;
            let mut deferred_disk_isa_tag: Option<String> = None;
            let mut cached_disk_key = CachedDiskKey::Unknown;

            let allow_guard_page = !st.no_guard_page_hashes.contains(&fast_h);
            if let Some(key_opt) = precomputed_disk_key {
                if let Some((canon_sha256, meta)) = key_opt {
                    cached_disk_key = CachedDiskKey::Known(Some((canon_sha256, meta.pc_base)));
                    let loaded = if allow_guard_page {
                        st.isa_abi_tag
                            .as_deref()
                            .and_then(|isa_tag| try_load_kwbin_artifact(isa_tag, &canon_sha256))
                    } else {
                        None
                    };
                    if let Some(loaded) = loaded
                        && let Ok(installed) = st
                            .compiler
                            .as_mut()
                            .expect("compiler initialized")
                            .0
                            .install_relocatable_artifact_at(&loaded.artifact, meta.pc_base)
                    {
                        let is_tier1 = (loaded.flags & KWBIN_FLAG_TIER1) != 0;
                        loaded_from_disk = Some((installed, is_tier1));
                    }
                    if loaded_from_disk.is_none()
                        && allow_guard_page
                        && let Some(isa_tag) = st.isa_abi_tag.clone()
                    {
                        disk_miss_key = Some((isa_tag, canon_sha256));
                    }
                } else {
                    cached_disk_key = CachedDiskKey::Known(None);
                }
            } else if disk_cache_enabled && allow_guard_page {
                // Confirmed empty cold directory: skip foreground SHA-256 and disk read
                // completely; if the header is eligible, compile relocatable and defer
                // canonical SHA-256 to the background async writer thread.
                if wire_stream_disk_cache_eligible(wire_bytes) {
                    deferred_disk_isa_tag = st.isa_abi_tag.clone();
                } else {
                    cached_disk_key = CachedDiskKey::Known(None);
                }
            }

            let (compiled, is_disk_hit, is_disk_tier1) =
                if let Some((installed, is_tier1)) = loaded_from_disk {
                    (installed, true, is_tier1)
                } else if let Some((isa_tag, canon_sha256)) = disk_miss_key {
                    let (compiled, artifact) = st
                        .compiler
                        .as_mut()
                        .expect("compiler initialized")
                        .0
                        .compile_kwir_relocatable_with_guard_page(wire_bytes, allow_guard_page)
                        .map_err(|e| format!("KWIR compile failed (slot {slot}): {e}"))?;
                    pending_disk_persist = Some(PendingDiskPersist::Hashed {
                        isa_abi_tag: isa_tag,
                        wire_sha256: canon_sha256,
                        flags: 0u32,
                        artifact,
                    });
                    (compiled, false, false)
                } else if let Some(isa_tag) = deferred_disk_isa_tag {
                    let (compiled, artifact) = st
                        .compiler
                        .as_mut()
                        .expect("compiler initialized")
                        .0
                        .compile_kwir_relocatable_with_guard_page(wire_bytes, allow_guard_page)
                        .map_err(|e| format!("KWIR compile failed (slot {slot}): {e}"))?;
                    pending_disk_persist = Some(PendingDiskPersist::DeferredWire {
                        isa_abi_tag: isa_tag,
                        flags: 0u32,
                        artifact,
                    });
                    (compiled, false, false)
                } else if !allow_guard_page {
                    let (compiled, _) = st
                        .compiler
                        .as_mut()
                        .expect("compiler initialized")
                        .0
                        .compile_kwir_relocatable_with_guard_page(wire_bytes, false)
                        .map_err(|e| format!("KWIR compile failed (slot {slot}): {e}"))?;
                    (compiled, false, false)
                } else {
                    let compiled = st
                        .compiler
                        .as_mut()
                        .expect("compiler initialized")
                        .0
                        .compile_kwir(wire_bytes)
                        .map_err(|e| format!("KWIR compile failed (slot {slot}): {e}"))?;
                    (compiled, false, false)
                };

            // Check `JitBudget` headroom BEFORE caching or overwriting `slots[slot]`.
            if compiled.code_len > 0 && !try_reserve_native(compiled.code_len) {
                st.compiler
                    .as_mut()
                    .expect("compiler initialized")
                    .0
                    .free_block(compiled.func, compiled.code_len);
                return Err("guest JIT budget exhausted".to_string());
            }

            if is_disk_tier1 {
                st.tier1_promoted_fns.insert(compiled.func as usize);
            }

            let wire_sz = wire_bytes.len();
            let max_bytes = st.cache_max_bytes;
            if max_bytes > 0 && wire_sz <= max_bytes {
                while st.cache_bytes.saturating_add(wire_sz) > max_bytes {
                    let Some((old_h, old_fn)) = st.cache_order.pop_front() else {
                        break;
                    };
                    let mut removed_len = 0usize;
                    let mut remove_bucket = false;
                    if let Some(bucket) = st.cache.get_mut(&old_h)
                        && let Some(pos) =
                            bucket.iter().position(|(_, b)| b.func as usize == old_fn)
                    {
                        let (old_bytes, _) = bucket.swap_remove(pos);
                        removed_len = old_bytes.len();
                        remove_bucket = bucket.is_empty();
                    }
                    if remove_bucket {
                        st.cache.remove(&old_h);
                    }
                    st.cache_bytes = st.cache_bytes.saturating_sub(removed_len);
                    st.release_native_block(old_fn);
                }
                st.cache_bytes += wire_sz;
                let boxed: Box<[u8]> = wire_bytes.into();
                let fn_addr = compiled.func as usize;
                st.cache.entry(fast_h).or_default().push((boxed, compiled));
                st.cache_order.push_back((fast_h, fn_addr));
                st.retain_native_block(fn_addr, compiled.code_len);
            }
            (compiled, false, is_disk_hit, cached_disk_key)
        };

        let (tail_entry, cold_probe_fn, cold_straddle_fn) = {
            let comp = &st.compiler.as_ref().expect("compiler initialized").0;
            (
                comp.entry_trampoline(),
                comp.cold_sw_probe_fn(),
                comp.cold_sw_straddle_fn(),
            )
        };
        if cold_probe_fn != 0 {
            self.cold_sw_probe_fn
                .store(cold_probe_fn, Ordering::Release);
        }
        if cold_straddle_fn != 0 {
            self.cold_sw_straddle_fn
                .store(cold_straddle_fn, Ordering::Release);
        }

        let fn_addr = blk.func as usize;
        // Retain refs for the new slot occupant AND the returned `KwirBlockLease` BEFORE
        // unlinking the previous occupant so replacing a slot with the same cached `fn_addr`
        // never transiently drops its refcount to 0.
        st.retain_native_block(fn_addr, blk.code_len);
        st.retain_native_block(fn_addr, blk.code_len);

        if let Some(slots) = self.slots.get()
            && let Some(cell) = slots.get(slot as usize)
        {
            cell.clear();
        }
        st.unlink_slot_locked(slot);

        let cur_gen = st.alloc_slot_gen();
        st.slot_gen.insert(slot, cur_gen);

        let grow_scale = kwir_grow_scale(wire_bytes.len(), blk.n_members);
        // Demand-driven Tier-1 eligibility: ONLY compact/medium multi-member `v2`
        // regions (`is_region && n_members >= 4 && wire_bytes.len() <= 16 KiB`) are eligible:
        // - Excludes `v1 self_loop`s (avoids LICM register spills on SHA-256 & DGEMM);
        // - Excludes giant 16-member switch/dispatch regions (> 16 KiB IR wire, e.g. CPython
        //   `sre_match` & SQLite `VdbeExec`) where `egraph + 3C` causes register spills;
        // - Gates on IR `wire_bytes.len()` rather than `blk.code_len` so `HW_MMU=1` inline
        //   `cold_sw_blk` code bloat does not starve compact hot loops (`awk`, JSON, regex)
        //   of Tier-1 `speed + 3C` promotions.
        let hot_thresh = tier1_hot_threshold();
        // Demand-driven Tier-1 eligibility:
        // - Only compact/medium multi-member `v2` regions (`n_members >= 4`, `<= 16 KiB` IR);
        // - When `hot_thresh > 0` (production lazy mode), looping `v2` regions promote at
        //   `hot_thresh` (128), while non-looping DAG regions (both SW D-TLB and HW MMU)
        //   require `4 × hot_thresh` (512) hits inside `bump_hot_hits` — preventing cold
        //   startup DAG Tier-1 storms while still promoting genuinely hot cross-region loops
        //   (e.g. `sqlite3VdbeExec` and Python bytecode dispatch in `regex`).
        let eligible_tier1 = tier1_enabled()
            && !st.tier1_promoted_fns.contains(&fn_addr)
            && !st.tier1_in_flight.contains(&fn_addr)
            && blk.is_region
            && blk.n_members >= 4
            && wire_bytes.len() <= 16_384;
        let lazy_tier1 = eligible_tier1 && hot_thresh > 0;

        let slots = self.ensure_slots();
        let _ = self.ensure_native_xfer();
        self.mark_enter_state_runtime_ready();
        if let Some(cell) = slots.get(slot as usize) {
            cell.store(
                fn_addr,
                cur_gen,
                blk.n_insn,
                blk.is_region,
                blk.has_side_exit,
                blk.no_budget,
                blk.has_mem,
                blk.is_hw_mmu,
                blk.ro_sealed,
                blk.has_intra_loop,
                grow_scale,
                blk.max_block_off,
                lazy_tier1,
            );
        }
        st.slot_funcs.insert(slot, fn_addr);
        if blk.link_start < blk.link_end {
            st.slot_link_ranges
                .insert(slot, (blk.link_start, blk.link_end));
            // Pre-link outgoing static `TailLink`s (including cross-region RAS `ret_link`s)
            // whenever this slot is closed:
            // - Always closed when `CAP_NO_GROW` is enabled (default under `CAP_IR_WIRE`);
            // - Otherwise closed when a `v2` region hits `st.region_max` (`>= 16` members)
            //   or the 8 KiB wire cap, or for a `v1` self-loop (`jitcore.zig` `page_closed`).
            // Open slots (`NANOCELL_OS_NO_GROW=0` with `< 16` members) must NOT pre-link
            // outgoing exits so `source_open_slot` growth accounting (`hits++`) is preserved.
            let is_closed = self.no_grow.load(Ordering::Acquire)
                || (blk.is_region && (blk.n_members >= 16 || wire_bytes.len() >= 8192))
                || (!blk.is_region && blk.is_self_loop);
            let can_prelink =
                is_closed && (blk.is_region || (blk.ro_sealed && !blk.has_side_exit));
            if can_prelink && !st.known_targets.is_empty() {
                let KwirCompilerState {
                    compiler,
                    known_targets,
                    slot_incoming_links,
                    slot_outgoing_targets,
                    ..
                } = &mut *st;
                if let Some(c) = compiler {
                    let patched = c.0.prelink_range(blk.link_start, blk.link_end, |pc| {
                        known_targets.get(&pc).copied()
                    });
                    if !patched.is_empty() {
                        self.has_any_links.store(true, Ordering::Release);
                    }
                    for (tidx, lptr) in patched {
                        slot_incoming_links.entry(tidx).or_default().insert(lptr);
                        slot_outgoing_targets
                            .entry(slot)
                            .or_default()
                            .push((tidx, lptr));
                        if let Some(tcell) = slots.get(tidx as usize) {
                            let tm = tcell.load();
                            self.note_linked_target_mmu(tm.has_mem, tm.is_hw_mmu);
                        }
                    }
                }
            }
        }
        self.has_live_slots.store(true, Ordering::Release);

        let tier1_job = if lazy_tier1 {
            // Defer Tier-1 queuing until `hot_hits` reaches `hot_thresh`: zero
            // `Tier1Job` allocation, zero `wire_bytes` clone, zero worker wakeups
            // for one-shot cold regions!
            st.slot_tier1_meta
                .insert(slot, (fast_h, blk, cached_disk_key));
            None
        } else if eligible_tier1 {
            // `NANOCELL_OS_KWIR_TIER1_THRESH=0`: eager compile-time queuing.
            if let Some(ref c) = st.compiler
                && let Some((link_base, link_len)) =
                    c.0.link_range_base_ptr(blk.link_start, blk.link_end)
            {
                let disk_key = if disk_cache_enabled {
                    st.isa_abi_tag.as_ref().and_then(|tag| {
                        let key_pair = match cached_disk_key {
                            CachedDiskKey::Known(k) => k,
                            CachedDiskKey::Unknown => canonical_kwir_disk_key(wire_bytes)
                                .map(|(canon_sha256, meta)| (canon_sha256, meta.pc_base)),
                        };
                        key_pair.map(|(canon_sha256, pc_base)| (tag.clone(), canon_sha256, pc_base))
                    })
                } else {
                    None
                };
                let pc_base = if wire_bytes.len() >= 24 {
                    u64::from_le_bytes(wire_bytes[16..24].try_into().unwrap())
                } else {
                    0
                };
                let allow_guard_page = !st.no_guard_page_hashes.contains(&fast_h);
                st.retain_native_block(fn_addr, blk.code_len);
                st.tier1_in_flight.insert(fn_addr);
                Some(Tier1Job {
                    engine: Arc::clone(self),
                    slot,
                    slot_gen: cur_gen,
                    old_fn: fn_addr,
                    wire_hash: fast_h,
                    wire_bytes: wire_bytes.into(),
                    template_blk: blk,
                    link_base_addr: link_base as usize,
                    link_len,
                    disk_key,
                    pc_base,
                    allow_guard_page,
                    transferred: false,
                })
            } else {
                None
            }
        } else {
            None
        };

        drop(st);

        if kwir_stats_enabled() {
            stats_record_compile(fn_addr, wire_bytes, cache_hit, disk_hit);
        }

        if let Some(persist) = pending_disk_persist {
            match persist {
                PendingDiskPersist::Hashed {
                    isa_abi_tag,
                    wire_sha256,
                    flags,
                    artifact,
                } => {
                    enqueue_async_kwbin_persist_artifact(isa_abi_tag, wire_sha256, flags, artifact);
                }
                PendingDiskPersist::DeferredWire {
                    isa_abi_tag,
                    flags,
                    artifact,
                } => {
                    enqueue_async_kwbin_persist_artifact_deferred(
                        isa_abi_tag,
                        wire_bytes.into(),
                        flags,
                        artifact,
                    );
                }
            }
        }

        if let Some(job) = tier1_job
            && let Some(tx) = tier1_worker_tx()
        {
            let _ = tx.try_send(job);
        }
        // If `tier1_worker_tx()` is None or `try_send` returned `Err(Full(job))`,
        // `job` drops cleanly here (with `self.compiler` unlocked) and releases `old_fn`.

        let lease = Arc::new(KwirBlockLease {
            engine: Arc::clone(self),
            func: fn_addr,
            slot,
            slot_gen: cur_gen,
            grow_scale,
        });

        if stats_on && kwir_stats_enabled() {
            KWIR_COUNTERS.compile_ns.fetch_add(
                stats_now_ns().saturating_sub(t_compile_start),
                Ordering::Relaxed,
            );
        }

        Ok(KwirCompiledResult {
            block: blk,
            tail_entry,
            cache_hit,
            disk_hit,
            lease,
        })
    }

    /// Invalidate `slot` on `kw_host_jit_free` or overwrite by a non-KWIR target.
    ///
    /// Fast-paths in ~0.5 ns with zero lock acquisitions when KWIR has never compiled a slot.
    pub(crate) fn free_slot(&self, slot: u32) {
        if !self.has_live_slots.load(Ordering::Acquire) {
            return;
        }
        if let Some(slots) = self.slots.get()
            && let Some(cell) = slots.get(slot as usize)
        {
            cell.clear();
        }
        let mut st = lock_or_recover(&self.compiler);
        st.unlink_slot_locked(slot);
    }

    /// Record newly patched incoming `TailLink` pointers targeting `tidx` so `free_slot(tidx)`
    /// clears them in O(incoming) on SMC / eviction.
    #[cfg(test)]
    fn record_incoming_links(&self, links: &[(u32, usize, usize)]) {
        let adapted: Vec<(u32, u32, usize, usize)> = links
            .iter()
            .map(|&(tidx, lptr, expected_fn)| (u32::MAX, tidx, lptr, expected_fn))
            .collect();
        self.record_links_and_known(&adapted, &[]);
    }

    /// Enqueue a hot Tier-0 slot for background Tier-1 `speed` recompilation.
    ///
    /// Called at most once in the lifetime of a truly hot slot (outside the hot
    /// `enter()` chaining loop), reusing `wire_bytes` already cached in `st.cache`.
    fn try_enqueue_tier1_for_slot(self: &Arc<Self>, slot: u32, expected_fn: usize) {
        if !tier1_enabled() || expected_fn == 0 {
            return;
        }
        let disk_cache_enabled = is_kwir_disk_cache_enabled();
        let tier1_job = {
            let mut st = lock_or_recover(&self.compiler);
            if st.slot_funcs.get(&slot) != Some(&expected_fn)
                || st.tier1_promoted_fns.contains(&expected_fn)
                || st.tier1_in_flight.contains(&expected_fn)
            {
                return;
            }
            let Some(&cur_gen) = st.slot_gen.get(&slot) else {
                return;
            };
            let Some((wire_hash, template_blk, cached_disk_key)) = st.slot_tier1_meta.remove(&slot)
            else {
                return;
            };
            if template_blk.func as usize != expected_fn {
                return;
            }
            let Some(wire_bytes): Option<Box<[u8]>> =
                st.cache.get(&wire_hash).and_then(|bucket| {
                    bucket
                        .iter()
                        .find(|(_, blk)| blk.func as usize == expected_fn)
                        .map(|(wb, _)| wb.clone())
                })
            else {
                return;
            };
            let Some((link_base, link_len)) = st.compiler.as_ref().and_then(|c| {
                c.0.link_range_base_ptr(template_blk.link_start, template_blk.link_end)
            }) else {
                return;
            };
            let disk_key = if disk_cache_enabled {
                st.isa_abi_tag.as_ref().and_then(|tag| {
                    let key_pair = match cached_disk_key {
                        CachedDiskKey::Known(k) => k,
                        CachedDiskKey::Unknown => canonical_kwir_disk_key(&wire_bytes)
                            .map(|(canon_sha256, meta)| (canon_sha256, meta.pc_base)),
                    };
                    key_pair.map(|(canon_sha256, pc_base)| (tag.clone(), canon_sha256, pc_base))
                })
            } else {
                None
            };
            let pc_base = if wire_bytes.len() >= 24 {
                u64::from_le_bytes(wire_bytes[16..24].try_into().unwrap())
            } else {
                0
            };
            let allow_guard_page = !st.no_guard_page_hashes.contains(&wire_hash);
            st.retain_native_block(expected_fn, template_blk.code_len);
            st.tier1_in_flight.insert(expected_fn);
            Tier1Job {
                engine: Arc::clone(self),
                slot,
                slot_gen: cur_gen,
                old_fn: expected_fn,
                wire_hash,
                wire_bytes,
                template_blk,
                link_base_addr: link_base as usize,
                link_len,
                disk_key,
                pc_base,
                allow_guard_page,
                transferred: false,
            }
        };

        if let Some(tx) = tier1_worker_tx() {
            let _ = tx.try_send(tier1_job);
        }
        // If `tier1_worker_tx()` is None or `try_send` returned `Err(Full(job))`,
        // `tier1_job` drops cleanly here (with `self.compiler` unlocked) and releases `old_fn`.
    }

    /// Cold auto-fallback triggered once a Hardware Guard Page slot accumulates
    /// `GUARD_PAGE_TRAP_FALLBACK_THRESH` (16) OS `SIGBUS`/`SIGSEGV` faults (e.g.
    /// hot 4 KiB-only fragmented pages on 16 KiB Apple Silicon): marks its wire
    /// hash as `no_guard_page` and enqueues a `SpeedRecompiler` recompilation
    /// with `allow_guard_page = false` (`LoopPage` + inline cold SW D-TLB).
    #[cold]
    #[inline(never)]
    fn fallback_slot_from_guard_page(self: &Arc<Self>, slot: u32, expected_fn: usize) {
        if expected_fn == 0 {
            return;
        }
        let job_opt = {
            let mut st = lock_or_recover(&self.compiler);
            if st.slot_funcs.get(&slot) != Some(&expected_fn)
                || st.tier1_in_flight.contains(&expected_fn)
            {
                return;
            }
            let Some(&cur_gen) = st.slot_gen.get(&slot) else {
                return;
            };
            let mut found: Option<(u64, Box<[u8]>, CompiledNativeBlock)> = None;
            'outer: for (&wh, bucket) in &st.cache {
                for (wb, blk) in bucket {
                    if blk.func as usize == expected_fn {
                        found = Some((wh, wb.clone(), *blk));
                        break 'outer;
                    }
                }
            }
            let Some((wire_hash, wire_bytes, template_blk)) = found else {
                return;
            };
            st.no_guard_page_hashes.insert(wire_hash);
            if !template_blk.has_traps {
                return;
            }
            let Some((link_base, link_len)) = st.compiler.as_ref().and_then(|c| {
                c.0.link_range_base_ptr(template_blk.link_start, template_blk.link_end)
            }) else {
                return;
            };
            let pc_base = if wire_bytes.len() >= 24 {
                u64::from_le_bytes(wire_bytes[16..24].try_into().unwrap())
            } else {
                0
            };
            st.retain_native_block(expected_fn, template_blk.code_len);
            st.tier1_in_flight.insert(expected_fn);
            Some(Tier1Job {
                engine: Arc::clone(self),
                slot,
                slot_gen: cur_gen,
                old_fn: expected_fn,
                wire_hash,
                wire_bytes,
                template_blk,
                link_base_addr: link_base as usize,
                link_len,
                disk_key: None,
                pc_base,
                allow_guard_page: false,
                transferred: false,
            })
        };
        if let Some(job) = job_opt
            && let Some(tx) = tier1_worker_tx()
        {
            let _ = tx.try_send(job);
        }
    }

    /// Flush newly patched incoming `TailLink`s (both per-edge pool slots and
    /// `native_xfer` entries) and newly discovered `ro_sealed` `v1`/`v2` targets
    /// under a single lock acquisition right after the hot chaining loop exits.
    ///
    /// Each link tuple is `(caller_slot, tidx, link_ptr, expected_fn)`, where
    /// `caller_slot == u32::MAX` indicates a `native_xfer` (or synthetic) link not
    /// owned by any caller slot's `TailLinkPool` range.
    fn record_links_and_known(
        &self,
        links: &[(u32, u32, usize, usize)],
        known: &[(u64, u32, usize, u32, u32, u32)],
    ) {
        let mut st = lock_or_recover(&self.compiler);
        let slots = self.slots.get();
        let mut recorded_any = false;
        for &(caller_slot, tidx, lptr, expected_fn) in links {
            // Defensive check: if `tidx` was already cleared or overwritten before we acquired
            // the lock, clear `target_fn` back to 0 ONLY if both `slot_word >> 16 == tidx` and
            // `target_fn == expected_fn` so a collided `native_xfer` entry belonging to another
            // slot is never clobbered.
            let live_meta = slots.and_then(|s| s.get(tidx as usize)).and_then(|c| {
                let m = c.load();
                (m.func != 0 && m.func == expected_fn).then_some(m)
            });
            let Some(m) = live_meta else {
                unsafe {
                    let link = lptr as *mut TailLink;
                    let sw = u32::from_le(ptr::read(&raw const (*link).slot_word) as u32);
                    if (sw >> 16) == tidx {
                        let fn_ptr = &raw mut (*link).target_fn;
                        let _ = AtomicUsize::from_ptr(fn_ptr).compare_exchange(
                            expected_fn,
                            0,
                            Ordering::AcqRel,
                            Ordering::Acquire,
                        );
                    }
                }
                continue;
            };
            st.slot_incoming_links.entry(tidx).or_default().insert(lptr);
            if caller_slot != u32::MAX && st.slot_link_ranges.contains_key(&caller_slot) {
                st.slot_outgoing_targets
                    .entry(caller_slot)
                    .or_default()
                    .push((tidx, lptr));
            }
            self.note_linked_target_mmu(m.has_mem, m.is_hw_mmu);
            recorded_any = true;
        }
        let has_non_ro = self.chain.has_non_ro();
        for &(pc, tidx, tfn, em, en, sw) in known {
            let still_live = slots
                .and_then(|s| s.get(tidx as usize))
                .is_some_and(|c| {
                    let m = c.load();
                    m.func == tfn
                        && tfn != 0
                        && if m.is_region {
                            m.ro_sealed || has_non_ro
                        } else {
                            m.ro_sealed && em == 0 && !m.has_side_exit
                        }
                });
            if still_live {
                st.known_targets.insert(pc, (tidx, tfn, em, en, sw));
                let pcs = st.slot_known_pcs.entry(tidx).or_default();
                if !pcs.contains(&pc) {
                    pcs.push(pc);
                }
                recorded_any = true;
            }
        }
        if recorded_any {
            self.has_any_links.store(true, Ordering::Release);
        }
    }

    /// Wrap a compiled KWIR block/region into a Wasmtime host `Func` (`(i64, i64, i64, i64) -> i64`)
    /// installable directly into `__indirect_function_table[slot]` with zero `Instance::new`.
    pub(crate) fn wrap_slot_func<T: 'static>(
        self: &Arc<Self>,
        mut store: impl AsContextMut<Data = T>,
        memory: SharedMemory,
        guest_va: Option<SharedMemory>,
        block: CompiledNativeBlock,
        tail_entry: TailEntryTrampoline,
        lease: Arc<KwirBlockLease>,
    ) -> Func {
        let engine = Arc::clone(self);
        let engine_id = self.engine_id;
        let entry_slot_idx = lease.slot;
        let native_fn = block.func;
        let has_mem = block.has_mem;
        let is_hw_mmu = block.is_hw_mmu;
        let is_self_loop = block.is_self_loop;
        let is_region = block.is_region;
        let blk_n_insn = block.n_insn;
        let blk_no_budget = block.no_budget;
        let blk_ro_sealed = block.ro_sealed;
        let blk_max_block_off = block.max_block_off;
        let hw_perm_off = block.hw_perm_off as usize;
        let cur_entry_off = block.cur_entry_off as usize;
        let cur_off = block.cur_off as usize;
        let hot_thresh = tier1_hot_threshold();
        let blk_hw_perm_end = (hw_perm_off != 0)
            .then(|| hw_perm_off.checked_add(16))
            .flatten();
        let blk_ce_end = cur_entry_off.checked_add(4);
        let blk_cur_end = cur_off.checked_add(8);
        let (cached_slots_addr, cached_slots_len) = self
            .slots
            .get()
            .map_or((0usize, 0usize), |b| (b.as_ptr() as usize, b.len()));
        let cached_nx_addr = self.native_xfer_ptr() as usize;
        let cached_cold_probe_fn = self.cold_sw_probe_fn.load(Ordering::Acquire);
        let cached_cold_straddle_fn = self.cold_sw_straddle_fn.load(Ordering::Acquire);

        static ZERO_IRQ_HOST: u32 = 0;

        Func::wrap(
            &mut store,
            move |x: i64, cpu: i64, irqp: i64, jl: i64| -> i64 {
                let _keep_block_alive = &lease;
                if cpu == 0 {
                    return 0;
                }
                let stats_on = kwir_stats_enabled();
                let t_enter_start = if stats_on {
                    KWIR_COUNTERS.enter_calls.fetch_add(1, Ordering::Relaxed);
                    stats_now_ns()
                } else {
                    0
                };
                // Single `Acquire` load combines `has_ready_tier1`, `linked_mmu_bits`,
                // `direct_fd_active`, `runtime_ready`, `chain_meta_gen`, and `xfer_epoch`.
                let mut state_word = engine.enter_state_word().load(Ordering::Acquire);
                if (state_word & ENTER_STATE_HAS_READY_TIER1) != 0 {
                    engine.drain_ready_tier1();
                    state_word = engine.enter_state_word().load(Ordering::Acquire);
                }
                let slots_slice: Option<&[AtomicNativeSlot]> = if cached_slots_addr != 0 {
                    // SAFETY: `engine` (captured by this closure) owns the `OnceLock<Box<[AtomicNativeSlot]>>`
                    // whose heap slice stays at a fixed address for the entire lifetime of `engine`.
                    Some(unsafe {
                        std::slice::from_raw_parts(
                            cached_slots_addr as *const AtomicNativeSlot,
                            cached_slots_len,
                        )
                    })
                } else {
                    engine.slots.get().map(|b| &**b)
                };
                // Single atomic load on `enter()`: if Tier-1 hot-swapped `slots[slot]`
                // for this exact generation, jump directly to the upgraded `speed` code
                // with zero Wasm `table.set` and zero cross-Store `sync_task`!
                let (entry_fn, entry_cell) = if let Some(slots) = slots_slice
                    && let Some(cell) = slots.get(entry_slot_idx as usize)
                {
                    let live = cell.func.load(Ordering::Acquire);
                    if live != 0 && cell.slot_gen.load(Ordering::Relaxed) == lease.slot_gen {
                        (
                            unsafe { std::mem::transmute::<usize, NativeBlockFn>(live) },
                            Some(cell),
                        )
                    } else {
                        (native_fn, None)
                    }
                } else {
                    (native_fn, None)
                };

                let mem_slice = memory.data();
                let data_ptr = mem_slice.as_ptr().cast::<u8>().cast_mut();
                let data_len = mem_slice.len();

                // In `vmlinux32.wasm`, `x`, `cpu`, `irqp` are zero-extended 32-bit offsets into
                // `memory 0`, while `Cpu` struct fields (`hw_perm_base`, `hw_va_limit`, `cur`,
                // `xfer`, `tlb_r`, `tlb_w`) retain their 8-byte layout.
                let x_off = x as u64 as usize;
                let cpu_off = cpu as u64 as usize;
                if x_off.checked_add(KW_REGS_BYTES).is_none_or(|e| e > data_len) {
                    return 0;
                }
                let cpu_in_bounds = cpu_off <= data_len;
                let cpu_rem_len = data_len.saturating_sub(cpu_off);
                let cpu_base_ptr = if cpu_in_bounds {
                    unsafe { data_ptr.add(cpu_off) }
                } else {
                    ptr::null_mut()
                };
                let mem0_ptr = data_ptr;
                let mem0_safe_limit = data_len.saturating_sub(16) as u64;
                let x_ptr = unsafe { mem0_ptr.add(x_off) };

                let mut linked_hw_mmu = (state_word & ENTER_STATE_LINKED_HW_MMU) != 0;
                let mut linked_sw_dtlb = (state_word & ENTER_STATE_LINKED_SW_DTLB) != 0;
                let direct_fd_active = (state_word & ENTER_STATE_DIRECT_FD_ACTIVE) != 0;
                let mut need_hw_mmu = (has_mem && is_hw_mmu) || linked_hw_mmu;
                let mut need_sw_dtlb = (has_mem && !is_hw_mmu) || linked_sw_dtlb;
                // Only touch `guest_va.data()` / `hw_perm` at entry when HW-MMU is needed
                // (or Direct FD fast-syscall is active with a `guest_va` memory). Rare host-
                // chaining hops into HW-MMU targets populate `guest_va`/`hw_perm` lazily below.
                let mut probe_hw_mmu = need_hw_mmu || (direct_fd_active && guest_va.is_some());

                let (mut gva_ptr, mut gva_len) = if probe_hw_mmu {
                    if let Some(ref gm) = guest_va {
                        let gd = gm.data();
                        (gd.as_ptr().cast::<u8>().cast_mut(), gd.len() as u64)
                    } else {
                        (ptr::null_mut(), 0u64)
                    }
                } else {
                    (ptr::null_mut(), 0u64)
                };

                // Steady-state thread-local `NativeCtx` template fast path (~99.99% hit rate):
                // skips `chain.load_snapshot()`, bounds `checked_add`, and offset pointer math.
                let mut tls_hit: Option<EnterCtxHit> = if cpu_in_bounds && slots_slice.is_some() {
                    ENTER_CTX_CACHE.with(|cell| {
                        let c = cell.borrow();
                        if c.engine_id == engine_id
                            && c.cpu_guest_addr == cpu as u64
                            && c.data_ptr == data_ptr as usize
                            && c.data_len == data_len
                            && c.state_word == state_word
                            && c.hw_perm_off == hw_perm_off as u32
                            && c.probe_hw_mmu == probe_hw_mmu
                            && c.gva_ptr == gva_ptr as usize
                            && c.gva_len == gva_len
                            && if is_region {
                                c.eff_ce_off == cur_entry_off && c.eff_cur_off == cur_off
                            } else {
                                c.eff_ce_off == c.chain.cur_entry_off
                                    && c.eff_cur_off == c.chain.cur_off
                            }
                        {
                            Some(EnterCtxHit {
                                ctx: clone_native_ctx_template(&c.ctx_template),
                                xfer_epoch_off: c.xfer_epoch_off,
                                xfer_epoch_valid: c.xfer_epoch_valid,
                                eff_hw_perm_off: c.eff_hw_perm_off,
                                eff_hw_perm_end: c.eff_hw_perm_end,
                                chain: c.chain,
                                is_mem32: c.is_mem32,
                                non_ro_sizeof_block: c.non_ro_sizeof_block,
                                xfer_ptr: c.xfer_ptr,
                                grow_thresh_ptr: c.grow_thresh_ptr,
                            })
                        } else {
                            None
                        }
                    })
                } else {
                    None
                };

                // P0-1 (live on every `enter()`): verify guest `jitcore.State.xfer_epoch` in
                // `mem0` even on TLS hit so `switch_mm`/`flushAll`/`clearXfer` never sees stale links.
                if let Some(ref hit) = tls_hit
                    && hit.xfer_epoch_valid
                {
                    let cur_epoch = unsafe {
                        u64::from_le(ptr::read_unaligned(
                            cpu_base_ptr.add(hit.xfer_epoch_off) as *const u64,
                        ))
                    };
                    let state_epoch = state_word >> ENTER_STATE_XFER_EPOCH_SHIFT;
                    if (cur_epoch != state_epoch
                        || state_epoch == ENTER_STATE_XFER_EPOCH_SATURATED)
                        && cur_epoch != engine.last_xfer_epoch.load(Ordering::Acquire)
                    {
                        engine.sync_xfer_epoch(cur_epoch);
                        state_word = engine.enter_state_word().load(Ordering::Acquire);
                        linked_hw_mmu = (state_word & ENTER_STATE_LINKED_HW_MMU) != 0;
                        linked_sw_dtlb = (state_word & ENTER_STATE_LINKED_SW_DTLB) != 0;
                        need_hw_mmu = (has_mem && is_hw_mmu) || linked_hw_mmu;
                        need_sw_dtlb = (has_mem && !is_hw_mmu) || linked_sw_dtlb;
                        probe_hw_mmu = need_hw_mmu || (direct_fd_active && guest_va.is_some());
                        if !probe_hw_mmu {
                            gva_ptr = ptr::null_mut();
                            gva_len = 0;
                        }
                        tls_hit = None;
                    }
                }

                let mut host_syscall_ctx = NanocellSyscallHostCtx {
                    direct_fds: &raw const engine.direct_fds,
                    is_mem32: true,
                };

                let (
                    mut ctx,
                    chain,
                    slots,
                    xfer_ptr,
                    cur_slot_ptr,
                    slot_ref_ptr,
                    grow_thresh_ptr,
                    init_cur_entry,
                    init_cur_ptr,
                    cur_entry_ptr,
                    irqp_ptr,
                    tlb_r_ptr,
                    tlb_w_ptr,
                    mut hw_perm_ptr,
                    mut hw_va_limit,
                    eff_hw_perm_off,
                    eff_hw_perm_end,
                    is_mem32,
                    non_ro_sizeof_block,
                ) = if let Some(mut hit) = tls_hit {
                    let (hw_perm_ptr, hw_va_limit) = if probe_hw_mmu {
                        unsafe {
                            read_hw_perm_live(
                                data_ptr,
                                data_len,
                                cpu_base_ptr,
                                cpu_rem_len,
                                gva_len,
                                hit.eff_hw_perm_off,
                                hit.eff_hw_perm_end,
                            )
                        }
                    } else {
                        (ptr::null(), 0)
                    };
                    hit.ctx.hw_perm_ptr = hw_perm_ptr;
                    hit.ctx.hw_va_limit = hw_va_limit;

                    let tlb_r_ptr = hit.ctx.tlb_r_ptr;
                    let tlb_w_ptr = hit.ctx.tlb_w_ptr;
                    if (need_hw_mmu && hw_perm_ptr.is_null())
                        || (need_sw_dtlb && (tlb_r_ptr.is_null() || tlb_w_ptr.is_null()))
                    {
                        if stats_on {
                            stats_record_handback_host_mem_miss(
                                x_ptr,
                                entry_slot_idx,
                                gva_ptr,
                                gva_len,
                                hw_perm_ptr,
                                hw_va_limit,
                                tlb_r_ptr,
                                mem0_ptr,
                                mem0_safe_limit,
                                hit.is_mem32,
                            );
                            KWIR_COUNTERS.host_loop_ns.fetch_add(
                                stats_now_ns().saturating_sub(t_enter_start),
                                Ordering::Relaxed,
                            );
                        }
                        return jl << 8;
                    }

                    if is_region && !blk_ro_sealed {
                        let ok = hit.non_ro_sizeof_block > 0
                            && (blk_max_block_off as usize)
                                .checked_add(hit.non_ro_sizeof_block)
                                .is_some_and(|e| e <= cpu_rem_len);
                        if !ok {
                            if stats_on {
                                stats_record_handback_host(
                                    HostHandbackReason::NonRoSetupFail,
                                    x_ptr,
                                    entry_slot_idx,
                                );
                                KWIR_COUNTERS.host_loop_ns.fetch_add(
                                    stats_now_ns().saturating_sub(t_enter_start),
                                    Ordering::Relaxed,
                                );
                            }
                            return jl << 8;
                        }
                    }

                    let irqp_ptr = if irqp != 0 {
                        let ip_off = irqp as u64 as usize;
                        if ip_off.checked_add(4).is_some_and(|e| e <= data_len) {
                            unsafe { data_ptr.add(ip_off) as *const u8 }
                        } else {
                            (&raw const ZERO_IRQ_HOST) as *const u8
                        }
                    } else {
                        (&raw const ZERO_IRQ_HOST) as *const u8
                    };

                    let init_cur_ptr = hit.ctx.cur_ptr;
                    let cur_entry_ptr = hit.ctx.cur_entry_ptr;
                    let cur_slot_ptr = hit.ctx.cur_slot_ptr;
                    let slot_ref_ptr = hit.ctx.slot_ref_ptr;
                    let init_cur_entry =
                        unsafe { u32::from_le(ptr::read_unaligned(cur_entry_ptr as *const u32)) };
                    hit.ctx.x_ptr = x_ptr;
                    hit.ctx.irqp_ptr = irqp_ptr;
                    hit.ctx.cur_entry = init_cur_entry;
                    hit.ctx.cur_fn = entry_fn as usize;
                    (
                        hit.ctx,
                        hit.chain,
                        slots_slice.expect("TLS cache only populated when slots_slice is Some"),
                        hit.xfer_ptr,
                        cur_slot_ptr,
                        slot_ref_ptr,
                        hit.grow_thresh_ptr,
                        init_cur_entry,
                        init_cur_ptr,
                        cur_entry_ptr,
                        irqp_ptr,
                        tlb_r_ptr,
                        tlb_w_ptr,
                        hw_perm_ptr,
                        hw_va_limit,
                        hit.eff_hw_perm_off,
                        hit.eff_hw_perm_end,
                        hit.is_mem32,
                        hit.non_ro_sizeof_block,
                    )
                } else {
                    // Cold / TLS-miss path: load snapshot, validate bounds, and populate TLS cache.
                    let snap_opt = engine.chain.load_snapshot();
                    let chain_opt = snap_opt.and_then(|s| s.chain);
                    let dtlb_opt = snap_opt.and_then(|s| s.dtlb);
                    let non_ro_opt = snap_opt.and_then(|s| s.non_ro);
                    let chain_ready = chain_opt.is_some();

                    let (xfer_epoch_off, xfer_epoch_valid) = if cpu_in_bounds
                        && let Some(snap) = snap_opt
                        && let Some(ep_end) = snap.xfer_epoch_end
                        && ep_end <= cpu_rem_len
                    {
                        (snap.xfer_epoch_off, true)
                    } else {
                        (0, false)
                    };

                    if xfer_epoch_valid {
                        let cur_epoch = unsafe {
                            u64::from_le(ptr::read_unaligned(
                                cpu_base_ptr.add(xfer_epoch_off) as *const u64,
                            ))
                        };
                        let state_epoch = state_word >> ENTER_STATE_XFER_EPOCH_SHIFT;
                        if (cur_epoch != state_epoch
                            || state_epoch == ENTER_STATE_XFER_EPOCH_SATURATED)
                            && cur_epoch != engine.last_xfer_epoch.load(Ordering::Acquire)
                        {
                            engine.sync_xfer_epoch(cur_epoch);
                            state_word = engine.enter_state_word().load(Ordering::Acquire);
                            linked_hw_mmu = (state_word & ENTER_STATE_LINKED_HW_MMU) != 0;
                            linked_sw_dtlb = (state_word & ENTER_STATE_LINKED_SW_DTLB) != 0;
                            need_hw_mmu = (has_mem && is_hw_mmu) || linked_hw_mmu;
                            need_sw_dtlb = (has_mem && !is_hw_mmu) || linked_sw_dtlb;
                            probe_hw_mmu = need_hw_mmu || (direct_fd_active && guest_va.is_some());
                            if !probe_hw_mmu {
                                gva_ptr = ptr::null_mut();
                                gva_len = 0;
                            }
                        }
                    }

                    let (tlb_r_ptr, tlb_w_ptr) = if cpu_in_bounds
                        && let Some(snap) = snap_opt
                        && let Some(dtlb) = snap.dtlb
                        && snap.dtlb_max_end.is_some_and(|e| e <= cpu_rem_len)
                    {
                        unsafe {
                            (
                                cpu_base_ptr.add(dtlb.tlb_r_off) as *const u8,
                                cpu_base_ptr.add(dtlb.tlb_w_off) as *const u8,
                            )
                        }
                    } else {
                        (ptr::null(), ptr::null())
                    };

                    let (eff_hw_perm_off, eff_hw_perm_end) = if hw_perm_off != 0 {
                        (hw_perm_off, blk_hw_perm_end)
                    } else if let Some(snap) = snap_opt
                        && let Some(chain) = snap.chain
                    {
                        (chain.hw_perm_off, snap.chain_hw_perm_end)
                    } else {
                        (0, None)
                    };

                    let (hw_perm_ptr, hw_va_limit) = if cpu_in_bounds && probe_hw_mmu {
                        unsafe {
                            read_hw_perm_live(
                                data_ptr,
                                data_len,
                                cpu_base_ptr,
                                cpu_rem_len,
                                gva_len,
                                eff_hw_perm_off,
                                eff_hw_perm_end,
                            )
                        }
                    } else {
                        (ptr::null(), 0)
                    };

                    let is_mem32 = dtlb_opt.is_none_or(|d| d.is_mem32);
                    // P0-3: Guard against null MMU pointers not only for the entry block itself
                    // (`has_mem`), but also when ANY live `TailLink`/`native_xfer` edge targets a
                    // `has_mem` HW-MMU or SW-DTLB block reachable via native tail-chaining.
                    if (need_hw_mmu && hw_perm_ptr.is_null())
                        || (need_sw_dtlb && (tlb_r_ptr.is_null() || tlb_w_ptr.is_null()))
                    {
                        if stats_on {
                            stats_record_handback_host_mem_miss(
                                x_ptr,
                                entry_slot_idx,
                                gva_ptr,
                                gva_len,
                                hw_perm_ptr,
                                hw_va_limit,
                                tlb_r_ptr,
                                mem0_ptr,
                                mem0_safe_limit,
                                is_mem32,
                            );
                            KWIR_COUNTERS.host_loop_ns.fetch_add(
                                stats_now_ns().saturating_sub(t_enter_start),
                                Ordering::Relaxed,
                            );
                        }
                        return jl << 8;
                    }

                    let non_ro_setup = if cpu_in_bounds
                        && let Some(snap) = snap_opt
                        && let Some(nr) = snap.non_ro
                        && snap.non_ro_xtlb_end.is_some_and(|e| e <= cpu_rem_len)
                    {
                        Some((
                            cpu_base_ptr as *const u8,
                            unsafe { cpu_base_ptr.add(nr.tlb_x_off) as *const u8 },
                            snap.non_ro_xtlb_set_mask,
                            snap.non_ro_block_op_tgen_off,
                            snap.non_ro_xtlb_stride_gen,
                            nr.sizeof_block,
                        ))
                    } else {
                        None
                    };

                    if is_region && !blk_ro_sealed {
                        let ok = non_ro_setup.is_some_and(|(_, _, _, _, _, sb)| {
                            (blk_max_block_off as usize)
                                .checked_add(sb)
                                .is_some_and(|e| e <= cpu_rem_len)
                        });
                        if !ok {
                            if stats_on {
                                stats_record_handback_host(
                                    HostHandbackReason::NonRoSetupFail,
                                    x_ptr,
                                    entry_slot_idx,
                                );
                                KWIR_COUNTERS.host_loop_ns.fetch_add(
                                    stats_now_ns().saturating_sub(t_enter_start),
                                    Ordering::Relaxed,
                                );
                            }
                            return jl << 8;
                        }
                    }

                    let irqp_ptr = if (is_self_loop || is_region || chain_ready) && irqp != 0 {
                        let ip_off = irqp as u64 as usize;
                        if ip_off.checked_add(4).is_some_and(|e| e <= data_len) {
                            unsafe { data_ptr.add(ip_off) as *const u8 }
                        } else {
                            (&raw const ZERO_IRQ_HOST) as *const u8
                        }
                    } else {
                        (&raw const ZERO_IRQ_HOST) as *const u8
                    };

                    let (eff_ce_off, eff_ce_end, eff_cur_off, eff_cur_end) = if is_region {
                        (cur_entry_off, blk_ce_end, cur_off, blk_cur_end)
                    } else if let Some(snap) = snap_opt
                        && let Some(chain) = snap.chain
                    {
                        (
                            chain.cur_entry_off,
                            snap.chain_ce_end,
                            chain.cur_off,
                            snap.chain_cur_end,
                        )
                    } else {
                        (0, None, 0, None)
                    };

                    let (init_cur_entry, init_cur_ptr, cur_entry_ptr) = if is_region || chain_ready
                    {
                        if !cpu_in_bounds
                            || !eff_ce_end.is_some_and(|e| e <= cpu_rem_len)
                            || !eff_cur_end.is_some_and(|e| e <= cpu_rem_len)
                        {
                            if stats_on {
                                stats_record_handback_host(
                                    HostHandbackReason::CurEntryOob,
                                    x_ptr,
                                    entry_slot_idx,
                                );
                                KWIR_COUNTERS.host_loop_ns.fetch_add(
                                    stats_now_ns().saturating_sub(t_enter_start),
                                    Ordering::Relaxed,
                                );
                            }
                            return jl << 8;
                        }
                        let cep = unsafe { cpu_base_ptr.add(eff_ce_off) as *mut u32 };
                        let cp = unsafe { cpu_base_ptr.add(eff_cur_off) as *mut i64 };
                        let ce = unsafe { u32::from_le(ptr::read_unaligned(cep as *const u32)) };
                        (ce, cp, cep)
                    } else {
                        (0u32, ptr::null_mut(), ptr::null_mut())
                    };

                    // If op 15 (`chain.reg4`) is registered on this store, live `TailLink`s /
                    // `native_xfer` entries may target `!ro_sealed` `v2` regions that dereference
                    // `ctx.cpu_ptr` / `ctx.tlb_x_ptr`. Guard safely before entering native code!
                    if non_ro_opt.is_some() && non_ro_setup.is_none() {
                        if stats_on {
                            stats_record_handback_host(
                                HostHandbackReason::NonRoSetupFail,
                                x_ptr,
                                entry_slot_idx,
                            );
                            KWIR_COUNTERS.host_loop_ns.fetch_add(
                                stats_now_ns().saturating_sub(t_enter_start),
                                Ordering::Relaxed,
                            );
                        }
                        return jl << 8;
                    }

                    // Validate `xfer` + `cur_slot` + `slot_ref` + `grow_threshold` bounds once
                    // via the precomputed `chain_core_max_end` before entering the chaining loop.
                    let chain_setup = if cpu_in_bounds
                        && let Some(snap) = snap_opt
                        && let (Some(chain), Some(slots)) = (snap.chain, slots_slice)
                        && !init_cur_ptr.is_null()
                        && !slots.is_empty()
                        && snap.chain_core_max_end.is_some_and(|e| e <= cpu_rem_len)
                    {
                        unsafe {
                            Some((
                                chain,
                                slots,
                                cpu_base_ptr.add(chain.xfer_off) as *const u8,
                                cpu_base_ptr.add(chain.cur_slot_off) as *mut u32,
                                cpu_base_ptr.add(chain.slot_ref_off),
                                cpu_base_ptr.add(chain.grow_thresh_off) as *const u32,
                            ))
                        }
                    } else {
                        None
                    };

                    let Some((
                        chain,
                        slots,
                        xfer_ptr,
                        cur_slot_ptr,
                        slot_ref_ptr,
                        grow_thresh_ptr,
                    )) = chain_setup
                    else {
                        // P0-2: If chaining was registered (`chain_opt.is_some()`), live blocks may
                        // hold patched `TailLink`s that dereference `cur_slot_ptr` / `slot_ref_ptr`.
                        // Hand back cleanly at op 0 instead of entering native code with null pointers!
                        if chain_opt.is_some() {
                            if stats_on {
                                stats_record_handback_host(
                                    HostHandbackReason::ChainSetupFail,
                                    x_ptr,
                                    entry_slot_idx,
                                );
                                KWIR_COUNTERS.host_loop_ns.fetch_add(
                                    stats_now_ns().saturating_sub(t_enter_start),
                                    Ordering::Relaxed,
                                );
                            }
                            return jl << 8;
                        }
                        let promote_candidate = if hot_thresh > 0
                            && let Some(cell) = entry_cell
                            && cell.bump_hot_hits(hot_thresh, true)
                        {
                            Some((entry_slot_idx, entry_fn as usize))
                        } else {
                            None
                        };
                        let mut ctx = NativeCtx::new_fast(
                            x_ptr,
                            gva_ptr,
                            hw_perm_ptr,
                            hw_va_limit,
                            irqp_ptr,
                            init_cur_entry,
                            0,
                            init_cur_ptr,
                            cur_entry_ptr,
                            ptr::null_mut(),
                            ptr::null_mut(),
                            cpu as u64,
                            mem0_ptr,
                            mem0_safe_limit,
                            tlb_r_ptr,
                            tlb_w_ptr,
                            entry_fn as usize,
                        );
                        // No chaining registered (`chain_opt.is_none()`): keep `native_xfer_ptr` null.
                        ctx.native_xfer_ptr = ptr::null();
                        if let Some((cp, txp, xmask, op_tgen, stride_gen, _)) = non_ro_setup {
                            ctx.cpu_ptr = cp;
                            ctx.tlb_x_ptr = txp;
                            ctx.xtlb_set_mask = xmask;
                            ctx.block_op_tgen_off = op_tgen;
                            ctx.xtlb_stride_gen = stride_gen;
                        }
                        host_syscall_ctx.is_mem32 = is_mem32;
                        if direct_fd_active {
                            ctx.syscall_fast_fn = nanocell_kwir_fast_syscall as *const () as usize;
                            ctx.syscall_host_data =
                                (&raw mut host_syscall_ctx) as *mut std::ffi::c_void;
                        }
                        let hop0_pc = if stats_on {
                            unsafe {
                                u64::from_le(ptr::read_unaligned(x_ptr.add(256) as *const u64))
                            }
                        } else {
                            0
                        };
                        let t0 = if stats_on { stats_now_ns() } else { 0 };
                        let use_trap_frame = super::hw_guard_page_enabled()
                            && guest_va.is_some()
                            && kwemu_clif::has_registered_trap_sites();
                        let (ret, did_trap) = if use_trap_frame {
                            unsafe {
                                kwemu_clif::call_with_trap_frame(
                                    tail_entry,
                                    entry_fn,
                                    &mut ctx as *mut NativeCtx,
                                    jl,
                                    init_cur_entry,
                                )
                            }
                        } else {
                            (
                                unsafe {
                                    tail_entry(
                                        entry_fn,
                                        &mut ctx as *mut NativeCtx,
                                        jl,
                                        init_cur_entry,
                                    )
                                },
                                false,
                            )
                        };
                        if did_trap
                            && let Some(cell) = entry_cell
                            && cell.bump_trap_faults()
                        {
                            engine.fallback_slot_from_guard_page(entry_slot_idx, ctx.cur_fn);
                        }
                        let hop_dt = if stats_on {
                            stats_now_ns().saturating_sub(t0)
                        } else {
                            0
                        };
                        if stats_on && kwir_stats_enabled() {
                            let raw_code = (ret & 0xff) as u32;
                            let mut adj_jl_left = ((ret as u64) >> 8) as i64;
                            let norm_code = if !is_region && raw_code >= 128 {
                                let k = (raw_code - 128) as u16;
                                if !blk_no_budget && blk_n_insn > k + 1 {
                                    adj_jl_left += i64::from(blk_n_insn - (k + 1));
                                }
                                65
                            } else {
                                raw_code
                            };
                            let (needs_meta_n_insn, insns_or_delta) = if norm_code < 64 {
                                (
                                    false,
                                    jl.saturating_sub(adj_jl_left).max(0) + i64::from(norm_code),
                                )
                            } else if is_region && blk_n_insn == 0 {
                                (true, jl.saturating_sub(adj_jl_left))
                            } else {
                                (
                                    false,
                                    (i64::from(blk_n_insn) + jl.saturating_sub(adj_jl_left)).max(0),
                                )
                            };
                            stats_record_non_chain_exit(
                                raw_code,
                                ((ret as u64) >> 8) as i64,
                                x_ptr,
                                irqp_ptr,
                                init_cur_ptr,
                                ctx.cur_entry,
                                ctx.cur_fn,
                                slots_slice,
                                entry_slot_idx,
                                entry_fn as usize,
                                is_region,
                                blk_ro_sealed,
                                blk_n_insn,
                                has_mem,
                                gva_ptr,
                                gva_len,
                                hw_perm_ptr,
                                hw_va_limit,
                                tlb_r_ptr,
                                mem0_ptr,
                                mem0_safe_limit,
                                host_syscall_ctx.is_mem32,
                            );
                            stats_flush_enter_time(
                                Some(Hop0TimeSample {
                                    pc: hop0_pc,
                                    slot: entry_slot_idx,
                                    fn_addr: entry_fn as usize,
                                    entry_m: init_cur_entry,
                                    is_region,
                                    ro_sealed: blk_ro_sealed,
                                    n_insn: blk_n_insn,
                                    needs_meta_n_insn,
                                    total_ns: hop_dt,
                                    insns_or_delta,
                                }),
                                None,
                            );
                            KWIR_COUNTERS
                                .native_jit_ns
                                .fetch_add(hop_dt, Ordering::Relaxed);
                            let enter_total_ns = stats_now_ns().saturating_sub(t_enter_start);
                            KWIR_COUNTERS
                                .host_loop_ns
                                .fetch_add(enter_total_ns.saturating_sub(hop_dt), Ordering::Relaxed);
                        }
                        if let Some((pslot, pfn)) = promote_candidate {
                            engine.try_enqueue_tier1_for_slot(pslot, pfn);
                        }
                        return ret;
                    };

                    let mut ctx_template = NativeCtx::new_fast(
                        ptr::null_mut(),
                        gva_ptr,
                        ptr::null(),
                        0,
                        ptr::null(),
                        0,
                        chain.npool_max as u32,
                        init_cur_ptr,
                        cur_entry_ptr,
                        cur_slot_ptr,
                        slot_ref_ptr,
                        cpu as u64,
                        mem0_ptr,
                        mem0_safe_limit,
                        tlb_r_ptr,
                        tlb_w_ptr,
                        0,
                    );
                    let eff_cold_probe_fn = if cached_cold_probe_fn != 0 {
                        cached_cold_probe_fn
                    } else {
                        engine.cold_sw_probe_fn.load(Ordering::Acquire)
                    };
                    let eff_cold_straddle_fn = if cached_cold_straddle_fn != 0 {
                        cached_cold_straddle_fn
                    } else {
                        engine.cold_sw_straddle_fn.load(Ordering::Acquire)
                    };
                    ctx_template.set_cold_helpers(eff_cold_probe_fn, eff_cold_straddle_fn);
                    ctx_template.native_xfer_ptr = if cached_nx_addr != 0 {
                        cached_nx_addr as *const TailLink
                    } else {
                        engine.native_xfer_ptr()
                    };
                    let non_ro_sizeof_block =
                        if let Some((cp, txp, xmask, op_tgen, stride_gen, sb)) = non_ro_setup {
                            ctx_template.cpu_ptr = cp;
                            ctx_template.tlb_x_ptr = txp;
                            ctx_template.xtlb_set_mask = xmask;
                            ctx_template.block_op_tgen_off = op_tgen;
                            ctx_template.xtlb_stride_gen = stride_gen;
                            sb
                        } else {
                            0
                        };
                    if direct_fd_active {
                        ctx_template.syscall_fast_fn =
                            nanocell_kwir_fast_syscall as *const () as usize;
                    }

                    let mut ctx = clone_native_ctx_template(&ctx_template);
                    ctx.x_ptr = x_ptr;
                    ctx.hw_perm_ptr = hw_perm_ptr;
                    ctx.hw_va_limit = hw_va_limit;
                    ctx.irqp_ptr = irqp_ptr;
                    ctx.cur_entry = init_cur_entry;
                    ctx.cur_fn = entry_fn as usize;

                    // Store template into thread-local cache for steady-state `enter()` hits.
                    ENTER_CTX_CACHE.with(|cell| {
                        let mut c = cell.borrow_mut();
                        c.engine_id = engine_id;
                        c.cpu_guest_addr = cpu as u64;
                        c.data_ptr = data_ptr as usize;
                        c.data_len = data_len;
                        c.state_word = state_word;
                        c.hw_perm_off = hw_perm_off as u32;
                        c.probe_hw_mmu = probe_hw_mmu;
                        c.gva_ptr = gva_ptr as usize;
                        c.gva_len = gva_len;
                        c.eff_ce_off = eff_ce_off;
                        c.eff_cur_off = eff_cur_off;
                        c.eff_hw_perm_off = eff_hw_perm_off;
                        c.eff_hw_perm_end = eff_hw_perm_end;
                        c.xfer_epoch_off = xfer_epoch_off;
                        c.xfer_epoch_valid = xfer_epoch_valid;
                        c.chain = chain;
                        c.is_mem32 = is_mem32;
                        c.non_ro_sizeof_block = non_ro_sizeof_block;
                        c.xfer_ptr = xfer_ptr;
                        c.grow_thresh_ptr = grow_thresh_ptr;
                        c.ctx_template = ctx_template;
                    });

                    (
                        ctx,
                        chain,
                        slots,
                        xfer_ptr,
                        cur_slot_ptr,
                        slot_ref_ptr,
                        grow_thresh_ptr,
                        init_cur_entry,
                        init_cur_ptr,
                        cur_entry_ptr,
                        irqp_ptr,
                        tlb_r_ptr,
                        tlb_w_ptr,
                        hw_perm_ptr,
                        hw_va_limit,
                        eff_hw_perm_off,
                        eff_hw_perm_end,
                        is_mem32,
                        non_ro_sizeof_block,
                    )
                };

                let cpu_ptr = cpu_base_ptr;
                let mut hw_mmu_probed = probe_hw_mmu;
                let mut promote_candidate: Option<(u32, usize)> = None;
                if hot_thresh > 0
                    && let Some(cell) = entry_cell
                    && cell.bump_hot_hits(hot_thresh, true)
                {
                    promote_candidate = Some((entry_slot_idx, entry_fn as usize));
                }
                host_syscall_ctx.is_mem32 = is_mem32;
                if direct_fd_active {
                    ctx.syscall_fast_fn = nanocell_kwir_fast_syscall as *const () as usize;
                    ctx.syscall_host_data = (&raw mut host_syscall_ctx) as *mut std::ffi::c_void;
                } else {
                    ctx.syscall_fast_fn = 0;
                    ctx.syscall_host_data = ptr::null_mut();
                }

                let mut cur_fn = entry_fn;
                let mut cur_is_region = is_region;
                let mut cur_n_insn = blk_n_insn;
                let mut cur_no_budget = blk_no_budget;
                let mut cur_grow_scale = lease.grow_scale;
                let mut cur_jl = jl;
                let mut cur_slot = entry_slot_idx;
                let mut cur_ro_sealed = blk_ro_sealed;
                let mut cur_has_mem = has_mem;

                // Per-`enter()` local timing accumulators (zero heap alloc / zero mutex lock
                // in the hot loop; completely skipped when `!stats_on`).
                let mut enter_native_ns: u64 = 0;
                let mut hop0_sample: Option<Hop0TimeSample> = None;
                let mut extra_time_samples: Option<FxHashMap<TimeSiteKey, (u64, u64, u64)>> = None;
                let mut is_first_hop = true;
                let mut cur_hop_pc: u64 = if stats_on {
                    unsafe { u64::from_le(ptr::read_unaligned(x_ptr.add(256) as *const u64)) }
                } else {
                    0
                };
                let mut cur_hop_n_insn: u16 = blk_n_insn;

                // Stack-resident buffers of newly patched
                // `(caller_slot, target_tidx, link_ptr, expected_fn)` tuples and newly
                // discovered `(pc, tidx, func, entry_m, eff_ninsn, slot_word)` targets
                // flushed into `KwirCompilerState` after the hot loop exits.
                // Left uninitialized (`MaybeUninit`) so hop-0 exits (~98% of `enter()` calls)
                // avoid ~1.2 KiB of dead stack zeroing before `tail_entry`.
                type NewLinkEntry = (u32, u32, usize, usize);
                type NewKnownEntry = (u64, u32, usize, u32, u32, u32);
                let mut new_links: [MaybeUninit<NewLinkEntry>; 16] =
                    [const { MaybeUninit::uninit() }; 16];
                let mut n_new_links: usize = 0;
                let mut new_known: [MaybeUninit<NewKnownEntry>; 16] =
                    [const { MaybeUninit::uninit() }; 16];
                let mut n_new_known: usize = 0;

                // 4-entry stack-resident L1 hot-target cache (valid for this single `enter()`
                // call since no compile/free/mprotect can happen on this vCPU until return).
                // Lazily populated (`l1_len` in `0..=4`) to eliminate eager stack initialization.
                let mut l1_cache: [MaybeUninit<(u64, u64, u32, NativeSlotMeta)>; 4] =
                    [const { MaybeUninit::uninit() }; 4];
                let mut l1_len: usize = 0;
                let mut cache_idx: usize = 0;

                let use_trap_frame = super::hw_guard_page_enabled()
                    && guest_va.is_some()
                    && kwemu_clif::has_registered_trap_sites();
                let final_ret = loop {
                    ctx.pending_link = ptr::null_mut();
                    ctx.cur_fn = cur_fn as usize;
                    let hop_t0 = if stats_on { stats_now_ns() } else { 0 };
                    let (ret, did_trap) = if use_trap_frame {
                        unsafe {
                            kwemu_clif::call_with_trap_frame(
                                tail_entry,
                                cur_fn,
                                &mut ctx as *mut NativeCtx,
                                cur_jl,
                                ctx.cur_entry,
                            )
                        }
                    } else {
                        (
                            unsafe {
                                tail_entry(
                                    cur_fn,
                                    &mut ctx as *mut NativeCtx,
                                    cur_jl,
                                    ctx.cur_entry,
                                )
                            },
                            false,
                        )
                    };
                    if did_trap {
                        let fault_fn = ctx.cur_fn;
                        if fault_fn == cur_fn as usize {
                            if let Some(cell) = slots.get(cur_slot as usize)
                                && cell.bump_trap_faults()
                            {
                                engine.fallback_slot_from_guard_page(cur_slot, fault_fn);
                            }
                        } else if fault_fn != 0 {
                            for (idx, cell) in slots.iter().enumerate() {
                                if cell.func.load(Ordering::Relaxed) == fault_fn {
                                    if cell.bump_trap_faults() {
                                        engine.fallback_slot_from_guard_page(idx as u32, fault_fn);
                                    }
                                    break;
                                }
                            }
                        }
                    }
                    let hop_dt = if stats_on {
                        stats_now_ns().saturating_sub(hop_t0)
                    } else {
                        0
                    };
                    let pending_link = ctx.pending_link;
                    let mut code = (ret & 0xff) as u32;
                    let mut jl_left = ((ret as u64) >> 8) as i64;

                    if stats_on {
                        enter_native_ns = enter_native_ns.saturating_add(hop_dt);
                        KWIR_COUNTERS.native_hops.fetch_add(1, Ordering::Relaxed);
                        if !cur_is_region && code >= 128 {
                            KWIR_COUNTERS
                                .exit_code_ge128
                                .fetch_add(1, Ordering::Relaxed);
                        } else if code == 64 {
                            KWIR_COUNTERS.exit_code64.fetch_add(1, Ordering::Relaxed);
                        } else if code == 65 {
                            KWIR_COUNTERS.exit_code65.fetch_add(1, Ordering::Relaxed);
                        }
                    }

                    if !cur_is_region && code >= 128 {
                        let k = (code - 128) as u16;
                        if !cur_no_budget && cur_n_insn > k + 1 {
                            jl_left += i64::from(cur_n_insn - (k + 1));
                        }
                        code = 65; // CODE_DONE_SIDE
                    }

                    if stats_on {
                        if is_first_hop {
                            is_first_hop = false;
                            let (needs_meta_n_insn, insns_or_delta) = if code < 64 {
                                (
                                    false,
                                    cur_jl.saturating_sub(jl_left).max(0) + i64::from(code),
                                )
                            } else if cur_is_region && cur_hop_n_insn == 0 {
                                (true, cur_jl.saturating_sub(jl_left))
                            } else {
                                (
                                    false,
                                    (i64::from(cur_hop_n_insn) + cur_jl.saturating_sub(jl_left))
                                        .max(0),
                                )
                            };
                            hop0_sample = Some(Hop0TimeSample {
                                pc: cur_hop_pc,
                                slot: cur_slot,
                                fn_addr: cur_fn as usize,
                                entry_m: init_cur_entry,
                                is_region: cur_is_region,
                                ro_sealed: cur_ro_sealed,
                                n_insn: cur_hop_n_insn,
                                needs_meta_n_insn,
                                total_ns: hop_dt,
                                insns_or_delta,
                            });
                        } else {
                            let hop_insns = if code < 64 {
                                (cur_jl.saturating_sub(jl_left).max(0) + i64::from(code)) as u64
                            } else {
                                (i64::from(cur_hop_n_insn) + cur_jl.saturating_sub(jl_left))
                                    .max(0) as u64
                            };
                            let key: TimeSiteKey = (
                                cur_hop_pc,
                                cur_slot,
                                cur_is_region,
                                cur_ro_sealed,
                                cur_hop_n_insn,
                            );
                            let map = extra_time_samples.get_or_insert_with(FxHashMap::default);
                            let entry = map.entry(key).or_insert((0, 0, 0));
                            entry.0 += 1;
                            entry.1 = entry.1.saturating_add(hop_dt);
                            entry.2 = entry.2.saturating_add(hop_insns);
                        }
                    }

                    if code != 64 && code != 65 {
                        if stats_on {
                            if code == 66 {
                                let exiting = resolve_exiting_slot_info(
                                    ctx.cur_fn,
                                    cur_slot_ptr,
                                    Some(slots),
                                    cur_slot,
                                    cur_fn as usize,
                                    cur_is_region,
                                    cur_ro_sealed,
                                    cur_n_insn,
                                    cur_has_mem,
                                );
                                stats_record_stop66_native(x_ptr, irqp_ptr, &exiting, jl_left);
                            } else if code == 67 {
                                KWIR_COUNTERS.syscall_exits.fetch_add(1, Ordering::Relaxed);
                            } else if code < 64 {
                                let exiting = resolve_exiting_slot_info(
                                    ctx.cur_fn,
                                    cur_slot_ptr,
                                    Some(slots),
                                    cur_slot,
                                    cur_fn as usize,
                                    cur_is_region,
                                    cur_ro_sealed,
                                    cur_n_insn,
                                    cur_has_mem,
                                );
                                stats_record_handback_native(
                                    code,
                                    x_ptr,
                                    init_cur_ptr,
                                    ctx.cur_entry,
                                    &exiting,
                                    gva_ptr,
                                    gva_len,
                                    hw_perm_ptr,
                                    hw_va_limit,
                                    tlb_r_ptr,
                                    mem0_ptr,
                                    mem0_safe_limit,
                                    host_syscall_ctx.is_mem32,
                                );
                            }
                        }
                        break (jl_left << 8) | i64::from(code);
                    }

                    let npc =
                        unsafe { u64::from_le(ptr::read_unaligned(x_ptr.add(256) as *const u64)) };

                    let mut l1_hit = None;
                    for slot in &l1_cache[..l1_len] {
                        // SAFETY: `l1_cache[..l1_len]` entries are initialized in order `0..l1_len`.
                        let entry = unsafe { slot.assume_init_ref() };
                        if entry.0 == npc {
                            l1_hit = Some((entry.1, entry.2, entry.3));
                            break;
                        }
                    }
                    let (info, tidx, next_meta, miss_slot_cell) = if let Some((
                        hit_info,
                        hit_tidx,
                        hit_meta,
                    )) = l1_hit
                    {
                        (hit_info, hit_tidx, hit_meta, None)
                    } else {
                        // Miss: probe 2-way `cpu.priv.jit.xfer` cache directly in host RAM.
                        let xs = (((npc >> 2) ^ (npc >> 13)) as usize) & 2047;
                        let info = unsafe {
                            let w = xfer_ptr.add(xs * 32);
                            if u64::from_le(ptr::read_unaligned(w as *const u64)) == npc {
                                u64::from_le(ptr::read_unaligned(w.add(8) as *const u64))
                            } else if u64::from_le(ptr::read_unaligned(w.add(16) as *const u64))
                                == npc
                            {
                                u64::from_le(ptr::read_unaligned(w.add(24) as *const u64))
                            } else {
                                if stats_on {
                                    KWIR_COUNTERS
                                        .xfer_miss_not_compiled
                                        .fetch_add(1, Ordering::Relaxed);
                                    stats_record_taillink_miss_target(
                                        npc,
                                        "xfer_miss_not_compiled",
                                    );
                                }
                                break (jl_left << 8) | i64::from(code);
                            }
                        };
                        let tidx = (info >> 48) as usize;
                        let Some(slot_cell) = slots.get(tidx) else {
                            if stats_on {
                                KWIR_COUNTERS
                                    .xfer_hit_not_kwir
                                    .fetch_add(1, Ordering::Relaxed);
                                stats_record_taillink_miss_target(npc, "xfer_hit_not_kwir");
                            }
                            break (jl_left << 8) | i64::from(code);
                        };
                        let next_meta = slot_cell.load();
                        if next_meta.func == 0 {
                            if stats_on {
                                KWIR_COUNTERS
                                    .xfer_hit_not_kwir
                                    .fetch_add(1, Ordering::Relaxed);
                                stats_record_taillink_miss_target(npc, "xfer_hit_not_kwir");
                            }
                            break (jl_left << 8) | i64::from(code);
                        }
                        l1_cache[cache_idx & 3].write((npc, info, tidx as u32, next_meta));
                        cache_idx = cache_idx.wrapping_add(1);
                        if l1_len < 4 {
                            l1_len += 1;
                        }
                        (info, tidx as u32, next_meta, Some(slot_cell))
                    };

                    // Lazy HW-MMU setup on the rare host-chaining hop from a non-HW-MMU
                    // entry block into a HW-MMU `has_mem` target (`< 1%` of enters).
                    if next_meta.has_mem
                        && next_meta.is_hw_mmu
                        && hw_perm_ptr.is_null()
                        && !hw_mmu_probed
                    {
                        hw_mmu_probed = true;
                        if let Some(ref gm) = guest_va {
                            let gd = gm.data();
                            gva_ptr = gd.as_ptr().cast::<u8>().cast_mut();
                            gva_len = gd.len() as u64;
                        }
                        let (p, lim) = unsafe {
                            read_hw_perm_live(
                                data_ptr,
                                data_len,
                                cpu_base_ptr,
                                cpu_rem_len,
                                gva_len,
                                eff_hw_perm_off,
                                eff_hw_perm_end,
                            )
                        };
                        if !p.is_null() {
                            hw_perm_ptr = p;
                            hw_va_limit = lim;
                            ctx.guest_va_ptr = gva_ptr;
                            ctx.hw_perm_ptr = hw_perm_ptr;
                            ctx.hw_va_limit = hw_va_limit;
                        }
                    }

                    let next_mem_ok = !next_meta.has_mem
                        || if next_meta.is_hw_mmu {
                            !hw_perm_ptr.is_null()
                        } else {
                            !tlb_r_ptr.is_null() && !tlb_w_ptr.is_null()
                        };
                    let next_non_ro_ok = !next_meta.is_region
                        || next_meta.ro_sealed
                        || (non_ro_sizeof_block > 0
                            && (next_meta.max_block_off as usize)
                                .checked_add(non_ro_sizeof_block)
                                .is_some_and(|e| e <= cpu_rem_len));
                    if next_meta.func == 0 || !next_mem_ok || !next_non_ro_ok {
                        if kwir_stats_enabled() {
                            if next_meta.func == 0 {
                                KWIR_COUNTERS
                                    .xfer_hit_not_kwir
                                    .fetch_add(1, Ordering::Relaxed);
                                stats_record_taillink_miss_target(npc, "xfer_hit_not_kwir");
                            } else {
                                KWIR_COUNTERS
                                    .xfer_hit_mem_or_non_ro_blocked
                                    .fetch_add(1, Ordering::Relaxed);
                                stats_record_taillink_miss_target(
                                    npc,
                                    "xfer_hit_mem_or_non_ro_blocked",
                                );
                            }
                        }
                        break (jl_left << 8) | i64::from(code);
                    }

                    let boff = ((info & 0xfffff) << 3) as usize;
                    let entry_m = ((info >> 20) & 31) as u32;
                    let target_ninsn = ((info >> 25) & 0x7f) as i64;
                    let slot_word = (info >> 32) as u32;
                    let target_pool_slot = (slot_word & 0x7fff) as usize;
                    let eff_ninsn = if next_meta.no_budget {
                        0u32
                    } else {
                        target_ninsn as u32
                    };

                    let next_tail_ok = if next_meta.is_region {
                        // `!ro_sealed` `v2` regions run `emit_non_ro_is_stale` on EVERY
                        // entry (including via `TailLink` / `native_xfer` / `SharedPicExit`),
                        // refunding `mem.n_insn` and bailing with `CODE_DONE_STOP (66)` if
                        // `Block.op` or `tlb_x.gen` is stale; `next_non_ro_ok` above already
                        // verified `non_ro_sizeof_block > 0` and `max_block_off` bounds.
                        next_meta.ro_sealed || non_ro_sizeof_block > 0
                    } else {
                        next_meta.ro_sealed && entry_m == 0 && !next_meta.has_side_exit
                    };

                    let mut bumped_this_hop = false;
                    if let Some(slot_cell) = miss_slot_cell {
                        if hot_thresh > 0 {
                            bumped_this_hop = true;
                            if slot_cell.bump_hot_hits(hot_thresh, promote_candidate.is_none()) {
                                promote_candidate = Some((tidx, next_meta.func));
                            }
                        }
                        // CRITICAL SMC safety: ONLY record `v2` regions (`ro_sealed`, or
                        // `!ro_sealed` with `non_ro_setup` + entry stale check) or `ro_sealed`
                        // `!has_side_exit` `v1` blocks (`entry_m == 0`, closed OR open) into
                        // `known_targets` — NEVER `!ro_sealed` `v1` blocks or `v1` blocks with
                        // legacy `SideExit`! Open `ro_sealed` `v1` targets preserve open-slot
                        // growth accounting via `*cur_slot_ptr` (bit 15 == 0) on exit, and
                        // `unlink_slot_locked` clears all incoming links when they grow to `v2`.
                        if next_tail_ok && n_new_known < new_known.len() {
                            let entry_bit = 1u32 << entry_m;
                            if (slot_cell.known_entry_mask.load(Ordering::Relaxed) & entry_bit) == 0
                            {
                                slot_cell
                                    .known_entry_mask
                                    .fetch_or(entry_bit, Ordering::Relaxed);
                                new_known[n_new_known].write((
                                    npc,
                                    tidx,
                                    next_meta.func,
                                    entry_m,
                                    eff_ninsn,
                                    slot_word,
                                ));
                                n_new_known += 1;
                            }
                        }
                    }

                    // Open-region exit-growth accounting (mirrors `jitcore.chainOut`).
                    let live_slot_word =
                        unsafe { u32::from_le(ptr::read_unaligned(cur_slot_ptr)) };
                    let own_slot = (live_slot_word & 0xffff) as u16;
                    let caller_slot = live_slot_word >> 16;
                    if own_slot < 0x8000 && usize::from(own_slot) != target_pool_slot {
                        if kwir_stats_enabled() {
                            KWIR_COUNTERS
                                .source_open_slot_skip
                                .fetch_add(1, Ordering::Relaxed);
                        }
                        let hits_off = boff.saturating_add(chain.block_hits_off);
                        if hits_off + 4 <= cpu_rem_len {
                            // P1-8 / Wave-4: If native `TailLink` / `native_xfer` hops changed
                            // the active block (e.g. closed `v2` -> open `v1`) before reaching
                            // this open exit, load `grow_scale` from the live slot (`caller_slot`)
                            // instead of reusing the entry block's stale `cur_grow_scale`.
                            let eff_grow_scale =
                                if ctx.cur_fn != cur_fn as usize || caller_slot != cur_slot {
                                    slots
                                        .get(caller_slot as usize)
                                        .map(|c| c.load().grow_scale)
                                        .filter(|&gs| gs > 0)
                                        .unwrap_or(1)
                                } else {
                                    cur_grow_scale
                                };
                            let hits_ptr = unsafe { cpu_ptr.add(hits_off) as *mut u32 };
                            let h = unsafe {
                                u32::from_le(ptr::read_unaligned(hits_ptr)).wrapping_add(1)
                            };
                            let gth =
                                unsafe { u32::from_le(ptr::read_unaligned(grow_thresh_ptr)) };
                            let mult = u32::try_from(
                                u64::from(eff_grow_scale.clamp(1, 2))
                                    << chain.chain_grow_shift.min(31),
                            )
                            .unwrap_or(u32::MAX);
                            let need = gth.saturating_mul(mult);
                            unsafe {
                                ptr::write_unaligned(hits_ptr, h.to_le());
                            }
                            if h >= need {
                                if kwir_stats_enabled() {
                                    KWIR_COUNTERS.grow_break.fetch_add(1, Ordering::Relaxed);
                                    stats_record_taillink_miss_target(npc, "grow_break");
                                }
                                break (jl_left << 8) | i64::from(code);
                            }
                        }
                        if kwir_stats_enabled() && !pending_link.is_null() {
                            stats_record_taillink_miss_target(npc, "source_open_slot");
                        }
                    } else if own_slot >= 0x8000
                        && n_new_links < new_links.len()
                        && next_tail_ok
                    {
                        if !pending_link.is_null() {
                            // Case A: Source region/block is CLOSED (`own_slot >= 0x8000`) and
                            // target is an `ro_sealed` `v2` region (or `!ro_sealed` `v2` with
                            // `non_ro_setup`) or `ro_sealed` `!has_side_exit` `v1` block (writes
                            // `-1` to `*cur_ptr` and never returns `CODE_SIDE`):
                            // patch an empty `TailLink` slot once (fill slot 0 once, fill slot 1
                            // once, stop thrashing megamorphic `BR xReg` sites).
                            unsafe {
                                let fn_ptr = &raw mut (*pending_link).target_fn;
                                let cur_target_fn =
                                    AtomicUsize::from_ptr(fn_ptr).load(Ordering::Acquire);
                                if cur_target_fn == 0 {
                                    engine.note_linked_target_mmu(
                                        next_meta.has_mem,
                                        next_meta.is_hw_mmu,
                                    );
                                    engine.has_any_links.store(true, Ordering::Release);
                                    ptr::write(&raw mut (*pending_link).target_pc, npc);
                                    ptr::write(
                                        &raw mut (*pending_link).entry_and_ninsn,
                                        u64::from(entry_m) | (u64::from(eff_ninsn) << 32),
                                    );
                                    ptr::write(
                                        &raw mut (*pending_link).slot_word,
                                        u64::from(slot_word),
                                    );
                                    AtomicUsize::from_ptr(fn_ptr)
                                        .store(next_meta.func, Ordering::Release);
                                    new_links[n_new_links].write((
                                        caller_slot,
                                        tidx,
                                        pending_link as usize,
                                        next_meta.func,
                                    ));
                                    n_new_links += 1;
                                    if kwir_stats_enabled() {
                                        KWIR_COUNTERS
                                            .taillink_patched
                                            .fetch_add(1, Ordering::Relaxed);
                                    }
                                    // A region linked as a closed `TailLink` target will bypass
                                    // `enter()` on future hops; count the link towards Tier-1
                                    // promotion once per hop (skip if `miss_slot_cell` already
                                    // counted this hop).
                                    if !bumped_this_hop
                                        && hot_thresh > 0
                                        && let Some(tcell) = slots.get(tidx as usize)
                                        && tcell
                                            .bump_hot_hits(hot_thresh, promote_candidate.is_none())
                                    {
                                        promote_candidate = Some((tidx, next_meta.func));
                                    }
                                } else if kwir_stats_enabled() {
                                    KWIR_COUNTERS
                                        .taillink_already_filled_pic_miss
                                        .fetch_add(1, Ordering::Relaxed);
                                    stats_record_taillink_miss_target(npc, "taillink_pic_miss");
                                }
                            }
                        } else if code == 64
                            && !unsafe {
                                AtomicU32::from_ptr(irqp_ptr as *mut u32).load(Ordering::Relaxed)
                                    != 0
                            }
                            && (next_meta.no_budget || jl_left >= target_ninsn)
                        {
                            // Case B: Closed region/block exited via a megamorphic 2-way PIC miss
                            // whose `NATIVE_XFER_WAYS`-way `native_xfer` probe missed (NOT a
                            // budget/IRQ return). Populate `native_xfer[set * NATIVE_XFER_WAYS + w]`:
                            // - If `npc` is already present in any way `0..NATIVE_XFER_WAYS`:
                            //   update in place if metadata/fn changed (no collision).
                            // - Else install into the first empty way (`target_fn == 0`).
                            // - Else (all `NATIVE_XFER_WAYS` ways occupied by other PCs): track
                            //   the miss streak for `(set, npc)`. Misses 1..7 preserve occupied
                            //   ways (preventing 1-shot cold thrash); once streak reaches
                            //   `NATIVE_XFER_EVICT_STREAK` (8), evict a round-robin victim way.
                            if let Some(nx_table) = engine.native_xfer.get() {
                                let nx_base = nx_table.as_mut_ptr();
                                let set = native_xfer_set_idx(npc);
                                let base = set * NATIVE_XFER_WAYS;
                                let expected_en =
                                    u64::from(entry_m) | (u64::from(eff_ninsn) << 32);
                                let expected_sw = u64::from(slot_word);
                                unsafe {
                                    let mut existing = None;
                                    let mut first_empty = None;
                                    for w in 0..NATIVE_XFER_WAYS {
                                        let entry_ptr = nx_base.add(base + w);
                                        let fn_atomic =
                                            AtomicUsize::from_ptr(&raw mut (*entry_ptr).target_fn);
                                        let way_fn = fn_atomic.load(Ordering::Acquire);
                                        if way_fn != 0 {
                                            if ptr::read(&raw const (*entry_ptr).target_pc) == npc {
                                                existing = Some((entry_ptr, fn_atomic, way_fn));
                                                break;
                                            }
                                        } else if first_empty.is_none() {
                                            first_empty = Some((entry_ptr, fn_atomic));
                                        }
                                    }
                                    if let Some((entry_ptr, fn_atomic, way_fn)) = existing {
                                        if way_fn != next_meta.func
                                            || ptr::read(&raw const (*entry_ptr).entry_and_ninsn)
                                                != expected_en
                                            || ptr::read(&raw const (*entry_ptr).slot_word)
                                                != expected_sw
                                        {
                                            engine.note_linked_target_mmu(
                                                next_meta.has_mem,
                                                next_meta.is_hw_mmu,
                                            );
                                            engine.has_any_links.store(true, Ordering::Release);
                                            fn_atomic.store(0, Ordering::Release);
                                            ptr::write(
                                                &raw mut (*entry_ptr).entry_and_ninsn,
                                                expected_en,
                                            );
                                            ptr::write(
                                                &raw mut (*entry_ptr).slot_word,
                                                expected_sw,
                                            );
                                            fn_atomic.store(next_meta.func, Ordering::Release);
                                            new_links[n_new_links].write((
                                                u32::MAX,
                                                tidx,
                                                entry_ptr as usize,
                                                next_meta.func,
                                            ));
                                            n_new_links += 1;
                                        }
                                    } else if let Some((entry_ptr, fn_atomic)) = first_empty {
                                        engine.note_linked_target_mmu(
                                            next_meta.has_mem,
                                            next_meta.is_hw_mmu,
                                        );
                                        engine.has_any_links.store(true, Ordering::Release);
                                        ptr::write(&raw mut (*entry_ptr).target_pc, npc);
                                        ptr::write(
                                            &raw mut (*entry_ptr).entry_and_ninsn,
                                            expected_en,
                                        );
                                        ptr::write(
                                            &raw mut (*entry_ptr).slot_word,
                                            expected_sw,
                                        );
                                        fn_atomic.store(next_meta.func, Ordering::Release);
                                        new_links[n_new_links].write((
                                            u32::MAX,
                                            tidx,
                                            entry_ptr as usize,
                                            next_meta.func,
                                        ));
                                        n_new_links += 1;
                                        if kwir_stats_enabled() {
                                            KWIR_COUNTERS
                                                .native_xfer_patched
                                                .fetch_add(1, Ordering::Relaxed);
                                        }
                                        if !bumped_this_hop
                                            && hot_thresh > 0
                                            && let Some(tcell) = slots.get(tidx as usize)
                                            && tcell.bump_hot_hits(
                                                hot_thresh,
                                                promote_candidate.is_none(),
                                            )
                                        {
                                            promote_candidate = Some((tidx, next_meta.func));
                                        }
                                    } else if let Some(victim_way) =
                                        nx_table.record_collision(set, npc)
                                    {
                                        let entry_ptr = nx_base.add(base + victim_way);
                                        let fn_atomic =
                                            AtomicUsize::from_ptr(&raw mut (*entry_ptr).target_fn);
                                        engine.note_linked_target_mmu(
                                            next_meta.has_mem,
                                            next_meta.is_hw_mmu,
                                        );
                                        engine.has_any_links.store(true, Ordering::Release);
                                        fn_atomic.store(0, Ordering::Release);
                                        ptr::write(&raw mut (*entry_ptr).target_pc, npc);
                                        ptr::write(
                                            &raw mut (*entry_ptr).entry_and_ninsn,
                                            expected_en,
                                        );
                                        ptr::write(
                                            &raw mut (*entry_ptr).slot_word,
                                            expected_sw,
                                        );
                                        fn_atomic.store(next_meta.func, Ordering::Release);
                                        new_links[n_new_links].write((
                                            u32::MAX,
                                            tidx,
                                            entry_ptr as usize,
                                            next_meta.func,
                                        ));
                                        n_new_links += 1;
                                        if kwir_stats_enabled() {
                                            KWIR_COUNTERS
                                                .native_xfer_patched
                                                .fetch_add(1, Ordering::Relaxed);
                                        }
                                        if !bumped_this_hop
                                            && hot_thresh > 0
                                            && let Some(tcell) = slots.get(tidx as usize)
                                            && tcell.bump_hot_hits(
                                                hot_thresh,
                                                promote_candidate.is_none(),
                                            )
                                        {
                                            promote_candidate = Some((tidx, next_meta.func));
                                        }
                                    } else if kwir_stats_enabled() {
                                        KWIR_COUNTERS
                                            .native_xfer_collision_skip
                                            .fetch_add(1, Ordering::Relaxed);
                                        stats_record_taillink_miss_target(
                                            npc,
                                            "native_xfer_collision",
                                        );
                                    }
                                }
                            }
                        }
                    } else if stats_on {
                        if own_slot < 0x8000 {
                            KWIR_COUNTERS
                                .source_open_slot_skip
                                .fetch_add(1, Ordering::Relaxed);
                            if !pending_link.is_null() {
                                stats_record_taillink_miss_target(npc, "source_open_slot");
                            }
                        } else if !next_tail_ok {
                            if !next_meta.ro_sealed {
                                KWIR_COUNTERS
                                    .target_not_ro_sealed_skip
                                    .fetch_add(1, Ordering::Relaxed);
                                if !pending_link.is_null() || code == 64 {
                                    stats_record_taillink_miss_target(npc, "target_not_ro_sealed");
                                }
                            } else if !next_meta.is_region {
                                KWIR_COUNTERS
                                    .target_is_v1_skip
                                    .fetch_add(1, Ordering::Relaxed);
                                if !pending_link.is_null() || code == 64 {
                                    stats_record_taillink_miss_target(npc, "target_is_v1");
                                }
                            }
                        }
                    }

                    // Poll IRQ pending & budget before entering target region.
                    let irq_nz = unsafe {
                        AtomicU32::from_ptr(irqp_ptr as *mut u32).load(Ordering::Relaxed) != 0
                    };
                    if irq_nz {
                        if kwir_stats_enabled() {
                            KWIR_COUNTERS.irq_break.fetch_add(1, Ordering::Relaxed);
                            stats_record_taillink_miss_target(npc, "irq_break");
                        }
                        break (jl_left << 8) | i64::from(code);
                    }
                    if !next_meta.no_budget && jl_left < target_ninsn {
                        if kwir_stats_enabled() {
                            KWIR_COUNTERS.budget_break.fetch_add(1, Ordering::Relaxed);
                            stats_record_taillink_miss_target(npc, "budget_break");
                        }
                        break (jl_left << 8) | i64::from(code);
                    }

                    if !next_meta.no_budget {
                        jl_left -= target_ninsn;
                    }
                    unsafe {
                        ptr::write_unaligned(
                            init_cur_ptr,
                            ((cpu as u64).wrapping_add(boff as u64) as i64).to_le(),
                        );
                        ptr::write_unaligned(cur_entry_ptr, entry_m.to_le());
                        ptr::write_unaligned(cur_slot_ptr, slot_word.to_le());
                        if target_pool_slot < chain.npool_max {
                            ptr::write(slot_ref_ptr.add(target_pool_slot), 1u8);
                        }
                    }
                    ctx.cur_entry = entry_m;
                    ctx.cur_fn = next_meta.func;
                    cur_fn = unsafe { std::mem::transmute::<usize, NativeBlockFn>(next_meta.func) };
                    cur_is_region = next_meta.is_region;
                    cur_n_insn = next_meta.n_insn;
                    cur_no_budget = next_meta.no_budget;
                    cur_grow_scale = next_meta.grow_scale;
                    cur_slot = tidx;
                    cur_jl = jl_left;
                    if stats_on {
                        KWIR_COUNTERS
                            .host_chain_hops
                            .fetch_add(1, Ordering::Relaxed);
                        cur_ro_sealed = next_meta.ro_sealed;
                        cur_has_mem = next_meta.has_mem;
                        cur_hop_pc = npc;
                        cur_hop_n_insn = target_ninsn as u16;
                    }
                };

                if n_new_links > 0 || n_new_known > 0 {
                    // SAFETY: `new_links[..n_new_links]` and `new_known[..n_new_known]` were all
                    // initialized via `.write(...)` inside the chaining loop above.
                    let links_slice = unsafe {
                        std::slice::from_raw_parts(
                            new_links.as_ptr().cast::<NewLinkEntry>(),
                            n_new_links,
                        )
                    };
                    let known_slice = unsafe {
                        std::slice::from_raw_parts(
                            new_known.as_ptr().cast::<NewKnownEntry>(),
                            n_new_known,
                        )
                    };
                    engine.record_links_and_known(links_slice, known_slice);
                }
                if let Some((pslot, pfn)) = promote_candidate {
                    engine.try_enqueue_tier1_for_slot(pslot, pfn);
                }
                if stats_on && kwir_stats_enabled() {
                    if hop0_sample.is_some() || extra_time_samples.is_some() {
                        stats_flush_enter_time(hop0_sample, extra_time_samples);
                    }
                    KWIR_COUNTERS
                        .native_jit_ns
                        .fetch_add(enter_native_ns, Ordering::Relaxed);
                    let enter_total_ns = stats_now_ns().saturating_sub(t_enter_start);
                    KWIR_COUNTERS.host_loop_ns.fetch_add(
                        enter_total_ns.saturating_sub(enter_native_ns),
                        Ordering::Relaxed,
                    );
                }
                final_ret
            },
        )
    }

    #[cfg(test)]
    pub(crate) fn slot_func_ptr(&self, slot: u32) -> usize {
        self.slots
            .get()
            .and_then(|s| s.get(slot as usize))
            .map_or(0, |c| c.func.load(Ordering::Acquire))
    }

    #[cfg(test)]
    fn block_refcount(&self, func: usize) -> u32 {
        lock_or_recover(&self.compiler)
            .native_block_refs
            .get(&func)
            .map_or(0, |&(rc, _)| rc)
    }

    #[cfg(test)]
    fn set_cache_max_bytes_for_test(&self, max_bytes: usize) {
        lock_or_recover(&self.compiler).cache_max_bytes = max_bytes;
    }

    #[cfg(test)]
    fn known_target_fn(&self, pc: u64) -> Option<usize> {
        lock_or_recover(&self.compiler)
            .known_targets
            .get(&pc)
            .map(|&(_, f, ..)| f)
    }

    #[cfg(test)]
    fn is_tier1_in_flight(&self, func: usize) -> bool {
        lock_or_recover(&self.compiler)
            .tier1_in_flight
            .contains(&func)
    }

    #[cfg(test)]
    fn clear_cache_for_test(&self) {
        let mut st = lock_or_recover(&self.compiler);
        let drained: Vec<(u64, usize)> = st.cache_order.drain(..).collect();
        st.cache.clear();
        st.cache_bytes = 0;
        for (_, old_fn) in drained {
            st.release_native_block(old_fn);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use kwemu_clif::{
        FLAG_HAS_MEM, FLAG_HW_MMU, FLAG_MEM32, FLAG_PIC_PC, FLAG_RO_SEALED, IrOp, IrTy,
        KWIR_HEADER_SIZE, KWIR_INST_SIZE, KWIR_VERSION, NO_VAL,
    };
    use wasmtime::{Config, Engine, MemoryType, Store};

    struct TestInst {
        op: IrOp,
        ty: IrTy,
        fl: u8,
        aux: u8,
        a: u16,
        b: u16,
        c: u16,
        aux16: u16,
    }

    fn wi(op: IrOp, ty: IrTy, aux: u8, a: u16, b: u16, c: u16, aux16: u16) -> TestInst {
        TestInst {
            op,
            ty,
            fl: 0,
            aux,
            a,
            b,
            c,
            aux16,
        }
    }

    fn encode_kwir_v1(
        insts: &[TestInst],
        imms: &[u64],
        pc_base: u64,
        hw_perm_off: u32,
        n_insn: u16,
        flags: u16,
    ) -> Vec<u8> {
        let mut buf = Vec::with_capacity(
            KWIR_HEADER_SIZE + imms.len() * 8 + insts.len() * KWIR_INST_SIZE,
        );
        buf.extend_from_slice(&KWIR_MAGIC.to_le_bytes());
        buf.extend_from_slice(&KWIR_VERSION.to_le_bytes());
        buf.extend_from_slice(&flags.to_le_bytes());
        buf.extend_from_slice(&(insts.len() as u16).to_le_bytes());
        buf.extend_from_slice(&(imms.len() as u16).to_le_bytes());
        buf.extend_from_slice(&n_insn.to_le_bytes());
        buf.extend_from_slice(&0u16.to_le_bytes()); // end_pc_offset
        buf.extend_from_slice(&0u16.to_le_bytes()); // start_pc_offset
        buf.extend_from_slice(&0u16.to_le_bytes()); // handback_op
        buf.extend_from_slice(&0u32.to_le_bytes()); // read_mask
        buf.extend_from_slice(&0u32.to_le_bytes()); // write_mask
        buf.extend_from_slice(&hw_perm_off.to_le_bytes());
        buf.extend_from_slice(&pc_base.to_le_bytes());
        assert_eq!(buf.len(), KWIR_HEADER_SIZE);
        for &imm in imms {
            buf.extend_from_slice(&imm.to_le_bytes());
        }
        for inst in insts {
            buf.push(inst.op as u8);
            buf.push(inst.ty as u8);
            buf.push(inst.fl);
            buf.push(inst.aux);
            buf.extend_from_slice(&inst.a.to_le_bytes());
            buf.extend_from_slice(&inst.b.to_le_bytes());
            buf.extend_from_slice(&inst.c.to_le_bytes());
            buf.extend_from_slice(&inst.aux16.to_le_bytes());
        }
        buf
    }

    fn write_u64_shared(mem: &SharedMemory, off: usize, val: u64) {
        let ptr = mem.data().as_ptr().cast::<u8>().cast_mut();
        unsafe {
            ptr::write_unaligned(ptr.add(off) as *mut u64, val.to_le());
        }
    }

    fn read_u64_shared(mem: &SharedMemory, off: usize) -> u64 {
        let ptr = mem.data().as_ptr().cast::<u8>();
        unsafe { u64::from_le(ptr::read_unaligned(ptr.add(off) as *const u64)) }
    }

    fn test_dtlb_idx(vpn: u64) -> usize {
        ((vpn ^ ((vpn >> 15) << 8)) & 0x3fff) as usize
    }

    fn init_empty_dtlb(mem: &SharedMemory, base_off: usize) {
        for i in 0..SW_DTLB_LEN {
            write_u64_shared(mem, base_off + i * 16, u64::MAX);
            write_u64_shared(mem, base_off + i * 16 + 8, 0);
        }
    }

    fn map_dtlb_page(
        mem: &SharedMemory,
        base_off: usize,
        guest_va_page: u64,
        host_off: u64,
        code_flag: bool,
    ) {
        let vpn = guest_va_page >> 12;
        let idx = test_dtlb_idx(vpn);
        let tag = vpn | if code_flag { 1u64 << 63 } else { 0 };
        write_u64_shared(mem, base_off + idx * 16, tag);
        write_u64_shared(
            mem,
            base_off + idx * 16 + 8,
            host_off.wrapping_sub(guest_va_page),
        );
    }

    #[test]
    fn kwir_magic_detection() {
        assert!(!is_kwir_stream(&[]));
        assert!(!is_kwir_stream(b"KWI"));
        assert!(!is_kwir_stream(b"\x00asm\x01\x00\x00\x00"));
        assert!(is_kwir_stream(b"KWIR"));
        assert!(is_kwir_stream(b"KWIR\x01\x00\x00\x00"));
    }

    #[test]
    fn kwir_engine_compiles_executes_and_invalidates_slot() {
        let mut cfg = Config::new();
        cfg.shared_memory(true);
        let engine = Engine::new(&cfg).expect("wasmtime engine");
        // 32 pages = 2 MiB so `hw_perm` (`1 MiB + 2 B`) fits cleanly inside `memory 0`.
        let mem0 =
            SharedMemory::new(&engine, MemoryType::shared(32, 32).unwrap()).expect("mem0");
        let gva = SharedMemory::new(&engine, MemoryType::shared(65536, 65536).unwrap())
            .expect("guest_va 4GiB");
        let mut store = Store::new(&engine, ());

        let kwir = KwirEngine::new();

        // 1. Pure register arithmetic KWIR v1 block: X1 = X0 + 42; goto 0x5000_0000
        let arith_imms = [42u64, 0x5000_0000u64];
        let arith_insts = [
            wi(IrOp::GetX, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
            wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
            wi(IrOp::Add64, IrTy::I64, 0, 0, 1, NO_VAL, 0),
            wi(IrOp::SetX, IrTy::Void, 1, 2, NO_VAL, NO_VAL, 0),
            wi(IrOp::TermGoto, IrTy::Void, 0, NO_VAL, NO_VAL, NO_VAL, 1),
        ];
        let arith_wire = encode_kwir_v1(&arith_insts, &arith_imms, 0x4000_0000, 0, 2, FLAG_RO_SEALED);
        assert!(is_kwir_stream(&arith_wire));

        let compiled1 = kwir
            .compile_and_register_slot(7, &arith_wire)
            .expect("compile arith KWIR");
        assert!(!compiled1.cache_hit);
        assert_ne!(kwir.slot_func_ptr(7), 0);

        // Compiling identical bytes into another live slot: when `v1_tail_links` is enabled,
        // `arith_wire` owns mutable `TailLink` slots so live-slot isolation allocates a fresh
        // instance; when disabled, it hits the dedup cache directly.
        let compiled2 = kwir
            .compile_and_register_slot(8, &arith_wire)
            .expect("compile second KWIR slot");
        if compiled1.block.link_start < compiled1.block.link_end {
            assert!(!compiled2.cache_hit);
            assert_ne!(compiled2.block.func as usize, compiled1.block.func as usize);
        } else {
            assert!(compiled2.cache_hit);
            assert_eq!(compiled2.block.func as usize, compiled1.block.func as usize);
        }

        let func = kwir.wrap_slot_func(
            &mut store,
            mem0.clone(),
            Some(gva.clone()),
            compiled1.block,
            compiled1.tail_entry,
            Arc::clone(&compiled1.lease),
        );
        let typed = func
            .typed::<(i64, i64, i64, i64), i64>(&store)
            .expect("typed f");

        // Warmup call (cpu == 0) returns 0 cleanly.
        assert_eq!(typed.call(&mut store, (0, 0, 0, 0)).unwrap(), 0);

        // Stage guest regs at 0x1000 and cpu at 0x2000 inside SharedMemory.
        let x_off = 0x1000usize;
        let cpu_off = 0x2000usize;
        write_u64_shared(&mem0, x_off, 100); // X0 = 100
        write_u64_shared(&mem0, x_off + 8, 0); // X1 = 0
        let ret = typed
            .call(&mut store, (x_off as i64, cpu_off as i64, 0, 50))
            .unwrap();
        assert_eq!(ret, (50 << 8) | 64); // CODE_DONE
        assert_eq!(read_u64_shared(&mem0, x_off + 8), 142); // X1 = 142
        assert_eq!(read_u64_shared(&mem0, x_off + 256), 0x5000_0000); // PC updated

        // 2. Memory KWIR v1 block with `FLAG_HAS_MEM | FLAG_HW_MMU`:
        //    X1 = *(u64*)[X0]; *(u64*)[X0] = X1 + 1; goto 0x6000_0000
        let hw_perm_off = 0x40u32;
        let mem_imms = [1u64, 0x6000_0000u64];
        let mem_insts = [
            wi(IrOp::GetX, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
            wi(IrOp::MemLoad, IrTy::I64, 0, 0, NO_VAL, NO_VAL, 3),
            wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
            wi(IrOp::Add64, IrTy::I64, 0, 1, 2, NO_VAL, 0),
            wi(IrOp::MemStore, IrTy::Void, 1, 0, 3, NO_VAL, 3),
            wi(IrOp::SetX, IrTy::Void, 1, 3, NO_VAL, NO_VAL, 0),
            wi(IrOp::TermGoto, IrTy::Void, 2, NO_VAL, NO_VAL, NO_VAL, 1),
        ];
        let mem_wire = encode_kwir_v1(
            &mem_insts,
            &mem_imms,
            0x4000_1000,
            hw_perm_off,
            3,
            FLAG_HAS_MEM | FLAG_HW_MMU,
        );
        let compiled_mem = kwir
            .compile_and_register_slot(9, &mem_wire)
            .expect("compile mem KWIR");
        assert!(compiled_mem.block.has_mem && compiled_mem.block.is_hw_mmu);
        let mem_func = kwir
            .wrap_slot_func(
                &mut store,
                mem0.clone(),
                Some(gva.clone()),
                compiled_mem.block,
                compiled_mem.tail_entry,
                Arc::clone(&compiled_mem.lease),
            )
            .typed::<(i64, i64, i64, i64), i64>(&store)
            .expect("typed mem f");

        // Place `hw_perm` at offset 0x40000 in mem0 (`1 MiB + 2 B` fits in 2 MiB mem0).
        let perm_base = 0x4_0000usize;
        write_u64_shared(&mem0, cpu_off + hw_perm_off as usize, perm_base as u64);
        write_u64_shared(&mem0, cpu_off + hw_perm_off as usize + 8, gva.data().len() as u64);
        // Page 0 = RW (0x03), Page 1 = RO (0x01).
        unsafe {
            let p = mem0.data().as_ptr().cast::<u8>().cast_mut().add(perm_base);
            ptr::write(p.add(0), 0x03u8);
            ptr::write(p.add(1), 0x01u8);
        }
        write_u64_shared(&gva, 0x200, 0xdead_beef);
        write_u64_shared(&mem0, x_off, 0x200); // X0 = 0x200 (RW page 0)
        write_u64_shared(&mem0, x_off + 8, 0);

        let ret_rw = mem_func
            .call(&mut store, (x_off as i64, cpu_off as i64, 0, 80))
            .unwrap();
        assert_eq!(ret_rw, (80 << 8) | 64);
        assert_eq!(read_u64_shared(&mem0, x_off + 8), 0xdead_bef0);
        assert_eq!(read_u64_shared(&gva, 0x200), 0xdead_bef0);

        // Write to RO page 1 (0x1000) must hand back cleanly at op 0 without modifying guest_va!
        write_u64_shared(&gva, 0x1000, 0x1234);
        write_u64_shared(&mem0, x_off, 0x1000);
        write_u64_shared(&mem0, x_off + 8, 0);
        let ret_ro = mem_func
            .call(&mut store, (x_off as i64, cpu_off as i64, 0, 80))
            .unwrap();
        assert_eq!(ret_ro, 80 << 8);
        assert_eq!(read_u64_shared(&gva, 0x1000), 0x1234);

        // 3. `free_slot` invalidates both `native_slots[slot]` and any incoming `TailLink`.
        let mut fake_link = Box::new(TailLink {
            target_fn: compiled1.block.func as usize,
            target_pc: 0x4000_0000,
            entry_and_ninsn: 0,
            slot_word: (7u64 << 16) | 0x8007,
        });
        let link_ptr = (&mut *fake_link as *mut TailLink) as usize;
        kwir.record_incoming_links(&[(7, link_ptr, compiled1.block.func as usize)]);
        assert_ne!(fake_link.target_fn, 0);

        kwir.free_slot(7);
        assert_eq!(kwir.slot_func_ptr(7), 0);
        assert_eq!(fake_link.target_fn, 0, "free_slot must unlink incoming TailLinks");
    }

    #[test]
    fn kwir_sw_dtlb_op14_execution_handbacks_and_refcounted_free_block() {
        let mut cfg = Config::new();
        cfg.shared_memory(true);
        let engine = Engine::new(&cfg).expect("wasmtime engine");
        // 16 pages = 1 MiB: holds regs, cpu, 256 KiB `tlb_r`, 256 KiB `tlb_w`, and guest RAM pages.
        let mem0 =
            SharedMemory::new(&engine, MemoryType::shared(16, 16).unwrap()).expect("mem0");
        let kwir = KwirEngine::new();
        // Force cache eviction after 1 block so we also test refcounted `free_block`.
        kwir.set_cache_max_bytes_for_test(160);

        // SW D-TLB KWIR v1 block (no `FLAG_HW_MMU`, `FLAG_HAS_MEM | FLAG_MEM32`):
        //   op 0: *(u64*)[X0] = X1
        //   op 1: X2 = *(u64*)[X0]
        //   goto 0x7000_0000
        let imms = [0x7000_0000u64];
        let insts = [
            wi(IrOp::GetX, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
            wi(IrOp::GetX, IrTy::I64, 1, NO_VAL, NO_VAL, NO_VAL, 0),
            wi(IrOp::MemStore, IrTy::Void, 0, 0, 1, NO_VAL, 3),
            wi(IrOp::MemLoad, IrTy::I64, 1, 0, NO_VAL, NO_VAL, 3),
            wi(IrOp::SetX, IrTy::Void, 2, 3, NO_VAL, NO_VAL, 0),
            wi(IrOp::TermGoto, IrTy::Void, 2, NO_VAL, NO_VAL, NO_VAL, 0),
        ];
        let sw_wire = encode_kwir_v1(
            &insts,
            &imms,
            0x4000_3000,
            0,
            2,
            FLAG_HAS_MEM | FLAG_MEM32,
        );
        let compiled = kwir
            .compile_and_register_slot(5, &sw_wire)
            .expect("compile SW D-TLB KWIR");
        assert!(compiled.block.has_mem);
        assert!(!compiled.block.is_hw_mmu);
        let fn_addr = compiled.block.func as usize;
        // Refcount: 1 (cache) + 1 (slot 5) + 1 (lease) = 3.
        assert_eq!(kwir.block_refcount(fn_addr), 3);

        let x_off = 0x1000usize;
        let cpu_off = 0x2000usize;
        let tlb_r_rel = 0x1_0000usize; // cpu + 64 KiB
        let tlb_w_rel = 0x5_0000usize; // cpu + 320 KiB
        let host_ram_off = 0xA_0000u64; // 640 KiB in mem0
        init_empty_dtlb(&mem0, cpu_off + tlb_r_rel);
        init_empty_dtlb(&mem0, cpu_off + tlb_w_rel);

        let guest_page = 0x0000_003f_ffff_0000u64;
        map_dtlb_page(&mem0, cpu_off + tlb_r_rel, guest_page, host_ram_off, false);
        map_dtlb_page(&mem0, cpu_off + tlb_w_rel, guest_page, host_ram_off, false);

        {
            let mut store = Store::new(&engine, ());
            let func = kwir
                .wrap_slot_func(
                    &mut store,
                    mem0.clone(),
                    None, // No `guest_va` at all!
                    compiled.block,
                    compiled.tail_entry,
                    Arc::clone(&compiled.lease),
                )
                .typed::<(i64, i64, i64, i64), i64>(&store)
                .expect("typed sw f");

            // Before op 14 registration: SW D-TLB pointers are null -> hands back cleanly at op 0!
            write_u64_shared(&mem0, x_off, guest_page + 0x120);
            write_u64_shared(&mem0, x_off + 8, 0x1122_3344_5566_7788);
            write_u64_shared(&mem0, x_off + 16, 0);
            assert_eq!(
                func.call(&mut store, (x_off as i64, cpu_off as i64, 0, 40))
                    .unwrap(),
                40 << 8
            );

            // Register op 14: a = tlb_r_off | (tlb_w_off << 32), b = is_mem32 | (dtlb_len << 32).
            kwir.register_chain_3(
                (tlb_r_rel as u64) | ((tlb_w_rel as u64) << 32),
                1u64 | ((SW_DTLB_LEN as u64) << 32),
                0,
            );

            // 1. SW D-TLB hit executes directly in native code with zero `guest_va`!
            let ret = func
                .call(&mut store, (x_off as i64, cpu_off as i64, 0, 40))
                .unwrap();
            assert_eq!(ret, (40 << 8) | 64);
            assert_eq!(read_u64_shared(&mem0, x_off + 16), 0x1122_3344_5566_7788);
            assert_eq!(
                read_u64_shared(&mem0, (host_ram_off + 0x120) as usize),
                0x1122_3344_5566_7788
            );
            assert_eq!(read_u64_shared(&mem0, x_off + 256), 0x7000_0000);

            // 2. Unmapped page tag miss -> hands back cleanly at op 0!
            write_u64_shared(&mem0, x_off, guest_page + 0x2000);
            write_u64_shared(&mem0, x_off + 16, 0);
            assert_eq!(
                func.call(&mut store, (x_off as i64, cpu_off as i64, 0, 40))
                    .unwrap(),
                40 << 8
            );

            // 3. SMC code-page store (`code_flag = 1 << 63`) -> hands back at op 0 without writing!
            let smc_page = guest_page + 0x4000;
            let smc_host = host_ram_off + 0x2000;
            map_dtlb_page(&mem0, cpu_off + tlb_r_rel, smc_page, smc_host, false);
            map_dtlb_page(&mem0, cpu_off + tlb_w_rel, smc_page, smc_host, true);
            write_u64_shared(&mem0, x_off, smc_page + 0x40);
            write_u64_shared(&mem0, x_off + 8, 0xAAAA_BBBB_CCCC_DDDD);
            assert_eq!(
                func.call(&mut store, (x_off as i64, cpu_off as i64, 0, 40))
                    .unwrap(),
                40 << 8
            );
            assert_eq!(read_u64_shared(&mem0, (smc_host + 0x40) as usize), 0);

            // 4. Evict from `kwir_cache` by compiling a distinct block + free slot 5:
            //    `store` still holds `func` (via `Arc<KwirBlockLease>`), so refcount stays >= 1!
            let other_wire = encode_kwir_v1(
                &[
                    wi(IrOp::GetX, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
                    wi(IrOp::TermGoto, IrTy::Void, 0, NO_VAL, NO_VAL, NO_VAL, 0),
                ],
                &[0x8000_0000u64],
                0x4000_4000,
                0,
                1,
                FLAG_RO_SEALED,
            );
            let _other = kwir
                .compile_and_register_slot(6, &other_wire)
                .expect("compile eviction block");
            kwir.free_slot(5);
            assert_eq!(
                kwir.block_refcount(fn_addr),
                1,
                "live Func::wrap lease must keep refcount at 1 (zero UAF)"
            );
            // Calling `func` while `store` still holds it remains completely valid!
            write_u64_shared(&mem0, x_off, guest_page + 0x120);
            assert_eq!(
                func.call(&mut store, (x_off as i64, cpu_off as i64, 0, 40))
                    .unwrap(),
                (40 << 8) | 64
            );
        }

        // Once both `store` (Func::wrap) and `compiled.lease` drop, refcount hits 0 -> `free_block`!
        drop(compiled);
        assert_eq!(
            kwir.block_refcount(fn_addr),
            0,
            "dropping final lease must reclaim block via free_block"
        );
    }

    #[test]
    fn shared_jit_state_kwir_compile_inline_sync_and_caps() {
        use super::super::{
            CAP_IR_WIRE, InlineSyncOutcome, JitBudget, SharedJitState, TaskJitState,
            compute_jit_caps_for_vcpu_mode,
        };
        use wasmtime::{Ref, RefType, Table, TableType};

        // 1. Verify `CAP_IR_WIRE` capability gating (ON for both HW MMU and SW D-TLB when !memory64).
        if cfg!(any(unix, windows)) && std::env::var(super::super::ENV_IR_WIRE).is_err() {
            assert_ne!(
                compute_jit_caps_for_vcpu_mode(false, true, false) & CAP_IR_WIRE,
                0,
                "CAP_IR_WIRE must be advertised when !memory64 && has_hw_mmu"
            );
            assert_ne!(
                compute_jit_caps_for_vcpu_mode(false, false, false) & CAP_IR_WIRE,
                0,
                "CAP_IR_WIRE must be advertised when !memory64 && !has_hw_mmu (SW D-TLB)"
            );
        }
        assert_eq!(
            compute_jit_caps_for_vcpu_mode(true, true, false) & CAP_IR_WIRE,
            0,
            "CAP_IR_WIRE must not be advertised for memory64"
        );
        assert_eq!(
            compute_jit_caps_for_vcpu_mode(true, false, false) & CAP_IR_WIRE,
            0,
            "CAP_IR_WIRE must not be advertised for memory64 without hw_mmu"
        );

        // 2. End-to-end `SharedJitState::compile` -> second task `try_sync_task_inline` -> `free`.
        let mut cfg = Config::new();
        cfg.shared_memory(true);
        let engine = Engine::new(&cfg).expect("engine");
        let mem0 = SharedMemory::new(&engine, MemoryType::shared(4, 4).unwrap()).expect("mem0");

        let budget = Arc::new(Mutex::new(JitBudget::default()));
        let shared = SharedJitState::with_budget(true, Arc::clone(&budget));

        let mut store1 = Store::new(&engine, ());
        let table1 = Table::new(
            &mut store1,
            TableType::new(RefType::FUNCREF, 16, Some(16)).unwrap(),
            Ref::Func(None),
        )
        .expect("table1");
        let mut task1 = TaskJitState::with_budget(Arc::clone(&budget));
        task1.table = Some(table1);

        let mut store2 = Store::new(&engine, ());
        let table2 = Table::new(
            &mut store2,
            TableType::new(RefType::FUNCREF, 16, Some(16)).unwrap(),
            Ref::Func(None),
        )
        .expect("table2");
        let mut task2 = TaskJitState::with_budget(Arc::clone(&budget));
        task2.table = Some(table2);

        let imms = [77u64, 0x7000_0000u64];
        let insts = [
            wi(IrOp::GetX, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
            wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
            wi(IrOp::Add64, IrTy::I64, 0, 0, 1, NO_VAL, 0),
            wi(IrOp::SetX, IrTy::Void, 1, 2, NO_VAL, NO_VAL, 0),
            wi(IrOp::TermGoto, IrTy::Void, 0, NO_VAL, NO_VAL, NO_VAL, 1),
        ];
        let wire = encode_kwir_v1(&insts, &imms, 0x4000_2000, 0, 2, FLAG_RO_SEALED);

        let rc = shared.compile(&mut store1, &engine, &mem0, None, &mut task1, &wire, 3, 1);
        assert_eq!(rc, 0, "KWIR compile via SharedJitState must succeed");
        assert_eq!(task1.live_instances(), 0, "KWIR must create 0 Wasmtime Instances");

        // Second task Store synchronizes the KWIR slot synchronously with 0 async instantiations!
        assert_eq!(
            shared.try_sync_task_inline(&mut store2, &mut task2),
            InlineSyncOutcome::CompletedInline {
                installed_inline: 1,
                cleared: 0,
            }
        );
        assert_eq!(task2.live_instances(), 0);

        // Execute the synced KWIR slot inside `store2`.
        let Ref::Func(Some(func2)) = table2.get(&mut store2, 3).expect("slot 3") else {
            panic!("expected installed Func in task2 table slot 3");
        };
        let typed2 = func2
            .typed::<(i64, i64, i64, i64), i64>(&store2)
            .expect("typed f");
        write_u64_shared(&mem0, 0x1000, 23);
        write_u64_shared(&mem0, 0x1008, 0);
        let ret = typed2.call(&mut store2, (0x1000, 0x2000, 0, 10)).unwrap();
        assert_eq!(ret, (10 << 8) | 64);
        assert_eq!(read_u64_shared(&mem0, 0x1008), 100);
        assert_eq!(read_u64_shared(&mem0, 0x1100), 0x7000_0000);

        // Freeing the slot restores task1's table and syncs inline clear to task2.
        shared.free(&mut store1, &mut task1, 3);
        assert_eq!(
            shared.try_sync_task_inline(&mut store2, &mut task2),
            InlineSyncOutcome::CompletedInline {
                installed_inline: 0,
                cleared: 1,
            }
        );
        assert!(matches!(table2.get(&mut store2, 3), Some(Ref::Func(None))));
    }

    type TestV2Member<'a> = (&'a [u64], &'a [TestInst], u64, u16, u16);

    fn encode_kwir_v2(flags: u16, members: &[TestV2Member<'_>]) -> Vec<u8> {
        use kwemu_clif::{KWIR_V2_HEADER_SIZE, KWIR_V2_MEMBER_SIZE, KWIR_VERSION_V2};
        let n_members = members.len();
        let mut out = Vec::new();
        out.extend_from_slice(&KWIR_MAGIC.to_le_bytes());
        out.extend_from_slice(&KWIR_VERSION_V2.to_le_bytes());
        out.extend_from_slice(&flags.to_le_bytes());
        out.extend_from_slice(&(n_members as u16).to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes()); // reserved
        out.extend_from_slice(&0u32.to_le_bytes()); // hw_perm_off
        out.extend_from_slice(&0x4000_0000u64.to_le_bytes()); // pc_base
        out.extend_from_slice(&0x10u32.to_le_bytes()); // cur_entry_off
        out.extend_from_slice(&0x18u32.to_le_bytes()); // cur_off
        assert_eq!(out.len(), KWIR_V2_HEADER_SIZE);

        let mut payload_off = KWIR_V2_HEADER_SIZE + n_members * KWIR_V2_MEMBER_SIZE;
        for (idx, &(imms, insts, start_pc, end_pc_off, n_insn)) in members.iter().enumerate() {
            let m_start = out.len();
            out.extend_from_slice(&0u16.to_le_bytes()); // mflags
            out.extend_from_slice(&(insts.len() as u16).to_le_bytes());
            out.extend_from_slice(&(imms.len() as u16).to_le_bytes());
            out.extend_from_slice(&n_insn.to_le_bytes());
            out.extend_from_slice(&end_pc_off.to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes()); // handback_op
            out.extend_from_slice(&0u32.to_le_bytes()); // expected_op
            out.extend_from_slice(&start_pc.to_le_bytes());
            out.extend_from_slice(&((idx as u32 + 1) * 8).to_le_bytes()); // block_off
            out.extend_from_slice(&(payload_off as u32).to_le_bytes());
            assert_eq!(out.len() - m_start, KWIR_V2_MEMBER_SIZE);
            payload_off += imms.len() * 8 + insts.len() * KWIR_INST_SIZE;
        }
        for &(imms, insts, _, _, _) in members {
            for &imm in imms {
                out.extend_from_slice(&imm.to_le_bytes());
            }
            for inst in insts {
                out.push(inst.op as u8);
                out.push(inst.ty as u8);
                out.push(inst.fl);
                out.push(inst.aux);
                out.extend_from_slice(&inst.a.to_le_bytes());
                out.extend_from_slice(&inst.b.to_le_bytes());
                out.extend_from_slice(&inst.c.to_le_bytes());
                out.extend_from_slice(&inst.aux16.to_le_bytes());
            }
        }
        out
    }

    #[test]
    fn tier1_background_hotswap_patches_links_known_targets_and_discards_stale() {
        let mut cfg = Config::new();
        cfg.shared_memory(true);
        let engine = Engine::new(&cfg).expect("wasmtime engine");
        let mem0 = SharedMemory::new(&engine, MemoryType::shared(4, 4).unwrap()).expect("mem0");
        let mut store = Store::new(&engine, ());

        let kwir = KwirEngine::new();

        // Build a 4-member v2 region (`is_region && n_members >= 4` -> eligible for Tier-1!):
        // M0 (0x4000_0000): X0 += 1; goto M1
        // M1 (0x4000_0010): X0 += 2; goto M2
        // M2 (0x4000_0020): X0 += 3; goto M3
        // M3 (0x4000_0030): X0 += 4; goto 0x4000_9000 (external exit)
        let make_step = |delta: u64, next_pc: u64| {
            let imms = [delta, next_pc];
            let insts = [
                wi(IrOp::GetX, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
                wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
                wi(IrOp::Add64, IrTy::I64, 0, 0, 1, NO_VAL, 0),
                wi(IrOp::SetX, IrTy::Void, 0, 2, NO_VAL, NO_VAL, 0),
                wi(IrOp::TermGoto, IrTy::Void, 0, NO_VAL, NO_VAL, NO_VAL, 1),
            ];
            (imms, insts)
        };
        let (im0, in0) = make_step(1, 0x4000_0010);
        let (im1, in1) = make_step(2, 0x4000_0020);
        let (im2, in2) = make_step(3, 0x4000_0030);
        let (im3, in3) = make_step(4, 0x4000_9000);
        let v2_wire = encode_kwir_v2(
            FLAG_RO_SEALED,
            &[
                (&im0, &in0, 0x4000_0000, 0x10, 2),
                (&im1, &in1, 0x4000_0010, 0x10, 2),
                (&im2, &in2, 0x4000_0020, 0x10, 2),
                (&im3, &in3, 0x4000_0030, 0x10, 2),
            ],
        );

        let compiled = kwir
            .compile_and_register_slot(11, &v2_wire)
            .expect("compile Tier-0 4-member v2 region");
        assert!(compiled.block.is_region && compiled.block.n_members == 4);
        let old_fn = compiled.block.func as usize;
        assert_eq!(kwir.slot_func_ptr(11), old_fn);

        // 1. Demand-driven hotness gate: a freshly compiled cold `v2` region must NOT be
        //    immediately queued for Tier-1 `speed` recompilation (when threshold > 0).
        let thresh = tier1_hot_threshold();
        if thresh > 0 {
            assert!(
                !kwir.is_tier1_in_flight(old_fn),
                "freshly compiled cold v2 region must NOT be eagerly queued for Tier-1"
            );
            assert!(!kwir.has_ready_tier1.load(Ordering::Acquire));
        }

        // Register an incoming TailLink and known_target pointing to `old_fn` for slot 11.
        let mut incoming_link = Box::new(TailLink {
            target_fn: old_fn,
            target_pc: 0x4000_0000,
            entry_and_ninsn: 2u64 << 32,
            slot_word: (11u64 << 16) | 0x800b,
        });
        let link_ptr = (&mut *incoming_link as *mut TailLink) as usize;
        kwir.record_links_and_known(
            &[(u32::MAX, 11, link_ptr, old_fn)],
            &[(0x4000_0000, 11, old_fn, 0, 2, (11u32 << 16) | 0x800b)],
        );
        assert_eq!(kwir.known_target_fn(0x4000_0000), Some(old_fn));

        // Wrap Func BEFORE Tier-1 finishes: its closure must seamlessly dispatch to Tier-1!
        let func = kwir
            .wrap_slot_func(
                &mut store,
                mem0.clone(),
                None,
                compiled.block,
                compiled.tail_entry,
                Arc::clone(&compiled.lease),
            )
            .typed::<(i64, i64, i64, i64), i64>(&store)
            .expect("typed f");

        // 2. Execute `eff_thresh - 1` times (still below threshold -> still not queued),
        //    then hit the `eff_thresh`-th execution to trigger demand-driven Tier-1 promotion!
        //    Non-looping DAGs require `4 × thresh` (512) hits under Wave-8 tuning.
        let eff_thresh = if compiled.block.has_intra_loop {
            thresh
        } else {
            thresh.saturating_mul(4)
        };
        let x_off = 0x1000usize;
        let cpu_off = 0x2000usize;
        if eff_thresh > 0 {
            for hit in 1..=eff_thresh {
                write_u64_shared(&mem0, x_off, 50); // X0 = 50
                write_u64_shared(&mem0, cpu_off + 0x10, 0); // cur_entry = 0
                let ret = func
                    .call(&mut store, (x_off as i64, cpu_off as i64, 0, 100))
                    .unwrap();
                assert_eq!(ret, (94 << 8) | 64);
                assert_eq!(read_u64_shared(&mem0, x_off), 60);
                if hit < eff_thresh {
                    assert!(
                        !kwir.is_tier1_in_flight(old_fn),
                        "slot 11 must stay unqueued below hotness threshold (hit {hit}/{eff_thresh})"
                    );
                }
            }
        }

        // Wait for background Tier-1 worker to finish compiling (typically < 2 ms).
        // Note: `enter()` also drains at exit, so `slot_func_ptr(11)` may already be swapped.
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while kwir.slot_func_ptr(11) == old_fn && !kwir.has_ready_tier1.load(Ordering::Acquire) {
            assert!(
                std::time::Instant::now() < deadline,
                "timed out waiting for Tier-1 background compile"
            );
            std::thread::sleep(std::time::Duration::from_millis(1));
        }

        // Entering the EXISTING `Func::wrap` drains ready Tier-1 (if pending) and runs `new_fn`!
        write_u64_shared(&mem0, x_off, 50); // X0 = 50
        write_u64_shared(&mem0, cpu_off + 0x10, 0); // cur_entry = 0
        let ret = func
            .call(&mut store, (x_off as i64, cpu_off as i64, 0, 100))
            .unwrap();
        // M0 -> M1 (2) -> M2 (2) -> M3 (2) consumes 6 from jl=100 -> 94 remaining.
        assert_eq!(ret, (94 << 8) | 64);
        assert_eq!(read_u64_shared(&mem0, x_off), 60); // 50 + 1 + 2 + 3 + 4
        assert_eq!(read_u64_shared(&mem0, x_off + 256), 0x4000_9000);

        // Verify hot-swap updated `slots[11]`, incoming `TailLink`, `known_targets`, AND `cache`!
        let new_fn = kwir.slot_func_ptr(11);
        assert_ne!(new_fn, 0);
        assert_ne!(new_fn, old_fn, "slot 11 must have hot-swapped to Tier-1 speed fn");
        assert_eq!(
            incoming_link.target_fn, new_fn,
            "incoming TailLink must be hot-patched to new_fn"
        );
        assert_eq!(
            kwir.known_target_fn(0x4000_0000),
            Some(new_fn),
            "known_targets must be updated to new_fn"
        );

        // P1-7: While slot 11 is still live and owns `TailLink` slots (`link_start < link_end`),
        // compiling identical `v2_wire` into slot 12 MUST treat it as a cache miss so each live
        // slot owns exclusive mutable `TailLink` storage.
        let isolated = kwir
            .compile_and_register_slot(12, &v2_wire)
            .expect("isolated compile while slot 11 live");
        assert!(
            !isolated.cache_hit,
            "live slot with TailLinks must not share cached fn with another live slot"
        );
        assert_ne!(isolated.block.func as usize, new_fn);

        // Once slot 11 is freed, a new slot hits the upgraded Tier-1 `new_fn` directly!
        kwir.free_slot(11);
        let cached = kwir
            .compile_and_register_slot(13, &v2_wire)
            .expect("cache hit gets Tier-1 after previous owner freed");
        assert!(cached.cache_hit);
        assert_eq!(cached.block.func as usize, new_fn);

        // Verify stale Tier-1 job after `free_slot` is discarded safely with zero UAF / ref leak!
        let (sm0, sn0) = make_step(11, 0x5000_0010);
        let (sm1, sn1) = make_step(12, 0x5000_0020);
        let (sm2, sn2) = make_step(13, 0x5000_0030);
        let (sm3, sn3) = make_step(14, 0x5000_9000);
        let stale_wire = encode_kwir_v2(
            FLAG_RO_SEALED,
            &[
                (&sm0, &sn0, 0x5000_0000, 0x10, 2),
                (&sm1, &sn1, 0x5000_0010, 0x10, 2),
                (&sm2, &sn2, 0x5000_0020, 0x10, 2),
                (&sm3, &sn3, 0x5000_0030, 0x10, 2),
            ],
        );
        let stale_compiled = kwir
            .compile_and_register_slot(20, &stale_wire)
            .expect("compile stale candidate");
        let stale_fn = stale_compiled.block.func as usize;
        if thresh > 0 {
            assert!(!kwir.is_tier1_in_flight(stale_fn));
            kwir.try_enqueue_tier1_for_slot(20, stale_fn);
        }
        // Clear cache + immediately free slot 20 while background Tier-1 job may still be in flight!
        kwir.clear_cache_for_test();
        kwir.free_slot(20);
        drop(stale_compiled);

        let deadline2 = std::time::Instant::now() + std::time::Duration::from_secs(5);
        loop {
            if kwir.has_ready_tier1.load(Ordering::Acquire) {
                kwir.drain_ready_tier1();
            }
            if !kwir.is_tier1_in_flight(stale_fn) && kwir.block_refcount(stale_fn) == 0 {
                break;
            }
            assert!(
                std::time::Instant::now() < deadline2,
                "timed out waiting for stale Tier-1 job cleanup"
            );
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        assert_eq!(kwir.slot_func_ptr(20), 0, "freed slot 20 must remain cleared");
        assert_eq!(kwir.block_refcount(stale_fn), 0, "stale block must be fully reclaimed");
    }

    #[test]
    fn kwir_direct_fd_table_lazy_activation_and_tier1_excludes_v1_self_loop() {
        let kwir = KwirEngine::new();
        assert!(!kwir.direct_fds().has_active());

        // Verify v1 self_loop is NOT promoted to Tier-1 `speed` (avoiding LICM spills).
        let loop_imms = [1u64, 0x4000_0000u64];
        let mut tc = wi(IrOp::TermCond, IrTy::Void, 0, 3, NO_VAL, NO_VAL, 1);
        tc.fl = 1; // FL_SUB (self-loop back-edge)
        let loop_insts = [
            wi(IrOp::GetX, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
            wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
            wi(IrOp::Sub64, IrTy::I64, 0, 0, 1, NO_VAL, 0),
            wi(IrOp::Cmp64, IrTy::I32, 1, 2, 1, NO_VAL, 0),
            wi(IrOp::SetX, IrTy::Void, 0, 2, NO_VAL, NO_VAL, 0),
            tc,
        ];
        let v1_loop_wire = encode_kwir_v1(&loop_insts, &loop_imms, 0x4000_0000, 0, 2, 1); // FLAG_SELF_LOOP
        let compiled_loop = kwir
            .compile_and_register_slot(3, &v1_loop_wire)
            .expect("compile v1 self_loop");
        assert!(compiled_loop.block.is_self_loop);
        kwir.try_enqueue_tier1_for_slot(3, compiled_loop.block.func as usize);
        assert!(
            !kwir.is_tier1_in_flight(compiled_loop.block.func as usize),
            "v1 self_loop must NOT be queued for Tier-1 speed promotion"
        );

        // Verify DirectFdTable register/invalidate/clear + pipe zero-copy read/write.
        #[cfg(unix)]
        {
            unsafe extern "C" {
                fn pipe(fds: *mut i32) -> i32;
                fn close(fd: i32) -> i32;
            }
            let mut fds = [-1i32; 2];
            assert_eq!(unsafe { pipe(fds.as_mut_ptr()) }, 0);
            assert!(kwir.direct_fds().register_fd(5, fds[1], DIRECT_FD_WRITE));
            assert!(kwir.direct_fds().register_fd(6, fds[0], DIRECT_FD_READ));
            assert!(kwir.direct_fds().has_active());

            let mut gva = vec![0u8; 0x2000];
            let mut hw_perm = vec![0u8; (1 << 20) + 2];
            hw_perm[0] = 0x03;
            let payload = b"nanocell-direct-fd!";
            gva[0x100..0x100 + payload.len()].copy_from_slice(payload);

            let mut regs = [0u64; 40];
            let mut host_ctx = NanocellSyscallHostCtx {
                direct_fds: &raw const kwir.direct_fds,
                is_mem32: true,
            };
            let mut ctx = NativeCtx {
                x_ptr: regs.as_mut_ptr() as *mut u8,
                guest_va_ptr: gva.as_mut_ptr(),
                hw_perm_ptr: hw_perm.as_ptr(),
                hw_va_limit: 0x2000,
                syscall_host_data: (&raw mut host_ctx) as *mut std::ffi::c_void,
                ..Default::default()
            };

            // Non-FD syscall (e.g. getpid = 172) ALWAYS falls back (0) in nanocell-os!
            regs[8] = 172;
            assert_eq!(unsafe { nanocell_kwir_fast_syscall(&mut ctx) }, 0);

            // Registered SYS_write (64) & SYS_read (63) succeed zero-copy!
            regs[8] = 64;
            regs[0] = 5;
            regs[1] = 0x100;
            regs[2] = payload.len() as u64;
            assert_eq!(unsafe { nanocell_kwir_fast_syscall(&mut ctx) }, 1);
            assert_eq!(regs[0], payload.len() as u64);

            regs[8] = 63;
            regs[0] = 6;
            regs[1] = 0x200;
            regs[2] = payload.len() as u64;
            assert_eq!(unsafe { nanocell_kwir_fast_syscall(&mut ctx) }, 1);
            assert_eq!(regs[0], payload.len() as u64);
            assert_eq!(&gva[0x200..0x200 + payload.len()], payload);

            kwir.direct_fds().invalidate_fd(5);
            regs[8] = 64;
            regs[0] = 5;
            regs[1] = 0x100;
            regs[2] = 4;
            assert_eq!(unsafe { nanocell_kwir_fast_syscall(&mut ctx) }, 0);
            assert_eq!(regs[2], 4);

            kwir.direct_fds().clear_all();
            assert!(!kwir.direct_fds().has_active());
            unsafe {
                close(fds[0]);
                close(fds[1]);
            }
        }
    }

    #[test]
    fn native_xfer_megamorphic_pic_tier1_hotswap_and_collision_safe_invalidation() {
        let mut cfg = Config::new();
        cfg.shared_memory(true);
        let engine = Engine::new(&cfg).expect("wasmtime engine");
        // 4 pages = 256 KiB: holds regs, cpu, and 64 KiB `xfer` table.
        let mem0 = SharedMemory::new(&engine, MemoryType::shared(4, 4).unwrap()).expect("mem0");
        let mut store = Store::new(&engine, ());

        let kwir = KwirEngine::new();
        // Lazy allocation: 0 bytes allocated before first KWIR compile.
        assert!(kwir.native_xfer_ptr().is_null());
        assert!(kwir.native_xfer_mut_ptr().is_null());

        let x_off = 0x1000usize;
        let cpu_off = 0x2000usize;
        let cur_entry_off = 0x10usize;
        let cur_off = 0x18usize;
        let cur_slot_off = 0x20usize;
        let grow_thresh_off = 0x24usize;
        let slot_ref_off = 0x40usize;
        let xfer_off = 0x1_0000usize;
        let npool_max = 64usize;

        kwir.register_chain_1(
            (xfer_off as u64) | ((cur_slot_off as u64) << 32),
            (cur_entry_off as u64) | ((cur_off as u64) << 32),
            (slot_ref_off as u64) | ((grow_thresh_off as u64) << 32),
        );
        kwir.register_chain_2(0, npool_max as u64, 0);

        let write_u32_shared = |off: usize, val: u32| {
            let ptr = mem0.data().as_ptr().cast::<u8>().cast_mut();
            unsafe {
                ptr::write_unaligned(ptr.add(off) as *mut u32, val.to_le());
            }
        };
        let insert_xfer = |pc: u64, tidx: u32, entry_m: u32, target_ninsn: u32| {
            let xs = (((pc >> 2) ^ (pc >> 13)) as usize) & 2047;
            let base = cpu_off + xfer_off + xs * 32;
            let pool_slot_word = 0x8000u64 | u64::from(tidx);
            let info = (u64::from(tidx) << 48)
                | (pool_slot_word << 32)
                | (u64::from(target_ninsn) << 25)
                | (u64::from(entry_m) << 20)
                | 1u64;
            let way0_pc = read_u64_shared(&mem0, base);
            if way0_pc == 0 || way0_pc == pc {
                write_u64_shared(&mem0, base, pc);
                write_u64_shared(&mem0, base + 8, info);
            } else {
                write_u64_shared(&mem0, base + 16, pc);
                write_u64_shared(&mem0, base + 24, info);
            }
        };
        let clear_xfer = |pc: u64| {
            let xs = (((pc >> 2) ^ (pc >> 13)) as usize) & 2047;
            let base = cpu_off + xfer_off + xs * 32;
            if read_u64_shared(&mem0, base) == pc {
                write_u64_shared(&mem0, base, 0);
                write_u64_shared(&mem0, base + 8, 0);
            }
            if read_u64_shared(&mem0, base + 16) == pc {
                write_u64_shared(&mem0, base + 16, 0);
                write_u64_shared(&mem0, base + 24, 0);
            }
        };

        // Dispatcher D (slot 10): BR X2 (`TermIndirect` with 2-way inline PIC + `native_xfer`).
        let rd_imms: [u64; 0] = [];
        let rd_insts = [
            wi(IrOp::GetX, IrTy::I64, 2, NO_VAL, NO_VAL, NO_VAL, 0),
            wi(IrOp::TermIndirect, IrTy::Void, 0, 0, NO_VAL, NO_VAL, 0),
        ];
        let rd_wire = encode_kwir_v2(
            FLAG_RO_SEALED,
            &[(&rd_imms, &rd_insts, 0x4000_0000, 0x04, 1)],
        );

        let make_step = |delta: u64, next_pc: u64| {
            let imms = [delta, next_pc];
            let insts = [
                wi(IrOp::GetX, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
                wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
                wi(IrOp::Add64, IrTy::I64, 0, 0, 1, NO_VAL, 0),
                wi(IrOp::SetX, IrTy::Void, 0, 2, NO_VAL, NO_VAL, 0),
                wi(IrOp::TermGoto, IrTy::Void, 0, NO_VAL, NO_VAL, NO_VAL, 1),
            ];
            (imms, insts)
        };
        let make_single = |start_pc: u64, delta: u64, stop_pc: u64| {
            let (imms, insts) = make_step(delta, stop_pc);
            encode_kwir_v2(FLAG_RO_SEALED, &[(&imms, &insts, start_pc, 0x10, 2)])
        };

        let pc_t0 = 0x4000_1000u64;
        let pc_t1 = 0x4000_2000u64;
        let pc_a = 0x4000_3000u64;
        let set_a = native_xfer_set_idx(pc_a);
        let idx_a = set_a * NATIVE_XFER_WAYS;
        // Find `NATIVE_XFER_WAYS` distinct 4-byte-aligned PCs that hash to the exact same
        // `native_xfer` set: the first `NATIVE_XFER_WAYS - 1` fill ways `1..NATIVE_XFER_WAYS`,
        // and the final one (`pc_c`) is the `(NATIVE_XFER_WAYS + 1)`-th colliding PC.
        let same_set = (0u64..131_072)
            .map(|k| 0x4001_0000u64 + k * 4)
            .filter(|&pc| native_xfer_set_idx(pc) == set_a);
        let extra_pcs: Vec<u64> = same_set.take(NATIVE_XFER_WAYS).collect();
        assert_eq!(extra_pcs.len(), NATIVE_XFER_WAYS);
        let pc_b = extra_pcs[0];
        let pc_c = extra_pcs[NATIVE_XFER_WAYS - 1];
        for &pc in &extra_pcs {
            assert_ne!(pc, pc_a);
            assert_eq!(native_xfer_set_idx(pc), set_a);
        }
        assert_ne!(pc_c, pc_b);

        // Slot 13 (`slot_A`): 4-member `ro_sealed` v2 region (eligible for Tier-1 hot-swap!).
        let (am0, an0) = make_step(1, pc_a + 0x10);
        let (am1, an1) = make_step(2, pc_a + 0x20);
        let (am2, an2) = make_step(3, pc_a + 0x30);
        let (am3, an3) = make_step(4, 0x4000_9003);
        let wire_a = encode_kwir_v2(
            FLAG_RO_SEALED,
            &[
                (&am0, &an0, pc_a, 0x10, 2),
                (&am1, &an1, pc_a + 0x10, 0x10, 2),
                (&am2, &an2, pc_a + 0x20, 0x10, 2),
                (&am3, &an3, pc_a + 0x30, 0x10, 2),
            ],
        );

        let comp_d = kwir
            .compile_and_register_slot(10, &rd_wire)
            .expect("compile dispatcher D");
        assert!(!kwir.native_xfer_ptr().is_null());
        assert!(!kwir.native_xfer_mut_ptr().is_null());
        let _comp_t0 = kwir
            .compile_and_register_slot(11, &make_single(pc_t0, 10, 0x4000_9001))
            .expect("compile T0");
        let _comp_t1 = kwir
            .compile_and_register_slot(12, &make_single(pc_t1, 20, 0x4000_9002))
            .expect("compile T1");
        let comp_a = kwir
            .compile_and_register_slot(13, &wire_a)
            .expect("compile A");
        let comp_b = kwir
            .compile_and_register_slot(14, &make_single(pc_b, 99, 0x4000_9004))
            .expect("compile B");
        let mut mid_compiled = Vec::new();
        for (idx, &pc_m) in extra_pcs[1..NATIVE_XFER_WAYS - 1].iter().enumerate() {
            let slot_m = 15 + idx as u32;
            let delta = 100 + idx as u64;
            let stop_pc = 0x4000_9010 + idx as u64;
            let comp_m = kwir
                .compile_and_register_slot(slot_m, &make_single(pc_m, delta, stop_pc))
                .expect("compile mid same-set target");
            mid_compiled.push((slot_m, pc_m, delta, stop_pc, comp_m));
        }
        let slot_c = 13 + NATIVE_XFER_WAYS as u32;
        let comp_c = kwir
            .compile_and_register_slot(slot_c, &make_single(pc_c, 77, 0x4000_9005))
            .expect("compile C");
        let fn_a_old = comp_a.block.func as usize;
        let fn_b = comp_b.block.func as usize;
        let fn_c = comp_c.block.func as usize;
        assert_ne!(fn_a_old, fn_b);
        assert_ne!(fn_b, fn_c);

        insert_xfer(pc_t0, 11, 0, 2);
        insert_xfer(pc_t1, 12, 0, 2);
        insert_xfer(pc_a, 13, 0, 2);

        let func_d = kwir
            .wrap_slot_func(
                &mut store,
                mem0.clone(),
                None,
                comp_d.block,
                comp_d.tail_entry,
                Arc::clone(&comp_d.lease),
            )
            .typed::<(i64, i64, i64, i64), i64>(&store)
            .expect("typed dispatcher D");

        let read_nx = |idx: usize| -> TailLink {
            let base = kwir.native_xfer_ptr();
            assert!(!base.is_null());
            unsafe { ptr::read(base.add(idx)) }
        };

        let mut call_d = |target_pc: u64, init_x0: u64| -> i64 {
            write_u64_shared(&mem0, x_off, init_x0);
            write_u64_shared(&mem0, x_off + 16, target_pc); // X2 = target_pc
            write_u32_shared(cpu_off + cur_entry_off, 0);
            write_u32_shared(cpu_off + cur_slot_off, (10u32 << 16) | 0x800a); // closed D
            func_d
                .call(&mut store, (x_off as i64, cpu_off as i64, 0, 100))
                .unwrap()
        };

        // 1. Calls 1 & 2 fill the 2-way inline PIC slots (T0, T1) without touching `native_xfer`.
        assert_eq!(call_d(pc_t0, 100), (98 << 8) | 64);
        assert_eq!(read_u64_shared(&mem0, x_off), 110);
        assert_eq!(read_u64_shared(&mem0, x_off + 256), 0x4000_9001);
        assert_eq!(read_nx(native_xfer_set_idx(pc_t0) * NATIVE_XFER_WAYS).target_fn, 0);

        assert_eq!(call_d(pc_t1, 100), (98 << 8) | 64);
        assert_eq!(read_u64_shared(&mem0, x_off), 120);
        assert_eq!(read_u64_shared(&mem0, x_off + 256), 0x4000_9002);
        assert_eq!(read_nx(native_xfer_set_idx(pc_t1) * NATIVE_XFER_WAYS).target_fn, 0);

        // 2. Call 3 (3rd distinct target `pc_a`): megamorphic 2-way PIC miss populates way 0 (`idx_a`)!
        assert_eq!(call_d(pc_a, 50), (92 << 8) | 64);
        assert_eq!(read_u64_shared(&mem0, x_off), 60); // 50 + 1 + 2 + 3 + 4
        assert_eq!(read_u64_shared(&mem0, x_off + 256), 0x4000_9003);
        let cur_fn_a = kwir.slot_func_ptr(13);
        assert_ne!(cur_fn_a, 0);
        let nx_a = read_nx(idx_a);
        assert_eq!(nx_a.target_fn, cur_fn_a, "megamorphic PIC miss must populate native_xfer way 0");
        assert_eq!(nx_a.target_pc, pc_a);
        assert_eq!(nx_a.entry_and_ninsn, 2u64 << 32);
        assert_eq!(nx_a.slot_word, u64::from((13u32 << 16) | 0x800d));

        // 3. Remove `pc_a` from host `xfer` and call D(pc_a) again: must stay 100% native via `native_xfer`!
        clear_xfer(pc_a);
        assert_eq!(call_d(pc_a, 70), (92 << 8) | 64);
        assert_eq!(read_u64_shared(&mem0, x_off), 80);
        assert_eq!(read_u64_shared(&mem0, x_off + 256), 0x4000_9003);

        // 4. Tier-1 upgrade of `slot_A` (slot 13) must hot-swap `native_xfer[idx_a].target_fn`!
        if tier1_enabled() {
            if kwir.slot_func_ptr(13) == fn_a_old
                && !kwir.is_tier1_in_flight(fn_a_old)
                && !kwir.has_ready_tier1.load(Ordering::Acquire)
            {
                kwir.try_enqueue_tier1_for_slot(13, fn_a_old);
            }
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
            while kwir.slot_func_ptr(13) == fn_a_old
                && !kwir.has_ready_tier1.load(Ordering::Acquire)
            {
                assert!(
                    std::time::Instant::now() < deadline,
                    "timed out waiting for Tier-1 upgrade of slot 13"
                );
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            kwir.drain_ready_tier1();
            let fn_a_new = kwir.slot_func_ptr(13);
            assert_ne!(fn_a_new, 0);
            assert_ne!(fn_a_new, fn_a_old, "slot 13 must upgrade to Tier-1 speed fn");
            assert_eq!(
                read_nx(idx_a).target_fn,
                fn_a_new,
                "Tier-1 hot-swap must patch native_xfer[idx_a]"
            );
            // Still executes natively via upgraded `native_xfer[idx_a]` (with `pc_a` absent from host `xfer`).
            assert_eq!(call_d(pc_a, 80), (92 << 8) | 64);
            assert_eq!(read_u64_shared(&mem0, x_off), 90);
            assert_eq!(read_u64_shared(&mem0, x_off + 256), 0x4000_9003);
        }

        // 5. `NATIVE_XFER_WAYS`-way associativity & fill-once stability: `pc_b` installs into
        //    way 1 (`idx_a + 1`) and any remaining ways `2..NATIVE_XFER_WAYS` fill cleanly while
        //    preserving `pc_a` in way 0; the `(NATIVE_XFER_WAYS + 1)`-th same-set PC `pc_c` MUST
        //    NOT overwrite any way (zero collision Mutex storm)!
        insert_xfer(pc_b, 14, 0, 2);
        assert_eq!(call_d(pc_b, 1), (98 << 8) | 64);
        assert_eq!(read_u64_shared(&mem0, x_off), 100); // 1 + 99
        assert_eq!(read_u64_shared(&mem0, x_off + 256), 0x4000_9004);
        assert_eq!(read_nx(idx_a).target_pc, pc_a);
        assert_eq!(read_nx(idx_a + 1).target_pc, pc_b);
        assert_eq!(read_nx(idx_a + 1).target_fn, fn_b);

        // `pc_b` executes 100% natively via way 1 even with host `xfer` cleared!
        clear_xfer(pc_b);
        assert_eq!(call_d(pc_b, 2), (98 << 8) | 64);
        assert_eq!(read_u64_shared(&mem0, x_off), 101);
        assert_eq!(read_u64_shared(&mem0, x_off + 256), 0x4000_9004);

        // Fill remaining ways `2..NATIVE_XFER_WAYS` cleanly without touching ways 0 or 1.
        for (idx, (slot_m, pc_m, delta, stop_pc, comp_m)) in mid_compiled.iter().enumerate() {
            let way = idx + 2;
            insert_xfer(*pc_m, *slot_m, 0, 2);
            assert_eq!(call_d(*pc_m, 1), (98 << 8) | 64);
            assert_eq!(read_u64_shared(&mem0, x_off), 1 + *delta);
            assert_eq!(read_u64_shared(&mem0, x_off + 256), *stop_pc);
            assert_eq!(read_nx(idx_a + way).target_pc, *pc_m);
            assert_eq!(read_nx(idx_a + way).target_fn, comp_m.block.func as usize);
        }

        // `(NATIVE_XFER_WAYS + 1)`-th same-set PC `pc_c` executes via host `xfer` without
        // thrashing any of the `NATIVE_XFER_WAYS` occupied ways.
        insert_xfer(pc_c, slot_c, 0, 2);
        assert_eq!(call_d(pc_c, 3), (98 << 8) | 64);
        assert_eq!(read_u64_shared(&mem0, x_off), 80); // 3 + 77
        assert_eq!(read_u64_shared(&mem0, x_off + 256), 0x4000_9005);
        assert_eq!(read_nx(idx_a).target_pc, pc_a);
        assert_eq!(read_nx(idx_a + 1).target_pc, pc_b);
        for (idx, (_, pc_m, _, _, _)) in mid_compiled.iter().enumerate() {
            assert_eq!(read_nx(idx_a + idx + 2).target_pc, *pc_m);
        }

        // 6. `free_slot(slot_A)` invalidates way 0 (`idx_a`) while PRESERVING `slot_B` in way 1
        //    (and all sibling ways `2..NATIVE_XFER_WAYS`), allowing `pc_c` (`slot_C`) to claim
        //    way 0 cleanly on its next miss!
        kwir.free_slot(13);
        assert_eq!(kwir.slot_func_ptr(13), 0);
        assert_eq!(read_nx(idx_a).target_fn, 0);
        assert_eq!(
            read_nx(idx_a + 1).target_fn,
            fn_b,
            "freeing way 0 slot must preserve way 1 in the same set"
        );
        for (idx, (_, _, _, _, comp_m)) in mid_compiled.iter().enumerate() {
            assert_eq!(
                read_nx(idx_a + idx + 2).target_fn,
                comp_m.block.func as usize,
                "freeing way 0 slot must preserve sibling ways in the same set"
            );
        }

        assert_eq!(call_d(pc_c, 3), (98 << 8) | 64);
        assert_eq!(read_u64_shared(&mem0, x_off), 80);
        let nx_c = read_nx(idx_a);
        assert_eq!(nx_c.target_fn, fn_c);
        assert_eq!(nx_c.target_pc, pc_c);

        // Defensive `!still_live` in `record_links_and_known` for freed `slot_A` MUST NOT
        // clobber `slot_C` now occupying `native_xfer[idx_a]`!
        let entry_ptr = unsafe { kwir.native_xfer_mut_ptr().add(idx_a) } as usize;
        kwir.record_links_and_known(&[(u32::MAX, 13, entry_ptr, fn_a_old)], &[]);
        assert_eq!(
            read_nx(idx_a).target_fn,
            fn_c,
            "stale record_links_and_known for freed slot_A must NOT clobber slot_C"
        );

        // `slot_C` continues executing cleanly via `native_xfer[idx_a]` even without host `xfer`!
        clear_xfer(pc_c);
        assert_eq!(call_d(pc_c, 4), (98 << 8) | 64);
        assert_eq!(read_u64_shared(&mem0, x_off), 81);
        assert_eq!(read_u64_shared(&mem0, x_off + 256), 0x4000_9005);

        // 7. `free_slot(slot_B)` and `free_slot(slot_C)` MUST invalidate their respective ways!
        kwir.free_slot(14);
        assert_eq!(kwir.slot_func_ptr(14), 0);
        assert_eq!(read_nx(idx_a + 1).target_fn, 0);
        assert_eq!(read_nx(idx_a).target_fn, fn_c);

        kwir.free_slot(slot_c);
        assert_eq!(kwir.slot_func_ptr(slot_c), 0);
        assert_eq!(
            read_nx(idx_a).target_fn,
            0,
            "free_slot(slot_C) must invalidate its own native_xfer entry"
        );
    }

    static STATS_TEST_LOCK: Mutex<()> = Mutex::new(());

    struct KwirStatsTestGuard<'a> {
        _lock: std::sync::MutexGuard<'a, ()>,
        prev: bool,
    }

    impl<'a> KwirStatsTestGuard<'a> {
        fn new(enable: bool) -> Self {
            let lock = STATS_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            let prev = KWIR_STATS_ENABLED.swap(enable, Ordering::SeqCst);
            reset_kwir_stats();
            Self { _lock: lock, prev }
        }
    }

    impl Drop for KwirStatsTestGuard<'_> {
        fn drop(&mut self) {
            reset_kwir_stats();
            KWIR_STATS_ENABLED.store(self.prev, Ordering::SeqCst);
        }
    }

    /// Encode a KWIR v1 stream using the exact `kwemu-clif` wire header layout
    /// (`pc_base` at 16, `start_pc_offset` at 24, `handback_op` at 26, `hw_perm_off` at 28).
    #[allow(clippy::too_many_arguments)]
    fn encode_kwir_v1_exact(
        insts: &[TestInst],
        imms: &[u64],
        pc_base: u64,
        start_pc_offset: u16,
        handback_op: u16,
        hw_perm_off: u32,
        n_insn: u16,
        flags: u16,
    ) -> Vec<u8> {
        let mut buf = Vec::with_capacity(
            KWIR_HEADER_SIZE + imms.len() * 8 + insts.len() * KWIR_INST_SIZE,
        );
        buf.extend_from_slice(&KWIR_MAGIC.to_le_bytes());
        buf.extend_from_slice(&KWIR_VERSION.to_le_bytes());
        buf.extend_from_slice(&flags.to_le_bytes());
        buf.extend_from_slice(&(insts.len() as u16).to_le_bytes());
        buf.extend_from_slice(&(imms.len() as u16).to_le_bytes());
        buf.extend_from_slice(&n_insn.to_le_bytes());
        buf.extend_from_slice(&(n_insn * 4).to_le_bytes()); // end_pc_offset
        buf.extend_from_slice(&pc_base.to_le_bytes());
        buf.extend_from_slice(&start_pc_offset.to_le_bytes());
        buf.extend_from_slice(&handback_op.to_le_bytes());
        buf.extend_from_slice(&hw_perm_off.to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes()); // read_mask
        buf.extend_from_slice(&0u32.to_le_bytes()); // write_mask
        assert_eq!(buf.len(), KWIR_HEADER_SIZE);
        for &imm in imms {
            buf.extend_from_slice(&imm.to_le_bytes());
        }
        for inst in insts {
            buf.push(inst.op as u8);
            buf.push(inst.ty as u8);
            buf.push(inst.fl);
            buf.push(inst.aux);
            buf.extend_from_slice(&inst.a.to_le_bytes());
            buf.extend_from_slice(&inst.b.to_le_bytes());
            buf.extend_from_slice(&inst.c.to_le_bytes());
            buf.extend_from_slice(&inst.aux16.to_le_bytes());
        }
        buf
    }

    struct V2MemberSpec<'a> {
        mflags: u16,
        imms: &'a [u64],
        insts: &'a [TestInst],
        start_pc: u64,
        end_pc_off: u16,
        n_insn: u16,
        handback_op: u16,
        expected_op: u32,
        block_off: u32,
    }

    fn encode_kwir_v2_ex(
        flags: u16,
        hw_perm_off: u32,
        cur_entry_off: u32,
        cur_off: u32,
        members: &[V2MemberSpec<'_>],
    ) -> Vec<u8> {
        let n_members = members.len();
        let mut out = Vec::new();
        out.extend_from_slice(&KWIR_MAGIC.to_le_bytes());
        out.extend_from_slice(&KWIR_VERSION_V2.to_le_bytes());
        out.extend_from_slice(&flags.to_le_bytes());
        out.extend_from_slice(&(n_members as u16).to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&hw_perm_off.to_le_bytes());
        out.extend_from_slice(&members[0].start_pc.to_le_bytes());
        out.extend_from_slice(&cur_entry_off.to_le_bytes());
        out.extend_from_slice(&cur_off.to_le_bytes());
        assert_eq!(out.len(), KWIR_V2_HEADER_SIZE);

        let mut payload_off = KWIR_V2_HEADER_SIZE + n_members * KWIR_V2_MEMBER_SIZE;
        for m in members {
            out.extend_from_slice(&m.mflags.to_le_bytes());
            out.extend_from_slice(&(m.insts.len() as u16).to_le_bytes());
            out.extend_from_slice(&(m.imms.len() as u16).to_le_bytes());
            out.extend_from_slice(&m.n_insn.to_le_bytes());
            out.extend_from_slice(&m.end_pc_off.to_le_bytes());
            out.extend_from_slice(&m.handback_op.to_le_bytes());
            out.extend_from_slice(&m.expected_op.to_le_bytes());
            out.extend_from_slice(&m.start_pc.to_le_bytes());
            out.extend_from_slice(&m.block_off.to_le_bytes());
            out.extend_from_slice(&(payload_off as u32).to_le_bytes());
            payload_off += m.imms.len() * 8 + m.insts.len() * KWIR_INST_SIZE;
        }
        for m in members {
            for &imm in m.imms {
                out.extend_from_slice(&imm.to_le_bytes());
            }
            for inst in m.insts {
                out.push(inst.op as u8);
                out.push(inst.ty as u8);
                out.push(inst.fl);
                out.push(inst.aux);
                out.extend_from_slice(&inst.a.to_le_bytes());
                out.extend_from_slice(&inst.b.to_le_bytes());
                out.extend_from_slice(&inst.c.to_le_bytes());
                out.extend_from_slice(&inst.aux16.to_le_bytes());
            }
        }
        out
    }

    #[test]
    fn kwir_stats_disabled_records_zero_overhead_and_zero_entries() {
        let _guard = KwirStatsTestGuard::new(false);
        assert!(!kwir_stats_enabled());

        let mut cfg = Config::new();
        cfg.shared_memory(true);
        let engine = Engine::new(&cfg).expect("wasmtime engine");
        let mem0 = SharedMemory::new(&engine, MemoryType::shared(4, 4).unwrap()).expect("mem0");
        let mut store = Store::new(&engine, ());

        let kwir = KwirEngine::new();
        let imms = [1u64, 0x7999_0000u64];
        let insts = [
            wi(IrOp::GetX, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
            wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
            wi(IrOp::Add64, IrTy::I64, 0, 0, 1, NO_VAL, 0),
            wi(IrOp::SetX, IrTy::Void, 0, 2, NO_VAL, NO_VAL, 0),
            wi(IrOp::TermGoto, IrTy::Void, 0, NO_VAL, NO_VAL, NO_VAL, 1),
        ];
        let wire = encode_kwir_v1_exact(&insts, &imms, 0x7999_0000, 0, 0, 0, 2, FLAG_RO_SEALED);
        let comp = kwir.compile_and_register_slot(2, &wire).expect("compile");
        let f = kwir
            .wrap_slot_func(
                &mut store,
                mem0.clone(),
                None,
                comp.block,
                comp.tail_entry,
                Arc::clone(&comp.lease),
            )
            .typed::<(i64, i64, i64, i64), i64>(&store)
            .unwrap();
        let ret = f.call(&mut store, (0x1000, 0x2000, 0, 50)).unwrap();
        assert_eq!(ret, (50 << 8) | 64);

        assert_eq!(KWIR_COUNTERS.enter_calls.load(Ordering::Relaxed), 0);
        assert_eq!(KWIR_COUNTERS.native_hops.load(Ordering::Relaxed), 0);
        assert_eq!(KWIR_COUNTERS.compile_total.load(Ordering::Relaxed), 0);
        assert_eq!(KWIR_COUNTERS.exit_code64.load(Ordering::Relaxed), 0);
        assert_eq!(KWIR_COUNTERS.native_jit_ns.load(Ordering::Relaxed), 0);
        assert_eq!(KWIR_COUNTERS.host_loop_ns.load(Ordering::Relaxed), 0);
        assert_eq!(KWIR_COUNTERS.compile_ns.load(Ordering::Relaxed), 0);
        assert_eq!(KWIR_COUNTERS.syscall_fast_ns.load(Ordering::Relaxed), 0);
        assert_eq!(KWIR_COUNTERS.total_guest_insns.load(Ordering::Relaxed), 0);
        if let Some(maps_lock) = KWIR_STATS_MAPS.get() {
            let maps = lock_or_recover(maps_lock);
            assert!(!maps.taillink_miss_targets.contains_key(&(0x7999_0000, "no_chain_setup")));
            assert!(maps.stop66_sites.is_empty());
            assert!(maps.handback_sites.is_empty());
            assert!(maps.time_sites.is_empty());
        }
    }

    #[test]
    fn kwir_stats_stop66_exact_breakdown_and_top10_sites() {
        let _guard = KwirStatsTestGuard::new(true);

        let mut cfg = Config::new();
        cfg.shared_memory(true);
        let engine = Engine::new(&cfg).expect("wasmtime engine");
        let mem0 = SharedMemory::new(&engine, MemoryType::shared(4, 4).unwrap()).expect("mem0");
        let mut store = Store::new(&engine, ());
        let kwir = KwirEngine::new();

        let write_u32_shared = |off: usize, val: u32| {
            let ptr = mem0.data().as_ptr().cast::<u8>().cast_mut();
            unsafe {
                ptr::write_unaligned(ptr.add(off) as *mut u32, val.to_le());
            }
        };

        let x_off = 0x1000usize;
        let cpu_off = 0x2000usize;
        let irq_off = 0x1800usize;

        // 1. `host_non_ro_setup_fail`: non-ro_sealed 2-member v2 region without op15 registration.
        let imms_m0 = [1u64, 0x7a01_0010u64];
        let imms_m1 = [2u64, 0x7a01_9000u64];
        let insts_nr = [
            wi(IrOp::GetX, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
            wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
            wi(IrOp::Add64, IrTy::I64, 0, 0, 1, NO_VAL, 0),
            wi(IrOp::SetX, IrTy::Void, 0, 2, NO_VAL, NO_VAL, 0),
            wi(IrOp::TermGoto, IrTy::Void, 0, NO_VAL, NO_VAL, NO_VAL, 1),
        ];
        let nr_wire = encode_kwir_v2_ex(
            0, // NOT ro_sealed
            0,
            0x10,
            0x18,
            &[
                V2MemberSpec {
                    mflags: 0,
                    imms: &imms_m0,
                    insts: &insts_nr,
                    start_pc: 0x7a01_0000,
                    end_pc_off: 0x08,
                    n_insn: 2,
                    handback_op: 0,
                    expected_op: 0,
                    block_off: 0x80,
                },
                V2MemberSpec {
                    mflags: 0,
                    imms: &imms_m1,
                    insts: &insts_nr,
                    start_pc: 0x7a01_0010,
                    end_pc_off: 0x08,
                    n_insn: 2,
                    handback_op: 0,
                    expected_op: 0x1234_5678,
                    block_off: 0xa0,
                },
            ],
        );
        let comp_nr = kwir.compile_and_register_slot(30, &nr_wire).expect("compile non-ro v2");
        let f_nr = kwir
            .wrap_slot_func(
                &mut store,
                mem0.clone(),
                None,
                comp_nr.block,
                comp_nr.tail_entry,
                Arc::clone(&comp_nr.lease),
            )
            .typed::<(i64, i64, i64, i64), i64>(&store)
            .unwrap();
        write_u64_shared(&mem0, x_off + 256, 0x7a01_0000);
        // P0-4: host non-ro setup failure must return handback code 0 (not 66).
        assert_eq!(
            f_nr.call(&mut store, (x_off as i64, cpu_off as i64, 0, 200))
                .unwrap(),
            200 << 8
        );
        assert!(KWIR_COUNTERS.handback_host_non_ro_setup_fail.load(Ordering::Relaxed) >= 1);

        // 2. `non_ro_stale`: register op15 layout, make M1's `block.op = 0xdead_beef != expected_op`,
        //    run M0 -> M1 with `jl = 200 >= 64` and `irq == 0` -> `emit_non_ro_stale_check` returns 66!
        //    Layout: sizeof_block=32, block_op_off=0, block_tgen_off=8, tlb_x_off=0x400,
        //            xtlb_sets=16, sizeof_xtlb=16, xtlb_gen_off=8.
        kwir.register_chain_4(
            8u64 << 32,
            0x400u64 | (16u64 << 32),
            32u64 | (16u64 << 16) | (8u64 << 32),
        );
        write_u32_shared(cpu_off + 0x10, 0); // cur_entry = 0 (M0)
        write_u32_shared(cpu_off + 0xa0, 0xdead_beef); // M1 block.op != expected_op (0x1234_5678)
        write_u32_shared(irq_off, 0);
        assert_eq!(
            f_nr.call(&mut store, (x_off as i64, cpu_off as i64, irq_off as i64, 200))
                .unwrap(),
            (200 << 8) | 66
        );
        assert!(KWIR_COUNTERS.stop66_non_ro_stale.load(Ordering::Relaxed) >= 1);

        // 3. `host_cur_entry_oob`: pass an OOB `cpu` offset so `cpu_off + cur_entry_off > data_len`.
        let ro_wire = encode_kwir_v2_ex(
            FLAG_RO_SEALED,
            0,
            0x10,
            0x18,
            &[
                V2MemberSpec {
                    mflags: 0,
                    imms: &imms_m1,
                    insts: &insts_nr,
                    start_pc: 0x7a02_0000,
                    end_pc_off: 0x08,
                    n_insn: 2,
                    handback_op: 0,
                    expected_op: 0,
                    block_off: 0x80,
                },
                V2MemberSpec {
                    mflags: 0,
                    imms: &imms_m1,
                    insts: &insts_nr,
                    start_pc: 0x7a02_0010,
                    end_pc_off: 0x08,
                    n_insn: 2,
                    handback_op: 0,
                    expected_op: 0,
                    block_off: 0xa0,
                },
            ],
        );
        let comp_ro = kwir.compile_and_register_slot(31, &ro_wire).expect("compile ro v2");
        let f_ro = kwir
            .wrap_slot_func(
                &mut store,
                mem0.clone(),
                None,
                comp_ro.block,
                comp_ro.tail_entry,
                Arc::clone(&comp_ro.lease),
            )
            .typed::<(i64, i64, i64, i64), i64>(&store)
            .unwrap();
        write_u64_shared(&mem0, x_off + 256, 0x7a02_0000);
        let oob_cpu = (mem0.data().len() - 4) as i64;
        // P0-4: host cur_entry/cur OOB fallback must return handback code 0 (not 66).
        assert_eq!(
            f_ro.call(&mut store, (x_off as i64, oob_cpu, 0, 150))
                .unwrap(),
            150 << 8
        );
        assert!(KWIR_COUNTERS.handback_host_cur_entry_oob.load(Ordering::Relaxed) >= 1);

        // 4. `other`: `ro_sealed` 2-member v2 region with `cur_entry = 99` (out-of-range) hits
        //    `br_table` default bail with `jl = 200 >= 64` and `!irq_nz` -> `stop66_other`!
        write_u32_shared(cpu_off + 0x10, 99);
        write_u64_shared(&mem0, x_off + 256, 0x7a02_0099);
        assert_eq!(
            f_ro.call(&mut store, (x_off as i64, cpu_off as i64, irq_off as i64, 200))
                .unwrap(),
            (200 << 8) | 66
        );
        assert!(KWIR_COUNTERS.stop66_other.load(Ordering::Relaxed) >= 1);

        // 5. `irq_pending` & `budget_low` on a v1 self-loop (`n_insn = 3`).
        let loop_imms = [1u64, 0x7a03_0000u64];
        let mut tc = wi(IrOp::TermCond, IrTy::Void, 0, 3, NO_VAL, NO_VAL, 1);
        tc.fl = 1 << 5; // FL_SUB (self-loop back-edge)
        let loop_insts = [
            wi(IrOp::GetX, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
            wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
            wi(IrOp::Sub64, IrTy::I64, 0, 0, 1, NO_VAL, 0),
            wi(IrOp::Cmp64, IrTy::I32, 1, 2, 1, NO_VAL, 0), // Ne
            wi(IrOp::SetX, IrTy::Void, 0, 2, NO_VAL, NO_VAL, 0),
            tc,
        ];
        let v1_loop = encode_kwir_v1_exact(
            &loop_insts,
            &loop_imms,
            0x7a03_0000,
            0,
            0,
            0,
            3,
            1 | FLAG_RO_SEALED, // FLAG_SELF_LOOP | FLAG_RO_SEALED
        );
        let comp_lp = kwir.compile_and_register_slot(32, &v1_loop).expect("compile v1 loop");
        let f_lp = kwir
            .wrap_slot_func(
                &mut store,
                mem0.clone(),
                None,
                comp_lp.block,
                comp_lp.tail_entry,
                Arc::clone(&comp_lp.lease),
            )
            .typed::<(i64, i64, i64, i64), i64>(&store)
            .unwrap();

        // Budget low: X0 = 100, jl = 7 -> runs 2 back-edges (uses 6), stops with jl_left = 1 < 3.
        write_u64_shared(&mem0, x_off, 100);
        write_u32_shared(irq_off, 0);
        assert_eq!(
            f_lp.call(&mut store, (x_off as i64, cpu_off as i64, irq_off as i64, 7))
                .unwrap(),
            (1 << 8) | 66
        );
        assert!(KWIR_COUNTERS.stop66_budget_low.load(Ordering::Relaxed) >= 1);

        // IRQ pending: `*irqp = 1`, jl = 100 -> stops immediately with code 66.
        write_u64_shared(&mem0, x_off, 100);
        write_u32_shared(irq_off, 1);
        assert_eq!(
            f_lp.call(&mut store, (x_off as i64, cpu_off as i64, irq_off as i64, 100))
                .unwrap(),
            (100 << 8) | 66
        );
        assert!(KWIR_COUNTERS.stop66_irq_pending.load(Ordering::Relaxed) >= 1);

        // Verify top-10 map and formatted summary contain our sites.
        let maps = lock_or_recover(kwir_stats_maps());
        assert!(maps.stop66_sites.contains_key(&(0x7a01_0010, 30, true, false))
            || maps.stop66_sites.contains_key(&(0x7a01_0000, 30, true, false)));
        assert!(maps.stop66_sites.contains_key(&(0x7a02_0099, 31, true, true)));
        assert!(maps.stop66_sites.contains_key(&(0x7a03_0000, 32, false, true)));
        drop(maps);

        let summary = format_kwir_stats_summary(Some("stop66-test"));
        assert!(summary.contains("stop66 (total="));
        assert!(summary.contains("host_non_ro_setup_fail="));
        assert!(summary.contains("host_cur_entry_oob="));
        assert!(summary.contains("0x000000007a030000"));
    }

    #[test]
    fn kwir_stats_handback_partial_mem_miss_and_a64_insn_read() {
        let _guard = KwirStatsTestGuard::new(true);

        let mut cfg = Config::new();
        cfg.shared_memory(true);
        let engine = Engine::new(&cfg).expect("wasmtime engine");
        // 16 pages = 1 MiB for SW D-TLB + code/data pages.
        let mem0 = SharedMemory::new(&engine, MemoryType::shared(16, 16).unwrap()).expect("mem0");
        let mut store = Store::new(&engine, ());
        let kwir = KwirEngine::new();

        let x_off = 0x1000usize;
        let cpu_off = 0x2000usize;
        let tlb_r_rel = 0x1_0000usize;
        let tlb_w_rel = 0x5_0000usize;
        let code_host_off = 0xA_0000u64;
        init_empty_dtlb(&mem0, cpu_off + tlb_r_rel);
        init_empty_dtlb(&mem0, cpu_off + tlb_w_rel);

        let code_page = 0x0000_0000_7b00_0000u64;
        map_dtlb_page(&mem0, cpu_off + tlb_r_rel, code_page, code_host_off, false);
        // Write two recognizable AArch64 instructions at offset 0x100 and 0x10c:
        // op 0 (0x7b00_0100): 0xd503_201f (NOP)
        // op 3 (0x7b00_010c): 0xd420_0000 (BRK #0)
        let write_u32_shared = |off: usize, val: u32| {
            let ptr = mem0.data().as_ptr().cast::<u8>().cast_mut();
            unsafe {
                ptr::write_unaligned(ptr.add(off) as *mut u32, val.to_le());
            }
        };
        write_u32_shared((code_host_off + 0x100) as usize, 0xd503_201f);
        write_u32_shared((code_host_off + 0x10c) as usize, 0xd420_0000);

        // 1. Host `has_mem && !mem_ok` -> `mem_miss` (code 0) BEFORE op14 is registered.
        let mem_insts = [
            wi(IrOp::GetX, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
            wi(IrOp::MemLoad, IrTy::I64, 0, 0, NO_VAL, NO_VAL, 3),
            wi(IrOp::SetX, IrTy::Void, 1, 1, NO_VAL, NO_VAL, 0),
            wi(IrOp::TermGoto, IrTy::Void, 1, NO_VAL, NO_VAL, NO_VAL, 0),
        ];
        let mem_imms = [0x7b00_9000u64];
        let mem_wire = encode_kwir_v1_exact(
            &mem_insts,
            &mem_imms,
            code_page + 0x200,
            0,
            0,
            0,
            2,
            FLAG_HAS_MEM | FLAG_MEM32,
        );
        let comp_mem = kwir.compile_and_register_slot(40, &mem_wire).expect("compile mem v1");
        let f_mem = kwir
            .wrap_slot_func(
                &mut store,
                mem0.clone(),
                None,
                comp_mem.block,
                comp_mem.tail_entry,
                Arc::clone(&comp_mem.lease),
            )
            .typed::<(i64, i64, i64, i64), i64>(&store)
            .unwrap();
        write_u64_shared(&mem0, x_off + 256, code_page + 0x200);
        write_u64_shared(&mem0, x_off, 0x0000_003f_0000_0000); // unmapped data VA
        assert_eq!(f_mem.call(&mut store, (x_off as i64, cpu_off as i64, 0, 50)).unwrap(), (50 << 8));
        assert!(KWIR_COUNTERS.handback_mem_miss.load(Ordering::Relaxed) >= 1);
        assert!(KWIR_COUNTERS.handback_code0_mem_miss.load(Ordering::Relaxed) >= 1);

        // Register op14 SW D-TLB and trigger native SW D-TLB miss (code 0).
        kwir.register_chain_3(
            (tlb_r_rel as u64) | ((tlb_w_rel as u64) << 32),
            1u64 | ((SW_DTLB_LEN as u64) << 32),
            0,
        );
        assert_eq!(f_mem.call(&mut store, (x_off as i64, cpu_off as i64, 0, 50)).unwrap(), (50 << 8));
        assert!(KWIR_COUNTERS.handback_mem_miss.load(Ordering::Relaxed) >= 2);

        // 2. `partial_handback` at `handback_op = 0` (code 0) AND `handback_op = 3` (code 3)
        //    with A64 instruction words read from SW D-TLB `tlb_r` + `mem0`!
        let ph_insts = [
            wi(IrOp::GetX, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
            wi(IrOp::SetX, IrTy::Void, 1, 0, NO_VAL, NO_VAL, 0),
        ];
        let ph0_wire = encode_kwir_v1_exact(
            &ph_insts,
            &[],
            code_page + 0x100,
            0,
            0, // handback_op = 0 -> code 0
            0,
            1,
            FLAG_PARTIAL_HANDBACK | FLAG_RO_SEALED,
        );
        let comp_ph0 = kwir.compile_and_register_slot(41, &ph0_wire).expect("compile partial hb 0");
        let f_ph0 = kwir
            .wrap_slot_func(
                &mut store,
                mem0.clone(),
                None,
                comp_ph0.block,
                comp_ph0.tail_entry,
                Arc::clone(&comp_ph0.lease),
            )
            .typed::<(i64, i64, i64, i64), i64>(&store)
            .unwrap();
        write_u64_shared(&mem0, x_off + 256, code_page + 0x100);
        assert_eq!(f_ph0.call(&mut store, (x_off as i64, cpu_off as i64, 0, 60)).unwrap(), (60 << 8));

        let ph3_wire = encode_kwir_v1_exact(
            &ph_insts,
            &[],
            code_page + 0x100,
            0,
            (42u16 << 8) | 3, // packed: low_op = 3, handler_h = 42
            0,
            4,
            FLAG_PARTIAL_HANDBACK | FLAG_RO_SEALED,
        );
        let comp_ph3 = kwir.compile_and_register_slot(42, &ph3_wire).expect("compile partial hb 3");
        let f_ph3 = kwir
            .wrap_slot_func(
                &mut store,
                mem0.clone(),
                None,
                comp_ph3.block,
                comp_ph3.tail_entry,
                Arc::clone(&comp_ph3.lease),
            )
            .typed::<(i64, i64, i64, i64), i64>(&store)
            .unwrap();
        write_u64_shared(&mem0, x_off + 256, code_page + 0x100);
        assert_eq!(f_ph3.call(&mut store, (x_off as i64, cpu_off as i64, 0, 60)).unwrap(), (60 << 8) | 3);

        assert!(KWIR_COUNTERS.handback_partial.load(Ordering::Relaxed) >= 2);
        assert!(KWIR_COUNTERS.handback_code0_partial.load(Ordering::Relaxed) >= 1);

        let maps = lock_or_recover(kwir_stats_maps());
        assert_eq!(
            maps.handback_sites.get(&(code_page + 0x100, 41, 0, 0, Some(0xd503_201f))),
            Some(&1),
            "partial_handback op 0 must read guest A64 NOP word 0xd503201f"
        );
        assert_eq!(
            maps.handback_sites.get(&(code_page + 0x10c, 42, 3, 42, Some(0xd420_0000))),
            Some(&1),
            "partial_handback op 3 must decode packed handback_h=42 and read guest A64 BRK word"
        );
        drop(maps);

        let summary = format_kwir_stats_summary(Some("handback-test"));
        assert!(summary.contains("0xd503201f"));
        assert!(summary.contains("0xd4200000"));
        assert!(summary.contains("handback_op=3 handback_h=42"));
    }

    #[test]
    fn kwir_stats_xfer_miss_and_taillink_attribution() {
        let _guard = KwirStatsTestGuard::new(true);

        let mut cfg = Config::new();
        cfg.shared_memory(true);
        let engine = Engine::new(&cfg).expect("wasmtime engine");
        let mem0 = SharedMemory::new(&engine, MemoryType::shared(4, 4).unwrap()).expect("mem0");
        let mut store = Store::new(&engine, ());
        let kwir = KwirEngine::new();

        let x_off = 0x1000usize;
        let cpu_off = 0x2000usize;
        let irq_off = 0x1800usize;
        let cur_entry_off = 0x10usize;
        let cur_off = 0x18usize;
        let cur_slot_off = 0x20usize;
        let grow_thresh_off = 0x24usize;
        let slot_ref_off = 0x40usize;
        let xfer_off = 0x1_0000usize;
        let npool_max = 64usize;
        let block_hits_off = 0x08usize;

        kwir.register_chain_1(
            (xfer_off as u64) | ((cur_slot_off as u64) << 32),
            (cur_entry_off as u64) | ((cur_off as u64) << 32),
            (slot_ref_off as u64) | ((grow_thresh_off as u64) << 32),
        );
        kwir.register_chain_2((block_hits_off as u64) << 32, npool_max as u64, 0);

        let write_u32_shared = |off: usize, val: u32| {
            let ptr = mem0.data().as_ptr().cast::<u8>().cast_mut();
            unsafe {
                ptr::write_unaligned(ptr.add(off) as *mut u32, val.to_le());
            }
        };
        let insert_xfer = |pc: u64,
                           tidx: u32,
                           pool_slot_word: u64,
                           entry_m: u32,
                           boff_div8: u64,
                           target_ninsn: u32| {
            let xs = (((pc >> 2) ^ (pc >> 13)) as usize) & 2047;
            let base = cpu_off + xfer_off + xs * 32;
            let info = (u64::from(tidx) << 48)
                | (pool_slot_word << 32)
                | (u64::from(target_ninsn) << 25)
                | (u64::from(entry_m) << 20)
                | boff_div8;
            let way0_pc = read_u64_shared(&mem0, base);
            if way0_pc == 0 || way0_pc == pc {
                write_u64_shared(&mem0, base, pc);
                write_u64_shared(&mem0, base + 8, info);
            } else {
                let way1_pc = read_u64_shared(&mem0, base + 16);
                assert!(way1_pc == 0 || way1_pc == pc, "unexpected 2-way xfer collision");
                write_u64_shared(&mem0, base + 16, pc);
                write_u64_shared(&mem0, base + 24, info);
            }
        };

        // Indirect dispatcher D (slot 50): BR X2
        let rd_insts = [
            wi(IrOp::GetX, IrTy::I64, 2, NO_VAL, NO_VAL, NO_VAL, 0),
            wi(IrOp::TermIndirect, IrTy::Void, 0, 0, NO_VAL, NO_VAL, 0),
        ];
        let rd_wire = encode_kwir_v2(FLAG_RO_SEALED, &[(&[], &rd_insts, 0x7c00_0000, 0x04, 1)]);
        let comp_d = kwir.compile_and_register_slot(50, &rd_wire).expect("compile D");
        let f_d = kwir
            .wrap_slot_func(
                &mut store,
                mem0.clone(),
                None,
                comp_d.block,
                comp_d.tail_entry,
                Arc::clone(&comp_d.lease),
            )
            .typed::<(i64, i64, i64, i64), i64>(&store)
            .unwrap();

        let make_single_v2 = |start_pc: u64, stop_pc: u64, flags: u16| {
            let imms = [1u64, stop_pc];
            let insts = [
                wi(IrOp::GetX, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
                wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
                wi(IrOp::Add64, IrTy::I64, 0, 0, 1, NO_VAL, 0),
                wi(IrOp::SetX, IrTy::Void, 0, 2, NO_VAL, NO_VAL, 0),
                wi(IrOp::TermGoto, IrTy::Void, 0, NO_VAL, NO_VAL, NO_VAL, 1),
            ];
            encode_kwir_v2_ex(
                flags,
                0,
                cur_entry_off as u32,
                cur_off as u32,
                &[V2MemberSpec {
                    mflags: 0,
                    imms: &imms,
                    insts: &insts,
                    start_pc,
                    end_pc_off: 0x08,
                    n_insn: 2,
                    handback_op: 0,
                    expected_op: 0,
                    block_off: 0x80,
                }],
            )
        };

        // Compile targets:
        // - slot 51: ro_sealed v2 target T0 (0x7c00_1000 -> uncompiled 0x7c00_9001)
        // - slot 52: ro_sealed v2 target T1 (0x7c00_2000 -> uncompiled 0x7c00_9002)
        // - slots 53..(53 + NATIVE_XFER_WAYS): same-set ro_sealed v2 targets -> fill all ways
        // - slot (53 + NATIVE_XFER_WAYS): `(NATIVE_XFER_WAYS + 1)`-th same-set target C -> collision
        // - slot 58: open ro_sealed !has_side_exit v1 target (`entry_m == 0`) -> eligible for native_xfer
        // - slot 59: ro_sealed v1 target with `entry_m == 1` -> target_is_v1_skip (+ irq/budget_break)
        // - slot 60: non-ro_sealed v2 target NR (0x7c00_6000) -> xfer_hit_mem_or_non_ro_blocked
        // - slot 61: non-ro_sealed v1 target V1_NR (0x7c00_6800) -> target_not_ro_sealed_skip
        let pc_t0 = 0x7c00_1000u64;
        let pc_t1 = 0x7c00_2000u64;
        let pc_a = 0x7c00_3000u64;
        let set_a = native_xfer_set_idx(pc_a);
        let mut same_set = (0u64..131_072)
            .map(|k| 0x7c01_0000u64 + k * 4)
            .filter(|&pc| native_xfer_set_idx(pc) == set_a);
        let mut nx_fill_pcs = Vec::with_capacity(NATIVE_XFER_WAYS);
        nx_fill_pcs.push(pc_a);
        nx_fill_pcs.extend(same_set.by_ref().take(NATIVE_XFER_WAYS - 1));
        assert_eq!(nx_fill_pcs.len(), NATIVE_XFER_WAYS);
        let pc_c = same_set.next().unwrap();
        let pc_v1_open = 0x7c00_5000u64;
        let pc_v1_em1 = 0x7c00_5800u64;
        let pc_nr = 0x7c00_6000u64;
        let pc_v1_nr = 0x7c00_6800u64;
        let pc_not_kwir = 0x7c00_7000u64;
        let pc_uncompiled = 0x7c00_8000u64;

        let _c51 = kwir.compile_and_register_slot(51, &make_single_v2(pc_t0, 0x7c00_9001, FLAG_RO_SEALED)).unwrap();
        let _c52 = kwir.compile_and_register_slot(52, &make_single_v2(pc_t1, 0x7c00_9002, FLAG_RO_SEALED)).unwrap();
        let mut _nx_fill_compiled = Vec::with_capacity(NATIVE_XFER_WAYS);
        for (i, &pc) in nx_fill_pcs.iter().enumerate() {
            let slot = 53 + i as u32;
            let stop_pc = 0x7c00_9010 + i as u64;
            let comp = kwir
                .compile_and_register_slot(slot, &make_single_v2(pc, stop_pc, FLAG_RO_SEALED))
                .unwrap();
            _nx_fill_compiled.push(comp);
            insert_xfer(pc, slot, 0x8000 | u64::from(slot), 0, 0x40 + (i as u64) * 2, 2);
        }
        let slot_c = 53 + NATIVE_XFER_WAYS as u32;
        let _c_coll = kwir
            .compile_and_register_slot(slot_c, &make_single_v2(pc_c, 0x7c00_9007, FLAG_RO_SEALED))
            .unwrap();
        let v1_insts = [
            wi(IrOp::GetX, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
            wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
            wi(IrOp::Add64, IrTy::I64, 0, 0, 1, NO_VAL, 0),
            wi(IrOp::SetX, IrTy::Void, 0, 2, NO_VAL, NO_VAL, 0),
            wi(IrOp::TermGoto, IrTy::Void, 0, NO_VAL, NO_VAL, NO_VAL, 1),
        ];
        let v1_open_imms = [1u64, 0x7c00_9005u64];
        let _c58 = kwir
            .compile_and_register_slot(58, &encode_kwir_v1_exact(&v1_insts, &v1_open_imms, pc_v1_open, 0, 0, 0, 2, FLAG_RO_SEALED))
            .unwrap();
        let v1_em1_imms = [1u64, 0x7c00_9009u64];
        let _c59 = kwir
            .compile_and_register_slot(59, &encode_kwir_v1_exact(&v1_insts, &v1_em1_imms, pc_v1_em1, 0, 0, 0, 2, FLAG_RO_SEALED))
            .unwrap();
        let _c60 = kwir.compile_and_register_slot(60, &make_single_v2(pc_nr, 0x7c00_9006, 0)).unwrap();
        let v1_nr_imms = [1u64, 0x7c00_9008u64];
        let _c61 = kwir
            .compile_and_register_slot(61, &encode_kwir_v1_exact(&v1_insts, &v1_nr_imms, pc_v1_nr, 0, 0, 0, 2, 0))
            .unwrap();

        insert_xfer(pc_t0, 51, 0x8033, 0, 0x20, 2);
        insert_xfer(pc_t1, 52, 0x8034, 0, 0x22, 2);
        insert_xfer(pc_c, slot_c, 0x8000 | u64::from(slot_c), 0, 0x36, 2);
        insert_xfer(pc_v1_open, 58, 0x003a, 0, 0x28, 2); // open ro_sealed !has_side_exit v1 -> NOW eligible!
        insert_xfer(pc_v1_em1, 59, 0x803b, 1, 0x32, 2);  // ro_sealed v1 with entry_m == 1 -> target_is_v1_skip
        insert_xfer(pc_nr, 60, 0x803c, 0, 0x2a, 2);
        insert_xfer(pc_v1_nr, 61, 0x803d, 0, 0x30, 2);   // closed !ro_sealed v1 -> target_not_ro_sealed_skip
        insert_xfer(pc_not_kwir, 99, 0x8063, 0, 0x2c, 2); // slot 99 has func == 0

        let mut call_d = |target_pc: u64, slot_word: u32, irq: u32, jl: i64| -> i64 {
            write_u64_shared(&mem0, x_off, 10);
            write_u64_shared(&mem0, x_off + 16, target_pc);
            write_u32_shared(cpu_off + cur_entry_off, 0);
            write_u32_shared(cpu_off + cur_slot_off, slot_word);
            write_u32_shared(irq_off, irq);
            f_d.call(&mut store, (x_off as i64, cpu_off as i64, irq_off as i64, jl))
                .unwrap()
        };

        let closed_d = (50u32 << 16) | 0x8032;
        let open_d = (50u32 << 16) | 0x0001;

        // 1. `xfer_miss_not_compiled`
        assert_eq!(call_d(pc_uncompiled, closed_d, 0, 100), (100 << 8) | 64);
        assert!(KWIR_COUNTERS.xfer_miss_not_compiled.load(Ordering::Relaxed) >= 1);

        // 2. `xfer_hit_not_kwir` (slot 99 func == 0)
        assert_eq!(call_d(pc_not_kwir, closed_d, 0, 100), (100 << 8) | 64);
        assert!(KWIR_COUNTERS.xfer_hit_not_kwir.load(Ordering::Relaxed) >= 1);

        // 3. `xfer_hit_mem_or_non_ro_blocked` (slot 60 is !ro_sealed and op15 not registered)
        assert_eq!(call_d(pc_nr, closed_d, 0, 100), (100 << 8) | 64);
        assert!(KWIR_COUNTERS.xfer_hit_mem_or_non_ro_blocked.load(Ordering::Relaxed) >= 1);

        // 4. `source_open_slot_skip` + `grow_break` (`own_slot < 0x8000`, `grow_thresh = 1`, `h >= need`)
        write_u32_shared(cpu_off + grow_thresh_off, 1);
        write_u32_shared(cpu_off + (0x20 * 8) + block_hits_off, 100);
        assert_eq!(call_d(pc_t0, open_d, 0, 100), (100 << 8) | 64);
        assert!(KWIR_COUNTERS.source_open_slot_skip.load(Ordering::Relaxed) >= 1);
        assert!(KWIR_COUNTERS.grow_break.load(Ordering::Relaxed) >= 1);

        // 5. `taillink_patched` (T0 & T1 fill 2-way inline PIC)
        assert_eq!(call_d(pc_t0, closed_d, 0, 100), (98 << 8) | 64);
        assert_eq!(call_d(pc_t1, closed_d, 0, 100), (98 << 8) | 64);
        assert!(KWIR_COUNTERS.taillink_patched.load(Ordering::Relaxed) >= 2);

        // 6. `native_xfer_patched` (`0..NATIVE_XFER_WAYS` fill all ways cleanly with 0 collisions)
        //    + `native_xfer_collision_skip` (`(NATIVE_XFER_WAYS + 1)`-th same-set PC `pc_c`)
        for &pc in &nx_fill_pcs {
            assert_eq!(call_d(pc, closed_d, 0, 100), (98 << 8) | 64);
        }
        assert!(KWIR_COUNTERS.native_xfer_patched.load(Ordering::Relaxed) >= NATIVE_XFER_WAYS as u64);
        assert_eq!(KWIR_COUNTERS.native_xfer_collision_skip.load(Ordering::Relaxed), 0);
        assert_eq!(call_d(pc_c, closed_d, 0, 100), (98 << 8) | 64);
        assert!(KWIR_COUNTERS.native_xfer_collision_skip.load(Ordering::Relaxed) >= 1);

        // 7. Open `ro_sealed` `!has_side_exit` v1 (`entry_m == 0`, slot 58) is NOW eligible for
        //    `native_xfer` (does NOT increment `target_is_v1_skip`), whereas `ro_sealed` v1 with
        //    `entry_m != 0` (slot 59) hits `target_is_v1_skip`!
        let nx_before_v1_open = KWIR_COUNTERS.native_xfer_patched.load(Ordering::Relaxed);
        let v1_skip_before = KWIR_COUNTERS.target_is_v1_skip.load(Ordering::Relaxed);
        assert_eq!(call_d(pc_v1_open, closed_d, 0, 100), (98 << 8) | 64);
        assert_eq!(
            KWIR_COUNTERS.target_is_v1_skip.load(Ordering::Relaxed),
            v1_skip_before,
            "open ro_sealed !has_side_exit v1 target must NOT increment target_is_v1_skip"
        );
        assert!(
            KWIR_COUNTERS.native_xfer_patched.load(Ordering::Relaxed) > nx_before_v1_open,
            "open ro_sealed !has_side_exit v1 target must be patched into native_xfer"
        );
        assert_eq!(call_d(pc_v1_em1, closed_d, 0, 100), (98 << 8) | 64);
        assert!(KWIR_COUNTERS.target_is_v1_skip.load(Ordering::Relaxed) >= 1);

        // 8. Register op15: `!ro_sealed` `v2` slot 60 is NOW SMC-safe and eligible for
        //    `native_xfer` / `TailLink` (does NOT increment `target_not_ro_sealed_skip`), while
        //    closed `!ro_sealed` `v1` slot 61 IS still skipped (`target_not_ro_sealed_skip`)!
        kwir.register_chain_4(
            8u64 << 32,
            0x400u64 | (16u64 << 32),
            32u64 | (16u64 << 16) | (8u64 << 32),
        );
        // Set block.op = 0 == expected_op and tlb_x gen match so non-ro v2 block executes cleanly.
        write_u32_shared(cpu_off + 0x80, 0);
        let nx_before_nr = KWIR_COUNTERS.native_xfer_patched.load(Ordering::Relaxed);
        let nr_skip_before = KWIR_COUNTERS.target_not_ro_sealed_skip.load(Ordering::Relaxed);
        assert_eq!(call_d(pc_nr, closed_d, 0, 100), (98 << 8) | 64);
        assert_eq!(
            KWIR_COUNTERS.target_not_ro_sealed_skip.load(Ordering::Relaxed),
            nr_skip_before,
            "!ro_sealed v2 target with reg4 registered must NOT increment target_not_ro_sealed_skip"
        );
        assert!(
            KWIR_COUNTERS.native_xfer_patched.load(Ordering::Relaxed) > nx_before_nr,
            "!ro_sealed v2 target with reg4 registered must be patched into native_xfer"
        );
        assert_eq!(call_d(pc_v1_nr, closed_d, 0, 100), (98 << 8) | 64);
        assert!(KWIR_COUNTERS.target_not_ro_sealed_skip.load(Ordering::Relaxed) >= 1);

        // 9. `irq_break` & `budget_break` on `pc_v1_em1` (not tail-linked, so always reaches host loop)
        assert_eq!(call_d(pc_v1_em1, closed_d, 1, 100), (100 << 8) | 64);
        assert!(KWIR_COUNTERS.irq_break.load(Ordering::Relaxed) >= 1);
        assert_eq!(call_d(pc_v1_em1, closed_d, 0, 1), (1 << 8) | 64); // jl=1 < target_ninsn=2
        assert!(KWIR_COUNTERS.budget_break.load(Ordering::Relaxed) >= 1);

        // Verify top-N miss targets map & summary output.
        let maps = lock_or_recover(kwir_stats_maps());
        assert!(maps.taillink_miss_targets.contains_key(&(pc_uncompiled, "xfer_miss_not_compiled")));
        assert!(maps.taillink_miss_targets.contains_key(&(pc_not_kwir, "xfer_hit_not_kwir")));
        assert!(maps.taillink_miss_targets.contains_key(&(pc_nr, "xfer_hit_mem_or_non_ro_blocked")));
        assert!(maps.taillink_miss_targets.contains_key(&(pc_t0, "grow_break")));
        assert!(maps.taillink_miss_targets.contains_key(&(pc_c, "native_xfer_collision")));
        assert!(maps.taillink_miss_targets.contains_key(&(pc_v1_em1, "target_is_v1")));
        assert!(maps.taillink_miss_targets.contains_key(&(pc_v1_nr, "target_not_ro_sealed")));
        assert!(maps.taillink_miss_targets.contains_key(&(pc_v1_em1, "irq_break")));
        assert!(maps.taillink_miss_targets.contains_key(&(pc_v1_em1, "budget_break")));
        drop(maps);

        let summary = format_kwir_stats_summary(Some("xfer-test"));
        assert!(summary.contains("xfer_miss_not_compiled="));
        assert!(summary.contains("native_xfer_collision_skip="));
        assert!(summary.contains("target_is_v1="));
        assert!(summary.contains("target_not_ro_sealed="));
    }

    #[test]
    fn kwir_xfer_epoch_invalidates_taillinks_native_xfer_and_known_targets() {
        let mut cfg = Config::new();
        cfg.shared_memory(true);
        let engine = Engine::new(&cfg).expect("wasmtime engine");
        let mem0 = SharedMemory::new(&engine, MemoryType::shared(4, 4).unwrap()).expect("mem0");
        let mut store = Store::new(&engine, ());
        let kwir = KwirEngine::new();

        let x_off = 0x1000usize;
        let cpu_off = 0x2000usize;
        let cur_entry_off = 0x10usize;
        let cur_off = 0x18usize;
        let cur_slot_off = 0x20usize;
        let grow_thresh_off = 0x24usize;
        let xfer_epoch_off = 0x28usize;
        let slot_ref_off = 0x40usize;
        let xfer_off = 0x1_0000usize;
        let npool_max = 64usize;

        kwir.register_chain_1(
            (xfer_off as u64) | ((cur_slot_off as u64) << 32),
            (cur_entry_off as u64) | ((cur_off as u64) << 32),
            (slot_ref_off as u64) | ((grow_thresh_off as u64) << 32),
        );
        kwir.register_chain_2(0, npool_max as u64, 0);
        kwir.register_xfer_epoch(xfer_epoch_off as u64);

        let write_u32_shared = |off: usize, val: u32| {
            let ptr = mem0.data().as_ptr().cast::<u8>().cast_mut();
            unsafe {
                ptr::write_unaligned(ptr.add(off) as *mut u32, val.to_le());
            }
        };
        let insert_xfer = |pc: u64, tidx: u32| {
            let xs = (((pc >> 2) ^ (pc >> 13)) as usize) & 2047;
            let base = cpu_off + xfer_off + xs * 32;
            let pool_slot_word = 0x8000u64 | u64::from(tidx);
            let info = (u64::from(tidx) << 48) | (pool_slot_word << 32) | (2u64 << 25) | 1u64;
            let way0_pc = read_u64_shared(&mem0, base);
            if way0_pc == 0 || way0_pc == pc {
                write_u64_shared(&mem0, base, pc);
                write_u64_shared(&mem0, base + 8, info);
            } else {
                write_u64_shared(&mem0, base + 16, pc);
                write_u64_shared(&mem0, base + 24, info);
            }
        };

        // Dispatcher D (slot 60) -> BR X2; targets T0 (61), T1 (62), T2 (63 -> native_xfer).
        let rd_insts = [
            wi(IrOp::GetX, IrTy::I64, 2, NO_VAL, NO_VAL, NO_VAL, 0),
            wi(IrOp::TermIndirect, IrTy::Void, 0, 0, NO_VAL, NO_VAL, 0),
        ];
        let rd_wire = encode_kwir_v2(FLAG_RO_SEALED, &[(&[], &rd_insts, 0x6000_0000, 0x04, 1)]);
        let make_target = |start_pc: u64, delta: u64, stop_pc: u64| {
            let imms = [delta, stop_pc];
            let insts = [
                wi(IrOp::GetX, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
                wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
                wi(IrOp::Add64, IrTy::I64, 0, 0, 1, NO_VAL, 0),
                wi(IrOp::SetX, IrTy::Void, 0, 2, NO_VAL, NO_VAL, 0),
                wi(IrOp::TermGoto, IrTy::Void, 0, NO_VAL, NO_VAL, NO_VAL, 1),
            ];
            encode_kwir_v2(FLAG_RO_SEALED, &[(&imms, &insts, start_pc, 0x10, 2)])
        };

        let pc_t0 = 0x6000_1000u64;
        let pc_t1 = 0x6000_2000u64;
        let pc_t2 = 0x6000_3000u64;
        let comp_d = kwir.compile_and_register_slot(60, &rd_wire).unwrap();
        let _c61 = kwir
            .compile_and_register_slot(61, &make_target(pc_t0, 10, 0x6000_9001))
            .unwrap();
        let _c62 = kwir
            .compile_and_register_slot(62, &make_target(pc_t1, 20, 0x6000_9002))
            .unwrap();
        let _c63 = kwir
            .compile_and_register_slot(63, &make_target(pc_t2, 30, 0x6000_9003))
            .unwrap();
        insert_xfer(pc_t0, 61);
        insert_xfer(pc_t1, 62);
        insert_xfer(pc_t2, 63);

        let f_d = kwir
            .wrap_slot_func(
                &mut store,
                mem0.clone(),
                None,
                comp_d.block,
                comp_d.tail_entry,
                Arc::clone(&comp_d.lease),
            )
            .typed::<(i64, i64, i64, i64), i64>(&store)
            .unwrap();

        let mut call_d = |target_pc: u64| {
            write_u64_shared(&mem0, x_off, 1);
            write_u64_shared(&mem0, x_off + 16, target_pc);
            write_u32_shared(cpu_off + cur_entry_off, 0);
            write_u32_shared(cpu_off + cur_slot_off, (60u32 << 16) | 0x803c);
            f_d.call(&mut store, (x_off as i64, cpu_off as i64, 0, 100))
                .unwrap()
        };

        // Populate inline PIC (T0, T1) + native_xfer (T2) + known_targets.
        write_u64_shared(&mem0, cpu_off + xfer_epoch_off, 0);
        assert_eq!(call_d(pc_t0), (98 << 8) | 64);
        assert_eq!(call_d(pc_t1), (98 << 8) | 64);
        assert_eq!(call_d(pc_t2), (98 << 8) | 64);

        let idx_t2 = native_xfer_set_idx(pc_t2) * NATIVE_XFER_WAYS;
        let nx_before = unsafe { ptr::read(kwir.native_xfer_ptr().add(idx_t2)) };
        assert_ne!(nx_before.target_fn, 0);
        assert!(kwir.known_target_fn(pc_t0).is_some());
        assert!(kwir.known_target_fn(pc_t2).is_some());
        assert_ne!(
            kwir.slots.get().unwrap()[61]
                .known_entry_mask
                .load(Ordering::Relaxed),
            0
        );

        // Simulate `switch_mm`: clear guest `xfer` and bump `xfer_epoch` from 0 -> 1!
        for pc in [pc_t0, pc_t1, pc_t2] {
            let xs = (((pc >> 2) ^ (pc >> 13)) as usize) & 2047;
            let base = cpu_off + xfer_off + xs * 32;
            write_u64_shared(&mem0, base, 0);
            write_u64_shared(&mem0, base + 8, 0);
            write_u64_shared(&mem0, base + 16, 0);
            write_u64_shared(&mem0, base + 24, 0);
        }
        write_u64_shared(&mem0, cpu_off + xfer_epoch_off, 1);

        // Next `enter()` sees `cur_epoch (1) != last_xfer_epoch (0)` and atomically invalidates
        // ALL TailLinks, native_xfer entries, known_targets, and known_entry_mask!
        // Because guest `xfer` was cleared, calling `pc_t0` MUST NOT jump via stale TailLink!
        assert_eq!(call_d(pc_t0), (100 << 8) | 64);
        assert_eq!(
            read_u64_shared(&mem0, x_off),
            1,
            "stale TailLink must NOT execute target T0 after xfer_epoch bump"
        );
        assert_eq!(read_u64_shared(&mem0, x_off + 256), pc_t0);
        assert_eq!(kwir.last_xfer_epoch.load(Ordering::Acquire), 1);

        let nx_after = unsafe { ptr::read(kwir.native_xfer_ptr().add(idx_t2)) };
        assert_eq!(nx_after.target_fn, 0, "native_xfer must be cleared on xfer_epoch bump");
        assert!(kwir.known_target_fn(pc_t0).is_none());
        assert!(kwir.known_target_fn(pc_t2).is_none());
        assert_eq!(
            kwir.slots.get().unwrap()[61]
                .known_entry_mask
                .load(Ordering::Relaxed),
            0
        );
    }

    #[test]
    fn kwir_chain_setup_none_returns_handback_zero_without_entering_native() {
        let mut cfg = Config::new();
        cfg.shared_memory(true);
        let engine = Engine::new(&cfg).expect("wasmtime engine");
        // 1 page = 64 KiB: `xfer` (`XFER_BYTES = 64 KiB`) at `cpu_off + 0x1000` is OOB,
        // forcing `chain_setup == None` while `chain_opt.is_some()`!
        let mem0 = SharedMemory::new(&engine, MemoryType::shared(1, 1).unwrap()).expect("mem0");
        let mut store = Store::new(&engine, ());
        let kwir = KwirEngine::new();

        kwir.register_chain_1(
            (0x1000u64) | (0x20u64 << 32), // xfer_off = 0x1000 -> OOB in 64 KiB mem0
            (0x10u64) | (0x18u64 << 32),   // cur_entry_off, cur_off (in-bounds)
            (0x40u64) | (0x24u64 << 32),
        );
        kwir.register_chain_2(0, 64, 0);

        let imms = [1u64, 0x6100_9000u64];
        let insts = [
            wi(IrOp::GetX, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
            wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
            wi(IrOp::Add64, IrTy::I64, 0, 0, 1, NO_VAL, 0),
            wi(IrOp::SetX, IrTy::Void, 0, 2, NO_VAL, NO_VAL, 0),
            wi(IrOp::TermGoto, IrTy::Void, 0, NO_VAL, NO_VAL, NO_VAL, 1),
        ];
        let wire = encode_kwir_v2(FLAG_RO_SEALED, &[(&imms, &insts, 0x6100_0000, 0x10, 2)]);
        let comp = kwir.compile_and_register_slot(70, &wire).unwrap();
        let func = kwir
            .wrap_slot_func(
                &mut store,
                mem0.clone(),
                None,
                comp.block,
                comp.tail_entry,
                Arc::clone(&comp.lease),
            )
            .typed::<(i64, i64, i64, i64), i64>(&store)
            .unwrap();

        write_u64_shared(&mem0, 0x1000, 41);
        let ret = func.call(&mut store, (0x1000, 0x2000, 0, 77)).unwrap();
        assert_eq!(
            ret,
            77 << 8,
            "chain_opt.is_some() && chain_setup.is_none() must hand back 0 without executing native code"
        );
        assert_eq!(
            read_u64_shared(&mem0, 0x1000),
            41,
            "entry_fn must NOT have executed when chain_setup is None"
        );
    }

    #[test]
    fn kwir_null_mmu_guard_protects_linked_has_mem_target() {
        let mut cfg = Config::new();
        cfg.shared_memory(true);
        let engine = Engine::new(&cfg).expect("wasmtime engine");
        // 16 pages = 1 MiB (fits SW D-TLB + xfer).
        let mem0 = SharedMemory::new(&engine, MemoryType::shared(16, 16).unwrap()).expect("mem0");
        let mut store = Store::new(&engine, ());
        let kwir = KwirEngine::new();

        let x_off = 0x1000usize;
        let cpu_off = 0x2000usize;
        let cur_entry_off = 0x10usize;
        let cur_off = 0x18usize;
        let cur_slot_off = 0x20usize;
        let grow_thresh_off = 0x24usize;
        let slot_ref_off = 0x40usize;
        let xfer_off = 0x1_0000usize;

        kwir.register_chain_1(
            (xfer_off as u64) | ((cur_slot_off as u64) << 32),
            (cur_entry_off as u64) | ((cur_off as u64) << 32),
            (slot_ref_off as u64) | ((grow_thresh_off as u64) << 32),
        );
        kwir.register_chain_2(0, 64, 0);

        // Slot 71: pure ALU v2 block (`has_mem == false`) that jumps to 0x6200_1000.
        let src_imms = [0x6200_1000u64];
        let src_insts = [wi(IrOp::TermGoto, IrTy::Void, 0, NO_VAL, NO_VAL, NO_VAL, 0)];
        let src_wire = encode_kwir_v2(FLAG_RO_SEALED, &[(&src_imms, &src_insts, 0x6200_0000, 0x04, 1)]);

        // Slot 72: SW D-TLB `has_mem == true` v2 block at 0x6200_1000.
        let dst_imms = [0x6200_9000u64];
        let dst_insts = [
            wi(IrOp::GetX, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
            wi(IrOp::MemLoad, IrTy::I64, 0, 0, NO_VAL, NO_VAL, 3),
            wi(IrOp::SetX, IrTy::Void, 1, 1, NO_VAL, NO_VAL, 0),
            wi(IrOp::TermGoto, IrTy::Void, 1, NO_VAL, NO_VAL, NO_VAL, 0),
        ];
        let dst_wire = encode_kwir_v2(
            FLAG_RO_SEALED | FLAG_HAS_MEM | FLAG_MEM32,
            &[(&dst_imms, &dst_insts, 0x6200_1000, 0x08, 2)],
        );

        let comp_src = kwir.compile_and_register_slot(71, &src_wire).unwrap();
        let comp_dst = kwir.compile_and_register_slot(72, &dst_wire).unwrap();
        assert!(!comp_src.block.has_mem);
        assert!(comp_dst.block.has_mem && !comp_dst.block.is_hw_mmu);

        // Simulate a patched `TailLink` targeting `has_mem` SW-DTLB slot 72.
        let mut fake_link = Box::new(TailLink {
            target_fn: comp_dst.block.func as usize,
            target_pc: 0x6200_1000,
            entry_and_ninsn: 2u64 << 32,
            slot_word: (72u64 << 16) | 0x8048,
        });
        kwir.record_incoming_links(&[(72, (&mut *fake_link as *mut TailLink) as usize, comp_dst.block.func as usize)]);
        assert!(kwir.has_linked_sw_dtlb.load(Ordering::Acquire));

        // Entering `has_mem == false` slot 71 BEFORE SW D-TLB op 14 is registered MUST hand back
        // cleanly at op 0 instead of risking a null `tlb_r_ptr`/`tlb_w_ptr` SIGSEGV across TailLink!
        let f_src = kwir
            .wrap_slot_func(
                &mut store,
                mem0.clone(),
                None,
                comp_src.block,
                comp_src.tail_entry,
                Arc::clone(&comp_src.lease),
            )
            .typed::<(i64, i64, i64, i64), i64>(&store)
            .unwrap();
        let ret_before = f_src
            .call(&mut store, (x_off as i64, cpu_off as i64, 0, 50))
            .unwrap();
        assert_eq!(
            ret_before,
            50 << 8,
            "null SW D-TLB pointers must hand back 0 when a linked SW-DTLB target exists"
        );

        // After `invalidate_all_links`, `has_linked_sw_dtlb` is cleared and pure ALU slot 71 runs again!
        kwir.invalidate_all_links();
        assert!(!kwir.has_linked_sw_dtlb.load(Ordering::Acquire));
        let ret_after = f_src
            .call(&mut store, (x_off as i64, cpu_off as i64, 0, 50))
            .unwrap();
        assert_eq!(ret_after, (50 << 8) | 64);
    }

    #[test]
    fn kwir_engine_drop_cleans_fn_wire_meta_and_budget_reject_preserves_existing_slot() {
        let _guard = KwirStatsTestGuard::new(true);

        let imms1 = [1u64, 0x6300_9000u64];
        let insts1 = [
            wi(IrOp::GetX, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
            wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
            wi(IrOp::Add64, IrTy::I64, 0, 0, 1, NO_VAL, 0),
            wi(IrOp::SetX, IrTy::Void, 0, 2, NO_VAL, NO_VAL, 0),
            wi(IrOp::TermGoto, IrTy::Void, 0, NO_VAL, NO_VAL, NO_VAL, 1),
        ];
        let wire1 = encode_kwir_v1_exact(&insts1, &imms1, 0x6300_0000, 0, 0, 0, 2, FLAG_RO_SEALED);
        let imms2 = [2u64, 0x6300_9004u64];
        let wire2 = encode_kwir_v1_exact(&insts1, &imms2, 0x6300_1000, 0, 0, 0, 2, FLAG_RO_SEALED);

        let fn_addr = {
            let kwir = KwirEngine::new();
            let comp1 = kwir.compile_and_register_slot(5, &wire1).unwrap();
            let addr1 = comp1.block.func as usize;
            assert!(
                lock_or_recover(kwir_stats_maps())
                    .fn_wire_meta
                    .contains_key(&addr1),
                "compiled block must register fn_wire_meta when stats enabled"
            );

            // P1-11: Rejected budget callback MUST NOT overwrite or clear existing slot 5!
            let err = kwir.compile_and_register_slot_with_budget(5, &wire2, |_| false);
            assert!(err.is_err(), "budget rejection must return Err");
            assert_eq!(
                kwir.slot_func_ptr(5),
                addr1,
                "existing slot 5 must remain intact after budget rejection"
            );
            drop(comp1);
            addr1
        };

        // Once `KwirEngine` drops, its `Drop` impl must remove all remaining `fn_wire_meta` keys!
        assert!(
            !lock_or_recover(kwir_stats_maps())
                .fn_wire_meta
                .contains_key(&fn_addr),
            "Drop for KwirEngine must clean up remaining fn_wire_meta entries"
        );
    }

    #[test]
    fn kwir_caller_free_slot_cleans_slot_outgoing_targets_and_checks_slot_word() {
        let kwir = KwirEngine::new();
        let make_single = |start_pc: u64, next_pc: u64| {
            let imms = [next_pc];
            let insts = [wi(IrOp::TermGoto, IrTy::Void, 0, NO_VAL, NO_VAL, NO_VAL, 0)];
            encode_kwir_v2(FLAG_RO_SEALED, &[(&imms, &insts, start_pc, 0x04, 1)])
        };
        let c_caller = kwir
            .compile_and_register_slot(80, &make_single(0x6400_0000, 0x6400_1000))
            .unwrap();
        let c_target = kwir
            .compile_and_register_slot(81, &make_single(0x6400_1000, 0x6400_9000))
            .unwrap();
        let target_fn = c_target.block.func as usize;
        assert!(c_caller.block.link_start < c_caller.block.link_end);

        let mut link = Box::new(TailLink {
            target_fn,
            target_pc: 0x6400_1000,
            entry_and_ninsn: 1u64 << 32,
            slot_word: (81u64 << 16) | 0x8051,
        });
        let lptr = (&mut *link as *mut TailLink) as usize;
        kwir.record_links_and_known(&[(80, 81, lptr, target_fn)], &[]);
        {
            let st = lock_or_recover(&kwir.compiler);
            assert!(st.slot_incoming_links.get(&81).is_some_and(|s| s.contains(&lptr)));
            assert!(st.slot_outgoing_targets.contains_key(&80));
        }

        // Freeing caller slot 80 must remove `lptr` from `slot_incoming_links[81]` immediately!
        kwir.free_slot(80);
        {
            let st = lock_or_recover(&kwir.compiler);
            assert!(
                !st.slot_incoming_links
                    .get(&81)
                    .is_some_and(|s| s.contains(&lptr)),
                "freeing caller slot must purge its outgoing TailLink ptrs from target's incoming set"
            );
            assert!(!st.slot_outgoing_targets.contains_key(&80));
        }

        // Also test `slot_word` defense: if a link recorded for slot 81 now has `slot_word`
        // belonging to slot 99, `free_slot(81)` must NOT zero its `target_fn`!
        let mut recycled_link = Box::new(TailLink {
            target_fn,
            target_pc: 0x6400_2000,
            entry_and_ninsn: 1u64 << 32,
            slot_word: (99u64 << 16) | 0x8063,
        });
        let rptr = (&mut *recycled_link as *mut TailLink) as usize;
        kwir.record_links_and_known(&[(u32::MAX, 81, rptr, target_fn)], &[]);
        kwir.free_slot(81);
        assert_eq!(
            recycled_link.target_fn, target_fn,
            "unlink_slot_locked must verify slot_word >> 16 == slot before clearing TailLink"
        );
    }

    struct KwirDiskCacheTestGuard<'a> {
        _lock: std::sync::MutexGuard<'a, ()>,
    }

    impl<'a> KwirDiskCacheTestGuard<'a> {
        fn new(root: &std::path::Path) -> Self {
            let lock = lock_or_recover(&super::super::kwir_disk_cache::KWIR_DISK_CACHE_TEST_LOCK);
            super::super::kwir_disk_cache::configure_kwir_disk_cache(Some(root));
            Self { _lock: lock }
        }
    }

    impl Drop for KwirDiskCacheTestGuard<'_> {
        fn drop(&mut self) {
            super::super::kwir_disk_cache::configure_kwir_disk_cache(None);
        }
    }

    #[test]
    fn kwir_disk_cache_end_to_end_v2_relocatable_roundtrip() {
        use super::super::kwir_disk_cache::{
            flush_pending_async_kwbin_writes, kwir_disk_cache_stats, persist_kwbin_sync,
        };

        let _stats_guard = KwirStatsTestGuard::new(true);
        let tmp = tempfile::tempdir().expect("tempdir for kwir disk cache");
        let _disk_guard = KwirDiskCacheTestGuard::new(tmp.path());

        let mut cfg = Config::new();
        cfg.shared_memory(true);
        let engine = Engine::new(&cfg).expect("wasmtime engine");
        let mem0 = SharedMemory::new(&engine, MemoryType::shared(4, 4).unwrap()).expect("mem0");
        let mut store = Store::new(&engine, ());

        let x_off = 0x1000usize;
        let cpu_off = 0x2000usize;
        let cur_entry_off = 0x10usize;
        let cur_off = 0x18usize;
        let cur_slot_off = 0x20usize;
        let grow_thresh_off = 0x24usize;
        let slot_ref_off = 0x40usize;
        let xfer_off = 0x1_0000usize;
        let npool_max = 64usize;

        let write_u32_shared = |off: usize, val: u32| {
            let ptr = mem0.data().as_ptr().cast::<u8>().cast_mut();
            unsafe {
                ptr::write_unaligned(ptr.add(off) as *mut u32, val.to_le());
            }
        };
        let insert_xfer = |pc: u64, tidx: u32, target_ninsn: u32| {
            let xs = (((pc >> 2) ^ (pc >> 13)) as usize) & 2047;
            let base = cpu_off + xfer_off + xs * 32;
            let pool_slot_word = 0x8000u64 | u64::from(tidx);
            let info = (u64::from(tidx) << 48)
                | (pool_slot_word << 32)
                | (u64::from(target_ninsn) << 25)
                | 1u64;
            write_u64_shared(&mem0, base, pc);
            write_u64_shared(&mem0, base + 8, info);
        };
        let clear_xfer = |pc: u64| {
            let xs = (((pc >> 2) ^ (pc >> 13)) as usize) & 2047;
            let base = cpu_off + xfer_off + xs * 32;
            write_u64_shared(&mem0, base, 0);
            write_u64_shared(&mem0, base + 8, 0);
        };

        let pc_a = 0x5500_0000u64;
        let pc_b = 0x5500_1000u64;
        let pc_stop = 0x5500_9000u64;
        let make_region = |start_pc: u64, delta: u64, next_pc: u64| {
            let imms = [delta, next_pc];
            let insts = [
                wi(IrOp::GetX, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
                wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
                wi(IrOp::Add64, IrTy::I64, 0, 0, 1, NO_VAL, 0),
                wi(IrOp::SetX, IrTy::Void, 0, 2, NO_VAL, NO_VAL, 0),
                wi(IrOp::TermGoto, IrTy::Void, 0, NO_VAL, NO_VAL, NO_VAL, 1),
            ];
            encode_kwir_v2(FLAG_RO_SEALED, &[(&imms, &insts, start_pc, 0x10, 2)])
        };
        let wire_a = make_region(pc_a, 17, pc_b);
        let wire_b = make_region(pc_b, 25, pc_stop);

        // Engine 1: cold compile -> async `.kwbin` persist -> flush -> execute.
        let kwir1 = KwirEngine::new();
        kwir1.register_chain_1(
            (xfer_off as u64) | ((cur_slot_off as u64) << 32),
            (cur_entry_off as u64) | ((cur_off as u64) << 32),
            (slot_ref_off as u64) | ((grow_thresh_off as u64) << 32),
        );
        kwir1.register_chain_2(0, npool_max as u64, 0);

        let comp_a1 = kwir1
            .compile_and_register_slot(10, &wire_a)
            .expect("engine 1 compile A");
        let comp_b1 = kwir1
            .compile_and_register_slot(11, &wire_b)
            .expect("engine 1 compile B");
        assert!(!comp_a1.cache_hit && !comp_a1.disk_hit);
        assert!(!comp_b1.cache_hit && !comp_b1.disk_hit);
        assert!(comp_a1.block.link_start < comp_a1.block.link_end);
        flush_pending_async_kwbin_writes();

        insert_xfer(pc_b, 11, 2);
        let f_a1 = kwir1
            .wrap_slot_func(
                &mut store,
                mem0.clone(),
                None,
                comp_a1.block,
                comp_a1.tail_entry,
                Arc::clone(&comp_a1.lease),
            )
            .typed::<(i64, i64, i64, i64), i64>(&store)
            .unwrap();
        write_u64_shared(&mem0, x_off, 100);
        write_u32_shared(cpu_off + cur_entry_off, 0);
        write_u32_shared(cpu_off + cur_slot_off, (10u32 << 16) | 0x800a);
        assert_eq!(
            f_a1.call(&mut store, (x_off as i64, cpu_off as i64, 0, 100))
                .unwrap(),
            (98 << 8) | 64
        );
        assert_eq!(read_u64_shared(&mem0, x_off), 142);
        assert_eq!(read_u64_shared(&mem0, x_off + 256), pc_stop);

        // Engine 2: brand new `KwirEngine` (empty memory cache, fresh arena & `TailLinkPool`).
        let kwir2 = KwirEngine::new();
        kwir2.register_chain_1(
            (xfer_off as u64) | ((cur_slot_off as u64) << 32),
            (cur_entry_off as u64) | ((cur_off as u64) << 32),
            (slot_ref_off as u64) | ((grow_thresh_off as u64) << 32),
        );
        kwir2.register_chain_2(0, npool_max as u64, 0);

        let disk_hits_before = kwir_disk_cache_stats().hits;
        let stat_disk_hits_before = KWIR_COUNTERS.compile_disk_hits.load(Ordering::Relaxed);

        let comp_a2 = kwir2
            .compile_and_register_slot(20, &wire_a)
            .expect("engine 2 load A from disk");
        let comp_b2 = kwir2
            .compile_and_register_slot(21, &wire_b)
            .expect("engine 2 load B from disk");
        assert!(!comp_a2.cache_hit && comp_a2.disk_hit);
        assert!(!comp_b2.cache_hit && comp_b2.disk_hit);
        assert!(comp_a2.block.link_start < comp_a2.block.link_end);
        assert!(kwir_disk_cache_stats().hits >= disk_hits_before + 2);
        assert!(KWIR_COUNTERS.compile_disk_hits.load(Ordering::Relaxed) >= stat_disk_hits_before + 2);
        let summary = format_kwir_stats_summary(Some("disk-cache"));
        assert!(summary.contains("disk_hits="));

        // First call on Engine 2 resolves guest `xfer` and patches Engine 2's fresh `TailLink`.
        insert_xfer(pc_b, 21, 2);
        let f_a2 = kwir2
            .wrap_slot_func(
                &mut store,
                mem0.clone(),
                None,
                comp_a2.block,
                comp_a2.tail_entry,
                Arc::clone(&comp_a2.lease),
            )
            .typed::<(i64, i64, i64, i64), i64>(&store)
            .unwrap();
        write_u64_shared(&mem0, x_off, 200);
        write_u32_shared(cpu_off + cur_entry_off, 0);
        write_u32_shared(cpu_off + cur_slot_off, (20u32 << 16) | 0x8014);
        assert_eq!(
            f_a2.call(&mut store, (x_off as i64, cpu_off as i64, 0, 100))
                .unwrap(),
            (98 << 8) | 64
        );
        assert_eq!(read_u64_shared(&mem0, x_off), 242);
        assert_eq!(read_u64_shared(&mem0, x_off + 256), pc_stop);

        // Clear guest `xfer` so the second call can ONLY reach B via the live patched
        // `TailLink` relocated into Engine 2's fresh `TailLinkPool`!
        clear_xfer(pc_b);
        write_u64_shared(&mem0, x_off, 300);
        write_u32_shared(cpu_off + cur_entry_off, 0);
        write_u32_shared(cpu_off + cur_slot_off, (20u32 << 16) | 0x8014);
        assert_eq!(
            f_a2.call(&mut store, (x_off as i64, cpu_off as i64, 0, 100))
                .unwrap(),
            (98 << 8) | 64
        );
        assert_eq!(read_u64_shared(&mem0, x_off), 342);
        assert_eq!(read_u64_shared(&mem0, x_off + 256), pc_stop);

        // Self-healing fallback: a valid `.kwbin` envelope containing malformed `KWRA` payload
        // must fall through cleanly to fresh Cranelift compilation instead of failing.
        let isa_tag = lock_or_recover(&kwir2.compiler)
            .isa_abi_tag
            .clone()
            .expect("isa_abi_tag initialized");
        let wire_c = make_region(0x5500_2000, 7, 0x5500_9008);
        let (hash_c, _) = canonical_kwir_disk_key(&wire_c).expect("canonical key for wire_c");
        persist_kwbin_sync(&isa_tag, &hash_c, 0, b"NOT-A-VALID-KWRA-ARTIFACT").unwrap();
        let comp_c = kwir2
            .compile_and_register_slot(22, &wire_c)
            .expect("corrupt KWRA payload must fall back to fresh Cranelift compile");
        assert!(!comp_c.disk_hit);
    }

    #[test]
    fn kwir_disk_cache_tier1_upgrade_skips_recompilation_on_reload() {
        use super::super::kwir_disk_cache::{
            flush_pending_async_kwbin_writes, persist_kwbin_sync, try_load_kwbin,
        };

        let tmp = tempfile::tempdir().expect("tempdir for kwir tier1 disk cache");
        let _disk_guard = KwirDiskCacheTestGuard::new(tmp.path());

        let mut cfg = Config::new();
        cfg.shared_memory(true);
        let engine = Engine::new(&cfg).expect("wasmtime engine");
        let mem0 = SharedMemory::new(&engine, MemoryType::shared(4, 4).unwrap()).expect("mem0");
        let mut store = Store::new(&engine, ());

        let make_step = |delta: u64, next_pc: u64| {
            let imms = [delta, next_pc];
            let insts = [
                wi(IrOp::GetX, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
                wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
                wi(IrOp::Add64, IrTy::I64, 0, 0, 1, NO_VAL, 0),
                wi(IrOp::SetX, IrTy::Void, 0, 2, NO_VAL, NO_VAL, 0),
                wi(IrOp::TermGoto, IrTy::Void, 0, NO_VAL, NO_VAL, NO_VAL, 1),
            ];
            (imms, insts)
        };
        let pc_hot = 0x5600_0000u64;
        let pc_exit = 0x5600_9000u64;
        let (m0, n0) = make_step(1, pc_hot + 0x10);
        let (m1, n1) = make_step(2, pc_hot + 0x20);
        let (m2, n2) = make_step(3, pc_hot + 0x30);
        let (m3, n3) = make_step(4, pc_exit);
        let wire_hot = encode_kwir_v2(
            FLAG_RO_SEALED,
            &[
                (&m0, &n0, pc_hot, 0x10, 2),
                (&m1, &n1, pc_hot + 0x10, 0x10, 2),
                (&m2, &n2, pc_hot + 0x20, 0x10, 2),
                (&m3, &n3, pc_hot + 0x30, 0x10, 2),
            ],
        );
        let (wire_sha256, _) =
            canonical_kwir_disk_key(&wire_hot).expect("canonical key for wire_hot");

        // Engine 1: compile Tier-0 and upgrade to Tier-1 `speed`, persisting `KWBIN_FLAG_TIER1`.
        let kwir1 = KwirEngine::new();
        let comp1 = kwir1
            .compile_and_register_slot(30, &wire_hot)
            .expect("engine 1 compile hot region");
        let fn_t0 = comp1.block.func as usize;
        let isa_tag = lock_or_recover(&kwir1.compiler)
            .isa_abi_tag
            .clone()
            .expect("isa_abi_tag initialized");

        if tier1_enabled() {
            if kwir1.slot_func_ptr(30) == fn_t0
                && !kwir1.is_tier1_in_flight(fn_t0)
                && !kwir1.has_ready_tier1.load(Ordering::Acquire)
            {
                kwir1.try_enqueue_tier1_for_slot(30, fn_t0);
            }
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
            while kwir1.slot_func_ptr(30) == fn_t0
                && !kwir1.has_ready_tier1.load(Ordering::Acquire)
            {
                assert!(
                    std::time::Instant::now() < deadline,
                    "timed out waiting for Tier-1 relocatable upgrade"
                );
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            kwir1.drain_ready_tier1();
            let fn_t1 = kwir1.slot_func_ptr(30);
            assert_ne!(fn_t1, 0);
            assert_ne!(fn_t1, fn_t0, "slot 30 must upgrade to Tier-1 speed code");
            flush_pending_async_kwbin_writes();
        } else {
            let tuning = NativeJitTuning {
                preserve_frame_pointers: cfg!(target_arch = "x86_64"),
                full_hw_perm: true,
                va_limit_is_4gib: true,
                v1_tail_links: v1_tail_links_enabled(),
                ..Default::default()
            };
            let mut recompiler = SpeedRecompiler::new(tuning).expect("SpeedRecompiler");
            let artifact = recompiler
                .recompile_relocatable(&wire_hot)
                .expect("recompile_relocatable");
            persist_kwbin_sync(&isa_tag, &wire_sha256, KWBIN_FLAG_TIER1, &artifact.to_bytes())
                .unwrap();
        }

        let on_disk = try_load_kwbin(&isa_tag, &wire_sha256).expect("Tier-1 .kwbin must exist");
        assert_ne!(
            on_disk.flags & KWBIN_FLAG_TIER1,
            0,
            "persisted Tier-1 .kwbin must carry KWBIN_FLAG_TIER1"
        );

        // Engine 2: fresh `KwirEngine` loads Tier-1 `.kwbin` directly from disk and must NEVER
        // re-queue it for Tier-1 recompilation.
        let kwir2 = KwirEngine::new();
        let comp2 = kwir2
            .compile_and_register_slot(31, &wire_hot)
            .expect("engine 2 load Tier-1 .kwbin");
        assert!(!comp2.cache_hit && comp2.disk_hit);
        let fn_loaded = comp2.block.func as usize;
        {
            let st2 = lock_or_recover(&kwir2.compiler);
            assert!(
                st2.tier1_promoted_fns.contains(&fn_loaded),
                "disk-loaded Tier-1 fn must be marked in tier1_promoted_fns"
            );
            assert!(
                !st2.slot_tier1_meta.contains_key(&31),
                "disk-loaded Tier-1 slot must not register deferred slot_tier1_meta"
            );
        }
        assert_eq!(
            kwir2.slots.get().unwrap()[31]
                .hot_hits
                .load(Ordering::Relaxed),
            TIER1_DONE_SENTINEL,
            "disk-loaded Tier-1 slot must have hot_hits == TIER1_DONE_SENTINEL"
        );
        kwir2.try_enqueue_tier1_for_slot(31, fn_loaded);
        assert!(
            !kwir2.is_tier1_in_flight(fn_loaded),
            "disk-loaded Tier-1 fn must never be re-queued for Tier-1"
        );

        // Execute the disk-loaded Tier-1 region in Engine 2 and verify exact guest outputs.
        let f2 = kwir2
            .wrap_slot_func(
                &mut store,
                mem0.clone(),
                None,
                comp2.block,
                comp2.tail_entry,
                Arc::clone(&comp2.lease),
            )
            .typed::<(i64, i64, i64, i64), i64>(&store)
            .unwrap();
        let x_off = 0x1000usize;
        let cpu_off = 0x2000usize;
        write_u64_shared(&mem0, x_off, 50);
        let ret = f2
            .call(&mut store, (x_off as i64, cpu_off as i64, 0, 100))
            .unwrap();
        assert_eq!(ret, (94 << 8) | 64);
        assert_eq!(read_u64_shared(&mem0, x_off), 60);
        assert_eq!(read_u64_shared(&mem0, x_off + 256), pc_exit);
    }

    #[test]
    fn kwir_disk_cache_aslr_shifted_so_hits_disk_and_executes_rebased() {
        use super::super::kwir_disk_cache::{
            flush_pending_async_kwbin_writes, kwir_disk_cache_stats, try_load_kwbin,
        };

        let _stats_guard = KwirStatsTestGuard::new(true);
        let tmp = tempfile::tempdir().expect("tempdir for ASLR kwir disk cache");
        let _disk_guard = KwirDiskCacheTestGuard::new(tmp.path());

        let mut cfg = Config::new();
        cfg.shared_memory(true);
        let engine = Engine::new(&cfg).expect("wasmtime engine");
        let mem0 = SharedMemory::new(&engine, MemoryType::shared(4, 4).unwrap()).expect("mem0");
        let mut store = Store::new(&engine, ());

        let x_off = 0x1000usize;
        let cpu_off = 0x2000usize;
        let cur_entry_off = 0x10usize;
        let cur_off = 0x18usize;
        let cur_slot_off = 0x20usize;
        let grow_thresh_off = 0x24usize;
        let slot_ref_off = 0x40usize;
        let xfer_off = 0x1_0000usize;
        let npool_max = 64usize;

        let write_u32_shared = |off: usize, val: u32| {
            let ptr = mem0.data().as_ptr().cast::<u8>().cast_mut();
            unsafe {
                ptr::write_unaligned(ptr.add(off) as *mut u32, val.to_le());
            }
        };
        let insert_xfer = |pc: u64, tidx: u32, target_ninsn: u32| {
            let xs = (((pc >> 2) ^ (pc >> 13)) as usize) & 2047;
            let base = cpu_off + xfer_off + xs * 32;
            let pool_slot_word = 0x8000u64 | u64::from(tidx);
            let info = (u64::from(tidx) << 48)
                | (pool_slot_word << 32)
                | (u64::from(target_ninsn) << 25)
                | 1u64;
            write_u64_shared(&mem0, base, pc);
            write_u64_shared(&mem0, base + 8, info);
        };
        let clear_xfer = |pc: u64| {
            let xs = (((pc >> 2) ^ (pc >> 13)) as usize) & 2047;
            let base = cpu_off + xfer_off + xs * 32;
            write_u64_shared(&mem0, base, 0);
            write_u64_shared(&mem0, base + 8, 0);
        };

        const PC_BASE_1: u64 = 0x0000_7f10_0000_0000;
        const PC_BASE_2: u64 = 0x0000_7f88_0000_0000;
        const ASLR_DELTA: u64 = PC_BASE_2 - PC_BASE_1;
        assert_eq!(ASLR_DELTA, 0x0000_0078_0000_0000);

        const PCREL_DELTA: u64 = 0x2040;
        const TARGET_B_DELTA: u64 = 0x1000;
        const STOP_DELTA: u64 = 0x9000;
        // Deliberately shares upper bits with `PC_BASE_1` to verify `K64` never rebases.
        const DATA_CONST: u64 = 0x0000_7f10_dead_beef;

        let make_pie_region_a = |pc_base: u64, block_off: u32, expected_op: u32| {
            let imms = [PCREL_DELTA, DATA_CONST, pc_base + TARGET_B_DELTA];
            let insts = [
                wi(IrOp::PcRel, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
                wi(IrOp::SetX, IrTy::Void, 1, 0, NO_VAL, NO_VAL, 0),
                wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 1),
                wi(IrOp::SetX, IrTy::Void, 2, 2, NO_VAL, NO_VAL, 0),
                wi(IrOp::TermGoto, IrTy::Void, 0, NO_VAL, NO_VAL, NO_VAL, 2),
            ];
            encode_kwir_v2_ex(
                FLAG_PIC_PC | FLAG_RO_SEALED,
                0,
                cur_entry_off as u32,
                cur_off as u32,
                &[V2MemberSpec {
                    mflags: 0,
                    imms: &imms,
                    insts: &insts,
                    start_pc: pc_base,
                    end_pc_off: 0x14,
                    n_insn: 3,
                    handback_op: 0,
                    expected_op,
                    block_off,
                }],
            )
        };
        let make_pie_region_b = |pc_base: u64, block_off: u32, expected_op: u32| {
            let imms = [0x55u64, pc_base + STOP_DELTA];
            let insts = [
                wi(IrOp::GetX, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
                wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
                wi(IrOp::Add64, IrTy::I64, 0, 0, 1, NO_VAL, 0),
                wi(IrOp::SetX, IrTy::Void, 0, 2, NO_VAL, NO_VAL, 0),
                wi(IrOp::TermGoto, IrTy::Void, 0, NO_VAL, NO_VAL, NO_VAL, 1),
            ];
            encode_kwir_v2_ex(
                FLAG_PIC_PC | FLAG_RO_SEALED,
                0,
                cur_entry_off as u32,
                cur_off as u32,
                &[V2MemberSpec {
                    mflags: 0,
                    imms: &imms,
                    insts: &insts,
                    start_pc: pc_base + TARGET_B_DELTA,
                    end_pc_off: 0x10,
                    n_insn: 2,
                    handback_op: 0,
                    expected_op,
                    block_off,
                }],
            )
        };

        let wire_a1 = make_pie_region_a(PC_BASE_1, 0x08, 0x1111_2222);
        let wire_b1 = make_pie_region_b(PC_BASE_1, 0x10, 0x3333_4444);
        let wire_a2 = make_pie_region_a(PC_BASE_2, 0x88, 0xaaaa_bbbb);
        let wire_b2 = make_pie_region_b(PC_BASE_2, 0x90, 0xcccc_dddd);

        // Verify canonical SHA-256 is identical across ASLR shift + dynamic metadata changes.
        let (key_a1, meta_a1) = canonical_kwir_disk_key(&wire_a1).expect("canon key A1");
        let (key_a2, meta_a2) = canonical_kwir_disk_key(&wire_a2).expect("canon key A2");
        assert_eq!(key_a1, key_a2, "ASLR-shifted PIE region A must share canonical SHA-256");
        assert!(meta_a1.pc_relocatable && meta_a1.is_region && meta_a1.ro_sealed);
        assert_eq!(meta_a1.pc_base, PC_BASE_1);
        assert_eq!(meta_a2.pc_base, PC_BASE_2);

        // Verify non-`ro_sealed` v2 regions skip disk cache completely.
        let mut wire_non_ro = wire_a1.clone();
        wire_non_ro[6..8].copy_from_slice(&FLAG_PIC_PC.to_le_bytes());
        assert!(
            canonical_kwir_disk_key(&wire_non_ro).is_none(),
            "!ro_sealed v2 region must skip disk cache"
        );

        // Engine 1: cold compile at `PC_BASE_1` -> flush `.kwbin`!
        let kwir1 = KwirEngine::new();
        kwir1.register_chain_1(
            (xfer_off as u64) | ((cur_slot_off as u64) << 32),
            (cur_entry_off as u64) | ((cur_off as u64) << 32),
            (slot_ref_off as u64) | ((grow_thresh_off as u64) << 32),
        );
        kwir1.register_chain_2(0, npool_max as u64, 0);

        let comp_a1 = kwir1
            .compile_and_register_slot(10, &wire_a1)
            .expect("engine 1 compile PIE A1");
        let comp_b1 = kwir1
            .compile_and_register_slot(11, &wire_b1)
            .expect("engine 1 compile PIE B1");
        assert!(!comp_a1.cache_hit && !comp_a1.disk_hit);
        assert!(!comp_b1.cache_hit && !comp_b1.disk_hit);
        assert!(comp_a1.block.link_start < comp_a1.block.link_end);
        flush_pending_async_kwbin_writes();

        // Execute Region A1 standalone (no xfer yet) -> verifies baseline PC_BASE_1 outputs.
        let f_a1 = kwir1
            .wrap_slot_func(
                &mut store,
                mem0.clone(),
                None,
                comp_a1.block,
                comp_a1.tail_entry,
                Arc::clone(&comp_a1.lease),
            )
            .typed::<(i64, i64, i64, i64), i64>(&store)
            .unwrap();
        write_u64_shared(&mem0, x_off, 100);
        write_u64_shared(&mem0, x_off + 8, 0);
        write_u64_shared(&mem0, x_off + 16, 0);
        write_u32_shared(cpu_off + cur_entry_off, 0);
        write_u32_shared(cpu_off + cur_slot_off, (10u32 << 16) | 0x800a);
        assert_eq!(
            f_a1.call(&mut store, (x_off as i64, cpu_off as i64, 0, 100))
                .unwrap(),
            (100 << 8) | 64
        );
        assert_eq!(read_u64_shared(&mem0, x_off + 8), PC_BASE_1 + PCREL_DELTA);
        assert_eq!(read_u64_shared(&mem0, x_off + 16), DATA_CONST);
        assert_eq!(
            read_u64_shared(&mem0, x_off + 256),
            PC_BASE_1 + TARGET_B_DELTA
        );

        // Engine 2: brand new `KwirEngine` compiles ASLR-shifted `PC_BASE_2` wire bytes -> HIT!
        let kwir2 = KwirEngine::new();
        kwir2.register_chain_1(
            (xfer_off as u64) | ((cur_slot_off as u64) << 32),
            (cur_entry_off as u64) | ((cur_off as u64) << 32),
            (slot_ref_off as u64) | ((grow_thresh_off as u64) << 32),
        );
        kwir2.register_chain_2(0, npool_max as u64, 0);

        let disk_hits_before = kwir_disk_cache_stats().hits;
        let stat_disk_hits_before = KWIR_COUNTERS.compile_disk_hits.load(Ordering::Relaxed);

        let comp_a2 = kwir2
            .compile_and_register_slot(20, &wire_a2)
            .expect("engine 2 ASLR-shifted PIE A2 must hit disk cache");
        let comp_b2 = kwir2
            .compile_and_register_slot(21, &wire_b2)
            .expect("engine 2 ASLR-shifted PIE B2 must hit disk cache");
        assert!(!comp_a2.cache_hit && comp_a2.disk_hit);
        assert!(!comp_b2.cache_hit && comp_b2.disk_hit);
        assert!(comp_a2.block.link_start < comp_a2.block.link_end);
        assert!(kwir_disk_cache_stats().hits >= disk_hits_before + 2);
        assert!(
            KWIR_COUNTERS.compile_disk_hits.load(Ordering::Relaxed)
                >= stat_disk_hits_before + 2
        );

        let f_a2 = kwir2
            .wrap_slot_func(
                &mut store,
                mem0.clone(),
                None,
                comp_a2.block,
                comp_a2.tail_entry,
                Arc::clone(&comp_a2.lease),
            )
            .typed::<(i64, i64, i64, i64), i64>(&store)
            .unwrap();

        // 1. Standalone execution of A2 (before xfer): `PcRel` and `SLOT_PC_OFF` both shifted
        //    by `+0x0000_0078_0000_0000`, while `K64` stayed bit-exact!
        write_u64_shared(&mem0, x_off, 200);
        write_u64_shared(&mem0, x_off + 8, 0);
        write_u64_shared(&mem0, x_off + 16, 0);
        write_u32_shared(cpu_off + cur_entry_off, 0);
        write_u32_shared(cpu_off + cur_slot_off, (20u32 << 16) | 0x8014);
        assert_eq!(
            f_a2.call(&mut store, (x_off as i64, cpu_off as i64, 0, 100))
                .unwrap(),
            (100 << 8) | 64
        );
        assert_eq!(
            read_u64_shared(&mem0, x_off + 8),
            (PC_BASE_1 + PCREL_DELTA) + ASLR_DELTA,
            "PcRel must rebase by +0x0000_0078_0000_0000"
        );
        assert_eq!(
            read_u64_shared(&mem0, x_off + 16),
            DATA_CONST,
            "K64 must remain bit-exact across ASLR rebase"
        );
        assert_eq!(
            read_u64_shared(&mem0, x_off + 256),
            (PC_BASE_1 + TARGET_B_DELTA) + ASLR_DELTA,
            "SLOT_PC_OFF must rebase by +0x0000_0078_0000_0000"
        );

        // 2. Chain A2 -> B2 via `xfer` (patches rebased static `TailLink`), then clear `xfer`
        //    and re-run to prove the static `TailLink` itself rebased to `PC_BASE_2 + TARGET_B_DELTA`!
        insert_xfer(PC_BASE_2 + TARGET_B_DELTA, 21, 2);
        write_u64_shared(&mem0, x_off, 200);
        write_u64_shared(&mem0, x_off + 8, 0);
        write_u64_shared(&mem0, x_off + 16, 0);
        write_u32_shared(cpu_off + cur_entry_off, 0);
        write_u32_shared(cpu_off + cur_slot_off, (20u32 << 16) | 0x8014);
        assert_eq!(
            f_a2.call(&mut store, (x_off as i64, cpu_off as i64, 0, 100))
                .unwrap(),
            (98 << 8) | 64
        );
        assert_eq!(read_u64_shared(&mem0, x_off), 200 + 0x55);
        assert_eq!(read_u64_shared(&mem0, x_off + 8), PC_BASE_2 + PCREL_DELTA);
        assert_eq!(read_u64_shared(&mem0, x_off + 16), DATA_CONST);
        assert_eq!(read_u64_shared(&mem0, x_off + 256), PC_BASE_2 + STOP_DELTA);

        clear_xfer(PC_BASE_2 + TARGET_B_DELTA);
        write_u64_shared(&mem0, x_off, 300);
        write_u64_shared(&mem0, x_off + 8, 0);
        write_u64_shared(&mem0, x_off + 16, 0);
        write_u32_shared(cpu_off + cur_entry_off, 0);
        write_u32_shared(cpu_off + cur_slot_off, (20u32 << 16) | 0x8014);
        assert_eq!(
            f_a2.call(&mut store, (x_off as i64, cpu_off as i64, 0, 100))
                .unwrap(),
            (98 << 8) | 64
        );
        assert_eq!(read_u64_shared(&mem0, x_off), 300 + 0x55);
        assert_eq!(read_u64_shared(&mem0, x_off + 8), PC_BASE_2 + PCREL_DELTA);
        assert_eq!(read_u64_shared(&mem0, x_off + 16), DATA_CONST);
        assert_eq!(
            read_u64_shared(&mem0, x_off + 256),
            (PC_BASE_1 + STOP_DELTA) + ASLR_DELTA
        );

        // 3. Compiling a `!ro_sealed` v2 region must bypass disk cache probes/writes.
        assert!(
            super::super::kwir_disk_cache::canonical_kwir_disk_key(&wire_non_ro).is_none(),
            "!ro_sealed v2 region must not produce a canonical disk key"
        );
        let comp_non_ro = kwir2
            .compile_and_register_slot(22, &wire_non_ro)
            .expect("compile !ro_sealed v2 region");
        flush_pending_async_kwbin_writes();
        assert!(!comp_non_ro.disk_hit);
        let isa_tag2 = lock_or_recover(&kwir2.compiler)
            .isa_abi_tag
            .clone()
            .expect("isa_abi_tag initialized");
        let raw_sha_non_ro = super::super::kwir_disk_cache::kwir_wire_sha256(&wire_non_ro);
        assert!(
            try_load_kwbin(&isa_tag2, &raw_sha_non_ro).is_none(),
            "!ro_sealed v2 region must not be persisted to disk cache"
        );
    }

    #[test]
    fn atomic_native_slot_packs_and_unpacks_has_side_exit_without_corrupting_meta() {
        let slot = AtomicNativeSlot::new();
        assert_eq!(slot.load().func, 0);

        let cases = [
            (0x1111_2222usize, 1u64, 0u16, false, false, false, false, false, false, 0u16, 0u32),
            (0x2222_3333usize, 2u64, 0xffffu16, true, true, true, true, true, true, 0xffffu16, 0xdead_beefu32),
            (0x3333_4444usize, 3u64, 0x1234u16, false, true, false, true, false, true, 0xabcdu16, 0x1234_5678u32),
            (0x4444_5555usize, 4u64, 0x5678u16, true, false, true, false, true, false, 0x4321u16, 0x8765_4321u32),
        ];

        for &(
            func,
            slot_gen,
            n_insn,
            is_region,
            has_side_exit,
            no_budget,
            has_mem,
            is_hw_mmu,
            ro_sealed,
            grow_scale,
            max_block_off,
        ) in &cases
        {
            let has_intra_loop = is_region && !has_side_exit;
            slot.store(
                func,
                slot_gen,
                n_insn,
                is_region,
                has_side_exit,
                no_budget,
                has_mem,
                is_hw_mmu,
                ro_sealed,
                has_intra_loop,
                grow_scale,
                max_block_off,
                false,
            );
            let m = slot.load();
            assert_eq!(m.func, func);
            assert_eq!(m.n_insn, n_insn);
            assert_eq!(m.is_region, is_region);
            assert_eq!(m.has_side_exit, has_side_exit);
            assert_eq!(m.no_budget, no_budget);
            assert_eq!(m.has_mem, has_mem);
            assert_eq!(m.is_hw_mmu, is_hw_mmu);
            assert_eq!(m.ro_sealed, ro_sealed);
            assert_eq!(m.has_intra_loop, has_intra_loop);
            assert_eq!(m.grow_scale, grow_scale);
            assert_eq!(m.max_block_off, max_block_off);

            // Flipping only `has_side_exit` must change ONLY bit 21 in the packed meta word.
            let p_orig = AtomicNativeSlot::pack_meta(
                n_insn,
                is_region,
                has_side_exit,
                no_budget,
                has_mem,
                is_hw_mmu,
                ro_sealed,
                has_intra_loop,
                grow_scale,
            );
            let p_flip = AtomicNativeSlot::pack_meta(
                n_insn,
                is_region,
                !has_side_exit,
                no_budget,
                has_mem,
                is_hw_mmu,
                ro_sealed,
                has_intra_loop,
                grow_scale,
            );
            assert_eq!(p_orig ^ p_flip, 1u64 << 21);

            // Flipping only `has_intra_loop` must change ONLY bit 22 in the packed meta word.
            let p_loop_flip = AtomicNativeSlot::pack_meta(
                n_insn,
                is_region,
                has_side_exit,
                no_budget,
                has_mem,
                is_hw_mmu,
                ro_sealed,
                !has_intra_loop,
                grow_scale,
            );
            assert_eq!(p_orig ^ p_loop_flip, 1u64 << 22);
        }

        slot.clear();
        assert_eq!(slot.load().func, 0);
        assert!(!slot.load().has_side_exit);
    }

    #[test]
    fn native_xfer_two_way_places_two_same_set_pcs_and_collides_only_on_third() {
        let _guard = KwirStatsTestGuard::new(true);

        let mut cfg = Config::new();
        cfg.shared_memory(true);
        let engine = Engine::new(&cfg).expect("wasmtime engine");
        let mem0 = SharedMemory::new(&engine, MemoryType::shared(4, 4).unwrap()).expect("mem0");
        let mut store = Store::new(&engine, ());
        let kwir = KwirEngine::new();

        let x_off = 0x1000usize;
        let cpu_off = 0x2000usize;
        let cur_entry_off = 0x10usize;
        let cur_off = 0x18usize;
        let cur_slot_off = 0x20usize;
        let grow_thresh_off = 0x24usize;
        let slot_ref_off = 0x40usize;
        let xfer_off = 0x1_0000usize;

        kwir.register_chain_1(
            (xfer_off as u64) | ((cur_slot_off as u64) << 32),
            (cur_entry_off as u64) | ((cur_off as u64) << 32),
            (slot_ref_off as u64) | ((grow_thresh_off as u64) << 32),
        );
        kwir.register_chain_2(0, 64, 0);

        let write_u32_shared = |off: usize, val: u32| {
            let ptr = mem0.data().as_ptr().cast::<u8>().cast_mut();
            unsafe {
                ptr::write_unaligned(ptr.add(off) as *mut u32, val.to_le());
            }
        };
        let insert_xfer = |pc: u64, tidx: u32| {
            let xs = (((pc >> 2) ^ (pc >> 13)) as usize) & 2047;
            let base = cpu_off + xfer_off + xs * 32;
            let pool_slot_word = 0x8000u64 | u64::from(tidx);
            let info = (u64::from(tidx) << 48) | (pool_slot_word << 32) | (2u64 << 25) | 1u64;
            let way0_pc = read_u64_shared(&mem0, base);
            if way0_pc == 0 || way0_pc == pc {
                write_u64_shared(&mem0, base, pc);
                write_u64_shared(&mem0, base + 8, info);
            } else {
                write_u64_shared(&mem0, base + 16, pc);
                write_u64_shared(&mem0, base + 24, info);
            }
        };
        let clear_xfer = |pc: u64| {
            let xs = (((pc >> 2) ^ (pc >> 13)) as usize) & 2047;
            let base = cpu_off + xfer_off + xs * 32;
            if read_u64_shared(&mem0, base) == pc {
                write_u64_shared(&mem0, base, 0);
                write_u64_shared(&mem0, base + 8, 0);
            }
            if read_u64_shared(&mem0, base + 16) == pc {
                write_u64_shared(&mem0, base + 16, 0);
                write_u64_shared(&mem0, base + 24, 0);
            }
        };

        let make_single = |start_pc: u64, delta: u64, stop_pc: u64| {
            let imms = [delta, stop_pc];
            let insts = [
                wi(IrOp::GetX, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
                wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
                wi(IrOp::Add64, IrTy::I64, 0, 0, 1, NO_VAL, 0),
                wi(IrOp::SetX, IrTy::Void, 0, 2, NO_VAL, NO_VAL, 0),
                wi(IrOp::TermGoto, IrTy::Void, 0, NO_VAL, NO_VAL, NO_VAL, 1),
            ];
            encode_kwir_v2(FLAG_RO_SEALED, &[(&imms, &insts, start_pc, 0x10, 2)])
        };

        let rd_insts = [
            wi(IrOp::GetX, IrTy::I64, 2, NO_VAL, NO_VAL, NO_VAL, 0),
            wi(IrOp::TermIndirect, IrTy::Void, 0, 0, NO_VAL, NO_VAL, 0),
        ];
        let rd_wire = encode_kwir_v2(FLAG_RO_SEALED, &[(&[], &rd_insts, 0x7d00_0000, 0x04, 1)]);

        let pc_t0 = 0x7d00_1000u64;
        let pc_t1 = 0x7d00_2000u64;
        let pc_a = 0x7d00_3000u64;
        let set_a = native_xfer_set_idx(pc_a);
        let base_a = set_a * NATIVE_XFER_WAYS;
        let same_set = (0u64..131_072)
            .map(|k| 0x7d01_0000u64 + k * 4)
            .filter(|&pc| native_xfer_set_idx(pc) == set_a);
        let mut pcs = Vec::with_capacity(NATIVE_XFER_WAYS + 1);
        pcs.push(pc_a);
        pcs.extend(same_set.take(NATIVE_XFER_WAYS));
        assert_eq!(pcs.len(), NATIVE_XFER_WAYS + 1);

        let comp_d = kwir.compile_and_register_slot(20, &rd_wire).unwrap();
        let _c21 = kwir.compile_and_register_slot(21, &make_single(pc_t0, 1, 0x7d00_9001)).unwrap();
        let _c22 = kwir.compile_and_register_slot(22, &make_single(pc_t1, 2, 0x7d00_9002)).unwrap();
        let mut compiled_targets = Vec::with_capacity(NATIVE_XFER_WAYS + 1);
        for (i, &pc) in pcs.iter().enumerate() {
            assert_eq!(native_xfer_set_idx(pc), set_a);
            let slot = 23 + i as u32;
            let delta = (i as u64 + 1) * 10;
            let stop_pc = 0x7d00_9003 + i as u64;
            let comp = kwir
                .compile_and_register_slot(slot, &make_single(pc, delta, stop_pc))
                .unwrap();
            compiled_targets.push(comp);
            insert_xfer(pc, slot);
        }

        insert_xfer(pc_t0, 21);
        insert_xfer(pc_t1, 22);

        let f_d = kwir
            .wrap_slot_func(
                &mut store,
                mem0.clone(),
                None,
                comp_d.block,
                comp_d.tail_entry,
                Arc::clone(&comp_d.lease),
            )
            .typed::<(i64, i64, i64, i64), i64>(&store)
            .unwrap();

        let mut call_d = |target_pc: u64, init_x0: u64| -> i64 {
            write_u64_shared(&mem0, x_off, init_x0);
            write_u64_shared(&mem0, x_off + 16, target_pc);
            write_u32_shared(cpu_off + cur_entry_off, 0);
            write_u32_shared(cpu_off + cur_slot_off, (20u32 << 16) | 0x8014);
            f_d.call(&mut store, (x_off as i64, cpu_off as i64, 0, 100))
                .unwrap()
        };

        let read_nx = |idx: usize| -> TailLink {
            unsafe { ptr::read(kwir.native_xfer_ptr().add(idx)) }
        };

        // Fill 2-way inline PIC with T0 and T1.
        assert_eq!(call_d(pc_t0, 0), (98 << 8) | 64);
        assert_eq!(call_d(pc_t1, 0), (98 << 8) | 64);

        // First `NATIVE_XFER_WAYS` distinct same-set megamorphic targets fill ways
        // `0..NATIVE_XFER_WAYS` cleanly with ZERO collisions!
        for (w, &pc) in pcs.iter().take(NATIVE_XFER_WAYS).enumerate() {
            let expected_x0 = 5 + (w as u64 + 1) * 10;
            assert_eq!(call_d(pc, 5), (98 << 8) | 64);
            assert_eq!(read_u64_shared(&mem0, x_off), expected_x0);
            for (j, (&j_pc, j_comp)) in pcs
                .iter()
                .zip(compiled_targets.iter())
                .take(w + 1)
                .enumerate()
            {
                assert_eq!(read_nx(base_a + j).target_pc, j_pc);
                assert_eq!(read_nx(base_a + j).target_fn, j_comp.block.func as usize);
            }
            for j in (w + 1)..NATIVE_XFER_WAYS {
                assert_eq!(read_nx(base_a + j).target_fn, 0);
            }
            assert_eq!(
                KWIR_COUNTERS.native_xfer_collision_skip.load(Ordering::Relaxed),
                0
            );
        }

        // All `NATIVE_XFER_WAYS` ways execute 100% natively without host `xfer`!
        for &pc in pcs.iter().take(NATIVE_XFER_WAYS) {
            clear_xfer(pc);
        }
        for (w, &pc) in pcs.iter().take(NATIVE_XFER_WAYS).enumerate() {
            let expected_x0 = 7 + (w as u64 + 1) * 10;
            assert_eq!(call_d(pc, 7), (98 << 8) | 64);
            assert_eq!(read_u64_shared(&mem0, x_off), expected_x0);
        }
        assert_eq!(
            KWIR_COUNTERS.native_xfer_collision_skip.load(Ordering::Relaxed),
            0
        );

        // `(NATIVE_XFER_WAYS + 1)`-th same-set target -> collides (fill-once preserves all ways)!
        let pc_overflow = pcs[NATIVE_XFER_WAYS];
        let expected_overflow_x0 = 5 + (NATIVE_XFER_WAYS as u64 + 1) * 10;
        assert_eq!(call_d(pc_overflow, 5), (98 << 8) | 64);
        assert_eq!(read_u64_shared(&mem0, x_off), expected_overflow_x0);
        for (w, (&w_pc, w_comp)) in pcs
            .iter()
            .zip(compiled_targets.iter())
            .take(NATIVE_XFER_WAYS)
            .enumerate()
        {
            assert_eq!(read_nx(base_a + w).target_pc, w_pc);
            assert_eq!(read_nx(base_a + w).target_fn, w_comp.block.func as usize);
        }
        assert_eq!(
            KWIR_COUNTERS.native_xfer_collision_skip.load(Ordering::Relaxed),
            1
        );
        let maps = lock_or_recover(kwir_stats_maps());
        assert_eq!(
            maps.taillink_miss_targets
                .get(&(pc_overflow, "native_xfer_collision")),
            Some(&1)
        );
    }

    #[test]
    fn v1_taillink_eligibility_accepts_closed_ro_sealed_no_side_exit_and_rejects_side_exit_or_open()
    {
        let _guard = KwirStatsTestGuard::new(true);

        let mut cfg = Config::new();
        cfg.shared_memory(true);
        let engine = Engine::new(&cfg).expect("wasmtime engine");
        let mem0 = SharedMemory::new(&engine, MemoryType::shared(4, 4).unwrap()).expect("mem0");
        let mut store = Store::new(&engine, ());
        let kwir = KwirEngine::new();

        let x_off = 0x1000usize;
        let cpu_off = 0x2000usize;
        let cur_entry_off = 0x10usize;
        let cur_off = 0x18usize;
        let cur_slot_off = 0x20usize;
        let grow_thresh_off = 0x24usize;
        let slot_ref_off = 0x40usize;
        let xfer_off = 0x1_0000usize;
        let block_hits_off = 0x08usize;

        kwir.register_chain_1(
            (xfer_off as u64) | ((cur_slot_off as u64) << 32),
            (cur_entry_off as u64) | ((cur_off as u64) << 32),
            (slot_ref_off as u64) | ((grow_thresh_off as u64) << 32),
        );
        kwir.register_chain_2((block_hits_off as u64) << 32, 64, 0);

        let write_u32_shared = |off: usize, val: u32| {
            let ptr = mem0.data().as_ptr().cast::<u8>().cast_mut();
            unsafe {
                ptr::write_unaligned(ptr.add(off) as *mut u32, val.to_le());
            }
        };
        let read_u32_shared = |off: usize| -> u32 {
            let ptr = mem0.data().as_ptr().cast::<u8>();
            unsafe { u32::from_le(ptr::read_unaligned(ptr.add(off) as *const u32)) }
        };
        let insert_xfer = |pc: u64,
                           tidx: u32,
                           pool_slot_word: u64,
                           entry_m: u32,
                           boff_div8: u64,
                           target_ninsn: u32| {
            let xs = (((pc >> 2) ^ (pc >> 13)) as usize) & 2047;
            let base = cpu_off + xfer_off + xs * 32;
            let info = (u64::from(tidx) << 48)
                | (pool_slot_word << 32)
                | (u64::from(target_ninsn) << 25)
                | (u64::from(entry_m) << 20)
                | boff_div8;
            let way0_pc = read_u64_shared(&mem0, base);
            if way0_pc == 0 || way0_pc == pc {
                write_u64_shared(&mem0, base, pc);
                write_u64_shared(&mem0, base + 8, info);
            } else {
                write_u64_shared(&mem0, base + 16, pc);
                write_u64_shared(&mem0, base + 24, info);
            }
        };
        let clear_xfer = |pc: u64| {
            let xs = (((pc >> 2) ^ (pc >> 13)) as usize) & 2047;
            let base = cpu_off + xfer_off + xs * 32;
            if read_u64_shared(&mem0, base) == pc {
                write_u64_shared(&mem0, base, 0);
                write_u64_shared(&mem0, base + 8, 0);
            }
            if read_u64_shared(&mem0, base + 16) == pc {
                write_u64_shared(&mem0, base + 16, 0);
                write_u64_shared(&mem0, base + 24, 0);
            }
        };

        let make_caller_v2 = |start_pc: u64, target_pc: u64| {
            let imms = [target_pc];
            let insts = [wi(IrOp::TermGoto, IrTy::Void, 0, NO_VAL, NO_VAL, NO_VAL, 0)];
            encode_kwir_v2(FLAG_RO_SEALED, &[(&imms, &insts, start_pc, 0x04, 1)])
        };

        let pc_v1_ok = 0x7e00_1000u64;
        let pc_v1_se = 0x7e00_2000u64;
        let pc_v1_open = 0x7e00_3000u64;
        let pc_v1_ph = 0x7e00_4000u64;
        let pc_v1_has_se = 0x7e00_5000u64;
        let pc_v1_non_ro = 0x7e00_6000u64;
        let pc_v1_bad_em = 0x7e00_7000u64;
        let pc_open_next = 0x7e00_9004u64;

        // 1. Closed `ro_sealed` `!has_side_exit` v1 target (`X0 += 42; goto 0x7e00_9001`).
        let ok_imms = [42u64, 0x7e00_9001u64];
        let ok_insts = [
            wi(IrOp::GetX, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
            wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
            wi(IrOp::Add64, IrTy::I64, 0, 0, 1, NO_VAL, 0),
            wi(IrOp::SetX, IrTy::Void, 0, 2, NO_VAL, NO_VAL, 0),
            wi(IrOp::TermGoto, IrTy::Void, 0, NO_VAL, NO_VAL, NO_VAL, 1),
        ];
        let wire_v1_ok = encode_kwir_v1_exact(&ok_insts, &ok_imms, pc_v1_ok, 0, 0, 0, 2, FLAG_RO_SEALED);

        // 2. Closed `ro_sealed` self-refunded `IrOp::SideExit` v1 target (`has_side_exit == false`).
        let se_imms = [0u64, 0x7e00_9002u64];
        let se_insts = [
            wi(IrOp::GetX, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
            wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
            wi(IrOp::Cmp64, IrTy::I32, 0, 0, 1, NO_VAL, 0), // Eq
            wi(IrOp::SideExit, IrTy::Void, 1, 2, NO_VAL, NO_VAL, 1),
        ];
        let wire_v1_se = encode_kwir_v1_exact(&se_insts, &se_imms, pc_v1_se, 0, 0, 0, 3, FLAG_RO_SEALED);

        // 3. Open `ro_sealed` `!has_side_exit` v1 target (`slot_word` bit 15 == 0 -> NOW ACCEPTED!).
        let open_imms = [7u64, pc_open_next];
        let wire_v1_open = encode_kwir_v1_exact(&ok_insts, &open_imms, pc_v1_open, 0, 0, 0, 2, FLAG_RO_SEALED);

        // 4. Closed `ro_sealed` `!has_side_exit` v1 target with `FLAG_PARTIAL_HANDBACK` (op 3).
        let ph_insts = [
            wi(IrOp::GetX, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
            wi(IrOp::SetX, IrTy::Void, 1, 0, NO_VAL, NO_VAL, 0),
        ];
        let wire_v1_ph = encode_kwir_v1_exact(
            &ph_insts,
            &[],
            pc_v1_ph,
            0,
            3,
            0,
            4,
            FLAG_RO_SEALED | FLAG_PARTIAL_HANDBACK,
        );

        // 5. Rejected v1 targets: `has_side_exit == true`, `!ro_sealed`, and `entry_m != 0`.
        let has_se_imms = [42u64, 0x7e00_9005u64];
        let wire_v1_has_se = encode_kwir_v1_exact(&ok_insts, &has_se_imms, pc_v1_has_se, 0, 0, 0, 2, FLAG_RO_SEALED);
        let non_ro_imms = [42u64, 0x7e00_9006u64];
        let wire_v1_non_ro = encode_kwir_v1_exact(&ok_insts, &non_ro_imms, pc_v1_non_ro, 0, 0, 0, 2, 0);
        let bad_em_imms = [42u64, 0x7e00_9007u64];
        let wire_v1_bad_em = encode_kwir_v1_exact(&ok_insts, &bad_em_imms, pc_v1_bad_em, 0, 0, 0, 2, FLAG_RO_SEALED);
        let open_next_imms = [100u64, 0x7e00_9998u64];
        let wire_open_next = encode_kwir_v2(
            FLAG_RO_SEALED,
            &[(&open_next_imms, &ok_insts, pc_open_next, 0x10, 2)],
        );

        let c_caller_ok = kwir.compile_and_register_slot(30, &make_caller_v2(0x7e00_0000, pc_v1_ok)).unwrap();
        let c_caller_se = kwir.compile_and_register_slot(31, &make_caller_v2(0x7e00_0010, pc_v1_se)).unwrap();
        let c_caller_open = kwir.compile_and_register_slot(32, &make_caller_v2(0x7e00_0020, pc_v1_open)).unwrap();
        let c_caller_ph = kwir.compile_and_register_slot(33, &make_caller_v2(0x7e00_0030, pc_v1_ph)).unwrap();
        let c_caller_has_se = kwir.compile_and_register_slot(42, &make_caller_v2(0x7e00_0040, pc_v1_has_se)).unwrap();
        let c_caller_non_ro = kwir.compile_and_register_slot(43, &make_caller_v2(0x7e00_0050, pc_v1_non_ro)).unwrap();
        let c_caller_bad_em = kwir.compile_and_register_slot(44, &make_caller_v2(0x7e00_0060, pc_v1_bad_em)).unwrap();

        let c_v1_ok = kwir.compile_and_register_slot(34, &wire_v1_ok).unwrap();
        let c_v1_se = kwir.compile_and_register_slot(35, &wire_v1_se).unwrap();
        let c_v1_open = kwir.compile_and_register_slot(36, &wire_v1_open).unwrap();
        let c_v1_ph = kwir.compile_and_register_slot(37, &wire_v1_ph).unwrap();
        let c_v1_has_se = kwir.compile_and_register_slot(38, &wire_v1_has_se).unwrap();
        let c_v1_non_ro = kwir.compile_and_register_slot(39, &wire_v1_non_ro).unwrap();
        let c_v1_bad_em = kwir.compile_and_register_slot(40, &wire_v1_bad_em).unwrap();
        let _c_open_next = kwir.compile_and_register_slot(41, &wire_open_next).unwrap();

        // Mark slot 38 with `has_side_exit = true` to verify the `has_side_exit` rejection gate.
        {
            let cell = &kwir.slots.get().unwrap()[38];
            let m = cell.load();
            cell.store(
                m.func,
                c_v1_has_se.lease.slot_gen,
                m.n_insn,
                m.is_region,
                true,
                m.no_budget,
                m.has_mem,
                m.is_hw_mmu,
                m.ro_sealed,
                m.has_intra_loop,
                m.grow_scale,
                m.max_block_off,
                false,
            );
            assert!(cell.load().has_side_exit);
        }

        assert!(!c_v1_ok.block.is_region && c_v1_ok.block.ro_sealed && !c_v1_ok.block.has_side_exit);
        // Wave-2 `kwemu-clif` self-refunds `v1` `IrOp::SideExit` (never emits legacy `128 + k`),
        // so `has_side_exit` is `false` and `ro_sealed` `v1` blocks with `SideExit` are
        // eligible as `TailLink` targets!
        assert!(!c_v1_se.block.is_region && c_v1_se.block.ro_sealed && !c_v1_se.block.has_side_exit);
        assert!(!c_v1_open.block.is_region && c_v1_open.block.ro_sealed && !c_v1_open.block.has_side_exit);
        assert!(!c_v1_ph.block.is_region && c_v1_ph.block.ro_sealed && !c_v1_ph.block.has_side_exit);
        assert!(!c_v1_non_ro.block.is_region && !c_v1_non_ro.block.ro_sealed);
        assert!(!c_v1_bad_em.block.is_region && c_v1_bad_em.block.ro_sealed && !c_v1_bad_em.block.has_side_exit);

        insert_xfer(pc_v1_ok, 34, 0x8022, 0, 1, 2);     // CLOSED v1 TermGoto -> ELIGIBLE!
        insert_xfer(pc_v1_se, 35, 0x8023, 0, 1, 3);     // CLOSED v1 self-refunded SideExit -> ELIGIBLE!
        insert_xfer(pc_v1_open, 36, 0x0024, 0, 1, 2);   // OPEN   v1 !has_side_exit -> ELIGIBLE!
        insert_xfer(pc_v1_ph, 37, 0x8025, 0, 1, 4);     // CLOSED v1 partial_handback -> ELIGIBLE!
        insert_xfer(pc_v1_has_se, 38, 0x8026, 0, 1, 2); // has_side_exit == true -> REJECTED!
        insert_xfer(pc_v1_non_ro, 39, 0x8027, 0, 1, 2); // !ro_sealed v1 -> REJECTED!
        insert_xfer(pc_v1_bad_em, 40, 0x8028, 1, 1, 2); // entry_m == 1 != 0 -> REJECTED!

        let wrap = |store: &mut Store<()>, comp: &KwirCompiledResult| {
            kwir.wrap_slot_func(
                &mut *store,
                mem0.clone(),
                None,
                comp.block,
                comp.tail_entry,
                Arc::clone(&comp.lease),
            )
            .typed::<(i64, i64, i64, i64), i64>(&*store)
            .unwrap()
        };
        let f_ok = wrap(&mut store, &c_caller_ok);
        let f_se = wrap(&mut store, &c_caller_se);
        // Give `c_caller_open` `grow_scale = 2` on its entry lease so Case 3 also proves
        // exiting a tail-called open `v1` (`slots[36].grow_scale == 1`) reads `slots[36]`
        // instead of reusing the caller's stale `cur_grow_scale == 2`.
        let open_caller_lease = {
            let mut st = lock_or_recover(&kwir.compiler);
            st.retain_native_block(
                c_caller_open.block.func as usize,
                c_caller_open.block.code_len,
            );
            Arc::new(KwirBlockLease {
                engine: Arc::clone(&kwir),
                func: c_caller_open.lease.func,
                slot: c_caller_open.lease.slot,
                slot_gen: c_caller_open.lease.slot_gen,
                grow_scale: 2,
            })
        };
        let f_open = kwir
            .wrap_slot_func(
                &mut store,
                mem0.clone(),
                None,
                c_caller_open.block,
                c_caller_open.tail_entry,
                open_caller_lease,
            )
            .typed::<(i64, i64, i64, i64), i64>(&store)
            .unwrap();
        let f_ph = wrap(&mut store, &c_caller_ph);
        let f_has_se = wrap(&mut store, &c_caller_has_se);
        let f_non_ro = wrap(&mut store, &c_caller_non_ro);
        let f_bad_em = wrap(&mut store, &c_caller_bad_em);

        // Case 1: Closed `ro_sealed` `!has_side_exit` v1 target IS patched into TailLink + known_targets!
        write_u64_shared(&mem0, x_off, 100);
        write_u32_shared(cpu_off + cur_entry_off, 0);
        write_u32_shared(cpu_off + cur_slot_off, (30u32 << 16) | 0x801e);
        assert_eq!(f_ok.call(&mut store, (x_off as i64, cpu_off as i64, 0, 100)).unwrap(), (98 << 8) | 64);
        assert_eq!(read_u64_shared(&mem0, x_off), 142);
        assert_eq!(read_u64_shared(&mem0, x_off + 256), 0x7e00_9001);
        assert!(KWIR_COUNTERS.taillink_patched.load(Ordering::Relaxed) >= 1);
        assert_eq!(kwir.known_target_fn(pc_v1_ok), Some(c_v1_ok.block.func as usize));

        // Clear guest `xfer` and re-run: MUST execute 100% natively via patched TailLink,
        // updating `*cur_slot_ptr` to v1's slot_word and `*cur_ptr` to `-1`!
        clear_xfer(pc_v1_ok);
        write_u64_shared(&mem0, x_off, 200);
        write_u64_shared(&mem0, cpu_off + cur_off, 0x1234);
        write_u32_shared(cpu_off + cur_entry_off, 0);
        write_u32_shared(cpu_off + cur_slot_off, (30u32 << 16) | 0x801e);
        assert_eq!(f_ok.call(&mut store, (x_off as i64, cpu_off as i64, 0, 100)).unwrap(), (98 << 8) | 64);
        assert_eq!(read_u64_shared(&mem0, x_off), 242);
        assert_eq!(read_u64_shared(&mem0, x_off + 256), 0x7e00_9001);
        assert_eq!(read_u64_shared(&mem0, cpu_off + cur_off) as i64, -1);
        assert_eq!(read_u32_shared(cpu_off + cur_slot_off), (34u32 << 16) | 0x8022);

        // Case 2: Closed `ro_sealed` `v1` target with self-refunded `IrOp::SideExit` IS
        // eligible and patched into TailLink + known_targets (refunds `3 - 2 = 1` -> `jl = 98`,
        // sets `PC = 0x7e00_9002`, and returns code 64 via `v1_tail_links` or 65 if disabled)!
        let v1_skips_before = KWIR_COUNTERS.target_is_v1_skip.load(Ordering::Relaxed);
        write_u64_shared(&mem0, x_off, 0); // triggers self-refunded SideExit
        write_u32_shared(cpu_off + cur_entry_off, 0);
        write_u32_shared(cpu_off + cur_slot_off, (31u32 << 16) | 0x801f);
        let expected_se_code = if v1_tail_links_enabled() { 64 } else { 65 };
        assert_eq!(
            f_se.call(&mut store, (x_off as i64, cpu_off as i64, 0, 100))
                .unwrap(),
            (98 << 8) | expected_se_code
        );
        assert_eq!(read_u64_shared(&mem0, x_off + 256), 0x7e00_9002);
        assert_eq!(KWIR_COUNTERS.taillink_patched.load(Ordering::Relaxed), 2);
        assert_eq!(KWIR_COUNTERS.target_is_v1_skip.load(Ordering::Relaxed), v1_skips_before);
        assert_eq!(kwir.known_target_fn(pc_v1_se), Some(c_v1_se.block.func as usize));

        // Clear `xfer`: since TailLink WAS patched, caller executes `v1_se` 100% natively!
        clear_xfer(pc_v1_se);
        write_u64_shared(&mem0, x_off, 0);
        write_u64_shared(&mem0, cpu_off + cur_off, 0x1234);
        write_u32_shared(cpu_off + cur_entry_off, 0);
        write_u32_shared(cpu_off + cur_slot_off, (31u32 << 16) | 0x801f);
        assert_eq!(
            f_se.call(&mut store, (x_off as i64, cpu_off as i64, 0, 100))
                .unwrap(),
            (98 << 8) | expected_se_code
        );
        assert_eq!(read_u64_shared(&mem0, x_off + 256), 0x7e00_9002);
        assert_eq!(read_u32_shared(cpu_off + cur_slot_off), (35u32 << 16) | 0x8023);

        // Case 3: Open `ro_sealed` `!has_side_exit` v1 target (`(slot_word & 0x8000) == 0`) IS
        // NOW accepted into TailLink + known_targets, executes 100% natively with `*cur_slot_ptr`
        // preserving bit 15 == 0, uses `slots[36].grow_scale` (`2`, NOT caller's `1`) on open
        // exit growth accounting, and unlinks cleanly when `free_slot(36)` runs!
        let v1_skips_before_open = KWIR_COUNTERS.target_is_v1_skip.load(Ordering::Relaxed);
        write_u64_shared(&mem0, x_off, 10);
        write_u32_shared(cpu_off + cur_entry_off, 0);
        write_u32_shared(cpu_off + cur_slot_off, (32u32 << 16) | 0x8020);
        assert_eq!(f_open.call(&mut store, (x_off as i64, cpu_off as i64, 0, 100)).unwrap(), (98 << 8) | 64);
        assert_eq!(read_u64_shared(&mem0, x_off), 17);
        assert_eq!(read_u64_shared(&mem0, x_off + 256), pc_open_next);
        assert_eq!(KWIR_COUNTERS.taillink_patched.load(Ordering::Relaxed), 3);
        assert_eq!(KWIR_COUNTERS.target_is_v1_skip.load(Ordering::Relaxed), v1_skips_before_open);
        assert_eq!(kwir.known_target_fn(pc_v1_open), Some(c_v1_open.block.func as usize));

        // Clear `xfer`: caller executes open `v1` 100% natively via patched TailLink, writing
        // `-1` to `*cur_ptr` and `(36 << 16) | 0x0024` (open!) to `*cur_slot_ptr`!
        clear_xfer(pc_v1_open);
        write_u64_shared(&mem0, x_off, 20);
        write_u64_shared(&mem0, cpu_off + cur_off, 0x1234);
        write_u32_shared(cpu_off + cur_entry_off, 0);
        write_u32_shared(cpu_off + cur_slot_off, (32u32 << 16) | 0x8020);
        assert_eq!(f_open.call(&mut store, (x_off as i64, cpu_off as i64, 0, 100)).unwrap(), (98 << 8) | 64);
        assert_eq!(read_u64_shared(&mem0, x_off), 27);
        assert_eq!(read_u64_shared(&mem0, x_off + 256), pc_open_next);
        assert_eq!(read_u64_shared(&mem0, cpu_off + cur_off) as i64, -1);
        assert_eq!(read_u32_shared(cpu_off + cur_slot_off), (36u32 << 16) | 0x0024);

        // Verify open `v1` exit-growth accounting loads `slots[36].grow_scale` (`1`) instead of
        // caller `slot 32`'s stale `cur_grow_scale` (`2`): with `gth = 10`, `need = 10 * 1 = 10`
        // (stale `cur_grow_scale = 2` would give `need = 20`).
        // - `hits = 8 -> 9 < 10`: chains cleanly into `slot 41` (+100) without patching open `v1`'s TailLink.
        // - `hits = 9 -> 10 >= 10`: triggers `grow_break` at `pc_open_next` (`X0 == 17`).
        assert_eq!(kwir.slots.get().unwrap()[36].load().grow_scale, 1);
        insert_xfer(pc_open_next, 41, 0x8029, 0, 0x20, 2);
        write_u32_shared(cpu_off + grow_thresh_off, 10);
        write_u32_shared(cpu_off + (0x20 * 8) + block_hits_off, 8);
        write_u64_shared(&mem0, x_off, 10);
        write_u32_shared(cpu_off + cur_entry_off, 0);
        write_u32_shared(cpu_off + cur_slot_off, (32u32 << 16) | 0x8020);
        assert_eq!(f_open.call(&mut store, (x_off as i64, cpu_off as i64, 0, 100)).unwrap(), (96 << 8) | 64);
        assert_eq!(read_u64_shared(&mem0, x_off), 117);
        assert_eq!(read_u64_shared(&mem0, x_off + 256), 0x7e00_9998);
        assert_eq!(KWIR_COUNTERS.taillink_patched.load(Ordering::Relaxed), 3);

        write_u32_shared(cpu_off + (0x20 * 8) + block_hits_off, 9);
        write_u64_shared(&mem0, x_off, 10);
        write_u32_shared(cpu_off + cur_entry_off, 0);
        write_u32_shared(cpu_off + cur_slot_off, (32u32 << 16) | 0x8020);
        assert_eq!(f_open.call(&mut store, (x_off as i64, cpu_off as i64, 0, 100)).unwrap(), (98 << 8) | 64);
        assert_eq!(read_u64_shared(&mem0, x_off), 17);
        assert_eq!(read_u64_shared(&mem0, x_off + 256), pc_open_next);

        // Simulate open `v1` growing into a `v2` region and freeing its old slot: `unlink_slot_locked`
        // MUST clear the incoming TailLink and remove `pc_v1_open` from `known_targets`!
        kwir.free_slot(36);
        assert_eq!(kwir.known_target_fn(pc_v1_open), None);
        write_u32_shared(cpu_off + cur_entry_off, 0);
        write_u32_shared(cpu_off + cur_slot_off, (32u32 << 16) | 0x8020);
        assert_eq!(f_open.call(&mut store, (x_off as i64, cpu_off as i64, 0, 100)).unwrap(), (100 << 8) | 64);
        assert_eq!(read_u64_shared(&mem0, x_off + 256), pc_v1_open);

        // Case 4: Closed `ro_sealed` `!has_side_exit` v1 target with `partial_handback` (code 3)
        // tail-called from `v2` exits cleanly with code 3, `*cur_ptr == -1`, and `*cur_slot_ptr == v1_ph`!
        write_u64_shared(&mem0, x_off, 0x5555);
        write_u64_shared(&mem0, x_off + 8, 0);
        write_u32_shared(cpu_off + cur_entry_off, 0);
        write_u32_shared(cpu_off + cur_slot_off, (33u32 << 16) | 0x8021);
        assert_eq!(f_ph.call(&mut store, (x_off as i64, cpu_off as i64, 0, 100)).unwrap(), (96 << 8) | 3);
        assert_eq!(read_u64_shared(&mem0, x_off + 8), 0x5555);
        assert_eq!(KWIR_COUNTERS.taillink_patched.load(Ordering::Relaxed), 4);

        clear_xfer(pc_v1_ph);
        write_u64_shared(&mem0, x_off, 0x7777);
        write_u64_shared(&mem0, x_off + 8, 0);
        write_u64_shared(&mem0, cpu_off + cur_off, 0x1234);
        write_u32_shared(cpu_off + cur_entry_off, 0);
        write_u32_shared(cpu_off + cur_slot_off, (33u32 << 16) | 0x8021);
        assert_eq!(f_ph.call(&mut store, (x_off as i64, cpu_off as i64, 0, 100)).unwrap(), (96 << 8) | 3);
        assert_eq!(read_u64_shared(&mem0, x_off + 8), 0x7777);
        assert_eq!(read_u64_shared(&mem0, cpu_off + cur_off) as i64, -1);
        assert_eq!(read_u32_shared(cpu_off + cur_slot_off), (37u32 << 16) | 0x8025);

        // Case 5a: `ro_sealed` v1 target with `has_side_exit == true` MUST be rejected!
        let v1_skips_before_se = KWIR_COUNTERS.target_is_v1_skip.load(Ordering::Relaxed);
        write_u64_shared(&mem0, x_off, 10);
        write_u32_shared(cpu_off + cur_entry_off, 0);
        write_u32_shared(cpu_off + cur_slot_off, (42u32 << 16) | 0x802a);
        assert_eq!(f_has_se.call(&mut store, (x_off as i64, cpu_off as i64, 0, 100)).unwrap(), (98 << 8) | 64);
        assert_eq!(read_u64_shared(&mem0, x_off), 52);
        assert_eq!(KWIR_COUNTERS.taillink_patched.load(Ordering::Relaxed), 4);
        assert_eq!(KWIR_COUNTERS.target_is_v1_skip.load(Ordering::Relaxed), v1_skips_before_se + 1);
        assert_eq!(kwir.known_target_fn(pc_v1_has_se), None);
        clear_xfer(pc_v1_has_se);
        write_u32_shared(cpu_off + cur_entry_off, 0);
        write_u32_shared(cpu_off + cur_slot_off, (42u32 << 16) | 0x802a);
        assert_eq!(f_has_se.call(&mut store, (x_off as i64, cpu_off as i64, 0, 100)).unwrap(), (100 << 8) | 64);
        assert_eq!(read_u64_shared(&mem0, x_off + 256), pc_v1_has_se);

        // Case 5b: `!ro_sealed` v1 target MUST be rejected!
        let non_ro_skips_before = KWIR_COUNTERS.target_not_ro_sealed_skip.load(Ordering::Relaxed);
        write_u64_shared(&mem0, x_off, 10);
        write_u32_shared(cpu_off + cur_entry_off, 0);
        write_u32_shared(cpu_off + cur_slot_off, (43u32 << 16) | 0x802b);
        assert_eq!(f_non_ro.call(&mut store, (x_off as i64, cpu_off as i64, 0, 100)).unwrap(), (98 << 8) | 64);
        assert_eq!(read_u64_shared(&mem0, x_off), 52);
        assert_eq!(KWIR_COUNTERS.taillink_patched.load(Ordering::Relaxed), 4);
        assert_eq!(
            KWIR_COUNTERS.target_not_ro_sealed_skip.load(Ordering::Relaxed),
            non_ro_skips_before + 1
        );
        assert_eq!(kwir.known_target_fn(pc_v1_non_ro), None);
        clear_xfer(pc_v1_non_ro);
        write_u32_shared(cpu_off + cur_entry_off, 0);
        write_u32_shared(cpu_off + cur_slot_off, (43u32 << 16) | 0x802b);
        assert_eq!(f_non_ro.call(&mut store, (x_off as i64, cpu_off as i64, 0, 100)).unwrap(), (100 << 8) | 64);
        assert_eq!(read_u64_shared(&mem0, x_off + 256), pc_v1_non_ro);

        // Case 5c: `ro_sealed` `!has_side_exit` v1 target with `entry_m != 0` MUST be rejected!
        let v1_skips_before_em = KWIR_COUNTERS.target_is_v1_skip.load(Ordering::Relaxed);
        write_u64_shared(&mem0, x_off, 10);
        write_u32_shared(cpu_off + cur_entry_off, 0);
        write_u32_shared(cpu_off + cur_slot_off, (44u32 << 16) | 0x802c);
        assert_eq!(f_bad_em.call(&mut store, (x_off as i64, cpu_off as i64, 0, 100)).unwrap(), (98 << 8) | 64);
        assert_eq!(read_u64_shared(&mem0, x_off), 52);
        assert_eq!(KWIR_COUNTERS.taillink_patched.load(Ordering::Relaxed), 4);
        assert_eq!(KWIR_COUNTERS.target_is_v1_skip.load(Ordering::Relaxed), v1_skips_before_em + 1);
        assert_eq!(kwir.known_target_fn(pc_v1_bad_em), None);
        clear_xfer(pc_v1_bad_em);
        write_u32_shared(cpu_off + cur_entry_off, 0);
        write_u32_shared(cpu_off + cur_slot_off, (44u32 << 16) | 0x802c);
        assert_eq!(f_bad_em.call(&mut store, (x_off as i64, cpu_off as i64, 0, 100)).unwrap(), (100 << 8) | 64);
        assert_eq!(read_u64_shared(&mem0, x_off + 256), pc_v1_bad_em);
    }

    #[test]
    fn kwir_non_ro_sealed_v2_taillink_native_execution_and_smc_stale_bail() {
        let _guard = KwirStatsTestGuard::new(true);

        let mut cfg = Config::new();
        cfg.shared_memory(true);
        let engine = Engine::new(&cfg).expect("wasmtime engine");
        let mem0 = SharedMemory::new(&engine, MemoryType::shared(4, 4).unwrap()).expect("mem0");
        let mut store = Store::new(&engine, ());
        let kwir = KwirEngine::new();

        let x_off = 0x1000usize;
        let cpu_off = 0x2000usize;
        let cur_entry_off = 0x10usize;
        let cur_off = 0x18usize;
        let cur_slot_off = 0x20usize;
        let grow_thresh_off = 0x24usize;
        let slot_ref_off = 0x40usize;
        let xfer_off = 0x1_0000usize;

        kwir.register_chain_1(
            (xfer_off as u64) | ((cur_slot_off as u64) << 32),
            (cur_entry_off as u64) | ((cur_off as u64) << 32),
            (slot_ref_off as u64) | ((grow_thresh_off as u64) << 32),
        );
        kwir.register_chain_2(0, 64, 0);
        // Register op 15 (`reg4`): sizeof_block=32, block_op_off=0, block_tgen_off=8,
        // tlb_x_off=0x400, xtlb_sets=16, sizeof_xtlb=16, xtlb_gen_off=8.
        kwir.register_chain_4(
            8u64 << 32,
            0x400u64 | (16u64 << 32),
            32u64 | (16u64 << 16) | (8u64 << 32),
        );

        let write_u32_shared = |off: usize, val: u32| {
            let ptr = mem0.data().as_ptr().cast::<u8>().cast_mut();
            unsafe {
                ptr::write_unaligned(ptr.add(off) as *mut u32, val.to_le());
            }
        };
        let insert_xfer = |pc: u64, tidx: u32, target_ninsn: u32| {
            let xs = (((pc >> 2) ^ (pc >> 13)) as usize) & 2047;
            let base = cpu_off + xfer_off + xs * 32;
            let pool_slot_word = 0x8000u64 | u64::from(tidx);
            let info = (u64::from(tidx) << 48)
                | (pool_slot_word << 32)
                | (u64::from(target_ninsn) << 25)
                | 1u64;
            write_u64_shared(&mem0, base, pc);
            write_u64_shared(&mem0, base + 8, info);
        };
        let clear_xfer = |pc: u64| {
            let xs = (((pc >> 2) ^ (pc >> 13)) as usize) & 2047;
            let base = cpu_off + xfer_off + xs * 32;
            write_u64_shared(&mem0, base, 0);
            write_u64_shared(&mem0, base + 8, 0);
        };

        let pc_caller = 0x7f00_0000u64;
        let pc_nr_target = 0x7f00_1000u64;
        let pc_stop = 0x7f00_9000u64;

        // Closed `ro_sealed` v2 caller jumping to `!ro_sealed` v2 target.
        let caller_imms = [pc_nr_target];
        let caller_insts = [wi(IrOp::TermGoto, IrTy::Void, 0, NO_VAL, NO_VAL, NO_VAL, 0)];
        let caller_wire = encode_kwir_v2(
            FLAG_RO_SEALED,
            &[(&caller_imms, &caller_insts, pc_caller, 0x04, 1)],
        );

        // `!ro_sealed` v2 target with `expected_op = 0x1122_3344` at `block_off = 0x80`.
        let tgt_imms = [33u64, pc_stop];
        let tgt_insts = [
            wi(IrOp::GetX, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
            wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
            wi(IrOp::Add64, IrTy::I64, 0, 0, 1, NO_VAL, 0),
            wi(IrOp::SetX, IrTy::Void, 0, 2, NO_VAL, NO_VAL, 0),
            wi(IrOp::TermGoto, IrTy::Void, 0, NO_VAL, NO_VAL, NO_VAL, 1),
        ];
        let tgt_wire = encode_kwir_v2_ex(
            0, // NOT ro_sealed
            0,
            cur_entry_off as u32,
            cur_off as u32,
            &[V2MemberSpec {
                mflags: 0,
                imms: &tgt_imms,
                insts: &tgt_insts,
                start_pc: pc_nr_target,
                end_pc_off: 0x08,
                n_insn: 2,
                handback_op: 0,
                expected_op: 0x1122_3344,
                block_off: 0x80,
            }],
        );

        let c_caller = kwir.compile_and_register_slot(40, &caller_wire).unwrap();
        let c_tgt = kwir.compile_and_register_slot(41, &tgt_wire).unwrap();
        assert!(c_tgt.block.is_region && !c_tgt.block.ro_sealed);
        insert_xfer(pc_nr_target, 41, 2);

        let f_caller = kwir
            .wrap_slot_func(
                &mut store,
                mem0.clone(),
                None,
                c_caller.block,
                c_caller.tail_entry,
                Arc::clone(&c_caller.lease),
            )
            .typed::<(i64, i64, i64, i64), i64>(&store)
            .unwrap();

        // 1. Fresh block.op == expected_op (0x1122_3344): patches TailLink + known_targets!
        write_u32_shared(cpu_off + 0x80, 0x1122_3344);
        write_u64_shared(&mem0, x_off, 100);
        write_u64_shared(&mem0, x_off + 256, pc_caller);
        write_u32_shared(cpu_off + cur_entry_off, 0);
        write_u32_shared(cpu_off + cur_slot_off, (40u32 << 16) | 0x8028);
        assert_eq!(
            f_caller
                .call(&mut store, (x_off as i64, cpu_off as i64, 0, 100))
                .unwrap(),
            (98 << 8) | 64
        );
        assert_eq!(read_u64_shared(&mem0, x_off), 133);
        assert_eq!(read_u64_shared(&mem0, x_off + 256), pc_stop);
        assert!(KWIR_COUNTERS.taillink_patched.load(Ordering::Relaxed) >= 1);
        assert_eq!(
            kwir.known_target_fn(pc_nr_target),
            Some(c_tgt.block.func as usize)
        );

        // 2. Clear host `xfer`: executes 100% natively via patched TailLink into `!ro_sealed` v2!
        clear_xfer(pc_nr_target);
        write_u64_shared(&mem0, x_off, 200);
        write_u64_shared(&mem0, x_off + 256, pc_caller);
        write_u32_shared(cpu_off + cur_entry_off, 0);
        write_u32_shared(cpu_off + cur_slot_off, (40u32 << 16) | 0x8028);
        assert_eq!(
            f_caller
                .call(&mut store, (x_off as i64, cpu_off as i64, 0, 100))
                .unwrap(),
            (98 << 8) | 64
        );
        assert_eq!(read_u64_shared(&mem0, x_off), 233);
        assert_eq!(read_u64_shared(&mem0, x_off + 256), pc_stop);

        // 3. SMC invalidation (`block.op != expected_op`): tail-linked `!ro_sealed` target
        //    MUST detect staleness on entry, refund `n_insn = 2`, and bail with `stop66`!
        write_u32_shared(cpu_off + 0x80, 0xdead_beef);
        write_u64_shared(&mem0, x_off, 300);
        write_u64_shared(&mem0, x_off + 256, pc_caller);
        write_u32_shared(cpu_off + cur_entry_off, 0);
        write_u32_shared(cpu_off + cur_slot_off, (40u32 << 16) | 0x8028);
        assert_eq!(
            f_caller
                .call(&mut store, (x_off as i64, cpu_off as i64, 0, 100))
                .unwrap(),
            (100 << 8) | 66
        );
        assert_eq!(
            read_u64_shared(&mem0, x_off),
            300,
            "stale !ro_sealed v2 target must NOT execute guest body"
        );
        assert_eq!(read_u64_shared(&mem0, x_off + 256), pc_nr_target);
    }

    #[test]
    fn kwir_stats_time_breakdown_and_top50_per_pc_timing() {
        let _guard = KwirStatsTestGuard::new(true);

        let mut cfg = Config::new();
        cfg.shared_memory(true);
        let engine = Engine::new(&cfg).expect("wasmtime engine");
        let mem0 = SharedMemory::new(&engine, MemoryType::shared(4, 4).unwrap()).expect("mem0");
        let mut store = Store::new(&engine, ());
        let kwir = KwirEngine::new();

        let x_off = 0x1000usize;
        let cpu_off = 0x2000usize;
        let cur_entry_off = 0x10usize;
        let cur_off = 0x18usize;
        let cur_slot_off = 0x20usize;
        let grow_thresh_off = 0x24usize;
        let slot_ref_off = 0x40usize;
        let xfer_off = 0x1_0000usize;

        kwir.register_chain_1(
            (xfer_off as u64) | ((cur_slot_off as u64) << 32),
            (cur_entry_off as u64) | ((cur_off as u64) << 32),
            (slot_ref_off as u64) | ((grow_thresh_off as u64) << 32),
        );
        kwir.register_chain_2(0, 64, 0);

        let write_u32_shared = |off: usize, val: u32| {
            let ptr = mem0.data().as_ptr().cast::<u8>().cast_mut();
            unsafe {
                ptr::write_unaligned(ptr.add(off) as *mut u32, val.to_le());
            }
        };
        let insert_xfer = |pc: u64, tidx: u32, pool_slot_word: u64, target_ninsn: u32| {
            let xs = (((pc >> 2) ^ (pc >> 13)) as usize) & 2047;
            let base = cpu_off + xfer_off + xs * 32;
            let info = (u64::from(tidx) << 48)
                | (pool_slot_word << 32)
                | (u64::from(target_ninsn) << 25)
                | 1u64;
            write_u64_shared(&mem0, base, pc);
            write_u64_shared(&mem0, base + 8, info);
        };

        let pc_a = 0x7a50_0000u64;
        let pc_b = 0x7a50_1000u64;
        let pc_stop = 0x7a50_9000u64;

        // Open v2 region A (n_insn = 3) -> host chains to open v1 block B (n_insn = 5) -> stop.
        let imms_a = [1u64, pc_b];
        let insts_a = [
            wi(IrOp::GetX, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
            wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
            wi(IrOp::Add64, IrTy::I64, 0, 0, 1, NO_VAL, 0),
            wi(IrOp::SetX, IrTy::Void, 0, 2, NO_VAL, NO_VAL, 0),
            wi(IrOp::TermGoto, IrTy::Void, 0, NO_VAL, NO_VAL, NO_VAL, 1),
        ];
        let wire_a = encode_kwir_v2(FLAG_RO_SEALED, &[(&imms_a, &insts_a, pc_a, 0x0c, 3)]);
        let imms_b = [2u64, pc_stop];
        let wire_b = encode_kwir_v1_exact(&insts_a, &imms_b, pc_b, 0, 0, 0, 5, FLAG_RO_SEALED);

        let comp_a = kwir.compile_and_register_slot(60, &wire_a).unwrap();
        let _comp_b = kwir.compile_and_register_slot(61, &wire_b).unwrap();
        // Open v1 target (bit 15 == 0) so A -> B stays as a host-chained hop for every call.
        insert_xfer(pc_b, 61, 0x003d, 5);

        let f_a = kwir
            .wrap_slot_func(
                &mut store,
                mem0.clone(),
                None,
                comp_a.block,
                comp_a.tail_entry,
                Arc::clone(&comp_a.lease),
            )
            .typed::<(i64, i64, i64, i64), i64>(&store)
            .unwrap();

        for _ in 0..4 {
            write_u64_shared(&mem0, x_off, 10);
            write_u64_shared(&mem0, x_off + 256, pc_a);
            write_u32_shared(cpu_off + cur_entry_off, 0);
            write_u32_shared(cpu_off + cur_slot_off, (60u32 << 16) | 0x803c);
            assert_eq!(
                f_a.call(&mut store, (x_off as i64, cpu_off as i64, 0, 100))
                    .unwrap(),
                (95 << 8) | 64
            );
            assert_eq!(read_u64_shared(&mem0, x_off), 13);
        }

        // Call #1 host-chains A (3 insns) -> B (5 insns) and patches the native
        // TailLink into open `ro_sealed` v1 target B; calls #2..#4 execute A -> B
        // natively in one hop (3 + 5 = 8 insns attributed to entry A).
        assert!(KWIR_COUNTERS.total_guest_insns.load(Ordering::Relaxed) >= 32);
        assert!(KWIR_COUNTERS.compile_ns.load(Ordering::Relaxed) > 0);
        {
            let maps = lock_or_recover(kwir_stats_maps());
            let entry_a = maps
                .time_sites
                .get(&(pc_a, 60, true, true, 3))
                .expect("time_sites must contain v2 entry PC A with resolved n_insn=3");
            assert_eq!(entry_a.0, 4);
            assert_eq!(entry_a.2, 27);

            let entry_b = maps
                .time_sites
                .get(&(pc_b, 61, false, true, 5))
                .expect("time_sites must contain host-chained v1 target PC B with n_insn=5");
            assert_eq!(entry_b.0, 1);
            assert_eq!(entry_b.2, 5);
        }

        let summary = format_kwir_stats_summary(Some("timing-test"));
        assert!(summary.contains("time_breakdown: wall_ms="));
        assert!(summary.contains("native_jit_ms="));
        assert!(summary.contains("host_loop_ms="));
        assert!(summary.contains("compile_ms="));
        assert!(summary.contains("wasm_kernel_interp_ms="));
        assert!(summary.contains("total_guest_insns="));
        assert!(summary.contains("avg_ns_per_insn="));
        assert!(summary.contains("top-50 hottest PCs by native time:"));
        assert!(summary.contains("pc=0x000000007a500000 slot=60 is_region=true ro_sealed=true n_insn=3 calls=4 guest_insns=27"));
        assert!(summary.contains("pc=0x000000007a501000 slot=61 is_region=false ro_sealed=true n_insn=5 calls=1 guest_insns=5"));
        assert!(summary.contains("ns_per_insn="));
        assert!(summary.contains("pct_of_process="));

        // Reset must clear time_sites and timing counters while keeping fn_wire_meta.
        reset_kwir_stats();
        assert_eq!(KWIR_COUNTERS.total_guest_insns.load(Ordering::Relaxed), 0);
        assert_eq!(KWIR_COUNTERS.native_jit_ns.load(Ordering::Relaxed), 0);
        assert_eq!(KWIR_COUNTERS.host_loop_ns.load(Ordering::Relaxed), 0);
        assert_eq!(KWIR_COUNTERS.compile_ns.load(Ordering::Relaxed), 0);
        assert!(lock_or_recover(kwir_stats_maps()).time_sites.is_empty());
    }

    #[test]
    fn kwir_grow_scale_chain_loop_clamped_to_two() {
        let mut cfg = Config::new();
        cfg.shared_memory(true);
        let engine = Engine::new(&cfg).expect("wasmtime engine");
        let mem0 = SharedMemory::new(&engine, MemoryType::shared(4, 4).unwrap()).expect("mem0");
        let mut store = Store::new(&engine, ());
        let kwir = KwirEngine::new();

        let x_off = 0x1000usize;
        let cpu_off = 0x2000usize;
        let cur_entry_off = 0x10usize;
        let cur_off = 0x18usize;
        let cur_slot_off = 0x20usize;
        let grow_thresh_off = 0x24usize;
        let slot_ref_off = 0x40usize;
        let xfer_off = 0x1_0000usize;
        let block_hits_off = 0x08usize;

        kwir.register_chain_1(
            (xfer_off as u64) | ((cur_slot_off as u64) << 32),
            (cur_entry_off as u64) | ((cur_off as u64) << 32),
            (slot_ref_off as u64) | ((grow_thresh_off as u64) << 32),
        );
        kwir.register_chain_2((block_hits_off as u64) << 32, 64, 0);

        let write_u32_shared = |off: usize, val: u32| {
            let ptr = mem0.data().as_ptr().cast::<u8>().cast_mut();
            unsafe {
                ptr::write_unaligned(ptr.add(off) as *mut u32, val.to_le());
            }
        };

        // Build an 8-member v2 region (`wire_len > 2 KiB` or `n_members >= 6`) whose raw
        // `kwir_grow_scale` is >= 4, and verify the chain loop clamps `eff_grow_scale` to `<= 2`!
        let pc_target = 0x7a60_5000u64;
        let pc_stop = 0x7a60_9000u64;
        let mut step_imms = Vec::new();
        let mut step_insts = Vec::new();
        for m in 0..8u64 {
            let next = if m == 7 {
                pc_target
            } else {
                0x7a60_0000 + (m + 1) * 0x10
            };
            step_imms.push([1u64, next]);
            step_insts.push([
                wi(IrOp::GetX, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
                wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
                wi(IrOp::Add64, IrTy::I64, 0, 0, 1, NO_VAL, 0),
                wi(IrOp::SetX, IrTy::Void, 0, 2, NO_VAL, NO_VAL, 0),
                wi(IrOp::TermGoto, IrTy::Void, 0, NO_VAL, NO_VAL, NO_VAL, 1),
            ]);
        }
        let members: Vec<TestV2Member<'_>> = (0..8usize)
            .map(|m| {
                (
                    step_imms[m].as_slice(),
                    step_insts[m].as_slice(),
                    0x7a60_0000 + (m as u64) * 0x10,
                    0x10u16,
                    2u16,
                )
            })
            .collect();
        let open_wire = encode_kwir_v2(FLAG_RO_SEALED, &members);
        let raw_scale = kwir_grow_scale(open_wire.len(), 8);
        assert!(raw_scale >= 2);
        // Simulate a large `grow_scale = 8` on the open slot to test clamping to `2`.
        let comp_open = kwir.compile_and_register_slot(65, &open_wire).unwrap();
        let mut comp_open_lease = KwirBlockLease {
            engine: Arc::clone(&kwir),
            func: comp_open.lease.func,
            slot: comp_open.lease.slot,
            slot_gen: comp_open.lease.slot_gen,
            grow_scale: 8,
        };
        {
            let mut st = lock_or_recover(&kwir.compiler);
            st.retain_native_block(comp_open.block.func as usize, comp_open.block.code_len);
        }
        comp_open_lease.grow_scale = 8;
        let lease_arc = Arc::new(comp_open_lease);

        let tgt_imms = [99u64, pc_stop];
        let tgt_wire = encode_kwir_v2(
            FLAG_RO_SEALED,
            &[(&tgt_imms, &step_insts[0], pc_target, 0x10, 2)],
        );
        let _comp_tgt = kwir.compile_and_register_slot(66, &tgt_wire).unwrap();

        let xs = (((pc_target >> 2) ^ (pc_target >> 13)) as usize) & 2047;
        let xbase = cpu_off + xfer_off + xs * 32;
        let info = (66u64 << 48) | (0x8042u64 << 32) | (2u64 << 25) | 0x20u64;
        write_u64_shared(&mem0, xbase, pc_target);
        write_u64_shared(&mem0, xbase + 8, info);

        let f_open = kwir
            .wrap_slot_func(
                &mut store,
                mem0.clone(),
                None,
                comp_open.block,
                comp_open.tail_entry,
                lease_arc,
            )
            .typed::<(i64, i64, i64, i64), i64>(&store)
            .unwrap();

        // With `gth = 10` and `chain_grow_shift = 0`:
        // - Clamped `eff_grow_scale = 2` -> `need = 10 * 2 = 20` (unclamped would be 80!).
        // - Start `hits = 19`: next hit increments to `20 >= 20`, so chain loop MUST break out
        //   at `pc_target` instead of chaining into slot 66!
        write_u32_shared(cpu_off + grow_thresh_off, 10);
        write_u32_shared(cpu_off + (0x20 * 8) + block_hits_off, 19);
        write_u64_shared(&mem0, x_off, 0);
        write_u32_shared(cpu_off + cur_entry_off, 0);
        write_u32_shared(cpu_off + cur_slot_off, (65u32 << 16) | 0x0001); // open slot 1
        let ret = f_open
            .call(&mut store, (x_off as i64, cpu_off as i64, 0, 100))
            .unwrap();
        assert_eq!(ret, (86 << 8) | 64); // 7 internal hops * 2 = 14 consumed; did NOT chain to slot 66
        assert_eq!(read_u64_shared(&mem0, x_off), 8); // 8 * 1, did NOT add 99 from slot 66
        assert_eq!(read_u64_shared(&mem0, x_off + 256), pc_target);
    }

    #[test]
    fn kwir_prelink_range_populates_v2_and_cross_region_ras_ret_link() {
        // Verify Wave-8 defaults: `DEFAULT_TIER1_HOT_THRESHOLD == 128` (DAGs 4× = 512) and
        // `kwir_grow_scale` no longer forces a `.max(2)` floor on small `<= 1 KiB` regions.
        assert_eq!(DEFAULT_TIER1_HOT_THRESHOLD, 128);
        assert_eq!(kwir_grow_scale(512, 1), 1);
        assert_eq!(kwir_grow_scale(1024, 5), 1);
        assert_eq!(kwir_grow_scale(512, 6), 2);
        assert_eq!(kwir_grow_scale(512, 16), 4);

        const FL_W32: u8 = 1 << 3;
        const FL_SIGNED: u8 = 1 << 4;

        let mut cfg = Config::new();
        cfg.shared_memory(true);
        let engine = Engine::new(&cfg).expect("wasmtime engine");
        let mem0 = SharedMemory::new(&engine, MemoryType::shared(4, 4).unwrap()).expect("mem0");
        let mut store = Store::new(&engine, ());
        let kwir = KwirEngine::new();
        kwir.set_no_grow(true);

        let x_off = 0x1000usize;
        let cpu_off = 0x2000usize;
        let cur_entry_off = 0x10usize;
        let cur_off = 0x18usize;
        let cur_slot_off = 0x20usize;
        let grow_thresh_off = 0x24usize;
        let slot_ref_off = 0x40usize;
        let xfer_off = 0x1_0000usize;
        kwir.register_chain_1(
            (xfer_off as u64) | ((cur_slot_off as u64) << 32),
            (cur_entry_off as u64) | ((cur_off as u64) << 32),
            (slot_ref_off as u64) | ((grow_thresh_off as u64) << 32),
        );
        kwir.register_chain_2(0, 64, 0);

        let write_u32_shared = |off: usize, val: u32| {
            let ptr = mem0.data().as_ptr().cast::<u8>().cast_mut();
            unsafe {
                ptr::write_unaligned(ptr.add(off) as *mut u32, val.to_le());
            }
        };
        let read_u32_shared = |off: usize| -> u32 {
            let ptr = mem0.data().as_ptr().cast::<u8>();
            unsafe { u32::from_le(ptr::read_unaligned(ptr.add(off) as *const u32)) }
        };

        let pc_caller_m0 = 0x7b10_0000u64;
        let pc_caller_m1 = 0x7b10_0010u64;
        let pc_cont = 0x7b10_0020u64; // ret_pc = pc_caller_m1 + end_pc_off (0x10)
        let pc_callee = 0x7b10_2000u64;
        let pc_done = 0x7b10_9999u64;

        // 1. Continuation v2 region at `pc_cont` (slot 71): X0 += 100; goto pc_done
        let cont_imms = [100u64, pc_done];
        let cont_insts = [
            wi(IrOp::GetX, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
            wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
            wi(IrOp::Add64, IrTy::I64, 0, 0, 1, NO_VAL, 0),
            wi(IrOp::SetX, IrTy::Void, 0, 2, NO_VAL, NO_VAL, 0),
            wi(IrOp::TermGoto, IrTy::Void, 0, NO_VAL, NO_VAL, NO_VAL, 1),
        ];
        let cont_wire = encode_kwir_v2(FLAG_RO_SEALED, &[(&cont_imms, &cont_insts, pc_cont, 0x10, 2)]);
        let comp_cont = kwir.compile_and_register_slot(71, &cont_wire).unwrap();

        // 2. Callee v2 region at `pc_callee` (slot 72): X0 += 7; RET X30 (`FL_SIGNED` -> pops RAS!)
        let callee_imms = [7u64];
        let mut ret_inst = wi(IrOp::TermIndirect, IrTy::Void, 0, 4, NO_VAL, NO_VAL, 0);
        ret_inst.fl = FL_SIGNED;
        let callee_insts = [
            wi(IrOp::GetX, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
            wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
            wi(IrOp::Add64, IrTy::I64, 0, 0, 1, NO_VAL, 0),
            wi(IrOp::SetX, IrTy::Void, 0, 2, NO_VAL, NO_VAL, 0),
            wi(IrOp::GetX, IrTy::I64, 30, NO_VAL, NO_VAL, NO_VAL, 0),
            ret_inst,
        ];
        let callee_wire = encode_kwir_v2(
            FLAG_RO_SEALED,
            &[(&callee_imms, &callee_insts, pc_callee, 0x10, 3)],
        );
        let comp_callee = kwir.compile_and_register_slot(72, &callee_wire).unwrap();

        // Populate `known_targets` for both `pc_cont` and `pc_callee` BEFORE compiling `caller`.
        kwir.record_links_and_known(
            &[],
            &[
                (
                    pc_cont,
                    71,
                    comp_cont.block.func as usize,
                    0,
                    2,
                    (71u32 << 16) | 0x8047,
                ),
                (
                    pc_callee,
                    72,
                    comp_callee.block.func as usize,
                    0,
                    3,
                    (72u32 << 16) | 0x8048,
                ),
            ],
        );

        // 3. Compile a closed 2-member `v2` caller (`n_members == 2 < 32`) with `no_grow = true`:
        //    M0 (`pc_caller_m0`): X0 += 1; goto M1 (`pc_caller_m1`)
        //    M1 (`pc_caller_m1`): X30 = pc_cont; BL pc_callee (`TermGoto` with `FL_W32` ->
        //      allocates a static cross-region RAS `ret_link` for `pc_cont` AND a static
        //      `TailLink` for `pc_callee`!)
        let m0_imms = [1u64, pc_caller_m1];
        let m0_insts = [
            wi(IrOp::GetX, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
            wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
            wi(IrOp::Add64, IrTy::I64, 0, 0, 1, NO_VAL, 0),
            wi(IrOp::SetX, IrTy::Void, 0, 2, NO_VAL, NO_VAL, 0),
            wi(IrOp::TermGoto, IrTy::Void, 0, NO_VAL, NO_VAL, NO_VAL, 1),
        ];
        let m1_imms = [pc_cont, pc_callee];
        let mut bl_goto = wi(IrOp::TermGoto, IrTy::Void, 0, NO_VAL, NO_VAL, NO_VAL, 1);
        bl_goto.fl = FL_W32;
        let m1_insts = [
            wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
            wi(IrOp::SetX, IrTy::Void, 30, 0, NO_VAL, NO_VAL, 0),
            bl_goto,
        ];
        let caller_wire = encode_kwir_v2(
            FLAG_RO_SEALED,
            &[
                (&m0_imms, &m0_insts, pc_caller_m0, 0x10, 2),
                (&m1_imms, &m1_insts, pc_caller_m1, 0x10, 2),
            ],
        );
        let comp_caller = kwir.compile_and_register_slot(70, &caller_wire).unwrap();
        assert!(comp_caller.block.is_region && comp_caller.block.n_members == 2);

        // Verify compile-time `prelink_range` populated BOTH outgoing links:
        // slot 70 -> slot 72 (`pc_callee`) AND slot 70 -> slot 71 (cross-region RAS `ret_link` for `pc_cont`)!
        {
            let st = lock_or_recover(&kwir.compiler);
            let outgoing = st
                .slot_outgoing_targets
                .get(&70)
                .expect("slot 70 must have prelinked outgoing targets");
            assert!(
                outgoing.iter().any(|&(tidx, _)| tidx == 72),
                "prelink_range must populate outgoing TailLink to callee slot 72"
            );
            assert!(
                outgoing.iter().any(|&(tidx, _)| tidx == 71),
                "prelink_range must populate cross-region RAS ret_link to continuation slot 71"
            );
        }

        // Execute with guest `xfer` completely EMPTY (never written!):
        // caller (+1) -> prelinked TailLink -> callee (+7) -> RET X30 via prelinked RAS ret_link
        // -> continuation (+100) -> stop at `pc_done`!
        let f_caller = kwir
            .wrap_slot_func(
                &mut store,
                mem0.clone(),
                None,
                comp_caller.block,
                comp_caller.tail_entry,
                Arc::clone(&comp_caller.lease),
            )
            .typed::<(i64, i64, i64, i64), i64>(&store)
            .unwrap();
        write_u64_shared(&mem0, x_off, 10);
        write_u64_shared(&mem0, x_off + 256, pc_caller_m0);
        write_u32_shared(cpu_off + cur_entry_off, 0);
        write_u32_shared(cpu_off + cur_slot_off, (70u32 << 16) | 0x8046);
        let ret = f_caller
            .call(&mut store, (x_off as i64, cpu_off as i64, 0, 100))
            .unwrap();
        // Consumed: M1 (2) + callee (3) + cont (2) = 7 -> jl_left = 93.
        assert_eq!(ret, (93 << 8) | 64);
        assert_eq!(read_u64_shared(&mem0, x_off), 118); // 10 + 1 + 7 + 100
        assert_eq!(read_u64_shared(&mem0, x_off + 256), pc_done);
        assert_eq!(read_u32_shared(cpu_off + cur_slot_off), (71u32 << 16) | 0x8047);

        // 4. With `no_grow = false`:
        //    - An open 2-member `v2` region (`n_members < 16`) MUST NOT prelink (preserves
        //      open-slot `source_open_slot` growth accounting).
        //    - A full 16-member `v2` region (`n_members >= 16`) IS closed and MUST prelink!
        kwir.set_no_grow(false);
        let _comp_open2 = kwir.compile_and_register_slot(73, &caller_wire).unwrap();
        {
            let st = lock_or_recover(&kwir.compiler);
            assert!(
                !st.slot_outgoing_targets.contains_key(&73),
                "open 2-member v2 region with no_grow=false must not prelink outgoing TailLinks"
            );
        }

        let mut imms16 = Vec::with_capacity(16);
        let mut insts16 = Vec::with_capacity(16);
        for m in 0..16u64 {
            let next = if m == 15 {
                pc_cont
            } else {
                0x7b20_0000 + (m + 1) * 0x10
            };
            imms16.push([1u64, next]);
            insts16.push([
                wi(IrOp::GetX, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
                wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
                wi(IrOp::Add64, IrTy::I64, 0, 0, 1, NO_VAL, 0),
                wi(IrOp::SetX, IrTy::Void, 0, 2, NO_VAL, NO_VAL, 0),
                wi(IrOp::TermGoto, IrTy::Void, 0, NO_VAL, NO_VAL, NO_VAL, 1),
            ]);
        }
        let members16: Vec<TestV2Member<'_>> = (0..16usize)
            .map(|m| {
                (
                    imms16[m].as_slice(),
                    insts16[m].as_slice(),
                    0x7b20_0000 + (m as u64) * 0x10,
                    0x10u16,
                    2u16,
                )
            })
            .collect();
        let wire16 = encode_kwir_v2(FLAG_RO_SEALED, &members16);
        let comp16 = kwir.compile_and_register_slot(74, &wire16).unwrap();
        assert_eq!(comp16.block.n_members, 16);
        {
            let st = lock_or_recover(&kwir.compiler);
            let outgoing = st
                .slot_outgoing_targets
                .get(&74)
                .expect("closed 16-member v2 region must prelink even with no_grow=false");
            assert!(outgoing.iter().any(|&(tidx, _)| tidx == 71));
        }

        // 5. Verify batched `drain_ready_tier1` (`with_write_batch`) installs multiple ready
        //    Tier-1 blocks in a single drain call!
        if tier1_enabled() {
            let make_4m_wire = |base_pc: u64, delta: u64| {
                let im0 = [delta, base_pc + 0x10];
                let im1 = [delta, base_pc + 0x20];
                let im2 = [delta, base_pc + 0x30];
                let im3 = [delta, pc_done];
                let mk = || {
                    [
                        wi(IrOp::GetX, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
                        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
                        wi(IrOp::Add64, IrTy::I64, 0, 0, 1, NO_VAL, 0),
                        wi(IrOp::SetX, IrTy::Void, 0, 2, NO_VAL, NO_VAL, 0),
                        wi(IrOp::TermGoto, IrTy::Void, 0, NO_VAL, NO_VAL, NO_VAL, 1),
                    ]
                };
                let ins = mk();
                encode_kwir_v2(
                    FLAG_RO_SEALED,
                    &[
                        (&im0, &ins, base_pc, 0x10, 2),
                        (&im1, &ins, base_pc + 0x10, 0x10, 2),
                        (&im2, &ins, base_pc + 0x20, 0x10, 2),
                        (&im3, &ins, base_pc + 0x30, 0x10, 2),
                    ],
                )
            };
            let w_b1 = make_4m_wire(0x7b30_0000, 3);
            let w_b2 = make_4m_wire(0x7b40_0000, 5);
            let c_b1 = kwir.compile_and_register_slot(75, &w_b1).unwrap();
            let c_b2 = kwir.compile_and_register_slot(76, &w_b2).unwrap();
            let old1 = c_b1.block.func as usize;
            let old2 = c_b2.block.func as usize;
            kwir.try_enqueue_tier1_for_slot(75, old1);
            kwir.try_enqueue_tier1_for_slot(76, old2);
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
            while lock_or_recover(&kwir.ready_queue).len() < 2 {
                assert!(
                    std::time::Instant::now() < deadline,
                    "timed out waiting for 2 batched Tier-1 compiles"
                );
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            kwir.drain_ready_tier1();
            let new1 = kwir.slot_func_ptr(75);
            let new2 = kwir.slot_func_ptr(76);
            assert_ne!(new1, 0);
            assert_ne!(new1, old1);
            assert_ne!(new2, 0);
            assert_ne!(new2, old2);
        }
    }

    #[test]
    fn native_xfer_miss_streak_victim_eviction_and_safe_free() {
        let _guard = KwirStatsTestGuard::new(true);

        let mut cfg = Config::new();
        cfg.shared_memory(true);
        let engine = Engine::new(&cfg).expect("wasmtime engine");
        let mem0 = SharedMemory::new(&engine, MemoryType::shared(4, 4).unwrap()).expect("mem0");
        let mut store = Store::new(&engine, ());
        let kwir = KwirEngine::new();

        let x_off = 0x1000usize;
        let cpu_off = 0x2000usize;
        let cur_entry_off = 0x10usize;
        let cur_off = 0x18usize;
        let cur_slot_off = 0x20usize;
        let grow_thresh_off = 0x24usize;
        let slot_ref_off = 0x40usize;
        let xfer_off = 0x1_0000usize;

        kwir.register_chain_1(
            (xfer_off as u64) | ((cur_slot_off as u64) << 32),
            (cur_entry_off as u64) | ((cur_off as u64) << 32),
            (slot_ref_off as u64) | ((grow_thresh_off as u64) << 32),
        );
        kwir.register_chain_2(0, 64, 0);

        let write_u32_shared = |off: usize, val: u32| {
            let ptr = mem0.data().as_ptr().cast::<u8>().cast_mut();
            unsafe {
                ptr::write_unaligned(ptr.add(off) as *mut u32, val.to_le());
            }
        };
        let insert_xfer = |pc: u64, tidx: u32| {
            let xs = (((pc >> 2) ^ (pc >> 13)) as usize) & 2047;
            let base = cpu_off + xfer_off + xs * 32;
            let pool_slot_word = 0x8000u64 | u64::from(tidx);
            let info = (u64::from(tidx) << 48) | (pool_slot_word << 32) | (2u64 << 25) | 1u64;
            let way0_pc = read_u64_shared(&mem0, base);
            if way0_pc == 0 || way0_pc == pc {
                write_u64_shared(&mem0, base, pc);
                write_u64_shared(&mem0, base + 8, info);
            } else {
                write_u64_shared(&mem0, base + 16, pc);
                write_u64_shared(&mem0, base + 24, info);
            }
        };
        let clear_xfer = |pc: u64| {
            let xs = (((pc >> 2) ^ (pc >> 13)) as usize) & 2047;
            let base = cpu_off + xfer_off + xs * 32;
            if read_u64_shared(&mem0, base) == pc {
                write_u64_shared(&mem0, base, 0);
                write_u64_shared(&mem0, base + 8, 0);
            }
            if read_u64_shared(&mem0, base + 16) == pc {
                write_u64_shared(&mem0, base + 16, 0);
                write_u64_shared(&mem0, base + 24, 0);
            }
        };
        let make_single = |start_pc: u64, delta: u64, stop_pc: u64| {
            let imms = [delta, stop_pc];
            let insts = [
                wi(IrOp::GetX, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
                wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
                wi(IrOp::Add64, IrTy::I64, 0, 0, 1, NO_VAL, 0),
                wi(IrOp::SetX, IrTy::Void, 0, 2, NO_VAL, NO_VAL, 0),
                wi(IrOp::TermGoto, IrTy::Void, 0, NO_VAL, NO_VAL, NO_VAL, 1),
            ];
            encode_kwir_v2(FLAG_RO_SEALED, &[(&imms, &insts, start_pc, 0x10, 2)])
        };

        let rd_insts = [
            wi(IrOp::GetX, IrTy::I64, 2, NO_VAL, NO_VAL, NO_VAL, 0),
            wi(IrOp::TermIndirect, IrTy::Void, 0, 0, NO_VAL, NO_VAL, 0),
        ];
        let rd_wire = encode_kwir_v2(FLAG_RO_SEALED, &[(&[], &rd_insts, 0x7e00_0000, 0x04, 1)]);

        let pc_t0 = 0x7e00_1000u64;
        let pc_t1 = 0x7e00_2000u64;
        let pc_a = 0x7e00_3000u64;
        let set_a = native_xfer_set_idx(pc_a);
        let base_a = set_a * NATIVE_XFER_WAYS;
        let same_set = (0u64..131_072)
            .map(|k| 0x7e01_0000u64 + k * 4)
            .filter(|&pc| native_xfer_set_idx(pc) == set_a);
        let mut pcs = Vec::with_capacity(NATIVE_XFER_WAYS + 1);
        pcs.push(pc_a);
        pcs.extend(same_set.take(NATIVE_XFER_WAYS));
        assert_eq!(pcs.len(), NATIVE_XFER_WAYS + 1);

        let comp_d = kwir.compile_and_register_slot(80, &rd_wire).unwrap();
        let _c81 = kwir
            .compile_and_register_slot(81, &make_single(pc_t0, 1, 0x7e00_9001))
            .unwrap();
        let _c82 = kwir
            .compile_and_register_slot(82, &make_single(pc_t1, 2, 0x7e00_9002))
            .unwrap();
        let mut compiled_targets = Vec::with_capacity(NATIVE_XFER_WAYS + 1);
        for (i, &pc) in pcs.iter().enumerate() {
            assert_eq!(native_xfer_set_idx(pc), set_a);
            let slot = 83 + i as u32;
            let delta = (i as u64 + 1) * 10;
            let stop_pc = 0x7e00_9003 + i as u64;
            let comp = kwir
                .compile_and_register_slot(slot, &make_single(pc, delta, stop_pc))
                .unwrap();
            compiled_targets.push(comp);
            insert_xfer(pc, slot);
        }
        insert_xfer(pc_t0, 81);
        insert_xfer(pc_t1, 82);

        let f_d = kwir
            .wrap_slot_func(
                &mut store,
                mem0.clone(),
                None,
                comp_d.block,
                comp_d.tail_entry,
                Arc::clone(&comp_d.lease),
            )
            .typed::<(i64, i64, i64, i64), i64>(&store)
            .unwrap();

        let mut call_d = |target_pc: u64, init_x0: u64| -> i64 {
            write_u64_shared(&mem0, x_off, init_x0);
            write_u64_shared(&mem0, x_off + 16, target_pc);
            write_u64_shared(&mem0, x_off + 256, 0x7e00_0000);
            write_u32_shared(cpu_off + cur_entry_off, 0);
            write_u32_shared(cpu_off + cur_slot_off, (80u32 << 16) | 0x8050);
            f_d.call(&mut store, (x_off as i64, cpu_off as i64, 0, 100))
                .unwrap()
        };
        let read_nx = |idx: usize| -> TailLink { unsafe { ptr::read(kwir.native_xfer_ptr().add(idx)) } };

        // Fill 2-way inline PIC with T0 and T1, then fill all `NATIVE_XFER_WAYS` ways cleanly.
        assert_eq!(call_d(pc_t0, 0), (98 << 8) | 64);
        assert_eq!(call_d(pc_t1, 0), (98 << 8) | 64);
        for &pc in pcs.iter().take(NATIVE_XFER_WAYS) {
            assert_eq!(call_d(pc, 0), (98 << 8) | 64);
        }
        assert_eq!(
            KWIR_COUNTERS.native_xfer_collision_skip.load(Ordering::Relaxed),
            0
        );

        let pc_hot = pcs[NATIVE_XFER_WAYS];
        let slot_hot = 83 + NATIVE_XFER_WAYS as u32;
        let fn_hot = compiled_targets[NATIVE_XFER_WAYS].block.func as usize;
        let delta_hot = (NATIVE_XFER_WAYS as u64 + 1) * 10;

        // 1. Misses 1..=7 on `pc_hot` MUST NOT thrash/evict any occupied way!
        for miss in 1..NATIVE_XFER_EVICT_STREAK {
            assert_eq!(call_d(pc_hot, 5), (98 << 8) | 64);
            assert_eq!(read_u64_shared(&mem0, x_off), 5 + delta_hot);
            for (w, (&w_pc, w_comp)) in pcs
                .iter()
                .zip(compiled_targets.iter())
                .take(NATIVE_XFER_WAYS)
                .enumerate()
            {
                assert_eq!(read_nx(base_a + w).target_pc, w_pc);
                assert_eq!(read_nx(base_a + w).target_fn, w_comp.block.func as usize);
            }
            assert_eq!(
                KWIR_COUNTERS.native_xfer_collision_skip.load(Ordering::Relaxed),
                u64::from(miss)
            );
        }

        // 2. On the 8th miss (`NATIVE_XFER_EVICT_STREAK`), `pc_hot` evicts way 0 (round-robin)
        //    while preserving ways `1..NATIVE_XFER_WAYS`!
        let nx_patched_before = KWIR_COUNTERS.native_xfer_patched.load(Ordering::Relaxed);
        assert_eq!(call_d(pc_hot, 6), (98 << 8) | 64);
        assert_eq!(read_u64_shared(&mem0, x_off), 6 + delta_hot);
        assert_eq!(read_nx(base_a).target_pc, pc_hot);
        assert_eq!(read_nx(base_a).target_fn, fn_hot);
        assert_eq!(
            KWIR_COUNTERS.native_xfer_patched.load(Ordering::Relaxed),
            nx_patched_before + 1
        );
        for (w, (&w_pc, w_comp)) in pcs
            .iter()
            .zip(compiled_targets.iter())
            .take(NATIVE_XFER_WAYS)
            .enumerate()
            .skip(1)
        {
            assert_eq!(read_nx(base_a + w).target_pc, w_pc);
            assert_eq!(read_nx(base_a + w).target_fn, w_comp.block.func as usize);
        }

        // 3. Clear host `xfer` for `pc_hot`: the 9th call hits natively via `native_xfer[base_a]`!
        clear_xfer(pc_hot);
        assert_eq!(call_d(pc_hot, 7), (98 << 8) | 64);
        assert_eq!(read_u64_shared(&mem0, x_off), 7 + delta_hot);

        // 4. Freeing the evicted victim slot (slot 83, previously in way 0) MUST NOT clobber
        //    `pc_hot`'s replacement entry in way 0!
        kwir.free_slot(83);
        assert_eq!(read_nx(base_a).target_pc, pc_hot);
        assert_eq!(read_nx(base_a).target_fn, fn_hot);
        assert_eq!(call_d(pc_hot, 8), (98 << 8) | 64);
        assert_eq!(read_u64_shared(&mem0, x_off), 8 + delta_hot);

        // 5. Freeing the replacement slot (`slot_hot`) cleanly zeroes way 0 with zero UAF!
        kwir.free_slot(slot_hot);
        assert_eq!(read_nx(base_a).target_fn, 0);
        // Host `xfer` for `pc_hot` is cleared and way 0 is zeroed, so `call_d(pc_hot)` stops at `pc_hot`.
        assert_eq!(call_d(pc_hot, 9), (100 << 8) | 64);
        assert_eq!(read_u64_shared(&mem0, x_off), 9);
        assert_eq!(read_u64_shared(&mem0, x_off + 256), pc_hot);
    }

    #[test]
    fn wave6_chain_meta_snapshot_and_hot_hits_dedup() {
        let mut cfg = Config::new();
        cfg.shared_memory(true);
        let engine = Engine::new(&cfg).expect("wasmtime engine");
        let mem0 = SharedMemory::new(&engine, MemoryType::shared(4, 4).unwrap()).expect("mem0");
        let mut store = Store::new(&engine, ());
        let kwir = KwirEngine::new();

        // 1. `AtomicKwirChainMeta` starts empty (`gen == 0`, `load_snapshot() == None`) and
        //    bumps `chain_meta_gen` on each registration, exposing all metadata via one snapshot.
        assert_eq!(kwir.chain.meta_gen(), 0);
        assert!(kwir.chain.load_snapshot().is_none());

        let x_off = 0x1000usize;
        let cpu_off = 0x2000usize;
        let cur_entry_off = 0x10usize;
        let cur_off = 0x18usize;
        let cur_slot_off = 0x20usize;
        let grow_thresh_off = 0x24usize;
        let slot_ref_off = 0x40usize;
        let xfer_off = 0x1_0000usize;

        kwir.register_chain_1(
            (xfer_off as u64) | ((cur_slot_off as u64) << 32),
            (cur_entry_off as u64) | ((cur_off as u64) << 32),
            (slot_ref_off as u64) | ((grow_thresh_off as u64) << 32),
        );
        assert_eq!(kwir.chain.meta_gen(), 1);
        assert!(kwir.chain.load_snapshot().unwrap().chain.is_none());

        kwir.register_chain_2(0, 64, 0);
        assert_eq!(kwir.chain.meta_gen(), 2);
        let snap = kwir.chain.load_snapshot().unwrap();
        assert!(snap.chain.is_some());
        assert_eq!(snap.chain_core_max_end, Some(xfer_off + XFER_BYTES));

        let write_u32_shared = |off: usize, val: u32| {
            let ptr = mem0.data().as_ptr().cast::<u8>().cast_mut();
            unsafe {
                ptr::write_unaligned(ptr.add(off) as *mut u32, val.to_le());
            }
        };

        // 2. Verify `bump_hot_hits` is deduplicated across a single hop that both misses L1
        //    AND patches a `TailLink` (slot B's `hot_hits` advances by 1, NOT 2!).
        let pc_a = 0x7f10_0000u64;
        let pc_b = 0x7f10_1000u64;
        let pc_stop = 0x7f10_9000u64;
        let a_imms = [1u64, pc_b];
        let b_imms = [2u64, pc_stop];
        let mk_insts = || {
            [
                wi(IrOp::GetX, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
                wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
                wi(IrOp::Add64, IrTy::I64, 0, 0, 1, NO_VAL, 0),
                wi(IrOp::SetX, IrTy::Void, 0, 2, NO_VAL, NO_VAL, 0),
                wi(IrOp::TermGoto, IrTy::Void, 0, NO_VAL, NO_VAL, NO_VAL, 1),
            ]
        };
        let insts = mk_insts();
        // Make slot B a 4-member `v2` region so it is Tier-1-eligible (`hot_hits` starts at 0).
        let b_imms0 = [2u64, pc_b + 0x10];
        let b_imms1 = [2u64, pc_b + 0x20];
        let b_imms2 = [2u64, pc_b + 0x30];
        let b_imms3 = [2u64, pc_stop];
        let wire_a = encode_kwir_v2(FLAG_RO_SEALED, &[(&a_imms, &insts, pc_a, 0x10, 2)]);
        let wire_b = encode_kwir_v2(
            FLAG_RO_SEALED,
            &[
                (&b_imms0, &insts, pc_b, 0x10, 2),
                (&b_imms1, &insts, pc_b + 0x10, 0x10, 2),
                (&b_imms2, &insts, pc_b + 0x20, 0x10, 2),
                (&b_imms3, &insts, pc_b + 0x30, 0x10, 2),
            ],
        );
        let _ = b_imms;
        let comp_a = kwir.compile_and_register_slot(90, &wire_a).unwrap();
        let _comp_b = kwir.compile_and_register_slot(91, &wire_b).unwrap();

        let xs = (((pc_b >> 2) ^ (pc_b >> 13)) as usize) & 2047;
        let xbase = cpu_off + xfer_off + xs * 32;
        let info = (91u64 << 48) | (0x805bu64 << 32) | (2u64 << 25) | 1u64;
        write_u64_shared(&mem0, xbase, pc_b);
        write_u64_shared(&mem0, xbase + 8, info);

        let f_a = kwir
            .wrap_slot_func(
                &mut store,
                mem0.clone(),
                None,
                comp_a.block,
                comp_a.tail_entry,
                Arc::clone(&comp_a.lease),
            )
            .typed::<(i64, i64, i64, i64), i64>(&store)
            .unwrap();

        let b_hits_before = kwir.slots.get().unwrap()[91]
            .hot_hits
            .load(Ordering::Relaxed);
        write_u64_shared(&mem0, x_off, 10);
        write_u64_shared(&mem0, x_off + 256, pc_a);
        write_u32_shared(cpu_off + cur_entry_off, 0);
        write_u32_shared(cpu_off + cur_slot_off, (90u32 << 16) | 0x805a);
        assert_eq!(
            f_a.call(&mut store, (x_off as i64, cpu_off as i64, 0, 100))
                .unwrap(),
            (92 << 8) | 64
        );
        assert_eq!(read_u64_shared(&mem0, x_off), 19); // 10 + 1 + 4*2
        if tier1_enabled() && tier1_hot_threshold() > 1 {
            let b_hits_after = kwir.slots.get().unwrap()[91]
                .hot_hits
                .load(Ordering::Relaxed);
            assert_eq!(
                b_hits_after,
                b_hits_before + 1,
                "single hop (L1 miss + TailLink patch) must bump hot_hits at most once"
            );
        }
    }

    #[test]
    fn wave8_enter_state_word_and_enter_ctx_cache_invalidation() {
        let mut cfg = Config::new();
        cfg.shared_memory(true);
        let engine = Engine::new(&cfg).expect("wasmtime engine");
        // Allow `mem0` growth from 6 pages (384 KiB) to 8 pages (512 KiB) so both SW D-TLB
        // registration and `mem0.grow(1)` invalidation are verified end-to-end.
        let mem0 = SharedMemory::new(&engine, MemoryType::shared(6, 8).unwrap()).expect("mem0");
        let mut store = Store::new(&engine, ());
        let kwir = KwirEngine::new();

        let x_off = 0x1000usize;
        let cpu_off = 0x2000usize;
        let cur_entry_off = 0x10usize;
        let cur_off = 0x18usize;
        let cur_slot_off = 0x20usize;
        let grow_thresh_off = 0x24usize;
        let xfer_epoch_off = 0x28usize;
        let slot_ref_off = 0x40usize;
        let xfer_off = 0x1_0000usize;

        let state_before = kwir.enter_state_word().load(Ordering::Acquire);
        kwir.register_chain_1(
            (xfer_off as u64) | ((cur_slot_off as u64) << 32),
            (cur_entry_off as u64) | ((cur_off as u64) << 32),
            (slot_ref_off as u64) | ((grow_thresh_off as u64) << 32),
        );
        kwir.register_chain_2(0, 64, 0);
        kwir.register_xfer_epoch(xfer_epoch_off as u64);
        let state_after_chain = kwir.enter_state_word().load(Ordering::Acquire);
        assert_ne!(
            state_after_chain, state_before,
            "register_chain_* / register_xfer_epoch must bump enter_state_word"
        );

        let write_u32_shared = |off: usize, val: u32| {
            let ptr = mem0.data().as_ptr().cast::<u8>().cast_mut();
            unsafe {
                ptr::write_unaligned(ptr.add(off) as *mut u32, val.to_le());
            }
        };

        let pc_a = 0x7f80_0000u64;
        let pc_b = 0x7f80_1000u64;
        let pc_stop = 0x7f80_9000u64;
        let mk_region = |start_pc: u64, delta: u64, next_pc: u64| {
            let imms = [delta, next_pc];
            let insts = [
                wi(IrOp::GetX, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
                wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
                wi(IrOp::Add64, IrTy::I64, 0, 0, 1, NO_VAL, 0),
                wi(IrOp::SetX, IrTy::Void, 0, 2, NO_VAL, NO_VAL, 0),
                wi(IrOp::TermGoto, IrTy::Void, 0, NO_VAL, NO_VAL, NO_VAL, 1),
            ];
            encode_kwir_v2(FLAG_RO_SEALED, &[(&imms, &insts, start_pc, 0x10, 2)])
        };
        let comp_a = kwir
            .compile_and_register_slot(95, &mk_region(pc_a, 3, pc_b))
            .unwrap();
        let _comp_b = kwir
            .compile_and_register_slot(96, &mk_region(pc_b, 5, pc_stop))
            .unwrap();
        assert_ne!(
            kwir.enter_state_word().load(Ordering::Acquire) & ENTER_STATE_RUNTIME_READY,
            0,
            "compiling a slot must mark ENTER_STATE_RUNTIME_READY"
        );

        let xs = (((pc_b >> 2) ^ (pc_b >> 13)) as usize) & 2047;
        let xbase = cpu_off + xfer_off + xs * 32;
        let info = (96u64 << 48) | (0x8060u64 << 32) | (2u64 << 25) | 1u64;
        write_u64_shared(&mem0, xbase, pc_b);
        write_u64_shared(&mem0, xbase + 8, info);
        write_u64_shared(&mem0, cpu_off + xfer_epoch_off, 0);

        let f_a = kwir
            .wrap_slot_func(
                &mut store,
                mem0.clone(),
                None,
                comp_a.block,
                comp_a.tail_entry,
                Arc::clone(&comp_a.lease),
            )
            .typed::<(i64, i64, i64, i64), i64>(&store)
            .unwrap();

        // 1. First call populates `ENTER_CTX_CACHE` and patches A -> B TailLink.
        write_u64_shared(&mem0, x_off, 10);
        write_u32_shared(cpu_off + cur_entry_off, 0);
        write_u32_shared(cpu_off + cur_slot_off, (95u32 << 16) | 0x805f);
        assert_eq!(
            f_a.call(&mut store, (x_off as i64, cpu_off as i64, 0, 100))
                .unwrap(),
            (98 << 8) | 64
        );
        assert_eq!(read_u64_shared(&mem0, x_off), 18); // 10 + 3 + 5

        // Verify TLS cache was populated for this engine and mem0 size.
        ENTER_CTX_CACHE.with(|cell| {
            let c = cell.borrow();
            assert_eq!(c.engine_id, kwir.engine_id);
            assert_eq!(c.data_len, 6 * 65536);
            assert_eq!(c.state_word, kwir.enter_state_word().load(Ordering::Acquire));
            assert!(c.ctx_template.tlb_r_ptr.is_null());
        });

        // 2. Clear guest `xfer` and call again: hits `ENTER_CTX_CACHE` AND native TailLink A -> B!
        write_u64_shared(&mem0, xbase, 0);
        write_u64_shared(&mem0, xbase + 8, 0);
        write_u64_shared(&mem0, x_off, 20);
        write_u32_shared(cpu_off + cur_entry_off, 0);
        write_u32_shared(cpu_off + cur_slot_off, (95u32 << 16) | 0x805f);
        assert_eq!(
            f_a.call(&mut store, (x_off as i64, cpu_off as i64, 0, 100))
                .unwrap(),
            (98 << 8) | 64
        );
        assert_eq!(read_u64_shared(&mem0, x_off), 28); // 20 + 3 + 5

        // 3. Bump guest `xfer_epoch` in `mem0` (including >28-bit value to test saturation):
        //    even with hot `ENTER_CTX_CACHE`, live `xfer_epoch` check must invalidate TailLink A -> B!
        let big_epoch = (1u64 << 30) + 7;
        write_u64_shared(&mem0, cpu_off + xfer_epoch_off, big_epoch);
        write_u64_shared(&mem0, x_off, 30);
        write_u32_shared(cpu_off + cur_entry_off, 0);
        write_u32_shared(cpu_off + cur_slot_off, (95u32 << 16) | 0x805f);
        assert_eq!(
            f_a.call(&mut store, (x_off as i64, cpu_off as i64, 0, 100))
                .unwrap(),
            (100 << 8) | 64
        );
        assert_eq!(read_u64_shared(&mem0, x_off), 33); // Stopped after A (B unlinked!)
        assert_eq!(read_u64_shared(&mem0, x_off + 256), pc_b);
        assert_eq!(kwir.last_xfer_epoch.load(Ordering::Acquire), big_epoch);
        assert_eq!(
            kwir.enter_state_word().load(Ordering::Acquire) >> ENTER_STATE_XFER_EPOCH_SHIFT,
            ENTER_STATE_XFER_EPOCH_SATURATED
        );

        // 4. `direct_fds` register/clear flips bit 3 in `enter_state_word` and updates `ENTER_CTX_CACHE`.
        assert_eq!(
            kwir.enter_state_word().load(Ordering::Acquire) & ENTER_STATE_DIRECT_FD_ACTIVE,
            0
        );
        assert!(kwir.direct_fds().register_fd(7, 1, DIRECT_FD_WRITE));
        assert_ne!(
            kwir.enter_state_word().load(Ordering::Acquire) & ENTER_STATE_DIRECT_FD_ACTIVE,
            0
        );
        write_u64_shared(&mem0, x_off, 40);
        assert_eq!(
            f_a.call(&mut store, (x_off as i64, cpu_off as i64, 0, 100))
                .unwrap(),
            (100 << 8) | 64
        );
        ENTER_CTX_CACHE.with(|cell| {
            let c = cell.borrow();
            assert_ne!(c.ctx_template.syscall_fast_fn, 0);
            assert!(c.ctx_template.syscall_host_data.is_null());
        });
        kwir.direct_fds().clear_all();
        assert_eq!(
            kwir.enter_state_word().load(Ordering::Acquire) & ENTER_STATE_DIRECT_FD_ACTIVE,
            0
        );
        write_u64_shared(&mem0, x_off, 50);
        assert_eq!(
            f_a.call(&mut store, (x_off as i64, cpu_off as i64, 0, 100))
                .unwrap(),
            (100 << 8) | 64
        );
        ENTER_CTX_CACHE.with(|cell| {
            assert_eq!(cell.borrow().ctx_template.syscall_fast_fn, 0);
        });

        // 5. `register_chain_3` / `set_no_grow` bumps `chain_meta_gen` and refreshes `ENTER_CTX_CACHE`.
        let sw_before_reg3 = kwir.enter_state_word().load(Ordering::Acquire);
        kwir.set_no_grow(true);
        assert_ne!(kwir.enter_state_word().load(Ordering::Acquire), sw_before_reg3);
        let tlb_r_off = 0x8000usize;
        let tlb_w_off = 0x8000usize;
        kwir.register_chain_3(
            (tlb_r_off as u64) | ((tlb_w_off as u64) << 32),
            1u64 | ((SW_DTLB_LEN as u64) << 32),
            0,
        );
        write_u64_shared(&mem0, x_off, 55);
        assert_eq!(
            f_a.call(&mut store, (x_off as i64, cpu_off as i64, 0, 100))
                .unwrap(),
            (100 << 8) | 64
        );
        assert_eq!(read_u64_shared(&mem0, x_off), 58);
        ENTER_CTX_CACHE.with(|cell| {
            let c = cell.borrow();
            assert!(!c.ctx_template.tlb_r_ptr.is_null());
            assert!(!c.ctx_template.tlb_w_ptr.is_null());
            assert_eq!(c.state_word, kwir.enter_state_word().load(Ordering::Acquire));
        });
        // 6. `mem0.grow(1)` updates `data_len` and refreshes `ENTER_CTX_CACHE` `mem0_safe_limit`.
        mem0.grow(1).expect("grow shared mem0");
        write_u64_shared(&mem0, x_off, 60);
        assert_eq!(
            f_a.call(&mut store, (x_off as i64, cpu_off as i64, 0, 100))
                .unwrap(),
            (100 << 8) | 64
        );
        assert_eq!(read_u64_shared(&mem0, x_off), 63);
        ENTER_CTX_CACHE.with(|cell| {
            let c = cell.borrow();
            assert_eq!(c.data_len, 7 * 65536);
            assert_eq!(c.ctx_template.mem0_safe_limit, (7 * 65536 - 16) as u64);
            assert_eq!(c.state_word, kwir.enter_state_word().load(Ordering::Acquire));
        });
    }
}
