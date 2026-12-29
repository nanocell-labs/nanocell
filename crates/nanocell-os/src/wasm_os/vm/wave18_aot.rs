// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Nanocell Labs

//! Live Wave-18 Whole-ELF AOT dispatch bridge connecting `ElfBuildIdState` + `BuildIdAotRegistry`
//! directly into `kwemu`'s hot JIT execution table (`env.table[slot]`) with zero `unkernel.wasm`
//! ABI changes.
//!
//! Architecture:
//! - Each vCPU lazily owns a dedicated `Store<AotLiveHostState>` on `vm.engine` that shares
//!   `vm.memory` (`SharedMemory`) and `hw_mmu.guest_va()` (`SharedMemory`) zero-copy.
//! - When `kw_host_jit_compile` compiles a guest block whose `"kwemu.fn"` `entry_pc` matches a
//!   lifted function in an active `ElfBuildIdState` mapping, we lazily instantiate the pack ONCE
//!   per `(vcpu, build_id, load_bias)` and install a lightweight `Func::wrap` trampoline into
//!   `env.table[slot]` (consuming 0 pooling core instances in `TaskStore`s).
//! - On every invocation `f(x, cpu, irqp, jl) -> i64`:
//!   1. Handles `cpu == 0` warm probes (`return 0`), pending IRQs (`handback op 0`), and
//!      atomic slot/SMC invalidation (`handback op 0`).
//!   2. Verifies `cpu.pgd` (`mem0[cpu + 8]`) still matches an active mapping for
//!      `(build_id, load_bias, entry_pc)` (multi-process / `fork()` / `munmap` isolation).
//!   3. Saves `entry_x30`, invokes the pre-resolved O(1) lifted function, and translates
//!      `AotExecResult`:
//!      - `Returned(x0)` -> commits `x[0] = x0`, `x[30] = entry_x30`, `pc = untag(entry_x30)`,
//!        returns `((jl.saturating_sub(1)) << 8) | KWEMU_CODE_DONE`.
//!      - `Bailout { pc, .. }` -> if `pc == entry_pc`, hands back `(jl << 8)` (op 0, zero
//!        infinite loop); else commits `pc = untag(pc)` and returns
//!        `((jl.saturating_sub(1)) << 8) | KWEMU_CODE_DONE`.
//!      - `SmcInvalidated` / trap -> marks slot invalidated if witness cleared and hands back
//!        `(jl << 8)` so `kwemu` handles faults, CoW, signals, and SMC seamlessly.

use super::*;
use wasmtime::{Extern, Func};
use crate::wasm_os::aot_pack::{
    AotExecResult, AotPackBindings, AotPackInstance, BailoutReason, KW_REGS_PC_OFF,
    KW_REGS_SP_OFF, KW_REGS_V_OFF, KW_REGS_X_OFF,
};
use crate::wasm_os::intrinsics::{self, GuestMemView, IntrinsicId, IntrinsicRegs};
use crate::wasm_os::jit::Wave18AotSlot;
use crate::wasm_os::jit::kwemu_meta::parse_fn_meta_from_wasm;

/// `kwemu/src/emu/jitcore.zig::code_done` (low 8 bits of `f(x, cpu, irqp, jl)` return word).
pub(super) const KWEMU_CODE_DONE: u64 = 64;
/// Byte offset of `uint64_t phys_base` in public `struct kw_cpu` (`include/kw_emu.h`, ABI 9).
pub(super) const KW_CPU_PHYS_BASE_OFF: usize = 0;
/// Byte offset of `uint64_t pgd` in public `struct kw_cpu` (`include/kw_emu.h`, ABI 9).
pub(super) const KW_CPU_PGD_OFF: usize = 8;
/// Byte size of `struct kw_regs` (`include/kw_emu.h`, ABI 9).
pub(super) const KW_REGS_SIZE: usize = 800;
/// Cap per-vCPU live instantiated Wave-18 packs so multi-binary workloads stay bounded.
const MAX_LIVE_AOT_INSTANCES_PER_VCPU: usize = 32;

/// Exact AArch64 `TCR_EL1.TBI0 = 1, TBI1 = 0` address untagging matching `kwemu/src/a64/common.zig`.
#[inline]
pub(super) fn untag_a64(target: u64) -> u64 {
    target & (((target << 8) as i64 >> 8) as u64)
}

/// Host state carried by each vCPU's dedicated synchronous `Store<AotLiveHostState>`.
pub(super) struct AotLiveHostState {
    limits: StoreLimits,
    pending_bailout: Option<(u64, BailoutReason)>,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct AotInstanceKey {
    build_id: String,
    load_bias: u64,
}

struct LiveAotEntry {
    instance: AotPackInstance,
    hw_mem_direct: bool,
    uses_ctx_abi: bool,
}

/// Per-vCPU lazy cache of instantiated Wave-18 Whole-ELF AOT packs on `vm.engine`.
pub(super) struct AotLiveVcpuState {
    store: Option<Store<AotLiveHostState>>,
    instances: HashMap<AotInstanceKey, LiveAotEntry>,
}

impl AotLiveVcpuState {
    pub(super) fn new() -> Self {
        Self {
            store: None,
            instances: HashMap::new(),
        }
    }

    fn ensure_store(&mut self, engine: &Engine, memory_bytes: usize) -> &mut Store<AotLiveHostState> {
        self.store.get_or_insert_with(|| {
            let limits = StoreLimitsBuilder::new()
                .memory_size(memory_bytes.saturating_add(64 << 20))
                .memories(64)
                .tables(128)
                .table_elements(65_536)
                .instances(128)
                .build();
            let mut store = Store::new(
                engine,
                AotLiveHostState {
                    limits,
                    pending_bailout: None,
                },
            );
            store.limiter(|data| &mut data.limits);
            store.set_epoch_deadline(u64::MAX);
            store
        })
    }

    /// Clear `$g_seg_valid = 0` on all cached instances matching `build_id` (if given) whose
    /// relocated RO `.text` overlaps `[va_start, va_start + len)` (or unconditionally when `len == 0`).
    pub(super) fn invalidate_va_range(
        &mut self,
        build_id: Option<&str>,
        va_start: u64,
        len: u64,
    ) -> usize {
        let Some(ref mut store) = self.store else {
            return 0;
        };
        let mut invalidated = 0usize;
        let mut drop_keys = Vec::new();
        for (key, entry) in &mut self.instances {
            if let Some(bid) = build_id
                && key.build_id != bid
            {
                continue;
            }
            let hit = if len == 0 {
                // Full mm_exit / unmap of this mapping: force-clear witness global.
                entry.instance.pack().invalidate_all();
                let _ = entry.instance.sync_witness(store);
                true
            } else {
                entry
                    .instance
                    .invalidate_va_range(store, va_start, len)
                    .unwrap_or(false)
            };
            if hit {
                invalidated += 1;
                drop_keys.push(key.clone());
            }
        }
        for key in drop_keys {
            self.instances.remove(&key);
        }
        invalidated
    }

    pub(super) fn clear(&mut self) {
        self.instances.clear();
        self.store = None;
    }
}

/// Scan the first ~64 instructions of a `kwemu`-emitted JIT Wasm block to extract
/// `jc.hw_perm_base_off` (the `i32.load offset=<off>` off `cpu = local.get 1` emitted by
/// `kwemu/src/a64/jit/emit.zig::initPtrs`). Returns `None` if the block did not load
/// `hw_perm_base` (e.g. SW-TLB or register-only block).
pub(super) fn extract_hw_perm_base_off_from_kwemu_wasm(wasm_bytes: &[u8]) -> Option<u32> {
    use wasmparser::{Operator, Parser, Payload};

    for payload in Parser::new(0).parse_all(wasm_bytes) {
        let Ok(payload) = payload else {
            return None;
        };
        if let Payload::CodeSectionEntry(body) = payload {
            let Ok(mut ops) = body.get_operators_reader() else {
                return None;
            };
            let mut cpu32_local: Option<u32> = None;
            let mut prev2: Option<u8> = None; // 1 = local.get 1, 2 = i32.wrap_i64, 3 = local.get cpu32
            let mut prev1: Option<u8> = None;
            for _ in 0..160 {
                let Ok(op) = ops.read() else {
                    break;
                };
                match op {
                    Operator::LocalGet { local_index: 1 } => {
                        prev2 = prev1;
                        prev1 = Some(1);
                    }
                    Operator::I32WrapI64 => {
                        prev2 = prev1;
                        prev1 = Some(2);
                    }
                    Operator::LocalSet { local_index } | Operator::LocalTee { local_index } => {
                        if prev2 == Some(1) && prev1 == Some(2) && cpu32_local.is_none() {
                            cpu32_local = Some(local_index);
                        }
                        prev2 = prev1;
                        prev1 = None;
                    }
                    Operator::LocalGet { local_index }
                        if cpu32_local == Some(local_index) =>
                    {
                        prev2 = prev1;
                        prev1 = Some(3);
                    }
                    Operator::I32Load { memarg }
                        if matches!(memarg.target, wasmparser::MemArgTarget::Memory(0))
                            && memarg.offset >= 0x1000
                            && memarg.offset <= u64::from(u32::MAX) =>
                    {
                        if prev1 == Some(3)
                            && matches!(
                                ops.read(),
                                Ok(Operator::LocalSet { .. } | Operator::LocalTee { .. })
                            )
                        {
                            return Some(memarg.offset as u32);
                        }
                        prev2 = prev1;
                        prev1 = None;
                    }
                    _ => {
                        prev2 = prev1;
                        prev1 = None;
                    }
                }
            }
            // Only inspect the primary exported entry function `f`.
            break;
        }
    }
    None
}

impl VmState {
    /// Attempt to satisfy a `kw_host_jit_compile(ptr, len, slot, flags)` request by binding
    /// `slot` directly to a host-native kernel registered in [`intrinsics::NativeIntrinsicRegistry`]
    /// matching `(build_id, entry_pc - load_bias)` (0 Wasm module instantiations, 0 `JitBudget`
    /// core instances). Works even when no `.aot` Wasm pack exists for that `build_id`.
    pub(super) fn try_install_native_intrinsic_slot(
        self: &Arc<Self>,
        caller: &mut Caller<'_, TaskStore>,
        cpu_id: usize,
        wasm_bytes: &[u8],
        slot: u32,
    ) -> Option<i32> {
        // Lazily discover `hw_perm_base_off` from `kwemu`'s own emitted JIT Wasm once per VM.
        if self.hw_perm_base_off.load(Ordering::Relaxed) == 0
            && let Some(off) = extract_hw_perm_base_off_from_kwemu_wasm(wasm_bytes)
        {
            self.hw_perm_base_off.store(off, Ordering::Release);
        }

        if !self.host_ext_cfg.elf_buildid_enabled || !self.elf_buildid.native_intrinsics_enabled() {
            return None;
        }

        let fn_meta = parse_fn_meta_from_wasm(wasm_bytes).ok().flatten()?;
        let entry_pc = fn_meta.entry_pc;
        if entry_pc == 0 {
            return None;
        }

        let matched = self.elf_buildid.find_intrinsic_mapping_for_pc(entry_pc)?;
        let build_id_bytes = matched.build_id_bytes;
        let load_bias = matched.load_bias;
        let intrinsic_id = matched.intrinsic_id;

        let weak_vm = Arc::downgrade(self);
        let slot_invalidated = Arc::new(AtomicBool::new(false));
        let slot_invalidated_cb = Arc::clone(&slot_invalidated);
        let handler: Arc<dyn Fn(i64, i64, i64, i64) -> i64 + Send + Sync> = Arc::new(
            move |x: i64, cpu: i64, irqp: i64, jl: i64| -> i64 {
                if cpu == 0 {
                    return 0;
                }
                let handback = ((jl as u64) << 8) as i64;
                if slot_invalidated_cb.load(Ordering::Acquire) {
                    return handback;
                }
                let Some(vm) = weak_vm.upgrade() else {
                    return handback;
                };
                vm.exec_native_intrinsic_call(
                    cpu_id,
                    build_id_bytes,
                    load_bias,
                    entry_pc,
                    intrinsic_id,
                    &slot_invalidated_cb,
                    x,
                    cpu,
                    irqp,
                    jl,
                )
            },
        );

        let binding = Arc::new(Wave18AotSlot {
            build_id: matched.build_id_hex,
            entry_pc,
            invalidated: slot_invalidated,
            handler,
        });

        let mut task_jit = std::mem::take(&mut caller.data_mut().jit);
        let install_res =
            self.cpus[cpu_id]
                .jit
                .install_wave18_slot(&mut *caller, &mut task_jit, slot, binding);
        caller.data_mut().jit = task_jit;

        if install_res.is_ok() {
            self.elf_buildid.record_intrinsic_slot_installed();
            Some(0)
        } else {
            None
        }
    }

    /// Execute one live direct call into a host-native [`IntrinsicId`] kernel from `kwemu`'s
    /// `env.table[slot]`. On any unmapped/RO fault, cap violation, or PGD mismatch, leaves
    /// guest state completely untouched and returns `(jl << 8)` (handback `op=0`).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn exec_native_intrinsic_call(
        &self,
        cpu_id: usize,
        build_id_bytes: [u8; 32],
        load_bias: u64,
        entry_pc: u64,
        intrinsic_id: IntrinsicId,
        slot_invalidated: &AtomicBool,
        x: i64,
        cpu: i64,
        irqp: i64,
        jl: i64,
    ) -> i64 {
        let jl_u = jl as u64;
        let handback = (jl_u << 8) as i64;

        if !self.host_ext_cfg.elf_buildid_enabled
            || !self.elf_buildid.native_intrinsics_enabled()
            || self.exited.load(Ordering::Acquire)
            || slot_invalidated.load(Ordering::Acquire)
        {
            return handback;
        }

        let accessible = self.host_accessible_memory_bytes();
        let Ok(x_u) = usize::try_from(x) else {
            return handback;
        };
        let Ok(cpu_u) = usize::try_from(cpu) else {
            return handback;
        };
        if x_u.checked_add(KW_REGS_SIZE).is_none_or(|e| e > accessible)
            || cpu_u.checked_add(16).is_none_or(|e| e > accessible)
        {
            return handback;
        }

        // Respect pending guest interrupts immediately before executing host kernel.
        if irqp > 0
            && let Ok(irqp_u) = usize::try_from(irqp)
            && irqp_u.checked_add(4).is_some_and(|e| e <= accessible)
            && self.mem_read_u32(irqp_u) != 0
        {
            return handback;
        }

        // Defense-in-depth: confirm `regs.pc` matches `entry_pc` (prevents accidental
        // execution if an older kernel ever re-enters a shared slot at a non-entry member PC).
        let live_pc = untag_a64(self.mem_read_u64(x_u + KW_REGS_PC_OFF));
        if live_pc != untag_a64(entry_pc) {
            return handback;
        }

        // Multi-process / `fork()` / `munmap` isolation guard (~5 ns).
        let live_pgd = self.mem_read_u64(cpu_u + KW_CPU_PGD_OFF);
        if !self.elf_buildid.is_intrinsic_mapping_active_for_pgd(
            live_pgd,
            build_id_bytes,
            load_bias,
            entry_pc,
        ) {
            self.elf_buildid.record_intrinsic_bailout();
            return handback;
        }

        let phys_base = self.mem_read_u64(cpu_u + KW_CPU_PHYS_BASE_OFF);
        let hw_perm_off = self.hw_perm_base_off.load(Ordering::Acquire) as usize;
        let hw_perm_base: usize = if hw_perm_off != 0
            && cpu_u
                .checked_add(hw_perm_off)
                .and_then(|a| a.checked_add(4))
                .is_some_and(|e| e <= accessible)
        {
            let cand = self.mem_read_u32(cpu_u + hw_perm_off) as usize;
            if cand >= 0x10000
                && cand
                    .checked_add(intrinsics::HW_PERM_TABLE_LEN)
                    .is_some_and(|e| e <= accessible)
            {
                cand
            } else {
                0
            }
        } else {
            0
        };

        let mut regs = IntrinsicRegs::default();
        for (i, slot_r) in regs.x.iter_mut().enumerate() {
            *slot_r = self.mem_read_u64(x_u + KW_REGS_X_OFF + i * 8);
        }
        regs.v_lo[0] = self.mem_read_u64(x_u + KW_REGS_V_OFF);
        regs.v_lo[1] = self.mem_read_u64(x_u + KW_REGS_V_OFF + 16);
        let entry_x30 = self.mem_read_u64(x_u + KW_REGS_X_OFF + 30 * 8);

        let mem0_full = shared_mem_as_atomic_u8(self.memory.data());
        let mem0 = &mem0_full[..accessible.min(mem0_full.len())];
        let guest_va = self.cpus[cpu_id]
            .hw_mmu
            .as_ref()
            .filter(|m| m.is_ready())
            .map(|m| shared_mem_as_atomic_u8(m.guest_va().data()));
        let mem_view = GuestMemView::new(mem0, guest_va, hw_perm_base, phys_base, live_pgd);

        self.elf_buildid.record_intrinsic_call();
        match intrinsics::dispatch_intrinsic(intrinsic_id, &mut regs, &mem_view) {
            Ok(ret_val) => {
                self.mem_write_u64(x_u + KW_REGS_X_OFF, ret_val);
                if regs.wrote_v0 {
                    self.mem_write_u64(x_u + KW_REGS_V_OFF, regs.v_lo[0]);
                }
                self.mem_write_u64(x_u + KW_REGS_X_OFF + 30 * 8, entry_x30);
                self.mem_write_u64(x_u + KW_REGS_PC_OFF, untag_a64(entry_x30));
                self.elf_buildid.record_intrinsic_return();
                let jl_left = jl_u.saturating_sub(1);
                ((jl_left << 8) | KWEMU_CODE_DONE) as i64
            }
            Err(_) => {
                self.elf_buildid.record_intrinsic_bailout();
                handback
            }
        }
    }

    /// Attempt to satisfy a `kw_host_jit_compile(ptr, len, slot, flags)` request by binding
    /// `slot` directly to a pre-lifted Wave-18 Whole-ELF AOT function matching the block's
    /// `"kwemu.fn"` `entry_pc`.
    ///
    /// Returns `Some(0)` when installed into `env.table[slot]`, or `None` to fall back
    /// transparently to `kwemu`'s dynamic JIT compiler.
    pub(super) fn try_install_wave18_aot_slot(
        self: &Arc<Self>,
        caller: &mut Caller<'_, TaskStore>,
        cpu_id: usize,
        wasm_bytes: &[u8],
        slot: u32,
    ) -> Option<i32> {
        // Lazily discover `hw_perm_base_off` from `kwemu`'s own emitted JIT Wasm once per VM.
        if self.hw_perm_base_off.load(Ordering::Relaxed) == 0
            && let Some(off) = extract_hw_perm_base_off_from_kwemu_wasm(wasm_bytes)
        {
            self.hw_perm_base_off.store(off, Ordering::Release);
        }

        if !self.host_ext_cfg.wave18_aot_enabled || !self.elf_buildid.has_matched_packs() {
            return None;
        }

        // Extract `entry_pc` from `"kwemu.fn"` custom section.
        let fn_meta = parse_fn_meta_from_wasm(wasm_bytes).ok().flatten()?;
        let entry_pc = fn_meta.entry_pc;
        if entry_pc == 0 {
            return None;
        }

        // Look up an active `ElfBuildIdState` mapping containing `entry_pc` whose pack lifts it.
        let matched = self.elf_buildid.find_matched_mapping_for_pc(entry_pc)?;
        let pack = matched.pack;
        let load_bias = matched.load_bias;
        let build_id = matched.build_id;
        let export_name = matched.export_name;

        let hw_mem_direct = pack.manifest().stats.hw_mem_direct;
        // For `--safe-mem` (`hw_mem_direct == false`), the lifted function dereferences
        // `perm_base` in `mem 0`; wait until `hw_perm_base_off` is known.
        if !hw_mem_direct && self.hw_perm_base_off.load(Ordering::Acquire) == 0 {
            return None;
        }

        // Prepare (or hit cached) `SharedMemory`-normalized Module for `self.engine`.
        let shared_mod = pack.prepare_shared_live_module(&self.engine).ok().flatten()?;
        if !shared_mod.is_export_live_dispatch_safe(&export_name, hw_mem_direct) {
            return None;
        }

        let guest_va = self.cpus[cpu_id]
            .hw_mmu
            .as_ref()
            .filter(|m| m.is_ready())
            .map(|m| m.guest_va().clone());
        if (shared_mod.analysis.requires_guest_va || shared_mod.analysis.requires_rodata)
            && guest_va.is_none()
        {
            return None;
        }

        // Lazily instantiate `AotPackInstance` ONCE per `(vcpu, build_id, load_bias)`.
        let inst_key = AotInstanceKey {
            build_id: build_id.clone(),
            load_bias,
        };
        {
            let mut aot_live = lock_or_recover(&self.cpus[cpu_id].aot_live);
            let need_init = match aot_live.instances.get(&inst_key) {
                Some(existing) => !existing.instance.is_valid_fast(),
                None => true,
            };
            if need_init {
                if aot_live.instances.len() >= MAX_LIVE_AOT_INSTANCES_PER_VCPU
                    && let Some(evict_key) = aot_live.instances.keys().next().cloned()
                {
                    aot_live.instances.remove(&evict_key);
                }
                let store = aot_live.ensure_store(&self.engine, self.memory_bytes);
                let mut bindings = AotPackBindings::new_shared(self.memory.clone())
                    .with_elf_base(load_bias);
                if let Some(ref gv) = guest_va {
                    bindings = bindings.with_shared_guest_va(gv.clone());
                    if shared_mod.analysis.requires_rodata {
                        bindings = bindings.with_shared_rodata(gv.clone());
                    }
                }
                // Bind optional standard math imports (`env.cos`, `env.sin`).
                let cos_fn = Func::wrap(&mut *store, |x: f64| x.cos());
                let sin_fn = Func::wrap(&mut *store, |x: f64| x.sin());
                bindings = bindings
                    .with_import("env", "cos", Extern::Func(cos_fn))
                    .with_import("env", "sin", Extern::Func(sin_fn));

                // Bind v2 host helpers:
                // - `--safe-mem` (`!hw_mem_direct`): pure multi-value bailout stubs (0 trap allocs).
                // - `hw_mem_direct`: trapping helpers that stash `(pc, reason)` so even unexpected
                //   calls unwind immediately back to `exec_wave18_aot_call`.
                if !hw_mem_direct {
                    bindings = bindings.with_bailout_host_stubs(store);
                } else {
                    let dispatch_fn = Func::wrap(
                        &mut *store,
                        |mut c: Caller<'_, AotLiveHostState>,
                         target_pc: i64,
                         _rp: i32,
                         _pb: i32|
                         -> Result<i32> {
                            c.data_mut().pending_bailout =
                                Some((target_pc as u64, BailoutReason::IndirectBranch));
                            Err(format_err!("kw_aot_bailout"))
                        },
                    );
                    let svc_fn = Func::wrap(
                        &mut *store,
                        |mut c: Caller<'_, AotLiveHostState>,
                         pc: i64,
                         _rp: i32,
                         _pb: i32|
                         -> Result<i32> {
                            c.data_mut().pending_bailout =
                                Some((pc as u64, BailoutReason::Svc));
                            Err(format_err!("kw_aot_bailout"))
                        },
                    );
                    let step_fn = Func::wrap(
                        &mut *store,
                        |mut c: Caller<'_, AotLiveHostState>,
                         pc: i64,
                         _rp: i32,
                         _pb: i32|
                         -> Result<i32> {
                            c.data_mut().pending_bailout =
                                Some((pc as u64, BailoutReason::UnliftedInsn));
                            Err(format_err!("kw_aot_bailout"))
                        },
                    );
                    bindings = bindings
                        .with_dispatch_call(dispatch_fn)
                        .with_handle_svc(svc_fn)
                        .with_step_fallback(step_fn);
                }

                let inst = pack
                    .instantiate_module_with_bindings(store, &shared_mod.module, &bindings)
                    .ok()?;
                let uses_ctx_abi = inst.lookup_pc_v2(entry_pc).is_none()
                    && inst.lookup_pc_reg_abi(entry_pc).is_none()
                    && (inst.lookup_pc_ctx_mv(entry_pc).is_some()
                        || inst.lookup_pc_ctx(entry_pc).is_some());
                aot_live.instances.insert(
                    inst_key.clone(),
                    LiveAotEntry {
                        instance: inst,
                        hw_mem_direct,
                        uses_ctx_abi,
                    },
                );
            }
            // Confirm `entry_pc` is actually pre-resolved & callable in the live instance.
            let entry = aot_live.instances.get(&inst_key)?;
            let callable = entry.instance.lookup_pc_v2(entry_pc).is_some()
                || entry.instance.lookup_pc_reg_abi(entry_pc).is_some()
                || entry.instance.lookup_pc_ctx_mv(entry_pc).is_some()
                || entry.instance.lookup_pc_ctx(entry_pc).is_some();
            if !callable {
                return None;
            }
        }

        // Build `Wave18AotSlot` holding a `Weak<VmState>` (zero Arc reference cycles!).
        let weak_vm = Arc::downgrade(self);
        let slot_invalidated = Arc::new(AtomicBool::new(false));
        let slot_invalidated_cb = Arc::clone(&slot_invalidated);
        let bid_cb = build_id.clone();
        let handler: Arc<dyn Fn(i64, i64, i64, i64) -> i64 + Send + Sync> = Arc::new(
            move |x: i64, cpu: i64, irqp: i64, jl: i64| -> i64 {
                if cpu == 0 {
                    return 0;
                }
                let handback = ((jl as u64) << 8) as i64;
                if slot_invalidated_cb.load(Ordering::Acquire) {
                    return handback;
                }
                let Some(vm) = weak_vm.upgrade() else {
                    return handback;
                };
                vm.exec_wave18_aot_call(
                    cpu_id,
                    &bid_cb,
                    load_bias,
                    entry_pc,
                    &slot_invalidated_cb,
                    x,
                    cpu,
                    irqp,
                    jl,
                )
            },
        );

        let binding = Arc::new(Wave18AotSlot {
            build_id,
            entry_pc,
            invalidated: slot_invalidated,
            handler,
        });

        let mut task_jit = std::mem::take(&mut caller.data_mut().jit);
        let install_res =
            self.cpus[cpu_id]
                .jit
                .install_wave18_slot(&mut *caller, &mut task_jit, slot, binding);
        caller.data_mut().jit = task_jit;

        if install_res.is_ok() {
            self.elf_buildid.record_live_slot_installed();
            Some(0)
        } else {
            None
        }
    }

    /// Execute one live call into a Wave-18 Whole-ELF AOT function from `kwemu`'s `env.table`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn exec_wave18_aot_call(
        &self,
        cpu_id: usize,
        build_id: &str,
        load_bias: u64,
        entry_pc: u64,
        slot_invalidated: &AtomicBool,
        x: i64,
        cpu: i64,
        irqp: i64,
        jl: i64,
    ) -> i64 {
        let jl_u = jl as u64;
        let handback = (jl_u << 8) as i64;

        if !self.host_ext_cfg.wave18_aot_enabled
            || self.exited.load(Ordering::Acquire)
            || slot_invalidated.load(Ordering::Acquire)
        {
            return handback;
        }

        let accessible = self.host_accessible_memory_bytes();
        let Ok(x_u) = usize::try_from(x) else {
            return handback;
        };
        let Ok(cpu_u) = usize::try_from(cpu) else {
            return handback;
        };
        if x_u.checked_add(KW_REGS_SIZE).is_none_or(|e| e > accessible)
            || cpu_u.checked_add(16).is_none_or(|e| e > accessible)
        {
            return handback;
        }

        // Respect pending guest interrupts immediately before entering AOT code.
        if irqp > 0
            && let Ok(irqp_u) = usize::try_from(irqp)
            && irqp_u.checked_add(4).is_some_and(|e| e <= accessible)
            && self.mem_read_u32(irqp_u) != 0
        {
            return handback;
        }

        // Verify the currently running process's `cpu.pgd` owns an active, non-invalidated
        // mapping for `(build_id, load_bias)` covering `entry_pc`!
        let live_pgd = self.mem_read_u64(cpu_u + KW_CPU_PGD_OFF);
        if !self
            .elf_buildid
            .is_mapping_active_for_pgd(live_pgd, build_id, load_bias, entry_pc)
        {
            return handback;
        }

        let regs_ptr = x_u as i32;
        let hw_perm_off = self.hw_perm_base_off.load(Ordering::Acquire) as usize;
        let perm_base: i32 = if hw_perm_off != 0
            && cpu_u
                .checked_add(hw_perm_off)
                .and_then(|a| a.checked_add(4))
                .is_some_and(|e| e <= accessible)
        {
            self.mem_read_u32(cpu_u + hw_perm_off) as i32
        } else {
            0
        };

        // Snapshot `x0..x7`, `sp`, and caller return address `entry_x30` BEFORE entering Wasm.
        let mut regs = [0i64; 8];
        for (i, slot_r) in regs.iter_mut().enumerate() {
            *slot_r = self.mem_read_u64(x_u + KW_REGS_X_OFF + i * 8) as i64;
        }
        let sp = self.mem_read_u64(x_u + KW_REGS_SP_OFF) as i64;
        let entry_x30 = self.mem_read_u64(x_u + KW_REGS_X_OFF + 30 * 8);

        let key = AotInstanceKey {
            build_id: build_id.to_string(),
            load_bias,
        };
        let mut aot_live = lock_or_recover(&self.cpus[cpu_id].aot_live);
        let AotLiveVcpuState { store, instances } = &mut *aot_live;
        let Some(store) = store.as_mut() else {
            return handback;
        };
        let Some(entry) = instances.get_mut(&key) else {
            return handback;
        };

        if !entry.hw_mem_direct && perm_base == 0 {
            return handback;
        }

        // For `hw_mem_direct`: if `call_v2_at_pc` traps on an unmapped `guest_va` page
        // (e.g. a fragmented 4 KiB Linux page inside a 16 KiB Apple Silicon granule), we catch
        // the trap cleanly below and hand back op 0 to `kwemu`.
        store.data_mut().pending_bailout = None;
        self.elf_buildid.record_live_call();

        let call_res = if entry.uses_ctx_abi {
            entry
                .instance
                .call_ctx_at_pc(store, entry_pc, regs_ptr, perm_base)
        } else {
            entry
                .instance
                .call_v2_at_pc(store, entry_pc, regs, sp, regs_ptr, perm_base)
        };

        // Check `pending_bailout` first (set by trapping host helpers in `hw_mem_direct` mode).
        let exec_res = if let Some((bail_pc, reason)) = store.data_mut().pending_bailout.take() {
            AotExecResult::Bailout {
                pc: bail_pc,
                reason,
            }
        } else {
            match call_res {
                Ok(Some(res)) => res,
                Ok(None) => return handback,
                Err(_) => {
                    // Wasm trap (`MemoryOutOfBounds` on unmapped/fragmented `guest_va` page such as
                    // a 4 KiB Linux page inside a 16 KiB Apple Silicon granule, or `Unreachable`
                    // on a missing `hw_perm[]` entry): immediately deopt this slot so `kwemu`
                    // handles it cleanly with zero repeated trap overhead!
                    self.elf_buildid.record_live_bailout();
                    slot_invalidated.store(true, Ordering::Release);
                    return handback;
                }
            }
        };

        match exec_res {
            AotExecResult::Returned(x0) => {
                self.mem_write_u64(x_u + KW_REGS_X_OFF, x0);
                self.mem_write_u64(x_u + KW_REGS_X_OFF + 30 * 8, entry_x30);
                self.mem_write_u64(x_u + KW_REGS_PC_OFF, untag_a64(entry_x30));
                self.elf_buildid.record_live_return();
                let jl_left = jl_u.saturating_sub(1);
                ((jl_left << 8) | KWEMU_CODE_DONE) as i64
            }
            AotExecResult::Bailout { pc, reason: _ } => {
                self.elf_buildid.record_live_bailout();
                let target_pc = untag_a64(pc);
                if target_pc == 0 || target_pc == untag_a64(entry_pc) {
                    // Bailout at function entry: hand back op 0 so `kwemu` interprets `entry_pc`
                    // directly instead of re-entering this compiled slot in a loop.
                    handback
                } else {
                    self.mem_write_u64(x_u + KW_REGS_PC_OFF, target_pc);
                    let jl_left = jl_u.saturating_sub(1);
                    ((jl_left << 8) | KWEMU_CODE_DONE) as i64
                }
            }
            AotExecResult::SmcInvalidated => {
                self.elf_buildid.record_live_bailout();
                slot_invalidated.store(true, Ordering::Release);
                handback
            }
        }
    }

    /// Invalidate live Wave-18 AOT instances (`$g_seg_valid = 0`) and JIT table slots across
    /// every vCPU on `KWACCEL_OP_ELF_UNMAP_NOTIFY` / `mprotect(PROT_WRITE)`.
    ///
    /// Note: Normal process exit (`KW_ELF_EV_MM_EXIT`) removes `ev.mm_pgd` from
    /// `ElfBuildIdState::mappings` (so `is_mapping_active_for_pgd` immediately rejects the exited
    /// address space), while preserving the compiled `AotPackInstance` and JIT table slots so
    /// subsequent invocations of the same ELF hit Wave-18 Live AOT immediately with zero warmup!
    pub(super) fn invalidate_wave18_on_unmap(&self, ev: &KwElfNotifyEvent) {
        if ev.event_kind == accel::KW_ELF_EV_MM_EXIT {
            return;
        }
        let va_start = ev.text_start;
        let len = ev.text_len;
        if len == 0 {
            return;
        }
        for cpu in &self.cpus {
            let _ = lock_or_recover(&cpu.aot_live).invalidate_va_range(None, va_start, len);
            let _ = cpu.jit.invalidate_wave18_slots(None, va_start, len);
        }
    }

    pub(super) fn clear_wave18_on_snapshot_restore(&self) {
        for cpu in &self.cpus {
            lock_or_recover(&cpu.aot_live).clear();
            let _ = cpu.jit.invalidate_wave18_slots(None, 0, 0);
        }
    }
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn wave18_intrinsic_test_harness(
    reg: Arc<intrinsics::NativeIntrinsicRegistry>,
    map_ev: KwElfNotifyEvent,
    unmap_ev: KwElfNotifyEvent,
    pgd_a: u64,
    pgd_b: u64,
    sha_block: &[u8],
    crc_block: &[u8],
    regs_x_off: usize,
    regs_pc_off: usize,
) {
    use wasm_encoder::{
        CodeSection, EntityType, ExportKind, ExportSection, Function, FunctionSection,
        ImportSection, Instruction, MemoryType as EncMemoryType, Module as EncModule, RefType,
        TableSection, TableType, TypeSection, ValType,
    };

    // Build minimal harness module importing `env.memory` + `unkernel.kw_host_jit_compile`
    // and exporting `__indirect_function_table`, `do_compile`, `call_slot`.
    let harness_wasm = {
        let mut m = EncModule::new();
        let mut types = TypeSection::new();
        // type 0: kw_host_jit_compile(i64, i64, i32, i32) -> i32
        types
            .ty()
            .function([ValType::I64, ValType::I64, ValType::I32, ValType::I32], [ValType::I32]);
        // type 1: jit slot f(i64, i64, i64, i64) -> i64
        types
            .ty()
            .function([ValType::I64, ValType::I64, ValType::I64, ValType::I64], [ValType::I64]);
        // type 2: call_slot(i32, i64, i64, i64, i64) -> i64
        types.ty().function(
            [ValType::I32, ValType::I64, ValType::I64, ValType::I64, ValType::I64],
            [ValType::I64],
        );
        m.section(&types);

        let mut imports = ImportSection::new();
        imports.import(
            "env",
            "memory",
            EntityType::Memory(EncMemoryType {
                minimum: 32,
                maximum: Some(32),
                memory64: false,
                shared: true,
                page_size_log2: None,
            }),
        );
        imports.import("unkernel", "kw_host_jit_compile", EntityType::Function(0));
        m.section(&imports);

        let mut funcs = FunctionSection::new();
        funcs.function(0); // func 1: do_compile
        funcs.function(2); // func 2: call_slot
        m.section(&funcs);

        let mut tables = TableSection::new();
        tables.table(TableType {
            element_type: RefType::FUNCREF,
            minimum: 16,
            maximum: None,
            table64: false,
            shared: false,
        });
        m.section(&tables);

        let mut exports = ExportSection::new();
        exports.export("__indirect_function_table", ExportKind::Table, 0);
        exports.export("do_compile", ExportKind::Func, 1);
        exports.export("call_slot", ExportKind::Func, 2);
        m.section(&exports);

        let mut code = CodeSection::new();
        let mut f_compile = Function::new([]);
        for i in 0..4 {
            f_compile.instruction(&Instruction::LocalGet(i));
        }
        f_compile.instruction(&Instruction::Call(0));
        f_compile.instruction(&Instruction::End);
        code.function(&f_compile);

        let mut f_call = Function::new([]);
        f_call.instruction(&Instruction::LocalGet(1));
        f_call.instruction(&Instruction::LocalGet(2));
        f_call.instruction(&Instruction::LocalGet(3));
        f_call.instruction(&Instruction::LocalGet(4));
        f_call.instruction(&Instruction::LocalGet(0));
        f_call.instruction(&Instruction::CallIndirect {
            type_index: 1,
            table_index: 0,
        });
        f_call.instruction(&Instruction::End);
        code.function(&f_call);
        m.section(&code);
        m.finish()
    };

    let engine = Engine::new(&base_vm_config()).unwrap();
    let harness_mod = Module::new(&engine, &harness_wasm).unwrap();
    let memory_bytes = 2 * 1024 * 1024;
    let memory = SharedMemory::new(
        &engine,
        MemoryType::shared((memory_bytes / 65_536) as u32, (memory_bytes / 65_536) as u32).unwrap(),
    )
    .unwrap();
    let jit_budget = Arc::new(Mutex::new(JitBudget::default()));
    let (workers_tx, workers_rx) = mpsc::channel();
    let elf_state = ElfBuildIdState::new(None);
    elf_state.set_intrinsic_registry(Some(reg));
    elf_state.set_native_intrinsics_enabled(true);

    let vm = Arc::new(VmState {
        engine: engine.clone(),
        module: harness_mod.clone(),
        stack_switch_mode: StackSwitchMode::HostTaskFiberFallback,
        single_store_cont_active: AtomicBool::new(false),
        sync_task_async_calls: AtomicU64::new(0),
        smp_migration_contract: Arc::new(SmpContinuationMigrationContract::new(1)),
        instance_pre: OnceLock::new(),
        mutable_global_names: OnceLock::new(),
        dax: VmDaxState::new(memory_bytes, None, HashMap::new()),
        memory,
        memory_bytes,
        mem0_backing: None,
        mem0_file_backed_cow: AtomicBool::new(false),
        up_unguarded_init: false,
        up_mem_initialized: AtomicBool::new(true),
        up_reinit_lock: RwLock::new(()),
        boot_instant: Instant::now(),
        monotonic_offset_ns: AtomicU64::new(0),
        last_irq_ns: AtomicU64::new(0),
        irq_spin_hits: AtomicU64::new(0),
        irq_sleep_waits: AtomicU64::new(0),
        discard_ops: AtomicU64::new(0),
        reclaimed_guest_bytes: AtomicU64::new(0),
        args: Vec::new(),
        initrd: Arc::new(Vec::new()),
        disks: Vec::new(),
        irq_addr: AtomicUsize::new(0),
        kernel_end: AtomicUsize::new(0),
        fingerprint: Mutex::new(String::new()),
        jit_budget: Arc::clone(&jit_budget),
        cpus: vec![Vcpu {
            started: AtomicBool::new(true),
            jit: SharedJitState::with_budget(true, Arc::clone(&jit_budget)),
            hw_mmu: None,
            aot_live: Mutex::new(AotLiveVcpuState::new()),
            wait_addr: AtomicU64::new(NO_WAIT),
            wait_native: AtomicBool::new(false),
            last_monotonic_ns: AtomicU64::new(0),
            stores_created: AtomicUsize::new(0),
        }],
        open_files: Mutex::new(HashMap::new()),
        accel: AccelHost::new(),
        host_ext_cfg: HostExtConfig {
            io_ring_enabled: false,
            elf_buildid_enabled: true,
            wave18_aot_enabled: true,
            dax_ro_mode: DaxRoMode::Disabled,
        },
        io_rings: Mutex::new(HashMap::new()),
        io_ring_blk: IoRingBlockAdapter::new(Vec::new()),
        io_ring_vsock: OnceLock::new(),
        io_ring_kicks: AtomicU64::new(0),
        io_ring_irqs_raised: AtomicU64::new(0),
        io_ring_net_drained: AtomicU64::new(0),
        elf_buildid: elf_state,
        hw_perm_base_off: AtomicU32::new(0),
        vsock: OnceLock::new(),
        net: OnceLock::new(),
        snapshot_waiter: Mutex::new(None),
        vcpu_pool: Arc::clone(global_vcpu_pool()),
        vcpu_handles: Mutex::new(Vec::new()),
        workers: Mutex::new(Some(Arc::new(workers_tx))),
        workers_done: Mutex::new(workers_rx),
        exited: AtomicBool::new(false),
        stopped: AtomicBool::new(false),
    });

    // Notify ELF_MAP_NOTIFY (with NO .aot pack present!).
    vm.on_elf_map_notify(&map_ev).unwrap();
    assert_eq!(vm.elf_buildid.aot_pack_hits.load(Ordering::Relaxed), 0);

    // Populate Sv48 4-level page tables in mem0 for `pgd_a` (phys_base = 0):
    //   VA 0x20000 -> PA 0x20000 (RW data input/output)
    //   VA 0x21000 -> PA 0x21000 (RO page for rejection test)
    let l3_pa = pgd_a; // 0x10000
    let l2_pa = 0x11000u64;
    let l1_pa = 0x12000u64;
    let l0_pa = 0x13000u64;
    let rw_pa = 0x20000u64;
    let ro_pa = 0x21000u64;
    let pte_ptr = |pa: u64| 1u64 | ((pa >> 12) << 10);
    let pte_leaf = |pa: u64, flags: u64| 1u64 | (1u64 << 4) | flags | ((pa >> 12) << 10);
    vm.mem_write_u64(l3_pa as usize, pte_ptr(l2_pa));
    vm.mem_write_u64(l2_pa as usize, pte_ptr(l1_pa));
    vm.mem_write_u64(l1_pa as usize, pte_ptr(l0_pa));
    // vpn 0x20 (VA 0x20000): R|W|A|D
    vm.mem_write_u64(l0_pa as usize + 0x20 * 8, pte_leaf(rw_pa, 0x02 | 0x04 | 0x40 | 0x80));
    // vpn 0x21 (VA 0x21000): R|A (read-only!)
    vm.mem_write_u64(l0_pa as usize + 0x21 * 8, pte_leaf(ro_pa, 0x02 | 0x40));

    let mut store = Store::new(
        &engine,
        TaskStore {
            vm: Arc::clone(&vm),
            cpu_id: 0,
            globals: None,
            init_flag_val: 0,
            jit: TaskJitState::with_budget(Arc::clone(&vm.jit_budget)),
            limits: StoreLimitsBuilder::new().build(),
        },
    );
    store.set_epoch_deadline(u64::MAX);
    let linker = build_linker(&vm, &store).unwrap();
    let pre = linker.instantiate_pre(&harness_mod).unwrap();
    let inst = block_on_ready(pre.instantiate_async(&mut store)).unwrap();
    store.data_mut().jit.table = inst.get_table(&mut store, "__indirect_function_table");

    let do_compile = inst
        .get_typed_func::<(i64, i64, i32, i32), i32>(&mut store, "do_compile")
        .unwrap();
    let call_slot = inst
        .get_typed_func::<(i32, i64, i64, i64, i64), i64>(&mut store, "call_slot")
        .unwrap();

    let regs_off = 0x1000usize;
    let cpu_off = 0x2000usize;
    let irqp_off = 0x1800usize;
    let block_buf_off = 0x8000usize;
    vm.mem_write_u64(cpu_off, 0); // phys_base = 0
    vm.mem_write_u64(cpu_off + 8, pgd_a);
    vm.mem_write_u32(irqp_off, 0);

    // Install slot 0 (`Sha256OneShot`) and slot 1 (`Crc32Ieee`) with 0 Wasm instantiation!
    for (slot_idx, block) in [(0i32, sha_block), (1, crc_block)] {
        vm.mem_write(block_buf_off, block);
        let rc = block_on_ready(do_compile.call_async(
            &mut store,
            (block_buf_off as i64, block.len() as i64, slot_idx, 0),
        ))
        .unwrap();
        assert_eq!(rc, 0);
    }
    assert_eq!(vm.elf_buildid.intrinsic_slots_installed.load(Ordering::Relaxed), 2);
    assert_eq!(vm.cpus[0].jit.snapshot().tier0_compiled, 0);
    assert_eq!(vm.cpus[0].jit.snapshot().live, 2);

    // 1. Live Sha256OneShot("abc") through env.table[0]
    vm.mem_write(rw_pa as usize, b"abc");
    let tagged_lr = 0xBB00_0000_0040_2220u64;
    vm.mem_write_u64(regs_off + regs_pc_off, map_ev.load_bias + 0x401000);
    vm.mem_write_u64(regs_off + regs_x_off, 0x20000); // data_ptr
    vm.mem_write_u64(regs_off + regs_x_off + 8, 3); // len
    vm.mem_write_u64(regs_off + regs_x_off + 16, 0x20100); // out32_ptr
    vm.mem_write_u64(regs_off + regs_x_off + 30 * 8, tagged_lr);
    let ret = block_on_ready(call_slot.call_async(
        &mut store,
        (0, regs_off as i64, cpu_off as i64, irqp_off as i64, 50),
    ))
    .unwrap() as u64;
    assert_eq!(ret, (49 << 8) | KWEMU_CODE_DONE);
    assert_eq!(vm.mem_read_u64(regs_off + regs_x_off), 0);
    assert_eq!(vm.mem_read_u64(regs_off + regs_pc_off), 0x0000_0000_0040_2220);
    let mut got_sha = [0u8; 32];
    vm.mem_read(rw_pa as usize + 0x100, &mut got_sha);
    assert_eq!(got_sha, intrinsics::crypto::sha256_oneshot(b"abc"));

    // 2. Live Crc32Ieee("123456789") through env.table[1]
    vm.mem_write(rw_pa as usize + 0x200, b"123456789");
    vm.mem_write_u64(regs_off + regs_pc_off, map_ev.load_bias + 0x401200);
    vm.mem_write_u64(regs_off + regs_x_off, 0);
    vm.mem_write_u64(regs_off + regs_x_off + 8, 0x20200);
    vm.mem_write_u64(regs_off + regs_x_off + 16, 9);
    vm.mem_write_u64(regs_off + regs_x_off + 30 * 8, tagged_lr);
    let ret_crc = block_on_ready(call_slot.call_async(
        &mut store,
        (1, regs_off as i64, cpu_off as i64, irqp_off as i64, 50),
    ))
    .unwrap() as u64;
    assert_eq!(ret_crc, (49 << 8) | KWEMU_CODE_DONE);
    assert_eq!(vm.mem_read_u64(regs_off + regs_x_off), 0xcbf4_3926);

    // 3. RO page write rejection cleanly bails out `(jl << 8)` without touching RO memory!
    vm.mem_write(ro_pa as usize, &[0x77; 32]);
    vm.mem_write_u64(regs_off + regs_x_off, 0x20000);
    vm.mem_write_u64(regs_off + regs_x_off + 8, 3);
    vm.mem_write_u64(regs_off + regs_x_off + 16, 0x21000); // RO destination!
    vm.mem_write_u64(regs_off + regs_pc_off, map_ev.load_bias + 0x401000);
    let ret_ro = block_on_ready(call_slot.call_async(
        &mut store,
        (0, regs_off as i64, cpu_off as i64, irqp_off as i64, 50),
    ))
    .unwrap() as u64;
    assert_eq!(ret_ro, 50 << 8);
    assert_eq!(vm.mem_read_u64(regs_off + regs_pc_off), map_ev.load_bias + 0x401000);
    let mut ro_check = [0u8; 32];
    vm.mem_read(ro_pa as usize, &mut ro_check);
    assert_eq!(ro_check, [0x77; 32]);

    // 4. `cpu.pgd` isolation: switching `cpu.pgd` to `pgd_b` cleanly hands back `(jl << 8)`!
    vm.mem_write_u64(cpu_off + 8, pgd_b);
    vm.mem_write_u64(regs_off + regs_x_off + 16, 0x20100);
    vm.mem_write_u64(regs_off + regs_pc_off, map_ev.load_bias + 0x401000);
    let ret_pgd = block_on_ready(call_slot.call_async(
        &mut store,
        (0, regs_off as i64, cpu_off as i64, irqp_off as i64, 50),
    ))
    .unwrap() as u64;
    assert_eq!(ret_pgd, 50 << 8);
    vm.mem_write_u64(cpu_off + 8, pgd_a);

    // 5. Runtime opt-out (`NANOCELL_OS_NATIVE_INTRINSICS=0`) cleanly hands back!
    vm.elf_buildid.set_native_intrinsics_enabled(false);
    let ret_off = block_on_ready(call_slot.call_async(
        &mut store,
        (0, regs_off as i64, cpu_off as i64, irqp_off as i64, 50),
    ))
    .unwrap() as u64;
    assert_eq!(ret_off, 50 << 8);
    vm.elf_buildid.set_native_intrinsics_enabled(true);

    // 6. `munmap` (`KW_ELF_EV_UNMAP_OR_SMC`) invalidates slots immediately!
    vm.on_elf_unmap_notify(&unmap_ev).unwrap();
    let ret_unmap = block_on_ready(call_slot.call_async(
        &mut store,
        (0, regs_off as i64, cpu_off as i64, irqp_off as i64, 50),
    ))
    .unwrap() as u64;
    assert_eq!(ret_unmap, 50 << 8);

    // Verify exact telemetry counts
    assert_eq!(vm.elf_buildid.intrinsic_calls.load(Ordering::Relaxed), 3);
    assert_eq!(vm.elf_buildid.intrinsic_returns.load(Ordering::Relaxed), 2);
    assert_eq!(vm.elf_buildid.intrinsic_bailouts.load(Ordering::Relaxed), 2);
}
