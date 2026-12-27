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
    KW_REGS_SP_OFF, KW_REGS_X_OFF,
};
use crate::wasm_os::jit::Wave18AotSlot;
use crate::wasm_os::super_jit::parse_fn_meta_from_wasm;

/// `kwemu/src/emu/jitcore.zig::code_done` (low 8 bits of `f(x, cpu, irqp, jl)` return word).
pub(super) const KWEMU_CODE_DONE: u64 = 64;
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
            for _ in 0..64 {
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
                        if prev1 == Some(3) || (prev2 == Some(1) && prev1 == Some(2)) {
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
