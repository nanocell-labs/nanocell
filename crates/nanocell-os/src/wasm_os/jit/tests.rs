use super::*;
use std::time::Duration;

use crate::wasm_os::vm::shared_engine;

static GLOBAL_DISK_CACHE_TEST_LOCK: Mutex<()> = Mutex::new(());

struct ResetDiskCacheGuard;

impl Drop for ResetDiskCacheGuard {
    fn drop(&mut self) {
        flush_pending_async_cwasm_writes();
        let old_builders: Vec<Arc<SuperJitBuilder>> = {
            let mut mgr = lock_or_recover(disk_jit_cache_manager());
            mgr.configured_root = None;
            mgr.explicitly_disabled = false;
            mgr.super_builders.drain().map(|(_, b)| b).collect()
        };
        drop(old_builders);
        let old_shedder = {
            let mut aot = lock_or_recover(aot_pack_registry_manager());
            aot.configured_dir = None;
            aot.registry = None;
            aot.seeds = Arc::new(Vec::new());
            aot.global_shedder_id.take()
        };
        if let Some(id) = old_shedder {
            global_memory_coordinator().unregister_shedder(id);
        }
    }
}

#[test]
fn shared_budget_enforces_live_slot_and_instance_limits() {
    let budget = Arc::new(Mutex::new(JitBudget::default()));
    let first = SharedJitState::with_budget(true, Arc::clone(&budget));
    let second = SharedJitState::with_budget(true, Arc::clone(&budget));
    assert!(first.accepts(16));
    assert_ne!(first.caps(true, false, false), 0);
    assert_eq!(first.caps(false, false, false), 0);
    assert_ne!(first.caps(true, false, true) & CAP_HW_MMU, 0);
    assert_ne!(first.caps(true, false, true) & CAP_HW_MMU_EXACT, 0);
    assert_ne!(first.caps(true, false, true) & CAP_RO_ZERO_SMC, 0);
    assert_ne!(first.caps(true, false, true) & CAP_NO_WARM, 0);
    assert_eq!(first.caps(true, false, false) & CAP_HW_MMU, 0);
    assert_eq!(first.caps(true, false, false) & CAP_HW_MMU_EXACT, 0);
    assert_ne!(first.caps(true, false, false) & CAP_RO_ZERO_SMC, 0);
    assert_ne!(first.caps(true, false, false) & CAP_NO_WARM, 0);
    assert_eq!(first.caps(true, true, true) & CAP_HW_MMU, 0);
    assert_eq!(first.caps(true, true, true) & CAP_HW_MMU_EXACT, 0);
    assert_ne!(first.caps(true, true, true) & CAP_RO_ZERO_SMC, 0);
    assert_ne!(first.caps(true, true, true) & CAP_NO_WARM, 0);
    assert_eq!(first.caps(true, false, true) & CAP_NO_BUDGET, 0);
    assert_eq!(first.caps(true, false, true) & CAP_FAST_FP, 0);
    budget.lock().unwrap().live_slots = MAX_LIVE_JIT_SLOTS;
    assert!(!second.accepts(16));
}

#[test]
fn rejects_oversized_or_memory_growing_jit_modules() {
    assert!(validate_jit_wasm(&vec![0u8; MAX_JIT_MODULE_BYTES + 1]).is_err());

    use wasm_encoder::{
        CodeSection, ExportKind, ExportSection, Function, FunctionSection, Instruction, Module,
        TypeSection, ValType,
    };
    let mut m = Module::new();
    let mut types = TypeSection::new();
    types.ty().function([], []);
    m.section(&types);
    let mut funcs = FunctionSection::new();
    funcs.function(0);
    m.section(&funcs);
    let mut exports = ExportSection::new();
    exports.export("f", ExportKind::Func, 0);
    m.section(&exports);
    let mut code = CodeSection::new();
    let mut f = Function::new(Vec::<(u32, ValType)>::new());
    f.instruction(&Instruction::I32Const(1));
    f.instruction(&Instruction::MemoryGrow(0));
    f.instruction(&Instruction::Drop);
    f.instruction(&Instruction::End);
    code.function(&f);
    m.section(&code);
    assert!(validate_jit_wasm(&m.finish()).is_err());
}

#[test]
fn task_jit_state_drop_reclaims_instances_and_budget_releases_native_bytes() {
    let budget = Arc::new(Mutex::new(JitBudget::default()));
    {
        let mut task_jit = TaskJitState::with_budget(Arc::clone(&budget));
        assert!(budget.lock().unwrap().take_instance());
        assert!(budget.lock().unwrap().take_instance());
        task_jit.live_instances = 2;
        assert_eq!(budget.lock().unwrap().instances, 2);
    }
    assert_eq!(budget.lock().unwrap().instances, 0);

    budget.lock().unwrap().native_bytes = 4096;
    budget.lock().unwrap().release_native_bytes(4096);
    assert_eq!(budget.lock().unwrap().native_bytes, 0);
}

#[test]
fn jit_budget_respects_global_pooling_cap_and_releases_on_drop() {
    // Verify pooling headroom reservation math across tight, medium, large, and OnDemand.
    assert_eq!(
        crate::wasm_os::vm::jit_instance_cap_for_pool(None),
        usize::MAX
    );
    assert_eq!(
        crate::wasm_os::vm::jit_instance_cap_for_pool(Some(128)),
        64
    );
    assert_eq!(
        crate::wasm_os::vm::jit_instance_cap_for_pool(Some(256)),
        128
    );
    assert_eq!(
        crate::wasm_os::vm::jit_instance_cap_for_pool(Some(1024)),
        768
    );
    assert_eq!(
        crate::wasm_os::vm::jit_instance_cap_for_pool(Some(16_384)),
        14_336
    );

    let base = GLOBAL_JIT_LIVE_INSTANCES.load(Ordering::Acquire);
    let budget = Arc::new(Mutex::new(JitBudget::with_global_instance_cap(base + 3)));
    {
        let mut task_jit = TaskJitState::with_budget(Arc::clone(&budget));
        assert_eq!(budget.lock().unwrap().take_instances_up_to(5), 3);
        assert!(!budget.lock().unwrap().take_instance());
        assert!(!budget.lock().unwrap().accepts(64));
        task_jit.live_instances = 3;
    }
    assert_eq!(budget.lock().unwrap().instances, 0);
    assert!(budget.lock().unwrap().accepts(64));
}

fn build_const_jit_wasm(ret_val: i32, trap: bool) -> Vec<u8> {
    use wasm_encoder::{
        CodeSection, ExportKind, ExportSection, Function, FunctionSection, Instruction,
        Module as EncModule, TypeSection, ValType,
    };
    let mut m = EncModule::new();
    let mut types = TypeSection::new();
    types.ty().function([], [ValType::I32]);
    m.section(&types);
    let mut funcs = FunctionSection::new();
    funcs.function(0);
    m.section(&funcs);
    let mut exports = ExportSection::new();
    exports.export("f", ExportKind::Func, 0);
    m.section(&exports);
    let mut code = CodeSection::new();
    let mut f = Function::new(Vec::<(u32, ValType)>::new());
    if trap {
        f.instruction(&Instruction::Unreachable);
    } else {
        f.instruction(&Instruction::I32Const(ret_val));
    }
    f.instruction(&Instruction::End);
    code.function(&f);
    m.section(&code);
    m.finish()
}

/// Build a non-trivial Wasm block simulating a register-heavy ARM64 basic block with
/// shared memory accesses, 16 live `i64` locals, and an inner loop of ARX operations.
fn build_nontrivial_jit_wasm(seed: i64, rounds: i32, unroll_steps: usize) -> Vec<u8> {
    use wasm_encoder::{
        BlockType, CodeSection, EntityType, ExportKind, ExportSection, Function,
        FunctionSection, ImportSection, Instruction, MemArg, MemArgTarget, MemoryType,
        Module as EncModule, TypeSection, ValType,
    };
    let mut m = EncModule::new();
    let mut types = TypeSection::new();
    types.ty().function([ValType::I64], [ValType::I64]);
    m.section(&types);

    let mut imports = ImportSection::new();
    imports.import(
        "env",
        "memory",
        EntityType::Memory(MemoryType {
            minimum: 1,
            maximum: Some(1),
            memory64: false,
            shared: true,
            page_size_log2: None,
        }),
    );
    m.section(&imports);

    let mut funcs = FunctionSection::new();
    funcs.function(0);
    m.section(&funcs);

    let mut exports = ExportSection::new();
    exports.export("f", ExportKind::Func, 0);
    m.section(&exports);

    let mut code = CodeSection::new();
    // Param 0: i64 input; locals 1..=16: i64 state registers; local 17: i32 loop counter.
    let mut f = Function::new(vec![(16, ValType::I64), (1, ValType::I32)]);

    // Initialize all 16 state locals from param 0 and seed.
    for i in 1..=16u32 {
        f.instruction(&Instruction::LocalGet(0));
        f.instruction(&Instruction::I64Const(
            seed.wrapping_add((i as i64).wrapping_mul(0x9e37_79b9_7f4a_7c15u64 as i64)),
        ));
        f.instruction(&Instruction::I64Xor);
        f.instruction(&Instruction::LocalSet(i));
    }

    // Store initial state into shared memory offset 0.
    f.instruction(&Instruction::I32Const(0));
    f.instruction(&Instruction::LocalGet(1));
    f.instruction(&Instruction::I64Store(MemArg {
        offset: 0,
        align: 3,
        target: MemArgTarget::Memory(0),
        ordering: None,
    }));

    // Loop counter = rounds
    f.instruction(&Instruction::I32Const(rounds));
    f.instruction(&Instruction::LocalSet(17));

    f.instruction(&Instruction::Loop(BlockType::Empty));
    for step in 0..unroll_steps {
        let a = ((step % 16) + 1) as u32;
        let b = (((step + 5) % 16) + 1) as u32;
        let c = (((step + 11) % 16) + 1) as u32;
        let d = (((step + 13) % 16) + 1) as u32;

        // a = (a + b) ^ rotl(c * odd_const, (step % 31) + 1)
        f.instruction(&Instruction::LocalGet(a));
        f.instruction(&Instruction::LocalGet(b));
        f.instruction(&Instruction::I64Add);
        f.instruction(&Instruction::LocalGet(c));
        f.instruction(&Instruction::I64Const(
            0xbf58_476d_1ce4_e5b9u64.wrapping_add((step as u64) * 2) as i64,
        ));
        f.instruction(&Instruction::I64Mul);
        f.instruction(&Instruction::I64Const(((step % 31) + 1) as i64));
        f.instruction(&Instruction::I64Rotl);
        f.instruction(&Instruction::I64Xor);
        f.instruction(&Instruction::LocalSet(a));

        // d = d + (a ^ (b >> 7))
        f.instruction(&Instruction::LocalGet(d));
        f.instruction(&Instruction::LocalGet(a));
        f.instruction(&Instruction::LocalGet(b));
        f.instruction(&Instruction::I64Const(7));
        f.instruction(&Instruction::I64ShrU);
        f.instruction(&Instruction::I64Xor);
        f.instruction(&Instruction::I64Add);
        f.instruction(&Instruction::LocalSet(d));

        if step % 4 == 0 {
            // Conditional branch diamond (models ARM64 B.cond / CSEL flag paths)
            // to exercise CFG liveness, LICM, and backtracking regalloc in Tier-1.
            f.instruction(&Instruction::LocalGet(a));
            f.instruction(&Instruction::I64Const(1));
            f.instruction(&Instruction::I64And);
            f.instruction(&Instruction::I64Eqz);
            f.instruction(&Instruction::If(BlockType::Empty));
            f.instruction(&Instruction::LocalGet(b));
            f.instruction(&Instruction::LocalGet(c));
            f.instruction(&Instruction::I64Add);
            f.instruction(&Instruction::LocalGet(0));
            f.instruction(&Instruction::I64Xor);
            f.instruction(&Instruction::LocalSet(b));
            f.instruction(&Instruction::Else);
            f.instruction(&Instruction::LocalGet(c));
            f.instruction(&Instruction::LocalGet(d));
            f.instruction(&Instruction::I64Sub);
            f.instruction(&Instruction::LocalGet(0));
            f.instruction(&Instruction::I64Add);
            f.instruction(&Instruction::LocalSet(c));
            f.instruction(&Instruction::End);
        }

        if step % 8 == 0 {
            let offset = ((step / 8) % 16) as u64 * 8;
            f.instruction(&Instruction::I32Const(0));
            f.instruction(&Instruction::LocalGet(a));
            f.instruction(&Instruction::LocalGet(0));
            f.instruction(&Instruction::I64Add);
            f.instruction(&Instruction::I64Store(MemArg {
                offset,
                align: 3,
                target: MemArgTarget::Memory(0),
                ordering: None,
            }));

            f.instruction(&Instruction::LocalGet(b));
            f.instruction(&Instruction::I32Const(0));
            f.instruction(&Instruction::I64Load(MemArg {
                offset,
                align: 3,
                target: MemArgTarget::Memory(0),
                ordering: None,
            }));
            f.instruction(&Instruction::I64Xor);
            f.instruction(&Instruction::LocalSet(b));
        }
    }

    // Decrement loop counter and branch while > 0
    f.instruction(&Instruction::LocalGet(17));
    f.instruction(&Instruction::I32Const(1));
    f.instruction(&Instruction::I32Sub);
    f.instruction(&Instruction::LocalTee(17));
    f.instruction(&Instruction::BrIf(0));
    f.instruction(&Instruction::End); // end loop

    // Reduce all 16 locals to a single i64 return value
    f.instruction(&Instruction::LocalGet(1));
    for i in 2..=16u32 {
        f.instruction(&Instruction::LocalGet(i));
        f.instruction(&Instruction::I64Xor);
    }
    f.instruction(&Instruction::End);

    code.function(&f);
    m.section(&code);
    m.finish()
}

fn new_test_jit_env() -> (Engine, SharedMemory) {
    let mut cfg = wasmtime::Config::new();
    cfg.wasm_threads(true);
    cfg.shared_memory(true);
    let engine = Engine::new(&cfg).unwrap();
    let memory = SharedMemory::new(&engine, wasmtime::MemoryType::shared(1, 1).unwrap()).unwrap();
    (engine, memory)
}

fn new_shared_test_jit_env() -> (Engine, SharedMemory) {
    let engine = shared_engine().unwrap();
    let memory = SharedMemory::new(&engine, wasmtime::MemoryType::shared(1, 1).unwrap()).unwrap();
    (engine, memory)
}

fn new_store(engine: &Engine) -> wasmtime::Store<()> {
    let mut store = wasmtime::Store::new(engine, ());
    store.set_epoch_deadline(u64::MAX);
    store
}

fn new_task_store_with_table(
    engine: &Engine,
    budget: &Arc<Mutex<JitBudget>>,
) -> (wasmtime::Store<()>, TaskJitState) {
    // Minimal Wasm module: `(module (table (export "t") 8 8 funcref))`
    const TABLE_WASM: &[u8] = &[
        0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, // magic + v1
        0x04, 0x05, 0x01, 0x70, 0x01, 0x08, 0x08, // table section: 1 table, funcref, min=8, max=8
        0x07, 0x05, 0x01, 0x01, b't', 0x01, 0x00, // export section: "t" -> table 0
    ];
    let mut store = new_store(engine);
    let module = Module::new(engine, TABLE_WASM).unwrap();
    let inst = Instance::new(&mut store, &module, &[]).unwrap();
    let table = inst.get_table(&mut store, "t").unwrap();
    let mut task_jit = TaskJitState::with_budget(Arc::clone(budget));
    task_jit.table = Some(table);
    (store, task_jit)
}

#[test]
fn free_does_not_skip_unsynced_intermediate_epochs() {
    let (engine, memory) = new_test_jit_env();
    let budget = Arc::new(Mutex::new(JitBudget::default()));
    let shared = SharedJitState::with_budget(true, Arc::clone(&budget));

    let (mut store1, mut task1) = new_task_store_with_table(&engine, &budget);
    let (mut store2, mut task2) = new_task_store_with_table(&engine, &budget);

    let mod_a = build_const_jit_wasm(11, false);
    let mod_b = build_const_jit_wasm(22, false);

    // Task 1 compiles slot 1 (epoch -> 1; task1.synced_epoch() == 1).
    assert_eq!(
        shared.compile(&mut store1, &engine, &memory, None, &mut task1, &mod_a, 1, 0),
        0
    );
    assert_eq!(task1.synced_epoch(), 1);

    // Task 2 compiles slot 2 (epoch -> 2; task2.synced_epoch() == 2, task1 still at 1).
    assert_eq!(
        shared.compile(&mut store2, &engine, &memory, None, &mut task2, &mod_b, 2, 0),
        0
    );
    assert_eq!(task2.synced_epoch(), 2);
    assert_eq!(task1.synced_epoch(), 1);

    // Task 1 frees slot 1 (epoch -> 3) while unsynced with epoch 2.
    // Its synced_epoch MUST remain 1 so the next sync_task still installs slot 2!
    shared.free(&mut store1, &mut task1, 1);
    assert_eq!(task1.synced_epoch(), 1);

    shared.sync_task(&mut store1, &memory, None, &mut task1).unwrap();
    assert_eq!(task1.synced_epoch(), 3);

    let table1 = task1.table.unwrap();
    let slot2_ref = table1
        .get(&mut store1, 2)
        .and_then(|r| match r {
            Ref::Func(f) => f,
            _ => None,
        })
        .expect("task1 must have received slot 2 from intermediate epoch 2");
    let val = slot2_ref
        .typed::<(), i32>(&store1)
        .unwrap()
        .call(&mut store1, ())
        .unwrap();
    assert_eq!(val, 22);
}

#[test]
fn jit_budget_recovers_after_free_and_warm_trap_is_rejected() {
    let (engine, memory) = new_test_jit_env();
    let budget = Arc::new(Mutex::new(JitBudget::default()));
    let shared = SharedJitState::with_budget(true, Arc::clone(&budget));
    let (mut store, mut task_jit) = new_task_store_with_table(&engine, &budget);

    // Use a unique return value so this module starts cold in the global cache.
    let unique_ret = (std::process::id() as i32) ^ 0x1234_5678;
    let wasm = build_const_jit_wasm(unique_ret, false);

    assert_eq!(
        shared.compile(&mut store, &engine, &memory, None, &mut task_jit, &wasm, 3, WARM_FLAG),
        0
    );
    {
        let b = budget.lock().unwrap();
        assert_eq!(b.live_slots, 1);
        assert_eq!(b.input_bytes, wasm.len());
        assert!(b.native_bytes > 0);
    }

    // Recompiling the exact same bytes hits global_jit_cache() and must NOT double-charge native_bytes.
    let nat_before_hit = budget.lock().unwrap().native_bytes;
    assert_eq!(
        shared.compile(&mut store, &engine, &memory, None, &mut task_jit, &wasm, 4, WARM_FLAG),
        0
    );
    {
        let b = budget.lock().unwrap();
        assert_eq!(b.live_slots, 2);
        assert_eq!(b.input_bytes, wasm.len() * 2);
        assert_eq!(b.native_bytes, nat_before_hit);
    }

    // Free both slots -> budget must fully recover to 0 live_slots / input_bytes / native_bytes.
    shared.free(&mut store, &mut task_jit, 3);
    shared.free(&mut store, &mut task_jit, 4);
    {
        let b = budget.lock().unwrap();
        assert_eq!(b.live_slots, 0);
        assert_eq!(b.input_bytes, 0);
        assert_eq!(b.native_bytes, 0);
    }

    // Under Cranelift, compilation is eager and WARM_FLAG skips the redundant V8 dummy call;
    // invalid modules must still fail cleanly, leave the table untouched, and release budget.
    let bad_wasm = b"\0asm\x01\x00\x00\x00\xff\x00\x00\x00";
    assert_eq!(
        shared.compile(
            &mut store,
            &engine,
            &memory,
            None,
            &mut task_jit,
            bad_wasm,
            5,
            WARM_FLAG
        ),
        -1
    );
    assert!(
        task_jit
            .table
            .unwrap()
            .get(&mut store, 5)
            .and_then(|r| match r {
                Ref::Func(f) => f,
                _ => None,
            })
            .is_none(),
        "invalid JIT block must never be installed into table"
    );
    {
        let b = budget.lock().unwrap();
        assert_eq!(b.live_slots, 0);
        assert_eq!(b.input_bytes, 0);
        assert_eq!(b.native_bytes, 0);
    }
}

#[test]
fn tier0_precompiled_module_deserializes_into_shared_engine_and_executes() {
    let (engine, memory) = new_shared_test_jit_env();
    let wasm = build_nontrivial_jit_wasm(0x55aa_1234, 4, 24);
    validate_jit_wasm(&wasm).unwrap();

    // Direct Tier-0 precompile + deserialize into `shared_engine()` (`OptLevel::Speed`).
    let tier0 = tier0_jit_engine().unwrap();
    let tier0_bytes = tier0.precompile_module(&wasm).unwrap();
    // SAFETY: `tier0_bytes` was just produced in-process by `tier0_jit_engine()`.
    let tier0_mod = unsafe { Module::deserialize(&engine, &tier0_bytes).unwrap() };

    // Also verify `compile_tier0` takes the fast path without falling back.
    let (_, tier) = compile_tier0(&engine, &wasm).unwrap();
    assert_eq!(tier, JitTier::Tier0);

    // Compile reference Tier-1 module directly on `shared_engine()` and compare outputs.
    let tier1_mod = Module::new(&engine, &wasm).unwrap();

    let mut store = new_store(&engine);
    let t0_inst = Instance::new(&mut store, &tier0_mod, &[Extern::SharedMemory(memory.clone())])
        .unwrap();
    let t0_fn = t0_inst.get_typed_func::<i64, i64>(&mut store, "f").unwrap();
    let t0_out = t0_fn.call(&mut store, 42).unwrap();

    let t1_inst = Instance::new(&mut store, &tier1_mod, &[Extern::SharedMemory(memory.clone())])
        .unwrap();
    let t1_fn = t1_inst.get_typed_func::<i64, i64>(&mut store, "f").unwrap();
    let t1_out = t1_fn.call(&mut store, 42).unwrap();

    assert_eq!(t0_out, t1_out, "Tier-0 and Tier-1 must produce identical results");
}

#[test]
fn background_tier1_upgrade_swaps_slot_and_skips_freed_or_reused_slots() {
    let (engine, memory) = new_shared_test_jit_env();
    let budget = Arc::new(Mutex::new(JitBudget::default()));
    let shared = SharedJitState::with_dual_speed_config(true, Arc::clone(&budget), true, 0);
    let (mut store, mut task_jit) = new_task_store_with_table(&engine, &budget);

    // Unique seed guarantees a cold miss in `global_jit_cache()`.
    let unique_ret = ((std::process::id() as i32).wrapping_mul(31)) ^ 0x3a5c_7e11;
    let wasm = build_const_jit_wasm(unique_ret, false);
    let wasm_hash: [u8; 32] = Sha256::digest(&wasm).into();

    assert_eq!(
        shared.compile(&mut store, &engine, &memory, None, &mut task_jit, &wasm, 1, 0),
        0
    );
    let epoch_after_tier0 = shared.core.tracker.current_gen();
    assert_eq!(task_jit.synced_epoch(), epoch_after_tier0);
    assert_eq!(shared.snapshot().tier0_compiled, 1);

    // Wait for the background Tier-1 recompiler thread to upgrade slot 1.
    let deadline = Instant::now() + Duration::from_secs(10);
    while shared.snapshot().tier1_upgraded == 0 && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(5));
    }

    let snap = shared.snapshot();
    assert_eq!(snap.tier1_upgraded, 1, "expected background Tier-1 upgrade");
    let epoch_after_tier1 = shared.core.tracker.current_gen();
    assert!(
        epoch_after_tier1 > epoch_after_tier0,
        "Tier-1 upgrade must bump epoch"
    );
    let cached = lock_or_recover(global_jit_cache())
        .get(&wasm_hash, &engine)
        .expect("module should remain in global_jit_cache");
    assert_eq!(cached.tier, JitTier::Tier1);

    // Next `sync_task` installs the Tier-1 function into the running task's table.
    shared.sync_task(&mut store, &memory, None, &mut task_jit).unwrap();
    assert_eq!(task_jit.synced_epoch(), epoch_after_tier1);
    let f = task_jit
        .table
        .unwrap()
        .get(&mut store, 1)
        .and_then(|r| match r {
            Ref::Func(f) => f,
            _ => None,
        })
        .unwrap();
    assert_eq!(
        f.typed::<(), i32>(&store).unwrap().call(&mut store, ()).unwrap(),
        unique_ret
    );

    // Direct deterministic checks: `apply_tier1_upgrade` must NOT clobber freed or reused slots.
    let mod_slot2_v1 = build_const_jit_wasm(1001, false);
    let mod_slot2_v2 = build_const_jit_wasm(2002, false);
    let hash_v1: [u8; 32] = Sha256::digest(&mod_slot2_v1).into();
    let hash_v2: [u8; 32] = Sha256::digest(&mod_slot2_v2).into();
    let compiled_v1 = Module::new(&engine, &mod_slot2_v1).unwrap();
    let compiled_v2 = Module::new(&engine, &mod_slot2_v2).unwrap();

    // Install v2 as Tier-0 in slot 2 manually, then attempt stale Tier-1 upgrade for v1.
    {
        let mut inner = lock_or_recover(&shared.core.inner);
        let (_, next_ep) = shared.core.tracker.publish_slot(2);
        inner.slots.insert(
            2,
            JitSlotEntry {
                epoch: next_ep,
                wasm_hash: hash_v2,
                semantic_hash: hash_v2,
                tier: JitTier::Tier0,
                target: Some(JitSlotTarget::Single(
                    compiled_v2.clone(),
                    JitImportLayout::NONE,
                )),
                input_bytes: mod_slot2_v2.len(),
                charged_native_bytes: 0,
            },
        );
    }
    let ep_before_stale = shared.core.tracker.current_gen();
    assert!(
        !shared.core.apply_tier1_upgrade(2, hash_v1, &compiled_v1, JitImportLayout::NONE),
        "stale Tier-1 upgrade for a different wasm_hash must be ignored"
    );
    assert_eq!(shared.core.tracker.current_gen(), ep_before_stale);

    // Matching upgrade on slot 2 succeeds, and a second call is idempotent.
    assert!(shared.core.apply_tier1_upgrade(
        2,
        hash_v2,
        &compiled_v2,
        JitImportLayout::NONE
    ));
    let ep_after_v2 = shared.core.tracker.current_gen();
    assert_eq!(ep_after_v2, ep_before_stale + 1);
    assert!(!shared.core.apply_tier1_upgrade(
        2,
        hash_v2,
        &compiled_v2,
        JitImportLayout::NONE
    ));

    // Free slot 2 and verify a late Tier-1 upgrade does NOT resurrect it.
    shared.free(&mut store, &mut task_jit, 2);
    let ep_after_free = shared.core.tracker.current_gen();
    assert!(
        !shared.core.apply_tier1_upgrade(2, hash_v2, &compiled_v2, JitImportLayout::NONE),
        "freed slot must never be resurrected by late Tier-1 upgrade"
    );
    assert_eq!(shared.core.tracker.current_gen(), ep_after_free);
}

#[test]
fn disk_jit_cache_roundtrip_corruption_recovery_and_compat_isolation() {
    let _guard = GLOBAL_DISK_CACHE_TEST_LOCK.lock().unwrap();
    let _reset = ResetDiskCacheGuard;

    let dir = tempfile::tempdir().unwrap();
    let (engine, memory) = new_shared_test_jit_env();
    let tag_primary = engine_compat_tag(&engine);

    // 1. Direct file-backed `.cwasm` atomic write + reload round-trip.
    let wasm_a = build_const_jit_wasm(7001, false);
    let wasm_b = build_const_jit_wasm(7002, false);
    let hash_a: [u8; 32] = Sha256::digest(&wasm_a).into();
    let hash_b: [u8; 32] = Sha256::digest(&wasm_b).into();
    let cwasm_a = engine.precompile_module(&wasm_a).unwrap();
    let cwasm_b = engine.precompile_module(&wasm_b).unwrap();

    configure_disk_jit_cache(dir.path(), &engine);
    write_private_cwasm_atomic(&cwasm_file_path_for(dir.path(), &tag_primary, &hash_a), &cwasm_a)
        .unwrap();
    write_private_cwasm_atomic(&cwasm_file_path_for(dir.path(), &tag_primary, &hash_b), &cwasm_b)
        .unwrap();

    // Verify file-backed `Module::deserialize_file` loads and executes cleanly.
    let (mod_a, _, _, _) = try_load_from_disk_cache(&engine, &hash_a, None).unwrap();
    let mut store = new_store(&engine);
    let inst = Instance::new(&mut store, &mod_a, &[]).unwrap();
    let val = inst
        .get_typed_func::<(), i32>(&mut store, "f")
        .unwrap()
        .call(&mut store, ())
        .unwrap();
    assert_eq!(val, 7001);

    // 2. Engine compatibility tag isolation: a differently configured Engine must map to a
    //    distinct compat tag and must not read entries from `tag_primary`.
    let mut alt_cfg = wasmtime::Config::new();
    alt_cfg.wasm_threads(true);
    alt_cfg.shared_memory(true);
    alt_cfg.wasm_relaxed_simd(false);
    alt_cfg.wasm_simd(false);
    let alt_engine = Engine::new(&alt_cfg).unwrap();
    let tag_alt = engine_compat_tag(&alt_engine);
    assert_ne!(
        tag_primary, tag_alt,
        "different engine configurations must produce distinct compat tags"
    );
    assert!(
        try_load_from_disk_cache(&alt_engine, &hash_a, None).is_none(),
        "isolated compat tag must not see entries from another engine"
    );

    // 3. End-to-end `configure_disk_jit_cache` + `SharedJitState::compile` round-trip:
    //    cold compile -> Tier-1 background persists `.cwasm` -> evict from memory cache ->
    //    second compile hits file-backed disk cache without invoking Tier-0!
    configure_disk_jit_cache(dir.path(), &engine);

    let e2e_ret = ((std::process::id() as i32).wrapping_mul(17)) ^ 0x2468_1357;
    let e2e_wasm = build_const_jit_wasm(e2e_ret, false);
    let e2e_hash: [u8; 32] = Sha256::digest(&e2e_wasm).into();

    let budget1 = Arc::new(Mutex::new(JitBudget::default()));
    let shared1 = SharedJitState::with_dual_speed_config(true, Arc::clone(&budget1), true, 0);
    let (mut store1, mut task1) = new_task_store_with_table(&engine, &budget1);
    assert_eq!(
        shared1.compile(&mut store1, &engine, &memory, None, &mut task1, &e2e_wasm, 1, 0),
        0
    );

    let deadline = Instant::now() + Duration::from_secs(10);
    while shared1.snapshot().tier1_upgraded == 0 && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(5));
    }
    assert_eq!(shared1.snapshot().tier1_upgraded, 1);

    // Evict from in-memory global cache and force a fresh reload from `.cwasm` file on disk.
    {
        let mut gcache = lock_or_recover(global_jit_cache());
        gcache.remove_semantic_hash(&e2e_hash);
    }
    configure_disk_jit_cache(dir.path(), &engine);

    let budget2 = Arc::new(Mutex::new(JitBudget::default()));
    let shared2 = SharedJitState::with_budget(true, Arc::clone(&budget2));
    let (mut store2, mut task2) = new_task_store_with_table(&engine, &budget2);
    assert_eq!(
        shared2.compile(&mut store2, &engine, &memory, None, &mut task2, &e2e_wasm, 2, 0),
        0
    );
    let snap2 = shared2.snapshot();
    assert_eq!(snap2.disk_cache_hits, 1, "expected persistent disk JIT cache hit");
    assert_eq!(snap2.cache_hits, 1);
    assert_eq!(
        snap2.tier0_compiled, 0,
        "disk cache hit must bypass Tier-0 compilation"
    );

    let f2 = task2
        .table
        .unwrap()
        .get(&mut store2, 2)
        .and_then(|r| match r {
            Ref::Func(f) => f,
            _ => None,
        })
        .unwrap();
    assert_eq!(
        f2.typed::<(), i32>(&store2).unwrap().call(&mut store2, ()).unwrap(),
        e2e_ret
    );
}

#[test]
fn tier0_compile_latency_beats_tier1_on_nontrivial_block() {
    let engine = shared_engine().unwrap();
    let tier0 = tier0_jit_engine().unwrap();
    let memory = SharedMemory::new(&engine, wasmtime::MemoryType::shared(1, 1).unwrap()).unwrap();

    // Non-trivial block with 16 live i64 locals and 192 unrolled ARX + memory ops.
    let wasm = build_nontrivial_jit_wasm(0x1337_cafe, 2, 192);
    validate_jit_wasm(&wasm).unwrap();

    // Warm up both engines once to exclude lazy initialization costs.
    let warm_t0 = tier0.precompile_module(&wasm).unwrap();
    // SAFETY: produced in-process by `tier0_jit_engine()`.
    let warm_t0_mod = unsafe { Module::deserialize(&engine, &warm_t0).unwrap() };
    let warm_t1 = engine.precompile_module(&wasm).unwrap();
    // SAFETY: produced in-process by `shared_engine()`.
    let warm_t1_mod = unsafe { Module::deserialize(&engine, &warm_t1).unwrap() };

    // Verify semantic equivalence between Tier-0 and Tier-1.
    let mut store = new_store(&engine);
    let out_t0 = Instance::new(&mut store, &warm_t0_mod, &[Extern::SharedMemory(memory.clone())])
        .unwrap()
        .get_typed_func::<i64, i64>(&mut store, "f")
        .unwrap()
        .call(&mut store, 99)
        .unwrap();
    let out_t1 = Instance::new(&mut store, &warm_t1_mod, &[Extern::SharedMemory(memory.clone())])
        .unwrap()
        .get_typed_func::<i64, i64>(&mut store, "f")
        .unwrap()
        .call(&mut store, 99)
        .unwrap();
    assert_eq!(out_t0, out_t1);

    // Interleave Tier-0 and Tier-1 compiles across multiple rounds to cancel CPU jitter.
    const ROUNDS: usize = 6;
    let mut tier0_total = Duration::ZERO;
    let mut tier1_total = Duration::ZERO;
    for _ in 0..ROUNDS {
        let s0 = Instant::now();
        let b0 = tier0.precompile_module(&wasm).unwrap();
        // SAFETY: produced in-process by `tier0_jit_engine()`.
        let _m0 = unsafe { Module::deserialize(&engine, &b0).unwrap() };
        tier0_total += s0.elapsed();

        let s1 = Instant::now();
        let b1 = engine.precompile_module(&wasm).unwrap();
        // SAFETY: produced in-process by `shared_engine()`.
        let _m1 = unsafe { Module::deserialize(&engine, &b1).unwrap() };
        tier1_total += s1.elapsed();
    }

    assert!(
        tier0_total < tier1_total,
        "expected Tier-0 compile ({tier0_total:?}) to be faster than Tier-1 OptLevel::Speed ({tier1_total:?})"
    );
}

#[test]
fn negative_compilation_cache_caches_failures_and_evicts_at_cap() {
    let (engine, memory) = new_test_jit_env();

    // 1. Unit-test bounded FIFO eviction on a standalone `GlobalJitModuleCache`.
    let mut cache = GlobalJitModuleCache::default();
    for i in 0..(MAX_NEGATIVE_JIT_CACHE_ENTRIES + 32) {
        let mut key = [0u8; 32];
        key[..8].copy_from_slice(&(i as u64).to_le_bytes());
        cache.record_failure(key);
        // Duplicate insertion must be a no-op.
        cache.record_failure(key);
    }
    assert_eq!(cache.failed_hashes.len(), MAX_NEGATIVE_JIT_CACHE_ENTRIES);
    for i in 0..32 {
        let mut old_key = [0u8; 32];
        old_key[..8].copy_from_slice(&(i as u64).to_le_bytes());
        assert!(
            !cache.is_failed(&old_key),
            "oldest entry {i} should have been evicted"
        );
    }
    for i in 32..(MAX_NEGATIVE_JIT_CACHE_ENTRIES + 32) {
        let mut kept_key = [0u8; 32];
        kept_key[..8].copy_from_slice(&(i as u64).to_le_bytes());
        assert!(
            cache.is_failed(&kept_key),
            "recent entry {i} should remain cached"
        );
        assert!(matches!(
            cache.lookup(&kept_key, &engine),
            GlobalJitLookup::NegativeHit
        ));
    }

    // 2. End-to-end: invalid Wasm fails validation, enters negative cache, and subsequent
    //    attempts fast-fail without leaking budget.
    let budget = Arc::new(Mutex::new(JitBudget::default()));
    let shared = SharedJitState::with_budget(true, Arc::clone(&budget));
    let (mut store, mut task_jit) = new_task_store_with_table(&engine, &budget);

    let mut bad_wasm = b"\0asm\x01\x00\x00\x00\xff\xff\xff\xff".to_vec();
    bad_wasm.extend_from_slice(&std::process::id().to_le_bytes());
    let bad_hash: [u8; 32] = Sha256::digest(&bad_wasm).into();

    assert_eq!(
        shared.compile(&mut store, &engine, &memory, None, &mut task_jit, &bad_wasm, 1, 0),
        -1
    );
    assert!(lock_or_recover(global_jit_cache()).is_failed(&bad_hash));
    assert_eq!(shared.snapshot().failed, 1);

    // Second attempt hits negative cache directly and still leaves budget clean.
    assert_eq!(
        shared.compile(&mut store, &engine, &memory, None, &mut task_jit, &bad_wasm, 1, 0),
        -1
    );
    assert_eq!(shared.snapshot().failed, 2);
    {
        let b = budget.lock().unwrap();
        assert_eq!(b.live_slots, 0);
        assert_eq!(b.input_bytes, 0);
        assert_eq!(b.native_bytes, 0);
    }

    // 3. Transient budget exhaustion must NOT poison the negative cache for valid Wasm.
    let valid_ret = ((std::process::id() as i32).wrapping_mul(13)) ^ 0x5151_2323;
    let valid_wasm = build_const_jit_wasm(valid_ret, false);
    let valid_hash: [u8; 32] = Sha256::digest(&valid_wasm).into();
    budget.lock().unwrap().live_slots = MAX_LIVE_JIT_SLOTS;
    assert_eq!(
        shared.compile(
            &mut store,
            &engine,
            &memory,
            None,
            &mut task_jit,
            &valid_wasm,
            2,
            0
        ),
        -1
    );
    assert!(
        !lock_or_recover(global_jit_cache()).is_failed(&valid_hash),
        "transient budget rejection must not enter negative compilation cache"
    );
    budget.lock().unwrap().live_slots = 0;
    assert_eq!(
        shared.compile(
            &mut store,
            &engine,
            &memory,
            None,
            &mut task_jit,
            &valid_wasm,
            2,
            0
        ),
        0
    );
}

#[test]
fn disk_cache_hit_promotes_to_memory_and_index_handles_bad_magic_and_checksum() {
    let _guard = GLOBAL_DISK_CACHE_TEST_LOCK.lock().unwrap();
    let _reset = ResetDiskCacheGuard;

    let dir = tempfile::tempdir().unwrap();
    let (engine, memory) = new_shared_test_jit_env();
    let tag = engine_compat_tag(&engine);

    // 1. Empty payload rejected; valid atomic `.cwasm` write succeeds.
    let unique_ret = ((std::process::id() as i32).wrapping_mul(41)) ^ 0x6b2c_91d3;
    let wasm = build_const_jit_wasm(unique_ret, false);
    let wasm_hash: [u8; 32] = Sha256::digest(&wasm).into();
    let cwasm = engine.precompile_module(&wasm).unwrap();
    let cwasm_path = cwasm_file_path_for(dir.path(), &tag, &wasm_hash);
    assert!(
        write_private_cwasm_atomic(&cwasm_path, &[]).is_err(),
        "empty payload must be rejected"
    );
    write_private_cwasm_atomic(&cwasm_path, &cwasm).unwrap();

    // Ensure module starts cold in memory so first compile hits disk cache.
    {
        let mut gcache = lock_or_recover(global_jit_cache());
        gcache.remove_semantic_hash(&wasm_hash);
    }
    configure_disk_jit_cache(dir.path(), &engine);

    let budget = Arc::new(Mutex::new(JitBudget::default()));
    let shared = SharedJitState::with_budget(true, Arc::clone(&budget));
    let (mut store, mut task_jit) = new_task_store_with_table(&engine, &budget);

    // First compile hits disk cache and promotes Module into in-memory GlobalJitModuleCache.
    assert_eq!(
        shared.compile(&mut store, &engine, &memory, None, &mut task_jit, &wasm, 1, 0),
        0
    );
    let snap1 = shared.snapshot();
    assert_eq!(snap1.disk_cache_hits, 1);
    assert_eq!(snap1.cache_hits, 1);
    assert_eq!(snap1.tier0_compiled, 0);

    // Remove the `.cwasm` file so any disk lookup would fail.
    let _ = fs::remove_file(&cwasm_path);

    // Second compile MUST hit memory directly without touching disk.
    assert_eq!(
        shared.compile(&mut store, &engine, &memory, None, &mut task_jit, &wasm, 2, 0),
        0
    );
    let snap2 = shared.snapshot();
    assert_eq!(snap2.cache_hits, 2);
    assert_eq!(
        snap2.disk_cache_hits, 1,
        "second compile must hit in-memory cache without re-reading disk"
    );
    assert_eq!(snap2.tier0_compiled, 0);

    // 2. Corrupt `.cwasm` payload on disk must be cleanly rejected by Wasmtime header validation.
    let corrupt_dir = tempfile::tempdir().unwrap();
    let corrupt_path = cwasm_file_path_for(corrupt_dir.path(), &tag, &wasm_hash);
    fs::create_dir_all(corrupt_path.parent().unwrap()).unwrap();
    fs::write(&corrupt_path, b"NOTMAGIC_CORRUPT_CWASM_PAYLOAD").unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(&corrupt_path, fs::Permissions::from_mode(0o600)).unwrap();
    }
    configure_disk_jit_cache(corrupt_dir.path(), &engine);
    assert!(
        try_load_from_disk_cache(&engine, &wasm_hash, None).is_none(),
        "corrupted .cwasm must be rejected"
    );
}

#[test]
fn negative_cache_hits_increments_on_repeated_invalid_module_compiles() {
    let (engine, memory) = new_test_jit_env();

    // 1. Standalone GlobalJitModuleCache: cold miss + record_failure -> 0 hits;
    //    repeated lookups fast-reject and increment `negative_cache_hits`.
    let mut local_cache = GlobalJitModuleCache::default();
    let bad_key = [0xEEu8; 32];
    assert!(matches!(
        local_cache.lookup(&bad_key, &engine),
        GlobalJitLookup::Miss
    ));
    assert_eq!(local_cache.negative_cache_hits.load(Ordering::Relaxed), 0);
    local_cache.record_failure(bad_key);
    assert!(matches!(
        local_cache.lookup(&bad_key, &engine),
        GlobalJitLookup::NegativeHit
    ));
    assert_eq!(local_cache.negative_cache_hits.load(Ordering::Relaxed), 1);
    assert!(matches!(
        local_cache.lookup(&bad_key, &engine),
        GlobalJitLookup::NegativeHit
    ));
    assert_eq!(local_cache.negative_cache_hits.load(Ordering::Relaxed), 2);

    // 2. End-to-end via SharedJitState::compile + snapshot():
    let budget = Arc::new(Mutex::new(JitBudget::default()));
    let shared = SharedJitState::with_budget(true, Arc::clone(&budget));
    let (mut store, mut task_jit) = new_task_store_with_table(&engine, &budget);

    let mut bad_wasm = b"\0asm\x01\x00\x00\x00\xfe\xed\xfa\xce".to_vec();
    bad_wasm.extend_from_slice(&std::process::id().to_le_bytes());

    // First compile enters negative cache (cold validation failure).
    assert_eq!(
        shared.compile(&mut store, &engine, &memory, None, &mut task_jit, &bad_wasm, 1, 0),
        -1
    );
    let hits_after_first = shared.snapshot().negative_cache_hits;

    // Second & third compiles hit the negative cache directly.
    assert_eq!(
        shared.compile(&mut store, &engine, &memory, None, &mut task_jit, &bad_wasm, 1, 0),
        -1
    );
    let hits_after_second = shared.snapshot().negative_cache_hits;
    assert!(
        hits_after_second > hits_after_first,
        "expected negative_cache_hits to increment on second invalid compile"
    );

    assert_eq!(
        shared.compile(&mut store, &engine, &memory, None, &mut task_jit, &bad_wasm, 1, 0),
        -1
    );
    let hits_after_third = shared.snapshot().negative_cache_hits;
    assert!(
        hits_after_third > hits_after_second,
        "expected negative_cache_hits to increment on third invalid compile"
    );
}

#[test]
fn tier1_dispatcher_counters_and_needs_sync_behave_accurately() {
    let (engine, memory) = new_shared_test_jit_env();
    let budget = Arc::new(Mutex::new(JitBudget::default()));
    let shared = SharedJitState::with_dual_speed_config(true, Arc::clone(&budget), true, 0);
    let disabled = SharedJitState::with_budget(false, Arc::clone(&budget));
    let (mut store1, mut task1) = new_task_store_with_table(&engine, &budget);
    let (mut store2, mut task2) = new_task_store_with_table(&engine, &budget);

    // `needs_sync` is false initially and always false when disabled.
    assert!(!disabled.needs_sync(&task1));
    assert!(!shared.needs_sync(&task1));
    assert!(!shared.needs_sync(&task2));

    // 1. Isolated Tier1Dispatcher test: deterministic queue_depth, deduped, and dropped checks.
    let dispatcher = Tier1Dispatcher::new_with_capacities(1, 2);

    let wasm_a = build_const_jit_wasm(
        ((std::process::id() as i32).wrapping_mul(53)) ^ 0x4141_2222,
        false,
    );
    let wasm_b = build_const_jit_wasm(
        ((std::process::id() as i32).wrapping_mul(59)) ^ 0x4242_3333,
        false,
    );
    let hash_a: [u8; 32] = Sha256::digest(&wasm_a).into();
    let hash_b: [u8; 32] = Sha256::digest(&wasm_b).into();

    // First enqueue fills capacity-1 normal queue -> queue_depth == 1.
    let eid = engine_id_for(&engine);
    dispatcher.enqueue(
        hash_a,
        hash_a,
        &wasm_a,
        &engine,
        false,
        1,
        Arc::downgrade(&shared.core),
        false,
    );
    assert_eq!(dispatcher.queue_depth(), 1);
    assert_eq!(dispatcher.deduped(), 0);
    assert_eq!(dispatcher.dropped(), 0);

    // Duplicate enqueue for the same in-flight hash merges waiters and increments deduped.
    dispatcher.enqueue(
        hash_a,
        hash_a,
        &wasm_a,
        &engine,
        false,
        2,
        Arc::downgrade(&shared.core),
        false,
    );
    assert_eq!(dispatcher.queue_depth(), 1);
    assert_eq!(dispatcher.deduped(), 1);
    assert_eq!(dispatcher.dropped(), 0);
    assert_eq!(
        lock_or_recover(&dispatcher.state.0)
            .in_flight
            .get(&(eid, hash_a))
            .unwrap()
            .len(),
        2
    );

    // Normal-priority enqueue of a distinct hash while normal_cap is full increments dropped.
    dispatcher.enqueue(
        hash_b,
        hash_b,
        &wasm_b,
        &engine,
        false,
        3,
        Arc::downgrade(&shared.core),
        false,
    );
    assert_eq!(dispatcher.queue_depth(), 1);
    assert_eq!(dispatcher.deduped(), 1);
    assert_eq!(dispatcher.dropped(), 1);
    assert!(!lock_or_recover(&dispatcher.state.0).in_flight.contains_key(&(eid, hash_b)));

    // Drain the queued job on a worker thread and verify queue_depth returns to 0.
    let worker_state = Arc::clone(&dispatcher.state);
    let worker_depth = Arc::clone(&dispatcher.tier1_queue_depth);
    let worker = std::thread::spawn(move || {
        run_tier1_worker(worker_state, worker_depth);
    });
    let state_check = Arc::clone(&dispatcher.state);
    let depth_check = Arc::clone(&dispatcher.tier1_queue_depth);
    drop(dispatcher); // marks queue closed so worker exits right after draining `hash_a`
    worker.join().unwrap();
    assert_eq!(depth_check.load(Ordering::Relaxed), 0);
    assert!(lock_or_recover(&state_check.0).in_flight.is_empty());

    // 2. End-to-end compile on real Tier-1 worker + `needs_sync` + `merge_jit_snapshots`.
    let wasm_e2e = build_const_jit_wasm(
        ((std::process::id() as i32).wrapping_mul(61)) ^ 0x7373_1919,
        false,
    );
    assert_eq!(
        shared.compile(&mut store1, &engine, &memory, None, &mut task1, &wasm_e2e, 1, 0),
        0
    );
    // Task 2 has not synced the epoch bumped by task 1's compile.
    assert!(!shared.needs_sync(&task1));
    assert!(shared.needs_sync(&task2));
    shared.sync_task(&mut store2, &memory, None, &mut task2).unwrap();
    assert!(!shared.needs_sync(&task2));

    // Wait for the background Tier-1 upgrade to finish and verify queue depth drains to 0.
    let deadline = Instant::now() + Duration::from_secs(10);
    while shared.snapshot().tier1_upgraded == 0 && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(5));
    }
    assert_eq!(shared.snapshot().tier1_upgraded, 1);
    // Wait briefly in case other parallel tests have jobs in the global Tier-1 queue.
    let drain_deadline = Instant::now() + Duration::from_secs(5);
    while shared.snapshot().tier1_queue_depth != 0 && Instant::now() < drain_deadline {
        std::thread::sleep(Duration::from_millis(5));
    }
    assert_eq!(shared.snapshot().tier1_queue_depth, 0);
    assert!(shared.needs_sync(&task1));
    shared.sync_task(&mut store1, &memory, None, &mut task1).unwrap();
    assert!(!shared.needs_sync(&task1));

    // `merge_jit_snapshots` sums per-vCPU fields and takes max of process-wide counters.
    let s1 = JitStatsSnapshot {
        enabled: true,
        compiled: 3,
        tier1_queue_depth: 2,
        tier1_dropped: 1,
        tier1_deduped: 4,
        negative_cache_hits: 5,
        semantic_dedup_hits: 2,
        shared_cache_hits: 3,
        ..JitStatsSnapshot::default()
    };
    let s2 = JitStatsSnapshot {
        enabled: true,
        compiled: 7,
        tier1_queue_depth: 1,
        tier1_dropped: 1,
        tier1_deduped: 6,
        negative_cache_hits: 5,
        semantic_dedup_hits: 4,
        shared_cache_hits: 5,
        ..JitStatsSnapshot::default()
    };
    let merged = merge_jit_snapshots([s1, s2]);
    assert_eq!(merged.compiled, 10);
    assert_eq!(merged.tier1_queue_depth, 2);
    assert_eq!(merged.tier1_dropped, 1);
    assert_eq!(merged.tier1_deduped, 6);
    assert_eq!(merged.negative_cache_hits, 5);
    assert_eq!(merged.semantic_dedup_hits, 6);
    assert_eq!(merged.shared_cache_hits, 8);
}

#[test]
fn probed_caps_enable_wasmtime52_features_and_v2_function_limit() {
    let budget = Arc::new(Mutex::new(JitBudget::default()));
    let shared = SharedJitState::with_budget(true, budget);
    let caps = shared.caps(true, false, true);
    assert_ne!(caps & CAP_AVAILABLE, 0);
    assert_ne!(caps & CAP_MEM32, 0);
    assert_ne!(caps & CAP_SHARED, 0);
    assert_ne!(caps & CAP_TABLE, 0);
    assert_ne!(caps & CAP_SIMD, 0);
    assert_ne!(caps & CAP_TAIL, 0);
    assert_ne!(caps & CAP_V2, 0);
    assert_ne!(caps & CAP_CHAIN, 0);
    assert_ne!(caps & CAP_WIDE_MUL, 0);
    assert_ne!(caps & CAP_RELOCATABLE, 0);
    assert_ne!(caps & CAP_HW_MMU, 0);
    assert_ne!(caps & CAP_HW_MMU_EXACT, 0);
    assert_ne!(caps & CAP_RO_ZERO_SMC, 0);
    assert_ne!(caps & CAP_NO_WARM, 0);
    assert_eq!(caps & CAP_NO_BUDGET, 0);
    assert_eq!(caps & CAP_FAST_FP, 0);
    assert_eq!(shared.caps(true, false, false) & CAP_HW_MMU, 0);
    assert_eq!(shared.caps(true, false, false) & CAP_HW_MMU_EXACT, 0);
    assert_ne!(shared.caps(true, false, false) & CAP_RO_ZERO_SMC, 0);
    assert_ne!(shared.caps(true, false, false) & CAP_NO_WARM, 0);
    #[cfg(target_arch = "aarch64")]
    {
        assert_ne!(caps & CAP_FMA, 0);
        assert_ne!(caps & CAP_SDOT, 0);
    }

    // Verify v2 multi-function region (32 functions) passes `validate_jit_wasm`,
    // while exceeding `MAX_JIT_FUNCTIONS` (257 functions) is rejected.
    let build_n_funcs = |n: u32| -> Vec<u8> {
        use wasm_encoder::{
            CodeSection, ExportKind, ExportSection, Function, FunctionSection, Instruction,
            Module as EncModule, TypeSection, ValType,
        };
        let mut m = EncModule::new();
        let mut types = TypeSection::new();
        types.ty().function([], [ValType::I32]);
        m.section(&types);
        let mut funcs = FunctionSection::new();
        for _ in 0..n {
            funcs.function(0);
        }
        m.section(&funcs);
        let mut exports = ExportSection::new();
        exports.export("f", ExportKind::Func, 0);
        m.section(&exports);
        let mut code = CodeSection::new();
        for i in 0..n {
            let mut f = Function::new(Vec::<(u32, ValType)>::new());
            f.instruction(&Instruction::I32Const(i as i32));
            f.instruction(&Instruction::End);
            code.function(&f);
        }
        m.section(&code);
        m.finish()
    };
    assert!(validate_jit_wasm(&build_n_funcs(32)).is_ok());
    assert!(validate_jit_wasm(&build_n_funcs(MAX_JIT_FUNCTIONS + 1)).is_err());
}

#[test]
fn compile_async_inside_fiber_stack_succeeds_on_nontrivial_block() {
    let (engine, memory) = new_shared_test_jit_env();
    let budget = Arc::new(Mutex::new(JitBudget::default()));
    let shared = Arc::new(SharedJitState::with_budget(true, Arc::clone(&budget)));
    let wasm = Arc::new(build_nontrivial_jit_wasm(0x4455_6677, 2, 192));

    // Build a tiny Wasm module that calls an async host import which runs `compile_async`
    // ON the Wasmtime async fiber stack (`async_stack_size`).
    let caller_wasm = {
        use wasm_encoder::{
            CodeSection, EntityType, ExportKind, ExportSection, Function, FunctionSection,
            ImportSection, Instruction, Module as EncModule, TableSection, TableType,
            TypeSection, ValType,
        };
        let mut m = EncModule::new();
        let mut types = TypeSection::new();
        types.ty().function([], [ValType::I32]);
        m.section(&types);
        let mut imports = ImportSection::new();
        imports.import("host", "compile", EntityType::Function(0));
        m.section(&imports);
        let mut funcs = FunctionSection::new();
        funcs.function(0);
        m.section(&funcs);
        let mut tables = TableSection::new();
        tables.table(TableType {
            element_type: wasm_encoder::RefType::FUNCREF,
            minimum: 8,
            maximum: Some(8),
            table64: false,
            shared: false,
        });
        m.section(&tables);
        let mut exports = ExportSection::new();
        exports.export("t", ExportKind::Table, 0);
        exports.export("run", ExportKind::Func, 1);
        m.section(&exports);
        let mut code = CodeSection::new();
        let mut f = Function::new(Vec::<(u32, ValType)>::new());
        f.instruction(&Instruction::Call(0));
        f.instruction(&Instruction::End);
        code.function(&f);
        m.section(&code);
        m.finish()
    };

    let mut linker: wasmtime::Linker<TaskJitState> = wasmtime::Linker::new(&engine);
    let shared_cb = Arc::clone(&shared);
    let engine_cb = engine.clone();
    let memory_cb = memory.clone();
    let wasm_cb = Arc::clone(&wasm);
    linker
        .func_wrap_async("host", "compile", move |mut caller: wasmtime::Caller<'_, TaskJitState>, ()| {
            let shared = Arc::clone(&shared_cb);
            let engine = engine_cb.clone();
            let memory = memory_cb.clone();
            let wasm = Arc::clone(&wasm_cb);
            Box::new(async move {
                let mut task_jit = std::mem::take(caller.data_mut());
                let rc = shared
                    .compile_async(&mut caller, &engine, &memory, None, &mut task_jit, &wasm, 1, 0)
                    .await;
                *caller.data_mut() = task_jit;
                rc
            })
        })
        .unwrap();

    let module = Module::new(&engine, &caller_wasm).unwrap();
    let mut store = Store::new(&engine, TaskJitState::with_budget(Arc::clone(&budget)));
    store.set_epoch_deadline(u64::MAX);

    let waker = std::task::Waker::noop();
    let mut cx = std::task::Context::from_waker(waker);

    let inst = {
        let mut fut = std::pin::pin!(linker.instantiate_async(&mut store, &module));
        match fut.as_mut().poll(&mut cx) {
            std::task::Poll::Ready(res) => res.unwrap(),
            std::task::Poll::Pending => panic!("instantiate_async unexpectedly yielded"),
        }
    };
    store.data_mut().table = inst.get_table(&mut store, "t");
    let run = inst.get_typed_func::<(), i32>(&mut store, "run").unwrap();
    let mut call_fut = std::pin::pin!(run.call_async(&mut store, ()));
    match call_fut.as_mut().poll(&mut cx) {
        std::task::Poll::Ready(Ok(rc)) => assert_eq!(rc, 0),
        std::task::Poll::Ready(Err(e)) => panic!("fiber compile_async failed: {e:#}"),
        std::task::Poll::Pending => panic!("fiber compile_async unexpectedly yielded"),
    }
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
#[test]
fn jit_compiles_and_syncs_guest_va_mem1_modules_across_multiple_task_stores() {
    use crate::wasm_os::hw_mmu::{
        APERTURE_PAGES, HwMmuAperture, MMU_OP_MAP, MMU_PROT_RW, Mem0Backing,
    };
    use wasm_encoder::{
        CodeSection, EntityType, ExportKind, ExportSection, Function, FunctionSection,
        ImportSection, Instruction, MemArg, MemArgTarget, MemoryType as EncMemType,
        Module as EncModule, TableType as EncTableType, TypeSection, ValType,
    };

    let engine = shared_engine().unwrap();
    let mem0_bytes = 256 * 1024usize;
    let memory =
        SharedMemory::new(&engine, wasmtime::MemoryType::shared(4, 4).unwrap()).unwrap();
    let backing = Mem0Backing::attach_for_test(&memory, mem0_bytes).unwrap();
    let aperture = HwMmuAperture::new(&engine, backing).unwrap();
    let gran = u64::from(aperture.granularity());

    let va: u64 = 0x0040_0000;
    let m0_off: u64 = gran;
    assert_eq!(
        aperture.handle_op(MMU_OP_MAP, va, m0_off, (gran << 8) | u64::from(MMU_PROT_RW)),
        1
    );
    // Write initial value into `mem0` at `m0_off`.
    // SAFETY: Test exclusively owns `memory`.
    unsafe {
        let ptr = memory.data()[m0_off as usize..m0_off as usize + 4]
            .as_ptr()
            .cast::<u8>()
            .cast_mut();
        std::ptr::copy_nonoverlapping(&40i32.to_le_bytes()[0], ptr, 4);
    }

    // Emit a JIT block matching `kwemu`'s exact import encoding: `env.memory` (shared),
    // `env.guest_va` (4 GiB memory32, unshared `0x01` flags normalized by `jit.rs`), and
    // `env.table`! Function `f(va) -> i32` loads from `mem 1`, adds `delta`, stores back.
    let build_guest_va_block = |shared_flag: bool, delta: i32| -> Vec<u8> {
        let mut m = EncModule::new();
        let mut types = TypeSection::new();
        types.ty().function([ValType::I32], [ValType::I32]);
        m.section(&types);

        let mut imports = ImportSection::new();
        imports.import(
            "env",
            "memory",
            EntityType::Memory(EncMemType {
                minimum: 0,
                maximum: Some(65_536),
                memory64: false,
                shared: true,
                page_size_log2: None,
            }),
        );
        imports.import(
            "env",
            "guest_va",
            EntityType::Memory(EncMemType {
                minimum: u64::from(APERTURE_PAGES),
                maximum: Some(u64::from(APERTURE_PAGES)),
                memory64: false,
                shared: shared_flag,
                page_size_log2: None,
            }),
        );
        imports.import(
            "env",
            "table",
            EntityType::Table(EncTableType {
                element_type: wasm_encoder::RefType::FUNCREF,
                minimum: 0,
                maximum: None,
                table64: false,
                shared: false,
            }),
        );
        m.section(&imports);

        let mut funcs = FunctionSection::new();
        funcs.function(0);
        m.section(&funcs);

        let mut exports = ExportSection::new();
        exports.export("f", ExportKind::Func, 0);
        m.section(&exports);

        let mut code = CodeSection::new();
        let mut f = Function::new([]);
        // mem1[va] = mem1[va] + delta; return mem1[va]
        f.instruction(&Instruction::LocalGet(0));
        f.instruction(&Instruction::LocalGet(0));
        f.instruction(&Instruction::I32Load(MemArg {
            offset: 0,
            align: 2,
            target: MemArgTarget::Memory(1),
            ordering: None,
        }));
        f.instruction(&Instruction::I32Const(delta));
        f.instruction(&Instruction::I32Add);
        f.instruction(&Instruction::I32Store(MemArg {
            offset: 0,
            align: 2,
            target: MemArgTarget::Memory(1),
            ordering: None,
        }));
        f.instruction(&Instruction::LocalGet(0));
        f.instruction(&Instruction::I32Load(MemArg {
            offset: 0,
            align: 2,
            target: MemArgTarget::Memory(1),
            ordering: None,
        }));
        f.instruction(&Instruction::End);
        code.function(&f);
        m.section(&code);
        m.finish()
    };

    let wasm_unshared = build_guest_va_block(false, 2);
    let wasm_shared = build_guest_va_block(true, 10);

    let budget = Arc::new(Mutex::new(JitBudget::default()));
    let shared = SharedJitState::with_budget(true, Arc::clone(&budget));
    let (mut store1, mut task1) = new_task_store_with_table(&engine, &budget);
    let (mut store2, mut task2) = new_task_store_with_table(&engine, &budget);

    // Compile unshared-flag `guest_va` block on store1 -> slot 1, and shared-flag block -> slot 2.
    assert_eq!(
        shared.compile(
            &mut store1,
            &engine,
            &memory,
            Some(aperture.guest_va()),
            &mut task1,
            &wasm_unshared,
            1,
            0
        ),
        0
    );
    assert_eq!(
        shared.compile(
            &mut store1,
            &engine,
            &memory,
            Some(aperture.guest_va()),
            &mut task1,
            &wasm_shared,
            2,
            0
        ),
        0
    );

    // Sync both slots into store2 (separate TaskStore sharing the same vCPU `guest_va`!).
    shared
        .sync_task(&mut store2, &memory, Some(aperture.guest_va()), &mut task2)
        .unwrap();

    let f1 = task1
        .table
        .unwrap()
        .get(&mut store1, 1)
        .and_then(|r| match r {
            Ref::Func(f) => f,
            _ => None,
        })
        .unwrap();
    let f2 = task2
        .table
        .unwrap()
        .get(&mut store2, 2)
        .and_then(|r| match r {
            Ref::Func(f) => f,
            _ => None,
        })
        .unwrap();

    assert_eq!(
        f1.typed::<i32, i32>(&store1)
            .unwrap()
            .call(&mut store1, va as i32)
            .unwrap(),
        42
    );
    assert_eq!(
        f2.typed::<i32, i32>(&store2)
            .unwrap()
            .call(&mut store2, va as i32)
            .unwrap(),
        52
    );

    // Wait briefly for Tier-1 background upgrade of the normalized `wasm_unshared` block
    // and confirm Tier-1 also instantiates cleanly with `Extern::SharedMemory(guest_va)`.
    let deadline = Instant::now() + Duration::from_secs(10);
    while shared.snapshot().tier1_upgraded < 2 && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(5));
    }
    shared
        .sync_task(&mut store2, &memory, Some(aperture.guest_va()), &mut task2)
        .unwrap();
    let f1_t1 = task2
        .table
        .unwrap()
        .get(&mut store2, 1)
        .and_then(|r| match r {
            Ref::Func(f) => f,
            _ => None,
        })
        .unwrap();
    assert_eq!(
        f1_t1
            .typed::<i32, i32>(&store2)
            .unwrap()
            .call(&mut store2, va as i32)
            .unwrap(),
        54
    );
}

#[test]
fn super_jit_builder_coalesces_warm_reloads_and_smc_invalidates_on_free_and_overwrite() {
    let _guard = GLOBAL_DISK_CACHE_TEST_LOCK.lock().unwrap();
    let _reset = ResetDiskCacheGuard;
    let _super_jit = TestSuperJitGuard::enable();

    let dir = tempfile::tempdir().unwrap();
    let (engine, memory) = new_shared_test_jit_env();
    configure_disk_jit_cache(dir.path(), &engine);

    let pid = std::process::id() as i32;
    let ret_a = (pid.wrapping_mul(73)) ^ 0x1a2b_3c4d;
    let ret_b = (pid.wrapping_mul(79)) ^ 0x5e6f_7081;
    let ret_c = (pid.wrapping_mul(83)) ^ 0x0918_2736;
    let wasm_a = build_const_jit_wasm(ret_a, false);
    let wasm_b = build_const_jit_wasm(ret_b, false);
    let wasm_c = build_const_jit_wasm(ret_c, false);
    let hash_a: [u8; 32] = Sha256::digest(&wasm_a).into();
    let hash_b: [u8; 32] = Sha256::digest(&wasm_b).into();

    // 1. Cold compile blocks A & B -> background Tier-1 upgrades record them in SuperJitBuilder.
    let budget1 = Arc::new(Mutex::new(JitBudget::default()));
    let shared1 = SharedJitState::with_dual_speed_config(true, Arc::clone(&budget1), true, 0);
    let (mut store1, mut task1) = new_task_store_with_table(&engine, &budget1);
    assert_eq!(
        shared1.compile(&mut store1, &engine, &memory, None, &mut task1, &wasm_a, 1, 0),
        0
    );
    assert_eq!(
        shared1.compile(&mut store1, &engine, &memory, None, &mut task1, &wasm_b, 2, 0),
        0
    );

    let deadline = Instant::now() + Duration::from_secs(10);
    while shared1.snapshot().tier1_upgraded < 2 && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(5));
    }
    assert_eq!(shared1.snapshot().tier1_upgraded, 2);

    // Flush SuperJitBuilder so `.super.cwasm` + `.super.json` are persisted on disk.
    let builder = super_jit_builder_for(&engine, false).expect("super builder active");
    let pack = builder
        .flush_and_wait(Duration::from_secs(10))
        .expect("super pack must build");
    assert!(pack.contains_hash(&hash_a));
    assert!(pack.contains_hash(&hash_b));
    assert!(pack.cwasm_path.is_file());
    assert!(pack.manifest_path.is_file());
    drop(builder);

    // 2. Evict in-memory global cache AND remove single-block disk packfile so warm reload
    //    can ONLY succeed via the persisted `.super.cwasm` pack!
    {
        let mut gcache = lock_or_recover(global_jit_cache());
        for h in [hash_a, hash_b] {
            gcache.remove_semantic_hash(&h);
        }
    }
    let tag = engine_compat_tag(&engine);
    let _ = fs::remove_dir_all(dir.path().join(format!("jit-cwasm-{tag}")));
    {
        let old_builders: Vec<Arc<SuperJitBuilder>> = {
            let mut mgr = lock_or_recover(disk_jit_cache_manager());
            mgr.super_builders.drain().map(|(_, b)| b).collect()
        };
        drop(old_builders);
    }
    configure_disk_jit_cache(dir.path(), &engine);

    // 3. Warm reload into a fresh SharedJitState with two TaskStores (task_a & task_b).
    let budget2 = Arc::new(Mutex::new(JitBudget::default()));
    let shared2 = SharedJitState::with_budget(true, Arc::clone(&budget2));
    let (mut store_a, mut task_a) = new_task_store_with_table(&engine, &budget2);
    let (mut store_b, mut task_b) = new_task_store_with_table(&engine, &budget2);

    assert_eq!(
        shared2.compile(&mut store_a, &engine, &memory, None, &mut task_a, &wasm_a, 1, 0),
        0
    );
    assert_eq!(
        shared2.compile(&mut store_a, &engine, &memory, None, &mut task_a, &wasm_b, 2, 0),
        0
    );
    // Zero Tier-0 compiles and ONLY ONE Wasmtime Instance across both blocks!
    let snap2 = shared2.snapshot();
    assert_eq!(snap2.tier0_compiled, 0, "super-jit hit must skip Tier-0");
    assert_eq!(snap2.cache_hits, 2);
    assert_eq!(task_a.live_instances(), 1, "super-module instantiates once per TaskStore");
    assert!(task_a.super_rt.is_some());

    // Verify both super-module functions execute and witness globals match slots 1 & 2.
    let rt_a = task_a.super_rt.as_ref().unwrap();
    let g_a = rt_a.lookup(&hash_a).unwrap().witness_global;
    let g_b = rt_a.lookup(&hash_b).unwrap().witness_global;
    assert_eq!(g_a.get(&mut store_a).unwrap_i32(), 1);
    assert_eq!(g_b.get(&mut store_a).unwrap_i32(), 2);

    let f_a = task_a
        .table
        .unwrap()
        .get(&mut store_a, 1)
        .and_then(|r| match r {
            Ref::Func(f) => f,
            _ => None,
        })
        .unwrap();
    let f_b = task_a
        .table
        .unwrap()
        .get(&mut store_a, 2)
        .and_then(|r| match r {
            Ref::Func(f) => f,
            _ => None,
        })
        .unwrap();
    assert_eq!(
        f_a.typed::<(), i32>(&store_a)
            .unwrap()
            .call(&mut store_a, ())
            .unwrap(),
        ret_a
    );
    assert_eq!(
        f_b.typed::<(), i32>(&store_a)
            .unwrap()
            .call(&mut store_a, ())
            .unwrap(),
        ret_b
    );

    // 4. Multi-task sync_task propagates super-module slots with 1 instance on task_b.
    shared2
        .sync_task(&mut store_b, &memory, None, &mut task_b)
        .unwrap();
    assert_eq!(task_b.live_instances(), 1);
    let g_a_task_b = task_b
        .super_rt
        .as_ref()
        .unwrap()
        .lookup(&hash_a)
        .unwrap()
        .witness_global;
    assert_eq!(g_a_task_b.get(&mut store_b).unwrap_i32(), 1);

    // 5. SMC invalidation on `free(slot 1)`: witness global resets to 0 on task_a immediately
    //    and on task_b upon `sync_task`.
    shared2.free(&mut store_a, &mut task_a, 1);
    assert_eq!(
        g_a.get(&mut store_a).unwrap_i32(),
        0,
        "free(slot) must atomically clear super-jit witness global on freeing task"
    );
    shared2
        .sync_task(&mut store_b, &memory, None, &mut task_b)
        .unwrap();
    assert_eq!(
        g_a_task_b.get(&mut store_b).unwrap_i32(),
        0,
        "sync_task must clear super-jit witness global on peer tasks after free(slot)"
    );

    // 6. SMC invalidation on overwriting slot 2 with a non-super block (wasm_c):
    //    witness global for B resets to 0 and new single-block executes cleanly.
    assert_eq!(
        shared2.compile(&mut store_a, &engine, &memory, None, &mut task_a, &wasm_c, 2, 0),
        0
    );
    assert_eq!(
        g_b.get(&mut store_a).unwrap_i32(),
        0,
        "overwriting slot with non-super block must clear prior super-jit witness global"
    );
    let f_c = task_a
        .table
        .unwrap()
        .get(&mut store_a, 2)
        .and_then(|r| match r {
            Ref::Func(f) => f,
            _ => None,
        })
        .unwrap();
    assert_eq!(
        f_c.typed::<(), i32>(&store_a)
            .unwrap()
            .call(&mut store_a, ())
            .unwrap(),
        ret_c
    );
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
#[test]
fn super_jit_supports_hw_mmu_guest_va_blocks_cleanly() {
    use crate::wasm_os::hw_mmu::{
        APERTURE_PAGES, HwMmuAperture, MMU_OP_MAP, MMU_PROT_RW, Mem0Backing,
    };
    use wasm_encoder::{
        CodeSection, EntityType, ExportKind, ExportSection, Function, FunctionSection,
        ImportSection, Instruction, MemArg, MemArgTarget, MemoryType as EncMemType,
        Module as EncModule, TableType as EncTableType, TypeSection, ValType,
    };

    let _guard = GLOBAL_DISK_CACHE_TEST_LOCK.lock().unwrap();
    let _reset = ResetDiskCacheGuard;
    let _super_jit = TestSuperJitGuard::enable();

    let dir = tempfile::tempdir().unwrap();
    let engine = shared_engine().unwrap();
    configure_disk_jit_cache(dir.path(), &engine);

    let mem0_bytes = 256 * 1024usize;
    let memory =
        SharedMemory::new(&engine, wasmtime::MemoryType::shared(4, 4).unwrap()).unwrap();
    let backing = Mem0Backing::attach_for_test(&memory, mem0_bytes).unwrap();
    let aperture = HwMmuAperture::new(&engine, backing).unwrap();
    let gran = u64::from(aperture.granularity());
    let va: u64 = 0x0040_0000;
    let m0_off: u64 = gran;
    assert_eq!(
        aperture.handle_op(MMU_OP_MAP, va, m0_off, (gran << 8) | u64::from(MMU_PROT_RW)),
        1
    );
    // SAFETY: Test exclusively owns `memory`.
    unsafe {
        let ptr = memory.data()[m0_off as usize..m0_off as usize + 4]
            .as_ptr()
            .cast::<u8>()
            .cast_mut();
        std::ptr::copy_nonoverlapping(&100i32.to_le_bytes()[0], ptr, 4);
    }

    let build_hw_block = |delta: i32| -> Vec<u8> {
        let mut m = EncModule::new();
        let mut types = TypeSection::new();
        types.ty().function([ValType::I32], [ValType::I32]);
        m.section(&types);
        let mut imports = ImportSection::new();
        imports.import(
            "env",
            "memory",
            EntityType::Memory(EncMemType {
                minimum: 0,
                maximum: Some(65_536),
                memory64: false,
                shared: true,
                page_size_log2: None,
            }),
        );
        imports.import(
            "env",
            "guest_va",
            EntityType::Memory(EncMemType {
                minimum: u64::from(APERTURE_PAGES),
                maximum: Some(u64::from(APERTURE_PAGES)),
                memory64: false,
                shared: false,
                page_size_log2: None,
            }),
        );
        imports.import(
            "env",
            "table",
            EntityType::Table(EncTableType {
                element_type: wasm_encoder::RefType::FUNCREF,
                minimum: 0,
                maximum: None,
                table64: false,
                shared: false,
            }),
        );
        m.section(&imports);
        let mut funcs = FunctionSection::new();
        funcs.function(0);
        m.section(&funcs);
        let mut exports = ExportSection::new();
        exports.export("f", ExportKind::Func, 0);
        m.section(&exports);
        let mut code = CodeSection::new();
        let mut f = Function::new([]);
        f.instruction(&Instruction::LocalGet(0));
        f.instruction(&Instruction::I32Load(MemArg {
            offset: 0,
            align: 2,
            target: MemArgTarget::Memory(1),
            ordering: None,
        }));
        f.instruction(&Instruction::I32Const(delta));
        f.instruction(&Instruction::I32Add);
        f.instruction(&Instruction::End);
        code.function(&f);
        m.section(&code);
        m.finish()
    };

    let delta = ((std::process::id() as i32) & 0xff) + 7;
    let wasm_hw = build_hw_block(delta);
    let hash_hw: [u8; 32] = Sha256::digest(&wasm_hw).into();

    let budget1 = Arc::new(Mutex::new(JitBudget::default()));
    let shared1 = SharedJitState::with_dual_speed_config(true, Arc::clone(&budget1), true, 0);
    let (mut store1, mut task1) = new_task_store_with_table(&engine, &budget1);
    assert_eq!(
        shared1.compile(
            &mut store1,
            &engine,
            &memory,
            Some(aperture.guest_va()),
            &mut task1,
            &wasm_hw,
            1,
            0
        ),
        0
    );
    let deadline = Instant::now() + Duration::from_secs(10);
    while shared1.snapshot().tier1_upgraded == 0 && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(5));
    }
    let builder = super_jit_builder_for(&engine, true).expect("hw_mmu super builder active");
    let pack = builder
        .flush_and_wait(Duration::from_secs(10))
        .expect("hw_mmu super pack must build");
    assert!(pack.manifest.has_guest_va);
    assert!(pack.manifest.guest_va_shared);
    assert!(pack.contains_hash(&hash_hw));

    // Warm-hit into fresh TaskStore with `Some(aperture.guest_va())`.
    let budget2 = Arc::new(Mutex::new(JitBudget::default()));
    let shared2 = SharedJitState::with_budget(true, Arc::clone(&budget2));
    let (mut store2, mut task2) = new_task_store_with_table(&engine, &budget2);
    assert_eq!(
        shared2.compile(
            &mut store2,
            &engine,
            &memory,
            Some(aperture.guest_va()),
            &mut task2,
            &wasm_hw,
            1,
            0
        ),
        0
    );
    assert_eq!(shared2.snapshot().tier0_compiled, 0);
    let f = task2
        .table
        .unwrap()
        .get(&mut store2, 1)
        .and_then(|r| match r {
            Ref::Func(f) => f,
            _ => None,
        })
        .unwrap();
    assert_eq!(
        f.typed::<i32, i32>(&store2)
            .unwrap()
            .call(&mut store2, va as i32)
            .unwrap(),
        100 + delta
    );
}

#[test]
fn aot_pack_registry_is_absent_by_default_and_discovers_subdir_when_present() {
    let _guard = GLOBAL_DISK_CACHE_TEST_LOCK.lock().unwrap();
    let _reset = ResetDiskCacheGuard;
    let _super_jit = TestSuperJitGuard::enable();

    let dir = tempfile::tempdir().unwrap();
    let engine = shared_engine().unwrap();

    // 1. Absent `<cache_root>/aot-packs` -> returns None with zero overhead.
    assert!(configure_aot_pack_registry(dir.path(), &engine).is_none());
    assert!(aot_pack_registry().is_none());
    assert!(aot_pack_stats().is_none());

    // 2. Present `<cache_root>/aot-packs` -> discovered and indexed cleanly.
    let aot_dir = dir.path().join("aot-packs");
    fs::create_dir_all(&aot_dir).unwrap();
    let reg = configure_aot_pack_registry(dir.path(), &engine)
        .expect("existing aot-packs directory must be discovered");
    assert_eq!(reg.pack_dir(), aot_dir.as_path());
    assert_eq!(aot_pack_stats().unwrap().indexed_packs, 0);
    assert!(lookup_aot_pack(&engine, "deadbeef01234567", 0).is_none());
    // Empty aot-packs directory must not eagerly spawn a SuperJitBuilder.
    assert!(super_jit_stats(&engine).is_none());
}

#[test]
fn aot_pack_auto_seeds_super_jit_and_merges_with_live_kwemu_fn_fragments() {
    use crate::wasm_os::super_jit::{
        FN_FLAG_FRAGMENT, FnFragmentMeta, KWEMU_FN_VERSION, append_fn_meta_section,
    };
    use wasm_encoder::{
        BlockType, CodeSection, ConstExpr, EntityType, ExportKind, ExportSection, Function,
        FunctionSection, GlobalSection, GlobalType, ImportSection, Instruction, MemArg,
        MemArgTarget, MemoryType as EncMemType, Module as EncModule, RefType,
        TableType as EncTableType, TypeSection, ValType,
    };

    let _guard = GLOBAL_DISK_CACHE_TEST_LOCK.lock().unwrap();
    let _reset = ResetDiskCacheGuard;
    let _super_jit = TestSuperJitGuard::enable();

    let dir = tempfile::tempdir().unwrap();
    let aot_dir = dir.path().join("aot-packs");
    fs::create_dir_all(&aot_dir).unwrap();

    // 1. Write a valid offline Whole-ELF `.kw-aot.wasm` pack into `<cache_root>/aot-packs/`:
    //    - imports `env.memory` (SharedMemory) & `env.table`
    //    - exports mutable globals `g_seg_valid = 1` (i32) & `g_elf_base = 0` (i64)
    //    - exports `aot_seed_x0(a, b) -> i64`: writes `a + b` to `cpu.x[0]` (`mem0[0]`)
    //    - exports `aot_mul_guarded(a, b) -> i64`: returns `a * b` if `g_seg_valid != 0`, else -1
    let aot_wasm = {
        let mut m = EncModule::new();
        let mut types = TypeSection::new();
        types
            .ty()
            .function([ValType::I64, ValType::I64], [ValType::I64]);
        m.section(&types);

        let mut imports = ImportSection::new();
        imports.import(
            "env",
            "memory",
            EntityType::Memory(EncMemType {
                minimum: 0,
                maximum: Some(65_536),
                memory64: false,
                shared: true,
                page_size_log2: None,
            }),
        );
        imports.import(
            "env",
            "table",
            EntityType::Table(EncTableType {
                element_type: RefType::FUNCREF,
                minimum: 0,
                maximum: None,
                table64: false,
                shared: false,
            }),
        );
        m.section(&imports);

        let mut funcs = FunctionSection::new();
        funcs.function(0);
        funcs.function(0);
        m.section(&funcs);

        let mut globals = GlobalSection::new();
        globals.global(
            GlobalType {
                val_type: ValType::I32,
                mutable: true,
                shared: false,
            },
            &ConstExpr::i32_const(1),
        );
        globals.global(
            GlobalType {
                val_type: ValType::I64,
                mutable: true,
                shared: false,
            },
            &ConstExpr::i64_const(0),
        );
        m.section(&globals);

        let mut exports = ExportSection::new();
        exports.export("aot_seed_x0", ExportKind::Func, 0);
        exports.export("aot_mul_guarded", ExportKind::Func, 1);
        exports.export("g_seg_valid", ExportKind::Global, 0);
        exports.export("g_elf_base", ExportKind::Global, 1);
        m.section(&exports);

        let mut f0 = Function::new([(1, ValType::I64)]);
        f0.instruction(&Instruction::LocalGet(0));
        f0.instruction(&Instruction::LocalGet(1));
        f0.instruction(&Instruction::I64Add);
        f0.instruction(&Instruction::LocalSet(2));
        f0.instruction(&Instruction::I32Const(0));
        f0.instruction(&Instruction::LocalGet(2));
        f0.instruction(&Instruction::I64Store(MemArg {
            offset: 0,
            align: 3,
            target: MemArgTarget::Memory(0),
            ordering: None,
        }));
        f0.instruction(&Instruction::LocalGet(2));
        f0.instruction(&Instruction::End);

        let mut f1 = Function::new(Vec::<(u32, ValType)>::new());
        f1.instruction(&Instruction::GlobalGet(0));
        f1.instruction(&Instruction::I32Eqz);
        f1.instruction(&Instruction::If(BlockType::Empty));
        f1.instruction(&Instruction::I64Const(-1));
        f1.instruction(&Instruction::Return);
        f1.instruction(&Instruction::End);
        f1.instruction(&Instruction::LocalGet(0));
        f1.instruction(&Instruction::LocalGet(1));
        f1.instruction(&Instruction::I64Mul);
        f1.instruction(&Instruction::End);

        let mut code = CodeSection::new();
        code.function(&f0);
        code.function(&f1);
        m.section(&code);
        m.finish()
    };
    fs::write(aot_dir.join("busybox-sample.kw-aot.wasm"), &aot_wasm).unwrap();
    // Corrupt / non-Wasm `.kw-aot.wasm` must be safely skipped without failing seeding.
    fs::write(aot_dir.join("corrupt-ignored.kw-aot.wasm"), b"NOT_A_WASM").unwrap();

    let (engine, memory) = new_shared_test_jit_env();
    configure_disk_jit_cache(dir.path(), &engine);
    let reg = configure_aot_pack_registry(dir.path(), &engine)
        .expect("aot-packs dir must be discovered");
    assert_eq!(reg.pack_dir(), aot_dir.as_path());

    // Auto-seeding must already be visible in `super_jit_stats` before any online block runs!
    let stats_seeded = super_jit_stats_for(&engine, false)
        .expect("auto-seeding valid .kw-aot.wasm must activate SuperJitBuilder");
    assert_eq!(stats_seeded.aot_seeded_modules, 1);
    assert!(super_jit_stats(&engine).unwrap().aot_seeded_modules >= 1);

    // 2. Build 2 live `"kwemu.fn"` online JIT fragments for the same guest function
    //    (`fn_entry_pc = 0x50_0000`), matching `kwemu`'s 4-arg `(l_x, l_cpu, l_irq, l_jl) -> i64` ABI.
    let build_fn_frag = |fn_pc: u64,
                         entry_pc: u64,
                         next_pc: Option<u64>,
                         xfer_off: Option<u64>,
                         add_k: Option<i64>,
                         mul_k: Option<i64>|
     -> Vec<u8> {
        let mut m = EncModule::new();
        let mut types = TypeSection::new();
        types.ty().function(
            [ValType::I64, ValType::I64, ValType::I64, ValType::I64],
            [ValType::I64],
        );
        m.section(&types);

        let mut imports = ImportSection::new();
        imports.import(
            "env",
            "memory",
            EntityType::Memory(EncMemType {
                minimum: 0,
                maximum: Some(65_536),
                memory64: false,
                shared: true,
                page_size_log2: None,
            }),
        );
        imports.import(
            "env",
            "table",
            EntityType::Table(EncTableType {
                element_type: RefType::FUNCREF,
                minimum: 0,
                maximum: None,
                table64: false,
                shared: false,
            }),
        );
        m.section(&imports);

        let mut funcs = FunctionSection::new();
        funcs.function(0);
        m.section(&funcs);

        let mut exports = ExportSection::new();
        exports.export("f", ExportKind::Func, 0);
        m.section(&exports);

        // Locals: params 0..3, declared 4..10 (L_NPC=4, L_CODE=5, tmp_x0=6, lt=10).
        let mut body = Function::new([(7, ValType::I64)]);
        body.instruction(&Instruction::LocalGet(3));
        body.instruction(&Instruction::I64Eqz);
        body.instruction(&Instruction::If(BlockType::Empty));
        body.instruction(&Instruction::I64Const(entry_pc as i64));
        body.instruction(&Instruction::LocalSet(4));
        body.instruction(&Instruction::I64Const(66));
        body.instruction(&Instruction::LocalSet(5));
        body.instruction(&Instruction::I64Const(-1));
        body.instruction(&Instruction::Return);
        body.instruction(&Instruction::End);

        body.instruction(&Instruction::LocalGet(0));
        body.instruction(&Instruction::I32WrapI64);
        body.instruction(&Instruction::I64Load(MemArg {
            offset: 0,
            align: 3,
            target: MemArgTarget::Memory(0),
            ordering: None,
        }));
        if let Some(k) = add_k {
            body.instruction(&Instruction::I64Const(k));
            body.instruction(&Instruction::I64Add);
        }
        if let Some(k) = mul_k {
            body.instruction(&Instruction::I64Const(k));
            body.instruction(&Instruction::I64Mul);
        }
        body.instruction(&Instruction::LocalSet(6));

        body.instruction(&Instruction::LocalGet(0));
        body.instruction(&Instruction::I32WrapI64);
        body.instruction(&Instruction::LocalGet(6));
        body.instruction(&Instruction::I64Store(MemArg {
            offset: 0,
            align: 3,
            target: MemArgTarget::Memory(0),
            ordering: None,
        }));

        if let (Some(target_pc), Some(off)) = (next_pc, xfer_off) {
            body.instruction(&Instruction::I64Const(target_pc as i64));
            body.instruction(&Instruction::LocalSet(4));
            body.instruction(&Instruction::I64Const(64));
            body.instruction(&Instruction::LocalSet(5));
            body.instruction(&Instruction::LocalGet(1));
            body.instruction(&Instruction::I32WrapI64);
            body.instruction(&Instruction::I64Load(MemArg {
                offset: off,
                align: 3,
                target: MemArgTarget::Memory(0),
                ordering: None,
            }));
            body.instruction(&Instruction::LocalTee(10));
            body.instruction(&Instruction::I64Const(0));
            body.instruction(&Instruction::I64Ne);
            body.instruction(&Instruction::If(BlockType::Empty));
            body.instruction(&Instruction::LocalGet(0));
            body.instruction(&Instruction::LocalGet(1));
            body.instruction(&Instruction::LocalGet(2));
            body.instruction(&Instruction::LocalGet(3));
            body.instruction(&Instruction::LocalGet(10));
            body.instruction(&Instruction::I64Const(48));
            body.instruction(&Instruction::I64ShrU);
            body.instruction(&Instruction::I32WrapI64);
            body.instruction(&Instruction::ReturnCallIndirect {
                type_index: 0,
                table_index: 0,
            });
            body.instruction(&Instruction::End);
        }

        body.instruction(&Instruction::LocalGet(6));
        body.instruction(&Instruction::End);

        let mut code = CodeSection::new();
        code.function(&body);
        m.section(&code);
        let raw = m.finish();

        let meta = FnFragmentMeta {
            version: KWEMU_FN_VERSION,
            flags: FN_FLAG_FRAGMENT,
            fn_entry_pc: fn_pc,
            entry_pc,
            insn_count: 16,
            member_pcs: vec![entry_pc],
            internal_exit_pcs: next_pc.into_iter().collect(),
            explicit_section: true,
        };
        append_fn_meta_section(&raw, &meta).unwrap()
    };

    let fn_pc = 0x50_0000u64 + ((std::process::id() as u64 & 0xff) << 12);
    let frag0 = build_fn_frag(fn_pc, fn_pc, Some(fn_pc + 0x40), Some(512), Some(10), None);
    let frag1 = build_fn_frag(fn_pc, fn_pc + 0x40, None, None, None, Some(3));
    let hash0: [u8; 32] = Sha256::digest(&frag0).into();
    let hash1: [u8; 32] = Sha256::digest(&frag1).into();

    // 3. Compile both live fragments through `SharedJitState::compile(...)` -> feeds
    //    `SuperJitBuilder::record_fragment_or_block(...)`, which auto-triggers coalescing!
    let budget1 = Arc::new(Mutex::new(JitBudget::default()));
    let shared1 = SharedJitState::with_dual_speed_config(true, Arc::clone(&budget1), true, 0);
    let (mut store1, mut task1) = new_task_store_with_table(&engine, &budget1);
    assert_eq!(
        shared1.compile(&mut store1, &engine, &memory, None, &mut task1, &frag0, 1, 0),
        0
    );
    assert_eq!(
        shared1.compile(&mut store1, &engine, &memory, None, &mut task1, &frag1, 2, 0),
        0
    );

    let deadline = Instant::now() + Duration::from_secs(10);
    while shared1.snapshot().tier1_upgraded < 2 && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(5));
    }
    assert_eq!(shared1.snapshot().tier1_upgraded, 2);

    let builder = super_jit_builder_for(&engine, false).expect("super builder active");
    let _flushed = builder
        .flush_and_wait(Duration::from_secs(10))
        .expect("unified AOT + kwemu.fn .super.cwasm must build");
    let pack = builder
        .find_pack_for_hash(&hash0, None)
        .expect("pack containing hash0 must exist in pack_lru");
    assert!(pack.contains_hash(&hash0));
    assert!(pack.contains_hash(&hash1));
    assert_eq!(pack.manifest.stats.aot_seeded_modules, 1);
    assert_eq!(pack.manifest.stats.fn_groups_detected, 1);
    assert_eq!(pack.manifest.stats.fragments_reassembled, 2);
    assert_eq!(pack.manifest.stats.functions_stitched, 1);

    // Verify lightweight `super_jit_stats` / `super_jit_stats_for` expose every Wave 14 counter!
    let stats_mode = super_jit_stats_for(&engine, false).expect("super_jit_stats_for available");
    assert_eq!(stats_mode.aot_seeded_modules, 1);
    assert_eq!(stats_mode.fn_groups_detected, 1);
    assert_eq!(stats_mode.fragments_reassembled, 2);
    assert_eq!(stats_mode.functions_stitched, 1);
    assert!(stats_mode.coalesce_epochs >= 1);
    assert!(stats_mode.builds_succeeded >= 1);

    let stats_after = super_jit_stats(&engine).expect("super_jit_stats available");
    assert!(stats_after.aot_seeded_modules >= 1);
    assert!(stats_after.fn_groups_detected >= 1);
    assert!(stats_after.fragments_reassembled >= 2);
    assert!(stats_after.functions_stitched >= 1);
    assert!(stats_after.coalesce_epochs >= 1);
    assert!(stats_after.builds_succeeded >= 1);
    drop(builder);

    // 4. Evict in-memory + single-block disk caches so warm reload MUST instantiate the
    //    SINGLE unified `.super.cwasm` holding BOTH offline AOT + stitched online JIT!
    {
        let mut gcache = lock_or_recover(global_jit_cache());
        for h in [hash0, hash1] {
            gcache.remove_semantic_hash(&h);
        }
    }
    let tag = engine_compat_tag(&engine);
    let _ = fs::remove_dir_all(dir.path().join(format!("jit-cwasm-{tag}")));
    {
        let old_builders: Vec<Arc<SuperJitBuilder>> = {
            let mut mgr = lock_or_recover(disk_jit_cache_manager());
            mgr.super_builders.drain().map(|(_, b)| b).collect()
        };
        drop(old_builders);
    }
    configure_disk_jit_cache(dir.path(), &engine);

    let budget2 = Arc::new(Mutex::new(JitBudget::default()));
    let shared2 = SharedJitState::with_budget(true, Arc::clone(&budget2));
    let (mut store2, mut task2) = new_task_store_with_table(&engine, &budget2);
    assert_eq!(
        shared2.compile(&mut store2, &engine, &memory, None, &mut task2, &frag0, 1, 0),
        0
    );
    assert_eq!(
        shared2.compile(&mut store2, &engine, &memory, None, &mut task2, &frag1, 2, 0),
        0
    );
    assert_eq!(shared2.snapshot().tier0_compiled, 0);
    assert_eq!(
        task2.live_instances(),
        1,
        "offline AOT + stitched online JIT must share ONE single Wasmtime Instance"
    );

    // Seed chain slot `l_cpu + 512 = (slot 2 << 48)` into shared memory.
    // SAFETY: Test exclusively owns `memory` for this write.
    unsafe {
        let ptr = memory.data()[512..520].as_ptr().cast::<u8>().cast_mut();
        std::ptr::copy_nonoverlapping(&(2u64 << 48).to_le_bytes()[0], ptr, 8);
    }

    // Execute offline AOT export (`aot_seed_x0(2, 3) = 5` -> writes `cpu.x[0] = 5`),
    // then immediately execute stitched online JIT (`5 + 10 = 15`, `* 3 = 45`) in ONE Instance!
    let rt = task2.super_rt.as_ref().expect("super runtime active");
    let aot_seed = rt
        .lookup_aot_func("aot_seed_x0")
        .expect("aot_seed_x0 export preserved")
        .typed::<(i64, i64), i64>(&store2)
        .unwrap();
    let aot_mul = rt
        .lookup_aot_func("aot_mul_guarded")
        .expect("aot_mul_guarded export preserved")
        .typed::<(i64, i64), i64>(&store2)
        .unwrap();
    let g_valid = rt
        .lookup_aot_global("g_seg_valid")
        .expect("g_seg_valid export preserved");
    assert_eq!(aot_seed.call(&mut store2, (2, 3)).unwrap(), 5);
    assert_eq!(aot_mul.call(&mut store2, (6, 7)).unwrap(), 42);

    let f_frag0 = task2
        .table
        .unwrap()
        .get(&mut store2, 1)
        .and_then(|r| match r {
            Ref::Func(f) => f,
            _ => None,
        })
        .unwrap();
    let jit_res = f_frag0
        .typed::<(i64, i64, i64, i64), i64>(&store2)
        .unwrap()
        .call(&mut store2, (0, 0, 0, 1))
        .unwrap();
    assert_eq!(jit_res, 45);

    // Clearing AOT witness global immediately invalidates AOT function inside the unified Instance.
    g_valid.set(&mut store2, wasmtime::Val::I32(0)).unwrap();
    assert_eq!(aot_mul.call(&mut store2, (6, 7)).unwrap(), -1);
}

#[test]
fn aot_pack_registry_sheds_unused_packs_under_memory_pressure_stage2_and_stage3() {
    use crate::wasm_os::aot_pack::{
        AotFunctionEntry, AotPackManifest, AotPackStats, BuildIdSource,
        MANIFEST_SCHEMA_VERSION_V2, RoTextRange,
    };
    use crate::wasm_os::mem_pressure::{
        CoordinatorConfig, LimitSource, MIB, MemoryPressureCoordinator, MemoryProbe,
        MemoryProbeSnapshot, PressureLevel, PressureThresholds, STAGE_HOST_CACHES,
    };
    use wasm_encoder::{
        CodeSection, ConstExpr, ExportKind, ExportSection, Function, FunctionSection,
        GlobalSection, GlobalType, Instruction, Module as EncModule, TypeSection, ValType,
    };

    struct ControllableProbe {
        limit_bytes: u64,
        usage_bytes: AtomicU64,
    }

    impl MemoryProbe for ControllableProbe {
        fn sample(&self) -> MemoryProbeSnapshot {
            let usage = self.usage_bytes.load(Ordering::Relaxed);
            MemoryProbeSnapshot {
                limit_bytes: self.limit_bytes,
                usage_bytes: usage,
                resident_bytes: usage,
                phys_footprint_bytes: usage,
                host_total_bytes: self.limit_bytes,
                host_available_bytes: self.limit_bytes.saturating_sub(usage),
                source: LimitSource::EnvOverride,
            }
        }
    }

    let _guard = GLOBAL_DISK_CACHE_TEST_LOCK.lock().unwrap();
    let _reset = ResetDiskCacheGuard;
    let _super_jit = TestSuperJitGuard::enable();

    let dir = tempfile::tempdir().unwrap();
    let aot_dir = dir.path().join("aot-packs");
    fs::create_dir_all(&aot_dir).unwrap();

    let engine = shared_engine().unwrap();
    let reg = configure_aot_pack_registry(dir.path(), &engine)
        .expect("existing aot-packs directory must be discovered");

    // Build a minimal valid v2 AOT pack module exporting `g_seg_valid` and `fn_entry`.
    let pack_wasm = {
        let mut m = EncModule::new();
        let mut types = TypeSection::new();
        types.ty().function([], [ValType::I64]);
        m.section(&types);
        let mut funcs = FunctionSection::new();
        funcs.function(0);
        m.section(&funcs);
        let mut globals = GlobalSection::new();
        globals.global(
            GlobalType {
                val_type: ValType::I32,
                mutable: true,
                shared: false,
            },
            &ConstExpr::i32_const(1),
        );
        m.section(&globals);
        let mut exports = ExportSection::new();
        exports.export("fn_entry", ExportKind::Func, 0);
        exports.export("g_seg_valid", ExportKind::Global, 0);
        m.section(&exports);
        let mut code = CodeSection::new();
        let mut f = Function::new(Vec::<(u32, ValType)>::new());
        f.instruction(&Instruction::I64Const(99));
        f.instruction(&Instruction::End);
        code.function(&f);
        m.section(&code);
        m.finish()
    };
    let wasm_sha256 = sha256_hex_bytes(&pack_wasm);

    let make_manifest = |build_id: &str| AotPackManifest {
        schema_version: MANIFEST_SCHEMA_VERSION_V2,
        build_id: build_id.to_string(),
        build_id_source: BuildIdSource::GnuBuildId,
        elf_name: "sample.elf".to_string(),
        is_pie: false,
        load_vaddr: 0x40_0000,
        entry_vaddr: 0x40_0000,
        elf_entry: 0x40_0000,
        pc_base: 0x40_0000,
        abi_mode: "whole-fn-v2".to_string(),
        reg_abi: false,
        witness_global: "g_seg_valid".to_string(),
        elf_base_global: None,
        wasm_file: format!("pack-{build_id}.wasm"),
        wasm_sha256: wasm_sha256.clone(),
        wasm_bytes: pack_wasm.len() as u64,
        raw_wasm_bytes: pack_wasm.len() as u64,
        wasm_opt_level: "O0".to_string(),
        math_imports: Vec::new(),
        ro_text_ranges: vec![RoTextRange {
            vaddr: 0x40_0000,
            offset: 0,
            filesz: 4096,
            memsz: 4096,
            sha256: wasm_sha256.clone(),
        }],
        stats: AotPackStats::default(),
        func_table: vec![AotFunctionEntry {
            pc_offset: 0,
            guest_va: 0x40_0000,
            size: 16,
            byte_len: 16,
            export_name: "fn_entry".to_string(),
            symbol_name: "fn_entry".to_string(),
            ..AotFunctionEntry::default()
        }],
    };

    let id1 = "1111111111111111111111111111111111111111";
    let id2 = "2222222222222222222222222222222222222222";
    let id3 = "3333333333333333333333333333333333333333";

    let p1 = reg
        .precompile_and_register(&engine, &make_manifest(id1), &pack_wasm)
        .unwrap();
    let p2 = reg
        .precompile_and_register(&engine, &make_manifest(id2), &pack_wasm)
        .unwrap();
    let p3 = reg
        .precompile_and_register(&engine, &make_manifest(id3), &pack_wasm)
        .unwrap();
    let one_pack_bytes = p1.cwasm_bytes();
    assert!(one_pack_bytes > 0);
    assert_eq!(reg.stats().loaded_packs, 3);

    // Pin `p1` (active in-use pack); release `p2` and `p3` as cold unused packs.
    drop(p2);
    drop(p3);

    // Wire the active process-wide `BuildIdAotRegistry` into a 256 MiB container coordinator.
    let probe = Arc::new(ControllableProbe {
        limit_bytes: 256 * MIB,
        usage_bytes: AtomicU64::new(192 * MIB), // 75% -> Soft (Stage 1 + Stage 2)
    });
    let coord = MemoryPressureCoordinator::new(
        Arc::clone(&probe) as Arc<dyn MemoryProbe>,
        CoordinatorConfig {
            thresholds: PressureThresholds::default(),
            ..CoordinatorConfig::default()
        },
    );
    let shedder_id = register_current_aot_pack_shedder(&coord)
        .expect("configured AOT pack registry must register with coordinator");

    // Stage 2 (Soft pressure): evicts cold unused packs `p2` and `p3`, keeps pinned `p1`.
    let soft_report = coord.reconcile_now();
    assert_eq!(soft_report.level_before, PressureLevel::Soft);
    assert_ne!(
        soft_report.stages_invoked_mask & (1u8 << (STAGE_HOST_CACHES - 1)),
        0,
        "Stage 2 host-cache shedder must run under Soft pressure"
    );
    assert!(soft_report.reclaimed_bytes >= (one_pack_bytes * 2) as usize);
    assert_eq!(reg.stats().loaded_packs, 1);
    assert_eq!(reg.stats().indexed_packs, 3);
    assert_eq!(reg.stats().lru_evictions, 2);

    // Reload `p2` & `p3` transparently from disk, then unpin all packs and enter Stage 3 (Hard).
    let _ = reg.load_pack(&engine, id2).unwrap().unwrap();
    let _ = reg.load_pack(&engine, id3).unwrap().unwrap();
    assert_eq!(reg.stats().loaded_packs, 3);
    drop(p1);

    probe.usage_bytes.store(220 * MIB, Ordering::Relaxed); // ~86% -> Hard (Stage 1..=3)
    let hard_report = coord.reconcile_now();
    assert_eq!(hard_report.level_before, PressureLevel::Hard);
    assert!(hard_report.reclaimed_bytes >= (one_pack_bytes * 3) as usize);
    assert_eq!(reg.stats().loaded_packs, 0);
    assert_eq!(reg.loaded_bytes(), 0);
    assert_eq!(reg.stats().indexed_packs, 3);

    // Evicted pack still reloads cleanly on demand.
    let reloaded = reg
        .load_pack(&engine, id1)
        .expect("reload after shedding")
        .expect("evicted pack remains indexed on disk");
    assert_eq!(reloaded.build_id(), id1);
    assert!(coord.unregister_shedder(shedder_id));
}

fn new_task_store_with_sized_table(
    engine: &Engine,
    budget: &Arc<Mutex<JitBudget>>,
    table_slots: u32,
) -> (wasmtime::Store<()>, TaskJitState) {
    use wasm_encoder::{
        ExportKind, ExportSection, Module as EncModule, RefType, TableSection, TableType,
    };
    let mut m = EncModule::new();
    let mut tables = TableSection::new();
    tables.table(TableType {
        element_type: RefType::FUNCREF,
        minimum: u64::from(table_slots),
        maximum: Some(u64::from(table_slots)),
        table64: false,
        shared: false,
    });
    m.section(&tables);
    let mut exports = ExportSection::new();
    exports.export("t", ExportKind::Table, 0);
    m.section(&exports);
    let wasm = m.finish();

    let mut store = new_store(engine);
    let module = Module::new(engine, &wasm).unwrap();
    let inst = Instance::new(&mut store, &module, &[]).unwrap();
    let table = inst.get_table(&mut store, "t").unwrap();
    let mut task_jit = TaskJitState::with_budget(Arc::clone(budget));
    task_jit.table = Some(table);
    (store, task_jit)
}

fn build_kwemu_const_block_wasm(ret_val: i64) -> Vec<u8> {
    use wasm_encoder::{
        CodeSection, EntityType, ExportKind, ExportSection, Function, FunctionSection,
        ImportSection, Instruction, MemoryType, Module as EncModule, TypeSection, ValType,
    };
    let mut m = EncModule::new();
    let mut types = TypeSection::new();
    types
        .ty()
        .function([ValType::I64; 4], [ValType::I64]);
    m.section(&types);
    let mut imports = ImportSection::new();
    imports.import(
        "env",
        "memory",
        EntityType::Memory(MemoryType {
            minimum: 1,
            maximum: Some(1),
            memory64: false,
            shared: true,
            page_size_log2: None,
        }),
    );
    m.section(&imports);
    let mut funcs = FunctionSection::new();
    funcs.function(0);
    m.section(&funcs);
    let mut exports = ExportSection::new();
    exports.export("f", ExportKind::Func, 0);
    m.section(&exports);
    let mut code = CodeSection::new();
    let mut f = Function::new(Vec::<(u32, ValType)>::new());
    f.instruction(&Instruction::I64Const(ret_val));
    f.instruction(&Instruction::End);
    code.function(&f);
    m.section(&code);
    m.finish()
}

#[test]
fn cross_vcpu_shared_jit_index_4vcpu_100pct_hit_rate_and_zero_duplicate_compiles() {
    const BLOCKS: usize = 32;
    const PEER_VCPUS: usize = 3;

    let (engine, memory) = new_shared_test_jit_env();
    let budget = Arc::new(Mutex::new(JitBudget::default()));
    let vcpus: Vec<Arc<SharedJitState>> = (0..4u32)
        .map(|id| Arc::new(SharedJitState::with_vcpu_id_and_budget(id, true, Arc::clone(&budget))))
        .collect();

    // Unique per-run salts so global process cache is cold on vCPU 0.
    let salt = (std::process::id() as i32).wrapping_mul(1_000_003);
    let blocks: Vec<(u64, i32, Vec<u8>)> = (0..BLOCKS)
        .map(|i| {
            let pc = 0x40_0000u64 + (i as u64) * 64;
            let ret = salt ^ (0x1357_0000 + i as i32);
            (pc, ret, build_const_jit_wasm(ret, false))
        })
        .collect();

    // 1. Warm up all 32 hot blocks on vCPU 0 (code_epoch = 1).
    let (mut store0, mut task0) = new_task_store_with_sized_table(&engine, &budget, 64);
    let t_warm = Instant::now();
    for (i, (pc, _, wasm)) in blocks.iter().enumerate() {
        assert_eq!(
            vcpus[0].compile_for_pc(
                &mut store0,
                &engine,
                &memory,
                None,
                &mut task0,
                *pc,
                1,
                wasm,
                (i + 1) as u32,
                0,
            ),
            0
        );
    }
    let warm_ms = t_warm.elapsed().as_secs_f64() * 1000.0;
    let pre_peer_stats = vcpus[0].cross_vcpu_stats();
    assert_eq!(pre_peer_stats.pc_hits, 0);
    assert_eq!(pre_peer_stats.pc_misses, BLOCKS as u64);

    // 2. Run vCPU 1, vCPU 2, vCPU 3 concurrently in parallel OS threads on the exact same
    //    32 hot blocks -> MUST hit 100% in O(1) with 0 duplicate Cranelift compilations!
    let blocks_arc = Arc::new(blocks);
    let mut handles = Vec::with_capacity(PEER_VCPUS);
    let t_peers = Instant::now();
    for vcpu_ref in &vcpus[1..=PEER_VCPUS] {
        let vcpu = Arc::clone(vcpu_ref);
        let engine = engine.clone();
        let memory = memory.clone();
        let budget = Arc::clone(&budget);
        let blocks = Arc::clone(&blocks_arc);
        handles.push(std::thread::spawn(move || {
            let (mut store, mut task) = new_task_store_with_sized_table(&engine, &budget, 64);
            for (i, (pc, expected, wasm)) in blocks.iter().enumerate() {
                let slot = (i + 1) as u32;
                assert_eq!(
                    vcpu.compile_for_pc(
                        &mut store,
                        &engine,
                        &memory,
                        None,
                        &mut task,
                        *pc,
                        1,
                        wasm,
                        slot,
                        0,
                    ),
                    0
                );
                let f = task
                    .table
                    .unwrap()
                    .get(&mut store, u64::from(slot))
                    .and_then(|r| match r {
                        Ref::Func(f) => f,
                        _ => None,
                    })
                    .expect("installed cross-vCPU function");
                let got = f
                    .typed::<(), i32>(&store)
                    .unwrap()
                    .call(&mut store, ())
                    .unwrap();
                assert_eq!(got, *expected);
            }
        }));
    }
    for h in handles {
        h.join().expect("peer vCPU thread panicked");
    }
    let peer_total_ms = t_peers.elapsed().as_secs_f64() * 1000.0;

    let post_peer_stats = vcpus[0].cross_vcpu_stats();
    let peer_hits = post_peer_stats.pc_hits - pre_peer_stats.pc_hits;
    let peer_misses = post_peer_stats.pc_misses - pre_peer_stats.pc_misses;
    let peer_hit_rate = 100.0 * (peer_hits as f64 / (peer_hits + peer_misses) as f64);

    assert_eq!(peer_hits, (PEER_VCPUS * BLOCKS) as u64);
    assert_eq!(peer_misses, 0);
    for peer in &vcpus[1..] {
        let snap = peer.snapshot();
        assert_eq!(
            snap.tier0_compiled, 0,
            "peer vCPU must perform 0 duplicate Tier-0 compiles, got {snap:?}"
        );
        assert_eq!(snap.cache_hits, BLOCKS as u64);
    }
    assert!(post_peer_stats.duplicate_compiles_avoided >= (PEER_VCPUS * BLOCKS) as u64);

    // 3. Measure pure O(1) cross-vCPU `(pc, code_epoch)` lookup + `Module::clone()` latency.
    const PROBES: usize = 10_000;
    let t_probe = Instant::now();
    for p in 0..PROBES {
        let (pc, _, _) = &blocks_arc[p % BLOCKS];
        let hit = vcpus[1]
            .lookup_shared_pc(&engine, *pc, 1)
            .expect("shared PC hit");
        assert_eq!(hit.compiled_by_vcpu, 0);
    }
    let ns_per_lookup = t_probe.elapsed().as_nanos() as f64 / PROBES as f64;

    // 4. Verify `code_epoch` SMC isolation and explicit invalidation.
    let (pc0, _, _) = &blocks_arc[0];
    assert!(vcpus[2].lookup_shared_pc(&engine, *pc0, 2).is_none());
    assert!(vcpus[2].invalidate_pc(*pc0, 1));
    assert!(vcpus[2].lookup_shared_pc(&engine, *pc0, 1).is_none());

    eprintln!(
        "[jit bench] 4-vCPU SharedCrossVcpuJitIndex: warmup_vcpu0={warm_ms:.2}ms ({BLOCKS} blocks) | vCPU1..3_hit_rate={peer_hit_rate:.1}% ({peer_hits}/{}) | duplicate_compiles=0 | peer_install_total={peer_total_ms:.2}ms | lookup_clone={ns_per_lookup:.1}ns",
        peer_hits + peer_misses
    );
}

#[test]
fn cross_vcpu_single_flight_dedupes_simultaneous_cold_compiles_across_4_vcpus() {
    let (engine, memory) = new_shared_test_jit_env();
    let budget = Arc::new(Mutex::new(JitBudget::default()));
    let barrier = Arc::new(std::sync::Barrier::new(4));

    // Unique non-trivial block guaranteed cold in both process and cross-vCPU caches.
    let seed = (std::process::id() as i64).wrapping_mul(0x517c_c1b7) ^ 0x2468_ace0;
    let wasm = Arc::new(build_nontrivial_jit_wasm(seed, 4, 24));

    let vcpus: Vec<Arc<SharedJitState>> = (0..4u32)
        .map(|id| Arc::new(SharedJitState::with_vcpu_id_and_budget(id, true, Arc::clone(&budget))))
        .collect();

    let mut handles = Vec::with_capacity(4);
    for vcpu in &vcpus {
        let vcpu = Arc::clone(vcpu);
        let engine = engine.clone();
        let memory = memory.clone();
        let budget = Arc::clone(&budget);
        let barrier = Arc::clone(&barrier);
        let wasm = Arc::clone(&wasm);
        handles.push(std::thread::spawn(move || {
            let (mut store, mut task) = new_task_store_with_table(&engine, &budget);
            barrier.wait();
            assert_eq!(
                vcpu.compile(&mut store, &engine, &memory, None, &mut task, &wasm, 1, 0),
                0
            );
            let f = task
                .table
                .unwrap()
                .get(&mut store, 1)
                .and_then(|r| match r {
                    Ref::Func(f) => f,
                    _ => None,
                })
                .unwrap();
            f.typed::<i64, i64>(&store)
                .unwrap()
                .call(&mut store, 42)
                .unwrap()
        }));
    }

    let results: Vec<i64> = handles
        .into_iter()
        .map(|h| h.join().expect("single-flight worker panicked"))
        .collect();
    assert!(results.windows(2).all(|w| w[0] == w[1]));

    let merged = merge_jit_snapshots(vcpus.iter().map(|v| v.snapshot()));
    assert_eq!(
        merged.compiled, 4,
        "4 concurrent cold vCPUs must all install the slot, got {merged:?}"
    );
    assert_eq!(
        merged.cache_hits, 3,
        "4 concurrent cold vCPUs must single-flight into exactly 1 compile + 3 cache hits, got {merged:?}"
    );
    assert_eq!(merged.tier0_compiled, 0);
}

#[test]
fn batched_100_thread_x_50_module_super_coalesced_sync_and_zero_box_pin_inline_bench() {
    const THREADS: usize = 100;
    const MODULES: usize = 50;

    let _guard = GLOBAL_DISK_CACHE_TEST_LOCK.lock().unwrap();
    let _reset = ResetDiskCacheGuard;
    let _super_jit = TestSuperJitGuard::enable();

    let dir = tempfile::tempdir().unwrap();
    let (engine, memory) = new_shared_test_jit_env();
    configure_disk_jit_cache(dir.path(), &engine);

    let salt = (std::process::id() as i64).wrapping_mul(17_389) ^ 0x0bad_c0de;
    let blocks: Vec<(i64, Vec<u8>, [u8; 32])> = (0..MODULES)
        .map(|i| {
            let val = salt + i as i64;
            let wasm = build_kwemu_const_block_wasm(val);
            let hash: [u8; 32] = Sha256::digest(&wasm).into();
            (val, wasm, hash)
        })
        .collect();

    // Build a single Super-Module pack containing all 50 blocks deterministically.
    let inputs: Vec<crate::wasm_os::super_jit::InputModule> = blocks
        .iter()
        .enumerate()
        .map(|(idx, (_, wasm, hash))| {
            crate::wasm_os::super_jit::InputModule::from_hash_and_bytes(*hash, wasm.as_slice(), idx)
        })
        .collect();
    let (pack, _) = SuperJitPack::build_and_save(
        dir.path(),
        &engine,
        super_jit_caps(false),
        &inputs,
        &crate::wasm_os::super_jit::SuperLinkOptions::default(),
    )
    .expect("SuperJitPack::build_and_save must coalesce 50 blocks into 1 Super-Module pack");
    let pack = Arc::new(pack);
    assert!(pack.member_count() >= MODULES);

    // 1. Measure UNCOALESCED baseline: 100 threads × 50 Single micro-module `Instance::new`
    //    (5,000 instances total, simulated via a separate `SharedJitState` without super pack).
    let uncoalesced_dir_reset = {
        let mut mgr = lock_or_recover(disk_jit_cache_manager());
        mgr.super_builders.drain().map(|(_, b)| b).collect::<Vec<_>>()
    };
    drop(uncoalesced_dir_reset);
    {
        let mut mgr = lock_or_recover(disk_jit_cache_manager());
        mgr.explicitly_disabled = true;
    }
    let budget_single = Arc::new(Mutex::new(JitBudget::default()));
    let shared_single = SharedJitState::with_budget(true, Arc::clone(&budget_single));
    let (mut warm_s, mut warm_t) =
        new_task_store_with_sized_table(&engine, &budget_single, (MODULES + 4) as u32);
    for (i, (_, wasm, _)) in blocks.iter().enumerate() {
        assert_eq!(
            shared_single.compile(
                &mut warm_s,
                &engine,
                &memory,
                None,
                &mut warm_t,
                wasm,
                (i + 1) as u32,
                0,
            ),
            0
        );
    }
    // Sync 100 threads in waves of 25 live stores so Wasmtime's pooling allocator doesn't hit
    // its global ~4,096 concurrent instance limit during the uncoalesced 5,000-instance baseline!
    // (Notice: the uncoalesced baseline CANNOT even keep all 100 threads × 50 micro-modules
    // resident simultaneously inside a 4,096-slot pool, whereas Super-Module coalescing uses
    // only 100 total instances across all 100 resident threads!)
    // Wait briefly for any background Tier-1 upgrades of `shared_single` to settle so the
    // 100-thread sync delta measures an exact 5,000-instance baseline.
    let before_single = shared_single.sync_metrics();
    let t_single = Instant::now();
    for _wave in 0..(THREADS / 25) {
        let mut wave_tasks: Vec<(wasmtime::Store<()>, TaskJitState)> = (0..25)
            .map(|_| {
                new_task_store_with_sized_table(&engine, &budget_single, (MODULES + 4) as u32)
            })
            .collect();
        for (store, task_jit) in &mut wave_tasks {
            shared_single
                .sync_task(store, &memory, None, task_jit)
                .unwrap();
        }
    }
    let single_sync_ms = t_single.elapsed().as_secs_f64() * 1000.0;
    let single_metrics = shared_single.sync_metrics();
    let single_created_delta = single_metrics
        .single_instances_created
        .saturating_sub(before_single.single_instances_created);
    let single_locks_delta = single_metrics
        .budget_lock_acquisitions
        .saturating_sub(before_single.budget_lock_acquisitions);
    assert_eq!(single_created_delta, (THREADS * MODULES) as u64);
    // Batched budget reservation uses ONLY 1 lock per task (100 locks instead of 5,000)!
    assert_eq!(single_locks_delta, THREADS as u64);

    // 2. Measure SUPER-COALESCED batched sync: 100 threads × 50 modules -> 1 Instance per task!
    {
        let mut mgr = lock_or_recover(disk_jit_cache_manager());
        mgr.explicitly_disabled = false;
    }
    let budget_super = Arc::new(Mutex::new(JitBudget::default()));
    let shared_super = SharedJitState::with_budget(true, Arc::clone(&budget_super));
    // Publish all 50 slots backed by the single coalesced `SuperJitPack`.
    {
        let mut inner = lock_or_recover(&shared_super.core.inner);
        for (i, (_, wasm, hash)) in blocks.iter().enumerate() {
            let slot = (i + 1) as u32;
            let (_, ep) = shared_super.core.tracker.publish_slot(slot);
            inner.slots.insert(
                slot,
                JitSlotEntry {
                    epoch: ep,
                    wasm_hash: *hash,
                    semantic_hash: *hash,
                    tier: JitTier::Tier1,
                    target: Some(JitSlotTarget::Super(Arc::clone(&pack), *hash)),
                    input_bytes: wasm.len(),
                    charged_native_bytes: 0,
                },
            );
            inner.live_slots += 1;
        }
    }

    // Test async `sync_task_async` inside an async Wasmtime Engine for all 100 threads!
    let mut async_tasks: Vec<(wasmtime::Store<()>, TaskJitState)> = (0..THREADS)
        .map(|_| new_task_store_with_sized_table(&engine, &budget_super, (MODULES + 4) as u32))
        .collect();
    let rt = tokio::runtime::Builder::new_current_thread()
        .build()
        .unwrap();
    let t_super = Instant::now();
    rt.block_on(async {
        for (store, task_jit) in &mut async_tasks {
            shared_super
                .sync_task_async(store, &memory, None, task_jit)
                .await
                .unwrap();
        }
    });
    let super_sync_ms = t_super.elapsed().as_secs_f64() * 1000.0;
    let super_metrics = shared_super.sync_metrics();
    assert_eq!(
        super_metrics.super_instances_created, THREADS as u64,
        "must instantiate 1 Super-Module per task instead of {MODULES} micro-modules"
    );
    assert_eq!(
        super_metrics.super_slots_coalesced,
        (THREADS * MODULES) as u64
    );
    assert_eq!(super_metrics.single_instances_created, 0);

    // Spot-check execution on task 0 and task 99 for slot 1 and slot 50.
    for task_idx in [0usize, THREADS - 1] {
        let (store, task_jit) = &mut async_tasks[task_idx];
        for slot_idx in [0usize, MODULES - 1] {
            let f = task_jit
                .table
                .unwrap()
                .get(&mut *store, (slot_idx + 1) as u64)
                .and_then(|r| match r {
                    Ref::Func(f) => f,
                    _ => None,
                })
                .unwrap();
            let got = f
                .typed::<(i64, i64, i64, i64), i64>(&*store)
                .unwrap()
                .call(&mut *store, (0, 0, 0, 0))
                .unwrap();
            assert_eq!(got, blocks[slot_idx].0);
        }
    }

    // 3. Zero-`Box::pin` `try_sync_task_inline` fast paths:
    //    (a) 10,000 up-to-date switch checks -> 100% `UpToDate`, 0 `Box::pin`, 0 locks!
    let t_up = Instant::now();
    for iter in 0..10_000usize {
        let (store, task_jit) = &mut async_tasks[iter % THREADS];
        assert_eq!(
            shared_super.try_sync_task_inline(store, task_jit),
            InlineSyncOutcome::UpToDate
        );
    }
    let up_to_date_ns = t_up.elapsed().as_nanos() as f64 / 10_000.0;

    //    (b) Republish a slot already inside `pack` + free another slot -> ALL 100 threads
    //        complete 100% inline via `try_sync_task_inline` with 0 `Box::pin(ColdJitSyncFuture)`
    //        and 0 `Instance::new_async`!
    let republish_slot = (MODULES + 1) as u32;
    {
        let mut inner = lock_or_recover(&shared_super.core.inner);
        let (_, ep) = shared_super.core.tracker.publish_slot(republish_slot);
        inner.slots.insert(
            republish_slot,
            JitSlotEntry {
                epoch: ep,
                wasm_hash: blocks[0].2,
                semantic_hash: blocks[0].2,
                tier: JitTier::Tier1,
                target: Some(JitSlotTarget::Super(Arc::clone(&pack), blocks[0].2)),
                input_bytes: blocks[0].1.len(),
                charged_native_bytes: 0,
            },
        );
        let (_, clear_ep) = shared_super.core.tracker.clear_slot(1);
        if let Some(e) = inner.slots.get_mut(&1) {
            e.target = None;
            e.epoch = clear_ep;
        }
    }

    let t_inline = Instant::now();
    for (store, task_jit) in &mut async_tasks {
        assert_eq!(
            shared_super.try_sync_task_inline(store, task_jit),
            InlineSyncOutcome::CompletedInline {
                installed_super: 1,
                cleared: 1,
            }
        );
        assert!(!shared_super.needs_sync(task_jit));
    }
    let inline_sync_ms = t_inline.elapsed().as_secs_f64() * 1000.0;

    let instance_reduction_pct = 100.0
        * (1.0
            - (super_metrics.super_instances_created as f64 / single_created_delta as f64));
    let speedup = single_sync_ms / super_sync_ms.max(0.0001);
    eprintln!(
        "[jit bench] 100-thread x 50-module sync: uncoalesced={single_sync_ms:.2}ms ({single_created_delta} instances, {single_locks_delta} budget locks) -> super_coalesced={super_sync_ms:.2}ms ({} instances, -{instance_reduction_pct:.1}% instances, {speedup:.1}x faster) | inline_zero_boxpin_100t={inline_sync_ms:.3}ms (0 Box::pin, 0 Instance::new) | up_to_date_check={up_to_date_ns:.1}ns",
        super_metrics.super_instances_created,
    );
}

#[test]
fn disk_jit_cache_warm_second_session_100pct_hit_rate_across_kwemu_fn_metadata_and_concurrent_sessions() {
    const BLOCKS: usize = 16;

    let _guard = GLOBAL_DISK_CACHE_TEST_LOCK.lock().unwrap();
    let _reset = ResetDiskCacheGuard;

    let dir = tempfile::tempdir().unwrap();
    let (engine, memory) = new_shared_test_jit_env();
    let tag = engine_compat_tag(&engine);

    // Helper appending a `"kwemu.fn"` custom section whose payload simulates PIE/ASLR &
    // dynamic call-discovery metadata shifting between Session 1 and Session 2.
    let with_kwemu_fn_section = |base_wasm: &[u8], session_salt: u64| -> Vec<u8> {
        use wasm_encoder::CustomSection;
        let mut out = base_wasm.to_vec();
        let mut payload = Vec::with_capacity(24);
        payload.extend_from_slice(b"KWFN");
        payload.extend_from_slice(&session_salt.to_le_bytes());
        payload.extend_from_slice(&(session_salt ^ 0x55aa_1234_5678_9abc).to_le_bytes());
        let mut sec_mod = wasm_encoder::Module::new();
        sec_mod.section(&CustomSection {
            name: Cow::Borrowed("kwemu.fn"),
            data: Cow::Borrowed(&payload),
        });
        let sec_bytes = sec_mod.finish();
        // Append raw custom section bytes (skipping 8-byte `\0asm` header of `sec_mod`).
        out.extend_from_slice(&sec_bytes[8..]);
        out
    };

    let pid_salt = (std::process::id() as i64).wrapping_mul(31_337) ^ 0x5a5a_1122;
    let base_blocks: Vec<(i64, Vec<u8>)> = (0..BLOCKS)
        .map(|i| {
            let val = pid_salt + i as i64;
            (val, build_kwemu_const_block_wasm(val))
        })
        .collect();

    // 1. Session 1: cold compile all 16 blocks carrying Session-1 `"kwemu.fn"` metadata.
    configure_disk_jit_cache(dir.path(), &engine);
    let budget1 = Arc::new(Mutex::new(JitBudget::default()));
    let shared1 = SharedJitState::with_budget(true, Arc::clone(&budget1));
    let (mut store1, mut task1) =
        new_task_store_with_sized_table(&engine, &budget1, (BLOCKS + 4) as u32);
    let session1_wasms: Vec<Vec<u8>> = base_blocks
        .iter()
        .enumerate()
        .map(|(i, (_, base))| with_kwemu_fn_section(base, 0x1000_0000 + i as u64))
        .collect();
    for (i, wasm) in session1_wasms.iter().enumerate() {
        assert_eq!(
            shared1.compile(
                &mut store1,
                &engine,
                &memory,
                None,
                &mut task1,
                wasm,
                (i + 1) as u32,
                0,
            ),
            0
        );
    }

    // Single-round default persists all 16 `.cwasm` files directly on first compile!
    assert_eq!(shared1.snapshot().tier0_compiled, 0);
    assert_eq!(shared1.snapshot().tier1_upgraded, 0);

    // 2. Simulate a brand-new OS process (Session 2): wipe in-memory `GLOBAL_JIT_CACHE` and
    //    reload file-backed `.cwasm` entries from disk.
    {
        let mut gcache = lock_or_recover(global_jit_cache());
        gcache.map.clear();
        gcache.lru.clear();
        gcache.total_native_bytes = 0;
    }
    {
        let mut mgr = lock_or_recover(disk_jit_cache_manager());
        mgr.super_builders.clear();
    }
    configure_disk_jit_cache(dir.path(), &engine);

    // Session 2 emits the EXACT same executable Wasm code with DIFFERENT `"kwemu.fn"` metadata
    // (simulating PIE/ASLR PC shifts and dynamic call-order shifts across runs!).
    let budget2 = Arc::new(Mutex::new(JitBudget::default()));
    let shared2 = SharedJitState::with_budget(true, Arc::clone(&budget2));
    let (mut store2, mut task2) =
        new_task_store_with_sized_table(&engine, &budget2, (BLOCKS + 4) as u32);
    for (i, (expected, base)) in base_blocks.iter().enumerate() {
        let session2_wasm = with_kwemu_fn_section(base, 0x9999_0000 + i as u64);
        // Raw SHA-256 differs from Session 1, while canonical codegen hash matches!
        assert_ne!(
            Sha256::digest(&session2_wasm),
            Sha256::digest(&session1_wasms[i])
        );
        assert_eq!(
            canonical_codegen_wasm_hash(&session2_wasm),
            canonical_codegen_wasm_hash(&session1_wasms[i])
        );
        let slot = (i + 1) as u32;
        assert_eq!(
            shared2.compile(
                &mut store2,
                &engine,
                &memory,
                None,
                &mut task2,
                &session2_wasm,
                slot,
                0,
            ),
            0
        );
        let f = task2
            .table
            .unwrap()
            .get(&mut store2, u64::from(slot))
            .and_then(|r| match r {
                Ref::Func(f) => f,
                _ => None,
            })
            .unwrap();
        assert_eq!(
            f.typed::<(i64, i64, i64, i64), i64>(&store2)
                .unwrap()
                .call(&mut store2, (0, 0, 0, 0))
                .unwrap(),
            *expected
        );
    }

    let snap2 = shared2.snapshot();
    assert_eq!(
        snap2.disk_cache_hits, BLOCKS as u64,
        "Session 2 must hit persistent DiskJitCache 100% ({BLOCKS}/{BLOCKS}) even when kwemu.fn metadata shifts, got {snap2:?}"
    );
    assert_eq!(snap2.tier0_compiled, 0);

    // 3. Verify two concurrent atomic `.cwasm` writers targeting the SAME directory do not
    //    corrupt each other and remain immediately visible to sibling sessions.
    let conc_dir = tempfile::tempdir().unwrap();
    let h_a = [0xAAu8; 32];
    let h_b = [0xBBu8; 32];
    let p_a = cwasm_file_path_for(conc_dir.path(), &tag, &h_a);
    let p_b = cwasm_file_path_for(conc_dir.path(), &tag, &h_b);
    write_private_cwasm_atomic(&p_a, b"cwasm-payload-from-session-a").unwrap();
    write_private_cwasm_atomic(&p_b, b"cwasm-payload-from-session-b").unwrap();
    assert_eq!(fs::read(&p_a).unwrap(), b"cwasm-payload-from-session-a");
    assert_eq!(fs::read(&p_b).unwrap(), b"cwasm-payload-from-session-b");
    eprintln!(
        "[jit bench] File-backed .cwasm warm Session-2 hit rate: 100.0% ({}/{BLOCKS} hits across mutated kwemu.fn metadata, 0 tier0 compiles)",
        snap2.disk_cache_hits
    );
}

#[test]
fn global_jit_cache_enforces_tiny256_tight512_lru_budget_and_file_backed_deserialize_file() {
    use crate::wasm_os::mem_pressure::{
        CoordinatorConfig, LimitSource, MIB, MemoryPressureCoordinator, MemoryProbe,
        MemoryProbeSnapshot, PressureThresholds,
    };

    struct FixedProbe {
        limit_bytes: u64,
        usage_bytes: AtomicU64,
    }
    impl MemoryProbe for FixedProbe {
        fn sample(&self) -> MemoryProbeSnapshot {
            let usage = self.usage_bytes.load(Ordering::Relaxed);
            MemoryProbeSnapshot {
                limit_bytes: self.limit_bytes,
                usage_bytes: usage,
                resident_bytes: usage,
                phys_footprint_bytes: usage,
                host_total_bytes: self.limit_bytes,
                host_available_bytes: self.limit_bytes.saturating_sub(usage),
                source: LimitSource::EnvOverride,
            }
        }
    }

    let _guard = GLOBAL_DISK_CACHE_TEST_LOCK.lock().unwrap();
    let _reset = ResetDiskCacheGuard;

    // 1. Verify strict `Tiny256 = 16 MiB` and `Tight512 = 32 MiB` LRU caps & Soft pressure eviction.
    let (engine, memory) = new_shared_test_jit_env();
    let sample_mod = Module::new(&engine, build_const_jit_wasm(777, false)).unwrap();

    let mut local_cache = GlobalJitModuleCache::default();
    assert_eq!(local_cache.set_budget_for_tier(ContainerMemoryTier::Tiny256), 0);
    assert_eq!(local_cache.effective_max_bytes(), 16 * 1024 * 1024);

    // Insert 5 entries of 4 MiB each (20 MiB total) -> must evict oldest to stay <= 16 MiB!
    let mut keys = Vec::new();
    for i in 0..5u8 {
        let key = [i + 1; 32];
        keys.push(key);
        local_cache.insert(
            key,
            CachedJitModule {
                module: sample_mod.clone(),
                import_layout: JitImportLayout::NONE,
                native_bytes: 4 * 1024 * 1024,
                tier: JitTier::Tier1,
                raw_wasm_hash: key,
            },
        );
        // Touch key 1 so it stays hottest when key 0 is evicted.
        if i == 3 {
            let _ = local_cache.get(&keys[1], &engine);
        }
    }
    assert!(local_cache.total_native_bytes <= 16 * 1024 * 1024);
    assert_eq!(local_cache.map.len(), 4);
    assert!(local_cache.get(&keys[0], &engine).is_none(), "oldest cold entry must be evicted");
    assert!(local_cache.get(&keys[1], &engine).is_some(), "hot touched entry must stay resident");

    // Tight512 tier enforces 32 MiB cap.
    assert_eq!(local_cache.set_budget_for_tier(ContainerMemoryTier::Tight512), 0);
    assert_eq!(local_cache.effective_max_bytes(), 32 * 1024 * 1024);

    // 2. Verify `register_global_jit_cache_shedder` on a Tiny256 coordinator at `PressureLevel::Soft`.
    let soft_probe = Arc::new(FixedProbe {
        limit_bytes: 256 * MIB,
        usage_bytes: AtomicU64::new(192 * MIB), // 75% -> PressureLevel::Soft
    });
    let coord = MemoryPressureCoordinator::new(
        Arc::clone(&soft_probe) as Arc<dyn MemoryProbe>,
        CoordinatorConfig {
            thresholds: PressureThresholds::default(),
            ..CoordinatorConfig::default()
        },
    );
    assert_eq!(coord.container_tier(), ContainerMemoryTier::Tiny256);
    let shedder_id = register_global_jit_cache_shedder(&coord);

    // Seed synthetic entries into GLOBAL_JIT_CACHE and verify Soft pressure reclaims LRU bytes!
    let synth_keys: Vec<[u8; 32]> = (0..6u8).map(|i| [0xE0 + i; 32]).collect();
    {
        let mut gcache = lock_or_recover(global_jit_cache());
        gcache.max_bytes_override = Some(64 * 1024 * 1024);
        for &k in &synth_keys {
            gcache.insert(
                k,
                CachedJitModule {
                    module: sample_mod.clone(),
                    import_layout: JitImportLayout::NONE,
                    native_bytes: 4 * 1024 * 1024,
                    tier: JitTier::Tier1,
                    raw_wasm_hash: k,
                },
            );
        }
    }
    let report = coord.reconcile_now();
    assert_eq!(report.level_before, PressureLevel::Soft);
    assert!(
        report.reclaimed_bytes > 0,
        "Soft pressure on Tiny256 must reclaim cold GlobalJitModuleCache LRU bytes"
    );
    {
        let mut gcache = lock_or_recover(global_jit_cache());
        assert!(gcache.total_native_bytes <= 16 * 1024 * 1024);
        for &k in &synth_keys {
            gcache.remove_semantic_hash(&k);
        }
        gcache.max_bytes_override = None;
    }
    assert!(coord.unregister_shedder(shedder_id));

    // 3. Verify file-backed `.cwasm` persistence + zero-copy `Module::deserialize_file` reload!
    let dir = tempfile::tempdir().unwrap();
    configure_disk_jit_cache(dir.path(), &engine);

    let salt = (std::process::id() as i64).wrapping_mul(9_973) ^ 0x4242_0001;
    let wasm = build_kwemu_const_block_wasm(salt);
    let wasm_hash: [u8; 32] = Sha256::digest(&wasm).into();

    let budget1 = Arc::new(Mutex::new(JitBudget::default()));
    let shared1 = SharedJitState::with_dual_speed_config(true, Arc::clone(&budget1), true, 0);
    let (mut store1, mut task1) = new_task_store_with_table(&engine, &budget1);
    assert_eq!(
        shared1.compile(&mut store1, &engine, &memory, None, &mut task1, &wasm, 1, 0),
        0
    );
    let deadline = Instant::now() + Duration::from_secs(10);
    while shared1.snapshot().tier1_upgraded < 1 && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(5));
    }
    assert_eq!(shared1.snapshot().tier1_upgraded, 1);

    // Confirm `.cwasm` file exists on disk with private permissions!
    let tag = engine_compat_tag(&engine);
    let cwasm_path = cwasm_file_path_for(dir.path(), &tag, &wasm_hash);
    assert!(
        cwasm_path.is_file(),
        "expected file-backed .cwasm at {}",
        cwasm_path.display()
    );

    // Clear in-memory cache; Session 2 MUST hit via `Module::deserialize_file`!
    {
        let mut gcache = lock_or_recover(global_jit_cache());
        gcache.remove_semantic_hash(&wasm_hash);
    }
    {
        let mut mgr = lock_or_recover(disk_jit_cache_manager());
        mgr.super_builders.clear();
    }
    configure_disk_jit_cache(dir.path(), &engine);

    let hits_before = file_backed_cwasm_hits();
    let budget2 = Arc::new(Mutex::new(JitBudget::default()));
    let shared2 = SharedJitState::with_budget(true, Arc::clone(&budget2));
    let (mut store2, mut task2) = new_task_store_with_table(&engine, &budget2);
    assert_eq!(
        shared2.compile(&mut store2, &engine, &memory, None, &mut task2, &wasm, 1, 0),
        0
    );
    assert_eq!(shared2.snapshot().disk_cache_hits, 1);
    assert!(
        file_backed_cwasm_hits() > hits_before,
        "expected zero-copy Module::deserialize_file hit from disk .cwasm"
    );
    let f = task2
        .table
        .unwrap()
        .get(&mut store2, 1)
        .and_then(|r| match r {
            Ref::Func(f) => f,
            _ => None,
        })
        .unwrap();
    assert_eq!(
        f.typed::<(i64, i64, i64, i64), i64>(&store2)
            .unwrap()
            .call(&mut store2, (0, 0, 0, 0))
            .unwrap(),
        salt
    );
}

#[test]
fn tier1_queue_cap_worker_scaling_and_lookup_pc_tier0_retry() {
    assert_eq!(TIER1_QUEUE_CAP, 2048);
    assert_eq!(TIER1_QUEUE_CAP, MAX_GLOBAL_JIT_CACHE_ENTRIES);

    assert_eq!(tier1_worker_count(1), 1);
    assert_eq!(tier1_worker_count(2), 1);
    assert_eq!(tier1_worker_count(3), 1);
    assert_eq!(tier1_worker_count(4), 2);
    assert_eq!(tier1_worker_count(6), 3);
    assert_eq!(tier1_worker_count(8), 4);
    assert_eq!(tier1_worker_count(16), 4);

    let (engine, memory) = new_shared_test_jit_env();

    // 1. Sync `compile_for_pc`: seed a Tier-0 `CrossVcpuTarget::Single` entry into `by_pc`
    //    without enqueueing Tier-1 (simulating an earlier dropped Tier-1 queue job), then verify
    //    `lookup_pc` hit retries `enqueue_tier1_upgrade` and promotes both slot & index to Tier-1.
    let budget_sync = Arc::new(Mutex::new(JitBudget::default()));
    let shared_sync =
        SharedJitState::with_dual_speed_config(true, Arc::clone(&budget_sync), true, 0);
    let (mut store_sync, mut task_sync) = new_task_store_with_table(&engine, &budget_sync);

    let ret_sync = ((std::process::id() as i32).wrapping_mul(97)) ^ 0x5151_2424;
    let wasm_sync = build_const_jit_wasm(ret_sync, false);
    let hash_sync: [u8; 32] = Sha256::digest(&wasm_sync).into();
    let (t0_mod_sync, t0_tier_sync) = compile_tier0(&engine, &wasm_sync).unwrap();
    assert_eq!(t0_tier_sync, JitTier::Tier0);
    let layout_sync = inspect_jit_import_layout(&t0_mod_sync).unwrap();
    let pc_sync = 0x0040_1000u64;
    let epoch_sync = 7u64;
    shared_sync.cross_vcpu_index().insert_pc(
        GuestCodeKey {
            guest_pc: pc_sync,
            code_epoch: epoch_sync,
        },
        CrossVcpuCompiledSlot {
            wasm_hash: hash_sync,
            semantic_hash: hash_sync,
            target: CrossVcpuTarget::Single(t0_mod_sync, layout_sync),
            tier: JitTier::Tier0,
            native_bytes: 0,
            compiled_by_vcpu: 0,
            code_epoch: epoch_sync,
        },
    );

    assert_eq!(
        shared_sync.compile_for_pc(
            &mut store_sync,
            &engine,
            &memory,
            None,
            &mut task_sync,
            pc_sync,
            epoch_sync,
            &wasm_sync,
            1,
            0,
        ),
        0
    );
    assert_eq!(
        shared_sync.cross_vcpu_stats().duplicate_compiles_avoided,
        1,
        "compile_for_pc must hit the cross-vCPU lookup_pc fast path"
    );

    let deadline = Instant::now() + Duration::from_secs(10);
    while shared_sync.snapshot().tier1_upgraded == 0 && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(5));
    }
    assert_eq!(
        shared_sync.snapshot().tier1_upgraded,
        1,
        "lookup_pc Tier-0 hit in compile_inner_sync must re-enqueue Tier-1 upgrade"
    );
    let promoted_sync = shared_sync
        .cross_vcpu_index()
        .lookup_pc(pc_sync, epoch_sync, &engine)
        .expect("by_pc entry must remain present");
    assert_eq!(promoted_sync.tier, JitTier::Tier1);

    // 2. Async `compile_for_pc_async`: identical Tier-0 retry guarantee inside async fibers.
    let budget_async = Arc::new(Mutex::new(JitBudget::default()));
    let shared_async =
        SharedJitState::with_dual_speed_config(true, Arc::clone(&budget_async), true, 0);
    let (mut store_async, mut task_async) = new_task_store_with_table(&engine, &budget_async);

    let ret_async = ((std::process::id() as i32).wrapping_mul(101)) ^ 0x6262_3535;
    let wasm_async = build_const_jit_wasm(ret_async, false);
    let hash_async: [u8; 32] = Sha256::digest(&wasm_async).into();
    let (t0_mod_async, t0_tier_async) = compile_tier0(&engine, &wasm_async).unwrap();
    assert_eq!(t0_tier_async, JitTier::Tier0);
    let layout_async = inspect_jit_import_layout(&t0_mod_async).unwrap();
    let pc_async = 0x0040_2000u64;
    let epoch_async = 9u64;
    shared_async.cross_vcpu_index().insert_pc(
        GuestCodeKey {
            guest_pc: pc_async,
            code_epoch: epoch_async,
        },
        CrossVcpuCompiledSlot {
            wasm_hash: hash_async,
            semantic_hash: hash_async,
            target: CrossVcpuTarget::Single(t0_mod_async, layout_async),
            tier: JitTier::Tier0,
            native_bytes: 0,
            compiled_by_vcpu: 0,
            code_epoch: epoch_async,
        },
    );

    let rt = tokio::runtime::Builder::new_current_thread()
        .build()
        .unwrap();
    let rc_async = rt.block_on(shared_async.compile_for_pc_async(
        &mut store_async,
        &engine,
        &memory,
        None,
        &mut task_async,
        pc_async,
        epoch_async,
        &wasm_async,
        2,
        0,
    ));
    assert_eq!(rc_async, 0);
    assert_eq!(
        shared_async.cross_vcpu_stats().duplicate_compiles_avoided,
        1,
        "compile_for_pc_async must hit the cross-vCPU lookup_pc fast path"
    );

    let deadline = Instant::now() + Duration::from_secs(10);
    while shared_async.snapshot().tier1_upgraded == 0 && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(5));
    }
    assert_eq!(
        shared_async.snapshot().tier1_upgraded,
        1,
        "lookup_pc Tier-0 hit in compile_inner_async must re-enqueue Tier-1 upgrade"
    );
    let promoted_async = shared_async
        .cross_vcpu_index()
        .lookup_pc(pc_async, epoch_async, &engine)
        .expect("by_pc entry must remain present");
    assert_eq!(promoted_async.tier, JitTier::Tier1);
}

#[test]
fn dump_hot_wasm_env_parsing_and_safe_dumping() {
    use crate::wasm_os::super_jit::{
        FN_FLAG_FRAGMENT, FN_FLAG_RO_SEALED, FnFragmentMeta, KWEMU_FN_VERSION,
        append_fn_meta_section,
    };

    assert_eq!(ENV_DUMP_HOT_WASM, "NANOCELL_OS_DUMP_HOT_WASM");
    assert_eq!(parse_dump_hot_wasm_dir(None), None);
    assert_eq!(parse_dump_hot_wasm_dir(Some("")), None);
    assert_eq!(parse_dump_hot_wasm_dir(Some("   \t\n ")), None);
    assert_eq!(
        parse_dump_hot_wasm_dir(Some(" /tmp/nanocell-hot-wat ")),
        Some(PathBuf::from("/tmp/nanocell-hot-wat"))
    );

    let tmp = tempfile::tempdir().expect("tempdir");
    let dump_dir = tmp.path().join("hot-wat");
    let mut state = HotWasmDumpState::default();

    // 1. Plain single-block Wasm module without `kwemu.fn` custom section.
    let base_wasm = build_const_jit_wasm(7, false);
    let dumped_plain = dump_hot_wasm_to_dir(&dump_dir, &mut state, 12, &base_wasm, 345, 2)
        .expect("first module must dump");
    assert_eq!(
        dumped_plain.file_name().and_then(|n| n.to_str()),
        Some(format!("slot_12_pc_0_{}B.wasm", base_wasm.len()).as_str())
    );
    assert_eq!(fs::read(&dumped_plain).unwrap(), base_wasm);

    // 2. Identical Wasm bytes are deduplicated cleanly.
    assert!(
        dump_hot_wasm_to_dir(&dump_dir, &mut state, 13, &base_wasm, 111, 2).is_none(),
        "duplicate module hash must not be dumped twice"
    );

    // 3. Region module carrying `kwemu.fn` + `kwemu.ro` metadata.
    let meta = FnFragmentMeta {
        version: KWEMU_FN_VERSION,
        flags: FN_FLAG_FRAGMENT | FN_FLAG_RO_SEALED,
        fn_entry_pc: 0x0040_1000,
        entry_pc: 0x0040_1080,
        insn_count: 64,
        member_pcs: vec![0x0040_1080, 0x0040_10a0, 0x0040_10c0],
        internal_exit_pcs: vec![0x0040_1100],
        explicit_section: true,
    };
    let region_wasm = append_fn_meta_section(&base_wasm, &meta).expect("append kwemu.fn");
    let dumped_region = dump_hot_wasm_to_dir(&dump_dir, &mut state, 42, &region_wasm, 987, 2)
        .expect("region module must dump");
    assert_eq!(
        dumped_region.file_name().and_then(|n| n.to_str()),
        Some(format!("slot_42_pc_401080_{}B.wasm", region_wasm.len()).as_str())
    );
    assert_eq!(fs::read(&dumped_region).unwrap(), region_wasm);

    // 4. Cap enforcement prevents unbounded disk growth.
    let third_wasm = build_const_jit_wasm(99, false);
    assert!(
        dump_hot_wasm_to_dir(&dump_dir, &mut state, 43, &third_wasm, 50, 2).is_none(),
        "dumping must stop once max_modules cap is reached"
    );

    // 5. Verify `manifest.jsonl` records exact structured JSONL fields.
    let manifest_raw = fs::read_to_string(dump_dir.join("manifest.jsonl")).unwrap();
    let lines: Vec<serde_json::Value> = manifest_raw
        .lines()
        .map(|l| serde_json::from_str(l).expect("valid JSONL line"))
        .collect();
    assert_eq!(lines.len(), 2);
    assert_eq!(lines[0]["slot"], 12);
    assert_eq!(lines[0]["pc"], "0x0");
    assert_eq!(lines[0]["wasm_bytes"], base_wasm.len());
    assert_eq!(lines[0]["compile_us"], 345);
    assert_eq!(lines[0]["is_region"], false);
    assert_eq!(lines[0]["is_ro_sealed"], false);
    assert_eq!(lines[0]["member_count"], 1);

    assert_eq!(lines[1]["slot"], 42);
    assert_eq!(lines[1]["pc"], "0x401080");
    assert_eq!(lines[1]["wasm_bytes"], region_wasm.len());
    assert_eq!(lines[1]["compile_us"], 987);
    assert_eq!(lines[1]["is_region"], true);
    assert_eq!(lines[1]["is_ro_sealed"], true);
    assert_eq!(lines[1]["member_count"], 3);
}

#[test]
fn dual_speed_jit_fast_tier0_vs_tier2_hot_engine_compat_and_telemetry() {
    use wasm_encoder::{BranchHint as EncBranchHint, BranchHints, Section};

    assert!(!parse_dual_speed_jit_flag(None));
    assert!(parse_dual_speed_jit_flag(Some("1")));
    assert!(parse_dual_speed_jit_flag(Some("true")));
    assert!(!parse_dual_speed_jit_flag(Some("0")));
    assert!(!parse_dual_speed_jit_flag(Some("false")));
    assert!(!parse_super_jit_flag(None));
    assert!(parse_super_jit_flag(Some("1")));
    assert!(!parse_super_jit_flag(Some("0")));
    assert_eq!(parse_tier2_min_bytes(None), DEFAULT_TIER2_IMMEDIATE_MIN_BYTES);
    assert_eq!(parse_tier2_min_bytes(Some("1024")), 1024);
    assert_eq!(parse_tier2_min_bytes(Some("0")), 0);
    assert_eq!(
        parse_disk_cwasm_max_bytes(None),
        DEFAULT_DISK_CWASM_MAX_BYTES
    );
    assert_eq!(parse_disk_cwasm_max_bytes(Some("16777216")), 16_777_216);

    let (engine, memory) = new_shared_test_jit_env();
    let tier0 = tier0_jit_engine().expect("tier0 engine");
    let (tier2, _inlining_enabled) = tier2_hot_jit_engine_with_info().expect("tier2 engine");

    // Tier-2 hot engine (`wasm_branch_hinting(false)` by default) must still be binary
    // ABI-compatible with `shared_engine()`: verify direct `tier2.precompile_module` output
    // deserializes cleanly into `shared_engine()` even when its `engine_compat_tag` differs
    // on non-ABI compiler flags like `branch_hinting`.
    assert!(
        !jit_branch_hinting_enabled(),
        "tier2 branch hinting should default to false"
    );
    let probe_pre = tier2
        .precompile_module(&[
            0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x04, 0x01, 0x60, 0x00, 0x00,
            0x03, 0x02, 0x01, 0x00, 0x07, 0x05, 0x01, 0x01, b'f', 0x00, 0x00, 0x0a, 0x04, 0x01,
            0x02, 0x00, 0x0b,
        ])
        .expect("tier2 probe precompile");
    // SAFETY: produced in-process by `tier2_hot_jit_engine_with_info()`.
    unsafe { Module::deserialize(&engine, &probe_pre) }
        .expect("tier2 probe must deserialize into shared_engine");

    // Verify a nontrivial block WITH `metadata.code.branch_hint` compiles cleanly on BOTH
    // Tier-0 (`branch_hinting(false)`) and Tier-2 (`OptLevel::Speed` + `Backtracking`) and
    // deserializes cleanly into `shared_engine()` with identical runtime outputs.
    let mut wasm = build_nontrivial_jit_wasm(
        ((std::process::id() as i64).wrapping_mul(131)) ^ 0x2244_6688,
        3,
        64,
    );
    assert!(wasm.len() >= DEFAULT_TIER2_IMMEDIATE_MIN_BYTES);
    let mut bh = BranchHints::new();
    bh.function_hints(
        0,
        [EncBranchHint {
            branch_func_offset: 0,
            branch_hint_value: 1,
        }],
    );
    bh.append_to(&mut wasm);

    let t0_bytes = tier0.precompile_module(&wasm).expect("tier0 precompile");
    // SAFETY: produced in-process by `tier0_jit_engine()`.
    let t0_mod = unsafe { Module::deserialize(&engine, &t0_bytes).expect("tier0 deserialize") };
    let t2_bytes = precompile_tier2_hot(&engine, &wasm).expect("tier2 precompile");
    // SAFETY: produced in-process by `precompile_tier2_hot()`.
    let t2_mod = unsafe { Module::deserialize(&engine, &t2_bytes).expect("tier2 deserialize") };

    let mut store = new_store(&engine);
    let out0 = Instance::new(&mut store, &t0_mod, &[Extern::SharedMemory(memory.clone())])
        .unwrap()
        .get_typed_func::<i64, i64>(&mut store, "f")
        .unwrap()
        .call(&mut store, 77)
        .unwrap();
    let out2 = Instance::new(&mut store, &t2_mod, &[Extern::SharedMemory(memory.clone())])
        .unwrap()
        .get_typed_func::<i64, i64>(&mut store, "f")
        .unwrap()
        .call(&mut store, 77)
        .unwrap();
    assert_eq!(out0, out2);

    // Compare `dual_speed = false` (single-speed) vs `dual_speed = true` (fast Tier-0 + Tier-2)
    // telemetry counters on two distinct nontrivial blocks.
    let wasm_single = build_nontrivial_jit_wasm(
        ((std::process::id() as i64).wrapping_mul(137)) ^ 0x1111_2222,
        2,
        64,
    );
    let budget_s = Arc::new(Mutex::new(JitBudget::default()));
    let shared_s = SharedJitState::with_dual_speed_config(
        true,
        Arc::clone(&budget_s),
        false,
        DEFAULT_TIER2_IMMEDIATE_MIN_BYTES,
    );
    let (mut store_s, mut task_s) = new_task_store_with_table(&engine, &budget_s);
    assert_eq!(
        shared_s.compile(&mut store_s, &engine, &memory, None, &mut task_s, &wasm_single, 1, 0),
        0
    );
    let tel_s = shared_s.dual_speed_telemetry();
    assert!(!tel_s.dual_speed_enabled);
    assert_eq!(tel_s.tier0_fast_compiles, 0);
    assert_eq!(tel_s.single_speed_compiles, 1);

    let wasm_dual = build_nontrivial_jit_wasm(
        ((std::process::id() as i64).wrapping_mul(139)) ^ 0x3333_4444,
        2,
        64,
    );
    let budget_d = Arc::new(Mutex::new(JitBudget::default()));
    let shared_d = SharedJitState::with_dual_speed_config(
        true,
        Arc::clone(&budget_d),
        true,
        DEFAULT_TIER2_IMMEDIATE_MIN_BYTES,
    );
    let (mut store_d, mut task_d) = new_task_store_with_table(&engine, &budget_d);
    assert_eq!(
        shared_d.compile(&mut store_d, &engine, &memory, None, &mut task_d, &wasm_dual, 1, 0),
        0
    );
    let deadline = Instant::now() + Duration::from_secs(10);
    while shared_d.dual_speed_telemetry().tier2_hot_upgrades == 0 && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(5));
    }
    let tel_d = shared_d.dual_speed_telemetry();
    assert!(tel_d.dual_speed_enabled);
    assert_eq!(tel_d.tier0_fast_compiles, 1);
    assert_eq!(tel_d.tier2_hot_upgrades, 1);
    assert!(dual_speed_jit_telemetry().tier0_fast_compiles >= 1);
    assert!(dual_speed_jit_telemetry().tier2_hot_upgrades >= 1);
}

#[test]
fn selective_hot_promotion_defers_tiny_oneshot_and_promotes_on_rehit_size_or_region() {
    use crate::wasm_os::super_jit::{
        FN_FLAG_FRAGMENT, FnFragmentMeta, KWEMU_FN_VERSION, append_fn_meta_section,
    };

    let (engine, memory) = new_shared_test_jit_env();
    let budget = Arc::new(Mutex::new(JitBudget::default()));
    let shared = SharedJitState::with_dual_speed_config(
        true,
        Arc::clone(&budget),
        true,
        DEFAULT_TIER2_IMMEDIATE_MIN_BYTES,
    );
    let (mut store, mut task) = new_task_store_with_table(&engine, &budget);

    // 1. Tiny 1-shot cold block (< 512 B, no `kwemu.fn` metadata): stays at Tier-0 and does
    //    NOT waste background Tier-2 CPU on first hit!
    let tiny_ret = ((std::process::id() as i32).wrapping_mul(149)) ^ 0x55aa_0001;
    let tiny_wasm = build_const_jit_wasm(tiny_ret, false);
    assert!(tiny_wasm.len() < DEFAULT_TIER2_IMMEDIATE_MIN_BYTES);
    assert_eq!(
        classify_tier2_promotion(&tiny_wasm, 1, DEFAULT_TIER2_IMMEDIATE_MIN_BYTES),
        Tier2PromotionDecision::DeferCold
    );
    assert_eq!(
        shared.compile(&mut store, &engine, &memory, None, &mut task, &tiny_wasm, 1, 0),
        0
    );
    let tel_after_cold = shared.dual_speed_telemetry();
    assert_eq!(tel_after_cold.tier0_fast_compiles, 1);
    assert_eq!(tel_after_cold.tier2_skipped_cold, 1);
    assert_eq!(tel_after_cold.tier2_hot_upgrades, 0);

    // 2. Re-hit (2nd install of the same tiny block) promotes immediately to Tier-2!
    assert_eq!(
        classify_tier2_promotion(&tiny_wasm, 2, DEFAULT_TIER2_IMMEDIATE_MIN_BYTES),
        Tier2PromotionDecision::Promote {
            high_priority: true
        }
    );
    assert_eq!(
        shared.compile(&mut store, &engine, &memory, None, &mut task, &tiny_wasm, 2, 0),
        0
    );
    let deadline = Instant::now() + Duration::from_secs(10);
    while shared.dual_speed_telemetry().tier2_hot_upgrades < 1 && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(5));
    }
    assert_eq!(shared.dual_speed_telemetry().tier2_hot_upgrades, 1);

    // 3. Small multi-member region carrying `kwemu.fn` metadata promotes immediately on 1st hit!
    let reg_ret = ((std::process::id() as i32).wrapping_mul(151)) ^ 0x55aa_0002;
    let reg_base = build_const_jit_wasm(reg_ret, false);
    let meta = FnFragmentMeta {
        version: KWEMU_FN_VERSION,
        flags: FN_FLAG_FRAGMENT,
        fn_entry_pc: 0x40_4000,
        entry_pc: 0x40_4000,
        insn_count: 24,
        member_pcs: vec![0x40_4000, 0x40_4020],
        internal_exit_pcs: vec![0x40_4040],
        explicit_section: true,
    };
    let reg_wasm = append_fn_meta_section(&reg_base, &meta).unwrap();
    assert!(reg_wasm.len() < DEFAULT_TIER2_IMMEDIATE_MIN_BYTES);
    assert_eq!(
        classify_tier2_promotion(&reg_wasm, 1, DEFAULT_TIER2_IMMEDIATE_MIN_BYTES),
        Tier2PromotionDecision::Promote {
            high_priority: true
        }
    );
    assert_eq!(
        shared.compile(&mut store, &engine, &memory, None, &mut task, &reg_wasm, 3, 0),
        0
    );
    let deadline = Instant::now() + Duration::from_secs(10);
    while shared.dual_speed_telemetry().tier2_hot_upgrades < 2 && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(5));
    }
    assert_eq!(shared.dual_speed_telemetry().tier2_hot_upgrades, 2);
}

#[test]
fn tier1_queue_backpressure_never_drops_hot_tier3_promotions() {
    let (engine, _memory) = new_shared_test_jit_env();
    let budget = Arc::new(Mutex::new(JitBudget::default()));
    let shared = SharedJitState::with_budget(true, Arc::clone(&budget));

    // Capacity 1 normal queue + 2 reserved hot overflow slots.
    let dispatcher = Tier1Dispatcher::new_with_capacities(1, 2);
    let wasm_norm1 = build_const_jit_wasm(
        ((std::process::id() as i32).wrapping_mul(157)) ^ 0x7000_0001,
        false,
    );
    let wasm_norm2 = build_const_jit_wasm(
        ((std::process::id() as i32).wrapping_mul(163)) ^ 0x7000_0002,
        false,
    );
    let wasm_hot = build_const_jit_wasm(
        ((std::process::id() as i32).wrapping_mul(167)) ^ 0x7000_0003,
        false,
    );
    let h_n1: [u8; 32] = Sha256::digest(&wasm_norm1).into();
    let h_n2: [u8; 32] = Sha256::digest(&wasm_norm2).into();
    let h_hot: [u8; 32] = Sha256::digest(&wasm_hot).into();

    // Fill normal queue to cap=1.
    dispatcher.enqueue(
        h_n1,
        h_n1,
        &wasm_norm1,
        &engine,
        false,
        1,
        Arc::downgrade(&shared.core),
        false,
    );
    assert_eq!(dispatcher.queue_depth(), 1);
    assert_eq!(dispatcher.dropped(), 0);

    // Second normal job is dropped under backpressure.
    dispatcher.enqueue(
        h_n2,
        h_n2,
        &wasm_norm2,
        &engine,
        false,
        2,
        Arc::downgrade(&shared.core),
        false,
    );
    assert_eq!(dispatcher.dropped(), 1);
    assert_eq!(dispatcher.queue_depth(), 1);

    // High-priority hot Tier-3 promotion MUST be accepted via reserved overflow headroom!
    dispatcher.enqueue(
        h_hot,
        h_hot,
        &wasm_hot,
        &engine,
        false,
        3,
        Arc::downgrade(&shared.core),
        true,
    );
    assert_eq!(dispatcher.dropped(), 1);
    assert_eq!(dispatcher.overflow_queued(), 1);
    assert_eq!(dispatcher.queue_depth(), 2);

    // Verify hot queue is dequeued BEFORE normal queue.
    {
        let st = lock_or_recover(&dispatcher.state.0);
        assert_eq!(st.hot_queue.front().map(|j| j.wasm_hash), Some(h_hot));
        assert_eq!(st.normal_queue.front().map(|j| j.wasm_hash), Some(h_n1));
    }

    let worker_state = Arc::clone(&dispatcher.state);
    let worker_depth = Arc::clone(&dispatcher.tier1_queue_depth);
    let worker = std::thread::spawn(move || {
        run_tier1_worker(worker_state, worker_depth);
    });
    let depth_check = Arc::clone(&dispatcher.tier1_queue_depth);
    drop(dispatcher);
    worker.join().unwrap();
    assert_eq!(depth_check.load(Ordering::Relaxed), 0);
}

#[test]
fn tier3_disk_cwasm_self_healing_bounded_lru_and_super_jit_caps_parity() {
    let _guard = GLOBAL_DISK_CACHE_TEST_LOCK.lock().unwrap();
    let _reset = ResetDiskCacheGuard;

    // 1. Verify `super_jit_caps(has_hw_mmu)` parity with `compute_jit_caps(false, has_hw_mmu)`
    //    including `CAP_RO_ZERO_SMC` (`1 << 18`) and `CAP_HW_MMU_EXACT` (`1 << 19`).
    assert_eq!(super_jit_caps(true), compute_jit_caps(false, true) as u32);
    assert_eq!(super_jit_caps(false), compute_jit_caps(false, false) as u32);
    if ro_zero_smc_enabled() {
        assert_ne!(
            super_jit_caps(true) & (CAP_RO_ZERO_SMC as u32),
            0,
            "super_jit_caps(true) must include CAP_RO_ZERO_SMC (1 << 18)"
        );
        assert_ne!(
            super_jit_caps(false) & (CAP_RO_ZERO_SMC as u32),
            0,
            "super_jit_caps(false) must include CAP_RO_ZERO_SMC (1 << 18) independent of CAP_HW_MMU"
        );
    }
    if no_warm_enabled() {
        assert_ne!(
            super_jit_caps(true) & (CAP_NO_WARM as u32),
            0,
            "super_jit_caps(true) must include CAP_NO_WARM (1 << 20)"
        );
        assert_ne!(
            super_jit_caps(false) & (CAP_NO_WARM as u32),
            0,
            "super_jit_caps(false) must include CAP_NO_WARM (1 << 20)"
        );
    }

    // 2. Self-healing corruption recovery on BOTH `try_load_file_backed_cwasm` AND
    //    `persist_and_load_file_backed_cwasm`.
    let dir = tempfile::tempdir().unwrap();
    let (engine, _memory) = new_shared_test_jit_env();
    let tag = engine_compat_tag(&engine);
    configure_disk_jit_cache(dir.path(), &engine);

    let wasm = build_nontrivial_jit_wasm(
        ((std::process::id() as i64).wrapping_mul(173)) ^ 0x6162_6364,
        2,
        32,
    );
    let wasm_hash: [u8; 32] = Sha256::digest(&wasm).into();
    let path = cwasm_file_path_for(dir.path(), &tag, &wasm_hash);

    // Seed corrupt garbage at the target private `.cwasm` path.
    write_private_cwasm_atomic(&path, b"not-a-valid-cwasm-header-garbage-bytes").unwrap();
    assert!(path.is_file());

    let healed_before = dual_speed_jit_telemetry().tier3_corrupt_healed;
    assert!(
        try_load_file_backed_cwasm(&engine, &wasm_hash, None).is_none(),
        "corrupt .cwasm must fail deserialization cleanly"
    );
    assert!(
        !path.exists(),
        "try_load_file_backed_cwasm must self-heal by removing corrupt .cwasm"
    );
    assert!(dual_speed_jit_telemetry().tier3_corrupt_healed > healed_before);

    // Also test self-healing inside `persist_and_load_file_backed_cwasm` when a pre-existing
    // corrupt file sits at `path` (which `write_private_cwasm_atomic`'s fast-path would skip).
    write_private_cwasm_atomic(&path, b"corrupt-preexisting-cwasm-payload").unwrap();
    let valid_precompiled = precompile_tier2_hot(&engine, &wasm).unwrap();
    let healed_before_persist = dual_speed_jit_telemetry().tier3_corrupt_healed;
    let recovered = persist_and_load_file_backed_cwasm(&engine, &wasm_hash, &valid_precompiled)
        .expect("persist_and_load_file_backed_cwasm must self-heal corrupt existing file");
    assert!(recovered.image_range().end > recovered.image_range().start);
    assert!(dual_speed_jit_telemetry().tier3_corrupt_healed > healed_before_persist);

    // 3. Bounded LRU disk eviction (`prune_disk_cwasm_dir_lru`).
    let lru_dir = tempfile::tempdir().unwrap();
    let mut paths = Vec::new();
    for i in 0..4u8 {
        let p = lru_dir.path().join(format!("{i:064x}.cwasm"));
        fs::write(&p, vec![i; 4096]).unwrap();
        // Distinct sleep so mtime ordering is unambiguous across filesystems.
        std::thread::sleep(Duration::from_millis(15));
        paths.push(p);
    }
    let keep_other = lru_dir.path().join("README.txt");
    fs::write(&keep_other, b"non-cwasm-must-not-be-deleted").unwrap();

    let (evicted_files, evicted_bytes) = prune_disk_cwasm_dir_lru(lru_dir.path(), 8192, 10);
    assert_eq!(evicted_files, 2, "must evict 2 oldest 4 KiB files to fit <= 8 KiB");
    assert_eq!(evicted_bytes, 8192);
    assert!(!paths[0].exists());
    assert!(!paths[1].exists());
    assert!(paths[2].exists());
    assert!(paths[3].exists());
    assert!(keep_other.exists(), "non-.cwasm files must never be evicted");
}

#[test]
fn tier3_cold_restart_100pct_disk_hit_across_shifted_kwemu_fn_and_branch_hints() {
    use crate::wasm_os::super_jit::{
        FN_FLAG_COMPLETE, FnFragmentMeta, KWEMU_FN_VERSION, append_fn_meta_section,
    };
    use wasm_encoder::{BranchHint as EncBranchHint, BranchHints, Section};

    let _guard = GLOBAL_DISK_CACHE_TEST_LOCK.lock().unwrap();
    let _reset = ResetDiskCacheGuard;

    let dir = tempfile::tempdir().unwrap();
    let (engine, memory) = new_shared_test_jit_env();
    configure_disk_jit_cache(dir.path(), &engine);

    const BLOCKS: usize = 8;
    let base_blocks: Vec<Vec<u8>> = (0..BLOCKS)
        .map(|i| {
            build_nontrivial_jit_wasm(
                ((std::process::id() as i64).wrapping_mul(179)) ^ (0x8800_0000 + i as i64),
                2,
                32,
            )
        })
        .collect();

    let wrap_with_session_meta = |base: &[u8], session_salt: u64, hint_val: u32| -> Vec<u8> {
        let mut with_hint = base.to_vec();
        let mut bh = BranchHints::new();
        bh.function_hints(
            0,
            [EncBranchHint {
                branch_func_offset: 0,
                branch_hint_value: hint_val,
            }],
        );
        bh.append_to(&mut with_hint);
        let meta = FnFragmentMeta {
            version: KWEMU_FN_VERSION,
            flags: FN_FLAG_COMPLETE,
            fn_entry_pc: 0x50_0000 + session_salt,
            entry_pc: 0x50_0000 + session_salt,
            insn_count: 64,
            member_pcs: vec![0x50_0000 + session_salt],
            internal_exit_pcs: Vec::new(),
            explicit_section: true,
        };
        append_fn_meta_section(&with_hint, &meta).unwrap()
    };

    // Session 1: cold compile all 8 nontrivial blocks with Session-1 metadata & branch hints.
    let budget1 = Arc::new(Mutex::new(JitBudget::default()));
    let shared1 = SharedJitState::with_budget(true, Arc::clone(&budget1));
    let (mut store1, mut task1) =
        new_task_store_with_sized_table(&engine, &budget1, (BLOCKS + 4) as u32);
    let mut expected_outputs = Vec::with_capacity(BLOCKS);
    for (i, base) in base_blocks.iter().enumerate() {
        let s1_wasm = wrap_with_session_meta(base, 0x1000 + i as u64, 1);
        let slot = (i + 1) as u32;
        assert_eq!(
            shared1.compile(&mut store1, &engine, &memory, None, &mut task1, &s1_wasm, slot, 0),
            0
        );
        let f = task1
            .table
            .unwrap()
            .get(&mut store1, u64::from(slot))
            .and_then(|r| match r {
                Ref::Func(f) => f,
                _ => None,
            })
            .unwrap();
        let out = f
            .typed::<i64, i64>(&store1)
            .unwrap()
            .call(&mut store1, 123)
            .unwrap();
        expected_outputs.push(out);
    }

    // Single-round default persists all 8 `.cwasm` files directly on first compile!
    assert_eq!(shared1.snapshot().tier0_compiled, 0);
    assert_eq!(shared1.snapshot().tier1_upgraded, 0);

    // Drop Session 1 VM & wipe all in-memory caches to simulate a cold process restart!
    drop(store1);
    drop(shared1);
    {
        let mut gcache = lock_or_recover(global_jit_cache());
        gcache.map.clear();
        gcache.lru.clear();
        gcache.total_native_bytes = 0;
    }
    {
        let mut mgr = lock_or_recover(disk_jit_cache_manager());
        mgr.super_builders.clear();
    }
    configure_disk_jit_cache(dir.path(), &engine);

    // Session 2: shifted `kwemu.fn` PCs AND flipped `metadata.code.branch_hint` values must
    // still hit 100% Tier-3 `.cwasm` deserialization with ZERO Tier-0 compiles!
    let budget2 = Arc::new(Mutex::new(JitBudget::default()));
    let shared2 = SharedJitState::with_budget(true, Arc::clone(&budget2));
    let (mut store2, mut task2) =
        new_task_store_with_sized_table(&engine, &budget2, (BLOCKS + 4) as u32);
    for (i, base) in base_blocks.iter().enumerate() {
        let s2_wasm = wrap_with_session_meta(base, 0x9000 + i as u64, 0);
        let slot = (i + 1) as u32;
        assert_eq!(
            shared2.compile(&mut store2, &engine, &memory, None, &mut task2, &s2_wasm, slot, 0),
            0
        );
        let f = task2
            .table
            .unwrap()
            .get(&mut store2, u64::from(slot))
            .and_then(|r| match r {
                Ref::Func(f) => f,
                _ => None,
            })
            .unwrap();
        let out = f
            .typed::<i64, i64>(&store2)
            .unwrap()
            .call(&mut store2, 123)
            .unwrap();
        assert_eq!(out, expected_outputs[i]);
    }
    let snap2 = shared2.snapshot();
    assert_eq!(snap2.disk_cache_hits, BLOCKS as u64);
    assert_eq!(snap2.tier0_compiled, 0);
    assert_eq!(shared2.dual_speed_telemetry().tier3_cwasm_hits, BLOCKS as u64);
    assert_eq!(snap2.semantic_dedup_hits, BLOCKS as u64);
}

#[test]
fn canonical_jit_wasm_hash_dedups_branch_hint_name_kwemu_and_isolates_code_and_unknown_custom() {
    use crate::wasm_os::super_jit::{
        FN_FLAG_COMPLETE, FnFragmentMeta, KWEMU_FN_VERSION, append_fn_meta_section,
    };
    use wasm_encoder::{
        BranchHint as EncBranchHint, BranchHints, CustomSection, EntityType, ExportKind,
        ExportSection, Function, FunctionSection, ImportSection, Instruction, MemoryType,
        Module as EncModule, Section, TypeSection, ValType,
    };

    fn append_custom(wasm: &[u8], name: &str, data: &[u8]) -> Vec<u8> {
        let mut out = wasm.to_vec();
        CustomSection {
            name: std::borrow::Cow::Borrowed(name),
            data: std::borrow::Cow::Borrowed(data),
        }
        .append_to(&mut out);
        out
    }

    fn build_pc_const_wasm(pc_imm: i64, guest_va_shared: Option<bool>) -> Vec<u8> {
        let mut m = EncModule::new();
        let mut types = TypeSection::new();
        types.ty().function([ValType::I64], [ValType::I64]);
        m.section(&types);

        let mut imports = ImportSection::new();
        imports.import(
            "env",
            "memory",
            EntityType::Memory(MemoryType {
                minimum: 1,
                maximum: Some(16),
                memory64: false,
                shared: true,
                page_size_log2: None,
            }),
        );
        if let Some(shared) = guest_va_shared {
            imports.import(
                "env",
                "guest_va",
                EntityType::Memory(MemoryType {
                    minimum: 65_536,
                    maximum: Some(65_536),
                    memory64: false,
                    shared,
                    page_size_log2: None,
                }),
            );
        }
        m.section(&imports);

        let mut funcs = FunctionSection::new();
        funcs.function(0);
        m.section(&funcs);

        let mut exports = ExportSection::new();
        exports.export("f", ExportKind::Func, 0);
        m.section(&exports);

        let mut code = wasm_encoder::CodeSection::new();
        let mut body = Function::new([]);
        body.instruction(&Instruction::LocalGet(0));
        body.instruction(&Instruction::I64Const(pc_imm));
        body.instruction(&Instruction::I64Add);
        body.instruction(&Instruction::End);
        code.function(&body);
        m.section(&code);
        m.finish()
    }

    let pc_base = 0xe5f2_7300_i64 ^ ((std::process::id() as i64).wrapping_mul(211) << 20);
    let bare = build_pc_const_wasm(pc_base, None);

    // Build 3 variants mimicking Round-2 RO-sealed slots (`slot_5200`, `slot_5227`, `slot_5258`):
    // identical executable Wasm sections, differing ONLY in `metadata.code.branch_hint`, `name`,
    // `kwemu.fn`, `kwemu.ro`, and arbitrary `kwemu.*` custom sections!
    let make_variant = |hint_val: u32, pc_meta: u64, name_payload: &[u8], extra_kwemu: &[u8]| {
        let mut w = bare.clone();
        let mut bh = BranchHints::new();
        bh.function_hints(
            0,
            [EncBranchHint {
                branch_func_offset: 0,
                branch_hint_value: hint_val,
            }],
        );
        bh.append_to(&mut w);
        let w = append_custom(&w, "name", name_payload);
        let w = append_custom(&w, "kwemu.ro", &[1]);
        let w = append_custom(&w, "kwemu.profile", extra_kwemu);
        let meta = FnFragmentMeta {
            version: KWEMU_FN_VERSION,
            flags: FN_FLAG_COMPLETE,
            fn_entry_pc: pc_meta,
            entry_pc: pc_meta,
            insn_count: 32,
            member_pcs: vec![pc_meta],
            internal_exit_pcs: Vec::new(),
            explicit_section: true,
        };
        append_fn_meta_section(&w, &meta).unwrap()
    };

    let slot_5200 = make_variant(1, 0xe5f2_7300, b"\x00\x04func", b"p1");
    let slot_5227 = make_variant(0, 0xe5f2_7300, b"\x00\x05func2", b"p2-different");
    let slot_5258 = make_variant(1, 0xe5f2_9999, b"\x00\x06func33", b"p3-more-bytes");

    // Raw SHA-256 hashes MUST differ across all 4 variants.
    let raw_bare: [u8; 32] = Sha256::digest(&bare).into();
    let raw_5200: [u8; 32] = Sha256::digest(&slot_5200).into();
    let raw_5227: [u8; 32] = Sha256::digest(&slot_5227).into();
    let raw_5258: [u8; 32] = Sha256::digest(&slot_5258).into();
    assert_ne!(raw_bare, raw_5200);
    assert_ne!(raw_5200, raw_5227);
    assert_ne!(raw_5227, raw_5258);

    // Canonical semantic hash MUST be 100% IDENTICAL across bare + all 3 variants!
    let canon_bare = canonical_jit_wasm_hash(&bare);
    assert_eq!(canon_bare, raw_bare);
    assert_eq!(canonical_jit_wasm_hash(&slot_5200), canon_bare);
    assert_eq!(canonical_jit_wasm_hash(&slot_5227), canon_bare);
    assert_eq!(canonical_jit_wasm_hash(&slot_5258), canon_bare);

    // Safety Check 1 (VA / `load_bias` isolation): changing a SINGLE `i64.const` guest PC
    // immediate in the `code` section MUST produce a different canonical hash!
    let shifted_pc = build_pc_const_wasm(pc_base + 4, None);
    assert_ne!(
        canonical_jit_wasm_hash(&shifted_pc),
        canon_bare,
        "changing a single i64.const PC immediate (load_bias) must produce a distinct hash"
    );

    // Safety Check 2 (unknown custom section preservation): unknown custom sections MUST NOT
    // be stripped!
    let unknown_custom = append_custom(&bare, "custom.vendor.abi", b"v1");
    assert_ne!(
        canonical_jit_wasm_hash(&unknown_custom),
        canon_bare,
        "unknown custom section must NOT be stripped from canonical hash"
    );
    let non_prefix_kwemu = append_custom(&bare, "kwemu", b"no-dot");
    assert_ne!(
        canonical_jit_wasm_hash(&non_prefix_kwemu),
        canon_bare,
        "custom section named 'kwemu' without '.' prefix must NOT be stripped"
    );

    // `env.guest_va` unshared (`0x01`) vs normalized shared (`0x03`) unify cleanly, while
    // presence vs absence of `env.guest_va` stays strictly distinct.
    let gva_unshared = append_custom(&build_pc_const_wasm(pc_base, Some(false)), "name", b"a");
    let gva_shared = append_custom(&build_pc_const_wasm(pc_base, Some(true)), "name", b"bb");
    assert_eq!(
        canonical_jit_wasm_hash(&gva_unshared),
        canonical_jit_wasm_hash(&gva_shared),
        "raw unshared (0x01) and normalized shared (0x03) env.guest_va must unify"
    );
    assert_ne!(
        canonical_jit_wasm_hash(&gva_shared),
        canon_bare,
        "presence vs absence of env.guest_va must produce distinct hashes"
    );

    // End-to-end compile test: 3 branch-hint/name/kwemu-differing variants -> 1 compile + 2 hits!
    let (engine, memory) = new_shared_test_jit_env();
    let budget = Arc::new(Mutex::new(JitBudget::default()));
    let shared = SharedJitState::with_dual_speed_config(
        true,
        Arc::clone(&budget),
        true,
        DEFAULT_TIER2_IMMEDIATE_MIN_BYTES,
    );
    let (mut store, mut task) = new_task_store_with_sized_table(&engine, &budget, 16);

    assert_eq!(
        shared.compile(&mut store, &engine, &memory, None, &mut task, &slot_5200, 1, 0),
        0
    );
    assert_eq!(
        shared.compile(&mut store, &engine, &memory, None, &mut task, &slot_5227, 2, 0),
        0
    );
    assert_eq!(
        shared.compile(&mut store, &engine, &memory, None, &mut task, &slot_5258, 3, 0),
        0
    );

    let snap_after_3 = shared.snapshot();
    assert_eq!(
        snap_after_3.tier0_compiled, 1,
        "3 branch-hint/name/kwemu variants must compile exactly ONCE, got {snap_after_3:?}"
    );
    assert_eq!(snap_after_3.cache_hits, 2);
    assert_eq!(snap_after_3.shared_cache_hits, 2);
    assert_eq!(snap_after_3.semantic_dedup_hits, 2);

    // Different PC immediate (load_bias) AND unknown custom section MUST each miss & compile!
    assert_eq!(
        shared.compile(&mut store, &engine, &memory, None, &mut task, &shifted_pc, 4, 0),
        0
    );
    assert_eq!(
        shared.compile(
            &mut store,
            &engine,
            &memory,
            None,
            &mut task,
            &unknown_custom,
            5,
            0
        ),
        0
    );
    let snap_after_5 = shared.snapshot();
    assert_eq!(
        snap_after_5.tier0_compiled, 3,
        "shifted load_bias PC and unknown custom section must each miss and compile"
    );

    // Verify runtime outputs of all 5 slots!
    let call_slot = |store: &mut Store<()>, task: &TaskJitState, slot: u32, arg: i64| -> i64 {
        let f = task
            .table
            .unwrap()
            .get(&mut *store, u64::from(slot))
            .and_then(|r| match r {
                Ref::Func(f) => f,
                _ => None,
            })
            .expect("installed slot func");
        f.typed::<i64, i64>(&*store)
            .unwrap()
            .call(&mut *store, arg)
            .unwrap()
    };
    assert_eq!(call_slot(&mut store, &task, 1, 10), pc_base + 10);
    assert_eq!(call_slot(&mut store, &task, 2, 10), pc_base + 10);
    assert_eq!(call_slot(&mut store, &task, 3, 10), pc_base + 10);
    assert_eq!(call_slot(&mut store, &task, 4, 10), pc_base + 4 + 10);
    assert_eq!(call_slot(&mut store, &task, 5, 10), pc_base + 10);
}

#[test]
fn cross_vm_shared_module_cache_zero_recompiles_slot_isolation_and_engine_tier_keying() {
    use wasm_encoder::{BranchHint as EncBranchHint, BranchHints, CustomSection, Section};

    let (engine, memory) = new_shared_test_jit_env();

    let seed = ((std::process::id() as i64).wrapping_mul(223)) ^ 0x7700_1234;
    let base = build_nontrivial_jit_wasm(seed, 2, 32);

    let mut vm_a_wasm = base.clone();
    let mut bh_a = BranchHints::new();
    bh_a.function_hints(
        0,
        [EncBranchHint {
            branch_func_offset: 0,
            branch_hint_value: 1,
        }],
    );
    bh_a.append_to(&mut vm_a_wasm);
    CustomSection {
        name: std::borrow::Cow::Borrowed("kwemu.ro"),
        data: std::borrow::Cow::Borrowed(&[1]),
    }
    .append_to(&mut vm_a_wasm);

    let mut vm_b_hint_variant = base.clone();
    let mut bh_b = BranchHints::new();
    bh_b.function_hints(
        0,
        [EncBranchHint {
            branch_func_offset: 0,
            branch_hint_value: 0,
        }],
    );
    bh_b.append_to(&mut vm_b_hint_variant);
    CustomSection {
        name: std::borrow::Cow::Borrowed("kwemu.ro"),
        data: std::borrow::Cow::Borrowed(&[1]),
    }
    .append_to(&mut vm_b_hint_variant);
    CustomSection {
        name: std::borrow::Cow::Borrowed("name"),
        data: std::borrow::Cow::Borrowed(b"\x00\x04vm_b"),
    }
    .append_to(&mut vm_b_hint_variant);

    // 1. VM A compiles the RO-sealed module on `engine` (separate JitBudget / CrossVcpuIndex).
    let budget_a = Arc::new(Mutex::new(JitBudget::default()));
    let shared_a = SharedJitState::with_budget(true, Arc::clone(&budget_a));
    let (mut store_a, mut task_a) = new_task_store_with_sized_table(&engine, &budget_a, 8);
    assert_eq!(
        shared_a.compile(&mut store_a, &engine, &memory, None, &mut task_a, &vm_a_wasm, 1, 0),
        0
    );
    let snap_a = shared_a.snapshot();
    assert_eq!(snap_a.tier0_compiled, 0);
    assert_eq!(shared_a.dual_speed_telemetry().single_speed_compiles, 1);
    assert_eq!(snap_a.shared_cache_hits, 0);

    let call_i64 = |store: &mut Store<()>, task: &TaskJitState, slot: u32, arg: i64| -> i64 {
        let f = task
            .table
            .unwrap()
            .get(&mut *store, u64::from(slot))
            .and_then(|r| match r {
                Ref::Func(f) => f,
                _ => None,
            })
            .expect("live table function");
        f.typed::<i64, i64>(&*store)
            .unwrap()
            .call(&mut *store, arg)
            .unwrap()
    };
    let expected = call_i64(&mut store_a, &task_a, 1, 99);

    // 2. Completely separate VM B (distinct JitBudget, Store, Table, SharedJitState) on the
    //    same `engine` compiles BOTH the exact module (slot 1) AND the branch-hint/name variant
    //    (slot 2) -> MUST hit the process-wide shared Module cache with 0 Cranelift compiles!
    let budget_b = Arc::new(Mutex::new(JitBudget::default()));
    let shared_b = SharedJitState::with_budget(true, Arc::clone(&budget_b));
    let (mut store_b, mut task_b) = new_task_store_with_sized_table(&engine, &budget_b, 8);

    assert_eq!(
        shared_b.compile(&mut store_b, &engine, &memory, None, &mut task_b, &vm_a_wasm, 1, 0),
        0
    );
    assert_eq!(
        shared_b.compile(
            &mut store_b,
            &engine,
            &memory,
            None,
            &mut task_b,
            &vm_b_hint_variant,
            2,
            0
        ),
        0
    );

    let snap_b = shared_b.snapshot();
    assert_eq!(
        snap_b.tier0_compiled, 0,
        "VM B must perform 0 Cranelift compiles when hitting shared Module cache, got {snap_b:?}"
    );
    assert_eq!(shared_b.dual_speed_telemetry().single_speed_compiles, 0);
    assert_eq!(snap_b.cache_hits, 2);
    assert_eq!(snap_b.shared_cache_hits, 2);
    assert_eq!(snap_b.semantic_dedup_hits, 1);
    assert_eq!(call_i64(&mut store_b, &task_b, 1, 99), expected);
    assert_eq!(call_i64(&mut store_b, &task_b, 2, 99), expected);

    // 3. Slot lifetime isolation: freeing slot 1 in VM A and tearing down VM A completely MUST
    //    leave VM B's installed slots 1 & 2 intact and runnable!
    shared_a.free(&mut store_a, &mut task_a, 1);
    drop(task_a);
    drop(store_a);
    drop(shared_a);

    assert_eq!(
        call_i64(&mut store_b, &task_b, 1, 99),
        expected,
        "freeing slot 1 in VM A must NEVER invalidate VM B's live slot 1"
    );
    assert_eq!(
        call_i64(&mut store_b, &task_b, 2, 99),
        expected,
        "dropping VM A must NEVER invalidate VM B's live slot 2"
    );

    // 4. Multi-Engine & Tier key isolation on standalone `GlobalJitModuleCache`:
    let mut cfg = wasmtime::Config::new();
    cfg.shared_memory(true);
    let eng1 = Engine::new(&cfg).unwrap();
    let eng2 = Engine::new(&cfg).unwrap();
    assert_ne!(engine_id_for(&eng1), engine_id_for(&eng2));

    let tiny = build_const_jit_wasm(4242, false);
    let sem_key = canonical_jit_wasm_hash(&tiny);
    let mod1_t0 = Module::new(&eng1, &tiny).unwrap();
    let mod1_t1 = Module::new(&eng1, &tiny).unwrap();
    let mod2_t1 = Module::new(&eng2, &tiny).unwrap();

    let mut local_cache = GlobalJitModuleCache::default();
    local_cache.insert(
        sem_key,
        CachedJitModule {
            module: mod1_t0,
            import_layout: JitImportLayout::NONE,
            native_bytes: 1024,
            tier: JitTier::Tier0,
            raw_wasm_hash: [0x11; 32],
        },
    );
    local_cache.insert(
        sem_key,
        CachedJitModule {
            module: mod2_t1,
            import_layout: JitImportLayout::NONE,
            native_bytes: 2048,
            tier: JitTier::Tier1,
            raw_wasm_hash: [0x22; 32],
        },
    );
    // Both engines coexist cleanly without clobbering each other!
    assert_eq!(local_cache.map.len(), 2);
    assert_eq!(local_cache.total_native_bytes, 3072);
    // Single-speed lookup (`allow_tier0 = false`) on `eng1` MUST NOT settle for Tier-0!
    assert!(local_cache.get_for_mode(&sem_key, &eng1, false).is_none());
    assert!(local_cache.get_for_mode(&sem_key, &eng1, true).is_some());
    assert!(local_cache.get_for_mode(&sem_key, &eng2, false).is_some());

    // Promoting `eng1` to Tier-1 supersedes `eng1`'s Tier-0 entry cleanly (no duplicate bytes!).
    local_cache.insert(
        sem_key,
        CachedJitModule {
            module: mod1_t1,
            import_layout: JitImportLayout::NONE,
            native_bytes: 1536,
            tier: JitTier::Tier1,
            raw_wasm_hash: [0x11; 32],
        },
    );
    assert_eq!(local_cache.map.len(), 2);
    assert_eq!(local_cache.total_native_bytes, 2048 + 1536);
    assert_eq!(
        local_cache.get_for_mode(&sem_key, &eng1, false).unwrap().tier,
        JitTier::Tier1
    );
    assert_eq!(
        local_cache.get_for_mode(&sem_key, &eng2, false).unwrap().tier,
        JitTier::Tier1
    );
}

#[test]
fn super_jit_generation_swap_migrates_active_slots_retains_disjoint_and_never_leaks_budget() {
    use crate::wasm_os::super_jit::{InputModule, SuperJitPack, SuperLinkOptions};

    let _guard = GLOBAL_DISK_CACHE_TEST_LOCK.lock().unwrap();
    let _reset = ResetDiskCacheGuard;
    let _super_jit = TestSuperJitGuard::enable();

    let dir = tempfile::tempdir().unwrap();
    let (engine, memory) = new_shared_test_jit_env();
    configure_disk_jit_cache(dir.path(), &engine);

    let pid_mix = ((std::process::id() as i32) & 0xff) * 1000;
    let build_blk = |tag: i32| -> (Vec<u8>, [u8; 32], i32) {
        let ret = 0x1910_0000i32.wrapping_add(pid_mix).wrapping_add(tag);
        let wasm = build_const_jit_wasm(ret, false);
        let hash: [u8; 32] = Sha256::digest(&wasm).into();
        (wasm, hash, ret)
    };

    let (wasm_a, hash_a, ret_a) = build_blk(1);
    let (wasm_b, hash_b, ret_b) = build_blk(2);
    let (wasm_c, hash_c, ret_c) = build_blk(3);
    let (wasm_d, hash_d, ret_d) = build_blk(4);
    let (wasm_e, hash_e, ret_e) = build_blk(5);
    let (wasm_f, hash_f, ret_f) = build_blk(6);
    let (wasm_g, hash_g, ret_g) = build_blk(7);
    let (wasm_h, hash_h, ret_h) = build_blk(8);

    // Part 1: Superset generation swaps (Gen 1 -> Gen 2 -> Gen 3 -> Gen 4) via `SuperJitBuilder`.
    // Every active slot in `env.table` must migrate atomically to the new pack, witness globals
    // must remain non-zero on the active runtime, and `JitBudget::instances` must stay at 1!
    let builder = super_jit_builder_for(&engine, false).expect("super builder active");
    assert!(builder.record_block(hash_a, &wasm_a));
    assert!(builder.record_block(hash_b, &wasm_b));
    let pack1 = builder
        .flush_and_wait(Duration::from_secs(10))
        .expect("Gen 1 super pack");
    assert_eq!(builder.generation(), 1);
    assert!(pack1.contains_hash(&hash_a) && pack1.contains_hash(&hash_b));

    let budget = Arc::new(Mutex::new(JitBudget::default()));
    let shared = SharedJitState::with_budget(true, Arc::clone(&budget));
    let (mut store, mut task) = new_task_store_with_table(&engine, &budget);

    assert_eq!(
        shared.compile(&mut store, &engine, &memory, None, &mut task, &wasm_a, 1, 0),
        0
    );
    assert_eq!(
        shared.compile(&mut store, &engine, &memory, None, &mut task, &wasm_b, 2, 0),
        0
    );
    assert_eq!(task.live_instances(), 1);
    assert_eq!(budget.lock().unwrap().instances, 1);

    // Publish 3 consecutive incremental immutable chunks (Gen 2: {C}, Gen 3: {D}, Gen 4: {E}).
    // Each chunk compiles ONLY its new block (zero O(N^2) recompilation of A/B), while
    // `TaskJitState` retains prior chunk runtimes (`retained_super_rts`, up to
    // `MAX_RETAINED_SUPER_RTS = 3`) so all previously installed slots keep live witness globals!
    for (idx, (slot, (wasm, hash, expected_ret))) in [
        (3u32, (&wasm_c, hash_c, ret_c)),
        (4u32, (&wasm_d, hash_d, ret_d)),
        (5u32, (&wasm_e, hash_e, ret_e)),
    ]
    .into_iter()
    .enumerate()
    {
        assert!(builder.record_block(hash, wasm));
        let next_pack = builder
            .flush_and_wait(Duration::from_secs(10))
            .expect("incremental chunk pack must build");
        assert_eq!(
            next_pack.member_count(),
            1,
            "immutable chunk must only compile the newly added block without recompiling A/B"
        );
        assert!(next_pack.contains_hash(&hash));

        assert_eq!(
            shared.compile(&mut store, &engine, &memory, None, &mut task, wasm, slot, 0),
            0
        );
        let expected_instances = idx + 2; // Gen 1 + each disjoint chunk
        assert_eq!(
            task.live_instances(),
            expected_instances,
            "disjoint chunk install for slot {slot} must retain prior chunk without leaking"
        );
        assert_eq!(
            budget.lock().unwrap().instances,
            expected_instances,
            "JitBudget::instances must match active + retained chunks for slot {slot}"
        );
        assert_eq!(task.retained_super_rts.len(), idx + 1);

        // Verify previously installed slots (1, 2) still execute with exact return values
        // from the retained Gen 1 runtime, and the new slot executes from the active chunk!
        let f_a = task
            .table
            .unwrap()
            .get(&mut store, 1)
            .and_then(|r| match r {
                Ref::Func(f) => f,
                _ => None,
            })
            .unwrap();
        assert_eq!(
            f_a.typed::<(), i32>(&store)
                .unwrap()
                .call(&mut store, ())
                .unwrap(),
            ret_a
        );
        let f_b = task
            .table
            .unwrap()
            .get(&mut store, 2)
            .and_then(|r| match r {
                Ref::Func(f) => f,
                _ => None,
            })
            .unwrap();
        assert_eq!(
            f_b.typed::<(), i32>(&store)
                .unwrap()
                .call(&mut store, ())
                .unwrap(),
            ret_b
        );

        let f_cur = task
            .table
            .unwrap()
            .get(&mut store, u64::from(slot))
            .and_then(|r| match r {
                Ref::Func(f) => f,
                _ => None,
            })
            .unwrap();
        assert_eq!(
            f_cur
                .typed::<(), i32>(&store)
                .unwrap()
                .call(&mut store, ())
                .unwrap(),
            expected_ret
        );
    }

    // Part 2: Warm-restart disjoint pack swap (exact Issue #91 scenario!).
    // Drop the builder so a fresh builder reloads Pack Gen 4 from disk with empty `accumulated`.
    drop(builder);
    {
        let old_builders: Vec<Arc<SuperJitBuilder>> = {
            let mut mgr = lock_or_recover(disk_jit_cache_manager());
            mgr.super_builders.drain().map(|(_, b)| b).collect()
        };
        drop(old_builders);
    }
    configure_disk_jit_cache(dir.path(), &engine);

    let budget2 = Arc::new(Mutex::new(JitBudget::default()));
    let shared2 = SharedJitState::with_budget(true, Arc::clone(&budget2));
    let (mut store2, mut task2) = new_task_store_with_table(&engine, &budget2);

    // Install A (slot 1) & B (slot 2) from warm-loaded Pack Gen 4.
    assert_eq!(
        shared2.compile(&mut store2, &engine, &memory, None, &mut task2, &wasm_a, 1, 0),
        0
    );
    assert_eq!(
        shared2.compile(&mut store2, &engine, &memory, None, &mut task2, &wasm_b, 2, 0),
        0
    );
    assert_eq!(task2.live_instances(), 1);
    let g_a_warm = task2
        .super_rt
        .as_ref()
        .unwrap()
        .lookup(&hash_a)
        .unwrap()
        .witness_global;
    let g_b_warm = task2
        .super_rt
        .as_ref()
        .unwrap()
        .lookup(&hash_b)
        .unwrap()
        .witness_global;
    assert_eq!(g_a_warm.get(&mut store2).unwrap_i32(), 1);
    assert_eq!(g_b_warm.get(&mut store2).unwrap_i32(), 2);

    // Now build a DISJOINT supplemental pack containing ONLY F & G (simulating new blocks in Run 2).
    let warm_builder = super_jit_builder_for(&engine, false).expect("warm builder active");
    assert!(warm_builder.record_block(hash_f, &wasm_f));
    assert!(warm_builder.record_block(hash_g, &wasm_g));
    let supp_pack = warm_builder
        .flush_and_wait(Duration::from_secs(10))
        .expect("supplemental disjoint pack must build");
    assert!(supp_pack.contains_hash(&hash_f) && !supp_pack.contains_hash(&hash_a));

    // Compile/install F in slot 3 -> triggers swap from warm Pack -> supplemental Pack!
    assert_eq!(
        shared2.compile(&mut store2, &engine, &memory, None, &mut task2, &wasm_f, 3, 0),
        0
    );
    // CRITICAL INVARIANT: Warm pack's active slots 1 & 2 MUST NOT have their $slot globals zeroed!
    assert_eq!(
        g_a_warm.get(&mut store2).unwrap_i32(),
        1,
        "disjoint gen swap MUST NOT zero active old_rt $slot global for slot 1"
    );
    assert_eq!(
        g_b_warm.get(&mut store2).unwrap_i32(),
        2,
        "disjoint gen swap MUST NOT zero active old_rt $slot global for slot 2"
    );
    assert_eq!(task2.retained_super_rts.len(), 1);
    assert_eq!(task2.live_instances(), 2);
    assert_eq!(budget2.lock().unwrap().instances, 2);

    // Requesting block A (which lives in the warm chunk now in `retained_super_rts`) in slot 4
    // must hit the retained runtime directly with ZERO extra instantiations!
    assert_eq!(
        shared2.compile(&mut store2, &engine, &memory, None, &mut task2, &wasm_a, 4, 0),
        0
    );
    assert_eq!(task2.live_instances(), 2);
    assert_eq!(budget2.lock().unwrap().instances, 2);

    // Verify all 4 slots execute cleanly.
    for (slot, expected) in [(1u64, ret_a), (2, ret_b), (3, ret_f), (4, ret_a)] {
        let f = task2
            .table
            .unwrap()
            .get(&mut store2, slot)
            .and_then(|r| match r {
                Ref::Func(f) => f,
                _ => None,
            })
            .unwrap();
        assert_eq!(
            f.typed::<(), i32>(&store2)
                .unwrap()
                .call(&mut store2, ())
                .unwrap(),
            expected
        );
    }

    // Freeing all slots owned by the retained warm pack (slots 1, 2, 4) automatically retires
    // it and releases its `JitBudget` instance permit!
    shared2.free(&mut store2, &mut task2, 1);
    shared2.free(&mut store2, &mut task2, 2);
    assert_eq!(
        task2.retained_super_rts.len(),
        1,
        "retained warm pack must stay alive while slot 4 still references it"
    );
    shared2.free(&mut store2, &mut task2, 4);
    assert!(
        task2.retained_super_rts.is_empty(),
        "retained warm pack must auto-retire once all its active slots are freed"
    );
    assert_eq!(task2.live_instances(), 1);
    assert_eq!(budget2.lock().unwrap().instances, 1);

    // Part 3: Bounded retained ring eviction cap across 5 disjoint packs restores fallback stubs
    // and never exceeds `1 + MAX_RETAINED_SUPER_RTS` budgeted instances.
    let caps = super_jit_caps(false);
    let mut disjoint_packs = Vec::new();
    for (idx, (w, _h, _r)) in [
        (&wasm_a, hash_a, ret_a),
        (&wasm_b, hash_b, ret_b),
        (&wasm_c, hash_c, ret_c),
        (&wasm_d, hash_d, ret_d),
        (&wasm_h, hash_h, ret_h),
    ]
    .into_iter()
    .enumerate()
    {
        let pdir = tempfile::tempdir().unwrap();
        let (p, _) = SuperJitPack::build_and_save(
            pdir.path(),
            &engine,
            caps,
            &[InputModule::from_bytes(w.clone(), idx)],
            &SuperLinkOptions::default(),
        )
        .unwrap();
        disjoint_packs.push((pdir, Arc::new(p)));
    }
    let budget3 = Arc::new(Mutex::new(JitBudget::default()));
    let shared3 = SharedJitState::with_budget(true, Arc::clone(&budget3));
    let (mut store3, mut task3) = new_task_store_with_table(&engine, &budget3);
    let table3 = task3.table.unwrap();
    let hashes5 = [hash_a, hash_b, hash_c, hash_d, hash_h];
    for (i, ((_, pack), hash)) in disjoint_packs.iter().zip(hashes5.iter()).enumerate() {
        let slot = (i + 1) as u32;
        assert!(SharedJitState::test_block_on(
            shared3.install_super_slot_for_sync_async(
                &mut store3,
                &memory,
                None,
                table3,
                &mut task3,
                slot,
                pack,
                hash,
            )
        ));
    }
    assert!(
        task3.retained_super_rts.len() <= MAX_RETAINED_SUPER_RTS,
        "retained ring must stay bounded at <= {MAX_RETAINED_SUPER_RTS}"
    );
    assert_eq!(
        task3.live_instances(),
        1 + task3.retained_super_rts.len(),
        "live_instances must exactly match active + retained super runtimes"
    );
    assert_eq!(budget3.lock().unwrap().instances, task3.live_instances());
    // Slot 1 (from the evicted oldest pack) must have been restored to its original `Ref::Func(None)`
    // fallback stub BEFORE its witness global was cleared!
    let slot1_after_evict = table3.get(&mut store3, 1);
    assert!(
        matches!(slot1_after_evict, Some(Ref::Func(None))),
        "evicted oldest retained pack slot must restore fallback table stub"
    );
    // Slot 5 (active) must still execute cleanly.
    let f5 = table3
        .get(&mut store3, 5)
        .and_then(|r| match r {
            Ref::Func(f) => f,
            _ => None,
        })
        .unwrap();
    assert_eq!(
        f5.typed::<(), i32>(&store3)
            .unwrap()
            .call(&mut store3, ())
            .unwrap(),
        ret_h
    );

    // Dropping all TaskJitStates releases 100% of budgeted instances cleanly.
    drop(task);
    drop(task2);
    drop(task3);
    assert_eq!(budget.lock().unwrap().instances, 0);
    assert_eq!(budget2.lock().unwrap().instances, 0);
    assert_eq!(budget3.lock().unwrap().instances, 0);
    let _ = (ret_e, ret_g, ret_d);
}

#[test]
fn disk_hit_16k_page_accounting_avoids_budget_exhaustion_and_cache_churn() {
    let _guard = GLOBAL_DISK_CACHE_TEST_LOCK.lock().unwrap();
    let _reset = ResetDiskCacheGuard;

    let dir = tempfile::tempdir().unwrap();
    let (engine, memory) = new_shared_test_jit_env();
    let tag = engine_compat_tag(&engine);
    configure_disk_jit_cache(dir.path(), &engine);

    // Precompile 64 distinct small `.cwasm` blocks to disk (simulating a populated Tier-3
    // disk cache directory on 16 KiB Apple Silicon or 4 KiB x86_64 hosts).
    const N: usize = 64;
    let base_ret = ((std::process::id() as i32) & 0xfff) * 1000 + 0x2910_0000;
    let mut blocks = Vec::with_capacity(N);
    for i in 0..N {
        let wasm = build_const_jit_wasm(base_ret + i as i32, false);
        let hash: [u8; 32] = Sha256::digest(&wasm).into();
        let cwasm = engine.precompile_module(&wasm).unwrap();
        let path = cwasm_file_path_for(dir.path(), &tag, &hash);
        write_private_cwasm_atomic(&path, &cwasm).unwrap();
        blocks.push((wasm, hash));
    }

    // Clear in-memory global cache and disable SuperJit pack hits by ensuring no super pack exists.
    {
        let mut gcache = lock_or_recover(global_jit_cache());
        for (_, h) in &blocks {
            gcache.remove_semantic_hash(h);
        }
    }

    // Inspect raw `image_range()` vs `accounted_module_native_bytes()` on a file-backed `.cwasm`.
    let (sample_mod, _, accounted_bytes, _) =
        try_load_from_disk_cache(&engine, &blocks[0].1, None).expect("disk hit must succeed");
    let image = sample_mod.image_range();
    let raw_image_bytes = (image.end as usize).saturating_sub(image.start as usize);
    let func_code_bytes: usize = sample_mod.functions().map(|f| f.len).sum();
    eprintln!(
        "[issue-91 audit] single .cwasm block: raw_image_range={raw_image_bytes} B, \
         text_section={} B, func_code_bytes={func_code_bytes} B, accounted_file_backed={accounted_bytes} B",
        sample_mod.text().len()
    );
    assert!(accounted_bytes > 0);
    assert!(accounted_bytes <= raw_image_bytes);
    assert!(
        accounted_bytes <= 8192,
        "small JIT block file-backed accounting ({accounted_bytes} B) must not be inflated by 16 KiB ELF section padding (raw image_range={raw_image_bytes} B)"
    );

    // Load all N blocks through `SharedJitState::compile` (DiskHit path) into a tight
    // 1 MiB `GlobalJitModuleCache` override:
    // - With old ~50–100 KiB `image_range()` accounting, 64 blocks = 3.2–6.4 MiB -> heavy LRU churn!
    // - With compact 4 KiB file-backed accounting, 64 blocks = 256 KiB -> ZERO LRU evictions!
    struct ResetGlobalCacheOverrideGuard;
    impl Drop for ResetGlobalCacheOverrideGuard {
        fn drop(&mut self) {
            lock_or_recover(global_jit_cache()).max_bytes_override = None;
        }
    }
    let _reset_override = ResetGlobalCacheOverrideGuard;
    let evictions_before = {
        let mut gcache = lock_or_recover(global_jit_cache());
        // Reserve 1 MiB of headroom above any entries left by concurrent unit tests.
        gcache.max_bytes_override = Some(gcache.total_native_bytes.saturating_add(1024 * 1024));
        gcache.lru_evictions
    };
    let budget = Arc::new(Mutex::new(JitBudget::default()));
    let shared = SharedJitState::with_budget(true, Arc::clone(&budget));
    let mut store = new_store(&engine);
    let table = Table::new(
        &mut store,
        wasmtime::TableType::new(wasmtime::RefType::FUNCREF, (N + 8) as u32, None).unwrap(),
        Ref::Func(None),
    )
    .unwrap();
    let mut task = TaskJitState::with_budget(Arc::clone(&budget));
    task.table = Some(table);

    for (i, (wasm, _)) in blocks.iter().enumerate() {
        assert_eq!(
            shared.compile(
                &mut store,
                &engine,
                &memory,
                None,
                &mut task,
                wasm,
                (i + 1) as u32,
                0
            ),
            0
        );
    }

    let snap = shared.snapshot();
    assert_eq!(snap.disk_cache_hits, N as u64);
    assert_eq!(snap.tier0_compiled, 0);
    // File-backed `.cwasm` DiskHits must NOT charge anonymous `JitBudget::native_bytes`!
    assert_eq!(
        budget.lock().unwrap().native_bytes,
        0,
        "file-backed DiskHit must not exhaust anonymous JitBudget::native_bytes"
    );

    let (evictions_after, resident_bytes) = {
        let mut gcache = lock_or_recover(global_jit_cache());
        let ev = gcache.lru_evictions;
        let mut sum = 0usize;
        for (_, h) in &blocks {
            assert!(
                gcache.get(h, &engine).is_some(),
                "all 64 disk-hit blocks must remain resident in 1 MiB cache without eviction churn"
            );
            sum += accounted_bytes;
        }
        for (_, h) in &blocks {
            gcache.remove_semantic_hash(h);
        }
        (ev, sum)
    };
    assert_eq!(
        evictions_after, evictions_before,
        "64 tiny file-backed .cwasm blocks ({resident_bytes} B total) must incur ZERO LRU evictions in 1 MiB cache"
    );
}

#[test]
fn free_cancels_queued_tier1_job_and_discards_unbuilt_super_jit_block() {
    let _guard = GLOBAL_DISK_CACHE_TEST_LOCK.lock().unwrap();
    let _reset = ResetDiskCacheGuard;
    let _super_jit = TestSuperJitGuard::enable();

    let dir = tempfile::tempdir().unwrap();
    let (engine, memory) = new_shared_test_jit_env();
    configure_disk_jit_cache(dir.path(), &engine);

    // 1. Test `Tier1Dispatcher::cancel_slot`: enqueued job with no active worker is dropped
    //    when its sole waiting `(core, slot)` is cancelled!
    let budget = Arc::new(Mutex::new(JitBudget::default()));
    let shared = SharedJitState::with_budget(true, Arc::clone(&budget));
    let dispatcher = Tier1Dispatcher::new_with_capacities(8, 4);
    let pid = std::process::id() as i32;
    let wasm = build_const_jit_wasm((pid.wrapping_mul(311)) ^ 0x4444_1111, false);
    let hash: [u8; 32] = Sha256::digest(&wasm).into();
    dispatcher.enqueue(
        hash,
        hash,
        &wasm,
        &engine,
        false,
        7,
        Arc::downgrade(&shared.core),
        true,
    );
    assert_eq!(dispatcher.queue_depth(), 1);
    assert!(dispatcher.cancel_slot(&shared.core, 7, hash));
    assert_eq!(dispatcher.queue_depth(), 0);
    assert!(!dispatcher.cancel_slot(&shared.core, 7, hash));

    // 2. Test `SharedJitState::free(slot)` discarding an unbuilt block from `SuperJitBuilder`:
    //    compile a block in single-round mode (which records it in `SuperJitBuilder.accumulated`
    //    when `SuperJit` is enabled), then immediately `free(slot)` before flush -> the superseded
    //    intermediate block must be discarded and NOT built into `.super.cwasm`!
    let wasm_stale = build_const_jit_wasm((pid.wrapping_mul(313)) ^ 0x4444_2222, false);
    let hash_stale: [u8; 32] = Sha256::digest(&wasm_stale).into();
    let wasm_keep = build_const_jit_wasm((pid.wrapping_mul(317)) ^ 0x4444_3333, false);
    let hash_keep: [u8; 32] = Sha256::digest(&wasm_keep).into();

    let (mut store, mut task) = new_task_store_with_table(&engine, &budget);
    assert_eq!(
        shared.compile(&mut store, &engine, &memory, None, &mut task, &wasm_stale, 1, 0),
        0
    );
    assert_eq!(
        shared.compile(&mut store, &engine, &memory, None, &mut task, &wasm_keep, 2, 0),
        0
    );
    // Simulate `kwemu` freeing slot 1 (growth intermediate superseded before coalescing).
    shared.free(&mut store, &mut task, 1);

    let builder = super_jit_builder_for(&engine, false).expect("super builder active");
    let pack = builder
        .flush_and_wait(Duration::from_secs(10))
        .expect("pack with surviving block must build");
    assert!(
        !pack.contains_hash(&hash_stale),
        "freed/superseded unbuilt intermediate block must NOT be compiled into .super.cwasm"
    );
    assert!(pack.contains_hash(&hash_keep));
}

#[test]
fn async_cwasm_persist_upgrades_global_jit_cache_to_file_backed() {
    let _guard = GLOBAL_DISK_CACHE_TEST_LOCK.lock().unwrap();
    let _reset = ResetDiskCacheGuard;

    let dir = tempfile::tempdir().unwrap();
    let (engine, memory) = new_shared_test_jit_env();
    configure_disk_jit_cache(dir.path(), &engine);

    let pid = std::process::id() as i32;
    let wasm = build_const_jit_wasm(pid.wrapping_mul(997) ^ 0x7777_1234, false);
    let semantic_hash = canonical_codegen_wasm_hash(&wasm).unwrap_or_else(|| Sha256::digest(&wasm).into());

    let budget = Arc::new(Mutex::new(JitBudget::default()));
    let shared = SharedJitState::with_budget(true, Arc::clone(&budget));
    let (mut store, mut task) = new_task_store_with_table(&engine, &budget);
    assert_eq!(
        shared.compile(&mut store, &engine, &memory, None, &mut task, &wasm, 1, 0),
        0
    );

    // Wait for background `.cwasm` writer to persist and upgrade the cache entry in-place.
    flush_pending_async_cwasm_writes();

    let key = GlobalJitCacheKey {
        engine_id: engine_id_for(&engine),
        tier: JitTier::Tier1,
        semantic_hash,
    };
    let gcache = lock_or_recover(global_jit_cache());
    let entry = gcache
        .map
        .get(&key)
        .expect("compiled block should remain in GLOBAL_JIT_CACHE");
    let expected_fb_bytes = accounted_module_native_bytes(&entry.cached.module, true);
    assert_eq!(
        entry.cached.native_bytes, expected_fb_bytes,
        "GLOBAL_JIT_CACHE entry should be upgraded to file-backed accounting after async persist"
    );
}

#[test]
fn select_jit_compile_rayon_threads_bounds_default_and_respects_env() {
    // Default caps to 2 threads on multi-core hosts so we never spawn the 10-16 thread global pool.
    assert_eq!(select_jit_compile_rayon_threads(None, None, 10), 2);
    assert_eq!(select_jit_compile_rayon_threads(None, None, 32), 2);
    assert_eq!(select_jit_compile_rayon_threads(None, None, 2), 2);
    assert_eq!(select_jit_compile_rayon_threads(None, None, 1), 1);
    // Explicit NANOCELL_OS_JIT_COMPILE_THREADS overrides RAYON_NUM_THREADS and default.
    assert_eq!(select_jit_compile_rayon_threads(Some("4"), Some("8"), 10), 4);
    assert_eq!(select_jit_compile_rayon_threads(Some("1"), None, 10), 1);
    assert_eq!(select_jit_compile_rayon_threads(Some("64"), None, 10), 10);
    // Fallback to RAYON_NUM_THREADS when NANOCELL_OS_JIT_COMPILE_THREADS is unset.
    assert_eq!(select_jit_compile_rayon_threads(None, Some("3"), 10), 3);
    assert_eq!(select_jit_compile_rayon_threads(None, Some("0"), 10), 2);
}
