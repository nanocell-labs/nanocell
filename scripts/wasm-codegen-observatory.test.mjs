// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Nanocell Labs

import assert from "node:assert/strict";
import test from "node:test";

import {
  analyzeWatText,
  computeJitSmellScore,
  computeKernelSmellScore,
  extractAnnotatedWatExcerpt,
  parseWasmBinaryMeta,
} from "./wasm-codegen-observatory.mjs";

const SAMPLE_KWEMU_WAT = `(module
  (type (;0;) (func (param i64 i64 i64 i64) (result i64)))
  (import "env" "memory" (memory (;0;) 1 65536 shared))
  (import "env" "guest_va" (memory (;1;) 65536 65536 shared))
  (import "env" "table" (table (;0;) 4096 funcref))
  (func $f (;0;) (type 0) (param i64 i64 i64 i64) (result i64)
    (local i32 i64 i64 i32)
    (local $x32 i32)
    ;; Cache narrowed kw_regs base pointer ($x) into local $x32
    local.get 0
    i32.wrap_i64
    local.tee $x32
    i64.load offset=8
    local.set 5
    ;; Direct load off param 0 ($x)
    local.get 0
    i32.wrap_i64
    i64.load offset=16
    local.set 6
    ;; Guest memory load off memory 1 (must NOT count as kw_regs)
    local.get 5
    i32.wrap_i64
    i64.load 1 offset=0
    i64.extend_i32_u
    local.set 5
    ;; Store back to kw_regs via cached $x32
    local.get $x32
    local.get 5
    local.get 6
    i64.add
    i64.store offset=24
    ;; Poll $irqp (param 2) twice
    local.get 2
    i32.wrap_i64
    i32.load
    br_if 0
    local.get 2
    i32.wrap_i64
    i32.atomic.load
    drop
    ;; Branching / select / dispatch metrics
    local.get 5
    local.get 6
    i32.const 1
    select
    drop
    i32.const 0
    br_table 0 0
    local.get 0
    local.get 1
    local.get 2
    local.get 3
    i32.const 42
    return_call_indirect (type 0)
  )
  (export "f" (func $f))
)`;

test("analyzeWatText accurately extracts all kwemu JIT metrics including symbolic kw_regs and irqp tracking", () => {
  const { functions, total } = analyzeWatText(SAMPLE_KWEMU_WAT);
  assert.equal(functions.length, 1);
  assert.equal(total.locals_count, 5, "should count 4 unnamed locals + 1 named local");
  assert.equal(total.memory_loads, 5, "2 kw_regs loads + 1 guest_va load + 2 irqp loads");
  assert.equal(total.memory_stores, 1, "1 kw_regs store");
  assert.equal(total.guest_va_loads, 1, "memory 1 load tracked separately");
  assert.equal(total.kw_regs_accesses, 3, "2 loads + 1 store off param 0 ($x) / $x32 alias");
  assert.equal(total.kw_regs_loads, 2);
  assert.equal(total.kw_regs_stores, 1);
  assert.equal(total.irqp_polls, 2, "both i32.load and i32.atomic.load off param 2 ($irqp)");
  assert.equal(total.i32_wrap_count, 5);
  assert.equal(total.i64_extend_count, 1);
  assert.equal(total.select_count, 1);
  assert.equal(total.br_table_count, 1);
  assert.equal(total.return_call_indirect_count, 1);
  assert.equal(total.call_indirect_count, 0);
});

test("analyzeWatText parses quoted WAT function identifiers with spaces and parens", () => {
  const wat = `(module
  (func $".Lemu.jitcore.Jit(struct a64, 4096).compileRegion" (;42;) (param i64) (result i32)
    local.get 0
    i32.wrap_i64
  )
)`;
  const { functions } = analyzeWatText(wat);
  assert.equal(functions.length, 1);
  assert.equal(functions[0].name, ".Lemu.jitcore.Jit(struct a64, 4096).compileRegion");
  assert.equal(functions[0].funcIndex, 42);
  assert.equal(functions[0].i32_wrap_count, 1);
});

test("computeJitSmellScore and computeKernelSmellScore flag severe codegen smells", () => {
  const clean = computeJitSmellScore({
    wasm_bytes: 256,
    locals_count: 6,
    i32_wrap_count: 2,
    i64_extend_count: 0,
    kw_regs_accesses: 4,
    irqp_polls: 0,
    call_indirect_count: 0,
    return_call_indirect_count: 1,
    br_table_count: 0,
    select_count: 0,
    compile_us: 120,
  });

  const ugly = computeJitSmellScore({
    wasm_bytes: 36000,
    locals_count: 80,
    i32_wrap_count: 55,
    i64_extend_count: 25,
    kw_regs_accesses: 60,
    irqp_polls: 5,
    call_indirect_count: 4,
    return_call_indirect_count: 6,
    br_table_count: 3,
    select_count: 28,
    compile_us: 12500,
  });

  assert.ok(ugly.score > clean.score * 10, `expected ugly (${ugly.score}) >> clean (${clean.score})`);
  assert.ok(ugly.smells.some((s) => s.startsWith("CRANELIFT-CLIFF")));
  assert.ok(ugly.smells.some((s) => s.startsWith("SPILL-SEVERE")));
  assert.ok(ugly.smells.some((s) => s.startsWith("WRAP/EXT-CHURN")));
  assert.ok(ugly.smells.some((s) => s.startsWith("REGFILE-THRASH")));
  assert.ok(ugly.smells.some((s) => s.startsWith("IRQP-SPAM")));
  assert.ok(ugly.smells.some((s) => s.startsWith("SLOW-COMPILE")));

  const kSmall = computeKernelSmellScore({ code_bytes: 400, insn_count: 80, locals_count: 4 });
  const kGiant = computeKernelSmellScore({
    code_bytes: 60000,
    insn_count: 12000,
    locals_count: 140,
    i32_wrap_count: 400,
    i64_extend_count: 100,
    call_indirect_count: 18,
  });
  assert.ok(kGiant > kSmall * 20);
});

test("extractAnnotatedWatExcerpt annotates hot smell instructions", () => {
  const excerpt = extractAnnotatedWatExcerpt(SAMPLE_KWEMU_WAT, 64);
  assert.match(excerpt, /\[wrap64->32\]/);
  assert.match(excerpt, /\[extend->64\]/);
  assert.match(excerpt, /\[indirect-tail-dispatch\]/);
  assert.match(excerpt, /\[dispatch-table\]/);
});

test("parseWasmBinaryMeta decodes code body sizes, name section, and kwemu.fn custom section", () => {
  // Minimal valid Wasm module with 1 defined function (body len = 4) + kwemu.fn + kwemu.ro
  const kwfnPayload = Buffer.alloc(32 + 16);
  kwfnPayload.write("KWFN", 0, "ascii");
  kwfnPayload[4] = 1; // version
  kwfnPayload[5] = (1 << 1) | (1 << 3); // FRAGMENT | RO_SEALED
  kwfnPayload.writeBigUInt64LE(0x401000n, 8);
  kwfnPayload.writeBigUInt64LE(0x401080n, 16);
  kwfnPayload.writeUInt32LE(42, 24);
  kwfnPayload.writeUInt16LE(2, 28); // 2 member PCs
  kwfnPayload.writeUInt16LE(0, 30);
  kwfnPayload.writeBigUInt64LE(0x401080n, 32);
  kwfnPayload.writeBigUInt64LE(0x4010a0n, 40);

  const kwfnName = Buffer.from("kwemu.fn", "utf8");
  const kwfnSecBody = Buffer.concat([Buffer.from([kwfnName.length]), kwfnName, kwfnPayload]);
  const kwfnSec = Buffer.concat([Buffer.from([0x00, kwfnSecBody.length]), kwfnSecBody]);

  const kwroName = Buffer.from("kwemu.ro", "utf8");
  const kwroSecBody = Buffer.concat([Buffer.from([kwroName.length]), kwroName, Buffer.from([1])]);
  const kwroSec = Buffer.concat([Buffer.from([0x00, kwroSecBody.length]), kwroSecBody]);

  const baseWasm = Buffer.from([
    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, // magic + version
    0x01, 0x04, 0x01, 0x60, 0x00, 0x00, // type section: () -> ()
    0x03, 0x02, 0x01, 0x00, // function section: 1 func of type 0
    0x0a, 0x06, 0x01, 0x04, 0x00, 0x01, 0x01, 0x0b, // code section: 1 body of 4 bytes
  ]);

  const full = Buffer.concat([baseWasm, kwfnSec, kwroSec]);
  const meta = parseWasmBinaryMeta(full);
  assert.equal(meta.numImportedFuncs, 0);
  assert.equal(meta.numDefinedFuncs, 1);
  assert.equal(meta.codeBodySizes.get(0), 4);
  assert.equal(meta.hasKwemuRo, true);
  assert.deepEqual(meta.kwemuFn, {
    version: 1,
    flags: 0x0a,
    fn_entry_pc: "0x401000",
    entry_pc: "0x401080",
    insn_count: 42,
    member_count: 2,
    internal_exit_count: 0,
    is_region: true,
    is_ro_sealed: true,
  });
});
