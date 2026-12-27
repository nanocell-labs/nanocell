#!/usr/bin/env node
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Nanocell Labs
//
// Wasm <-> Cranelift Native Assembly Codegen Observatory
//
// Inspects both:
//   1. Static kernel Wasm (`--kernel <path/to/unkernel*.wasm>`):
//      Ranks Top-N largest functions, highest instruction counts, excessive locals,
//      i32.wrap_i64 / i64.extend_* churn, call_indirect density, and cold-AOT
//      Cranelift risk functions (>32 KiB).
//   2. Live `kwemu` JIT hot blocks (`--jit-dir <dir>` from NANOCELL_OS_DUMP_HOT_WASM):
//      Disassembles every dumped JIT `.wasm` via `wasm-tools print`, parses `.wat`
//      metrics, computes a Codegen Smell Score, and emits a ranked Markdown table
//      plus annotated `.wat` excerpts for the Top-10 ugliest/hottest blocks (and
//      optional Cranelift native disassembly when `wasmtime` CLI is available).

import { execFileSync, spawn } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import readline from "node:readline";
import { pathToFileURL } from "node:url";

// =============================================================================
// Tool Discovery
// =============================================================================

function tryResolveTool(name, extraCandidates = []) {
  const candidates = [name, ...extraCandidates];
  for (const bin of candidates) {
    try {
      const out = execFileSync(bin, ["--version"], {
        encoding: "utf8",
        stdio: ["ignore", "pipe", "pipe"],
      }).trim();
      return { available: true, bin, version: out.split("\n")[0] || "unknown" };
    } catch {
      // try next candidate
    }
  }
  return { available: false, bin: null, version: null };
}

export function detectTools() {
  const home = os.homedir();
  return {
    wasmTools: tryResolveTool("wasm-tools", [
      path.join(home, ".cargo", "bin", "wasm-tools"),
      "/opt/homebrew/bin/wasm-tools",
      "/usr/local/bin/wasm-tools",
    ]),
    wasmtime: tryResolveTool("wasmtime", [
      path.join(home, ".wasmtime", "bin", "wasmtime"),
      path.join(home, ".cargo", "bin", "wasmtime"),
      "/opt/homebrew/bin/wasmtime",
    ]),
    twiggy: tryResolveTool("twiggy", [
      path.join(home, ".cargo", "bin", "twiggy"),
    ]),
    wasmObjdump: tryResolveTool("wasm-objdump", [
      "/opt/homebrew/bin/wasm-objdump",
      "/usr/local/bin/wasm-objdump",
    ]),
  };
}

// =============================================================================
// Fast Binary Wasm Metadata Parser (Section Sizes, Func Body Sizes, Names, kwemu.fn)
// =============================================================================

function readUleb128(buf, state) {
  let result = 0;
  let shift = 0;
  while (state.pos < buf.length) {
    const byte = buf[state.pos++];
    result += (byte & 0x7f) * (2 ** shift);
    if ((byte & 0x80) === 0) return result;
    shift += 7;
    if (shift > 53) throw new Error("ULEB128 overflow");
  }
  throw new Error("Unexpected EOF in ULEB128");
}

function readUtf8(buf, state, len) {
  const end = state.pos + len;
  if (end > buf.length) throw new Error("Unexpected EOF reading UTF-8 string");
  const s = buf.subarray(state.pos, end).toString("utf8");
  state.pos = end;
  return s;
}

function skipLimits(buf, state) {
  const flags = buf[state.pos++];
  readUleb128(buf, state); // min
  if (flags & 0x01) readUleb128(buf, state); // max
  if (flags & 0x08) readUleb128(buf, state); // custom page size log2
}

const SECTION_NAMES = {
  0: "custom",
  1: "type",
  2: "import",
  3: "function",
  4: "table",
  5: "memory",
  6: "global",
  7: "export",
  8: "start",
  9: "element",
  10: "code",
  11: "data",
  12: "data_count",
  13: "tag",
};

function parseKwemuFnPayload(data) {
  if (data.length < 32) return null;
  if (
    data[0] !== 0x4b ||
    data[1] !== 0x57 ||
    data[2] !== 0x46 ||
    data[3] !== 0x4e
  ) {
    return null; // magic != "KWFN"
  }
  const version = data[4];
  const flags = data[5];
  const dv = new DataView(data.buffer, data.byteOffset, data.byteLength);
  const fnEntryPc = dv.getBigUint64(8, true);
  const entryPc = dv.getBigUint64(16, true);
  const insnCount = dv.getUint32(24, true);
  const nMembers = dv.getUint16(28, true);
  const nInternalExits = dv.getUint16(30, true);
  return {
    version,
    flags,
    fn_entry_pc: `0x${fnEntryPc.toString(16)}`,
    entry_pc: `0x${entryPc.toString(16)}`,
    insn_count: insnCount,
    member_count: Math.max(nMembers, 1),
    internal_exit_count: nInternalExits,
    is_region: nMembers > 1 || (flags & (1 << 1)) !== 0,
    is_ro_sealed: (flags & (1 << 3)) !== 0,
  };
}

/**
 * Parse a Wasm binary to extract exact section sizes, per-function body byte
 * sizes, function symbol names (from the `"name"` custom section), and optional
 * `kwemu.fn` / `kwemu.ro` provenance metadata.
 */
export function parseWasmBinaryMeta(buf) {
  if (!Buffer.isBuffer(buf)) buf = Buffer.from(buf);
  if (
    buf.length < 8 ||
    buf[0] !== 0x00 ||
    buf[1] !== 0x61 ||
    buf[2] !== 0x73 ||
    buf[3] !== 0x6d
  ) {
    throw new Error("Invalid Wasm magic header");
  }

  const state = { pos: 8 };
  const sections = [];
  let numImportedFuncs = 0;
  let numDefinedFuncs = 0;
  const codeBodySizes = new Map(); // funcIdx -> byteSize
  const funcNames = new Map(); // funcIdx -> name
  let kwemuFn = null;
  let hasKwemuRo = false;

  while (state.pos < buf.length) {
    const secId = buf[state.pos++];
    const secLen = readUleb128(buf, state);
    const secStart = state.pos;
    const secEnd = secStart + secLen;
    if (secEnd > buf.length) break;

    let secLabel = SECTION_NAMES[secId] || `unknown(${secId})`;
    let count = null;

    try {
      if (secId === 2) {
        // ImportSection
        const s = { pos: secStart };
        const n = readUleb128(buf, s);
        count = n;
        for (let i = 0; i < n && s.pos < secEnd; i++) {
          const modLen = readUleb128(buf, s);
          s.pos += modLen;
          const fldLen = readUleb128(buf, s);
          s.pos += fldLen;
          const kind = buf[s.pos++];
          if (kind === 0x00) {
            numImportedFuncs++;
            readUleb128(buf, s);
          } else if (kind === 0x01) {
            s.pos += 1; // reftype
            skipLimits(buf, s);
          } else if (kind === 0x02) {
            skipLimits(buf, s);
          } else if (kind === 0x03) {
            s.pos += 2; // valtype + mut
          } else if (kind === 0x04) {
            s.pos += 1;
            readUleb128(buf, s);
          } else {
            break;
          }
        }
      } else if (secId === 3) {
        // FunctionSection
        const s = { pos: secStart };
        numDefinedFuncs = readUleb128(buf, s);
        count = numDefinedFuncs;
      } else if (secId === 10) {
        // CodeSection
        const s = { pos: secStart };
        const n = readUleb128(buf, s);
        count = n;
        for (let i = 0; i < n && s.pos < secEnd; i++) {
          const bodyLen = readUleb128(buf, s);
          codeBodySizes.set(numImportedFuncs + i, bodyLen);
          s.pos += bodyLen;
        }
      } else if (secId === 0) {
        // CustomSection
        const s = { pos: secStart };
        const nameLen = readUleb128(buf, s);
        const name = readUtf8(buf, s, nameLen);
        secLabel = `custom "${name}"`;
        const payload = buf.subarray(s.pos, secEnd);
        if (name === "name") {
          const ns = { pos: s.pos };
          while (ns.pos < secEnd) {
            const subId = buf[ns.pos++];
            const subLen = readUleb128(buf, ns);
            const subEnd = ns.pos + subLen;
            if (subEnd > secEnd) break;
            if (subId === 1) {
              // Function names subsection
              const cnt = readUleb128(buf, ns);
              for (let j = 0; j < cnt && ns.pos < subEnd; j++) {
                const idx = readUleb128(buf, ns);
                const fnLen = readUleb128(buf, ns);
                const fnName = readUtf8(buf, ns, fnLen);
                funcNames.set(idx, fnName);
              }
            }
            ns.pos = subEnd;
          }
        } else if (name === "kwemu.fn") {
          kwemuFn = parseKwemuFnPayload(payload);
        } else if (name === "kwemu.ro") {
          if (payload.length > 0 && payload[0] !== 0) hasKwemuRo = true;
        }
      }
    } catch {
      // Best-effort parsing of individual section payload
    }

    sections.push({ id: secId, name: secLabel, bytes: secLen, count });
    state.pos = secEnd;
  }

  return {
    totalBytes: buf.length,
    numImportedFuncs,
    numDefinedFuncs,
    codeBodySizes,
    funcNames,
    sections,
    kwemuFn,
    hasKwemuRo,
  };
}

// =============================================================================
// `.wat` Metric & Symbolic Origin Analyzer
// =============================================================================

const VALTYPE_RE = /\b(?:i32|i64|f32|f64|v128|funcref|externref|anyref|eqref|i31ref|structref|arrayref|exnref)\b/g;
const LOAD_RE = /^(?:i32|i64|f32|f64|v128)\.(?:load\w*|atomic\.load\w*)\b/;
const STORE_RE = /^(?:i32|i64|f32|f64|v128)\.(?:store\w*|atomic\.store\w*)\b/;
const ATOMIC_RMW_RE = /^(?:i32|i64)\.atomic\.(?:rmw\w*|cmpxchg)\b/;
const EXTEND_I64_RE = /^i64\.extend_(?:i32_[su]|8_s|16_s|32_s)\b/;
const CONST_RE = /^(?:i32|i64|f32|f64|v128)\.const\b/;
const BINARY_OP_RE =
  /^(?:i32|i64|f32|f64)\.(?:add|sub|mul|div_[su]|rem_[su]|and|or|xor|shl|shr_[su]|rotl|rotr|eq|ne|lt_[su]|gt_[su]|le_[su]|ge_[su]|min|max|copysign|add_wide|mul_wide)\b/;
const UNARY_OP_RE =
  /^(?:i32|i64|f32|f64)\.(?:eqz|clz|ctz|popcnt|abs|neg|ceil|floor|trunc|nearest|sqrt|extend\w*|wrap_i64|reinterpret_\w+|convert_\w+|demote_\w+|promote_\w+)\b/;

function stripWatComment(line) {
  const idx = line.indexOf(";;");
  return idx >= 0 ? line.slice(0, idx) : line;
}

function parenDelta(cleanLine) {
  let delta = 0;
  let inString = false;
  for (let i = 0; i < cleanLine.length; i++) {
    const ch = cleanLine[i];
    if (inString) {
      if (ch === "\\") {
        i++;
      } else if (ch === '"') {
        inString = false;
      }
      continue;
    }
    if (ch === '"') {
      inString = true;
    } else if (ch === "(") {
      delta++;
    } else if (ch === ")") {
      delta--;
    }
  }
  return delta;
}

function countLocalsInDeclLine(trimmed) {
  // Examples:
  //   (local i64 i32 i64 i64)
  //   (local $tmp i64)
  //   (local $a i32) (local $b i64)
  const matches = trimmed.match(VALTYPE_RE);
  return matches ? matches.length : 0;
}

function parseFuncHeader(line) {
  // Examples:
  //   (func $foo (;73;) (type 14) (param i64 i64 i64 i64) (result i32)
  //   (func (;0;) (type 0) (param i64 i64 i64 i64) (result i64)
  //   (func $f (export "f") (type 0) (param $x i64) (param $cpu i64) (param $irqp i64) (param $jl i64) (result i64)
  const clean = stripWatComment(line);
  const nameMatch = clean.match(/^\s*\(func\s+\$(?:"((?:[^"\\]|\\.)*)"|([^\s()]+))/);
  const idxMatch = line.match(/\(;(\d+);\)/);
  const paramNames = [];
  let paramCount = 0;

  // Match all `(param ...)` clauses in header
  const paramRe = /\(param\b([^)]*)\)/g;
  let pm;
  while ((pm = paramRe.exec(clean)) !== null) {
    const body = pm[1].trim();
    if (!body) continue;
    const named = body.match(/^(\$[^\s]+)\s+/);
    if (named) {
      paramNames[paramCount] = named[1];
      paramCount += 1;
    } else {
      const types = body.match(VALTYPE_RE);
      paramCount += types ? types.length : 0;
    }
  }

  return {
    name: nameMatch ? (nameMatch[1] ?? nameMatch[2]) : null,
    funcIndex: idxMatch ? Number(idxMatch[1]) : null,
    paramCount,
    paramNames,
  };
}

/**
 * Create a streaming per-function metric accumulator.
 * Feed lines belonging to a single `(func ...)` body via `feedLine(line)` and
 * call `finish()` when the function closes.
 */
export function createFuncAnalyzer(headerInfo = {}) {
  const m = {
    name: headerInfo.name || null,
    funcIndex: headerInfo.funcIndex ?? null,
    params_count: headerInfo.paramCount ?? 0,
    wat_lines: 0,
    insn_count: 0,
    locals_count: 0,
    memory_loads: 0,
    memory_stores: 0,
    guest_va_loads: 0,
    guest_va_stores: 0,
    i32_wrap_count: 0,
    i64_extend_count: 0,
    select_count: 0,
    br_table_count: 0,
    return_call_indirect_count: 0,
    return_call_count: 0,
    call_indirect_count: 0,
    call_count: 0,
    loop_count: 0,
    br_if_count: 0,
    kw_regs_accesses: 0,
    kw_regs_loads: 0,
    kw_regs_stores: 0,
    cpu_accesses: 0,
    irqp_polls: 0,
    local_get_count: 0,
    local_set_tee_count: 0,
    simd_insn_count: 0,
  };

  // Symbolic origin tracking for param 0 ($x -> kw_regs), param 1 ($cpu -> cpu),
  // and param 2 ($irqp -> irqp) so both direct `local.get 0; i32.wrap_i64; i64.load`
  // and cached-base-local (`local.get 0; i32.wrap_i64; local.set 43; ...`) are
  // accurately attributed.
  const localOrigin = new Map();
  localOrigin.set("0", "x");
  localOrigin.set("1", "cpu");
  localOrigin.set("2", "irqp");
  if (headerInfo.paramNames?.[0]) localOrigin.set(headerInfo.paramNames[0], "x");
  if (headerInfo.paramNames?.[1]) localOrigin.set(headerInfo.paramNames[1], "cpu");
  if (headerInfo.paramNames?.[2]) localOrigin.set(headerInfo.paramNames[2], "irqp");

  const stack = [];
  const pop = () => (stack.length > 0 ? stack.pop() : null);

  function feedLine(rawLine) {
    const trimmed = stripWatComment(rawLine).trim();
    if (!trimmed) return;
    m.wat_lines += 1;

    if (trimmed.startsWith("(local")) {
      m.locals_count += countLocalsInDeclLine(trimmed);
      return;
    }
    if (trimmed.startsWith("(") || trimmed === ")") {
      return;
    }

    m.insn_count += 1;

    // Control flow resets abstract value stack conservatively while keeping localOrigin
    if (
      trimmed.startsWith("block") ||
      trimmed.startsWith("loop") ||
      trimmed.startsWith("if") ||
      trimmed.startsWith("else") ||
      trimmed === "end" ||
      trimmed === "unreachable" ||
      trimmed === "return"
    ) {
      if (trimmed.startsWith("loop")) m.loop_count += 1;
      stack.length = 0;
      return;
    }
    if (trimmed.startsWith("br_table")) {
      m.br_table_count += 1;
      stack.length = 0;
      return;
    }
    if (trimmed.startsWith("br_if")) {
      m.br_if_count += 1;
      pop();
      return;
    }
    if (trimmed.startsWith("br ") || trimmed === "br") {
      stack.length = 0;
      return;
    }

    // Calls / tail calls
    if (trimmed.startsWith("return_call_indirect")) {
      m.return_call_indirect_count += 1;
      stack.length = 0;
      return;
    }
    if (trimmed.startsWith("return_call")) {
      m.return_call_count += 1;
      stack.length = 0;
      return;
    }
    if (trimmed.startsWith("call_indirect")) {
      m.call_indirect_count += 1;
      stack.length = 0;
      return;
    }
    if (trimmed.startsWith("call ")) {
      m.call_count += 1;
      stack.length = 0;
      return;
    }

    // SIMD prefix tracking
    if (
      trimmed.startsWith("v128.") ||
      trimmed.startsWith("i8x16.") ||
      trimmed.startsWith("i16x8.") ||
      trimmed.startsWith("i32x4.") ||
      trimmed.startsWith("i64x2.") ||
      trimmed.startsWith("f32x4.") ||
      trimmed.startsWith("f64x2.")
    ) {
      m.simd_insn_count += 1;
    }

    // Local operations
    if (trimmed.startsWith("local.get ")) {
      m.local_get_count += 1;
      const id = trimmed.slice(10).trim().split(/\s+/)[0];
      stack.push(localOrigin.get(id) ?? null);
      return;
    }
    if (trimmed.startsWith("local.set ")) {
      m.local_set_tee_count += 1;
      const id = trimmed.slice(10).trim().split(/\s+/)[0];
      const tag = pop();
      if (tag === "x" || tag === "cpu" || tag === "irqp") {
        localOrigin.set(id, tag);
      } else if (id !== "0" && id !== "1" && id !== "2") {
        localOrigin.delete(id);
      }
      return;
    }
    if (trimmed.startsWith("local.tee ")) {
      m.local_set_tee_count += 1;
      const id = trimmed.slice(10).trim().split(/\s+/)[0];
      const tag = stack.length > 0 ? stack[stack.length - 1] : null;
      if (tag === "x" || tag === "cpu" || tag === "irqp") {
        localOrigin.set(id, tag);
      } else if (id !== "0" && id !== "1" && id !== "2") {
        localOrigin.delete(id);
      }
      return;
    }
    if (trimmed.startsWith("global.get ")) {
      stack.push(null);
      return;
    }
    if (trimmed.startsWith("global.set ")) {
      pop();
      return;
    }

    // Width conversions
    if (trimmed === "i32.wrap_i64") {
      m.i32_wrap_count += 1;
      // Preserve pointer origin tag across i64 -> i32 address narrowing
      return;
    }
    if (EXTEND_I64_RE.test(trimmed)) {
      m.i64_extend_count += 1;
      const top = pop();
      stack.push(top === "x" || top === "cpu" || top === "irqp" ? top : null);
      return;
    }

    // Memory loads
    if (LOAD_RE.test(trimmed)) {
      m.memory_loads += 1;
      const isMem1 = /\s(?:1|\$guest_va)(?:\s|$)/.test(trimmed);
      if (isMem1) m.guest_va_loads += 1;
      const addrTag = pop();
      if (!isMem1) {
        if (addrTag === "x") {
          m.kw_regs_accesses += 1;
          m.kw_regs_loads += 1;
        } else if (addrTag === "cpu") {
          m.cpu_accesses += 1;
        } else if (addrTag === "irqp") {
          m.irqp_polls += 1;
        }
      }
      stack.push(null);
      return;
    }

    // Memory stores
    if (STORE_RE.test(trimmed)) {
      m.memory_stores += 1;
      const isMem1 = /\s(?:1|\$guest_va)(?:\s|$)/.test(trimmed);
      if (isMem1) m.guest_va_stores += 1;
      pop(); // stored value
      const addrTag = pop(); // address
      if (!isMem1) {
        if (addrTag === "x") {
          m.kw_regs_accesses += 1;
          m.kw_regs_stores += 1;
        } else if (addrTag === "cpu") {
          m.cpu_accesses += 1;
        } else if (addrTag === "irqp") {
          m.irqp_polls += 1;
        }
      }
      return;
    }

    if (ATOMIC_RMW_RE.test(trimmed)) {
      m.memory_loads += 1;
      m.memory_stores += 1;
      pop();
      const addrTag = pop();
      if (addrTag === "x") m.kw_regs_accesses += 1;
      else if (addrTag === "cpu") m.cpu_accesses += 1;
      else if (addrTag === "irqp") m.irqp_polls += 1;
      stack.push(null);
      return;
    }

    // Select
    if (trimmed === "select" || trimmed.startsWith("select ")) {
      m.select_count += 1;
      pop();
      pop();
      pop();
      stack.push(null);
      return;
    }

    // Constants
    if (CONST_RE.test(trimmed)) {
      stack.push("const");
      return;
    }

    // Address addition preserves base pointer origin when adding an offset
    if (trimmed === "i32.add" || trimmed === "i64.add") {
      const b = pop();
      const a = pop();
      if (a === "x" || b === "x") stack.push("x");
      else if (a === "cpu" || b === "cpu") stack.push("cpu");
      else if (a === "irqp" || b === "irqp") stack.push("irqp");
      else stack.push(null);
      return;
    }

    if (trimmed === "drop") {
      pop();
      return;
    }

    if (BINARY_OP_RE.test(trimmed)) {
      pop();
      pop();
      stack.push(null);
      return;
    }

    if (UNARY_OP_RE.test(trimmed)) {
      pop();
      stack.push(null);
      return;
    }
  }

  return {
    feedLine,
    finish() {
      return m;
    },
  };
}

/**
 * Synchronously parse a full `.wat` string (ideal for JIT micro-modules and unit tests)
 * and return both per-function metrics and aggregated module totals.
 */
export function analyzeWatText(watText) {
  const lines = watText.split(/\r?\n/);
  const functions = [];
  let current = null;
  let funcParenDepth = 0;

  for (const line of lines) {
    const clean = stripWatComment(line);
    if (!current) {
      if (/^\s*\(func\b/.test(clean)) {
        const hdr = parseFuncHeader(line);
        current = createFuncAnalyzer(hdr);
        current.feedLine(line);
        funcParenDepth = parenDelta(clean);
        if (funcParenDepth <= 0) {
          functions.push(current.finish());
          current = null;
          funcParenDepth = 0;
        }
      }
      continue;
    }

    current.feedLine(line);
    funcParenDepth += parenDelta(clean);
    if (funcParenDepth <= 0) {
      functions.push(current.finish());
      current = null;
      funcParenDepth = 0;
    }
  }
  if (current) {
    functions.push(current.finish());
  }

  const total = {
    func_count: functions.length,
    wat_lines: lines.filter((l) => l.trim().length > 0).length,
    insn_count: 0,
    locals_count: 0,
    max_func_locals: 0,
    memory_loads: 0,
    memory_stores: 0,
    guest_va_loads: 0,
    guest_va_stores: 0,
    i32_wrap_count: 0,
    i64_extend_count: 0,
    select_count: 0,
    br_table_count: 0,
    return_call_indirect_count: 0,
    return_call_count: 0,
    call_indirect_count: 0,
    call_count: 0,
    loop_count: 0,
    br_if_count: 0,
    kw_regs_accesses: 0,
    kw_regs_loads: 0,
    kw_regs_stores: 0,
    cpu_accesses: 0,
    irqp_polls: 0,
    local_get_count: 0,
    local_set_tee_count: 0,
    simd_insn_count: 0,
  };

  for (const f of functions) {
    total.insn_count += f.insn_count;
    total.locals_count += f.locals_count;
    if (f.locals_count > total.max_func_locals) total.max_func_locals = f.locals_count;
    total.memory_loads += f.memory_loads;
    total.memory_stores += f.memory_stores;
    total.guest_va_loads += f.guest_va_loads;
    total.guest_va_stores += f.guest_va_stores;
    total.i32_wrap_count += f.i32_wrap_count;
    total.i64_extend_count += f.i64_extend_count;
    total.select_count += f.select_count;
    total.br_table_count += f.br_table_count;
    total.return_call_indirect_count += f.return_call_indirect_count;
    total.return_call_count += f.return_call_count;
    total.call_indirect_count += f.call_indirect_count;
    total.call_count += f.call_count;
    total.loop_count += f.loop_count;
    total.br_if_count += f.br_if_count;
    total.kw_regs_accesses += f.kw_regs_accesses;
    total.kw_regs_loads += f.kw_regs_loads;
    total.kw_regs_stores += f.kw_regs_stores;
    total.cpu_accesses += f.cpu_accesses;
    total.irqp_polls += f.irqp_polls;
    total.local_get_count += f.local_get_count;
    total.local_set_tee_count += f.local_set_tee_count;
    total.simd_insn_count += f.simd_insn_count;
  }

  return { functions, total };
}

// =============================================================================
// Codegen Smell Scoring & Diagnostic Tagging
// =============================================================================

export function computeJitSmellScore(m) {
  const bytes = m.wasm_bytes || 0;
  const peakLocals = m.max_func_locals ?? m.locals_count ?? 0;
  const wraps = m.i32_wrap_count || 0;
  const extends_ = m.i64_extend_count || 0;
  const kwRegs = m.kw_regs_accesses || 0;
  const irqp = m.irqp_polls || 0;
  const callInd = m.call_indirect_count || 0;
  const retCallInd = m.return_call_indirect_count || 0;
  const brTable = m.br_table_count || 0;
  const selects = m.select_count || 0;
  const compileUs = m.compile_us || 0;

  let score = 0;
  score += bytes / 128;
  if (bytes > 16384) score += 40;
  if (bytes > 32768) score += 100;

  score += peakLocals * 1.5;
  if (peakLocals > 48) score += (peakLocals - 48) * 3.0;

  score += wraps * 1.5 + extends_ * 1.2;
  score += kwRegs * 1.0;
  score += irqp * 4.0;
  score += callInd * 12.0 + retCallInd * 6.0 + brTable * 8.0 + selects * 1.0;
  score += compileUs / 250;

  const smells = [];
  if (bytes > 32768) smells.push("CRANELIFT-CLIFF(>32KB)");
  else if (bytes > 16384) smells.push("HUGE(>16KB)");
  if (peakLocals > 64) smells.push(`SPILL-SEVERE(${peakLocals} locals)`);
  else if (peakLocals > 32) smells.push(`SPILL-RISK(${peakLocals} locals)`);
  if (wraps + extends_ >= 40) smells.push(`WRAP/EXT-CHURN(${wraps + extends_})`);
  if (kwRegs >= 30) smells.push(`REGFILE-THRASH(${kwRegs})`);
  if (irqp >= 3) smells.push(`IRQP-SPAM(${irqp})`);
  if (callInd + retCallInd >= 6) smells.push(`INDIRECT-HEAVY(${callInd + retCallInd})`);
  if (brTable >= 2) smells.push(`BR_TABLE(${brTable})`);
  if (selects >= 20) smells.push(`SELECT-STORM(${selects})`);
  if (compileUs >= 5000) smells.push(`SLOW-COMPILE(${(compileUs / 1000).toFixed(1)}ms)`);

  return {
    score: Math.round(score * 10) / 10,
    smells,
  };
}

export function computeKernelSmellScore(f) {
  const bytes = f.code_bytes || 0;
  const locals = f.locals_count || 0;
  const churn = (f.i32_wrap_count || 0) + (f.i64_extend_count || 0);
  const callInd = f.call_indirect_count || 0;
  const insns = f.insn_count || 0;

  let score =
    bytes / 256 +
    insns / 100 +
    locals * 1.5 +
    (locals > 64 ? (locals - 64) * 3.0 : 0) +
    churn * 0.6 +
    callInd * 8.0 +
    (bytes > 32768 ? 150 : bytes > 16384 ? 40 : 0);

  return Math.round(score * 10) / 10;
}

/**
 * Build a concise annotated `.wat` excerpt highlighting the densest hotspot
 * windows (header + locals + first hotspot snippet) for a dumped JIT block.
 */
export function extractAnnotatedWatExcerpt(watText, maxLines = 48) {
  const rawLines = watText.split(/\r?\n/);
  const headerLines = [];
  let bodyStart = 0;

  for (let i = 0; i < rawLines.length; i++) {
    const t = rawLines[i].trim();
    if (
      t.startsWith("(module") ||
      t.startsWith("(type") ||
      t.startsWith("(import") ||
      t.startsWith("(func") ||
      t.startsWith("(local")
    ) {
      headerLines.push({ lineNo: i + 1, text: rawLines[i] });
      bodyStart = i + 1;
      if (headerLines.length >= 14) break;
    } else if (bodyStart > 0 && headerLines.length > 0 && !t.startsWith("(export")) {
      break;
    }
  }

  // Score sliding windows in the body to surface the ugliest instruction cluster
  const windowSize = Math.max(8, maxLines - headerLines.length - 4);
  let bestStart = bodyStart;
  let bestScore = -1;

  for (let i = bodyStart; i < rawLines.length; i++) {
    let wScore = 0;
    const end = Math.min(rawLines.length, i + windowSize);
    for (let j = i; j < end; j++) {
      const t = rawLines[j].trim();
      if (t.includes("i32.wrap_i64") || EXTEND_I64_RE.test(t)) wScore += 3;
      else if (t.startsWith("return_call_indirect") || t.startsWith("call_indirect")) wScore += 6;
      else if (t.startsWith("br_table")) wScore += 7;
      else if (t === "select" || t.startsWith("select ")) wScore += 2;
      else if (LOAD_RE.test(t) || STORE_RE.test(t)) wScore += 2;
    }
    if (wScore > bestScore) {
      bestScore = wScore;
      bestStart = i;
    }
  }

  const out = [];
  for (const h of headerLines) {
    out.push(`${String(h.lineNo).padStart(4, " ")} | ${h.text}`);
  }
  if (bestStart > bodyStart) {
    out.push(`     | ... (${bestStart - bodyStart} lines omitted; jumping to densest codegen hotspot) ...`);
  }
  const sliceEnd = Math.min(rawLines.length, bestStart + windowSize);
  for (let i = bestStart; i < sliceEnd; i++) {
    const line = rawLines[i];
    const t = line.trim();
    const tags = [];
    if (t === "i32.wrap_i64") tags.push("wrap64->32");
    if (EXTEND_I64_RE.test(t)) tags.push("extend->64");
    if (t.startsWith("return_call_indirect")) tags.push("indirect-tail-dispatch");
    if (t.startsWith("call_indirect")) tags.push("indirect-call");
    if (t.startsWith("br_table")) tags.push("dispatch-table");
    if (t === "select" || t.startsWith("select ")) tags.push("select");
    const suffix = tags.length > 0 ? `   ;; <-- [${tags.join(", ")}]` : "";
    out.push(`${String(i + 1).padStart(4, " ")} | ${line}${suffix}`);
  }
  if (sliceEnd < rawLines.length) {
    out.push(`     | ... (${rawLines.length - sliceEnd} trailing lines omitted) ...`);
  }
  return out.join("\n");
}

// =============================================================================
// Mode 1: Static Kernel Wasm Analysis (`--kernel`)
// =============================================================================

export async function analyzeKernelWasm(wasmPath, opts = {}) {
  const tools = opts.tools || detectTools();
  if (!tools.wasmTools.available) {
    throw new Error("`wasm-tools` is required but was not found in PATH or ~/.cargo/bin");
  }

  const absPath = path.resolve(wasmPath);
  const buf = fs.readFileSync(absPath);
  const binMeta = parseWasmBinaryMeta(buf);

  const functions = [];
  await new Promise((resolve, reject) => {
    const child = spawn(tools.wasmTools.bin, ["print", absPath], {
      stdio: ["ignore", "pipe", "pipe"],
    });
    let stderr = "";
    child.stderr.on("data", (chunk) => {
      stderr += chunk.toString("utf8");
    });

    const rl = readline.createInterface({ input: child.stdout, crlfDelay: Infinity });
    let current = null;
    let funcParenDepth = 0;
    let fallbackIdx = binMeta.numImportedFuncs;

    rl.on("line", (line) => {
      const clean = stripWatComment(line);
      if (!current) {
        if (line.startsWith("  (func ")) {
          const hdr = parseFuncHeader(line);
          if (hdr.funcIndex === null) hdr.funcIndex = fallbackIdx++;
          else fallbackIdx = hdr.funcIndex + 1;
          current = createFuncAnalyzer(hdr);
          current.feedLine(line);
          funcParenDepth = parenDelta(clean);
          if (funcParenDepth <= 0) {
            functions.push(finalizeKernelFunc(current.finish(), binMeta));
            current = null;
            funcParenDepth = 0;
          }
        }
        return;
      }

      current.feedLine(line);
      funcParenDepth += parenDelta(clean);
      if (funcParenDepth <= 0) {
        functions.push(finalizeKernelFunc(current.finish(), binMeta));
        current = null;
        funcParenDepth = 0;
      }
    });

    child.on("error", reject);
    child.on("close", (code) => {
      if (current) {
        functions.push(finalizeKernelFunc(current.finish(), binMeta));
        current = null;
      }
      if (code !== 0) {
        reject(new Error(`wasm-tools print exited with ${code}: ${stderr.trim()}`));
      } else {
        resolve();
      }
    });
  });

  // Optional `twiggy top` snapshot if installed
  let twiggyTop = null;
  if (tools.twiggy.available) {
    try {
      twiggyTop = execFileSync(tools.twiggy.bin, ["top", "-n", "20", absPath], {
        encoding: "utf8",
        stdio: ["ignore", "pipe", "pipe"],
      }).trim();
    } catch {
      twiggyTop = null;
    }
  }

  const totalCodeBytes = functions.reduce((a, f) => a + f.code_bytes, 0);
  const totalInsns = functions.reduce((a, f) => a + f.insn_count, 0);
  const totalWraps = functions.reduce((a, f) => a + f.i32_wrap_count, 0);
  const totalExtends = functions.reduce((a, f) => a + f.i64_extend_count, 0);
  const totalCallIndirect = functions.reduce((a, f) => a + f.call_indirect_count, 0);
  const coldAotRisk32k = functions
    .filter((f) => f.code_bytes > 32768)
    .sort((a, b) => b.code_bytes - a.code_bytes);
  const coldAotRisk16k = functions
    .filter((f) => f.code_bytes > 16384 && f.code_bytes <= 32768)
    .sort((a, b) => b.code_bytes - a.code_bytes);

  return {
    path: absPath,
    tools,
    binary: {
      totalBytes: binMeta.totalBytes,
      numImportedFuncs: binMeta.numImportedFuncs,
      numDefinedFuncs: binMeta.numDefinedFuncs,
      sections: binMeta.sections,
    },
    summary: {
      analyzedFuncs: functions.length,
      totalCodeBytes,
      totalInsns,
      totalWraps,
      totalExtends,
      totalCallIndirect,
      coldAotRisk32kCount: coldAotRisk32k.length,
      coldAotRisk32kBytes: coldAotRisk32k.reduce((a, f) => a + f.code_bytes, 0),
      coldAotRisk16kCount: coldAotRisk16k.length,
    },
    rankings: {
      byBytes: [...functions].sort((a, b) => b.code_bytes - a.code_bytes).slice(0, opts.top || 20),
      byInsns: [...functions].sort((a, b) => b.insn_count - a.insn_count).slice(0, opts.top || 20),
      byLocals: [...functions].sort((a, b) => b.locals_count - a.locals_count).slice(0, opts.top || 20),
      byWrapExtend: [...functions]
        .sort(
          (a, b) =>
            b.i32_wrap_count + b.i64_extend_count - (a.i32_wrap_count + a.i64_extend_count),
        )
        .slice(0, opts.top || 20),
      byCallIndirect: [...functions]
        .filter((f) => f.call_indirect_count > 0)
        .sort((a, b) => b.call_indirect_count - a.call_indirect_count)
        .slice(0, opts.top || 20),
      byCallIndirectDensity: [...functions]
        .filter((f) => f.call_indirect_count >= 3 && f.insn_count >= 20)
        .sort((a, b) => b.call_indirect_per_k_insns - a.call_indirect_per_k_insns)
        .slice(0, opts.top || 20),
      coldAotRisk32k,
      bySmell: [...functions].sort((a, b) => b.smell_score - a.smell_score).slice(0, opts.top || 20),
    },
    twiggyTop,
  };
}

function finalizeKernelFunc(f, binMeta) {
  const idx = f.funcIndex;
  const code_bytes = binMeta.codeBodySizes.get(idx) ?? 0;
  const name = f.name || binMeta.funcNames.get(idx) || `func_${idx}`;
  const wrap_extend_total = f.i32_wrap_count + f.i64_extend_count;
  const call_indirect_per_k_insns =
    f.insn_count > 0 ? Math.round((f.call_indirect_count * 10000) / f.insn_count) / 10 : 0;
  const wrap_extend_per_k_insns =
    f.insn_count > 0 ? Math.round((wrap_extend_total * 10000) / f.insn_count) / 10 : 0;

  const enriched = {
    ...f,
    name,
    code_bytes,
    wrap_extend_total,
    call_indirect_per_k_insns,
    wrap_extend_per_k_insns,
  };
  enriched.smell_score = computeKernelSmellScore(enriched);
  return enriched;
}

// =============================================================================
// Mode 2: Dynamic `kwemu` JIT Block Analysis (`--jit-dir`)
// =============================================================================

function parseFilenameFallback(filename) {
  const m = filename.match(/^slot_(\d+)_pc_([0-9a-fA-F]+)_(\d+)B\.wasm$/);
  if (!m) return { slot: null, pc: "0x0", wasm_bytes: null };
  return {
    slot: Number(m[1]),
    pc: `0x${m[2].toLowerCase()}`,
    wasm_bytes: Number(m[3]),
  };
}

export async function analyzeJitDir(jitDir, opts = {}) {
  const tools = opts.tools || detectTools();
  if (!tools.wasmTools.available) {
    throw new Error("`wasm-tools` is required but was not found in PATH or ~/.cargo/bin");
  }

  const absDir = path.resolve(jitDir);
  if (!fs.existsSync(absDir)) {
    throw new Error(`JIT dump directory does not exist: ${absDir}`);
  }

  // Load manifest.jsonl if present
  const manifestByFile = new Map();
  const manifestPath = path.join(absDir, "manifest.jsonl");
  if (fs.existsSync(manifestPath)) {
    const raw = fs.readFileSync(manifestPath, "utf8");
    for (const line of raw.split(/\r?\n/)) {
      const t = line.trim();
      if (!t) continue;
      try {
        const rec = JSON.parse(t);
        const key =
          rec.file ||
          `slot_${rec.slot}_pc_${String(rec.pc).replace(/^0x/i, "")}_${rec.wasm_bytes}B.wasm`;
        manifestByFile.set(key, rec);
      } catch {
        // skip malformed line
      }
    }
  }

  const wasmFiles = fs
    .readdirSync(absDir)
    .filter((f) => f.endsWith(".wasm"))
    .sort();

  const blocks = [];
  for (const filename of wasmFiles) {
    const fullPath = path.join(absDir, filename);
    const buf = fs.readFileSync(fullPath);
    let binMeta = null;
    try {
      binMeta = parseWasmBinaryMeta(buf);
    } catch {
      binMeta = null;
    }

    let watText;
    try {
      watText = execFileSync(tools.wasmTools.bin, ["print", fullPath], {
        encoding: "utf8",
        maxBuffer: 32 * 1024 * 1024,
        stdio: ["ignore", "pipe", "pipe"],
      });
    } catch (err) {
      continue;
    }

    const parsed = analyzeWatText(watText);
    const manifest = manifestByFile.get(filename) || {};
    const fallback = parseFilenameFallback(filename);

    const pc =
      manifest.pc ??
      binMeta?.kwemuFn?.entry_pc ??
      fallback.pc ??
      "0x0";
    const slot = manifest.slot ?? fallback.slot ?? -1;
    const is_region =
      manifest.is_region ??
      binMeta?.kwemuFn?.is_region ??
      (parsed.total.func_count > 1 || parsed.total.br_table_count > 0);
    const is_ro_sealed =
      manifest.is_ro_sealed ??
      (binMeta?.kwemuFn?.is_ro_sealed || binMeta?.hasKwemuRo || false);
    const member_count =
      manifest.member_count ??
      binMeta?.kwemuFn?.member_count ??
      Math.max(parsed.total.func_count, 1);
    const compile_us = manifest.compile_us ?? 0;

    const record = {
      file: filename,
      path: fullPath,
      slot,
      pc,
      wasm_bytes: buf.length,
      compile_us,
      is_region,
      is_ro_sealed,
      member_count,
      ...parsed.total,
    };

    const { score, smells } = computeJitSmellScore(record);
    record.smell_score = score;
    record.smells = smells;
    record._watText = watText;
    blocks.push(record);
  }

  blocks.sort((a, b) => b.smell_score - a.smell_score);

  const topN = opts.top || 10;
  const topExcerpts = blocks.slice(0, topN).map((b, i) => {
    let craneliftNote = null;
    if (tools.wasmtime.available) {
      try {
        const tmpCwasm = path.join(os.tmpdir(), `nc-obs-${process.pid}-${i}.cwasm`);
        execFileSync(tools.wasmtime.bin, ["compile", "-o", tmpCwasm, b.path], {
          stdio: ["ignore", "pipe", "pipe"],
        });
        const cwasmSize = fs.statSync(tmpCwasm).size;
        fs.rmSync(tmpCwasm, { force: true });
        craneliftNote = `wasmtime compile succeeded (${cwasmSize} B .cwasm, ${(cwasmSize / Math.max(b.wasm_bytes, 1)).toFixed(1)}x expansion)`;
      } catch (e) {
        craneliftNote = `wasmtime compile skipped (${e.message.split("\n")[0]})`;
      }
    }
    return {
      rank: i + 1,
      file: b.file,
      slot: b.slot,
      pc: b.pc,
      wasm_bytes: b.wasm_bytes,
      wat_lines: b.wat_lines,
      insn_count: b.insn_count,
      locals_count: b.locals_count,
      max_func_locals: b.max_func_locals,
      func_count: b.func_count,
      memory_loads: b.memory_loads,
      memory_stores: b.memory_stores,
      i32_wrap_count: b.i32_wrap_count,
      i64_extend_count: b.i64_extend_count,
      select_count: b.select_count,
      br_table_count: b.br_table_count,
      return_call_indirect_count: b.return_call_indirect_count,
      call_indirect_count: b.call_indirect_count,
      kw_regs_accesses: b.kw_regs_accesses,
      cpu_accesses: b.cpu_accesses,
      irqp_polls: b.irqp_polls,
      compile_us: b.compile_us,
      is_region: b.is_region,
      is_ro_sealed: b.is_ro_sealed,
      member_count: b.member_count,
      smell_score: b.smell_score,
      smells: b.smells,
      craneliftNote,
      excerpt: extractAnnotatedWatExcerpt(b._watText, 44),
    };
  });

  // Strip raw `_watText` from returned block records so JSON output stays compact
  const cleanBlocks = blocks.map(({ _watText, ...rest }) => rest);

  const summary = {
    totalBlocks: cleanBlocks.length,
    regionBlocks: cleanBlocks.filter((b) => b.is_region).length,
    roSealedBlocks: cleanBlocks.filter((b) => b.is_ro_sealed).length,
    totalWasmBytes: cleanBlocks.reduce((a, b) => a + b.wasm_bytes, 0),
    totalInsns: cleanBlocks.reduce((a, b) => a + b.insn_count, 0),
    totalLoads: cleanBlocks.reduce((a, b) => a + b.memory_loads, 0),
    totalStores: cleanBlocks.reduce((a, b) => a + b.memory_stores, 0),
    totalWraps: cleanBlocks.reduce((a, b) => a + b.i32_wrap_count, 0),
    totalExtends: cleanBlocks.reduce((a, b) => a + b.i64_extend_count, 0),
    totalKwRegsAccesses: cleanBlocks.reduce((a, b) => a + b.kw_regs_accesses, 0),
    totalIrqpPolls: cleanBlocks.reduce((a, b) => a + b.irqp_polls, 0),
    totalSelects: cleanBlocks.reduce((a, b) => a + b.select_count, 0),
    totalBrTables: cleanBlocks.reduce((a, b) => a + b.br_table_count, 0),
    totalReturnCallIndirect: cleanBlocks.reduce((a, b) => a + b.return_call_indirect_count, 0),
    totalCallIndirect: cleanBlocks.reduce((a, b) => a + b.call_indirect_count, 0),
    maxLocals: cleanBlocks.reduce((a, b) => Math.max(a, b.max_func_locals ?? b.locals_count), 0),
    maxWasmBytes: cleanBlocks.reduce((a, b) => Math.max(a, b.wasm_bytes), 0),
    medianWasmBytes: median(cleanBlocks.map((b) => b.wasm_bytes)),
    p95CompileUs: percentile(cleanBlocks.map((b) => b.compile_us), 95),
  };

  return {
    dir: absDir,
    tools,
    summary,
    blocks: cleanBlocks,
    topExcerpts,
  };
}

function median(arr) {
  if (arr.length === 0) return 0;
  const s = [...arr].sort((a, b) => a - b);
  const mid = Math.floor(s.length / 2);
  return s.length % 2 === 0 ? Math.round((s[mid - 1] + s[mid]) / 2) : s[mid];
}

function percentile(arr, p) {
  if (arr.length === 0) return 0;
  const s = [...arr].sort((a, b) => a - b);
  const idx = Math.min(s.length - 1, Math.floor((p / 100) * s.length));
  return s[idx];
}

// =============================================================================
// Markdown Rendering
// =============================================================================

function fmtBytes(n) {
  if (n >= 1024 * 1024) return `${(n / (1024 * 1024)).toFixed(2)} MiB`;
  if (n >= 1024) return `${(n / 1024).toFixed(1)} KiB`;
  return `${n} B`;
}

function truncName(name, max = 56) {
  if (!name) return "(anon)";
  return name.length > max ? `${name.slice(0, max - 3)}...` : name;
}

export function renderKernelReport(analysis) {
  const s = analysis.summary;
  const lines = [];
  lines.push(`# Static Kernel Wasm Codegen Observatory`);
  lines.push("");
  lines.push(`- **Target**: \`${analysis.path}\` (${fmtBytes(analysis.binary.totalBytes)})`);
  lines.push(
    `- **Functions**: ${analysis.binary.numDefinedFuncs.toLocaleString()} defined (+ ${analysis.binary.numImportedFuncs} imported), total code section **${fmtBytes(s.totalCodeBytes)}**, **${s.totalInsns.toLocaleString()}** instructions`,
  );
  lines.push(
    `- **Global Churn Totals**: \`i32.wrap_i64\` = **${s.totalWraps.toLocaleString()}**, \`i64.extend_*\` = **${s.totalExtends.toLocaleString()}**, \`call_indirect\` = **${s.totalCallIndirect.toLocaleString()}**`,
  );
  lines.push(
    `- **Cold-AOT Cranelift Risk (>32 KiB)**: **${s.coldAotRisk32kCount}** functions totaling **${fmtBytes(s.coldAotRisk32kBytes)}** (${((s.coldAotRisk32kBytes * 100) / Math.max(s.totalCodeBytes, 1)).toFixed(1)}% of code); 16-32 KiB warning tier: **${s.coldAotRisk16kCount}** functions`,
  );
  lines.push(
    `- **Toolchain**: \`wasm-tools\`=${analysis.tools.wasmTools.version}, \`twiggy\`=${analysis.tools.twiggy.available ? analysis.tools.twiggy.version : "not installed"}, \`wasmtime\`=${analysis.tools.wasmtime.available ? analysis.tools.wasmtime.version : "not installed"}, \`wasm-objdump\`=${analysis.tools.wasmObjdump.available ? analysis.tools.wasmObjdump.version : "not installed"}`,
  );
  lines.push("");

  // 1. Top-20 Largest Functions
  lines.push("## 1. Top-20 Largest Functions (Wasm Code Bytes & Cold-AOT Risk)");
  lines.push("");
  lines.push("| Rank | Function | Code Bytes | Insns | Locals | wrap/ext | call_ind | Risk |");
  lines.push("|---:|---|---:|---:|---:|---:|---:|---|");
  analysis.rankings.byBytes.forEach((f, i) => {
    const risk =
      f.code_bytes > 32768
        ? "CRANELIFT-CLIFF (>32 KiB)"
        : f.code_bytes > 16384
          ? "WARN (>16 KiB)"
          : "ok";
    lines.push(
      `| ${i + 1} | \`${truncName(f.name)}\` | ${f.code_bytes.toLocaleString()} (${fmtBytes(f.code_bytes)}) | ${f.insn_count.toLocaleString()} | ${f.locals_count} | ${f.wrap_extend_total.toLocaleString()} | ${f.call_indirect_count} | ${risk} |`,
    );
  });
  lines.push("");

  // 2. Top-20 Highest Instruction Counts
  lines.push("## 2. Top-20 Highest Instruction-Count Functions");
  lines.push("");
  lines.push("| Rank | Function | Insns | Code Bytes | Loads | Stores | Locals |");
  lines.push("|---:|---|---:|---:|---:|---:|---:|");
  analysis.rankings.byInsns.forEach((f, i) => {
    lines.push(
      `| ${i + 1} | \`${truncName(f.name)}\` | ${f.insn_count.toLocaleString()} | ${fmtBytes(f.code_bytes)} | ${f.memory_loads.toLocaleString()} | ${f.memory_stores.toLocaleString()} | ${f.locals_count} |`,
    );
  });
  lines.push("");

  // 3. Top-20 Excessive Local Counts
  lines.push("## 3. Top-20 Excessive Local Count Functions (regalloc2 Spill Risk)");
  lines.push("");
  lines.push("| Rank | Function | Locals | Params | Insns | Code Bytes |");
  lines.push("|---:|---|---:|---:|---:|---:|");
  analysis.rankings.byLocals.forEach((f, i) => {
    lines.push(
      `| ${i + 1} | \`${truncName(f.name)}\` | **${f.locals_count}** | ${f.params_count} | ${f.insn_count.toLocaleString()} | ${fmtBytes(f.code_bytes)} |`,
    );
  });
  lines.push("");

  // 4. Top-20 i32.wrap_i64 / i64.extend_* Churn
  lines.push("## 4. Top-20 `i32.wrap_i64` / `i64.extend_*` Churn Functions");
  lines.push("");
  lines.push("| Rank | Function | Total Churn | `i32.wrap_i64` | `i64.extend_*` | Churn / 1k Insns | Insns |");
  lines.push("|---:|---|---:|---:|---:|---:|---:|");
  analysis.rankings.byWrapExtend.forEach((f, i) => {
    lines.push(
      `| ${i + 1} | \`${truncName(f.name)}\` | **${f.wrap_extend_total.toLocaleString()}** | ${f.i32_wrap_count.toLocaleString()} | ${f.i64_extend_count.toLocaleString()} | ${f.wrap_extend_per_k_insns} | ${f.insn_count.toLocaleString()} |`,
    );
  });
  lines.push("");

  // 5. Top-20 call_indirect Count & Density
  lines.push("## 5. Top-20 `call_indirect` Hotspots (Count & Density)");
  lines.push("");
  lines.push("| Rank | Function | `call_indirect` | Density (/1k insns) | Insns | Code Bytes |");
  lines.push("|---:|---|---:|---:|---:|---:|");
  analysis.rankings.byCallIndirect.forEach((f, i) => {
    lines.push(
      `| ${i + 1} | \`${truncName(f.name)}\` | **${f.call_indirect_count}** | ${f.call_indirect_per_k_insns} | ${f.insn_count.toLocaleString()} | ${fmtBytes(f.code_bytes)} |`,
    );
  });
  lines.push("");

  if (analysis.rankings.byCallIndirectDensity.length > 0) {
    lines.push("### Highest `call_indirect` Density (>=3 `call_indirect`, >=20 insns)");
    lines.push("");
    lines.push("| Rank | Function | Density (/1k insns) | `call_indirect` | Insns |");
    lines.push("|---:|---|---:|---:|---:|");
    analysis.rankings.byCallIndirectDensity.slice(0, 10).forEach((f, i) => {
      lines.push(
        `| ${i + 1} | \`${truncName(f.name)}\` | **${f.call_indirect_per_k_insns}** | ${f.call_indirect_count} | ${f.insn_count.toLocaleString()} |`,
      );
    });
    lines.push("");
  }

  // 6. Cold-AOT Cranelift Risk Functions (>32 KiB)
  lines.push("## 6. Cold-AOT Cranelift Risk Functions (>32 KiB)");
  lines.push("");
  if (analysis.rankings.coldAotRisk32k.length === 0) {
    lines.push("_No functions exceed 32 KiB._");
  } else {
    lines.push("| Function | Code Bytes | Insns | Locals | `br_table` | `call_indirect` |");
    lines.push("|---|---:|---:|---:|---:|---:|");
    for (const f of analysis.rankings.coldAotRisk32k) {
      lines.push(
        `| \`${truncName(f.name, 64)}\` | **${f.code_bytes.toLocaleString()}** (${fmtBytes(f.code_bytes)}) | ${f.insn_count.toLocaleString()} | ${f.locals_count} | ${f.br_table_count} | ${f.call_indirect_count} |`,
      );
    }
  }
  lines.push("");

  if (analysis.twiggyTop) {
    lines.push("## 7. Optional `twiggy top` Snapshot");
    lines.push("");
    lines.push("```text");
    lines.push(analysis.twiggyTop);
    lines.push("```");
    lines.push("");
  }

  return lines.join("\n");
}

export function renderJitReport(analysis) {
  const s = analysis.summary;
  const lines = [];
  lines.push(`# Live \`kwemu\` JIT Wasm Codegen Observatory`);
  lines.push("");
  lines.push(`- **Dump Directory**: \`${analysis.dir}\``);
  lines.push(
    `- **Captured Modules**: **${s.totalBlocks}** unique blocks/regions (**${s.regionBlocks}** multi-block regions, **${s.roSealedBlocks}** RO-sealed), total **${fmtBytes(s.totalWasmBytes)}** (median ${s.medianWasmBytes} B, max ${fmtBytes(s.maxWasmBytes)})`,
  );
  lines.push(
    `- **Aggregate Instruction Profile**: **${s.totalInsns.toLocaleString()}** insns | Loads: **${s.totalLoads.toLocaleString()}** | Stores: **${s.totalStores.toLocaleString()}** | \`kw_regs\` accesses: **${s.totalKwRegsAccesses.toLocaleString()}** | \`irqp\` polls: **${s.totalIrqpPolls.toLocaleString()}**`,
  );
  lines.push(
    `- **Aggregate Smell Totals**: \`i32.wrap_i64\`=**${s.totalWraps.toLocaleString()}**, \`i64.extend_*\`=**${s.totalExtends.toLocaleString()}**, \`select\`=**${s.totalSelects.toLocaleString()}**, \`br_table\`=**${s.totalBrTables}**, \`return_call_indirect\`=**${s.totalReturnCallIndirect}**, \`call_indirect\`=**${s.totalCallIndirect}** | max locals=**${s.maxLocals}** | p95 compile=**${s.p95CompileUs} µs**`,
  );
  lines.push(
    `- **Cranelift Native Disasm**: ${analysis.tools.wasmtime.available ? `\`wasmtime\` ${analysis.tools.wasmtime.version} active` : "`wasmtime` CLI not installed — showing rich `.wat` structural analysis via `wasm-tools`"}`,
  );
  lines.push("");

  if (analysis.blocks.length === 0) {
    lines.push("_No `.wasm` modules found in dump directory._");
    return lines.join("\n");
  }

  lines.push("## Ranked JIT Blocks by Codegen Smell Score (Top 25)");
  lines.push("");
  lines.push(
    "| Rank | File / PC | Score | Bytes | WAT | Locals | Lds/Sts | `kw_regs` | `irqp` | wrap/ext | `sel` | `br_t` | `rc_ind`/`c_ind` | Compile µs | Region/RO | Smells |",
  );
  lines.push(
    "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|",
  );
  analysis.blocks.slice(0, 25).forEach((b, i) => {
    const flags = `${b.is_region ? `R(${b.member_count})` : "B"}${b.is_ro_sealed ? "+RO" : ""}`;
    const localsCell =
      b.func_count > 1 ? `${b.max_func_locals} (tot ${b.locals_count})` : `${b.locals_count}`;
    lines.push(
      `| ${i + 1} | \`${b.pc}\` (s${b.slot}) | **${b.smell_score}** | ${b.wasm_bytes} | ${b.wat_lines} | ${localsCell} | ${b.memory_loads}/${b.memory_stores} | ${b.kw_regs_accesses} | ${b.irqp_polls} | ${b.i32_wrap_count}/${b.i64_extend_count} | ${b.select_count} | ${b.br_table_count} | ${b.return_call_indirect_count}/${b.call_indirect_count} | ${b.compile_us} | ${flags} | ${b.smells.join(", ") || "-"} |`,
    );
  });
  lines.push("");

  lines.push(`## Top-${analysis.topExcerpts.length} Ugliest Hot JIT \`.wat\` Annotated Excerpts`);
  lines.push("");
  for (const ex of analysis.topExcerpts) {
    lines.push(
      `### #${ex.rank}: \`${ex.file}\` (PC \`${ex.pc}\`, Smell Score **${ex.smell_score}**)`,
    );
    lines.push("");
    lines.push(
      `- **Metrics**: ${ex.wasm_bytes} B Wasm | ${ex.wat_lines} WAT lines (${ex.insn_count} insns, ${ex.func_count} funcs) | **${ex.max_func_locals}** max locals/func (${ex.locals_count} total) | loads=${ex.memory_loads}, stores=${ex.memory_stores} | \`kw_regs\`=${ex.kw_regs_accesses}, \`cpu\`=${ex.cpu_accesses}, \`irqp\`=${ex.irqp_polls} | \`i32.wrap_i64\`=${ex.i32_wrap_count}, \`i64.extend_*\`=${ex.i64_extend_count} | \`select\`=${ex.select_count}, \`br_table\`=${ex.br_table_count}, \`return_call_indirect\`=${ex.return_call_indirect_count}, \`call_indirect\`=${ex.call_indirect_count} | compile=${ex.compile_us} µs`,
    );
    lines.push(
      `- **Flags**: ${ex.is_region ? `region (${ex.member_count} members)` : "single block"}, ${ex.is_ro_sealed ? "RO-sealed" : "mutable/unsealed"} | **Smells**: ${ex.smells.join(", ") || "none"}`,
    );
    if (ex.craneliftNote) {
      lines.push(`- **Cranelift**: ${ex.craneliftNote}`);
    }
    lines.push("");
    lines.push("```wat");
    lines.push(ex.excerpt);
    lines.push("```");
    lines.push("");
  }

  return lines.join("\n");
}

// =============================================================================
// CLI Entrypoint
// =============================================================================

function parseCliArgs(argv) {
  const args = {
    kernel: null,
    jitDir: null,
    out: null,
    jsonOut: null,
    top: null,
    help: false,
  };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === "--kernel") args.kernel = argv[++i];
    else if (a === "--jit-dir") args.jitDir = argv[++i];
    else if (a === "--out") args.out = argv[++i];
    else if (a === "--json-out") args.jsonOut = argv[++i];
    else if (a === "--top") args.top = Number(argv[++i]);
    else if (a === "-h" || a === "--help") args.help = true;
    else throw new Error(`Unknown argument: ${a}`);
  }
  return args;
}

function usage() {
  return [
    "Usage: node scripts/wasm-codegen-observatory.mjs [OPTIONS]",
    "",
    "Options:",
    "  --kernel <path>     Analyze a static kernel Wasm binary (e.g. unkernel.wasm)",
    "  --jit-dir <dir>     Analyze dumped hot JIT .wasm blocks (from NANOCELL_OS_DUMP_HOT_WASM)",
    "  --out <path>        Write Markdown report to file (default: stdout)",
    "  --json-out <path>   Write structured JSON metrics to file",
    "  --top <N>           Number of ranked entries/excerpts (default: 20 kernel / 10 JIT)",
    "  -h, --help          Show this help",
  ].join("\n");
}

async function main() {
  const cli = parseCliArgs(process.argv.slice(2));
  if (cli.help || (!cli.kernel && !cli.jitDir)) {
    console.log(usage());
    process.exit(cli.help ? 0 : 1);
  }

  const tools = detectTools();
  const sections = [];
  const jsonPayload = {};

  if (cli.kernel) {
    const kRes = await analyzeKernelWasm(cli.kernel, {
      tools,
      top: cli.top || 20,
    });
    sections.push(renderKernelReport(kRes));
    jsonPayload.kernel = kRes;
  }

  if (cli.jitDir) {
    const jRes = await analyzeJitDir(cli.jitDir, {
      tools,
      top: cli.top || 10,
    });
    sections.push(renderJitReport(jRes));
    jsonPayload.jit = jRes;
  }

  const report = sections.join("\n---\n\n");
  if (cli.out) {
    fs.mkdirSync(path.dirname(path.resolve(cli.out)), { recursive: true });
    fs.writeFileSync(cli.out, report, "utf8");
    console.error(`Wrote codegen observatory report to ${cli.out}`);
  } else {
    process.stdout.write(report + "\n");
  }

  if (cli.jsonOut) {
    fs.mkdirSync(path.dirname(path.resolve(cli.jsonOut)), { recursive: true });
    fs.writeFileSync(cli.jsonOut, JSON.stringify(jsonPayload, null, 2), "utf8");
    console.error(`Wrote JSON metrics to ${cli.jsonOut}`);
  }
}

if (process.argv[1] && import.meta.url === pathToFileURL(path.resolve(process.argv[1])).href) {
  main().catch((err) => {
    console.error(`[wasm-codegen-observatory] Error: ${err.message}`);
    process.exit(1);
  });
}
