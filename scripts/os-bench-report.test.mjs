// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Nanocell Labs

import assert from "node:assert/strict";
import test from "node:test";

import {
  STICKY_MARKER,
  computeDelta,
  computePctOfNative,
  generateReport,
} from "./os-bench-report.mjs";

test("generateReport renders 3 CPU compute rows and handles legacy baseline missing cpu_compute", () => {
  // Older baseline JSON without `cpu_compute`
  const legacyBase = {
    host_os: "linux",
    host_arch: "x86_64",
    host_cpus: 4,
    wasmtime_version: "52.0.1",
    guest_syscalls: {
      getpid_50k: { guest_elapsed_ms: { median_ms: 4.0 } },
    },
  };

  // New PR head JSON with `cpu_compute`
  const head = {
    host_os: "linux",
    host_arch: "x86_64",
    host_cpus: 4,
    wasmtime_version: "52.0.1",
    guest_syscalls: {
      getpid_50k: { guest_elapsed_ms: { median_ms: 3.0 } },
    },
    cpu_compute: {
      cpu_sha256_4m: { guest_elapsed_ms: { median_ms: 40.0 }, checksum_hex: "a0261adde64e2d16" },
      cpu_json_parse: { guest_elapsed_ms: { median_ms: 20.0 }, checksum_hex: "087cccbc383503b3" },
      cpu_fp64_dgemm: { guest_elapsed_ms: { median_ms: 60.0 }, checksum_hex: "c1bdce7f8c872325" },
    },
  };

  const native = {
    host_os: "linux",
    host_arch: "x86_64",
    host_cpus: 4,
    cpu_model: "Test CPU",
    getpid_50k_ms: 1.5,
    cpu_sha256_4m_ms: 10.0,
    cpu_json_parse_ms: 5.0,
    cpu_fp64_dgemm_ms: 3.0,
  };

  const md = generateReport({
    base: legacyBase,
    head,
    native,
    baseRef: "main",
    baseSha: "1111111aaaa",
    headSha: "2222222bbbb",
    rounds: 3,
  });

  assert.ok(md.startsWith(STICKY_MARKER));
  assert.match(md, /\| CPU `SHA-256` 4 MiB \(guest median\) \| — \| 40\.00 ms \| 10\.00 ms \(25\.0%\) \|/);
  assert.match(md, /\| CPU `JSON parse` 4×256 KiB \(guest median\) \| — \| 20\.00 ms \| 5\.00 ms \(25\.0%\) \|/);
  assert.match(md, /\| CPU `FP64 DGEMM` 128×128 \(guest median\) \| — \| 60\.00 ms \| 3\.00 ms \(5\.00%\) \|/);
});

test("generateReport computes delta badges when both base and head contain cpu_compute", () => {
  const base = {
    cpu_compute: {
      cpu_sha256_4m: { guest_elapsed_ms: { median_ms: 50.0 } },
      cpu_json_parse: { guest_elapsed_ms: { median_ms: 20.0 } },
      cpu_fp64_dgemm: { guest_elapsed_ms: { median_ms: 50.0 } },
    },
  };
  const head = {
    cpu_compute: {
      cpu_sha256_4m: { guest_elapsed_ms: { median_ms: 40.0 } }, // -20% -> faster ✅
      cpu_json_parse: { guest_elapsed_ms: { median_ms: 25.0 } }, // +25% -> slower ⚠️
      cpu_fp64_dgemm: { guest_elapsed_ms: { median_ms: 51.0 } }, // +2% -> neutral
    },
  };
  const md = generateReport({ base, head, native: null });
  assert.match(md, /40\.00 ms \(-20\.0%\) ✅/);
  assert.match(md, /25\.00 ms \(\+25\.0%\) ⚠️/);
  assert.match(md, /51\.00 ms \(\+2\.0%\)/);
});

test("application timings distinguish first runs and warm medians", () => {
  const head = { apps: { regex: { first: 120, warm: 60 } } };
  const base = { apps: { regex: { first: 150, warm: 100 } } };
  const native = { apps: { regex: { first: 20, warm: 10 } } };
  const md = generateReport({ base, head, native });
  assert.match(md, /regex.*first.*120\.0 ms \(-20\.0%\).*20\.00 ms/);
  assert.match(md, /regex.*warm.*60\.00 ms \(-40\.0%\).*10\.00 ms/);
});

test("computeDelta and computePctOfNative handle edge cases cleanly", () => {
  assert.equal(computeDelta(null, 10, false).deltaPct, null);
  assert.equal(computePctOfNative(40, 10, false), 25);
  assert.equal(computePctOfNative(100, 400, true), 25);
  assert.equal(computePctOfNative(0, 10, false), null);
});
