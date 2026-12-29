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

test("computeDelta and computePctOfNative handle edge cases cleanly", () => {
  assert.equal(computeDelta(null, 10, false).deltaPct, null);
  assert.equal(computePctOfNative(40, 10, false), 25);
  assert.equal(computePctOfNative(100, 400, true), 25);
  assert.equal(computePctOfNative(0, 10, false), null);
});

test("generateReport renders Heavy Debian E2E python3/sqlite3/git rows and handles sqlite3(py)", () => {
  const base = {
    sqlite_cow_disk: { debian_boot_ms: 1200.0 },
    real_world_workloads: {
      debian_dev_tools: [
        { tool: "python3", status: "ok", wall_ms: 1000.0 },
        { tool: "sqlite3(py)", status: "ok", wall_ms: 500.0 },
        { tool: "git", status: "ok", wall_ms: 800.0 },
      ],
    },
  };
  const head = {
    sqlite_cow_disk: { debian_boot_ms: 1000.0 },
    real_world_workloads: {
      debian_dev_tools: [
        { tool: "python3", status: "ok", wall_ms: 800.0 },
        { tool: "sqlite3", status: "ok", wall_ms: 400.0 },
        { tool: "git", status: "ok", wall_ms: 780.0 },
      ],
    },
  };
  const native = {
    debian_python3_ms: 40.0,
    debian_sqlite3_ms: 20.0,
    debian_git_ms: 100.0,
  };
  const md = generateReport({ base, head, native });
  assert.match(md, /6\. Heavy Debian E2E Workloads/);
  assert.match(md, /Debian `python3` \(2k JSON \+ SHA-256\) \| 1000\.0 ms \| 800\.0 ms \(-20\.0%\) ✅ \| 40\.00 ms \(5\.00%\)/);
  assert.match(md, /Debian `sqlite3` \(2k insert \+ index \+ query\) \| 500\.0 ms \| 400\.0 ms \(-20\.0%\) ✅ \| 20\.00 ms \(5\.00%\)/);
  assert.match(md, /Debian `git` \(100-file repo \+ diff \+ commit\) \| 800\.0 ms \| 780\.0 ms \(-2\.5%\) \| 100\.0 ms \(12\.8%\)/);
});
