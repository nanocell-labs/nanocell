#!/usr/bin/env node
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Nanocell Labs
//
// Faithful, non-blocking 3-column E2E benchmark reporter & native reference runner
// for `nanocell-os` (`os_e2e_bench`).
//
// Modes:
//   1. Native reference runner (runs on the exact same CI runner as `os_e2e_bench`):
//        node scripts/os-bench-report.mjs --run-native /tmp/bench/native.json [--rounds 3]
//   2. 3-column Markdown report generator (`Baseline (main) | PR (Delta) | Native (% of Native)`):
//        node scripts/os-bench-report.mjs \
//          --base /tmp/bench/base.json \
//          --head /tmp/bench/head.json \
//          --native /tmp/bench/native.json \
//          --out /tmp/bench/report.md \
//          [--base-ref main] [--base-sha <sha>] [--head-sha <sha>] [--rounds 3]

import { execFileSync } from "node:child_process";
import fs from "node:fs";
import http from "node:http";
import net from "node:net";
import os from "node:os";
import path from "node:path";
import { performance } from "node:perf_hooks";
import { fileURLToPath } from "node:url";

export const STICKY_MARKER = "<!-- nanocell-os-e2e-bench -->";

// Thresholds for informational status icons (never blocks or fails CI).
export const FASTER_THRESHOLD_PCT = 10.0; // >10% faster -> ✅
export const SLOWER_THRESHOLD_PCT = 15.0; // >15% slower -> ⚠️

// =============================================================================
// Metric Definitions
// =============================================================================

function findSampleRss(report, needle) {
  const samples = report?.memory_footprint?.samples;
  if (!Array.isArray(samples)) return null;
  const hit = samples.find((s) => typeof s?.label === "string" && s.label.includes(needle));
  return isFinitePositiveOrZero(hit?.resident_mib) ? hit.resident_mib : null;
}

function findDebianToolMs(report, tools) {
  const list = report?.real_world_workloads?.debian_dev_tools;
  if (!Array.isArray(list)) return null;
  const hit = list.find(
    (item) =>
      item &&
      item.status === "ok" &&
      tools.includes(item.tool) &&
      isFinitePositiveOrZero(item.wall_ms),
  );
  return hit ? hit.wall_ms : null;
}

function isFiniteNumber(v) {
  return typeof v === "number" && Number.isFinite(v);
}

function isFinitePositiveOrZero(v) {
  return isFiniteNumber(v) && v >= 0;
}

export const METRIC_SECTIONS = [
  {
    title: "1. Boot & CoW Snapshot Lifecycle",
    metrics: [
      {
        id: "aot_warmup_ms",
        label: "AOT `.cwasm` warmup",
        unit: "ms",
        higherIsBetter: false,
        get: (r) => r?.boot_snapshot?.aot_warmup_ms,
        getNative: () => null,
      },
      {
        id: "cold_boot_to_true_ms",
        label: "Cold boot -> `/bin/true`",
        unit: "ms",
        higherIsBetter: false,
        get: (r) => r?.boot_snapshot?.cold_boot_to_true_ms,
        getNative: () => null,
      },
      {
        id: "warm_cow_restore_ms",
        label: "Warm CoW snapshot restore (median)",
        unit: "ms",
        higherIsBetter: false,
        get: (r) => r?.boot_snapshot?.warm_cow_restore_ms?.median_ms,
        getNative: () => null,
      },
      {
        id: "multi_vm_4x_wall_ms",
        label: "4× concurrent CoW VMs wall",
        unit: "ms",
        higherIsBetter: false,
        get: (r) => r?.boot_snapshot?.multi_vm_4x_wall_ms,
        getNative: () => null,
      },
    ],
  },
  {
    title: "2. Command & `kwtty` Round-Trip",
    metrics: [
      {
        id: "argv_true_ms",
        label: "`Argv /bin/true` (median)",
        unit: "ms",
        higherIsBetter: false,
        get: (r) => r?.command_kwtty?.argv_true_ms?.median_ms,
        getNative: (n) => n?.argv_true_ms,
      },
      {
        id: "shell_echo_hi_ms",
        label: "`Shell echo hi` (median)",
        unit: "ms",
        higherIsBetter: false,
        get: (r) => r?.command_kwtty?.shell_echo_hi_ms?.median_ms,
        getNative: (n) => n?.shell_echo_hi_ms,
      },
      {
        id: "burst_20x_total_ms",
        label: "`20× echo` burst total (median)",
        unit: "ms",
        higherIsBetter: false,
        get: (r) => r?.command_kwtty?.burst_20x_total_ms?.median_ms,
        getNative: (n) => n?.burst_20x_total_ms,
      },
      {
        id: "stdin_256k_mib_per_s",
        label: "256 KiB stdin pipe throughput",
        unit: "MiB/s",
        higherIsBetter: true,
        get: (r) => r?.command_kwtty?.stdin_256k_mib_per_s,
        getNative: () => null,
      },
    ],
  },
  {
    title: "3. Guest Syscalls & Compute",
    metrics: [
      {
        id: "getpid_50k_ms",
        label: "`getpid` ×50k (guest median)",
        unit: "ms",
        higherIsBetter: false,
        get: (r) => r?.guest_syscalls?.getpid_50k?.guest_elapsed_ms?.median_ms,
        getNative: (n) => n?.getpid_50k_ms,
      },
      {
        id: "clock_gettime_50k_ms",
        label: "`clock_gettime` ×50k (guest median)",
        unit: "ms",
        higherIsBetter: false,
        get: (r) => r?.guest_syscalls?.clock_gettime_50k?.guest_elapsed_ms?.median_ms,
        getNative: (n) => n?.clock_gettime_50k_ms,
      },
      {
        id: "pipe_pingpong_10k_ms",
        label: "`pipe2` 1B ping-pong ×10k (guest median)",
        unit: "ms",
        higherIsBetter: false,
        get: (r) => r?.guest_syscalls?.pipe_pingpong_10k?.guest_elapsed_ms?.median_ms,
        getNative: (n) => n?.pipe_pingpong_10k_ms,
      },
      {
        id: "mmap_4m_fault_8x_ms",
        label: "`mmap` 4 MiB ×8 page-fault (guest median)",
        unit: "ms",
        higherIsBetter: false,
        get: (r) => r?.guest_syscalls?.mmap_4m_fault_8x?.guest_elapsed_ms?.median_ms,
        getNative: (n) => n?.mmap_4m_fault_8x_ms,
      },
      {
        id: "fork_exec_50x_true_ms",
        label: "`fork+exec /bin/true` ×50 (median)",
        unit: "ms",
        higherIsBetter: false,
        get: (r) => r?.guest_syscalls?.fork_exec_50x_true?.wall_ms?.median_ms,
        getNative: (n) => n?.fork_exec_50x_true_ms,
      },
      {
        id: "awk_200k_cold_ms",
        label: "`awk` 200k loop (cold JIT)",
        unit: "ms",
        higherIsBetter: false,
        get: (r) => r?.guest_syscalls?.awk_200k_cold_ms,
        getNative: (n) => n?.awk_200k_ms,
      },
      {
        id: "awk_200k_warm_ms",
        label: "`awk` 200k loop (warm JIT)",
        unit: "ms",
        higherIsBetter: false,
        get: (r) => r?.guest_syscalls?.awk_200k_warm_ms,
        getNative: (n) => n?.awk_200k_ms,
      },
      {
        id: "cpu_sha256_4m_ms",
        label: "CPU `SHA-256` 4 MiB (guest median)",
        unit: "ms",
        higherIsBetter: false,
        get: (r) => r?.cpu_compute?.cpu_sha256_4m?.guest_elapsed_ms?.median_ms,
        getNative: (n) => n?.cpu_sha256_4m_ms,
      },
      {
        id: "cpu_json_parse_ms",
        label: "CPU `JSON parse` 4×256 KiB (guest median)",
        unit: "ms",
        higherIsBetter: false,
        get: (r) => r?.cpu_compute?.cpu_json_parse?.guest_elapsed_ms?.median_ms,
        getNative: (n) => n?.cpu_json_parse_ms,
      },
      {
        id: "cpu_fp64_dgemm_ms",
        label: "CPU `FP64 DGEMM` 128×128 (guest median)",
        unit: "ms",
        higherIsBetter: false,
        get: (r) => r?.cpu_compute?.cpu_fp64_dgemm?.guest_elapsed_ms?.median_ms,
        getNative: (n) => n?.cpu_fp64_dgemm_ms,
      },
    ],
  },
  {
    title: "4. Guest 9P2000.L, Reflink & Network Workloads",
    metrics: [
      {
        id: "find_500_cold_ms",
        label: "`find 500` files (cold)",
        unit: "ms",
        higherIsBetter: false,
        get: (r) => r?.guest_9p?.find_500_cold?.wall_ms,
        getNative: (n) => n?.find_500_ms,
      },
      {
        id: "find_500_warm_ms",
        label: "`find 500` files (warm)",
        unit: "ms",
        higherIsBetter: false,
        get: (r) => r?.guest_9p?.find_500_warm?.wall_ms,
        getNative: (n) => n?.find_500_ms,
      },
      {
        id: "enoent_500_cold_ms",
        label: "`ENOENT 500` stat storm (cold)",
        unit: "ms",
        higherIsBetter: false,
        get: (r) => r?.guest_9p?.enoent_500_cold?.wall_ms,
        getNative: (n) => n?.enoent_500_ms,
      },
      {
        id: "enoent_500_warm_ms",
        label: "`ENOENT 500` stat storm (warm)",
        unit: "ms",
        higherIsBetter: false,
        get: (r) => r?.guest_9p?.enoent_500_warm?.wall_ms,
        getNative: (n) => n?.enoent_500_ms,
      },
      {
        id: "small_write_200_ms",
        label: "`small_write_200` files",
        unit: "ms",
        higherIsBetter: false,
        get: (r) => r?.guest_9p?.small_write_200?.wall_ms,
        getNative: (n) => n?.small_write_200_ms,
      },
      {
        id: "small_read_200_ms",
        label: "`small_read_200` files",
        unit: "ms",
        higherIsBetter: false,
        get: (r) => r?.guest_9p?.small_read_200?.wall_ms,
        getNative: (n) => n?.small_read_200_ms,
      },
      {
        id: "copy_file_range_16m_ms",
        label: "`copy_file_range 16 MiB` (wall median)",
        unit: "ms",
        higherIsBetter: false,
        get: (r) => r?.real_world_workloads?.copy_file_range_16m?.cfr_wall_ms?.median_ms,
        getNative: (n) => n?.copy_file_range_16m_ms,
      },
      {
        id: "tar_workspace_500_ms",
        label: "`tar 500` create+extract roundtrip",
        unit: "ms",
        higherIsBetter: false,
        get: (r) => r?.real_world_workloads?.tar_workspace_500?.tar_roundtrip_ms,
        getNative: (n) => n?.tar_workspace_500_ms,
      },
      {
        id: "http_rx_16m_mib_s",
        label: "HTTP 16 MiB RX (SLiRP localhost)",
        unit: "MiB/s",
        higherIsBetter: true,
        get: (r) => r?.real_world_workloads?.http_rx_16m?.throughput_mib_s,
        getNative: (n) => n?.http_rx_16m_mib_s,
      },
      {
        id: "http_tx_16m_mib_s",
        label: "HTTP 16 MiB TX (SLiRP localhost)",
        unit: "MiB/s",
        higherIsBetter: true,
        get: (r) => r?.real_world_workloads?.http_tx_16m?.throughput_mib_s,
        getNative: (n) => n?.http_tx_16m_mib_s,
      },
    ],
  },
  {
    title: "5. Host Memory Footprint",
    metrics: [
      {
        id: "post_aot_rss_mib",
        label: "Post-AOT `.cwasm` RSS",
        unit: "MiB",
        higherIsBetter: false,
        get: (r) => findSampleRss(r, "Post AOT"),
        getNative: () => null,
      },
      {
        id: "single_vm_rss_delta_mib",
        label: "Single-VM idle RSS delta",
        unit: "MiB",
        higherIsBetter: false,
        get: (r) => r?.memory_footprint?.single_vm_rss_delta_mib,
        getNative: () => null,
      },
      {
        id: "per_extra_cow_vm_rss_mib",
        label: "Per extra CoW VM RSS (4× parallel)",
        unit: "MiB",
        higherIsBetter: false,
        get: (r) => r?.memory_footprint?.per_extra_cow_vm_rss_mib,
        getNative: () => null,
      },
      {
        id: "peak_rss_mib",
        label: "Process Peak RSS (`ru_maxrss`)",
        unit: "MiB",
        higherIsBetter: false,
        get: (r) => r?.memory_footprint?.peak_rss_mib,
        getNative: () => null,
      },
    ],
  },
  {
    title: "6. Heavy Debian E2E Workloads (`python3`, `sqlite3`, `git` & CoW Disk)",
    metrics: [
      {
        id: "debian_boot_ms",
        label: "Debian cold boot (`SqliteCowDisk`)",
        unit: "ms",
        higherIsBetter: false,
        get: (r) => r?.sqlite_cow_disk?.debian_boot_ms,
        getNative: () => null,
      },
      {
        id: "debian_python3_ms",
        label: "Debian `python3` (2k JSON + SHA-256)",
        unit: "ms",
        higherIsBetter: false,
        get: (r) => findDebianToolMs(r, ["python3"]),
        getNative: (n) => n?.debian_python3_ms,
      },
      {
        id: "debian_sqlite3_ms",
        label: "Debian `sqlite3` (2k insert + index + query)",
        unit: "ms",
        higherIsBetter: false,
        get: (r) => findDebianToolMs(r, ["sqlite3", "sqlite3(py)"]),
        getNative: (n) => n?.debian_sqlite3_ms,
      },
      {
        id: "debian_git_ms",
        label: "Debian `git` (100-file repo + diff + commit)",
        unit: "ms",
        higherIsBetter: false,
        get: (r) => findDebianToolMs(r, ["git"]),
        getNative: (n) => n?.debian_git_ms,
      },
    ],
  },
];

// =============================================================================
// Formatting & Comparison Math
// =============================================================================

export function formatValue(val, unit) {
  if (!isFiniteNumber(val)) return "—";
  let digits = 2;
  if (unit === "ms") {
    digits = Math.abs(val) >= 100 ? 1 : 2;
  } else if (unit === "MiB/s") {
    digits = Math.abs(val) >= 100 ? 1 : 2;
  } else if (unit === "MiB") {
    digits = 1;
  }
  return `${val.toFixed(digits)} ${unit}`;
}

/**
 * Compute percentage delta of `headVal` vs `baseVal` and classify into `faster`, `slower`, or `neutral`.
 * - Lower-is-better: improvement = (base - head) / base * 100; rawDelta = (head - base) / base * 100.
 *   `>10% faster` => rawDelta < -10.0; `>15% slower` => rawDelta > +15.0.
 * - Higher-is-better: improvement = (head - base) / base * 100; rawDelta = (head - base) / base * 100.
 *   `>10% faster` => rawDelta > +10.0; `>15% slower` => rawDelta < -15.0.
 */
export function computeDelta(baseVal, headVal, higherIsBetter) {
  if (!isFiniteNumber(baseVal) || !isFiniteNumber(headVal) || baseVal <= 0) {
    return { deltaPct: null, status: "neutral", badge: "" };
  }
  const deltaPct = ((headVal - baseVal) / baseVal) * 100;
  const improvementPct = higherIsBetter ? deltaPct : -deltaPct;
  let status = "neutral";
  let badge = "";
  if (improvementPct > FASTER_THRESHOLD_PCT) {
    status = "faster";
    badge = " ✅";
  } else if (improvementPct < -SLOWER_THRESHOLD_PCT) {
    status = "slower";
    badge = " ⚠️";
  }
  return { deltaPct, status, badge };
}

/**
 * Compute PR speed as a percentage of Native speed on the exact same CPU.
 * - Lower-is-better (latency): `native / head * 100` (e.g. native 10 ms, PR 20 ms => 50.0% of native).
 * - Higher-is-better (throughput): `head / native * 100` (e.g. native 1000 MiB/s, PR 250 MiB/s => 25.0%).
 */
export function computePctOfNative(headVal, nativeVal, higherIsBetter) {
  if (!isFiniteNumber(headVal) || !isFiniteNumber(nativeVal) || headVal <= 0 || nativeVal <= 0) {
    return null;
  }
  const pct = higherIsBetter ? (headVal / nativeVal) * 100 : (nativeVal / headVal) * 100;
  return Number.isFinite(pct) ? pct : null;
}

export function formatPctOfNative(pct) {
  if (!isFiniteNumber(pct)) return null;
  if (pct >= 100) return `${pct.toFixed(0)}%`;
  if (pct >= 10) return `${pct.toFixed(1)}%`;
  return `${pct.toFixed(2)}%`;
}

export function formatDeltaString(deltaPct) {
  if (!isFiniteNumber(deltaPct)) return null;
  const sign = deltaPct > 0 ? "+" : "";
  return `${sign}${deltaPct.toFixed(1)}%`;
}

export function generateReport({
  base = null,
  head = null,
  native = null,
  baseRef = "main",
  baseSha = "",
  headSha = "",
  rounds = 3,
} = {}) {
  let fasterCount = 0;
  let slowerCount = 0;
  let comparedCount = 0;

  const sectionBlocks = [];

  for (const section of METRIC_SECTIONS) {
    const rows = [];
    for (const m of section.metrics) {
      const baseVal = base ? m.get(base) : null;
      const headVal = head ? m.get(head) : null;
      const nativeVal = native ? m.getNative(native) : null;

      const baseCell = isFiniteNumber(baseVal) ? formatValue(baseVal, m.unit) : "—";

      let prCell = "—";
      if (isFiniteNumber(headVal)) {
        const valStr = formatValue(headVal, m.unit);
        const { deltaPct, status, badge } = computeDelta(baseVal, headVal, m.higherIsBetter);
        if (deltaPct !== null) {
          comparedCount += 1;
          if (status === "faster") fasterCount += 1;
          if (status === "slower") slowerCount += 1;
          prCell = `${valStr} (${formatDeltaString(deltaPct)})${badge}`;
        } else {
          prCell = valStr;
        }
      }

      let nativeCell = "—";
      if (isFiniteNumber(nativeVal)) {
        const natStr = formatValue(nativeVal, m.unit);
        const pct = computePctOfNative(headVal, nativeVal, m.higherIsBetter);
        const pctStr = formatPctOfNative(pct);
        nativeCell = pctStr ? `${natStr} (${pctStr})` : natStr;
      }

      rows.push(`| ${m.label} | ${baseCell} | ${prCell} | ${nativeCell} |`);
    }

    sectionBlocks.push(
      [
        `### ${section.title}`,
        "",
        `| Benchmark | Baseline (\`${baseRef}\`) | PR (Delta) | Native (% of Native) |`,
        "| --- | ---: | ---: | ---: |",
        ...rows,
      ].join("\n"),
    );
  }

  const hostOs = head?.host_os ?? base?.host_os ?? native?.host_os ?? process.platform;
  const hostArch = head?.host_arch ?? base?.host_arch ?? native?.host_arch ?? process.arch;
  const hostCpus = head?.host_cpus ?? base?.host_cpus ?? native?.host_cpus ?? os.cpus().length;
  const cpuModel = native?.cpu_model ?? os.cpus()?.[0]?.model ?? "unknown";
  const wasmtimeVer = head?.wasmtime_version ?? base?.wasmtime_version ?? "52.0.1";

  const shortSha = (sha) => (typeof sha === "string" && sha.length >= 7 ? sha.slice(0, 7) : sha || "n/a");
  const statusLine =
    comparedCount > 0
      ? `**Summary**: ${comparedCount} metrics compared — **${fasterCount} ✅ faster** (>10%), **${slowerCount} ⚠️ slower** (>15%).`
      : "**Summary**: Baseline comparison unavailable (showing PR and Native reference measurements).";

  const lines = [
    STICKY_MARKER,
    "## `nanocell-os` E2E Benchmark Report",
    "",
    `> Informational only — this workflow **never** blocks or fails PRs. Same-runner A/B comparison with isolated AOT/snapshot caches (\`--skip-debian --rounds ${rounds}\`).`,
    "",
    `- **Runner**: \`${hostOs}/${hostArch}\` (${hostCpus} vCPU, ${cpuModel}) · Wasmtime \`${wasmtimeVer}\``,
    `- **Baseline**: \`${baseRef}\` (\`${shortSha(baseSha)}\`) vs **PR Head**: \`${shortSha(headSha)}\``,
    `- ${statusLine}`,
    `- **Legend**: \`✅\` >10% faster vs baseline · \`⚠️\` >15% slower vs baseline · \`% of Native\` = PR speed relative to native Linux on this exact runner`,
    "",
    ...sectionBlocks.flatMap((block) => [block, ""]),
  ];

  return lines.join("\n").trimEnd() + "\n";
}

// =============================================================================
// Native Reference Benchmark Runner (Exact Same Runner as `os_e2e_bench`)
// =============================================================================

function median(values) {
  const nums = values.filter(isFiniteNumber).sort((a, b) => a - b);
  if (nums.length === 0) return null;
  const mid = Math.floor(nums.length / 2);
  return nums.length % 2 === 1 ? nums[mid] : (nums[mid - 1] + nums[mid]) / 2;
}

function round3(v) {
  return isFiniteNumber(v) ? Math.round(v * 1000) / 1000 : null;
}

function round2(v) {
  return isFiniteNumber(v) ? Math.round(v * 100) / 100 : null;
}

function timeShellMedianMs(cmd, rounds, warmup = 1) {
  for (let i = 0; i < warmup; i++) {
    execFileSync("/bin/sh", ["-c", cmd], { stdio: "ignore" });
  }
  const samples = [];
  for (let i = 0; i < rounds; i++) {
    const t0 = performance.now();
    execFileSync("/bin/sh", ["-c", cmd], { stdio: "ignore" });
    samples.push(performance.now() - t0);
  }
  return round3(median(samples));
}

function timeExecMedianMs(bin, args, rounds, warmup = 2) {
  for (let i = 0; i < warmup; i++) {
    execFileSync(bin, args, { stdio: "ignore" });
  }
  const samples = [];
  for (let i = 0; i < rounds; i++) {
    const t0 = performance.now();
    execFileSync(bin, args, { stdio: "ignore" });
    samples.push(performance.now() - t0);
  }
  return round3(median(samples));
}

const NATIVE_SYSCALL_C = String.raw`
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

static uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static double bench_getpid(uint64_t iters) {
    uint64_t t0 = now_ns();
    volatile long sink = 0;
    for (uint64_t i = 0; i < iters; i++) {
#if defined(__linux__) && defined(SYS_getpid)
        sink += syscall(SYS_getpid);
#else
        sink += (long)getpid();
#endif
    }
    (void)sink;
    return (double)(now_ns() - t0) / 1e6;
}

static double bench_clock_gettime(uint64_t iters) {
    struct timespec ts;
    uint64_t t0 = now_ns();
    volatile long sink = 0;
    for (uint64_t i = 0; i < iters; i++) {
        clock_gettime(CLOCK_MONOTONIC, &ts);
        sink += ts.tv_nsec;
    }
    (void)sink;
    return (double)(now_ns() - t0) / 1e6;
}

static double bench_pipe(uint64_t iters) {
    int fds[2];
    if (pipe(fds) != 0) return -1.0;
    char ch = 'X';
    uint64_t t0 = now_ns();
    for (uint64_t i = 0; i < iters; i++) {
        if (write(fds[1], &ch, 1) != 1) return -1.0;
        if (read(fds[0], &ch, 1) != 1) return -1.0;
    }
    double ms = (double)(now_ns() - t0) / 1e6;
    close(fds[0]);
    close(fds[1]);
    return ms;
}

static double bench_mmap_fault(uint64_t rounds, size_t map_bytes) {
    uint64_t t0 = now_ns();
    for (uint64_t r = 0; r < rounds; r++) {
        char *p = mmap(NULL, map_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p == MAP_FAILED) return -1.0;
        for (size_t off = 0; off < map_bytes; off += 4096) {
            *(volatile uint64_t *)(p + off) = (uint64_t)(uintptr_t)(p + off);
        }
        munmap(p, map_bytes);
    }
    return (double)(now_ns() - t0) / 1e6;
}

static double bench_copy_file_range_16m(const char *src_path, const char *dst_path) {
    const size_t total = 16 * 1024 * 1024;
    int sfd = open(src_path, O_RDONLY);
    int dfd = open(dst_path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (sfd < 0 || dfd < 0) {
        if (sfd >= 0) close(sfd);
        if (dfd >= 0) close(dfd);
        return -1.0;
    }
    uint64_t t0 = now_ns();
    size_t rem = total;
#if defined(__linux__)
    while (rem > 0) {
        ssize_t n = copy_file_range(sfd, NULL, dfd, NULL, rem, 0);
        if (n <= 0) {
            close(sfd);
            close(dfd);
            return -1.0;
        }
        rem -= (size_t)n;
    }
#else
    char *buf = malloc(262144);
    if (!buf) {
        close(sfd);
        close(dfd);
        return -1.0;
    }
    while (rem > 0) {
        size_t chunk = rem < 262144 ? rem : 262144;
        ssize_t n = read(sfd, buf, chunk);
        if (n <= 0) break;
        ssize_t w = write(dfd, buf, (size_t)n);
        if (w != n) break;
        rem -= (size_t)n;
    }
    free(buf);
#endif
    double ms = (double)(now_ns() - t0) / 1e6;
    close(sfd);
    close(dfd);
    return rem == 0 ? ms : -1.0;
}

/* ============================================================================
 * Pure CPU-Compute Reference Benchmarks (Algorithmically Identical to Guest ELFs)
 * ============================================================================ */

#define EXPECTED_SHA256_CK 0xa0261adde64e2d16ULL
#define EXPECTED_JSON_CK   0x087cccbc383503b3ULL
#define EXPECTED_DGEMM_CK  0xc1bdce7f8c872325ULL

static const uint32_t SHA256_K[64] = {
    0x428a2f98U, 0x71374491U, 0xb5c0fbcfU, 0xe9b5dba5U, 0x3956c25bU, 0x59f111f1U, 0x923f82a4U, 0xab1c5ed5U,
    0xd807aa98U, 0x12835b01U, 0x243185beU, 0x550c7dc3U, 0x72be5d74U, 0x80deb1feU, 0x9bdc06a7U, 0xc19bf174U,
    0xe49b69c1U, 0xefbe4786U, 0x0fc19dc6U, 0x240ca1ccU, 0x2de92c6fU, 0x4a7484aaU, 0x5cb0a9dcU, 0x76f988daU,
    0x983e5152U, 0xa831c66dU, 0xb00327c8U, 0xbf597fc7U, 0xc6e00bf3U, 0xd5a79147U, 0x06ca6351U, 0x14292967U,
    0x27b70a85U, 0x2e1b2138U, 0x4d2c6dfcU, 0x53380d13U, 0x650a7354U, 0x766a0abbU, 0x81c2c92eU, 0x92722c85U,
    0xa2bfe8a1U, 0xa81a664bU, 0xc24b8b70U, 0xc76c51a3U, 0xd192e819U, 0xd6990624U, 0xf40e3585U, 0x106aa070U,
    0x19a4c116U, 0x1e376c08U, 0x2748774cU, 0x34b0bcb5U, 0x391c0cb3U, 0x4ed8aa4aU, 0x5b9cca4fU, 0x682e6ff3U,
    0x748f82eeU, 0x78a5636fU, 0x84c87814U, 0x8cc70208U, 0x90befffaU, 0xa4506cebU, 0xbef9a3f7U, 0xc67178f2U,
};

static inline uint32_t ror32(uint32_t x, uint32_t n) {
    return (x >> n) | (x << (32U - n));
}

__attribute__((noinline))
static void fill_sha256_buf(uint32_t *buf, size_t total_words) {
    for (size_t i = 0; i < total_words; i++) {
        buf[i] = ((uint32_t)i * 0x9E3779B1U) ^ 0xA5A55A5AU;
    }
}

static double bench_cpu_sha256_4m(uint64_t *out_ck) {
    const size_t num_blocks = 65536;
    const size_t total_words = num_blocks * 16;
    uint32_t *buf = (uint32_t *)malloc(total_words * sizeof(uint32_t));
    if (!buf) return -1.0;
    fill_sha256_buf(buf, total_words);

    uint32_t h[8] = {
        0x6a09e667U, 0xbb67ae85U, 0x3c6ef372U, 0xa54ff53aU,
        0x510e527fU, 0x9b05688cU, 0x1f83d9abU, 0x5be0cd19U,
    };
    uint32_t w[64];

    uint64_t t0 = now_ns();
    for (size_t blk = 0; blk < num_blocks; blk++) {
        const uint32_t *src = buf + blk * 16;
        for (int i = 0; i < 16; i++) {
            w[i] = __builtin_bswap32(src[i]);
        }
        for (int i = 16; i < 64; i++) {
            uint32_t x = w[i - 15];
            uint32_t s0 = ror32(x, 7) ^ ror32(x, 18) ^ (x >> 3);
            uint32_t y = w[i - 2];
            uint32_t s1 = ror32(y, 17) ^ ror32(y, 19) ^ (y >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3];
        uint32_t e = h[4], f = h[5], g = h[6], hh = h[7];
        for (int i = 0; i < 64; i++) {
            uint32_t s1 = ror32(e, 6) ^ ror32(e, 11) ^ ror32(e, 25);
            uint32_t ch = (e & f) ^ ((~e) & g);
            uint32_t temp1 = hh + s1 + ch + SHA256_K[i] + w[i];
            uint32_t s0 = ror32(a, 2) ^ ror32(a, 13) ^ ror32(a, 22);
            uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            uint32_t temp2 = s0 + maj;
            hh = g;
            g = f;
            f = e;
            e = d + temp1;
            d = c;
            c = b;
            b = a;
            a = temp1 + temp2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d;
        h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    }
    double ms = (double)(now_ns() - t0) / 1e6;
    free(buf);

    uint64_t p0 = ((uint64_t)h[0] << 32) | (uint64_t)h[1];
    uint64_t p1 = ((uint64_t)h[2] << 32) | (uint64_t)h[3];
    uint64_t p2 = ((uint64_t)h[4] << 32) | (uint64_t)h[5];
    uint64_t p3 = ((uint64_t)h[6] << 32) | (uint64_t)h[7];
    uint64_t ck = p0 ^ p1 ^ p2 ^ p3;
    *out_ck = ck;
    if (ck != EXPECTED_SHA256_CK) {
        fprintf(stderr, "cpu_sha256_4m checksum mismatch: got %016llx expected %016llx\n",
                (unsigned long long)ck, (unsigned long long)EXPECTED_SHA256_CK);
        return -1.0;
    }
    return ms;
}

__attribute__((noinline))
static size_t fill_json_buf(uint8_t *buf, size_t num_records) {
    char *p = (char *)buf;
    *p++ = '[';
    for (size_t r = 0; r < num_records; r++) {
        if (r > 0) *p++ = ',';
        const char *ok = (r % 3 == 0) ? "true" : (r % 3 == 1) ? "false" : "null";
        if ((r & 1U) == 0) {
            p += sprintf(p, "{\"id\":%zu,\"v\":%zu,\"ok\":%s,\"s\":\"k_%zu\\\"z\",\"a\":[%zu,%zu]}\n",
                         r, r * 17 + 3, ok, r, r & 63U, (r * 7) & 255U);
        } else {
            p += sprintf(p, "{\"id\":%zu,\"v\":-%zu,\"ok\":%s,\"s\":\"k_%zu\\\"z\",\"a\":[%zu,%zu]}\n",
                         r, r * 13 + 7, ok, r, r & 63U, (r * 7) & 255U);
        }
    }
    *p++ = ']';
    return (size_t)(p - (char *)buf);
}

static const uint8_t *json_parse_string(const uint8_t *p, const uint8_t *end, uint64_t *out_hash) {
    p++; /* skip opening '"' */
    uint64_t sh = 0;
    while (p < end) {
        uint8_t b = *p++;
        if (b == '"') break;
        if (b == '\\') {
            if (p < end) {
                uint8_t eb = *p++;
                sh = sh * 31ULL + (uint64_t)eb + 256ULL;
            }
        } else {
            sh = sh * 31ULL + (uint64_t)b;
        }
    }
    *out_hash = sh;
    return p;
}

static const uint8_t *json_parse_int(const uint8_t *p, const uint8_t *end, uint64_t *out_val) {
    int neg = 0;
    if (p < end && *p == '-') {
        neg = 1;
        p++;
    }
    uint64_t n = 0;
    while (p < end) {
        uint8_t d = (uint8_t)(*p - (uint8_t)'0');
        if (d > 9U) break;
        n = n * 10ULL + (uint64_t)d;
        p++;
    }
    *out_val = neg ? (0ULL - n) : n;
    return p;
}

static double bench_cpu_json_parse(uint64_t *out_ck) {
    const size_t num_records = 4096;
    const size_t passes = 4;
    uint8_t *buf = (uint8_t *)malloc(512 * 1024);
    if (!buf) return -1.0;
    size_t len = fill_json_buf(buf, num_records);
    const uint8_t *end = buf + len;

    uint64_t t0 = now_ns();
    uint64_t acc = 0x123456789ABCDEF0ULL;
    uint64_t tokens = 0;
    for (size_t pass = 0; pass < passes; pass++) {
        const uint8_t *p = buf;
        while (p < end) {
            uint8_t c = *p;
            if (c == ' ' || c == '\n' || c == '\t' || c == '\r') {
                p++;
                continue;
            }
            uint64_t val = 0;
            if (c == '"') {
                p = json_parse_string(p, end, &val);
            } else if (c == '-' || (uint8_t)(c - (uint8_t)'0') <= 9U) {
                p = json_parse_int(p, end, &val);
            } else if (c == 't') {
                p += 4;
                val = 0x74727565ULL;
            } else if (c == 'f') {
                p += 5;
                val = 0x66616c73ULL;
            } else if (c == 'n') {
                p += 4;
                val = 0x6e756c6cULL;
            } else if (c == '{' || c == '}' || c == '[' || c == ']' || c == ':' || c == ',') {
                p++;
                val = (uint64_t)c;
            } else {
                free(buf);
                return -1.0;
            }
            acc = (acc * 131ULL) ^ val;
            tokens++;
        }
    }
    double ms = (double)(now_ns() - t0) / 1e6;
    free(buf);

    uint64_t ck = acc ^ (tokens << 32) ^ (uint64_t)len;
    *out_ck = ck;
    if (ck != EXPECTED_JSON_CK) {
        fprintf(stderr, "cpu_json_parse checksum mismatch: got %016llx expected %016llx\n",
                (unsigned long long)ck, (unsigned long long)EXPECTED_JSON_CK);
        return -1.0;
    }
    return ms;
}

__attribute__((noinline))
static void fill_dgemm_mats(double *a, double *bt, size_t n) {
    for (size_t i = 0; i < n; i++) {
        for (size_t k = 0; k < n; k++) {
            int64_t v = (int64_t)((i * 7 + k * 13) % 17) - 8;
            a[i * n + k] = (double)v * 0.25;
        }
    }
    for (size_t j = 0; j < n; j++) {
        for (size_t k = 0; k < n; k++) {
            int64_t v = (int64_t)((j * 11 + k * 5) % 17) - 8;
            bt[j * n + k] = (double)v * 0.25;
        }
    }
}

static double bench_cpu_fp64_dgemm(uint64_t *out_ck) {
    const size_t n = 128;
    double *a = (double *)malloc(n * n * sizeof(double));
    double *bt = (double *)malloc(n * n * sizeof(double));
    double *c = (double *)malloc(n * n * sizeof(double));
    if (!a || !bt || !c) {
        free(a); free(bt); free(c);
        return -1.0;
    }
    fill_dgemm_mats(a, bt, n);

    uint64_t t0 = now_ns();
    for (size_t i = 0; i < n; i++) {
        const double *a_row = a + i * n;
        for (size_t j = 0; j < n; j++) {
            const double *bt_row = bt + j * n;
            double acc = 0.0;
            for (size_t k = 0; k < n; k++) {
                acc += a_row[k] * bt_row[k];
            }
            c[i * n + j] = acc;
        }
    }
    double ms = (double)(now_ns() - t0) / 1e6;

    uint64_t h = 0xCBF29CE484222325ULL;
    for (size_t idx = 0; idx < n * n; idx++) {
        uint64_t bits = 0;
        memcpy(&bits, &c[idx], sizeof(bits));
        h ^= bits;
        h *= 0x00000100000001B3ULL;
    }
    free(a);
    free(bt);
    free(c);

    *out_ck = h;
    if (h != EXPECTED_DGEMM_CK) {
        fprintf(stderr, "cpu_fp64_dgemm checksum mismatch: got %016llx expected %016llx\n",
                (unsigned long long)h, (unsigned long long)EXPECTED_DGEMM_CK);
        return -1.0;
    }
    return ms;
}

int main(int argc, char **argv) {
    if (argc < 3) return 2;
    const char *src = argv[1];
    const char *dst = argv[2];
    double g = bench_getpid(50000);
    double c = bench_clock_gettime(50000);
    double p = bench_pipe(10000);
    double m = bench_mmap_fault(8, 4 * 1024 * 1024);
    double f = bench_copy_file_range_16m(src, dst);
    uint64_t ck_sha = 0, ck_json = 0, ck_dgemm = 0;
    double s = bench_cpu_sha256_4m(&ck_sha);
    double j = bench_cpu_json_parse(&ck_json);
    double d = bench_cpu_fp64_dgemm(&ck_dgemm);
    printf("%.6f %.6f %.6f %.6f %.6f %.6f %.6f %.6f %016llx %016llx %016llx\n",
           g, c, p, m, f, s, j, d,
           (unsigned long long)ck_sha,
           (unsigned long long)ck_json,
           (unsigned long long)ck_dgemm);
    return (s < 0.0 || j < 0.0 || d < 0.0) ? 1 : 0;
}
`;

function runNativeSyscallMicrobench(tmpDir, rounds) {
  const cPath = path.join(tmpDir, "native_micro.c");
  const binPath = path.join(tmpDir, "native_micro");
  const srcPath = path.join(tmpDir, "cfr_src.bin");
  const dstPath = path.join(tmpDir, "cfr_dst.bin");
  fs.writeFileSync(cPath, NATIVE_SYSCALL_C, "utf8");
  fs.writeFileSync(srcPath, Buffer.alloc(16 * 1024 * 1024, 0x5a));

  let compiled = false;
  for (const cc of ["cc", "gcc", "clang"]) {
    try {
      execFileSync(cc, ["-O2", cPath, "-o", binPath], { stdio: "ignore" });
      compiled = true;
      break;
    } catch {
      // try next compiler
    }
  }
  if (!compiled) {
    // Fallback copy_file_range timing in Node if no C compiler is available.
    const cfrSamples = [];
    for (let i = 0; i < rounds; i++) {
      const t0 = performance.now();
      fs.copyFileSync(srcPath, dstPath);
      cfrSamples.push(performance.now() - t0);
    }
    return {
      getpid_50k_ms: null,
      clock_gettime_50k_ms: null,
      pipe_pingpong_10k_ms: null,
      mmap_4m_fault_8x_ms: null,
      copy_file_range_16m_ms: round3(median(cfrSamples)),
      cpu_sha256_4m_ms: null,
      cpu_json_parse_ms: null,
      cpu_fp64_dgemm_ms: null,
    };
  }

  // 1 warmup + N measured rounds
  execFileSync(binPath, [srcPath, dstPath], { stdio: "ignore" });
  const getpidSamples = [];
  const clkSamples = [];
  const pipeSamples = [];
  const mmapSamples = [];
  const cfrSamples = [];
  const shaSamples = [];
  const jsonSamples = [];
  const dgemmSamples = [];
  let cpuChecksums = null;
  for (let i = 0; i < rounds; i++) {
    const out = execFileSync(binPath, [srcPath, dstPath], { encoding: "utf8" }).trim();
    const tokens = out.split(/\s+/);
    const parts = tokens.slice(0, 8).map(Number);
    if (parts[0] >= 0) getpidSamples.push(parts[0]);
    if (parts[1] >= 0) clkSamples.push(parts[1]);
    if (parts[2] >= 0) pipeSamples.push(parts[2]);
    if (parts[3] >= 0) mmapSamples.push(parts[3]);
    if (parts[4] >= 0) cfrSamples.push(parts[4]);
    if (parts[5] >= 0) shaSamples.push(parts[5]);
    if (parts[6] >= 0) jsonSamples.push(parts[6]);
    if (parts[7] >= 0) dgemmSamples.push(parts[7]);
    if (tokens.length >= 11) {
      cpuChecksums = {
        cpu_sha256_4m: tokens[8],
        cpu_json_parse: tokens[9],
        cpu_fp64_dgemm: tokens[10],
      };
    }
  }
  return {
    getpid_50k_ms: round3(median(getpidSamples)),
    clock_gettime_50k_ms: round3(median(clkSamples)),
    pipe_pingpong_10k_ms: round3(median(pipeSamples)),
    mmap_4m_fault_8x_ms: round3(median(mmapSamples)),
    copy_file_range_16m_ms: round3(median(cfrSamples)),
    cpu_sha256_4m_ms: round3(median(shaSamples)),
    cpu_json_parse_ms: round3(median(jsonSamples)),
    cpu_fp64_dgemm_ms: round3(median(dgemmSamples)),
    cpu_checksums: cpuChecksums,
  };
}

async function benchNativeHttp16m(rounds) {
  const payload = Buffer.alloc(16 * 1024 * 1024, 0x5a);
  const server = http.createServer((req, res) => {
    if (req.method === "GET") {
      res.writeHead(200, { "Content-Length": String(payload.length) });
      res.end(payload);
      return;
    }
    if (req.method === "POST") {
      let rx = 0;
      req.on("data", (chunk) => {
        rx += chunk.length;
      });
      req.on("end", () => {
        res.writeHead(200, { "Content-Length": "2" });
        res.end(rx === payload.length ? "OK" : "NO");
      });
      return;
    }
    res.writeHead(404);
    res.end();
  });

  await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
  const { port } = server.address();

  const doRx = () =>
    new Promise((resolve, reject) => {
      const t0 = performance.now();
      const sock = net.connect(port, "127.0.0.1", () => {
        sock.write("GET /16m HTTP/1.0\r\n\r\n");
      });
      let bytes = 0;
      sock.on("data", (chunk) => {
        bytes += chunk.length;
      });
      sock.on("end", () => {
        const secs = Math.max((performance.now() - t0) / 1000, 1e-6);
        resolve(bytes >= payload.length ? 16.0 / secs : null);
      });
      sock.on("error", reject);
    });

  const doTx = () =>
    new Promise((resolve, reject) => {
      const t0 = performance.now();
      const sock = net.connect(port, "127.0.0.1", () => {
        sock.write(`POST /16m HTTP/1.0\r\nContent-Length: ${payload.length}\r\n\r\n`);
        sock.end(payload);
      });
      sock.resume();
      sock.on("end", () => {
        const secs = Math.max((performance.now() - t0) / 1000, 1e-6);
        resolve(16.0 / secs);
      });
      sock.on("error", reject);
    });

  try {
    // 1 warmup round each
    await doRx();
    await doTx();
    const rxSamples = [];
    const txSamples = [];
    for (let i = 0; i < rounds; i++) {
      rxSamples.push(await doRx());
      txSamples.push(await doTx());
    }
    return {
      http_rx_16m_mib_s: round2(median(rxSamples)),
      http_tx_16m_mib_s: round2(median(txSamples)),
    };
  } finally {
    await new Promise((resolve) => server.close(resolve));
  }
}

export async function runNativeReference(rounds = 3) {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "nanocell-native-bench-"));
  try {
    const tree500 = path.join(tmpDir, "tree500");
    const outDir = path.join(tmpDir, "out");
    const tarPath = path.join(tmpDir, "tree500.tar");
    const untarDir = path.join(tmpDir, "untar");
    fs.mkdirSync(outDir, { recursive: true });
    for (let d = 0; d < 25; d++) {
      const dir = path.join(tree500, `dir_${String(d).padStart(2, "0")}`);
      fs.mkdirSync(dir, { recursive: true });
      for (let f = 0; f < 20; f++) {
        fs.writeFileSync(
          path.join(dir, `file_${String(f).padStart(2, "0")}.txt`),
          `sample payload dir=${d} file=${f} nanocell-os native reference\n`,
        );
      }
    }

    const trueBin = fs.existsSync("/bin/true") ? "/bin/true" : "/usr/bin/true";
    const argv_true_ms = timeExecMedianMs(trueBin, [], 20);
    const shell_echo_hi_ms = timeShellMedianMs("echo hi", 20);

    // 20x echo burst
    const burstSamples = [];
    for (let r = 0; r < rounds; r++) {
      const t0 = performance.now();
      for (let i = 0; i < 20; i++) {
        execFileSync("/bin/sh", ["-c", "echo ok"], { stdio: "ignore" });
      }
      burstSamples.push(performance.now() - t0);
    }
    const burst_20x_total_ms = round3(median(burstSamples));

    const fork_exec_50x_true_ms = timeShellMedianMs(
      `i=0; while [ $i -lt 50 ]; do ${trueBin}; i=$((i+1)); done`,
      rounds,
    );
    const awk_200k_ms = timeShellMedianMs(
      `awk 'BEGIN { s=0; for (i=1; i<=200000; i++) s = (s + i * 31) % 1000000007; print s }'`,
      rounds,
    );
    const find_500_ms = timeShellMedianMs(`find '${tree500}' -type f | wc -l`, rounds);
    const enoent_500_ms = timeShellMedianMs(
      `i=0; while [ $i -lt 500 ]; do [ -e '${tree500}/no_such_file_'$i ]; i=$((i+1)); done; true`,
      rounds,
    );
    const small_write_200_ms = timeShellMedianMs(
      `i=0; while [ $i -lt 200 ]; do echo "hello $i" > '${outDir}/f_'$i.txt; i=$((i+1)); done`,
      rounds,
    );
    const small_read_200_ms = timeShellMedianMs(
      `cat '${outDir}'/f_*.txt | wc -c >/dev/null`,
      rounds,
    );

    // tar 500 create + extract roundtrip
    const tarSamples = [];
    for (let r = 0; r < rounds; r++) {
      fs.rmSync(untarDir, { recursive: true, force: true });
      fs.mkdirSync(untarDir, { recursive: true });
      const t0 = performance.now();
      execFileSync("tar", ["-cf", tarPath, "-C", tree500, "."], { stdio: "ignore" });
      execFileSync("tar", ["-xf", tarPath, "-C", untarDir], { stdio: "ignore" });
      tarSamples.push(performance.now() - t0);
    }
    const tar_workspace_500_ms = round3(median(tarSamples));

    const syscallMicro = runNativeSyscallMicrobench(tmpDir, rounds);
    const httpBench = await benchNativeHttp16m(rounds);

    // Heavy dev-tool native references matching `bench_debian_dev_tools` in `os_e2e_bench.rs`
    let debian_python3_ms = null;
    try {
      const pyScript = `python3 -c '
import hashlib, json
records = [{"id": i, "tag": f"item_{i%16}", "val": (i * 37) % 997} for i in range(2000)]
blob = json.dumps(records).encode()
parsed = json.loads(blob)
digest = hashlib.sha256(blob).hexdigest()[:12]
print(len(parsed), digest)
'`;
      debian_python3_ms = timeShellMedianMs(pyScript, rounds);
    } catch {
      debian_python3_ms = null;
    }

    let debian_sqlite3_ms = null;
    try {
      const dbPath = path.join(tmpDir, "native_bench.db");
      const hasSqliteCli = (() => {
        try {
          execFileSync("sqlite3", ["--version"], { stdio: "ignore" });
          return true;
        } catch {
          return false;
        }
      })();
      if (hasSqliteCli) {
        const sqlScript = `rm -f '${dbPath}' && sqlite3 '${dbPath}' "
PRAGMA synchronous = NORMAL;
CREATE TABLE items(id INTEGER PRIMARY KEY, grp INTEGER, val INTEGER, note TEXT);
WITH RECURSIVE cnt(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM cnt WHERE x < 2000)
INSERT INTO items SELECT x, x % 25, (x * 31) % 1000, 'row_' || x FROM cnt;
CREATE INDEX idx_grp ON items(grp);
SELECT COUNT(*), SUM(val) FROM items WHERE grp < 10;
"`;
        debian_sqlite3_ms = timeShellMedianMs(sqlScript, rounds);
      } else {
        const pySqlScript = `rm -f '${dbPath}' && python3 -c '
import sqlite3
con = sqlite3.connect("${dbPath}")
cur = con.cursor()
cur.execute("PRAGMA synchronous = NORMAL")
cur.execute("CREATE TABLE items(id INTEGER PRIMARY KEY, grp INTEGER, val INTEGER, note TEXT)")
cur.executemany(
    "INSERT INTO items VALUES(?, ?, ?, ?)",
    ((i, i % 25, (i * 31) % 1000, f"row_{i}") for i in range(1, 2001)),
)
cur.execute("CREATE INDEX idx_grp ON items(grp)")
con.commit()
cnt, total = cur.execute("SELECT COUNT(*), SUM(val) FROM items WHERE grp < 10").fetchone()
con.close()
print(f"{cnt}|{total}")
'`;
        debian_sqlite3_ms = timeShellMedianMs(pySqlScript, rounds);
      }
    } catch {
      debian_sqlite3_ms = null;
    }

    let debian_git_ms = null;
    try {
      const gitDir = path.join(tmpDir, "native_git_repo");
      const gitScript = `
set -e
rm -rf '${gitDir}' && mkdir -p '${gitDir}' && cd '${gitDir}'
git init -q
git config user.name "Bench"
git config user.email "bench@nanocell.local"
i=0
while [ $i -lt 100 ]; do
  printf 'module_%03d: line 1\\nvalue=%d\\n' "$i" "$i" > "mod_$i.txt"
  i=$((i + 1))
done
git add .
git commit -q -m "initial 100 files"
i=0
while [ $i -lt 10 ]; do
  echo "updated=$i" >> "mod_$i.txt"
  i=$((i + 1))
done
git status --short >/dev/null
git diff --stat >/dev/null
git commit -q -am "update 10 files"
git log --oneline | wc -l
`;
      debian_git_ms = timeShellMedianMs(gitScript, rounds);
    } catch {
      debian_git_ms = null;
    }

    return {
      schema_version: 1,
      host_os: process.platform === "darwin" ? "macos" : process.platform,
      host_arch: process.arch === "x64" ? "x86_64" : process.arch === "arm64" ? "aarch64" : process.arch,
      host_cpus: os.cpus().length,
      cpu_model: os.cpus()?.[0]?.model ?? "unknown",
      rounds,
      argv_true_ms,
      shell_echo_hi_ms,
      burst_20x_total_ms,
      ...syscallMicro,
      fork_exec_50x_true_ms,
      awk_200k_ms,
      find_500_ms,
      enoent_500_ms,
      small_write_200_ms,
      small_read_200_ms,
      tar_workspace_500_ms,
      ...httpBench,
      debian_python3_ms,
      debian_sqlite3_ms,
      debian_git_ms,
    };
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
}

// =============================================================================
// CLI Entrypoint
// =============================================================================

function parseArgs(argv) {
  const args = {
    runNative: null,
    base: null,
    head: null,
    native: null,
    out: null,
    baseRef: "main",
    baseSha: "",
    headSha: "",
    rounds: 3,
  };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === "--run-native") args.runNative = argv[++i];
    else if (a === "--base") args.base = argv[++i];
    else if (a === "--head") args.head = argv[++i];
    else if (a === "--native") args.native = argv[++i];
    else if (a === "--out") args.out = argv[++i];
    else if (a === "--base-ref") args.baseRef = argv[++i];
    else if (a === "--base-sha") args.baseSha = argv[++i];
    else if (a === "--head-sha") args.headSha = argv[++i];
    else if (a === "--rounds") args.rounds = Math.max(1, Number.parseInt(argv[++i], 10) || 3);
    else if (a === "--help" || a === "-h") {
      console.log(
        "Usage:\n" +
          "  node scripts/os-bench-report.mjs --run-native <native.json> [--rounds N]\n" +
          "  node scripts/os-bench-report.mjs --base <base.json> --head <head.json> [--native <native.json>] [--out <report.md>]",
      );
      process.exit(0);
    }
  }
  return args;
}

function readJsonIfExists(filePath) {
  if (!filePath || !fs.existsSync(filePath)) return null;
  try {
    return JSON.parse(fs.readFileSync(filePath, "utf8"));
  } catch (err) {
    console.error(`[os-bench-report] Warning: failed to parse ${filePath}: ${err.message}`);
    return null;
  }
}

async function main() {
  const args = parseArgs(process.argv.slice(2));

  if (args.runNative) {
    const data = await runNativeReference(args.rounds);
    fs.mkdirSync(path.dirname(path.resolve(args.runNative)), { recursive: true });
    fs.writeFileSync(args.runNative, JSON.stringify(data, null, 2) + "\n", "utf8");
    console.error(`[os-bench-report] Wrote native reference metrics to ${args.runNative}`);
    return;
  }

  const base = readJsonIfExists(args.base);
  const head = readJsonIfExists(args.head);
  const native = readJsonIfExists(args.native);

  const md = generateReport({
    base,
    head,
    native,
    baseRef: args.baseRef,
    baseSha: args.baseSha,
    headSha: args.headSha,
    rounds: args.rounds,
  });

  if (args.out) {
    fs.mkdirSync(path.dirname(path.resolve(args.out)), { recursive: true });
    fs.writeFileSync(args.out, md, "utf8");
    console.error(`[os-bench-report] Wrote 3-column benchmark report to ${args.out}`);
  } else {
    process.stdout.write(md);
  }
}

const isDirectRun =
  process.argv[1] && path.resolve(process.argv[1]) === path.resolve(fileURLToPath(import.meta.url));
if (isDirectRun) {
  main().catch((err) => {
    console.error(`[os-bench-report] Error: ${err?.stack || err}`);
    process.exit(1);
  });
}
