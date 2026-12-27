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

int main(int argc, char **argv) {
    if (argc < 3) return 2;
    const char *src = argv[1];
    const char *dst = argv[2];
    double g = bench_getpid(50000);
    double c = bench_clock_gettime(50000);
    double p = bench_pipe(10000);
    double m = bench_mmap_fault(8, 4 * 1024 * 1024);
    double f = bench_copy_file_range_16m(src, dst);
    printf("%.6f %.6f %.6f %.6f %.6f\n", g, c, p, m, f);
    return 0;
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
    };
  }

  // 1 warmup + N measured rounds
  execFileSync(binPath, [srcPath, dstPath], { stdio: "ignore" });
  const getpidSamples = [];
  const clkSamples = [];
  const pipeSamples = [];
  const mmapSamples = [];
  const cfrSamples = [];
  for (let i = 0; i < rounds; i++) {
    const out = execFileSync(binPath, [srcPath, dstPath], { encoding: "utf8" }).trim();
    const parts = out.split(/\s+/).map(Number);
    if (parts[0] >= 0) getpidSamples.push(parts[0]);
    if (parts[1] >= 0) clkSamples.push(parts[1]);
    if (parts[2] >= 0) pipeSamples.push(parts[2]);
    if (parts[3] >= 0) mmapSamples.push(parts[3]);
    if (parts[4] >= 0) cfrSamples.push(parts[4]);
  }
  return {
    getpid_50k_ms: round3(median(getpidSamples)),
    clock_gettime_50k_ms: round3(median(clkSamples)),
    pipe_pingpong_10k_ms: round3(median(pipeSamples)),
    mmap_4m_fault_8x_ms: round3(median(mmapSamples)),
    copy_file_range_16m_ms: round3(median(cfrSamples)),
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
