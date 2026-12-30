import {
  NativeRustOsSandbox,
  NativeVfsAdapter,
  isWasmOsCompiled,
  resolveNativeOsBackend,
  type JsOsExtraMount,
  type OsSandboxStatus,
  type RustOsSandboxConfig,
} from '@nanocell/native';
import { joinPath, normalizePath } from '@nanocell/vfs';
import type { AuditSink, PolicyVfsOptions, WasiHost } from '@nanocell/wasi-host';
import {
  NativeOsSandboxRuntime,
  detectOsSandboxDriver,
  type NativeOsSandboxRuntimeOptions,
} from './os-sandbox/native-os-sandbox-runtime.js';

/** Default OS Sandbox backend runs the pure-Rust Wasm-Linux (`unkernel`) runtime. */
export const DEFAULT_OS_SANDBOX_BACKEND: OsSandboxBackend = 'wasm-os';

/**
 * OS Sandbox backend selector.
 *
 * - `'wasm-os'`: pure-Rust Wasm-Linux (`@nanocell/unkernel` on Wasmtime 52 with Cranelift JIT).
 * - `'native'`: host OS sandbox — Seatbelt on macOS, bubblewrap on Linux.
 * - `'auto'`: prefer the native sandbox when its driver is installed, otherwise
 *   fall back to `wasm-os`.
 */
export type OsSandboxBackend = 'wasm-os' | 'native' | 'auto';

/** Native host OS sandbox options used when the selected OS Sandbox backend is `'native'`. */
export type OsSandboxNativeOptions = Pick<
  NativeOsSandboxRuntimeOptions,
  | 'driver'
  | 'hostWorkDir'
  | 'extraReadOnlyPaths'
  | 'extraWritablePaths'
  | 'denyPaths'
  | 'bwrapBinary'
  | 'seatbeltBinary'
>;

export interface OsSandboxExecOptions {
  /** Positional arguments (`$1`, `$2`, ...) forwarded when executing a shell script string. */
  args?: readonly string[];
  /** Working directory inside the Linux/OS guest. Default: `mountPath` (`'/work'`). */
  cwd?: string;
  /** Extra environment variables for the guest process. */
  env?: Record<string, string>;
  /** Optional stdin bytes or UTF-8 string. */
  stdin?: Uint8Array | string;
  /** Wall-clock timeout in milliseconds (sends SIGKILL via AbortSignal on expiry). */
  timeoutMs?: number;
  /** External AbortSignal for cancellation. */
  signal?: AbortSignal;
  /** Maximum stdout/stderr bytes captured. Default: 256 KiB. */
  maxOutputBytes?: number;
  /** Snapshot VFS before exec and rollback on timeout, abort, exception, or non-zero exit. */
  atomic?: boolean;
  /** Rollback VFS on non-zero exit when `atomic: true`. */
  rollbackOnNonZeroExit?: boolean;
  /** Optional per-call `PolicyVfsOptions` override (used by `NanocellPolicyView` for dynamic session policies). */
  policyOverride?: PolicyVfsOptions;
  /** Optional per-call network access override. */
  allowNetwork?: boolean;
  /** Optional granular `NetworkPolicy` override for Wasm-Linux SLiRP NAT. */
  networkPolicy?: Record<string, unknown>;
  /** Optional live streaming stdout callback. */
  onStdoutChunk?: (chunk: Uint8Array) => void;
  /** Optional live streaming stderr callback. */
  onStderrChunk?: (chunk: Uint8Array) => void;
}

export interface OsSandboxExecResult {
  exitCode: number;
  signal: number | null;
  stdout: string;
  stderr: string;
  stdoutTruncated?: boolean;
  stderrTruncated?: boolean;
  durationMs: number;
}

/** Live VFS mount descriptor mirrored into the Wasm-Linux OS Sandbox over 9P2000.L. */
export interface OsSandboxVfsMount {
  readonly guestPath: string;
  readonly readOnly?: boolean;
}

export interface OsSandboxRuntimeOptions {
  /** Which OS Sandbox backend to use. Default: `'wasm-os'`. */
  backend?: OsSandboxBackend;
  /** Options for the native OS sandbox backend (`'native'`, or `'auto'` when it selects native). */
  native?: OsSandboxNativeOptions;
  /** Guest mount point inside Linux where `@nanocell/vfs` is mounted via 9p. Default: `'/work'`. */
  mountPath?: string;
  /** VFS subtree prefix exposed at `mountPath`. Default: `'/'`. */
  vfsBasePrefix?: string;
  /** Guest home directory (e.g. `'/root'` or `'/home/agent'`) mirrored into the OS Sandbox. */
  homeDir?: string;
  /** Additional VFS subtrees to mount inside Wasm-Linux (`guestPath -> vfsPrefix`, e.g. skills dirs). */
  extraMounts?: Record<string, string>;
  /**
   * Optional live VFS-mount resolver supplied by `Nanocell` so `wasm-os` dynamically mirrors
   * host mounts, memory mounts, alias mounts, skills, and virtual layers over 9p.
   */
  resolveVfsMounts?: () => readonly OsSandboxVfsMount[];
  /** Guest Linux RAM in MiB. Default: `256` for Debian/Alpine images, `128` for `'busybox'`. */
  memoryMiB?: number;
  /** Guest vCPU count (`1..=16`, default `1`). */
  cpus?: number;
  /**
   * Linux userland for Wasm-Linux: `'debian'` (default, carries `curl`/`apt`), `'alpine'`, `'busybox'`
   * (bundled base shell, no distro download), or a custom `.erofs`/`.ext4` image path.
   * `NANOCELL_OS_DISTRO` overrides the default when this option is omitted.
   */
  distro?: string;
  /** Cache directory for downloaded Wasm-Linux kernel and distro images. */
  distroCacheDir?: string;
  /** Optional host cache root directory (`<cacheDir>/os-images`). */
  cacheDir?: string;
  /** Optional host data root directory (`<dataDir>/os`). */
  dataDir?: string;
  /** Optional explicit local path to an `unkernel*.wasm` bundle (avoids download). */
  bundlePath?: string;
  /** Optional explicit local path to a distro `.erofs`/`.ext4` rootfs image. */
  distroPath?: string;
  /** Optional artifact mirror base URL overriding upstream defaults. */
  artifactBaseUrl?: string;
  /** When `true`, fail instead of downloading kernel/distro artifacts if absent locally. */
  offline?: boolean;
  /** Give the OS Sandbox guest network access (default `true`; `false` keeps it offline). */
  network?: boolean;
  /** Optional granular `NetworkPolicy` enforced by Wasm-Linux SLiRP NAT. */
  networkPolicy?: Record<string, unknown>;
  /** Keep OS Sandbox userland changes across boots via compact SQLite sparse disk (`true` default for Debian/Alpine, `false`, or explicit file path). */
  persist?: boolean | string;
  /** Enable Cranelift guest `kwemu` JIT compilation (default `true` in pure-Rust `wasm-os`). */
  jit?: boolean;
  /** Host-backed sparse swap capacity in MiB (`256..=16384`, default `256`). */
  swapMiB?: number;
  /** Host cache directory for sparse swap backing files. */
  swapCacheDir?: string;
  /** Optional audit sink forwarded from `Nanocell`. */
  onAudit?: AuditSink;
}

/**
 * Structural interface satisfied by `NativeRustOsSandbox`, `NativeOsSandboxRuntime`,
 * `DockerRuntime`, or any custom OS Sandbox backend injected by the caller.
 */
export interface OsSandboxRuntimeLike {
  readonly booted: boolean;
  status?(): OsSandboxStatus;
  boot?(): Promise<unknown>;
  warmup?(): Promise<unknown>;
  setNetworkPolicy?(networkPolicy?: Record<string, unknown>, allowNetwork?: boolean): void;
  exec(
    commandOrArgv: string | readonly [string, ...string[]],
    opts?: OsSandboxExecOptions
  ): Promise<OsSandboxExecResult>;
  stop(): Promise<void>;
}

export type OsSandboxRuntimeFactory = (
  host: WasiHost,
  opts: OsSandboxRuntimeOptions
) => OsSandboxRuntimeLike | Promise<OsSandboxRuntimeLike>;

export function isOsSandboxRuntimeInstance(value: unknown): value is OsSandboxRuntimeLike {
  return (
    typeof value === 'object' &&
    value !== null &&
    typeof (value as OsSandboxRuntimeLike).exec === 'function' &&
    typeof (value as OsSandboxRuntimeLike).stop === 'function' &&
    typeof (value as OsSandboxRuntimeLike).booted === 'boolean'
  );
}

export type OsSandboxUnavailableReason = 'disabled' | 'backend-unavailable';

export class OsSandboxUnavailableError extends Error {
  readonly reason: OsSandboxUnavailableReason;

  constructor(
    reason: OsSandboxUnavailableReason,
    cause?: unknown,
    requestedBackend?: OsSandboxBackend
  ) {
    const message =
      reason === 'disabled'
        ? 'OS Sandbox runtime is disabled (Core Sandbox only mode). Remove `os: false` / `--no-os` to enable OS Sandbox fallback.'
        : `OS Sandbox backend '${requestedBackend ?? DEFAULT_OS_SANDBOX_BACKEND}' is unavailable on this platform. ` +
          'Native OS Sandbox needs `/usr/bin/sandbox-exec` on macOS or `bwrap` on Linux; ' +
          'the Wasm-Linux backend requires `@nanocell/native` compiled with `wasm-os` support.';
    super(message, cause !== undefined ? { cause } : undefined);
    this.name = 'OsSandboxUnavailableError';
    this.reason = reason;
  }
}

/**
 * Resolve an OS Sandbox backend selection to an actually usable backend.
 *
 * `'auto'` prefers the native host OS sandbox (`bwrap` / `seatbelt`) when available and falls
 * back to the pure-Rust Wasm-Linux runtime (`wasm-os`, zero Node.js JSPI requirement).
 */
export function resolveOsSandboxBackend(
  backend: OsSandboxBackend = DEFAULT_OS_SANDBOX_BACKEND,
  opts: { native?: OsSandboxNativeOptions } = {}
): 'wasm-os' | 'native' | null {
  if (backend !== 'wasm-os' && backend !== 'native' && backend !== 'auto') {
    throw new Error(
      `Invalid OS Sandbox backend: ${JSON.stringify(backend)} (expected 'wasm-os' | 'native' | 'auto')`
    );
  }
  const nativeAvailable = (): boolean =>
    detectOsSandboxDriver(opts.native?.driver ?? 'auto', opts.native) !== null;
  const wasmAvailable = (): boolean => {
    try {
      return isWasmOsCompiled();
    } catch {
      return false;
    }
  };

  if (backend === 'native') return nativeAvailable() ? 'native' : null;
  if (backend === 'auto') {
    if (nativeAvailable()) return 'native';
    return wasmAvailable() ? 'wasm-os' : null;
  }
  return resolveNativeOsBackend('wasm-os') ?? (wasmAvailable() ? 'wasm-os' : null);
}

/** Linux OS root paths that must never be shadowed by 9P mounts. */
const OS_RESERVED_ROOT_PATHS = new Set([
  '/',
  '/bin',
  '/boot',
  '/dev',
  '/etc',
  '/lib',
  '/lib64',
  '/proc',
  '/run',
  '/sbin',
  '/sys',
  '/tmp',
  '/usr',
  '/var',
]);

/** Kernel-owned subtrees where even nested 9P mounts are disallowed. */
const OS_KERNEL_PREFIXES = ['/dev', '/proc', '/run', '/sys', '/tmp'] as const;

const OS_OPTIONAL_EMPTY_STUBS = new Set(['/mnt', '/media', '/opt', '/srv', '/inbox']);

function isSubpathOrEqual(candidate: string, prefix: string): boolean {
  return candidate === prefix || candidate.startsWith(`${prefix}/`);
}

function isMountableOsGuestPath(guestPath: string): boolean {
  const norm = normalizePath(guestPath);
  if (OS_RESERVED_ROOT_PATHS.has(norm)) return false;
  for (const prefix of OS_KERNEL_PREFIXES) {
    if (isSubpathOrEqual(norm, prefix)) return false;
  }
  return true;
}

function collectExtraMounts(
  host: WasiHost,
  mountPath: string,
  vfsBasePrefix: string,
  opts: OsSandboxRuntimeOptions
): JsOsExtraMount[] {
  const normMount = normalizePath(mountPath);
  const normBase = normalizePath(vfsBasePrefix);
  const normHome = opts.homeDir ? normalizePath(opts.homeDir) : undefined;
  const ptcToolsDir = normHome ? normalizePath(joinPath(normHome, 'nanocell/tools')) : undefined;
  const byGuest = new Map<string, string>();

  const pushMount = (guestRaw: string, vfsRaw: string): void => {
    const guestPath = normalizePath(guestRaw);
    const vfsPrefix = normalizePath(vfsRaw);
    if (
      guestPath === normMount ||
      guestPath === '/usr/bin' ||
      (ptcToolsDir !== undefined && guestPath === ptcToolsDir) ||
      !isMountableOsGuestPath(guestPath)
    ) {
      return;
    }
    if (normMount === normBase && guestPath === vfsPrefix && isSubpathOrEqual(guestPath, normMount)) {
      return;
    }
    byGuest.set(guestPath, vfsPrefix);
  };

  if (opts.extraMounts) {
    for (const [guestPath, vfsPrefix] of Object.entries(opts.extraMounts)) {
      pushMount(guestPath, vfsPrefix);
    }
  }
  if (opts.resolveVfsMounts) {
    for (const m of opts.resolveVfsMounts()) {
      pushMount(m.guestPath, m.guestPath);
    }
  }

  // Mirror `$HOME`, `/usr/lib/nanocell`, and user-created non-OS top-level VFS directories
  // whenever the primary mount maps 1:1 to VFS paths (matching Rust `collect_os_extra_mounts_locked`).
  if (normMount === normBase) {
    if (normHome && isMountableOsGuestPath(normHome) && host.rawVfs.exists(normHome)) {
      pushMount(normHome, normHome);
    }
    if (host.rawVfs.exists('/usr/lib/nanocell')) {
      pushMount('/usr/lib/nanocell', '/usr/lib/nanocell');
    }
    try {
      for (const entry of host.rawVfs.readdir('/')) {
        if (entry.type !== 'dir') continue;
        const topPath = `/${entry.name}`;
        if (!isMountableOsGuestPath(topPath)) continue;
        if (topPath === '/home') {
          try {
            for (const sub of host.rawVfs.readdir('/home')) {
              if (sub.type !== 'dir' || sub.name === 'user') continue;
              pushMount(`/home/${sub.name}`, `/home/${sub.name}`);
            }
          } catch {
            // ignore unreadable /home
          }
          continue;
        }
        if (topPath === '/data' && !byGuest.has('/data')) continue;
        if (OS_OPTIONAL_EMPTY_STUBS.has(topPath) && !byGuest.has(topPath)) {
          try {
            if (host.rawVfs.readdir(topPath).length === 0) continue;
          } catch {
            continue;
          }
        }
        pushMount(topPath, topPath);
      }
    } catch {
      // ignore if root directory cannot be listed
    }
  }

  return Array.from(byGuest.entries(), ([guestPath, vfsPrefix]) => ({
    guestPath,
    vfsPrefix,
  }));
}

function extractNativeVfsAdapters(host: WasiHost): {
  defaultVfs: NativeVfsAdapter;
  rawVfs: NativeVfsAdapter;
} {
  if (!(host.rawVfs instanceof NativeVfsAdapter)) {
    throw new OsSandboxUnavailableError(
      'backend-unavailable',
      new Error('Pure-Rust Wasm-Linux OS Sandbox requires a Rust-backed NativeVfsAdapter'),
      'wasm-os'
    );
  }
  const rawVfs = host.rawVfs;
  const defaultVfs = host.vfs instanceof NativeVfsAdapter ? host.vfs : rawVfs;
  return { defaultVfs, rawVfs };
}

/**
 * Instantiate the selected OS Sandbox backend (`'wasm-os'` default via pure-Rust `crates/nanocell-os`,
 * `'native'` via `NativeOsSandboxRuntime`, or `'auto'`).
 */
export async function loadOsSandboxRuntime(
  host: WasiHost,
  opts: OsSandboxRuntimeOptions
): Promise<OsSandboxRuntimeLike> {
  const backend = opts.backend ?? DEFAULT_OS_SANDBOX_BACKEND;
  const selected = resolveOsSandboxBackend(backend, {
    native: opts.native,
  });
  if (selected === null) {
    throw new OsSandboxUnavailableError('backend-unavailable', undefined, backend);
  }
  if (selected === 'native') {
    return new NativeOsSandboxRuntime(host, {
      ...(opts.native ?? {}),
      mountPath: opts.mountPath,
      vfsBasePrefix: opts.vfsBasePrefix,
      network: opts.network,
      onAudit: opts.onAudit,
    });
  }

  const { defaultVfs, rawVfs } = extractNativeVfsAdapters(host);
  const workDir = opts.vfsBasePrefix ?? opts.mountPath ?? '/work';
  const mountPath = opts.mountPath ?? workDir;

  const rustConfig: RustOsSandboxConfig = {
    enabled: true,
    backend: 'wasm-os',
    mountPath,
    ...(opts.cacheDir !== undefined ? { cacheDir: opts.cacheDir } : {}),
    ...(opts.dataDir !== undefined ? { dataDir: opts.dataDir } : {}),
    wasmOs: {
      ...(opts.distro !== undefined ? { distro: opts.distro } : {}),
      ...(opts.memoryMiB !== undefined ? { memoryMib: opts.memoryMiB } : {}),
      ...(opts.cpus !== undefined ? { cpus: opts.cpus } : {}),
      jit: opts.jit ?? true,
      ...(opts.persist !== undefined ? { persist: opts.persist } : {}),
      ...(opts.bundlePath !== undefined ? { bundlePath: opts.bundlePath } : {}),
      ...(opts.distroPath !== undefined ? { distroPath: opts.distroPath } : {}),
      ...(opts.distroCacheDir !== undefined ? { distroCacheDir: opts.distroCacheDir } : {}),
      ...(opts.artifactBaseUrl !== undefined ? { artifactBaseUrl: opts.artifactBaseUrl } : {}),
      ...(opts.offline !== undefined ? { offline: opts.offline } : {}),
      network: opts.network ?? true,
      ...(opts.swapMiB !== undefined ? { swapMib: opts.swapMiB } : {}),
      ...(opts.swapCacheDir !== undefined ? { swapCacheDir: opts.swapCacheDir } : {}),
    },
  };

  return new NativeRustOsSandbox({
    defaultVfs,
    rawVfs,
    config: rustConfig,
    workDir,
    homeDir: opts.homeDir,
    networkPolicy: opts.networkPolicy,
    commandBus: host.commandBus,
    onAudit: opts.onAudit,
    resolveExtraMounts: () => collectExtraMounts(host, mountPath, workDir, opts),
  });
}
