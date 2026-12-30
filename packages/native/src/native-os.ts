import {
  HostAbortedError,
  HostTimeoutError,
  type AuditSink,
  type HostCommandBus,
  type PolicyVfsOptions,
} from '@nanocell/wasi-host';
import {
  loadNativeBinding,
  type JsHostCommandRequest,
  type JsHostCommandResponse,
  type JsOsExecOptions,
  type JsOsExtraMount,
  type JsOsFsPolicyOverride,
  type NativeOsSandboxHandleBinding,
} from './binding.js';
import type { NativeVfsAdapter } from './native-vfs.js';

const textDecoder = new TextDecoder();

export type RustOsBackendSelector = 'wasm-os' | 'native' | 'auto';
export type RustResolvedOsBackend = 'wasm-os' | 'native';
export type RustNativeOsDriver = 'bwrap' | 'seatbelt';

export interface JitStatsSnapshot {
  readonly enabled: boolean;
  readonly compiled: number;
  readonly live: number;
  readonly maxLive: number;
  readonly freed: number;
  readonly failed: number;
  readonly compileMs: number;
  readonly tier0Compiled?: number;
  readonly tier1Upgraded?: number;
  readonly cacheHits?: number;
  readonly diskCacheHits?: number;
}

export interface OsSandboxStatus {
  readonly enabled: boolean;
  readonly available: boolean;
  readonly backend?: RustResolvedOsBackend;
  readonly driver?: RustNativeOsDriver;
  readonly booted: boolean;
  readonly distro?: string;
  readonly jit?: JitStatsSnapshot;
}

export interface OsCapabilitiesInfo {
  readonly backends: readonly string[];
  readonly nativeDriver: string | null;
  readonly jit: boolean;
  readonly hostShellBridge: readonly string[];
}

export interface RustWasmOsConfig {
  distro?: string;
  memoryMib?: number;
  cpus?: number;
  jit?: boolean;
  persist?: boolean | string;
  bundlePath?: string;
  distroPath?: string;
  distroCacheDir?: string;
  artifactBaseUrl?: string;
  offline?: boolean;
  network?: boolean;
  swapMib?: number;
  swapCacheDir?: string;
}

export interface RustNativeOsConfig {
  driver?: 'auto' | 'bwrap' | 'seatbelt';
  hostWorkDir?: string;
  network?: boolean;
  extraReadOnlyPaths?: string[];
  extraWritablePaths?: string[];
  denyPaths?: string[];
  bwrapBinary?: string;
  seatbeltBinary?: string;
}

export interface RustOsSandboxConfig {
  enabled?: boolean;
  backend?: RustOsBackendSelector;
  mountPath?: string;
  cacheDir?: string;
  dataDir?: string;
  wasmOs?: RustWasmOsConfig;
  native?: RustNativeOsConfig;
}

export interface RustOsExecOptions {
  args?: readonly string[];
  cwd?: string;
  env?: Record<string, string>;
  stdin?: Uint8Array | string;
  timeoutMs?: number;
  signal?: AbortSignal;
  maxOutputBytes?: number;
  captureOutput?: boolean;
  atomic?: boolean;
  rollbackOnNonZeroExit?: boolean;
  policyOverride?: PolicyVfsOptions;
  allowNetwork?: boolean;
  networkPolicy?: Record<string, unknown>;
  onStdoutChunk?: (chunk: Uint8Array) => void;
  onStderrChunk?: (chunk: Uint8Array) => void;
}

export interface RustOsExecResult {
  readonly exitCode: number;
  readonly signal: number | null;
  readonly stdout: string;
  readonly stderr: string;
  readonly stdoutBytes: Buffer;
  readonly stderrBytes: Buffer;
  readonly stdoutTruncated: boolean;
  readonly stderrTruncated: boolean;
  readonly durationMs: number;
  readonly networkBlockedCount: number;
  readonly networkBlockedTargets: readonly string[];
}

export interface NativeRustOsSandboxInit {
  readonly defaultVfs: NativeVfsAdapter;
  readonly rawVfs: NativeVfsAdapter;
  readonly config: RustOsSandboxConfig;
  readonly workDir: string;
  readonly homeDir?: string;
  readonly networkPolicy?: Record<string, unknown>;
  readonly commandBus?: HostCommandBus;
  readonly onAudit?: AuditSink;
  readonly resolveExtraMounts?: () => readonly JsOsExtraMount[];
}

function toZeroCopyBuffer(data: Uint8Array | string): Buffer | string {
  if (typeof data === 'string') return data;
  if (Buffer.isBuffer(data)) return data;
  return Buffer.from(data.buffer, data.byteOffset, data.byteLength);
}

/** Return `true` when the pure-Rust Wasm-Linux (`wasm-os`) backend is compiled into `@nanocell/native`. */
export function isWasmOsCompiled(): boolean {
  return loadNativeBinding().isWasmOsCompiled();
}

/** Return compiled & host-supported OS Sandbox capabilities from Rust `nanocell-os`. */
export function detectOsCapabilities(): OsCapabilitiesInfo {
  return JSON.parse(loadNativeBinding().detectOsCapabilitiesJson()) as OsCapabilitiesInfo;
}

/** Detect an available host native OS sandbox driver (`'bwrap'` on Linux, `'seatbelt'` on macOS). */
export function detectNativeOsDriver(
  driver?: 'auto' | 'bwrap' | 'seatbelt',
  opts?: { bwrapBinary?: string; seatbeltBinary?: string }
): RustNativeOsDriver | null {
  const res = loadNativeBinding().detectNativeOsDriver(
    driver,
    opts?.bwrapBinary,
    opts?.seatbeltBinary
  );
  return res === 'bwrap' || res === 'seatbelt' ? res : null;
}

/** Resolve a requested OS Sandbox backend selector via Rust `nanocell-os`. */
export function resolveNativeOsBackend(
  backend: RustOsBackendSelector = 'wasm-os',
  nativeConfig?: RustNativeOsConfig
): RustResolvedOsBackend | null {
  const res = loadNativeBinding().resolveOsBackendName(
    backend,
    nativeConfig ? JSON.stringify(nativeConfig) : undefined
  );
  return res === 'wasm-os' || res === 'native' ? res : null;
}

function policyToJsOverride(policy?: PolicyVfsOptions): JsOsFsPolicyOverride | undefined {
  if (!policy) return undefined;
  return {
    defaultAccess: policy.defaultAccess,
    rules: policy.rules?.map((r) => ({ prefix: r.prefix, access: r.access })),
  };
}

/**
 * Pure-Rust OS Sandbox runtime adapter backed by `crates/nanocell-os` over N-API v3.
 * Supports both portable Wasm-Linux (`@nanocell/unkernel` on Wasmtime 52 with Cranelift JIT,
 * requiring zero Node.js JSPI) and native OS drivers (`bwrap` / `seatbelt`).
 */
export class NativeRustOsSandbox {
  readonly native: NativeOsSandboxHandleBinding;
  private readonly rawVfs: NativeVfsAdapter;
  private readonly commandBus?: HostCommandBus;
  private readonly onAudit?: AuditSink;
  private readonly resolveExtraMounts?: () => readonly JsOsExtraMount[];

  constructor(init: NativeRustOsSandboxInit) {
    const binding = loadNativeBinding();
    this.rawVfs = init.rawVfs;
    this.commandBus = init.commandBus;
    this.onAudit = init.onAudit;
    this.resolveExtraMounts = init.resolveExtraMounts;

    const normalizedConfig: RustOsSandboxConfig = {
      enabled: init.config.enabled ?? true,
      backend: init.config.backend ?? 'wasm-os',
      ...(init.config.mountPath !== undefined ? { mountPath: init.config.mountPath } : {}),
      ...(init.config.cacheDir !== undefined ? { cacheDir: init.config.cacheDir } : {}),
      ...(init.config.dataDir !== undefined ? { dataDir: init.config.dataDir } : {}),
      ...(init.config.wasmOs !== undefined ? { wasmOs: init.config.wasmOs } : {}),
      ...(init.config.native !== undefined ? { native: init.config.native } : {}),
    };

    this.native = new binding.NativeOsSandboxHandle(
      init.defaultVfs.native,
      init.rawVfs.native,
      JSON.stringify(normalizedConfig),
      init.workDir,
      init.homeDir,
      init.networkPolicy ? JSON.stringify(init.networkPolicy) : undefined
    );
  }

  get booted(): boolean {
    return this.native.isBooted();
  }

  status(): OsSandboxStatus {
    return JSON.parse(this.native.statusJson()) as OsSandboxStatus;
  }

  setNetworkPolicy(networkPolicy?: Record<string, unknown>, allowNetwork?: boolean): void {
    this.native.setNetworkPolicy(
      networkPolicy ? JSON.stringify(networkPolicy) : undefined,
      allowNetwork
    );
  }

  syncExtraMounts(extraMounts: readonly JsOsExtraMount[]): void {
    this.native.syncExtraMounts([...extraMounts]);
  }

  async boot(): Promise<OsSandboxStatus> {
    const mounts = this.resolveExtraMounts?.();
    const raw = await this.native.boot(mounts ? [...mounts] : undefined);
    return JSON.parse(raw) as OsSandboxStatus;
  }

  async warmup(): Promise<OsSandboxStatus> {
    const mounts = this.resolveExtraMounts?.();
    const raw = await this.native.warmup(mounts ? [...mounts] : undefined);
    return JSON.parse(raw) as OsSandboxStatus;
  }

  async stop(): Promise<void> {
    await this.native.stop();
  }

  async exec(
    commandOrArgv: string | readonly [string, ...string[]],
    opts: RustOsExecOptions = {}
  ): Promise<RustOsExecResult> {
    if (opts.signal?.aborted) {
      throw new HostAbortedError(opts.signal.reason);
    }

    const binding = loadNativeBinding();
    const abortHandle = opts.signal ? new binding.NativeScriptAbortHandle() : undefined;
    let onAbort: (() => void) | undefined;
    if (opts.signal && abortHandle) {
      onAbort = () => abortHandle.abort();
      opts.signal.addEventListener('abort', onAbort, { once: true });
    }

    const auditArgs =
      typeof commandOrArgv === 'string' ? ['sh', '-c', commandOrArgv] : [...commandOrArgv];
    this.onAudit?.({
      ts: Date.now(),
      kind: 'exec.start',
      component: 'os-sandbox',
      args: auditArgs,
    });

    const commandBus = this.commandBus;
    const cliCommands = commandBus ? commandBus.list() : [];
    const hostHandler =
      commandBus && cliCommands.length > 0
        ? async (req: JsHostCommandRequest): Promise<JsHostCommandResponse | null> => {
            if (!commandBus.has(req.command)) {
              return null;
            }
            const resp = await commandBus.dispatch({
              command: req.command,
              args: req.args,
              env: req.env,
              cwd: req.cwd,
              stdin: req.stdin,
            });
            if (!resp) return null;
            return {
              exitCode: resp.exitCode,
              stdout:
                resp.stdout === undefined ? undefined : toZeroCopyBuffer(resp.stdout),
              stderr:
                resp.stderr === undefined ? undefined : toZeroCopyBuffer(resp.stderr),
            };
          }
        : undefined;

    const scopedVfs = opts.policyOverride
      ? this.rawVfs.withPolicy(opts.policyOverride, (ev) => {
          this.onAudit?.(ev);
          opts.policyOverride?.onAudit?.(ev);
        })
      : undefined;

    const extraMounts = this.resolveExtraMounts?.();
    const jsOpts: JsOsExecOptions = {
      args: opts.args && opts.args.length > 0 ? [...opts.args] : undefined,
      cwd: opts.cwd,
      env: opts.env,
      stdin: opts.stdin !== undefined ? toZeroCopyBuffer(opts.stdin) : undefined,
      timeoutMs: opts.timeoutMs,
      maxOutputBytes: opts.maxOutputBytes,
      captureOutput: opts.captureOutput,
      atomic: opts.atomic,
      rollbackOnNonZeroExit: opts.rollbackOnNonZeroExit,
      allowNetwork: opts.allowNetwork,
      networkPolicyJson: opts.networkPolicy ? JSON.stringify(opts.networkPolicy) : undefined,
      policyOverride: policyToJsOverride(opts.policyOverride),
      extraMounts: extraMounts ? [...extraMounts] : undefined,
      cliCommands: cliCommands.length > 0 ? cliCommands : undefined,
      onStdoutChunk: opts.onStdoutChunk ? (chunk: Buffer) => opts.onStdoutChunk!(chunk) : undefined,
      onStderrChunk: opts.onStderrChunk ? (chunk: Buffer) => opts.onStderrChunk!(chunk) : undefined,
      hostHandler,
    };

    try {
      const cmdInput = typeof commandOrArgv === 'string' ? commandOrArgv : [...commandOrArgv];
      const raw = await this.native.exec(cmdInput, jsOpts, scopedVfs?.native, abortHandle);

      if (raw.aborted || opts.signal?.aborted) {
        this.onAudit?.({ ts: Date.now(), kind: 'exec.abort', component: 'os-sandbox' });
        throw new HostAbortedError(opts.signal?.reason);
      }
      if (raw.timedOut) {
        const ms = opts.timeoutMs ?? 0;
        this.onAudit?.({
          ts: Date.now(),
          kind: 'exec.timeout',
          component: 'os-sandbox',
          timeoutMs: ms,
        });
        throw new HostTimeoutError(ms);
      }

      this.onAudit?.({
        ts: Date.now(),
        kind: 'exec.end',
        component: 'os-sandbox',
        exitCode: raw.exitCode,
        durationMs: raw.durationMs,
      });

      const stdout = raw.stdoutBytes.byteLength === 0 ? '' : textDecoder.decode(raw.stdoutBytes);
      const stderr = raw.stderrBytes.byteLength === 0 ? '' : textDecoder.decode(raw.stderrBytes);

      return {
        exitCode: raw.exitCode,
        signal: raw.signal ?? null,
        stdout,
        stderr,
        stdoutBytes: raw.stdoutBytes,
        stderrBytes: raw.stderrBytes,
        stdoutTruncated: raw.stdoutTruncated,
        stderrTruncated: raw.stderrTruncated,
        durationMs: raw.durationMs,
        networkBlockedCount: raw.networkBlockedCount,
        networkBlockedTargets: raw.networkBlockedTargets,
      };
    } finally {
      if (opts.signal && onAbort) {
        opts.signal.removeEventListener('abort', onAbort);
      }
    }
  }
}
