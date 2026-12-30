import {
  configToNanocellOptions,
  createNanocell,
  ensureSandboxDir,
  loadSandboxState,
  type Nanocell,
  type NanocellConfigFile,
  type NanocellOsConfig,
  type NanocellMountConfig,
  type OsSandboxBackend,
  type PersistedMount,
} from '../index.js';

export function isBrokenPipeError(err: unknown): boolean {
  if (typeof err !== 'object' || err === null) return false;
  const code = (err as { code?: unknown }).code;
  return code === 'EPIPE' || code === 'ERR_STREAM_DESTROYED';
}

export async function readAllStdin(): Promise<Buffer> {
  const chunks: Buffer[] = [];
  for await (const chunk of process.stdin) {
    chunks.push(Buffer.isBuffer(chunk) ? chunk : Buffer.from(chunk as Uint8Array | string));
  }
  return chunks.length === 1 ? chunks[0]! : Buffer.concat(chunks);
}

export function writeStreamChunk(stream: NodeJS.WriteStream, chunk: Uint8Array): boolean {
  if (stream.destroyed || !stream.writable) return false;
  try {
    stream.write(chunk);
    return true;
  } catch (err) {
    if (isBrokenPipeError(err)) return false;
    throw err;
  }
}

export function openPersistedSandbox(
  sandboxName: string,
  opts: {
    noOs?: boolean;
    memMiB?: number;
    osBackend?: OsSandboxBackend;
    config?: NanocellConfigFile;
  } = {}
): { cell: Nanocell; mounts: PersistedMount[] } {
  const paths = ensureSandboxDir(sandboxName);
  const state = loadSandboxState(sandboxName);

  const mountConfigs: NanocellMountConfig[] = state.mounts.map((m) => ({
    hostDir: m.hostDir,
    guestPath: m.guestPath,
    mode: m.mode,
    upperDbFilename: m.mode === 'cow' ? paths.overlayPath(m.id) : undefined,
  }));

  const baseFromCfg = opts.config ? configToNanocellOptions(opts.config) : {};

  let osConfig: NanocellOsConfig | undefined = baseFromCfg.os;
  if (opts.noOs) {
    osConfig = false;
  } else if (opts.memMiB !== undefined || opts.osBackend !== undefined) {
    const existingOs =
      osConfig && typeof osConfig === 'object' && !('exec' in osConfig) ? osConfig : {};
    osConfig = {
      ...existingOs,
      ...(opts.memMiB !== undefined ? { memoryMiB: opts.memMiB } : {}),
      ...(opts.osBackend !== undefined ? { backend: opts.osBackend } : {}),
    };
  }

  const cell = createNanocell({
    ...baseFromCfg,
    sqlite: paths.vfsPath,
    ...(osConfig !== undefined ? { os: osConfig } : {}),
  });
  for (const m of mountConfigs) {
    cell.mount(m);
  }

  return { cell, mounts: state.mounts };
}
