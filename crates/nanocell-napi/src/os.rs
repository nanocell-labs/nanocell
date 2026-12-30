//! N-API v3 bindings for pure-Rust `crates/nanocell-os` (**Wasm-Linux** & **Native OS**).
//!
//! Replaces the legacy JS `@nanocell/runtime-wasm-os` / Node.js JSPI runtime by exposing
//! `WasmOsSandbox` (`@nanocell/unkernel` on Wasmtime 52 + Cranelift JIT + 9P2000.L over
//! `SharedVfs`/`PolicyVfs`) and `NativeOsSandbox` (`bwrap` / `seatbelt`) directly to Node.js.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};

use nanocell_common::os::{
    JitStatsSnapshot, NativeOsConfig, NativeOsDriver, NativeOsDriverSelector, OsCommand, OsError,
    OsErrorKind, OsExecOutput, OsExecRequest, OsFsPolicy, OsSandboxBackendKind, OsSandboxConfig,
    OsSandboxStatus, ResolvedOsBackend,
};
use nanocell_engine::{NetworkPolicy, SharedVfs};
use nanocell_os::{
    NativeOsSandbox, WasmOsSandbox, WasmOsSandboxParams, detect_configured_native_driver,
    detect_os_capabilities, is_wasm_os_compiled as os_is_wasm_os_compiled, resolve_os_backend,
};
use nanocell_vfs::{FsPolicyRule, normalize_path};
use napi::bindgen_prelude::*;
use napi_derive::napi;

use crate::engine::{
    JsChunkTsfn, JsHostCmdTsfn, flush_chunk_batchers, make_batched_chunk_callback,
    make_host_handler,
};
use crate::in_process::{NativeScriptAbortHandle, parse_network_policy_json};
use crate::vfs::{JsFsPolicyRule, NativeVfs, parse_access_level};

const DEFAULT_OS_MAX_OUTPUT_BYTES: usize = 256 * 1024;
const WASM_OS_MAX_VCPUS: u32 = 16;
const WASM_OS_MIN_MEMORY_MIB: u32 = 48;
const WASM_OS_MAX_MEMORY_MIB: u32 = 2048;

fn os_err_to_napi(err: OsError) -> Error {
    let status = match err.kind {
        OsErrorKind::InvalidArg => Status::InvalidArg,
        OsErrorKind::Unavailable | OsErrorKind::Runtime => Status::GenericFailure,
    };
    Error::new(status, format!("[{}] {}", err.code, err.message))
}

/// Pair mapping a guest mount point to its underlying VFS subtree prefix inside the OS Sandbox.
#[napi(object)]
#[derive(Clone)]
pub struct JsOsExtraMount {
    pub guest_path: String,
    pub vfs_prefix: String,
}

/// Optional per-call `PolicyVfs` override passed into [`NativeOsSandboxHandle::exec`].
#[napi(object)]
#[derive(Clone, Default)]
pub struct JsOsFsPolicyOverride {
    pub default_access: Option<String>,
    pub rules: Option<Vec<JsFsPolicyRule>>,
}

/// Execution options for [`NativeOsSandboxHandle::exec`].
#[napi(object, object_to_js = false)]
#[derive(Default)]
pub struct JsOsExecOptions {
    pub args: Option<Vec<String>>,
    pub cwd: Option<String>,
    pub env: Option<BTreeMap<String, String>>,
    pub stdin: Option<Either<Buffer, String>>,
    pub timeout_ms: Option<u32>,
    pub max_output_bytes: Option<u32>,
    pub capture_output: Option<bool>,
    pub atomic: Option<bool>,
    pub rollback_on_non_zero_exit: Option<bool>,
    pub allow_network: Option<bool>,
    pub network_policy_json: Option<String>,
    pub policy_override: Option<JsOsFsPolicyOverride>,
    pub extra_mounts: Option<Vec<JsOsExtraMount>>,
    pub cli_commands: Option<Vec<String>>,
    #[napi(ts_type = "(chunk: Buffer) => void")]
    pub on_stdout_chunk: Option<JsChunkTsfn>,
    #[napi(ts_type = "(chunk: Buffer) => void")]
    pub on_stderr_chunk: Option<JsChunkTsfn>,
    #[napi(
        ts_type = "(req: JsHostCommandRequest) => Promise<JsHostCommandResponse | null | undefined>"
    )]
    pub host_handler: Option<JsHostCmdTsfn>,
}

/// Zero-copy execution result returned by [`NativeOsSandboxHandle::exec`].
#[napi(object)]
pub struct JsOsExecResult {
    pub exit_code: i32,
    pub signal: Option<i32>,
    pub stdout_bytes: Buffer,
    pub stderr_bytes: Buffer,
    pub stdout_truncated: bool,
    pub stderr_truncated: bool,
    pub timed_out: bool,
    pub aborted: bool,
    pub duration_ms: f64,
    pub network_blocked_count: u32,
    pub network_blocked_targets: Vec<String>,
}

impl From<OsExecOutput> for JsOsExecResult {
    fn from(out: OsExecOutput) -> Self {
        Self {
            exit_code: out.exit_code,
            signal: out.signal,
            stdout_bytes: Buffer::from(out.stdout_bytes),
            stderr_bytes: Buffer::from(out.stderr_bytes),
            stdout_truncated: out.stdout_truncated,
            stderr_truncated: out.stderr_truncated,
            timed_out: out.timed_out,
            aborted: out.aborted,
            duration_ms: out.duration_ms,
            network_blocked_count: out.network_blocked_count as u32,
            network_blocked_targets: out.network_blocked_targets,
        }
    }
}

/// Return `true` when the pure-Rust Wasm-Linux (`wasm-os`) backend is compiled into `@nanocell/native`.
#[napi]
pub fn is_wasm_os_compiled() -> bool {
    os_is_wasm_os_compiled()
}

/// Inspect process-wide compiled and host-supported OS Sandbox capabilities as JSON.
#[napi]
pub fn detect_os_capabilities_json() -> String {
    serde_json::to_string(&detect_os_capabilities()).unwrap_or_else(|_| {
        r#"{"backends":[],"nativeDriver":null,"jit":false,"hostShellBridge":[]}"#.to_string()
    })
}

/// Detect an available host native OS sandbox driver (`"bwrap"` on Linux, `"seatbelt"` on macOS).
#[napi]
pub fn detect_native_os_driver(
    driver: Option<String>,
    bwrap_binary: Option<String>,
    seatbelt_binary: Option<String>,
) -> Result<Option<String>> {
    let selector = match driver.as_deref().map(str::trim) {
        None | Some("") | Some("auto") => NativeOsDriverSelector::Auto,
        Some("bwrap") => NativeOsDriverSelector::Bwrap,
        Some("seatbelt") => NativeOsDriverSelector::Seatbelt,
        Some(other) => {
            return Err(Error::new(
                Status::InvalidArg,
                format!(
                    "Invalid native OS driver '{other}' (expected 'auto' | 'bwrap' | 'seatbelt')"
                ),
            ));
        }
    };
    let cfg = NativeOsConfig {
        driver: selector,
        bwrap_binary: bwrap_binary
            .filter(|s| !s.trim().is_empty())
            .map(Into::into),
        seatbelt_binary: seatbelt_binary
            .filter(|s| !s.trim().is_empty())
            .map(Into::into),
        ..NativeOsConfig::default()
    };
    Ok(detect_configured_native_driver(&cfg).map(|d| d.as_str().to_string()))
}

/// Resolve an OS Sandbox backend selector (`"wasm-os"` | `"native"` | `"auto"`) to a usable
/// concrete backend name (`"wasm-os"` | `"native"`) or `null` when unavailable.
#[napi]
pub fn resolve_os_backend_name(
    backend: Option<String>,
    native_config_json: Option<String>,
) -> Result<Option<String>> {
    let kind = match backend.as_deref().map(str::trim) {
        None | Some("") | Some("wasm-os") => OsSandboxBackendKind::WasmOs,
        Some("native") => OsSandboxBackendKind::Native,
        Some("auto") => OsSandboxBackendKind::Auto,
        Some(other) => {
            return Err(Error::new(
                Status::InvalidArg,
                format!(
                    "Invalid OS Sandbox backend '{other}' (expected 'wasm-os' | 'native' | 'auto')"
                ),
            ));
        }
    };
    let native_cfg: NativeOsConfig = match native_config_json.as_deref() {
        Some(raw) if !raw.trim().is_empty() => serde_json::from_str(raw).map_err(|e| {
            Error::new(Status::InvalidArg, format!("Invalid nativeConfigJson: {e}"))
        })?,
        _ => NativeOsConfig::default(),
    };
    Ok(resolve_os_backend(kind, &native_cfg).map(|b| b.as_str().to_string()))
}

struct NativeOsSandboxInner {
    config: OsSandboxConfig,
    resolved_backend: ResolvedOsBackend,
    native_driver: Option<NativeOsDriver>,
    mount_path: String,
    work_dir: String,
    home_dir: Option<String>,
    default_vfs: SharedVfs,
    raw_vfs: SharedVfs,
    default_network_policy: RwLock<Arc<NetworkPolicy>>,
    wasm_slot: Mutex<Option<Arc<WasmOsSandbox>>>,
    native_slot: Mutex<Option<NativeOsSandbox>>,
    native_booted: AtomicBool,
    active_aborts: Mutex<BTreeMap<u64, Arc<AtomicBool>>>,
    next_abort_id: AtomicU64,
}

impl NativeOsSandboxInner {
    fn status(&self) -> OsSandboxStatus {
        match self.resolved_backend {
            ResolvedOsBackend::WasmOs => {
                let live = self.wasm_slot.lock().ok().and_then(|g| g.clone());
                let (booted, distro, jit) = match live {
                    Some(sb) => (sb.is_booted(), sb.distro().to_string(), sb.jit_stats()),
                    None => (
                        false,
                        self.config.wasm_os.effective_distro(),
                        JitStatsSnapshot {
                            enabled: self.config.wasm_os.jit,
                            ..JitStatsSnapshot::default()
                        },
                    ),
                };
                OsSandboxStatus {
                    enabled: true,
                    available: true,
                    backend: Some(ResolvedOsBackend::WasmOs),
                    driver: None,
                    booted,
                    distro: Some(distro),
                    jit: Some(jit),
                }
            }
            ResolvedOsBackend::Native => OsSandboxStatus {
                enabled: true,
                available: true,
                backend: Some(ResolvedOsBackend::Native),
                driver: self.native_driver,
                booted: self.native_booted.load(Ordering::Acquire),
                distro: None,
                jit: None,
            },
        }
    }

    fn is_booted(&self) -> bool {
        match self.resolved_backend {
            ResolvedOsBackend::WasmOs => self
                .wasm_slot
                .lock()
                .ok()
                .and_then(|g| g.as_ref().map(|sb| sb.is_booted()))
                .unwrap_or(false),
            ResolvedOsBackend::Native => self.native_booted.load(Ordering::Acquire),
        }
    }

    fn ensure_wasm_sandbox(
        &self,
        extra_mounts: Vec<(String, String)>,
        runtime_handle: tokio::runtime::Handle,
    ) -> Result<Arc<WasmOsSandbox>> {
        let mut slot = self
            .wasm_slot
            .lock()
            .map_err(|_| Error::new(Status::GenericFailure, "OS Sandbox wasm slot poisoned"))?;
        if let Some(existing) = slot.as_ref() {
            return Ok(Arc::clone(existing));
        }
        let default_net = self
            .default_network_policy
            .read()
            .map(|g| Arc::clone(&g))
            .unwrap_or_else(|_| Arc::new(NetworkPolicy::default()));
        let sandbox = Arc::new(
            WasmOsSandbox::new(WasmOsSandboxParams {
                config: self.config.wasm_os.clone(),
                mount_path: self.mount_path.clone(),
                vfs_base_prefix: self.work_dir.clone(),
                home_dir: (self.mount_path == self.work_dir)
                    .then(|| self.home_dir.clone())
                    .flatten(),
                extra_mounts,
                default_vfs: Arc::clone(&self.default_vfs),
                default_network_policy: default_net,
                cache_dir: self.config.cache_dir.clone(),
                data_dir: self.config.data_dir.clone(),
                runtime_handle,
            })
            .map_err(os_err_to_napi)?,
        );
        *slot = Some(Arc::clone(&sandbox));
        Ok(sandbox)
    }

    fn abort_in_flight(&self) {
        let flags: Vec<Arc<AtomicBool>> = self
            .active_aborts
            .lock()
            .map(|g| g.values().cloned().collect())
            .unwrap_or_default();
        for flag in flags {
            flag.store(true, Ordering::SeqCst);
        }
    }
}

fn convert_extra_mounts(mounts: Option<Vec<JsOsExtraMount>>) -> Vec<(String, String)> {
    mounts
        .unwrap_or_default()
        .into_iter()
        .map(|m| (m.guest_path, m.vfs_prefix))
        .collect()
}

fn parse_fs_policy(override_opt: Option<JsOsFsPolicyOverride>) -> Result<OsFsPolicy> {
    let Some(ov) = override_opt else {
        return Ok(OsFsPolicy::default());
    };
    let default_access = match ov.default_access.as_deref() {
        Some(raw) => parse_access_level(raw)?,
        None => nanocell_vfs::FsAccessLevel::Rw,
    };
    let mut rules = Vec::new();
    for r in ov.rules.unwrap_or_default() {
        rules.push(FsPolicyRule {
            prefix: r.prefix,
            access: parse_access_level(&r.access)?,
        });
    }
    Ok(OsFsPolicy {
        default_access,
        rules,
    })
}

/// Pure-Rust OS Sandbox handle (`WasmOsSandbox` / `NativeOsSandbox`) exposed via N-API v3.
#[napi]
pub struct NativeOsSandboxHandle {
    inner: Arc<NativeOsSandboxInner>,
}

#[napi]
impl NativeOsSandboxHandle {
    /// Construct a lazy pure-Rust OS Sandbox bound to `default_vfs` (policy-enforced) and `raw_vfs`.
    #[napi(constructor)]
    pub fn new(
        default_vfs: &NativeVfs,
        raw_vfs: &NativeVfs,
        config_json: String,
        work_dir: String,
        home_dir: Option<String>,
        network_policy_json: Option<String>,
    ) -> Result<Self> {
        let config: OsSandboxConfig = serde_json::from_str(&config_json).map_err(|e| {
            Error::new(
                Status::InvalidArg,
                format!("Invalid OsSandboxConfig JSON: {e}"),
            )
        })?;
        if !config.enabled {
            return Err(Error::new(
                Status::InvalidArg,
                "Cannot construct NativeOsSandboxHandle with enabled=false",
            ));
        }

        let norm_work_dir = normalize_path(&work_dir).map_err(|e| {
            Error::new(
                Status::InvalidArg,
                format!("Invalid workDir '{work_dir}': {e}"),
            )
        })?;
        let mount_path = match config.mount_path.as_deref() {
            Some(p) => normalize_path(p).map_err(|e| {
                Error::new(
                    Status::InvalidArg,
                    format!("Invalid os.mountPath '{p}': {e}"),
                )
            })?,
            None => norm_work_dir.clone(),
        };
        let norm_home_dir = match home_dir.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            Some(h) => Some(normalize_path(h).map_err(|e| {
                Error::new(Status::InvalidArg, format!("Invalid homeDir '{h}': {e}"))
            })?),
            None => None,
        };

        let resolved_backend = resolve_os_backend(config.backend, &config.native).ok_or_else(|| {
            Error::new(
                Status::GenericFailure,
                format!(
                    "[OS_SANDBOX_UNAVAILABLE] requested OS Sandbox backend '{}' is unavailable on this host",
                    config.backend.as_str()
                ),
            )
        })?;
        let native_driver = if resolved_backend == ResolvedOsBackend::Native {
            detect_configured_native_driver(&config.native)
        } else {
            None
        };

        match resolved_backend {
            ResolvedOsBackend::WasmOs => {
                if mount_path == "/" {
                    return Err(Error::new(
                        Status::InvalidArg,
                        "os.mountPath cannot be '/' for wasm-os backend",
                    ));
                }
                if let Some(cpus) = config.wasm_os.cpus
                    && !(1..=WASM_OS_MAX_VCPUS).contains(&cpus)
                {
                    return Err(Error::new(
                        Status::InvalidArg,
                        format!("os.wasmOs.cpus must be in 1..={WASM_OS_MAX_VCPUS}, got {cpus}"),
                    ));
                }
                if let Some(mem) = config.wasm_os.memory_mib
                    && !(WASM_OS_MIN_MEMORY_MIB..=WASM_OS_MAX_MEMORY_MIB).contains(&mem)
                {
                    return Err(Error::new(
                        Status::InvalidArg,
                        format!(
                            "os.wasmOs.memoryMib must be in {WASM_OS_MIN_MEMORY_MIB}..={WASM_OS_MAX_MEMORY_MIB}, got {mem}"
                        ),
                    ));
                }
                let _ = config
                    .wasm_os
                    .effective_swap_mib()
                    .map_err(os_err_to_napi)?;
            }
            ResolvedOsBackend::Native => {
                if let Some(ref host_dir) = config.native.host_work_dir
                    && host_dir.as_os_str().to_string_lossy().trim().is_empty()
                {
                    return Err(Error::new(
                        Status::InvalidArg,
                        "os.native.hostWorkDir cannot be empty",
                    ));
                }
            }
        }

        let default_net = parse_network_policy_json(network_policy_json.as_deref())?
            .unwrap_or_else(|| Arc::new(NetworkPolicy::from_legacy_allow(config.wasm_os.network)));

        Ok(Self {
            inner: Arc::new(NativeOsSandboxInner {
                config,
                resolved_backend,
                native_driver,
                mount_path,
                work_dir: norm_work_dir,
                home_dir: norm_home_dir,
                default_vfs: default_vfs.shared(),
                raw_vfs: raw_vfs.shared(),
                default_network_policy: RwLock::new(default_net),
                wasm_slot: Mutex::new(None),
                native_slot: Mutex::new(None),
                native_booted: AtomicBool::new(false),
                active_aborts: Mutex::new(BTreeMap::new()),
                next_abort_id: AtomicU64::new(1),
            }),
        })
    }

    #[napi]
    pub fn is_booted(&self) -> bool {
        self.inner.is_booted()
    }

    #[napi]
    pub fn status_json(&self) -> String {
        serde_json::to_string(&self.inner.status()).unwrap_or_else(|_| "{}".to_string())
    }

    /// Update the live default [`NetworkPolicy`] applied to subsequent guest connections.
    #[napi]
    pub fn set_network_policy(
        &self,
        network_policy_json: Option<String>,
        allow_network: Option<bool>,
    ) -> Result<()> {
        let policy =
            parse_network_policy_json(network_policy_json.as_deref())?.unwrap_or_else(|| {
                Arc::new(NetworkPolicy::from_legacy_allow(
                    allow_network.unwrap_or(self.inner.config.wasm_os.network),
                ))
            });
        if let Ok(mut guard) = self.inner.default_network_policy.write() {
            *guard = Arc::clone(&policy);
        }
        if let Ok(slot) = self.inner.wasm_slot.lock()
            && let Some(sb) = slot.as_ref()
        {
            sb.set_default_network_policy(policy);
        }
        Ok(())
    }

    /// Synchronize extra 9P mounts into a booted `wasm-os` VM without restarting.
    #[napi]
    pub fn sync_extra_mounts(&self, extra_mounts: Vec<JsOsExtraMount>) -> Result<()> {
        let pairs = convert_extra_mounts(Some(extra_mounts));
        let sb = self.inner.wasm_slot.lock().ok().and_then(|g| g.clone());
        if let Some(sb) = sb {
            sb.sync_extra_mounts(pairs).map_err(os_err_to_napi)?;
        }
        Ok(())
    }

    /// Lazily boot the OS Sandbox off the Tokio worker threads and return status JSON.
    #[napi]
    pub async fn boot(&self, extra_mounts: Option<Vec<JsOsExtraMount>>) -> Result<String> {
        let inner = Arc::clone(&self.inner);
        let pairs = convert_extra_mounts(extra_mounts);
        let rt_handle = tokio::runtime::Handle::current();

        let status = tokio::task::spawn_blocking(move || -> Result<OsSandboxStatus> {
            match inner.resolved_backend {
                ResolvedOsBackend::WasmOs => {
                    let sb = inner.ensure_wasm_sandbox(pairs.clone(), rt_handle)?;
                    let _ = sb.sync_extra_mounts(pairs);
                    sb.boot().map_err(os_err_to_napi)?;
                }
                ResolvedOsBackend::Native => {
                    let mut slot = inner.native_slot.lock().map_err(|_| {
                        Error::new(Status::GenericFailure, "OS Sandbox native slot poisoned")
                    })?;
                    if slot.is_none() {
                        *slot = Some(
                            NativeOsSandbox::new(
                                &inner.mount_path,
                                &inner.work_dir,
                                inner.config.native.clone(),
                            )
                            .map_err(os_err_to_napi)?,
                        );
                    }
                    if let Some(sb) = slot.as_mut() {
                        sb.boot().map_err(os_err_to_napi)?;
                        inner.native_booted.store(sb.booted(), Ordering::Release);
                    }
                }
            }
            Ok(inner.status())
        })
        .await
        .map_err(|e| Error::new(Status::GenericFailure, format!("OS boot join error: {e}")))??;

        Ok(serde_json::to_string(&status).unwrap_or_else(|_| "{}".to_string()))
    }

    /// Pre-download and AOT-compile kernel/distro artifacts without booting the VM.
    #[napi]
    pub async fn warmup(&self, extra_mounts: Option<Vec<JsOsExtraMount>>) -> Result<String> {
        let inner = Arc::clone(&self.inner);
        let pairs = convert_extra_mounts(extra_mounts);
        let rt_handle = tokio::runtime::Handle::current();

        let status = tokio::task::spawn_blocking(move || -> Result<OsSandboxStatus> {
            if inner.resolved_backend == ResolvedOsBackend::WasmOs {
                let sb = inner.ensure_wasm_sandbox(pairs, rt_handle)?;
                sb.warmup().map_err(os_err_to_napi)?;
            }
            Ok(inner.status())
        })
        .await
        .map_err(|e| Error::new(Status::GenericFailure, format!("OS warmup join error: {e}")))??;

        Ok(serde_json::to_string(&status).unwrap_or_else(|_| "{}".to_string()))
    }

    /// Abort any in-flight executions and stop the OS Sandbox cleanly.
    #[napi]
    pub async fn stop(&self) -> Result<String> {
        let inner = Arc::clone(&self.inner);
        let status = tokio::task::spawn_blocking(move || -> Result<OsSandboxStatus> {
            inner.abort_in_flight();
            if let Ok(slot) = inner.wasm_slot.lock()
                && let Some(sb) = slot.clone()
            {
                drop(slot);
                sb.stop().map_err(os_err_to_napi)?;
            }
            if let Ok(mut slot) = inner.native_slot.lock()
                && let Some(sb) = slot.as_mut()
            {
                sb.stop();
                inner.native_booted.store(false, Ordering::Release);
            }
            Ok(inner.status())
        })
        .await
        .map_err(|e| Error::new(Status::GenericFailure, format!("OS stop join error: {e}")))??;

        Ok(serde_json::to_string(&status).unwrap_or_else(|_| "{}".to_string()))
    }

    /// Execute a shell script or explicit argv vector inside the OS Sandbox off Tokio workers.
    #[napi]
    pub async fn exec(
        &self,
        command_or_argv: Either<String, Vec<String>>,
        opts: Option<JsOsExecOptions>,
        exec_vfs: Option<&NativeVfs>,
        abort_handle: Option<&NativeScriptAbortHandle>,
    ) -> Result<JsOsExecResult> {
        let opts = opts.unwrap_or_default();
        let command = match command_or_argv {
            Either::A(script) => {
                if let Some(args) = opts.args
                    && !args.is_empty()
                {
                    OsCommand::ShellWithArgs { script, args }
                } else {
                    OsCommand::Shell(script)
                }
            }
            Either::B(argv) => {
                if argv.is_empty() {
                    return Err(Error::new(
                        Status::InvalidArg,
                        "OS Sandbox argv must not be empty",
                    ));
                }
                OsCommand::Argv(argv)
            }
        };

        let stdin = match opts.stdin {
            Some(Either::A(buf)) => buf.as_ref().to_vec(),
            Some(Either::B(s)) => s.into_bytes(),
            None => Vec::new(),
        };

        let fs_policy = parse_fs_policy(opts.policy_override)?;
        let default_net = self
            .inner
            .default_network_policy
            .read()
            .map(|g| Arc::clone(&g))
            .unwrap_or_else(|_| {
                Arc::new(NetworkPolicy::from_legacy_allow(
                    self.inner.config.wasm_os.network,
                ))
            });
        let network_policy = match parse_network_policy_json(opts.network_policy_json.as_deref())? {
            Some(explicit) => explicit,
            None => match opts.allow_network {
                Some(false) => Arc::new(NetworkPolicy::from_legacy_allow(false)),
                Some(true) => {
                    if default_net.allow_network {
                        default_net
                    } else {
                        Arc::new(NetworkPolicy::from_legacy_allow(true))
                    }
                }
                None => default_net,
            },
        };

        let (stdout_cb, stdout_batcher) = make_batched_chunk_callback(opts.on_stdout_chunk);
        let (stderr_cb, stderr_batcher) = make_batched_chunk_callback(opts.on_stderr_chunk);
        let cli_handler = make_host_handler(opts.host_handler);
        let extra_mounts = convert_extra_mounts(opts.extra_mounts);

        let abort_flag = abort_handle
            .map(|h| h.inner().flag())
            .unwrap_or_else(|| Arc::new(AtomicBool::new(false)));

        let req = OsExecRequest {
            command,
            cwd: opts.cwd,
            env: opts.env.unwrap_or_default(),
            stdin,
            timeout_ms: opts.timeout_ms.map(u64::from),
            max_output_bytes: opts
                .max_output_bytes
                .map(|v| v as usize)
                .unwrap_or(DEFAULT_OS_MAX_OUTPUT_BYTES),
            capture_output: opts.capture_output.unwrap_or(true),
            atomic: opts.atomic.unwrap_or(false),
            rollback_on_non_zero_exit: opts.rollback_on_non_zero_exit.unwrap_or(false),
            fs_policy,
            network_policy,
            abort_flag: Some(Arc::clone(&abort_flag)),
            on_stdout_chunk: stdout_cb,
            on_stderr_chunk: stderr_cb,
            cli_handler,
            cli_commands: opts.cli_commands.unwrap_or_default(),
        };

        let target_vfs = exec_vfs
            .map(NativeVfs::shared)
            .unwrap_or_else(|| Arc::clone(&self.inner.default_vfs));
        let inner = Arc::clone(&self.inner);
        let rt_handle = tokio::runtime::Handle::current();

        let output = tokio::task::spawn_blocking(move || -> Result<OsExecOutput> {
            let abort_id = inner.next_abort_id.fetch_add(1, Ordering::Relaxed);
            if let Ok(mut map) = inner.active_aborts.lock() {
                map.insert(abort_id, abort_flag);
            }
            struct AbortGuard<'a> {
                inner: &'a NativeOsSandboxInner,
                id: u64,
            }
            impl Drop for AbortGuard<'_> {
                fn drop(&mut self) {
                    if let Ok(mut map) = self.inner.active_aborts.lock() {
                        map.remove(&self.id);
                    }
                }
            }
            let _guard = AbortGuard {
                inner: &inner,
                id: abort_id,
            };

            match inner.resolved_backend {
                ResolvedOsBackend::WasmOs => {
                    let sb = inner.ensure_wasm_sandbox(extra_mounts.clone(), rt_handle)?;
                    let _ = sb.sync_extra_mounts(extra_mounts);
                    sb.exec(req, Some(target_vfs)).map_err(os_err_to_napi)
                }
                ResolvedOsBackend::Native => {
                    let mut slot = inner.native_slot.lock().map_err(|_| {
                        Error::new(Status::GenericFailure, "OS Sandbox native slot poisoned")
                    })?;
                    if slot.is_none() {
                        *slot = Some(
                            NativeOsSandbox::new(
                                &inner.mount_path,
                                &inner.work_dir,
                                inner.config.native.clone(),
                            )
                            .map_err(os_err_to_napi)?,
                        );
                    }
                    let Some(sb) = slot.as_mut() else {
                        return Err(Error::new(
                            Status::GenericFailure,
                            "OS Sandbox native backend failed to initialize",
                        ));
                    };
                    let res = sb.exec(&target_vfs, &inner.raw_vfs, req);
                    inner.native_booted.store(sb.booted(), Ordering::Release);
                    res.map_err(os_err_to_napi)
                }
            }
        })
        .await
        .map_err(|e| Error::new(Status::GenericFailure, format!("OS exec join error: {e}")))??;

        flush_chunk_batchers([stdout_batcher, stderr_batcher], output.aborted).await;

        Ok(output.into())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolve_os_backend_name_validates_inputs() {
        assert_eq!(
            resolve_os_backend_name(Some("wasm-os".to_string()), None)
                .ok()
                .flatten()
                .as_deref(),
            if os_is_wasm_os_compiled() {
                Some("wasm-os")
            } else {
                None
            }
        );
        assert!(resolve_os_backend_name(Some("bogus".to_string()), None).is_err());
        assert!(detect_native_os_driver(Some("bogus".to_string()), None, None).is_err());
    }

    #[test]
    fn detect_os_capabilities_json_is_valid_json() {
        let raw = detect_os_capabilities_json();
        let parsed: serde_json::Value = serde_json::from_str(&raw).expect("valid json");
        assert!(parsed.get("backends").and_then(|v| v.as_array()).is_some());
    }
}
