//! N-API v3 bindings for Rust `nanocell_core::WitPtcRegistry` (WASI 0.3 typed WIT PTC tools).
//!
//! Exposes zero-JS-crossing execution of WIT-exporting WASI 0.3 components (such as
//! `@nanocell/toolbox-office` and `@nanocell/toolbox-typst`) directly inside QuickJS, Monty,
//! and Bash shell-to-interpreter bridges, plus direct invocation for host-side `PtcToolBus` calls.

use std::path::PathBuf;
use std::sync::Arc;

use nanocell_core::{
    CancelToken, DEFAULT_MAX_CONCURRENT_PTC, DEFAULT_MAX_PTC_BINARY_INPUT_BYTES, NetworkPolicy,
    PtcPayload, PtcToolHandler, PtcToolRequest, PtcToolResponse, PtcUsageTracker,
    WitPtcLoadOptions, WitPtcRegistry,
};
use nanocell_engine::{DevicePolicyChecker, NanocellEngine, SharedVfs};
use napi::bindgen_prelude::*;
use napi_derive::napi;

use crate::engine::{JsAotLoadStats, NativeAbortHandle, NativeEngine};
use crate::in_process::{
    JsPtcToolResponse, JsPtcToolSpec, core_spec_to_js, parse_network_policy_json,
};
use crate::vfs::NativeVfs;

/// Options controlling reflection and registration of a WIT-exporting WASI 0.3 component.
#[napi(object)]
#[derive(Clone, Default)]
pub struct JsRegisterWitPtcOptions {
    /// Logical component name used for AOT cache keys and unregistration.
    pub component_name: Option<String>,
    /// Override PTC namespace for all reflected functions. Leave unset to derive the short
    /// interface name automatically (e.g. `"nanocell:office/pdf@0.1.0"` -> `"pdf"`).
    pub namespace: Option<String>,
    /// Optional allowlist of exported WIT interface names (exact or short name).
    pub interface_filter: Option<Vec<String>>,
    /// Optional raw `.wit` source text providing doc comments for reflected functions.
    pub wit_source: Option<String>,
    /// Mark all reflected tools as `preset: true` (excluded from progressive call-count decay).
    pub preset: Option<bool>,
    /// Optional per-tool cap on `binaryInput` payload size in bytes.
    pub max_binary_input_bytes: Option<u32>,
}

impl From<JsRegisterWitPtcOptions> for WitPtcLoadOptions {
    fn from(opts: JsRegisterWitPtcOptions) -> Self {
        Self {
            component_name: opts.component_name,
            namespace: opts.namespace,
            interface_filter: opts.interface_filter.unwrap_or_default(),
            wit_source: opts.wit_source,
        }
    }
}

/// Registration outcome returned by [`NativeWitPtcRegistry::register_file`] and
/// [`NativeWitPtcRegistry::register_bytes`].
#[napi(object)]
pub struct JsRegisterWitPtcResult {
    pub specs: Vec<JsPtcToolSpec>,
    pub stats: JsAotLoadStats,
}

/// Per-call options for host-initiated [`NativeWitPtcRegistry::invoke`].
#[napi(object, object_to_js = false)]
#[derive(Default)]
pub struct JsInvokeWitPtcOptions {
    pub cwd: Option<String>,
    pub binary_input: Option<Buffer>,
    pub memory_limit_bytes: Option<u32>,
    pub allow_network: Option<bool>,
    pub network_policy_json: Option<String>,
}

/// Session-scoped Rust registry holding reflected WASI 0.3 WIT PTC components.
#[napi]
pub struct NativeWitPtcRegistry {
    inner: Arc<WitPtcRegistry>,
}

#[napi]
impl NativeWitPtcRegistry {
    #[napi(constructor)]
    pub fn new(max_concurrent: Option<u32>, default_max_binary_input_bytes: Option<u32>) -> Self {
        let max_c = max_concurrent
            .map(|v| (v as usize).max(1))
            .unwrap_or(DEFAULT_MAX_CONCURRENT_PTC);
        let max_bin = default_max_binary_input_bytes
            .map(|v| v as usize)
            .unwrap_or(DEFAULT_MAX_PTC_BINARY_INPUT_BYTES);
        Self {
            inner: Arc::new(WitPtcRegistry::new(max_c, max_bin)),
        }
    }

    pub(crate) fn inner(&self) -> &Arc<WitPtcRegistry> {
        &self.inner
    }

    /// Synchronously load, reflect, and register all matching WIT functions from a `.wasm` file.
    #[napi]
    pub fn register_file(
        &self,
        engine: &NativeEngine,
        wasm_path: String,
        opts: Option<JsRegisterWitPtcOptions>,
    ) -> Result<JsRegisterWitPtcResult> {
        let raw_opts = opts.unwrap_or_default();
        let preset = raw_opts.preset.unwrap_or(false);
        let max_bin = raw_opts.max_binary_input_bytes.map(|v| v as usize);
        let load_opts: WitPtcLoadOptions = raw_opts.into();

        let (component, stats) = engine
            .inner()
            .load_wit_ptc_file(&PathBuf::from(wasm_path), load_opts)
            .map_err(|e| {
                Error::new(
                    Status::GenericFailure,
                    format!("registerWasip3PtcFile failed: {e}"),
                )
            })?;

        let specs = self
            .inner
            .register_component(component, preset, max_bin)
            .into_iter()
            .map(core_spec_to_js)
            .collect();

        Ok(JsRegisterWitPtcResult {
            specs,
            stats: stats.into(),
        })
    }

    /// Asynchronously load, reflect, and register all matching WIT functions from `.wasm` bytes.
    #[napi]
    pub async fn register_bytes(
        &self,
        engine: &NativeEngine,
        wasm_bytes: Buffer,
        opts: Option<JsRegisterWitPtcOptions>,
    ) -> Result<JsRegisterWitPtcResult> {
        let raw_opts = opts.unwrap_or_default();
        let preset = raw_opts.preset.unwrap_or(false);
        let max_bin = raw_opts.max_binary_input_bytes.map(|v| v as usize);
        let load_opts: WitPtcLoadOptions = raw_opts.into();
        let engine_arc = Arc::clone(engine.inner());
        let reg_arc = Arc::clone(&self.inner);

        let (specs, stats) = tokio::task::spawn_blocking(move || {
            let (component, stats) = engine_arc
                .load_wit_ptc_bytes(wasm_bytes.as_ref(), load_opts)
                .map_err(|e| format!("{e:#}"))?;
            let specs = reg_arc.register_component(component, preset, max_bin);
            std::result::Result::<_, String>::Ok((specs, stats))
        })
        .await
        .map_err(|e| {
            Error::new(
                Status::GenericFailure,
                format!("registerWasip3PtcBytes join error: {e}"),
            )
        })?
        .map_err(|e| {
            Error::new(
                Status::GenericFailure,
                format!("registerWasip3PtcBytes failed: {e}"),
            )
        })?;

        Ok(JsRegisterWitPtcResult {
            specs: specs.into_iter().map(core_spec_to_js).collect(),
            stats: stats.into(),
        })
    }

    /// Remove all bindings registered by `component_name`. Returns removed tool count.
    #[napi]
    pub fn unregister_component(&self, component_name: String) -> u32 {
        self.inner.unregister_component(&component_name) as u32
    }

    /// Remove all bindings belonging to `namespace` (or its identifier alias). Returns removed count.
    #[napi]
    pub fn unregister_namespace(&self, namespace: String) -> u32 {
        self.inner.unregister_namespace(&namespace) as u32
    }

    /// Clear all registered WIT bindings. Returns removed tool count.
    #[napi]
    pub fn clear(&self) -> u32 {
        self.inner.clear() as u32
    }

    /// Return all registered WIT-backed PTC tool specs.
    #[napi]
    pub fn list_specs(&self) -> Vec<JsPtcToolSpec> {
        self.inner
            .list_ptc_specs()
            .into_iter()
            .map(core_spec_to_js)
            .collect()
    }

    /// Check whether a tool resolves to a registered WIT binding.
    #[napi]
    pub fn has_tool(&self, tool: String, namespace: String, name: String) -> bool {
        self.inner.has_tool(&tool, &namespace, &name)
    }

    /// Directly invoke a registered WIT PTC tool from the host (used by `PtcToolBus.dispatch`
    /// fallback when called outside an in-process Rust script runtime).
    #[napi]
    #[allow(clippy::too_many_arguments)]
    pub async fn invoke(
        &self,
        engine: &NativeEngine,
        vfs: &NativeVfs,
        tool: String,
        namespace: String,
        name: String,
        args_json: Option<String>,
        opts: Option<JsInvokeWitPtcOptions>,
        abort_handle: Option<&NativeAbortHandle>,
    ) -> Result<Option<JsPtcToolResponse>> {
        let opts = opts.unwrap_or_default();
        let args: serde_json::Value = match args_json.as_deref() {
            Some(raw) if !raw.trim().is_empty() => serde_json::from_str(raw).map_err(|e| {
                Error::new(Status::InvalidArg, format!("Invalid WIT PTC argsJson: {e}"))
            })?,
            _ => serde_json::json!({}),
        };
        let net_policy = parse_network_policy_json(opts.network_policy_json.as_deref())?
            .unwrap_or_else(|| {
                Arc::new(NetworkPolicy::from_legacy_allow(
                    opts.allow_network.unwrap_or(false),
                ))
            });
        let req = PtcToolRequest {
            tool,
            namespace,
            name,
            args,
            binary_input: opts.binary_input.map(|b| b.as_ref().to_vec()),
            cwd: opts.cwd.unwrap_or_else(|| "/".to_string()),
            cancel_token: CancelToken::new(),
        };
        let ah = abort_handle
            .map(|h| h.inner.clone())
            .unwrap_or_else(|| engine.inner().create_abort_handle());

        let resp_opt = self
            .inner
            .try_execute(
                engine.inner(),
                vfs.shared(),
                vfs.device_policy(),
                net_policy,
                opts.memory_limit_bytes.map(|v| v as usize),
                req,
                ah,
            )
            .await;

        Ok(resp_opt.map(core_ptc_response_to_js))
    }
}

fn core_ptc_response_to_js(resp: PtcToolResponse) -> JsPtcToolResponse {
    if !resp.ok {
        return JsPtcToolResponse {
            ok: false,
            kind: None,
            data_json: None,
            text: None,
            binary: None,
            media_type: None,
            error: resp.error,
        };
    }
    match resp.payload {
        PtcPayload::Binary { media_type, data } => JsPtcToolResponse {
            ok: true,
            kind: Some("binary".to_string()),
            data_json: None,
            text: None,
            binary: Some(Buffer::from(data)),
            media_type: Some(media_type),
            error: None,
        },
        PtcPayload::Text(text) => JsPtcToolResponse {
            ok: true,
            kind: Some("text".to_string()),
            data_json: None,
            text: Some(text),
            binary: None,
            media_type: None,
            error: None,
        },
        PtcPayload::Json(val) => JsPtcToolResponse {
            ok: true,
            kind: Some("json".to_string()),
            data_json: Some(serde_json::to_string(&val).unwrap_or_else(|_| "null".to_string())),
            text: None,
            binary: None,
            media_type: None,
            error: None,
        },
    }
}

/// Wrap an optional JS `PtcToolHandler` so matching WASI 0.3 WIT PTC tools execute directly
/// inside Rust (`WitPtcRegistry::try_execute`) with zero JS crossings before falling back to JS.
#[allow(clippy::too_many_arguments)]
pub(crate) fn wrap_ptc_handler_with_wit(
    wit_reg: Option<&NativeWitPtcRegistry>,
    engine: Option<Arc<NanocellEngine>>,
    vfs: Option<SharedVfs>,
    device_policy: Option<DevicePolicyChecker>,
    network_policy: Arc<NetworkPolicy>,
    memory_limit_bytes: Option<usize>,
    fallback: Option<PtcToolHandler>,
    ptc_usage: Option<Arc<PtcUsageTracker>>,
) -> Option<PtcToolHandler> {
    let (Some(wit), Some(engine), Some(vfs)) = (wit_reg, engine, vfs) else {
        return fallback;
    };
    let wit_arc = Arc::clone(wit.inner());

    let unified: PtcToolHandler = Arc::new(move |req: PtcToolRequest| {
        let wit_arc = Arc::clone(&wit_arc);
        let engine = Arc::clone(&engine);
        let vfs = Arc::clone(&vfs);
        let device_policy = device_policy.clone();
        let network_policy = Arc::clone(&network_policy);
        let fallback = fallback.clone();
        let ptc_usage = ptc_usage.clone();

        Box::pin(async move {
            if let Some((catalog_key, is_preset)) =
                wit_arc.resolve_spec_meta(&req.tool, &req.namespace, &req.name)
            {
                if !is_preset && let Some(ref tracker) = ptc_usage {
                    tracker.record_call(&catalog_key);
                }
                let abort_handle = engine.create_abort_handle();
                if let Some(resp) = wit_arc
                    .try_execute(
                        &engine,
                        vfs,
                        device_policy,
                        network_policy,
                        memory_limit_bytes,
                        req,
                        abort_handle,
                    )
                    .await
                {
                    return Some(resp);
                }
                return None;
            }
            if let Some(fb) = fallback {
                return fb(req).await;
            }
            None
        })
    });
    Some(unified)
}
