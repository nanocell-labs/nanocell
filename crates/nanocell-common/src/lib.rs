//! Shared zero-Wasmtime contracts and utilities bridging Nanocell's L1 (`nanocell-engine`),
//! L2 (`nanocell-os`), and orchestration (`nanocell-core`) layers.
//!
//! By centralizing shared VFS handle aliases, outbound network policy/TLS/proxy helpers,
//! host command & output-capture contracts, cross-platform storage path resolution, and
//! OS sandbox configuration/status DTOs here, `nanocell-engine` (L1) and `nanocell-os` (L2)
//! remain completely independent sibling crates.

pub mod host_cmd;
pub mod net;
pub mod os;
pub mod paths;
pub mod shebang;
pub mod vfs;

pub use host_cmd::{
    BoundedCapture, DEFAULT_MAX_OUTPUT_BYTES, HostCommandFuture, HostCommandHandler,
    HostCommandRequest, HostCommandResponse, OutputChunkCallback, align_utf8_boundary,
};
pub use net::{
    DomainPattern, IpCidr, NetError, NetworkBlockTracker, NetworkDeniedReason, NetworkPolicy,
    ParsedHttpProxy, build_tls_connector, connect_any, establish_http_connect_tunnel,
    establish_http_connect_tunnel_sync, format_target_authority, is_private_or_reserved_ip,
    legacy_network_policy, parse_http_proxy, strip_host_brackets, tls_server_name_from_host,
    unwrap_mapped_ip,
};
pub use os::{
    DEFAULT_SWAP_MIB, ENV_SWAP_DIR, ENV_SWAP_MIB, JitStatsSnapshot, MAX_SWAP_MIB, MIN_SWAP_MIB,
    NativeOsConfig, NativeOsDriver, NativeOsDriverSelector, OsCapabilitiesInfo, OsCommand,
    OsControlAction, OsControlRequest, OsError, OsErrorKind, OsExecOutput, OsExecRequest,
    OsFsPolicy, OsPersistSetting, OsResult, OsSandboxBackendKind, OsSandboxConfig, OsSandboxStatus,
    ResolvedOsBackend, WasmOsConfig,
};
pub use paths::{
    ENV_CACHE_DIR, ENV_CONFIG_DIR, ENV_CONFIG_FILE, ENV_DATA_DIR, ENV_HOME, ENV_ROOT_DIR,
    ENV_STATE_DIR, NanocellStorageConfig, NanocellStoragePaths, expand_tilde, expand_tilde_with,
    resolve_cache_dir, resolve_cache_dir_or_fallback, resolve_config_dir,
    resolve_config_file_path, resolve_data_dir, resolve_os_data_disk_path,
    resolve_os_image_cache_dir, resolve_state_dir, resolve_storage_paths,
    resolve_storage_paths_with,
};
pub use shebang::wrap_non_shell_shebang_script;
pub use vfs::{SharedVfs, new_shared_vfs};
