use nanocell_common::{NetworkPolicy, SharedVfs, new_shared_vfs};
use nanocell_os::{
    OsCommand, OsExecRequest, OsFsPolicy, OsPersistSetting, WasmOsConfig, WasmOsSandbox,
    WasmOsSandboxParams, dump_kwir_stats_summary_labeled, enable_kwir_stats,
    is_kwir_stats_enabled, reset_kwir_stats,
};
use nanocell_vfs::{MemoryVfs, MkdirOptions, Vfs};
use serde_json::json;
use std::{
    collections::BTreeMap, env, fs, path::PathBuf, process::Command, sync::Arc, time::Instant,
};

fn make_req(command: OsCommand) -> OsExecRequest {
    OsExecRequest {
        command,
        cwd: Some("/work".to_string()),
        env: BTreeMap::new(),
        stdin: Vec::new(),
        timeout_ms: Some(120_000),
        max_output_bytes: 8 * 1024 * 1024,
        capture_output: true,
        atomic: false,
        rollback_on_non_zero_exit: false,
        fs_policy: OsFsPolicy::default(),
        network_policy: Arc::new(NetworkPolicy::default()),
        abort_flag: None,
        on_stdout_chunk: None,
        on_stderr_chunk: None,
        cli_handler: None,
        cli_commands: Vec::new(),
    }
}
fn new_mem_work_vfs() -> SharedVfs {
    let mut mem = MemoryVfs::new();
    mem.mkdir(
        "/work",
        MkdirOptions {
            recursive: true,
            mode: None,
        },
    )
    .unwrap();
    new_shared_vfs(Box::new(mem))
}

fn main() {
    let mut stats_flag = false;
    for arg in env::args().skip(1) {
        match arg.as_str() {
            "--stats" => stats_flag = true,
            "--help" | "-h" => {
                eprintln!(
                    "Usage: ROUNDS=N [BUNDLE=PATH EROFS=PATH] APP_OUT=PATH os_app_bench [--stats]"
                );
                return;
            }
            other => {
                eprintln!("Unknown argument: {other}");
                std::process::exit(2);
            }
        }
    }
    if stats_flag {
        enable_kwir_stats();
    }
    let kwir_stats = stats_flag || is_kwir_stats_enabled();
    if kwir_stats {
        reset_kwir_stats();
    }

    let samples: usize = env::var("ROUNDS").unwrap().parse().unwrap();
    assert!(samples > 0);
    let tmp = tempfile::tempdir().unwrap();
    let rt = tokio::runtime::Runtime::new().unwrap();
    let sandbox = env::var_os("BUNDLE").map(|bundle| {
        let bundle_path = PathBuf::from(bundle);
        let erofs_path = PathBuf::from(env::var_os("EROFS").unwrap());
        let sqlite_disk_path = tmp.path().join("cow.sqlite");
        let cache_dir = tmp.path().join("cache");
        let vfs = new_mem_work_vfs();
        let sb = WasmOsSandbox::new(WasmOsSandboxParams {
            config: WasmOsConfig {
                distro: Some("debian".to_string()),
                bundle_path: Some(bundle_path.to_path_buf()),
                distro_path: Some(erofs_path.to_path_buf()),
                distro_cache_dir: None,
                artifact_base_url: None,
                memory_mib: Some(512),
                cpus: Some(1),
                persist: Some(OsPersistSetting::Path(sqlite_disk_path.clone())),
                jit: true,
                network: false,
                offline: true,
                ..WasmOsConfig::default()
            },
            mount_path: "/work".to_string(),
            vfs_base_prefix: "/work".to_string(),
            home_dir: None,
            extra_mounts: Vec::new(),
            default_vfs: vfs,
            default_network_policy: Arc::new(NetworkPolicy::default()),
            cache_dir: Some(cache_dir.to_path_buf()),
            data_dir: None,
            runtime_handle: rt.handle().clone(),
        })
        .expect("construct Debian SqliteCowDisk sandbox");
        assert_eq!(
            sb.exec(make_req(OsCommand::Shell("true".into())), None)
                .unwrap()
                .exit_code,
            0
        );
        if kwir_stats {
            dump_kwir_stats_summary_labeled("boot");
            reset_kwir_stats();
        }
        sb
    });
    let apps: BTreeMap<String, String> =
        serde_json::from_slice(&fs::read("scripts/os-apps.json").unwrap()).unwrap();
    let mut results = BTreeMap::new();
    let expected = apps.len();
    for (name, script) in apps {
        if kwir_stats {
            reset_kwir_stats();
        }
        let mut times = Vec::new();
        for _ in 0..=samples {
            let cmd = format!(
                "set -eu\nwork=$(mktemp -d)\ntrap 'rm -rf \"$work\"' EXIT\ncd \"$work\"\n{script}\n"
            );
            let start = Instant::now();
            let ok = if let Some(sb) = &sandbox {
                match sb.exec(make_req(OsCommand::Shell(cmd)), None) {
                    Ok(out) if out.exit_code == 0 => true,
                    Ok(out) => {
                        eprintln!(
                            "Failed application workload {name} (exit={}): {}",
                            out.exit_code,
                            String::from_utf8_lossy(&out.stderr_bytes).trim()
                        );
                        false
                    }
                    Err(err) => {
                        eprintln!("Failed application workload {name} (err): {err}");
                        false
                    }
                }
            } else {
                Command::new("sh")
                    .arg("-c")
                    .arg(cmd)
                    .status()
                    .unwrap()
                    .success()
            };
            if !ok {
                break;
            }
            times.push(start.elapsed().as_secs_f64() * 1000.0);
        }
        if kwir_stats {
            dump_kwir_stats_summary_labeled(&name);
        }
        if times.len() == samples + 1 {
            let first = times.remove(0);
            times.sort_by(f64::total_cmp);
            results.insert(
                name,
                json!({"first":first,"warm":(times[(samples-1)/2]+times[samples/2])/2.0}),
            );
            fs::write(
                env::var_os("APP_OUT").unwrap(),
                serde_json::to_vec(&results).unwrap(),
            )
            .unwrap();
        }
    }
    assert_eq!(results.len(), expected);
}
