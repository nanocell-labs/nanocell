//! Stock-Cranelift Sidecar JIT backend for `kwemu` dynamic modules (Phase 1).
//!
//! Bypasses Wasmtime's `Module::new` (Step [5] `wasmparser::Validator` and Step [8] ELF
//! `.cwasm` serialization / `Instance::new` / `funcref` Table instantiation) using the
//! stock `cranelift-codegen`, `cranelift-frontend`, and `cranelift-native` crates already
//! present in `Cargo.lock` — with **zero modifications to `wasmtime`**.
//!
//! - Every compiled function uses Cranelift's native `CallConv::Tail` with zero `vmctx`
//!   overhead: `(ctx: *mut SidecarCtx, mem_base: *mut u8, ...wasm_params) -> i64`.
//! - Intra-module V2 `call` / `return_call` relocations patch directly to PC-relative
//!   native `bl` / `b` instructions inside a W^X executable code slab (`MAP_JIT` on
//!   macOS ARM64, page-carved RW→RX `mprotect` on Linux/x86_64).
//! - Cross-module `return_call_indirect` (`chainOut` / RAS `RET`) loads `fn_table[slot]`
//!   and executes a direct native tail jump (`br xReg`) without re-entering Wasmtime; if
//!   the target slot is a Wasmtime-fallback module (`fn_table[slot] == 0`), it returns
//!   `(jl << 8) | CODE_CHAIN` so `kwemu::enter()` dispatches it cleanly with zero nesting.
//! - Any module using `memory 1` (`CAP_HW_MMU` `guest_va`), globals, or an unsupported
//!   exotic SIMD opcode returns `Err(SidecarError::Unsupported(..))` and falls back
//!   transparently to stock Wasmtime.

use std::cell::RefCell;
use std::collections::HashMap;
use std::ffi::c_void;
use std::fs;
use std::future::Future;
use std::path::{Path, PathBuf};
use std::ptr;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::task::{Context as TaskContext, Poll, Waker};

use cranelift_codegen::binemit::Reloc;
use cranelift_codegen::ir::condcodes::{FloatCC, IntCC};
use cranelift_codegen::ir::{
    AbiParam, AtomicRmwOp, Block, BlockArg, ConstantData, Endianness, ExternalName, FuncRef,
    Immediate, InstBuilder, JumpTableData, LibCall, MemFlagsData, SigRef, Signature, Type,
    UserExternalName, Value, types,
};
use cranelift_codegen::isa::{CallConv, TargetIsa};
use cranelift_codegen::settings::{self, Configurable};
use cranelift_codegen::{Context, RelocTarget as MachRelocTarget};
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext, Variable};
use rustc_hash::FxHashMap;
use wasmparser::{
    BlockType, FuncType, MemArg, Operator, Parser, Payload, ValType,
};
use wasmtime::{AsContextMut, Caller, Func, Ref, SharedMemory, Table};

/// Opt-in environment toggle (`NANOCELL_OS_SIDECAR_JIT=1`, default OFF while validating).
pub const ENV_SIDECAR_JIT: &str = "NANOCELL_OS_SIDECAR_JIT";

pub(crate) fn sidecar_jit_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        super::parse_env_bool(std::env::var(ENV_SIDECAR_JIT).ok().as_deref(), false)
    })
}

/// Maximum `env.table` slots mirrored in `SidecarEngine::fn_table`.
/// Covers `unkernel`'s `__indirect_function_table` (typically ~8,000–16,384 slots).
const MAX_FN_TABLE_SLOTS: usize = 32_768;

/// `kwemu` return code for cross-module chain handoff to `enter()`'s loop (`code_done + 5`).
const KWEMU_CODE_CHAIN: i64 = 69;

/// Executable slab virtual reservation size (32 MiB — well within ARM64 ±128 MiB `b`/`bl` range).
const SLAB_RESERVE_BYTES: usize = 32 * 1024 * 1024;

#[derive(Debug)]
pub(crate) enum SidecarError {
    Unsupported(&'static str),
    Codegen(String),
    Alloc(String),
}

impl std::fmt::Display for SidecarError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Unsupported(msg) => write!(f, "sidecar unsupported: {msg}"),
            Self::Codegen(msg) => write!(f, "sidecar codegen error: {msg}"),
            Self::Alloc(msg) => write!(f, "sidecar slab alloc error: {msg}"),
        }
    }
}

/// Runtime context passed in `param 0` (`x0` on ARM64, `rdi` on x86_64) to every
/// Sidecar-compiled native JIT function.
#[repr(C)]
pub(crate) struct SidecarCtx {
    /// Pointer to `fn_table: [AtomicUsize; MAX_FN_TABLE_SLOTS]`.
    pub fn_table_ptr: *const AtomicUsize,
    /// Number of entries in `fn_table`.
    pub fn_table_len: u32,
    pub _pad: u32,
    /// C-ABI host helper for `call_indirect` into Wasmtime `env.table[idx]`
    /// (kernel helpers like `jitGeneric` / `jitLoadSplit` / `jitStoreSplit`).
    pub wasm_call_helper: usize,
    /// Pointer to active `StoreBridge<'_, T>` for the duration of this `enter` call.
    pub store_bridge: *mut c_void,
}

const CTX_OFF_FN_TABLE_PTR: i32 = 0;
const CTX_OFF_FN_TABLE_LEN: i32 = 8;
const CTX_OFF_WASM_CALL_HELPER: i32 = 16;
const CTX_OFF_STORE_BRIDGE: i32 = 24;

type TrampolineFn = unsafe extern "C" fn(
    entry_ptr: usize,
    ctx: *mut SidecarCtx,
    mem_base: *mut u8,
    x: i64,
    cpu: i64,
    irqp: i64,
    jl: i64,
) -> i64;

struct StoreBridge<'a, T: 'static> {
    caller: Caller<'a, T>,
    table: Table,
}

fn poll_sync_ready<R>(fut: impl Future<Output = wasmtime::Result<R>>) -> wasmtime::Result<R> {
    let mut fut = std::pin::pin!(fut);
    let waker = Waker::noop();
    let mut cx = TaskContext::from_waker(waker);
    match fut.as_mut().poll(&mut cx) {
        Poll::Ready(res) => res,
        Poll::Pending => Err(wasmtime::format_err!(
            "unexpected async yield in sidecar call_indirect helper"
        )),
    }
}

unsafe extern "C" fn wasm_call_table_trampoline<T: Send + 'static>(
    bridge_ptr: *mut c_void,
    idx: u32,
    x: i64,
    cpu: i64,
    irqp: i64,
    jl: i64,
) -> i64 {
    let bridge = unsafe { &mut *(bridge_ptr as *mut StoreBridge<'_, T>) };
    let Some(Ref::Func(Some(func))) = bridge.table.get(&mut bridge.caller, u64::from(idx)) else {
        return 0;
    };
    let Ok(typed) = func.typed::<(i64, i64, i64, i64), i64>(&bridge.caller) else {
        return 0;
    };
    poll_sync_ready(typed.call_async(&mut bridge.caller, (x, cpu, irqp, jl))).unwrap_or(0)
}

// ---- Platform W^X executable code slab ------------------------------------------------

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
unsafe extern "C" {
    fn pthread_jit_write_protect_np(enabled: libc::c_int);
    fn sys_icache_invalidate(start: *mut c_void, len: libc::size_t);
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
struct JitWriteGuard;

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
impl JitWriteGuard {
    fn enter() -> Self {
        unsafe { pthread_jit_write_protect_np(0) };
        Self
    }
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
impl Drop for JitWriteGuard {
    fn drop(&mut self) {
        unsafe { pthread_jit_write_protect_np(1) };
    }
}

#[cfg(all(target_os = "linux", target_arch = "aarch64"))]
unsafe extern "C" {
    fn __clear_cache(start: *mut c_void, end: *mut c_void);
}

#[cfg_attr(not(unix), allow(dead_code))]
struct SlabChunk {
    base: *mut u8,
    len: usize,
    used: usize,
}

// Safety: `SlabChunk` memory is managed under a `Mutex` for allocation/writes and
// executed read-only across threads once published.
unsafe impl Send for SlabChunk {}
unsafe impl Sync for SlabChunk {}

impl SlabChunk {
    fn new(len: usize) -> Result<Self, SidecarError> {
        #[cfg(unix)]
        {
            #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
            let ptr = unsafe {
                libc::mmap(
                    ptr::null_mut(),
                    len,
                    libc::PROT_READ | libc::PROT_WRITE | libc::PROT_EXEC,
                    libc::MAP_PRIVATE | libc::MAP_ANON | libc::MAP_JIT,
                    -1,
                    0,
                )
            };
            #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
            let ptr = unsafe {
                libc::mmap(
                    ptr::null_mut(),
                    len,
                    libc::PROT_NONE,
                    libc::MAP_PRIVATE | libc::MAP_ANON,
                    -1,
                    0,
                )
            };
            if ptr == libc::MAP_FAILED || ptr.is_null() {
                return Err(SidecarError::Alloc("mmap executable slab failed".into()));
            }
            Ok(Self {
                base: ptr as *mut u8,
                len,
                used: 0,
            })
        }
        #[cfg(not(unix))]
        {
            let _ = len;
            Err(SidecarError::Unsupported("non-unix host"))
        }
    }

    fn alloc_and_write<F>(&mut self, total_bytes: usize, writer: F) -> Result<*mut u8, SidecarError>
    where
        F: FnOnce(*mut u8) -> Result<(), SidecarError>,
    {
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            let aligned_off = (self.used + 15) & !15;
            if aligned_off + total_bytes > self.len {
                return Err(SidecarError::Alloc("slab chunk full".into()));
            }
            let dst = unsafe { self.base.add(aligned_off) };
            {
                let _guard = JitWriteGuard::enter();
                writer(dst)?;
            }
            unsafe { sys_icache_invalidate(dst as *mut c_void, total_bytes) };
            self.used = aligned_off + total_bytes;
            Ok(dst)
        }
        #[cfg(all(unix, not(all(target_os = "macos", target_arch = "aarch64"))))]
        {
            let page_size = unsafe { libc::sysconf(libc::_SC_PAGESIZE) }.max(4096) as usize;
            let aligned_off = (self.used + page_size - 1) & !(page_size - 1);
            let alloc_len = (total_bytes + page_size - 1) & !(page_size - 1);
            if aligned_off + alloc_len > self.len {
                return Err(SidecarError::Alloc("slab chunk full".into()));
            }
            let dst = unsafe { self.base.add(aligned_off) };
            let rc = unsafe {
                libc::mprotect(
                    dst as *mut c_void,
                    alloc_len,
                    libc::PROT_READ | libc::PROT_WRITE,
                )
            };
            if rc != 0 {
                return Err(SidecarError::Alloc("mprotect RW failed".into()));
            }
            writer(dst)?;
            let rc2 = unsafe {
                libc::mprotect(
                    dst as *mut c_void,
                    alloc_len,
                    libc::PROT_READ | libc::PROT_EXEC,
                )
            };
            if rc2 != 0 {
                return Err(SidecarError::Alloc("mprotect RX failed".into()));
            }
            #[cfg(all(target_os = "linux", target_arch = "aarch64"))]
            unsafe {
                __clear_cache(dst as *mut c_void, dst.add(total_bytes) as *mut c_void);
            }
            self.used = aligned_off + alloc_len;
            Ok(dst)
        }
        #[cfg(not(unix))]
        {
            let _ = (total_bytes, writer);
            Err(SidecarError::Unsupported("non-unix host"))
        }
    }
}

impl Drop for SlabChunk {
    fn drop(&mut self) {
        #[cfg(unix)]
        unsafe {
            libc::munmap(self.base as *mut c_void, self.len);
        }
    }
}

struct CodeSlab {
    chunks: Vec<SlabChunk>,
    total_native_bytes: usize,
}

impl CodeSlab {
    fn new() -> Result<Self, SidecarError> {
        Ok(Self {
            chunks: vec![SlabChunk::new(SLAB_RESERVE_BYTES)?],
            total_native_bytes: 0,
        })
    }

    fn emit_module(
        &mut self,
        funcs: &[CompiledFuncArtifact],
        entry_idx: usize,
    ) -> Result<(usize, usize), SidecarError> {
        let mut offsets = Vec::with_capacity(funcs.len());
        let mut total = 0usize;
        for f in funcs {
            total = (total + 15) & !15;
            offsets.push(total);
            total += f.code.len();
        }
        let total_padded = (total + 15) & !15;
        if total_padded > SLAB_RESERVE_BYTES {
            return Err(SidecarError::Alloc("module exceeds slab reserve".into()));
        }

        // Ensure current chunk has space; otherwise push a new 32 MiB slab chunk.
        let need_new = match self.chunks.last() {
            Some(last) => {
                let slack = 65_536; // conservative page alignment slack
                last.used + total_padded + slack > last.len
            }
            None => true,
        };
        if need_new {
            self.chunks.push(SlabChunk::new(SLAB_RESERVE_BYTES)?);
        }

        let chunk = self
            .chunks
            .last_mut()
            .ok_or_else(|| SidecarError::Alloc("missing slab chunk".into()))?;
        let base_ptr = chunk.alloc_and_write(total_padded, |base| {
            let mut fn_addrs = Vec::with_capacity(funcs.len());
            for (i, f) in funcs.iter().enumerate() {
                let dst = unsafe { base.add(offsets[i]) };
                unsafe { ptr::copy_nonoverlapping(f.code.as_ptr(), dst, f.code.len()) };
                fn_addrs.push(dst as usize);
            }
            for (i, f) in funcs.iter().enumerate() {
                let fn_base = fn_addrs[i];
                for rel in &f.relocs {
                    let target_addr = match rel.target {
                        RelocTarget::LocalFunc(idx) => fn_addrs[idx as usize],
                        RelocTarget::LibCall(id) => resolve_libcall_id(id)?,
                    };
                    let patch_pc = fn_base + rel.offset as usize;
                    patch_reloc(patch_pc as *mut u8, rel.kind, target_addr, rel.addend)?;
                }
            }
            Ok(())
        })?;

        self.total_native_bytes += total_padded;
        let entry_ptr = base_ptr as usize + offsets[entry_idx];
        Ok((entry_ptr, total_padded))
    }
}

fn patch_reloc(
    site: *mut u8,
    kind: Reloc,
    target: usize,
    addend: i64,
) -> Result<(), SidecarError> {
    let pc = site as isize as i64;
    let tgt = (target as isize as i64).wrapping_add(addend);
    match kind {
        Reloc::Arm64Call => {
            let delta = tgt - pc;
            if (delta & 3) != 0 || !(-(1i64 << 27)..(1i64 << 27)).contains(&delta) {
                return Err(SidecarError::Codegen(format!(
                    "Arm64Call out of range: delta={delta}"
                )));
            }
            let imm26 = ((delta >> 2) as u32) & 0x03ff_ffff;
            unsafe {
                let word = ptr::read_unaligned(site as *const u32);
                ptr::write_unaligned(site as *mut u32, (word & 0xfc00_0000) | imm26);
            }
            Ok(())
        }
        Reloc::X86CallPCRel4 | Reloc::X86PCRel4 => {
            let delta = tgt - pc;
            let disp = i32::try_from(delta)
                .map_err(|_| SidecarError::Codegen(format!("X86PCRel4 out of range: {delta}")))?;
            unsafe {
                ptr::write_unaligned(site as *mut i32, disp);
            }
            Ok(())
        }
        Reloc::Abs8 => {
            unsafe {
                ptr::write_unaligned(site as *mut u64, tgt as u64);
            }
            Ok(())
        }
        other => Err(SidecarError::Codegen(format!(
            "unsupported relocation {other:?}"
        ))),
    }
}

// ---- LibCall shims (primarily for x86_64 without SSE4.1) ------------------------------

unsafe extern "C" fn lib_ceil_f32(x: f32) -> f32 { x.ceil() }
unsafe extern "C" fn lib_ceil_f64(x: f64) -> f64 { x.ceil() }
unsafe extern "C" fn lib_floor_f32(x: f32) -> f32 { x.floor() }
unsafe extern "C" fn lib_floor_f64(x: f64) -> f64 { x.floor() }
unsafe extern "C" fn lib_trunc_f32(x: f32) -> f32 { x.trunc() }
unsafe extern "C" fn lib_trunc_f64(x: f64) -> f64 { x.trunc() }
unsafe extern "C" fn lib_nearest_f32(x: f32) -> f32 { x.round_ties_even() }
unsafe extern "C" fn lib_nearest_f64(x: f64) -> f64 { x.round_ties_even() }

fn libcall_to_id(lc: LibCall) -> Result<u8, SidecarError> {
    match lc {
        LibCall::CeilF32 => Ok(0),
        LibCall::CeilF64 => Ok(1),
        LibCall::FloorF32 => Ok(2),
        LibCall::FloorF64 => Ok(3),
        LibCall::TruncF32 => Ok(4),
        LibCall::TruncF64 => Ok(5),
        LibCall::NearestF32 => Ok(6),
        LibCall::NearestF64 => Ok(7),
        _ => Err(SidecarError::Unsupported("unsupported cranelift libcall")),
    }
}

fn resolve_libcall_id(id: u8) -> Result<usize, SidecarError> {
    match id {
        0 => Ok(lib_ceil_f32 as *const () as usize),
        1 => Ok(lib_ceil_f64 as *const () as usize),
        2 => Ok(lib_floor_f32 as *const () as usize),
        3 => Ok(lib_floor_f64 as *const () as usize),
        4 => Ok(lib_trunc_f32 as *const () as usize),
        5 => Ok(lib_trunc_f64 as *const () as usize),
        6 => Ok(lib_nearest_f32 as *const () as usize),
        7 => Ok(lib_nearest_f64 as *const () as usize),
        _ => Err(SidecarError::Codegen(format!("bad libcall id {id}"))),
    }
}

// ---- Flat-binary persistent disk cache (`.scbin`, ~10x smaller than ELF `.cwasm`) -----

const SCBIN_MAGIC: &[u8; 8] = b"NCSJ0001";

static SIDECAR_DISK_CACHE_DIR: OnceLock<Mutex<Option<PathBuf>>> = OnceLock::new();

pub(crate) fn configure_sidecar_disk_cache(cache_root: Option<&Path>) {
    let lock = SIDECAR_DISK_CACHE_DIR.get_or_init(|| Mutex::new(None));
    let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
    *guard = cache_root.map(|r| {
        r.join(format!(
            "jit-sidecar-{}-{}-cl0139",
            std::env::consts::ARCH,
            std::env::consts::OS
        ))
    });
}

fn sidecar_disk_cache_dir() -> Option<PathBuf> {
    let lock = SIDECAR_DISK_CACHE_DIR.get_or_init(|| Mutex::new(None));
    lock.lock().unwrap_or_else(|e| e.into_inner()).clone()
}

fn hash_hex(h: &[u8; 32]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(64);
    for &b in h {
        s.push(HEX[(b >> 4) as usize] as char);
        s.push(HEX[(b & 0xf) as usize] as char);
    }
    s
}

fn reloc_to_u8(kind: Reloc) -> Option<u8> {
    match kind {
        Reloc::Arm64Call => Some(0),
        Reloc::X86CallPCRel4 => Some(1),
        Reloc::X86PCRel4 => Some(2),
        Reloc::Abs8 => Some(3),
        _ => None,
    }
}

fn u8_to_reloc(tag: u8) -> Option<Reloc> {
    match tag {
        0 => Some(Reloc::Arm64Call),
        1 => Some(Reloc::X86CallPCRel4),
        2 => Some(Reloc::X86PCRel4),
        3 => Some(Reloc::Abs8),
        _ => None,
    }
}

fn encode_scbin(funcs: &[CompiledFuncArtifact], entry_idx: usize) -> Option<Vec<u8>> {
    let cap: usize = 16
        + funcs
            .iter()
            .map(|f| 8 + f.code.len() + f.relocs.len() * 18)
            .sum::<usize>();
    let mut out = Vec::with_capacity(cap);
    out.extend_from_slice(SCBIN_MAGIC);
    out.extend_from_slice(&(entry_idx as u32).to_le_bytes());
    out.extend_from_slice(&(funcs.len() as u32).to_le_bytes());
    for f in funcs {
        out.extend_from_slice(&(f.code.len() as u32).to_le_bytes());
        out.extend_from_slice(&f.code);
        out.extend_from_slice(&(f.relocs.len() as u32).to_le_bytes());
        for r in &f.relocs {
            let rk = reloc_to_u8(r.kind)?;
            let (tk, tv) = match r.target {
                RelocTarget::LocalFunc(idx) => (0u8, idx),
                RelocTarget::LibCall(id) => (1u8, u32::from(id)),
            };
            out.extend_from_slice(&r.offset.to_le_bytes());
            out.push(rk);
            out.push(tk);
            out.extend_from_slice(&tv.to_le_bytes());
            out.extend_from_slice(&r.addend.to_le_bytes());
        }
    }
    Some(out)
}

fn decode_scbin(bytes: &[u8]) -> Option<(Vec<CompiledFuncArtifact>, usize)> {
    if bytes.len() < 16 || &bytes[0..8] != SCBIN_MAGIC {
        return None;
    }
    let mut p = 8usize;
    let read_u32 = |p: &mut usize| -> Option<u32> {
        let s = bytes.get(*p..*p + 4)?;
        *p += 4;
        Some(u32::from_le_bytes(s.try_into().ok()?))
    };
    let read_i64 = |p: &mut usize| -> Option<i64> {
        let s = bytes.get(*p..*p + 8)?;
        *p += 8;
        Some(i64::from_le_bytes(s.try_into().ok()?))
    };
    let entry_idx = read_u32(&mut p)? as usize;
    let n_funcs = read_u32(&mut p)? as usize;
    if n_funcs == 0 || entry_idx >= n_funcs || n_funcs > 512 {
        return None;
    }
    let mut funcs = Vec::with_capacity(n_funcs);
    for _ in 0..n_funcs {
        let clen = read_u32(&mut p)? as usize;
        let code = bytes.get(p..p + clen)?.to_vec();
        p += clen;
        let nrel = read_u32(&mut p)? as usize;
        if nrel > 4096 {
            return None;
        }
        let mut relocs = Vec::with_capacity(nrel);
        for _ in 0..nrel {
            let offset = read_u32(&mut p)?;
            let rk = *bytes.get(p)?;
            let tk = *bytes.get(p + 1)?;
            p += 2;
            let tv = read_u32(&mut p)?;
            let addend = read_i64(&mut p)?;
            let kind = u8_to_reloc(rk)?;
            let target = match tk {
                0 if (tv as usize) < n_funcs => RelocTarget::LocalFunc(tv),
                1 if tv < 8 => RelocTarget::LibCall(tv as u8),
                _ => return None,
            };
            relocs.push(PendingReloc {
                offset,
                kind,
                target,
                addend,
            });
        }
        funcs.push(CompiledFuncArtifact { code, relocs });
    }
    if p != bytes.len() {
        return None;
    }
    Some((funcs, entry_idx))
}

fn load_scbin_disk(wasm_hash: &[u8; 32]) -> Option<(Vec<CompiledFuncArtifact>, usize)> {
    let dir = sidecar_disk_cache_dir()?;
    let path = dir.join(format!("{}.scbin", hash_hex(wasm_hash)));
    let bytes = fs::read(&path).ok()?;
    decode_scbin(&bytes)
}

fn save_scbin_disk(wasm_hash: &[u8; 32], funcs: &[CompiledFuncArtifact], entry_idx: usize) {
    let Some(dir) = sidecar_disk_cache_dir() else {
        return;
    };
    let Some(encoded) = encode_scbin(funcs, entry_idx) else {
        return;
    };
    let _ = fs::create_dir_all(&dir);
    let hex = hash_hex(wasm_hash);
    let final_path = dir.join(format!("{hex}.scbin"));
    if final_path.exists() {
        return;
    }
    let tmp_path = dir.join(format!("{hex}.{}.tmp", std::process::id()));
    if fs::write(&tmp_path, &encoded).is_ok() {
        let _ = fs::rename(&tmp_path, &final_path);
    }
}

// ---- Compiled artifacts & SidecarEngine -----------------------------------------------

enum RelocTarget {
    LocalFunc(u32),
    LibCall(u8),
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum SidecarHitKind {
    Fresh,
    MemoryHit,
    DiskHit,
}

struct PendingReloc {
    offset: u32,
    kind: Reloc,
    target: RelocTarget,
    addend: i64,
}

struct CompiledFuncArtifact {
    code: Vec<u8>,
    relocs: Vec<PendingReloc>,
}

#[derive(Clone, Copy)]
pub(crate) struct CompiledSidecarModule {
    pub entry_ptr: usize,
    pub native_bytes: usize,
}

/// Slot binding held inside `JitSlotTarget::Sidecar`.
pub(crate) struct SidecarSlot {
    pub engine: Arc<SidecarEngine>,
    pub memory: SharedMemory,
    pub entry_ptr: usize,
}

pub(crate) struct SidecarEngine {
    isa: Arc<dyn TargetIsa>,
    trampoline: TrampolineFn,
    slab: Mutex<CodeSlab>,
    cache: Mutex<FxHashMap<[u8; 32], CompiledSidecarModule>>,
    /// Lock-free native dispatch table indexed by Wasm `env.table` slot.
    fn_table: Box<[AtomicUsize]>,
    pub compiled_count: AtomicU64,
    pub cache_hits: AtomicU64,
    pub fallback_count: AtomicU64,
}

// Safety: `trampoline` points to immutable executable code in `slab` (which outlives `Self`).
unsafe impl Send for SidecarEngine {}
unsafe impl Sync for SidecarEngine {}

fn build_host_isa() -> Result<Arc<dyn TargetIsa>, SidecarError> {
    let mut flag_builder = settings::builder();
    flag_builder
        .set("opt_level", "speed")
        .map_err(|e| SidecarError::Codegen(e.to_string()))?;
    flag_builder
        .set("regalloc_algorithm", "backtracking")
        .map_err(|e| SidecarError::Codegen(e.to_string()))?;
    flag_builder
        .set("preserve_frame_pointers", "true")
        .map_err(|e| SidecarError::Codegen(e.to_string()))?;
    flag_builder
        .set("enable_probestack", "false")
        .map_err(|e| SidecarError::Codegen(e.to_string()))?;
    flag_builder
        .set("is_pic", "false")
        .map_err(|e| SidecarError::Codegen(e.to_string()))?;
    #[cfg(not(debug_assertions))]
    flag_builder
        .set("enable_verifier", "false")
        .map_err(|e| SidecarError::Codegen(e.to_string()))?;
    let isa_builder =
        cranelift_native::builder().map_err(|e| SidecarError::Codegen(e.to_string()))?;
    isa_builder
        .finish(settings::Flags::new(flag_builder))
        .map_err(|e| SidecarError::Codegen(e.to_string()))
}

fn compile_entry_trampoline(
    isa: &dyn TargetIsa,
    slab: &mut CodeSlab,
) -> Result<TrampolineFn, SidecarError> {
    let ptr_ty = isa.pointer_type();
    let mut ctx = Context::new();
    let mut fb_ctx = FunctionBuilderContext::new();

    // C-ABI entry: fn(entry_ptr, ctx, mem_base, x, cpu, irqp, jl) -> i64
    ctx.func.signature = Signature::new(isa.default_call_conv());
    for ty in [
        ptr_ty,
        ptr_ty,
        ptr_ty,
        types::I64,
        types::I64,
        types::I64,
        types::I64,
    ] {
        ctx.func.signature.params.push(AbiParam::new(ty));
    }
    ctx.func.signature.returns.push(AbiParam::new(types::I64));

    let mut tail_sig = Signature::new(CallConv::Tail);
    for ty in [ptr_ty, ptr_ty, types::I64, types::I64, types::I64, types::I64] {
        tail_sig.params.push(AbiParam::new(ty));
    }
    tail_sig.returns.push(AbiParam::new(types::I64));
    let tail_sig_ref = ctx.func.import_signature(tail_sig);

    {
        let mut builder = FunctionBuilder::new(&mut ctx.func, &mut fb_ctx);
        let entry = builder.create_block();
        builder.append_block_params_for_function_params(entry);
        builder.switch_to_block(entry);
        builder.seal_block(entry);
        let p = builder.block_params(entry).to_vec();
        let call = builder
            .ins()
            .call_indirect(tail_sig_ref, p[0], &[p[1], p[2], p[3], p[4], p[5], p[6]]);
        let ret = builder.inst_results(call)[0];
        builder.ins().return_(&[ret]);
        builder.finalize(isa.frontend_config());
    }

    let mut ctrl = Default::default();
    let compiled = ctx
        .compile(isa, &mut ctrl)
        .map_err(|e| SidecarError::Codegen(format!("trampoline compile: {e:?}")))?;
    let artifact = CompiledFuncArtifact {
        code: compiled.code_buffer().to_vec(),
        relocs: Vec::new(),
    };
    let (addr, _) = slab.emit_module(&[artifact], 0)?;
    Ok(unsafe { std::mem::transmute::<usize, TrampolineFn>(addr) })
}

impl SidecarEngine {
    pub(crate) fn new() -> Result<Arc<Self>, SidecarError> {
        let isa = build_host_isa()?;
        let mut slab = CodeSlab::new()?;
        let trampoline = compile_entry_trampoline(isa.as_ref(), &mut slab)?;
        let fn_table: Vec<AtomicUsize> = (0..MAX_FN_TABLE_SLOTS)
            .map(|_| AtomicUsize::new(0))
            .collect();
        Ok(Arc::new(Self {
            isa,
            trampoline,
            slab: Mutex::new(slab),
            cache: Mutex::new(FxHashMap::default()),
            fn_table: fn_table.into_boxed_slice(),
            compiled_count: AtomicU64::new(0),
            cache_hits: AtomicU64::new(0),
            fallback_count: AtomicU64::new(0),
        }))
    }

    #[inline]
    pub(crate) fn set_slot(&self, slot: u32, entry_ptr: usize) {
        if let Some(cell) = self.fn_table.get(slot as usize) {
            cell.store(entry_ptr, Ordering::Release);
        }
    }

    #[inline]
    pub(crate) fn clear_slot(&self, slot: u32) {
        if let Some(cell) = self.fn_table.get(slot as usize) {
            cell.store(0, Ordering::Release);
        }
    }

    pub(crate) fn compile_or_get(
        &self,
        wasm_hash: [u8; 32],
        wasm_bytes: &[u8],
    ) -> Result<(CompiledSidecarModule, SidecarHitKind), SidecarError> {
        if let Ok(cache) = self.cache.lock()
            && let Some(&hit) = cache.get(&wasm_hash)
        {
            self.cache_hits.fetch_add(1, Ordering::Relaxed);
            return Ok((hit, SidecarHitKind::MemoryHit));
        }

        let (artifacts, entry_idx, hit_kind) = if let Some((a, ei)) = load_scbin_disk(&wasm_hash) {
            (a, ei, SidecarHitKind::DiskHit)
        } else {
            let (a, ei) = match compile_wasm_module(self.isa.as_ref(), wasm_bytes) {
                Ok(res) => res,
                Err(err) => {
                    self.fallback_count.fetch_add(1, Ordering::Relaxed);
                    return Err(err);
                }
            };
            save_scbin_disk(&wasm_hash, &a, ei);
            (a, ei, SidecarHitKind::Fresh)
        };

        let (entry_ptr, native_bytes) = {
            let mut slab = self
                .slab
                .lock()
                .map_err(|_| SidecarError::Alloc("slab mutex poisoned".into()))?;
            slab.emit_module(&artifacts, entry_idx)?
        };

        let compiled = CompiledSidecarModule {
            entry_ptr,
            native_bytes,
        };
        if let Ok(mut cache) = self.cache.lock() {
            cache.insert(wasm_hash, compiled);
        }
        self.compiled_count.fetch_add(1, Ordering::Relaxed);
        Ok((compiled, hit_kind))
    }

    /// Wrap a Sidecar-compiled native slot into a stock Wasmtime host `Func`
    /// installable directly into `env.table[slot]` with zero `Instance::new`.
    pub(crate) fn wrap_slot_func<T: Send + 'static>(
        self: &Arc<Self>,
        mut store: impl AsContextMut<Data = T>,
        memory: SharedMemory,
        table: Table,
        entry_ptr: usize,
    ) -> Func {
        let engine = Arc::clone(self);
        let mem_base = memory.data().as_ptr() as *mut u8 as usize;
        let trampoline = engine.trampoline;
        Func::wrap(
            &mut store,
            move |caller: Caller<'_, T>, x: i64, cpu: i64, irqp: i64, jl: i64| -> i64 {
                let mut bridge = StoreBridge { caller, table };
                let mut ctx = SidecarCtx {
                    fn_table_ptr: engine.fn_table.as_ptr(),
                    fn_table_len: engine.fn_table.len() as u32,
                    _pad: 0,
                    wasm_call_helper: wasm_call_table_trampoline::<T> as *const () as usize,
                    store_bridge: (&mut bridge as *mut StoreBridge<'_, T>).cast::<c_void>(),
                };
                unsafe {
                    trampoline(
                        entry_ptr,
                        &mut ctx as *mut SidecarCtx,
                        mem_base as *mut u8,
                        x,
                        cpu,
                        irqp,
                        jl,
                    )
                }
            },
        )
    }
}

// ---- Wasm → CLIF single-pass translator (skips wasmparser::Validator) -----------------

thread_local! {
    static TL_CLIF_CTX: RefCell<(Context, FunctionBuilderContext)> =
        RefCell::new((Context::new(), FunctionBuilderContext::new()));
}

fn valtype_to_clif(vt: ValType) -> Result<Type, SidecarError> {
    match vt {
        ValType::I32 => Ok(types::I32),
        ValType::I64 => Ok(types::I64),
        ValType::F32 => Ok(types::F32),
        ValType::F64 => Ok(types::F64),
        ValType::V128 => Ok(types::I8X16),
        _ => Err(SidecarError::Unsupported("non-numeric valtype")),
    }
}

fn make_tail_sig(ptr_ty: Type, ft: &FuncType) -> Result<Signature, SidecarError> {
    let mut sig = Signature::new(CallConv::Tail);
    sig.params.push(AbiParam::new(ptr_ty)); // ctx
    sig.params.push(AbiParam::new(ptr_ty)); // mem_base
    for &p in ft.params() {
        sig.params.push(AbiParam::new(valtype_to_clif(p)?));
    }
    for &r in ft.results() {
        sig.returns.push(AbiParam::new(valtype_to_clif(r)?));
    }
    Ok(sig)
}

fn compile_wasm_module(
    isa: &dyn TargetIsa,
    wasm_bytes: &[u8],
) -> Result<(Vec<CompiledFuncArtifact>, usize), SidecarError> {
    let mut wasm_types: Vec<FuncType> = Vec::new();
    let mut func_type_indices: Vec<u32> = Vec::new();
    let mut entry_func_idx: Option<usize> = None;
    let mut bodies: Vec<wasmparser::FunctionBody<'_>> = Vec::new();

    for payload in Parser::new(0).parse_all(wasm_bytes) {
        let payload = payload.map_err(|e| SidecarError::Codegen(e.to_string()))?;
        match payload {
            Payload::Version { .. } | Payload::CustomSection(_) | Payload::End(_) => {}
            Payload::TypeSection(reader) => {
                for rec in reader {
                    let rec = rec.map_err(|e| SidecarError::Codegen(e.to_string()))?;
                    for st in rec.into_types() {
                        match st.composite_type.inner {
                            wasmparser::CompositeInnerType::Func(ft) => wasm_types.push(ft),
                            _ => return Err(SidecarError::Unsupported("non-func type")),
                        }
                    }
                }
            }
            Payload::ImportSection(reader) => {
                for imp_grp in reader {
                    let imp_grp = imp_grp.map_err(|e| SidecarError::Codegen(e.to_string()))?;
                    let check_ty = |ty: wasmparser::TypeRef| -> Result<(), SidecarError> {
                        match ty {
                            wasmparser::TypeRef::Memory(mt) => {
                                if mt.memory64 {
                                    return Err(SidecarError::Unsupported("memory64"));
                                }
                                Ok(())
                            }
                            wasmparser::TypeRef::Table(_) => Ok(()),
                            _ => Err(SidecarError::Unsupported("unexpected import kind")),
                        }
                    };
                    match imp_grp {
                        wasmparser::Imports::Single(_, imp) => check_ty(imp.ty)?,
                        wasmparser::Imports::Compact1 { items, .. } => {
                            for item in items {
                                let item = item.map_err(|e| SidecarError::Codegen(e.to_string()))?;
                                check_ty(item.ty)?;
                            }
                        }
                        wasmparser::Imports::Compact2 { ty, .. } => check_ty(ty)?,
                    }
                }
            }
            Payload::FunctionSection(reader) => {
                for idx in reader {
                    let idx = idx.map_err(|e| SidecarError::Codegen(e.to_string()))?;
                    func_type_indices.push(idx);
                }
            }
            Payload::GlobalSection(reader) => {
                if reader.count() > 0 {
                    return Err(SidecarError::Unsupported("module globals"));
                }
            }
            Payload::ExportSection(reader) => {
                for exp in reader {
                    let exp = exp.map_err(|e| SidecarError::Codegen(e.to_string()))?;
                    if exp.name == "f" && exp.kind == wasmparser::ExternalKind::Func {
                        entry_func_idx = Some(exp.index as usize);
                    }
                }
            }
            Payload::CodeSectionStart { count, .. } => {
                bodies.reserve(count as usize);
            }
            Payload::CodeSectionEntry(body) => {
                bodies.push(body);
            }
            _ => return Err(SidecarError::Unsupported("unexpected wasm section")),
        }
    }

    let entry_idx = entry_func_idx.ok_or(SidecarError::Unsupported("missing export f"))?;
    if bodies.len() != func_type_indices.len() || entry_idx >= bodies.len() {
        return Err(SidecarError::Codegen("function/body count mismatch".into()));
    }
    // Export `f` must be `(i64, i64, i64, i64) -> i64`.
    let entry_ft = wasm_types
        .get(func_type_indices[entry_idx] as usize)
        .ok_or(SidecarError::Codegen("bad entry type index".into()))?;
    if entry_ft.params() != [ValType::I64; 4] || entry_ft.results() != [ValType::I64] {
        return Err(SidecarError::Unsupported("non-standard export f signature"));
    }

    let compile_one = |(fi, body): (usize, &wasmparser::FunctionBody<'_>)| -> Result<CompiledFuncArtifact, SidecarError> {
        let ft = wasm_types
            .get(func_type_indices[fi] as usize)
            .ok_or(SidecarError::Codegen("bad func type index".into()))?;
        TL_CLIF_CTX.with(|cell| {
            let mut borrow = cell.borrow_mut();
            let (ctx, fb_ctx) = &mut *borrow;
            ctx.clear();
            let res = translate_and_compile_func(
                isa,
                ctx,
                fb_ctx,
                &wasm_types,
                &func_type_indices,
                ft,
                body,
            );
            if res.is_err() {
                *fb_ctx = FunctionBuilderContext::new();
            }
            res
        })
    };

    let artifacts: Vec<CompiledFuncArtifact> = if bodies.len() >= 4 {
        use rayon::prelude::*;
        bodies
            .par_iter()
            .enumerate()
            .map(compile_one)
            .collect::<Result<Vec<_>, _>>()?
    } else {
        bodies
            .iter()
            .enumerate()
            .map(compile_one)
            .collect::<Result<Vec<_>, _>>()?
    };

    Ok((artifacts, entry_idx))
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum FrameKind {
    Function,
    Block,
    Loop,
    If,
}

struct ControlFrame {
    kind: FrameKind,
    /// Stack height at entry to this control frame (excluding block params).
    stack_base: usize,
    /// Result types produced when leaving this frame normally or via `br` (for non-loop).
    result_types: smallvec::SmallVec<[Type; 2]>,
    /// Target block for `br` (loop header for `Loop`, merge block for `Block`/`If`/`Function`).
    br_target: Block,
    /// Merge block after `end` (same as `br_target` except for `Loop`).
    merge_block: Block,
    /// `else` block for `If` frames (valid until `Operator::Else` switches to it).
    else_block: Option<Block>,
    /// Whether the current instruction stream inside this frame is unreachable.
    unreachable: bool,
    /// Whether the frame itself was entered in an unreachable state.
    entry_unreachable: bool,
    /// Whether `merge_block` is reachable from at least one edge.
    merge_reachable: bool,
}

struct FuncTranslator<'a, 'b> {
    builder: FunctionBuilder<'a>,
    ptr_ty: Type,
    wasm_types: &'b [FuncType],
    func_type_indices: &'b [u32],
    ctx_val: Value,
    mem_base: Value,
    sig_tail_f: SigRef,
    sig_wasm_helper: SigRef,
    local_func_refs: HashMap<u32, FuncRef>,
    local_vars: Vec<Variable>,
    local_types: Vec<Type>,
    is_single_func: bool,
    stack: Vec<Value>,
    frames: Vec<ControlFrame>,
    /// Depth of unreachable nested frames (when > 0, skip emitting CLIF ops).
    dead_depth: usize,
}

impl<'a, 'b> FuncTranslator<'a, 'b> {
    #[inline]
    fn is_unreachable(&self) -> bool {
        self.dead_depth > 0 || self.frames.last().is_some_and(|f| f.unreachable)
    }

    #[inline]
    fn push(&mut self, v: Value) {
        self.stack.push(v);
    }

    #[inline]
    fn pop(&mut self) -> Result<Value, SidecarError> {
        self.stack
            .pop()
            .ok_or_else(|| SidecarError::Codegen("wasm value stack underflow".into()))
    }

    #[inline]
    fn pop_n(&mut self, n: usize) -> Result<Vec<Value>, SidecarError> {
        if self.stack.len() < n {
            return Err(SidecarError::Codegen("wasm value stack underflow".into()));
        }
        let start = self.stack.len() - n;
        Ok(self.stack.drain(start..).collect())
    }

    #[inline]
    fn coerce_vec(&mut self, v: Value, ty: Type) -> Value {
        let cur = self.builder.func.dfg.value_type(v);
        if cur == ty {
            v
        } else {
            self.builder.ins().bitcast(
                ty,
                MemFlagsData::new().with_endianness(Endianness::Little),
                v,
            )
        }
    }

    #[inline]
    fn ensure_v128_i8x16(&mut self, v: Value) -> Value {
        self.coerce_vec(v, types::I8X16)
    }

    #[inline]
    fn mem_addr(&mut self, memarg: &MemArg) -> Result<(Value, i32), SidecarError> {
        if memarg.target != wasmparser::MemArgTarget::Memory(0) {
            return Err(SidecarError::Unsupported("non-zero memory index"));
        }
        let addr32 = self.pop()?;
        let addr64 = self.builder.ins().uextend(self.ptr_ty, addr32);
        let base = self.builder.ins().iadd(self.mem_base, addr64);
        if let Ok(off32) = i32::try_from(memarg.offset) {
            Ok((base, off32))
        } else if memarg.offset < (1u64 << 32) {
            let ea = self.builder.ins().iadd_imm_s(base, memarg.offset as i64);
            Ok((ea, 0))
        } else {
            Err(SidecarError::Unsupported("memory offset >= 4 GiB"))
        }
    }

    #[inline]
    fn trusted_mem_flags() -> MemFlagsData {
        MemFlagsData::new().with_notrap()
    }

    #[inline]
    fn ctx_mem_flags() -> MemFlagsData {
        MemFlagsData::trusted()
    }

    #[inline]
    fn atomic_mem_flags() -> MemFlagsData {
        MemFlagsData::new().with_notrap()
    }

    fn block_result_types(&self, bt: BlockType) -> Result<smallvec::SmallVec<[Type; 2]>, SidecarError> {
        let mut res = smallvec::SmallVec::new();
        match bt {
            BlockType::Empty => {}
            BlockType::Type(vt) => res.push(valtype_to_clif(vt)?),
            BlockType::FuncType(idx) => {
                let ft = self
                    .wasm_types
                    .get(idx as usize)
                    .ok_or_else(|| SidecarError::Codegen("bad block type idx".into()))?;
                if !ft.params().is_empty() {
                    return Err(SidecarError::Unsupported("block params"));
                }
                for &r in ft.results() {
                    res.push(valtype_to_clif(r)?);
                }
            }
        }
        Ok(res)
    }

    fn get_local_func_ref(&mut self, func_idx: u32) -> Result<FuncRef, SidecarError> {
        if let Some(&fr) = self.local_func_refs.get(&func_idx) {
            return Ok(fr);
        }
        let type_idx = *self
            .func_type_indices
            .get(func_idx as usize)
            .ok_or_else(|| SidecarError::Codegen("bad call func_idx".into()))?;
        let ft = self
            .wasm_types
            .get(type_idx as usize)
            .ok_or_else(|| SidecarError::Codegen("bad call type_idx".into()))?;
        let sig = make_tail_sig(self.ptr_ty, ft)?;
        let sig_ref = self.builder.import_signature(sig);
        let name_ref = self.builder.func.declare_imported_user_function(UserExternalName {
            namespace: 0,
            index: func_idx,
        });
        let fr = self
            .builder
            .import_function(cranelift_codegen::ir::ExtFuncData {
                name: ExternalName::user(name_ref),
                signature: sig_ref,
                colocated: true,
                patchable: false,
            });
        self.local_func_refs.insert(func_idx, fr);
        Ok(fr)
    }

    fn br_target_info(&self, depth: u32) -> Result<(Block, usize, bool), SidecarError> {
        let len = self.frames.len();
        let d = depth as usize;
        if d >= len {
            return Err(SidecarError::Codegen("branch depth out of bounds".into()));
        }
        let frame = &self.frames[len - 1 - d];
        let arity = if frame.kind == FrameKind::Loop {
            0
        } else {
            frame.result_types.len()
        };
        Ok((frame.br_target, arity, frame.kind == FrameKind::Loop))
    }

    fn mark_target_reachable(&mut self, depth: u32) {
        let idx = self.frames.len() - 1 - depth as usize;
        if self.frames[idx].kind != FrameKind::Loop {
            self.frames[idx].merge_reachable = true;
        }
    }

    fn translate_op(&mut self, op: &Operator<'_>) -> Result<(), SidecarError> {
        // Handle control-flow structure even inside unreachable regions.
        if self.is_unreachable() {
            match op {
                Operator::Block { .. } | Operator::Loop { .. } | Operator::If { .. } => {
                    self.dead_depth += 1;
                    return Ok(());
                }
                Operator::Else => {
                    if self.dead_depth > 0 {
                        return Ok(());
                    }
                    // Matching `Else` for the active `If` frame whose `then` branch ended unreachable!
                    let frame = self
                        .frames
                        .last_mut()
                        .ok_or_else(|| SidecarError::Codegen("else with empty frame stack".into()))?;
                    if frame.kind != FrameKind::If {
                        return Err(SidecarError::Codegen("else outside if".into()));
                    }
                    let else_blk = frame
                        .else_block
                        .take()
                        .ok_or_else(|| SidecarError::Codegen("duplicate else".into()))?;
                    self.stack.truncate(frame.stack_base);
                    if !frame.entry_unreachable {
                        frame.unreachable = false;
                        self.builder.switch_to_block(else_blk);
                        self.builder.seal_block(else_blk);
                    }
                    return Ok(());
                }
                Operator::End => {
                    if self.dead_depth > 0 {
                        self.dead_depth -= 1;
                        return Ok(());
                    }
                    return self.finish_frame();
                }
                _ => return Ok(()),
            }
        }

        match *op {
            Operator::Nop => {}
            Operator::Unreachable => {
                self.builder.ins().trap(cranelift_codegen::ir::TrapCode::unwrap_user(1));
                if let Some(frame) = self.frames.last_mut() {
                    frame.unreachable = true;
                }
            }
            Operator::Drop => {
                let _ = self.pop()?;
            }
            Operator::Select | Operator::TypedSelect { .. } => {
                let cond = self.pop()?;
                let fval = self.pop()?;
                let tval = self.pop()?;
                let r = self.builder.ins().select(cond, tval, fval);
                self.push(r);
            }

            // ---- Structured control flow ----------------------------------------------
            Operator::Block { blockty } => {
                let res_tys = self.block_result_types(blockty)?;
                let merge = self.builder.create_block();
                for &ty in &res_tys {
                    self.builder.append_block_param(merge, ty);
                }
                self.frames.push(ControlFrame {
                    kind: FrameKind::Block,
                    stack_base: self.stack.len(),
                    result_types: res_tys,
                    br_target: merge,
                    merge_block: merge,
                    else_block: None,
                    unreachable: false,
                    entry_unreachable: false,
                    merge_reachable: false,
                });
            }
            Operator::Loop { blockty } => {
                let res_tys = self.block_result_types(blockty)?;
                let header = self.builder.create_block();
                let merge = self.builder.create_block();
                for &ty in &res_tys {
                    self.builder.append_block_param(merge, ty);
                }
                self.builder.ins().jump(header, &[]);
                self.builder.switch_to_block(header);
                self.frames.push(ControlFrame {
                    kind: FrameKind::Loop,
                    stack_base: self.stack.len(),
                    result_types: res_tys,
                    br_target: header,
                    merge_block: merge,
                    else_block: None,
                    unreachable: false,
                    entry_unreachable: false,
                    merge_reachable: false,
                });
            }
            Operator::If { blockty } => {
                let cond = self.pop()?;
                let res_tys = self.block_result_types(blockty)?;
                let then_blk = self.builder.create_block();
                let else_blk = self.builder.create_block();
                let merge = self.builder.create_block();
                for &ty in &res_tys {
                    self.builder.append_block_param(merge, ty);
                }
                self.builder
                    .ins()
                    .brif(cond, then_blk, &[], else_blk, &[]);
                self.builder.switch_to_block(then_blk);
                self.builder.seal_block(then_blk);
                self.frames.push(ControlFrame {
                    kind: FrameKind::If,
                    stack_base: self.stack.len(),
                    result_types: res_tys,
                    br_target: merge,
                    merge_block: merge,
                    else_block: Some(else_blk),
                    unreachable: false,
                    entry_unreachable: false,
                    merge_reachable: false,
                });
            }
            Operator::Else => {
                let frame_idx = self.frames.len() - 1;
                if self.frames[frame_idx].kind != FrameKind::If {
                    return Err(SidecarError::Codegen("else outside if".into()));
                }
                let arity = self.frames[frame_idx].result_types.len();
                let merge = self.frames[frame_idx].merge_block;
                let stack_base = self.frames[frame_idx].stack_base;
                let args: Vec<BlockArg> = self
                    .pop_n(arity)?
                    .into_iter()
                    .map(BlockArg::Value)
                    .collect();
                self.builder.ins().jump(merge, &args);
                self.frames[frame_idx].merge_reachable = true;
                self.stack.truncate(stack_base);
                let else_blk = self.frames[frame_idx]
                    .else_block
                    .take()
                    .ok_or_else(|| SidecarError::Codegen("duplicate else".into()))?;
                self.builder.switch_to_block(else_blk);
                self.builder.seal_block(else_blk);
            }
            Operator::End => {
                self.finish_frame()?;
            }
            Operator::Br { relative_depth } => {
                let (target, arity, _) = self.br_target_info(relative_depth)?;
                let args: Vec<BlockArg> = self
                    .pop_n(arity)?
                    .into_iter()
                    .map(BlockArg::Value)
                    .collect();
                self.builder.ins().jump(target, &args);
                self.mark_target_reachable(relative_depth);
                if let Some(frame) = self.frames.last_mut() {
                    frame.unreachable = true;
                }
            }
            Operator::BrIf { relative_depth } => {
                let cond = self.pop()?;
                let (target, arity, _) = self.br_target_info(relative_depth)?;
                let args: Vec<BlockArg> = if arity == 0 {
                    Vec::new()
                } else {
                    let start = self.stack.len().checked_sub(arity).ok_or_else(|| {
                        SidecarError::Codegen("br_if stack underflow".into())
                    })?;
                    self.stack[start..]
                        .iter()
                        .copied()
                        .map(BlockArg::Value)
                        .collect()
                };
                let cont = self.builder.create_block();
                self.builder.ins().brif(cond, target, &args, cont, &[]);
                self.mark_target_reachable(relative_depth);
                self.builder.switch_to_block(cont);
                self.builder.seal_block(cont);
            }
            Operator::BrTable { ref targets } => {
                let idx = self.pop()?;
                let default_depth = targets.default();
                let (def_blk, arity, _) = self.br_target_info(default_depth)?;
                let args: Vec<BlockArg> = self
                    .pop_n(arity)?
                    .into_iter()
                    .map(BlockArg::Value)
                    .collect();
                self.mark_target_reachable(default_depth);
                let def_call = self.builder.func.dfg.block_call(def_blk, &args);
                let mut jt_targets = Vec::new();
                for t in targets.targets() {
                    let d = t.map_err(|e| SidecarError::Codegen(e.to_string()))?;
                    let (tb, _, _) = self.br_target_info(d)?;
                    self.mark_target_reachable(d);
                    jt_targets.push(self.builder.func.dfg.block_call(tb, &args));
                }
                let jt = self
                    .builder
                    .create_jump_table(JumpTableData::new(def_call, &jt_targets));
                self.builder.ins().br_table(idx, jt);
                if let Some(frame) = self.frames.last_mut() {
                    frame.unreachable = true;
                }
            }
            Operator::Return => {
                let arity = self.frames[0].result_types.len();
                let vals = self.pop_n(arity)?;
                self.builder.ins().return_(&vals);
                if let Some(frame) = self.frames.last_mut() {
                    frame.unreachable = true;
                }
            }

            // ---- Calls ----------------------------------------------------------------
            Operator::Call { function_index } => {
                let type_idx = *self
                    .func_type_indices
                    .get(function_index as usize)
                    .ok_or_else(|| SidecarError::Codegen("bad call index".into()))?;
                let ft = &self.wasm_types[type_idx as usize];
                let nargs = ft.params().len();
                let nres = ft.results().len();
                let wasm_args = self.pop_n(nargs)?;
                let mut call_args = Vec::with_capacity(2 + nargs);
                call_args.push(self.ctx_val);
                call_args.push(self.mem_base);
                call_args.extend(wasm_args);
                let fr = self.get_local_func_ref(function_index)?;
                let inst = self.builder.ins().call(fr, &call_args);
                for i in 0..nres {
                    let r = self.builder.inst_results(inst)[i];
                    self.push(r);
                }
            }
            Operator::ReturnCall { function_index } => {
                let type_idx = *self
                    .func_type_indices
                    .get(function_index as usize)
                    .ok_or_else(|| SidecarError::Codegen("bad return_call index".into()))?;
                let nargs = self.wasm_types[type_idx as usize].params().len();
                let wasm_args = self.pop_n(nargs)?;
                let mut call_args = Vec::with_capacity(2 + nargs);
                call_args.push(self.ctx_val);
                call_args.push(self.mem_base);
                call_args.extend(wasm_args);
                let fr = self.get_local_func_ref(function_index)?;
                self.builder.ins().return_call(fr, &call_args);
                if let Some(frame) = self.frames.last_mut() {
                    frame.unreachable = true;
                }
            }
            Operator::CallIndirect {
                type_index,
                table_index,
            } => {
                if table_index != 0 {
                    return Err(SidecarError::Unsupported("non-zero table_index"));
                }
                // `call_indirect` re-enters Wasmtime's async fiber (`jitGeneric` / `jitFp`).
                // Only fall back for 1-function self-loops calling `call_indirect` inside
                // their tight loop (e.g. legacy unkernel `dgemm` calling `jitFp` 2M times),
                // keeping multi-function V2 regions (`awk` `evaluate()`) 100% in Sidecar!
                if self.is_single_func && self.frames.iter().any(|f| f.kind == FrameKind::Loop) {
                    return Err(SidecarError::Unsupported("single-func call_indirect inside loop"));
                }
                let ft = self
                    .wasm_types
                    .get(type_index as usize)
                    .ok_or_else(|| SidecarError::Codegen("bad call_indirect type".into()))?;
                if ft.params() != [ValType::I64; 4] || ft.results() != [ValType::I64] {
                    return Err(SidecarError::Unsupported("non-standard call_indirect sig"));
                }
                let idx = self.pop()?;
                let a = self.pop_n(4)?;
                let flags = Self::ctx_mem_flags();
                let helper = self
                    .builder
                    .ins()
                    .load(self.ptr_ty, flags, self.ctx_val, CTX_OFF_WASM_CALL_HELPER);
                let bridge = self
                    .builder
                    .ins()
                    .load(self.ptr_ty, flags, self.ctx_val, CTX_OFF_STORE_BRIDGE);
                let inst = self.builder.ins().call_indirect(
                    self.sig_wasm_helper,
                    helper,
                    &[bridge, idx, a[0], a[1], a[2], a[3]],
                );
                let res = self.builder.inst_results(inst)[0];
                self.push(res);
            }
            Operator::ReturnCallIndirect {
                type_index,
                table_index,
            } => {
                if table_index != 0 {
                    return Err(SidecarError::Unsupported("non-zero table_index"));
                }
                let ft = self
                    .wasm_types
                    .get(type_index as usize)
                    .ok_or_else(|| SidecarError::Codegen("bad return_call_indirect type".into()))?;
                if ft.params() != [ValType::I64; 4] || ft.results() != [ValType::I64] {
                    return Err(SidecarError::Unsupported(
                        "non-standard return_call_indirect sig",
                    ));
                }
                let idx = self.pop()?;
                let a = self.pop_n(4)?;
                let flags = Self::ctx_mem_flags();
                let tbl_len = self
                    .builder
                    .ins()
                    .load(types::I32, flags, self.ctx_val, CTX_OFF_FN_TABLE_LEN);
                let in_bounds = self
                    .builder
                    .ins()
                    .icmp(IntCC::UnsignedLessThan, idx, tbl_len);

                let check_ptr_blk = self.builder.create_block();
                let native_tail_blk = self.builder.create_block();
                let fallback_blk = self.builder.create_block();
                self.builder.append_block_param(native_tail_blk, self.ptr_ty);

                self.builder
                    .ins()
                    .brif(in_bounds, check_ptr_blk, &[], fallback_blk, &[]);

                self.builder.switch_to_block(check_ptr_blk);
                self.builder.seal_block(check_ptr_blk);
                let tbl_ptr = self
                    .builder
                    .ins()
                    .load(self.ptr_ty, flags, self.ctx_val, CTX_OFF_FN_TABLE_PTR);
                let idx64 = self.builder.ins().uextend(self.ptr_ty, idx);
                let off = self.builder.ins().ishl_imm_u(idx64, 3);
                let slot_addr = self.builder.ins().iadd(tbl_ptr, off);
                let fn_ptr = self
                    .builder
                    .ins()
                    .load(self.ptr_ty, flags, slot_addr, 0);
                let has_native = self.builder.ins().icmp_imm_s(IntCC::NotEqual, fn_ptr, 0);
                self.builder.ins().brif(
                    has_native,
                    native_tail_blk,
                    &[BlockArg::Value(fn_ptr)],
                    fallback_blk,
                    &[],
                );

                // Hot path: 1-cycle native indirect tail jump!
                self.builder.switch_to_block(native_tail_blk);
                self.builder.seal_block(native_tail_blk);
                let target_ptr = self.builder.block_params(native_tail_blk)[0];
                self.builder.ins().return_call_indirect(
                    self.sig_tail_f,
                    target_ptr,
                    &[self.ctx_val, self.mem_base, a[0], a[1], a[2], a[3]],
                );

                // Cold fallback: return `(jl << 8) | KWEMU_CODE_CHAIN` to `kwemu::enter()`.
                self.builder.switch_to_block(fallback_blk);
                self.builder.seal_block(fallback_blk);
                let jl_shl = self.builder.ins().ishl_imm_u(a[3], 8);
                let chain_ret = self.builder.ins().bor_imm_u(jl_shl, KWEMU_CODE_CHAIN);
                self.builder.ins().return_(&[chain_ret]);

                if let Some(frame) = self.frames.last_mut() {
                    frame.unreachable = true;
                }
            }

            // ---- Locals ---------------------------------------------------------------
            Operator::LocalGet { local_index } => {
                let v = self.builder.use_var(self.local_vars[local_index as usize]);
                self.push(v);
            }
            Operator::LocalSet { local_index } => {
                let v = self.pop()?;
                let expected = self.local_types[local_index as usize];
                let v = if expected.is_vector() {
                    self.coerce_vec(v, expected)
                } else {
                    v
                };
                self.builder.def_var(self.local_vars[local_index as usize], v);
            }
            Operator::LocalTee { local_index } => {
                let v = self.pop()?;
                let expected = self.local_types[local_index as usize];
                let v = if expected.is_vector() {
                    self.coerce_vec(v, expected)
                } else {
                    v
                };
                self.builder.def_var(self.local_vars[local_index as usize], v);
                self.push(v);
            }

            // ---- Constants ------------------------------------------------------------
            Operator::I32Const { value } => {
                let v = self.builder.ins().iconst(types::I32, i64::from(value));
                self.push(v);
            }
            Operator::I64Const { value } => {
                let v = self.builder.ins().iconst(types::I64, value);
                self.push(v);
            }
            Operator::F32Const { value } => {
                let v = self.builder.ins().f32const(f32::from_bits(value.bits()));
                self.push(v);
            }
            Operator::F64Const { value } => {
                let v = self.builder.ins().f64const(f64::from_bits(value.bits()));
                self.push(v);
            }

            // ---- Scalar Memory Loads / Stores -----------------------------------------
            Operator::I32Load { ref memarg } => {
                let (ea, off) = self.mem_addr(memarg)?;
                let v = self
                    .builder
                    .ins()
                    .load(types::I32, Self::trusted_mem_flags(), ea, off);
                self.push(v);
            }
            Operator::I64Load { ref memarg } => {
                let (ea, off) = self.mem_addr(memarg)?;
                let v = self
                    .builder
                    .ins()
                    .load(types::I64, Self::trusted_mem_flags(), ea, off);
                self.push(v);
            }
            Operator::F32Load { ref memarg } => {
                let (ea, off) = self.mem_addr(memarg)?;
                let v = self
                    .builder
                    .ins()
                    .load(types::F32, Self::trusted_mem_flags(), ea, off);
                self.push(v);
            }
            Operator::F64Load { ref memarg } => {
                let (ea, off) = self.mem_addr(memarg)?;
                let v = self
                    .builder
                    .ins()
                    .load(types::F64, Self::trusted_mem_flags(), ea, off);
                self.push(v);
            }
            Operator::I32Load8S { ref memarg } => {
                let (ea, off) = self.mem_addr(memarg)?;
                let v = self
                    .builder
                    .ins()
                    .sload8(types::I32, Self::trusted_mem_flags(), ea, off);
                self.push(v);
            }
            Operator::I32Load8U { ref memarg } => {
                let (ea, off) = self.mem_addr(memarg)?;
                let v = self
                    .builder
                    .ins()
                    .uload8(types::I32, Self::trusted_mem_flags(), ea, off);
                self.push(v);
            }
            Operator::I32Load16S { ref memarg } => {
                let (ea, off) = self.mem_addr(memarg)?;
                let v = self
                    .builder
                    .ins()
                    .sload16(types::I32, Self::trusted_mem_flags(), ea, off);
                self.push(v);
            }
            Operator::I32Load16U { ref memarg } => {
                let (ea, off) = self.mem_addr(memarg)?;
                let v = self
                    .builder
                    .ins()
                    .uload16(types::I32, Self::trusted_mem_flags(), ea, off);
                self.push(v);
            }
            Operator::I64Load8S { ref memarg } => {
                let (ea, off) = self.mem_addr(memarg)?;
                let v = self
                    .builder
                    .ins()
                    .sload8(types::I64, Self::trusted_mem_flags(), ea, off);
                self.push(v);
            }
            Operator::I64Load8U { ref memarg } => {
                let (ea, off) = self.mem_addr(memarg)?;
                let v = self
                    .builder
                    .ins()
                    .uload8(types::I64, Self::trusted_mem_flags(), ea, off);
                self.push(v);
            }
            Operator::I64Load16S { ref memarg } => {
                let (ea, off) = self.mem_addr(memarg)?;
                let v = self
                    .builder
                    .ins()
                    .sload16(types::I64, Self::trusted_mem_flags(), ea, off);
                self.push(v);
            }
            Operator::I64Load16U { ref memarg } => {
                let (ea, off) = self.mem_addr(memarg)?;
                let v = self
                    .builder
                    .ins()
                    .uload16(types::I64, Self::trusted_mem_flags(), ea, off);
                self.push(v);
            }
            Operator::I64Load32S { ref memarg } => {
                let (ea, off) = self.mem_addr(memarg)?;
                let v = self
                    .builder
                    .ins()
                    .sload32(Self::trusted_mem_flags(), ea, off);
                self.push(v);
            }
            Operator::I64Load32U { ref memarg } => {
                let (ea, off) = self.mem_addr(memarg)?;
                let v = self
                    .builder
                    .ins()
                    .uload32(Self::trusted_mem_flags(), ea, off);
                self.push(v);
            }
            Operator::I32Store { ref memarg }
            | Operator::I64Store { ref memarg }
            | Operator::F32Store { ref memarg }
            | Operator::F64Store { ref memarg } => {
                let val = self.pop()?;
                let (ea, off) = self.mem_addr(memarg)?;
                self.builder
                    .ins()
                    .store(Self::trusted_mem_flags(), val, ea, off);
            }
            Operator::I32Store8 { ref memarg } | Operator::I64Store8 { ref memarg } => {
                let val = self.pop()?;
                let (ea, off) = self.mem_addr(memarg)?;
                self.builder
                    .ins()
                    .istore8(Self::trusted_mem_flags(), val, ea, off);
            }
            Operator::I32Store16 { ref memarg } | Operator::I64Store16 { ref memarg } => {
                let val = self.pop()?;
                let (ea, off) = self.mem_addr(memarg)?;
                self.builder
                    .ins()
                    .istore16(Self::trusted_mem_flags(), val, ea, off);
            }
            Operator::I64Store32 { ref memarg } => {
                let val = self.pop()?;
                let (ea, off) = self.mem_addr(memarg)?;
                self.builder
                    .ins()
                    .istore32(Self::trusted_mem_flags(), val, ea, off);
            }

            // ---- Atomics --------------------------------------------------------------
            Operator::I32AtomicLoad { ref memarg } => {
                let (ea, off) = self.mem_addr(memarg)?;
                let ptr = if off == 0 {
                    ea
                } else {
                    self.builder.ins().iadd_imm_s(ea, i64::from(off))
                };
                let v = self
                    .builder
                    .ins()
                    .atomic_load(types::I32, Self::atomic_mem_flags(), ptr);
                self.push(v);
            }
            Operator::I64AtomicLoad { ref memarg } => {
                let (ea, off) = self.mem_addr(memarg)?;
                let ptr = if off == 0 {
                    ea
                } else {
                    self.builder.ins().iadd_imm_s(ea, i64::from(off))
                };
                let v = self
                    .builder
                    .ins()
                    .atomic_load(types::I64, Self::atomic_mem_flags(), ptr);
                self.push(v);
            }
            Operator::I32AtomicLoad8U { ref memarg } => {
                let (ea, off) = self.mem_addr(memarg)?;
                let ptr = if off == 0 { ea } else { self.builder.ins().iadd_imm_s(ea, i64::from(off)) };
                let b = self.builder.ins().atomic_load(types::I8, Self::atomic_mem_flags(), ptr);
                let v = self.builder.ins().uextend(types::I32, b);
                self.push(v);
            }
            Operator::I32AtomicLoad16U { ref memarg } => {
                let (ea, off) = self.mem_addr(memarg)?;
                let ptr = if off == 0 { ea } else { self.builder.ins().iadd_imm_s(ea, i64::from(off)) };
                let b = self.builder.ins().atomic_load(types::I16, Self::atomic_mem_flags(), ptr);
                let v = self.builder.ins().uextend(types::I32, b);
                self.push(v);
            }
            Operator::I64AtomicLoad8U { ref memarg } => {
                let (ea, off) = self.mem_addr(memarg)?;
                let ptr = if off == 0 { ea } else { self.builder.ins().iadd_imm_s(ea, i64::from(off)) };
                let b = self.builder.ins().atomic_load(types::I8, Self::atomic_mem_flags(), ptr);
                let v = self.builder.ins().uextend(types::I64, b);
                self.push(v);
            }
            Operator::I64AtomicLoad16U { ref memarg } => {
                let (ea, off) = self.mem_addr(memarg)?;
                let ptr = if off == 0 { ea } else { self.builder.ins().iadd_imm_s(ea, i64::from(off)) };
                let b = self.builder.ins().atomic_load(types::I16, Self::atomic_mem_flags(), ptr);
                let v = self.builder.ins().uextend(types::I64, b);
                self.push(v);
            }
            Operator::I64AtomicLoad32U { ref memarg } => {
                let (ea, off) = self.mem_addr(memarg)?;
                let ptr = if off == 0 { ea } else { self.builder.ins().iadd_imm_s(ea, i64::from(off)) };
                let b = self.builder.ins().atomic_load(types::I32, Self::atomic_mem_flags(), ptr);
                let v = self.builder.ins().uextend(types::I64, b);
                self.push(v);
            }
            Operator::I32AtomicStore { ref memarg } | Operator::I64AtomicStore { ref memarg } => {
                let val = self.pop()?;
                let (ea, off) = self.mem_addr(memarg)?;
                let ptr = if off == 0 { ea } else { self.builder.ins().iadd_imm_s(ea, i64::from(off)) };
                self.builder.ins().atomic_store(Self::atomic_mem_flags(), val, ptr);
            }
            Operator::I32AtomicStore8 { ref memarg } | Operator::I64AtomicStore8 { ref memarg } => {
                let val = self.pop()?;
                let b = self.builder.ins().ireduce(types::I8, val);
                let (ea, off) = self.mem_addr(memarg)?;
                let ptr = if off == 0 { ea } else { self.builder.ins().iadd_imm_s(ea, i64::from(off)) };
                self.builder.ins().atomic_store(Self::atomic_mem_flags(), b, ptr);
            }
            Operator::I32AtomicStore16 { ref memarg } | Operator::I64AtomicStore16 { ref memarg } => {
                let val = self.pop()?;
                let b = self.builder.ins().ireduce(types::I16, val);
                let (ea, off) = self.mem_addr(memarg)?;
                let ptr = if off == 0 { ea } else { self.builder.ins().iadd_imm_s(ea, i64::from(off)) };
                self.builder.ins().atomic_store(Self::atomic_mem_flags(), b, ptr);
            }
            Operator::I64AtomicStore32 { ref memarg } => {
                let val = self.pop()?;
                let b = self.builder.ins().ireduce(types::I32, val);
                let (ea, off) = self.mem_addr(memarg)?;
                let ptr = if off == 0 { ea } else { self.builder.ins().iadd_imm_s(ea, i64::from(off)) };
                self.builder.ins().atomic_store(Self::atomic_mem_flags(), b, ptr);
            }
            Operator::I32AtomicRmwAdd { ref memarg } => self.emit_rmw(types::I32, types::I32, AtomicRmwOp::Add, memarg)?,
            Operator::I64AtomicRmwAdd { ref memarg } => self.emit_rmw(types::I64, types::I64, AtomicRmwOp::Add, memarg)?,
            Operator::I32AtomicRmwSub { ref memarg } => self.emit_rmw(types::I32, types::I32, AtomicRmwOp::Sub, memarg)?,
            Operator::I64AtomicRmwSub { ref memarg } => self.emit_rmw(types::I64, types::I64, AtomicRmwOp::Sub, memarg)?,
            Operator::I32AtomicRmwAnd { ref memarg } => self.emit_rmw(types::I32, types::I32, AtomicRmwOp::And, memarg)?,
            Operator::I64AtomicRmwAnd { ref memarg } => self.emit_rmw(types::I64, types::I64, AtomicRmwOp::And, memarg)?,
            Operator::I32AtomicRmwOr { ref memarg } => self.emit_rmw(types::I32, types::I32, AtomicRmwOp::Or, memarg)?,
            Operator::I64AtomicRmwOr { ref memarg } => self.emit_rmw(types::I64, types::I64, AtomicRmwOp::Or, memarg)?,
            Operator::I32AtomicRmwXor { ref memarg } => self.emit_rmw(types::I32, types::I32, AtomicRmwOp::Xor, memarg)?,
            Operator::I64AtomicRmwXor { ref memarg } => self.emit_rmw(types::I64, types::I64, AtomicRmwOp::Xor, memarg)?,
            Operator::I32AtomicRmwXchg { ref memarg } => self.emit_rmw(types::I32, types::I32, AtomicRmwOp::Xchg, memarg)?,
            Operator::I64AtomicRmwXchg { ref memarg } => self.emit_rmw(types::I64, types::I64, AtomicRmwOp::Xchg, memarg)?,
            Operator::I32AtomicRmwCmpxchg { ref memarg } => self.emit_cas(types::I32, types::I32, memarg)?,
            Operator::I64AtomicRmwCmpxchg { ref memarg } => self.emit_cas(types::I64, types::I64, memarg)?,
            Operator::AtomicFence { .. } => {
                self.builder.ins().fence();
            }

            // ---- Integer Comparisons --------------------------------------------------
            Operator::I32Eqz | Operator::I64Eqz => {
                let a = self.pop()?;
                let c = self.builder.ins().icmp_imm_s(IntCC::Equal, a, 0);
                let r = self.builder.ins().uextend(types::I32, c);
                self.push(r);
            }
            Operator::I32Eq | Operator::I64Eq => self.emit_icmp(IntCC::Equal)?,
            Operator::I32Ne | Operator::I64Ne => self.emit_icmp(IntCC::NotEqual)?,
            Operator::I32LtS | Operator::I64LtS => self.emit_icmp(IntCC::SignedLessThan)?,
            Operator::I32LtU | Operator::I64LtU => self.emit_icmp(IntCC::UnsignedLessThan)?,
            Operator::I32GtS | Operator::I64GtS => self.emit_icmp(IntCC::SignedGreaterThan)?,
            Operator::I32GtU | Operator::I64GtU => self.emit_icmp(IntCC::UnsignedGreaterThan)?,
            Operator::I32LeS | Operator::I64LeS => self.emit_icmp(IntCC::SignedLessThanOrEqual)?,
            Operator::I32LeU | Operator::I64LeU => self.emit_icmp(IntCC::UnsignedLessThanOrEqual)?,
            Operator::I32GeS | Operator::I64GeS => self.emit_icmp(IntCC::SignedGreaterThanOrEqual)?,
            Operator::I32GeU | Operator::I64GeU => self.emit_icmp(IntCC::UnsignedGreaterThanOrEqual)?,

            // ---- Float Comparisons ----------------------------------------------------
            Operator::F32Eq | Operator::F64Eq => self.emit_fcmp(FloatCC::Equal)?,
            Operator::F32Ne | Operator::F64Ne => self.emit_fcmp(FloatCC::NotEqual)?,
            Operator::F32Lt | Operator::F64Lt => self.emit_fcmp(FloatCC::LessThan)?,
            Operator::F32Gt | Operator::F64Gt => self.emit_fcmp(FloatCC::GreaterThan)?,
            Operator::F32Le | Operator::F64Le => self.emit_fcmp(FloatCC::LessThanOrEqual)?,
            Operator::F32Ge | Operator::F64Ge => self.emit_fcmp(FloatCC::GreaterThanOrEqual)?,

            // ---- Integer ALU ----------------------------------------------------------
            Operator::I32Clz | Operator::I64Clz => {
                let a = self.pop()?;
                let r = self.builder.ins().clz(a);
                self.push(r);
            }
            Operator::I32Ctz | Operator::I64Ctz => {
                let a = self.pop()?;
                let r = self.builder.ins().ctz(a);
                self.push(r);
            }
            Operator::I32Popcnt | Operator::I64Popcnt => {
                let a = self.pop()?;
                let r = self.builder.ins().popcnt(a);
                self.push(r);
            }
            Operator::I32Add | Operator::I64Add => {
                let (b, a) = (self.pop()?, self.pop()?);
                let r = self.builder.ins().iadd(a, b);
                self.push(r);
            }
            Operator::I32Sub | Operator::I64Sub => {
                let (b, a) = (self.pop()?, self.pop()?);
                let r = self.builder.ins().isub(a, b);
                self.push(r);
            }
            Operator::I32Mul | Operator::I64Mul => {
                let (b, a) = (self.pop()?, self.pop()?);
                let r = self.builder.ins().imul(a, b);
                self.push(r);
            }
            Operator::I32DivS | Operator::I64DivS => {
                let (b, a) = (self.pop()?, self.pop()?);
                let r = self.builder.ins().sdiv(a, b);
                self.push(r);
            }
            Operator::I32DivU | Operator::I64DivU => {
                let (b, a) = (self.pop()?, self.pop()?);
                let r = self.builder.ins().udiv(a, b);
                self.push(r);
            }
            Operator::I32RemS | Operator::I64RemS => {
                let (b, a) = (self.pop()?, self.pop()?);
                let r = self.builder.ins().srem(a, b);
                self.push(r);
            }
            Operator::I32RemU | Operator::I64RemU => {
                let (b, a) = (self.pop()?, self.pop()?);
                let r = self.builder.ins().urem(a, b);
                self.push(r);
            }
            Operator::I32And | Operator::I64And => {
                let (b, a) = (self.pop()?, self.pop()?);
                let r = self.builder.ins().band(a, b);
                self.push(r);
            }
            Operator::I32Or | Operator::I64Or => {
                let (b, a) = (self.pop()?, self.pop()?);
                let r = self.builder.ins().bor(a, b);
                self.push(r);
            }
            Operator::I32Xor | Operator::I64Xor => {
                let (b, a) = (self.pop()?, self.pop()?);
                let r = self.builder.ins().bxor(a, b);
                self.push(r);
            }
            Operator::I32Shl | Operator::I64Shl => {
                let (b, a) = (self.pop()?, self.pop()?);
                let r = self.builder.ins().ishl(a, b);
                self.push(r);
            }
            Operator::I32ShrS | Operator::I64ShrS => {
                let (b, a) = (self.pop()?, self.pop()?);
                let r = self.builder.ins().sshr(a, b);
                self.push(r);
            }
            Operator::I32ShrU | Operator::I64ShrU => {
                let (b, a) = (self.pop()?, self.pop()?);
                let r = self.builder.ins().ushr(a, b);
                self.push(r);
            }
            Operator::I32Rotl | Operator::I64Rotl => {
                let (b, a) = (self.pop()?, self.pop()?);
                let r = self.builder.ins().rotl(a, b);
                self.push(r);
            }
            Operator::I32Rotr | Operator::I64Rotr => {
                let (b, a) = (self.pop()?, self.pop()?);
                let r = self.builder.ins().rotr(a, b);
                self.push(r);
            }
            Operator::I64MulWideS => {
                let (b, a) = (self.pop()?, self.pop()?);
                let lo = self.builder.ins().imul(a, b);
                let hi = self.builder.ins().smulhi(a, b);
                self.push(lo);
                self.push(hi);
            }
            Operator::I64MulWideU => {
                let (b, a) = (self.pop()?, self.pop()?);
                let lo = self.builder.ins().imul(a, b);
                let hi = self.builder.ins().umulhi(a, b);
                self.push(lo);
                self.push(hi);
            }

            // ---- Float ALU ------------------------------------------------------------
            Operator::F32Abs | Operator::F64Abs => {
                let a = self.pop()?;
                let r = self.builder.ins().fabs(a);
                self.push(r);
            }
            Operator::F32Neg | Operator::F64Neg => {
                let a = self.pop()?;
                let r = self.builder.ins().fneg(a);
                self.push(r);
            }
            Operator::F32Ceil | Operator::F64Ceil => {
                let a = self.pop()?;
                let r = self.builder.ins().ceil(a);
                self.push(r);
            }
            Operator::F32Floor | Operator::F64Floor => {
                let a = self.pop()?;
                let r = self.builder.ins().floor(a);
                self.push(r);
            }
            Operator::F32Trunc | Operator::F64Trunc => {
                let a = self.pop()?;
                let r = self.builder.ins().trunc(a);
                self.push(r);
            }
            Operator::F32Nearest | Operator::F64Nearest => {
                let a = self.pop()?;
                let r = self.builder.ins().nearest(a);
                self.push(r);
            }
            Operator::F32Sqrt | Operator::F64Sqrt => {
                let a = self.pop()?;
                let r = self.builder.ins().sqrt(a);
                self.push(r);
            }
            Operator::F32Add | Operator::F64Add => {
                let (b, a) = (self.pop()?, self.pop()?);
                let r = self.builder.ins().fadd(a, b);
                self.push(r);
            }
            Operator::F32Sub | Operator::F64Sub => {
                let (b, a) = (self.pop()?, self.pop()?);
                let r = self.builder.ins().fsub(a, b);
                self.push(r);
            }
            Operator::F32Mul | Operator::F64Mul => {
                let (b, a) = (self.pop()?, self.pop()?);
                let r = self.builder.ins().fmul(a, b);
                self.push(r);
            }
            Operator::F32Div | Operator::F64Div => {
                let (b, a) = (self.pop()?, self.pop()?);
                let r = self.builder.ins().fdiv(a, b);
                self.push(r);
            }
            Operator::F32Min | Operator::F64Min => {
                let (b, a) = (self.pop()?, self.pop()?);
                let r = self.builder.ins().fmin(a, b);
                self.push(r);
            }
            Operator::F32Max | Operator::F64Max => {
                let (b, a) = (self.pop()?, self.pop()?);
                let r = self.builder.ins().fmax(a, b);
                self.push(r);
            }
            Operator::F32Copysign | Operator::F64Copysign => {
                let (b, a) = (self.pop()?, self.pop()?);
                let r = self.builder.ins().fcopysign(a, b);
                self.push(r);
            }

            // ---- Conversions & Sign Extensions ----------------------------------------
            Operator::I32WrapI64 => {
                let a = self.pop()?;
                let r = self.builder.ins().ireduce(types::I32, a);
                self.push(r);
            }
            Operator::I64ExtendI32S => {
                let a = self.pop()?;
                let r = self.builder.ins().sextend(types::I64, a);
                self.push(r);
            }
            Operator::I64ExtendI32U => {
                let a = self.pop()?;
                let r = self.builder.ins().uextend(types::I64, a);
                self.push(r);
            }
            Operator::I32Extend8S => {
                let a = self.pop()?;
                let sh = self.builder.ins().ishl_imm_u(a, 24);
                let r = self.builder.ins().sshr_imm_u(sh, 24);
                self.push(r);
            }
            Operator::I32Extend16S => {
                let a = self.pop()?;
                let sh = self.builder.ins().ishl_imm_u(a, 16);
                let r = self.builder.ins().sshr_imm_u(sh, 16);
                self.push(r);
            }
            Operator::I64Extend8S => {
                let a = self.pop()?;
                let sh = self.builder.ins().ishl_imm_u(a, 56);
                let r = self.builder.ins().sshr_imm_u(sh, 56);
                self.push(r);
            }
            Operator::I64Extend16S => {
                let a = self.pop()?;
                let sh = self.builder.ins().ishl_imm_u(a, 48);
                let r = self.builder.ins().sshr_imm_u(sh, 48);
                self.push(r);
            }
            Operator::I64Extend32S => {
                let a = self.pop()?;
                let sh = self.builder.ins().ishl_imm_u(a, 32);
                let r = self.builder.ins().sshr_imm_u(sh, 32);
                self.push(r);
            }
            Operator::I32TruncF32S | Operator::I32TruncF64S | Operator::I32TruncSatF32S | Operator::I32TruncSatF64S => {
                let a = self.pop()?;
                let r = self.builder.ins().fcvt_to_sint_sat(types::I32, a);
                self.push(r);
            }
            Operator::I32TruncF32U | Operator::I32TruncF64U | Operator::I32TruncSatF32U | Operator::I32TruncSatF64U => {
                let a = self.pop()?;
                let r = self.builder.ins().fcvt_to_uint_sat(types::I32, a);
                self.push(r);
            }
            Operator::I64TruncF32S | Operator::I64TruncF64S | Operator::I64TruncSatF32S | Operator::I64TruncSatF64S => {
                let a = self.pop()?;
                let r = self.builder.ins().fcvt_to_sint_sat(types::I64, a);
                self.push(r);
            }
            Operator::I64TruncF32U | Operator::I64TruncF64U | Operator::I64TruncSatF32U | Operator::I64TruncSatF64U => {
                let a = self.pop()?;
                let r = self.builder.ins().fcvt_to_uint_sat(types::I64, a);
                self.push(r);
            }
            Operator::F32ConvertI32S | Operator::F32ConvertI64S => {
                let a = self.pop()?;
                let r = self.builder.ins().fcvt_from_sint(types::F32, a);
                self.push(r);
            }
            Operator::F32ConvertI32U | Operator::F32ConvertI64U => {
                let a = self.pop()?;
                let r = self.builder.ins().fcvt_from_uint(types::F32, a);
                self.push(r);
            }
            Operator::F64ConvertI32S | Operator::F64ConvertI64S => {
                let a = self.pop()?;
                let r = self.builder.ins().fcvt_from_sint(types::F64, a);
                self.push(r);
            }
            Operator::F64ConvertI32U | Operator::F64ConvertI64U => {
                let a = self.pop()?;
                let r = self.builder.ins().fcvt_from_uint(types::F64, a);
                self.push(r);
            }
            Operator::F32DemoteF64 => {
                let a = self.pop()?;
                let r = self.builder.ins().fdemote(types::F32, a);
                self.push(r);
            }
            Operator::F64PromoteF32 => {
                let a = self.pop()?;
                let r = self.builder.ins().fpromote(types::F64, a);
                self.push(r);
            }
            Operator::I32ReinterpretF32 => {
                let a = self.pop()?;
                let r = self.builder.ins().bitcast(types::I32, MemFlagsData::new(), a);
                self.push(r);
            }
            Operator::I64ReinterpretF64 => {
                let a = self.pop()?;
                let r = self.builder.ins().bitcast(types::I64, MemFlagsData::new(), a);
                self.push(r);
            }
            Operator::F32ReinterpretI32 => {
                let a = self.pop()?;
                let r = self.builder.ins().bitcast(types::F32, MemFlagsData::new(), a);
                self.push(r);
            }
            Operator::F64ReinterpretI64 => {
                let a = self.pop()?;
                let r = self.builder.ins().bitcast(types::F64, MemFlagsData::new(), a);
                self.push(r);
            }

            // ---- SIMD (v128) — hot ops covering real kwemu corpus ---------------------
            Operator::V128Const { ref value } => {
                let c = self
                    .builder
                    .func
                    .dfg
                    .constants
                    .insert(ConstantData::from(value.bytes().as_slice()));
                let v = self.builder.ins().vconst(types::I8X16, c);
                self.push(v);
            }
            Operator::V128Load { ref memarg } => {
                let (ea, off) = self.mem_addr(memarg)?;
                let v = self
                    .builder
                    .ins()
                    .load(types::I8X16, Self::trusted_mem_flags(), ea, off);
                self.push(v);
            }
            Operator::V128Store { ref memarg } => {
                let val = self.pop()?;
                let val = self.ensure_v128_i8x16(val);
                let (ea, off) = self.mem_addr(memarg)?;
                self.builder
                    .ins()
                    .store(Self::trusted_mem_flags(), val, ea, off);
            }
            Operator::V128Load64Zero { ref memarg } => {
                let (ea, off) = self.mem_addr(memarg)?;
                let lo = self
                    .builder
                    .ins()
                    .load(types::I64, Self::trusted_mem_flags(), ea, off);
                let zero = self.builder.ins().iconst(types::I64, 0);
                let zv = self.builder.ins().splat(types::I64X2, zero);
                let v = self.builder.ins().insertlane(zv, lo, 0);
                let v = self.ensure_v128_i8x16(v);
                self.push(v);
            }
            Operator::V128Load32Zero { ref memarg } => {
                let (ea, off) = self.mem_addr(memarg)?;
                let lo = self
                    .builder
                    .ins()
                    .load(types::I32, Self::trusted_mem_flags(), ea, off);
                let zero = self.builder.ins().iconst(types::I32, 0);
                let zv = self.builder.ins().splat(types::I32X4, zero);
                let v = self.builder.ins().insertlane(zv, lo, 0);
                let v = self.ensure_v128_i8x16(v);
                self.push(v);
            }
            Operator::V128Store64Lane { ref memarg, lane } => {
                let vec = self.pop()?;
                let vec = self.coerce_vec(vec, types::I64X2);
                let val = self.builder.ins().extractlane(vec, lane);
                let (ea, off) = self.mem_addr(memarg)?;
                self.builder
                    .ins()
                    .store(Self::trusted_mem_flags(), val, ea, off);
            }
            Operator::V128Store32Lane { ref memarg, lane } => {
                let vec = self.pop()?;
                let vec = self.coerce_vec(vec, types::I32X4);
                let val = self.builder.ins().extractlane(vec, lane);
                let (ea, off) = self.mem_addr(memarg)?;
                self.builder
                    .ins()
                    .store(Self::trusted_mem_flags(), val, ea, off);
            }
            Operator::V128Load64Lane { ref memarg, lane } => {
                let vec = self.pop()?;
                let vec = self.coerce_vec(vec, types::I64X2);
                let (ea, off) = self.mem_addr(memarg)?;
                let val = self
                    .builder
                    .ins()
                    .load(types::I64, Self::trusted_mem_flags(), ea, off);
                let r = self.builder.ins().insertlane(vec, val, lane);
                let r = self.ensure_v128_i8x16(r);
                self.push(r);
            }
            Operator::V128Load32Lane { ref memarg, lane } => {
                let vec = self.pop()?;
                let vec = self.coerce_vec(vec, types::I32X4);
                let (ea, off) = self.mem_addr(memarg)?;
                let val = self
                    .builder
                    .ins()
                    .load(types::I32, Self::trusted_mem_flags(), ea, off);
                let r = self.builder.ins().insertlane(vec, val, lane);
                let r = self.ensure_v128_i8x16(r);
                self.push(r);
            }
            Operator::V128Load64Splat { ref memarg } => {
                let (ea, off) = self.mem_addr(memarg)?;
                let val = self
                    .builder
                    .ins()
                    .load(types::I64, Self::trusted_mem_flags(), ea, off);
                let r = self.builder.ins().splat(types::I64X2, val);
                let r = self.ensure_v128_i8x16(r);
                self.push(r);
            }
            Operator::V128Load32Splat { ref memarg } => {
                let (ea, off) = self.mem_addr(memarg)?;
                let val = self
                    .builder
                    .ins()
                    .load(types::I32, Self::trusted_mem_flags(), ea, off);
                let r = self.builder.ins().splat(types::I32X4, val);
                let r = self.ensure_v128_i8x16(r);
                self.push(r);
            }
            Operator::V128Not => {
                let a = self.pop()?;
                let a = self.ensure_v128_i8x16(a);
                let r = self.builder.ins().bnot(a);
                self.push(r);
            }
            Operator::V128And => {
                let (b, a) = (self.pop()?, self.pop()?);
                let (a, b) = (self.ensure_v128_i8x16(a), self.ensure_v128_i8x16(b));
                let r = self.builder.ins().band(a, b);
                self.push(r);
            }
            Operator::V128AndNot => {
                let (b, a) = (self.pop()?, self.pop()?);
                let (a, b) = (self.ensure_v128_i8x16(a), self.ensure_v128_i8x16(b));
                let r = self.builder.ins().band_not(a, b);
                self.push(r);
            }
            Operator::V128Or => {
                let (b, a) = (self.pop()?, self.pop()?);
                let (a, b) = (self.ensure_v128_i8x16(a), self.ensure_v128_i8x16(b));
                let r = self.builder.ins().bor(a, b);
                self.push(r);
            }
            Operator::V128Xor => {
                let (b, a) = (self.pop()?, self.pop()?);
                let (a, b) = (self.ensure_v128_i8x16(a), self.ensure_v128_i8x16(b));
                let r = self.builder.ins().bxor(a, b);
                self.push(r);
            }
            Operator::V128Bitselect => {
                let c = self.pop()?;
                let v2 = self.pop()?;
                let v1 = self.pop()?;
                let (c, v1, v2) = (
                    self.ensure_v128_i8x16(c),
                    self.ensure_v128_i8x16(v1),
                    self.ensure_v128_i8x16(v2),
                );
                let r = self.builder.ins().bitselect(c, v1, v2);
                self.push(r);
            }
            Operator::V128AnyTrue => {
                let a = self.pop()?;
                let a = self.ensure_v128_i8x16(a);
                let b = self.builder.ins().vany_true(a);
                let r = self.builder.ins().uextend(types::I32, b);
                self.push(r);
            }
            Operator::I8x16Shuffle { lanes } => {
                let (b, a) = (self.pop()?, self.pop()?);
                let (a, b) = (self.ensure_v128_i8x16(a), self.ensure_v128_i8x16(b));
                let imm: Immediate = self.builder.func.dfg.immediates.push(lanes.as_slice().into());
                let r = self.builder.ins().shuffle(a, b, imm);
                self.push(r);
            }
            Operator::I8x16Swizzle => {
                let (b, a) = (self.pop()?, self.pop()?);
                let (a, b) = (self.ensure_v128_i8x16(a), self.ensure_v128_i8x16(b));
                let r = self.builder.ins().swizzle(a, b);
                self.push(r);
            }
            Operator::I8x16Splat => {
                let a = self.pop()?;
                let b = self.builder.ins().ireduce(types::I8, a);
                let r = self.builder.ins().splat(types::I8X16, b);
                self.push(r);
            }
            Operator::I16x8Splat => {
                let a = self.pop()?;
                let b = self.builder.ins().ireduce(types::I16, a);
                let r = self.builder.ins().splat(types::I16X8, b);
                let r = self.ensure_v128_i8x16(r);
                self.push(r);
            }
            Operator::I32x4Splat => {
                let a = self.pop()?;
                let r = self.builder.ins().splat(types::I32X4, a);
                let r = self.ensure_v128_i8x16(r);
                self.push(r);
            }
            Operator::I64x2Splat => {
                let a = self.pop()?;
                let r = self.builder.ins().splat(types::I64X2, a);
                let r = self.ensure_v128_i8x16(r);
                self.push(r);
            }
            Operator::F32x4Splat => {
                let a = self.pop()?;
                let r = self.builder.ins().splat(types::F32X4, a);
                let r = self.ensure_v128_i8x16(r);
                self.push(r);
            }
            Operator::F64x2Splat => {
                let a = self.pop()?;
                let r = self.builder.ins().splat(types::F64X2, a);
                let r = self.ensure_v128_i8x16(r);
                self.push(r);
            }
            Operator::I8x16ExtractLaneS { lane } => {
                let v = self.pop()?;
                let v = self.ensure_v128_i8x16(v);
                let b = self.builder.ins().extractlane(v, lane);
                let r = self.builder.ins().sextend(types::I32, b);
                self.push(r);
            }
            Operator::I8x16ExtractLaneU { lane } => {
                let v = self.pop()?;
                let v = self.ensure_v128_i8x16(v);
                let b = self.builder.ins().extractlane(v, lane);
                let r = self.builder.ins().uextend(types::I32, b);
                self.push(r);
            }
            Operator::I16x8ExtractLaneS { lane } => {
                let v = self.pop()?;
                let v = self.coerce_vec(v, types::I16X8);
                let b = self.builder.ins().extractlane(v, lane);
                let r = self.builder.ins().sextend(types::I32, b);
                self.push(r);
            }
            Operator::I16x8ExtractLaneU { lane } => {
                let v = self.pop()?;
                let v = self.coerce_vec(v, types::I16X8);
                let b = self.builder.ins().extractlane(v, lane);
                let r = self.builder.ins().uextend(types::I32, b);
                self.push(r);
            }
            Operator::I32x4ExtractLane { lane } => {
                let v = self.pop()?;
                let v = self.coerce_vec(v, types::I32X4);
                let r = self.builder.ins().extractlane(v, lane);
                self.push(r);
            }
            Operator::I64x2ExtractLane { lane } => {
                let v = self.pop()?;
                let v = self.coerce_vec(v, types::I64X2);
                let r = self.builder.ins().extractlane(v, lane);
                self.push(r);
            }
            Operator::F32x4ExtractLane { lane } => {
                let v = self.pop()?;
                let v = self.coerce_vec(v, types::F32X4);
                let r = self.builder.ins().extractlane(v, lane);
                self.push(r);
            }
            Operator::F64x2ExtractLane { lane } => {
                let v = self.pop()?;
                let v = self.coerce_vec(v, types::F64X2);
                let r = self.builder.ins().extractlane(v, lane);
                self.push(r);
            }
            Operator::I8x16ReplaceLane { lane } => {
                let val = self.pop()?;
                let b = self.builder.ins().ireduce(types::I8, val);
                let v = self.pop()?;
                let v = self.ensure_v128_i8x16(v);
                let r = self.builder.ins().insertlane(v, b, lane);
                self.push(r);
            }
            Operator::I16x8ReplaceLane { lane } => {
                let val = self.pop()?;
                let b = self.builder.ins().ireduce(types::I16, val);
                let v = self.pop()?;
                let v = self.coerce_vec(v, types::I16X8);
                let r = self.builder.ins().insertlane(v, b, lane);
                let r = self.ensure_v128_i8x16(r);
                self.push(r);
            }
            Operator::I32x4ReplaceLane { lane } => {
                let val = self.pop()?;
                let v = self.pop()?;
                let v = self.coerce_vec(v, types::I32X4);
                let r = self.builder.ins().insertlane(v, val, lane);
                let r = self.ensure_v128_i8x16(r);
                self.push(r);
            }
            Operator::I64x2ReplaceLane { lane } => {
                let val = self.pop()?;
                let v = self.pop()?;
                let v = self.coerce_vec(v, types::I64X2);
                let r = self.builder.ins().insertlane(v, val, lane);
                let r = self.ensure_v128_i8x16(r);
                self.push(r);
            }
            Operator::F32x4ReplaceLane { lane } => {
                let val = self.pop()?;
                let v = self.pop()?;
                let v = self.coerce_vec(v, types::F32X4);
                let r = self.builder.ins().insertlane(v, val, lane);
                let r = self.ensure_v128_i8x16(r);
                self.push(r);
            }
            Operator::F64x2ReplaceLane { lane } => {
                let val = self.pop()?;
                let v = self.pop()?;
                let v = self.coerce_vec(v, types::F64X2);
                let r = self.builder.ins().insertlane(v, val, lane);
                let r = self.ensure_v128_i8x16(r);
                self.push(r);
            }
            Operator::I8x16Eq => self.emit_vec_icmp(types::I8X16, IntCC::Equal)?,
            Operator::I8x16Ne => self.emit_vec_icmp(types::I8X16, IntCC::NotEqual)?,
            Operator::I16x8Eq => self.emit_vec_icmp(types::I16X8, IntCC::Equal)?,
            Operator::I32x4Eq => self.emit_vec_icmp(types::I32X4, IntCC::Equal)?,
            Operator::I32x4Ne => self.emit_vec_icmp(types::I32X4, IntCC::NotEqual)?,
            Operator::I64x2Eq => self.emit_vec_icmp(types::I64X2, IntCC::Equal)?,
            Operator::I8x16MinU => {
                let (b, a) = (self.pop()?, self.pop()?);
                let (a, b) = (self.ensure_v128_i8x16(a), self.ensure_v128_i8x16(b));
                let r = self.builder.ins().umin(a, b);
                self.push(r);
            }
            Operator::I8x16MaxU => {
                let (b, a) = (self.pop()?, self.pop()?);
                let (a, b) = (self.ensure_v128_i8x16(a), self.ensure_v128_i8x16(b));
                let r = self.builder.ins().umax(a, b);
                self.push(r);
            }
            Operator::I32x4MaxU => {
                let (b, a) = (self.pop()?, self.pop()?);
                let (a, b) = (self.coerce_vec(a, types::I32X4), self.coerce_vec(b, types::I32X4));
                let r = self.builder.ins().umax(a, b);
                let r = self.ensure_v128_i8x16(r);
                self.push(r);
            }
            Operator::I32x4MinU => {
                let (b, a) = (self.pop()?, self.pop()?);
                let (a, b) = (self.coerce_vec(a, types::I32X4), self.coerce_vec(b, types::I32X4));
                let r = self.builder.ins().umin(a, b);
                let r = self.ensure_v128_i8x16(r);
                self.push(r);
            }
            Operator::I8x16ShrU => {
                let (s, v) = (self.pop()?, self.pop()?);
                let v = self.ensure_v128_i8x16(v);
                let r = self.builder.ins().ushr(v, s);
                self.push(r);
            }
            Operator::I8x16Shl => {
                let (s, v) = (self.pop()?, self.pop()?);
                let v = self.ensure_v128_i8x16(v);
                let r = self.builder.ins().ishl(v, s);
                self.push(r);
            }
            Operator::I32x4Add => self.emit_vec_bin(types::I32X4, |ins, a, b| ins.iadd(a, b))?,
            Operator::I32x4Sub => self.emit_vec_bin(types::I32X4, |ins, a, b| ins.isub(a, b))?,
            Operator::I64x2Add => self.emit_vec_bin(types::I64X2, |ins, a, b| ins.iadd(a, b))?,
            Operator::I64x2Sub => self.emit_vec_bin(types::I64X2, |ins, a, b| ins.isub(a, b))?,
            Operator::F32x4Add => self.emit_vec_bin(types::F32X4, |ins, a, b| ins.fadd(a, b))?,
            Operator::F32x4Sub => self.emit_vec_bin(types::F32X4, |ins, a, b| ins.fsub(a, b))?,
            Operator::F32x4Mul => self.emit_vec_bin(types::F32X4, |ins, a, b| ins.fmul(a, b))?,
            Operator::F32x4Div => self.emit_vec_bin(types::F32X4, |ins, a, b| ins.fdiv(a, b))?,
            Operator::F64x2Add => self.emit_vec_bin(types::F64X2, |ins, a, b| ins.fadd(a, b))?,
            Operator::F64x2Sub => self.emit_vec_bin(types::F64X2, |ins, a, b| ins.fsub(a, b))?,
            Operator::F64x2Mul => self.emit_vec_bin(types::F64X2, |ins, a, b| ins.fmul(a, b))?,
            Operator::F64x2Div => self.emit_vec_bin(types::F64X2, |ins, a, b| ins.fdiv(a, b))?,
            Operator::F64x2RelaxedMadd => {
                let (c, b, a) = (self.pop()?, self.pop()?, self.pop()?);
                let (a, b, c) = (
                    self.coerce_vec(a, types::F64X2),
                    self.coerce_vec(b, types::F64X2),
                    self.coerce_vec(c, types::F64X2),
                );
                let r = self.builder.ins().fma(a, b, c);
                let r = self.ensure_v128_i8x16(r);
                self.push(r);
            }
            Operator::F64x2RelaxedNmadd => {
                let (c, b, a) = (self.pop()?, self.pop()?, self.pop()?);
                let (a, b, c) = (
                    self.coerce_vec(a, types::F64X2),
                    self.coerce_vec(b, types::F64X2),
                    self.coerce_vec(c, types::F64X2),
                );
                let na = self.builder.ins().fneg(a);
                let r = self.builder.ins().fma(na, b, c);
                let r = self.ensure_v128_i8x16(r);
                self.push(r);
            }
            Operator::F32x4RelaxedMadd => {
                let (c, b, a) = (self.pop()?, self.pop()?, self.pop()?);
                let (a, b, c) = (
                    self.coerce_vec(a, types::F32X4),
                    self.coerce_vec(b, types::F32X4),
                    self.coerce_vec(c, types::F32X4),
                );
                let r = self.builder.ins().fma(a, b, c);
                let r = self.ensure_v128_i8x16(r);
                self.push(r);
            }
            Operator::F32x4RelaxedNmadd => {
                let (c, b, a) = (self.pop()?, self.pop()?, self.pop()?);
                let (a, b, c) = (
                    self.coerce_vec(a, types::F32X4),
                    self.coerce_vec(b, types::F32X4),
                    self.coerce_vec(c, types::F32X4),
                );
                let na = self.builder.ins().fneg(a);
                let r = self.builder.ins().fma(na, b, c);
                let r = self.ensure_v128_i8x16(r);
                self.push(r);
            }

            _ => return Err(SidecarError::Unsupported("unhandled wasm operator")),
        }
        Ok(())
    }

    fn emit_icmp(&mut self, cc: IntCC) -> Result<(), SidecarError> {
        let (b, a) = (self.pop()?, self.pop()?);
        let c = self.builder.ins().icmp(cc, a, b);
        let r = self.builder.ins().uextend(types::I32, c);
        self.push(r);
        Ok(())
    }

    fn emit_fcmp(&mut self, cc: FloatCC) -> Result<(), SidecarError> {
        let (b, a) = (self.pop()?, self.pop()?);
        let c = self.builder.ins().fcmp(cc, a, b);
        let r = self.builder.ins().uextend(types::I32, c);
        self.push(r);
        Ok(())
    }

    fn emit_vec_icmp(&mut self, ty: Type, cc: IntCC) -> Result<(), SidecarError> {
        let (b, a) = (self.pop()?, self.pop()?);
        let (a, b) = (self.coerce_vec(a, ty), self.coerce_vec(b, ty));
        let r = self.builder.ins().icmp(cc, a, b);
        let r = self.ensure_v128_i8x16(r);
        self.push(r);
        Ok(())
    }

    fn emit_vec_bin<F>(&mut self, ty: Type, f: F) -> Result<(), SidecarError>
    where
        F: FnOnce(cranelift_frontend::FuncInstBuilder<'_, '_>, Value, Value) -> Value,
    {
        let (b, a) = (self.pop()?, self.pop()?);
        let (a, b) = (self.coerce_vec(a, ty), self.coerce_vec(b, ty));
        let r = f(self.builder.ins(), a, b);
        let r = self.ensure_v128_i8x16(r);
        self.push(r);
        Ok(())
    }

    fn emit_rmw(
        &mut self,
        mem_ty: Type,
        res_ty: Type,
        op: AtomicRmwOp,
        memarg: &MemArg,
    ) -> Result<(), SidecarError> {
        let val = self.pop()?;
        let val = if self.builder.func.dfg.value_type(val) != mem_ty {
            self.builder.ins().ireduce(mem_ty, val)
        } else {
            val
        };
        let (ea, off) = self.mem_addr(memarg)?;
        let ptr = if off == 0 {
            ea
        } else {
            self.builder.ins().iadd_imm_s(ea, i64::from(off))
        };
        let old = self
            .builder
            .ins()
            .atomic_rmw(mem_ty, Self::atomic_mem_flags(), op, ptr, val);
        let res = if mem_ty != res_ty {
            self.builder.ins().uextend(res_ty, old)
        } else {
            old
        };
        self.push(res);
        Ok(())
    }

    fn emit_cas(&mut self, mem_ty: Type, res_ty: Type, memarg: &MemArg) -> Result<(), SidecarError> {
        let replacement = self.pop()?;
        let expected = self.pop()?;
        let (ea, off) = self.mem_addr(memarg)?;
        let ptr = if off == 0 {
            ea
        } else {
            self.builder.ins().iadd_imm_s(ea, i64::from(off))
        };
        let old = self.builder.ins().atomic_cas(
            Self::atomic_mem_flags(),
            ptr,
            expected,
            replacement,
        );
        let res = if mem_ty != res_ty {
            self.builder.ins().uextend(res_ty, old)
        } else {
            old
        };
        self.push(res);
        Ok(())
    }

    fn finish_frame(&mut self) -> Result<(), SidecarError> {
        let mut frame = self
            .frames
            .pop()
            .ok_or_else(|| SidecarError::Codegen("control frame stack underflow".into()))?;

        // Normal fall-through edge into `merge_block` (or `return` for `FrameKind::Function`).
        if !frame.unreachable {
            let arity = frame.result_types.len();
            let vals = self.pop_n(arity)?;
            if frame.kind == FrameKind::Function {
                self.builder.ins().return_(&vals);
            } else {
                let args: Vec<BlockArg> = vals.into_iter().map(BlockArg::Value).collect();
                self.builder.ins().jump(frame.merge_block, &args);
                frame.merge_reachable = true;
            }
        }

        // If an `If` had no `Else`, connect its `else_block` to `merge_block`.
        if let Some(else_blk) = frame.else_block {
            self.builder.switch_to_block(else_blk);
            self.builder.seal_block(else_blk);
            if !frame.entry_unreachable {
                self.builder.ins().jump(frame.merge_block, &[]);
                frame.merge_reachable = true;
            } else {
                self.builder
                    .ins()
                    .trap(cranelift_codegen::ir::TrapCode::unwrap_user(2));
            }
        }

        // Seal loop header once its body is complete.
        if frame.kind == FrameKind::Loop {
            self.builder.seal_block(frame.br_target);
        }

        self.stack.truncate(frame.stack_base);

        if frame.kind == FrameKind::Function {
            self.builder.seal_block(frame.merge_block);
            if frame.merge_reachable {
                self.builder.switch_to_block(frame.merge_block);
                let ret_vals = self.builder.block_params(frame.merge_block).to_vec();
                self.builder.ins().return_(&ret_vals);
            }
            return Ok(());
        }

        self.builder.switch_to_block(frame.merge_block);
        self.builder.seal_block(frame.merge_block);
        if frame.merge_reachable {
            let params = self.builder.block_params(frame.merge_block).to_vec();
            for p in params {
                self.push(p);
            }
        } else if let Some(frame) = self.frames.last_mut() {
            frame.unreachable = true;
        }
        Ok(())
    }
}

fn translate_and_compile_func(
    isa: &dyn TargetIsa,
    ctx: &mut Context,
    fb_ctx: &mut FunctionBuilderContext,
    wasm_types: &[FuncType],
    func_type_indices: &[u32],
    ft: &FuncType,
    body: &wasmparser::FunctionBody<'_>,
) -> Result<CompiledFuncArtifact, SidecarError> {
    let is_single_func = func_type_indices.len() == 1;
    let ptr_ty = isa.pointer_type();
    ctx.func.signature = make_tail_sig(ptr_ty, ft)?;

    let mut sig_tail_f = Signature::new(CallConv::Tail);
    for ty in [ptr_ty, ptr_ty, types::I64, types::I64, types::I64, types::I64] {
        sig_tail_f.params.push(AbiParam::new(ty));
    }
    sig_tail_f.returns.push(AbiParam::new(types::I64));
    let sig_tail_f_ref = ctx.func.import_signature(sig_tail_f);

    let mut sig_helper = Signature::new(isa.default_call_conv());
    for ty in [
        ptr_ty,
        types::I32,
        types::I64,
        types::I64,
        types::I64,
        types::I64,
    ] {
        sig_helper.params.push(AbiParam::new(ty));
    }
    sig_helper.returns.push(AbiParam::new(types::I64));
    let sig_helper_ref = ctx.func.import_signature(sig_helper);

    {
        let mut builder = FunctionBuilder::new(&mut ctx.func, fb_ctx);
        let entry_block = builder.create_block();
        builder.append_block_params_for_function_params(entry_block);
        builder.switch_to_block(entry_block);
        builder.seal_block(entry_block);

        let entry_params = builder.block_params(entry_block).to_vec();
        let ctx_val = entry_params[0];
        let mem_base = entry_params[1];

        let mut local_vars = Vec::with_capacity(ft.params().len() + 32);
        let mut local_types = Vec::with_capacity(ft.params().len() + 32);
        for (i, &pt) in ft.params().iter().enumerate() {
            let ty = valtype_to_clif(pt)?;
            let var = builder.declare_var(ty);
            builder.def_var(var, entry_params[2 + i]);
            local_vars.push(var);
            local_types.push(ty);
        }

        let locals_reader = body
            .get_locals_reader()
            .map_err(|e| SidecarError::Codegen(e.to_string()))?;
        let mut zero_i32 = None;
        let mut zero_i64 = None;
        let mut zero_f32 = None;
        let mut zero_f64 = None;
        let mut zero_v128 = None;
        for local in locals_reader {
            let (cnt, vt) = local.map_err(|e| SidecarError::Codegen(e.to_string()))?;
            let ty = valtype_to_clif(vt)?;
            let init = match ty {
                types::I32 => *zero_i32.get_or_insert_with(|| builder.ins().iconst(types::I32, 0)),
                types::I64 => *zero_i64.get_or_insert_with(|| builder.ins().iconst(types::I64, 0)),
                types::F32 => *zero_f32.get_or_insert_with(|| builder.ins().f32const(0.0)),
                types::F64 => *zero_f64.get_or_insert_with(|| builder.ins().f64const(0.0)),
                types::I8X16 => *zero_v128.get_or_insert_with(|| {
                    let c = builder
                        .func
                        .dfg
                        .constants
                        .insert(ConstantData::from([0u8; 16].as_slice()));
                    builder.ins().vconst(types::I8X16, c)
                }),
                _ => return Err(SidecarError::Unsupported("unexpected local type")),
            };
            for _ in 0..cnt {
                let var = builder.declare_var(ty);
                builder.def_var(var, init);
                local_vars.push(var);
                local_types.push(ty);
            }
        }

        let fn_merge = builder.create_block();
        let mut res_tys = smallvec::SmallVec::new();
        for &r in ft.results() {
            let ty = valtype_to_clif(r)?;
            builder.append_block_param(fn_merge, ty);
            res_tys.push(ty);
        }

        let mut tr = FuncTranslator {
            builder,
            ptr_ty,
            wasm_types,
            func_type_indices,
            ctx_val,
            mem_base,
            sig_tail_f: sig_tail_f_ref,
            sig_wasm_helper: sig_helper_ref,
            local_func_refs: HashMap::new(),
            local_vars,
            local_types,
            is_single_func,
            stack: Vec::with_capacity(32),
            frames: vec![ControlFrame {
                kind: FrameKind::Function,
                stack_base: 0,
                result_types: res_tys,
                br_target: fn_merge,
                merge_block: fn_merge,
                else_block: None,
                unreachable: false,
                entry_unreachable: false,
                merge_reachable: false,
            }],
            dead_depth: 0,
        };

        let mut ops = body
            .get_operators_reader()
            .map_err(|e| SidecarError::Codegen(e.to_string()))?;
        while !ops.eof() {
            let op = ops
                .read()
                .map_err(|e| SidecarError::Codegen(e.to_string()))?;
            tr.translate_op(&op)?;
        }
        tr.builder.finalize(isa.frontend_config());
    }

    let mut ctrl = Default::default();
    let compiled = ctx
        .compile(isa, &mut ctrl)
        .map_err(|e| SidecarError::Codegen(format!("clif compile failed: {e:?}")))?;
    let code = compiled.code_buffer().to_vec();
    let raw_relocs: Vec<_> = compiled.buffer.relocs().to_vec();

    let mut relocs = Vec::with_capacity(raw_relocs.len());
    for r in &raw_relocs {
        let target = match &r.target {
            MachRelocTarget::ExternalName(ExternalName::User(name_ref)) => {
                let u = &ctx.func.params.user_named_funcs()[*name_ref];
                RelocTarget::LocalFunc(u.index)
            }
            MachRelocTarget::ExternalName(ExternalName::LibCall(lc)) => {
                RelocTarget::LibCall(libcall_to_id(*lc)?)
            }
            other => {
                return Err(SidecarError::Codegen(format!(
                    "unexpected reloc target {other:?}"
                )));
            }
        };
        relocs.push(PendingReloc {
            offset: r.offset,
            kind: r.kind,
            target,
            addend: r.addend,
        });
    }

    Ok(CompiledFuncArtifact { code, relocs })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(unix)]
    use sha2::{Digest, Sha256};
    #[cfg(unix)]
    use wasm_encoder::{
        BlockType as EncBlockType, CodeSection, ExportKind, ExportSection, Function,
        FunctionSection, ImportSection, Instruction as EncInsn, MemArg as EncMemArg, MemoryType,
        Module as EncModule, TableType, TypeSection, ValType as EncVal,
    };

    #[cfg(unix)]
    fn make_simple_kwemu_module() -> Vec<u8> {
        // func 0 (exported "f"): (i64,i64,i64,i64)->i64:
        //   stores x+cpu to mem[0], loads it back, tests block(result i32), tail-calls func 1
        // func 1 (private): (i64,i64,i64,i64)->i64:
        //   returns (x + cpu) * 2 + irqp + jl
        let mut m = EncModule::new();
        let mut types = TypeSection::new();
        types.ty().function([EncVal::I64; 4], [EncVal::I64]);
        m.section(&types);

        let mut imports = ImportSection::new();
        imports.import(
            "env",
            "memory",
            MemoryType {
                minimum: 1,
                maximum: Some(16),
                memory64: false,
                shared: true,
                page_size_log2: None,
            },
        );
        imports.import(
            "env",
            "table",
            TableType {
                element_type: wasm_encoder::RefType::FUNCREF,
                minimum: 1,
                maximum: None,
                table64: false,
                shared: false,
            },
        );
        m.section(&imports);

        let mut funcs = FunctionSection::new();
        funcs.function(0);
        funcs.function(0);
        m.section(&funcs);

        let mut exports = ExportSection::new();
        exports.export("f", ExportKind::Func, 0);
        m.section(&exports);

        let mut code = CodeSection::new();
        // func 0
        let mut f0 = Function::new([(1, EncVal::I64)]);
        f0.instruction(&EncInsn::I32Const(0));
        f0.instruction(&EncInsn::LocalGet(0));
        f0.instruction(&EncInsn::LocalGet(1));
        f0.instruction(&EncInsn::I64Add);
        f0.instruction(&EncInsn::I64Store(EncMemArg {
            offset: 8,
            align: 3,
            target: wasm_encoder::MemArgTarget::Memory(0),
            ordering: None,
        }));
        f0.instruction(&EncInsn::Block(EncBlockType::Result(EncVal::I32)));
        f0.instruction(&EncInsn::I32Const(7));
        f0.instruction(&EncInsn::Br(0));
        f0.instruction(&EncInsn::End);
        f0.instruction(&EncInsn::I64ExtendI32U);
        f0.instruction(&EncInsn::LocalSet(4));
        f0.instruction(&EncInsn::I32Const(0));
        f0.instruction(&EncInsn::I64Load(EncMemArg {
            offset: 8,
            align: 3,
            target: wasm_encoder::MemArgTarget::Memory(0),
            ordering: None,
        }));
        f0.instruction(&EncInsn::LocalGet(4));
        f0.instruction(&EncInsn::LocalGet(2));
        f0.instruction(&EncInsn::LocalGet(3));
        f0.instruction(&EncInsn::ReturnCall(1));
        f0.instruction(&EncInsn::End);
        code.function(&f0);

        // func 1
        let mut f1 = Function::new([]);
        f1.instruction(&EncInsn::LocalGet(0));
        f1.instruction(&EncInsn::LocalGet(1));
        f1.instruction(&EncInsn::I64Add);
        f1.instruction(&EncInsn::LocalGet(2));
        f1.instruction(&EncInsn::I64Add);
        f1.instruction(&EncInsn::LocalGet(3));
        f1.instruction(&EncInsn::I64Add);
        f1.instruction(&EncInsn::End);
        code.function(&f1);

        m.section(&code);
        m.finish()
    }

    #[cfg(unix)]
    #[test]
    fn sidecar_compiles_and_executes_v2_tail_call_and_memory() {
        let engine = SidecarEngine::new().expect("init sidecar engine");
        let wasm = make_simple_kwemu_module();
        let hash: [u8; 32] = Sha256::digest(&wasm).into();
        let (compiled, hit_kind) = engine
            .compile_or_get(hash, &wasm)
            .expect("compile sidecar module");
        assert!(hit_kind == SidecarHitKind::Fresh);
        assert!(compiled.native_bytes > 0);

        let mut mem = vec![0u8; 4096];
        let mut ctx = SidecarCtx {
            fn_table_ptr: engine.fn_table.as_ptr(),
            fn_table_len: engine.fn_table.len() as u32,
            _pad: 0,
            wasm_call_helper: 0,
            store_bridge: ptr::null_mut(),
        };
        let res = unsafe {
            (engine.trampoline)(
                compiled.entry_ptr,
                &mut ctx,
                mem.as_mut_ptr(),
                10,
                20,
                30,
                40,
            )
        };
        // mem[8] = 10 + 20 = 30; block(result i32) = 7; f1(30, 7, 30, 40) = 107.
        assert_eq!(res, 107);
        let stored = i64::from_le_bytes(mem[8..16].try_into().unwrap());
        assert_eq!(stored, 30);
    }

    #[cfg(unix)]
    #[test]
    fn sidecar_compiles_cross_module_return_call_indirect_and_code_chain_fallback() {
        let engine = SidecarEngine::new().expect("init sidecar engine");

        // Callee at slot 5: returns x + cpu + irqp + jl + 1000
        let callee_wasm = {
            let mut m = EncModule::new();
            let mut types = TypeSection::new();
            types.ty().function([EncVal::I64; 4], [EncVal::I64]);
            m.section(&types);
            let mut funcs = FunctionSection::new();
            funcs.function(0);
            m.section(&funcs);
            let mut exports = ExportSection::new();
            exports.export("f", ExportKind::Func, 0);
            m.section(&exports);
            let mut code = CodeSection::new();
            let mut f = Function::new([]);
            f.instruction(&EncInsn::LocalGet(0));
            f.instruction(&EncInsn::LocalGet(1));
            f.instruction(&EncInsn::I64Add);
            f.instruction(&EncInsn::LocalGet(2));
            f.instruction(&EncInsn::I64Add);
            f.instruction(&EncInsn::LocalGet(3));
            f.instruction(&EncInsn::I64Add);
            f.instruction(&EncInsn::I64Const(1000));
            f.instruction(&EncInsn::I64Add);
            f.instruction(&EncInsn::End);
            code.function(&f);
            m.section(&code);
            m.finish()
        };
        let (callee, _) = engine
            .compile_or_get(Sha256::digest(&callee_wasm).into(), &callee_wasm)
            .expect("compile callee");
        engine.set_slot(5, callee.entry_ptr);

        // Caller: return_call_indirect(table 0, type 0, idx = i32.wrap(x)) passing (1, 2, 3, jl)
        let caller_wasm = {
            let mut m = EncModule::new();
            let mut types = TypeSection::new();
            types.ty().function([EncVal::I64; 4], [EncVal::I64]);
            m.section(&types);
            let mut funcs = FunctionSection::new();
            funcs.function(0);
            m.section(&funcs);
            let mut exports = ExportSection::new();
            exports.export("f", ExportKind::Func, 0);
            m.section(&exports);
            let mut code = CodeSection::new();
            let mut f = Function::new([]);
            f.instruction(&EncInsn::I64Const(1));
            f.instruction(&EncInsn::I64Const(2));
            f.instruction(&EncInsn::I64Const(3));
            f.instruction(&EncInsn::LocalGet(3));
            f.instruction(&EncInsn::LocalGet(0));
            f.instruction(&EncInsn::I32WrapI64);
            f.instruction(&EncInsn::ReturnCallIndirect {
                type_index: 0,
                table_index: 0,
            });
            f.instruction(&EncInsn::End);
            code.function(&f);
            m.section(&code);
            m.finish()
        };
        let (caller, _) = engine
            .compile_or_get(Sha256::digest(&caller_wasm).into(), &caller_wasm)
            .expect("compile caller");

        let mut mem = vec![0u8; 64];
        let mut ctx = SidecarCtx {
            fn_table_ptr: engine.fn_table.as_ptr(),
            fn_table_len: engine.fn_table.len() as u32,
            _pad: 0,
            wasm_call_helper: 0,
            store_bridge: ptr::null_mut(),
        };
        // Native hit on slot 5 -> 1 + 2 + 3 + 9 + 1000 = 1015!
        let r_hit = unsafe { (engine.trampoline)(caller.entry_ptr, &mut ctx, mem.as_mut_ptr(), 5, 0, 0, 9) };
        assert_eq!(r_hit, 1015);

        // Fallback on empty slot 6 -> (9 << 8) | KWEMU_CODE_CHAIN
        let r_miss = unsafe { (engine.trampoline)(caller.entry_ptr, &mut ctx, mem.as_mut_ptr(), 6, 0, 0, 9) };
        assert_eq!(r_miss, (9 << 8) | KWEMU_CODE_CHAIN);
    }

    #[test]
    fn sidecar_scbin_roundtrip_and_libcall_reloc() {
        let ceil_id = libcall_to_id(LibCall::CeilF64).expect("CeilF64 id");
        let sample = vec![
            CompiledFuncArtifact {
                code: vec![0x90, 0x90, 0xc3, 0x00],
                relocs: vec![
                    PendingReloc {
                        offset: 0,
                        kind: Reloc::Abs8,
                        addend: 8,
                        target: RelocTarget::LocalFunc(1),
                    },
                    PendingReloc {
                        offset: 4,
                        kind: Reloc::Abs8,
                        addend: 0,
                        target: RelocTarget::LibCall(ceil_id),
                    },
                ],
            },
            CompiledFuncArtifact {
                code: vec![0x01, 0x02, 0x03, 0x04, 0x05],
                relocs: vec![],
            },
        ];
        let encoded = encode_scbin(&sample, 0).expect("encode scbin");
        let (decoded, entry_idx) = decode_scbin(&encoded).expect("decode scbin");
        assert_eq!(entry_idx, 0);
        assert_eq!(decoded.len(), 2);
        assert_eq!(decoded[0].code, sample[0].code);
        assert_eq!(decoded[1].code, sample[1].code);
        assert_eq!(decoded[0].relocs.len(), 2);
        assert_eq!(decoded[0].relocs[0].offset, 0);
        assert_eq!(decoded[0].relocs[0].addend, 8);
        assert!(matches!(decoded[0].relocs[0].target, RelocTarget::LocalFunc(1)));
        let RelocTarget::LibCall(decoded_id) = decoded[0].relocs[1].target else {
            panic!("expected LibCall target");
        };
        assert_eq!(decoded_id, ceil_id);
        let addr = resolve_libcall_id(decoded_id).expect("resolve CeilF64");
        let ceil_fn: unsafe extern "C" fn(f64) -> f64 = unsafe { std::mem::transmute(addr) };
        assert_eq!(unsafe { ceil_fn(1.25) }, 2.0);
        // Corrupt magic must be rejected cleanly.
        let mut bad = encoded;
        bad[0] ^= 0xff;
        assert!(decode_scbin(&bad).is_none());
    }

    #[cfg(unix)]
    #[test]
    fn sidecar_single_func_loop_call_indirect_falls_back() {
        use wasm_encoder::{
            BlockType, CodeSection, ExportKind, ExportSection, Function, FunctionSection,
            Instruction as EncInsn, Module, TypeSection, ValType as EncVal,
        };
        let engine = SidecarEngine::new().expect("init sidecar engine");
        let mut m = Module::new();
        let mut types = TypeSection::new();
        types.ty().function([EncVal::I64; 4], [EncVal::I64]);
        m.section(&types);
        let mut funcs = FunctionSection::new();
        funcs.function(0);
        m.section(&funcs);
        let mut exports = ExportSection::new();
        exports.export("f", ExportKind::Func, 0);
        m.section(&exports);
        let mut code = CodeSection::new();
        let mut f = Function::new([]);
        f.instruction(&EncInsn::Loop(BlockType::Empty));
        f.instruction(&EncInsn::LocalGet(0));
        f.instruction(&EncInsn::LocalGet(1));
        f.instruction(&EncInsn::LocalGet(2));
        f.instruction(&EncInsn::LocalGet(3));
        f.instruction(&EncInsn::I32Const(1));
        f.instruction(&EncInsn::CallIndirect {
            type_index: 0,
            table_index: 0,
        });
        f.instruction(&EncInsn::Drop);
        f.instruction(&EncInsn::End);
        f.instruction(&EncInsn::I64Const(0));
        f.instruction(&EncInsn::End);
        code.function(&f);
        m.section(&code);
        let bytes = m.finish();
        let hash: [u8; 32] = Sha256::digest(&bytes).into();
        let res = engine.compile_or_get(hash, &bytes);
        assert!(matches!(res, Err(SidecarError::Unsupported(_))));
    }

    #[cfg(unix)]
    #[test]
    fn sidecar_compiles_dumped_real_kwemu_corpus() {
        let Some(dir) = std::env::var_os("NANOCELL_SIDECAR_CORPUS_DIR") else {
            return;
        };
        let dir = std::path::Path::new(&dir);
        if !dir.is_dir() {
            return;
        }
        let engine = SidecarEngine::new().expect("init sidecar engine");
        let mut total = 0usize;
        let mut ok = 0usize;
        let mut unsupported = 0usize;
        let mut codegen_err = 0usize;
        let mut total_native = 0usize;
        let t0 = std::time::Instant::now();
        for entry in std::fs::read_dir(dir).unwrap().flatten() {
            let p = entry.path();
            if p.extension().and_then(|s| s.to_str()) != Some("wasm") {
                continue;
            }
            total += 1;
            let bytes = std::fs::read(&p).unwrap();
            let hash: [u8; 32] = Sha256::digest(&bytes).into();
            match engine.compile_or_get(hash, &bytes) {
                Ok((c, _)) => {
                    ok += 1;
                    total_native += c.native_bytes;
                }
                Err(SidecarError::Unsupported(_)) => unsupported += 1,
                Err(err) => {
                    codegen_err += 1;
                    eprintln!("CODEGEN ERR on {}: {err}", p.display());
                }
            }
        }
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        eprintln!(
            "SIDECAR CORPUS: {ok}/{total} compiled ({:.1}%), unsupported={unsupported}, codegen_err={codegen_err}, native={} KiB, elapsed={ms:.1} ms ({:.2} ms/mod)",
            ok as f64 / total.max(1) as f64 * 100.0,
            total_native / 1024,
            ms / ok.max(1) as f64
        );
        assert_eq!(codegen_err, 0, "zero codegen errors expected on real kwemu corpus");
        assert!(ok > 0);
    }
}
