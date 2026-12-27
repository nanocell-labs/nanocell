// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Nanocell Labs

//! Wave-18 **`NativeIntrinsicRegistry`** — zero-Wasm-ABI-break direct host dispatch for
//! hot ELF crypto, compression/checksum, and AI/matrix/DSP kernels.
//!
//! Instead of routing hot library calls through guest syscalls (`/dev/kwaccel`), matching
//! `(build_id, vaddr_offset)` ELF function entries install a lightweight `Func::wrap`
//! trampoline straight into `kwemu`'s `env.table[slot]` (0 Wasm module instantiation, 0
//! `JitBudget` core instances). On every invocation:
//! 1. Verifies `cpu.pgd` owns an active mapping for `(build_id, load_bias, entry_pc)`.
//! 2. Reads AArch64 ABI arguments from `kw_regs.x[0..7]` / `v[0..1]`.
//! 3. Safely translates guest VA buffer ranges via [`GuestMemView`] (fast zero-walk
//!    `hw_mmu` `guest_va` checked against per-4 KiB `hw_perm[]` READ/WRITE permissions, with
//!    safe Sv48 page-table fallback into `env.memory` when `hw_mmu` is inactive or a 4 KiB
//!    page sits inside a fragmented coarse host granule).
//! 4. Executes the host-native Rust / Apple Accelerate kernel, commits `x[0]` and
//!    `pc = untag_a64(x[30])`, and returns `((jl - 1) << 8) | KWEMU_CODE_DONE`.
//! 5. On ANY unmapped page, RO write fault, cap violation, or invalid argument, leaves guest
//!    memory and registers completely untouched and returns `(jl << 8)` (handback `op=0`) so
//!    `kwemu` seamlessly executes the original AArch64 instructions.

pub(crate) mod compress;
pub(crate) mod crypto;
pub(crate) mod matrix;
#[cfg(test)]
mod tests;

use std::fs;
use std::path::Path;
use std::sync::atomic::{AtomicU8, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock, RwLock};

use rustc_hash::FxHashMap;
use serde::{Deserialize, Serialize};

use crate::wasm_os::sync_util::{
    atomic_copy_from_guest, atomic_copy_to_guest, read_or_recover, write_or_recover,
};

/// Environment variable controlling Wave-18 native intrinsic dispatch.
/// Default ON; opt-out via `0|false|off|no`.
pub const ENV_NATIVE_INTRINSICS: &str = "NANOCELL_OS_NATIVE_INTRINSICS";

/// Optional environment variable pointing to a JSON manifest file of
/// `(build_id, offset, intrinsic)` bindings loaded into [`global_intrinsic_registry`].
pub const ENV_NATIVE_INTRINSICS_MANIFEST: &str = "NANOCELL_OS_NATIVE_INTRINSICS_MANIFEST";

/// Maximum byte length permitted for any single guest buffer passed to a native intrinsic
/// (`64 MiB`). Requests exceeding this cap cleanly bail out to the guest.
pub const MAX_INTRINSIC_BUF_BYTES: usize = 64 * 1024 * 1024;

/// Guest Linux / `kwemu` 4 KiB page size.
pub const GUEST_PAGE_SIZE: u64 = 4096;
const GUEST_PAGE_SHIFT: u32 = 12;
/// 4 GiB `memory 1` (`env.guest_va`) aperture ceiling.
pub const HW_MMU_APERTURE_BYTES: u64 = 1u64 << 32;
/// `hw_perm[]` byte table entry count covering 4 GiB at 4 KiB granularity (`1 << 20`).
pub const HW_PERM_TABLE_LEN: usize = 1usize << 20;

/// `hw_perm[vpn]` bit 0: guest 4 KiB page is mapped readable in `memory 1` (`guest_va`).
pub const HW_PERM_READ: u8 = 0x01;
/// `hw_perm[vpn]` bit 1: guest 4 KiB page is mapped writable + dirty + non-code in `memory 1`.
pub const HW_PERM_WRITE: u8 = 0x02;
/// `hw_perm[vpn]` bit 2: guest 4 KiB page is RO-sealed code (`pte_x && !pte_w`).
pub const HW_PERM_RO_CODE: u8 = 0x04;

// Sv48 PTE bitmasks matching `kwemu/include/kw_emu.h` ABI 9.
const PTE_V: u64 = 1 << 0;
const PTE_R: u64 = 1 << 1;
const PTE_W: u64 = 1 << 2;
const PTE_X: u64 = 1 << 3;
const PTE_U: u64 = 1 << 4;
const PTE_A: u64 = 1 << 6;
const PTE_D: u64 = 1 << 7;
const PPN_MASK: u64 = (1u64 << 44) - 1;
const SV48_VA_LIMIT: u64 = 1u64 << 48;

/// Parse an env string for [`ENV_NATIVE_INTRINSICS`] (default `true`; opt-out via
/// `0|false|off|no`).
pub fn parse_native_intrinsics_env(raw: Option<&str>) -> bool {
    let Some(val) = raw else {
        return true;
    };
    !matches!(
        val.trim().to_ascii_lowercase().as_str(),
        "0" | "false" | "off" | "no"
    )
}

/// Returns `true` unless the user explicitly opted out via
/// `NANOCELL_OS_NATIVE_INTRINSICS=0|false|off|no`.
pub fn native_intrinsics_enabled_from_env() -> bool {
    parse_native_intrinsics_env(std::env::var(ENV_NATIVE_INTRINSICS).ok().as_deref())
}

// ---------------------------------------------------------------------------
// Intrinsic Identifiers & Registry
// ---------------------------------------------------------------------------

/// Built-in host-native kernels dispatchable through [`NativeIntrinsicRegistry`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum IntrinsicId {
    // --- Crypto ---
    /// `(x0=data_ptr, x1=len, x2=out32_ptr) -> 0`
    Sha256OneShot,
    /// `(x0=state8_u32_ptr, x1=blocks_ptr, x2=num_blocks) -> 0`
    Sha256Block,
    /// `(x0=data_ptr, x1=len, x2=out64_ptr) -> 0`
    Sha512OneShot,
    /// `(x0=key32_ptr, x1=nonce12_ptr, x2=counter_u32, x3=src_ptr, x4=dst_ptr, x5=len) -> 0`
    ChaCha20Xor,
    /// `(x0=key16_ptr, x1=iv16_ptr, x2=src_ptr, x3=dst_ptr, x4=len) -> 0`
    Aes128CtrXor,
    /// `(x0=key32_ptr, x1=iv16_ptr, x2=src_ptr, x3=dst_ptr, x4=len) -> 0`
    Aes256CtrXor,
    /// `(x0=key32_ptr, x1=nonce12_ptr, x2=aad_ptr, x3=aad_len, x4=in_ptr, x5=in_len, x6=out_ptr, x7=tag16_ptr) -> 0`
    Aes256GcmSeal,
    /// `(x0=key32_ptr, x1=nonce12_ptr, x2=aad_ptr, x3=aad_len, x4=in_ptr, x5=in_len, x6=tag16_ptr, x7=out_ptr) -> 0 or u64::MAX`
    Aes256GcmOpen,
    /// `(x0=h16_ptr, x1=state16_ptr, x2=data_ptr, x3=num_blocks) -> 0`
    GhashPmull,

    // --- Compression & Checksum ---
    /// `(x0=crc_u32, x1=data_ptr, x2=len) -> u32`
    Crc32Ieee,
    /// `(x0=crc_u32, x1=data_ptr, x2=len) -> u32`
    Crc32cCastagnoli,
    /// `(x0=src_ptr, x1=src_len, x2=dst_ptr, x3=dst_cap, x4=level_i32) -> written_len or -errno`
    ZlibCompressBuffer,
    /// `(x0=src_ptr, x1=src_len, x2=dst_ptr, x3=dst_cap) -> written_len or -errno`
    ZlibDecompressBuffer,
    /// `(x0=src_ptr, x1=src_len, x2=dst_ptr, x3=dst_cap, x4=level_i32) -> written_len or -errno`
    ZstdCompressBuffer,
    /// `(x0=src_ptr, x1=src_len, x2=dst_ptr, x3=dst_cap) -> written_len or -errno`
    ZstdDecompressBuffer,

    // --- AI / Matrix / Complex DSP ---
    /// `(x0=m, x1=n, x2=k, x3=a_ptr, x4=b_ptr, x5=c_ptr, x6=flags) -> 0`
    Sgemm,
    /// `(x0=m, x1=n, x2=k, x3=a_ptr, x4=b_ptr, x5=c_ptr, x6=flags) -> 0`
    Dgemm,
    /// `(x0=m, x1=n, x2=k, x3=a_ptr, x4=b_ptr, x5=c_ptr, x6=flags) -> 0`
    Cgemm,
    /// `(x0=m, x1=n, x2=k, x3=a_ptr, x4=b_ptr, x5=c_ptr, x6=flags) -> 0`
    Zgemm,
    /// `(x0=m, x1=n, x2=k, x3=a_i8_ptr, x4=b_i8_ptr, x5=c_i32_ptr, x6=flags) -> 0`
    I8mmMatmul,
    /// `(x0=m, x1=n, x2=k, x3=a_u16_ptr, x4=b_u16_ptr, x5=c_f32_ptr, x6=flags) -> 0`
    Bf16Matmul,
    /// `(x0=n_elements, x1=out_f32_ptr, x2=vx_ptr, x3=vy_ptr) -> 0`
    GgmlVecDotQ8_0,
    /// `(x0=data_ptr, x1=n, x2=inverse_flag) -> 0`
    FftComplexF64,
}

/// Normalize a raw Build-ID byte slice (`4..=32` bytes, e.g. 16-byte UUID, 20-byte GNU SHA-1,
/// or 32-byte SHA-256) into the canonical zero-padded `[u8; 32]` key matching `KwElfNotifyEvent`.
pub fn normalize_build_id_bytes(raw: &[u8]) -> Option<[u8; 32]> {
    if raw.len() < 4 || raw.len() > 32 {
        return None;
    }
    let mut out = [0u8; 32];
    out[..raw.len()].copy_from_slice(raw);
    Some(out)
}

/// Decode a hex Build-ID string (`8..=64` even hex chars) into the canonical zero-padded
/// `[u8; 32]` key.
pub fn parse_build_id_hex(hex: &str) -> Option<[u8; 32]> {
    let s = hex.trim();
    if s.len() < 8 || s.len() > 64 || !s.len().is_multiple_of(2) {
        return None;
    }
    let bytes = s.as_bytes();
    let mut out = [0u8; 32];
    for i in 0..(bytes.len() / 2) {
        let hi = hex_nibble(bytes[i * 2])?;
        let lo = hex_nibble(bytes[i * 2 + 1])?;
        out[i] = (hi << 4) | lo;
    }
    Some(out)
}

#[inline]
fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

/// JSON manifest entry binding an ELF `(build_id, vaddr_offset)` function to an [`IntrinsicId`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct IntrinsicManifestEntry {
    /// Hex Build-ID (`NT_GNU_BUILD_ID` or `PT_LOAD` SHA-256, 8..=64 hex chars).
    pub build_id: String,
    /// Link-time virtual address offset (`entry_pc - load_bias`), accepts integer or `"0x..."`
    /// string when deserialized via [`deserialize_u64_or_hex`].
    #[serde(deserialize_with = "deserialize_u64_or_hex")]
    pub offset: u64,
    /// Target built-in kernel.
    pub intrinsic: IntrinsicId,
    /// Optional human-readable symbol name for diagnostics.
    #[serde(default)]
    pub symbol: Option<String>,
}

fn deserialize_u64_or_hex<'de, D>(deserializer: D) -> Result<u64, D::Error>
where
    D: serde::Deserializer<'de>,
{
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum U64OrStr {
        Num(u64),
        Str(String),
    }
    match U64OrStr::deserialize(deserializer)? {
        U64OrStr::Num(n) => Ok(n),
        U64OrStr::Str(s) => {
            let trimmed = s.trim();
            if let Some(hex) = trimmed
                .strip_prefix("0x")
                .or_else(|| trimmed.strip_prefix("0X"))
            {
                u64::from_str_radix(hex, 16).map_err(serde::de::Error::custom)
            } else {
                trimmed.parse::<u64>().map_err(serde::de::Error::custom)
            }
        }
    }
}

/// Top-level JSON manifest accepted by [`NativeIntrinsicRegistry::load_manifest_json`].
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct IntrinsicManifest {
    #[serde(default)]
    pub entries: Vec<IntrinsicManifestEntry>,
}

/// Concurrent lock-friendly registry mapping `(build_id: [u8; 32], vaddr_offset: u64)` to
/// host-native [`IntrinsicId`] kernels.
pub struct NativeIntrinsicRegistry {
    entries: RwLock<FxHashMap<([u8; 32], u64), IntrinsicId>>,
    count: AtomicUsize,
}

impl Default for NativeIntrinsicRegistry {
    fn default() -> Self {
        Self::new()
    }
}

impl NativeIntrinsicRegistry {
    /// Construct an empty registry.
    pub fn new() -> Self {
        Self {
            entries: RwLock::new(FxHashMap::default()),
            count: AtomicUsize::new(0),
        }
    }

    /// Lock-free check indicating whether at least one intrinsic binding is registered.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.count.load(Ordering::Acquire) == 0
    }

    /// Number of registered `(build_id, offset)` bindings.
    #[inline]
    pub fn len(&self) -> usize {
        self.count.load(Ordering::Acquire)
    }

    /// Register a `(build_id, vaddr_offset)` -> [`IntrinsicId`] mapping.
    pub fn register(&self, build_id: [u8; 32], offset: u64, id: IntrinsicId) {
        let mut guard = write_or_recover(&self.entries);
        guard.insert((build_id, offset), id);
        self.count.store(guard.len(), Ordering::Release);
    }

    /// Register using a hex Build-ID string (`8..=64` hex chars).
    pub fn register_hex(
        &self,
        build_id_hex: &str,
        offset: u64,
        id: IntrinsicId,
    ) -> Result<(), String> {
        let bid = parse_build_id_hex(build_id_hex)
            .ok_or_else(|| format!("invalid build_id hex '{build_id_hex}'"))?;
        self.register(bid, offset, id);
        Ok(())
    }

    /// Unregister a previously registered `(build_id, offset)` binding.
    pub fn unregister(&self, build_id: [u8; 32], offset: u64) -> Option<IntrinsicId> {
        let mut guard = write_or_recover(&self.entries);
        let removed = guard.remove(&(build_id, offset));
        self.count.store(guard.len(), Ordering::Release);
        removed
    }

    /// Clear all registered bindings.
    pub fn clear(&self) {
        let mut guard = write_or_recover(&self.entries);
        guard.clear();
        self.count.store(0, Ordering::Release);
    }

    /// Look up `(build_id, offset)` in O(1).
    #[inline]
    pub fn lookup(&self, build_id: [u8; 32], offset: u64) -> Option<IntrinsicId> {
        if self.count.load(Ordering::Acquire) == 0 {
            return None;
        }
        read_or_recover(&self.entries).get(&(build_id, offset)).copied()
    }

    /// Load and register bindings from a JSON string (`{"entries": [...]}` or a bare JSON
    /// array of [`IntrinsicManifestEntry`]). Returns the count of loaded entries.
    pub fn load_manifest_json(&self, json: &str) -> Result<usize, String> {
        let entries: Vec<IntrinsicManifestEntry> =
            if let Ok(manifest) = serde_json::from_str::<IntrinsicManifest>(json) {
                manifest.entries
            } else {
                serde_json::from_str::<Vec<IntrinsicManifestEntry>>(json)
                    .map_err(|e| format!("invalid intrinsic manifest JSON: {e}"))?
            };
        let mut parsed = Vec::with_capacity(entries.len());
        for entry in entries {
            let bid = parse_build_id_hex(&entry.build_id)
                .ok_or_else(|| format!("invalid build_id hex '{}'", entry.build_id))?;
            parsed.push((bid, entry.offset, entry.intrinsic));
        }
        let added = parsed.len();
        let mut guard = write_or_recover(&self.entries);
        for (bid, offset, id) in parsed {
            guard.insert((bid, offset), id);
        }
        self.count.store(guard.len(), Ordering::Release);
        Ok(added)
    }

    /// Load bindings from a JSON manifest file on disk.
    pub fn load_manifest_file(&self, path: &Path) -> Result<usize, String> {
        let content = fs::read_to_string(path)
            .map_err(|e| format!("failed to read intrinsic manifest '{}': {e}", path.display()))?;
        self.load_manifest_json(&content)
    }
}

/// Process-wide [`NativeIntrinsicRegistry`], lazily initialized from
/// [`ENV_NATIVE_INTRINSICS_MANIFEST`] if set.
pub fn global_intrinsic_registry() -> &'static Arc<NativeIntrinsicRegistry> {
    static GLOBAL: OnceLock<Arc<NativeIntrinsicRegistry>> = OnceLock::new();
    GLOBAL.get_or_init(|| {
        let reg = Arc::new(NativeIntrinsicRegistry::new());
        if let Ok(path) = std::env::var(ENV_NATIVE_INTRINSICS_MANIFEST) {
            let trimmed = path.trim();
            if !trimmed.is_empty() {
                let _ = reg.load_manifest_file(Path::new(trimmed));
            }
        }
        reg
    })
}

// ---------------------------------------------------------------------------
// Safe Guest Pointer Translation (`GuestMemView`)
// ---------------------------------------------------------------------------

/// Error reason causing an intrinsic call to cleanly bail out to `kwemu` (handback `op=0`)
/// with zero state corruption.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GuestMemError {
    /// Guest VA is null/unmapped or page table entry is invalid.
    Unmapped,
    /// Guest page lacks required READ or WRITE permission (e.g. write to RO / code page).
    PermissionDenied,
    /// `va + len` overflowed `u64` or exceeded VA space.
    Overflow,
    /// Requested buffer length exceeds `MAX_INTRINSIC_BUF_BYTES`.
    BufferTooLarge,
    /// Kernel-specific invalid argument (e.g. non-power-of-two FFT length or matrix overflow).
    InvalidArg,
}

/// Safe guest virtual memory view bridging `hw_mmu` (`guest_va` + `hw_perm[]`) and Sv48
/// page-table translation into `env.memory`.
///
/// Guarantees:
/// - **Zero host SIGSEGV**: every 4 KiB page across `[va, va + len)` is permission-checked
///   before any byte is touched.
/// - **All-or-nothing writes**: every destination page is validated writable BEFORE writing
///   the first byte, so a fault on page N never leaves partial writes in pages `0..N`.
/// - **Strict caps & overflow guards**: caps any single buffer at `max_buf_bytes` (default
///   `64 MiB`) and rejects arithmetic overflow or null-page (`va < 4096`) accesses.
pub struct GuestMemView<'a> {
    mem0: &'a [AtomicU8],
    guest_va: Option<&'a [AtomicU8]>,
    hw_perm_base: usize,
    phys_base: u64,
    pgd: u64,
    max_buf_bytes: usize,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum HwPermScan {
    AllPermitted,
    DeniedRo,
    NeedsFallback,
}

impl<'a> GuestMemView<'a> {
    /// Construct a [`GuestMemView`] from guest `memory 0`, optional `hw_mmu` `guest_va`
    /// (`memory 1`), `hw_perm_base` offset in `memory 0`, `cpu.phys_base`, and `cpu.pgd`.
    pub fn new(
        mem0: &'a [AtomicU8],
        guest_va: Option<&'a [AtomicU8]>,
        hw_perm_base: usize,
        phys_base: u64,
        pgd: u64,
    ) -> Self {
        Self {
            mem0,
            guest_va,
            hw_perm_base,
            phys_base,
            pgd,
            max_buf_bytes: MAX_INTRINSIC_BUF_BYTES,
        }
    }

    /// Override the maximum single-buffer byte cap (useful in unit tests).
    #[cfg(test)]
    pub fn with_max_buf_bytes(mut self, cap: usize) -> Self {
        self.max_buf_bytes = cap;
        self
    }

    #[inline]
    fn read_mem0_u64(&self, off: usize) -> Option<u64> {
        let end = off.checked_add(8)?;
        if end > self.mem0.len() {
            return None;
        }
        let mut bytes = [0u8; 8];
        for (i, b) in bytes.iter_mut().enumerate() {
            *b = self.mem0[off + i].load(Ordering::Relaxed);
        }
        Some(u64::from_le_bytes(bytes))
    }

    fn scan_hw_perm(&self, va: u64, len: usize, write: bool) -> HwPermScan {
        let Some(gva) = self.guest_va else {
            return HwPermScan::NeedsFallback;
        };
        if self.hw_perm_base == 0 {
            return HwPermScan::NeedsFallback;
        }
        let Some(end) = va.checked_add(len as u64) else {
            return HwPermScan::NeedsFallback;
        };
        if end > HW_MMU_APERTURE_BYTES || (end as usize) > gva.len() {
            return HwPermScan::NeedsFallback;
        }
        let first_vpn = (va >> GUEST_PAGE_SHIFT) as usize;
        let last_vpn = ((end - 1) >> GUEST_PAGE_SHIFT) as usize;
        let Some(perm_end) = self
            .hw_perm_base
            .checked_add(last_vpn)
            .and_then(|x| x.checked_add(1))
        else {
            return HwPermScan::NeedsFallback;
        };
        if perm_end > self.mem0.len() || last_vpn >= HW_PERM_TABLE_LEN {
            return HwPermScan::NeedsFallback;
        }

        for vpn in first_vpn..=last_vpn {
            let p = self.mem0[self.hw_perm_base + vpn].load(Ordering::Acquire);
            if write {
                if (p & HW_PERM_WRITE) != 0 {
                    continue;
                }
                // Without Sv48 page tables, reject known RO/code pages immediately; when Sv48
                // page tables are present (`pgd != 0`), verify ground-truth PTE_W|PTE_A|PTE_D|!PTE_X
                // in case `kwemu` lazily mapped the granule RO on an earlier read.
                if self.pgd == 0 && (p & (HW_PERM_READ | HW_PERM_RO_CODE)) != 0 {
                    return HwPermScan::DeniedRo;
                }
                return HwPermScan::NeedsFallback;
            } else if (p & HW_PERM_READ) == 0 {
                return HwPermScan::NeedsFallback;
            }
        }
        HwPermScan::AllPermitted
    }

    /// Walk guest Sv48 page tables for a single 4 KiB page `page_va` (page-aligned),
    /// returning the `memory 0` byte offset of that physical page if valid and permitted.
    fn walk_sv48_page(&self, page_va: u64, write: bool) -> Result<usize, GuestMemError> {
        if self.pgd == 0 || page_va >= SV48_VA_LIMIT {
            return Err(GuestMemError::Unmapped);
        }
        let mut table = self.pgd;
        for level in (1u32..=3).rev() {
            let idx = (page_va >> (GUEST_PAGE_SHIFT + 9 * level)) & 511;
            let pte_off_u64 = self
                .phys_base
                .checked_add(table)
                .and_then(|a| a.checked_add(idx * 8))
                .ok_or(GuestMemError::Overflow)?;
            let pte_off = usize::try_from(pte_off_u64).map_err(|_| GuestMemError::Overflow)?;
            let pte = self
                .read_mem0_u64(pte_off)
                .ok_or(GuestMemError::Unmapped)?;
            if (pte & PTE_V) == 0 || (pte & (PTE_R | PTE_W | PTE_X)) != 0 {
                return Err(GuestMemError::Unmapped);
            }
            table = ((pte >> 10) & PPN_MASK) << GUEST_PAGE_SHIFT;
        }

        let idx0 = (page_va >> GUEST_PAGE_SHIFT) & 511;
        let pte_off_u64 = self
            .phys_base
            .checked_add(table)
            .and_then(|a| a.checked_add(idx0 * 8))
            .ok_or(GuestMemError::Overflow)?;
        let pte_off = usize::try_from(pte_off_u64).map_err(|_| GuestMemError::Overflow)?;
        let pte = self
            .read_mem0_u64(pte_off)
            .ok_or(GuestMemError::Unmapped)?;

        if (pte & PTE_V) == 0 || (pte & PTE_U) == 0 {
            return Err(GuestMemError::Unmapped);
        }
        // Reserved Sv48 combination (W=1, R=0) is invalid.
        if (pte & (PTE_W | PTE_R)) == PTE_W {
            return Err(GuestMemError::Unmapped);
        }
        if write {
            // Require W + A + D and forbid writing executable pages (SMC safety).
            if (pte & (PTE_W | PTE_A | PTE_D)) != (PTE_W | PTE_A | PTE_D) || (pte & PTE_X) != 0 {
                return Err(GuestMemError::PermissionDenied);
            }
        } else if (pte & (PTE_R | PTE_A)) != (PTE_R | PTE_A) {
            return Err(GuestMemError::PermissionDenied);
        }

        let pa = ((pte >> 10) & PPN_MASK) << GUEST_PAGE_SHIFT;
        let host_off_u64 = self
            .phys_base
            .checked_add(pa)
            .ok_or(GuestMemError::Overflow)?;
        let host_off = usize::try_from(host_off_u64).map_err(|_| GuestMemError::Overflow)?;
        if host_off
            .checked_add(GUEST_PAGE_SIZE as usize)
            .is_none_or(|e| e > self.mem0.len())
        {
            return Err(GuestMemError::Unmapped);
        }
        Ok(host_off)
    }

    fn validate_bounds(&self, va: u64, len: usize) -> Result<u64, GuestMemError> {
        if len > self.max_buf_bytes {
            return Err(GuestMemError::BufferTooLarge);
        }
        if len == 0 {
            return Ok(va);
        }
        if va < GUEST_PAGE_SIZE {
            return Err(GuestMemError::Unmapped);
        }
        va.checked_add(len as u64).ok_or(GuestMemError::Overflow)
    }

    /// Read `dst.len()` bytes from guest virtual address `va` into `dst`.
    pub fn read_bytes(&self, va: u64, dst: &mut [u8]) -> Result<(), GuestMemError> {
        let len = dst.len();
        let end = self.validate_bounds(va, len)?;
        if len == 0 {
            return Ok(());
        }

        match self.scan_hw_perm(va, len, false) {
            HwPermScan::AllPermitted => {
                let gva = self.guest_va.ok_or(GuestMemError::Unmapped)?;
                let base = va as usize;
                atomic_copy_from_guest(&gva[base..base + len], dst);
                return Ok(());
            }
            HwPermScan::DeniedRo => return Err(GuestMemError::PermissionDenied),
            HwPermScan::NeedsFallback => {}
        }

        // Tier 2: Sv48 page-table walk in `memory 0`.
        let mut cur_va = va;
        let mut out_pos = 0usize;
        while cur_va < end {
            let page_va = cur_va & !(GUEST_PAGE_SIZE - 1);
            let page_off = (cur_va - page_va) as usize;
            let chunk = ((GUEST_PAGE_SIZE as usize) - page_off).min(len - out_pos);
            let host_page = self.walk_sv48_page(page_va, false)?;
            atomic_copy_from_guest(
                &self.mem0[host_page + page_off..host_page + page_off + chunk],
                &mut dst[out_pos..out_pos + chunk],
            );
            cur_va += chunk as u64;
            out_pos += chunk;
        }
        Ok(())
    }

    /// Allocate and read `len` bytes from guest VA `va`.
    pub fn read_vec(&self, va: u64, len: usize) -> Result<Vec<u8>, GuestMemError> {
        self.validate_bounds(va, len)?;
        let mut buf = vec![0u8; len];
        self.read_bytes(va, &mut buf)?;
        Ok(buf)
    }

    /// Read a fixed-size byte array `[u8; N]` from guest VA `va`.
    pub fn read_array<const N: usize>(&self, va: u64) -> Result<[u8; N], GuestMemError> {
        let mut buf = [0u8; N];
        self.read_bytes(va, &mut buf)?;
        Ok(buf)
    }

    /// Pre-validate that `[va, va + len)` is completely writable across every 4 KiB page
    /// boundary without modifying any guest memory.
    pub fn ensure_writable(&self, va: u64, len: usize) -> Result<(), GuestMemError> {
        let end = self.validate_bounds(va, len)?;
        if len == 0 {
            return Ok(());
        }
        match self.scan_hw_perm(va, len, true) {
            HwPermScan::AllPermitted => return Ok(()),
            HwPermScan::DeniedRo => return Err(GuestMemError::PermissionDenied),
            HwPermScan::NeedsFallback => {}
        }
        let mut cur_va = va & !(GUEST_PAGE_SIZE - 1);
        while cur_va < end {
            let _ = self.walk_sv48_page(cur_va, true)?;
            cur_va = cur_va
                .checked_add(GUEST_PAGE_SIZE)
                .ok_or(GuestMemError::Overflow)?;
        }
        Ok(())
    }

    /// Write `src` bytes to guest virtual address `va` with all-or-nothing page permission
    /// pre-validation (zero bytes are written if any page in `[va, va + src.len())` faults).
    pub fn write_bytes(&self, va: u64, src: &[u8]) -> Result<(), GuestMemError> {
        let len = src.len();
        let end = self.validate_bounds(va, len)?;
        if len == 0 {
            return Ok(());
        }

        match self.scan_hw_perm(va, len, true) {
            HwPermScan::AllPermitted => {
                let gva = self.guest_va.ok_or(GuestMemError::Unmapped)?;
                let base = va as usize;
                atomic_copy_to_guest(&gva[base..base + len], src);
                return Ok(());
            }
            HwPermScan::DeniedRo => return Err(GuestMemError::PermissionDenied),
            HwPermScan::NeedsFallback => {}
        }

        // Tier 2: resolve & pre-validate EVERY destination page before writing a single byte!
        let first_page = va & !(GUEST_PAGE_SIZE - 1);
        let last_page = (end - 1) & !(GUEST_PAGE_SIZE - 1);
        let num_pages = (((last_page - first_page) >> GUEST_PAGE_SHIFT) + 1) as usize;
        let mut host_pages = Vec::with_capacity(num_pages);
        for p in 0..num_pages {
            let page_va = first_page + (p as u64) * GUEST_PAGE_SIZE;
            host_pages.push(self.walk_sv48_page(page_va, true)?);
        }

        let mut cur_va = va;
        let mut in_pos = 0usize;
        for host_page in host_pages {
            let page_off = (cur_va & (GUEST_PAGE_SIZE - 1)) as usize;
            let chunk = ((GUEST_PAGE_SIZE as usize) - page_off).min(len - in_pos);
            atomic_copy_to_guest(
                &self.mem0[host_page + page_off..host_page + page_off + chunk],
                &src[in_pos..in_pos + chunk],
            );
            cur_va += chunk as u64;
            in_pos += chunk;
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// AArch64 ABI Register Snapshot & Kernel Dispatch
// ---------------------------------------------------------------------------

/// AArch64 integer & FP argument/return register snapshot passed to [`dispatch_intrinsic`].
#[derive(Debug, Default, Clone, Copy)]
pub struct IntrinsicRegs {
    /// `x0..x7` general-purpose argument registers (`x[0]` carries the return value).
    pub x: [u64; 8],
    /// `v0..v1` low 64-bit halves (`s0`/`d0`, `s1`/`d1` FP argument / return registers).
    pub v_lo: [u64; 2],
    /// Set to `true` when the kernel updated `v_lo[0]` (e.g. scalar FP return in `s0`/`d0`).
    pub wrote_v0: bool,
}

fn checked_matrix_elems(a: u64, b: u64, elem_bytes: usize) -> Result<(usize, usize), GuestMemError> {
    let elems_u64 = a.checked_mul(b).ok_or(GuestMemError::Overflow)?;
    let elems = usize::try_from(elems_u64).map_err(|_| GuestMemError::Overflow)?;
    let bytes = elems
        .checked_mul(elem_bytes)
        .ok_or(GuestMemError::Overflow)?;
    if bytes > MAX_INTRINSIC_BUF_BYTES {
        return Err(GuestMemError::BufferTooLarge);
    }
    Ok((elems, bytes))
}

fn read_f32_vec(mem: &GuestMemView<'_>, va: u64, count: usize) -> Result<Vec<f32>, GuestMemError> {
    let bytes = count.checked_mul(4).ok_or(GuestMemError::Overflow)?;
    let raw = mem.read_vec(va, bytes)?;
    let mut out = Vec::with_capacity(count);
    for &c in raw.as_chunks::<4>().0 {
        out.push(f32::from_le_bytes(c));
    }
    Ok(out)
}

fn write_f32_slice(mem: &GuestMemView<'_>, va: u64, data: &[f32]) -> Result<(), GuestMemError> {
    let mut raw = Vec::with_capacity(data.len().checked_mul(4).ok_or(GuestMemError::Overflow)?);
    for &v in data {
        raw.extend_from_slice(&v.to_le_bytes());
    }
    mem.write_bytes(va, &raw)
}

fn read_f64_vec(mem: &GuestMemView<'_>, va: u64, count: usize) -> Result<Vec<f64>, GuestMemError> {
    let bytes = count.checked_mul(8).ok_or(GuestMemError::Overflow)?;
    let raw = mem.read_vec(va, bytes)?;
    let mut out = Vec::with_capacity(count);
    for &c in raw.as_chunks::<8>().0 {
        out.push(f64::from_le_bytes(c));
    }
    Ok(out)
}

fn write_f64_slice(mem: &GuestMemView<'_>, va: u64, data: &[f64]) -> Result<(), GuestMemError> {
    let mut raw = Vec::with_capacity(data.len().checked_mul(8).ok_or(GuestMemError::Overflow)?);
    for &v in data {
        raw.extend_from_slice(&v.to_le_bytes());
    }
    mem.write_bytes(va, &raw)
}

/// Dispatch a built-in host-native kernel using AArch64 ABI arguments in `regs` and
/// permission-checked guest memory in `mem`.
///
/// On `Ok(ret_val)`, `ret_val` is the guest `x0` return value (and `regs.v_lo[0]` is updated
/// when `regs.wrote_v0` is set). On `Err(_)`, caller MUST hand back `(jl << 8)` to `kwemu`
/// without mutating guest registers.
pub fn dispatch_intrinsic(
    id: IntrinsicId,
    regs: &mut IntrinsicRegs,
    mem: &GuestMemView<'_>,
) -> Result<u64, GuestMemError> {
    match id {
        IntrinsicId::Sha256OneShot => {
            let data_ptr = regs.x[0];
            let len = usize::try_from(regs.x[1]).map_err(|_| GuestMemError::BufferTooLarge)?;
            let out_ptr = regs.x[2];
            mem.ensure_writable(out_ptr, 32)?;
            let data = mem.read_vec(data_ptr, len)?;
            let digest = crypto::sha256_oneshot(&data);
            mem.write_bytes(out_ptr, &digest)?;
            Ok(0)
        }
        IntrinsicId::Sha256Block => {
            let state_ptr = regs.x[0];
            let blocks_ptr = regs.x[1];
            let num_blocks =
                usize::try_from(regs.x[2]).map_err(|_| GuestMemError::BufferTooLarge)?;
            let byte_len = num_blocks.checked_mul(64).ok_or(GuestMemError::Overflow)?;
            mem.ensure_writable(state_ptr, 32)?;
            let raw_state = mem.read_array::<32>(state_ptr)?;
            let raw_blocks = mem.read_vec(blocks_ptr, byte_len)?;
            let mut state = [0u32; 8];
            for i in 0..8 {
                state[i] = u32::from_le_bytes([
                    raw_state[i * 4],
                    raw_state[i * 4 + 1],
                    raw_state[i * 4 + 2],
                    raw_state[i * 4 + 3],
                ]);
            }
            let (blocks, _) = raw_blocks.as_chunks::<64>();
            crypto::sha256_block(&mut state, blocks);
            let mut out_state = [0u8; 32];
            for i in 0..8 {
                out_state[i * 4..i * 4 + 4].copy_from_slice(&state[i].to_le_bytes());
            }
            mem.write_bytes(state_ptr, &out_state)?;
            Ok(0)
        }
        IntrinsicId::Sha512OneShot => {
            let data_ptr = regs.x[0];
            let len = usize::try_from(regs.x[1]).map_err(|_| GuestMemError::BufferTooLarge)?;
            let out_ptr = regs.x[2];
            mem.ensure_writable(out_ptr, 64)?;
            let data = mem.read_vec(data_ptr, len)?;
            let digest = crypto::sha512_oneshot(&data);
            mem.write_bytes(out_ptr, &digest)?;
            Ok(0)
        }
        IntrinsicId::ChaCha20Xor => {
            let key = mem.read_array::<32>(regs.x[0])?;
            let nonce = mem.read_array::<12>(regs.x[1])?;
            let counter = regs.x[2] as u32;
            let src_ptr = regs.x[3];
            let dst_ptr = regs.x[4];
            let len = usize::try_from(regs.x[5]).map_err(|_| GuestMemError::BufferTooLarge)?;
            mem.ensure_writable(dst_ptr, len)?;
            let src = mem.read_vec(src_ptr, len)?;
            let mut dst = vec![0u8; len];
            crypto::chacha20_xor(&key, &nonce, counter, &src, &mut dst);
            mem.write_bytes(dst_ptr, &dst)?;
            Ok(0)
        }
        IntrinsicId::Aes128CtrXor => {
            let key = mem.read_array::<16>(regs.x[0])?;
            let iv = mem.read_array::<16>(regs.x[1])?;
            let src_ptr = regs.x[2];
            let dst_ptr = regs.x[3];
            let len = usize::try_from(regs.x[4]).map_err(|_| GuestMemError::BufferTooLarge)?;
            mem.ensure_writable(dst_ptr, len)?;
            let src = mem.read_vec(src_ptr, len)?;
            let mut dst = vec![0u8; len];
            crypto::aes128_ctr_xor(&key, &iv, &src, &mut dst);
            mem.write_bytes(dst_ptr, &dst)?;
            Ok(0)
        }
        IntrinsicId::Aes256CtrXor => {
            let key = mem.read_array::<32>(regs.x[0])?;
            let iv = mem.read_array::<16>(regs.x[1])?;
            let src_ptr = regs.x[2];
            let dst_ptr = regs.x[3];
            let len = usize::try_from(regs.x[4]).map_err(|_| GuestMemError::BufferTooLarge)?;
            mem.ensure_writable(dst_ptr, len)?;
            let src = mem.read_vec(src_ptr, len)?;
            let mut dst = vec![0u8; len];
            crypto::aes256_ctr_xor(&key, &iv, &src, &mut dst);
            mem.write_bytes(dst_ptr, &dst)?;
            Ok(0)
        }
        IntrinsicId::Aes256GcmSeal => {
            let key = mem.read_array::<32>(regs.x[0])?;
            let nonce = mem.read_array::<12>(regs.x[1])?;
            let aad_ptr = regs.x[2];
            let aad_len = usize::try_from(regs.x[3]).map_err(|_| GuestMemError::BufferTooLarge)?;
            let in_ptr = regs.x[4];
            let in_len = usize::try_from(regs.x[5]).map_err(|_| GuestMemError::BufferTooLarge)?;
            let out_ptr = regs.x[6];
            let tag_ptr = regs.x[7];
            mem.ensure_writable(out_ptr, in_len)?;
            mem.ensure_writable(tag_ptr, 16)?;
            let aad = mem.read_vec(aad_ptr, aad_len)?;
            let plaintext = mem.read_vec(in_ptr, in_len)?;
            let mut ciphertext = vec![0u8; in_len];
            let tag = crypto::aes256_gcm_seal(&key, &nonce, &aad, &plaintext, &mut ciphertext)
                .map_err(|_| GuestMemError::InvalidArg)?;
            mem.write_bytes(out_ptr, &ciphertext)?;
            mem.write_bytes(tag_ptr, &tag)?;
            Ok(0)
        }
        IntrinsicId::Aes256GcmOpen => {
            let key = mem.read_array::<32>(regs.x[0])?;
            let nonce = mem.read_array::<12>(regs.x[1])?;
            let aad_ptr = regs.x[2];
            let aad_len = usize::try_from(regs.x[3]).map_err(|_| GuestMemError::BufferTooLarge)?;
            let in_ptr = regs.x[4];
            let in_len = usize::try_from(regs.x[5]).map_err(|_| GuestMemError::BufferTooLarge)?;
            let tag = mem.read_array::<16>(regs.x[6])?;
            let out_ptr = regs.x[7];
            mem.ensure_writable(out_ptr, in_len)?;
            let aad = mem.read_vec(aad_ptr, aad_len)?;
            let ciphertext = mem.read_vec(in_ptr, in_len)?;
            let mut plaintext = vec![0u8; in_len];
            let ok = crypto::aes256_gcm_open(&key, &nonce, &aad, &ciphertext, &tag, &mut plaintext)
                .map_err(|_| GuestMemError::InvalidArg)?;
            if ok {
                mem.write_bytes(out_ptr, &plaintext)?;
                Ok(0)
            } else {
                Ok(u64::MAX)
            }
        }
        IntrinsicId::GhashPmull => {
            let h = mem.read_array::<16>(regs.x[0])?;
            let state_ptr = regs.x[1];
            let data_ptr = regs.x[2];
            let num_blocks =
                usize::try_from(regs.x[3]).map_err(|_| GuestMemError::BufferTooLarge)?;
            let byte_len = num_blocks.checked_mul(16).ok_or(GuestMemError::Overflow)?;
            mem.ensure_writable(state_ptr, 16)?;
            let mut state = mem.read_array::<16>(state_ptr)?;
            let raw_blocks = mem.read_vec(data_ptr, byte_len)?;
            let (blocks, _) = raw_blocks.as_chunks::<16>();
            crypto::ghash_pmull(&h, &mut state, blocks);
            mem.write_bytes(state_ptr, &state)?;
            Ok(0)
        }
        IntrinsicId::Crc32Ieee => {
            let init_crc = regs.x[0] as u32;
            let data_ptr = regs.x[1];
            let len = usize::try_from(regs.x[2]).map_err(|_| GuestMemError::BufferTooLarge)?;
            let data = mem.read_vec(data_ptr, len)?;
            Ok(u64::from(compress::crc32_ieee(init_crc, &data)))
        }
        IntrinsicId::Crc32cCastagnoli => {
            let init_crc = regs.x[0] as u32;
            let data_ptr = regs.x[1];
            let len = usize::try_from(regs.x[2]).map_err(|_| GuestMemError::BufferTooLarge)?;
            let data = mem.read_vec(data_ptr, len)?;
            Ok(u64::from(compress::crc32c_castagnoli(init_crc, &data)))
        }
        IntrinsicId::ZlibCompressBuffer => {
            let src_ptr = regs.x[0];
            let src_len = usize::try_from(regs.x[1]).map_err(|_| GuestMemError::BufferTooLarge)?;
            let dst_ptr = regs.x[2];
            let dst_cap = usize::try_from(regs.x[3]).map_err(|_| GuestMemError::BufferTooLarge)?;
            let level = regs.x[4] as i32;
            mem.ensure_writable(dst_ptr, dst_cap)?;
            let src = mem.read_vec(src_ptr, src_len)?;
            let mut dst = vec![0u8; dst_cap];
            match compress::zlib_compress_buffer(&src, &mut dst, level) {
                Ok(n) => {
                    mem.write_bytes(dst_ptr, &dst[..n])?;
                    Ok(n as u64)
                }
                Err(errno) => Ok(i64::from(errno) as u64),
            }
        }
        IntrinsicId::ZlibDecompressBuffer => {
            let src_ptr = regs.x[0];
            let src_len = usize::try_from(regs.x[1]).map_err(|_| GuestMemError::BufferTooLarge)?;
            let dst_ptr = regs.x[2];
            let dst_cap = usize::try_from(regs.x[3]).map_err(|_| GuestMemError::BufferTooLarge)?;
            mem.ensure_writable(dst_ptr, dst_cap)?;
            let src = mem.read_vec(src_ptr, src_len)?;
            let mut dst = vec![0u8; dst_cap];
            match compress::zlib_decompress_buffer(&src, &mut dst) {
                Ok(n) => {
                    mem.write_bytes(dst_ptr, &dst[..n])?;
                    Ok(n as u64)
                }
                Err(errno) => Ok(i64::from(errno) as u64),
            }
        }
        IntrinsicId::ZstdCompressBuffer => {
            let src_ptr = regs.x[0];
            let src_len = usize::try_from(regs.x[1]).map_err(|_| GuestMemError::BufferTooLarge)?;
            let dst_ptr = regs.x[2];
            let dst_cap = usize::try_from(regs.x[3]).map_err(|_| GuestMemError::BufferTooLarge)?;
            let level = regs.x[4] as i32;
            mem.ensure_writable(dst_ptr, dst_cap)?;
            let src = mem.read_vec(src_ptr, src_len)?;
            let mut dst = vec![0u8; dst_cap];
            match compress::zstd_compress_buffer(&src, &mut dst, level) {
                Ok(n) => {
                    mem.write_bytes(dst_ptr, &dst[..n])?;
                    Ok(n as u64)
                }
                Err(errno) => Ok(i64::from(errno) as u64),
            }
        }
        IntrinsicId::ZstdDecompressBuffer => {
            let src_ptr = regs.x[0];
            let src_len = usize::try_from(regs.x[1]).map_err(|_| GuestMemError::BufferTooLarge)?;
            let dst_ptr = regs.x[2];
            let dst_cap = usize::try_from(regs.x[3]).map_err(|_| GuestMemError::BufferTooLarge)?;
            mem.ensure_writable(dst_ptr, dst_cap)?;
            let src = mem.read_vec(src_ptr, src_len)?;
            let mut dst = vec![0u8; dst_cap];
            match compress::zstd_decompress_buffer(&src, &mut dst) {
                Ok(n) => {
                    mem.write_bytes(dst_ptr, &dst[..n])?;
                    Ok(n as u64)
                }
                Err(errno) => Ok(i64::from(errno) as u64),
            }
        }
        IntrinsicId::Sgemm => {
            let (m_u, n_u, k_u) = (regs.x[0], regs.x[1], regs.x[2]);
            let (a_ptr, b_ptr, c_ptr, flags) = (regs.x[3], regs.x[4], regs.x[5], regs.x[6]);
            let (a_elems, _) = checked_matrix_elems(m_u, k_u, 4)?;
            let (b_elems, _) = checked_matrix_elems(k_u, n_u, 4)?;
            let (c_elems, c_bytes) = checked_matrix_elems(m_u, n_u, 4)?;
            let (m, n, k) = (m_u as usize, n_u as usize, k_u as usize);
            let (alpha, beta) = if (flags & matrix::GEMM_FLAG_ALPHA_BETA_VREGS) != 0 {
                (
                    f32::from_bits(regs.v_lo[0] as u32),
                    f32::from_bits(regs.v_lo[1] as u32),
                )
            } else if (flags & matrix::GEMM_FLAG_ACCUMULATE) != 0 {
                (1.0f32, 1.0f32)
            } else {
                (1.0f32, 0.0f32)
            };
            mem.ensure_writable(c_ptr, c_bytes)?;
            let a = read_f32_vec(mem, a_ptr, a_elems)?;
            let b = read_f32_vec(mem, b_ptr, b_elems)?;
            let mut c = if beta != 0.0 {
                read_f32_vec(mem, c_ptr, c_elems)?
            } else {
                vec![0.0f32; c_elems]
            };
            matrix::sgemm(m, n, k, alpha, &a, &b, beta, &mut c);
            write_f32_slice(mem, c_ptr, &c)?;
            Ok(0)
        }
        IntrinsicId::Dgemm => {
            let (m_u, n_u, k_u) = (regs.x[0], regs.x[1], regs.x[2]);
            let (a_ptr, b_ptr, c_ptr, flags) = (regs.x[3], regs.x[4], regs.x[5], regs.x[6]);
            let (a_elems, _) = checked_matrix_elems(m_u, k_u, 8)?;
            let (b_elems, _) = checked_matrix_elems(k_u, n_u, 8)?;
            let (c_elems, c_bytes) = checked_matrix_elems(m_u, n_u, 8)?;
            let (m, n, k) = (m_u as usize, n_u as usize, k_u as usize);
            let (alpha, beta) = if (flags & matrix::GEMM_FLAG_ALPHA_BETA_VREGS) != 0 {
                (f64::from_bits(regs.v_lo[0]), f64::from_bits(regs.v_lo[1]))
            } else if (flags & matrix::GEMM_FLAG_ACCUMULATE) != 0 {
                (1.0f64, 1.0f64)
            } else {
                (1.0f64, 0.0f64)
            };
            mem.ensure_writable(c_ptr, c_bytes)?;
            let a = read_f64_vec(mem, a_ptr, a_elems)?;
            let b = read_f64_vec(mem, b_ptr, b_elems)?;
            let mut c = if beta != 0.0 {
                read_f64_vec(mem, c_ptr, c_elems)?
            } else {
                vec![0.0f64; c_elems]
            };
            matrix::dgemm(m, n, k, alpha, &a, &b, beta, &mut c);
            write_f64_slice(mem, c_ptr, &c)?;
            Ok(0)
        }
        IntrinsicId::Cgemm => {
            let (m_u, n_u, k_u) = (regs.x[0], regs.x[1], regs.x[2]);
            let (a_ptr, b_ptr, c_ptr, flags) = (regs.x[3], regs.x[4], regs.x[5], regs.x[6]);
            let (a_elems, a_bytes) = checked_matrix_elems(m_u, k_u, 8)?;
            let (b_elems, b_bytes) = checked_matrix_elems(k_u, n_u, 8)?;
            let (c_elems, c_bytes) = checked_matrix_elems(m_u, n_u, 8)?;
            let (m, n, k) = (m_u as usize, n_u as usize, k_u as usize);
            let accumulate = (flags & matrix::GEMM_FLAG_ACCUMULATE) != 0;
            mem.ensure_writable(c_ptr, c_bytes)?;
            let a_raw = mem.read_vec(a_ptr, a_bytes)?;
            let b_raw = mem.read_vec(b_ptr, b_bytes)?;
            let mut a = Vec::with_capacity(a_elems);
            for ch in a_raw.as_chunks::<8>().0 {
                a.push([
                    f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]),
                    f32::from_le_bytes([ch[4], ch[5], ch[6], ch[7]]),
                ]);
            }
            let mut b = Vec::with_capacity(b_elems);
            for ch in b_raw.as_chunks::<8>().0 {
                b.push([
                    f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]),
                    f32::from_le_bytes([ch[4], ch[5], ch[6], ch[7]]),
                ]);
            }
            let mut c = if accumulate {
                let c_raw = mem.read_vec(c_ptr, c_bytes)?;
                let mut v = Vec::with_capacity(c_elems);
                for ch in c_raw.as_chunks::<8>().0 {
                    v.push([
                        f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]),
                        f32::from_le_bytes([ch[4], ch[5], ch[6], ch[7]]),
                    ]);
                }
                v
            } else {
                vec![[0.0f32; 2]; c_elems]
            };
            let beta = if accumulate { [1.0, 0.0] } else { [0.0, 0.0] };
            matrix::cgemm(m, n, k, [1.0, 0.0], &a, &b, beta, &mut c);
            let mut out = Vec::with_capacity(c_bytes);
            for &[re, im] in &c {
                out.extend_from_slice(&re.to_le_bytes());
                out.extend_from_slice(&im.to_le_bytes());
            }
            mem.write_bytes(c_ptr, &out)?;
            Ok(0)
        }
        IntrinsicId::Zgemm => {
            let (m_u, n_u, k_u) = (regs.x[0], regs.x[1], regs.x[2]);
            let (a_ptr, b_ptr, c_ptr, flags) = (regs.x[3], regs.x[4], regs.x[5], regs.x[6]);
            let (a_elems, a_bytes) = checked_matrix_elems(m_u, k_u, 16)?;
            let (b_elems, b_bytes) = checked_matrix_elems(k_u, n_u, 16)?;
            let (c_elems, c_bytes) = checked_matrix_elems(m_u, n_u, 16)?;
            let (m, n, k) = (m_u as usize, n_u as usize, k_u as usize);
            let accumulate = (flags & matrix::GEMM_FLAG_ACCUMULATE) != 0;
            mem.ensure_writable(c_ptr, c_bytes)?;
            let a_raw = mem.read_vec(a_ptr, a_bytes)?;
            let b_raw = mem.read_vec(b_ptr, b_bytes)?;
            let mut a = Vec::with_capacity(a_elems);
            for ch in a_raw.as_chunks::<16>().0 {
                a.push([
                    f64::from_le_bytes([ch[0], ch[1], ch[2], ch[3], ch[4], ch[5], ch[6], ch[7]]),
                    f64::from_le_bytes([
                        ch[8], ch[9], ch[10], ch[11], ch[12], ch[13], ch[14], ch[15],
                    ]),
                ]);
            }
            let mut b = Vec::with_capacity(b_elems);
            for ch in b_raw.as_chunks::<16>().0 {
                b.push([
                    f64::from_le_bytes([ch[0], ch[1], ch[2], ch[3], ch[4], ch[5], ch[6], ch[7]]),
                    f64::from_le_bytes([
                        ch[8], ch[9], ch[10], ch[11], ch[12], ch[13], ch[14], ch[15],
                    ]),
                ]);
            }
            let mut c = if accumulate {
                let c_raw = mem.read_vec(c_ptr, c_bytes)?;
                let mut v = Vec::with_capacity(c_elems);
                for ch in c_raw.as_chunks::<16>().0 {
                    v.push([
                        f64::from_le_bytes([
                            ch[0], ch[1], ch[2], ch[3], ch[4], ch[5], ch[6], ch[7],
                        ]),
                        f64::from_le_bytes([
                            ch[8], ch[9], ch[10], ch[11], ch[12], ch[13], ch[14], ch[15],
                        ]),
                    ]);
                }
                v
            } else {
                vec![[0.0f64; 2]; c_elems]
            };
            let beta = if accumulate { [1.0, 0.0] } else { [0.0, 0.0] };
            matrix::zgemm(m, n, k, [1.0, 0.0], &a, &b, beta, &mut c);
            let mut out = Vec::with_capacity(c_bytes);
            for &[re, im] in &c {
                out.extend_from_slice(&re.to_le_bytes());
                out.extend_from_slice(&im.to_le_bytes());
            }
            mem.write_bytes(c_ptr, &out)?;
            Ok(0)
        }
        IntrinsicId::I8mmMatmul => {
            let (m_u, n_u, k_u) = (regs.x[0], regs.x[1], regs.x[2]);
            let (a_ptr, b_ptr, c_ptr, flags) = (regs.x[3], regs.x[4], regs.x[5], regs.x[6]);
            let (_, a_bytes) = checked_matrix_elems(m_u, k_u, 1)?;
            let (_, b_bytes) = checked_matrix_elems(k_u, n_u, 1)?;
            let (c_elems, c_bytes) = checked_matrix_elems(m_u, n_u, 4)?;
            let (m, n, k) = (m_u as usize, n_u as usize, k_u as usize);
            let accumulate = (flags & matrix::GEMM_FLAG_ACCUMULATE) != 0;
            mem.ensure_writable(c_ptr, c_bytes)?;
            let a_raw = mem.read_vec(a_ptr, a_bytes)?;
            let b_raw = mem.read_vec(b_ptr, b_bytes)?;
            let a: Vec<i8> = a_raw.into_iter().map(|u| u as i8).collect();
            let b: Vec<i8> = b_raw.into_iter().map(|u| u as i8).collect();
            let mut c = if accumulate {
                let c_raw = mem.read_vec(c_ptr, c_bytes)?;
                c_raw
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|&ch| i32::from_le_bytes(ch))
                    .collect()
            } else {
                vec![0i32; c_elems]
            };
            matrix::i8mm_matmul(m, n, k, &a, &b, &mut c, accumulate);
            let mut out = Vec::with_capacity(c_bytes);
            for &v in &c {
                out.extend_from_slice(&v.to_le_bytes());
            }
            mem.write_bytes(c_ptr, &out)?;
            Ok(0)
        }
        IntrinsicId::Bf16Matmul => {
            let (m_u, n_u, k_u) = (regs.x[0], regs.x[1], regs.x[2]);
            let (a_ptr, b_ptr, c_ptr, flags) = (regs.x[3], regs.x[4], regs.x[5], regs.x[6]);
            let (_, a_bytes) = checked_matrix_elems(m_u, k_u, 2)?;
            let (_, b_bytes) = checked_matrix_elems(k_u, n_u, 2)?;
            let (c_elems, c_bytes) = checked_matrix_elems(m_u, n_u, 4)?;
            let (m, n, k) = (m_u as usize, n_u as usize, k_u as usize);
            let accumulate = (flags & matrix::GEMM_FLAG_ACCUMULATE) != 0;
            mem.ensure_writable(c_ptr, c_bytes)?;
            let a_raw = mem.read_vec(a_ptr, a_bytes)?;
            let b_raw = mem.read_vec(b_ptr, b_bytes)?;
            let a: Vec<u16> = a_raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&ch| u16::from_le_bytes(ch))
                .collect();
            let b: Vec<u16> = b_raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&ch| u16::from_le_bytes(ch))
                .collect();
            let mut c = if accumulate {
                read_f32_vec(mem, c_ptr, c_elems)?
            } else {
                vec![0.0f32; c_elems]
            };
            matrix::bf16_matmul(m, n, k, &a, &b, &mut c, accumulate);
            write_f32_slice(mem, c_ptr, &c)?;
            Ok(0)
        }
        IntrinsicId::GgmlVecDotQ8_0 => {
            let n = usize::try_from(regs.x[0]).map_err(|_| GuestMemError::BufferTooLarge)?;
            let out_ptr = regs.x[1];
            let vx_ptr = regs.x[2];
            let vy_ptr = regs.x[3];
            if !n.is_multiple_of(matrix::GGML_QK8_0) {
                return Err(GuestMemError::InvalidArg);
            }
            let nb = n / matrix::GGML_QK8_0;
            let bytes = nb
                .checked_mul(matrix::GGML_Q8_0_BLOCK_BYTES)
                .ok_or(GuestMemError::Overflow)?;
            if out_ptr != 0 {
                mem.ensure_writable(out_ptr, 4)?;
            }
            let vx = mem.read_vec(vx_ptr, bytes)?;
            let vy = mem.read_vec(vy_ptr, bytes)?;
            let dot = matrix::ggml_vec_dot_q8_0(n, &vx, &vy)
                .map_err(|_| GuestMemError::InvalidArg)?;
            if out_ptr != 0 {
                mem.write_bytes(out_ptr, &dot.to_le_bytes())?;
                Ok(0)
            } else {
                let bits = u64::from(dot.to_bits());
                regs.v_lo[0] = bits;
                regs.wrote_v0 = true;
                Ok(bits)
            }
        }
        IntrinsicId::FftComplexF64 => {
            let data_ptr = regs.x[0];
            let n = usize::try_from(regs.x[1]).map_err(|_| GuestMemError::BufferTooLarge)?;
            let inverse = regs.x[2] != 0;
            if n == 0 || !n.is_power_of_two() {
                return Err(GuestMemError::InvalidArg);
            }
            let bytes = n.checked_mul(16).ok_or(GuestMemError::Overflow)?;
            mem.ensure_writable(data_ptr, bytes)?;
            let raw = mem.read_vec(data_ptr, bytes)?;
            let mut data = Vec::with_capacity(n);
            for ch in raw.as_chunks::<16>().0 {
                data.push([
                    f64::from_le_bytes([ch[0], ch[1], ch[2], ch[3], ch[4], ch[5], ch[6], ch[7]]),
                    f64::from_le_bytes([
                        ch[8], ch[9], ch[10], ch[11], ch[12], ch[13], ch[14], ch[15],
                    ]),
                ]);
            }
            matrix::fft_complex_f64(&mut data, inverse).map_err(|_| GuestMemError::InvalidArg)?;
            let mut out = Vec::with_capacity(bytes);
            for &[re, im] in &data {
                out.extend_from_slice(&re.to_le_bytes());
                out.extend_from_slice(&im.to_le_bytes());
            }
            mem.write_bytes(data_ptr, &out)?;
            Ok(0)
        }
    }
}
