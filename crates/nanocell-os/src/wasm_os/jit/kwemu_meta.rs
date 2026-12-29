//! Lightweight `"kwemu.fn"` custom-section wire format and canonical codegen Wasm hashing
//! for deduplicating persistent `.cwasm` JIT artifacts across shifted provenance metadata.

use std::borrow::Cow;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use wasm_encoder::{CustomSection, Section};
use wasmparser::{Parser, Payload};
use wasmtime::error::Context;
use wasmtime::{Result, bail, format_err};

/// Custom section name for `kwemu` fragment-to-function provenance metadata.
pub(crate) const KWEMU_FN_SECTION_NAME: &str = "kwemu.fn";
/// Magic header bytes inside `"kwemu.fn"` custom section payload.
pub(crate) const KWEMU_FN_MAGIC: [u8; 4] = *b"KWFN";
/// Wire format version for `"kwemu.fn"` custom section payload.
pub(crate) const KWEMU_FN_VERSION: u8 = 1;
const KWEMU_FN_HEADER_LEN: usize = 32;

/// Custom section name for `kwemu` register-local ABI & exit-site map (used by host fast inliner).
pub(crate) const KWEMU_ABI_SECTION_NAME: &str = "kwemu.abi";
/// Magic header bytes inside `"kwemu.abi"` custom section payload.
pub(crate) const KWEMU_ABI_MAGIC: [u8; 4] = *b"KWAB";
/// Wire format version for `"kwemu.abi"` custom section payload.
pub(crate) const KWEMU_ABI_VERSION: u8 = 1;
const KWEMU_ABI_HEADER_LEN: usize = 116;
const KWEMU_ABI_EXIT_SITE_LEN: usize = 16;
pub(crate) const KWEMU_ABI_LOCAL_UNUSED: u16 = 0xffff;

pub(crate) const ABI_FLAG_MEM32: u8 = 1 << 0;
pub(crate) const ABI_FLAG_HW_MMU: u8 = 1 << 1;
pub(crate) const ABI_FLAG_SIMD: u8 = 1 << 2;
pub(crate) const ABI_FLAG_RO_SEALED: u8 = 1 << 3;
pub(crate) const ABI_FLAG_IS_V2: u8 = 1 << 4;
pub(crate) const ABI_FLAG_NO_BUDGET: u8 = 1 << 5;
pub(crate) const ABI_FLAG_INLINEABLE_CALLEE: u8 = 1 << 6;

pub(crate) const ABI_EXIT_KIND_CHAIN_BRANCH: u8 = 0;
pub(crate) const ABI_EXIT_KIND_DIRECT_BL_CALL: u8 = 1;
pub(crate) const ABI_EXIT_KIND_TAIL_CALL: u8 = 2;
#[allow(dead_code)]
pub(crate) const ABI_EXIT_FLAG_RO_TARGET: u8 = 1 << 0;

/// Fragment metadata flag: complete standalone guest function.
#[allow(dead_code)]
pub(crate) const FN_FLAG_COMPLETE: u8 = 1 << 0;
/// Fragment metadata flag: partial fragment of a guest function (`fn_entry_pc`).
pub(crate) const FN_FLAG_FRAGMENT: u8 = 1 << 1;
/// Fragment metadata flag: cold fragment eligible for outlining outside hot core.
#[allow(dead_code)]
pub(crate) const FN_FLAG_COLD_OUTLINE: u8 = 1 << 2;
/// Fragment metadata flag: read-only sealed `.text` provenance.
pub(crate) const FN_FLAG_RO_SEALED: u8 = 1 << 3;

/// Decoded provenance metadata from a `"kwemu.fn"` Wasm custom section (v1, little-endian).
///
/// Exact v1 binary wire format:
/// - `0..4`: `magic = b"KWFN"`
/// - `4`: `version = 1`
/// - `5`: `flags`
/// - `6..8`: `reserved = 0` (`u16` LE)
/// - `8..16`: `fn_entry_pc: u64` LE
/// - `16..24`: `entry_pc: u64` LE
/// - `24..28`: `insn_count: u32` LE
/// - `28..30`: `n_members: u16` LE
/// - `30..32`: `n_internal_exits: u16` LE
/// - `32..`: `member_pcs: [u64; n_members]` LE followed by `internal_exit_pcs: [u64; n_internal_exits]` LE
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct FnFragmentMeta {
    pub version: u8,
    pub flags: u8,
    pub fn_entry_pc: u64,
    pub entry_pc: u64,
    pub insn_count: u32,
    pub member_pcs: Vec<u64>,
    pub internal_exit_pcs: Vec<u64>,
    pub explicit_section: bool,
}

impl FnFragmentMeta {
    /// Parse a `"kwemu.fn"` v1 custom section payload (exact little-endian wire format).
    pub(crate) fn parse_payload(data: &[u8]) -> Result<Self> {
        if data.len() < KWEMU_FN_HEADER_LEN {
            bail!(
                "kwemu.fn payload too short: {} bytes (need at least {KWEMU_FN_HEADER_LEN})",
                data.len()
            );
        }
        if data[0..4] != KWEMU_FN_MAGIC {
            bail!("kwemu.fn invalid magic: {:?}", &data[0..4]);
        }
        let version = data[4];
        if version != KWEMU_FN_VERSION {
            bail!("kwemu.fn unsupported version {version} (expected {KWEMU_FN_VERSION})");
        }
        let flags = data[5];
        let reserved = u16::from_le_bytes([data[6], data[7]]);
        if reserved != 0 {
            bail!("kwemu.fn non-zero reserved field: 0x{reserved:04x}");
        }
        let fn_entry_pc = u64::from_le_bytes(
            <[u8; 8]>::try_from(&data[8..16]).context("kwemu.fn fn_entry_pc bytes")?,
        );
        let entry_pc = u64::from_le_bytes(
            <[u8; 8]>::try_from(&data[16..24]).context("kwemu.fn entry_pc bytes")?,
        );
        let insn_count = u32::from_le_bytes(
            <[u8; 4]>::try_from(&data[24..28]).context("kwemu.fn insn_count bytes")?,
        );
        let n_members = u16::from_le_bytes([data[28], data[29]]) as usize;
        let n_internal_exits = u16::from_le_bytes([data[30], data[31]]) as usize;

        let total_pcs = n_members
            .checked_add(n_internal_exits)
            .context("kwemu.fn pc count overflow")?;
        let expected_len = total_pcs
            .checked_mul(8)
            .and_then(|n| n.checked_add(KWEMU_FN_HEADER_LEN))
            .context("kwemu.fn payload length overflow")?;
        if data.len() != expected_len {
            bail!(
                "kwemu.fn payload length mismatch: got {}, expected {expected_len} (n_members={n_members}, n_internal_exits={n_internal_exits})",
                data.len()
            );
        }

        let mut cursor = KWEMU_FN_HEADER_LEN;
        let mut member_pcs = Vec::with_capacity(n_members);
        for _ in 0..n_members {
            member_pcs.push(u64::from_le_bytes(
                <[u8; 8]>::try_from(&data[cursor..cursor + 8])
                    .context("kwemu.fn member_pc bytes")?,
            ));
            cursor += 8;
        }
        let mut internal_exit_pcs = Vec::with_capacity(n_internal_exits);
        for _ in 0..n_internal_exits {
            internal_exit_pcs.push(u64::from_le_bytes(
                <[u8; 8]>::try_from(&data[cursor..cursor + 8])
                    .context("kwemu.fn internal_exit_pc bytes")?,
            ));
            cursor += 8;
        }

        Ok(Self {
            version,
            flags,
            fn_entry_pc,
            entry_pc,
            insn_count,
            member_pcs,
            internal_exit_pcs,
            explicit_section: true,
        })
    }

    /// Encode this metadata into the exact `"kwemu.fn"` v1 binary payload.
    #[allow(dead_code)]
    pub(crate) fn encode_payload(&self) -> Result<Vec<u8>> {
        if self.version != KWEMU_FN_VERSION {
            bail!(
                "kwemu.fn cannot encode unsupported version {} (expected {KWEMU_FN_VERSION})",
                self.version
            );
        }
        let n_members = u16::try_from(self.member_pcs.len())
            .map_err(|_| format_err!("kwemu.fn member_pcs count exceeds u16::MAX"))?;
        let n_internal_exits = u16::try_from(self.internal_exit_pcs.len())
            .map_err(|_| format_err!("kwemu.fn internal_exit_pcs count exceeds u16::MAX"))?;

        let total_len =
            KWEMU_FN_HEADER_LEN + 8 * (self.member_pcs.len() + self.internal_exit_pcs.len());
        let mut out = Vec::with_capacity(total_len);
        out.extend_from_slice(&KWEMU_FN_MAGIC);
        out.push(self.version);
        out.push(self.flags);
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&self.fn_entry_pc.to_le_bytes());
        out.extend_from_slice(&self.entry_pc.to_le_bytes());
        out.extend_from_slice(&self.insn_count.to_le_bytes());
        out.extend_from_slice(&n_members.to_le_bytes());
        out.extend_from_slice(&n_internal_exits.to_le_bytes());
        for &pc in &self.member_pcs {
            out.extend_from_slice(&pc.to_le_bytes());
        }
        for &pc in &self.internal_exit_pcs {
            out.extend_from_slice(&pc.to_le_bytes());
        }
        Ok(out)
    }

    /// Build a `wasm_encoder::CustomSection` ready to append to a Wasm module.
    #[allow(dead_code)]
    pub(crate) fn encode_custom_section(&self) -> Result<CustomSection<'static>> {
        let payload = self.encode_payload()?;
        Ok(CustomSection {
            name: Cow::Borrowed(KWEMU_FN_SECTION_NAME),
            data: Cow::Owned(payload),
        })
    }

    /// Construct an inferred single-entry fallback for legacy blocks lacking `"kwemu.fn"`.
    #[allow(dead_code)]
    pub(crate) fn inferred_legacy(own_pcs: &[u64], code_bytes: usize) -> Self {
        let entry_pc = own_pcs.first().copied().unwrap_or(0);
        Self {
            version: KWEMU_FN_VERSION,
            flags: FN_FLAG_COMPLETE,
            fn_entry_pc: entry_pc,
            entry_pc,
            insn_count: (code_bytes / 16).max(1) as u32,
            member_pcs: own_pcs.to_vec(),
            internal_exit_pcs: Vec::new(),
            explicit_section: false,
        }
    }

    #[inline]
    pub(crate) fn is_fragment(&self) -> bool {
        (self.flags & FN_FLAG_FRAGMENT) != 0
    }

    #[inline]
    pub(crate) fn is_ro_sealed(&self) -> bool {
        (self.flags & FN_FLAG_RO_SEALED) != 0
    }
}

/// Lightweight scan extracting the `"kwemu.fn"` custom section (if present) from raw Wasm bytes.
pub(crate) fn parse_fn_meta_from_wasm(wasm_bytes: &[u8]) -> Result<Option<FnFragmentMeta>> {
    for payload in Parser::new(0).parse_all(wasm_bytes) {
        let payload = payload.context("wasmparser scan error")?;
        if let Payload::CustomSection(reader) = payload
            && reader.name() == KWEMU_FN_SECTION_NAME
        {
            return FnFragmentMeta::parse_payload(reader.data()).map(Some);
        }
    }
    Ok(None)
}

/// Append a valid `"kwemu.fn"` Wasm custom section to the end of `wasm_bytes` without
/// altering Code section or `metadata.code.branch_hint` offsets.
#[allow(dead_code)]
pub(crate) fn append_fn_meta_section(wasm_bytes: &[u8], meta: &FnFragmentMeta) -> Result<Vec<u8>> {
    let sec = meta.encode_custom_section()?;
    let mut out = Vec::with_capacity(wasm_bytes.len() + sec.data.len() + 16);
    out.extend_from_slice(wasm_bytes);
    sec.append_to(&mut out);
    Ok(out)
}

/// Compute a canonical semantic codegen-only SHA-256 hash when `wasm_bytes` carries
/// whitelisted non-semantic custom sections (`"name"`, `"metadata.code.branch_hint"`, or any
/// `"kwemu.*"` provenance section) or an unshared `("env", "guest_va")` memory limits flag
/// (`0x01`, which `nanocell-os` unconditionally normalizes to `0x03` shared before compile).
///
/// Returns `None` in ~15 ns when `wasm_bytes` is already canonical, meaning raw
/// `Sha256(wasm_bytes)` is already the canonical semantic hash.
pub(crate) fn canonical_codegen_hash_bytes(wasm_bytes: &[u8]) -> Option<[u8; 32]> {
    if wasm_bytes.len() < 8 || &wasm_bytes[..4] != b"\0asm" {
        return None;
    }

    #[inline]
    fn is_skippable_custom_name(name: &str) -> bool {
        name == "name" || name == "metadata.code.branch_hint" || name.starts_with("kwemu.")
    }

    fn find_unshared_guest_va_flags_offset(payload: &[u8], payload_offset: usize) -> Option<usize> {
        fn skip_limits(r: &mut wasmparser::BinaryReader<'_>) -> Option<()> {
            let flags = r.read_u8().ok()?;
            let _min = r.read_var_u64().ok()?;
            if (flags & 0x01) != 0 {
                let _max = r.read_var_u64().ok()?;
            }
            if (flags & 0x08) != 0 {
                let _page_size_log2 = r.read_var_u32().ok()?;
            }
            Some(())
        }
        let mut r = wasmparser::BinaryReader::new(payload, payload_offset as u64);
        let count = r.read_var_u32().ok()?;
        for _ in 0..count {
            let mod_name = r.read_string().ok()?;
            let fld_name = r.read_string().ok()?;
            match r.read_u8().ok()? {
                0x00 => {
                    let _ = r.read_var_u32().ok()?;
                }
                0x01 => {
                    let _ = r.read_u8().ok()?;
                    skip_limits(&mut r)?;
                }
                0x02 => {
                    let flags_pos = usize::try_from(r.original_position()).ok()?;
                    if mod_name == "env" && fld_name == "guest_va" {
                        let flags = r.read_u8().ok()?;
                        return (flags == 0x01).then_some(flags_pos);
                    }
                    skip_limits(&mut r)?;
                }
                0x03 => {
                    let _ = r.read_bytes(2).ok()?;
                }
                _ => return None,
            }
        }
        None
    }

    // Pass 1: fast zero-allocation structural scan via `wasmparser::BinaryReader`.
    let mut has_canonical_change = false;
    let mut guest_va_flags_pos: Option<usize> = None;
    {
        let mut r = wasmparser::BinaryReader::new(&wasm_bytes[8..], 8);
        while !r.eof() {
            let sec_id = r.read_u8().ok()?;
            let sec_len = usize::try_from(r.read_var_u32().ok()?).ok()?;
            let payload_start = usize::try_from(r.original_position()).ok()?;
            let payload = r.read_bytes(sec_len).ok()?;
            if sec_id == 0 {
                let mut cr = wasmparser::BinaryReader::new(payload, payload_start as u64);
                if let Ok(name) = cr.read_string()
                    && is_skippable_custom_name(name)
                {
                    has_canonical_change = true;
                }
            } else if sec_id == 2
                && guest_va_flags_pos.is_none()
                && let Some(pos) = find_unshared_guest_va_flags_offset(payload, payload_start)
                && wasm_bytes.get(pos) == Some(&0x01)
            {
                guest_va_flags_pos = Some(pos);
                has_canonical_change = true;
            }
        }
    }
    if !has_canonical_change {
        return None;
    }

    // Pass 2: hash Wasm header + all semantic sections (and non-whitelisted custom sections).
    let mut hasher = Sha256::new();
    hasher.update(&wasm_bytes[..8]);
    let mut r = wasmparser::BinaryReader::new(&wasm_bytes[8..], 8);
    while !r.eof() {
        let sec_start = usize::try_from(r.original_position()).ok()?;
        let sec_id = r.read_u8().ok()?;
        let sec_len = usize::try_from(r.read_var_u32().ok()?).ok()?;
        let payload_start = usize::try_from(r.original_position()).ok()?;
        let payload = r.read_bytes(sec_len).ok()?;
        let sec_end = usize::try_from(r.original_position()).ok()?;
        if sec_id == 0 {
            let mut cr = wasmparser::BinaryReader::new(payload, payload_start as u64);
            if let Ok(name) = cr.read_string()
                && is_skippable_custom_name(name)
            {
                continue;
            }
        }
        if sec_id == 2
            && let Some(pos) = guest_va_flags_pos
            && pos >= sec_start
            && pos < sec_end
        {
            hasher.update(&wasm_bytes[sec_start..pos]);
            hasher.update([0x03]);
            hasher.update(&wasm_bytes[pos + 1..sec_end]);
        } else {
            hasher.update(&wasm_bytes[sec_start..sec_end]);
        }
    }
    Some(hasher.finalize().into())
}

/// Always-present canonical semantic SHA-256 hash for a guest JIT Wasm module.
#[allow(dead_code)]
pub(crate) fn canonical_jit_wasm_hash(wasm_bytes: &[u8]) -> [u8; 32] {
    canonical_codegen_hash_bytes(wasm_bytes).unwrap_or_else(|| Sha256::digest(wasm_bytes).into())
}

// ---------------------------------------------------------------------------
// `"kwemu.abi"` v1 Custom Section Wire Format (Register-Local Map & Exit Sites)
// ---------------------------------------------------------------------------

/// Constant-PC exit site inside func 0's body instructions eligible for host-side
/// cross-module fast inlining (`jit/fast_inline.rs`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct KwemuAbiExitSite {
    pub target_pc: u64,
    pub site_off: u32,
    pub site_len: u16,
    pub site_kind: u8,
    pub site_flags: u8,
}

/// Decoded `"kwemu.abi"` v1 metadata emitted by `kwemu` under `CAP_RELOCATABLE`.
///
/// Carries the exact physical Wasm local indices of guest GPRs (`x0..x30, sp`) and control
/// locals, func 0's register-load prologue end / register-store epilogue start offsets, and
/// constant-PC `chainOut`/`BL` exit sites so the host fast inliner can merge cross-module
/// locals in O(N) without fragile instruction pattern matching.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct KwemuAbiMeta {
    pub version: u8,
    pub flags: u8,
    pub entry_pc: u64,
    pub gpr_live_in: u32,
    pub gpr_dirty: u32,
    pub prologue_end: u32,
    pub epilogue_start: u32,
    pub l_x: u16,
    pub l_cpu: u16,
    pub l_irq: u16,
    pub l_jl: u16,
    pub l_npc: u16,
    pub l_code: u16,
    pub l_nzcv: u16,
    pub l_tpidr: u16,
    pub gpr_locals: [u16; 32],
    pub vreg_locals: Option<[u16; 32]>,
    pub exit_sites: Vec<KwemuAbiExitSite>,
}

impl KwemuAbiMeta {
    #[inline]
    pub(crate) fn is_mem32(&self) -> bool {
        (self.flags & ABI_FLAG_MEM32) != 0
    }

    #[inline]
    pub(crate) fn is_ro_sealed(&self) -> bool {
        (self.flags & ABI_FLAG_RO_SEALED) != 0
    }

    #[inline]
    pub(crate) fn is_v2(&self) -> bool {
        (self.flags & ABI_FLAG_IS_V2) != 0
    }

    #[inline]
    pub(crate) fn is_inlineable_callee(&self) -> bool {
        (self.flags & ABI_FLAG_INLINEABLE_CALLEE) != 0
            && !self.is_v2()
            && self.is_ro_sealed()
            && self.prologue_end > 0
            && self.epilogue_start > self.prologue_end
    }

    /// Flags that must match identically between caller and callee before fast inlining.
    #[inline]
    pub(crate) fn compat_flags(&self) -> u8 {
        self.flags & (ABI_FLAG_MEM32 | ABI_FLAG_HW_MMU | ABI_FLAG_SIMD | ABI_FLAG_NO_BUDGET)
    }

    pub(crate) fn parse_payload(data: &[u8]) -> Result<Self> {
        if data.len() < KWEMU_ABI_HEADER_LEN {
            bail!(
                "kwemu.abi payload too short: {} bytes (need at least {KWEMU_ABI_HEADER_LEN})",
                data.len()
            );
        }
        if data[0..4] != KWEMU_ABI_MAGIC {
            bail!("kwemu.abi invalid magic: {:?}", &data[0..4]);
        }
        let version = data[4];
        if version != KWEMU_ABI_VERSION {
            bail!("kwemu.abi unsupported version {version} (expected {KWEMU_ABI_VERSION})");
        }
        let flags = data[5];
        let reserved = u16::from_le_bytes([data[6], data[7]]);
        if reserved != 0 {
            bail!("kwemu.abi non-zero reserved field: 0x{reserved:04x}");
        }
        let u16_at = |off: usize| u16::from_le_bytes([data[off], data[off + 1]]);
        let u32_at = |off: usize| {
            u32::from_le_bytes([data[off], data[off + 1], data[off + 2], data[off + 3]])
        };
        let u64_at = |off: usize| {
            u64::from_le_bytes([
                data[off],
                data[off + 1],
                data[off + 2],
                data[off + 3],
                data[off + 4],
                data[off + 5],
                data[off + 6],
                data[off + 7],
            ])
        };

        let entry_pc = u64_at(8);
        let gpr_live_in = u32_at(16);
        let gpr_dirty = u32_at(20);
        let prologue_end = u32_at(24);
        let epilogue_start = u32_at(28);
        let l_x = u16_at(32);
        let l_cpu = u16_at(34);
        let l_irq = u16_at(36);
        let l_jl = u16_at(38);
        let l_npc = u16_at(40);
        let l_code = u16_at(42);
        let l_nzcv = u16_at(44);
        let l_tpidr = u16_at(46);
        let n_exit_sites = u16_at(48) as usize;
        let n_vreg_locals = u16_at(50) as usize;
        if n_vreg_locals != 0 && n_vreg_locals != 32 {
            bail!("kwemu.abi invalid n_vreg_locals {n_vreg_locals} (expected 0 or 32)");
        }

        let mut gpr_locals = [KWEMU_ABI_LOCAL_UNUSED; 32];
        for (i, slot) in gpr_locals.iter_mut().enumerate() {
            *slot = u16_at(52 + i * 2);
        }

        let expected_len = KWEMU_ABI_HEADER_LEN
            .checked_add(n_vreg_locals * 2)
            .and_then(|n| n.checked_add(n_exit_sites.checked_mul(KWEMU_ABI_EXIT_SITE_LEN)?))
            .context("kwemu.abi payload length overflow")?;
        if data.len() != expected_len {
            bail!(
                "kwemu.abi payload length mismatch: got {}, expected {expected_len}",
                data.len()
            );
        }

        let mut cursor = KWEMU_ABI_HEADER_LEN;
        let vreg_locals = if n_vreg_locals == 32 {
            let mut arr = [KWEMU_ABI_LOCAL_UNUSED; 32];
            for slot in &mut arr {
                *slot = u16_at(cursor);
                cursor += 2;
            }
            Some(arr)
        } else {
            None
        };

        let mut exit_sites = Vec::with_capacity(n_exit_sites);
        for _ in 0..n_exit_sites {
            let target_pc = u64_at(cursor);
            let site_off = u32_at(cursor + 8);
            let site_len = u16_at(cursor + 12);
            let site_kind = data[cursor + 14];
            let site_flags = data[cursor + 15];
            cursor += KWEMU_ABI_EXIT_SITE_LEN;
            exit_sites.push(KwemuAbiExitSite {
                target_pc,
                site_off,
                site_len,
                site_kind,
                site_flags,
            });
        }

        Ok(Self {
            version,
            flags,
            entry_pc,
            gpr_live_in,
            gpr_dirty,
            prologue_end,
            epilogue_start,
            l_x,
            l_cpu,
            l_irq,
            l_jl,
            l_npc,
            l_code,
            l_nzcv,
            l_tpidr,
            gpr_locals,
            vreg_locals,
            exit_sites,
        })
    }

    #[allow(dead_code)]
    pub(crate) fn encode_payload(&self) -> Result<Vec<u8>> {
        if self.version != KWEMU_ABI_VERSION {
            bail!(
                "kwemu.abi cannot encode unsupported version {} (expected {KWEMU_ABI_VERSION})",
                self.version
            );
        }
        let n_exit_sites = u16::try_from(self.exit_sites.len())
            .map_err(|_| format_err!("kwemu.abi exit_sites count exceeds u16::MAX"))?;
        let n_vreg_locals: u16 = if self.vreg_locals.is_some() { 32 } else { 0 };
        let total = KWEMU_ABI_HEADER_LEN
            + usize::from(n_vreg_locals) * 2
            + self.exit_sites.len() * KWEMU_ABI_EXIT_SITE_LEN;
        let mut out = Vec::with_capacity(total);
        out.extend_from_slice(&KWEMU_ABI_MAGIC);
        out.push(self.version);
        out.push(self.flags);
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&self.entry_pc.to_le_bytes());
        out.extend_from_slice(&self.gpr_live_in.to_le_bytes());
        out.extend_from_slice(&self.gpr_dirty.to_le_bytes());
        out.extend_from_slice(&self.prologue_end.to_le_bytes());
        out.extend_from_slice(&self.epilogue_start.to_le_bytes());
        out.extend_from_slice(&self.l_x.to_le_bytes());
        out.extend_from_slice(&self.l_cpu.to_le_bytes());
        out.extend_from_slice(&self.l_irq.to_le_bytes());
        out.extend_from_slice(&self.l_jl.to_le_bytes());
        out.extend_from_slice(&self.l_npc.to_le_bytes());
        out.extend_from_slice(&self.l_code.to_le_bytes());
        out.extend_from_slice(&self.l_nzcv.to_le_bytes());
        out.extend_from_slice(&self.l_tpidr.to_le_bytes());
        out.extend_from_slice(&n_exit_sites.to_le_bytes());
        out.extend_from_slice(&n_vreg_locals.to_le_bytes());
        for &loc in &self.gpr_locals {
            out.extend_from_slice(&loc.to_le_bytes());
        }
        if let Some(ref vregs) = self.vreg_locals {
            for &loc in vregs {
                out.extend_from_slice(&loc.to_le_bytes());
            }
        }
        for site in &self.exit_sites {
            out.extend_from_slice(&site.target_pc.to_le_bytes());
            out.extend_from_slice(&site.site_off.to_le_bytes());
            out.extend_from_slice(&site.site_len.to_le_bytes());
            out.push(site.site_kind);
            out.push(site.site_flags);
        }
        Ok(out)
    }

    #[allow(dead_code)]
    pub(crate) fn encode_custom_section(&self) -> Result<CustomSection<'static>> {
        let payload = self.encode_payload()?;
        Ok(CustomSection {
            name: Cow::Borrowed(KWEMU_ABI_SECTION_NAME),
            data: Cow::Owned(payload),
        })
    }
}

/// Lightweight scan extracting the `"kwemu.abi"` custom section (if present) from raw Wasm bytes.
#[allow(dead_code)]
pub(crate) fn parse_abi_meta_from_wasm(wasm_bytes: &[u8]) -> Result<Option<KwemuAbiMeta>> {
    for payload in Parser::new(0).parse_all(wasm_bytes) {
        let payload = payload.context("wasmparser scan error")?;
        if let Payload::CustomSection(reader) = payload
            && reader.name() == KWEMU_ABI_SECTION_NAME
        {
            return KwemuAbiMeta::parse_payload(reader.data()).map(Some);
        }
    }
    Ok(None)
}

/// Append a valid `"kwemu.abi"` Wasm custom section to the end of `wasm_bytes`.
#[allow(dead_code)]
pub(crate) fn append_abi_meta_section(wasm_bytes: &[u8], meta: &KwemuAbiMeta) -> Result<Vec<u8>> {
    let sec = meta.encode_custom_section()?;
    let mut out = Vec::with_capacity(wasm_bytes.len() + sec.data.len() + 16);
    out.extend_from_slice(wasm_bytes);
    sec.append_to(&mut out);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kwemu_fn_custom_section_wire_roundtrip() {
        let meta = FnFragmentMeta {
            version: KWEMU_FN_VERSION,
            flags: FN_FLAG_FRAGMENT | FN_FLAG_RO_SEALED,
            fn_entry_pc: 0x40_1000,
            entry_pc: 0x40_1040,
            insn_count: 42,
            member_pcs: vec![0x40_1040, 0x40_1080],
            internal_exit_pcs: vec![0x40_10c0],
            explicit_section: true,
        };
        let wasm = append_fn_meta_section(b"\0asm\x01\0\0\0", &meta).unwrap();
        let parsed = parse_fn_meta_from_wasm(&wasm).unwrap().unwrap();
        assert_eq!(parsed, meta);
        assert!(parsed.is_fragment());
        assert!(parsed.is_ro_sealed());
        assert!(parse_fn_meta_from_wasm(b"\0asm\x01\0\0\0").unwrap().is_none());
    }

    #[test]
    fn kwemu_abi_custom_section_wire_roundtrip_and_canonical_hash_skip() {
        let mut gpr_locals = [KWEMU_ABI_LOCAL_UNUSED; 32];
        gpr_locals[0] = 6;
        gpr_locals[1] = 7;
        gpr_locals[31] = 8;
        let meta = KwemuAbiMeta {
            version: KWEMU_ABI_VERSION,
            flags: ABI_FLAG_MEM32 | ABI_FLAG_RO_SEALED | ABI_FLAG_INLINEABLE_CALLEE,
            entry_pc: 0x40_2000,
            gpr_live_in: (1 << 0) | (1 << 1) | (1 << 31),
            gpr_dirty: 1 << 0,
            prologue_end: 24,
            epilogue_start: 96,
            l_x: 0,
            l_cpu: 1,
            l_irq: 2,
            l_jl: 3,
            l_npc: 4,
            l_code: 5,
            l_nzcv: KWEMU_ABI_LOCAL_UNUSED,
            l_tpidr: KWEMU_ABI_LOCAL_UNUSED,
            gpr_locals,
            vreg_locals: None,
            exit_sites: vec![KwemuAbiExitSite {
                target_pc: 0x40_3000,
                site_off: 48,
                site_len: 12,
                site_kind: ABI_EXIT_KIND_DIRECT_BL_CALL,
                site_flags: ABI_EXIT_FLAG_RO_TARGET,
            }],
        };
        let base = b"\0asm\x01\0\0\0";
        let wasm = append_abi_meta_section(base, &meta).unwrap();
        let parsed = parse_abi_meta_from_wasm(&wasm).unwrap().unwrap();
        assert_eq!(parsed, meta);
        assert!(parsed.is_inlineable_callee());
        // `"kwemu.abi"` starts with `"kwemu."`, so canonical hash skips it identically to base!
        assert_eq!(canonical_jit_wasm_hash(&wasm), canonical_jit_wasm_hash(base));
    }
}
