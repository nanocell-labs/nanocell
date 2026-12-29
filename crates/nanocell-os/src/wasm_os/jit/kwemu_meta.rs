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
}
