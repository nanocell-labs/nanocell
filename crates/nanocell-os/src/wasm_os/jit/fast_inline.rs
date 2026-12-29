//! Minimal, `kwemu.abi`-driven cross-module fast inliner and GPR local merger.
//!
//! Replaces the old 8.5k-line generic Super-Module Wasm linker with a compact (~500 LOC)
//! single-purpose fast path:
//! - Reads `"kwemu.abi"` v1 metadata emitted by `kwemu` under `CAP_RELOCATABLE`.
//! - Merges `caller` and `callee` guest GPR locals (`x0..x30, sp`) into ONE shared local set
//!   so cross-module calls keep guest registers in Wasm locals / host CPU registers instead of
//!   spilling and reloading `mem0[x]` on every hop.
//! - Strips `callee`'s register-load prologue and register-store epilogue directly via exact
//!   `[prologue_end..epilogue_start]` byte offsets and splices `callee`'s remapped core into
//!   `caller`'s matching constant-PC `exit_site`.
//! - Emits only the union delta loads (prologue) and union delta stores (epilogue) so both
//!   taken and untaken paths remain 100% semantically exact, then validates the resulting Wasm
//!   with `wasmparser::Validator` before handing it to Cranelift.

use std::collections::HashMap;

use wasm_encoder::reencode::Reencode;
use wasm_encoder::{
    BlockType, CodeSection, ExportKind, ExportSection, Function, FunctionSection, Instruction,
    MemArg, MemArgTarget, Module as EncModule, RawSection, TypeSection, ValType,
};
use wasmparser::{
    CompositeInnerType, ExternalKind, FuncType, Operator, Parser, Payload, ValType as ParseValType,
    Validator,
};
use wasmtime::{Result, bail, format_err};

use super::kwemu_meta::{
    ABI_EXIT_KIND_CHAIN_BRANCH, ABI_EXIT_KIND_DIRECT_BL_CALL, ABI_EXIT_KIND_TAIL_CALL,
    ABI_FLAG_INLINEABLE_CALLEE, KWEMU_ABI_LOCAL_UNUSED, KWEMU_ABI_VERSION, KwemuAbiExitSite,
    KwemuAbiMeta, append_abi_meta_section, parse_abi_meta_from_wasm,
};

/// Maximum combined input Wasm bytes accepted for fast cross-module inlining (48 KiB).
pub(crate) const MAX_FAST_INLINE_COMBINED_BYTES: usize = 48 * 1024;
/// Maximum total locals in a merged function so Cranelift backtracking regalloc stays fast.
pub(crate) const MAX_FAST_INLINE_MERGED_LOCALS: usize = 192;
/// `kwemu` `CODE_DONE` exit code (normal completion without syscall/fault/retry).
const KWEMU_CODE_DONE: i64 = 64;

/// Statistics and merged Wasm output returned by [`fast_inline_merge`].
#[allow(dead_code)]
#[derive(Debug, Clone)]
pub(crate) struct FastInlineOutput {
    pub merged_wasm: Vec<u8>,
    pub merged_abi: KwemuAbiMeta,
    pub sites_inlined: usize,
    pub shared_gprs: u32,
    pub added_gprs: u32,
    pub added_scratch_locals: usize,
}

struct ParsedSingleFunc<'a> {
    abi: KwemuAbiMeta,
    types: Vec<FuncType>,
    import_section_raw: Option<&'a [u8]>,
    imported_funcs: u32,
    func_type_idx: u32,
    export_name: String,
    declared_locals: Vec<ValType>,
    /// All local types `[params..., declared_locals...]`.
    all_locals: Vec<ValType>,
    /// Raw instruction bytes of func 0 starting immediately after local declarations and ending
    /// BEFORE the final function-closing `0x0b` (`end`) byte.
    insns: &'a [u8],
}

fn convert_valtype(ty: ParseValType) -> Result<ValType> {
    match ty {
        ParseValType::I32 => Ok(ValType::I32),
        ParseValType::I64 => Ok(ValType::I64),
        ParseValType::F32 => Ok(ValType::F32),
        ParseValType::F64 => Ok(ValType::F64),
        ParseValType::V128 => Ok(ValType::V128),
        _ => bail!("fast_inline: unsupported local/param ValType {ty:?}"),
    }
}

fn parse_single_func_module(wasm_bytes: &[u8]) -> Result<ParsedSingleFunc<'_>> {
    let abi = parse_abi_meta_from_wasm(wasm_bytes)?
        .ok_or_else(|| format_err!("fast_inline: module missing kwemu.abi custom section"))?;

    let mut types: Vec<FuncType> = Vec::new();
    let mut import_section_raw: Option<&[u8]> = None;
    let mut imported_funcs = 0u32;
    let mut func_type_idx: Option<u32> = None;
    let mut defined_funcs = 0u32;
    let mut export_name: Option<String> = None;
    let mut declared_locals: Vec<ValType> = Vec::new();
    let mut insns: Option<&[u8]> = None;

    for payload in Parser::new(0).parse_all(wasm_bytes) {
        let payload = payload.map_err(|e| format_err!("fast_inline parse error: {e}"))?;
        match payload {
            Payload::TypeSection(reader) => {
                for rec_group in reader {
                    let rec_group =
                        rec_group.map_err(|e| format_err!("fast_inline type error: {e}"))?;
                    for sub_ty in rec_group.into_types() {
                        match sub_ty.composite_type.inner {
                            CompositeInnerType::Func(ft) => types.push(ft),
                            _ => bail!("fast_inline: non-func type not supported"),
                        }
                    }
                }
            }
            Payload::ImportSection(reader) => {
                let range = reader.range();
                import_section_raw = Some(&wasm_bytes[range.start as usize..range.end as usize]);
                for imp in reader.into_imports() {
                    let imp = imp.map_err(|e| format_err!("fast_inline import error: {e}"))?;
                    if matches!(imp.ty, wasmparser::TypeRef::Func(_)) {
                        imported_funcs += 1;
                    }
                }
            }
            Payload::FunctionSection(reader) => {
                for ty_idx in reader {
                    let ty_idx =
                        ty_idx.map_err(|e| format_err!("fast_inline func section error: {e}"))?;
                    defined_funcs += 1;
                    if defined_funcs > 1 {
                        bail!("fast_inline: only single-function modules are supported");
                    }
                    func_type_idx = Some(ty_idx);
                }
            }
            Payload::ExportSection(reader) => {
                for exp in reader {
                    let exp = exp.map_err(|e| format_err!("fast_inline export error: {e}"))?;
                    if exp.kind == ExternalKind::Func && exp.index == imported_funcs {
                        export_name = Some(exp.name.to_string());
                    }
                }
            }
            Payload::MemorySection(_)
            | Payload::TableSection(_)
            | Payload::GlobalSection(_)
            | Payload::ElementSection(_)
            | Payload::DataCountSection { .. }
            | Payload::DataSection(_)
            | Payload::StartSection { .. }
            | Payload::TagSection(_) => {
                bail!("fast_inline: unexpected defined section in relocatable single-func module");
            }
            Payload::CodeSectionEntry(body) => {
                let mut locals_reader = body
                    .get_locals_reader()
                    .map_err(|e| format_err!("fast_inline locals error: {e}"))?;
                for _ in 0..locals_reader.get_count() {
                    let (count, ty) = locals_reader
                        .read()
                        .map_err(|e| format_err!("fast_inline local read error: {e}"))?;
                    let enc_ty = convert_valtype(ty)?;
                    declared_locals.reserve(count as usize);
                    for _ in 0..count {
                        declared_locals.push(enc_ty);
                    }
                }
                let ops_reader = body
                    .get_operators_reader()
                    .map_err(|e| format_err!("fast_inline ops reader error: {e}"))?;
                let ops_start = ops_reader.original_position() as usize;
                let body_end = body.range().end as usize;
                if body_end <= ops_start || wasm_bytes.get(body_end - 1) != Some(&0x0b) {
                    bail!("fast_inline: function body missing trailing end opcode");
                }
                insns = Some(&wasm_bytes[ops_start..body_end - 1]);
            }
            _ => {}
        }
    }

    let func_type_idx = func_type_idx.ok_or_else(|| format_err!("fast_inline: missing func 0"))?;
    let ft = types
        .get(func_type_idx as usize)
        .ok_or_else(|| format_err!("fast_inline: func type index out of range"))?;
    let mut params = Vec::with_capacity(ft.params().len());
    for &p in ft.params() {
        params.push(convert_valtype(p)?);
    }
    let mut all_locals = Vec::with_capacity(params.len() + declared_locals.len());
    all_locals.extend_from_slice(&params);
    all_locals.extend_from_slice(&declared_locals);

    let insns = insns.ok_or_else(|| format_err!("fast_inline: missing code body"))?;
    let export_name = export_name.unwrap_or_else(|| "f".to_string());

    Ok(ParsedSingleFunc {
        abi,
        types,
        import_section_raw,
        imported_funcs,
        func_type_idx,
        export_name,
        declared_locals,
        all_locals,
        insns,
    })
}

/// Emit `mem0` base pointer (`l_x`) onto the Wasm operand stack as `i32` (mem32) or `i64` (mem64).
fn emit_load_x_ptr(
    func: &mut Function,
    l_x: u32,
    l_x_ty: ValType,
    is_mem32: bool,
) -> Result<()> {
    func.instruction(&Instruction::LocalGet(l_x));
    match (is_mem32, l_x_ty) {
        (true, ValType::I64) => {
            func.instruction(&Instruction::I32WrapI64);
        }
        (true, ValType::I32) | (false, ValType::I64) => {}
        _ => bail!("fast_inline: incompatible l_x type {l_x_ty:?} for mem32={is_mem32}"),
    }
    Ok(())
}

/// Append a raw caller instruction slice verbatim into `dst` (caller's local and type indices
/// are preserved identically in the merged module, so zero decode/re-encode is needed and
/// slices spanning `if`/`else`/`end` boundaries transfer cleanly).
#[inline]
fn emit_verbatim_slice(dst: &mut Function, slice: &[u8]) {
    dst.raw(slice.iter().copied());
}

struct TypeRemapper<'a> {
    type_map: &'a [u32],
}

impl Reencode for TypeRemapper<'_> {
    type Error = std::convert::Infallible;

    fn type_index(&mut self, ty: u32) -> std::result::Result<u32, wasm_encoder::reencode::Error<Self::Error>> {
        Ok(self.type_map.get(ty as usize).copied().unwrap_or(ty))
    }
}

/// Re-encode `callee`'s core slice `[prologue_end..epilogue_start]` with all local indices
/// remapped into the unified local table and strict control-flow balance verification.
///
/// The caller wraps this call in `block (void) { ... } end`:
/// - Any internal branch (`relative_depth < nesting`) targets callee's inner structure.
/// - Any exit branch (`relative_depth == nesting`) targets the enclosing `block (void)` cleanly.
/// - Any branch escaping past callee's exit block or direct `return` is rejected cleanly.
fn emit_remapped_callee_core(
    dst: &mut Function,
    callee_core: &[u8],
    local_map: &[u32],
    type_map: &[u32],
    imported_funcs: u32,
) -> Result<()> {
    let mut reader =
        wasmparser::OperatorsReader::new(wasmparser::BinaryReader::new(callee_core, 0));
    let mut reenc = TypeRemapper { type_map };
    let mut nesting: u32 = 0;

    while !reader.eof() {
        let op = reader
            .read()
            .map_err(|e| format_err!("fast_inline decode callee op error: {e}"))?;
        match op {
            Operator::LocalGet { local_index } => {
                let mapped = *local_map
                    .get(local_index as usize)
                    .ok_or_else(|| format_err!("fast_inline: callee local {local_index} OOB"))?;
                dst.instruction(&Instruction::LocalGet(mapped));
            }
            Operator::LocalSet { local_index } => {
                let mapped = *local_map
                    .get(local_index as usize)
                    .ok_or_else(|| format_err!("fast_inline: callee local {local_index} OOB"))?;
                dst.instruction(&Instruction::LocalSet(mapped));
            }
            Operator::LocalTee { local_index } => {
                let mapped = *local_map
                    .get(local_index as usize)
                    .ok_or_else(|| format_err!("fast_inline: callee local {local_index} OOB"))?;
                dst.instruction(&Instruction::LocalTee(mapped));
            }
            Operator::Return | Operator::ReturnCall { .. } | Operator::ReturnCallIndirect { .. } => {
                bail!("fast_inline: callee core contains direct return/return_call");
            }
            Operator::Call { function_index } if function_index >= imported_funcs => {
                bail!("fast_inline: callee core calls non-imported function {function_index}");
            }
            Operator::Block { .. } | Operator::Loop { .. } | Operator::If { .. } => {
                nesting += 1;
                let insn = reenc
                    .instruction(op)
                    .map_err(|e| format_err!("fast_inline reencode error: {e}"))?;
                dst.instruction(&insn);
            }
            Operator::End => {
                if nesting == 0 {
                    bail!("fast_inline: unbalanced `end` inside callee core slice");
                }
                nesting -= 1;
                dst.instruction(&Instruction::End);
            }
            Operator::Br { relative_depth } | Operator::BrIf { relative_depth } => {
                if relative_depth > nesting {
                    bail!(
                        "fast_inline: callee branch depth {relative_depth} escapes enclosing block (nesting={nesting})"
                    );
                }
                let insn = reenc
                    .instruction(op)
                    .map_err(|e| format_err!("fast_inline reencode error: {e}"))?;
                dst.instruction(&insn);
            }
            Operator::BrTable { ref targets } => {
                if targets.default() > nesting {
                    bail!("fast_inline: callee br_table default escapes enclosing block");
                }
                for t in targets.targets() {
                    let depth = t.map_err(|e| format_err!("fast_inline br_table error: {e}"))?;
                    if depth > nesting {
                        bail!("fast_inline: callee br_table target escapes enclosing block");
                    }
                }
                let insn = reenc
                    .instruction(op)
                    .map_err(|e| format_err!("fast_inline reencode error: {e}"))?;
                dst.instruction(&insn);
            }
            other => {
                let insn = reenc
                    .instruction(other)
                    .map_err(|e| format_err!("fast_inline reencode error: {e}"))?;
                dst.instruction(&insn);
            }
        }
    }

    if nesting != 0 {
        bail!("fast_inline: callee core slice left {nesting} unclosed control blocks");
    }
    Ok(())
}

/// Recognized `mem32` pointer-wrap locals (`local.get p; i32.wrap_i64; local.set L`) and all
/// locals written inside a function's prologue `[0..prologue_end]`.
#[derive(Default)]
struct PrologueScan {
    x32: Option<u32>,
    cpu32: Option<u32>,
    irq32: Option<u32>,
    written_locals: Vec<u32>,
}

fn scan_prologue(prologue: &[u8], l_x: u16, l_cpu: u16, l_irq: u16) -> Result<PrologueScan> {
    let mut reader = wasmparser::OperatorsReader::new(wasmparser::BinaryReader::new(prologue, 0));
    let mut ops: Vec<Operator<'_>> = Vec::new();
    while !reader.eof() {
        ops.push(
            reader
                .read()
                .map_err(|e| format_err!("fast_inline prologue scan error: {e}"))?,
        );
    }
    let mut scan = PrologueScan::default();
    for (i, op) in ops.iter().enumerate() {
        match *op {
            Operator::LocalSet { local_index } | Operator::LocalTee { local_index } => {
                if !scan.written_locals.contains(&local_index) {
                    scan.written_locals.push(local_index);
                }
                if i >= 2
                    && matches!(ops[i - 1], Operator::I32WrapI64)
                    && let Operator::LocalGet {
                        local_index: src_local,
                    } = ops[i - 2]
                {
                    if l_x != KWEMU_ABI_LOCAL_UNUSED && src_local == u32::from(l_x) {
                        scan.x32 = Some(local_index);
                    } else if l_cpu != KWEMU_ABI_LOCAL_UNUSED && src_local == u32::from(l_cpu) {
                        scan.cpu32 = Some(local_index);
                    } else if l_irq != KWEMU_ABI_LOCAL_UNUSED && src_local == u32::from(l_irq) {
                        scan.irq32 = Some(local_index);
                    }
                }
            }
            _ => {}
        }
    }
    Ok(scan)
}

/// Collect every local index read via `local.get` inside `slice`.
fn collect_read_locals(slice: &[u8]) -> Result<Vec<u32>> {
    let mut reader = wasmparser::OperatorsReader::new(wasmparser::BinaryReader::new(slice, 0));
    let mut reads = Vec::new();
    while !reader.eof() {
        let op = reader
            .read()
            .map_err(|e| format_err!("fast_inline local read scan error: {e}"))?;
        if let Operator::LocalGet { local_index } = op
            && !reads.contains(&local_index)
        {
            reads.push(local_index);
        }
    }
    Ok(reads)
}

/// True iff `insns[start..end]` is a single balanced `block (void) ... end` whose opening `block`
/// is only closed by the final `end` byte at `end - 1` (kwemu's `block $exit ... end` layout).
fn slice_is_single_void_block(insns: &[u8], start: usize, end: usize) -> Result<bool> {
    if end.saturating_sub(start) < 3 {
        return Ok(false);
    }
    if insns.get(start..start + 2) != Some(&[0x02, 0x40]) || insns.get(end - 1) != Some(&0x0b) {
        return Ok(false);
    }
    let slice = &insns[start..end];
    let mut reader = wasmparser::OperatorsReader::new(wasmparser::BinaryReader::new(slice, 0));
    let mut depth = 0u32;
    let mut saw_first = false;
    while !reader.eof() {
        let op = reader
            .read()
            .map_err(|e| format_err!("fast_inline block scan error: {e}"))?;
        let at_end = reader.eof();
        match op {
            Operator::Block { .. } | Operator::Loop { .. } | Operator::If { .. } => {
                depth += 1;
                saw_first = true;
            }
            Operator::End => {
                depth = depth
                    .checked_sub(1)
                    .ok_or_else(|| format_err!("fast_inline: block scan underflow"))?;
                if depth == 0 && !at_end {
                    return Ok(false);
                }
            }
            _ => {
                if !saw_first {
                    return Ok(false);
                }
            }
        }
    }
    Ok(saw_first && depth == 0)
}

/// Compute the Wasm structured-control nesting depth at a given byte offset `target_off` inside
/// `caller_insns` (starting from 0 at byte 0 of func 0's body instructions).
fn nesting_depth_at(insns: &[u8], target_off: usize) -> Result<u32> {
    let mut reader = wasmparser::OperatorsReader::new(wasmparser::BinaryReader::new(insns, 0));
    let mut depth = 0u32;
    while !reader.eof() {
        let pos = reader.original_position() as usize;
        if pos == target_off {
            return Ok(depth);
        }
        if pos > target_off {
            bail!("fast_inline: exit site offset {target_off} is not on an instruction boundary");
        }
        let op = reader
            .read()
            .map_err(|e| format_err!("fast_inline nesting scan error: {e}"))?;
        match op {
            Operator::Block { .. } | Operator::Loop { .. } | Operator::If { .. } => depth += 1,
            Operator::End => {
                depth = depth
                    .checked_sub(1)
                    .ok_or_else(|| format_err!("fast_inline: nesting underflow"))?;
            }
            _ => {}
        }
    }
    if target_off == insns.len() {
        Ok(depth)
    } else {
        bail!("fast_inline: offset {target_off} out of bounds ({})", insns.len())
    }
}

/// Merge `callee_wasm` into `caller_wasm` at every matching `exit_site` targeting
/// `callee.entry_pc`, unifying guest GPR locals (`x0..x30, sp`) and stripping `callee`'s
/// `mem0[x]` register prologue and epilogue.
///
/// The output Wasm module is strictly validated via `wasmparser::Validator::validate_all`.
pub(crate) fn fast_inline_merge(
    caller_wasm: &[u8],
    callee_wasm: &[u8],
    target_pc: u64,
) -> Result<FastInlineOutput> {
    if caller_wasm.len().saturating_add(callee_wasm.len()) > MAX_FAST_INLINE_COMBINED_BYTES {
        bail!(
            "fast_inline: combined size {} exceeds cap {MAX_FAST_INLINE_COMBINED_BYTES}",
            caller_wasm.len().saturating_add(callee_wasm.len())
        );
    }

    let caller = parse_single_func_module(caller_wasm)?;
    let callee = parse_single_func_module(callee_wasm)?;

    if !caller.abi.is_ro_sealed() || caller.abi.is_v2() {
        bail!("fast_inline: caller must be single-function RO-sealed");
    }
    if !callee.abi.is_inlineable_callee() {
        bail!("fast_inline: callee is not marked inlineable_callee");
    }
    if callee.abi.entry_pc != target_pc {
        bail!(
            "fast_inline: callee entry_pc {:#x} != target_pc {:#x}",
            callee.abi.entry_pc,
            target_pc
        );
    }
    if caller.abi.compat_flags() != callee.abi.compat_flags() {
        bail!(
            "fast_inline: ABI flags mismatch (caller={:#x}, callee={:#x})",
            caller.abi.compat_flags(),
            callee.abi.compat_flags()
        );
    }
    if caller.import_section_raw != callee.import_section_raw {
        bail!("fast_inline: caller and callee import sections differ");
    }
    if caller.abi.l_x == KWEMU_ABI_LOCAL_UNUSED {
        bail!("fast_inline: caller missing l_x local");
    }
    if callee.abi.vreg_locals.is_some() {
        bail!("fast_inline: callee with SIMD vreg_locals is not supported yet");
    }

    let c_pro_end = caller.abi.prologue_end as usize;
    let c_epi_start = caller.abi.epilogue_start as usize;
    let k_pro_end = callee.abi.prologue_end as usize;
    let k_epi_start = callee.abi.epilogue_start as usize;
    if c_pro_end == 0 || c_pro_end >= c_epi_start || c_epi_start > caller.insns.len() {
        bail!(
            "fast_inline: invalid caller slice bounds ({c_pro_end}..{c_epi_start} / {})",
            caller.insns.len()
        );
    }
    if k_pro_end == 0 || k_pro_end >= k_epi_start || k_epi_start > callee.insns.len() {
        bail!(
            "fast_inline: invalid callee slice bounds ({k_pro_end}..{k_epi_start} / {})",
            callee.insns.len()
        );
    }

    // Collect non-overlapping caller exit sites targeting `target_pc` inside caller's core region.
    let mut matching_sites: Vec<KwemuAbiExitSite> = caller
        .abi
        .exit_sites
        .iter()
        .copied()
        .filter(|s| s.target_pc == target_pc)
        .collect();
    if matching_sites.is_empty() {
        bail!("fast_inline: caller has no exit_site targeting {target_pc:#x}");
    }
    matching_sites.sort_by_key(|s| s.site_off);
    for (i, s) in matching_sites.iter().enumerate() {
        let start = s.site_off as usize;
        let end = start.saturating_add(s.site_len as usize);
        if start < c_pro_end || end > c_epi_start || s.site_len == 0 {
            bail!("fast_inline: exit site {start}..{end} outside caller core {c_pro_end}..{c_epi_start}");
        }
        if i > 0 {
            let prev = matching_sites[i - 1];
            let prev_end = (prev.site_off as usize).saturating_add(prev.site_len as usize);
            if start < prev_end {
                bail!("fast_inline: overlapping exit sites");
            }
        }
    }

    // Merge TypeSections (preserving caller's exact type indices 0..caller.types.len()).
    let mut merged_types = caller.types.clone();
    let mut type_map = Vec::with_capacity(callee.types.len());
    for ft in &callee.types {
        if let Some(pos) = merged_types.iter().position(|existing| existing == ft) {
            type_map.push(pos as u32);
        } else {
            let idx = merged_types.len() as u32;
            merged_types.push(ft.clone());
            type_map.push(idx);
        }
    }

    // Build unified local layout:
    //   0..caller.all_locals.len()         -> caller's original params & declared locals (unchanged!)
    //   caller.all_locals.len()..          -> newly added GPRs + extra ctrl + callee scratch locals
    let mut merged_declared_locals = caller.declared_locals.clone();
    let mut next_local_idx = caller.all_locals.len() as u32;
    let mut alloc_local = |ty: ValType, declared: &mut Vec<ValType>| -> Result<u32> {
        let idx = next_local_idx;
        if idx as usize >= MAX_FAST_INLINE_MERGED_LOCALS {
            bail!("fast_inline: merged local count exceeds {MAX_FAST_INLINE_MERGED_LOCALS}");
        }
        declared.push(ty);
        next_local_idx += 1;
        Ok(idx)
    };

    let mut callee_local_map: Vec<Option<u32>> = vec![None; callee.all_locals.len()];
    let mut merged_gpr_locals = caller.abi.gpr_locals;
    let mut shared_gprs = 0u32;
    let mut added_gprs = 0u32;

    // 1. Share control locals whenever both modules declare them with identical ValType.
    let ctrl_pairs = [
        (caller.abi.l_x, callee.abi.l_x),
        (caller.abi.l_cpu, callee.abi.l_cpu),
        (caller.abi.l_irq, callee.abi.l_irq),
        (caller.abi.l_jl, callee.abi.l_jl),
        (caller.abi.l_npc, callee.abi.l_npc),
        (caller.abi.l_code, callee.abi.l_code),
        (caller.abi.l_nzcv, callee.abi.l_nzcv),
        (caller.abi.l_tpidr, callee.abi.l_tpidr),
    ];
    for (c_loc, k_loc) in ctrl_pairs {
        if k_loc == KWEMU_ABI_LOCAL_UNUSED {
            continue;
        }
        let k_idx = k_loc as usize;
        let k_ty = *callee
            .all_locals
            .get(k_idx)
            .ok_or_else(|| format_err!("fast_inline: callee ctrl local {k_loc} OOB"))?;
        if c_loc != KWEMU_ABI_LOCAL_UNUSED {
            let c_idx = c_loc as usize;
            let c_ty = *caller
                .all_locals
                .get(c_idx)
                .ok_or_else(|| format_err!("fast_inline: caller ctrl local {c_loc} OOB"))?;
            if c_ty == k_ty {
                callee_local_map[k_idx] = Some(u32::from(c_loc));
                continue;
            }
        }
        let fresh = alloc_local(k_ty, &mut merged_declared_locals)?;
        callee_local_map[k_idx] = Some(fresh);
    }

    // 2. Unify guest GPR locals `x0..x30, sp`: shared GPRs map directly to caller's physical local!
    for r in 0..32usize {
        let k_loc = callee.abi.gpr_locals[r];
        if k_loc == KWEMU_ABI_LOCAL_UNUSED {
            continue;
        }
        let k_idx = k_loc as usize;
        let k_ty = *callee
            .all_locals
            .get(k_idx)
            .ok_or_else(|| format_err!("fast_inline: callee gpr[{r}] local {k_loc} OOB"))?;
        if k_ty != ValType::I64 {
            bail!("fast_inline: callee gpr[{r}] local {k_loc} has non-i64 type {k_ty:?}");
        }
        let c_loc = caller.abi.gpr_locals[r];
        if c_loc != KWEMU_ABI_LOCAL_UNUSED {
            let c_ty = *caller
                .all_locals
                .get(c_loc as usize)
                .ok_or_else(|| format_err!("fast_inline: caller gpr[{r}] local {c_loc} OOB"))?;
            if c_ty != ValType::I64 {
                bail!("fast_inline: caller gpr[{r}] local {c_loc} has non-i64 type {c_ty:?}");
            }
            callee_local_map[k_idx] = Some(u32::from(c_loc));
            shared_gprs += 1;
        } else {
            let fresh = alloc_local(ValType::I64, &mut merged_declared_locals)?;
            callee_local_map[k_idx] = Some(fresh);
            merged_gpr_locals[r] = fresh as u16;
            added_gprs += 1;
        }
    }

    // 2b. Share or re-initialize `mem32` pointer-wrap locals (`l_x32`, `l_cpu32`, `l_irq32`)
    //     defined by `kwemu`'s `initPtrs` in the stripped prologue, and reject any callee core
    //     that reads an unknown prologue-initialized local (e.g. `l_perm32` or hoisted state).
    let caller_pro_scan = scan_prologue(
        &caller.insns[..c_pro_end],
        caller.abi.l_x,
        caller.abi.l_cpu,
        caller.abi.l_irq,
    )?;
    let callee_pro_scan = scan_prologue(
        &callee.insns[..k_pro_end],
        callee.abi.l_x,
        callee.abi.l_cpu,
        callee.abi.l_irq,
    )?;
    let mut extra_ptr_inits: Vec<(u32, u32)> = Vec::new(); // (src_i64_param_local, dst_i32_local)
    for (k_ptr, c_ptr, c_src_param) in [
        (callee_pro_scan.x32, caller_pro_scan.x32, caller.abi.l_x),
        (callee_pro_scan.cpu32, caller_pro_scan.cpu32, caller.abi.l_cpu),
        (callee_pro_scan.irq32, caller_pro_scan.irq32, caller.abi.l_irq),
    ] {
        let Some(k_l) = k_ptr else { continue };
        let k_idx = k_l as usize;
        if callee_local_map.get(k_idx).copied().flatten().is_some() {
            continue;
        }
        if callee.all_locals.get(k_idx) != Some(&ValType::I32) {
            bail!("fast_inline: callee ptr32 local {k_l} is not i32");
        }
        if let Some(c_l) = c_ptr
            && caller.all_locals.get(c_l as usize) == Some(&ValType::I32)
        {
            callee_local_map[k_idx] = Some(c_l);
        } else {
            if c_src_param == KWEMU_ABI_LOCAL_UNUSED
                || caller.all_locals.get(c_src_param as usize) != Some(&ValType::I64)
            {
                bail!("fast_inline: caller missing i64 base param for callee ptr32 local {k_l}");
            }
            let fresh = alloc_local(ValType::I32, &mut merged_declared_locals)?;
            callee_local_map[k_idx] = Some(fresh);
            extra_ptr_inits.push((u32::from(c_src_param), fresh));
        }
    }

    let callee_core = &callee.insns[k_pro_end..k_epi_start];
    let callee_core_reads = collect_read_locals(callee_core)?;
    for &k_l in &callee_pro_scan.written_locals {
        let k_idx = k_l as usize;
        if callee_local_map.get(k_idx).copied().flatten().is_none()
            && callee_core_reads.contains(&k_l)
        {
            bail!(
                "fast_inline: callee core reads unmapped prologue-initialized local {k_l}"
            );
        }
    }

    // 3. Allocate fresh non-colliding locals for any remaining callee scratch / temp locals.
    let mut added_scratch_locals = 0usize;
    for (k_idx, slot) in callee_local_map.iter_mut().enumerate() {
        if slot.is_none() {
            let fresh = alloc_local(callee.all_locals[k_idx], &mut merged_declared_locals)?;
            *slot = Some(fresh);
            added_scratch_locals += 1;
        }
    }
    let callee_local_map: Vec<u32> = callee_local_map
        .into_iter()
        .map(|o| o.expect("all callee locals mapped"))
        .collect();

    // Compute exact union prologue delta loads and union epilogue delta stores:
    // - Any GPR dirtied by callee that caller did NOT dirty must be stored in the extra epilogue.
    // - Any GPR that is either (a) live-in to callee and not already loaded/written by caller, OR
    //   (b) in extra_epi_stores and not already loaded by caller, must be loaded in the extra
    //   prologue so untaken paths write back the original register value untouched.
    let extra_epi_stores = callee.abi.gpr_dirty & !caller.abi.gpr_dirty;
    let extra_pro_loads = (callee.abi.gpr_live_in & !(caller.abi.gpr_live_in | caller.abi.gpr_dirty))
        | (extra_epi_stores & !caller.abi.gpr_live_in);

    // Verify all required delta GPRs have valid mapped locals.
    let need_delta = extra_pro_loads | extra_epi_stores;
    for (r, &loc) in merged_gpr_locals.iter().enumerate() {
        if (need_delta & (1u32 << r)) != 0 && loc == KWEMU_ABI_LOCAL_UNUSED {
            bail!("fast_inline: delta GPR x{r} missing mapped local");
        }
    }

    // Determine caller's outer exit-block nesting depth at each exit site so tail/early-exit
    // branches target caller's exact epilogue block!
    // In real `kwemu` modules, `prologue_end` points at `block $exit` (`02 40`) and
    // `epilogue_start` points right after its matching `end` (`0b`), so the exit block lives at
    // `caller_core_base_depth + 1`. Synthetic tests that open `block $exit` before `prologue_end`
    // have `caller_core_base_depth >= 1` directly.
    let caller_core_base_depth = nesting_depth_at(caller.insns, c_pro_end)?;
    let exit_block_depth = if slice_is_single_void_block(caller.insns, c_pro_end, c_epi_start)? {
        caller_core_base_depth + 1
    } else {
        caller_core_base_depth
    };
    let mut site_depths = Vec::with_capacity(matching_sites.len());
    for site in &matching_sites {
        let d = nesting_depth_at(caller.insns, site.site_off as usize)?;
        if d < exit_block_depth {
            bail!(
                "fast_inline: exit site at {} has depth {d} < exit block depth {exit_block_depth}",
                site.site_off
            );
        }
        site_depths.push(d);
    }

    // Build merged func 0 body using compact run-length-encoded local declarations.
    let mut compressed_locals: Vec<(u32, ValType)> = Vec::new();
    for &ty in &merged_declared_locals {
        if let Some((cnt, last_ty)) = compressed_locals.last_mut()
            && *last_ty == ty
        {
            *cnt += 1;
        } else {
            compressed_locals.push((1, ty));
        }
    }
    let mut func = Function::new(compressed_locals);
    let l_x = u32::from(caller.abi.l_x);
    let l_x_ty = caller.all_locals[l_x as usize];
    let is_mem32 = caller.abi.is_mem32();

    // (a) Caller's original prologue `[0..c_pro_end]`
    emit_verbatim_slice(&mut func, &caller.insns[..c_pro_end]);

    // (a2) Initialize any `mem32` pointer-wrap locals required by callee that caller lacked.
    for &(src_i64, dst_i32) in &extra_ptr_inits {
        func.instruction(&Instruction::LocalGet(src_i64));
        func.instruction(&Instruction::I32WrapI64);
        func.instruction(&Instruction::LocalSet(dst_i32));
    }

    // (b) Extra union prologue loads (only GPRs newly required by callee)
    for (r, &loc) in merged_gpr_locals.iter().enumerate() {
        if (extra_pro_loads & (1u32 << r)) != 0 {
            emit_load_x_ptr(&mut func, l_x, l_x_ty, is_mem32)?;
            func.instruction(&Instruction::I64Load(MemArg {
                offset: (r as u64) * 8,
                align: 3,
                target: MemArgTarget::Memory(0),
                ordering: None,
            }));
            func.instruction(&Instruction::LocalSet(u32::from(loc)));
        }
    }

    // (c) Caller's core `[c_pro_end..c_epi_start]`, splicing callee's remapped core at each
    //     matching `exit_site` with shared `l_x0..l_x30` locals (ZERO intermediate `mem0[x]` spill!)
    let mut cursor = c_pro_end;
    let mut sites_inlined = 0usize;
    for (site, &site_depth) in matching_sites.iter().zip(site_depths.iter()) {
        let s_start = site.site_off as usize;
        let s_end = s_start + site.site_len as usize;
        if s_start > cursor {
            emit_verbatim_slice(&mut func, &caller.insns[cursor..s_start]);
        }

        // Wrap remapped callee core in `block (void) { ... } end` so callee's exit branches
        // (`br nesting`) land cleanly right after callee without touching caller's blocks.
        func.instruction(&Instruction::Block(BlockType::Empty));
        emit_remapped_callee_core(
            &mut func,
            callee_core,
            &callee_local_map,
            &type_map,
            caller.imported_funcs,
        )?;
        func.instruction(&Instruction::End);

        // Handle post-callee control transfer according to `site_kind`:
        // - `DIRECT_BL_CALL`: if callee exited with `l_code != CODE_DONE` (e.g. syscall/fault),
        //   jump straight to caller's shared epilogue; otherwise fall through into caller's
        //   post-BL continuation with ALL GPRs still live in locals!
        // - `TAIL_CALL` / `CHAIN_BRANCH`: jump straight to caller's shared epilogue (if inside
        //   a structured exit block `caller_core_base_depth > 0`).
        match site.site_kind {
            ABI_EXIT_KIND_DIRECT_BL_CALL => {
                if caller.abi.l_code != KWEMU_ABI_LOCAL_UNUSED && exit_block_depth > 0 {
                    let exit_br_depth = site_depth - exit_block_depth;
                    func.instruction(&Instruction::LocalGet(u32::from(caller.abi.l_code)));
                    func.instruction(&Instruction::I64Const(KWEMU_CODE_DONE));
                    func.instruction(&Instruction::I64Ne);
                    func.instruction(&Instruction::BrIf(exit_br_depth));
                }
            }
            ABI_EXIT_KIND_TAIL_CALL | ABI_EXIT_KIND_CHAIN_BRANCH => {
                if exit_block_depth > 0 {
                    let exit_br_depth = site_depth - exit_block_depth;
                    func.instruction(&Instruction::Br(exit_br_depth));
                }
            }
            other => bail!("fast_inline: unsupported exit site kind {other}"),
        }

        cursor = s_end;
        sites_inlined += 1;
    }
    if cursor < c_epi_start {
        emit_verbatim_slice(&mut func, &caller.insns[cursor..c_epi_start]);
    }

    // (d) Extra union epilogue stores (only GPRs dirtied by callee that caller did not dirty)
    for (r, &loc) in merged_gpr_locals.iter().enumerate() {
        if (extra_epi_stores & (1u32 << r)) != 0 {
            emit_load_x_ptr(&mut func, l_x, l_x_ty, is_mem32)?;
            func.instruction(&Instruction::LocalGet(u32::from(loc)));
            func.instruction(&Instruction::I64Store(MemArg {
                offset: (r as u64) * 8,
                align: 3,
                target: MemArgTarget::Memory(0),
                ordering: None,
            }));
        }
    }

    // (e) Caller's original epilogue `[c_epi_start..]` + closing `end`
    emit_verbatim_slice(&mut func, &caller.insns[c_epi_start..]);
    func.instruction(&Instruction::End);

    // Assemble the complete merged Wasm module.
    let mut enc_mod = EncModule::new();

    let mut type_sec = TypeSection::new();
    for ft in &merged_types {
        let params: Vec<ValType> = ft
            .params()
            .iter()
            .map(|&p| convert_valtype(p))
            .collect::<Result<_>>()?;
        let results: Vec<ValType> = ft
            .results()
            .iter()
            .map(|&r| convert_valtype(r))
            .collect::<Result<_>>()?;
        type_sec.ty().function(params, results);
    }
    enc_mod.section(&type_sec);

    if let Some(raw_imports) = caller.import_section_raw {
        enc_mod.section(&RawSection {
            id: wasm_encoder::SectionId::Import as u8,
            data: raw_imports,
        });
    }

    let mut func_sec = FunctionSection::new();
    func_sec.function(caller.func_type_idx);
    enc_mod.section(&func_sec);

    let mut export_sec = ExportSection::new();
    export_sec.export(&caller.export_name, ExportKind::Func, caller.imported_funcs);
    enc_mod.section(&export_sec);

    let mut code_sec = CodeSection::new();
    code_sec.function(&func);
    enc_mod.section(&code_sec);

    let remaining_sites: Vec<KwemuAbiExitSite> = caller
        .abi
        .exit_sites
        .iter()
        .copied()
        .filter(|s| s.target_pc != target_pc)
        .collect();
    let merged_abi = KwemuAbiMeta {
        version: KWEMU_ABI_VERSION,
        flags: caller.abi.flags & !ABI_FLAG_INLINEABLE_CALLEE,
        entry_pc: caller.abi.entry_pc,
        gpr_live_in: caller.abi.gpr_live_in | extra_pro_loads,
        gpr_dirty: caller.abi.gpr_dirty | callee.abi.gpr_dirty,
        prologue_end: 0,
        epilogue_start: 0,
        l_x: caller.abi.l_x,
        l_cpu: caller.abi.l_cpu,
        l_irq: caller.abi.l_irq,
        l_jl: caller.abi.l_jl,
        l_npc: caller.abi.l_npc,
        l_code: caller.abi.l_code,
        l_nzcv: caller.abi.l_nzcv,
        l_tpidr: caller.abi.l_tpidr,
        gpr_locals: merged_gpr_locals,
        vreg_locals: caller.abi.vreg_locals,
        exit_sites: remaining_sites,
    };

    let raw_merged = enc_mod.finish();
    let merged_wasm = append_abi_meta_section(&raw_merged, &merged_abi)?;

    // Hard safety invariant: always validate merged Wasm before handing to Wasmtime/Cranelift.
    Validator::new()
        .validate_all(&merged_wasm)
        .map_err(|e| format_err!("fast_inline: merged Wasm failed validation: {e}"))?;

    Ok(FastInlineOutput {
        merged_wasm,
        merged_abi,
        sites_inlined,
        shared_gprs,
        added_gprs,
        added_scratch_locals,
    })
}

/// Bounded hot-edge registry for RO-sealed `"kwemu.abi"` modules (`<= 2 MiB` raw Wasm cap),
/// ensuring zero memory bloat on short-lived processes and strictly gating cross-module fast
/// inlining on hot cross-module edges.
#[allow(dead_code)]
pub(crate) struct FastInlineRegistry {
    max_raw_bytes: usize,
    total_raw_bytes: usize,
    ro_modules: HashMap<u64, ([u8; 32], Vec<u8>)>,
    edge_hits: HashMap<(u64, u64), u32>,
    inlined_edges: HashMap<(u64, u64), [u8; 32]>,
    min_edge_hits: u32,
}

#[allow(dead_code)]
impl FastInlineRegistry {
    pub(crate) const DEFAULT_MAX_RAW_BYTES: usize = 2 * 1024 * 1024;
    pub(crate) const DEFAULT_MIN_EDGE_HITS: u32 = 64;
    const MAX_TRACKED_EDGES: usize = 1024;

    pub(crate) fn new(max_raw_bytes: usize, min_edge_hits: u32) -> Self {
        Self {
            max_raw_bytes,
            total_raw_bytes: 0,
            ro_modules: HashMap::new(),
            edge_hits: HashMap::new(),
            inlined_edges: HashMap::new(),
            min_edge_hits: min_edge_hits.max(1),
        }
    }

    /// Record a relocatable RO-sealed Wasm block that carries `"kwemu.abi"` (either as a
    /// potential caller with `exit_sites` or as an `inlineable_callee`).
    pub(crate) fn register_ro_module(&mut self, wasm_hash: [u8; 32], wasm_bytes: &[u8]) -> bool {
        if wasm_bytes.len() > MAX_FAST_INLINE_COMBINED_BYTES / 2
            || self.total_raw_bytes.saturating_add(wasm_bytes.len()) > self.max_raw_bytes
        {
            return false;
        }
        let Ok(Some(abi)) = parse_abi_meta_from_wasm(wasm_bytes) else {
            return false;
        };
        if !abi.is_ro_sealed() || abi.is_v2() {
            return false;
        }
        if !abi.is_inlineable_callee() && abi.exit_sites.is_empty() {
            return false;
        }
        if let Some((prev_hash, prev_bytes)) = self.ro_modules.get(&abi.entry_pc) {
            if *prev_hash == wasm_hash {
                return true;
            }
            self.total_raw_bytes = self.total_raw_bytes.saturating_sub(prev_bytes.len());
        }
        self.total_raw_bytes = self.total_raw_bytes.saturating_add(wasm_bytes.len());
        self.ro_modules
            .insert(abi.entry_pc, (wasm_hash, wasm_bytes.to_vec()));
        true
    }

    /// Record a hot cross-module edge hit (`caller_pc -> callee_pc`). Once the edge reaches
    /// `min_edge_hits` and both RO modules are registered, performs [`fast_inline_merge`] once
    /// and returns the validated merged Wasm module.
    pub(crate) fn note_hot_edge(
        &mut self,
        caller_pc: u64,
        callee_pc: u64,
    ) -> Option<FastInlineOutput> {
        let edge = (caller_pc, callee_pc);
        if self.inlined_edges.contains_key(&edge) {
            return None;
        }
        if self.edge_hits.len() >= Self::MAX_TRACKED_EDGES && !self.edge_hits.contains_key(&edge) {
            return None;
        }
        let count = self.edge_hits.entry(edge).or_insert(0);
        *count = count.saturating_add(1);
        if *count < self.min_edge_hits {
            return None;
        }
        let (_, caller_bytes) = self.ro_modules.get(&caller_pc)?;
        let (_, callee_bytes) = self.ro_modules.get(&callee_pc)?;
        let merged = fast_inline_merge(caller_bytes, callee_bytes, callee_pc).ok()?;
        let merged_hash: [u8; 32] = {
            use sha2::{Digest, Sha256};
            Sha256::digest(&merged.merged_wasm).into()
        };
        self.inlined_edges.insert(edge, merged_hash);
        Some(merged)
    }

    /// Release all retained raw Wasm buffers (e.g. under Stage 2 memory pressure).
    pub(crate) fn clear(&mut self) -> usize {
        let freed = self.total_raw_bytes;
        self.ro_modules.clear();
        self.edge_hits.clear();
        self.total_raw_bytes = 0;
        freed
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::wasm_os::jit::kwemu_meta::{
        ABI_EXIT_FLAG_RO_TARGET, ABI_FLAG_MEM32, ABI_FLAG_RO_SEALED,
    };
    use wasm_encoder::{EntityType, ImportSection, MemoryType};
    use wasmtime::{Engine, Extern, Instance, MemoryType as WtMemType, Module, SharedMemory, Store};

    /// Build a realistic `kwemu`-shaped single-function Wasm module with explicit `"kwemu.abi"`
    /// byte offsets (`prologue_end`, `epilogue_start`, `exit_sites`), using `mem32` shared `env.memory`.
    fn build_kwemu_callee_add_mul_wasm(entry_pc: u64) -> Vec<u8> {
        // Callee computes: x0 = x0 * 3 + x1 + x2; x3 = x0 ^ 0x55; (reads x0,x1,x2; dirties x0,x3)
        // Params: 0=x(i64), 1=cpu(i64), 2=irq(i64), 3=jl(i64) -> i64
        // Declared locals: 4=l_npc(i64), 5=l_code(i64), 6=x0(i64), 7=x1(i64), 8=x2(i64), 9=x3(i64), 10=scratch(i64)
        let mut func = Function::new([(7, ValType::I64)]);
        let mut body_probe = Function::new([(7, ValType::I64)]);

        // Helper measuring instruction byte offset inside func body by encoding into a throwaway buffer.
        let byte_len = |f: &Function| -> usize {
            let mut cs = CodeSection::new();
            cs.function(f);
            let mut m = EncModule::new();
            m.section(&cs);
            m.finish().len()
        };
        let base_len = byte_len(&body_probe);
        let cur_off = |f: &Function| -> u32 { (byte_len(f) - base_len) as u32 };

        // Prologue: load x0, x1, x2 from mem0[x + r*8] and open outer `$exit` block.
        for (r, loc) in [(0u64, 6u32), (1, 7), (2, 8)] {
            func.instruction(&Instruction::LocalGet(0));
            func.instruction(&Instruction::I32WrapI64);
            func.instruction(&Instruction::I64Load(MemArg {
                offset: r * 8,
                align: 3,
                target: MemArgTarget::Memory(0),
                ordering: None,
            }));
            func.instruction(&Instruction::LocalSet(loc));
        }
        func.instruction(&Instruction::Block(BlockType::Empty));
        let prologue_end = cur_off(&func);

        // Core: scratch = x0 * 3; x0 = scratch + x1 + x2; x3 = x0 ^ 0x55; l_code = 64; br 0
        func.instruction(&Instruction::LocalGet(6));
        func.instruction(&Instruction::I64Const(3));
        func.instruction(&Instruction::I64Mul);
        func.instruction(&Instruction::LocalSet(10));

        func.instruction(&Instruction::LocalGet(10));
        func.instruction(&Instruction::LocalGet(7));
        func.instruction(&Instruction::I64Add);
        func.instruction(&Instruction::LocalGet(8));
        func.instruction(&Instruction::I64Add);
        func.instruction(&Instruction::LocalSet(6));

        func.instruction(&Instruction::LocalGet(6));
        func.instruction(&Instruction::I64Const(0x55));
        func.instruction(&Instruction::I64Xor);
        func.instruction(&Instruction::LocalSet(9));

        func.instruction(&Instruction::I64Const(KWEMU_CODE_DONE));
        func.instruction(&Instruction::LocalSet(5));
        func.instruction(&Instruction::Br(0));
        let epilogue_start = cur_off(&func);

        // Close `$exit` block + Epilogue: store dirty x0 (loc 6) and x3 (loc 9), return l_code.
        func.instruction(&Instruction::End);
        for (r, loc) in [(0u64, 6u32), (3, 9)] {
            func.instruction(&Instruction::LocalGet(0));
            func.instruction(&Instruction::I32WrapI64);
            func.instruction(&Instruction::LocalGet(loc));
            func.instruction(&Instruction::I64Store(MemArg {
                offset: r * 8,
                align: 3,
                target: MemArgTarget::Memory(0),
                ordering: None,
            }));
        }
        func.instruction(&Instruction::LocalGet(5));
        func.instruction(&Instruction::End);
        let _ = &mut body_probe;

        let mut m = EncModule::new();
        let mut types = TypeSection::new();
        types.ty().function([ValType::I64; 4], [ValType::I64]);
        m.section(&types);
        let mut imports = ImportSection::new();
        imports.import(
            "env",
            "memory",
            EntityType::Memory(MemoryType {
                minimum: 1,
                maximum: Some(1),
                memory64: false,
                shared: true,
                page_size_log2: None,
            }),
        );
        m.section(&imports);
        let mut funcs = FunctionSection::new();
        funcs.function(0);
        m.section(&funcs);
        let mut exports = ExportSection::new();
        exports.export("f", ExportKind::Func, 0);
        m.section(&exports);
        let mut code = CodeSection::new();
        code.function(&func);
        m.section(&code);
        let raw = m.finish();

        let mut gpr_locals = [KWEMU_ABI_LOCAL_UNUSED; 32];
        gpr_locals[0] = 6;
        gpr_locals[1] = 7;
        gpr_locals[2] = 8;
        gpr_locals[3] = 9;
        let abi = KwemuAbiMeta {
            version: KWEMU_ABI_VERSION,
            flags: ABI_FLAG_MEM32 | ABI_FLAG_RO_SEALED | ABI_FLAG_INLINEABLE_CALLEE,
            entry_pc,
            gpr_live_in: (1 << 0) | (1 << 1) | (1 << 2),
            gpr_dirty: (1 << 0) | (1 << 3),
            prologue_end,
            epilogue_start,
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
            exit_sites: Vec::new(),
        };
        append_abi_meta_section(&raw, &abi).unwrap()
    }

    fn build_kwemu_caller_bl_wasm(entry_pc: u64, callee_pc: u64) -> Vec<u8> {
        // Caller:
        //   if x1 != 0:
        //     x0 = x0 + 10
        //     [exit_site: DIRECT_BL_CALL callee_pc]  (originally would exit to callee_pc)
        //     x0 = x0 + 1
        //   else:
        //     x0 = x0 + 100  (untaken path: must NOT clobber x3 in memory!)
        //   l_code = 64
        // Notice: caller uses ONLY x0 (loc 6) and x1 (loc 7). It does NOT touch x2 or x3!
        let mut func = Function::new([(4, ValType::I64)]);
        let empty = Function::new([(4, ValType::I64)]);
        let byte_len = |f: &Function| -> usize {
            let mut cs = CodeSection::new();
            cs.function(f);
            let mut m = EncModule::new();
            m.section(&cs);
            m.finish().len()
        };
        let base_len = byte_len(&empty);
        let cur_off = |f: &Function| -> u32 { (byte_len(f) - base_len) as u32 };

        // Prologue: load x0 (6), x1 (7) and open outer `$exit` block.
        for (r, loc) in [(0u64, 6u32), (1, 7)] {
            func.instruction(&Instruction::LocalGet(0));
            func.instruction(&Instruction::I32WrapI64);
            func.instruction(&Instruction::I64Load(MemArg {
                offset: r * 8,
                align: 3,
                target: MemArgTarget::Memory(0),
                ordering: None,
            }));
            func.instruction(&Instruction::LocalSet(loc));
        }
        func.instruction(&Instruction::Block(BlockType::Empty));
        let prologue_end = cur_off(&func);

        // Core: if (x1 != 0) { x0 += 10; <exit_site>; x0 += 1; } else { x0 += 100; }
        func.instruction(&Instruction::LocalGet(7));
        func.instruction(&Instruction::I64Const(0));
        func.instruction(&Instruction::I64Ne);
        func.instruction(&Instruction::If(BlockType::Empty));
        func.instruction(&Instruction::LocalGet(6));
        func.instruction(&Instruction::I64Const(10));
        func.instruction(&Instruction::I64Add);
        func.instruction(&Instruction::LocalSet(6));

        let site_off = cur_off(&func);
        // Placeholder un-inlined exit site (sets l_npc = callee_pc; l_code = 64; br 1)
        func.instruction(&Instruction::I64Const(callee_pc as i64));
        func.instruction(&Instruction::LocalSet(4));
        func.instruction(&Instruction::I64Const(KWEMU_CODE_DONE));
        func.instruction(&Instruction::LocalSet(5));
        func.instruction(&Instruction::Br(1));
        let site_len = (cur_off(&func) - site_off) as u16;

        // Post-BL continuation (runs right after callee is inlined with shared x0 local!)
        func.instruction(&Instruction::LocalGet(6));
        func.instruction(&Instruction::I64Const(1));
        func.instruction(&Instruction::I64Add);
        func.instruction(&Instruction::LocalSet(6));

        func.instruction(&Instruction::Else);
        func.instruction(&Instruction::LocalGet(6));
        func.instruction(&Instruction::I64Const(100));
        func.instruction(&Instruction::I64Add);
        func.instruction(&Instruction::LocalSet(6));
        func.instruction(&Instruction::End);

        func.instruction(&Instruction::I64Const(KWEMU_CODE_DONE));
        func.instruction(&Instruction::LocalSet(5));
        func.instruction(&Instruction::End); // closes outer `$exit` block
        let epilogue_start = cur_off(&func);

        // Epilogue: store dirty x0 (loc 6) and return l_code (loc 5).
        func.instruction(&Instruction::LocalGet(0));
        func.instruction(&Instruction::I32WrapI64);
        func.instruction(&Instruction::LocalGet(6));
        func.instruction(&Instruction::I64Store(MemArg {
            offset: 0,
            align: 3,
            target: MemArgTarget::Memory(0),
            ordering: None,
        }));
        func.instruction(&Instruction::LocalGet(5));
        func.instruction(&Instruction::End);

        let mut m = EncModule::new();
        let mut types = TypeSection::new();
        types.ty().function([ValType::I64; 4], [ValType::I64]);
        m.section(&types);
        let mut imports = ImportSection::new();
        imports.import(
            "env",
            "memory",
            EntityType::Memory(MemoryType {
                minimum: 1,
                maximum: Some(1),
                memory64: false,
                shared: true,
                page_size_log2: None,
            }),
        );
        m.section(&imports);
        let mut funcs = FunctionSection::new();
        funcs.function(0);
        m.section(&funcs);
        let mut exports = ExportSection::new();
        exports.export("f", ExportKind::Func, 0);
        m.section(&exports);
        let mut code = CodeSection::new();
        code.function(&func);
        m.section(&code);
        let raw = m.finish();

        let mut gpr_locals = [KWEMU_ABI_LOCAL_UNUSED; 32];
        gpr_locals[0] = 6;
        gpr_locals[1] = 7;
        let abi = KwemuAbiMeta {
            version: KWEMU_ABI_VERSION,
            flags: ABI_FLAG_MEM32 | ABI_FLAG_RO_SEALED,
            entry_pc,
            gpr_live_in: (1 << 0) | (1 << 1),
            gpr_dirty: 1 << 0,
            prologue_end,
            epilogue_start,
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
                target_pc: callee_pc,
                site_off,
                site_len,
                site_kind: ABI_EXIT_KIND_DIRECT_BL_CALL,
                site_flags: ABI_EXIT_FLAG_RO_TARGET,
            }],
        };
        append_abi_meta_section(&raw, &abi).unwrap()
    }

    #[test]
    fn fast_inline_merges_shared_gpr_locals_and_executes_exact_taken_and_untaken_paths() {
        let caller_pc = 0x40_1000u64;
        let callee_pc = 0x40_2000u64;
        let caller = build_kwemu_caller_bl_wasm(caller_pc, callee_pc);
        let callee = build_kwemu_callee_add_mul_wasm(callee_pc);

        let merged = fast_inline_merge(&caller, &callee, callee_pc)
            .expect("fast_inline_merge must succeed and pass wasmparser validation");
        assert_eq!(merged.sites_inlined, 1);
        // x0 & x1 are shared directly in caller's locals; x2 & x3 are added once to union layout.
        assert_eq!(merged.shared_gprs, 2);
        assert_eq!(merged.added_gprs, 2);
        assert_eq!(merged.added_scratch_locals, 1);
        assert_eq!(merged.merged_abi.gpr_locals[0], 6);
        assert_eq!(merged.merged_abi.gpr_locals[1], 7);
        assert_ne!(merged.merged_abi.gpr_locals[2], KWEMU_ABI_LOCAL_UNUSED);
        assert_ne!(merged.merged_abi.gpr_locals[3], KWEMU_ABI_LOCAL_UNUSED);

        // Execute the merged module live in Wasmtime and verify BOTH taken & untaken branches!
        let mut cfg = wasmtime::Config::new();
        cfg.wasm_threads(true);
        cfg.shared_memory(true);
        let engine = Engine::new(&cfg).unwrap();
        let module = Module::new(&engine, &merged.merged_wasm).unwrap();
        let mem = SharedMemory::new(&engine, WtMemType::shared(1, 1).unwrap()).unwrap();
        let mut store = Store::new(&engine, ());
        let inst = Instance::new(&mut store, &module, &[Extern::SharedMemory(mem.clone())]).unwrap();
        let f = inst
            .get_typed_func::<(i64, i64, i64, i64), i64>(&mut store, "f")
            .unwrap();

        let write_u64 = |off: usize, val: u64| {
            let bytes = val.to_le_bytes();
            let data = mem.data();
            for (i, &b) in bytes.iter().enumerate() {
                unsafe {
                    *data[off + i].get() = b;
                }
            }
        };
        let read_u64 = |off: usize| -> u64 {
            let mut bytes = [0u8; 8];
            let data = mem.data();
            for (i, b) in bytes.iter_mut().enumerate() {
                *b = unsafe { *data[off + i].get() };
            }
            u64::from_le_bytes(bytes)
        };

        // Case 1 (taken branch, x1 != 0):
        //   caller: x0 = 5 + 10 = 15
        //   inlined callee (zero mem0 spill!): x0 = 15*3 + 7 + 20 = 72; x3 = 72 ^ 0x55 = 0x1d (29)
        //   caller continuation: x0 = 72 + 1 = 73
        write_u64(0, 5);
        write_u64(8, 7);
        write_u64(16, 20);
        write_u64(24, 0xDEAD_BEEF);
        let ret1 = f.call(&mut store, (0, 0, 0, 100)).unwrap();
        assert_eq!(ret1, KWEMU_CODE_DONE);
        assert_eq!(read_u64(0), 73);
        assert_eq!(read_u64(24), 72 ^ 0x55);

        // Case 2 (untaken branch, x1 == 0):
        //   caller: x0 = 5 + 100 = 105; x3 MUST remain 0xCAFE_BABE untouched!
        write_u64(0, 5);
        write_u64(8, 0);
        write_u64(16, 20);
        write_u64(24, 0xCAFE_BABE);
        let ret2 = f.call(&mut store, (0, 0, 0, 100)).unwrap();
        assert_eq!(ret2, KWEMU_CODE_DONE);
        assert_eq!(read_u64(0), 105);
        assert_eq!(
            read_u64(24),
            0xCAFE_BABE,
            "untaken branch must preserve original x3 value via union prologue load"
        );

        // Verify hot-edge registry strictly gates on `min_edge_hits` and returns merged module once.
        let mut reg = FastInlineRegistry::new(FastInlineRegistry::DEFAULT_MAX_RAW_BYTES, 3);
        assert!(reg.register_ro_module([1u8; 32], &caller));
        assert!(reg.register_ro_module([2u8; 32], &callee));
        assert!(reg.note_hot_edge(caller_pc, callee_pc).is_none());
        assert!(reg.note_hot_edge(caller_pc, callee_pc).is_none());
        let hit = reg
            .note_hot_edge(caller_pc, callee_pc)
            .expect("3rd hot-edge hit must trigger fast_inline_merge");
        assert_eq!(hit.sites_inlined, 1);
        assert!(reg.note_hot_edge(caller_pc, callee_pc).is_none());
    }

    #[test]
    fn fast_inline_handles_early_syscall_exit_and_tail_call_cleanly() {
        // Build a callee that exits with CODE_SYSCALL (67) when x2 == 0, else normal CODE_DONE (64).
        // When x2 == 0, caller's post-BL `x0 += 1` MUST be skipped and l_code == 67 returned!
        let caller_pc = 0x50_1000u64;
        let callee_pc = 0x50_2000u64;
        let caller = build_kwemu_caller_bl_wasm(caller_pc, callee_pc);

        let mut func = Function::new([(6, ValType::I64)]);
        let empty = Function::new([(6, ValType::I64)]);
        let byte_len = |f: &Function| -> usize {
            let mut cs = CodeSection::new();
            cs.function(f);
            let mut m = EncModule::new();
            m.section(&cs);
            m.finish().len()
        };
        let base_len = byte_len(&empty);
        let cur_off = |f: &Function| -> u32 { (byte_len(f) - base_len) as u32 };

        // Params 0..4; locals: 4=npc, 5=code, 6=x0, 7=x2, 8=x3, 9=scratch
        for (r, loc) in [(0u64, 6u32), (2, 7)] {
            func.instruction(&Instruction::LocalGet(0));
            func.instruction(&Instruction::I32WrapI64);
            func.instruction(&Instruction::I64Load(MemArg {
                offset: r * 8,
                align: 3,
                target: MemArgTarget::Memory(0),
                ordering: None,
            }));
            func.instruction(&Instruction::LocalSet(loc));
        }
        func.instruction(&Instruction::Block(BlockType::Empty));
        let prologue_end = cur_off(&func);

        // If x2 == 0: x0 = 999; x3 = 888; l_code = 67 (SYSCALL); br 1 (exits callee block!)
        func.instruction(&Instruction::LocalGet(7));
        func.instruction(&Instruction::I64Eqz);
        func.instruction(&Instruction::If(BlockType::Empty));
        func.instruction(&Instruction::I64Const(999));
        func.instruction(&Instruction::LocalSet(6));
        func.instruction(&Instruction::I64Const(888));
        func.instruction(&Instruction::LocalSet(8));
        func.instruction(&Instruction::I64Const(67));
        func.instruction(&Instruction::LocalSet(5));
        func.instruction(&Instruction::Br(1));
        func.instruction(&Instruction::End);

        // Normal path: x0 = x0 + x2; x3 = 777; l_code = 64; br 0
        func.instruction(&Instruction::LocalGet(6));
        func.instruction(&Instruction::LocalGet(7));
        func.instruction(&Instruction::I64Add);
        func.instruction(&Instruction::LocalSet(6));
        func.instruction(&Instruction::I64Const(777));
        func.instruction(&Instruction::LocalSet(8));
        func.instruction(&Instruction::I64Const(KWEMU_CODE_DONE));
        func.instruction(&Instruction::LocalSet(5));
        func.instruction(&Instruction::Br(0));
        let epilogue_start = cur_off(&func);

        func.instruction(&Instruction::End);
        for (r, loc) in [(0u64, 6u32), (3, 8)] {
            func.instruction(&Instruction::LocalGet(0));
            func.instruction(&Instruction::I32WrapI64);
            func.instruction(&Instruction::LocalGet(loc));
            func.instruction(&Instruction::I64Store(MemArg {
                offset: r * 8,
                align: 3,
                target: MemArgTarget::Memory(0),
                ordering: None,
            }));
        }
        func.instruction(&Instruction::LocalGet(5));
        func.instruction(&Instruction::End);

        let mut m = EncModule::new();
        let mut types = TypeSection::new();
        types.ty().function([ValType::I64; 4], [ValType::I64]);
        m.section(&types);
        let mut imports = ImportSection::new();
        imports.import(
            "env",
            "memory",
            EntityType::Memory(MemoryType {
                minimum: 1,
                maximum: Some(1),
                memory64: false,
                shared: true,
                page_size_log2: None,
            }),
        );
        m.section(&imports);
        let mut funcs = FunctionSection::new();
        funcs.function(0);
        m.section(&funcs);
        let mut exports = ExportSection::new();
        exports.export("f", ExportKind::Func, 0);
        m.section(&exports);
        let mut code = CodeSection::new();
        code.function(&func);
        m.section(&code);
        let raw = m.finish();

        let mut gpr_locals = [KWEMU_ABI_LOCAL_UNUSED; 32];
        gpr_locals[0] = 6;
        gpr_locals[2] = 7;
        gpr_locals[3] = 8;
        let abi = KwemuAbiMeta {
            version: KWEMU_ABI_VERSION,
            flags: ABI_FLAG_MEM32 | ABI_FLAG_RO_SEALED | ABI_FLAG_INLINEABLE_CALLEE,
            entry_pc: callee_pc,
            gpr_live_in: (1 << 0) | (1 << 2),
            gpr_dirty: (1 << 0) | (1 << 3),
            prologue_end,
            epilogue_start,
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
            exit_sites: Vec::new(),
        };
        let callee = append_abi_meta_section(&raw, &abi).unwrap();
        let merged = fast_inline_merge(&caller, &callee, callee_pc).unwrap();

        let mut cfg = wasmtime::Config::new();
        cfg.wasm_threads(true);
        cfg.shared_memory(true);
        let engine = Engine::new(&cfg).unwrap();
        let module = Module::new(&engine, &merged.merged_wasm).unwrap();
        let mem = SharedMemory::new(&engine, WtMemType::shared(1, 1).unwrap()).unwrap();
        let mut store = Store::new(&engine, ());
        let inst = Instance::new(&mut store, &module, &[Extern::SharedMemory(mem.clone())]).unwrap();
        let f = inst
            .get_typed_func::<(i64, i64, i64, i64), i64>(&mut store, "f")
            .unwrap();

        let write_u64 = |off: usize, val: u64| {
            let data = mem.data();
            for (i, &b) in val.to_le_bytes().iter().enumerate() {
                unsafe {
                    *data[off + i].get() = b;
                }
            }
        };
        let read_u64 = |off: usize| -> u64 {
            let mut bytes = [0u8; 8];
            let data = mem.data();
            for (i, b) in bytes.iter_mut().enumerate() {
                *b = unsafe { *data[off + i].get() };
            }
            u64::from_le_bytes(bytes)
        };

        // Early syscall exit (x1 != 0, x2 == 0): must skip caller's `x0 += 1` and return 67!
        write_u64(0, 5);
        write_u64(8, 1);
        write_u64(16, 0);
        write_u64(24, 0);
        let ret_sys = f.call(&mut store, (0, 0, 0, 100)).unwrap();
        assert_eq!(ret_sys, 67);
        assert_eq!(read_u64(0), 999, "post-BL x0 += 1 must be skipped on early syscall exit");
        assert_eq!(read_u64(24), 888);

        // Normal exit (x1 != 0, x2 == 40): caller x0=15 -> callee x0=55, x3=777 -> caller x0=56
        write_u64(0, 5);
        write_u64(8, 1);
        write_u64(16, 40);
        write_u64(24, 0);
        let ret_ok = f.call(&mut store, (0, 0, 0, 100)).unwrap();
        assert_eq!(ret_ok, KWEMU_CODE_DONE);
        assert_eq!(read_u64(0), 56);
        assert_eq!(read_u64(24), 777);
    }

    #[test]
    fn fast_inline_handles_kwemu_block_exit_and_mem32_ptr_locals() {
        // Real kwemu layout:
        // - `prologue_end` points AT `block $exit` (`02 40`), `epilogue_start` points right after
        //   its closing `end` (`0b`).
        // - Both caller and callee initialize `l_x32 = i32.wrap_i64(l_x)` and
        //   `l_cpu32 = i32.wrap_i64(l_cpu)` in their prologues (`initPtrs`).
        // - Callee reads `mem0[l_cpu32 + 256]` inside its core body!
        let caller_pc = 0x5000u64;
        let callee_pc = 0x6000u64;

        let func_insn_len = |f: &Function, empty: &Function| -> u32 {
            let blen = |x: &Function| -> usize {
                let mut cs = CodeSection::new();
                cs.function(x);
                let mut m = EncModule::new();
                m.section(&cs);
                m.finish().len()
            };
            (blen(f) - blen(empty)) as u32
        };
        let build_single_fn_wasm = |f: Function| -> Vec<u8> {
            let mut m = EncModule::new();
            let mut types = TypeSection::new();
            types.ty().function([ValType::I64; 4], [ValType::I64]);
            m.section(&types);
            let mut imports = ImportSection::new();
            imports.import(
                "env",
                "memory",
                EntityType::Memory(MemoryType {
                    minimum: 1,
                    maximum: Some(1),
                    memory64: false,
                    shared: true,
                    page_size_log2: None,
                }),
            );
            m.section(&imports);
            let mut funcs = FunctionSection::new();
            funcs.function(0);
            m.section(&funcs);
            let mut exports = ExportSection::new();
            exports.export("f", ExportKind::Func, 0);
            m.section(&exports);
            let mut code = CodeSection::new();
            code.function(&f);
            m.section(&code);
            m.finish()
        };

        // Caller locals: params 0..4 (x, cpu, irq, jl), 4=npc, 5=code, 6=x0, 7=x32 (i32), 8=cpu32 (i32)
        let cf_empty = Function::new([(3, ValType::I64), (2, ValType::I32)]);
        let mut cf = Function::new([(3, ValType::I64), (2, ValType::I32)]);
        // initPtrs: x32 = wrap(x), cpu32 = wrap(cpu)
        cf.instruction(&Instruction::LocalGet(0));
        cf.instruction(&Instruction::I32WrapI64);
        cf.instruction(&Instruction::LocalSet(7));
        cf.instruction(&Instruction::LocalGet(1));
        cf.instruction(&Instruction::I32WrapI64);
        cf.instruction(&Instruction::LocalSet(8));
        // load x0
        cf.instruction(&Instruction::LocalGet(7));
        cf.instruction(&Instruction::I64Load(MemArg {
            offset: 0,
            align: 3,
            target: MemArgTarget::Memory(0),
            ordering: None,
        }));
        cf.instruction(&Instruction::LocalSet(6));
        let c_pro_end = func_insn_len(&cf, &cf_empty);
        // block $exit
        cf.instruction(&Instruction::Block(BlockType::Empty));
        // x0 += 7
        cf.instruction(&Instruction::LocalGet(6));
        cf.instruction(&Instruction::I64Const(7));
        cf.instruction(&Instruction::I64Add);
        cf.instruction(&Instruction::LocalSet(6));
        // exit site: tail-chain to callee_pc
        let site_off = func_insn_len(&cf, &cf_empty);
        cf.instruction(&Instruction::I64Const(callee_pc as i64));
        cf.instruction(&Instruction::LocalSet(4));
        cf.instruction(&Instruction::I64Const(KWEMU_CODE_DONE));
        cf.instruction(&Instruction::LocalSet(5));
        cf.instruction(&Instruction::Br(0));
        let site_len = (func_insn_len(&cf, &cf_empty) - site_off) as u16;
        // unreachable after tail-chain unless exit_block_depth was wrong!
        cf.instruction(&Instruction::I64Const(99999));
        cf.instruction(&Instruction::LocalSet(6));
        cf.instruction(&Instruction::End); // end $exit
        let c_epi_start = func_insn_len(&cf, &cf_empty);
        // store x0
        cf.instruction(&Instruction::LocalGet(7));
        cf.instruction(&Instruction::LocalGet(6));
        cf.instruction(&Instruction::I64Store(MemArg {
            offset: 0,
            align: 3,
            target: MemArgTarget::Memory(0),
            ordering: None,
        }));
        cf.instruction(&Instruction::LocalGet(5));
        cf.instruction(&Instruction::End);

        let mut c_gprs = [KWEMU_ABI_LOCAL_UNUSED; 32];
        c_gprs[0] = 6;
        let caller_raw = build_single_fn_wasm(cf);
        let caller = append_abi_meta_section(
            &caller_raw,
            &KwemuAbiMeta {
                version: KWEMU_ABI_VERSION,
                flags: ABI_FLAG_MEM32 | ABI_FLAG_RO_SEALED,
                entry_pc: caller_pc,
                gpr_live_in: 1 << 0,
                gpr_dirty: 1 << 0,
                prologue_end: c_pro_end,
                epilogue_start: c_epi_start,
                l_x: 0,
                l_cpu: 1,
                l_irq: 2,
                l_jl: 3,
                l_npc: 4,
                l_code: 5,
                l_nzcv: KWEMU_ABI_LOCAL_UNUSED,
                l_tpidr: KWEMU_ABI_LOCAL_UNUSED,
                gpr_locals: c_gprs,
                vreg_locals: None,
                exit_sites: vec![KwemuAbiExitSite {
                    target_pc: callee_pc,
                    site_off,
                    site_len,
                    site_kind: ABI_EXIT_KIND_CHAIN_BRANCH,
                    site_flags: ABI_EXIT_FLAG_RO_TARGET,
                }],
            },
        )
        .unwrap();

        // Callee locals: params 0..4, 4=npc, 5=code, 6=x0, 7=cpu32 (DIFFERENT index from caller's 8!)
        let kf_empty = Function::new([(3, ValType::I64), (1, ValType::I32)]);
        let mut kf = Function::new([(3, ValType::I64), (1, ValType::I32)]);
        kf.instruction(&Instruction::LocalGet(1));
        kf.instruction(&Instruction::I32WrapI64);
        kf.instruction(&Instruction::LocalSet(7));
        kf.instruction(&Instruction::LocalGet(0));
        kf.instruction(&Instruction::I32WrapI64);
        kf.instruction(&Instruction::I64Load(MemArg {
            offset: 0,
            align: 3,
            target: MemArgTarget::Memory(0),
            ordering: None,
        }));
        kf.instruction(&Instruction::LocalSet(6));
        let k_pro_end = func_insn_len(&kf, &kf_empty);
        kf.instruction(&Instruction::Block(BlockType::Empty));
        // x0 += mem0[cpu32 + 256]
        kf.instruction(&Instruction::LocalGet(6));
        kf.instruction(&Instruction::LocalGet(7));
        kf.instruction(&Instruction::I64Load(MemArg {
            offset: 256,
            align: 3,
            target: MemArgTarget::Memory(0),
            ordering: None,
        }));
        kf.instruction(&Instruction::I64Add);
        kf.instruction(&Instruction::LocalSet(6));
        kf.instruction(&Instruction::I64Const(KWEMU_CODE_DONE));
        kf.instruction(&Instruction::LocalSet(5));
        kf.instruction(&Instruction::Br(0));
        kf.instruction(&Instruction::End);
        let k_epi_start = func_insn_len(&kf, &kf_empty);
        kf.instruction(&Instruction::LocalGet(0));
        kf.instruction(&Instruction::I32WrapI64);
        kf.instruction(&Instruction::LocalGet(6));
        kf.instruction(&Instruction::I64Store(MemArg {
            offset: 0,
            align: 3,
            target: MemArgTarget::Memory(0),
            ordering: None,
        }));
        kf.instruction(&Instruction::LocalGet(5));
        kf.instruction(&Instruction::End);

        let mut k_gprs = [KWEMU_ABI_LOCAL_UNUSED; 32];
        k_gprs[0] = 6;
        let callee_raw = build_single_fn_wasm(kf);
        let callee = append_abi_meta_section(
            &callee_raw,
            &KwemuAbiMeta {
                version: KWEMU_ABI_VERSION,
                flags: ABI_FLAG_MEM32 | ABI_FLAG_RO_SEALED | ABI_FLAG_INLINEABLE_CALLEE,
                entry_pc: callee_pc,
                gpr_live_in: 1 << 0,
                gpr_dirty: 1 << 0,
                prologue_end: k_pro_end,
                epilogue_start: k_epi_start,
                l_x: 0,
                l_cpu: 1,
                l_irq: 2,
                l_jl: 3,
                l_npc: 4,
                l_code: 5,
                l_nzcv: KWEMU_ABI_LOCAL_UNUSED,
                l_tpidr: KWEMU_ABI_LOCAL_UNUSED,
                gpr_locals: k_gprs,
                vreg_locals: None,
                exit_sites: Vec::new(),
            },
        )
        .unwrap();

        let merged = fast_inline_merge(&caller, &callee, callee_pc).unwrap();
        let mut cfg = wasmtime::Config::new();
        cfg.wasm_threads(true);
        cfg.shared_memory(true);
        let engine = Engine::new(&cfg).unwrap();
        let module = Module::new(&engine, &merged.merged_wasm).unwrap();
        let mem = SharedMemory::new(&engine, WtMemType::shared(1, 1).unwrap()).unwrap();
        let mut store = Store::new(&engine, ());
        let inst = Instance::new(&mut store, &module, &[Extern::SharedMemory(mem.clone())]).unwrap();
        let f = inst
            .get_typed_func::<(i64, i64, i64, i64), i64>(&mut store, "f")
            .unwrap();

        let write_u64 = |off: usize, val: u64| {
            let data = mem.data();
            for (i, &b) in val.to_le_bytes().iter().enumerate() {
                unsafe {
                    *data[off + i].get() = b;
                }
            }
        };
        let read_u64 = |off: usize| -> u64 {
            let mut bytes = [0u8; 8];
            let data = mem.data();
            for (i, b) in bytes.iter_mut().enumerate() {
                *b = unsafe { *data[off + i].get() };
            }
            u64::from_le_bytes(bytes)
        };

        // x base = 0, cpu base = 512 -> mem0[512 + 256] = 1000; x0 starts at 3 -> 3 + 7 + 1000 = 1010
        write_u64(0, 3);
        write_u64(512 + 256, 1000);
        let ret = f.call(&mut store, (0, 512, 0, 100)).unwrap();
        assert_eq!(ret, KWEMU_CODE_DONE);
        assert_eq!(read_u64(0), 1010, "cpu32 remapping and exit_block_depth must both hold");

        // Now verify rejection when callee core reads an unknown prologue-initialized local!
        let mut bad_kf = Function::new([(3, ValType::I64), (1, ValType::I32)]);
        bad_kf.instruction(&Instruction::I32Const(42));
        bad_kf.instruction(&Instruction::LocalSet(7)); // unknown hoisted local!
        let bad_pro_end = func_insn_len(&bad_kf, &kf_empty);
        bad_kf.instruction(&Instruction::Block(BlockType::Empty));
        bad_kf.instruction(&Instruction::LocalGet(7));
        bad_kf.instruction(&Instruction::Drop);
        bad_kf.instruction(&Instruction::End);
        let bad_epi_start = func_insn_len(&bad_kf, &kf_empty);
        bad_kf.instruction(&Instruction::I64Const(KWEMU_CODE_DONE));
        bad_kf.instruction(&Instruction::End);
        let bad_raw = build_single_fn_wasm(bad_kf);
        let bad_callee = append_abi_meta_section(
            &bad_raw,
            &KwemuAbiMeta {
                version: KWEMU_ABI_VERSION,
                flags: ABI_FLAG_MEM32 | ABI_FLAG_RO_SEALED | ABI_FLAG_INLINEABLE_CALLEE,
                entry_pc: callee_pc,
                gpr_live_in: 0,
                gpr_dirty: 0,
                prologue_end: bad_pro_end,
                epilogue_start: bad_epi_start,
                l_x: 0,
                l_cpu: 1,
                l_irq: 2,
                l_jl: 3,
                l_npc: 4,
                l_code: 5,
                l_nzcv: KWEMU_ABI_LOCAL_UNUSED,
                l_tpidr: KWEMU_ABI_LOCAL_UNUSED,
                gpr_locals: [KWEMU_ABI_LOCAL_UNUSED; 32],
                vreg_locals: None,
                exit_sites: Vec::new(),
            },
        )
        .unwrap();
        let err = fast_inline_merge(&caller, &bad_callee, callee_pc)
            .expect_err("must reject callee reading unknown prologue-initialized local");
        assert!(
            err.to_string().contains("unmapped prologue-initialized local"),
            "unexpected error: {err:#}"
        );
    }
}
