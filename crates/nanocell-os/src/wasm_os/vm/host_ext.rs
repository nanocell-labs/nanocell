use super::*;
use crate::wasm_os::intrinsics::{
    self, IntrinsicId, NativeIntrinsicRegistry, global_intrinsic_registry,
    native_intrinsics_enabled_from_env, parse_build_id_hex,
};

pub(super) const MAX_REGISTERED_IO_RINGS: usize = 32;
pub(super) const MAX_TRACKED_ELF_MAPPINGS: usize = 2048;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum DaxRoMode {
    Disabled,
    Auto,
    Force,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct HostExtConfig {
    pub(super) io_ring_enabled: bool,
    pub(super) elf_buildid_enabled: bool,
    pub(super) wave18_aot_enabled: bool,
    pub(super) dax_ro_mode: DaxRoMode,
}

impl HostExtConfig {
    pub(super) fn from_env() -> Self {
        let parse_bool = |key: &str, default: bool| -> bool {
            match std::env::var(key) {
                Ok(raw) => match raw.trim().to_ascii_lowercase().as_str() {
                    "0" | "false" | "off" | "no" => false,
                    "1" | "true" | "on" | "yes" | "auto" => true,
                    _ => default,
                },
                Err(_) => default,
            }
        };
        let dax_ro_mode = match std::env::var("NANOCELL_OS_DAX_RO") {
            Ok(raw) => match raw.trim().to_ascii_lowercase().as_str() {
                "0" | "false" | "off" | "no" => DaxRoMode::Disabled,
                "1" | "true" | "on" | "yes" | "force" => DaxRoMode::Force,
                _ => DaxRoMode::Auto,
            },
            Err(_) => DaxRoMode::Auto,
        };
        Self {
            io_ring_enabled: parse_bool("NANOCELL_OS_IO_RING", true),
            elf_buildid_enabled: parse_bool("NANOCELL_OS_ELF_BUILDID", true),
            wave18_aot_enabled: aot_pack::wave18_aot_enabled_by_env(),
            dax_ro_mode,
        }
    }

    #[cfg(test)]
    pub(super) fn disabled() -> Self {
        Self {
            io_ring_enabled: false,
            elf_buildid_enabled: false,
            wave18_aot_enabled: false,
            dax_ro_mode: DaxRoMode::Disabled,
        }
    }
}

pub(super) fn select_dax_config_for_vm(memory_mib: u32) -> Option<DaxConfig> {
    if !dax_ro::supports_zero_copy_dax() || memory_mib < 96 {
        return None;
    }
    if memory_mib <= 192 {
        DaxConfig::new(8 * 1024 * 1024, dax_ro::DEFAULT_SLOT_BYTES).ok()
    } else {
        Some(DaxConfig::for_memory_budget_mib(memory_mib))
    }
}

/// Thin [`IoRingNetBackend`] adapter bridging shared-memory `kwnet` rings (`ring_id = 1`)
/// into [`SlirpNetStack`] while preserving `-EAGAIN` empty semantics and `-EMSGSIZE`
/// fallback for 64 KiB RX GRO superframes.
pub(super) struct VmNetRingAdapter<'a>(pub(super) &'a Arc<SlirpNetStack>);

impl IoRingNetBackend for VmNetRingAdapter<'_> {
    fn send_frame(&self, dev_id: u16, frame: &[u8]) -> i32 {
        if dev_id != 0 {
            return -io_ring::ENODEV;
        }
        self.0.send_frame(frame);
        i32::try_from(frame.len()).unwrap_or(i32::MAX)
    }

    fn rx_pending_len(&self, dev_id: u16) -> usize {
        if dev_id != 0 {
            return 0;
        }
        self.0.rx_len()
    }

    fn recv_frame_into(
        &self,
        dev_id: u16,
        max_cap: usize,
        write: &mut dyn FnMut(&[u8]),
    ) -> i32 {
        if dev_id != 0 {
            return -io_ring::ENODEV;
        }
        let pending = self.0.rx_len();
        if pending == 0 {
            return -io_ring::EAGAIN;
        }
        if pending > max_cap {
            return -io_ring::EMSGSIZE;
        }
        let n = self.0.recv_frame_into(max_cap, |frame| write(frame));
        if n == 0 {
            -io_ring::EAGAIN
        } else {
            i32::try_from(n).unwrap_or(i32::MAX)
        }
    }
}

#[derive(Clone)]
pub(super) struct TrackedElfMapping {
    pub(super) build_id_hex: Option<String>,
    pub(super) build_id_bytes: Option<[u8; 32]>,
    pub(super) load_bias: u64,
    pub(super) text_start: u64,
    pub(super) text_len: u64,
    pub(super) flags: u8,
    pub(super) matched_pack: Option<Arc<LoadedAotPack>>,
}

#[derive(Clone)]
pub(super) struct MatchedElfForPc {
    pub(super) build_id: String,
    pub(super) load_bias: u64,
    pub(super) export_name: String,
    pub(super) pack: Arc<LoadedAotPack>,
}

#[derive(Clone)]
pub(super) struct MatchedIntrinsicForPc {
    pub(super) build_id_hex: String,
    pub(super) build_id_bytes: [u8; 32],
    pub(super) load_bias: u64,
    pub(super) intrinsic_id: IntrinsicId,
}

pub(super) struct ElfBuildIdState {
    pub(super) aot_registry: RwLock<Option<Arc<BuildIdAotRegistry>>>,
    pub(super) intrinsic_registry: RwLock<Option<Arc<NativeIntrinsicRegistry>>>,
    pub(super) native_intrinsics_enabled_flag: AtomicBool,
    pub(super) mappings: RwLock<(rustc_hash::FxHashMap<u64, Vec<TrackedElfMapping>>, usize)>,
    pub(super) has_matched_packs_flag: AtomicBool,
    pub(super) map_events: AtomicU64,
    pub(super) unmap_events: AtomicU64,
    pub(super) mm_exit_events: AtomicU64,
    pub(super) build_id_events: AtomicU64,
    pub(super) aot_pack_hits: AtomicU64,
    pub(super) aot_pack_invalidations: AtomicU64,
    pub(super) aot_live_slots_installed: AtomicU64,
    pub(super) aot_live_calls: AtomicU64,
    pub(super) aot_live_returns: AtomicU64,
    pub(super) aot_live_bailouts: AtomicU64,
    pub(super) intrinsic_slots_installed: AtomicU64,
    pub(super) intrinsic_calls: AtomicU64,
    pub(super) intrinsic_returns: AtomicU64,
    pub(super) intrinsic_bailouts: AtomicU64,
    pub(super) last_map_event: Mutex<Option<KwElfNotifyEvent>>,
    pub(super) last_matched_build_id: Mutex<Option<String>>,
    pub(super) last_matched_load_bias: Mutex<Option<u64>>,
}

impl ElfBuildIdState {
    pub(super) fn new(aot_registry: Option<Arc<BuildIdAotRegistry>>) -> Self {
        Self {
            aot_registry: RwLock::new(aot_registry),
            intrinsic_registry: RwLock::new(None),
            native_intrinsics_enabled_flag: AtomicBool::new(native_intrinsics_enabled_from_env()),
            mappings: RwLock::new((rustc_hash::FxHashMap::default(), 0)),
            has_matched_packs_flag: AtomicBool::new(false),
            map_events: AtomicU64::new(0),
            unmap_events: AtomicU64::new(0),
            mm_exit_events: AtomicU64::new(0),
            build_id_events: AtomicU64::new(0),
            aot_pack_hits: AtomicU64::new(0),
            aot_pack_invalidations: AtomicU64::new(0),
            aot_live_slots_installed: AtomicU64::new(0),
            aot_live_calls: AtomicU64::new(0),
            aot_live_returns: AtomicU64::new(0),
            aot_live_bailouts: AtomicU64::new(0),
            intrinsic_slots_installed: AtomicU64::new(0),
            intrinsic_calls: AtomicU64::new(0),
            intrinsic_returns: AtomicU64::new(0),
            intrinsic_bailouts: AtomicU64::new(0),
            last_map_event: Mutex::new(None),
            last_matched_build_id: Mutex::new(None),
            last_matched_load_bias: Mutex::new(None),
        }
    }

    #[inline]
    pub(super) fn native_intrinsics_enabled(&self) -> bool {
        self.native_intrinsics_enabled_flag.load(Ordering::Acquire)
    }

    #[allow(dead_code)]
    pub(super) fn set_native_intrinsics_enabled(&self, enabled: bool) {
        self.native_intrinsics_enabled_flag
            .store(enabled, Ordering::Release);
    }

    #[allow(dead_code)]
    pub(super) fn set_intrinsic_registry(&self, reg: Option<Arc<NativeIntrinsicRegistry>>) {
        *write_or_recover(&self.intrinsic_registry) = reg;
    }

    #[inline]
    pub(super) fn record_intrinsic_slot_installed(&self) {
        self.intrinsic_slots_installed
            .fetch_add(1, Ordering::Relaxed);
    }

    #[inline]
    pub(super) fn record_intrinsic_call(&self) {
        self.intrinsic_calls.fetch_add(1, Ordering::Relaxed);
    }

    #[inline]
    pub(super) fn record_intrinsic_return(&self) {
        self.intrinsic_returns.fetch_add(1, Ordering::Relaxed);
    }

    #[inline]
    pub(super) fn record_intrinsic_bailout(&self) {
        self.intrinsic_bailouts.fetch_add(1, Ordering::Relaxed);
    }

    /// Look up an active ELF mapping covering `entry_pc` whose `(build_id, entry_pc - load_bias)`
    /// is registered in either this VM's [`NativeIntrinsicRegistry`] or the process-wide
    /// [`global_intrinsic_registry`]. Works even when no `.aot` Wasm pack exists for that ELF.
    pub(super) fn find_intrinsic_mapping_for_pc(
        &self,
        entry_pc: u64,
    ) -> Option<MatchedIntrinsicForPc> {
        if !self.native_intrinsics_enabled() {
            return None;
        }
        let local_reg = read_or_recover(&self.intrinsic_registry).clone();
        let global_reg = global_intrinsic_registry();
        let local_nonempty = local_reg.as_ref().is_some_and(|r| !r.is_empty());
        let global_nonempty = !global_reg.is_empty();
        if !local_nonempty && !global_nonempty {
            return None;
        }

        let guard = read_or_recover(&self.mappings);
        for entries in guard.0.values() {
            for m in entries {
                let Some(build_id_bytes) = m.build_id_bytes else {
                    continue;
                };
                let seg_end = m.text_start.saturating_add(m.text_len);
                if !(entry_pc >= m.text_start && entry_pc < seg_end) {
                    continue;
                }
                let Some(vaddr_offset) = entry_pc.checked_sub(m.load_bias) else {
                    continue;
                };
                let matched = local_reg
                    .as_ref()
                    .and_then(|r| r.lookup(build_id_bytes, vaddr_offset))
                    .or_else(|| global_reg.lookup(build_id_bytes, vaddr_offset));
                if let Some(intrinsic_id) = matched {
                    let build_id_hex = m.build_id_hex.clone().unwrap_or_else(|| {
                        intrinsics::normalize_build_id_bytes(&build_id_bytes)
                            .map(|b| crate::wasm_os::sync_util::bytes_to_hex(&b))
                            .unwrap_or_default()
                    });
                    return Some(MatchedIntrinsicForPc {
                        build_id_hex,
                        build_id_bytes,
                        load_bias: m.load_bias,
                        intrinsic_id,
                    });
                }
            }
        }
        None
    }

    /// Hot-path multi-process isolation check (~5 ns) verifying that `mm_pgd` currently owns an
    /// active mapping for `(build_id_bytes, load_bias)` covering `entry_pc`.
    #[inline]
    pub(super) fn is_intrinsic_mapping_active_for_pgd(
        &self,
        mm_pgd: u64,
        build_id_bytes: [u8; 32],
        load_bias: u64,
        entry_pc: u64,
    ) -> bool {
        let guard = read_or_recover(&self.mappings);
        let Some(entries) = guard.0.get(&mm_pgd) else {
            return false;
        };
        entries.iter().any(|m| {
            let seg_end = m.text_start.saturating_add(m.text_len);
            m.build_id_bytes == Some(build_id_bytes)
                && m.load_bias == load_bias
                && entry_pc >= m.text_start
                && entry_pc < seg_end
        })
    }

    #[inline]
    pub(super) fn has_matched_packs(&self) -> bool {
        self.has_matched_packs_flag.load(Ordering::Acquire)
    }

    #[inline]
    pub(super) fn record_live_slot_installed(&self) {
        self.aot_live_slots_installed
            .fetch_add(1, Ordering::Relaxed);
        if let Some(reg) = read_or_recover(&self.aot_registry).as_ref() {
            reg.record_live_slot_installed();
        }
    }

    #[inline]
    pub(super) fn record_live_call(&self) {
        self.aot_live_calls.fetch_add(1, Ordering::Relaxed);
        if let Some(reg) = read_or_recover(&self.aot_registry).as_ref() {
            reg.record_live_call();
        }
    }

    #[inline]
    pub(super) fn record_live_return(&self) {
        self.aot_live_returns.fetch_add(1, Ordering::Relaxed);
        if let Some(reg) = read_or_recover(&self.aot_registry).as_ref() {
            reg.record_live_return();
        }
    }

    #[inline]
    pub(super) fn record_live_bailout(&self) {
        self.aot_live_bailouts.fetch_add(1, Ordering::Relaxed);
        if let Some(reg) = read_or_recover(&self.aot_registry).as_ref() {
            reg.record_live_bailout();
        }
    }

    fn refresh_has_matched_packs(
        map: &rustc_hash::FxHashMap<u64, Vec<TrackedElfMapping>>,
        flag: &AtomicBool,
    ) {
        let any = map
            .values()
            .any(|v| v.iter().any(|m| m.matched_pack.is_some()));
        flag.store(any, Ordering::Release);
    }

    /// Find an active ELF mapping containing `entry_pc` whose matched [`LoadedAotPack`]
    /// lifts `entry_pc` (and has not been SMC-invalidated).
    pub(super) fn find_matched_mapping_for_pc(&self, entry_pc: u64) -> Option<MatchedElfForPc> {
        let guard = read_or_recover(&self.mappings);
        for entries in guard.0.values() {
            for m in entries {
                let Some(ref pack) = m.matched_pack else {
                    continue;
                };
                let seg_end = m.text_start.saturating_add(m.text_len);
                if !(entry_pc >= m.text_start && entry_pc < seg_end) {
                    continue;
                }
                let Some(pc_offset) = pack.pc_offset_from_guest_va(entry_pc, m.load_bias) else {
                    continue;
                };
                let Some(fn_entry) = pack.lookup_pc_offset(pc_offset) else {
                    continue;
                };
                return Some(MatchedElfForPc {
                    build_id: pack.build_id().to_string(),
                    load_bias: m.load_bias,
                    export_name: fn_entry.export_name.clone(),
                    pack: Arc::clone(pack),
                });
            }
        }
        None
    }

    /// Hot-path multi-process isolation check verifying that `mm_pgd` currently owns an
    /// active, non-invalidated mapping for `(build_id, load_bias)` covering `entry_pc`.
    #[inline]
    pub(super) fn is_mapping_active_for_pgd(
        &self,
        mm_pgd: u64,
        build_id: &str,
        load_bias: u64,
        entry_pc: u64,
    ) -> bool {
        let guard = read_or_recover(&self.mappings);
        let Some(entries) = guard.0.get(&mm_pgd) else {
            return false;
        };
        entries.iter().any(|m| {
            let Some(ref pack) = m.matched_pack else {
                return false;
            };
            let seg_end = m.text_start.saturating_add(m.text_len);
            m.load_bias == load_bias
                && entry_pc >= m.text_start
                && entry_pc < seg_end
                && pack.build_id() == build_id
                && pack
                    .pc_offset_from_guest_va(entry_pc, load_bias)
                    .is_some_and(|off| pack.is_pc_offset_valid(off))
        })
    }

    pub(super) fn set_registry(&self, reg: Option<Arc<BuildIdAotRegistry>>) {
        *write_or_recover(&self.aot_registry) = reg;
    }

    pub(super) fn resolve_registry(&self) -> Option<Arc<BuildIdAotRegistry>> {
        if let Some(reg) = read_or_recover(&self.aot_registry).as_ref() {
            return Some(Arc::clone(reg));
        }
        let discovered = jit::aot_pack_registry();
        if let Some(ref reg) = discovered {
            *write_or_recover(&self.aot_registry) = Some(Arc::clone(reg));
        }
        discovered
    }

    pub(super) fn on_map(&self, engine: &Engine, ev: &KwElfNotifyEvent) {
        self.map_events.fetch_add(1, Ordering::Relaxed);
        *lock_or_recover(&self.last_map_event) = Some(ev.clone());

        let build_id_hex = ev.build_id_hex();
        let build_id_bytes = build_id_hex.as_deref().and_then(parse_build_id_hex);
        if build_id_hex.is_some() {
            self.build_id_events.fetch_add(1, Ordering::Relaxed);
        }

        let matched_pack = build_id_hex.as_deref().and_then(|hex| {
            aot_pack::validate_build_id(hex).ok()?;
            let reg = self.resolve_registry()?;
            match reg.load_pack_zero_epoch(Some(engine), hex) {
                Ok(Some(pack)) => {
                    self.aot_pack_hits.fetch_add(1, Ordering::Relaxed);
                    *lock_or_recover(&self.last_matched_build_id) = Some(hex.to_string());
                    *lock_or_recover(&self.last_matched_load_bias) = Some(ev.load_bias);
                    Some(pack)
                }
                _ => None,
            }
        });

        let mut guard = write_or_recover(&self.mappings);
        let (ref mut map, ref mut total) = *guard;
        if *total >= MAX_TRACKED_ELF_MAPPINGS {
            // Bounded eviction so adversarial guests cannot exhaust host RAM.
            if let Some(&evict_key) = map.keys().next()
                && let Some(removed) = map.remove(&evict_key)
            {
                *total = total.saturating_sub(removed.len());
            }
        }
        let has_pack = matched_pack.is_some();
        let entry = map.entry(ev.mm_pgd).or_default();
        let before = entry.len();
        entry.retain(|m| !(m.text_start == ev.text_start && m.text_len == ev.text_len));
        *total = total.saturating_sub(before - entry.len());
        entry.push(TrackedElfMapping {
            build_id_hex,
            build_id_bytes,
            load_bias: ev.load_bias,
            text_start: ev.text_start,
            text_len: ev.text_len,
            flags: ev.flags,
            matched_pack,
        });
        *total += 1;
        if has_pack {
            self.has_matched_packs_flag.store(true, Ordering::Release);
        }
    }

    pub(super) fn on_unmap(&self, ev: &KwElfNotifyEvent) {
        if ev.event_kind == accel::KW_ELF_EV_MM_EXIT {
            self.mm_exit_events.fetch_add(1, Ordering::Relaxed);
            let removed = {
                let mut guard = write_or_recover(&self.mappings);
                let removed = guard.0.remove(&ev.mm_pgd);
                if let Some(ref v) = removed {
                    guard.1 = guard.1.saturating_sub(v.len());
                }
                Self::refresh_has_matched_packs(&guard.0, &self.has_matched_packs_flag);
                removed
            };
            // Drop per-process `Arc<LoadedAotPack>` references before evaluating eviction so
            // packs no longer pinned by any live process drop to `strong_count == 1` immediately.
            let had_matched_pack = removed
                .as_ref()
                .is_some_and(|v| v.iter().any(|m| m.matched_pack.is_some()));
            drop(removed);
            if had_matched_pack {
                let coord = global_memory_coordinator();
                let pressure = coord.cached_level();
                let profile = coord.profile();
                if (pressure >= PressureLevel::Soft || profile != MemProfile::Standard)
                    && let Some(reg) = self.resolve_registry()
                {
                    let budget = match (profile, pressure) {
                        (_, p) if p >= PressureLevel::Soft => 0,
                        (MemProfile::Tiny256, _) => 0,
                        (MemProfile::Tight512, _) => 8 * 1024 * 1024,
                        _ => 32 * 1024 * 1024,
                    };
                    let _ = reg.evict_unused_packs(budget);
                }
            }
            return;
        }
        self.unmap_events.fetch_add(1, Ordering::Relaxed);
        let req_end = ev.text_start.saturating_add(ev.text_len);
        type InvalidatedAotMapping = (Option<String>, Option<Arc<LoadedAotPack>>, u64, u64);
        let mut invalidated: Vec<InvalidatedAotMapping> = Vec::new();
        {
            let mut guard = write_or_recover(&self.mappings);
            let (ref mut map, ref mut total) = *guard;
            if let Some(entries) = map.get_mut(&ev.mm_pgd) {
                let before = entries.len();
                entries.retain(|m| {
                    let seg_end = m.text_start.saturating_add(m.text_len);
                    let overlaps = ev.text_len > 0 && ev.text_start < seg_end && req_end > m.text_start;
                    if overlaps {
                        let link_va = if (m.flags & accel::KW_ELF_NOTIFY_F_PIE) != 0 {
                            ev.text_start.saturating_sub(m.load_bias)
                        } else {
                            ev.text_start
                        };
                        invalidated.push((
                            m.build_id_hex.clone(),
                            m.matched_pack.clone(),
                            link_va,
                            ev.text_len,
                        ));
                    }
                    !overlaps
                });
                *total = total.saturating_sub(before - entries.len());
                if entries.is_empty() {
                    map.remove(&ev.mm_pgd);
                }
            }
            Self::refresh_has_matched_packs(map, &self.has_matched_packs_flag);
        }
        if !invalidated.is_empty() {
            let reg = self.resolve_registry();
            for (build_id, pack, link_va, len) in invalidated {
                let mut did_invalidate = false;
                if let Some(p) = pack
                    && p.invalidate_va_range(link_va, len)
                {
                    did_invalidate = true;
                }
                if let (Some(r), Some(hex)) = (&reg, build_id.as_deref())
                    && r.invalidate_ro_segment(hex, link_va, len) > 0
                {
                    did_invalidate = true;
                }
                if did_invalidate {
                    self.aot_pack_invalidations.fetch_add(1, Ordering::Relaxed);
                }
            }
        }
    }

    pub(super) fn clear_on_snapshot_restore(&self) {
        let mut guard = write_or_recover(&self.mappings);
        guard.0.clear();
        guard.1 = 0;
        self.has_matched_packs_flag.store(false, Ordering::Release);
    }

    pub(super) fn active_mapping_count(&self) -> usize {
        read_or_recover(&self.mappings).1
    }
}

pub(super) struct VmDaxInner {
    pub(super) planned: Option<(usize, DaxConfig)>,
    pub(super) manager: Option<Arc<DaxWindowManager>>,
    pub(super) blk_files: HashMap<u32, Arc<File>>,
    pub(super) blk_fd_ids: rustc_hash::FxHashMap<u32, DaxFileId>,
}

/// Lazy, backwards-compatible zero-double-cache DAX RO aperture controller bound to `memory 0`.
///
/// The `PROT_NONE` aperture overlay is NOT applied until the guest kernel explicitly invokes
/// `KWACCEL_OP_DAX_INFO` (inside `setup_arch` before `paging_init`) or `KWACCEL_OP_DAX_BIND_BLK`.
/// Older kernels that never query `KWACCEL_CAP_DAX_RO` keep 100% of `memory 0` as normal RW RAM.
pub(super) struct VmDaxState {
    pub(super) aperture_limit: AtomicUsize,
    pub(super) inner: Mutex<VmDaxInner>,
}

impl VmDaxState {
    pub(super) fn new(
        memory_bytes: usize,
        planned: Option<(usize, DaxConfig)>,
        blk_files: HashMap<u32, Arc<File>>,
    ) -> Self {
        Self {
            aperture_limit: AtomicUsize::new(memory_bytes),
            inner: Mutex::new(VmDaxInner {
                planned,
                manager: None,
                blk_files,
                blk_fd_ids: rustc_hash::FxHashMap::default(),
            }),
        }
    }

    #[inline]
    pub(super) fn aperture_limit(&self) -> usize {
        self.aperture_limit.load(Ordering::Acquire)
    }

    pub(super) fn is_planned(&self) -> bool {
        lock_or_recover(&self.inner).planned.is_some()
    }

    pub(super) fn has_blk_file(&self, blk_dev: u32) -> bool {
        lock_or_recover(&self.inner).blk_files.contains_key(&blk_dev)
    }

    pub(super) fn ensure_attached(
        &self,
        memory: &SharedMemory,
        memory_bytes: usize,
    ) -> std::result::Result<Arc<DaxWindowManager>, i32> {
        let mut inner = lock_or_recover(&self.inner);
        if let Some(ref mgr) = inner.manager {
            return Ok(Arc::clone(mgr));
        }
        let Some((dax_base, cfg)) = inner.planned else {
            return Err(-EOPNOTSUPP);
        };
        let end = dax_base
            .checked_add(cfg.aperture_bytes)
            .ok_or(-EINVAL_LINUX)?;
        if end > memory_bytes {
            return Err(-EINVAL_LINUX);
        }
        // SAFETY: `[dax_base, dax_base + cfg.aperture_bytes)` lies strictly inside `memory`
        // (which is owned by `VmState` and declared AFTER `dax` so `DaxWindowManager::drop`
        // restores `PROT_NONE` while `memory` is still live), is page-aligned, and is reserved
        // immediately by guest Linux's `kw_host_ext_setup_early()` -> `memblock_reserve()`.
        let dax_ptr = unsafe {
            memory
                .data()
                .as_ptr()
                .cast::<u8>()
                .cast_mut()
                .add(dax_base)
        };
        let mgr = unsafe { DaxWindowManager::attach_borrowed(dax_ptr, dax_base as u64, cfg) }
            .map_err(|e| e.to_errno())?;
        let mgr = Arc::new(mgr);
        inner.manager = Some(Arc::clone(&mgr));
        self.aperture_limit.store(dax_base, Ordering::Release);
        Ok(mgr)
    }

    pub(super) fn dax_info(&self, memory: &SharedMemory, memory_bytes: usize) -> std::result::Result<KwDaxInfo, i32> {
        let mgr = self.ensure_attached(memory, memory_bytes)?;
        let cfg = mgr.config();
        let flags = if mgr.is_zero_copy() {
            accel::KWDAX_F_ZERO_COPY
        } else {
            0
        };
        Ok(KwDaxInfo {
            base_addr: mgr.guest_base(),
            aperture_bytes: cfg.aperture_bytes as u64,
            slot_bytes: cfg.slot_bytes as u32,
            page_size: dax_ro::os_page_size() as u32,
            flags,
            reserved: 0,
        })
    }

    pub(super) fn bind_blk(
        &self,
        memory: &SharedMemory,
        memory_bytes: usize,
        blk_dev: u32,
    ) -> std::result::Result<(u32, u64), i32> {
        let mgr = self.ensure_attached(memory, memory_bytes)?;
        let mut inner = lock_or_recover(&self.inner);
        if let Some(&fd_id) = inner.blk_fd_ids.get(&blk_dev) {
            return Ok((fd_id, 0));
        }
        let file = inner
            .blk_files
            .get(&blk_dev)
            .cloned()
            .ok_or(-ENODEV)?;
        let fd_id = mgr.register_file(file).map_err(|e| e.to_errno())?;
        inner.blk_fd_ids.insert(blk_dev, fd_id);
        Ok((fd_id, 0))
    }

    pub(super) fn map(
        &self,
        fd_id: u32,
        slot: u32,
        file_off: u64,
        len: u32,
    ) -> std::result::Result<(u32, u64), i32> {
        let mgr = lock_or_recover(&self.inner)
            .manager
            .clone()
            .ok_or(-EOPNOTSUPP)?;
        let info = if slot == accel::KWDAX_SLOT_AUTO {
            mgr.map_or_get(fd_id, file_off, len as usize)
        } else {
            mgr.map_slot_at(slot as usize, fd_id, file_off, len as usize)
        }
        .map_err(|e| e.to_errno())?;
        Ok((info.slot_idx as u32, info.guest_addr))
    }

    pub(super) fn unmap(&self, slot: u32) -> std::result::Result<(), i32> {
        let mgr = lock_or_recover(&self.inner)
            .manager
            .clone()
            .ok_or(-EOPNOTSUPP)?;
        mgr.evict_slot(slot as usize).map_err(|e| e.to_errno())?;
        Ok(())
    }

    pub(super) fn on_snapshot_restore(&self, memory_bytes: usize) {
        let mut inner = lock_or_recover(&self.inner);
        inner.blk_fd_ids.clear();
        // Drop any old manager so mapped slots return to PROT_NONE cleanly; guest restore
        // notifiers will re-bind via KWACCEL_OP_DAX_INFO / KWACCEL_OP_DAX_BIND_BLK.
        inner.manager = None;
        self.aperture_limit.store(memory_bytes, Ordering::Release);
    }

    pub(super) fn snapshot_stats(&self) -> (bool, Option<DaxStatsSnapshot>, usize) {
        let inner = lock_or_recover(&self.inner);
        let active = inner.manager.is_some();
        let stats = inner.manager.as_ref().map(|m| m.stats());
        let bound = inner.blk_fd_ids.len();
        (active, stats, bound)
    }
}

/// Point-in-time telemetry snapshot for `KWACCEL_CAP_IO_RING | KWACCEL_CAP_ELF_BUILDID |
/// KWACCEL_CAP_DAX_RO` host extensions on a live [`VmInstance`].
#[allow(dead_code)]
#[derive(Clone, Debug)]
pub(crate) struct HostExtStatsSnapshot {
    pub capabilities: u64,
    pub io_ring_registered_count: usize,
    pub io_ring_kicks: u64,
    pub io_ring_irqs_raised: u64,
    pub io_ring_blk: IoRingBlockStats,
    pub io_ring_vsock: Option<IoRingVsockStats>,
    pub io_ring_net_drained: u64,
    pub elf_map_events: u64,
    pub elf_unmap_events: u64,
    pub elf_mm_exit_events: u64,
    pub elf_build_id_events: u64,
    pub elf_aot_pack_hits: u64,
    pub elf_aot_pack_invalidations: u64,
    pub aot_live_slots_installed: u64,
    pub aot_live_calls: u64,
    pub aot_live_returns: u64,
    pub aot_live_bailouts: u64,
    pub intrinsic_slots_installed: u64,
    pub intrinsic_calls: u64,
    pub intrinsic_returns: u64,
    pub intrinsic_bailouts: u64,
    pub elf_active_mappings: usize,
    pub elf_last_map_event: Option<KwElfNotifyEvent>,
    pub elf_last_matched_build_id: Option<String>,
    pub elf_last_matched_load_bias: Option<u64>,
    pub dax_active: bool,
    pub dax_stats: Option<DaxStatsSnapshot>,
    pub dax_bound_blks: usize,
    pub stack_switch_mode: StackSwitchMode,
    pub single_store_cont_active: bool,
    pub sync_task_async_calls: u64,
}

