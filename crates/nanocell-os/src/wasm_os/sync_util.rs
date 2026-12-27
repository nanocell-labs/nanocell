//! Panic-free synchronization, bounded queues, worker permits, and CSPRNG helpers
//! shared across the `wasm-os` backend.

use std::cell::UnsafeCell;
use std::collections::VecDeque;
use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::path::Path;
use std::sync::atomic::{AtomicU8, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, RwLock, RwLockReadGuard, RwLockWriteGuard};
use std::time::{Duration, Instant};

use sha2::{Digest, Sha256};

/// Acquire a mutex guard, recovering cleanly if a previous holder panicked.
pub(crate) fn lock_or_recover<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|e| e.into_inner())
}

/// Acquire an `RwLock` read guard, recovering cleanly if poisoned.
pub(crate) fn read_or_recover<T>(rw: &RwLock<T>) -> RwLockReadGuard<'_, T> {
    rw.read().unwrap_or_else(|e| e.into_inner())
}

/// Acquire an `RwLock` write guard, recovering cleanly if poisoned.
pub(crate) fn write_or_recover<T>(rw: &RwLock<T>) -> RwLockWriteGuard<'_, T> {
    rw.write().unwrap_or_else(|e| e.into_inner())
}

/// Wait on a `Condvar` without panicking on poison.
pub(crate) fn condvar_wait<'a, T>(cv: &Condvar, guard: MutexGuard<'a, T>) -> MutexGuard<'a, T> {
    cv.wait(guard).unwrap_or_else(|e| e.into_inner())
}

/// Wait on a `Condvar` with a timeout without panicking on poison.
pub(crate) fn condvar_wait_timeout<'a, T>(
    cv: &Condvar,
    guard: MutexGuard<'a, T>,
    dur: Duration,
) -> (MutexGuard<'a, T>, bool) {
    match cv.wait_timeout(guard, dur) {
        Ok((g, res)) => (g, res.timed_out()),
        Err(e) => {
            let (g, res) = e.into_inner();
            (g, res.timed_out())
        }
    }
}

/// Fill `dst` with cryptographically strong random bytes from the OS CSPRNG.
/// Returns an error if the OS entropy source fails (never falls back to a weak PRNG).
pub(crate) fn fill_random_strict(dst: &mut [u8]) -> std::io::Result<()> {
    getrandom::fill(dst).map_err(|e| std::io::Error::other(format!("OS CSPRNG unavailable: {e}")))
}

/// Fill `dst` with best-effort random bytes for non-security uses (temp filenames,
/// non-cryptographic IDs, TCP ISS fallback), falling back to an atomic time-mixed
/// PRNG if the OS entropy source transiently fails.
pub(crate) fn fill_random_best_effort(dst: &mut [u8]) {
    if getrandom::fill(dst).is_ok() {
        return;
    }
    static COUNTER: AtomicUsize = AtomicUsize::new(1);
    let mut state = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0x9e37_79b9_7f4a_7c15)
        ^ (COUNTER.fetch_add(1, Ordering::Relaxed) as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    for chunk in dst.chunks_mut(8) {
        state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        let bytes = z.to_le_bytes();
        chunk.copy_from_slice(&bytes[..chunk.len()]);
    }
}

/// Bounded concurrency counter whose permits stay live until the worker exits.
#[derive(Default)]
pub(crate) struct Workers(AtomicUsize);

impl Workers {
    pub(crate) fn acquire(self: &Arc<Self>, limit: usize) -> Option<WorkerPermit> {
        let mut cur = self.0.load(Ordering::Acquire);
        loop {
            if cur >= limit {
                return None;
            }
            match self
                .0
                .compare_exchange_weak(cur, cur + 1, Ordering::AcqRel, Ordering::Acquire)
            {
                Ok(_) => return Some(WorkerPermit(Arc::clone(self))),
                Err(actual) => cur = actual,
            }
        }
    }

    pub(crate) fn wait_zero(&self, timeout: Duration) {
        let deadline = Instant::now() + timeout;
        while self.0.load(Ordering::Acquire) > 0 && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(5));
        }
    }
}

pub(crate) struct WorkerPermit(Arc<Workers>);

impl Drop for WorkerPermit {
    fn drop(&mut self) {
        self.0.0.fetch_sub(1, Ordering::Release);
    }
}

/// Bounded packet/frame queue preventing runaway host memory growth if the guest stalls.
#[derive(Default)]
pub(crate) struct FrameQueue {
    frames: VecDeque<Vec<u8>>,
    bytes: usize,
}

impl FrameQueue {
    const MAX_FRAMES: usize = 512;
    const MAX_BYTES: usize = 2 << 20;
    const ORDERED_CTRL_FRAME_SLACK: usize = 128;
    const ORDERED_CTRL_BYTE_SLACK: usize = 16 * 1024;

    pub(crate) fn can_push(&self, len: usize) -> bool {
        self.frames.len() < Self::MAX_FRAMES && len <= Self::MAX_BYTES.saturating_sub(self.bytes)
    }

    pub(crate) fn push(&mut self, frame: Vec<u8>) -> bool {
        if !self.can_push(frame.len()) {
            return false;
        }
        self.bytes += frame.len();
        self.frames.push_back(frame);
        true
    }

    /// Enqueue a small stream-ordered control frame (such as `OP_SHUTDOWN`) behind
    /// pending data frames so it cannot overtake earlier `OP_RW` payloads even when
    /// the data queue is at its regular cap.
    pub(crate) fn push_ordered_ctrl(&mut self, frame: Vec<u8>) -> bool {
        let max_frames = Self::MAX_FRAMES + Self::ORDERED_CTRL_FRAME_SLACK;
        let max_bytes = Self::MAX_BYTES + Self::ORDERED_CTRL_BYTE_SLACK;
        if self.frames.len() >= max_frames || frame.len() > max_bytes.saturating_sub(self.bytes) {
            return false;
        }
        self.bytes += frame.len();
        self.frames.push_back(frame);
        true
    }

    pub(crate) fn front(&self) -> Option<&Vec<u8>> {
        self.frames.front()
    }

    pub(crate) fn pop_front(&mut self) -> Option<Vec<u8>> {
        let frame = self.frames.pop_front()?;
        self.bytes = self.bytes.saturating_sub(frame.len());
        Some(frame)
    }

    pub(crate) fn clear(&mut self) {
        self.frames.clear();
        self.bytes = 0;
    }
}

// ---------------------------------------------------------------------------
// Shared Guest SharedMemory Atomic Copy Helpers
// ---------------------------------------------------------------------------

/// View a Wasmtime `SharedMemory::data()` (`&[UnsafeCell<u8>]`) slice as `&[AtomicU8]`.
///
/// Both `UnsafeCell<u8>` and `AtomicU8` are `#[repr(transparent)]` wrappers around `u8` with
/// identical size and alignment (1).
#[inline]
pub(crate) fn shared_mem_as_atomic_u8(slice: &[UnsafeCell<u8>]) -> &[AtomicU8] {
    // SAFETY: `UnsafeCell<u8>` and `AtomicU8` have identical layout (size 1, align 1), and
    // concurrent accesses to Wasm `SharedMemory` are synchronized via atomic operations.
    unsafe { std::slice::from_raw_parts(slice.as_ptr().cast::<AtomicU8>(), slice.len()) }
}

#[inline]
pub(crate) fn atomic_copy_from_guest(src: &[AtomicU8], dst: &mut [u8]) {
    debug_assert_eq!(src.len(), dst.len());
    let len = dst.len();
    let src_base = src.as_ptr();
    let dst_base = dst.as_mut_ptr();
    let mut off = 0usize;

    #[cfg(target_has_atomic = "64")]
    {
        while off < len && !(src_base as usize + off).is_multiple_of(8) {
            dst[off] = src[off].load(Ordering::Relaxed);
            off += 1;
        }
        while len - off >= 32 {
            for k in 0..4 {
                let p = off + k * 8;
                // SAFETY: `p + 8 <= len` and `src_base + p` is 8-byte aligned.
                unsafe {
                    let sptr = src_base.add(p).cast::<u64>().cast_mut();
                    let word = AtomicU64::from_ptr(sptr).load(Ordering::Relaxed);
                    std::ptr::write_unaligned(dst_base.add(p).cast::<u64>(), word);
                }
            }
            off += 32;
        }
        while len - off >= 8 {
            // SAFETY: `off + 8 <= len` and `src_base + off` is 8-byte aligned.
            unsafe {
                let sptr = src_base.add(off).cast::<u64>().cast_mut();
                let word = AtomicU64::from_ptr(sptr).load(Ordering::Relaxed);
                std::ptr::write_unaligned(dst_base.add(off).cast::<u64>(), word);
            }
            off += 8;
        }
    }

    while off < len && !(src_base as usize + off).is_multiple_of(4) {
        dst[off] = src[off].load(Ordering::Relaxed);
        off += 1;
    }
    while len - off >= 4 {
        // SAFETY: `off + 4 <= len` and `src_base + off` is 4-byte aligned.
        unsafe {
            let sptr = src_base.add(off).cast::<u32>().cast_mut();
            let word = AtomicU32::from_ptr(sptr).load(Ordering::Relaxed);
            std::ptr::write_unaligned(dst_base.add(off).cast::<u32>(), word);
        }
        off += 4;
    }
    while off < len {
        dst[off] = src[off].load(Ordering::Relaxed);
        off += 1;
    }
}

#[inline]
pub(crate) fn atomic_copy_to_guest(dst: &[AtomicU8], src: &[u8]) {
    debug_assert_eq!(dst.len(), src.len());
    let len = src.len();
    let dst_base = dst.as_ptr();
    let src_base = src.as_ptr();
    let mut off = 0usize;

    #[cfg(target_has_atomic = "64")]
    {
        while off < len && !(dst_base as usize + off).is_multiple_of(8) {
            dst[off].store(src[off], Ordering::Relaxed);
            off += 1;
        }
        while len - off >= 32 {
            for k in 0..4 {
                let p = off + k * 8;
                // SAFETY: `p + 8 <= len` and `dst_base + p` is 8-byte aligned.
                unsafe {
                    let word = std::ptr::read_unaligned(src_base.add(p).cast::<u64>());
                    let dptr = dst_base.add(p).cast::<u64>().cast_mut();
                    AtomicU64::from_ptr(dptr).store(word, Ordering::Relaxed);
                }
            }
            off += 32;
        }
        while len - off >= 8 {
            // SAFETY: `off + 8 <= len` and `dst_base + off` is 8-byte aligned.
            unsafe {
                let word = std::ptr::read_unaligned(src_base.add(off).cast::<u64>());
                let dptr = dst_base.add(off).cast::<u64>().cast_mut();
                AtomicU64::from_ptr(dptr).store(word, Ordering::Relaxed);
            }
            off += 8;
        }
    }

    while off < len && !(dst_base as usize + off).is_multiple_of(4) {
        dst[off].store(src[off], Ordering::Relaxed);
        off += 1;
    }
    while len - off >= 4 {
        // SAFETY: `off + 4 <= len` and `dst_base + off` is 4-byte aligned.
        unsafe {
            let word = std::ptr::read_unaligned(src_base.add(off).cast::<u32>());
            let dptr = dst_base.add(off).cast::<u32>().cast_mut();
            AtomicU32::from_ptr(dptr).store(word, Ordering::Relaxed);
        }
        off += 4;
    }
    while off < len {
        dst[off].store(src[off], Ordering::Relaxed);
        off += 1;
    }
}

#[inline]
pub(crate) fn atomic_zero_guest(dst: &[AtomicU8]) {
    let len = dst.len();
    let dst_base = dst.as_ptr();
    let mut off = 0usize;

    #[cfg(target_has_atomic = "64")]
    {
        while off < len && !(dst_base as usize + off).is_multiple_of(8) {
            dst[off].store(0, Ordering::Relaxed);
            off += 1;
        }
        while len - off >= 32 {
            for k in 0..4 {
                let p = off + k * 8;
                // SAFETY: `p + 8 <= len` and `dst_base + p` is 8-byte aligned.
                unsafe {
                    let dptr = dst_base.add(p).cast::<u64>().cast_mut();
                    AtomicU64::from_ptr(dptr).store(0, Ordering::Relaxed);
                }
            }
            off += 32;
        }
        while len - off >= 8 {
            // SAFETY: `off + 8 <= len` and `dst_base + off` is 8-byte aligned.
            unsafe {
                let dptr = dst_base.add(off).cast::<u64>().cast_mut();
                AtomicU64::from_ptr(dptr).store(0, Ordering::Relaxed);
            }
            off += 8;
        }
    }

    while off < len && !(dst_base as usize + off).is_multiple_of(4) {
        dst[off].store(0, Ordering::Relaxed);
        off += 1;
    }
    while len - off >= 4 {
        // SAFETY: `off + 4 <= len` and `dst_base + off` is 4-byte aligned.
        unsafe {
            let dptr = dst_base.add(off).cast::<u32>().cast_mut();
            AtomicU32::from_ptr(dptr).store(0, Ordering::Relaxed);
        }
        off += 4;
    }
    while off < len {
        dst[off].store(0, Ordering::Relaxed);
        off += 1;
    }
}

// ---------------------------------------------------------------------------
// Shared Private Atomic File I/O, Hex/SHA-256, & Background QoS Helpers
// ---------------------------------------------------------------------------

/// Check whether `path` exists as a private regular non-symlink file owned by the current UID
/// with `mode & 0o077 == 0` on Unix.
pub(crate) fn verify_private_regular_file(path: &Path) -> std::io::Result<bool> {
    let meta = match fs::symlink_metadata(path) {
        Ok(m) => m,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(false),
        Err(e) => return Err(e),
    };
    if meta.file_type().is_symlink() || !meta.is_file() {
        return Ok(false);
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::{MetadataExt, PermissionsExt};
        // SAFETY: `libc::geteuid` is an infallible POSIX syscall with no preconditions.
        let euid = unsafe { libc::geteuid() };
        if meta.uid() != euid || (meta.permissions().mode() & 0o077) != 0 {
            return Ok(false);
        }
    }
    Ok(true)
}

/// Open `path` read-only with `O_NOFOLLOW` and verify it is a regular file owned by the current
/// effective UID with no group/other permission bits (`mode & 0o077 == 0` on Unix).
pub(crate) fn open_private_read_file(path: &Path) -> std::io::Result<File> {
    let mut opts = OpenOptions::new();
    opts.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.custom_flags(libc::O_NOFOLLOW);
    }
    let file = opts.open(path)?;
    let meta = file.metadata()?;
    if !meta.is_file() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::PermissionDenied,
            "path is not a regular file",
        ));
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::{MetadataExt, PermissionsExt};
        // SAFETY: `libc::geteuid` is an infallible POSIX syscall with no preconditions.
        let euid = unsafe { libc::geteuid() };
        if meta.uid() != euid || (meta.permissions().mode() & 0o077) != 0 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::PermissionDenied,
                "file owner or permissions are not private",
            ));
        }
    }
    Ok(file)
}

/// Create a `0o600` (on Unix) sibling temporary file in `dest`'s parent directory,
/// ensuring parent directories exist.
pub(crate) fn create_private_tempfile_for(dest: &Path) -> std::io::Result<tempfile::NamedTempFile> {
    let parent = dest
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    fs::create_dir_all(parent)?;
    let tmp = tempfile::Builder::new()
        .prefix(".nc-tmp-")
        .tempfile_in(parent)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = tmp
            .as_file()
            .set_permissions(fs::Permissions::from_mode(0o600));
    }
    Ok(tmp)
}

/// Atomically publish an immutable content-addressed temp file to `dest`.
///
/// On Windows, renaming over an existing mapped/open read-only file returns `PermissionDenied`
/// or `AlreadyExists`; when `existing_ok(dest)` returns `true`, the temp file is cleaned up
/// and publication succeeds. On Unix, also best-effort `sync_all()`s the parent directory when
/// `sync_parent_dir` is true.
pub(crate) fn persist_immutable_if(
    tmp: tempfile::NamedTempFile,
    dest: &Path,
    sync_parent_dir: bool,
    existing_ok: impl FnOnce(&Path) -> bool,
) -> std::io::Result<()> {
    match tmp.persist(dest) {
        Ok(_) => {
            #[cfg(unix)]
            if sync_parent_dir {
                let parent = dest
                    .parent()
                    .filter(|p| !p.as_os_str().is_empty())
                    .unwrap_or_else(|| Path::new("."));
                if let Ok(dir) = File::open(parent) {
                    let _ = dir.sync_all();
                }
            }
            #[cfg(not(unix))]
            let _ = sync_parent_dir;
            Ok(())
        }
        Err(e) => {
            if matches!(
                e.error.kind(),
                std::io::ErrorKind::AlreadyExists | std::io::ErrorKind::PermissionDenied
            ) && existing_ok(dest)
            {
                Ok(())
            } else {
                Err(e.error)
            }
        }
    }
}

/// Atomically persist `bytes` to `path` via a `0o600` sibling `tempfile::NamedTempFile` + rename.
/// Set `sync_data = true` when durability across crashes is required.
pub(crate) fn write_atomic_private(
    path: &Path,
    bytes: &[u8],
    sync_data: bool,
) -> std::io::Result<()> {
    let mut tmp = create_private_tempfile_for(path)?;
    tmp.write_all(bytes)?;
    tmp.flush()?;
    if sync_data {
        let _ = tmp.as_file().sync_data();
    }
    tmp.persist(path).map(|_| ()).map_err(|e| e.error)
}

/// Like [`write_atomic_private`], but safe for concurrent publication of immutable
/// content-addressed artifacts (e.g. `.cwasm`) on Windows where replacing an already-mapped
/// file returns `PermissionDenied`/`AlreadyExists`.
pub(crate) fn write_atomic_immutable_private(
    path: &Path,
    bytes: &[u8],
    sync_data: bool,
) -> std::io::Result<()> {
    let mut tmp = create_private_tempfile_for(path)?;
    tmp.write_all(bytes)?;
    tmp.flush()?;
    if sync_data {
        let _ = tmp.as_file().sync_data();
    }
    persist_immutable_if(tmp, path, false, |p| {
        verify_private_regular_file(p).unwrap_or(false)
    })
}

/// Encode `bytes` as lowercase hex.
pub(crate) fn bytes_to_hex(bytes: &[u8]) -> String {
    const LUT: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(LUT[(b >> 4) as usize] as char);
        out.push(LUT[(b & 0x0f) as usize] as char);
    }
    out
}

/// Compute lowercase hex SHA-256 of `bytes`.
pub(crate) fn sha256_hex(bytes: &[u8]) -> String {
    let digest: [u8; 32] = Sha256::digest(bytes).into();
    bytes_to_hex(&digest)
}

/// Decode a 64-character lowercase/uppercase hexadecimal SHA-256 string into `[u8; 32]`.
pub(crate) fn hex_decode_32(hex: &str) -> Option<[u8; 32]> {
    let raw = hex.as_bytes();
    if raw.len() != 64 {
        return None;
    }
    let nibble = |c: u8| match c {
        b'0'..=b'9' => Some(c - b'0'),
        b'a'..=b'f' => Some(c - b'a' + 10),
        b'A'..=b'F' => Some(c - b'A' + 10),
        _ => None,
    };
    let mut out = [0u8; 32];
    for (i, slot) in out.iter_mut().enumerate() {
        *slot = (nibble(raw[i * 2])? << 4) | nibble(raw[i * 2 + 1])?;
    }
    Some(out)
}

/// Overlay a read-only sparse `.raw` image FD onto `[dst_ptr, dst_ptr + memory_bytes)` via
/// `mmap(MAP_PRIVATE | MAP_FIXED)` for `< 0.15 ms` zero-copy OS CoW restore on Unix.
///
/// # Safety
/// - `dst_ptr` must be the page-aligned base of an existing valid Wasm linear memory mapping
///   of at least `memory_bytes` bytes.
/// - No other thread may concurrently read or write `[dst_ptr, dst_ptr + memory_bytes)`.
#[cfg(unix)]
pub(crate) unsafe fn mmap_private_fixed_file(
    file: &File,
    dst_ptr: *mut u8,
    memory_bytes: usize,
) -> std::io::Result<()> {
    use std::os::unix::io::AsRawFd;

    // SAFETY: `sysconf(_SC_PAGESIZE)` has no preconditions.
    let page_size = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    if page_size <= 0 {
        return Err(std::io::Error::other(
            "failed to query host page size for CoW mmap",
        ));
    }
    let page = page_size as usize;
    if dst_ptr.is_null()
        || !(dst_ptr as usize).is_multiple_of(page)
        || memory_bytes == 0
        || !memory_bytes.is_multiple_of(page)
    {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            format!(
                "CoW mmap requires non-null page-aligned target (ptr={dst_ptr:p}, len={memory_bytes}, page={page})"
            ),
        ));
    }

    // SAFETY: Caller guarantees exclusive access to `[dst_ptr, dst_ptr + memory_bytes)` and
    // `file` is a valid open read-only FD of length >= `memory_bytes`.
    let mapped = unsafe {
        libc::mmap(
            dst_ptr as *mut libc::c_void,
            memory_bytes,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_PRIVATE | libc::MAP_FIXED,
            file.as_raw_fd(),
            0,
        )
    };
    if mapped == libc::MAP_FAILED || mapped != dst_ptr as *mut libc::c_void {
        return Err(std::io::Error::last_os_error());
    }
    Ok(())
}

/// Hint the OS scheduler to run the calling background compilation thread at utility/efficiency
/// priority (E-cores on Apple Silicon) so interactive vCPU P-cores stay uncontended.
pub(crate) fn set_utility_qos_self() {
    #[cfg(target_os = "macos")]
    {
        // `QOS_CLASS_UTILITY = 0x11` from `<sys/qos.h>` (steers onto Apple Silicon E-cores
        // without XNU background-priority starvation).
        const QOS_CLASS_UTILITY: u32 = 0x11;
        unsafe extern "C" {
            fn pthread_set_qos_class_self_np(qos_class: u32, relative_priority: i32) -> i32;
        }
        // SAFETY: Best-effort thread-local QoS hint with no preconditions.
        unsafe {
            let _ = pthread_set_qos_class_self_np(QOS_CLASS_UTILITY, 0);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frame_queue_enforces_frame_and_byte_caps() {
        let mut q = FrameQueue::default();
        assert!(q.can_push(1024));
        assert!(!q.push(vec![0u8; FrameQueue::MAX_BYTES + 1]));
        for _ in 0..FrameQueue::MAX_FRAMES {
            assert!(q.push(vec![1u8; 4]));
        }
        assert!(!q.push(vec![1u8; 4]));
        assert_eq!(q.pop_front().unwrap().len(), 4);
        assert!(q.push(vec![2u8; 4]));
        q.clear();
        assert!(q.front().is_none());
        assert!(q.push(vec![3u8; FrameQueue::MAX_BYTES]));
    }

    #[test]
    fn workers_enforce_limit_and_release_on_drop() {
        let w = Arc::new(Workers::default());
        let p1 = w.acquire(2).unwrap();
        let p2 = w.acquire(2).unwrap();
        assert!(w.acquire(2).is_none());
        drop(p1);
        let p3 = w.acquire(2).unwrap();
        drop(p2);
        drop(p3);
        w.wait_zero(Duration::from_millis(100));
    }
}
