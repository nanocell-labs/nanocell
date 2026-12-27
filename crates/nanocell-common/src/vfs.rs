//! Shared synchronous VFS handle alias used across L1 (`nanocell-engine`), L2 (`nanocell-os`),
//! and `nanocell-core`.

use std::sync::Arc;

use nanocell_vfs::{Vfs, VfsRwLock};

/// Shared synchronous VFS handle backed by [`VfsRwLock`], supporting both backwards-compatible
/// exclusive `.lock()` (write lock) and concurrent `.read()` (shared read lock).
pub type SharedVfs = Arc<VfsRwLock<Box<dyn Vfs>>>;

/// Wrap a boxed [`Vfs`] in a [`SharedVfs`] (`Arc<VfsRwLock<Box<dyn Vfs>>>`).
pub fn new_shared_vfs(vfs: Box<dyn Vfs>) -> SharedVfs {
    Arc::new(VfsRwLock::new(vfs))
}
