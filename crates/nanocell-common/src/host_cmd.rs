//! Shared host-command bridge traits and UTF-8-safe bounded output capture.

use std::future::Future;
use std::pin::Pin;
use std::sync::{Arc, Mutex, MutexGuard};

/// Default maximum bytes captured per output stream (stdout / stderr).
pub const DEFAULT_MAX_OUTPUT_BYTES: usize = 256 * 1024;

#[derive(Debug, Clone)]
pub struct HostCommandRequest {
    pub command: String,
    pub args: Vec<String>,
    pub env: Vec<(String, String)>,
    pub cwd: String,
    pub stdin: Vec<u8>,
}

#[derive(Debug, Clone)]
pub struct HostCommandResponse {
    pub exit_code: i32,
    pub stdout: Vec<u8>,
    pub stderr: Vec<u8>,
}

pub type HostCommandFuture = Pin<Box<dyn Future<Output = Option<HostCommandResponse>> + Send>>;
pub type HostCommandHandler = Arc<dyn Fn(HostCommandRequest) -> HostCommandFuture + Send + Sync>;

/// Streaming chunk callback invoked as stdout/stderr bytes arrive.
pub type OutputChunkCallback = Arc<dyn Fn(&[u8]) + Send + Sync>;

fn lock_or_recover<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|e| e.into_inner())
}

/// Align a byte cut point so multi-byte UTF-8 characters (CJK / Emoji) are never split.
pub fn align_utf8_boundary(bytes: &[u8], max_len: usize) -> usize {
    if max_len >= bytes.len() {
        return bytes.len();
    }
    let mut end = max_len;
    // Back up past any UTF-8 continuation bytes (0b10xx_xxxx)
    while end > 0 && (bytes[end] & 0b1100_0000) == 0b1000_0000 {
        end -= 1;
    }
    end
}

struct CaptureInner {
    buf: Vec<u8>,
    max_bytes: usize,
    truncated: bool,
    on_chunk: Option<OutputChunkCallback>,
}

/// Bounded UTF-8-safe output capture for top-level stdout/stderr (matching `HostByteSink`).
#[derive(Clone)]
pub struct BoundedCapture {
    inner: Arc<Mutex<CaptureInner>>,
}

impl BoundedCapture {
    pub fn new(max_bytes: usize, on_chunk: Option<OutputChunkCallback>) -> Self {
        Self {
            inner: Arc::new(Mutex::new(CaptureInner {
                buf: Vec::new(),
                max_bytes,
                truncated: false,
                on_chunk,
            })),
        }
    }

    pub fn push(&self, data: &[u8]) {
        if data.is_empty() {
            return;
        }
        let cb = {
            let mut g = lock_or_recover(&self.inner);
            if g.truncated {
                if g.on_chunk.is_none() {
                    return;
                }
            } else if g.buf.len() < g.max_bytes {
                let remaining = g.max_bytes - g.buf.len();
                if data.len() <= remaining {
                    g.buf.extend_from_slice(data);
                } else {
                    let cut = align_utf8_boundary(data, remaining);
                    g.buf.extend_from_slice(&data[..cut]);
                    g.truncated = true;
                }
            } else {
                g.truncated = true;
            }
            g.on_chunk.clone()
        };
        if let Some(f) = cb {
            f(data);
        }
    }

    /// Take ownership of the captured bytes without cloning (zero-copy handoff to N-API external buffer).
    pub fn take_bytes(&self) -> (Vec<u8>, bool) {
        let mut g = lock_or_recover(&self.inner);
        (std::mem::take(&mut g.buf), g.truncated)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bounded_capture_preserves_utf8_boundaries() {
        // "你好" = 6 bytes (3 + 3); capping at 5 bytes must keep only "你" (3 bytes).
        let cap = BoundedCapture::new(5, None);
        cap.push("你好".as_bytes());
        let (bytes, truncated) = cap.take_bytes();
        assert!(truncated);
        assert_eq!(std::str::from_utf8(&bytes).unwrap(), "你");

        // Emoji "🚀" = 4 bytes; cap at 4 keeps whole emoji cleanly.
        let cap4 = BoundedCapture::new(4, None);
        cap4.push("🚀x".as_bytes());
        let (b4, t4) = cap4.take_bytes();
        assert!(t4);
        assert_eq!(std::str::from_utf8(&b4).unwrap(), "🚀");
    }
}
