//! Subprocess execution client speaking `unkernel`'s `kwtty` binary protocol over
//! virtio-vsock port `1022`, with real-time stdout/stderr streaming, bounded capture,
//! and responsive timeout / abort cancellation.

use std::collections::BTreeMap;
use std::io;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use nanocell_common::{OutputChunkCallback, align_utf8_boundary};
use wasmtime::{Result, bail, format_err};

use crate::wasm_os::sync_util::fill_random_best_effort;
use crate::wasm_os::vsock::{
    KwttyReadOutcome, VsockHost, VsockStream, WriteInterruptibleOutcome,
};

pub(crate) const TTY_PORT: u32 = 1022;
const TTY_VERSION: u16 = 1;
/// Max payload per `FRAME_DATA` frame (65,532 + 4-byte header = 64 KiB, <= `TTY_MAX_PAYLOAD`).
const TTY_MAX_WRITE: usize = 65_532;
const TTY_MAX_PAYLOAD: usize = 65_535;
const OPENED_SIZE: usize = 14;
/// Maximum raw shell script size accepted by the persistent warm shell fast path.
pub(crate) const WARM_SHELL_MAX_SCRIPT_BYTES: usize = 32 * 1024;
/// Environment variable controlling the persistent warm shell fast path (`1`/default = enabled;
/// `0`/`false`/`off`/`no` = disabled, forcing fresh `kwtty` exec per command).
pub(crate) const ENV_WARM_SHELL: &str = "NANOCELL_OS_WARM_SHELL";

const FRAME_OPEN: u8 = 1;
const FRAME_DATA: u8 = 2;
const FRAME_EXIT: u8 = 4;
const FRAME_ERROR: u8 = 5;
const FRAME_SIGNAL: u8 = 6;
const FRAME_STDIN_EOF: u8 = 7;
const FRAME_STDERR: u8 = 8;

/// Options for executing a guest process via `kwtty`.
pub(crate) struct KwttyExecOptions {
    pub program: String,
    pub args: Vec<String>,
    pub cwd: Option<String>,
    pub user: Option<String>,
    pub env: BTreeMap<String, String>,
    pub stdin: Option<Vec<u8>>,
    pub timeout_ms: Option<u64>,
    pub max_output_bytes: usize,
    pub capture_output: bool,
    pub abort_flag: Option<Arc<AtomicBool>>,
    pub on_stdout_chunk: Option<OutputChunkCallback>,
    pub on_stderr_chunk: Option<OutputChunkCallback>,
}

impl KwttyExecOptions {
    pub(crate) fn simple(
        program: impl Into<String>,
        args: impl IntoIterator<Item = impl Into<String>>,
    ) -> Self {
        Self {
            program: program.into(),
            args: args.into_iter().map(Into::into).collect(),
            cwd: None,
            user: None,
            env: BTreeMap::new(),
            stdin: None,
            timeout_ms: Some(30_000),
            max_output_bytes: 256 * 1024,
            capture_output: true,
            abort_flag: None,
            on_stdout_chunk: None,
            on_stderr_chunk: None,
        }
    }
}

/// Captured output and termination metadata from a `kwtty` execution.
#[derive(Debug, Clone)]
pub(crate) struct KwttyExecResult {
    pub stdout: Vec<u8>,
    pub stderr: Vec<u8>,
    pub stdout_truncated: bool,
    pub stderr_truncated: bool,
    pub exit_code: Option<i32>,
    pub signal: Option<i32>,
    pub timed_out: bool,
    pub aborted: bool,
}

impl KwttyExecResult {
    pub(crate) fn stdout_lossy(&self) -> String {
        String::from_utf8_lossy(&self.stdout).into_owned()
    }

    pub(crate) fn stderr_lossy(&self) -> String {
        String::from_utf8_lossy(&self.stderr).into_owned()
    }
}

pub(crate) fn encode_frame(ftype: u8, flags: u8, payload: &[u8]) -> Result<Vec<u8>> {
    if payload.len() > TTY_MAX_PAYLOAD {
        bail!(
            "kwtty frame payload {} exceeds {}",
            payload.len(),
            TTY_MAX_PAYLOAD
        );
    }
    let mut out = Vec::with_capacity(4 + payload.len());
    out.push(ftype);
    out.push(flags);
    out.extend_from_slice(&(payload.len() as u16).to_le_bytes());
    out.extend_from_slice(payload);
    Ok(out)
}

fn push_opt(buf: &mut Vec<u8>, tag: u8, value: &[u8]) -> Result<()> {
    if value.len() > TTY_MAX_PAYLOAD {
        bail!("kwtty option {tag} value too large ({} bytes)", value.len());
    }
    buf.push(tag);
    buf.extend_from_slice(&(value.len() as u16).to_le_bytes());
    buf.extend_from_slice(value);
    Ok(())
}

fn encode_open_payload(
    program: &str,
    args: &[String],
    cwd: Option<&str>,
    user: Option<&str>,
    env: &BTreeMap<String, String>,
) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(128);
    out.extend_from_slice(&TTY_VERSION.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes()); // rows
    out.extend_from_slice(&0u16.to_le_bytes()); // cols
    out.extend_from_slice(&0u16.to_le_bytes()); // xpixel
    out.extend_from_slice(&0u16.to_le_bytes()); // ypixel

    for (k, v) in env {
        if k.is_empty() || k.contains('=') || k.contains('\0') || v.contains('\0') {
            bail!("kwtty invalid env entry {k:?}");
        }
        let kv = format!("{k}={v}");
        push_opt(&mut out, 2, kv.as_bytes())?;
    }
    if program.is_empty() || program.contains('\0') {
        bail!("kwtty invalid program {program:?}");
    }
    push_opt(&mut out, 131, program.as_bytes())?;
    for a in args {
        if a.contains('\0') {
            bail!("kwtty argument contains NUL");
        }
        push_opt(&mut out, 131, a.as_bytes())?;
    }
    if let Some(dir) = cwd {
        if dir.is_empty() || dir.contains('\0') {
            bail!("kwtty invalid cwd {dir:?}");
        }
        push_opt(&mut out, 132, dir.as_bytes())?;
    }
    // pipes = true (separate stdout/stderr, non-PTY)
    push_opt(&mut out, 133, &[])?;

    let u = match user {
        Some(u) => {
            if u.is_empty()
                || u.len() > 64
                || u.contains('\0')
                || u.contains(':')
                || u.contains('\n')
            {
                bail!("kwtty invalid user {u:?}");
            }
            u
        }
        None => "",
    };
    let user_tag = if u.is_empty() || u == "root" || u == "0" {
        7
    } else {
        7 | 128
    };
    push_opt(&mut out, user_tag, u.as_bytes())?;

    if out.len() > TTY_MAX_PAYLOAD {
        bail!("kwtty OPEN payload too large ({} bytes)", out.len());
    }
    Ok(out)
}

fn sanitize_error_msg(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes)
        .chars()
        .map(|c| {
            if c.is_control() && c != '\t' && c != '\n' {
                '?'
            } else {
                c
            }
        })
        .collect()
}

fn is_aborted(flag: Option<&Arc<AtomicBool>>) -> bool {
    flag.is_some_and(|f| f.load(Ordering::Relaxed))
}

/// Single-threaded UTF-8-boundary-safe bounded output capture (avoids per-chunk `Arc<Mutex>`
/// locking on the hot `kwtty` RX path while matching `BoundedCapture` truncation semantics).
struct LocalBoundedCapture {
    buf: Vec<u8>,
    max_bytes: usize,
    truncated: bool,
}

impl LocalBoundedCapture {
    fn new(max_bytes: usize) -> Self {
        Self {
            buf: Vec::new(),
            max_bytes,
            truncated: false,
        }
    }

    #[inline]
    fn push(&mut self, data: &[u8]) {
        if data.is_empty() || self.truncated {
            return;
        }
        if self.buf.len() < self.max_bytes {
            let remaining = self.max_bytes - self.buf.len();
            if data.len() <= remaining {
                self.buf.extend_from_slice(data);
            } else {
                let cut = align_utf8_boundary(data, remaining);
                self.buf.extend_from_slice(&data[..cut]);
                self.truncated = true;
            }
        } else {
            self.truncated = true;
        }
    }

    fn into_bytes(self) -> (Vec<u8>, bool) {
        (self.buf, self.truncated)
    }
}

/// Encode `stdin` into 64 KiB-aligned `FRAME_DATA` frames followed by `FRAME_STDIN_EOF` in a
/// single contiguous allocation (zero per-4 KiB allocations and zero redundant `stdin.clone()`).
fn encode_stdin_frames_with_eof(stdin: &[u8]) -> Vec<u8> {
    let num_chunks = stdin.len().div_ceil(TTY_MAX_WRITE);
    let mut out = Vec::with_capacity(stdin.len() + num_chunks * 4 + 4);
    for chunk in stdin.chunks(TTY_MAX_WRITE) {
        out.push(FRAME_DATA);
        out.push(0);
        out.extend_from_slice(&(chunk.len() as u16).to_le_bytes());
        out.extend_from_slice(chunk);
    }
    out.extend_from_slice(&[FRAME_STDIN_EOF, 0, 0, 0]);
    out
}

/// Encode raw bytes into `FRAME_DATA` frames without a trailing `FRAME_STDIN_EOF`.
fn encode_data_frames(data: &[u8]) -> Vec<u8> {
    if data.is_empty() {
        return Vec::new();
    }
    let num_chunks = data.len().div_ceil(TTY_MAX_WRITE);
    let mut out = Vec::with_capacity(data.len() + num_chunks * 4);
    for chunk in data.chunks(TTY_MAX_WRITE) {
        out.push(FRAME_DATA);
        out.push(0);
        out.extend_from_slice(&(chunk.len() as u16).to_le_bytes());
        out.extend_from_slice(chunk);
    }
    out
}

pub(crate) fn warm_shell_enabled_with_value(raw: Option<&str>) -> bool {
    let Some(val) = raw else {
        return true;
    };
    !matches!(
        val.trim().to_ascii_lowercase().as_str(),
        "0" | "false" | "off" | "no"
    )
}

pub(crate) fn warm_shell_enabled_from_env() -> bool {
    warm_shell_enabled_with_value(std::env::var(ENV_WARM_SHELL).ok().as_deref())
}

#[cfg(test)]
#[allow(dead_code)]
enum ReadFrameOutcome {
    Frame(u8, u8, Vec<u8>),
    TimedOut { mid_frame: bool },
    Aborted { mid_frame: bool },
}

pub(crate) enum ReadFrameIntoOutcome {
    Frame(u8, u8),
    TimedOut { mid_frame: bool },
    Aborted { mid_frame: bool },
}

pub(crate) fn read_frame_into_interruptible(
    stream: &VsockStream,
    payload: &mut Vec<u8>,
    deadline: Option<Instant>,
    abort_flag: Option<&Arc<AtomicBool>>,
) -> io::Result<ReadFrameIntoOutcome> {
    read_frame_into_interruptible_burst(stream, payload, deadline, abort_flag, false)
}

pub(crate) fn read_frame_into_interruptible_burst(
    stream: &VsockStream,
    payload: &mut Vec<u8>,
    deadline: Option<Instant>,
    abort_flag: Option<&Arc<AtomicBool>>,
    burst_hint: bool,
) -> io::Result<ReadFrameIntoOutcome> {
    match stream.read_frame_kwtty_interruptible_burst(
        payload,
        deadline,
        abort_flag,
        false,
        burst_hint,
    )? {
        KwttyReadOutcome::Frame(ftype, flags) => Ok(ReadFrameIntoOutcome::Frame(ftype, flags)),
        KwttyReadOutcome::TxCreditAvailable => unreachable!("wake_on_tx_credit is false"),
        KwttyReadOutcome::TimedOut { mid_frame } => {
            Ok(ReadFrameIntoOutcome::TimedOut { mid_frame })
        }
        KwttyReadOutcome::Aborted { mid_frame } => Ok(ReadFrameIntoOutcome::Aborted { mid_frame }),
    }
}

#[cfg(test)]
fn read_frame_interruptible(
    stream: &VsockStream,
    deadline: Option<Instant>,
    abort_flag: Option<&Arc<AtomicBool>>,
) -> io::Result<ReadFrameOutcome> {
    let mut payload = Vec::new();
    match read_frame_into_interruptible(stream, &mut payload, deadline, abort_flag)? {
        ReadFrameIntoOutcome::Frame(ftype, flags) => {
            Ok(ReadFrameOutcome::Frame(ftype, flags, payload))
        }
        ReadFrameIntoOutcome::TimedOut { mid_frame } => {
            Ok(ReadFrameOutcome::TimedOut { mid_frame })
        }
        ReadFrameIntoOutcome::Aborted { mid_frame } => {
            Ok(ReadFrameOutcome::Aborted { mid_frame })
        }
    }
}

enum HandshakeOutcome<T> {
    Ready(T),
    TimedOut,
    Aborted,
}

enum OpenedOutcome {
    Ready,
    TimedOut,
    Aborted,
}

fn connect_kwtty_retry(
    vsock: &Arc<VsockHost>,
    deadline: Option<Instant>,
    abort_flag: Option<&Arc<AtomicBool>>,
) -> Result<HandshakeOutcome<VsockStream>> {
    let connect_limit = deadline.unwrap_or_else(|| Instant::now() + Duration::from_secs(30));
    let mut backoff_ms = 1u64;
    loop {
        if is_aborted(abort_flag) {
            return Ok(HandshakeOutcome::Aborted);
        }
        let now = Instant::now();
        if now >= connect_limit {
            if deadline.is_some() {
                return Ok(HandshakeOutcome::TimedOut);
            }
            bail!("kwtty: timed out waiting for guest terminal server on vsock port {TTY_PORT}");
        }
        let remaining = connect_limit - now;
        match vsock.connect_interruptible(TTY_PORT, remaining, abort_flag) {
            Ok(stream) => return Ok(HandshakeOutcome::Ready(stream)),
            Err(e) if e.kind() == io::ErrorKind::Interrupted => {
                return Ok(HandshakeOutcome::Aborted);
            }
            Err(e) if e.kind() == io::ErrorKind::TimedOut => {
                if deadline.is_some() {
                    return Ok(HandshakeOutcome::TimedOut);
                }
                bail!("kwtty: timed out waiting for guest terminal server on vsock port {TTY_PORT}");
            }
            Err(e) if e.kind() == io::ErrorKind::ConnectionRefused => {
                let sleep_for = Duration::from_millis(backoff_ms)
                    .min(connect_limit.saturating_duration_since(Instant::now()));
                backoff_ms = (backoff_ms * 2).min(15);
                if sleep_for.is_zero() {
                    if deadline.is_some() {
                        return Ok(HandshakeOutcome::TimedOut);
                    }
                    bail!(
                        "kwtty: timed out waiting for guest terminal server on vsock port {TTY_PORT}"
                    );
                }
                std::thread::sleep(sleep_for);
            }
            Err(e) => return Err(format_err!("kwtty connect failed: {e}")),
        }
    }
}

fn read_opened(
    stream: &VsockStream,
    payload: &mut Vec<u8>,
    deadline: Option<Instant>,
    abort_flag: Option<&Arc<AtomicBool>>,
) -> Result<OpenedOutcome> {
    loop {
        match read_frame_into_interruptible(stream, payload, deadline, abort_flag)
            .map_err(|e| format_err!("kwtty failed reading OPENED: {e}"))?
        {
            ReadFrameIntoOutcome::Frame(FRAME_OPEN, _) => {
                if payload.len() < OPENED_SIZE {
                    bail!("kwtty short OPENED frame ({} bytes)", payload.len());
                }
                let ver = u16::from_le_bytes([payload[0], payload[1]]);
                if ver != TTY_VERSION {
                    bail!("kwtty unsupported version {ver}");
                }
                return Ok(OpenedOutcome::Ready);
            }
            ReadFrameIntoOutcome::Frame(FRAME_ERROR, _) => {
                bail!("kwtty: {}", sanitize_error_msg(payload));
            }
            ReadFrameIntoOutcome::Frame(ftype, flags) => {
                if ftype == FRAME_DATA
                    || ftype == FRAME_STDERR
                    || ftype == FRAME_EXIT
                    || (flags & 1) != 0
                {
                    bail!("kwtty unexpected frame {ftype} before OPENED");
                }
            }
            ReadFrameIntoOutcome::TimedOut { .. } => {
                return Ok(OpenedOutcome::TimedOut);
            }
            ReadFrameIntoOutcome::Aborted { .. } => {
                return Ok(OpenedOutcome::Aborted);
            }
        }
    }
}

fn cancelled_result(timed_out: bool, aborted: bool) -> KwttyExecResult {
    KwttyExecResult {
        stdout: Vec::new(),
        stderr: Vec::new(),
        stdout_truncated: false,
        stderr_truncated: false,
        exit_code: Some(if aborted { 130 } else { 124 }),
        signal: Some(9),
        timed_out,
        aborted,
    }
}

fn signal_kill_and_reset(stream: &VsockStream, rx_mid_frame: bool, tx_dirty: bool) {
    if tx_dirty {
        // A partial frame was left on the TX stream; sending FRAME_SIGNAL would be
        // misinterpreted as payload bytes, so reset the stream directly.
        stream.reset();
        return;
    }
    if let Ok(kill) = encode_frame(FRAME_SIGNAL, 1, b"KILL") {
        let deadline = Instant::now() + Duration::from_millis(150);
        let _ = stream.write_all_deadline(&kill, Some(deadline));
    }
    if rx_mid_frame {
        // The RX stream stopped mid-frame, so draining via frame parsing could
        // misinterpret arbitrary payload bytes as FRAME_EXIT.
        stream.reset();
        return;
    }
    // Wait briefly for the guest process to tear down cleanly before resetting the vsock stream.
    let grace = Instant::now() + Duration::from_millis(250);
    let mut drain_buf = Vec::new();
    while Instant::now() < grace {
        match read_frame_into_interruptible(stream, &mut drain_buf, Some(grace), None) {
            Ok(ReadFrameIntoOutcome::Frame(FRAME_EXIT, _)) => {
                stream.close();
                return;
            }
            Ok(ReadFrameIntoOutcome::Frame(_, _)) => continue,
            _ => break,
        }
    }
    stream.reset();
}

/// Run a command inside the guest Linux VM over `kwtty` pipes (`stdout` + `stderr` separated).
pub(crate) fn exec_subprocess(
    vsock: &Arc<VsockHost>,
    opts: &KwttyExecOptions,
) -> Result<KwttyExecResult> {
    if opts.program.is_empty() {
        bail!("kwtty: exec requires a non-empty program name");
    }
    let deadline = match opts.timeout_ms {
        Some(ms) if ms > 0 => Some(
            Instant::now()
                .checked_add(Duration::from_millis(ms))
                .ok_or_else(|| format_err!("kwtty: timeout_ms is out of range"))?,
        ),
        _ => None,
    };

    if is_aborted(opts.abort_flag.as_ref()) {
        return Ok(cancelled_result(false, true));
    }

    // Validate and encode the OPEN frame before dialing vsock so invalid arguments never
    // open a throwaway connection.
    let open_payload = encode_open_payload(
        &opts.program,
        &opts.args,
        opts.cwd.as_deref(),
        opts.user.as_deref(),
        &opts.env,
    )?;
    let open_frame = encode_frame(FRAME_OPEN, 0, &open_payload)?;

    let stream = match connect_kwtty_retry(vsock, deadline, opts.abort_flag.as_ref())? {
        HandshakeOutcome::Ready(s) => s,
        HandshakeOutcome::TimedOut => return Ok(cancelled_result(true, false)),
        HandshakeOutcome::Aborted => return Ok(cancelled_result(false, true)),
    };

    let open_dl = deadline.unwrap_or_else(|| Instant::now() + Duration::from_secs(30));
    match stream.write_all_interruptible(&open_frame, Some(open_dl), opts.abort_flag.as_ref()) {
        Ok(WriteInterruptibleOutcome::Completed) => {}
        Ok(WriteInterruptibleOutcome::Interrupted { .. }) => {
            stream.reset();
            return Ok(cancelled_result(false, true));
        }
        Ok(WriteInterruptibleOutcome::TimedOut { .. }) => {
            stream.reset();
            if deadline.is_some() {
                return Ok(cancelled_result(true, false));
            }
            bail!("kwtty write OPEN timed out");
        }
        Err(e) => {
            stream.reset();
            return Err(format_err!("kwtty write OPEN failed: {e}"));
        }
    }

    let mut frame_buf = Vec::with_capacity(16_384);
    match read_opened(&stream, &mut frame_buf, Some(open_dl), opts.abort_flag.as_ref()) {
        Ok(OpenedOutcome::Ready) => {}
        Ok(OpenedOutcome::TimedOut) => {
            stream.reset();
            if deadline.is_some() {
                return Ok(cancelled_result(true, false));
            }
            bail!("kwtty: timed out waiting for OPENED handshake");
        }
        Ok(OpenedOutcome::Aborted) => {
            stream.reset();
            return Ok(cancelled_result(false, true));
        }
        Err(e) => {
            stream.reset();
            return Err(e);
        }
    }

    // Single-threaded interleaved TX/RX for `stdin` (zero OS thread spawn/join overhead!):
    // - No stdin: send 4-byte `FRAME_STDIN_EOF` inline.
    // - Non-empty stdin: pack all 64 KiB `FRAME_DATA` chunks + `FRAME_STDIN_EOF` into one
    //   contiguous buffer, flush the initial prefix non-blockingly under ONE lock + ONE IRQ,
    //   and flush any remaining tail inline whenever peer TX credit arrives during RX draining.
    let mut tx_buf: Vec<u8> = Vec::new();
    let mut tx_pos: usize = 0;
    let mut tx_closed = false;
    let mut tx_queue_full = false;
    let stdin_slice = opts.stdin.as_deref().filter(|b| !b.is_empty());
    if let Some(stdin_bytes) = stdin_slice {
        tx_buf = encode_stdin_frames_with_eof(stdin_bytes);
        match stream.try_write_prefix_nonblocking(&tx_buf) {
            Ok(out) => {
                tx_pos = out.queued;
                tx_queue_full = out.queue_full;
            }
            Err(_) => {
                // Guest closed stdin early; keep draining RX.
                tx_closed = true;
            }
        }
    } else {
        const STDIN_EOF_FRAME: [u8; 4] = [FRAME_STDIN_EOF, 0, 0, 0];
        match stream.write_all_interruptible(&STDIN_EOF_FRAME, deadline, opts.abort_flag.as_ref()) {
            Ok(WriteInterruptibleOutcome::Completed) => {}
            Ok(WriteInterruptibleOutcome::Interrupted { written }) => {
                signal_kill_and_reset(&stream, false, written > 0 && written < STDIN_EOF_FRAME.len());
                return Ok(cancelled_result(false, true));
            }
            Ok(WriteInterruptibleOutcome::TimedOut { written }) => {
                signal_kill_and_reset(&stream, false, written > 0 && written < STDIN_EOF_FRAME.len());
                return Ok(cancelled_result(true, false));
            }
            Err(_) => {
                // Guest may have already exited and closed stdin before reading EOF; keep draining RX.
            }
        }
        tx_closed = true;
    }

    let capture_cap = if opts.capture_output {
        opts.max_output_bytes
    } else {
        0
    };
    let mut stdout_cap = LocalBoundedCapture::new(capture_cap);
    let mut stderr_cap = LocalBoundedCapture::new(capture_cap);
    let mut exit_code = None;
    let mut signal = None;
    let mut timed_out = false;
    let mut aborted = false;
    let mut loop_err: Option<wasmtime::Error> = None;
    let mut rx_burst_active = stdin_slice.is_some();

    loop {
        let tx_pending = !tx_closed && tx_pos < tx_buf.len();
        if tx_pending {
            match stream.try_write_prefix_nonblocking(&tx_buf[tx_pos..]) {
                Ok(out) => {
                    tx_queue_full = out.queue_full;
                    if out.queued > 0 {
                        tx_pos += out.queued;
                        rx_burst_active = true;
                        if !tx_queue_full {
                            continue;
                        }
                    }
                }
                Err(_) => {
                    tx_closed = true;
                    tx_queue_full = false;
                }
            }
        }
        let wake_on_tx_credit = !tx_closed && tx_pos < tx_buf.len() && !tx_queue_full;
        // When `to_guest` is saturated, bound the RX wait slice so we retry TX promptly once
        // the guest drains packets without busy-spinning.
        let read_deadline = if tx_queue_full {
            let retry_at = Instant::now() + Duration::from_millis(2);
            Some(deadline.map_or(retry_at, |dl| dl.min(retry_at)))
        } else {
            deadline
        };
        match stream.read_frame_kwtty_interruptible_burst(
            &mut frame_buf,
            read_deadline,
            opts.abort_flag.as_ref(),
            wake_on_tx_credit,
            rx_burst_active,
        ) {
            Ok(KwttyReadOutcome::TxCreditAvailable) => {
                rx_burst_active = true;
                continue;
            }
            Ok(KwttyReadOutcome::TimedOut { mid_frame: false })
                if tx_queue_full && deadline.is_none_or(|dl| Instant::now() < dl) =>
            {
                tx_queue_full = false;
                rx_burst_active = false;
                continue;
            }
            Ok(KwttyReadOutcome::Frame(ftype, flags)) => match ftype {
                FRAME_DATA => {
                    rx_burst_active = !frame_buf.is_empty();
                    if !frame_buf.is_empty() {
                        if let Some(cb) = &opts.on_stdout_chunk {
                            cb(&frame_buf);
                        }
                        if opts.capture_output {
                            stdout_cap.push(&frame_buf);
                        }
                    }
                }
                FRAME_STDERR => {
                    rx_burst_active = !frame_buf.is_empty();
                    if !frame_buf.is_empty() {
                        if let Some(cb) = &opts.on_stderr_chunk {
                            cb(&frame_buf);
                        }
                        if opts.capture_output {
                            stderr_cap.push(&frame_buf);
                        }
                    }
                }
                FRAME_OPEN => {
                    stream.reset();
                    loop_err = Some(format_err!(
                        "kwtty protocol error: unexpected duplicate OPENED frame"
                    ));
                    break;
                }
                FRAME_EXIT => {
                    if frame_buf.len() < 3 || frame_buf[0] > 1 {
                        stream.reset();
                        loop_err = Some(format_err!(
                            "kwtty protocol error: malformed EXIT frame"
                        ));
                        break;
                    }
                    match frame_buf[0] {
                        0 => exit_code = Some(i32::from(frame_buf[1])),
                        1 => signal = Some(i32::from(frame_buf[1])),
                        _ => unreachable!(),
                    }
                    break;
                }
                FRAME_ERROR => {
                    stream.close();
                    loop_err = Some(format_err!("kwtty: {}", sanitize_error_msg(&frame_buf)));
                    break;
                }
                _ => {
                    if (flags & 1) != 0 {
                        stream.reset();
                        loop_err = Some(format_err!("kwtty unknown critical frame {ftype}"));
                        break;
                    }
                }
            },
            Ok(KwttyReadOutcome::TimedOut { mid_frame }) => {
                timed_out = true;
                exit_code = Some(124);
                signal = Some(9);
                let tx_dirty = !tx_closed && tx_pos > 0 && tx_pos < tx_buf.len();
                signal_kill_and_reset(&stream, mid_frame, tx_dirty);
                break;
            }
            Ok(KwttyReadOutcome::Aborted { mid_frame }) => {
                aborted = true;
                exit_code = Some(130);
                signal = Some(9);
                let tx_dirty = !tx_closed && tx_pos > 0 && tx_pos < tx_buf.len();
                signal_kill_and_reset(&stream, mid_frame, tx_dirty);
                break;
            }
            Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => {
                stream.reset();
                loop_err = Some(format_err!(
                    "kwtty: unexpected EOF before receiving EXIT frame"
                ));
                break;
            }
            Err(e) => {
                stream.reset();
                loop_err = Some(format_err!("kwtty read error: {e}"));
                break;
            }
        }
    }

    if loop_err.is_none() && !timed_out && !aborted {
        stream.close();
    }
    if let Some(err) = loop_err {
        return Err(err);
    }

    let (stdout, stdout_truncated) = stdout_cap.into_bytes();
    let (stderr, stderr_truncated) = stderr_cap.into_bytes();

    Ok(KwttyExecResult {
        stdout,
        stderr,
        stdout_truncated,
        stderr_truncated,
        exit_code,
        signal,
        timed_out,
        aborted,
    })
}

// =============================================================================
// Persistent Warm Shell Fast Path (`OsCommand::Shell`)
// =============================================================================

fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    let first = *needle.first()?;
    if needle.len() > haystack.len() {
        return None;
    }
    let last_start = haystack.len() - needle.len();
    let mut i = 0usize;
    while i <= last_start {
        let rel = haystack[i..=last_start].iter().position(|&b| b == first)?;
        let pos = i + rel;
        if &haystack[pos..pos + needle.len()] == needle {
            return Some(pos);
        }
        i = pos + 1;
    }
    None
}

fn push_posix_single_quoted(out: &mut String, s: &str) {
    out.push('\'');
    for ch in s.chars() {
        if ch == '\'' {
            out.push_str("'\\''");
        } else {
            out.push(ch);
        }
    }
    out.push('\'');
}

/// Build an isolated subshell invocation for the persistent warm shell worker:
/// - Runs inside `( ... ) </dev/null` so `cwd`, `exit`, `set -e`, shell vars, functions,
///   traps, `umask`, and `exec` NEVER leak into the parent warm shell (which stays parked at
///   `/` so guest 9P `drop_caches` can evict 100% of `/work` dentries).
/// - Wraps the user script in `eval ' <quoted>'` so syntax errors (unclosed quotes/parens)
///   terminate only the subshell and NEVER desynchronize the parent warm shell parser.
/// - Emits distinct random-nonce sentinels on BOTH `stdout` (fd 1, carrying `$?`) AND `stderr`
///   (fd 2) via shell-builtin `echo` (zero external `printf` fork+exec!) so the host drains both
///   independent `kwtty` pipes with zero stdout/stderr merging and zero cross-command leakage.
fn build_warm_shell_command(cwd: &str, script: &str, nonce: &str) -> String {
    let mut out = String::with_capacity(script.len() + cwd.len() + 192);
    out.push_str("( if cd ");
    push_posix_single_quoted(&mut out, cwd);
    out.push_str(" 2>/dev/null; then eval ");
    // Leading space inside the single-quoted argument guarantees `eval` never interprets a
    // leading `-` as an option flag while preserving POSIX shell grammar identically.
    out.push('\'');
    out.push(' ');
    for ch in script.chars() {
        if ch == '\'' {
            out.push_str("'\\''");
        } else {
            out.push(ch);
        }
    }
    out.push_str("'; else echo '\x1f__NC_CDERR_");
    out.push_str(nonce);
    out.push_str("__\x1f'; fi ) </dev/null\necho '\x1f__NC_OUT_");
    out.push_str(nonce);
    out.push_str("__:'\"$?\"'\x1f'\necho '\x1f__NC_ERR_");
    out.push_str(nonce);
    out.push_str("__\x1f' >&2\n");
    out
}

/// Options for executing a single command through [`WarmShellSession`].
pub(crate) struct WarmShellExecOpts<'a> {
    pub timeout_ms: Option<u64>,
    pub max_output_bytes: usize,
    pub capture_output: bool,
    pub abort_flag: Option<&'a Arc<AtomicBool>>,
}

/// Result of attempting to spawn a [`WarmShellSession`].
pub(crate) enum WarmShellSpawnOutcome {
    Ready(WarmShellSession),
    TimedOut,
    Aborted,
}

/// Outcome of executing a command inside a [`WarmShellSession`].
pub(crate) enum WarmShellOutcome {
    /// Command completed and the warm shell remains synchronized and reusable.
    Completed(KwttyExecResult),
    /// Guest `cd <cwd>` failed; warm shell remains synchronized, caller should fall back to
    /// fresh `exec_subprocess` to produce the exact `kwtty: chdir` error.
    CwdFailed,
    /// Command timed out, was aborted, or killed the warm shell itself; caller must drop this
    /// session (next eligible call transparently respawns a fresh warm shell).
    Broken(KwttyExecResult),
    /// Transport/protocol failure before completion; caller should drop this session and fall
    /// back to fresh `exec_subprocess`.
    TransportErr,
}

/// Persistent warm `/bin/sh` (or `/bin/bash`) process attached via a dedicated `kwtty` `PIPES`
/// session (separate stdout & stderr pipes, parked at `/` between commands).
pub(crate) struct WarmShellSession {
    stream: VsockStream,
    shell_path: String,
    base_env: BTreeMap<String, String>,
    frame_buf: Vec<u8>,
    seq: u64,
    closed_or_broken: bool,
}

impl Drop for WarmShellSession {
    fn drop(&mut self) {
        if !self.closed_or_broken {
            self.stream.close();
        }
    }
}

impl WarmShellSession {
    pub(crate) fn spawn(
        vsock: &Arc<VsockHost>,
        shell_path: &str,
        base_env: BTreeMap<String, String>,
        deadline: Option<Instant>,
        abort_flag: Option<&Arc<AtomicBool>>,
    ) -> Result<WarmShellSpawnOutcome> {
        if is_aborted(abort_flag) {
            return Ok(WarmShellSpawnOutcome::Aborted);
        }
        let open_payload = encode_open_payload(shell_path, &[], Some("/"), None, &base_env)?;
        let open_frame = encode_frame(FRAME_OPEN, 0, &open_payload)?;
        let stream = match connect_kwtty_retry(vsock, deadline, abort_flag)? {
            HandshakeOutcome::Ready(s) => s,
            HandshakeOutcome::TimedOut => return Ok(WarmShellSpawnOutcome::TimedOut),
            HandshakeOutcome::Aborted => return Ok(WarmShellSpawnOutcome::Aborted),
        };
        let open_dl = deadline.unwrap_or_else(|| Instant::now() + Duration::from_secs(30));
        match stream.write_all_interruptible(&open_frame, Some(open_dl), abort_flag) {
            Ok(WriteInterruptibleOutcome::Completed) => {}
            Ok(WriteInterruptibleOutcome::Interrupted { .. }) => {
                stream.reset();
                return Ok(WarmShellSpawnOutcome::Aborted);
            }
            Ok(WriteInterruptibleOutcome::TimedOut { .. }) => {
                stream.reset();
                if deadline.is_some() {
                    return Ok(WarmShellSpawnOutcome::TimedOut);
                }
                bail!("kwtty warm shell write OPEN timed out");
            }
            Err(e) => {
                stream.reset();
                return Err(format_err!("kwtty warm shell write OPEN failed: {e}"));
            }
        }
        let mut frame_buf = Vec::with_capacity(16_384);
        match read_opened(&stream, &mut frame_buf, Some(open_dl), abort_flag) {
            Ok(OpenedOutcome::Ready) => Ok(WarmShellSpawnOutcome::Ready(Self {
                stream,
                shell_path: shell_path.to_string(),
                base_env,
                frame_buf,
                seq: 0,
                closed_or_broken: false,
            })),
            Ok(OpenedOutcome::TimedOut) => {
                stream.reset();
                if deadline.is_some() {
                    return Ok(WarmShellSpawnOutcome::TimedOut);
                }
                bail!("kwtty warm shell timed out waiting for OPENED");
            }
            Ok(OpenedOutcome::Aborted) => {
                stream.reset();
                Ok(WarmShellSpawnOutcome::Aborted)
            }
            Err(e) => {
                stream.reset();
                Err(e)
            }
        }
    }

    pub(crate) fn matches(&self, shell_path: &str, env: &BTreeMap<String, String>) -> bool {
        !self.closed_or_broken
            && self.shell_path == shell_path
            && self.base_env == *env
            && !self.stream.is_peer_closed()
    }

    fn next_nonce(&mut self) -> String {
        self.seq = self.seq.wrapping_add(1);
        let mut rnd = [0u8; 8];
        fill_random_best_effort(&mut rnd);
        let v = u64::from_le_bytes(rnd);
        format!("{v:016x}{:08x}", self.seq)
    }

    pub(crate) fn exec(
        &mut self,
        script: &str,
        cwd: &str,
        opts: WarmShellExecOpts<'_>,
    ) -> WarmShellOutcome {
        let deadline = match opts.timeout_ms {
            Some(ms) if ms > 0 => match Instant::now().checked_add(Duration::from_millis(ms)) {
                Some(dl) => Some(dl),
                None => {
                    return WarmShellOutcome::TransportErr;
                }
            },
            _ => None,
        };
        if is_aborted(opts.abort_flag) {
            return WarmShellOutcome::Completed(cancelled_result(false, true));
        }

        let nonce = self.next_nonce();
        let cmd = build_warm_shell_command(cwd, script, &nonce);
        let framed = encode_data_frames(cmd.as_bytes());

        match self
            .stream
            .write_all_interruptible(&framed, deadline, opts.abort_flag)
        {
            Ok(WriteInterruptibleOutcome::Completed) => {}
            Ok(WriteInterruptibleOutcome::Interrupted { written }) => {
                self.closed_or_broken = true;
                signal_kill_and_reset(&self.stream, false, written > 0 && written < framed.len());
                return WarmShellOutcome::Broken(cancelled_result(false, true));
            }
            Ok(WriteInterruptibleOutcome::TimedOut { written }) => {
                self.closed_or_broken = true;
                signal_kill_and_reset(&self.stream, false, written > 0 && written < framed.len());
                return WarmShellOutcome::Broken(cancelled_result(true, false));
            }
            Err(_) => {
                self.closed_or_broken = true;
                self.stream.reset();
                return WarmShellOutcome::TransportErr;
            }
        }

        let out_prefix = format!("\x1f__NC_OUT_{nonce}__:").into_bytes();
        let cderr_marker = format!("\x1f__NC_CDERR_{nonce}__\x1f\n").into_bytes();
        let err_marker = format!("\x1f__NC_ERR_{nonce}__\x1f\n").into_bytes();
        let max_out_pat = out_prefix.len().max(cderr_marker.len());

        let capture_cap = if opts.capture_output {
            opts.max_output_bytes
        } else {
            0
        };
        let mut stdout_cap = LocalBoundedCapture::new(capture_cap);
        let mut stderr_cap = LocalBoundedCapture::new(capture_cap);
        let mut out_pending: Vec<u8> = Vec::new();
        let mut err_pending: Vec<u8> = Vec::new();
        let mut emitted_any_out = false;
        let mut saw_cderr = false;
        let mut out_done = false;
        let mut err_done = false;
        let mut parsed_exit_code: Option<i32> = None;
        let mut rx_burst_active = false;

        while !(out_done && err_done) {
            match read_frame_into_interruptible_burst(
                &self.stream,
                &mut self.frame_buf,
                deadline,
                opts.abort_flag,
                rx_burst_active,
            ) {
                Ok(ReadFrameIntoOutcome::Frame(ftype, flags)) => match ftype {
                    FRAME_DATA => {
                        rx_burst_active = !self.frame_buf.is_empty();
                        if out_done || self.frame_buf.is_empty() {
                            continue;
                        }
                        if out_pending.is_empty() && !self.frame_buf.contains(&0x1f) {
                            if opts.capture_output {
                                stdout_cap.push(&self.frame_buf);
                            }
                            emitted_any_out = true;
                            continue;
                        }
                        out_pending.extend_from_slice(&self.frame_buf);
                        if let Some(pos) = find_subslice(&out_pending, &out_prefix) {
                            let after_prefix = pos + out_prefix.len();
                            if let Some(end_rel) =
                                find_subslice(&out_pending[after_prefix..], b"\x1f\n")
                            {
                                let before = &out_pending[..pos];
                                if !emitted_any_out && before == cderr_marker.as_slice() {
                                    saw_cderr = true;
                                } else if !before.is_empty() {
                                    if opts.capture_output {
                                        stdout_cap.push(before);
                                    }
                                    emitted_any_out = true;
                                }
                                let code_bytes = &out_pending[after_prefix..after_prefix + end_rel];
                                parsed_exit_code = std::str::from_utf8(code_bytes)
                                    .ok()
                                    .and_then(|s| s.parse::<i32>().ok());
                                out_done = true;
                                out_pending.clear();
                            } else if pos > 0
                                && (emitted_any_out || out_pending[..pos] != cderr_marker[..])
                            {
                                if opts.capture_output {
                                    stdout_cap.push(&out_pending[..pos]);
                                }
                                emitted_any_out = true;
                                out_pending.drain(..pos);
                            }
                        } else {
                            let scan_start = out_pending.len().saturating_sub(max_out_pat);
                            let mut keep_from = out_pending.len();
                            for i in scan_start..out_pending.len() {
                                if out_pending[i] == 0x1f {
                                    let tail = &out_pending[i..];
                                    let matches_out = out_prefix.starts_with(tail);
                                    let matches_cderr =
                                        !emitted_any_out && i == 0 && cderr_marker.starts_with(tail);
                                    if matches_out || matches_cderr {
                                        keep_from = i;
                                        break;
                                    }
                                }
                            }
                            if keep_from > 0 {
                                if opts.capture_output {
                                    stdout_cap.push(&out_pending[..keep_from]);
                                }
                                emitted_any_out = true;
                                out_pending.drain(..keep_from);
                            }
                        }
                    }
                    FRAME_STDERR => {
                        if err_done || self.frame_buf.is_empty() {
                            continue;
                        }
                        if err_pending.is_empty() && !self.frame_buf.contains(&0x1f) {
                            if opts.capture_output {
                                stderr_cap.push(&self.frame_buf);
                            }
                            continue;
                        }
                        err_pending.extend_from_slice(&self.frame_buf);
                        if let Some(pos) = find_subslice(&err_pending, &err_marker) {
                            if pos > 0 && opts.capture_output {
                                stderr_cap.push(&err_pending[..pos]);
                            }
                            err_done = true;
                            err_pending.clear();
                        } else {
                            let scan_start = err_pending.len().saturating_sub(err_marker.len());
                            let mut keep_from = err_pending.len();
                            for i in scan_start..err_pending.len() {
                                if err_pending[i] == 0x1f && err_marker.starts_with(&err_pending[i..])
                                {
                                    keep_from = i;
                                    break;
                                }
                            }
                            if keep_from > 0 {
                                if opts.capture_output {
                                    stderr_cap.push(&err_pending[..keep_from]);
                                }
                                err_pending.drain(..keep_from);
                            }
                        }
                    }
                    FRAME_EXIT => {
                        self.closed_or_broken = true;
                        self.stream.close();
                        if !out_pending.is_empty() && opts.capture_output {
                            stdout_cap.push(&out_pending);
                        }
                        if !err_pending.is_empty() && opts.capture_output {
                            stderr_cap.push(&err_pending);
                        }
                        let (mut exit_code, mut signal) = (None, None);
                        if self.frame_buf.len() >= 3 && self.frame_buf[0] <= 1 {
                            match self.frame_buf[0] {
                                0 => exit_code = Some(i32::from(self.frame_buf[1])),
                                1 => signal = Some(i32::from(self.frame_buf[1])),
                                _ => {}
                            }
                        }
                        let (stdout, stdout_truncated) = stdout_cap.into_bytes();
                        let (stderr, stderr_truncated) = stderr_cap.into_bytes();
                        return WarmShellOutcome::Broken(KwttyExecResult {
                            stdout,
                            stderr,
                            stdout_truncated,
                            stderr_truncated,
                            exit_code,
                            signal,
                            timed_out: false,
                            aborted: false,
                        });
                    }
                    FRAME_ERROR => {
                        self.closed_or_broken = true;
                        self.stream.close();
                        return WarmShellOutcome::TransportErr;
                    }
                    _ => {
                        if (flags & 1) != 0 {
                            self.closed_or_broken = true;
                            self.stream.reset();
                            return WarmShellOutcome::TransportErr;
                        }
                    }
                },
                Ok(ReadFrameIntoOutcome::TimedOut { mid_frame }) => {
                    self.closed_or_broken = true;
                    signal_kill_and_reset(&self.stream, mid_frame, false);
                    if !out_pending.is_empty() && opts.capture_output {
                        stdout_cap.push(&out_pending);
                    }
                    if !err_pending.is_empty() && opts.capture_output {
                        stderr_cap.push(&err_pending);
                    }
                    let (stdout, stdout_truncated) = stdout_cap.into_bytes();
                    let (stderr, stderr_truncated) = stderr_cap.into_bytes();
                    return WarmShellOutcome::Broken(KwttyExecResult {
                        stdout,
                        stderr,
                        stdout_truncated,
                        stderr_truncated,
                        exit_code: Some(124),
                        signal: Some(9),
                        timed_out: true,
                        aborted: false,
                    });
                }
                Ok(ReadFrameIntoOutcome::Aborted { mid_frame }) => {
                    self.closed_or_broken = true;
                    signal_kill_and_reset(&self.stream, mid_frame, false);
                    if !out_pending.is_empty() && opts.capture_output {
                        stdout_cap.push(&out_pending);
                    }
                    if !err_pending.is_empty() && opts.capture_output {
                        stderr_cap.push(&err_pending);
                    }
                    let (stdout, stdout_truncated) = stdout_cap.into_bytes();
                    let (stderr, stderr_truncated) = stderr_cap.into_bytes();
                    return WarmShellOutcome::Broken(KwttyExecResult {
                        stdout,
                        stderr,
                        stdout_truncated,
                        stderr_truncated,
                        exit_code: Some(130),
                        signal: Some(9),
                        timed_out: false,
                        aborted: true,
                    });
                }
                Err(_) => {
                    self.closed_or_broken = true;
                    self.stream.reset();
                    return WarmShellOutcome::TransportErr;
                }
            }
        }

        if saw_cderr {
            return WarmShellOutcome::CwdFailed;
        }
        let Some(exit_code) = parsed_exit_code else {
            self.closed_or_broken = true;
            self.stream.reset();
            return WarmShellOutcome::TransportErr;
        };
        let (stdout, stdout_truncated) = stdout_cap.into_bytes();
        let (stderr, stderr_truncated) = stderr_cap.into_bytes();
        WarmShellOutcome::Completed(KwttyExecResult {
            stdout,
            stderr,
            stdout_truncated,
            stderr_truncated,
            exit_code: Some(exit_code),
            signal: None,
            timed_out: false,
            aborted: false,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encode_frame_and_open_payload_validate_limits_and_tags() {
        assert!(encode_frame(FRAME_DATA, 0, &vec![0u8; TTY_MAX_PAYLOAD + 1]).is_err());
        let f = encode_frame(FRAME_DATA, 0, b"hi").unwrap();
        assert_eq!(f, vec![FRAME_DATA, 0, 2, 0, b'h', b'i']);

        let mut env = BTreeMap::new();
        env.insert("OK".to_string(), "1".to_string());
        let p_root = encode_open_payload(
            "/bin/sh",
            &["-c".to_string(), "echo hi".to_string()],
            Some("/work"),
            Some("root"),
            &env,
        )
        .unwrap();
        // Root user uses non-critical tag 7.
        assert!(p_root.windows(7).any(|w| w == [7, 4, 0, b'r', b'o', b'o', b't']));

        let p_user = encode_open_payload(
            "/bin/sh",
            &[],
            None,
            Some("nobody"),
            &BTreeMap::new(),
        )
        .unwrap();
        // Non-root user uses critical tag 7 | 128 = 135.
        assert!(
            p_user
                .windows(9)
                .any(|w| w == [7 | 128, 6, 0, b'n', b'o', b'b', b'o', b'd', b'y'])
        );

        assert!(encode_open_payload("", &[], None, None, &BTreeMap::new()).is_err());
        assert!(
            encode_open_payload("/bin/sh", &["a\0b".to_string()], None, None, &BTreeMap::new())
                .is_err()
        );
        assert!(encode_open_payload("/bin/sh", &[], None, Some("a:b"), &BTreeMap::new()).is_err());
        assert!(encode_open_payload("/bin/sh", &[], None, Some(""), &BTreeMap::new()).is_err());
        assert!(
            encode_open_payload("/bin/sh", &[], None, Some(&"a".repeat(65)), &BTreeMap::new())
                .is_err()
        );
        for (k, v) in [
            ("", "1"),
            ("BAD=KEY", "2"),
            ("BAD\0KEY", "3"),
            ("OK", "BAD\0VAL"),
        ] {
            let mut bad_env = BTreeMap::new();
            bad_env.insert(k.to_string(), v.to_string());
            assert!(
                encode_open_payload("/bin/sh", &[], None, None, &bad_env).is_err(),
                "expected invalid env ({k:?}, {v:?}) to fail"
            );
        }
    }

    #[test]
    fn exec_subprocess_returns_structured_timeout_and_abort_before_connect() {
        let vsock = VsockHost::new(Arc::new(|| {}));
        vsock.driver_init(3, 65_536);

        let abort = Arc::new(AtomicBool::new(true));
        let mut abort_opts = KwttyExecOptions::simple("/bin/true", Vec::<String>::new());
        abort_opts.abort_flag = Some(abort);
        let res = exec_subprocess(&vsock, &abort_opts).unwrap();
        assert!(res.aborted);
        assert_eq!(res.exit_code, Some(130));

        let mut timeout_opts = KwttyExecOptions::simple("/bin/true", Vec::<String>::new());
        timeout_opts.timeout_ms = Some(40);
        let res = exec_subprocess(&vsock, &timeout_opts).unwrap();
        assert!(res.timed_out);
        assert_eq!(res.exit_code, Some(124));

        vsock.shutdown();
    }

    #[test]
    fn read_frame_tracks_mid_frame_and_signal_kill_respects_rx_and_tx_framing() {
        use crate::wasm_os::vsock::{
            VSOCK_GUEST_CID, VSOCK_HEADER_SIZE, VSOCK_HOST_CID, VsockHeader,
        };
        use std::sync::Mutex;

        let vsock = VsockHost::new(Arc::new(|| {}));
        vsock.driver_init(3, 65_536);

        let stream_slot = Arc::new(Mutex::new(None::<VsockStream>));
        let stream_slot_clone = Arc::clone(&stream_slot);
        vsock.listen_with_limit(TTY_PORT, 4, move |s| {
            *stream_slot_clone.lock().unwrap() = Some(s);
        });

        let req = VsockHeader {
            src_cid: VSOCK_GUEST_CID,
            dst_cid: VSOCK_HOST_CID,
            src_port: 40_001,
            dst_port: TTY_PORT,
            len: 0,
            pkt_type: 1,
            op: 1, // OP_REQUEST
            flags: 0,
            buf_alloc: 262_144,
            fwd_cnt: 0,
        };
        vsock.driver_send(&req.encode(&[]));
        let _ = vsock.driver_recv().expect("OP_RESPONSE");

        let deadline = Instant::now() + Duration::from_secs(2);
        let stream = loop {
            if let Some(s) = stream_slot.lock().unwrap().take() {
                break s;
            }
            assert!(Instant::now() < deadline);
            std::thread::sleep(Duration::from_millis(2));
        };

        // Timeout with zero bytes read -> mid_frame == false.
        let out = read_frame_interruptible(
            &stream,
            Some(Instant::now() + Duration::from_millis(20)),
            None,
        )
        .unwrap();
        assert!(matches!(out, ReadFrameOutcome::TimedOut { mid_frame: false }));

        // Feed partial payload (4-byte header advertising 10 bytes + 2 bytes of payload).
        let rw = VsockHeader { op: 5, ..req };
        let partial = [FRAME_DATA, 0, 10, 0, b'a', b'b'];
        vsock.driver_send(&rw.encode(&partial));
        let out = read_frame_interruptible(
            &stream,
            Some(Instant::now() + Duration::from_millis(30)),
            None,
        )
        .unwrap();
        assert!(matches!(out, ReadFrameOutcome::TimedOut { mid_frame: true }));

        // Feed a spoofed FRAME_EXIT inside the remaining payload bytes; signal_kill_and_reset
        // with rx_mid_frame=true must send FRAME_SIGNAL then immediately OP_RST (NOT OP_SHUTDOWN).
        let spoofed_exit = encode_frame(FRAME_EXIT, 0, &[0, 0]).unwrap();
        vsock.driver_send(&rw.encode(&spoofed_exit));

        signal_kill_and_reset(&stream, true, false);
        let mut saw_kill = false;
        let mut saw_rst = false;
        let mut saw_shutdown = false;
        while let Some(pkt) = vsock.driver_recv() {
            let h = VsockHeader::decode(&pkt).unwrap();
            if h.op == 5 && pkt.len() > VSOCK_HEADER_SIZE {
                let body = &pkt[VSOCK_HEADER_SIZE..];
                if body.first() == Some(&FRAME_SIGNAL) {
                    saw_kill = true;
                }
            } else if h.op == 3 {
                saw_rst = true;
            } else if h.op == 4 {
                saw_shutdown = true;
            }
        }
        assert!(saw_kill, "expected FRAME_SIGNAL when TX is clean");
        assert!(saw_rst, "expected OP_RST when RX stopped mid-frame");
        assert!(!saw_shutdown, "must not treat payload bytes as FRAME_EXIT");

        vsock.shutdown();
    }

    #[test]
    fn abort_during_blocked_stdin_does_not_deadlock_or_corrupt_framing() {
        use crate::wasm_os::vsock::{
            VSOCK_GUEST_CID, VSOCK_HEADER_SIZE, VSOCK_HOST_CID, VsockHeader,
        };

        let vsock = VsockHost::new(Arc::new(|| {}));
        vsock.driver_init(3, 65_536);

        let abort = Arc::new(AtomicBool::new(false));
        let abort_bg = Arc::clone(&abort);
        let vsock_bg = Arc::clone(&vsock);

        // Simulate guest kwtty accepting OPEN with tiny credit (just enough for OPEN + partial stdin),
        // then stalling credit while host tries to write stdin.
        let guest = std::thread::spawn(move || {
            let mut host_port = None;
            let mut seen_rw_bytes = 0usize;
            let mut saw_partial_stdin = false;
            let mut saw_kill_after_partial = false;
            let mut saw_rst = false;
            let mut opened_sent = false;
            let open_deadline = Instant::now() + Duration::from_secs(3);

            while Instant::now() < open_deadline {
                if let Some(pkt) = vsock_bg.driver_recv() {
                    let h = VsockHeader::decode(&pkt).unwrap();
                    match h.op {
                        1 => {
                            // OP_REQUEST -> send OP_RESPONSE with small credit (only 256 bytes).
                            host_port = Some(h.src_port);
                            let resp = VsockHeader {
                                src_cid: VSOCK_GUEST_CID,
                                dst_cid: VSOCK_HOST_CID,
                                src_port: TTY_PORT,
                                dst_port: h.src_port,
                                len: 0,
                                pkt_type: 1,
                                op: 2, // OP_RESPONSE
                                flags: 0,
                                buf_alloc: 256,
                                fwd_cnt: 0,
                            };
                            vsock_bg.driver_send(&resp.encode(&[]));
                        }
                        5 => {
                            let body = &pkt[VSOCK_HEADER_SIZE..];
                            seen_rw_bytes += body.len();
                            if !opened_sent && body.first() == Some(&FRAME_OPEN) {
                                opened_sent = true;
                                let mut opened = vec![0u8; OPENED_SIZE];
                                opened[0..2].copy_from_slice(&TTY_VERSION.to_le_bytes());
                                let opened_frame = encode_frame(FRAME_OPEN, 0, &opened).unwrap();
                                let rw = VsockHeader {
                                    src_cid: VSOCK_GUEST_CID,
                                    dst_cid: VSOCK_HOST_CID,
                                    src_port: TTY_PORT,
                                    dst_port: host_port.unwrap(),
                                    len: 0,
                                    pkt_type: 1,
                                    op: 5,
                                    flags: 0,
                                    buf_alloc: 256,
                                    fwd_cnt: 0,
                                };
                                vsock_bg.driver_send(&rw.encode(&opened_frame));
                            } else if opened_sent && !saw_partial_stdin && body.first() == Some(&FRAME_DATA) {
                                // Partial stdin frame has been queued and credit is now exhausted;
                                // trigger abort while the stdin thread is blocked waiting for credit.
                                saw_partial_stdin = true;
                                abort_bg.store(true, Ordering::Release);
                            } else if saw_partial_stdin && body.starts_with(&[FRAME_SIGNAL, 1, 4, 0]) {
                                saw_kill_after_partial = true;
                            }
                        }
                        3 => {
                            saw_rst = true;
                            break;
                        }
                        _ => {}
                    }
                } else {
                    std::thread::sleep(Duration::from_millis(2));
                }
            }
            (seen_rw_bytes, saw_partial_stdin, saw_kill_after_partial, saw_rst)
        });

        let mut opts = KwttyExecOptions::simple("/bin/cat", Vec::<String>::new());
        opts.stdin = Some(vec![b'Z'; 4096]);
        opts.timeout_ms = None;
        opts.abort_flag = Some(abort);

        let started = Instant::now();
        let res = exec_subprocess(&vsock, &opts).unwrap();
        let (seen_rw_bytes, saw_partial_stdin, saw_kill_after_partial, saw_rst) =
            guest.join().unwrap();

        assert!(res.aborted);
        assert_eq!(res.exit_code, Some(130));
        assert!(
            started.elapsed() < Duration::from_secs(2),
            "abort during stalled stdin must not deadlock"
        );
        assert!(seen_rw_bytes > 0);
        assert!(saw_partial_stdin, "expected partial stdin frame before abort");
        assert!(
            !saw_kill_after_partial,
            "must not inject FRAME_SIGNAL after a partial stdin frame"
        );
        assert!(saw_rst, "expected OP_RST on dirty TX abort");

        vsock.shutdown();
    }

    fn run_mock_kwtty_guest(
        vsock: &Arc<VsockHost>,
        post_open_frames: Vec<Vec<u8>>,
        send_opened: bool,
    ) -> std::thread::JoinHandle<(bool, bool, bool)> {
        use crate::wasm_os::vsock::{
            VSOCK_GUEST_CID, VSOCK_HEADER_SIZE, VSOCK_HOST_CID, VsockHeader,
        };
        let vsock_bg = Arc::clone(vsock);
        std::thread::spawn(move || {
            let mut host_port = None;
            let mut saw_signal = false;
            let mut saw_rst = false;
            let mut saw_shutdown = false;
            let mut sent_reply = false;
            let deadline = Instant::now() + Duration::from_secs(3);
            while Instant::now() < deadline {
                if let Some(pkt) = vsock_bg.driver_recv() {
                    let h = VsockHeader::decode(&pkt).unwrap();
                    match h.op {
                        1 => {
                            host_port = Some(h.src_port);
                            let resp = VsockHeader {
                                src_cid: VSOCK_GUEST_CID,
                                dst_cid: VSOCK_HOST_CID,
                                src_port: TTY_PORT,
                                dst_port: h.src_port,
                                len: 0,
                                pkt_type: 1,
                                op: 2,
                                flags: 0,
                                buf_alloc: 262_144,
                                fwd_cnt: 0,
                            };
                            vsock_bg.driver_send(&resp.encode(&[]));
                        }
                        5 => {
                            let body = &pkt[VSOCK_HEADER_SIZE..];
                            if body.first() == Some(&FRAME_SIGNAL) {
                                saw_signal = true;
                            }
                            if !sent_reply && body.first() == Some(&FRAME_OPEN) {
                                sent_reply = true;
                                let rw = VsockHeader {
                                    src_cid: VSOCK_GUEST_CID,
                                    dst_cid: VSOCK_HOST_CID,
                                    src_port: TTY_PORT,
                                    dst_port: host_port.unwrap(),
                                    len: 0,
                                    pkt_type: 1,
                                    op: 5,
                                    flags: 0,
                                    buf_alloc: 262_144,
                                    fwd_cnt: 0,
                                };
                                if send_opened {
                                    let mut opened = vec![0u8; OPENED_SIZE];
                                    opened[0..2].copy_from_slice(&TTY_VERSION.to_le_bytes());
                                    let f = encode_frame(FRAME_OPEN, 0, &opened).unwrap();
                                    vsock_bg.driver_send(&rw.encode(&f));
                                }
                                for frame in &post_open_frames {
                                    vsock_bg.driver_send(&rw.encode(frame));
                                }
                            }
                        }
                        3 => {
                            saw_rst = true;
                            break;
                        }
                        4 => {
                            saw_shutdown = true;
                            break;
                        }
                        _ => {}
                    }
                } else {
                    std::thread::sleep(Duration::from_millis(2));
                }
            }
            (saw_signal, saw_rst, saw_shutdown)
        })
    }

    #[test]
    fn rejects_malformed_exit_duplicate_open_and_early_stderr() {
        // 1. Malformed EXIT (short payload & invalid kind > 1) -> error + OP_RST.
        for bad_exit in [vec![0u8, 0], vec![2u8, 0, 0]] {
            let vsock = VsockHost::new(Arc::new(|| {}));
            vsock.driver_init(3, 65_536);
            let frame = encode_frame(FRAME_EXIT, 0, &bad_exit).unwrap();
            let guest = run_mock_kwtty_guest(&vsock, vec![frame], true);
            let opts = KwttyExecOptions::simple("/bin/true", Vec::<String>::new());
            let err = exec_subprocess(&vsock, &opts).unwrap_err();
            let (_, saw_rst, _) = guest.join().unwrap();
            assert!(
                err.to_string().contains("malformed EXIT frame"),
                "unexpected error: {err}"
            );
            assert!(saw_rst, "expected OP_RST on malformed EXIT");
            vsock.shutdown();
        }

        // 2. Duplicate FRAME_OPEN after OPENED -> error + OP_RST.
        {
            let vsock = VsockHost::new(Arc::new(|| {}));
            vsock.driver_init(3, 65_536);
            let mut dup = vec![0u8; OPENED_SIZE];
            dup[0..2].copy_from_slice(&TTY_VERSION.to_le_bytes());
            let frame = encode_frame(FRAME_OPEN, 0, &dup).unwrap();
            let guest = run_mock_kwtty_guest(&vsock, vec![frame], true);
            let opts = KwttyExecOptions::simple("/bin/true", Vec::<String>::new());
            let err = exec_subprocess(&vsock, &opts).unwrap_err();
            let (_, saw_rst, _) = guest.join().unwrap();
            assert!(
                err.to_string().contains("duplicate OPENED frame"),
                "unexpected error: {err}"
            );
            assert!(saw_rst, "expected OP_RST on duplicate OPENED");
            vsock.shutdown();
        }

        // 3. Early FRAME_STDERR before OPENED -> error + OP_RST.
        {
            let vsock = VsockHost::new(Arc::new(|| {}));
            vsock.driver_init(3, 65_536);
            let frame = encode_frame(FRAME_STDERR, 0, b"early").unwrap();
            let guest = run_mock_kwtty_guest(&vsock, vec![frame], false);
            let opts = KwttyExecOptions::simple("/bin/true", Vec::<String>::new());
            let err = exec_subprocess(&vsock, &opts).unwrap_err();
            let (_, saw_rst, _) = guest.join().unwrap();
            assert!(
                err.to_string().contains("unexpected frame 8 before OPENED"),
                "unexpected error: {err}"
            );
            assert!(saw_rst, "expected OP_RST on early STDERR");
            vsock.shutdown();
        }

        // 4. FRAME_ERROR after OPENED closes gracefully (OP_SHUTDOWN, not OP_RST).
        {
            let vsock = VsockHost::new(Arc::new(|| {}));
            vsock.driver_init(3, 65_536);
            let frame = encode_frame(FRAME_ERROR, 0, b"boom").unwrap();
            let guest = run_mock_kwtty_guest(&vsock, vec![frame], true);
            let opts = KwttyExecOptions::simple("/bin/true", Vec::<String>::new());
            let err = exec_subprocess(&vsock, &opts).unwrap_err();
            let (_, saw_rst, saw_shutdown) = guest.join().unwrap();
            assert!(err.to_string().contains("boom"), "unexpected error: {err}");
            assert!(saw_shutdown, "expected graceful OP_SHUTDOWN on post-OPENED FRAME_ERROR");
            assert!(!saw_rst, "must not reset on post-OPENED FRAME_ERROR");
            vsock.shutdown();
        }
    }

    #[test]
    fn invalid_env_and_user_rejected_before_connect() {
        let vsock = VsockHost::new(Arc::new(|| {}));
        vsock.driver_init(3, 65_536);

        let mut opts_env = KwttyExecOptions::simple("/bin/true", Vec::<String>::new());
        opts_env.env.insert("BAD=NAME".to_string(), "1".to_string());
        assert!(exec_subprocess(&vsock, &opts_env).is_err());
        assert!(
            vsock.driver_recv().is_none(),
            "invalid env must fail before dialing vsock"
        );

        let mut opts_user = KwttyExecOptions::simple("/bin/true", Vec::<String>::new());
        opts_user.user = Some(String::new());
        assert!(exec_subprocess(&vsock, &opts_user).is_err());
        assert!(
            vsock.driver_recv().is_none(),
            "empty user must fail before dialing vsock"
        );

        vsock.shutdown();
    }

    #[test]
    fn read_opened_abort_resets_without_sending_frame_signal() {
        let vsock = VsockHost::new(Arc::new(|| {}));
        vsock.driver_init(3, 65_536);

        // Guest accepts connect and receives OPEN, but never sends OPENED.
        let guest = run_mock_kwtty_guest(&vsock, Vec::new(), false);

        let abort = Arc::new(AtomicBool::new(false));
        let abort_bg = Arc::clone(&abort);
        let trigger = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(40));
            abort_bg.store(true, Ordering::Release);
        });

        let mut opts = KwttyExecOptions::simple("/bin/true", Vec::<String>::new());
        opts.timeout_ms = Some(5_000);
        opts.abort_flag = Some(abort);

        let res = exec_subprocess(&vsock, &opts).unwrap();
        trigger.join().unwrap();
        let (saw_signal, saw_rst, _) = guest.join().unwrap();

        assert!(res.aborted);
        assert_eq!(res.exit_code, Some(130));
        assert!(saw_rst, "expected OP_RST on pre-OPENED abort");
        assert!(
            !saw_signal,
            "must NOT send FRAME_SIGNAL before session is OPENED"
        );

        vsock.shutdown();
    }

    #[test]
    fn warm_shell_env_toggle_and_command_quoting() {
        assert!(warm_shell_enabled_with_value(None));
        assert!(warm_shell_enabled_with_value(Some("1")));
        assert!(warm_shell_enabled_with_value(Some("true")));
        assert!(!warm_shell_enabled_with_value(Some("0")));
        assert!(!warm_shell_enabled_with_value(Some("false")));
        assert!(!warm_shell_enabled_with_value(Some("OFF")));
        assert!(!warm_shell_enabled_with_value(Some("no")));

        let cmd = build_warm_shell_command("/work/a'b", "echo 'hi'", "deadbeef");
        assert!(cmd.contains("cd '/work/a'\\''b'"));
        assert!(cmd.contains("eval ' echo '\\''hi'\\'''"));
        assert!(cmd.contains("__NC_CDERR_deadbeef__"));
        assert!(cmd.contains("__NC_OUT_deadbeef__:"));
        assert!(cmd.contains("__NC_ERR_deadbeef__"));
    }

    #[test]
    fn warm_shell_session_handles_split_sentinels_stderr_separation_cderr_truncation_and_timeout() {
        use crate::wasm_os::vsock::{
            VSOCK_GUEST_CID, VSOCK_HEADER_SIZE, VSOCK_HOST_CID, VsockHeader,
        };

        let vsock = VsockHost::new(Arc::new(|| {}));
        vsock.driver_init(3, 65_536);

        let vsock_bg = Arc::clone(&vsock);
        let guest = std::thread::spawn(move || {
            let mut host_port = None;
            let mut opened_sent = false;
            let mut rx_accum = Vec::<u8>::new();
            let mut handled_cmds = 0usize;
            let mut saw_kill = false;
            let mut saw_rst = false;
            let mut fwd_cnt = 0u32;
            let deadline = Instant::now() + Duration::from_secs(5);

            while Instant::now() < deadline {
                let Some(pkt) = vsock_bg.driver_recv() else {
                    std::thread::sleep(Duration::from_millis(1));
                    continue;
                };
                let h = VsockHeader::decode(&pkt).unwrap();
                match h.op {
                    1 => {
                        host_port = Some(h.src_port);
                        let resp = VsockHeader {
                            src_cid: VSOCK_GUEST_CID,
                            dst_cid: VSOCK_HOST_CID,
                            src_port: TTY_PORT,
                            dst_port: h.src_port,
                            len: 0,
                            pkt_type: 1,
                            op: 2,
                            flags: 0,
                            buf_alloc: 262_144,
                            fwd_cnt: 0,
                        };
                        vsock_bg.driver_send(&resp.encode(&[]));
                    }
                    5 => {
                        let body = &pkt[VSOCK_HEADER_SIZE..];
                        fwd_cnt = fwd_cnt.wrapping_add(body.len() as u32);
                        let rw = VsockHeader {
                            src_cid: VSOCK_GUEST_CID,
                            dst_cid: VSOCK_HOST_CID,
                            src_port: TTY_PORT,
                            dst_port: host_port.unwrap(),
                            len: 0,
                            pkt_type: 1,
                            op: 5,
                            flags: 0,
                            buf_alloc: 262_144,
                            fwd_cnt,
                        };
                        if !opened_sent && body.first() == Some(&FRAME_OPEN) {
                            opened_sent = true;
                            let mut opened = vec![0u8; OPENED_SIZE];
                            opened[0..2].copy_from_slice(&TTY_VERSION.to_le_bytes());
                            let f = encode_frame(FRAME_OPEN, 0, &opened).unwrap();
                            vsock_bg.driver_send(&rw.encode(&f));
                            continue;
                        }
                        if body.first() == Some(&FRAME_SIGNAL) {
                            saw_kill = true;
                            continue;
                        }
                        rx_accum.extend_from_slice(body);
                        // Parse complete FRAME_DATA frames carrying warm shell command lines.
                        while rx_accum.len() >= 4 {
                            let ftype = rx_accum[0];
                            let flen = u16::from_le_bytes([rx_accum[2], rx_accum[3]]) as usize;
                            if rx_accum.len() < 4 + flen {
                                break;
                            }
                            let payload = rx_accum[4..4 + flen].to_vec();
                            rx_accum.drain(..4 + flen);
                            if ftype != FRAME_DATA {
                                continue;
                            }
                            let text = String::from_utf8_lossy(&payload);
                            let marker = "__NC_OUT_";
                            let start = text.find(marker).expect("nonce marker") + marker.len();
                            let end = text[start..].find("__").expect("nonce end") + start;
                            let nonce = &text[start..end];
                            handled_cmds += 1;

                            match handled_cmds {
                                // Cmd 1: stdout sentinel arrives BEFORE stderr; user stdout has
                                // literal 0x1f byte and split sentinel frames!
                                1 => {
                                    let out_full = format!(
                                        "pre\x1fpost\x1f__NC_OUT_{nonce}__:42\x1f\n"
                                    );
                                    for chunk in out_full.as_bytes().chunks(5) {
                                        let f = encode_frame(FRAME_DATA, 0, chunk).unwrap();
                                        vsock_bg.driver_send(&rw.encode(&f));
                                    }
                                    let err_full =
                                        format!("err-line\x1f__NC_ERR_{nonce}__\x1f\n");
                                    for chunk in err_full.as_bytes().chunks(4) {
                                        let f = encode_frame(FRAME_STDERR, 0, chunk).unwrap();
                                        vsock_bg.driver_send(&rw.encode(&f));
                                    }
                                }
                                // Cmd 2: output larger than max_output_bytes (truncation) still
                                // parses trailing sentinel cleanly.
                                2 => {
                                    let mut big = vec![b'A'; 200];
                                    big.extend_from_slice(
                                        format!("\x1f__NC_OUT_{nonce}__:0\x1f\n").as_bytes(),
                                    );
                                    let f = encode_frame(FRAME_DATA, 0, &big).unwrap();
                                    vsock_bg.driver_send(&rw.encode(&f));
                                    let ef = encode_frame(
                                        FRAME_STDERR,
                                        0,
                                        format!("\x1f__NC_ERR_{nonce}__\x1f\n").as_bytes(),
                                    )
                                    .unwrap();
                                    vsock_bg.driver_send(&rw.encode(&ef));
                                }
                                // Cmd 3: CDERR marker keeps warm shell synchronized.
                                3 => {
                                    let out = format!(
                                        "\x1f__NC_CDERR_{nonce}__\x1f\n\x1f__NC_OUT_{nonce}__:0\x1f\n"
                                    );
                                    let f = encode_frame(FRAME_DATA, 0, out.as_bytes()).unwrap();
                                    vsock_bg.driver_send(&rw.encode(&f));
                                    let ef = encode_frame(
                                        FRAME_STDERR,
                                        0,
                                        format!("\x1f__NC_ERR_{nonce}__\x1f\n").as_bytes(),
                                    )
                                    .unwrap();
                                    vsock_bg.driver_send(&rw.encode(&ef));
                                }
                                // Cmd 4: hangs to trigger timeout -> host must send FRAME_SIGNAL KILL + OP_RST.
                                4 => {}
                                _ => {}
                            }
                        }
                    }
                    3 => {
                        saw_rst = true;
                        break;
                    }
                    _ => {}
                }
            }
            (handled_cmds, saw_kill, saw_rst)
        });

        let mut session = match WarmShellSession::spawn(
            &vsock,
            "/bin/sh",
            BTreeMap::new(),
            Some(Instant::now() + Duration::from_secs(2)),
            None,
        )
        .unwrap()
        {
            WarmShellSpawnOutcome::Ready(s) => s,
            _ => panic!("expected warm shell ready"),
        };

        // 1. Out-of-order stdout/stderr + split sentinels + literal 0x1f byte.
        match session.exec(
            "cmd1",
            "/work",
            WarmShellExecOpts {
                timeout_ms: Some(2_000),
                max_output_bytes: 4096,
                capture_output: true,
                abort_flag: None,
            },
        ) {
            WarmShellOutcome::Completed(res) => {
                assert_eq!(res.exit_code, Some(42));
                assert_eq!(res.stdout, b"pre\x1fpost");
                assert_eq!(res.stderr, b"err-line");
            }
            _ => panic!("expected Completed for cmd1"),
        }

        // 2. Truncated stdout still captures trailing exit sentinel.
        match session.exec(
            "cmd2",
            "/work",
            WarmShellExecOpts {
                timeout_ms: Some(2_000),
                max_output_bytes: 32,
                capture_output: true,
                abort_flag: None,
            },
        ) {
            WarmShellOutcome::Completed(res) => {
                assert_eq!(res.exit_code, Some(0));
                assert!(res.stdout_truncated);
                assert_eq!(res.stdout.len(), 32);
                assert!(res.stderr.is_empty());
            }
            _ => panic!("expected Completed for cmd2"),
        }

        // 3. CDERR reports CwdFailed without breaking the session.
        assert!(matches!(
            session.exec(
                "cmd3",
                "/missing",
                WarmShellExecOpts {
                    timeout_ms: Some(2_000),
                    max_output_bytes: 4096,
                    capture_output: true,
                    abort_flag: None,
                },
            ),
            WarmShellOutcome::CwdFailed
        ));

        // 4. Timeout breaks the session, kills the process group, and resets vsock.
        match session.exec(
            "sleep 10",
            "/work",
            WarmShellExecOpts {
                timeout_ms: Some(80),
                max_output_bytes: 4096,
                capture_output: true,
                abort_flag: None,
            },
        ) {
            WarmShellOutcome::Broken(res) => {
                assert!(res.timed_out);
                assert_eq!(res.exit_code, Some(124));
                assert_eq!(res.signal, Some(9));
            }
            _ => panic!("expected Broken(timed_out) for cmd4"),
        }

        let (handled_cmds, saw_kill, saw_rst) = guest.join().unwrap();
        assert_eq!(handled_cmds, 4);
        assert!(saw_kill, "timeout must send FRAME_SIGNAL KILL");
        assert!(saw_rst, "timeout must reset vsock stream");
        vsock.shutdown();
    }

    #[test]
    fn exec_subprocess_large_stdin_streams_interleaved_without_deadlock() {
        use crate::wasm_os::vsock::{
            VSOCK_GUEST_CID, VSOCK_HEADER_SIZE, VSOCK_HOST_CID, VsockHeader,
        };

        let vsock = VsockHost::new(Arc::new(|| {}));
        vsock.driver_init(3, 16_384);

        let vsock_bg = Arc::clone(&vsock);
        // Guest advertises a small 8 KiB credit window while echoing 128 KiB stdin -> stdout,
        // forcing many credit-refill / RX-interleave cycles on the single host thread.
        let guest = std::thread::spawn(move || {
            let mut host_port = None;
            let mut opened_sent = false;
            let mut rx_accum = Vec::<u8>::new();
            let mut fwd_cnt = 0u32;
            let deadline = Instant::now() + Duration::from_secs(5);

            while Instant::now() < deadline {
                let Some(pkt) = vsock_bg.driver_recv() else {
                    std::thread::sleep(Duration::from_millis(1));
                    continue;
                };
                let h = VsockHeader::decode(&pkt).unwrap();
                match h.op {
                    1 => {
                        host_port = Some(h.src_port);
                        let resp = VsockHeader {
                            src_cid: VSOCK_GUEST_CID,
                            dst_cid: VSOCK_HOST_CID,
                            src_port: TTY_PORT,
                            dst_port: h.src_port,
                            len: 0,
                            pkt_type: 1,
                            op: 2,
                            flags: 0,
                            buf_alloc: 8_192,
                            fwd_cnt: 0,
                        };
                        vsock_bg.driver_send(&resp.encode(&[]));
                    }
                    5 => {
                        let body = &pkt[VSOCK_HEADER_SIZE..];
                        fwd_cnt = fwd_cnt.wrapping_add(body.len() as u32);
                        let rw = VsockHeader {
                            src_cid: VSOCK_GUEST_CID,
                            dst_cid: VSOCK_HOST_CID,
                            src_port: TTY_PORT,
                            dst_port: host_port.unwrap(),
                            len: 0,
                            pkt_type: 1,
                            op: 5,
                            flags: 0,
                            buf_alloc: 8_192,
                            fwd_cnt,
                        };
                        if !opened_sent && body.first() == Some(&FRAME_OPEN) {
                            opened_sent = true;
                            let mut opened = vec![0u8; OPENED_SIZE];
                            opened[0..2].copy_from_slice(&TTY_VERSION.to_le_bytes());
                            let f = encode_frame(FRAME_OPEN, 0, &opened).unwrap();
                            vsock_bg.driver_send(&rw.encode(&f));
                            continue;
                        }
                        rx_accum.extend_from_slice(body);
                        let mut sent_any = false;
                        let mut got_eof = false;
                        while rx_accum.len() >= 4 {
                            let ftype = rx_accum[0];
                            let flen = u16::from_le_bytes([rx_accum[2], rx_accum[3]]) as usize;
                            if rx_accum.len() < 4 + flen {
                                break;
                            }
                            let payload = rx_accum[4..4 + flen].to_vec();
                            rx_accum.drain(..4 + flen);
                            match ftype {
                                FRAME_DATA => {
                                    for chunk in payload.chunks(16_384) {
                                        let f = encode_frame(FRAME_DATA, 0, chunk).unwrap();
                                        vsock_bg.driver_send(&rw.encode(&f));
                                        sent_any = true;
                                    }
                                }
                                FRAME_STDIN_EOF => {
                                    let exit = encode_frame(FRAME_EXIT, 0, &[0, 0, 0]).unwrap();
                                    vsock_bg.driver_send(&rw.encode(&exit));
                                    got_eof = true;
                                    break;
                                }
                                _ => {}
                            }
                        }
                        if got_eof {
                            break;
                        }
                        if !sent_any {
                            let cred = VsockHeader { op: 6, ..rw };
                            vsock_bg.driver_send(&cred.encode(&[]));
                        }
                    }
                    3 | 4 => break,
                    _ => {}
                }
            }
        });

        let payload: Vec<u8> = (0..128 * 1024).map(|i| ((i * 31) & 0xFF) as u8).collect();
        let mut opts = KwttyExecOptions::simple("/bin/cat", Vec::<String>::new());
        opts.stdin = Some(payload.clone());
        opts.max_output_bytes = 256 * 1024;
        opts.timeout_ms = Some(5_000);

        let res = exec_subprocess(&vsock, &opts).unwrap();
        guest.join().unwrap();
        assert_eq!(res.exit_code, Some(0));
        assert_eq!(res.stdout, payload);
        assert!(res.stderr.is_empty());
        vsock.shutdown();
    }
}
