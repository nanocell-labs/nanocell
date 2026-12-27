// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Nanocell Labs

//! Compression codec backends for `/dev/kwaccel`:
//! - `zlib_stream`: Zlib / Gzip / Raw Deflate via `flate2` (`zlib-rs` pure-Rust SIMD backend).
//! - `lz4_codec`: LZ4 block & streaming LZ4 Frame via `lz4_flex`.
//! - `zstd_codec`: Zstd one-shot & streaming via `zstd::zstd_safe`.

use super::{
    E2BIG, EBADMSG, EINVAL, ENOSPC, EOPNOTSUPP, KWACCEL_MAX_ZSTD_WINDOW_LOG, KWACCEL_STREAM_EOF,
    KWACCEL_STREAM_MORE_OUT,
};

pub(super) mod zlib_stream {
    use super::{EBADMSG, EINVAL, KWACCEL_STREAM_EOF, KWACCEL_STREAM_MORE_OUT};
    use flate2::{Compress, Compression, Decompress, FlushCompress, FlushDecompress, Status};

    pub(crate) struct ZlibCompStream {
        inner: Compress,
        done: bool,
    }

    impl ZlibCompStream {
        pub(crate) fn new(packed_param: i32) -> Result<Self, i32> {
            let level_raw = (packed_param & 0xFF) as i8 as i32;
            let wbits_raw = ((packed_param >> 8) & 0xFF) as i8 as i32;
            let level = match level_raw {
                -1 => Compression::default(),
                0..=9 => Compression::new(level_raw as u32),
                _ => return Err(-EINVAL),
            };
            let inner = match wbits_raw {
                0 => Compress::new_with_window_bits(level, true, 15),
                8..=15 => Compress::new_with_window_bits(level, true, (wbits_raw as u8).max(9)),
                -15..=-8 => {
                    Compress::new_with_window_bits(level, false, ((-wbits_raw) as u8).max(9))
                }
                24..=31 => Compress::new_gzip(level, ((wbits_raw - 16) as u8).max(9)),
                _ => return Err(-EINVAL),
            };
            Ok(Self { inner, done: false })
        }

        pub(crate) fn step(
            &mut self,
            input: &[u8],
            output: &mut [u8],
            flush_param: i32,
        ) -> Result<(usize, usize, u32), i32> {
            let flush = match flush_param {
                0 => FlushCompress::None,
                1 => FlushCompress::Partial,
                2 => FlushCompress::Sync,
                3 => FlushCompress::Full,
                4 => FlushCompress::Finish,
                _ => return Err(-EINVAL),
            };
            if self.done {
                return Ok((0, 0, KWACCEL_STREAM_EOF));
            }

            let mut in_pos = 0usize;
            let mut out_pos = 0usize;
            while out_pos < output.len() {
                let before_in = self.inner.total_in();
                let before_out = self.inner.total_out();
                let st = self
                    .inner
                    .compress(&input[in_pos..], &mut output[out_pos..], flush)
                    .map_err(|_| -EBADMSG)?;
                let consumed = (self.inner.total_in() - before_in) as usize;
                let produced = (self.inner.total_out() - before_out) as usize;
                in_pos += consumed;
                out_pos += produced;

                match st {
                    Status::StreamEnd => {
                        self.done = true;
                        break;
                    }
                    Status::Ok => {
                        if (consumed == 0 && produced == 0)
                            || (in_pos == input.len() && flush == FlushCompress::None)
                        {
                            break;
                        }
                    }
                    Status::BufError => break,
                }
            }

            let status = if self.done {
                KWACCEL_STREAM_EOF
            } else if flush == FlushCompress::Finish {
                KWACCEL_STREAM_MORE_OUT
            } else {
                0
            };
            Ok((in_pos, out_pos, status))
        }
    }

    enum DecompPhase {
        AutoDetect {
            wbits: u8,
            probe: [u8; 2],
            probe_len: usize,
        },
        Inflate {
            inner: Decompress,
            replay: [u8; 2],
            replay_pos: usize,
            replay_len: usize,
        },
        Done,
    }

    pub(crate) struct ZlibDecompStream {
        phase: DecompPhase,
    }

    impl ZlibDecompStream {
        pub(crate) fn new(wbits: i32) -> Result<Self, i32> {
            let inflate = |inner: Decompress| DecompPhase::Inflate {
                inner,
                replay: [0; 2],
                replay_pos: 0,
                replay_len: 0,
            };
            let phase = match wbits {
                0 => inflate(Decompress::new_with_window_bits(true, 15)),
                8..=15 => inflate(Decompress::new_with_window_bits(true, (wbits as u8).max(9))),
                -15..=-8 => {
                    inflate(Decompress::new_with_window_bits(false, ((-wbits) as u8).max(9)))
                }
                24..=31 => inflate(Decompress::new_gzip(((wbits - 16) as u8).max(9))),
                40..=47 => DecompPhase::AutoDetect {
                    wbits: ((wbits - 32) as u8).max(9),
                    probe: [0; 2],
                    probe_len: 0,
                },
                _ => return Err(-EINVAL),
            };
            Ok(Self { phase })
        }

        pub(crate) fn step(
            &mut self,
            input: &[u8],
            output: &mut [u8],
            flush_param: i32,
        ) -> Result<(usize, usize, u32), i32> {
            let flush = match flush_param {
                0 => FlushDecompress::None,
                1..=3 => FlushDecompress::Sync,
                4 => FlushDecompress::Finish,
                _ => return Err(-EINVAL),
            };

            let mut in_pos = 0usize;
            let mut out_pos = 0usize;

            loop {
                match &mut self.phase {
                    DecompPhase::Done => return Ok((in_pos, out_pos, KWACCEL_STREAM_EOF)),
                    DecompPhase::AutoDetect {
                        wbits,
                        probe,
                        probe_len,
                    } => {
                        let take = (2 - *probe_len).min(input.len() - in_pos);
                        probe[*probe_len..*probe_len + take]
                            .copy_from_slice(&input[in_pos..in_pos + take]);
                        *probe_len += take;
                        in_pos += take;
                        if *probe_len < 2 {
                            return Ok((in_pos, out_pos, 0));
                        }
                        let (wb, p) = (*wbits, *probe);
                        let inner = if p == [0x1F, 0x8B] {
                            Decompress::new_gzip(wb)
                        } else {
                            Decompress::new_with_window_bits(true, wb)
                        };
                        self.phase = DecompPhase::Inflate {
                            inner,
                            replay: p,
                            replay_pos: 0,
                            replay_len: 2,
                        };
                    }
                    DecompPhase::Inflate {
                        inner,
                        replay,
                        replay_pos,
                        replay_len,
                    } => {
                        if out_pos == output.len() && flush != FlushDecompress::Finish {
                            break;
                        }
                        let using_replay = *replay_pos < *replay_len;
                        let src = if using_replay {
                            &replay[*replay_pos..*replay_len]
                        } else {
                            &input[in_pos..]
                        };
                        let before_in = inner.total_in();
                        let before_out = inner.total_out();
                        let st = inner
                            .decompress(src, &mut output[out_pos..], flush)
                            .map_err(|_| -EBADMSG)?;
                        let consumed = (inner.total_in() - before_in) as usize;
                        let produced = (inner.total_out() - before_out) as usize;
                        if using_replay {
                            *replay_pos += consumed;
                        } else {
                            in_pos += consumed;
                        }
                        out_pos += produced;

                        match st {
                            Status::StreamEnd => {
                                self.phase = DecompPhase::Done;
                                return Ok((in_pos, out_pos, KWACCEL_STREAM_EOF));
                            }
                            Status::Ok => {
                                if (consumed == 0 && produced == 0) || out_pos == output.len() {
                                    break;
                                }
                            }
                            Status::BufError => break,
                        }
                    }
                }
            }

            let status = if matches!(self.phase, DecompPhase::Done) {
                KWACCEL_STREAM_EOF
            } else if out_pos == output.len() && in_pos < input.len() {
                KWACCEL_STREAM_MORE_OUT
            } else {
                0
            };
            Ok((in_pos, out_pos, status))
        }
    }
}

pub(super) mod lz4_codec {
    use std::io::{self, Read, Write};

    use bytes::{Buf, BytesMut};
    use lz4_flex::block::DecompressError;
    use lz4_flex::frame::{BlockSize, FrameDecoder, FrameEncoder, FrameInfo};

    use super::{EBADMSG, EINVAL, ENOSPC, KWACCEL_STREAM_EOF, KWACCEL_STREAM_MORE_OUT};

    pub(crate) fn compress_block(src: &[u8], dst: &mut [u8], _accel: u32) -> Result<usize, i32> {
        lz4_flex::block::compress_into(src, dst).map_err(|_| -ENOSPC)
    }

    pub(crate) fn decompress_block(src: &[u8], dst: &mut [u8]) -> Result<usize, i32> {
        lz4_flex::block::decompress_into(src, dst).map_err(|e| match e {
            DecompressError::OutputTooSmall { .. } => -ENOSPC,
            _ => -EBADMSG,
        })
    }

    pub(crate) struct Lz4fCompStream {
        encoder: Option<FrameEncoder<Vec<u8>>>,
        pending: BytesMut,
        ended: bool,
    }

    impl Lz4fCompStream {
        pub(crate) fn new(flags: i32) -> Result<Self, i32> {
            let f = flags as u32;
            let block_size = match (f & 0x0F) as u8 {
                0 | 4 => BlockSize::Max64KB,
                5 => BlockSize::Max256KB,
                6 => BlockSize::Max1MB,
                7 => BlockSize::Max4MB,
                _ => return Err(-EINVAL),
            };
            let mut info = FrameInfo::new();
            info.block_size = block_size;
            info.content_checksum = (f & (1 << 4)) != 0;
            info.block_checksums = (f & (1 << 5)) != 0;

            Ok(Self {
                encoder: Some(FrameEncoder::with_frame_info(info, Vec::with_capacity(64))),
                pending: BytesMut::new(),
                ended: false,
            })
        }

        fn drain(&mut self, dst: &mut [u8]) -> usize {
            let n = self.pending.len().min(dst.len());
            if n > 0 {
                dst[..n].copy_from_slice(&self.pending[..n]);
                self.pending.advance(n);
            }
            n
        }

        pub(crate) fn step(
            &mut self,
            input: &[u8],
            output: &mut [u8],
            directive: i32,
        ) -> Result<(usize, usize, u32), i32> {
            if !matches!(directive, 0..=2) {
                return Err(-EINVAL);
            }
            if self.ended {
                let written = self.drain(output);
                let status = if self.pending.is_empty() {
                    KWACCEL_STREAM_EOF
                } else {
                    KWACCEL_STREAM_MORE_OUT
                };
                return Ok((0, written, status));
            }

            let mut consumed = 0usize;
            if let Some(enc) = self.encoder.as_mut() {
                if !input.is_empty() {
                    enc.write_all(input).map_err(|_| -EBADMSG)?;
                    consumed = input.len();
                }
                if directive == 1 {
                    enc.flush().map_err(|_| -EBADMSG)?;
                }
                let inner = enc.get_mut();
                if !inner.is_empty() {
                    self.pending.extend_from_slice(inner);
                    inner.clear();
                }
            }

            if directive == 2 {
                if let Some(enc) = self.encoder.take() {
                    let final_bytes = enc.finish().map_err(|_| -EBADMSG)?;
                    self.pending.extend_from_slice(&final_bytes);
                }
                self.ended = true;
            }

            let written = self.drain(output);
            let status = if self.ended && self.pending.is_empty() {
                KWACCEL_STREAM_EOF
            } else if !self.pending.is_empty() {
                KWACCEL_STREAM_MORE_OUT
            } else {
                0
            };
            Ok((consumed, written, status))
        }
    }

    pub(crate) struct Lz4fDecompStream {
        in_buf: Vec<u8>,
        decoder: Option<FrameDecoder<io::Cursor<Vec<u8>>>>,
        done: bool,
    }

    impl Lz4fDecompStream {
        pub(crate) fn new() -> Self {
            Self {
                in_buf: Vec::new(),
                decoder: None,
                done: false,
            }
        }

        pub(crate) fn step(
            &mut self,
            input: &[u8],
            output: &mut [u8],
            is_finish: bool,
        ) -> Result<(usize, usize, u32), i32> {
            if self.done {
                return Ok((0, 0, KWACCEL_STREAM_EOF));
            }
            if !input.is_empty() {
                if self.decoder.is_some() {
                    return Err(-EINVAL);
                }
                self.in_buf.extend_from_slice(input);
            }
            if !is_finish && self.decoder.is_none() {
                return Ok((input.len(), 0, 0));
            }

            let dec = self.decoder.get_or_insert_with(|| {
                let raw = std::mem::take(&mut self.in_buf);
                FrameDecoder::new(io::Cursor::new(raw))
            });

            let mut out_pos = 0usize;
            while out_pos < output.len() {
                match dec.read(&mut output[out_pos..]) {
                    Ok(0) => {
                        self.done = true;
                        break;
                    }
                    Ok(n) => out_pos += n,
                    Err(_) => return Err(-EBADMSG),
                }
            }

            let status = if self.done {
                KWACCEL_STREAM_EOF
            } else if out_pos == output.len() && !output.is_empty() {
                KWACCEL_STREAM_MORE_OUT
            } else {
                0
            };
            Ok((input.len(), out_pos, status))
        }
    }
}

pub(super) mod zstd_codec {
    use zstd::zstd_safe::{self, CCtx, CParameter, DCtx, DParameter, InBuffer, OutBuffer};

    use super::{
        E2BIG, EBADMSG, EINVAL, ENOSPC, EOPNOTSUPP, KWACCEL_MAX_ZSTD_WINDOW_LOG,
        KWACCEL_STREAM_EOF, KWACCEL_STREAM_MORE_OUT,
    };

    const ZSTD_MAGIC: [u8; 4] = [0x28, 0xB5, 0x2F, 0xFD];

    fn map_zstd_err(code: usize) -> i32 {
        let name = zstd_safe::get_error_name(code);
        if name.contains("Destination buffer is too small") {
            -ENOSPC
        } else if name.contains("Frame requires too much memory") {
            -E2BIG
        } else if name.contains("Dictionary mismatch") {
            -EOPNOTSUPP
        } else {
            -EBADMSG
        }
    }

    fn new_cctx(level_param: i32) -> Result<CCtx<'static>, i32> {
        if !(-7..=19).contains(&level_param) {
            return Err(-EINVAL);
        }
        let level = if level_param == 0 { 3 } else { level_param };
        let mut cctx = CCtx::create();
        cctx.set_parameter(CParameter::CompressionLevel(level))
            .map_err(|_| -EINVAL)?;
        cctx.set_parameter(CParameter::WindowLog(KWACCEL_MAX_ZSTD_WINDOW_LOG))
            .map_err(|_| -EINVAL)?;
        cctx.set_parameter(CParameter::ChecksumFlag(true))
            .map_err(|_| -EINVAL)?;
        Ok(cctx)
    }

    fn check_frame_header(hdr: &[u8]) -> Result<(), i32> {
        if hdr.len() >= 5 && hdr[..4] == ZSTD_MAGIC {
            let fhd = hdr[4];
            if (fhd & 0x03) != 0 {
                return Err(-EOPNOTSUPP);
            }
            if (fhd & 0x20) == 0 && hdr.len() >= 6 {
                let wd = hdr[5];
                let shift = 10 + u32::from(wd >> 3);
                if shift >= 63 {
                    return Err(-E2BIG);
                }
                let base = 1u64 << shift;
                let win = base.saturating_add((base >> 3).saturating_mul(u64::from(wd & 7)));
                if win > (1u64 << KWACCEL_MAX_ZSTD_WINDOW_LOG) {
                    return Err(-E2BIG);
                }
            }
        }
        Ok(())
    }

    pub(crate) fn oneshot_compress(src: &[u8], dst: &mut [u8], level: i32) -> Result<usize, i32> {
        new_cctx(level)?.compress2(dst, src).map_err(map_zstd_err)
    }

    pub(crate) fn oneshot_decompress(src: &[u8], dst: &mut [u8]) -> Result<usize, i32> {
        check_frame_header(src)?;
        let frame_size = zstd_safe::find_frame_compressed_size(src).map_err(|_| -EBADMSG)?;
        if frame_size != src.len() {
            return Err(-EBADMSG);
        }
        let mut dctx = DCtx::create();
        dctx.set_parameter(DParameter::WindowLogMax(KWACCEL_MAX_ZSTD_WINDOW_LOG))
            .map_err(|_| -EINVAL)?;
        dctx.decompress(dst, src).map_err(map_zstd_err)
    }

    pub(crate) struct ZstdCompStream {
        cctx: CCtx<'static>,
        ended: bool,
    }

    impl ZstdCompStream {
        pub(crate) fn new(level_param: i32) -> Result<Self, i32> {
            Ok(Self {
                cctx: new_cctx(level_param)?,
                ended: false,
            })
        }

        pub(crate) fn step(
            &mut self,
            input: &[u8],
            output: &mut [u8],
            directive: i32,
        ) -> Result<(usize, usize, u32), i32> {
            use zstd_safe::zstd_sys::ZSTD_EndDirective;
            let end_op = match directive {
                0 => ZSTD_EndDirective::ZSTD_e_continue,
                1 => ZSTD_EndDirective::ZSTD_e_flush,
                2 => ZSTD_EndDirective::ZSTD_e_end,
                _ => return Err(-EINVAL),
            };
            if self.ended {
                return Ok((0, 0, KWACCEL_STREAM_EOF));
            }
            let mut in_buf = InBuffer::around(input);
            let mut out_buf = OutBuffer::around(output);
            let rem = self
                .cctx
                .compress_stream2(&mut out_buf, &mut in_buf, end_op)
                .map_err(map_zstd_err)?;
            let status = if directive == 2 && rem == 0 {
                self.ended = true;
                KWACCEL_STREAM_EOF
            } else if rem > 0 {
                KWACCEL_STREAM_MORE_OUT
            } else {
                0
            };
            Ok((in_buf.pos(), out_buf.pos(), status))
        }
    }

    pub(crate) struct ZstdDecompStream {
        dctx: DCtx<'static>,
        hdr_peek: [u8; 6],
        hdr_len: usize,
        done: bool,
    }

    impl ZstdDecompStream {
        pub(crate) fn new(max_wlog_param: i32) -> Result<Self, i32> {
            let wlog = if max_wlog_param <= 0 {
                KWACCEL_MAX_ZSTD_WINDOW_LOG
            } else {
                (max_wlog_param as u32).min(KWACCEL_MAX_ZSTD_WINDOW_LOG)
            };
            let mut dctx = DCtx::create();
            dctx.set_parameter(DParameter::WindowLogMax(wlog))
                .map_err(|_| -EINVAL)?;
            Ok(Self {
                dctx,
                hdr_peek: [0u8; 6],
                hdr_len: 0,
                done: false,
            })
        }

        pub(crate) fn step(
            &mut self,
            input: &[u8],
            output: &mut [u8],
            is_finish: bool,
        ) -> Result<(usize, usize, u32), i32> {
            if self.done {
                return Ok((0, 0, KWACCEL_STREAM_EOF));
            }
            if self.hdr_len < 6 && !input.is_empty() {
                let take = (6 - self.hdr_len).min(input.len());
                self.hdr_peek[self.hdr_len..self.hdr_len + take].copy_from_slice(&input[..take]);
                self.hdr_len += take;
                if self.hdr_len >= 5 {
                    check_frame_header(&self.hdr_peek[..self.hdr_len])?;
                }
            }
            let out_cap = output.len();
            let (in_pos, out_pos, hint) = {
                let mut in_buf = InBuffer::around(input);
                let mut out_buf = OutBuffer::around(output);
                let hint = self
                    .dctx
                    .decompress_stream(&mut out_buf, &mut in_buf)
                    .map_err(map_zstd_err)?;
                (in_buf.pos(), out_buf.pos(), hint)
            };
            let status = if hint == 0 {
                self.done = true;
                KWACCEL_STREAM_EOF
            } else if out_pos == out_cap && out_cap > 0 {
                KWACCEL_STREAM_MORE_OUT
            } else if is_finish && in_pos == input.len() && out_pos == 0 {
                return Err(-EBADMSG);
            } else {
                0
            };
            Ok((in_pos, out_pos, status))
        }
    }
}
