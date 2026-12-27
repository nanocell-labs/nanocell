// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Nanocell Labs

//! Host-native checksum & compression kernels for the Wave-18 [`NativeIntrinsicRegistry`].
//!
//! Zero new dependencies:
//! - `crc32_ieee`: hardware SIMD via `flate2::Crc` (`zlib-rs`) + GF(2) `crc32_combine` for
//!   arbitrary non-zero initial CRC seeds.
//! - `crc32c_castagnoli`: slicing-by-8 portable safe Rust (`const fn` table generation,
//!   100% cross-platform with zero unstable intrinsics).
//! - `zlib_compress_buffer` / `zlib_decompress_buffer`: via `flate2` (`zlib-rs`).
//! - `zstd_compress_buffer` / `zstd_decompress_buffer`: via `zstd::bulk`.

use flate2::{Compress, Compression, Crc, Decompress, FlushCompress, FlushDecompress, Status};

// ---------------------------------------------------------------------------
// CRC32 IEEE (ISO 3309 / zlib) — hardware-accelerated via `flate2::Crc`
// ---------------------------------------------------------------------------

const CRC32_IEEE_POLY: u32 = 0xedb8_8320;

#[inline]
fn gf2_matrix_times(mat: &[u32; 32], mut vec: u32) -> u32 {
    let mut sum = 0u32;
    let mut i = 0usize;
    while vec != 0 {
        if (vec & 1) != 0 {
            sum ^= mat[i];
        }
        vec >>= 1;
        i += 1;
    }
    sum
}

#[inline]
fn gf2_matrix_square(square: &mut [u32; 32], mat: &[u32; 32]) {
    for n in 0..32 {
        square[n] = gf2_matrix_times(mat, mat[n]);
    }
}

/// Standard zlib GF(2) `crc32_combine(crc1, crc2, len2)`: returns `CRC32(A || B)` given
/// `crc1 = CRC32(A)`, `crc2 = CRC32(B)`, and `len2 = B.len()`.
fn crc32_ieee_combine(mut crc1: u32, crc2: u32, mut len2: usize) -> u32 {
    if len2 == 0 {
        return crc1;
    }
    let mut odd = [0u32; 32];
    let mut even = [0u32; 32];
    odd[0] = CRC32_IEEE_POLY;
    let mut row = 1u32;
    for slot in odd.iter_mut().skip(1) {
        *slot = row;
        row <<= 1;
    }
    gf2_matrix_square(&mut even, &odd);
    gf2_matrix_square(&mut odd, &even);

    loop {
        gf2_matrix_square(&mut even, &odd);
        if (len2 & 1) != 0 {
            crc1 = gf2_matrix_times(&even, crc1);
        }
        len2 >>= 1;
        if len2 == 0 {
            break;
        }
        gf2_matrix_square(&mut odd, &even);
        if (len2 & 1) != 0 {
            crc1 = gf2_matrix_times(&odd, crc1);
        }
        len2 >>= 1;
        if len2 == 0 {
            break;
        }
    }
    crc1 ^ crc2
}

/// Compute CRC32 IEEE (ISO 3309 / zlib) over `data` starting from initial `init_crc`.
#[inline]
pub fn crc32_ieee(init_crc: u32, data: &[u8]) -> u32 {
    if data.is_empty() {
        return init_crc;
    }
    let mut hasher = Crc::new();
    hasher.update(data);
    let part = hasher.sum();
    if init_crc == 0 {
        part
    } else {
        crc32_ieee_combine(init_crc, part, data.len())
    }
}

// ---------------------------------------------------------------------------
// CRC32C Castagnoli (iSCSI / SSE4.2 / ARMv8 polynomial 0x82F63B78) — Slicing-by-8
// ---------------------------------------------------------------------------

const CRC32C_POLY: u32 = 0x82f6_3b78;

const fn build_crc32c_tables() -> [[u32; 256]; 8] {
    let mut t = [[0u32; 256]; 8];
    let mut i = 0usize;
    while i < 256 {
        let mut crc = i as u32;
        let mut b = 0;
        while b < 8 {
            if (crc & 1) != 0 {
                crc = (crc >> 1) ^ CRC32C_POLY;
            } else {
                crc >>= 1;
            }
            b += 1;
        }
        t[0][i] = crc;
        i += 1;
    }
    let mut k = 1usize;
    while k < 8 {
        let mut j = 0usize;
        while j < 256 {
            let prev = t[k - 1][j];
            t[k][j] = (prev >> 8) ^ t[0][(prev & 0xff) as usize];
            j += 1;
        }
        k += 1;
    }
    t
}

static CRC32C_TABLES: [[u32; 256]; 8] = build_crc32c_tables();

/// Slicing-by-8 Castagnoli CRC32C (RFC 3720 / iSCSI) over `data` starting from `init_crc`.
pub fn crc32c_castagnoli(init_crc: u32, data: &[u8]) -> u32 {
    let mut crc = !init_crc;
    let t = &CRC32C_TABLES;
    let (chunks, tail) = data.as_chunks::<8>();
    for chunk in chunks {
        let lo = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]) ^ crc;
        let hi = u32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
        crc = t[7][(lo & 0xff) as usize]
            ^ t[6][((lo >> 8) & 0xff) as usize]
            ^ t[5][((lo >> 16) & 0xff) as usize]
            ^ t[4][(lo >> 24) as usize]
            ^ t[3][(hi & 0xff) as usize]
            ^ t[2][((hi >> 8) & 0xff) as usize]
            ^ t[1][((hi >> 16) & 0xff) as usize]
            ^ t[0][(hi >> 24) as usize];
    }
    for &b in tail {
        crc = (crc >> 8) ^ t[0][((crc ^ u32::from(b)) & 0xff) as usize];
    }
    !crc
}

// ---------------------------------------------------------------------------
// Zlib one-shot buffer compress / decompress (`flate2` / `zlib-rs`)
// ---------------------------------------------------------------------------

/// Compress `src` into `dst` as a standard RFC 1950 zlib stream at `level` (`-1` = default,
/// `0..=9` explicit). Returns written byte count or `Err(errno)` (`-22` EINVAL, `-28` ENOSPC).
pub fn zlib_compress_buffer(src: &[u8], dst: &mut [u8], level: i32) -> Result<usize, i32> {
    let comp = match level {
        -1 => Compression::default(),
        0..=9 => Compression::new(level as u32),
        _ => return Err(-22),
    };
    let mut encoder = Compress::new(comp, true);
    let status = encoder
        .compress(src, dst, FlushCompress::Finish)
        .map_err(|_| -5)?;
    match status {
        Status::StreamEnd => Ok(encoder.total_out() as usize),
        Status::Ok | Status::BufError => Err(-28), // -ENOSPC (dst buffer too small)
    }
}

/// Decompress a standard RFC 1950 zlib stream from `src` into `dst`.
/// Returns written byte count or `Err(errno)` (`-28` ENOSPC, `-74` EBADMSG).
pub fn zlib_decompress_buffer(src: &[u8], dst: &mut [u8]) -> Result<usize, i32> {
    let mut decoder = Decompress::new(true);
    let status = decoder
        .decompress(src, dst, FlushDecompress::Finish)
        .map_err(|_| -74)?;
    match status {
        Status::StreamEnd => Ok(decoder.total_out() as usize),
        Status::Ok | Status::BufError => Err(-28),
    }
}

// ---------------------------------------------------------------------------
// Zstd one-shot buffer compress / decompress (`zstd::bulk`)
// ---------------------------------------------------------------------------

/// Compress `src` into `dst` as a standard Zstd frame at `level` (`0` = default).
/// Returns written byte count or `Err(errno)`.
pub fn zstd_compress_buffer(src: &[u8], dst: &mut [u8], level: i32) -> Result<usize, i32> {
    if !(-7..=22).contains(&level) {
        return Err(-22);
    }
    zstd::bulk::compress_to_buffer(src, dst, level).map_err(|_| -28)
}

/// Decompress a standard Zstd frame from `src` into `dst`.
/// Returns written byte count or `Err(errno)`.
pub fn zstd_decompress_buffer(src: &[u8], dst: &mut [u8]) -> Result<usize, i32> {
    zstd::bulk::decompress_to_buffer(src, dst).map_err(|_| -74)
}
