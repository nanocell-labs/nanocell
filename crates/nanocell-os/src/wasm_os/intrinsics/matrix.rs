// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Nanocell Labs

//! Host-native AI / Matrix / Complex DSP kernels for the Wave-18 [`NativeIntrinsicRegistry`].
//!
//! - On **macOS (`#[cfg(target_os = "macos")]`)**: links Apple's `Accelerate.framework` and
//!   dispatches `sgemm`, `dgemm`, `cgemm`, and `zgemm` directly to `cblas_{s,d,c,z}gemm`
//!   (running directly on Apple Silicon AMX / SME hardware!).
//! - On **Linux & Windows** (and as a cross-checked reference in tests): cache-blocked
//!   portable safe Rust GEMM with identical row-major semantics.
//! - Quantized AI inference kernels: `i8mm_matmul` (`s8 * s8 -> i32`), `bf16_matmul`
//!   (`bf16 * bf16 -> f32`), `ggml_vec_dot_q8_0` (ggml standard 34-byte `block_q8_0`).
//! - Signal processing: `fft_complex_f64` (in-place radix-2 Cooley-Tukey 1D complex FFT).

use std::f64::consts::PI;

/// Flag bit 0 for GEMM / matmul intrinsics: accumulate into existing `C` (`beta = 1`)
/// instead of overwriting `C` (`beta = 0`).
pub const GEMM_FLAG_ACCUMULATE: u64 = 1 << 0;
/// Flag bit 1 for FP GEMM intrinsics (`Sgemm`/`Dgemm`): read `alpha` and `beta` from
/// AArch64 floating-point argument registers `v[0]` and `v[1]` (`s0`/`s1` or `d0`/`d1`).
pub const GEMM_FLAG_ALPHA_BETA_VREGS: u64 = 1 << 1;

const TILE: usize = 32;

// ---------------------------------------------------------------------------
// Apple Silicon Hardware Acceleration (`Accelerate.framework` BLAS)
// ---------------------------------------------------------------------------

#[cfg(target_os = "macos")]
mod accelerate {
    pub(super) const CBLAS_ROW_MAJOR: i32 = 101;
    pub(super) const CBLAS_NO_TRANS: i32 = 111;

    #[link(name = "Accelerate", kind = "framework")]
    unsafe extern "C" {
        pub(super) fn cblas_sgemm(
            order: i32,
            trans_a: i32,
            trans_b: i32,
            m: i32,
            n: i32,
            k: i32,
            alpha: f32,
            a: *const f32,
            lda: i32,
            b: *const f32,
            ldb: i32,
            beta: f32,
            c: *mut f32,
            ldc: i32,
        );

        pub(super) fn cblas_dgemm(
            order: i32,
            trans_a: i32,
            trans_b: i32,
            m: i32,
            n: i32,
            k: i32,
            alpha: f64,
            a: *const f64,
            lda: i32,
            b: *const f64,
            ldb: i32,
            beta: f64,
            c: *mut f64,
            ldc: i32,
        );

        pub(super) fn cblas_cgemm(
            order: i32,
            trans_a: i32,
            trans_b: i32,
            m: i32,
            n: i32,
            k: i32,
            alpha: *const [f32; 2],
            a: *const [f32; 2],
            lda: i32,
            b: *const [f32; 2],
            ldb: i32,
            beta: *const [f32; 2],
            c: *mut [f32; 2],
            ldc: i32,
        );

        pub(super) fn cblas_zgemm(
            order: i32,
            trans_a: i32,
            trans_b: i32,
            m: i32,
            n: i32,
            k: i32,
            alpha: *const [f64; 2],
            a: *const [f64; 2],
            lda: i32,
            b: *const [f64; 2],
            ldb: i32,
            beta: *const [f64; 2],
            c: *mut [f64; 2],
            ldc: i32,
        );
    }
}

// ---------------------------------------------------------------------------
// Cache-blocked Portable Rust GEMM (Linux / Windows + test reference)
// ---------------------------------------------------------------------------

/// Portable cache-blocked row-major FP32 GEMM: `C = alpha * (A * B) + beta * C`.
#[allow(clippy::too_many_arguments)]
pub fn sgemm_portable(
    m: usize,
    n: usize,
    k: usize,
    alpha: f32,
    a: &[f32],
    b: &[f32],
    beta: f32,
    c: &mut [f32],
) {
    debug_assert_eq!(a.len(), m * k);
    debug_assert_eq!(b.len(), k * n);
    debug_assert_eq!(c.len(), m * n);

    if beta == 0.0 {
        c.fill(0.0);
    } else if beta != 1.0 {
        for v in c.iter_mut() {
            *v *= beta;
        }
    }
    if m == 0 || n == 0 || k == 0 || alpha == 0.0 {
        return;
    }

    for ii in (0..m).step_by(TILE) {
        let i_end = (ii + TILE).min(m);
        for kk in (0..k).step_by(TILE) {
            let k_end = (kk + TILE).min(k);
            for jj in (0..n).step_by(TILE) {
                let j_end = (jj + TILE).min(n);
                for i in ii..i_end {
                    let c_row = &mut c[i * n + jj..i * n + j_end];
                    let a_row = &a[i * k..i * k + k];
                    for p in kk..k_end {
                        let a_ip = alpha * a_row[p];
                        let b_row = &b[p * n + jj..p * n + j_end];
                        for (c_val, &b_val) in c_row.iter_mut().zip(b_row.iter()) {
                            *c_val = a_ip.mul_add(b_val, *c_val);
                        }
                    }
                }
            }
        }
    }
}

/// Portable cache-blocked row-major FP64 GEMM: `C = alpha * (A * B) + beta * C`.
#[allow(clippy::too_many_arguments)]
pub fn dgemm_portable(
    m: usize,
    n: usize,
    k: usize,
    alpha: f64,
    a: &[f64],
    b: &[f64],
    beta: f64,
    c: &mut [f64],
) {
    debug_assert_eq!(a.len(), m * k);
    debug_assert_eq!(b.len(), k * n);
    debug_assert_eq!(c.len(), m * n);

    if beta == 0.0 {
        c.fill(0.0);
    } else if beta != 1.0 {
        for v in c.iter_mut() {
            *v *= beta;
        }
    }
    if m == 0 || n == 0 || k == 0 || alpha == 0.0 {
        return;
    }

    for ii in (0..m).step_by(TILE) {
        let i_end = (ii + TILE).min(m);
        for kk in (0..k).step_by(TILE) {
            let k_end = (kk + TILE).min(k);
            for jj in (0..n).step_by(TILE) {
                let j_end = (jj + TILE).min(n);
                for i in ii..i_end {
                    let c_row = &mut c[i * n + jj..i * n + j_end];
                    let a_row = &a[i * k..i * k + k];
                    for p in kk..k_end {
                        let a_ip = alpha * a_row[p];
                        let b_row = &b[p * n + jj..p * n + j_end];
                        for (c_val, &b_val) in c_row.iter_mut().zip(b_row.iter()) {
                            *c_val = a_ip.mul_add(b_val, *c_val);
                        }
                    }
                }
            }
        }
    }
}

/// Portable cache-blocked row-major complex FP32 GEMM (`[re, im]` interleaved):
/// `C = alpha * (A * B) + beta * C`.
#[allow(clippy::too_many_arguments)]
pub fn cgemm_portable(
    m: usize,
    n: usize,
    k: usize,
    alpha: [f32; 2],
    a: &[[f32; 2]],
    b: &[[f32; 2]],
    beta: [f32; 2],
    c: &mut [[f32; 2]],
) {
    debug_assert_eq!(a.len(), m * k);
    debug_assert_eq!(b.len(), k * n);
    debug_assert_eq!(c.len(), m * n);

    if beta == [0.0, 0.0] {
        c.fill([0.0, 0.0]);
    } else if beta != [1.0, 0.0] {
        for v in c.iter_mut() {
            let re = v[0] * beta[0] - v[1] * beta[1];
            let im = v[0] * beta[1] + v[1] * beta[0];
            *v = [re, im];
        }
    }
    if m == 0 || n == 0 || k == 0 || alpha == [0.0, 0.0] {
        return;
    }

    for ii in (0..m).step_by(TILE) {
        let i_end = (ii + TILE).min(m);
        for kk in (0..k).step_by(TILE) {
            let k_end = (kk + TILE).min(k);
            for jj in (0..n).step_by(TILE) {
                let j_end = (jj + TILE).min(n);
                for i in ii..i_end {
                    let c_row = &mut c[i * n + jj..i * n + j_end];
                    let a_row = &a[i * k..i * k + k];
                    for p in kk..k_end {
                        let a_raw = a_row[p];
                        let ar = alpha[0] * a_raw[0] - alpha[1] * a_raw[1];
                        let ai = alpha[0] * a_raw[1] + alpha[1] * a_raw[0];
                        let b_row = &b[p * n + jj..p * n + j_end];
                        for (c_val, &b_val) in c_row.iter_mut().zip(b_row.iter()) {
                            c_val[0] += ar * b_val[0] - ai * b_val[1];
                            c_val[1] += ar * b_val[1] + ai * b_val[0];
                        }
                    }
                }
            }
        }
    }
}

/// Portable cache-blocked row-major complex FP64 GEMM (`[re, im]` interleaved):
/// `C = alpha * (A * B) + beta * C`.
#[allow(clippy::too_many_arguments)]
pub fn zgemm_portable(
    m: usize,
    n: usize,
    k: usize,
    alpha: [f64; 2],
    a: &[[f64; 2]],
    b: &[[f64; 2]],
    beta: [f64; 2],
    c: &mut [[f64; 2]],
) {
    debug_assert_eq!(a.len(), m * k);
    debug_assert_eq!(b.len(), k * n);
    debug_assert_eq!(c.len(), m * n);

    if beta == [0.0, 0.0] {
        c.fill([0.0, 0.0]);
    } else if beta != [1.0, 0.0] {
        for v in c.iter_mut() {
            let re = v[0] * beta[0] - v[1] * beta[1];
            let im = v[0] * beta[1] + v[1] * beta[0];
            *v = [re, im];
        }
    }
    if m == 0 || n == 0 || k == 0 || alpha == [0.0, 0.0] {
        return;
    }

    for ii in (0..m).step_by(TILE) {
        let i_end = (ii + TILE).min(m);
        for kk in (0..k).step_by(TILE) {
            let k_end = (kk + TILE).min(k);
            for jj in (0..n).step_by(TILE) {
                let j_end = (jj + TILE).min(n);
                for i in ii..i_end {
                    let c_row = &mut c[i * n + jj..i * n + j_end];
                    let a_row = &a[i * k..i * k + k];
                    for p in kk..k_end {
                        let a_raw = a_row[p];
                        let ar = alpha[0] * a_raw[0] - alpha[1] * a_raw[1];
                        let ai = alpha[0] * a_raw[1] + alpha[1] * a_raw[0];
                        let b_row = &b[p * n + jj..p * n + j_end];
                        for (c_val, &b_val) in c_row.iter_mut().zip(b_row.iter()) {
                            c_val[0] += ar * b_val[0] - ai * b_val[1];
                            c_val[1] += ar * b_val[1] + ai * b_val[0];
                        }
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Dispatched GEMM Entry Points (Accelerate AMX/SME on macOS, Portable elsewhere)
// ---------------------------------------------------------------------------

/// Row-major FP32 GEMM (`C = alpha * A * B + beta * C`).
/// Dispatches directly to Apple `Accelerate` `cblas_sgemm` on macOS.
#[allow(clippy::too_many_arguments)]
pub fn sgemm(
    m: usize,
    n: usize,
    k: usize,
    alpha: f32,
    a: &[f32],
    b: &[f32],
    beta: f32,
    c: &mut [f32],
) {
    if m == 0 || n == 0 {
        return;
    }
    #[cfg(target_os = "macos")]
    {
        if k > 0
            && let (Ok(mi), Ok(ni), Ok(ki)) = (i32::try_from(m), i32::try_from(n), i32::try_from(k))
        {
            // SAFETY: Slice lengths (`m*k`, `k*n`, `m*n`) are validated by callers before entry,
            // and `cblas_sgemm` reads `a`/`b` and writes `c` strictly within those dimensions.
            unsafe {
                accelerate::cblas_sgemm(
                    accelerate::CBLAS_ROW_MAJOR,
                    accelerate::CBLAS_NO_TRANS,
                    accelerate::CBLAS_NO_TRANS,
                    mi,
                    ni,
                    ki,
                    alpha,
                    a.as_ptr(),
                    ki,
                    b.as_ptr(),
                    ni,
                    beta,
                    c.as_mut_ptr(),
                    ni,
                );
            }
            return;
        }
    }
    sgemm_portable(m, n, k, alpha, a, b, beta, c);
}

/// Row-major FP64 GEMM (`C = alpha * A * B + beta * C`).
/// Dispatches directly to Apple `Accelerate` `cblas_dgemm` on macOS.
#[allow(clippy::too_many_arguments)]
pub fn dgemm(
    m: usize,
    n: usize,
    k: usize,
    alpha: f64,
    a: &[f64],
    b: &[f64],
    beta: f64,
    c: &mut [f64],
) {
    if m == 0 || n == 0 {
        return;
    }
    #[cfg(target_os = "macos")]
    {
        if k > 0
            && let (Ok(mi), Ok(ni), Ok(ki)) = (i32::try_from(m), i32::try_from(n), i32::try_from(k))
        {
            // SAFETY: Slice lengths (`m*k`, `k*n`, `m*n`) are validated by callers before entry.
            unsafe {
                accelerate::cblas_dgemm(
                    accelerate::CBLAS_ROW_MAJOR,
                    accelerate::CBLAS_NO_TRANS,
                    accelerate::CBLAS_NO_TRANS,
                    mi,
                    ni,
                    ki,
                    alpha,
                    a.as_ptr(),
                    ki,
                    b.as_ptr(),
                    ni,
                    beta,
                    c.as_mut_ptr(),
                    ni,
                );
            }
            return;
        }
    }
    dgemm_portable(m, n, k, alpha, a, b, beta, c);
}

/// Row-major complex FP32 GEMM (`[re, im]` interleaved).
/// Dispatches directly to Apple `Accelerate` `cblas_cgemm` on macOS.
#[allow(clippy::too_many_arguments)]
pub fn cgemm(
    m: usize,
    n: usize,
    k: usize,
    alpha: [f32; 2],
    a: &[[f32; 2]],
    b: &[[f32; 2]],
    beta: [f32; 2],
    c: &mut [[f32; 2]],
) {
    if m == 0 || n == 0 {
        return;
    }
    #[cfg(target_os = "macos")]
    {
        if k > 0
            && let (Ok(mi), Ok(ni), Ok(ki)) = (i32::try_from(m), i32::try_from(n), i32::try_from(k))
        {
            // SAFETY: Slice lengths (`m*k`, `k*n`, `m*n`) are validated by callers before entry.
            unsafe {
                accelerate::cblas_cgemm(
                    accelerate::CBLAS_ROW_MAJOR,
                    accelerate::CBLAS_NO_TRANS,
                    accelerate::CBLAS_NO_TRANS,
                    mi,
                    ni,
                    ki,
                    &alpha,
                    a.as_ptr(),
                    ki,
                    b.as_ptr(),
                    ni,
                    &beta,
                    c.as_mut_ptr(),
                    ni,
                );
            }
            return;
        }
    }
    cgemm_portable(m, n, k, alpha, a, b, beta, c);
}

/// Row-major complex FP64 GEMM (`[re, im]` interleaved).
/// Dispatches directly to Apple `Accelerate` `cblas_zgemm` on macOS.
#[allow(clippy::too_many_arguments)]
pub fn zgemm(
    m: usize,
    n: usize,
    k: usize,
    alpha: [f64; 2],
    a: &[[f64; 2]],
    b: &[[f64; 2]],
    beta: [f64; 2],
    c: &mut [[f64; 2]],
) {
    if m == 0 || n == 0 {
        return;
    }
    #[cfg(target_os = "macos")]
    {
        if k > 0
            && let (Ok(mi), Ok(ni), Ok(ki)) = (i32::try_from(m), i32::try_from(n), i32::try_from(k))
        {
            // SAFETY: Slice lengths (`m*k`, `k*n`, `m*n`) are validated by callers before entry.
            unsafe {
                accelerate::cblas_zgemm(
                    accelerate::CBLAS_ROW_MAJOR,
                    accelerate::CBLAS_NO_TRANS,
                    accelerate::CBLAS_NO_TRANS,
                    mi,
                    ni,
                    ki,
                    &alpha,
                    a.as_ptr(),
                    ki,
                    b.as_ptr(),
                    ni,
                    &beta,
                    c.as_mut_ptr(),
                    ni,
                );
            }
            return;
        }
    }
    zgemm_portable(m, n, k, alpha, a, b, beta, c);
}

// ---------------------------------------------------------------------------
// Quantized & BFloat16 AI Kernels
// ---------------------------------------------------------------------------

/// Signed 8-bit quantized matrix multiply: `C_i32 = A_i8 * B_i8` (+ `C` when `accumulate`).
pub fn i8mm_matmul(
    m: usize,
    n: usize,
    k: usize,
    a: &[i8],
    b: &[i8],
    c: &mut [i32],
    accumulate: bool,
) {
    debug_assert_eq!(a.len(), m * k);
    debug_assert_eq!(b.len(), k * n);
    debug_assert_eq!(c.len(), m * n);

    if !accumulate {
        c.fill(0);
    }
    if m == 0 || n == 0 || k == 0 {
        return;
    }

    for ii in (0..m).step_by(TILE) {
        let i_end = (ii + TILE).min(m);
        for kk in (0..k).step_by(TILE) {
            let k_end = (kk + TILE).min(k);
            for jj in (0..n).step_by(TILE) {
                let j_end = (jj + TILE).min(n);
                for i in ii..i_end {
                    let c_row = &mut c[i * n + jj..i * n + j_end];
                    let a_row = &a[i * k..i * k + k];
                    for p in kk..k_end {
                        let a_ip = i32::from(a_row[p]);
                        let b_row = &b[p * n + jj..p * n + j_end];
                        for (c_val, &b_val) in c_row.iter_mut().zip(b_row.iter()) {
                            *c_val = c_val.wrapping_add(a_ip.wrapping_mul(i32::from(b_val)));
                        }
                    }
                }
            }
        }
    }
}

/// Convert raw IEEE BFloat16 bits (`u16`) to `f32`.
#[inline(always)]
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

/// Convert `f32` to IEEE BFloat16 bits (`u16`, round-to-nearest-even).
#[inline(always)]
pub fn f32_to_bf16(v: f32) -> u16 {
    let bits = v.to_bits();
    if v.is_nan() {
        return ((bits >> 16) as u16) | 0x0040;
    }
    let lsb = (bits >> 16) & 1;
    let rounded = bits.wrapping_add(0x7fff + lsb);
    (rounded >> 16) as u16
}

/// BFloat16 matrix multiply (`A_bf16 * B_bf16 -> C_f32`, accumulating into `C` when `accumulate`).
pub fn bf16_matmul(
    m: usize,
    n: usize,
    k: usize,
    a: &[u16],
    b: &[u16],
    c: &mut [f32],
    accumulate: bool,
) {
    debug_assert_eq!(a.len(), m * k);
    debug_assert_eq!(b.len(), k * n);
    debug_assert_eq!(c.len(), m * n);

    if m == 0 || n == 0 || k == 0 {
        if !accumulate {
            c.fill(0.0);
        }
        return;
    }

    // For larger matrices on macOS, unpack bf16 -> f32 and run on Apple AMX via `sgemm`.
    #[cfg(target_os = "macos")]
    if m.saturating_mul(n).saturating_mul(k) >= 4096 {
        let a_f32: Vec<f32> = a.iter().map(|&x| bf16_to_f32(x)).collect();
        let b_f32: Vec<f32> = b.iter().map(|&x| bf16_to_f32(x)).collect();
        let beta = if accumulate { 1.0 } else { 0.0 };
        sgemm(m, n, k, 1.0, &a_f32, &b_f32, beta, c);
        return;
    }

    if !accumulate {
        c.fill(0.0);
    }
    for ii in (0..m).step_by(TILE) {
        let i_end = (ii + TILE).min(m);
        for kk in (0..k).step_by(TILE) {
            let k_end = (kk + TILE).min(k);
            for jj in (0..n).step_by(TILE) {
                let j_end = (jj + TILE).min(n);
                for i in ii..i_end {
                    let c_row = &mut c[i * n + jj..i * n + j_end];
                    let a_row = &a[i * k..i * k + k];
                    for p in kk..k_end {
                        let a_ip = bf16_to_f32(a_row[p]);
                        let b_row = &b[p * n + jj..p * n + j_end];
                        for (c_val, &b_val) in c_row.iter_mut().zip(b_row.iter()) {
                            *c_val = a_ip.mul_add(bf16_to_f32(b_val), *c_val);
                        }
                    }
                }
            }
        }
    }
}

/// Exact IEEE 754 binary16 (`f16`) to `f32` conversion (handles normal, subnormal, zero, inf, NaN).
#[inline]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exp = u32::from((bits >> 10) & 0x1f);
    let mant = u32::from(bits & 0x03ff);

    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        // Subnormal binary16 -> normalize to binary32
        let mut m = mant;
        let mut e = 127 - 14;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03ff;
        return f32::from_bits(sign | (e << 23) | (m << 13));
    }
    if exp == 0x1f {
        // Inf or NaN
        return f32::from_bits(sign | (0xff << 23) | (mant << 13));
    }
    let e32 = exp + (127 - 15);
    f32::from_bits(sign | (e32 << 23) | (mant << 13))
}

/// `ggml` Q8_0 block byte size: 2-byte `f16` scale `d` + 32-byte `[i8; 32]` quants `qs`.
pub const GGML_Q8_0_BLOCK_BYTES: usize = 34;
/// Number of quantized elements per `ggml` Q8_0 block.
pub const GGML_QK8_0: usize = 32;

/// Quantized `ggml_vec_dot_q8_0_q8_0` dot product over `n` elements (`n % 32 == 0`).
pub fn ggml_vec_dot_q8_0(n: usize, vx: &[u8], vy: &[u8]) -> Result<f32, ()> {
    if !n.is_multiple_of(GGML_QK8_0) {
        return Err(());
    }
    let nb = n / GGML_QK8_0;
    let expected = nb.checked_mul(GGML_Q8_0_BLOCK_BYTES).ok_or(())?;
    if vx.len() < expected || vy.len() < expected {
        return Err(());
    }

    let mut sumf = 0.0f32;
    for b in 0..nb {
        let bx = &vx[b * GGML_Q8_0_BLOCK_BYTES..(b + 1) * GGML_Q8_0_BLOCK_BYTES];
        let by = &vy[b * GGML_Q8_0_BLOCK_BYTES..(b + 1) * GGML_Q8_0_BLOCK_BYTES];
        let dx = f16_to_f32(u16::from_le_bytes([bx[0], bx[1]]));
        let dy = f16_to_f32(u16::from_le_bytes([by[0], by[1]]));
        let mut sumi = 0i32;
        for j in 0..GGML_QK8_0 {
            sumi += i32::from(bx[2 + j] as i8) * i32::from(by[2 + j] as i8);
        }
        sumf += (sumi as f32) * (dx * dy);
    }
    Ok(sumf)
}

// ---------------------------------------------------------------------------
// 1D Complex FP64 Radix-2 Cooley-Tukey FFT
// ---------------------------------------------------------------------------

/// In-place 1D radix-2 Cooley-Tukey complex FP64 FFT over interleaved `[re, im]` pairs.
/// - `inverse == false`: forward DFT `X[k] = sum_{n=0}^{N-1} x[n] * exp(-2*pi*i*k*n/N)`.
/// - `inverse == true`: inverse DFT `x[n] = (1/N) * sum_{k=0}^{N-1} X[k] * exp(+2*pi*i*k*n/N)`.
///
/// Requires `data.len()` to be a non-zero power of two.
pub fn fft_complex_f64(data: &mut [[f64; 2]], inverse: bool) -> Result<(), ()> {
    let n = data.len();
    if n == 0 || !n.is_power_of_two() {
        return Err(());
    }
    if n == 1 {
        return Ok(());
    }

    // Bit-reversal permutation
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while (j & bit) != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            data.swap(i, j);
        }
    }

    let sign = if inverse { 1.0 } else { -1.0 };
    let mut len = 2usize;
    while len <= n {
        let half = len >> 1;
        let angle = sign * (2.0 * PI / (len as f64));
        let wlen_re = angle.cos();
        let wlen_im = angle.sin();
        for start in (0..n).step_by(len) {
            let mut w_re = 1.0f64;
            let mut w_im = 0.0f64;
            for k in 0..half {
                let u = data[start + k];
                let v = data[start + k + half];
                let t_re = w_re * v[0] - w_im * v[1];
                let t_im = w_re * v[1] + w_im * v[0];
                data[start + k] = [u[0] + t_re, u[1] + t_im];
                data[start + k + half] = [u[0] - t_re, u[1] - t_im];
                let next_w_re = w_re * wlen_re - w_im * wlen_im;
                let next_w_im = w_re * wlen_im + w_im * wlen_re;
                w_re = next_w_re;
                w_im = next_w_im;
            }
        }
        len <<= 1;
    }

    if inverse {
        let inv_n = 1.0 / (n as f64);
        for slot in data.iter_mut() {
            slot[0] *= inv_n;
            slot[1] *= inv_n;
        }
    }
    Ok(())
}
