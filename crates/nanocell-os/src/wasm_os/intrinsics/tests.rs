// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Nanocell Labs

use std::sync::Arc;
use std::sync::atomic::{AtomicU8, Ordering};

use super::compress::{
    crc32_ieee, crc32c_castagnoli, zlib_compress_buffer, zlib_decompress_buffer,
    zstd_compress_buffer, zstd_decompress_buffer,
};
use super::crypto::{
    aes128_ctr_xor, aes256_ctr_xor, aes256_gcm_open, aes256_gcm_seal, chacha20_xor, ghash_pmull,
    sha256_block, sha256_oneshot, sha512_oneshot,
};
use super::matrix::{
    GEMM_FLAG_ACCUMULATE, GEMM_FLAG_ALPHA_BETA_VREGS, GGML_Q8_0_BLOCK_BYTES, bf16_matmul,
    cgemm, cgemm_portable, dgemm, dgemm_portable, f16_to_f32, f32_to_bf16, fft_complex_f64,
    ggml_vec_dot_q8_0, i8mm_matmul, sgemm, sgemm_portable, zgemm, zgemm_portable,
};
use super::{
    GUEST_PAGE_SIZE, GuestMemError, GuestMemView, HW_PERM_READ, HW_PERM_RO_CODE, HW_PERM_WRITE,
    IntrinsicId, IntrinsicRegs, NativeIntrinsicRegistry, PTE_A, PTE_D, PTE_R, PTE_U, PTE_V, PTE_W,
    PTE_X, dispatch_intrinsic, normalize_build_id_bytes, parse_build_id_hex,
    parse_native_intrinsics_env,
};

fn hex_to_bytes(s: &str) -> Vec<u8> {
    let clean: String = s.chars().filter(|c| !c.is_whitespace()).collect();
    assert!(clean.len().is_multiple_of(2));
    (0..clean.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&clean[i..i + 2], 16).unwrap())
        .collect()
}

fn bytes_to_hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// Helper mock guest memory with a 1-to-1 `guest_va` aperture + `hw_perm[]` table in `mem0`.
struct MockGuestMem {
    mem0: Vec<AtomicU8>,
    guest_va: Vec<AtomicU8>,
    hw_perm_base: usize,
}

impl MockGuestMem {
    fn new(guest_va_bytes: usize) -> Self {
        let hw_perm_base = 0x10000usize;
        let mem0_len = hw_perm_base + (guest_va_bytes >> 12) + 4096;
        let mem0 = (0..mem0_len).map(|_| AtomicU8::new(0)).collect();
        let guest_va = (0..guest_va_bytes).map(|_| AtomicU8::new(0)).collect();
        Self {
            mem0,
            guest_va,
            hw_perm_base,
        }
    }

    fn set_page_perm(&self, page_va: u64, perm: u8) {
        let vpn = (page_va >> 12) as usize;
        self.mem0[self.hw_perm_base + vpn].store(perm, Ordering::Release);
    }

    fn set_range_perm(&self, va: u64, len: usize, perm: u8) {
        if len == 0 {
            return;
        }
        let first = va >> 12;
        let last = (va + len as u64 - 1) >> 12;
        for vpn in first..=last {
            self.mem0[self.hw_perm_base + vpn as usize].store(perm, Ordering::Release);
        }
    }

    fn write_raw(&self, va: u64, data: &[u8]) {
        let base = va as usize;
        for (i, &b) in data.iter().enumerate() {
            self.guest_va[base + i].store(b, Ordering::Relaxed);
        }
    }

    fn read_raw(&self, va: u64, len: usize) -> Vec<u8> {
        let base = va as usize;
        (0..len)
            .map(|i| self.guest_va[base + i].load(Ordering::Relaxed))
            .collect()
    }

    fn view(&self) -> GuestMemView<'_> {
        GuestMemView::new(&self.mem0, Some(&self.guest_va), self.hw_perm_base, 0, 0)
    }
}

// ---------------------------------------------------------------------------
// 1. Crypto Kernel Bit-Exact RFC / NIST Verification
// ---------------------------------------------------------------------------

#[test]
fn crypto_sha256_oneshot_and_block_nist_vectors() {
    assert_eq!(
        bytes_to_hex(&sha256_oneshot(b"")),
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    );
    assert_eq!(
        bytes_to_hex(&sha256_oneshot(b"abc")),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );
    assert_eq!(
        bytes_to_hex(&sha256_oneshot(
            b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"
        )),
        "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
    );

    // Verify `sha256_block` against FIPS 180-4 padded "abc" single block.
    let mut state: [u32; 8] = [
        0x6a09_e667,
        0xbb67_ae85,
        0x3c6e_f372,
        0xa54f_f53a,
        0x510e_527f,
        0x9b05_688c,
        0x1f83_d9ab,
        0x5be0_cd19,
    ];
    let mut blk = [0u8; 64];
    blk[0..3].copy_from_slice(b"abc");
    blk[3] = 0x80;
    blk[56..64].copy_from_slice(&(24u64).to_be_bytes());
    sha256_block(&mut state, &[blk]);
    let mut digest = [0u8; 32];
    for i in 0..8 {
        digest[i * 4..i * 4 + 4].copy_from_slice(&state[i].to_be_bytes());
    }
    assert_eq!(digest, sha256_oneshot(b"abc"));
}

#[test]
fn crypto_sha512_oneshot_nist_vectors() {
    assert_eq!(
        bytes_to_hex(&sha512_oneshot(b"")),
        "cf83e1357eefb8bdf1542850d66d8007d620e4050b5715dc83f4a921d36ce9ce\
         47d0d13c5d85f2b0ff8318d2877eec2f63b931bd47417a81a538327af927da3e"
    );
    assert_eq!(
        bytes_to_hex(&sha512_oneshot(b"abc")),
        "ddaf35a193617abacc417349ae20413112e6fa4e89a97ea20a9eeee64b55d39a\
         2192992a274fc1a836ba3c23a3feebbd454d4423643ce80e2a9ac94fa54ca49f"
    );
}

#[test]
fn crypto_chacha20_xor_rfc8439_vector_and_multiblock() {
    // RFC 8439 Section 2.4.2 exact test vector
    let key: [u8; 32] = (0u8..32).collect::<Vec<_>>().try_into().unwrap();
    let nonce: [u8; 12] = [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x4a, 0x00, 0x00, 0x00, 0x00];
    let plaintext = b"Ladies and Gentlemen of the class of '99: If I could offer you only one tip for the future, sunscreen would be it.";
    let expected = hex_to_bytes(
        "6e2e359a2568f98041ba0728dd0d6981\
         e97e7aec1d4360c20a27afccfd9fae0b\
         f91b65c5524733ab8f593dabcd62b357\
         1639d624e65152ab8f530c359f0861d8\
         07ca0dbf500d6a6156a38e088a22b65e\
         52bc514d16ccf806818ce91ab7793736\
         5af90bbf74a35be6b40b8eedf2785e42\
         874d",
    );
    let mut ct = vec![0u8; plaintext.len()];
    chacha20_xor(&key, &nonce, 1, plaintext, &mut ct);
    assert_eq!(ct, expected);

    // Multi-block (> 256 bytes, exercises 4-block unrolled loop) roundtrip & chunk invariance
    let big_pt: Vec<u8> = (0..1037).map(|i| ((i * 73 + 19) & 0xff) as u8).collect();
    let mut big_ct = vec![0u8; big_pt.len()];
    let mut big_rt = vec![0u8; big_pt.len()];
    chacha20_xor(&key, &nonce, 7, &big_pt, &mut big_ct);
    chacha20_xor(&key, &nonce, 7, &big_ct, &mut big_rt);
    assert_eq!(big_rt, big_pt);

    // Block-by-block comparison against single-block path
    let mut block_ct = vec![0u8; big_pt.len()];
    for (blk_idx, chunk) in big_pt.chunks(64).enumerate() {
        chacha20_xor(
            &key,
            &nonce,
            7 + blk_idx as u32,
            chunk,
            &mut block_ct[blk_idx * 64..blk_idx * 64 + chunk.len()],
        );
    }
    assert_eq!(big_ct, block_ct);
}

#[test]
fn crypto_aes128_and_aes256_ctr_nist_sp800_38a_vectors() {
    // NIST SP 800-38A F.5.1 CTR-AES128.Encrypt
    let key128: [u8; 16] = hex_to_bytes("2b7e151628aed2a6abf7158809cf4f3c")
        .try_into()
        .unwrap();
    let iv: [u8; 16] = hex_to_bytes("f0f1f2f3f4f5f6f7f8f9fafbfcfdfeff")
        .try_into()
        .unwrap();
    let pt = hex_to_bytes(
        "6bc1bee22e409f96e93d7e117393172a\
         ae2d8a571e03ac9c9eb76fac45af8e51\
         30c81c46a35ce411e5fbc1191a0a52ef\
         f69f2445df4f9b17ad2b417be66c3710",
    );
    let expected128 = hex_to_bytes(
        "874d6191b620e3261bef6864990db6ce\
         9806f66b7970fdff8617187bb9fffdff\
         5ae4df3edbd5d35e5b4f09020db03eab\
         1e031dda2fbe03d1792170a0f3009cee",
    );
    let mut out = vec![0u8; pt.len()];
    aes128_ctr_xor(&key128, &iv, &pt, &mut out);
    assert_eq!(out, expected128);

    // NIST SP 800-38A F.5.5 CTR-AES256.Encrypt
    let key256: [u8; 32] =
        hex_to_bytes("603deb1015ca71be2b73aef0857d77811f352c073b6108d72d9810a30914dff4")
            .try_into()
            .unwrap();
    let expected256 = hex_to_bytes(
        "601ec313775789a5b7a7f504bbf3d228\
         f443e3ca4d62b59aca84e990cacaf5c5\
         2b0930daa23de94ce87017ba2d84988d\
         dfc9c58db67aada613c2dd08457941a6",
    );
    aes256_ctr_xor(&key256, &iv, &pt, &mut out);
    assert_eq!(out, expected256);

    // Verify `ring` hardware fast-path (`ctr32 = 0, 1, 2` on large 1024-byte buffer) matches
    // single-block incremental CTR bit-for-bit!
    for start_ctr in [0u32, 1, 2] {
        let mut iv_fast = [0x11u8; 16];
        iv_fast[12..16].copy_from_slice(&start_ctr.to_be_bytes());
        let data: Vec<u8> = (0..1027).map(|i| (i * 31 + 7) as u8).collect();
        let mut ct_fast = vec![0u8; data.len()];
        aes256_ctr_xor(&key256, &iv_fast, &data, &mut ct_fast);

        let mut ct_blocks = vec![0u8; data.len()];
        for (idx, chunk) in data.chunks(16).enumerate() {
            let mut iv_blk = iv_fast;
            iv_blk[12..16].copy_from_slice(&(start_ctr + idx as u32).to_be_bytes());
            aes256_ctr_xor(
                &key256,
                &iv_blk,
                chunk,
                &mut ct_blocks[idx * 16..idx * 16 + chunk.len()],
            );
        }
        assert_eq!(ct_fast, ct_blocks, "AES-256-CTR mismatch for start_ctr={start_ctr}");
    }
}

#[test]
fn crypto_aes256_gcm_and_ghash_nist_vectors() {
    // NIST SP 800-38D Test Case 15 (AES-256-GCM, 96-bit IV, 64-byte PT, empty AAD)
    let key = [0u8; 32];
    let nonce = [0u8; 12];
    let pt = [0u8; 16];
    let mut ct = [0u8; 16];
    let tag = aes256_gcm_seal(&key, &nonce, &[], &pt, &mut ct).unwrap();
    assert_eq!(bytes_to_hex(&ct), "cea7403d4d606b6e074ec5d3baf39d18");
    assert_eq!(bytes_to_hex(&tag), "d0d1c8a799996bf0265b98b5d48ab919");

    let mut rt = [0u8; 16];
    assert!(aes256_gcm_open(&key, &nonce, &[], &ct, &tag, &mut rt).unwrap());
    assert_eq!(rt, pt);

    // Tampered tag must fail authentication and zero plaintext.
    let mut bad_tag = tag;
    bad_tag[0] ^= 0x01;
    assert!(!aes256_gcm_open(&key, &nonce, &[], &ct, &bad_tag, &mut rt).unwrap());
    assert_eq!(rt, [0u8; 16]);

    // Verify `ghash_pmull` against NIST SP 800-38D Test Case 15 GHASH step:
    // H = AES_256_ECB(K=0, 0) = dc95c078a2408989ad48a21492842087
    // GHASH(H, [ct, len_block(0, 128)]) ^ AES_256_ECB(K=0, J0) == tag!
    let h: [u8; 16] = hex_to_bytes("dc95c078a2408989ad48a21492842087")
        .try_into()
        .unwrap();
    let mut len_blk = [0u8; 16];
    len_blk[8..16].copy_from_slice(&(128u64).to_be_bytes());
    let mut ghash_state = [0u8; 16];
    ghash_pmull(&h, &mut ghash_state, &[ct, len_blk]);
    // Compute E_K(J0) using AES-256-CTR with iv = nonce || 0x00000001 on 16 zero bytes
    let mut j0 = [0u8; 16];
    j0[15] = 1;
    let mut ek_j0 = [0u8; 16];
    aes256_ctr_xor(&key, &j0, &[0u8; 16], &mut ek_j0);
    let mut derived_tag = [0u8; 16];
    for i in 0..16 {
        derived_tag[i] = ghash_state[i] ^ ek_j0[i];
    }
    assert_eq!(derived_tag, tag);
}

// ---------------------------------------------------------------------------
// 2. Compression & Checksum Kernel Verification
// ---------------------------------------------------------------------------

#[test]
fn compress_crc32_ieee_and_crc32c_castagnoli_vectors() {
    assert_eq!(crc32_ieee(0, b"123456789"), 0xcbf4_3926);
    assert_eq!(crc32_ieee(0, b""), 0);
    // Incremental chaining with arbitrary initial seed
    let part1 = crc32_ieee(0, b"1234");
    let full = crc32_ieee(part1, b"56789");
    assert_eq!(full, 0xcbf4_3926);
    let big: Vec<u8> = (0..4099).map(|i| (i * 29 + 3) as u8).collect();
    assert_eq!(
        crc32_ieee(crc32_ieee(0, &big[..1337]), &big[1337..]),
        crc32_ieee(0, &big)
    );

    // RFC 3720 Castagnoli CRC32C vectors
    assert_eq!(crc32c_castagnoli(0, b"123456789"), 0xe306_9283);
    assert_eq!(crc32c_castagnoli(0, &[0u8; 32]), 0x8a91_36aa);
    assert_eq!(crc32c_castagnoli(0, &[0xffu8; 32]), 0x62a8_ab43);
    let asc: Vec<u8> = (0u8..32).collect();
    assert_eq!(crc32c_castagnoli(0, &asc), 0x46dd_794e);
    let desc: Vec<u8> = (0u8..32).rev().collect();
    assert_eq!(crc32c_castagnoli(0, &desc), 0x113f_db5c);
    // Incremental chaining across slicing-by-8 boundaries
    assert_eq!(
        crc32c_castagnoli(crc32c_castagnoli(0, &big[..777]), &big[777..]),
        crc32c_castagnoli(0, &big)
    );
}

#[test]
fn compress_zlib_and_zstd_roundtrip() {
    let payload: Vec<u8> = b"nanocell wave-18 native intrinsic registry benchmark payload! "
        .repeat(200);
    let mut zbuf = vec![0u8; payload.len() + 256];
    let zlen = zlib_compress_buffer(&payload, &mut zbuf, 6).unwrap();
    assert!(zlen > 0 && zlen < payload.len() / 5);
    let mut out = vec![0u8; payload.len() + 64];
    let dlen = zlib_decompress_buffer(&zbuf[..zlen], &mut out).unwrap();
    assert_eq!(&out[..dlen], payload.as_slice());

    // Too-small output buffer returns -ENOSPC (-28)
    let mut tiny = [0u8; 4];
    assert_eq!(zlib_compress_buffer(&payload, &mut tiny, 6), Err(-28));

    // Zstd roundtrip
    let mut sbuf = vec![0u8; payload.len() + 256];
    let slen = zstd_compress_buffer(&payload, &mut sbuf, 3).unwrap();
    assert!(slen > 0 && slen < payload.len() / 10);
    let mut sout = vec![0u8; payload.len() + 64];
    let sdlen = zstd_decompress_buffer(&sbuf[..slen], &mut sout).unwrap();
    assert_eq!(&sout[..sdlen], payload.as_slice());
}

// ---------------------------------------------------------------------------
// 3. Matrix / Quantized AI / Complex DSP Verification
// ---------------------------------------------------------------------------

#[test]
fn matrix_gemm_sgemm_dgemm_cgemm_zgemm_exact_and_accelerate_cross_check() {
    let (m, n, k) = (17, 19, 23);
    let a_f32: Vec<f32> = (0..m * k).map(|i| ((i % 13) as f32 - 6.0) * 0.25).collect();
    let b_f32: Vec<f32> = (0..k * n).map(|i| ((i % 11) as f32 - 5.0) * 0.5).collect();
    let mut c_accel = vec![1.5f32; m * n];
    let mut c_port = vec![1.5f32; m * n];
    sgemm(m, n, k, 2.0, &a_f32, &b_f32, 0.5, &mut c_accel);
    sgemm_portable(m, n, k, 2.0, &a_f32, &b_f32, 0.5, &mut c_port);
    for (x, y) in c_accel.iter().zip(c_port.iter()) {
        assert!((x - y).abs() < 1e-4, "sgemm mismatch: {x} vs {y}");
    }

    let a_f64: Vec<f64> = (0..m * k).map(|i| ((i % 13) as f64 - 6.0) * 0.25).collect();
    let b_f64: Vec<f64> = (0..k * n).map(|i| ((i % 11) as f64 - 5.0) * 0.5).collect();
    let mut d_accel = vec![-2.0f64; m * n];
    let mut d_port = vec![-2.0f64; m * n];
    dgemm(m, n, k, 1.5, &a_f64, &b_f64, 1.0, &mut d_accel);
    dgemm_portable(m, n, k, 1.5, &a_f64, &b_f64, 1.0, &mut d_port);
    for (x, y) in d_accel.iter().zip(d_port.iter()) {
        assert!((x - y).abs() < 1e-11, "dgemm mismatch: {x} vs {y}");
    }

    // Complex FP32 & FP64 GEMM
    let a_c32: Vec<[f32; 2]> = (0..m * k)
        .map(|i| [((i % 7) as f32) - 3.0, ((i % 5) as f32) - 2.0])
        .collect();
    let b_c32: Vec<[f32; 2]> = (0..k * n)
        .map(|i| [((i % 9) as f32) - 4.0, ((i % 3) as f32) - 1.0])
        .collect();
    let mut cc_accel = vec![[0.0f32; 2]; m * n];
    let mut cc_port = vec![[0.0f32; 2]; m * n];
    cgemm(m, n, k, [1.0, 0.0], &a_c32, &b_c32, [0.0, 0.0], &mut cc_accel);
    cgemm_portable(m, n, k, [1.0, 0.0], &a_c32, &b_c32, [0.0, 0.0], &mut cc_port);
    for (x, y) in cc_accel.iter().zip(cc_port.iter()) {
        assert!((x[0] - y[0]).abs() < 1e-3 && (x[1] - y[1]).abs() < 1e-3);
    }

    let a_c64: Vec<[f64; 2]> = a_c32
        .iter()
        .map(|&[r, i]| [f64::from(r), f64::from(i)])
        .collect();
    let b_c64: Vec<[f64; 2]> = b_c32
        .iter()
        .map(|&[r, i]| [f64::from(r), f64::from(i)])
        .collect();
    let mut cz_accel = vec![[0.0f64; 2]; m * n];
    let mut cz_port = vec![[0.0f64; 2]; m * n];
    zgemm(m, n, k, [1.0, 0.0], &a_c64, &b_c64, [0.0, 0.0], &mut cz_accel);
    zgemm_portable(m, n, k, [1.0, 0.0], &a_c64, &b_c64, [0.0, 0.0], &mut cz_port);
    for (x, y) in cz_accel.iter().zip(cz_port.iter()) {
        assert!((x[0] - y[0]).abs() < 1e-10 && (x[1] - y[1]).abs() < 1e-10);
    }
}

#[test]
fn matrix_i8mm_bf16_q8_0_and_fft_kernels() {
    // I8MM: 2x3 * 3x2
    let a_i8: [i8; 6] = [1, -2, 3, -4, 5, -6];
    let b_i8: [i8; 6] = [7, -8, 9, 10, -11, 12];
    let mut c_i32 = [100i32; 4];
    i8mm_matmul(2, 2, 3, &a_i8, &b_i8, &mut c_i32, false);
    assert_eq!(c_i32, [-44, 8, 83, 10]);
    i8mm_matmul(2, 2, 3, &a_i8, &b_i8, &mut c_i32, true);
    assert_eq!(c_i32, [-88, 16, 166, 20]);

    // BF16 matmul (including 20x20x20 = 8000 ops exercising AMX unpack path on macOS)
    let (m, n, k) = (20, 20, 20);
    let a_bf: Vec<u16> = (0..m * k).map(|i| f32_to_bf16(((i % 5) as f32) - 2.0)).collect();
    let b_bf: Vec<u16> = (0..k * n).map(|i| f32_to_bf16(((i % 3) as f32) - 1.0)).collect();
    let mut c_bf = vec![0.0f32; m * n];
    bf16_matmul(m, n, k, &a_bf, &b_bf, &mut c_bf, false);
    for i in 0..m {
        for j in 0..n {
            let mut acc = 0.0f32;
            for p in 0..k {
                let av = f32::from_bits(u32::from(a_bf[i * k + p]) << 16);
                let bv = f32::from_bits(u32::from(b_bf[p * n + j]) << 16);
                acc += av * bv;
            }
            assert!((c_bf[i * n + j] - acc).abs() < 1e-4);
        }
    }

    // GGML Q8_0 dot product: 2 blocks (64 elements)
    // f16(0.5) = 0x3800, f16(0.25) = 0x3400, f16(2.0) = 0x4000
    assert_eq!(f16_to_f32(0x3800), 0.5);
    assert_eq!(f16_to_f32(0x3400), 0.25);
    let mut vx = vec![0u8; 2 * GGML_Q8_0_BLOCK_BYTES];
    let mut vy = vec![0u8; 2 * GGML_Q8_0_BLOCK_BYTES];
    vx[0..2].copy_from_slice(&0x3800u16.to_le_bytes()); // dx0 = 0.5
    vy[0..2].copy_from_slice(&0x4000u16.to_le_bytes()); // dy0 = 2.0
    for j in 0..32 {
        vx[2 + j] = 2u8;
        vy[2 + j] = 3u8;
    }
    vx[34..36].copy_from_slice(&0x3400u16.to_le_bytes()); // dx1 = 0.25
    vy[34..36].copy_from_slice(&0x3800u16.to_le_bytes()); // dy1 = 0.5
    for j in 0..32 {
        vx[36 + j] = (-4i8) as u8;
        vy[36 + j] = 5u8;
    }
    // block0: 32 * (2*3) * (0.5*2.0) = 192.0
    // block1: 32 * (-4*5) * (0.25*0.5) = -640 * 0.125 = -80.0
    // total = 112.0
    let dot = ggml_vec_dot_q8_0(64, &vx, &vy).unwrap();
    assert!((dot - 112.0).abs() < 1e-6);

    // 1D Complex FP64 FFT vs naive DFT + Parseval + IFFT roundtrip
    let n = 64;
    let orig: Vec<[f64; 2]> = (0..n)
        .map(|i| [((i as f64) * 0.37).sin(), ((i as f64) * 0.19).cos()])
        .collect();
    let mut buf = orig.clone();
    fft_complex_f64(&mut buf, false).unwrap();

    // Compare against direct O(N^2) DFT
    for (k_idx, &got) in buf.iter().enumerate() {
        let mut re = 0.0;
        let mut im = 0.0;
        for (n_idx, &[xr, xi]) in orig.iter().enumerate() {
            let angle = -2.0 * std::f64::consts::PI * (k_idx * n_idx) as f64 / (n as f64);
            let (s, c) = angle.sin_cos();
            re += xr * c - xi * s;
            im += xr * s + xi * c;
        }
        assert!((got[0] - re).abs() < 1e-10 && (got[1] - im).abs() < 1e-10);
    }

    // IFFT roundtrip
    fft_complex_f64(&mut buf, true).unwrap();
    for (a, b) in buf.iter().zip(orig.iter()) {
        assert!((a[0] - b[0]).abs() < 1e-12 && (a[1] - b[1]).abs() < 1e-12);
    }
    assert!(fft_complex_f64(&mut [[0.0; 2]; 6], false).is_err());
}

// ---------------------------------------------------------------------------
// 4. GuestMemView Safety, RO Rejection, Buffer Caps, Sv48 Fallback, Registry
// ---------------------------------------------------------------------------

#[test]
fn guest_mem_view_safety_unmapped_ro_cap_overflow_and_all_or_nothing() {
    let mock = MockGuestMem::new(16 * 4096);
    // Page 2 (0x2000) is RW, Page 3 (0x3000) is RO, Page 4 (0x4000) is unmapped.
    mock.set_page_perm(0x2000, HW_PERM_READ | HW_PERM_WRITE);
    mock.set_page_perm(0x3000, HW_PERM_READ);
    mock.set_page_perm(0x5000, HW_PERM_READ | HW_PERM_RO_CODE);

    mock.write_raw(0x2000, &[0xaa; 4096]);
    mock.write_raw(0x3000, &[0xbb; 4096]);
    let view = mock.view().with_max_buf_bytes(8192);

    // Unmapped VA & null page cleanly fail
    assert_eq!(view.read_vec(0x0, 16), Err(GuestMemError::Unmapped));
    assert_eq!(view.read_vec(0x4000, 16), Err(GuestMemError::Unmapped));

    // Overflow & cap enforcement
    assert_eq!(view.read_vec(u64::MAX - 4, 16), Err(GuestMemError::Overflow));
    assert_eq!(view.read_vec(0x2000, 8193), Err(GuestMemError::BufferTooLarge));

    // Direct write to RO page or RO-code page is rejected and leaves memory intact!
    assert_eq!(
        view.write_bytes(0x3000, &[0xcc; 32]),
        Err(GuestMemError::PermissionDenied)
    );
    assert_eq!(
        view.write_bytes(0x5000, &[0xcc; 32]),
        Err(GuestMemError::PermissionDenied)
    );
    assert_eq!(mock.read_raw(0x3000, 32), vec![0xbb; 32]);

    // Cross-page write starting on RW page (0x2ff0) crossing into RO page (0x3000):
    // MUST reject BEFORE writing a single byte to page 0x2000!
    assert_eq!(
        view.write_bytes(0x2ff0, &[0xdd; 32]),
        Err(GuestMemError::PermissionDenied)
    );
    assert_eq!(mock.read_raw(0x2ff0, 16), vec![0xaa; 16]);
    assert_eq!(mock.read_raw(0x3000, 16), vec![0xbb; 16]);

    // Dispatching `Sha256OneShot` with an RO output pointer must cleanly fail & leave RO intact.
    let mut regs = IntrinsicRegs {
        x: [0x2000, 64, 0x3000, 0, 0, 0, 0, 0],
        ..IntrinsicRegs::default()
    };
    assert_eq!(
        dispatch_intrinsic(IntrinsicId::Sha256OneShot, &mut regs, &view),
        Err(GuestMemError::PermissionDenied)
    );
    assert_eq!(mock.read_raw(0x3000, 32), vec![0xbb; 32]);
}

#[test]
fn guest_mem_view_sv48_fallback_rw_ro_exec_and_cross_page() {
    // Build a minimal Sv48 4-level page table in `mem0` with NO `guest_va` (HW-MMU inactive).
    let mem0: Vec<AtomicU8> = (0..16 * 4096).map(|_| AtomicU8::new(0)).collect();
    let write_u64 = |off: usize, val: u64| {
        let bytes = val.to_le_bytes();
        for i in 0..8 {
            mem0[off + i].store(bytes[i], Ordering::Relaxed);
        }
    };
    let phys_base = 0x1000u64;
    let l3_pa = 0x1000u64;
    let l2_pa = 0x2000u64;
    let l1_pa = 0x3000u64;
    let l0_pa = 0x4000u64;
    let data_rw_pa = 0x5000u64;
    let data_ro_pa = 0x6000u64;
    let data_rx_pa = 0x7000u64;

    let make_ptr_pte = |pa: u64| PTE_V | ((pa >> 12) << 10);
    let make_leaf_pte = |pa: u64, flags: u64| PTE_V | PTE_U | flags | ((pa >> 12) << 10);

    // Map VAs 0x10000 (RW), 0x11000 (RO), 0x12000 (RWX -> write denied for SMC safety!)
    write_u64((phys_base + l3_pa) as usize, make_ptr_pte(l2_pa));
    write_u64((phys_base + l2_pa) as usize, make_ptr_pte(l1_pa));
    write_u64((phys_base + l1_pa) as usize, make_ptr_pte(l0_pa));
    write_u64(
        (phys_base + l0_pa) as usize + 0x10 * 8,
        make_leaf_pte(data_rw_pa, PTE_R | PTE_W | PTE_A | PTE_D),
    );
    write_u64(
        (phys_base + l0_pa) as usize + 0x11 * 8,
        make_leaf_pte(data_ro_pa, PTE_R | PTE_A),
    );
    write_u64(
        (phys_base + l0_pa) as usize + 0x12 * 8,
        make_leaf_pte(data_rx_pa, PTE_R | PTE_W | PTE_X | PTE_A | PTE_D),
    );

    // Pre-populate RO page with sentinel
    for i in 0..32 {
        mem0[(phys_base + data_ro_pa) as usize + i].store(0x55, Ordering::Relaxed);
    }

    let view = GuestMemView::new(&mem0, None, 0, phys_base, l3_pa);
    view.write_bytes(0x10000, b"hello sv48!").unwrap();
    assert_eq!(view.read_vec(0x10000, 11).unwrap(), b"hello sv48!");

    // Cross-page read spanning RW (0x10ff8..0x11000) + RO (0x11000..0x11008) succeeds!
    view.write_bytes(0x10ff8, &[0x44; 8]).unwrap();
    let cross = view.read_vec(0x10ff8, 16).unwrap();
    assert_eq!(&cross[..8], &[0x44; 8]);
    assert_eq!(&cross[8..], &[0x55; 8]);

    // Cross-page write spanning RW -> RO fails atomically without mutating 0x10ff8!
    assert_eq!(
        view.write_bytes(0x10ff8, &[0x99; 16]),
        Err(GuestMemError::PermissionDenied)
    );
    assert_eq!(view.read_vec(0x10ff8, 8).unwrap(), vec![0x44; 8]);

    // Executable RWX page write is denied via Sv48 fallback (SMC safety)
    assert_eq!(
        view.write_bytes(0x12000, &[0x77; 8]),
        Err(GuestMemError::PermissionDenied)
    );
    // Unmapped page fails cleanly
    assert_eq!(view.read_vec(0x13000, 8), Err(GuestMemError::Unmapped));
}

#[test]
fn env_parsing_and_registry_manifest_loading() {
    assert!(parse_native_intrinsics_env(None));
    assert!(parse_native_intrinsics_env(Some("1")));
    assert!(parse_native_intrinsics_env(Some("true")));
    assert!(parse_native_intrinsics_env(Some("on")));
    assert!(!parse_native_intrinsics_env(Some("0")));
    assert!(!parse_native_intrinsics_env(Some("false")));
    assert!(!parse_native_intrinsics_env(Some("OFF")));
    assert!(!parse_native_intrinsics_env(Some("no")));

    let reg = NativeIntrinsicRegistry::new();
    assert!(reg.is_empty());

    let bid_hex = "0123456789abcdef0123456789abcdef01234567"; // 20-byte GNU SHA-1 build-id
    let bid_bytes = parse_build_id_hex(bid_hex).unwrap();
    assert_eq!(
        normalize_build_id_bytes(&hex_to_bytes(bid_hex)).unwrap(),
        bid_bytes
    );

    let manifest_json = r#"{
        "entries": [
            {"build_id": "0123456789abcdef0123456789abcdef01234567", "offset": "0x401000", "intrinsic": "sha256_one_shot", "symbol": "sha256"},
            {"build_id": "0123456789abcdef0123456789abcdef01234567", "offset": 4198656, "intrinsic": "dgemm"}
        ]
    }"#;
    let count = reg.load_manifest_json(manifest_json).unwrap();
    assert_eq!(count, 2);
    assert_eq!(reg.len(), 2);
    assert_eq!(
        reg.lookup(bid_bytes, 0x401000),
        Some(IntrinsicId::Sha256OneShot)
    );
    assert_eq!(reg.lookup(bid_bytes, 0x401100), Some(IntrinsicId::Dgemm));
    assert_eq!(reg.unregister(bid_bytes, 0x401000), Some(IntrinsicId::Sha256OneShot));
    assert_eq!(reg.lookup(bid_bytes, 0x401000), None);
}

#[test]
fn dispatch_all_intrinsics_through_guest_mem_view() {
    let mock = MockGuestMem::new(32 * GUEST_PAGE_SIZE as usize);
    mock.set_range_perm(0x2000, 28 * 4096, HW_PERM_READ | HW_PERM_WRITE);
    let view = mock.view();

    // 1. Sha256OneShot
    mock.write_raw(0x2000, b"abc");
    let mut regs = IntrinsicRegs {
        x: [0x2000, 3, 0x3000, 0, 0, 0, 0, 0],
        ..IntrinsicRegs::default()
    };
    assert_eq!(dispatch_intrinsic(IntrinsicId::Sha256OneShot, &mut regs, &view), Ok(0));
    assert_eq!(mock.read_raw(0x3000, 32), sha256_oneshot(b"abc"));

    // 2. Crc32Ieee & Crc32cCastagnoli
    mock.write_raw(0x2000, b"123456789");
    let mut regs = IntrinsicRegs {
        x: [0, 0x2000, 9, 0, 0, 0, 0, 0],
        ..IntrinsicRegs::default()
    };
    assert_eq!(
        dispatch_intrinsic(IntrinsicId::Crc32Ieee, &mut regs, &view),
        Ok(0xcbf4_3926)
    );
    assert_eq!(
        dispatch_intrinsic(IntrinsicId::Crc32cCastagnoli, &mut regs, &view),
        Ok(0xe306_9283)
    );

    // 3. Dgemm with GEMM_FLAG_ALPHA_BETA_VREGS (2x2)
    let a = [1.0f64, 2.0, 3.0, 4.0];
    let b = [5.0f64, 6.0, 7.0, 8.0];
    let c_init = [10.0f64, 10.0, 10.0, 10.0];
    let to_bytes = |s: &[f64]| s.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>();
    mock.write_raw(0x4000, &to_bytes(&a));
    mock.write_raw(0x5000, &to_bytes(&b));
    mock.write_raw(0x6000, &to_bytes(&c_init));
    let mut regs = IntrinsicRegs {
        x: [2, 2, 2, 0x4000, 0x5000, 0x6000, GEMM_FLAG_ALPHA_BETA_VREGS, 0],
        v_lo: [2.0f64.to_bits(), 0.5f64.to_bits()],
        wrote_v0: false,
    };
    assert_eq!(dispatch_intrinsic(IntrinsicId::Dgemm, &mut regs, &view), Ok(0));
    let got_bytes = mock.read_raw(0x6000, 32);
    let got: Vec<f64> = got_bytes
        .as_chunks::<8>()
        .0
        .iter()
        .map(|&c| f64::from_le_bytes(c))
        .collect();
    // 2 * [[19, 22], [43, 50]] + 0.5 * [[10, 10], [10, 10]] = [[43, 49], [91, 105]]
    assert_eq!(got, vec![43.0, 49.0, 91.0, 105.0]);

    // 4. Dgemm with GEMM_FLAG_ACCUMULATE
    let mut regs = IntrinsicRegs {
        x: [2, 2, 2, 0x4000, 0x5000, 0x6000, GEMM_FLAG_ACCUMULATE, 0],
        ..IntrinsicRegs::default()
    };
    assert_eq!(dispatch_intrinsic(IntrinsicId::Dgemm, &mut regs, &view), Ok(0));
    let got2: Vec<f64> = mock
        .read_raw(0x6000, 32)
        .as_chunks::<8>()
        .0
        .iter()
        .map(|&c| f64::from_le_bytes(c))
        .collect();
    assert_eq!(got2, vec![62.0, 71.0, 134.0, 155.0]);

    // 5. Zlib & Zstd buffer roundtrip via dispatch
    let payload = b"Wave-18 native intrinsic dispatch compression test ".repeat(20);
    mock.write_raw(0x7000, &payload);
    let mut regs = IntrinsicRegs {
        x: [0x7000, payload.len() as u64, 0x8000, 4096, 3, 0, 0, 0],
        ..IntrinsicRegs::default()
    };
    let zstd_len = dispatch_intrinsic(IntrinsicId::ZstdCompressBuffer, &mut regs, &view).unwrap();
    assert!(zstd_len > 0 && (zstd_len as usize) < payload.len());
    let mut regs = IntrinsicRegs {
        x: [0x8000, zstd_len, 0x9000, 4096, 0, 0, 0, 0],
        ..IntrinsicRegs::default()
    };
    let dec_len = dispatch_intrinsic(IntrinsicId::ZstdDecompressBuffer, &mut regs, &view).unwrap();
    assert_eq!(mock.read_raw(0x9000, dec_len as usize), payload);

    // 6. GgmlVecDotQ8_0 with out_ptr == 0 returns in v_lo[0]
    let mut vx = [0u8; 34];
    let mut vy = [0u8; 34];
    vx[0..2].copy_from_slice(&0x3c00u16.to_le_bytes()); // 1.0
    vy[0..2].copy_from_slice(&0x3c00u16.to_le_bytes()); // 1.0
    vx[2..34].fill(2u8);
    vy[2..34].fill(3u8);
    mock.write_raw(0xa000, &vx);
    mock.write_raw(0xb000, &vy);
    let mut regs = IntrinsicRegs {
        x: [32, 0, 0xa000, 0xb000, 0, 0, 0, 0],
        ..IntrinsicRegs::default()
    };
    let bits = dispatch_intrinsic(IntrinsicId::GgmlVecDotQ8_0, &mut regs, &view).unwrap();
    assert!(regs.wrote_v0);
    assert_eq!(f32::from_bits(bits as u32), 192.0);
    assert_eq!(f32::from_bits(regs.v_lo[0] as u32), 192.0);
}

// ---------------------------------------------------------------------------
// 5. Full Wave-18 VmState Slot Dispatch, PGD Isolation, Opt-Out & Unmap Test
// ---------------------------------------------------------------------------

#[test]
fn wave18_native_intrinsic_slot_dispatch_pgd_isolation_opt_out_and_unmap() {
    use crate::wasm_os::accel::{
        KW_ELF_BUILD_ID_MAX, KW_ELF_EV_EXEC_MAP, KW_ELF_EV_UNMAP_OR_SMC,
        KW_ELF_NOTIFY_F_HAS_BUILD_ID, KW_ELF_NOTIFY_MAGIC, KW_ELF_NOTIFY_VERSION, KwElfNotifyEvent,
    };
    use crate::wasm_os::aot_pack::{KW_REGS_PC_OFF, KW_REGS_X_OFF};
    use crate::wasm_os::jit::kwemu_meta::{FnFragmentMeta, append_fn_meta_section};
    use crate::wasm_os::vm::wave18_intrinsic_test_harness;

    let build_id_hex = "deadbeefcafebabe0102030405060708090a0b0c";
    let build_id_bytes = parse_build_id_hex(build_id_hex).unwrap();
    let reg = Arc::new(NativeIntrinsicRegistry::new());
    reg.register(build_id_bytes, 0x401000, IntrinsicId::Sha256OneShot);
    reg.register(build_id_bytes, 0x401200, IntrinsicId::Crc32Ieee);

    // Helper to synthesize a minimal `kwemu` JIT block carrying `"kwemu.fn"` with `entry_pc`.
    let make_block = |entry_pc: u64| -> Vec<u8> {
        use wasm_encoder::{
            CodeSection, EntityType, ExportKind, ExportSection, Function, FunctionSection,
            ImportSection, Instruction, MemoryType as EncMemoryType, Module as EncModule,
            TypeSection, ValType,
        };
        let mut m = EncModule::new();
        let mut types = TypeSection::new();
        types.ty().function(
            [ValType::I64, ValType::I64, ValType::I64, ValType::I64],
            [ValType::I64],
        );
        m.section(&types);
        let mut imports = ImportSection::new();
        imports.import(
            "env",
            "memory",
            EntityType::Memory(EncMemoryType {
                minimum: 1,
                maximum: Some(65_536),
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
        let mut f = Function::new([]);
        f.instruction(&Instruction::LocalGet(3));
        f.instruction(&Instruction::I64Const(8));
        f.instruction(&Instruction::I64Shl);
        f.instruction(&Instruction::End);
        code.function(&f);
        m.section(&code);
        let meta = FnFragmentMeta::inferred_legacy(&[entry_pc], 16);
        append_fn_meta_section(&m.finish(), &meta).unwrap()
    };

    let mut ev_bid = [0u8; KW_ELF_BUILD_ID_MAX];
    ev_bid[..20].copy_from_slice(&hex_to_bytes(build_id_hex));
    let pgd_a = 0x10000u64;
    let pgd_b = 0x9999_0000u64;
    let load_bias = 0x0001_0000u64;
    let map_ev = KwElfNotifyEvent {
        magic: KW_ELF_NOTIFY_MAGIC,
        version: KW_ELF_NOTIFY_VERSION,
        event_kind: KW_ELF_EV_EXEC_MAP,
        elf_type: 3,
        build_id_len: 20,
        flags: KW_ELF_NOTIFY_F_HAS_BUILD_ID,
        mm_pgd: pgd_a,
        load_bias,
        text_start: load_bias + 0x400000,
        text_len: 0x10000,
        file_offset: 0,
        pid: 42,
        _reserved: 0,
        build_id: ev_bid,
    };
    let unmap_ev = KwElfNotifyEvent {
        event_kind: KW_ELF_EV_UNMAP_OR_SMC,
        ..map_ev.clone()
    };

    let sha_block = make_block(load_bias + 0x401000);
    let crc_block = make_block(load_bias + 0x401200);
    wave18_intrinsic_test_harness(
        Arc::clone(&reg),
        map_ev,
        unmap_ev,
        pgd_a,
        pgd_b,
        &sha_block,
        &crc_block,
        KW_REGS_X_OFF,
        KW_REGS_PC_OFF,
    );
}

/// Live Linux 7.4 E2E verification & benchmark inside [`crate::wasm_os::WasmOsSandbox`].
///
/// Invoked with:
/// - `NANOCELL_BENCH_BUNDLE=/path/to/unkernel-headless.wasm`
/// - `NANOCELL_BENCH_CACHE=/path/to/cache` (optional, reuses precompiled `.cwasm`)
/// - `NANOCELL_BENCH_ELF=/path/to/bench_a64`
/// - `NANOCELL_OS_NATIVE_INTRINSICS_MANIFEST=/path/to/manifest.json`
/// - `NANOCELL_OS_HW_MMU=1`
/// - `NANOCELL_OS_NATIVE_INTRINSICS=0|1`
#[test]
#[ignore]
fn live_linux_native_intrinsic_e2e_bench() {
    use std::collections::BTreeMap;
    use std::path::PathBuf;
    use std::time::Instant;

    use nanocell_common::{
        NetworkPolicy, OsCommand, OsExecRequest, OsPersistSetting, WasmOsConfig, new_shared_vfs,
    };
    use nanocell_vfs::{MemoryVfs, MkdirOptions, Vfs, WriteFileOptions};

    use crate::wasm_os::{WasmOsSandbox, WasmOsSandboxParams};

    let bundle_path = PathBuf::from(
        std::env::var("NANOCELL_BENCH_BUNDLE")
            .expect("set NANOCELL_BENCH_BUNDLE to unkernel-headless.wasm"),
    );
    let elf_path = PathBuf::from(
        std::env::var("NANOCELL_BENCH_ELF").expect("set NANOCELL_BENCH_ELF to static aarch64 ELF"),
    );
    let cache_dir = std::env::var("NANOCELL_BENCH_CACHE")
        .ok()
        .map(PathBuf::from);
    let elf_bytes = std::fs::read(&elf_path).expect("read guest ELF");
    let build_id_info =
        crate::wasm_os::aot_pack::extract_elf_build_id(&elf_bytes).expect("extract ELF build_id");

    // Touch `global_intrinsic_registry()` so `NANOCELL_OS_NATIVE_INTRINSICS_MANIFEST` is loaded.
    let reg_len = super::global_intrinsic_registry().len();
    let enabled = super::native_intrinsics_enabled_from_env();

    let mut vfs_inner = MemoryVfs::new();
    vfs_inner
        .mkdir(
            "/work",
            MkdirOptions {
                recursive: true,
                ..MkdirOptions::default()
            },
        )
        .unwrap();
    vfs_inner
        .write_file("/work/bench_a64", &elf_bytes, WriteFileOptions::default())
        .unwrap();
    let vfs = new_shared_vfs(Box::new(vfs_inner));

    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .unwrap();
    let tmp_cache = tempfile::tempdir().unwrap();
    let effective_cache = cache_dir.unwrap_or_else(|| tmp_cache.path().to_path_buf());

    let sandbox = WasmOsSandbox::new(WasmOsSandboxParams {
        config: WasmOsConfig {
            distro: Some("busybox".to_string()),
            memory_mib: Some(128),
            cpus: Some(1),
            jit: true,
            persist: Some(OsPersistSetting::Bool(false)),
            bundle_path: Some(bundle_path),
            distro_path: None,
            distro_cache_dir: Some(effective_cache.join("os-images")),
            artifact_base_url: None,
            offline: true,
            network: false,
            ..WasmOsConfig::default()
        },
        mount_path: "/work".to_string(),
        vfs_base_prefix: "/work".to_string(),
        home_dir: None,
        extra_mounts: Vec::new(),
        default_vfs: Arc::clone(&vfs),
        default_network_policy: Arc::new(NetworkPolicy::default()),
        cache_dir: Some(effective_cache),
        data_dir: None,
        runtime_handle: rt.handle().clone(),
    })
    .expect("construct WasmOsSandbox");

    let make_req = |cmd: &str| OsExecRequest {
        command: OsCommand::Shell(cmd.to_string()),
        cwd: Some("/tmp".to_string()),
        env: BTreeMap::new(),
        stdin: Vec::new(),
        timeout_ms: Some(120_000),
        max_output_bytes: 64 * 1024,
        capture_output: true,
        atomic: false,
        rollback_on_non_zero_exit: false,
        fs_policy: Default::default(),
        network_policy: Arc::new(NetworkPolicy::default()),
        abort_flag: None,
        on_stdout_chunk: None,
        on_stderr_chunk: None,
        cli_handler: None,
        cli_commands: Vec::new(),
    };

    // Stage ELF to guest /tmp with +x before timing so 9P copy isn't counted in wall time.
    let stage = sandbox
        .exec(
            make_req("cp /work/bench_a64 /tmp/bench_a64 && chmod 755 /tmp/bench_a64"),
            None,
        )
        .expect("stage guest ELF");
    assert_eq!(
        stage.exit_code,
        0,
        "stage stderr={}",
        String::from_utf8_lossy(&stage.stderr_bytes)
    );

    let wall_start = Instant::now();
    let out = sandbox
        .exec(make_req("/tmp/bench_a64"), None)
        .expect("execute guest ELF");
    let wall_ms = wall_start.elapsed().as_secs_f64() * 1000.0;
    let stdout = String::from_utf8_lossy(&out.stdout_bytes);
    let stderr = String::from_utf8_lossy(&out.stderr_bytes);
    assert_eq!(out.exit_code, 0, "bench stderr={stderr}");

    let ext = sandbox.host_ext_stats().expect("host_ext_stats");
    eprintln!(
        "=== LIVE E2E (enabled={enabled}, reg_entries={reg_len}, build_id={}) ===\n\
         wall_ms={wall_ms:.2}\n\
         elf_map_events={} elf_build_id_events={} intrinsic_slots={} intrinsic_calls={} intrinsic_returns={} intrinsic_bailouts={}\n\
         --- GUEST STDOUT ---\n{stdout}",
        build_id_info.build_id,
        ext.elf_map_events,
        ext.elf_build_id_events,
        ext.intrinsic_slots_installed,
        ext.intrinsic_calls,
        ext.intrinsic_returns,
        ext.intrinsic_bailouts,
    );

    if enabled && reg_len > 0 {
        assert!(
            ext.intrinsic_slots_installed >= 3,
            "expected >= 3 intrinsic slots installed, got {}",
            ext.intrinsic_slots_installed
        );
        assert!(
            ext.intrinsic_returns > 0 && ext.intrinsic_bailouts == 0,
            "expected native intrinsic returns > 0 and 0 bailouts, got returns={} bailouts={}",
            ext.intrinsic_returns,
            ext.intrinsic_bailouts
        );
    } else {
        assert_eq!(ext.intrinsic_slots_installed, 0);
        assert_eq!(ext.intrinsic_calls, 0);
    }
}
