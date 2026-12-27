// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Nanocell Labs

//! Host-native cryptographic kernels for the Wave-18 [`NativeIntrinsicRegistry`].
//!
//! Uses only crates already in `nanocell-os` (`sha2` 0.11 with ARMv8 SHA2 / x86 SHA-NI
//! hardware dispatch, and `ring` 0.17 with AES-NI / ARMv8 Crypto / PMULL hardware dispatch),
//! plus portable RFC/NIST bit-exact pure-Rust fallbacks for raw block modes.

use sha2::{Digest, Sha256, Sha512};

// ---------------------------------------------------------------------------
// SHA-256 & SHA-512 (hardware-accelerated via `sha2` 0.11)
// ---------------------------------------------------------------------------

/// Compute one-shot SHA-256 over `data`.
#[inline]
pub fn sha256_oneshot(data: &[u8]) -> [u8; 32] {
    let digest = Sha256::digest(data);
    let mut out = [0u8; 32];
    out.copy_from_slice(&digest);
    out
}

/// Compress `blocks` (each 64 bytes) directly into the 8-word SHA-256 chaining state
/// using `sha2::block_api::compress256` (hardware ARMv8 SHA2 / x86 SHA-NI).
#[inline]
pub fn sha256_block(state: &mut [u32; 8], blocks: &[[u8; 64]]) {
    if blocks.is_empty() {
        return;
    }
    sha2::block_api::compress256(state, blocks);
}

/// Compute one-shot SHA-512 over `data`.
#[inline]
pub fn sha512_oneshot(data: &[u8]) -> [u8; 64] {
    let digest = Sha512::digest(data);
    let mut out = [0u8; 64];
    out.copy_from_slice(&digest);
    out
}

// ---------------------------------------------------------------------------
// ChaCha20 XOR (RFC 8439 bit-exact, 4-block unrolled)
// ---------------------------------------------------------------------------

const CHACHA_CONSTANTS: [u32; 4] = [0x6170_7865, 0x3320_646e, 0x7962_2d32, 0x6b20_6574];

#[inline(always)]
fn quarter_round(s: &mut [u32; 16], a: usize, b: usize, c: usize, d: usize) {
    s[a] = s[a].wrapping_add(s[b]);
    s[d] = (s[d] ^ s[a]).rotate_left(16);
    s[c] = s[c].wrapping_add(s[d]);
    s[b] = (s[b] ^ s[c]).rotate_left(12);
    s[a] = s[a].wrapping_add(s[b]);
    s[d] = (s[d] ^ s[a]).rotate_left(8);
    s[c] = s[c].wrapping_add(s[d]);
    s[b] = (s[b] ^ s[c]).rotate_left(7);
}

#[inline]
fn chacha20_block(init: &[u32; 16], counter: u32) -> [u8; 64] {
    let mut x = *init;
    x[12] = counter;
    let orig = x;

    for _ in 0..10 {
        quarter_round(&mut x, 0, 4, 8, 12);
        quarter_round(&mut x, 1, 5, 9, 13);
        quarter_round(&mut x, 2, 6, 10, 14);
        quarter_round(&mut x, 3, 7, 11, 15);
        quarter_round(&mut x, 0, 5, 10, 15);
        quarter_round(&mut x, 1, 6, 11, 12);
        quarter_round(&mut x, 2, 7, 8, 13);
        quarter_round(&mut x, 3, 4, 9, 14);
    }

    let mut out = [0u8; 64];
    for i in 0..16 {
        let word = x[i].wrapping_add(orig[i]).to_le_bytes();
        out[i * 4..i * 4 + 4].copy_from_slice(&word);
    }
    out
}

/// 4-block-at-a-time ChaCha20 keystream generation for ILP / auto-vectorization.
#[inline]
fn chacha20_blocks4(init: &[u32; 16], base_counter: u32, out: &mut [u8; 256]) {
    let mut s0 = *init;
    let mut s1 = *init;
    let mut s2 = *init;
    let mut s3 = *init;
    s0[12] = base_counter;
    s1[12] = base_counter.wrapping_add(1);
    s2[12] = base_counter.wrapping_add(2);
    s3[12] = base_counter.wrapping_add(3);
    let o0 = s0;
    let o1 = s1;
    let o2 = s2;
    let o3 = s3;

    for _ in 0..10 {
        quarter_round(&mut s0, 0, 4, 8, 12);
        quarter_round(&mut s1, 0, 4, 8, 12);
        quarter_round(&mut s2, 0, 4, 8, 12);
        quarter_round(&mut s3, 0, 4, 8, 12);

        quarter_round(&mut s0, 1, 5, 9, 13);
        quarter_round(&mut s1, 1, 5, 9, 13);
        quarter_round(&mut s2, 1, 5, 9, 13);
        quarter_round(&mut s3, 1, 5, 9, 13);

        quarter_round(&mut s0, 2, 6, 10, 14);
        quarter_round(&mut s1, 2, 6, 10, 14);
        quarter_round(&mut s2, 2, 6, 10, 14);
        quarter_round(&mut s3, 2, 6, 10, 14);

        quarter_round(&mut s0, 3, 7, 11, 15);
        quarter_round(&mut s1, 3, 7, 11, 15);
        quarter_round(&mut s2, 3, 7, 11, 15);
        quarter_round(&mut s3, 3, 7, 11, 15);

        quarter_round(&mut s0, 0, 5, 10, 15);
        quarter_round(&mut s1, 0, 5, 10, 15);
        quarter_round(&mut s2, 0, 5, 10, 15);
        quarter_round(&mut s3, 0, 5, 10, 15);

        quarter_round(&mut s0, 1, 6, 11, 12);
        quarter_round(&mut s1, 1, 6, 11, 12);
        quarter_round(&mut s2, 1, 6, 11, 12);
        quarter_round(&mut s3, 1, 6, 11, 12);

        quarter_round(&mut s0, 2, 7, 8, 13);
        quarter_round(&mut s1, 2, 7, 8, 13);
        quarter_round(&mut s2, 2, 7, 8, 13);
        quarter_round(&mut s3, 2, 7, 8, 13);

        quarter_round(&mut s0, 3, 4, 9, 14);
        quarter_round(&mut s1, 3, 4, 9, 14);
        quarter_round(&mut s2, 3, 4, 9, 14);
        quarter_round(&mut s3, 3, 4, 9, 14);
    }

    for (blk_idx, (s, o)) in [(s0, o0), (s1, o1), (s2, o2), (s3, o3)].iter().enumerate() {
        let base = blk_idx * 64;
        for i in 0..16 {
            let w = s[i].wrapping_add(o[i]).to_le_bytes();
            out[base + i * 4..base + i * 4 + 4].copy_from_slice(&w);
        }
    }
}

/// RFC 8439 ChaCha20 XOR: `dst[i] = src[i] ^ keystream[i]`.
pub fn chacha20_xor(
    key: &[u8; 32],
    nonce: &[u8; 12],
    mut counter: u32,
    src: &[u8],
    dst: &mut [u8],
) {
    assert_eq!(src.len(), dst.len());
    let mut init = [0u32; 16];
    init[0..4].copy_from_slice(&CHACHA_CONSTANTS);
    for i in 0..8 {
        init[4 + i] = u32::from_le_bytes([
            key[i * 4],
            key[i * 4 + 1],
            key[i * 4 + 2],
            key[i * 4 + 3],
        ]);
    }
    init[13] = u32::from_le_bytes([nonce[0], nonce[1], nonce[2], nonce[3]]);
    init[14] = u32::from_le_bytes([nonce[4], nonce[5], nonce[6], nonce[7]]);
    init[15] = u32::from_le_bytes([nonce[8], nonce[9], nonce[10], nonce[11]]);

    let mut pos = 0usize;
    let mut ks4 = [0u8; 256];
    while src.len() - pos >= 256 {
        chacha20_blocks4(&init, counter, &mut ks4);
        counter = counter.wrapping_add(4);
        for i in 0..256 {
            dst[pos + i] = src[pos + i] ^ ks4[i];
        }
        pos += 256;
    }

    while pos < src.len() {
        let ks = chacha20_block(&init, counter);
        counter = counter.wrapping_add(1);
        let take = (src.len() - pos).min(64);
        for i in 0..take {
            dst[pos + i] = src[pos + i] ^ ks[i];
        }
        pos += take;
    }
}

// ---------------------------------------------------------------------------
// AES-128 / AES-256 CTR & AES-256-GCM (`ring::aead` hardware + NIST fallback)
// ---------------------------------------------------------------------------

#[rustfmt::skip]
const AES_SBOX: [u8; 256] = [
    0x63, 0x7c, 0x77, 0x7b, 0xf2, 0x6b, 0x6f, 0xc5, 0x30, 0x01, 0x67, 0x2b, 0xfe, 0xd7, 0xab, 0x76,
    0xca, 0x82, 0xc9, 0x7d, 0xfa, 0x59, 0x47, 0xf0, 0xad, 0xd4, 0xa2, 0xaf, 0x9c, 0xa4, 0x72, 0xc0,
    0xb7, 0xfd, 0x93, 0x26, 0x36, 0x3f, 0xf7, 0xcc, 0x34, 0xa5, 0xe5, 0xf1, 0x71, 0xd8, 0x31, 0x15,
    0x04, 0xc7, 0x23, 0xc3, 0x18, 0x96, 0x05, 0x9a, 0x07, 0x12, 0x80, 0xe2, 0xeb, 0x27, 0xb2, 0x75,
    0x09, 0x83, 0x2c, 0x1a, 0x1b, 0x6e, 0x5a, 0xa0, 0x52, 0x3b, 0xd6, 0xb3, 0x29, 0xe3, 0x2f, 0x84,
    0x53, 0xd1, 0x00, 0xed, 0x20, 0xfc, 0xb1, 0x5b, 0x6a, 0xcb, 0xbe, 0x39, 0x4a, 0x4c, 0x58, 0xcf,
    0xd0, 0xef, 0xaa, 0xfb, 0x43, 0x4d, 0x33, 0x85, 0x45, 0xf9, 0x02, 0x7f, 0x50, 0x3c, 0x9f, 0xa8,
    0x51, 0xa3, 0x40, 0x8f, 0x92, 0x9d, 0x38, 0xf5, 0xbc, 0xb6, 0xda, 0x21, 0x10, 0xff, 0xf3, 0xd2,
    0xcd, 0x0c, 0x13, 0xec, 0x5f, 0x97, 0x44, 0x17, 0xc4, 0xa7, 0x7e, 0x3d, 0x64, 0x5d, 0x19, 0x73,
    0x60, 0x81, 0x4f, 0xdc, 0x22, 0x2a, 0x90, 0x88, 0x46, 0xee, 0xb8, 0x14, 0xde, 0x5e, 0x0b, 0xdb,
    0xe0, 0x32, 0x3a, 0x0a, 0x49, 0x06, 0x24, 0x5c, 0xc2, 0xd3, 0xac, 0x62, 0x91, 0x95, 0xe4, 0x79,
    0xe7, 0xc8, 0x37, 0x6d, 0x8d, 0xd5, 0x4e, 0xa9, 0x6c, 0x56, 0xf4, 0xea, 0x65, 0x7a, 0xae, 0x08,
    0xba, 0x78, 0x25, 0x2e, 0x1c, 0xa6, 0xb4, 0xc6, 0xe8, 0xdd, 0x74, 0x1f, 0x4b, 0xbd, 0x8b, 0x8a,
    0x70, 0x3e, 0xb5, 0x66, 0x48, 0x03, 0xf6, 0x0e, 0x61, 0x35, 0x57, 0xb9, 0x86, 0xc1, 0x1d, 0x9e,
    0xe1, 0xf8, 0x98, 0x11, 0x69, 0xd9, 0x8e, 0x94, 0x9b, 0x1e, 0x87, 0xe9, 0xce, 0x55, 0x28, 0xdf,
    0x8c, 0xa1, 0x89, 0x0d, 0xbf, 0xe6, 0x42, 0x68, 0x41, 0x99, 0x2d, 0x0f, 0xb0, 0x54, 0xbb, 0x16,
];

const AES_RCON: [u32; 10] = [
    0x0100_0000,
    0x0200_0000,
    0x0400_0000,
    0x0800_0000,
    0x1000_0000,
    0x2000_0000,
    0x4000_0000,
    0x8000_0000,
    0x1b00_0000,
    0x3600_0000,
];

#[inline(always)]
fn sub_word(w: u32) -> u32 {
    (u32::from(AES_SBOX[(w >> 24) as usize]) << 24)
        | (u32::from(AES_SBOX[((w >> 16) & 0xff) as usize]) << 16)
        | (u32::from(AES_SBOX[((w >> 8) & 0xff) as usize]) << 8)
        | u32::from(AES_SBOX[(w & 0xff) as usize])
}

fn aes128_expand_key(key: &[u8; 16]) -> [[u8; 16]; 11] {
    let mut w = [0u32; 44];
    for i in 0..4 {
        w[i] = u32::from_be_bytes([key[4 * i], key[4 * i + 1], key[4 * i + 2], key[4 * i + 3]]);
    }
    for i in 4..44 {
        let mut temp = w[i - 1];
        if i % 4 == 0 {
            temp = sub_word(temp.rotate_left(8)) ^ AES_RCON[i / 4 - 1];
        }
        w[i] = w[i - 4] ^ temp;
    }
    let mut rk = [[0u8; 16]; 11];
    for r in 0..11 {
        for c in 0..4 {
            rk[r][c * 4..c * 4 + 4].copy_from_slice(&w[r * 4 + c].to_be_bytes());
        }
    }
    rk
}

fn aes256_expand_key(key: &[u8; 32]) -> [[u8; 16]; 15] {
    let mut w = [0u32; 60];
    for i in 0..8 {
        w[i] = u32::from_be_bytes([key[4 * i], key[4 * i + 1], key[4 * i + 2], key[4 * i + 3]]);
    }
    for i in 8..60 {
        let mut temp = w[i - 1];
        if i % 8 == 0 {
            temp = sub_word(temp.rotate_left(8)) ^ AES_RCON[i / 8 - 1];
        } else if i % 8 == 4 {
            temp = sub_word(temp);
        }
        w[i] = w[i - 8] ^ temp;
    }
    let mut rk = [[0u8; 16]; 15];
    for r in 0..15 {
        for c in 0..4 {
            rk[r][c * 4..c * 4 + 4].copy_from_slice(&w[r * 4 + c].to_be_bytes());
        }
    }
    rk
}

#[inline(always)]
fn xtime(x: u8) -> u8 {
    (x << 1) ^ (if (x & 0x80) != 0 { 0x1b } else { 0 })
}

fn aes_encrypt_block(round_keys: &[[u8; 16]], input: &[u8; 16]) -> [u8; 16] {
    let rounds = round_keys.len() - 1;
    let mut s = *input;
    for i in 0..16 {
        s[i] ^= round_keys[0][i];
    }

    for rk in &round_keys[1..rounds] {
        // SubBytes + ShiftRows
        let t = [
            AES_SBOX[s[0] as usize],
            AES_SBOX[s[5] as usize],
            AES_SBOX[s[10] as usize],
            AES_SBOX[s[15] as usize],
            AES_SBOX[s[4] as usize],
            AES_SBOX[s[9] as usize],
            AES_SBOX[s[14] as usize],
            AES_SBOX[s[3] as usize],
            AES_SBOX[s[8] as usize],
            AES_SBOX[s[13] as usize],
            AES_SBOX[s[2] as usize],
            AES_SBOX[s[7] as usize],
            AES_SBOX[s[12] as usize],
            AES_SBOX[s[1] as usize],
            AES_SBOX[s[6] as usize],
            AES_SBOX[s[11] as usize],
        ];
        // MixColumns + AddRoundKey
        for c in 0..4 {
            let i = c * 4;
            let a0 = t[i];
            let a1 = t[i + 1];
            let a2 = t[i + 2];
            let a3 = t[i + 3];
            let tmp = a0 ^ a1 ^ a2 ^ a3;
            s[i] = a0 ^ tmp ^ xtime(a0 ^ a1) ^ rk[i];
            s[i + 1] = a1 ^ tmp ^ xtime(a1 ^ a2) ^ rk[i + 1];
            s[i + 2] = a2 ^ tmp ^ xtime(a2 ^ a3) ^ rk[i + 2];
            s[i + 3] = a3 ^ tmp ^ xtime(a3 ^ a0) ^ rk[i + 3];
        }
    }

    // Final round (SubBytes + ShiftRows + AddRoundKey, no MixColumns)
    let rk_last = &round_keys[rounds];
    let t = [
        AES_SBOX[s[0] as usize],
        AES_SBOX[s[5] as usize],
        AES_SBOX[s[10] as usize],
        AES_SBOX[s[15] as usize],
        AES_SBOX[s[4] as usize],
        AES_SBOX[s[9] as usize],
        AES_SBOX[s[14] as usize],
        AES_SBOX[s[3] as usize],
        AES_SBOX[s[8] as usize],
        AES_SBOX[s[13] as usize],
        AES_SBOX[s[2] as usize],
        AES_SBOX[s[7] as usize],
        AES_SBOX[s[12] as usize],
        AES_SBOX[s[1] as usize],
        AES_SBOX[s[6] as usize],
        AES_SBOX[s[11] as usize],
    ];
    for i in 0..16 {
        s[i] = t[i] ^ rk_last[i];
    }
    s
}

#[inline]
fn inc_be128(ctr: &mut [u8; 16]) {
    for b in ctr.iter_mut().rev() {
        let (next, carry) = b.overflowing_add(1);
        *b = next;
        if !carry {
            break;
        }
    }
}

/// Hardware-accelerated AES-CTR bulk path via `ring::aead::AES_{128,256}_GCM`:
/// In NIST SP 800-38D, `AES-GCM(K, nonce12, aad=[], P)` computes GCTR starting at
/// `nonce12 || 0x00000002` with 32-bit big-endian counter increments, matching AES-CTR
/// bit-for-bit whenever `ctr32 == 2` and no 32-bit counter wrap occurs.
fn ring_aes_ctr_fast_path(
    alg: &'static ring::aead::Algorithm,
    key: &[u8],
    nonce: &[u8; 12],
    buf: &mut [u8],
) -> bool {
    let Ok(unbound) = ring::aead::UnboundKey::new(alg, key) else {
        return false;
    };
    let k = ring::aead::LessSafeKey::new(unbound);
    let n = ring::aead::Nonce::assume_unique_for_key(*nonce);
    k.seal_in_place_separate_tag(n, ring::aead::Aad::empty(), buf)
        .is_ok()
}

fn aes_ctr_xor_impl(
    alg: &'static ring::aead::Algorithm,
    key: &[u8],
    round_keys: &[[u8; 16]],
    iv: &[u8; 16],
    src: &[u8],
    dst: &mut [u8],
) {
    assert_eq!(src.len(), dst.len());
    if src.is_empty() {
        return;
    }

    let mut ctr = *iv;
    let mut pos = 0usize;

    // Fast path: when low 32-bit counter is 0, 1, or 2 and payload doesn't wrap 32 bits,
    // peel 0..=2 leading blocks with the block cipher, then offload the entire remainder to
    // hardware AES-NI / ARMv8 Crypto via `ring::aead`.
    let ctr32 = u32::from_be_bytes([ctr[12], ctr[13], ctr[14], ctr[15]]);
    let blocks = (src.len() as u64).div_ceil(16);
    if ctr32 <= 2 && src.len() >= 64 && u64::from(ctr32).saturating_add(blocks) <= u64::from(u32::MAX)
    {
        let mut cur_c = ctr32;
        while cur_c < 2 && pos < src.len() {
            let ks = aes_encrypt_block(round_keys, &ctr);
            inc_be128(&mut ctr);
            cur_c += 1;
            let take = (src.len() - pos).min(16);
            for i in 0..take {
                dst[pos + i] = src[pos + i] ^ ks[i];
            }
            pos += take;
        }
        if pos < src.len() && ctr[12..16] == [0, 0, 0, 2] {
            let mut nonce = [0u8; 12];
            nonce.copy_from_slice(&ctr[..12]);
            dst[pos..].copy_from_slice(&src[pos..]);
            if ring_aes_ctr_fast_path(alg, key, &nonce, &mut dst[pos..]) {
                return;
            }
        }
    }

    while pos < src.len() {
        let ks = aes_encrypt_block(round_keys, &ctr);
        inc_be128(&mut ctr);
        let take = (src.len() - pos).min(16);
        for i in 0..take {
            dst[pos + i] = src[pos + i] ^ ks[i];
        }
        pos += take;
    }
}

/// NIST SP 800-38A AES-128-CTR XOR (hardware-accelerated via `ring` when IV counter <= 2).
pub fn aes128_ctr_xor(key: &[u8; 16], iv: &[u8; 16], src: &[u8], dst: &mut [u8]) {
    let rk = aes128_expand_key(key);
    aes_ctr_xor_impl(&ring::aead::AES_128_GCM, key, &rk, iv, src, dst);
}

/// NIST SP 800-38A AES-256-CTR XOR (hardware-accelerated via `ring` when IV counter <= 2).
pub fn aes256_ctr_xor(key: &[u8; 32], iv: &[u8; 16], src: &[u8], dst: &mut [u8]) {
    let rk = aes256_expand_key(key);
    aes_ctr_xor_impl(&ring::aead::AES_256_GCM, key, &rk, iv, src, dst);
}

/// Hardware-accelerated AES-256-GCM authenticated encryption via `ring::aead::AES_256_GCM`.
pub fn aes256_gcm_seal(
    key: &[u8; 32],
    nonce: &[u8; 12],
    aad: &[u8],
    plaintext: &[u8],
    ciphertext: &mut [u8],
) -> Result<[u8; 16], ()> {
    if plaintext.len() != ciphertext.len() {
        return Err(());
    }
    ciphertext.copy_from_slice(plaintext);
    let unbound = ring::aead::UnboundKey::new(&ring::aead::AES_256_GCM, key).map_err(|_| ())?;
    let k = ring::aead::LessSafeKey::new(unbound);
    let n = ring::aead::Nonce::assume_unique_for_key(*nonce);
    let tag = k
        .seal_in_place_separate_tag(n, ring::aead::Aad::from(aad), ciphertext)
        .map_err(|_| ())?;
    let mut out_tag = [0u8; 16];
    out_tag.copy_from_slice(tag.as_ref());
    Ok(out_tag)
}

/// Hardware-accelerated AES-256-GCM authenticated decryption via `ring::aead::AES_256_GCM`.
/// Returns `Ok(true)` if the tag verified and plaintext was written to `plaintext`,
/// `Ok(false)` on authentication failure (zeroing `plaintext`).
pub fn aes256_gcm_open(
    key: &[u8; 32],
    nonce: &[u8; 12],
    aad: &[u8],
    ciphertext: &[u8],
    tag: &[u8; 16],
    plaintext: &mut [u8],
) -> Result<bool, ()> {
    if ciphertext.len() != plaintext.len() {
        return Err(());
    }
    plaintext.copy_from_slice(ciphertext);
    let unbound = ring::aead::UnboundKey::new(&ring::aead::AES_256_GCM, key).map_err(|_| ())?;
    let k = ring::aead::LessSafeKey::new(unbound);
    let n = ring::aead::Nonce::assume_unique_for_key(*nonce);
    let t = ring::aead::Tag::from(*tag);
    match k.open_in_place_separate_tag(n, ring::aead::Aad::from(aad), t, plaintext, 0..) {
        Ok(_) => Ok(true),
        Err(_) => {
            plaintext.fill(0);
            Ok(false)
        }
    }
}

// ---------------------------------------------------------------------------
// GF(2^128) GHASH / PMULL kernel (NIST SP 800-38D bit-exact, 4-bit Shoup table)
// ---------------------------------------------------------------------------

/// 4-bit reduction table for NIST SP 800-38D polynomial `x^128 + x^7 + x^2 + x + 1`.
const GHASH_R_TABLE: [u16; 16] = [
    0x0000, 0x1c20, 0x3840, 0x2460, 0x7080, 0x6ca0, 0x48c0, 0x54e0, 0xe100, 0xfd20, 0xd940,
    0xc560, 0x9180, 0x8da0, 0xa9c0, 0xb5e0,
];

/// Right-shift `(hi, lo)` by 1 bit in GF(2^128) with NIST reduction `0xE1 << 120`.
#[inline(always)]
fn gf128_mul_x(hi: u64, lo: u64) -> (u64, u64) {
    let carry = lo & 1;
    let new_lo = (lo >> 1) | (hi << 63);
    let new_hi = (hi >> 1) ^ (if carry != 0 { 0xe100_0000_0000_0000 } else { 0 });
    (new_hi, new_lo)
}

/// Precompute 16-entry 4-bit Shoup table for hash subkey `H`.
fn ghash_build_table(h: &[u8; 16]) -> [(u64, u64); 16] {
    let h_hi = u64::from_be_bytes([h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7]]);
    let h_lo = u64::from_be_bytes([h[8], h[9], h[10], h[11], h[12], h[13], h[14], h[15]]);
    let mut m = [(0u64, 0u64); 16];
    // Bit 3 (0x8) corresponds to x^0 * H = H, bit 2 (0x4) to x^1 * H, bit 1 (0x2) to x^2 * H, bit 0 (0x1) to x^3 * H.
    m[8] = (h_hi, h_lo);
    m[4] = gf128_mul_x(m[8].0, m[8].1);
    m[2] = gf128_mul_x(m[4].0, m[4].1);
    m[1] = gf128_mul_x(m[2].0, m[2].1);
    for i in 1usize..16 {
        if i.count_ones() > 1 {
            let lsb = i.isolate_lowest_one();
            let rest = i ^ lsb;
            m[i] = (m[lsb].0 ^ m[rest].0, m[lsb].1 ^ m[rest].1);
        }
    }
    m
}

/// Multiply 128-bit GHASH state `(hi, lo)` by `H` using precomputed 4-bit Shoup table.
#[inline]
fn ghash_mul_table(table: &[(u64, u64); 16], x: &[u8; 16]) -> [u8; 16] {
    let mut z_hi = 0u64;
    let mut z_lo = 0u64;
    for &byte in x.iter().rev() {
        let lo_nib = (byte & 0x0f) as usize;
        let rem = (z_lo & 0x0f) as usize;
        z_lo = (z_lo >> 4) | (z_hi << 60);
        z_hi = (z_hi >> 4) ^ (u64::from(GHASH_R_TABLE[rem]) << 48);
        z_hi ^= table[lo_nib].0;
        z_lo ^= table[lo_nib].1;

        let hi_nib = (byte >> 4) as usize;
        let rem2 = (z_lo & 0x0f) as usize;
        z_lo = (z_lo >> 4) | (z_hi << 60);
        z_hi = (z_hi >> 4) ^ (u64::from(GHASH_R_TABLE[rem2]) << 48);
        z_hi ^= table[hi_nib].0;
        z_lo ^= table[hi_nib].1;
    }
    let mut out = [0u8; 16];
    out[..8].copy_from_slice(&z_hi.to_be_bytes());
    out[8..].copy_from_slice(&z_lo.to_be_bytes());
    out
}

/// GF(2^128) GHASH over `blocks` (16 bytes each):
/// For each block `B`: `state = (state ^ B) * H` in GF(2^128) modulo `x^128 + x^7 + x^2 + x + 1`.
pub fn ghash_pmull(h: &[u8; 16], state: &mut [u8; 16], blocks: &[[u8; 16]]) {
    if blocks.is_empty() {
        return;
    }
    let table = ghash_build_table(h);
    for blk in blocks {
        for i in 0..16 {
            state[i] ^= blk[i];
        }
        *state = ghash_mul_table(&table, state);
    }
}
