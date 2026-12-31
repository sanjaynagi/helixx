//! Zero-dependency pure-Rust PLINK 2 `.pgen` / `.pvar` / `.psam` reader.
//!
//! Supports:
//! * **`.pvar`** (VCF-like header `#CHROM POS ID REF ALT ...`, skipping `##` meta-lines)
//! * **`.psam`** (`#IID` or `#FID IID`, optional `SEX`/phenotype columns)
//! * **`.pgen` magic `0x6C 0x1B`**:
//!   * Mode **`0x02`**: fixed-width SNP-major 2-bit hardcalls (3-byte header, no counts).
//!   * Mode **`0x03`**: fixed-width SNP-major 2-bit hardcalls (12-byte header with counts).
//!   * Mode **`0x10`**: standard variable-width SNP-major encoding supporting all 8 base
//!     hardcall record types:
//!     * `0x0`: uncompressed 2-bit (`n_samples.div_ceil(4)` bytes)
//!     * `0x1`: 1-bit packed two-state bitmap + trailing difflist
//!     * `0x2`: LD-copy of previous non-LD variant + difflist
//!     * `0x3`: LD-inverted copy (`0 <-> 2`, `1 <-> 1`, `3 <-> 3`) + difflist
//!     * `0x4..=0x7`: majority `0`/`1`/`2`/`3` + difflist
//!       (and trailing phase tracks when `vrtype & 0x10` is set are safely skipped when
//!       loading unphased dosages).
//!
//! PLINK 2 2-bit dosage encoding is **`0 = hom_ref, 1 = het, 2 = hom_alt, 3 = missing`**
//! (different from PLINK 1 `.bed`). Returned [`DosageBlock`] uses `0, 1, 2`, `-1 = missing`.
use crate::{
    Callable, Result,
    io::{DosageBlock, RegionQuery, resolve_sample_indices},
};
use std::{
    collections::HashMap,
    fs::File,
    io::{BufRead, BufReader, Read, Seek, SeekFrom},
    mem::MaybeUninit,
    path::{Path, PathBuf},
};

const PGEN_MAGIC: [u8; 2] = [0x6c, 0x1b];
const PGEN_BLOCK_SIZE: usize = 65_536;

/// PLINK 2 `.pgen` 2-bit LUT: `0 -> 0 (hom_ref)`, `1 -> 1 (het)`, `2 -> 2 (hom_alt)`, `3 -> -1 (missing)`.
const fn build_pgen_lut() -> [[i8; 4]; 256] {
    const MAP: [i8; 4] = [0, 1, 2, -1];
    let mut table = [[0i8; 4]; 256];
    let mut byte = 0usize;
    while byte < 256 {
        table[byte] = [
            MAP[byte & 0b11],
            MAP[(byte >> 2) & 0b11],
            MAP[(byte >> 4) & 0b11],
            MAP[(byte >> 6) & 0b11],
        ];
        byte += 1;
    }
    table
}

const PGEN_LUT: [[i8; 4]; 256] = build_pgen_lut();

#[cfg(target_arch = "aarch64")]
const PGEN_NEON_MAP: [u8; 16] = [0, 1, 2, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];

/// # Safety
/// Caller must ensure at least 16 bytes are readable from `raw` and 64 bytes
/// are writable at `out` (non-overlapping).
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn decode_16_bytes_neon(raw: *const u8, out: *mut i8) {
    use core::arch::aarch64::*;

    // SAFETY: Caller guarantees `raw` has >= 16 readable bytes and `out` has >= 64 writable bytes;
    // `PGEN_NEON_MAP` is a 16-byte static array. NEON is baseline on aarch64.
    unsafe {
        let packed = vld1q_u8(raw);
        let mask = vdupq_n_u8(3);

        let c0 = vandq_u8(packed, mask);
        let c1 = vandq_u8(vshrq_n_u8(packed, 2), mask);
        let c2 = vandq_u8(vshrq_n_u8(packed, 4), mask);
        let c3 = vandq_u8(vshrq_n_u8(packed, 6), mask);

        let map = vld1q_u8(PGEN_NEON_MAP.as_ptr());
        let c0 = vqtbl1q_u8(map, c0);
        let c1 = vqtbl1q_u8(map, c1);
        let c2 = vqtbl1q_u8(map, c2);
        let c3 = vqtbl1q_u8(map, c3);

        let channels = uint8x16x4_t(c0, c1, c2, c3);
        vst4q_u8(out.cast::<u8>(), channels);
    }
}

/// Expand each byte into two nibble indices. Each lookup produces either
/// the even or the odd samples, then interleave within AVX2's 128-bit lanes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn decode_2bit_avx2(raw: &[u8], out: &mut [MaybeUninit<i8>]) -> usize {
    use core::arch::x86_64::*;
    let even = _mm256_broadcastsi128_si256(_mm_setr_epi8(
        0, 1, 2, -1, 0, 1, 2, -1, 0, 1, 2, -1, 0, 1, 2, -1,
    ));
    let odd = _mm256_broadcastsi128_si256(_mm_setr_epi8(
        0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, -1, -1, -1, -1,
    ));
    let mut done = 0;
    for (src, dst) in raw
        .as_chunks::<16>()
        .0
        .iter()
        .zip(out.as_chunks_mut::<64>().0)
    {
        // SAFETY: the exact chunks cover one unaligned load and two full stores.
        unsafe {
            let x = _mm256_cvtepu8_epi16(_mm_loadu_si128(src.as_ptr().cast()));
            let indices = _mm256_and_si256(
                _mm256_or_si256(x, _mm256_slli_epi16::<4>(x)),
                _mm256_set1_epi8(15),
            );
            let a = _mm256_shuffle_epi8(even, indices);
            let b = _mm256_shuffle_epi8(odd, indices);
            let lo = _mm256_unpacklo_epi8(a, b);
            let hi = _mm256_unpackhi_epi8(a, b);
            _mm256_storeu_si256(
                dst.as_mut_ptr().cast(),
                _mm256_permute2x128_si256::<0x20>(lo, hi),
            );
            _mm256_storeu_si256(
                dst.as_mut_ptr().add(32).cast(),
                _mm256_permute2x128_si256::<0x31>(lo, hi),
            );
        }
        done += 64;
    }
    done
}

/// Write every sample, including a possible partial final byte.
#[inline]
fn decode_2bit_row(raw: &[u8], out: &mut [MaybeUninit<i8>]) {
    assert!(raw.len() >= out.len().div_ceil(4));

    #[cfg(target_arch = "aarch64")]
    let done = {
        let mut done = 0;
        for (src, dst) in raw
            .as_chunks::<16>()
            .0
            .iter()
            .zip(out.as_chunks_mut::<64>().0)
        {
            // SAFETY: exact, disjoint chunks provide 16 input and 64 output bytes.
            unsafe { decode_16_bytes_neon(src.as_ptr(), dst.as_mut_ptr().cast()) };
            done += 64;
        }
        done
    };
    #[cfg(target_arch = "x86_64")]
    let done = if out.len() >= 64 && is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 support was checked above.
        unsafe { decode_2bit_avx2(raw, out) }
    } else {
        0
    };
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    let done = 0;

    let raw = &raw[done / 4..];
    let (full, tail) = out[done..].as_chunks_mut::<4>();
    for (dst, &byte) in full.iter_mut().zip(raw) {
        *dst = PGEN_LUT[byte as usize].map(MaybeUninit::new);
    }
    if !tail.is_empty() {
        for (slot, value) in tail.iter_mut().zip(PGEN_LUT[raw[full.len()] as usize]) {
            slot.write(value);
        }
    }
}

#[inline]
fn code_to_dosage(code: u8) -> i8 {
    match code & 0b11 {
        0 => 0,
        1 => 1,
        2 => 2,
        _ => -1,
    }
}

#[inline]
fn invert_dosage(d: i8) -> i8 {
    match d {
        0 => 2,
        2 => 0,
        other => other,
    }
}

fn sample_id_byte_ct(n_samples: usize) -> usize {
    if n_samples <= 65_536 {
        2
    } else if n_samples <= 16_777_216 {
        3
    } else {
        4
    }
}

/// Apply a PLINK 2 `difflist` starting at `data[*pos..]` onto `out`.
///
/// Binary layout (verified against `PLINK v2.00a3`):
/// 1. `count`: LEB128 varint (0 = no exceptions).
/// 2. `group_ct = count.div_ceil(64)`.
/// 3. `group_starts`: `group_ct` sample indices, each `sample_id_byte_ct(n_samples)` bytes LE.
/// 4. `group_excess`: `group_ct - 1` bytes (excess delta bytes above 63 per full group).
/// 5. `exc_vals`: `count.div_ceil(4)` bytes, 2 bits per exception (LSB-first).
/// 6. For each group `g` of size `g_len`: emit `(group_starts[g], exc_vals[base])`, then
///    read `g_len - 1` LEB128 sample-index deltas and emit `(sample, exc_vals[base + k])`.
#[inline]
fn read_delta(data: &[u8], pos: &mut usize) -> Result<usize> {
    let mut cursor = *pos;
    if cursor >= data.len() {
        return Err("truncated varint in PLINK 2 .pgen difflist".into());
    }
    let first = data[cursor];
    cursor += 1;
    if first < 0x80 {
        *pos = cursor;
        return Ok(first as usize);
    }
    let low = (first & 0x7f) as usize;
    if cursor < data.len() {
        let second = data[cursor];
        cursor += 1;
        if second < 0x80 {
            *pos = cursor;
            return Ok(low | ((second as usize) << 7));
        }
        let mut value = low | (((second & 0x7f) as usize) << 7);
        let mut shift = 14usize;
        loop {
            if cursor >= data.len() {
                *pos = cursor;
                return Err("truncated varint in PLINK 2 .pgen difflist".into());
            }
            let byte = data[cursor];
            cursor += 1;
            let payload = (byte & 0x7f) as usize;
            if shift >= usize::BITS as usize || payload > (usize::MAX >> shift) {
                *pos = cursor;
                return Err("varint overflow in PLINK 2 .pgen difflist".into());
            }
            value |= payload << shift;
            if byte < 0x80 {
                *pos = cursor;
                return Ok(value);
            }
            shift = shift.saturating_add(7);
        }
    }
    *pos = cursor;
    Err("truncated varint in PLINK 2 .pgen difflist".into())
}

#[inline(always)]
fn read_le_uint_at(bytes: &[u8], offset: usize, width: usize) -> usize {
    let s = &bytes[offset..offset + width];
    match width {
        2 => (s[0] as usize) | ((s[1] as usize) << 8),
        3 => (s[0] as usize) | ((s[1] as usize) << 8) | ((s[2] as usize) << 16),
        4 => {
            (s[0] as usize)
                | ((s[1] as usize) << 8)
                | ((s[2] as usize) << 16)
                | ((s[3] as usize) << 24)
        }
        _ => {
            let mut value = 0usize;
            for (i, &b) in s.iter().enumerate() {
                value |= (b as usize) << (i * 8);
            }
            value
        }
    }
}

#[inline(always)]
fn eight_single_byte_deltas(data: &[u8], cursor: usize) -> Option<[usize; 8]> {
    if cursor > data.len() || data.len() - cursor < 8 {
        return None;
    }
    let word = u64::from_le_bytes(data[cursor..cursor + 8].try_into().unwrap());
    if word & 0x8080_8080_8080_8080 != 0 {
        return None;
    }
    Some([
        (word & 0xff) as usize,
        ((word >> 8) & 0xff) as usize,
        ((word >> 16) & 0xff) as usize,
        ((word >> 24) & 0xff) as usize,
        ((word >> 32) & 0xff) as usize,
        ((word >> 40) & 0xff) as usize,
        ((word >> 48) & 0xff) as usize,
        ((word >> 56) & 0xff) as usize,
    ])
}

#[inline(always)]
fn four_single_byte_deltas(data: &[u8], cursor: usize) -> Option<[usize; 4]> {
    if cursor > data.len() || data.len() - cursor < 4 {
        return None;
    }
    let word = u32::from_le_bytes(data[cursor..cursor + 4].try_into().unwrap());
    if word & 0x8080_8080 != 0 {
        return None;
    }
    Some([
        (word & 0xff) as usize,
        ((word >> 8) & 0xff) as usize,
        ((word >> 16) & 0xff) as usize,
        ((word >> 24) & 0xff) as usize,
    ])
}

/// Apply a PLINK 2 `.pgen` difflist (sparse genotype exceptions) into `out`.
///
/// Optimized from `ideavolve` task `pgen_apply_difflist` (2.81× overall, 4.03× medium/dense).
fn apply_difflist(data: &[u8], pos: &mut usize, out: &mut [i8]) -> Result<()> {
    const DOSAGES: [i8; 4] = [0, 1, 2, -1];
    // PLINK 2 omits the difflist entirely when a record has 0 exceptions and no aux track.
    if *pos >= data.len() {
        return Ok(());
    }
    let n_samples = out.len();
    let count = read_delta(data, pos)?;
    if count == 0 {
        return Ok(());
    }
    if count > n_samples {
        return Err(
            format!("PLINK 2 .pgen difflist count {count} exceeds n_samples {n_samples}").into(),
        );
    }
    let group_ct = count.div_ceil(64);
    let sid_bytes = sample_id_byte_ct(n_samples);

    let starts_offset = *pos;
    let starts_bytes = group_ct
        .checked_mul(sid_bytes)
        .ok_or("PLINK 2 .pgen difflist overflow")?;
    let starts_end = starts_offset
        .checked_add(starts_bytes)
        .ok_or("PLINK 2 .pgen difflist overflow")?;
    if starts_end > data.len() {
        return Err("truncated integer in PLINK 2 .pgen".into());
    }
    *pos = starts_end;

    // Skip `group_ct - 1` excess delta byte counts (used only for random-access skipping).
    let extra_end = pos
        .checked_add(group_ct - 1)
        .ok_or("PLINK 2 .pgen difflist overflow")?;
    if extra_end > data.len() {
        return Err("truncated PLINK 2 .pgen difflist group header".into());
    }
    *pos = extra_end;

    let val_bytes = count.div_ceil(4);
    let val_end = pos
        .checked_add(val_bytes)
        .ok_or("PLINK 2 .pgen difflist overflow")?;
    let vals = data
        .get(*pos..val_end)
        .ok_or("truncated PLINK 2 .pgen difflist exception values")?;
    *pos = val_end;

    let starts = &data[starts_offset..starts_end];
    let mut val_idx = 0usize;
    for g in 0..group_ct {
        let mut s_idx = read_le_uint_at(starts, g * sid_bytes, sid_bytes);
        let g_len = (count - g * 64).min(64);
        if s_idx >= n_samples {
            return Err("PLINK 2 .pgen difflist sample index out of bounds".into());
        }
        let code = (vals[val_idx >> 2] >> ((val_idx & 3) * 2)) & 0b11;
        out[s_idx] = DOSAGES[code as usize];
        val_idx += 1;

        let mut entry = 1usize;
        while entry < g_len {
            let remaining = g_len - entry;
            let cursor = *pos;
            if remaining >= 8
                && let Some(d) = eight_single_byte_deltas(data, cursor)
            {
                let c1 = d[0];
                let c2 = c1 + d[1];
                let c3 = c2 + d[2];
                let c4 = c3 + d[3];
                let c5 = c4 + d[4];
                let c6 = c5 + d[5];
                let c7 = c6 + d[6];
                let c8 = c7 + d[7];
                if let Some(final_idx) = s_idx.checked_add(c8)
                    && final_idx < n_samples
                {
                    *pos = cursor + 8;
                    let byte_idx = val_idx >> 2;
                    let bit_shift = (val_idx & 3) * 2;
                    let b0 = vals[byte_idx] as u32;
                    let b1 = vals[byte_idx + 1] as u32;
                    let codes = if bit_shift == 0 {
                        b0 | (b1 << 8)
                    } else {
                        let b2 = vals[byte_idx + 2] as u32;
                        (b0 | (b1 << 8) | (b2 << 16)) >> bit_shift
                    };
                    out[s_idx + c1] = DOSAGES[(codes & 3) as usize];
                    out[s_idx + c2] = DOSAGES[((codes >> 2) & 3) as usize];
                    out[s_idx + c3] = DOSAGES[((codes >> 4) & 3) as usize];
                    out[s_idx + c4] = DOSAGES[((codes >> 6) & 3) as usize];
                    out[s_idx + c5] = DOSAGES[((codes >> 8) & 3) as usize];
                    out[s_idx + c6] = DOSAGES[((codes >> 10) & 3) as usize];
                    out[s_idx + c7] = DOSAGES[((codes >> 12) & 3) as usize];
                    out[final_idx] = DOSAGES[((codes >> 14) & 3) as usize];
                    s_idx = final_idx;
                    val_idx += 8;
                    entry += 8;
                    continue;
                }
            }
            if remaining >= 4
                && let Some(d) = four_single_byte_deltas(data, cursor)
            {
                let c1 = d[0];
                let c2 = c1 + d[1];
                let c3 = c2 + d[2];
                let c4 = c3 + d[3];
                if let Some(final_idx) = s_idx.checked_add(c4)
                    && final_idx < n_samples
                {
                    *pos = cursor + 4;
                    let byte_idx = val_idx >> 2;
                    let bit_shift = (val_idx & 3) * 2;
                    let packed = if bit_shift == 0 {
                        vals[byte_idx] as u16
                    } else {
                        (vals[byte_idx] as u16) | ((vals[byte_idx + 1] as u16) << 8)
                    };
                    let codes = packed >> bit_shift;
                    out[s_idx + c1] = DOSAGES[(codes & 3) as usize];
                    out[s_idx + c2] = DOSAGES[((codes >> 2) & 3) as usize];
                    out[s_idx + c3] = DOSAGES[((codes >> 4) & 3) as usize];
                    out[final_idx] = DOSAGES[((codes >> 6) & 3) as usize];
                    s_idx = final_idx;
                    val_idx += 4;
                    entry += 4;
                    continue;
                }
            }
            let delta = read_delta(data, pos)?;
            s_idx = s_idx
                .checked_add(delta)
                .ok_or("PLINK 2 .pgen difflist sample index overflow")?;
            if s_idx >= n_samples {
                return Err("PLINK 2 .pgen difflist sample index out of bounds".into());
            }
            let code = (vals[val_idx >> 2] >> ((val_idx & 3) * 2)) & 0b11;
            out[s_idx] = DOSAGES[code as usize];
            val_idx += 1;
            entry += 1;
        }
    }
    Ok(())
}

#[cfg(target_endian = "little")]
const fn make_1bit_decode_table() -> [[[u64; 256]; 4]; 4] {
    let mut table = [[[0u64; 256]; 4]; 4];
    let mut lo = 0usize;
    while lo < 4 {
        let mut delta = 0usize;
        while delta < 4 {
            let v0 = match lo {
                0 => 0u8,
                1 => 1,
                2 => 2,
                _ => 255,
            };
            let hi = lo + delta;
            if hi < 4 {
                let v1 = match hi {
                    0 => 0u8,
                    1 => 1,
                    2 => 2,
                    _ => 255,
                };
                let mut bits = 0usize;
                while bits < 256 {
                    let mut packed = 0u64;
                    let mut bit = 0usize;
                    while bit < 8 {
                        let value = if (bits >> bit) & 1 == 0 { v0 } else { v1 };
                        packed |= (value as u64) << (bit * 8);
                        bit += 1;
                    }
                    table[lo][delta][bits] = packed;
                    bits += 1;
                }
            }
            delta += 1;
        }
        lo += 1;
    }
    table
}

#[cfg(target_endian = "little")]
static DECODE_1BIT_TABLE: [[[u64; 256]; 4]; 4] = make_1bit_decode_table();

/// Decode a PLINK 2 `.pgen` 1-bit variant bitmap into dosages (`0, 1, 2, -1`).
///
/// Optimized from `ideavolve` task `pgen_decode_1bit_row` (19.59× speedup).
fn decode_1bit_row(raw: &[u8], pair: u8, out: &mut [MaybeUninit<i8>]) -> Result<()> {
    let nbytes = out.len().div_ceil(8);
    if raw.len() < nbytes {
        return Err("truncated PLINK 2 .pgen 1-bit variant record".into());
    }
    let lo = (pair >> 2) & 0b11;
    let hi = lo
        .checked_add(pair & 0b11)
        .filter(|&v| v <= 3)
        .ok_or_else(|| format!("invalid PLINK 2 .pgen 1-bit allele pair code {pair:#x}"))?;
    let v0 = code_to_dosage(lo);
    let v1 = code_to_dosage(hi);
    let full_bytes = out.len() / 8;

    #[cfg(target_endian = "little")]
    {
        let decode_row = &DECODE_1BIT_TABLE[lo as usize][(hi - lo) as usize];
        let raw_ptr = raw.as_ptr();
        let out_ptr = out.as_mut_ptr();
        let mut byte_index = 0usize;
        while byte_index + 8 <= full_bytes {
            // SAFETY: `byte_index + 8 <= full_bytes <= raw.len()` and `(byte_index + 8) * 8 <= out.len()`.
            unsafe {
                let x0 = *raw_ptr.add(byte_index);
                let x1 = *raw_ptr.add(byte_index + 1);
                let x2 = *raw_ptr.add(byte_index + 2);
                let x3 = *raw_ptr.add(byte_index + 3);
                let x4 = *raw_ptr.add(byte_index + 4);
                let x5 = *raw_ptr.add(byte_index + 5);
                let x6 = *raw_ptr.add(byte_index + 6);
                let x7 = *raw_ptr.add(byte_index + 7);
                out_ptr
                    .add(byte_index * 8)
                    .cast::<u64>()
                    .write_unaligned(decode_row[x0 as usize]);
                out_ptr
                    .add((byte_index + 1) * 8)
                    .cast::<u64>()
                    .write_unaligned(decode_row[x1 as usize]);
                out_ptr
                    .add((byte_index + 2) * 8)
                    .cast::<u64>()
                    .write_unaligned(decode_row[x2 as usize]);
                out_ptr
                    .add((byte_index + 3) * 8)
                    .cast::<u64>()
                    .write_unaligned(decode_row[x3 as usize]);
                out_ptr
                    .add((byte_index + 4) * 8)
                    .cast::<u64>()
                    .write_unaligned(decode_row[x4 as usize]);
                out_ptr
                    .add((byte_index + 5) * 8)
                    .cast::<u64>()
                    .write_unaligned(decode_row[x5 as usize]);
                out_ptr
                    .add((byte_index + 6) * 8)
                    .cast::<u64>()
                    .write_unaligned(decode_row[x6 as usize]);
                out_ptr
                    .add((byte_index + 7) * 8)
                    .cast::<u64>()
                    .write_unaligned(decode_row[x7 as usize]);
            }
            byte_index += 8;
        }
        while byte_index < full_bytes {
            // SAFETY: `byte_index < full_bytes <= raw.len()` and `(byte_index + 1) * 8 <= out.len()`.
            unsafe {
                let bits = *raw_ptr.add(byte_index);
                out_ptr
                    .add(byte_index * 8)
                    .cast::<u64>()
                    .write_unaligned(decode_row[bits as usize]);
            }
            byte_index += 1;
        }
    }

    #[cfg(not(target_endian = "little"))]
    {
        for byte_index in 0..full_bytes {
            let bits = raw[byte_index];
            let start = byte_index * 8;
            for bit_index in 0..8 {
                out[start + bit_index].write(if (bits >> bit_index) & 1 == 0 { v0 } else { v1 });
            }
        }
    }

    let tail = out.len() % 8;
    if tail != 0 {
        let bits = raw[full_bytes];
        let start = full_bytes * 8;
        for bit_index in 0..tail {
            out[start + bit_index].write(if (bits >> bit_index) & 1 == 0 { v0 } else { v1 });
        }
    }
    Ok(())
}

/// Flip `0 <-> 2` across an entire dosage row while preserving `-1`, `1`, and other bytes.
///
/// Optimized from `ideavolve` task `pgen_invert_dosage_row` (16.15× NEON speedup).
fn invert_dosage_row(out: &mut [i8]) {
    #[cfg(target_arch = "aarch64")]
    {
        use core::arch::aarch64::*;
        // SAFETY: NEON is mandatory on aarch64. `i` advances by 128/16 within `out.len()`.
        unsafe {
            let outside_bit_1 = vdupq_n_u8(0xfd);
            let bit_1 = vdupq_n_u8(2);
            let mut i = 0usize;
            while out.len() - i >= 128 {
                let p = out.as_mut_ptr().add(i).cast::<u8>();
                for off in [0usize, 16, 32, 48, 64, 80, 96, 112] {
                    let x = vld1q_u8(p.add(off));
                    let has_other_bits = vtstq_u8(x, outside_bit_1);
                    let flip = vandq_u8(vmvnq_u8(has_other_bits), bit_1);
                    vst1q_u8(p.add(off), veorq_u8(x, flip));
                }
                i += 128;
            }
            while out.len() - i >= 16 {
                let p = out.as_mut_ptr().add(i).cast::<u8>();
                let x = vld1q_u8(p);
                let has_other_bits = vtstq_u8(x, outside_bit_1);
                let flip = vandq_u8(vmvnq_u8(has_other_bits), bit_1);
                vst1q_u8(p, veorq_u8(x, flip));
                i += 16;
            }
            for slot in &mut out[i..] {
                *slot = invert_dosage(*slot);
            }
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        #[target_feature(enable = "avx2")]
        unsafe fn invert_avx2(out: &mut [i8]) {
            use core::arch::x86_64::*;
            let outside = _mm256_set1_epi8(0xfd_u8 as i8);
            let bit1 = _mm256_set1_epi8(2);
            let zero = _mm256_setzero_si256();
            let mut i = 0usize;
            let ptr = out.as_mut_ptr();
            while out.len() - i >= 32 {
                // SAFETY: `out.len() - i >= 32` guarantees 32 writable bytes at `ptr.add(i)`.
                unsafe {
                    let p = ptr.add(i).cast();
                    let x = _mm256_loadu_si256(p);
                    let eq = _mm256_cmpeq_epi8(_mm256_and_si256(x, outside), zero);
                    let flip = _mm256_and_si256(eq, bit1);
                    _mm256_storeu_si256(p, _mm256_xor_si256(x, flip));
                }
                i += 32;
            }
            for slot in &mut out[i..] {
                *slot = invert_dosage(*slot);
            }
        }
        if is_x86_feature_detected!("avx2") {
            // SAFETY: runtime-verified `avx2` support above.
            unsafe { invert_avx2(out) };
            return;
        }
        for slot in out.iter_mut() {
            *slot = invert_dosage(*slot);
        }
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        for slot in out.iter_mut() {
            *slot = invert_dosage(*slot);
        }
    }
}

fn is_ld(vrtype: u8) -> bool {
    matches!(vrtype & 7, 2 | 3)
}

/// Decode the main track before exposing any initialized storage to difflists.
fn decode_record<'a>(
    vrtype: u8,
    data: &[u8],
    prev_non_ld: Option<&[i8]>,
    out: &'a mut [MaybeUninit<i8>],
) -> Result<&'a mut [i8]> {
    if vrtype & 0x08 != 0 || vrtype & 0xe0 != 0 {
        return Err(format!(
            "unsupported PLINK 2 .pgen vrtype {vrtype:#x} (multiallelic/dosage aux tracks not yet supported)"
        )
        .into());
    }
    let kind = vrtype & 7;
    let mut pos = 0;
    match kind {
        0 => {
            if data.len() < out.len().div_ceil(4) {
                return Err("truncated PLINK 2 .pgen 2-bit variant record".into());
            }
            decode_2bit_row(data, out);
        }
        1 => {
            pos = 1 + out.len().div_ceil(8);
            if data.len() < pos {
                return Err("truncated PLINK 2 .pgen 1-bit variant record".into());
            }
            decode_1bit_row(&data[1..pos], data[0], out)?;
        }
        2 | 3 => {
            let prev = prev_non_ld.ok_or("PLINK 2 .pgen LD record without prior anchor")?;
            assert_eq!(prev.len(), out.len());
            for (slot, &value) in out.iter_mut().zip(prev) {
                slot.write(value);
            }
        }
        4..=7 => out.fill(MaybeUninit::new(code_to_dosage(kind - 4))),
        _ => unreachable!(),
    }
    // SAFETY: each successful branch wrote the entire row, including scalar tails.
    // MaybeUninit<i8> has identical layout to i8 and we retain exclusive access.
    let row = unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr().cast::<i8>(), out.len()) };
    if kind != 0 {
        apply_difflist(data, &mut pos, row)?;
    }
    if kind == 3 {
        // Exceptions are stored in pre-inversion polarity.
        invert_dosage_row(row);
    }
    Ok(row)
}

fn resolve_pgen_paths(path: &Path) -> (PathBuf, PathBuf, PathBuf) {
    crate::io::resolve_triplet_paths(path, ["pgen", "pvar", "psam"])
}

struct PsamData {
    fid: Vec<String>,
    iid: Vec<String>,
    sex: Vec<i8>,
}

fn parse_psam(path: &Path) -> Result<PsamData> {
    let reader = BufReader::new(File::open(path)?);
    let mut fid_col: Option<usize> = None;
    let mut iid_col: Option<usize> = None;
    let mut sex_col: Option<usize> = None;
    let mut header_seen = false;

    let mut fid = Vec::new();
    let mut iid = Vec::new();
    let mut sex = Vec::new();

    for (line_no, line) in reader.lines().enumerate() {
        let line = line?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Some(hdr) = trimmed.strip_prefix('#') {
            if hdr.starts_with('#') || header_seen {
                continue;
            }
            header_seen = true;
            for (i, name) in hdr.split_whitespace().enumerate() {
                match name.to_ascii_uppercase().as_str() {
                    "FID" => fid_col = Some(i),
                    "IID" => iid_col = Some(i),
                    "SEX" => sex_col = Some(i),
                    _ => {}
                }
            }
            if iid_col.is_none() {
                return Err(
                    format!(".psam header on line {} missing IID column", line_no + 1).into(),
                );
            }
            continue;
        }
        let cols: Vec<&str> = trimmed.split_whitespace().collect();
        if !header_seen {
            // Detect unprefixed PLINK 2 header (`FID IID ...` or `IID ...`) on first data line.
            if fid.is_empty()
                && cols.iter().any(|c| c.eq_ignore_ascii_case("IID"))
                && cols
                    .iter()
                    .all(|c| !c.chars().all(|ch| ch.is_ascii_digit()))
            {
                header_seen = true;
                for (i, name) in cols.iter().enumerate() {
                    match name.to_ascii_uppercase().as_str() {
                        "FID" => fid_col = Some(i),
                        "IID" => iid_col = Some(i),
                        "SEX" => sex_col = Some(i),
                        _ => {}
                    }
                }
                continue;
            }
            // Headerless .fam fallback: FID IID PAT MAT SEX PHENO
            if cols.len() < 2 {
                return Err(format!("invalid .psam line {}", line_no + 1).into());
            }
            fid.push(cols[0].to_owned());
            iid.push(cols[1].to_owned());
            sex.push(cols.get(4).and_then(|s| s.parse::<i8>().ok()).unwrap_or(0));
            continue;
        }
        let ic = iid_col.unwrap();
        let sample = *cols
            .get(ic)
            .ok_or_else(|| format!(".psam line {} missing IID column", line_no + 1))?;
        let fam = fid_col.and_then(|fc| cols.get(fc).copied()).unwrap_or("0");
        let sx = sex_col
            .and_then(|sc| cols.get(sc).copied())
            .and_then(|s| s.parse::<i8>().ok())
            .unwrap_or(0);
        fid.push(fam.to_owned());
        iid.push(sample.to_owned());
        sex.push(sx);
    }
    Ok(PsamData { fid, iid, sex })
}

struct PvarData {
    contigs: Vec<String>,
    contig_lookup: HashMap<String, usize>,
    contig_idx: Vec<usize>,
    positions: Vec<u64>,
    variant_ids: Vec<String>,
    refs: Vec<String>,
    alts: Vec<String>,
}

fn parse_pvar(path: &Path) -> Result<PvarData> {
    let reader = BufReader::new(File::open(path)?);
    // PLINK 2 headerless .pvar defaults to .bim column order: CHROM ID CM POS ALT REF.
    let mut header_seen = false;
    let mut chrom_col = 0usize;
    let mut pos_col = 3usize;
    let mut id_col = Some(1usize);
    let mut ref_col = Some(5usize);
    let mut alt_col = Some(4usize);
    let mut min_cols = 4usize;

    let mut contigs = Vec::new();
    let mut contig_lookup: HashMap<String, usize> = HashMap::new();
    let mut contig_idx = Vec::new();
    let mut positions = Vec::new();
    let mut variant_ids = Vec::new();
    let mut refs = Vec::new();
    let mut alts = Vec::new();

    for (line_no, line) in reader.lines().enumerate() {
        let line = line?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Some(hdr) = trimmed.strip_prefix('#') {
            if hdr.starts_with('#') || header_seen {
                continue;
            }
            header_seen = true;
            let cols: Vec<&str> = hdr.split_whitespace().collect();
            let mut found_chrom = None;
            let mut found_pos = None;
            id_col = None;
            ref_col = None;
            alt_col = None;
            for (i, name) in cols.iter().enumerate() {
                match name.to_ascii_uppercase().as_str() {
                    "CHROM" => found_chrom = Some(i),
                    "POS" => found_pos = Some(i),
                    "ID" => id_col = Some(i),
                    "REF" => ref_col = Some(i),
                    "ALT" => alt_col = Some(i),
                    _ => {}
                }
            }
            chrom_col = found_chrom
                .ok_or_else(|| format!(".pvar header on line {} missing CHROM", line_no + 1))?;
            pos_col = found_pos
                .ok_or_else(|| format!(".pvar header on line {} missing POS", line_no + 1))?;
            min_cols = chrom_col.max(pos_col) + 1;
            continue;
        }
        let cols: Vec<&str> = trimmed.split_whitespace().collect();
        if cols.len() < min_cols {
            return Err(format!("invalid .pvar line {}: too few columns", line_no + 1).into());
        }
        let chrom = cols[chrom_col];
        let cid = if let Some(&id) = contig_lookup.get(chrom) {
            id
        } else {
            let id = contigs.len();
            contigs.push(chrom.to_owned());
            contig_lookup.insert(chrom.to_owned(), id);
            id
        };
        let pos: u64 = cols[pos_col]
            .parse()
            .map_err(|_| format!("invalid POS on .pvar line {}", line_no + 1))?;
        contig_idx.push(cid);
        positions.push(pos);
        variant_ids.push(
            id_col
                .and_then(|c| cols.get(c).copied())
                .unwrap_or(".")
                .to_owned(),
        );
        refs.push(
            ref_col
                .and_then(|c| cols.get(c).copied())
                .unwrap_or(".")
                .to_owned(),
        );
        alts.push(
            alt_col
                .and_then(|c| cols.get(c).copied())
                .unwrap_or(".")
                .to_owned(),
        );
    }

    Ok(PvarData {
        contigs,
        contig_lookup,
        contig_idx,
        positions,
        variant_ids,
        refs,
        alts,
    })
}

#[derive(Debug, Clone)]
enum PgenLayout {
    /// Fixed-width SNP-major 2-bit records starting at `data_offset`.
    Fixed { data_offset: u64 },
    /// Variable-width mode `0x10` record index parsed from the file header.
    Variable {
        vrtypes: Vec<u8>,
        offsets: Vec<u64>,
        lens: Vec<u32>,
    },
}

struct Record {
    vrtype: u8,
    offset: u64,
    len: usize,
    // An unselected anchor is needed for decoding but has no output row.
    hidden: bool,
}

impl PgenLayout {
    fn record(&self, idx: usize, n_samples: usize) -> Record {
        let (vrtype, offset, len) = match self {
            Self::Fixed { data_offset } => {
                let len = n_samples.div_ceil(4);
                (0, data_offset + idx as u64 * len as u64, len)
            }
            Self::Variable {
                vrtypes,
                offsets,
                lens,
            } => (vrtypes[idx], offsets[idx], lens[idx] as usize),
        };
        Record {
            vrtype,
            offset,
            len,
            hidden: false,
        }
    }
}

/// Read adjacent records together, even if a batch contains several sparse runs.
fn read_records(file: &mut File, records: &[Record], raw: &mut [u8]) -> Result<()> {
    let mut pos = 0;
    for run in records.chunk_by(|a, b| a.offset + a.len as u64 == b.offset) {
        let len = run.iter().map(|r| r.len).sum::<usize>();
        file.seek(SeekFrom::Start(run[0].offset))?;
        file.read_exact(&mut raw[pos..pos + len])?;
        pos += len;
    }
    Ok(())
}

#[derive(Default)]
struct Scratch {
    anchor: Vec<MaybeUninit<i8>>,
    row: Vec<MaybeUninit<i8>>,
}

struct Chain<'a> {
    records: &'a [Record],
    raw: &'a [u8],
    dst: &'a mut [MaybeUninit<i8>],
}

impl Chain<'_> {
    /// All LD records in a chain reference its first row, never another LD row.
    fn decode(self, n_all: usize, subset: Option<&[usize]>, scratch: &mut Scratch) -> Result<()> {
        let n_out = subset.map_or(n_all, <[usize]>::len);
        let (first, rest) = self.records.split_first().unwrap();
        let (head, rows) = self.dst.split_at_mut(if first.hidden { 0 } else { n_out });
        let mut raw = self.raw;
        let anchor = first.decode(&mut raw, None, head, n_all, subset, &mut scratch.anchor)?;
        assert_eq!(rows.len(), rest.len() * n_out);
        for (record, dst) in rest.iter().zip(rows.chunks_exact_mut(n_out)) {
            record.decode(&mut raw, Some(anchor), dst, n_all, subset, &mut scratch.row)?;
        }
        Ok(())
    }
}

impl Record {
    fn decode<'a>(
        &self,
        raw: &mut &[u8],
        anchor: Option<&[i8]>,
        dst: &'a mut [MaybeUninit<i8>],
        n_all: usize,
        subset: Option<&[usize]>,
        scratch: &'a mut Vec<MaybeUninit<i8>>,
    ) -> Result<&'a [i8]> {
        let (data, rest) = raw.split_at(self.len);
        *raw = rest;
        if subset.is_none() && !dst.is_empty() {
            return Ok(decode_record(self.vrtype, data, anchor, dst)?);
        }
        scratch.resize(n_all, MaybeUninit::uninit());
        let row = decode_record(self.vrtype, data, anchor, scratch)?;
        if !dst.is_empty() {
            let ids = subset.unwrap();
            assert_eq!(ids.len(), dst.len());
            for (slot, &idx) in dst.iter_mut().zip(ids) {
                slot.write(row[idx]);
            }
        }
        Ok(row)
    }
}

/// Handle to a validated local PLINK 2 `.pgen`/`.pvar`/`.psam` fileset.
#[derive(Debug, Clone)]
pub struct PgenDataset {
    pgen_path: PathBuf,
    fid: Vec<String>,
    samples: Vec<String>,
    sex: Vec<i8>,
    contigs: Vec<String>,
    contig_lookup: HashMap<String, usize>,
    contig_idx: Vec<usize>,
    positions: Vec<u64>,
    variant_ids: Vec<String>,
    refs: Vec<String>,
    alts: Vec<String>,
    layout: PgenLayout,
}

fn parse_var_layout(
    f: &mut File,
    file_len: u64,
    n_variants: usize,
    n_samples: usize,
    hdr_ctl: u8,
) -> Result<PgenLayout> {
    // Allow `hdr_ctl` provisional-ref encodings (bits 6..7: 0x00, 0x40, 0x80, 0xc0)
    // as long as unsupported allele-count/reserved bits (0x38) are zero.
    //   bits 0..2: vrec_len bytes = (hdr_ctl & 3) + 1
    //   bit 2 (0x04): 0 -> 4-bit vrtype, 1 -> 8-bit vrtype (with phase/aux flags)
    if hdr_ctl & 0x38 != 0 {
        return Err(format!(
            "unsupported PLINK 2 .pgen header control byte {hdr_ctl:#x} (unsupported allele-count/reserved bits)"
        )
        .into());
    }
    let vrec_len_bytes = ((hdr_ctl & 0x03) + 1) as usize;
    let byte_vrtype = (hdr_ctl & 0x04) != 0;
    let block_ct = n_variants.div_ceil(PGEN_BLOCK_SIZE);

    let mut base_offsets = Vec::with_capacity(block_ct);
    let mut b8 = [0u8; 8];
    for _ in 0..block_ct {
        f.read_exact(&mut b8)
            .map_err(|_| "truncated PLINK 2 .pgen block offset table")?;
        base_offsets.push(u64::from_le_bytes(b8));
    }

    let mut vrtypes = Vec::with_capacity(n_variants);
    let mut offsets = Vec::with_capacity(n_variants);
    let mut lens = Vec::with_capacity(n_variants);

    let header_end = f.stream_position()?;
    for (bi, &base_off) in base_offsets.iter().enumerate() {
        let b_start = bi * PGEN_BLOCK_SIZE;
        let b_len = (n_variants - b_start).min(PGEN_BLOCK_SIZE);
        let vr_bytes = if byte_vrtype {
            b_len
        } else {
            b_len.div_ceil(2)
        };
        let mut vr_buf = vec![0u8; vr_bytes];
        f.read_exact(&mut vr_buf)
            .map_err(|_| "truncated PLINK 2 .pgen vrtype table")?;
        let mut len_buf = vec![0u8; b_len * vrec_len_bytes];
        f.read_exact(&mut len_buf)
            .map_err(|_| "truncated PLINK 2 .pgen record length table")?;
        let table_end = f.stream_position()?;
        if base_off < table_end.max(header_end) {
            return Err("PLINK 2 .pgen block offset overlaps header table".into());
        }

        let mut off = base_off;
        for i in 0..b_len {
            let vrt = if byte_vrtype {
                vr_buf[i]
            } else {
                (vr_buf[i / 2] >> (4 * (i % 2))) & 0x0f
            };
            let mut ln = 0u32;
            for b in 0..vrec_len_bytes {
                ln |= u32::from(len_buf[i * vrec_len_bytes + b]) << (8 * b);
            }
            let next_off = off
                .checked_add(u64::from(ln))
                .ok_or("PLINK 2 .pgen record offset overflow")?;
            if next_off > file_len {
                return Err("PLINK 2 .pgen record extends past end of file".into());
            }
            vrtypes.push(vrt);
            offsets.push(off);
            lens.push(ln);
            off = next_off;
        }
    }
    let _ = n_samples;
    Ok(PgenLayout::Variable {
        vrtypes,
        offsets,
        lens,
    })
}

impl PgenDataset {
    /// Open a PLINK 2 fileset from a prefix (`"cohort"`) or any of `.pgen`/`.pvar`/`.psam`.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let (pgen, pvar, psam) = resolve_pgen_paths(path.as_ref());
        Self::open_files(pgen, pvar, psam)
    }

    /// Open a PLINK 2 fileset from explicit `.pgen`, `.pvar`, and `.psam` paths.
    pub fn open_files(
        pgen: impl AsRef<Path>,
        pvar: impl AsRef<Path>,
        psam: impl AsRef<Path>,
    ) -> Result<Self> {
        let pgen_path = pgen.as_ref().to_path_buf();
        let psam = parse_psam(psam.as_ref())?;
        let pvar = parse_pvar(pvar.as_ref())?;

        let n_samples = psam.iid.len();
        let n_variants = pvar.positions.len();
        let bytes_per_snp = n_samples.div_ceil(4) as u64;

        let mut f = File::open(&pgen_path)?;
        let file_len = f.metadata()?.len();
        let mut prefix = [0u8; 3];
        f.read_exact(&mut prefix)
            .map_err(|_| "truncated PLINK 2 .pgen header")?;
        if prefix[0..2] != PGEN_MAGIC {
            return Err("invalid PLINK 2 .pgen magic bytes (expected 6c 1b)".into());
        }

        let layout = match prefix[2] {
            0x01 => {
                return Err("PLINK 1 .bed file (mode 0x01); use PlinkDataset::open instead".into());
            }
            0x02 => {
                let expected = 3u64
                    .checked_add(
                        (n_variants as u64)
                            .checked_mul(bytes_per_snp)
                            .ok_or("PLINK 2 .pgen size overflow")?,
                    )
                    .ok_or("PLINK 2 .pgen size overflow")?;
                if file_len != expected {
                    return Err(format!(
                        "PLINK 2 .pgen (mode 0x02) size mismatch: expected {expected}, got {file_len}"
                    )
                    .into());
                }
                PgenLayout::Fixed { data_offset: 3 }
            }
            0x03 => {
                let mut rest = [0u8; 9];
                f.read_exact(&mut rest)
                    .map_err(|_| "truncated PLINK 2 .pgen mode 0x03 header")?;
                let hdr_nv = u32::from_le_bytes(rest[0..4].try_into().unwrap()) as usize;
                let hdr_ns = u32::from_le_bytes(rest[4..8].try_into().unwrap()) as usize;
                if hdr_nv != n_variants || hdr_ns != n_samples {
                    return Err(format!(
                        "PLINK 2 .pgen header ({hdr_nv}x{hdr_ns}) does not match .pvar/.psam ({n_variants}x{n_samples})"
                    )
                    .into());
                }
                let expected = 12u64
                    .checked_add(
                        (n_variants as u64)
                            .checked_mul(bytes_per_snp)
                            .ok_or("PLINK 2 .pgen size overflow")?,
                    )
                    .ok_or("PLINK 2 .pgen size overflow")?;
                if file_len != expected {
                    return Err(format!(
                        "PLINK 2 .pgen (mode 0x03) size mismatch: expected {expected}, got {file_len}"
                    )
                    .into());
                }
                PgenLayout::Fixed { data_offset: 12 }
            }
            0x10 => {
                let mut rest = [0u8; 9];
                f.read_exact(&mut rest)
                    .map_err(|_| "truncated PLINK 2 .pgen mode 0x10 header")?;
                let hdr_nv = u32::from_le_bytes(rest[0..4].try_into().unwrap()) as usize;
                let hdr_ns = u32::from_le_bytes(rest[4..8].try_into().unwrap()) as usize;
                let hdr_ctl = rest[8];
                if hdr_nv != n_variants || hdr_ns != n_samples {
                    return Err(format!(
                        "PLINK 2 .pgen header ({hdr_nv}x{hdr_ns}) does not match .pvar/.psam ({n_variants}x{n_samples})"
                    )
                    .into());
                }
                parse_var_layout(&mut f, file_len, n_variants, n_samples, hdr_ctl)?
            }
            other => {
                return Err(format!(
                    "unsupported PLINK 2 .pgen storage mode {other:#x} (supported: 0x02, 0x03, 0x10)"
                )
                .into());
            }
        };

        Ok(Self {
            pgen_path,
            fid: psam.fid,
            samples: psam.iid,
            sex: psam.sex,
            contigs: pvar.contigs,
            contig_lookup: pvar.contig_lookup,
            contig_idx: pvar.contig_idx,
            positions: pvar.positions,
            variant_ids: pvar.variant_ids,
            refs: pvar.refs,
            alts: pvar.alts,
            layout,
        })
    }

    pub fn fid(&self) -> &[String] {
        &self.fid
    }
    pub fn samples(&self) -> &[String] {
        &self.samples
    }
    pub fn sex(&self) -> &[i8] {
        &self.sex
    }
    pub fn contigs(&self) -> &[String] {
        &self.contigs
    }
    pub fn positions(&self) -> &[u64] {
        &self.positions
    }
    pub fn variant_ids(&self) -> &[String] {
        &self.variant_ids
    }
    pub fn refs(&self) -> &[String] {
        &self.refs
    }
    pub fn alts(&self) -> &[String] {
        &self.alts
    }
    pub fn n_variants(&self) -> usize {
        self.positions.len()
    }
    pub fn n_samples(&self) -> usize {
        self.samples.len()
    }

    fn select_variants(
        &self,
        contig: &str,
        region: crate::Region,
        callable: Callable<'_>,
    ) -> Result<Vec<usize>> {
        crate::io::select_variants(
            &self.contig_lookup,
            &self.contig_idx,
            &self.positions,
            contig,
            region,
            callable,
        )
        .map(|(indices, _)| indices)
    }

    /// Load diploid biallelic dosages (`0 = hom_ref, 1 = het, 2 = hom_alt, -1 = missing`)
    /// for a contig/region and optional sample subset.
    pub fn load_dosages(&self, q: &RegionQuery<'_>, callable: Callable<'_>) -> Result<DosageBlock> {
        let n_all = self.n_samples();
        let selected = q
            .samples
            .map(|ids| resolve_sample_indices(&self.samples, Some(ids)))
            .transpose()?;
        let subset = selected
            .as_deref()
            .filter(|ids| !ids.iter().copied().eq(0..n_all));
        let indices = self.select_variants(q.contig, q.region, callable)?;
        let n_out_samples = subset.map_or(n_all, <[usize]>::len);
        let n_out_variants = indices.len();
        let sample_ids = match subset {
            None => self.samples.clone(),
            Some(ids) => ids.iter().map(|&i| self.samples[i].clone()).collect(),
        };
        let positions = indices.iter().map(|&i| self.positions[i]).collect();
        let len = n_out_variants
            .checked_mul(n_out_samples)
            .ok_or("dosage matrix overflow")?;
        let mut dosages = Vec::with_capacity(len);
        if len != 0 {
            self.decode_batches(&indices, subset, &mut dosages.spare_capacity_mut()[..len])?;
            // SAFETY: successful batches exhaust exactly these rows. Every visible
            // record initializes a full row or writes every requested sample.
            unsafe { dosages.set_len(len) };
        }

        Ok(DosageBlock {
            sample_ids,
            positions,
            n_variants: n_out_variants,
            n_samples: n_out_samples,
            dosages,
        })
    }

    fn decode_batches(
        &self,
        indices: &[usize],
        subset: Option<&[usize]>,
        mut dst: &mut [MaybeUninit<i8>],
    ) -> Result<()> {
        // Bound staging space for both dense and highly compressed records.
        const RAW_LIMIT: usize = 16 << 20;
        const ROW_LIMIT: usize = 16_384;
        let n_all = self.n_samples();
        let n_out = subset.map_or(n_all, <[usize]>::len);
        let mut file = File::open(&self.pgen_path)?;
        let mut raw = Vec::new();
        let mut records = Vec::new();
        let mut previous = None;
        let mut anchor = None;
        let mut pending = indices.iter().copied().peekable();
        while pending.peek().is_some() {
            records.clear();
            let mut bytes = 0usize;
            while bytes < RAW_LIMIT && records.len() < ROW_LIMIT {
                let Some(idx) = pending.next() else { break };
                let record = self.layout.record(idx, n_all);
                if is_ld(record.vrtype) {
                    // Only skipped variants can change the anchor between selected rows.
                    let start = previous.map_or(0, |prev| prev + 1);
                    let skipped = (start..idx)
                        .rev()
                        .find(|&i| !is_ld(self.layout.record(i, n_all).vrtype));
                    if records.is_empty() || skipped.is_some() {
                        anchor = skipped.or(anchor);
                        let idx = anchor
                            .ok_or("PLINK 2 .pgen LD record has no preceding non-LD anchor")?;
                        let mut hidden = self.layout.record(idx, n_all);
                        hidden.hidden = true;
                        bytes = bytes.checked_add(hidden.len).ok_or("PGEN batch overflow")?;
                        records.push(hidden);
                    }
                } else {
                    anchor = Some(idx);
                }
                previous = Some(idx);
                bytes = bytes.checked_add(record.len).ok_or("PGEN batch overflow")?;
                records.push(record);
            }
            if raw.len() < bytes {
                raw.resize(bytes, 0);
            }
            read_records(&mut file, &records, &mut raw[..bytes])?;

            let mut jobs = Vec::new();
            let mut input = &raw[..bytes];
            for chain in records.chunk_by(|_, next| is_ld(next.vrtype)) {
                let len = chain.iter().map(|r| r.len).sum::<usize>();
                let rows = chain.len() - usize::from(chain[0].hidden);
                let (data, rest) = input.split_at(len);
                input = rest;
                let (out, rest) = dst.split_at_mut(rows * n_out);
                dst = rest;
                jobs.push(Chain {
                    records: chain,
                    raw: data,
                    dst: out,
                });
            }
            #[cfg(feature = "parallel")]
            if jobs.len() > 1 && bytes.max(jobs.len().saturating_mul(n_all)) >= 256 * 1024 {
                use rayon::prelude::*;
                jobs.into_par_iter()
                    .try_for_each_init(Scratch::default, |scratch, job| {
                        job.decode(n_all, subset, scratch)
                    })?;
                continue;
            }
            let mut scratch = Scratch::default();
            for job in jobs {
                job.decode(n_all, subset, &mut scratch)?;
            }
        }
        assert!(dst.is_empty());
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write_varint(mut v: usize, dst: &mut Vec<u8>) {
        while v >= 0x80 {
            dst.push(((v as u8) & 0x7f) | 0x80);
            v >>= 7;
        }
        dst.push(v as u8);
    }

    #[test]
    fn two_bit_all_bytes_and_tails() {
        let raw: Vec<_> = (0..=255).collect();
        let mut buf = [MaybeUninit::uninit(); 1025];
        for len in 0usize..=1024 {
            let row =
                decode_record(0, &raw[..len.div_ceil(4)], None, &mut buf[1..][..len]).unwrap();
            for (i, &value) in row.iter().enumerate() {
                assert_eq!(value, code_to_dosage(raw[i / 4] >> (2 * (i % 4))));
            }
        }
        assert!(decode_record(0, &raw, None, &mut buf).is_err());
    }

    #[test]
    fn ld_anchors_across_batches_and_sparse_selections() {
        use crate::io::Filter;
        use std::fmt::Write;

        // The first copy lands at the end of a batch. Its exception must
        // never become part of the anchor for the next (inverted) copy.
        const N: usize = 67;
        const B: usize = 16_384;
        let mut kinds = vec![4; B - 1];
        kinds.extend([2, 3, 6, 0x12, 3, 8]);
        let count = kinds.len();
        let mut lengths = vec![0; count];
        lengths[B - 1] = 4;
        lengths[B + 2] = 2;
        let mut file = vec![0x6c, 0x1b, 0x10];
        file.extend((count as u32).to_le_bytes());
        file.extend((N as u32).to_le_bytes());
        file.push(4);
        file.extend(((20 + 2 * count) as u64).to_le_bytes());
        file.extend(kinds);
        file.extend(lengths);
        file.extend([1, 66, 0, 3, 0, 0xff]); // missing at 66, then empty diff + phase
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("test");
        let mut psam = String::from("#IID\n");
        for i in 0..N {
            writeln!(psam, "s{i}").unwrap();
        }
        let mut pvar = String::from("#CHROM POS ID REF ALT\n");
        for i in 1..=count {
            writeln!(pvar, "1 {i} rs{i} A G").unwrap();
        }
        std::fs::write(path.with_extension("psam"), psam).unwrap();
        std::fs::write(path.with_extension("pvar"), pvar).unwrap();
        std::fs::write(path.with_extension("pgen"), file).unwrap();
        let ds = PgenDataset::open(path).unwrap();
        let b = B as u64;
        let mut q = RegionQuery {
            contig: "1",
            region: crate::Region {
                start: 1,
                end: b + 4,
                width: 1,
            },
            samples: None,
            filter: Filter::All,
        };
        let all = ds.load_dosages(&q, Callable::All).unwrap();
        assert_eq!(all.dosages[B * N - 1], -1);
        assert_eq!(&all.dosages[B * N..(B + 1) * N], &[2; N]);
        let ranges = [(b, b + 1), (b + 3, b + 4)];
        for samples in [None, Some(["s66", "s0"].as_slice())] {
            q.samples = samples;
            let block = ds.load_dosages(&q, Callable::Intervals(&ranges)).unwrap();
            let n = block.n_samples;
            let mut expected = vec![0; n];
            expected[if samples.is_some() { 0 } else { 66 }] = -1;
            expected.extend(vec![2; 2 * n]);
            expected.extend(vec![0; n]);
            assert_eq!(block.dosages, expected);
        }
        // Unsupported aux tracks still fail when selected.
        q.samples = None;
        q.region.end += 1;
        assert!(ds.load_dosages(&q, Callable::All).is_err());
    }

    #[test]
    fn decode_1bit_row_and_invert_dosage_match_scalar() {
        let mut seed = 0xd1b5_4a32_d192_ed03u64;
        let mut next_u8 = || -> u8 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            (seed >> 56) as u8
        };

        // Every valid (lo, hi) allele pair across lengths 0..=140.
        for lo in 0u8..4 {
            for delta in 0u8..(4 - lo) {
                let pair = (lo << 2) | delta;
                let v0 = code_to_dosage(lo);
                let v1 = code_to_dosage(lo + delta);
                for len in [0usize, 1, 7, 8, 9, 15, 63, 64, 65, 131] {
                    let nbytes = len.div_ceil(8);
                    let raw: Vec<u8> = (0..nbytes).map(|_| next_u8()).collect();
                    let mut record = vec![pair];
                    record.extend_from_slice(&raw);
                    let mut buf = vec![MaybeUninit::uninit(); len];
                    let got = decode_record(1, &record, None, &mut buf).unwrap();
                    for (i, &g) in got.iter().enumerate() {
                        let exp = if (raw[i / 8] >> (i % 8)) & 1 == 0 {
                            v0
                        } else {
                            v1
                        };
                        assert_eq!(g, exp, "pair={pair:#x} len={len} i={i}");
                    }
                }
            }
        }
        // Invalid pair (lo=3, delta=1 -> hi=4) and truncated input must error.
        assert!(decode_1bit_row(&[0; 2], (3 << 2) | 1, &mut [MaybeUninit::uninit(); 8]).is_err());
        assert!(decode_1bit_row(&[0; 1], 0x01, &mut [MaybeUninit::uninit(); 9]).is_err());

        // invert_dosage_row across all 256 byte values and lengths 0..=160 (incl. unaligned offset).
        for len in 0..=160 {
            let mut buf: Vec<i8> = (0..len + 3).map(|_| next_u8() as i8).collect();
            let offset = len % 3;
            let orig = buf[offset..offset + len].to_vec();
            invert_dosage_row(&mut buf[offset..offset + len]);
            for (i, (&before, &after)) in orig.iter().zip(&buf[offset..offset + len]).enumerate() {
                assert_eq!(
                    after,
                    invert_dosage(before),
                    "len={len} i={i} before={before}"
                );
            }
        }
    }

    #[test]
    fn apply_difflist_matches_reference_across_group_sizes() {
        for (n_samples, indices) in [
            (100usize, vec![]),
            (100, vec![0usize]),
            (200, vec![1, 5, 10, 11]),
            (200, (0..8).map(|i| i * 3 + 2).collect::<Vec<_>>()),
            (300, (0..64).map(|i| i * 4).collect::<Vec<_>>()),
            (400, (0..65).map(|i| i * 5).collect::<Vec<_>>()),
            (2000, (0..130).map(|i| i * 15).collect::<Vec<_>>()),
            (5000, vec![1, 300, 1200, 4999]), // multi-byte deltas
            // Regression: remaining == 8 and val_idx % 4 == 0 (count=12 -> vals.len()=3).
            (
                400,
                vec![0, 128, 256, 384, 385, 386, 387, 388, 389, 390, 391, 392],
            ),
        ] {
            let count = indices.len();
            let mut data = Vec::new();
            let mut expected = vec![0i8; n_samples];
            if count > 0 {
                write_varint(count, &mut data);
                let group_ct = count.div_ceil(64);
                let sid_bytes = sample_id_byte_ct(n_samples);
                for g in 0..group_ct {
                    let s = indices[g * 64];
                    for b in 0..sid_bytes {
                        data.push(((s >> (8 * b)) & 0xff) as u8);
                    }
                }
                data.extend(std::iter::repeat_n(0u8, group_ct - 1));
                let val_bytes = count.div_ceil(4);
                let mut vals = vec![0u8; val_bytes];
                for (k, &s_idx) in indices.iter().enumerate() {
                    let code = ((k % 3) + 1) as u8;
                    vals[k / 4] |= code << (2 * (k % 4));
                    expected[s_idx] = code_to_dosage(code);
                }
                data.extend_from_slice(&vals);
                for g in 0..group_ct {
                    let start = g * 64;
                    let end = (start + 64).min(count);
                    for k in (start + 1)..end {
                        write_varint(indices[k] - indices[k - 1], &mut data);
                    }
                }
            }
            let mut out = vec![0i8; n_samples];
            let mut pos = 0usize;
            apply_difflist(&data, &mut pos, &mut out).unwrap();
            assert_eq!(out, expected, "n_samples={n_samples} count={count}");
            assert_eq!(pos, data.len());
        }

        // Out-of-bounds count, out-of-bounds sample index, and truncated data must error.
        let mut out = vec![0i8; 10];
        let mut pos = 0usize;
        assert!(apply_difflist(&[11], &mut pos, &mut out).is_err());
        pos = 0;
        assert!(apply_difflist(&[1, 10, 0, 1], &mut pos, &mut out).is_err());
        pos = 0;
        assert!(apply_difflist(&[2, 0, 0], &mut pos, &mut out).is_err());
    }
}
