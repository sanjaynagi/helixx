//! Streaming plain VCF and gzipped/BGZF VCF (`.vcf.gz`) reader.
//!
//! Plain `.vcf` requires zero additional dependencies. Gzipped and multi-member
//! BGZF `.vcf.gz` files are detected by magic bytes and decoded via `flate2`
//! (`zlib-rs`) when the `gzip` feature is enabled, with automatic Tabix (`.tbi`)
//! and CSI (`.csi`) random-access seeking when a sibling index file is present.
#[cfg(feature = "gzip")]
pub(crate) mod index;
use crate::{
    Callable, Counts, Region, Result, Window, Windows,
    io::{
        DosageBlock, Filter, QcAccumulator, QcSummary, Query, RegionQuery, resolve_population_map,
        resolve_sample_indices,
    },
};
use std::{
    fs::File,
    io::{BufRead, BufReader, Read, Seek, SeekFrom},
    path::{Path, PathBuf},
};

const READ_BUF_BYTES: usize = 256 * 1024;

/// Options controlling VCF parsing and callable-interval masking.
#[derive(Debug, Clone, Copy, Default)]
pub struct VcfOptions<'a> {
    pub callable: Callable<'a>,
    /// When `true`, skip indels, MNPs, symbolic alleles, and sites with >4 alleles
    /// instead of returning an error.
    pub skip_non_snps: bool,
}

/// Handle to a local plain VCF or gzipped/BGZF VCF file.
#[derive(Debug, Clone)]
pub struct VcfDataset {
    path: PathBuf,
    samples: Vec<String>,
    data_offset: u64,
    is_gzip: bool,
    #[cfg(feature = "gzip")]
    index_path: Option<PathBuf>,
}

fn detect_gzip(path: &Path) -> Result<bool> {
    let mut f = File::open(path)?;
    let mut magic = [0u8; 2];
    let n = f.read(&mut magic)?;
    Ok(n == 2 && magic == [0x1f, 0x8b])
}

fn open_reader(path: &Path, is_gzip: bool, data_offset: u64) -> Result<Box<dyn BufRead>> {
    let mut f = File::open(path)?;
    if is_gzip {
        #[cfg(feature = "gzip")]
        {
            let dec = flate2::read::MultiGzDecoder::new(f);
            Ok(Box::new(BufReader::with_capacity(READ_BUF_BYTES, dec)))
        }
        #[cfg(not(feature = "gzip"))]
        {
            let _ = &mut f;
            let _ = data_offset;
            Err("gzip VCF support requires compiling with the `gzip` feature".into())
        }
    } else {
        if data_offset > 0 {
            f.seek(SeekFrom::Start(data_offset))?;
        }
        Ok(Box::new(BufReader::with_capacity(READ_BUF_BYTES, f)))
    }
}

#[inline]
fn strip_eol(mut line: &[u8]) -> &[u8] {
    if let Some(rest) = line.strip_suffix(b"\n") {
        line = rest;
    }
    if let Some(rest) = line.strip_suffix(b"\r") {
        line = rest;
    }
    line
}

#[inline]
fn split_tab(s: &[u8]) -> (&[u8], &[u8]) {
    match s.iter().position(|&b| b == b'\t') {
        Some(i) => (&s[..i], &s[i + 1..]),
        None => (s, &[]),
    }
}

#[inline(always)]
fn parse_eight_ascii_digits(chunk: [u8; 8]) -> Option<u64> {
    let packed = u64::from_le_bytes(chunk);
    let digits = packed.wrapping_sub(0x3030_3030_3030_3030);
    if (digits.wrapping_add(0x0606_0606_0606_0606) | digits) & 0xF0F0_F0F0_F0F0_F0F0 != 0 {
        return None;
    }
    let pairs = digits.wrapping_mul(10).wrapping_add(digits >> 8) & 0x00FF_00FF_00FF_00FF;
    let quads = pairs.wrapping_mul(100).wrapping_add(pairs >> 16) & 0x0000_FFFF_0000_FFFF;
    let first_four = quads & 0xFFFF;
    let last_four = (quads >> 32) & 0xFFFF;
    Some(first_four * 10_000 + last_four)
}

/// Parse an unsigned ASCII decimal integer using SWAR 8-byte chunks.
///
/// Optimized from `ideavolve` task `vcf_parse_u64_ascii` (4.66× overall / 5.84× genomic positions).
#[inline]
fn parse_u64_ascii(bytes: &[u8]) -> Result<u64> {
    if bytes.is_empty() {
        return Err("empty integer field in VCF".into());
    }
    let len = bytes.len();
    if len >= 16 {
        let first = parse_eight_ascii_digits(bytes[..8].try_into().unwrap())
            .ok_or("invalid integer position in VCF")?;
        let second = parse_eight_ascii_digits(bytes[8..16].try_into().unwrap())
            .ok_or("invalid integer position in VCF")?;
        let mut value = first * 100_000_000 + second;
        if len <= 18 {
            for &b in &bytes[16..] {
                let digit = b.wrapping_sub(b'0');
                if digit > 9 {
                    return Err("invalid integer position in VCF".into());
                }
                value = value * 10 + digit as u64;
            }
            return Ok(value);
        }
        for &b in &bytes[16..] {
            let digit = b.wrapping_sub(b'0');
            if digit > 9 {
                return Err("invalid integer position in VCF".into());
            }
            value = value
                .checked_mul(10)
                .and_then(|v| v.checked_add(digit as u64))
                .ok_or("VCF position overflow")?;
        }
        return Ok(value);
    }
    if len >= 8 {
        let mut value = parse_eight_ascii_digits(bytes[..8].try_into().unwrap())
            .ok_or("invalid integer position in VCF")?;
        for &b in &bytes[8..] {
            let digit = b.wrapping_sub(b'0');
            if digit > 9 {
                return Err("invalid integer position in VCF".into());
            }
            value = value * 10 + digit as u64;
        }
        return Ok(value);
    }
    let mut value = 0u64;
    for &b in bytes {
        let digit = b.wrapping_sub(b'0');
        if digit > 9 {
            return Err("invalid integer position in VCF".into());
        }
        value = value * 10 + digit as u64;
    }
    Ok(value)
}

const fn make_base_bits() -> [u8; 256] {
    let mut table = [0u8; 256];
    table[b'A' as usize] = 1;
    table[b'C' as usize] = 2;
    table[b'G' as usize] = 4;
    table[b'T' as usize] = 8;
    table
}

const BASE_BITS: [u8; 256] = make_base_bits();

#[inline(always)]
fn base_bit(b: u8) -> u8 {
    BASE_BITS[b as usize]
}

/// Validate SNP alleles (1–4 distinct uppercase A/C/G/T, empty ALT `.` allowed).
/// Returns `Ok(Some((n_alleles, ref_base, alt_base)))`, or `Ok(None)` if non-SNP
/// and `skip_non_snps` is set.
///
/// Optimized from `ideavolve` task `vcf_parse_snp_alleles` (1.92× portable speedup).
fn parse_snp_alleles(
    ref_col: &[u8],
    alt_col: &[u8],
    skip_non_snps: bool,
) -> Result<Option<(usize, u8, u8)>> {
    let parsed = (|| {
        if ref_col.len() != 1 {
            return None;
        }
        let ref_base = ref_col[0];
        let ref_bit = base_bit(ref_base);
        if ref_bit == 0 {
            return None;
        }
        match alt_col.len() {
            0 => Some((1, ref_base, 0)),
            1 => {
                let alt_base = alt_col[0];
                if alt_base == b'.' {
                    return Some((1, ref_base, 0));
                }
                let alt_bit = base_bit(alt_base);
                if alt_bit == 0 || alt_bit == ref_bit {
                    None
                } else {
                    Some((2, ref_base, alt_base))
                }
            }
            3 => {
                if alt_col[1] != b',' {
                    return None;
                }
                let first = alt_col[0];
                let second = alt_col[2];
                let first_bit = base_bit(first);
                let second_bit = base_bit(second);
                if first_bit == 0
                    || second_bit == 0
                    || first_bit == ref_bit
                    || second_bit == ref_bit
                    || first_bit == second_bit
                {
                    None
                } else {
                    Some((3, ref_base, first))
                }
            }
            5 => {
                if alt_col[1] != b',' || alt_col[3] != b',' {
                    return None;
                }
                let first = alt_col[0];
                let second = alt_col[2];
                let third = alt_col[4];
                let first_bit = base_bit(first);
                let second_bit = base_bit(second);
                let third_bit = base_bit(third);
                if first_bit == 0
                    || second_bit == 0
                    || third_bit == 0
                    || first_bit == ref_bit
                    || second_bit == ref_bit
                    || third_bit == ref_bit
                    || first_bit == second_bit
                    || first_bit == third_bit
                    || second_bit == third_bit
                {
                    None
                } else {
                    Some((4, ref_base, first))
                }
            }
            _ => None,
        }
    })();
    match parsed {
        Some(v) => Ok(Some(v)),
        None if skip_non_snps => Ok(None),
        None => Err("expected biallelic/multiallelic uppercase A/C/G/T SNP".into()),
    }
}

#[inline]
fn find_gt_field(format: &[u8]) -> Option<usize> {
    let mut field_start = 0;
    let mut field_idx = 0;
    for (i, &byte) in format.iter().enumerate() {
        if byte == b':' {
            if &format[field_start..i] == b"GT" {
                return Some(field_idx);
            }
            field_start = i + 1;
            field_idx += 1;
        }
    }
    if &format[field_start..] == b"GT" {
        Some(field_idx)
    } else {
        None
    }
}

/// Safe SWAR 8-byte `:` scanner (portable little-endian).
///
/// Optimized from `ideavolve` task `vcf_find_gt_field` (1.91× speedup).
#[inline]
fn next_colon(sample: &[u8], start: usize) -> Option<usize> {
    const ONES: u64 = 0x0101_0101_0101_0101;
    const HIGHS: u64 = 0x8080_8080_8080_8080;
    const COLONS: u64 = 0x3a3a_3a3a_3a3a_3a3a;

    let mut i = start;
    while sample.len() - i >= 8 {
        let word = u64::from_le_bytes(sample[i..i + 8].try_into().unwrap());
        let x = word ^ COLONS;
        let zero_bytes = x.wrapping_sub(ONES) & !x & HIGHS;
        if zero_bytes != 0 {
            return Some(i + (zero_bytes.trailing_zeros() as usize >> 3));
        }
        i += 8;
    }
    while i < sample.len() {
        if sample[i] == b':' {
            return Some(i);
        }
        i += 1;
    }
    None
}

#[inline]
fn extract_gt_subfield(sample: &[u8], gt_idx: usize) -> &[u8] {
    match gt_idx {
        0 => match next_colon(sample, 0) {
            Some(colon) => &sample[..colon],
            None => sample,
        },
        1 => {
            let Some(first) = next_colon(sample, 0).map(|c| c + 1) else {
                return b".";
            };
            match next_colon(sample, first) {
                Some(colon) => &sample[first..colon],
                None => &sample[first..],
            }
        }
        2 => {
            let Some(first) = next_colon(sample, 0).map(|c| c + 1) else {
                return b".";
            };
            let Some(second) = next_colon(sample, first).map(|c| c + 1) else {
                return b".";
            };
            match next_colon(sample, second) {
                Some(colon) => &sample[second..colon],
                None => &sample[second..],
            }
        }
        3 => {
            let Some(first) = next_colon(sample, 0).map(|c| c + 1) else {
                return b".";
            };
            let Some(second) = next_colon(sample, first).map(|c| c + 1) else {
                return b".";
            };
            let Some(third) = next_colon(sample, second).map(|c| c + 1) else {
                return b".";
            };
            match next_colon(sample, third) {
                Some(colon) => &sample[third..colon],
                None => &sample[third..],
            }
        }
        _ => {
            let mut start = 0;
            for _ in 0..gt_idx {
                match next_colon(sample, start) {
                    Some(colon) => start = colon + 1,
                    None => return b".",
                }
            }
            match next_colon(sample, start) {
                Some(colon) => &sample[start..colon],
                None => &sample[start..],
            }
        }
    }
}

/// Fast diploid dosage parser for a single VCF `GT` field (`0, 1, 2`, or `-1` missing).
///
/// Optimized from `ideavolve` task `vcf_parse_gt_dosage` (2.74× portable speedup).
#[inline]
fn parse_gt_dosage(gt: &[u8]) -> Result<i8> {
    match gt.len() {
        1 => {
            if gt[0] == b'.' {
                Ok(-1)
            } else {
                Err("expected diploid GT field in VCF".into())
            }
        }
        3 => {
            let a = gt[0];
            let sep = gt[1];
            let b = gt[2];
            if sep != b'/' && sep != b'|' {
                return Err("expected diploid GT field in VCF".into());
            }
            let da = a.wrapping_sub(b'0');
            let db = b.wrapping_sub(b'0');
            if (a != b'.' && da > 9) || (b != b'.' && db > 9) {
                Err("invalid diploid GT field in VCF".into())
            } else if a == b'.' || b == b'.' {
                Ok(-1)
            } else if da <= 1 && db <= 1 {
                Ok((da + db) as i8)
            } else {
                Ok(-1)
            }
        }
        _ => Err("expected diploid GT field in VCF".into()),
    }
}

// The NEON GT-only decoder (`neon_gt4`) and 64-byte tab bitmap cursor
// (`TabCursor`) below are adapted from `ideavolve` (`vcf_dosages-ideas-1.rs`).

/// Scalar GT-only run: consumes consecutive `x/y\t` samples whose GT is in the
/// lookup table. Writes at most `out.len()` samples. Returns (samples written,
/// bytes consumed). Never reads or writes out of bounds.
#[inline]
fn scalar_gt4(rest: &[u8], out: &mut [i8]) -> (usize, usize) {
    let mut s = 0usize;
    let mut p = 0usize;
    while s < out.len() && rest.len() - p >= 4 && rest[p + 3] == b'\t' {
        let d = match &rest[p..p + 3] {
            b"0/0" | b"0|0" => 0,
            b"0/1" | b"1/0" | b"0|1" | b"1|0" => 1,
            b"1/1" | b"1|1" => 2,
            b"./." | b".|." => -1,
            _ => break,
        };
        out[s] = d;
        s += 1;
        p += 4;
    }
    (s, p)
}

/// NEON run: decodes 16 samples per 64-byte block when every lane is exactly
/// `a s b\t` with a valid separator, a terminator tab, and each allele either a
/// digit or '.'. A block is committed only if all 16 lanes are valid; otherwise
/// the scalar run handles it from the same position.
/// Adapted from `ideavolve` (`vcf_dosages-ideas-1.rs`).
#[cfg(target_arch = "aarch64")]
#[inline]
fn neon_gt4(rest: &[u8], out: &mut [i8]) -> (usize, usize) {
    use std::arch::aarch64::*;

    let n = out.len();
    let mut s = 0usize;
    let mut p = 0usize;
    // SAFETY: Each `vld4q_u8` reads 64 bytes starting at `rest.as_ptr().add(p)`,
    // guarded by `rest.len() - p >= 64`. Each `vst1q_s8` writes 16 `i8` values
    // starting at `out.as_mut_ptr().add(s)`, guarded by `s + 16 <= n`.
    // NEON is baseline on `aarch64`.
    unsafe {
        let c0 = vdupq_n_u8(b'0');
        let cdot = vdupq_n_u8(b'.');
        let cslash = vdupq_n_u8(b'/');
        let cpipe = vdupq_n_u8(b'|');
        let ctab = vdupq_n_u8(b'\t');
        let c10 = vdupq_n_u8(10);
        let c1 = vdupq_n_u8(1);
        let cbad = vdupq_n_u8(0xFF);
        while s + 16 <= n && rest.len() - p >= 64 && rest[p + 3] == b'\t' {
            let v = vld4q_u8(rest.as_ptr().add(p));
            // v.0 = allele 1, v.1 = separator, v.2 = allele 2, v.3 = terminator.
            let a = vsubq_u8(v.0, c0);
            let c = vsubq_u8(v.2, c0);
            let tab_ok = vceqq_u8(v.3, ctab);
            let sep_ok = vorrq_u8(vceqq_u8(v.1, cslash), vceqq_u8(v.1, cpipe));
            // Each allele must be a digit or '.'. '.' minus '0' wraps to 0xFE.
            let a_ok = vorrq_u8(vcltq_u8(a, c10), vceqq_u8(v.0, cdot));
            let c_ok = vorrq_u8(vcltq_u8(c, c10), vceqq_u8(v.2, cdot));
            let valid = vandq_u8(vandq_u8(tab_ok, sep_ok), vandq_u8(a_ok, c_ok));
            if vminvq_u8(valid) != 0xFF {
                break;
            }
            // Lanes with '.' or a digit above 1 are -1.
            let good = vandq_u8(vcleq_u8(a, c1), vcleq_u8(c, c1));
            let res = vbslq_u8(good, vaddq_u8(a, c), cbad);
            vst1q_s8(out.as_mut_ptr().add(s), vreinterpretq_s8_u8(res));
            s += 16;
            p += 64;
        }
    }
    let (s2, p2) = scalar_gt4(&rest[p..], &mut out[s..]);
    (s + s2, p + p2)
}

/// Weights for building a 64-bit mask from 16-byte compare results.
#[cfg(target_arch = "aarch64")]
static TAB_BIT_WEIGHTS: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];

/// Bit `i` of the result is set when `b[i]` is a tab. `b` must be at least 64 bytes.
///
/// # Safety
/// Caller must verify `avx2` support and that `b.len() >= 64`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn tab_mask64_avx2(b: &[u8]) -> u64 {
    use std::arch::x86_64::*;
    let p = b[..64].as_ptr();
    // SAFETY: `b[..64]` asserts `b.len() >= 64`; caller verified `avx2`.
    unsafe {
        let tab = _mm256_set1_epi8(b'\t' as i8);
        let lo = _mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_loadu_si256(p.cast()), tab)) as u32
            as u64;
        let hi = _mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_loadu_si256(p.add(32).cast()), tab))
            as u32 as u64;
        lo | (hi << 32)
    }
}

/// Tab bitmap for bytes `base..base+64` of `s`, clipped to `s.len()`.
///
/// # Safety
/// Caller must verify `avx2` support.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn tab_mask_avx2(s: &[u8], base: usize) -> u64 {
    let n = s.len();
    if base >= n {
        return 0;
    }
    if n - base >= 64 {
        // SAFETY: `n - base >= 64` and caller verified `avx2`.
        return unsafe { tab_mask64_avx2(&s[base..base + 64]) };
    }
    let mut m = 0u64;
    for (i, &b) in s[base..n].iter().enumerate() {
        if b == b'\t' {
            m |= 1u64 << i;
        }
    }
    m
}

/// AVX2 fast path for runs of 4-byte `a/b\t` or `a|b\t` GT-only sample columns (8 samples / 32 bytes).
///
/// # Safety
/// Caller must verify `avx2` support.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn avx2_gt4(rest: &[u8], out: &mut [i8]) -> (usize, usize) {
    use std::arch::x86_64::*;
    let n = out.len();
    let mut s = 0usize;
    let mut p = 0usize;
    let c0 = _mm256_set1_epi8(b'0' as i8);
    let cdot = _mm256_set1_epi8(b'.' as i8);
    let cslash = _mm256_set1_epi8(b'/' as i8);
    let cpipe = _mm256_set1_epi8(b'|' as i8);
    let ctab = _mm256_set1_epi8(b'\t' as i8);
    let c9 = _mm256_set1_epi8(9);
    let c1 = _mm256_set1_epi8(1);
    while s + 8 <= n && rest.len() - p >= 32 && rest[p + 3] == b'\t' {
        // SAFETY: `rest.len() - p >= 32`.
        let v = unsafe { _mm256_loadu_si256(rest.as_ptr().add(p).cast::<__m256i>()) };
        let tab_m = _mm256_movemask_epi8(_mm256_cmpeq_epi8(v, ctab)) as u32;
        if (tab_m & 0x8888_8888) != 0x8888_8888 {
            break;
        }
        let sep_m = _mm256_movemask_epi8(_mm256_or_si256(
            _mm256_cmpeq_epi8(v, cslash),
            _mm256_cmpeq_epi8(v, cpipe),
        )) as u32;
        if (sep_m & 0x2222_2222) != 0x2222_2222 {
            break;
        }
        let d = _mm256_sub_epi8(v, c0);
        // Unsigned `d <= 9` iff `max_epu8(d, 9) == 9`.
        let is_dig = _mm256_cmpeq_epi8(_mm256_max_epu8(d, c9), c9);
        let is_ok = _mm256_or_si256(is_dig, _mm256_cmpeq_epi8(v, cdot));
        let ok_m = _mm256_movemask_epi8(is_ok) as u32;
        if (ok_m & 0x5555_5555) != 0x5555_5555 {
            break;
        }
        // Unsigned `d <= 1` iff `max_epu8(d, 1) == 1`.
        let bin_m = _mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_max_epu8(d, c1), c1)) as u32;
        let one_m = _mm256_movemask_epi8(_mm256_cmpeq_epi8(d, c1)) as u32;
        for k in 0..8 {
            let sh = k * 4;
            let a_bin = (bin_m >> sh) & 1;
            let c_bin = (bin_m >> (sh + 2)) & 1;
            out[s + k] = if (a_bin & c_bin) != 0 {
                (((one_m >> sh) & 1) + ((one_m >> (sh + 2)) & 1)) as i8
            } else {
                -1
            };
        }
        s += 8;
        p += 32;
    }
    let (s2, p2) = scalar_gt4(&rest[p..], &mut out[s..]);
    (s + s2, p + p2)
}

/// `all_identity && gt_idx == 0` dosage parser using AVX2 `tab_mask64_avx2` and `avx2_gt4`.
///
/// # Safety
/// Caller must verify `avx2` support.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn parse_dosages_indexed_avx2(columns: &[u8], out: &mut [i8]) -> Result<()> {
    let n = columns.len();
    let n_all = out.len();
    let mut base = 0usize;
    // SAFETY: caller verified `avx2`.
    let mut mask = unsafe { tab_mask_avx2(columns, 0) };
    let mut pos = 0usize;
    let mut k = 0usize;
    while k < n_all {
        if pos >= n {
            return Err("VCF record has fewer sample columns than header".into());
        }
        if n - pos >= 4 && columns[pos + 3] == b'\t' {
            // SAFETY: caller verified `avx2`.
            let (c, used) = unsafe { avx2_gt4(&columns[pos..], &mut out[k..]) };
            k += c;
            pos += used;
            if k == n_all {
                break;
            }
            if pos >= n {
                return Err("VCF record has fewer sample columns than header".into());
            }
            if pos >= base + 64 {
                base = pos;
                // SAFETY: caller verified `avx2`.
                mask = unsafe { tab_mask_avx2(columns, pos) };
            } else if pos > base {
                mask &= !0u64 << (pos - base);
            }
        }
        let t = loop {
            if mask != 0 {
                let t = base + mask.trailing_zeros() as usize;
                mask &= mask - 1;
                break t;
            }
            let nb = base + 64;
            if nb >= n {
                break n;
            }
            base = nb;
            // SAFETY: caller verified `avx2`.
            mask = unsafe { tab_mask_avx2(columns, nb) };
        };
        let len = t - pos;
        let fast = if len >= 4
            && (columns[pos + 1] == b'/' || columns[pos + 1] == b'|')
            && columns[pos + 3] == b':'
        {
            let b0 = columns[pos];
            let b2 = columns[pos + 2];
            let a = b0.wrapping_sub(b'0');
            let c = b2.wrapping_sub(b'0');
            let a_dot = b0 == b'.';
            let c_dot = b2 == b'.';
            if !(a <= 9 || a_dot) || !(c <= 9 || c_dot) {
                -2
            } else if a_dot || c_dot {
                -1
            } else if a <= 1 && c <= 1 {
                (a + c) as i8
            } else {
                -1
            }
        } else {
            -2
        };
        let d = if fast != -2 {
            fast
        } else {
            let g = columns[pos..t]
                .iter()
                .position(|&b| b == b':')
                .unwrap_or(len);
            parse_gt_dosage(&columns[pos..pos + g])?
        };
        out[k] = d;
        k += 1;
        pos = t + 1;
    }
    Ok(())
}

/// Bit `i` of the result is set when `b[i]` is a tab. `b` must be exactly 64 bytes.
#[cfg(target_arch = "aarch64")]
#[inline]
fn tab_mask64(b: &[u8]) -> u64 {
    use std::arch::aarch64::*;

    let p = b[..64].as_ptr();
    // SAFETY: `b[..64]` panics if `b.len() < 64`, guaranteeing 64 readable bytes
    // from `p`. `TAB_BIT_WEIGHTS` is a 16-byte static array. NEON is baseline on
    // `aarch64`.
    unsafe {
        let tab = vdupq_n_u8(b'\t');
        let w = vld1q_u8(TAB_BIT_WEIGHTS.as_ptr());
        let m0 = vandq_u8(vceqq_u8(vld1q_u8(p), tab), w);
        let m1 = vandq_u8(vceqq_u8(vld1q_u8(p.add(16)), tab), w);
        let m2 = vandq_u8(vceqq_u8(vld1q_u8(p.add(32)), tab), w);
        let m3 = vandq_u8(vceqq_u8(vld1q_u8(p.add(48)), tab), w);
        let a = vpaddq_u8(m0, m1);
        let c = vpaddq_u8(m2, m3);
        let d = vpaddq_u8(a, c);
        let e = vpaddq_u8(d, d);
        vgetq_lane_u64::<0>(vreinterpretq_u64_u8(e))
    }
}

/// Tab bitmap for bytes `base..base+64` of `s`, clipped to `s.len()`.
#[cfg(target_arch = "aarch64")]
#[inline]
fn tab_mask(s: &[u8], base: usize) -> u64 {
    let n = s.len();
    if base >= n {
        return 0;
    }
    if n - base >= 64 {
        return tab_mask64(&s[base..base + 64]);
    }
    let mut m = 0u64;
    for (i, &b) in s[base..n].iter().enumerate() {
        if b == b'\t' {
            m |= 1u64 << i;
        }
    }
    m
}

/// Streaming cursor over tab positions. Adapted from `ideavolve`
/// (`vcf_dosages-ideas-1.rs`). `mask` holds not-yet-consumed tabs in
/// `base..base+64`.
#[cfg(target_arch = "aarch64")]
struct TabCursor<'a> {
    s: &'a [u8],
    base: usize,
    mask: u64,
}

#[cfg(target_arch = "aarch64")]
impl<'a> TabCursor<'a> {
    #[inline]
    fn new(s: &'a [u8]) -> Self {
        TabCursor {
            s,
            base: 0,
            mask: tab_mask(s, 0),
        }
    }

    /// Discards every unconsumed tab before `pos`. `pos` never decreases.
    #[inline]
    fn seek(&mut self, pos: usize) {
        if pos >= self.base + 64 {
            self.base = pos;
            self.mask = tab_mask(self.s, pos);
        } else if pos > self.base {
            self.mask &= !0u64 << (pos - self.base);
        }
    }

    /// Consumes and returns the next unconsumed tab, or `s.len()` if none remain.
    #[inline]
    fn next_tab(&mut self) -> usize {
        let n = self.s.len();
        loop {
            if self.mask != 0 {
                let t = self.base + self.mask.trailing_zeros() as usize;
                self.mask &= self.mask - 1;
                return t;
            }
            let nb = self.base + 64;
            if nb >= n {
                return n;
            }
            self.base = nb;
            self.mask = tab_mask(self.s, nb);
        }
    }
}

/// Dosage for the 3-byte allele pair `b0 sep b2`, where the separator has
/// already been checked. Returns -2 when either byte is neither a digit nor '.'.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn gt3_dosage(b0: u8, b2: u8) -> i8 {
    let a = b0.wrapping_sub(b'0');
    let c = b2.wrapping_sub(b'0');
    let a_dot = b0 == b'.';
    let c_dot = b2 == b'.';
    if !(a <= 9 || a_dot) || !(c <= 9 || c_dot) {
        return -2;
    }
    if a_dot || c_dot {
        -1
    } else if a <= 1 && c <= 1 {
        (a + c) as i8
    } else {
        -1
    }
}

/// `all_identity && gt_idx == 0` dosage parser using `TabCursor` and `neon_gt4`.
/// Adapted from `ideavolve` (`vcf_dosages-ideas-1.rs`).
#[cfg(target_arch = "aarch64")]
fn parse_dosages_indexed(columns: &[u8], out: &mut [i8]) -> Result<()> {
    let n = columns.len();
    let n_all = out.len();
    let mut tabs = TabCursor::new(columns);
    let mut pos = 0usize;
    let mut k = 0usize;
    while k < n_all {
        if pos >= n {
            return Err("VCF record has fewer sample columns than header".into());
        }
        if n - pos >= 4 && columns[pos + 3] == b'\t' {
            let (c, used) = neon_gt4(&columns[pos..], &mut out[k..]);
            k += c;
            pos += used;
            if k == n_all {
                break;
            }
            if pos >= n {
                return Err("VCF record has fewer sample columns than header".into());
            }
            tabs.seek(pos);
        }
        let t = tabs.next_tab();
        let len = t - pos;
        let fast = if len >= 4
            && (columns[pos + 1] == b'/' || columns[pos + 1] == b'|')
            && columns[pos + 3] == b':'
        {
            gt3_dosage(columns[pos], columns[pos + 2])
        } else {
            -2
        };
        let d = if fast != -2 {
            fast
        } else {
            let g = columns[pos..t]
                .iter()
                .position(|&b| b == b':')
                .unwrap_or(len);
            parse_gt_dosage(&columns[pos..pos + g])?
        };
        out[k] = d;
        k += 1;
        if k == n_all {
            break;
        }
        pos = if t < n { t + 1 } else { n };
    }
    Ok(())
}

/// Parse a VCF `GT` field of any ploidy into `out` (returns ploidy; `-1` = missing).
///
/// Optimized from `ideavolve` task `vcf_parse_gt_alleles` (1.44× overall, 1.82× multiallelic).
#[inline]
fn parse_gt_alleles(gt: &[u8], n_alleles: usize, out: &mut Vec<i8>) -> Result<usize> {
    out.clear();
    match gt.len() {
        1 => match gt[0] {
            b'0' => {
                out.push(0);
                return Ok(1);
            }
            b'1' if n_alleles >= 2 => {
                out.push(1);
                return Ok(1);
            }
            b'.' => {
                out.push(-1);
                return Ok(1);
            }
            b'2'..=b'9' => {
                let allele = (gt[0] - b'0') as usize;
                if allele >= n_alleles {
                    return Err("VCF allele index out of range".into());
                }
                out.push(allele as i8);
                return Ok(1);
            }
            _ => {}
        },
        3 if gt[1] == b'/' || gt[1] == b'|' => {
            let a = gt[0];
            let b = gt[2];
            if a == b'0' && b == b'0' {
                out.extend_from_slice(&[0, 0]);
                return Ok(2);
            }
            if a == b'.' && b == b'.' {
                out.extend_from_slice(&[-1, -1]);
                return Ok(2);
            }
            let first = if a == b'.' {
                -1
            } else if a.is_ascii_digit() {
                let index = (a - b'0') as usize;
                if index >= n_alleles {
                    return Err("VCF allele index out of range".into());
                }
                index as i8
            } else {
                return Err("invalid integer position in VCF".into());
            };
            let second = if b == b'.' {
                -1
            } else if b.is_ascii_digit() {
                let index = (b - b'0') as usize;
                if index >= n_alleles {
                    return Err("VCF allele index out of range".into());
                }
                index as i8
            } else {
                return Err("invalid integer position in VCF".into());
            };
            out.push(first);
            out.push(second);
            return Ok(2);
        }
        _ => {}
    }

    if gt.is_empty() {
        return Err("empty integer field in VCF".into());
    }
    let mut pos = 0usize;
    let mut ploidy = 0usize;
    let allele_limit = n_alleles as u64;
    loop {
        if pos == gt.len() {
            return Err("empty integer field in VCF".into());
        }
        if gt[pos] == b'.' {
            pos += 1;
            if pos < gt.len() && gt[pos] != b'/' && gt[pos] != b'|' {
                return Err("invalid integer position in VCF".into());
            }
            out.push(-1);
        } else {
            let start = pos;
            let mut value = 0u64;
            while pos < gt.len() {
                let byte = gt[pos];
                if byte == b'/' || byte == b'|' {
                    break;
                }
                if !byte.is_ascii_digit() {
                    return Err("invalid integer position in VCF".into());
                }
                let digit = (byte - b'0') as u64;
                if value > u64::MAX / 10 || (value == u64::MAX / 10 && digit > u64::MAX % 10) {
                    return Err("VCF position overflow".into());
                }
                value = value * 10 + digit;
                pos += 1;
            }
            if pos == start {
                return Err("empty integer field in VCF".into());
            }
            if value >= allele_limit {
                return Err("VCF allele index out of range".into());
            }
            out.push(value as i8);
        }
        ploidy += 1;
        if pos == gt.len() {
            return Ok(ploidy);
        }
        pos += 1;
    }
}

impl VcfDataset {
    /// Open a plain `.vcf` or gzipped/BGZF `.vcf.gz` file and parse its header.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        let is_gzip = detect_gzip(&path)?;
        let mut reader = open_reader(&path, is_gzip, 0)?;
        let mut line = Vec::with_capacity(4096);
        let mut offset = 0u64;
        let mut samples = Vec::new();
        let mut found_header = false;

        loop {
            line.clear();
            let n = reader.read_until(b'\n', &mut line)?;
            if n == 0 {
                break;
            }
            offset += n as u64;
            let row = strip_eol(&line);
            if row.starts_with(b"##") {
                continue;
            }
            if row.starts_with(b"#CHROM\t") || row == b"#CHROM" {
                let fields: Vec<&[u8]> = row.split(|&b| b == b'\t').collect();
                if fields.len() < 8 {
                    return Err("invalid VCF header: expected at least 8 columns".into());
                }
                if fields.len() > 9 {
                    for s in &fields[9..] {
                        samples.push(
                            std::str::from_utf8(s)
                                .map_err(|_| "non-UTF-8 sample ID in VCF header")?
                                .to_owned(),
                        );
                    }
                }
                found_header = true;
                break;
            }
            return Err("unexpected line before VCF #CHROM header".into());
        }

        if !found_header {
            return Err("missing #CHROM header line in VCF".into());
        }

        #[cfg(feature = "gzip")]
        let index_path = if is_gzip {
            let mut tbi = path.as_os_str().to_os_string();
            tbi.push(".tbi");
            let mut csi = path.as_os_str().to_os_string();
            csi.push(".csi");
            let tbi_p = PathBuf::from(tbi);
            let csi_p = PathBuf::from(csi);
            if tbi_p.try_exists().unwrap_or(false) {
                Some(tbi_p)
            } else if csi_p.try_exists().unwrap_or(false) {
                Some(csi_p)
            } else {
                None
            }
        } else {
            None
        };

        Ok(Self {
            path,
            samples,
            data_offset: if is_gzip { 0 } else { offset },
            is_gzip,
            #[cfg(feature = "gzip")]
            index_path,
        })
    }

    pub fn samples(&self) -> &[String] {
        &self.samples
    }

    pub fn is_gzip(&self) -> bool {
        self.is_gzip
    }

    pub fn has_index(&self) -> bool {
        #[cfg(feature = "gzip")]
        {
            self.index_path.is_some()
        }
        #[cfg(not(feature = "gzip"))]
        {
            false
        }
    }

    fn visit_records(
        &self,
        contig: &str,
        region: Region,
        filter: Filter,
        options: VcfOptions<'_>,
        mut on_site: impl FnMut(u64, usize, u8, u8, usize, &[u8]) -> Result<()>,
    ) -> Result<(usize, usize)> {
        options.callable.validate()?;
        if region.start == 0 || region.end < region.start {
            return Err("invalid region".into());
        }
        let mut reader = open_reader(&self.path, self.is_gzip, self.data_offset)?;
        #[allow(unused_mut)]
        let mut indexed = false;
        #[cfg(feature = "gzip")]
        if let Some(ref idx_path) = self.index_path
            && let Ok(idx) = index::RegionIndex::open(idx_path)
            && let Some(ranges) = idx.query_name(contig, region.start, region.end)
        {
            if ranges.is_empty() {
                return Ok((0, 0));
            }
            reader = Box::new(index::open_bgzf_at(&self.path, ranges[0].0)?);
            indexed = true;
        }
        let contig_bytes = contig.as_bytes();
        let mut line = Vec::with_capacity(8192);
        let mut prev_pos = 0u64;
        let mut prev_kept = 0u64;
        let mut excluded = 0usize;
        let mut masked = 0usize;

        loop {
            line.clear();
            let n = reader.read_until(b'\n', &mut line)?;
            if n == 0 {
                break;
            }
            let row = strip_eol(&line);
            if row.is_empty() || row[0] == b'#' {
                continue;
            }
            let (chrom, rest) = split_tab(row);
            if chrom != contig_bytes {
                if indexed && prev_pos > 0 {
                    break;
                }
                continue;
            }
            let (pos_col, rest) = split_tab(rest);
            let pos = parse_u64_ascii(pos_col)?;
            if pos < prev_pos {
                return Err(format!("unsorted positions on contig {contig}").into());
            }
            prev_pos = pos;
            if indexed && pos > region.end {
                break;
            }
            if pos < region.start || pos > region.end {
                continue;
            }
            let (_id, rest) = split_tab(rest);
            let (ref_col, rest) = split_tab(rest);
            let (alt_col, rest) = split_tab(rest);
            let (_qual, rest) = split_tab(rest);
            let (filter_col, rest) = split_tab(rest);
            if matches!(filter, Filter::Pass) && filter_col != b"PASS" {
                excluded += 1;
                continue;
            }
            if !options.callable.contains(pos) {
                masked += 1;
                continue;
            }
            let Some((n_alleles, ref_b, alt_b)) =
                parse_snp_alleles(ref_col, alt_col, options.skip_non_snps)?
            else {
                excluded += 1;
                continue;
            };
            if pos <= prev_kept {
                return Err("duplicate retained positions".into());
            }
            prev_kept = pos;
            let (_info, rest) = split_tab(rest);
            let (format_col, sample_cols) = split_tab(rest);
            let gt_idx =
                find_gt_field(format_col).ok_or("VCF record is missing GT in FORMAT column")?;
            on_site(pos, n_alleles, ref_b, alt_b, gt_idx, sample_cols)?;
        }

        Ok((excluded, masked))
    }

    /// Load diploid biallelic dosages (`0, 1, 2`, `-1` missing) from a VCF/VCF.GZ region.
    pub fn load_dosages(
        &self,
        q: &RegionQuery<'_>,
        options: VcfOptions<'_>,
    ) -> Result<DosageBlock> {
        let selected = resolve_sample_indices(&self.samples, q.samples)?;
        let n_sel = selected.len();
        let sample_ids: Vec<String> = selected.iter().map(|&i| self.samples[i].clone()).collect();
        let mut positions = Vec::new();
        let mut dosages = Vec::new();
        let n_all = self.samples.len();
        let mut map = vec![usize::MAX; n_all];
        for (out_s, &src_s) in selected.iter().enumerate() {
            map[src_s] = out_s;
        }

        let all_identity = q.samples.is_none();
        self.visit_records(
            q.contig,
            q.region,
            q.filter,
            options,
            |pos, _n_alleles, _rb, _ab, gt_idx, sample_cols| {
                let base = dosages.len();
                dosages.resize(base + n_sel, -1);
                let mut rest = sample_cols;
                let mut s_idx = 0usize;
                // Fast NEON/AVX2 tab-bitmap path for the dominant `GT`-only diploid VCF layout.
                if all_identity && gt_idx == 0 {
                    #[cfg(target_arch = "aarch64")]
                    {
                        parse_dosages_indexed(sample_cols, &mut dosages[base..base + n_sel])?;
                        positions.push(pos);
                        return Ok(());
                    }
                    #[cfg(target_arch = "x86_64")]
                    {
                        if std::arch::is_x86_feature_detected!("avx2") {
                            // SAFETY: runtime-verified `avx2` support above.
                            unsafe {
                                parse_dosages_indexed_avx2(
                                    sample_cols,
                                    &mut dosages[base..base + n_sel],
                                )?;
                            }
                            positions.push(pos);
                            return Ok(());
                        }
                        let (k, used) = scalar_gt4(sample_cols, &mut dosages[base..base + n_sel]);
                        s_idx = k;
                        rest = &sample_cols[used..];
                    }
                    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
                    {
                        let (k, used) = scalar_gt4(sample_cols, &mut dosages[base..base + n_sel]);
                        s_idx = k;
                        rest = &sample_cols[used..];
                    }
                }
                while s_idx < n_all {
                    let (field, next) = split_tab(rest);
                    if field.is_empty() && next.is_empty() {
                        return Err("VCF record has fewer sample columns than header".into());
                    }
                    let out_s = map[s_idx];
                    if out_s != usize::MAX {
                        let gt = extract_gt_subfield(field, gt_idx);
                        dosages[base + out_s] = parse_gt_dosage(gt)?;
                    }
                    rest = next;
                    s_idx += 1;
                }
                positions.push(pos);
                Ok(())
            },
        )?;

        let n_variants = positions.len();
        Ok(DosageBlock {
            sample_ids,
            positions,
            n_variants,
            n_samples: n_sel,
            dosages,
        })
    }

    /// Single-pass sample and variant QC scan over a VCF/VCF.GZ region.
    pub fn qc_scan(&self, q: &RegionQuery<'_>, options: VcfOptions<'_>) -> Result<QcSummary> {
        let selected = resolve_sample_indices(&self.samples, q.samples)?;
        let sample_ids: Vec<String> = selected.iter().map(|&i| self.samples[i].clone()).collect();
        let n_all = self.samples.len();
        let mut map = vec![usize::MAX; n_all];
        for (out_s, &src_s) in selected.iter().enumerate() {
            map[src_s] = out_s;
        }
        let mut acc = QcAccumulator::new(sample_ids);
        let mut call_buf = Vec::with_capacity(4);
        let mut n_records = 0usize;

        let (excluded, masked) = self.visit_records(
            q.contig,
            q.region,
            q.filter,
            options,
            |pos, n_alleles, rb, ab, gt_idx, sample_cols| {
                let mut ac = [0u64; 4];
                let mut site_called = 0u64;
                let mut site_het = 0u64;
                let mut site_hr = 0u64;
                let mut site_ha = 0u64;
                let mut site_diploid = true;
                let mut rest = sample_cols;
                let mut s_idx = 0usize;
                while s_idx < n_all {
                    let (field, next) = split_tab(rest);
                    if field.is_empty() && next.is_empty() {
                        return Err("VCF record has fewer sample columns than header".into());
                    }
                    let out_s = map[s_idx];
                    if out_s != usize::MAX {
                        let gt = extract_gt_subfield(field, gt_idx);
                        parse_gt_alleles(gt, n_alleles, &mut call_buf)?;
                        let mut first = None;
                        let mut het = false;
                        let mut missing = false;
                        let mut eff_ploidy = 0usize;
                        for &a in &call_buf {
                            if a == -2 {
                                continue;
                            }
                            eff_ploidy += 1;
                            if a < 0 {
                                missing = true;
                            } else {
                                ac[a as usize] += 1;
                                match first {
                                    None => first = Some(a),
                                    Some(f) if f != a => het = true,
                                    Some(_) => {}
                                }
                            }
                        }
                        if missing || first.is_none() {
                            acc.samples.n_missing[out_s] += 1;
                        } else {
                            if eff_ploidy != 2 {
                                site_diploid = false;
                            }
                            acc.samples.n_called[out_s] += 1;
                            site_called += 1;
                            if het {
                                acc.samples.n_het[out_s] += 1;
                                site_het += 1;
                            } else if first == Some(0) {
                                acc.samples.n_hom_ref[out_s] += 1;
                                site_hr += 1;
                            } else {
                                acc.samples.n_hom_alt[out_s] += 1;
                                site_ha += 1;
                            }
                        }
                    }
                    rest = next;
                    s_idx += 1;
                }
                acc.push_site(
                    pos,
                    n_alleles,
                    rb,
                    ab,
                    ac,
                    site_called,
                    site_het,
                    site_hr,
                    site_ha,
                    site_diploid,
                );
                n_records += 1;
                Ok(())
            },
        )?;

        acc.finish(
            q.region.start,
            q.region.end,
            options.callable,
            excluded,
            masked,
            n_records,
        )
    }

    /// Stream per-site allele counts for `K >= 2` disjoint populations in one pass.
    pub fn multi_pop_counts(
        &self,
        contig: &str,
        region: Region,
        populations: &[&[&str]],
        filter: Filter,
        options: VcfOptions<'_>,
        mut emit: impl FnMut(u64, &[Counts]),
    ) -> Result<usize> {
        let pop_map = resolve_population_map(&self.samples, populations)?;
        let n_all = self.samples.len();
        let n_pops = populations.len();
        let mut counts = vec![Counts::default(); n_pops];
        let mut call_buf = Vec::with_capacity(4);
        let mut emitted = 0usize;

        self.visit_records(
            contig,
            region,
            filter,
            options,
            |pos, n_alleles, _rb, _ab, gt_idx, sample_cols| {
                counts.fill(Counts::default());
                let mut rest = sample_cols;
                let mut s_idx = 0usize;
                while s_idx < n_all {
                    let (field, next) = split_tab(rest);
                    if field.is_empty() && next.is_empty() {
                        return Err("VCF record has fewer sample columns than header".into());
                    }
                    let p_idx = pop_map[s_idx];
                    if p_idx != usize::MAX {
                        let gt = extract_gt_subfield(field, gt_idx);
                        let ploidy = parse_gt_alleles(gt, n_alleles, &mut call_buf)?;
                        counts[p_idx].add_scalar(&call_buf, ploidy, n_alleles)?;
                    }
                    rest = next;
                    s_idx += 1;
                }
                emit(pos, &counts);
                emitted += 1;
                Ok(())
            },
        )?;

        Ok(emitted)
    }

    /// Compute windowed π, Dxy, and Hudson's FST for two disjoint populations in one pass.
    pub fn scan_windows(
        &self,
        q: &Query<'_>,
        options: VcfOptions<'_>,
        emit: impl FnMut(Window),
    ) -> Result<usize> {
        let mut windows = Windows::with_mask(q.region, options.callable, emit)?;
        let pb = crate::progress::Task::spinner(format!("vcf scan ({})", q.contig), "variants");
        let mut push_err = None;
        let emitted = self.multi_pop_counts(
            q.contig,
            q.region,
            &[q.populations[0], q.populations[1]],
            q.filter,
            options,
            |pos, counts| {
                pb.inc(1);
                if push_err.is_none()
                    && let Err(e) = windows.push(pos, [counts[0], counts[1]])
                {
                    push_err = Some(e);
                }
            },
        )?;
        if let Some(e) = push_err {
            return Err(e);
        }
        windows.finish();
        Ok(emitted)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reference_parse_dosages(sample_cols: &[u8], n_all: usize, gt_idx: usize) -> Result<Vec<i8>> {
        let mut out = vec![-1; n_all];
        let mut rest = sample_cols;
        let mut s_idx = 0usize;
        while s_idx < n_all {
            let (field, next) = split_tab(rest);
            if field.is_empty() && next.is_empty() {
                return Err("VCF record has fewer sample columns than header".into());
            }
            let gt = extract_gt_subfield(field, gt_idx);
            out[s_idx] = parse_gt_dosage(gt)?;
            rest = next;
            s_idx += 1;
        }
        Ok(out)
    }

    #[test]
    fn fast_dosage_parser_matches_reference_on_valid_and_malformed_gts() -> Result<()> {
        // 20-sample GT-only phased/unphased record (> 16 samples to exercise NEON block + tail).
        let gt_only_20 = "0/0\t0|1\t1/0\t1|1\t./.\t.|.\t0/2\t0/.\t./1\t0/0\t\
                          1|0\t0|0\t1/1\t0/1\t1|1\t0/0\t0/1\t1/0\t2/2\t0|0";
        let expected_20 = reference_parse_dosages(gt_only_20.as_bytes(), 20, 0)?;
        let (k, used) = scalar_gt4(gt_only_20.as_bytes(), &mut [-1; 20]);
        assert!(k > 0 && used == k * 4);
        #[cfg(target_arch = "aarch64")]
        {
            let mut got = vec![-1; 20];
            parse_dosages_indexed(gt_only_20.as_bytes(), &mut got)?;
            assert_eq!(got, expected_20);

            // GT+DS records mixed with GT-only columns, including multiallelic and partial missing.
            let mixed = "0/0:1.0\t0|1:0.9\t1/1:2.0\t./.:.\t0/2:.\t0/.:.\t1|0\t0/0\t\
                         0|0:0\t1/0:1\t1|1:2\t0/1:1\t.|.:.\t2/1:.\t0/0:0\t0/1:1\t0/0:0";
            let exp_mixed = reference_parse_dosages(mixed.as_bytes(), 17, 0)?;
            let mut got_mixed = vec![-1; 17];
            parse_dosages_indexed(mixed.as_bytes(), &mut got_mixed)?;
            assert_eq!(got_mixed, exp_mixed);

            // Malformed GTs and truncated rows must fail identically to the reference parser.
            let pad_16 = "0/0\t".repeat(16);
            for (cols, n_all) in [
                ("0/a".to_string(), 1usize),
                ("0/01".to_string(), 1),
                ("0//1".to_string(), 1),
                ("x/y".to_string(), 1),
                ("0/0x:1.0".to_string(), 1),
                (format!("{pad_16}0/a\t0/0"), 18),
                (format!("{pad_16}0/01:0.5"), 17),
                (format!("{pad_16}0//1"), 17),
                (format!("{pad_16}x/y\t0/1"), 18),
                (format!("{pad_16}0/0"), 18), // truncated sample columns
                ("0/0\t0/1".to_string(), 3),
                ("0/0\t".to_string(), 2),
                ("".to_string(), 1),
                ("0/0\t\t".to_string(), 2),
            ] {
                let ref_err = reference_parse_dosages(cols.as_bytes(), n_all, 0).is_err();
                let mut got = vec![-1; n_all];
                let fast_err = parse_dosages_indexed(cols.as_bytes(), &mut got).is_err();
                assert!(
                    ref_err && fast_err,
                    "expected error for {cols:?} (n={n_all})"
                );
            }
        }
        assert_eq!(expected_20[0..8], [0, 1, 1, 2, -1, -1, -1, -1]);
        Ok(())
    }

    #[cfg(feature = "gzip")]
    #[test]
    fn reads_multi_member_bgzf_style_gzip_vcf() -> Result<()> {
        use flate2::{Compression, write::GzEncoder};
        use std::io::Write;
        use tempfile::tempdir;

        let dir = tempdir()?;
        let path = dir.path().join("multi.vcf.gz");
        let mut out = Vec::new();
        for chunk in [
            "##fileformat=VCFv4.2\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tS0\tS1\n",
            "1\t10\t.\tA\tG\t.\tPASS\t.\tGT\t0/0\t0/1\n",
            "1\t20\t.\tC\tT\t.\tPASS\t.\tGT\t1|1\t./.\n",
        ] {
            let mut enc = GzEncoder::new(Vec::new(), Compression::default());
            enc.write_all(chunk.as_bytes())?;
            out.extend_from_slice(&enc.finish()?);
        }
        std::fs::write(&path, out)?;

        let ds = VcfDataset::open(&path)?;
        assert!(ds.is_gzip());
        assert_eq!(ds.samples(), &["S0", "S1"]);
        let blk = ds.load_dosages(
            &RegionQuery {
                contig: "1",
                region: Region {
                    start: 1,
                    end: 30,
                    width: 30,
                },
                samples: None,
                filter: Filter::Pass,
            },
            VcfOptions::default(),
        )?;
        assert_eq!(blk.positions, vec![10, 20]);
        assert_eq!(blk.dosages, vec![0, 1, 2, -1]);
        Ok(())
    }

    #[test]
    fn adversarial_vcf_parsers_match_reference() {
        // 1. parse_u64_ascii: lengths 0..=21, leading zeros, u64::MAX, overflow, non-digits.
        let ref_u64 = |b: &[u8]| -> Option<u64> {
            if b.is_empty() {
                return None;
            }
            std::str::from_utf8(b)
                .ok()
                .filter(|s| s.bytes().all(|c| c.is_ascii_digit()))
                .and_then(|s| s.parse::<u64>().ok())
        };
        for s in [
            "",
            "0",
            "1",
            "1234567",
            "12345678",
            "123456789",
            "0000000123",
            "1234567890123456",
            "123456789012345678",
            "18446744073709551615",
            "18446744073709551616",
            "99999999999999999999",
            "1234567a",
            "12345678/",
            "-1",
            " 1234567",
            "123456789012345x",
        ] {
            let b = s.as_bytes();
            assert_eq!(parse_u64_ascii(b).ok(), ref_u64(b), "input={s:?}");
        }

        // 2. parse_gt_dosage: explicitly catch `./x`, `x/.`, `.|a`, non-digits, multiallelic.
        for (gt, exp) in [
            ("0/0", Some(0)),
            ("0|0", Some(0)),
            ("0/1", Some(1)),
            ("1/0", Some(1)),
            ("0|1", Some(1)),
            ("1|0", Some(1)),
            ("1/1", Some(2)),
            ("1|1", Some(2)),
            ("./.", Some(-1)),
            (".|.", Some(-1)),
            (".", Some(-1)),
            ("0/.", Some(-1)),
            ("./1", Some(-1)),
            ("0/2", Some(-1)),
            ("9|8", Some(-1)),
            ("./x", None),
            ("x/.", None),
            (".|a", None),
            ("a|.", None),
            ("0:1", None),
            ("0/0/0", None),
            ("", None),
            ("1", None),
            ("x", None),
        ] {
            assert_eq!(parse_gt_dosage(gt.as_bytes()).ok(), exp, "gt={gt:?}");
        }

        // 3. find_gt_field + extract_gt_subfield across every byte offset (SWAR ':' boundary).
        assert_eq!(find_gt_field(b"GT"), Some(0));
        assert_eq!(find_gt_field(b"DP:GT:GQ"), Some(1));
        assert_eq!(find_gt_field(b"AD:DP:GQ:PL:GT"), Some(4));
        assert_eq!(find_gt_field(b"DP:GTX:GQ"), None);
        assert_eq!(find_gt_field(b""), None);
        for pad in 0..=32 {
            let prefix = "x".repeat(pad);
            let sample = format!("{prefix}:0/1:20:30:40");
            assert_eq!(extract_gt_subfield(sample.as_bytes(), 0), prefix.as_bytes());
            assert_eq!(extract_gt_subfield(sample.as_bytes(), 1), b"0/1");
            assert_eq!(extract_gt_subfield(sample.as_bytes(), 2), b"20");
            assert_eq!(extract_gt_subfield(sample.as_bytes(), 3), b"30");
            assert_eq!(extract_gt_subfield(sample.as_bytes(), 4), b"40");
            assert_eq!(extract_gt_subfield(sample.as_bytes(), 5), b".");
        }

        // 4. parse_snp_alleles: biallelic, triallelic, quadallelic, dupes, indels, empty/'.'.
        assert_eq!(
            parse_snp_alleles(b"A", b".", false).unwrap(),
            Some((1, b'A', 0))
        );
        assert_eq!(
            parse_snp_alleles(b"A", b"", false).unwrap(),
            Some((1, b'A', 0))
        );
        assert_eq!(
            parse_snp_alleles(b"A", b"C", false).unwrap(),
            Some((2, b'A', b'C'))
        );
        assert_eq!(
            parse_snp_alleles(b"A", b"C,G", false).unwrap(),
            Some((3, b'A', b'C'))
        );
        assert_eq!(
            parse_snp_alleles(b"A", b"C,G,T", false).unwrap(),
            Some((4, b'A', b'C'))
        );
        for (r, a) in [
            (&b"A"[..], &b"A"[..]),
            (b"A", b"C,C"),
            (b"A", b"C,A"),
            (b"A", b"C,G,T,A"),
            (b"AT", b"A"),
            (b"a", b"c"),
            (b"N", b"A"),
            (b"A", b"C;G"),
        ] {
            assert!(parse_snp_alleles(r, a, false).is_err(), "({r:?}, {a:?})");
            assert_eq!(parse_snp_alleles(r, a, true).unwrap(), None);
        }

        // 5. parse_gt_alleles: fast paths + arbitrary ploidy + malformed inputs.
        let mut buf = Vec::new();
        assert_eq!(parse_gt_alleles(b"0", 0, &mut buf).unwrap(), 1);
        assert_eq!(buf, [0]);
        assert_eq!(parse_gt_alleles(b"0/0", 0, &mut buf).unwrap(), 2);
        assert_eq!(buf, [0, 0]);
        assert_eq!(parse_gt_alleles(b"10|11/.", 12, &mut buf).unwrap(), 3);
        assert_eq!(buf, [10, 11, -1]);
        for bad in [
            &b""[..],
            b"0/",
            b"/0",
            b"0//1",
            b".a",
            b"2/0",
            b"0/x",
            b"9999999999999999999999",
        ] {
            assert!(parse_gt_alleles(bad, 2, &mut buf).is_err(), "bad={bad:?}");
        }
    }
}
