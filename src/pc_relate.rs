//! PC-Relate: ancestry-adjusted kinship and IBD0/IBD2 estimators (Conomos et al. 2016, AJHG).
//!
//! Fits per-variant OLS on `[1, PC_1, ..., PC_K]` to estimate individual-specific allele
//! frequencies `mu_vs`, then computes pairwise ancestry-adjusted kinship `phi_ij` and
//! `k0` (zero alleles shared IBD) / `k2` (two alleles shared IBD) across jointly called
//! diploid biallelic dosages (`0, 1, 2`, negative = missing).
//!
//! Optimised execution:
//! - Precomputes `X^T X` once and subtracts only missing samples per variant.
//! - Stack-allocated Cholesky solver for `n_pcs + 1 <= 16`.
//! - Reduces all continuous terms (`phi_num`, `phi_den`, `k0_den`, `k2_num`, `k2_den`) to
//!   the evolved `4×4` dual-lane register-blocked `symmetric_gram` microkernel.
//! - Counts `IBS0` (`0/2` or `2/0`) and joint heterozygotes (`1/1`) with 64-variant `popcnt`
//!   bitboards (`0` branches, `0` float genotype reconstructions).
use crate::{Result, symmetric_gram};

/// Output of `pc_relate`: condensed upper-triangle (`i < j`) relatedness estimates.
#[derive(Debug, Clone, PartialEq)]
pub struct PcRelateResult {
    pub phi: Vec<f64>,
    pub k0: Vec<f64>,
    pub k2: Vec<f64>,
}

const MAX_STACK_M: usize = 16;
const FUSED_MAX_SAMPLES: usize = 512;
const V_TILE: usize = 128;
const V_TILE_WORDS: usize = V_TILE / 64;

#[inline]
fn build_row_off(n_samples: usize) -> Vec<usize> {
    let mut row_off = Vec::with_capacity(n_samples.saturating_sub(1));
    let mut acc = 0usize;
    for i in 0..n_samples.saturating_sub(1) {
        row_off.push(acc);
        acc += n_samples - 1 - i;
    }
    row_off
}

#[cfg(not(target_arch = "aarch64"))]
#[inline]
fn count_opp_scalar(h0i: &[u64], h2i: &[u64], h0j: &[u64], h2j: &[u64]) -> u64 {
    let mut n_opp = 0u64;
    for w in 0..h0i.len() {
        n_opp += ((h0i[w] & h2j[w]) | (h2i[w] & h0j[w])).count_ones() as u64;
    }
    n_opp
}

#[cfg(target_arch = "aarch64")]
#[inline]
fn count_opp_neon(h0i: &[u64], h2i: &[u64], h0j: &[u64], h2j: &[u64]) -> u64 {
    use core::arch::aarch64::*;
    // OpenEvolve (autonomous codex_app_server): vld1q_u8_x4 quad-accumulator into u16
    // (at most 1024 iterations * 16 = 16384 per lane, widened to u32 before combining pairs).
    let len = h0i.len();
    debug_assert!(h2i.len() >= len && h0j.len() >= len && h2j.len() >= len);
    let mut w = 0usize;
    let mut total = 0u64;

    // SAFETY: `aarch64` mandates NEON; all slices have length >= `len`. Bulk loads stay
    // within `bulk_end = len & !7` and tail loads within `len & !1`. Batching at most 8192
    // words (1024 iters * 16 max per lane = 16384 <= u16::MAX) prevents overflow.
    unsafe {
        let a = h0i.as_ptr();
        let b = h2i.as_ptr();
        let c = h0j.as_ptr();
        let d = h2j.as_ptr();

        let count = |a, b, c, d| vcntq_u8(vorrq_u8(vandq_u8(a, d), vandq_u8(b, c)));

        let bulk_end = len & !7;
        while w < bulk_end {
            let end = w + (bulk_end - w).min(8192);
            let mut s0 = vdupq_n_u16(0);
            let mut s1 = s0;
            let mut s2 = s0;
            let mut s3 = s0;

            while w < end {
                let a = vld1q_u8_x4(a.add(w).cast());
                let b = vld1q_u8_x4(b.add(w).cast());
                let c = vld1q_u8_x4(c.add(w).cast());
                let d = vld1q_u8_x4(d.add(w).cast());
                s0 = vpadalq_u8(s0, count(a.0, b.0, c.0, d.0));
                s1 = vpadalq_u8(s1, count(a.1, b.1, c.1, d.1));
                s2 = vpadalq_u8(s2, count(a.2, b.2, c.2, d.2));
                s3 = vpadalq_u8(s3, count(a.3, b.3, c.3, d.3));
                w += 8;
            }

            let lo = vpaddlq_u16(vaddq_u16(s0, s1));
            let hi = vpaddlq_u16(vaddq_u16(s2, s3));
            total += u64::from(vaddvq_u32(vaddq_u32(lo, hi)));
        }

        let end = len & !1;
        if w < end {
            let mut tail = vdupq_n_u8(0);
            while w < end {
                tail = vaddq_u8(
                    tail,
                    count(
                        vld1q_u8(a.add(w).cast()),
                        vld1q_u8(b.add(w).cast()),
                        vld1q_u8(c.add(w).cast()),
                        vld1q_u8(d.add(w).cast()),
                    ),
                );
                w += 2;
            }
            total += u64::from(vaddlvq_u8(tail));
        }
    }

    while w < len {
        total += u64::from(((h0i[w] & h2j[w]) | (h2i[w] & h0j[w])).count_ones());
        w += 1;
    }

    total
}

/// # Safety
/// Caller must verify `is_x86_feature_detected!("avx2")`, and `h2i`, `h0j`, `h2j` must
/// each have length at least `h0i.len()`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn count_opp_avx2(h0i: &[u64], h2i: &[u64], h0j: &[u64], h2j: &[u64]) -> u64 {
    use core::arch::x86_64::*;
    let len = h0i.len();
    let mut w = 0usize;
    let mut total = 0u64;
    // SAFETY: Caller verified AVX2; all slices have length `len`.
    unsafe {
        let low_mask = _mm256_set1_epi8(0x0f);
        let zero = _mm256_setzero_si256();
        let lut = _mm256_setr_epi8(
            0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4, 0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2,
            3, 3, 4,
        );
        let mut acc64 = _mm256_setzero_si256();
        while w + 4 <= len {
            let mut acc8 = _mm256_setzero_si256();
            // At most 30 iterations (< 31): 30 * 8 = 240 <= 255 (no u8 overflow before sad_epu8).
            let batch_end = (w + 120).min(len & !3);
            while w < batch_end {
                let a0 = _mm256_loadu_si256(h0i.as_ptr().add(w) as *const __m256i);
                let a2 = _mm256_loadu_si256(h2i.as_ptr().add(w) as *const __m256i);
                let b0 = _mm256_loadu_si256(h0j.as_ptr().add(w) as *const __m256i);
                let b2 = _mm256_loadu_si256(h2j.as_ptr().add(w) as *const __m256i);
                let x = _mm256_or_si256(_mm256_and_si256(a0, b2), _mm256_and_si256(a2, b0));
                let lo = _mm256_and_si256(x, low_mask);
                let hi = _mm256_and_si256(_mm256_srli_epi16(x, 4), low_mask);
                let cnt =
                    _mm256_add_epi8(_mm256_shuffle_epi8(lut, lo), _mm256_shuffle_epi8(lut, hi));
                acc8 = _mm256_add_epi8(acc8, cnt);
                w += 4;
            }
            acc64 = _mm256_add_epi64(acc64, _mm256_sad_epu8(acc8, zero));
        }
        let mut lanes = [0u64; 4];
        _mm256_storeu_si256(lanes.as_mut_ptr() as *mut __m256i, acc64);
        total += lanes[0] + lanes[1] + lanes[2] + lanes[3];
    }
    while w < len {
        total += ((h0i[w] & h2j[w]) | (h2i[w] & h0j[w])).count_ones() as u64;
        w += 1;
    }
    total
}

/// # Safety
/// Caller must verify `is_x86_feature_detected!("popcnt")`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "popcnt")]
unsafe fn count_opp_popcnt(h0i: &[u64], h2i: &[u64], h0j: &[u64], h2j: &[u64]) -> u64 {
    count_opp_scalar(h0i, h2i, h0j, h2j)
}

#[inline]
fn count_opp(
    h0i: &[u64],
    h2i: &[u64],
    h0j: &[u64],
    h2j: &[u64],
    _use_avx2: bool,
    _use_popcnt: bool,
) -> u64 {
    #[cfg(target_arch = "aarch64")]
    {
        count_opp_neon(h0i, h2i, h0j, h2j)
    }
    #[cfg(target_arch = "x86_64")]
    {
        if _use_avx2 {
            // SAFETY: runtime-checked AVX2 by caller.
            unsafe { count_opp_avx2(h0i, h2i, h0j, h2j) }
        } else if _use_popcnt {
            // SAFETY: runtime-checked POPCNT by caller.
            unsafe { count_opp_popcnt(h0i, h2i, h0j, h2j) }
        } else {
            count_opp_scalar(h0i, h2i, h0j, h2j)
        }
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        count_opp_scalar(h0i, h2i, h0j, h2j)
    }
}

/// Accumulate condensed upper triangle (`i < j`) of `A A^T` for an L2-resident tile
/// where each row of `a` has stride `stride` and valid prefix length `lv`.
fn accum_sym_upper_tile(
    a: &[f64],
    n_samples: usize,
    stride: usize,
    lv: usize,
    row_off: &[usize],
    out: &mut [f64],
    use_avx2: bool,
) {
    let mut i0 = 0usize;
    while i0 + 3 < n_samples {
        let a0 = &a[i0 * stride..i0 * stride + lv];
        let a1 = &a[(i0 + 1) * stride..(i0 + 1) * stride + lv];
        let a2 = &a[(i0 + 2) * stride..(i0 + 2) * stride + lv];
        let a3 = &a[(i0 + 3) * stride..(i0 + 3) * stride + lv];
        let mut j = i0;
        while j + 3 < n_samples {
            let c0 = &a[j * stride..j * stride + lv];
            let c1 = &a[(j + 1) * stride..(j + 1) * stride + lv];
            let c2 = &a[(j + 2) * stride..(j + 2) * stride + lv];
            let c3 = &a[(j + 3) * stride..(j + 3) * stride + lv];
            // SAFETY: `use_avx2` comes from runtime feature detection and all slices have len `lv`.
            let tile =
                unsafe { crate::gram_tile_4x4_dispatch(a0, a1, a2, a3, c0, c1, c2, c3, use_avx2) };
            for (r, trow) in tile.iter().enumerate() {
                let i = i0 + r;
                if i + 1 >= n_samples {
                    continue;
                }
                let base = row_off[i];
                for (c, &val) in trow.iter().enumerate() {
                    let jj = j + c;
                    if jj > i {
                        out[base + (jj - i - 1)] += val;
                    }
                }
            }
            j += 4;
        }
        while j < n_samples {
            let cj = &a[j * stride..j * stride + lv];
            for r in 0..4 {
                let i = i0 + r;
                if j > i {
                    let ai = &a[i * stride..i * stride + lv];
                    out[row_off[i] + (j - i - 1)] += crate::dot_f64(ai, cj);
                }
            }
            j += 1;
        }
        i0 += 4;
    }
    while i0 + 1 < n_samples {
        let ai = &a[i0 * stride..i0 * stride + lv];
        let base = row_off[i0];
        for j in (i0 + 1)..n_samples {
            let aj = &a[j * stride..j * stride + lv];
            out[base + (j - i0 - 1)] += crate::dot_f64(ai, aj);
        }
        i0 += 1;
    }
}

/// Accumulate condensed upper triangle (`i < j`) of `A B^T + B A^T` for an L2-resident tile
/// where each row of `a` and `b` has stride `stride` and valid prefix length `lv`.
#[allow(clippy::too_many_arguments)]
fn accum_sym_cross_upper_tile(
    a: &[f64],
    b: &[f64],
    n_samples: usize,
    stride: usize,
    lv: usize,
    row_off: &[usize],
    out: &mut [f64],
    use_avx2: bool,
) {
    let mut i0 = 0usize;
    while i0 + 3 < n_samples {
        let a0 = &a[i0 * stride..i0 * stride + lv];
        let a1 = &a[(i0 + 1) * stride..(i0 + 1) * stride + lv];
        let a2 = &a[(i0 + 2) * stride..(i0 + 2) * stride + lv];
        let a3 = &a[(i0 + 3) * stride..(i0 + 3) * stride + lv];
        let b0 = &b[i0 * stride..i0 * stride + lv];
        let b1 = &b[(i0 + 1) * stride..(i0 + 1) * stride + lv];
        let b2 = &b[(i0 + 2) * stride..(i0 + 2) * stride + lv];
        let b3 = &b[(i0 + 3) * stride..(i0 + 3) * stride + lv];
        let mut j = i0;
        while j + 3 < n_samples {
            let ca0 = &a[j * stride..j * stride + lv];
            let ca1 = &a[(j + 1) * stride..(j + 1) * stride + lv];
            let ca2 = &a[(j + 2) * stride..(j + 2) * stride + lv];
            let ca3 = &a[(j + 3) * stride..(j + 3) * stride + lv];
            let cb0 = &b[j * stride..j * stride + lv];
            let cb1 = &b[(j + 1) * stride..(j + 1) * stride + lv];
            let cb2 = &b[(j + 2) * stride..(j + 2) * stride + lv];
            let cb3 = &b[(j + 3) * stride..(j + 3) * stride + lv];
            // SAFETY: `use_avx2` comes from runtime feature detection and all slices have len `lv`.
            let ab = unsafe {
                crate::gram_tile_4x4_dispatch(a0, a1, a2, a3, cb0, cb1, cb2, cb3, use_avx2)
            };
            // SAFETY: `use_avx2` comes from runtime feature detection and all slices have len `lv`.
            let ba = unsafe {
                crate::gram_tile_4x4_dispatch(b0, b1, b2, b3, ca0, ca1, ca2, ca3, use_avx2)
            };
            for r in 0..4 {
                let i = i0 + r;
                if i + 1 >= n_samples {
                    continue;
                }
                let base = row_off[i];
                for c in 0..4 {
                    let jj = j + c;
                    if jj > i {
                        out[base + (jj - i - 1)] += ab[r][c] + ba[r][c];
                    }
                }
            }
            j += 4;
        }
        while j < n_samples {
            let caj = &a[j * stride..j * stride + lv];
            let cbj = &b[j * stride..j * stride + lv];
            for r in 0..4 {
                let i = i0 + r;
                if j > i {
                    let ai = &a[i * stride..i * stride + lv];
                    let bi = &b[i * stride..i * stride + lv];
                    out[row_off[i] + (j - i - 1)] +=
                        crate::dot_f64(ai, cbj) + crate::dot_f64(bi, caj);
                }
            }
            j += 1;
        }
        i0 += 4;
    }
    while i0 + 1 < n_samples {
        let ai = &a[i0 * stride..i0 * stride + lv];
        let bi = &b[i0 * stride..i0 * stride + lv];
        let base = row_off[i0];
        for j in (i0 + 1)..n_samples {
            let aj = &a[j * stride..j * stride + lv];
            let bj = &b[j * stride..j * stride + lv];
            out[base + (j - i0 - 1)] += crate::dot_f64(ai, bj) + crate::dot_f64(bi, aj);
        }
        i0 += 1;
    }
}

struct PairAcc {
    phi_num: Vec<f64>,
    sd_sum: Vec<f64>,
    k0_den: Vec<f64>,
    n_opp: Vec<u64>,
    any_valid: bool,
}

impl PairAcc {
    fn new(pairs: usize) -> Self {
        Self {
            phi_num: vec![0.0f64; pairs],
            sd_sum: vec![0.0f64; pairs],
            k0_den: vec![0.0f64; pairs],
            n_opp: vec![0u64; pairs],
            any_valid: false,
        }
    }
}

/// Solve symmetric positive-definite `A x = b` (`m x m`) via Cholesky decomposition.
/// Uses caller-supplied scratch slices `l` (`m * m`) and `y` (`m`) — zero allocations.
#[inline]
fn solve_spd_buf(
    a: &[f64],
    b: &[f64],
    m: usize,
    l: &mut [f64],
    y: &mut [f64],
    out: &mut [f64],
) -> bool {
    for i in 0..m {
        for j in 0..=i {
            let mut sum = a[i * m + j];
            for k in 0..j {
                sum -= l[i * m + k] * l[j * m + k];
            }
            if i == j {
                if !sum.is_finite() || sum <= 1e-12 {
                    return false;
                }
                l[i * m + j] = sum.sqrt();
            } else {
                l[i * m + j] = sum / l[j * m + j];
            }
        }
    }
    for i in 0..m {
        let mut sum = b[i];
        for k in 0..i {
            sum -= l[i * m + k] * y[k];
        }
        y[i] = sum / l[i * m + i];
    }
    for i in (0..m).rev() {
        let mut sum = y[i];
        for k in (i + 1)..m {
            sum -= l[k * m + i] * out[k];
        }
        out[i] = sum / l[i * m + i];
    }
    true
}

#[inline]
fn solve_spd_into(a: &[f64], b: &[f64], m: usize, out: &mut [f64]) -> bool {
    if m <= MAX_STACK_M {
        let mut l = [0.0f64; MAX_STACK_M * MAX_STACK_M];
        let mut y = [0.0f64; MAX_STACK_M];
        solve_spd_buf(a, b, m, &mut l[..m * m], &mut y[..m], out)
    } else {
        let mut l = vec![0.0f64; m * m];
        let mut y = vec![0.0f64; m];
        solve_spd_buf(a, b, m, &mut l, &mut y, out)
    }
}

/// General upper-triangle symmetric cross matrix `A B^T + B A^T` (condensed `i < j`)
/// using `BK = 256` L1/L2 cache blocking, `4×4` dual-lane microkernel (AVX2+FMA on x86-64),
/// and optional `rayon`.
fn sym_cross_upper(a: &[f64], b: &[f64], n_samples: usize, mv: usize, out: &mut [f64]) {
    const BK: usize = 256;
    const BJ: usize = 64;
    #[cfg(target_arch = "x86_64")]
    let use_avx2 = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
    #[cfg(not(target_arch = "x86_64"))]
    let use_avx2 = false;

    let mut row_off = Vec::with_capacity(n_samples);
    let mut acc = 0usize;
    for i in 0..n_samples.saturating_sub(1) {
        row_off.push(acc);
        acc += n_samples - 1 - i;
    }
    let compute_block = |i0: usize, block_len: usize, dst_all: &mut [f64]| {
        if block_len == 4 {
            let mut j_blk = i0;
            while j_blk < n_samples {
                let j_end = (j_blk + BJ).min(n_samples);
                let mut k0 = 0usize;
                while k0 < mv {
                    let k1 = (k0 + BK).min(mv);
                    let a0 = &a[i0 * mv + k0..i0 * mv + k1];
                    let a1 = &a[(i0 + 1) * mv + k0..(i0 + 1) * mv + k1];
                    let a2 = &a[(i0 + 2) * mv + k0..(i0 + 2) * mv + k1];
                    let a3 = &a[(i0 + 3) * mv + k0..(i0 + 3) * mv + k1];
                    let b0 = &b[i0 * mv + k0..i0 * mv + k1];
                    let b1 = &b[(i0 + 1) * mv + k0..(i0 + 1) * mv + k1];
                    let b2 = &b[(i0 + 2) * mv + k0..(i0 + 2) * mv + k1];
                    let b3 = &b[(i0 + 3) * mv + k0..(i0 + 3) * mv + k1];
                    let mut j = j_blk;
                    while j + 3 < j_end {
                        let ca0 = &a[j * mv + k0..j * mv + k1];
                        let ca1 = &a[(j + 1) * mv + k0..(j + 1) * mv + k1];
                        let ca2 = &a[(j + 2) * mv + k0..(j + 2) * mv + k1];
                        let ca3 = &a[(j + 3) * mv + k0..(j + 3) * mv + k1];
                        let cb0 = &b[j * mv + k0..j * mv + k1];
                        let cb1 = &b[(j + 1) * mv + k0..(j + 1) * mv + k1];
                        let cb2 = &b[(j + 2) * mv + k0..(j + 2) * mv + k1];
                        let cb3 = &b[(j + 3) * mv + k0..(j + 3) * mv + k1];
                        // SAFETY: `use_avx2` comes from `is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")`
                        // and all slices are length `k1 - k0`.
                        let ab = unsafe {
                            crate::gram_tile_4x4_dispatch(
                                a0, a1, a2, a3, cb0, cb1, cb2, cb3, use_avx2,
                            )
                        };
                        // SAFETY: `use_avx2` comes from runtime feature detection and all slices are length `k1 - k0`.
                        let ba = unsafe {
                            crate::gram_tile_4x4_dispatch(
                                b0, b1, b2, b3, ca0, ca1, ca2, ca3, use_avx2,
                            )
                        };
                        for r in 0..4 {
                            let i = i0 + r;
                            for c in 0..4 {
                                let jj = j + c;
                                if jj > i {
                                    let idx = (row_off[i] - row_off[i0]) + (jj - i - 1);
                                    dst_all[idx] += ab[r][c] + ba[r][c];
                                }
                            }
                        }
                        j += 4;
                    }
                    while j < j_end {
                        let caj = &a[j * mv + k0..j * mv + k1];
                        let cbj = &b[j * mv + k0..j * mv + k1];
                        for r in 0..4 {
                            let i = i0 + r;
                            if j > i {
                                let ai = &a[i * mv + k0..i * mv + k1];
                                let bi = &b[i * mv + k0..i * mv + k1];
                                let idx = (row_off[i] - row_off[i0]) + (j - i - 1);
                                dst_all[idx] += crate::dot_f64(ai, cbj) + crate::dot_f64(bi, caj);
                            }
                        }
                        j += 1;
                    }
                    k0 = k1;
                }
                j_blk = j_end;
            }
        } else {
            for r in 0..block_len {
                let i = i0 + r;
                let ai = &a[i * mv..(i + 1) * mv];
                let bi = &b[i * mv..(i + 1) * mv];
                for j in (i + 1)..n_samples {
                    let aj = &a[j * mv..(j + 1) * mv];
                    let bj = &b[j * mv..(j + 1) * mv];
                    let idx = (row_off[i] - row_off[i0]) + (j - i - 1);
                    dst_all[idx] = crate::dot_f64(ai, bj) + crate::dot_f64(bi, aj);
                }
            }
        }
    };
    #[cfg(feature = "parallel")]
    if n_samples >= 32 {
        use rayon::prelude::*;
        let n_blk = n_samples.saturating_sub(1).div_ceil(4);
        let slices: Vec<(usize, usize, Vec<f64>)> = (0..n_blk)
            .into_par_iter()
            .map(|blk| {
                let i0 = blk * 4;
                let len = n_samples.saturating_sub(1 + i0).min(4);
                let last_r = i0 + len - 1;
                let total = (row_off[last_r] - row_off[i0]) + (n_samples - 1 - last_r);
                let mut buf = vec![0.0f64; total];
                compute_block(i0, len, &mut buf);
                (row_off[i0], total, buf)
            })
            .collect();
        for (start, len, buf) in slices {
            out[start..start + len].copy_from_slice(&buf);
        }
        return;
    }
    let mut i0 = 0usize;
    while i0 + 1 < n_samples {
        let len = (n_samples - 1 - i0).min(4);
        let start = row_off[i0];
        let last_r = i0 + len - 1;
        let total = (row_off[last_r] - start) + (n_samples - 1 - last_r);
        compute_block(i0, len, &mut out[start..start + total]);
        i0 += len;
    }
}

/// Compute PC-Relate ancestry-adjusted kinship (`phi`), `k0`, and `k2` in condensed
/// upper-triangle order (`i < j`).
///
/// - `dosages`: row-major `(n_variants, n_samples)` diploid dosages (`0, 1, 2`, `<0` missing).
/// - `pcs`: row-major `(n_samples, n_pcs)` principal component coordinates (e.g. from `pca::pca`).
/// - `maf_thresh`: clip individual-specific allele frequencies to `[maf_thresh, 1 - maf_thresh]`
///   (Conomos et al. default `0.01`).
pub fn pc_relate(
    dosages: &[i8],
    n_variants: usize,
    n_samples: usize,
    pcs: &[f64],
    n_pcs: usize,
    maf_thresh: f64,
) -> Result<PcRelateResult> {
    if dosages.len() != n_variants.checked_mul(n_samples).ok_or("shape overflow")? {
        return Err("invalid dosage matrix shape for pc_relate".into());
    }
    if pcs.len() != n_samples.checked_mul(n_pcs).ok_or("shape overflow")? {
        return Err("invalid PCs shape for pc_relate".into());
    }
    if !(0.0..0.5).contains(&maf_thresh) {
        return Err("maf_thresh must be in (0, 0.5)".into());
    }
    let pairs = n_samples.saturating_mul(n_samples.saturating_sub(1)) / 2;
    if pairs == 0 || n_variants == 0 {
        return Ok(PcRelateResult {
            phi: vec![f64::NAN; pairs],
            k0: vec![f64::NAN; pairs],
            k2: vec![f64::NAN; pairs],
        });
    }

    // Build design matrix rows: [1.0, pc_0, ..., pc_{K-1}] of width m = n_pcs + 1.
    let _pb = crate::progress::Task::spinner("pc_relate", "pairs");
    let m = n_pcs + 1;
    let mut design = vec![1.0f64; n_samples * m];
    for s in 0..n_samples {
        let pc_row = &pcs[s * n_pcs..(s + 1) * n_pcs];
        if pc_row.iter().any(|x| !x.is_finite()) {
            return Err("PCA covariates contain non-finite value".into());
        }
        design[s * m + 1..s * m + m].copy_from_slice(pc_row);
    }
    // Precompute full `X^T X + 1e-10 * I` once; variants with missing data just subtract missing rows.
    let mut ata_full = vec![0.0f64; m * m];
    for s in 0..n_samples {
        let ds = &design[s * m..(s + 1) * m];
        for i in 0..m {
            for j in 0..=i {
                ata_full[i * m + j] += ds[i] * ds[j];
            }
        }
    }
    for i in 0..m {
        for j in (i + 1)..m {
            ata_full[i * m + j] = ata_full[j * m + i];
        }
        ata_full[i * m + i] += 1e-10;
    }
    let eps = maf_thresh.max(1e-6);

    // Precompute Cholesky solution for complete rows once: `beta_col = (X^T X)^-1 X^T`.
    // For complete variants (no missing calls), `beta = (X^T X)^-1 (X^T y)` needs NO Cholesky!
    let mut chol_l = vec![0.0f64; m * m];
    let full_spd = {
        let mut ok = true;
        for i in 0..m {
            for j in 0..=i {
                let mut sum = ata_full[i * m + j];
                for k in 0..j {
                    sum -= chol_l[i * m + k] * chol_l[j * m + k];
                }
                if i == j {
                    if !sum.is_finite() || sum <= 1e-12 {
                        ok = false;
                        break;
                    }
                    chol_l[i * m + j] = sum.sqrt();
                } else {
                    chol_l[i * m + j] = sum / chol_l[j * m + j];
                }
            }
            if !ok {
                break;
            }
        }
        ok
    };

    // Detect SIMD features once.
    #[cfg(target_arch = "x86_64")]
    let use_avx2 = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
    #[cfg(not(target_arch = "x86_64"))]
    let use_avx2 = false;
    #[cfg(target_arch = "x86_64")]
    let use_avx2_popcnt = is_x86_feature_detected!("avx2");
    #[cfg(not(target_arch = "x86_64"))]
    let use_avx2_popcnt = false;
    #[cfg(target_arch = "x86_64")]
    let use_popcnt = is_x86_feature_detected!("popcnt");
    #[cfg(not(target_arch = "x86_64"))]
    let use_popcnt = false;

    // Fused L2-resident variant-tiled path for moderate sample counts:
    // eliminates the ~224 MB `z_all`/`sd_all`/`mu_all` + `z_t`/`sd_t`/`mu2_t`/`q2_t` buffers
    // and separate transpose pass completely!
    if n_samples <= FUSED_MAX_SAMPLES {
        let row_off = build_row_off(n_samples);
        let run_chunk = |v_start: usize, v_end: usize| -> Result<PairAcc> {
            let mut acc = PairAcc::new(pairs);
            let mut z_tile = vec![0.0f64; n_samples * V_TILE];
            let mut sd_tile = vec![0.0f64; n_samples * V_TILE];
            let mut m2_tile = vec![0.0f64; n_samples * V_TILE];
            let mut q2_tile = vec![0.0f64; n_samples * V_TILE];
            let mut h0_tile = vec![0u64; n_samples * V_TILE_WORDS];
            let mut h2_tile = vec![0u64; n_samples * V_TILE_WORDS];

            let mut atb_stk = [0.0f64; MAX_STACK_M];
            let mut atb_heap = if m > MAX_STACK_M {
                vec![0.0f64; m]
            } else {
                Vec::new()
            };
            let mut beta_stk = [0.0f64; MAX_STACK_M];
            let mut beta_heap = if m > MAX_STACK_M {
                vec![0.0f64; m]
            } else {
                Vec::new()
            };
            let mut y_stk = [0.0f64; MAX_STACK_M];
            let mut y_heap = if m > MAX_STACK_M {
                vec![0.0f64; m]
            } else {
                Vec::new()
            };
            let mut ata = vec![0.0f64; m * m];

            let mut lv = 0usize;

            let flush_tile = |lv: usize,
                              z_tile: &[f64],
                              sd_tile: &[f64],
                              m2_tile: &[f64],
                              q2_tile: &[f64],
                              h0_tile: &[u64],
                              h2_tile: &[u64],
                              acc: &mut PairAcc| {
                if lv == 0 {
                    return;
                }
                acc.any_valid = true;
                accum_sym_upper_tile(
                    z_tile,
                    n_samples,
                    V_TILE,
                    lv,
                    &row_off,
                    &mut acc.phi_num,
                    use_avx2,
                );
                accum_sym_upper_tile(
                    sd_tile,
                    n_samples,
                    V_TILE,
                    lv,
                    &row_off,
                    &mut acc.sd_sum,
                    use_avx2,
                );
                accum_sym_cross_upper_tile(
                    m2_tile,
                    q2_tile,
                    n_samples,
                    V_TILE,
                    lv,
                    &row_off,
                    &mut acc.k0_den,
                    use_avx2,
                );
                for i in 0..n_samples.saturating_sub(1) {
                    let h0i = &h0_tile[i * V_TILE_WORDS..(i + 1) * V_TILE_WORDS];
                    let h2i = &h2_tile[i * V_TILE_WORDS..(i + 1) * V_TILE_WORDS];
                    let base = row_off[i];
                    for (off, j) in ((i + 1)..n_samples).enumerate() {
                        let h0j = &h0_tile[j * V_TILE_WORDS..(j + 1) * V_TILE_WORDS];
                        let h2j = &h2_tile[j * V_TILE_WORDS..(j + 1) * V_TILE_WORDS];
                        acc.n_opp[base + off] +=
                            count_opp(h0i, h2i, h0j, h2j, use_avx2_popcnt, use_popcnt);
                    }
                }
            };

            for v in v_start..v_end {
                let row = &dosages[v * n_samples..(v + 1) * n_samples];
                let atb: &mut [f64] = if m <= MAX_STACK_M {
                    atb_stk[..m].fill(0.0);
                    &mut atb_stk[..m]
                } else {
                    atb_heap.fill(0.0);
                    &mut atb_heap
                };
                let mut missing = 0usize;
                for (s, &g) in row.iter().enumerate() {
                    if g < 0 {
                        missing += 1;
                        continue;
                    }
                    if g > 2 {
                        return Err("pc_relate expects diploid dosages in 0, 1, 2, or <0".into());
                    }
                    if g == 0 {
                        continue;
                    }
                    let gf = g as f64;
                    let ds = &design[s * m..(s + 1) * m];
                    for i in 0..m {
                        atb[i] += ds[i] * gf;
                    }
                }
                if n_samples - missing <= m {
                    continue;
                }
                let beta: &mut [f64] = if m <= MAX_STACK_M {
                    &mut beta_stk[..m]
                } else {
                    &mut beta_heap
                };
                if missing == 0 && full_spd {
                    let y: &mut [f64] = if m <= MAX_STACK_M {
                        &mut y_stk[..m]
                    } else {
                        &mut y_heap
                    };
                    for i in 0..m {
                        let mut sum = atb[i];
                        for k in 0..i {
                            sum -= chol_l[i * m + k] * y[k];
                        }
                        y[i] = sum / chol_l[i * m + i];
                    }
                    for i in (0..m).rev() {
                        let mut sum = y[i];
                        for k in (i + 1)..m {
                            sum -= chol_l[k * m + i] * beta[k];
                        }
                        beta[i] = sum / chol_l[i * m + i];
                    }
                } else {
                    ata.copy_from_slice(&ata_full);
                    for (s, &g) in row.iter().enumerate() {
                        if g < 0 {
                            let ds = &design[s * m..(s + 1) * m];
                            for i in 0..m {
                                for j in 0..=i {
                                    ata[i * m + j] -= ds[i] * ds[j];
                                }
                            }
                        }
                    }
                    for i in 0..m {
                        for j in (i + 1)..m {
                            ata[i * m + j] = ata[j * m + i];
                        }
                    }
                    if !solve_spd_into(&ata, atb, m, beta) {
                        continue;
                    }
                }

                let wi = lv >> 6;
                let bit = 1u64 << (lv & 63);
                for (s, &g) in row.iter().enumerate() {
                    let dst = s * V_TILE + lv;
                    if g < 0 {
                        z_tile[dst] = 0.0;
                        sd_tile[dst] = 0.0;
                        m2_tile[dst] = 0.0;
                        q2_tile[dst] = 0.0;
                        continue;
                    }
                    let ds = &design[s * m..(s + 1) * m];
                    let mut pred = 0.0f64;
                    for i in 0..m {
                        pred += ds[i] * beta[i];
                    }
                    let mu = (0.5 * pred).clamp(eps, 1.0 - eps);
                    let q = 1.0 - mu;
                    z_tile[dst] = g as f64 - 2.0 * mu;
                    sd_tile[dst] = (mu * q).sqrt();
                    m2_tile[dst] = mu * mu;
                    q2_tile[dst] = q * q;
                    let b_idx = s * V_TILE_WORDS + wi;
                    h0_tile[b_idx] |= bit * u64::from(g == 0);
                    h2_tile[b_idx] |= bit * u64::from(g == 2);
                }
                lv += 1;
                if lv == V_TILE {
                    flush_tile(
                        lv, &z_tile, &sd_tile, &m2_tile, &q2_tile, &h0_tile, &h2_tile, &mut acc,
                    );
                    lv = 0;
                    h0_tile.fill(0);
                    h2_tile.fill(0);
                }
            }
            if lv > 0 {
                flush_tile(
                    lv, &z_tile, &sd_tile, &m2_tile, &q2_tile, &h0_tile, &h2_tile, &mut acc,
                );
            }
            Ok(acc)
        };

        #[cfg(feature = "parallel")]
        let merged = if n_variants >= 512 {
            use rayon::prelude::*;
            let n_threads = rayon::current_num_threads().max(1);
            let n_chunks = n_threads.min(n_variants.div_ceil(V_TILE));
            let chunk_len = n_variants.div_ceil(n_chunks);
            let partials: Result<Vec<PairAcc>> = (0..n_chunks)
                .into_par_iter()
                .map(|ci| {
                    let v0 = ci * chunk_len;
                    let v1 = (v0 + chunk_len).min(n_variants);
                    run_chunk(v0, v1)
                })
                .collect();
            let mut partials = partials?;
            let mut acc = partials.pop().unwrap();
            for p in partials {
                acc.any_valid |= p.any_valid;
                for i in 0..pairs {
                    acc.phi_num[i] += p.phi_num[i];
                    acc.sd_sum[i] += p.sd_sum[i];
                    acc.k0_den[i] += p.k0_den[i];
                    acc.n_opp[i] += p.n_opp[i];
                }
            }
            acc
        } else {
            run_chunk(0, n_variants)?
        };
        #[cfg(not(feature = "parallel"))]
        let merged = run_chunk(0, n_variants)?;

        if !merged.any_valid {
            return Ok(PcRelateResult {
                phi: vec![f64::NAN; pairs],
                k0: vec![f64::NAN; pairs],
                k2: vec![f64::NAN; pairs],
            });
        }
        let mut phi = vec![0.0f64; pairs];
        let mut k0 = vec![0.0f64; pairs];
        let mut k2 = vec![0.0f64; pairs];
        for p in 0..pairs {
            let pden = 4.0 * merged.sd_sum[p];
            let z0d = merged.k0_den[p];
            let phi_ij = if pden > 0.0 {
                merged.phi_num[p] / pden
            } else {
                f64::NAN
            };
            let k0_ij = if z0d > 0.0 {
                merged.n_opp[p] as f64 / z0d
            } else {
                f64::NAN
            };
            let k2_ij = if phi_ij.is_finite() && k0_ij.is_finite() {
                4.0 * phi_ij - 1.0 + k0_ij
            } else {
                f64::NAN
            };
            phi[p] = phi_ij;
            k0[p] = k0_ij;
            k2[p] = k2_ij;
        }
        return Ok(PcRelateResult { phi, k0, k2 });
    }

    // Large-N fallback: full matrix Gram path with NEON/AVX2 popcount kernels.
    // Per-variant OLS fit directly into flat preallocated `(n_variants, n_samples)` buffers
    // — ZERO heap allocations per variant!
    let mut z_all = vec![0.0f64; n_variants * n_samples];
    let mut sd_all = vec![0.0f64; n_variants * n_samples];
    let mut mu_all = vec![0.0f64; n_variants * n_samples];
    let mut is_valid = vec![0u8; n_variants];

    let fit_slice = |v_start: usize,
                     z_s: &mut [f64],
                     sd_s: &mut [f64],
                     mu_s: &mut [f64],
                     ok_s: &mut [u8]|
     -> Result<()> {
        let mut atb_stk = [0.0f64; MAX_STACK_M];
        let mut atb_heap = if m > MAX_STACK_M {
            vec![0.0f64; m]
        } else {
            Vec::new()
        };
        let mut beta_stk = [0.0f64; MAX_STACK_M];
        let mut beta_heap = if m > MAX_STACK_M {
            vec![0.0f64; m]
        } else {
            Vec::new()
        };
        let mut y_stk = [0.0f64; MAX_STACK_M];
        let mut y_heap = if m > MAX_STACK_M {
            vec![0.0f64; m]
        } else {
            Vec::new()
        };
        let mut ata = vec![0.0f64; m * m];

        for (lv, ok_slot) in ok_s.iter_mut().enumerate() {
            let v = v_start + lv;
            let row = &dosages[v * n_samples..(v + 1) * n_samples];
            let atb: &mut [f64] = if m <= MAX_STACK_M {
                atb_stk[..m].fill(0.0);
                &mut atb_stk[..m]
            } else {
                atb_heap.fill(0.0);
                &mut atb_heap
            };
            let mut missing = 0usize;
            for (s, &g) in row.iter().enumerate() {
                if g < 0 {
                    missing += 1;
                    continue;
                }
                if g > 2 {
                    return Err("pc_relate expects diploid dosages in 0, 1, 2, or <0".into());
                }
                if g == 0 {
                    continue;
                }
                let gf = g as f64;
                let ds = &design[s * m..(s + 1) * m];
                for i in 0..m {
                    atb[i] += ds[i] * gf;
                }
            }
            if n_samples - missing <= m {
                continue;
            }
            let beta: &mut [f64] = if m <= MAX_STACK_M {
                &mut beta_stk[..m]
            } else {
                &mut beta_heap
            };
            if missing == 0 && full_spd {
                let y: &mut [f64] = if m <= MAX_STACK_M {
                    &mut y_stk[..m]
                } else {
                    &mut y_heap
                };
                for i in 0..m {
                    let mut sum = atb[i];
                    for k in 0..i {
                        sum -= chol_l[i * m + k] * y[k];
                    }
                    y[i] = sum / chol_l[i * m + i];
                }
                for i in (0..m).rev() {
                    let mut sum = y[i];
                    for k in (i + 1)..m {
                        sum -= chol_l[k * m + i] * beta[k];
                    }
                    beta[i] = sum / chol_l[i * m + i];
                }
            } else {
                ata.copy_from_slice(&ata_full);
                for (s, &g) in row.iter().enumerate() {
                    if g < 0 {
                        let ds = &design[s * m..(s + 1) * m];
                        for i in 0..m {
                            for j in 0..=i {
                                ata[i * m + j] -= ds[i] * ds[j];
                            }
                        }
                    }
                }
                for i in 0..m {
                    for j in (i + 1)..m {
                        ata[i * m + j] = ata[j * m + i];
                    }
                }
                if !solve_spd_into(&ata, atb, m, beta) {
                    continue;
                }
            }
            let zr = &mut z_s[lv * n_samples..(lv + 1) * n_samples];
            let sdr = &mut sd_s[lv * n_samples..(lv + 1) * n_samples];
            let mur = &mut mu_s[lv * n_samples..(lv + 1) * n_samples];
            for (s, &g) in row.iter().enumerate() {
                if g < 0 {
                    continue;
                }
                let ds = &design[s * m..(s + 1) * m];
                let mut pred = 0.0f64;
                for i in 0..m {
                    pred += ds[i] * beta[i];
                }
                let mu = (0.5 * pred).clamp(eps, 1.0 - eps);
                zr[s] = g as f64 - 2.0 * mu;
                sdr[s] = (mu * (1.0 - mu)).sqrt();
                mur[s] = mu;
            }
            *ok_slot = 1;
        }
        Ok(())
    };

    let chunk_v = 128usize;
    #[cfg(feature = "parallel")]
    if n_variants >= chunk_v {
        use rayon::prelude::*;
        z_all
            .par_chunks_mut(chunk_v * n_samples)
            .zip(sd_all.par_chunks_mut(chunk_v * n_samples))
            .zip(mu_all.par_chunks_mut(chunk_v * n_samples))
            .zip(is_valid.par_chunks_mut(chunk_v))
            .enumerate()
            .try_for_each(|(bi, (((zs, sds), mus), oks))| {
                fit_slice(bi * chunk_v, zs, sds, mus, oks)
            })?;
    } else {
        fit_slice(0, &mut z_all, &mut sd_all, &mut mu_all, &mut is_valid)?;
    }
    #[cfg(not(feature = "parallel"))]
    {
        let _ = chunk_v;
        fit_slice(0, &mut z_all, &mut sd_all, &mut mu_all, &mut is_valid)?;
    }

    let valid_idx: Vec<usize> = is_valid
        .iter()
        .enumerate()
        .filter_map(|(i, &f)| (f != 0).then_some(i))
        .collect();
    let mv = valid_idx.len();
    if mv == 0 {
        return Ok(PcRelateResult {
            phi: vec![f64::NAN; pairs],
            k0: vec![f64::NAN; pairs],
            k2: vec![f64::NAN; pairs],
        });
    }

    // Cache-blocked `(S_STRIP=16, V_TILE=64)` sample-major transpose + 64-variant `popcnt` bitboards.
    let n_words = mv.div_ceil(64);
    let mut z_t = vec![0.0f64; n_samples * mv];
    let mut sd_t = vec![0.0f64; n_samples * mv];
    let mut mu2_t = vec![0.0f64; n_samples * mv];
    let mut q2_t = vec![0.0f64; n_samples * mv];
    let mut b_hom0 = vec![0u64; n_samples * n_words];
    let mut b_hom2 = vec![0u64; n_samples * n_words];

    const S_STRIP: usize = 16;
    let pack_strip = |s0: usize,
                      z_s: &mut [f64],
                      sd_s: &mut [f64],
                      m2_s: &mut [f64],
                      q2_s: &mut [f64],
                      h0_s: &mut [u64],
                      h2_s: &mut [u64]| {
        let slen = z_s.len() / mv;
        for (wi, vchunk) in valid_idx.chunks(64).enumerate() {
            let vbase = wi * 64;
            let mut h0_loc = [0u64; S_STRIP];
            let mut h2_loc = [0u64; S_STRIP];
            for (bit_i, &orig_v) in vchunk.iter().enumerate() {
                let vi = vbase + bit_i;
                let bit = 1u64 << bit_i;
                let row_off = orig_v * n_samples + s0;
                let g_row = &dosages[row_off..row_off + slen];
                let z_row = &z_all[row_off..row_off + slen];
                let sd_row = &sd_all[row_off..row_off + slen];
                let mu_row = &mu_all[row_off..row_off + slen];
                for k in 0..slen {
                    let g = g_row[k];
                    if g < 0 {
                        continue;
                    }
                    let mu = mu_row[k];
                    let q = 1.0 - mu;
                    let dst = k * mv + vi;
                    z_s[dst] = z_row[k];
                    sd_s[dst] = sd_row[k];
                    m2_s[dst] = mu * mu;
                    q2_s[dst] = q * q;
                    h0_loc[k] |= bit * u64::from(g == 0);
                    h2_loc[k] |= bit * u64::from(g == 2);
                }
            }
            for k in 0..slen {
                h0_s[k * n_words + wi] = h0_loc[k];
                h2_s[k * n_words + wi] = h2_loc[k];
            }
        }
    };

    #[cfg(feature = "parallel")]
    if n_samples >= 32 {
        use rayon::prelude::*;
        z_t.par_chunks_mut(S_STRIP * mv)
            .zip(sd_t.par_chunks_mut(S_STRIP * mv))
            .zip(mu2_t.par_chunks_mut(S_STRIP * mv))
            .zip(q2_t.par_chunks_mut(S_STRIP * mv))
            .zip(b_hom0.par_chunks_mut(S_STRIP * n_words))
            .zip(b_hom2.par_chunks_mut(S_STRIP * n_words))
            .enumerate()
            .for_each(|(si, (((((zr, sdr), m2r), q2r), h0r), h2r))| {
                pack_strip(si * S_STRIP, zr, sdr, m2r, q2r, h0r, h2r);
            });
    } else {
        for (si, (((((zr, sdr), m2r), q2r), h0r), h2r)) in z_t
            .chunks_mut(S_STRIP * mv)
            .zip(sd_t.chunks_mut(S_STRIP * mv))
            .zip(mu2_t.chunks_mut(S_STRIP * mv))
            .zip(q2_t.chunks_mut(S_STRIP * mv))
            .zip(b_hom0.chunks_mut(S_STRIP * n_words))
            .zip(b_hom2.chunks_mut(S_STRIP * n_words))
            .enumerate()
        {
            pack_strip(si * S_STRIP, zr, sdr, m2r, q2r, h0r, h2r);
        }
    }
    #[cfg(not(feature = "parallel"))]
    for (si, (((((zr, sdr), m2r), q2r), h0r), h2r)) in z_t
        .chunks_mut(S_STRIP * mv)
        .zip(sd_t.chunks_mut(S_STRIP * mv))
        .zip(mu2_t.chunks_mut(S_STRIP * mv))
        .zip(q2_t.chunks_mut(S_STRIP * mv))
        .zip(b_hom0.chunks_mut(S_STRIP * n_words))
        .zip(b_hom2.chunks_mut(S_STRIP * n_words))
        .enumerate()
    {
        pack_strip(si * S_STRIP, zr, sdr, m2r, q2r, h0r, h2r);
    }
    drop((z_all, sd_all, mu_all, is_valid));

    // 4×4 dual-lane register-blocked Gram matrices (16 vector accumulators, parallelized!).
    let phi_num_full = symmetric_gram(&z_t, n_samples, mv, 1.0);
    let sd_full = symmetric_gram(&sd_t, n_samples, mv, 1.0);
    let mut k0_den = vec![0.0f64; pairs];
    sym_cross_upper(&mu2_t, &q2_t, n_samples, mv, &mut k0_den);

    // Final condensed upper-triangle pass combining Gram results with SIMD popcnt bitboards.
    // Exact IBD1-adjusted identity from k0 + k1 + k2 = 1 and phi = k1/4 + k2/2:
    //   k2 = 4*phi - 1 + k0
    let row_off = build_row_off(n_samples);

    let eval_row = |i: usize| -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        let len = n_samples - 1 - i;
        let mut r_phi = Vec::with_capacity(len);
        let mut r_k0 = Vec::with_capacity(len);
        let mut r_k2 = Vec::with_capacity(len);
        let h0i = &b_hom0[i * n_words..(i + 1) * n_words];
        let h2i = &b_hom2[i * n_words..(i + 1) * n_words];
        let p_base = row_off[i];
        for (off, j) in ((i + 1)..n_samples).enumerate() {
            let h0j = &b_hom0[j * n_words..(j + 1) * n_words];
            let h2j = &b_hom2[j * n_words..(j + 1) * n_words];
            let n_opp = count_opp(h0i, h2i, h0j, h2j, use_avx2_popcnt, use_popcnt);
            let flat = i * n_samples + j;
            let pnum = phi_num_full[flat];
            let pden = 4.0 * sd_full[flat];
            let z0d = k0_den[p_base + off];
            let phi_ij = if pden > 0.0 { pnum / pden } else { f64::NAN };
            let k0_ij = if z0d > 0.0 {
                n_opp as f64 / z0d
            } else {
                f64::NAN
            };
            let k2_ij = if phi_ij.is_finite() && k0_ij.is_finite() {
                4.0 * phi_ij - 1.0 + k0_ij
            } else {
                f64::NAN
            };
            r_phi.push(phi_ij);
            r_k0.push(k0_ij);
            r_k2.push(k2_ij);
        }
        (r_phi, r_k0, r_k2)
    };

    #[cfg(feature = "parallel")]
    let row_results: Vec<_> = if n_samples >= 64 {
        use rayon::prelude::*;
        (0..n_samples.saturating_sub(1))
            .into_par_iter()
            .map(eval_row)
            .collect()
    } else {
        (0..n_samples.saturating_sub(1)).map(eval_row).collect()
    };
    #[cfg(not(feature = "parallel"))]
    let row_results: Vec<_> = (0..n_samples.saturating_sub(1)).map(eval_row).collect();

    let mut phi = Vec::with_capacity(pairs);
    let mut k0 = Vec::with_capacity(pairs);
    let mut k2 = Vec::with_capacity(pairs);
    for (rp, r0, r2) in row_results {
        phi.extend(rp);
        k0.extend(r0);
        k2.extend(r2);
    }
    Ok(PcRelateResult { phi, k0, k2 })
}
