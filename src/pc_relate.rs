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
use crate::Result;

/// Output of `pc_relate`: condensed upper-triangle (`i < j`) relatedness estimates.
#[derive(Debug, Clone, PartialEq)]
pub struct PcRelateResult {
    pub phi: Vec<f64>,
    pub k0: Vec<f64>,
    pub k2: Vec<f64>,
}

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

/// Accumulate condensed upper triangle (`i < j`) of `A A^T` for row indices in `rows`,
/// writing into `out` offset by `row_off[rows.start]`.
#[allow(clippy::too_many_arguments)]
fn accum_sym_upper_tile(
    a: &[f64],
    n_samples: usize,
    stride: usize,
    lv: usize,
    rows: std::ops::Range<usize>,
    row_off: &[usize],
    out: &mut [f64],
    use_avx2: bool,
) {
    let base_off = row_off[rows.start];
    let mut i0 = rows.start;
    while i0 + 3 < rows.end {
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
                let base = row_off[i] - base_off;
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
                    out[row_off[i] - base_off + (j - i - 1)] += crate::dot_f64(ai, cj);
                }
            }
            j += 1;
        }
        i0 += 4;
    }
    while i0 < rows.end {
        let ai = &a[i0 * stride..i0 * stride + lv];
        let base = row_off[i0] - base_off;
        for j in (i0 + 1)..n_samples {
            let aj = &a[j * stride..j * stride + lv];
            out[base + (j - i0 - 1)] += crate::dot_f64(ai, aj);
        }
        i0 += 1;
    }
}

/// Accumulate condensed upper triangle (`i < j`) of `A B^T + B A^T` for row indices in `rows`,
/// writing into `out` offset by `row_off[rows.start]`.
#[allow(clippy::too_many_arguments)]
fn accum_sym_cross_upper_tile(
    a: &[f64],
    b: &[f64],
    n_samples: usize,
    stride: usize,
    lv: usize,
    rows: std::ops::Range<usize>,
    row_off: &[usize],
    out: &mut [f64],
    use_avx2: bool,
) {
    let base_off = row_off[rows.start];
    let mut i0 = rows.start;
    while i0 + 3 < rows.end {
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
                let base = row_off[i] - base_off;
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
                    out[row_off[i] - base_off + (j - i - 1)] +=
                        crate::dot_f64(ai, cbj) + crate::dot_f64(bi, caj);
                }
            }
            j += 1;
        }
        i0 += 4;
    }
    while i0 < rows.end {
        let ai = &a[i0 * stride..i0 * stride + lv];
        let bi = &b[i0 * stride..i0 * stride + lv];
        let base = row_off[i0] - base_off;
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

    fn finish(mut self) -> PcRelateResult {
        if !self.any_valid {
            let n = self.phi_num.len();
            return PcRelateResult {
                phi: vec![f64::NAN; n],
                k0: vec![f64::NAN; n],
                k2: vec![f64::NAN; n],
            };
        }
        for p in 0..self.phi_num.len() {
            let pden = 4.0 * self.sd_sum[p];
            let z0d = self.k0_den[p];
            let phi_ij = if pden > 0.0 {
                self.phi_num[p] / pden
            } else {
                f64::NAN
            };
            let k0_ij = if z0d > 0.0 {
                self.n_opp[p] as f64 / z0d
            } else {
                f64::NAN
            };
            let k2_ij = if phi_ij.is_finite() && k0_ij.is_finite() {
                4.0 * phi_ij - 1.0 + k0_ij
            } else {
                f64::NAN
            };
            self.phi_num[p] = phi_ij;
            self.sd_sum[p] = k0_ij;
            self.k0_den[p] = k2_ij;
        }
        PcRelateResult {
            phi: self.phi_num,
            k0: self.sd_sum,
            k2: self.k0_den,
        }
    }
}

/// Cholesky lower-triangular factor `L` such that `L L^T = A` (reads only lower triangle of `A`).
#[inline]
fn factor_lower(a: &[f64], m: usize, l: &mut [f64]) -> bool {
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
    true
}

/// Forward/backward substitution for `L L^T x = rhs`.
#[inline]
fn solve_factored(l: &[f64], m: usize, rhs: &[f64], y: &mut [f64], out: &mut [f64]) {
    for i in 0..m {
        let mut sum = rhs[i];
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
}

struct OlsDesign {
    design: Vec<f64>,
    ata_full: Vec<f64>,
    full_chol: Vec<f64>,
    full_spd: bool,
    m: usize,
    n_samples: usize,
    eps: f64,
}

struct OlsScratch {
    atb: Vec<f64>,
    beta: Vec<f64>,
    y: Vec<f64>,
    l: Vec<f64>,
    ata: Vec<f64>,
}

impl OlsScratch {
    fn new(m: usize) -> Self {
        Self {
            atb: vec![0.0f64; m],
            beta: vec![0.0f64; m],
            y: vec![0.0f64; m],
            l: vec![0.0f64; m * m],
            ata: vec![0.0f64; m * m],
        }
    }
}

impl OlsDesign {
    fn new(pcs: &[f64], n_samples: usize, n_pcs: usize, maf_thresh: f64) -> Result<Self> {
        let m = n_pcs + 1;
        let mut design = vec![1.0f64; n_samples * m];
        for s in 0..n_samples {
            let pc_row = &pcs[s * n_pcs..(s + 1) * n_pcs];
            if pc_row.iter().any(|x| !x.is_finite()) {
                return Err("PCA covariates contain non-finite value".into());
            }
            design[s * m + 1..s * m + m].copy_from_slice(pc_row);
        }
        // Lower triangle of `X^T X + 1e-10 * I`.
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
            ata_full[i * m + i] += 1e-10;
        }
        let mut full_chol = vec![0.0f64; m * m];
        let full_spd = factor_lower(&ata_full, m, &mut full_chol);
        Ok(Self {
            design,
            ata_full,
            full_chol,
            full_spd,
            m,
            n_samples,
            eps: maf_thresh.max(1e-6),
        })
    }

    fn fit_variant(&self, row: &[i8], sc: &mut OlsScratch) -> Result<bool> {
        let m = self.m;
        sc.atb.fill(0.0);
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
            let ds = &self.design[s * m..(s + 1) * m];
            for i in 0..m {
                sc.atb[i] += ds[i] * gf;
            }
        }
        if self.n_samples - missing <= m {
            return Ok(false);
        }
        if missing == 0 && self.full_spd {
            solve_factored(&self.full_chol, m, &sc.atb, &mut sc.y, &mut sc.beta);
            return Ok(true);
        }
        sc.ata.copy_from_slice(&self.ata_full);
        for (s, &g) in row.iter().enumerate() {
            if g < 0 {
                let ds = &self.design[s * m..(s + 1) * m];
                for i in 0..m {
                    for j in 0..=i {
                        sc.ata[i * m + j] -= ds[i] * ds[j];
                    }
                }
            }
        }
        if !factor_lower(&sc.ata, m, &mut sc.l) {
            return Ok(false);
        }
        solve_factored(&sc.l, m, &sc.atb, &mut sc.y, &mut sc.beta);
        Ok(true)
    }
}

struct VariantTile {
    z: Vec<f64>,
    sd: Vec<f64>,
    m2: Vec<f64>,
    q2: Vec<f64>,
    h0: Vec<u64>,
    h2: Vec<u64>,
    n_samples: usize,
    lv: usize,
}

impl VariantTile {
    fn new(n_samples: usize) -> Self {
        Self {
            z: vec![0.0f64; n_samples * V_TILE],
            sd: vec![0.0f64; n_samples * V_TILE],
            m2: vec![0.0f64; n_samples * V_TILE],
            q2: vec![0.0f64; n_samples * V_TILE],
            h0: vec![0u64; n_samples * V_TILE_WORDS],
            h2: vec![0u64; n_samples * V_TILE_WORDS],
            n_samples,
            lv: 0,
        }
    }

    fn reset(&mut self) {
        self.lv = 0;
        self.h0.fill(0);
        self.h2.fill(0);
    }

    fn push(&mut self, row: &[i8], beta: &[f64], ols: &OlsDesign) {
        let lv = self.lv;
        let m = ols.m;
        let eps = ols.eps;
        let wi = lv >> 6;
        let bit = 1u64 << (lv & 63);
        for (s, &g) in row.iter().enumerate() {
            let dst = s * V_TILE + lv;
            if g < 0 {
                self.z[dst] = 0.0;
                self.sd[dst] = 0.0;
                self.m2[dst] = 0.0;
                self.q2[dst] = 0.0;
                continue;
            }
            let ds = &ols.design[s * m..(s + 1) * m];
            let mut pred = 0.0f64;
            for i in 0..m {
                pred += ds[i] * beta[i];
            }
            let mu = (0.5 * pred).clamp(eps, 1.0 - eps);
            let q = 1.0 - mu;
            self.z[dst] = g as f64 - 2.0 * mu;
            self.sd[dst] = (mu * q).sqrt();
            self.m2[dst] = mu * mu;
            self.q2[dst] = q * q;
            let b_idx = s * V_TILE_WORDS + wi;
            self.h0[b_idx] |= bit * u64::from(g == 0);
            self.h2[b_idx] |= bit * u64::from(g == 2);
        }
        self.lv += 1;
    }

    #[allow(clippy::too_many_arguments)]
    fn flush_band(
        &self,
        rows: std::ops::Range<usize>,
        row_off: &[usize],
        phi_num: &mut [f64],
        sd_sum: &mut [f64],
        k0_den: &mut [f64],
        n_opp: &mut [u64],
        use_avx2: bool,
        use_avx2_popcnt: bool,
        use_popcnt: bool,
    ) {
        let lv = self.lv;
        if lv == 0 || rows.is_empty() {
            return;
        }
        let n = self.n_samples;
        accum_sym_upper_tile(
            &self.z,
            n,
            V_TILE,
            lv,
            rows.clone(),
            row_off,
            phi_num,
            use_avx2,
        );
        accum_sym_upper_tile(
            &self.sd,
            n,
            V_TILE,
            lv,
            rows.clone(),
            row_off,
            sd_sum,
            use_avx2,
        );
        accum_sym_cross_upper_tile(
            &self.m2,
            &self.q2,
            n,
            V_TILE,
            lv,
            rows.clone(),
            row_off,
            k0_den,
            use_avx2,
        );
        let base_off = row_off[rows.start];
        for i in rows {
            let h0i = &self.h0[i * V_TILE_WORDS..(i + 1) * V_TILE_WORDS];
            let h2i = &self.h2[i * V_TILE_WORDS..(i + 1) * V_TILE_WORDS];
            let base = row_off[i] - base_off;
            for (off, j) in ((i + 1)..n).enumerate() {
                let h0j = &self.h0[j * V_TILE_WORDS..(j + 1) * V_TILE_WORDS];
                let h2j = &self.h2[j * V_TILE_WORDS..(j + 1) * V_TILE_WORDS];
                n_opp[base + off] += count_opp(h0i, h2i, h0j, h2j, use_avx2_popcnt, use_popcnt);
            }
        }
    }
}

#[cfg(feature = "parallel")]
fn split_bands<'a, T>(mut slice: &'a mut [T], lengths: &[usize]) -> Vec<&'a mut [T]> {
    let mut out = Vec::with_capacity(lengths.len());
    for &len in lengths {
        let (head, tail) = slice.split_at_mut(len);
        out.push(head);
        slice = tail;
    }
    out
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
        return Err("maf_thresh must be in [0, 0.5)".into());
    }
    let pairs = n_samples.saturating_mul(n_samples.saturating_sub(1)) / 2;
    if pairs == 0 || n_variants == 0 {
        return Ok(PcRelateResult {
            phi: vec![f64::NAN; pairs],
            k0: vec![f64::NAN; pairs],
            k2: vec![f64::NAN; pairs],
        });
    }

    let _pb = crate::progress::Task::spinner("pc_relate", "pairs");
    let ols = OlsDesign::new(pcs, n_samples, n_pcs, maf_thresh)?;
    let row_off = build_row_off(n_samples);
    let n_rows = n_samples.saturating_sub(1);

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

    // Moderate N: variant-parallel private condensed accumulators (L2-resident tiles).
    if n_samples <= FUSED_MAX_SAMPLES {
        let run_chunk = |v_start: usize, v_end: usize| -> Result<PairAcc> {
            let mut acc = PairAcc::new(pairs);
            let mut tile = VariantTile::new(n_samples);
            let mut sc = OlsScratch::new(ols.m);
            for v in v_start..v_end {
                let row = &dosages[v * n_samples..(v + 1) * n_samples];
                if !ols.fit_variant(row, &mut sc)? {
                    continue;
                }
                tile.push(row, &sc.beta, &ols);
                if tile.lv == V_TILE {
                    acc.any_valid = true;
                    tile.flush_band(
                        0..n_rows,
                        &row_off,
                        &mut acc.phi_num,
                        &mut acc.sd_sum,
                        &mut acc.k0_den,
                        &mut acc.n_opp,
                        use_avx2,
                        use_avx2_popcnt,
                        use_popcnt,
                    );
                    tile.reset();
                }
            }
            if tile.lv > 0 {
                acc.any_valid = true;
                tile.flush_band(
                    0..n_rows,
                    &row_off,
                    &mut acc.phi_num,
                    &mut acc.sd_sum,
                    &mut acc.k0_den,
                    &mut acc.n_opp,
                    use_avx2,
                    use_avx2_popcnt,
                    use_popcnt,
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
            let mut partials = (0..n_chunks)
                .into_par_iter()
                .map(|ci| {
                    let v0 = ci * chunk_len;
                    let v1 = (v0 + chunk_len).min(n_variants);
                    run_chunk(v0, v1)
                })
                .collect::<Result<Vec<PairAcc>>>()?;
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
        return Ok(merged.finish());
    }

    // Large N: single O(N²) condensed accumulator + O(128N) streaming variant tile,
    // flushing disjoint 4-aligned row bands in parallel across Rayon threads.
    let mut acc = PairAcc::new(pairs);
    let mut tile = VariantTile::new(n_samples);
    let mut sc = OlsScratch::new(ols.m);

    #[cfg(feature = "parallel")]
    let (bands, band_lens): (Vec<std::ops::Range<usize>>, Vec<usize>) = {
        let n_threads = rayon::current_num_threads().max(1);
        let step = (n_rows.div_ceil(n_threads * 2).max(4) + 3) & !3;
        let mut bands = Vec::new();
        let mut lens = Vec::new();
        let mut r0 = 0usize;
        while r0 < n_rows {
            let r1 = (r0 + step).min(n_rows);
            let end_off = if r1 < n_rows { row_off[r1] } else { pairs };
            bands.push(r0..r1);
            lens.push(end_off - row_off[r0]);
            r0 = r1;
        }
        (bands, lens)
    };

    let flush_streaming = |tile: &VariantTile, acc: &mut PairAcc| {
        if tile.lv == 0 {
            return;
        }
        acc.any_valid = true;
        #[cfg(feature = "parallel")]
        {
            use rayon::prelude::*;
            let phi_bands = split_bands(&mut acc.phi_num, &band_lens);
            let sd_bands = split_bands(&mut acc.sd_sum, &band_lens);
            let k0_bands = split_bands(&mut acc.k0_den, &band_lens);
            let opp_bands = split_bands(&mut acc.n_opp, &band_lens);
            bands
                .par_iter()
                .zip(phi_bands)
                .zip(sd_bands)
                .zip(k0_bands)
                .zip(opp_bands)
                .for_each(|((((r, pb), sb), kb), ob)| {
                    tile.flush_band(
                        r.clone(),
                        &row_off,
                        pb,
                        sb,
                        kb,
                        ob,
                        use_avx2,
                        use_avx2_popcnt,
                        use_popcnt,
                    );
                });
        }
        #[cfg(not(feature = "parallel"))]
        {
            tile.flush_band(
                0..n_rows,
                &row_off,
                &mut acc.phi_num,
                &mut acc.sd_sum,
                &mut acc.k0_den,
                &mut acc.n_opp,
                use_avx2,
                use_avx2_popcnt,
                use_popcnt,
            );
        }
    };

    for v in 0..n_variants {
        let row = &dosages[v * n_samples..(v + 1) * n_samples];
        if !ols.fit_variant(row, &mut sc)? {
            continue;
        }
        tile.push(row, &sc.beta, &ols);
        if tile.lv == V_TILE {
            flush_streaming(&tile, &mut acc);
            tile.reset();
        }
    }
    flush_streaming(&tile, &mut acc);
    Ok(acc.finish())
}
