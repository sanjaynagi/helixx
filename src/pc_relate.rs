//! PC-Relate: ancestry-adjusted kinship and IBD0/IBD2 estimators (Conomos et al. 2016, AJHG).
//!
//! Fits per-variant OLS on `[1, PC_1, ..., PC_K]` to estimate individual-specific allele
//! frequencies `mu_vs`, then computes pairwise ancestry-adjusted kinship `phi_ij` and
//! `k0` (zero alleles shared IBD) / `k2` (two alleles shared IBD) across jointly called
//! diploid biallelic dosages (`0, 1, 2`, negative = missing).
//!
//! Optimised execution:
//! - Precomputes `X^T X` once and subtracts only missing samples per variant.
//! - Reuses Cholesky factors for fully called variants.
//! - Accumulates the continuous terms with blocked Gram products and counts opposite
//!   homozygotes with bitboards. Large cohorts share one condensed accumulator.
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

#[derive(Clone, Copy)]
struct Homozygotes<const WORDS: usize> {
    h0: [u64; WORDS],
    h2: [u64; WORDS],
}

impl<const WORDS: usize> Homozygotes<WORDS> {
    const EMPTY: Self = Self {
        h0: [0; WORDS],
        h2: [0; WORDS],
    };

    #[inline]
    fn set(&mut self, v: usize, g: i8) {
        let bit = 1u64 << (v & 63);
        self.h0[v / 64] |= bit * u64::from(g == 0);
        self.h2[v / 64] |= bit * u64::from(g == 2);
    }

    // Just two or four words per pair. Fixed bounds let LLVM unroll POPCNT
    // or vectorize the counts on NEON without a general-purpose bulk loop.
    #[inline(always)]
    fn opposite(&self, other: &Self) -> u64 {
        let mut count = 0;
        for w in 0..WORDS {
            count += ((self.h0[w] & other.h2[w]) | (self.h2[w] & other.h0[w])).count_ones();
        }
        u64::from(count)
    }
}

/// Accumulate condensed upper triangle (`i < j`) of `A A^T` (`CROSS = false`) or
/// `A B^T + B A^T` (`CROSS = true`) for row indices in `rows`, writing into `out`
/// offset by `row_off[rows.start]`.
#[allow(clippy::too_many_arguments)]
fn accum_sym_upper_tile_mode<const CROSS: bool>(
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
            let ba = if CROSS {
                // SAFETY: `use_avx2` comes from runtime feature detection and all slices have len `lv`.
                Some(unsafe {
                    crate::gram_tile_4x4_dispatch(b0, b1, b2, b3, ca0, ca1, ca2, ca3, use_avx2)
                })
            } else {
                None
            };
            for (r, ab_row) in ab.iter().enumerate() {
                let i = i0 + r;
                let base = row_off[i] - base_off;
                for (c, &v) in ab_row.iter().enumerate() {
                    let jj = j + c;
                    if jj > i {
                        let extra = ba.as_ref().map_or(0.0, |m| m[r][c]);
                        out[base + (jj - i - 1)] += v + extra;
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
                    let extra = if CROSS {
                        crate::dot_f64(&b[i * stride..i * stride + lv], caj)
                    } else {
                        0.0
                    };
                    out[row_off[i] - base_off + (j - i - 1)] += crate::dot_f64(ai, cbj) + extra;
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
            let extra = if CROSS { crate::dot_f64(bi, aj) } else { 0.0 };
            out[base + (j - i0 - 1)] += crate::dot_f64(ai, bj) + extra;
        }
        i0 += 1;
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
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
    accum_sym_upper_tile_mode::<false>(a, a, n_samples, stride, lv, rows, row_off, out, use_avx2);
}

#[allow(clippy::too_many_arguments)]
#[inline]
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
    accum_sym_upper_tile_mode::<true>(a, b, n_samples, stride, lv, rows, row_off, out, use_avx2);
}

struct PairAcc {
    phi_num: Vec<f64>,
    sd_sum: Vec<f64>,
    k0_den: Vec<f64>,
    n_opp: Vec<u64>,
}

impl PairAcc {
    fn new(pairs: usize) -> Self {
        Self {
            phi_num: vec![0.0f64; pairs],
            sd_sum: vec![0.0f64; pairs],
            k0_den: vec![0.0f64; pairs],
            n_opp: vec![0u64; pairs],
        }
    }

    fn finish(mut self) -> PcRelateResult {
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
        let full_spd = crate::gwas::cholesky_lower_into(&ata_full, m, 1e-12, &mut full_chol);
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

    #[inline]
    fn terms<const WORDS: usize>(
        &self,
        sample: usize,
        g: i8,
        beta: &[f64],
        v: usize,
        bits: &mut Homozygotes<WORDS>,
    ) -> [f64; 4] {
        if g < 0 {
            return [0.0; 4];
        }
        let ds = &self.design[sample * self.m..(sample + 1) * self.m];
        let mut pred = 0.0;
        for i in 0..self.m {
            pred += ds[i] * beta[i];
        }
        let mu = 0.5 * pred;
        let eps = self.eps;
        // Mask both continuous terms and IBS0 bits, including at the endpoints.
        if mu <= eps || mu >= 1.0 - eps {
            return [0.0; 4];
        }
        bits.set(v, g);
        let q = 1.0 - mu;
        [g as f64 - 2.0 * mu, (mu * q).sqrt(), mu * mu, q * q]
    }

    fn fit_chunk(
        &self,
        rows: &[i8],
        sc: &mut OlsScratch,
        coeffs: &mut [f64],
        active: &mut [bool],
    ) -> Result<()> {
        for ((row, beta), keep) in rows
            .chunks_exact(self.n_samples)
            .zip(coeffs.chunks_exact_mut(self.m))
            .zip(active)
        {
            *keep = self.fit_variant(row, sc)?;
            if *keep {
                beta.copy_from_slice(&sc.beta);
            }
        }
        Ok(())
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
        if !crate::gwas::cholesky_lower_into(&sc.ata, m, 1e-12, &mut sc.l) {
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
    bits: Vec<Homozygotes<V_TILE_WORDS>>,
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
            bits: vec![Homozygotes::EMPTY; n_samples],
            n_samples,
            lv: 0,
        }
    }

    fn reset(&mut self) {
        self.lv = 0;
        self.bits.fill(Homozygotes::EMPTY);
    }

    fn push(&mut self, row: &[i8], beta: &[f64], ols: &OlsDesign) {
        let lv = self.lv;
        for (s, &g) in row.iter().enumerate() {
            let dst = s * V_TILE + lv;
            [self.z[dst], self.sd[dst], self.m2[dst], self.q2[dst]] =
                ols.terms(s, g, beta, lv, &mut self.bits[s]);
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
            let base = row_off[i] - base_off;
            for (dst, other) in n_opp[base..].iter_mut().zip(&self.bits[i + 1..]) {
                *dst += self.bits[i].opposite(other);
            }
        }
    }
}

// K-major panels allow a contiguous load of eight samples per variant.
// At 256 variants each input panel is 16 KiB, reusable across a row band.
const STREAM_TILE: usize = 256;
const WIDTH: usize = 8;
type Panel = [[f64; WIDTH]; STREAM_TILE];
type Block = [[f64; WIDTH]; WIDTH];

#[derive(Clone)]
struct SampleBlock {
    z: Panel,
    sd: Panel,
    m2: Panel,
    q2: Panel,
    bits: [Homozygotes<{ STREAM_TILE / 64 }>; WIDTH],
}

impl SampleBlock {
    const EMPTY: Self = Self {
        z: [[0.; WIDTH]; STREAM_TILE],
        sd: [[0.; WIDTH]; STREAM_TILE],
        m2: [[0.; WIDTH]; STREAM_TILE],
        q2: [[0.; WIDTH]; STREAM_TILE],
        bits: [Homozygotes::EMPTY; WIDTH],
    };

    fn pack(&mut self, start: usize, variants: &[(&[i8], &[f64])], ols: &OlsDesign) {
        self.bits.fill(Homozygotes::EMPTY);
        let len = WIDTH.min(ols.n_samples - start);
        for (v, &(row, beta)) in variants.iter().enumerate() {
            for i in 0..len {
                [self.z[v][i], self.sd[v][i], self.m2[v][i], self.q2[v][i]] =
                    ols.terms(start + i, row[start + i], beta, v, &mut self.bits[i]);
            }
        }
    }
}

// Each lane accumulates a different output column, avoiding horizontal sums.
#[inline]
fn product(a: &Panel, b: &Panel, len: usize) -> Block {
    let mut out = [[0.; WIDTH]; WIDTH];
    for base in [0, 4] {
        let rows = &mut out[base..base + 4];
        for (x, y) in a[..len].iter().zip(b) {
            for (i, row) in rows.iter_mut().enumerate() {
                for j in 0..WIDTH {
                    #[cfg(target_arch = "aarch64")]
                    {
                        row[j] = x[base + i].mul_add(y[j], row[j]);
                    }
                    #[cfg(not(target_arch = "aarch64"))]
                    {
                        row[j] += x[base + i] * y[j];
                    }
                }
            }
        }
    }
    out
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn product_avx2(a: &Panel, b: &Panel, len: usize) -> Block {
    use std::arch::x86_64::*;
    let mut out = [[0.; WIDTH]; WIDTH];
    // Two 4x8 products keep eight independent accumulators in YMM registers.
    for base in [0, 4] {
        let mut sums = [[_mm256_setzero_pd(); 2]; 4];
        for (x, y) in a[..len].iter().zip(b) {
            // SAFETY: each row contains two consecutive groups of four doubles.
            let (lo, hi) = unsafe {
                (
                    _mm256_loadu_pd(y.as_ptr()),
                    _mm256_loadu_pd(y[4..].as_ptr()),
                )
            };
            for (i, row) in sums.iter_mut().enumerate() {
                let val = _mm256_set1_pd(x[base + i]);
                row[0] = _mm256_fmadd_pd(val, lo, row[0]);
                row[1] = _mm256_fmadd_pd(val, hi, row[1]);
            }
        }
        for (i, row) in sums.iter().enumerate() {
            let dst = &mut out[base + i];
            // SAFETY: the stores cover disjoint halves of this eight-double row.
            unsafe {
                _mm256_storeu_pd(dst.as_mut_ptr(), row[0]);
                _mm256_storeu_pd(dst[4..].as_mut_ptr(), row[1]);
            }
        }
    }
    out
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn product_avx512(a: &Panel, b: &Panel, len: usize) -> Block {
    use std::arch::x86_64::*;
    let mut sums = [_mm512_setzero_pd(); WIDTH];
    for (x, y) in a[..len].iter().zip(b) {
        // SAFETY: a panel row contains eight doubles and needs no alignment.
        let cols = unsafe { _mm512_loadu_pd(y.as_ptr()) };
        for i in 0..WIDTH {
            sums[i] = _mm512_fmadd_pd(_mm512_set1_pd(x[i]), cols, sums[i]);
        }
    }
    let mut out = [[0.; WIDTH]; WIDTH];
    for (row, sum) in out.iter_mut().zip(sums) {
        // SAFETY: the destination row contains eight doubles.
        unsafe { _mm512_storeu_pd(row.as_mut_ptr(), sum) };
    }
    out
}

struct Band<'a> {
    rows: std::ops::Range<usize>,
    phi_num: &'a mut [f64],
    sd_sum: &'a mut [f64],
    k0_den: &'a mut [f64],
    n_opp: &'a mut [u64],
}

// Split once at panel boundaries, using cumulative condensed offsets as the
// work measure. Later bands need more rows to cover the same number of pairs.
fn split_bands<'a>(acc: &'a mut PairAcc, row_off: &[usize], count: usize) -> Vec<Band<'a>> {
    let pairs = acc.phi_num.len();
    let mut phi_num = acc.phi_num.as_mut_slice();
    let mut sd_sum = acc.sd_sum.as_mut_slice();
    let mut k0_den = acc.k0_den.as_mut_slice();
    let mut n_opp = acc.n_opp.as_mut_slice();
    let mut bands = Vec::new();
    let mut start = 0;
    let target = pairs.div_ceil(count);
    for end in (WIDTH..row_off.len()).step_by(WIDTH).chain([row_off.len()]) {
        let off = row_off.get(end).copied().unwrap_or(pairs);
        if end < row_off.len() && off < (bands.len() + 1) * target {
            continue;
        }
        let len = off - row_off[start];
        bands.push(Band {
            rows: start..end,
            phi_num: phi_num.split_off_mut(..len).unwrap(),
            sd_sum: sd_sum.split_off_mut(..len).unwrap(),
            k0_den: k0_den.split_off_mut(..len).unwrap(),
            n_opp: n_opp.split_off_mut(..len).unwrap(),
        });
        start = end;
    }
    bands
}

impl Band<'_> {
    #[inline(always)]
    fn flush_band(
        &mut self,
        blocks: &[SampleBlock],
        row_off: &[usize],
        len: usize,
        mul: impl Fn(&Panel, &Panel, usize) -> Block,
    ) {
        let n = row_off.len() + 1;
        let base = row_off[self.rows.start];
        for i in self.rows.clone().step_by(WIDTH) {
            let a = &blocks[i / WIDTH];
            for j in (i..n).step_by(WIDTH) {
                let b = &blocks[j / WIDTH];
                let z = mul(&a.z, &b.z, len);
                let sd = mul(&a.sd, &b.sd, len);
                let mq = mul(&a.m2, &b.q2, len);
                let qm = mul(&a.q2, &b.m2, len);
                for r in 0..WIDTH.min(self.rows.end - i) {
                    let first = (i + r + 1).saturating_sub(j);
                    for c in first..WIDTH.min(n - j) {
                        let p = row_off[i + r] - base + (j + c - i - r - 1);
                        self.phi_num[p] += z[r][c];
                        self.sd_sum[p] += sd[r][c];
                        self.k0_den[p] += mq[r][c] + qm[r][c];
                        self.n_opp[p] += a.bits[r].opposite(&b.bits[c]);
                    }
                }
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "popcnt")]
    unsafe fn flush_popcnt(&mut self, blocks: &[SampleBlock], row_off: &[usize], len: usize) {
        if is_x86_feature_detected!("avx512f") {
            // SAFETY: AVX-512F was detected above.
            self.flush_band(blocks, row_off, len, |a, b, k| unsafe {
                product_avx512(a, b, k)
            });
        } else if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            // SAFETY: AVX2 and FMA were detected above.
            self.flush_band(blocks, row_off, len, |a, b, k| unsafe {
                product_avx2(a, b, k)
            });
        } else {
            self.flush_band(blocks, row_off, len, product);
        }
    }

    fn flush(&mut self, blocks: &[SampleBlock], row_off: &[usize], len: usize) {
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("popcnt") {
            // SAFETY: POPCNT was detected above.
            return unsafe { self.flush_popcnt(blocks, row_off, len) };
        }
        self.flush_band(blocks, row_off, len, product);
    }
}

fn stream(
    dosages: &[i8],
    ols: &OlsDesign,
    row_off: &[usize],
    pairs: usize,
) -> Result<PcRelateResult> {
    #[cfg(feature = "parallel")]
    use rayon::prelude::*;
    #[cfg(feature = "parallel")]
    let threads = rayon::current_num_threads();
    #[cfg(not(feature = "parallel"))]
    let threads = 1;

    let n = ols.n_samples;
    let mut acc = PairAcc::new(pairs);
    let mut bands = split_bands(
        &mut acc,
        row_off,
        if threads == 1 { 1 } else { threads * 8 },
    );
    let mut blocks = vec![SampleBlock::EMPTY; n.div_ceil(WIDTH)];
    let mut betas = vec![0.; ols.m * STREAM_TILE];
    let mut valid = [false; STREAM_TILE];
    let mut scratch = (0..threads.min(STREAM_TILE).min(dosages.len() / n))
        .map(|_| OlsScratch::new(ols.m))
        .collect::<Vec<_>>();
    for tile in dosages.chunks(STREAM_TILE * n) {
        #[cfg(feature = "parallel")]
        {
            let chunk = (tile.len() / n).div_ceil(scratch.len());
            (
                tile.par_chunks(chunk * n),
                &mut scratch,
                betas.par_chunks_mut(chunk * ols.m),
                valid.par_chunks_mut(chunk),
            )
                .into_par_iter()
                .try_for_each(|(rows, sc, coeffs, active)| {
                    ols.fit_chunk(rows, sc, coeffs, active)
                })?;
        }
        #[cfg(not(feature = "parallel"))]
        ols.fit_chunk(tile, &mut scratch[0], &mut betas, &mut valid)?;

        // Collect references in input order even when the fits completed out of order.
        let mut variants = Vec::with_capacity(tile.len() / n);
        variants.extend(
            tile.chunks_exact(n)
                .zip(betas.chunks_exact(ols.m))
                .zip(valid.iter())
                .filter_map(|(v, &keep)| keep.then_some(v)),
        );
        if variants.is_empty() {
            continue;
        }

        let pack = |(i, block): (usize, &mut SampleBlock)| block.pack(i * WIDTH, &variants, ols);
        #[cfg(feature = "parallel")]
        blocks.par_iter_mut().enumerate().for_each(pack);
        #[cfg(not(feature = "parallel"))]
        blocks.iter_mut().enumerate().for_each(pack);
        let flush = |band: &mut Band<'_>| band.flush(&blocks, row_off, variants.len());
        #[cfg(feature = "parallel")]
        bands.par_iter_mut().for_each(flush);
        #[cfg(not(feature = "parallel"))]
        bands.iter_mut().for_each(flush);
    }

    Ok(acc.finish())
}

/// Compute PC-Relate ancestry-adjusted kinship (`phi`), `k0`, and `k2` in condensed
/// upper-triangle order (`i < j`).
///
/// - `dosages`: row-major `(n_variants, n_samples)` diploid dosages (`0, 1, 2`, `<0` missing).
/// - `pcs`: row-major `(n_samples, n_pcs)` principal component coordinates (e.g. from `pca::pca`).
/// - `maf_thresh`: exclude (mask) individual-specific allele frequencies outside
///   `(maf_thresh, 1 - maf_thresh)` from both kinship and IBD0 estimation, matching
///   Conomos et al. (2016) Eq. 4 and `sgkit.pc_relate` (default `0.01`).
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
                    tile.flush_band(
                        0..n_rows,
                        &row_off,
                        &mut acc.phi_num,
                        &mut acc.sd_sum,
                        &mut acc.k0_den,
                        &mut acc.n_opp,
                        use_avx2,
                    );
                    tile.reset();
                }
            }
            if tile.lv > 0 {
                tile.flush_band(
                    0..n_rows,
                    &row_off,
                    &mut acc.phi_num,
                    &mut acc.sd_sum,
                    &mut acc.k0_den,
                    &mut acc.n_opp,
                    use_avx2,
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

    stream(dosages, &ols, &row_off, pairs)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frequency_endpoints_are_masked_before_setting_bits() {
        let ols = OlsDesign::new(&[], 2, 0, 0.125).unwrap();
        let mut bits = Homozygotes::<1>::EMPTY;
        for (g, beta) in [(0, 0.25), (2, 1.75)] {
            assert_eq!(ols.terms(0, g, &[beta], 0, &mut bits), [0.; 4]);
        }
        assert_eq!(bits.h0, [0]);
        assert_eq!(bits.h2, [0]);
    }

    #[test]
    fn streaming_masks_and_clears_bits_across_tiles() {
        // Repeat four sample types, ending with a partial panel. The first
        // variant has mu=0.5. The last masks types 0 and 3 (mu=0 and 1).
        let n = FUSED_MAX_SAMPLES + 4;
        let pcs = [-1., 0., 0., 1.].repeat(n / 4);
        let mut dos = vec![-1; (STREAM_TILE + 1) * n];
        dos[..n].copy_from_slice(&[2, 0, 0, 2].repeat(n / 4));
        dos[STREAM_TILE * n..].copy_from_slice(&[0, 0, 2, 2].repeat(n / 4));
        let result = pc_relate(&dos, STREAM_TILE + 1, n, &pcs, 1, 0.05).unwrap();
        let rows = build_row_off(n);
        for (i, j, phi, k0) in [
            (0, n - 2, -1., 8.),
            (n - 3, n - 2, 0., 4.),
            (n - 2, n - 1, -1., 8.),
        ] {
            let p = rows[i] + j - i - 1;
            assert!((result.phi[p] - phi).abs() < 1e-12);
            assert!((result.k0[p] - k0).abs() < 1e-12);
            assert!((result.k2[p] - (4. * phi - 1. + k0)).abs() < 1e-12);
        }
    }
}
