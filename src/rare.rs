//! Gene-level rare-variant association tests: weighted **Burden** collapse, **SKAT**
//! variance-component score test (Wu et al. 2011, *AJHG*), and **ACAT** Cauchy omnibus
//! combination (Liu & Xie 2020, *JASA*).
//!
//! Plugs directly into [`crate::intervals::Feature`] GFF3/GTF annotations and reuses
//! `gwas` FWL covariate projection and `symmetric_gram`.
use crate::{Result, dot_f64, gwas, intervals::Feature, symmetric_gram};

/// Result of a gene/region rare-variant Burden or SKAT test.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SetTestResult {
    /// Number of variants retained after MAF filtering and monomorphic pruning.
    pub n_variants: usize,
    /// Primary test statistic (`t_stat` for Burden, variance-component `Q` for SKAT).
    pub stat: f64,
    /// Effect size (`beta`) for Burden; `NaN` for SKAT.
    pub beta: f64,
    /// Standard error for Burden; `NaN` for SKAT.
    pub se: f64,
    /// Two-sided Burden *t* p-value or 3-moment shifted-`χ²` SKAT p-value.
    pub p_value: f64,
}

/// Combined omnibus summary for a single gene/feature window.
#[derive(Debug, Clone, PartialEq)]
pub struct GeneTestResult {
    pub gene_id: String,
    pub contig: String,
    pub start: u64,
    pub end: u64,
    pub burden: SetTestResult,
    pub skat: SetTestResult,
    /// ACAT Cauchy omnibus p-value combining Burden and SKAT.
    pub acat_p: f64,
}

/// Regularized upper incomplete gamma function `Q(a, x) = Gamma(a, x) / Gamma(a)`
/// for `a > 0, x >= 0` (series for `x < a + 1`, Lentz continued fraction otherwise).
pub fn gammaincc(a: f64, x: f64) -> f64 {
    if !a.is_finite() || a <= 0.0 || x.is_nan() {
        return f64::NAN;
    }
    if x == f64::INFINITY {
        return 0.0;
    }
    if x <= 0.0 {
        return 1.0;
    }
    let gln = gwas::ln_gamma(a);
    const MAX_IT: usize = 2000;
    if x < a + 1.0 {
        // Series for lower regularized gamma P(a, x).
        let mut ap = a;
        let mut sum = 1.0 / a;
        let mut del = sum;
        for _ in 0..MAX_IT {
            ap += 1.0;
            del *= x / ap;
            sum += del;
            if del.abs() < sum.abs() * 1e-14 {
                break;
            }
        }
        let p = sum * (-x + a * x.ln() - gln).exp();
        (1.0 - p).clamp(0.0, 1.0)
    } else {
        // Lentz continued fraction for upper regularized gamma Q(a, x).
        const FPMIN: f64 = 1e-300;
        let mut b = x + 1.0 - a;
        let mut c = 1.0 / FPMIN;
        let mut d = 1.0 / b.max(FPMIN);
        let mut h = d;
        for i in 1..=MAX_IT {
            let fi = i as f64;
            let an = -fi * (fi - a);
            b += 2.0;
            d = an * d + b;
            if d.abs() < FPMIN {
                d = FPMIN;
            }
            c = b + an / c;
            if c.abs() < FPMIN {
                c = FPMIN;
            }
            d = 1.0 / d;
            let del = d * c;
            h *= del;
            if (del - 1.0).abs() < 1e-14 {
                break;
            }
        }
        ((-x + a * x.ln() - gln).exp() * h).clamp(0.0, 1.0)
    }
}

/// Tail probability `P(sum_i lambda_i * chi2_1 >= q)` via the 3-moment shifted central
/// `chi2` approximation (Liu et al. 2009 / Satterthwaite skewness match) computed directly
/// from the trace moments `c1 = tr(G)`, `c2 = tr(G^2)`, `c3 = tr(G^3)` of a symmetric PSD
/// kernel `G`, avoiding an `O(m^3)` eigendecomposition. Exact for both rank-1 (`chi2_1`)
/// and equal-eigenvalue (`chi2_k`) spectra.
fn weighted_chi2_from_traces(q: f64, c1: f64, c2: f64, c3: f64) -> f64 {
    if !c1.is_finite() || !c2.is_finite() || !c3.is_finite() || c1 <= 0.0 || c2 <= 0.0 || c3 <= 0.0
    {
        return f64::NAN;
    }
    if q <= 0.0 {
        return 1.0;
    }
    // Match mean, variance, and skewness using shifted central chi^2(df = c2^3 / c3^2).
    let df = (c2 * c2 * c2) / (c3 * c3);
    if !df.is_finite() || df <= 0.0 {
        return f64::NAN;
    }
    let mu_q = c1;
    let sigma_q = (2.0 * c2).sqrt();
    let mu_x = df;
    let sigma_x = (2.0 * df).sqrt();
    let x = ((q - mu_q) / sigma_q) * sigma_x + mu_x;
    if x <= 0.0 {
        1.0
    } else {
        gammaincc(0.5 * df, 0.5 * x)
    }
}

/// Compute `weighted_chi2_from_traces` for a symmetric PSD matrix `gram` (`d x d`).
/// Uses a zero-allocation loop for small `d <= 16` and reuses `symmetric_gram`
/// (BLIS `6x6` NEON / tiled parallel) for `G^2` when `d > 16`.
fn weighted_chi2_pvalue_from_gram(q: f64, gram: &mut [f64], d: usize) -> f64 {
    let mut tr1 = 0.0f64;
    let mut max_diag = 0.0f64;
    for i in 0..d {
        let diag = gram[i * d + i];
        if diag > 0.0 && diag.is_finite() {
            tr1 += diag;
            if diag > max_diag {
                max_diag = diag;
            }
        }
    }
    if max_diag <= 0.0 {
        return f64::NAN;
    }
    if q <= 0.0 {
        return 1.0;
    }

    // Rescale G in-place only when diagonal magnitude could overflow/underflow G^2 or G^3.
    let (qs, c1, inv_c2, inv_c3) = if !(1e-40..=1e40).contains(&max_diag) {
        let inv = 1.0 / max_diag;
        for v in gram.iter_mut() {
            *v *= inv;
        }
        (q * inv, tr1 * inv, 1.0f64, 1.0f64)
    } else {
        let inv = 1.0 / max_diag;
        let inv2 = inv * inv;
        (q * inv, tr1 * inv, inv2, inv2 * inv)
    };

    let (tr2, tr3) = if d <= 16 {
        let mut t2 = 0.0f64;
        let mut t3 = 0.0f64;
        for i in 0..d {
            let row_i = &gram[i * d..(i + 1) * d];
            let gii = row_i[i];
            let diag2 = dot_f64(row_i, row_i);
            t2 += diag2;
            t3 += gii * diag2;
            for j in (i + 1)..d {
                let row_j = &gram[j * d..(j + 1) * d];
                t3 += 2.0 * row_i[j] * dot_f64(row_i, row_j);
            }
        }
        (t2, t3)
    } else {
        let g2 = symmetric_gram(gram, d, d, 1.0);
        let mut t2 = 0.0f64;
        for i in 0..d {
            t2 += g2[i * d + i];
        }
        let t3 = dot_f64(gram, &g2);
        (t2, t3)
    };

    weighted_chi2_from_traces(qs, c1, tr2 * inv_c2, tr3 * inv_c3)
}

/// Cache-friendly blocked transpose of row-major `src` (`n_rows x n_cols`) into `(n_cols x n_rows)`.
///
/// Uses NEON `4x8` / `4x4` `vzip1q_f64` + `vzip2q_f64` micro-tiles on `aarch64`
/// (discovered with `ideavolve`, task `rare_transpose_blocked`, 4.58x holdout).
fn transpose_blocked(src: &[f64], n_rows: usize, n_cols: usize) -> Vec<f64> {
    let len = n_rows
        .checked_mul(n_cols)
        .expect("matrix dimensions overflow");
    assert_eq!(src.len(), len, "transpose_blocked input length mismatch");
    if len == 0 {
        return Vec::new();
    }

    let mut dst = Vec::<f64>::with_capacity(len);
    let out = dst.as_mut_ptr();

    #[cfg(target_arch = "aarch64")]
    // SAFETY: `src.len() == len == n_rows * n_cols` and `dst` has capacity `len`;
    // every element `(r, c)` in `0..n_rows x 0..n_cols` is written once before `set_len`.
    unsafe {
        use core::arch::aarch64::*;
        const BLOCK: usize = 64;

        #[inline(always)]
        unsafe fn transpose4x8(
            src: *const f64,
            out: *mut f64,
            n_rows: usize,
            n_cols: usize,
            r: usize,
            c: usize,
        ) {
            // SAFETY: caller guarantees `r + 4 <= n_rows` and `c + 8 <= n_cols`.
            unsafe {
                let s0 = src.add(r * n_cols + c);
                let s1 = s0.add(n_cols);
                let s2 = s1.add(n_cols);
                let s3 = s2.add(n_cols);
                let a0 = vld1q_f64(s0);
                let a1 = vld1q_f64(s1);
                let a2 = vld1q_f64(s2);
                let a3 = vld1q_f64(s3);
                let b0 = vld1q_f64(s0.add(2));
                let b1 = vld1q_f64(s1.add(2));
                let b2 = vld1q_f64(s2.add(2));
                let b3 = vld1q_f64(s3.add(2));
                let e0 = vld1q_f64(s0.add(4));
                let e1 = vld1q_f64(s1.add(4));
                let e2 = vld1q_f64(s2.add(4));
                let e3 = vld1q_f64(s3.add(4));
                let f0 = vld1q_f64(s0.add(6));
                let f1 = vld1q_f64(s1.add(6));
                let f2 = vld1q_f64(s2.add(6));
                let f3 = vld1q_f64(s3.add(6));
                let d0 = out.add(c * n_rows + r);
                let d1 = d0.add(n_rows);
                let d2 = d1.add(n_rows);
                let d3 = d2.add(n_rows);
                let d4 = d3.add(n_rows);
                let d5 = d4.add(n_rows);
                let d6 = d5.add(n_rows);
                let d7 = d6.add(n_rows);
                vst1q_f64(d0, vzip1q_f64(a0, a1));
                vst1q_f64(d0.add(2), vzip1q_f64(a2, a3));
                vst1q_f64(d1, vzip2q_f64(a0, a1));
                vst1q_f64(d1.add(2), vzip2q_f64(a2, a3));
                vst1q_f64(d2, vzip1q_f64(b0, b1));
                vst1q_f64(d2.add(2), vzip1q_f64(b2, b3));
                vst1q_f64(d3, vzip2q_f64(b0, b1));
                vst1q_f64(d3.add(2), vzip2q_f64(b2, b3));
                vst1q_f64(d4, vzip1q_f64(e0, e1));
                vst1q_f64(d4.add(2), vzip1q_f64(e2, e3));
                vst1q_f64(d5, vzip2q_f64(e0, e1));
                vst1q_f64(d5.add(2), vzip2q_f64(e2, e3));
                vst1q_f64(d6, vzip1q_f64(f0, f1));
                vst1q_f64(d6.add(2), vzip1q_f64(f2, f3));
                vst1q_f64(d7, vzip2q_f64(f0, f1));
                vst1q_f64(d7.add(2), vzip2q_f64(f2, f3));
            }
        }

        let full_rows = n_rows & !3usize;
        let full_cols = n_cols & !3usize;
        let mut cb = 0usize;
        while cb < full_cols {
            let c_end = cb.saturating_add(BLOCK).min(full_cols);
            let mut rb = 0usize;
            while rb < full_rows {
                let r_end = rb.saturating_add(BLOCK).min(full_rows);
                let mut c = cb;
                while c + 8 <= c_end {
                    let mut r = rb;
                    while r < r_end {
                        transpose4x8(src.as_ptr(), out, n_rows, n_cols, r, c);
                        r += 4;
                    }
                    c += 8;
                }
                while c < c_end {
                    let mut r = rb;
                    while r < r_end {
                        let s0 = src.as_ptr().add(r * n_cols + c);
                        let s1 = s0.add(n_cols);
                        let s2 = s1.add(n_cols);
                        let s3 = s2.add(n_cols);
                        let a0 = vld1q_f64(s0);
                        let a1 = vld1q_f64(s1);
                        let a2 = vld1q_f64(s2);
                        let a3 = vld1q_f64(s3);
                        let b0 = vld1q_f64(s0.add(2));
                        let b1 = vld1q_f64(s1.add(2));
                        let b2 = vld1q_f64(s2.add(2));
                        let b3 = vld1q_f64(s3.add(2));
                        let d0 = out.add(c * n_rows + r);
                        let d1 = d0.add(n_rows);
                        let d2 = d1.add(n_rows);
                        let d3 = d2.add(n_rows);
                        vst1q_f64(d0, vzip1q_f64(a0, a1));
                        vst1q_f64(d0.add(2), vzip1q_f64(a2, a3));
                        vst1q_f64(d1, vzip2q_f64(a0, a1));
                        vst1q_f64(d1.add(2), vzip2q_f64(a2, a3));
                        vst1q_f64(d2, vzip1q_f64(b0, b1));
                        vst1q_f64(d2.add(2), vzip1q_f64(b2, b3));
                        vst1q_f64(d3, vzip2q_f64(b0, b1));
                        vst1q_f64(d3.add(2), vzip2q_f64(b2, b3));
                        r += 4;
                    }
                    c += 4;
                }
                rb = r_end;
            }
            cb = c_end;
        }
        for r in 0..full_rows {
            for c in full_cols..n_cols {
                *out.add(c * n_rows + r) = *src.as_ptr().add(r * n_cols + c);
            }
        }
        for r in full_rows..n_rows {
            for c in 0..n_cols {
                *out.add(c * n_rows + r) = *src.as_ptr().add(r * n_cols + c);
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            #[target_feature(enable = "avx2")]
            unsafe fn transpose_f64_avx2(
                src: *const f64,
                out: *mut f64,
                n_rows: usize,
                n_cols: usize,
            ) {
                use core::arch::x86_64::*;
                const BLOCK: usize = 64;
                let full_rows = n_rows & !3usize;
                let full_cols = n_cols & !3usize;
                // SAFETY: caller guarantees `avx2` support and `src`/`out` hold `n_rows * n_cols` `f64`.
                unsafe {
                    let mut cb = 0usize;
                    while cb < full_cols {
                        let c_end = cb.saturating_add(BLOCK).min(full_cols);
                        let mut rb = 0usize;
                        while rb < full_rows {
                            let r_end = rb.saturating_add(BLOCK).min(full_rows);
                            let mut c = cb;
                            while c < c_end {
                                let mut r = rb;
                                while r < r_end {
                                    let s0 = src.add(r * n_cols + c);
                                    let a0 = _mm256_loadu_pd(s0);
                                    let a1 = _mm256_loadu_pd(s0.add(n_cols));
                                    let a2 = _mm256_loadu_pd(s0.add(2 * n_cols));
                                    let a3 = _mm256_loadu_pd(s0.add(3 * n_cols));
                                    let t0 = _mm256_unpacklo_pd(a0, a1);
                                    let t1 = _mm256_unpackhi_pd(a0, a1);
                                    let t2 = _mm256_unpacklo_pd(a2, a3);
                                    let t3 = _mm256_unpackhi_pd(a2, a3);
                                    let d0 = out.add(c * n_rows + r);
                                    _mm256_storeu_pd(d0, _mm256_permute2f128_pd::<0x20>(t0, t2));
                                    _mm256_storeu_pd(
                                        d0.add(n_rows),
                                        _mm256_permute2f128_pd::<0x20>(t1, t3),
                                    );
                                    _mm256_storeu_pd(
                                        d0.add(2 * n_rows),
                                        _mm256_permute2f128_pd::<0x31>(t0, t2),
                                    );
                                    _mm256_storeu_pd(
                                        d0.add(3 * n_rows),
                                        _mm256_permute2f128_pd::<0x31>(t1, t3),
                                    );
                                    r += 4;
                                }
                                c += 4;
                            }
                            rb = r_end;
                        }
                        cb = c_end;
                    }
                    for r in 0..full_rows {
                        for c in full_cols..n_cols {
                            *out.add(c * n_rows + r) = *src.add(r * n_cols + c);
                        }
                    }
                    for r in full_rows..n_rows {
                        for c in 0..n_cols {
                            *out.add(c * n_rows + r) = *src.add(r * n_cols + c);
                        }
                    }
                }
            }
            // SAFETY: runtime-verified `avx2` support; `src.len() == len == n_rows * n_cols`.
            unsafe {
                transpose_f64_avx2(src.as_ptr(), out, n_rows, n_cols);
            }
        } else {
            for r in 0..n_rows {
                for c in 0..n_cols {
                    // SAFETY: `r < n_rows`, `c < n_cols`, and `src.len() == len`.
                    unsafe {
                        *out.add(c * n_rows + r) = *src.as_ptr().add(r * n_cols + c);
                    }
                }
            }
        }
    }

    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        for r in 0..n_rows {
            for c in 0..n_cols {
                // SAFETY: `r < n_rows`, `c < n_cols`, and `src.len() == len`.
                unsafe {
                    *out.add(c * n_rows + r) = *src.as_ptr().add(r * n_cols + c);
                }
            }
        }
    }

    // SAFETY: all `len` elements are initialized above.
    unsafe {
        dst.set_len(len);
    }
    dst
}

/// Compute the 3-moment shifted-`χ²` SKAT p-value directly from row-major `Z` (`kept x n_samples`),
/// automatically picking the smaller of `Z Z^T` (`kept x kept`) and `Z^T Z` (`n_samples x n_samples`)
/// and using closed forms for `kept <= 2`.
fn weighted_chi2_pvalue_from_z(q: f64, z: &[f64], kept: usize, n_samples: usize) -> f64 {
    if kept == 1 {
        let lam = dot_f64(z, z);
        if lam <= 0.0 || !lam.is_finite() {
            return f64::NAN;
        }
        if q <= 0.0 {
            return 1.0;
        }
        return gammaincc(0.5, 0.5 * (q / lam));
    }
    if kept == 2 {
        let r0 = &z[..n_samples];
        let r1 = &z[n_samples..2 * n_samples];
        let a = dot_f64(r0, r0);
        let b = dot_f64(r0, r1);
        let c = dot_f64(r1, r1);
        let max_diag = a.max(c);
        if max_diag <= 0.0 || !max_diag.is_finite() {
            return f64::NAN;
        }
        if q <= 0.0 {
            return 1.0;
        }
        let inv = 1.0 / max_diag;
        let (a, b, c, qs) = (a * inv, b * inv, c * inv, q * inv);
        let a2 = a * a + b * b;
        let b2 = a * b + b * c;
        let c2 = b * b + c * c;
        return weighted_chi2_from_traces(qs, a + c, a2 + c2, a * a2 + 2.0 * b * b2 + c * c2);
    }
    if kept <= n_samples {
        let mut gram = symmetric_gram(z, kept, n_samples, 1.0);
        weighted_chi2_pvalue_from_gram(q, &mut gram, kept)
    } else {
        let zt = transpose_blocked(z, kept, n_samples);
        let mut gram = symmetric_gram(&zt, n_samples, kept, 1.0);
        weighted_chi2_pvalue_from_gram(q, &mut gram, n_samples)
    }
}

/// Wu et al. (2011) `Beta(a, b)` MAF density weights (`Beta(1, 25)` is the standard SKAT default).
/// Computed in log space for general `(a, b)`, with NEON polynomial fast paths for
/// `Beta(1, 25)`, `Beta(0.5, 25)`, and `Beta(2, 3)` on `aarch64` (discovered with
/// `ideavolve`, task `rare_beta_maf_weights`, 23.46x holdout).
pub fn beta_maf_weights(af: &[f64], a: f64, b: f64) -> Vec<f64> {
    if !a.is_finite() || !b.is_finite() || a <= 0.0 || b <= 0.0 {
        return vec![f64::NAN; af.len()];
    }
    let log_norm = -gwas::ln_gamma(a) - gwas::ln_gamma(b) + gwas::ln_gamma(a + b);

    let mode = if a == 1.0 && b == 25.0 {
        Some(0u8)
    } else if a == 0.5 && b == 25.0 {
        Some(1u8)
    } else if a == 2.0 && b == 3.0 {
        Some(2u8)
    } else {
        None
    };

    if let Some(mode) = mode {
        #[inline]
        fn pow24(x: f64) -> f64 {
            let x2 = x * x;
            let x4 = x2 * x2;
            let x8 = x4 * x4;
            let x16 = x8 * x8;
            x16 * x8
        }
        #[inline]
        fn special_scalar(f: f64, scale: f64, mode: u8) -> f64 {
            if !f.is_finite() {
                return 0.0;
            }
            let maf = f.min(1.0 - f).clamp(0.0, 0.5);
            match mode {
                0 => scale * pow24(1.0 - maf),
                1 => {
                    if maf == 0.0 {
                        f64::INFINITY
                    } else {
                        scale * maf.sqrt().recip() * pow24(1.0 - maf)
                    }
                }
                _ => {
                    let one_minus_maf = 1.0 - maf;
                    scale * maf * one_minus_maf * one_minus_maf
                }
            }
        }

        let scale = log_norm.exp();
        let mut out = Vec::<f64>::with_capacity(af.len());
        let out_ptr = out.as_mut_ptr();

        #[cfg(target_arch = "aarch64")]
        let written = {
            use core::arch::aarch64::*;
            #[inline(always)]
            unsafe fn pair<const MODE: u8>(
                src: *const f64,
                dst: *mut f64,
                one: float64x2_t,
                half: float64x2_t,
                zero: float64x2_t,
                max_finite: float64x2_t,
                scale_v: float64x2_t,
            ) {
                // SAFETY: caller guarantees 2 `f64` readable at `src` and writable at `dst`.
                unsafe {
                    let f = vld1q_f64(src);
                    let finite = vcleq_f64(vabsq_f64(f), max_finite);
                    let maf = vmaxq_f64(zero, vminq_f64(half, vminq_f64(f, vsubq_f64(one, f))));
                    let omm = vsubq_f64(one, maf);
                    let res = if MODE == 0 {
                        let x2 = vmulq_f64(omm, omm);
                        let x4 = vmulq_f64(x2, x2);
                        let x8 = vmulq_f64(x4, x4);
                        vmulq_f64(scale_v, vmulq_f64(vmulq_f64(x8, x8), x8))
                    } else if MODE == 1 {
                        let x2 = vmulq_f64(omm, omm);
                        let x4 = vmulq_f64(x2, x2);
                        let x8 = vmulq_f64(x4, x4);
                        let p24 = vmulq_f64(vmulq_f64(x8, x8), x8);
                        vmulq_f64(vmulq_f64(scale_v, vdivq_f64(one, vsqrtq_f64(maf))), p24)
                    } else {
                        vmulq_f64(scale_v, vmulq_f64(vmulq_f64(maf, omm), omm))
                    };
                    vst1q_f64(dst, vbslq_f64(finite, res, zero));
                }
            }
            #[inline]
            fn run_mode<const MODE: u8>(af: &[f64], dst: *mut f64, scale: f64) -> usize {
                let len = af.len();
                let mut i = 0usize;
                // SAFETY: pure NEON register initialization and in-bounds loops.
                unsafe {
                    let (one, half, zero, max_f, scale_v) = (
                        vdupq_n_f64(1.0),
                        vdupq_n_f64(0.5),
                        vdupq_n_f64(0.0),
                        vdupq_n_f64(f64::MAX),
                        vdupq_n_f64(scale),
                    );
                    let src = af.as_ptr();
                    while len - i >= 8 {
                        pair::<MODE>(src.add(i), dst.add(i), one, half, zero, max_f, scale_v);
                        pair::<MODE>(
                            src.add(i + 2),
                            dst.add(i + 2),
                            one,
                            half,
                            zero,
                            max_f,
                            scale_v,
                        );
                        pair::<MODE>(
                            src.add(i + 4),
                            dst.add(i + 4),
                            one,
                            half,
                            zero,
                            max_f,
                            scale_v,
                        );
                        pair::<MODE>(
                            src.add(i + 6),
                            dst.add(i + 6),
                            one,
                            half,
                            zero,
                            max_f,
                            scale_v,
                        );
                        i += 8;
                    }
                    while len - i >= 2 {
                        pair::<MODE>(src.add(i), dst.add(i), one, half, zero, max_f, scale_v);
                        i += 2;
                    }
                }
                i
            }
            match mode {
                0 => run_mode::<0>(af, out_ptr, scale),
                1 => run_mode::<1>(af, out_ptr, scale),
                _ => run_mode::<2>(af, out_ptr, scale),
            }
        };

        #[cfg(target_arch = "x86_64")]
        let written = if std::arch::is_x86_feature_detected!("avx2") {
            #[target_feature(enable = "avx2")]
            unsafe fn run_mode_avx2<const MODE: u8>(
                af: &[f64],
                dst: *mut f64,
                scale: f64,
            ) -> usize {
                use core::arch::x86_64::*;
                let len = af.len();
                let mut i = 0usize;
                let one = _mm256_set1_pd(1.0);
                let half = _mm256_set1_pd(0.5);
                let zero = _mm256_setzero_pd();
                let max_f = _mm256_set1_pd(f64::MAX);
                let abs_mask = _mm256_castsi256_pd(_mm256_set1_epi64x(0x7fff_ffff_ffff_ffff));
                let scale_v = _mm256_set1_pd(scale);
                let src = af.as_ptr();
                while len - i >= 4 {
                    // SAFETY: `len - i >= 4`.
                    unsafe {
                        let f = _mm256_loadu_pd(src.add(i));
                        let finite = _mm256_cmp_pd::<_CMP_LE_OQ>(_mm256_and_pd(f, abs_mask), max_f);
                        // Put `zero` second so x86 `VMAXPD(-0.0, +0.0)` returns `+0.0`.
                        let maf = _mm256_max_pd(
                            _mm256_min_pd(half, _mm256_min_pd(f, _mm256_sub_pd(one, f))),
                            zero,
                        );
                        let omm = _mm256_sub_pd(one, maf);
                        let res = if MODE == 0 {
                            let x2 = _mm256_mul_pd(omm, omm);
                            let x4 = _mm256_mul_pd(x2, x2);
                            let x8 = _mm256_mul_pd(x4, x4);
                            _mm256_mul_pd(scale_v, _mm256_mul_pd(_mm256_mul_pd(x8, x8), x8))
                        } else if MODE == 1 {
                            let x2 = _mm256_mul_pd(omm, omm);
                            let x4 = _mm256_mul_pd(x2, x2);
                            let x8 = _mm256_mul_pd(x4, x4);
                            let p24 = _mm256_mul_pd(_mm256_mul_pd(x8, x8), x8);
                            _mm256_mul_pd(
                                _mm256_mul_pd(scale_v, _mm256_div_pd(one, _mm256_sqrt_pd(maf))),
                                p24,
                            )
                        } else {
                            _mm256_mul_pd(scale_v, _mm256_mul_pd(_mm256_mul_pd(maf, omm), omm))
                        };
                        _mm256_storeu_pd(dst.add(i), _mm256_and_pd(res, finite));
                    }
                    i += 4;
                }
                i
            }
            // SAFETY: runtime-verified `avx2` support above.
            match mode {
                0 => unsafe { run_mode_avx2::<0>(af, out_ptr, scale) },
                1 => unsafe { run_mode_avx2::<1>(af, out_ptr, scale) },
                _ => unsafe { run_mode_avx2::<2>(af, out_ptr, scale) },
            }
        } else {
            0usize
        };

        #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
        let written = 0usize;

        for (i, &f) in af.iter().enumerate().skip(written) {
            // SAFETY: `i < af.len() == out.capacity()`.
            unsafe {
                out_ptr.add(i).write(special_scalar(f, scale, mode));
            }
        }
        // SAFETY: all `af.len()` elements are initialized above.
        unsafe {
            out.set_len(af.len());
        }
        return out;
    }

    af.iter()
        .map(|&f| {
            if !f.is_finite() {
                return 0.0;
            }
            let maf = f.min(1.0 - f).clamp(0.0, 0.5);
            let t1 = if a == 1.0 {
                0.0
            } else if maf == 0.0 {
                return if a < 1.0 { f64::INFINITY } else { 0.0 };
            } else {
                (a - 1.0) * maf.ln()
            };
            let t2 = if b == 1.0 {
                0.0
            } else {
                (b - 1.0) * (1.0 - maf).ln()
            };
            (log_norm + t1 + t2).exp()
        })
        .collect()
}

/// **ACAT** (Aggregated Cauchy Association Test, Liu & Xie 2020) omnibus p-value combiner.
/// Uses the exact asymptotic tail `1 / (π * p)` when `p < 1e-15` to avoid `tan` loss of precision.
pub fn acat_combine(p_values: &[f64], weights: Option<&[f64]>) -> Result<f64> {
    if p_values.is_empty() {
        return Err("acat_combine requires at least one p-value".into());
    }
    if let Some(w) = weights
        && w.len() != p_values.len()
    {
        return Err("ACAT weights length must match p_values".into());
    }
    let mut t_stat = 0.0f64;
    let mut w_sum = 0.0f64;
    let mut has_zero = false;
    let mut n_valid = 0usize;
    let mut n_ones = 0usize;
    for (i, &p) in p_values.iter().enumerate() {
        if !p.is_finite() || !(0.0..=1.0).contains(&p) {
            continue;
        }
        let w = weights.map(|ws| ws[i]).unwrap_or(1.0);
        if !w.is_finite() || w <= 0.0 {
            continue;
        }
        n_valid += 1;
        if p == 0.0 {
            has_zero = true;
            continue;
        }
        if p == 1.0 {
            n_ones += 1;
            continue;
        }
        let cauchy = if p < 1e-15 {
            1.0 / (std::f64::consts::PI * p)
        } else if p < 0.25 {
            // tan((0.5 - p) * pi) = cot(p * pi) = 1 / tan(p * pi), avoiding `0.5 - p` loss.
            1.0 / (std::f64::consts::PI * p).tan()
        } else {
            ((0.5 - p) * std::f64::consts::PI).tan()
        };
        t_stat += w * cauchy;
        w_sum += w;
    }
    if has_zero {
        return Ok(0.0);
    }
    if n_valid == 0 {
        return Ok(f64::NAN);
    }
    if n_ones == n_valid {
        return Ok(1.0);
    }
    // Match R `ACAT` package behavior: cap exact `1.0` to `1 - 1 / n_valid` so a single
    // null test (e.g. Burden beta == 0) cannot destroy a significant paired test.
    if n_ones > 0 {
        let p_cap = (1.0 - 1.0 / (n_valid as f64)).clamp(0.5, 1.0 - 1e-15);
        let c_cap = ((0.5 - p_cap) * std::f64::consts::PI).tan();
        for (i, &p) in p_values.iter().enumerate() {
            if p == 1.0 {
                let w = weights.map(|ws| ws[i]).unwrap_or(1.0);
                if w.is_finite() && w > 0.0 {
                    t_stat += w * c_cap;
                    w_sum += w;
                }
            }
        }
    }
    if w_sum <= 0.0 {
        return Ok(f64::NAN);
    }
    let t = t_stat / w_sum;
    // Avoid catastrophic cancellation in `0.5 - atan(t) / pi` for large positive `t`.
    let p_out = if t > 1e15 {
        1.0 / (std::f64::consts::PI * t)
    } else if t > 1.0 {
        (1.0 / t).atan() / std::f64::consts::PI
    } else if t < -1e15 {
        1.0 - 1.0 / (std::f64::consts::PI * -t)
    } else {
        0.5 - t.atan() / std::f64::consts::PI
    };
    Ok(p_out.clamp(0.0, 1.0))
}

/// Prepare rare-variant matrix `Z` (`n_variants_kept x n_samples`, row-major): mean-imputed,
/// filtered by `maf <= maf_max`, monomorphic sites dropped, covariate-residualised, and scaled
/// by `weights`.
fn build_rare_z(
    dosages: &[i8],
    n_variants: usize,
    n_samples: usize,
    q_cols: &[Vec<f64>],
    weights: Option<&[f64]>,
    maf_max: f64,
) -> Result<(Vec<f64>, usize)> {
    let expected = n_variants
        .checked_mul(n_samples)
        .ok_or("dosage matrix shape overflow")?;
    if dosages.len() != expected {
        return Err("invalid dosage matrix shape".into());
    }
    if let Some(w) = weights
        && w.len() != n_variants
    {
        return Err("weights length must match n_variants".into());
    }
    if !maf_max.is_finite() || maf_max < 0.0 {
        return Err("maf_max must be finite and non-negative".into());
    }
    let mut z = if expected <= 8 * 1024 * 1024 {
        Vec::with_capacity(expected)
    } else {
        Vec::new()
    };
    let mut kept = 0usize;
    let mut buf = vec![0.0f64; n_samples];
    let n_q = q_cols.len();

    for v in 0..n_variants {
        let row = &dosages[v * n_samples..(v + 1) * n_samples];
        let mut called = 0u64;
        let mut sum = 0i64;
        let mut min_g = i8::MAX;
        let mut max_g = i8::MIN;
        for &g in row {
            if g > 2 {
                return Err("rare-variant tests expect diploid dosages in 0, 1, 2, or <0".into());
            }
            if g >= 0 {
                called += 1;
                sum += i64::from(g);
                min_g = min_g.min(g);
                max_g = max_g.max(g);
            }
        }
        if called == 0 || min_g == max_g {
            continue;
        }
        let mean = sum as f64 / called as f64;
        let af = 0.5 * mean;
        let maf = af.min(1.0 - af);
        if maf > maf_max {
            continue;
        }
        let w = match weights {
            Some(ws) => ws[v],
            // Exact Beta(1, 25) density: 25 * (1 - maf)^24.
            None => 25.0 * (1.0 - maf).powi(24),
        };
        if !w.is_finite() || w == 0.0 {
            continue;
        }
        // Flip high-AF rare-REF variants to minor-allele polarity so Burden aggregates consistently.
        let flip = af > 0.5;
        let has_missing = called != n_samples as u64;
        if !has_missing && !flip {
            for (dst, &g) in buf.iter_mut().zip(row) {
                *dst = g as f64;
            }
        } else {
            let fill = if flip { 2.0 - mean } else { mean };
            for (dst, &g) in buf.iter_mut().zip(row) {
                *dst = if g < 0 {
                    fill
                } else if flip {
                    2.0 - g as f64
                } else {
                    g as f64
                };
            }
        }
        let norm_sq = if n_q == 0 {
            dot_f64(&buf, &buf)
        } else {
            for q in &q_cols[..n_q - 1] {
                let proj = dot_f64(q, &buf);
                for (bi, &qi) in buf.iter_mut().zip(q) {
                    *bi -= proj * qi;
                }
            }
            let q_last = &q_cols[n_q - 1];
            let proj = dot_f64(q_last, &buf);
            let mut ss = 0.0f64;
            for (bi, &qi) in buf.iter_mut().zip(q_last) {
                let v = *bi - proj * qi;
                *bi = v;
                ss += v * v;
            }
            ss
        };
        if norm_sq <= 1e-12 {
            continue;
        }
        let start = z.len();
        z.resize(start + n_samples, 0.0);
        for (dst, &x) in z[start..start + n_samples].iter_mut().zip(&buf) {
            *dst = x * w;
        }
        kept += 1;
    }
    Ok((z, kept))
}

fn project_y(y: &[f64], q_cols: &[Vec<f64>]) -> (Vec<f64>, f64) {
    let mut yp = y.to_vec();
    for q in q_cols {
        let proj = dot_f64(q, &yp);
        for (yi, &qi) in yp.iter_mut().zip(q) {
            *yi -= proj * qi;
        }
    }
    let ss = dot_f64(&yp, &yp);
    (yp, ss)
}

/// Weighted rare-variant **Burden** test (`S_i = sum_j w_j * g_ij`) adjusted for covariates
/// via exact FWL regression (defaults to `Beta(1, 25)` weights when `weights` is `None`).
#[allow(clippy::too_many_arguments)]
pub fn burden_test(
    dosages: &[i8],
    n_variants: usize,
    n_samples: usize,
    y: &[f64],
    covars: Option<&[f64]>,
    n_cov: usize,
    weights: Option<&[f64]>,
    maf_max: f64,
) -> Result<SetTestResult> {
    if y.len() != n_samples || y.iter().any(|x| !x.is_finite()) {
        return Err("y must be finite and match n_samples".into());
    }
    let q_cols = gwas::orthonormalize_covars(covars, n_samples, n_cov)?;
    let rank = q_cols.len();
    if n_samples <= rank + 1 {
        return Err("insufficient samples for burden test degrees of freedom".into());
    }
    let (z, kept) = build_rare_z(dosages, n_variants, n_samples, &q_cols, weights, maf_max)?;
    if kept == 0 {
        return Ok(SetTestResult {
            n_variants: 0,
            stat: f64::NAN,
            beta: f64::NAN,
            se: f64::NAN,
            p_value: f64::NAN,
        });
    }
    let mut burden_col = vec![0.0f64; n_samples];
    for row in z.chunks_exact(n_samples) {
        for (b, &x) in burden_col.iter_mut().zip(row) {
            *b += x;
        }
    }
    let (y_perp, y_ss) = project_y(y, &q_cols);
    let b_ss = dot_f64(&burden_col, &burden_col);
    if b_ss <= 1e-12 {
        return Ok(SetTestResult {
            n_variants: kept,
            stat: f64::NAN,
            beta: f64::NAN,
            se: f64::NAN,
            p_value: f64::NAN,
        });
    }
    let df = (n_samples - rank - 1) as f64;
    let bty = dot_f64(&burden_col, &y_perp);
    let beta = bty / b_ss;
    let rss = (y_ss - beta * bty).max(0.0);
    let se = (rss / (df * b_ss)).sqrt();
    let (tstat, pval) = if se > 0.0 {
        let t = beta / se;
        (t, gwas::t_pvalue_two_sided(t, df))
    } else if beta == 0.0 {
        (f64::NAN, f64::NAN)
    } else {
        (f64::INFINITY * beta.signum(), 0.0)
    };
    Ok(SetTestResult {
        n_variants: kept,
        stat: tstat,
        beta,
        se,
        p_value: pval,
    })
}

/// **SKAT** continuous-trait variance-component score test (Wu et al. 2011, *AJHG*).
///
/// Computes `Q = ||Z^T y_perp||² / sigma²_0` and the 3-moment shifted-`χ²` p-value
/// directly from the trace moments of the smaller of `Z Z^T` and `Z^T Z` (reusing
/// [`symmetric_gram`], exact for rank-1 and equal-eigenvalue sets).
#[allow(clippy::too_many_arguments)]
pub fn skat_test(
    dosages: &[i8],
    n_variants: usize,
    n_samples: usize,
    y: &[f64],
    covars: Option<&[f64]>,
    n_cov: usize,
    weights: Option<&[f64]>,
    maf_max: f64,
) -> Result<SetTestResult> {
    if y.len() != n_samples || y.iter().any(|x| !x.is_finite()) {
        return Err("y must be finite and match n_samples".into());
    }
    let q_cols = gwas::orthonormalize_covars(covars, n_samples, n_cov)?;
    let rank = q_cols.len();
    if n_samples <= rank {
        return Err("insufficient samples for SKAT null model".into());
    }
    let (z, kept) = build_rare_z(dosages, n_variants, n_samples, &q_cols, weights, maf_max)?;
    if kept == 0 {
        return Ok(SetTestResult {
            n_variants: 0,
            stat: f64::NAN,
            beta: f64::NAN,
            se: f64::NAN,
            p_value: f64::NAN,
        });
    }
    let (y_perp, y_ss) = project_y(y, &q_cols);
    let sigma2 = y_ss / (n_samples - rank) as f64;
    if sigma2 <= 0.0 {
        return Ok(SetTestResult {
            n_variants: kept,
            stat: 0.0,
            beta: f64::NAN,
            se: f64::NAN,
            p_value: f64::NAN,
        });
    }
    let mut score_sq = 0.0f64;
    for row in z.chunks_exact(n_samples) {
        let s = dot_f64(row, &y_perp);
        score_sq += s * s;
    }
    let q_stat = score_sq / sigma2;
    let pval = weighted_chi2_pvalue_from_z(q_stat, &z, kept, n_samples);
    Ok(SetTestResult {
        n_variants: kept,
        stat: q_stat,
        beta: f64::NAN,
        se: f64::NAN,
        p_value: pval,
    })
}

/// Run Burden, SKAT, and ACAT omnibus tests for every GFF3/GTF [`Feature`] on `contig`.
#[allow(clippy::too_many_arguments)]
pub fn scan_genes(
    dosages: &[i8],
    positions: &[u64],
    n_samples: usize,
    contig: &str,
    features: &[Feature],
    y: &[f64],
    covars: Option<&[f64]>,
    n_cov: usize,
    maf_max: f64,
) -> Result<Vec<GeneTestResult>> {
    let nv = positions.len();
    if dosages.len() != nv.checked_mul(n_samples).ok_or("shape overflow")? {
        return Err("invalid dosage matrix shape".into());
    }
    if positions.windows(2).any(|w| w[1] < w[0]) {
        return Err("positions must be sorted ascending".into());
    }
    if y.len() != n_samples || y.iter().any(|x| !x.is_finite()) {
        return Err("y must be finite and match n_samples".into());
    }
    if !maf_max.is_finite() || maf_max < 0.0 {
        return Err("maf_max must be finite and non-negative".into());
    }
    let q_cols = gwas::orthonormalize_covars(covars, n_samples, n_cov)?;
    let rank = q_cols.len();
    if n_samples <= rank + 1 {
        return Err("insufficient samples for gene-level tests".into());
    }
    let (y_perp, y_ss) = project_y(y, &q_cols);
    let df_burden = (n_samples - rank - 1) as f64;
    let sigma2_skat = y_ss / (n_samples - rank) as f64;

    let eval_feat = |feat: &Feature| -> Result<Option<GeneTestResult>> {
        if feat.contig != contig {
            return Ok(None);
        }
        let s = positions.partition_point(|&p| p < feat.start);
        let e = positions.partition_point(|&p| p <= feat.end);
        if e <= s {
            return Ok(None);
        }
        let sub_g = &dosages[s * n_samples..e * n_samples];
        let sub_m = e - s;
        let (z, kept) = build_rare_z(sub_g, sub_m, n_samples, &q_cols, None, maf_max)?;
        if kept == 0 {
            return Ok(None);
        }
        // Burden from shared `z`
        let mut burden_col = vec![0.0f64; n_samples];
        for row in z.chunks_exact(n_samples) {
            for (b, &x) in burden_col.iter_mut().zip(row) {
                *b += x;
            }
        }
        let b_ss = dot_f64(&burden_col, &burden_col);
        let burden = if b_ss <= 1e-12 {
            SetTestResult {
                n_variants: kept,
                stat: f64::NAN,
                beta: f64::NAN,
                se: f64::NAN,
                p_value: f64::NAN,
            }
        } else {
            let bty = dot_f64(&burden_col, &y_perp);
            let beta = bty / b_ss;
            let rss = (y_ss - beta * bty).max(0.0);
            let se = (rss / (df_burden * b_ss)).sqrt();
            let (tstat, pval) = if se > 0.0 {
                let t = beta / se;
                (t, gwas::t_pvalue_two_sided(t, df_burden))
            } else if beta == 0.0 {
                (f64::NAN, f64::NAN)
            } else {
                (f64::INFINITY * beta.signum(), 0.0)
            };
            SetTestResult {
                n_variants: kept,
                stat: tstat,
                beta,
                se,
                p_value: pval,
            }
        };
        // SKAT from shared `z` via Satterthwaite/trace-moment chi-squared approximation.
        let skat = if sigma2_skat <= 0.0 {
            SetTestResult {
                n_variants: kept,
                stat: 0.0,
                beta: f64::NAN,
                se: f64::NAN,
                p_value: f64::NAN,
            }
        } else {
            let mut score_sq = 0.0f64;
            for row in z.chunks_exact(n_samples) {
                let sc = dot_f64(row, &y_perp);
                score_sq += sc * sc;
            }
            let q_stat = score_sq / sigma2_skat;
            let pval = weighted_chi2_pvalue_from_z(q_stat, &z, kept, n_samples);
            SetTestResult {
                n_variants: kept,
                stat: q_stat,
                beta: f64::NAN,
                se: f64::NAN,
                p_value: pval,
            }
        };
        let acat_p = acat_combine(&[burden.p_value, skat.p_value], None)?;
        let gene_id = feat
            .gene_name()
            .or_else(|| feat.gene_id())
            .unwrap_or(".")
            .to_owned();
        Ok(Some(GeneTestResult {
            gene_id,
            contig: feat.contig.clone(),
            start: feat.start,
            end: feat.end,
            burden,
            skat,
            acat_p,
        }))
    };

    #[cfg(feature = "parallel")]
    let results: Vec<Option<GeneTestResult>> = if features.len() >= 4 {
        use rayon::prelude::*;
        features
            .par_iter()
            .map(eval_feat)
            .collect::<Result<Vec<_>>>()?
    } else {
        features.iter().map(eval_feat).collect::<Result<Vec<_>>>()?
    };
    #[cfg(not(feature = "parallel"))]
    let results: Vec<Option<GeneTestResult>> =
        features.iter().map(eval_feat).collect::<Result<Vec<_>>>()?;

    Ok(results.into_iter().flatten().collect())
}
