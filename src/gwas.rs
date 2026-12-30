//! Fast linear (FWL residualised, multi-trait) and logistic/Firth GWAS.
//!
//! Zero external dependencies: ships self-contained Lanczos `ln_gamma`,
//! Lentz continued-fraction regularized incomplete beta (`betai`) for exact
//! two-sided Student's *t* p-values, and `erfc` for normal *z* p-values.
use crate::{Result, dot_f64};

/// Results of a single- or multi-trait linear regression GWAS (`n_variants x n_traits`).
#[derive(Debug, Clone)]
pub struct GwasLinearResult {
    pub n_variants: usize,
    pub n_traits: usize,
    /// Residual degrees of freedom (`n_samples - rank - 1`) for complete variants.
    pub df_complete: usize,
    /// Row-major `(n_variants, n_traits)` effect sizes.
    pub beta: Vec<f64>,
    /// Row-major `(n_variants, n_traits)` standard errors.
    pub se: Vec<f64>,
    /// Row-major `(n_variants, n_traits)` *t*-statistics.
    pub t_stat: Vec<f64>,
    /// Row-major `(n_variants, n_traits)` exact two-sided *p*-values.
    pub p_value: Vec<f64>,
    /// Number of called samples per variant.
    pub n_called: Vec<u64>,
    /// Alternate allele frequency (`mean(g) / 2`) per variant.
    pub af: Vec<f64>,
}

impl GwasLinearResult {
    /// Genomic inflation factor `λ_GC = median(chi²_1) / 0.454936423119572` for `trait_idx`.
    pub fn lambda_gc(&self, trait_idx: usize) -> f64 {
        if trait_idx >= self.n_traits {
            return f64::NAN;
        }
        let mut chisq: Vec<f64> = (0..self.n_variants)
            .filter_map(|v| {
                let p = self.p_value[v * self.n_traits + trait_idx];
                if !p.is_finite() || !(0.0..=1.0).contains(&p) {
                    None
                } else if p == 0.0 {
                    Some(f64::INFINITY)
                } else {
                    Some(inv_chi2_1_from_p(p))
                }
            })
            .collect();
        median_in_place(&mut chisq) / 0.454_936_423_119_572
    }
}

/// Results of a binary-trait logistic regression GWAS (IRLS with Firth fallback).
#[derive(Debug, Clone)]
pub struct GwasLogisticResult {
    pub n_variants: usize,
    pub beta: Vec<f64>,
    pub se: Vec<f64>,
    pub z_stat: Vec<f64>,
    pub p_value: Vec<f64>,
    pub n_called: Vec<u64>,
    pub af: Vec<f64>,
    /// `true` when Firth penalised likelihood was used for the variant.
    pub firth_used: Vec<bool>,
}

impl GwasLogisticResult {
    /// Genomic inflation factor `λ_GC = median(z²) / 0.454936423119572`.
    pub fn lambda_gc(&self) -> f64 {
        let mut chisq: Vec<f64> = self
            .z_stat
            .iter()
            .filter(|z| z.is_finite())
            .map(|&z| z * z)
            .collect();
        median_in_place(&mut chisq) / 0.454_936_423_119_572
    }
}

fn median_in_place(xs: &mut [f64]) -> f64 {
    if xs.is_empty() {
        return f64::NAN;
    }
    xs.sort_by(|a, b| a.total_cmp(b));
    let m = xs.len() / 2;
    if xs.len().is_multiple_of(2) {
        0.5 * (xs[m - 1] + xs[m])
    } else {
        xs[m]
    }
}

/// Stirling / shift-recurrence approximation to `ln(Gamma(x))` for `x > 0` (`< 1e-14` relative error).
///
/// Optimized from `ideavolve` task `gwas_ln_gamma` (1.70× portable speedup).
pub(crate) fn ln_gamma(x: f64) -> f64 {
    if x == f64::INFINITY {
        return f64::INFINITY;
    }
    if x == 1.0 || x == 2.0 {
        return 0.0;
    }
    if x < 0.5 {
        return -x.ln() + ln_gamma(1.0 + x);
    }

    const LOG_SQRT_2PI: f64 = 0.918_938_533_204_672_7;
    if x >= 12.0 {
        let inv = 1.0 / x;
        let inv2 = inv * inv;
        let correction = inv
            * (1.0 / 12.0
                + inv2
                    * (-1.0 / 360.0
                        + inv2 * (1.0 / 1260.0 + inv2 * (-1.0 / 1680.0 + inv2 * (1.0 / 1188.0)))));
        return (x - 0.5) * x.ln() - x + LOG_SQRT_2PI + correction;
    }
    if x >= 8.0 {
        let inv = 1.0 / x;
        let inv2 = inv * inv;
        let correction = inv
            * (1.0 / 12.0
                + inv2
                    * (-1.0 / 360.0
                        + inv2
                            * (1.0 / 1260.0
                                + inv2
                                    * (-1.0 / 1680.0
                                        + inv2 * (1.0 / 1188.0 + inv2 * (-691.0 / 360_360.0))))));
        return (x - 0.5) * x.ln() - x + LOG_SQRT_2PI + correction;
    }

    let y = x + 7.0;
    let a = x * (x + 6.0);
    let b = (x + 1.0) * (x + 5.0);
    let c = (x + 2.0) * (x + 4.0);
    let product = ((a * b) * c) * (x + 3.0);

    let inv = 1.0 / y;
    let inv2 = inv * inv;
    let correction = inv
        * (1.0 / 12.0
            + inv2
                * (-1.0 / 360.0
                    + inv2
                        * (1.0 / 1260.0
                            + inv2
                                * (-1.0 / 1680.0
                                    + inv2 * (1.0 / 1188.0 + inv2 * (-691.0 / 360_360.0))))));

    (y - 0.5) * y.ln() - y + LOG_SQRT_2PI + correction - product.ln()
}

/// Modified Lentz continued fraction for regularized incomplete beta `I_x(a, b)`.
fn betacf(a: f64, b: f64, x: f64) -> f64 {
    const MAX_IT: usize = 200;
    const EPS: f64 = 1e-14;
    const FPMIN: f64 = 1e-300;
    let qab = a + b;
    let qap = a + 1.0;
    let qam = a - 1.0;
    let mut c = 1.0f64;
    let mut d = 1.0 - qab * x / qap;
    if d.abs() < FPMIN {
        d = FPMIN;
    }
    d = 1.0 / d;
    let mut h = d;
    for m in 1..=MAX_IT {
        let mf = m as f64;
        let m2 = 2.0 * mf;
        let aa = mf * (b - mf) * x / ((qam + m2) * (a + m2));
        d = 1.0 + aa * d;
        if d.abs() < FPMIN {
            d = FPMIN;
        }
        c = 1.0 + aa / c;
        if c.abs() < FPMIN {
            c = FPMIN;
        }
        d = 1.0 / d;
        h *= d * c;
        let aa2 = -(a + mf) * (qab + mf) * x / ((a + m2) * (qap + m2));
        d = 1.0 + aa2 * d;
        if d.abs() < FPMIN {
            d = FPMIN;
        }
        c = 1.0 + aa2 / c;
        if c.abs() < FPMIN {
            c = FPMIN;
        }
        d = 1.0 / d;
        let del = d * c;
        h *= del;
        if (del - 1.0).abs() <= EPS {
            break;
        }
    }
    h
}

/// Regularized incomplete beta function `I_x(a, b)` for `0 <= x <= 1`.
fn betai(a: f64, b: f64, x: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    if x >= 1.0 {
        return 1.0;
    }
    let bt = (ln_gamma(a + b) - ln_gamma(a) - ln_gamma(b) + a * x.ln() + b * (1.0 - x).ln()).exp();
    if x < (a + 1.0) / (a + b + 2.0) {
        bt * betacf(a, b, x) / a
    } else {
        1.0 - bt * betacf(b, a, 1.0 - x) / b
    }
}

/// Exact two-sided Student's *t* p-value.
#[inline]
pub fn t_pvalue_two_sided(t: f64, df: f64) -> f64 {
    if !t.is_finite() || !df.is_finite() || df <= 0.0 {
        return f64::NAN;
    }
    let t2 = t * t;
    // For huge df, `df / (df + t^2)` loses precision to cancellation; switch smoothly
    // to the exact normal limit (error O(t^4 / df), < 1e-10 for df >= 1e12).
    if df >= 1e12 {
        return z_pvalue_two_sided(t);
    }
    let x = df / (df + t2);
    betai(0.5 * df, 0.5, x).clamp(0.0, 1.0)
}

#[inline(always)]
fn polevl(x: f64, coefficients: &[f64]) -> f64 {
    let mut result = coefficients[0];
    for &coefficient in &coefficients[1..] {
        result = result.mul_add(x, coefficient);
    }
    result
}

#[inline(always)]
fn p1evl(x: f64, coefficients: &[f64]) -> f64 {
    let mut result = x + coefficients[0];
    for &coefficient in &coefficients[1..] {
        result = result.mul_add(x, coefficient);
    }
    result
}

#[inline(always)]
fn exp_reduced(x: f64) -> f64 {
    let n = (x.mul_add(std::f64::consts::LOG2_E, -0.5)) as i32;
    let biased = n + 1023;
    if biased < 1 {
        return 0.0;
    }
    let r = x - (n as f64) * std::f64::consts::LN_2;

    // Degree-10 Taylor polynomial on the reduced interval.
    let mut p: f64 = 1.0 / 3_628_800.0;
    p = p.mul_add(r, 1.0 / 362_880.0);
    p = p.mul_add(r, 1.0 / 40_320.0);
    p = p.mul_add(r, 1.0 / 5_040.0);
    p = p.mul_add(r, 1.0 / 720.0);
    p = p.mul_add(r, 1.0 / 120.0);
    p = p.mul_add(r, 1.0 / 24.0);
    p = p.mul_add(r, 1.0 / 6.0);
    p = p.mul_add(r, 0.5);
    p = p.mul_add(r, 1.0);
    p = p.mul_add(r, 1.0);

    let scale_bits = (biased as u64) << 52;
    p * f64::from_bits(scale_bits)
}

/// Cephes rational approximation to `erfc(x)` for `x >= 0`.
///
/// Optimized from `ideavolve` tasks `gwas_z_pvalue` (31.03×) and `gwas_erfc_approx` (21.55×).
#[inline(always)]
fn erfc_positive(x: f64) -> f64 {
    if x < 1.0 {
        const T: [f64; 5] = [
            9.604_973_739_870_516,
            90.026_019_720_384_27,
            2_232.005_345_946_843,
            7_003.325_141_128_051,
            55_592.301_301_039_5,
        ];
        const U: [f64; 5] = [
            33.561_714_164_750_31,
            521.357_949_780_152_7,
            4_594.323_829_709_801,
            22_629.000_061_389_09,
            49_267.394_260_863_59,
        ];
        let x2 = x * x;
        let erf = x * polevl(x2, &T) / p1evl(x2, &U);
        1.0 - erf
    } else if x < 8.0 {
        const P: [f64; 9] = [
            2.461_969_814_735_305e-10,
            0.564_189_564_831_068_8,
            7.463_210_564_422_699,
            48.637_197_098_568_14,
            196.520_832_956_077_1,
            526.445_194_995_477_4,
            934.528_527_171_957_6,
            1_027.551_886_895_157_1,
            557.535_335_369_399_3,
        ];
        const Q: [f64; 8] = [
            13.228_195_115_474_499,
            86.707_214_088_598_97,
            354.937_778_887_819_9,
            975.708_501_743_205_5,
            1_823.909_166_879_097_4,
            2_246.337_608_187_11,
            1_656.663_091_941_613_5,
            557.535_340_817_727_7,
        ];
        exp_reduced(-x * x) * polevl(x, &P) / p1evl(x, &Q)
    } else if x <= 26.5 {
        const R: [f64; 6] = [
            0.564_189_583_547_755_1,
            1.275_366_707_599_781,
            5.019_050_422_511_805,
            6.160_210_979_930_536,
            7.409_742_699_504_489,
            2.978_866_653_721_002_4,
        ];
        const S: [f64; 6] = [
            2.260_528_632_201_172_8,
            9.396_035_249_380_014,
            12.048_953_980_805_666,
            17.081_445_074_756_59,
            9.608_968_090_632_859,
            3.369_076_451_000_815,
        ];
        exp_reduced(-x * x) * polevl(x, &R) / p1evl(x, &S)
    } else {
        0.0
    }
}

/// Exact two-sided standard normal *z* p-value.
#[inline]
pub fn z_pvalue_two_sided(z: f64) -> f64 {
    if z.is_nan() {
        return f64::NAN;
    }
    if z.is_infinite() {
        return 0.0;
    }
    erfc_positive(z.abs() * std::f64::consts::FRAC_1_SQRT_2)
}

/// Invert `p = erfc(sqrt(chi2 / 2))` via bisection for `λ_GC`.
fn inv_chi2_1_from_p(p: f64) -> f64 {
    if p >= 1.0 {
        return 0.0;
    }
    let mut lo = 0.0f64;
    let mut hi = 1.0f64;
    while z_pvalue_two_sided(hi.sqrt()) > p && hi < 1e4 {
        hi *= 2.0;
    }
    for _ in 0..64 {
        let mid = 0.5 * (lo + hi);
        if z_pvalue_two_sided(mid.sqrt()) > p {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

/// Orthonormalize `[1, covars]` using modified Gram-Schmidt QR.
/// Returns `(q_cols, n_samples)` where each column in `q_cols` has unit L2 norm.
pub(crate) fn orthonormalize_covars(
    covars: Option<&[f64]>,
    n_samples: usize,
    n_cov: usize,
) -> Result<Vec<Vec<f64>>> {
    if let Some(c) = covars {
        let expected = n_samples
            .checked_mul(n_cov)
            .ok_or("covariate matrix shape overflow")?;
        if c.len() != expected {
            return Err("invalid covariate matrix shape".into());
        }
        if c.iter().any(|x| !x.is_finite()) {
            return Err("covariates must be finite".into());
        }
    } else if n_cov != 0 {
        return Err("n_cov must be 0 when covars is None".into());
    }

    let mut cols: Vec<Vec<f64>> = Vec::with_capacity(1 + n_cov);
    // Column 0: intercept
    let inv_sqrt_n = 1.0 / (n_samples as f64).sqrt();
    cols.push(vec![inv_sqrt_n; n_samples]);
    if let Some(c) = covars {
        for j in 0..n_cov {
            let mut v: Vec<f64> = (0..n_samples).map(|i| c[i * n_cov + j]).collect();
            let raw_norm = dot_f64(&v, &v).sqrt();
            if raw_norm == 0.0 {
                continue;
            }
            // Two-pass MGS for numerical stability on correlated covariates.
            for _ in 0..2 {
                for q in &cols {
                    let proj = dot_f64(q, &v);
                    for (vi, &qi) in v.iter_mut().zip(q) {
                        *vi -= proj * qi;
                    }
                }
            }
            let norm = dot_f64(&v, &v).sqrt();
            if norm > 1e-10 * raw_norm {
                let inv = 1.0 / norm;
                for vi in &mut v {
                    *vi *= inv;
                }
                cols.push(v);
            }
        }
    }
    Ok(cols)
}

/// Solve symmetric positive-definite system `A x = b` via Cholesky (`m x m`).
pub(crate) fn solve_spd(a: &[f64], b: &[f64], m: usize) -> Option<Vec<f64>> {
    let l = cholesky_spd(a, m)?;
    Some(solve_cholesky(&l, b, m))
}

/// Right-looking blocked Cholesky factorisation (`A = L L^T`, lower triangle of `l`)
/// reusing `dot_f64` and the 4x4 register-blocked `gram_tile_4x4` microkernel.
fn cholesky_spd(a: &[f64], m: usize) -> Option<Vec<f64>> {
    const NB: usize = 32;
    let max_diag = (0..m)
        .map(|i| a[i * m + i])
        .filter(|x| x.is_finite() && *x > 0.0)
        .fold(0.0f64, f64::max);
    let tol = (1e-30 * max_diag).max(0.0);
    let mut l = vec![0.0f64; m * m];
    for i in 0..m {
        let row_src = &a[i * m..i * m + i + 1];
        l[i * m..i * m + i + 1].copy_from_slice(row_src);
    }

    let mut k0 = 0usize;
    while k0 < m {
        let k1 = (k0 + NB).min(m);
        // 1. Factor diagonal `kb x kb` block.
        for i in k0..k1 {
            for j in k0..=i {
                let mut s = l[i * m + j];
                if j > k0 {
                    let li = &l[i * m + k0..i * m + j];
                    let lj = &l[j * m + k0..j * m + j];
                    s -= dot_f64(li, lj);
                }
                if i == j {
                    if !s.is_finite() || s <= tol {
                        return None;
                    }
                    l[i * m + j] = s.sqrt();
                } else {
                    l[i * m + j] = s / l[j * m + j];
                }
            }
        }
        if k1 == m {
            break;
        }
        // 2. Triangular solve on panel `L[k1..m, k0..k1]`.
        for i in k1..m {
            for j in k0..k1 {
                let mut s = l[i * m + j];
                if j > k0 {
                    let li = &l[i * m + k0..i * m + j];
                    let lj = &l[j * m + k0..j * m + j];
                    s -= dot_f64(li, lj);
                }
                l[i * m + j] = s / l[j * m + j];
            }
        }
        // 3. Symmetric rank-`kb` update on trailing lower triangle `L[k1..m, k1..m]`.
        let bk = k1 - k0;
        let tail_rows = m - k1;
        // Pack panel `L[k1..m, k0..k1]` contiguously for sequential L1/L2 loads.
        let mut panel = vec![0.0f64; tail_rows * bk];
        for r in 0..tail_rows {
            panel[r * bk..(r + 1) * bk].copy_from_slice(&l[(k1 + r) * m + k0..(k1 + r) * m + k1]);
        }
        let update_block = |ri0: usize, blen: usize, out_rows: &mut [f64]| {
            if blen == 4 {
                let r0 = &panel[ri0 * bk..(ri0 + 1) * bk];
                let r1 = &panel[(ri0 + 1) * bk..(ri0 + 2) * bk];
                let r2 = &panel[(ri0 + 2) * bk..(ri0 + 3) * bk];
                let r3 = &panel[(ri0 + 3) * bk..(ri0 + 4) * bk];
                let mut rj = 0usize;
                while rj + 3 < ri0 {
                    let c0 = &panel[rj * bk..(rj + 1) * bk];
                    let c1 = &panel[(rj + 1) * bk..(rj + 2) * bk];
                    let c2 = &panel[(rj + 2) * bk..(rj + 3) * bk];
                    let c3 = &panel[(rj + 3) * bk..(rj + 4) * bk];
                    let acc = crate::gram_tile_4x4(r0, r1, r2, r3, c0, c1, c2, c3);
                    for r in 0..4 {
                        let dst = &mut out_rows[r * m + k1 + rj..r * m + k1 + rj + 4];
                        dst[0] -= acc[r][0];
                        dst[1] -= acc[r][1];
                        dst[2] -= acc[r][2];
                        dst[3] -= acc[r][3];
                    }
                    rj += 4;
                }
                while rj < ri0 + 4 {
                    let cj = &panel[rj * bk..(rj + 1) * bk];
                    for r in 0..4 {
                        if rj <= ri0 + r {
                            let rr = &panel[(ri0 + r) * bk..(ri0 + r + 1) * bk];
                            out_rows[r * m + k1 + rj] -= dot_f64(rr, cj);
                        }
                    }
                    rj += 1;
                }
            } else {
                for r in 0..blen {
                    let ri = ri0 + r;
                    let rr = &panel[ri * bk..(ri + 1) * bk];
                    let dst = &mut out_rows[r * m + k1..r * m + k1 + ri + 1];
                    for (rj, slot) in dst.iter_mut().enumerate() {
                        let cj = &panel[rj * bk..(rj + 1) * bk];
                        *slot -= dot_f64(rr, cj);
                    }
                }
            }
        };

        #[cfg(feature = "parallel")]
        if tail_rows >= 96 {
            use rayon::prelude::*;
            l[k1 * m..]
                .par_chunks_mut(4 * m)
                .enumerate()
                .for_each(|(blk, slice)| {
                    let ri0 = blk * 4;
                    let blen = (tail_rows - ri0).min(4);
                    update_block(ri0, blen, slice);
                });
        } else {
            let mut ri0 = 0usize;
            while ri0 < tail_rows {
                let blen = (tail_rows - ri0).min(4);
                update_block(ri0, blen, &mut l[(k1 + ri0) * m..(k1 + ri0 + blen) * m]);
                ri0 += blen;
            }
        }
        #[cfg(not(feature = "parallel"))]
        {
            let mut ri0 = 0usize;
            while ri0 < tail_rows {
                let blen = (tail_rows - ri0).min(4);
                update_block(ri0, blen, &mut l[(k1 + ri0) * m..(k1 + ri0 + blen) * m]);
                ri0 += blen;
            }
        }
        k0 = k1;
    }
    Some(l)
}

fn solve_cholesky(l: &[f64], b: &[f64], m: usize) -> Vec<f64> {
    let mut y = vec![0.0f64; m];
    for i in 0..m {
        let s = b[i] - dot_f64(&l[i * m..i * m + i], &y[..i]);
        y[i] = s / l[i * m + i];
    }
    // Sequential row-wise backward substitution (avoids strided column loads).
    let mut x = y;
    for i in (0..m).rev() {
        let xi = x[i] / l[i * m + i];
        x[i] = xi;
        let row = &l[i * m..i * m + i];
        for (xk, &lik) in x[..i].iter_mut().zip(row) {
            *xk -= lik * xi;
        }
    }
    x
}

/// Zero-allocation symmetric positive-definite matrix inverse into caller scratch buffers.
/// Uses direct in-place Cholesky for small matrices (`m <= 32`) and falls back to the
/// blocked parallel Cholesky factorisation for larger matrices.
fn invert_spd_into(a: &[f64], m: usize, l: &mut [f64], inv: &mut [f64], y: &mut [f64]) -> bool {
    if m > 32 {
        let Some(big_l) = cholesky_spd(a, m) else {
            return false;
        };
        solve_cholesky_inverse(&big_l, inv, y, m);
        return true;
    }
    let max_diag = (0..m)
        .map(|i| a[i * m + i])
        .filter(|x| x.is_finite() && *x > 0.0)
        .fold(0.0f64, f64::max);
    let tol = (1e-30 * max_diag).max(0.0);
    for i in 0..m {
        for j in 0..=i {
            let mut s = a[i * m + j];
            for k in 0..j {
                s -= l[i * m + k] * l[j * m + k];
            }
            if i == j {
                if !s.is_finite() || s <= tol {
                    return false;
                }
                l[i * m + j] = s.sqrt();
            } else {
                l[i * m + j] = s / l[j * m + j];
            }
        }
    }
    solve_cholesky_inverse(l, inv, y, m);
    true
}

/// Compute `inv = (L L^T)^{-1}` exploiting lower-triangularity of `L` and symmetry of `inv`.
#[inline]
fn solve_cholesky_inverse(l: &[f64], inv: &mut [f64], y: &mut [f64], m: usize) {
    for j in 0..m {
        // Forward substitution L y = e_j (y[0..j] are identically 0).
        y[j] = 1.0 / l[j * m + j];
        for i in (j + 1)..m {
            let mut s = 0.0f64;
            let row = &l[i * m..];
            for k in j..i {
                s -= row[k] * y[k];
            }
            y[i] = s / row[i];
        }
        // Backward substitution L^T x = y (only entries i >= j needed by symmetry).
        for i in (j..m).rev() {
            let mut s = y[i];
            for k in (i + 1)..m {
                s -= l[k * m + i] * y[k];
            }
            let xi = s / l[i * m + i];
            y[i] = xi;
            inv[i * m + j] = xi;
            inv[j * m + i] = xi;
        }
    }
}

/// Build an orthonormal basis for `[1, covars]` restricted to `keep` sample indices
/// using two-pass modified Gram-Schmidt QR.
fn orthonormalize_subset(covars: Option<&[f64]>, n_cov: usize, keep: &[usize]) -> Vec<Vec<f64>> {
    let nk = keep.len();
    let mut cols: Vec<Vec<f64>> = Vec::with_capacity(1 + n_cov);
    let inv_sqrt_n = 1.0 / (nk as f64).sqrt();
    cols.push(vec![inv_sqrt_n; nk]);
    if let Some(c) = covars {
        for j in 0..n_cov {
            let mut v: Vec<f64> = keep.iter().map(|&i| c[i * n_cov + j]).collect();
            let raw_norm = dot_f64(&v, &v).sqrt();
            if raw_norm == 0.0 {
                continue;
            }
            for _ in 0..2 {
                for q in &cols {
                    let proj = dot_f64(q, &v);
                    for (vi, &qi) in v.iter_mut().zip(q) {
                        *vi -= proj * qi;
                    }
                }
            }
            let norm = dot_f64(&v, &v).sqrt();
            if norm > 1e-10 * raw_norm {
                let inv = 1.0 / norm;
                for vi in &mut v {
                    *vi *= inv;
                }
                cols.push(v);
            }
        }
    }
    cols
}

/// Dot product between an `i8` dosage row and an `f64` vector.
///
/// Uses a NEON `i8 -> i16 -> i32 -> f32 -> f64` widening + 8-accumulator `vfmaq_f64`
/// kernel on `aarch64` (discovered with `ideavolve`, task `gwas_dot_i8_f64`, 2.39x holdout).
#[inline]
fn dot_i8_f64(g: &[i8], v: &[f64]) -> f64 {
    assert_eq!(g.len(), v.len(), "dot_i8_f64 slice length mismatch");
    #[cfg(target_arch = "aarch64")]
    {
        use core::arch::aarch64::*;
        let n = g.len();
        let gp = g.as_ptr();
        let vp = v.as_ptr();
        let mut i = 0usize;
        // SAFETY: `g.len() == v.len() == n`; each loop iteration reads 16 `i8` and 16 `f64`
        // strictly inside `0..n`. Converting `i8 -> f32 -> f64` is exact for all `i8` values.
        unsafe {
            let (mut a0, mut a1, mut a2, mut a3) = (
                vdupq_n_f64(0.0),
                vdupq_n_f64(0.0),
                vdupq_n_f64(0.0),
                vdupq_n_f64(0.0),
            );
            let (mut a4, mut a5, mut a6, mut a7) = (
                vdupq_n_f64(0.0),
                vdupq_n_f64(0.0),
                vdupq_n_f64(0.0),
                vdupq_n_f64(0.0),
            );
            while n - i >= 16 {
                let bytes = vld1q_s8(gp.add(i));
                let h0 = vmovl_s8(vget_low_s8(bytes));
                let h1 = vmovl_s8(vget_high_s8(bytes));
                let f0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(h0)));
                let f1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(h0)));
                let f2 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(h1)));
                let f3 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(h1)));
                a0 = vfmaq_f64(a0, vcvt_f64_f32(vget_low_f32(f0)), vld1q_f64(vp.add(i)));
                a1 = vfmaq_f64(
                    a1,
                    vcvt_f64_f32(vget_high_f32(f0)),
                    vld1q_f64(vp.add(i + 2)),
                );
                a2 = vfmaq_f64(a2, vcvt_f64_f32(vget_low_f32(f1)), vld1q_f64(vp.add(i + 4)));
                a3 = vfmaq_f64(
                    a3,
                    vcvt_f64_f32(vget_high_f32(f1)),
                    vld1q_f64(vp.add(i + 6)),
                );
                a4 = vfmaq_f64(a4, vcvt_f64_f32(vget_low_f32(f2)), vld1q_f64(vp.add(i + 8)));
                a5 = vfmaq_f64(
                    a5,
                    vcvt_f64_f32(vget_high_f32(f2)),
                    vld1q_f64(vp.add(i + 10)),
                );
                a6 = vfmaq_f64(
                    a6,
                    vcvt_f64_f32(vget_low_f32(f3)),
                    vld1q_f64(vp.add(i + 12)),
                );
                a7 = vfmaq_f64(
                    a7,
                    vcvt_f64_f32(vget_high_f32(f3)),
                    vld1q_f64(vp.add(i + 14)),
                );
                i += 16;
            }
            let mut sum = vaddvq_f64(vaddq_f64(
                vaddq_f64(vaddq_f64(a0, a1), vaddq_f64(a2, a3)),
                vaddq_f64(vaddq_f64(a4, a5), vaddq_f64(a6, a7)),
            ));
            while i < n {
                sum += f64::from(*gp.add(i)) * *vp.add(i);
                i += 1;
            }
            sum
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            #[target_feature(enable = "avx2")]
            unsafe fn dot_avx2(g: &[i8], v: &[f64]) -> f64 {
                use core::arch::x86_64::*;
                let n = g.len();
                let gp = g.as_ptr();
                let vp = v.as_ptr();
                let mut i = 0usize;
                // SAFETY: `g.len() == v.len() == n`; each iteration reads 8 `i8` and 8 `f64`
                // strictly inside `0..n`. Converting `i8 -> i32 -> f64` is exact for all `i8`.
                unsafe {
                    let mut a0 = _mm256_setzero_pd();
                    let mut a1 = _mm256_setzero_pd();
                    while n - i >= 8 {
                        let g0 = _mm_cvtepi8_epi32(_mm_loadu_si32(gp.add(i).cast()));
                        let g1 = _mm_cvtepi8_epi32(_mm_loadu_si32(gp.add(i + 4).cast()));
                        let gf0 = _mm256_cvtepi32_pd(g0);
                        let gf1 = _mm256_cvtepi32_pd(g1);
                        let v0 = _mm256_loadu_pd(vp.add(i));
                        let v1 = _mm256_loadu_pd(vp.add(i + 4));
                        a0 = _mm256_add_pd(a0, _mm256_mul_pd(gf0, v0));
                        a1 = _mm256_add_pd(a1, _mm256_mul_pd(gf1, v1));
                        i += 8;
                    }
                    let acc = _mm256_add_pd(a0, a1);
                    let mut lanes = [0.0f64; 4];
                    _mm256_storeu_pd(lanes.as_mut_ptr(), acc);
                    let mut sum = lanes[0] + lanes[1] + lanes[2] + lanes[3];
                    while i < n {
                        sum += f64::from(*gp.add(i)) * *vp.add(i);
                        i += 1;
                    }
                    sum
                }
            }
            // SAFETY: runtime-verified `avx2` support above.
            return unsafe { dot_avx2(g, v) };
        }
        let mut s = 0.0f64;
        for (&gi, &vi) in g.iter().zip(v) {
            s += f64::from(gi) * vi;
        }
        s
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        let (gc, gt) = g.as_chunks::<8>();
        let (vc, vt) = v.as_chunks::<8>();
        let (mut s0, mut s1, mut s2, mut s3, mut s4, mut s5, mut s6, mut s7) =
            (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
        for (x, y) in gc.iter().zip(vc) {
            s0 += f64::from(x[0]) * y[0];
            s1 += f64::from(x[1]) * y[1];
            s2 += f64::from(x[2]) * y[2];
            s3 += f64::from(x[3]) * y[3];
            s4 += f64::from(x[4]) * y[4];
            s5 += f64::from(x[5]) * y[5];
            s6 += f64::from(x[6]) * y[6];
            s7 += f64::from(x[7]) * y[7];
        }
        let mut sum = ((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7));
        for (&x, &y) in gt.iter().zip(vt) {
            sum += f64::from(x) * y;
        }
        sum
    }
}

/// Exact Frisch-Waugh-Lovell (FWL) linear regression GWAS across one or more phenotypes.
///
/// * `dosages`: row-major `(n_variants, n_samples)` diploid dosages (`0, 1, 2`, negative = missing)
/// * `y`: row-major `(n_samples, n_traits)` finite continuous phenotypes
/// * `covars`: optional row-major `(n_samples, n_cov)` covariates (an intercept is always added)
#[allow(clippy::too_many_arguments)]
pub fn gwas_linear(
    dosages: &[i8],
    n_variants: usize,
    n_samples: usize,
    y: &[f64],
    n_traits: usize,
    covars: Option<&[f64]>,
    n_cov: usize,
) -> Result<GwasLinearResult> {
    let expected_g = n_variants
        .checked_mul(n_samples)
        .ok_or("dosage matrix shape overflow")?;
    if dosages.len() != expected_g {
        return Err("invalid dosage matrix shape".into());
    }
    let expected_y = n_samples
        .checked_mul(n_traits)
        .ok_or("phenotype matrix shape overflow")?;
    if y.len() != expected_y || n_traits == 0 {
        return Err("invalid phenotype matrix shape".into());
    }
    if y.iter().any(|x| !x.is_finite()) {
        return Err("phenotypes must be finite for gwas_linear".into());
    }
    let q_cols = orthonormalize_covars(covars, n_samples, n_cov)?;
    let rank = q_cols.len();
    if n_samples <= rank + 1 {
        return Err("insufficient samples for GWAS degrees of freedom".into());
    }
    let df_complete = n_samples - rank - 1;
    let df_complete_f = df_complete as f64;

    // Project covariates out of every phenotype column once (stored column-major for dot_f64).
    let mut y_perp: Vec<Vec<f64>> = Vec::with_capacity(n_traits);
    let mut y_ss: Vec<f64> = Vec::with_capacity(n_traits);
    for t in 0..n_traits {
        let mut col: Vec<f64> = (0..n_samples).map(|i| y[i * n_traits + t]).collect();
        for q in &q_cols {
            let proj = dot_f64(q, &col);
            for (yi, &qi) in col.iter_mut().zip(q) {
                *yi -= proj * qi;
            }
        }
        let ss = dot_f64(&col, &col);
        y_perp.push(col);
        y_ss.push(ss);
    }

    let total = n_variants * n_traits;
    let mut beta = vec![f64::NAN; total];
    let mut se = vec![f64::NAN; total];
    let mut t_stat = vec![f64::NAN; total];
    let mut p_value = vec![f64::NAN; total];
    let mut n_called = vec![0u64; n_variants];
    let mut af = vec![f64::NAN; n_variants];

    let eval_chunk = |v_start: usize,
                      b_s: &mut [f64],
                      se_s: &mut [f64],
                      t_s: &mut [f64],
                      p_s: &mut [f64],
                      nc_s: &mut [u64],
                      af_s: &mut [f64]|
     -> Result<()> {
        let mut g_scratch = Vec::new();
        let mut keep = Vec::new();
        let mut yt = Vec::new();
        let mut qtg = vec![0.0f64; rank];
        let count_v = nc_s.len();
        for lv in 0..count_v {
            let v = v_start + lv;
            let row = &dosages[v * n_samples..(v + 1) * n_samples];
            let mut called = 0u64;
            let mut sum_g = 0u64;
            let mut sum_g2 = 0u64;
            let mut invalid = 0u8;
            for &g in row {
                let gu = g as u8;
                invalid |= u8::from(g > 2);
                let ok = u8::from(gu <= 2);
                let gv = u64::from(gu & 3) * u64::from(ok);
                called += u64::from(ok);
                sum_g += gv;
                sum_g2 += gv * gv;
            }
            if invalid != 0 {
                return Err("gwas_linear expects diploid dosages in 0, 1, 2, or <0".into());
            }
            nc_s[lv] = called;
            af_s[lv] = if called > 0 {
                (sum_g as f64) / (2.0 * called as f64)
            } else {
                f64::NAN
            };
            let off = lv * n_traits;
            if called as usize == n_samples {
                // Pythagorean zero-allocation FWL on complete variants:
                //   g_perp^T y_perp = g^T y_perp (since Q^T y_perp = 0)
                //   ||g_perp||^2 = ||g||^2 - ||Q^T g||^2
                // Falls back to explicit `g_perp` when near-collinear (`g_ss <= 1e-6 * sum_g2`).
                let mut q_sq = 0.0f64;
                for (c, q) in q_cols.iter().enumerate() {
                    let dot = dot_i8_f64(row, q);
                    qtg[c] = dot;
                    q_sq += dot * dot;
                }
                let g_sq_f = sum_g2 as f64;
                let g_ss_pyth = g_sq_f - q_sq;
                let use_explicit = sum_g2 > 0 && g_ss_pyth <= 1e-6 * g_sq_f;
                let g_ss = if use_explicit {
                    g_scratch.clear();
                    g_scratch.extend(row.iter().map(|&g| f64::from(g)));
                    for (c, q) in q_cols.iter().enumerate() {
                        let proj = qtg[c];
                        for (gi, &qi) in g_scratch.iter_mut().zip(q) {
                            *gi -= proj * qi;
                        }
                    }
                    // Second pass cleans any residual projection error near collinearity.
                    for q in &q_cols {
                        let proj = dot_f64(q, &g_scratch);
                        for (gi, &qi) in g_scratch.iter_mut().zip(q) {
                            *gi -= proj * qi;
                        }
                    }
                    dot_f64(&g_scratch, &g_scratch)
                } else {
                    g_ss_pyth
                };
                if g_ss > 1e-12 {
                    let inv_gss = 1.0 / g_ss;
                    for t in 0..n_traits {
                        let gty = if use_explicit {
                            dot_f64(&g_scratch, &y_perp[t])
                        } else {
                            dot_i8_f64(row, &y_perp[t])
                        };
                        let b = gty * inv_gss;
                        let rss = (y_ss[t] - b * gty).max(0.0);
                        let se_v = (rss / (df_complete_f * g_ss)).sqrt();
                        let (tstat, pval) = if se_v > 0.0 {
                            let ts_v = b / se_v;
                            (ts_v, t_pvalue_two_sided(ts_v, df_complete_f))
                        } else if b == 0.0 {
                            (f64::NAN, f64::NAN)
                        } else {
                            (f64::INFINITY * b.signum(), 0.0)
                        };
                        b_s[off + t] = b;
                        se_s[off + t] = se_v;
                        t_s[off + t] = tstat;
                        p_s[off + t] = pval;
                    }
                }
            } else if called as usize > 2 {
                keep.clear();
                keep.extend(
                    row.iter()
                        .enumerate()
                        .filter_map(|(i, &g)| (g >= 0).then_some(i)),
                );
                let q_sub = orthonormalize_subset(covars, n_cov, &keep);
                let sub_rank = q_sub.len();
                if keep.len() > sub_rank + 1 {
                    let df_f = (keep.len() - sub_rank - 1) as f64;
                    g_scratch.clear();
                    g_scratch.extend(keep.iter().map(|&i| f64::from(row[i])));
                    for q in &q_sub {
                        let proj = dot_f64(q, &g_scratch);
                        for (gi, &qi) in g_scratch.iter_mut().zip(q) {
                            *gi -= proj * qi;
                        }
                    }
                    let g_ss = dot_f64(&g_scratch, &g_scratch);
                    if g_ss > 1e-12 {
                        let inv_gss = 1.0 / g_ss;
                        for t in 0..n_traits {
                            yt.clear();
                            yt.extend(keep.iter().map(|&i| y[i * n_traits + t]));
                            for q in &q_sub {
                                let proj = dot_f64(q, &yt);
                                for (yi, &qi) in yt.iter_mut().zip(q) {
                                    *yi -= proj * qi;
                                }
                            }
                            let y_ss_t = dot_f64(&yt, &yt);
                            let gty = dot_f64(&g_scratch, &yt);
                            let b = gty * inv_gss;
                            let rss = (y_ss_t - b * gty).max(0.0);
                            let se_v = (rss / (df_f * g_ss)).sqrt();
                            let (tstat, pval) = if se_v > 0.0 {
                                let ts_v = b / se_v;
                                (ts_v, t_pvalue_two_sided(ts_v, df_f))
                            } else if b == 0.0 {
                                (f64::NAN, f64::NAN)
                            } else {
                                (f64::INFINITY * b.signum(), 0.0)
                            };
                            b_s[off + t] = b;
                            se_s[off + t] = se_v;
                            t_s[off + t] = tstat;
                            p_s[off + t] = pval;
                        }
                    }
                }
            }
        }
        Ok(())
    };

    const CHUNK_V: usize = 64;
    let pb = crate::progress::Task::bar(n_variants as u64, "gwas_linear", "variants");
    #[cfg(feature = "parallel")]
    if n_variants >= CHUNK_V {
        use rayon::prelude::*;
        beta.par_chunks_mut(CHUNK_V * n_traits)
            .zip(se.par_chunks_mut(CHUNK_V * n_traits))
            .zip(t_stat.par_chunks_mut(CHUNK_V * n_traits))
            .zip(p_value.par_chunks_mut(CHUNK_V * n_traits))
            .zip(n_called.par_chunks_mut(CHUNK_V))
            .zip(af.par_chunks_mut(CHUNK_V))
            .enumerate()
            .try_for_each(|(ci, (((((bs, ses), ts), ps), ncs), afs))| {
                let n = ncs.len() as u64;
                eval_chunk(ci * CHUNK_V, bs, ses, ts, ps, ncs, afs)?;
                pb.inc(n);
                Ok::<(), Box<dyn std::error::Error + Send + Sync>>(())
            })?;
    } else {
        eval_chunk(
            0,
            &mut beta,
            &mut se,
            &mut t_stat,
            &mut p_value,
            &mut n_called,
            &mut af,
        )?;
        pb.inc(n_variants as u64);
    }
    #[cfg(not(feature = "parallel"))]
    {
        let _ = CHUNK_V;
        eval_chunk(
            0,
            &mut beta,
            &mut se,
            &mut t_stat,
            &mut p_value,
            &mut n_called,
            &mut af,
        )?;
        pb.inc(n_variants as u64);
    }

    Ok(GwasLinearResult {
        n_variants,
        n_traits,
        df_complete,
        beta,
        se,
        t_stat,
        p_value,
        n_called,
        af,
    })
}

#[cfg(target_arch = "aarch64")]
const fn oe_exp_neg_coefficients() -> [f64; 9] {
    // OpenEvolve (gpt-6.3-astra, iter 8): degree-16 Taylor economized mod Chebyshev T9
    // on [-ln(2)/2, ln(2)/2]. Achieves < 1e-15 max error in sigmoid and Bernoulli weight.
    let a = std::f64::consts::LN_2 * 0.5;
    let a2 = a * a;
    let a4 = a2 * a2;
    let a6 = a4 * a2;
    let a8 = a4 * a4;

    let mut c = [0.0; 17];
    c[0] = 1.0;

    let mut i = 1;
    while i <= 16 {
        c[i] = -c[i - 1] / i as f64;
        i += 1;
    }

    let mut d = 16;
    while d >= 9 {
        let t = c[d];
        c[d - 2] += t * (9.0 / 4.0) * a2;
        c[d - 4] -= t * (27.0 / 16.0) * a4;
        c[d - 6] += t * (15.0 / 32.0) * a6;
        c[d - 8] -= t * (9.0 / 256.0) * a8;
        d -= 1;
    }

    [c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7], c[8]]
}

#[cfg(target_arch = "aarch64")]
#[inline]
fn sigmoid_batch_clamped(eta: &[f64], p: &mut [f64], w: &mut [f64]) {
    use std::arch::aarch64::*;

    let n = eta.len();
    debug_assert_eq!(p.len(), n);
    debug_assert_eq!(w.len(), n);

    const C: [f64; 9] = oe_exp_neg_coefficients();
    const BIAS: f64 = 6_755_399_441_055_744.0 + 1023.0;

    // SAFETY: `aarch64` mandates NEON. `p` and `w` have length `n = eta.len()` and do not
    // alias `eta` or each other; all loads/stores stay within `0..n` via `end8`/`end2`/`i < n`.
    unsafe {
        let lo = vdupq_n_f64(-30.0);
        let hi = vdupq_n_f64(30.0);
        let one = vdupq_n_f64(1.0);
        let w_min = vdupq_n_f64(1e-12);
        let bias = vdupq_n_f64(BIAS);
        let neg_log2e = vdupq_n_f64(-std::f64::consts::LOG2_E);
        let ln2 = vdupq_n_f64(std::f64::consts::LN_2);

        let c1 = vdupq_n_f64(C[1]);
        let c2 = vdupq_n_f64(C[2]);
        let c3 = vdupq_n_f64(C[3]);
        let c4 = vdupq_n_f64(C[4]);
        let c5 = vdupq_n_f64(C[5]);
        let c6 = vdupq_n_f64(C[6]);
        let c7 = vdupq_n_f64(C[7]);
        let c8 = vdupq_n_f64(C[8]);

        let src = eta.as_ptr();
        let dst_p = p.as_mut_ptr();
        let dst_w = w.as_mut_ptr();

        macro_rules! process {
            ($base:expr; $(($offset:expr, $y:ident, $z:ident, $r:ident,
                            $r2:ident, $a:ident, $b:ident, $scale:ident)),+ $(,)?) => {{
                $(
                    let $y = vld1q_f64(src.add($base + $offset));
                )+
                $(
                    let $y = vmaxq_f64($y, lo);
                )+
                $(
                    let $y = vminq_f64($y, hi);
                )+
                $(
                    let $z = vfmaq_f64(bias, $y, neg_log2e);
                )+
                $(
                    let $r = vsubq_f64($z, bias);
                )+
                $(
                    let $r = vfmaq_f64($y, $r, ln2);
                )+
                $(
                    let $scale = vreinterpretq_f64_u64(
                        vshlq_n_u64::<52>(vreinterpretq_u64_f64($z))
                    );
                )+
                $(
                    let $r2 = vmulq_f64($r, $r);
                )+
                $(
                    let $a = vfmaq_f64(c7, $r, c8);
                )+
                $(
                    let $b = vfmaq_f64(c5, $r, c6);
                )+
                $(
                    let $a = vfmaq_f64($b, $r2, $a);
                )+
                $(
                    let $b = vfmaq_f64(c3, $r, c4);
                )+
                $(
                    let $y = vfmaq_f64(c1, $r, c2);
                )+
                $(
                    let $b = vfmaq_f64($y, $r2, $b);
                )+
                $(
                    let $r2 = vmulq_f64($r2, $r2);
                )+
                $(
                    let $a = vfmaq_f64($b, $r2, $a);
                )+
                $(
                    let $a = vfmaq_f64(one, $r, $a);
                )+
                $(
                    let $a = vfmaq_f64(one, $scale, $a);
                )+
                $(
                    let $a = vdivq_f64(one, $a);
                )+
                $(
                    vst1q_f64(dst_p.add($base + $offset), $a);
                )+
                $(
                    let $b = vsubq_f64(one, $a);
                )+
                $(
                    let $b = vmaxq_f64(vmulq_f64($a, $b), w_min);
                )+
                $(
                    vst1q_f64(dst_w.add($base + $offset), $b);
                )+
            }};
        }

        let mut i = 0;
        let end8 = n & !7;
        while i < end8 {
            process!(i;
                (0, y0, z0, r0, rr0, a0, b0, s0),
                (2, y1, z1, r1, rr1, a1, b1, s1),
                (4, y2, z2, r2, rr2, a2, b2, s2),
                (6, y3, z3, r3, rr3, a3, b3, s3),
            );
            i += 8;
        }
        let end2 = n & !1;
        while i < end2 {
            process!(i;
                (0, y0, z0, r0, rr0, a0, b0, s0),
            );
            i += 2;
        }
        if i < n {
            let x = (*src.add(i)).clamp(-30.0, 30.0);
            let prob = 1.0 / (1.0 + (-x).exp());
            *dst_p.add(i) = prob;
            *dst_w.add(i) = (prob * (1.0 - prob)).max(1e-12);
        }
    }
}

#[cfg(not(target_arch = "aarch64"))]
#[inline]
fn sigmoid_batch_clamped(eta: &[f64], p: &mut [f64], w: &mut [f64]) {
    for i in 0..eta.len() {
        let pi = sigmoid_clamped(eta[i]);
        p[i] = pi;
        w[i] = (pi * (1.0 - pi)).max(1e-12);
    }
}

#[cfg(not(target_arch = "aarch64"))]
#[inline]
fn sigmoid_clamped(x: f64) -> f64 {
    // Clamping to [-30, 30] keeps exp(-x) in [9.36e-14, 1.07e13]: branchless & overflow-free.
    let xc = x.clamp(-30.0, 30.0);
    1.0 / (1.0 + (-xc).exp())
}

/// Reusable scratch workspace for `fit_logistic` (zero heap allocations per variant/iteration).
struct LogisticScratch {
    eta: Vec<f64>,
    p: Vec<f64>,
    w: Vec<f64>,
    resid: Vec<f64>,
    info: Vec<f64>,
    score: Vec<f64>,
    step: Vec<f64>,
    tmp_x: Vec<f64>,
    beta: Vec<f64>,
    chol_l: Vec<f64>,
    inv: Vec<f64>,
    chol_y: Vec<f64>,
}

impl LogisticScratch {
    fn new(n: usize, m_max: usize) -> Self {
        Self {
            eta: vec![0.0; n],
            p: vec![0.0; n],
            w: vec![0.0; n],
            resid: vec![0.0; n],
            info: vec![0.0; m_max * m_max],
            score: vec![0.0; m_max],
            step: vec![0.0; m_max],
            tmp_x: vec![0.0; m_max],
            beta: vec![0.0; m_max],
            chol_l: vec![0.0; m_max * m_max],
            inv: vec![0.0; m_max * m_max],
            chol_y: vec![0.0; m_max],
        }
    }
}

struct VariantLogisticScratch {
    fit: LogisticScratch,
    g_col: Vec<f64>,
    init: Vec<f64>,
    keep: Vec<usize>,
    y_sub: Vec<f64>,
}

impl VariantLogisticScratch {
    fn new(n: usize, m_max: usize) -> Self {
        Self {
            fit: LogisticScratch::new(n, m_max),
            g_col: vec![0.0; n],
            init: vec![0.0; m_max],
            keep: Vec::new(),
            y_sub: Vec::new(),
        }
    }
}

/// 4-way unrolled weighted dot product `sum_i w[i] * a[i] * b[i]`.
#[inline]
fn wdot_f64(w: &[f64], a: &[f64], b: &[f64]) -> f64 {
    let (wc, wt) = w.as_chunks::<4>();
    let (ac, at) = a.as_chunks::<4>();
    let (bc, bt) = b.as_chunks::<4>();
    let (mut s0, mut s1, mut s2, mut s3) = (0.0, 0.0, 0.0, 0.0);
    for ((wi, ai), bi) in wc.iter().zip(ac).zip(bc) {
        s0 += wi[0] * ai[0] * bi[0];
        s1 += wi[1] * ai[1] * bi[1];
        s2 += wi[2] * ai[2] * bi[2];
        s3 += wi[3] * ai[3] * bi[3];
    }
    let mut s = (s0 + s1) + (s2 + s3);
    for ((&wi, &ai), &bi) in wt.iter().zip(at).zip(bt) {
        s += wi * ai * bi;
    }
    s
}

/// Const-generic register-resident IRLS / Firth logistic regression for small design matrices
/// (`M <= 8`). Fuses `eta`, `p`, `w`, and symmetric `info = X^T W X` into a single pass over
/// samples, and exploits symmetry of `inv` in the Firth leverage/score pass with zero heap
/// allocations per iteration.
fn fit_logistic_const<const M: usize>(
    x_cols: &[&[f64]],
    y: &[f64],
    init: &[f64],
    firth: bool,
    check_sep: bool,
    sc: &mut LogisticScratch,
) -> bool {
    let n = y.len();
    sc.p.resize(n, 0.0);
    sc.w.resize(n, 0.0);
    sc.beta.resize(M, 0.0);
    sc.inv.resize(M * M, 0.0);

    let xs: [&[f64]; M] = std::array::from_fn(|j| &x_cols[j][..n]);
    let mut beta = [0.0f64; M];
    beta.copy_from_slice(&init[..M]);
    let mut info: [[f64; M]; M];
    let mut chol_l = [[0.0f64; M]; M];
    let mut inv = [[0.0f64; M]; M];
    let mut chol_y = [0.0f64; M];
    let eta_buf = &mut sc.eta[..n];
    let p_buf = &mut sc.p[..n];
    let w_buf = &mut sc.w[..n];

    for _iter in 0..35 {
        // Compute linear predictor eta = X * beta, vectorized sigmoid+weights, then info = X^T W X.
        let b0 = beta[0];
        for (dst, &x0) in eta_buf.iter_mut().zip(xs[0]) {
            *dst = b0 * x0;
        }
        for (j, col) in xs.iter().enumerate().skip(1) {
            let bj = beta[j];
            for (dst, &xj) in eta_buf.iter_mut().zip(*col) {
                *dst += bj * xj;
            }
        }
        sigmoid_batch_clamped(eta_buf, p_buf, w_buf);
        info = [[0.0f64; M]; M];
        for i in 0..n {
            let wi = w_buf[i];
            let mut x = [0.0f64; M];
            for j in 0..M {
                x[j] = xs[j][i];
            }
            for r in 0..M {
                let wr = wi * x[r];
                for c in r..M {
                    info[r][c] += wr * x[c];
                }
            }
        }
        for r in 0..M {
            for c in (r + 1)..M {
                info[c][r] = info[r][c];
            }
        }
        if !invert_spd_into(
            info.as_flattened(),
            M,
            chol_l.as_flattened_mut(),
            inv.as_flattened_mut(),
            &mut chol_y,
        ) {
            return false;
        }

        let mut score = [0.0f64; M];
        if !firth {
            for i in 0..n {
                let resid = y[i] - p_buf[i];
                for j in 0..M {
                    score[j] += xs[j][i] * resid;
                }
            }
        } else {
            // Pre-scale off-diagonal entries of symmetric `inv` by 2 to halve FLOPs.
            let mut inv2 = [[0.0f64; M]; M];
            for r in 0..M {
                inv2[r][r] = inv[r][r];
                for c in (r + 1)..M {
                    inv2[r][c] = 2.0 * inv[r][c];
                }
            }
            for i in 0..n {
                let mut x = [0.0f64; M];
                for j in 0..M {
                    x[j] = xs[j][i];
                }
                let mut quad = 0.0f64;
                for r in 0..M {
                    let mut row_s = inv2[r][r] * x[r];
                    for c in (r + 1)..M {
                        row_s += inv2[r][c] * x[c];
                    }
                    quad += x[r] * row_s;
                }
                let pi = p_buf[i];
                let h_i = w_buf[i] * quad;
                let resid = y[i] - pi + h_i * (0.5 - pi);
                for j in 0..M {
                    score[j] += x[j] * resid;
                }
            }
        }

        let mut max_step = 0.0f64;
        let mut step = [0.0f64; M];
        for r in 0..M {
            let mut s = 0.0f64;
            for c in 0..M {
                s += inv[r][c] * score[c];
            }
            if !s.is_finite() {
                return false;
            }
            step[r] = s;
            max_step = max_step.max(s.abs());
        }
        // Step-halving clamp prevents divergence near separation.
        let scale = if max_step > 5.0 { 5.0 / max_step } else { 1.0 };
        for r in 0..M {
            beta[r] += scale * step[r];
        }
        if check_sep && !firth && M > 0 && beta[M - 1].abs() > 15.0 {
            return false; // signal variant separation -> trigger Firth fallback
        }
        if max_step < 1e-8 {
            // Recompute final Fisher information inverse at converged beta.
            let b0 = beta[0];
            for (dst, &x0) in eta_buf.iter_mut().zip(xs[0]) {
                *dst = b0 * x0;
            }
            for (j, col) in xs.iter().enumerate().skip(1) {
                let bj = beta[j];
                for (dst, &xj) in eta_buf.iter_mut().zip(*col) {
                    *dst += bj * xj;
                }
            }
            sigmoid_batch_clamped(eta_buf, p_buf, w_buf);
            info = [[0.0f64; M]; M];
            #[allow(clippy::needless_range_loop)]
            for i in 0..n {
                let wi = w_buf[i];
                let mut x = [0.0f64; M];
                for j in 0..M {
                    x[j] = xs[j][i];
                }
                for r in 0..M {
                    let wr = wi * x[r];
                    for c in r..M {
                        info[r][c] += wr * x[c];
                    }
                }
            }
            for r in 0..M {
                for c in (r + 1)..M {
                    info[c][r] = info[r][c];
                }
            }
            if !invert_spd_into(
                info.as_flattened(),
                M,
                chol_l.as_flattened_mut(),
                inv.as_flattened_mut(),
                &mut chol_y,
            ) {
                return false;
            }
            sc.beta[..M].copy_from_slice(&beta);
            sc.inv[..M * M].copy_from_slice(inv.as_flattened());
            return true;
        }
    }
    false
}

/// Fit logistic regression with optional Firth penalised likelihood via IRLS.
/// On success returns `true` with converged coefficients in `sc.beta[..m]` and
/// inverse Fisher information in `sc.inv[..m * m]`.
fn fit_logistic(
    x_cols: &[&[f64]],
    y: &[f64],
    init: &[f64],
    firth: bool,
    check_sep: bool,
    sc: &mut LogisticScratch,
) -> bool {
    let m = x_cols.len();
    match m {
        1 => return fit_logistic_const::<1>(x_cols, y, init, firth, check_sep, sc),
        2 => return fit_logistic_const::<2>(x_cols, y, init, firth, check_sep, sc),
        3 => return fit_logistic_const::<3>(x_cols, y, init, firth, check_sep, sc),
        4 => return fit_logistic_const::<4>(x_cols, y, init, firth, check_sep, sc),
        5 => return fit_logistic_const::<5>(x_cols, y, init, firth, check_sep, sc),
        6 => return fit_logistic_const::<6>(x_cols, y, init, firth, check_sep, sc),
        7 => return fit_logistic_const::<7>(x_cols, y, init, firth, check_sep, sc),
        8 => return fit_logistic_const::<8>(x_cols, y, init, firth, check_sep, sc),
        _ => {}
    }

    let n = y.len();
    sc.eta.resize(n, 0.0);
    sc.p.resize(n, 0.0);
    sc.w.resize(n, 0.0);
    sc.resid.resize(n, 0.0);
    sc.info.resize(m * m, 0.0);
    sc.score.resize(m, 0.0);
    sc.step.resize(m, 0.0);
    sc.tmp_x.resize(m, 0.0);
    sc.beta.resize(m, 0.0);
    sc.chol_l.resize(m * m, 0.0);
    sc.inv.resize(m * m, 0.0);
    sc.chol_y.resize(m, 0.0);
    sc.beta[..m].copy_from_slice(&init[..m]);

    for _iter in 0..35 {
        // Compute linear predictor `eta = sum_j beta[j] * x_cols[j]` column-by-column (SIMD axpy).
        let b0 = sc.beta[0];
        for (dst, &x0) in sc.eta[..n].iter_mut().zip(x_cols[0]) {
            *dst = b0 * x0;
        }
        for (j, &col) in x_cols.iter().enumerate().skip(1) {
            let bj = sc.beta[j];
            for (dst, &xj) in sc.eta[..n].iter_mut().zip(col) {
                *dst += bj * xj;
            }
        }
        sigmoid_batch_clamped(&sc.eta[..n], &mut sc.p[..n], &mut sc.w[..n]);
        let info = &mut sc.info[..m * m];
        info.fill(0.0);
        for r in 0..m {
            let cr = x_cols[r];
            for c in r..m {
                let s = wdot_f64(&sc.w[..n], cr, x_cols[c]);
                info[r * m + c] = s;
                info[c * m + r] = s;
            }
        }
        if !invert_spd_into(
            &sc.info[..m * m],
            m,
            &mut sc.chol_l[..m * m],
            &mut sc.inv[..m * m],
            &mut sc.chol_y[..m],
        ) {
            return false;
        }
        let inv = &sc.inv[..m * m];
        let score = &mut sc.score[..m];
        if !firth {
            for i in 0..n {
                sc.resid[i] = y[i] - sc.p[i];
            }
            for (j, &col) in x_cols.iter().enumerate() {
                score[j] = dot_f64(col, &sc.resid[..n]);
            }
        } else {
            score.fill(0.0);
            for i in 0..n {
                for (j, &col) in x_cols.iter().enumerate() {
                    sc.tmp_x[j] = col[i];
                }
                let mut quad = 0.0f64;
                for r in 0..m {
                    let xr = sc.tmp_x[r];
                    let inv_r = &inv[r * m..(r + 1) * m];
                    let mut row_s = inv_r[r] * xr;
                    for c in (r + 1)..m {
                        row_s += 2.0 * inv_r[c] * sc.tmp_x[c];
                    }
                    quad += xr * row_s;
                }
                let pi = sc.p[i];
                let h_i = sc.w[i] * quad;
                let resid = y[i] - pi + h_i * (0.5 - pi);
                for j in 0..m {
                    score[j] += sc.tmp_x[j] * resid;
                }
            }
        }
        let mut max_step = 0.0f64;
        let step = &mut sc.step[..m];
        for r in 0..m {
            let s = dot_f64(&inv[r * m..(r + 1) * m], score);
            if !s.is_finite() {
                return false;
            }
            step[r] = s;
            max_step = max_step.max(s.abs());
        }
        // Step-halving clamp prevents divergence near separation.
        let scale = if max_step > 5.0 { 5.0 / max_step } else { 1.0 };
        for r in 0..m {
            sc.beta[r] += scale * step[r];
        }
        if check_sep && !firth && m > 0 && sc.beta[m - 1].abs() > 15.0 {
            return false; // signal variant separation -> trigger Firth fallback
        }
        if max_step < 1e-8 {
            // Recompute final Fisher information inverse at converged beta.
            let b0 = sc.beta[0];
            for (dst, &x0) in sc.eta[..n].iter_mut().zip(x_cols[0]) {
                *dst = b0 * x0;
            }
            for (j, &col) in x_cols.iter().enumerate().skip(1) {
                let bj = sc.beta[j];
                for (dst, &xj) in sc.eta[..n].iter_mut().zip(col) {
                    *dst += bj * xj;
                }
            }
            sigmoid_batch_clamped(&sc.eta[..n], &mut sc.p[..n], &mut sc.w[..n]);
            let info = &mut sc.info[..m * m];
            info.fill(0.0);
            for r in 0..m {
                let cr = x_cols[r];
                for c in r..m {
                    let s = wdot_f64(&sc.w[..n], cr, x_cols[c]);
                    info[r * m + c] = s;
                    info[c * m + r] = s;
                }
            }
            return invert_spd_into(
                &sc.info[..m * m],
                m,
                &mut sc.chol_l[..m * m],
                &mut sc.inv[..m * m],
                &mut sc.chol_y[..m],
            );
        }
    }
    false
}

/// Binary-trait logistic regression GWAS via IRLS with automatic Firth penalised
/// likelihood fallback on complete/quasi-complete separation.
///
/// Uses an orthonormalised covariate basis (handling collinear and differently scaled
/// covariates cleanly). Reports Wald *z*-test p-values (`b / se`); under severe separation
/// Wald p-values are conservative relative to Firth penalised LRT p-values.
///
/// * `dosages`: row-major `(n_variants, n_samples)` diploid dosages (`0, 1, 2`, negative = missing)
/// * `y`: binary outcomes in `{0.0, 1.0}` of length `n_samples`
/// * `covars`: optional row-major `(n_samples, n_cov)` finite covariates (an intercept is always added)
/// * `always_firth`: force Firth penalised likelihood for every variant
#[allow(clippy::too_many_arguments)]
pub fn gwas_logistic(
    dosages: &[i8],
    n_variants: usize,
    n_samples: usize,
    y: &[f64],
    covars: Option<&[f64]>,
    n_cov: usize,
    always_firth: bool,
) -> Result<GwasLogisticResult> {
    let expected_g = n_variants
        .checked_mul(n_samples)
        .ok_or("dosage matrix shape overflow")?;
    if dosages.len() != expected_g {
        return Err("invalid dosage matrix shape".into());
    }
    if y.len() != n_samples || n_samples == 0 {
        return Err("invalid binary phenotype length".into());
    }
    if y.iter().any(|&v| v != 0.0 && v != 1.0) {
        return Err("gwas_logistic expects binary phenotypes in {0.0, 1.0}".into());
    }
    // Validate finiteness + shape and build unit-RMS orthogonal basis (`Q^T Q = N * I`)
    // so intercept & covariate coefficients remain O(1) independent of cohort size N.
    let mut base_cols = orthonormalize_covars(covars, n_samples, n_cov)?;
    let sqrt_n = (n_samples as f64).sqrt();
    for col in &mut base_cols {
        for x in col.iter_mut() {
            *x *= sqrt_n;
        }
    }
    let p_mean = y.iter().sum::<f64>() / n_samples as f64;
    if p_mean <= 0.0 || p_mean >= 1.0 {
        return Err("binary phenotype has no variation (all 0 or all 1)".into());
    }
    let mut null_init = vec![0.0f64; base_cols.len()];
    null_init[0] = (p_mean / (1.0 - p_mean)).ln();
    let base_refs: Vec<&[f64]> = base_cols.iter().map(Vec::as_slice).collect();
    let m_max = base_cols.len() + 1;
    let mut null_sc = LogisticScratch::new(n_samples, m_max);
    let null_beta = if fit_logistic(&base_refs, y, &null_init, false, false, &mut null_sc) {
        null_sc.beta[..base_cols.len()].to_vec()
    } else {
        null_init
    };

    let mut beta = vec![f64::NAN; n_variants];
    let mut se = vec![f64::NAN; n_variants];
    let mut z_stat = vec![f64::NAN; n_variants];
    let mut p_value = vec![f64::NAN; n_variants];
    let mut n_called = vec![0u64; n_variants];
    let mut af = vec![f64::NAN; n_variants];
    let mut firth_used = vec![false; n_variants];

    let eval_chunk = |v_start: usize,
                      b_s: &mut [f64],
                      se_s: &mut [f64],
                      z_s: &mut [f64],
                      p_s: &mut [f64],
                      nc_s: &mut [u64],
                      af_s: &mut [f64],
                      firth_s: &mut [bool]|
     -> Result<()> {
        let mut sc = VariantLogisticScratch::new(n_samples, m_max);
        let count_v = nc_s.len();
        for lv in 0..count_v {
            let v = v_start + lv;
            let row = &dosages[v * n_samples..(v + 1) * n_samples];
            let mut called = 0u64;
            let mut sum_g = 0u64;
            let mut min_g = i8::MAX;
            let mut max_g = i8::MIN;
            for &g in row {
                if g > 2 {
                    return Err("gwas_logistic expects diploid dosages in 0, 1, 2, or <0".into());
                }
                if g >= 0 {
                    called += 1;
                    sum_g += g as u64;
                    min_g = min_g.min(g);
                    max_g = max_g.max(g);
                }
            }
            let af_v = if called > 0 {
                (sum_g as f64) / (2.0 * called as f64)
            } else {
                f64::NAN
            };
            nc_s[lv] = called;
            af_s[lv] = af_v;
            if (called as usize) < 2 || min_g == max_g {
                continue;
            }

            let run_fit = |cols_ref: &[&[f64]],
                           y_slice: &[f64],
                           init: &[f64],
                           fit_sc: &mut LogisticScratch| {
                if always_firth {
                    (
                        fit_logistic(cols_ref, y_slice, init, true, false, fit_sc),
                        true,
                    )
                } else if fit_logistic(cols_ref, y_slice, init, false, true, fit_sc) {
                    (true, false)
                } else {
                    (
                        fit_logistic(cols_ref, y_slice, init, true, false, fit_sc),
                        true,
                    )
                }
            };

            let (ok, used_firth, m) = if called as usize == n_samples {
                if (called as usize) <= base_cols.len() + 1 {
                    continue;
                }
                sc.g_col.resize(n_samples, 0.0);
                for (dst, &g) in sc.g_col.iter_mut().zip(row) {
                    *dst = f64::from(g);
                }
                sc.init.resize(null_beta.len() + 1, 0.0);
                sc.init[..null_beta.len()].copy_from_slice(&null_beta);
                sc.init[null_beta.len()] = 0.0;
                let m = base_refs.len() + 1;
                let (ok, uf) = if m <= 8 {
                    let mut stack_cols: [&[f64]; 8] = [&[]; 8];
                    stack_cols[..base_refs.len()].copy_from_slice(&base_refs);
                    stack_cols[base_refs.len()] = &sc.g_col;
                    run_fit(&stack_cols[..m], y, &sc.init, &mut sc.fit)
                } else {
                    let mut cols_ref: Vec<&[f64]> = Vec::with_capacity(m);
                    cols_ref.extend_from_slice(&base_refs);
                    cols_ref.push(&sc.g_col);
                    run_fit(&cols_ref, y, &sc.init, &mut sc.fit)
                };
                (ok, uf, m)
            } else {
                sc.keep.clear();
                sc.keep.extend(
                    row.iter()
                        .enumerate()
                        .filter_map(|(i, &g)| (g >= 0).then_some(i)),
                );
                let mut cols = orthonormalize_subset(covars, n_cov, &sc.keep);
                if sc.keep.len() <= cols.len() + 1 {
                    continue;
                }
                let sq_k = (sc.keep.len() as f64).sqrt();
                for col in &mut cols {
                    for x in col.iter_mut() {
                        *x *= sq_k;
                    }
                }
                sc.y_sub.clear();
                sc.y_sub.extend(sc.keep.iter().map(|&i| y[i]));
                let y_sum: f64 = sc.y_sub.iter().sum();
                if y_sum <= 0.0 || y_sum >= sc.y_sub.len() as f64 {
                    continue;
                }
                let p_sub = y_sum / sc.y_sub.len() as f64;
                sc.init.resize(cols.len() + 1, 0.0);
                sc.init.fill(0.0);
                sc.init[0] = (p_sub / (1.0 - p_sub)).ln();
                sc.g_col.clear();
                sc.g_col.extend(sc.keep.iter().map(|&i| f64::from(row[i])));
                let mut cols_ref: Vec<&[f64]> = Vec::with_capacity(cols.len() + 1);
                cols_ref.extend(cols.iter().map(Vec::as_slice));
                cols_ref.push(&sc.g_col);
                let m = cols_ref.len();
                let (ok, uf) = run_fit(&cols_ref, &sc.y_sub, &sc.init, &mut sc.fit);
                (ok, uf, m)
            };
            firth_s[lv] = used_firth;
            if !ok {
                continue;
            }
            let b = sc.fit.beta[m - 1];
            let var = sc.fit.inv[(m - 1) * m + (m - 1)];
            let se_v = if var > 0.0 { var.sqrt() } else { f64::NAN };
            let z_v = if se_v.is_finite() && se_v > 0.0 {
                b / se_v
            } else {
                f64::NAN
            };
            b_s[lv] = b;
            se_s[lv] = se_v;
            z_s[lv] = z_v;
            p_s[lv] = z_pvalue_two_sided(z_v);
        }
        Ok(())
    };

    const CHUNK_V: usize = 32;
    let pb = crate::progress::Task::bar(n_variants as u64, "gwas_logistic", "variants");
    #[cfg(feature = "parallel")]
    if n_variants >= CHUNK_V {
        use rayon::prelude::*;
        beta.par_chunks_mut(CHUNK_V)
            .zip(se.par_chunks_mut(CHUNK_V))
            .zip(z_stat.par_chunks_mut(CHUNK_V))
            .zip(p_value.par_chunks_mut(CHUNK_V))
            .zip(n_called.par_chunks_mut(CHUNK_V))
            .zip(af.par_chunks_mut(CHUNK_V))
            .zip(firth_used.par_chunks_mut(CHUNK_V))
            .enumerate()
            .try_for_each(|(ci, ((((((bs, ses), zs), ps), ncs), afs), fs))| {
                let n = ncs.len() as u64;
                eval_chunk(ci * CHUNK_V, bs, ses, zs, ps, ncs, afs, fs)?;
                pb.inc(n);
                Ok::<(), Box<dyn std::error::Error + Send + Sync>>(())
            })?;
    } else {
        eval_chunk(
            0,
            &mut beta,
            &mut se,
            &mut z_stat,
            &mut p_value,
            &mut n_called,
            &mut af,
            &mut firth_used,
        )?;
        pb.inc(n_variants as u64);
    }
    #[cfg(not(feature = "parallel"))]
    {
        let _ = CHUNK_V;
        eval_chunk(
            0,
            &mut beta,
            &mut se,
            &mut z_stat,
            &mut p_value,
            &mut n_called,
            &mut af,
            &mut firth_used,
        )?;
        pb.inc(n_variants as u64);
    }

    Ok(GwasLogisticResult {
        n_variants,
        beta,
        se,
        z_stat,
        p_value,
        n_called,
        af,
        firth_used,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ref_ln_gamma(x: f64) -> f64 {
        const COEFFS: [f64; 9] = [
            0.999_999_999_999_809_9,
            676.520_368_121_885_1,
            -1_259.139_216_722_402_8,
            771.323_428_777_653_1,
            -176.615_029_162_140_6,
            12.507_343_278_686_905,
            -0.138_571_095_265_720_12,
            9.984_369_578_019_572e-6,
            1.505_632_735_149_311_6e-7,
        ];
        if x < 0.5 {
            return std::f64::consts::PI.ln()
                - (std::f64::consts::PI * x).sin().ln()
                - ref_ln_gamma(1.0 - x);
        }
        let xm = x - 1.0;
        let mut sum = COEFFS[0];
        for (i, &c) in COEFFS[1..].iter().enumerate() {
            sum += c / (xm + (i as f64) + 1.0);
        }
        let t = xm + 7.5;
        0.5 * (2.0 * std::f64::consts::PI).ln() + (xm + 0.5) * t.ln() - t + sum.ln()
    }

    fn ref_erfc(x: f64) -> f64 {
        let ax = x.abs();
        let res = if ax < 2.0 {
            let x2 = ax * ax;
            let mut term = ax;
            let mut sum = term;
            for k in 1..200 {
                term *= x2 / (k as f64 + 0.5);
                sum += term;
                if term <= sum * 1e-16 {
                    break;
                }
            }
            let erf = (2.0 / std::f64::consts::PI.sqrt()) * (-x2).exp() * sum;
            (1.0 - erf).max(0.0)
        } else {
            let mut f = ax;
            let mut c = f;
            let mut d = 0.0f64;
            for k in 1..200 {
                let a = 0.5 * k as f64;
                d = ax + a * d;
                if d.abs() < 1e-300 {
                    d = 1e-300;
                }
                c = ax + a / c;
                if c.abs() < 1e-300 {
                    c = 1e-300;
                }
                d = 1.0 / d;
                let del = c * d;
                f *= del;
                if (del - 1.0).abs() <= 1e-15 {
                    break;
                }
            }
            ((-ax * ax).exp() / (std::f64::consts::PI.sqrt() * f)).max(0.0)
        };
        if x < 0.0 { 2.0 - res } else { res }
    }

    #[test]
    fn ln_gamma_and_z_pvalue_match_reference() {
        for &x in &[
            0.01, 0.1, 0.49, 0.5, 0.51, 1.0, 1.5, 2.0, 3.7, 5.99, 6.0, 6.01, 9.99, 10.0, 10.01,
            50.0, 200.0, 500.0,
        ] {
            let got = ln_gamma(x);
            let exp = ref_ln_gamma(x);
            let tol = 1e-13 * exp.abs().max(1.0);
            assert!((got - exp).abs() <= tol, "x={x}: got={got} exp={exp}");
        }
        assert_eq!(ln_gamma(f64::INFINITY), f64::INFINITY);
        assert!(ln_gamma(f64::NAN).is_nan());

        let mut prev = 1.0f64;
        for i in 0..=400 {
            let z = (i as f64) * 0.1;
            let got = z_pvalue_two_sided(z);
            let exp = ref_erfc(z * std::f64::consts::FRAC_1_SQRT_2).clamp(0.0, 1.0);
            assert!(
                got.is_finite() && (0.0..=1.0).contains(&got),
                "z={z}: got={got}"
            );
            assert!(
                got <= prev + 1e-15,
                "non-monotonic at z={z}: {got} > {prev}"
            );
            prev = got;
            if exp > 1e-300 {
                let rel = (got - exp).abs() / exp;
                assert!(rel < 1e-11, "z={z}: got={got:e} exp={exp:e} rel={rel:e}");
            } else {
                assert!(got < 1e-299, "z={z}: got={got:e}");
            }
            assert_eq!(z_pvalue_two_sided(-z), got);
        }
        assert_eq!(z_pvalue_two_sided(f64::INFINITY), 0.0);
        assert_eq!(z_pvalue_two_sided(f64::NEG_INFINITY), 0.0);
        assert!(z_pvalue_two_sided(f64::NAN).is_nan());
    }
}
