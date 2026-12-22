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

/// Lanczos approximation to `ln(Gamma(x))` for `x > 0` (`< 1e-14` relative error).
pub(crate) fn ln_gamma(x: f64) -> f64 {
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
            - ln_gamma(1.0 - x);
    }
    let xm = x - 1.0;
    let mut sum = COEFFS[0];
    for (i, &c) in COEFFS[1..].iter().enumerate() {
        sum += c / (xm + (i as f64) + 1.0);
    }
    let t = xm + 7.5;
    0.5 * (2.0 * std::f64::consts::PI).ln() + (xm + 0.5) * t.ln() - t + sum.ln()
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
    let x = df / (df + t * t);
    betai(0.5 * df, 0.5, x).clamp(0.0, 1.0)
}

/// Complementary error function `erfc(x)` using Cody's/Abramowitz-Stegun high-precision fit
/// (accurate to ~1e-15 across all real inputs).
fn erfc_approx(x: f64) -> f64 {
    let ax = x.abs();
    // Exact power series near 0; continued fraction for tail -> < 1e-14 everywhere.
    let res = if ax < 2.0 {
        // erfc(x) = 1 - erf(x), erf via Taylor series of exp(-x^2) * sum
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
        // Continued fraction for erfc(x) (Lentz)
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

/// Exact two-sided standard normal *z* p-value.
#[inline]
pub fn z_pvalue_two_sided(z: f64) -> f64 {
    if z.is_nan() {
        return f64::NAN;
    }
    if z.is_infinite() {
        return 0.0;
    }
    erfc_approx(z.abs() * std::f64::consts::FRAC_1_SQRT_2).clamp(0.0, 1.0)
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

/// Invert symmetric positive-definite matrix `A` (`m x m`) via single Cholesky factor (`O(m^3)`).
fn invert_spd(a: &[f64], m: usize) -> Option<Vec<f64>> {
    let l = cholesky_spd(a, m)?;
    let mut inv = vec![0.0f64; m * m];
    let mut e = vec![0.0f64; m];
    for j in 0..m {
        e[j] = 1.0;
        let col = solve_cholesky(&l, &e, m);
        e[j] = 0.0;
        for i in 0..m {
            inv[i * m + j] = col[i];
        }
    }
    Some(inv)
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

    type VariantOlsRow = (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, u64, f64);
    let eval_variant = |v: usize| -> Result<VariantOlsRow> {
        let row = &dosages[v * n_samples..(v + 1) * n_samples];
        let mut betas = vec![f64::NAN; n_traits];
        let mut ses = vec![f64::NAN; n_traits];
        let mut ts = vec![f64::NAN; n_traits];
        let mut ps = vec![f64::NAN; n_traits];

        let mut called = 0u64;
        let mut sum_g = 0.0f64;
        for &g in row {
            if g > 2 {
                return Err("gwas_linear expects diploid dosages in 0, 1, 2, or <0".into());
            }
            if g >= 0 {
                called += 1;
                sum_g += g as f64;
            }
        }
        let af = if called > 0 {
            sum_g / (2.0 * called as f64)
        } else {
            f64::NAN
        };
        if called as usize == n_samples {
            // Fast complete-cohort FWL path.
            let mut g_perp: Vec<f64> = row.iter().map(|&g| g as f64).collect();
            for q in &q_cols {
                let proj = dot_f64(q, &g_perp);
                for (gi, &qi) in g_perp.iter_mut().zip(q) {
                    *gi -= proj * qi;
                }
            }
            let g_ss = dot_f64(&g_perp, &g_perp);
            if g_ss > 1e-12 {
                let inv_gss = 1.0 / g_ss;
                for t in 0..n_traits {
                    let gty = dot_f64(&g_perp, &y_perp[t]);
                    let b = gty * inv_gss;
                    let rss = (y_ss[t] - b * gty).max(0.0);
                    let se = (rss / (df_complete_f * g_ss)).sqrt();
                    let (tstat, pval) = if se > 0.0 {
                        let ts_v = b / se;
                        (ts_v, t_pvalue_two_sided(ts_v, df_complete_f))
                    } else if b == 0.0 {
                        (f64::NAN, f64::NAN)
                    } else {
                        (f64::INFINITY * b.signum(), 0.0)
                    };
                    betas[t] = b;
                    ses[t] = se;
                    ts[t] = tstat;
                    ps[t] = pval;
                }
            }
        } else if called as usize > 2 {
            // Exact rank-safe FWL regression on non-missing samples (matches complete-cohort QR).
            let keep: Vec<usize> = row
                .iter()
                .enumerate()
                .filter_map(|(i, &g)| (g >= 0).then_some(i))
                .collect();
            let q_sub = orthonormalize_subset(covars, n_cov, &keep);
            let sub_rank = q_sub.len();
            if keep.len() > sub_rank + 1 {
                let df_f = (keep.len() - sub_rank - 1) as f64;
                let mut g_perp: Vec<f64> = keep.iter().map(|&i| row[i] as f64).collect();
                for q in &q_sub {
                    let proj = dot_f64(q, &g_perp);
                    for (gi, &qi) in g_perp.iter_mut().zip(q) {
                        *gi -= proj * qi;
                    }
                }
                let g_ss = dot_f64(&g_perp, &g_perp);
                if g_ss > 1e-12 {
                    let inv_gss = 1.0 / g_ss;
                    for t in 0..n_traits {
                        let mut yt: Vec<f64> = keep.iter().map(|&i| y[i * n_traits + t]).collect();
                        for q in &q_sub {
                            let proj = dot_f64(q, &yt);
                            for (yi, &qi) in yt.iter_mut().zip(q) {
                                *yi -= proj * qi;
                            }
                        }
                        let y_ss_t = dot_f64(&yt, &yt);
                        let gty = dot_f64(&g_perp, &yt);
                        let b = gty * inv_gss;
                        let rss = (y_ss_t - b * gty).max(0.0);
                        let se = (rss / (df_f * g_ss)).sqrt();
                        let (tstat, pval) = if se > 0.0 {
                            let ts_v = b / se;
                            (ts_v, t_pvalue_two_sided(ts_v, df_f))
                        } else if b == 0.0 {
                            (f64::NAN, f64::NAN)
                        } else {
                            (f64::INFINITY * b.signum(), 0.0)
                        };
                        betas[t] = b;
                        ses[t] = se;
                        ts[t] = tstat;
                        ps[t] = pval;
                    }
                }
            }
        }
        Ok((betas, ses, ts, ps, called, af))
    };

    #[cfg(feature = "parallel")]
    let per_var: Vec<_> = if n_variants >= 64 {
        use rayon::prelude::*;
        (0..n_variants)
            .into_par_iter()
            .map(eval_variant)
            .collect::<Result<Vec<_>>>()?
    } else {
        (0..n_variants)
            .map(eval_variant)
            .collect::<Result<Vec<_>>>()?
    };
    #[cfg(not(feature = "parallel"))]
    let per_var: Vec<_> = (0..n_variants)
        .map(eval_variant)
        .collect::<Result<Vec<_>>>()?;

    let total = n_variants * n_traits;
    let mut beta = Vec::with_capacity(total);
    let mut se = Vec::with_capacity(total);
    let mut t_stat = Vec::with_capacity(total);
    let mut p_value = Vec::with_capacity(total);
    let mut n_called = Vec::with_capacity(n_variants);
    let mut af = Vec::with_capacity(n_variants);
    for (b, s, t, p, nc, a) in per_var {
        beta.extend(b);
        se.extend(s);
        t_stat.extend(t);
        p_value.extend(p);
        n_called.push(nc);
        af.push(a);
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

#[inline]
fn sigmoid(x: f64) -> f64 {
    if x >= 0.0 {
        let e = (-x).exp();
        1.0 / (1.0 + e)
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

/// Fit logistic regression with optional Firth penalised likelihood via IRLS.
/// Returns `(beta, info_inv)` for design `x` (column-major `m x n`).
fn fit_logistic(
    x_cols: &[Vec<f64>],
    y: &[f64],
    init: &[f64],
    firth: bool,
    check_sep: bool,
) -> Option<(Vec<f64>, Vec<f64>)> {
    let m = x_cols.len();
    let n = y.len();
    let mut beta = init.to_vec();
    let mut p = vec![0.0f64; n];
    let mut w = vec![0.0f64; n];
    let mut info = vec![0.0f64; m * m];
    let mut score = vec![0.0f64; m];
    let mut tmp_x = vec![0.0f64; m];

    for _iter in 0..35 {
        for i in 0..n {
            let mut eta = 0.0f64;
            for (j, col) in x_cols.iter().enumerate() {
                eta += beta[j] * col[i];
            }
            let pi = sigmoid(eta.clamp(-30.0, 30.0));
            p[i] = pi;
            w[i] = (pi * (1.0 - pi)).max(1e-12);
        }
        info.fill(0.0);
        for r in 0..m {
            for c in r..m {
                let mut s = 0.0f64;
                let cr = &x_cols[r];
                let cc = &x_cols[c];
                for i in 0..n {
                    s += w[i] * cr[i] * cc[i];
                }
                info[r * m + c] = s;
                info[c * m + r] = s;
            }
        }
        let inv = invert_spd(&info, m)?;
        score.fill(0.0);
        for i in 0..n {
            let adj = if firth {
                // Hat-matrix diagonal h_i = w_i * x_i^T I^{-1} x_i.
                for (j, col) in x_cols.iter().enumerate() {
                    tmp_x[j] = col[i];
                }
                let mut quad = 0.0f64;
                for r in 0..m {
                    let mut row_s = 0.0f64;
                    for c in 0..m {
                        row_s += inv[r * m + c] * tmp_x[c];
                    }
                    quad += tmp_x[r] * row_s;
                }
                let h_i = w[i] * quad;
                h_i * (0.5 - p[i])
            } else {
                0.0
            };
            let resid = y[i] - p[i] + adj;
            for (j, col) in x_cols.iter().enumerate() {
                score[j] += col[i] * resid;
            }
        }
        let mut max_step = 0.0f64;
        let mut step = vec![0.0f64; m];
        for r in 0..m {
            let mut s = 0.0f64;
            for c in 0..m {
                s += inv[r * m + c] * score[c];
            }
            if !s.is_finite() {
                return None;
            }
            step[r] = s;
            max_step = max_step.max(s.abs());
        }
        // Step-halving clamp prevents divergence near separation.
        let scale = if max_step > 5.0 { 5.0 / max_step } else { 1.0 };
        for r in 0..m {
            beta[r] += scale * step[r];
        }
        if check_sep && !firth && beta.last().is_some_and(|b| b.abs() > 15.0) {
            return None; // signal variant separation -> trigger Firth fallback
        }
        if max_step < 1e-8 {
            // Recompute final Fisher information inverse at converged beta.
            for i in 0..n {
                let mut eta = 0.0f64;
                for (j, col) in x_cols.iter().enumerate() {
                    eta += beta[j] * col[i];
                }
                let pi = sigmoid(eta.clamp(-30.0, 30.0));
                w[i] = (pi * (1.0 - pi)).max(1e-12);
            }
            info.fill(0.0);
            for r in 0..m {
                for c in r..m {
                    let mut s = 0.0f64;
                    let cr = &x_cols[r];
                    let cc = &x_cols[c];
                    for i in 0..n {
                        s += w[i] * cr[i] * cc[i];
                    }
                    info[r * m + c] = s;
                    info[c * m + r] = s;
                }
            }
            let final_inv = invert_spd(&info, m)?;
            return Some((beta, final_inv));
        }
    }
    None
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
    let null_beta = fit_logistic(&base_cols, y, &null_init, false, false)
        .map(|(b, _)| b)
        .unwrap_or(null_init);

    let eval_variant = |v: usize| -> Result<(f64, f64, f64, f64, u64, f64, bool)> {
        let row = &dosages[v * n_samples..(v + 1) * n_samples];
        let mut called = 0u64;
        let mut sum_g = 0.0f64;
        for &g in row {
            if g > 2 {
                return Err("gwas_logistic expects diploid dosages in 0, 1, 2, or <0".into());
            }
            if g >= 0 {
                called += 1;
                sum_g += g as f64;
            }
        }
        let af = if called > 0 {
            sum_g / (2.0 * called as f64)
        } else {
            f64::NAN
        };
        if (called as usize) <= base_cols.len() + 1 {
            return Ok((f64::NAN, f64::NAN, f64::NAN, f64::NAN, called, af, false));
        }

        let (x_cols, y_sub, init): (Vec<Vec<f64>>, Vec<f64>, Vec<f64>) =
            if called as usize == n_samples {
                let mut cols = base_cols.clone();
                cols.push(row.iter().map(|&g| g as f64).collect());
                let mut ini = null_beta.clone();
                ini.push(0.0);
                (cols, y.to_vec(), ini)
            } else {
                let keep: Vec<usize> = row
                    .iter()
                    .enumerate()
                    .filter_map(|(i, &g)| (g >= 0).then_some(i))
                    .collect();
                let mut cols = orthonormalize_subset(covars, n_cov, &keep);
                let sq_k = (keep.len() as f64).sqrt();
                for col in &mut cols {
                    for x in col.iter_mut() {
                        *x *= sq_k;
                    }
                }
                let ys: Vec<f64> = keep.iter().map(|&i| y[i]).collect();
                let y_sum: f64 = ys.iter().sum();
                if y_sum <= 0.0 || y_sum >= ys.len() as f64 {
                    return Ok((f64::NAN, f64::NAN, f64::NAN, f64::NAN, called, af, false));
                }
                let p_sub = y_sum / ys.len() as f64;
                let mut ini = vec![0.0f64; cols.len() + 1];
                ini[0] = (p_sub / (1.0 - p_sub)).ln();
                cols.push(keep.iter().map(|&i| row[i] as f64).collect());
                (cols, ys, ini)
            };
        let g_col = x_cols.last().unwrap();
        let g0 = g_col[0];
        if g_col.iter().all(|&x| x == g0) {
            return Ok((f64::NAN, f64::NAN, f64::NAN, f64::NAN, called, af, false));
        }
        let y_sum: f64 = y_sub.iter().sum();
        if y_sum <= 0.0 || y_sum >= y_sub.len() as f64 {
            return Ok((f64::NAN, f64::NAN, f64::NAN, f64::NAN, called, af, false));
        }
        let m = x_cols.len();
        let (fit, used_firth) = if always_firth {
            (fit_logistic(&x_cols, &y_sub, &init, true, false), true)
        } else if let Some(res) = fit_logistic(&x_cols, &y_sub, &init, false, true) {
            (Some(res), false)
        } else {
            (fit_logistic(&x_cols, &y_sub, &init, true, false), true)
        };
        let Some((coef, inv)) = fit else {
            return Ok((
                f64::NAN,
                f64::NAN,
                f64::NAN,
                f64::NAN,
                called,
                af,
                used_firth,
            ));
        };
        let b = coef[m - 1];
        let var = inv[(m - 1) * m + (m - 1)];
        let se = if var > 0.0 { var.sqrt() } else { f64::NAN };
        let z = if se.is_finite() && se > 0.0 {
            b / se
        } else {
            f64::NAN
        };
        let p = z_pvalue_two_sided(z);
        Ok((b, se, z, p, called, af, used_firth))
    };

    #[cfg(feature = "parallel")]
    let per_var: Vec<_> = if n_variants >= 32 {
        use rayon::prelude::*;
        (0..n_variants)
            .into_par_iter()
            .map(eval_variant)
            .collect::<Result<Vec<_>>>()?
    } else {
        (0..n_variants)
            .map(eval_variant)
            .collect::<Result<Vec<_>>>()?
    };
    #[cfg(not(feature = "parallel"))]
    let per_var: Vec<_> = (0..n_variants)
        .map(eval_variant)
        .collect::<Result<Vec<_>>>()?;

    let mut beta = Vec::with_capacity(n_variants);
    let mut se = Vec::with_capacity(n_variants);
    let mut z_stat = Vec::with_capacity(n_variants);
    let mut p_value = Vec::with_capacity(n_variants);
    let mut n_called = Vec::with_capacity(n_variants);
    let mut af = Vec::with_capacity(n_variants);
    let mut firth_used = Vec::with_capacity(n_variants);
    for (b, s, z, p, nc, a, f) in per_var {
        beta.push(b);
        se.push(s);
        z_stat.push(z);
        p_value.push(p);
        n_called.push(nc);
        af.push(a);
        firth_used.push(f);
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
