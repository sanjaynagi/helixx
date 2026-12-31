//! Polygenic Risk Score (**PRS**) estimation:
//!
//! * **Clumping + Thresholding (`prs_ct_tune`)** across a grid of `(p_thresh, r2_thresh)`
//!   thresholds, picking the highest validation `R²` (`corr(y_val, score)²`).
//! * **Ridge / SBLUP shrinkage estimation (`prs_ridge`)**: exact primal
//!   `(G^T G + λ I) β = G^T y` when `M <= N` and Woodbury dual `G^T (G G^T + λ I)^{-1} y`
//!   when `M > N` (reusing SIMD-blocked [`symmetric_gram`]).
use crate::{Result, dot_f64, gwas, ld, symmetric_gram};

/// Fitted C+T PRS model.
#[derive(Debug, Clone)]
pub struct CtPrsResult {
    pub best_p_thresh: f64,
    pub best_r2_thresh: f64,
    pub best_val_r2: f64,
    pub n_snps: usize,
    /// Sparse `(variant_idx, weight)` entries for the winning threshold combination.
    pub weights: Vec<(usize, f64)>,
}

/// Fitted Ridge / SBLUP PRS weights (mean-centered per variant).
#[derive(Debug, Clone)]
pub struct RidgePrsResult {
    pub lambda: f64,
    pub intercept: f64,
    pub weights: Vec<f64>,
    pub means: Vec<f64>,
    pub train_r2: f64,
}

impl RidgePrsResult {
    /// Predict PRS values for new `(n_variants, n_samples)` dosages (missing mean-imputed).
    pub fn predict(&self, dosages: &[i8], n_variants: usize, n_samples: usize) -> Result<Vec<f64>> {
        let expected = n_variants
            .checked_mul(n_samples)
            .ok_or("dosage matrix shape overflow")?;
        if n_variants != self.weights.len() || dosages.len() != expected {
            return Err("invalid dosage matrix shape for Ridge PRS predict".into());
        }
        let mut out = vec![self.intercept; n_samples];
        for v in 0..n_variants {
            let w = self.weights[v];
            if w == 0.0 {
                continue;
            }
            let mu = self.means[v];
            let row = &dosages[v * n_samples..(v + 1) * n_samples];
            for (dst, &g) in out.iter_mut().zip(row) {
                if g > 2 {
                    return Err(
                        "Ridge PRS predict expects diploid dosages in 0, 1, 2, or <0".into(),
                    );
                }
                let x = if g < 0 { mu } else { g as f64 };
                *dst += w * (x - mu);
            }
        }
        Ok(out)
    }
}

/// Squared Pearson correlation `R² = corr(y, pred)²` (returns `0.0` for constant vectors).
pub fn r2_score(y: &[f64], pred: &[f64]) -> f64 {
    let n = y.len();
    if n < 2 || pred.len() != n {
        return f64::NAN;
    }
    let inv = 1.0 / n as f64;
    let my = y.iter().sum::<f64>() * inv;
    let mp = pred.iter().sum::<f64>() * inv;
    let (mut sxx, mut syy, mut sxy) = (0.0f64, 0.0f64, 0.0f64);
    for (&yi, &pi) in y.iter().zip(pred) {
        let dy = yi - my;
        let dp = pi - mp;
        sxx += dp * dp;
        syy += dy * dy;
        sxy += dp * dy;
    }
    if sxx <= 0.0 || syy <= 0.0 {
        0.0
    } else {
        (sxy * sxy) / (sxx * syy)
    }
}

/// Tune a **C+T PRS** model against validation phenotype `y_val` and return the winning
/// sparse SNP weights and validation `R²`.
#[allow(clippy::too_many_arguments)]
pub fn prs_ct_tune(
    val_dosages: &[i8],
    positions: &[u64],
    n_val: usize,
    y_val: &[f64],
    betas: &[f64],
    p_values: &[f64],
    max_dist_bp: u64,
    p_grid: &[f64],
    r2_grid: &[f64],
) -> Result<CtPrsResult> {
    let nv = positions.len();
    if n_val < 2 || y_val.len() != n_val || y_val.iter().any(|x| !x.is_finite()) {
        return Err("y_val must be finite, match n_val, and have at least 2 samples".into());
    }
    if betas.len() != nv || p_values.len() != nv {
        return Err("betas and p_values must match positions length".into());
    }
    if p_grid.is_empty() || r2_grid.is_empty() {
        return Err("p_grid and r2_grid must be non-empty".into());
    }
    if val_dosages.len() != nv.checked_mul(n_val).ok_or("shape overflow")? {
        return Err("invalid validation dosage matrix shape".into());
    }
    let min_r2 = r2_grid.iter().copied().fold(f64::INFINITY, f64::min);
    let pairs = ld::bounded_ld(val_dosages, positions, n_val, max_dist_bp, min_r2)?;
    let edges: Vec<(usize, usize, f64)> = pairs.iter().map(|p| (p.i, p.j, p.r * p.r)).collect();
    let masked_p: Vec<f64> = p_values
        .iter()
        .zip(betas)
        .map(|(&p, &b)| {
            if b.is_finite() && b != 0.0 {
                p
            } else {
                f64::NAN
            }
        })
        .collect();
    let row_means: Vec<f64> = (0..nv)
        .map(|idx| {
            let row = &val_dosages[idx * n_val..(idx + 1) * n_val];
            let mut called = 0u64;
            let mut sum = 0i64;
            for &g in row {
                if g >= 0 {
                    called += 1;
                    sum += i64::from(g);
                }
            }
            if called > 0 {
                sum as f64 / called as f64
            } else {
                0.0
            }
        })
        .collect();

    let mut best = CtPrsResult {
        best_p_thresh: p_grid[0],
        best_r2_thresh: r2_grid[0],
        best_val_r2: -1.0,
        n_snps: 0,
        weights: Vec::new(),
    };
    let mut scores = vec![0.0f64; n_val];
    for &r2_t in r2_grid {
        for &p_t in p_grid {
            let clumps = ld::ld_clump(&masked_p, &edges, p_t, p_t, r2_t)?;
            scores.fill(0.0);
            let mut weights = Vec::with_capacity(clumps.len());
            for c in clumps {
                let idx = c.index;
                let w = betas[idx];
                if !w.is_finite() || w == 0.0 {
                    continue;
                }
                weights.push((idx, w));
                let row = &val_dosages[idx * n_val..(idx + 1) * n_val];
                let mu = row_means[idx];
                for (sc, &g) in scores.iter_mut().zip(row) {
                    *sc += w * if g < 0 { mu } else { g as f64 };
                }
            }
            let r2 = if weights.is_empty() {
                0.0
            } else {
                r2_score(y_val, &scores)
            };
            if r2 > best.best_val_r2 {
                best = CtPrsResult {
                    best_p_thresh: p_t,
                    best_r2_thresh: r2_t,
                    best_val_r2: r2,
                    n_snps: weights.len(),
                    weights,
                };
            }
        }
    }
    Ok(best)
}

/// Exact **Ridge / SBLUP** PRS weight estimation on `(n_variants, n_samples)` dosages.
///
/// Uses the primal system `(X X^T + λ I) β = X y_c` when `n_variants <= n_samples` and the
/// Woodbury dual `β = X (X^T X + λ I)^{-1} y_c` when `n_variants > n_samples` (reusing
/// SIMD-blocked [`symmetric_gram`]).
///
/// Note: `lambda` applies to mean-centered (unstandardized) dosages `0, 1, 2`. If applying
/// SBLUP scaling `lambda = M * (1 - h2) / h2`, multiply by the mean variant variance
/// `mean(2 * p_j * (1 - p_j))` (or standardize genotypes first).
pub fn prs_ridge(
    dosages: &[i8],
    n_variants: usize,
    n_samples: usize,
    y: &[f64],
    lambda: f64,
) -> Result<RidgePrsResult> {
    let expected = n_variants
        .checked_mul(n_samples)
        .ok_or("dosage matrix shape overflow")?;
    if dosages.len() != expected {
        return Err("invalid dosage matrix shape".into());
    }
    if y.len() != n_samples || n_samples == 0 || y.iter().any(|x| !x.is_finite()) {
        return Err("y must be finite and match n_samples".into());
    }
    if !lambda.is_finite() || lambda <= 0.0 {
        return Err("lambda must be finite and positive".into());
    }

    let intercept = y.iter().sum::<f64>() / n_samples as f64;
    let yc: Vec<f64> = y.iter().map(|&yi| yi - intercept).collect();

    // Mean-center variants (imputing missing calls with variant mean) and fuse `X y_c`.
    let mut x = vec![0.0f64; n_variants * n_samples];
    let mut means = vec![0.0f64; n_variants];
    let mut rhs_primal = if n_variants <= n_samples {
        vec![0.0f64; n_variants]
    } else {
        Vec::new()
    };
    for v in 0..n_variants {
        let row = &dosages[v * n_samples..(v + 1) * n_samples];
        let mut called = 0u64;
        let mut sum = 0i64;
        for &g in row {
            if g > 2 {
                return Err("prs_ridge expects diploid dosages in 0, 1, 2, or <0".into());
            }
            if g >= 0 {
                called += 1;
                sum += i64::from(g);
            }
        }
        let mu = if called > 0 {
            sum as f64 / called as f64
        } else {
            0.0
        };
        means[v] = mu;
        let dst = &mut x[v * n_samples..(v + 1) * n_samples];
        if n_variants <= n_samples {
            let mut dot = 0.0f64;
            for ((d, &g), &yi) in dst.iter_mut().zip(row).zip(&yc) {
                let val = if g < 0 { 0.0 } else { g as f64 - mu };
                *d = val;
                dot += val * yi;
            }
            rhs_primal[v] = dot;
        } else {
            for (d, &g) in dst.iter_mut().zip(row) {
                *d = if g < 0 { 0.0 } else { g as f64 - mu };
            }
        }
    }

    if n_variants == 0 {
        return Ok(RidgePrsResult {
            lambda,
            intercept,
            weights: Vec::new(),
            means: Vec::new(),
            train_r2: 0.0,
        });
    }
    let weights = if n_variants <= n_samples {
        // Primal: (X X^T + lambda I) beta = X y_c
        let mut a = symmetric_gram(&x, n_variants, n_samples, 1.0);
        for i in 0..n_variants {
            a[i * n_variants + i] += lambda;
        }
        gwas::solve_spd(&a, &rhs_primal, n_variants).ok_or("ridge primal system failed Cholesky")?
    } else {
        // Woodbury dual: transpose to `(n_samples, n_variants)` via NEON/cache-blocked helper
        // so `symmetric_gram` builds `X^T X` with sequential loads.
        let xt = crate::rare::transpose_blocked(&x, n_variants, n_samples);
        let mut k = symmetric_gram(&xt, n_samples, n_variants, 1.0);
        for i in 0..n_samples {
            k[i * n_samples + i] += lambda;
        }
        let alpha =
            gwas::solve_spd(&k, &yc, n_samples).ok_or("ridge dual system failed Cholesky")?;
        (0..n_variants)
            .map(|v| dot_f64(&x[v * n_samples..(v + 1) * n_samples], &alpha))
            .collect()
    };

    let mut pred = vec![intercept; n_samples];
    for v in 0..n_variants {
        let w = weights[v];
        let row = &x[v * n_samples..(v + 1) * n_samples];
        for (p, &val) in pred.iter_mut().zip(row) {
            *p += w * val;
        }
    }
    let train_r2 = r2_score(y, &pred);
    Ok(RidgePrsResult {
        lambda,
        intercept,
        weights,
        means,
        train_r2,
    })
}

/// Streaming-friendly polygenic risk scoring (`PLINK2 --score`): `S_i = sum_j w_j * g_ji`.
///
/// When `impute_mean` is `true`, missing calls (`< 0`) contribute `w_j * mean(g_j)`;
/// otherwise missing calls contribute `0`.
///
/// Optimized from `ideavolve` task `statgen_prs_score` (1.39× overall, 2.14× without mean imputation).
pub fn prs_score(
    dosages: &[i8],
    n_variants: usize,
    n_samples: usize,
    weights: &[f64],
    impute_mean: bool,
) -> Result<Vec<f64>> {
    let expected = n_variants
        .checked_mul(n_samples)
        .ok_or("dosage matrix shape overflow")?;
    if dosages.len() != expected {
        return Err("invalid dosage matrix shape".into());
    }
    if weights.len() != n_variants {
        return Err("weights length must match n_variants".into());
    }
    let mut scores = vec![0.0f64; n_samples];
    const UNROLL: usize = 8;

    for (v, &w) in weights.iter().enumerate() {
        if !w.is_finite() {
            return Err("prs_score weights must be finite".into());
        }
        if w == 0.0 {
            continue;
        }
        let row = &dosages[v * n_samples..(v + 1) * n_samples];
        if impute_mean {
            let mut called = 0usize;
            let mut sum = 0u64;
            for &g in row {
                if g > 2 {
                    return Err("prs_score expects diploid dosages in 0, 1, 2, or <0".into());
                }
                if g >= 0 {
                    called += 1;
                    sum += g as u64;
                }
            }
            let fill = if called == 0 {
                0.0
            } else {
                (sum as f64 / called as f64) * w
            };
            let mut i = 0usize;
            let limit = n_samples / UNROLL * UNROLL;
            while i < limit {
                for off in 0..UNROLL {
                    let g = row[i + off];
                    scores[i + off] += if g < 0 { fill } else { g as f64 * w };
                }
                i += UNROLL;
            }
            while i < n_samples {
                let g = row[i];
                scores[i] += if g < 0 { fill } else { g as f64 * w };
                i += 1;
            }
        } else {
            #[cfg(target_arch = "aarch64")]
            {
                use std::arch::aarch64::{vcgtq_s8, vdupq_n_s8, vld1q_s8, vmaxvq_u8};
                let mut i = 0usize;
                let limit = n_samples / 16 * 16;
                // SAFETY: NEON is mandatory on aarch64. `i + 16 <= limit <= row.len()`.
                unsafe {
                    let two = vdupq_n_s8(2);
                    while i < limit {
                        let invalid = vcgtq_s8(vld1q_s8(row.as_ptr().add(i)), two);
                        if vmaxvq_u8(invalid) != 0 {
                            return Err(
                                "prs_score expects diploid dosages in 0, 1, 2, or <0".into()
                            );
                        }
                        i += 16;
                    }
                }
                for &g in &row[i..] {
                    if g > 2 {
                        return Err("prs_score expects diploid dosages in 0, 1, 2, or <0".into());
                    }
                }
            }
            #[cfg(target_arch = "x86_64")]
            {
                #[target_feature(enable = "avx2")]
                unsafe fn validate_avx2(row: &[i8]) -> bool {
                    use core::arch::x86_64::*;
                    let two = _mm256_set1_epi8(2);
                    let mut i = 0usize;
                    let ptr = row.as_ptr();
                    while row.len() - i >= 32 {
                        // SAFETY: `row.len() - i >= 32` guarantees 32 readable bytes.
                        let invalid = _mm256_cmpgt_epi8(
                            unsafe { _mm256_loadu_si256(ptr.add(i).cast()) },
                            two,
                        );
                        if _mm256_movemask_epi8(invalid) != 0 {
                            return false;
                        }
                        i += 32;
                    }
                    row[i..].iter().all(|&g| g <= 2)
                }
                let ok = if is_x86_feature_detected!("avx2") {
                    // SAFETY: runtime-verified `avx2` support above.
                    unsafe { validate_avx2(row) }
                } else {
                    row.iter().all(|&g| g <= 2)
                };
                if !ok {
                    return Err("prs_score expects diploid dosages in 0, 1, 2, or <0".into());
                }
            }
            #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
            {
                for &g in row {
                    if g > 2 {
                        return Err("prs_score expects diploid dosages in 0, 1, 2, or <0".into());
                    }
                }
            }
            let mut i = 0usize;
            let limit = n_samples / UNROLL * UNROLL;
            while i < limit {
                for off in 0..UNROLL {
                    scores[i + off] += row[i + off].max(0) as f64 * w;
                }
                i += UNROLL;
            }
            while i < n_samples {
                scores[i] += row[i].max(0) as f64 * w;
                i += 1;
            }
        }
    }
    Ok(scores)
}
