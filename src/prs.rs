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
/// Each sample strip accumulates variants in input order, independently of the thread count.
pub fn prs_score(
    dosages: &[i8],
    n_variants: usize,
    n_samples: usize,
    weights: &[f64],
    impute_mean: bool,
) -> Result<Vec<f64>> {
    #[cfg(feature = "parallel")]
    use rayon::prelude::*;

    let expected = n_variants
        .checked_mul(n_samples)
        .ok_or("dosage matrix shape overflow")?;
    if dosages.len() != expected {
        return Err("invalid dosage matrix shape".into());
    }
    if weights.len() != n_variants {
        return Err("weights length must match n_variants".into());
    }
    // Stop at the first bad weight, but let any earlier dosage error take precedence.
    let mut variants = Vec::new();
    let mut bad_weight = false;
    for (v, &w) in weights.iter().enumerate() {
        if !w.is_finite() {
            bad_weight = true;
            break;
        }
        if w != 0.0 && n_samples != 0 {
            variants.push(ScoreVariant {
                row: &dosages[v * n_samples..(v + 1) * n_samples],
                weight: w,
                fill: 0.0,
            });
        }
    }

    // 64 KiB of scores per worker, reused across all active rows.
    const STRIP: usize = 8192;
    // Avoid scheduling tiny matrices, even when a row spans multiple strips.
    let parallel =
        cfg!(feature = "parallel") && n_samples > STRIP && variants.len() * n_samples >= 256 * 1024;

    if impute_mean {
        let set_fill = |variant: &mut ScoreVariant<'_>| {
            let (called, sum) = score_stats(variant.row);
            if called != 0 {
                variant.fill = (sum as f64 / called as f64) * variant.weight;
            }
        };
        if parallel {
            #[cfg(feature = "parallel")]
            variants.par_iter_mut().for_each(set_fill);
        } else {
            variants.iter_mut().for_each(set_fill);
        }
    }

    let mut scores = vec![0.0; n_samples];
    let score_strip = |(strip, dst): (usize, &mut [f64])| -> Result<()> {
        let start = strip * STRIP;
        for variant in &variants {
            let row = &variant.row[start..start + dst.len()];
            if !score_add(dst, row, variant.weight, variant.fill) {
                return Err("prs_score expects diploid dosages in 0, 1, 2, or <0".into());
            }
        }
        Ok(())
    };
    if parallel {
        #[cfg(feature = "parallel")]
        scores
            .par_chunks_mut(STRIP)
            .enumerate()
            .try_for_each(score_strip)?;
    } else {
        scores
            .chunks_mut(STRIP)
            .enumerate()
            .try_for_each(score_strip)?;
    }
    if bad_weight {
        return Err("prs_score weights must be finite".into());
    }
    Ok(scores)
}

struct ScoreVariant<'a> {
    row: &'a [i8],
    weight: f64,
    fill: f64,
}

// Validation is fused with scoring in both modes. Bound the sum by 2 * row.len()
// even on malformed input, so the preliminary imputation pass cannot overflow.
fn score_stats(row: &[i8]) -> (u64, u64) {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 support was checked above.
        return unsafe { score_stats_avx2(row) };
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        score_stats_neon(row)
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    score_stats_scalar(row)
}

fn score_stats_scalar(row: &[i8]) -> (u64, u64) {
    let (mut called, mut sum) = (0, 0);
    for &g in row {
        called += u64::from(g >= 0);
        sum += g.clamp(0, 2) as u64;
    }
    (called, sum)
}

fn score_add(dst: &mut [f64], row: &[i8], weight: f64, fill: f64) -> bool {
    debug_assert_eq!(dst.len(), row.len());
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 support was checked above.
        return unsafe { score_add_avx2(dst, row, weight, fill) };
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        score_add_neon(dst, row, weight, fill)
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    score_add_scalar(dst, row, weight, fill)
}

fn score_add_scalar(dst: &mut [f64], row: &[i8], weight: f64, fill: f64) -> bool {
    for (score, &g) in dst.iter_mut().zip(row) {
        if g > 2 {
            return false;
        }
        *score += if g < 0 { fill } else { g as f64 * weight };
    }
    true
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
fn score_stats_neon(row: &[i8]) -> (u64, u64) {
    use std::arch::aarch64::*;
    let (blocks, tail) = row.as_chunks::<16>();
    let (mut called, mut sum) = score_stats_scalar(tail);
    // SAFETY: NEON is enabled and each block contains 16 readable bytes.
    unsafe {
        for block in blocks {
            let g = vld1q_s8(block.as_ptr());
            let valid = vminq_s8(vmaxq_s8(g, vdupq_n_s8(0)), vdupq_n_s8(2));
            called += 16 - u64::from(vaddlvq_u8(vshrq_n_u8::<7>(vreinterpretq_u8_s8(g))));
            sum += u64::from(vaddlvq_u8(vreinterpretq_u8_s8(valid)));
        }
    }
    (called, sum)
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
fn score_add_neon(dst: &mut [f64], row: &[i8], weight: f64, fill: f64) -> bool {
    use std::arch::aarch64::*;
    let (blocks, tail) = row.as_chunks::<16>();
    let (scores, rest) = dst.as_chunks_mut::<16>();
    // Each byte indexes one of four exact f64 contributions. Unsigned min maps
    // every negative dosage to entry 3. Check the original signed values separately.
    let table = [0.0, weight, 2.0 * weight, fill];
    // SAFETY: NEON is enabled. The table has 32 bytes, and each paired block
    // has 16 dosages and 16 exclusive scores, accessed two scores at a time.
    unsafe {
        let values = vld1q_u8_x2(table.as_ptr().cast());
        let offsets = vld1q_u8([0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7].as_ptr());
        let mut largest = vdupq_n_s8(0);
        for (block, out) in blocks.iter().zip(scores) {
            let g = vld1q_s8(block.as_ptr());
            largest = vmaxq_s8(largest, g);
            let bases = vshlq_n_u8::<3>(vminq_u8(vreinterpretq_u8_s8(g), vdupq_n_u8(3)));
            for (i, pair) in out.as_chunks_mut::<2>().0.iter_mut().enumerate() {
                let lanes = vcombine_u8(vdup_n_u8((2 * i) as u8), vdup_n_u8((2 * i + 1) as u8));
                let indices = vaddq_u8(vqtbl1q_u8(bases, lanes), offsets);
                let add = vreinterpretq_f64_u8(vqtbl2q_u8(values, indices));
                let ptr = pair.as_mut_ptr();
                vst1q_f64(ptr, vaddq_f64(vld1q_f64(ptr), add));
            }
        }
        vmaxvq_s8(largest) <= 2 && score_add_scalar(rest, tail, weight, fill)
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn score_stats_avx2(row: &[i8]) -> (u64, u64) {
    use std::arch::x86_64::*;
    let (blocks, tail) = row.as_chunks::<32>();
    let (called, sum) = score_stats_scalar(tail);
    let zero = _mm256_setzero_si256();
    let mut counts = zero;
    let mut totals = zero;
    for block in blocks {
        // SAFETY: each block contains 32 readable bytes, alignment is immaterial.
        let g = unsafe { _mm256_loadu_si256(block.as_ptr().cast()) };
        let valid = _mm256_min_epi8(_mm256_max_epi8(g, zero), _mm256_set1_epi8(2));
        // AVX2 does not imply POPCNT. Sum one byte per called genotype.
        let present = _mm256_andnot_si256(_mm256_cmpgt_epi8(zero, g), _mm256_set1_epi8(1));
        counts = _mm256_add_epi64(counts, _mm256_sad_epu8(present, zero));
        totals = _mm256_add_epi64(totals, _mm256_sad_epu8(valid, zero));
    }
    let reduce = |v| {
        let mut lanes = [0u64; 4];
        // SAFETY: lanes contains 32 writable bytes.
        unsafe { _mm256_storeu_si256(lanes.as_mut_ptr().cast(), v) };
        lanes.iter().sum::<u64>()
    };
    (called + reduce(counts), sum + reduce(totals))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn score_add_avx2(dst: &mut [f64], row: &[i8], weight: f64, fill: f64) -> bool {
    use std::arch::x86_64::*;
    let (blocks, tail) = row.as_chunks::<16>();
    let (scores, rest) = dst.as_chunks_mut::<16>();
    let values = _mm256_castpd_si256(_mm256_setr_pd(0.0, weight, 2.0 * weight, fill));
    let mut largest = _mm_setzero_si128();
    // Each double occupies two adjacent 32-bit lanes in the lookup table.
    // VPERMD uses only the low three bits of each index.
    let lanes = _mm256_setr_epi32(0, 0, 1, 1, 2, 2, 3, 3);
    for (block, out) in blocks.iter().zip(scores) {
        // SAFETY: each block contains 16 readable bytes.
        let g = unsafe { _mm_loadu_si128(block.as_ptr().cast()) };
        largest = _mm_max_epi8(largest, g);
        let ids = _mm_min_epu8(g, _mm_set1_epi8(3));
        let bases = _mm256_broadcastsi128_si256(_mm_add_epi8(ids, ids));
        for (i, group) in out.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            let mask = _mm256_add_epi32(lanes, _mm256_set1_epi32((4 * i) as i32));
            let indices = _mm256_or_si256(
                _mm256_shuffle_epi8(bases, mask),
                _mm256_set1_epi64x(1 << 32),
            );
            let add = _mm256_castsi256_pd(_mm256_permutevar8x32_epi32(values, indices));
            let ptr = group.as_mut_ptr();
            // SAFETY: group contains four exclusive f64s. Both operations are unaligned.
            unsafe { _mm256_storeu_pd(ptr, _mm256_add_pd(_mm256_loadu_pd(ptr), add)) };
        }
    }
    _mm_movemask_epi8(_mm_cmpgt_epi8(largest, _mm_set1_epi8(2))) == 0
        && score_add_scalar(rest, tail, weight, fill)
}

#[cfg(test)]
mod score_tests {
    use super::*;

    #[test]
    fn strips_match_scalar_in_variant_order() {
        let n = 2 * 8192 + 19;
        let weights: Vec<_> = (0..23).map(|i| (i as f64 - 11.0) / 13.0).collect();
        let mut dosages = vec![i8::MIN; n * weights.len()];
        for (v, row) in dosages.chunks_exact_mut(n).enumerate().skip(1) {
            for (i, g) in row.iter_mut().enumerate() {
                *g = [0, -1, 2, 0, 1, -127, 1][(v + i) % 7];
            }
        }
        dosages[11 * n] = 127; // Zero weight skips even invalid calls.
        for impute in [false, true] {
            let mut expected = vec![0.0; n];
            for (row, &w) in dosages.chunks_exact(n).zip(&weights) {
                if w == 0.0 {
                    continue;
                }
                let (called, sum) = score_stats_scalar(row);
                let fill = if impute && called != 0 {
                    (sum as f64 / called as f64) * w
                } else {
                    0.0
                };
                assert!(score_add_scalar(&mut expected, row, w, fill));
            }
            let got = prs_score(&dosages, weights.len(), n, &weights, impute).unwrap();
            assert_eq!(got, expected);
        }
    }

    #[test]
    fn errors_follow_variant_order_across_strips() {
        let n = 8192 + 17;
        let mut dosages = vec![0; 34 * n];
        dosages[32 * n - 1] = 3;
        for impute in [false, true] {
            let mut weights = [1.0; 34];
            weights[33] = f64::NAN;
            let err = prs_score(&dosages, weights.len(), n, &weights, impute).unwrap_err();
            assert_eq!(
                err.to_string(),
                "prs_score expects diploid dosages in 0, 1, 2, or <0"
            );
            weights[31] = -0.0;
            let err = prs_score(&dosages, weights.len(), n, &weights, impute).unwrap_err();
            assert_eq!(err.to_string(), "prs_score weights must be finite");
        }
    }
}
