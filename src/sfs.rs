//! Site frequency spectra, Watterson's theta, Tajima's D, and block jackknife.
use crate::{Callable, Counts, Result};

/// Unfolded site frequency spectrum from derived allele counts.
/// Entry `k` is the number of sites with `k` derived alleles.
pub fn sfs(dac: &[u64], n: Option<usize>) -> Result<Vec<u64>> {
    let n = match n {
        Some(n) => n,
        None => dac.iter().copied().max().unwrap_or(0) as usize,
    };
    let mut out = vec![0u64; n + 1];
    for &d in dac {
        let k = usize::try_from(d).map_err(|_| "derived allele count overflow")?;
        if k > n {
            return Err("derived allele count exceeds n".into());
        }
        out[k] += 1;
    }
    Ok(out)
}

/// Folded site frequency spectrum from biallelic `[ref, alt]` allele counts.
/// Entry `k` is the number of sites with minor allele count `k`.
pub fn sfs_folded(ac: &[[u64; 2]], n: Option<usize>) -> Result<Vec<u64>> {
    let n = match n {
        Some(n) => n,
        None => ac
            .iter()
            .map(|&[r, a]| r.saturating_add(a))
            .max()
            .unwrap_or(0) as usize,
    };
    let mut out = vec![0u64; n / 2 + 1];
    for &[r, a] in ac {
        if r.saturating_add(a) > n as u64 {
            return Err("allele count sum exceeds n".into());
        }
        let mac = r.min(a) as usize;
        out[mac] += 1;
    }
    Ok(out)
}

/// Scaled unfolded site frequency spectrum (`sfs[k] * k`).
pub fn sfs_scaled(dac: &[u64], n: Option<usize>) -> Result<Vec<f64>> {
    Ok(sfs(dac, n)?
        .into_iter()
        .enumerate()
        .map(|(k, v)| (v as f64) * (k as f64))
        .collect())
}

/// Scaled folded site frequency spectrum matching `scikit-allel.sfs_folded_scaled`
/// (`sfs_folded[k] * k * (n - k) / n`).
pub fn sfs_folded_scaled(ac: &[[u64; 2]], n: Option<usize>) -> Result<Vec<f64>> {
    let n = match n {
        Some(n) => n,
        None => ac
            .iter()
            .map(|&[r, a]| r.saturating_add(a))
            .max()
            .unwrap_or(0) as usize,
    };
    let folded = sfs_folded(ac, Some(n))?;
    let nf = n as f64;
    Ok(folded
        .into_iter()
        .enumerate()
        .map(|(k, v)| {
            if n == 0 {
                0.0
            } else {
                let kf = k as f64;
                (v as f64) * (kf * (nf - kf) / nf)
            }
        })
        .collect())
}

/// Harmonic sums `a1 = sum_{i=1}^{n-1} 1/i` and `a2 = sum_{i=1}^{n-1} 1/i^2`.
///
/// Uses an O(1) Euler-Maclaurin asymptotic expansion for `n >= 65` (zero binary bloat,
/// discovered with `ideavolve`, task `sfs_harmonic_sums`).
pub(crate) fn harmonic_sums(n: u64) -> (f64, f64) {
    if n < 65 {
        let mut a1 = 0.0f64;
        let mut a2 = 0.0f64;
        for i in 1..n {
            let inv = 1.0 / (i as f64);
            a1 += inv;
            a2 += inv * inv;
        }
        return (a1, a2);
    }
    let x = (n - 1) as f64;
    let inv = 1.0 / x;
    let inv2 = inv * inv;
    let inv3 = inv2 * inv;
    let inv4 = inv2 * inv2;
    let inv5 = inv4 * inv;
    let inv6 = inv3 * inv3;
    let inv7 = inv6 * inv;
    let a1 =
        x.ln() + 0.577_215_664_901_532_9 + 0.5 * inv - inv2 / 12.0 + inv4 / 120.0 - inv6 / 252.0;
    let a2 = 1.644_934_066_848_226_4 - inv + 0.5 * inv2 - inv3 / 6.0 + inv5 / 30.0 - inv7 / 42.0;
    (a1, a2)
}

/// True if at least two distinct alleles have non-zero count.
#[inline]
pub fn is_segregating(c: &Counts) -> bool {
    let mut nonzero = 0u8;
    for &x in &c.alleles {
        nonzero += u8::from(x > 0);
    }
    nonzero >= 2
}

/// Watterson's theta per base over the inclusive interval `[start, stop]`.
/// Positions must be sorted ascending and aligned with `counts`.
///
/// Uses range-slice `partition_point` scanning for `Callable::Intervals`
/// (discovered with `ideavolve`, task `sfs_watterson_theta`, 9.26x holdout on intervals).
pub fn watterson_theta(
    positions: &[u64],
    counts: &[Counts],
    start: u64,
    stop: u64,
    callable: Callable<'_>,
) -> Result<f64> {
    callable.validate()?;
    if positions.len() != counts.len() || start == 0 || stop < start {
        return Err("invalid positions, counts, or interval".into());
    }
    let mut seg = 0u64;
    let mut max_n = 0u64;
    let accessible: u128 = match callable {
        Callable::All => {
            let mut prev = 0u64;
            for (&pos, c) in positions.iter().zip(counts) {
                if pos < prev {
                    return Err("positions must be sorted ascending".into());
                }
                prev = pos;
                if pos < start || pos > stop {
                    continue;
                }
                if is_segregating(c) {
                    seg += 1;
                }
                max_n = max_n.max(c.called());
            }
            u128::from(stop - start) + 1
        }
        Callable::Intervals(ranges) => {
            for w in positions.windows(2) {
                if w[1] < w[0] {
                    return Err("positions must be sorted ascending".into());
                }
            }
            let mut total = 0u128;
            for &(a, b) in ranges {
                if b < start {
                    continue;
                }
                if a > stop {
                    break;
                }
                let lo = a.max(start);
                let hi = b.min(stop);
                if lo > hi {
                    continue;
                }
                total += u128::from(hi - lo) + 1;
                let first = positions.partition_point(|&pos| pos < lo);
                let end = positions.partition_point(|&pos| pos <= hi);
                for c in &counts[first..end] {
                    seg += u64::from(is_segregating(c));
                    max_n = max_n.max(c.called());
                }
            }
            total
        }
    };
    if max_n < 2 || accessible == 0 {
        return Ok(f64::NAN);
    }
    let (a1, _) = harmonic_sums(max_n);
    Ok((seg as f64 / a1) / (accessible as f64))
}

#[inline]
fn tajima_from_sums(seg: u64, pi_sum: f64, n: u64, min_sites: usize) -> f64 {
    if (seg as usize) < min_sites || n < 2 {
        return f64::NAN;
    }
    let (a1, a2) = harmonic_sums(n);
    let nf = n as f64;
    let sf = seg as f64;
    let theta_w = sf / a1;
    let d = pi_sum - theta_w;
    let b1 = (nf + 1.0) / (3.0 * (nf - 1.0));
    let b2 = 2.0 * (nf * nf + nf + 3.0) / (9.0 * nf * (nf - 1.0));
    let c1 = b1 - (1.0 / a1);
    let c2 = b2 - ((nf + 2.0) / (a1 * nf)) + (a2 / (a1 * a1));
    let e1 = c1 / a1;
    let e2 = c2 / (a1 * a1 + a2);
    let denom = (e1 * sf + e2 * sf * (sf - 1.0)).sqrt();
    if denom == 0.0 { f64::NAN } else { d / denom }
}

/// Tajima's D over a slice of per-site allele counts (matching `scikit-allel.tajima_d`).
pub fn tajima_d(counts: &[Counts], min_sites: usize) -> f64 {
    let mut seg = 0u64;
    let mut pi_sum = 0.0f64;
    let mut max_n = 0u64;
    for c in counts {
        if is_segregating(c) {
            seg += 1;
        }
        if let Some(p) = c.within() {
            pi_sum += p;
        }
        max_n = max_n.max(c.called());
    }
    tajima_from_sums(seg, pi_sum, max_n, min_sites)
}

/// Moving-window Tajima's D using prefix sums and cached harmonic constants.
pub fn windowed_tajima_d(
    counts: &[Counts],
    size: usize,
    step: usize,
    min_sites: usize,
) -> Result<Vec<f64>> {
    if size == 0 || step == 0 {
        return Err("window size and step must be positive".into());
    }
    let m = counts.len();
    if m < size {
        return Ok(Vec::new());
    }
    let mut pref_seg = Vec::with_capacity(m + 1);
    let mut pref_pi = Vec::with_capacity(m + 1);
    let mut ns = Vec::with_capacity(m);
    pref_seg.push(0u64);
    pref_pi.push(0.0f64);
    let mut s_acc = 0u64;
    let mut p_acc = 0.0f64;
    for c in counts {
        if is_segregating(c) {
            s_acc += 1;
        }
        if let Some(p) = c.within() {
            p_acc += p;
        }
        pref_seg.push(s_acc);
        pref_pi.push(p_acc);
        ns.push(c.called());
    }
    let mut out = Vec::with_capacity((m - size) / step + 1);
    let mut cache: std::collections::HashMap<u64, (f64, f64)> = std::collections::HashMap::new();
    let mut start = 0usize;
    while start + size <= m {
        let stop = start + size;
        let seg = pref_seg[stop] - pref_seg[start];
        let pi_sum = pref_pi[stop] - pref_pi[start];
        let max_n = ns[start..stop].iter().copied().max().unwrap_or(0);
        if (seg as usize) < min_sites || max_n < 2 {
            out.push(f64::NAN);
        } else {
            let (a1, a2) = *cache.entry(max_n).or_insert_with(|| harmonic_sums(max_n));
            let nf = max_n as f64;
            let sf = seg as f64;
            let d = pi_sum - sf / a1;
            let b1 = (nf + 1.0) / (3.0 * (nf - 1.0));
            let b2 = 2.0 * (nf * nf + nf + 3.0) / (9.0 * nf * (nf - 1.0));
            let c1 = b1 - (1.0 / a1);
            let c2 = b2 - ((nf + 2.0) / (a1 * nf)) + (a2 / (a1 * a1));
            let e1 = c1 / a1;
            let e2 = c2 / (a1 * a1 + a2);
            let denom = (e1 * sf + e2 * sf * (sf - 1.0)).sqrt();
            out.push(if denom == 0.0 { f64::NAN } else { d / denom });
        }
        start += step;
    }
    Ok(out)
}

/// Summary of a delete-one block jackknife.
#[derive(Debug, Clone, PartialEq)]
pub struct Jackknife {
    pub estimate: f64,
    pub mean: f64,
    pub standard_error: f64,
    pub bias: f64,
    pub values: Vec<f64>,
}

fn summarize_jackknife(estimate: f64, values: Vec<f64>) -> Jackknife {
    let g = values.len() as f64;
    let mean = values.iter().sum::<f64>() / g;
    let var = values.iter().map(|&v| (v - mean) * (v - mean)).sum::<f64>() * ((g - 1.0) / g);
    let standard_error = var.sqrt();
    let bias = (g - 1.0) * (mean - estimate);
    Jackknife {
        estimate,
        mean,
        standard_error,
        bias,
        values,
    }
}

/// Delete-one jackknife on equal-weight block estimates.
pub fn block_jackknife(block_values: &[f64]) -> Result<Jackknife> {
    let g = block_values.len();
    if g < 2 {
        return Err("jackknife requires at least two blocks".into());
    }
    if block_values.iter().any(|v| !v.is_finite()) {
        return Err("block estimates must be finite".into());
    }
    let total: f64 = block_values.iter().sum();
    let estimate = total / g as f64;
    let denom = (g - 1) as f64;
    let values: Vec<f64> = block_values.iter().map(|&v| (total - v) / denom).collect();
    let jk = summarize_jackknife(estimate, values);
    Ok(jk)
}

/// Delete-one jackknife on a ratio of sums (e.g. Hudson's FST or Weir-Cockerham FST).
pub fn block_jackknife_ratio(num: &[f64], den: &[f64]) -> Result<Jackknife> {
    let g = num.len();
    if g < 2 || den.len() != g {
        return Err("ratio jackknife requires at least two aligned blocks".into());
    }
    let total_num: f64 = num.iter().sum();
    let total_den: f64 = den.iter().sum();
    if !total_num.is_finite() || !total_den.is_finite() || total_den == 0.0 {
        return Err("invalid jackknife numerator or denominator sum".into());
    }
    let estimate = total_num / total_den;
    let mut values = Vec::with_capacity(g);
    for (&n, &d) in num.iter().zip(den) {
        let ld = total_den - d;
        if ld == 0.0 {
            return Err("leave-one-out denominator is zero".into());
        }
        values.push((total_num - n) / ld);
    }
    let jk = summarize_jackknife(estimate, values);
    Ok(jk)
}

/// 2D unfolded joint site frequency spectrum of shape `(n1 + 1, n2 + 1)` row-major.
pub fn joint_sfs(
    dac1: &[u64],
    dac2: &[u64],
    n1: Option<usize>,
    n2: Option<usize>,
) -> Result<(Vec<u64>, usize, usize)> {
    if dac1.len() != dac2.len() {
        return Err("derived allele count arrays must have equal length".into());
    }
    let n1 = match n1 {
        Some(n) => n,
        None => dac1.iter().copied().max().unwrap_or(0) as usize,
    };
    let n2 = match n2 {
        Some(n) => n,
        None => dac2.iter().copied().max().unwrap_or(0) as usize,
    };
    let cols = n2.checked_add(1).ok_or("joint_sfs shape overflow")?;
    let rows = n1.checked_add(1).ok_or("joint_sfs shape overflow")?;
    let total = rows.checked_mul(cols).ok_or("joint_sfs shape overflow")?;
    let mut out = vec![0u64; total];
    for (&a, &b) in dac1.iter().zip(dac2) {
        if a > n1 as u64 || b > n2 as u64 {
            return Err("derived allele count exceeds n".into());
        }
        out[a as usize * cols + b as usize] += 1;
    }
    Ok((out, n1 + 1, cols))
}

/// 2D folded joint site frequency spectrum matching `scikit-allel.joint_sfs_folded`.
/// Entry `(i, j)` is the count of sites with minor allele count `i` in population 1
/// and `j` in population 2. Shape is `(n1 / 2 + 1, n2 / 2 + 1)` row-major.
pub fn joint_sfs_folded(
    ac1: &[[u64; 2]],
    ac2: &[[u64; 2]],
    n1: Option<usize>,
    n2: Option<usize>,
) -> Result<(Vec<u64>, usize, usize)> {
    if ac1.len() != ac2.len() {
        return Err("allele count arrays must have equal length".into());
    }
    let n1 = match n1 {
        Some(n) => n,
        None => ac1
            .iter()
            .map(|&[r, a]| r.saturating_add(a))
            .max()
            .unwrap_or(0) as usize,
    };
    let n2 = match n2 {
        Some(n) => n,
        None => ac2
            .iter()
            .map(|&[r, a]| r.saturating_add(a))
            .max()
            .unwrap_or(0) as usize,
    };
    let rows = n1 / 2 + 1;
    let cols = n2 / 2 + 1;
    let mut out = vec![0u64; rows * cols];
    for (&[r1, a1], &[r2, a2]) in ac1.iter().zip(ac2) {
        if r1.saturating_add(a1) > n1 as u64 || r2.saturating_add(a2) > n2 as u64 {
            return Err("allele count sum exceeds n".into());
        }
        let mac1 = r1.min(a1) as usize;
        let mac2 = r2.min(a2) as usize;
        out[mac1 * cols + mac2] += 1;
    }
    Ok((out, rows, cols))
}

/// Scaled 2D unfolded joint SFS (`s[i, j] * i * j`).
pub fn joint_sfs_scaled(
    dac1: &[u64],
    dac2: &[u64],
    n1: Option<usize>,
    n2: Option<usize>,
) -> Result<(Vec<u64>, usize, usize)> {
    let (mut s, rows, cols) = joint_sfs(dac1, dac2, n1, n2)?;
    for i in 0..rows {
        for j in 0..cols {
            s[i * cols + j] = s[i * cols + j].saturating_mul((i * j) as u64);
        }
    }
    Ok((s, rows, cols))
}

/// Scaled 2D folded joint SFS (`s[i, j] * i * j * (n1 - i) * (n2 - j)`).
pub fn joint_sfs_folded_scaled(
    ac1: &[[u64; 2]],
    ac2: &[[u64; 2]],
    n1: Option<usize>,
    n2: Option<usize>,
) -> Result<(Vec<u64>, usize, usize)> {
    let n1 = match n1 {
        Some(n) => n,
        None => ac1
            .iter()
            .map(|&[r, a]| r.saturating_add(a))
            .max()
            .unwrap_or(0) as usize,
    };
    let n2 = match n2 {
        Some(n) => n,
        None => ac2
            .iter()
            .map(|&[r, a]| r.saturating_add(a))
            .max()
            .unwrap_or(0) as usize,
    };
    let (mut s, rows, cols) = joint_sfs_folded(ac1, ac2, Some(n1), Some(n2))?;
    for i in 0..rows {
        for j in 0..cols {
            let scale = (i as u64)
                .saturating_mul(j as u64)
                .saturating_mul((n1 - i) as u64)
                .saturating_mul((n2 - j) as u64);
            s[i * cols + j] = s[i * cols + j].saturating_mul(scale);
        }
    }
    Ok((s, rows, cols))
}

/// Helper computing harmonic sums `(a_n, b_n)` up to `k = 1..=n-1`.
///
/// Uses an Euler-Maclaurin asymptotic expansion for `n >= 65` (discovered with
/// `ideavolve`, task `sfs_fay_wu_h`, 1.51x holdout).
#[inline]
pub(crate) fn harmonic_ab(n: usize) -> (f64, f64) {
    if n < 65 {
        let mut a = 0.0f64;
        let mut b = 0.0f64;
        for k in 1..n {
            let inv = 1.0 / (k as f64);
            a += inv;
            b += inv * inv;
        }
        return (a, b);
    }
    let x = (n - 1) as f64;
    let inv = 1.0 / x;
    let inv2 = inv * inv;
    let inv3 = inv2 * inv;
    let inv4 = inv2 * inv2;
    let inv5 = inv4 * inv;
    let inv6 = inv3 * inv3;
    let inv7 = inv6 * inv;
    let a =
        x.ln() + 0.577_215_664_901_532_9 + 0.5 * inv - inv2 / 12.0 + inv4 / 120.0 - inv6 / 252.0;
    let b = 1.644_934_066_848_226_4 - inv + 0.5 * inv2 - inv3 / 6.0 + inv5 / 30.0 - inv7 / 42.0;
    (a, b)
}

/// Fay & Wu's `H` (2000) and Zeng et al. (2006) normalized `H` from unfolded derived allele counts.
///
/// Returns `NaN` when `n < 2` or there are no segregating sites (`0 < dac < n`).
/// When `normed == true`, divides by the square root of the Zeng et al. (2006) Eq. (5) variance.
pub fn fay_wu_h(dac: &[u64], n: usize, normed: bool) -> Result<f64> {
    if n < 2 {
        return Ok(f64::NAN);
    }
    let nf = n as f64;
    let denom = nf * (nf - 1.0);
    let mut theta_pi = 0.0f64;
    let mut theta_h = 0.0f64;
    let mut seg = 0u64;
    for &c in dac {
        if c > n as u64 {
            return Err("derived allele count exceeds n".into());
        }
        let ci = c as usize;
        if ci > 0 && ci < n {
            let cf = ci as f64;
            theta_pi += 2.0 * cf * (nf - cf);
            theta_h += 2.0 * cf * cf;
            seg += 1;
        }
    }
    if seg == 0 {
        return Ok(f64::NAN);
    }
    theta_pi /= denom;
    theta_h /= denom;
    let h = theta_pi - theta_h;
    if !normed {
        return Ok(h);
    }
    let (a_n, b_n) = harmonic_ab(n);
    let b_np1 = b_n + 1.0 / (nf * nf);
    let s = seg as f64;
    let theta_w = s / a_n;
    let theta_2 = s * (s - 1.0) / (a_n * a_n + b_n);
    let var = ((nf - 2.0) / (6.0 * (nf - 1.0))) * theta_w
        + (18.0 * nf * nf * (3.0 * nf + 2.0) * b_np1
            - (88.0 * nf * nf * nf + 9.0 * nf * nf - 13.0 * nf + 6.0))
            / (9.0 * nf * (nf - 1.0) * (nf - 1.0))
            * theta_2;
    if var <= 0.0 || !var.is_finite() {
        Ok(f64::NAN)
    } else {
        // `var` is Zeng et al. (2006) Eq. (5) for `theta_pi - theta_L = 0.5 * (theta_pi - theta_H)`.
        Ok((0.5 * h) / var.sqrt())
    }
}

/// Fu & Li's `D` (1993, with outgroup / unfolded derived singletons `dac == 1`).
///
/// Returns `NaN` when `n < 3` or there are no segregating sites.
/// Uses a NEON `count_sites` kernel on `aarch64` (discovered with `ideavolve`,
/// task `sfs_fu_li_d`, 2.01x holdout).
pub fn fu_li_d(dac: &[u64], n: usize) -> Result<f64> {
    if n < 3 {
        return Ok(f64::NAN);
    }
    let nu = n as u64;
    #[cfg(target_arch = "aarch64")]
    let (seg, singletons) = {
        use core::arch::aarch64::*;
        let len = dac.len();
        let chunks = len / 8;
        let ptr = dac.as_ptr();
        // SAFETY: `i < chunks = len / 8` guarantees 8 `u64` readable per iteration.
        // Unsigned `vsubq_u64(v, 1) < n - 1` is exact for `1 <= v <= n - 1`.
        unsafe {
            let (one, n_vec, nm1) = (vdupq_n_u64(1), vdupq_n_u64(nu), vdupq_n_u64(nu - 1));
            let (mut seg0, mut seg1, mut seg2, mut seg3) = (
                vdupq_n_u64(0),
                vdupq_n_u64(0),
                vdupq_n_u64(0),
                vdupq_n_u64(0),
            );
            let (mut sng0, mut sng1, mut sng2, mut sng3) = (
                vdupq_n_u64(0),
                vdupq_n_u64(0),
                vdupq_n_u64(0),
                vdupq_n_u64(0),
            );
            let mut invalid = vdupq_n_u64(0);
            for i in 0..chunks {
                let base = i * 8;
                let v0 = vld1q_u64(ptr.add(base));
                let v1 = vld1q_u64(ptr.add(base + 2));
                let v2 = vld1q_u64(ptr.add(base + 4));
                let v3 = vld1q_u64(ptr.add(base + 6));
                seg0 = vaddq_u64(seg0, vshrq_n_u64::<63>(vcltq_u64(vsubq_u64(v0, one), nm1)));
                seg1 = vaddq_u64(seg1, vshrq_n_u64::<63>(vcltq_u64(vsubq_u64(v1, one), nm1)));
                seg2 = vaddq_u64(seg2, vshrq_n_u64::<63>(vcltq_u64(vsubq_u64(v2, one), nm1)));
                seg3 = vaddq_u64(seg3, vshrq_n_u64::<63>(vcltq_u64(vsubq_u64(v3, one), nm1)));
                sng0 = vaddq_u64(sng0, vshrq_n_u64::<63>(vceqq_u64(v0, one)));
                sng1 = vaddq_u64(sng1, vshrq_n_u64::<63>(vceqq_u64(v1, one)));
                sng2 = vaddq_u64(sng2, vshrq_n_u64::<63>(vceqq_u64(v2, one)));
                sng3 = vaddq_u64(sng3, vshrq_n_u64::<63>(vceqq_u64(v3, one)));
                invalid = vorrq_u64(
                    invalid,
                    vorrq_u64(
                        vorrq_u64(vcgtq_u64(v0, n_vec), vcgtq_u64(v1, n_vec)),
                        vorrq_u64(vcgtq_u64(v2, n_vec), vcgtq_u64(v3, n_vec)),
                    ),
                );
            }
            if vaddvq_u64(invalid) != 0 {
                return Err("derived allele count exceeds n".into());
            }
            let mut seg = vaddvq_u64(seg0) + vaddvq_u64(seg1) + vaddvq_u64(seg2) + vaddvq_u64(seg3);
            let mut singletons =
                vaddvq_u64(sng0) + vaddvq_u64(sng1) + vaddvq_u64(sng2) + vaddvq_u64(sng3);
            for &c in &dac[chunks * 8..] {
                if c > nu {
                    return Err("derived allele count exceeds n".into());
                }
                if c > 0 && c < nu {
                    seg += 1;
                    singletons += u64::from(c == 1);
                }
            }
            (seg, singletons)
        }
    };
    #[cfg(target_arch = "x86_64")]
    let (seg, singletons) = if is_x86_feature_detected!("avx2") {
        #[target_feature(enable = "avx2")]
        unsafe fn count_avx2(dac: &[u64], nu: u64) -> Result<(u64, u64)> {
            use core::arch::x86_64::*;
            let len = dac.len();
            let chunks = len / 4;
            let ptr = dac.as_ptr();
            let sign_flip = _mm256_set1_epi64x(i64::MIN);
            let one = _mm256_set1_epi64x(1);
            let n_bias = _mm256_xor_si256(_mm256_set1_epi64x(nu as i64), sign_flip);
            let nm1_bias = _mm256_xor_si256(_mm256_set1_epi64x((nu - 1) as i64), sign_flip);
            let mut seg_v = _mm256_setzero_si256();
            let mut sng_v = _mm256_setzero_si256();
            let mut invalid = _mm256_setzero_si256();
            for i in 0..chunks {
                // SAFETY: `i < len / 4` guarantees 4 `u64` readable per iteration.
                let v = unsafe { _mm256_loadu_si256(ptr.add(i * 4).cast::<__m256i>()) };
                let v_bias = _mm256_xor_si256(v, sign_flip);
                let vm1_bias = _mm256_xor_si256(_mm256_sub_epi64(v, one), sign_flip);
                // Unsigned `v - 1 < nu - 1` iff `1 <= v <= nu - 1`.
                let is_seg = _mm256_cmpgt_epi64(nm1_bias, vm1_bias);
                let is_sng = _mm256_cmpeq_epi64(v, one);
                let is_bad = _mm256_cmpgt_epi64(v_bias, n_bias);
                // Masks are `-1` when true, so subtract to increment.
                seg_v = _mm256_sub_epi64(seg_v, is_seg);
                sng_v = _mm256_sub_epi64(sng_v, is_sng);
                invalid = _mm256_or_si256(invalid, is_bad);
            }
            if _mm256_movemask_epi8(invalid) != 0 {
                return Err("derived allele count exceeds n".into());
            }
            let mut seg_l = [0u64; 4];
            let mut sng_l = [0u64; 4];
            // SAFETY: local 4-element `u64` arrays hold 32 bytes.
            unsafe {
                _mm256_storeu_si256(seg_l.as_mut_ptr().cast::<__m256i>(), seg_v);
                _mm256_storeu_si256(sng_l.as_mut_ptr().cast::<__m256i>(), sng_v);
            }
            let mut seg = seg_l.into_iter().sum::<u64>();
            let mut singletons = sng_l.into_iter().sum::<u64>();
            for &c in &dac[chunks * 4..] {
                if c > nu {
                    return Err("derived allele count exceeds n".into());
                }
                if c > 0 && c < nu {
                    seg += 1;
                    singletons += u64::from(c == 1);
                }
            }
            Ok((seg, singletons))
        }
        // SAFETY: runtime-verified `avx2` support above.
        unsafe { count_avx2(dac, nu)? }
    } else {
        let mut seg = 0u64;
        let mut singletons = 0u64;
        for &c in dac {
            if c > nu {
                return Err("derived allele count exceeds n".into());
            }
            if c > 0 && c < nu {
                seg += 1;
                singletons += u64::from(c == 1);
            }
        }
        (seg, singletons)
    };
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    let (seg, singletons) = {
        let mut seg = 0u64;
        let mut singletons = 0u64;
        for &c in dac {
            if c > nu {
                return Err("derived allele count exceeds n".into());
            }
            if c > 0 && c < nu {
                seg += 1;
                singletons += u64::from(c == 1);
            }
        }
        (seg, singletons)
    };
    if seg == 0 {
        return Ok(f64::NAN);
    }
    let nf = n as f64;
    let (a_n, b_n) = harmonic_ab(n);
    let c_n = 2.0 * (nf * a_n - 2.0 * (nf - 1.0)) / ((nf - 1.0) * (nf - 2.0));
    let v_d = 1.0 + (a_n * a_n / (b_n + a_n * a_n)) * (c_n - (nf + 1.0) / (nf - 1.0));
    let u_d = a_n - 1.0 - v_d;
    let s = seg as f64;
    let var = u_d * s + v_d * s * s;
    if var <= 0.0 || !var.is_finite() {
        return Ok(f64::NAN);
    }
    Ok((s - a_n * (singletons as f64)) / var.sqrt())
}

/// Fu & Li's `F` (1993, with outgroup / unfolded derived singletons `dac == 1`).
///
/// Returns `NaN` when `n < 3` or there are no segregating sites.
/// Uses a portable overflow-checked `u64` accumulator path (discovered with `ideavolve`,
/// task `sfs_fu_li_f`, 2.14x holdout).
pub fn fu_li_f(dac: &[u64], n: usize) -> Result<f64> {
    if n < 3 {
        return Ok(f64::NAN);
    }
    let nf = n as f64;
    let nu = n as u64;
    let mut seg = 0u64;
    let mut singletons = 0u64;
    let half = nu / 2;
    let max_product = half.saturating_mul(nu - half);
    let use_integer = n <= u32::MAX as usize
        && (max_product == 0 || (dac.len() as u128) * (max_product as u128) <= u64::MAX as u128);
    let pi_num = if use_integer {
        let mut acc = [0u64; 8];
        let (chunks, rem) = dac.as_chunks::<8>();
        for chunk in chunks {
            if chunk.iter().any(|&c| c > nu) {
                return Err("derived allele count exceeds n".into());
            }
            for (k, &c) in chunk.iter().enumerate() {
                seg += u64::from(c != 0 && c != nu);
                singletons += u64::from(c == 1);
                acc[k] += c * (nu - c);
            }
        }
        let mut integer_sum: u64 = acc.into_iter().sum();
        for &c in rem {
            if c > nu {
                return Err("derived allele count exceeds n".into());
            }
            seg += u64::from(c != 0 && c != nu);
            singletons += u64::from(c == 1);
            integer_sum += c * (nu - c);
        }
        2.0 * integer_sum as f64
    } else {
        let mut sum = 0.0f64;
        for &c in dac {
            if c > nu {
                return Err("derived allele count exceeds n".into());
            }
            if c > 0 && c < nu {
                seg += 1;
                singletons += u64::from(c == 1);
                let cf = c as f64;
                sum += 2.0 * cf * (nf - cf);
            }
        }
        sum
    };
    if seg == 0 {
        return Ok(f64::NAN);
    }
    let pi = pi_num / (nf * (nf - 1.0));
    let (a_n, b_n) = harmonic_ab(n);
    let a_np1 = a_n + 1.0 / nf;
    let c_n = 2.0 * (nf * a_n - 2.0 * (nf - 1.0)) / ((nf - 1.0) * (nf - 2.0));
    let v_f = (c_n + 2.0 * (nf * nf + nf + 3.0) / (9.0 * nf * (nf - 1.0)) - 2.0 / (nf - 1.0)
        + 4.0 * (nf + 1.0) / ((nf - 1.0) * (nf - 1.0)) * (a_np1 - 2.0 * nf / (nf + 1.0))
        - 4.0 / nf)
        / (a_n * a_n + b_n);
    let u_f = (1.0 + (nf + 1.0) / (3.0 * (nf - 1.0)) - 4.0 / nf) / a_n - v_f;
    let s = seg as f64;
    let var = u_f * s + v_f * s * s;
    if var <= 0.0 || !var.is_finite() {
        return Ok(f64::NAN);
    }
    Ok((pi - (singletons as f64)) / var.sqrt())
}

/// Physical-coordinate windowed Watterson's θ across `[start, end]` inclusive.
/// Returns `(win_start, win_end, theta_w)` for each non-overlapping window.
pub fn windowed_watterson_theta(
    positions: &[u64],
    counts: &[Counts],
    start: u64,
    end: u64,
    width: u64,
    callable: Callable<'_>,
) -> Result<Vec<(u64, u64, f64)>> {
    callable.validate()?;
    if positions.len() != counts.len() || start == 0 || end < start || width == 0 {
        return Err("invalid windowed_watterson_theta arguments".into());
    }
    if positions.windows(2).any(|w| w[1] < w[0]) {
        return Err("positions must be sorted ascending".into());
    }
    let mut out = Vec::new();
    let mut w_start = start;
    let mut lo = positions.partition_point(|&p| p < start);
    while w_start <= end {
        let w_end = w_start.saturating_add(width - 1).min(end);
        let hi = lo + positions[lo..].partition_point(|&p| p <= w_end);
        let theta = watterson_theta(
            &positions[lo..hi],
            &counts[lo..hi],
            w_start,
            w_end,
            callable,
        )?;
        out.push((w_start, w_end, theta));
        lo = hi;
        if w_end == end {
            break;
        }
        w_start = w_end + 1;
    }
    Ok(out)
}
