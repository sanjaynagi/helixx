//! Patterson's admixture statistics (`f2`, `f3`, `D`, `f4-ratio`) matching `scikit-allel`.
use crate::{Counts, Result, sfs};

fn check_biallelic(c: &Counts) -> Result<()> {
    if c.alleles[2] != 0 || c.alleles[3] != 0 {
        return Err("Patterson admixture statistics support biallelic variants only".into());
    }
    Ok(())
}

/// Unbiased estimator `h_hat = (n0 * n1) / (an * (an - 1))` where `2 * h_hat` is
/// population heterozygosity (Patterson et al. 2012).
#[inline]
pub fn h_hat(ac: &Counts) -> f64 {
    let n0 = ac.alleles[0];
    let n1 = ac.alleles[1];
    let an = n0 + n1;
    if an < 2 {
        return f64::NAN;
    }
    (n0 as u128 * n1 as u128) as f64 / (an as u128 * (an - 1) as u128) as f64
}

#[inline]
fn alt_freq(ac: &Counts) -> (f64, f64) {
    let an = ac.alleles[0] + ac.alleles[1];
    if an == 0 {
        (f64::NAN, 0.0)
    } else {
        (ac.alleles[1] as f64 / an as f64, an as f64)
    }
}

/// Per-variant unbiased Patterson `f2(A, B)` matching `scikit-allel.patterson_f2`.
pub fn patterson_f2(aca: &[Counts], acb: &[Counts]) -> Result<Vec<f64>> {
    let n = aca.len();
    if acb.len() != n {
        return Err("allele count arrays must have equal length".into());
    }
    let mut out = Vec::with_capacity(n);
    for (ca, cb) in aca.iter().zip(acb) {
        check_biallelic(ca)?;
        check_biallelic(cb)?;
        let (a, sa) = alt_freq(ca);
        let (b, sb) = alt_freq(cb);
        let ha = h_hat(ca);
        let hb = h_hat(cb);
        let diff = a - b;
        out.push(diff * diff - (ha / sa) - (hb / sb));
    }
    Ok(out)
}

/// Per-variant Patterson `f3(C; A, B)` numerator and denominator `(T, B)`
/// matching `scikit-allel.patterson_f3`.
pub fn patterson_f3(
    acc: &[Counts],
    aca: &[Counts],
    acb: &[Counts],
) -> Result<(Vec<f64>, Vec<f64>)> {
    let n = acc.len();
    if aca.len() != n || acb.len() != n {
        return Err("allele count arrays must have equal length".into());
    }
    let mut num = Vec::with_capacity(n);
    let mut den = Vec::with_capacity(n);
    for ((cc, ca), cb) in acc.iter().zip(aca).zip(acb) {
        check_biallelic(cc)?;
        check_biallelic(ca)?;
        check_biallelic(cb)?;
        let (c, sc) = alt_freq(cc);
        let (a, _) = alt_freq(ca);
        let (b, _) = alt_freq(cb);
        let hc = h_hat(cc);
        let n_val = (c - a) * (c - b) - (hc / sc);
        let d_val = if n_val.is_nan() { f64::NAN } else { 2.0 * hc };
        num.push(n_val);
        den.push(d_val);
    }
    Ok((num, den))
}

/// Per-variant Patterson `D(A, B; C, D)` (ABBA-BABA) numerator and denominator
/// matching `scikit-allel.patterson_d`.
pub fn patterson_d(
    aca: &[Counts],
    acb: &[Counts],
    acc: &[Counts],
    acd: &[Counts],
) -> Result<(Vec<f64>, Vec<f64>)> {
    let n = aca.len();
    if acb.len() != n || acc.len() != n || acd.len() != n {
        return Err("allele count arrays must have equal length".into());
    }
    let mut num = Vec::with_capacity(n);
    let mut den = Vec::with_capacity(n);
    for (((ca, cb), cc), cd) in aca.iter().zip(acb).zip(acc).zip(acd) {
        check_biallelic(ca)?;
        check_biallelic(cb)?;
        check_biallelic(cc)?;
        check_biallelic(cd)?;
        let (a, _) = alt_freq(ca);
        let (b, _) = alt_freq(cb);
        let (c, _) = alt_freq(cc);
        let (d, _) = alt_freq(cd);
        num.push((a - b) * (c - d));
        den.push((a + b - 2.0 * a * b) * (c + d - 2.0 * c * d));
    }
    Ok((num, den))
}

/// Moving-window Patterson `f3(C; A, B)` using prefix sums, matching `scikit-allel.moving_patterson_f3`.
pub fn moving_patterson_f3(
    acc: &[Counts],
    aca: &[Counts],
    acb: &[Counts],
    size: usize,
    step: usize,
    normed: bool,
) -> Result<Vec<f64>> {
    if size == 0 || step == 0 {
        return Err("window size and step must be positive".into());
    }
    let (t, b) = patterson_f3(acc, aca, acb)?;
    let n = t.len();
    if n < size {
        return Ok(Vec::new());
    }
    let mut pt = Vec::with_capacity(n + 1);
    let mut pb = Vec::with_capacity(n + 1);
    let mut pc = Vec::with_capacity(n + 1);
    pt.push(0.0f64);
    pb.push(0.0f64);
    pc.push(0u64);
    let mut st = 0.0f64;
    let mut sb = 0.0f64;
    let mut sc = 0u64;
    for (&ti, &bi) in t.iter().zip(&b) {
        if ti.is_finite() && bi.is_finite() {
            st += ti;
            sb += bi;
            sc += 1;
        }
        pt.push(st);
        pb.push(sb);
        pc.push(sc);
    }
    let mut out = Vec::with_capacity((n - size) / step + 1);
    let mut start = 0usize;
    while start + size <= n {
        let stop = start + size;
        let st = pt[stop] - pt[start];
        let val = if normed {
            let sb = pb[stop] - pb[start];
            if sb == 0.0 { f64::NAN } else { st / sb }
        } else {
            let cnt = pc[stop] - pc[start];
            if cnt == 0 { f64::NAN } else { st / cnt as f64 }
        };
        out.push(val);
        start += step;
    }
    Ok(out)
}

/// Moving-window Patterson `D(A, B; C, D)` using prefix sums, matching `scikit-allel.moving_patterson_d`.
pub fn moving_patterson_d(
    aca: &[Counts],
    acb: &[Counts],
    acc: &[Counts],
    acd: &[Counts],
    size: usize,
    step: usize,
) -> Result<Vec<f64>> {
    if size == 0 || step == 0 {
        return Err("window size and step must be positive".into());
    }
    let (num, den) = patterson_d(aca, acb, acc, acd)?;
    let n = num.len();
    if n < size {
        return Ok(Vec::new());
    }
    let mut pn = Vec::with_capacity(n + 1);
    let mut pd = Vec::with_capacity(n + 1);
    pn.push(0.0f64);
    pd.push(0.0f64);
    let mut sn = 0.0f64;
    let mut sd = 0.0f64;
    for (&ni, &di) in num.iter().zip(&den) {
        if !ni.is_nan() {
            sn += ni;
        }
        if !di.is_nan() {
            sd += di;
        }
        pn.push(sn);
        pd.push(sd);
    }
    let mut out = Vec::with_capacity((n - size) / step + 1);
    let mut start = 0usize;
    while start + size <= n {
        let stop = start + size;
        let sd = pd[stop] - pd[start];
        out.push(if sd == 0.0 {
            f64::NAN
        } else {
            (pn[stop] - pn[start]) / sd
        });
        start += step;
    }
    Ok(out)
}

/// Summary of a block-jackknifed admixture statistic (`f3` or `D`).
#[derive(Debug, Clone, PartialEq)]
pub struct AdmixtureSummary {
    pub estimate: f64,
    pub standard_error: f64,
    pub z_score: f64,
    pub block_values: Vec<f64>,
    pub jackknife_values: Vec<f64>,
}

/// Block-jackknifed average Patterson `f3(C; A, B)` matching `scikit-allel.average_patterson_f3`.
pub fn average_patterson_f3(
    acc: &[Counts],
    aca: &[Counts],
    acb: &[Counts],
    blen: usize,
    normed: bool,
) -> Result<AdmixtureSummary> {
    if blen == 0 {
        return Err("block length must be positive".into());
    }
    let (t, b) = patterson_f3(acc, aca, acb)?;
    let n_blocks = t.len() / blen;
    if n_blocks < 2 {
        return Err("need at least two full blocks for jackknife".into());
    }
    if normed {
        let mut t_total = 0.0f64;
        let mut b_total = 0.0f64;
        for (&ti, &bi) in t.iter().zip(&b) {
            if ti.is_finite() && bi.is_finite() {
                t_total += ti;
                b_total += bi;
            }
        }
        let overall = t_total / b_total;
        let mut t_bsum = Vec::with_capacity(n_blocks);
        let mut b_bsum = Vec::with_capacity(n_blocks);
        let mut vb = Vec::with_capacity(n_blocks);
        for blk in 0..n_blocks {
            let s = blk * blen;
            let mut st = 0.0f64;
            let mut sb = 0.0f64;
            for (&ti, &bi) in t[s..s + blen].iter().zip(&b[s..s + blen]) {
                if ti.is_finite() && bi.is_finite() {
                    st += ti;
                    sb += bi;
                }
            }
            t_bsum.push(st);
            b_bsum.push(sb);
            vb.push(st / sb);
        }
        let jk = sfs::block_jackknife_ratio(&t_bsum, &b_bsum)?;
        Ok(AdmixtureSummary {
            estimate: overall,
            standard_error: jk.standard_error,
            z_score: overall / jk.standard_error,
            block_values: vb,
            jackknife_values: jk.values,
        })
    } else {
        let valid: Vec<f64> = t.iter().copied().filter(|v| !v.is_nan()).collect();
        let overall = valid.iter().sum::<f64>() / valid.len() as f64;
        let mut vb = Vec::with_capacity(n_blocks);
        for blk in 0..n_blocks {
            let s = blk * blen;
            let mut sum = 0.0f64;
            let mut cnt = 0usize;
            for &v in &t[s..s + blen] {
                if !v.is_nan() {
                    sum += v;
                    cnt += 1;
                }
            }
            vb.push(sum / cnt as f64);
        }
        let jk = sfs::block_jackknife(&vb)?;
        Ok(AdmixtureSummary {
            estimate: overall,
            standard_error: jk.standard_error,
            z_score: overall / jk.standard_error,
            block_values: vb,
            jackknife_values: jk.values,
        })
    }
}

/// Block-jackknifed average Patterson `D(A, B; C, D)` matching `scikit-allel.average_patterson_d`.
pub fn average_patterson_d(
    aca: &[Counts],
    acb: &[Counts],
    acc: &[Counts],
    acd: &[Counts],
    blen: usize,
) -> Result<AdmixtureSummary> {
    if blen == 0 {
        return Err("block length must be positive".into());
    }
    let (num, den) = patterson_d(aca, acb, acc, acd)?;
    let n_blocks = num.len() / blen;
    if n_blocks < 2 {
        return Err("need at least two full blocks for jackknife".into());
    }
    let num_total: f64 = num.iter().filter(|v| !v.is_nan()).sum();
    let den_total: f64 = den.iter().filter(|v| !v.is_nan()).sum();
    let overall = num_total / den_total;
    let mut n_bsum = Vec::with_capacity(n_blocks);
    let mut d_bsum = Vec::with_capacity(n_blocks);
    let mut vb = Vec::with_capacity(n_blocks);
    for blk in 0..n_blocks {
        let s = blk * blen;
        let sn: f64 = num[s..s + blen].iter().filter(|v| !v.is_nan()).sum();
        let sd: f64 = den[s..s + blen].iter().filter(|v| !v.is_nan()).sum();
        n_bsum.push(sn);
        d_bsum.push(sd);
        vb.push(sn / sd);
    }
    let jk = sfs::block_jackknife_ratio(&n_bsum, &d_bsum)?;
    Ok(AdmixtureSummary {
        estimate: overall,
        standard_error: jk.standard_error,
        z_score: overall / jk.standard_error,
        block_values: vb,
        jackknife_values: jk.values,
    })
}

/// Patterson et al. (2012) `f4-ratio` ancestry proportion estimator:
/// `f4(A, D; X, C) / f4(A, D; B, C) = sum((a - d)(x - c)) / sum((a - d)(b - c))`.
pub fn f4_ratio(
    aca: &[Counts],
    acb: &[Counts],
    acc: &[Counts],
    acd: &[Counts],
    acx: &[Counts],
) -> Result<f64> {
    let n = aca.len();
    if acb.len() != n || acc.len() != n || acd.len() != n || acx.len() != n {
        return Err("allele count arrays must have equal length".into());
    }
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    for ((((ca, cb), cc), cd), cx) in aca.iter().zip(acb).zip(acc).zip(acd).zip(acx) {
        check_biallelic(ca)?;
        check_biallelic(cb)?;
        check_biallelic(cc)?;
        check_biallelic(cd)?;
        check_biallelic(cx)?;
        let (a, _) = alt_freq(ca);
        let (b, _) = alt_freq(cb);
        let (c, _) = alt_freq(cc);
        let (d, _) = alt_freq(cd);
        let (x, _) = alt_freq(cx);
        let ad = a - d;
        let t_num = ad * (x - c);
        let t_den = ad * (b - c);
        if t_num.is_finite() && t_den.is_finite() {
            num += t_num;
            den += t_den;
        }
    }
    Ok(if den == 0.0 { f64::NAN } else { num / den })
}

const ADMIX_EPS: f64 = 1e-5;

/// Configuration for ADMIXTURE-style model-based ancestry estimation
/// (Alexander, Novembre & Lange 2009).
#[derive(Debug, Clone, Copy)]
pub struct AdmixtureOptions {
    /// Number of ancestral populations (`K >= 1`).
    pub k: usize,
    /// Maximum EM (or SQUAREM) iterations.
    pub max_iter: usize,
    /// Log-likelihood convergence tolerance (`|ΔL| < tol`).
    pub tol: f64,
    /// Deterministic PRNG seed for `(Q, F)` initialisation.
    pub seed: u64,
    /// Enable SQUAREM-1 acceleration with monotone log-likelihood safeguard.
    pub accelerate: bool,
}

impl Default for AdmixtureOptions {
    fn default() -> Self {
        Self {
            k: 2,
            max_iter: 200,
            tol: 1e-4,
            seed: 42,
            accelerate: true,
        }
    }
}

/// Fitted ADMIXTURE ancestry proportions (`Q`) and ancestral allele frequencies (`F`).
#[derive(Debug, Clone)]
pub struct AdmixtureResult {
    pub k: usize,
    pub n_samples: usize,
    pub n_variants: usize,
    /// Row-major `(n_samples, k)` ancestry proportions (each row sums to 1).
    pub q: Vec<f64>,
    /// Row-major `(n_variants, k)` ancestral alternate-allele frequencies in `[1e-5, 1-1e-5]`.
    pub f: Vec<f64>,
    /// Final binomial log-likelihood (excluding constant `ln(2 choose g)`).
    pub log_likelihood: f64,
    pub iterations: usize,
    pub converged: bool,
}

#[inline]
fn next_u64(state: &mut u64) -> u64 {
    *state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    *state
}

#[inline]
fn next_uniform(state: &mut u64) -> f64 {
    ((next_u64(state) >> 11) as f64) / ((1u64 << 53) as f64)
}

#[inline]
fn clamp_f(x: f64) -> f64 {
    x.clamp(ADMIX_EPS, 1.0 - ADMIX_EPS)
}

fn project_simplex_rows(q: &mut [f64], k: usize) {
    for row in q.chunks_exact_mut(k) {
        let mut s = 0.0f64;
        for x in row.iter_mut() {
            *x = x.max(ADMIX_EPS);
            s += *x;
        }
        let inv = 1.0 / s;
        for x in row.iter_mut() {
            *x *= inv;
        }
    }
}

/// Compute one exact ADMIXTURE EM step and the log-likelihood at the *input* `(q, f)`.
fn em_step(
    dosages: &[i8],
    n_variants: usize,
    n_samples: usize,
    k: usize,
    q: &[f64],
    f: &[f64],
) -> (Vec<f64>, Vec<f64>, f64) {
    let process_range = |v_start: usize, v_end: usize| -> (Vec<f64>, Vec<f64>, f64) {
        let mut f_part = vec![0.0f64; (v_end - v_start) * k];
        let mut q_acc = vec![0.0f64; n_samples * k];
        let mut ll = 0.0f64;
        let mut num_f = vec![0.0f64; k];
        let mut den_f = vec![0.0f64; k];

        for v in v_start..v_end {
            let row = &dosages[v * n_samples..(v + 1) * n_samples];
            let f_row = &f[v * k..(v + 1) * k];
            num_f.fill(0.0);
            den_f.fill(0.0);

            for (i, &g_raw) in row.iter().enumerate() {
                if g_raw < 0 {
                    continue;
                }
                let g = g_raw as f64;
                let g_ref = 2.0 - g;
                let q_row = &q[i * k..(i + 1) * k];
                let mut p_ij = 0.0f64;
                for c in 0..k {
                    p_ij += q_row[c] * f_row[c];
                }
                let p = clamp_f(p_ij);
                let r = 1.0 - p;
                if g > 0.0 {
                    ll += g * p.ln();
                }
                if g_ref > 0.0 {
                    ll += g_ref * r.ln();
                }
                let inv_p = g / p;
                let inv_r = g_ref / r;
                let qa_row = &mut q_acc[i * k..(i + 1) * k];
                for c in 0..k {
                    let fk = f_row[c];
                    let qk = q_row[c];
                    let alt_w = qk * fk * inv_p;
                    let ref_w = qk * (1.0 - fk) * inv_r;
                    num_f[c] += alt_w;
                    den_f[c] += alt_w + ref_w;
                    qa_row[c] += alt_w + ref_w;
                }
            }
            let out_f = &mut f_part[(v - v_start) * k..(v - v_start + 1) * k];
            for c in 0..k {
                out_f[c] = if den_f[c] > 0.0 {
                    clamp_f(num_f[c] / den_f[c])
                } else {
                    f_row[c]
                };
            }
        }
        (q_acc, f_part, ll)
    };

    // `f_new` is written directly to disjoint row slices per variant chunk, while each
    // Rayon worker reuses a single `q_acc` buffer via `fold`/`reduce`.
    #[cfg(feature = "parallel")]
    let (mut q_new, f_new, ll) = if n_variants >= 64 {
        use rayon::prelude::*;
        let mut f_tot = vec![0.0f64; n_variants * k];
        let (q_tot, ll_tot) = f_tot
            .par_chunks_mut(64 * k)
            .enumerate()
            .fold(
                || (vec![0.0f64; n_samples * k], 0.0f64),
                |(mut q_acc, mut ll_acc), (c, f_chunk)| {
                    let v_start = c * 64;
                    let v_end = v_start + f_chunk.len() / k;
                    let mut num_f = vec![0.0f64; k];
                    let mut den_f = vec![0.0f64; k];
                    for v in v_start..v_end {
                        let row = &dosages[v * n_samples..(v + 1) * n_samples];
                        let f_row = &f[v * k..(v + 1) * k];
                        num_f.fill(0.0);
                        den_f.fill(0.0);
                        for (i, &g_raw) in row.iter().enumerate() {
                            if g_raw < 0 {
                                continue;
                            }
                            let g = g_raw as f64;
                            let g_ref = 2.0 - g;
                            let q_row = &q[i * k..(i + 1) * k];
                            let mut p_ij = 0.0f64;
                            for col in 0..k {
                                p_ij += q_row[col] * f_row[col];
                            }
                            let p = clamp_f(p_ij);
                            let r = 1.0 - p;
                            if g > 0.0 {
                                ll_acc += g * p.ln();
                            }
                            if g_ref > 0.0 {
                                ll_acc += g_ref * r.ln();
                            }
                            let inv_p = g / p;
                            let inv_r = g_ref / r;
                            let qa_row = &mut q_acc[i * k..(i + 1) * k];
                            for col in 0..k {
                                let fk = f_row[col];
                                let qk = q_row[col];
                                let alt_w = qk * fk * inv_p;
                                let ref_w = qk * (1.0 - fk) * inv_r;
                                num_f[col] += alt_w;
                                den_f[col] += alt_w + ref_w;
                                qa_row[col] += alt_w + ref_w;
                            }
                        }
                        let out_f = &mut f_chunk[(v - v_start) * k..(v - v_start + 1) * k];
                        for col in 0..k {
                            out_f[col] = if den_f[col] > 0.0 {
                                clamp_f(num_f[col] / den_f[col])
                            } else {
                                f_row[col]
                            };
                        }
                    }
                    (q_acc, ll_acc)
                },
            )
            .reduce(
                || (vec![0.0f64; n_samples * k], 0.0f64),
                |(mut qa, la), (qb, lb)| {
                    for (dst, src) in qa.iter_mut().zip(qb) {
                        *dst += src;
                    }
                    (qa, la + lb)
                },
            );
        (q_tot, f_tot, ll_tot)
    } else {
        process_range(0, n_variants)
    };
    #[cfg(not(feature = "parallel"))]
    let (mut q_new, f_new, ll) = process_range(0, n_variants);

    // Normalise Q rows (keep previous row for completely uncalled samples).
    for (i, row) in q_new.chunks_exact_mut(k).enumerate() {
        let s: f64 = row.iter().sum();
        if s > 0.0 {
            let inv = 1.0 / s;
            for x in row.iter_mut() {
                *x *= inv;
            }
        } else {
            row.copy_from_slice(&q[i * k..(i + 1) * k]);
        }
    }
    (q_new, f_new, ll)
}

fn eval_ll(
    dosages: &[i8],
    n_variants: usize,
    n_samples: usize,
    k: usize,
    q: &[f64],
    f: &[f64],
) -> f64 {
    let sum_range = |v_start: usize, v_end: usize| -> f64 {
        let mut ll = 0.0f64;
        for v in v_start..v_end {
            let row = &dosages[v * n_samples..(v + 1) * n_samples];
            let f_row = &f[v * k..(v + 1) * k];
            for (i, &g_raw) in row.iter().enumerate() {
                if g_raw < 0 {
                    continue;
                }
                let q_row = &q[i * k..(i + 1) * k];
                let mut p_ij = 0.0f64;
                for c in 0..k {
                    p_ij += q_row[c] * f_row[c];
                }
                let p = clamp_f(p_ij);
                let g = g_raw as f64;
                if g > 0.0 {
                    ll += g * p.ln();
                }
                if g_raw < 2 {
                    ll += (2.0 - g) * (1.0 - p).ln();
                }
            }
        }
        ll
    };
    #[cfg(feature = "parallel")]
    if n_variants >= 64 {
        use rayon::prelude::*;
        let chunk = 64usize;
        return (0..n_variants.div_ceil(chunk))
            .into_par_iter()
            .map(|c| {
                let s = c * chunk;
                let e = (s + chunk).min(n_variants);
                sum_range(s, e)
            })
            .sum();
    }
    sum_range(0, n_variants)
}

/// Fit ADMIXTURE model-based ancestry proportions `Q` (`n_samples x K`) and ancestral
/// allele frequencies `F` (`n_variants x K`) via EM with optional SQUAREM-1 acceleration
/// and a monotone log-likelihood safeguard.
pub fn admixture_em(
    dosages: &[i8],
    n_variants: usize,
    n_samples: usize,
    options: AdmixtureOptions,
) -> Result<AdmixtureResult> {
    let expected = n_variants
        .checked_mul(n_samples)
        .ok_or("dosage matrix shape overflow")?;
    if dosages.len() != expected {
        return Err("invalid dosage matrix shape".into());
    }
    if dosages.iter().any(|&g| g > 2) {
        return Err("admixture_em expects diploid dosages in 0, 1, 2, or <0".into());
    }
    let k = options.k;
    if k == 0 || n_samples == 0 || n_variants == 0 {
        return Err("admixture_em requires k >= 1, n_samples >= 1, and n_variants >= 1".into());
    }
    if !options.tol.is_finite() || options.tol < 0.0 {
        return Err("admixture_em tol must be finite and non-negative".into());
    }
    let nk_s = n_samples
        .checked_mul(k)
        .ok_or("admixture_em Q matrix shape overflow")?;
    let _ = n_variants
        .checked_mul(k)
        .ok_or("admixture_em F matrix shape overflow")?;

    let mut seed = options.seed ^ 0x9e37_79b9_7f4a_7c15;
    let mut q = vec![0.0f64; nk_s];
    for x in &mut q {
        *x = 0.05 + next_uniform(&mut seed);
    }
    project_simplex_rows(&mut q, k);

    let mut f = vec![0.0f64; n_variants * k];
    for x in &mut f {
        *x = clamp_f(next_uniform(&mut seed));
    }

    if options.max_iter == 0 {
        let ll0 = eval_ll(dosages, n_variants, n_samples, k, &q, &f);
        return Ok(AdmixtureResult {
            k,
            n_samples,
            n_variants,
            q,
            f,
            log_likelihood: ll0,
            iterations: 0,
            converged: false,
        });
    }

    let mut converged = false;
    let mut iters = 0usize;
    let mut final_ll = f64::NEG_INFINITY;

    if options.accelerate && k > 1 {
        for iter in 0..options.max_iter {
            iters = iter + 1;
            let (q1, f1, ll0) = em_step(dosages, n_variants, n_samples, k, &q, &f);
            let (q2, f2, ll1) = em_step(dosages, n_variants, n_samples, k, &q1, &f1);
            let ll2 = eval_ll(dosages, n_variants, n_samples, k, &q2, &f2);
            // SQUAREM-1 step: alpha = -clamp(||r|| / ||v||, 1, 50).
            let mut r_sq = 0.0f64;
            let mut v_sq = 0.0f64;
            for i in 0..q.len() {
                let r = q1[i] - q[i];
                let v = (q2[i] - q1[i]) - r;
                r_sq += r * r;
                v_sq += v * v;
            }
            for i in 0..f.len() {
                let r = f1[i] - f[i];
                let v = (f2[i] - f1[i]) - r;
                r_sq += r * r;
                v_sq += v * v;
            }
            let mut accepted = false;
            if v_sq > 1e-24 && r_sq > 0.0 {
                let alpha = -(r_sq.sqrt() / v_sq.sqrt()).clamp(1.0, 50.0);
                let mut qp = Vec::with_capacity(q.len());
                for i in 0..q.len() {
                    let r = q1[i] - q[i];
                    let v = (q2[i] - q1[i]) - r;
                    qp.push(q[i] - 2.0 * alpha * r + alpha * alpha * v);
                }
                project_simplex_rows(&mut qp, k);
                let mut fp = Vec::with_capacity(f.len());
                for i in 0..f.len() {
                    let r = f1[i] - f[i];
                    let v = (f2[i] - f1[i]) - r;
                    fp.push(clamp_f(f[i] - 2.0 * alpha * r + alpha * alpha * v));
                }
                // Stabilisation EM step from extrapolated point (no pre-rejection on `ll_p` vs `ll1`).
                let (q3, f3, _) = em_step(dosages, n_variants, n_samples, k, &qp, &fp);
                let ll3 = eval_ll(dosages, n_variants, n_samples, k, &q3, &f3);
                if ll3.is_finite() && ll3 >= ll2 {
                    q = q3;
                    f = f3;
                    final_ll = ll3;
                    accepted = true;
                }
            }
            if !accepted {
                q = q2;
                f = f2;
                final_ll = ll2;
            }
            let _ = ll1;
            if (final_ll - ll0).abs() < options.tol {
                converged = true;
                break;
            }
        }
    } else {
        // Plain EM: evaluate initial LL once, then run at most `max_iter` EM steps.
        let mut ll_prev = eval_ll(dosages, n_variants, n_samples, k, &q, &f);
        final_ll = ll_prev;
        for iter in 0..options.max_iter {
            iters = iter + 1;
            let (qn, fn_, ll_cur) = em_step(dosages, n_variants, n_samples, k, &q, &f);
            q = qn;
            f = fn_;
            final_ll = ll_cur;
            if (ll_cur - ll_prev).abs() < options.tol {
                converged = true;
                break;
            }
            ll_prev = ll_cur;
        }
        if !converged && options.max_iter > 0 {
            final_ll = eval_ll(dosages, n_variants, n_samples, k, &q, &f);
        }
    }

    Ok(AdmixtureResult {
        k,
        n_samples,
        n_variants,
        q,
        f,
        log_likelihood: final_ll,
        iterations: iters,
        converged,
    })
}
