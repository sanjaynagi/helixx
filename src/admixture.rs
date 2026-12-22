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
        num.push((c - a) * (c - b) - (hc / sc));
        den.push(2.0 * hc);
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
        if !ti.is_nan() {
            st += ti;
            sc += 1;
        }
        if !bi.is_nan() {
            sb += bi;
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
        let t_total: f64 = t.iter().filter(|v| !v.is_nan()).sum();
        let b_total: f64 = b.iter().filter(|v| !v.is_nan()).sum();
        let overall = t_total / b_total;
        let mut t_bsum = Vec::with_capacity(n_blocks);
        let mut b_bsum = Vec::with_capacity(n_blocks);
        let mut vb = Vec::with_capacity(n_blocks);
        for blk in 0..n_blocks {
            let s = blk * blen;
            let st: f64 = t[s..s + blen].iter().filter(|v| !v.is_nan()).sum();
            let sb: f64 = b[s..s + blen].iter().filter(|v| !v.is_nan()).sum();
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
