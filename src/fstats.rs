//! Patterson's f-statistics (`f2`, `f3`, `D`, `f4-ratio`) matching `scikit-allel`.
//!
//! For ADMIXTOOLS-style block-jackknifed pseudohaploid ancient-DNA `D`/`f3` tests,
//! see [`crate::adna::qp_dstat`] and [`crate::adna::qp_f3`].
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
    let n0 = u128::from(ac.alleles[0]);
    let n1 = u128::from(ac.alleles[1]);
    let an = n0 + n1;
    if an < 2 {
        return f64::NAN;
    }
    if an <= (u64::MAX as u128) {
        (n0 * n1) as f64 / (an * (an - 1)) as f64
    } else {
        (n0 as f64 * n1 as f64) / (an as f64 * (an - 1) as f64)
    }
}

#[inline]
fn alt_freq(ac: &Counts) -> (f64, f64) {
    let an = u128::from(ac.alleles[0]) + u128::from(ac.alleles[1]);
    if an == 0 {
        (f64::NAN, 0.0)
    } else {
        (ac.alleles[1] as f64 / an as f64, an as f64)
    }
}

/// Per-variant unbiased Patterson `f2(A, B)` matching `scikit-allel.patterson_f2`.
///
/// Uses a NEON `vdivq_f64` pairwise kernel on `aarch64` (discovered with
/// `ideavolve`, task `admixture_patterson_f2`, 3.17x holdout).
pub fn patterson_f2(aca: &[Counts], acb: &[Counts]) -> Result<Vec<f64>> {
    let n = aca.len();
    if acb.len() != n {
        return Err("allele count arrays must have equal length".into());
    }
    let mut out = Vec::with_capacity(n);
    #[cfg(target_arch = "aarch64")]
    {
        use core::arch::aarch64::*;
        let mut i = 0usize;
        while i + 2 <= n {
            let ca0 = &aca[i];
            let cb0 = &acb[i];
            let ca1 = &aca[i + 1];
            let cb1 = &acb[i + 1];
            check_biallelic(ca0)?;
            check_biallelic(cb0)?;
            check_biallelic(ca1)?;
            check_biallelic(cb1)?;
            let ana0 = ca0.alleles[0].wrapping_add(ca0.alleles[1]);
            let ana1 = ca1.alleles[0].wrapping_add(ca1.alleles[1]);
            let anb0 = cb0.alleles[0].wrapping_add(cb0.alleles[1]);
            let anb1 = cb1.alleles[0].wrapping_add(cb1.alleles[1]);
            if ca0.alleles[0] > u64::MAX - ca0.alleles[1]
                || cb0.alleles[0] > u64::MAX - cb0.alleles[1]
                || ca1.alleles[0] > u64::MAX - ca1.alleles[1]
                || cb1.alleles[0] > u64::MAX - cb1.alleles[1]
                || ana0 < 2
                || ana1 < 2
                || anb0 < 2
                || anb1 < 2
            {
                for (ca, cb) in [(ca0, cb0), (ca1, cb1)] {
                    let (a, sa) = alt_freq(ca);
                    let (b, sb) = alt_freq(cb);
                    let ha = h_hat(ca);
                    let hb = h_hat(cb);
                    let diff = a - b;
                    out.push(diff * diff - (ha / sa) - (hb / sb));
                }
            } else {
                // SAFETY: pure NEON arithmetic on two validated non-overflowing biallelic sites.
                unsafe {
                    let a = vdivq_f64(
                        vld1q_f64([ca0.alleles[1] as f64, ca1.alleles[1] as f64].as_ptr()),
                        vld1q_f64([ana0 as f64, ana1 as f64].as_ptr()),
                    );
                    let b = vdivq_f64(
                        vld1q_f64([cb0.alleles[1] as f64, cb1.alleles[1] as f64].as_ptr()),
                        vld1q_f64([anb0 as f64, anb1 as f64].as_ptr()),
                    );
                    let one = vdupq_n_f64(1.0);
                    let ha = vdivq_f64(
                        vmulq_f64(a, vsubq_f64(one, a)),
                        vld1q_f64([(ana0 - 1) as f64, (ana1 - 1) as f64].as_ptr()),
                    );
                    let hb = vdivq_f64(
                        vmulq_f64(b, vsubq_f64(one, b)),
                        vld1q_f64([(anb0 - 1) as f64, (anb1 - 1) as f64].as_ptr()),
                    );
                    let diff = vsubq_f64(a, b);
                    let res = vsubq_f64(vmulq_f64(diff, diff), vaddq_f64(ha, hb));
                    out.push(vgetq_lane_f64::<0>(res));
                    out.push(vgetq_lane_f64::<1>(res));
                }
            }
            i += 2;
        }
        while i < n {
            let ca = &aca[i];
            let cb = &acb[i];
            check_biallelic(ca)?;
            check_biallelic(cb)?;
            let (a, sa) = alt_freq(ca);
            let (b, sb) = alt_freq(cb);
            let ha = h_hat(ca);
            let hb = h_hat(cb);
            let diff = a - b;
            out.push(diff * diff - (ha / sa) - (hb / sb));
            i += 1;
        }
    }
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        #[target_feature(enable = "avx2")]
        unsafe fn f2_avx2(aca: &[Counts], acb: &[Counts], out: &mut Vec<f64>) -> Result<()> {
            use core::arch::x86_64::*;
            let n = aca.len();
            let one = _mm256_set1_pd(1.0);
            let mut i = 0usize;
            while i + 4 <= n {
                let (mut a0, mut a1, mut an_a) = ([0.0f64; 4], [0.0f64; 4], [0.0f64; 4]);
                let (mut b0, mut b1, mut an_b) = ([0.0f64; 4], [0.0f64; 4], [0.0f64; 4]);
                let mut slow = false;
                for k in 0..4 {
                    let ca = &aca[i + k];
                    let cb = &acb[i + k];
                    check_biallelic(ca)?;
                    check_biallelic(cb)?;
                    if ca.alleles[0] > u64::MAX - ca.alleles[1]
                        || cb.alleles[0] > u64::MAX - cb.alleles[1]
                    {
                        slow = true;
                    } else {
                        let ana = ca.alleles[0] + ca.alleles[1];
                        let anb = cb.alleles[0] + cb.alleles[1];
                        if ana < 2 || anb < 2 {
                            slow = true;
                        } else {
                            a0[k] = ca.alleles[1] as f64;
                            a1[k] = ana as f64;
                            an_a[k] = (ana - 1) as f64;
                            b0[k] = cb.alleles[1] as f64;
                            b1[k] = anb as f64;
                            an_b[k] = (anb - 1) as f64;
                        }
                    }
                }
                if slow {
                    for k in 0..4 {
                        let (a, sa) = alt_freq(&aca[i + k]);
                        let (b, sb) = alt_freq(&acb[i + k]);
                        let diff = a - b;
                        out.push(
                            diff * diff - (h_hat(&aca[i + k]) / sa) - (h_hat(&acb[i + k]) / sb),
                        );
                    }
                } else {
                    // SAFETY: local 4-element `f64` arrays hold 32 bytes; `ana, anb >= 2`.
                    unsafe {
                        let a = _mm256_div_pd(
                            _mm256_loadu_pd(a0.as_ptr()),
                            _mm256_loadu_pd(a1.as_ptr()),
                        );
                        let b = _mm256_div_pd(
                            _mm256_loadu_pd(b0.as_ptr()),
                            _mm256_loadu_pd(b1.as_ptr()),
                        );
                        let ha = _mm256_div_pd(
                            _mm256_mul_pd(a, _mm256_sub_pd(one, a)),
                            _mm256_loadu_pd(an_a.as_ptr()),
                        );
                        let hb = _mm256_div_pd(
                            _mm256_mul_pd(b, _mm256_sub_pd(one, b)),
                            _mm256_loadu_pd(an_b.as_ptr()),
                        );
                        let diff = _mm256_sub_pd(a, b);
                        let res = _mm256_sub_pd(_mm256_mul_pd(diff, diff), _mm256_add_pd(ha, hb));
                        let mut rl = [0.0f64; 4];
                        _mm256_storeu_pd(rl.as_mut_ptr(), res);
                        out.extend_from_slice(&rl);
                    }
                }
                i += 4;
            }
            while i < n {
                check_biallelic(&aca[i])?;
                check_biallelic(&acb[i])?;
                let (a, sa) = alt_freq(&aca[i]);
                let (b, sb) = alt_freq(&acb[i]);
                let diff = a - b;
                out.push(diff * diff - (h_hat(&aca[i]) / sa) - (h_hat(&acb[i]) / sb));
                i += 1;
            }
            Ok(())
        }
        // SAFETY: runtime-verified `avx2` support above.
        unsafe { f2_avx2(aca, acb, &mut out)? };
    } else {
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
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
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
///
/// Uses portable reciprocal-multiply arithmetic (discovered with `ideavolve`,
/// task `admixture_patterson_f3`, 2.27x holdout).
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
        let sc_u = u128::from(cc.alleles[0]) + u128::from(cc.alleles[1]);
        let sa_u = u128::from(ca.alleles[0]) + u128::from(ca.alleles[1]);
        let sb_u = u128::from(cb.alleles[0]) + u128::from(cb.alleles[1]);
        let inv_sc = if sc_u == 0 {
            f64::NAN
        } else {
            1.0 / sc_u as f64
        };
        let inv_sa = if sa_u == 0 {
            f64::NAN
        } else {
            1.0 / sa_u as f64
        };
        let inv_sb = if sb_u == 0 {
            f64::NAN
        } else {
            1.0 / sb_u as f64
        };
        let c = cc.alleles[1] as f64 * inv_sc;
        let a = ca.alleles[1] as f64 * inv_sa;
        let b = cb.alleles[1] as f64 * inv_sb;
        let hc = if sc_u < 2 {
            f64::NAN
        } else {
            let sc = sc_u as f64;
            (cc.alleles[0] as f64 * cc.alleles[1] as f64) * (1.0 / (sc * (sc - 1.0)))
        };
        let n_val = (c - a) * (c - b) - (hc * inv_sc);
        let d_val = if n_val.is_nan() { f64::NAN } else { 2.0 * hc };
        num.push(n_val);
        den.push(d_val);
    }
    Ok((num, den))
}

/// Per-variant Patterson `D(A, B; C, D)` (ABBA-BABA) numerator and denominator
/// matching `scikit-allel.patterson_d`.
///
/// Uses a NEON `vld4q_u64` pairwise kernel on `aarch64` (discovered with
/// `ideavolve`, task `admixture_patterson_d`, 1.70x holdout).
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
    #[cfg(target_arch = "aarch64")]
    {
        use core::arch::aarch64::*;
        let mut i = 0usize;
        while i + 2 <= n {
            let c_a0 = &aca[i];
            let c_a1 = &aca[i + 1];
            let c_b0 = &acb[i];
            let c_b1 = &acb[i + 1];
            let c_c0 = &acc[i];
            let c_c1 = &acc[i + 1];
            let c_d0 = &acd[i];
            let c_d1 = &acd[i + 1];
            check_biallelic(c_a0)?;
            check_biallelic(c_a1)?;
            check_biallelic(c_b0)?;
            check_biallelic(c_b1)?;
            check_biallelic(c_c0)?;
            check_biallelic(c_c1)?;
            check_biallelic(c_d0)?;
            check_biallelic(c_d1)?;
            // SAFETY: pure NEON vector math on two validated biallelic variants.
            unsafe {
                let a0 = vld1q_f64([c_a0.alleles[0] as f64, c_a1.alleles[0] as f64].as_ptr());
                let a1 = vld1q_f64([c_a0.alleles[1] as f64, c_a1.alleles[1] as f64].as_ptr());
                let b0 = vld1q_f64([c_b0.alleles[0] as f64, c_b1.alleles[0] as f64].as_ptr());
                let b1 = vld1q_f64([c_b0.alleles[1] as f64, c_b1.alleles[1] as f64].as_ptr());
                let c0 = vld1q_f64([c_c0.alleles[0] as f64, c_c1.alleles[0] as f64].as_ptr());
                let c1 = vld1q_f64([c_c0.alleles[1] as f64, c_c1.alleles[1] as f64].as_ptr());
                let d0 = vld1q_f64([c_d0.alleles[0] as f64, c_d1.alleles[0] as f64].as_ptr());
                let d1 = vld1q_f64([c_d0.alleles[1] as f64, c_d1.alleles[1] as f64].as_ptr());
                let a = vdivq_f64(a1, vaddq_f64(a0, a1));
                let b = vdivq_f64(b1, vaddq_f64(b0, b1));
                let c = vdivq_f64(c1, vaddq_f64(c0, c1));
                let d = vdivq_f64(d1, vaddq_f64(d0, d1));
                let nv = vmulq_f64(vsubq_f64(a, b), vsubq_f64(c, d));
                let two = vdupq_n_f64(2.0);
                let ab = vsubq_f64(vaddq_f64(a, b), vmulq_f64(two, vmulq_f64(a, b)));
                let cd = vsubq_f64(vaddq_f64(c, d), vmulq_f64(two, vmulq_f64(c, d)));
                let dv = vmulq_f64(ab, cd);
                num.push(vgetq_lane_f64::<0>(nv));
                num.push(vgetq_lane_f64::<1>(nv));
                den.push(vgetq_lane_f64::<0>(dv));
                den.push(vgetq_lane_f64::<1>(dv));
            }
            i += 2;
        }
        while i < n {
            check_biallelic(&aca[i])?;
            check_biallelic(&acb[i])?;
            check_biallelic(&acc[i])?;
            check_biallelic(&acd[i])?;
            let (a, _) = alt_freq(&aca[i]);
            let (b, _) = alt_freq(&acb[i]);
            let (c, _) = alt_freq(&acc[i]);
            let (d, _) = alt_freq(&acd[i]);
            num.push((a - b) * (c - d));
            den.push((a + b - 2.0 * a * b) * (c + d - 2.0 * c * d));
            i += 1;
        }
    }
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        #[target_feature(enable = "avx2")]
        unsafe fn patterson_d_avx2(
            aca: &[Counts],
            acb: &[Counts],
            acc: &[Counts],
            acd: &[Counts],
            num: &mut Vec<f64>,
            den: &mut Vec<f64>,
        ) -> Result<()> {
            use core::arch::x86_64::*;
            let n = aca.len();
            let two = _mm256_set1_pd(2.0);
            let mut i = 0usize;
            while i + 4 <= n {
                let (mut a0, mut a1, mut b0, mut b1) =
                    ([0.0f64; 4], [0.0f64; 4], [0.0f64; 4], [0.0f64; 4]);
                let (mut c0, mut c1, mut d0, mut d1) =
                    ([0.0f64; 4], [0.0f64; 4], [0.0f64; 4], [0.0f64; 4]);
                for k in 0..4 {
                    check_biallelic(&aca[i + k])?;
                    check_biallelic(&acb[i + k])?;
                    check_biallelic(&acc[i + k])?;
                    check_biallelic(&acd[i + k])?;
                    a0[k] = aca[i + k].alleles[0] as f64;
                    a1[k] = aca[i + k].alleles[1] as f64;
                    b0[k] = acb[i + k].alleles[0] as f64;
                    b1[k] = acb[i + k].alleles[1] as f64;
                    c0[k] = acc[i + k].alleles[0] as f64;
                    c1[k] = acc[i + k].alleles[1] as f64;
                    d0[k] = acd[i + k].alleles[0] as f64;
                    d1[k] = acd[i + k].alleles[1] as f64;
                }
                // SAFETY: local 4-element `f64` arrays hold 32 bytes.
                unsafe {
                    let av1 = _mm256_loadu_pd(a1.as_ptr());
                    let a = _mm256_div_pd(av1, _mm256_add_pd(_mm256_loadu_pd(a0.as_ptr()), av1));
                    let bv1 = _mm256_loadu_pd(b1.as_ptr());
                    let b = _mm256_div_pd(bv1, _mm256_add_pd(_mm256_loadu_pd(b0.as_ptr()), bv1));
                    let cv1 = _mm256_loadu_pd(c1.as_ptr());
                    let c = _mm256_div_pd(cv1, _mm256_add_pd(_mm256_loadu_pd(c0.as_ptr()), cv1));
                    let dv1 = _mm256_loadu_pd(d1.as_ptr());
                    let d = _mm256_div_pd(dv1, _mm256_add_pd(_mm256_loadu_pd(d0.as_ptr()), dv1));
                    let nv = _mm256_mul_pd(_mm256_sub_pd(a, b), _mm256_sub_pd(c, d));
                    let ab =
                        _mm256_sub_pd(_mm256_add_pd(a, b), _mm256_mul_pd(two, _mm256_mul_pd(a, b)));
                    let cd =
                        _mm256_sub_pd(_mm256_add_pd(c, d), _mm256_mul_pd(two, _mm256_mul_pd(c, d)));
                    let dv = _mm256_mul_pd(ab, cd);
                    let mut nl = [0.0f64; 4];
                    let mut dl = [0.0f64; 4];
                    _mm256_storeu_pd(nl.as_mut_ptr(), nv);
                    _mm256_storeu_pd(dl.as_mut_ptr(), dv);
                    num.extend_from_slice(&nl);
                    den.extend_from_slice(&dl);
                }
                i += 4;
            }
            while i < n {
                check_biallelic(&aca[i])?;
                check_biallelic(&acb[i])?;
                check_biallelic(&acc[i])?;
                check_biallelic(&acd[i])?;
                let (a, _) = alt_freq(&aca[i]);
                let (b, _) = alt_freq(&acb[i]);
                let (c, _) = alt_freq(&acc[i]);
                let (d, _) = alt_freq(&acd[i]);
                num.push((a - b) * (c - d));
                den.push((a + b - 2.0 * a * b) * (c + d - 2.0 * c * d));
                i += 1;
            }
            Ok(())
        }
        // SAFETY: runtime-verified `avx2` support above.
        unsafe { patterson_d_avx2(aca, acb, acc, acd, &mut num, &mut den)? };
    } else {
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
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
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

/// Moving-window Patterson `f3(C; A, B)` using prefix sums, matching `scikit-allel.windowed_patterson_f3`.
pub fn windowed_patterson_f3(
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

/// Moving-window Patterson `D(A, B; C, D)` using prefix sums, matching `scikit-allel.windowed_patterson_d`.
pub fn windowed_patterson_d(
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
pub struct FStatsSummary {
    pub estimate: f64,
    pub standard_error: f64,
    pub z_score: f64,
    pub block_values: Vec<f64>,
    pub jackknife_values: Vec<f64>,
}

fn ratio_summary(
    num: &[f64],
    den: &[f64],
    blen: usize,
    paired_finite: bool,
) -> Result<FStatsSummary> {
    let n_blocks = num.len() / blen;
    if n_blocks < 2 {
        return Err("need at least two full blocks for jackknife".into());
    }
    let sum_pair = |ns: &[f64], ds: &[f64]| -> (f64, f64) {
        if paired_finite {
            let (mut sn, mut sd) = (0.0f64, 0.0f64);
            for (&ni, &di) in ns.iter().zip(ds) {
                if ni.is_finite() && di.is_finite() {
                    sn += ni;
                    sd += di;
                }
            }
            (sn, sd)
        } else {
            (
                ns.iter().filter(|v| !v.is_nan()).sum(),
                ds.iter().filter(|v| !v.is_nan()).sum(),
            )
        }
    };
    let (n_total, d_total) = sum_pair(num, den);
    let overall = n_total / d_total;
    let mut n_bsum = Vec::with_capacity(n_blocks);
    let mut d_bsum = Vec::with_capacity(n_blocks);
    let mut vb = Vec::with_capacity(n_blocks);
    for blk in 0..n_blocks {
        let s = blk * blen;
        let (sn, sd) = sum_pair(&num[s..s + blen], &den[s..s + blen]);
        n_bsum.push(sn);
        d_bsum.push(sd);
        vb.push(sn / sd);
    }
    let jk = sfs::block_jackknife_ratio(&n_bsum, &d_bsum)?;
    Ok(FStatsSummary {
        estimate: overall,
        standard_error: jk.standard_error,
        z_score: overall / jk.standard_error,
        block_values: vb,
        jackknife_values: jk.values,
    })
}

/// Block-jackknifed average Patterson `f3(C; A, B)` matching `scikit-allel.average_patterson_f3`.
///
/// When `normed` is `true`, computes `sum(t) / sum(b)` using ratio block jackknife.
/// Otherwise computes the mean per-site `t`.
pub fn average_patterson_f3(
    acc: &[Counts],
    aca: &[Counts],
    acb: &[Counts],
    blen: usize,
    normed: bool,
) -> Result<FStatsSummary> {
    if blen == 0 {
        return Err("block length must be positive".into());
    }
    let (t, b) = patterson_f3(acc, aca, acb)?;
    if normed {
        return ratio_summary(&t, &b, blen, true);
    }
    let n_blocks = t.len() / blen;
    if n_blocks < 2 {
        return Err("need at least two full blocks for jackknife".into());
    }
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
    Ok(FStatsSummary {
        estimate: overall,
        standard_error: jk.standard_error,
        z_score: overall / jk.standard_error,
        block_values: vb,
        jackknife_values: jk.values,
    })
}

/// Block-jackknifed average Patterson `D(A, B; C, D)` matching `scikit-allel.average_patterson_d`.
pub fn average_patterson_d(
    aca: &[Counts],
    acb: &[Counts],
    acc: &[Counts],
    acd: &[Counts],
    blen: usize,
) -> Result<FStatsSummary> {
    if blen == 0 {
        return Err("block length must be positive".into());
    }
    let (num, den) = patterson_d(aca, acb, acc, acd)?;
    ratio_summary(&num, &den, blen, false)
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
