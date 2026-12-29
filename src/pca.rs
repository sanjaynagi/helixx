//! Principal components analysis (Patterson 2006 / Standard / Centered),
//! implemented in pure safe Rust with exact Gram Jacobi and randomized SVD.
use crate::{Result, dot_f64, symmetric_gram};

/// Scaling strategy matching `scikit-allel.pca`.
#[derive(Clone, Copy, Debug)]
pub enum Scaler {
    /// Center by mean and divide by `sqrt(p * (1 - p))`, where `p = mean / ploidy`.
    Patterson { ploidy: f64 },
    /// Center by mean and divide by population standard deviation.
    Standard,
    /// Center by mean only.
    Center,
}

impl Default for Scaler {
    fn default() -> Self {
        Self::Patterson { ploidy: 2.0 }
    }
}

/// Fitted PCA model and sample coordinates.
#[derive(Debug, Clone)]
pub struct PcaResult {
    /// Row-major `(n_samples, n_components)` sample coordinates.
    pub coords: Vec<f64>,
    /// Row-major `(n_components, n_features)` principal component loadings.
    pub components: Vec<f64>,
    pub singular_values: Vec<f64>,
    pub explained_variance: Vec<f64>,
    pub explained_variance_ratio: Vec<f64>,
    pub n_samples: usize,
    pub n_features: usize,
    pub n_components: usize,
    pub mean: Vec<f64>,
    pub std: Vec<f64>,
}

impl PcaResult {
    /// Project additional `(n_features, n_samples)` genotype dosages into this PC space.
    pub fn transform(&self, gn: &[f64], n_features: usize, n_samples: usize) -> Result<Vec<f64>> {
        let expected = n_features
            .checked_mul(n_samples)
            .ok_or("genotype matrix shape overflow for PCA transform")?;
        if n_features != self.n_features || gn.len() != expected {
            return Err("invalid dosage matrix shape for PCA transform".into());
        }
        if gn.iter().any(|x| !x.is_finite()) {
            return Err("PCA transform input contains non-finite value".into());
        }
        let mut coords = vec![0.0f64; n_samples * self.n_components];
        for f in 0..n_features {
            let m = self.mean[f];
            let inv_s = 1.0 / self.std[f];
            let row = &gn[f * n_samples..(f + 1) * n_samples];
            for s in 0..n_samples {
                let x = (row[s] - m) * inv_s;
                for c in 0..self.n_components {
                    coords[s * self.n_components + c] += x * self.components[c * n_features + f];
                }
            }
        }
        Ok(coords)
    }
}

/// Center and scale `(n_variants, n_samples)` into sample-major `X` of shape `(n_samples, n_variants)`.
fn scale_matrix(
    gn: &[f64],
    n_variants: usize,
    n_samples: usize,
    scaler: Scaler,
) -> Result<(Vec<f64>, Vec<f64>, Vec<f64>)> {
    let expected = n_variants
        .checked_mul(n_samples)
        .ok_or("genotype matrix shape overflow")?;
    if gn.len() != expected || n_variants == 0 || n_samples == 0 {
        return Err("invalid genotype matrix shape".into());
    }
    let mut x = vec![0.0f64; n_samples * n_variants];
    let mut mean = Vec::with_capacity(n_variants);
    let mut std_out = Vec::with_capacity(n_variants);
    let inv_n = 1.0 / (n_samples as f64);

    let compute_stat = |v: usize| -> Result<(f64, f64)> {
        let row = &gn[v * n_samples..(v + 1) * n_samples];
        let mut sum = 0.0f64;
        for &val in row {
            if !val.is_finite() {
                return Err("PCA input contains non-finite value".into());
            }
            sum += val;
        }
        let m = sum * inv_n;
        let s = match scaler {
            Scaler::Patterson { ploidy } => {
                if !ploidy.is_finite() || ploidy <= 0.0 {
                    return Err("ploidy must be finite and positive".into());
                }
                let p = m / ploidy;
                let var = p * (1.0 - p);
                if var <= 0.0 {
                    return Err("monomorphic variant cannot be scaled with Patterson scaler".into());
                }
                var.sqrt()
            }
            Scaler::Standard => {
                let var = row.iter().map(|&val| (val - m) * (val - m)).sum::<f64>() * inv_n;
                if var <= 0.0 {
                    return Err(
                        "zero-variance variant cannot be scaled with Standard scaler".into(),
                    );
                }
                var.sqrt()
            }
            Scaler::Center => 1.0,
        };
        Ok((m, s))
    };
    #[cfg(feature = "parallel")]
    let stats_res: Vec<Result<(f64, f64)>> = if n_variants >= 256 {
        use rayon::prelude::*;
        (0..n_variants).into_par_iter().map(compute_stat).collect()
    } else {
        (0..n_variants).map(compute_stat).collect()
    };
    #[cfg(not(feature = "parallel"))]
    let stats_res: Vec<Result<(f64, f64)>> = (0..n_variants).map(compute_stat).collect();
    for res in stats_res {
        let (m, s) = res?;
        mean.push(m);
        std_out.push(s);
    }
    let inv_std: Vec<f64> = std_out.iter().map(|&s| 1.0 / s).collect();

    // Parallel sample-strip blocked transpose into sample-major `(n_samples, n_variants)`.
    const S_STRIP: usize = 16;
    let fill_strip = |s0: usize, slice: &mut [f64]| {
        let slen = slice.len() / n_variants;
        let mut v0 = 0usize;
        while v0 < n_variants {
            let v1 = (v0 + 64).min(n_variants);
            for v in v0..v1 {
                let m = mean[v];
                let inv_s = inv_std[v];
                let row = &gn[v * n_samples + s0..v * n_samples + s0 + slen];
                for (k, &val) in row.iter().enumerate() {
                    slice[k * n_variants + v] = (val - m) * inv_s;
                }
            }
            v0 = v1;
        }
    };
    #[cfg(feature = "parallel")]
    if n_samples >= 32 {
        use rayon::prelude::*;
        x.par_chunks_mut(S_STRIP * n_variants)
            .enumerate()
            .for_each(|(si, slice)| fill_strip(si * S_STRIP, slice));
    } else {
        for (si, slice) in x.chunks_mut(S_STRIP * n_variants).enumerate() {
            fill_strip(si * S_STRIP, slice);
        }
    }
    #[cfg(not(feature = "parallel"))]
    for (si, slice) in x.chunks_mut(S_STRIP * n_variants).enumerate() {
        fill_strip(si * S_STRIP, slice);
    }
    Ok((x, mean, std_out))
}

#[inline(always)]
fn pythag_slow(a: f64, b: f64) -> f64 {
    let aa = a.abs();
    let bb = b.abs();
    if aa > bb {
        if aa == 0.0 {
            0.0
        } else {
            let r = bb / aa;
            aa * (1.0 + r * r).sqrt()
        }
    } else if bb == 0.0 {
        0.0
    } else {
        let r = aa / bb;
        bb * (1.0 + r * r).sqrt()
    }
}

#[inline(always)]
fn pythag(a: f64, b: f64) -> f64 {
    let s = a * a + b * b;
    if s > 1e-200 && s < 1e200 {
        s.sqrt()
    } else {
        pythag_slow(a, b)
    }
}

#[inline(always)]
fn givens(f: f64, g: f64) -> (f64, f64, f64) {
    let r = pythag(f, g);
    if r == 0.0 {
        (1.0, 0.0, 0.0)
    } else {
        let inv_r = 1.0 / r;
        (g * inv_r, f * inv_r, r)
    }
}

#[inline]
fn dlarfg(x: &[f64], v_out: &mut [f64], l: usize) -> (f64, f64) {
    let alpha = x[l - 1];
    if l == 1 {
        v_out[0] = 1.0;
        return (0.0, alpha);
    }
    let head = l - 1;
    let mut max_head = 0.0f64;
    for &xv in &x[..head] {
        let a = xv.abs();
        if a > max_head {
            max_head = a;
        }
    }
    if max_head == 0.0 {
        v_out[..head].fill(0.0);
        v_out[head] = 1.0;
        return (0.0, alpha);
    }
    let inv_s = 1.0 / max_head;
    let mut sum_sq = 0.0f64;
    for &xv in &x[..head] {
        let t = xv * inv_s;
        sum_sq += t * t;
    }
    let norm = pythag(alpha, max_head * sum_sq.sqrt());
    let beta = if alpha >= 0.0 { -norm } else { norm };
    let inv_v = 1.0 / (alpha - beta);
    for k in 0..head {
        v_out[k] = x[k] * inv_v;
    }
    v_out[head] = 1.0;
    ((beta - alpha) / beta, beta)
}

/// Symmetric lower-triangular matrix-vector product `w[..l] = A[..l, ..l] * v[..l]`.
///
/// Uses an 8-row unrolled NEON `vfmaq_f64` kernel on `aarch64`
/// (discovered with `ideavolve`, task `pca_symmv_lower_4`, 1.86x holdout).
#[inline]
fn symmv_lower_4(a: &[f64], m: usize, v: &[f64], w: &mut [f64], l: usize) {
    assert!(
        l <= m && a.len() >= l * m && v.len() >= l && w.len() >= l,
        "symmv_lower_4 slice bounds"
    );
    w[..l].fill(0.0);

    #[cfg(target_arch = "aarch64")]
    {
        use core::arch::aarch64::{
            vaddq_f64, vdupq_n_f64, vfmaq_f64, vgetq_lane_f64, vld1q_f64, vmulq_f64, vst1q_f64,
        };
        let ap = a.as_ptr();
        let vp = v.as_ptr();
        let wp = w.as_mut_ptr();
        let mut r = 0usize;
        while r + 7 < l {
            // SAFETY: `assert!` above guarantees all accesses in rows `r..r+8`, cols `0..=r+7`
            // are strictly inside `a`, `v`, and `w`.
            unsafe {
                let p0 = ap.add(r * m);
                let p1 = ap.add((r + 1) * m);
                let p2 = ap.add((r + 2) * m);
                let p3 = ap.add((r + 3) * m);
                let p4 = ap.add((r + 4) * m);
                let p5 = ap.add((r + 5) * m);
                let p6 = ap.add((r + 6) * m);
                let p7 = ap.add((r + 7) * m);
                let (v0, v1, v2, v3, v4, v5, v6, v7) = (
                    *vp.add(r),
                    *vp.add(r + 1),
                    *vp.add(r + 2),
                    *vp.add(r + 3),
                    *vp.add(r + 4),
                    *vp.add(r + 5),
                    *vp.add(r + 6),
                    *vp.add(r + 7),
                );
                let (d0, d1, d2, d3, d4, d5, d6, d7) = (
                    vdupq_n_f64(v0),
                    vdupq_n_f64(v1),
                    vdupq_n_f64(v2),
                    vdupq_n_f64(v3),
                    vdupq_n_f64(v4),
                    vdupq_n_f64(v5),
                    vdupq_n_f64(v6),
                    vdupq_n_f64(v7),
                );
                let (mut s0, mut s1, mut s2, mut s3, mut s4, mut s5, mut s6, mut s7) = (
                    vdupq_n_f64(0.0),
                    vdupq_n_f64(0.0),
                    vdupq_n_f64(0.0),
                    vdupq_n_f64(0.0),
                    vdupq_n_f64(0.0),
                    vdupq_n_f64(0.0),
                    vdupq_n_f64(0.0),
                    vdupq_n_f64(0.0),
                );
                let mut c = 0usize;
                while c + 1 < r {
                    let x0 = vld1q_f64(p0.add(c));
                    let x1 = vld1q_f64(p1.add(c));
                    let x2 = vld1q_f64(p2.add(c));
                    let x3 = vld1q_f64(p3.add(c));
                    let x4 = vld1q_f64(p4.add(c));
                    let x5 = vld1q_f64(p5.add(c));
                    let x6 = vld1q_f64(p6.add(c));
                    let x7 = vld1q_f64(p7.add(c));
                    let vc = vld1q_f64(vp.add(c));
                    s0 = vfmaq_f64(s0, x0, vc);
                    s1 = vfmaq_f64(s1, x1, vc);
                    s2 = vfmaq_f64(s2, x2, vc);
                    s3 = vfmaq_f64(s3, x3, vc);
                    s4 = vfmaq_f64(s4, x4, vc);
                    s5 = vfmaq_f64(s5, x5, vc);
                    s6 = vfmaq_f64(s6, x6, vc);
                    s7 = vfmaq_f64(s7, x7, vc);
                    let mut upd0 = vmulq_f64(x0, d0);
                    upd0 = vfmaq_f64(upd0, x1, d1);
                    upd0 = vfmaq_f64(upd0, x2, d2);
                    upd0 = vfmaq_f64(upd0, x3, d3);
                    let mut upd1 = vmulq_f64(x4, d4);
                    upd1 = vfmaq_f64(upd1, x5, d5);
                    upd1 = vfmaq_f64(upd1, x6, d6);
                    upd1 = vfmaq_f64(upd1, x7, d7);
                    vst1q_f64(
                        wp.add(c),
                        vaddq_f64(vld1q_f64(wp.add(c)), vaddq_f64(upd0, upd1)),
                    );
                    c += 2;
                }
                let mut q0 = vgetq_lane_f64::<0>(s0) + vgetq_lane_f64::<1>(s0);
                let mut q1 = vgetq_lane_f64::<0>(s1) + vgetq_lane_f64::<1>(s1);
                let mut q2 = vgetq_lane_f64::<0>(s2) + vgetq_lane_f64::<1>(s2);
                let mut q3 = vgetq_lane_f64::<0>(s3) + vgetq_lane_f64::<1>(s3);
                let mut q4 = vgetq_lane_f64::<0>(s4) + vgetq_lane_f64::<1>(s4);
                let mut q5 = vgetq_lane_f64::<0>(s5) + vgetq_lane_f64::<1>(s5);
                let mut q6 = vgetq_lane_f64::<0>(s6) + vgetq_lane_f64::<1>(s6);
                let mut q7 = vgetq_lane_f64::<0>(s7) + vgetq_lane_f64::<1>(s7);
                if c < r {
                    let vc = *vp.add(c);
                    let (x0, x1, x2, x3, x4, x5, x6, x7) = (
                        *p0.add(c),
                        *p1.add(c),
                        *p2.add(c),
                        *p3.add(c),
                        *p4.add(c),
                        *p5.add(c),
                        *p6.add(c),
                        *p7.add(c),
                    );
                    q0 += x0 * vc;
                    q1 += x1 * vc;
                    q2 += x2 * vc;
                    q3 += x3 * vc;
                    q4 += x4 * vc;
                    q5 += x5 * vc;
                    q6 += x6 * vc;
                    q7 += x7 * vc;
                    *wp.add(c) += (((((x0 * v0 + x1 * v1) + x2 * v2) + x3 * v3) + x4 * v4)
                        + x5 * v5)
                        + x6 * v6
                        + x7 * v7;
                }
                let a00 = *p0.add(r);
                let (a10, a11) = (*p1.add(r), *p1.add(r + 1));
                let (a20, a21, a22) = (*p2.add(r), *p2.add(r + 1), *p2.add(r + 2));
                let (a30, a31, a32, a33) =
                    (*p3.add(r), *p3.add(r + 1), *p3.add(r + 2), *p3.add(r + 3));
                let (a40, a41, a42, a43, a44) = (
                    *p4.add(r),
                    *p4.add(r + 1),
                    *p4.add(r + 2),
                    *p4.add(r + 3),
                    *p4.add(r + 4),
                );
                let (a50, a51, a52, a53, a54, a55) = (
                    *p5.add(r),
                    *p5.add(r + 1),
                    *p5.add(r + 2),
                    *p5.add(r + 3),
                    *p5.add(r + 4),
                    *p5.add(r + 5),
                );
                let (a60, a61, a62, a63, a64, a65, a66) = (
                    *p6.add(r),
                    *p6.add(r + 1),
                    *p6.add(r + 2),
                    *p6.add(r + 3),
                    *p6.add(r + 4),
                    *p6.add(r + 5),
                    *p6.add(r + 6),
                );
                let (a70, a71, a72, a73, a74, a75, a76, a77) = (
                    *p7.add(r),
                    *p7.add(r + 1),
                    *p7.add(r + 2),
                    *p7.add(r + 3),
                    *p7.add(r + 4),
                    *p7.add(r + 5),
                    *p7.add(r + 6),
                    *p7.add(r + 7),
                );
                *wp.add(r) += q0
                    + a00 * v0
                    + a10 * v1
                    + a20 * v2
                    + a30 * v3
                    + a40 * v4
                    + a50 * v5
                    + a60 * v6
                    + a70 * v7;
                *wp.add(r + 1) += q1
                    + a10 * v0
                    + a11 * v1
                    + a21 * v2
                    + a31 * v3
                    + a41 * v4
                    + a51 * v5
                    + a61 * v6
                    + a71 * v7;
                *wp.add(r + 2) += q2
                    + a20 * v0
                    + a21 * v1
                    + a22 * v2
                    + a32 * v3
                    + a42 * v4
                    + a52 * v5
                    + a62 * v6
                    + a72 * v7;
                *wp.add(r + 3) += q3
                    + a30 * v0
                    + a31 * v1
                    + a32 * v2
                    + a33 * v3
                    + a43 * v4
                    + a53 * v5
                    + a63 * v6
                    + a73 * v7;
                *wp.add(r + 4) += q4
                    + a40 * v0
                    + a41 * v1
                    + a42 * v2
                    + a43 * v3
                    + a44 * v4
                    + a54 * v5
                    + a64 * v6
                    + a74 * v7;
                *wp.add(r + 5) += q5
                    + a50 * v0
                    + a51 * v1
                    + a52 * v2
                    + a53 * v3
                    + a54 * v4
                    + a55 * v5
                    + a65 * v6
                    + a75 * v7;
                *wp.add(r + 6) += q6
                    + a60 * v0
                    + a61 * v1
                    + a62 * v2
                    + a63 * v3
                    + a64 * v4
                    + a65 * v5
                    + a66 * v6
                    + a76 * v7;
                *wp.add(r + 7) += q7
                    + a70 * v0
                    + a71 * v1
                    + a72 * v2
                    + a73 * v3
                    + a74 * v4
                    + a75 * v5
                    + a76 * v6
                    + a77 * v7;
            }
            r += 8;
        }
        while r < l {
            let row = &a[r * m..r * m + r + 1];
            let vr = v[r];
            let mut sr = 0.0f64;
            for c in 0..r {
                let ac = row[c];
                sr += ac * v[c];
                w[c] += ac * vr;
            }
            w[r] += sr + row[r] * vr;
            r += 1;
        }
    }

    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            #[target_feature(enable = "avx2")]
            unsafe fn symmv_avx2(a: &[f64], m: usize, v: &[f64], w: &mut [f64], l: usize) {
                use core::arch::x86_64::*;
                let ap = a.as_ptr();
                let vp = v.as_ptr();
                let wp = w.as_mut_ptr();
                let mut r = 0usize;
                // SAFETY: caller asserted `l <= m && a.len() >= l * m && v.len() >= l && w.len() >= l`.
                unsafe {
                    while r + 3 < l {
                        let p0 = ap.add(r * m);
                        let p1 = ap.add((r + 1) * m);
                        let p2 = ap.add((r + 2) * m);
                        let p3 = ap.add((r + 3) * m);
                        let (v0, v1, v2, v3) =
                            (*vp.add(r), *vp.add(r + 1), *vp.add(r + 2), *vp.add(r + 3));
                        let vv0 = _mm256_set1_pd(v0);
                        let vv1 = _mm256_set1_pd(v1);
                        let vv2 = _mm256_set1_pd(v2);
                        let vv3 = _mm256_set1_pd(v3);
                        let mut s0 = _mm256_setzero_pd();
                        let mut s1 = _mm256_setzero_pd();
                        let mut s2 = _mm256_setzero_pd();
                        let mut s3 = _mm256_setzero_pd();
                        let mut c = 0usize;
                        while c + 4 <= r {
                            let vc = _mm256_loadu_pd(vp.add(c));
                            let a0 = _mm256_loadu_pd(p0.add(c));
                            let a1 = _mm256_loadu_pd(p1.add(c));
                            let a2 = _mm256_loadu_pd(p2.add(c));
                            let a3 = _mm256_loadu_pd(p3.add(c));
                            s0 = _mm256_add_pd(s0, _mm256_mul_pd(a0, vc));
                            s1 = _mm256_add_pd(s1, _mm256_mul_pd(a1, vc));
                            s2 = _mm256_add_pd(s2, _mm256_mul_pd(a2, vc));
                            s3 = _mm256_add_pd(s3, _mm256_mul_pd(a3, vc));
                            let wc = _mm256_loadu_pd(wp.add(c));
                            let upd = _mm256_add_pd(
                                _mm256_add_pd(_mm256_mul_pd(a0, vv0), _mm256_mul_pd(a1, vv1)),
                                _mm256_add_pd(_mm256_mul_pd(a2, vv2), _mm256_mul_pd(a3, vv3)),
                            );
                            _mm256_storeu_pd(wp.add(c), _mm256_add_pd(wc, upd));
                            c += 4;
                        }
                        let mut b0 = [0.0f64; 4];
                        let mut b1 = [0.0f64; 4];
                        let mut b2 = [0.0f64; 4];
                        let mut b3 = [0.0f64; 4];
                        _mm256_storeu_pd(b0.as_mut_ptr(), s0);
                        _mm256_storeu_pd(b1.as_mut_ptr(), s1);
                        _mm256_storeu_pd(b2.as_mut_ptr(), s2);
                        _mm256_storeu_pd(b3.as_mut_ptr(), s3);
                        let mut ss0 = b0.into_iter().sum::<f64>();
                        let mut ss1 = b1.into_iter().sum::<f64>();
                        let mut ss2 = b2.into_iter().sum::<f64>();
                        let mut ss3 = b3.into_iter().sum::<f64>();
                        while c < r {
                            let vc = *vp.add(c);
                            let a0 = *p0.add(c);
                            let a1 = *p1.add(c);
                            let a2 = *p2.add(c);
                            let a3 = *p3.add(c);
                            ss0 += a0 * vc;
                            ss1 += a1 * vc;
                            ss2 += a2 * vc;
                            ss3 += a3 * vc;
                            *wp.add(c) += (a0 * v0 + a1 * v1) + (a2 * v2 + a3 * v3);
                            c += 1;
                        }
                        let a00 = *p0.add(r);
                        let (a10, a11) = (*p1.add(r), *p1.add(r + 1));
                        let (a20, a21, a22) = (*p2.add(r), *p2.add(r + 1), *p2.add(r + 2));
                        let (a30, a31, a32, a33) =
                            (*p3.add(r), *p3.add(r + 1), *p3.add(r + 2), *p3.add(r + 3));
                        *wp.add(r) += ss0 + a00 * v0 + a10 * v1 + a20 * v2 + a30 * v3;
                        *wp.add(r + 1) += ss1 + a10 * v0 + a11 * v1 + a21 * v2 + a31 * v3;
                        *wp.add(r + 2) += ss2 + a20 * v0 + a21 * v1 + a22 * v2 + a32 * v3;
                        *wp.add(r + 3) += ss3 + a30 * v0 + a31 * v1 + a32 * v2 + a33 * v3;
                        r += 4;
                    }
                    while r < l {
                        let pr = ap.add(r * m);
                        let vr = *vp.add(r);
                        let mut sr = 0.0f64;
                        for c in 0..r {
                            let ac = *pr.add(c);
                            sr += ac * *vp.add(c);
                            *wp.add(c) += ac * vr;
                        }
                        *wp.add(r) += sr + *pr.add(r) * vr;
                        r += 1;
                    }
                }
            }
            // SAFETY: runtime-verified `avx2` support above.
            unsafe { symmv_avx2(a, m, v, w, l) };
            return;
        }
        let mut r = 0usize;
        while r + 3 < l {
            let row0 = &a[r * m..r * m + r + 1];
            let row1 = &a[(r + 1) * m..(r + 1) * m + r + 2];
            let row2 = &a[(r + 2) * m..(r + 2) * m + r + 3];
            let row3 = &a[(r + 3) * m..(r + 3) * m + r + 4];
            let (v0, v1, v2, v3) = (v[r], v[r + 1], v[r + 2], v[r + 3]);
            let (mut s0, mut s1, mut s2, mut s3) = (0.0, 0.0, 0.0, 0.0);
            for c in 0..r {
                let (a0, a1, a2, a3) = (row0[c], row1[c], row2[c], row3[c]);
                let vc = v[c];
                s0 += a0 * vc;
                s1 += a1 * vc;
                s2 += a2 * vc;
                s3 += a3 * vc;
                w[c] += (a0 * v0 + a1 * v1) + (a2 * v2 + a3 * v3);
            }
            let a00 = row0[r];
            let (a10, a11) = (row1[r], row1[r + 1]);
            let (a20, a21, a22) = (row2[r], row2[r + 1], row2[r + 2]);
            let (a30, a31, a32, a33) = (row3[r], row3[r + 1], row3[r + 2], row3[r + 3]);
            w[r] += s0 + a00 * v0 + a10 * v1 + a20 * v2 + a30 * v3;
            w[r + 1] += s1 + a10 * v0 + a11 * v1 + a21 * v2 + a31 * v3;
            w[r + 2] += s2 + a20 * v0 + a21 * v1 + a22 * v2 + a32 * v3;
            w[r + 3] += s3 + a30 * v0 + a31 * v1 + a32 * v2 + a33 * v3;
            r += 4;
        }
        while r < l {
            let row = &a[r * m..r * m + r + 1];
            let vr = v[r];
            let mut sr = 0.0f64;
            for c in 0..r {
                let ac = row[c];
                sr += ac * v[c];
                w[c] += ac * vr;
            }
            w[r] += sr + row[r] * vr;
            r += 1;
        }
    }

    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        let mut r = 0usize;
        while r + 3 < l {
            let row0 = &a[r * m..r * m + r + 1];
            let row1 = &a[(r + 1) * m..(r + 1) * m + r + 2];
            let row2 = &a[(r + 2) * m..(r + 2) * m + r + 3];
            let row3 = &a[(r + 3) * m..(r + 3) * m + r + 4];
            let (v0, v1, v2, v3) = (v[r], v[r + 1], v[r + 2], v[r + 3]);
            let (mut s0, mut s1, mut s2, mut s3) = (0.0, 0.0, 0.0, 0.0);
            for c in 0..r {
                let (a0, a1, a2, a3) = (row0[c], row1[c], row2[c], row3[c]);
                let vc = v[c];
                s0 += a0 * vc;
                s1 += a1 * vc;
                s2 += a2 * vc;
                s3 += a3 * vc;
                w[c] += (a0 * v0 + a1 * v1) + (a2 * v2 + a3 * v3);
            }
            let a00 = row0[r];
            let (a10, a11) = (row1[r], row1[r + 1]);
            let (a20, a21, a22) = (row2[r], row2[r + 1], row2[r + 2]);
            let (a30, a31, a32, a33) = (row3[r], row3[r + 1], row3[r + 2], row3[r + 3]);
            w[r] += s0 + a00 * v0 + a10 * v1 + a20 * v2 + a30 * v3;
            w[r + 1] += s1 + a10 * v0 + a11 * v1 + a21 * v2 + a31 * v3;
            w[r + 2] += s2 + a20 * v0 + a21 * v1 + a22 * v2 + a32 * v3;
            w[r + 3] += s3 + a30 * v0 + a31 * v1 + a32 * v2 + a33 * v3;
            r += 4;
        }
        while r < l {
            let row = &a[r * m..r * m + r + 1];
            let vr = v[r];
            let mut sr = 0.0f64;
            for c in 0..r {
                let ac = row[c];
                sr += ac * v[c];
                w[c] += ac * vr;
            }
            w[r] += sr + row[r] * vr;
            r += 1;
        }
    }
}

fn sym_r2k_4x8(a: &mut [f64], m: usize, v: &[f64], w: &[f64], ld: usize, n: usize, nb: usize) {
    let mut r0 = 0usize;
    while r0 + 4 <= n {
        let mut c0 = 0usize;
        while c0 + 8 <= r0 {
            let mut acc = [[0.0f64; 8]; 4];
            for p in 0..nb {
                let vp = &v[p * ld..];
                let wp = &w[p * ld..];
                let vr = [vp[r0], vp[r0 + 1], vp[r0 + 2], vp[r0 + 3]];
                let wr = [wp[r0], wp[r0 + 1], wp[r0 + 2], wp[r0 + 3]];
                let vc = &vp[c0..c0 + 8];
                let wc = &wp[c0..c0 + 8];
                for rr in 0..4 {
                    let (vrr, wrr) = (vr[rr], wr[rr]);
                    let arow = &mut acc[rr];
                    for cc in 0..8 {
                        arow[cc] += vrr * wc[cc] + wrr * vc[cc];
                    }
                }
            }
            for (rr, arow) in acc.iter().enumerate() {
                let dst = &mut a[(r0 + rr) * m + c0..(r0 + rr) * m + c0 + 8];
                for cc in 0..8 {
                    dst[cc] -= arow[cc];
                }
            }
            c0 += 8;
        }
        while c0 + 4 <= r0 {
            let mut acc = [[0.0f64; 4]; 4];
            for p in 0..nb {
                let vp = &v[p * ld..];
                let wp = &w[p * ld..];
                let vr = [vp[r0], vp[r0 + 1], vp[r0 + 2], vp[r0 + 3]];
                let wr = [wp[r0], wp[r0 + 1], wp[r0 + 2], wp[r0 + 3]];
                let vc = &vp[c0..c0 + 4];
                let wc = &wp[c0..c0 + 4];
                for rr in 0..4 {
                    let (vrr, wrr) = (vr[rr], wr[rr]);
                    let arow = &mut acc[rr];
                    for cc in 0..4 {
                        arow[cc] += vrr * wc[cc] + wrr * vc[cc];
                    }
                }
            }
            for (rr, arow) in acc.iter().enumerate() {
                let dst = &mut a[(r0 + rr) * m + c0..(r0 + rr) * m + c0 + 4];
                for cc in 0..4 {
                    dst[cc] -= arow[cc];
                }
            }
            c0 += 4;
        }
        let mut dacc = [[0.0f64; 4]; 4];
        for p in 0..nb {
            let vp = &v[p * ld..];
            let wp = &w[p * ld..];
            let vr = [vp[r0], vp[r0 + 1], vp[r0 + 2], vp[r0 + 3]];
            let wr = [wp[r0], wp[r0 + 1], wp[r0 + 2], wp[r0 + 3]];
            for rr in 0..4 {
                let (vrr, wrr) = (vr[rr], wr[rr]);
                for cc in 0..=rr {
                    dacc[rr][cc] += vrr * wr[cc] + wrr * vr[cc];
                }
            }
        }
        for (rr, drow) in dacc.iter().enumerate() {
            let base = (r0 + rr) * m + r0;
            for (cc, &val) in drow.iter().enumerate().take(rr + 1) {
                a[base + cc] -= val;
            }
        }
        r0 += 4;
    }
    for r in r0..n {
        let mut c0 = 0usize;
        while c0 + 4 <= r + 1 {
            let mut s = [0.0f64; 4];
            for p in 0..nb {
                let vp = &v[p * ld..];
                let wp = &w[p * ld..];
                let (vr, wr) = (vp[r], wp[r]);
                for cc in 0..4 {
                    s[cc] += vr * wp[c0 + cc] + wr * vp[c0 + cc];
                }
            }
            let dst = &mut a[r * m + c0..r * m + c0 + 4];
            for cc in 0..4 {
                dst[cc] -= s[cc];
            }
            c0 += 4;
        }
        for c in c0..=r {
            let mut s = 0.0f64;
            for p in 0..nb {
                let vp = p * ld;
                s += v[vp + r] * w[vp + c] + w[vp + r] * v[vp + c];
            }
            a[r * m + c] -= s;
        }
    }
}

/// Blocked Householder tridiagonalization (`dsytrd` / `dlatrd`, lower triangle).
fn dsytrd_blocked(a: &mut [f64], m: usize, nb_cfg: usize) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let mut d = vec![0.0f64; m];
    let mut e = vec![0.0f64; m];
    let mut taus = vec![0.0f64; m];
    if m == 0 {
        return (d, e, taus);
    }
    if m == 1 {
        d[0] = a[0];
        return (d, e, taus);
    }

    let nb_max = nb_cfg.clamp(1, m);
    let mut v_buf = vec![0.0f64; nb_max * m];
    let mut w_buf = vec![0.0f64; nb_max * m];
    let mut dv = vec![0.0f64; nb_max];
    let mut dw = vec![0.0f64; nb_max];
    let mut end = m;

    while end > nb_max + 2 {
        let nb = nb_max.min(end - 2);
        for step in 0..nb {
            let i = end - 1 - step;
            let l = i;
            let row = &mut a[i * m..i * m + i + 1];
            let mut p = 0usize;
            while p + 3 < step {
                let (v0, w0) = (&v_buf[p * m..], &w_buf[p * m..]);
                let (v1, w1) = (&v_buf[(p + 1) * m..], &w_buf[(p + 1) * m..]);
                let (v2, w2) = (&v_buf[(p + 2) * m..], &w_buf[(p + 2) * m..]);
                let (v3, w3) = (&v_buf[(p + 3) * m..], &w_buf[(p + 3) * m..]);
                let (vi0, wi0, vi1, wi1) = (v0[i], w0[i], v1[i], w1[i]);
                let (vi2, wi2, vi3, wi3) = (v2[i], w2[i], v3[i], w3[i]);
                for c in 0..=i {
                    row[c] -= (vi0 * w0[c] + wi0 * v0[c])
                        + (vi1 * w1[c] + wi1 * v1[c])
                        + (vi2 * w2[c] + wi2 * v2[c])
                        + (vi3 * w3[c] + wi3 * v3[c]);
                }
                p += 4;
            }
            while p < step {
                let (vp, wp) = (&v_buf[p * m..], &w_buf[p * m..]);
                let (vi, wi) = (vp[i], wp[i]);
                for c in 0..=i {
                    row[c] -= vi * wp[c] + wi * vp[c];
                }
                p += 1;
            }
            d[i] = row[i];

            let (tau, beta) = dlarfg(&row[..l], &mut v_buf[step * m..step * m + l], l);
            taus[i] = tau;
            e[i - 1] = beta;
            if l > 1 {
                a[i * m..i * m + l - 1].copy_from_slice(&v_buf[step * m..step * m + l - 1]);
            }

            let w_off = step * m;
            if tau == 0.0 {
                w_buf[w_off..w_off + l].fill(0.0);
            } else {
                symmv_lower_4(
                    a,
                    m,
                    &v_buf[w_off..w_off + l],
                    &mut w_buf[w_off..w_off + l],
                    l,
                );
                for p in 0..step {
                    let po = p * m;
                    let (mut sv, mut sw) = (0.0f64, 0.0f64);
                    for c in 0..l {
                        let vc = v_buf[w_off + c];
                        sv += v_buf[po + c] * vc;
                        sw += w_buf[po + c] * vc;
                    }
                    dv[p] = sv;
                    dw[p] = sw;
                }
                let mut p = 0usize;
                while p + 3 < step {
                    let (d_v0, d_w0) = (dv[p], dw[p]);
                    let (d_v1, d_w1) = (dv[p + 1], dw[p + 1]);
                    let (d_v2, d_w2) = (dv[p + 2], dw[p + 2]);
                    let (d_v3, d_w3) = (dv[p + 3], dw[p + 3]);
                    let (po0, po1, po2, po3) = (p * m, (p + 1) * m, (p + 2) * m, (p + 3) * m);
                    for c in 0..l {
                        w_buf[w_off + c] -= (d_w0 * v_buf[po0 + c] + d_v0 * w_buf[po0 + c])
                            + (d_w1 * v_buf[po1 + c] + d_v1 * w_buf[po1 + c])
                            + (d_w2 * v_buf[po2 + c] + d_v2 * w_buf[po2 + c])
                            + (d_w3 * v_buf[po3 + c] + d_v3 * w_buf[po3 + c]);
                    }
                    p += 4;
                }
                while p < step {
                    let (d_v, d_w, po) = (dv[p], dw[p], p * m);
                    for c in 0..l {
                        w_buf[w_off + c] -= d_w * v_buf[po + c] + d_v * w_buf[po + c];
                    }
                    p += 1;
                }
                let mut vw = 0.0f64;
                for c in 0..l {
                    let wc = w_buf[w_off + c] * tau;
                    w_buf[w_off + c] = wc;
                    vw += wc * v_buf[w_off + c];
                }
                let alpha = -0.5 * tau * vw;
                for c in 0..l {
                    w_buf[w_off + c] += alpha * v_buf[w_off + c];
                }
            }
        }
        let n_rem = end - nb;
        sym_r2k_4x8(a, m, &v_buf, &w_buf, m, n_rem, nb);
        end = n_rem;
    }

    let v_tail = &mut v_buf[..m];
    let w_tail = &mut w_buf[..m];
    for i in (1..end).rev() {
        let l = i;
        d[i] = a[i * m + i];
        let (tau, beta) = dlarfg(&a[i * m..i * m + l], v_tail, l);
        taus[i] = tau;
        e[i - 1] = beta;
        if l > 1 {
            a[i * m..i * m + l - 1].copy_from_slice(&v_tail[..l - 1]);
        }
        if tau != 0.0 {
            symmv_lower_4(a, m, v_tail, w_tail, l);
            let mut vw = 0.0f64;
            for c in 0..l {
                let wc = w_tail[c] * tau;
                w_tail[c] = wc;
                vw += wc * v_tail[c];
            }
            let alpha = -0.5 * tau * vw;
            for c in 0..l {
                w_tail[c] += alpha * v_tail[c];
            }
            for r in 0..l {
                let (vr, wr) = (v_tail[r], w_tail[r]);
                let row = &mut a[r * m..r * m + r + 1];
                for c in 0..=r {
                    row[c] -= vr * w_tail[c] + wr * v_tail[c];
                }
            }
        }
    }
    d[0] = a[0];
    e[m - 1] = 0.0;
    (d, e, taus)
}

/// Compact WY backward Householder accumulation (`mat <- mat * H_2 * ... * H_{m-1}`).
fn apply_qt_wy_4x8(
    mat: &mut [f64],
    nrows: usize,
    m: usize,
    a: &[f64],
    taus: &[f64],
    nb_q: usize,
    is_identity_init: bool,
) {
    if m <= 2 || nrows == 0 {
        return;
    }
    let nb_max = nb_q.clamp(1, m - 2);
    let mut y = vec![0.0f64; nb_max * m];
    let mut t = vec![0.0f64; nb_max * nb_max];
    let mut p_buf = vec![0.0f64; nrows * nb_max];
    let mut z_tmp = vec![0.0f64; nb_max];

    let mut i0 = 2usize;
    while i0 < m {
        let b = nb_max.min(m - i0);
        let i1 = i0 + b;
        let n = i1 - 1;

        for k in 0..b {
            let idx = i0 + k;
            let len_k = idx;
            let y_row = &mut y[k * n..k * n + n];
            y_row[..len_k - 1].copy_from_slice(&a[idx * m..idx * m + len_k - 1]);
            y_row[len_k - 1] = 1.0;
            y_row[len_k..n].fill(0.0);
            let tau = taus[idx];
            if tau == 0.0 {
                for p in 0..=k {
                    t[p * b + k] = 0.0;
                }
            } else {
                for p in 0..k {
                    let yp = &y[p * n..p * n + len_k];
                    let yk = &y[k * n..k * n + len_k];
                    z_tmp[p] = -tau * dot_f64(yp, yk);
                }
                for p in 0..k {
                    let mut s = 0.0f64;
                    for (q, &zq) in z_tmp.iter().enumerate().take(k).skip(p) {
                        s += t[p * b + q] * zq;
                    }
                    t[p * b + k] = s;
                }
                t[k * b + k] = tau;
            }
        }

        let r_end = if is_identity_init { n } else { nrows };
        let r_split = if is_identity_init {
            (i0 - 1).min(r_end)
        } else {
            r_end
        };

        let mut r = 0usize;
        while r + 3 < r_split {
            let m0 = &mat[r * m..r * m + n];
            let m1 = &mat[(r + 1) * m..(r + 1) * m + n];
            let m2 = &mat[(r + 2) * m..(r + 2) * m + n];
            let m3 = &mat[(r + 3) * m..(r + 3) * m + n];
            let mut p = 0usize;
            while p + 3 < b {
                let y0 = &y[p * n..p * n + n];
                let y1 = &y[(p + 1) * n..(p + 1) * n + n];
                let y2 = &y[(p + 2) * n..(p + 2) * n + n];
                let y3 = &y[(p + 3) * n..(p + 3) * n + n];
                let (mut a0, mut a1, mut a2, mut a3) = ([0.0; 4], [0.0; 4], [0.0; 4], [0.0; 4]);
                for c in 0..n {
                    let (v0, v1, v2, v3) = (m0[c], m1[c], m2[c], m3[c]);
                    let (yc0, yc1, yc2, yc3) = (y0[c], y1[c], y2[c], y3[c]);
                    a0[0] += v0 * yc0;
                    a0[1] += v0 * yc1;
                    a0[2] += v0 * yc2;
                    a0[3] += v0 * yc3;
                    a1[0] += v1 * yc0;
                    a1[1] += v1 * yc1;
                    a1[2] += v1 * yc2;
                    a1[3] += v1 * yc3;
                    a2[0] += v2 * yc0;
                    a2[1] += v2 * yc1;
                    a2[2] += v2 * yc2;
                    a2[3] += v2 * yc3;
                    a3[0] += v3 * yc0;
                    a3[1] += v3 * yc1;
                    a3[2] += v3 * yc2;
                    a3[3] += v3 * yc3;
                }
                p_buf[r * b + p..r * b + p + 4].copy_from_slice(&a0);
                p_buf[(r + 1) * b + p..(r + 1) * b + p + 4].copy_from_slice(&a1);
                p_buf[(r + 2) * b + p..(r + 2) * b + p + 4].copy_from_slice(&a2);
                p_buf[(r + 3) * b + p..(r + 3) * b + p + 4].copy_from_slice(&a3);
                p += 4;
            }
            while p < b {
                let yp = &y[p * n..p * n + n];
                let (mut s0, mut s1, mut s2, mut s3) = (0.0, 0.0, 0.0, 0.0);
                for c in 0..n {
                    let yc = yp[c];
                    s0 += m0[c] * yc;
                    s1 += m1[c] * yc;
                    s2 += m2[c] * yc;
                    s3 += m3[c] * yc;
                }
                p_buf[r * b + p] = s0;
                p_buf[(r + 1) * b + p] = s1;
                p_buf[(r + 2) * b + p] = s2;
                p_buf[(r + 3) * b + p] = s3;
                p += 1;
            }
            r += 4;
        }
        while r < r_split {
            let mr = &mat[r * m..r * m + n];
            for p in 0..b {
                p_buf[r * b + p] = dot_f64(mr, &y[p * n..p * n + n]);
            }
            r += 1;
        }
        if is_identity_init {
            for r in r_split..r_end {
                for p in 0..b {
                    p_buf[r * b + p] = y[p * n + r];
                }
            }
        }
        for r in 0..r_end {
            let pr = &mut p_buf[r * b..r * b + b];
            for j in (0..b).rev() {
                let mut s = pr[j] * t[j * b + j];
                for p in 0..j {
                    s += pr[p] * t[p * b + j];
                }
                pr[j] = s;
            }
        }
        let mut r = 0usize;
        while r + 4 <= r_end {
            let mut c = 0usize;
            while c + 8 <= n {
                let mut acc = [[0.0f64; 8]; 4];
                for p in 0..b {
                    let wp = [
                        p_buf[r * b + p],
                        p_buf[(r + 1) * b + p],
                        p_buf[(r + 2) * b + p],
                        p_buf[(r + 3) * b + p],
                    ];
                    let yp = &y[p * n + c..p * n + c + 8];
                    for rr in 0..4 {
                        let wv = wp[rr];
                        let ar = &mut acc[rr];
                        for cc in 0..8 {
                            ar[cc] += wv * yp[cc];
                        }
                    }
                }
                for (rr, arow) in acc.iter().enumerate() {
                    let dst = &mut mat[(r + rr) * m + c..(r + rr) * m + c + 8];
                    for cc in 0..8 {
                        dst[cc] -= arow[cc];
                    }
                }
                c += 8;
            }
            while c + 4 <= n {
                let mut acc = [[0.0f64; 4]; 4];
                for p in 0..b {
                    let wp = [
                        p_buf[r * b + p],
                        p_buf[(r + 1) * b + p],
                        p_buf[(r + 2) * b + p],
                        p_buf[(r + 3) * b + p],
                    ];
                    let yp = &y[p * n + c..p * n + c + 4];
                    for rr in 0..4 {
                        let wv = wp[rr];
                        let ar = &mut acc[rr];
                        for cc in 0..4 {
                            ar[cc] += wv * yp[cc];
                        }
                    }
                }
                for (rr, arow) in acc.iter().enumerate() {
                    let dst = &mut mat[(r + rr) * m + c..(r + rr) * m + c + 4];
                    for cc in 0..4 {
                        dst[cc] -= arow[cc];
                    }
                }
                c += 4;
            }
            for cc in c..n {
                let mut s = [0.0f64; 4];
                for p in 0..b {
                    let yv = y[p * n + cc];
                    s[0] += p_buf[r * b + p] * yv;
                    s[1] += p_buf[(r + 1) * b + p] * yv;
                    s[2] += p_buf[(r + 2) * b + p] * yv;
                    s[3] += p_buf[(r + 3) * b + p] * yv;
                }
                for (rr, &sv) in s.iter().enumerate() {
                    mat[(r + rr) * m + cc] -= sv;
                }
            }
            r += 4;
        }
        while r < r_end {
            let wr = &p_buf[r * b..r * b + b];
            let mr = &mut mat[r * m..r * m + n];
            for (p, &wv) in wr.iter().enumerate() {
                let yp = &y[p * n..p * n + n];
                for c in 0..n {
                    mr[c] -= wv * yp[c];
                }
            }
            r += 1;
        }
        i0 = i1;
    }
}

fn tqli_evals_only(d: &mut [f64], e: &mut [f64]) {
    let m = d.len();
    if m <= 1 {
        return;
    }
    for l in 0..m {
        let mut iter = 0usize;
        loop {
            let mut mm = l;
            while mm < m - 1 {
                let dd = d[mm].abs() + d[mm + 1].abs();
                if e[mm].abs() <= f64::EPSILON * dd {
                    break;
                }
                mm += 1;
            }
            if mm == l {
                break;
            }
            iter += 1;
            if iter > 60 {
                break;
            }
            let mut g = (d[l + 1] - d[l]) / (2.0 * e[l]);
            let mut r = pythag(g, 1.0);
            g = d[mm] - d[l] + e[l] / (g + r.copysign(g));
            let (mut s, mut c, mut p) = (1.0f64, 1.0f64, 0.0f64);
            let mut i_hit = false;
            for i in (l..mm).rev() {
                let f = s * e[i];
                let b = c * e[i];
                let (c1, s1, r1) = givens(f, g);
                e[i + 1] = r1;
                if r1 == 0.0 {
                    d[i + 1] -= p;
                    e[mm] = 0.0;
                    i_hit = true;
                    break;
                }
                c = c1;
                s = s1;
                g = d[i + 1] - p;
                r = (d[i] - g) * s + 2.0 * c * b;
                p = s * r;
                d[i + 1] = g + p;
                g = c * r - b;
            }
            if !i_hit {
                d[l] -= p;
                e[l] = g;
                e[mm] = 0.0;
            }
        }
    }
}

fn tqli_fast(d: &mut [f64], e: &mut [f64], zt: &mut [f64], m: usize) {
    for l in 0..m {
        let mut iter = 0usize;
        loop {
            let mut mm = l;
            while mm < m - 1 {
                let dd = d[mm].abs() + d[mm + 1].abs();
                if e[mm].abs() <= f64::EPSILON * dd {
                    break;
                }
                mm += 1;
            }
            if mm == l {
                break;
            }
            iter += 1;
            if iter > 60 {
                break;
            }
            let mut g = (d[l + 1] - d[l]) / (2.0 * e[l]);
            let mut r = pythag(g, 1.0);
            g = d[mm] - d[l] + e[l] / (g + r.copysign(g));
            let (mut s, mut c, mut p) = (1.0f64, 1.0f64, 0.0f64);
            let mut i_hit = false;
            for i in (l..mm).rev() {
                let f = s * e[i];
                let b = c * e[i];
                let (c1, s1, r1) = givens(f, g);
                e[i + 1] = r1;
                if r1 == 0.0 {
                    d[i + 1] -= p;
                    e[mm] = 0.0;
                    i_hit = true;
                    break;
                }
                c = c1;
                s = s1;
                g = d[i + 1] - p;
                r = (d[i] - g) * s + 2.0 * c * b;
                p = s * r;
                d[i + 1] = g + p;
                g = c * r - b;
                let (left, right) = zt.split_at_mut((i + 1) * m);
                let col_i = &mut left[i * m..(i + 1) * m];
                let col_i1 = &mut right[..m];
                for (a, b) in col_i.iter_mut().zip(col_i1.iter_mut()) {
                    let av = *a;
                    let bv = *b;
                    *b = s * av + c * bv;
                    *a = c * av - s * bv;
                }
            }
            if !i_hit {
                d[l] -= p;
                e[l] = g;
                e[mm] = 0.0;
            }
        }
    }
}

/// `C[m x n] = A[m x k] * B[k x n]` (`4x8` register-tiled, `KC = 64` blocked).
#[allow(clippy::too_many_arguments)]
fn gemm_4x8(
    a: &[f64],
    lda: usize,
    b: &[f64],
    ldb: usize,
    c: &mut [f64],
    ldc: usize,
    m: usize,
    k: usize,
    n: usize,
) {
    const KC: usize = 64;
    let mut r = 0usize;
    while r + 4 <= m {
        let mut col = 0usize;
        while col + 8 <= n {
            let mut acc = [[0.0f64; 8]; 4];
            let mut p0 = 0usize;
            while p0 < k {
                let p1 = (p0 + KC).min(k);
                for p in p0..p1 {
                    let bp = &b[p * ldb + col..p * ldb + col + 8];
                    let (av0, av1, av2, av3) = (
                        a[r * lda + p],
                        a[(r + 1) * lda + p],
                        a[(r + 2) * lda + p],
                        a[(r + 3) * lda + p],
                    );
                    for cc in 0..8 {
                        let bv = bp[cc];
                        acc[0][cc] += av0 * bv;
                        acc[1][cc] += av1 * bv;
                        acc[2][cc] += av2 * bv;
                        acc[3][cc] += av3 * bv;
                    }
                }
                p0 = p1;
            }
            for (rr, arow) in acc.iter().enumerate() {
                c[(r + rr) * ldc + col..(r + rr) * ldc + col + 8].copy_from_slice(arow);
            }
            col += 8;
        }
        while col + 4 <= n {
            let mut acc = [[0.0f64; 4]; 4];
            for p in 0..k {
                let bp = &b[p * ldb + col..p * ldb + col + 4];
                for (rr, arow) in acc.iter_mut().enumerate() {
                    let av = a[(r + rr) * lda + p];
                    for cc in 0..4 {
                        arow[cc] += av * bp[cc];
                    }
                }
            }
            for (rr, arow) in acc.iter().enumerate() {
                c[(r + rr) * ldc + col..(r + rr) * ldc + col + 4].copy_from_slice(arow);
            }
            col += 4;
        }
        for cc in col..n {
            let mut s = [0.0f64; 4];
            for p in 0..k {
                let bv = b[p * ldb + cc];
                for (rr, sv) in s.iter_mut().enumerate() {
                    *sv += a[(r + rr) * lda + p] * bv;
                }
            }
            for (rr, &sv) in s.iter().enumerate() {
                c[(r + rr) * ldc + cc] = sv;
            }
        }
        r += 4;
    }
    while r < m {
        let cr = &mut c[r * ldc..r * ldc + n];
        cr.fill(0.0);
        for p in 0..k {
            let av = a[r * lda + p];
            let bp = &b[p * ldb..p * ldb + n];
            for cc in 0..n {
                cr[cc] += av * bp[cc];
            }
        }
        r += 1;
    }
}

fn solve_secular_k(d: &[f64], z2: &[f64], rho: f64, k: usize, delta_out: &mut [f64]) -> f64 {
    let n = d.len();
    let d_k = d[k];
    if k == n - 1 {
        let znorm2: f64 = z2.iter().sum();
        let mut lo = 0.0f64;
        let mut hi = rho * znorm2;
        if n == 1 {
            delta_out[0] = -hi;
            return d_k + hi;
        }
        let mut tau = (rho * z2[n - 1]).min(0.5 * hi);
        if tau <= lo || tau >= hi {
            tau = 0.5 * hi;
        }
        for _ in 0..80 {
            let (mut psi, mut dpsi) = (0.0f64, 0.0f64);
            for j in 0..n {
                let del = (d[j] - d_k) - tau;
                delta_out[j] = del;
                let inv = 1.0 / del;
                let t = z2[j] * inv;
                psi += t;
                dpsi += t * inv;
            }
            psi *= rho;
            dpsi *= rho;
            let f = 1.0 + psi;
            let f_scale = 1.0 + psi.abs();
            if f > 0.0 {
                hi = tau;
            } else {
                lo = tau;
            }
            if f.abs() <= 4.0 * f64::EPSILON * f_scale
                || (hi - lo) <= 2.0 * f64::EPSILON * tau.abs().max(1e-300)
            {
                return d_k + tau;
            }
            let mut next = tau - f / dpsi;
            if n >= 2 {
                let s1 = (d[n - 2] - d_k) - tau;
                let s2 = -tau;
                let d_cur = rho * z2[n - 1] / (s2 * s2);
                let d_prev = dpsi - d_cur;
                let a = s1 * s1 * d_prev;
                let b = s2 * s2 * d_cur;
                let q_a = f - a / s1 - b / s2;
                let q_c = f * s1 * s2;
                let q_b = (s1 + s2) * f - s1 * s2 * dpsi;
                if q_a != 0.0 {
                    let disc = (q_b * q_b - 4.0 * q_a * q_c).max(0.0).sqrt();
                    let eta = if q_b >= 0.0 {
                        (q_b + disc) / (2.0 * q_a)
                    } else {
                        (2.0 * q_c) / (q_b - disc)
                    };
                    let cand = tau + eta;
                    if cand > lo && cand < hi {
                        next = cand;
                    } else if q_b + disc != 0.0 {
                        let cand2 = tau + (2.0 * q_c) / (q_b + disc);
                        if cand2 > lo && cand2 < hi {
                            next = cand2;
                        }
                    }
                }
            }
            if !(next > lo && next < hi) {
                next = 0.5 * (lo + hi);
            }
            tau = next;
        }
        return d_k + tau;
    }

    let d_k1 = d[k + 1];
    let mid = 0.5 * (d_k1 - d_k);
    let mut f_mid = 1.0f64;
    for j in 0..n {
        f_mid += rho * z2[j] / ((d[j] - d_k) - mid);
    }
    let use_left = f_mid >= 0.0;
    let origin = if use_left { d_k } else { d_k1 };
    let (mut lo, mut hi) = if use_left { (0.0, mid) } else { (-mid, 0.0) };
    let mut tau = if use_left { 0.5 * mid } else { -0.5 * mid };
    let (d_l, d_r) = (d_k - origin, d_k1 - origin);

    for _ in 0..80 {
        let (mut psi, mut dpsi, mut phi, mut dphi) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
        for j in 0..=k {
            let del = (d[j] - origin) - tau;
            delta_out[j] = del;
            let inv = 1.0 / del;
            let t = z2[j] * inv;
            psi += t;
            dpsi += t * inv;
        }
        for j in (k + 1)..n {
            let del = (d[j] - origin) - tau;
            delta_out[j] = del;
            let inv = 1.0 / del;
            let t = z2[j] * inv;
            phi += t;
            dphi += t * inv;
        }
        psi *= rho;
        dpsi *= rho;
        phi *= rho;
        dphi *= rho;
        let f = 1.0 + psi + phi;
        let f_scale = 1.0 + psi.abs() + phi.abs();
        if f > 0.0 {
            hi = tau;
        } else {
            lo = tau;
        }
        if f.abs() <= 4.0 * f64::EPSILON * f_scale
            || (hi - lo) <= 2.0 * f64::EPSILON * tau.abs().max(1e-300)
        {
            return origin + tau;
        }
        let (s1, s2) = (d_l - tau, d_r - tau);
        let a_rat = s1 * s1 * dpsi;
        let b_rat = s2 * s2 * dphi;
        let q_a = f - a_rat / s1 - b_rat / s2;
        let q_c = f * s1 * s2;
        let q_b = (s1 + s2) * f - s1 * s2 * (dpsi + dphi);
        let mut next = if q_a != 0.0 {
            let disc = (q_b * q_b - 4.0 * q_a * q_c).max(0.0).sqrt();
            let (e1, e2) = if q_b >= 0.0 {
                let r1 = (q_b + disc) / (2.0 * q_a);
                let r2 = if q_b + disc != 0.0 {
                    (2.0 * q_c) / (q_b + disc)
                } else {
                    r1
                };
                (r2, r1)
            } else {
                let r1 = (q_b - disc) / (2.0 * q_a);
                let r2 = if q_b - disc != 0.0 {
                    (2.0 * q_c) / (q_b - disc)
                } else {
                    r1
                };
                (r2, r1)
            };
            let (c1, c2) = (tau + e1, tau + e2);
            if c1 > lo && c1 < hi {
                c1
            } else if c2 > lo && c2 < hi {
                c2
            } else {
                0.5 * (lo + hi)
            }
        } else {
            tau - f / (dpsi + dphi)
        };
        if !(next > lo && next < hi) {
            next = 0.5 * (lo + hi);
        }
        tau = next;
    }
    origin + tau
}

/// Cuppen's divide-and-conquer tridiagonal eigensolver (`dstedc`) with Gu–Eisenstat
/// stable weights and split-half BLAS-3 GEMM.
fn dstedc_rec(d: &mut [f64], e: &mut [f64], zt: &mut [f64], n: usize, ld_z: usize, leaf: usize) {
    if n <= leaf {
        let mut z_loc = vec![0.0f64; n * n];
        for i in 0..n {
            z_loc[i * n + i] = 1.0;
        }
        let mut e_loc = vec![0.0f64; n];
        if n > 1 {
            e_loc[..n - 1].copy_from_slice(&e[..n - 1]);
        }
        tqli_fast(d, &mut e_loc, &mut z_loc, n);
        let mut ord: Vec<usize> = (0..n).collect();
        ord.sort_by(|&i, &j| d[i].total_cmp(&d[j]));
        let d_old = d.to_vec();
        for (new_r, &old_r) in ord.iter().enumerate() {
            d[new_r] = d_old[old_r];
            zt[new_r * ld_z..new_r * ld_z + n].copy_from_slice(&z_loc[old_r * n..(old_r + 1) * n]);
        }
        return;
    }

    let n1 = n / 2;
    let n2 = n - n1;
    let rho_raw = e[n1 - 1];
    e[n1 - 1] = 0.0;
    let rho = rho_raw.abs();
    let sign = if rho_raw >= 0.0 { 1.0 } else { -1.0 };
    d[n1 - 1] -= rho;
    d[n1] -= rho;

    {
        let (d1, d2) = d.split_at_mut(n1);
        let (e1, e2) = e.split_at_mut(n1);
        let (z1, z2) = zt.split_at_mut(n1 * ld_z);
        dstedc_rec(d1, e1, z1, n1, ld_z, leaf);
        dstedc_rec(d2, e2, &mut z2[n1..], n2, ld_z, leaf);
    }

    let t_max = d[..n].iter().map(|v| v.abs()).fold(0.0f64, f64::max);
    if rho <= f64::EPSILON * t_max.max(1e-300) {
        let mut ord: Vec<usize> = (0..n).collect();
        ord.sort_by(|&i, &j| d[i].total_cmp(&d[j]));
        let d_old = d.to_vec();
        let mut z_tmp = vec![0.0f64; n * n];
        for (new_r, &old_r) in ord.iter().enumerate() {
            d[new_r] = d_old[old_r];
            z_tmp[new_r * n..(new_r + 1) * n].copy_from_slice(&zt[old_r * ld_z..old_r * ld_z + n]);
        }
        for r in 0..n {
            zt[r * ld_z..r * ld_z + n].copy_from_slice(&z_tmp[r * n..(r + 1) * n]);
        }
        return;
    }

    let mut z_vec = vec![0.0f64; n];
    for r in 0..n1 {
        z_vec[r] = zt[r * ld_z + (n1 - 1)];
    }
    for r in 0..n2 {
        z_vec[n1 + r] = sign * zt[(n1 + r) * ld_z + n1];
    }

    let mut perm = vec![0usize; n];
    let (mut i1, mut i2) = (0usize, 0usize);
    for p in &mut perm {
        if i1 < n1 && (i2 == n2 || d[i1] <= d[n1 + i2]) {
            *p = i1;
            i1 += 1;
        } else {
            *p = n1 + i2;
            i2 += 1;
        }
    }
    let mut ds = vec![0.0f64; n];
    let mut zs = vec![0.0f64; n];
    let mut from_left = vec![false; n];
    let mut q_rows = vec![0.0f64; n * n];
    for (k, &idx) in perm.iter().enumerate() {
        ds[k] = d[idx];
        zs[k] = z_vec[idx];
        from_left[k] = idx < n1;
        q_rows[k * n..(k + 1) * n].copy_from_slice(&zt[idx * ld_z..idx * ld_z + n]);
    }

    let z_max = zs.iter().map(|v| v.abs()).fold(0.0f64, f64::max);
    let tol = 8.0 * f64::EPSILON * t_max.max(rho);
    let z_tol = 8.0 * f64::EPSILON * z_max.max(1e-300);
    let mut deflated = vec![false; n];
    let mut rotated = vec![false; n];
    let mut prev_active: Option<usize> = None;
    for k in 0..n {
        if zs[k].abs() <= z_tol {
            deflated[k] = true;
            continue;
        }
        if let Some(p) = prev_active
            && (ds[k] - ds[p]).abs() <= tol
        {
            let r = pythag(zs[p], zs[k]);
            let c = zs[k] / r;
            let s = -zs[p] / r;
            zs[k] = r;
            zs[p] = 0.0;
            deflated[p] = true;
            if from_left[p] != from_left[k] || rotated[p] || rotated[k] {
                rotated[p] = true;
                rotated[k] = true;
            }
            let (lo, hi) = q_rows.split_at_mut(k * n);
            let rp = &mut lo[p * n..(p + 1) * n];
            let rk = &mut hi[..n];
            for (a, b) in rp.iter_mut().zip(rk.iter_mut()) {
                let av = *a;
                let bv = *b;
                *a = c * av + s * bv;
                *b = -s * av + c * bv;
            }
        }
        prev_active = Some(k);
    }

    let active: Vec<usize> = (0..n).filter(|&k| !deflated[k]).collect();
    let ka = active.len();

    if ka > 0 {
        let mut da = vec![0.0f64; ka];
        let mut z_abs = vec![0.0f64; ka];
        let mut z_sign = vec![1.0f64; ka];
        for (i, &k) in active.iter().enumerate() {
            da[i] = ds[k];
            if zs[k] < 0.0 {
                z_sign[i] = -1.0;
                z_abs[i] = -zs[k];
            } else {
                z_abs[i] = zs[k];
            }
        }
        let max_d = da.iter().map(|v| v.abs()).fold(0.0f64, f64::max);
        let max_z = z_abs.iter().copied().fold(0.0f64, f64::max);
        let s_scale = max_d.max(rho * max_z * max_z).max(1e-300);
        let inv_scale = 1.0 / s_scale;
        let da_s: Vec<f64> = da.iter().map(|&v| v * inv_scale).collect();
        let rho_s = rho * max_z * max_z * inv_scale;
        let z2_s: Vec<f64> = z_abs
            .iter()
            .map(|&v| {
                let t = v / max_z;
                t * t
            })
            .collect();

        let mut lams = vec![0.0f64; ka];
        let mut deltas = vec![0.0f64; ka * ka];
        for r in 0..ka {
            lams[r] = solve_secular_k(&da_s, &z2_s, rho_s, r, &mut deltas[r * ka..(r + 1) * ka]);
        }

        let mut z_prod = vec![1.0f64; ka];
        for i in 0..(ka - 1) {
            let drow = &deltas[i * ka..(i + 1) * ka];
            let di = da_s[i];
            let di1 = da_s[i + 1];
            for j in 0..=i {
                z_prod[j] *= (-drow[j]) / (di1 - da_s[j]);
            }
            for j in (i + 1)..ka {
                z_prod[j] *= (-drow[j]) / (di - da_s[j]);
            }
        }
        let last_row = &deltas[(ka - 1) * ka..ka * ka];
        let mut z_hat = vec![0.0f64; ka];
        for j in 0..ka {
            let p = z_prod[j] * (-last_row[j]).abs();
            z_hat[j] = p.max(0.0).sqrt() * z_sign[j];
        }

        let mut ut = vec![0.0f64; ka * ka];
        for r in 0..ka {
            let drow = &deltas[r * ka..(r + 1) * ka];
            let urow = &mut ut[r * ka..(r + 1) * ka];
            let mut nrm2 = 0.0f64;
            for j in 0..ka {
                let v = z_hat[j] / drow[j];
                urow[j] = v;
                nrm2 += v * v;
            }
            let inv_n = 1.0 / nrm2.sqrt();
            for v in urow.iter_mut() {
                *v *= inv_n;
            }
        }

        let mut grp_l = Vec::with_capacity(n1);
        let mut grp_r = Vec::with_capacity(n2);
        let mut any_mixed = false;
        for (i, &k) in active.iter().enumerate() {
            if rotated[k] {
                any_mixed = true;
                break;
            } else if from_left[k] {
                grp_l.push((i, k));
            } else {
                grp_r.push((i, k));
            }
        }
        let mut qa_out = vec![0.0f64; ka * n];
        if !any_mixed && !grp_l.is_empty() && !grp_r.is_empty() {
            let kl = grp_l.len();
            let kr = grp_r.len();
            let mut ul = vec![0.0f64; ka * kl];
            let mut ql = vec![0.0f64; kl * n1];
            for (c, &(ai, k)) in grp_l.iter().enumerate() {
                for r in 0..ka {
                    ul[r * kl + c] = ut[r * ka + ai];
                }
                ql[c * n1..(c + 1) * n1].copy_from_slice(&q_rows[k * n..k * n + n1]);
            }
            gemm_4x8(&ul, kl, &ql, n1, &mut qa_out, n, ka, kl, n1);
            let mut ur = vec![0.0f64; ka * kr];
            let mut qr = vec![0.0f64; kr * n2];
            for (c, &(ai, k)) in grp_r.iter().enumerate() {
                for r in 0..ka {
                    ur[r * kr + c] = ut[r * ka + ai];
                }
                qr[c * n2..(c + 1) * n2].copy_from_slice(&q_rows[k * n + n1..k * n + n]);
            }
            gemm_4x8(&ur, kr, &qr, n2, &mut qa_out[n1..], n, ka, kr, n2);
        } else {
            let mut qa_left = vec![0.0f64; ka * n];
            for (i, &k) in active.iter().enumerate() {
                qa_left[i * n..(i + 1) * n].copy_from_slice(&q_rows[k * n..(k + 1) * n]);
            }
            gemm_4x8(&ut, ka, &qa_left, n, &mut qa_out, n, ka, ka, n);
        }

        for (i, &k) in active.iter().enumerate() {
            ds[k] = lams[i] * s_scale;
            q_rows[k * n..(k + 1) * n].copy_from_slice(&qa_out[i * n..(i + 1) * n]);
        }
    }

    let mut ord: Vec<usize> = (0..n).collect();
    ord.sort_by(|&i, &j| ds[i].total_cmp(&ds[j]));
    for (new_r, &old_r) in ord.iter().enumerate() {
        d[new_r] = ds[old_r];
        zt[new_r * ld_z..new_r * ld_z + n].copy_from_slice(&q_rows[old_r * n..(old_r + 1) * n]);
    }
}

/// Blocked Householder tridiagonalization (`dsytrd`) + Cuppen's divide-and-conquer
/// (`dstedc`, falling back to `tqli` for `m <= 64`) + compact WY backward Q accumulation.
/// Returns `(eigenvalues_desc, eigenvectors_cols)` where column `k` is stored at
/// `vecs[r * m + k]`.
pub(crate) fn sym_eigen(mut a: Vec<f64>, m: usize) -> (Vec<f64>, Vec<f64>) {
    if m == 0 {
        return (Vec::new(), Vec::new());
    }
    if m == 1 {
        return (vec![a[0].max(0.0)], vec![1.0]);
    }
    let (mut d, mut e, taus) = dsytrd_blocked(&mut a, m, 12);
    let mut zt = vec![0.0f64; m * m];
    if m <= 64 {
        for i in 0..m {
            zt[i * m + i] = 1.0;
        }
        apply_qt_wy_4x8(&mut zt, m, m, &a, &taus, 24, true);
        tqli_fast(&mut d, &mut e, &mut zt, m);
    } else {
        dstedc_rec(&mut d, &mut e, &mut zt, m, m, 32);
        apply_qt_wy_4x8(&mut zt, m, m, &a, &taus, 24, false);
    }
    let mut order: Vec<usize> = (0..m).collect();
    order.sort_by(|&i, &j| d[j].total_cmp(&d[i]));
    let evals: Vec<f64> = order.iter().map(|&i| d[i].max(0.0)).collect();
    let mut evecs = vec![0.0f64; m * m];
    for (new_c, &old_c) in order.iter().enumerate() {
        let src = &zt[old_c * m..(old_c + 1) * m];
        for (r, &val) in src.iter().enumerate() {
            evecs[r * m + new_c] = val;
        }
    }
    (evals, evecs)
}

/// Fast eigenvalues-only solver (`dsytrd(8)` + `tqli_evals_only`, skipping all Q accumulation
/// and Givens eigenvector updates). Retained for future spectral callers.
#[allow(dead_code)]
pub(crate) fn sym_eigenvalues_only(mut a: Vec<f64>, m: usize) -> Vec<f64> {
    if m == 0 {
        return Vec::new();
    }
    if m == 1 {
        return vec![a[0].max(0.0)];
    }
    let (mut d, mut e, _taus) = dsytrd_blocked(&mut a, m, 8);
    tqli_evals_only(&mut d, &mut e);
    d.sort_by(|a, b| b.total_cmp(a));
    for v in &mut d {
        *v = v.max(0.0);
    }
    d
}

/// Fast top-`k` symmetric eigensolver (`dsytrd(12)` + `tqli_evals_only` + tridiagonal inverse
/// iteration with reorthogonalization + compact WY `Q * Z_k`).
/// Returns `(top_k_evals_desc, evecs_row_major_m_x_k, sum_all_nonneg_evals)`.
fn sym_eigen_top_k(mut a: Vec<f64>, m: usize, k: usize) -> (Vec<f64>, Vec<f64>, f64) {
    if m == 0 || k == 0 {
        return (Vec::new(), Vec::new(), 0.0);
    }
    let k = k.min(m);
    if m == 1 {
        let v = a[0].max(0.0);
        return (vec![v], vec![1.0], v);
    }
    let (d_orig, e_orig, taus) = dsytrd_blocked(&mut a, m, 12);
    let mut d = d_orig.clone();
    let mut e = e_orig.clone();
    tqli_evals_only(&mut d, &mut e);
    d.sort_by(|a, b| b.total_cmp(a));
    let sum_all: f64 = d.iter().map(|&v| v.max(0.0)).sum();
    let evals: Vec<f64> = d[..k].iter().map(|&v| v.max(0.0)).collect();

    let mut t_norm = 0.0f64;
    for i in 0..m {
        let mut r = d_orig[i].abs();
        if i > 0 {
            r += e_orig[i - 1].abs();
        }
        if i + 1 < m {
            r += e_orig[i].abs();
        }
        if r > t_norm {
            t_norm = r;
        }
    }
    if t_norm == 0.0 {
        let mut evecs = vec![0.0f64; m * k];
        for c in 0..k {
            evecs[c * k + c] = 1.0;
        }
        return (evals, evecs, sum_all);
    }
    let eps3 = (t_norm * f64::EPSILON * 100.0).max(1e-300);
    let reorth_tol = t_norm * 1e-3;
    let mut dl = vec![0.0f64; m];
    let mut dd = vec![0.0f64; m];
    let mut du = vec![0.0f64; m];
    let mut du2 = vec![0.0f64; m];
    let mut piv = vec![false; m];
    let mut zk = vec![0.0f64; k * m];
    let mut rhs = vec![0.0f64; m];
    let mut st = 0x1234_5678_9abc_def0u64;
    let mut next_u = || -> f64 {
        st ^= st << 13;
        st ^= st >> 7;
        st ^= st << 17;
        ((st >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    };

    for idx in 0..k {
        let mut lam = d[idx];
        let mut cluster_pos = 0usize;
        for p in (0..idx).rev() {
            if (d[idx] - d[p]).abs() < eps3 {
                cluster_pos += 1;
            } else {
                break;
            }
        }
        if cluster_pos > 0 {
            lam += (cluster_pos as f64) * eps3;
        }
        for i in 0..m {
            dd[i] = d_orig[i] - lam;
            let ei = if i + 1 < m { e_orig[i] } else { 0.0 };
            du[i] = ei;
            dl[i] = ei;
            du2[i] = 0.0;
            piv[i] = false;
        }
        for i in 0..(m - 1) {
            if dd[i].abs() >= dl[i].abs() {
                if dd[i].abs() == 0.0 {
                    dd[i] = eps3;
                }
                let fact = dl[i] / dd[i];
                dl[i] = fact;
                dd[i + 1] -= fact * du[i];
            } else {
                piv[i] = true;
                let fact = dd[i] / dl[i];
                let u_i = du[i];
                let u_next = du[i + 1];
                dd[i] = dl[i];
                du[i] = dd[i + 1];
                du2[i] = u_next;
                dl[i] = fact;
                dd[i + 1] = u_i - fact * dd[i + 1];
                du[i + 1] = -fact * u_next;
            }
        }
        if dd[m - 1].abs() == 0.0 {
            dd[m - 1] = eps3;
        }
        for r in &mut rhs {
            *r = next_u() - 0.5;
        }
        let mut nrm = dot_f64(&rhs, &rhs).sqrt();
        if nrm > 0.0 {
            let inv = 1.0 / nrm;
            for r in &mut rhs {
                *r *= inv;
            }
        }
        for _ in 0..5 {
            for i in 0..(m - 1) {
                if piv[i] {
                    rhs.swap(i, i + 1);
                }
                rhs[i + 1] -= dl[i] * rhs[i];
            }
            rhs[m - 1] /= dd[m - 1];
            if m >= 2 {
                rhs[m - 2] = (rhs[m - 2] - du[m - 2] * rhs[m - 1]) / dd[m - 2];
            }
            for i in (0..m.saturating_sub(2)).rev() {
                rhs[i] = (rhs[i] - du[i] * rhs[i + 1] - du2[i] * rhs[i + 2]) / dd[i];
            }
            for _ in 0..2 {
                for p in 0..idx {
                    if (d[idx] - d[p]).abs() <= reorth_tol {
                        let prev = &zk[p * m..(p + 1) * m];
                        let dot = dot_f64(prev, &rhs);
                        for (rv, &pv) in rhs.iter_mut().zip(prev) {
                            *rv -= dot * pv;
                        }
                    }
                }
            }
            nrm = dot_f64(&rhs, &rhs).sqrt();
            if nrm > 0.0 {
                let inv = 1.0 / nrm;
                for r in &mut rhs {
                    *r *= inv;
                }
            }
        }
        for p in 0..idx {
            let prev = &zk[p * m..(p + 1) * m];
            let dot = dot_f64(prev, &rhs);
            for (rv, &pv) in rhs.iter_mut().zip(prev) {
                *rv -= dot * pv;
            }
        }
        nrm = dot_f64(&rhs, &rhs).sqrt();
        if nrm > 0.0 {
            let inv = 1.0 / nrm;
            for r in &mut rhs {
                *r *= inv;
            }
        }
        zk[idx * m..(idx + 1) * m].copy_from_slice(&rhs);
    }
    apply_qt_wy_4x8(&mut zk, k, m, &a, &taus, 24, false);
    let mut evecs = vec![0.0f64; m * k];
    for c in 0..k {
        let src = &zk[c * m..(c + 1) * m];
        for (r, &val) in src.iter().enumerate() {
            evecs[r * k + c] = val;
        }
    }
    (evals, evecs, sum_all)
}

/// Orthonormalize columns of row-major `(rows, cols)` matrix in place via modified Gram-Schmidt
/// with one re-orthogonalization pass.
fn orthonormalize_columns(q: &mut [f64], rows: usize, cols: usize) {
    for c in 0..cols {
        for _pass in 0..2 {
            for prev in 0..c {
                let mut dot = 0.0f64;
                for r in 0..rows {
                    dot += q[r * cols + prev] * q[r * cols + c];
                }
                for r in 0..rows {
                    q[r * cols + c] -= dot * q[r * cols + prev];
                }
            }
        }
        let norm = (0..rows)
            .map(|r| {
                let val = q[r * cols + c];
                val * val
            })
            .sum::<f64>()
            .sqrt();
        if norm > 0.0 {
            let inv = 1.0 / norm;
            for r in 0..rows {
                q[r * cols + c] *= inv;
            }
        }
    }
}

/// Exact PCA via symmetric Gram eigendecomposition (falls back to randomized SVD when
/// `min(n_samples, n_variants) > 512`).
///
/// `gn` has shape `(n_variants, n_samples)` in row-major order.
pub fn pca(
    gn: &[f64],
    n_variants: usize,
    n_samples: usize,
    n_components: usize,
    scaler: Scaler,
) -> Result<PcaResult> {
    let max_k = n_variants.min(n_samples);
    if n_components == 0 || n_components > max_k {
        return Err("n_components must be in 1..=min(n_variants, n_samples)".into());
    }
    if max_k > 512 {
        return randomized_pca(gn, n_variants, n_samples, n_components, 3, 42, scaler);
    }
    let _pb = crate::progress::Task::spinner(format!("pca ({n_components} PCs)"), "samples");
    let (x, mean, std) = scale_matrix(gn, n_variants, n_samples, scaler)?;

    let (coords, components, singular_values, total_var) = if n_samples <= n_variants {
        // Gram G = X X^T (n_samples x n_samples).
        let g = symmetric_gram(&x, n_samples, n_variants, 1.0);
        let (evals, u_mat, u_cols, total_var) = if n_samples >= 48 && n_components * 4 < n_samples {
            let (ev, u_k, sum_all) = sym_eigen_top_k(g, n_samples, n_components);
            (ev, u_k, n_components, sum_all / (n_samples as f64))
        } else {
            let (ev, u_full) = sym_eigen(g, n_samples);
            let tv = ev.iter().sum::<f64>() / (n_samples as f64);
            (ev, u_full, n_samples, tv)
        };
        let mut singular_values = Vec::with_capacity(n_components);
        let mut coords = vec![0.0f64; n_samples * n_components];
        let mut components = vec![0.0f64; n_components * n_variants];
        for c in 0..n_components {
            let s = evals[c].sqrt();
            singular_values.push(s);
            for i in 0..n_samples {
                coords[i * n_components + c] = u_mat[i * u_cols + c] * s;
            }
        }
        let build_comp = |c: usize, comp: &mut [f64]| {
            let s = singular_values[c];
            if s > 0.0 {
                let inv_s = 1.0 / s;
                for i in 0..n_samples {
                    let w = u_mat[i * u_cols + c] * inv_s;
                    let xi = &x[i * n_variants..(i + 1) * n_variants];
                    for f in 0..n_variants {
                        comp[f] += w * xi[f];
                    }
                }
            }
        };
        #[cfg(feature = "parallel")]
        if n_components >= 2 && n_samples * n_variants >= 32_768 {
            use rayon::prelude::*;
            components
                .par_chunks_mut(n_variants)
                .enumerate()
                .for_each(|(c, comp)| build_comp(c, comp));
        } else {
            for (c, comp) in components.chunks_mut(n_variants).enumerate() {
                build_comp(c, comp);
            }
        }
        #[cfg(not(feature = "parallel"))]
        for (c, comp) in components.chunks_mut(n_variants).enumerate() {
            build_comp(c, comp);
        }
        (coords, components, singular_values, total_var)
    } else {
        // Gram G = X^T X (n_variants x n_variants).
        let mut xt = vec![0.0f64; n_variants * n_samples];
        for s in 0..n_samples {
            let xs = &x[s * n_variants..(s + 1) * n_variants];
            for f in 0..n_variants {
                xt[f * n_samples + s] = xs[f];
            }
        }
        let g = symmetric_gram(&xt, n_variants, n_samples, 1.0);
        let (evals, v_mat, v_cols, total_var) = if n_variants >= 48 && n_components * 4 < n_variants
        {
            let (ev, v_k, sum_all) = sym_eigen_top_k(g, n_variants, n_components);
            (ev, v_k, n_components, sum_all / (n_samples as f64))
        } else {
            let (ev, v_full) = sym_eigen(g, n_variants);
            let tv = ev.iter().sum::<f64>() / (n_samples as f64);
            (ev, v_full, n_variants, tv)
        };
        let mut singular_values = Vec::with_capacity(n_components);
        let mut coords = vec![0.0f64; n_samples * n_components];
        let mut components = vec![0.0f64; n_components * n_variants];
        for c in 0..n_components {
            let s = evals[c].sqrt();
            singular_values.push(s);
            let comp = &mut components[c * n_variants..(c + 1) * n_variants];
            for f in 0..n_variants {
                comp[f] = v_mat[f * v_cols + c];
            }
            for i in 0..n_samples {
                let xi = &x[i * n_variants..(i + 1) * n_variants];
                coords[i * n_components + c] = dot_f64(xi, comp);
            }
        }
        (coords, components, singular_values, total_var)
    };

    let explained_variance: Vec<f64> = singular_values
        .iter()
        .map(|&s| (s * s) / (n_samples as f64))
        .collect();
    let explained_variance_ratio: Vec<f64> = explained_variance
        .iter()
        .map(|&ev| if total_var > 0.0 { ev / total_var } else { 0.0 })
        .collect();

    Ok(PcaResult {
        coords,
        components,
        singular_values,
        explained_variance,
        explained_variance_ratio,
        n_samples,
        n_features: n_variants,
        n_components,
        mean,
        std,
    })
}

/// Randomized PCA via Halko-Martinsson-Tropp subspace iteration with deterministic seeding.
pub fn randomized_pca(
    gn: &[f64],
    n_variants: usize,
    n_samples: usize,
    n_components: usize,
    iterated_power: usize,
    seed: u64,
    scaler: Scaler,
) -> Result<PcaResult> {
    let max_k = n_variants.min(n_samples);
    if n_components == 0 || n_components > max_k {
        return Err("n_components must be in 1..=min(n_variants, n_samples)".into());
    }
    let _pb = crate::progress::Task::spinner(format!("pca ({n_components} PCs)"), "samples");
    let (x, mean, std) = scale_matrix(gn, n_variants, n_samples, scaler)?;
    let l = (n_components + 10).min(max_k);

    // Total Frobenius norm squared equals sum of all explained variances * n_samples.
    let total_frob_sq: f64 = x.iter().map(|&v| v * v).sum();
    let total_var = total_frob_sq / (n_samples as f64);

    // Deterministic Box-Muller standard normals for Omega (n_variants x l).
    let mut state = seed.wrapping_add(0x9e3779b97f4a7c15);
    let mut next_u = || -> f64 {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let u = ((state >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
        u.max(1e-12)
    };
    let mut omega = vec![0.0f64; n_variants * l];
    let mut idx = 0usize;
    while idx < omega.len() {
        let u1 = next_u();
        let u2 = next_u();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = 2.0 * std::f64::consts::PI * u2;
        omega[idx] = r * theta.cos();
        if idx + 1 < omega.len() {
            omega[idx + 1] = r * theta.sin();
        }
        idx += 2;
    }

    // Helper: Q = X * Z (n_samples x l)
    let mul_x_z = |q: &mut [f64], z: &[f64]| {
        #[cfg(feature = "parallel")]
        {
            use rayon::prelude::*;
            q.par_chunks_mut(l).enumerate().for_each(|(s, qs)| {
                qs.fill(0.0);
                let xs = &x[s * n_variants..(s + 1) * n_variants];
                for v in 0..n_variants {
                    let xv = xs[v];
                    let zv = &z[v * l..(v + 1) * l];
                    for c in 0..l {
                        qs[c] += xv * zv[c];
                    }
                }
            });
        }
        #[cfg(not(feature = "parallel"))]
        {
            q.fill(0.0);
            for s in 0..n_samples {
                let xs = &x[s * n_variants..(s + 1) * n_variants];
                let qs = &mut q[s * l..(s + 1) * l];
                for v in 0..n_variants {
                    let xv = xs[v];
                    let zv = &z[v * l..(v + 1) * l];
                    for c in 0..l {
                        qs[c] += xv * zv[c];
                    }
                }
            }
        }
    };

    // Helper: Z = X^T * Q (n_variants x l)
    let mul_xt_q = |z: &mut [f64], q: &[f64]| {
        #[cfg(feature = "parallel")]
        {
            use rayon::prelude::*;
            const V_TILE: usize = 256;
            z.par_chunks_mut(V_TILE * l)
                .enumerate()
                .for_each(|(ti, zblk)| {
                    zblk.fill(0.0);
                    let v0 = ti * V_TILE;
                    let vlen = zblk.len() / l;
                    for s in 0..n_samples {
                        let xs = &x[s * n_variants + v0..s * n_variants + v0 + vlen];
                        let qs = &q[s * l..(s + 1) * l];
                        for (lv, &xv) in xs.iter().enumerate() {
                            let zv = &mut zblk[lv * l..(lv + 1) * l];
                            for c in 0..l {
                                zv[c] += xv * qs[c];
                            }
                        }
                    }
                });
        }
        #[cfg(not(feature = "parallel"))]
        {
            z.fill(0.0);
            for s in 0..n_samples {
                let xs = &x[s * n_variants..(s + 1) * n_variants];
                let qs = &q[s * l..(s + 1) * l];
                for v in 0..n_variants {
                    let xv = xs[v];
                    let zv = &mut z[v * l..(v + 1) * l];
                    for c in 0..l {
                        zv[c] += xv * qs[c];
                    }
                }
            }
        }
    };

    // Q = X * Omega (n_samples x l)
    let mut q = vec![0.0f64; n_samples * l];
    mul_x_z(&mut q, &omega);
    orthonormalize_columns(&mut q, n_samples, l);

    // Power iterations: Z = X^T Q, Q = X Z
    let mut z = vec![0.0f64; n_variants * l];
    for _ in 0..iterated_power {
        mul_xt_q(&mut z, &q);
        orthonormalize_columns(&mut z, n_variants, l);
        mul_x_z(&mut q, &z);
        orthonormalize_columns(&mut q, n_samples, l);
    }

    // B = Q^T X (l x n_variants)
    let mut b = vec![0.0f64; l * n_variants];
    #[cfg(feature = "parallel")]
    if l >= 2 && n_samples * n_variants >= 32_768 {
        use rayon::prelude::*;
        b.par_chunks_mut(n_variants)
            .enumerate()
            .for_each(|(c, bc)| {
                for s in 0..n_samples {
                    let qc = q[s * l + c];
                    let xs = &x[s * n_variants..(s + 1) * n_variants];
                    for v in 0..n_variants {
                        bc[v] += qc * xs[v];
                    }
                }
            });
    } else {
        for s in 0..n_samples {
            let xs = &x[s * n_variants..(s + 1) * n_variants];
            let qs = &q[s * l..(s + 1) * l];
            for c in 0..l {
                let qc = qs[c];
                let bc = &mut b[c * n_variants..(c + 1) * n_variants];
                for v in 0..n_variants {
                    bc[v] += qc * xs[v];
                }
            }
        }
    }
    #[cfg(not(feature = "parallel"))]
    for s in 0..n_samples {
        let xs = &x[s * n_variants..(s + 1) * n_variants];
        let qs = &q[s * l..(s + 1) * l];
        for c in 0..l {
            let qc = qs[c];
            let bc = &mut b[c * n_variants..(c + 1) * n_variants];
            for v in 0..n_variants {
                bc[v] += qc * xs[v];
            }
        }
    }

    // Small Gram matrix G = B B^T (l x l)
    let mut g = vec![0.0f64; l * l];
    for i in 0..l {
        let bi = &b[i * n_variants..(i + 1) * n_variants];
        for j in i..l {
            let bj = &b[j * n_variants..(j + 1) * n_variants];
            let dot = dot_f64(bi, bj);
            g[i * l + j] = dot;
            g[j * l + i] = dot;
        }
    }
    let (evals, u_hat) = sym_eigen(g, l);

    let mut singular_values = Vec::with_capacity(n_components);
    let mut coords = vec![0.0f64; n_samples * n_components];
    let mut components = vec![0.0f64; n_components * n_variants];
    for c in 0..n_components {
        let s = evals[c].sqrt();
        singular_values.push(s);
        // coords[:, c] = (Q * u_hat[:, c]) * s
        for i in 0..n_samples {
            let mut sum = 0.0f64;
            for j in 0..l {
                sum += q[i * l + j] * u_hat[j * l + c];
            }
            coords[i * n_components + c] = sum * s;
        }
        // components[c, :] = (u_hat[:, c]^T * B) / s
        if s > 0.0 {
            let inv_s = 1.0 / s;
            let comp = &mut components[c * n_variants..(c + 1) * n_variants];
            for j in 0..l {
                let w = u_hat[j * l + c] * inv_s;
                let bj = &b[j * n_variants..(j + 1) * n_variants];
                for v in 0..n_variants {
                    comp[v] += w * bj[v];
                }
            }
        }
    }

    let explained_variance: Vec<f64> = singular_values
        .iter()
        .map(|&s| (s * s) / (n_samples as f64))
        .collect();
    let explained_variance_ratio: Vec<f64> = explained_variance
        .iter()
        .map(|&ev| if total_var > 0.0 { ev / total_var } else { 0.0 })
        .collect();

    Ok(PcaResult {
        coords,
        components,
        singular_values,
        explained_variance,
        explained_variance_ratio,
        n_samples,
        n_features: n_variants,
        n_components,
        mean,
        std,
    })
}
