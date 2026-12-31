//! Model-based ancestry estimation (`admixture_em`, Alexander, Novembre & Lange 2009).
use crate::Result;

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
fn next_uniform(state: &mut u64) -> f64 {
    crate::lcg_next_uniform(state)
}

#[inline]
fn clamp_f(x: f64) -> f64 {
    x.clamp(ADMIX_EPS, 1.0 - ADMIX_EPS)
}

/// Project each row of `q` (width `k`) onto the clamped probability simplex.
///
/// Uses specialized NEON fast paths for `k = 3, 4, 8, 16` on `aarch64`
/// (discovered with `ideavolve`, task `admixture_project_simplex`, 2.93x at `k=4`).
fn project_simplex_rows(q: &mut [f64], k: usize) {
    #[cfg(target_arch = "aarch64")]
    {
        use core::arch::aarch64::*;
        #[inline(always)]
        unsafe fn clamp2(ptr: *const f64, eps: float64x2_t) -> float64x2_t {
            // SAFETY: caller ensures 2 `f64` readable at `ptr`.
            unsafe { vmaxnmq_f64(vld1q_f64(ptr), eps) }
        }
        let eps = unsafe { vdupq_n_f64(ADMIX_EPS) };
        if k == 4 {
            let rows = q.len() / 4;
            let ptr = q.as_mut_ptr();
            let mut r = 0usize;
            // SAFETY: `r + 4 <= rows` guarantees 16 `f64` in bounds.
            unsafe {
                while r + 4 <= rows {
                    let p = ptr.add(r * 4);
                    let (a0, a1) = (clamp2(p, eps), clamp2(p.add(2), eps));
                    let (b0, b1) = (clamp2(p.add(4), eps), clamp2(p.add(6), eps));
                    let (c0, c1) = (clamp2(p.add(8), eps), clamp2(p.add(10), eps));
                    let (d0, d1) = (clamp2(p.add(12), eps), clamp2(p.add(14), eps));
                    let ia = vdupq_n_f64(1.0 / vaddvq_f64(vaddq_f64(a0, a1)));
                    let ib = vdupq_n_f64(1.0 / vaddvq_f64(vaddq_f64(b0, b1)));
                    let ic = vdupq_n_f64(1.0 / vaddvq_f64(vaddq_f64(c0, c1)));
                    let id = vdupq_n_f64(1.0 / vaddvq_f64(vaddq_f64(d0, d1)));
                    vst1q_f64(p, vmulq_f64(a0, ia));
                    vst1q_f64(p.add(2), vmulq_f64(a1, ia));
                    vst1q_f64(p.add(4), vmulq_f64(b0, ib));
                    vst1q_f64(p.add(6), vmulq_f64(b1, ib));
                    vst1q_f64(p.add(8), vmulq_f64(c0, ic));
                    vst1q_f64(p.add(10), vmulq_f64(c1, ic));
                    vst1q_f64(p.add(12), vmulq_f64(d0, id));
                    vst1q_f64(p.add(14), vmulq_f64(d1, id));
                    r += 4;
                }
                while r < rows {
                    let p = ptr.add(r * 4);
                    let (a, b) = (clamp2(p, eps), clamp2(p.add(2), eps));
                    let inv = vdupq_n_f64(1.0 / vaddvq_f64(vaddq_f64(a, b)));
                    vst1q_f64(p, vmulq_f64(a, inv));
                    vst1q_f64(p.add(2), vmulq_f64(b, inv));
                    r += 1;
                }
            }
            return;
        }
        if k == 3 {
            let rows = q.len() / 3;
            let ptr = q.as_mut_ptr();
            let mut r = 0usize;
            // SAFETY: `r + 4 <= rows` guarantees 12 `f64` in bounds.
            unsafe {
                while r + 4 <= rows {
                    let base = ptr.add(r * 3);
                    let mut sums = [0.0f64; 4];
                    for (ri, s) in sums.iter_mut().enumerate() {
                        let p = base.add(ri * 3);
                        let (a, b, c) = (
                            (*p).max(ADMIX_EPS),
                            (*p.add(1)).max(ADMIX_EPS),
                            (*p.add(2)).max(ADMIX_EPS),
                        );
                        *p = a;
                        *p.add(1) = b;
                        *p.add(2) = c;
                        *s = (a + b) + c;
                    }
                    for (ri, &s) in sums.iter().enumerate() {
                        let inv = 1.0 / s;
                        let p = base.add(ri * 3);
                        *p *= inv;
                        *p.add(1) *= inv;
                        *p.add(2) *= inv;
                    }
                    r += 4;
                }
                while r < rows {
                    let p = ptr.add(r * 3);
                    let (a, b, c) = (
                        (*p).max(ADMIX_EPS),
                        (*p.add(1)).max(ADMIX_EPS),
                        (*p.add(2)).max(ADMIX_EPS),
                    );
                    let inv = 1.0 / ((a + b) + c);
                    *p = a * inv;
                    *p.add(1) = b * inv;
                    *p.add(2) = c * inv;
                    r += 1;
                }
            }
            return;
        }
        for row in q.chunks_exact_mut(k) {
            let len = row.len();
            let ptr = row.as_mut_ptr();
            // SAFETY: `row` has exact length `len`.
            unsafe {
                let mut sum_v = vdupq_n_f64(0.0);
                let mut i = 0usize;
                while i + 2 <= len {
                    let x = clamp2(ptr.add(i), eps);
                    vst1q_f64(ptr.add(i), x);
                    sum_v = vaddq_f64(sum_v, x);
                    i += 2;
                }
                let mut sum = vaddvq_f64(sum_v);
                while i < len {
                    let x = (*ptr.add(i)).max(ADMIX_EPS);
                    *ptr.add(i) = x;
                    sum += x;
                    i += 1;
                }
                let inv = 1.0 / sum;
                let inv_v = vdupq_n_f64(inv);
                i = 0;
                while i + 2 <= len {
                    vst1q_f64(ptr.add(i), vmulq_f64(vld1q_f64(ptr.add(i)), inv_v));
                    i += 2;
                }
                while i < len {
                    *ptr.add(i) *= inv;
                    i += 1;
                }
            }
        }
    }

    #[cfg(not(target_arch = "aarch64"))]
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

#[inline(always)]
fn g_alt_ref(g_raw: i8) -> (f64, f64) {
    let valid = g_raw >= 0;
    let g = if valid { f64::from(g_raw) } else { 0.0 };
    let gr = if valid { f64::from(2 - g_raw) } else { 0.0 };
    (g, gr)
}

#[inline(always)]
fn ll_factor(g_raw: i8, p: f64, r: f64) -> f64 {
    let f1 = if g_raw > 0 { p } else { r };
    let f2 = if g_raw == 2 { p } else { r };
    if g_raw >= 0 { f1 * f2 } else { 1.0 }
}

struct WorkerScratch {
    qa_soa: Vec<f64>,
    u_buf: Vec<f64>,
    w_buf: Vec<f64>,
}

impl WorkerScratch {
    fn new(stride: usize, k: usize) -> Self {
        Self {
            qa_soa: vec![0.0; k * stride],
            u_buf: vec![0.0; stride],
            w_buf: vec![0.0; stride],
        }
    }
}

struct AdmixScratch {
    q_soa: Vec<f64>,
    workers: Vec<WorkerScratch>,
    ns_pad: usize,
    #[cfg(feature = "parallel")]
    chunk_v: usize,
}

impl AdmixScratch {
    fn new(nv: usize, ns: usize, k: usize) -> Self {
        let ns_pad = (ns + 7) & !7;
        // Keep the original chunk boundaries and reduction tree for reproducible SQUAREM steps.
        #[cfg(feature = "parallel")]
        let chunk_v = if nv > 64 {
            nv.div_ceil(rayon::current_num_threads()).max(64)
        } else {
            nv
        };
        #[cfg(not(feature = "parallel"))]
        let chunk_v = nv;
        Self {
            q_soa: vec![0.0; k * ns_pad],
            workers: (0..nv.div_ceil(chunk_v))
                .map(|_| WorkerScratch::new(ns_pad, k))
                .collect(),
            ns_pad,
            #[cfg(feature = "parallel")]
            chunk_v,
        }
    }

    #[inline]
    fn transpose_q(&mut self, q: &[f64], ns: usize, k: usize) {
        let stride = self.ns_pad;
        for i in 0..ns {
            let qr = &q[i * k..(i + 1) * k];
            for c in 0..k {
                self.q_soa[c * stride + i] = qr[c];
            }
        }
        for c in 0..k {
            self.q_soa[c * stride + ns..c * stride + stride].fill(0.0);
        }
    }
}

#[inline]
fn normalize_q_from_soa(
    q: &[f64],
    qa_soa: &[f64],
    stride: usize,
    ns: usize,
    k: usize,
    q_new: &mut [f64],
) {
    for i in 0..ns {
        let q_row = &q[i * k..(i + 1) * k];
        let out_q = &mut q_new[i * k..(i + 1) * k];
        let mut s = 0.0f64;
        for c in 0..k {
            let val = q_row[c] * qa_soa[c * stride + i];
            out_q[c] = val;
            s += val;
        }
        if s > 0.0 {
            let inv = 1.0 / s;
            for x in out_q.iter_mut() {
                *x *= inv;
            }
        } else {
            out_q.copy_from_slice(q_row);
        }
    }
}

/// Portable safe SoA 3-pass EM worker with hoisted `f`/`1-f`/`q` factors and batched log-product LL.
#[allow(clippy::too_many_arguments)]
fn em_worker_safe<const WITH_LL: bool>(
    dosages: &[i8],
    v_start: usize,
    v_end: usize,
    ns: usize,
    k: usize,
    f: &[f64],
    q_soa: &[f64],
    stride: usize,
    qa_soa: &mut [f64],
    f_out: &mut [f64],
    u_buf: &mut [f64],
    w_buf: &mut [f64],
) -> f64 {
    let ub = &mut u_buf[..ns];
    let wb = &mut w_buf[..ns];
    let mut ll = 0.0f64;
    let mut prod_ll0 = 1.0f64;
    let mut prod_ll1 = 1.0f64;

    for v in v_start..v_end {
        let row = &dosages[v * ns..(v + 1) * ns];
        let f_row = &f[v * k..(v + 1) * k];
        {
            let f0 = f_row[0];
            let q0 = &q_soa[..ns];
            for i in 0..ns {
                ub[i] = q0[i] * f0;
            }
            for c in 1..k {
                let fc = f_row[c];
                let qc = &q_soa[c * stride..c * stride + ns];
                for i in 0..ns {
                    ub[i] += qc[i] * fc;
                }
            }
        }
        let mut i = 0usize;
        while i < ns {
            let end = (i + 32).min(ns);
            for j in i..end {
                let g_raw = row[j];
                let p = clamp_f(ub[j]);
                let r = 1.0 - p;
                let (ga, gr) = g_alt_ref(g_raw);
                ub[j] = ga / p;
                wb[j] = gr / r;
                if WITH_LL {
                    let x = ll_factor(g_raw, p, r);
                    if (j & 1) == 0 {
                        prod_ll0 *= x;
                    } else {
                        prod_ll1 *= x;
                    }
                }
            }
            if WITH_LL {
                if prod_ll0 < 1e-130 {
                    ll += prod_ll0.ln();
                    prod_ll0 = 1.0;
                }
                if prod_ll1 < 1e-130 {
                    ll += prod_ll1.ln();
                    prod_ll1 = 1.0;
                }
            }
            i = end;
        }
        let out_f = &mut f_out[(v - v_start) * k..(v - v_start + 1) * k];
        let ns2 = ns & !1;
        for c in 0..k {
            let fc = f_row[c];
            let rfc = 1.0 - fc;
            let qc = &q_soa[c * stride..c * stride + ns];
            let qac = &mut qa_soa[c * stride..c * stride + ns];
            let mut su0 = 0.0f64;
            let mut su1 = 0.0f64;
            let mut sw0 = 0.0f64;
            let mut sw1 = 0.0f64;
            let mut j = 0usize;
            while j < ns2 {
                let u0 = ub[j];
                let u1 = ub[j + 1];
                let w0 = wb[j];
                let w1 = wb[j + 1];
                su0 += qc[j] * u0;
                su1 += qc[j + 1] * u1;
                sw0 += qc[j] * w0;
                sw1 += qc[j + 1] * w1;
                qac[j] += fc * u0 + rfc * w0;
                qac[j + 1] += fc * u1 + rfc * w1;
                j += 2;
            }
            if ns2 < ns {
                let u0 = ub[ns2];
                let w0 = wb[ns2];
                su0 += qc[ns2] * u0;
                sw0 += qc[ns2] * w0;
                qac[ns2] += fc * u0 + rfc * w0;
            }
            let num = fc * (su0 + su1);
            let den = num + rfc * (sw0 + sw1);
            out_f[c] = if den > 0.0 { clamp_f(num / den) } else { fc };
        }
    }
    if WITH_LL {
        ll += prod_ll0.ln() + prod_ll1.ln();
    }
    ll
}

/// # Safety
/// Caller must ensure `row..row + 4` is readable and valid for `i8` loads.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn load_g4_f64x2(
    row: *const i8,
) -> (
    std::arch::aarch64::float64x2_t,
    std::arch::aarch64::float64x2_t,
) {
    use std::arch::aarch64::*;
    // SAFETY: caller ensures `row..row+4` is in bounds.
    unsafe {
        let g0 = vsetq_lane_f64(f64::from(*row.add(1)), vdupq_n_f64(f64::from(*row)), 1);
        let g1 = vsetq_lane_f64(
            f64::from(*row.add(3)),
            vdupq_n_f64(f64::from(*row.add(2))),
            1,
        );
        (g0, g1)
    }
}

/// # Safety
/// Requires NEON support (always available on `aarch64`).
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn ll_step_f64x2(
    vg: std::arch::aarch64::float64x2_t,
    p: std::arch::aarch64::float64x2_t,
    r: std::arch::aarch64::float64x2_t,
    v_zero: std::arch::aarch64::float64x2_t,
    v_one: std::arch::aarch64::float64x2_t,
    v_two: std::arch::aarch64::float64x2_t,
) -> std::arch::aarch64::float64x2_t {
    use std::arch::aarch64::*;
    // SAFETY: aarch64 mandates NEON.
    unsafe {
        let valid = vcgeq_f64(vg, v_zero);
        let pos = vcgtq_f64(vg, v_zero);
        let eq2 = vceqq_f64(vg, v_two);
        let t1 = vbslq_f64(pos, p, r);
        let t2 = vbslq_f64(eq2, p, r);
        vbslq_f64(valid, vmulq_f64(t1, t2), v_one)
    }
}

/// # Safety
/// Requires NEON support (always available on `aarch64`).
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn rescale_ll2(
    prod0: &mut std::arch::aarch64::float64x2_t,
    prod1: &mut std::arch::aarch64::float64x2_t,
    v_thresh_vec: std::arch::aarch64::float64x2_t,
    ll: &mut f64,
) {
    use std::arch::aarch64::*;
    // SAFETY: aarch64 mandates NEON.
    unsafe {
        let m0 = vcltq_f64(*prod0, v_thresh_vec);
        let m1 = vcltq_f64(*prod1, v_thresh_vec);
        let mor = vorrq_u64(m0, m1);
        let any = vgetq_lane_u64(mor, 0) | vgetq_lane_u64(mor, 1);
        if any != 0 {
            let p00 = vgetq_lane_f64(*prod0, 0);
            let p01 = vgetq_lane_f64(*prod0, 1);
            let p10 = vgetq_lane_f64(*prod1, 0);
            let p11 = vgetq_lane_f64(*prod1, 1);
            if p00 < 1e-130 {
                *ll += p00.ln();
                *prod0 = vsetq_lane_f64(1.0, *prod0, 0);
            }
            if p01 < 1e-130 {
                *ll += p01.ln();
                *prod0 = vsetq_lane_f64(1.0, *prod0, 1);
            }
            if p10 < 1e-130 {
                *ll += p10.ln();
                *prod1 = vsetq_lane_f64(1.0, *prod1, 0);
            }
            if p11 < 1e-130 {
                *ll += p11.ln();
                *prod1 = vsetq_lane_f64(1.0, *prod1, 1);
            }
        }
    }
}

/// Evolved ARM64 NEON 1-pass EM worker for small `K` (`2..=4`): keeps `su`/`sw`/`vfc`/`vrf`
/// in registers, uses direct `vdivq_f64`, 2-FMA `qa` update, and exact batched log-product LL.
#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
fn em_neon_1p_k<const K: usize, const WITH_LL: bool>(
    dosages: &[i8],
    v_start: usize,
    v_end: usize,
    ns: usize,
    f: &[f64],
    q_soa: &[f64],
    stride: usize,
    qa_soa: &mut [f64],
    f_out: &mut [f64],
) -> f64 {
    use std::arch::aarch64::*;
    let mut ll = 0.0f64;
    // SAFETY: `q_soa` and `qa_soa` have length `>= K * stride` with `stride >= ns`,
    // and `dosages` has length `>= v_end * ns`.
    unsafe {
        let v_min = vdupq_n_f64(ADMIX_EPS);
        let v_max = vdupq_n_f64(1.0 - ADMIX_EPS);
        let v_one = vdupq_n_f64(1.0);
        let v_two = vdupq_n_f64(2.0);
        let v_zero = vdupq_n_f64(0.0);
        let v_thresh_vec = vdupq_n_f64(1e-130);
        let mut prod0 = v_one;
        let mut prod1 = v_one;
        let mut ll_cnt = 0usize;

        let ns4 = ns & !3;
        let q_ptr = q_soa.as_ptr();
        let qa_ptr = qa_soa.as_mut_ptr();

        for v in v_start..v_end {
            let row = dosages.as_ptr().add(v * ns);
            let f_row = &f[v * K..(v + 1) * K];
            let mut fc = [0.0f64; K];
            let mut rf = [0.0f64; K];
            let mut vfc = [v_zero; K];
            let mut vrf = [v_zero; K];
            let mut su0 = [v_zero; K];
            let mut su1 = [v_zero; K];
            let mut sw0 = [v_zero; K];
            let mut sw1 = [v_zero; K];
            for c in 0..K {
                fc[c] = f_row[c];
                rf[c] = 1.0 - f_row[c];
                vfc[c] = vdupq_n_f64(fc[c]);
                vrf[c] = vdupq_n_f64(rf[c]);
            }

            let mut i = 0usize;
            while i < ns4 {
                let mut p0 = vmulq_f64(vld1q_f64(q_ptr.add(i)), vfc[0]);
                let mut p1 = vmulq_f64(vld1q_f64(q_ptr.add(i + 2)), vfc[0]);
                for (c, &vfc_c) in vfc.iter().enumerate().skip(1) {
                    let qc = q_ptr.add(c * stride + i);
                    p0 = vfmaq_f64(p0, vld1q_f64(qc), vfc_c);
                    p1 = vfmaq_f64(p1, vld1q_f64(qc.add(2)), vfc_c);
                }
                p0 = vminq_f64(vmaxq_f64(p0, v_min), v_max);
                p1 = vminq_f64(vmaxq_f64(p1, v_min), v_max);
                let r0 = vsubq_f64(v_one, p0);
                let r1 = vsubq_f64(v_one, p1);

                let (vg0, vg1) = load_g4_f64x2(row.add(i));
                let valid0 = vcgeq_f64(vg0, v_zero);
                let valid1 = vcgeq_f64(vg1, v_zero);
                let ga0 = vbslq_f64(valid0, vg0, v_zero);
                let ga1 = vbslq_f64(valid1, vg1, v_zero);
                let gr0 = vbslq_f64(valid0, vsubq_f64(v_two, vg0), v_zero);
                let gr1 = vbslq_f64(valid1, vsubq_f64(v_two, vg1), v_zero);

                let u0 = vdivq_f64(ga0, p0);
                let u1 = vdivq_f64(ga1, p1);
                let w0 = vdivq_f64(gr0, r0);
                let w1 = vdivq_f64(gr1, r1);

                if WITH_LL {
                    prod0 = vmulq_f64(prod0, ll_step_f64x2(vg0, p0, r0, v_zero, v_one, v_two));
                    prod1 = vmulq_f64(prod1, ll_step_f64x2(vg1, p1, r1, v_zero, v_one, v_two));
                    ll_cnt += 1;
                    if ll_cnt == 16 {
                        rescale_ll2(&mut prod0, &mut prod1, v_thresh_vec, &mut ll);
                        ll_cnt = 0;
                    }
                }

                for c in 0..K {
                    let off = c * stride + i;
                    let q0_v = vld1q_f64(q_ptr.add(off));
                    let q1_v = vld1q_f64(q_ptr.add(off + 2));
                    su0[c] = vfmaq_f64(su0[c], q0_v, u0);
                    su1[c] = vfmaq_f64(su1[c], q1_v, u1);
                    sw0[c] = vfmaq_f64(sw0[c], q0_v, w0);
                    sw1[c] = vfmaq_f64(sw1[c], q1_v, w1);
                    let qa0_v = vld1q_f64(qa_ptr.add(off));
                    let qa1_v = vld1q_f64(qa_ptr.add(off + 2));
                    vst1q_f64(
                        qa_ptr.add(off),
                        vfmaq_f64(vfmaq_f64(qa0_v, vfc[c], u0), vrf[c], w0),
                    );
                    vst1q_f64(
                        qa_ptr.add(off + 2),
                        vfmaq_f64(vfmaq_f64(qa1_v, vfc[c], u1), vrf[c], w1),
                    );
                }
                i += 4;
            }
            let mut s_u = [0.0f64; K];
            let mut s_w = [0.0f64; K];
            for c in 0..K {
                s_u[c] = vaddvq_f64(vaddq_f64(su0[c], su1[c]));
                s_w[c] = vaddvq_f64(vaddq_f64(sw0[c], sw1[c]));
            }
            while i < ns {
                let g_raw = *row.add(i);
                let mut p = *q_ptr.add(i) * fc[0];
                for (c, &fc_c) in fc.iter().enumerate().skip(1) {
                    p += *q_ptr.add(c * stride + i) * fc_c;
                }
                let p = clamp_f(p);
                let r = 1.0 - p;
                let (ga, gr) = g_alt_ref(g_raw);
                let u = ga / p;
                let w = gr / r;
                if WITH_LL {
                    let lane = vgetq_lane_f64(prod0, 0) * ll_factor(g_raw, p, r);
                    if lane < 1e-130 {
                        ll += lane.ln();
                        prod0 = vsetq_lane_f64(1.0, prod0, 0);
                    } else {
                        prod0 = vsetq_lane_f64(lane, prod0, 0);
                    }
                }
                for c in 0..K {
                    let off = c * stride + i;
                    let qv = *q_ptr.add(off);
                    s_u[c] += qv * u;
                    s_w[c] += qv * w;
                    *qa_ptr.add(off) += fc[c] * u + rf[c] * w;
                }
                i += 1;
            }
            let out_f = &mut f_out[(v - v_start) * K..(v - v_start + 1) * K];
            for c in 0..K {
                let num = fc[c] * s_u[c];
                let den = num + rf[c] * s_w[c];
                out_f[c] = if den > 0.0 { clamp_f(num / den) } else { fc[c] };
            }
        }
        if WITH_LL {
            ll += vgetq_lane_f64(prod0, 0).ln()
                + vgetq_lane_f64(prod0, 1).ln()
                + vgetq_lane_f64(prod1, 0).ln()
                + vgetq_lane_f64(prod1, 1).ln();
        }
    }
    ll
}

/// Evolved ARM64 NEON 3-pass + 2-component fused EM worker for `K = 5..=8`.
#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
fn em_neon_3p_k<const K: usize, const WITH_LL: bool>(
    dosages: &[i8],
    v_start: usize,
    v_end: usize,
    ns: usize,
    f: &[f64],
    q_soa: &[f64],
    stride: usize,
    qa_soa: &mut [f64],
    f_out: &mut [f64],
    u_buf: &mut [f64],
    w_buf: &mut [f64],
) -> f64 {
    use std::arch::aarch64::*;
    let mut ll = 0.0f64;
    // SAFETY: `q_soa`/`qa_soa` have length `>= K * stride`, `u_buf`/`w_buf` >= `stride >= ns`.
    unsafe {
        let v_min = vdupq_n_f64(ADMIX_EPS);
        let v_max = vdupq_n_f64(1.0 - ADMIX_EPS);
        let v_one = vdupq_n_f64(1.0);
        let v_two = vdupq_n_f64(2.0);
        let v_zero = vdupq_n_f64(0.0);
        let v_thresh_vec = vdupq_n_f64(1e-130);
        let mut prod0 = v_one;
        let mut prod1 = v_one;
        let mut ll_cnt = 0usize;

        let ns4 = ns & !3;
        let u_ptr = u_buf.as_mut_ptr();
        let w_ptr = w_buf.as_mut_ptr();
        let q_ptr = q_soa.as_ptr();
        let qa_ptr = qa_soa.as_mut_ptr();

        for v in v_start..v_end {
            let row = dosages.as_ptr().add(v * ns);
            let f_row = &f[v * K..(v + 1) * K];
            let mut fc = [0.0f64; K];
            let mut rf = [0.0f64; K];
            for c in 0..K {
                fc[c] = f_row[c];
                rf[c] = 1.0 - f_row[c];
            }

            let mut i = 0usize;
            while i < ns4 {
                let vf0 = vdupq_n_f64(fc[0]);
                let mut p0 = vmulq_f64(vld1q_f64(q_ptr.add(i)), vf0);
                let mut p1 = vmulq_f64(vld1q_f64(q_ptr.add(i + 2)), vf0);
                for (c, &fc_c) in fc.iter().enumerate().skip(1) {
                    let vfc = vdupq_n_f64(fc_c);
                    let qc = q_ptr.add(c * stride + i);
                    p0 = vfmaq_f64(p0, vld1q_f64(qc), vfc);
                    p1 = vfmaq_f64(p1, vld1q_f64(qc.add(2)), vfc);
                }
                vst1q_f64(u_ptr.add(i), p0);
                vst1q_f64(u_ptr.add(i + 2), p1);
                i += 4;
            }
            while i < ns {
                let mut p = *q_ptr.add(i) * fc[0];
                for (c, &fc_c) in fc.iter().enumerate().skip(1) {
                    p += *q_ptr.add(c * stride + i) * fc_c;
                }
                *u_ptr.add(i) = p;
                i += 1;
            }

            let mut i = 0usize;
            while i < ns4 {
                let p0 = vminq_f64(vmaxq_f64(vld1q_f64(u_ptr.add(i)), v_min), v_max);
                let p1 = vminq_f64(vmaxq_f64(vld1q_f64(u_ptr.add(i + 2)), v_min), v_max);
                let r0 = vsubq_f64(v_one, p0);
                let r1 = vsubq_f64(v_one, p1);
                let (vg0, vg1) = load_g4_f64x2(row.add(i));
                let valid0 = vcgeq_f64(vg0, v_zero);
                let valid1 = vcgeq_f64(vg1, v_zero);
                let ga0 = vbslq_f64(valid0, vg0, v_zero);
                let ga1 = vbslq_f64(valid1, vg1, v_zero);
                let gr0 = vbslq_f64(valid0, vsubq_f64(v_two, vg0), v_zero);
                let gr1 = vbslq_f64(valid1, vsubq_f64(v_two, vg1), v_zero);
                vst1q_f64(u_ptr.add(i), vdivq_f64(ga0, p0));
                vst1q_f64(u_ptr.add(i + 2), vdivq_f64(ga1, p1));
                vst1q_f64(w_ptr.add(i), vdivq_f64(gr0, r0));
                vst1q_f64(w_ptr.add(i + 2), vdivq_f64(gr1, r1));
                if WITH_LL {
                    prod0 = vmulq_f64(prod0, ll_step_f64x2(vg0, p0, r0, v_zero, v_one, v_two));
                    prod1 = vmulq_f64(prod1, ll_step_f64x2(vg1, p1, r1, v_zero, v_one, v_two));
                    ll_cnt += 1;
                    if ll_cnt == 16 {
                        rescale_ll2(&mut prod0, &mut prod1, v_thresh_vec, &mut ll);
                        ll_cnt = 0;
                    }
                }
                i += 4;
            }
            while i < ns {
                let g_raw = *row.add(i);
                let p = clamp_f(*u_ptr.add(i));
                let r = 1.0 - p;
                let (ga, gr) = g_alt_ref(g_raw);
                *u_ptr.add(i) = ga / p;
                *w_ptr.add(i) = gr / r;
                if WITH_LL {
                    let lane = vgetq_lane_f64(prod0, 0) * ll_factor(g_raw, p, r);
                    if lane < 1e-130 {
                        ll += lane.ln();
                        prod0 = vsetq_lane_f64(1.0, prod0, 0);
                    } else {
                        prod0 = vsetq_lane_f64(lane, prod0, 0);
                    }
                }
                i += 1;
            }

            let out_f = &mut f_out[(v - v_start) * K..(v - v_start + 1) * K];
            let mut c = 0usize;
            while c + 1 < K {
                let vf0 = vdupq_n_f64(fc[c]);
                let vr0 = vdupq_n_f64(rf[c]);
                let vf1 = vdupq_n_f64(fc[c + 1]);
                let vr1 = vdupq_n_f64(rf[c + 1]);
                let q0 = q_ptr.add(c * stride);
                let qa0 = qa_ptr.add(c * stride);
                let q1 = q_ptr.add((c + 1) * stride);
                let qa1 = qa_ptr.add((c + 1) * stride);
                let (mut su0a, mut su0b, mut sw0a, mut sw0b) = (v_zero, v_zero, v_zero, v_zero);
                let (mut su1a, mut su1b, mut sw1a, mut sw1b) = (v_zero, v_zero, v_zero, v_zero);
                let mut j = 0usize;
                while j < ns4 {
                    let u_a = vld1q_f64(u_ptr.add(j));
                    let u_b = vld1q_f64(u_ptr.add(j + 2));
                    let w_a = vld1q_f64(w_ptr.add(j));
                    let w_b = vld1q_f64(w_ptr.add(j + 2));
                    let q0_a = vld1q_f64(q0.add(j));
                    let q0_b = vld1q_f64(q0.add(j + 2));
                    su0a = vfmaq_f64(su0a, q0_a, u_a);
                    su0b = vfmaq_f64(su0b, q0_b, u_b);
                    sw0a = vfmaq_f64(sw0a, q0_a, w_a);
                    sw0b = vfmaq_f64(sw0b, q0_b, w_b);
                    vst1q_f64(
                        qa0.add(j),
                        vfmaq_f64(vfmaq_f64(vld1q_f64(qa0.add(j)), vf0, u_a), vr0, w_a),
                    );
                    vst1q_f64(
                        qa0.add(j + 2),
                        vfmaq_f64(vfmaq_f64(vld1q_f64(qa0.add(j + 2)), vf0, u_b), vr0, w_b),
                    );
                    let q1_a = vld1q_f64(q1.add(j));
                    let q1_b = vld1q_f64(q1.add(j + 2));
                    su1a = vfmaq_f64(su1a, q1_a, u_a);
                    su1b = vfmaq_f64(su1b, q1_b, u_b);
                    sw1a = vfmaq_f64(sw1a, q1_a, w_a);
                    sw1b = vfmaq_f64(sw1b, q1_b, w_b);
                    vst1q_f64(
                        qa1.add(j),
                        vfmaq_f64(vfmaq_f64(vld1q_f64(qa1.add(j)), vf1, u_a), vr1, w_a),
                    );
                    vst1q_f64(
                        qa1.add(j + 2),
                        vfmaq_f64(vfmaq_f64(vld1q_f64(qa1.add(j + 2)), vf1, u_b), vr1, w_b),
                    );
                    j += 4;
                }
                let mut su0 = vaddvq_f64(vaddq_f64(su0a, su0b));
                let mut sw0 = vaddvq_f64(vaddq_f64(sw0a, sw0b));
                let mut su1 = vaddvq_f64(vaddq_f64(su1a, su1b));
                let mut sw1 = vaddvq_f64(vaddq_f64(sw1a, sw1b));
                while j < ns {
                    let u = *u_ptr.add(j);
                    let w = *w_ptr.add(j);
                    let v0 = *q0.add(j);
                    let v1 = *q1.add(j);
                    su0 += v0 * u;
                    sw0 += v0 * w;
                    su1 += v1 * u;
                    sw1 += v1 * w;
                    *qa0.add(j) += fc[c] * u + rf[c] * w;
                    *qa1.add(j) += fc[c + 1] * u + rf[c + 1] * w;
                    j += 1;
                }
                let num0 = fc[c] * su0;
                let den0 = num0 + rf[c] * sw0;
                out_f[c] = if den0 > 0.0 {
                    clamp_f(num0 / den0)
                } else {
                    fc[c]
                };
                let num1 = fc[c + 1] * su1;
                let den1 = num1 + rf[c + 1] * sw1;
                out_f[c + 1] = if den1 > 0.0 {
                    clamp_f(num1 / den1)
                } else {
                    fc[c + 1]
                };
                c += 2;
            }
            if c < K {
                let vf0 = vdupq_n_f64(fc[c]);
                let vr0 = vdupq_n_f64(rf[c]);
                let q0 = q_ptr.add(c * stride);
                let qa0 = qa_ptr.add(c * stride);
                let (mut su0a, mut su0b, mut sw0a, mut sw0b) = (v_zero, v_zero, v_zero, v_zero);
                let mut j = 0usize;
                while j < ns4 {
                    let u_a = vld1q_f64(u_ptr.add(j));
                    let u_b = vld1q_f64(u_ptr.add(j + 2));
                    let w_a = vld1q_f64(w_ptr.add(j));
                    let w_b = vld1q_f64(w_ptr.add(j + 2));
                    let q0_a = vld1q_f64(q0.add(j));
                    let q0_b = vld1q_f64(q0.add(j + 2));
                    su0a = vfmaq_f64(su0a, q0_a, u_a);
                    su0b = vfmaq_f64(su0b, q0_b, u_b);
                    sw0a = vfmaq_f64(sw0a, q0_a, w_a);
                    sw0b = vfmaq_f64(sw0b, q0_b, w_b);
                    vst1q_f64(
                        qa0.add(j),
                        vfmaq_f64(vfmaq_f64(vld1q_f64(qa0.add(j)), vf0, u_a), vr0, w_a),
                    );
                    vst1q_f64(
                        qa0.add(j + 2),
                        vfmaq_f64(vfmaq_f64(vld1q_f64(qa0.add(j + 2)), vf0, u_b), vr0, w_b),
                    );
                    j += 4;
                }
                let mut su0 = vaddvq_f64(vaddq_f64(su0a, su0b));
                let mut sw0 = vaddvq_f64(vaddq_f64(sw0a, sw0b));
                while j < ns {
                    let u = *u_ptr.add(j);
                    let w = *w_ptr.add(j);
                    let v0 = *q0.add(j);
                    su0 += v0 * u;
                    sw0 += v0 * w;
                    *qa0.add(j) += fc[c] * u + rf[c] * w;
                    j += 1;
                }
                let num0 = fc[c] * su0;
                let den0 = num0 + rf[c] * sw0;
                out_f[c] = if den0 > 0.0 {
                    clamp_f(num0 / den0)
                } else {
                    fc[c]
                };
            }
        }
        if WITH_LL {
            ll += vgetq_lane_f64(prod0, 0).ln()
                + vgetq_lane_f64(prod0, 1).ln()
                + vgetq_lane_f64(prod1, 0).ln()
                + vgetq_lane_f64(prod1, 1).ln();
        }
    }
    ll
}

/// Four samples per vector. Keep the scalar worker's even/odd reduction chains
/// and separate multiply/add rounding: reassociation or FMA can change SQUAREM acceptance.
#[cfg(target_arch = "x86_64")]
mod avx2 {
    use super::{ADMIX_EPS, clamp_f};
    use std::arch::x86_64::*;

    pub(super) struct Panel<'a> {
        pub dosages: &'a [i8],
        pub ns: usize,
        pub f: &'a [f64],
        pub q: &'a [f64],
        pub stride: usize,
    }

    #[derive(Default)]
    pub(super) struct Output<'a> {
        pub qa: &'a mut [f64],
        pub f: &'a mut [f64],
        pub u: &'a mut [f64],
        pub w: &'a mut [f64],
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn add_pairs(sum: __m128d, x: __m256d) -> __m128d {
        _mm_add_pd(
            _mm_add_pd(sum, _mm256_castpd256_pd128(x)),
            _mm256_extractf128_pd::<1>(x),
        )
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn update(
        q: __m256d,
        qa: __m256d,
        fc: __m256d,
        u: __m256d,
        w: __m256d,
        su: &mut __m128d,
        sw: &mut __m128d,
    ) -> __m256d {
        *su = add_pairs(*su, _mm256_mul_pd(q, u));
        *sw = add_pairs(*sw, _mm256_mul_pd(q, w));
        let rf = _mm256_sub_pd(_mm256_set1_pd(1.0), fc);
        _mm256_add_pd(
            qa,
            _mm256_add_pd(_mm256_mul_pd(fc, u), _mm256_mul_pd(rf, w)),
        )
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn rescale(prod: &mut __m128d, ll: &mut f64) {
        if _mm_movemask_pd(_mm_cmplt_pd(*prod, _mm_set1_pd(1e-130))) != 0 {
            let mut lo = _mm_cvtsd_f64(*prod);
            let mut hi = _mm_cvtsd_f64(_mm_unpackhi_pd(*prod, *prod));
            if lo < 1e-130 {
                *ll += lo.ln();
                lo = 1.0;
            }
            if hi < 1e-130 {
                *ll += hi.ln();
                hi = 1.0;
            }
            *prod = _mm_set_pd(hi, lo);
        }
    }

    // SAFETY: called only after runtime AVX2 detection. Q and the worker buffers
    // are padded to a multiple of eight samples; dosage rows are never padded.
    #[target_feature(enable = "avx2")]
    pub(super) fn run<const EM: bool, const WITH_LL: bool>(
        k: usize,
        panel: Panel<'_>,
        out: Output<'_>,
    ) -> f64 {
        match k {
            2 => kernel::<2, EM, WITH_LL>(panel, out),
            3 => kernel::<3, EM, WITH_LL>(panel, out),
            4 => kernel::<4, EM, WITH_LL>(panel, out),
            5 => kernel::<5, EM, WITH_LL>(panel, out),
            6 => kernel::<6, EM, WITH_LL>(panel, out),
            7 => kernel::<7, EM, WITH_LL>(panel, out),
            8 => kernel::<8, EM, WITH_LL>(panel, out),
            _ => unreachable!(),
        }
    }

    #[target_feature(enable = "avx2")]
    fn kernel<const K: usize, const EM: bool, const WITH_LL: bool>(
        panel: Panel<'_>,
        out: Output<'_>,
    ) -> f64 {
        let Panel {
            dosages,
            ns,
            f,
            q,
            stride,
        } = panel;
        let n = ns.next_multiple_of(4);
        assert!(stride >= n && q.len() / K >= stride);
        if EM {
            assert!(out.qa.len() / K >= stride);
            if K > 4 {
                assert!(out.u.len() >= n && out.w.len() >= n);
            }
        }
        let zero = _mm256_setzero_pd();
        let one = _mm256_set1_pd(1.0);
        let two = _mm256_set1_pd(2.0);
        let mut ll = 0.0;
        let mut prod = _mm_set1_pd(1.0);

        for (v, row) in dosages.chunks_exact(ns).enumerate() {
            let fr = &f[v * K..(v + 1) * K];
            let fc: [_; K] = std::array::from_fn(|c| _mm256_set1_pd(fr[c]));
            let mut su = [_mm_setzero_pd(); K];
            let mut sw = [_mm_setzero_pd(); K];
            // Pad only the final partial vector with missing dosages.
            let (groups, tail) = row.as_chunks::<4>();
            let mut last = [-1; 4];
            last[..tail.len()].copy_from_slice(tail);
            for i in (0..n).step_by(4) {
                let group = groups.get(i / 4).unwrap_or(&last);
                let bytes = i32::from_ne_bytes(group.map(|g| g as u8));
                let g = _mm256_cvtepi32_pd(_mm_cvtepi8_epi32(_mm_cvtsi32_si128(bytes)));
                let valid = _mm256_cmp_pd::<_CMP_GE_OQ>(g, zero);
                // SAFETY: c < K and i + 4 <= n <= stride, checked above.
                let qc: [_; K] = std::array::from_fn(|c| unsafe {
                    _mm256_loadu_pd(q.as_ptr().add(c * stride + i))
                });
                let mut p = _mm256_mul_pd(qc[0], fc[0]);
                for c in 1..K {
                    p = _mm256_add_pd(p, _mm256_mul_pd(qc[c], fc[c]));
                }
                let p = _mm256_min_pd(
                    _mm256_max_pd(p, _mm256_set1_pd(ADMIX_EPS)),
                    _mm256_set1_pd(1.0 - ADMIX_EPS),
                );
                let r = _mm256_sub_pd(one, p);
                if WITH_LL {
                    let a = _mm256_blendv_pd(r, p, _mm256_cmp_pd::<_CMP_GT_OQ>(g, zero));
                    let b = _mm256_blendv_pd(r, p, _mm256_cmp_pd::<_CMP_EQ_OQ>(g, two));
                    let x = _mm256_blendv_pd(one, _mm256_mul_pd(a, b), valid);
                    prod = _mm_mul_pd(prod, _mm256_castpd256_pd128(x));
                    prod = _mm_mul_pd(prod, _mm256_extractf128_pd::<1>(x));
                    if (i + 4) % 32 == 0 || i + 4 == n {
                        rescale(&mut prod, &mut ll);
                    }
                }
                if EM {
                    let u = _mm256_div_pd(_mm256_and_pd(valid, g), p);
                    let w = _mm256_div_pd(_mm256_and_pd(valid, _mm256_sub_pd(two, g)), r);
                    if K <= 4 {
                        for c in 0..K {
                            // SAFETY: qa has K padded rows, each at least i + 4 long.
                            unsafe {
                                let dst = out.qa.as_mut_ptr().add(c * stride + i);
                                let qa = update(
                                    qc[c],
                                    _mm256_loadu_pd(dst),
                                    fc[c],
                                    u,
                                    w,
                                    &mut su[c],
                                    &mut sw[c],
                                );
                                _mm256_storeu_pd(dst, qa);
                            }
                        }
                    } else {
                        // SAFETY: both temporary buffers have at least n entries.
                        unsafe {
                            _mm256_storeu_pd(out.u.as_mut_ptr().add(i), u);
                            _mm256_storeu_pd(out.w.as_mut_ptr().add(i), w);
                        }
                    }
                }
            }
            if EM {
                for c in 0..K {
                    // For larger K, accumulate one ancestry at a time to avoid
                    // spilling two running sums per component in the hot loop.
                    if K > 4 {
                        for i in (0..n).step_by(4) {
                            let off = c * stride + i;
                            // SAFETY: i + 4 <= n and off + 4 <= K * stride.
                            unsafe {
                                let dst = out.qa.as_mut_ptr().add(off);
                                let qa = update(
                                    _mm256_loadu_pd(q.as_ptr().add(off)),
                                    _mm256_loadu_pd(dst),
                                    fc[c],
                                    _mm256_loadu_pd(out.u.as_ptr().add(i)),
                                    _mm256_loadu_pd(out.w.as_ptr().add(i)),
                                    &mut su[c],
                                    &mut sw[c],
                                );
                                _mm256_storeu_pd(dst, qa);
                            }
                        }
                    }
                    let sums = _mm_hadd_pd(su[c], sw[c]);
                    let num = fr[c] * _mm_cvtsd_f64(sums);
                    let den = num + (1.0 - fr[c]) * _mm_cvtsd_f64(_mm_unpackhi_pd(sums, sums));
                    out.f[v * K + c] = if den > 0.0 { clamp_f(num / den) } else { fr[c] };
                }
            }
        }
        if WITH_LL {
            let a = _mm_cvtsd_f64(prod).ln();
            let b = _mm_cvtsd_f64(_mm_unpackhi_pd(prod, prod)).ln();
            // Match the distinct final additions in em_worker_safe and eval_ll_safe_range.
            ll = if EM { ll + (a + b) } else { ll + a + b };
        }
        ll
    }
}

#[allow(clippy::too_many_arguments)]
fn em_worker_dispatch<const WITH_LL: bool>(
    dosages: &[i8],
    v0: usize,
    v1: usize,
    ns: usize,
    k: usize,
    f: &[f64],
    q_soa: &[f64],
    stride: usize,
    qa_soa: &mut [f64],
    f_out: &mut [f64],
    u_buf: &mut [f64],
    w_buf: &mut [f64],
) -> f64 {
    #[cfg(target_arch = "x86_64")]
    if (2..=8).contains(&k) && is_x86_feature_detected!("avx2") {
        let panel = avx2::Panel {
            dosages: &dosages[v0 * ns..v1 * ns],
            ns,
            f: &f[v0 * k..v1 * k],
            q: q_soa,
            stride,
        };
        // SAFETY: AVX2 was detected above.
        return unsafe {
            avx2::run::<true, WITH_LL>(
                k,
                panel,
                avx2::Output {
                    qa: qa_soa,
                    f: f_out,
                    u: u_buf,
                    w: w_buf,
                },
            )
        };
    }
    #[cfg(target_arch = "aarch64")]
    {
        macro_rules! d1 {
            ($K:expr) => {
                em_neon_1p_k::<$K, WITH_LL>(dosages, v0, v1, ns, f, q_soa, stride, qa_soa, f_out)
            };
        }
        macro_rules! d3 {
            ($K:expr) => {
                em_neon_3p_k::<$K, WITH_LL>(
                    dosages, v0, v1, ns, f, q_soa, stride, qa_soa, f_out, u_buf, w_buf,
                )
            };
        }
        match k {
            2 => d1!(2),
            3 => d1!(3),
            4 => d1!(4),
            5 => d3!(5),
            6 => d3!(6),
            7 => d3!(7),
            8 => d3!(8),
            _ => em_worker_safe::<WITH_LL>(
                dosages, v0, v1, ns, k, f, q_soa, stride, qa_soa, f_out, u_buf, w_buf,
            ),
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    em_worker_safe::<WITH_LL>(
        dosages, v0, v1, ns, k, f, q_soa, stride, qa_soa, f_out, u_buf, w_buf,
    )
}

/// Compute one exact ADMIXTURE EM step into preallocated `(q_out, f_out)`, optionally
/// computing the log-likelihood at the *input* `(q, f)`.
#[allow(clippy::too_many_arguments)]
fn em_step_into<const WITH_LL: bool>(
    dosages: &[i8],
    n_variants: usize,
    n_samples: usize,
    k: usize,
    q: &[f64],
    f: &[f64],
    q_out: &mut [f64],
    f_out: &mut [f64],
    sc: &mut AdmixScratch,
) -> f64 {
    sc.transpose_q(q, n_samples, k);
    let stride = sc.ns_pad;
    debug_assert_eq!(f_out.len(), n_variants * k);

    let q_soa = &sc.q_soa;
    let run = |v_start: usize, f_chunk: &mut [f64], worker: &mut WorkerScratch| {
        worker.qa_soa.fill(0.0);
        em_worker_dispatch::<WITH_LL>(
            dosages,
            v_start,
            v_start + f_chunk.len() / k,
            n_samples,
            k,
            f,
            q_soa,
            stride,
            &mut worker.qa_soa,
            f_chunk,
            &mut worker.u_buf,
            &mut worker.w_buf,
        )
    };

    #[cfg(feature = "parallel")]
    if sc.workers.len() > 1 {
        use rayon::prelude::*;
        let chunk_v = sc.chunk_v;
        let (qa_tot, ll_tot) = f_out
            .par_chunks_mut(chunk_v * k)
            .zip(sc.workers.par_iter_mut())
            .enumerate()
            .map(|(ci, (f_chunk, worker))| {
                let ll = run(ci * chunk_v, f_chunk, worker);
                (&mut worker.qa_soa, ll)
            })
            .reduce_with(|(qa, la), (qb, lb)| {
                for (dst, src) in qa.iter_mut().zip(qb) {
                    *dst += *src;
                }
                (qa, la + lb)
            })
            .unwrap();
        normalize_q_from_soa(q, qa_tot, stride, n_samples, k, q_out);
        return ll_tot;
    }
    let worker = &mut sc.workers[0];
    let ll = run(0, f_out, worker);
    normalize_q_from_soa(q, &worker.qa_soa, stride, n_samples, k, q_out);
    ll
}

#[cfg(target_arch = "aarch64")]
fn eval_ll_neon_k<const K: usize>(
    dosages: &[i8],
    v_start: usize,
    v_end: usize,
    ns: usize,
    f: &[f64],
    q_soa: &[f64],
    stride: usize,
) -> f64 {
    use std::arch::aarch64::*;
    let mut ll = 0.0f64;
    // SAFETY: `q_soa` has length `>= K * stride` (`stride >= ns`), `dosages` >= `v_end * ns`.
    unsafe {
        let v_min = vdupq_n_f64(ADMIX_EPS);
        let v_max = vdupq_n_f64(1.0 - ADMIX_EPS);
        let v_one = vdupq_n_f64(1.0);
        let v_two = vdupq_n_f64(2.0);
        let v_zero = vdupq_n_f64(0.0);
        let v_thresh_vec = vdupq_n_f64(1e-130);
        let mut prod0 = v_one;
        let mut prod1 = v_one;
        let mut ll_cnt = 0usize;
        let ns4 = ns & !3;
        let q_ptr = q_soa.as_ptr();

        for v in v_start..v_end {
            let row = dosages.as_ptr().add(v * ns);
            let f_row = &f[v * K..(v + 1) * K];
            let mut fc = [0.0f64; K];
            let mut vfc = [v_zero; K];
            for c in 0..K {
                fc[c] = f_row[c];
                vfc[c] = vdupq_n_f64(fc[c]);
            }
            let mut i = 0usize;
            while i < ns4 {
                let mut p0 = vmulq_f64(vld1q_f64(q_ptr.add(i)), vfc[0]);
                let mut p1 = vmulq_f64(vld1q_f64(q_ptr.add(i + 2)), vfc[0]);
                for (c, &vfc_c) in vfc.iter().enumerate().skip(1) {
                    let qc = q_ptr.add(c * stride + i);
                    p0 = vfmaq_f64(p0, vld1q_f64(qc), vfc_c);
                    p1 = vfmaq_f64(p1, vld1q_f64(qc.add(2)), vfc_c);
                }
                p0 = vminq_f64(vmaxq_f64(p0, v_min), v_max);
                p1 = vminq_f64(vmaxq_f64(p1, v_min), v_max);
                let r0 = vsubq_f64(v_one, p0);
                let r1 = vsubq_f64(v_one, p1);
                let (vg0, vg1) = load_g4_f64x2(row.add(i));
                prod0 = vmulq_f64(prod0, ll_step_f64x2(vg0, p0, r0, v_zero, v_one, v_two));
                prod1 = vmulq_f64(prod1, ll_step_f64x2(vg1, p1, r1, v_zero, v_one, v_two));
                ll_cnt += 1;
                if ll_cnt == 16 {
                    rescale_ll2(&mut prod0, &mut prod1, v_thresh_vec, &mut ll);
                    ll_cnt = 0;
                }
                i += 4;
            }
            while i < ns {
                let g_raw = *row.add(i);
                let mut p = *q_ptr.add(i) * fc[0];
                for (c, &fc_c) in fc.iter().enumerate().skip(1) {
                    p += *q_ptr.add(c * stride + i) * fc_c;
                }
                let p = clamp_f(p);
                let lane = vgetq_lane_f64(prod0, 0) * ll_factor(g_raw, p, 1.0 - p);
                if lane < 1e-130 {
                    ll += lane.ln();
                    prod0 = vsetq_lane_f64(1.0, prod0, 0);
                } else {
                    prod0 = vsetq_lane_f64(lane, prod0, 0);
                }
                i += 1;
            }
        }
        ll += vgetq_lane_f64(prod0, 0).ln()
            + vgetq_lane_f64(prod0, 1).ln()
            + vgetq_lane_f64(prod1, 0).ln()
            + vgetq_lane_f64(prod1, 1).ln();
    }
    ll
}

fn eval_ll_safe_range(
    dosages: &[i8],
    v_start: usize,
    v_end: usize,
    ns: usize,
    k: usize,
    q: &[f64],
    f: &[f64],
) -> f64 {
    let mut ll = 0.0f64;
    let mut prod0 = 1.0f64;
    let mut prod1 = 1.0f64;
    for v in v_start..v_end {
        let row = &dosages[v * ns..(v + 1) * ns];
        let f_row = &f[v * k..(v + 1) * k];
        let mut i = 0usize;
        while i < ns {
            let end = (i + 32).min(ns);
            for (j, &g_raw) in row[i..end].iter().enumerate() {
                if g_raw < 0 {
                    continue;
                }
                let si = i + j;
                let q_row = &q[si * k..(si + 1) * k];
                let mut p_ij = 0.0f64;
                for c in 0..k {
                    p_ij += q_row[c] * f_row[c];
                }
                let p = clamp_f(p_ij);
                let x = ll_factor(g_raw, p, 1.0 - p);
                if (si & 1) == 0 {
                    prod0 *= x;
                } else {
                    prod1 *= x;
                }
            }
            if prod0 < 1e-130 {
                ll += prod0.ln();
                prod0 = 1.0;
            }
            if prod1 < 1e-130 {
                ll += prod1.ln();
                prod1 = 1.0;
            }
            i = end;
        }
    }
    ll + prod0.ln() + prod1.ln()
}

#[allow(clippy::too_many_arguments)]
fn eval_ll_range(
    dosages: &[i8],
    v0: usize,
    v1: usize,
    ns: usize,
    k: usize,
    q: &[f64],
    f: &[f64],
    q_soa: &[f64],
    stride: usize,
) -> f64 {
    #[cfg(target_arch = "x86_64")]
    if (2..=8).contains(&k) && is_x86_feature_detected!("avx2") {
        let panel = avx2::Panel {
            dosages: &dosages[v0 * ns..v1 * ns],
            ns,
            f: &f[v0 * k..v1 * k],
            q: q_soa,
            stride,
        };
        // SAFETY: AVX2 was detected above.
        return unsafe { avx2::run::<false, true>(k, panel, avx2::Output::default()) };
    }
    #[cfg(target_arch = "aarch64")]
    {
        match k {
            2 => eval_ll_neon_k::<2>(dosages, v0, v1, ns, f, q_soa, stride),
            3 => eval_ll_neon_k::<3>(dosages, v0, v1, ns, f, q_soa, stride),
            4 => eval_ll_neon_k::<4>(dosages, v0, v1, ns, f, q_soa, stride),
            5 => eval_ll_neon_k::<5>(dosages, v0, v1, ns, f, q_soa, stride),
            6 => eval_ll_neon_k::<6>(dosages, v0, v1, ns, f, q_soa, stride),
            7 => eval_ll_neon_k::<7>(dosages, v0, v1, ns, f, q_soa, stride),
            8 => eval_ll_neon_k::<8>(dosages, v0, v1, ns, f, q_soa, stride),
            _ => eval_ll_safe_range(dosages, v0, v1, ns, k, q, f),
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let _ = (q_soa, stride);
        eval_ll_safe_range(dosages, v0, v1, ns, k, q, f)
    }
}

fn eval_ll(
    dosages: &[i8],
    n_variants: usize,
    n_samples: usize,
    k: usize,
    q: &[f64],
    f: &[f64],
    sc: &mut AdmixScratch,
) -> f64 {
    sc.transpose_q(q, n_samples, k);
    let stride = sc.ns_pad;
    let q_soa = &sc.q_soa;
    #[cfg(feature = "parallel")]
    if sc.workers.len() > 1 {
        use rayon::prelude::*;
        let chunk = sc.chunk_v;
        return (0..n_variants.div_ceil(chunk))
            .into_par_iter()
            .map(|c| {
                let s = c * chunk;
                let e = (s + chunk).min(n_variants);
                eval_ll_range(dosages, s, e, n_samples, k, q, f, q_soa, stride)
            })
            .sum();
    }
    eval_ll_range(dosages, 0, n_variants, n_samples, k, q, f, q_soa, stride)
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
    let nk_v = n_variants
        .checked_mul(k)
        .ok_or("admixture_em F matrix shape overflow")?;

    let mut seed = options.seed ^ 0x9e37_79b9_7f4a_7c15;
    let mut q = vec![0.0f64; nk_s];
    for x in &mut q {
        *x = 0.05 + next_uniform(&mut seed);
    }
    project_simplex_rows(&mut q, k);

    let mut f = vec![0.0f64; nk_v];
    for x in &mut f {
        *x = clamp_f(next_uniform(&mut seed));
    }

    let mut sc = AdmixScratch::new(n_variants, n_samples, k);
    if options.max_iter == 0 {
        let ll0 = eval_ll(dosages, n_variants, n_samples, k, &q, &f, &mut sc);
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
    let pb = crate::progress::Task::bar(
        options.max_iter as u64,
        format!("admixture_em (K={k})"),
        "iters",
    );

    if options.accelerate && k > 1 {
        let mut q1 = vec![0.0f64; nk_s];
        let mut f1 = vec![0.0f64; nk_v];
        let mut q2 = vec![0.0f64; nk_s];
        let mut f2 = vec![0.0f64; nk_v];
        let mut qp = vec![0.0f64; nk_s];
        let mut fp = vec![0.0f64; nk_v];
        let mut q3 = vec![0.0f64; nk_s];
        let mut f3 = vec![0.0f64; nk_v];

        for iter in 0..options.max_iter {
            iters = iter + 1;
            let ll0 = if iter == 0 {
                em_step_into::<true>(
                    dosages, n_variants, n_samples, k, &q, &f, &mut q1, &mut f1, &mut sc,
                )
            } else {
                em_step_into::<false>(
                    dosages, n_variants, n_samples, k, &q, &f, &mut q1, &mut f1, &mut sc,
                );
                final_ll
            };
            em_step_into::<false>(
                dosages, n_variants, n_samples, k, &q1, &f1, &mut q2, &mut f2, &mut sc,
            );
            let ll2 = eval_ll(dosages, n_variants, n_samples, k, &q2, &f2, &mut sc);
            // SQUAREM-1 step: alpha = -clamp(||r|| / ||v||, 1, 50).
            let mut r_sq = 0.0f64;
            let mut v_sq = 0.0f64;
            for i in 0..nk_s {
                let r = q1[i] - q[i];
                let v = (q2[i] - q1[i]) - r;
                r_sq += r * r;
                v_sq += v * v;
            }
            for i in 0..nk_v {
                let r = f1[i] - f[i];
                let v = (f2[i] - f1[i]) - r;
                r_sq += r * r;
                v_sq += v * v;
            }
            let mut accepted = false;
            if v_sq > 1e-24 && r_sq > 0.0 {
                let alpha = -(r_sq.sqrt() / v_sq.sqrt()).clamp(1.0, 50.0);
                let a2 = alpha * alpha;
                let neg2a = -2.0 * alpha;
                for i in 0..nk_s {
                    let r = q1[i] - q[i];
                    let v = (q2[i] - q1[i]) - r;
                    qp[i] = q[i] + neg2a * r + a2 * v;
                }
                project_simplex_rows(&mut qp, k);
                for i in 0..nk_v {
                    let r = f1[i] - f[i];
                    let v = (f2[i] - f1[i]) - r;
                    fp[i] = clamp_f(f[i] + neg2a * r + a2 * v);
                }
                // Stabilisation EM step from extrapolated point (no pre-rejection on `ll_p` vs `ll1`).
                em_step_into::<false>(
                    dosages, n_variants, n_samples, k, &qp, &fp, &mut q3, &mut f3, &mut sc,
                );
                let ll3 = eval_ll(dosages, n_variants, n_samples, k, &q3, &f3, &mut sc);
                if ll3.is_finite() && ll3 >= ll2 {
                    std::mem::swap(&mut q, &mut q3);
                    std::mem::swap(&mut f, &mut f3);
                    final_ll = ll3;
                    accepted = true;
                }
            }
            if !accepted {
                std::mem::swap(&mut q, &mut q2);
                std::mem::swap(&mut f, &mut f2);
                final_ll = ll2;
            }
            pb.inc(1);
            if (final_ll - ll0).abs() < options.tol {
                converged = true;
                break;
            }
        }
    } else {
        // Plain EM: evaluate initial LL once, then run at most `max_iter` EM steps.
        let mut qn = vec![0.0f64; nk_s];
        let mut fn_ = vec![0.0f64; nk_v];
        let mut ll_prev = eval_ll(dosages, n_variants, n_samples, k, &q, &f, &mut sc);
        final_ll = ll_prev;
        for iter in 0..options.max_iter {
            iters = iter + 1;
            em_step_into::<false>(
                dosages, n_variants, n_samples, k, &q, &f, &mut qn, &mut fn_, &mut sc,
            );
            std::mem::swap(&mut q, &mut qn);
            std::mem::swap(&mut f, &mut fn_);
            let ll_cur = eval_ll(dosages, n_variants, n_samples, k, &q, &f, &mut sc);
            final_ll = ll_cur;
            pb.inc(1);
            if (ll_cur - ll_prev).abs() < options.tol {
                converged = true;
                break;
            }
            ll_prev = ll_cur;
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

#[cfg(all(test, target_arch = "x86_64"))]
mod tests {
    use super::*;

    #[test]
    fn avx2_matches_scalar_workers() {
        if !is_x86_feature_detected!("avx2") {
            return;
        }
        let nv = 37;
        let mut seed = 19;
        for k in 2..=8 {
            for ns in [1, 2, 3, 4, 31, 32, 33, 63, 64, 65, 310] {
                let mut g: Vec<_> = (0..nv * ns)
                    .map(|_| [-128, -1, 0, 1, 2][(next_uniform(&mut seed) * 5.0) as usize])
                    .collect();
                g[ns..2 * ns].fill(-1);
                g[2 * ns..3 * ns].fill(2);
                let mut q: Vec<_> = (0..ns * k).map(|_| next_uniform(&mut seed)).collect();
                project_simplex_rows(&mut q, k);
                let mut f: Vec<_> = (0..nv * k)
                    .map(|_| clamp_f(next_uniform(&mut seed)))
                    .collect();
                f[2 * k..3 * k].fill(ADMIX_EPS);
                let mut sc = AdmixScratch::new(nv, ns, k);
                sc.transpose_q(&q, ns, k);
                let stride = sc.ns_pad;
                let qs = &sc.q_soa;
                // Use a nonzero variant offset, like a Rayon chunk after the first.
                let expected = eval_ll_safe_range(&g, 1, nv, ns, k, &q, &f);
                assert_eq!(
                    eval_ll_range(&g, 1, nv, ns, k, &q, &f, qs, stride),
                    expected
                );
                let run = |simd, with_ll| {
                    let worker = match (simd, with_ll) {
                        (true, true) => em_worker_dispatch::<true>,
                        (false, true) => em_worker_safe::<true>,
                        (true, false) => em_worker_dispatch::<false>,
                        (false, false) => em_worker_safe::<false>,
                    };
                    let mut w = WorkerScratch::new(stride, k);
                    let mut out = vec![0.0; (nv - 1) * k];
                    let ll = worker(
                        &g,
                        1,
                        nv,
                        ns,
                        k,
                        &f,
                        qs,
                        stride,
                        &mut w.qa_soa,
                        &mut out,
                        &mut w.u_buf,
                        &mut w.w_buf,
                    );
                    (w.qa_soa, out, ll)
                };
                for with_ll in [true, false] {
                    assert_eq!(run(true, with_ll), run(false, with_ll));
                }
            }
        }
    }
}
