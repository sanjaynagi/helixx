//! **ancIBD**: 5-state continuous-time Hidden Markov Model for IBD calling in
//! low-coverage, imputed, or ancient diploid DNA (Ringbauer et al. 2024, *Nature Genetics*).
//!
//! Hidden states:
//! * `0` — non-IBD (4 independent haplotype draws)
//! * `1..=4` — phased haplotype sharing pairs `(1a,2a)`, `(1a,2b)`, `(1b,2a)`, `(1b,2b)`
//!
//! Optimisations:
//! * **Exact Walsh–Hadamard eigen-decomposition** of `exp(Q * r_l)` collapses the 5×5
//!   continuous-time transition matrix (`ibd_in`, `ibd_out`, independent single-individual
//!   `ibd_switch`) to 6 closed-form scalars precomputed once per locus.
//! * **Factorised `O(N · M)` sample-major pre-packing** stores `(sqrt(q)*(1-u)/m(u), sqrt(p)*u/m(u))`
//!   per haplotype (`(sqrt(q), sqrt(p))` for missing), reducing every emission ratio in the
//!   `O(N² · M)` Forward–Backward loop to **one branchless FMA (`a0*b0 + a1*b1`)** with zero
//!   divisions, zero `af`/`err` lookups, and sequential cache-line access.
//! * **Thresholded rescaling** (`1e-100..=1e100`) eliminates ~99% of normalising divisions while
//!   staying 200 orders of magnitude away from `f64` overflow/underflow.
//! * **Cached emission ratios + `any_hit` early-exit** avoid reloading sample data in the
//!   backward pass and skip segment calling on unrelated pairs.
use crate::Result;

/// A called ancIBD segment (both physical and genetic coordinates).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AncIbdSegment {
    pub sample_a: usize,
    pub sample_b: usize,
    pub start_idx: usize,
    pub end_idx: usize,
    pub start_pos: u64,
    pub end_pos: u64,
    pub start_cm: f64,
    pub end_cm: f64,
    pub length_cm: f64,
    pub n_snps: usize,
    pub max_post: f64,
    pub mean_post: f64,
}

/// Parameters controlling the ancIBD 5-state continuous-time HMM and segment caller.
#[derive(Debug, Clone, Copy)]
pub struct AncIbdOptions {
    /// Total transition rate per Morgan from non-IBD into the 4 IBD states (default `1.0`).
    pub ibd_in: f64,
    /// Transition rate per Morgan from any IBD state back to non-IBD (default `10.0`).
    pub ibd_out: f64,
    /// Per-individual phase-switch rate per Morgan within IBD states (default `10.0`).
    pub ibd_switch: f64,
    /// Symmetric genotyping/imputation error probability applied to inputs (default `0.001`).
    pub error_rate: f64,
    /// Floor/ceiling clamp for allele frequencies `[min_af, 1 - min_af]` (default `0.01`).
    pub min_af: f64,
    /// Posterior `P(IBD)` threshold for calling a marker IBD (default `0.95`).
    pub post_thresh: f64,
    /// Merge adjacent IBD runs separated by a genetic gap `<= max_gap_cm` (default `0.75`).
    pub max_gap_cm: f64,
    /// Minimum segment genetic length in centiMorgans (default `8.0`).
    pub min_cm: f64,
    /// Minimum number of markers in a called segment (default `220`).
    pub min_snps: usize,
}

impl Default for AncIbdOptions {
    fn default() -> Self {
        Self {
            ibd_in: 1.0,
            ibd_out: 10.0,
            ibd_switch: 10.0,
            error_rate: 0.001,
            min_af: 0.01,
            post_thresh: 0.95,
            max_gap_cm: 0.75,
            min_cm: 8.0,
            min_snps: 220,
        }
    }
}

impl AncIbdOptions {
    fn validate(&self) -> Result<()> {
        if !self.ibd_in.is_finite()
            || !self.ibd_out.is_finite()
            || !self.ibd_switch.is_finite()
            || self.ibd_in <= 0.0
            || self.ibd_out <= 0.0
            || self.ibd_switch < 0.0
        {
            return Err("ancIBD rates must be finite with ibd_in/out > 0, ibd_switch >= 0".into());
        }
        if !self.error_rate.is_finite() || !(0.0..0.5).contains(&self.error_rate) {
            return Err("ancIBD error_rate must be in [0, 0.5)".into());
        }
        if !self.min_af.is_finite() || self.min_af <= 0.0 || self.min_af >= 0.5 {
            return Err("ancIBD min_af must be in (0, 0.5)".into());
        }
        if !self.post_thresh.is_finite() || !(0.0..=1.0).contains(&self.post_thresh) {
            return Err("ancIBD post_thresh must be in [0, 1]".into());
        }
        if !self.max_gap_cm.is_finite() || self.max_gap_cm < 0.0 {
            return Err("ancIBD max_gap_cm must be finite and >= 0".into());
        }
        if !self.min_cm.is_finite() || self.min_cm < 0.0 {
            return Err("ancIBD min_cm must be finite and >= 0".into());
        }
        Ok(())
    }
}

/// Exact collapsed transition matrix entries for `exp(Q * r_morgans)`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct SymTransition {
    pub t00: f64,
    pub t0k: f64,
    pub tk0: f64,
    pub p_stay: f64,
    pub p_one: f64,
    pub p_two: f64,
}

impl SymTransition {
    #[inline]
    pub(crate) fn from_morgans(r: f64, ibd_in: f64, ibd_out: f64, ibd_switch: f64) -> Self {
        let r = r.max(0.0);
        let lam = ibd_in + ibd_out;
        let e_ab = (-lam * r).exp();
        let t00 = (ibd_out + ibd_in * e_ab) / lam;
        let tk0 = ibd_out * (1.0 - e_ab) / lam;
        let sum_ibd_stay = 1.0 - tk0;
        // Exact Walsh-Hadamard eigen-decomposition of the Z2xZ2 IBD block, using
        // `exp_m1` and non-negative clamping to avoid cancellation at tiny `r`.
        let m = 0.25 * sum_ibd_stay;
        let e1 = (-(ibd_out + 2.0 * ibd_switch) * r).exp();
        let e2 = (-(ibd_out + 4.0 * ibd_switch) * r).exp();
        let d_e1 = -(-(ibd_out + 2.0 * ibd_switch) * r).exp_m1();
        let d_e2 = -(-(ibd_out + 4.0 * ibd_switch) * r).exp_m1();
        let one_minus_e_ab = -(-lam * r).exp_m1();
        let tk0_exact = ibd_out * one_minus_e_ab / lam;
        Self {
            t00,
            t0k: (0.25 * ibd_in * one_minus_e_ab / lam).max(0.0),
            tk0: tk0_exact.max(0.0),
            p_stay: (m + 0.5 * e1 + 0.25 * e2).max(0.0),
            p_one: (0.25 * (d_e2 - tk0_exact)).max(0.0),
            p_two: (0.25 * (2.0 * d_e1 - d_e2 - tk0_exact)).max(0.0),
        }
    }

    /// Forward transition multiply `out = state * T` (for row vector `state`).
    #[inline(always)]
    fn forward(&self, s: [f64; 5]) -> [f64; 5] {
        let ibd_sum = s[1] + s[2] + s[3] + s[4];
        let o0 = s[0] * self.t00 + ibd_sum * self.tk0;
        let base = s[0] * self.t0k;
        [
            o0,
            base + s[1] * self.p_stay + (s[2] + s[3]) * self.p_one + s[4] * self.p_two,
            base + s[2] * self.p_stay + (s[1] + s[4]) * self.p_one + s[3] * self.p_two,
            base + s[3] * self.p_stay + (s[1] + s[4]) * self.p_one + s[2] * self.p_two,
            base + s[4] * self.p_stay + (s[2] + s[3]) * self.p_one + s[1] * self.p_two,
        ]
    }

    /// Backward transition multiply `out = T * beta` (for column vector `beta`).
    #[inline(always)]
    fn backward(&self, b: [f64; 5]) -> [f64; 5] {
        let ibd_sum = b[1] + b[2] + b[3] + b[4];
        let o0 = self.t00 * b[0] + self.t0k * ibd_sum;
        let base = self.tk0 * b[0];
        [
            o0,
            base + self.p_stay * b[1] + self.p_one * (b[2] + b[3]) + self.p_two * b[4],
            base + self.p_stay * b[2] + self.p_one * (b[1] + b[4]) + self.p_two * b[3],
            base + self.p_stay * b[3] + self.p_one * (b[1] + b[4]) + self.p_two * b[2],
            base + self.p_stay * b[4] + self.p_one * (b[2] + b[3]) + self.p_two * b[1],
        ]
    }
}

fn validate_coords_and_map(positions: &[u64], map_cm: &[f64]) -> Result<()> {
    if positions.len() != map_cm.len() {
        return Err("positions and map_cm must have equal length".into());
    }
    if positions.windows(2).any(|w| w[1] < w[0]) {
        return Err("positions must be sorted ascending".into());
    }
    if map_cm.iter().any(|x| !x.is_finite()) {
        return Err("map_cm values must be finite".into());
    }
    if map_cm.windows(2).any(|w| w[1] < w[0]) {
        return Err("map_cm must be non-decreasing".into());
    }
    Ok(())
}

fn precompute_transitions(map_cm: &[f64], opts: &AncIbdOptions) -> Vec<SymTransition> {
    let m = map_cm.len();
    let mut trans = Vec::with_capacity(m);
    if m == 0 {
        return trans;
    }
    trans.push(SymTransition::from_morgans(
        0.0,
        opts.ibd_in,
        opts.ibd_out,
        opts.ibd_switch,
    ));
    for l in 1..m {
        let r_morgans = (map_cm[l] - map_cm[l - 1]) * 0.01;
        trans.push(SymTransition::from_morgans(
            r_morgans,
            opts.ibd_in,
            opts.ibd_out,
            opts.ibd_switch,
        ));
    }
    trans
}

#[inline]
fn stationary_prior(opts: &AncIbdOptions) -> [f64; 5] {
    let p0 = opts.ibd_out / (opts.ibd_in + opts.ibd_out);
    let pk = 0.25 * (1.0 - p0);
    [p0, pk, pk, pk, pk]
}

/// Pre-pack a single **posterior** haplotype probability `u = P(h = 1 | D)` into
/// `[sqrt(q) * L0_e / m, sqrt(p) * L1_e / m]` (or `[sqrt(q), sqrt(p)]` for missing/non-finite
/// inputs) where `L = [(1-u)/q, u/p]` divides out the allele-frequency prior via Bayes' rule.
///
/// Guarantees that uninformative posteriors (`u == p`) yield emission ratio exactly `1.0`
/// for any `p` and any `err`, and hard calls at `err == 0` yield exact HWE ratios `1/q, 1/p, 0`.
#[inline(always)]
fn encode_hap(u: f64, p: f64, q: f64, sq_p: f64, sq_q: f64, err: f64) -> [f64; 2] {
    if !u.is_finite() || !(0.0..=1.0).contains(&u) || p <= 0.0 || q <= 0.0 {
        return [sq_q, sq_p];
    }
    let l0 = (1.0 - u) / q;
    let l1 = u / p;
    let c = 1.0 - err;
    let l0_e = c * l0 + err * l1;
    let l1_e = err * l0 + c * l1;
    let m = q * l0_e + p * l1_e;
    if !m.is_finite() || m <= 0.0 {
        [sq_q, sq_p]
    } else {
        let inv = 1.0 / m;
        [sq_q * l0_e * inv, sq_p * l1_e * inv]
    }
}

/// Pack `(n_variants, 2 * n_samples)` row-major haplotype probabilities into sample-major
/// `(n_samples, n_variants)` of `[u0_a0, u0_a1, u1_a0, u1_a1]`.
fn pack_hap_sample_major(
    hap_probs: &[f64],
    af: &[f64],
    n_samples: usize,
    err: f64,
) -> Vec<[f64; 4]> {
    let nv = af.len();
    let stride = 2 * n_samples;
    let mut packed = vec![[0.0f64; 4]; n_samples * nv];
    for l in 0..nv {
        let p = af[l];
        let q = 1.0 - p;
        let sq_p = p.sqrt();
        let sq_q = q.sqrt();
        let row = &hap_probs[l * stride..(l + 1) * stride];
        for s in 0..n_samples {
            let [a0, a1] = encode_hap(row[2 * s], p, q, sq_p, sq_q, err);
            let [b0, b1] = encode_hap(row[2 * s + 1], p, q, sq_p, sq_q, err);
            packed[s * nv + l] = [a0, a1, b0, b1];
        }
    }
    packed
}

/// Pack `(n_variants, 3 * n_samples)` row-major diploid posterior `GP` triples into sample-major
/// `(n_samples, n_variants)` of `[g0, g1]` so every unphased IBD1 emission ratio is `g0*h0 + g1*h1`.
///
/// Under IBD1 (sharing one random allele drawn from `(q, p)`), the Bayes-rule likelihood ratio
/// depends strictly on the marginal allele posterior `a_alt = 0.5 * gp1 + gp2`, guaranteeing
/// emission ratio `=== 1.0` for uninformative HWE posteriors `[q^2, 2pq, p^2]`.
fn pack_gp_sample_major(gp: &[f64], af: &[f64], n_samples: usize, err: f64) -> Vec<[f64; 2]> {
    let nv = af.len();
    let stride = 3 * n_samples;
    let mut packed = vec![[0.0f64; 2]; n_samples * nv];
    for l in 0..nv {
        let p = af[l];
        let q = 1.0 - p;
        let sq_p = p.sqrt();
        let sq_q = q.sqrt();
        let row = &gp[l * stride..(l + 1) * stride];
        for s in 0..n_samples {
            let g0 = row[3 * s];
            let g1 = row[3 * s + 1];
            let g2 = row[3 * s + 2];
            if !g0.is_finite()
                || !g1.is_finite()
                || !g2.is_finite()
                || g0 < 0.0
                || g1 < 0.0
                || g2 < 0.0
            {
                packed[s * nv + l] = [sq_q, sq_p];
                continue;
            }
            let gs = g0 + g1 + g2;
            if gs <= 0.0 {
                packed[s * nv + l] = [sq_q, sq_p];
                continue;
            }
            let a_alt = (0.5 * g1 + g2) / gs;
            packed[s * nv + l] = encode_hap(a_alt, p, q, sq_p, sq_q, err);
        }
    }
    packed
}

fn call_segments(
    i: usize,
    j: usize,
    post: &[f64],
    positions: &[u64],
    map_cm: &[f64],
    opts: &AncIbdOptions,
    out: &mut Vec<AncIbdSegment>,
) {
    let m = post.len();
    let mut runs: Vec<(usize, usize)> = Vec::new();
    let mut start: Option<usize> = None;
    for (l, &p) in post.iter().enumerate() {
        if p >= opts.post_thresh {
            if start.is_none() {
                start = Some(l);
            }
        } else if let Some(s) = start.take() {
            runs.push((s, l - 1));
        }
    }
    if let Some(s) = start {
        runs.push((s, m - 1));
    }
    if runs.is_empty() {
        return;
    }
    let mut merged: Vec<(usize, usize)> = Vec::with_capacity(runs.len());
    let (mut cur_s, mut cur_e) = runs[0];
    for &(s, e) in &runs[1..] {
        if map_cm[s] - map_cm[cur_e] <= opts.max_gap_cm {
            cur_e = e;
        } else {
            merged.push((cur_s, cur_e));
            cur_s = s;
            cur_e = e;
        }
    }
    merged.push((cur_s, cur_e));

    for (s, e) in merged {
        let n_snps = e - s + 1;
        let len_cm = map_cm[e] - map_cm[s];
        if n_snps < opts.min_snps || len_cm < opts.min_cm {
            continue;
        }
        let mut max_p = 0.0f64;
        let mut sum_p = 0.0f64;
        for &p in &post[s..=e] {
            if p > max_p {
                max_p = p;
            }
            sum_p += p;
        }
        out.push(AncIbdSegment {
            sample_a: i,
            sample_b: j,
            start_idx: s,
            end_idx: e,
            start_pos: positions[s],
            end_pos: positions[e],
            start_cm: map_cm[s],
            end_cm: map_cm[e],
            length_cm: len_cm,
            n_snps,
            max_post: max_p,
            mean_post: sum_p / n_snps as f64,
        });
    }
}

/// Branchless Forward–Backward over pre-packed sample-major phased haplotypes.
/// Returns `true` if any marker reached `post_thresh` (lets callers skip `call_segments`).
#[inline]
#[allow(clippy::too_many_arguments)]
fn forward_backward_hap_packed(
    si: &[[f64; 4]],
    sj: &[[f64; 4]],
    trans: &[SymTransition],
    prior: [f64; 5],
    post_thresh: f64,
    alpha: &mut [[f64; 5]],
    emit: &mut [[f64; 4]],
    post_out: &mut [f64],
) -> bool {
    let m = trans.len();
    let mut cur = prior;
    for l in 0..m {
        if l > 0 {
            cur = trans[l].forward(cur);
        }
        let [u00, u01, u10, u11] = si[l];
        let [v00, v01, v10, v11] = sj[l];
        let e1 = u00 * v00 + u01 * v01;
        let e2 = u00 * v10 + u01 * v11;
        let e3 = u10 * v00 + u11 * v01;
        let e4 = u10 * v10 + u11 * v11;
        emit[l] = [e1, e2, e3, e4];
        cur[1] *= e1;
        cur[2] *= e2;
        cur[3] *= e3;
        cur[4] *= e4;
        let s = cur[0] + cur[1] + cur[2] + cur[3] + cur[4];
        // Conditional rescaling avoids ~99% of FP divisions while staying far from overflow.
        if !(1e-100..=1e100).contains(&s) {
            if s > 0.0 && s.is_finite() {
                let inv = 1.0 / s;
                for x in &mut cur {
                    *x *= inv;
                }
            } else {
                cur = prior;
            }
        }
        alpha[l] = cur;
    }

    let mut beta = [1.0f64; 5];
    let mut any_hit = false;
    for l in (0..m).rev() {
        let a = alpha[l];
        let g0 = a[0] * beta[0];
        let gi = a[1] * beta[1] + a[2] * beta[2] + a[3] * beta[3] + a[4] * beta[4];
        let tot = g0 + gi;
        let p_ibd = if tot > 0.0 { gi / tot } else { 0.0 };
        post_out[l] = p_ibd;
        any_hit |= p_ibd >= post_thresh;
        if l > 0 {
            let [e1, e2, e3, e4] = emit[l];
            let eb = [
                beta[0],
                e1 * beta[1],
                e2 * beta[2],
                e3 * beta[3],
                e4 * beta[4],
            ];
            let mut next_b = trans[l].backward(eb);
            let s = next_b[0] + next_b[1] + next_b[2] + next_b[3] + next_b[4];
            if !(1e-100..=1e100).contains(&s) {
                if s > 0.0 && s.is_finite() {
                    let inv = 1.0 / s;
                    for x in &mut next_b {
                        *x *= inv;
                    }
                    beta = next_b;
                } else {
                    beta = [1.0; 5];
                }
            } else {
                beta = next_b;
            }
        }
    }
    any_hit
}

/// Branchless Forward–Backward over pre-packed sample-major unphased diploid `GP`.
#[inline]
#[allow(clippy::too_many_arguments)]
fn forward_backward_gp_packed(
    si: &[[f64; 2]],
    sj: &[[f64; 2]],
    trans: &[SymTransition],
    prior: [f64; 5],
    post_thresh: f64,
    alpha: &mut [[f64; 5]],
    emit: &mut [f64],
    post_out: &mut [f64],
) -> bool {
    let m = trans.len();
    let mut cur = prior;
    for l in 0..m {
        if l > 0 {
            cur = trans[l].forward(cur);
        }
        let [g0, g1] = si[l];
        let [h0, h1] = sj[l];
        let er = g0 * h0 + g1 * h1;
        emit[l] = er;
        cur[1] *= er;
        cur[2] *= er;
        cur[3] *= er;
        cur[4] *= er;
        let s = cur[0] + cur[1] + cur[2] + cur[3] + cur[4];
        if !(1e-100..=1e100).contains(&s) {
            if s > 0.0 && s.is_finite() {
                let inv = 1.0 / s;
                for x in &mut cur {
                    *x *= inv;
                }
            } else {
                cur = prior;
            }
        }
        alpha[l] = cur;
    }

    let mut beta = [1.0f64; 5];
    let mut any_hit = false;
    for l in (0..m).rev() {
        let a = alpha[l];
        let g0 = a[0] * beta[0];
        let gi = a[1] * beta[1] + a[2] * beta[2] + a[3] * beta[3] + a[4] * beta[4];
        let tot = g0 + gi;
        let p_ibd = if tot > 0.0 { gi / tot } else { 0.0 };
        post_out[l] = p_ibd;
        any_hit |= p_ibd >= post_thresh;
        if l > 0 {
            let er = emit[l];
            let eb = [
                beta[0],
                er * beta[1],
                er * beta[2],
                er * beta[3],
                er * beta[4],
            ];
            let mut next_b = trans[l].backward(eb);
            let s = next_b[0] + next_b[1] + next_b[2] + next_b[3] + next_b[4];
            if !(1e-100..=1e100).contains(&s) {
                if s > 0.0 && s.is_finite() {
                    let inv = 1.0 / s;
                    for x in &mut next_b {
                        *x *= inv;
                    }
                    beta = next_b;
                } else {
                    beta = [1.0; 5];
                }
            } else {
                beta = next_b;
            }
        }
    }
    any_hit
}

fn resolve_af_from_hap(
    hap_probs: &[f64],
    n_variants: usize,
    n_samples: usize,
    af_opt: Option<&[f64]>,
    min_af: f64,
) -> Result<Vec<f64>> {
    if let Some(af) = af_opt {
        if af.len() != n_variants || af.iter().any(|x| !x.is_finite()) {
            return Err("af must match positions length and be finite".into());
        }
        return Ok(af.iter().map(|&p| p.clamp(min_af, 1.0 - min_af)).collect());
    }
    let stride = 2 * n_samples;
    let mut out = Vec::with_capacity(n_variants);
    for l in 0..n_variants {
        let row = &hap_probs[l * stride..(l + 1) * stride];
        let mut s = 0.0f64;
        let mut c = 0usize;
        for &u in row {
            if u.is_finite() && (0.0..=1.0).contains(&u) {
                s += u;
                c += 1;
            }
        }
        let p = if c > 0 { s / c as f64 } else { 0.5 };
        out.push(p.clamp(min_af, 1.0 - min_af));
    }
    Ok(out)
}

fn resolve_af_from_gp(
    gp: &[f64],
    n_variants: usize,
    n_samples: usize,
    af_opt: Option<&[f64]>,
    min_af: f64,
) -> Result<Vec<f64>> {
    if let Some(af) = af_opt {
        if af.len() != n_variants || af.iter().any(|x| !x.is_finite()) {
            return Err("af must match positions length and be finite".into());
        }
        return Ok(af.iter().map(|&p| p.clamp(min_af, 1.0 - min_af)).collect());
    }
    let stride = 3 * n_samples;
    let mut out = Vec::with_capacity(n_variants);
    for l in 0..n_variants {
        let row = &gp[l * stride..(l + 1) * stride];
        let mut s = 0.0f64;
        let mut c = 0usize;
        for chunk in row.as_chunks::<3>().0 {
            let tot = chunk[0] + chunk[1] + chunk[2];
            if chunk.iter().all(|x| x.is_finite() && *x >= 0.0) && tot > 0.0 {
                s += (chunk[1] + 2.0 * chunk[2]) / (2.0 * tot);
                c += 1;
            }
        }
        let p = if c > 0 { s / c as f64 } else { 0.5 };
        out.push(p.clamp(min_af, 1.0 - min_af));
    }
    Ok(out)
}

/// Compute exact per-marker `P(IBD)` posteriors for a single pair `(i, j)` from phased
/// haplotype alternate-allele probabilities (`(n_variants, 2 * n_samples)`).
/// Values outside `[0, 1]` or `NaN` are treated as missing.
#[allow(clippy::too_many_arguments)]
pub fn ancibd_posteriors_hap(
    hap_probs: &[f64],
    positions: &[u64],
    map_cm: &[f64],
    af: Option<&[f64]>,
    n_samples: usize,
    i: usize,
    j: usize,
    options: AncIbdOptions,
) -> Result<Vec<f64>> {
    options.validate()?;
    validate_coords_and_map(positions, map_cm)?;
    let nv = positions.len();
    let expected = nv
        .checked_mul(2 * n_samples)
        .ok_or("hap_probs shape overflow")?;
    if hap_probs.len() != expected {
        return Err("invalid hap_probs shape".into());
    }
    if i >= n_samples || j >= n_samples {
        return Err("sample index out of range".into());
    }
    let af_vec = resolve_af_from_hap(hap_probs, nv, n_samples, af, options.min_af)?;
    let trans = precompute_transitions(map_cm, &options);
    let prior = stationary_prior(&options);
    let stride = 2 * n_samples;
    // Pack only the 2 requested samples in O(M).
    let mut si = Vec::with_capacity(nv);
    let mut sj = Vec::with_capacity(nv);
    for l in 0..nv {
        let p = af_vec[l];
        let q = 1.0 - p;
        let sq_p = p.sqrt();
        let sq_q = q.sqrt();
        let row = &hap_probs[l * stride..(l + 1) * stride];
        let [a0, a1] = encode_hap(row[2 * i], p, q, sq_p, sq_q, options.error_rate);
        let [b0, b1] = encode_hap(row[2 * i + 1], p, q, sq_p, sq_q, options.error_rate);
        si.push([a0, a1, b0, b1]);
        let [c0, c1] = encode_hap(row[2 * j], p, q, sq_p, sq_q, options.error_rate);
        let [d0, d1] = encode_hap(row[2 * j + 1], p, q, sq_p, sq_q, options.error_rate);
        sj.push([c0, c1, d0, d1]);
    }
    let mut alpha = vec![[0.0f64; 5]; nv];
    let mut emit = vec![[0.0f64; 4]; nv];
    let mut post = vec![0.0f64; nv];
    forward_backward_hap_packed(
        &si,
        &sj,
        &trans,
        prior,
        options.post_thresh,
        &mut alpha,
        &mut emit,
        &mut post,
    );
    Ok(post)
}

/// Run **ancIBD** across all diploid pairs from phased haplotype alternate-allele probabilities
/// (`(n_variants, 2 * n_samples)`, row-major; negative/`NaN` = missing).
pub fn ancibd_hap(
    hap_probs: &[f64],
    positions: &[u64],
    map_cm: &[f64],
    af: Option<&[f64]>,
    n_samples: usize,
    options: AncIbdOptions,
) -> Result<Vec<AncIbdSegment>> {
    options.validate()?;
    validate_coords_and_map(positions, map_cm)?;
    let nv = positions.len();
    let expected = nv
        .checked_mul(2 * n_samples)
        .ok_or("hap_probs shape overflow")?;
    if hap_probs.len() != expected {
        return Err("invalid hap_probs shape".into());
    }
    if n_samples < 2 || nv == 0 {
        return Ok(Vec::new());
    }
    let af_vec = resolve_af_from_hap(hap_probs, nv, n_samples, af, options.min_af)?;
    let trans = precompute_transitions(map_cm, &options);
    let prior = stationary_prior(&options);
    let packed = pack_hap_sample_major(hap_probs, &af_vec, n_samples, options.error_rate);

    let total_pairs = n_samples.saturating_mul(n_samples.saturating_sub(1)) / 2;
    let pb = crate::progress::Task::bar(total_pairs as u64, "ancibd_hap", "pairs");

    let run_i = |i: usize| -> Vec<AncIbdSegment> {
        let mut alpha = vec![[0.0f64; 5]; nv];
        let mut emit = vec![[0.0f64; 4]; nv];
        let mut post = vec![0.0f64; nv];
        let mut local = Vec::new();
        let si = &packed[i * nv..(i + 1) * nv];
        for j in (i + 1)..n_samples {
            let sj = &packed[j * nv..(j + 1) * nv];
            let any_hit = forward_backward_hap_packed(
                si,
                sj,
                &trans,
                prior,
                options.post_thresh,
                &mut alpha,
                &mut emit,
                &mut post,
            );
            if any_hit {
                call_segments(i, j, &post, positions, map_cm, &options, &mut local);
            }
        }
        pb.inc((n_samples - 1 - i) as u64);
        local
    };

    #[cfg(feature = "parallel")]
    if n_samples >= 4 {
        use rayon::prelude::*;
        let chunks: Vec<Vec<AncIbdSegment>> =
            (0..n_samples - 1).into_par_iter().map(run_i).collect();
        return Ok(chunks.into_iter().flatten().collect());
    }
    let mut out = Vec::new();
    for i in 0..n_samples - 1 {
        out.extend(run_i(i));
    }
    Ok(out)
}

/// Run **ancIBD** across all diploid pairs from unphased diploid genotype posterior triples
/// `GP` (`(n_variants, 3 * n_samples)`, `[P(0/0), P(0/1), P(1/1)]` per sample; e.g. GLIMPSE).
pub fn ancibd_gp(
    gp: &[f64],
    positions: &[u64],
    map_cm: &[f64],
    af: Option<&[f64]>,
    n_samples: usize,
    options: AncIbdOptions,
) -> Result<Vec<AncIbdSegment>> {
    options.validate()?;
    validate_coords_and_map(positions, map_cm)?;
    let nv = positions.len();
    let expected = nv
        .checked_mul(3 * n_samples)
        .ok_or("GP array shape overflow")?;
    if gp.len() != expected {
        return Err("invalid GP array shape".into());
    }
    if n_samples < 2 || nv == 0 {
        return Ok(Vec::new());
    }
    let af_vec = resolve_af_from_gp(gp, nv, n_samples, af, options.min_af)?;
    let trans = precompute_transitions(map_cm, &options);
    let prior = stationary_prior(&options);
    let packed = pack_gp_sample_major(gp, &af_vec, n_samples, options.error_rate);

    let total_pairs = n_samples.saturating_mul(n_samples.saturating_sub(1)) / 2;
    let pb = crate::progress::Task::bar(total_pairs as u64, "ancibd_gp", "pairs");

    let run_i = |i: usize| -> Vec<AncIbdSegment> {
        let mut alpha = vec![[0.0f64; 5]; nv];
        let mut emit = vec![0.0f64; nv];
        let mut post = vec![0.0f64; nv];
        let mut local = Vec::new();
        let si = &packed[i * nv..(i + 1) * nv];
        for j in (i + 1)..n_samples {
            let sj = &packed[j * nv..(j + 1) * nv];
            let any_hit = forward_backward_gp_packed(
                si,
                sj,
                &trans,
                prior,
                options.post_thresh,
                &mut alpha,
                &mut emit,
                &mut post,
            );
            if any_hit {
                call_segments(i, j, &post, positions, map_cm, &options, &mut local);
            }
        }
        pb.inc((n_samples - 1 - i) as u64);
        local
    };

    #[cfg(feature = "parallel")]
    if n_samples >= 4 {
        use rayon::prelude::*;
        let chunks: Vec<Vec<AncIbdSegment>> =
            (0..n_samples - 1).into_par_iter().map(run_i).collect();
        return Ok(chunks.into_iter().flatten().collect());
    }
    let mut out = Vec::new();
    for i in 0..n_samples - 1 {
        out.extend(run_i(i));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::SymTransition;

    #[test]
    fn closed_form_matches_dense_matrix_exp() {
        let (ibd_in, ibd_out, sw) = (1.0f64, 10.0f64, 12.0f64);
        let q = [
            [
                -ibd_in,
                ibd_in / 4.0,
                ibd_in / 4.0,
                ibd_in / 4.0,
                ibd_in / 4.0,
            ],
            [ibd_out, -(ibd_out + 2.0 * sw), sw, sw, 0.0],
            [ibd_out, sw, -(ibd_out + 2.0 * sw), 0.0, sw],
            [ibd_out, sw, 0.0, -(ibd_out + 2.0 * sw), sw],
            [ibd_out, 0.0, sw, sw, -(ibd_out + 2.0 * sw)],
        ];
        for &r in &[0.0f64, 0.0005, 0.005, 0.02, 0.08] {
            let mut res = [[0.0f64; 5]; 5];
            let mut term = [[0.0f64; 5]; 5];
            for i in 0..5 {
                res[i][i] = 1.0;
                term[i][i] = 1.0;
            }
            for k in 1..60 {
                let mut next = [[0.0f64; 5]; 5];
                for a in 0..5 {
                    for b in 0..5 {
                        let mut s = 0.0;
                        for c in 0..5 {
                            s += term[a][c] * (q[c][b] * r);
                        }
                        next[a][b] = s / k as f64;
                    }
                }
                term = next;
                for a in 0..5 {
                    for b in 0..5 {
                        res[a][b] += term[a][b];
                    }
                }
            }
            let st = SymTransition::from_morgans(r, ibd_in, ibd_out, sw);
            let dense = [
                [st.t00, st.t0k, st.t0k, st.t0k, st.t0k],
                [st.tk0, st.p_stay, st.p_one, st.p_one, st.p_two],
                [st.tk0, st.p_one, st.p_stay, st.p_two, st.p_one],
                [st.tk0, st.p_one, st.p_two, st.p_stay, st.p_one],
                [st.tk0, st.p_two, st.p_one, st.p_one, st.p_stay],
            ];
            for a in 0..5 {
                for b in 0..5 {
                    assert!(
                        (dense[a][b] - res[a][b]).abs() < 1e-13,
                        "r={r} ({a},{b}): {} vs {}",
                        dense[a][b],
                        res[a][b]
                    );
                }
            }
        }
    }
}
