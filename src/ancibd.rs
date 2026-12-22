//! **ancIBD**: 5-state continuous-time Hidden Markov Model for IBD calling in
//! low-coverage, imputed, or ancient diploid DNA (Ringbauer et al. 2024, *Nature Genetics*).
//!
//! Hidden states:
//! * `0` — non-IBD (4 independent haplotype draws)
//! * `1..=4` — phased haplotype sharing pairs `(1a,2a)`, `(1a,2b)`, `(1b,2a)`, `(1b,2b)`
//!
//! Exploits the exact two-block symmetry of the 5×5 continuous-time transition matrix
//! (`ibd_in`, `ibd_out`, and independent single-individual phase-switch rate `ibd_switch`)
//! so `exp(Q * r_l)` collapses to 6 closed-form scalars precomputed once per locus across
//! all `N*(N-1)/2` sample pairs. Forward–Backward runs entirely on stack `[f64; 5]` values
//! with per-thread reusable `alpha` buffers and optional `rayon` parallelism over pairs.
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
        if !self.min_af.is_finite() || !(0.0..0.5).contains(&self.min_af) {
            return Err("ancIBD min_af must be in [0, 0.5)".into());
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
        let t0k = 0.25 * (1.0 - t00);
        let tk0 = ibd_out * (1.0 - e_ab) / lam;
        let sum_ibd_stay = 1.0 - tk0;
        // Exact Walsh-Hadamard eigen-decomposition of the Z2xZ2 IBD block:
        // mean mode = sum_ibd_stay/4, single-flip modes = exp(-(b+2s)r), double-flip = exp(-(b+4s)r).
        let m = 0.25 * sum_ibd_stay;
        let e1 = (-(ibd_out + 2.0 * ibd_switch) * r).exp();
        let e2 = (-(ibd_out + 4.0 * ibd_switch) * r).exp();
        Self {
            t00,
            t0k,
            tk0,
            p_stay: m + 0.5 * e1 + 0.25 * e2,
            p_one: m - 0.25 * e2,
            p_two: m - 0.5 * e1 + 0.25 * e2,
        }
    }

    /// Forward transition multiply `out = state * T` (for row vector `state`).
    #[inline(always)]
    fn forward(&self, s: [f64; 5]) -> [f64; 5] {
        let ibd_sum = s[1] + s[2] + s[3] + s[4];
        let o0 = s[0] * self.t00 + ibd_sum * self.tk0;
        let base = s[0] * self.t0k;
        // Neighbour layout: (1a,2a)=1, (1a,2b)=2, (1b,2a)=3, (1b,2b)=4.
        // Single-switch pairs: (1<->2, 1<->3, 4<->2, 4<->3); double-switch: (1<->4, 2<->3).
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

#[inline(always)]
fn apply_hap_err(u: f64, err: f64) -> Option<f64> {
    if !u.is_finite() || !(0.0..=1.0).contains(&u) {
        return None;
    }
    Some(u * (1.0 - err) + (1.0 - u) * err)
}

/// Relative emission ratios `[1.0, e1/e0, e2/e0, e3/e0, e4/e0]` for two phased diploid
/// individuals with alternate-allele probabilities `(u0, u1)` and `(v0, v1)`.
/// Missing or non-finite probabilities contribute `1.0` (uninformative).
#[inline(always)]
fn hap_emission_ratios(u0: f64, u1: f64, v0: f64, v1: f64, p: f64, err: f64) -> [f64; 5] {
    let q = 1.0 - p;
    let pair_ratio = |a: f64, b: f64| -> f64 {
        let (Some(x), Some(y)) = (apply_hap_err(a, err), apply_hap_err(b, err)) else {
            return 1.0;
        };
        let mx = q * (1.0 - x) + p * x;
        let my = q * (1.0 - y) + p * y;
        let den = mx * my;
        if den <= 0.0 {
            1.0
        } else {
            (q * (1.0 - x) * (1.0 - y) + p * x * y) / den
        }
    };
    [
        1.0,
        pair_ratio(u0, v0),
        pair_ratio(u0, v1),
        pair_ratio(u1, v0),
        pair_ratio(u1, v1),
    ]
}

/// Relative emission ratio for two unphased diploid genotype posterior triples
/// `g = [P(0/0), P(0/1), P(1/1)]` and `h = [P(0/0), P(0/1), P(1/1)]`.
/// All 4 IBD states have identical marginal likelihood when phase is unknown.
#[inline(always)]
fn gp_emission_ratio(g: [f64; 3], h: [f64; 3], p: f64, err: f64) -> f64 {
    if !g.iter().all(|x| x.is_finite() && *x >= 0.0)
        || !h.iter().all(|x| x.is_finite() && *x >= 0.0)
    {
        return 1.0;
    }
    let gs = g[0] + g[1] + g[2];
    let hs = h[0] + h[1] + h[2];
    if gs <= 0.0 || hs <= 0.0 {
        return 1.0;
    }
    // Apply symmetric single-allele flip error matrix to genotype posteriors.
    let e = err;
    let c = 1.0 - e;
    let apply_gp = |x: [f64; 3], s: f64| -> [f64; 3] {
        let [x0, x1, x2] = [x[0] / s, x[1] / s, x[2] / s];
        [
            x0 * c * c + x1 * c * e + x2 * e * e,
            x0 * 2.0 * c * e + x1 * (c * c + e * e) + x2 * 2.0 * c * e,
            x0 * e * e + x1 * c * e + x2 * c * c,
        ]
    };
    let gp = apply_gp(g, gs);
    let hp = apply_gp(h, hs);
    let q = 1.0 - p;
    // Marginal unphased non-IBD likelihood: M(gp) * M(hp).
    let mg = gp[0] * q * q + gp[1] * 2.0 * p * q + gp[2] * p * p;
    let mh = hp[0] * q * q + hp[1] * 2.0 * p * q + hp[2] * p * p;
    let e0 = mg * mh;
    if e0 <= 0.0 {
        return 1.0;
    }
    // Exact IBD1 likelihood: 1 shared allele A ~ Bern(p) + 2 independent unshared alleles.
    let p_g_given_a0 = [gp[0] * q, gp[1] * p, 0.0];
    let p_g_given_a1 = [0.0, gp[1] * q, gp[2] * p];
    let p_h_given_a0 = [hp[0] * q, hp[1] * p, 0.0];
    let p_h_given_a1 = [0.0, hp[1] * q, hp[2] * p];
    let sg0 = p_g_given_a0[0] + p_g_given_a0[1];
    let sg1 = p_g_given_a1[1] + p_g_given_a1[2];
    let sh0 = p_h_given_a0[0] + p_h_given_a0[1];
    let sh1 = p_h_given_a1[1] + p_h_given_a1[2];
    let e1 = q * sg0 * sh0 + p * sg1 * sh1;
    e1 / e0
}

#[inline]
fn stationary_prior(opts: &AncIbdOptions) -> [f64; 5] {
    let p0 = opts.ibd_out / (opts.ibd_in + opts.ibd_out);
    let pk = 0.25 * (1.0 - p0);
    [p0, pk, pk, pk, pk]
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
    // Merge adjacent runs separated by <= max_gap_cm.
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

#[allow(clippy::too_many_arguments)]
fn forward_backward_hap(
    hap_probs: &[f64],
    n_samples: usize,
    af: &[f64],
    trans: &[SymTransition],
    prior: [f64; 5],
    err: f64,
    i: usize,
    j: usize,
    alpha: &mut [[f64; 5]],
    post_out: &mut [f64],
) {
    let m = trans.len();
    let stride = 2 * n_samples;
    let ia = 2 * i;
    let ja = 2 * j;

    // Forward pass (rescaled to sum 1.0 at every locus).
    let mut cur = prior;
    for l in 0..m {
        if l > 0 {
            cur = trans[l].forward(cur);
        }
        let row = &hap_probs[l * stride..(l + 1) * stride];
        let e = hap_emission_ratios(row[ia], row[ia + 1], row[ja], row[ja + 1], af[l], err);
        let mut s = 0.0f64;
        for k in 0..5 {
            cur[k] *= e[k];
            s += cur[k];
        }
        if s > 0.0 {
            let inv = 1.0 / s;
            for x in &mut cur {
                *x *= inv;
            }
        } else {
            cur = prior;
        }
        alpha[l] = cur;
    }

    // Backward pass + posterior P(IBD) = 1 - gamma[0].
    let mut beta = [1.0f64; 5];
    for l in (0..m).rev() {
        let a = alpha[l];
        let g0 = a[0] * beta[0];
        let gi = a[1] * beta[1] + a[2] * beta[2] + a[3] * beta[3] + a[4] * beta[4];
        let tot = g0 + gi;
        post_out[l] = if tot > 0.0 { gi / tot } else { 0.0 };
        if l > 0 {
            let row = &hap_probs[l * stride..(l + 1) * stride];
            let e = hap_emission_ratios(row[ia], row[ia + 1], row[ja], row[ja + 1], af[l], err);
            let eb = [
                e[0] * beta[0],
                e[1] * beta[1],
                e[2] * beta[2],
                e[3] * beta[3],
                e[4] * beta[4],
            ];
            let mut next_b = trans[l].backward(eb);
            let mut s = 0.0f64;
            for x in &next_b {
                s += *x;
            }
            if s > 0.0 {
                let inv = 1.0 / s;
                for x in &mut next_b {
                    *x *= inv;
                }
                beta = next_b;
            } else {
                beta = [1.0; 5];
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn forward_backward_gp(
    gp: &[f64],
    n_samples: usize,
    af: &[f64],
    trans: &[SymTransition],
    prior: [f64; 5],
    err: f64,
    i: usize,
    j: usize,
    alpha: &mut [[f64; 5]],
    post_out: &mut [f64],
) {
    let m = trans.len();
    let stride = 3 * n_samples;
    let ia = 3 * i;
    let ja = 3 * j;

    let mut cur = prior;
    for l in 0..m {
        if l > 0 {
            cur = trans[l].forward(cur);
        }
        let row = &gp[l * stride..(l + 1) * stride];
        let er = gp_emission_ratio(
            [row[ia], row[ia + 1], row[ia + 2]],
            [row[ja], row[ja + 1], row[ja + 2]],
            af[l],
            err,
        );
        cur[1] *= er;
        cur[2] *= er;
        cur[3] *= er;
        cur[4] *= er;
        let s = cur[0] + cur[1] + cur[2] + cur[3] + cur[4];
        if s > 0.0 {
            let inv = 1.0 / s;
            for x in &mut cur {
                *x *= inv;
            }
        } else {
            cur = prior;
        }
        alpha[l] = cur;
    }

    let mut beta = [1.0f64; 5];
    for l in (0..m).rev() {
        let a = alpha[l];
        let g0 = a[0] * beta[0];
        let gi = a[1] * beta[1] + a[2] * beta[2] + a[3] * beta[3] + a[4] * beta[4];
        let tot = g0 + gi;
        post_out[l] = if tot > 0.0 { gi / tot } else { 0.0 };
        if l > 0 {
            let row = &gp[l * stride..(l + 1) * stride];
            let er = gp_emission_ratio(
                [row[ia], row[ia + 1], row[ia + 2]],
                [row[ja], row[ja + 1], row[ja + 2]],
                af[l],
                err,
            );
            let eb = [
                beta[0],
                er * beta[1],
                er * beta[2],
                er * beta[3],
                er * beta[4],
            ];
            let mut next_b = trans[l].backward(eb);
            let s = next_b[0] + next_b[1] + next_b[2] + next_b[3] + next_b[4];
            if s > 0.0 {
                let inv = 1.0 / s;
                for x in &mut next_b {
                    *x *= inv;
                }
                beta = next_b;
            } else {
                beta = [1.0; 5];
            }
        }
    }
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
    let mut alpha = vec![[0.0f64; 5]; nv];
    let mut post = vec![0.0f64; nv];
    forward_backward_hap(
        hap_probs,
        n_samples,
        &af_vec,
        &trans,
        prior,
        options.error_rate,
        i,
        j,
        &mut alpha,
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

    let run_i = |i: usize| -> Vec<AncIbdSegment> {
        let mut alpha = vec![[0.0f64; 5]; nv];
        let mut post = vec![0.0f64; nv];
        let mut local = Vec::new();
        for j in (i + 1)..n_samples {
            forward_backward_hap(
                hap_probs,
                n_samples,
                &af_vec,
                &trans,
                prior,
                options.error_rate,
                i,
                j,
                &mut alpha,
                &mut post,
            );
            call_segments(i, j, &post, positions, map_cm, &options, &mut local);
        }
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

    let run_i = |i: usize| -> Vec<AncIbdSegment> {
        let mut alpha = vec![[0.0f64; 5]; nv];
        let mut post = vec![0.0f64; nv];
        let mut local = Vec::new();
        for j in (i + 1)..n_samples {
            forward_backward_gp(
                gp,
                n_samples,
                &af_vec,
                &trans,
                prior,
                options.error_rate,
                i,
                j,
                &mut alpha,
                &mut post,
            );
            call_segments(i, j, &post, positions, map_cm, &options, &mut local);
        }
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
