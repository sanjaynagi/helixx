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
        let s14 = s[1] + s[4];
        let s23 = s[2] + s[3];
        let ibd_sum = s14 + s23;
        let o0 = s[0] * self.t00 + ibd_sum * self.tk0;
        let base = s[0] * self.t0k;
        let c14 = base + s14 * self.p_one;
        let c23 = base + s23 * self.p_one;
        [
            o0,
            c23 + s[1] * self.p_stay + s[4] * self.p_two,
            c14 + s[2] * self.p_stay + s[3] * self.p_two,
            c14 + s[3] * self.p_stay + s[2] * self.p_two,
            c23 + s[4] * self.p_stay + s[1] * self.p_two,
        ]
    }

    /// Backward transition multiply `out = T * beta` (for column vector `beta`).
    #[inline(always)]
    fn backward(&self, b: [f64; 5]) -> [f64; 5] {
        let b14 = b[1] + b[4];
        let b23 = b[2] + b[3];
        let ibd_sum = b14 + b23;
        let o0 = self.t00 * b[0] + self.t0k * ibd_sum;
        let base = self.tk0 * b[0];
        let c14 = base + self.p_one * b14;
        let c23 = base + self.p_one * b23;
        [
            o0,
            c23 + self.p_stay * b[1] + self.p_two * b[4],
            c14 + self.p_stay * b[2] + self.p_two * b[3],
            c14 + self.p_stay * b[3] + self.p_two * b[2],
            c23 + self.p_stay * b[4] + self.p_two * b[1],
        ]
    }

    #[inline(always)]
    fn forward_x2(&self, s: [[f64; 2]; 5]) -> [[f64; 2]; 5] {
        let s14_0 = s[1][0] + s[4][0];
        let s14_1 = s[1][1] + s[4][1];
        let s23_0 = s[2][0] + s[3][0];
        let s23_1 = s[2][1] + s[3][1];
        let ibd0 = s14_0 + s23_0;
        let ibd1 = s14_1 + s23_1;
        let o0_0 = s[0][0] * self.t00 + ibd0 * self.tk0;
        let o0_1 = s[0][1] * self.t00 + ibd1 * self.tk0;
        let b0 = s[0][0] * self.t0k;
        let b1 = s[0][1] * self.t0k;
        let c14_0 = b0 + s14_0 * self.p_one;
        let c14_1 = b1 + s14_1 * self.p_one;
        let c23_0 = b0 + s23_0 * self.p_one;
        let c23_1 = b1 + s23_1 * self.p_one;
        [
            [o0_0, o0_1],
            [
                c23_0 + s[1][0] * self.p_stay + s[4][0] * self.p_two,
                c23_1 + s[1][1] * self.p_stay + s[4][1] * self.p_two,
            ],
            [
                c14_0 + s[2][0] * self.p_stay + s[3][0] * self.p_two,
                c14_1 + s[2][1] * self.p_stay + s[3][1] * self.p_two,
            ],
            [
                c14_0 + s[3][0] * self.p_stay + s[2][0] * self.p_two,
                c14_1 + s[3][1] * self.p_stay + s[2][1] * self.p_two,
            ],
            [
                c23_0 + s[4][0] * self.p_stay + s[1][0] * self.p_two,
                c23_1 + s[4][1] * self.p_stay + s[1][1] * self.p_two,
            ],
        ]
    }

    #[inline(always)]
    fn backward_x2(&self, b: [[f64; 2]; 5]) -> [[f64; 2]; 5] {
        let b14_0 = b[1][0] + b[4][0];
        let b14_1 = b[1][1] + b[4][1];
        let b23_0 = b[2][0] + b[3][0];
        let b23_1 = b[2][1] + b[3][1];
        let ibd0 = b14_0 + b23_0;
        let ibd1 = b14_1 + b23_1;
        let o0_0 = self.t00 * b[0][0] + self.t0k * ibd0;
        let o0_1 = self.t00 * b[0][1] + self.t0k * ibd1;
        let base0 = self.tk0 * b[0][0];
        let base1 = self.tk0 * b[0][1];
        let c14_0 = base0 + self.p_one * b14_0;
        let c14_1 = base1 + self.p_one * b14_1;
        let c23_0 = base0 + self.p_one * b23_0;
        let c23_1 = base1 + self.p_one * b23_1;
        [
            [o0_0, o0_1],
            [
                c23_0 + self.p_stay * b[1][0] + self.p_two * b[4][0],
                c23_1 + self.p_stay * b[1][1] + self.p_two * b[4][1],
            ],
            [
                c14_0 + self.p_stay * b[2][0] + self.p_two * b[3][0],
                c14_1 + self.p_stay * b[2][1] + self.p_two * b[3][1],
            ],
            [
                c14_0 + self.p_stay * b[3][0] + self.p_two * b[2][0],
                c14_1 + self.p_stay * b[3][1] + self.p_two * b[2][1],
            ],
            [
                c23_0 + self.p_stay * b[4][0] + self.p_two * b[1][0],
                c23_1 + self.p_stay * b[4][1] + self.p_two * b[1][1],
            ],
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

#[inline(always)]
fn encode_hap_inv(u: f64, lc: LocusPackConst, err: f64, one_minus_err: f64) -> [f64; 2] {
    if !u.is_finite() || !(0.0..=1.0).contains(&u) || lc.p <= 0.0 || lc.q <= 0.0 {
        return [lc.sq_q, lc.sq_p];
    }
    let l0 = (1.0 - u) * lc.inv_q;
    let l1 = u * lc.inv_p;
    let l0_e = one_minus_err * l0 + err * l1;
    let l1_e = err * l0 + one_minus_err * l1;
    let m = lc.q * l0_e + lc.p * l1_e;
    if !m.is_finite() || m <= 0.0 {
        [lc.sq_q, lc.sq_p]
    } else {
        let inv = 1.0 / m;
        [lc.sq_q * l0_e * inv, lc.sq_p * l1_e * inv]
    }
}

/// Pre-pack a single **posterior** haplotype probability `u = P(h = 1 | D)` into
/// `[sqrt(q) * L0_e / m, sqrt(p) * L1_e / m]` (or `[sqrt(q), sqrt(p)]` for missing/non-finite
/// inputs) where `L = [(1-u)/q, u/p]` divides out the allele-frequency prior via Bayes' rule.
///
/// Guarantees that uninformative posteriors (`u == p`) yield emission ratio exactly `1.0`
/// for any `p` and any `err`, and hard calls at `err == 0` yield exact HWE ratios `1/q, 1/p, 0`.
#[inline(always)]
fn encode_hap(u: f64, p: f64, q: f64, sq_p: f64, sq_q: f64, err: f64) -> [f64; 2] {
    let lc = LocusPackConst {
        p,
        q,
        inv_p: 1.0 / p,
        inv_q: 1.0 / q,
        sq_p,
        sq_q,
    };
    encode_hap_inv(u, lc, err, 1.0 - err)
}

/// Per-locus constants shared across all samples during packing.
#[derive(Clone, Copy)]
struct LocusPackConst {
    p: f64,
    q: f64,
    inv_p: f64,
    inv_q: f64,
    sq_p: f64,
    sq_q: f64,
}

fn precompute_pack_consts(af: &[f64]) -> Vec<LocusPackConst> {
    af.iter()
        .map(|&p| {
            let q = 1.0 - p;
            LocusPackConst {
                p,
                q,
                inv_p: 1.0 / p,
                inv_q: 1.0 / q,
                sq_p: p.sqrt(),
                sq_q: q.sqrt(),
            }
        })
        .collect()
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
    if nv == 0 || n_samples == 0 {
        return Vec::new();
    }
    let stride = 2 * n_samples;
    let c = 1.0 - err;
    let consts = precompute_pack_consts(af);
    let mut packed = vec![[0.0f64; 4]; n_samples * nv];

    let pack_sample = |s: usize, dst: &mut [[f64; 4]]| {
        let base = 2 * s;
        for l in 0..nv {
            let lc = consts[l];
            let idx = l * stride + base;
            let [a0, a1] = encode_hap_inv(hap_probs[idx], lc, err, c);
            let [b0, b1] = encode_hap_inv(hap_probs[idx + 1], lc, err, c);
            dst[l] = [a0, a1, b0, b1];
        }
    };

    #[cfg(feature = "parallel")]
    if n_samples >= 4 {
        use rayon::prelude::*;
        packed
            .par_chunks_mut(nv)
            .enumerate()
            .for_each(|(s, dst)| pack_sample(s, dst));
        return packed;
    }
    for (s, dst) in packed.chunks_mut(nv).enumerate() {
        pack_sample(s, dst);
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
    let c = 1.0 - err;
    let consts = precompute_pack_consts(af);
    let mut packed = vec![[0.0f64; 2]; n_samples * nv];

    let pack_sample = |s: usize, dst: &mut [[f64; 2]]| {
        let base = 3 * s;
        for l in 0..nv {
            let lc = consts[l];
            let idx = l * stride + base;
            let g0 = gp[idx];
            let g1 = gp[idx + 1];
            let g2 = gp[idx + 2];
            if !g0.is_finite()
                || !g1.is_finite()
                || !g2.is_finite()
                || g0 < 0.0
                || g1 < 0.0
                || g2 < 0.0
            {
                dst[l] = [lc.sq_q, lc.sq_p];
                continue;
            }
            let gs = g0 + g1 + g2;
            if !gs.is_finite() || gs <= 0.0 {
                dst[l] = [lc.sq_q, lc.sq_p];
                continue;
            }
            let a_alt = (0.5 * g1 + g2) / gs;
            dst[l] = encode_hap_inv(a_alt, lc, err, c);
        }
    };

    #[cfg(feature = "parallel")]
    if n_samples >= 4 {
        use rayon::prelude::*;
        packed
            .par_chunks_mut(nv)
            .enumerate()
            .for_each(|(s, dst)| pack_sample(s, dst));
        return packed;
    }
    for (s, dst) in packed.chunks_mut(nv).enumerate() {
        pack_sample(s, dst);
    }
    packed
}

/// Call IBD segments from `(locus_idx, post)` hits collected in descending locus order.
/// Returns `true` if any qualifying merged segment contained an internal gap (so caller
/// should recompute exact full posteriors for that rare pair to match `call_segments` bit-for-bit).
fn call_segments_from_hits(
    i: usize,
    j: usize,
    hits_desc: &[(usize, f64)],
    positions: &[u64],
    map_cm: &[f64],
    opts: &AncIbdOptions,
    out: &mut Vec<AncIbdSegment>,
) -> bool {
    if hits_desc.is_empty() {
        return false;
    }
    let start_len = out.len();
    let mut iter = hits_desc.iter().rev();
    let &(first_l, first_p) = iter.next().unwrap();
    let mut cur_s = first_l;
    let mut cur_e = first_l;
    let mut max_p = first_p;
    let mut sum_p = first_p;
    let mut hit_count = 1usize;

    for &(l, p) in iter {
        if l == cur_e + 1 || map_cm[l] - map_cm[cur_e] <= opts.max_gap_cm {
            cur_e = l;
            if p > max_p {
                max_p = p;
            }
            sum_p += p;
            hit_count += 1;
        } else {
            let n_snps = cur_e - cur_s + 1;
            let len_cm = map_cm[cur_e] - map_cm[cur_s];
            if n_snps >= opts.min_snps && len_cm >= opts.min_cm {
                if hit_count != n_snps {
                    out.truncate(start_len);
                    return true;
                }
                out.push(AncIbdSegment {
                    sample_a: i,
                    sample_b: j,
                    start_idx: cur_s,
                    end_idx: cur_e,
                    start_pos: positions[cur_s],
                    end_pos: positions[cur_e],
                    start_cm: map_cm[cur_s],
                    end_cm: map_cm[cur_e],
                    length_cm: len_cm,
                    n_snps,
                    max_post: max_p,
                    mean_post: sum_p / n_snps as f64,
                });
            }
            cur_s = l;
            cur_e = l;
            max_p = p;
            sum_p = p;
            hit_count = 1;
        }
    }
    let n_snps = cur_e - cur_s + 1;
    let len_cm = map_cm[cur_e] - map_cm[cur_s];
    if n_snps >= opts.min_snps && len_cm >= opts.min_cm {
        if hit_count != n_snps {
            out.truncate(start_len);
            return true;
        }
        out.push(AncIbdSegment {
            sample_a: i,
            sample_b: j,
            start_idx: cur_s,
            end_idx: cur_e,
            start_pos: positions[cur_s],
            end_pos: positions[cur_e],
            start_cm: map_cm[cur_s],
            end_cm: map_cm[cur_e],
            length_cm: len_cm,
            n_snps,
            max_post: max_p,
            mean_post: sum_p / n_snps as f64,
        });
    }
    false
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

/// Full-posterior Forward–Backward over pre-packed sample-major unphased diploid `GP`
/// (rare fallback when a merged segment contains an internal gap).
#[inline]
#[allow(clippy::too_many_arguments)]
fn forward_backward_gp_packed(
    si: &[[f64; 2]],
    sj: &[[f64; 2]],
    trans: &[SymTransition],
    prior: [f64; 5],
    alpha: &mut [[f64; 5]],
    post_out: &mut [f64],
) {
    let m = trans.len();
    if m == 0 {
        return;
    }
    let si = &si[..m];
    let sj = &sj[..m];
    let alpha = &mut alpha[..m];
    let post_out = &mut post_out[..m];
    let mut cur = prior;
    {
        let [g0, g1] = si[0];
        let [h0, h1] = sj[0];
        let er = g0 * h0 + g1 * h1;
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
        alpha[0] = cur;
    }
    for l in 1..m {
        cur = trans[l].forward(cur);
        let [g0, g1] = si[l];
        let [h0, h1] = sj[l];
        let er = g0 * h0 + g1 * h1;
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
    for l in (1..m).rev() {
        let a = alpha[l];
        let g0 = a[0] * beta[0];
        let gi = a[1] * beta[1] + a[2] * beta[2] + a[3] * beta[3] + a[4] * beta[4];
        let tot = g0 + gi;
        post_out[l] = if tot > 0.0 { gi / tot } else { 0.0 };
        let [g0e, g1e] = si[l];
        let [h0e, h1e] = sj[l];
        let er = g0e * h0e + g1e * h1e;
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
    let a = alpha[0];
    let g0 = a[0] * beta[0];
    let gi = a[1] * beta[1] + a[2] * beta[2] + a[3] * beta[3] + a[4] * beta[4];
    let tot = g0 + gi;
    post_out[0] = if tot > 0.0 { gi / tot } else { 0.0 };
}

/// Branchless Forward–Backward over pre-packed sample-major phased haplotypes,
/// writing all per-marker posteriors into `post_out` (used by `ancibd_posteriors_hap`).
#[inline]
#[allow(clippy::too_many_arguments)]
fn forward_backward_hap_packed(
    si: &[[f64; 4]],
    sj: &[[f64; 4]],
    trans: &[SymTransition],
    prior: [f64; 5],
    alpha: &mut [[f64; 5]],
    post_out: &mut [f64],
) {
    let m = trans.len();
    if m == 0 {
        return;
    }
    let si = &si[..m];
    let sj = &sj[..m];
    let alpha = &mut alpha[..m];
    let post_out = &mut post_out[..m];
    let mut cur = prior;
    {
        let [u00, u01, u10, u11] = si[0];
        let [v00, v01, v10, v11] = sj[0];
        cur[1] *= u00 * v00 + u01 * v01;
        cur[2] *= u00 * v10 + u01 * v11;
        cur[3] *= u10 * v00 + u11 * v01;
        cur[4] *= u10 * v10 + u11 * v11;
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
        alpha[0] = cur;
    }
    for l in 1..m {
        cur = trans[l].forward(cur);
        let [u00, u01, u10, u11] = si[l];
        let [v00, v01, v10, v11] = sj[l];
        cur[1] *= u00 * v00 + u01 * v01;
        cur[2] *= u00 * v10 + u01 * v11;
        cur[3] *= u10 * v00 + u11 * v01;
        cur[4] *= u10 * v10 + u11 * v11;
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
    for l in (1..m).rev() {
        let a = alpha[l];
        let g0 = a[0] * beta[0];
        let gi = a[1] * beta[1] + a[2] * beta[2] + a[3] * beta[3] + a[4] * beta[4];
        let tot = g0 + gi;
        post_out[l] = if tot > 0.0 { gi / tot } else { 0.0 };
        let [u00, u01, u10, u11] = si[l];
        let [v00, v01, v10, v11] = sj[l];
        let e1 = u00 * v00 + u01 * v01;
        let e2 = u00 * v10 + u01 * v11;
        let e3 = u10 * v00 + u11 * v01;
        let e4 = u10 * v10 + u11 * v11;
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
    let a = alpha[0];
    let g0 = a[0] * beta[0];
    let gi = a[1] * beta[1] + a[2] * beta[2] + a[3] * beta[3] + a[4] * beta[4];
    let tot = g0 + gi;
    post_out[0] = if tot > 0.0 { gi / tot } else { 0.0 };
}

/// 2-pair lockstep Forward–Backward over pre-packed sample-major phased haplotypes.
/// Shares loads of `si[l]` and `trans[l]` across two target samples `(j0, j1)` and
/// exposes 2× independent FP dependency chains to saturate Apple M4 / modern OoO pipelines.
#[inline]
#[allow(clippy::too_many_arguments)]
fn forward_backward_hap_hits_x2(
    si: &[[f64; 4]],
    sj0: &[[f64; 4]],
    sj1: &[[f64; 4]],
    trans: &[SymTransition],
    prior: [f64; 5],
    post_thresh: f64,
    alpha_x2: &mut [[[f64; 2]; 5]],
    emit_x2: &mut [[[f64; 2]; 4]],
    hits0_desc: &mut Vec<(usize, f64)>,
    hits1_desc: &mut Vec<(usize, f64)>,
) {
    let m = trans.len();
    hits0_desc.clear();
    hits1_desc.clear();
    if m == 0 {
        return;
    }
    let si = &si[..m];
    let sj0 = &sj0[..m];
    let sj1 = &sj1[..m];
    let alpha_x2 = &mut alpha_x2[..m];
    let emit_x2 = &mut emit_x2[..m];
    let mut cur = [
        [prior[0], prior[0]],
        [prior[1], prior[1]],
        [prior[2], prior[2]],
        [prior[3], prior[3]],
        [prior[4], prior[4]],
    ];
    {
        let [u00, u01, u10, u11] = si[0];
        let [v00, v01, v10, v11] = sj0[0];
        let [w00, w01, w10, w11] = sj1[0];
        let e1_0 = u00 * v00 + u01 * v01;
        let e2_0 = u00 * v10 + u01 * v11;
        let e3_0 = u10 * v00 + u11 * v01;
        let e4_0 = u10 * v10 + u11 * v11;
        let e1_1 = u00 * w00 + u01 * w01;
        let e2_1 = u00 * w10 + u01 * w11;
        let e3_1 = u10 * w00 + u11 * w01;
        let e4_1 = u10 * w10 + u11 * w11;
        emit_x2[0] = [[e1_0, e1_1], [e2_0, e2_1], [e3_0, e3_1], [e4_0, e4_1]];
        cur[1][0] *= e1_0;
        cur[2][0] *= e2_0;
        cur[3][0] *= e3_0;
        cur[4][0] *= e4_0;
        cur[1][1] *= e1_1;
        cur[2][1] *= e2_1;
        cur[3][1] *= e3_1;
        cur[4][1] *= e4_1;
        let s0 = cur[0][0] + cur[1][0] + cur[2][0] + cur[3][0] + cur[4][0];
        let s1 = cur[0][1] + cur[1][1] + cur[2][1] + cur[3][1] + cur[4][1];
        if !(1e-100..=1e100).contains(&s0) {
            if s0 > 0.0 && s0.is_finite() {
                let inv = 1.0 / s0;
                for x in &mut cur {
                    x[0] *= inv;
                }
            } else {
                for (k, x) in cur.iter_mut().enumerate() {
                    x[0] = prior[k];
                }
            }
        }
        if !(1e-100..=1e100).contains(&s1) {
            if s1 > 0.0 && s1.is_finite() {
                let inv = 1.0 / s1;
                for x in &mut cur {
                    x[1] *= inv;
                }
            } else {
                for (k, x) in cur.iter_mut().enumerate() {
                    x[1] = prior[k];
                }
            }
        }
        alpha_x2[0] = cur;
    }
    for l in 1..m {
        cur = trans[l].forward_x2(cur);
        let [u00, u01, u10, u11] = si[l];
        let [v00, v01, v10, v11] = sj0[l];
        let [w00, w01, w10, w11] = sj1[l];
        let e1_0 = u00 * v00 + u01 * v01;
        let e2_0 = u00 * v10 + u01 * v11;
        let e3_0 = u10 * v00 + u11 * v01;
        let e4_0 = u10 * v10 + u11 * v11;
        let e1_1 = u00 * w00 + u01 * w01;
        let e2_1 = u00 * w10 + u01 * w11;
        let e3_1 = u10 * w00 + u11 * w01;
        let e4_1 = u10 * w10 + u11 * w11;
        emit_x2[l] = [[e1_0, e1_1], [e2_0, e2_1], [e3_0, e3_1], [e4_0, e4_1]];
        cur[1][0] *= e1_0;
        cur[2][0] *= e2_0;
        cur[3][0] *= e3_0;
        cur[4][0] *= e4_0;
        cur[1][1] *= e1_1;
        cur[2][1] *= e2_1;
        cur[3][1] *= e3_1;
        cur[4][1] *= e4_1;
        let s0 = cur[0][0] + cur[1][0] + cur[2][0] + cur[3][0] + cur[4][0];
        let s1 = cur[0][1] + cur[1][1] + cur[2][1] + cur[3][1] + cur[4][1];
        if !(1e-100..=1e100).contains(&s0) {
            if s0 > 0.0 && s0.is_finite() {
                let inv = 1.0 / s0;
                for x in &mut cur {
                    x[0] *= inv;
                }
            } else {
                for (k, x) in cur.iter_mut().enumerate() {
                    x[0] = prior[k];
                }
            }
        }
        if !(1e-100..=1e100).contains(&s1) {
            if s1 > 0.0 && s1.is_finite() {
                let inv = 1.0 / s1;
                for x in &mut cur {
                    x[1] *= inv;
                }
            } else {
                for (k, x) in cur.iter_mut().enumerate() {
                    x[1] = prior[k];
                }
            }
        }
        alpha_x2[l] = cur;
    }

    let lhs_w = 1.0 - post_thresh + 1e-12;
    let rhs_w = (post_thresh - 1e-12).max(0.0);
    let mut beta = [[1.0f64; 2]; 5];
    for l in (1..m).rev() {
        let a = alpha_x2[l];
        let g0_0 = a[0][0] * beta[0][0];
        let gi_0 = a[1][0] * beta[1][0]
            + a[2][0] * beta[2][0]
            + a[3][0] * beta[3][0]
            + a[4][0] * beta[4][0];
        let g0_1 = a[0][1] * beta[0][1];
        let gi_1 = a[1][1] * beta[1][1]
            + a[2][1] * beta[2][1]
            + a[3][1] * beta[3][1]
            + a[4][1] * beta[4][1];
        if gi_0 * lhs_w >= g0_0 * rhs_w {
            let tot = g0_0 + gi_0;
            let p_ibd = if tot > 0.0 { gi_0 / tot } else { 0.0 };
            if p_ibd >= post_thresh {
                hits0_desc.push((l, p_ibd));
            }
        }
        if gi_1 * lhs_w >= g0_1 * rhs_w {
            let tot = g0_1 + gi_1;
            let p_ibd = if tot > 0.0 { gi_1 / tot } else { 0.0 };
            if p_ibd >= post_thresh {
                hits1_desc.push((l, p_ibd));
            }
        }
        let em = emit_x2[l];
        let eb = [
            beta[0],
            [em[0][0] * beta[1][0], em[0][1] * beta[1][1]],
            [em[1][0] * beta[2][0], em[1][1] * beta[2][1]],
            [em[2][0] * beta[3][0], em[2][1] * beta[3][1]],
            [em[3][0] * beta[4][0], em[3][1] * beta[4][1]],
        ];
        let mut next_b = trans[l].backward_x2(eb);
        let s0 = next_b[0][0] + next_b[1][0] + next_b[2][0] + next_b[3][0] + next_b[4][0];
        let s1 = next_b[0][1] + next_b[1][1] + next_b[2][1] + next_b[3][1] + next_b[4][1];
        if !(1e-100..=1e100).contains(&s0) {
            if s0 > 0.0 && s0.is_finite() {
                let inv = 1.0 / s0;
                for x in &mut next_b {
                    x[0] *= inv;
                }
            } else {
                for x in &mut next_b {
                    x[0] = 1.0;
                }
            }
        }
        if !(1e-100..=1e100).contains(&s1) {
            if s1 > 0.0 && s1.is_finite() {
                let inv = 1.0 / s1;
                for x in &mut next_b {
                    x[1] *= inv;
                }
            } else {
                for x in &mut next_b {
                    x[1] = 1.0;
                }
            }
        }
        beta = next_b;
    }
    let a = alpha_x2[0];
    let g0_0 = a[0][0] * beta[0][0];
    let gi_0 =
        a[1][0] * beta[1][0] + a[2][0] * beta[2][0] + a[3][0] * beta[3][0] + a[4][0] * beta[4][0];
    let g0_1 = a[0][1] * beta[0][1];
    let gi_1 =
        a[1][1] * beta[1][1] + a[2][1] * beta[2][1] + a[3][1] * beta[3][1] + a[4][1] * beta[4][1];
    if gi_0 * lhs_w >= g0_0 * rhs_w {
        let tot = g0_0 + gi_0;
        let p_ibd = if tot > 0.0 { gi_0 / tot } else { 0.0 };
        if p_ibd >= post_thresh {
            hits0_desc.push((0, p_ibd));
        }
    }
    if gi_1 * lhs_w >= g0_1 * rhs_w {
        let tot = g0_1 + gi_1;
        let p_ibd = if tot > 0.0 { gi_1 / tot } else { 0.0 };
        if p_ibd >= post_thresh {
            hits1_desc.push((0, p_ibd));
        }
    }
}

/// 2-pair lockstep Forward–Backward over pre-packed sample-major unphased diploid `GP`.
#[inline]
#[allow(clippy::too_many_arguments)]
fn forward_backward_gp_hits_x2(
    si: &[[f64; 2]],
    sj0: &[[f64; 2]],
    sj1: &[[f64; 2]],
    trans: &[SymTransition],
    prior: [f64; 5],
    post_thresh: f64,
    alpha_x2: &mut [[[f64; 2]; 5]],
    emit_x2: &mut [[f64; 2]],
    hits0_desc: &mut Vec<(usize, f64)>,
    hits1_desc: &mut Vec<(usize, f64)>,
) {
    let m = trans.len();
    hits0_desc.clear();
    hits1_desc.clear();
    if m == 0 {
        return;
    }
    let si = &si[..m];
    let sj0 = &sj0[..m];
    let sj1 = &sj1[..m];
    let alpha_x2 = &mut alpha_x2[..m];
    let emit_x2 = &mut emit_x2[..m];
    let mut cur = [
        [prior[0], prior[0]],
        [prior[1], prior[1]],
        [prior[2], prior[2]],
        [prior[3], prior[3]],
        [prior[4], prior[4]],
    ];
    {
        let [g0, g1] = si[0];
        let [h00, h01] = sj0[0];
        let [h10, h11] = sj1[0];
        let er0 = g0 * h00 + g1 * h01;
        let er1 = g0 * h10 + g1 * h11;
        emit_x2[0] = [er0, er1];
        for x in &mut cur[1..5] {
            x[0] *= er0;
            x[1] *= er1;
        }
        let s0 = cur[0][0] + cur[1][0] + cur[2][0] + cur[3][0] + cur[4][0];
        let s1 = cur[0][1] + cur[1][1] + cur[2][1] + cur[3][1] + cur[4][1];
        if !(1e-100..=1e100).contains(&s0) {
            if s0 > 0.0 && s0.is_finite() {
                let inv = 1.0 / s0;
                for x in &mut cur {
                    x[0] *= inv;
                }
            } else {
                for (k, x) in cur.iter_mut().enumerate() {
                    x[0] = prior[k];
                }
            }
        }
        if !(1e-100..=1e100).contains(&s1) {
            if s1 > 0.0 && s1.is_finite() {
                let inv = 1.0 / s1;
                for x in &mut cur {
                    x[1] *= inv;
                }
            } else {
                for (k, x) in cur.iter_mut().enumerate() {
                    x[1] = prior[k];
                }
            }
        }
        alpha_x2[0] = cur;
    }
    for l in 1..m {
        cur = trans[l].forward_x2(cur);
        let [g0, g1] = si[l];
        let [h00, h01] = sj0[l];
        let [h10, h11] = sj1[l];
        let er0 = g0 * h00 + g1 * h01;
        let er1 = g0 * h10 + g1 * h11;
        emit_x2[l] = [er0, er1];
        for x in &mut cur[1..5] {
            x[0] *= er0;
            x[1] *= er1;
        }
        let s0 = cur[0][0] + cur[1][0] + cur[2][0] + cur[3][0] + cur[4][0];
        let s1 = cur[0][1] + cur[1][1] + cur[2][1] + cur[3][1] + cur[4][1];
        if !(1e-100..=1e100).contains(&s0) {
            if s0 > 0.0 && s0.is_finite() {
                let inv = 1.0 / s0;
                for x in &mut cur {
                    x[0] *= inv;
                }
            } else {
                for (k, x) in cur.iter_mut().enumerate() {
                    x[0] = prior[k];
                }
            }
        }
        if !(1e-100..=1e100).contains(&s1) {
            if s1 > 0.0 && s1.is_finite() {
                let inv = 1.0 / s1;
                for x in &mut cur {
                    x[1] *= inv;
                }
            } else {
                for (k, x) in cur.iter_mut().enumerate() {
                    x[1] = prior[k];
                }
            }
        }
        alpha_x2[l] = cur;
    }

    let lhs_w = 1.0 - post_thresh + 1e-12;
    let rhs_w = (post_thresh - 1e-12).max(0.0);
    let mut beta = [[1.0f64; 2]; 5];
    for l in (1..m).rev() {
        let a = alpha_x2[l];
        let g0_0 = a[0][0] * beta[0][0];
        let gi_0 = a[1][0] * beta[1][0]
            + a[2][0] * beta[2][0]
            + a[3][0] * beta[3][0]
            + a[4][0] * beta[4][0];
        let g0_1 = a[0][1] * beta[0][1];
        let gi_1 = a[1][1] * beta[1][1]
            + a[2][1] * beta[2][1]
            + a[3][1] * beta[3][1]
            + a[4][1] * beta[4][1];
        if gi_0 * lhs_w >= g0_0 * rhs_w {
            let tot = g0_0 + gi_0;
            let p_ibd = if tot > 0.0 { gi_0 / tot } else { 0.0 };
            if p_ibd >= post_thresh {
                hits0_desc.push((l, p_ibd));
            }
        }
        if gi_1 * lhs_w >= g0_1 * rhs_w {
            let tot = g0_1 + gi_1;
            let p_ibd = if tot > 0.0 { gi_1 / tot } else { 0.0 };
            if p_ibd >= post_thresh {
                hits1_desc.push((l, p_ibd));
            }
        }
        let [er0, er1] = emit_x2[l];
        let eb = [
            beta[0],
            [er0 * beta[1][0], er1 * beta[1][1]],
            [er0 * beta[2][0], er1 * beta[2][1]],
            [er0 * beta[3][0], er1 * beta[3][1]],
            [er0 * beta[4][0], er1 * beta[4][1]],
        ];
        let mut next_b = trans[l].backward_x2(eb);
        let s0 = next_b[0][0] + next_b[1][0] + next_b[2][0] + next_b[3][0] + next_b[4][0];
        let s1 = next_b[0][1] + next_b[1][1] + next_b[2][1] + next_b[3][1] + next_b[4][1];
        if !(1e-100..=1e100).contains(&s0) {
            if s0 > 0.0 && s0.is_finite() {
                let inv = 1.0 / s0;
                for x in &mut next_b {
                    x[0] *= inv;
                }
            } else {
                for x in &mut next_b {
                    x[0] = 1.0;
                }
            }
        }
        if !(1e-100..=1e100).contains(&s1) {
            if s1 > 0.0 && s1.is_finite() {
                let inv = 1.0 / s1;
                for x in &mut next_b {
                    x[1] *= inv;
                }
            } else {
                for x in &mut next_b {
                    x[1] = 1.0;
                }
            }
        }
        beta = next_b;
    }
    let a = alpha_x2[0];
    let g0_0 = a[0][0] * beta[0][0];
    let gi_0 =
        a[1][0] * beta[1][0] + a[2][0] * beta[2][0] + a[3][0] * beta[3][0] + a[4][0] * beta[4][0];
    let g0_1 = a[0][1] * beta[0][1];
    let gi_1 =
        a[1][1] * beta[1][1] + a[2][1] * beta[2][1] + a[3][1] * beta[3][1] + a[4][1] * beta[4][1];
    if gi_0 * lhs_w >= g0_0 * rhs_w {
        let tot = g0_0 + gi_0;
        let p_ibd = if tot > 0.0 { gi_0 / tot } else { 0.0 };
        if p_ibd >= post_thresh {
            hits0_desc.push((0, p_ibd));
        }
    }
    if gi_1 * lhs_w >= g0_1 * rhs_w {
        let tot = g0_1 + gi_1;
        let p_ibd = if tot > 0.0 { gi_1 / tot } else { 0.0 };
        if p_ibd >= post_thresh {
            hits1_desc.push((0, p_ibd));
        }
    }
}

/// Sparse-hit Forward–Backward over pre-packed sample-major phased haplotypes.
/// Reuses `alpha` and `emit` scratch buffers, eliminates the `post` buffer, and skips
/// ~99% of backward-pass FP divisions by testing `gi * lhs_w >= g0 * rhs_w` before dividing.
#[inline]
#[allow(clippy::too_many_arguments)]
fn forward_backward_hap_hits(
    si: &[[f64; 4]],
    sj: &[[f64; 4]],
    trans: &[SymTransition],
    prior: [f64; 5],
    post_thresh: f64,
    alpha: &mut [[f64; 5]],
    emit: &mut [[f64; 4]],
    hits_desc: &mut Vec<(usize, f64)>,
) {
    let m = trans.len();
    hits_desc.clear();
    if m == 0 {
        return;
    }
    let si = &si[..m];
    let sj = &sj[..m];
    let alpha = &mut alpha[..m];
    let emit = &mut emit[..m];
    let mut cur = prior;
    {
        let [u00, u01, u10, u11] = si[0];
        let [v00, v01, v10, v11] = sj[0];
        let e1 = u00 * v00 + u01 * v01;
        let e2 = u00 * v10 + u01 * v11;
        let e3 = u10 * v00 + u11 * v01;
        let e4 = u10 * v10 + u11 * v11;
        emit[0] = [e1, e2, e3, e4];
        cur[1] *= e1;
        cur[2] *= e2;
        cur[3] *= e3;
        cur[4] *= e4;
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
        alpha[0] = cur;
    }
    for l in 1..m {
        cur = trans[l].forward(cur);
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

    // Division-free conservative filter: `gi / (g0 + gi) >= post_thresh` implies
    // `gi * (1 - post_thresh + eps) >= g0 * (post_thresh - eps)` (for `post_thresh > 0`).
    let lhs_w = 1.0 - post_thresh + 1e-12;
    let rhs_w = (post_thresh - 1e-12).max(0.0);
    let mut beta = [1.0f64; 5];
    for l in (1..m).rev() {
        let a = alpha[l];
        let g0 = a[0] * beta[0];
        let gi = a[1] * beta[1] + a[2] * beta[2] + a[3] * beta[3] + a[4] * beta[4];
        if gi * lhs_w >= g0 * rhs_w {
            let tot = g0 + gi;
            let p_ibd = if tot > 0.0 { gi / tot } else { 0.0 };
            if p_ibd >= post_thresh {
                hits_desc.push((l, p_ibd));
            }
        }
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
    let a = alpha[0];
    let g0 = a[0] * beta[0];
    let gi = a[1] * beta[1] + a[2] * beta[2] + a[3] * beta[3] + a[4] * beta[4];
    if gi * lhs_w >= g0 * rhs_w {
        let tot = g0 + gi;
        let p_ibd = if tot > 0.0 { gi / tot } else { 0.0 };
        if p_ibd >= post_thresh {
            hits_desc.push((0, p_ibd));
        }
    }
}

/// Sparse-hit Forward–Backward over pre-packed sample-major unphased diploid `GP`.
#[inline]
#[allow(clippy::too_many_arguments)]
fn forward_backward_gp_hits(
    si: &[[f64; 2]],
    sj: &[[f64; 2]],
    trans: &[SymTransition],
    prior: [f64; 5],
    post_thresh: f64,
    alpha: &mut [[f64; 5]],
    emit: &mut [f64],
    hits_desc: &mut Vec<(usize, f64)>,
) {
    let m = trans.len();
    hits_desc.clear();
    if m == 0 {
        return;
    }
    let si = &si[..m];
    let sj = &sj[..m];
    let alpha = &mut alpha[..m];
    let emit = &mut emit[..m];
    let mut cur = prior;
    {
        let [g0, g1] = si[0];
        let [h0, h1] = sj[0];
        let er = g0 * h0 + g1 * h1;
        emit[0] = er;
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
        alpha[0] = cur;
    }
    for l in 1..m {
        cur = trans[l].forward(cur);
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

    let lhs_w = 1.0 - post_thresh + 1e-12;
    let rhs_w = (post_thresh - 1e-12).max(0.0);
    let mut beta = [1.0f64; 5];
    for l in (1..m).rev() {
        let a = alpha[l];
        let g0 = a[0] * beta[0];
        let gi = a[1] * beta[1] + a[2] * beta[2] + a[3] * beta[3] + a[4] * beta[4];
        if gi * lhs_w >= g0 * rhs_w {
            let tot = g0 + gi;
            let p_ibd = if tot > 0.0 { gi / tot } else { 0.0 };
            if p_ibd >= post_thresh {
                hits_desc.push((l, p_ibd));
            }
        }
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
    let a = alpha[0];
    let g0 = a[0] * beta[0];
    let gi = a[1] * beta[1] + a[2] * beta[2] + a[3] * beta[3] + a[4] * beta[4];
    if gi * lhs_w >= g0 * rhs_w {
        let tot = g0 + gi;
        let p_ibd = if tot > 0.0 { gi / tot } else { 0.0 };
        if p_ibd >= post_thresh {
            hits_desc.push((0, p_ibd));
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
fn mean_valid_hap_values(row: &[f64]) -> f64 {
    use core::arch::aarch64::*;
    // SAFETY: pure NEON register ops and bounds-checked 8-element loop (`row.len() - i >= 8`).
    // Bit test `bits <= 0x3ff0_0000_0000_0000 || bits == 0x8000_0000_0000_0000` is exact for
    // `u.is_finite() && (0.0..=1.0).contains(&u)`.
    unsafe {
        let zero = vdupq_n_f64(0.0);
        let one_bits = vdupq_n_u64(0x3ff0_0000_0000_0000);
        let neg_zero_bits = vdupq_n_u64(0x8000_0000_0000_0000);
        let (mut sum0, mut sum1, mut sum2, mut sum3) = (zero, zero, zero, zero);
        let (mut c0, mut c1, mut c2, mut c3) = (
            vdupq_n_u64(0),
            vdupq_n_u64(0),
            vdupq_n_u64(0),
            vdupq_n_u64(0),
        );
        let mut i = 0usize;
        while row.len() - i >= 8 {
            let b0 = vreinterpretq_u64_f64(vld1q_f64(row.as_ptr().add(i)));
            let b1 = vreinterpretq_u64_f64(vld1q_f64(row.as_ptr().add(i + 2)));
            let b2 = vreinterpretq_u64_f64(vld1q_f64(row.as_ptr().add(i + 4)));
            let b3 = vreinterpretq_u64_f64(vld1q_f64(row.as_ptr().add(i + 6)));
            let m0 = vorrq_u64(vcleq_u64(b0, one_bits), vceqq_u64(b0, neg_zero_bits));
            let m1 = vorrq_u64(vcleq_u64(b1, one_bits), vceqq_u64(b1, neg_zero_bits));
            let m2 = vorrq_u64(vcleq_u64(b2, one_bits), vceqq_u64(b2, neg_zero_bits));
            let m3 = vorrq_u64(vcleq_u64(b3, one_bits), vceqq_u64(b3, neg_zero_bits));
            sum0 = vaddq_f64(sum0, vreinterpretq_f64_u64(vandq_u64(b0, m0)));
            sum1 = vaddq_f64(sum1, vreinterpretq_f64_u64(vandq_u64(b1, m1)));
            sum2 = vaddq_f64(sum2, vreinterpretq_f64_u64(vandq_u64(b2, m2)));
            sum3 = vaddq_f64(sum3, vreinterpretq_f64_u64(vandq_u64(b3, m3)));
            c0 = vaddq_u64(c0, vshrq_n_u64::<63>(m0));
            c1 = vaddq_u64(c1, vshrq_n_u64::<63>(m1));
            c2 = vaddq_u64(c2, vshrq_n_u64::<63>(m2));
            c3 = vaddq_u64(c3, vshrq_n_u64::<63>(m3));
            i += 8;
        }
        let mut s = vaddvq_f64(vaddq_f64(vaddq_f64(sum0, sum1), vaddq_f64(sum2, sum3)));
        let mut c = vaddvq_u64(vaddq_u64(vaddq_u64(c0, c1), vaddq_u64(c2, c3)));
        while i < row.len() {
            let u = row[i];
            if u.is_finite() && (0.0..=1.0).contains(&u) {
                s += u;
                c += 1;
            }
            i += 1;
        }
        if c == 0 { 0.5 } else { s / c as f64 }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn mean_valid_hap_values_avx2(row: &[f64]) -> f64 {
    use core::arch::x86_64::*;
    let zero = _mm256_setzero_pd();
    let one = _mm256_set1_pd(1.0);
    let max_f = _mm256_set1_pd(f64::MAX);
    let mut sum0 = zero;
    let mut sum1 = zero;
    let mut cnt0 = _mm256_setzero_si256();
    let mut cnt1 = _mm256_setzero_si256();
    let mut i = 0usize;
    while row.len() - i >= 8 {
        // SAFETY: `row.len() - i >= 8`.
        unsafe {
            let x0 = _mm256_loadu_pd(row.as_ptr().add(i));
            let x1 = _mm256_loadu_pd(row.as_ptr().add(i + 4));
            let m0 = _mm256_and_pd(
                _mm256_and_pd(
                    _mm256_cmp_pd::<_CMP_GE_OQ>(x0, zero),
                    _mm256_cmp_pd::<_CMP_LE_OQ>(x0, one),
                ),
                _mm256_cmp_pd::<_CMP_LE_OQ>(x0, max_f),
            );
            let m1 = _mm256_and_pd(
                _mm256_and_pd(
                    _mm256_cmp_pd::<_CMP_GE_OQ>(x1, zero),
                    _mm256_cmp_pd::<_CMP_LE_OQ>(x1, one),
                ),
                _mm256_cmp_pd::<_CMP_LE_OQ>(x1, max_f),
            );
            sum0 = _mm256_add_pd(sum0, _mm256_and_pd(x0, m0));
            sum1 = _mm256_add_pd(sum1, _mm256_and_pd(x1, m1));
            // True lanes are all-1s (`-1` as `i64`), so subtracting increments count.
            cnt0 = _mm256_sub_epi64(cnt0, _mm256_castpd_si256(m0));
            cnt1 = _mm256_sub_epi64(cnt1, _mm256_castpd_si256(m1));
        }
        i += 8;
    }
    let mut sl = [0.0f64; 4];
    let mut cl = [0u64; 4];
    // SAFETY: local 4-element arrays hold 32 bytes.
    unsafe {
        _mm256_storeu_pd(sl.as_mut_ptr(), _mm256_add_pd(sum0, sum1));
        _mm256_storeu_si256(
            cl.as_mut_ptr().cast::<__m256i>(),
            _mm256_add_epi64(cnt0, cnt1),
        );
    }
    let mut s = sl.into_iter().sum::<f64>();
    let mut c = cl.into_iter().sum::<u64>() as usize;
    while i < row.len() {
        let u = row[i];
        if u.is_finite() && (0.0..=1.0).contains(&u) {
            s += u;
            c += 1;
        }
        i += 1;
    }
    if c == 0 { 0.5 } else { s / c as f64 }
}

/// Resolve per-variant allele frequencies from `hap_probs` (using NEON bit-range filtering
/// on `aarch64`, discovered with `ideavolve`, task `ancibd_resolve_af_hap`, 2.59x holdout,
/// and AVX2 on `x86_64`).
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
    let upper = 1.0 - min_af;
    #[cfg(target_arch = "x86_64")]
    let use_avx2 = std::arch::is_x86_feature_detected!("avx2");
    let mut out = Vec::with_capacity(n_variants);
    for l in 0..n_variants {
        let row = &hap_probs[l * stride..(l + 1) * stride];
        #[cfg(target_arch = "aarch64")]
        let p = mean_valid_hap_values(row);
        #[cfg(target_arch = "x86_64")]
        let p = if use_avx2 {
            // SAFETY: runtime-verified `avx2` support above.
            unsafe { mean_valid_hap_values_avx2(row) }
        } else {
            let mut s = 0.0f64;
            let mut c = 0usize;
            for &u in row {
                if u.is_finite() && (0.0..=1.0).contains(&u) {
                    s += u;
                    c += 1;
                }
            }
            if c > 0 { s / c as f64 } else { 0.5 }
        };
        #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
        let p = {
            let mut s = 0.0f64;
            let mut c = 0usize;
            for &u in row {
                if u.is_finite() && (0.0..=1.0).contains(&u) {
                    s += u;
                    c += 1;
                }
            }
            if c > 0 { s / c as f64 } else { 0.5 }
        };
        out.push(p.clamp(min_af, upper));
    }
    Ok(out)
}

#[cfg(target_arch = "aarch64")]
#[inline]
fn resolve_af_gp_row_neon(row: &[f64]) -> (f64, usize) {
    use core::arch::aarch64::*;
    let mut i = 0usize;
    // SAFETY: pure NEON register initialization; loops only read inside `0..row.len()`.
    unsafe {
        let (zero, max, two) = (vdupq_n_f64(0.0), vdupq_n_f64(f64::MAX), vdupq_n_f64(2.0));
        let (mut s0, mut s1, mut s2, mut s3) = (zero, zero, zero, zero);
        let (mut c0, mut c1, mut c2, mut c3) = (
            vdupq_n_u64(0),
            vdupq_n_u64(0),
            vdupq_n_u64(0),
            vdupq_n_u64(0),
        );
        macro_rules! step {
            ($off:expr, $sum:ident, $cnt:ident) => {{
                let t = vld3q_f64(row.as_ptr().add($off));
                let total = vaddq_f64(vaddq_f64(t.0, t.1), t.2);
                let valid = vandq_u64(
                    vandq_u64(vcgeq_f64(t.0, zero), vcgeq_f64(t.1, zero)),
                    vandq_u64(
                        vcgeq_f64(t.2, zero),
                        vandq_u64(vcgtq_f64(total, zero), vcleq_f64(total, max)),
                    ),
                );
                let ratio = vdivq_f64(vaddq_f64(t.1, vmulq_n_f64(t.2, 2.0)), vmulq_f64(two, total));
                $sum = vaddq_f64($sum, vbslq_f64(valid, ratio, zero));
                $cnt = vaddq_u64($cnt, vshrq_n_u64::<63>(valid));
            }};
        }
        while row.len() - i >= 24 {
            step!(i, s0, c0);
            step!(i + 6, s1, c1);
            step!(i + 12, s2, c2);
            step!(i + 18, s3, c3);
            i += 24;
        }
        let mut sum = vaddvq_f64(vaddq_f64(vaddq_f64(s0, s1), vaddq_f64(s2, s3)));
        let mut count = vaddvq_u64(vaddq_u64(vaddq_u64(c0, c1), vaddq_u64(c2, c3))) as usize;
        while row.len() - i >= 6 {
            let t = vld3q_f64(row.as_ptr().add(i));
            let total = vaddq_f64(vaddq_f64(t.0, t.1), t.2);
            let valid = vandq_u64(
                vandq_u64(vcgeq_f64(t.0, zero), vcgeq_f64(t.1, zero)),
                vandq_u64(
                    vcgeq_f64(t.2, zero),
                    vandq_u64(vcgtq_f64(total, zero), vcleq_f64(total, max)),
                ),
            );
            let ratio = vdivq_f64(vaddq_f64(t.1, vmulq_n_f64(t.2, 2.0)), vmulq_f64(two, total));
            sum += vaddvq_f64(vbslq_f64(valid, ratio, zero));
            count += vaddvq_u64(vshrq_n_u64::<63>(valid)) as usize;
            i += 6;
        }
        while i + 3 <= row.len() {
            let (p0, p1, p2) = (row[i], row[i + 1], row[i + 2]);
            let tot = p0 + p1 + p2;
            if p0 >= 0.0 && p1 >= 0.0 && p2 >= 0.0 && tot > 0.0 && tot.is_finite() {
                sum += (p1 + 2.0 * p2) / (2.0 * tot);
                count += 1;
            }
            i += 3;
        }
        (sum, count)
    }
}

/// Resolve per-variant allele frequencies from diploid genotype posteriors `gp`
/// (using 4x unrolled NEON `vld3q_f64` on `aarch64`, discovered with `ideavolve`,
/// task `ancibd_resolve_af_gp`, 1.76x holdout).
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
    let upper = 1.0 - min_af;
    let mut out = Vec::with_capacity(n_variants);
    for l in 0..n_variants {
        let row = &gp[l * stride..(l + 1) * stride];
        #[cfg(target_arch = "aarch64")]
        let (s, c) = resolve_af_gp_row_neon(row);
        #[cfg(not(target_arch = "aarch64"))]
        let (s, c) = {
            let mut s = 0.0f64;
            let mut c = 0usize;
            for chunk in row.as_chunks::<3>().0 {
                let tot = chunk[0] + chunk[1] + chunk[2];
                if chunk.iter().all(|x| x.is_finite() && *x >= 0.0) && tot > 0.0 && tot.is_finite()
                {
                    s += (chunk[1] + 2.0 * chunk[2]) / (2.0 * tot);
                    c += 1;
                }
            }
            (s, c)
        };
        let p = if c > 0 { s / c as f64 } else { 0.5 };
        out.push(p.clamp(min_af, upper));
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
        .checked_mul(n_samples.checked_mul(2).ok_or("hap_probs shape overflow")?)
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
    let mut post = vec![0.0f64; nv];
    forward_backward_hap_packed(&si, &sj, &trans, prior, &mut alpha, &mut post);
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
        .checked_mul(n_samples.checked_mul(2).ok_or("hap_probs shape overflow")?)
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

    struct HapScratch {
        alpha: Vec<[f64; 5]>,
        emit: Vec<[f64; 4]>,
        alpha_x2: Vec<[[f64; 2]; 5]>,
        emit_x2: Vec<[[f64; 2]; 4]>,
        hits0: Vec<(usize, f64)>,
        hits1: Vec<(usize, f64)>,
    }
    let make_scratch = || HapScratch {
        alpha: vec![[0.0f64; 5]; nv],
        emit: vec![[0.0f64; 4]; nv],
        alpha_x2: vec![[[0.0f64; 2]; 5]; nv],
        emit_x2: vec![[[0.0f64; 2]; 4]; nv],
        hits0: Vec::new(),
        hits1: Vec::new(),
    };

    let run_i = |scratch: &mut HapScratch, i: usize| -> Vec<AncIbdSegment> {
        let mut local = Vec::new();
        let si = &packed[i * nv..(i + 1) * nv];
        let mut j = i + 1;
        while j + 1 < n_samples {
            let sj0 = &packed[j * nv..(j + 1) * nv];
            let sj1 = &packed[(j + 1) * nv..(j + 2) * nv];
            forward_backward_hap_hits_x2(
                si,
                sj0,
                sj1,
                &trans,
                prior,
                options.post_thresh,
                &mut scratch.alpha_x2,
                &mut scratch.emit_x2,
                &mut scratch.hits0,
                &mut scratch.hits1,
            );
            if !scratch.hits0.is_empty()
                && call_segments_from_hits(
                    i,
                    j,
                    &scratch.hits0,
                    positions,
                    map_cm,
                    &options,
                    &mut local,
                )
            {
                let mut post = vec![0.0f64; nv];
                forward_backward_hap_packed(si, sj0, &trans, prior, &mut scratch.alpha, &mut post);
                call_segments(i, j, &post, positions, map_cm, &options, &mut local);
            }
            if !scratch.hits1.is_empty()
                && call_segments_from_hits(
                    i,
                    j + 1,
                    &scratch.hits1,
                    positions,
                    map_cm,
                    &options,
                    &mut local,
                )
            {
                let mut post = vec![0.0f64; nv];
                forward_backward_hap_packed(si, sj1, &trans, prior, &mut scratch.alpha, &mut post);
                call_segments(i, j + 1, &post, positions, map_cm, &options, &mut local);
            }
            j += 2;
        }
        if j < n_samples {
            let sj = &packed[j * nv..(j + 1) * nv];
            forward_backward_hap_hits(
                si,
                sj,
                &trans,
                prior,
                options.post_thresh,
                &mut scratch.alpha,
                &mut scratch.emit,
                &mut scratch.hits0,
            );
            if !scratch.hits0.is_empty()
                && call_segments_from_hits(
                    i,
                    j,
                    &scratch.hits0,
                    positions,
                    map_cm,
                    &options,
                    &mut local,
                )
            {
                let mut post = vec![0.0f64; nv];
                forward_backward_hap_packed(si, sj, &trans, prior, &mut scratch.alpha, &mut post);
                call_segments(i, j, &post, positions, map_cm, &options, &mut local);
            }
        }
        pb.inc((n_samples - 1 - i) as u64);
        local
    };

    #[cfg(feature = "parallel")]
    if n_samples >= 4 {
        use rayon::prelude::*;
        let chunks: Vec<Vec<AncIbdSegment>> = (0..n_samples - 1)
            .into_par_iter()
            .map_init(make_scratch, run_i)
            .collect();
        return Ok(chunks.into_iter().flatten().collect());
    }
    let mut scratch = make_scratch();
    let mut out = Vec::new();
    for i in 0..n_samples - 1 {
        out.extend(run_i(&mut scratch, i));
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
        .checked_mul(n_samples.checked_mul(3).ok_or("GP array shape overflow")?)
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

    struct GpScratch {
        alpha: Vec<[f64; 5]>,
        emit: Vec<f64>,
        alpha_x2: Vec<[[f64; 2]; 5]>,
        emit_x2: Vec<[f64; 2]>,
        hits0: Vec<(usize, f64)>,
        hits1: Vec<(usize, f64)>,
    }
    let make_scratch = || GpScratch {
        alpha: vec![[0.0f64; 5]; nv],
        emit: vec![0.0f64; nv],
        alpha_x2: vec![[[0.0f64; 2]; 5]; nv],
        emit_x2: vec![[0.0f64; 2]; nv],
        hits0: Vec::new(),
        hits1: Vec::new(),
    };

    let run_i = |scratch: &mut GpScratch, i: usize| -> Vec<AncIbdSegment> {
        let mut local = Vec::new();
        let si = &packed[i * nv..(i + 1) * nv];
        let mut j = i + 1;
        while j + 1 < n_samples {
            let sj0 = &packed[j * nv..(j + 1) * nv];
            let sj1 = &packed[(j + 1) * nv..(j + 2) * nv];
            forward_backward_gp_hits_x2(
                si,
                sj0,
                sj1,
                &trans,
                prior,
                options.post_thresh,
                &mut scratch.alpha_x2,
                &mut scratch.emit_x2,
                &mut scratch.hits0,
                &mut scratch.hits1,
            );
            if !scratch.hits0.is_empty()
                && call_segments_from_hits(
                    i,
                    j,
                    &scratch.hits0,
                    positions,
                    map_cm,
                    &options,
                    &mut local,
                )
            {
                let mut post = vec![0.0f64; nv];
                forward_backward_gp_packed(si, sj0, &trans, prior, &mut scratch.alpha, &mut post);
                call_segments(i, j, &post, positions, map_cm, &options, &mut local);
            }
            if !scratch.hits1.is_empty()
                && call_segments_from_hits(
                    i,
                    j + 1,
                    &scratch.hits1,
                    positions,
                    map_cm,
                    &options,
                    &mut local,
                )
            {
                let mut post = vec![0.0f64; nv];
                forward_backward_gp_packed(si, sj1, &trans, prior, &mut scratch.alpha, &mut post);
                call_segments(i, j + 1, &post, positions, map_cm, &options, &mut local);
            }
            j += 2;
        }
        if j < n_samples {
            let sj = &packed[j * nv..(j + 1) * nv];
            forward_backward_gp_hits(
                si,
                sj,
                &trans,
                prior,
                options.post_thresh,
                &mut scratch.alpha,
                &mut scratch.emit,
                &mut scratch.hits0,
            );
            if !scratch.hits0.is_empty()
                && call_segments_from_hits(
                    i,
                    j,
                    &scratch.hits0,
                    positions,
                    map_cm,
                    &options,
                    &mut local,
                )
            {
                let mut post = vec![0.0f64; nv];
                forward_backward_gp_packed(si, sj, &trans, prior, &mut scratch.alpha, &mut post);
                call_segments(i, j, &post, positions, map_cm, &options, &mut local);
            }
        }
        pb.inc((n_samples - 1 - i) as u64);
        local
    };

    #[cfg(feature = "parallel")]
    if n_samples >= 4 {
        use rayon::prelude::*;
        let chunks: Vec<Vec<AncIbdSegment>> = (0..n_samples - 1)
            .into_par_iter()
            .map_init(make_scratch, run_i)
            .collect();
        return Ok(chunks.into_iter().flatten().collect());
    }
    let mut scratch = make_scratch();
    let mut out = Vec::new();
    for i in 0..n_samples - 1 {
        out.extend(run_i(&mut scratch, i));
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

    #[test]
    fn sparse_hits_match_full_posteriors() {
        let nv = 4_000usize;
        let ns = 6usize;
        let mut hap_probs = vec![0.0f64; nv * 2 * ns];
        let mut state: u64 = 0xdead_beef_cafe_babe;
        let mut next_f = || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((state >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
        };
        let mut af = Vec::with_capacity(nv);
        for l in 0..nv {
            let p = 0.05 + 0.9 * next_f();
            af.push(p);
            for s in 0..(2 * ns) {
                hap_probs[l * 2 * ns + s] = if next_f() < p { 0.98 } else { 0.02 };
            }
        }
        // Plant IBD segment between 1 and 4.
        for l in 500..2600 {
            let v = hap_probs[l * 2 * ns + 2];
            hap_probs[l * 2 * ns + 8] = v;
        }
        let positions: Vec<u64> = (0..nv as u64).map(|i| i * 500).collect();
        let map_cm: Vec<f64> = (0..nv).map(|i| i as f64 * 0.008).collect();
        let opts = super::AncIbdOptions::default();

        let segs = super::ancibd_hap(&hap_probs, &positions, &map_cm, Some(&af), ns, opts).unwrap();
        assert!(!segs.is_empty(), "expected planted IBD segment");
        for seg in &segs {
            let post = super::ancibd_posteriors_hap(
                &hap_probs,
                &positions,
                &map_cm,
                Some(&af),
                ns,
                seg.sample_a,
                seg.sample_b,
                opts,
            )
            .unwrap();
            let mut max_p = 0.0f64;
            let mut sum_p = 0.0f64;
            let slice = &post[seg.start_idx..=seg.end_idx];
            for &p in slice {
                if p > max_p {
                    max_p = p;
                }
                sum_p += p;
            }
            assert_eq!(seg.n_snps, slice.len());
            assert!((seg.max_post - max_p).abs() < 1e-12);
            assert!((seg.mean_post - sum_p / slice.len() as f64).abs() < 1e-12);
        }
    }

    #[test]
    fn sparse_and_dense_segment_callers_match_over_sparse_gap() {
        let positions = [10u64, 20, 30, 40];
        let map_cm = [0.0f64, 5.0, 10.0, 15.0]; // adjacent gaps (5 cM) > max_gap_cm (0.75 cM)
        let post = [0.99f64, 0.99, 0.99, 0.99];
        let hits_desc: Vec<(usize, f64)> = post.iter().copied().enumerate().rev().collect();
        let opts = super::AncIbdOptions {
            post_thresh: 0.95,
            max_gap_cm: 0.75,
            min_cm: 10.0,
            min_snps: 4,
            ..super::AncIbdOptions::default()
        };
        let mut dense = Vec::new();
        super::call_segments(0, 1, &post, &positions, &map_cm, &opts, &mut dense);
        let mut sparse = Vec::new();
        let needs_fallback = super::call_segments_from_hits(
            0,
            1,
            &hits_desc,
            &positions,
            &map_cm,
            &opts,
            &mut sparse,
        );
        assert!(!needs_fallback);
        assert_eq!(dense.len(), 1);
        assert_eq!(sparse, dense);
    }
}
