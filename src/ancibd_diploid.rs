//! **3-state unphased diploid GP HMM (`IBD0`, `IBD1`, `IBD2`)** for IBD calling
//! directly from diploid genotype posterior triples `GP = [P(0/0), P(0/1), P(1/1)]`
//! without collapsing heterozygosity into scalar dosage.
//!
//! Designed as a complement to the 5-state haplotype-sharing [`crate::ancibd`] HMM
//! for unphased cohorts and dropout-affected genotyping panels (e.g. DArTseq), where
//! separating full siblings (`FS`: `IBD1` + `IBD2`) from parent–offspring (`PO`:
//! `IBD1` only) and unrelated pairs is essential.
//!
//! ### Provenance & Citations
//! This is a **custom `helixx` method** — **not** a direct port of `hringbauer/ancIBD`.
//! Original `ancIBD` uses a 5-state phased haplotype-sharing HMM (with optional phased
//! `IBD2=True` expansion from v0.6+), and does not implement an unphased 3-state
//! diploid genotype-posterior HMM. The statistical framework builds on classical
//! 3-state `{IBD0, IBD1, IBD2}` HMM and genotype-uncertainty IBD-tract methods:
//! * Purcell et al. (2007), "PLINK: A Tool Set for Whole-Genome Association and
//!   Population-Based Linkage Analyses", DOI: `10.1086/519795` (classical 3-state
//!   IBD HMM, `--genome` / IBS emissions).
//! * Albrechtsen et al. (2009), "Relatedness mapping and tracts of relatedness for
//!   genome-wide data in the presence of linkage disequilibrium",
//!   DOI: `10.1002/gepi.20378` (HMM-based IBD tract inference).
//! * Severson, Korneliussen & Moltke (2022), "LocalNgsRelate: a software tool for
//!   inferring IBD sharing along the genome between pairs of individuals from low-depth
//!   NGS data", DOI: `10.1093/bioinformatics/btab732` (genotype-likelihood-based local
//!   IBD tract inference).
//! * Ringbauer et al. (2024), "Accurate detection of identity-by-descent segments in
//!   human ancient DNA", DOI: `10.1038/s41588-023-01582-w` (`ancIBD` segment-calling
//!   workflow and genetic-map parameterization; adapted here to unphased diploid `GP`
//!   triples with `IBD0`/`IBD1`/`IBD2`).
//!
//! Specific to `helixx`: the HWE-mixing likelihood-ratio smoothing
//! `L̃[g] = (1 - e) * (w[g] / P[g]) + e`, the 5-float sample-major pre-packing
//! layout, and the `ancibd_gp`-compatible segment-calling contract below.
//!
//! ### Emission model
//! Given site allele frequency `p` clamped to `[min_af, 1 - min_af]`, `q = 1 - p`,
//! HWE priors `P = [q², 2pq, p²]`, normalized posterior `w = [g0, g1, g2] / sum(g)`,
//! and symmetric HWE-mixing error probability `e = error_rate`:
//!
//! ```text
//! L̃[g] = (1 - e) * (w[g] / P[g]) + e
//! ```
//!
//! This preserves two exact invariants:
//! * Uninformative HWE posteriors (`w = P`) and missing/invalid GP triples both
//!   yield `L̃ = [1, 1, 1]` and exact emission ratios `(E0, E1, E2) = (1, 1, 1)`
//!   for every `e`.
//! * `Σ_g P[g] * L̃[g] === 1`, so `E0 === 1` identically.
//!
//! Using the exact 3×3 diploid Mendelian single-allele-shared table for `IBD1`,
//!
//! ```text
//! E1 = Σ_{g,h} P(g, h | IBD1) L̃_i[g] L̃_j[h]
//!    = q (q L̃_i[0] + p L̃_i[1]) (q L̃_j[0] + p L̃_j[1])
//!    + p (q L̃_i[1] + p L̃_i[2]) (q L̃_j[1] + p L̃_j[2])
//! E2 = Σ_g P[g] L̃_i[g] L̃_j[g]
//! ```
//!
//! Pre-packing 5 `f64` values per `(sample, variant)` in sample-major order
//! `[x0, x1, x2, u, v]` reduces every emission ratio evaluation in the `O(N² · M)`
//! Forward–Backward loop to **5 multiplies and 3 adds** with zero branches and zero
//! `af`/`err` lookups.
//!
//! ### Segment-calling contract
//! * `"IBD2"` segments are called where `P(IBD2) >= post_thresh`.
//! * `"IBD1"` segments are called where `P(IBD1) + P(IBD2) >= post_thresh`
//!   (i.e. `IBD >= 1`, matching `ancibd_gp` so true `FS` tracks are not fragmented
//!   at `IBD1 <-> IBD2` switches).
//!
//! Both segment classes are independently merged across gaps `<= max_gap_cm` and
//! filtered by `n_snps >= min_snps` and `length_cm >= min_cm`.
//! For mutually exclusive `IBD1`-only tracks, use [`ancibd_gp_posteriors`].
use crate::Result;

/// Segment class returned by [`ancibd_gp_ibd2`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AncIbdDiploidKind {
    /// Total sharing `IBD >= 1` (`P(IBD1) + P(IBD2) >= post_thresh`).
    Ibd1,
    /// Two-allele sharing `IBD2` (`P(IBD2) >= post_thresh`).
    Ibd2,
}

impl AncIbdDiploidKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Ibd1 => "IBD1",
            Self::Ibd2 => "IBD2",
        }
    }
}

/// A called diploid IBD1 (`IBD >= 1`) or IBD2 segment.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AncIbdDiploidSegment {
    pub kind: AncIbdDiploidKind,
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

/// Parameters controlling the 3-state unphased diploid GP HMM and segment caller.
#[derive(Debug, Clone, Copy)]
pub struct AncIbdDiploidOptions {
    /// Transition rate per Morgan `IBD0 -> IBD1` (default `1.0`).
    pub r01: f64,
    /// Transition rate per Morgan `IBD1 -> IBD0` (default `10.0`).
    pub r10: f64,
    /// Transition rate per Morgan `IBD1 -> IBD2` (default `5.0`).
    pub r12: f64,
    /// Transition rate per Morgan `IBD2 -> IBD1` (default `10.0`).
    pub r21: f64,
    /// Optional direct transition rate per Morgan `IBD0 -> IBD2` (default `0.0`).
    pub r02: f64,
    /// Optional direct transition rate per Morgan `IBD2 -> IBD0` (default `0.0`).
    pub r20: f64,
    /// Symmetric HWE-mixing genotyping error probability in `[0, 0.5)` (default `0.001`).
    pub error_rate: f64,
    /// Floor/ceiling clamp for allele frequencies `[min_af, 1 - min_af]` (default `0.01`).
    pub min_af: f64,
    /// Posterior probability threshold for calling a marker (default `0.95`).
    pub post_thresh: f64,
    /// Merge adjacent runs separated by a genetic gap `<= max_gap_cm` (default `0.75`).
    pub max_gap_cm: f64,
    /// Minimum segment genetic length in centiMorgans (default `8.0`).
    pub min_cm: f64,
    /// Minimum number of markers in a called segment (default `220`).
    pub min_snps: usize,
}

impl Default for AncIbdDiploidOptions {
    fn default() -> Self {
        Self {
            r01: 1.0,
            r10: 10.0,
            r12: 5.0,
            r21: 10.0,
            r02: 0.0,
            r20: 0.0,
            error_rate: 0.001,
            min_af: 0.01,
            post_thresh: 0.95,
            max_gap_cm: 0.75,
            min_cm: 8.0,
            min_snps: 220,
        }
    }
}

impl AncIbdDiploidOptions {
    fn validate(&self) -> Result<()> {
        let rates = [self.r01, self.r10, self.r12, self.r21, self.r02, self.r20];
        if rates.iter().any(|&r| !r.is_finite() || r < 0.0) {
            return Err("diploid ancIBD transition rates must be finite and >= 0".into());
        }
        if self.r01 + self.r02 <= 0.0 || self.r10 + self.r12 <= 0.0 || self.r20 + self.r21 <= 0.0 {
            return Err("diploid ancIBD states must each have positive total exit rate".into());
        }
        if !self.error_rate.is_finite() || !(0.0..0.5).contains(&self.error_rate) {
            return Err("diploid ancIBD error_rate must be in [0, 0.5)".into());
        }
        if !self.min_af.is_finite() || self.min_af <= 0.0 || self.min_af >= 0.5 {
            return Err("diploid ancIBD min_af must be in (0, 0.5)".into());
        }
        if !self.post_thresh.is_finite() || !(0.0..=1.0).contains(&self.post_thresh) {
            return Err("diploid ancIBD post_thresh must be in [0, 1]".into());
        }
        if !self.max_gap_cm.is_finite() || self.max_gap_cm < 0.0 {
            return Err("diploid ancIBD max_gap_cm must be finite and >= 0".into());
        }
        if !self.min_cm.is_finite() || self.min_cm < 0.0 {
            return Err("diploid ancIBD min_cm must be finite and >= 0".into());
        }
        Ok(())
    }

    fn generator(&self) -> [[f64; 3]; 3] {
        [
            [-(self.r01 + self.r02), self.r01, self.r02],
            [self.r10, -(self.r10 + self.r12), self.r12],
            [self.r20, self.r21, -(self.r20 + self.r21)],
        ]
    }
}

#[inline]
fn mat3_mul(a: &[[f64; 3]; 3], b: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut c = [[0.0f64; 3]; 3];
    for i in 0..3 {
        for k in 0..3 {
            let aik = a[i][k];
            c[i][0] += aik * b[k][0];
            c[i][1] += aik * b[k][1];
            c[i][2] += aik * b[k][2];
        }
    }
    c
}

/// Exact 3×3 matrix exponential `exp(Q * r)` computed via scaling-and-squaring
/// with a 12-term Taylor series (`||A||_∞ <= 0.25 => remainder < 2.4e-18`).
#[derive(Debug, Clone, Copy)]
pub(crate) struct Trans3 {
    pub m: [[f64; 3]; 3],
}

impl Trans3 {
    pub(crate) fn from_generator(q: &[[f64; 3]; 3], r: f64) -> Self {
        let r = r.max(0.0);
        if r == 0.0 {
            return Self {
                m: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            };
        }
        let mut qr = [[0.0f64; 3]; 3];
        let mut norm = 0.0f64;
        for i in 0..3 {
            let mut row_abs = 0.0f64;
            for j in 0..3 {
                let v = q[i][j] * r;
                qr[i][j] = v;
                row_abs += v.abs();
            }
            norm = norm.max(row_abs);
        }
        let mut s = 0u32;
        while norm > 0.25 && s < 60 {
            norm *= 0.5;
            s += 1;
        }
        let inv_scale = 0.5f64.powi(s as i32);
        let mut a = [[0.0f64; 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                a[i][j] = qr[i][j] * inv_scale;
            }
        }
        let mut res = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let mut term = res;
        for k in 1..=12 {
            term = mat3_mul(&term, &a);
            let inv_k = 1.0 / (k as f64);
            for i in 0..3 {
                for j in 0..3 {
                    term[i][j] *= inv_k;
                    res[i][j] += term[i][j];
                }
            }
        }
        for _ in 0..s {
            res = mat3_mul(&res, &res);
            // Keep stochastic rows strictly non-negative and normalized across squarings.
            for row in &mut res {
                let mut sum = 0.0f64;
                for x in row.iter_mut() {
                    *x = x.max(0.0);
                    sum += *x;
                }
                if sum > 0.0 {
                    let inv = 1.0 / sum;
                    for x in row.iter_mut() {
                        *x *= inv;
                    }
                }
            }
        }
        for row in &mut res {
            let mut sum = 0.0f64;
            for x in row.iter_mut() {
                *x = x.max(0.0);
                sum += *x;
            }
            if sum > 0.0 {
                let inv = 1.0 / sum;
                for x in row.iter_mut() {
                    *x *= inv;
                }
            }
        }
        Self { m: res }
    }

    #[inline(always)]
    fn forward(&self, s: [f64; 3]) -> [f64; 3] {
        let m = &self.m;
        [
            s[0] * m[0][0] + s[1] * m[1][0] + s[2] * m[2][0],
            s[0] * m[0][1] + s[1] * m[1][1] + s[2] * m[2][1],
            s[0] * m[0][2] + s[1] * m[1][2] + s[2] * m[2][2],
        ]
    }

    #[inline(always)]
    fn backward(&self, b: [f64; 3]) -> [f64; 3] {
        let m = &self.m;
        [
            m[0][0] * b[0] + m[0][1] * b[1] + m[0][2] * b[2],
            m[1][0] * b[0] + m[1][1] * b[1] + m[1][2] * b[2],
            m[2][0] * b[0] + m[2][1] * b[1] + m[2][2] * b[2],
        ]
    }
}

/// Stationary distribution `π` satisfying `π Q = 0`, `Σ π = 1`.
/// Uses the exact closed form for the common birth–death chain (`r02 == r20 == 0`),
/// and exact long-time matrix exponentiation for general connected 3-state generators.
pub(crate) fn stationary_prior(opts: &AncIbdDiploidOptions) -> [f64; 3] {
    if opts.r02 == 0.0 && opts.r20 == 0.0 && opts.r01 > 0.0 && opts.r10 > 0.0 {
        let p0 = 1.0;
        let p1 = opts.r01 / opts.r10;
        let p2 = if opts.r21 > 0.0 {
            p1 * (opts.r12 / opts.r21)
        } else {
            0.0
        };
        if p2.is_finite() {
            let s = p0 + p1 + p2;
            if s.is_finite() && s > 0.0 {
                return [p0 / s, p1 / s, p2 / s];
            }
        }
    }
    // General 3-state CTMC: solve `π Q = 0, Σ π = 1` via 2-step nullspace / long-time power.
    let q = opts.generator();
    let step = Trans3::from_generator(&q, 10.0);
    let mut t = step.m;
    for _ in 0..8 {
        t = mat3_mul(&t, &t);
    }
    let mut pi = [
        (t[0][0] + t[1][0] + t[2][0]) / 3.0,
        (t[0][1] + t[1][1] + t[2][1]) / 3.0,
        (t[0][2] + t[1][2] + t[2][2]) / 3.0,
    ];
    let s = pi[0] + pi[1] + pi[2];
    if s > 0.0 && s.is_finite() {
        pi[0] /= s;
        pi[1] /= s;
        pi[2] /= s;
        pi
    } else {
        [1.0 / 3.0; 3]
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
        let mut sum = 0.0f64;
        let mut count = 0usize;
        let mut i = 0usize;
        while i + 3 <= row.len() {
            let (p0, p1, p2) = (row[i], row[i + 1], row[i + 2]);
            let tot = p0 + p1 + p2;
            if p0.is_finite()
                && p1.is_finite()
                && p2.is_finite()
                && p0 >= 0.0
                && p1 >= 0.0
                && p2 >= 0.0
                && tot > 0.0
                && tot.is_finite()
            {
                sum += (p1 + 2.0 * p2) / (2.0 * tot);
                count += 1;
            }
            i += 3;
        }
        let p = if count > 0 { sum / count as f64 } else { 0.5 };
        out.push(p.clamp(min_af, upper));
    }
    Ok(out)
}

fn precompute_transitions(map_cm: &[f64], opts: &AncIbdDiploidOptions) -> Vec<Trans3> {
    let m = map_cm.len();
    let mut trans = Vec::with_capacity(m);
    if m == 0 {
        return trans;
    }
    let q = opts.generator();
    trans.push(Trans3::from_generator(&q, 0.0));
    for l in 1..m {
        let r_morgans = (map_cm[l] - map_cm[l - 1]) * 0.01;
        trans.push(Trans3::from_generator(&q, r_morgans));
    }
    trans
}

#[derive(Debug, Clone, Copy)]
struct LocusConsts {
    q: f64,
    p: f64,
    sq_q: f64,
    sq_p: f64,
    sq_2pq: f64,
    inv_q: f64,
    inv_p: f64,
    inv_sq_2pq: f64,
}

fn precompute_locus_consts(af: &[f64]) -> Vec<LocusConsts> {
    af.iter()
        .map(|&p| {
            let q = 1.0 - p;
            let sq_q = q.sqrt();
            let sq_p = p.sqrt();
            let sq_2pq = (2.0 * p * q).sqrt();
            LocusConsts {
                q,
                p,
                sq_q,
                sq_p,
                sq_2pq,
                inv_q: 1.0 / q,
                inv_p: 1.0 / p,
                inv_sq_2pq: 1.0 / sq_2pq,
            }
        })
        .collect()
}

/// Pack `(n_variants, 3 * n_samples)` row-major diploid posterior triples `GP` into
/// sample-major `(n_samples, n_variants)` of `[x0, x1, x2, u, v]` such that:
/// * `E0 === 1.0`
/// * `E1 = a[3]*b[3] + a[4]*b[4]`
/// * `E2 = a[0]*b[0] + a[1]*b[1] + a[2]*b[2]`
fn pack_gp_diploid(gp: &[f64], af: &[f64], n_samples: usize, err: f64) -> Vec<[f64; 5]> {
    let nv = af.len();
    if nv == 0 || n_samples == 0 {
        return Vec::new();
    }
    let stride = 3 * n_samples;
    let c = 1.0 - err;
    let consts = precompute_locus_consts(af);
    let mut packed = vec![[0.0f64; 5]; n_samples * nv];

    let pack_sample = |s: usize, dst: &mut [[f64; 5]]| {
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
                dst[l] = [lc.q, lc.sq_2pq, lc.p, lc.sq_q, lc.sq_p];
                continue;
            }
            let gs = g0 + g1 + g2;
            if !gs.is_finite() || gs <= 0.0 {
                dst[l] = [lc.q, lc.sq_2pq, lc.p, lc.sq_q, lc.sq_p];
                continue;
            }
            let inv_gs = 1.0 / gs;
            let w0 = g0 * inv_gs;
            let w1 = g1 * inv_gs;
            let w2 = g2 * inv_gs;
            let a_ref = w0 + 0.5 * w1;
            let a_alt = 0.5 * w1 + w2;
            // Exact likelihood-ratio vectors with symmetric HWE-mixing error `e`:
            // `L̃[g] = (1 - e) * (w[g] / P[g]) + e`.
            let x0 = c * w0 * lc.inv_q + err * lc.q;
            let x1 = c * w1 * lc.inv_sq_2pq + err * lc.sq_2pq;
            let x2 = c * w2 * lc.inv_p + err * lc.p;
            let u = (c * a_ref * lc.inv_q + err) * lc.sq_q;
            let v = (c * a_alt * lc.inv_p + err) * lc.sq_p;
            dst[l] = [x0, x1, x2, u, v];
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

#[inline(always)]
fn emit_ratios(a: [f64; 5], b: [f64; 5]) -> (f64, f64) {
    let e1 = a[3] * b[3] + a[4] * b[4];
    let e2 = a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    (e1, e2)
}

/// Forward–Backward for one pair returning `[P(IBD0), P(IBD1), P(IBD2)]` at every locus.
fn forward_backward_packed(
    si: &[[f64; 5]],
    sj: &[[f64; 5]],
    trans: &[Trans3],
    prior: [f64; 3],
    alpha: &mut [[f64; 3]],
    out: &mut [[f64; 3]],
) {
    let m = si.len();
    if m == 0 {
        return;
    }
    let (e1_0, e2_0) = emit_ratios(si[0], sj[0]);
    let mut a = [prior[0], prior[1] * e1_0, prior[2] * e2_0];
    let s0 = a[0] + a[1] + a[2];
    if s0 > 0.0 {
        let inv = 1.0 / s0;
        a[0] *= inv;
        a[1] *= inv;
        a[2] *= inv;
    }
    alpha[0] = a;

    for l in 1..m {
        let p = trans[l].forward(a);
        let (e1, e2) = emit_ratios(si[l], sj[l]);
        a = [p[0], p[1] * e1, p[2] * e2];
        let mx = a[0].max(a[1]).max(a[2]);
        if !(1e-100..=1e100).contains(&mx) && mx > 0.0 {
            let inv = 1.0 / mx;
            a[0] *= inv;
            a[1] *= inv;
            a[2] *= inv;
        }
        alpha[l] = a;
    }

    let mut b = [1.0f64; 3];
    for l in (0..m).rev() {
        let al = alpha[l];
        let mut g = [al[0] * b[0], al[1] * b[1], al[2] * b[2]];
        let sum = g[0] + g[1] + g[2];
        if sum > 0.0 {
            let inv = 1.0 / sum;
            g[0] *= inv;
            g[1] *= inv;
            g[2] *= inv;
        }
        out[l] = g;
        if l > 0 {
            let (e1, e2) = emit_ratios(si[l], sj[l]);
            let be = [b[0], b[1] * e1, b[2] * e2];
            b = trans[l].backward(be);
            let mx = b[0].max(b[1]).max(b[2]);
            if !(1e-100..=1e100).contains(&mx) && mx > 0.0 {
                let inv = 1.0 / mx;
                b[0] *= inv;
                b[1] *= inv;
                b[2] *= inv;
            }
        }
    }
}

/// Fast-path Forward–Backward collecting only threshold hits (zero reload on backward pass,
/// skips segment calling completely on unrelated pairs).
#[allow(clippy::too_many_arguments)]
fn forward_backward_hits(
    si: &[[f64; 5]],
    sj: &[[f64; 5]],
    trans: &[Trans3],
    prior: [f64; 3],
    post_thresh: f64,
    alpha: &mut [[f64; 3]],
    emit: &mut [(f64, f64)],
    hits_ibd1: &mut Vec<(usize, f64)>,
    hits_ibd2: &mut Vec<(usize, f64)>,
) {
    hits_ibd1.clear();
    hits_ibd2.clear();
    let m = si.len();
    if m == 0 {
        return;
    }
    let (e1_0, e2_0) = emit_ratios(si[0], sj[0]);
    emit[0] = (e1_0, e2_0);
    let mut a = [prior[0], prior[1] * e1_0, prior[2] * e2_0];
    let s0 = a[0] + a[1] + a[2];
    if s0 > 0.0 {
        let inv = 1.0 / s0;
        a[0] *= inv;
        a[1] *= inv;
        a[2] *= inv;
    }
    alpha[0] = a;

    for l in 1..m {
        let p = trans[l].forward(a);
        let (e1, e2) = emit_ratios(si[l], sj[l]);
        emit[l] = (e1, e2);
        a = [p[0], p[1] * e1, p[2] * e2];
        let mx = a[0].max(a[1]).max(a[2]);
        if !(1e-100..=1e100).contains(&mx) && mx > 0.0 {
            let inv = 1.0 / mx;
            a[0] *= inv;
            a[1] *= inv;
            a[2] *= inv;
        }
        alpha[l] = a;
    }

    let mut b = [1.0f64; 3];
    for l in (0..m).rev() {
        let al = alpha[l];
        let g0 = al[0] * b[0];
        let g1 = al[1] * b[1];
        let g2 = al[2] * b[2];
        let sum = g0 + g1 + g2;
        if sum > 0.0 {
            let inv = 1.0 / sum;
            let p_ibd1_ge = (g1 + g2) * inv;
            let p_ibd2 = g2 * inv;
            if p_ibd1_ge >= post_thresh {
                hits_ibd1.push((l, p_ibd1_ge));
            }
            if p_ibd2 >= post_thresh {
                hits_ibd2.push((l, p_ibd2));
            }
        }
        if l > 0 {
            let (e1, e2) = emit[l];
            let be = [b[0], b[1] * e1, b[2] * e2];
            b = trans[l].backward(be);
            let mx = b[0].max(b[1]).max(b[2]);
            if !(1e-100..=1e100).contains(&mx) && mx > 0.0 {
                let inv = 1.0 / mx;
                b[0] *= inv;
                b[1] *= inv;
                b[2] *= inv;
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn call_segments_from_post(
    kind: AncIbdDiploidKind,
    i: usize,
    j: usize,
    post: &[f64],
    positions: &[u64],
    map_cm: &[f64],
    opts: &AncIbdDiploidOptions,
    out: &mut Vec<AncIbdDiploidSegment>,
) {
    let mut cur_s: Option<usize> = None;
    let mut cur_e = 0usize;
    for (l, &p) in post.iter().enumerate() {
        if p >= opts.post_thresh {
            if let Some(s) = cur_s {
                if l == cur_e + 1 || map_cm[l] - map_cm[cur_e] <= opts.max_gap_cm {
                    cur_e = l;
                } else {
                    emit_segment(kind, i, j, s, cur_e, post, positions, map_cm, opts, out);
                    cur_s = Some(l);
                    cur_e = l;
                }
            } else {
                cur_s = Some(l);
                cur_e = l;
            }
        }
    }
    if let Some(s) = cur_s {
        emit_segment(kind, i, j, s, cur_e, post, positions, map_cm, opts, out);
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_segment(
    kind: AncIbdDiploidKind,
    i: usize,
    j: usize,
    s: usize,
    e: usize,
    post: &[f64],
    positions: &[u64],
    map_cm: &[f64],
    opts: &AncIbdDiploidOptions,
    out: &mut Vec<AncIbdDiploidSegment>,
) {
    let n_snps = e - s + 1;
    let len_cm = map_cm[e] - map_cm[s];
    if n_snps < opts.min_snps || len_cm < opts.min_cm {
        return;
    }
    let mut max_p = 0.0f64;
    let mut sum_p = 0.0f64;
    for &p in &post[s..=e] {
        if p > max_p {
            max_p = p;
        }
        sum_p += p;
    }
    out.push(AncIbdDiploidSegment {
        kind,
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
        mean_post: sum_p / (n_snps as f64),
    });
}

/// Returns `true` if any qualifying merged segment contained an internal gap,
/// signaling the caller to recompute full posteriors for exact gap-spanning `mean_post`.
#[allow(clippy::too_many_arguments)]
fn call_segments_from_hits(
    kind: AncIbdDiploidKind,
    i: usize,
    j: usize,
    hits_desc: &[(usize, f64)],
    positions: &[u64],
    map_cm: &[f64],
    opts: &AncIbdDiploidOptions,
    out: &mut Vec<AncIbdDiploidSegment>,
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
                out.push(AncIbdDiploidSegment {
                    kind,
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
                    mean_post: sum_p / (n_snps as f64),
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
        out.push(AncIbdDiploidSegment {
            kind,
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
            mean_post: sum_p / (n_snps as f64),
        });
    }
    false
}

/// Compute per-variant `[P(IBD0), P(IBD1), P(IBD2)]` posteriors for sample pair `(i, j)`
/// from unphased diploid genotype posterior triples `gp` (`(n_variants, 3 * n_samples)`).
#[allow(clippy::too_many_arguments)]
pub fn ancibd_gp_posteriors(
    gp: &[f64],
    positions: &[u64],
    map_cm: &[f64],
    af: Option<&[f64]>,
    n_samples: usize,
    i: usize,
    j: usize,
    options: AncIbdDiploidOptions,
) -> Result<Vec<[f64; 3]>> {
    options.validate()?;
    validate_coords_and_map(positions, map_cm)?;
    if i >= n_samples || j >= n_samples {
        return Err("sample index out of bounds".into());
    }
    let nv = positions.len();
    let expected = nv
        .checked_mul(n_samples.checked_mul(3).ok_or("GP array shape overflow")?)
        .ok_or("GP array shape overflow")?;
    if gp.len() != expected {
        return Err("invalid GP array shape".into());
    }
    if nv == 0 {
        return Ok(Vec::new());
    }
    let af_vec = resolve_af_from_gp(gp, nv, n_samples, af, options.min_af)?;
    let trans = precompute_transitions(map_cm, &options);
    let prior = stationary_prior(&options);
    let packed = pack_gp_diploid(gp, &af_vec, n_samples, options.error_rate);
    let mut alpha = vec![[0.0f64; 3]; nv];
    let mut out = vec![[0.0f64; 3]; nv];
    forward_backward_packed(
        &packed[i * nv..(i + 1) * nv],
        &packed[j * nv..(j + 1) * nv],
        &trans,
        prior,
        &mut alpha,
        &mut out,
    );
    Ok(out)
}

/// Call `"IBD1"` (`IBD >= 1`) and `"IBD2"` segments across all sample pairs `(i < j)`
/// from unphased diploid genotype posterior triples `gp` (`(n_variants, 3 * n_samples)`).
pub fn ancibd_gp_ibd2(
    gp: &[f64],
    positions: &[u64],
    map_cm: &[f64],
    af: Option<&[f64]>,
    n_samples: usize,
    options: AncIbdDiploidOptions,
) -> Result<Vec<AncIbdDiploidSegment>> {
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
    let packed = pack_gp_diploid(gp, &af_vec, n_samples, options.error_rate);

    let total_pairs = n_samples.saturating_mul(n_samples.saturating_sub(1)) / 2;
    let pb = crate::progress::Task::bar(total_pairs as u64, "ancibd_gp_ibd2", "pairs");

    struct Scratch {
        alpha: Vec<[f64; 3]>,
        emit: Vec<(f64, f64)>,
        hits1: Vec<(usize, f64)>,
        hits2: Vec<(usize, f64)>,
    }
    let make_scratch = || Scratch {
        alpha: vec![[0.0f64; 3]; nv],
        emit: vec![(0.0f64, 0.0f64); nv],
        hits1: Vec::new(),
        hits2: Vec::new(),
    };

    let run_i = |scratch: &mut Scratch, i: usize| -> Vec<AncIbdDiploidSegment> {
        let mut local = Vec::new();
        let si = &packed[i * nv..(i + 1) * nv];
        for j in (i + 1)..n_samples {
            let sj = &packed[j * nv..(j + 1) * nv];
            forward_backward_hits(
                si,
                sj,
                &trans,
                prior,
                options.post_thresh,
                &mut scratch.alpha,
                &mut scratch.emit,
                &mut scratch.hits1,
                &mut scratch.hits2,
            );
            let need1 = !scratch.hits1.is_empty()
                && call_segments_from_hits(
                    AncIbdDiploidKind::Ibd1,
                    i,
                    j,
                    &scratch.hits1,
                    positions,
                    map_cm,
                    &options,
                    &mut local,
                );
            let need2 = !scratch.hits2.is_empty()
                && call_segments_from_hits(
                    AncIbdDiploidKind::Ibd2,
                    i,
                    j,
                    &scratch.hits2,
                    positions,
                    map_cm,
                    &options,
                    &mut local,
                );
            if need1 || need2 {
                let mut post = vec![[0.0f64; 3]; nv];
                forward_backward_packed(si, sj, &trans, prior, &mut scratch.alpha, &mut post);
                if need1 {
                    let p1_ge: Vec<f64> = post.iter().map(|p| p[1] + p[2]).collect();
                    call_segments_from_post(
                        AncIbdDiploidKind::Ibd1,
                        i,
                        j,
                        &p1_ge,
                        positions,
                        map_cm,
                        &options,
                        &mut local,
                    );
                }
                if need2 {
                    let p2: Vec<f64> = post.iter().map(|p| p[2]).collect();
                    call_segments_from_post(
                        AncIbdDiploidKind::Ibd2,
                        i,
                        j,
                        &p2,
                        positions,
                        map_cm,
                        &options,
                        &mut local,
                    );
                }
            }
        }
        pb.inc((n_samples - i - 1) as u64);
        local
    };

    #[cfg(feature = "parallel")]
    let mut segs: Vec<AncIbdDiploidSegment> = {
        use rayon::prelude::*;
        (0..n_samples.saturating_sub(1))
            .into_par_iter()
            .map_init(make_scratch, run_i)
            .flatten()
            .collect()
    };
    #[cfg(not(feature = "parallel"))]
    let mut segs: Vec<AncIbdDiploidSegment> = {
        let mut scratch = make_scratch();
        let mut out = Vec::new();
        for i in 0..n_samples.saturating_sub(1) {
            out.extend(run_i(&mut scratch, i));
        }
        out
    };

    segs.sort_by_key(|s| {
        (
            s.sample_a,
            s.sample_b,
            match s.kind {
                AncIbdDiploidKind::Ibd1 => 0u8,
                AncIbdDiploidKind::Ibd2 => 1u8,
            },
            s.start_idx,
        )
    });
    Ok(segs)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_close(a: f64, b: f64, tol: f64, label: &str) {
        assert!(
            (a - b).abs() <= tol,
            "{label}: got {a}, expected {b} (|diff| = {})",
            (a - b).abs()
        );
    }

    #[test]
    fn exact_emission_ratios_all_nine_pairs() {
        let p = 0.3f64;
        let q = 1.0 - p;
        let af = [p];
        let hard = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let mut gp = Vec::with_capacity(9);
        for g in hard {
            gp.extend_from_slice(&g);
        }
        let packed = pack_gp_diploid(&gp, &af, 3, 0.0);

        let expected = [
            (0, 0, 1.0 / q, 1.0 / (q * q)),
            (0, 1, 1.0 / (2.0 * q), 0.0),
            (1, 0, 1.0 / (2.0 * q), 0.0),
            (0, 2, 0.0, 0.0),
            (2, 0, 0.0, 0.0),
            (1, 1, 1.0 / (4.0 * p * q), 1.0 / (2.0 * p * q)),
            (1, 2, 1.0 / (2.0 * p), 0.0),
            (2, 1, 1.0 / (2.0 * p), 0.0),
            (2, 2, 1.0 / p, 1.0 / (p * p)),
        ];
        for (gi, gj, exp_e1, exp_e2) in expected {
            let (e1, e2) = emit_ratios(packed[gi], packed[gj]);
            assert_close(e1, exp_e1, 1e-12, &format!("E1({gi},{gj})"));
            assert_close(e2, exp_e2, 1e-12, &format!("E2({gi},{gj})"));
        }
    }

    #[test]
    fn missing_and_hwe_uninformative_emit_ones() {
        let p = 0.25f64;
        let q = 1.0 - p;
        let gp = vec![
            q * q,
            2.0 * p * q,
            p * p,
            f64::NAN,
            0.5,
            0.5,
            0.0,
            0.0,
            0.0,
            -0.1,
            0.5,
            0.6,
            1.0,
            0.0,
            0.0,
        ];
        for err in [0.0, 0.001, 0.05] {
            let packed = pack_gp_diploid(&gp, &[p], 5, err);
            for a in 0..4 {
                for b in 0..5 {
                    let (e1, e2) = emit_ratios(packed[a], packed[b]);
                    assert_close(e1, 1.0, 1e-13, &format!("E1({a},{b}) err={err}"));
                    assert_close(e2, 1.0, 1e-13, &format!("E2({a},{b}) err={err}"));
                }
            }
        }
    }

    #[test]
    fn transition_matrix_and_prior_properties() {
        let opts = AncIbdDiploidOptions {
            r01: 1.5,
            r10: 8.0,
            r12: 4.0,
            r21: 9.0,
            r02: 0.2,
            r20: 0.3,
            ..Default::default()
        };
        let q = opts.generator();
        let eye = Trans3::from_generator(&q, 0.0).m;
        for (i, row) in eye.iter().enumerate() {
            for (j, &val) in row.iter().enumerate() {
                assert_close(val, if i == j { 1.0 } else { 0.0 }, 1e-15, "exp(0)=I");
            }
        }
        for r in [1e-10, 1e-4, 0.01, 0.5, 5.0] {
            let t = Trans3::from_generator(&q, r).m;
            for (i, row) in t.iter().enumerate() {
                let s: f64 = row.iter().sum();
                assert_close(s, 1.0, 1e-13, &format!("rowsum r={r} i={i}"));
                assert!(row.iter().all(|&x| x >= 0.0));
            }
        }
        // Semigroup property: T(r1) * T(r2) == T(r1 + r2).
        let t1 = Trans3::from_generator(&q, 0.07).m;
        let t2 = Trans3::from_generator(&q, 0.19).m;
        let t12 = Trans3::from_generator(&q, 0.26).m;
        let prod = mat3_mul(&t1, &t2);
        for i in 0..3 {
            for j in 0..3 {
                assert_close(prod[i][j], t12[i][j], 1e-13, "semigroup");
            }
        }
        // Stationary prior satisfies π * T == π (both birth-death and general).
        for o in [AncIbdDiploidOptions::default(), opts] {
            let pi = stationary_prior(&o);
            let t = Trans3::from_generator(&o.generator(), 0.35);
            let nxt = t.forward(pi);
            assert_close(pi.iter().sum(), 1.0, 1e-14, "pi sum");
            for s in 0..3 {
                assert_close(nxt[s], pi[s], 1e-11, "pi stationary");
            }
        }
    }

    #[test]
    fn separates_po_fs_unr_under_dropout_and_matches_posteriors() {
        // Simple deterministic LCG.
        let mut seed = 0x5EED_CAFE_1234_5678u64;
        let mut rand_f64 = || crate::lcg_next_uniform(&mut seed);
        let draw_allele = |p: f64, u: f64| -> u8 { u8::from(u < p) };

        let nv = 1200usize;
        let map_cm: Vec<f64> = (0..nv).map(|l| (l as f64) * 0.04).collect(); // 48 cM, 25 SNPs/cM
        let positions: Vec<u64> = (0..nv).map(|l| (l as u64 + 1) * 1000).collect();
        let af: Vec<f64> = (0..nv).map(|_| 0.1 + 0.8 * rand_f64()).collect();

        // 4 samples: (0,1) = PO across full 48 cM; (2,3) = FS with IBD2 on [0..20 cM) and IBD1 on [20..48 cM];
        // cross-pairs = UNR. Apply 10% dropout on hets using a proper Bayesian dropout posterior!
        let n_samples = 4usize;
        let d_rate = 0.10f64;
        let mut gp = vec![0.0f64; nv * n_samples * 3];

        let obs_to_gp = |obs: u8, p: f64| -> [f64; 3] {
            let q = 1.0 - p;
            let p0 = q * q;
            let p1 = 2.0 * p * q;
            let p2 = p * p;
            // Likelihood P(obs | G) under symmetric allelic dropout d_rate on hets:
            let lik = match obs {
                0 => [1.0, 0.5 * d_rate, 0.0],
                1 => [0.0, 1.0 - d_rate, 0.0],
                _ => [0.0, 0.5 * d_rate, 1.0],
            };
            let w0 = p0 * lik[0];
            let w1 = p1 * lik[1];
            let w2 = p2 * lik[2];
            let s = w0 + w1 + w2;
            [w0 / s, w1 / s, w2 / s]
        };

        for l in 0..nv {
            let p = af[l];
            // PO: sample 0 and 1 share one allele everywhere.
            let s_sh = draw_allele(p, rand_f64());
            let g0 = s_sh + draw_allele(p, rand_f64());
            let g1 = s_sh + draw_allele(p, rand_f64());
            // FS: sample 2 and 3 share BOTH alleles on first 20 cM, ONE allele on last 28 cM.
            let (g2, g3) = if map_cm[l] < 20.0 {
                let g = draw_allele(p, rand_f64()) + draw_allele(p, rand_f64());
                (g, g)
            } else {
                let sh = draw_allele(p, rand_f64());
                (
                    sh + draw_allele(p, rand_f64()),
                    sh + draw_allele(p, rand_f64()),
                )
            };
            for (s, true_g) in [g0, g1, g2, g3].into_iter().enumerate() {
                let obs = if true_g == 1 && rand_f64() < d_rate {
                    if rand_f64() < 0.5 { 0 } else { 2 }
                } else {
                    true_g
                };
                let triple = obs_to_gp(obs, p);
                let idx = (l * n_samples + s) * 3;
                gp[idx] = triple[0];
                gp[idx + 1] = triple[1];
                gp[idx + 2] = triple[2];
            }
        }

        let opts = AncIbdDiploidOptions {
            error_rate: 0.005,
            min_cm: 6.0,
            min_snps: 100,
            ..Default::default()
        };
        let segs = ancibd_gp_ibd2(&gp, &positions, &map_cm, Some(&af), n_samples, opts).unwrap();

        let sum_cm = |a: usize, b: usize, kind: AncIbdDiploidKind| -> f64 {
            segs.iter()
                .filter(|s| s.sample_a == a && s.sample_b == b && s.kind == kind)
                .map(|s| s.length_cm)
                .sum()
        };
        let po_ibd1 = sum_cm(0, 1, AncIbdDiploidKind::Ibd1);
        let po_ibd2 = sum_cm(0, 1, AncIbdDiploidKind::Ibd2);
        let fs_ibd1 = sum_cm(2, 3, AncIbdDiploidKind::Ibd1);
        let fs_ibd2 = sum_cm(2, 3, AncIbdDiploidKind::Ibd2);
        let unr_max: f64 = [(0, 2), (0, 3), (1, 2), (1, 3)]
            .into_iter()
            .map(|(a, b)| sum_cm(a, b, AncIbdDiploidKind::Ibd1))
            .fold(0.0, f64::max);

        let fs_ibd2_segs: Vec<_> = segs
            .iter()
            .filter(|s| s.sample_a == 2 && s.sample_b == 3 && s.kind == AncIbdDiploidKind::Ibd2)
            .collect();
        eprintln!(
            "PO=({po_ibd1:.2},{po_ibd2:.2}) FS=({fs_ibd1:.2},{fs_ibd2:.2}) UNR_max={unr_max:.2} FS_IBD2_segs={fs_ibd2_segs:?}"
        );
        assert!(po_ibd1 > 40.0, "PO IBD1 too short: {po_ibd1}");
        assert!(po_ibd2 < 1.0, "PO should have ~0 IBD2, got {po_ibd2}");
        assert!(fs_ibd1 > 40.0, "FS IBD1 too short: {fs_ibd1}");
        assert!(
            fs_ibd2 > 12.0 && fs_ibd2 < 26.0,
            "FS IBD2 unexpected: {fs_ibd2}"
        );
        assert!(
            fs_ibd2_segs.iter().all(|s| s.mean_post > 0.99),
            "expected high-confidence FS IBD2 posterior: {fs_ibd2_segs:?}"
        );
        assert_eq!(unr_max, 0.0, "UNR pairs should have 0 cM, got {unr_max}");

        // Exact parity between batch caller and single-pair posterior helper.
        for (i, j) in [(0, 1), (2, 3), (0, 2)] {
            let post =
                ancibd_gp_posteriors(&gp, &positions, &map_cm, Some(&af), n_samples, i, j, opts)
                    .unwrap();
            let mut from_post = Vec::new();
            let p1_ge: Vec<f64> = post.iter().map(|p| p[1] + p[2]).collect();
            let p2: Vec<f64> = post.iter().map(|p| p[2]).collect();
            call_segments_from_post(
                AncIbdDiploidKind::Ibd1,
                i,
                j,
                &p1_ge,
                &positions,
                &map_cm,
                &opts,
                &mut from_post,
            );
            call_segments_from_post(
                AncIbdDiploidKind::Ibd2,
                i,
                j,
                &p2,
                &positions,
                &map_cm,
                &opts,
                &mut from_post,
            );
            let batch_pair: Vec<_> = segs
                .iter()
                .copied()
                .filter(|s| s.sample_a == i && s.sample_b == j)
                .collect();
            assert_eq!(
                batch_pair.len(),
                from_post.len(),
                "segment count mismatch for ({i},{j})"
            );
            for (a, b) in batch_pair.iter().zip(&from_post) {
                assert_eq!(a.kind, b.kind);
                assert_eq!(a.start_idx, b.start_idx);
                assert_eq!(a.end_idx, b.end_idx);
                assert_close(a.mean_post, b.mean_post, 1e-12, "mean_post parity");
                assert_close(a.max_post, b.max_post, 1e-12, "max_post parity");
            }
        }
    }
}
