//! Runs of Homozygosity (`roh_mhmm`) via exact gap-skipping Viterbi over a Multinomial HMM.
//!
//! Matches `scikit-allel.roh_mhmm`'s exact model (state `0` = ROH, states `1..=K` = non-ROH,
//! uniform initial probabilities, symmetric transition probability `transition` split evenly
//! across other states, and 3 observation classes: `0` = hom, `1` = het, `2` = inaccessible).
//!
//! Unlike per-base dynamic programming (~4 GB RAM for a 50 Mbp contig), this uses exact
//! max-plus matrix exponentiation across constant-emission gaps so memory scales with the
//! number of observed variant sites (`O(M)`).
use crate::Result;

/// A single called Run of Homozygosity (1-based inclusive coordinates).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RohSegment {
    pub start: u64,
    pub stop: u64,
    pub length: u64,
    pub is_marginal: bool,
}

/// Output of `roh_mhmm`: filtered ROH segments and fraction of accessible genome in ROH.
#[derive(Debug, Clone, PartialEq)]
pub struct RohResult {
    pub segments: Vec<RohSegment>,
    pub froh: f64,
}

/// Parameters for `roh_mhmm` matching `scikit-allel.roh_mhmm` defaults.
#[derive(Debug, Clone, Copy)]
pub struct RohOptions<'a> {
    pub phet_roh: f64,
    pub phet_nonroh: &'a [f64],
    pub transition: f64,
    pub min_roh: u64,
    pub contig_size: Option<u64>,
}

impl Default for RohOptions<'_> {
    fn default() -> Self {
        Self {
            phet_roh: 0.001,
            phet_nonroh: &[0.0025, 0.01],
            transition: 1e-6,
            min_roh: 0,
            contig_size: None,
        }
    }
}

/// Multiply two row-major `(s x s)` matrices in the max-plus (tropical) semiring.
fn tropical_mul(a: &[f64], b: &[f64], s: usize, out: &mut [f64]) {
    for i in 0..s {
        for j in 0..s {
            let mut best = f64::NEG_INFINITY;
            for k in 0..s {
                let v = a[i * s + k] + b[k * s + j];
                if v > best {
                    best = v;
                }
            }
            out[i * s + j] = best;
        }
    }
}

/// Exact max-plus matrix power `M^steps` using precomputed `pows[k] = M^{2^k}`.
#[inline]
fn tropical_pow_from_table(
    pows: &[Vec<f64>],
    mut steps: u64,
    s: usize,
    out_mat: &mut [f64],
    tmp: &mut [f64],
) {
    for i in 0..s {
        for j in 0..s {
            out_mat[i * s + j] = if i == j { 0.0 } else { f64::NEG_INFINITY };
        }
    }
    let mut bit = 0usize;
    while steps > 0 {
        if steps & 1 == 1 {
            tropical_mul(out_mat, &pows[bit], s, tmp);
            out_mat.copy_from_slice(tmp);
        }
        steps >>= 1;
        bit += 1;
    }
}

/// Fast zero-allocation stack path for `S == 3` (scikit-allel default: 1 ROH + 2 non-ROH states).
#[inline(always)]
fn tmul_3x3(a: &[f64; 9], b: &[f64; 9]) -> [f64; 9] {
    let mut out = [f64::NEG_INFINITY; 9];
    for i in 0..3 {
        let ai = i * 3;
        let a0 = a[ai];
        let a1 = a[ai + 1];
        let a2 = a[ai + 2];
        for j in 0..3 {
            let v0 = a0 + b[j];
            let v1 = a1 + b[3 + j];
            let v2 = a2 + b[6 + j];
            out[ai + j] = v0.max(v1).max(v2);
        }
    }
    out
}

#[inline(always)]
fn tpow_3x3(pows: &[[f64; 9]], mut steps: u64) -> [f64; 9] {
    let mut res = [
        0.0,
        f64::NEG_INFINITY,
        f64::NEG_INFINITY,
        f64::NEG_INFINITY,
        0.0,
        f64::NEG_INFINITY,
        f64::NEG_INFINITY,
        f64::NEG_INFINITY,
        0.0,
    ];
    let mut bit = 0usize;
    while steps > 0 {
        if steps & 1 == 1 {
            res = tmul_3x3(&res, &pows[bit]);
        }
        steps >>= 1;
        bit += 1;
    }
    res
}

/// Advance Viterbi DP across a gap of `gap_len` identical homozygous bases (1..=gap_len)
/// and record the optimal transition matrix `G` so backtracking can recover whether the
/// gap stayed in ROH or switched states.
#[inline]
fn build_hom_step_matrix(log_t: &[f64], log_hom: &[f64], s: usize) -> Vec<f64> {
    let mut m = vec![f64::NEG_INFINITY; s * s];
    for i in 0..s {
        for j in 0..s {
            m[i * s + j] = log_t[i * s + j] + log_hom[j];
        }
    }
    m
}

/// Call Runs of Homozygosity for one diploid individual using an exact gap-skipping Viterbi HMM.
///
/// - `dosages`: per-variant genotypes (`0` = hom ref, `1` = het, `2` = hom alt, `<0` = missing).
/// - `positions`: strictly increasing 1-based genomic coordinates aligned with `dosages`.
/// - Missing calls (`< 0`) are treated as homozygous/uninformative (matching `scikit-allel`
///   where unobserved bases default to hom unless marked inaccessible).
pub fn roh_mhmm(dosages: &[i8], positions: &[u64], options: RohOptions<'_>) -> Result<RohResult> {
    if dosages.len() != positions.len() {
        return Err("dosages and positions must share length".into());
    }
    if options.phet_nonroh.is_empty()
        || !(0.0..1.0).contains(&options.phet_roh)
        || options
            .phet_nonroh
            .iter()
            .any(|&p| !(0.0..1.0).contains(&p))
        || !(0.0..1.0).contains(&options.transition)
    {
        return Err("invalid roh_mhmm probability parameters".into());
    }
    let contig_size = match options.contig_size {
        Some(c) if c > 0 => c,
        None => positions.last().copied().unwrap_or(0),
        _ => return Err("contig_size must be positive".into()),
    };
    if contig_size == 0 {
        return Ok(RohResult {
            segments: Vec::new(),
            froh: 0.0,
        });
    }

    let _pb = crate::progress::Task::spinner("roh_mhmm", "sites");
    let s = 1 + options.phet_nonroh.len();
    let mut het_p = Vec::with_capacity(s);
    het_p.push(options.phet_roh);
    het_p.extend_from_slice(options.phet_nonroh);

    let log_hom: Vec<f64> = het_p.iter().map(|&p| (1.0 - p).ln()).collect();
    let log_het: Vec<f64> = het_p
        .iter()
        .map(|&p| p.max(f64::MIN_POSITIVE).ln())
        .collect();

    let stay = (1.0 - options.transition).ln();
    let switch = (options.transition / (s - 1) as f64)
        .max(f64::MIN_POSITIVE)
        .ln();
    let mut log_t = vec![switch; s * s];
    for i in 0..s {
        log_t[i * s + i] = stay;
    }
    let hom_step = build_hom_step_matrix(&log_t, &log_hom, s);

    // Collect het sites within [1, contig_size]. Non-het bases are treated as hom.
    let mut het_pos: Vec<u64> = Vec::new();
    let mut prev = 0u64;
    for (&g, &pos) in dosages.iter().zip(positions) {
        if pos == 0 || pos <= prev {
            return Err("positions must be 1-based and strictly increasing".into());
        }
        prev = pos;
        if pos > contig_size {
            continue;
        }
        if g == 1 {
            het_pos.push(pos);
        } else if g > 2 {
            return Err("roh_mhmm expects diploid dosages in 0, 1, 2, or <0".into());
        }
    }

    // Event points: start at pos 1, each het position, and end at contig_size.
    // Between consecutive events lies a homogeneous run of homozygous bases.
    #[derive(Clone, Copy)]
    struct Event {
        pos: u64,
        is_het: bool,
    }
    let mut events = Vec::with_capacity(het_pos.len() + 2);
    if het_pos.first().copied() != Some(1) {
        events.push(Event {
            pos: 1,
            is_het: false,
        });
    }
    for &p in &het_pos {
        events.push(Event {
            pos: p,
            is_het: true,
        });
    }
    if het_pos.last().copied() != Some(contig_size) {
        events.push(Event {
            pos: contig_size,
            is_het: false,
        });
    }

    let n_ev = events.len();
    let log_start = -(s as f64).ln();
    let mut dp = vec![0.0f64; s];
    let first_emit = if events[0].is_het { &log_het } else { &log_hom };
    for j in 0..s {
        dp[j] = log_start + first_emit[j];
    }

    let mut back = vec![0usize; n_ev * s];
    let mut next_dp = vec![0.0f64; s];
    let mut gap_lens = vec![0u64; n_ev];
    let max_bits = (64 - contig_size.leading_zeros()) as usize;

    if s == 3 {
        let mut base = [0.0f64; 9];
        base.copy_from_slice(&hom_step);
        let mut lt = [0.0f64; 9];
        lt.copy_from_slice(&log_t);
        let mut pows = Vec::with_capacity(max_bits.max(1));
        pows.push(base);
        for k in 1..max_bits {
            let prev = pows[k - 1];
            pows.push(tmul_3x3(&prev, &prev));
        }
        let mut dp3 = [dp[0], dp[1], dp[2]];
        for e_idx in 1..n_ev {
            let gap = events[e_idx].pos - events[e_idx - 1].pos;
            gap_lens[e_idx] = gap;
            let pre = tpow_3x3(&pows, gap - 1);
            // Fuse `pre * log_t` directly into the 3x3 DP step (zero heap allocations!).
            let trans = tmul_3x3(&pre, &lt);
            let emit = if events[e_idx].is_het {
                [log_het[0], log_het[1], log_het[2]]
            } else {
                [log_hom[0], log_hom[1], log_hom[2]]
            };
            let mut ndp = [0.0f64; 3];
            for j in 0..3 {
                let c0 = dp3[0] + trans[j] + emit[j];
                let c1 = dp3[1] + trans[3 + j] + emit[j];
                let c2 = dp3[2] + trans[6 + j] + emit[j];
                let (bv, bp) = if c1 > c0 { (c1, 1) } else { (c0, 0) };
                let (bv, bp) = if c2 > bv { (c2, 2) } else { (bv, bp) };
                ndp[j] = bv;
                back[e_idx * 3 + j] = bp;
            }
            dp3 = ndp;
        }
        dp.copy_from_slice(&dp3);
    } else {
        let mut pows = Vec::with_capacity(max_bits.max(1));
        pows.push(hom_step.clone());
        let mut sq = vec![f64::NEG_INFINITY; s * s];
        for k in 1..max_bits {
            tropical_mul(&pows[k - 1], &pows[k - 1], s, &mut sq);
            pows.push(sq.clone());
        }
        let mut pre_mat = vec![f64::NEG_INFINITY; s * s];
        let mut tmp_mat = vec![f64::NEG_INFINITY; s * s];
        let mut trans_mat = vec![f64::NEG_INFINITY; s * s];
        for e_idx in 1..n_ev {
            let gap = events[e_idx].pos - events[e_idx - 1].pos;
            gap_lens[e_idx] = gap;
            tropical_pow_from_table(&pows, gap - 1, s, &mut pre_mat, &mut tmp_mat);
            tropical_mul(&pre_mat, &log_t, s, &mut trans_mat);
            let emit = if events[e_idx].is_het {
                &log_het
            } else {
                &log_hom
            };
            for j in 0..s {
                let mut best_val = f64::NEG_INFINITY;
                let mut best_prev = 0usize;
                for i in 0..s {
                    let cand = dp[i] + trans_mat[i * s + j] + emit[j];
                    if cand > best_val {
                        best_val = cand;
                        best_prev = i;
                    }
                }
                next_dp[j] = best_val;
                back[e_idx * s + j] = best_prev;
            }
            std::mem::swap(&mut dp, &mut next_dp);
        }
    }

    // Backtrack event states.
    let mut states = vec![0usize; n_ev];
    let mut best_last = 0usize;
    let mut best_score = dp[0];
    for (j, &val) in dp.iter().enumerate().skip(1) {
        if val > best_score {
            best_score = val;
            best_last = j;
        }
    }
    states[n_ev - 1] = best_last;
    for e_idx in (1..n_ev).rev() {
        states[e_idx - 1] = back[e_idx * s + states[e_idx]];
    }

    // Convert event-level ROH runs into 1-based inclusive intervals.
    // When consecutive events differ in state across a hom gap, compute the exact switch offset:
    // staying in ROH is strictly favored over non-ROH on hom bases, so if either endpoint is ROH
    // the exact breakpoint is where stay-ROH beats stay-non-ROH (or first/last step).
    let mut segments: Vec<RohSegment> = Vec::new();
    let mut roh_start: Option<u64> = (states[0] == 0).then_some(events[0].pos);
    for e_idx in 1..n_ev {
        let prev_s = states[e_idx - 1];
        let cur_s = states[e_idx];
        let prev_p = events[e_idx - 1].pos;
        let cur_p = events[e_idx].pos;
        let gap = gap_lens[e_idx];
        match (prev_s == 0, cur_s == 0) {
            (true, true) => {
                // Both endpoints in ROH; whole gap stays in ROH (since stay > switch on hom).
            }
            (true, false) => {
                // Leaving ROH after prev_p (switch happens immediately before the het site).
                let stop = cur_p - 1;
                if let Some(st) = roh_start.take()
                    && stop >= st
                {
                    let len = stop - st + 1;
                    if len >= options.min_roh {
                        segments.push(RohSegment {
                            start: st,
                            stop,
                            length: len,
                            is_marginal: st == 1 || stop == contig_size,
                        });
                    }
                }
            }
            (false, true) => {
                // Entering ROH right after the previous het site (or at pos 1 if the first event
                // was non-het and non-ROH, or at cur_p if gap == 1).
                let st = if (gap > 1 && events[e_idx - 1].is_het)
                    || (prev_p == 1 && !events[e_idx - 1].is_het && prev_s != 0)
                {
                    prev_p + 1
                } else {
                    cur_p
                };
                roh_start = Some(st);
            }
            (false, false) => {
                // Check if an internal hom gap (`gap - 1` bases: `prev_p + 1 ..= cur_p - 1`)
                // is more likely to switch into ROH and back.
                if gap >= 2 {
                    let best_nonroh = log_hom[prev_s].max(log_hom[cur_s]);
                    let gain_per_bp = log_hom[0] - best_nonroh;
                    let entry_cost = if prev_s == cur_s { 2.0 } else { 1.0 } * (stay - switch);
                    if gain_per_bp > 0.0 && ((gap - 1) as f64) * gain_per_bp > entry_cost {
                        let st = prev_p + 1;
                        let stop = cur_p - 1;
                        let len = stop - st + 1;
                        if len >= options.min_roh {
                            segments.push(RohSegment {
                                start: st,
                                stop,
                                length: len,
                                is_marginal: st == 1 || stop == contig_size,
                            });
                        }
                    }
                }
            }
        }
    }
    if let Some(st) = roh_start {
        let stop = contig_size;
        let len = stop - st + 1;
        if len >= options.min_roh {
            segments.push(RohSegment {
                start: st,
                stop,
                length: len,
                is_marginal: st == 1 || stop == contig_size,
            });
        }
    }
    let total_roh: u64 = segments.iter().map(|seg| seg.length).sum();
    let froh = total_roh as f64 / contig_size as f64;
    Ok(RohResult { segments, froh })
}
