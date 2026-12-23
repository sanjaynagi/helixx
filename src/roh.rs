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

/// Tropical vector-matrix multiply for `S == 3`, tracking each destination's winning origin state.
///
/// Exploits associativity of max-plus multiplication: applying `v * (M^{gap-1} * lt)` as a
/// sequence of `1x3 * 3x3` vector-matrix steps does 9 adds + 6 maxes per step instead of
/// 27 adds + 18 maxes for a `3x3 * 3x3` matrix multiply.
#[inline(always)]
fn vec_tmul_3x3_origin(v: [f64; 3], o: [u8; 3], m: &[f64; 9]) -> ([f64; 3], [u8; 3]) {
    let c00 = v[0] + m[0];
    let c10 = v[1] + m[3];
    let c20 = v[2] + m[6];
    let (bv0, bo0) = if c10 > c00 { (c10, o[1]) } else { (c00, o[0]) };
    let (bv0, bo0) = if c20 > bv0 { (c20, o[2]) } else { (bv0, bo0) };

    let c01 = v[0] + m[1];
    let c11 = v[1] + m[4];
    let c21 = v[2] + m[7];
    let (bv1, bo1) = if c11 > c01 { (c11, o[1]) } else { (c01, o[0]) };
    let (bv1, bo1) = if c21 > bv1 { (c21, o[2]) } else { (bv1, bo1) };

    let c02 = v[0] + m[2];
    let c12 = v[1] + m[5];
    let c22 = v[2] + m[8];
    let (bv2, bo2) = if c12 > c02 { (c12, o[1]) } else { (c02, o[0]) };
    let (bv2, bo2) = if c22 > bv2 { (c22, o[2]) } else { (bv2, bo2) };

    ([bv0, bv1, bv2], [bo0, bo1, bo2])
}

/// Single `S == 3` Viterbi step using precomputed `small_trans` for small gaps and
/// binary vector-matrix exponentiation for large gaps. Returns `(new_dp, packed_back)`.
#[inline(always)]
fn step_dp3(
    dp: [f64; 3],
    gap: u64,
    emit: [f64; 3],
    small_trans: &[[f64; 9]],
    pows: &[[f64; 9]],
    lt: &[f64; 9],
) -> ([f64; 3], u8) {
    let g = gap - 1;
    let (bv0, bp0, bv1, bp1, bv2, bp2) = if (g as usize) < small_trans.len() {
        let m = &small_trans[g as usize];
        let c00 = dp[0] + m[0];
        let c10 = dp[1] + m[3];
        let c20 = dp[2] + m[6];
        let (bv0, bp0) = if c10 > c00 { (c10, 1u8) } else { (c00, 0u8) };
        let (bv0, bp0) = if c20 > bv0 { (c20, 2u8) } else { (bv0, bp0) };

        let c01 = dp[0] + m[1];
        let c11 = dp[1] + m[4];
        let c21 = dp[2] + m[7];
        let (bv1, bp1) = if c11 > c01 { (c11, 1u8) } else { (c01, 0u8) };
        let (bv1, bp1) = if c21 > bv1 { (c21, 2u8) } else { (bv1, bp1) };

        let c02 = dp[0] + m[2];
        let c12 = dp[1] + m[5];
        let c22 = dp[2] + m[8];
        let (bv2, bp2) = if c12 > c02 { (c12, 1u8) } else { (c02, 0u8) };
        let (bv2, bp2) = if c22 > bv2 { (c22, 2u8) } else { (bv2, bp2) };

        (bv0, bp0, bv1, bp1, bv2, bp2)
    } else {
        let mut v = dp;
        let mut o = [0u8, 1u8, 2u8];
        let mut rem = g;
        while rem != 0 {
            let bit = rem.trailing_zeros() as usize;
            (v, o) = vec_tmul_3x3_origin(v, o, &pows[bit]);
            rem &= rem - 1;
        }
        (v, o) = vec_tmul_3x3_origin(v, o, lt);
        (v[0], o[0], v[1], o[1], v[2], o[2])
    };
    let packed = bp0 | (bp1 << 2) | (bp2 << 4);
    ([bv0 + emit[0], bv1 + emit[1], bv2 + emit[2]], packed)
}

#[inline(always)]
fn tmul_2x2(a: &[f64; 4], b: &[f64; 4]) -> [f64; 4] {
    [
        (a[0] + b[0]).max(a[1] + b[2]),
        (a[0] + b[1]).max(a[1] + b[3]),
        (a[2] + b[0]).max(a[3] + b[2]),
        (a[2] + b[1]).max(a[3] + b[3]),
    ]
}

#[inline(always)]
fn vec_tmul_2x2_origin(v: [f64; 2], o: [u8; 2], m: &[f64; 4]) -> ([f64; 2], [u8; 2]) {
    let c00 = v[0] + m[0];
    let c10 = v[1] + m[2];
    let (bv0, bo0) = if c10 > c00 { (c10, o[1]) } else { (c00, o[0]) };

    let c01 = v[0] + m[1];
    let c11 = v[1] + m[3];
    let (bv1, bo1) = if c11 > c01 { (c11, o[1]) } else { (c01, o[0]) };

    ([bv0, bv1], [bo0, bo1])
}

#[inline(always)]
fn step_dp2(
    dp: [f64; 2],
    gap: u64,
    emit: [f64; 2],
    small_trans: &[[f64; 4]],
    pows: &[[f64; 4]],
    lt: &[f64; 4],
) -> ([f64; 2], u64) {
    let g = gap - 1;
    let (bv0, bp0, bv1, bp1) = if (g as usize) < small_trans.len() {
        let m = &small_trans[g as usize];
        let c00 = dp[0] + m[0];
        let c10 = dp[1] + m[2];
        let (bv0, bp0) = if c10 > c00 { (c10, 1u64) } else { (c00, 0u64) };

        let c01 = dp[0] + m[1];
        let c11 = dp[1] + m[3];
        let (bv1, bp1) = if c11 > c01 { (c11, 1u64) } else { (c01, 0u64) };

        (bv0, bp0, bv1, bp1)
    } else {
        let mut v = dp;
        let mut o = [0u8, 1u8];
        let mut rem = g;
        while rem != 0 {
            let bit = rem.trailing_zeros() as usize;
            (v, o) = vec_tmul_2x2_origin(v, o, &pows[bit]);
            rem &= rem - 1;
        }
        (v, o) = vec_tmul_2x2_origin(v, o, lt);
        (v[0], o[0] as u64, v[1], o[1] as u64)
    };
    let bits = bp0 | (bp1 << 1);
    ([bv0 + emit[0], bv1 + emit[1]], bits)
}

#[inline(always)]
fn push_segment_if_valid(
    segments: &mut Vec<RohSegment>,
    st: u64,
    stop: u64,
    min_roh: u64,
    contig_size: u64,
) {
    if stop >= st {
        let len = stop - st + 1;
        if len >= min_roh {
            segments.push(RohSegment {
                start: st,
                stop,
                length: len,
                is_marginal: st == 1 || stop == contig_size,
            });
        }
    }
}

/// Backtrack directly into `segments` (in reverse order, then reversed once at the end),
/// eliminating the temporary `states` array allocation.
#[inline]
#[allow(clippy::too_many_arguments)]
fn backtrack_segments<F>(
    event_pos: &[u64],
    first_is_het: bool,
    best_last: usize,
    log_hom: &[f64],
    stay: f64,
    switch: f64,
    min_roh: u64,
    contig_size: u64,
    unpack_prev: F,
) -> RohResult
where
    F: Fn(usize, usize) -> usize,
{
    let n_ev = event_pos.len();
    let mut segments: Vec<RohSegment> = Vec::new();
    let mut cur_s = best_last;
    let mut roh_stop: Option<u64> = (cur_s == 0).then_some(contig_size);
    let stay_minus_switch = stay - switch;

    for e_idx in (1..n_ev).rev() {
        let prev_s = unpack_prev(e_idx, cur_s);
        let prev_p = event_pos[e_idx - 1];
        let cur_p = event_pos[e_idx];
        let gap = cur_p - prev_p;
        match (prev_s == 0, cur_s == 0) {
            (true, true) => {
                // Both endpoints in ROH; whole gap stays in ROH (since stay > switch on hom).
            }
            (true, false) => {
                // Leaving ROH after prev_p (switch happens immediately before the het site).
                roh_stop = Some(cur_p - 1);
            }
            (false, true) => {
                // Entering ROH right after the previous het site (or at pos 1 if the first event
                // was non-het and non-ROH, or at cur_p if gap == 1).
                let prev_is_het = if e_idx == 1 { first_is_het } else { true };
                let st = if (gap > 1 && prev_is_het) || (prev_p == 1 && !prev_is_het && prev_s != 0)
                {
                    prev_p + 1
                } else {
                    cur_p
                };
                if let Some(stop) = roh_stop.take() {
                    push_segment_if_valid(&mut segments, st, stop, min_roh, contig_size);
                }
            }
            (false, false) => {
                // Check if an internal hom gap (`gap - 1` bases: `prev_p + 1 ..= cur_p - 1`)
                // is more likely to switch into ROH and back.
                if gap >= 2 {
                    let best_nonroh = log_hom[prev_s].max(log_hom[cur_s]);
                    let gain_per_bp = log_hom[0] - best_nonroh;
                    let entry_cost = if prev_s == cur_s { 2.0 } else { 1.0 } * stay_minus_switch;
                    if gain_per_bp > 0.0 && ((gap - 1) as f64) * gain_per_bp > entry_cost {
                        push_segment_if_valid(
                            &mut segments,
                            prev_p + 1,
                            cur_p - 1,
                            min_roh,
                            contig_size,
                        );
                    }
                }
            }
        }
        cur_s = prev_s;
    }

    if let Some(stop) = roh_stop {
        push_segment_if_valid(&mut segments, event_pos[0], stop, min_roh, contig_size);
    }
    segments.reverse();
    let total_roh: u64 = segments.iter().map(|seg| seg.length).sum();
    let froh = total_roh as f64 / contig_size as f64;
    RohResult { segments, froh }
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

    let max_bits = (64 - contig_size.leading_zeros()) as usize;
    const SMALL_CACHE: usize = 256;
    let cache_len = SMALL_CACHE.min(contig_size as usize);

    // Fast path for `S == 3` (scikit-allel default: 1 ROH + 2 non-ROH states).
    // Fuses position/dosage validation, het-event collection, and Viterbi DP into a single
    // pass over `(dosages, positions)`. Packs all 3 two-bit backpointers per event into 1 byte.
    if s == 3 {
        let base: [f64; 9] = [
            hom_step[0],
            hom_step[1],
            hom_step[2],
            hom_step[3],
            hom_step[4],
            hom_step[5],
            hom_step[6],
            hom_step[7],
            hom_step[8],
        ];
        let lt: [f64; 9] = [
            log_t[0], log_t[1], log_t[2], log_t[3], log_t[4], log_t[5], log_t[6], log_t[7],
            log_t[8],
        ];
        let mut small_trans = Vec::with_capacity(cache_len);
        small_trans.push(lt);
        for g in 1..cache_len {
            let prev = small_trans[g - 1];
            small_trans.push(tmul_3x3(&base, &prev));
        }
        let mut pows = Vec::with_capacity(max_bits.max(1));
        pows.push(base);
        for k in 1..max_bits {
            let prev = pows[k - 1];
            pows.push(tmul_3x3(&prev, &prev));
        }

        let log_hom3 = [log_hom[0], log_hom[1], log_hom[2]];
        let log_het3 = [log_het[0], log_het[1], log_het[2]];
        let log_start = -(3.0f64).ln();

        let mut dp3 = [
            log_start + log_hom3[0],
            log_start + log_hom3[1],
            log_start + log_hom3[2],
        ];
        let mut event_pos: Vec<u64> = Vec::new();
        let mut back: Vec<u8> = Vec::new();
        event_pos.push(1);
        back.push(0);
        let mut first_is_het = false;
        let mut last_ev_pos = 1u64;
        let mut prev = 0u64;

        for (&g, &pos) in dosages.iter().zip(positions) {
            if pos <= prev {
                return Err("positions must be 1-based and strictly increasing".into());
            }
            prev = pos;
            if pos > contig_size {
                continue;
            }
            if g == 1 {
                if pos == 1 {
                    first_is_het = true;
                    dp3 = [
                        log_start + log_het3[0],
                        log_start + log_het3[1],
                        log_start + log_het3[2],
                    ];
                } else {
                    let (ndp, packed) =
                        step_dp3(dp3, pos - last_ev_pos, log_het3, &small_trans, &pows, &lt);
                    dp3 = ndp;
                    event_pos.push(pos);
                    back.push(packed);
                    last_ev_pos = pos;
                }
            } else if g > 2 {
                return Err("roh_mhmm expects diploid dosages in 0, 1, 2, or <0".into());
            }
        }
        if last_ev_pos != contig_size {
            let (ndp, packed) = step_dp3(
                dp3,
                contig_size - last_ev_pos,
                log_hom3,
                &small_trans,
                &pows,
                &lt,
            );
            dp3 = ndp;
            event_pos.push(contig_size);
            back.push(packed);
        }

        let mut best_last = 0usize;
        let mut best_score = dp3[0];
        if dp3[1] > best_score {
            best_score = dp3[1];
            best_last = 1;
        }
        if dp3[2] > best_score {
            best_last = 2;
        }
        return Ok(backtrack_segments(
            &event_pos,
            first_is_het,
            best_last,
            &log_hom,
            stay,
            switch,
            options.min_roh,
            contig_size,
            |e_idx, cur_s| ((back[e_idx] >> (cur_s * 2)) & 3) as usize,
        ));
    }

    // Fast path for `S == 2` (1 ROH + 1 non-ROH state).
    // Fuses validation, event collection, and DP into a single pass with bit-packed `Vec<u64>`
    // backpointers (2 bits per event = 32 events per u64 word).
    if s == 2 {
        let base: [f64; 4] = [hom_step[0], hom_step[1], hom_step[2], hom_step[3]];
        let lt: [f64; 4] = [log_t[0], log_t[1], log_t[2], log_t[3]];
        let mut small_trans = Vec::with_capacity(cache_len);
        small_trans.push(lt);
        for g in 1..cache_len {
            let prev = small_trans[g - 1];
            small_trans.push(tmul_2x2(&base, &prev));
        }
        let mut pows = Vec::with_capacity(max_bits.max(1));
        pows.push(base);
        for k in 1..max_bits {
            let prev = pows[k - 1];
            pows.push(tmul_2x2(&prev, &prev));
        }

        let log_hom2 = [log_hom[0], log_hom[1]];
        let log_het2 = [log_het[0], log_het[1]];
        let log_start = -(2.0f64).ln();

        let mut dp2 = [log_start + log_hom2[0], log_start + log_hom2[1]];
        let mut event_pos: Vec<u64> = Vec::new();
        let mut back_words: Vec<u64> = vec![0u64];
        event_pos.push(1);
        let mut n_ev = 1usize;
        let mut first_is_het = false;
        let mut last_ev_pos = 1u64;
        let mut prev = 0u64;

        for (&g, &pos) in dosages.iter().zip(positions) {
            if pos <= prev {
                return Err("positions must be 1-based and strictly increasing".into());
            }
            prev = pos;
            if pos > contig_size {
                continue;
            }
            if g == 1 {
                if pos == 1 {
                    first_is_het = true;
                    dp2 = [log_start + log_het2[0], log_start + log_het2[1]];
                } else {
                    let (ndp, bits) =
                        step_dp2(dp2, pos - last_ev_pos, log_het2, &small_trans, &pows, &lt);
                    dp2 = ndp;
                    let slot = n_ev & 31;
                    if slot == 0 {
                        back_words.push(bits);
                    } else {
                        *back_words.last_mut().unwrap() |= bits << (slot * 2);
                    }
                    event_pos.push(pos);
                    n_ev += 1;
                    last_ev_pos = pos;
                }
            } else if g > 2 {
                return Err("roh_mhmm expects diploid dosages in 0, 1, 2, or <0".into());
            }
        }
        if last_ev_pos != contig_size {
            let (ndp, bits) = step_dp2(
                dp2,
                contig_size - last_ev_pos,
                log_hom2,
                &small_trans,
                &pows,
                &lt,
            );
            dp2 = ndp;
            let slot = n_ev & 31;
            if slot == 0 {
                back_words.push(bits);
            } else {
                *back_words.last_mut().unwrap() |= bits << (slot * 2);
            }
            event_pos.push(contig_size);
        }

        let best_last = usize::from(dp2[1] > dp2[0]);
        return Ok(backtrack_segments(
            &event_pos,
            first_is_het,
            best_last,
            &log_hom,
            stay,
            switch,
            options.min_roh,
            contig_size,
            |e_idx, cur_s| {
                let bit_idx = e_idx * 2 + cur_s;
                ((back_words[bit_idx >> 6] >> (bit_idx & 63)) & 1) as usize
            },
        ));
    }

    // General path for `S >= 4`.
    // Collect event positions: start at pos 1, each het position in (1, contig_size),
    // and end at contig_size.
    let mut event_pos: Vec<u64> = Vec::new();
    event_pos.push(1);
    let mut first_is_het = false;
    let mut last_ev_pos = 1u64;
    let mut prev = 0u64;
    for (&g, &pos) in dosages.iter().zip(positions) {
        if pos <= prev {
            return Err("positions must be 1-based and strictly increasing".into());
        }
        prev = pos;
        if pos > contig_size {
            continue;
        }
        if g == 1 {
            if pos == 1 {
                first_is_het = true;
            } else {
                event_pos.push(pos);
                last_ev_pos = pos;
            }
        } else if g > 2 {
            return Err("roh_mhmm expects diploid dosages in 0, 1, 2, or <0".into());
        }
    }
    let last_is_het = if last_ev_pos != contig_size {
        event_pos.push(contig_size);
        false
    } else {
        first_is_het || event_pos.len() > 1
    };

    let n_ev = event_pos.len();
    let log_start = -(s as f64).ln();
    let mut dp = vec![0.0f64; s];
    let first_emit = if first_is_het { &log_het } else { &log_hom };
    for j in 0..s {
        dp[j] = log_start + first_emit[j];
    }

    let mut back = vec![0usize; n_ev * s];
    let mut next_dp = vec![0.0f64; s];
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
        let gap = event_pos[e_idx] - event_pos[e_idx - 1];
        tropical_pow_from_table(&pows, gap - 1, s, &mut pre_mat, &mut tmp_mat);
        tropical_mul(&pre_mat, &log_t, s, &mut trans_mat);
        let is_het = if e_idx == n_ev - 1 { last_is_het } else { true };
        let emit = if is_het { &log_het } else { &log_hom };
        for j in 0..s {
            let mut best_val = f64::NEG_INFINITY;
            let mut best_prev = 0usize;
            for i in 0..s {
                let cand = dp[i] + trans_mat[i * s + j];
                if cand > best_val {
                    best_val = cand;
                    best_prev = i;
                }
            }
            next_dp[j] = best_val + emit[j];
            back[e_idx * s + j] = best_prev;
        }
        std::mem::swap(&mut dp, &mut next_dp);
    }

    let mut best_last = 0usize;
    let mut best_score = dp[0];
    for (j, &val) in dp.iter().enumerate().skip(1) {
        if val > best_score {
            best_score = val;
            best_last = j;
        }
    }
    Ok(backtrack_segments(
        &event_pos,
        first_is_het,
        best_last,
        &log_hom,
        stay,
        switch,
        options.min_roh,
        contig_size,
        |e_idx, cur_s| back[e_idx * s + cur_s],
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Exact reference per-base Viterbi for small contigs to verify our gap-skipping
    /// fast paths (`s == 2`, `s == 3`, `s >= 4`) produce identical ROH segments.
    fn reference_per_base_roh(
        dosages: &[i8],
        positions: &[u64],
        options: RohOptions<'_>,
    ) -> RohResult {
        let contig_size = options
            .contig_size
            .unwrap_or_else(|| positions.last().copied().unwrap_or(0))
            as usize;
        if contig_size == 0 {
            return RohResult {
                segments: Vec::new(),
                froh: 0.0,
            };
        }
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

        let mut is_het = vec![false; contig_size];
        for (&g, &pos) in dosages.iter().zip(positions) {
            if pos <= contig_size as u64 && g == 1 {
                is_het[(pos - 1) as usize] = true;
            }
        }

        let log_start = -(s as f64).ln();
        let mut dp = vec![0.0f64; s];
        let emit0 = if is_het[0] { &log_het } else { &log_hom };
        for j in 0..s {
            dp[j] = log_start + emit0[j];
        }
        let mut back = vec![0usize; contig_size * s];
        let mut ndp = vec![0.0f64; s];
        for t in 1..contig_size {
            let emit = if is_het[t] { &log_het } else { &log_hom };
            for j in 0..s {
                let mut best_v = f64::NEG_INFINITY;
                let mut best_i = 0usize;
                for (i, &dp_i) in dp.iter().enumerate().take(s) {
                    let tr = if i == j { stay } else { switch };
                    let cand = dp_i + tr;
                    if cand > best_v {
                        best_v = cand;
                        best_i = i;
                    }
                }
                ndp[j] = best_v + emit[j];
                back[t * s + j] = best_i;
            }
            std::mem::swap(&mut dp, &mut ndp);
        }

        let mut states = vec![0usize; contig_size];
        let mut best_last = 0usize;
        let mut best_s = dp[0];
        for (j, &v) in dp.iter().enumerate().skip(1) {
            if v > best_s {
                best_s = v;
                best_last = j;
            }
        }
        states[contig_size - 1] = best_last;
        for t in (1..contig_size).rev() {
            states[t - 1] = back[t * s + states[t]];
        }

        let mut segments = Vec::new();
        let mut i = 0;
        while i < contig_size {
            if states[i] == 0 {
                let st = i + 1;
                while i < contig_size && states[i] == 0 {
                    i += 1;
                }
                let stop = i;
                let len = (stop - st + 1) as u64;
                if len >= options.min_roh {
                    segments.push(RohSegment {
                        start: st as u64,
                        stop: stop as u64,
                        length: len,
                        is_marginal: st == 1 || stop == contig_size,
                    });
                }
            } else {
                i += 1;
            }
        }
        let total_roh: u64 = segments.iter().map(|seg| seg.length).sum();
        RohResult {
            segments,
            froh: total_roh as f64 / contig_size as f64,
        }
    }

    #[test]
    fn roh_matches_reference_across_state_counts_and_gaps() {
        let state_configs: [&[f64]; 3] = [&[0.01], &[0.0025, 0.01], &[0.0025, 0.01, 0.05]];
        let positions: Vec<u64> = vec![
            1, 2, 3, 10, 12, 15, 300, 302, 305, 310, 315, 320, 900, 1200, 1201, 1500,
        ];
        let dosages: Vec<i8> = vec![1, 0, 1, 2, 1, -1, 1, 1, 2, 1, 0, 1, 1, 2, 1, 1];
        for phet_nonroh in state_configs {
            let opts = RohOptions {
                phet_roh: 0.001,
                phet_nonroh,
                transition: 1e-4,
                min_roh: 0,
                contig_size: Some(1500),
            };
            let got = roh_mhmm(&dosages, &positions, opts).unwrap();
            let exp = reference_per_base_roh(&dosages, &positions, opts);
            assert_eq!(
                got.segments,
                exp.segments,
                "mismatch for s={}",
                1 + phet_nonroh.len()
            );
            assert!((got.froh - exp.froh).abs() < 1e-12);
        }
    }

    #[test]
    fn roh_edge_cases_and_errors() {
        let opts = RohOptions {
            contig_size: Some(1),
            ..Default::default()
        };
        let r_hom = roh_mhmm(&[0], &[1], opts).unwrap();
        let r_het = roh_mhmm(&[1], &[1], opts).unwrap();
        assert_eq!(r_hom, reference_per_base_roh(&[0], &[1], opts));
        assert_eq!(r_het, reference_per_base_roh(&[1], &[1], opts));

        let opts_empty = RohOptions {
            contig_size: Some(500),
            ..Default::default()
        };
        assert_eq!(
            roh_mhmm(&[], &[], opts_empty).unwrap(),
            reference_per_base_roh(&[], &[], opts_empty)
        );

        let opts_gt = RohOptions {
            contig_size: Some(100),
            ..Default::default()
        };
        let r_gt = roh_mhmm(&[1, 1], &[50, 200], opts_gt).unwrap();
        assert_eq!(r_gt, reference_per_base_roh(&[1, 1], &[50, 200], opts_gt));

        let opts_err = RohOptions {
            contig_size: Some(10),
            ..Default::default()
        };
        assert!(roh_mhmm(&[0], &[0], opts_err).is_err());
        assert!(roh_mhmm(&[0, 1], &[5, 5], RohOptions::default()).is_err());
        assert!(roh_mhmm(&[3], &[1], RohOptions::default()).is_err());
        assert!(roh_mhmm(&[0], &[1, 2], RohOptions::default()).is_err());
    }
}
