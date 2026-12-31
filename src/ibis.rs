//! IBIS: rapid, phase-free IBD1 and IBD2 segment calling (Seidman et al. 2020, AJHG).
//!
//! Packs diploid biallelic dosages (`0, 1, 2`, negative = missing) into 64-SNP
//! `u64` bitboards (`hom0`, `het`, `hom2`) so opposite-homozygote detection
//! (IBD1) and genotype-mismatch detection (IBD2) execute in a few hardware
//! bitwise instructions and `popcnt` per 64 SNPs.
use crate::{Result, bitboard::DiploidBitboards};

/// Type of identity-by-descent segment.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IbdKind {
    /// Shares at least one haplotype (low opposite-homozygote rate).
    Ibd1,
    /// Shares both haplotypes (low total genotype-mismatch rate).
    Ibd2,
}

/// A detected IBD segment between two samples.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct IbdSegment {
    pub sample_a: usize,
    pub sample_b: usize,
    pub kind: IbdKind,
    pub start_idx: usize,
    pub end_idx: usize,
    pub start_pos: u64,
    pub end_pos: u64,
    pub start_cm: f64,
    pub end_cm: f64,
    pub n_snps: usize,
    pub n_called: usize,
    pub n_errors: usize,
}

/// Tuning parameters matching Seidman et al. (2020) IBIS defaults.
#[derive(Clone, Copy, Debug)]
pub struct IbisOptions<'a> {
    /// Physical length threshold in base pairs for IBD1 segments.
    pub min_len_bp: u64,
    /// Genetic map length threshold in cM (used when `map_cm` is supplied).
    pub min_cm: f64,
    /// Minimum marker count for a reported segment.
    pub min_snps: usize,
    /// Maximum allowed opposite-homozygote error rate for IBD1 (default 0.004 = 0.4%).
    pub error_rate_ibd1: f64,
    /// Maximum allowed genotype-mismatch error rate for IBD2 (default 0.008 = 0.8%).
    pub error_rate_ibd2: f64,
    /// Maximum errors allowed inside a single 64-SNP block before splitting a run.
    pub max_block_errors: u32,
    /// Optional genetic map positions in centiMorgans aligned with `positions`.
    pub map_cm: Option<&'a [f64]>,
    /// Also call IBD2 segments.
    pub call_ibd2: bool,
    /// Minimum marker count for IBD2 segments (defaults to `min_snps` when `None`).
    pub min_snps_ibd2: Option<usize>,
    /// Minimum physical length in bp for IBD2 segments (defaults to `min_len_bp` when `None`).
    pub min_len_bp_ibd2: Option<u64>,
    /// Minimum genetic length in cM for IBD2 segments (defaults to `min_cm` when `None`).
    pub min_cm_ibd2: Option<f64>,
}

impl Default for IbisOptions<'_> {
    fn default() -> Self {
        Self {
            min_len_bp: 2_000_000,
            min_cm: 0.0,
            min_snps: 256,
            error_rate_ibd1: 0.004,
            error_rate_ibd2: 0.008,
            max_block_errors: 1,
            map_cm: None,
            call_ibd2: true,
            min_snps_ibd2: None,
            min_len_bp_ibd2: None,
            min_cm_ibd2: None,
        }
    }
}

#[derive(Clone, Copy)]
struct SegParams {
    kind: IbdKind,
    min_len_bp: u64,
    min_cm: f64,
    min_snps: usize,
    max_error_rate: f64,
    max_block_errors: u32,
}

#[derive(Clone, Copy)]
struct SegCandidate {
    sample_a: usize,
    sample_b: usize,
    start_idx: usize,
    end_idx: usize,
    n_called: usize,
    n_errors: usize,
}

fn emit_if_valid(
    out: &mut Vec<IbdSegment>,
    cand: SegCandidate,
    positions: &[u64],
    map_cm: Option<&[f64]>,
    params: SegParams,
) {
    if cand.end_idx < cand.start_idx || cand.n_called == 0 {
        return;
    }
    let n_snps = cand.end_idx - cand.start_idx + 1;
    if n_snps < params.min_snps {
        return;
    }
    let start_pos = positions[cand.start_idx];
    let end_pos = positions[cand.end_idx];
    if end_pos.saturating_sub(start_pos) < params.min_len_bp {
        return;
    }
    let (start_cm, end_cm) = match map_cm {
        Some(m) => (m[cand.start_idx], m[cand.end_idx]),
        None => (0.0, 0.0),
    };
    if map_cm.is_some() && (end_cm - start_cm) < params.min_cm {
        return;
    }
    if (cand.n_errors as f64) > (cand.n_called as f64) * params.max_error_rate {
        return;
    }
    out.push(IbdSegment {
        sample_a: cand.sample_a,
        sample_b: cand.sample_b,
        kind: params.kind,
        start_idx: cand.start_idx,
        end_idx: cand.end_idx,
        start_pos,
        end_pos,
        start_cm,
        end_cm,
        n_snps,
        n_called: cand.n_called,
        n_errors: cand.n_errors,
    });
}

/// # Safety
/// Caller must verify `is_x86_feature_detected!("popcnt")`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "popcnt")]
unsafe fn scan_pair_mode_popcnt<const IBD2: bool>(
    cohort: &DiploidBitboards,
    i: usize,
    j: usize,
    params: SegParams,
    cands: &mut Vec<SegCandidate>,
) {
    scan_pair_mode::<IBD2>(cohort, i, j, params, cands);
}

#[inline(always)]
fn ibis_block_fails<const MODE: u8>(errors: u64, limit: u32) -> bool {
    // OpenEvolve (autonomous codex_app_server): eliminate `popcnt` when skipping
    // failing blocks for the common `max_block_errors == 0` or `1` modes.
    match MODE {
        0 => errors != 0,
        1 => (errors & errors.wrapping_sub(1)) != 0,
        _ => errors.count_ones() > limit,
    }
}

#[inline(always)]
fn ibis_block_errors<const MODE: u8>(errors: u64) -> u32 {
    match MODE {
        0 => (errors != 0) as u32,
        1 => (errors != 0) as u32 + ((errors & errors.wrapping_sub(1)) != 0) as u32,
        _ => errors.count_ones(),
    }
}

#[inline(always)]
fn scan_pair_mode_dispatch<const IBD2: bool, const MODE: u8>(
    si: &[[u64; 3]],
    sj: &[[u64; 3]],
    nv: usize,
    i: usize,
    j: usize,
    limit: u32,
    cands: &mut Vec<SegCandidate>,
) {
    let nb = si.len();
    let mut active = false;
    let mut seg_start = 0usize;
    let mut seg_end = 0usize;
    let mut seg_called = 0usize;
    let mut seg_errors = 0usize;

    let last_valid_mask = if nv.is_multiple_of(64) {
        u64::MAX
    } else {
        (1u64 << (nv % 64)) - 1
    };

    let last = nb - 1;
    let mut b = 0usize;
    while b <= last {
        if !active {
            // Fast unrolled skip loop over failing interior blocks (valid_mask = u64::MAX).
            while b < last {
                let (h0i, h2i, h0j, h2j) = (si[b][0], si[b][2], sj[b][0], sj[b][2]);
                let em = if IBD2 {
                    let both = (h0i | si[b][1] | h2i) & (h0j | sj[b][1] | h2j);
                    ((h0i ^ h0j) | (h2i ^ h2j)) & both
                } else {
                    (h0i & h2j) | (h2i & h0j)
                };
                if !ibis_block_fails::<MODE>(em, limit) {
                    break;
                }
                b += 1;
                if b < last {
                    let (h0i, h2i, h0j, h2j) = (si[b][0], si[b][2], sj[b][0], sj[b][2]);
                    let em = if IBD2 {
                        let both = (h0i | si[b][1] | h2i) & (h0j | sj[b][1] | h2j);
                        ((h0i ^ h0j) | (h2i ^ h2j)) & both
                    } else {
                        (h0i & h2j) | (h2i & h0j)
                    };
                    if !ibis_block_fails::<MODE>(em, limit) {
                        break;
                    }
                    b += 1;
                }
            }
        }
        let valid_mask = if b == last { last_valid_mask } else { u64::MAX };
        let h0i = si[b][0];
        let h2i = si[b][2];
        let h0j = sj[b][0];
        let h2j = sj[b][2];
        let (err_mask, errs, pre_both) = if IBD2 {
            let h1i = si[b][1];
            let h1j = sj[b][1];
            let both = (h0i | h1i | h2i) & (h0j | h1j | h2j) & valid_mask;
            let em = ((h0i ^ h0j) | (h2i ^ h2j)) & both;
            (em, ibis_block_errors::<MODE>(em), both)
        } else {
            let em = ((h0i & h2j) | (h2i & h0j)) & valid_mask;
            (em, ibis_block_errors::<MODE>(em), 0)
        };
        if errs > limit && !active {
            b += 1;
            continue;
        }
        let both = if IBD2 {
            pre_both
        } else {
            let h1i = si[b][1];
            let h1j = sj[b][1];
            (h0i | h1i | h2i) & (h0j | h1j | h2j) & valid_mask
        };
        let block_start = b * 64;
        let block_end = (block_start + 64).min(nv) - 1;

        if errs <= limit {
            if !active {
                active = true;
                if errs > 0 {
                    let first_err = err_mask.trailing_zeros() as usize;
                    let after_err = block_start + first_err + 1;
                    if after_err <= block_end {
                        seg_start = after_err;
                        let tail_mask = if first_err < 63 {
                            valid_mask & !((1u64 << (first_err + 1)) - 1)
                        } else {
                            0
                        };
                        seg_called = (both & tail_mask).count_ones() as usize;
                        seg_errors = (err_mask & tail_mask).count_ones() as usize;
                    } else {
                        seg_start = block_start;
                        seg_called = both.count_ones() as usize;
                        seg_errors = errs as usize;
                    }
                } else {
                    seg_start = block_start;
                    seg_called = both.count_ones() as usize;
                    seg_errors = 0;
                }
            } else {
                seg_called += both.count_ones() as usize;
                seg_errors += errs as usize;
            }
            seg_end = block_end;
        } else if active {
            let first_err = err_mask.trailing_zeros() as usize;
            if first_err > 0 {
                let prefix_mask = (1u64 << first_err) - 1;
                seg_called += (both & prefix_mask).count_ones() as usize;
                seg_end = block_start + first_err - 1;
            }
            cands.push(SegCandidate {
                sample_a: i,
                sample_b: j,
                start_idx: seg_start,
                end_idx: seg_end,
                n_called: seg_called,
                n_errors: seg_errors,
            });
            active = false;
            let last_err = 63 - err_mask.leading_zeros() as usize;
            let after_last = block_start + last_err + 1;
            if after_last <= block_end {
                let tail_mask = if last_err < 63 {
                    valid_mask & !((1u64 << (last_err + 1)) - 1)
                } else {
                    0
                };
                active = true;
                seg_start = after_last;
                seg_end = block_end;
                seg_called = (both & tail_mask).count_ones() as usize;
                seg_errors = 0;
            }
        }
        b += 1;
    }
    if active {
        cands.push(SegCandidate {
            sample_a: i,
            sample_b: j,
            start_idx: seg_start,
            end_idx: seg_end,
            n_called: seg_called,
            n_errors: seg_errors,
        });
    }
}

#[inline(always)]
fn scan_pair_mode<const IBD2: bool>(
    cohort: &DiploidBitboards,
    i: usize,
    j: usize,
    params: SegParams,
    cands: &mut Vec<SegCandidate>,
) {
    let nb = cohort.n_blocks;
    let nv = cohort.n_variants;
    let si = cohort.sample(i);
    let sj = cohort.sample(j);
    cands.clear();
    if nb == 0 {
        return;
    }
    match params.max_block_errors {
        0 => scan_pair_mode_dispatch::<IBD2, 0>(si, sj, nv, i, j, 0, cands),
        1 => scan_pair_mode_dispatch::<IBD2, 1>(si, sj, nv, i, j, 1, cands),
        limit => scan_pair_mode_dispatch::<IBD2, 2>(si, sj, nv, i, j, limit, cands),
    }
    // Merge adjacent raw candidates separated only by an isolated error burst *before*
    // applying minimum length/SNP thresholds (IBIS merging).
    let mut k = 0usize;
    while k + 1 < cands.len() {
        let a = cands[k];
        let b = cands[k + 1];
        let gap_start = a.end_idx + 1;
        let gap_end = b.start_idx;
        let gap_snps = gap_end.saturating_sub(gap_start);
        if gap_snps <= 128 {
            let mut gap_called = 0usize;
            let mut gap_err = 0usize;
            if gap_start < gap_end {
                let first_blk = gap_start / 64;
                let last_blk = (gap_end - 1) / 64;
                for blk in first_blk..=last_blk {
                    let lo = if blk == first_blk { gap_start % 64 } else { 0 };
                    let hi = if blk == last_blk {
                        (gap_end - 1) % 64
                    } else {
                        63
                    };
                    let mask = (u64::MAX << lo) & (u64::MAX >> (63 - hi));
                    let [h0i, h1i, h2i] = si[blk];
                    let [h0j, h1j, h2j] = sj[blk];
                    let both = (h0i | h1i | h2i) & (h0j | h1j | h2j) & mask;
                    gap_called += both.count_ones() as usize;
                    let em = if IBD2 {
                        ((h0i ^ h0j) | (h2i ^ h2j)) & both
                    } else {
                        ((h0i & h2j) | (h2i & h0j)) & both
                    };
                    gap_err += em.count_ones() as usize;
                }
            }
            let total_called = a.n_called + gap_called + b.n_called;
            let total_err = a.n_errors + gap_err + b.n_errors;
            if (total_err as f64) <= (total_called as f64) * params.max_error_rate {
                cands[k] = SegCandidate {
                    sample_a: a.sample_a,
                    sample_b: a.sample_b,
                    start_idx: a.start_idx,
                    end_idx: b.end_idx,
                    n_called: total_called,
                    n_errors: total_err,
                };
                cands.remove(k + 1);
                continue;
            }
        }
        k += 1;
    }
}

/// Detect phase-free IBD1 (and optionally IBD2) segments across all sample pairs.
///
/// `dosages` has shape `(n_variants, n_samples)` in row-major order (`0, 1, 2`, negative = missing).
/// `positions` must be sorted ascending.
pub fn find_ibd(
    dosages: &[i8],
    positions: &[u64],
    n_samples: usize,
    options: IbisOptions<'_>,
) -> Result<Vec<IbdSegment>> {
    let n_variants = positions.len();
    if positions.windows(2).any(|w| w[1] < w[0]) {
        return Err("positions must be sorted ascending".into());
    }
    if !options.error_rate_ibd1.is_finite()
        || !options.error_rate_ibd2.is_finite()
        || options.error_rate_ibd1 < 0.0
        || options.error_rate_ibd2 < 0.0
    {
        return Err("IBIS error rates must be finite and non-negative".into());
    }
    if !options.min_cm.is_finite() || options.min_cm < 0.0 {
        return Err("IBIS min_cm must be finite and non-negative".into());
    }
    if let Some(m2) = options.min_cm_ibd2
        && (!m2.is_finite() || m2 < 0.0)
    {
        return Err("IBIS min_cm_ibd2 must be finite and non-negative".into());
    }
    if let Some(m) = options.map_cm
        && (m.len() != n_variants
            || m.iter().any(|x| !x.is_finite())
            || m.windows(2).any(|w| w[1] < w[0]))
    {
        return Err("map_cm must match positions length, be finite, and be non-decreasing".into());
    }
    let cohort = DiploidBitboards::pack(dosages, n_variants, n_samples, "IBIS")?;
    if n_samples < 2 || n_variants == 0 {
        return Ok(Vec::new());
    }

    let p1 = SegParams {
        kind: IbdKind::Ibd1,
        min_len_bp: options.min_len_bp,
        min_cm: options.min_cm,
        min_snps: options.min_snps,
        max_error_rate: options.error_rate_ibd1,
        max_block_errors: options.max_block_errors,
    };
    let p2 = options.call_ibd2.then_some(SegParams {
        kind: IbdKind::Ibd2,
        min_len_bp: options.min_len_bp_ibd2.unwrap_or(options.min_len_bp),
        min_cm: options.min_cm_ibd2.unwrap_or(options.min_cm),
        min_snps: options.min_snps_ibd2.unwrap_or(options.min_snps),
        max_error_rate: options.error_rate_ibd2,
        max_block_errors: options.max_block_errors,
    });

    #[cfg(target_arch = "x86_64")]
    let use_popcnt = is_x86_feature_detected!("popcnt");

    let total_pairs = n_samples.saturating_mul(n_samples.saturating_sub(1)) / 2;
    let pb = crate::progress::Task::bar(total_pairs as u64, "find_ibd", "pairs");

    let scan_i = |i: usize| -> Vec<IbdSegment> {
        let mut local = Vec::new();
        let mut cands: Vec<SegCandidate> = Vec::new();
        let run_mode = |use_pc: bool,
                        j: usize,
                        ibd2: bool,
                        params: SegParams,
                        cands: &mut Vec<SegCandidate>,
                        local: &mut Vec<IbdSegment>| {
            #[cfg(target_arch = "x86_64")]
            if use_pc {
                // SAFETY: guarded by runtime `popcnt` detection above.
                unsafe {
                    if ibd2 {
                        scan_pair_mode_popcnt::<true>(&cohort, i, j, params, cands);
                    } else {
                        scan_pair_mode_popcnt::<false>(&cohort, i, j, params, cands);
                    }
                }
            } else if ibd2 {
                scan_pair_mode::<true>(&cohort, i, j, params, cands);
            } else {
                scan_pair_mode::<false>(&cohort, i, j, params, cands);
            }
            #[cfg(not(target_arch = "x86_64"))]
            {
                let _ = use_pc;
                if ibd2 {
                    scan_pair_mode::<true>(&cohort, i, j, params, cands);
                } else {
                    scan_pair_mode::<false>(&cohort, i, j, params, cands);
                }
            }
            for &cand in cands.iter() {
                emit_if_valid(local, cand, positions, options.map_cm, params);
            }
        };
        #[cfg(target_arch = "x86_64")]
        let pc = use_popcnt;
        #[cfg(not(target_arch = "x86_64"))]
        let pc = false;
        for j in (i + 1)..n_samples {
            run_mode(pc, j, false, p1, &mut cands, &mut local);
            if let Some(params2) = p2 {
                run_mode(pc, j, true, params2, &mut cands, &mut local);
            }
        }
        pb.inc((n_samples - 1 - i) as u64);
        local
    };

    #[cfg(feature = "parallel")]
    if n_samples >= 16 {
        use rayon::prelude::*;
        let chunks: Vec<Vec<IbdSegment>> = (0..n_samples.saturating_sub(1))
            .into_par_iter()
            .map(scan_i)
            .collect();
        return Ok(chunks.into_iter().flatten().collect());
    }

    let mut out = Vec::new();
    for i in 0..n_samples.saturating_sub(1) {
        out.extend(scan_i(i));
    }
    Ok(out)
}
