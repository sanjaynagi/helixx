//! Statistical genetics utilities: unrelated-sample pruning (`--king-cutoff` /
//! `maximal_independent_set`), polygenic risk scoring (`--score`), and greedy
//! LD clumping (`--clump`).
use crate::{
    Result,
    ld::{LdPair, PhasedLdPair},
};

/// A greedy LD clump anchored by an index variant.
#[derive(Debug, Clone, PartialEq)]
pub struct Clump {
    pub index: usize,
    pub p_value: f64,
    /// Indices of variants absorbed into this clump (`r^2 >= r2_thresh`, `p <= p2_thresh`).
    pub members: Vec<usize>,
}

const WORD_BITS: usize = 64;

fn try_zeroed<T: Clone>(len: usize, value: T, error: &'static str) -> Result<Vec<T>> {
    let mut result = Vec::new();
    result.try_reserve_exact(len).map_err(|_| error)?;
    result.resize(len, value);
    Ok(result)
}

fn collect_all_samples(n_samples: usize) -> Result<Vec<usize>> {
    let mut result = Vec::new();
    result
        .try_reserve_exact(n_samples)
        .map_err(|_| "result is too large")?;
    result.extend(0..n_samples);
    Ok(result)
}

fn make_bitset_graph(n_samples: usize) -> Result<(usize, Vec<u64>, Vec<usize>)> {
    let words_per_row = n_samples.div_ceil(WORD_BITS);
    let word_count = n_samples
        .checked_mul(words_per_row)
        .ok_or("graph dimensions are too large")?;
    let graph = try_zeroed(word_count, 0u64, "allocation failed")?;
    let degree = try_zeroed(n_samples, 0usize, "allocation failed")?;
    Ok((words_per_row, graph, degree))
}

#[inline]
fn insert_edge(graph: &mut [u64], degree: &mut [usize], words_per_row: usize, i: usize, j: usize) {
    let i_index = i * words_per_row + j / WORD_BITS;
    let j_index = j * words_per_row + i / WORD_BITS;
    let i_mask = 1u64 << (j % WORD_BITS);
    let j_mask = 1u64 << (i % WORD_BITS);
    if graph[i_index] & i_mask == 0 {
        graph[i_index] |= i_mask;
        graph[j_index] |= j_mask;
        degree[i] += 1;
        degree[j] += 1;
    }
}

fn run_removal_and_restoration(
    n_samples: usize,
    words_per_row: usize,
    graph: &[u64],
    mut degree: Vec<usize>,
) -> Result<Vec<usize>> {
    let mut max_degree = degree.iter().copied().max().unwrap_or(0);
    if max_degree == 0 {
        return collect_all_samples(n_samples);
    }
    let bucket_rows = max_degree
        .checked_add(1)
        .ok_or("degree bucket dimensions are too large")?;
    let bucket_count = bucket_rows
        .checked_mul(words_per_row)
        .ok_or("degree bucket dimensions are too large")?;
    let mut buckets = try_zeroed(bucket_count, 0u64, "allocation failed")?;
    let mut first_nonempty_word = try_zeroed(bucket_rows, words_per_row, "allocation failed")?;
    for (i, &d) in degree.iter().enumerate() {
        let word = i / WORD_BITS;
        buckets[d * words_per_row + word] |= 1u64 << (i % WORD_BITS);
        if word < first_nonempty_word[d] {
            first_nonempty_word[d] = word;
        }
    }
    let mut active = try_zeroed(words_per_row, u64::MAX, "allocation failed")?;
    if !n_samples.is_multiple_of(WORD_BITS) && words_per_row != 0 {
        active[words_per_row - 1] = (1u64 << (n_samples % WORD_BITS)) - 1;
    }
    let mut removal_order = Vec::new();
    removal_order
        .try_reserve_exact(n_samples)
        .map_err(|_| "allocation failed")?;

    while max_degree != 0 {
        let mut word = first_nonempty_word[max_degree];
        while word < words_per_row && buckets[max_degree * words_per_row + word] == 0 {
            word += 1;
        }
        first_nonempty_word[max_degree] = word;
        if word == words_per_row {
            max_degree -= 1;
            continue;
        }
        let bucket_index = max_degree * words_per_row + word;
        let bit = buckets[bucket_index].trailing_zeros() as usize;
        let target = word * WORD_BITS + bit;
        let target_mask = 1u64 << bit;
        buckets[bucket_index] &= !target_mask;
        removal_order.push(target);
        active[word] &= !target_mask;

        let row_start = target * words_per_row;
        for neighbor_word in 0..words_per_row {
            let mut neighbors = graph[row_start + neighbor_word] & active[neighbor_word];
            while neighbors != 0 {
                let neighbor_bit = neighbors.trailing_zeros() as usize;
                let neighbor = neighbor_word * WORD_BITS + neighbor_bit;
                let old_degree = degree[neighbor];
                let neighbor_mask = 1u64 << neighbor_bit;
                buckets[old_degree * words_per_row + neighbor_word] &= !neighbor_mask;
                let new_degree = old_degree - 1;
                degree[neighbor] = new_degree;
                buckets[new_degree * words_per_row + neighbor_word] |= neighbor_mask;
                if neighbor_word < first_nonempty_word[new_degree] {
                    first_nonempty_word[new_degree] = neighbor_word;
                }
                neighbors &= neighbors - 1;
            }
        }
        degree[target] = 0;
    }

    for target in removal_order.into_iter().rev() {
        let row_start = target * words_per_row;
        if !(0..words_per_row).any(|w| graph[row_start + w] & active[w] != 0) {
            active[target / WORD_BITS] |= 1u64 << (target % WORD_BITS);
        }
    }
    let retained_count = active.iter().map(|w| w.count_ones() as usize).sum();
    let mut result = Vec::new();
    result
        .try_reserve_exact(retained_count)
        .map_err(|_| "result is too large")?;
    for i in 0..n_samples {
        if active[i / WORD_BITS] & (1u64 << (i % WORD_BITS)) != 0 {
            result.push(i);
        }
    }
    Ok(result)
}

/// Greedy degree-ordered maximal independent set over an undirected pair graph.
///
/// Mirrors `PLINK2 --king-cutoff` and `sgkit.maximal_independent_set`: removes the
/// active sample with the most remaining related neighbours (tie-breaking by lowest
/// sample index) until no related pairs remain. Returns sorted retained sample indices.
///
/// Optimized from `ideavolve` task `statgen_maximal_independent_set` (3.46× overall, 8.01× dense).
pub fn unrelated_from_pairs(n_samples: usize, pairs: &[(usize, usize)]) -> Result<Vec<usize>> {
    for &(i, j) in pairs {
        if i >= n_samples || j >= n_samples {
            return Err("pair index out of range".into());
        }
    }
    if pairs.iter().all(|&(i, j)| i == j) {
        return collect_all_samples(n_samples);
    }
    let (words_per_row, mut graph, mut degree) = make_bitset_graph(n_samples)?;
    for &(i, j) in pairs {
        if i != j {
            insert_edge(&mut graph, &mut degree, words_per_row, i, j);
        }
    }
    run_removal_and_restoration(n_samples, words_per_row, &graph, degree)
}

/// Return a maximal unrelated sample subset from a condensed upper-triangle kinship/
/// relatedness vector (`i < j`), dropping pairs with `rel >= threshold`.
pub fn maximal_independent_set(
    n_samples: usize,
    condensed_rel: &[f64],
    threshold: f64,
) -> Result<Vec<usize>> {
    if !threshold.is_finite() {
        return Err("relatedness threshold must be finite".into());
    }
    let b = n_samples.saturating_sub(1);
    let expected = if n_samples.is_multiple_of(2) {
        (n_samples / 2).checked_mul(b)
    } else {
        n_samples.checked_mul(b / 2)
    }
    .ok_or("condensed relatedness length does not match n_samples")?;
    if condensed_rel.len() != expected {
        return Err("condensed relatedness length does not match n_samples".into());
    }
    if !condensed_rel
        .iter()
        .any(|v| v.is_finite() && *v >= threshold)
    {
        return collect_all_samples(n_samples);
    }
    let (words_per_row, mut graph, mut degree) = make_bitset_graph(n_samples)?;
    let mut k = 0usize;
    for i in 0..n_samples {
        for j in (i + 1)..n_samples {
            let v = condensed_rel[k];
            k += 1;
            if v.is_finite() && v >= threshold {
                insert_edge(&mut graph, &mut degree, words_per_row, i, j);
            }
        }
    }
    run_removal_and_restoration(n_samples, words_per_row, &graph, degree)
}

/// Streaming-friendly polygenic risk scoring (`PLINK2 --score`): `S_i = sum_j w_j * g_ji`.
///
/// When `impute_mean` is `true`, missing calls (`< 0`) contribute `w_j * mean(g_j)`;
/// otherwise missing calls contribute `0`.
///
/// Optimized from `ideavolve` task `statgen_prs_score` (1.39× overall, 2.14× without mean imputation).
pub fn prs_score(
    dosages: &[i8],
    n_variants: usize,
    n_samples: usize,
    weights: &[f64],
    impute_mean: bool,
) -> Result<Vec<f64>> {
    let expected = n_variants
        .checked_mul(n_samples)
        .ok_or("dosage matrix shape overflow")?;
    if dosages.len() != expected {
        return Err("invalid dosage matrix shape".into());
    }
    if weights.len() != n_variants {
        return Err("weights length must match n_variants".into());
    }
    let mut scores = vec![0.0f64; n_samples];
    const UNROLL: usize = 8;

    for (v, &w) in weights.iter().enumerate() {
        if !w.is_finite() {
            return Err("prs_score weights must be finite".into());
        }
        if w == 0.0 {
            continue;
        }
        let row = &dosages[v * n_samples..(v + 1) * n_samples];
        if impute_mean {
            let mut called = 0usize;
            let mut sum = 0u64;
            for &g in row {
                if g > 2 {
                    return Err("prs_score expects diploid dosages in 0, 1, 2, or <0".into());
                }
                if g >= 0 {
                    called += 1;
                    sum += g as u64;
                }
            }
            let fill = if called == 0 {
                0.0
            } else {
                (sum as f64 / called as f64) * w
            };
            let mut i = 0usize;
            let limit = n_samples / UNROLL * UNROLL;
            while i < limit {
                for off in 0..UNROLL {
                    let g = row[i + off];
                    scores[i + off] += if g < 0 { fill } else { g as f64 * w };
                }
                i += UNROLL;
            }
            while i < n_samples {
                let g = row[i];
                scores[i] += if g < 0 { fill } else { g as f64 * w };
                i += 1;
            }
        } else {
            #[cfg(target_arch = "aarch64")]
            {
                use std::arch::aarch64::{vcgtq_s8, vdupq_n_s8, vld1q_s8, vmaxvq_u8};
                let mut i = 0usize;
                let limit = n_samples / 16 * 16;
                // SAFETY: NEON is mandatory on aarch64. `i + 16 <= limit <= row.len()`.
                unsafe {
                    let two = vdupq_n_s8(2);
                    while i < limit {
                        let invalid = vcgtq_s8(vld1q_s8(row.as_ptr().add(i)), two);
                        if vmaxvq_u8(invalid) != 0 {
                            return Err(
                                "prs_score expects diploid dosages in 0, 1, 2, or <0".into()
                            );
                        }
                        i += 16;
                    }
                }
                for &g in &row[i..] {
                    if g > 2 {
                        return Err("prs_score expects diploid dosages in 0, 1, 2, or <0".into());
                    }
                }
            }
            #[cfg(target_arch = "x86_64")]
            {
                #[target_feature(enable = "avx2")]
                unsafe fn validate_avx2(row: &[i8]) -> bool {
                    use core::arch::x86_64::*;
                    let two = _mm256_set1_epi8(2);
                    let mut i = 0usize;
                    let ptr = row.as_ptr();
                    while row.len() - i >= 32 {
                        // SAFETY: `row.len() - i >= 32` guarantees 32 readable bytes.
                        let invalid = _mm256_cmpgt_epi8(
                            unsafe { _mm256_loadu_si256(ptr.add(i).cast()) },
                            two,
                        );
                        if _mm256_movemask_epi8(invalid) != 0 {
                            return false;
                        }
                        i += 32;
                    }
                    row[i..].iter().all(|&g| g <= 2)
                }
                let ok = if is_x86_feature_detected!("avx2") {
                    // SAFETY: runtime-verified `avx2` support above.
                    unsafe { validate_avx2(row) }
                } else {
                    row.iter().all(|&g| g <= 2)
                };
                if !ok {
                    return Err("prs_score expects diploid dosages in 0, 1, 2, or <0".into());
                }
            }
            #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
            {
                for &g in row {
                    if g > 2 {
                        return Err("prs_score expects diploid dosages in 0, 1, 2, or <0".into());
                    }
                }
            }
            let mut i = 0usize;
            let limit = n_samples / UNROLL * UNROLL;
            while i < limit {
                for off in 0..UNROLL {
                    scores[i + off] += row[i + off].max(0) as f64 * w;
                }
                i += UNROLL;
            }
            while i < n_samples {
                scores[i] += row[i].max(0) as f64 * w;
                i += 1;
            }
        }
    }
    Ok(scores)
}

struct ClumpArc {
    neighbor: usize,
    next: usize,
}

/// Greedy p-value-guided LD clumping (`PLINK2 --clump`) over precomputed `(i, j, r²)` edges.
///
/// Selects index variants with `p <= p1_thresh` in ascending p-value order (tie-breaking by
/// index) and assigns any unclaimed neighbour with `r² >= r2_thresh` and `p <= p2_thresh`.
///
/// Optimized from `ideavolve` task `statgen_ld_clump` (4.82× portable speedup).
pub fn ld_clump(
    p_values: &[f64],
    edges: &[(usize, usize, f64)],
    p1_thresh: f64,
    p2_thresh: f64,
    r2_thresh: f64,
) -> Result<Vec<Clump>> {
    if !p1_thresh.is_finite() || !p2_thresh.is_finite() || !r2_thresh.is_finite() {
        return Err("clumping thresholds must be finite".into());
    }
    if p1_thresh < 0.0 || p2_thresh < 0.0 || p1_thresh > p2_thresh {
        return Err("clumping requires 0 <= p1_thresh <= p2_thresh".into());
    }
    let m = p_values.len();
    for &p in p_values {
        if p.is_finite() && !(0.0..=1.0).contains(&p) {
            return Err("clumping p-values must be in [0, 1]".into());
        }
    }
    for &(i, j, _) in edges {
        if i >= m || j >= m {
            return Err("clump edge index out of range".into());
        }
    }

    let mut candidates: Vec<usize> = p_values
        .iter()
        .enumerate()
        .filter_map(|(i, &p)| (p.is_finite() && p <= p1_thresh).then_some(i))
        .collect();
    candidates
        .sort_unstable_by(|&a, &b| p_values[a].total_cmp(&p_values[b]).then_with(|| a.cmp(&b)));

    let mut is_candidate = vec![false; m];
    for &idx in &candidates {
        is_candidate[idx] = true;
    }

    let mut head = vec![usize::MAX; m];
    let mut arcs = Vec::with_capacity(edges.len());
    for &(i, j, r2) in edges {
        if i == j || !r2.is_finite() || r2 < r2_thresh {
            continue;
        }
        if !(p_values[i].is_finite() && p_values[i] <= p2_thresh)
            || !(p_values[j].is_finite() && p_values[j] <= p2_thresh)
        {
            continue;
        }
        if is_candidate[i] {
            let arc_idx = arcs.len();
            arcs.push(ClumpArc {
                neighbor: j,
                next: head[i],
            });
            head[i] = arc_idx;
        }
        if is_candidate[j] {
            let arc_idx = arcs.len();
            arcs.push(ClumpArc {
                neighbor: i,
                next: head[j],
            });
            head[j] = arc_idx;
        }
    }

    let mut claimed = vec![false; m];
    let mut clumps = Vec::with_capacity(candidates.len());
    for idx in candidates {
        if claimed[idx] {
            continue;
        }
        claimed[idx] = true;
        let mut members = Vec::new();
        let mut arc_idx = head[idx];
        while arc_idx != usize::MAX {
            let neighbor = arcs[arc_idx].neighbor;
            if !claimed[neighbor] {
                claimed[neighbor] = true;
                members.push(neighbor);
            }
            arc_idx = arcs[arc_idx].next;
        }
        members.sort_unstable();
        clumps.push(Clump {
            index: idx,
            p_value: p_values[idx],
            members,
        });
    }
    Ok(clumps)
}

/// Convenience wrapper for clumping directly from [`crate::ld::bounded_ld`] pairs.
pub fn ld_clump_from_dosage_pairs(
    p_values: &[f64],
    pairs: &[LdPair],
    p1_thresh: f64,
    p2_thresh: f64,
    r2_thresh: f64,
) -> Result<Vec<Clump>> {
    let edges: Vec<(usize, usize, f64)> = pairs.iter().map(|p| (p.i, p.j, p.r * p.r)).collect();
    ld_clump(p_values, &edges, p1_thresh, p2_thresh, r2_thresh)
}

/// Convenience wrapper for clumping directly from [`crate::ld::phased_bounded_ld`] pairs.
pub fn ld_clump_from_phased_pairs(
    p_values: &[f64],
    pairs: &[PhasedLdPair],
    p1_thresh: f64,
    p2_thresh: f64,
    r2_thresh: f64,
) -> Result<Vec<Clump>> {
    let edges: Vec<(usize, usize, f64)> = pairs.iter().map(|p| (p.i, p.j, p.stats.r2)).collect();
    ld_clump(p_values, &edges, p1_thresh, p2_thresh, r2_thresh)
}
