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

/// Greedy degree-ordered maximal independent set over an undirected pair graph.
///
/// Mirrors `PLINK2 --king-cutoff` and `sgkit.maximal_independent_set`: removes the
/// active sample with the most remaining related neighbours (tie-breaking by lowest
/// sample index) until no related pairs remain. Returns sorted retained sample indices.
pub fn unrelated_from_pairs(n_samples: usize, pairs: &[(usize, usize)]) -> Result<Vec<usize>> {
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n_samples];
    for &(i, j) in pairs {
        if i >= n_samples || j >= n_samples {
            return Err("pair index out of range".into());
        }
        if i == j {
            continue;
        }
        adj[i].push(j);
        adj[j].push(i);
    }
    for nbrs in &mut adj {
        nbrs.sort_unstable();
        nbrs.dedup();
    }
    let mut degree: Vec<usize> = adj.iter().map(Vec::len).collect();
    let mut removed = vec![false; n_samples];
    let mut removal_order = Vec::new();
    // O((N + E) log N) max-degree removal with deterministic lowest-index tie-breaking.
    let mut heap = std::collections::BinaryHeap::with_capacity(n_samples);
    for (i, &d) in degree.iter().enumerate() {
        if d > 0 {
            heap.push((d, std::cmp::Reverse(i)));
        }
    }
    while let Some((d, std::cmp::Reverse(target))) = heap.pop() {
        if removed[target] || d == 0 || degree[target] != d {
            continue;
        }
        removed[target] = true;
        degree[target] = 0;
        removal_order.push(target);
        for &nbr in &adj[target] {
            if !removed[nbr] && degree[nbr] > 0 {
                degree[nbr] -= 1;
                if degree[nbr] > 0 {
                    heap.push((degree[nbr], std::cmp::Reverse(nbr)));
                }
            }
        }
    }
    // Restoration pass guarantees true maximality (no removed node has zero retained neighbors).
    for target in removal_order.into_iter().rev() {
        if adj[target].iter().all(|&nbr| removed[nbr]) {
            removed[target] = false;
        }
    }
    Ok((0..n_samples).filter(|&i| !removed[i]).collect())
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
    let expected = n_samples.saturating_mul(n_samples.saturating_sub(1)) / 2;
    if condensed_rel.len() != expected {
        return Err("condensed relatedness length does not match n_samples".into());
    }
    let mut pairs = Vec::new();
    let mut k = 0usize;
    for i in 0..n_samples {
        for j in (i + 1)..n_samples {
            let v = condensed_rel[k];
            k += 1;
            if v.is_finite() && v >= threshold {
                pairs.push((i, j));
            }
        }
    }
    unrelated_from_pairs(n_samples, &pairs)
}

/// Streaming-friendly polygenic risk scoring (`PLINK2 --score`): `S_i = sum_j w_j * g_ji`.
///
/// When `impute_mean` is `true`, missing calls (`< 0`) contribute `w_j * mean(g_j)`;
/// otherwise missing calls contribute `0`.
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
    for (v, &w) in weights.iter().enumerate() {
        if !w.is_finite() {
            return Err("prs_score weights must be finite".into());
        }
        if w == 0.0 {
            continue;
        }
        let row = &dosages[v * n_samples..(v + 1) * n_samples];
        let mut fill = 0.0f64;
        if impute_mean {
            let mut called = 0u64;
            let mut sum = 0i64;
            for &g in row {
                if g > 2 {
                    return Err("prs_score expects diploid dosages in 0, 1, 2, or <0".into());
                }
                if g >= 0 {
                    called += 1;
                    sum += i64::from(g);
                }
            }
            if called > 0 {
                fill = (sum as f64 / called as f64) * w;
            }
        }
        for (score, &g) in scores.iter_mut().zip(row) {
            if g > 2 {
                return Err("prs_score expects diploid dosages in 0, 1, 2, or <0".into());
            }
            if g >= 0 {
                *score += (g as f64) * w;
            } else if impute_mean {
                *score += fill;
            }
        }
    }
    Ok(scores)
}

/// Greedy p-value-guided LD clumping (`PLINK2 --clump`) over precomputed `(i, j, r²)` edges.
///
/// Selects index variants with `p <= p1_thresh` in ascending p-value order (tie-breaking by
/// index) and assigns any unclaimed neighbour with `r² >= r2_thresh` and `p <= p2_thresh`.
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
    if p_values
        .iter()
        .any(|&p| p.is_finite() && !(0.0..=1.0).contains(&p))
    {
        return Err("clumping p-values must be in [0, 1]".into());
    }
    let m = p_values.len();
    let mut adj: Vec<Vec<(usize, f64)>> = vec![Vec::new(); m];
    for &(i, j, r2) in edges {
        if i >= m || j >= m {
            return Err("clump edge index out of range".into());
        }
        if i == j || !r2.is_finite() || r2 < r2_thresh {
            continue;
        }
        adj[i].push((j, r2));
        adj[j].push((i, r2));
    }
    let mut candidates: Vec<usize> = p_values
        .iter()
        .enumerate()
        .filter_map(|(i, &p)| (p.is_finite() && p <= p1_thresh).then_some(i))
        .collect();
    candidates.sort_by(|&a, &b| p_values[a].total_cmp(&p_values[b]).then_with(|| a.cmp(&b)));

    let mut claimed = vec![false; m];
    let mut clumps = Vec::new();
    for idx in candidates {
        if claimed[idx] {
            continue;
        }
        claimed[idx] = true;
        let mut members = Vec::new();
        for &(nbr, _) in &adj[idx] {
            if !claimed[nbr] && p_values[nbr].is_finite() && p_values[nbr] <= p2_thresh {
                claimed[nbr] = true;
                members.push(nbr);
            }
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
