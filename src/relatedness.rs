//! Relatedness graph pruning: maximal unrelated sample set selection
//! (`unrelated_from_pairs`, `maximal_independent_set`).
use crate::Result;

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
