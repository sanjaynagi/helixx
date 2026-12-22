//! Pure-Rust `tskit` `.trees` (kastore v1.0) loader and direct $O(N + E + M)$
//! tree-sequence branch/site statistics engine.
//!
//! Zero external dependencies (works with `--no-default-features`).
//! Algorithms follow Ralph, Thornton, and Kelleher (2020, *Genetics*) with
//! incremental ancestor-chain weight updates across the edge insertion/removal
//! sweep.
use crate::{Counts, Result, io::DosageBlock, sfs::harmonic_ab};
use std::{fs, path::Path};

const KASTORE_MAGIC: &[u8; 8] = b"\x89KAS\r\n\x1a\n";
const KASTORE_HEADER_SIZE: usize = 64;
const KASTORE_ITEM_SIZE: usize = 64;

const DTYPE_INT8: u8 = 0;
const DTYPE_UINT8: u8 = 1;
const DTYPE_INT32: u8 = 4;
const DTYPE_UINT32: u8 = 5;
const DTYPE_FLOAT64: u8 = 9;

/// Evaluation mode for tree-sequence statistics.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StatMode {
    /// Integrate over branch lengths directly (exact expected value under infinite sites).
    Branch,
    /// Evaluate on observed site mutations (handles recurrent & multiallelic mutations).
    Site,
}

#[derive(Debug, Clone, Copy)]
struct ItemDescriptor<'a> {
    key: &'a str,
    dtype: u8,
    array_start: usize,
    array_len: usize,
}

/// Read-only zero-copy parser for the `kastore` v1.0 binary container used by `tskit`.
struct Kastore<'a> {
    bytes: &'a [u8],
    items: Vec<ItemDescriptor<'a>>,
}

impl<'a> Kastore<'a> {
    fn parse(bytes: &'a [u8]) -> Result<Self> {
        if bytes.len() < KASTORE_HEADER_SIZE {
            return Err("kastore file truncated before header".into());
        }
        if &bytes[..8] != KASTORE_MAGIC {
            return Err("invalid kastore magic bytes".into());
        }
        let major = u16::from_le_bytes([bytes[8], bytes[9]]);
        let minor = u16::from_le_bytes([bytes[10], bytes[11]]);
        if major != 1 {
            return Err(format!("unsupported kastore major version {major}.{minor}").into());
        }
        let n_items = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
        let file_size = u64::from_le_bytes(bytes[16..24].try_into().unwrap()) as usize;
        if file_size > bytes.len() {
            return Err(format!(
                "kastore file_size ({file_size}) exceeds buffer ({})",
                bytes.len()
            )
            .into());
        }
        let table_end = KASTORE_HEADER_SIZE
            .checked_add(
                n_items
                    .checked_mul(KASTORE_ITEM_SIZE)
                    .ok_or("kastore item table overflow")?,
            )
            .ok_or("kastore header overflow")?;
        if table_end > file_size {
            return Err("kastore item table exceeds file_size".into());
        }

        let mut items = Vec::with_capacity(n_items);
        for i in 0..n_items {
            let off = KASTORE_HEADER_SIZE + i * KASTORE_ITEM_SIZE;
            let dtype = bytes[off];
            let key_start =
                u64::from_le_bytes(bytes[off + 8..off + 16].try_into().unwrap()) as usize;
            let key_len =
                u64::from_le_bytes(bytes[off + 16..off + 24].try_into().unwrap()) as usize;
            let array_start =
                u64::from_le_bytes(bytes[off + 24..off + 32].try_into().unwrap()) as usize;
            let array_len =
                u64::from_le_bytes(bytes[off + 32..off + 40].try_into().unwrap()) as usize;
            let key_end = key_start
                .checked_add(key_len)
                .ok_or("kastore key overflow")?;
            if key_end > file_size {
                return Err("kastore key out of bounds".into());
            }
            let elem_size = match dtype {
                0 | 1 => 1usize,
                2 | 3 => 2,
                4 | 5 | 8 => 4,
                6 | 7 | 9 => 8,
                other => return Err(format!("unknown kastore dtype {other}").into()),
            };
            let byte_len = array_len
                .checked_mul(elem_size)
                .ok_or("kastore array byte length overflow")?;
            let array_end = array_start
                .checked_add(byte_len)
                .ok_or("kastore array overflow")?;
            if array_end > file_size {
                return Err("kastore array out of bounds".into());
            }
            let key = std::str::from_utf8(&bytes[key_start..key_end])
                .map_err(|_| "non-UTF8 kastore key")?;
            items.push(ItemDescriptor {
                key,
                dtype,
                array_start,
                array_len,
            });
        }
        Ok(Self { bytes, items })
    }

    fn find(&self, key: &str) -> Option<ItemDescriptor<'a>> {
        self.items
            .binary_search_by(|d| d.key.cmp(key))
            .ok()
            .map(|i| self.items[i])
            .or_else(|| self.items.iter().copied().find(|d| d.key == key))
    }

    fn req(&self, key: &str) -> Result<ItemDescriptor<'a>> {
        self.find(key)
            .ok_or_else(|| format!("missing required tskit key '{key}'").into())
    }

    fn get_string(&self, key: &str) -> Result<String> {
        let Some(d) = self.find(key) else {
            return Ok(String::new());
        };
        if d.dtype != DTYPE_INT8 && d.dtype != DTYPE_UINT8 {
            return Err(format!("key '{key}' has unexpected string dtype {}", d.dtype).into());
        }
        let s = &self.bytes[d.array_start..d.array_start + d.array_len];
        Ok(String::from_utf8_lossy(s).into_owned())
    }

    fn get_u8(&self, key: &str) -> Result<Vec<u8>> {
        let d = self.req(key)?;
        if d.dtype != DTYPE_UINT8 && d.dtype != DTYPE_INT8 {
            return Err(format!("key '{key}' expected uint8/int8, got {}", d.dtype).into());
        }
        Ok(self.bytes[d.array_start..d.array_start + d.array_len].to_vec())
    }

    fn get_i32(&self, key: &str) -> Result<Vec<i32>> {
        let d = self.req(key)?;
        if d.dtype != DTYPE_INT32 {
            return Err(format!("key '{key}' expected int32, got {}", d.dtype).into());
        }
        let raw = &self.bytes[d.array_start..d.array_start + d.array_len * 4];
        Ok(raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&b| i32::from_le_bytes(b))
            .collect())
    }

    fn get_i32_opt(&self, key: &str) -> Result<Option<Vec<i32>>> {
        let Some(d) = self.find(key) else {
            return Ok(None);
        };
        if d.dtype != DTYPE_INT32 {
            return Err(format!("key '{key}' expected int32, got {}", d.dtype).into());
        }
        let raw = &self.bytes[d.array_start..d.array_start + d.array_len * 4];
        Ok(Some(
            raw.as_chunks::<4>()
                .0
                .iter()
                .map(|&b| i32::from_le_bytes(b))
                .collect(),
        ))
    }

    fn get_u32(&self, key: &str) -> Result<Vec<u32>> {
        let d = self.req(key)?;
        if d.dtype != DTYPE_UINT32 {
            return Err(format!("key '{key}' expected uint32, got {}", d.dtype).into());
        }
        let raw = &self.bytes[d.array_start..d.array_start + d.array_len * 4];
        Ok(raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&b| u32::from_le_bytes(b))
            .collect())
    }

    fn get_f64(&self, key: &str) -> Result<Vec<f64>> {
        let d = self.req(key)?;
        if d.dtype != DTYPE_FLOAT64 {
            return Err(format!("key '{key}' expected float64, got {}", d.dtype).into());
        }
        let raw = &self.bytes[d.array_start..d.array_start + d.array_len * 8];
        Ok(raw
            .as_chunks::<8>()
            .0
            .iter()
            .map(|&b| f64::from_le_bytes(b))
            .collect())
    }
}

/// In-memory succinct tree sequence loaded from a `tskit` `.trees` file.
#[derive(Debug, Clone)]
pub struct TreeSequence {
    pub sequence_length: f64,
    pub time_units: String,
    pub uuid: String,
    // Nodes table
    pub node_flags: Vec<u32>,
    pub node_time: Vec<f64>,
    pub node_population: Vec<i32>,
    pub node_individual: Vec<i32>,
    // Edges table
    pub edge_left: Vec<f64>,
    pub edge_right: Vec<f64>,
    pub edge_parent: Vec<i32>,
    pub edge_child: Vec<i32>,
    pub edge_insertion_order: Vec<u32>,
    pub edge_removal_order: Vec<u32>,
    // Sites table
    pub site_position: Vec<f64>,
    pub site_ancestral_state: Vec<u8>,
    pub site_ancestral_state_offset: Vec<u32>,
    // Mutations table
    pub mutation_site: Vec<i32>,
    pub mutation_node: Vec<i32>,
    pub mutation_parent: Vec<i32>,
    pub mutation_time: Vec<f64>,
    pub mutation_derived_state: Vec<u8>,
    pub mutation_derived_state_offset: Vec<u32>,
    // Counts / metadata summaries
    pub num_individuals: usize,
    pub num_populations: usize,
    pub num_migrations: usize,
    pub samples: Vec<usize>,
    /// CSR offsets into mutation table per site: mutations for site `s` are `site_mut_offset[s]..site_mut_offset[s+1]`.
    site_mut_offset: Vec<usize>,
}

const NODE_IS_SAMPLE: u32 = 1;

impl TreeSequence {
    /// Load a `tskit` `.trees` (kastore v1.0) file from disk.
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self> {
        let bytes = fs::read(path)?;
        Self::from_bytes(&bytes)
    }

    /// Parse a `tskit` `.trees` (kastore v1.0) file from an in-memory byte slice.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        let ks = Kastore::parse(bytes)?;
        let fmt = ks.get_string("format/name")?;
        if fmt != "tskit.trees" {
            return Err(
                format!("unsupported kastore format '{fmt}', expected 'tskit.trees'").into(),
            );
        }
        let seq_lens = ks.get_f64("sequence_length")?;
        if seq_lens.len() != 1 || !(seq_lens[0] > 0.0 && seq_lens[0].is_finite()) {
            return Err("invalid sequence_length in tskit file".into());
        }
        let sequence_length = seq_lens[0];
        let time_units = ks.get_string("time_units")?;
        let uuid = ks.get_string("uuid")?;

        let node_flags = ks.get_u32("nodes/flags")?;
        let node_time = ks.get_f64("nodes/time")?;
        let node_population = ks.get_i32("nodes/population")?;
        let node_individual = ks.get_i32("nodes/individual")?;
        let n_nodes = node_time.len();
        if node_flags.len() != n_nodes
            || node_population.len() != n_nodes
            || node_individual.len() != n_nodes
        {
            return Err("mismatched node table column lengths".into());
        }

        let edge_left = ks.get_f64("edges/left")?;
        let edge_right = ks.get_f64("edges/right")?;
        let edge_parent = ks.get_i32("edges/parent")?;
        let edge_child = ks.get_i32("edges/child")?;
        let n_edges = edge_left.len();
        if edge_right.len() != n_edges
            || edge_parent.len() != n_edges
            || edge_child.len() != n_edges
        {
            return Err("mismatched edge table column lengths".into());
        }
        for e in 0..n_edges {
            let p = edge_parent[e];
            let c = edge_child[e];
            if p < 0 || (p as usize) >= n_nodes || c < 0 || (c as usize) >= n_nodes {
                return Err("edge node index out of bounds".into());
            }
            if !matches!(
                edge_left[e].partial_cmp(&edge_right[e]),
                Some(std::cmp::Ordering::Less)
            ) {
                return Err("edge left must be < right".into());
            }
        }

        let edge_insertion_order: Vec<u32> = match ks.get_i32_opt("indexes/edge_insertion_order")? {
            Some(v) if v.len() == n_edges => v.into_iter().map(|x| x as u32).collect(),
            _ => {
                let mut ord: Vec<u32> = (0..n_edges as u32).collect();
                ord.sort_by(|&a, &b| {
                    let (a, b) = (a as usize, b as usize);
                    edge_left[a]
                        .total_cmp(&edge_left[b])
                        .then_with(|| {
                            node_time[edge_parent[a] as usize]
                                .total_cmp(&node_time[edge_parent[b] as usize])
                        })
                        .then_with(|| edge_parent[a].cmp(&edge_parent[b]))
                        .then_with(|| edge_child[a].cmp(&edge_child[b]))
                });
                ord
            }
        };
        let edge_removal_order: Vec<u32> = match ks.get_i32_opt("indexes/edge_removal_order")? {
            Some(v) if v.len() == n_edges => v.into_iter().map(|x| x as u32).collect(),
            _ => {
                let mut ord: Vec<u32> = (0..n_edges as u32).collect();
                ord.sort_by(|&a, &b| {
                    let (a, b) = (a as usize, b as usize);
                    edge_right[a]
                        .total_cmp(&edge_right[b])
                        .then_with(|| {
                            node_time[edge_parent[b] as usize]
                                .total_cmp(&node_time[edge_parent[a] as usize])
                        })
                        .then_with(|| edge_parent[b].cmp(&edge_parent[a]))
                        .then_with(|| edge_child[b].cmp(&edge_child[a]))
                });
                ord
            }
        };

        let site_position = ks.get_f64("sites/position")?;
        let site_ancestral_state = ks.get_u8("sites/ancestral_state")?;
        let site_ancestral_state_offset = ks.get_u32("sites/ancestral_state_offset")?;
        let n_sites = site_position.len();
        if site_ancestral_state_offset.len() != n_sites + 1 {
            return Err("mismatched site ancestral_state_offset length".into());
        }

        let mutation_site = ks.get_i32("mutations/site")?;
        let mutation_node = ks.get_i32("mutations/node")?;
        let mutation_parent = ks.get_i32("mutations/parent")?;
        let mutation_time = ks.get_f64("mutations/time")?;
        let mutation_derived_state = ks.get_u8("mutations/derived_state")?;
        let mutation_derived_state_offset = ks.get_u32("mutations/derived_state_offset")?;
        let n_muts = mutation_site.len();
        if mutation_node.len() != n_muts
            || mutation_parent.len() != n_muts
            || mutation_time.len() != n_muts
            || mutation_derived_state_offset.len() != n_muts + 1
        {
            return Err("mismatched mutation table column lengths".into());
        }

        // Build per-site mutation range (mutations are guaranteed sorted by site in tskit).
        let mut site_mut_offset = vec![0usize; n_sites + 1];
        let mut last_site = 0usize;
        for m in 0..n_muts {
            let s = mutation_site[m];
            if s < 0 || (s as usize) >= n_sites {
                return Err("mutation site index out of bounds".into());
            }
            let s = s as usize;
            if s < last_site {
                return Err("mutations must be sorted by site".into());
            }
            last_site = s;
            let mn = mutation_node[m];
            if mn < 0 || (mn as usize) >= n_nodes {
                return Err("mutation node index out of bounds".into());
            }
            let mp = mutation_parent[m];
            if mp >= m as i32 || mp < -1 {
                return Err(
                    "mutation parent index invalid (must be -1 or < mutation index)".into(),
                );
            }
            site_mut_offset[s + 1] += 1;
        }
        for s in 0..n_sites {
            site_mut_offset[s + 1] += site_mut_offset[s];
        }

        let num_individuals = ks
            .find("individuals/flags")
            .map(|d| d.array_len)
            .unwrap_or(0);
        let num_populations = ks
            .find("populations/metadata_offset")
            .map(|d| d.array_len.saturating_sub(1))
            .unwrap_or(0);
        let num_migrations = ks.find("migrations/left").map(|d| d.array_len).unwrap_or(0);
        let samples: Vec<usize> = node_flags
            .iter()
            .enumerate()
            .filter_map(|(i, &f)| (f & NODE_IS_SAMPLE != 0).then_some(i))
            .collect();

        Ok(Self {
            sequence_length,
            time_units,
            uuid,
            node_flags,
            node_time,
            node_population,
            node_individual,
            edge_left,
            edge_right,
            edge_parent,
            edge_child,
            edge_insertion_order,
            edge_removal_order,
            site_position,
            site_ancestral_state,
            site_ancestral_state_offset,
            mutation_site,
            mutation_node,
            mutation_parent,
            mutation_time,
            mutation_derived_state,
            mutation_derived_state_offset,
            num_individuals,
            num_populations,
            num_migrations,
            samples,
            site_mut_offset,
        })
    }

    pub fn num_nodes(&self) -> usize {
        self.node_time.len()
    }
    pub fn num_edges(&self) -> usize {
        self.edge_left.len()
    }
    pub fn num_sites(&self) -> usize {
        self.site_position.len()
    }
    pub fn num_mutations(&self) -> usize {
        self.mutation_site.len()
    }
    pub fn num_samples(&self) -> usize {
        self.samples.len()
    }

    #[inline]
    pub fn site_ancestral_bytes(&self, site: usize) -> &[u8] {
        let a = self.site_ancestral_state_offset[site] as usize;
        let b = self.site_ancestral_state_offset[site + 1] as usize;
        &self.site_ancestral_state[a..b]
    }

    #[inline]
    pub fn mutation_derived_bytes(&self, mut_id: usize) -> &[u8] {
        let a = self.mutation_derived_state_offset[mut_id] as usize;
        let b = self.mutation_derived_state_offset[mut_id + 1] as usize;
        &self.mutation_derived_state[a..b]
    }

    /// Normalize optional window breakpoints. Returns strictly increasing breakpoints starting at `0.0`
    /// and ending at `sequence_length`.
    fn normalize_windows(&self, windows: Option<&[f64]>) -> Result<Vec<f64>> {
        match windows {
            None => Ok(vec![0.0, self.sequence_length]),
            Some(w) => {
                if w.len() < 2 {
                    return Err("windows must have at least 2 breakpoints".into());
                }
                if (w[0] - 0.0).abs() > 1e-12
                    || (w[w.len() - 1] - self.sequence_length).abs() > 1e-9
                {
                    return Err("windows must start at 0.0 and end at sequence_length".into());
                }
                for pair in w.windows(2) {
                    if !matches!(
                        pair[0].partial_cmp(&pair[1]),
                        Some(std::cmp::Ordering::Less)
                    ) {
                        return Err("windows breakpoints must be strictly increasing".into());
                    }
                }
                Ok(w.to_vec())
            }
        }
    }

    /// Build initial sample weight table (`n_nodes * n_sets`) for the requested sample sets.
    fn build_weights(&self, sample_sets: &[&[usize]]) -> Result<(Vec<u64>, Vec<u64>)> {
        let n_nodes = self.num_nodes();
        let k = sample_sets.len();
        if k == 0 {
            return Err("sample_sets must not be empty".into());
        }
        let mut weights = vec![0u64; n_nodes * k];
        let mut totals = vec![0u64; k];
        for (j, set) in sample_sets.iter().enumerate() {
            for &u in *set {
                if u >= n_nodes {
                    return Err(format!("sample node {u} out of bounds").into());
                }
                weights[u * k + j] += 1;
                totals[j] += 1;
            }
        }
        Ok((weights, totals))
    }

    /// Core Ralph-Thornton-Kelleher (2020) `general_stat` sweep across all trees in $O(N + E + M)$.
    ///
    /// Computes `res_dim` summary values for every genomic window in `windows`.
    /// - `f_eval(state_counts, total_counts, out)` writes the `res_dim` summary contribution of
    ///   one allele/branch with sample-set count vector `state_counts` (length `k`).
    /// - `span_normalise`: if `true`, divide each window result by `window_right - window_left`.
    pub fn general_stat<F>(
        &self,
        sample_sets: &[&[usize]],
        res_dim: usize,
        mode: StatMode,
        windows: Option<&[f64]>,
        span_normalise: bool,
        f_eval: F,
    ) -> Result<Vec<f64>>
    where
        F: Fn(&[u64], &[u64], &mut [f64]),
    {
        let wins = self.normalize_windows(windows)?;
        let n_win = wins.len() - 1;
        let k = sample_sets.len();
        let (mut weights, totals) = self.build_weights(sample_sets)?;
        let n_nodes = self.num_nodes();
        let n_edges = self.num_edges();
        let n_sites = self.num_sites();

        let mut parent = vec![-1i32; n_nodes];
        let mut branch_len = if mode == StatMode::Branch {
            vec![0.0f64; n_nodes]
        } else {
            Vec::new()
        };
        let is_branch = mode == StatMode::Branch;
        let mut out = vec![0.0f64; n_win * res_dim];
        // Branch mode tracks running sum `state_sum` incrementally on each edge change!
        let mut state_sum = vec![0.0f64; res_dim];
        let mut node_contrib = if mode == StatMode::Branch {
            vec![0.0f64; n_nodes * res_dim]
        } else {
            Vec::new()
        };
        let mut scratch = vec![0.0f64; res_dim];
        let mut tmp_counts = vec![0u64; k];
        let mut w_mut: Vec<u64> = Vec::new();
        let mut allele_idx: Vec<usize> = Vec::new();
        let mut allele_counts: Vec<u64> = Vec::new();
        let mut allele_bytes: Vec<&[u8]> = Vec::new();

        let mut j_in = 0usize;
        let mut j_out = 0usize;
        let mut site_idx = 0usize;
        let mut win_idx = 0usize;
        let mut t_left = 0.0f64;

        let apply_branch_node = |u: usize,
                                 weights: &[u64],
                                 branch_len: &[f64],
                                 node_contrib: &mut [f64],
                                 state_sum: &mut [f64],
                                 scratch: &mut [f64]| {
            let bl = branch_len[u];
            let nc = &mut node_contrib[u * res_dim..(u + 1) * res_dim];
            if bl == 0.0 {
                for r in 0..res_dim {
                    state_sum[r] -= nc[r];
                    nc[r] = 0.0;
                }
                return;
            }
            f_eval(&weights[u * k..(u + 1) * k], &totals, scratch);
            for r in 0..res_dim {
                let new_c = bl * scratch[r];
                state_sum[r] += new_c - nc[r];
                nc[r] = new_c;
            }
        };

        while j_in < n_edges || j_out < n_edges || t_left < self.sequence_length {
            // Next edge boundary
            let next_out = if j_out < n_edges {
                self.edge_right[self.edge_removal_order[j_out] as usize]
            } else {
                self.sequence_length
            };
            let next_in = if j_in < n_edges {
                self.edge_left[self.edge_insertion_order[j_in] as usize]
            } else {
                self.sequence_length
            };
            let next_edge = next_out.min(next_in).min(self.sequence_length);

            // Process removals at `t_left`
            while j_out < n_edges
                && self.edge_right[self.edge_removal_order[j_out] as usize] == t_left
            {
                let e = self.edge_removal_order[j_out] as usize;
                j_out += 1;
                let p = self.edge_parent[e] as usize;
                let c = self.edge_child[e] as usize;
                let c_nz = weights[c * k..(c + 1) * k].iter().any(|&w| w != 0);
                if c_nz {
                    let mut cur = p as i32;
                    while cur != -1 {
                        let u = cur as usize;
                        for s in 0..k {
                            weights[u * k + s] -= weights[c * k + s];
                        }
                        if mode == StatMode::Branch {
                            apply_branch_node(
                                u,
                                &weights,
                                &branch_len,
                                &mut node_contrib,
                                &mut state_sum,
                                &mut scratch,
                            );
                        }
                        cur = parent[u];
                    }
                }
                parent[c] = -1;
                if is_branch {
                    branch_len[c] = 0.0;
                    if c_nz {
                        apply_branch_node(
                            c,
                            &weights,
                            &branch_len,
                            &mut node_contrib,
                            &mut state_sum,
                            &mut scratch,
                        );
                    }
                }
            }

            // Process insertions at `t_left`
            while j_in < n_edges
                && self.edge_left[self.edge_insertion_order[j_in] as usize] == t_left
            {
                let e = self.edge_insertion_order[j_in] as usize;
                j_in += 1;
                let p = self.edge_parent[e] as usize;
                let c = self.edge_child[e] as usize;
                parent[c] = p as i32;
                if is_branch {
                    branch_len[c] = self.node_time[p] - self.node_time[c];
                }
                let c_nz = weights[c * k..(c + 1) * k].iter().any(|&w| w != 0);
                if c_nz {
                    if is_branch {
                        apply_branch_node(
                            c,
                            &weights,
                            &branch_len,
                            &mut node_contrib,
                            &mut state_sum,
                            &mut scratch,
                        );
                    }
                    let mut cur = p as i32;
                    while cur != -1 {
                        let u = cur as usize;
                        for s in 0..k {
                            weights[u * k + s] += weights[c * k + s];
                        }
                        if is_branch {
                            apply_branch_node(
                                u,
                                &weights,
                                &branch_len,
                                &mut node_contrib,
                                &mut state_sum,
                                &mut scratch,
                            );
                        }
                        cur = parent[u];
                    }
                }
            }

            // Recompute next boundary after advancing j_in / j_out
            let next_out2 = if j_out < n_edges {
                self.edge_right[self.edge_removal_order[j_out] as usize]
            } else {
                self.sequence_length
            };
            let next_in2 = if j_in < n_edges {
                self.edge_left[self.edge_insertion_order[j_in] as usize]
            } else {
                self.sequence_length
            };
            let t_right = next_out2
                .min(next_in2)
                .min(self.sequence_length)
                .max(next_edge);
            if t_right <= t_left {
                if t_left >= self.sequence_length {
                    break;
                }
                continue;
            }

            match mode {
                StatMode::Branch => {
                    // Integrate `state_sum` across every window overlapping `[t_left, t_right)`.
                    let mut seg_l = t_left;
                    while win_idx < n_win && wins[win_idx + 1] <= seg_l {
                        win_idx += 1;
                    }
                    let mut w_i = win_idx;
                    while w_i < n_win && wins[w_i] < t_right {
                        let seg_r = t_right.min(wins[w_i + 1]);
                        let span = seg_r - seg_l;
                        if span > 0.0 {
                            let row = &mut out[w_i * res_dim..(w_i + 1) * res_dim];
                            for r in 0..res_dim {
                                row[r] += span * state_sum[r];
                            }
                        }
                        seg_l = seg_r;
                        if seg_l >= wins[w_i + 1] {
                            w_i += 1;
                            win_idx = w_i;
                        } else {
                            break;
                        }
                    }
                }
                StatMode::Site => {
                    while site_idx < n_sites && self.site_position[site_idx] < t_right {
                        let pos = self.site_position[site_idx];
                        while win_idx < n_win && wins[win_idx + 1] <= pos {
                            win_idx += 1;
                        }
                        let m_start = self.site_mut_offset[site_idx];
                        let m_end = self.site_mut_offset[site_idx + 1];
                        let m_count = m_end - m_start;
                        if m_count > 0 && win_idx < n_win {
                            let row = &mut out[win_idx * res_dim..(win_idx + 1) * res_dim];
                            if m_count == 1 {
                                // Fast path: single mutation on site (vast majority of SNPs!)
                                let u = self.mutation_node[m_start] as usize;
                                let anc = self.site_ancestral_bytes(site_idx);
                                let der = self.mutation_derived_bytes(m_start);
                                if anc != der {
                                    let wu = &weights[u * k..(u + 1) * k];
                                    f_eval(wu, &totals, &mut scratch);
                                    for r in 0..res_dim {
                                        row[r] += scratch[r];
                                    }
                                    for s in 0..k {
                                        tmp_counts[s] = totals[s] - wu[s];
                                    }
                                    f_eval(&tmp_counts, &totals, &mut scratch);
                                    for r in 0..res_dim {
                                        row[r] += scratch[r];
                                    }
                                }
                            } else {
                                // General path: recurrent, back, and multiallelic mutations.
                                // Fast inline byte cache handles <= 8 single-byte alleles with zero memset!
                                allele_bytes.clear();
                                allele_counts.clear();
                                allele_idx.clear();
                                let anc0 = self.site_ancestral_bytes(site_idx);
                                allele_bytes.push(anc0);
                                allele_counts.extend_from_slice(&totals);

                                let mut b_cache = [0u8; 8];
                                let mut n_bcache = 0usize;
                                let mut all_single_byte = anc0.len() == 1;
                                if all_single_byte {
                                    b_cache[0] = anc0[0];
                                    n_bcache = 1;
                                }
                                let _ = &mut w_mut;

                                for lm in 0..m_count {
                                    let mid = m_start + lm;
                                    let u = self.mutation_node[mid] as usize;
                                    let der = self.mutation_derived_bytes(mid);
                                    let aid = if all_single_byte && der.len() == 1 {
                                        let db = der[0];
                                        let mut found = usize::MAX;
                                        for (idx, &cb) in b_cache[..n_bcache].iter().enumerate() {
                                            if cb == db {
                                                found = idx;
                                                break;
                                            }
                                        }
                                        if found != usize::MAX {
                                            found
                                        } else {
                                            let i = allele_bytes.len();
                                            if n_bcache < 8 {
                                                b_cache[n_bcache] = db;
                                                n_bcache += 1;
                                            } else {
                                                all_single_byte = false;
                                            }
                                            allele_bytes.push(der);
                                            allele_counts.resize(allele_counts.len() + k, 0);
                                            i
                                        }
                                    } else {
                                        all_single_byte = false;
                                        match allele_bytes.iter().position(|&b| b == der) {
                                            Some(i) => i,
                                            None => {
                                                let i = allele_bytes.len();
                                                allele_bytes.push(der);
                                                allele_counts.resize(allele_counts.len() + k, 0);
                                                i
                                            }
                                        }
                                    };
                                    allele_idx.push(aid);
                                    let mp = self.mutation_parent[mid];
                                    let paid = if mp == -1 {
                                        0
                                    } else {
                                        allele_idx[(mp as usize) - m_start]
                                    };
                                    if aid != paid {
                                        let wu = &weights[u * k..(u + 1) * k];
                                        for s in 0..k {
                                            let w = wu[s];
                                            allele_counts[aid * k + s] += w;
                                            allele_counts[paid * k + s] -= w;
                                        }
                                    }
                                }
                                let n_alleles = allele_bytes.len();
                                for a in 0..n_alleles {
                                    let ac = &allele_counts[a * k..(a + 1) * k];
                                    if ac.iter().any(|&c| c > 0) {
                                        f_eval(ac, &totals, &mut scratch);
                                        for r in 0..res_dim {
                                            row[r] += scratch[r];
                                        }
                                    }
                                }
                            }
                        }
                        site_idx += 1;
                    }
                }
            }
            t_left = t_right;
        }

        if span_normalise {
            for w_i in 0..n_win {
                let inv = 1.0 / (wins[w_i + 1] - wins[w_i]);
                let row = &mut out[w_i * res_dim..(w_i + 1) * res_dim];
                for v in row.iter_mut() {
                    *v *= inv;
                }
            }
        }
        Ok(out)
    }

    /// Ultra-fast zero-`node_contrib` single-population branch diversity using `u32` weights
    /// (`4 B/node` — fits in L2 cache!) and early zero-weight subtree skipping.
    fn diversity_branch_one(
        &self,
        sample_set: &[usize],
        wins: &[f64],
        span_normalise: bool,
    ) -> Vec<f64> {
        let n = sample_set.len() as u64;
        if n < 2 {
            return vec![f64::NAN; wins.len() - 1];
        }
        let n_nodes = self.num_nodes();
        let n_edges = self.num_edges();
        let n_win = wins.len() - 1;
        let inv_den = 2.0 / (n * (n - 1)) as f64;
        let nf = n as f64;

        let mut weights = vec![0u32; n_nodes];
        for &u in sample_set {
            weights[u] += 1;
        }
        let mut parent = vec![-1i32; n_nodes];
        let mut branch_len = vec![0.0f64; n_nodes];
        let mut out = vec![0.0f64; n_win];
        let mut state_sum = 0.0f64;
        let mut j_in = 0usize;
        let mut j_out = 0usize;
        let mut win_idx = 0usize;
        let mut t_left = 0.0f64;

        while j_in < n_edges || j_out < n_edges || t_left < self.sequence_length {
            while j_out < n_edges
                && self.edge_right[self.edge_removal_order[j_out] as usize] == t_left
            {
                let e = self.edge_removal_order[j_out] as usize;
                j_out += 1;
                let p = self.edge_parent[e] as usize;
                let c = self.edge_child[e] as usize;
                let wc = weights[c];
                if wc != 0 {
                    let wcf = wc as f64;
                    let c_bl = branch_len[c];
                    if c_bl != 0.0 {
                        state_sum -= c_bl * wcf * (nf - wcf);
                    }
                    let mut cur = p as i32;
                    while cur != -1 {
                        let u = cur as usize;
                        let old = weights[u];
                        let new = old - wc;
                        weights[u] = new;
                        let bl = branch_len[u];
                        if bl != 0.0 {
                            let of = old as f64;
                            let nw = new as f64;
                            state_sum += bl * (nw * (nf - nw) - of * (nf - of));
                        }
                        cur = parent[u];
                    }
                }
                parent[c] = -1;
                branch_len[c] = 0.0;
            }
            while j_in < n_edges
                && self.edge_left[self.edge_insertion_order[j_in] as usize] == t_left
            {
                let e = self.edge_insertion_order[j_in] as usize;
                j_in += 1;
                let p = self.edge_parent[e] as usize;
                let c = self.edge_child[e] as usize;
                parent[c] = p as i32;
                let wc = weights[c];
                let new_bl = self.node_time[p] - self.node_time[c];
                branch_len[c] = new_bl;
                if wc != 0 {
                    let wcf = wc as f64;
                    state_sum += new_bl * wcf * (nf - wcf);
                    let mut cur = p as i32;
                    while cur != -1 {
                        let u = cur as usize;
                        let old = weights[u];
                        let new = old + wc;
                        weights[u] = new;
                        let bl = branch_len[u];
                        if bl != 0.0 {
                            let of = old as f64;
                            let nw = new as f64;
                            state_sum += bl * (nw * (nf - nw) - of * (nf - of));
                        }
                        cur = parent[u];
                    }
                }
            }
            let next_out = if j_out < n_edges {
                self.edge_right[self.edge_removal_order[j_out] as usize]
            } else {
                self.sequence_length
            };
            let next_in = if j_in < n_edges {
                self.edge_left[self.edge_insertion_order[j_in] as usize]
            } else {
                self.sequence_length
            };
            let t_right = next_out.min(next_in).min(self.sequence_length);
            if t_right <= t_left {
                if t_left >= self.sequence_length {
                    break;
                }
                continue;
            }
            let mut seg_l = t_left;
            while win_idx < n_win && wins[win_idx + 1] <= seg_l {
                win_idx += 1;
            }
            let mut w_i = win_idx;
            while w_i < n_win && wins[w_i] < t_right {
                let seg_r = t_right.min(wins[w_i + 1]);
                let span = seg_r - seg_l;
                if span > 0.0 {
                    out[w_i] += span * state_sum;
                }
                seg_l = seg_r;
                if seg_l >= wins[w_i + 1] {
                    w_i += 1;
                    win_idx = w_i;
                } else {
                    break;
                }
            }
            t_left = t_right;
        }
        if span_normalise {
            for w_i in 0..n_win {
                out[w_i] *= inv_den / (wins[w_i + 1] - wins[w_i]);
            }
        } else {
            for v in &mut out {
                *v *= inv_den;
            }
        }
        out
    }

    /// Fast single-population site diversity using `u32` weights (`4 B/node`), zero `branch_len`,
    /// zero-weight subtree skipping, and a stack-allocated `[u8; 8]` / `[u32; 8]` allele table.
    fn diversity_site_one(
        &self,
        sample_set: &[usize],
        wins: &[f64],
        span_normalise: bool,
    ) -> Vec<f64> {
        let n = sample_set.len() as u64;
        if n < 2 {
            return vec![f64::NAN; wins.len() - 1];
        }
        let n_nodes = self.num_nodes();
        let n_edges = self.num_edges();
        let n_sites = self.num_sites();
        let n_win = wins.len() - 1;
        let inv_den = 1.0 / (n * (n - 1)) as f64;
        let nu = n as u32;

        let mut weights = vec![0u32; n_nodes];
        for &u in sample_set {
            weights[u] += 1;
        }
        let mut parent = vec![-1i32; n_nodes];
        let mut out = vec![0.0f64; n_win];
        let mut j_in = 0usize;
        let mut j_out = 0usize;
        let mut site_idx = 0usize;
        let mut win_idx = 0usize;
        let mut t_left = 0.0f64;

        // Reusable fallback buffers for rare sites with > 8 alleles or multi-byte alleles
        let mut fb_bytes: Vec<&[u8]> = Vec::new();
        let mut fb_counts: Vec<u32> = Vec::new();
        let mut fb_idx: Vec<u16> = Vec::new();

        while j_in < n_edges || j_out < n_edges || t_left < self.sequence_length {
            while j_out < n_edges
                && self.edge_right[self.edge_removal_order[j_out] as usize] == t_left
            {
                let e = self.edge_removal_order[j_out] as usize;
                j_out += 1;
                let p = self.edge_parent[e] as usize;
                let c = self.edge_child[e] as usize;
                let wc = weights[c];
                if wc != 0 {
                    let mut cur = p as i32;
                    while cur != -1 {
                        let u = cur as usize;
                        weights[u] -= wc;
                        cur = parent[u];
                    }
                }
                parent[c] = -1;
            }
            while j_in < n_edges
                && self.edge_left[self.edge_insertion_order[j_in] as usize] == t_left
            {
                let e = self.edge_insertion_order[j_in] as usize;
                j_in += 1;
                let p = self.edge_parent[e] as usize;
                let c = self.edge_child[e] as usize;
                parent[c] = p as i32;
                let wc = weights[c];
                if wc != 0 {
                    let mut cur = p as i32;
                    while cur != -1 {
                        let u = cur as usize;
                        weights[u] += wc;
                        cur = parent[u];
                    }
                }
            }
            let next_out = if j_out < n_edges {
                self.edge_right[self.edge_removal_order[j_out] as usize]
            } else {
                self.sequence_length
            };
            let next_in = if j_in < n_edges {
                self.edge_left[self.edge_insertion_order[j_in] as usize]
            } else {
                self.sequence_length
            };
            let t_right = next_out.min(next_in).min(self.sequence_length);
            if t_right <= t_left {
                if t_left >= self.sequence_length {
                    break;
                }
                continue;
            }
            while site_idx < n_sites && self.site_position[site_idx] < t_right {
                let pos = self.site_position[site_idx];
                while win_idx < n_win && wins[win_idx + 1] <= pos {
                    win_idx += 1;
                }
                let m_start = self.site_mut_offset[site_idx];
                let m_end = self.site_mut_offset[site_idx + 1];
                let m_count = m_end - m_start;
                if m_count > 0 && win_idx < n_win {
                    let anc0 = self.site_ancestral_bytes(site_idx);
                    if m_count == 1 {
                        let der = self.mutation_derived_bytes(m_start);
                        if anc0 != der {
                            let w = weights[self.mutation_node[m_start] as usize] as u64;
                            out[win_idx] += 2.0 * (w * (n - w)) as f64;
                        }
                    } else if anc0.len() == 1 && m_count <= 256 {
                        let mut b_cache = [0u8; 8];
                        let mut ac = [0u32; 8];
                        b_cache[0] = anc0[0];
                        ac[0] = nu;
                        let mut na = 1usize;
                        let mut ai_stk = [0u8; 256];
                        let mut ok_fast = true;
                        for lm in 0..m_count {
                            let mid = m_start + lm;
                            let der = self.mutation_derived_bytes(mid);
                            if der.len() != 1 {
                                ok_fast = false;
                                break;
                            }
                            let db = der[0];
                            let mut aid = usize::MAX;
                            for (i, &cb) in b_cache[..na].iter().enumerate() {
                                if cb == db {
                                    aid = i;
                                    break;
                                }
                            }
                            if aid == usize::MAX {
                                if na < 8 {
                                    aid = na;
                                    b_cache[na] = db;
                                    na += 1;
                                } else {
                                    ok_fast = false;
                                    break;
                                }
                            }
                            ai_stk[lm] = aid as u8;
                            let mp = self.mutation_parent[mid];
                            let paid = if mp == -1 {
                                0
                            } else {
                                ai_stk[(mp as usize) - m_start] as usize
                            };
                            if aid != paid {
                                let wu = weights[self.mutation_node[mid] as usize];
                                ac[aid] += wu;
                                ac[paid] -= wu;
                            }
                        }
                        if ok_fast {
                            let mut sum = 0u64;
                            for &c in &ac[..na] {
                                let cu = c as u64;
                                sum += cu * (n - cu);
                            }
                            out[win_idx] += sum as f64;
                        } else {
                            // Fallback for >8 or multi-byte alleles
                            fb_bytes.clear();
                            fb_counts.clear();
                            fb_idx.clear();
                            fb_bytes.push(anc0);
                            fb_counts.push(nu);
                            for lm in 0..m_count {
                                let mid = m_start + lm;
                                let der = self.mutation_derived_bytes(mid);
                                let aid = match fb_bytes.iter().position(|&b| b == der) {
                                    Some(i) => i,
                                    None => {
                                        let i = fb_bytes.len();
                                        fb_bytes.push(der);
                                        fb_counts.push(0);
                                        i
                                    }
                                };
                                fb_idx.push(aid as u16);
                                let mp = self.mutation_parent[mid];
                                let paid = if mp == -1 {
                                    0
                                } else {
                                    fb_idx[(mp as usize) - m_start] as usize
                                };
                                if aid != paid {
                                    let wu = weights[self.mutation_node[mid] as usize];
                                    fb_counts[aid] += wu;
                                    fb_counts[paid] -= wu;
                                }
                            }
                            let mut sum = 0u64;
                            for &c in &fb_counts {
                                let cu = c as u64;
                                sum += cu * (n - cu);
                            }
                            out[win_idx] += sum as f64;
                        }
                    } else {
                        fb_bytes.clear();
                        fb_counts.clear();
                        fb_idx.clear();
                        fb_bytes.push(anc0);
                        fb_counts.push(nu);
                        for lm in 0..m_count {
                            let mid = m_start + lm;
                            let der = self.mutation_derived_bytes(mid);
                            let aid = match fb_bytes.iter().position(|&b| b == der) {
                                Some(i) => i,
                                None => {
                                    let i = fb_bytes.len();
                                    fb_bytes.push(der);
                                    fb_counts.push(0);
                                    i
                                }
                            };
                            fb_idx.push(aid as u16);
                            let mp = self.mutation_parent[mid];
                            let paid = if mp == -1 {
                                0
                            } else {
                                fb_idx[(mp as usize) - m_start] as usize
                            };
                            if aid != paid {
                                let wu = weights[self.mutation_node[mid] as usize];
                                fb_counts[aid] += wu;
                                fb_counts[paid] -= wu;
                            }
                        }
                        let mut sum = 0u64;
                        for &c in &fb_counts {
                            let cu = c as u64;
                            sum += cu * (n - cu);
                        }
                        out[win_idx] += sum as f64;
                    }
                }
                site_idx += 1;
            }
            t_left = t_right;
        }
        if span_normalise {
            for w_i in 0..n_win {
                out[w_i] *= inv_den / (wins[w_i + 1] - wins[w_i]);
            }
        } else {
            for v in &mut out {
                *v *= inv_den;
            }
        }
        out
    }

    /// Nucleotide diversity ($\pi$) per sample set across windows.
    /// Returns row-major `(n_windows, n_sample_sets)`.
    pub fn diversity(
        &self,
        sample_sets: &[&[usize]],
        mode: StatMode,
        windows: Option<&[f64]>,
        span_normalise: bool,
    ) -> Result<Vec<f64>> {
        let k = sample_sets.len();
        if sample_sets
            .iter()
            .all(|s| s.len() <= u32::MAX as usize && s.iter().all(|&u| u < self.num_nodes()))
        {
            let wins = self.normalize_windows(windows)?;
            let n_win = wins.len() - 1;
            let run_one = |s: &[usize]| match mode {
                StatMode::Branch => self.diversity_branch_one(s, &wins, span_normalise),
                StatMode::Site => self.diversity_site_one(s, &wins, span_normalise),
            };
            #[cfg(feature = "vcz")]
            let cols: Vec<Vec<f64>> = if k >= 2 && self.num_edges() >= 10_000 {
                use rayon::prelude::*;
                sample_sets.par_iter().map(|s| run_one(s)).collect()
            } else {
                sample_sets.iter().map(|s| run_one(s)).collect()
            };
            #[cfg(not(feature = "vcz"))]
            let cols: Vec<Vec<f64>> = sample_sets.iter().map(|s| run_one(s)).collect();
            let mut out = vec![0.0f64; n_win * k];
            for (j, col) in cols.iter().enumerate() {
                for w in 0..n_win {
                    out[w * k + j] = col[w];
                }
            }
            return Ok(out);
        }
        let mult = if mode == StatMode::Branch { 2.0 } else { 1.0 };
        self.general_stat(
            sample_sets,
            k,
            mode,
            windows,
            span_normalise,
            |x, n, out| {
                for j in 0..k {
                    let nj = n[j];
                    out[j] = if nj < 2 {
                        f64::NAN
                    } else {
                        mult * (x[j] * (nj - x[j])) as f64 / (nj * (nj - 1)) as f64
                    };
                }
            },
        )
    }

    /// Pairwise absolute divergence ($D_{xy}$) for each index pair `(i, j)` in `indexes`.
    /// Returns row-major `(n_windows, indexes.len())`.
    pub fn divergence(
        &self,
        sample_sets: &[&[usize]],
        indexes: &[(usize, usize)],
        mode: StatMode,
        windows: Option<&[f64]>,
        span_normalise: bool,
    ) -> Result<Vec<f64>> {
        let k = sample_sets.len();
        for &(a, b) in indexes {
            if a >= k || b >= k {
                return Err("divergence index out of bounds".into());
            }
        }
        let is_branch = mode == StatMode::Branch;
        self.general_stat(
            sample_sets,
            indexes.len(),
            mode,
            windows,
            span_normalise,
            |x, n, out| {
                for (r, &(a, b)) in indexes.iter().enumerate() {
                    let na = n[a];
                    let nb = n[b];
                    out[r] = if na == 0 || nb == 0 {
                        f64::NAN
                    } else if is_branch {
                        (x[a] * (nb - x[b]) + (na - x[a]) * x[b]) as f64 / (na * nb) as f64
                    } else {
                        (x[a] * (nb - x[b])) as f64 / (na * nb) as f64
                    };
                }
            },
        )
    }

    /// `tskit` Weir/Nei-style pairwise `Fst = (d_AB - (pi_A + pi_B)/2) / (d_AB + (pi_A + pi_B)/2)`
    /// (Wait: exact `tskit` definition is `1 - (pi_A + pi_B) / (2 * d_AB)` when `H_T = d_AB`,
    /// or exact `tskit` `Fst = (H_B - H_W) / (H_B + H_W)` where `H_W = (pi_A + pi_B)/2`, `H_B = d_AB`).
    /// Exact `tskit` `TreeSequence.Fst`: `1 - 2 * H_W / (H_W + H_B)` = `(H_B - H_W) / (H_B + H_W)`.
    pub fn fst(
        &self,
        sample_sets: &[&[usize]],
        indexes: &[(usize, usize)],
        mode: StatMode,
        windows: Option<&[f64]>,
    ) -> Result<Vec<f64>> {
        let k = sample_sets.len();
        let m = indexes.len();
        let is_branch = mode == StatMode::Branch;
        let mult = if is_branch { 2.0 } else { 1.0 };
        let div_and_pi =
            self.general_stat(sample_sets, m + k, mode, windows, false, |x, n, out| {
                for (r, &(a, b)) in indexes.iter().enumerate() {
                    let na = n[a];
                    let nb = n[b];
                    out[r] = if na == 0 || nb == 0 {
                        f64::NAN
                    } else if is_branch {
                        (x[a] * (nb - x[b]) + (na - x[a]) * x[b]) as f64 / (na * nb) as f64
                    } else {
                        (x[a] * (nb - x[b])) as f64 / (na * nb) as f64
                    };
                }
                for j in 0..k {
                    let nj = n[j];
                    out[m + j] = if nj < 2 {
                        f64::NAN
                    } else {
                        mult * (x[j] * (nj - x[j])) as f64 / (nj * (nj - 1)) as f64
                    };
                }
            })?;
        let wins = self.normalize_windows(windows)?;
        let n_win = wins.len() - 1;
        let stride = m + k;
        let mut out = vec![f64::NAN; n_win * m];
        for w in 0..n_win {
            let row = &div_and_pi[w * stride..(w + 1) * stride];
            for (r, &(a, b)) in indexes.iter().enumerate() {
                let d_ab = row[r];
                let pi_a = row[m + a];
                let pi_b = row[m + b];
                let hw = 0.5 * (pi_a + pi_b);
                let ht = 0.5 * (hw + d_ab);
                out[w * m + r] = if ht == 0.0 || !ht.is_finite() {
                    f64::NAN
                } else {
                    1.0 - hw / ht
                };
            }
        }
        Ok(out)
    }

    /// Segregating sites (in `Site` mode: number of polymorphic sites; in `Branch` mode:
    /// total branch length with `0 < count < n`).
    pub fn segregating_sites(
        &self,
        sample_sets: &[&[usize]],
        mode: StatMode,
        windows: Option<&[f64]>,
        span_normalise: bool,
    ) -> Result<Vec<f64>> {
        let k = sample_sets.len();
        match mode {
            StatMode::Branch => self.general_stat(
                sample_sets,
                k,
                mode,
                windows,
                span_normalise,
                |x, n, out| {
                    for j in 0..k {
                        out[j] = if x[j] > 0 && x[j] < n[j] { 1.0 } else { 0.0 };
                    }
                },
            ),
            StatMode::Site => {
                // Count polymorphic sites directly (not per-allele) in one sweep!
                let wins = self.normalize_windows(windows)?;
                let n_win = wins.len() - 1;
                let (mut weights, totals) = self.build_weights(sample_sets)?;
                let n_nodes = self.num_nodes();
                let n_edges = self.num_edges();
                let n_sites = self.num_sites();
                let mut parent = vec![-1i32; n_nodes];
                let mut out = vec![0.0f64; n_win * k];
                let mut w_mut: Vec<u64> = Vec::new();
                let mut allele_bytes: Vec<&[u8]> = Vec::new();
                let mut allele_counts: Vec<u64> = Vec::new();
                let mut allele_idx: Vec<usize> = Vec::new();
                let mut j_in = 0usize;
                let mut j_out = 0usize;
                let mut site_idx = 0usize;
                let mut win_idx = 0usize;
                let mut t_left = 0.0f64;

                while j_in < n_edges || j_out < n_edges || t_left < self.sequence_length {
                    while j_out < n_edges
                        && self.edge_right[self.edge_removal_order[j_out] as usize] == t_left
                    {
                        let e = self.edge_removal_order[j_out] as usize;
                        j_out += 1;
                        let p = self.edge_parent[e] as usize;
                        let c = self.edge_child[e] as usize;
                        let mut cur = p as i32;
                        while cur != -1 {
                            let u = cur as usize;
                            for s in 0..k {
                                weights[u * k + s] -= weights[c * k + s];
                            }
                            cur = parent[u];
                        }
                        parent[c] = -1;
                    }
                    while j_in < n_edges
                        && self.edge_left[self.edge_insertion_order[j_in] as usize] == t_left
                    {
                        let e = self.edge_insertion_order[j_in] as usize;
                        j_in += 1;
                        let p = self.edge_parent[e] as usize;
                        let c = self.edge_child[e] as usize;
                        parent[c] = p as i32;
                        let mut cur = p as i32;
                        while cur != -1 {
                            let u = cur as usize;
                            for s in 0..k {
                                weights[u * k + s] += weights[c * k + s];
                            }
                            cur = parent[u];
                        }
                    }
                    let next_out = if j_out < n_edges {
                        self.edge_right[self.edge_removal_order[j_out] as usize]
                    } else {
                        self.sequence_length
                    };
                    let next_in = if j_in < n_edges {
                        self.edge_left[self.edge_insertion_order[j_in] as usize]
                    } else {
                        self.sequence_length
                    };
                    let t_right = next_out.min(next_in).min(self.sequence_length);
                    if t_right <= t_left {
                        if t_left >= self.sequence_length {
                            break;
                        }
                        continue;
                    }
                    while site_idx < n_sites && self.site_position[site_idx] < t_right {
                        let pos = self.site_position[site_idx];
                        while win_idx < n_win && wins[win_idx + 1] <= pos {
                            win_idx += 1;
                        }
                        let m_start = self.site_mut_offset[site_idx];
                        let m_end = self.site_mut_offset[site_idx + 1];
                        let m_count = m_end - m_start;
                        if m_count > 0 && win_idx < n_win {
                            let row = &mut out[win_idx * k..(win_idx + 1) * k];
                            if m_count == 1 {
                                let anc = self.site_ancestral_bytes(site_idx);
                                let der = self.mutation_derived_bytes(m_start);
                                if anc != der {
                                    let wu = &weights[(self.mutation_node[m_start] as usize) * k..];
                                    for s in 0..k {
                                        if wu[s] > 0 && wu[s] < totals[s] {
                                            row[s] += 1.0;
                                        }
                                    }
                                }
                            } else {
                                allele_bytes.clear();
                                allele_counts.clear();
                                allele_idx.clear();
                                allele_bytes.push(self.site_ancestral_bytes(site_idx));
                                allele_counts.extend_from_slice(&totals);
                                w_mut.clear();
                                w_mut.resize(m_count * k, 0);
                                for lm in 0..m_count {
                                    let mid = m_start + lm;
                                    let u = self.mutation_node[mid] as usize;
                                    let der = self.mutation_derived_bytes(mid);
                                    let aid = match allele_bytes.iter().position(|&b| b == der) {
                                        Some(i) => i,
                                        None => {
                                            let i = allele_bytes.len();
                                            allele_bytes.push(der);
                                            allele_counts.resize(allele_counts.len() + k, 0);
                                            i
                                        }
                                    };
                                    allele_idx.push(aid);
                                    let wu = &weights[u * k..(u + 1) * k];
                                    w_mut[lm * k..(lm + 1) * k].copy_from_slice(wu);
                                    for s in 0..k {
                                        allele_counts[aid * k + s] += wu[s];
                                    }
                                    let mp = self.mutation_parent[mid];
                                    let paid = if mp == -1 {
                                        0
                                    } else {
                                        let plm = (mp as usize) - m_start;
                                        for s in 0..k {
                                            w_mut[plm * k + s] -= wu[s];
                                        }
                                        allele_idx[plm]
                                    };
                                    for s in 0..k {
                                        allele_counts[paid * k + s] -= wu[s];
                                    }
                                }
                                let n_alleles = allele_bytes.len();
                                for s in 0..k {
                                    let mut n_present = 0usize;
                                    for a in 0..n_alleles {
                                        if allele_counts[a * k + s] > 0 {
                                            n_present += 1;
                                        }
                                    }
                                    if n_present > 1 {
                                        row[s] += (n_present - 1) as f64;
                                    }
                                }
                            }
                        }
                        site_idx += 1;
                    }
                    t_left = t_right;
                }
                if span_normalise {
                    for w_i in 0..n_win {
                        let inv = 1.0 / (wins[w_i + 1] - wins[w_i]);
                        let row = &mut out[w_i * k..(w_i + 1) * k];
                        for v in row.iter_mut() {
                            *v *= inv;
                        }
                    }
                }
                Ok(out)
            }
        }
    }

    /// Tajima's D per sample set across windows (matches `tskit.TreeSequence.Tajimas_D`).
    pub fn tajimas_d(
        &self,
        sample_sets: &[&[usize]],
        mode: StatMode,
        windows: Option<&[f64]>,
    ) -> Result<Vec<f64>> {
        let k = sample_sets.len();
        let pi = self.diversity(sample_sets, mode, windows, false)?;
        let seg = self.segregating_sites(sample_sets, mode, windows, false)?;
        let n_win = pi.len() / k;
        let mut out = vec![f64::NAN; n_win * k];
        for j in 0..k {
            let n = sample_sets[j].len();
            if n < 4 {
                continue;
            }
            let nf = n as f64;
            let (a1, a2) = harmonic_ab(n);
            let b1 = (nf + 1.0) / (3.0 * (nf - 1.0));
            let b2 = (2.0 * (nf * nf + nf + 3.0)) / (9.0 * nf * (nf - 1.0));
            let c1 = b1 - 1.0 / a1;
            let c2 = b2 - (nf + 2.0) / (a1 * nf) + a2 / (a1 * a1);
            let e1 = c1 / a1;
            let e2 = c2 / (a1 * a1 + a2);
            for w in 0..n_win {
                let s = seg[w * k + j];
                let p = pi[w * k + j];
                if s <= 0.0 || !s.is_finite() || !p.is_finite() {
                    continue;
                }
                let denom = (e1 * s + e2 * s * (s - 1.0)).sqrt();
                if denom > 0.0 {
                    out[w * k + j] = (p - s / a1) / denom;
                }
            }
        }
        Ok(out)
    }

    /// Patterson's unbiased `f2` statistic for each pair `(a, b)` in `indexes`.
    /// Note: `tskit` sums `f2_allele(p) = (p_A - p_B)^2 - p_A(1-p_A)/(n_A-1) - p_B(1-p_B)/(n_B-1)`
    /// over alleles with factor `0.5` so that a single biallelic SNP gives the classical `f2`.
    pub fn f2(
        &self,
        sample_sets: &[&[usize]],
        indexes: &[(usize, usize)],
        mode: StatMode,
        windows: Option<&[f64]>,
        span_normalise: bool,
    ) -> Result<Vec<f64>> {
        let is_branch = mode == StatMode::Branch;
        self.general_stat(
            sample_sets,
            indexes.len(),
            mode,
            windows,
            span_normalise,
            |x, n, out| {
                for (r, &(a, b)) in indexes.iter().enumerate() {
                    let na = n[a];
                    let nb = n[b];
                    if na < 2 || nb < 2 {
                        out[r] = f64::NAN;
                    } else if is_branch {
                        let pa = x[a] as f64 / na as f64;
                        let pb = x[b] as f64 / nb as f64;
                        let d = pa - pb;
                        out[r] = d * d
                            - pa * (1.0 - pa) / (na - 1) as f64
                            - pb * (1.0 - pb) / (nb - 1) as f64;
                    } else {
                        // Exact tskit site f2: P(a1=a2=allele, b1!=allele, b2!=allele)
                        // - P(a1=allele, a2!=allele, b1!=allele, b2=allele) summed over alleles.
                        let xa = x[a];
                        let xb = x[b];
                        let nb_x = nb - xb;
                        let na_x = na - xa;
                        let num_agree = (xa * xa.saturating_sub(1)) as f64
                            * (nb_x * nb_x.saturating_sub(1)) as f64;
                        let num_disc = (xa * na_x) as f64 * (xb * nb_x) as f64;
                        let den = (na * (na - 1)) as f64 * (nb * (nb - 1)) as f64;
                        out[r] = (num_agree - num_disc) / den;
                    }
                }
            },
        )
    }

    /// Patterson's unbiased `f3(A; B, C)` for each triple `(a, b, c)` in `indexes`.
    pub fn f3(
        &self,
        sample_sets: &[&[usize]],
        indexes: &[(usize, usize, usize)],
        mode: StatMode,
        windows: Option<&[f64]>,
        span_normalise: bool,
    ) -> Result<Vec<f64>> {
        let is_branch = mode == StatMode::Branch;
        self.general_stat(
            sample_sets,
            indexes.len(),
            mode,
            windows,
            span_normalise,
            |x, n, out| {
                for (r, &(a, b, c)) in indexes.iter().enumerate() {
                    let na = n[a];
                    let nb = n[b];
                    let nc = n[c];
                    if na < 2 || nb == 0 || nc == 0 {
                        out[r] = f64::NAN;
                    } else if is_branch {
                        let pa = x[a] as f64 / na as f64;
                        let pb = x[b] as f64 / nb as f64;
                        let pc = x[c] as f64 / nc as f64;
                        out[r] = (pa - pb) * (pa - pc) - pa * (1.0 - pa) / (na - 1) as f64;
                    } else {
                        // Exact tskit site f3(A; B, C) across (a1, b; a2, c) without replacement in A.
                        let xa = x[a];
                        let xb = x[b];
                        let xc = x[c];
                        let na_x = na - xa;
                        let nb_x = nb - xb;
                        let nc_x = nc - xc;
                        let num_agree = (xa * xa.saturating_sub(1)) as f64 * (nb_x * nc_x) as f64;
                        let num_disc = (xa * na_x) as f64 * (nb_x * xc) as f64;
                        let den = (na * (na - 1)) as f64 * (nb * nc) as f64;
                        out[r] = (num_agree - num_disc) / den;
                    }
                }
            },
        )
    }

    /// Fast zero-`node_contrib` `f4` branch sweep using packed `[u32; 4]` weights (`16 B/node`)
    /// and precomputed `inv_n` reciprocals (zero divisions in the ancestor-chain walk!).
    fn f4_branch_one(
        &self,
        a: &[usize],
        b: &[usize],
        c_set: &[usize],
        d: &[usize],
        wins: &[f64],
        span_normalise: bool,
    ) -> Vec<f64> {
        let na = a.len();
        let nb = b.len();
        let nc = c_set.len();
        let nd = d.len();
        if na == 0 || nb == 0 || nc == 0 || nd == 0 {
            return vec![f64::NAN; wins.len() - 1];
        }
        let n_nodes = self.num_nodes();
        let n_edges = self.num_edges();
        let n_win = wins.len() - 1;
        let inv_a = 1.0 / na as f64;
        let inv_b = 1.0 / nb as f64;
        let inv_c = 1.0 / nc as f64;
        let inv_d = 1.0 / nd as f64;
        let f4_val = |w: [u32; 4]| -> f64 {
            (w[0] as f64 * inv_a - w[1] as f64 * inv_b)
                * (w[2] as f64 * inv_c - w[3] as f64 * inv_d)
        };

        let mut weights = vec![[0u32; 4]; n_nodes];
        for &u in a {
            weights[u][0] += 1;
        }
        for &u in b {
            weights[u][1] += 1;
        }
        for &u in c_set {
            weights[u][2] += 1;
        }
        for &u in d {
            weights[u][3] += 1;
        }
        let mut parent = vec![-1i32; n_nodes];
        let mut branch_len = vec![0.0f64; n_nodes];
        let mut out = vec![0.0f64; n_win];
        let mut state_sum = 0.0f64;
        let mut j_in = 0usize;
        let mut j_out = 0usize;
        let mut win_idx = 0usize;
        let mut t_left = 0.0f64;

        while j_in < n_edges || j_out < n_edges || t_left < self.sequence_length {
            while j_out < n_edges
                && self.edge_right[self.edge_removal_order[j_out] as usize] == t_left
            {
                let e = self.edge_removal_order[j_out] as usize;
                j_out += 1;
                let p = self.edge_parent[e] as usize;
                let c = self.edge_child[e] as usize;
                let wc = weights[c];
                if wc != [0; 4] {
                    let c_bl = branch_len[c];
                    if c_bl != 0.0 {
                        state_sum -= c_bl * f4_val(wc);
                    }
                    let mut cur = p as i32;
                    while cur != -1 {
                        let u = cur as usize;
                        let old = weights[u];
                        let new = [
                            old[0] - wc[0],
                            old[1] - wc[1],
                            old[2] - wc[2],
                            old[3] - wc[3],
                        ];
                        weights[u] = new;
                        let bl = branch_len[u];
                        if bl != 0.0 {
                            state_sum += bl * (f4_val(new) - f4_val(old));
                        }
                        cur = parent[u];
                    }
                }
                parent[c] = -1;
                branch_len[c] = 0.0;
            }
            while j_in < n_edges
                && self.edge_left[self.edge_insertion_order[j_in] as usize] == t_left
            {
                let e = self.edge_insertion_order[j_in] as usize;
                j_in += 1;
                let p = self.edge_parent[e] as usize;
                let c = self.edge_child[e] as usize;
                parent[c] = p as i32;
                let wc = weights[c];
                let new_bl = self.node_time[p] - self.node_time[c];
                branch_len[c] = new_bl;
                if wc != [0; 4] {
                    state_sum += new_bl * f4_val(wc);
                    let mut cur = p as i32;
                    while cur != -1 {
                        let u = cur as usize;
                        let old = weights[u];
                        let new = [
                            old[0] + wc[0],
                            old[1] + wc[1],
                            old[2] + wc[2],
                            old[3] + wc[3],
                        ];
                        weights[u] = new;
                        let bl = branch_len[u];
                        if bl != 0.0 {
                            state_sum += bl * (f4_val(new) - f4_val(old));
                        }
                        cur = parent[u];
                    }
                }
            }
            let next_out = if j_out < n_edges {
                self.edge_right[self.edge_removal_order[j_out] as usize]
            } else {
                self.sequence_length
            };
            let next_in = if j_in < n_edges {
                self.edge_left[self.edge_insertion_order[j_in] as usize]
            } else {
                self.sequence_length
            };
            let t_right = next_out.min(next_in).min(self.sequence_length);
            if t_right <= t_left {
                if t_left >= self.sequence_length {
                    break;
                }
                continue;
            }
            let mut seg_l = t_left;
            while win_idx < n_win && wins[win_idx + 1] <= seg_l {
                win_idx += 1;
            }
            let mut w_i = win_idx;
            while w_i < n_win && wins[w_i] < t_right {
                let seg_r = t_right.min(wins[w_i + 1]);
                let span = seg_r - seg_l;
                if span > 0.0 {
                    out[w_i] += span * state_sum;
                }
                seg_l = seg_r;
                if seg_l >= wins[w_i + 1] {
                    w_i += 1;
                    win_idx = w_i;
                } else {
                    break;
                }
            }
            t_left = t_right;
        }
        if span_normalise {
            for w_i in 0..n_win {
                out[w_i] /= wins[w_i + 1] - wins[w_i];
            }
        }
        out
    }

    /// Fast `f4` site sweep using packed `[u32; 4]` weights, zero `branch_len`, zero divisions,
    /// and a stack-allocated `[u8; 8]` / `[[u32; 4]; 8]` allele table.
    fn f4_site_one(
        &self,
        a: &[usize],
        b: &[usize],
        c_set: &[usize],
        d: &[usize],
        wins: &[f64],
        span_normalise: bool,
    ) -> Vec<f64> {
        let na = a.len();
        let nb = b.len();
        let nc = c_set.len();
        let nd = d.len();
        if na == 0 || nb == 0 || nc == 0 || nd == 0 {
            return vec![f64::NAN; wins.len() - 1];
        }
        let n_nodes = self.num_nodes();
        let n_edges = self.num_edges();
        let n_sites = self.num_sites();
        let n_win = wins.len() - 1;
        let inv_a = 1.0 / na as f64;
        let inv_b = 1.0 / nb as f64;
        let inv_c = 1.0 / nc as f64;
        let inv_d = 1.0 / nd as f64;
        let totals = [na as u32, nb as u32, nc as u32, nd as u32];
        let eval_f4 = |x: [u32; 4]| -> f64 {
            let pa = x[0] as f64 * inv_a;
            let pb = x[1] as f64 * inv_b;
            let pc = x[2] as f64 * inv_c;
            let pd = x[3] as f64 * inv_d;
            pa * (1.0 - pb) * (pc - pd)
        };

        let mut weights = vec![[0u32; 4]; n_nodes];
        for &u in a {
            weights[u][0] += 1;
        }
        for &u in b {
            weights[u][1] += 1;
        }
        for &u in c_set {
            weights[u][2] += 1;
        }
        for &u in d {
            weights[u][3] += 1;
        }
        let mut parent = vec![-1i32; n_nodes];
        let mut out = vec![0.0f64; n_win];
        let mut j_in = 0usize;
        let mut j_out = 0usize;
        let mut site_idx = 0usize;
        let mut win_idx = 0usize;
        let mut t_left = 0.0f64;
        let mut fb_bytes: Vec<&[u8]> = Vec::new();
        let mut fb_counts: Vec<[u32; 4]> = Vec::new();
        let mut fb_idx: Vec<u16> = Vec::new();

        while j_in < n_edges || j_out < n_edges || t_left < self.sequence_length {
            while j_out < n_edges
                && self.edge_right[self.edge_removal_order[j_out] as usize] == t_left
            {
                let e = self.edge_removal_order[j_out] as usize;
                j_out += 1;
                let p = self.edge_parent[e] as usize;
                let c = self.edge_child[e] as usize;
                let wc = weights[c];
                if wc != [0; 4] {
                    let mut cur = p as i32;
                    while cur != -1 {
                        let u = cur as usize;
                        let wu = &mut weights[u];
                        wu[0] -= wc[0];
                        wu[1] -= wc[1];
                        wu[2] -= wc[2];
                        wu[3] -= wc[3];
                        cur = parent[u];
                    }
                }
                parent[c] = -1;
            }
            while j_in < n_edges
                && self.edge_left[self.edge_insertion_order[j_in] as usize] == t_left
            {
                let e = self.edge_insertion_order[j_in] as usize;
                j_in += 1;
                let p = self.edge_parent[e] as usize;
                let c = self.edge_child[e] as usize;
                parent[c] = p as i32;
                let wc = weights[c];
                if wc != [0; 4] {
                    let mut cur = p as i32;
                    while cur != -1 {
                        let u = cur as usize;
                        let wu = &mut weights[u];
                        wu[0] += wc[0];
                        wu[1] += wc[1];
                        wu[2] += wc[2];
                        wu[3] += wc[3];
                        cur = parent[u];
                    }
                }
            }
            let next_out = if j_out < n_edges {
                self.edge_right[self.edge_removal_order[j_out] as usize]
            } else {
                self.sequence_length
            };
            let next_in = if j_in < n_edges {
                self.edge_left[self.edge_insertion_order[j_in] as usize]
            } else {
                self.sequence_length
            };
            let t_right = next_out.min(next_in).min(self.sequence_length);
            if t_right <= t_left {
                if t_left >= self.sequence_length {
                    break;
                }
                continue;
            }
            while site_idx < n_sites && self.site_position[site_idx] < t_right {
                let pos = self.site_position[site_idx];
                while win_idx < n_win && wins[win_idx + 1] <= pos {
                    win_idx += 1;
                }
                let m_start = self.site_mut_offset[site_idx];
                let m_end = self.site_mut_offset[site_idx + 1];
                let m_count = m_end - m_start;
                if m_count > 0 && win_idx < n_win {
                    let anc0 = self.site_ancestral_bytes(site_idx);
                    if m_count == 1 {
                        let der = self.mutation_derived_bytes(m_start);
                        if anc0 != der {
                            let wu = weights[self.mutation_node[m_start] as usize];
                            let pa = wu[0] as f64 * inv_a;
                            let pb = wu[1] as f64 * inv_b;
                            let pc = wu[2] as f64 * inv_c;
                            let pd = wu[3] as f64 * inv_d;
                            out[win_idx] += (pa - pb) * (pc - pd);
                        }
                    } else if anc0.len() == 1 && m_count <= 256 {
                        let mut b_cache = [0u8; 8];
                        let mut ac = [[0u32; 4]; 8];
                        b_cache[0] = anc0[0];
                        ac[0] = totals;
                        let mut na_al = 1usize;
                        let mut ai_stk = [0u8; 256];
                        let mut ok_fast = true;
                        for lm in 0..m_count {
                            let mid = m_start + lm;
                            let der = self.mutation_derived_bytes(mid);
                            if der.len() != 1 {
                                ok_fast = false;
                                break;
                            }
                            let db = der[0];
                            let mut aid = usize::MAX;
                            for (i, &cb) in b_cache[..na_al].iter().enumerate() {
                                if cb == db {
                                    aid = i;
                                    break;
                                }
                            }
                            if aid == usize::MAX {
                                if na_al < 8 {
                                    aid = na_al;
                                    b_cache[na_al] = db;
                                    na_al += 1;
                                } else {
                                    ok_fast = false;
                                    break;
                                }
                            }
                            ai_stk[lm] = aid as u8;
                            let mp = self.mutation_parent[mid];
                            let paid = if mp == -1 {
                                0
                            } else {
                                ai_stk[(mp as usize) - m_start] as usize
                            };
                            if aid != paid {
                                let wu = weights[self.mutation_node[mid] as usize];
                                for s in 0..4 {
                                    ac[aid][s] += wu[s];
                                    ac[paid][s] -= wu[s];
                                }
                            }
                        }
                        if ok_fast {
                            let mut sum = 0.0f64;
                            for &cnt in &ac[..na_al] {
                                if cnt != [0; 4] {
                                    sum += eval_f4(cnt);
                                }
                            }
                            out[win_idx] += sum;
                        } else {
                            fb_bytes.clear();
                            fb_counts.clear();
                            fb_idx.clear();
                            fb_bytes.push(anc0);
                            fb_counts.push(totals);
                            for lm in 0..m_count {
                                let mid = m_start + lm;
                                let der = self.mutation_derived_bytes(mid);
                                let aid = match fb_bytes.iter().position(|&b| b == der) {
                                    Some(i) => i,
                                    None => {
                                        let i = fb_bytes.len();
                                        fb_bytes.push(der);
                                        fb_counts.push([0; 4]);
                                        i
                                    }
                                };
                                fb_idx.push(aid as u16);
                                let mp = self.mutation_parent[mid];
                                let paid = if mp == -1 {
                                    0
                                } else {
                                    fb_idx[(mp as usize) - m_start] as usize
                                };
                                if aid != paid {
                                    let wu = weights[self.mutation_node[mid] as usize];
                                    for s in 0..4 {
                                        fb_counts[aid][s] += wu[s];
                                        fb_counts[paid][s] -= wu[s];
                                    }
                                }
                            }
                            let mut sum = 0.0f64;
                            for &cnt in &fb_counts {
                                if cnt != [0; 4] {
                                    sum += eval_f4(cnt);
                                }
                            }
                            out[win_idx] += sum;
                        }
                    } else {
                        fb_bytes.clear();
                        fb_counts.clear();
                        fb_idx.clear();
                        fb_bytes.push(anc0);
                        fb_counts.push(totals);
                        for lm in 0..m_count {
                            let mid = m_start + lm;
                            let der = self.mutation_derived_bytes(mid);
                            let aid = match fb_bytes.iter().position(|&b| b == der) {
                                Some(i) => i,
                                None => {
                                    let i = fb_bytes.len();
                                    fb_bytes.push(der);
                                    fb_counts.push([0; 4]);
                                    i
                                }
                            };
                            fb_idx.push(aid as u16);
                            let mp = self.mutation_parent[mid];
                            let paid = if mp == -1 {
                                0
                            } else {
                                fb_idx[(mp as usize) - m_start] as usize
                            };
                            if aid != paid {
                                let wu = weights[self.mutation_node[mid] as usize];
                                for s in 0..4 {
                                    fb_counts[aid][s] += wu[s];
                                    fb_counts[paid][s] -= wu[s];
                                }
                            }
                        }
                        let mut sum = 0.0f64;
                        for &cnt in &fb_counts {
                            if cnt != [0; 4] {
                                sum += eval_f4(cnt);
                            }
                        }
                        out[win_idx] += sum;
                    }
                }
                site_idx += 1;
            }
            t_left = t_right;
        }
        if span_normalise {
            for w_i in 0..n_win {
                out[w_i] /= wins[w_i + 1] - wins[w_i];
            }
        }
        out
    }

    /// Patterson's `f4(A, B; C, D)` for each quadruple `(a, b, c, d)` in `indexes`.
    pub fn f4(
        &self,
        sample_sets: &[&[usize]],
        indexes: &[(usize, usize, usize, usize)],
        mode: StatMode,
        windows: Option<&[f64]>,
        span_normalise: bool,
    ) -> Result<Vec<f64>> {
        let is_branch = mode == StatMode::Branch;
        if sample_sets
            .iter()
            .all(|s| s.len() <= u32::MAX as usize && s.iter().all(|&u| u < self.num_nodes()))
            && indexes.iter().all(|&(a, b, c, d)| {
                a < sample_sets.len()
                    && b < sample_sets.len()
                    && c < sample_sets.len()
                    && d < sample_sets.len()
            })
        {
            let wins = self.normalize_windows(windows)?;
            let n_win = wins.len() - 1;
            let m = indexes.len();
            let cols: Vec<Vec<f64>> = indexes
                .iter()
                .map(|&(a, b, c, d)| {
                    if is_branch {
                        self.f4_branch_one(
                            sample_sets[a],
                            sample_sets[b],
                            sample_sets[c],
                            sample_sets[d],
                            &wins,
                            span_normalise,
                        )
                    } else {
                        self.f4_site_one(
                            sample_sets[a],
                            sample_sets[b],
                            sample_sets[c],
                            sample_sets[d],
                            &wins,
                            span_normalise,
                        )
                    }
                })
                .collect();
            let mut out = vec![0.0f64; n_win * m];
            for (r, col) in cols.iter().enumerate() {
                for w in 0..n_win {
                    out[w * m + r] = col[w];
                }
            }
            return Ok(out);
        }
        self.general_stat(
            sample_sets,
            indexes.len(),
            mode,
            windows,
            span_normalise,
            |x, n, out| {
                for (r, &(a, b, c, d)) in indexes.iter().enumerate() {
                    let na = n[a];
                    let nb = n[b];
                    let nc = n[c];
                    let nd = n[d];
                    if na == 0 || nb == 0 || nc == 0 || nd == 0 {
                        out[r] = f64::NAN;
                    } else if is_branch {
                        let pa = x[a] as f64 / na as f64;
                        let pb = x[b] as f64 / nb as f64;
                        let pc = x[c] as f64 / nc as f64;
                        let pd = x[d] as f64 / nd as f64;
                        out[r] = (pa - pb) * (pc - pd);
                    } else {
                        // Exact tskit site f4(A, B; C, D): p_a * (1 - p_b) * (p_c - p_d) per allele.
                        let pa = x[a] as f64 / na as f64;
                        let pb = x[b] as f64 / nb as f64;
                        let pc = x[c] as f64 / nc as f64;
                        let pd = x[d] as f64 / nd as f64;
                        out[r] = pa * (1.0 - pb) * (pc - pd);
                    }
                }
            },
        )
    }

    /// Single-population allele frequency spectrum (branch or site mode, unfolded or folded).
    pub fn allele_frequency_spectrum(
        &self,
        sample_set: &[usize],
        mode: StatMode,
        polarised: bool,
        span_normalise: bool,
    ) -> Result<Vec<f64>> {
        let n = sample_set.len();
        if n == 0 {
            return Err("sample_set must not be empty".into());
        }
        let n_nodes = self.num_nodes();
        let n_edges = self.num_edges();
        let n_sites = self.num_sites();
        let mut weights = vec![0u64; n_nodes];
        let mut weights_all = if mode == StatMode::Site {
            let mut w = vec![0u64; n_nodes];
            for &u in &self.samples {
                w[u] = 1;
            }
            w
        } else {
            Vec::new()
        };
        let track_all = !weights_all.is_empty();
        for &u in sample_set {
            if u >= n_nodes {
                return Err(format!("sample node {u} out of bounds").into());
            }
            weights[u] += 1;
        }
        let mut parent = vec![-1i32; n_nodes];
        let mut branch_len = vec![0.0f64; n_nodes];
        let mut afs = vec![0.0f64; n + 1];
        let mut node_afs_bin = vec![0usize; n_nodes];
        let mut j_in = 0usize;
        let mut j_out = 0usize;
        let mut site_idx = 0usize;
        let mut t_left = 0.0f64;

        // Incremental branch-length histogram per derived count!
        let mut branch_hist = vec![0.0f64; n + 1];

        while j_in < n_edges || j_out < n_edges || t_left < self.sequence_length {
            while j_out < n_edges
                && self.edge_right[self.edge_removal_order[j_out] as usize] == t_left
            {
                let e = self.edge_removal_order[j_out] as usize;
                j_out += 1;
                let p = self.edge_parent[e] as usize;
                let c = self.edge_child[e] as usize;
                let wc = weights[c];
                if wc != 0 {
                    let mut cur = p as i32;
                    while cur != -1 {
                        let u = cur as usize;
                        let old_bl = branch_len[u];
                        if old_bl > 0.0 {
                            branch_hist[node_afs_bin[u]] -= old_bl;
                        }
                        weights[u] -= wc;
                        if track_all {
                            weights_all[u] -= weights_all[c];
                        }
                        node_afs_bin[u] = weights[u] as usize;
                        if old_bl > 0.0 {
                            branch_hist[node_afs_bin[u]] += old_bl;
                        }
                        cur = parent[u];
                    }
                    if branch_len[c] > 0.0 {
                        branch_hist[node_afs_bin[c]] -= branch_len[c];
                    }
                } else {
                    if branch_len[c] > 0.0 {
                        branch_hist[0] -= branch_len[c];
                    }
                    if track_all && weights_all[c] != 0 {
                        let wa = weights_all[c];
                        let mut cur = p as i32;
                        while cur != -1 {
                            let u = cur as usize;
                            weights_all[u] -= wa;
                            cur = parent[u];
                        }
                    }
                }
                parent[c] = -1;
                branch_len[c] = 0.0;
            }
            while j_in < n_edges
                && self.edge_left[self.edge_insertion_order[j_in] as usize] == t_left
            {
                let e = self.edge_insertion_order[j_in] as usize;
                j_in += 1;
                let p = self.edge_parent[e] as usize;
                let c = self.edge_child[e] as usize;
                parent[c] = p as i32;
                let new_bl = self.node_time[p] - self.node_time[c];
                branch_len[c] = new_bl;
                let wc = weights[c];
                if wc != 0 {
                    node_afs_bin[c] = wc as usize;
                    branch_hist[wc as usize] += new_bl;
                    let mut cur = p as i32;
                    while cur != -1 {
                        let u = cur as usize;
                        let bl = branch_len[u];
                        if bl > 0.0 {
                            branch_hist[node_afs_bin[u]] -= bl;
                        }
                        weights[u] += wc;
                        if track_all {
                            weights_all[u] += weights_all[c];
                        }
                        node_afs_bin[u] = weights[u] as usize;
                        if bl > 0.0 {
                            branch_hist[node_afs_bin[u]] += bl;
                        }
                        cur = parent[u];
                    }
                } else {
                    node_afs_bin[c] = 0;
                    branch_hist[0] += new_bl;
                    if track_all && weights_all[c] != 0 {
                        let wa = weights_all[c];
                        let mut cur = p as i32;
                        while cur != -1 {
                            let u = cur as usize;
                            weights_all[u] += wa;
                            cur = parent[u];
                        }
                    }
                }
            }
            let next_out = if j_out < n_edges {
                self.edge_right[self.edge_removal_order[j_out] as usize]
            } else {
                self.sequence_length
            };
            let next_in = if j_in < n_edges {
                self.edge_left[self.edge_insertion_order[j_in] as usize]
            } else {
                self.sequence_length
            };
            let t_right = next_out.min(next_in).min(self.sequence_length);
            if t_right <= t_left {
                if t_left >= self.sequence_length {
                    break;
                }
                continue;
            }
            match mode {
                StatMode::Branch => {
                    let span = t_right - t_left;
                    for (dst, &src) in afs.iter_mut().zip(&branch_hist) {
                        *dst += span * src;
                    }
                }
                StatMode::Site => {
                    while site_idx < n_sites && self.site_position[site_idx] < t_right {
                        let m_start = self.site_mut_offset[site_idx];
                        let m_end = self.site_mut_offset[site_idx + 1];
                        if m_end == m_start + 1 {
                            let anc = self.site_ancestral_bytes(site_idx);
                            let der = self.mutation_derived_bytes(m_start);
                            if anc != der {
                                let u = self.mutation_node[m_start] as usize;
                                if weights_all[u] > 0 {
                                    if polarised {
                                        afs[weights[u] as usize] += 1.0;
                                    } else {
                                        let wd = weights[u] as usize;
                                        afs[wd] += 0.5;
                                        if weights_all[u] < self.samples.len() as u64 {
                                            afs[n - wd] += 0.5;
                                        }
                                    }
                                }
                            }
                        } else if m_end > m_start {
                            // Sum over derived alleles present in at least one sample of the tree sequence.
                            let m_count = m_end - m_start;
                            let mut ab: Vec<&[u8]> = vec![self.site_ancestral_bytes(site_idx)];
                            let mut ac: Vec<u64> = vec![n as u64];
                            let mut ac_all: Vec<u64> = vec![self.samples.len() as u64];
                            let mut ai: Vec<usize> = Vec::with_capacity(m_count);
                            for lm in 0..m_count {
                                let mid = m_start + lm;
                                let u = self.mutation_node[mid] as usize;
                                let der = self.mutation_derived_bytes(mid);
                                let id = match ab.iter().position(|&b| b == der) {
                                    Some(i) => i,
                                    None => {
                                        let i = ab.len();
                                        ab.push(der);
                                        ac.push(0);
                                        ac_all.push(0);
                                        i
                                    }
                                };
                                ai.push(id);
                                let wu = weights[u];
                                let wa = weights_all[u];
                                ac[id] += wu;
                                ac_all[id] += wa;
                                let mp = self.mutation_parent[mid];
                                let pid = if mp == -1 {
                                    0
                                } else {
                                    ai[(mp as usize) - m_start]
                                };
                                ac[pid] -= wu;
                                ac_all[pid] -= wa;
                            }
                            if polarised {
                                for (&cnt, &cnt_all) in ac[1..].iter().zip(&ac_all[1..]) {
                                    if cnt_all > 0 {
                                        afs[cnt as usize] += 1.0;
                                    }
                                }
                            } else {
                                // Unpolarised site AFS treats ancestral and derived alleles symmetrically (0.5 per allele)
                                // and skips sites that are monomorphic across all samples (e.g. silent back-mutations).
                                let n_present_all = ac_all.iter().filter(|&&c| c > 0).count();
                                if n_present_all > 1 {
                                    for (&cnt, &cnt_all) in ac.iter().zip(&ac_all) {
                                        if cnt_all > 0 {
                                            afs[cnt as usize] += 0.5;
                                        }
                                    }
                                }
                            }
                        }
                        site_idx += 1;
                    }
                }
            }
            t_left = t_right;
        }
        // In branch mode tskit leaves bin 0 and bin n zero (or keeps non-segregating separate).
        if span_normalise {
            let inv = 1.0 / self.sequence_length;
            for v in &mut afs {
                *v *= inv;
            }
        }
        if !polarised {
            // Match tskit convention: length n + 1 with folded counts in 0..=n/2 and trailing zeros.
            let mut folded = vec![0.0f64; n + 1];
            for (k, &v) in afs.iter().enumerate() {
                let fk = k.min(n - k);
                folded[fk] += v;
            }
            return Ok(folded);
        }
        Ok(afs)
    }

    /// Materialize biallelic sites into a compact haploid (`0`/`1`) or diploid (`0`/`1`/`2`)
    /// `DosageBlock` for direct handoff to all existing `allel-rs` estimators (`garud_h`, `xpehh`,
    /// `ld`, `pca`, `ibis`, `roh_mhmm`, `pc_relate`).
    ///
    /// - When `diploid` is `false`, returns one column per sample node (values `0` or `1`).
    /// - When `diploid` is `true`, pairs consecutive sample nodes `(2i, 2i+1)` into diploid
    ///   dosages (`0`, `1`, `2`). Requires an even number of sample nodes.
    pub fn load_dosages(&self, diploid: bool) -> Result<DosageBlock> {
        let ns = self.samples.len();
        if diploid && !ns.is_multiple_of(2) {
            return Err("diploid materialization requires an even number of sample nodes".into());
        }
        let n_out = if diploid { ns / 2 } else { ns };
        let n_nodes = self.num_nodes();
        let n_edges = self.num_edges();
        let n_sites = self.num_sites();

        let mut parent = vec![-1i32; n_nodes];
        let mut left_child = vec![-1i32; n_nodes];
        let mut right_sib = vec![-1i32; n_nodes];
        let mut left_sib = vec![-1i32; n_nodes];

        // Map sample node id -> sample index `0..ns`
        let mut node_to_sample = vec![u32::MAX; n_nodes];
        for (idx, &u) in self.samples.iter().enumerate() {
            node_to_sample[u] = idx as u32;
        }

        let mut positions = Vec::with_capacity(n_sites);
        let mut dosages = Vec::with_capacity(n_sites * n_out);
        let mut row_hap = vec![0i8; ns];
        let mut stack = Vec::with_capacity(64);
        let mut j_in = 0usize;
        let mut j_out = 0usize;
        let mut site_idx = 0usize;
        let mut t_left = 0.0f64;

        let link = |p: usize,
                    c: usize,
                    parent: &mut [i32],
                    left_child: &mut [i32],
                    left_sib: &mut [i32],
                    right_sib: &mut [i32]| {
            parent[c] = p as i32;
            let lc = left_child[p];
            right_sib[c] = lc;
            left_sib[c] = -1;
            if lc != -1 {
                left_sib[lc as usize] = c as i32;
            }
            left_child[p] = c as i32;
        };
        let unlink = |c: usize,
                      parent: &mut [i32],
                      left_child: &mut [i32],
                      left_sib: &mut [i32],
                      right_sib: &mut [i32]| {
            let p = parent[c] as usize;
            let ls = left_sib[c];
            let rs = right_sib[c];
            if ls == -1 {
                left_child[p] = rs;
            } else {
                right_sib[ls as usize] = rs;
            }
            if rs != -1 {
                left_sib[rs as usize] = ls;
            }
            parent[c] = -1;
            left_sib[c] = -1;
            right_sib[c] = -1;
        };

        while j_in < n_edges || j_out < n_edges || t_left < self.sequence_length {
            while j_out < n_edges
                && self.edge_right[self.edge_removal_order[j_out] as usize] == t_left
            {
                let e = self.edge_removal_order[j_out] as usize;
                j_out += 1;
                unlink(
                    self.edge_child[e] as usize,
                    &mut parent,
                    &mut left_child,
                    &mut left_sib,
                    &mut right_sib,
                );
            }
            while j_in < n_edges
                && self.edge_left[self.edge_insertion_order[j_in] as usize] == t_left
            {
                let e = self.edge_insertion_order[j_in] as usize;
                j_in += 1;
                link(
                    self.edge_parent[e] as usize,
                    self.edge_child[e] as usize,
                    &mut parent,
                    &mut left_child,
                    &mut left_sib,
                    &mut right_sib,
                );
            }
            let next_out = if j_out < n_edges {
                self.edge_right[self.edge_removal_order[j_out] as usize]
            } else {
                self.sequence_length
            };
            let next_in = if j_in < n_edges {
                self.edge_left[self.edge_insertion_order[j_in] as usize]
            } else {
                self.sequence_length
            };
            let t_right = next_out.min(next_in).min(self.sequence_length);
            if t_right <= t_left {
                if t_left >= self.sequence_length {
                    break;
                }
                continue;
            }
            while site_idx < n_sites && self.site_position[site_idx] < t_right {
                let m_start = self.site_mut_offset[site_idx];
                let m_end = self.site_mut_offset[site_idx + 1];
                if m_end > m_start {
                    // Check if site is strictly biallelic (max 1 distinct derived state != ancestral)
                    let anc = self.site_ancestral_bytes(site_idx);
                    let mut alt: Option<&[u8]> = None;
                    let mut biallelic = true;
                    for mid in m_start..m_end {
                        let der = self.mutation_derived_bytes(mid);
                        if der != anc {
                            match alt {
                                None => alt = Some(der),
                                Some(a) if a == der => {}
                                Some(_) => {
                                    biallelic = false;
                                    break;
                                }
                            }
                        }
                    }
                    if biallelic && alt.is_some() {
                        row_hap.fill(0);
                        for mid in m_start..m_end {
                            let val = i8::from(self.mutation_derived_bytes(mid) != anc);
                            stack.clear();
                            stack.push(self.mutation_node[mid] as usize);
                            while let Some(u) = stack.pop() {
                                let si = node_to_sample[u];
                                if si != u32::MAX {
                                    row_hap[si as usize] = val;
                                }
                                let mut ch = left_child[u];
                                while ch != -1 {
                                    stack.push(ch as usize);
                                    ch = right_sib[ch as usize];
                                }
                            }
                        }
                        positions.push(self.site_position[site_idx] as u64);
                        if diploid {
                            for pair in row_hap.as_chunks::<2>().0 {
                                dosages.push(pair[0] + pair[1]);
                            }
                        } else {
                            dosages.extend_from_slice(&row_hap);
                        }
                    }
                }
                site_idx += 1;
            }
            t_left = t_right;
        }
        let sample_ids: Vec<String> = (0..n_out).map(|i| format!("S{i}")).collect();
        let n_variants = positions.len();
        Ok(DosageBlock {
            sample_ids,
            positions,
            n_variants,
            n_samples: n_out,
            dosages,
        })
    }

    /// Directly emit `Vec<Counts>` for every site (up to 4 alleles) without materializing
    /// a sample × site genotype matrix.
    pub fn site_counts(&self, sample_set: &[usize]) -> Result<Vec<Counts>> {
        let n = sample_set.len() as u64;
        let n_nodes = self.num_nodes();
        let n_edges = self.num_edges();
        let n_sites = self.num_sites();
        let mut weights = vec![0u64; n_nodes];
        for &u in sample_set {
            if u >= n_nodes {
                return Err(format!("sample node {u} out of bounds").into());
            }
            weights[u] += 1;
        }
        let mut parent = vec![-1i32; n_nodes];
        let mut out = Vec::with_capacity(n_sites);
        let mut j_in = 0usize;
        let mut j_out = 0usize;
        let mut site_idx = 0usize;
        let mut t_left = 0.0f64;

        while j_in < n_edges || j_out < n_edges || t_left < self.sequence_length {
            while j_out < n_edges
                && self.edge_right[self.edge_removal_order[j_out] as usize] == t_left
            {
                let e = self.edge_removal_order[j_out] as usize;
                j_out += 1;
                let p = self.edge_parent[e] as usize;
                let c = self.edge_child[e] as usize;
                let mut cur = p as i32;
                while cur != -1 {
                    let u = cur as usize;
                    weights[u] -= weights[c];
                    cur = parent[u];
                }
                parent[c] = -1;
            }
            while j_in < n_edges
                && self.edge_left[self.edge_insertion_order[j_in] as usize] == t_left
            {
                let e = self.edge_insertion_order[j_in] as usize;
                j_in += 1;
                let p = self.edge_parent[e] as usize;
                let c = self.edge_child[e] as usize;
                parent[c] = p as i32;
                let mut cur = p as i32;
                while cur != -1 {
                    let u = cur as usize;
                    weights[u] += weights[c];
                    cur = parent[u];
                }
            }
            let next_out = if j_out < n_edges {
                self.edge_right[self.edge_removal_order[j_out] as usize]
            } else {
                self.sequence_length
            };
            let next_in = if j_in < n_edges {
                self.edge_left[self.edge_insertion_order[j_in] as usize]
            } else {
                self.sequence_length
            };
            let t_right = next_out.min(next_in).min(self.sequence_length);
            if t_right <= t_left {
                if t_left >= self.sequence_length {
                    break;
                }
                continue;
            }
            while site_idx < n_sites && self.site_position[site_idx] < t_right {
                let m_start = self.site_mut_offset[site_idx];
                let m_end = self.site_mut_offset[site_idx + 1];
                let mut alleles = [0u64; 4];
                if m_end == m_start {
                    alleles[0] = n;
                } else if m_end == m_start + 1 {
                    let der_c = weights[self.mutation_node[m_start] as usize];
                    if self.site_ancestral_bytes(site_idx) != self.mutation_derived_bytes(m_start) {
                        alleles[0] = n - der_c;
                        alleles[1] = der_c;
                    } else {
                        alleles[0] = n;
                    }
                } else {
                    let m_count = m_end - m_start;
                    let mut ab: Vec<&[u8]> = vec![self.site_ancestral_bytes(site_idx)];
                    let mut ac: Vec<u64> = vec![n];
                    let mut ai: Vec<usize> = Vec::with_capacity(m_count);
                    let mut wm = vec![0u64; m_count];
                    for lm in 0..m_count {
                        let mid = m_start + lm;
                        let u = self.mutation_node[mid] as usize;
                        let der = self.mutation_derived_bytes(mid);
                        let id = match ab.iter().position(|&b| b == der) {
                            Some(i) => i,
                            None => {
                                let i = ab.len();
                                ab.push(der);
                                ac.push(0);
                                i
                            }
                        };
                        ai.push(id);
                        let wu = weights[u];
                        wm[lm] = wu;
                        ac[id] += wu;
                        let mp = self.mutation_parent[mid];
                        let pid = if mp == -1 {
                            0
                        } else {
                            let plm = (mp as usize) - m_start;
                            wm[plm] -= wu;
                            ai[plm]
                        };
                        ac[pid] -= wu;
                    }
                    let take = ac.len().min(4);
                    alleles[..take].copy_from_slice(&ac[..take]);
                }
                out.push(Counts {
                    alleles,
                    complete: n,
                    incomplete: 0,
                });
                site_idx += 1;
            }
            t_left = t_right;
        }
        Ok(out)
    }
}
