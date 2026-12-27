//! Streaming single-pass QC, multi-population allele counting, and dosage loading
//! directly over local VCF Zarr stores.
pub use crate::io::{DosageBlock, QcSummary, RegionQuery, SampleQc};
use crate::io::{QcAccumulator, resolve_population_map, resolve_sample_indices};
use crate::{
    Counts, Region, Result,
    vcz::{
        Block, Dataset, Filter, Options, Plan, Query, chunk, decode_blosc, grid_shape, gt_chunk,
    },
};
use zarrs::array::data_type;

#[inline]
fn decode_gt_tile(ds: &Dataset, k: u64, j: usize, b: &mut Block) -> Result<()> {
    let key = [k, j as u64, 0];
    let wide = *ds.gt.data_type() == data_type::int16();
    if ds.direct_blosc {
        b.data.resize(ds.tile_len, 0);
        if ds.store.read_into(&ds.gt.chunk_key(&key), &mut b.src)? {
            decode_blosc(&b.src, &mut b.data)?;
        } else {
            b.data.fill(ds.fill);
        }
    } else if wide {
        let v: Vec<i16> = gt_chunk(ds, &key)?;
        b.data.clear();
        b.data
            .extend(v.into_iter().map(|x| i8::try_from(x).unwrap_or(i8::MIN)));
    } else {
        b.data = gt_chunk(ds, &key)?;
    }
    if b.data.len() != ds.tile_len {
        return Err("invalid genotype tile length".into());
    }
    Ok(())
}

/// Visit each non-empty genotype tile `(j, members)` for variant block `k`.
///
/// On remote stores with >= 2 active tiles, double-buffers `decode_gt_tile` on a
/// scoped background thread so fetching/decoding tile `j + 1` overlaps with reducing
/// tile `j`. On local stores or single-tile reads, runs serially with zero overhead.
fn for_each_gt_tile<'a, T>(
    ds: &Dataset,
    k: u64,
    tile_members: &'a [Vec<T>],
    b: &mut Block,
    mut on_tile: impl FnMut(&'a [T], &[i8]) -> Result<()>,
) -> Result<()> {
    let active: Vec<(usize, &'a [T])> = tile_members
        .iter()
        .enumerate()
        .filter(|(_, m)| !m.is_empty())
        .map(|(j, m)| (j, m.as_slice()))
        .collect();
    if active.is_empty() {
        return Ok(());
    }
    if active.len() == 1 || !ds.store.is_remote() {
        for (j, members) in active {
            decode_gt_tile(ds, k, j, b)?;
            on_tile(members, &b.data)?;
        }
        return Ok(());
    }

    let mut spare = Block::default();
    let (first_j, first_members) = active[0];
    decode_gt_tile(ds, k, first_j, b)?;
    let mut cur_members = first_members;
    let mut cur_buf = std::mem::take(&mut b.data);
    let mut cur_src = std::mem::take(&mut b.src);

    for &(next_j, next_members) in &active[1..] {
        let mut next_block = std::mem::take(&mut spare);
        let (fetch_res, work_res) = std::thread::scope(|scope| {
            let fetch = scope.spawn(|| {
                let res = decode_gt_tile(ds, k, next_j, &mut next_block);
                (res, next_block)
            });
            let work = on_tile(cur_members, &cur_buf);
            (
                fetch.join().expect("gt tile prefetch thread panicked"),
                work,
            )
        });
        let (fetch_err, filled_block) = fetch_res;
        work_res?;
        fetch_err?;
        spare.data = cur_buf;
        spare.src = cur_src;
        cur_members = next_members;
        cur_buf = filled_block.data;
        cur_src = filled_block.src;
    }

    let final_res = on_tile(cur_members, &cur_buf);
    b.data = cur_buf;
    b.src = cur_src;
    final_res
}

fn read_allele_pair_bytes(
    ds: &Dataset,
    k: u64,
    rows: &[usize],
    b: &mut Block,
) -> Result<Vec<(u8, u8)>> {
    let width = ds.alleles.shape()[1] as usize;
    let mut out = Vec::with_capacity(rows.len());
    if ds.allele_direct
        && super::read_blosc_bytes(&ds.store, &ds.alleles, &[k, 0], 1, None, 64 << 20, b)?
    {
        let raw = &b.raw;
        if raw.len() < 4 {
            return Err("truncated allele chunk".into());
        }
        let mut cursor = 4usize;
        let mut row_idx = 0usize;
        for &target in rows {
            while row_idx < target {
                for _ in 0..width {
                    let lb = raw
                        .get(cursor..cursor + 4)
                        .ok_or("invalid allele offsets")?;
                    let len = u32::from_le_bytes(lb.try_into().unwrap()) as usize;
                    cursor = cursor
                        .checked_add(4)
                        .and_then(|c| c.checked_add(len))
                        .filter(|&e| e <= raw.len())
                        .ok_or("invalid allele offsets")?;
                }
                row_idx += 1;
            }
            let mut ref_b = 0u8;
            let mut alt_b = 0u8;
            for j in 0..width {
                let lb = raw
                    .get(cursor..cursor + 4)
                    .ok_or("invalid allele offsets")?;
                let len = u32::from_le_bytes(lb.try_into().unwrap()) as usize;
                let start = cursor + 4;
                let end = start
                    .checked_add(len)
                    .filter(|&e| e <= raw.len())
                    .ok_or("invalid allele offsets")?;
                if j == 0 && len > 0 {
                    ref_b = raw[start];
                } else if j == 1 && len > 0 {
                    alt_b = raw[start];
                }
                cursor = end;
            }
            out.push((ref_b, alt_b));
            row_idx += 1;
        }
        return Ok(out);
    }
    let zarrs::array::ArrayBytes::Variable(values) = chunk(&ds.alleles, &[k, 0])? else {
        return Err("expected variable length alleles".into());
    };
    let offsets = values.offsets();
    for &r in rows {
        let p0 = offsets[r * width]..offsets[r * width + 1];
        let ref_b = values
            .bytes()
            .get(p0)
            .and_then(|s| s.first().copied())
            .unwrap_or(0);
        let alt_b = if width >= 2 {
            let p1 = offsets[r * width + 1]..offsets[r * width + 2];
            values
                .bytes()
                .get(p1)
                .and_then(|s| s.first().copied())
                .unwrap_or(0)
        } else {
            0
        };
        out.push((ref_b, alt_b));
    }
    Ok(out)
}

impl Dataset {
    /// Single-pass sample and variant QC scan over a VCF Zarr region (sgkit-style).
    pub fn qc_scan(&self, q: &RegionQuery<'_>, options: Options<'_>) -> Result<QcSummary> {
        options.callable.validate()?;
        if q.region.start == 0 || q.region.end < q.region.start {
            return Err("invalid region".into());
        }
        if matches!(q.filter, Filter::Pass) && (self.filters.is_none() || self.pass.is_none()) {
            return Err("PASS selection requires filter_id with PASS and variant_filter".into());
        }
        let cid = self
            .contigs
            .iter()
            .position(|s| s == q.contig)
            .ok_or("unknown contig")? as i64;
        let selected = resolve_sample_indices(&self.samples, q.samples)?;
        let n_sel = selected.len();
        let sample_ids: Vec<String> = selected.iter().map(|&i| self.samples[i].clone()).collect();
        let _ = n_sel;
        let n_sample_tiles = self.samples.len().div_ceil(self.cols);
        let mut tile_members: Vec<Vec<(usize, usize)>> = vec![vec![]; n_sample_tiles];
        for (out_idx, &store_idx) in selected.iter().enumerate() {
            tile_members[store_idx / self.cols].push((store_idx % self.cols, out_idx));
        }

        let chunks = (self.gt.shape()[0] as usize).div_ceil(self.rows);
        let index = self
            .index
            .as_ref()
            .filter(|_| options.use_index && chunks > 0);
        if let Some(a) = index
            && (a.shape().len() != 2 || a.shape()[1] != 6 || grid_shape(a)?[1] != 6)
        {
            return Err("expected a six-column region index".into());
        }
        let dummy_ids: [&str; 0] = [];
        let dummy_q = Query {
            contig: q.contig,
            region: q.region,
            populations: [&dummy_ids, &dummy_ids],
            filter: q.filter,
        };
        let plan = Plan {
            sparse: vec![],
            ds: self,
            q: &dummy_q,
            cid,
            tiles: vec![],
            callable: options.callable,
        };

        let mut acc = QcAccumulator::new(sample_ids);
        let mut excluded = 0usize;
        let mut masked = 0usize;
        let mut genotype_chunks = 0usize;

        let mut b = Block::default();
        let mut idx_metrics = super::Metrics::default();
        let mut prev_pos = 0u64;
        let mut prev_bound = 0u64;

        plan.candidates(index, chunks, &mut idx_metrics, |k| {
            b.sites.clear();
            b.bounds = None;
            b.metrics = super::Metrics::default();
            plan.select(k, &mut b)?;
            excluded += b.metrics.excluded;
            masked += b.metrics.masked;
            if let Some((first, last)) = b.bounds {
                if first < prev_bound {
                    return Err("unsorted positions across variant chunks".into());
                }
                prev_bound = last;
            }
            if b.sites.is_empty() {
                return Ok(());
            }
            let n_block_sites = b.sites.len();
            let row_indices: Vec<usize> = b.sites.iter().map(|s| s.row).collect();
            let base_pairs = read_allele_pair_bytes(self, k, &row_indices, &mut b)?;
            let mut site_called = vec![0u64; n_block_sites];
            let mut site_het = vec![0u64; n_block_sites];
            let mut site_hr = vec![0u64; n_block_sites];
            let mut site_ha = vec![0u64; n_block_sites];
            let mut site_ac = vec![[0u64; 4]; n_block_sites];
            let wide = *self.gt.data_type() == data_type::int16();

            let sites_slice = std::mem::take(&mut b.sites);
            let tile_res = for_each_gt_tile(self, k, &tile_members, &mut b, |members, data| {
                genotype_chunks += 1;
                for (si, s) in sites_slice.iter().enumerate() {
                    let row_off = s.row * self.cols * self.ploidy;
                    for &(col, out_s) in members {
                        let call =
                            &data[row_off + col * self.ploidy..row_off + (col + 1) * self.ploidy];
                        if wide && call.contains(&i8::MIN) {
                            return Err("allele index exceeds SNP representation".into());
                        }
                        let mut first = None;
                        let mut het = false;
                        let mut missing = false;
                        let mut padded = false;
                        for &a in call {
                            match a {
                                -2 => padded = true,
                                _ if padded => return Err("non-trailing padding".into()),
                                -1 => missing = true,
                                x if (x as usize) < s.alleles => {
                                    site_ac[si][x as usize] += 1;
                                    match first {
                                        None => first = Some(x),
                                        Some(f) if f != x => het = true,
                                        Some(_) => {}
                                    }
                                }
                                _ => return Err("invalid allele index".into()),
                            }
                        }
                        if missing || first.is_none() {
                            acc.samples.n_missing[out_s] += 1;
                        } else {
                            acc.samples.n_called[out_s] += 1;
                            site_called[si] += 1;
                            if het {
                                acc.samples.n_het[out_s] += 1;
                                site_het[si] += 1;
                            } else if first == Some(0) {
                                acc.samples.n_hom_ref[out_s] += 1;
                                site_hr[si] += 1;
                            } else {
                                acc.samples.n_hom_alt[out_s] += 1;
                                site_ha[si] += 1;
                            }
                        }
                    }
                }
                Ok(())
            });
            b.sites = sites_slice;
            tile_res?;

            for (si, s) in b.sites.iter().enumerate() {
                if s.pos <= prev_pos {
                    return Err("duplicate or unordered retained positions".into());
                }
                prev_pos = s.pos;
                let (rb, ab) = base_pairs[si];
                acc.push_site(
                    s.pos,
                    s.alleles,
                    rb,
                    ab,
                    site_ac[si],
                    site_called[si],
                    site_het[si],
                    site_hr[si],
                    site_ha[si],
                );
            }
            Ok(())
        })?;

        acc.finish(
            q.region.start,
            q.region.end,
            options.callable,
            excluded,
            masked,
            genotype_chunks,
        )
    }

    /// Stream per-site allele counts for `K >= 2` disjoint populations in a single pass.
    /// Useful for PBS (`K = 3`), Patterson `f3` (`K = 3`), Patterson `D` (`K = 4`), and `pairwise_dxy`.
    pub fn multi_pop_counts(
        &self,
        contig: &str,
        region: Region,
        populations: &[&[&str]],
        filter: Filter,
        options: Options<'_>,
        mut emit: impl FnMut(u64, &[Counts]),
    ) -> Result<usize> {
        options.callable.validate()?;
        if populations.len() < 2 {
            return Err("multi_pop_counts requires at least two populations".into());
        }
        if region.start == 0 || region.end < region.start {
            return Err("invalid region".into());
        }
        if matches!(filter, Filter::Pass) && (self.filters.is_none() || self.pass.is_none()) {
            return Err("PASS selection requires filter_id with PASS and variant_filter".into());
        }
        let cid = self
            .contigs
            .iter()
            .position(|s| s == contig)
            .ok_or("unknown contig")? as i64;
        let pop_map = resolve_population_map(&self.samples, populations)?;
        let n_pops = populations.len();
        let n_sample_tiles = self.samples.len().div_ceil(self.cols);
        let mut tile_members: Vec<Vec<(usize, usize)>> = vec![vec![]; n_sample_tiles];
        for (idx, &p_idx) in pop_map.iter().enumerate() {
            if p_idx != usize::MAX {
                tile_members[idx / self.cols].push((idx % self.cols, p_idx));
            }
        }
        let chunks = (self.gt.shape()[0] as usize).div_ceil(self.rows);
        let index = self
            .index
            .as_ref()
            .filter(|_| options.use_index && chunks > 0);
        let dummy_ids: [&str; 0] = [];
        let dummy_q = Query {
            contig,
            region,
            populations: [&dummy_ids, &dummy_ids],
            filter,
        };
        let plan = Plan {
            sparse: vec![],
            ds: self,
            q: &dummy_q,
            cid,
            tiles: vec![],
            callable: options.callable,
        };
        let mut b = Block::default();
        let mut idx_metrics = super::Metrics::default();
        let mut emitted = 0usize;
        let mut prev_pos = 0u64;
        let mut prev_bound = 0u64;
        let wide = *self.gt.data_type() == data_type::int16();

        plan.candidates(index, chunks, &mut idx_metrics, |k| {
            b.sites.clear();
            b.bounds = None;
            b.metrics = super::Metrics::default();
            plan.select(k, &mut b)?;
            if let Some((first, last)) = b.bounds {
                if first < prev_bound {
                    return Err("unsorted positions across variant chunks".into());
                }
                prev_bound = last;
            }
            if b.sites.is_empty() {
                return Ok(());
            }
            let mut site_counts = vec![Counts::default(); b.sites.len() * n_pops];
            let sites_slice = std::mem::take(&mut b.sites);
            let tile_res = for_each_gt_tile(self, k, &tile_members, &mut b, |members, data| {
                for (si, s) in sites_slice.iter().enumerate() {
                    let row_off = s.row * self.cols * self.ploidy;
                    for &(col, pop_idx) in members {
                        let call =
                            &data[row_off + col * self.ploidy..row_off + (col + 1) * self.ploidy];
                        if wide && call.contains(&i8::MIN) {
                            return Err("allele index exceeds SNP representation".into());
                        }
                        site_counts[si * n_pops + pop_idx].add(call, self.ploidy, s.alleles)?;
                    }
                }
                Ok(())
            });
            b.sites = sites_slice;
            tile_res?;
            for (si, s) in b.sites.iter().enumerate() {
                if s.pos <= prev_pos {
                    return Err("duplicate or unordered retained positions".into());
                }
                prev_pos = s.pos;
                emit(s.pos, &site_counts[si * n_pops..(si + 1) * n_pops]);
                emitted += 1;
            }
            Ok(())
        })?;
        Ok(emitted)
    }

    /// Stream and decode diploid biallelic dosages (`0, 1, 2`, `-1` missing) for a region
    /// so callers can feed directly into `pca`, `ibis::find_ibd`, `king_kinship`, or `ld`.
    pub fn load_dosages(&self, q: &RegionQuery<'_>, options: Options<'_>) -> Result<DosageBlock> {
        options.callable.validate()?;
        if q.region.start == 0 || q.region.end < q.region.start {
            return Err("invalid region".into());
        }
        if self.ploidy != 2 {
            return Err("load_dosages requires diploid stores (ploidy == 2)".into());
        }
        if matches!(q.filter, Filter::Pass) && (self.filters.is_none() || self.pass.is_none()) {
            return Err("PASS selection requires filter_id with PASS and variant_filter".into());
        }
        let cid = self
            .contigs
            .iter()
            .position(|s| s == q.contig)
            .ok_or("unknown contig")? as i64;
        let selected = resolve_sample_indices(&self.samples, q.samples)?;
        let n_sel = selected.len();
        let sample_ids: Vec<String> = selected.iter().map(|&i| self.samples[i].clone()).collect();
        let _ = n_sel;
        let n_sample_tiles = self.samples.len().div_ceil(self.cols);
        let mut tile_members: Vec<Vec<(usize, usize)>> = vec![vec![]; n_sample_tiles];
        for (out_idx, &store_idx) in selected.iter().enumerate() {
            tile_members[store_idx / self.cols].push((store_idx % self.cols, out_idx));
        }

        let chunks = (self.gt.shape()[0] as usize).div_ceil(self.rows);
        let index = self
            .index
            .as_ref()
            .filter(|_| options.use_index && chunks > 0);
        let dummy_ids: [&str; 0] = [];
        let dummy_q = Query {
            contig: q.contig,
            region: q.region,
            populations: [&dummy_ids, &dummy_ids],
            filter: q.filter,
        };
        let plan = Plan {
            sparse: vec![],
            ds: self,
            q: &dummy_q,
            cid,
            tiles: vec![],
            callable: options.callable,
        };
        let mut b = Block::default();
        let mut idx_metrics = super::Metrics::default();
        let mut positions = Vec::new();
        let mut dosages = Vec::new();
        let mut prev_pos = 0u64;
        let mut prev_bound = 0u64;
        let wide = *self.gt.data_type() == data_type::int16();

        plan.candidates(index, chunks, &mut idx_metrics, |k| {
            b.sites.clear();
            b.bounds = None;
            b.metrics = super::Metrics::default();
            plan.select(k, &mut b)?;
            if let Some((first, last)) = b.bounds {
                if first < prev_bound {
                    return Err("unsorted positions across variant chunks".into());
                }
                prev_bound = last;
            }
            if b.sites.is_empty() {
                return Ok(());
            }
            let base_row = positions.len();
            dosages.resize((base_row + b.sites.len()) * n_sel, -1);
            let sites_slice = std::mem::take(&mut b.sites);
            let tile_res = for_each_gt_tile(self, k, &tile_members, &mut b, |members, data| {
                for (si, s) in sites_slice.iter().enumerate() {
                    let row_off = s.row * self.cols * 2;
                    let dst_off = (base_row + si) * n_sel;
                    for &(col, out_s) in members {
                        let a = data[row_off + col * 2];
                        let c = data[row_off + col * 2 + 1];
                        if wide && (a == i8::MIN || c == i8::MIN) {
                            return Err("allele index exceeds SNP representation".into());
                        }
                        if a >= 0 && c >= 0 && a <= 1 && c <= 1 {
                            dosages[dst_off + out_s] = a + c;
                        } else {
                            dosages[dst_off + out_s] = -1;
                        }
                    }
                }
                Ok(())
            });
            b.sites = sites_slice;
            tile_res?;
            for s in &b.sites {
                if s.pos <= prev_pos {
                    return Err("duplicate or unordered retained positions".into());
                }
                prev_pos = s.pos;
                positions.push(s.pos);
            }
            Ok(())
        })?;

        let n_variants = positions.len();
        Ok(DosageBlock {
            sample_ids,
            positions,
            n_variants,
            n_samples: n_sel,
            dosages,
        })
    }
}
