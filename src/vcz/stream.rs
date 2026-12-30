//! Streaming single-pass QC, multi-population allele counting, and dosage loading
//! directly over local VCF Zarr stores.
pub use crate::io::{DosageBlock, QcSummary, RegionQuery, SampleQc};
use crate::io::{QcAccumulator, resolve_population_map, resolve_sample_indices};
use crate::{
    Counts, Region, Result,
    vcz::{Block, Dataset, Filter, Options, Plan, Query, decode_blosc, grid_shape, gt_chunk},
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

impl Dataset {
    fn visit_selected_blocks(
        &self,
        contig: &str,
        region: Region,
        filter: Filter,
        options: Options<'_>,
        mut visit: impl FnMut(u64, &[super::Site], &mut Block) -> Result<()>,
    ) -> Result<super::Metrics> {
        options.callable.validate()?;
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
        let mut totals = super::Metrics::default();
        let mut excluded = 0usize;
        let mut masked = 0usize;
        let mut prev_pos = 0u64;
        let mut prev_bound = 0u64;

        plan.candidates(index, chunks, &mut totals, |k| {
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
            for s in &b.sites {
                if s.pos <= prev_pos {
                    return Err("duplicate or unordered retained positions".into());
                }
                prev_pos = s.pos;
            }
            let sites_slice = std::mem::take(&mut b.sites);
            let res = visit(k, &sites_slice, &mut b);
            b.sites = sites_slice;
            res
        })?;
        totals.excluded = excluded;
        totals.masked = masked;
        Ok(totals)
    }

    fn sample_tile_members(&self, selected: &[usize]) -> Vec<Vec<(usize, usize)>> {
        let n_sample_tiles = self.samples.len().div_ceil(self.cols);
        let mut tile_members: Vec<Vec<(usize, usize)>> = vec![vec![]; n_sample_tiles];
        for (out_idx, &store_idx) in selected.iter().enumerate() {
            tile_members[store_idx / self.cols].push((store_idx % self.cols, out_idx));
        }
        tile_members
    }

    /// Single-pass sample and variant QC scan over a VCF Zarr region (sgkit-style).
    pub fn qc_scan(&self, q: &RegionQuery<'_>, options: Options<'_>) -> Result<QcSummary> {
        let selected = resolve_sample_indices(&self.samples, q.samples)?;
        let sample_ids: Vec<String> = selected.iter().map(|&i| self.samples[i].clone()).collect();
        let tile_members = self.sample_tile_members(&selected);
        let mut acc = QcAccumulator::new(sample_ids);
        let mut site_qcs = Vec::new();
        let mut genotype_chunks = 0usize;
        let wide = *self.gt.data_type() == data_type::int16();

        let totals =
            self.visit_selected_blocks(q.contig, q.region, q.filter, options, |k, sites, b| {
                site_qcs.clear();
                site_qcs.resize(sites.len(), crate::io::SiteQc::default());
                for_each_gt_tile(self, k, &tile_members, b, |members, data| {
                    genotype_chunks += 1;
                    for (si, s) in sites.iter().enumerate() {
                        let row_off = s.row * self.cols * self.ploidy;
                        for &(col, out_s) in members {
                            let call = &data
                                [row_off + col * self.ploidy..row_off + (col + 1) * self.ploidy];
                            if wide && call.contains(&i8::MIN) {
                                return Err("allele index exceeds SNP representation".into());
                            }
                            site_qcs[si].observe::<true>(
                                call,
                                s.alleles,
                                &mut acc.samples,
                                out_s,
                            )?;
                        }
                    }
                    Ok(())
                })?;
                for (si, s) in sites.iter().enumerate() {
                    acc.push_qc_site(s.pos, s.alleles, s.ref_b, s.alt_b, site_qcs[si]);
                }
                Ok(())
            })?;

        acc.finish(
            q.region.start,
            q.region.end,
            options.callable,
            totals.excluded,
            totals.masked,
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
        if populations.len() < 2 {
            return Err("multi_pop_counts requires at least two populations".into());
        }
        let pop_map = resolve_population_map(&self.samples, populations)?;
        let n_pops = populations.len();
        let n_sample_tiles = self.samples.len().div_ceil(self.cols);
        let mut tile_members: Vec<Vec<(usize, usize)>> = vec![vec![]; n_sample_tiles];
        for (idx, &p_idx) in pop_map.iter().enumerate() {
            if p_idx != usize::MAX {
                tile_members[idx / self.cols].push((idx % self.cols, p_idx));
            }
        }
        let mut emitted = 0usize;
        let wide = *self.gt.data_type() == data_type::int16();

        self.visit_selected_blocks(contig, region, filter, options, |k, sites, b| {
            let mut site_counts = vec![Counts::default(); sites.len() * n_pops];
            for_each_gt_tile(self, k, &tile_members, b, |members, data| {
                for (si, s) in sites.iter().enumerate() {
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
            })?;
            for (si, s) in sites.iter().enumerate() {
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
        if self.ploidy != 2 {
            return Err("load_dosages requires diploid stores (ploidy == 2)".into());
        }
        let selected = resolve_sample_indices(&self.samples, q.samples)?;
        let n_sel = selected.len();
        let sample_ids: Vec<String> = selected.iter().map(|&i| self.samples[i].clone()).collect();
        let tile_members = self.sample_tile_members(&selected);
        let mut positions = Vec::new();
        let mut dosages = Vec::new();
        let wide = *self.gt.data_type() == data_type::int16();

        self.visit_selected_blocks(q.contig, q.region, q.filter, options, |k, sites, b| {
            let base_row = positions.len();
            dosages.resize((base_row + sites.len()) * n_sel, -1);
            for_each_gt_tile(self, k, &tile_members, b, |members, data| {
                for (si, s) in sites.iter().enumerate() {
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
            })?;
            positions.extend(sites.iter().map(|s| s.pos));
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
