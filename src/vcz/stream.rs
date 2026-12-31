//! Streaming single-pass QC, multi-population allele counting, and dosage loading
//! directly over local VCF Zarr stores.
pub use crate::io::{DosageBlock, QcSummary, RegionQuery, SampleQc};
use crate::io::{QcAccumulator, SiteQc, resolve_population_map, resolve_sample_indices};
use crate::{
    Counts, Region, Result,
    vcz::{Block, Dataset, Filter, Options, Plan, Query, decode_blosc, grid_shape, gt_chunk},
};
use zarrs::array::data_type;

// A negative result means "inspect the original pair" for QC and counts. Dosage
// loading itself maps *every* pair outside {0,1}² to -1, even for multiallelic sites.
#[inline]
fn dosage(a: i8, b: i8) -> i8 {
    if (a | b) as u8 <= 1 { a + b } else { -1 }
}

/// Decode a contiguous row and report whether every pair was complete and binary.
#[inline]
fn diploid_dosages(calls: &[i8], dst: &mut [i8]) -> bool {
    assert_eq!(calls.len(), 2 * dst.len());
    let (done, mut complete) = dosage_prefix(calls, dst);
    for (pair, out) in calls[2 * done..]
        .as_chunks::<2>()
        .0
        .iter()
        .zip(&mut dst[done..])
    {
        *out = dosage(pair[0], pair[1]);
        complete &= *out >= 0;
    }
    complete
}

#[inline]
fn dosage_prefix(calls: &[i8], dst: &mut [i8]) -> (usize, bool) {
    #[cfg(target_arch = "aarch64")]
    if std::arch::is_aarch64_feature_detected!("neon") {
        // SAFETY: NEON availability was verified above.
        return unsafe { dosages_neon(calls, dst) };
    }
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 availability was verified above.
        return unsafe { dosages_avx2(calls, dst) };
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    let _ = (calls, dst);
    (0, true)
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn dosages_neon(calls: &[i8], dst: &mut [i8]) -> (usize, bool) {
    use std::arch::aarch64::*;
    let mut done = 0;
    let mut invalid = vdupq_n_u8(0);
    for (src, out) in calls
        .as_chunks::<32>()
        .0
        .iter()
        .zip(dst.as_chunks_mut::<16>().0)
    {
        // SAFETY: NEON is enabled and src holds exactly 16 interleaved pairs.
        let pair = unsafe { vld2q_u8(src.as_ptr().cast()) };
        let bad = vcgtq_u8(vorrq_u8(pair.0, pair.1), vdupq_n_u8(1));
        invalid = vorrq_u8(invalid, bad);
        let d = vorrq_u8(vaddq_u8(pair.0, pair.1), bad);
        // SAFETY: out has exactly 16 writable bytes.
        unsafe { vst1q_u8(out.as_mut_ptr().cast(), d) };
        done += 16;
    }
    (done, vmaxvq_u8(invalid) == 0)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dosages_avx2(calls: &[i8], dst: &mut [i8]) -> (usize, bool) {
    use std::arch::x86_64::*;
    let mut any = _mm256_setzero_si256();
    let mut done = 0;
    for (src, out) in calls
        .as_chunks::<64>()
        .0
        .iter()
        .zip(dst.as_chunks_mut::<32>().0)
    {
        // SAFETY: the two unaligned 32-byte loads cover exactly this 64-byte chunk.
        let (lo, hi) = unsafe {
            (
                _mm256_loadu_si256(src.as_ptr().cast()),
                _mm256_loadu_si256(src.as_ptr().add(32).cast()),
            )
        };
        // Each 16-bit lane is a pair. Any bit above either low bit rejects it.
        let pair_sum = |v| {
            let high = _mm256_and_si256(v, _mm256_set1_epi8(-2));
            let valid = _mm256_cmpeq_epi16(high, _mm256_setzero_si256());
            let sum = _mm256_maddubs_epi16(v, _mm256_set1_epi8(1));
            _mm256_blendv_epi8(_mm256_set1_epi8(-1), sum, valid)
        };
        let packed = _mm256_packs_epi16(pair_sum(lo), pair_sum(hi));
        any = _mm256_or_si256(any, packed);
        // Packing is local to each 128-bit half. Restore sample order.
        let d = _mm256_permute4x64_epi64::<0xd8>(packed);
        // SAFETY: out has exactly 32 writable bytes.
        unsafe { _mm256_storeu_si256(out.as_mut_ptr().cast(), d) };
        done += 32;
    }
    (done, _mm256_movemask_epi8(any) == 0)
}

// Members are in query order. Only slice a row when both input and output
// indices are consecutive, including for a partially filled last tile.
fn contiguous_samples(members: &[(usize, usize)]) -> bool {
    let (col, out) = members[0];
    members
        .iter()
        .enumerate()
        .all(|(i, &m)| m == (col + i, out + i))
}

// For clustered populations, reduce whole runs before updating Counts.
// For interleaved samples, keep the original branch-free scatter loop instead.
fn population_runs(members: &[(usize, usize)]) -> Vec<super::Run> {
    let mut runs = Vec::new();
    for group in members.chunk_by(|a, b| a.0 + 1 == b.0 && a.1 == b.1) {
        if runs.len() == members.len() / 8 {
            return Vec::new();
        }
        let (col, pop) = group[0];
        let start = col - members[0].0;
        runs.push(super::Run {
            start,
            end: start + group.len(),
            group: pop,
        });
    }
    runs
}

#[inline]
fn add_complete(c: &mut Counts, n: u64, alt: u64) {
    c.alleles[0] += 2 * n - alt;
    c.alleles[1] += alt;
    c.complete += n;
}

/// Only complete binary calls enter the byte counters. Exceptional pairs
/// retain SiteQc's partial allele counts, padding checks and effective ploidy.
fn qc_diploid_tile(
    data: &[i8],
    cols: usize,
    members: &[(usize, usize)],
    sites: &[super::Site],
    qcs: &mut [SiteQc],
    samples: &mut SampleQc,
) -> Result<()> {
    let (col, out) = members[0];
    let n = members.len();
    let mut doses = vec![0; n];
    let mut compact = vec![[0u8; 3]; n];
    // At most one increment per sample per site, so no byte can overflow.
    for (batch, counts) in sites.chunks(255).zip(qcs.chunks_mut(255)) {
        compact.fill([0; 3]);
        for (s, qc) in batch.iter().zip(counts) {
            let start = 2 * (s.row * cols + col);
            let calls = &data[start..start + 2 * n];
            if s.alleles != 2 {
                for (i, pair) in calls.as_chunks::<2>().0.iter().enumerate() {
                    qc.observe::<true>(pair, s.alleles, samples, out + i)?;
                }
                continue;
            }
            if !diploid_dosages(calls, &mut doses) {
                for (i, &d) in doses.iter().enumerate() {
                    if d < 0 {
                        qc.observe::<true>(&calls[2 * i..2 * i + 2], 2, samples, out + i)?;
                    }
                }
            }
            let (mut hr, mut het, mut ha) = (0u64, 0u64, 0u64);
            for (&d, c) in doses.iter().zip(&mut compact) {
                let r = u8::from(d == 0);
                let h = u8::from(d == 1);
                let a = u8::from(d == 2);
                c[0] += r;
                c[1] += h;
                c[2] += a;
                hr += u64::from(r);
                het += u64::from(h);
                ha += u64::from(a);
            }
            qc.called += hr + het + ha;
            qc.hom_ref += hr;
            qc.het += het;
            qc.hom_alt += ha;
            qc.ac[0] += 2 * hr + het;
            qc.ac[1] += 2 * ha + het;
        }
        for (i, &[hr, het, ha]) in compact.iter().enumerate() {
            let j = out + i;
            samples.n_called[j] += u64::from(hr + het + ha);
            samples.n_hom_ref[j] += u64::from(hr);
            samples.n_het[j] += u64::from(het);
            samples.n_hom_alt[j] += u64::from(ha);
        }
    }
    Ok(())
}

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
                site_qcs.resize(sites.len(), SiteQc::default());
                for_each_gt_tile(self, k, &tile_members, b, |members, data| {
                    genotype_chunks += 1;
                    if !wide && self.ploidy == 2 && contiguous_samples(members) {
                        return qc_diploid_tile(
                            data,
                            self.cols,
                            members,
                            sites,
                            &mut site_qcs,
                            &mut acc.samples,
                        );
                    }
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
                // Population members are sorted in store order. Decode the span
                // once even for interleaved groups, but skip sparse selections.
                let first = members[0].0;
                let span = members.last().unwrap().0 + 1 - first;
                let dense = !wide && self.ploidy == 2 && span <= 2 * members.len();
                let mut doses = vec![0; if dense { span } else { 0 }];
                let runs = if dense {
                    population_runs(members)
                } else {
                    Vec::new()
                };
                for (s, counts) in sites.iter().zip(site_counts.chunks_exact_mut(n_pops)) {
                    let row_off = s.row * self.cols * self.ploidy;
                    if dense && s.alleles == 2 {
                        let start = row_off + 2 * first;
                        if diploid_dosages(&data[start..start + 2 * span], &mut doses) {
                            if runs.is_empty() {
                                for &(col, pop) in members {
                                    add_complete(&mut counts[pop], 1, doses[col - first] as u64);
                                }
                            } else {
                                for run in &runs {
                                    let group = &doses[run.start..run.end];
                                    let alt = group.iter().map(|&d| d as u64).sum();
                                    add_complete(&mut counts[run.group], group.len() as u64, alt);
                                }
                            }
                            continue;
                        }
                    }
                    for &(col, pop_idx) in members {
                        let call =
                            &data[row_off + col * self.ploidy..row_off + (col + 1) * self.ploidy];
                        if wide && call.contains(&i8::MIN) {
                            return Err("allele index exceeds SNP representation".into());
                        }
                        counts[pop_idx].add(call, self.ploidy, s.alleles)?;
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
                let dense = !wide && contiguous_samples(members);
                for (si, s) in sites.iter().enumerate() {
                    let row_off = s.row * self.cols * 2;
                    let dst_off = (base_row + si) * n_sel;
                    if dense {
                        let src = row_off + 2 * members[0].0;
                        let dst = dst_off + members[0].1;
                        diploid_dosages(
                            &data[src..src + 2 * members.len()],
                            &mut dosages[dst..dst + members.len()],
                        );
                        continue;
                    }
                    for &(col, out_s) in members {
                        let a = data[row_off + col * 2];
                        let c = data[row_off + col * 2 + 1];
                        if wide && (a == i8::MIN || c == i8::MIN) {
                            return Err("allele index exceeds SNP representation".into());
                        }
                        dosages[dst_off + out_s] = dosage(a, c);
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vcz::Site;

    #[test]
    fn dosage_pairs_and_vector_tails() {
        let mut calls = Vec::new();
        let mut expected = Vec::new();
        for a in i8::MIN..=i8::MAX {
            for b in i8::MIN..=i8::MAX {
                calls.extend([a, b]);
                expected.push(if matches!(a, 0 | 1) && matches!(b, 0 | 1) {
                    a + b
                } else {
                    -1
                });
            }
        }
        let mut actual = vec![0; expected.len()];
        assert!(!diploid_dosages(&calls, &mut actual));
        assert_eq!(actual, expected);

        for n in 1..=65 {
            let mut calls: Vec<_> = (0..n)
                .flat_map(|i| [(i % 2) as i8, (i % 3 == 0) as i8])
                .collect();
            let mut out = vec![0; n];
            assert!(diploid_dosages(&calls, &mut out));
            for (i, &d) in out.iter().enumerate() {
                assert_eq!(d, calls[2 * i] + calls[2 * i + 1]);
            }
            calls[2 * n - 1] = -1;
            assert!(!diploid_dosages(&calls, &mut out));
            assert_eq!(out[n - 1], -1);
        }
    }

    #[test]
    fn qc_byte_flush_and_exceptional_pairs() -> Result<()> {
        let members: Vec<_> = (0..35).map(|i| (i + 1, i + 2)).collect();
        let sites: Vec<_> = (0..256)
            .map(|row| Site {
                row,
                pos: row as u64 + 1,
                alleles: 2,
                ref_b: b'A',
                alt_b: b'G',
                groups: [Counts::default(); 2],
            })
            .collect();
        let mut data = vec![0; 256 * 37 * 2];
        for row in data.as_chunks_mut::<74>().0 {
            row[..12].copy_from_slice(&[-2, 1, 0, -1, 1, -2, -2, -2, 0, 1, 1, 1]);
        }
        let mut samples = SampleQc::new(37);
        let mut qcs = vec![SiteQc::default(); sites.len()];
        qc_diploid_tile(&data, 37, &members, &sites, &mut qcs, &mut samples)?;
        for qc in &qcs {
            assert_eq!(qc.ac, [62, 4, 0, 0]);
            assert_eq!((qc.called, qc.het, qc.hom_ref, qc.hom_alt), (33, 1, 30, 2));
            assert!(!qc.diploid);
        }
        assert_eq!(&samples.n_missing[..5], &[0, 0, 256, 0, 256]);
        assert_eq!(samples.n_hom_alt[3], 256);
        assert_eq!(samples.n_het[5], 256);
        assert_eq!(samples.n_hom_ref[36], 256);
        assert_eq!(samples.n_called[36], 256);
        for (pair, error) in [
            ([-2, -1], "non-trailing padding"),
            ([2, 0], "invalid allele index"),
        ] {
            data[2..4].copy_from_slice(&pair);
            let err =
                qc_diploid_tile(&data, 37, &members, &sites, &mut qcs, &mut samples).unwrap_err();
            assert_eq!(err.to_string(), error);
        }
        Ok(())
    }
}
