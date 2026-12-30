//! Shared streaming I/O types and QC accumulators used by VCF Zarr, PLINK 1,
//! and VCF/VCF.GZ readers.
use crate::{Callable, Counts, Region, Result, genotype::hwe_exact_test, sfs};
use std::collections::HashMap;

/// Variant filter selection mode for formats that carry filter flags.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Filter {
    Pass,
    All,
}

/// Sample-level QC accumulators collected in a single streaming pass.
#[derive(Debug, Clone, Default)]
pub struct SampleQc {
    pub n_called: Vec<u64>,
    pub n_missing: Vec<u64>,
    pub n_het: Vec<u64>,
    pub n_hom_ref: Vec<u64>,
    pub n_hom_alt: Vec<u64>,
}

impl SampleQc {
    pub(crate) fn new(n_samples: usize) -> Self {
        Self {
            n_called: vec![0; n_samples],
            n_missing: vec![0; n_samples],
            n_het: vec![0; n_samples],
            n_hom_ref: vec![0; n_samples],
            n_hom_alt: vec![0; n_samples],
        }
    }

    pub fn call_rate(&self, sample: usize) -> f64 {
        let tot = self.n_called[sample] + self.n_missing[sample];
        if tot == 0 {
            f64::NAN
        } else {
            self.n_called[sample] as f64 / tot as f64
        }
    }
}

/// Variant-level and cohort-wide QC summaries produced by streaming `qc_scan`.
#[derive(Debug, Clone)]
pub struct QcSummary {
    pub sample_ids: Vec<String>,
    pub samples: SampleQc,
    pub positions: Vec<u64>,
    pub n_called: Vec<u64>,
    pub n_het: Vec<u64>,
    pub n_hom_ref: Vec<u64>,
    pub n_hom_alt: Vec<u64>,
    pub maf: Vec<f64>,
    pub observed_het: Vec<f64>,
    pub hwe_p: Vec<f64>,
    pub transitions: u64,
    pub transversions: u64,
    pub excluded: usize,
    pub masked: usize,
    pub genotype_chunks: usize,
    pub sfs_folded: Vec<u64>,
    pub watterson_theta: f64,
    pub tajima_d: f64,
}

impl QcSummary {
    pub fn ti_tv_ratio(&self) -> f64 {
        if self.transversions == 0 {
            f64::NAN
        } else {
            self.transitions as f64 / self.transversions as f64
        }
    }
}

/// Compact diploid dosage matrix loaded from a VCF Zarr, PLINK, or VCF region.
#[derive(Debug, Clone)]
pub struct DosageBlock {
    pub sample_ids: Vec<String>,
    pub positions: Vec<u64>,
    pub n_variants: usize,
    pub n_samples: usize,
    /// Row-major `(n_variants, n_samples)` dosages in `0, 1, 2` (`-1` = missing).
    pub dosages: Vec<i8>,
}

/// Two-population regional scan query.
pub struct Query<'a> {
    pub contig: &'a str,
    pub region: Region,
    pub populations: [&'a [&'a str]; 2],
    pub filter: Filter,
}

/// Query describing a region and optional sample subset without requiring two populations.
pub struct RegionQuery<'a> {
    pub contig: &'a str,
    pub region: Region,
    pub samples: Option<&'a [&'a str]>,
    pub filter: Filter,
}

#[inline]
pub(crate) fn is_transition(ref_base: u8, alt_base: u8) -> bool {
    matches!(
        (ref_base, alt_base),
        (b'A', b'G') | (b'G', b'A') | (b'C', b'T') | (b'T', b'C')
    )
}

pub(crate) fn resolve_sample_indices(
    all_samples: &[String],
    requested: Option<&[&str]>,
) -> Result<Vec<usize>> {
    let Some(ids) = requested else {
        return Ok((0..all_samples.len()).collect());
    };
    if ids.is_empty() {
        return Err("empty sample selection".into());
    }
    let lookup: HashMap<&str, usize> = all_samples
        .iter()
        .enumerate()
        .map(|(i, s)| (s.as_str(), i))
        .collect();
    if lookup.len() != all_samples.len() {
        return Err("duplicate sample IDs".into());
    }
    let mut seen = vec![false; all_samples.len()];
    let mut out = Vec::with_capacity(ids.len());
    for &id in ids {
        let &idx = lookup
            .get(id)
            .ok_or_else(|| format!("unknown sample {id}"))?;
        if seen[idx] {
            return Err(format!("duplicate sample selection {id}").into());
        }
        seen[idx] = true;
        out.push(idx);
    }
    Ok(out)
}

/// Validate disjoint non-empty populations and return a dense `sample_idx -> pop_idx` map
/// (`usize::MAX` for unselected samples).
pub(crate) fn resolve_population_map(
    all_samples: &[String],
    populations: &[&[&str]],
) -> Result<Vec<usize>> {
    if populations.len() < 2 {
        return Err("multi_pop_counts requires at least two populations".into());
    }
    let lookup: HashMap<&str, usize> = all_samples
        .iter()
        .enumerate()
        .map(|(i, s)| (s.as_str(), i))
        .collect();
    if lookup.len() != all_samples.len() {
        return Err("duplicate sample IDs".into());
    }
    let mut map = vec![usize::MAX; all_samples.len()];
    for (p_idx, pop) in populations.iter().enumerate() {
        if pop.is_empty() {
            return Err("empty population".into());
        }
        for &id in *pop {
            let &idx = lookup
                .get(id)
                .ok_or_else(|| format!("unknown sample {id}"))?;
            if map[idx] != usize::MAX {
                return Err(format!("duplicate or overlapping sample {id}").into());
            }
            map[idx] = p_idx;
        }
    }
    Ok(map)
}

/// Streaming variant- and sample-level QC accumulator shared across readers.
pub(crate) struct QcAccumulator {
    sample_ids: Vec<String>,
    pub samples: SampleQc,
    positions: Vec<u64>,
    v_called: Vec<u64>,
    v_het: Vec<u64>,
    v_hom_ref: Vec<u64>,
    v_hom_alt: Vec<u64>,
    maf: Vec<f64>,
    observed_het: Vec<f64>,
    hwe_p: Vec<f64>,
    counts_all: Vec<Counts>,
    ac2_all: Vec<[u64; 2]>,
    transitions: u64,
    transversions: u64,
    max_an: u64,
}

impl QcAccumulator {
    pub fn new(sample_ids: Vec<String>) -> Self {
        let n = sample_ids.len();
        Self {
            sample_ids,
            samples: SampleQc::new(n),
            positions: Vec::new(),
            v_called: Vec::new(),
            v_het: Vec::new(),
            v_hom_ref: Vec::new(),
            v_hom_alt: Vec::new(),
            maf: Vec::new(),
            observed_het: Vec::new(),
            hwe_p: Vec::new(),
            counts_all: Vec::new(),
            ac2_all: Vec::new(),
            transitions: 0,
            transversions: 0,
            max_an: 0,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn push_site(
        &mut self,
        pos: u64,
        n_alleles: usize,
        ref_b: u8,
        alt_b: u8,
        ac: [u64; 4],
        site_called: u64,
        site_het: u64,
        site_hr: u64,
        site_ha: u64,
        site_diploid: bool,
    ) {
        let an: u64 = ac.iter().sum();
        self.max_an = self.max_an.max(an);
        self.positions.push(pos);
        self.v_called.push(site_called);
        self.v_het.push(site_het);
        self.v_hom_ref.push(site_hr);
        self.v_hom_alt.push(site_ha);
        self.observed_het.push(if site_called > 0 {
            site_het as f64 / site_called as f64
        } else {
            f64::NAN
        });
        if n_alleles == 2 && an > 0 {
            let minor = ac[0].min(ac[1]);
            self.maf.push(minor as f64 / an as f64);
            self.ac2_all.push([ac[0], ac[1]]);
            self.hwe_p.push(if site_diploid {
                hwe_exact_test(site_het, site_hr, site_ha)
            } else {
                f64::NAN
            });
            if is_transition(ref_b, alt_b) {
                self.transitions += 1;
            } else if ref_b != 0 && alt_b != 0 && ref_b != alt_b {
                self.transversions += 1;
            }
        } else {
            self.maf.push(f64::NAN);
            self.hwe_p.push(f64::NAN);
        }
        self.counts_all.push(Counts {
            alleles: ac,
            complete: site_called,
            incomplete: self.sample_ids.len() as u64 - site_called,
        });
    }

    pub fn finish(
        self,
        start: u64,
        end: u64,
        callable: Callable<'_>,
        excluded: usize,
        masked: usize,
        genotype_chunks: usize,
    ) -> Result<QcSummary> {
        let sfs_folded = if self.ac2_all.is_empty() {
            Vec::new()
        } else {
            sfs::sfs_folded(&self.ac2_all, Some(self.max_an as usize))?
        };
        let watterson_theta =
            sfs::watterson_theta(&self.positions, &self.counts_all, start, end, callable)?;
        let tajima_d = sfs::tajima_d(&self.counts_all, 3);
        Ok(QcSummary {
            sample_ids: self.sample_ids,
            samples: self.samples,
            positions: self.positions,
            n_called: self.v_called,
            n_het: self.v_het,
            n_hom_ref: self.v_hom_ref,
            n_hom_alt: self.v_hom_alt,
            maf: self.maf,
            observed_het: self.observed_het,
            hwe_p: self.hwe_p,
            transitions: self.transitions,
            transversions: self.transversions,
            excluded,
            masked,
            genotype_chunks,
            sfs_folded,
            watterson_theta,
            tajima_d,
        })
    }
}
