//! Shared streaming I/O types and QC accumulators used by VCF Zarr, PLINK 1,
//! and VCF/VCF.GZ readers.
use crate::{Callable, Counts, Region, Result, Window, Windows, diversity::hwe_exact_test, sfs};
use std::{
    collections::HashMap,
    fs::File,
    io::{BufRead, BufReader, Read, Seek, SeekFrom},
    path::{Path, PathBuf},
};

pub(crate) const READ_BUF_BYTES: usize = 256 * 1024;

pub(crate) fn resolve_triplet_paths(path: &Path, exts: [&str; 3]) -> (PathBuf, PathBuf, PathBuf) {
    let ext = path.extension().and_then(|s| s.to_str());
    let base = match ext {
        Some(e) if exts.contains(&e) => path.with_extension(""),
        _ => path.to_path_buf(),
    };
    let with_ext = |e: &str| {
        let mut os = base.as_os_str().to_os_string();
        os.push(".");
        os.push(e);
        PathBuf::from(os)
    };
    (with_ext(exts[0]), with_ext(exts[1]), with_ext(exts[2]))
}

pub(crate) fn detect_gzip(path: &Path) -> Result<bool> {
    let mut f = File::open(path)?;
    let mut magic = [0u8; 2];
    Ok(f.read(&mut magic)? == 2 && magic == [0x1f, 0x8b])
}

pub(crate) fn open_maybe_gzip(
    path: &Path,
    is_gzip: bool,
    offset: u64,
    gzip_label: &str,
) -> Result<Box<dyn BufRead>> {
    let mut f = File::open(path)?;
    if is_gzip {
        #[cfg(feature = "gzip")]
        {
            let _ = gzip_label;
            Ok(Box::new(BufReader::with_capacity(
                READ_BUF_BYTES,
                flate2::read::MultiGzDecoder::new(f),
            )))
        }
        #[cfg(not(feature = "gzip"))]
        {
            let _ = (&mut f, offset);
            Err(format!("{gzip_label} support requires compiling with the `gzip` feature").into())
        }
    } else {
        if offset > 0 {
            f.seek(SeekFrom::Start(offset))?;
        }
        Ok(Box::new(BufReader::with_capacity(READ_BUF_BYTES, f)))
    }
}

pub(crate) fn scan_windows_via(
    region: Region,
    callable: Callable<'_>,
    emit: impl FnMut(Window),
    progress_label: Option<String>,
    run: impl FnOnce(&mut dyn FnMut(u64, &[Counts])) -> Result<usize>,
) -> Result<usize> {
    let mut windows = Windows::with_mask(region, callable, emit)?;
    let pb = progress_label.map(|l| crate::progress::Task::spinner(l, "variants"));
    let mut push_err = None;
    let mut on_site = |pos: u64, counts: &[Counts]| {
        if let Some(ref p) = pb {
            p.inc(1);
        }
        if push_err.is_none()
            && let Err(e) = windows.push(pos, [counts[0], counts[1]])
        {
            push_err = Some(e);
        }
    };
    let emitted = run(&mut on_site)?;
    if let Some(e) = push_err {
        return Err(e);
    }
    windows.finish();
    Ok(emitted)
}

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

/// Select sorted, callable, non-duplicate variant indices for a contig/region across
/// flat metadata arrays (shared by PLINK BED and PGEN readers).
pub(crate) fn select_variants(
    lookup: &HashMap<String, usize>,
    ids: &[usize],
    positions: &[u64],
    contig: &str,
    region: crate::Region,
    callable: Callable<'_>,
) -> Result<(Vec<usize>, usize)> {
    callable.validate()?;
    if region.start == 0 || region.end < region.start {
        return Err("invalid region".into());
    }
    let Some(&cid) = lookup.get(contig) else {
        return Err(format!("unknown contig {contig}").into());
    };
    let mut prev_pos = 0u64;
    let mut prev_kept = 0u64;
    let mut masked = 0usize;
    let mut indices = Vec::new();
    for (i, (&v_cid, &pos)) in ids.iter().zip(positions).enumerate() {
        if v_cid != cid {
            continue;
        }
        if pos < prev_pos {
            return Err(format!("unsorted positions on contig {contig}").into());
        }
        prev_pos = pos;
        if pos < region.start || pos > region.end {
            continue;
        }
        if !callable.contains(pos) {
            masked += 1;
            continue;
        }
        if pos <= prev_kept {
            return Err("duplicate retained positions".into());
        }
        prev_kept = pos;
        indices.push(i);
    }
    Ok((indices, masked))
}

/// Per-site QC counts accumulated across samples in VCF, BCF, and VCZ readers.
#[derive(Debug, Clone, Copy)]
pub(crate) struct SiteQc {
    pub ac: [u64; 4],
    pub called: u64,
    pub het: u64,
    pub hom_ref: u64,
    pub hom_alt: u64,
    pub diploid: bool,
}

impl Default for SiteQc {
    #[inline]
    fn default() -> Self {
        Self {
            ac: [0u64; 4],
            called: 0,
            het: 0,
            hom_ref: 0,
            hom_alt: 0,
            diploid: true,
        }
    }
}

impl SiteQc {
    #[inline]
    pub fn observe<const STRICT_PADDING: bool>(
        &mut self,
        call: &[i8],
        alleles: usize,
        samples: &mut SampleQc,
        out_s: usize,
    ) -> Result<()> {
        let mut first = None;
        let mut het = false;
        let mut missing = false;
        let mut padded = false;
        let mut eff_ploidy = 0usize;
        for &a in call {
            match a {
                -2 => padded = true,
                _ if STRICT_PADDING && padded => return Err("non-trailing padding".into()),
                -1 => {
                    eff_ploidy += 1;
                    missing = true;
                }
                x if (x as usize) < alleles => {
                    eff_ploidy += 1;
                    self.ac[x as usize] += 1;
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
            samples.n_missing[out_s] += 1;
        } else {
            if eff_ploidy != 2 {
                self.diploid = false;
            }
            samples.n_called[out_s] += 1;
            self.called += 1;
            if het {
                samples.n_het[out_s] += 1;
                self.het += 1;
            } else if first == Some(0) {
                samples.n_hom_ref[out_s] += 1;
                self.hom_ref += 1;
            } else {
                samples.n_hom_alt[out_s] += 1;
                self.hom_alt += 1;
            }
        }
        Ok(())
    }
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

    #[inline]
    pub fn push_qc_site(&mut self, pos: u64, n_alleles: usize, ref_b: u8, alt_b: u8, qc: SiteQc) {
        self.push_site(
            pos, n_alleles, ref_b, alt_b, qc.ac, qc.called, qc.het, qc.hom_ref, qc.hom_alt,
            qc.diploid,
        );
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
        let hwe = if n_alleles == 2 && site_diploid && ac[0] + ac[1] > 0 {
            hwe_exact_test(site_het, site_hr, site_ha)
        } else {
            f64::NAN
        };
        self.push_site_with_hwe(
            pos,
            n_alleles,
            ref_b,
            alt_b,
            ac,
            site_called,
            site_het,
            site_hr,
            site_ha,
            hwe,
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn push_site_with_hwe(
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
        hwe: f64,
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
            self.hwe_p.push(hwe);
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
