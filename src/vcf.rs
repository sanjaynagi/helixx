//! Streaming plain VCF and gzipped/BGZF VCF (`.vcf.gz`) reader.
//!
//! Plain `.vcf` requires zero additional dependencies. Gzipped and multi-member
//! BGZF `.vcf.gz` files are detected by magic bytes and decoded via `flate2`
//! (`zlib-rs`) when the `gzip` feature is enabled, with automatic Tabix (`.tbi`)
//! and CSI (`.csi`) random-access seeking when a sibling index file is present.
#[cfg(feature = "gzip")]
pub(crate) mod index;
use crate::{
    Callable, Counts, Region, Result, Window, Windows,
    io::{
        DosageBlock, Filter, QcAccumulator, QcSummary, Query, RegionQuery, resolve_population_map,
        resolve_sample_indices,
    },
};
use std::{
    fs::File,
    io::{BufRead, BufReader, Read, Seek, SeekFrom},
    path::{Path, PathBuf},
};

const READ_BUF_BYTES: usize = 256 * 1024;

/// Options controlling VCF parsing and callable-interval masking.
#[derive(Debug, Clone, Copy, Default)]
pub struct VcfOptions<'a> {
    pub callable: Callable<'a>,
    /// When `true`, skip indels, MNPs, symbolic alleles, and sites with >4 alleles
    /// instead of returning an error.
    pub skip_non_snps: bool,
}

/// Handle to a local plain VCF or gzipped/BGZF VCF file.
#[derive(Debug, Clone)]
pub struct VcfDataset {
    path: PathBuf,
    samples: Vec<String>,
    data_offset: u64,
    is_gzip: bool,
    #[cfg(feature = "gzip")]
    index_path: Option<PathBuf>,
}

fn detect_gzip(path: &Path) -> Result<bool> {
    let mut f = File::open(path)?;
    let mut magic = [0u8; 2];
    let n = f.read(&mut magic)?;
    Ok(n == 2 && magic == [0x1f, 0x8b])
}

fn open_reader(path: &Path, is_gzip: bool, data_offset: u64) -> Result<Box<dyn BufRead>> {
    let mut f = File::open(path)?;
    if is_gzip {
        #[cfg(feature = "gzip")]
        {
            let dec = flate2::read::MultiGzDecoder::new(f);
            Ok(Box::new(BufReader::with_capacity(READ_BUF_BYTES, dec)))
        }
        #[cfg(not(feature = "gzip"))]
        {
            let _ = &mut f;
            let _ = data_offset;
            Err("gzip VCF support requires compiling with the `gzip` feature".into())
        }
    } else {
        if data_offset > 0 {
            f.seek(SeekFrom::Start(data_offset))?;
        }
        Ok(Box::new(BufReader::with_capacity(READ_BUF_BYTES, f)))
    }
}

#[inline]
fn strip_eol(mut line: &[u8]) -> &[u8] {
    if let Some(rest) = line.strip_suffix(b"\n") {
        line = rest;
    }
    if let Some(rest) = line.strip_suffix(b"\r") {
        line = rest;
    }
    line
}

#[inline]
fn split_tab(s: &[u8]) -> (&[u8], &[u8]) {
    match s.iter().position(|&b| b == b'\t') {
        Some(i) => (&s[..i], &s[i + 1..]),
        None => (s, &[]),
    }
}

#[inline]
fn parse_u64_ascii(bytes: &[u8]) -> Result<u64> {
    if bytes.is_empty() {
        return Err("empty integer field in VCF".into());
    }
    let mut val = 0u64;
    for &b in bytes {
        if !b.is_ascii_digit() {
            return Err("invalid integer position in VCF".into());
        }
        val = val
            .checked_mul(10)
            .and_then(|v| v.checked_add((b - b'0') as u64))
            .ok_or("VCF position overflow")?;
    }
    Ok(val)
}

#[inline]
fn base_bit(b: u8) -> Option<u8> {
    match b {
        b'A' => Some(1),
        b'C' => Some(2),
        b'G' => Some(4),
        b'T' => Some(8),
        _ => None,
    }
}

/// Validate SNP alleles (1–4 distinct uppercase A/C/G/T, empty ALT `.` allowed).
/// Returns `Ok(Some((n_alleles, ref_base, alt_base)))`, or `Ok(None)` if non-SNP
/// and `skip_non_snps` is set.
fn parse_snp_alleles(
    ref_col: &[u8],
    alt_col: &[u8],
    skip_non_snps: bool,
) -> Result<Option<(usize, u8, u8)>> {
    let invalid = || {
        if skip_non_snps {
            Ok(None)
        } else {
            Err("expected biallelic/multiallelic uppercase A/C/G/T SNP".into())
        }
    };
    if ref_col.len() != 1 {
        return invalid();
    }
    let Some(rbit) = base_bit(ref_col[0]) else {
        return invalid();
    };
    let mut mask = rbit;
    let mut n_alleles = 1usize;
    let mut alt_base = 0u8;
    if alt_col != b"." && !alt_col.is_empty() {
        for alt in alt_col.split(|&b| b == b',') {
            if alt.len() != 1 {
                return invalid();
            }
            let Some(abit) = base_bit(alt[0]) else {
                return invalid();
            };
            if mask & abit != 0 {
                return invalid();
            }
            mask |= abit;
            if n_alleles == 1 {
                alt_base = alt[0];
            }
            n_alleles += 1;
            if n_alleles > 4 {
                return invalid();
            }
        }
    }
    Ok(Some((n_alleles, ref_col[0], alt_base)))
}

fn find_gt_field(format: &[u8]) -> Option<usize> {
    if format == b"GT" {
        return Some(0);
    }
    format.split(|&b| b == b':').position(|f| f == b"GT")
}

#[inline]
fn extract_gt_subfield(sample: &[u8], gt_idx: usize) -> &[u8] {
    if gt_idx == 0 {
        return match sample.iter().position(|&b| b == b':') {
            Some(i) => &sample[..i],
            None => sample,
        };
    }
    let mut cur = sample;
    for _ in 0..gt_idx {
        match cur.iter().position(|&b| b == b':') {
            Some(i) => cur = &cur[i + 1..],
            None => return b".",
        }
    }
    match cur.iter().position(|&b| b == b':') {
        Some(i) => &cur[..i],
        None => cur,
    }
}

/// Fast diploid dosage parser for a single VCF `GT` field (`0, 1, 2`, or `-1` missing).
#[inline]
fn parse_gt_dosage(gt: &[u8]) -> Result<i8> {
    match gt {
        b"0/0" | b"0|0" => Ok(0),
        b"0/1" | b"1/0" | b"0|1" | b"1|0" => Ok(1),
        b"1/1" | b"1|1" => Ok(2),
        b"./." | b".|." | b"." => Ok(-1),
        _ if gt.len() == 3 && (gt[1] == b'/' || gt[1] == b'|') => {
            if gt[0] == b'.' || gt[2] == b'.' {
                Ok(-1)
            } else if gt[0].is_ascii_digit() && gt[2].is_ascii_digit() {
                let a = (gt[0] - b'0') as i8;
                let b = (gt[2] - b'0') as i8;
                if a <= 1 && b <= 1 { Ok(a + b) } else { Ok(-1) }
            } else {
                Err("invalid diploid GT field in VCF".into())
            }
        }
        _ => Err("expected diploid GT field in VCF".into()),
    }
}

/// Parse a VCF `GT` field of any ploidy into `out` (returns ploidy; `-1` = missing).
#[inline]
fn parse_gt_alleles(gt: &[u8], n_alleles: usize, out: &mut Vec<i8>) -> Result<usize> {
    out.clear();
    match gt {
        b"0/0" | b"0|0" => {
            out.extend_from_slice(&[0, 0]);
            return Ok(2);
        }
        b"0/1" | b"0|1" if n_alleles >= 2 => {
            out.extend_from_slice(&[0, 1]);
            return Ok(2);
        }
        b"1/0" | b"1|0" if n_alleles >= 2 => {
            out.extend_from_slice(&[1, 0]);
            return Ok(2);
        }
        b"1/1" | b"1|1" if n_alleles >= 2 => {
            out.extend_from_slice(&[1, 1]);
            return Ok(2);
        }
        b"./." | b".|." => {
            out.extend_from_slice(&[-1, -1]);
            return Ok(2);
        }
        b"0" => {
            out.push(0);
            return Ok(1);
        }
        b"1" if n_alleles >= 2 => {
            out.push(1);
            return Ok(1);
        }
        b"." => {
            out.push(-1);
            return Ok(1);
        }
        _ => {}
    }
    for tok in gt.split(|&b| b == b'/' || b == b'|') {
        if tok == b"." {
            out.push(-1);
        } else {
            let idx = parse_u64_ascii(tok)? as usize;
            if idx >= n_alleles {
                return Err("VCF allele index out of range".into());
            }
            out.push(idx as i8);
        }
    }
    if out.is_empty() {
        return Err("empty GT field in VCF".into());
    }
    Ok(out.len())
}

impl VcfDataset {
    /// Open a plain `.vcf` or gzipped/BGZF `.vcf.gz` file and parse its header.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        let is_gzip = detect_gzip(&path)?;
        let mut reader = open_reader(&path, is_gzip, 0)?;
        let mut line = Vec::with_capacity(4096);
        let mut offset = 0u64;
        let mut samples = Vec::new();
        let mut found_header = false;

        loop {
            line.clear();
            let n = reader.read_until(b'\n', &mut line)?;
            if n == 0 {
                break;
            }
            offset += n as u64;
            let row = strip_eol(&line);
            if row.starts_with(b"##") {
                continue;
            }
            if row.starts_with(b"#CHROM\t") || row == b"#CHROM" {
                let fields: Vec<&[u8]> = row.split(|&b| b == b'\t').collect();
                if fields.len() < 8 {
                    return Err("invalid VCF header: expected at least 8 columns".into());
                }
                if fields.len() > 9 {
                    for s in &fields[9..] {
                        samples.push(
                            std::str::from_utf8(s)
                                .map_err(|_| "non-UTF-8 sample ID in VCF header")?
                                .to_owned(),
                        );
                    }
                }
                found_header = true;
                break;
            }
            return Err("unexpected line before VCF #CHROM header".into());
        }

        if !found_header {
            return Err("missing #CHROM header line in VCF".into());
        }

        #[cfg(feature = "gzip")]
        let index_path = if is_gzip {
            let mut tbi = path.as_os_str().to_os_string();
            tbi.push(".tbi");
            let mut csi = path.as_os_str().to_os_string();
            csi.push(".csi");
            let tbi_p = PathBuf::from(tbi);
            let csi_p = PathBuf::from(csi);
            if tbi_p.try_exists().unwrap_or(false) {
                Some(tbi_p)
            } else if csi_p.try_exists().unwrap_or(false) {
                Some(csi_p)
            } else {
                None
            }
        } else {
            None
        };

        Ok(Self {
            path,
            samples,
            data_offset: if is_gzip { 0 } else { offset },
            is_gzip,
            #[cfg(feature = "gzip")]
            index_path,
        })
    }

    pub fn samples(&self) -> &[String] {
        &self.samples
    }

    pub fn is_gzip(&self) -> bool {
        self.is_gzip
    }

    pub fn has_index(&self) -> bool {
        #[cfg(feature = "gzip")]
        {
            self.index_path.is_some()
        }
        #[cfg(not(feature = "gzip"))]
        {
            false
        }
    }

    fn visit_records(
        &self,
        contig: &str,
        region: Region,
        filter: Filter,
        options: VcfOptions<'_>,
        mut on_site: impl FnMut(u64, usize, u8, u8, usize, &[u8]) -> Result<()>,
    ) -> Result<(usize, usize)> {
        options.callable.validate()?;
        if region.start == 0 || region.end < region.start {
            return Err("invalid region".into());
        }
        let mut reader = open_reader(&self.path, self.is_gzip, self.data_offset)?;
        #[allow(unused_mut)]
        let mut indexed = false;
        #[cfg(feature = "gzip")]
        if let Some(ref idx_path) = self.index_path
            && let Ok(idx) = index::RegionIndex::open(idx_path)
            && let Some(ranges) = idx.query_name(contig, region.start, region.end)
        {
            if ranges.is_empty() {
                return Ok((0, 0));
            }
            reader = Box::new(index::open_bgzf_at(&self.path, ranges[0].0)?);
            indexed = true;
        }
        let contig_bytes = contig.as_bytes();
        let mut line = Vec::with_capacity(8192);
        let mut prev_pos = 0u64;
        let mut prev_kept = 0u64;
        let mut excluded = 0usize;
        let mut masked = 0usize;

        loop {
            line.clear();
            let n = reader.read_until(b'\n', &mut line)?;
            if n == 0 {
                break;
            }
            let row = strip_eol(&line);
            if row.is_empty() || row[0] == b'#' {
                continue;
            }
            let (chrom, rest) = split_tab(row);
            if chrom != contig_bytes {
                if indexed && prev_pos > 0 {
                    break;
                }
                continue;
            }
            let (pos_col, rest) = split_tab(rest);
            let pos = parse_u64_ascii(pos_col)?;
            if pos < prev_pos {
                return Err(format!("unsorted positions on contig {contig}").into());
            }
            prev_pos = pos;
            if indexed && pos > region.end {
                break;
            }
            if pos < region.start || pos > region.end {
                continue;
            }
            let (_id, rest) = split_tab(rest);
            let (ref_col, rest) = split_tab(rest);
            let (alt_col, rest) = split_tab(rest);
            let (_qual, rest) = split_tab(rest);
            let (filter_col, rest) = split_tab(rest);
            if matches!(filter, Filter::Pass) && filter_col != b"PASS" {
                excluded += 1;
                continue;
            }
            if !options.callable.contains(pos) {
                masked += 1;
                continue;
            }
            let Some((n_alleles, ref_b, alt_b)) =
                parse_snp_alleles(ref_col, alt_col, options.skip_non_snps)?
            else {
                excluded += 1;
                continue;
            };
            if pos <= prev_kept {
                return Err("duplicate retained positions".into());
            }
            prev_kept = pos;
            let (_info, rest) = split_tab(rest);
            let (format_col, sample_cols) = split_tab(rest);
            let gt_idx =
                find_gt_field(format_col).ok_or("VCF record is missing GT in FORMAT column")?;
            on_site(pos, n_alleles, ref_b, alt_b, gt_idx, sample_cols)?;
        }

        Ok((excluded, masked))
    }

    /// Load diploid biallelic dosages (`0, 1, 2`, `-1` missing) from a VCF/VCF.GZ region.
    pub fn load_dosages(
        &self,
        q: &RegionQuery<'_>,
        options: VcfOptions<'_>,
    ) -> Result<DosageBlock> {
        let selected = resolve_sample_indices(&self.samples, q.samples)?;
        let n_sel = selected.len();
        let sample_ids: Vec<String> = selected.iter().map(|&i| self.samples[i].clone()).collect();
        let mut positions = Vec::new();
        let mut dosages = Vec::new();
        let n_all = self.samples.len();
        let mut map = vec![usize::MAX; n_all];
        for (out_s, &src_s) in selected.iter().enumerate() {
            map[src_s] = out_s;
        }

        let all_identity = q.samples.is_none();
        self.visit_records(
            q.contig,
            q.region,
            q.filter,
            options,
            |pos, _n_alleles, _rb, _ab, gt_idx, sample_cols| {
                let base = dosages.len();
                dosages.resize(base + n_sel, -1);
                let mut rest = sample_cols;
                let mut s_idx = 0usize;
                // Fast 4-byte match for the dominant `GT`-only diploid VCF layout.
                if all_identity && gt_idx == 0 {
                    while s_idx < n_all && rest.len() >= 4 && rest[3] == b'\t' {
                        let d = match &rest[..3] {
                            b"0/0" | b"0|0" => 0,
                            b"0/1" | b"1/0" | b"0|1" | b"1|0" => 1,
                            b"1/1" | b"1|1" => 2,
                            b"./." | b".|." => -1,
                            _ => break,
                        };
                        dosages[base + s_idx] = d;
                        rest = &rest[4..];
                        s_idx += 1;
                    }
                }
                while s_idx < n_all {
                    let (field, next) = split_tab(rest);
                    if field.is_empty() && next.is_empty() {
                        return Err("VCF record has fewer sample columns than header".into());
                    }
                    let out_s = map[s_idx];
                    if out_s != usize::MAX {
                        let gt = extract_gt_subfield(field, gt_idx);
                        dosages[base + out_s] = parse_gt_dosage(gt)?;
                    }
                    rest = next;
                    s_idx += 1;
                }
                positions.push(pos);
                Ok(())
            },
        )?;

        let n_variants = positions.len();
        Ok(DosageBlock {
            sample_ids,
            positions,
            n_variants,
            n_samples: n_sel,
            dosages,
        })
    }

    /// Single-pass sample and variant QC scan over a VCF/VCF.GZ region.
    pub fn qc_scan(&self, q: &RegionQuery<'_>, options: VcfOptions<'_>) -> Result<QcSummary> {
        let selected = resolve_sample_indices(&self.samples, q.samples)?;
        let sample_ids: Vec<String> = selected.iter().map(|&i| self.samples[i].clone()).collect();
        let n_all = self.samples.len();
        let mut map = vec![usize::MAX; n_all];
        for (out_s, &src_s) in selected.iter().enumerate() {
            map[src_s] = out_s;
        }
        let mut acc = QcAccumulator::new(sample_ids);
        let mut call_buf = Vec::with_capacity(4);
        let mut n_records = 0usize;

        let (excluded, masked) = self.visit_records(
            q.contig,
            q.region,
            q.filter,
            options,
            |pos, n_alleles, rb, ab, gt_idx, sample_cols| {
                let mut ac = [0u64; 4];
                let mut site_called = 0u64;
                let mut site_het = 0u64;
                let mut site_hr = 0u64;
                let mut site_ha = 0u64;
                let mut rest = sample_cols;
                let mut s_idx = 0usize;
                while s_idx < n_all {
                    let (field, next) = split_tab(rest);
                    if field.is_empty() && next.is_empty() {
                        return Err("VCF record has fewer sample columns than header".into());
                    }
                    let out_s = map[s_idx];
                    if out_s != usize::MAX {
                        let gt = extract_gt_subfield(field, gt_idx);
                        parse_gt_alleles(gt, n_alleles, &mut call_buf)?;
                        let mut first = None;
                        let mut het = false;
                        let mut missing = false;
                        for &a in &call_buf {
                            if a < 0 {
                                missing = true;
                            } else {
                                ac[a as usize] += 1;
                                match first {
                                    None => first = Some(a),
                                    Some(f) if f != a => het = true,
                                    Some(_) => {}
                                }
                            }
                        }
                        if missing || first.is_none() {
                            acc.samples.n_missing[out_s] += 1;
                        } else {
                            acc.samples.n_called[out_s] += 1;
                            site_called += 1;
                            if het {
                                acc.samples.n_het[out_s] += 1;
                                site_het += 1;
                            } else if first == Some(0) {
                                acc.samples.n_hom_ref[out_s] += 1;
                                site_hr += 1;
                            } else {
                                acc.samples.n_hom_alt[out_s] += 1;
                                site_ha += 1;
                            }
                        }
                    }
                    rest = next;
                    s_idx += 1;
                }
                acc.push_site(
                    pos,
                    n_alleles,
                    rb,
                    ab,
                    ac,
                    site_called,
                    site_het,
                    site_hr,
                    site_ha,
                );
                n_records += 1;
                Ok(())
            },
        )?;

        acc.finish(
            q.region.start,
            q.region.end,
            options.callable,
            excluded,
            masked,
            n_records,
        )
    }

    /// Stream per-site allele counts for `K >= 2` disjoint populations in one pass.
    pub fn multi_pop_counts(
        &self,
        contig: &str,
        region: Region,
        populations: &[&[&str]],
        filter: Filter,
        options: VcfOptions<'_>,
        mut emit: impl FnMut(u64, &[Counts]),
    ) -> Result<usize> {
        let pop_map = resolve_population_map(&self.samples, populations)?;
        let n_all = self.samples.len();
        let n_pops = populations.len();
        let mut counts = vec![Counts::default(); n_pops];
        let mut call_buf = Vec::with_capacity(4);
        let mut emitted = 0usize;

        self.visit_records(
            contig,
            region,
            filter,
            options,
            |pos, n_alleles, _rb, _ab, gt_idx, sample_cols| {
                counts.fill(Counts::default());
                let mut rest = sample_cols;
                let mut s_idx = 0usize;
                while s_idx < n_all {
                    let (field, next) = split_tab(rest);
                    if field.is_empty() && next.is_empty() {
                        return Err("VCF record has fewer sample columns than header".into());
                    }
                    let p_idx = pop_map[s_idx];
                    if p_idx != usize::MAX {
                        let gt = extract_gt_subfield(field, gt_idx);
                        let ploidy = parse_gt_alleles(gt, n_alleles, &mut call_buf)?;
                        counts[p_idx].add_scalar(&call_buf, ploidy, n_alleles)?;
                    }
                    rest = next;
                    s_idx += 1;
                }
                emit(pos, &counts);
                emitted += 1;
                Ok(())
            },
        )?;

        Ok(emitted)
    }

    /// Compute windowed π, Dxy, and Hudson's FST for two disjoint populations in one pass.
    pub fn scan_windows(
        &self,
        q: &Query<'_>,
        options: VcfOptions<'_>,
        emit: impl FnMut(Window),
    ) -> Result<usize> {
        let mut windows = Windows::with_mask(q.region, options.callable, emit)?;
        let pb = crate::progress::Task::spinner(format!("vcf scan ({})", q.contig), "variants");
        let mut push_err = None;
        let emitted = self.multi_pop_counts(
            q.contig,
            q.region,
            &[q.populations[0], q.populations[1]],
            q.filter,
            options,
            |pos, counts| {
                pb.inc(1);
                if push_err.is_none()
                    && let Err(e) = windows.push(pos, [counts[0], counts[1]])
                {
                    push_err = Some(e);
                }
            },
        )?;
        if let Some(e) = push_err {
            return Err(e);
        }
        windows.finish();
        Ok(emitted)
    }
}

#[cfg(all(test, feature = "gzip"))]
mod tests {
    use super::*;
    use flate2::{Compression, write::GzEncoder};
    use std::io::Write;
    use tempfile::tempdir;

    #[test]
    fn reads_multi_member_bgzf_style_gzip_vcf() -> Result<()> {
        let dir = tempdir()?;
        let path = dir.path().join("multi.vcf.gz");
        let mut out = Vec::new();
        for chunk in [
            "##fileformat=VCFv4.2\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tS0\tS1\n",
            "1\t10\t.\tA\tG\t.\tPASS\t.\tGT\t0/0\t0/1\n",
            "1\t20\t.\tC\tT\t.\tPASS\t.\tGT\t1|1\t./.\n",
        ] {
            let mut enc = GzEncoder::new(Vec::new(), Compression::default());
            enc.write_all(chunk.as_bytes())?;
            out.extend_from_slice(&enc.finish()?);
        }
        std::fs::write(&path, out)?;

        let ds = VcfDataset::open(&path)?;
        assert!(ds.is_gzip());
        assert_eq!(ds.samples(), &["S0", "S1"]);
        let blk = ds.load_dosages(
            &RegionQuery {
                contig: "1",
                region: Region {
                    start: 1,
                    end: 30,
                    width: 30,
                },
                samples: None,
                filter: Filter::Pass,
            },
            VcfOptions::default(),
        )?;
        assert_eq!(blk.positions, vec![10, 20]);
        assert_eq!(blk.dosages, vec![0, 1, 2, -1]);
        Ok(())
    }
}
