//! Zero-dependency PLINK 1 binary fileset (`.bed` / `.bim` / `.fam`) reader.
//!
//! Supports SNP-major `.bed` files (`0x6C 0x1B 0x01`) with a 1 KB lookup table
//! that unpacks four diploid genotypes per byte into dosages (`0, 1, 2`, `-1` missing),
//! streaming QC summaries, windowed diversity/Dxy/FST scans, and multi-population
//! allele counts.
use crate::{
    Callable, Counts, Region, Result, Window, Windows,
    io::{
        DosageBlock, QcAccumulator, QcSummary, RegionQuery, resolve_population_map,
        resolve_sample_indices,
    },
};
use std::{
    collections::HashMap,
    fs::File,
    io::{BufRead, BufReader, Read, Seek, SeekFrom},
    path::{Path, PathBuf},
};

const BED_MAGIC: [u8; 3] = [0x6c, 0x1b, 0x01];
const BED_MAGIC_SAMPLE_MAJOR: [u8; 3] = [0x6c, 0x1b, 0x00];

/// Allele dosage polarity for PLINK 1 `.bed` genotypes.
///
/// In the PLINK 1 `.bed` format, each 2-bit code represents:
/// `0b00` = homozygous A1, `0b01` = missing, `0b10` = heterozygous, `0b11` = homozygous A2.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PlinkOrder {
    /// Count copies of A1 (`00 -> 2`, `10 -> 1`, `11 -> 0`, `01 -> -1`).
    /// Matches PLINK `--recode A` and `bed-reader`.
    #[default]
    CountA1,
    /// Count copies of A2 (`00 -> 0`, `10 -> 1`, `11 -> 2`, `01 -> -1`).
    /// Matches `sgkit.io.plink` (A2 treated as REF).
    CountA2,
}

/// Options controlling PLINK `.bed` decoding and callable-interval masking.
#[derive(Debug, Clone, Copy)]
pub struct PlinkOptions<'a> {
    pub order: PlinkOrder,
    pub callable: Callable<'a>,
}

impl Default for PlinkOptions<'_> {
    fn default() -> Self {
        Self {
            order: PlinkOrder::CountA1,
            callable: Callable::All,
        }
    }
}

const SCALAR_LUT_A1: [i8; 4] = [2, -1, 1, 0];
const SCALAR_LUT_A2: [i8; 4] = [0, -1, 1, 2];

const fn make_word_lut(lut: [i8; 4]) -> [u32; 256] {
    let mut words = [0u32; 256];
    let mut byte = 0usize;
    while byte < 256 {
        let decoded = [
            lut[byte & 3],
            lut[(byte >> 2) & 3],
            lut[(byte >> 4) & 3],
            lut[(byte >> 6) & 3],
        ];
        words[byte] = u32::from_ne_bytes([
            decoded[0] as u8,
            decoded[1] as u8,
            decoded[2] as u8,
            decoded[3] as u8,
        ]);
        byte += 1;
    }
    words
}

const WORD_LUT_A1: [u32; 256] = make_word_lut(SCALAR_LUT_A1);
const WORD_LUT_A2: [u32; 256] = make_word_lut(SCALAR_LUT_A2);

#[cfg(target_arch = "aarch64")]
const NEON_LUT_A1: [u8; 16] = [2, 255, 1, 0, 2, 255, 1, 0, 2, 255, 1, 0, 2, 255, 1, 0];

#[cfg(target_arch = "aarch64")]
const NEON_LUT_A2: [u8; 16] = [0, 255, 1, 2, 0, 255, 1, 2, 0, 255, 1, 2, 0, 255, 1, 2];

/// Handle to a validated local PLINK 1 `.bed`/`.bim`/`.fam` fileset.
#[derive(Debug, Clone)]
pub struct PlinkDataset {
    bed_path: PathBuf,
    fid: Vec<String>,
    samples: Vec<String>,
    sex: Vec<i8>,
    phenotype: Vec<f64>,
    contigs: Vec<String>,
    contig_lookup: HashMap<String, usize>,
    contig_idx: Vec<usize>,
    variant_ids: Vec<String>,
    cm: Vec<f64>,
    positions: Vec<u64>,
    allele1: Vec<String>,
    allele2: Vec<String>,
    bytes_per_snp: usize,
}

fn resolve_plink_paths(path: &Path) -> (PathBuf, PathBuf, PathBuf) {
    let ext = path.extension().and_then(|s| s.to_str());
    let base = match ext {
        Some("bed" | "bim" | "fam") => path.with_extension(""),
        _ => path.to_path_buf(),
    };
    let with_ext = |e: &str| {
        let mut os = base.as_os_str().to_os_string();
        os.push(".");
        os.push(e);
        PathBuf::from(os)
    };
    (with_ext("bed"), with_ext("bim"), with_ext("fam"))
}

struct FamData {
    fid: Vec<String>,
    iid: Vec<String>,
    sex: Vec<i8>,
    phenotype: Vec<f64>,
}

struct BimData {
    contigs: Vec<String>,
    contig_lookup: HashMap<String, usize>,
    contig_idx: Vec<usize>,
    variant_ids: Vec<String>,
    cm: Vec<f64>,
    positions: Vec<u64>,
    allele1: Vec<String>,
    allele2: Vec<String>,
}

fn parse_fam(path: &Path) -> Result<FamData> {
    let f = File::open(path)?;
    let reader = BufReader::new(f);
    let mut fid = Vec::new();
    let mut iid = Vec::new();
    let mut sex = Vec::new();
    let mut phenotype = Vec::new();
    for (line_no, line) in reader.lines().enumerate() {
        let line = line?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let cols: Vec<&str> = trimmed.split_whitespace().collect();
        if cols.len() < 6 {
            return Err(format!(
                "invalid .fam line {}: expected 6 columns, got {}",
                line_no + 1,
                cols.len()
            )
            .into());
        }
        fid.push(cols[0].to_owned());
        iid.push(cols[1].to_owned());
        let s: i8 = cols[4]
            .parse()
            .map_err(|_| format!("invalid sex code on .fam line {}", line_no + 1))?;
        sex.push(s);
        let p: f64 = cols[5].parse().unwrap_or(f64::NAN);
        phenotype.push(p);
    }
    Ok(FamData {
        fid,
        iid,
        sex,
        phenotype,
    })
}

fn parse_bim(path: &Path) -> Result<BimData> {
    let f = File::open(path)?;
    let reader = BufReader::new(f);
    let mut contigs = Vec::new();
    let mut contig_lookup: HashMap<String, usize> = HashMap::new();
    let mut contig_idx = Vec::new();
    let mut variant_ids = Vec::new();
    let mut cm = Vec::new();
    let mut positions = Vec::new();
    let mut allele1 = Vec::new();
    let mut allele2 = Vec::new();

    for (line_no, line) in reader.lines().enumerate() {
        let line = line?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let cols: Vec<&str> = trimmed.split_whitespace().collect();
        if cols.len() < 6 {
            return Err(format!(
                "invalid .bim line {}: expected 6 columns, got {}",
                line_no + 1,
                cols.len()
            )
            .into());
        }
        let cid = if let Some(&id) = contig_lookup.get(cols[0]) {
            id
        } else {
            let id = contigs.len();
            contigs.push(cols[0].to_owned());
            contig_lookup.insert(cols[0].to_owned(), id);
            id
        };
        let pos: u64 = cols[3]
            .parse()
            .map_err(|_| format!("invalid position on .bim line {}", line_no + 1))?;
        let c: f64 = cols[2]
            .parse()
            .map_err(|_| format!("invalid genetic map position on .bim line {}", line_no + 1))?;
        contig_idx.push(cid);
        variant_ids.push(cols[1].to_owned());
        cm.push(c);
        positions.push(pos);
        allele1.push(cols[4].to_owned());
        allele2.push(cols[5].to_owned());
    }
    Ok(BimData {
        contigs,
        contig_lookup,
        contig_idx,
        variant_ids,
        cm,
        positions,
        allele1,
        allele2,
    })
}

/// Decode packed 2-bit PLINK 1 `.bed` genotypes into dosage values (`0, 1, 2, -1`).
///
/// Uses a NEON `vqtbl1q_u8` + `vst4q_s8` kernel (discovered with `ideavolve`,
/// task `plink_bed_decode`) on `aarch64`, with a 256-entry `u32` word-LUT tail/fallback.
#[inline]
fn decode_bed_row(raw: &[u8], order: PlinkOrder, out: &mut [i8]) {
    let count_a1 = matches!(order, PlinkOrder::CountA1);
    let n = out.len();
    let full_bytes = n / 4;
    assert!(raw.len() >= n.div_ceil(4), "PLINK bed row too short");
    let mut byte_index = 0usize;

    #[cfg(target_arch = "x86_64")]
    if full_bytes >= 16 && std::arch::is_x86_feature_detected!("avx2") {
        #[target_feature(enable = "avx2")]
        unsafe fn decode_avx2(
            raw: &[u8],
            count_a1: bool,
            full_bytes: usize,
            out: &mut [i8],
        ) -> usize {
            use core::arch::x86_64::*;
            let lut = if count_a1 {
                _mm_setr_epi8(2, -1, 1, 0, 2, -1, 1, 0, 2, -1, 1, 0, 2, -1, 1, 0)
            } else {
                _mm_setr_epi8(0, -1, 1, 2, 0, -1, 1, 2, 0, -1, 1, 2, 0, -1, 1, 2)
            };
            let mask = _mm_set1_epi8(3);
            let mut byte_index = 0usize;
            while full_bytes - byte_index >= 16 {
                // SAFETY: `full_bytes - byte_index >= 16` guarantees 16 input bytes and 64 output bytes.
                unsafe {
                    let b = _mm_loadu_si128(raw.as_ptr().add(byte_index).cast::<__m128i>());
                    let c0 = _mm_shuffle_epi8(lut, _mm_and_si128(b, mask));
                    let c1 = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16::<2>(b), mask));
                    let c2 = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16::<4>(b), mask));
                    let c3 = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16::<6>(b), mask));
                    let a01_lo = _mm_unpacklo_epi8(c0, c1);
                    let a01_hi = _mm_unpackhi_epi8(c0, c1);
                    let a23_lo = _mm_unpacklo_epi8(c2, c3);
                    let a23_hi = _mm_unpackhi_epi8(c2, c3);
                    let dst = out.as_mut_ptr().add(byte_index * 4);
                    _mm_storeu_si128(dst.cast::<__m128i>(), _mm_unpacklo_epi16(a01_lo, a23_lo));
                    _mm_storeu_si128(
                        dst.add(16).cast::<__m128i>(),
                        _mm_unpackhi_epi16(a01_lo, a23_lo),
                    );
                    _mm_storeu_si128(
                        dst.add(32).cast::<__m128i>(),
                        _mm_unpacklo_epi16(a01_hi, a23_hi),
                    );
                    _mm_storeu_si128(
                        dst.add(48).cast::<__m128i>(),
                        _mm_unpackhi_epi16(a01_hi, a23_hi),
                    );
                }
                byte_index += 16;
            }
            byte_index
        }
        // SAFETY: runtime-verified `avx2` support above.
        byte_index = unsafe { decode_avx2(raw, count_a1, full_bytes, out) };
    }

    #[cfg(target_arch = "aarch64")]
    if full_bytes >= 16 {
        use core::arch::aarch64::*;
        // SAFETY: `NEON_LUT_A1` and `NEON_LUT_A2` are 16-byte static arrays.
        let table = unsafe {
            vld1q_u8(if count_a1 {
                NEON_LUT_A1.as_ptr()
            } else {
                NEON_LUT_A2.as_ptr()
            })
        };
        let mask = unsafe { vdupq_n_u8(3) };
        while full_bytes - byte_index >= 16 {
            // SAFETY: loop guard ensures `raw[byte_index..byte_index + 16]` and
            // `out[byte_index * 4..byte_index * 4 + 64]` are in bounds; `table`
            // repeats the 4-entry mapping 4 times so shifts by 4 (`0..=15`) and
            // 6 (`0..=3`) are valid indices without masking.
            unsafe {
                let packed = vld1q_u8(raw.as_ptr().add(byte_index));
                let c0 = vreinterpretq_s8_u8(vqtbl1q_u8(table, vandq_u8(packed, mask)));
                let c1 =
                    vreinterpretq_s8_u8(vqtbl1q_u8(table, vandq_u8(vshrq_n_u8::<2>(packed), mask)));
                let c2 = vreinterpretq_s8_u8(vqtbl1q_u8(table, vshrq_n_u8::<4>(packed)));
                let c3 = vreinterpretq_s8_u8(vqtbl1q_u8(table, vshrq_n_u8::<6>(packed)));
                vst4q_s8(
                    out.as_mut_ptr().add(byte_index * 4),
                    int8x16x4_t(c0, c1, c2, c3),
                );
            }
            byte_index += 16;
        }
    }

    let word_lut = if count_a1 { &WORD_LUT_A1 } else { &WORD_LUT_A2 };
    while byte_index < full_bytes {
        let word = word_lut[raw[byte_index] as usize];
        // SAFETY: `byte_index < full_bytes = out.len() / 4`, so 4 bytes at
        // `byte_index * 4` are in bounds; `write_unaligned` handles arbitrary alignment.
        unsafe {
            core::ptr::write_unaligned(out.as_mut_ptr().add(byte_index * 4).cast::<u32>(), word);
        }
        byte_index += 1;
    }

    let rem = n % 4;
    if rem > 0 {
        let byte = raw[full_bytes];
        let scalar_lut = if count_a1 {
            &SCALAR_LUT_A1
        } else {
            &SCALAR_LUT_A2
        };
        let base = full_bytes * 4;
        for lane in 0..rem {
            out[base + lane] = scalar_lut[((byte >> (lane * 2)) & 3) as usize];
        }
    }
}

#[inline]
fn first_base(allele: &str) -> u8 {
    if allele.len() == 1 {
        match allele.as_bytes()[0].to_ascii_uppercase() {
            b @ (b'A' | b'C' | b'G' | b'T') => b,
            _ => 0,
        }
    } else {
        0
    }
}

impl PlinkDataset {
    /// Open a PLINK 1 fileset from a prefix (`"cohort"`) or any of `.bed`/`.bim`/`.fam`.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let (bed, bim, fam) = resolve_plink_paths(path.as_ref());
        Self::open_files(bed, bim, fam)
    }

    /// Open a PLINK 1 fileset from explicit `.bed`, `.bim`, and `.fam` paths.
    pub fn open_files(
        bed: impl AsRef<Path>,
        bim: impl AsRef<Path>,
        fam: impl AsRef<Path>,
    ) -> Result<Self> {
        let bed_path = bed.as_ref().to_path_buf();
        let fam = parse_fam(fam.as_ref())?;
        let bim = parse_bim(bim.as_ref())?;

        let n_samples = fam.iid.len();
        let n_variants = bim.positions.len();
        let bytes_per_snp = n_samples.div_ceil(4);

        let mut f = File::open(&bed_path)?;
        let file_len = f.metadata()?.len();
        let mut magic = [0u8; 3];
        f.read_exact(&mut magic)
            .map_err(|_| "truncated PLINK .bed header")?;
        if magic == BED_MAGIC_SAMPLE_MAJOR {
            return Err(
                "sample-major PLINK .bed files are not supported (expected SNP-major)".into(),
            );
        }
        if magic != BED_MAGIC {
            return Err("invalid PLINK .bed magic bytes (expected SNP-major 6c 1b 01)".into());
        }
        let expected_len = 3u64
            .checked_add(
                (n_variants as u64)
                    .checked_mul(bytes_per_snp as u64)
                    .ok_or("PLINK .bed size overflow")?,
            )
            .ok_or("PLINK .bed size overflow")?;
        if file_len != expected_len {
            return Err(format!(
                "PLINK .bed size mismatch: expected {expected_len} bytes for {n_variants}x{n_samples}, got {file_len}"
            )
            .into());
        }

        Ok(Self {
            bed_path,
            fid: fam.fid,
            samples: fam.iid,
            sex: fam.sex,
            phenotype: fam.phenotype,
            contigs: bim.contigs,
            contig_lookup: bim.contig_lookup,
            contig_idx: bim.contig_idx,
            variant_ids: bim.variant_ids,
            cm: bim.cm,
            positions: bim.positions,
            allele1: bim.allele1,
            allele2: bim.allele2,
            bytes_per_snp,
        })
    }

    pub fn fid(&self) -> &[String] {
        &self.fid
    }
    pub fn samples(&self) -> &[String] {
        &self.samples
    }
    pub fn sex(&self) -> &[i8] {
        &self.sex
    }
    pub fn phenotype(&self) -> &[f64] {
        &self.phenotype
    }
    pub fn contigs(&self) -> &[String] {
        &self.contigs
    }
    pub fn variant_ids(&self) -> &[String] {
        &self.variant_ids
    }
    pub fn cm(&self) -> &[f64] {
        &self.cm
    }
    pub fn positions(&self) -> &[u64] {
        &self.positions
    }
    pub fn allele1(&self) -> &[String] {
        &self.allele1
    }
    pub fn allele2(&self) -> &[String] {
        &self.allele2
    }
    pub fn n_variants(&self) -> usize {
        self.positions.len()
    }
    pub fn n_samples(&self) -> usize {
        self.samples.len()
    }

    fn select_variants(
        &self,
        contig: &str,
        region: Region,
        callable: Callable<'_>,
    ) -> Result<(Vec<usize>, usize)> {
        callable.validate()?;
        if region.start == 0 || region.end < region.start {
            return Err("invalid region".into());
        }
        let Some(&cid) = self.contig_lookup.get(contig) else {
            return Err(format!("unknown contig {contig}").into());
        };
        let mut prev_pos = 0u64;
        let mut prev_kept = 0u64;
        let mut masked = 0usize;
        let mut indices = Vec::new();
        for (i, (&v_cid, &pos)) in self.contig_idx.iter().zip(&self.positions).enumerate() {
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

    fn stream_rows(
        &self,
        indices: &[usize],
        order: PlinkOrder,
        mut visit: impl FnMut(usize, &[i8]) -> Result<()>,
    ) -> Result<()> {
        if indices.is_empty() || self.samples.is_empty() {
            return Ok(());
        }
        let mut file = BufReader::new(File::open(&self.bed_path)?);
        let mut raw = vec![0u8; self.bytes_per_snp];
        let mut row = vec![0i8; self.samples.len()];
        let mut next_idx = usize::MAX;
        for &idx in indices {
            if idx != next_idx {
                let offset = 3u64 + (idx as u64) * (self.bytes_per_snp as u64);
                file.seek(SeekFrom::Start(offset))?;
            }
            file.read_exact(&mut raw)?;
            next_idx = idx + 1;
            decode_bed_row(&raw, order, &mut row);
            visit(idx, &row)?;
        }
        Ok(())
    }

    /// Load diploid biallelic dosages (`0, 1, 2`, `-1` missing) for a contig/region and optional
    /// sample subset. (`q.filter` is ignored because PLINK 1 `.bed`/`.bim` carries no filter flags.)
    pub fn load_dosages(
        &self,
        q: &RegionQuery<'_>,
        options: PlinkOptions<'_>,
    ) -> Result<DosageBlock> {
        let selected = resolve_sample_indices(&self.samples, q.samples)?;
        let (indices, _masked) = self.select_variants(q.contig, q.region, options.callable)?;
        let n_sel = selected.len();
        let n_var = indices.len();
        let sample_ids: Vec<String> = selected.iter().map(|&i| self.samples[i].clone()).collect();
        let positions: Vec<u64> = indices.iter().map(|&i| self.positions[i]).collect();
        let mut dosages = vec![-1i8; n_var * n_sel];

        let identity = q.samples.is_none();
        if identity && n_var > 0 && n_sel > 0 {
            let mut file = BufReader::new(File::open(&self.bed_path)?);
            let mut raw = vec![0u8; self.bytes_per_snp];
            let mut next_idx = usize::MAX;
            for (vi, &idx) in indices.iter().enumerate() {
                if idx != next_idx {
                    let offset = 3u64 + (idx as u64) * (self.bytes_per_snp as u64);
                    file.seek(SeekFrom::Start(offset))?;
                }
                file.read_exact(&mut raw)?;
                next_idx = idx + 1;
                decode_bed_row(
                    &raw,
                    options.order,
                    &mut dosages[vi * n_sel..(vi + 1) * n_sel],
                );
            }
        } else {
            let mut vi = 0usize;
            self.stream_rows(&indices, options.order, |_idx, row| {
                let dst = &mut dosages[vi * n_sel..(vi + 1) * n_sel];
                for (out_s, &src_s) in selected.iter().enumerate() {
                    dst[out_s] = row[src_s];
                }
                vi += 1;
                Ok(())
            })?;
        }

        Ok(DosageBlock {
            sample_ids,
            positions,
            n_variants: n_var,
            n_samples: n_sel,
            dosages,
        })
    }

    /// Single-pass sample and variant QC scan over a PLINK region.
    /// (`q.filter` is ignored because PLINK 1 `.bed`/`.bim` carries no filter flags.)
    pub fn qc_scan(&self, q: &RegionQuery<'_>, options: PlinkOptions<'_>) -> Result<QcSummary> {
        let selected = resolve_sample_indices(&self.samples, q.samples)?;
        let (indices, masked) = self.select_variants(q.contig, q.region, options.callable)?;
        let sample_ids: Vec<String> = selected.iter().map(|&i| self.samples[i].clone()).collect();
        let mut acc = QcAccumulator::new(sample_ids);

        self.stream_rows(&indices, options.order, |idx, row| {
            let mut ac = [0u64; 4];
            let mut called = 0u64;
            let mut het = 0u64;
            let mut hr = 0u64;
            let mut ha = 0u64;
            for (out_s, &src_s) in selected.iter().enumerate() {
                match row[src_s] {
                    0 => {
                        ac[0] += 2;
                        called += 1;
                        hr += 1;
                        acc.samples.n_called[out_s] += 1;
                        acc.samples.n_hom_ref[out_s] += 1;
                    }
                    1 => {
                        ac[0] += 1;
                        ac[1] += 1;
                        called += 1;
                        het += 1;
                        acc.samples.n_called[out_s] += 1;
                        acc.samples.n_het[out_s] += 1;
                    }
                    2 => {
                        ac[1] += 2;
                        called += 1;
                        ha += 1;
                        acc.samples.n_called[out_s] += 1;
                        acc.samples.n_hom_alt[out_s] += 1;
                    }
                    _ => {
                        acc.samples.n_missing[out_s] += 1;
                    }
                }
            }
            let (rb, ab) = (
                first_base(&self.allele2[idx]),
                first_base(&self.allele1[idx]),
            );
            acc.push_site(
                self.positions[idx],
                2,
                rb,
                ab,
                ac,
                called,
                het,
                hr,
                ha,
                true,
            );
            Ok(())
        })?;

        let n_sites = indices.len();
        acc.finish(
            q.region.start,
            q.region.end,
            options.callable,
            0,
            masked,
            n_sites,
        )
    }

    /// Stream per-site allele counts for `K >= 2` disjoint populations in one pass.
    pub fn multi_pop_counts(
        &self,
        contig: &str,
        region: Region,
        populations: &[&[&str]],
        options: PlinkOptions<'_>,
        mut emit: impl FnMut(u64, &[Counts]),
    ) -> Result<usize> {
        let pop_map = resolve_population_map(&self.samples, populations)?;
        let members: Vec<(usize, usize)> = pop_map
            .into_iter()
            .enumerate()
            .filter_map(|(s, p)| (p != usize::MAX).then_some((s, p)))
            .collect();
        let (indices, _masked) = self.select_variants(contig, region, options.callable)?;
        let n_pops = populations.len();
        let mut counts = vec![Counts::default(); n_pops];
        let mut emitted = 0usize;

        const INC_A0: [u64; 4] = [0, 2, 1, 0];
        const INC_A1: [u64; 4] = [0, 0, 1, 2];
        const INC_COMPLETE: [u64; 4] = [0, 1, 1, 1];
        const INC_INCOMPLETE: [u64; 4] = [1, 0, 0, 0];
        self.stream_rows(&indices, options.order, |idx, row| {
            counts.fill(Counts::default());
            for &(s, p) in &members {
                let k = (row[s] + 1) as usize;
                let c = &mut counts[p];
                c.alleles[0] += INC_A0[k];
                c.alleles[1] += INC_A1[k];
                c.complete += INC_COMPLETE[k];
                c.incomplete += INC_INCOMPLETE[k];
            }
            emit(self.positions[idx], &counts);
            emitted += 1;
            Ok(())
        })?;

        Ok(emitted)
    }

    /// Compute windowed π, Dxy, and Hudson's FST for two disjoint populations in one pass.
    pub fn scan_windows(
        &self,
        contig: &str,
        region: Region,
        populations: [&[&str]; 2],
        options: PlinkOptions<'_>,
        emit: impl FnMut(Window),
    ) -> Result<usize> {
        let mut windows = Windows::with_mask(region, options.callable, emit)?;
        let mut push_err = None;
        let emitted = self.multi_pop_counts(
            contig,
            region,
            &[populations[0], populations[1]],
            options,
            |pos, counts| {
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
