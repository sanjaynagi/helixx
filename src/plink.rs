//! Zero-dependency PLINK 1 binary fileset (`.bed` / `.bim` / `.fam`) reader.
//!
//! Supports SNP-major `.bed` files (`0x6C 0x1B 0x01`) with a 1 KB lookup table
//! that unpacks four diploid genotypes per byte into dosages (`0, 1, 2`, `-1` missing),
//! streaming QC summaries, windowed diversity/Dxy/FST scans, and multi-population
//! allele counts.
use crate::{
    Callable, Counts, Region, Result, Window,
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
    crate::io::resolve_triplet_paths(path, ["bed", "bim", "fam"])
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
        crate::io::select_variants(
            &self.contig_lookup,
            &self.contig_idx,
            &self.positions,
            contig,
            region,
            callable,
        )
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
        let n_sites = indices.len();
        let sample_ids: Vec<String> = selected.iter().map(|&i| self.samples[i].clone()).collect();
        let mut acc = QcAccumulator::new(sample_ids);

        // Fast path: all samples in order, read packed `.bed` bytes directly in L2-resident
        // sample strips with Rayon parallelism across strips and batched parallel HWE.
        if q.samples.is_none() && !self.samples.is_empty() && n_sites > 0 {
            let n_samp = self.samples.len();
            let count_a1 = matches!(options.order, PlinkOrder::CountA1);
            let mut s_hr = vec![0u32; n_samp];
            let mut s_het = vec![0u32; n_samp];
            let mut s_ha = vec![0u32; n_samp];

            // Cap batch buffer around ~16 MB even at N = 1,000,000 samples.
            let target_buf = 16 * 1024 * 1024;
            let batch_size = (target_buf / self.bytes_per_snp.max(1)).clamp(1, 64);
            let mut batch_buf = vec![0u8; batch_size * self.bytes_per_snp];
            let mut file = BufReader::new(File::open(&self.bed_path)?);
            let mut next_idx = usize::MAX;
            let bps = self.bytes_per_snp;

            // Byte-aligned sample strip size (~16,384 samples -> 192 KB of u32 counters in L2).
            let strip_bytes = 4096usize.min(bps.max(1));
            let n_strips = bps.div_ceil(strip_bytes);
            let mut strip_site = vec![[0u64; 3]; n_strips * batch_size];
            let mut hwe_batch = vec![0.0f64; batch_size];

            let mut offset_idx = 0usize;
            while offset_idx < n_sites {
                let b_len = (n_sites - offset_idx).min(batch_size);
                for (bi, &idx) in indices[offset_idx..offset_idx + b_len].iter().enumerate() {
                    if idx != next_idx {
                        let off = 3u64 + (idx as u64) * (bps as u64);
                        file.seek(SeekFrom::Start(off))?;
                    }
                    file.read_exact(&mut batch_buf[bi * bps..(bi + 1) * bps])?;
                    next_idx = idx + 1;
                }

                let active_buf = &batch_buf[..b_len * bps];
                let process_strip =
                    |strip_i: usize,
                     hr_s: &mut [u32],
                     het_s: &mut [u32],
                     ha_s: &mut [u32],
                     site_out: &mut [[u64; 3]]| {
                        let b0 = strip_i * strip_bytes;
                        let b1 = (b0 + strip_bytes).min(bps);
                        let s0 = b0 * 4;
                        let full_end = ((b1 * 4).min(n_samp)) - s0;
                        let full_bytes_strip = full_end / 4;
                        let tail = full_end % 4;
                        for (bi, out) in site_out.iter_mut().take(b_len).enumerate() {
                            let row = &active_buf[bi * bps + b0..bi * bps + b1];
                            let mut c_hr = 0u64;
                            let mut c_het = 0u64;
                            let mut c_ha = 0u64;
                            for (k, &byte) in row[..full_bytes_strip].iter().enumerate() {
                                let base = k * 4;
                                for lane in 0..4 {
                                    let code = (byte >> (lane * 2)) & 3;
                                    let (is_r, is_h, is_a) = if count_a1 {
                                        (
                                            u32::from(code == 3),
                                            u32::from(code == 2),
                                            u32::from(code == 0),
                                        )
                                    } else {
                                        (
                                            u32::from(code == 0),
                                            u32::from(code == 2),
                                            u32::from(code == 3),
                                        )
                                    };
                                    hr_s[base + lane] += is_r;
                                    het_s[base + lane] += is_h;
                                    ha_s[base + lane] += is_a;
                                    c_hr += is_r as u64;
                                    c_het += is_h as u64;
                                    c_ha += is_a as u64;
                                }
                            }
                            if tail > 0 {
                                let byte = row[full_bytes_strip];
                                let base = full_bytes_strip * 4;
                                for lane in 0..tail {
                                    let code = (byte >> (lane * 2)) & 3;
                                    let (is_r, is_h, is_a) = if count_a1 {
                                        (
                                            u32::from(code == 3),
                                            u32::from(code == 2),
                                            u32::from(code == 0),
                                        )
                                    } else {
                                        (
                                            u32::from(code == 0),
                                            u32::from(code == 2),
                                            u32::from(code == 3),
                                        )
                                    };
                                    hr_s[base + lane] += is_r;
                                    het_s[base + lane] += is_h;
                                    ha_s[base + lane] += is_a;
                                    c_hr += is_r as u64;
                                    c_het += is_h as u64;
                                    c_ha += is_a as u64;
                                }
                            }
                            *out = [c_hr, c_het, c_ha];
                        }
                    };

                #[cfg_attr(not(feature = "parallel"), allow(unused_mut))]
                let mut ran_par = false;
                #[cfg(feature = "parallel")]
                if n_strips >= 2 {
                    use rayon::prelude::*;
                    let s_len = strip_bytes * 4;
                    s_hr.par_chunks_mut(s_len)
                        .zip(s_het.par_chunks_mut(s_len))
                        .zip(s_ha.par_chunks_mut(s_len))
                        .zip(strip_site.par_chunks_mut(batch_size))
                        .enumerate()
                        .for_each(|(si, (((hr_s, het_s), ha_s), out_s))| {
                            process_strip(si, hr_s, het_s, ha_s, out_s);
                        });
                    ran_par = true;
                }
                if !ran_par {
                    for si in 0..n_strips {
                        let s0 = si * strip_bytes * 4;
                        let s1 = (s0 + strip_bytes * 4).min(n_samp);
                        process_strip(
                            si,
                            &mut s_hr[s0..s1],
                            &mut s_het[s0..s1],
                            &mut s_ha[s0..s1],
                            &mut strip_site[si * batch_size..(si + 1) * batch_size],
                        );
                    }
                }

                // Reduce per-strip site totals and compute exact HWE in parallel across the batch.
                let mut site_totals = [[0u64; 3]; 64];
                for st in strip_site.chunks_exact(batch_size) {
                    for bi in 0..b_len {
                        site_totals[bi][0] += st[bi][0];
                        site_totals[bi][1] += st[bi][1];
                        site_totals[bi][2] += st[bi][2];
                    }
                }
                #[cfg(feature = "parallel")]
                if b_len >= 4 {
                    use rayon::prelude::*;
                    hwe_batch[..b_len]
                        .par_iter_mut()
                        .zip(site_totals[..b_len].par_iter())
                        .for_each(|(out, &[hr, het, ha])| {
                            let called = hr + het + ha;
                            *out = if called > 0 {
                                crate::diversity::hwe_exact_test(het, hr, ha)
                            } else {
                                f64::NAN
                            };
                        });
                } else {
                    for bi in 0..b_len {
                        let [hr, het, ha] = site_totals[bi];
                        let called = hr + het + ha;
                        hwe_batch[bi] = if called > 0 {
                            crate::diversity::hwe_exact_test(het, hr, ha)
                        } else {
                            f64::NAN
                        };
                    }
                }
                #[cfg(not(feature = "parallel"))]
                for bi in 0..b_len {
                    let [hr, het, ha] = site_totals[bi];
                    let called = hr + het + ha;
                    hwe_batch[bi] = if called > 0 {
                        crate::diversity::hwe_exact_test(het, hr, ha)
                    } else {
                        f64::NAN
                    };
                }

                for bi in 0..b_len {
                    let idx = indices[offset_idx + bi];
                    let [hr, het, ha] = site_totals[bi];
                    let called = hr + het + ha;
                    let ac = [2 * hr + het, 2 * ha + het, 0, 0];
                    let (rb, ab) = (
                        first_base(&self.allele2[idx]),
                        first_base(&self.allele1[idx]),
                    );
                    acc.push_site_with_hwe(
                        self.positions[idx],
                        2,
                        rb,
                        ab,
                        ac,
                        called,
                        het,
                        hr,
                        ha,
                        hwe_batch[bi],
                    );
                }
                offset_idx += b_len;
            }

            let n_sites_u64 = n_sites as u64;
            for i in 0..n_samp {
                let hr = s_hr[i] as u64;
                let het = s_het[i] as u64;
                let ha = s_ha[i] as u64;
                let called = hr + het + ha;
                acc.samples.n_hom_ref[i] = hr;
                acc.samples.n_het[i] = het;
                acc.samples.n_hom_alt[i] = ha;
                acc.samples.n_called[i] = called;
                acc.samples.n_missing[i] = n_sites_u64 - called;
            }

            return acc.finish(
                q.region.start,
                q.region.end,
                options.callable,
                0,
                masked,
                n_sites,
            );
        }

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
        crate::io::scan_windows_via(region, options.callable, emit, None, |on_site| {
            self.multi_pop_counts(
                contig,
                region,
                &[populations[0], populations[1]],
                options,
                |pos, counts| on_site(pos, counts),
            )
        })
    }
}
