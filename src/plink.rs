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

impl PlinkOrder {
    // All packed kernels use BED order. Apply polarity only to final totals.
    fn orient(self, [a1, het, a2]: [u64; 3]) -> [u64; 3] {
        match self {
            Self::CountA1 => [a2, het, a1],
            Self::CountA2 => [a1, het, a2],
        }
    }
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

// Both site kernels write independent results. Emit on the caller in input order
// afterwards, and avoid scheduling workers for very small batches.
fn for_each_site<T: Send>(results: &mut [T], batch: &[u8], process: impl Fn(&mut T, &[u8]) + Sync) {
    let stride = batch.len() / results.len();
    #[cfg(feature = "parallel")]
    if batch.len() >= 64 * 1024 {
        use rayon::prelude::*;
        results
            .par_iter_mut()
            .zip(batch.par_chunks_exact(stride))
            .for_each(|(out, row)| process(out, row));
        return;
    }
    for (out, row) in results.iter_mut().zip(batch.chunks_exact(stride)) {
        process(out, row);
    }
}

// The first and second 32 samples occupy even and odd bits respectively.
// This avoids a bit compaction step and lets both scans use the same planes.
#[inline(always)]
fn genotype_planes(bytes: &[u8; 16]) -> [u64; 3] {
    const EVEN: u64 = 0x5555_5555_5555_5555;
    let first = u64::from_le_bytes(bytes[..8].try_into().unwrap());
    let second = u64::from_le_bytes(bytes[8..].try_into().unwrap());
    let lo = (first & EVEN) | ((second & EVEN) << 1);
    let hi = ((first >> 1) & EVEN) | (second & !EVEN);
    [!(lo | hi), hi & !lo, hi & lo] // hom A1, het, hom A2. Missing sets no bit.
}

#[inline(always)]
fn population_counts(row: &[u8], masks: &[[u64; 2]]) -> [[u64; 3]; 2] {
    let mut totals = [[0u64; 3]; 2];
    let mut add = |bytes, masks: [u64; 2]| {
        let planes = genotype_planes(bytes);
        for (total, mask) in totals.iter_mut().zip(masks) {
            for (count, plane) in total.iter_mut().zip(planes) {
                *count += (plane & mask).count_ones() as u64;
            }
        }
    };
    let (blocks, tail) = row.as_chunks::<16>();
    for (bytes, &mask) in blocks.iter().zip(masks) {
        add(bytes, mask);
    }
    if !tail.is_empty() {
        // No mask includes padding, even when the last byte is only partly used.
        let mut bytes = [0; 16];
        bytes[..tail.len()].copy_from_slice(tail);
        add(&bytes, masks[blocks.len()]);
    }
    totals
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "popcnt")]
fn population_counts_popcnt(row: &[u8], masks: &[[u64; 2]]) -> [[u64; 3]; 2] {
    population_counts(row, masks)
}

// A batch contributes at most 255 to each byte. Keep 24 KiB of counters local
// to a worker and widen them just once per batch.
const STRIP_SAMPLES: usize = 8192;
#[cfg(target_arch = "x86_64")]
const LANES: usize = 32;
#[cfg(not(target_arch = "x86_64"))]
const LANES: usize = 16;

// Four positions within a packed byte, three genotype classes, LANES bytes.
// The transpose back to sample order happens only when flushing.
type QcBlock = [[[u8; LANES]; 3]; 4];

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn add_avx2(row: &[u8], blocks: &mut [QcBlock]) {
    use core::arch::x86_64::*;
    for (bytes, block) in row.as_chunks::<LANES>().0.iter().zip(blocks) {
        // SAFETY: each input chunk and counter array holds exactly 32 bytes.
        let packed = unsafe { _mm256_loadu_si256(bytes.as_ptr().cast()) };
        for (lane, counters) in block.iter_mut().enumerate() {
            let shift = lane * 2;
            let bits = _mm256_and_si256(packed, _mm256_set1_epi8((3 << shift) as i8));
            for (dst, code) in counters.iter_mut().zip([0, 2, 3]) {
                let matches = _mm256_cmpeq_epi8(bits, _mm256_set1_epi8((code << shift) as i8));
                // SAFETY: dst is a unique 32-byte array. Subtracting 0xff adds one.
                unsafe {
                    let ptr = dst.as_mut_ptr().cast();
                    _mm256_storeu_si256(ptr, _mm256_sub_epi8(_mm256_loadu_si256(ptr), matches));
                }
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
fn add_neon(row: &[u8], blocks: &mut [QcBlock]) {
    use core::arch::aarch64::*;
    for (bytes, block) in row.as_chunks::<LANES>().0.iter().zip(blocks) {
        // SAFETY: each input chunk is exactly 16 bytes.
        let packed = unsafe { vld1q_u8(bytes.as_ptr()) };
        for (lane, counters) in block.iter_mut().enumerate() {
            let shift = lane * 2;
            let bits = vandq_u8(packed, vdupq_n_u8(3 << shift));
            for (dst, code) in counters.iter_mut().zip([0, 2, 3]) {
                let matches = vceqq_u8(bits, vdupq_n_u8(code << shift));
                // SAFETY: dst is a unique 16-byte array. Subtracting 0xff adds one.
                unsafe {
                    let ptr = dst.as_mut_ptr();
                    vst1q_u8(ptr, vsubq_u8(vld1q_u8(ptr), matches));
                }
            }
        }
    }
}

fn add_scalar(row: &[u8], blocks: &mut [QcBlock]) {
    for (bytes, block) in row.chunks(LANES).zip(blocks) {
        for (lane, counters) in block.iter_mut().enumerate() {
            for (i, &byte) in bytes.iter().enumerate() {
                let code = (byte >> (2 * lane)) & 3;
                for (dst, target) in counters.iter_mut().zip([0, 2, 3]) {
                    dst[i] += u8::from(code == target);
                }
            }
        }
    }
}

#[inline(always)]
fn site_counts(row: &[u8]) -> [u64; 3] {
    let mut counts = [0u64; 3];
    for bytes in row.as_chunks::<16>().0 {
        for (count, plane) in counts.iter_mut().zip(genotype_planes(bytes)) {
            *count += plane.count_ones() as u64;
        }
    }
    counts
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "popcnt")]
fn site_counts_popcnt(row: &[u8]) -> [u64; 3] {
    site_counts(row)
}

fn qc_strip(
    batch: &[u8],
    stride: usize,
    start: usize,
    samples: &mut [[u32; 3]],
    sites: &mut [[u64; 3]],
) {
    debug_assert!(batch.len() / stride <= u8::MAX as usize);
    let mut scratch = [[[[0u8; LANES]; 3]; 4]; STRIP_SAMPLES / (4 * LANES)];
    let blocks = &mut scratch[..samples.len().div_ceil(4 * LANES)];
    let full = samples.len() / (4 * LANES) * LANES;
    let rem = samples.len() % 4;
    let add = |row: &[u8], blocks: &mut [QcBlock]| {
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 support was checked at runtime.
            return unsafe { add_avx2(row, blocks) };
        }
        #[cfg(target_arch = "aarch64")]
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: NEON support was checked at runtime.
            return unsafe { add_neon(row, blocks) };
        }
        add_scalar(row, blocks);
    };
    let count = |row: &[u8]| {
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("popcnt") {
            // SAFETY: POPCNT support was checked at runtime.
            return unsafe { site_counts_popcnt(row) };
        }
        site_counts(row)
    };
    for (row, site) in batch.chunks_exact(stride).zip(sites) {
        let row = &row[start..start + samples.len().div_ceil(4)];
        let (whole, tail) = row.split_at(full);
        add(whole, blocks);
        *site = count(whole);
        if !tail.is_empty() {
            // Pad all unused genotypes with 01 (missing), including the final byte.
            let mut padded = [0x55; LANES];
            padded[..tail.len()].copy_from_slice(tail);
            if rem != 0 {
                let keep = (1 << (2 * rem)) - 1;
                let last = &mut padded[tail.len() - 1];
                *last = (*last & keep) | (0x55 & !keep);
            }
            add(&padded, &mut blocks[full / LANES..]);
            for (total, extra) in site.iter_mut().zip(count(&padded)) {
                *total += extra;
            }
        }
    }
    for (out, block) in samples.chunks_mut(4 * LANES).zip(blocks) {
        for (i, sample) in out.iter_mut().enumerate() {
            for (total, counts) in sample.iter_mut().zip(&block[i % 4]) {
                *total += counts[i / 4] as u32;
            }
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

    // Each of the two buffers holds at most 16 MiB (or one oversized row).
    // The reader owns a buffer until it hands it back to the caller. Callbacks
    // stay on the calling thread and need neither Send nor Sync.
    fn packed_batches(
        &self,
        indices: &[usize],
        mut visit: impl FnMut(&[usize], &[u8]),
    ) -> Result<()> {
        use std::sync::mpsc::sync_channel;
        let stride = self.bytes_per_snp;
        if indices.is_empty() || stride == 0 {
            return Ok(());
        }
        let size = ((16 << 20) / stride)
            .clamp(1, u8::MAX as usize)
            .min(indices.len());
        let mut file = File::open(&self.bed_path)?;
        let mut next = usize::MAX;
        let mut read = |rows: &[usize], buf: &mut [u8]| -> Result<()> {
            let mut i = 0;
            while i < rows.len() {
                if rows[i] != next {
                    file.seek(SeekFrom::Start(3 + rows[i] as u64 * stride as u64))?;
                }
                let start = i;
                i += 1;
                while i < rows.len() && rows[i] == rows[i - 1] + 1 {
                    i += 1;
                }
                file.read_exact(&mut buf[start * stride..i * stride])?;
                next = rows[i - 1] + 1;
            }
            Ok(())
        };
        if !cfg!(feature = "parallel")
            || indices.len() == size
            || indices.len().saturating_mul(stride) < 256 * 1024
        {
            let mut buf = vec![0; size * stride];
            for rows in indices.chunks(size) {
                read(rows, &mut buf)?;
                visit(rows, &buf[..rows.len() * stride]);
            }
            return Ok(());
        }
        std::thread::scope(|scope| {
            let (recycle, free) = sync_channel(2);
            let (send, ready) = sync_channel(1);
            for _ in 0..2 {
                recycle.send(vec![0; size * stride]).unwrap();
            }
            let reader =
                std::thread::Builder::new().spawn_scoped(scope, move || -> Result<()> {
                    for (rows, mut buf) in indices.chunks(size).zip(free) {
                        read(rows, &mut buf)?;
                        if send.send(buf).is_err() {
                            break;
                        }
                    }
                    Ok(())
                })?;
            for (rows, buf) in indices.chunks(size).zip(ready) {
                visit(rows, &buf[..rows.len() * stride]);
                // The reader drops its receiver after the final read or an I/O error.
                let _ = recycle.send(buf);
            }
            reader.join().unwrap()
        })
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
        let selected = q
            .samples
            .map(|ids| resolve_sample_indices(&self.samples, Some(ids)))
            .transpose()?;
        let (indices, masked) = self.select_variants(q.contig, q.region, options.callable)?;
        let n_sites = indices.len();
        let n_samp = self.samples.len();
        if q.samples.is_none() && n_samp != 0 && n_sites != 0 && u32::try_from(n_sites).is_ok() {
            let mut acc = QcAccumulator::new(self.samples.clone());
            let mut samples = vec![[0u32; 3]; n_samp];
            let n_strips = n_samp.div_ceil(STRIP_SAMPLES);
            let mut partial = Vec::new();
            let mut totals = Vec::new();
            self.packed_batches(&indices, |rows, batch| {
                let len = rows.len();
                partial.resize(n_strips * len, [0u64; 3]);
                let process = |(i, (out, sites))| {
                    qc_strip(
                        batch,
                        self.bytes_per_snp,
                        i * (STRIP_SAMPLES / 4),
                        out,
                        sites,
                    );
                };
                #[cfg(feature = "parallel")]
                {
                    use rayon::prelude::*;
                    samples
                        .par_chunks_mut(STRIP_SAMPLES)
                        .zip(partial.par_chunks_mut(len))
                        .enumerate()
                        .for_each(process);
                }
                #[cfg(not(feature = "parallel"))]
                samples
                    .chunks_mut(STRIP_SAMPLES)
                    .zip(partial.chunks_mut(len))
                    .enumerate()
                    .for_each(process);

                totals.clear();
                totals.resize(len, ([0u64; 3], f64::NAN));
                for strip in partial.chunks_exact(len) {
                    for ((total, _), counts) in totals.iter_mut().zip(strip) {
                        for (dst, src) in total.iter_mut().zip(counts) {
                            *dst += src;
                        }
                    }
                }
                for_each_site(&mut totals, batch, |(counts, p), _| {
                    let [a1, het, a2] = *counts;
                    if a1 + het + a2 > 0 {
                        *p = crate::diversity::hwe_exact_test(het, a1, a2);
                    }
                });

                for (&idx, &(counts, p)) in rows.iter().zip(&totals) {
                    let [hr, het, ha] = options.order.orient(counts);
                    acc.push_site_with_hwe(
                        self.positions[idx],
                        2,
                        first_base(&self.allele2[idx]),
                        first_base(&self.allele1[idx]),
                        [2 * hr + het, 2 * ha + het, 0, 0],
                        hr + het + ha,
                        het,
                        hr,
                        ha,
                        p,
                    );
                }
            })?;

            for (i, counts) in samples.into_iter().enumerate() {
                let [hr, het, ha] = options.order.orient(counts.map(u64::from));
                let called = hr + het + ha;
                acc.samples.n_hom_ref[i] = hr;
                acc.samples.n_het[i] = het;
                acc.samples.n_hom_alt[i] = ha;
                acc.samples.n_called[i] = called;
                acc.samples.n_missing[i] = n_sites as u64 - called;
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

        // Explicit sample selections and scans too long for u32 use u64 counters.
        let selected = selected.unwrap_or_else(|| (0..n_samp).collect());
        let sample_ids = selected.iter().map(|&i| self.samples[i].clone()).collect();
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
        let (indices, _masked) = self.select_variants(contig, region, options.callable)?;
        if populations.len() == 2 && !self.samples.is_empty() {
            let mut masks = vec![[0u64; 2]; self.samples.len().div_ceil(64)];
            for (i, p) in pop_map.into_iter().enumerate() {
                if p != usize::MAX {
                    // Match the even/odd interleave in genotype_planes.
                    masks[i / 64][p] |= 1 << (2 * (i % 32) + (i % 64) / 32);
                }
            }
            let mut results = Vec::new();
            self.packed_batches(&indices, |rows, batch| {
                results.resize(rows.len(), [[0u64; 3]; 2]);
                for_each_site(&mut results, batch, |out, row| {
                    #[cfg(target_arch = "x86_64")]
                    if std::arch::is_x86_feature_detected!("popcnt") {
                        // SAFETY: POPCNT support was checked at runtime.
                        *out = unsafe { population_counts_popcnt(row, &masks) };
                        return;
                    }
                    *out = population_counts(row, &masks);
                });

                for (&idx, totals) in rows.iter().zip(&results) {
                    let counts: [Counts; 2] = std::array::from_fn(|p| {
                        let [hr, het, ha] = options.order.orient(totals[p]);
                        let complete = hr + het + ha;
                        Counts {
                            alleles: [2 * hr + het, 2 * ha + het, 0, 0],
                            complete,
                            incomplete: populations[p].len() as u64 - complete,
                        }
                    });
                    emit(self.positions[idx], &counts);
                }
            })?;
            return Ok(indices.len());
        }
        let members: Vec<(usize, usize)> = pop_map
            .into_iter()
            .enumerate()
            .filter_map(|(s, p)| (p != usize::MAX).then_some((s, p)))
            .collect();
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Windows, io::Filter};
    use std::fs;

    fn assert_same_qc(a: QcSummary, b: QcSummary) {
        assert_eq!(a.sample_ids, b.sample_ids);
        assert_eq!(a.positions, b.positions);
        assert_eq!(a.samples.n_called, b.samples.n_called);
        assert_eq!(a.samples.n_missing, b.samples.n_missing);
        assert_eq!(a.samples.n_het, b.samples.n_het);
        assert_eq!(a.samples.n_hom_ref, b.samples.n_hom_ref);
        assert_eq!(a.samples.n_hom_alt, b.samples.n_hom_alt);
        assert_eq!(a.n_called, b.n_called);
        assert_eq!(a.n_het, b.n_het);
        assert_eq!(a.n_hom_ref, b.n_hom_ref);
        assert_eq!(a.n_hom_alt, b.n_hom_alt);
        for (x, y) in [
            (a.maf, b.maf),
            (a.observed_het, b.observed_het),
            (a.hwe_p, b.hwe_p),
        ] {
            assert!(
                x.into_iter()
                    .map(f64::to_bits)
                    .eq(y.into_iter().map(f64::to_bits))
            );
        }
        assert_eq!(a.transitions, b.transitions);
        assert_eq!(a.transversions, b.transversions);
        assert_eq!(a.excluded, b.excluded);
        assert_eq!(a.masked, b.masked);
        assert_eq!(a.genotype_chunks, b.genotype_chunks);
        assert_eq!(a.sfs_folded, b.sfs_folded);
        assert_eq!(a.watterson_theta.to_bits(), b.watterson_theta.to_bits());
        assert_eq!(a.tajima_d.to_bits(), b.tajima_d.to_bits());
    }

    #[test]
    fn packed_scans_match_decoded_rows() -> Result<()> {
        let region = Region {
            start: 1,
            end: 277,
            width: 40,
        };
        for n in [17usize, 62, 63, 65, 20_000] {
            let dir = tempfile::tempdir()?;
            let prefix = dir.path().join("panel");
            let fam: String = (0..n).map(|i| format!("F s{i} 0 0 0 0\n")).collect();
            let bim: String = (1..=region.end)
                .map(|i| format!("1 v{i} 0 {i} A G\n"))
                .collect();
            let mut bed = BED_MAGIC.to_vec();
            let mut state = 1u64;
            for site in 1..=region.end {
                for byte in 0..n.div_ceil(4) {
                    // Include arbitrary padding, counters reaching 255 and an all-missing row.
                    state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                    bed.push(if site == region.end {
                        0x55
                    } else if byte == 0 {
                        0
                    } else {
                        (state >> 56) as u8
                    });
                }
            }
            fs::write(prefix.with_extension("fam"), fam)?;
            fs::write(prefix.with_extension("bim"), bim)?;
            fs::write(prefix.with_extension("bed"), bed)?;
            let ds = PlinkDataset::open(prefix)?;
            let ids: Vec<_> = ds.samples.iter().map(String::as_str).collect();
            let query = RegionQuery {
                contig: "1",
                region,
                samples: None,
                filter: Filter::All,
            };
            for order in [PlinkOrder::CountA1, PlinkOrder::CountA2] {
                let callable = Callable::Intervals(&[(1, 67), (75, 255), (258, 277)]);
                let options = PlinkOptions { order, callable };
                let explicit = RegionQuery {
                    samples: Some(&ids),
                    ..query
                };
                assert_same_qc(
                    ds.qc_scan(&query, options)?,
                    ds.qc_scan(&explicit, options)?,
                );

                for (callable, exclude) in [(Callable::All, false), (callable, true)] {
                    let options = PlinkOptions { order, callable };
                    let mut groups = [Vec::new(), Vec::new()];
                    for (i, &id) in ids.iter().enumerate() {
                        if !exclude || i % 5 != 2 {
                            groups[usize::from(i < n / 2)].push(id);
                        }
                    }
                    let pops = groups.each_ref().map(Vec::as_slice);
                    let (indices, _) = ds.select_variants("1", region, callable)?;
                    let mut expected = Vec::new();
                    let mut windows = Vec::new();
                    let mut stream = Windows::with_mask(region, callable, |w| windows.push(w))?;
                    ds.stream_rows(&indices, order, |idx, row| {
                        let mut counts = [Counts::default(); 2];
                        for (i, &dosage) in row.iter().enumerate() {
                            if exclude && i % 5 == 2 {
                                continue;
                            }
                            let c = &mut counts[usize::from(i < n / 2)];
                            if dosage < 0 {
                                c.incomplete += 1;
                            } else {
                                c.complete += 1;
                                c.alleles[0] += 2 - dosage as u64;
                                c.alleles[1] += dosage as u64;
                            }
                        }
                        expected.push((ds.positions[idx], counts));
                        stream.push(ds.positions[idx], counts)
                    })?;
                    stream.finish();
                    let mut actual = Vec::new();
                    let emitted =
                        ds.multi_pop_counts("1", region, &pops, options, |pos, counts| {
                            actual.push((pos, [counts[0], counts[1]]))
                        })?;
                    assert_eq!(emitted, expected.len());
                    assert_eq!(actual, expected);
                    let mut scanned = Vec::new();
                    assert_eq!(
                        ds.scan_windows("1", region, pops, options, |w| scanned.push(w))?,
                        emitted
                    );
                    assert_eq!(scanned, windows);
                    for (a, b) in scanned.iter().zip(windows) {
                        assert_eq!(a.pi.map(f64::to_bits), b.pi.map(f64::to_bits));
                        assert_eq!(a.dxy.to_bits(), b.dxy.to_bits());
                        assert_eq!(a.numerator.to_bits(), b.numerator.to_bits());
                        assert_eq!(a.denominator.to_bits(), b.denominator.to_bits());
                    }
                }
            }
        }
        Ok(())
    }
}
