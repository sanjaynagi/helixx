//! Pure-Rust BCF v2.1 / v2.2 reader (`BCF\x02\x01` / `BCF\x02\x02`).
//!
//! Supports BGZF-compressed (via `flate2` under the `gzip` feature)
//! and uncompressed BCF files, automatic sibling `.csi` random-access seeking when available,
//! `load_dosages`, `qc_scan`, `multi_pop_counts`, and `scan_windows`.
use crate::{
    Callable, Counts, Region, Result, Window,
    io::{
        DosageBlock, Filter, QcAccumulator, QcSummary, Query, RegionQuery, SampleQc, SiteQc,
        detect_gzip, open_maybe_gzip, resolve_population_map, resolve_sample_indices,
        scan_windows_via,
    },
};
use std::{
    collections::HashMap,
    io::Read,
    path::{Path, PathBuf},
};

const BCF_MAGIC_21: [u8; 5] = *b"BCF\x02\x01";
const BCF_MAGIC_22: [u8; 5] = *b"BCF\x02\x02";

/// Options controlling BCF parsing and callable-interval masking.
#[derive(Debug, Clone, Copy, Default)]
pub struct BcfOptions<'a> {
    pub callable: Callable<'a>,
    /// When `true`, skip indels, MNPs, symbolic alleles, and sites with >4 alleles.
    pub skip_non_snps: bool,
}

/// Handle to a local BCF v2.1 / v2.2 file.
#[derive(Debug, Clone)]
pub struct BcfDataset {
    path: PathBuf,
    is_gzip: bool,
    contigs: Vec<String>,
    contig_lookup: HashMap<String, usize>,
    samples: Vec<String>,
    filter_ids: HashMap<u32, String>,
    pass_filter_id: Option<u32>,
    gt_fmt_id: Option<u32>,
    data_offset: u64,
    #[cfg(feature = "gzip")]
    csi_path: Option<PathBuf>,
}

fn read_u32(r: &mut impl Read) -> Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn read_u32_opt(r: &mut impl Read) -> Result<Option<u32>> {
    let mut b = [0u8; 4];
    let n = r.read(&mut b[..1])?;
    if n == 0 {
        return Ok(None);
    }
    r.read_exact(&mut b[1..])?;
    Ok(Some(u32::from_le_bytes(b)))
}

fn open_bcf_stream(path: &Path, is_gzip: bool, offset: u64) -> Result<Box<dyn Read>> {
    Ok(open_maybe_gzip(path, is_gzip, offset, "BGZF BCF")?)
}

#[cfg(all(feature = "parallel", feature = "gzip"))]
mod bgzf {
    use flate2::bufread::{GzDecoder, MultiGzDecoder};
    use rayon::prelude::*;
    use std::{
        fs::File,
        io::{self, BufRead, BufReader, Read, Seek, SeekFrom},
        path::Path,
    };

    // At most 8 MiB each of compressed and uncompressed data. Never trust
    // an ISIZE (or a deflate stream) to stay inside the BGZF size limit.
    const BLOCK_SIZE: usize = 65536;
    const BLOCKS: usize = 128;

    #[derive(Default)]
    struct Block {
        raw: Vec<u8>,
        data: Vec<u8>,
    }

    impl Block {
        fn read_frame(&mut self, input: &mut impl Read) -> io::Result<()> {
            // Standard BGZF has exactly one six-byte BC subfield. More
            // elaborate gzip headers are handled by the streaming decoder.
            self.raw.resize(18, 0);
            input.read_exact(&mut self.raw)?;
            if self.raw[..4] != [31, 139, 8, 4] || self.raw[10..16] != [6, 0, b'B', b'C', 2, 0] {
                return Err(io::ErrorKind::InvalidData.into());
            }
            let size = usize::from(u16::from_le_bytes([self.raw[16], self.raw[17]])) + 1;
            if size < 28 {
                return Err(io::ErrorKind::InvalidData.into());
            }
            self.raw.resize(size, 0);
            input.read_exact(&mut self.raw[18..])
        }

        fn inflate(&mut self) -> io::Result<()> {
            let n = u32::from_le_bytes(*self.raw.last_chunk().unwrap()) as usize;
            if n > BLOCK_SIZE {
                return Err(io::ErrorKind::InvalidData.into());
            }
            self.data.resize(n, 0);
            let mut decoder = GzDecoder::new(&self.raw[..]);
            decoder.read_exact(&mut self.data)?;
            // Reading to EOF verifies CRC and ISIZE. A long BSIZE must not
            // consume bytes from the following gzip member.
            if decoder.read(&mut [0])? != 0 || !decoder.into_inner().is_empty() {
                return Err(io::ErrorKind::InvalidData.into());
            }
            Ok(())
        }
    }

    pub(super) struct Reader {
        input: Option<BufReader<File>>,
        fallback: Option<MultiGzDecoder<BufReader<File>>>,
        blocks: Vec<Block>,
        next: usize,
        end: usize,
        offset: usize,
    }

    impl Reader {
        pub(super) fn open(path: &Path, compressed_offset: u64) -> io::Result<Self> {
            let mut file = File::open(path)?;
            file.seek(SeekFrom::Start(compressed_offset))?;
            Ok(Self {
                input: Some(BufReader::with_capacity(crate::io::READ_BUF_BYTES, file)),
                fallback: None,
                blocks: (0..BLOCKS).map(|_| Block::default()).collect(),
                next: 0,
                end: 0,
                offset: 0,
            })
        }

        fn read_batch(&mut self) -> io::Result<()> {
            let input = self.input.as_mut().unwrap();
            // Limit speculative work for short indexed queries.
            let limit = if self.end == 0 { 8 } else { BLOCKS };
            self.next = 0;
            self.end = 0;
            for block in &mut self.blocks[..limit] {
                if input.fill_buf()?.is_empty() {
                    break;
                }
                block.read_frame(input)?;
                self.end += 1;
            }
            self.blocks[..self.end]
                .par_iter_mut()
                .try_for_each(Block::inflate)
        }

        fn refill(&mut self) -> io::Result<()> {
            let start = self.input.as_mut().unwrap().stream_position()?;
            if self.read_batch().is_err() {
                // Replay the entire unpublished batch, including any valid
                // prefix. flate2 decides whether this is valid gzip.
                let mut input = self.input.take().unwrap();
                input.seek(SeekFrom::Start(start))?;
                self.fallback = Some(MultiGzDecoder::new(input));
            }
            Ok(())
        }
    }

    impl Read for Reader {
        fn read(&mut self, out: &mut [u8]) -> io::Result<usize> {
            if out.is_empty() {
                return Ok(0);
            }
            loop {
                if let Some(reader) = &mut self.fallback {
                    return reader.read(out);
                }
                if self.next == self.end {
                    self.refill()?;
                    if self.fallback.is_some() {
                        continue;
                    }
                    if self.end == 0 {
                        return Ok(0);
                    }
                }
                let block = &self.blocks[self.next].data;
                let n = out.len().min(block.len() - self.offset);
                out[..n].copy_from_slice(&block[self.offset..self.offset + n]);
                self.offset += n;
                if self.offset == block.len() {
                    self.next += 1;
                    self.offset = 0;
                }
                if n != 0 {
                    return Ok(n);
                }
            }
        }
    }
}

/// Extract `ID=<name>` and optional `IDX=<n>` from a BCF/VCF `##contig` / `##FILTER` / `##FORMAT` line,
/// respecting double-quoted values (e.g., `Description="a, IDX=99"`).
fn parse_header_kv_strict(line: &str) -> Result<(Option<String>, Option<u32>)> {
    let mut id = None;
    let mut idx = None;
    if let Some(start) = line.find('<')
        && let Some(end) = line.rfind('>')
        && end > start
    {
        let inner = &line[start + 1..end];
        let mut in_quotes = false;
        let mut escaped = false;
        let mut seg_start = 0usize;
        let mut bad_idx = false;
        let mut handle = |item: &str| {
            if let Some(v) = item.strip_prefix("ID=") {
                id = Some(v.to_owned());
            } else if let Some(v) = item.strip_prefix("IDX=") {
                match v.parse::<u32>() {
                    Ok(n) => idx = Some(n),
                    Err(_) => bad_idx = true,
                }
            }
        };
        for (i, ch) in inner.char_indices() {
            if escaped {
                escaped = false;
                continue;
            }
            if ch == '\\' && in_quotes {
                escaped = true;
            } else if ch == '"' {
                in_quotes = !in_quotes;
            } else if ch == ',' && !in_quotes {
                handle(&inner[seg_start..i]);
                seg_start = i + 1;
            }
        }
        handle(&inner[seg_start..]);
        if bad_idx {
            return Err("invalid IDX value in BCF header".into());
        }
    }
    Ok((id, idx))
}

fn parse_header_kv(line: &str) -> (Option<String>, Option<u32>) {
    parse_header_kv_strict(line).unwrap_or((None, None))
}

/// Read a BCF typed-value header byte: returns `(type_id, count, bytes_consumed)`.
fn read_typed_len(buf: &[u8], cur: &mut usize) -> Result<(u8, usize)> {
    let td = *buf.get(*cur).ok_or("truncated BCF typed descriptor")?;
    *cur += 1;
    let ty = td & 0x0f;
    let mut n = (td >> 4) as usize;
    if n == 15 {
        let len_td = *buf.get(*cur).ok_or("truncated BCF length descriptor")?;
        *cur += 1;
        n = match len_td {
            0x11 => {
                let raw = *buf.get(*cur).ok_or("truncated BCF int8 length")? as i8;
                let v = usize::try_from(raw).map_err(|_| "negative BCF int8 vector length")?;
                *cur += 1;
                v
            }
            0x12 => {
                let b = buf
                    .get(*cur..*cur + 2)
                    .ok_or("truncated BCF int16 length")?;
                *cur += 2;
                let raw = i16::from_le_bytes(b.try_into().unwrap());
                usize::try_from(raw).map_err(|_| "negative BCF int16 vector length")?
            }
            0x13 => {
                let b = buf
                    .get(*cur..*cur + 4)
                    .ok_or("truncated BCF int32 length")?;
                *cur += 4;
                let raw = i32::from_le_bytes(b.try_into().unwrap());
                usize::try_from(raw).map_err(|_| "negative BCF int32 vector length")?
            }
            _ => return Err("invalid BCF vector length type".into()),
        };
    }
    Ok((ty, n))
}

fn type_elem_size(ty: u8) -> Result<usize> {
    match ty {
        0 => Ok(0),
        1 | 7 => Ok(1),
        2 => Ok(2),
        3 | 5 => Ok(4),
        _ => Err(format!("unsupported BCF type id {ty}").into()),
    }
}

/// Decode a BCF typed integer dictionary key with fused scalar fast paths.
///
/// Optimized from `ideavolve` task `bcf_read_typed_int` (5.30× overall, 29.25× i8 scalars).
#[inline]
fn read_typed_int(buf: &[u8], cur: &mut usize) -> Result<u32> {
    let pos = *cur;
    if pos < buf.len() {
        let td = buf[pos];
        if td >> 4 == 0 {
            let _ = type_elem_size(td & 0x0f)?;
            *cur = pos + 1;
            return Ok(0);
        }
        let remaining = buf.len() - pos;
        match td {
            0x11 if remaining >= 2 => {
                let val = buf[pos + 1] as i8;
                if val < 0 {
                    return Err("negative or missing dictionary key in BCF".into());
                }
                *cur = pos + 2;
                return Ok(val as u32);
            }
            0x12 if remaining >= 3 => {
                let val = i16::from_le_bytes([buf[pos + 1], buf[pos + 2]]);
                if val < 0 {
                    return Err("negative or missing dictionary key in BCF".into());
                }
                *cur = pos + 3;
                return Ok(val as u32);
            }
            0x13 if remaining >= 5 => {
                let val =
                    i32::from_le_bytes([buf[pos + 1], buf[pos + 2], buf[pos + 3], buf[pos + 4]]);
                if val < 0 {
                    return Err("negative or missing dictionary key in BCF".into());
                }
                *cur = pos + 5;
                return Ok(val as u32);
            }
            _ => {}
        }
    }
    let (ty, n) = read_typed_len(buf, cur)?;
    if n == 0 {
        return Ok(0);
    }
    let elem = type_elem_size(ty)?;
    let total = n.checked_mul(elem).ok_or("BCF typed int size overflow")?;
    let end = cur
        .checked_add(total)
        .filter(|&e| e <= buf.len())
        .ok_or("truncated BCF typed int")?;
    let val = match ty {
        1 => buf[*cur] as i8 as i32,
        2 => i16::from_le_bytes([buf[*cur], buf[*cur + 1]]) as i32,
        3 => i32::from_le_bytes([buf[*cur], buf[*cur + 1], buf[*cur + 2], buf[*cur + 3]]),
        _ => return Err("expected integer dictionary key in BCF".into()),
    };
    *cur = end;
    if val < 0 {
        return Err("negative or missing dictionary key in BCF".into());
    }
    Ok(val as u32)
}

/// Skip a BCF typed value directly using fused length/size dispatch.
///
/// Optimized from `ideavolve` task `bcf_skip_typed_batch` (1.95× speedup).
#[inline]
fn skip_typed(buf: &[u8], cur: &mut usize) -> Result<()> {
    let len = buf.len();
    let mut pos = *cur;
    if pos >= len {
        return Err("truncated BCF typed descriptor".into());
    }
    let td = buf[pos];
    pos += 1;
    let ty = td & 0x0f;
    let mut n = (td >> 4) as usize;
    if n == 15 {
        let len_td = *buf.get(pos).ok_or("truncated BCF length descriptor")?;
        pos += 1;
        n = match len_td {
            0x11 => {
                let raw = *buf.get(pos).ok_or("truncated BCF int8 length")? as i8;
                pos += 1;
                usize::try_from(raw).map_err(|_| "negative BCF int8 vector length")?
            }
            0x12 => {
                let b = buf.get(pos..pos + 2).ok_or("truncated BCF int16 length")?;
                pos += 2;
                let raw = i16::from_le_bytes([b[0], b[1]]);
                usize::try_from(raw).map_err(|_| "negative BCF int16 vector length")?
            }
            0x13 => {
                let b = buf.get(pos..pos + 4).ok_or("truncated BCF int32 length")?;
                pos += 4;
                let raw = i32::from_le_bytes([b[0], b[1], b[2], b[3]]);
                usize::try_from(raw).map_err(|_| "negative BCF int32 vector length")?
            }
            _ => return Err("invalid BCF vector length type".into()),
        };
    }
    let remaining = len - pos;
    match ty {
        0 => {
            *cur = pos;
            Ok(())
        }
        1 | 7 => {
            if n > remaining {
                return Err("truncated BCF typed payload".into());
            }
            *cur = pos + n;
            Ok(())
        }
        2 => {
            if n > (remaining >> 1) {
                return Err("truncated BCF typed payload".into());
            }
            *cur = pos + (n * 2);
            Ok(())
        }
        3 | 5 => {
            if n > (remaining >> 2) {
                return Err("truncated BCF typed payload".into());
            }
            *cur = pos + (n * 4);
            Ok(())
        }
        _ => Err(format!("unsupported BCF type id {ty}").into()),
    }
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

#[inline]
fn decode_bcf_gt_elem(raw: i8) -> (bool, i8) {
    // Returns (is_end, allele_idx) where -1 = missing.
    let u = raw as u8;
    if u == 0x81 {
        return (true, -2); // BCF END_OF_VECTOR
    }
    if u == 0x80 {
        return (false, -1); // BCF int8 missing sentinel
    }
    let val = u >> 1;
    if val == 0 {
        (false, -1)
    } else {
        (false, (val - 1) as i8)
    }
}

/// Decode a BCF `int8` GT payload into `out` (`-1` missing, `-2` END_OF_VECTOR).
/// Returns `true` if any `0x81` (`END_OF_VECTOR`) byte was seen, so the caller
/// can propagate `-2` to remaining alleles within each sample.
///
/// Optimized from `ideavolve` task `bcf_decode_gt_batch` (10.76× NEON).
fn decode_bcf_gt_batch(payload: &[u8], out: &mut [i8]) -> bool {
    assert_eq!(payload.len(), out.len());
    let len = payload.len();
    let mut i = 0usize;
    let mut saw_end: bool;

    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        saw_end = false;
    }

    #[cfg(target_arch = "aarch64")]
    {
        use core::arch::aarch64::*;
        unsafe {
            let v_end = vdupq_n_u8(0x81);
            let v_miss = vdupq_n_u8(0x80);
            let v_one = vdupq_n_u8(1);
            let v_neg1 = vdupq_n_u8(0xff);
            let v_neg2 = vdupq_n_u8(0xfe);
            let mut any_end = vdupq_n_u8(0);
            let src = payload.as_ptr();
            let dst = out.as_mut_ptr() as *mut u8;

            while len - i >= 64 {
                // SAFETY: `len - i >= 64` guarantees 64 readable bytes in `src` and 64 writable bytes in `dst`.
                for off in [0usize, 16, 32, 48] {
                    let input = vld1q_u8(src.add(i + off));
                    let end_mask = vceqq_u8(input, v_end);
                    let miss_mask = vceqq_u8(input, v_miss);
                    any_end = vorrq_u8(any_end, end_mask);
                    let mut allele = vsubq_u8(vshrq_n_u8::<1>(input), v_one);
                    allele = vbslq_u8(miss_mask, v_neg1, allele);
                    allele = vbslq_u8(end_mask, v_neg2, allele);
                    vst1q_u8(dst.add(i + off), allele);
                }
                i += 64;
            }
            while len - i >= 16 {
                // SAFETY: `len - i >= 16` guarantees 16 readable bytes in `src` and 16 writable bytes in `dst`.
                let input = vld1q_u8(src.add(i));
                let end_mask = vceqq_u8(input, v_end);
                let miss_mask = vceqq_u8(input, v_miss);
                any_end = vorrq_u8(any_end, end_mask);
                let mut allele = vsubq_u8(vshrq_n_u8::<1>(input), v_one);
                allele = vbslq_u8(miss_mask, v_neg1, allele);
                allele = vbslq_u8(end_mask, v_neg2, allele);
                vst1q_u8(dst.add(i), allele);
                i += 16;
            }
            saw_end = vmaxvq_u8(any_end) != 0;
        }
    }

    #[cfg(target_arch = "x86_64")]
    {
        #[target_feature(enable = "avx2")]
        unsafe fn decode_avx2(payload: &[u8], out: &mut [i8]) -> (usize, bool) {
            use core::arch::x86_64::*;
            let len = payload.len();
            let mut idx = 0usize;
            let v_end = _mm256_set1_epi8(0x81_u8 as i8);
            let v_miss = _mm256_set1_epi8(0x80_u8 as i8);
            let v_one = _mm256_set1_epi8(1);
            let v_neg1 = _mm256_set1_epi8(-1);
            let v_neg2 = _mm256_set1_epi8(-2);
            let v_7f = _mm256_set1_epi8(0x7f);
            let mut any_end = _mm256_setzero_si256();
            let src = payload.as_ptr();
            let dst = out.as_mut_ptr();
            while len - idx >= 32 {
                // SAFETY: `len - idx >= 32` guarantees 32 readable/writable bytes.
                unsafe {
                    let input = _mm256_loadu_si256(src.add(idx).cast());
                    let end_mask = _mm256_cmpeq_epi8(input, v_end);
                    let miss_mask = _mm256_cmpeq_epi8(input, v_miss);
                    any_end = _mm256_or_si256(any_end, end_mask);
                    let shifted = _mm256_and_si256(_mm256_srli_epi16(input, 1), v_7f);
                    let mut allele = _mm256_sub_epi8(shifted, v_one);
                    allele = _mm256_blendv_epi8(allele, v_neg1, miss_mask);
                    allele = _mm256_blendv_epi8(allele, v_neg2, end_mask);
                    _mm256_storeu_si256(dst.add(idx).cast(), allele);
                }
                idx += 32;
            }
            (idx, _mm256_movemask_epi8(any_end) != 0)
        }
        if is_x86_feature_detected!("avx2") {
            // SAFETY: runtime-verified `avx2` support above.
            let (done, found_end) = unsafe { decode_avx2(payload, out) };
            i = done;
            saw_end = found_end;
        } else {
            saw_end = false;
        }
    }

    while i < len {
        let (is_end, a) = decode_bcf_gt_elem(payload[i] as i8);
        saw_end |= is_end;
        out[i] = a;
        i += 1;
    }
    saw_end
}

// Grow on demand rather than allocating gigabytes for a corrupt length
// prefix. Reuse the high-water mark across records and batches.
fn read_field(
    reader: &mut impl Read,
    buf: &mut Vec<u8>,
    mut start: usize,
    end: usize,
) -> Result<()> {
    while end > buf.len() {
        buf.resize(end.min(buf.len() + 65536), 0);
        reader.read_exact(&mut buf[start..])?;
        start = buf.len();
    }
    reader.read_exact(&mut buf[start..end])?;
    Ok(())
}

fn decode_gt(
    indiv: &[u8],
    n_fmt: usize,
    gt_key: u32,
    n_sample_raw: usize,
    calls: &mut Vec<i8>,
) -> Result<usize> {
    // Locate GT inside `indiv`.
    let mut icur = 0usize;
    for _ in 0..n_fmt {
        let fmt_id = read_typed_int(indiv, &mut icur)?;
        let (ty, n_per_sample) = read_typed_len(indiv, &mut icur)?;
        let esz = type_elem_size(ty)?;
        let total = n_per_sample
            .checked_mul(n_sample_raw)
            .and_then(|x| x.checked_mul(esz))
            .ok_or("BCF FORMAT field size overflow")?;
        let end = icur
            .checked_add(total)
            .ok_or("BCF FORMAT field size overflow")?;
        let payload = indiv.get(icur..end).ok_or("truncated BCF FORMAT payload")?;
        icur = end;
        if fmt_id == gt_key {
            if ty != 1 {
                return Err("expected int8 GT encoding in BCF".into());
            }
            let ploidy = n_per_sample;
            calls.resize(n_sample_raw * ploidy, -1);
            let saw_end = decode_bcf_gt_batch(payload, calls);
            if saw_end && ploidy > 1 {
                for sample in calls.chunks_exact_mut(ploidy) {
                    if let Some(pos) = sample.iter().position(|&a| a == -2) {
                        sample[pos + 1..].fill(-2);
                    }
                }
            }
            return Ok(ploidy);
        }
    }
    Err("BCF record is missing GT in FORMAT".into())
}

// Only individual fields survive the serial position/filter checks. Offsets
// remain valid if the backing buffer grows, even across BGZF boundaries.
struct Record {
    pos: u64,
    n_allele: usize,
    ref_b: u8,
    alt_b: u8,
    n_fmt: usize,
    indiv: std::ops::Range<usize>,
    error: Option<Box<dyn std::error::Error + Send + Sync>>,
}

#[derive(Default)]
struct RecordBatch {
    records: Vec<Record>,
    data: Vec<u8>,
    used: usize,
}

const BATCH_BYTES: usize = 8 * 1024 * 1024;

struct Decoder<S, T> {
    states: Vec<S>,
    output: Vec<T>,
    width: usize,
}

impl<S: Send, T: Clone + Default + Send> Decoder<S, T> {
    fn new(width: usize, state_bytes: usize, init: impl Fn() -> S) -> Self {
        // Limit replicated sample counters even for very wide cohorts.
        #[cfg(feature = "parallel")]
        let lanes = (4 * rayon::current_num_threads()).min(64);
        #[cfg(not(feature = "parallel"))]
        let lanes = 1;
        let lanes = lanes.min((BATCH_BYTES / state_bytes.max(1)).max(1));
        Self {
            states: (0..lanes).map(|_| init()).collect(),
            output: Vec::new(),
            width,
        }
    }

    fn run(
        &mut self,
        batch: &mut RecordBatch,
        gt_key: u32,
        n_samples: usize,
        compute: &(impl Fn(&mut S, &Record, &[i8], usize, &mut [T]) -> Result<()> + Sync),
        emit: &mut impl FnMut(&Record, &[T]),
    ) -> Result<()> {
        if batch.records.is_empty() {
            return Ok(());
        }
        let width = self.width;
        #[cfg(feature = "parallel")]
        let chunk = batch.records.len().div_ceil(self.states.len());
        self.output
            .resize(batch.records.len() * width, T::default());
        let data = &batch.data;
        let work = |((sites, rows), state): ((&mut [Record], &mut [T]), &mut S)| {
            let mut calls = Vec::new();
            for (site, row) in sites.iter_mut().zip(rows.chunks_mut(width)) {
                let indiv = &data[site.indiv.clone()];
                let result = decode_gt(indiv, site.n_fmt, gt_key, n_samples, &mut calls)
                    .and_then(|ploidy| compute(state, site, &calls, ploidy, row));
                if let Err(err) = result {
                    site.error = Some(err);
                    break;
                }
            }
        };
        #[cfg(feature = "parallel")]
        {
            use rayon::prelude::*;
            batch
                .records
                .par_chunks_mut(chunk)
                .zip(self.output.par_chunks_mut(chunk * width))
                .zip(&mut self.states)
                .for_each(work);
        }
        #[cfg(not(feature = "parallel"))]
        work(((&mut batch.records, &mut self.output), &mut self.states[0]));

        // Keep callbacks on the caller thread and report the first failure in
        // file order, including all successful callbacks before that failure.
        for (site, row) in batch.records.drain(..).zip(self.output.chunks(width)) {
            if let Some(err) = site.error {
                return Err(err);
            }
            emit(&site, row);
        }
        batch.used = 0;
        Ok(())
    }
}

// After the range check every pair is a complete, biallelic diploid.
// Updating contiguous counters avoids per-allele branches in the common
// all-samples scan. Missing, padded and invalid calls still go through observe.
fn dense_diploid_qc(calls: &[i8], samples: &mut SampleQc) -> SiteQc {
    let mut het = 0;
    let mut hom_alt = 0;
    let (pairs, _) = calls.as_chunks::<2>();
    for (i, &[a, b]) in pairs.iter().enumerate() {
        let h = (a ^ b) as u64;
        let alt = (a & b) as u64;
        samples.n_called[i] += 1;
        samples.n_het[i] += h;
        samples.n_hom_alt[i] += alt;
        samples.n_hom_ref[i] += 1 - h - alt;
        het += h;
        hom_alt += alt;
    }
    let called = pairs.len() as u64;
    let hom_ref = called - het - hom_alt;
    SiteQc {
        ac: [hom_ref * 2 + het, hom_alt * 2 + het, 0, 0],
        called,
        het,
        hom_ref,
        hom_alt,
        diploid: true,
    }
}

fn merge_samples(dst: &mut SampleQc, src: SampleQc) {
    for (out, counts) in [
        (&mut dst.n_called, src.n_called),
        (&mut dst.n_missing, src.n_missing),
        (&mut dst.n_het, src.n_het),
        (&mut dst.n_hom_ref, src.n_hom_ref),
        (&mut dst.n_hom_alt, src.n_hom_alt),
    ] {
        for (total, n) in out.iter_mut().zip(counts) {
            *total += n;
        }
    }
}

impl BcfDataset {
    /// Open a BCF v2.1 / v2.2 file (BGZF-compressed or uncompressed) and parse its header.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        let is_gzip = detect_gzip(&path)?;
        let mut r = open_bcf_stream(&path, is_gzip, 0)?;

        let mut magic = [0u8; 5];
        r.read_exact(&mut magic)?;
        if magic != BCF_MAGIC_21 && magic != BCF_MAGIC_22 {
            return Err("invalid BCF magic bytes (expected BCF\\x02\\x01 or BCF\\x02\\x02)".into());
        }
        let l_text = read_u32(&mut r)? as usize;
        let mut text = vec![0u8; l_text];
        r.read_exact(&mut text)?;
        let header_str = std::str::from_utf8(&text)
            .map_err(|_| "non-UTF-8 BCF header text")?
            .trim_end_matches('\0');

        let mut contigs = Vec::new();
        let mut contig_lookup = HashMap::new();
        let mut used_rids: HashMap<usize, String> = HashMap::new();
        let mut next_rid = 0usize;
        let mut samples = Vec::new();
        let mut filter_ids = HashMap::new();
        // BCF v2.2 shares a single deduplicated BCF_DT_ID dictionary across FILTER/INFO/FORMAT,
        // with index 0 implicitly reserved for "PASS".
        let mut id_to_idx: HashMap<String, u32> = HashMap::new();
        id_to_idx.insert("PASS".to_owned(), 0);
        let mut pass_filter_id = Some(0);
        let mut gt_fmt_id = None;
        filter_ids.insert(0, "PASS".to_owned());
        let mut next_idx = 1u32;

        let mut register_id = |name: Option<&str>, explicit: Option<u32>| -> u32 {
            let idx = if let Some(ex) = explicit {
                ex
            } else if let Some(n) = name
                && let Some(&existing) = id_to_idx.get(n)
            {
                existing
            } else {
                next_idx
            };
            if let Some(n) = name {
                id_to_idx.entry(n.to_owned()).or_insert(idx);
            }
            next_idx = next_idx.max(idx.saturating_add(1));
            idx
        };

        for line in header_str.lines() {
            if let Some(rest) = line.strip_prefix("##contig=") {
                let (id, explicit) = parse_header_kv_strict(rest)?;
                if let Some(name) = id {
                    let rid = match explicit {
                        Some(idx) => {
                            if idx > i32::MAX as u32 {
                                return Err(format!(
                                    "BCF contig IDX {idx} exceeds i32::MAX for '{name}'"
                                )
                                .into());
                            }
                            idx as usize
                        }
                        None => next_rid,
                    };
                    let is_new = match contig_lookup.entry(name.clone()) {
                        std::collections::hash_map::Entry::Vacant(e) => {
                            e.insert(rid);
                            true
                        }
                        std::collections::hash_map::Entry::Occupied(e) => {
                            if *e.get() != rid {
                                return Err(
                                    format!("conflicting BCF IDX for contig '{name}'").into()
                                );
                            }
                            false
                        }
                    };
                    if let Some(prev_name) = used_rids.insert(rid, name.clone())
                        && prev_name != name
                    {
                        return Err(format!(
                            "duplicate BCF contig IDX {rid} for '{prev_name}' and '{name}'"
                        )
                        .into());
                    }
                    next_rid = next_rid.max(rid.saturating_add(1));
                    if is_new {
                        contigs.push(name);
                    }
                }
            } else if let Some(rest) = line.strip_prefix("##FILTER=") {
                let (id, explicit) = parse_header_kv(rest);
                let idx = register_id(id.as_deref(), explicit);
                if let Some(name) = id {
                    if name == "PASS" {
                        pass_filter_id = Some(idx);
                    }
                    filter_ids.insert(idx, name);
                }
            } else if let Some(rest) = line.strip_prefix("##FORMAT=") {
                let (id, explicit) = parse_header_kv(rest);
                let idx = register_id(id.as_deref(), explicit);
                if id.as_deref() == Some("GT") {
                    gt_fmt_id = Some(idx);
                }
            } else if let Some(rest) = line.strip_prefix("##INFO=") {
                let (id, explicit) = parse_header_kv(rest);
                let _ = register_id(id.as_deref(), explicit);
            } else if line.starts_with("#CHROM\t") || line == "#CHROM" {
                let fields: Vec<&str> = line.split('\t').collect();
                if fields.len() > 9 {
                    samples.extend(fields[9..].iter().map(|&s| s.to_owned()));
                }
            }
        }

        #[cfg(feature = "gzip")]
        let csi_path = {
            let mut p = path.as_os_str().to_os_string();
            p.push(".csi");
            let c = PathBuf::from(p);
            (is_gzip && c.try_exists().unwrap_or(false)).then_some(c)
        };

        Ok(Self {
            path,
            is_gzip,
            contigs,
            contig_lookup,
            samples,
            filter_ids,
            pass_filter_id,
            gt_fmt_id,
            data_offset: 9 + l_text as u64,
            #[cfg(feature = "gzip")]
            csi_path,
        })
    }

    pub fn samples(&self) -> &[String] {
        &self.samples
    }
    pub fn contigs(&self) -> &[String] {
        &self.contigs
    }
    pub fn has_index(&self) -> bool {
        #[cfg(feature = "gzip")]
        {
            self.csi_path.is_some()
        }
        #[cfg(not(feature = "gzip"))]
        {
            false
        }
    }

    fn scan_records<S: Send, T: Clone + Default + Send>(
        &self,
        q: &RegionQuery<'_>,
        options: BcfOptions<'_>,
        decoder: &mut Decoder<S, T>,
        compute: impl Fn(&mut S, &Record, &[i8], usize, &mut [T]) -> Result<()> + Sync,
        mut emit: impl FnMut(&Record, &[T]),
    ) -> Result<(usize, usize)> {
        let region = q.region;
        let contig = q.contig;
        options.callable.validate()?;
        if region.start == 0 || region.end < region.start {
            return Err("invalid region".into());
        }
        let Some(&target_rid) = self.contig_lookup.get(contig) else {
            return Err(format!("unknown contig {contig}").into());
        };
        let gt_key = self
            .gt_fmt_id
            .ok_or("BCF header is missing FORMAT/GT definition")?;

        #[cfg(feature = "gzip")]
        let voff = if let Some(ref csi) = self.csi_path
            && let Ok(index) = crate::vcf::index::RegionIndex::open(csi)
        {
            let ranges = index.query_tid(target_rid, region.start, region.end);
            if ranges.is_empty() {
                return Ok((0, 0));
            }
            Some(ranges[0].0)
        } else {
            None
        };
        #[cfg(not(feature = "gzip"))]
        let voff: Option<u64> = None;
        let mut reader = self.record_reader(voff)?;
        let mut batch = RecordBatch::default();
        let max_records = (BATCH_BYTES / (decoder.width * size_of::<T>()).max(1)).clamp(1, 8192);
        let mut flush = |batch: &mut RecordBatch| {
            decoder.run(batch, gt_key, self.samples.len(), &compute, &mut emit)
        };
        let result = self.read_records(
            &mut reader,
            q,
            options,
            target_rid,
            voff.is_some(),
            max_records,
            &mut batch,
            &mut flush,
        );
        // A bad or truncated later record must not hide earlier GT errors.
        flush(&mut batch)?;
        result
    }

    fn record_reader(&self, voff: Option<u64>) -> Result<Box<dyn Read>> {
        #[cfg(all(feature = "gzip", feature = "parallel"))]
        if self.is_gzip {
            let (offset, skip) = voff.map_or((0, self.data_offset), |v| (v >> 16, v & 0xffff));
            let mut reader = bgzf::Reader::open(&self.path, offset)?;
            std::io::copy(&mut (&mut reader).take(skip), &mut std::io::sink())?;
            return Ok(Box::new(reader));
        }
        #[cfg(all(feature = "gzip", not(feature = "parallel")))]
        if let Some(offset) = voff {
            return Ok(Box::new(crate::vcf::index::open_bgzf_at(
                &self.path, offset,
            )?));
        }
        #[cfg(not(feature = "gzip"))]
        let _ = voff;
        let mut reader = open_bcf_stream(&self.path, self.is_gzip, self.data_offset)?;
        if self.is_gzip {
            std::io::copy(
                &mut (&mut reader).take(self.data_offset),
                &mut std::io::sink(),
            )?;
        }
        Ok(reader)
    }

    #[allow(clippy::too_many_arguments)]
    fn read_records(
        &self,
        reader: &mut impl Read,
        q: &RegionQuery<'_>,
        options: BcfOptions<'_>,
        target_rid: usize,
        used_index: bool,
        max_records: usize,
        batch: &mut RecordBatch,
        flush: &mut impl FnMut(&mut RecordBatch) -> Result<()>,
    ) -> Result<(usize, usize)> {
        let (contig, region, filter) = (q.contig, q.region, q.filter);
        let mut shared = Vec::new();
        let mut excluded = 0usize;
        let mut masked = 0usize;
        let mut prev_pos = 0u64;
        let mut prev_kept = 0u64;

        loop {
            let Some(l_shared_u32) = read_u32_opt(reader)? else {
                break;
            };
            let l_shared = l_shared_u32 as usize;
            let l_indiv = read_u32(reader)? as usize;
            if batch.records.len() == max_records
                || batch.used.saturating_add(l_indiv) > BATCH_BYTES
            {
                flush(batch)?;
            }
            let end = batch
                .used
                .checked_add(l_indiv)
                .ok_or("BCF record size overflow")?;
            read_field(reader, &mut shared, 0, l_shared)?;
            let shared = &shared[..l_shared];
            read_field(reader, &mut batch.data, batch.used, end)?;

            if l_shared < 24 {
                return Err("truncated BCF shared record header".into());
            }
            let rid = i32::from_le_bytes(shared[0..4].try_into().unwrap());
            let pos0 = i32::from_le_bytes(shared[4..8].try_into().unwrap());
            let n_allele = u16::from_le_bytes(shared[18..20].try_into().unwrap()) as usize;
            let n_sample_raw = u32::from_le_bytes([shared[20], shared[21], shared[22], 0]) as usize;
            let n_fmt = shared[23] as usize;

            if rid < 0 || rid as usize != target_rid {
                if used_index && prev_pos > 0 {
                    break;
                }
                continue;
            }
            if pos0 < 0 {
                return Err("negative BCF variant position".into());
            }
            let pos = (pos0 as u64) + 1;
            if pos < prev_pos {
                return Err(format!("unsorted positions on contig {contig}").into());
            }
            prev_pos = pos;
            if pos > region.end {
                break;
            }
            if pos < region.start {
                continue;
            }
            if n_sample_raw != self.samples.len() {
                return Err("BCF record sample count does not match header".into());
            }
            if !options.callable.contains(pos) {
                masked += 1;
                continue;
            }

            // Parse ID + alleles + FILTER inside `shared`.
            let mut cur = 24usize;
            skip_typed(shared, &mut cur)?; // ID
            let mut seen_mask = 0u8;
            let mut is_snp = (1..=4).contains(&n_allele);
            let mut ref_b = 0u8;
            let mut alt_b = 0u8;
            for ai in 0..n_allele {
                let (ty, len) = read_typed_len(shared, &mut cur)?;
                if ty != 7 {
                    return Err("expected string allele in BCF".into());
                }
                let allele = shared.get(cur..cur + len).ok_or("truncated BCF allele")?;
                cur += len;
                if len != 1 {
                    is_snp = false;
                } else if let Some(bit) = base_bit(allele[0]) {
                    if seen_mask & bit != 0 {
                        is_snp = false;
                    }
                    seen_mask |= bit;
                    if ai == 0 {
                        ref_b = allele[0];
                    } else if ai == 1 {
                        alt_b = allele[0];
                    }
                } else {
                    is_snp = false;
                }
            }
            // FILTER
            let (f_ty, f_n) = read_typed_len(shared, &mut cur)?;
            let mut passed = matches!(filter, Filter::All);
            if matches!(filter, Filter::Pass) {
                let pass_id = self
                    .pass_filter_id
                    .ok_or("BCF PASS filtering requires PASS in header")?;
                let mut f_ok = f_n == 1;
                if f_n == 1 {
                    let fid_i = match f_ty {
                        1 => *shared.get(cur).ok_or("truncated BCF filter")? as i8 as i32,
                        2 => {
                            let b = shared.get(cur..cur + 2).ok_or("truncated BCF filter")?;
                            i16::from_le_bytes(b.try_into().unwrap()) as i32
                        }
                        3 => {
                            let b = shared.get(cur..cur + 4).ok_or("truncated BCF filter")?;
                            i32::from_le_bytes(b.try_into().unwrap())
                        }
                        _ => {
                            f_ok = false;
                            -1
                        }
                    };
                    if fid_i < 0 {
                        f_ok = false;
                    }
                    let fid = fid_i.max(0) as u32;
                    passed = f_ok
                        && (fid == pass_id
                            || self.filter_ids.get(&fid).map(String::as_str) == Some("PASS"));
                }
            }
            if !passed {
                excluded += 1;
                continue;
            }
            if !is_snp {
                if options.skip_non_snps {
                    excluded += 1;
                    continue;
                }
                return Err("expected biallelic/multiallelic uppercase A/C/G/T SNP in BCF".into());
            }
            if pos <= prev_kept {
                return Err("duplicate retained positions".into());
            }
            prev_kept = pos;

            batch.records.push(Record {
                pos,
                n_allele,
                ref_b,
                alt_b,
                n_fmt,
                indiv: batch.used..end,
                error: None,
            });
            batch.used = end;
        }
        Ok((excluded, masked))
    }

    /// Load diploid biallelic dosages (`0, 1, 2`, `-1` missing) from a BCF region.
    pub fn load_dosages(
        &self,
        q: &RegionQuery<'_>,
        options: BcfOptions<'_>,
    ) -> Result<DosageBlock> {
        let selected = resolve_sample_indices(&self.samples, q.samples)?;
        let n_sel = selected.len();
        let sample_ids: Vec<String> = selected.iter().map(|&i| self.samples[i].clone()).collect();
        let mut positions = Vec::new();
        let mut dosages = Vec::new();
        self.scan_records(
            q,
            options,
            &mut Decoder::new(n_sel.max(1), 0, || ()),
            |_, _, calls, ploidy, row| {
                if ploidy != 2 {
                    return Err("load_dosages requires diploid BCF records (ploidy == 2)".into());
                }
                for (out, &src_s) in row.iter_mut().zip(&selected) {
                    let a = calls[src_s * 2];
                    let b = calls[src_s * 2 + 1];
                    *out = if (a == 0 || a == 1) && (b == 0 || b == 1) {
                        a + b
                    } else {
                        -1
                    };
                }
                Ok(())
            },
            |site, row| {
                positions.push(site.pos);
                dosages.extend_from_slice(&row[..n_sel]);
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

    /// Single-pass sample and variant QC scan over a BCF region.
    pub fn qc_scan(&self, q: &RegionQuery<'_>, options: BcfOptions<'_>) -> Result<QcSummary> {
        let selected = resolve_sample_indices(&self.samples, q.samples)?;
        let sample_ids: Vec<String> = selected.iter().map(|&i| self.samples[i].clone()).collect();
        let mut acc = QcAccumulator::new(sample_ids);
        let mut n_records = 0usize;
        let mut decoder = Decoder::new(1, selected.len() * 5 * size_of::<u64>(), || {
            SampleQc::new(selected.len())
        });
        let (excluded, masked) = self.scan_records(
            q,
            options,
            &mut decoder,
            |samples, site, calls, ploidy, row| {
                let qc = if q.samples.is_none()
                    && ploidy == 2
                    && site.n_allele == 2
                    && calls.iter().fold(0u8, |bits, &a| bits | a as u8) <= 1
                {
                    dense_diploid_qc(calls, samples)
                } else {
                    let mut qc = SiteQc::default();
                    for (out_s, &src_s) in selected.iter().enumerate() {
                        let call = &calls[src_s * ploidy..(src_s + 1) * ploidy];
                        qc.observe::<false>(call, site.n_allele, samples, out_s)?;
                    }
                    qc
                };
                // Match QcAccumulator::push_site, including effective ploidy.
                let hwe = if site.n_allele == 2 && qc.diploid && qc.ac[0] + qc.ac[1] > 0 {
                    crate::diversity::hwe_exact_test(qc.het, qc.hom_ref, qc.hom_alt)
                } else {
                    f64::NAN
                };
                row[0] = (qc, hwe);
                Ok(())
            },
            |site, row| {
                let (qc, hwe) = row[0];
                acc.push_site_with_hwe(
                    site.pos,
                    site.n_allele,
                    site.ref_b,
                    site.alt_b,
                    qc.ac,
                    qc.called,
                    qc.het,
                    qc.hom_ref,
                    qc.hom_alt,
                    hwe,
                );
                n_records += 1;
            },
        )?;
        for samples in decoder.states {
            merge_samples(&mut acc.samples, samples);
        }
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
        options: BcfOptions<'_>,
        mut emit: impl FnMut(u64, &[Counts]),
    ) -> Result<usize> {
        let selected: Vec<_> = resolve_population_map(&self.samples, populations)?
            .into_iter()
            .enumerate()
            .filter(|&(_, p)| p != usize::MAX)
            .collect();
        let mut emitted = 0usize;
        self.scan_records(
            &RegionQuery {
                contig,
                region,
                filter,
                samples: None,
            },
            options,
            &mut Decoder::new(populations.len(), 0, || ()),
            |_, site, calls, ploidy, counts| {
                counts.fill(Counts::default());
                for &(s, p_idx) in &selected {
                    counts[p_idx].add_scalar(
                        &calls[s * ploidy..(s + 1) * ploidy],
                        ploidy,
                        site.n_allele,
                    )?;
                }
                Ok(())
            },
            |site, counts| {
                emit(site.pos, counts);
                emitted += 1;
            },
        )?;
        Ok(emitted)
    }

    /// Compute windowed π, Dxy, and Hudson's FST for two disjoint populations in one pass.
    pub fn scan_windows(
        &self,
        q: &Query<'_>,
        options: BcfOptions<'_>,
        emit: impl FnMut(Window),
    ) -> Result<usize> {
        scan_windows_via(
            q.region,
            options.callable,
            emit,
            Some(format!("bcf scan ({})", q.contig)),
            |on_site| {
                self.multi_pop_counts(
                    q.contig,
                    q.region,
                    &[q.populations[0], q.populations[1]],
                    q.filter,
                    options,
                    |pos, counts| on_site(pos, counts),
                )
            },
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture() -> Vec<u8> {
        let header = b"##fileformat=VCFv4.2\n##contig=<ID=X,IDX=5>\n\
            ##FORMAT=<ID=GT,IDX=7>\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\ta\tb\n\0";
        let mut data = BCF_MAGIC_22.to_vec();
        data.extend_from_slice(&(header.len() as u32).to_le_bytes());
        data.extend_from_slice(header);
        data
    }

    fn record(data: &mut Vec<u8>, pos: u32, gt: [u8; 4]) {
        data.extend_from_slice(&31u32.to_le_bytes());
        data.extend_from_slice(&7u32.to_le_bytes());
        data.extend_from_slice(&5u32.to_le_bytes());
        data.extend_from_slice(&(pos - 1).to_le_bytes());
        data.extend_from_slice(&[1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 0, 2, 0, 0, 1]);
        data.extend_from_slice(&[0x07, 0x17, b'A', 0x17, b'G', 0x11, 0]);
        data.extend_from_slice(&[0x11, 7, 0x21]);
        data.extend_from_slice(&gt);
    }

    fn query() -> RegionQuery<'static> {
        RegionQuery {
            contig: "X",
            region: Region {
                start: 1,
                end: 10000,
                width: 1000,
            },
            filter: Filter::Pass,
            samples: Some(&["b", "a"]),
        }
    }

    #[test]
    fn ordered_batches_preserve_qc_masks_and_first_error() -> Result<()> {
        let tmp = tempfile::NamedTempFile::new()?;
        let mut data = fixture();
        for pos in 1..=8192 {
            record(&mut data, pos, [2, 4, 4, 4]);
        }
        record(&mut data, 8193, [4, 0x81, 0, 0]);
        record(&mut data, 8194, [2, 2, 2, 2]);
        let filter = data.len() - 8;
        data[filter] = 1;
        record(&mut data, 8195, [2, 2, 2, 2]);
        std::fs::write(tmp.path(), &data)?;
        let ds = BcfDataset::open(tmp.path())?;
        let q = query();
        let opts = BcfOptions {
            callable: Callable::Intervals(&[(1, 8194)]),
            skip_non_snps: true,
        };
        let qc = ds.qc_scan(&q, opts)?;
        let all = ds.qc_scan(&RegionQuery { samples: None, ..q }, opts)?;
        assert_eq!(all.samples.n_hom_alt, [1, 8192]);
        assert_eq!(all.samples.n_het, [8192, 0]);
        assert_eq!(all.n_called, qc.n_called);
        assert_eq!(all.n_het, qc.n_het);
        assert_eq!(all.hwe_p[..8192], qc.hwe_p[..8192]);
        assert!(all.hwe_p[8192].is_nan());
        assert_eq!(qc.positions, (1..=8193).collect::<Vec<_>>());
        assert_eq!((qc.masked, qc.excluded), (1, 1));
        assert_eq!(qc.samples.n_called, [8192, 8193]);
        assert_eq!(qc.samples.n_missing, [1, 0]);
        assert_eq!(qc.samples.n_het, [0, 8192]);
        assert_eq!(qc.samples.n_hom_alt, [8192, 1]);
        assert!(qc.hwe_p[..8192].iter().all(|&p| p == 1.0));
        assert!(qc.hwe_p[8192].is_nan());
        let block = ds.load_dosages(&q, opts)?;
        assert!(
            block.dosages[..16384]
                .as_chunks::<2>()
                .0
                .iter()
                .all(|r| *r == [2, 1])
        );
        assert_eq!(&block.dosages[16384..], &[-1, -1]);

        let mut data = fixture();
        record(&mut data, 1, [2, 4, 4, 4]);
        record(&mut data, 2, [2, 6, 4, 4]); // invalid allele before truncated prefix
        data.extend_from_slice(&[1, 2]);
        std::fs::write(tmp.path(), &data)?;
        let mut seen = Vec::new();
        let err = ds
            .multi_pop_counts(
                q.contig,
                q.region,
                &[&["a"], &["b"]],
                q.filter,
                opts,
                |pos, _| seen.push(pos),
            )
            .unwrap_err();
        assert_eq!(seen, [1]);
        assert_eq!(err.to_string(), "invalid allele index");
        Ok(())
    }

    #[test]
    fn duplicate_across_batches_and_truncated_lengths() -> Result<()> {
        let tmp = tempfile::NamedTempFile::new()?;
        let mut data = fixture();
        for pos in 1..=8192 {
            record(&mut data, pos, [2, 4, 4, 4]);
        }
        record(&mut data, 8192, [2, 4, 4, 4]);
        std::fs::write(tmp.path(), &data)?;
        let ds = BcfDataset::open(tmp.path())?;
        let q = query();
        let opts = BcfOptions::default();
        assert_eq!(
            ds.load_dosages(&q, opts).unwrap_err().to_string(),
            "duplicate retained positions"
        );
        let mut data = fixture();
        data.extend_from_slice(&u32::MAX.to_le_bytes());
        data.extend_from_slice(&7u32.to_le_bytes());
        std::fs::write(tmp.path(), &data)?;
        assert!(ds.load_dosages(&q, opts).is_err());
        Ok(())
    }

    #[cfg(feature = "gzip")]
    #[test]
    fn bgzf_split_records_and_gzip_fallback() -> Result<()> {
        use flate2::{Compression, GzBuilder};
        use std::io::Write;
        let tmp = tempfile::NamedTempFile::new()?;
        let mut data = fixture();
        for pos in 1..=400 {
            record(&mut data, pos, [2, 4, 4, 4]);
        }
        let mut compressed = Vec::new();
        let mut offsets = Vec::new();
        for chunk in data.chunks(113) {
            let offset = compressed.len();
            offsets.push(offset);
            let mut writer = GzBuilder::new()
                .extra([b'B', b'C', 2, 0, 0, 0])
                .write(&mut compressed, Compression::fast());
            writer.write_all(chunk)?;
            writer.finish()?;
            let bsize = (compressed.len() - offset - 1) as u16;
            compressed[offset + 16..offset + 18].copy_from_slice(&bsize.to_le_bytes());
        }
        let check = |bytes: &[u8]| -> Result<()> {
            std::fs::write(tmp.path(), bytes)?;
            let ds = BcfDataset::open(tmp.path())?;
            let block = ds.load_dosages(&query(), BcfOptions::default())?;
            assert_eq!(block.positions, (1..=400).collect::<Vec<_>>());
            assert_eq!(block.dosages, [2, 1].repeat(400));
            Ok(())
        };
        check(&compressed)?;
        // A broken BSIZE after a full batch is still legal gzip. Replay
        // from the unpublished batch boundary, without skipping its prefix.
        let bad = offsets[140] + 16;
        compressed[bad..bad + 2].copy_from_slice(&0u16.to_le_bytes());
        check(&compressed)?;
        let mut plain = GzBuilder::new().write(Vec::new(), Compression::fast());
        plain.write_all(&data)?;
        check(&plain.finish()?)?;
        compressed.pop();
        assert!(check(&compressed).is_err());
        Ok(())
    }

    #[test]
    fn decode_bcf_gt_batch_matches_scalar_all_lengths_and_values() {
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut next_u8 = || -> u8 {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed as u8
        };

        // Cover every byte value 0..=255 and lengths spanning 0..=140.
        let all_vals: Vec<u8> = (0u16..=255).map(|v| v as u8).collect();
        let mut got = vec![0i8; all_vals.len()];
        let saw_end = decode_bcf_gt_batch(&all_vals, &mut got);
        assert!(saw_end);
        for (i, &raw) in all_vals.iter().enumerate() {
            let (_, exp) = decode_bcf_gt_elem(raw as i8);
            assert_eq!(got[i], exp, "raw={raw:#x}");
        }

        for len in 0..=140 {
            let payload: Vec<u8> = (0..len)
                .map(|_| {
                    let v = next_u8();
                    if v == 0x81 { 0x02 } else { v }
                })
                .collect();
            let mut out = vec![123i8; len];
            assert!(!decode_bcf_gt_batch(&payload, &mut out));
            for (i, &raw) in payload.iter().enumerate() {
                let (_, exp) = decode_bcf_gt_elem(raw as i8);
                assert_eq!(out[i], exp, "len={len} i={i} raw={raw:#x}");
            }
            if len > 0 {
                let mut with_end = payload.clone();
                with_end[len / 2] = 0x81;
                assert!(decode_bcf_gt_batch(&with_end, &mut out));
                assert_eq!(out[len / 2], -2);
            }
        }
    }

    #[test]
    fn read_typed_int_and_skip_typed_handle_edge_cases() {
        // Missing (0x00), i8 (0x11), i16 (0x12), i32 (0x13), extended len (0xf1 + 0x11 + len=2).
        let mut buf = vec![0x00];
        buf.extend_from_slice(&[0x11, 42]);
        buf.extend_from_slice(&[0x12, 0x34, 0x12]);
        buf.extend_from_slice(&[0x13, 0x78, 0x56, 0x34, 0x12]);
        let mut cur = 0usize;
        assert_eq!(read_typed_int(&buf, &mut cur).unwrap(), 0);
        assert_eq!(read_typed_int(&buf, &mut cur).unwrap(), 42);
        assert_eq!(read_typed_int(&buf, &mut cur).unwrap(), 0x1234);
        assert_eq!(read_typed_int(&buf, &mut cur).unwrap(), 0x1234_5678);
        assert_eq!(cur, buf.len());

        // Skip all valid BCF types and verify exact cursor advance.
        let skip_buf = [
            0x00, // null (0 bytes)
            0x31, 1, 2, 3, // int8 x 3
            0x22, 1, 0, 2, 0, // int16 x 2
            0x13, 1, 0, 0, 0, // int32 x 1
            0x15, 0, 0, 0, 0, // float x 1
            0x47, b'a', b'b', b'c', b'd', // char x 4
            0xf1, 0x11, 2, 9, 8, // extended len=2 of int8
        ];
        let mut sc = 0usize;
        for _ in 0..7 {
            skip_typed(&skip_buf, &mut sc).unwrap();
        }
        assert_eq!(sc, skip_buf.len());

        // Negative keys, truncated payloads, negative vector lengths, unsupported types must fail.
        for bad in [
            &[0x11, 0x80][..],
            &[0x11, 0xff],
            &[0x12, 0x00, 0x80],
            &[0x13, 0x00, 0x00, 0x00, 0x80],
            &[0x12, 0x01],
            &[0x13, 0x01, 0x02],
            &[0xf1, 0x11, 0xff],
            &[0x04],
            &[0xf1, 0x01, 2],
            &[0x1f],
            &[],
        ] {
            let mut c = 0usize;
            assert!(read_typed_int(bad, &mut c).is_err(), "bad={bad:x?}");
        }
        for bad_skip in [
            &[0x21, 1][..],
            &[0x12, 1],
            &[0x13, 1, 2],
            &[0xf1, 0x11, 0xfe],
            &[0x14, 0, 0, 0, 0],
            &[],
        ] {
            let mut c = 0usize;
            assert!(skip_typed(bad_skip, &mut c).is_err(), "bad={bad_skip:x?}");
        }
    }
}
