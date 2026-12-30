//! Pure-Rust BCF v2.1 / v2.2 reader (`BCF\x02\x01` / `BCF\x02\x02`).
//!
//! Supports BGZF-compressed (via `flate2::read::MultiGzDecoder` under the `gzip` feature)
//! and uncompressed BCF files, automatic sibling `.csi` random-access seeking when available,
//! `load_dosages`, `qc_scan`, `multi_pop_counts`, and `scan_windows`.
use crate::{
    Callable, Counts, Region, Result, Window, Windows,
    io::{
        DosageBlock, Filter, QcAccumulator, QcSummary, Query, RegionQuery, resolve_population_map,
        resolve_sample_indices,
    },
};
use std::{
    collections::HashMap,
    fs::File,
    io::{BufReader, Read},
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

fn detect_gzip(path: &Path) -> Result<bool> {
    let mut f = File::open(path)?;
    let mut m = [0u8; 2];
    Ok(f.read(&mut m)? == 2 && m == [0x1f, 0x8b])
}

fn open_bcf_stream(path: &Path, is_gzip: bool, offset: u64) -> Result<Box<dyn Read>> {
    use std::io::{Seek, SeekFrom};
    let mut f = File::open(path)?;
    if is_gzip {
        #[cfg(feature = "gzip")]
        {
            Ok(Box::new(BufReader::with_capacity(
                256 * 1024,
                flate2::read::MultiGzDecoder::new(f),
            )))
        }
        #[cfg(not(feature = "gzip"))]
        {
            let _ = (&mut f, offset);
            Err("BGZF BCF support requires compiling with the `gzip` feature".into())
        }
    } else {
        if offset > 0 {
            f.seek(SeekFrom::Start(offset))?;
        }
        Ok(Box::new(BufReader::with_capacity(256 * 1024, f)))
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

    fn scan_records(
        &self,
        contig: &str,
        region: Region,
        filter: Filter,
        options: BcfOptions<'_>,
        mut on_site: impl FnMut(u64, usize, u8, u8, &[i8], usize) -> Result<()>,
    ) -> Result<(usize, usize)> {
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

        let mut reader = open_bcf_stream(&self.path, self.is_gzip, self.data_offset)?;
        #[cfg(feature = "gzip")]
        let mut used_index = false;
        #[cfg(not(feature = "gzip"))]
        let used_index = false;
        #[cfg(feature = "gzip")]
        if let Some(ref csi) = self.csi_path
            && let Ok(index) = crate::vcf::index::RegionIndex::open(csi)
        {
            let ranges = index.query_tid(target_rid, region.start, region.end);
            if ranges.is_empty() {
                return Ok((0, 0));
            }
            reader = Box::new(crate::vcf::index::open_bgzf_at(&self.path, ranges[0].0)?);
            used_index = true;
        }
        if self.is_gzip && !used_index {
            // Skip BCF magic (5) + l_text (4) + header text when streaming unindexed BGZF BCF.
            std::io::copy(
                &mut (&mut reader).take(self.data_offset),
                &mut std::io::sink(),
            )?;
        }

        let mut shared = Vec::new();
        let mut indiv = Vec::new();
        let mut calls = Vec::new();
        let mut excluded = 0usize;
        let mut masked = 0usize;
        let mut prev_pos = 0u64;
        let mut prev_kept = 0u64;

        loop {
            let Some(l_shared_u32) = read_u32_opt(&mut reader)? else {
                break;
            };
            let l_shared = l_shared_u32 as usize;
            let l_indiv = read_u32(&mut reader)? as usize;
            shared.resize(l_shared, 0);
            indiv.resize(l_indiv, 0);
            reader.read_exact(&mut shared)?;
            reader.read_exact(&mut indiv)?;

            if l_shared < 24 {
                return Err("truncated BCF shared record header".into());
            }
            let rid = i32::from_le_bytes(shared[0..4].try_into().unwrap());
            let pos0 = i32::from_le_bytes(shared[4..8].try_into().unwrap());
            let n_info = u16::from_le_bytes(shared[16..18].try_into().unwrap()) as usize;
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
            skip_typed(&shared, &mut cur)?; // ID
            let mut seen_mask = 0u8;
            let mut is_snp = (1..=4).contains(&n_allele);
            let mut ref_b = 0u8;
            let mut alt_b = 0u8;
            for ai in 0..n_allele {
                let (ty, len) = read_typed_len(&shared, &mut cur)?;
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
            let (f_ty, f_n) = read_typed_len(&shared, &mut cur)?;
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

            // Skip INFO (unused in GT scan).
            let _ = n_info;

            // Locate GT inside `indiv`.
            let mut icur = 0usize;
            let mut found_gt = false;
            let mut ploidy = 0usize;
            for _ in 0..n_fmt {
                let fmt_id = read_typed_int(&indiv, &mut icur)?;
                let (ty, n_per_sample) = read_typed_len(&indiv, &mut icur)?;
                let esz = type_elem_size(ty)?;
                let total = n_per_sample
                    .checked_mul(n_sample_raw)
                    .and_then(|x| x.checked_mul(esz))
                    .ok_or("BCF FORMAT field size overflow")?;
                let payload = indiv
                    .get(icur..icur + total)
                    .ok_or("truncated BCF FORMAT payload")?;
                icur += total;
                if fmt_id == gt_key {
                    if ty != 1 {
                        return Err("expected int8 GT encoding in BCF".into());
                    }
                    found_gt = true;
                    ploidy = n_per_sample;
                    calls.resize(n_sample_raw * ploidy, -1);
                    let saw_end = decode_bcf_gt_batch(payload, &mut calls);
                    if saw_end && ploidy > 1 {
                        for sample in calls.chunks_exact_mut(ploidy) {
                            if let Some(pos) = sample.iter().position(|&a| a == -2) {
                                sample[pos + 1..].fill(-2);
                            }
                        }
                    }
                    break;
                }
            }
            if !found_gt {
                return Err("BCF record is missing GT in FORMAT".into());
            }
            on_site(pos, n_allele, ref_b, alt_b, &calls, ploidy)?;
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
            q.contig,
            q.region,
            q.filter,
            options,
            |pos, _n_alleles, _rb, _ab, calls, ploidy| {
                if ploidy != 2 {
                    return Err("load_dosages requires diploid BCF records (ploidy == 2)".into());
                }
                let base = dosages.len();
                dosages.resize(base + n_sel, -1);
                for (out_s, &src_s) in selected.iter().enumerate() {
                    let a = calls[src_s * 2];
                    let b = calls[src_s * 2 + 1];
                    if (a == 0 || a == 1) && (b == 0 || b == 1) {
                        dosages[base + out_s] = a + b;
                    }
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

    /// Single-pass sample and variant QC scan over a BCF region.
    pub fn qc_scan(&self, q: &RegionQuery<'_>, options: BcfOptions<'_>) -> Result<QcSummary> {
        let selected = resolve_sample_indices(&self.samples, q.samples)?;
        let sample_ids: Vec<String> = selected.iter().map(|&i| self.samples[i].clone()).collect();
        let mut acc = QcAccumulator::new(sample_ids);
        let mut n_records = 0usize;
        let (excluded, masked) = self.scan_records(
            q.contig,
            q.region,
            q.filter,
            options,
            |pos, n_alleles, rb, ab, calls, ploidy| {
                let mut ac = [0u64; 4];
                let mut site_called = 0u64;
                let mut site_het = 0u64;
                let mut site_hr = 0u64;
                let mut site_ha = 0u64;
                let mut site_diploid = true;
                for (out_s, &src_s) in selected.iter().enumerate() {
                    let call = &calls[src_s * ploidy..(src_s + 1) * ploidy];
                    let mut first = None;
                    let mut het = false;
                    let mut missing = false;
                    let mut eff_ploidy = 0usize;
                    for &a in call {
                        if a == -2 {
                            continue;
                        }
                        eff_ploidy += 1;
                        if a < 0 {
                            missing = true;
                        } else if (a as usize) < n_alleles {
                            ac[a as usize] += 1;
                            match first {
                                None => first = Some(a),
                                Some(f) if f != a => het = true,
                                Some(_) => {}
                            }
                        } else {
                            return Err("BCF allele index out of range".into());
                        }
                    }
                    if missing || first.is_none() {
                        acc.samples.n_missing[out_s] += 1;
                    } else {
                        if eff_ploidy != 2 {
                            site_diploid = false;
                        }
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
                    site_diploid,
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
        options: BcfOptions<'_>,
        mut emit: impl FnMut(u64, &[Counts]),
    ) -> Result<usize> {
        let pop_map = resolve_population_map(&self.samples, populations)?;
        let n_pops = populations.len();
        let mut counts = vec![Counts::default(); n_pops];
        let mut emitted = 0usize;
        self.scan_records(
            contig,
            region,
            filter,
            options,
            |pos, n_alleles, _rb, _ab, calls, ploidy| {
                counts.fill(Counts::default());
                for (s, &p_idx) in pop_map.iter().enumerate() {
                    if p_idx != usize::MAX {
                        counts[p_idx].add_scalar(
                            &calls[s * ploidy..(s + 1) * ploidy],
                            ploidy,
                            n_alleles,
                        )?;
                    }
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
        options: BcfOptions<'_>,
        emit: impl FnMut(Window),
    ) -> Result<usize> {
        let mut windows = Windows::with_mask(q.region, options.callable, emit)?;
        let pb = crate::progress::Task::spinner(format!("bcf scan ({})", q.contig), "variants");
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

#[cfg(test)]
mod tests {
    use super::*;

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
