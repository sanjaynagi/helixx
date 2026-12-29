//! Zero-dependency BED, GFF3, and GTF genomic interval/annotation parsers.
//!
//! Coordinates returned by every parser are normalised to **1-based inclusive**
//! `(start, end)` to match `Region` and `Callable::Intervals` across `helixx`.
use crate::{Region, Result};
use std::{fs, path::Path};

/// Genomic strand orientation parsed from column 6 (BED) or column 7 (GFF3/GTF).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Strand {
    Plus,
    Minus,
    #[default]
    Unstranded,
}

impl Strand {
    #[inline]
    fn parse(token: &str) -> Self {
        match token {
            "+" => Self::Plus,
            "-" => Self::Minus,
            _ => Self::Unstranded,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Plus => "+",
            Self::Minus => "-",
            Self::Unstranded => ".",
        }
    }
}

/// A single BED interval normalised to 1-based inclusive coordinates.
#[derive(Debug, Clone, PartialEq)]
pub struct Interval {
    pub contig: String,
    /// 1-based inclusive start coordinate.
    pub start: u64,
    /// 1-based inclusive end coordinate.
    pub end: u64,
    pub name: Option<String>,
    pub score: Option<f64>,
    pub strand: Strand,
}

impl Interval {
    pub fn len_bp(&self) -> u64 {
        self.end - self.start + 1
    }

    pub fn to_region(&self, width: u64) -> Region {
        Region {
            start: self.start,
            end: self.end,
            width,
        }
    }
}

/// A parsed GFF3 or GTF feature record (1-based inclusive coordinates).
#[derive(Debug, Clone, PartialEq)]
pub struct Feature {
    pub contig: String,
    pub source: String,
    pub feature_type: String,
    /// 1-based inclusive start coordinate.
    pub start: u64,
    /// 1-based inclusive end coordinate.
    pub end: u64,
    pub score: Option<f64>,
    pub strand: Strand,
    pub phase: Option<u8>,
    pub attributes: Vec<(String, String)>,
}

impl Feature {
    pub fn attr(&self, key: &str) -> Option<&str> {
        self.attributes
            .iter()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v.as_str())
    }

    /// Return the primary identifier (`gene_id` for GTF, `ID` for GFF3).
    pub fn gene_id(&self) -> Option<&str> {
        self.attr("gene_id").or_else(|| self.attr("ID"))
    }

    /// Return a human-readable gene symbol (`gene_name`, `Name`, or `gene`).
    pub fn gene_name(&self) -> Option<&str> {
        self.attr("gene_name")
            .or_else(|| self.attr("Name"))
            .or_else(|| self.attr("gene"))
    }

    pub fn len_bp(&self) -> u64 {
        self.end - self.start + 1
    }

    pub fn to_region(&self, width: u64) -> Region {
        Region {
            start: self.start,
            end: self.end,
            width,
        }
    }
}

/// Parse a BED document (0-based half-open `[start, end)`) into 1-based inclusive [`Interval`]s.
///
/// Blank lines, `#` comments, and `track`/`browser` header lines are skipped.
pub fn parse_bed(input: &str) -> Result<Vec<Interval>> {
    let mut out = Vec::new();
    for (line_idx, raw) in input.lines().enumerate() {
        let line = raw.trim_end_matches('\r');
        if line.is_empty()
            || line.starts_with('#')
            || matches!(line.split_whitespace().next(), Some("track" | "browser"))
        {
            continue;
        }
        let mut fields = line.split('\t');
        let contig = fields
            .next()
            .filter(|s| !s.is_empty())
            .ok_or_else(|| format!("BED line {}: missing contig", line_idx + 1))?;
        let start0: u64 = fields
            .next()
            .ok_or_else(|| format!("BED line {}: missing start", line_idx + 1))?
            .parse()
            .map_err(|_| format!("BED line {}: invalid start", line_idx + 1))?;
        let end_excl: u64 = fields
            .next()
            .ok_or_else(|| format!("BED line {}: missing end", line_idx + 1))?
            .parse()
            .map_err(|_| format!("BED line {}: invalid end", line_idx + 1))?;
        if end_excl <= start0 {
            return Err(format!(
                "BED line {}: end ({end_excl}) must exceed start ({start0})",
                line_idx + 1
            )
            .into());
        }
        let name = fields
            .next()
            .filter(|s| !s.is_empty() && *s != ".")
            .map(str::to_owned);
        let score = fields
            .next()
            .filter(|s| !s.is_empty() && *s != ".")
            .and_then(|s| s.parse::<f64>().ok());
        let strand = fields.next().map(Strand::parse).unwrap_or_default();
        out.push(Interval {
            contig: contig.to_owned(),
            start: start0 + 1,
            end: end_excl,
            name,
            score,
            strand,
        });
    }
    Ok(out)
}

/// Read and parse a local BED file into 1-based inclusive [`Interval`]s.
pub fn read_bed(path: impl AsRef<Path>) -> Result<Vec<Interval>> {
    let text = fs::read_to_string(path)?;
    parse_bed(&text)
}

const fn make_hex_table() -> [u8; 256] {
    let mut table = [0xff; 256];
    let mut i = 0usize;
    while i < 10 {
        table[b'0' as usize + i] = i as u8;
        i += 1;
    }
    i = 0;
    while i < 6 {
        table[b'a' as usize + i] = (i + 10) as u8;
        table[b'A' as usize + i] = (i + 10) as u8;
        i += 1;
    }
    table
}

const HEX_TABLE: [u8; 256] = make_hex_table();

#[cfg(target_arch = "aarch64")]
#[inline]
fn find_percent(bytes: &[u8], mut i: usize) -> Option<usize> {
    use core::arch::aarch64::{vceqq_u8, vdupq_n_u8, vld1q_u8, vmaxvq_u8, vst1q_u8};
    // SAFETY: NEON is mandatory on aarch64.
    let needle = unsafe { vdupq_n_u8(b'%') };
    while bytes.len() - i >= 16 {
        // SAFETY: `bytes.len() - i >= 16` guarantees 16 readable bytes at `bytes.as_ptr().add(i)`.
        let matches = unsafe {
            let chunk = vld1q_u8(bytes.as_ptr().add(i));
            vceqq_u8(chunk, needle)
        };
        if unsafe { vmaxvq_u8(matches) } != 0 {
            let mut mask = [0u8; 16];
            unsafe { vst1q_u8(mask.as_mut_ptr(), matches) };
            for (lane, &m) in mask.iter().enumerate() {
                if m != 0 {
                    return Some(i + lane);
                }
            }
        }
        i += 16;
    }
    bytes[i..]
        .iter()
        .position(|&b| b == b'%')
        .map(|off| i + off)
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn find_percent(bytes: &[u8], i: usize) -> Option<usize> {
    if std::arch::is_x86_feature_detected!("avx2") {
        #[target_feature(enable = "avx2")]
        unsafe fn find_avx2(bytes: &[u8], mut i: usize) -> Option<usize> {
            use core::arch::x86_64::*;
            let needle = _mm256_set1_epi8(b'%' as i8);
            while bytes.len() - i >= 32 {
                // SAFETY: `bytes.len() - i >= 32`.
                let m = unsafe {
                    _mm256_movemask_epi8(_mm256_cmpeq_epi8(
                        _mm256_loadu_si256(bytes.as_ptr().add(i).cast::<__m256i>()),
                        needle,
                    )) as u32
                };
                if m != 0 {
                    return Some(i + m.trailing_zeros() as usize);
                }
                i += 32;
            }
            bytes[i..]
                .iter()
                .position(|&b| b == b'%')
                .map(|off| i + off)
        }
        // SAFETY: runtime-verified `avx2` support above.
        return unsafe { find_avx2(bytes, i) };
    }
    bytes[i..]
        .iter()
        .position(|&b| b == b'%')
        .map(|off| i + off)
}

#[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
#[inline]
fn find_percent(bytes: &[u8], start: usize) -> Option<usize> {
    bytes[start..]
        .iter()
        .position(|&b| b == b'%')
        .map(|off| start + off)
}

#[inline(always)]
fn decode_hex_pair(bytes: &[u8], i: usize) -> Option<u8> {
    let hi = HEX_TABLE[bytes[i + 1] as usize];
    let lo = HEX_TABLE[bytes[i + 2] as usize];
    if (hi | lo) < 16 {
        Some((hi << 4) | lo)
    } else {
        None
    }
}

/// Percent-decode a GFF3 attribute string using a 256-byte hex LUT and NEON `%` scan.
///
/// Optimized from `ideavolve` task `intervals_percent_decode` (1.60× overall, 2.15× sparse).
fn percent_decode(s: &str) -> String {
    let bytes = s.as_bytes();
    let Some(first_percent) = find_percent(bytes, 0) else {
        return s.to_owned();
    };
    let mut out = Vec::with_capacity(bytes.len());
    let mut copied_to = 0usize;
    let mut percent = Some(first_percent);
    while let Some(i) = percent {
        if i > copied_to {
            out.extend_from_slice(&bytes[copied_to..i]);
        }
        if bytes.len() - i >= 3
            && let Some(value) = decode_hex_pair(bytes, i)
        {
            out.push(value);
            copied_to = i + 3;
        } else {
            out.push(b'%');
            copied_to = i + 1;
        }
        percent = find_percent(bytes, copied_to);
    }
    if copied_to < bytes.len() {
        out.extend_from_slice(&bytes[copied_to..]);
    }
    match String::from_utf8(out) {
        Ok(string) => string,
        Err(error) => String::from_utf8_lossy(error.as_bytes()).into_owned(),
    }
}

/// Parse either GFF3 (`key=value;...`) or GTF (`key "value"; ...`) column 9 attributes,
/// respecting double-quoted semicolons and `=` inside GTF attribute values.
fn parse_attributes(raw: &str) -> Vec<(String, String)> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed == "." {
        return Vec::new();
    }
    let mut out = Vec::new();
    let mut start = 0usize;
    let mut in_quotes = false;
    let mut escaped = false;
    let bytes = trimmed.as_bytes();
    let mut parts = Vec::new();
    for (i, &b) in bytes.iter().enumerate() {
        if escaped {
            escaped = false;
            continue;
        }
        if b == b'\\' && in_quotes {
            escaped = true;
        } else if b == b'"' {
            in_quotes = !in_quotes;
        } else if b == b';' && !in_quotes {
            parts.push(&trimmed[start..i]);
            start = i + 1;
        }
    }
    if start < trimmed.len() {
        parts.push(&trimmed[start..]);
    }

    for entry in parts {
        let part = entry.trim();
        if part.is_empty() {
            continue;
        }
        // Distinguish GFF3 (`key=value`, no whitespace/quotes in key) from GTF (`key "value"`).
        if let Some((k, v)) = part.split_once('=')
            && !k.chars().any(|c| c.is_whitespace() || c == '"')
        {
            let key = k.trim();
            if !key.is_empty() {
                out.push((key.to_owned(), percent_decode(v.trim())));
            }
        } else if let Some((k, v)) = part.split_once(char::is_whitespace) {
            let key = k.trim();
            let val = v.trim().trim_matches('"');
            if !key.is_empty() {
                out.push((key.to_owned(), val.to_owned()));
            }
        }
    }
    out
}

/// Parse a GFF3 or GTF document (1-based inclusive `[start, end]`) into [`Feature`] records.
///
/// Stops at `##FASTA` per the GFF3 specification. When `feature_types` is `Some`,
/// only features whose column 3 matches an entry in the slice are retained.
pub fn parse_gff(input: &str, feature_types: Option<&[&str]>) -> Result<Vec<Feature>> {
    let mut out = Vec::new();
    for (line_idx, raw) in input.lines().enumerate() {
        let line = raw.trim_end_matches('\r');
        if line == "##FASTA" {
            break;
        }
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut fields = line.split('\t');
        let contig = fields
            .next()
            .filter(|s| !s.is_empty())
            .ok_or_else(|| format!("GFF line {}: missing seqid", line_idx + 1))?;
        let source = fields.next().unwrap_or(".");
        let feature_type = fields
            .next()
            .ok_or_else(|| format!("GFF line {}: missing feature type", line_idx + 1))?;
        if let Some(allowed) = feature_types
            && !allowed.contains(&feature_type)
        {
            continue;
        }
        let start: u64 = fields
            .next()
            .ok_or_else(|| format!("GFF line {}: missing start", line_idx + 1))?
            .parse()
            .map_err(|_| format!("GFF line {}: invalid start", line_idx + 1))?;
        let end: u64 = fields
            .next()
            .ok_or_else(|| format!("GFF line {}: missing end", line_idx + 1))?
            .parse()
            .map_err(|_| format!("GFF line {}: invalid end", line_idx + 1))?;
        if start == 0 || end < start {
            return Err(format!(
                "GFF line {}: invalid 1-based inclusive interval ({start}, {end})",
                line_idx + 1
            )
            .into());
        }
        let score = fields
            .next()
            .filter(|s| !s.is_empty() && *s != ".")
            .and_then(|s| s.parse::<f64>().ok());
        let strand = fields.next().map(Strand::parse).unwrap_or_default();
        let phase = fields
            .next()
            .filter(|s| matches!(*s, "0" | "1" | "2"))
            .and_then(|s| s.parse::<u8>().ok());
        let attributes = fields.next().map(parse_attributes).unwrap_or_default();
        out.push(Feature {
            contig: contig.to_owned(),
            source: source.to_owned(),
            feature_type: feature_type.to_owned(),
            start,
            end,
            score,
            strand,
            phase,
            attributes,
        });
    }
    Ok(out)
}

/// Read and parse a local GFF3 or GTF file into [`Feature`] records.
pub fn read_gff(path: impl AsRef<Path>, feature_types: Option<&[&str]>) -> Result<Vec<Feature>> {
    let text = fs::read_to_string(path)?;
    parse_gff(&text, feature_types)
}

/// Sort and merge overlapping or adjacent 1-based inclusive `(start, end)` ranges.
///
/// The returned vector always satisfies `Callable::Intervals(&merged).validate()`.
///
/// Optimized from `ideavolve` task `intervals_merge` (2.76× portable speedup).
pub fn merge_intervals(intervals: &[(u64, u64)]) -> Vec<(u64, u64)> {
    const RADIX_BITS: usize = 11;
    const RADIX_SIZE: usize = 1 << RADIX_BITS;
    const RADIX_MASK: u64 = (RADIX_SIZE - 1) as u64;

    let mut sorted = Vec::with_capacity(intervals.len());
    let mut counts = [0usize; RADIX_SIZE];
    let mut max_start = 0u64;
    let mut descents = 0usize;
    let mut previous_start = 0u64;
    let mut have_previous = false;

    for &(start, end) in intervals {
        if start == 0 || end < start {
            continue;
        }
        if have_previous && start < previous_start {
            descents += 1;
        }
        previous_start = start;
        have_previous = true;
        if start > max_start {
            max_start = start;
        }
        counts[(start & RADIX_MASK) as usize] += 1;
        sorted.push((start, end));
    }

    let len = sorted.len();
    if len < 2 {
        return sorted;
    }

    if descents > len / 16 {
        let bits = (u64::BITS - max_start.leading_zeros()) as usize;
        let passes = bits.div_ceil(RADIX_BITS);
        let mut scratch = vec![(0u64, 0u64); len];

        let mut total = 0usize;
        let mut distinct = 0usize;
        for count in &mut counts {
            if *count != 0 {
                distinct += 1;
            }
            let n = *count;
            *count = total;
            total += n;
        }
        if distinct > 1 {
            for &interval in &sorted {
                let bucket = (interval.0 & RADIX_MASK) as usize;
                scratch[counts[bucket]] = interval;
                counts[bucket] += 1;
            }
            std::mem::swap(&mut sorted, &mut scratch);
        }

        for pass in 1..passes {
            let shift = pass * RADIX_BITS;
            counts.fill(0);
            for &(start, _) in &sorted {
                counts[((start >> shift) & RADIX_MASK) as usize] += 1;
            }
            let mut total = 0usize;
            let mut distinct = 0usize;
            for count in &mut counts {
                if *count != 0 {
                    distinct += 1;
                }
                let n = *count;
                *count = total;
                total += n;
            }
            if distinct > 1 {
                for &interval in &sorted {
                    let bucket = ((interval.0 >> shift) & RADIX_MASK) as usize;
                    scratch[counts[bucket]] = interval;
                    counts[bucket] += 1;
                }
                std::mem::swap(&mut sorted, &mut scratch);
            }
        }
    } else {
        sorted.sort_unstable_by_key(|interval| interval.0);
    }

    let (mut cur_start, mut cur_end) = sorted[0];
    let mut write = 0usize;
    for read in 1..len {
        let (start, end) = sorted[read];
        if start <= cur_end.saturating_add(1) {
            if end > cur_end {
                cur_end = end;
            }
        } else {
            sorted[write] = (cur_start, cur_end);
            write += 1;
            cur_start = start;
            cur_end = end;
        }
    }
    sorted[write] = (cur_start, cur_end);
    write += 1;
    sorted.truncate(write);
    sorted
}

/// Filter BED intervals to `contig` and merge overlapping/adjacent ranges for
/// direct use with `Callable::Intervals`.
pub fn callable_for_contig(intervals: &[Interval], contig: &str) -> Vec<(u64, u64)> {
    let raw: Vec<(u64, u64)> = intervals
        .iter()
        .filter(|iv| iv.contig == contig)
        .map(|iv| (iv.start, iv.end))
        .collect();
    merge_intervals(&raw)
}

/// Return all parsed GFF3/GTF features on `contig`, preserving input order.
pub fn features_for_contig<'a>(features: &'a [Feature], contig: &str) -> Vec<&'a Feature> {
    features.iter().filter(|f| f.contig == contig).collect()
}

/// Convert sorted, non-overlapping feature spans on `contig` into merged callable intervals.
pub fn feature_callable_for_contig(features: &[Feature], contig: &str) -> Vec<(u64, u64)> {
    let raw: Vec<(u64, u64)> = features
        .iter()
        .filter(|f| f.contig == contig)
        .map(|f| (f.start, f.end))
        .collect();
    merge_intervals(&raw)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ref_merge(intervals: &[(u64, u64)]) -> Vec<(u64, u64)> {
        let mut s: Vec<(u64, u64)> = intervals
            .iter()
            .copied()
            .filter(|&(a, b)| a > 0 && b >= a)
            .collect();
        if s.is_empty() {
            return s;
        }
        s.sort_unstable();
        let mut out = Vec::with_capacity(s.len());
        let (mut a, mut b) = s[0];
        for &(x, y) in &s[1..] {
            if x <= b.saturating_add(1) {
                b = b.max(y);
            } else {
                out.push((a, b));
                a = x;
                b = y;
            }
        }
        out.push((a, b));
        out
    }

    fn ref_percent_decode(s: &str) -> String {
        let hv = |b: u8| match b {
            b'0'..=b'9' => Some(b - b'0'),
            b'a'..=b'f' => Some(b - b'a' + 10),
            b'A'..=b'F' => Some(b - b'A' + 10),
            _ => None,
        };
        let bytes = s.as_bytes();
        let mut out = Vec::with_capacity(bytes.len());
        let mut i = 0;
        while i < bytes.len() {
            if bytes[i] == b'%'
                && i + 2 < bytes.len()
                && let (Some(h), Some(l)) = (hv(bytes[i + 1]), hv(bytes[i + 2]))
            {
                out.push((h << 4) | l);
                i += 3;
                continue;
            }
            out.push(bytes[i]);
            i += 1;
        }
        String::from_utf8_lossy(&out).into_owned()
    }

    #[test]
    fn merge_intervals_matches_reference_on_random_and_edge_cases() {
        let edges = [
            (0, 0),
            (0, 10),
            (10, 5),
            (1, 1),
            (2, 2),
            (u64::MAX - 1, u64::MAX),
            (u64::MAX, u64::MAX),
        ];
        assert_eq!(merge_intervals(&[]), vec![]);
        assert_eq!(merge_intervals(&edges), ref_merge(&edges));

        let mut seed = 0x1234_5678_9abc_def0u64;
        let mut next = || -> u64 {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for _ in 0..40 {
            let n = (next() % 500) as usize;
            let ivs: Vec<(u64, u64)> = (0..n)
                .map(|_| {
                    let s = next() % 1_000_000;
                    let e = s.saturating_add(next() % 1_000);
                    (s, e)
                })
                .collect();
            assert_eq!(merge_intervals(&ivs), ref_merge(&ivs));
        }
    }

    #[test]
    fn percent_decode_matches_reference_at_all_offsets() {
        for pad in 0..=40 {
            let p = "a".repeat(pad);
            for suffix in ["", "%20", "%2F%3a", "%zz", "%2", "%", "%ff%fe", "x%0Ay%2B"] {
                let s = format!("{p}{suffix}");
                assert_eq!(percent_decode(&s), ref_percent_decode(&s), "s={s:?}");
            }
        }
    }
}
