//! Pure-Rust HTSlib Tabix (`.tbi`) and CSI (`.csi`) index reader for BGZF random access.
//!
//! Computes overlapping BGZF virtual-offset intervals (`(coffset << 16) | uoffset`)
//! for a `(contig, start, end)` query using the exact HTSlib hierarchical binning scheme.
use crate::Result;
use flate2::read::MultiGzDecoder;
use std::{
    collections::HashMap,
    fs::File,
    io::{BufReader, Read},
    path::Path,
};

#[derive(Debug, Clone, Copy)]
struct Chunk {
    beg: u64,
    end: u64,
}

type BinMap = HashMap<u32, Vec<Chunk>>;

#[derive(Debug, Clone)]
pub(crate) struct RegionIndex {
    min_shift: u32,
    depth: u32,
    names: HashMap<String, usize>,
    bins: Vec<HashMap<u32, Vec<Chunk>>>,
    linear: Vec<Vec<u64>>,
}

fn read_u32(r: &mut impl Read) -> Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn read_i32(r: &mut impl Read) -> Result<i32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(i32::from_le_bytes(b))
}

fn read_u64(r: &mut impl Read) -> Result<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}

/// Compute all HTSlib bins overlapping 0-based half-open `[beg, end)`.
/// Clamps `end` to the index's maximum coordinate so Tabix pseudo-bin `37450` is never queried.
fn reg2bins(beg: u64, mut end: u64, min_shift: u32, depth: u32) -> Vec<u32> {
    let max_pos = 1u64 << (min_shift + 3 * depth);
    end = end.min(max_pos);
    if beg >= end {
        return Vec::new();
    }
    end -= 1;
    let mut bins = Vec::new();
    let mut l = 0u32;
    let mut t = 0u32;
    let mut s = min_shift + 3 * depth;
    loop {
        let mut b = t + (beg >> s) as u32;
        let e = t + (end >> s) as u32;
        while b <= e {
            bins.push(b);
            b += 1;
        }
        if l == depth {
            break;
        }
        s -= 3;
        t += 1u32 << (3 * l);
        l += 1;
    }
    bins
}

fn merge_chunks(mut chunks: Vec<Chunk>) -> Vec<(u64, u64)> {
    if chunks.is_empty() {
        return Vec::new();
    }
    chunks.sort_by_key(|c| c.beg);
    let mut merged: Vec<(u64, u64)> = Vec::with_capacity(chunks.len());
    for c in chunks {
        if c.end <= c.beg {
            continue;
        }
        if let Some(last) = merged.last_mut()
            && c.beg <= last.1
        {
            last.1 = last.1.max(c.end);
        } else {
            merged.push((c.beg, c.end));
        }
    }
    merged
}

impl RegionIndex {
    /// Load a `.tbi` (Tabix) or `.csi` (CSI) index file.
    pub fn open(path: &Path) -> Result<Self> {
        let f = File::open(path)?;
        let mut r = BufReader::new(MultiGzDecoder::new(f));
        let mut magic = [0u8; 4];
        r.read_exact(&mut magic)?;
        match &magic {
            b"TBI\x01" => Self::read_tabix(&mut r),
            b"CSI\x01" => Self::read_csi(&mut r),
            _ => Err("unsupported index magic (expected TBI\\1 or CSI\\1)".into()),
        }
    }

    fn parse_nul_names(bytes: &[u8], cap: usize) -> HashMap<String, usize> {
        let mut names = HashMap::with_capacity(cap);
        let mut idx = 0usize;
        for part in bytes.split(|&b| b == 0) {
            if part.is_empty() {
                continue;
            }
            if let Ok(s) = std::str::from_utf8(part) {
                names.insert(s.to_owned(), idx);
                idx += 1;
            }
        }
        names
    }

    fn read_ref_bins(
        r: &mut impl Read,
        n_ref: usize,
        is_csi: bool,
    ) -> Result<(Vec<BinMap>, Vec<Vec<u64>>)> {
        let kind = if is_csi { "CSI" } else { "tabix" };
        let mut bins = Vec::with_capacity(n_ref);
        let mut linear = Vec::with_capacity(if is_csi { 0 } else { n_ref });
        for _ in 0..n_ref {
            let n_bin =
                usize::try_from(read_i32(r)?).map_err(|_| format!("negative {kind} n_bin"))?;
            let mut bmap = HashMap::with_capacity(n_bin);
            for _ in 0..n_bin {
                let bin = read_u32(r)?;
                if is_csi {
                    let _loffset = read_u64(r)?;
                }
                let n_chunk = usize::try_from(read_i32(r)?)
                    .map_err(|_| format!("negative {kind} n_chunk"))?;
                let mut chunks = Vec::with_capacity(n_chunk);
                for _ in 0..n_chunk {
                    let beg = read_u64(r)?;
                    let end = read_u64(r)?;
                    chunks.push(Chunk { beg, end });
                }
                bmap.insert(bin, chunks);
            }
            if !is_csi {
                let n_intv = usize::try_from(read_i32(r)?).map_err(|_| "negative tabix n_intv")?;
                let mut lin = Vec::with_capacity(n_intv);
                for _ in 0..n_intv {
                    lin.push(read_u64(r)?);
                }
                linear.push(lin);
            }
            bins.push(bmap);
        }
        Ok((bins, linear))
    }

    fn read_tabix(r: &mut impl Read) -> Result<Self> {
        let n_ref = usize::try_from(read_i32(r)?).map_err(|_| "negative tabix n_ref")?;
        let _format = read_i32(r)?;
        let _col_seq = read_i32(r)?;
        let _col_beg = read_i32(r)?;
        let _col_end = read_i32(r)?;
        let _meta = read_i32(r)?;
        let _skip = read_i32(r)?;
        let l_nm = read_u32(r)? as usize;
        let mut nm = vec![0u8; l_nm];
        r.read_exact(&mut nm)?;
        let names = Self::parse_nul_names(&nm, n_ref);
        let (bins, linear) = Self::read_ref_bins(r, n_ref, false)?;
        Ok(Self {
            min_shift: 14,
            depth: 5,
            names,
            bins,
            linear,
        })
    }

    fn read_csi(r: &mut impl Read) -> Result<Self> {
        let min_shift = read_u32(r)?;
        let depth = read_u32(r)?;
        if min_shift < 3 || depth > 10 || min_shift.saturating_add(3 * depth) > 63 {
            return Err(format!(
                "invalid CSI index parameters (min_shift={min_shift}, depth={depth})"
            )
            .into());
        }
        let l_aux = read_u32(r)? as usize;
        let mut aux = vec![0u8; l_aux];
        r.read_exact(&mut aux)?;
        // Tabix-style aux holds NUL-separated sequence names after a 28-byte header when present.
        let names = if l_aux > 28 {
            Self::parse_nul_names(&aux[28..], 0)
        } else {
            HashMap::new()
        };
        let n_ref = usize::try_from(read_i32(r)?).map_err(|_| "negative CSI n_ref")?;
        let (bins, linear) = Self::read_ref_bins(r, n_ref, true)?;
        Ok(Self {
            min_shift,
            depth,
            names,
            bins,
            linear,
        })
    }

    /// Return merged `(voff_beg, voff_end)` BGZF ranges covering 1-based inclusive `[start, end]`.
    pub fn query_tid(&self, tid: usize, start: u64, end: u64) -> Vec<(u64, u64)> {
        if tid >= self.bins.len() || start == 0 || end < start {
            return Vec::new();
        }
        let beg0 = start - 1;
        let min_voff = self
            .linear
            .get(tid)
            .and_then(|lin| lin.get((beg0 >> self.min_shift) as usize))
            .copied()
            .unwrap_or(0);
        let bmap = &self.bins[tid];
        let mut chunks = Vec::new();
        for bin in reg2bins(beg0, end, self.min_shift, self.depth) {
            if let Some(list) = bmap.get(&bin) {
                for &c in list {
                    if c.end > min_voff {
                        chunks.push(c);
                    }
                }
            }
        }
        merge_chunks(chunks)
    }

    /// Return merged BGZF ranges for a contig name (Tabix or CSI with name aux).
    pub fn query_name(&self, contig: &str, start: u64, end: u64) -> Option<Vec<(u64, u64)>> {
        let &tid = self.names.get(contig)?;
        Some(self.query_tid(tid, start, end))
    }
}

/// Seek a BGZF file to virtual offset `voff` and return a buffered decompressor starting
/// at the exact uncompressed byte offset inside that BGZF member.
#[cfg(not(feature = "parallel"))]
pub(crate) fn open_bgzf_at(path: &Path, voff: u64) -> Result<BufReader<MultiGzDecoder<File>>> {
    use std::io::{BufRead, Seek, SeekFrom};
    let coffset = voff >> 16;
    let uoffset = (voff & 0xffff) as usize;
    let mut f = File::open(path)?;
    f.seek(SeekFrom::Start(coffset))?;
    let mut reader = BufReader::with_capacity(128 * 1024, MultiGzDecoder::new(f));
    if uoffset > 0 {
        let mut skipped = 0usize;
        while skipped < uoffset {
            let buf = reader.fill_buf()?;
            if buf.is_empty() {
                break;
            }
            let take = (uoffset - skipped).min(buf.len());
            reader.consume(take);
            skipped += take;
        }
    }
    Ok(reader)
}
