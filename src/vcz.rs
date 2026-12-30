//! Local and cloud-native (`https://`, `http://`, `s3://`, `gs://`) bio2zarr SNP reader.
//! The variant axes must share a chunk grid.
#[cfg(feature = "cloud")]
mod cloud;
mod local;
pub mod stream;
pub use crate::io::{DosageBlock, Filter, QcSummary, Query, RegionQuery, SampleQc};
use crate::{Callable, Counts, HaplotypeMask, Result, Window, Windows};
use std::time::{Duration, Instant};
use std::{collections::HashMap, path::Path, sync::Arc};
use std::{collections::VecDeque, sync::mpsc};
use zarrs::{
    array::{
        Array, ArrayShardedExt, ArrayShardedReadableExt, ArrayShardedReadableExtCache, data_type,
    },
    group::Group,
};

type Store = local::Store;
type Field = Array<Store>;

#[derive(Clone, Copy)]
struct DirectInt {
    typesize: u8,
    fill: i64,
}

#[derive(Clone, Copy)]
struct DirectBool {
    fill: bool,
}

pub struct Dataset {
    store: Arc<Store>,
    samples: Vec<String>,
    contigs: Vec<String>,
    index: Option<Field>,
    gt: Field,
    gt_shard_cache: Option<ArrayShardedReadableExtCache>,
    direct_blosc: bool,
    chrom_direct: Option<DirectInt>,
    pos_direct: Option<DirectInt>,
    filter_direct: Option<DirectBool>,
    allele_direct: bool,
    chrom: Field,
    pos: Field,
    alleles: Field,
    filters: Option<Field>,
    pass: Option<usize>,
    tile_len: usize,
    fill: i8,
    pool: std::sync::Mutex<Option<Arc<rayon::ThreadPool>>>,
    rows: usize,
    cols: usize,
    ploidy: usize,
}

#[derive(Debug, Default)]
pub struct Metrics {
    pub genotype_chunks: usize,
    pub decoded_genotype_bytes: usize,
    pub bytes_read: usize,
    pub excluded: usize,
    pub masked: usize,
    pub selected_genotypes: usize,
    pub candidate_chunks: usize,
    pub index_chunks: usize,
    pub index_time: Duration,
    pub peak_batch: usize,
    pub workers: usize,
    pub scratch_bytes: usize,
    pub setup_time: Duration,
    pub selection_time: Duration,
    pub decode_time: Duration,
    pub count_time: Duration,
    pub reduction_time: Duration,
}

fn elements(dims: &[usize]) -> Result<usize> {
    dims.iter()
        .try_fold(1usize, |p, &d| p.checked_mul(d))
        .filter(|&n| n > 0 && n <= isize::MAX as usize)
        .ok_or_else(|| "invalid or overflowing chunk shape".into())
}
fn grid_shape(a: &Field) -> Result<Vec<usize>> {
    let meta = serde_json::to_value(a.metadata())?;
    let raw = if meta["zarr_format"] == 3 {
        // For sharded Zarr v3 arrays, align on the inner chunk shape so zarrs
        // fetches only the needed sub-chunks via HTTP Range requests.
        if let Some(inner) = meta["codecs"]
            .as_array()
            .and_then(|cs| cs.iter().find(|c| c["name"] == "sharding_indexed"))
            .and_then(|c| c["configuration"]["chunk_shape"].as_array())
        {
            serde_json::Value::Array(inner.clone())
        } else {
            meta["chunk_grid"]["configuration"]["chunk_shape"].clone()
        }
    } else {
        meta["chunks"].clone()
    };
    let shape: Vec<usize> = serde_json::from_value(raw)?;
    if shape.len() != a.shape().len() {
        return Err("invalid Zarr chunk grid".into());
    }
    elements(&shape)?;
    Ok(shape)
}
fn chunk<T: zarrs::array::FromArrayBytes>(a: &Field, key: &[u64]) -> Result<T> {
    Ok(a.retrieve_chunk_opt(
        key,
        &zarrs::array::CodecOptions::default().with_concurrent_target(1),
    )?)
}

fn gt_chunk<T: zarrs::array::FromArrayBytes>(ds: &Dataset, key: &[u64]) -> Result<T> {
    let opts = zarrs::array::CodecOptions::default().with_concurrent_target(1);
    if let Some(ref cache) = ds.gt_shard_cache {
        Ok(ds.gt.retrieve_subchunk_opt(cache, key, &opts)?)
    } else {
        Ok(ds.gt.retrieve_chunk_opt(key, &opts)?)
    }
}

fn direct_int_meta(meta: &serde_json::Value) -> Option<DirectInt> {
    if meta["zarr_format"] != 2
        || meta["order"] != "C"
        || !(meta["filters"].is_null() || meta["filters"].as_array().is_some_and(Vec::is_empty))
        || meta["compressor"]["id"] != "blosc"
    {
        return None;
    }
    let typesize = match meta["dtype"].as_str()? {
        "|i1" => 1,
        "<i2" if cfg!(target_endian = "little") => 2,
        "<i4" if cfg!(target_endian = "little") => 4,
        "<i8" if cfg!(target_endian = "little") => 8,
        _ => return None,
    };
    let fill = if meta["fill_value"].is_null() {
        0
    } else {
        meta["fill_value"].as_i64()?
    };
    Some(DirectInt { typesize, fill })
}

fn direct_bool_meta(meta: &serde_json::Value) -> Option<DirectBool> {
    if meta["zarr_format"] != 2
        || meta["order"] != "C"
        || meta["dtype"] != "|b1"
        || !(meta["filters"].is_null() || meta["filters"].as_array().is_some_and(Vec::is_empty))
        || meta["compressor"]["id"] != "blosc"
    {
        return None;
    }
    let fill = if meta["fill_value"].is_null() {
        false
    } else {
        meta["fill_value"].as_bool()?
    };
    Some(DirectBool { fill })
}

fn direct_allele_meta(meta: &serde_json::Value) -> bool {
    meta["zarr_format"] == 2
        && meta["order"] == "C"
        && meta["dtype"] == "|O"
        && meta["compressor"]["id"] == "blosc"
        && meta["filters"]
            .as_array()
            .is_some_and(|f| f.len() == 1 && f[0]["id"] == "vlen-utf8")
}

fn decode_int_slice(raw: &[u8], typesize: u8, out: &mut Vec<i64>) -> Result<()> {
    out.clear();
    match typesize {
        1 => out.extend(raw.iter().map(|&b| i64::from(b as i8))),
        2 => {
            let (chunks, rem) = raw.as_chunks::<2>();
            if !rem.is_empty() {
                return Err("misaligned int16 coordinate chunk".into());
            }
            out.extend(chunks.iter().map(|&b| i64::from(i16::from_le_bytes(b))));
        }
        4 => {
            let (chunks, rem) = raw.as_chunks::<4>();
            if !rem.is_empty() {
                return Err("misaligned int32 coordinate chunk".into());
            }
            out.extend(chunks.iter().map(|&b| i64::from(i32::from_le_bytes(b))));
        }
        8 => {
            let (chunks, rem) = raw.as_chunks::<8>();
            if !rem.is_empty() {
                return Err("misaligned int64 coordinate chunk".into());
            }
            out.extend(chunks.iter().map(|&b| i64::from_le_bytes(b)));
        }
        _ => return Err("unsupported coordinate width".into()),
    }
    Ok(())
}

fn read_blosc_bytes(
    store: &Store,
    field: &Field,
    key: &[u64],
    typesize: u8,
    expected: Option<usize>,
    max_bytes: usize,
    b: &mut Block,
) -> Result<bool> {
    if !store.read_into(&field.chunk_key(key), &mut b.src)? {
        return Ok(false);
    }
    decode_blosc_bytes(&b.src, typesize, expected, max_bytes, &mut b.raw)?;
    Ok(true)
}

fn parse_allele_bit(allele: &[u8], contig: &str, pos: u64) -> Result<u8> {
    match allele {
        b"" => Ok(0),
        b"A" => Ok(1),
        b"C" => Ok(2),
        b"G" => Ok(4),
        b"T" => Ok(8),
        _ => Err(format!("expected SNP at {contig}:{pos}").into()),
    }
}

#[inline(always)]
fn read_u32_le(raw: &[u8], pos: usize) -> u32 {
    u32::from_le_bytes(raw[pos..pos + 4].try_into().unwrap())
}

#[inline(always)]
fn skip_vlen_row(raw: &[u8], cursor: &mut usize, width: usize) -> Result<()> {
    let mut pos = *cursor;
    if width == 2
        && pos <= raw.len()
        && raw.len() - pos >= 10
        && read_u32_le(raw, pos) == 1
        && read_u32_le(raw, pos + 5) == 1
    {
        *cursor = pos + 10;
        return Ok(());
    }
    if width == 4
        && pos <= raw.len()
        && raw.len() - pos >= 18
        && read_u32_le(raw, pos) == 1
        && read_u32_le(raw, pos + 5) == 1
        && read_u32_le(raw, pos + 10) == 0
        && read_u32_le(raw, pos + 14) == 0
    {
        *cursor = pos + 18;
        return Ok(());
    }
    for _ in 0..width {
        if pos > raw.len() || raw.len() - pos < 4 {
            return Err("invalid allele offsets".into());
        }
        let len = read_u32_le(raw, pos) as usize;
        let data_start = pos + 4;
        if len > raw.len() - data_start {
            return Err("invalid allele offsets".into());
        }
        pos = data_start + len;
    }
    *cursor = pos;
    Ok(())
}

/// Validate variable-length Zarr allele tile with width-2/width-4 fast paths.
///
/// Optimized from `ideavolve` task `vcz_validate_vlen_alleles` (1.83× overall, 2.11× sparse).
fn validate_vlen_alleles(
    raw: &[u8],
    rows: usize,
    width: usize,
    contig: &str,
    sites: &mut [Site],
) -> Result<()> {
    let total = rows.checked_mul(width).ok_or("invalid allele tile shape")?;
    if raw.len() < 4 {
        return Err("truncated allele chunk".into());
    }
    if read_u32_le(raw, 0) as usize != total {
        return Err("invalid allele tile length".into());
    }
    let mut row_idx = 0usize;
    let mut cursor = 4usize;
    for s in sites.iter_mut() {
        while row_idx < s.row {
            skip_vlen_row(raw, &mut cursor, width)?;
            row_idx += 1;
        }
        // Fast path: biallelic single-byte SNP for width 2.
        if width == 2 && cursor <= raw.len() && raw.len() - cursor >= 10 {
            let head = u64::from_le_bytes(raw[cursor..cursor + 8].try_into().unwrap());
            let tail = u16::from_le_bytes(raw[cursor + 8..cursor + 10].try_into().unwrap());
            if head & !(0xffu64 << 32) == (1u64 | (1u64 << 40)) && tail & 0xff == 0 {
                let b0 = parse_allele_bit(&raw[cursor + 4..cursor + 5], contig, s.pos)?;
                let b1 = parse_allele_bit(&raw[cursor + 9..cursor + 10], contig, s.pos)?;
                if b0 == 0 || b0 == b1 {
                    return Err("duplicate or missing reference allele".into());
                }
                s.alleles = 2;
                s.ref_b = raw[cursor + 4];
                s.alt_b = raw[cursor + 9];
                cursor += 10;
                row_idx += 1;
                continue;
            }
        }
        // Fast path: biallelic / triallelic single-byte SNP for width 4.
        if width == 4 && cursor <= raw.len() && raw.len() - cursor >= 18 {
            let w0 = u64::from_le_bytes(raw[cursor..cursor + 8].try_into().unwrap());
            let w1 = u64::from_le_bytes(raw[cursor + 8..cursor + 16].try_into().unwrap());
            let w2 = u16::from_le_bytes(raw[cursor + 16..cursor + 18].try_into().unwrap());
            if w0 & !(0xffu64 << 32) == (1u64 | (1u64 << 40))
                && w1 & !(0xffu64 << 8) == 0
                && w2 == 0
            {
                let b0 = parse_allele_bit(&raw[cursor + 4..cursor + 5], contig, s.pos)?;
                let b1 = parse_allele_bit(&raw[cursor + 9..cursor + 10], contig, s.pos)?;
                if b0 == 0 || b0 == b1 {
                    return Err("duplicate or missing reference allele".into());
                }
                s.alleles = 2;
                s.ref_b = raw[cursor + 4];
                s.alt_b = raw[cursor + 9];
                cursor += 18;
                row_idx += 1;
                continue;
            }
            if raw.len() - cursor >= 19
                && read_u32_le(raw, cursor) == 1
                && read_u32_le(raw, cursor + 5) == 1
                && read_u32_le(raw, cursor + 10) == 1
                && read_u32_le(raw, cursor + 15) == 0
            {
                let b0 = parse_allele_bit(&raw[cursor + 4..cursor + 5], contig, s.pos)?;
                let b1 = parse_allele_bit(&raw[cursor + 9..cursor + 10], contig, s.pos)?;
                let b2 = parse_allele_bit(&raw[cursor + 14..cursor + 15], contig, s.pos)?;
                if b0 == b1 || b0 == b2 || b1 == b2 {
                    return Err("duplicate or non-trailing empty allele".into());
                }
                s.alleles = 3;
                s.ref_b = raw[cursor + 4];
                s.alt_b = raw[cursor + 9];
                cursor += 19;
                row_idx += 1;
                continue;
            }
        }
        let mut seen = 0u8;
        for j in 0..width {
            if cursor > raw.len() || raw.len() - cursor < 4 {
                return Err("invalid allele offsets".into());
            }
            let len = read_u32_le(raw, cursor) as usize;
            let start = cursor + 4;
            if len > raw.len() - start {
                return Err("invalid allele offsets".into());
            }
            let allele = &raw[start..start + len];
            cursor = start + len;
            let bit = parse_allele_bit(allele, contig, s.pos)?;
            if bit == 0 {
                continue;
            }
            if j != s.alleles || seen & bit != 0 {
                return Err("duplicate or non-trailing empty allele".into());
            }
            if j == 0 {
                s.ref_b = allele[0];
            } else if j == 1 {
                s.alt_b = allele[0];
            }
            seen |= bit;
            s.alleles += 1;
        }
        if s.alleles == 0 {
            return Err("missing reference allele".into());
        }
        row_idx += 1;
    }
    Ok(())
}

fn integers(a: &Field, key: &[u64]) -> Result<Vec<i64>> {
    macro_rules! read {
        ($dtype:ident,$ty:ty) => {
            if *a.data_type() == data_type::$dtype() {
                return Ok(chunk::<Vec<$ty>>(a, key)?
                    .into_iter()
                    .map(i64::from)
                    .collect());
            }
        };
    }
    read!(int8, i8);
    read!(int16, i16);
    read!(int32, i32);
    read!(int64, i64);
    Err("expected signed integer coordinates".into())
}

#[derive(Debug)]
struct Run {
    start: usize,
    end: usize,
    group: usize,
}

/// A contiguous slice of one site in store order, borrowed from a decoded tile.
pub struct Calls<'a> {
    pub position: u64,
    pub first_sample: usize,
    pub population: usize,
    pub ploidy: usize,
    pub n_alleles: usize,
    pub values: &'a [i8],
}

impl Dataset {
    pub fn samples(&self) -> &[String] {
        &self.samples
    }
    pub fn contigs(&self) -> &[String] {
        &self.contigs
    }

    /// Return `true` when backed by a remote cloud URI (`http://`, `https://`, `s3://`, `gs://`).
    pub fn is_remote(&self) -> bool {
        self.store.is_remote()
    }

    /// Return `true` when consolidated Zarr v2 `.zmetadata` was loaded in a single request.
    pub fn has_consolidated_metadata(&self) -> bool {
        self.store.has_consolidated_metadata()
    }

    /// Open a local VCF Zarr store or remote URI (`https://`, `http://`, `s3://`, `gs://`).
    pub fn open_uri(uri: &str) -> Result<Self> {
        Self::open(Path::new(uri))
    }

    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let store = Arc::new(local::Store::open(path.as_ref())?);
        let has_ids = store.exists("filter_id")?;
        let has_flags = store.exists("variant_filter")?;
        let indexed = store.exists("region_index")?;
        let root = Group::open(store.clone(), "/")?;
        let version = root
            .attributes()
            .get("vcf_zarr_version")
            .and_then(|v| v.as_str());
        if !matches!(version, Some("0.4" | "0.5")) {
            return Err(format!("expected VCF Zarr 0.4 or 0.5, got {version:?}").into());
        }
        let open = |name| Array::open(store.clone(), name);
        let strings = |name| -> Result<Vec<String>> {
            let a = open(name)?;
            if a.shape().len() != 1 {
                return Err("expected one-dimensional identifiers".into());
            }
            Ok(a.retrieve_array_subset(&a.subset_all())?)
        };
        let samples = strings("/sample_id")?;
        let contigs = strings("/contig_id")?;
        for identifiers in [&samples, &contigs] {
            if identifiers
                .iter()
                .collect::<std::collections::HashSet<_>>()
                .len()
                != identifiers.len()
            {
                return Err("duplicate sample or contig IDs".into());
            }
        }
        let ids = if has_ids {
            strings("/filter_id")?
        } else {
            vec![]
        };
        let pass = ids.iter().position(|s| s == "PASS");
        let index = indexed.then(|| open("/region_index")).transpose()?;
        let gt = open("/call_genotype")?;
        // Only this exact storage layout can be decoded directly into the
        // reusable signed-byte buffer. All transformations otherwise use zarrs.
        let meta = serde_json::to_value(gt.metadata())?;
        let direct_blosc = meta["zarr_format"] == 2
            && meta["order"] == "C"
            && meta["dtype"] == "|i1"
            && (meta["filters"].is_null() || meta["filters"].as_array().is_some_and(Vec::is_empty))
            && meta["compressor"]["id"] == "blosc";
        let chrom = open("/variant_contig")?;
        let pos = open("/variant_position")?;
        let alleles = open("/variant_allele")?;
        let filters = has_flags.then(|| open("/variant_filter")).transpose()?;
        let chrom_direct = direct_int_meta(&serde_json::to_value(chrom.metadata())?);
        let pos_direct = direct_int_meta(&serde_json::to_value(pos.metadata())?);
        let filter_direct = filters
            .as_ref()
            .map(|a| serde_json::to_value(a.metadata()))
            .transpose()?
            .and_then(|m| direct_bool_meta(&m));
        let allele_direct = direct_allele_meta(&serde_json::to_value(alleles.metadata())?);
        let fill = if *gt.data_type() == data_type::int8() {
            i8::try_from(meta["fill_value"].as_i64().unwrap_or(0))?
        } else {
            0
        };
        let [n, s, p] = *gt.shape() else {
            return Err("expected 3D genotypes".into());
        };
        if s != samples.len() as u64
            || p == 0
            || ![data_type::int8(), data_type::int16()].contains(gt.data_type())
            || *alleles.data_type() != data_type::string()
            || alleles.shape().get(1) == Some(&0)
            || chrom.shape() != [n]
            || pos.shape() != [n]
            || alleles.shape().len() != 2
            || alleles.shape()[0] != n
            || filters.as_ref().is_some_and(|a| {
                *a.data_type() != data_type::bool()
                    || a.shape().len() != 2
                    || a.shape()[0] != n
                    || (has_ids && a.shape()[1] != ids.len() as u64)
            })
        {
            return Err(
                "unsupported field dimensions or types (expected int8 or int16 genotypes)".into(),
            );
        }
        let grid = grid_shape(&gt)?;
        let tile_len = elements(&grid)?;
        for a in [&chrom, &pos].into_iter().chain(index.iter()) {
            if ![
                data_type::int8(),
                data_type::int16(),
                data_type::int32(),
                data_type::int64(),
            ]
            .contains(a.data_type())
            {
                return Err("expected signed coordinates".into());
            }
        }
        elements(&grid_shape(&alleles)?)?;
        if let Some(a) = &filters {
            let shape = grid_shape(a)?;
            elements(&shape)?;
            if shape != [grid[0], a.shape()[1] as usize] {
                return Err("invalid filter grid".into());
            }
        }
        let (rows, cols, ploidy) = (grid[0], grid[1], grid[2]);
        if ploidy as u64 != p
            || grid_shape(&chrom)? != [rows]
            || grid_shape(&pos)? != [rows]
            || grid_shape(&alleles)? != [rows, alleles.shape()[1] as usize]
        {
            return Err("expected aligned variant chunks and unsplit inner axes".into());
        }
        let gt_shard_cache = gt
            .is_sharded()
            .then(|| ArrayShardedReadableExtCache::new(&gt));
        Ok(Self {
            store,
            samples,
            contigs,
            index,
            gt,
            gt_shard_cache,
            direct_blosc,
            chrom_direct,
            pos_direct,
            filter_direct,
            allele_direct,
            tile_len,
            fill,
            pool: Default::default(),
            chrom,
            pos,
            alleles,
            filters,
            pass,
            rows,
            cols,
            ploidy,
        })
    }

    fn selection(&self, groups: [&[&str]; 2]) -> Result<Vec<Vec<Run>>> {
        let lookup: HashMap<_, _> = self
            .samples
            .iter()
            .enumerate()
            .map(|(i, s)| (s.as_str(), i))
            .collect();
        if lookup.len() != self.samples.len() {
            return Err("duplicate sample IDs".into());
        }
        let mut seen = vec![false; self.samples.len()];
        let mut tiles = vec![vec![]; self.samples.len().div_ceil(self.cols)];
        for (group, ids) in groups.iter().enumerate() {
            if ids.is_empty() {
                return Err("empty population".into());
            }
            for &id in *ids {
                let &i = lookup
                    .get(id)
                    .ok_or_else(|| format!("unknown sample {id}"))?;
                if seen[i] {
                    return Err(format!("duplicate sample selection {id}").into());
                }
                seen[i] = true;
                tiles[i / self.cols].push((i % self.cols, group));
            }
        }
        Ok(tiles
            .into_iter()
            .map(|mut members| {
                members.sort_unstable();
                let mut runs: Vec<Run> = Vec::new();
                for (col, group) in members {
                    if let Some(last) = runs.last_mut()
                        && last.group == group
                        && last.end == col
                    {
                        last.end += 1;
                    } else {
                        runs.push(Run {
                            start: col,
                            end: col + 1,
                            group,
                        });
                    }
                }
                runs
            })
            .collect())
    }

    /// Serial convenience API. Use scan for masks and parallelism.
    pub fn scan_all_callable(&self, q: &Query, emit: impl FnMut(Window)) -> Result<Metrics> {
        self.scan(q, Options::default(), emit)
    }

    pub fn scan(&self, q: &Query, options: Options, emit: impl FnMut(Window)) -> Result<Metrics> {
        self.execute(q, options, emit, Mode::Count)
    }

    /// Read the same tiles as scan, omitting counting and window reduction.
    pub fn decode(&self, q: &Query, options: Options) -> Result<Metrics> {
        self.execute(q, options, |_| {}, Mode::Decode)
    }

    /// Visit selected raw calls in tile order, which can revisit a position.
    pub fn visit_calls(&self, q: &Query, mut visit: impl FnMut(Calls<'_>)) -> Result<Metrics> {
        self.execute(q, Options::default(), |_| {}, Mode::Visit(&mut visit))
    }

    fn execute(
        &self,
        q: &Query,
        options: Options,
        emit: impl FnMut(Window),
        mut mode: Mode,
    ) -> Result<Metrics> {
        let mut windows = Windows::with_mask(q.region, options.callable, emit)?;
        let started = Instant::now();
        if matches!(q.filter, Filter::Pass) && (self.filters.is_none() || self.pass.is_none()) {
            return Err("PASS selection requires filter_id with PASS and variant_filter".into());
        }
        let tiles = self.selection(q.populations)?;
        let cid = self
            .contigs
            .iter()
            .position(|s| s == q.contig)
            .ok_or("unknown contig")? as i64;

        let chunks = (self.gt.shape()[0] as usize).div_ceil(self.rows);
        let index = self
            .index
            .as_ref()
            .filter(|_| options.use_index && chunks > 0);
        // Allow for encoded input, decoded output, codec scratch and per-site data.
        let index_bytes = if let Some(a) = index {
            if a.shape().len() != 2 || a.shape()[1] != 6 || grid_shape(a)?[1] != 6 {
                return Err("expected a six-column region index".into());
            }
            grid_shape(a)?[0].saturating_mul(6 * 24)
        } else {
            0
        };
        let tile = self.cols.saturating_mul(self.ploidy).saturating_mul(
            if *self.gt.data_type() == data_type::int16() {
                8
            } else {
                4
            },
        );
        let row = tile
            .saturating_add(256)
            .saturating_add((self.alleles.shape()[1] as usize).saturating_mul(64))
            .saturating_add(self.filters.as_ref().map_or(0, |a| a.shape()[1] as usize));
        let slot = self.rows.saturating_mul(row);
        let workers = options
            .workers
            .min(chunks.max(1))
            .min(options.scratch_limit.saturating_sub(index_bytes) / slot);
        if workers == 0 {
            return Err(format!(
                "need at least one worker and {} estimated scratch bytes",
                index_bytes.saturating_add(slot)
            )
            .into());
        }
        let pool = if workers > 1 {
            let mut cached = self.pool.lock().map_err(|_| "worker pool unavailable")?;
            if cached
                .as_ref()
                .is_none_or(|p| p.current_num_threads() != workers)
            {
                *cached = Some(Arc::new(
                    rayon::ThreadPoolBuilder::new()
                        .num_threads(workers)
                        .build()?,
                ));
            }
            cached.clone()
        } else {
            None
        };
        let mut metrics = Metrics {
            workers,
            scratch_bytes: index_bytes + workers * slot,
            ..Default::default()
        };
        let sparse: Vec<Option<SparsePlan>> = tiles
            .iter()
            .map(|runs| {
                if self.ploidy != 1 || runs.len() < 4 {
                    return None;
                }
                let mut groups = [vec![], vec![]];
                for run in runs {
                    groups[run.group].extend(run.start..run.end)
                }
                if (groups[0].len() + groups[1].len()) * 8 >= self.cols
                    && let Ok(mask) = HaplotypeMask::new(self.cols, [&groups[0], &groups[1]])
                {
                    return Some(SparsePlan::Mask(mask));
                }
                Some(SparsePlan::Indices(groups))
            })
            .collect();
        let plan = Plan {
            sparse,
            ds: self,
            q,
            cid,
            tiles,
            callable: options.callable,
        };
        let count = matches!(mode, Mode::Count);
        let mut prev = 0;
        let mut retained = 0;
        metrics.setup_time = started.elapsed();
        let pb = crate::progress::Task::bar(
            chunks.max(1) as u64,
            format!("vcz scan ({}, {}t)", q.contig, workers),
            "chunks",
        );
        let mut reduce = |block: &Block| -> Result<()> {
            let t = Instant::now();
            metrics.candidate_chunks += 1;
            pb.inc(1);
            let m = &block.metrics;
            metrics.bytes_read += m.bytes_read;
            metrics.genotype_chunks += m.genotype_chunks;
            metrics.decoded_genotype_bytes += m.decoded_genotype_bytes;
            metrics.selected_genotypes += m.selected_genotypes;
            metrics.masked += m.masked;
            metrics.excluded += m.excluded;
            metrics.selection_time += m.selection_time;
            metrics.decode_time += m.decode_time;
            metrics.count_time += m.count_time;
            if let Some((first, last)) = block.bounds {
                if first < prev {
                    return Err("unsorted positions across variant chunks".into());
                }
                prev = last;
            }
            for site in &block.sites {
                if site.pos <= retained {
                    return Err("duplicate or unordered retained positions".into());
                }
                retained = site.pos;
                if count {
                    windows.push(site.pos, site.groups)?;
                }
            }

            metrics.reduction_time += t.elapsed();
            Ok(())
        };
        let mut index_metrics = Metrics::default();
        if let Some(pool) = pool {
            if matches!(mode, Mode::Visit(_)) {
                return Err("raw callbacks require serial execution".into());
            }
            // One receiver per active slot preserves genomic order without a
            // whole-batch barrier. On failure scoped jobs finish before return.
            let plan = &plan;
            pool.in_place_scope(|scope| -> Result<()> {
                let mut pending = VecDeque::<mpsc::Receiver<Result<Block>>>::with_capacity(workers);
                plan.candidates(index, chunks, &mut index_metrics, |k| {
                    let mut block = if pending.len() == workers {
                        let done = pending.pop_front().unwrap().recv()??;
                        reduce(&done)?;
                        done
                    } else {
                        Block::default()
                    };
                    let (send, receive) = mpsc::sync_channel(1);
                    scope.spawn(move |_| {
                        let action = if count { Mode::Count } else { Mode::Decode };
                        let result = plan.read(k, &mut block, action).map(|()| block);
                        let _ = send.send(result);
                    });
                    pending.push_back(receive);
                    metrics.peak_batch = metrics.peak_batch.max(pending.len());
                    Ok(())
                })?;
                for receiver in pending {
                    let done = receiver.recv()??;
                    reduce(&done)?;
                }
                Ok(())
            })?;
        } else {
            let mut block = Block::default();
            plan.candidates(index, chunks, &mut index_metrics, |k| {
                metrics.peak_batch = 1;
                let action = match &mut mode {
                    Mode::Visit(f) => Mode::Visit(*f),
                    Mode::Count => Mode::Count,
                    Mode::Decode => Mode::Decode,
                };
                plan.read(k, &mut block, action)?;
                reduce(&block)
            })?;
        }
        metrics.bytes_read += index_metrics.bytes_read;
        metrics.index_time = index_metrics.index_time;
        metrics.index_chunks = index_metrics.index_chunks;
        if count {
            let t = Instant::now();
            windows.finish();
            metrics.reduction_time += t.elapsed();
        }

        Ok(metrics)
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Options<'a> {
    pub workers: usize,
    /// Estimated working-buffer budget, excluding sample metadata and thread stacks.
    pub scratch_limit: usize,
    pub callable: Callable<'a>,
    pub use_index: bool,
}
impl Default for Options<'_> {
    fn default() -> Self {
        Self {
            workers: 1,
            scratch_limit: 256 << 20,
            callable: Callable::All,
            use_index: true,
        }
    }
}

enum Mode<'a> {
    Count,
    Decode,
    Visit(&'a mut dyn FnMut(Calls<'_>)),
}
struct Site {
    row: usize,
    pos: u64,
    alleles: usize,
    ref_b: u8,
    alt_b: u8,
    groups: [Counts; 2],
}
enum SparsePlan {
    Mask(HaplotypeMask),
    Indices([Vec<usize>; 2]),
}

#[derive(Default)]
struct Block {
    bounds: Option<(u64, u64)>,
    src: Vec<u8>,
    raw: Vec<u8>,
    chrom: Vec<i64>,
    pos: Vec<i64>,
    flags: Vec<bool>,
    data: Vec<i8>,
    sites: Vec<Site>,
    metrics: Metrics,
}
struct Plan<'a> {
    ds: &'a Dataset,
    q: &'a Query<'a>,
    cid: i64,
    tiles: Vec<Vec<Run>>,
    sparse: Vec<Option<SparsePlan>>,
    callable: Callable<'a>,
}
impl Plan<'_> {
    fn candidates(
        &self,
        index: Option<&Field>,
        chunks: usize,
        metrics: &mut Metrics,
        mut enqueue: impl FnMut(u64) -> Result<()>,
    ) -> Result<()> {
        if let Some(a) = index {
            let rows = grid_shape(a)?[0];
            let n = a.shape()[0] as usize;

            let mut last_key = None;
            let mut covered = 0usize;
            for base in (0..n).step_by(rows) {
                let t = Instant::now();
                let before = local::bytes();
                let data = integers(a, &[(base / rows) as u64, 0])?;
                metrics.bytes_read += local::bytes().wrapping_sub(before);
                if data.len() != rows * 6 {
                    return Err("invalid index tile length".into());
                }
                metrics.index_chunks += 1;
                // One chunk may have several rows, one per contig.
                let mut candidates = Vec::new();
                for r in data.as_chunks::<6>().0.iter().take((n - base).min(rows)) {
                    let [k, c, start, end, _, _] = *r;
                    if k < 0
                        || k as usize >= chunks
                        || start < 1
                        || end < start
                        || c < 0
                        || c as usize >= self.ds.contigs.len()
                        || last_key.is_some_and(|prev| (k, c) <= prev)
                    {
                        return Err("invalid region index".into());
                    }
                    if k as usize > covered {
                        return Err("missing chunk in region index".into());
                    }
                    covered = k as usize + 1;
                    last_key = Some((k, c));
                    if c == self.cid
                        && start as u64 <= self.q.region.end
                        && end as u64 >= self.q.region.start
                    {
                        candidates.push(k as u64);
                    }
                }
                drop(data);
                let elapsed = t.elapsed();
                for k in candidates {
                    enqueue(k)?;
                }
                metrics.index_time += elapsed;
            }
            if covered != chunks {
                return Err("incomplete region index".into());
            }
        } else {
            for k in 0..chunks {
                enqueue(k as u64)?;
            }
        }

        Ok(())
    }

    fn select(&self, k: u64, b: &mut Block) -> Result<()> {
        let d = self.ds;
        let len = (d.gt.shape()[0] as usize - k as usize * d.rows).min(d.rows);
        #[cfg(feature = "cloud")]
        struct Prefetched {
            chrom: Option<Vec<u8>>,
            pos: Option<Vec<u8>>,
            filter: Option<Vec<u8>>,
            alleles: Option<Vec<u8>>,
        }
        // On remote cloud stores, overlap chrom/pos/filter/allele GETs in one RTT wave
        // instead of 4 sequential HTTP round-trips per variant block.
        #[cfg(feature = "cloud")]
        let prefetched: Option<Prefetched> = if d.store.is_remote()
            && d.chrom_direct.is_some()
            && d.pos_direct.is_some()
            && d.allele_direct
        {
            let ck_c = d.chrom.chunk_key(&[k]);
            let ck_p = d.pos.chunk_key(&[k]);
            let ck_f = d
                .filters
                .as_ref()
                .filter(|_| matches!(self.q.filter, Filter::Pass) && d.filter_direct.is_some())
                .map(|a| a.chunk_key(&[k, 0]));
            let ck_a = d.alleles.chunk_key(&[k, 0]);
            let fetch_opt = |key: &zarrs::storage::StoreKey| -> Result<Option<Vec<u8>>> {
                let mut v = Vec::new();
                if d.store.read_into(key, &mut v)? {
                    Ok(Some(v))
                } else {
                    Ok(None)
                }
            };
            let ((rc, rp), (rf, ra)) = rayon::join(
                || rayon::join(|| fetch_opt(&ck_c), || fetch_opt(&ck_p)),
                || {
                    rayon::join(
                        || ck_f.as_ref().map_or(Ok(None), fetch_opt),
                        || fetch_opt(&ck_a),
                    )
                },
            );
            Some(Prefetched {
                chrom: rc?,
                pos: rp?,
                filter: rf?,
                alleles: ra?,
            })
        } else {
            None
        };
        let all_cid = if let Some(spec) = d.chrom_direct {
            let expected = d
                .rows
                .checked_mul(spec.typesize as usize)
                .ok_or("overflow")?;
            #[cfg(feature = "cloud")]
            let found = if let Some(ref pf) = prefetched {
                if let Some(src) = &pf.chrom {
                    decode_blosc_bytes(src, spec.typesize, Some(expected), expected, &mut b.raw)?;
                    true
                } else {
                    false
                }
            } else {
                read_blosc_bytes(
                    &d.store,
                    &d.chrom,
                    &[k],
                    spec.typesize,
                    Some(expected),
                    expected,
                    b,
                )?
            };
            #[cfg(not(feature = "cloud"))]
            let found = read_blosc_bytes(
                &d.store,
                &d.chrom,
                &[k],
                spec.typesize,
                Some(expected),
                expected,
                b,
            )?;
            if found {
                decode_int_slice(&b.raw, spec.typesize, &mut b.chrom)?;
                if b.chrom.len() != d.rows {
                    return Err("invalid contig tile".into());
                }
                if !b.chrom[..len].contains(&self.cid) {
                    return Ok(());
                }
                false
            } else if spec.fill != self.cid {
                return Ok(());
            } else {
                true
            }
        } else {
            b.chrom = integers(&d.chrom, &[k])?;
            if b.chrom.len() != d.rows {
                return Err("invalid contig tile".into());
            }
            if !b.chrom[..len].contains(&self.cid) {
                return Ok(());
            }
            false
        };
        if let Some(spec) = d.pos_direct {
            let expected = d
                .rows
                .checked_mul(spec.typesize as usize)
                .ok_or("overflow")?;
            #[cfg(feature = "cloud")]
            let found = if let Some(ref pf) = prefetched {
                if let Some(src) = &pf.pos {
                    decode_blosc_bytes(src, spec.typesize, Some(expected), expected, &mut b.raw)?;
                    true
                } else {
                    false
                }
            } else {
                read_blosc_bytes(
                    &d.store,
                    &d.pos,
                    &[k],
                    spec.typesize,
                    Some(expected),
                    expected,
                    b,
                )?
            };
            #[cfg(not(feature = "cloud"))]
            let found = read_blosc_bytes(
                &d.store,
                &d.pos,
                &[k],
                spec.typesize,
                Some(expected),
                expected,
                b,
            )?;
            if found {
                decode_int_slice(&b.raw, spec.typesize, &mut b.pos)?;
            } else {
                b.pos.clear();
                b.pos.resize(d.rows, spec.fill);
            }
        } else {
            b.pos = integers(&d.pos, &[k])?;
        }
        if b.pos.len() != d.rows {
            return Err("invalid position tile".into());
        }
        let region = self.q.region;
        for i in 0..len {
            if !all_cid && b.chrom[i] != self.cid {
                continue;
            }
            if b.pos[i] < 1 {
                return Err("invalid genomic position".into());
            }
            let p = b.pos[i] as u64;
            let (_, last) = b.bounds.get_or_insert((p, p));
            if p < *last {
                return Err("unsorted positions in variant chunk".into());
            }
            *last = p;
            if !(region.start..=region.end).contains(&p) {
                continue;
            }
            if !self.callable.contains(p) {
                b.metrics.masked += 1;
                continue;
            }
            b.sites.push(Site {
                row: i,
                pos: p,
                alleles: 0,
                ref_b: 0,
                alt_b: 0,
                groups: Default::default(),
            });
        }
        if b.sites.is_empty() {
            return Ok(());
        }
        if matches!(self.q.filter, Filter::Pass) {
            let filters = d.filters.as_ref().ok_or("missing filters")?;
            let pass = d.pass.ok_or("missing PASS column")?;
            let width = filters.shape()[1] as usize;
            let expected = d.rows.checked_mul(width).ok_or("overflow")?;
            let before = b.sites.len();
            if let Some(spec) = d.filter_direct {
                #[cfg(feature = "cloud")]
                let found = if let Some(ref pf) = prefetched {
                    if let Some(src) = &pf.filter {
                        decode_blosc_bytes(src, 1, Some(expected), expected, &mut b.raw)?;
                        true
                    } else {
                        false
                    }
                } else {
                    read_blosc_bytes(&d.store, filters, &[k, 0], 1, Some(expected), expected, b)?
                };
                #[cfg(not(feature = "cloud"))]
                let found =
                    read_blosc_bytes(&d.store, filters, &[k, 0], 1, Some(expected), expected, b)?;
                if found {
                    if b.raw.iter().any(|&v| v > 1) {
                        return Err("invalid filter flag".into());
                    }
                    if width == 1 && pass == 0 {
                        b.sites.retain(|s| b.raw[s.row] == 1);
                    } else {
                        b.sites.retain(|s| {
                            let row = &b.raw[s.row * width..(s.row + 1) * width];
                            row[pass] == 1 && row.iter().filter(|&&v| v == 1).count() == 1
                        });
                    }
                } else {
                    let keep = spec.fill && width == 1;
                    if !keep {
                        b.sites.clear();
                    }
                }
            } else {
                b.flags = chunk(filters, &[k, 0])?;
                if b.flags.len() != expected {
                    return Err("invalid filter tile".into());
                }
                b.sites.retain(|s| {
                    let row = &b.flags[s.row * width..(s.row + 1) * width];
                    row[pass] && row.iter().filter(|&&v| v).count() == 1
                });
            }
            b.metrics.excluded = before - b.sites.len();
        }
        if b.sites.is_empty() {
            return Ok(());
        }
        let width = d.alleles.shape()[1] as usize;
        if d.allele_direct {
            #[cfg(feature = "cloud")]
            let found = if let Some(ref pf) = prefetched {
                if let Some(src) = &pf.alleles {
                    decode_blosc_bytes(src, 1, None, 64 << 20, &mut b.raw)?;
                    true
                } else {
                    false
                }
            } else {
                read_blosc_bytes(&d.store, &d.alleles, &[k, 0], 1, None, 64 << 20, b)?
            };
            #[cfg(not(feature = "cloud"))]
            let found = read_blosc_bytes(&d.store, &d.alleles, &[k, 0], 1, None, 64 << 20, b)?;
            if found {
                return validate_vlen_alleles(&b.raw, d.rows, width, self.q.contig, &mut b.sites);
            }
        }
        let zarrs::array::ArrayBytes::Variable(values) = chunk(&d.alleles, &[k, 0])? else {
            return Err("expected variable length alleles".into());
        };
        let offsets = values.offsets();
        if offsets.len() != d.rows * width + 1 {
            return Err("invalid allele tile length".into());
        }
        for s in &mut b.sites {
            let mut seen = 0u8;
            for (j, pair) in offsets[s.row * width..=(s.row + 1) * width]
                .windows(2)
                .enumerate()
            {
                let allele = values
                    .bytes()
                    .get(pair[0]..pair[1])
                    .ok_or("invalid allele offsets")?;
                let bit = parse_allele_bit(allele, self.q.contig, s.pos)?;
                if bit == 0 {
                    continue;
                }
                if j != s.alleles || seen & bit != 0 {
                    return Err("duplicate or non-trailing empty allele".into());
                }
                if j == 0 {
                    s.ref_b = allele[0];
                } else if j == 1 {
                    s.alt_b = allele[0];
                }
                seen |= bit;
                s.alleles += 1;
            }
            if s.alleles == 0 {
                return Err("missing reference allele".into());
            }
        }
        Ok(())
    }
    fn read(&self, k: u64, b: &mut Block, mut mode: Mode) -> Result<()> {
        let t = Instant::now();
        b.sites.clear();
        b.sites.reserve(self.ds.rows);
        b.bounds = None;
        b.metrics = Metrics::default();
        let before = local::bytes();
        self.select(k, b)?;
        b.metrics.bytes_read = local::bytes().wrapping_sub(before);
        let m = &mut b.metrics;
        m.selection_time = t.elapsed();
        if b.sites.is_empty() {
            return Ok(());
        }
        let d = self.ds;
        for (j, members) in self.tiles.iter().enumerate() {
            if members.is_empty() {
                continue;
            }
            let t = Instant::now();
            let before = local::bytes();
            let key = [k, j as u64, 0];
            let wide = *d.gt.data_type() == data_type::int16();
            if d.direct_blosc {
                b.data.resize(d.tile_len, 0);
                if d.store.read_into(&d.gt.chunk_key(&key), &mut b.src)? {
                    decode_blosc(&b.src, &mut b.data)?;
                } else {
                    b.data.fill(d.fill);
                }
            } else if wide {
                let v: Vec<i16> = gt_chunk(d, &key)?;
                b.data.clear();
                // Unselected high allele indices must not invalidate a SNP query.
                b.data
                    .extend(v.into_iter().map(|x| i8::try_from(x).unwrap_or(i8::MIN)));
            } else {
                b.data = gt_chunk(d, &key)?;
            }
            if b.data.len() != d.tile_len {
                return Err("invalid genotype tile length".into());
            }
            let data = &b.data;
            m.bytes_read += local::bytes().wrapping_sub(before);
            m.decode_time += t.elapsed();
            m.genotype_chunks += 1;
            m.decoded_genotype_bytes += data.len() * if wide { 2 } else { 1 };
            m.selected_genotypes +=
                b.sites.len() * members.iter().map(|r| r.end - r.start).sum::<usize>();
            if matches!(mode, Mode::Decode) {
                std::hint::black_box(&data);
                continue;
            }
            let t = Instant::now();
            for s in &mut b.sites {
                let row = s.row * d.cols;
                if let Some(plan) = &self.sparse[j]
                    && matches!(mode, Mode::Count)
                {
                    match plan {
                        SparsePlan::Mask(mask) => {
                            mask.add(&data[row..row + d.cols], s.alleles, &mut s.groups)?;
                        }
                        SparsePlan::Indices(indices) => {
                            for (g, ids) in s.groups.iter_mut().zip(indices) {
                                g.add_haplotypes(&data[row..row + d.cols], ids, s.alleles)?;
                            }
                        }
                    }
                    continue;
                }
                for run in members {
                    let values = &data[(row + run.start) * d.ploidy..(row + run.end) * d.ploidy];
                    if wide && values.contains(&i8::MIN) {
                        return Err("allele index exceeds SNP representation".into());
                    }
                    if let Mode::Visit(f) = &mut mode {
                        f(Calls {
                            position: s.pos,
                            first_sample: j * d.cols + run.start,
                            population: run.group,
                            ploidy: d.ploidy,
                            n_alleles: s.alleles,
                            values,
                        });
                    } else {
                        s.groups[run.group].add(values, d.ploidy, s.alleles)?;
                    }
                }
            }
            m.count_time += t.elapsed();
        }
        Ok(())
    }
}

fn decode_blosc_bytes(
    src: &[u8],
    typesize: u8,
    expected: Option<usize>,
    max_bytes: usize,
    dest: &mut Vec<u8>,
) -> Result<()> {
    let mut size = 0;
    if src.len() < 16 {
        return Err("truncated Blosc header".into());
    }
    if src[3] != typesize {
        return Err("unexpected Blosc typesize".into());
    }
    static BLOSC_INIT: std::sync::Once = std::sync::Once::new();
    // SAFETY: `Once::call_once` initializes Blosc once, thread-safely, before any decode call.
    BLOSC_INIT.call_once(|| unsafe {
        blosc_src::blosc_init();
    });
    // SAFETY: the validator receives a complete header, the slice's actual
    // length, and an exclusive output pointer. It validates the frame size
    // before Blosc's context API (which has no input length) sees the bytes.
    let valid =
        unsafe { blosc_src::blosc_cbuffer_validate(src.as_ptr().cast(), src.len(), &mut size) };
    if valid != 0 || size == 0 || size > max_bytes || expected.is_some_and(|e| size != e) {
        return Err("invalid Blosc frame or shape".into());
    }
    dest.resize(size, 0);
    // SAFETY: src was validated above and remains immutable. The nonoverlapping
    // destination is writable for exactly dest.len() bytes. No pointers escape.
    let written = unsafe {
        blosc_src::blosc_decompress_ctx(
            src.as_ptr().cast(),
            dest.as_mut_ptr().cast(),
            dest.len(),
            1,
        )
    };
    if written < 0 || written as usize != size {
        return Err("Blosc decode failed".into());
    }
    Ok(())
}

/// Decode exactly one full physical tile, including padding at array edges.
fn decode_blosc(src: &[u8], dest: &mut [i8]) -> Result<()> {
    let mut size = 0;
    if src.len() < 16 {
        return Err("truncated Blosc header".into());
    }
    if src[3] != 1 {
        return Err("expected Blosc typesize 1 for int8".into());
    }
    static BLOSC_INIT: std::sync::Once = std::sync::Once::new();
    // SAFETY: `Once::call_once` initializes Blosc once, thread-safely, before any decode call.
    BLOSC_INIT.call_once(|| unsafe {
        blosc_src::blosc_init();
    });
    // SAFETY: the validator receives a complete header, the slice's actual
    // length, and an exclusive output pointer. It validates the frame size
    // before Blosc's context API (which has no input length) sees the bytes.
    let valid =
        unsafe { blosc_src::blosc_cbuffer_validate(src.as_ptr().cast(), src.len(), &mut size) };
    if valid != 0 || size != dest.len() || size == 0 {
        return Err("invalid Blosc genotype frame or shape".into());
    }
    // SAFETY: src was validated above and remains immutable. The nonoverlapping
    // destination is writable for exactly dest.len() bytes. No pointers escape.
    let written = unsafe {
        blosc_src::blosc_decompress_ctx(
            src.as_ptr().cast(),
            dest.as_mut_ptr().cast(),
            dest.len(),
            1,
        )
    };
    if written < 0 || written as usize != size {
        return Err("Blosc genotype decode failed".into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use zarrs::storage::ReadableStorageTraits;

    #[test]
    fn direct_decode_matches_zarrs_and_rejects_bad_frames() -> Result<()> {
        let ds = Dataset::open("tests/tiny.vcz")?;
        assert!(ds.direct_blosc);
        for i in 0..3 {
            for j in 0..3 {
                let key = [i, j, 0];
                let encoded = ds.store.get(&ds.gt.chunk_key(&key))?.unwrap();
                let expected: Vec<i8> = chunk(&ds.gt, &key)?;
                let mut dst = vec![0; expected.len()];
                decode_blosc(&encoded, &mut dst)?;
                assert_eq!(dst, expected);
                assert!(decode_blosc(&encoded[..8], &mut dst).is_err());
                assert!(decode_blosc(&encoded[..encoded.len() - 1], &mut dst).is_err());
                assert!(decode_blosc(&encoded, &mut dst[1..]).is_err());
            }
        }
        let mut b = Block::default();
        let pos_spec = ds.pos_direct.expect("tiny pos should use direct Blosc");
        assert!(read_blosc_bytes(
            &ds.store,
            &ds.pos,
            &[0],
            pos_spec.typesize,
            Some(ds.rows * pos_spec.typesize as usize),
            ds.rows * pos_spec.typesize as usize,
            &mut b,
        )?);
        let mut direct_pos = Vec::new();
        decode_int_slice(&b.raw, pos_spec.typesize, &mut direct_pos)?;
        assert_eq!(direct_pos, integers(&ds.pos, &[0])?);
        assert!(decode_blosc_bytes(&b.src, pos_spec.typesize + 1, None, 1024, &mut b.raw).is_err());
        assert!(decode_blosc_bytes(&b.src, pos_spec.typesize, None, 1, &mut b.raw).is_err());
        Ok(())
    }
}
