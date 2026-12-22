//! Streaming SNP statistics for two disjoint populations.
pub mod admixture;
pub mod bcf;
mod bitboard;
pub mod distance;
pub mod genotype;
pub mod ibis;
pub mod io;
pub mod ld;
pub mod pc_relate;
pub mod pca;
pub mod plink;
#[cfg(feature = "python")]
mod python;
pub mod roh;
pub mod selection;
pub mod sfs;
pub mod tskit;
pub mod vcf;
#[cfg(feature = "vcz")]
pub mod vcz;

pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;

/// 8-way unrolled dot product shared by LD, PCA, and GRM kernels.
#[inline]
pub(crate) fn dot_f64(a: &[f64], b: &[f64]) -> f64 {
    let (ac, at) = a.as_chunks::<8>();
    let (bc, bt) = b.as_chunks::<8>();
    let mut s0 = 0.0f64;
    let mut s1 = 0.0f64;
    let mut s2 = 0.0f64;
    let mut s3 = 0.0f64;
    let mut s4 = 0.0f64;
    let mut s5 = 0.0f64;
    let mut s6 = 0.0f64;
    let mut s7 = 0.0f64;
    for (x, y) in ac.iter().zip(bc) {
        s0 += x[0] * y[0];
        s1 += x[1] * y[1];
        s2 += x[2] * y[2];
        s3 += x[3] * y[3];
        s4 += x[4] * y[4];
        s5 += x[5] * y[5];
        s6 += x[6] * y[6];
        s7 += x[7] * y[7];
    }
    let mut sum = ((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7));
    for (&x, &y) in at.iter().zip(bt) {
        sum += x * y;
    }
    sum
}

/// Evolved 4x4 dual-lane (`as_chunks::<2>`) register-blocked microkernel matching
/// ARM64 NEON / x86-64 SSE2 128-bit `f64x2` FMAs (16 vector accumulators, zero spills).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gram_tile_4x4(
    r0: &[f64],
    r1: &[f64],
    r2: &[f64],
    r3: &[f64],
    c0: &[f64],
    c1: &[f64],
    c2: &[f64],
    c3: &[f64],
) -> [[f64; 4]; 4] {
    let (r0c, r0t) = r0.as_chunks::<2>();
    let (r1c, r1t) = r1.as_chunks::<2>();
    let (r2c, r2t) = r2.as_chunks::<2>();
    let (r3c, r3t) = r3.as_chunks::<2>();
    let (c0c, c0t) = c0.as_chunks::<2>();
    let (c1c, c1t) = c1.as_chunks::<2>();
    let (c2c, c2t) = c2.as_chunks::<2>();
    let (c3c, c3t) = c3.as_chunks::<2>();
    let mut v = [[[0.0f64; 2]; 4]; 4];
    for k in 0..r0c.len() {
        let (x0, x1, x2, x3) = (r0c[k], r1c[k], r2c[k], r3c[k]);
        let (y0, y1, y2, y3) = (c0c[k], c1c[k], c2c[k], c3c[k]);
        for lane in 0..2 {
            v[0][0][lane] += x0[lane] * y0[lane];
            v[0][1][lane] += x0[lane] * y1[lane];
            v[0][2][lane] += x0[lane] * y2[lane];
            v[0][3][lane] += x0[lane] * y3[lane];
            v[1][0][lane] += x1[lane] * y0[lane];
            v[1][1][lane] += x1[lane] * y1[lane];
            v[1][2][lane] += x1[lane] * y2[lane];
            v[1][3][lane] += x1[lane] * y3[lane];
            v[2][0][lane] += x2[lane] * y0[lane];
            v[2][1][lane] += x2[lane] * y1[lane];
            v[2][2][lane] += x2[lane] * y2[lane];
            v[2][3][lane] += x2[lane] * y3[lane];
            v[3][0][lane] += x3[lane] * y0[lane];
            v[3][1][lane] += x3[lane] * y1[lane];
            v[3][2][lane] += x3[lane] * y2[lane];
            v[3][3][lane] += x3[lane] * y3[lane];
        }
    }
    let mut acc = [[0.0f64; 4]; 4];
    for r in 0..4 {
        for c in 0..4 {
            acc[r][c] = v[r][c][0] + v[r][c][1];
        }
    }
    if !r0t.is_empty() {
        let xs = [r0t[0], r1t[0], r2t[0], r3t[0]];
        let ys = [c0t[0], c1t[0], c2t[0], c3t[0]];
        for r in 0..4 {
            for c in 0..4 {
                acc[r][c] += xs[r] * ys[c];
            }
        }
    }
    acc
}

/// Symmetric Gram matrix `W * W^T` (`n_rows x n_rows`, scaled by `scale`) for row-major
/// `W` of shape `(n_rows, n_cols)`, using 4x4 dual-lane register blocking and optional `rayon`.
pub(crate) fn symmetric_gram(w: &[f64], n_rows: usize, n_cols: usize, scale: f64) -> Vec<f64> {
    let mut out = vec![0.0f64; n_rows * n_rows];
    let compute_block = |i0: usize, block_len: usize, out_rows: &mut [f64]| {
        if block_len == 4 {
            let r0 = &w[i0 * n_cols..(i0 + 1) * n_cols];
            let r1 = &w[(i0 + 1) * n_cols..(i0 + 2) * n_cols];
            let r2 = &w[(i0 + 2) * n_cols..(i0 + 3) * n_cols];
            let r3 = &w[(i0 + 3) * n_cols..(i0 + 4) * n_cols];
            let mut j = i0;
            while j + 3 < n_rows {
                let c0 = &w[j * n_cols..(j + 1) * n_cols];
                let c1 = &w[(j + 1) * n_cols..(j + 2) * n_cols];
                let c2 = &w[(j + 2) * n_cols..(j + 3) * n_cols];
                let c3 = &w[(j + 3) * n_cols..(j + 4) * n_cols];
                let acc = gram_tile_4x4(r0, r1, r2, r3, c0, c1, c2, c3);
                for (r, row_acc) in acc.iter().enumerate() {
                    for (c, &val) in row_acc.iter().enumerate() {
                        if j + c >= i0 + r {
                            out_rows[r * n_rows + j + c] = val * scale;
                        }
                    }
                }
                j += 4;
            }
            while j < n_rows {
                let rj = &w[j * n_cols..(j + 1) * n_cols];
                for r in 0..4 {
                    if j >= i0 + r {
                        let ri = &w[(i0 + r) * n_cols..(i0 + r + 1) * n_cols];
                        out_rows[r * n_rows + j] = dot_f64(ri, rj) * scale;
                    }
                }
                j += 1;
            }
        } else {
            for r in 0..block_len {
                let i = i0 + r;
                let ri = &w[i * n_cols..(i + 1) * n_cols];
                let dst = &mut out_rows[r * n_rows..(r + 1) * n_rows];
                for (j, slot) in dst.iter_mut().enumerate().skip(i) {
                    let rj = &w[j * n_cols..(j + 1) * n_cols];
                    *slot = dot_f64(ri, rj) * scale;
                }
            }
        }
    };

    #[cfg(feature = "parallel")]
    if n_rows >= 32 {
        use rayon::prelude::*;
        out.par_chunks_mut(4 * n_rows)
            .enumerate()
            .for_each(|(blk, slice)| {
                let i0 = blk * 4;
                let len = (n_rows - i0).min(4);
                compute_block(i0, len, slice);
            });
    } else {
        let mut i0 = 0usize;
        while i0 < n_rows {
            let len = (n_rows - i0).min(4);
            compute_block(i0, len, &mut out[i0 * n_rows..(i0 + len) * n_rows]);
            i0 += len;
        }
    }
    #[cfg(not(feature = "parallel"))]
    {
        let mut i0 = 0usize;
        while i0 < n_rows {
            let len = (n_rows - i0).min(4);
            compute_block(i0, len, &mut out[i0 * n_rows..(i0 + len) * n_rows]);
            i0 += len;
        }
    }
    for i in 0..n_rows {
        for j in (i + 1)..n_rows {
            out[j * n_rows + i] = out[i * n_rows + j];
        }
    }
    out
}

/// Counts in REF, ALT order. Unused allele slots are zero.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct Counts {
    pub alleles: [u64; 4],
    pub complete: u64,
    pub incomplete: u64,
}

impl Counts {
    /// Append one sample tile of a site. Calls are flattened in sample-major order.
    pub fn add(&mut self, calls: &[i8], ploidy: usize, n_alleles: usize) -> Result<()> {
        if !(1..=4).contains(&n_alleles) || ploidy == 0 || !calls.len().is_multiple_of(ploidy) {
            return Err("invalid SNP allele count or call shape".into());
        }
        // Dense biallelic blocks can be reduced without branching per call.
        // Negative sentinels also fail the unsigned range check.
        if n_alleles == 2 && calls.len() >= 16 {
            // Accumulate eight byte lanes per word. At most 255 binary
            // values per lane prevents carries. Invalid lanes are discarded.
            let mut check = 0u64;
            let mut alt = 0u64;
            let (words, tail) = calls.as_chunks::<8>();
            for batch in words.chunks(255) {
                let mut lanes = 0u64;
                for &word in batch {
                    let value = u64::from_ne_bytes(word.map(|x| x as u8));
                    check |= value;
                    lanes = lanes.wrapping_add(value);
                }
                alt += lanes.to_ne_bytes().into_iter().map(u64::from).sum::<u64>();
            }
            for &a in tail {
                check |= u64::from(a as u8);
                alt += u64::from(a as u8);
            }
            if check & 0xfefefefefefefefe == 0 {
                self.alleles[0] += calls.len() as u64 - alt;
                self.alleles[1] += alt;
                self.complete += (calls.len() / ploidy) as u64;
                return Ok(());
            }
        }
        self.add_scalar(calls, ploidy, n_alleles)
    }

    /// Portable reference implementation, also used for mixed and incomplete calls.
    pub fn add_scalar(&mut self, calls: &[i8], ploidy: usize, n_alleles: usize) -> Result<()> {
        if !(1..=4).contains(&n_alleles) || ploidy == 0 || !calls.len().is_multiple_of(ploidy) {
            return Err("invalid SNP allele count or call shape".into());
        }
        let mut next = *self;
        for call in calls.chunks_exact(ploidy) {
            let mut missing = false;
            let mut padded = false;
            for &a in call {
                match a {
                    -2 => padded = true,
                    _ if padded => return Err("non-trailing padding".into()),
                    -1 => missing = true,
                    _ if (a as usize) < n_alleles => next.alleles[a as usize] += 1,
                    _ => return Err("invalid allele index".into()),
                }
            }
            if missing || call[0] == -2 {
                next.incomplete += 1
            } else {
                next.complete += 1
            }
        }
        *self = next;
        Ok(())
    }

    /// Count haploid samples in a row. Each supplied index contributes once.
    pub fn add_haplotypes(&mut self, row: &[i8], indices: &[usize], n: usize) -> Result<()> {
        if !(1..=4).contains(&n) {
            return Err("invalid allele count".into());
        }
        if n == 2 {
            let mut alt0 = 0u64;
            let mut alt1 = 0u64;
            let mut alt2 = 0u64;
            let mut alt3 = 0u64;
            let mut inv0 = 0u8;
            let mut inv1 = 0u8;
            let (chunks, tail) = indices.as_chunks::<4>();
            for &[i0, i1, i2, i3] in chunks {
                let a0 = *row.get(i0).ok_or("haplotype index out of range")? as u8;
                let a1 = *row.get(i1).ok_or("haplotype index out of range")? as u8;
                let a2 = *row.get(i2).ok_or("haplotype index out of range")? as u8;
                let a3 = *row.get(i3).ok_or("haplotype index out of range")? as u8;
                inv0 |= a0 | a1;
                inv1 |= a2 | a3;
                alt0 += u64::from(a0);
                alt1 += u64::from(a1);
                alt2 += u64::from(a2);
                alt3 += u64::from(a3);
            }
            let mut alt = alt0 + alt1 + alt2 + alt3;
            let mut invalid = inv0 | inv1;
            for &i in tail {
                let a = *row.get(i).ok_or("haplotype index out of range")? as u8;
                invalid |= a;
                alt += u64::from(a);
            }
            if invalid <= 1 {
                self.alleles[0] += indices.len() as u64 - alt;
                self.alleles[1] += alt;
                self.complete += indices.len() as u64;
                return Ok(());
            }
        }
        let mut next = *self;
        for &i in indices {
            let a = *row.get(i).ok_or("haplotype index out of range")?;
            next.add_scalar(&[a], 1, n)?;
        }
        *self = next;
        Ok(())
    }

    pub fn called(&self) -> u64 {
        self.alleles.iter().sum()
    }

    pub fn frequencies(&self) -> Option<[f64; 4]> {
        let n = self.called();
        (n > 0).then(|| self.alleles.map(|x| x as f64 / n as f64))
    }

    /// Fraction of distinct pairs with different alleles.
    pub fn within(&self) -> Option<f64> {
        let n = self.called();
        if n < 2 {
            return None;
        }
        if self.alleles[2] == 0 && self.alleles[3] == 0 && n <= u32::MAX as u64 {
            let diff = 2 * self.alleles[0] * self.alleles[1];
            return Some(diff as f64 / (n * (n - 1)) as f64);
        }
        let diff: u128 = self
            .alleles
            .iter()
            .map(|&x| x as u128 * (n - x) as u128)
            .sum();
        Some(diff as f64 / (n as u128 * (n - 1) as u128) as f64)
    }

    pub fn between(&self, other: &Self) -> Option<f64> {
        let n = self.called();
        let m = other.called();
        if n == 0 || m == 0 {
            return None;
        }
        if (self.alleles[2] | self.alleles[3] | other.alleles[2] | other.alleles[3]) == 0
            && n <= u32::MAX as u64
            && m <= u32::MAX as u64
        {
            let diff = self.alleles[0] * other.alleles[1] + self.alleles[1] * other.alleles[0];
            return Some(diff as f64 / (n * m) as f64);
        }
        let pairs = n as u128 * m as u128;
        let diff: u128 = self
            .alleles
            .iter()
            .zip(other.alleles)
            .map(|(&x, y)| x as u128 * (m - y) as u128)
            .sum();
        Some(diff as f64 / pairs as f64)
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Region {
    pub start: u64,
    pub end: u64,
    pub width: u64,
}

#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Window {
    pub start: u64,
    pub end: u64,
    pub accessible: u64,
    pub sites: u64,
    /// Numbers of contributing records for pi A, pi B, Dxy, and Hudson's FST.
    pub contributing: [u64; 4],
    pub pi: [f64; 2],
    pub dxy: f64,
    pub numerator: f64,
    pub denominator: f64,
}

impl Window {
    pub fn fst(&self) -> Option<f64> {
        (self.denominator > 0.).then(|| self.numerator / self.denominator)
    }
}

/// Sorted, disjoint, one-based inclusive intervals on a single contig.
#[derive(Clone, Copy, Debug, Default)]
pub enum Callable<'a> {
    #[default]
    All,
    Intervals(&'a [(u64, u64)]),
}
impl Callable<'_> {
    pub fn validate(self) -> Result<()> {
        if let Self::Intervals(ranges) = self {
            let mut prev = 0;
            for &(a, b) in ranges {
                if a <= prev || b < a {
                    return Err("callable intervals must be positive, sorted and disjoint".into());
                }
                prev = b;
            }
        }
        Ok(())
    }

    pub(crate) fn contains(self, pos: u64) -> bool {
        match self {
            Self::All => true,
            Self::Intervals(r) => r
                .get(r.partition_point(|&(_, end)| end < pos))
                .is_some_and(|&(start, _)| start <= pos),
        }
    }
    fn bases(self, start: u64, end: u64) -> u64 {
        match self {
            Self::All => end - start + 1,
            Self::Intervals(r) => r[r.partition_point(|&(_, b)| b < start)..]
                .iter()
                .take_while(|&&(a, _)| a <= end)
                .map(|&(a, b)| b.min(end) - a.max(start) + 1)
                .sum(),
        }
    }
}

/// Precomputed membership masks for fused two-population haplotype counting.
/// Uses a single sequential pass over each row when calls are binary (0/1).
#[derive(Debug, Clone)]
pub struct HaplotypeMask {
    a: Vec<u8>,
    b: Vec<u8>,
    indices: [Vec<usize>; 2],
}

impl HaplotypeMask {
    pub fn new(len: usize, groups: [&[usize]; 2]) -> Result<Self> {
        let mut a = vec![0u8; len];
        let mut b = vec![0u8; len];
        for (mask, indices) in [(&mut a, groups[0]), (&mut b, groups[1])] {
            for &i in indices {
                let slot = mask.get_mut(i).ok_or("haplotype index out of range")?;
                if *slot != 0 {
                    return Err("duplicate haplotype index".into());
                }
                *slot = 1;
            }
        }
        if a.iter().zip(&b).any(|(&x, &y)| x & y != 0) {
            return Err("overlapping haplotype populations".into());
        }
        Ok(Self {
            a,
            b,
            indices: [groups[0].to_vec(), groups[1].to_vec()],
        })
    }

    pub fn add(&self, row: &[i8], n_alleles: usize, out: &mut [Counts; 2]) -> Result<()> {
        if !(1..=4).contains(&n_alleles) || row.len() != self.a.len() {
            return Err("invalid allele count or haplotype row length".into());
        }
        if n_alleles == 2 {
            let (rb, rt) = row.as_chunks::<16>();
            let (ab, at) = self.a.as_chunks::<16>();
            let (bb, bt) = self.b.as_chunks::<16>();
            let mut inv = [0u8; 16];
            let mut aa = 0u64;
            let mut ab_sum = 0u64;
            if rb.len() <= 255 {
                let mut la = [0u8; 16];
                let mut lb = [0u8; 16];
                for ((r, a), b) in rb.iter().zip(ab).zip(bb) {
                    for k in 0..16 {
                        let v = r[k] as u8;
                        inv[k] |= v;
                        la[k] = la[k].wrapping_add(v & a[k]);
                        lb[k] = lb[k].wrapping_add(v & b[k]);
                    }
                }
                let mut sa = 0u64;
                let mut sb = 0u64;
                for k in 0..16 {
                    sa += u64::from(la[k]);
                    sb += u64::from(lb[k]);
                }
                aa = sa;
                ab_sum = sb;
            } else {
                for ((rc, ac), bc) in rb.chunks(255).zip(ab.chunks(255)).zip(bb.chunks(255)) {
                    let mut la = [0u8; 16];
                    let mut lb = [0u8; 16];
                    for ((r, a), b) in rc.iter().zip(ac).zip(bc) {
                        for k in 0..16 {
                            let v = r[k] as u8;
                            inv[k] |= v;
                            la[k] = la[k].wrapping_add(v & a[k]);
                            lb[k] = lb[k].wrapping_add(v & b[k]);
                        }
                    }
                    let mut sa = 0u64;
                    let mut sb = 0u64;
                    for k in 0..16 {
                        sa += u64::from(la[k]);
                        sb += u64::from(lb[k]);
                    }
                    aa += sa;
                    ab_sum += sb;
                }
            }
            let mut check = 0u8;
            for x in inv {
                check |= x;
            }
            for ((&r, &a), &b) in rt.iter().zip(at).zip(bt) {
                let v = r as u8;
                check |= v;
                aa += u64::from(v & a);
                ab_sum += u64::from(v & b);
            }
            if check <= 1 {
                let na = self.indices[0].len() as u64;
                let nb = self.indices[1].len() as u64;
                out[0].alleles[0] += na - aa;
                out[0].alleles[1] += aa;
                out[0].complete += na;
                out[1].alleles[0] += nb - ab_sum;
                out[1].alleles[1] += ab_sum;
                out[1].complete += nb;
                return Ok(());
            }
        }
        let mut next = *out;
        next[0].add_haplotypes(row, &self.indices[0], n_alleles)?;
        next[1].add_haplotypes(row, &self.indices[1], n_alleles)?;
        *out = next;
        Ok(())
    }
}

/// A borrowed row-major block with axes (variants, samples, ploidy).
pub struct Genotypes<'a> {
    calls: &'a [i8],
    stride: usize,
    ploidy: usize,
}
impl<'a> Genotypes<'a> {
    pub fn new(calls: &'a [i8], samples: usize, ploidy: usize) -> Result<Self> {
        let stride = samples
            .checked_mul(ploidy)
            .ok_or("genotype shape overflow")?;
        if stride == 0 || !calls.len().is_multiple_of(stride) {
            return Err("invalid genotype block shape".into());
        }
        Ok(Self {
            calls,
            stride,
            ploidy,
        })
    }
    pub fn rows(&self) -> impl ExactSizeIterator<Item = &'a [i8]> {
        self.calls.chunks_exact(self.stride)
    }
    /// Count a contiguous range of samples for a single variant.
    pub fn count(
        &self,
        row: usize,
        samples: std::ops::Range<usize>,
        n_alleles: usize,
    ) -> Result<Counts> {
        if samples.start >= samples.end || samples.end > self.stride / self.ploidy {
            return Err("invalid sample range".into());
        }
        let values = self.rows().nth(row).ok_or("variant out of bounds")?;
        let mut c = Counts::default();
        c.add(
            &values[samples.start * self.ploidy..samples.end * self.ploidy],
            self.ploidy,
            n_alleles,
        )?;
        Ok(c)
    }
}

pub type AllCallable<F> = Windows<'static, F>;

/// Streaming windows. A window without accessible bases has NaN pi and Dxy.
pub struct Windows<'a, F> {
    callable: Callable<'a>,
    region: Region,
    current: Window,
    last: u64,
    last_seen: u64,
    emit: F,
}

impl<'a, F: FnMut(Window)> Windows<'a, F> {
    pub fn new(region: Region, emit: F) -> Result<Self> {
        Self::with_mask(region, Callable::All, emit)
    }

    pub fn with_mask(region: Region, callable: Callable<'a>, emit: F) -> Result<Self> {
        callable.validate()?;
        if region.start == 0 || region.end < region.start || region.width == 0 {
            return Err("invalid interval or window width".into());
        }
        Ok(Self {
            region,
            callable,
            current: Self::empty(region, region.start, callable),
            last: 0,
            last_seen: 0,
            emit,
        })
    }

    fn empty(region: Region, start: u64, callable: Callable) -> Window {
        let end = start.saturating_add(region.width - 1).min(region.end);
        Window {
            start,
            end,
            accessible: callable.bases(start, end),
            ..Window::default()
        }
    }

    fn flush(&mut self) {
        let mut w = self.current;
        w.pi = w.pi.map(|p| p / w.accessible as f64);
        w.dxy /= w.accessible as f64;
        (self.emit)(w);
    }

    pub fn push(&mut self, pos: u64, groups: [Counts; 2]) -> Result<()> {
        if pos < self.last_seen
            || pos == self.last
            || pos < self.region.start
            || pos > self.region.end
        {
            return Err("positions must be unique, increasing and in range".into());
        }
        self.last_seen = pos;
        if !self.callable.contains(pos) {
            return Ok(());
        }
        self.last = pos;
        while pos > self.current.end {
            self.flush();
            self.current = Self::empty(self.region, self.current.end + 1, self.callable);
        }
        let w = &mut self.current;
        w.sites += 1;
        let pi = groups.map(|g| g.within());
        for (i, p) in pi.iter().enumerate() {
            if let Some(value) = p {
                w.pi[i] += value;
                w.contributing[i] += 1;
            }
        }
        if let Some(d) = groups[0].between(&groups[1]) {
            w.dxy += d;
            w.contributing[2] += 1;
            if let [Some(a), Some(b)] = pi {
                w.numerator += d - (a + b) * 0.5;
                w.denominator += d;
                w.contributing[3] += 1;
            }
        }
        Ok(())
    }

    pub fn finish(mut self) {
        loop {
            self.flush();
            if self.current.end == self.region.end {
                break;
            }
            self.current = Self::empty(self.region, self.current.end + 1, self.callable);
        }
    }
}
