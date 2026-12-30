//! Streaming SNP statistics for two disjoint populations.
pub mod admixture;
pub mod adna;
pub mod ancibd;
pub mod ancibd_diploid;
pub mod bcf;
mod bitboard;
pub mod distance;
pub mod genotype;
pub mod gwas;
pub mod ibis;
pub mod intervals;
pub mod io;
pub mod ld;
pub mod pc_relate;
pub mod pca;
pub mod pgen;
pub mod plink;
pub mod progress;
pub mod prs;
#[cfg(feature = "python")]
mod python;
pub mod rare;
pub mod roh;
pub mod selection;
pub mod sfs;
pub mod statgen;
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

/// Runtime-dispatched x86-64 AVX2+FMA `4x2` microkernel (8 `ymm` accumulators + 6 loads = 14/16
/// registers, zero spills).
///
/// # Safety
/// Caller must verify `avx2` and `fma` support; all eight slices must have equal length.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
#[inline]
unsafe fn gram_tile_4x4_avx2(
    r0: &[f64],
    r1: &[f64],
    r2: &[f64],
    r3: &[f64],
    c0: &[f64],
    c1: &[f64],
    c2: &[f64],
    c3: &[f64],
) -> [[f64; 4]; 4] {
    use std::arch::x86_64::*;
    let len = r0.len();
    let chunks = len / 4;
    let mut a00 = _mm256_setzero_pd();
    let mut a01 = _mm256_setzero_pd();
    let mut a10 = _mm256_setzero_pd();
    let mut a11 = _mm256_setzero_pd();
    let mut a20 = _mm256_setzero_pd();
    let mut a21 = _mm256_setzero_pd();
    let mut a30 = _mm256_setzero_pd();
    let mut a31 = _mm256_setzero_pd();
    let mut b00 = _mm256_setzero_pd();
    let mut b01 = _mm256_setzero_pd();
    let mut b10 = _mm256_setzero_pd();
    let mut b11 = _mm256_setzero_pd();
    let mut b20 = _mm256_setzero_pd();
    let mut b21 = _mm256_setzero_pd();
    let mut b30 = _mm256_setzero_pd();
    let mut b31 = _mm256_setzero_pd();
    let pr0 = r0.as_ptr();
    let pr1 = r1.as_ptr();
    let pr2 = r2.as_ptr();
    let pr3 = r3.as_ptr();
    let pc0 = c0.as_ptr();
    let pc1 = c1.as_ptr();
    let pc2 = c2.as_ptr();
    let pc3 = c3.as_ptr();
    // Pass 1: columns (c0, c1) with 4 rows -> 8 accumulators (zero spills on 16 ymm regs).
    // SAFETY: `r0..r3` and `c0..c3` have equal length `len`, `chunks * 4 <= len`, and unaligned
    // loads accept any alignment. `avx2,fma` are guaranteed by the caller.
    unsafe {
        for i in 0..chunks {
            let off = i * 4;
            let x0 = _mm256_loadu_pd(pr0.add(off));
            let x1 = _mm256_loadu_pd(pr1.add(off));
            let x2 = _mm256_loadu_pd(pr2.add(off));
            let x3 = _mm256_loadu_pd(pr3.add(off));
            let y0 = _mm256_loadu_pd(pc0.add(off));
            let y1 = _mm256_loadu_pd(pc1.add(off));
            a00 = _mm256_fmadd_pd(x0, y0, a00);
            a01 = _mm256_fmadd_pd(x0, y1, a01);
            a10 = _mm256_fmadd_pd(x1, y0, a10);
            a11 = _mm256_fmadd_pd(x1, y1, a11);
            a20 = _mm256_fmadd_pd(x2, y0, a20);
            a21 = _mm256_fmadd_pd(x2, y1, a21);
            a30 = _mm256_fmadd_pd(x3, y0, a30);
            a31 = _mm256_fmadd_pd(x3, y1, a31);
        }
        // Pass 2: columns (c2, c3) with 4 rows -> rows still hot in L1!
        for i in 0..chunks {
            let off = i * 4;
            let x0 = _mm256_loadu_pd(pr0.add(off));
            let x1 = _mm256_loadu_pd(pr1.add(off));
            let x2 = _mm256_loadu_pd(pr2.add(off));
            let x3 = _mm256_loadu_pd(pr3.add(off));
            let y2 = _mm256_loadu_pd(pc2.add(off));
            let y3 = _mm256_loadu_pd(pc3.add(off));
            b00 = _mm256_fmadd_pd(x0, y2, b00);
            b01 = _mm256_fmadd_pd(x0, y3, b01);
            b10 = _mm256_fmadd_pd(x1, y2, b10);
            b11 = _mm256_fmadd_pd(x1, y3, b11);
            b20 = _mm256_fmadd_pd(x2, y2, b20);
            b21 = _mm256_fmadd_pd(x2, y3, b21);
            b30 = _mm256_fmadd_pd(x3, y2, b30);
            b31 = _mm256_fmadd_pd(x3, y3, b31);
        }
        let hsum = |v: __m256d| -> f64 {
            let hi = _mm256_extractf128_pd(v, 1);
            let lo = _mm256_castpd256_pd128(v);
            let s = _mm_add_pd(lo, hi);
            let s2 = _mm_unpackhi_pd(s, s);
            _mm_cvtsd_f64(_mm_add_sd(s, s2))
        };
        let mut acc = [
            [hsum(a00), hsum(a01), hsum(b00), hsum(b01)],
            [hsum(a10), hsum(a11), hsum(b10), hsum(b11)],
            [hsum(a20), hsum(a21), hsum(b20), hsum(b21)],
            [hsum(a30), hsum(a31), hsum(b30), hsum(b31)],
        ];
        let tail = chunks * 4;
        if tail < len {
            let xs = [r0, r1, r2, r3];
            let ys = [c0, c1, c2, c3];
            for k in tail..len {
                for r in 0..4 {
                    let xv = xs[r][k];
                    for c in 0..4 {
                        acc[r][c] += xv * ys[c][k];
                    }
                }
            }
        }
        acc
    }
}

/// Runtime-dispatched x86-64 AVX2+FMA `4x4` block loop (two `4x2` passes: 8 `ymm` accumulators
/// + 6 loads = 14/16 registers, zero spills, zero per-tile target-feature call overhead).
///
/// # Safety
/// Caller must verify `avx2` and `fma` support; `pw` and `out_rows` must cover rows
/// `i0..i0 + 4` and columns `k_off..k_off + bk` / `i0..n_rows`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn gram_block_4_avx2(
    pw: &[f64],
    stride: usize,
    k_off: usize,
    bk: usize,
    n_rows: usize,
    i0: usize,
    out_rows: &mut [f64],
) {
    let r0 = &pw[i0 * stride + k_off..i0 * stride + k_off + bk];
    let r1 = &pw[(i0 + 1) * stride + k_off..(i0 + 1) * stride + k_off + bk];
    let r2 = &pw[(i0 + 2) * stride + k_off..(i0 + 2) * stride + k_off + bk];
    let r3 = &pw[(i0 + 3) * stride + k_off..(i0 + 3) * stride + k_off + bk];
    let mut j = i0;
    while j + 3 < n_rows {
        let c0 = &pw[j * stride + k_off..j * stride + k_off + bk];
        let c1 = &pw[(j + 1) * stride + k_off..(j + 1) * stride + k_off + bk];
        let c2 = &pw[(j + 2) * stride + k_off..(j + 2) * stride + k_off + bk];
        let c3 = &pw[(j + 3) * stride + k_off..(j + 3) * stride + k_off + bk];
        // SAFETY: same target feature (`avx2,fma`) and matching slice lengths `bk`.
        let acc = unsafe { gram_tile_4x4_avx2(r0, r1, r2, r3, c0, c1, c2, c3) };
        for (r, row_acc) in acc.iter().enumerate() {
            for (c, &val) in row_acc.iter().enumerate() {
                if j + c >= i0 + r {
                    out_rows[r * n_rows + j + c] += val;
                }
            }
        }
        j += 4;
    }
    while j < n_rows {
        let rj = &pw[j * stride + k_off..j * stride + k_off + bk];
        for r in 0..4 {
            if j >= i0 + r {
                let ri = &pw[(i0 + r) * stride + k_off..(i0 + r) * stride + k_off + bk];
                out_rows[r * n_rows + j] += dot_f64(ri, rj);
            }
        }
        j += 1;
    }
}

/// Runtime-dispatched x86-64 AVX-512F single-pass `4x4` block loop (16 `zmm` accumulators +
/// 8 loads = 24/32 registers, zero spills, 2.0 FMAs/load, zero per-tile call overhead).
///
/// # Safety
/// Caller must verify `avx512f` support; `pw` and `out_rows` must cover rows
/// `i0..i0 + 4` and columns `k_off..k_off + bk` / `i0..n_rows`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn gram_block_4_avx512(
    pw: &[f64],
    stride: usize,
    k_off: usize,
    bk: usize,
    n_rows: usize,
    i0: usize,
    out_rows: &mut [f64],
) {
    use std::arch::x86_64::*;
    let r0 = &pw[i0 * stride + k_off..i0 * stride + k_off + bk];
    let r1 = &pw[(i0 + 1) * stride + k_off..(i0 + 1) * stride + k_off + bk];
    let r2 = &pw[(i0 + 2) * stride + k_off..(i0 + 2) * stride + k_off + bk];
    let r3 = &pw[(i0 + 3) * stride + k_off..(i0 + 3) * stride + k_off + bk];
    let pr0 = r0.as_ptr();
    let pr1 = r1.as_ptr();
    let pr2 = r2.as_ptr();
    let pr3 = r3.as_ptr();
    let chunks = bk / 8;
    let tail = chunks * 8;
    let mut j = i0;
    while j + 3 < n_rows {
        let c0 = &pw[j * stride + k_off..j * stride + k_off + bk];
        let c1 = &pw[(j + 1) * stride + k_off..(j + 1) * stride + k_off + bk];
        let c2 = &pw[(j + 2) * stride + k_off..(j + 2) * stride + k_off + bk];
        let c3 = &pw[(j + 3) * stride + k_off..(j + 3) * stride + k_off + bk];
        let pc0 = c0.as_ptr();
        let pc1 = c1.as_ptr();
        let pc2 = c2.as_ptr();
        let pc3 = c3.as_ptr();
        let mut a00 = _mm512_setzero_pd();
        let mut a01 = _mm512_setzero_pd();
        let mut a02 = _mm512_setzero_pd();
        let mut a03 = _mm512_setzero_pd();
        let mut a10 = _mm512_setzero_pd();
        let mut a11 = _mm512_setzero_pd();
        let mut a12 = _mm512_setzero_pd();
        let mut a13 = _mm512_setzero_pd();
        let mut a20 = _mm512_setzero_pd();
        let mut a21 = _mm512_setzero_pd();
        let mut a22 = _mm512_setzero_pd();
        let mut a23 = _mm512_setzero_pd();
        let mut a30 = _mm512_setzero_pd();
        let mut a31 = _mm512_setzero_pd();
        let mut a32 = _mm512_setzero_pd();
        let mut a33 = _mm512_setzero_pd();
        // SAFETY: `r0..r3` and `c0..c3` are sliced to length `bk`, and `chunks * 8 <= bk`.
        unsafe {
            for k in 0..chunks {
                let off = k * 8;
                let x0 = _mm512_loadu_pd(pr0.add(off));
                let x1 = _mm512_loadu_pd(pr1.add(off));
                let x2 = _mm512_loadu_pd(pr2.add(off));
                let x3 = _mm512_loadu_pd(pr3.add(off));
                let y0 = _mm512_loadu_pd(pc0.add(off));
                let y1 = _mm512_loadu_pd(pc1.add(off));
                let y2 = _mm512_loadu_pd(pc2.add(off));
                let y3 = _mm512_loadu_pd(pc3.add(off));
                a00 = _mm512_fmadd_pd(x0, y0, a00);
                a01 = _mm512_fmadd_pd(x0, y1, a01);
                a02 = _mm512_fmadd_pd(x0, y2, a02);
                a03 = _mm512_fmadd_pd(x0, y3, a03);
                a10 = _mm512_fmadd_pd(x1, y0, a10);
                a11 = _mm512_fmadd_pd(x1, y1, a11);
                a12 = _mm512_fmadd_pd(x1, y2, a12);
                a13 = _mm512_fmadd_pd(x1, y3, a13);
                a20 = _mm512_fmadd_pd(x2, y0, a20);
                a21 = _mm512_fmadd_pd(x2, y1, a21);
                a22 = _mm512_fmadd_pd(x2, y2, a22);
                a23 = _mm512_fmadd_pd(x2, y3, a23);
                a30 = _mm512_fmadd_pd(x3, y0, a30);
                a31 = _mm512_fmadd_pd(x3, y1, a31);
                a32 = _mm512_fmadd_pd(x3, y2, a32);
                a33 = _mm512_fmadd_pd(x3, y3, a33);
            }
        }
        let mut acc = [
            [
                _mm512_reduce_add_pd(a00),
                _mm512_reduce_add_pd(a01),
                _mm512_reduce_add_pd(a02),
                _mm512_reduce_add_pd(a03),
            ],
            [
                _mm512_reduce_add_pd(a10),
                _mm512_reduce_add_pd(a11),
                _mm512_reduce_add_pd(a12),
                _mm512_reduce_add_pd(a13),
            ],
            [
                _mm512_reduce_add_pd(a20),
                _mm512_reduce_add_pd(a21),
                _mm512_reduce_add_pd(a22),
                _mm512_reduce_add_pd(a23),
            ],
            [
                _mm512_reduce_add_pd(a30),
                _mm512_reduce_add_pd(a31),
                _mm512_reduce_add_pd(a32),
                _mm512_reduce_add_pd(a33),
            ],
        ];
        if tail < bk {
            let xs = [r0, r1, r2, r3];
            let ys = [c0, c1, c2, c3];
            for k in tail..bk {
                for r in 0..4 {
                    let xv = xs[r][k];
                    for c in 0..4 {
                        acc[r][c] += xv * ys[c][k];
                    }
                }
            }
        }
        for (r, row_acc) in acc.iter().enumerate() {
            for (c, &val) in row_acc.iter().enumerate() {
                if j + c >= i0 + r {
                    out_rows[r * n_rows + j + c] += val;
                }
            }
        }
        j += 4;
    }
    while j < n_rows {
        let rj = &pw[j * stride + k_off..j * stride + k_off + bk];
        for r in 0..4 {
            if j >= i0 + r {
                let ri = &pw[(i0 + r) * stride + k_off..(i0 + r) * stride + k_off + bk];
                out_rows[r * n_rows + j] += dot_f64(ri, rj);
            }
        }
        j += 1;
    }
}

/// Dispatch `4x4` microkernel to AVX2+FMA on x86-64 when available, else portable dual-lane `f64x2`.
///
/// # Safety
/// If `use_avx2` is `true` on `x86_64`, the caller must have verified
/// `is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn gram_tile_4x4_dispatch(
    r0: &[f64],
    r1: &[f64],
    r2: &[f64],
    r3: &[f64],
    c0: &[f64],
    c1: &[f64],
    c2: &[f64],
    c3: &[f64],
    use_avx2: bool,
) -> [[f64; 4]; 4] {
    let len = r0.len();
    assert!(
        r1.len() == len
            && r2.len() == len
            && r3.len() == len
            && c0.len() == len
            && c1.len() == len
            && c2.len() == len
            && c3.len() == len,
        "gram_tile_4x4_dispatch requires equal-length slices"
    );
    #[cfg(target_arch = "x86_64")]
    if use_avx2 {
        // SAFETY: caller guarantees `avx2` + `fma`, and lengths are asserted equal above.
        return unsafe { gram_tile_4x4_avx2(r0, r1, r2, r3, c0, c1, c2, c3) };
    }
    let _ = use_avx2;
    gram_tile_4x4(r0, r1, r2, r3, c0, c1, c2, c3)
}

/// ARM64 NEON 2×2-transposed panel packer: packs `w[i0..i0+6, k0..k0+bk]` into
/// a contiguous 6-wide K-major micro-panel `[bk][6]` with zero-padded tail rows.
///
/// # Safety
/// Caller must ensure `w.len() >= n_rows * n_cols`, `i0 < n_rows`, `k0 + bk <= n_cols`,
/// and `dst.len() >= bk * 6`.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn pack_panel_6_neon(
    w: &[f64],
    n_rows: usize,
    n_cols: usize,
    i0: usize,
    k0: usize,
    bk: usize,
    dst: &mut [f64],
) {
    use std::arch::aarch64::*;
    let wp = w.as_ptr();
    let dp = dst.as_mut_ptr();
    // SAFETY: callers guarantee `w.len() >= n_rows * n_cols`, `k0 + bk <= n_cols`,
    // and `dst.len() >= bk * 6`.
    unsafe {
        if i0 + 6 <= n_rows {
            let mut k = 0usize;
            while k + 3 < bk {
                let pd0 = dp.add(k * 6);
                let pd1 = dp.add((k + 1) * 6);
                let pd2 = dp.add((k + 2) * 6);
                let pd3 = dp.add((k + 3) * 6);
                for pr in 0..3 {
                    let r = i0 + pr * 2;
                    let r0p = wp.add(r * n_cols + k0 + k);
                    let r1p = wp.add((r + 1) * n_cols + k0 + k);
                    let a0 = vld1q_f64(r0p);
                    let a1 = vld1q_f64(r0p.add(2));
                    let b0 = vld1q_f64(r1p);
                    let b1 = vld1q_f64(r1p.add(2));
                    vst1q_f64(pd0.add(pr * 2), vtrn1q_f64(a0, b0));
                    vst1q_f64(pd1.add(pr * 2), vtrn2q_f64(a0, b0));
                    vst1q_f64(pd2.add(pr * 2), vtrn1q_f64(a1, b1));
                    vst1q_f64(pd3.add(pr * 2), vtrn2q_f64(a1, b1));
                }
                k += 4;
            }
            while k + 1 < bk {
                let pd0 = dp.add(k * 6);
                let pd1 = dp.add((k + 1) * 6);
                for pr in 0..3 {
                    let r = i0 + pr * 2;
                    let v0 = vld1q_f64(wp.add(r * n_cols + k0 + k));
                    let v1 = vld1q_f64(wp.add((r + 1) * n_cols + k0 + k));
                    vst1q_f64(pd0.add(pr * 2), vtrn1q_f64(v0, v1));
                    vst1q_f64(pd1.add(pr * 2), vtrn2q_f64(v0, v1));
                }
                k += 2;
            }
            if k < bk {
                let pd = dp.add(k * 6);
                for r in 0..6 {
                    *pd.add(r) = *wp.add((i0 + r) * n_cols + k0 + k);
                }
            }
        } else {
            let valid = n_rows - i0;
            for k in 0..bk {
                let pd = dp.add(k * 6);
                for r in 0..valid {
                    *pd.add(r) = *wp.add((i0 + r) * n_cols + k0 + k);
                }
                for r in valid..6 {
                    *pd.add(r) = 0.0;
                }
            }
        }
    }
}

/// Evolved ARM64 NEON BLIS `6x6` outer-product microkernel (`vfmaq_laneq_f64`, 18 vector
/// accumulators + 6 loads = 24/32 NEON registers, 3.0 FMAs/load, 4× K-unrolled).
///
/// # Safety
/// Caller must ensure `pa` and `pb` point to `bk * 6` readable contiguous `f64` values,
/// and `dst` points to `(i0, j0)` within an `n_rows x ldc` upper-triangle buffer.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn blis_6x6_neon(
    mut pa: *const f64,
    mut pb: *const f64,
    bk: usize,
    dst: *mut f64,
    ldc: usize,
    i0: usize,
    j0: usize,
    n_rows: usize,
    first: bool,
) {
    use std::arch::aarch64::*;
    // SAFETY: caller guarantees `pa` and `pb` point to `bk * 6` contiguous `f64`s,
    // and `dst` points to `(i0, j0)` within an `n_rows x ldc` upper-triangle buffer.
    unsafe {
        let z = vdupq_n_f64(0.0);
        let (mut c00, mut c01, mut c02) = (z, z, z);
        let (mut c10, mut c11, mut c12) = (z, z, z);
        let (mut c20, mut c21, mut c22) = (z, z, z);
        let (mut c30, mut c31, mut c32) = (z, z, z);
        let (mut c40, mut c41, mut c42) = (z, z, z);
        let (mut c50, mut c51, mut c52) = (z, z, z);

        macro_rules! step {
            () => {{
                let b0 = vld1q_f64(pb);
                let b1 = vld1q_f64(pb.add(2));
                let b2 = vld1q_f64(pb.add(4));
                let a01 = vld1q_f64(pa);
                let a23 = vld1q_f64(pa.add(2));
                let a45 = vld1q_f64(pa.add(4));
                c00 = vfmaq_laneq_f64(c00, b0, a01, 0);
                c01 = vfmaq_laneq_f64(c01, b1, a01, 0);
                c02 = vfmaq_laneq_f64(c02, b2, a01, 0);
                c10 = vfmaq_laneq_f64(c10, b0, a01, 1);
                c11 = vfmaq_laneq_f64(c11, b1, a01, 1);
                c12 = vfmaq_laneq_f64(c12, b2, a01, 1);
                c20 = vfmaq_laneq_f64(c20, b0, a23, 0);
                c21 = vfmaq_laneq_f64(c21, b1, a23, 0);
                c22 = vfmaq_laneq_f64(c22, b2, a23, 0);
                c30 = vfmaq_laneq_f64(c30, b0, a23, 1);
                c31 = vfmaq_laneq_f64(c31, b1, a23, 1);
                c32 = vfmaq_laneq_f64(c32, b2, a23, 1);
                c40 = vfmaq_laneq_f64(c40, b0, a45, 0);
                c41 = vfmaq_laneq_f64(c41, b1, a45, 0);
                c42 = vfmaq_laneq_f64(c42, b2, a45, 0);
                c50 = vfmaq_laneq_f64(c50, b0, a45, 1);
                c51 = vfmaq_laneq_f64(c51, b1, a45, 1);
                c52 = vfmaq_laneq_f64(c52, b2, a45, 1);
                pa = pa.add(6);
                pb = pb.add(6);
            }};
        }

        let mut k = bk;
        while k >= 4 {
            step!();
            step!();
            step!();
            step!();
            k -= 4;
        }
        while k > 0 {
            step!();
            k -= 1;
        }

        let acc = [
            [c00, c01, c02],
            [c10, c11, c12],
            [c20, c21, c22],
            [c30, c31, c32],
            [c40, c41, c42],
            [c50, c51, c52],
        ];
        if i0 + 6 <= j0 && j0 + 6 <= n_rows && i0 + 6 <= n_rows {
            for (r, row_v) in acc.iter().enumerate() {
                let p = dst.add(r * ldc);
                if first {
                    vst1q_f64(p, row_v[0]);
                    vst1q_f64(p.add(2), row_v[1]);
                    vst1q_f64(p.add(4), row_v[2]);
                } else {
                    vst1q_f64(p, vaddq_f64(vld1q_f64(p), row_v[0]));
                    vst1q_f64(p.add(2), vaddq_f64(vld1q_f64(p.add(2)), row_v[1]));
                    vst1q_f64(p.add(4), vaddq_f64(vld1q_f64(p.add(4)), row_v[2]));
                }
            }
        } else {
            let mut tmp = [0.0f64; 6];
            let r_max = (n_rows - i0).min(6);
            for (r, row_v) in acc.iter().take(r_max).enumerate() {
                vst1q_f64(tmp.as_mut_ptr(), row_v[0]);
                vst1q_f64(tmp.as_mut_ptr().add(2), row_v[1]);
                vst1q_f64(tmp.as_mut_ptr().add(4), row_v[2]);
                let c_start = (i0 + r).saturating_sub(j0);
                let c_end = (n_rows - j0).min(6);
                if c_start < c_end {
                    let p = dst.add(r * ldc);
                    if first {
                        for (c, &v) in tmp.iter().enumerate().take(c_end).skip(c_start) {
                            *p.add(c) = v;
                        }
                    } else {
                        for (c, &v) in tmp.iter().enumerate().take(c_end).skip(c_start) {
                            *p.add(c) += v;
                        }
                    }
                }
            }
        }
    }
}

/// Accumulate `panel * panel^T` (upper triangle) from a 6-wide K-major packed panel
/// `[n_p][bk][6]` into row-major `out` (`n_rows x n_rows`) on `aarch64`.
#[cfg(target_arch = "aarch64")]
pub(crate) fn sym_gram_6x6_panel_accum_serial(
    panel: &[f64],
    n_rows: usize,
    bk: usize,
    out: &mut [f64],
    first: bool,
) {
    let n_p = n_rows.div_ceil(6);
    let stride = 6 * bk;
    for ib in 0..n_p {
        let i0 = ib * 6;
        let pa = &panel[ib * stride..(ib + 1) * stride];
        let out_rows = &mut out[i0 * n_rows..];
        for jb in ib..n_p {
            let j0 = jb * 6;
            let pb = &panel[jb * stride..(jb + 1) * stride];
            // SAFETY: `pa` and `pb` each have length `bk * 6`, and `out_rows[j0..]`
            // covers rows `i0..min(i0+6, n_rows)` and columns `j0..min(j0+6, n_rows)`.
            unsafe {
                blis_6x6_neon(
                    pa.as_ptr(),
                    pb.as_ptr(),
                    bk,
                    out_rows.as_mut_ptr().add(j0),
                    n_rows,
                    i0,
                    j0,
                    n_rows,
                    first,
                );
            }
        }
    }
}

/// Accumulate `pw * pw^T` (upper triangle) from a row-major `(n_rows, bk)` panel into
/// row-major `out` (`n_rows x n_rows`) on non-`aarch64` targets (runtime-dispatched
/// AVX-512F / AVX2+FMA on `x86_64`, portable dual-lane `4x4` elsewhere).
#[cfg(not(target_arch = "aarch64"))]
pub(crate) fn sym_gram_row_panel_accum(
    pw: &[f64],
    stride: usize,
    k_off: usize,
    bk: usize,
    n_rows: usize,
    out: &mut [f64],
    parallel: bool,
) {
    #[cfg(target_arch = "x86_64")]
    let (use_avx512, use_avx2) = (
        is_x86_feature_detected!("avx512f"),
        is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma"),
    );
    #[cfg(not(target_arch = "x86_64"))]
    let (use_avx512, use_avx2) = (false, false);

    let compute_block = |i0: usize, block_len: usize, out_rows: &mut [f64]| {
        if block_len == 4 {
            #[cfg(target_arch = "x86_64")]
            if use_avx512 {
                // SAFETY: runtime-checked `avx512f` above.
                unsafe {
                    gram_block_4_avx512(pw, stride, k_off, bk, n_rows, i0, out_rows);
                }
                return;
            } else if use_avx2 {
                // SAFETY: runtime-checked `avx2` + `fma` above.
                unsafe {
                    gram_block_4_avx2(pw, stride, k_off, bk, n_rows, i0, out_rows);
                }
                return;
            }
            let _ = (use_avx512, use_avx2);
            let r0 = &pw[i0 * stride + k_off..i0 * stride + k_off + bk];
            let r1 = &pw[(i0 + 1) * stride + k_off..(i0 + 1) * stride + k_off + bk];
            let r2 = &pw[(i0 + 2) * stride + k_off..(i0 + 2) * stride + k_off + bk];
            let r3 = &pw[(i0 + 3) * stride + k_off..(i0 + 3) * stride + k_off + bk];
            let mut j = i0;
            while j + 3 < n_rows {
                let c0 = &pw[j * stride + k_off..j * stride + k_off + bk];
                let c1 = &pw[(j + 1) * stride + k_off..(j + 1) * stride + k_off + bk];
                let c2 = &pw[(j + 2) * stride + k_off..(j + 2) * stride + k_off + bk];
                let c3 = &pw[(j + 3) * stride + k_off..(j + 3) * stride + k_off + bk];
                let acc = gram_tile_4x4(r0, r1, r2, r3, c0, c1, c2, c3);
                for (r, row_acc) in acc.iter().enumerate() {
                    for (c, &val) in row_acc.iter().enumerate() {
                        if j + c >= i0 + r {
                            out_rows[r * n_rows + j + c] += val;
                        }
                    }
                }
                j += 4;
            }
            while j < n_rows {
                let rj = &pw[j * stride + k_off..j * stride + k_off + bk];
                for r in 0..4 {
                    if j >= i0 + r {
                        let ri = &pw[(i0 + r) * stride + k_off..(i0 + r) * stride + k_off + bk];
                        out_rows[r * n_rows + j] += dot_f64(ri, rj);
                    }
                }
                j += 1;
            }
        } else {
            for r in 0..block_len {
                let i = i0 + r;
                let ri = &pw[i * stride + k_off..i * stride + k_off + bk];
                let dst = &mut out_rows[r * n_rows..(r + 1) * n_rows];
                for (j, slot) in dst.iter_mut().enumerate().skip(i) {
                    let rj = &pw[j * stride + k_off..j * stride + k_off + bk];
                    *slot += dot_f64(ri, rj);
                }
            }
        }
    };

    #[cfg(feature = "parallel")]
    if parallel && n_rows >= 32 {
        use rayon::prelude::*;
        out.par_chunks_mut(4 * n_rows)
            .enumerate()
            .for_each(|(blk, slice)| {
                let i0 = blk * 4;
                let len = (n_rows - i0).min(4);
                compute_block(i0, len, slice);
            });
        return;
    }
    let _ = parallel;
    let mut i0 = 0usize;
    while i0 < n_rows {
        let len = (n_rows - i0).min(4);
        compute_block(i0, len, &mut out[i0 * n_rows..(i0 + len) * n_rows]);
        i0 += len;
    }
}

/// Deterministic Knuth/PCG-style LCG step (`6364136223846793005 * s + 1442695040888963407`).
#[inline]
pub(crate) fn lcg_next_u64(state: &mut u64) -> u64 {
    *state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    *state
}

/// Deterministic uniform float in `[0, 1)` derived from the top 53 bits of [`lcg_next_u64`].
#[inline]
pub(crate) fn lcg_next_uniform(state: &mut u64) -> f64 {
    ((lcg_next_u64(state) >> 11) as f64) / ((1u64 << 53) as f64)
}

/// Symmetric Gram matrix `W * W^T` (`n_rows x n_rows`, scaled by `scale`) for row-major
/// `W` of shape `(n_rows, n_cols)`, using BLIS `6x6` NEON outer-product panels on `aarch64`,
/// runtime-dispatched AVX-512F / AVX2+FMA on `x86_64`, and optional `rayon`.
pub(crate) fn symmetric_gram(w: &[f64], n_rows: usize, n_cols: usize, scale: f64) -> Vec<f64> {
    let n_out = n_rows
        .checked_mul(n_rows)
        .expect("symmetric_gram output size overflow");
    let expected_w = n_rows
        .checked_mul(n_cols)
        .expect("symmetric_gram input size overflow");
    assert!(
        w.len() >= expected_w,
        "symmetric_gram input too short: got {}, expected at least {expected_w}",
        w.len()
    );
    let mut out = vec![0.0f64; n_out];
    if n_rows == 0 || n_cols == 0 {
        return out;
    }

    #[cfg(target_arch = "aarch64")]
    {
        const BK: usize = 512;
        let n_p = n_rows.div_ceil(6);
        let bk_cap = BK.min(n_cols);
        let mut panel = vec![0.0f64; n_p * 6 * bk_cap];
        #[cfg(feature = "parallel")]
        let use_par =
            n_p >= 8 && (n_rows as u128) * (n_rows as u128) * (n_cols as u128) >= 2_000_000;

        let mut k0 = 0usize;
        while k0 < n_cols {
            let bk = (n_cols - k0).min(bk_cap);
            let first = k0 == 0;
            let stride = 6 * bk;
            let pw = &mut panel[..n_p * stride];
            #[cfg(feature = "parallel")]
            if use_par {
                use rayon::prelude::*;
                pw.par_chunks_mut(stride)
                    .enumerate()
                    .for_each(|(blk, dst)| {
                        // SAFETY: `blk * 6 < n_rows`, `k0 + bk <= n_cols`, `dst.len() == 6 * bk`.
                        unsafe {
                            pack_panel_6_neon(w, n_rows, n_cols, blk * 6, k0, bk, dst);
                        }
                    });
                let pw_ro: &[f64] = pw;
                out.par_chunks_mut(6 * n_rows)
                    .enumerate()
                    .for_each(|(ib, out_rows)| {
                        let i0 = ib * 6;
                        let pa = &pw_ro[ib * stride..(ib + 1) * stride];
                        for jb in ib..n_p {
                            let j0 = jb * 6;
                            let pb = &pw_ro[jb * stride..(jb + 1) * stride];
                            // SAFETY: `pa`/`pb` have length `6 * bk` and `out_rows` covers `i0..min(i0+6, n_rows)`.
                            unsafe {
                                blis_6x6_neon(
                                    pa.as_ptr(),
                                    pb.as_ptr(),
                                    bk,
                                    out_rows.as_mut_ptr().add(j0),
                                    n_rows,
                                    i0,
                                    j0,
                                    n_rows,
                                    first,
                                );
                            }
                        }
                    });
            } else {
                for blk in 0..n_p {
                    // SAFETY: `blk * 6 < n_rows`, `k0 + bk <= n_cols`.
                    unsafe {
                        pack_panel_6_neon(
                            w,
                            n_rows,
                            n_cols,
                            blk * 6,
                            k0,
                            bk,
                            &mut pw[blk * stride..(blk + 1) * stride],
                        );
                    }
                }
                sym_gram_6x6_panel_accum_serial(pw, n_rows, bk, &mut out, first);
            }
            #[cfg(not(feature = "parallel"))]
            {
                for blk in 0..n_p {
                    // SAFETY: `blk * 6 < n_rows`, `k0 + bk <= n_cols`.
                    unsafe {
                        pack_panel_6_neon(
                            w,
                            n_rows,
                            n_cols,
                            blk * 6,
                            k0,
                            bk,
                            &mut pw[blk * stride..(blk + 1) * stride],
                        );
                    }
                }
                sym_gram_6x6_panel_accum_serial(pw, n_rows, bk, &mut out, first);
            }
            k0 += bk;
        }
    }

    #[cfg(not(target_arch = "aarch64"))]
    {
        const BK: usize = 256;
        let use_panel = n_cols > BK && n_rows >= 16;
        let mut panel = if use_panel {
            vec![0.0f64; n_rows * BK]
        } else {
            Vec::new()
        };
        let mut k0 = 0usize;
        while k0 < n_cols {
            let bk = (n_cols - k0).min(BK);
            let (pw, stride): (&[f64], usize) = if use_panel {
                #[cfg(feature = "parallel")]
                if n_rows >= 256 {
                    use rayon::prelude::*;
                    panel[..n_rows * bk]
                        .par_chunks_mut(bk)
                        .enumerate()
                        .for_each(|(r, dst)| {
                            dst.copy_from_slice(&w[r * n_cols + k0..r * n_cols + k0 + bk]);
                        });
                } else {
                    for r in 0..n_rows {
                        panel[r * bk..(r + 1) * bk]
                            .copy_from_slice(&w[r * n_cols + k0..r * n_cols + k0 + bk]);
                    }
                }
                #[cfg(not(feature = "parallel"))]
                for r in 0..n_rows {
                    panel[r * bk..(r + 1) * bk]
                        .copy_from_slice(&w[r * n_cols + k0..r * n_cols + k0 + bk]);
                }
                (&panel[..n_rows * bk], bk)
            } else {
                (w, n_cols)
            };
            let k_off = if use_panel { 0 } else { k0 };
            sym_gram_row_panel_accum(pw, stride, k_off, bk, n_rows, &mut out, true);
            k0 += bk;
        }
    }

    for i in 0..n_rows {
        for j in (i + 1)..n_rows {
            let v = out[i * n_rows + j] * scale;
            out[i * n_rows + j] = v;
            out[j * n_rows + i] = v;
        }
        out[i * n_rows + i] *= scale;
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
        if pos <= self.last_seen || pos < self.region.start || pos > self.region.end {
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
