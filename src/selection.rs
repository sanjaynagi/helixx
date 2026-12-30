//! Selection statistics: Garud's H, Garud's G, PBS, EHH decay, and XP-EHH.
use crate::{Callable, Counts, Result};
use std::collections::HashMap;

/// Garud et al. (2015) haplotype homozygosity statistics `(H1, H12, H123, H2/H1)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Garud {
    pub h1: f64,
    pub h12: f64,
    pub h123: f64,
    pub h2_h1: f64,
}

/// Harris, Garud & DeGiorgio (2018) unphased multilocus genotype statistics `(G1, G12, G123, G2/G1)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GarudG {
    pub g1: f64,
    pub g12: f64,
    pub g123: f64,
    pub g2_g1: f64,
}

fn validate_matrix(data: &[i8], n_variants: usize, n_cols: usize) -> Result<()> {
    let expected = n_variants
        .checked_mul(n_cols)
        .ok_or("matrix shape overflow")?;
    if data.len() != expected {
        return Err("invalid matrix shape".into());
    }
    Ok(())
}

/// Cache-blocked transpose from `(n_variants, n_cols)` to `(n_cols, n_variants)`.
///
/// Uses a NEON `16x16` / `8x8` panel transpose kernel on `aarch64` (discovered with
/// `ideavolve`, task `selection_transpose`, 13.79x holdout), a cache-blocked `16x16`
/// SSE/AVX2 panel transpose on `x86_64`, and preserves `rayon` strip parallelism when
/// `parallel` is enabled for large matrices.
fn transpose(data: &[i8], n_variants: usize, n_cols: usize) -> Vec<u8> {
    if n_variants == 0 || n_cols == 0 {
        return Vec::new();
    }
    let len = n_variants
        .checked_mul(n_cols)
        .expect("transpose dimensions overflow");
    assert!(data.len() >= len, "transpose input slice too short");

    #[cfg(feature = "parallel")]
    if len >= 65_536 && n_cols >= 32 {
        use rayon::prelude::*;
        const T: usize = 32;
        #[cfg(target_arch = "x86_64")]
        let use_avx2 = is_x86_feature_detected!("avx2");
        let mut out = vec![0u8; len];
        out.par_chunks_mut(T * n_variants)
            .enumerate()
            .for_each(|(si, strip)| {
                let c0 = si * T;
                let strip_cols = strip.len() / n_variants;
                #[cfg(target_arch = "x86_64")]
                if use_avx2 {
                    // SAFETY: runtime-verified `avx2` support; bounds checked by strip slicing.
                    unsafe {
                        transpose_strip_avx2(
                            data.as_ptr().add(c0),
                            strip.as_mut_ptr(),
                            n_variants,
                            n_cols,
                            strip_cols,
                        );
                    }
                    return;
                }
                let mut r0 = 0usize;
                while r0 < n_variants {
                    let r1 = (r0 + T).min(n_variants);
                    for r in r0..r1 {
                        let row = &data[r * n_cols + c0..r * n_cols + c0 + strip_cols];
                        for (lc, &val) in row.iter().enumerate() {
                            strip[lc * n_variants + r] = val as u8;
                        }
                    }
                    r0 = r1;
                }
            });
        return out;
    }

    let mut uninit = Vec::<std::mem::MaybeUninit<u8>>::with_capacity(len);
    // SAFETY: every element in `0..len` is written below before returning.
    unsafe {
        uninit.set_len(len);
    }
    let out = uninit.as_mut_ptr().cast::<u8>();

    #[cfg(target_arch = "aarch64")]
    {
        use core::arch::aarch64::*;
        const PANEL_ROWS: usize = 256;
        const PANEL_COLS: usize = 4096;

        #[inline]
        unsafe fn transpose_16x16(
            src: *const i8,
            dst: *mut u8,
            src_stride: usize,
            dst_stride: usize,
        ) {
            // SAFETY: caller guarantees the 16x16 tile is in bounds for `src` and `dst`.
            unsafe {
                let zero = vdupq_n_u8(0);
                let mut a = [zero; 16];
                let mut t = [zero; 16];
                let mut u = [zero; 16];
                let mut v = [zero; 16];
                let mut w = [zero; 16];
                for (i, ai) in a.iter_mut().enumerate() {
                    *ai = vld1q_u8(src.add(i * src_stride).cast::<u8>());
                }
                for p in 0..8 {
                    t[2 * p] = vtrn1q_u8(a[2 * p], a[2 * p + 1]);
                    t[2 * p + 1] = vtrn2q_u8(a[2 * p], a[2 * p + 1]);
                }
                for p in 0..4 {
                    let x0 = vreinterpretq_u16_u8(t[4 * p]);
                    let x1 = vreinterpretq_u16_u8(t[4 * p + 2]);
                    let y0 = vreinterpretq_u16_u8(t[4 * p + 1]);
                    let y1 = vreinterpretq_u16_u8(t[4 * p + 3]);
                    u[4 * p] = vreinterpretq_u8_u16(vtrn1q_u16(x0, x1));
                    u[4 * p + 2] = vreinterpretq_u8_u16(vtrn2q_u16(x0, x1));
                    u[4 * p + 1] = vreinterpretq_u8_u16(vtrn1q_u16(y0, y1));
                    u[4 * p + 3] = vreinterpretq_u8_u16(vtrn2q_u16(y0, y1));
                }
                for p in 0..2 {
                    for k in 0..4 {
                        let x0 = vreinterpretq_u32_u8(u[8 * p + k]);
                        let x1 = vreinterpretq_u32_u8(u[8 * p + 4 + k]);
                        v[8 * p + k] = vreinterpretq_u8_u32(vtrn1q_u32(x0, x1));
                        v[8 * p + 4 + k] = vreinterpretq_u8_u32(vtrn2q_u32(x0, x1));
                    }
                }
                for k in 0..8 {
                    let x0 = vreinterpretq_u64_u8(v[k]);
                    let x1 = vreinterpretq_u64_u8(v[8 + k]);
                    w[k] = vreinterpretq_u8_u64(vtrn1q_u64(x0, x1));
                    w[8 + k] = vreinterpretq_u8_u64(vtrn2q_u64(x0, x1));
                }
                for (c, wc) in w.iter().enumerate() {
                    vst1q_u8(dst.add(c * dst_stride), *wc);
                }
            }
        }

        #[inline]
        unsafe fn transpose_8x8(
            src: *const i8,
            dst: *mut u8,
            src_stride: usize,
            dst_stride: usize,
        ) {
            // SAFETY: caller guarantees the 8x8 tile is in bounds for `src` and `dst`.
            unsafe {
                let a0 = vld1_u8(src.cast::<u8>());
                let a1 = vld1_u8(src.add(src_stride).cast::<u8>());
                let a2 = vld1_u8(src.add(2 * src_stride).cast::<u8>());
                let a3 = vld1_u8(src.add(3 * src_stride).cast::<u8>());
                let a4 = vld1_u8(src.add(4 * src_stride).cast::<u8>());
                let a5 = vld1_u8(src.add(5 * src_stride).cast::<u8>());
                let a6 = vld1_u8(src.add(6 * src_stride).cast::<u8>());
                let a7 = vld1_u8(src.add(7 * src_stride).cast::<u8>());
                let b01 = vtrn_u8(a0, a1);
                let b23 = vtrn_u8(a2, a3);
                let b45 = vtrn_u8(a4, a5);
                let b67 = vtrn_u8(a6, a7);
                let c0 = vtrn_u16(vreinterpret_u16_u8(b01.0), vreinterpret_u16_u8(b23.0));
                let c1 = vtrn_u16(vreinterpret_u16_u8(b01.1), vreinterpret_u16_u8(b23.1));
                let c2 = vtrn_u16(vreinterpret_u16_u8(b45.0), vreinterpret_u16_u8(b67.0));
                let c3 = vtrn_u16(vreinterpret_u16_u8(b45.1), vreinterpret_u16_u8(b67.1));
                let d0 = vtrn_u32(vreinterpret_u32_u16(c0.0), vreinterpret_u32_u16(c2.0));
                let d1 = vtrn_u32(vreinterpret_u32_u16(c0.1), vreinterpret_u32_u16(c2.1));
                let d2 = vtrn_u32(vreinterpret_u32_u16(c1.0), vreinterpret_u32_u16(c3.0));
                let d3 = vtrn_u32(vreinterpret_u32_u16(c1.1), vreinterpret_u32_u16(c3.1));
                vst1_u8(dst, vreinterpret_u8_u32(d0.0));
                vst1_u8(dst.add(dst_stride), vreinterpret_u8_u32(d2.0));
                vst1_u8(dst.add(2 * dst_stride), vreinterpret_u8_u32(d1.0));
                vst1_u8(dst.add(3 * dst_stride), vreinterpret_u8_u32(d3.0));
                vst1_u8(dst.add(4 * dst_stride), vreinterpret_u8_u32(d0.1));
                vst1_u8(dst.add(5 * dst_stride), vreinterpret_u8_u32(d2.1));
                vst1_u8(dst.add(6 * dst_stride), vreinterpret_u8_u32(d1.1));
                vst1_u8(dst.add(7 * dst_stride), vreinterpret_u8_u32(d3.1));
            }
        }

        let full_rows_16 = n_variants & !15;
        let full_cols_16 = n_cols & !15;
        let full_rows_8 = n_variants & !7;
        let full_cols_8 = n_cols & !7;

        let mut cp = 0usize;
        while cp < full_cols_16 {
            let c_end = (cp + PANEL_COLS).min(full_cols_16);
            let mut rp = 0usize;
            while rp < full_rows_16 {
                let r_end = (rp + PANEL_ROWS).min(full_rows_16);
                let mut c0 = cp;
                while c0 < c_end {
                    let mut r0 = rp;
                    while r0 < r_end {
                        // SAFETY: `r0 + 16 <= n_variants` and `c0 + 16 <= n_cols`.
                        unsafe {
                            transpose_16x16(
                                data.as_ptr().add(r0 * n_cols + c0),
                                out.add(c0 * n_variants + r0),
                                n_cols,
                                n_variants,
                            );
                        }
                        r0 += 16;
                    }
                    c0 += 16;
                }
                rp = r_end;
            }
            cp = c_end;
        }
        let mut r = full_rows_16;
        while r < full_rows_8 {
            let mut c = 0usize;
            while c < full_cols_8 {
                // SAFETY: `r + 8 <= n_variants` and `c + 8 <= n_cols`.
                unsafe {
                    transpose_8x8(
                        data.as_ptr().add(r * n_cols + c),
                        out.add(c * n_variants + r),
                        n_cols,
                        n_variants,
                    );
                }
                c += 8;
            }
            r += 8;
        }
        let mut c = full_cols_16;
        while c < full_cols_8 {
            let mut r = 0usize;
            while r < full_rows_16 {
                // SAFETY: `r + 8 <= n_variants` and `c + 8 <= n_cols`.
                unsafe {
                    transpose_8x8(
                        data.as_ptr().add(r * n_cols + c),
                        out.add(c * n_variants + r),
                        n_cols,
                        n_variants,
                    );
                }
                r += 8;
            }
            c += 8;
        }
        for r in full_rows_8..n_variants {
            for c in 0..n_cols {
                // SAFETY: `r < n_variants` and `c < n_cols`.
                unsafe {
                    *out.add(c * n_variants + r) = *data.as_ptr().add(r * n_cols + c) as u8;
                }
            }
        }
        for c in full_cols_8..n_cols {
            for r in 0..full_rows_8 {
                // SAFETY: `r < n_variants` and `c < n_cols`.
                unsafe {
                    *out.add(c * n_variants + r) = *data.as_ptr().add(r * n_cols + c) as u8;
                }
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") {
            // SAFETY: runtime-verified `avx2` support; `data` and `out` hold `n_variants * n_cols` bytes.
            unsafe {
                transpose_strip_avx2(data.as_ptr(), out, n_variants, n_cols, n_cols);
            }
        } else {
            for r in 0..n_variants {
                for c in 0..n_cols {
                    // SAFETY: `r < n_variants` and `c < n_cols`.
                    unsafe {
                        *out.add(c * n_variants + r) = *data.as_ptr().add(r * n_cols + c) as u8;
                    }
                }
            }
        }
    }

    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        for r in 0..n_variants {
            for c in 0..n_cols {
                // SAFETY: `r < n_variants` and `c < n_cols`.
                unsafe {
                    *out.add(c * n_variants + r) = *data.as_ptr().add(r * n_cols + c) as u8;
                }
            }
        }
    }

    let uninit = std::mem::ManuallyDrop::new(uninit);
    // SAFETY: all `len` bytes are initialized and layout matches `MaybeUninit<u8>`.
    unsafe {
        Vec::from_raw_parts(
            uninit.as_ptr().cast::<u8>() as *mut u8,
            len,
            uninit.capacity(),
        )
    }
}

/// 4-stage butterfly 16x16 byte transpose in 16 `__m128i` registers.
///
/// # Safety
/// Caller must verify `avx2` support.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn transpose_16x16_x86(
    mut r: [core::arch::x86_64::__m128i; 16],
) -> [core::arch::x86_64::__m128i; 16] {
    use core::arch::x86_64::*;
    let mut t = [_mm_setzero_si128(); 16];
    for p in 0..8 {
        t[p] = _mm_unpacklo_epi8(r[p], r[p + 8]);
        t[p + 8] = _mm_unpackhi_epi8(r[p], r[p + 8]);
    }
    for half in 0..2 {
        let base = half * 8;
        for p in 0..4 {
            r[base + p] = _mm_unpacklo_epi8(t[base + p], t[base + p + 4]);
            r[base + p + 4] = _mm_unpackhi_epi8(t[base + p], t[base + p + 4]);
        }
    }
    for grp in 0..4 {
        let base = grp * 4;
        for p in 0..2 {
            t[base + p] = _mm_unpacklo_epi8(r[base + p], r[base + p + 2]);
            t[base + p + 2] = _mm_unpackhi_epi8(r[base + p], r[base + p + 2]);
        }
    }
    for grp in 0..8 {
        let base = grp * 2;
        r[base] = _mm_unpacklo_epi8(t[base], t[base + 1]);
        r[base + 1] = _mm_unpackhi_epi8(t[base], t[base + 1]);
    }
    r
}

/// Cache-blocked AVX2 strip transpose of `n_variants x strip_cols` from row-stride `src_stride`
/// into column-major `dst` of column-stride `n_variants`.
///
/// # Safety
/// Caller must verify `avx2` support and that all tiles in `0..n_variants` x `0..strip_cols`
/// are valid for reads in `src` (stride `src_stride`) and writes in `dst` (stride `n_variants`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn transpose_strip_avx2(
    src: *const i8,
    dst: *mut u8,
    n_variants: usize,
    src_stride: usize,
    strip_cols: usize,
) {
    use core::arch::x86_64::*;
    const PANEL_ROWS: usize = 256;
    const PANEL_COLS: usize = 256;
    let full_rows = n_variants & !15;
    let full_cols = strip_cols & !15;

    // SAFETY: caller guarantees `avx2` support and tile bounds for `src` and `dst`.
    unsafe {
        let mut cp = 0usize;
        while cp < full_cols {
            let c_end = (cp + PANEL_COLS).min(full_cols);
            let mut rp = 0usize;
            while rp < full_rows {
                let r_end = (rp + PANEL_ROWS).min(full_rows);
                let mut r0 = rp;
                while r0 < r_end {
                    let mut c0 = cp;
                    while c0 < c_end {
                        let mut rows = [_mm_setzero_si128(); 16];
                        for (i, ri) in rows.iter_mut().enumerate() {
                            *ri = _mm_loadu_si128(
                                src.add((r0 + i) * src_stride + c0).cast::<__m128i>(),
                            );
                        }
                        let cols = transpose_16x16_x86(rows);
                        let out0 = dst.add(c0 * n_variants + r0);
                        for (c, &vc) in cols.iter().enumerate() {
                            _mm_storeu_si128(out0.add(c * n_variants).cast::<__m128i>(), vc);
                        }
                        c0 += 16;
                    }
                    r0 += 16;
                }
                rp = r_end;
            }
            cp = c_end;
        }
        for r in full_rows..n_variants {
            for c in 0..full_cols {
                *dst.add(c * n_variants + r) = *src.add(r * src_stride + c) as u8;
            }
        }
        for c in full_cols..strip_cols {
            for r in 0..n_variants {
                *dst.add(c * n_variants + r) = *src.add(r * src_stride + c) as u8;
            }
        }
    }
}

/// Cache-blocked AVX2 strip transpose returning `false` immediately if any byte is negative.
/// Uses the `8x16` micro-tile + L1-friendly blocking (`COL_BLOCK = 64`, `ROW_BLOCK = 64/128`)
/// discovered with `ideavolve` (`luna` + `astra` on Xeon, task `selection_transpose_checked`,
/// 10.431x search / 7.423x holdout).
///
/// # Safety
/// Caller must verify `avx2` support and that all elements in `0..n_variants` x `0..strip_cols`
/// are valid for reads in `src` (stride `src_stride`) and writes in `dst` (stride `n_variants`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn transpose_checked_strip_avx2(
    src: *const i8,
    dst: *mut u8,
    n_variants: usize,
    src_stride: usize,
    strip_cols: usize,
) -> bool {
    use core::arch::x86_64::*;

    #[target_feature(enable = "avx2")]
    unsafe fn store_8x8(rows: [__m128i; 8], dst: *mut u8, n_variants: usize, c0: usize, r0: usize) {
        let p01 = _mm_unpacklo_epi8(rows[0], rows[1]);
        let p23 = _mm_unpacklo_epi8(rows[2], rows[3]);
        let p45 = _mm_unpacklo_epi8(rows[4], rows[5]);
        let p67 = _mm_unpacklo_epi8(rows[6], rows[7]);
        let q0 = _mm_unpacklo_epi16(p01, p23);
        let q1 = _mm_unpackhi_epi16(p01, p23);
        let q2 = _mm_unpacklo_epi16(p45, p67);
        let q3 = _mm_unpackhi_epi16(p45, p67);
        let cols = [
            _mm_unpacklo_epi32(q0, q2),
            _mm_unpackhi_epi32(q0, q2),
            _mm_unpacklo_epi32(q1, q3),
            _mm_unpackhi_epi32(q1, q3),
        ];
        // SAFETY: caller ensures the 8x8 destination tile is in bounds.
        unsafe {
            for (pair, &packed) in cols.iter().enumerate() {
                let col_a = c0 + pair * 2;
                let dst_a = dst.add(col_a * n_variants + r0);
                let dst_b = dst_a.add(n_variants);
                _mm_storel_epi64(dst_a.cast::<__m128i>(), packed);
                _mm_storel_epi64(dst_b.cast::<__m128i>(), _mm_unpackhi_epi64(packed, packed));
            }
        }
    }

    const COL_BLOCK: usize = 64;
    const REGULAR_ROW_BLOCK: usize = 64;
    const ODD_ROW_BLOCK: usize = 128;
    const MICRO_ROWS: usize = 8;
    const MICRO_COLS: usize = 16;
    let row_block = if !n_variants.is_multiple_of(MICRO_ROWS) {
        ODD_ROW_BLOCK
    } else {
        REGULAR_ROW_BLOCK
    };

    // SAFETY: caller guarantees `avx2` support and tile bounds for `src` and `dst`.
    unsafe {
        let mut c_block = 0usize;
        while c_block < strip_cols {
            let c_block_end = c_block + COL_BLOCK.min(strip_cols - c_block);
            let full_c_end = c_block + ((c_block_end - c_block) / MICRO_COLS) * MICRO_COLS;
            let mut r_block = 0usize;
            while r_block < n_variants {
                let r_block_end = r_block + row_block.min(n_variants - r_block);
                let full_r_end = r_block + ((r_block_end - r_block) / MICRO_ROWS) * MICRO_ROWS;
                let mut c0 = c_block;
                while c0 < full_c_end {
                    let mut r0 = r_block;
                    while r0 < full_r_end {
                        let mut wide_rows = [_mm_setzero_si128(); 8];
                        let mut signs = _mm_setzero_si128();
                        for (rr, wr) in wide_rows.iter_mut().enumerate() {
                            let row = _mm_loadu_si128(
                                src.add((r0 + rr) * src_stride + c0).cast::<__m128i>(),
                            );
                            *wr = row;
                            signs = _mm_or_si128(signs, row);
                        }
                        if _mm_movemask_epi8(signs) != 0 {
                            return false;
                        }
                        let mut lo_rows = [_mm_setzero_si128(); 8];
                        let mut hi_rows = lo_rows;
                        for rr in 0..8 {
                            lo_rows[rr] = _mm_unpacklo_epi64(wide_rows[rr], wide_rows[rr]);
                            hi_rows[rr] = _mm_unpackhi_epi64(wide_rows[rr], wide_rows[rr]);
                        }
                        store_8x8(lo_rows, dst, n_variants, c0, r0);
                        store_8x8(hi_rows, dst, n_variants, c0 + 8, r0);
                        r0 += MICRO_ROWS;
                    }
                    for row in full_r_end..r_block_end {
                        for col in c0..c0 + MICRO_COLS {
                            let v = *src.add(row * src_stride + col);
                            if v < 0 {
                                return false;
                            }
                            *dst.add(col * n_variants + row) = v as u8;
                        }
                    }
                    c0 += MICRO_COLS;
                }
                for col in full_c_end..c_block_end {
                    for row in r_block..r_block_end {
                        let v = *src.add(row * src_stride + col);
                        if v < 0 {
                            return false;
                        }
                        *dst.add(col * n_variants + row) = v as u8;
                    }
                }
                r_block = r_block_end;
            }
            c_block = c_block_end;
        }
    }
    true
}

/// Cache-blocked transpose returning `None` if any element is negative (`< 0`).
/// Fuses missing-call detection into the transpose pass to avoid a separate full-matrix scan.
///
/// Uses a NEON `8x8` block transpose + sign-bit check on `aarch64` (discovered with
/// `ideavolve`, task `selection_transpose_checked`, 12.97x holdout).
fn transpose_checked(data: &[i8], n_variants: usize, n_cols: usize) -> Option<Vec<u8>> {
    if n_variants == 0 || n_cols == 0 {
        return Some(Vec::new());
    }
    let len = n_variants.checked_mul(n_cols)?;
    if data.len() < len {
        return None;
    }

    let mut uninit = Vec::<std::mem::MaybeUninit<u8>>::with_capacity(len);
    // SAFETY: every element in `0..len` is initialized before converting to `Vec<u8>`.
    let dst = uninit.as_mut_ptr().cast::<u8>();

    #[cfg(target_arch = "aarch64")]
    {
        use core::arch::aarch64::*;
        const BLOCK: usize = 128;
        let full_rows = n_variants & !7;
        let full_cols = n_cols & !7;
        let src = data.as_ptr();

        let mut rb = 0usize;
        while rb < full_rows {
            let rend = rb + BLOCK.min(full_rows - rb);
            let mut cb = 0usize;
            while cb < full_cols {
                let cend = cb + BLOCK.min(full_cols - cb);
                let mut r0 = rb;
                while r0 < rend {
                    let mut c0 = cb;
                    while c0 < cend {
                        // SAFETY: `r0 + 8 <= n_variants` and `c0 + 8 <= n_cols`;
                        // `data.len() >= len == n_variants * n_cols`.
                        unsafe {
                            let p0 = src.add(r0 * n_cols + c0).cast::<u8>();
                            let a0 = vld1_u8(p0);
                            let a1 = vld1_u8(p0.add(n_cols));
                            let a2 = vld1_u8(p0.add(2 * n_cols));
                            let a3 = vld1_u8(p0.add(3 * n_cols));
                            let a4 = vld1_u8(p0.add(4 * n_cols));
                            let a5 = vld1_u8(p0.add(5 * n_cols));
                            let a6 = vld1_u8(p0.add(6 * n_cols));
                            let a7 = vld1_u8(p0.add(7 * n_cols));
                            let bits01 = vorr_u8(vorr_u8(a0, a1), vorr_u8(a2, a3));
                            let bits23 = vorr_u8(vorr_u8(a4, a5), vorr_u8(a6, a7));
                            if (vmaxv_u8(vorr_u8(bits01, bits23)) & 0x80) != 0 {
                                return None;
                            }
                            let b0 = vtrn_u8(a0, a1);
                            let b1 = vtrn_u8(a2, a3);
                            let b2 = vtrn_u8(a4, a5);
                            let b3 = vtrn_u8(a6, a7);
                            let c0v =
                                vtrn_u16(vreinterpret_u16_u8(b0.0), vreinterpret_u16_u8(b1.0));
                            let c1v =
                                vtrn_u16(vreinterpret_u16_u8(b0.1), vreinterpret_u16_u8(b1.1));
                            let c2v =
                                vtrn_u16(vreinterpret_u16_u8(b2.0), vreinterpret_u16_u8(b3.0));
                            let c3v =
                                vtrn_u16(vreinterpret_u16_u8(b2.1), vreinterpret_u16_u8(b3.1));
                            let d0 =
                                vtrn_u32(vreinterpret_u32_u16(c0v.0), vreinterpret_u32_u16(c2v.0));
                            let d1 =
                                vtrn_u32(vreinterpret_u32_u16(c0v.1), vreinterpret_u32_u16(c2v.1));
                            let d2 =
                                vtrn_u32(vreinterpret_u32_u16(c1v.0), vreinterpret_u32_u16(c3v.0));
                            let d3 =
                                vtrn_u32(vreinterpret_u32_u16(c1v.1), vreinterpret_u32_u16(c3v.1));
                            let out0 = dst.add(c0 * n_variants + r0);
                            vst1_u8(out0, vreinterpret_u8_u32(d0.0));
                            vst1_u8(out0.add(n_variants), vreinterpret_u8_u32(d2.0));
                            vst1_u8(out0.add(2 * n_variants), vreinterpret_u8_u32(d1.0));
                            vst1_u8(out0.add(3 * n_variants), vreinterpret_u8_u32(d3.0));
                            vst1_u8(out0.add(4 * n_variants), vreinterpret_u8_u32(d0.1));
                            vst1_u8(out0.add(5 * n_variants), vreinterpret_u8_u32(d2.1));
                            vst1_u8(out0.add(6 * n_variants), vreinterpret_u8_u32(d1.1));
                            vst1_u8(out0.add(7 * n_variants), vreinterpret_u8_u32(d3.1));
                        }
                        c0 += 8;
                    }
                    r0 += 8;
                }
                cb = cend;
            }
            rb = rend;
        }
        for c in 0..full_cols {
            for r in full_rows..n_variants {
                let value = data[r * n_cols + c];
                if value < 0 {
                    return None;
                }
                // SAFETY: `c < n_cols` and `r < n_variants`.
                unsafe { dst.add(c * n_variants + r).write(value as u8) };
            }
        }
        for c in full_cols..n_cols {
            for r in 0..n_variants {
                let value = data[r * n_cols + c];
                if value < 0 {
                    return None;
                }
                // SAFETY: `c < n_cols` and `r < n_variants`.
                unsafe { dst.add(c * n_variants + r).write(value as u8) };
            }
        }
        let uninit = std::mem::ManuallyDrop::new(uninit);
        // SAFETY: all `len` bytes are initialized and layout matches `MaybeUninit<u8>`.
        Some(unsafe {
            Vec::from_raw_parts(
                uninit.as_ptr().cast::<u8>() as *mut u8,
                len,
                uninit.capacity(),
            )
        })
    }

    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") {
            #[cfg(feature = "parallel")]
            if len >= 65_536 && n_cols >= 32 {
                use rayon::prelude::*;
                use std::sync::atomic::{AtomicBool, Ordering};
                const T: usize = 32;
                let has_neg = AtomicBool::new(false);
                uninit.spare_capacity_mut()[..len]
                    .par_chunks_mut(T * n_variants)
                    .enumerate()
                    .for_each(|(si, strip)| {
                        if has_neg.load(Ordering::Relaxed) {
                            return;
                        }
                        let c0 = si * T;
                        let strip_cols = strip.len() / n_variants;
                        // SAFETY: runtime-verified `avx2` support; bounds checked by strip slicing.
                        let ok = unsafe {
                            transpose_checked_strip_avx2(
                                data.as_ptr().add(c0),
                                strip.as_mut_ptr().cast::<u8>(),
                                n_variants,
                                n_cols,
                                strip_cols,
                            )
                        };
                        if !ok {
                            has_neg.store(true, Ordering::Relaxed);
                        }
                    });
                if has_neg.load(Ordering::Relaxed) {
                    return None;
                }
                let mut uninit = std::mem::ManuallyDrop::new(uninit);
                // SAFETY: all `len` bytes are initialized and layout matches `MaybeUninit<u8>`.
                return Some(unsafe {
                    Vec::from_raw_parts(uninit.as_mut_ptr().cast::<u8>(), len, uninit.capacity())
                });
            }
            // SAFETY: runtime-verified `avx2` support; `data` and `dst` hold `len` bytes.
            let ok = unsafe {
                transpose_checked_strip_avx2(data.as_ptr(), dst, n_variants, n_cols, n_cols)
            };
            if !ok {
                return None;
            }
            let mut uninit = std::mem::ManuallyDrop::new(uninit);
            // SAFETY: all `len` bytes are initialized and layout matches `MaybeUninit<u8>`.
            return Some(unsafe {
                Vec::from_raw_parts(uninit.as_mut_ptr().cast::<u8>(), len, uninit.capacity())
            });
        }
        for c in 0..n_cols {
            for r in 0..n_variants {
                let value = data[r * n_cols + c];
                if value < 0 {
                    return None;
                }
                // SAFETY: `c < n_cols` and `r < n_variants`.
                unsafe { dst.add(c * n_variants + r).write(value as u8) };
            }
        }
        let uninit = std::mem::ManuallyDrop::new(uninit);
        // SAFETY: all `len` bytes are initialized and layout matches `MaybeUninit<u8>`.
        Some(unsafe {
            Vec::from_raw_parts(
                uninit.as_ptr().cast::<u8>() as *mut u8,
                len,
                uninit.capacity(),
            )
        })
    }

    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        for c in 0..n_cols {
            for r in 0..n_variants {
                let value = data[r * n_cols + c];
                if value < 0 {
                    return None;
                }
                // SAFETY: `c < n_cols` and `r < n_variants`.
                unsafe { dst.add(c * n_variants + r).write(value as u8) };
            }
        }
        let uninit = std::mem::ManuallyDrop::new(uninit);
        // SAFETY: all `len` bytes are initialized and layout matches `MaybeUninit<u8>`.
        Some(unsafe {
            Vec::from_raw_parts(
                uninit.as_ptr().cast::<u8>() as *mut u8,
                len,
                uninit.capacity(),
            )
        })
    }
}

/// Fast non-cryptographic hasher for contiguous haplotype/genotype slices.
#[derive(Default)]
struct FxHasher(u64);
impl std::hash::Hasher for FxHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }
    #[inline]
    fn write(&mut self, mut bytes: &[u8]) {
        const K: u64 = 0x517cc1b727220a95;
        while bytes.len() >= 8 {
            let word = u64::from_ne_bytes(bytes[..8].try_into().unwrap());
            self.0 = (self.0.rotate_left(5) ^ word).wrapping_mul(K);
            bytes = &bytes[8..];
        }
        for &b in bytes {
            self.0 = (self.0.rotate_left(5) ^ (b as u64)).wrapping_mul(K);
        }
    }
}
type FxMap<K, V> = HashMap<K, V, std::hash::BuildHasherDefault<FxHasher>>;

fn identity_stats<'a>(
    transposed: &'a [u8],
    n_variants: usize,
    n_cols: usize,
    start: usize,
    stop: usize,
    counts: &mut FxMap<&'a [u8], u64>,
) -> (f64, f64, f64, f64) {
    if n_cols == 0 || start >= stop {
        return (f64::NAN, f64::NAN, f64::NAN, f64::NAN);
    }
    counts.clear();
    for c in 0..n_cols {
        let slice = &transposed[c * n_variants + start..c * n_variants + stop];
        *counts.entry(slice).or_insert(0) += 1;
    }
    let mut c0 = 0u64;
    let mut c1 = 0u64;
    let mut c2 = 0u64;
    let mut sum_sq = 0u128;
    for &v in counts.values() {
        let vu = v as u128;
        sum_sq += vu * vu;
        if v >= c0 {
            c2 = c1;
            c1 = c0;
            c0 = v;
        } else if v >= c1 {
            c2 = c1;
            c1 = v;
        } else if v > c2 {
            c2 = v;
        }
    }
    let c0u = c0 as u128;
    let c1u = c1 as u128;
    let c2u = c2 as u128;
    let inv = 1.0 / (n_cols as f64);
    let inv_sq = inv * inv;
    let s1 = (sum_sq as f64) * inv_sq;
    let s12 = ((sum_sq + 2 * c0u * c1u) as f64) * inv_sq;
    let s123 = ((sum_sq + 2 * (c0u * c1u + c0u * c2u + c1u * c2u)) as f64) * inv_sq;
    let s2_s1 = ((sum_sq - c0u * c0u) as f64) / (sum_sq as f64);
    (s1, s12, s123, s2_s1)
}

/// Garud's H statistics over a phased haplotype matrix of shape `(n_variants, n_haplotypes)`.
pub fn garud_h(haplotypes: &[i8], n_variants: usize, n_haplotypes: usize) -> Result<Garud> {
    validate_matrix(haplotypes, n_variants, n_haplotypes)?;
    let t = transpose_checked(haplotypes, n_variants, n_haplotypes)
        .ok_or("missing calls are not supported by garud_h")?;
    let mut counts = FxMap::with_capacity_and_hasher(n_haplotypes, Default::default());
    let (h1, h12, h123, h2_h1) =
        identity_stats(&t, n_variants, n_haplotypes, 0, n_variants, &mut counts);
    Ok(Garud {
        h1,
        h12,
        h123,
        h2_h1,
    })
}

/// Moving-window Garud's H statistics. Transposes once and reuses contiguous column slices.
pub fn windowed_garud_h(
    haplotypes: &[i8],
    n_variants: usize,
    n_haplotypes: usize,
    size: usize,
    step: usize,
) -> Result<Vec<Garud>> {
    validate_matrix(haplotypes, n_variants, n_haplotypes)?;
    if size == 0 || step == 0 {
        return Err("window size and step must be positive".into());
    }
    if n_variants < size {
        if haplotypes.iter().any(|&v| v < 0) {
            return Err("missing calls are not supported by garud_h".into());
        }
        return Ok(Vec::new());
    }
    let t = transpose_checked(haplotypes, n_variants, n_haplotypes)
        .ok_or("missing calls are not supported by garud_h")?;
    let n_win = (n_variants - size) / step + 1;
    let pb = crate::progress::Task::bar(n_win as u64, "windowed_garud_h", "windows");
    #[cfg(feature = "parallel")]
    if n_win >= 16 {
        use rayon::prelude::*;
        let out: Vec<Garud> = (0..n_win)
            .into_par_iter()
            .map_init(
                || FxMap::with_capacity_and_hasher(n_haplotypes, Default::default()),
                |counts, wi| {
                    let start = wi * step;
                    let (h1, h12, h123, h2_h1) =
                        identity_stats(&t, n_variants, n_haplotypes, start, start + size, counts);
                    pb.inc(1);
                    Garud {
                        h1,
                        h12,
                        h123,
                        h2_h1,
                    }
                },
            )
            .collect();
        return Ok(out);
    }
    let mut out = Vec::with_capacity(n_win);
    let mut counts = FxMap::with_capacity_and_hasher(n_haplotypes, Default::default());
    for wi in 0..n_win {
        let start = wi * step;
        let (h1, h12, h123, h2_h1) = identity_stats(
            &t,
            n_variants,
            n_haplotypes,
            start,
            start + size,
            &mut counts,
        );
        pb.inc(1);
        out.push(Garud {
            h1,
            h12,
            h123,
            h2_h1,
        });
    }
    Ok(out)
}

/// Garud's G (Harris, Garud & DeGiorgio 2018) over an unphased multilocus genotype dosage
/// matrix of shape `(n_variants, n_samples)`.
pub fn garud_g(dosages: &[i8], n_variants: usize, n_samples: usize) -> Result<GarudG> {
    validate_matrix(dosages, n_variants, n_samples)?;
    let t = transpose_checked(dosages, n_variants, n_samples)
        .ok_or("missing calls are not supported by garud_g")?;
    let mut counts = FxMap::with_capacity_and_hasher(n_samples, Default::default());
    let (g1, g12, g123, g2_g1) =
        identity_stats(&t, n_variants, n_samples, 0, n_variants, &mut counts);
    Ok(GarudG {
        g1,
        g12,
        g123,
        g2_g1,
    })
}

/// Moving-window Garud's G statistics over an unphased multilocus genotype dosage matrix.
pub fn windowed_garud_g(
    dosages: &[i8],
    n_variants: usize,
    n_samples: usize,
    size: usize,
    step: usize,
) -> Result<Vec<GarudG>> {
    validate_matrix(dosages, n_variants, n_samples)?;
    if size == 0 || step == 0 {
        return Err("window size and step must be positive".into());
    }
    if n_variants < size {
        if dosages.iter().any(|&v| v < 0) {
            return Err("missing calls are not supported by garud_g".into());
        }
        return Ok(Vec::new());
    }
    let t = transpose_checked(dosages, n_variants, n_samples)
        .ok_or("missing calls are not supported by garud_g")?;
    let n_win = (n_variants - size) / step + 1;
    let pb = crate::progress::Task::bar(n_win as u64, "windowed_garud_g", "windows");
    #[cfg(feature = "parallel")]
    if n_win >= 16 {
        use rayon::prelude::*;
        let out: Vec<GarudG> = (0..n_win)
            .into_par_iter()
            .map_init(
                || FxMap::with_capacity_and_hasher(n_samples, Default::default()),
                |counts, wi| {
                    let start = wi * step;
                    let (g1, g12, g123, g2_g1) =
                        identity_stats(&t, n_variants, n_samples, start, start + size, counts);
                    pb.inc(1);
                    GarudG {
                        g1,
                        g12,
                        g123,
                        g2_g1,
                    }
                },
            )
            .collect();
        return Ok(out);
    }
    let mut out = Vec::with_capacity(n_win);
    let mut counts = FxMap::with_capacity_and_hasher(n_samples, Default::default());
    for wi in 0..n_win {
        let start = wi * step;
        let (g1, g12, g123, g2_g1) =
            identity_stats(&t, n_variants, n_samples, start, start + size, &mut counts);
        pb.inc(1);
        out.push(GarudG {
            g1,
            g12,
            g123,
            g2_g1,
        });
    }
    Ok(out)
}

#[inline]
fn hudson_pair(a: &Counts, b: &Counts) -> Option<(f64, f64)> {
    let pa = a.within()?;
    let pb = b.within()?;
    let d = a.between(b)?;
    Some((d - 0.5 * (pa + pb), d))
}

/// Population Branch Statistic (PBS) for population 1 relative to populations 2 and 3,
/// matching `scikit-allel.pbs`.
pub fn pbs(
    ac1: &[Counts],
    ac2: &[Counts],
    ac3: &[Counts],
    window_size: usize,
    step: usize,
    normed: bool,
) -> Result<Vec<f64>> {
    let n = ac1.len();
    if ac2.len() != n || ac3.len() != n {
        return Err("allele count arrays must have equal length".into());
    }
    if window_size == 0 || step == 0 {
        return Err("window size and step must be positive".into());
    }
    if n < window_size {
        return Ok(Vec::new());
    }
    // Precompute per-site Hudson numerator and denominator prefix sums for all three pairs.
    let mut pref = vec![[0.0f64; 6]; n + 1];
    for i in 0..n {
        let mut cur = pref[i];
        if let Some((num, den)) = hudson_pair(&ac1[i], &ac2[i]) {
            cur[0] += num;
            cur[1] += den;
        }
        if let Some((num, den)) = hudson_pair(&ac1[i], &ac3[i]) {
            cur[2] += num;
            cur[3] += den;
        }
        if let Some((num, den)) = hudson_pair(&ac2[i], &ac3[i]) {
            cur[4] += num;
            cur[5] += den;
        }
        pref[i + 1] = cur;
    }
    let transform = |num: f64, den: f64| -> f64 {
        if den <= 0.0 {
            return f64::NAN;
        }
        let fst = (num / den).clamp(0.0, 0.99999);
        -(1.0 - fst).ln()
    };
    let mut out = Vec::with_capacity((n - window_size) / step + 1);
    let mut start = 0;
    while start + window_size <= n {
        let stop = start + window_size;
        let a = pref[start];
        let b = pref[stop];
        let t12 = transform(b[0] - a[0], b[1] - a[1]);
        let t13 = transform(b[2] - a[2], b[3] - a[3]);
        let t23 = transform(b[4] - a[4], b[5] - a[5]);
        let mut val = 0.5 * (t12 + t13 - t23);
        if normed {
            val /= 1.0 + 0.5 * (t12 + t13 + t23);
        }
        out.push(val);
        start += step;
    }
    Ok(out)
}

/// Partition each active equivalence class by the allele value at `row`.
/// Uses an in-place two-pointer split for binary rows and sorting for multiallelic rows.
#[inline]
fn split_groups(
    row: &[i8],
    order: &mut [usize],
    groups: &mut Vec<(usize, usize)>,
    next_groups: &mut Vec<(usize, usize)>,
) -> u64 {
    next_groups.clear();
    let mut pairs = 0u64;
    for &(lo, hi) in groups.iter() {
        let slice = &mut order[lo..hi];
        let binary = slice.iter().all(|&h| {
            let v = row[h];
            v == 0 || v == 1
        });
        if binary {
            let mut left = 0usize;
            let mut right = slice.len();
            while left < right {
                if row[slice[left]] == 0 {
                    left += 1;
                } else {
                    right -= 1;
                    slice.swap(left, right);
                }
            }
            if left >= 2 {
                let len = left as u64;
                pairs += len * (len - 1) / 2;
                next_groups.push((lo, lo + left));
            }
            let rlen = slice.len() - left;
            if rlen >= 2 {
                let len = rlen as u64;
                pairs += len * (len - 1) / 2;
                next_groups.push((lo + left, hi));
            }
        } else {
            slice.sort_unstable_by_key(|&h| row[h]);
            let mut s = 0usize;
            while s < slice.len() {
                let val = row[slice[s]];
                let mut e = s + 1;
                while e < slice.len() && row[slice[e]] == val {
                    e += 1;
                }
                let len = (e - s) as u64;
                if len >= 2 {
                    pairs += len * (len - 1) / 2;
                    next_groups.push((lo + s, lo + e));
                }
                s = e;
            }
        }
    }
    std::mem::swap(groups, next_groups);
    pairs
}

/// Extended Haplotype Homozygosity decay along rows starting from row 0,
/// matching `scikit-allel.ehh_decay`.
pub fn ehh_decay(
    haplotypes: &[i8],
    n_variants: usize,
    n_haplotypes: usize,
    truncate: bool,
) -> Result<Vec<f64>> {
    validate_matrix(haplotypes, n_variants, n_haplotypes)?;
    if haplotypes.iter().any(|&v| v < 0) {
        return Err("missing calls are not supported by ehh_decay".into());
    }
    if n_haplotypes < 2 || n_variants == 0 {
        return Ok(vec![0.0; if truncate { 0 } else { n_variants }]);
    }
    let total_pairs = ((n_haplotypes as u64) * ((n_haplotypes - 1) as u64) / 2) as f64;
    let mut order: Vec<usize> = (0..n_haplotypes).collect();
    let mut groups = vec![(0usize, n_haplotypes)];
    let mut next_groups = Vec::new();
    let mut out = if truncate {
        Vec::new()
    } else {
        vec![0.0f64; n_variants]
    };
    for r in 0..n_variants {
        if groups.is_empty() {
            break;
        }
        let row = &haplotypes[r * n_haplotypes..(r + 1) * n_haplotypes];
        let pairs = split_groups(row, &mut order, &mut groups, &mut next_groups);
        let ehh = (pairs as f64) / total_pairs;
        if truncate {
            if pairs == 0 {
                break;
            }
            out.push(ehh);
        } else {
            out[r] = ehh;
        }
    }
    Ok(out)
}

/// Parameters controlling XP-EHH integration (matching `scikit-allel.xpehh`).
#[derive(Clone, Copy, Debug)]
pub struct XpehhOptions<'a> {
    pub map_pos: Option<&'a [f64]>,
    pub min_ehh: f64,
    pub include_edges: bool,
    pub gap_scale: Option<f64>,
    pub max_gap: Option<f64>,
    pub callable: Callable<'a>,
}

impl Default for XpehhOptions<'_> {
    fn default() -> Self {
        Self {
            map_pos: None,
            min_ehh: 0.05,
            include_edges: false,
            gap_scale: Some(20_000.0),
            max_gap: Some(200_000.0),
            callable: Callable::All,
        }
    }
}

fn accessible_bases(callable: Callable<'_>, start: u64, end_exclusive: u64) -> u64 {
    if end_exclusive <= start {
        return 0;
    }
    let end = end_exclusive - 1;
    match callable {
        Callable::All => end - start + 1,
        Callable::Intervals(ranges) => ranges[ranges.partition_point(|&(_, b)| b < start)..]
            .iter()
            .take_while(|&&(a, _)| a <= end)
            .map(|&(a, b)| b.min(end) - a.max(start) + 1)
            .sum(),
    }
}

fn compute_ihh_gaps(positions: &[u64], options: XpehhOptions<'_>) -> Result<Vec<f64>> {
    let n = positions.len();
    if n < 2 {
        return Ok(Vec::new());
    }
    if positions.windows(2).any(|w| w[1] <= w[0]) {
        return Err("positions must be strictly increasing".into());
    }
    if let Some(m) = options.map_pos {
        if m.len() != n {
            return Err("map_pos length must match positions".into());
        }
        if m.iter().any(|x| !x.is_finite()) || m.windows(2).any(|w| w[1] < w[0]) {
            return Err("map_pos must be finite and non-decreasing".into());
        }
    }
    options.callable.validate()?;
    let mut gaps = Vec::with_capacity(n - 1);
    for i in 1..n {
        let phys = (positions[i] - positions[i - 1]) as f64;
        let mut gap = match options.map_pos {
            Some(m) => m[i] - m[i - 1],
            None => phys,
        };
        if matches!(options.callable, Callable::Intervals(_)) {
            let acc = accessible_bases(options.callable, positions[i - 1], positions[i]) as f64;
            gap *= acc / phys;
        } else if let Some(scale) = options.gap_scale
            && scale > 0.0
            && phys > scale
        {
            gap *= scale / phys;
        }
        if let Some(max_gap) = options.max_gap
            && max_gap > 0.0
            && phys > max_gap
        {
            gap = -1.0;
        }
        gaps.push(gap);
    }
    Ok(gaps)
}

/// Bit-parallel `ihh_scan` for binary (0/1) haplotypes.
/// Each row is packed into `words` `u64` words; splitting an equivalence class
/// is just bitwise AND/ANDNOT + hardware `count_ones`.
fn ihh_scan_bitset(
    packed: &[u64],
    words: usize,
    n_variants: usize,
    n_haplotypes: usize,
    gaps: &[f64],
    forward: bool,
    options: XpehhOptions<'_>,
) -> Vec<f64> {
    let min_ehh = options.min_ehh;
    let include_edges = options.include_edges;
    let mut out = vec![f64::NAN; n_variants];
    if n_haplotypes < 2 || n_variants == 0 {
        return out;
    }
    let total_pairs = ((n_haplotypes as u64) * ((n_haplotypes - 1) as u64) / 2) as f64;
    let all_mask = all_hap_mask(n_haplotypes, words);
    // Flat pool of active group bitmasks (length = n_active * words).
    let init_cap = n_haplotypes.min(64).saturating_mul(words);
    let mut groups: Vec<u64> = Vec::with_capacity(init_cap);
    let mut next_groups: Vec<u64> = Vec::with_capacity(init_cap);

    for (i, slot) in out.iter_mut().enumerate().take(n_variants) {
        groups.clear();
        groups.extend_from_slice(&all_mask);
        let core_row = if forward { i } else { n_variants - 1 - i };
        let row0 = &packed[core_row * words..(core_row + 1) * words];
        let mut prev_ehh =
            (bit_split_once(row0, &mut groups, &mut next_groups, words) as f64) / total_pairs;
        if prev_ehh < min_ehh {
            *slot = 0.0;
            continue;
        }
        let mut sum = 0.0f64;
        let mut reached = false;
        for k in 0..i {
            let gap = if forward {
                gaps[i - 1 - k]
            } else {
                gaps[n_variants - 1 - i + k]
            };
            if gap < 0.0 {
                sum = f64::NAN;
                reached = true;
                break;
            }
            let r = if forward {
                i - 1 - k
            } else {
                n_variants - 1 - i + 1 + k
            };
            let row = &packed[r * words..(r + 1) * words];
            let cur_ehh = if groups.is_empty() {
                0.0
            } else {
                (bit_split_once(row, &mut groups, &mut next_groups, words) as f64) / total_pairs
            };
            sum += 0.5 * (prev_ehh + cur_ehh) * gap;
            prev_ehh = cur_ehh;
            if cur_ehh < min_ehh {
                reached = true;
                break;
            }
        }
        if reached || include_edges {
            *slot = sum;
        }
    }
    if forward {
        out
    } else {
        out.reverse();
        out
    }
}

/// SWAR 64-bit multiply binary haplotype row packer
/// (discovered with `ideavolve`, task `selection_pack_binary`).
#[inline]
fn pack_binary_row(row: &[i8], dst: &mut [u64]) -> bool {
    let words = row.len().div_ceil(64);
    assert!(
        dst.len() >= words,
        "binary packing destination buffer too short"
    );

    #[cfg(target_arch = "aarch64")]
    {
        const INVALID_MASK: u64 = 0xfefefefefefefefe;
        const PACK_MULTIPLIER: u64 = 0x0102040810204080;
        const BLOCK: usize = 256;

        let row_ptr = row.as_ptr().cast::<u8>();
        let dst_ptr = dst.as_mut_ptr();
        let mut h = 0usize;
        let mut w = 0usize;

        while row.len() - h >= BLOCK {
            let mut invalid = 0u64;

            for _ in 0..(BLOCK / 64) {
                // SAFETY: `row.len() - h >= BLOCK >= 64` ensures all 8 unaligned u64 loads
                // are in bounds, and `dst.len() >= words` ensures `dst_ptr.add(w)` is in bounds.
                let b0 = u64::from_le(unsafe { row_ptr.add(h).cast::<u64>().read_unaligned() });
                let b1 = u64::from_le(unsafe { row_ptr.add(h + 8).cast::<u64>().read_unaligned() });
                let b2 =
                    u64::from_le(unsafe { row_ptr.add(h + 16).cast::<u64>().read_unaligned() });
                let b3 =
                    u64::from_le(unsafe { row_ptr.add(h + 24).cast::<u64>().read_unaligned() });
                let b4 =
                    u64::from_le(unsafe { row_ptr.add(h + 32).cast::<u64>().read_unaligned() });
                let b5 =
                    u64::from_le(unsafe { row_ptr.add(h + 40).cast::<u64>().read_unaligned() });
                let b6 =
                    u64::from_le(unsafe { row_ptr.add(h + 48).cast::<u64>().read_unaligned() });
                let b7 =
                    u64::from_le(unsafe { row_ptr.add(h + 56).cast::<u64>().read_unaligned() });

                invalid |= (b0 | b1 | b2 | b3 | b4 | b5 | b6 | b7) & INVALID_MASK;

                let packed = (b0.wrapping_mul(PACK_MULTIPLIER) >> 56)
                    | ((b1.wrapping_mul(PACK_MULTIPLIER) >> 56) << 8)
                    | ((b2.wrapping_mul(PACK_MULTIPLIER) >> 56) << 16)
                    | ((b3.wrapping_mul(PACK_MULTIPLIER) >> 56) << 24)
                    | ((b4.wrapping_mul(PACK_MULTIPLIER) >> 56) << 32)
                    | ((b5.wrapping_mul(PACK_MULTIPLIER) >> 56) << 40)
                    | ((b6.wrapping_mul(PACK_MULTIPLIER) >> 56) << 48)
                    | ((b7.wrapping_mul(PACK_MULTIPLIER) >> 56) << 56);

                // SAFETY: `w < words <= dst.len()`.
                unsafe {
                    dst_ptr.add(w).write(packed);
                }

                h += 64;
                w += 1;
            }

            if invalid != 0 {
                return false;
            }
        }

        while row.len() - h >= 64 {
            // SAFETY: Loop guard ensures `row[h..h + 64]` and `dst[w]` are in bounds.
            let b0 = u64::from_le(unsafe { row_ptr.add(h).cast::<u64>().read_unaligned() });
            let b1 = u64::from_le(unsafe { row_ptr.add(h + 8).cast::<u64>().read_unaligned() });
            let b2 = u64::from_le(unsafe { row_ptr.add(h + 16).cast::<u64>().read_unaligned() });
            let b3 = u64::from_le(unsafe { row_ptr.add(h + 24).cast::<u64>().read_unaligned() });
            let b4 = u64::from_le(unsafe { row_ptr.add(h + 32).cast::<u64>().read_unaligned() });
            let b5 = u64::from_le(unsafe { row_ptr.add(h + 40).cast::<u64>().read_unaligned() });
            let b6 = u64::from_le(unsafe { row_ptr.add(h + 48).cast::<u64>().read_unaligned() });
            let b7 = u64::from_le(unsafe { row_ptr.add(h + 56).cast::<u64>().read_unaligned() });

            if ((b0 | b1 | b2 | b3 | b4 | b5 | b6 | b7) & INVALID_MASK) != 0 {
                return false;
            }

            let packed = (b0.wrapping_mul(PACK_MULTIPLIER) >> 56)
                | ((b1.wrapping_mul(PACK_MULTIPLIER) >> 56) << 8)
                | ((b2.wrapping_mul(PACK_MULTIPLIER) >> 56) << 16)
                | ((b3.wrapping_mul(PACK_MULTIPLIER) >> 56) << 24)
                | ((b4.wrapping_mul(PACK_MULTIPLIER) >> 56) << 32)
                | ((b5.wrapping_mul(PACK_MULTIPLIER) >> 56) << 40)
                | ((b6.wrapping_mul(PACK_MULTIPLIER) >> 56) << 48)
                | ((b7.wrapping_mul(PACK_MULTIPLIER) >> 56) << 56);

            // SAFETY: `w < words <= dst.len()`.
            unsafe {
                dst_ptr.add(w).write(packed);
            }

            h += 64;
            w += 1;
        }

        if h < row.len() {
            let count = row.len() - h;
            let mut packed = 0u64;
            let mut invalid = 0u64;
            let mut offset = 0usize;

            while count - offset >= 8 {
                // SAFETY: `h + offset + 8 <= row.len()`.
                let bytes =
                    u64::from_le(unsafe { row_ptr.add(h + offset).cast::<u64>().read_unaligned() });
                invalid |= bytes & INVALID_MASK;
                packed |= (bytes.wrapping_mul(PACK_MULTIPLIER) >> 56) << offset;
                offset += 8;
            }

            while offset < count {
                // SAFETY: `h + offset < row.len()`.
                let value = unsafe { *row_ptr.add(h + offset) };
                if value > 1 {
                    return false;
                }
                packed |= (value as u64) << offset;
                offset += 1;
            }

            if invalid != 0 {
                return false;
            }

            // SAFETY: `w == words - 1 < dst.len()`.
            unsafe {
                dst_ptr.add(w).write(packed);
            }
        }

        true
    }

    #[cfg(not(target_arch = "aarch64"))]
    {
        for word in &mut dst[..words] {
            *word = 0;
        }

        for (h, &value) in row.iter().enumerate() {
            if value == 1 {
                dst[h / 64] |= 1u64 << (h % 64);
            } else if value != 0 {
                return false;
            }
        }

        true
    }
}

fn pack_binary(
    haplotypes: &[i8],
    n_variants: usize,
    n_haplotypes: usize,
) -> Option<(Vec<u64>, usize)> {
    let words = n_haplotypes.div_ceil(64);
    let mut out = vec![0u64; n_variants * words];
    for r in 0..n_variants {
        let row = &haplotypes[r * n_haplotypes..(r + 1) * n_haplotypes];
        let dst = &mut out[r * words..(r + 1) * words];
        if !pack_binary_row(row, dst) {
            return None;
        }
    }
    Some((out, words))
}

/// Integrate EHH backward from each variant `i` to `0` (matching `allel.stats.selection.ihh_scan`).
fn ihh_scan(
    haplotypes: &[i8],
    n_variants: usize,
    n_haplotypes: usize,
    gaps: &[f64],
    forward: bool,
    min_ehh: f64,
    include_edges: bool,
) -> Vec<f64> {
    let mut out = vec![f64::NAN; n_variants];
    if n_haplotypes < 2 || n_variants == 0 {
        return out;
    }
    let total_pairs = ((n_haplotypes as u64) * ((n_haplotypes - 1) as u64) / 2) as f64;
    let mut order = vec![0usize; n_haplotypes];
    let mut groups = Vec::with_capacity(n_haplotypes);
    let mut next_groups = Vec::with_capacity(n_haplotypes);

    for i in 0..n_variants {
        for (idx, slot) in order.iter_mut().enumerate() {
            *slot = idx;
        }
        groups.clear();
        groups.push((0usize, n_haplotypes));

        let core_row = if forward { i } else { n_variants - 1 - i };
        let row0 = &haplotypes[core_row * n_haplotypes..(core_row + 1) * n_haplotypes];
        let mut prev_ehh =
            (split_groups(row0, &mut order, &mut groups, &mut next_groups) as f64) / total_pairs;
        if prev_ehh < min_ehh {
            out[i] = 0.0;
            continue;
        }
        let mut sum = 0.0f64;
        let mut reached = false;
        for k in 0..i {
            let gap = if forward {
                gaps[i - 1 - k]
            } else {
                gaps[n_variants - 1 - i + k]
            };
            if gap < 0.0 {
                sum = f64::NAN;
                reached = true;
                break;
            }
            let r = if forward {
                i - 1 - k
            } else {
                n_variants - 1 - i + 1 + k
            };
            let row = &haplotypes[r * n_haplotypes..(r + 1) * n_haplotypes];
            let cur_ehh = if groups.is_empty() {
                0.0
            } else {
                (split_groups(row, &mut order, &mut groups, &mut next_groups) as f64) / total_pairs
            };
            sum += 0.5 * (prev_ehh + cur_ehh) * gap;
            prev_ehh = cur_ehh;
            if cur_ehh < min_ehh {
                reached = true;
                break;
            }
        }
        if reached || include_edges {
            out[i] = sum;
        }
    }
    if forward {
        out
    } else {
        out.reverse();
        out
    }
}

/// Unstandardized cross-population extended haplotype homozygosity (`ln(iHH1 / iHH2)`),
/// matching `scikit-allel.xpehh`.
pub fn xpehh(
    h1: &[i8],
    h2: &[i8],
    n_h1: usize,
    n_h2: usize,
    positions: &[u64],
    options: XpehhOptions<'_>,
) -> Result<Vec<f64>> {
    let n_variants = positions.len();
    validate_matrix(h1, n_variants, n_h1)?;
    validate_matrix(h2, n_variants, n_h2)?;
    if h1.iter().any(|&v| v < 0) || h2.iter().any(|&v| v < 0) {
        return Err("missing calls are not supported by xpehh".into());
    }
    let gaps = compute_ihh_gaps(positions, options)?;
    let _pb = crate::progress::Task::spinner("xpehh", "sites");

    let p1 = pack_binary(h1, n_variants, n_h1);
    let p2 = pack_binary(h2, n_variants, n_h2);
    let run_one =
        |h: &[i8], packed: Option<&(Vec<u64>, usize)>, nh: usize, forward: bool| -> Vec<f64> {
            if let Some((bits, words)) = packed {
                ihh_scan_bitset(bits, *words, n_variants, nh, &gaps, forward, options)
            } else {
                ihh_scan(
                    h,
                    n_variants,
                    nh,
                    &gaps,
                    forward,
                    options.min_ehh,
                    options.include_edges,
                )
            }
        };

    #[cfg(feature = "parallel")]
    let ((ihh1_fwd, ihh1_rev), (ihh2_fwd, ihh2_rev)) = rayon::join(
        || {
            rayon::join(
                || run_one(h1, p1.as_ref(), n_h1, true),
                || run_one(h1, p1.as_ref(), n_h1, false),
            )
        },
        || {
            rayon::join(
                || run_one(h2, p2.as_ref(), n_h2, true),
                || run_one(h2, p2.as_ref(), n_h2, false),
            )
        },
    );

    #[cfg(not(feature = "parallel"))]
    let (ihh1_fwd, ihh1_rev, ihh2_fwd, ihh2_rev) = (
        run_one(h1, p1.as_ref(), n_h1, true),
        run_one(h1, p1.as_ref(), n_h1, false),
        run_one(h2, p2.as_ref(), n_h2, true),
        run_one(h2, p2.as_ref(), n_h2, false),
    );

    let mut scores = Vec::with_capacity(n_variants);
    for i in 0..n_variants {
        let i1 = ihh1_fwd[i] + ihh1_rev[i];
        let i2 = ihh2_fwd[i] + ihh2_rev[i];
        scores.push((i1 / i2).ln());
    }
    Ok(scores)
}

/// Unbiased haplotype diversity `(n / (n - 1)) * (1 - sum f_i^2)` (Nei & Tajima 1981),
/// matching `scikit-allel.haplotype_diversity`.
pub fn haplotype_diversity(
    haplotypes: &[i8],
    n_variants: usize,
    n_haplotypes: usize,
) -> Result<f64> {
    validate_matrix(haplotypes, n_variants, n_haplotypes)?;
    if n_haplotypes < 2 {
        return Ok(f64::NAN);
    }
    let t = transpose(haplotypes, n_variants, n_haplotypes);
    let mut counts: FxMap<&[u8], u64> =
        FxMap::with_capacity_and_hasher(n_haplotypes, Default::default());
    for c in 0..n_haplotypes {
        *counts
            .entry(&t[c * n_variants..(c + 1) * n_variants])
            .or_insert(0) += 1;
    }
    let nf = n_haplotypes as f64;
    let h1: f64 = counts
        .into_values()
        .map(|v| {
            let f = (v as f64) / nf;
            f * f
        })
        .sum();
    Ok((nf / (nf - 1.0)) * (1.0 - h1))
}

/// Moving-window haplotype diversity matching `scikit-allel.windowed_haplotype_diversity`.
pub fn windowed_haplotype_diversity(
    haplotypes: &[i8],
    n_variants: usize,
    n_haplotypes: usize,
    size: usize,
    step: usize,
) -> Result<Vec<f64>> {
    validate_matrix(haplotypes, n_variants, n_haplotypes)?;
    if size == 0 || step == 0 {
        return Err("window size and step must be positive".into());
    }
    if n_variants < size {
        return Ok(Vec::new());
    }
    let t = transpose(haplotypes, n_variants, n_haplotypes);
    let n_win = (n_variants - size) / step + 1;
    let nf = n_haplotypes as f64;
    let scale = if n_haplotypes >= 2 {
        nf / (nf - 1.0)
    } else {
        return Ok(vec![f64::NAN; n_win]);
    };
    let inv_nf = 1.0 / nf;
    #[cfg(feature = "parallel")]
    if n_win >= 16 {
        use rayon::prelude::*;
        let out: Vec<f64> = (0..n_win)
            .into_par_iter()
            .map_init(
                || FxMap::with_capacity_and_hasher(n_haplotypes, Default::default()),
                |counts, wi| {
                    let start = wi * step;
                    counts.clear();
                    for c in 0..n_haplotypes {
                        *counts
                            .entry(&t[c * n_variants + start..c * n_variants + start + size])
                            .or_insert(0u64) += 1;
                    }
                    let h1: f64 = counts
                        .values()
                        .map(|&v| {
                            let f = (v as f64) * inv_nf;
                            f * f
                        })
                        .sum();
                    scale * (1.0 - h1)
                },
            )
            .collect();
        return Ok(out);
    }
    let mut out = Vec::with_capacity(n_win);
    let mut counts: FxMap<&[u8], u64> =
        FxMap::with_capacity_and_hasher(n_haplotypes, Default::default());
    for wi in 0..n_win {
        let start = wi * step;
        counts.clear();
        for c in 0..n_haplotypes {
            *counts
                .entry(&t[c * n_variants + start..c * n_variants + start + size])
                .or_insert(0) += 1;
        }
        let h1: f64 = counts
            .values()
            .map(|&v| {
                let f = (v as f64) * inv_nf;
                f * f
            })
            .sum();
        out.push(scale * (1.0 - h1));
    }
    Ok(out)
}

/// Global z-score standardization `(x - mean) / std`, ignoring NaNs.
///
/// Uses an overflow-safe max-abs scaled NEON kernel on `aarch64` (discovered with
/// `ideavolve`, task `selection_standardize`, 1.53x holdout).
pub fn standardize(scores: &[f64]) -> Vec<f64> {
    #[cfg(target_arch = "aarch64")]
    {
        use core::arch::aarch64::*;
        const BLOCK: usize = 8;
        let len = scores.len();
        let ptr = scores.as_ptr();
        // SAFETY: vector loads/stores only occur when at least `BLOCK = 8` elements
        // remain; scalar tails access in-bounds elements and initialize every output slot.
        unsafe {
            let zero = vdupq_n_f64(0.0);
            let max_vec = vdupq_n_f64(f64::MAX);
            let mut scale = 0.0f64;
            let mut i = 0usize;
            while len - i >= BLOCK {
                for j in 0..4 {
                    let x = vld1q_f64(ptr.add(i + j * 2));
                    let mask = vcleq_f64(vabsq_f64(x), max_vec);
                    scale = scale.max(vmaxvq_f64(vbslq_f64(mask, vabsq_f64(x), zero)));
                }
                i += BLOCK;
            }
            while i < len {
                let x = *ptr.add(i);
                if x.is_finite() {
                    scale = scale.max(x.abs());
                }
                i += 1;
            }
            if scale == 0.0 {
                return vec![f64::NAN; len];
            }
            let scale_vec = vdupq_n_f64(scale);
            let mut anchor = 0.0f64;
            for k in 0..len {
                let x = *ptr.add(k);
                if x.is_finite() {
                    anchor = x / scale;
                    break;
                }
            }
            let anchor_vec = vdupq_n_f64(anchor);
            let ones = vdupq_n_u64(1);
            let mut sums = [zero; 4];
            let mut counts = [vdupq_n_u64(0); 4];
            let mut tail_sum = 0.0f64;
            let mut tail_count = 0usize;
            i = 0;
            while len - i >= BLOCK {
                for j in 0..4 {
                    let x = vld1q_f64(ptr.add(i + j * 2));
                    let mask = vcleq_f64(vabsq_f64(x), max_vec);
                    let normalized = vdivq_f64(x, scale_vec);
                    sums[j] = vaddq_f64(
                        sums[j],
                        vbslq_f64(mask, vsubq_f64(normalized, anchor_vec), zero),
                    );
                    counts[j] = vaddq_u64(counts[j], vandq_u64(mask, ones));
                }
                i += BLOCK;
            }
            while i < len {
                let x = *ptr.add(i);
                if x.is_finite() {
                    tail_sum += x / scale - anchor;
                    tail_count += 1;
                }
                i += 1;
            }
            let mut count = tail_count;
            let mut sum_vec = zero;
            for j in 0..4 {
                count += vaddvq_u64(counts[j]) as usize;
                sum_vec = vaddq_f64(sum_vec, sums[j]);
            }
            if count == 0 {
                return vec![f64::NAN; len];
            }
            let mean = anchor + (vaddvq_f64(sum_vec) + tail_sum) / count as f64;
            let mean_vec = vdupq_n_f64(mean);
            let mut squares = [zero; 4];
            let mut tail_square = 0.0f64;
            i = 0;
            while len - i >= BLOCK {
                for (j, sq) in squares.iter_mut().enumerate() {
                    let x = vld1q_f64(ptr.add(i + j * 2));
                    let mask = vcleq_f64(vabsq_f64(x), max_vec);
                    let d = vbslq_f64(mask, vsubq_f64(vdivq_f64(x, scale_vec), mean_vec), zero);
                    *sq = vfmaq_f64(*sq, d, d);
                }
                i += BLOCK;
            }
            while i < len {
                let x = *ptr.add(i);
                if x.is_finite() {
                    let d = x / scale - mean;
                    tail_square += d * d;
                }
                i += 1;
            }
            let mut square_vec = zero;
            for sq in squares {
                square_vec = vaddq_f64(square_vec, sq);
            }
            let std = ((vaddvq_f64(square_vec) + tail_square) / count as f64).sqrt();
            if std <= 0.0 || !std.is_finite() {
                return vec![f64::NAN; len];
            }
            let mut output = vec![0.0f64; len];
            let out = output.as_mut_ptr();
            let inv_std = vdupq_n_f64(1.0 / std);
            let nan_vec = vdupq_n_f64(f64::NAN);
            i = 0;
            while len - i >= BLOCK {
                for j in 0..4 {
                    let x = vld1q_f64(ptr.add(i + j * 2));
                    let mask = vcleq_f64(vabsq_f64(x), max_vec);
                    let y = vmulq_f64(vsubq_f64(vdivq_f64(x, scale_vec), mean_vec), inv_std);
                    vst1q_f64(out.add(i + j * 2), vbslq_f64(mask, y, nan_vec));
                }
                i += BLOCK;
            }
            while i < len {
                let x = *ptr.add(i);
                *out.add(i) = if x.is_finite() {
                    (x / scale - mean) / std
                } else {
                    f64::NAN
                };
                i += 1;
            }
            output
        }
    }

    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") {
            #[target_feature(enable = "avx2")]
            unsafe fn standardize_avx2(scores: &[f64]) -> Vec<f64> {
                use core::arch::x86_64::*;
                let len = scores.len();
                let ptr = scores.as_ptr();
                let zero = _mm256_setzero_pd();
                let max_v = _mm256_set1_pd(f64::MAX);
                let abs_mask = _mm256_castsi256_pd(_mm256_set1_epi64x(0x7fff_ffff_ffff_ffff));
                let mut scale = 0.0f64;
                let mut i = 0usize;
                // SAFETY: all loads stay inside `0..len`.
                unsafe {
                    while len - i >= 4 {
                        let x = _mm256_loadu_pd(ptr.add(i));
                        let ax = _mm256_and_pd(x, abs_mask);
                        let m = _mm256_cmp_pd::<_CMP_LE_OQ>(ax, max_v);
                        let fx = _mm256_and_pd(ax, m);
                        let mut lanes = [0.0f64; 4];
                        _mm256_storeu_pd(lanes.as_mut_ptr(), fx);
                        for &lv in &lanes {
                            scale = scale.max(lv);
                        }
                        i += 4;
                    }
                    while i < len {
                        let x = *ptr.add(i);
                        if x.is_finite() {
                            scale = scale.max(x.abs());
                        }
                        i += 1;
                    }
                    if scale == 0.0 {
                        return vec![f64::NAN; len];
                    }
                    let scale_v = _mm256_set1_pd(scale);
                    let mut anchor = 0.0f64;
                    for k in 0..len {
                        let x = *ptr.add(k);
                        if x.is_finite() {
                            anchor = x / scale;
                            break;
                        }
                    }
                    let anchor_v = _mm256_set1_pd(anchor);
                    let mut sum_v = zero;
                    let mut cnt_v = _mm256_setzero_si256();
                    let mut tail_sum = 0.0f64;
                    let mut tail_cnt = 0usize;
                    i = 0;
                    while len - i >= 4 {
                        let x = _mm256_loadu_pd(ptr.add(i));
                        let ax = _mm256_and_pd(x, abs_mask);
                        let m = _mm256_cmp_pd::<_CMP_LE_OQ>(ax, max_v);
                        let norm = _mm256_sub_pd(_mm256_div_pd(x, scale_v), anchor_v);
                        sum_v = _mm256_add_pd(sum_v, _mm256_and_pd(norm, m));
                        cnt_v = _mm256_sub_epi64(cnt_v, _mm256_castpd_si256(m));
                        i += 4;
                    }
                    while i < len {
                        let x = *ptr.add(i);
                        if x.is_finite() {
                            tail_sum += x / scale - anchor;
                            tail_cnt += 1;
                        }
                        i += 1;
                    }
                    let mut sl = [0.0f64; 4];
                    let mut cl = [0u64; 4];
                    _mm256_storeu_pd(sl.as_mut_ptr(), sum_v);
                    _mm256_storeu_si256(cl.as_mut_ptr().cast::<__m256i>(), cnt_v);
                    let count = tail_cnt + cl.into_iter().sum::<u64>() as usize;
                    if count == 0 {
                        return vec![f64::NAN; len];
                    }
                    let mean = anchor + (sl.into_iter().sum::<f64>() + tail_sum) / count as f64;
                    let mean_v = _mm256_set1_pd(mean);
                    let mut sq_v = zero;
                    let mut tail_sq = 0.0f64;
                    i = 0;
                    while len - i >= 4 {
                        let x = _mm256_loadu_pd(ptr.add(i));
                        let ax = _mm256_and_pd(x, abs_mask);
                        let m = _mm256_cmp_pd::<_CMP_LE_OQ>(ax, max_v);
                        let d = _mm256_and_pd(_mm256_sub_pd(_mm256_div_pd(x, scale_v), mean_v), m);
                        sq_v = _mm256_add_pd(sq_v, _mm256_mul_pd(d, d));
                        i += 4;
                    }
                    while i < len {
                        let x = *ptr.add(i);
                        if x.is_finite() {
                            let d = x / scale - mean;
                            tail_sq += d * d;
                        }
                        i += 1;
                    }
                    let mut sql = [0.0f64; 4];
                    _mm256_storeu_pd(sql.as_mut_ptr(), sq_v);
                    let std = ((sql.into_iter().sum::<f64>() + tail_sq) / count as f64).sqrt();
                    if std <= 0.0 || !std.is_finite() {
                        return vec![f64::NAN; len];
                    }
                    let inv_std = _mm256_set1_pd(1.0 / std);
                    let nan_v = _mm256_set1_pd(f64::NAN);
                    let mut output = vec![0.0f64; len];
                    let out = output.as_mut_ptr();
                    i = 0;
                    while len - i >= 4 {
                        let x = _mm256_loadu_pd(ptr.add(i));
                        let ax = _mm256_and_pd(x, abs_mask);
                        let m = _mm256_cmp_pd::<_CMP_LE_OQ>(ax, max_v);
                        let y = _mm256_mul_pd(
                            _mm256_sub_pd(_mm256_div_pd(x, scale_v), mean_v),
                            inv_std,
                        );
                        _mm256_storeu_pd(out.add(i), _mm256_blendv_pd(nan_v, y, m));
                        i += 4;
                    }
                    while i < len {
                        let x = *ptr.add(i);
                        *out.add(i) = if x.is_finite() {
                            (x / scale - mean) / std
                        } else {
                            f64::NAN
                        };
                        i += 1;
                    }
                    output
                }
            }
            // SAFETY: runtime-verified `avx2` support above.
            return unsafe { standardize_avx2(scores) };
        }
    }

    #[cfg(not(target_arch = "aarch64"))]
    {
        let mut sum = 0.0f64;
        let mut n = 0usize;
        for &v in scores {
            if v.is_finite() {
                sum += v;
                n += 1;
            }
        }
        if n == 0 {
            return vec![f64::NAN; scores.len()];
        }
        let mean = sum / (n as f64);
        let var = scores
            .iter()
            .filter(|v| v.is_finite())
            .map(|&v| (v - mean) * (v - mean))
            .sum::<f64>()
            / (n as f64);
        let std = var.sqrt();
        scores
            .iter()
            .map(|&v| {
                if v.is_finite() && std > 0.0 {
                    (v - mean) / std
                } else {
                    f64::NAN
                }
            })
            .collect()
    }
}

/// Standardize selection scores (e.g. `iHS` or `nSL`) within alternate allele count bins.
pub fn standardize_by_allele_count(scores: &[f64], aac: &[u64]) -> Result<Vec<f64>> {
    if scores.len() != aac.len() {
        return Err("scores and allele counts must have equal length".into());
    }
    let mut bins: HashMap<u64, Vec<f64>> = HashMap::new();
    for (&s, &c) in scores.iter().zip(aac) {
        if s.is_finite() {
            bins.entry(c).or_default().push(s);
        }
    }
    let mut stats: HashMap<u64, (f64, f64)> = HashMap::with_capacity(bins.len());
    for (c, vals) in bins {
        let n = vals.len() as f64;
        let mean = vals.iter().sum::<f64>() / n;
        let std = (vals.iter().map(|&v| (v - mean) * (v - mean)).sum::<f64>() / n).sqrt();
        stats.insert(c, (mean, std));
    }
    Ok(scores
        .iter()
        .zip(aac)
        .map(|(&s, &c)| {
            if !s.is_finite() {
                return f64::NAN;
            }
            match stats.get(&c) {
                Some(&(mean, std)) if std > 0.0 => (s - mean) / std,
                _ => f64::NAN,
            }
        })
        .collect())
}

#[inline]
fn all_hap_mask(n_haplotypes: usize, words: usize) -> Vec<u64> {
    let mut all_mask = vec![u64::MAX; words];
    let tail = n_haplotypes % 64;
    if tail != 0 {
        all_mask[words - 1] = (1u64 << tail) - 1;
    }
    all_mask
}

/// Single-pass stack-buffered equivalence-class split for fixed word widths `W` (`<= 512` haplotypes).
#[inline(always)]
fn bit_split_fixed<const W: usize>(row: &[u64], src: &mut Vec<u64>, dst: &mut Vec<u64>) -> u64 {
    dst.clear();
    let mut pairs = 0u64;
    let r = &row[..W];
    for g in src.as_chunks::<W>().0 {
        let mut a = [0u64; W];
        let mut b = [0u64; W];
        let mut c0 = 0u32;
        let mut c1 = 0u32;
        for j in 0..W {
            let gv = g[j];
            let rv = r[j];
            let x = gv & !rv;
            let y = gv & rv;
            a[j] = x;
            b[j] = y;
            c0 += x.count_ones();
            c1 += y.count_ones();
        }
        if c0 >= 2 {
            let n = c0 as u64;
            pairs += n * (n - 1) / 2;
            dst.extend_from_slice(&a);
        }
        if c1 >= 2 {
            let n = c1 as u64;
            pairs += n * (n - 1) / 2;
            dst.extend_from_slice(&b);
        }
    }
    std::mem::swap(src, dst);
    pairs
}

/// Bit-parallel equivalence-class split with register-specialized paths for 1..=8 words (<=512 haplotypes).
#[inline]
fn bit_split_once(row: &[u64], src: &mut Vec<u64>, dst: &mut Vec<u64>, w: usize) -> u64 {
    match w {
        1 => return bit_split_fixed::<1>(row, src, dst),
        2 => return bit_split_fixed::<2>(row, src, dst),
        3 => return bit_split_fixed::<3>(row, src, dst),
        4 => return bit_split_fixed::<4>(row, src, dst),
        5 => return bit_split_fixed::<5>(row, src, dst),
        6 => return bit_split_fixed::<6>(row, src, dst),
        7 => return bit_split_fixed::<7>(row, src, dst),
        8 => return bit_split_fixed::<8>(row, src, dst),
        _ => {}
    }
    dst.clear();
    let mut pairs = 0u64;
    for g in src.chunks_exact(w) {
        let mut c0 = 0u32;
        let mut c1 = 0u32;
        for j in 0..w {
            let gv = g[j];
            let rv = row[j];
            c0 += (gv & !rv).count_ones();
            c1 += (gv & rv).count_ones();
        }
        if c0 >= 2 {
            let n = c0 as u64;
            pairs += n * (n - 1) / 2;
            if c1 == 0 {
                dst.extend_from_slice(g);
            } else {
                for j in 0..w {
                    dst.push(g[j] & !row[j]);
                }
            }
        }
        if c1 >= 2 {
            let n = c1 as u64;
            pairs += n * (n - 1) / 2;
            if c0 == 0 {
                dst.extend_from_slice(g);
            } else {
                for j in 0..w {
                    dst.push(g[j] & row[j]);
                }
            }
        }
    }
    std::mem::swap(src, dst);
    pairs
}

/// Scan mean shared-prefix length (`nSL`) over either a single allele subset or all haplotypes.
fn sl01_scan_bitset(
    packed: &[u64],
    words: usize,
    n_variants: usize,
    n_haplotypes: usize,
    forward: bool,
) -> (Vec<f64>, Vec<f64>) {
    let mut out0 = vec![f64::NAN; n_variants];
    let mut out1 = vec![f64::NAN; n_variants];
    let all_mask = all_hap_mask(n_haplotypes, words);
    let init_cap = n_haplotypes.min(64).saturating_mul(words);
    let mut groups: Vec<u64> = Vec::with_capacity(init_cap);
    let mut next_groups: Vec<u64> = Vec::with_capacity(init_cap);
    let mut seed = vec![0u64; words];

    for i in 0..n_variants {
        let core_row = if forward { i } else { n_variants - 1 - i };
        let row0 = &packed[core_row * words..(core_row + 1) * words];
        for allele in 0..2 {
            let mut count = 0u32;
            for j in 0..words {
                let m = if allele == 0 {
                    all_mask[j] & !row0[j]
                } else {
                    all_mask[j] & row0[j]
                };
                seed[j] = m;
                count += m.count_ones();
            }
            if count < 2 {
                continue;
            }
            let total_pairs = ((count as u64) * ((count - 1) as u64) / 2) as f64;
            groups.clear();
            groups.extend_from_slice(&seed);
            // Step 0: all pairs share the core allele (ehh = 1.0)
            let mut sum = 1.0f64;
            for k in 0..i {
                let r = if forward {
                    i - 1 - k
                } else {
                    n_variants - 1 - i + 1 + k
                };
                let row = &packed[r * words..(r + 1) * words];
                let pairs = bit_split_once(row, &mut groups, &mut next_groups, words);
                if pairs == 0 {
                    break;
                }
                sum += (pairs as f64) / total_pairs;
            }
            if allele == 0 {
                out0[i] = sum;
            } else {
                out1[i] = sum;
            }
        }
    }
    if !forward {
        out0.reverse();
        out1.reverse();
    }
    (out0, out1)
}

fn sl_scan_bitset(
    packed: &[u64],
    words: usize,
    n_variants: usize,
    n_haplotypes: usize,
    forward: bool,
) -> Vec<f64> {
    let mut out = vec![f64::NAN; n_variants];
    if n_haplotypes < 2 {
        return out;
    }
    let total_pairs = ((n_haplotypes as u64) * ((n_haplotypes - 1) as u64) / 2) as f64;
    let all_mask = all_hap_mask(n_haplotypes, words);
    let init_cap = n_haplotypes.min(64).saturating_mul(words);
    let mut groups: Vec<u64> = Vec::with_capacity(init_cap);
    let mut next_groups: Vec<u64> = Vec::with_capacity(init_cap);
    for (i, slot) in out.iter_mut().enumerate().take(n_variants) {
        groups.clear();
        groups.extend_from_slice(&all_mask);
        let core_row = if forward { i } else { n_variants - 1 - i };
        let row0 = &packed[core_row * words..(core_row + 1) * words];
        let mut pairs = bit_split_once(row0, &mut groups, &mut next_groups, words);
        let mut sum = (pairs as f64) / total_pairs;
        for k in 0..i {
            if pairs == 0 {
                break;
            }
            let r = if forward {
                i - 1 - k
            } else {
                n_variants - 1 - i + 1 + k
            };
            let row = &packed[r * words..(r + 1) * words];
            pairs = bit_split_once(row, &mut groups, &mut next_groups, words);
            sum += (pairs as f64) / total_pairs;
        }
        *slot = sum;
    }
    if !forward {
        out.reverse();
    }
    out
}

fn ihh01_scan_bitset(
    packed: &[u64],
    words: usize,
    n_variants: usize,
    n_haplotypes: usize,
    gaps: &[f64],
    forward: bool,
    options: XpehhOptions<'_>,
) -> (Vec<f64>, Vec<f64>) {
    let mut out0 = vec![f64::NAN; n_variants];
    let mut out1 = vec![f64::NAN; n_variants];
    let all_mask = all_hap_mask(n_haplotypes, words);
    let init_cap = n_haplotypes.min(64).saturating_mul(words);
    let mut groups: Vec<u64> = Vec::with_capacity(init_cap);
    let mut next_groups: Vec<u64> = Vec::with_capacity(init_cap);
    let mut seed = vec![0u64; words];

    for i in 0..n_variants {
        let core_row = if forward { i } else { n_variants - 1 - i };
        let row0 = &packed[core_row * words..(core_row + 1) * words];
        for allele in 0..2 {
            let mut count = 0u32;
            for j in 0..words {
                let m = if allele == 0 {
                    all_mask[j] & !row0[j]
                } else {
                    all_mask[j] & row0[j]
                };
                seed[j] = m;
                count += m.count_ones();
            }
            if count < 2 {
                continue;
            }
            let total_pairs = ((count as u64) * ((count - 1) as u64) / 2) as f64;
            groups.clear();
            groups.extend_from_slice(&seed);
            let mut prev_ehh = 1.0f64;
            let mut sum = 0.0f64;
            let mut reached = false;
            for k in 0..i {
                let gap = if forward {
                    gaps[i - 1 - k]
                } else {
                    gaps[n_variants - 1 - i + k]
                };
                if gap < 0.0 {
                    sum = f64::NAN;
                    reached = true;
                    break;
                }
                let r = if forward {
                    i - 1 - k
                } else {
                    n_variants - 1 - i + 1 + k
                };
                let row = &packed[r * words..(r + 1) * words];
                let cur_ehh = if groups.is_empty() {
                    0.0
                } else {
                    (bit_split_once(row, &mut groups, &mut next_groups, words) as f64) / total_pairs
                };
                sum += 0.5 * (prev_ehh + cur_ehh) * gap;
                prev_ehh = cur_ehh;
                if cur_ehh < options.min_ehh {
                    reached = true;
                    break;
                }
            }
            if reached || options.include_edges {
                if allele == 0 {
                    out0[i] = sum;
                } else {
                    out1[i] = sum;
                }
            }
        }
    }
    if !forward {
        out0.reverse();
        out1.reverse();
    }
    (out0, out1)
}

/// Unstandardized integrated haplotype score `ln(iHH1 / iHH0)` for binary phased haplotypes,
/// matching `scikit-allel.ihs`.
pub fn ihs(
    haplotypes: &[i8],
    n_variants: usize,
    n_haplotypes: usize,
    positions: &[u64],
    min_maf: f64,
    options: XpehhOptions<'_>,
) -> Result<Vec<f64>> {
    validate_matrix(haplotypes, n_variants, n_haplotypes)?;
    if positions.len() != n_variants {
        return Err("positions length must match n_variants".into());
    }
    let (packed, words) = pack_binary(haplotypes, n_variants, n_haplotypes)
        .ok_or("ihs supports binary (0/1) haplotypes without missing calls")?;
    let gaps = compute_ihh_gaps(positions, options)?;
    let _pb = crate::progress::Task::spinner("ihs", "sites");

    #[cfg(feature = "parallel")]
    let ((f0, f1), (b0, b1)) = rayon::join(
        || {
            ihh01_scan_bitset(
                &packed,
                words,
                n_variants,
                n_haplotypes,
                &gaps,
                true,
                options,
            )
        },
        || {
            ihh01_scan_bitset(
                &packed,
                words,
                n_variants,
                n_haplotypes,
                &gaps,
                false,
                options,
            )
        },
    );
    #[cfg(not(feature = "parallel"))]
    let ((f0, f1), (b0, b1)) = (
        ihh01_scan_bitset(
            &packed,
            words,
            n_variants,
            n_haplotypes,
            &gaps,
            true,
            options,
        ),
        ihh01_scan_bitset(
            &packed,
            words,
            n_variants,
            n_haplotypes,
            &gaps,
            false,
            options,
        ),
    );

    let mut out = Vec::with_capacity(n_variants);
    for i in 0..n_variants {
        let row = &haplotypes[i * n_haplotypes..(i + 1) * n_haplotypes];
        let alt: usize = row.iter().map(|&v| v as usize).sum();
        let maf = (alt.min(n_haplotypes - alt) as f64) / (n_haplotypes as f64);
        if maf < min_maf {
            out.push(f64::NAN);
        } else {
            out.push(((f1[i] + b1[i]) / (f0[i] + b0[i])).ln());
        }
    }
    Ok(out)
}

/// Unstandardized number of segregating sites by length (`nSL`), matching `scikit-allel.nsl`.
pub fn nsl(haplotypes: &[i8], n_variants: usize, n_haplotypes: usize) -> Result<Vec<f64>> {
    validate_matrix(haplotypes, n_variants, n_haplotypes)?;
    let (packed, words) = pack_binary(haplotypes, n_variants, n_haplotypes)
        .ok_or("nsl supports binary (0/1) haplotypes without missing calls")?;
    let _pb = crate::progress::Task::spinner("nsl", "sites");

    #[cfg(feature = "parallel")]
    let ((f0, f1), (b0, b1)) = rayon::join(
        || sl01_scan_bitset(&packed, words, n_variants, n_haplotypes, true),
        || sl01_scan_bitset(&packed, words, n_variants, n_haplotypes, false),
    );
    #[cfg(not(feature = "parallel"))]
    let ((f0, f1), (b0, b1)) = (
        sl01_scan_bitset(&packed, words, n_variants, n_haplotypes, true),
        sl01_scan_bitset(&packed, words, n_variants, n_haplotypes, false),
    );

    Ok((0..n_variants)
        .map(|i| ((f1[i] + b1[i]) / (f0[i] + b0[i])).ln())
        .collect())
}

/// Unstandardized cross-population `nSL` (`ln(sL1 / sL2)`), matching `scikit-allel.xpnsl`.
pub fn xpnsl(
    h1: &[i8],
    h2: &[i8],
    n_variants: usize,
    n_h1: usize,
    n_h2: usize,
) -> Result<Vec<f64>> {
    validate_matrix(h1, n_variants, n_h1)?;
    validate_matrix(h2, n_variants, n_h2)?;
    let (p1, w1) = pack_binary(h1, n_variants, n_h1)
        .ok_or("xpnsl supports binary (0/1) haplotypes without missing calls")?;
    let (p2, w2) = pack_binary(h2, n_variants, n_h2)
        .ok_or("xpnsl supports binary (0/1) haplotypes without missing calls")?;
    let _pb = crate::progress::Task::spinner("xpnsl", "sites");

    #[cfg(feature = "parallel")]
    let ((f1, b1), (f2, b2)) = rayon::join(
        || {
            rayon::join(
                || sl_scan_bitset(&p1, w1, n_variants, n_h1, true),
                || sl_scan_bitset(&p1, w1, n_variants, n_h1, false),
            )
        },
        || {
            rayon::join(
                || sl_scan_bitset(&p2, w2, n_variants, n_h2, true),
                || sl_scan_bitset(&p2, w2, n_variants, n_h2, false),
            )
        },
    );
    #[cfg(not(feature = "parallel"))]
    let (f1, b1, f2, b2) = (
        sl_scan_bitset(&p1, w1, n_variants, n_h1, true),
        sl_scan_bitset(&p1, w1, n_variants, n_h1, false),
        sl_scan_bitset(&p2, w2, n_variants, n_h2, true),
        sl_scan_bitset(&p2, w2, n_variants, n_h2, false),
    );

    Ok((0..n_variants)
        .map(|i| ((f1[i] + b1[i]) / (f2[i] + b2[i])).ln())
        .collect())
}
