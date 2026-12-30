//! Pairwise distance calculations between samples, haplotypes, or populations.
use crate::{Counts, Result, bitboard::DiploidBitboards};

/// Distance metric for `pairwise_distance`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Metric {
    /// Manhattan / L1 distance (`sum |x_i - y_i|`).
    Cityblock,
    /// Euclidean / L2 distance (`sqrt(sum (x_i - y_i)^2)`).
    Euclidean,
    /// Squared Euclidean distance (`sum (x_i - y_i)^2`).
    SqEuclidean,
    /// Fraction of differing coordinates (`count(x_i != y_i) / n_variants`).
    Hamming,
    /// Missing-aware mean allelic difference across jointly non-negative sites,
    /// normalized by `ploidy` (`sum |x_i - y_i| / (ploidy * n_called)`).
    GeneticDistance { ploidy: u8 },
}

/// Cache-blocked `(32x32)` NEON `8x8` transpose from `(n_variants, n_samples)` to `(n_samples, n_variants)`.
///
/// Optimized from `ideavolve` task `distance_transpose_samples` (8.51× NEON speedup).
fn transpose_samples(x: &[i8], n_variants: usize, n_samples: usize) -> Vec<i8> {
    if n_variants == 0 || n_samples == 0 {
        return Vec::new();
    }
    let len = n_variants
        .checked_mul(n_samples)
        .expect("transpose shape overflow");
    assert_eq!(x.len(), len);
    let mut out = Vec::<std::mem::MaybeUninit<i8>>::with_capacity(len);
    let dst = out.as_mut_ptr().cast::<i8>();

    #[cfg(target_arch = "aarch64")]
    {
        use std::arch::aarch64::*;
        const CACHE_BLOCK: usize = 32;

        #[inline(always)]
        unsafe fn transpose_8x8(
            x: *const i8,
            n_samples: usize,
            v0: usize,
            s0: usize,
        ) -> [int8x8_t; 8] {
            // SAFETY: Caller ensures `v0 + 8 <= n_variants` and `s0 + 8 <= n_samples`.
            unsafe {
                let r0 = vld1_s8(x.add(v0 * n_samples + s0));
                let r1 = vld1_s8(x.add((v0 + 1) * n_samples + s0));
                let r2 = vld1_s8(x.add((v0 + 2) * n_samples + s0));
                let r3 = vld1_s8(x.add((v0 + 3) * n_samples + s0));
                let r4 = vld1_s8(x.add((v0 + 4) * n_samples + s0));
                let r5 = vld1_s8(x.add((v0 + 5) * n_samples + s0));
                let r6 = vld1_s8(x.add((v0 + 6) * n_samples + s0));
                let r7 = vld1_s8(x.add((v0 + 7) * n_samples + s0));

                let a0 = vtrn_s8(r0, r1);
                let a1 = vtrn_s8(r2, r3);
                let a2 = vtrn_s8(r4, r5);
                let a3 = vtrn_s8(r6, r7);

                let b0 = vtrn_s16(vreinterpret_s16_s8(a0.0), vreinterpret_s16_s8(a1.0));
                let b1 = vtrn_s16(vreinterpret_s16_s8(a0.1), vreinterpret_s16_s8(a1.1));
                let b2 = vtrn_s16(vreinterpret_s16_s8(a2.0), vreinterpret_s16_s8(a3.0));
                let b3 = vtrn_s16(vreinterpret_s16_s8(a2.1), vreinterpret_s16_s8(a3.1));

                let c0 = vtrn_s32(vreinterpret_s32_s16(b0.0), vreinterpret_s32_s16(b2.0));
                let c1 = vtrn_s32(vreinterpret_s32_s16(b1.0), vreinterpret_s32_s16(b3.0));
                let c2 = vtrn_s32(vreinterpret_s32_s16(b0.1), vreinterpret_s32_s16(b2.1));
                let c3 = vtrn_s32(vreinterpret_s32_s16(b1.1), vreinterpret_s32_s16(b3.1));

                [
                    vreinterpret_s8_s32(c0.0),
                    vreinterpret_s8_s32(c1.0),
                    vreinterpret_s8_s32(c2.0),
                    vreinterpret_s8_s32(c3.0),
                    vreinterpret_s8_s32(c0.1),
                    vreinterpret_s8_s32(c1.1),
                    vreinterpret_s8_s32(c2.1),
                    vreinterpret_s8_s32(c3.1),
                ]
            }
        }

        let src = x.as_ptr();
        let mut s_block = 0usize;
        while s_block < n_samples {
            let s_end = s_block.saturating_add(CACHE_BLOCK).min(n_samples);
            let mut v_block = 0usize;
            while v_block < n_variants {
                let v_end = v_block.saturating_add(CACHE_BLOCK).min(n_variants);
                let mut s = s_block;
                while s_end - s >= 8 {
                    let mut v = v_block;
                    while v_end - v >= 16 {
                        // SAFETY: `v + 16 <= v_end <= n_variants` and `s + 8 <= s_end <= n_samples`.
                        unsafe {
                            let low = transpose_8x8(src, n_samples, v, s);
                            let high = transpose_8x8(src, n_samples, v + 8, s);
                            for col in 0..8 {
                                vst1q_s8(
                                    dst.add((s + col) * n_variants + v),
                                    vcombine_s8(low[col], high[col]),
                                );
                            }
                        }
                        v += 16;
                    }
                    if v_end - v >= 8 {
                        // SAFETY: `v + 8 <= v_end <= n_variants` and `s + 8 <= s_end <= n_samples`.
                        unsafe {
                            let cols = transpose_8x8(src, n_samples, v, s);
                            for (col, &vec) in cols.iter().enumerate() {
                                vst1_s8(dst.add((s + col) * n_variants + v), vec);
                            }
                        }
                        v += 8;
                    }
                    while v < v_end {
                        for col in 0..8 {
                            // SAFETY: `v < n_variants` and `s + col < s_end <= n_samples`.
                            unsafe {
                                dst.add((s + col) * n_variants + v)
                                    .write(src.add(v * n_samples + s + col).read());
                            }
                        }
                        v += 1;
                    }
                    s += 8;
                }
                while s < s_end {
                    for v in v_block..v_end {
                        // SAFETY: `v < n_variants` and `s < n_samples`.
                        unsafe {
                            dst.add(s * n_variants + v)
                                .write(src.add(v * n_samples + s).read());
                        }
                    }
                    s += 1;
                }
                v_block = v_end;
            }
            s_block = s_end;
        }
    }

    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") {
            // SAFETY: runtime-verified `avx2` support; `x.len() == n_variants * n_samples == len`.
            unsafe {
                transpose_samples_avx2(x.as_ptr(), dst, n_variants, n_samples);
            }
        } else {
            const VARIANT_BLOCK: usize = 64;
            const SAMPLE_BLOCK: usize = 32;
            let mut s0 = 0usize;
            while s0 < n_samples {
                let s1 = s0.saturating_add(SAMPLE_BLOCK).min(n_samples);
                let mut v0 = 0usize;
                while v0 < n_variants {
                    let v1 = v0.saturating_add(VARIANT_BLOCK).min(n_variants);
                    for s in s0..s1 {
                        let out_row = s * n_variants;
                        for v in v0..v1 {
                            // SAFETY: `s < n_samples` and `v < n_variants`.
                            unsafe {
                                dst.add(out_row + v).write(x[v * n_samples + s]);
                            }
                        }
                    }
                    v0 = v1;
                }
                s0 = s1;
            }
        }
    }

    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        const VARIANT_BLOCK: usize = 64;
        const SAMPLE_BLOCK: usize = 32;
        let mut s0 = 0usize;
        while s0 < n_samples {
            let s1 = s0.saturating_add(SAMPLE_BLOCK).min(n_samples);
            let mut v0 = 0usize;
            while v0 < n_variants {
                let v1 = v0.saturating_add(VARIANT_BLOCK).min(n_variants);
                for s in s0..s1 {
                    let out_row = s * n_variants;
                    for v in v0..v1 {
                        // SAFETY: `s < n_samples` and `v < n_variants`.
                        unsafe {
                            dst.add(out_row + v).write(x[v * n_samples + s]);
                        }
                    }
                }
                v0 = v1;
            }
            s0 = s1;
        }
    }

    // SAFETY: Every element `0..len` in `out` has been initialized above.
    unsafe {
        out.set_len(len);
        let mut initialized = std::mem::ManuallyDrop::new(out);
        Vec::from_raw_parts(
            initialized.as_mut_ptr().cast::<i8>(),
            len,
            initialized.capacity(),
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
    mut r: [std::arch::x86_64::__m128i; 16],
) -> [std::arch::x86_64::__m128i; 16] {
    use std::arch::x86_64::*;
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

/// Cache-blocked AVX2 transpose from `(n_variants, n_samples)` to `(n_samples, n_variants)`.
///
/// # Safety
/// Caller must verify `avx2` support and that `src` / `dst` hold `n_variants * n_samples` bytes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn transpose_samples_avx2(
    src: *const i8,
    dst: *mut i8,
    n_variants: usize,
    n_samples: usize,
) {
    use std::arch::x86_64::*;
    const BLOCK: usize = 128; // Tuned via ideavolve on Xeon (distance_transpose_samples, 9.976x holdout).
    let full_v = n_variants & !15;
    let full_s = n_samples & !15;

    // SAFETY: caller guarantees `src` and `dst` hold `n_variants * n_samples` bytes and `avx2` support.
    unsafe {
        let mut sb = 0usize;
        while sb < full_s {
            let s_end = sb.saturating_add(BLOCK).min(full_s);
            let mut vb = 0usize;
            while vb < full_v {
                let v_end = vb.saturating_add(BLOCK).min(full_v);
                let mut v0 = vb;
                while v0 < v_end {
                    let mut s0 = sb;
                    while s0 < s_end {
                        let mut rows = [_mm_setzero_si128(); 16];
                        for (i, ri) in rows.iter_mut().enumerate() {
                            *ri = _mm_loadu_si128(
                                src.add((v0 + i) * n_samples + s0).cast::<__m128i>(),
                            );
                        }
                        let cols = transpose_16x16_x86(rows);
                        let out0 = dst.add(s0 * n_variants + v0);
                        for (c, &vc) in cols.iter().enumerate() {
                            _mm_storeu_si128(out0.add(c * n_variants).cast::<__m128i>(), vc);
                        }
                        s0 += 16;
                    }
                    v0 += 16;
                }
                vb = v_end;
            }
            sb = s_end;
        }
        for s in 0..full_s {
            let out_row = s * n_variants;
            for v in full_v..n_variants {
                dst.add(out_row + v)
                    .write(src.add(v * n_samples + s).read());
            }
        }
        for s in full_s..n_samples {
            let out_row = s * n_variants;
            for v in 0..n_variants {
                dst.add(out_row + v)
                    .write(src.add(v * n_samples + s).read());
            }
        }
    }
}

/// AVX2 squared Euclidean distance between two equal-length `i8` slices using
/// `_mm256_madd_epi16`. Max `i16` diff is `255`, so `(a - b)^2 <= 65_025` and each
/// `madd` lane adds two squares (`<= 130_050`), fitting strictly in `i32` for
/// `16_384` iterations (`16_384 * 130_050 = 2_130_739_200 <= i32::MAX`).
///
/// # Safety
/// Caller must verify `avx2` support; `a.len() == b.len()`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn sq_euclidean_avx2(a: &[i8], b: &[i8]) -> u64 {
    use std::arch::x86_64::*;
    const BATCH: usize = 16_384;
    let n = a.len();
    assert_eq!(n, b.len(), "distance slice length mismatch");
    let mut total = 0u64;
    let mut i = 0usize;
    let full = n & !15;
    while i < full {
        let batch_end = i.saturating_add(BATCH * 16).min(full);
        let mut acc = _mm256_setzero_si256();
        while i < batch_end {
            // SAFETY: `i + 16 <= full <= n == b.len()`.
            unsafe {
                let va = _mm256_cvtepi8_epi16(_mm_loadu_si128(a.as_ptr().add(i).cast::<__m128i>()));
                let vb = _mm256_cvtepi8_epi16(_mm_loadu_si128(b.as_ptr().add(i).cast::<__m128i>()));
                let d = _mm256_sub_epi16(va, vb);
                acc = _mm256_add_epi32(acc, _mm256_madd_epi16(d, d));
            }
            i += 16;
        }
        let mut lanes = [0i32; 8];
        // SAFETY: local 8-element `i32` array holds 32 bytes.
        unsafe {
            _mm256_storeu_si256(lanes.as_mut_ptr().cast::<__m256i>(), acc);
        }
        for &v in &lanes {
            total += v as u32 as u64;
        }
    }
    while i < n {
        let d = i64::from(a[i]) - i64::from(b[i]);
        total += (d * d) as u64;
        i += 1;
    }
    total
}

#[inline]
fn dist_pair(a: &[i8], b: &[i8], metric: Metric) -> f64 {
    match metric {
        Metric::Cityblock => {
            // Each element diff is at most 255; batch 255 chunks of 16 bytes into u16 lanes
            // (max 255*255 = 65025 <= u16::MAX) for exact NEON/SSE2 auto-vectorization.
            let (ac, at) = a.as_chunks::<16>();
            let (bc, bt) = b.as_chunks::<16>();
            let mut total = 0u64;
            for (ab, bb) in ac.chunks(255).zip(bc.chunks(255)) {
                let mut lanes = [0u16; 16];
                for (x, y) in ab.iter().zip(bb) {
                    for k in 0..16 {
                        lanes[k] += (i16::from(x[k]) - i16::from(y[k])).unsigned_abs();
                    }
                }
                total += lanes.into_iter().map(u64::from).sum::<u64>();
            }
            for (&x, &y) in at.iter().zip(bt) {
                total += (i16::from(x) - i16::from(y)).unsigned_abs() as u64;
            }
            total as f64
        }
        Metric::SqEuclidean => {
            #[cfg(target_arch = "x86_64")]
            if is_x86_feature_detected!("avx2") {
                // SAFETY: runtime-verified `avx2` support above; `a.len() == b.len()`.
                return unsafe { sq_euclidean_avx2(a, b) } as f64;
            }
            // (-128 - 127)^2 = 65025 <= u32::MAX / 65536; batch 65535 elements per lane safely.
            let (ac, at) = a.as_chunks::<8>();
            let (bc, bt) = b.as_chunks::<8>();
            let mut total = 0u64;
            for (ab, bb) in ac.chunks(65_535).zip(bc.chunks(65_535)) {
                let mut lanes = [0u32; 8];
                for (x, y) in ab.iter().zip(bb) {
                    for k in 0..8 {
                        let d = i32::from(x[k]) - i32::from(y[k]);
                        lanes[k] += (d * d) as u32;
                    }
                }
                total += lanes.into_iter().map(u64::from).sum::<u64>();
            }
            for (&x, &y) in at.iter().zip(bt) {
                let d = i64::from(x) - i64::from(y);
                total += (d * d) as u64;
            }
            total as f64
        }
        Metric::Euclidean => dist_pair(a, b, Metric::SqEuclidean).sqrt(),
        Metric::Hamming => {
            if a.is_empty() {
                return f64::NAN;
            }
            let (ac, at) = a.as_chunks::<16>();
            let (bc, bt) = b.as_chunks::<16>();
            let mut diff = 0u64;
            for (ab, bb) in ac.chunks(255).zip(bc.chunks(255)) {
                let mut lanes = [0u8; 16];
                for (x, y) in ab.iter().zip(bb) {
                    for k in 0..16 {
                        lanes[k] += u8::from(x[k] != y[k]);
                    }
                }
                diff += lanes.into_iter().map(u64::from).sum::<u64>();
            }
            for (&x, &y) in at.iter().zip(bt) {
                diff += u64::from(x != y);
            }
            diff as f64 / a.len() as f64
        }
        Metric::GeneticDistance { ploidy } => {
            #[cfg(target_arch = "aarch64")]
            let (diff, called) = {
                use core::arch::aarch64::*;
                const BLOCK: usize = 4096;
                let n = a.len();
                assert_eq!(n, b.len(), "distance slice length mismatch");
                let mut diff = 0u64;
                let mut called = 0u64;
                let mut offset = 0usize;
                // NEON `vabdq_u8` + `vpadalq_u8` kernel (discovered with `ideavolve`,
                // task `dist_genetic`). At most 128 iterations per batch => max u16 lane
                // sum is 128 * 2 * (127 + 127) = 65_024 <= u16::MAX (65_535).
                while offset < n {
                    let batch_len = (n - offset).min(BLOCK);
                    let batch_end = offset + batch_len;
                    let mut i = offset;
                    // SAFETY: pure NEON register initialization.
                    let (mut diff_acc, mut called_acc, zero) =
                        unsafe { (vdupq_n_u16(0), vdupq_n_u16(0), vdupq_n_s8(0)) };
                    while batch_end - i >= 32 {
                        // SAFETY: `batch_end - i >= 32` and `n == b.len()` guarantee
                        // `a[i..i + 32]` and `b[i..i + 32]` are in bounds.
                        unsafe {
                            let x0 = vld1q_s8(a.as_ptr().add(i));
                            let y0 = vld1q_s8(b.as_ptr().add(i));
                            let x1 = vld1q_s8(a.as_ptr().add(i + 16));
                            let y1 = vld1q_s8(b.as_ptr().add(i + 16));
                            let valid0 = vcgeq_s8(vorrq_s8(x0, y0), zero);
                            let valid1 = vcgeq_s8(vorrq_s8(x1, y1), zero);
                            let d0 = vandq_u8(
                                vabdq_u8(vreinterpretq_u8_s8(x0), vreinterpretq_u8_s8(y0)),
                                valid0,
                            );
                            let d1 = vandq_u8(
                                vabdq_u8(vreinterpretq_u8_s8(x1), vreinterpretq_u8_s8(y1)),
                                valid1,
                            );
                            diff_acc = vpadalq_u8(diff_acc, vaddq_u8(d0, d1));
                            called_acc = vpadalq_u8(
                                called_acc,
                                vaddq_u8(vshrq_n_u8::<7>(valid0), vshrq_n_u8::<7>(valid1)),
                            );
                        }
                        i += 32;
                    }
                    // SAFETY: horizontal widening sum on NEON registers.
                    diff += u64::from(unsafe { vaddlvq_u16(diff_acc) });
                    called += u64::from(unsafe { vaddlvq_u16(called_acc) });
                    while i < batch_end {
                        let x = a[i];
                        let y = b[i];
                        if x >= 0 && y >= 0 {
                            called += 1;
                            diff += (i16::from(x) - i16::from(y)).unsigned_abs() as u64;
                        }
                        i += 1;
                    }
                    offset = batch_end;
                }
                (diff, called)
            };
            #[cfg(target_arch = "x86_64")]
            let (diff, called) = if is_x86_feature_detected!("avx2") {
                #[target_feature(enable = "avx2")]
                unsafe fn dist_genetic_avx2(a: &[i8], b: &[i8]) -> (u64, u64) {
                    use std::arch::x86_64::*;
                    let n = a.len();
                    assert_eq!(n, b.len(), "distance slice length mismatch");
                    let zero = _mm256_setzero_si256();
                    let one = _mm256_set1_epi8(1);
                    let mut diff = 0u64;
                    let mut called = 0u64;
                    let mut i = 0usize;
                    let full = n & !31;
                    while i < full {
                        let mut acc_d = zero;
                        let mut acc_c = zero;
                        let batch_end = i.saturating_add(255 * 32).min(full);
                        while i < batch_end {
                            // SAFETY: `i + 32 <= full <= n == b.len()`.
                            unsafe {
                                let x = _mm256_loadu_si256(a.as_ptr().add(i).cast::<__m256i>());
                                let y = _mm256_loadu_si256(b.as_ptr().add(i).cast::<__m256i>());
                                // `valid` is `0xFF` iff both `x >= 0` and `y >= 0`.
                                let valid =
                                    _mm256_cmpgt_epi8(_mm256_or_si256(x, y), _mm256_set1_epi8(-1));
                                let abs_diff =
                                    _mm256_sub_epi8(_mm256_max_epu8(x, y), _mm256_min_epu8(x, y));
                                // Accumulate `abs_diff & valid` via `sad_epu8` (never overflows `u64`),
                                // and accumulate `valid & 1` via `u8` (<= 255 iterations => <= 255).
                                acc_d = _mm256_add_epi64(
                                    acc_d,
                                    _mm256_sad_epu8(_mm256_and_si256(abs_diff, valid), zero),
                                );
                                acc_c = _mm256_add_epi8(acc_c, _mm256_and_si256(valid, one));
                            }
                            i += 32;
                        }
                        let mut dl = [0u64; 4];
                        let mut cl = [0u64; 4];
                        // SAFETY: local 4-element `u64` arrays hold 32 bytes.
                        unsafe {
                            _mm256_storeu_si256(dl.as_mut_ptr().cast::<__m256i>(), acc_d);
                            _mm256_storeu_si256(
                                cl.as_mut_ptr().cast::<__m256i>(),
                                _mm256_sad_epu8(acc_c, zero),
                            );
                        }
                        diff += dl.into_iter().sum::<u64>();
                        called += cl.into_iter().sum::<u64>();
                    }
                    while i < n {
                        let x = a[i];
                        let y = b[i];
                        if x >= 0 && y >= 0 {
                            called += 1;
                            diff += (i16::from(x) - i16::from(y)).unsigned_abs() as u64;
                        }
                        i += 1;
                    }
                    (diff, called)
                }
                // SAFETY: runtime-verified `avx2` support above.
                unsafe { dist_genetic_avx2(a, b) }
            } else {
                let (ac, at) = a.as_chunks::<16>();
                let (bc, bt) = b.as_chunks::<16>();
                let mut diff = 0u64;
                let mut called = 0u64;
                for (ab, bb) in ac.chunks(255).zip(bc.chunks(255)) {
                    let mut dlanes = [0u16; 16];
                    let mut clanes = [0u8; 16];
                    for (x, y) in ab.iter().zip(bb) {
                        for k in 0..16 {
                            let ok = x[k] >= 0 && y[k] >= 0;
                            clanes[k] += u8::from(ok);
                            if ok {
                                dlanes[k] += (i16::from(x[k]) - i16::from(y[k])).unsigned_abs();
                            }
                        }
                    }
                    diff += dlanes.into_iter().map(u64::from).sum::<u64>();
                    called += clanes.into_iter().map(u64::from).sum::<u64>();
                }
                for (&x, &y) in at.iter().zip(bt) {
                    if x >= 0 && y >= 0 {
                        called += 1;
                        diff += (i16::from(x) - i16::from(y)).unsigned_abs() as u64;
                    }
                }
                (diff, called)
            };
            #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
            let (diff, called) = {
                let (ac, at) = a.as_chunks::<16>();
                let (bc, bt) = b.as_chunks::<16>();
                let mut diff = 0u64;
                let mut called = 0u64;
                for (ab, bb) in ac.chunks(255).zip(bc.chunks(255)) {
                    let mut dlanes = [0u16; 16];
                    let mut clanes = [0u8; 16];
                    for (x, y) in ab.iter().zip(bb) {
                        for k in 0..16 {
                            let ok = x[k] >= 0 && y[k] >= 0;
                            clanes[k] += u8::from(ok);
                            if ok {
                                dlanes[k] += (i16::from(x[k]) - i16::from(y[k])).unsigned_abs();
                            }
                        }
                    }
                    diff += dlanes.into_iter().map(u64::from).sum::<u64>();
                    called += clanes.into_iter().map(u64::from).sum::<u64>();
                }
                for (&x, &y) in at.iter().zip(bt) {
                    if x >= 0 && y >= 0 {
                        called += 1;
                        diff += (i16::from(x) - i16::from(y)).unsigned_abs() as u64;
                    }
                }
                (diff, called)
            };
            if called == 0 || ploidy == 0 {
                f64::NAN
            } else {
                diff as f64 / (called as f64 * ploidy as f64)
            }
        }
    }
}

/// Pairwise distance in condensed upper-triangle order (`i < j`), matching
/// `scikit-allel.pairwise_distance`.
///
/// `x` has shape `(n_variants, n_samples)` in row-major order.
pub fn pairwise_distance(
    x: &[i8],
    n_variants: usize,
    n_samples: usize,
    metric: Metric,
) -> Result<Vec<f64>> {
    let expected = n_variants
        .checked_mul(n_samples)
        .ok_or("distance matrix shape overflow")?;
    if x.len() != expected {
        return Err("invalid input matrix shape".into());
    }
    if matches!(metric, Metric::GeneticDistance { ploidy: 0 }) {
        return Err("ploidy must be positive".into());
    }
    let pairs = n_samples.saturating_mul(n_samples.saturating_sub(1)) / 2;
    if pairs == 0 {
        return Ok(Vec::new());
    }
    let pb = crate::progress::Task::bar(pairs as u64, "pairwise_distance", "pairs");
    let t = transpose_samples(x, n_variants, n_samples);

    #[cfg(feature = "parallel")]
    if n_samples >= 32 {
        use rayon::prelude::*;
        let mut out = vec![0.0f64; pairs];
        let mut row_slices: Vec<(usize, &mut [f64])> = Vec::with_capacity(n_samples - 1);
        let mut rem = out.as_mut_slice();
        for i in 0..(n_samples - 1) {
            let len = n_samples - 1 - i;
            let (head, tail) = rem.split_at_mut(len);
            row_slices.push((i, head));
            rem = tail;
        }
        row_slices.into_par_iter().for_each(|(i, row)| {
            let a = &t[i * n_variants..(i + 1) * n_variants];
            for (dst, j) in row.iter_mut().zip((i + 1)..n_samples) {
                let b = &t[j * n_variants..(j + 1) * n_variants];
                *dst = dist_pair(a, b, metric);
            }
            pb.inc((n_samples - 1 - i) as u64);
        });
        return Ok(out);
    }

    let mut out = Vec::with_capacity(pairs);
    for i in 0..n_samples {
        let a = &t[i * n_variants..(i + 1) * n_variants];
        for j in (i + 1)..n_samples {
            let b = &t[j * n_variants..(j + 1) * n_variants];
            out.push(dist_pair(a, b, metric));
        }
        pb.inc(n_samples.saturating_sub(i + 1) as u64);
    }
    Ok(out)
}

/// Pairwise absolute sequence divergence (`Dxy`) across populations in condensed
/// upper-triangle order (`i < j`).
///
/// Each entry in `populations` must have the same length (`n_variants`).
pub fn pairwise_dxy(populations: &[&[Counts]], accessible: u64) -> Result<Vec<f64>> {
    let k = populations.len();
    if k < 2 || accessible == 0 {
        return Err("pairwise_dxy requires at least two populations and accessible > 0".into());
    }
    let n = populations[0].len();
    if populations.iter().any(|p| p.len() != n) {
        return Err("population allele count arrays must share length".into());
    }
    let inv = 1.0 / (accessible as f64);
    let mut out = Vec::with_capacity(k * (k - 1) / 2);
    for i in 0..k {
        for j in (i + 1)..k {
            let sum: f64 = populations[i]
                .iter()
                .zip(populations[j])
                .filter_map(|(a, b)| a.between(b))
                .sum();
            out.push(sum * inv);
        }
    }
    Ok(out)
}

/// Expand a condensed upper-triangle distance vector into a symmetric
/// row-major `(n, n)` matrix with zero diagonal.
pub fn to_square(condensed: &[f64], n: usize) -> Result<Vec<f64>> {
    let expected = n.saturating_mul(n.saturating_sub(1)) / 2;
    if condensed.len() != expected {
        return Err("condensed vector length does not match n".into());
    }
    let mut mat = vec![0.0f64; n * n];
    let mut idx = 0usize;
    for i in 0..n {
        for j in (i + 1)..n {
            let d = condensed[idx];
            mat[i * n + j] = d;
            mat[j * n + i] = d;
            idx += 1;
        }
    }
    Ok(mat)
}

/// Genomic Relationship Matrix estimator.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum GrmMethod {
    /// VanRaden (2008) Method 1: `(Z^T Z) / sum_v 2 p_v (1 - p_v)`, where `Z_vs = G_vs - 2 p_v`
    /// and missing genotypes are imputed to the variant mean (`0.0`).
    #[default]
    VanRaden,
    /// Yang et al. (2010, GCTA): `(W^T W) / M`, where `W_vs = (G_vs - 2 p_v) / sqrt(2 p_v (1 - p_v))`
    /// over `M` polymorphic variants and missing genotypes are imputed to `0.0`.
    Yang,
}

/// 16-byte SIMD lane reduction for GRM variant scanning (`sum`, `called`, `has_missing`).
///
/// Optimized from `ideavolve` task `distance_scan_grm_row_u8` (1.86× NEON speedup).
#[inline]
fn scan_grm_row_u8(row: &[i8]) -> Result<(u64, usize, bool)> {
    const ERROR: &str = "GRM expects diploid dosages in 0, 1, 2, or <0";

    #[cfg(target_arch = "aarch64")]
    {
        const BLOCK: usize = 127;
        use std::arch::aarch64::*;

        let mut sum = 0u64;
        let mut called = 0usize;
        let mut has_missing = false;
        let full_len = row.len() & !15;
        let full_vectors = full_len / 16;
        let mut vector_index = 0usize;

        // SAFETY: NEON is mandatory on aarch64. `vector_index * 16 + 64 <= full_len <= row.len()`.
        unsafe {
            let two_u8 = vdupq_n_u8(2);
            while vector_index + 4 <= full_vectors {
                let groups = ((full_vectors - vector_index) / 4).min(BLOCK);
                let mut sum0 = vdupq_n_u8(0);
                let mut sum1 = vdupq_n_u8(0);
                let mut sum2 = vdupq_n_u8(0);
                let mut sum3 = vdupq_n_u8(0);
                let mut called0 = vdupq_n_u8(0);
                let mut called1 = vdupq_n_u8(0);
                let mut called2 = vdupq_n_u8(0);
                let mut called3 = vdupq_n_u8(0);
                let mut max_value = vdupq_n_s8(i8::MIN);

                for _ in 0..groups {
                    let p = row.as_ptr().add(vector_index * 16).cast::<u8>();
                    let v0 = vld1q_u8(p);
                    let v1 = vld1q_u8(p.add(16));
                    let v2 = vld1q_u8(p.add(32));
                    let v3 = vld1q_u8(p.add(48));
                    vector_index += 4;

                    let c0 = vcleq_u8(v0, two_u8);
                    let c1 = vcleq_u8(v1, two_u8);
                    let c2 = vcleq_u8(v2, two_u8);
                    let c3 = vcleq_u8(v3, two_u8);

                    sum0 = vaddq_u8(sum0, vandq_u8(v0, c0));
                    sum1 = vaddq_u8(sum1, vandq_u8(v1, c1));
                    sum2 = vaddq_u8(sum2, vandq_u8(v2, c2));
                    sum3 = vaddq_u8(sum3, vandq_u8(v3, c3));
                    called0 = vaddq_u8(called0, vshrq_n_u8::<7>(c0));
                    called1 = vaddq_u8(called1, vshrq_n_u8::<7>(c1));
                    called2 = vaddq_u8(called2, vshrq_n_u8::<7>(c2));
                    called3 = vaddq_u8(called3, vshrq_n_u8::<7>(c3));

                    let s0 = vreinterpretq_s8_u8(v0);
                    let s1 = vreinterpretq_s8_u8(v1);
                    let s2 = vreinterpretq_s8_u8(v2);
                    let s3 = vreinterpretq_s8_u8(v3);
                    max_value = vmaxq_s8(max_value, vmaxq_s8(vmaxq_s8(s0, s1), vmaxq_s8(s2, s3)));
                }

                if vmaxvq_s8(max_value) > 2 {
                    return Err(ERROR.into());
                }

                let sum_wide = vaddq_u16(
                    vaddq_u16(vpaddlq_u8(sum0), vpaddlq_u8(sum1)),
                    vaddq_u16(vpaddlq_u8(sum2), vpaddlq_u8(sum3)),
                );
                let called_wide = vaddq_u16(
                    vaddq_u16(vpaddlq_u8(called0), vpaddlq_u8(called1)),
                    vaddq_u16(vpaddlq_u8(called2), vpaddlq_u8(called3)),
                );
                sum += u64::from(vaddvq_u16(sum_wide));
                called += usize::from(vaddvq_u16(called_wide));
                if called != vector_index * 16 {
                    has_missing = true;
                }
            }
        }

        for &value in &row[vector_index * 16..] {
            let gu = value as u8;
            if gu.wrapping_sub(3) < 125 {
                return Err(ERROR.into());
            }
            if gu >= 128 {
                has_missing = true;
            } else {
                sum += u64::from(gu);
                called += 1;
            }
        }
        Ok((sum, called, has_missing))
    }

    #[cfg(target_arch = "x86_64")]
    {
        #[target_feature(enable = "avx2")]
        unsafe fn scan_avx2(row: &[i8]) -> Result<(u64, usize, bool)> {
            use core::arch::x86_64::*;
            let mut sum = 0u64;
            let mut called = 0usize;
            let mut has_missing = false;
            let mut i = 0usize;
            let two = _mm256_set1_epi8(2);
            let zero = _mm256_setzero_si256();
            let ptr = row.as_ptr();
            while row.len() - i >= 32 {
                // SAFETY: `row.len() - i >= 32` guarantees 32 readable bytes at `ptr.add(i)`.
                let v = unsafe { _mm256_loadu_si256(ptr.add(i).cast()) };
                if _mm256_movemask_epi8(_mm256_cmpgt_epi8(v, two)) != 0 {
                    return Err(ERROR.into());
                }
                let is_miss = _mm256_cmpgt_epi8(zero, v);
                let called_mask = !(_mm256_movemask_epi8(is_miss) as u32);
                called += called_mask.count_ones() as usize;
                if called_mask != u32::MAX {
                    has_missing = true;
                }
                let vals = _mm256_andnot_si256(is_miss, v);
                let sad = _mm256_sad_epu8(vals, zero);
                let lo =
                    _mm256_extract_epi64::<0>(sad) as u64 + _mm256_extract_epi64::<1>(sad) as u64;
                let hi =
                    _mm256_extract_epi64::<2>(sad) as u64 + _mm256_extract_epi64::<3>(sad) as u64;
                sum += lo + hi;
                i += 32;
            }
            for &value in &row[i..] {
                let gu = value as u8;
                if gu.wrapping_sub(3) < 125 {
                    return Err(ERROR.into());
                }
                if gu >= 128 {
                    has_missing = true;
                } else {
                    sum += u64::from(gu);
                    called += 1;
                }
            }
            Ok((sum, called, has_missing))
        }

        if is_x86_feature_detected!("avx2") {
            // SAFETY: runtime-verified `avx2` support above.
            return unsafe { scan_avx2(row) };
        }
        let mut sum = 0u64;
        let mut called = 0usize;
        let mut has_missing = false;
        for &value in row {
            let gu = value as u8;
            if gu.wrapping_sub(3) < 125 {
                return Err(ERROR.into());
            }
            if gu >= 128 {
                has_missing = true;
            } else {
                sum += u64::from(gu);
                called += 1;
            }
        }
        Ok((sum, called, has_missing))
    }

    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        let mut sum = 0u64;
        let mut called = 0usize;
        let mut has_missing = false;
        for &value in row {
            let gu = value as u8;
            if gu.wrapping_sub(3) < 125 {
                return Err(ERROR.into());
            }
            if gu >= 128 {
                has_missing = true;
            } else {
                sum += u64::from(gu);
                called += 1;
            }
        }
        Ok((sum, called, has_missing))
    }
}

/// Pack a chunk of `bk` polymorphic variants directly from `dosages: &[i8]` into a
/// 6-wide K-major BLIS panel `[n_p][bk][6]` using branchless LUTs (zero `W` allocation!).
#[cfg(target_arch = "aarch64")]
#[inline]
fn pack_grm_panel_6(
    dosages: &[i8],
    n_samples: usize,
    chunk: &[(usize, [f64; 4])],
    panel: &mut [f64],
    any_missing: bool,
) {
    let bk = chunk.len();
    let full_blocks = n_samples / 6;
    let rem = n_samples % 6;
    if any_missing {
        for (k, &(v, lut)) in chunk.iter().enumerate() {
            let row = &dosages[v * n_samples..(v + 1) * n_samples];
            let (chunks, tail) = row.as_chunks::<6>();
            for (b, c) in chunks.iter().enumerate() {
                let dst = &mut panel[(b * bk + k) * 6..(b * bk + k + 1) * 6];
                for r in 0..6 {
                    dst[r] = lut[(c[r] as u8).min(3) as usize];
                }
            }
            if rem != 0 {
                let dst = &mut panel[(full_blocks * bk + k) * 6..(full_blocks * bk + k + 1) * 6];
                for r in 0..rem {
                    dst[r] = lut[(tail[r] as u8).min(3) as usize];
                }
                for slot in &mut dst[rem..6] {
                    *slot = 0.0;
                }
            }
        }
    } else {
        for (k, &(v, lut)) in chunk.iter().enumerate() {
            let row = &dosages[v * n_samples..(v + 1) * n_samples];
            let (chunks, tail) = row.as_chunks::<6>();
            for (b, c) in chunks.iter().enumerate() {
                let dst = &mut panel[(b * bk + k) * 6..(b * bk + k + 1) * 6];
                for r in 0..6 {
                    dst[r] = lut[(c[r] as u8 & 3) as usize];
                }
            }
            if rem != 0 {
                let dst = &mut panel[(full_blocks * bk + k) * 6..(full_blocks * bk + k + 1) * 6];
                for r in 0..rem {
                    dst[r] = lut[(tail[r] as u8 & 3) as usize];
                }
                for slot in &mut dst[rem..6] {
                    *slot = 0.0;
                }
            }
        }
    }
}

/// Compute the symmetric `(n_samples, n_samples)` row-major Genomic Relationship Matrix (GRM)
/// from diploid biallelic dosages of shape `(n_variants, n_samples)` (`0, 1, 2`, negative = missing).
///
/// Monomorphic variants (`p == 0` or `p == 1`) are skipped. Returns an error if no polymorphic
/// variants remain. Streams directly from `i8` dosages into L2-resident packed panels (zero
/// full `(n_samples, m)` `f64` matrix allocation).
pub fn grm(
    dosages: &[i8],
    n_variants: usize,
    n_samples: usize,
    method: GrmMethod,
) -> Result<Vec<f64>> {
    let expected = n_variants
        .checked_mul(n_samples)
        .ok_or("dosage matrix shape overflow")?;
    if dosages.len() != expected || n_samples == 0 || n_variants == 0 {
        return Err("invalid dosage matrix shape for GRM".into());
    }
    let _pb = crate::progress::Task::spinner("grm", "sites");
    type GrmRowScan = (usize, f64, f64, f64, bool);
    let scan_row = |v: usize| -> Result<Option<GrmRowScan>> {
        let row = &dosages[v * n_samples..(v + 1) * n_samples];
        let (sum, called, miss) = scan_grm_row_u8(row)?;
        if called == 0 {
            return Ok(None);
        }
        let mean = (sum as f64) / (called as f64);
        let p = 0.5 * mean;
        let var = 2.0 * p * (1.0 - p);
        if var <= 0.0 {
            return Ok(None);
        }
        Ok(Some(match method {
            GrmMethod::VanRaden => (v, mean, 1.0, var, miss),
            GrmMethod::Yang => (v, mean, 1.0 / var.sqrt(), 1.0, miss),
        }))
    };

    #[cfg(feature = "parallel")]
    let scanned: Vec<Option<GrmRowScan>> = if n_variants >= 256 {
        use rayon::prelude::*;
        (0..n_variants)
            .into_par_iter()
            .map(scan_row)
            .collect::<Result<Vec<_>>>()?
    } else {
        (0..n_variants).map(scan_row).collect::<Result<Vec<_>>>()?
    };
    #[cfg(not(feature = "parallel"))]
    let scanned: Vec<Option<GrmRowScan>> =
        (0..n_variants).map(scan_row).collect::<Result<Vec<_>>>()?;

    let mut poly_rows: Vec<(usize, [f64; 4])> = Vec::with_capacity(n_variants);
    let mut denom = 0.0f64;
    let mut any_missing = false;
    for item in scanned.into_iter().flatten() {
        let (v, mean, scale, d_contrib, miss) = item;
        denom += d_contrib;
        any_missing |= miss;
        // Branchless 4-entry LUT: 0, 1, 2 -> centered*scale, missing -> 0.0 at index 3.
        poly_rows.push((
            v,
            [
                (0.0 - mean) * scale,
                (1.0 - mean) * scale,
                (2.0 - mean) * scale,
                0.0,
            ],
        ));
    }
    if poly_rows.is_empty() || denom <= 0.0 {
        return Err("no polymorphic variants available for GRM".into());
    }

    let inv_denom = 1.0 / denom;
    #[cfg(any(feature = "parallel", not(target_arch = "aarch64")))]
    let m = poly_rows.len();

    #[cfg(target_arch = "aarch64")]
    let mut out = {
        const BK: usize = 256;
        let n_p = n_samples.div_ceil(6);
        let run_range = |slice: &[(usize, [f64; 4])]| -> Vec<f64> {
            let mut local_out = vec![0.0f64; n_samples * n_samples];
            let bk_cap = BK.min(slice.len());
            let mut panel = vec![0.0f64; n_p * 6 * bk_cap];
            for (ci, chunk) in slice.chunks(BK).enumerate() {
                let bk = chunk.len();
                let pw = &mut panel[..n_p * 6 * bk];
                pack_grm_panel_6(dosages, n_samples, chunk, pw, any_missing);
                crate::sym_gram_6x6_panel_accum_serial(pw, n_samples, bk, &mut local_out, ci == 0);
            }
            local_out
        };
        #[cfg(feature = "parallel")]
        let res = if n_samples <= 1024 && m >= 512 && n_samples >= 32 {
            // Variant-parallel reduction (zero barriers inside the BK loop; L2-resident `out`).
            use rayon::prelude::*;
            let n_threads = rayon::current_num_threads().max(1);
            let per_t = m.div_ceil(n_threads).max(BK);
            let mut partials = poly_rows
                .par_chunks(per_t)
                .map(run_range)
                .collect::<Vec<_>>()
                .into_iter();
            let mut acc = partials.next().unwrap_or_default();
            for part in partials {
                for i in 0..n_samples {
                    let off = i * n_samples;
                    for j in i..n_samples {
                        acc[off + j] += part[off + j];
                    }
                }
            }
            acc
        } else if n_samples >= 32 {
            // Very wide cohort: bounded memory (single shared panel) + row-parallel BLIS 6x6.
            use rayon::prelude::*;
            let mut acc = vec![0.0f64; n_samples * n_samples];
            let bk_cap = BK.min(m);
            let mut panel = vec![0.0f64; n_p * 6 * bk_cap];
            for (ci, chunk) in poly_rows.chunks(BK).enumerate() {
                let bk = chunk.len();
                let stride = 6 * bk;
                let pw = &mut panel[..n_p * stride];
                pack_grm_panel_6(dosages, n_samples, chunk, pw, any_missing);
                let pw_ro: &[f64] = pw;
                let first = ci == 0;
                acc.par_chunks_mut(6 * n_samples)
                    .enumerate()
                    .for_each(|(ib, out_rows)| {
                        let i0 = ib * 6;
                        let pa = &pw_ro[ib * stride..(ib + 1) * stride];
                        for jb in ib..n_p {
                            let j0 = jb * 6;
                            let pb = &pw_ro[jb * stride..(jb + 1) * stride];
                            // SAFETY: `pa`/`pb` have length `6 * bk` and `out_rows` covers `i0..min(i0+6, n_samples)`.
                            unsafe {
                                crate::blis_6x6_neon(
                                    pa.as_ptr(),
                                    pb.as_ptr(),
                                    bk,
                                    out_rows.as_mut_ptr().add(j0),
                                    n_samples,
                                    i0,
                                    j0,
                                    n_samples,
                                    first,
                                );
                            }
                        }
                    });
            }
            acc
        } else {
            run_range(&poly_rows)
        };
        #[cfg(not(feature = "parallel"))]
        let res = run_range(&poly_rows);
        res
    };

    #[cfg(not(target_arch = "aarch64"))]
    let mut out = {
        const BK: usize = 256;
        let bk_cap = BK.min(m);
        let mut acc = vec![0.0f64; n_samples * n_samples];
        let mut panel = vec![0.0f64; n_samples * bk_cap];
        const S_STRIP: usize = 16;
        for chunk in poly_rows.chunks(BK) {
            let bk = chunk.len();
            let pw = &mut panel[..n_samples * bk];
            let fill_strip = |s0: usize, out_slice: &mut [f64]| {
                let slen = out_slice.len() / bk;
                if any_missing {
                    for (col, &(v, lut)) in chunk.iter().enumerate() {
                        let row = &dosages[v * n_samples + s0..v * n_samples + s0 + slen];
                        for (k, &g) in row.iter().enumerate() {
                            out_slice[k * bk + col] = lut[(g as u8).min(3) as usize];
                        }
                    }
                } else {
                    for (col, &(v, lut)) in chunk.iter().enumerate() {
                        let row = &dosages[v * n_samples + s0..v * n_samples + s0 + slen];
                        for (k, &g) in row.iter().enumerate() {
                            out_slice[k * bk + col] = lut[(g as u8 & 3) as usize];
                        }
                    }
                }
            };
            #[cfg(feature = "parallel")]
            if n_samples >= 32 {
                use rayon::prelude::*;
                pw.par_chunks_mut(S_STRIP * bk)
                    .enumerate()
                    .for_each(|(si, slice)| fill_strip(si * S_STRIP, slice));
            } else {
                for (si, slice) in pw.chunks_mut(S_STRIP * bk).enumerate() {
                    fill_strip(si * S_STRIP, slice);
                }
            }
            #[cfg(not(feature = "parallel"))]
            for (si, slice) in pw.chunks_mut(S_STRIP * bk).enumerate() {
                fill_strip(si * S_STRIP, slice);
            }
            crate::sym_gram_row_panel_accum(pw, bk, 0, bk, n_samples, &mut acc, true);
        }
        acc
    };

    for i in 0..n_samples {
        for j in (i + 1)..n_samples {
            let v = out[i * n_samples + j] * inv_denom;
            out[i * n_samples + j] = v;
            out[j * n_samples + i] = v;
        }
        out[i * n_samples + i] *= inv_denom;
    }
    Ok(out)
}

/// Runtime-dispatched hardware `POPCNT` fast path for complete KING pairs on `x86_64`.
///
/// # Safety
/// Caller must verify `is_x86_feature_detected!("popcnt")`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "popcnt")]
unsafe fn king_complete_soa_popcnt(
    a0: &[u64],
    a1: &[u64],
    a2: &[u64],
    b0: &[u64],
    b1: &[u64],
    b2: &[u64],
) -> (u64, u64) {
    let mut hb = 0u64;
    let mut oh = 0u64;
    for w in 0..a0.len() {
        hb += (a1[w] & b1[w]).count_ones() as u64;
        oh += ((a0[w] & b2[w]) | (a2[w] & b0[w])).count_ones() as u64;
    }
    (hb, oh)
}

/// 1×4 register-tiled hardware `POPCNT` fast path for complete KING pairs on `x86_64`.
///
/// # Safety
/// Caller must verify `is_x86_feature_detected!("popcnt")`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "popcnt")]
unsafe fn king_complete_soa_popcnt_4(
    a0: &[u64],
    a1: &[u64],
    a2: &[u64],
    b0: [&[u64]; 4],
    b1: [&[u64]; 4],
    b2: [&[u64]; 4],
) -> [(u64, u64); 4] {
    let mut hb = [0u64; 4];
    let mut oh = [0u64; 4];
    for w in 0..a0.len() {
        let h0i = a0[w];
        let h1i = a1[w];
        let h2i = a2[w];
        for k in 0..4 {
            hb[k] += (h1i & b1[k][w]).count_ones() as u64;
            oh[k] += ((h0i & b2[k][w]) | (h2i & b0[k][w])).count_ones() as u64;
        }
    }
    [
        (hb[0], oh[0]),
        (hb[1], oh[1]),
        (hb[2], oh[2]),
        (hb[3], oh[3]),
    ]
}

/// AVX2 4-bit LUT popcnt (Muła's algorithm) for a single complete pair on `x86_64`.
///
/// # Safety
/// Caller must verify `avx2` and `popcnt` support; all slices must have equal length.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "popcnt")]
unsafe fn king_complete_soa_avx2(
    a0: &[u64],
    a1: &[u64],
    a2: &[u64],
    b0: &[u64],
    b1: &[u64],
    b2: &[u64],
) -> (u64, u64) {
    use std::arch::x86_64::*;
    let lookup = _mm256_setr_epi8(
        0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4, 0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3,
        3, 4,
    );
    let low_mask = _mm256_set1_epi8(0x0f);
    let zero = _mm256_setzero_si256();
    let n = a0.len();
    let mut hb_tot = 0u64;
    let mut oh_tot = 0u64;
    let mut w = 0usize;
    while w + 4 <= n {
        let mut hb_acc = _mm256_setzero_si256();
        let mut oh_acc = _mm256_setzero_si256();
        let mut hb_bytes = _mm256_setzero_si256();
        let mut oh_bytes = _mm256_setzero_si256();
        let mut iters = 0usize;
        while w + 4 <= n && iters < 31 {
            // SAFETY: bounds checked by `w + 4 <= n`; unaligned load accepts any alignment.
            unsafe {
                let h0i = _mm256_loadu_si256(a0.as_ptr().add(w) as *const __m256i);
                let h1i = _mm256_loadu_si256(a1.as_ptr().add(w) as *const __m256i);
                let h2i = _mm256_loadu_si256(a2.as_ptr().add(w) as *const __m256i);
                let h0j = _mm256_loadu_si256(b0.as_ptr().add(w) as *const __m256i);
                let h1j = _mm256_loadu_si256(b1.as_ptr().add(w) as *const __m256i);
                let h2j = _mm256_loadu_si256(b2.as_ptr().add(w) as *const __m256i);
                let v_hb = _mm256_and_si256(h1i, h1j);
                let v_oh = _mm256_or_si256(_mm256_and_si256(h0i, h2j), _mm256_and_si256(h2i, h0j));
                let hb_lo = _mm256_shuffle_epi8(lookup, _mm256_and_si256(v_hb, low_mask));
                let hb_hi = _mm256_shuffle_epi8(
                    lookup,
                    _mm256_and_si256(_mm256_srli_epi16(v_hb, 4), low_mask),
                );
                let oh_lo = _mm256_shuffle_epi8(lookup, _mm256_and_si256(v_oh, low_mask));
                let oh_hi = _mm256_shuffle_epi8(
                    lookup,
                    _mm256_and_si256(_mm256_srli_epi16(v_oh, 4), low_mask),
                );
                hb_bytes = _mm256_add_epi8(hb_bytes, _mm256_add_epi8(hb_lo, hb_hi));
                oh_bytes = _mm256_add_epi8(oh_bytes, _mm256_add_epi8(oh_lo, oh_hi));
            }
            w += 4;
            iters += 1;
        }
        hb_acc = _mm256_add_epi64(hb_acc, _mm256_sad_epu8(hb_bytes, zero));
        oh_acc = _mm256_add_epi64(oh_acc, _mm256_sad_epu8(oh_bytes, zero));
        let mut hb_lane = [0i64; 4];
        let mut oh_lane = [0i64; 4];
        // SAFETY: `hb_lane` and `oh_lane` each hold 32 bytes; unaligned store accepts any alignment.
        unsafe {
            _mm256_storeu_si256(hb_lane.as_mut_ptr() as *mut __m256i, hb_acc);
            _mm256_storeu_si256(oh_lane.as_mut_ptr() as *mut __m256i, oh_acc);
        }
        hb_tot += hb_lane.iter().map(|&x| x as u64).sum::<u64>();
        oh_tot += oh_lane.iter().map(|&x| x as u64).sum::<u64>();
    }
    while w < n {
        hb_tot += (a1[w] & b1[w]).count_ones() as u64;
        oh_tot += ((a0[w] & b2[w]) | (a2[w] & b0[w])).count_ones() as u64;
        w += 1;
    }
    (hb_tot, oh_tot)
}

/// 1×4 register-tiled AVX2 4-bit LUT popcnt for complete KING pairs on `x86_64`.
/// Loads sample `i`'s 256-bit vectors once per 4 `j` samples.
///
/// # Safety
/// Caller must verify `avx2` and `popcnt` support; all slices must have equal length.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "popcnt")]
unsafe fn king_complete_soa_avx2_4(
    a0: &[u64],
    a1: &[u64],
    a2: &[u64],
    b0: [&[u64]; 4],
    b1: [&[u64]; 4],
    b2: [&[u64]; 4],
) -> [(u64, u64); 4] {
    use std::arch::x86_64::*;
    let lookup = _mm256_setr_epi8(
        0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4, 0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3,
        3, 4,
    );
    let low_mask = _mm256_set1_epi8(0x0f);
    let zero = _mm256_setzero_si256();
    let n = a0.len();
    let mut hb_tot = [0u64; 4];
    let mut oh_tot = [0u64; 4];
    let mut w = 0usize;
    while w + 4 <= n {
        let mut hb_b = [_mm256_setzero_si256(); 4];
        let mut oh_b = [_mm256_setzero_si256(); 4];
        let mut iters = 0usize;
        while w + 4 <= n && iters < 31 {
            // SAFETY: bounds checked by `w + 4 <= n`; unaligned loads accept any alignment.
            // `iters < 31` bounds each u8 lane to `31 * 8 = 248 <= u8::MAX`.
            unsafe {
                let h0i = _mm256_loadu_si256(a0.as_ptr().add(w) as *const __m256i);
                let h1i = _mm256_loadu_si256(a1.as_ptr().add(w) as *const __m256i);
                let h2i = _mm256_loadu_si256(a2.as_ptr().add(w) as *const __m256i);
                for k in 0..4 {
                    let h0j = _mm256_loadu_si256(b0[k].as_ptr().add(w) as *const __m256i);
                    let h1j = _mm256_loadu_si256(b1[k].as_ptr().add(w) as *const __m256i);
                    let h2j = _mm256_loadu_si256(b2[k].as_ptr().add(w) as *const __m256i);
                    let v_hb = _mm256_and_si256(h1i, h1j);
                    let v_oh =
                        _mm256_or_si256(_mm256_and_si256(h0i, h2j), _mm256_and_si256(h2i, h0j));
                    let hb_lo = _mm256_shuffle_epi8(lookup, _mm256_and_si256(v_hb, low_mask));
                    let hb_hi = _mm256_shuffle_epi8(
                        lookup,
                        _mm256_and_si256(_mm256_srli_epi16(v_hb, 4), low_mask),
                    );
                    let oh_lo = _mm256_shuffle_epi8(lookup, _mm256_and_si256(v_oh, low_mask));
                    let oh_hi = _mm256_shuffle_epi8(
                        lookup,
                        _mm256_and_si256(_mm256_srli_epi16(v_oh, 4), low_mask),
                    );
                    hb_b[k] = _mm256_add_epi8(hb_b[k], _mm256_add_epi8(hb_lo, hb_hi));
                    oh_b[k] = _mm256_add_epi8(oh_b[k], _mm256_add_epi8(oh_lo, oh_hi));
                }
            }
            w += 4;
            iters += 1;
        }
        for k in 0..4 {
            let mut hb_lane = [0i64; 4];
            let mut oh_lane = [0i64; 4];
            // SAFETY: `hb_lane` and `oh_lane` each hold 32 bytes; unaligned store accepts any alignment.
            unsafe {
                _mm256_storeu_si256(
                    hb_lane.as_mut_ptr() as *mut __m256i,
                    _mm256_sad_epu8(hb_b[k], zero),
                );
                _mm256_storeu_si256(
                    oh_lane.as_mut_ptr() as *mut __m256i,
                    _mm256_sad_epu8(oh_b[k], zero),
                );
            }
            hb_tot[k] += hb_lane.iter().map(|&x| x as u64).sum::<u64>();
            oh_tot[k] += oh_lane.iter().map(|&x| x as u64).sum::<u64>();
        }
    }
    while w < n {
        let h0i = a0[w];
        let h1i = a1[w];
        let h2i = a2[w];
        for k in 0..4 {
            hb_tot[k] += (h1i & b1[k][w]).count_ones() as u64;
            oh_tot[k] += ((h0i & b2[k][w]) | (h2i & b0[k][w])).count_ones() as u64;
        }
        w += 1;
    }
    [
        (hb_tot[0], oh_tot[0]),
        (hb_tot[1], oh_tot[1]),
        (hb_tot[2], oh_tot[2]),
        (hb_tot[3], oh_tot[3]),
    ]
}

/// NEON `vcntq_u8` popcnt for a single complete pair on `aarch64`.
///
/// # Safety
/// Requires NEON support (always available on `aarch64`); all slices must have equal length.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn king_complete_soa_neon(
    a0: &[u64],
    a1: &[u64],
    a2: &[u64],
    b0: &[u64],
    b1: &[u64],
    b2: &[u64],
) -> (u64, u64) {
    use std::arch::aarch64::*;
    let n = a0.len();
    let mut hb_tot = 0u64;
    let mut oh_tot = 0u64;
    let mut w = 0usize;
    while w + 2 <= n {
        let mut hb_acc = vdupq_n_u16(0);
        let mut oh_acc = vdupq_n_u16(0);
        let mut iters = 0usize;
        while w + 2 <= n && iters < 255 {
            // SAFETY: bounds checked by `w + 2 <= n`; NEON enabled. `iters < 255` bounds each
            // u16 lane to `255 * 16 = 4080 <= u16::MAX`.
            unsafe {
                let h0i = vld1q_u64(a0.as_ptr().add(w));
                let h1i = vld1q_u64(a1.as_ptr().add(w));
                let h2i = vld1q_u64(a2.as_ptr().add(w));
                let h0j = vld1q_u64(b0.as_ptr().add(w));
                let h1j = vld1q_u64(b1.as_ptr().add(w));
                let h2j = vld1q_u64(b2.as_ptr().add(w));
                let v_hb = vreinterpretq_u8_u64(vandq_u64(h1i, h1j));
                let v_oh =
                    vreinterpretq_u8_u64(vorrq_u64(vandq_u64(h0i, h2j), vandq_u64(h2i, h0j)));
                hb_acc = vpadalq_u8(hb_acc, vcntq_u8(v_hb));
                oh_acc = vpadalq_u8(oh_acc, vcntq_u8(v_oh));
            }
            w += 2;
            iters += 1;
        }
        hb_tot += vaddlvq_u16(hb_acc) as u64;
        oh_tot += vaddlvq_u16(oh_acc) as u64;
    }
    while w < n {
        hb_tot += (a1[w] & b1[w]).count_ones() as u64;
        oh_tot += ((a0[w] & b2[w]) | (a2[w] & b0[w])).count_ones() as u64;
        w += 1;
    }
    (hb_tot, oh_tot)
}

/// 1×4 register-tiled NEON `vcntq_u8` popcnt for complete KING pairs on `aarch64`.
///
/// # Safety
/// Requires NEON support (always available on `aarch64`); all slices must have equal length.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn king_complete_soa_neon_4(
    a0: &[u64],
    a1: &[u64],
    a2: &[u64],
    b0: [&[u64]; 4],
    b1: [&[u64]; 4],
    b2: [&[u64]; 4],
) -> [(u64, u64); 4] {
    use std::arch::aarch64::*;
    let n = a0.len();
    let mut hb_tot = [0u64; 4];
    let mut oh_tot = [0u64; 4];
    let mut w = 0usize;
    while w + 2 <= n {
        let mut hb_acc = [vdupq_n_u16(0); 4];
        let mut oh_acc = [vdupq_n_u16(0); 4];
        let mut iters = 0usize;
        while w + 2 <= n && iters < 255 {
            // SAFETY: bounds checked by `w + 2 <= n`; NEON enabled. `iters < 255` bounds each
            // u16 lane to `255 * 16 = 4080 <= u16::MAX`.
            unsafe {
                let h0i = vld1q_u64(a0.as_ptr().add(w));
                let h1i = vld1q_u64(a1.as_ptr().add(w));
                let h2i = vld1q_u64(a2.as_ptr().add(w));
                for k in 0..4 {
                    let h0j = vld1q_u64(b0[k].as_ptr().add(w));
                    let h1j = vld1q_u64(b1[k].as_ptr().add(w));
                    let h2j = vld1q_u64(b2[k].as_ptr().add(w));
                    let v_hb = vreinterpretq_u8_u64(vandq_u64(h1i, h1j));
                    let v_oh =
                        vreinterpretq_u8_u64(vorrq_u64(vandq_u64(h0i, h2j), vandq_u64(h2i, h0j)));
                    hb_acc[k] = vpadalq_u8(hb_acc[k], vcntq_u8(v_hb));
                    oh_acc[k] = vpadalq_u8(oh_acc[k], vcntq_u8(v_oh));
                }
            }
            w += 2;
            iters += 1;
        }
        for k in 0..4 {
            hb_tot[k] += vaddlvq_u16(hb_acc[k]) as u64;
            oh_tot[k] += vaddlvq_u16(oh_acc[k]) as u64;
        }
    }
    while w < n {
        let h0i = a0[w];
        let h1i = a1[w];
        let h2i = a2[w];
        for k in 0..4 {
            hb_tot[k] += (h1i & b1[k][w]).count_ones() as u64;
            oh_tot[k] += ((h0i & b2[k][w]) | (h2i & b0[k][w])).count_ones() as u64;
        }
        w += 1;
    }
    [
        (hb_tot[0], oh_tot[0]),
        (hb_tot[1], oh_tot[1]),
        (hb_tot[2], oh_tot[2]),
        (hb_tot[3], oh_tot[3]),
    ]
}

/// # Safety
/// Caller must verify `is_x86_feature_detected!("popcnt")`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "popcnt")]
unsafe fn king_missing_soa_popcnt(
    a0: &[u64],
    a1: &[u64],
    a2: &[u64],
    b0: &[u64],
    b1: &[u64],
    b2: &[u64],
) -> (u64, u64, u64, u64) {
    let (mut hi, mut hj, mut hb, mut oh) = (0u64, 0u64, 0u64, 0u64);
    for w in 0..a0.len() {
        let both = (a0[w] | a1[w] | a2[w]) & (b0[w] | b1[w] | b2[w]);
        hi += (a1[w] & both).count_ones() as u64;
        hj += (b1[w] & both).count_ones() as u64;
        hb += (a1[w] & b1[w]).count_ones() as u64;
        oh += ((a0[w] & b2[w]) | (a2[w] & b0[w])).count_ones() as u64;
    }
    (hi, hj, hb, oh)
}

#[cfg(not(target_arch = "aarch64"))]
#[inline]
fn king_complete_soa_scalar(
    a0: &[u64],
    a1: &[u64],
    a2: &[u64],
    b0: &[u64],
    b1: &[u64],
    b2: &[u64],
) -> (u64, u64) {
    let mut hb = 0u64;
    let mut oh = 0u64;
    for w in 0..a0.len() {
        hb += (a1[w] & b1[w]).count_ones() as u64;
        oh += ((a0[w] & b2[w]) | (a2[w] & b0[w])).count_ones() as u64;
    }
    (hb, oh)
}

#[inline]
fn king_missing_soa_scalar(
    a0: &[u64],
    a1: &[u64],
    a2: &[u64],
    b0: &[u64],
    b1: &[u64],
    b2: &[u64],
) -> (u64, u64, u64, u64) {
    let (mut hi, mut hj, mut hb, mut oh) = (0u64, 0u64, 0u64, 0u64);
    for w in 0..a0.len() {
        let both = (a0[w] | a1[w] | a2[w]) & (b0[w] | b1[w] | b2[w]);
        hi += (a1[w] & both).count_ones() as u64;
        hj += (b1[w] & both).count_ones() as u64;
        hb += (a1[w] & b1[w]).count_ones() as u64;
        oh += ((a0[w] & b2[w]) | (a2[w] & b0[w])).count_ones() as u64;
    }
    (hi, hj, hb, oh)
}

/// Bit-parallel KING-robust kinship coefficient (Manichaikul et al. 2010, Eq. 9):
/// `phi_ij = (N_AaAa - 2 * N_AAaa) / (N_Aa,i + N_Aa,j)` across jointly called diploid
/// biallelic dosages (`0, 1, 2`, negative = missing).
///
/// Uses SoA sample-major `u64` bitboard planes (`hom0`, `het`, `hom2`) with 1×4 register
/// tiling and runtime-dispatched AVX2 4-bit LUT popcnt (`x86_64`) / NEON `vcntq_u8` (`aarch64`).
/// Returns condensed upper-triangle values (`i < j`).
pub fn king_kinship(dosages: &[i8], n_variants: usize, n_samples: usize) -> Result<Vec<f64>> {
    let cohort = DiploidBitboards::pack(dosages, n_variants, n_samples, "KING kinship")?;
    let pairs = n_samples.saturating_mul(n_samples.saturating_sub(1)) / 2;
    if pairs == 0 {
        return Ok(Vec::new());
    }
    let pb = crate::progress::Task::bar(pairs as u64, "king_kinship", "pairs");
    let nb = n_variants.div_ceil(64);
    let last_mask = if n_variants.is_multiple_of(64) {
        u64::MAX
    } else {
        (1u64 << (n_variants % 64)) - 1
    };

    // Split interleaved `[hom0, het, hom2]` into contiguous SoA planes so NEON/AVX2 load
    // 128/256 bits per instruction with zero shuffling.
    let mut hom0 = vec![0u64; n_samples * nb];
    let mut het = vec![0u64; n_samples * nb];
    let mut hom2 = vec![0u64; n_samples * nb];
    let mut complete = vec![true; n_samples];
    let mut het_counts = vec![0u64; n_samples];
    let split_one = |s: usize,
                     p0: &mut [u64],
                     p1: &mut [u64],
                     p2: &mut [u64],
                     comp: &mut bool,
                     hc_out: &mut u64| {
        let words = cohort.sample(s);
        let mut all_ok = true;
        let mut hc = 0u64;
        for (bi, &[h0, h1, h2]) in words.iter().enumerate() {
            let expected = if bi + 1 == nb { last_mask } else { u64::MAX };
            if (h0 | h1 | h2) != expected {
                all_ok = false;
            }
            p0[bi] = h0;
            p1[bi] = h1;
            p2[bi] = h2;
            hc += h1.count_ones() as u64;
        }
        *comp = all_ok;
        *hc_out = hc;
    };
    #[cfg(feature = "parallel")]
    if n_samples >= 32 {
        use rayon::prelude::*;
        hom0.par_chunks_mut(nb)
            .zip(het.par_chunks_mut(nb))
            .zip(hom2.par_chunks_mut(nb))
            .zip(complete.par_iter_mut())
            .zip(het_counts.par_iter_mut())
            .enumerate()
            .for_each(|(s, ((((p0, p1), p2), comp), hc))| {
                split_one(s, p0, p1, p2, comp, hc);
            });
    } else {
        for s in 0..n_samples {
            let off = s * nb;
            split_one(
                s,
                &mut hom0[off..off + nb],
                &mut het[off..off + nb],
                &mut hom2[off..off + nb],
                &mut complete[s],
                &mut het_counts[s],
            );
        }
    }
    #[cfg(not(feature = "parallel"))]
    for s in 0..n_samples {
        let off = s * nb;
        split_one(
            s,
            &mut hom0[off..off + nb],
            &mut het[off..off + nb],
            &mut hom2[off..off + nb],
            &mut complete[s],
            &mut het_counts[s],
        );
    }
    drop(cohort);

    #[cfg(target_arch = "x86_64")]
    let (use_avx2, use_popcnt) = (
        is_x86_feature_detected!("avx2") && is_x86_feature_detected!("popcnt"),
        is_x86_feature_detected!("popcnt"),
    );

    let finalize = |hi: u64, hj: u64, hb: u64, oh: u64| -> f64 {
        let den = hi + hj;
        if den == 0 {
            f64::NAN
        } else {
            (hb as f64 - 2.0 * oh as f64) / den as f64
        }
    };

    let compute_row = |i: usize| -> Vec<f64> {
        let a0 = &hom0[i * nb..(i + 1) * nb];
        let a1 = &het[i * nb..(i + 1) * nb];
        let a2 = &hom2[i * nb..(i + 1) * nb];
        let ci = complete[i];
        let hi_i = het_counts[i];
        let mut row = Vec::with_capacity(n_samples - 1 - i);
        let mut j = i + 1;
        while j + 4 <= n_samples {
            if ci && complete[j] && complete[j + 1] && complete[j + 2] && complete[j + 3] {
                let b0 = [
                    &hom0[j * nb..(j + 1) * nb],
                    &hom0[(j + 1) * nb..(j + 2) * nb],
                    &hom0[(j + 2) * nb..(j + 3) * nb],
                    &hom0[(j + 3) * nb..(j + 4) * nb],
                ];
                let b1 = [
                    &het[j * nb..(j + 1) * nb],
                    &het[(j + 1) * nb..(j + 2) * nb],
                    &het[(j + 2) * nb..(j + 3) * nb],
                    &het[(j + 3) * nb..(j + 4) * nb],
                ];
                let b2 = [
                    &hom2[j * nb..(j + 1) * nb],
                    &hom2[(j + 1) * nb..(j + 2) * nb],
                    &hom2[(j + 2) * nb..(j + 3) * nb],
                    &hom2[(j + 3) * nb..(j + 4) * nb],
                ];
                #[cfg(target_arch = "x86_64")]
                let res = if use_avx2 {
                    // SAFETY: runtime-verified `avx2` + `popcnt` above.
                    unsafe { king_complete_soa_avx2_4(a0, a1, a2, b0, b1, b2) }
                } else if use_popcnt {
                    // SAFETY: runtime-verified `popcnt` above.
                    unsafe { king_complete_soa_popcnt_4(a0, a1, a2, b0, b1, b2) }
                } else {
                    [
                        king_complete_soa_scalar(a0, a1, a2, b0[0], b1[0], b2[0]),
                        king_complete_soa_scalar(a0, a1, a2, b0[1], b1[1], b2[1]),
                        king_complete_soa_scalar(a0, a1, a2, b0[2], b1[2], b2[2]),
                        king_complete_soa_scalar(a0, a1, a2, b0[3], b1[3], b2[3]),
                    ]
                };
                #[cfg(target_arch = "aarch64")]
                let res = {
                    // SAFETY: NEON is always available on `aarch64`.
                    unsafe { king_complete_soa_neon_4(a0, a1, a2, b0, b1, b2) }
                };
                #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
                let res = [
                    king_complete_soa_scalar(a0, a1, a2, b0[0], b1[0], b2[0]),
                    king_complete_soa_scalar(a0, a1, a2, b0[1], b1[1], b2[1]),
                    king_complete_soa_scalar(a0, a1, a2, b0[2], b1[2], b2[2]),
                    king_complete_soa_scalar(a0, a1, a2, b0[3], b1[3], b2[3]),
                ];
                for (k, (hb, oh)) in res.into_iter().enumerate() {
                    row.push(finalize(hi_i, het_counts[j + k], hb, oh));
                }
                j += 4;
                continue;
            }
            for jj in j..j + 4 {
                let b0 = &hom0[jj * nb..(jj + 1) * nb];
                let b1 = &het[jj * nb..(jj + 1) * nb];
                let b2 = &hom2[jj * nb..(jj + 1) * nb];
                let (hi, hj, hb, oh) = if ci && complete[jj] {
                    #[cfg(target_arch = "x86_64")]
                    let (hb, oh) = if use_avx2 {
                        // SAFETY: runtime-verified `avx2` + `popcnt` above.
                        unsafe { king_complete_soa_avx2(a0, a1, a2, b0, b1, b2) }
                    } else if use_popcnt {
                        // SAFETY: runtime-verified `popcnt` above.
                        unsafe { king_complete_soa_popcnt(a0, a1, a2, b0, b1, b2) }
                    } else {
                        king_complete_soa_scalar(a0, a1, a2, b0, b1, b2)
                    };
                    #[cfg(target_arch = "aarch64")]
                    // SAFETY: NEON is always available on `aarch64`.
                    let (hb, oh) = unsafe { king_complete_soa_neon(a0, a1, a2, b0, b1, b2) };
                    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
                    let (hb, oh) = king_complete_soa_scalar(a0, a1, a2, b0, b1, b2);
                    (hi_i, het_counts[jj], hb, oh)
                } else {
                    #[cfg(target_arch = "x86_64")]
                    let r = if use_popcnt {
                        // SAFETY: runtime-verified `popcnt` above.
                        unsafe { king_missing_soa_popcnt(a0, a1, a2, b0, b1, b2) }
                    } else {
                        king_missing_soa_scalar(a0, a1, a2, b0, b1, b2)
                    };
                    #[cfg(not(target_arch = "x86_64"))]
                    let r = king_missing_soa_scalar(a0, a1, a2, b0, b1, b2);
                    r
                };
                row.push(finalize(hi, hj, hb, oh));
            }
            j += 4;
        }
        while j < n_samples {
            let b0 = &hom0[j * nb..(j + 1) * nb];
            let b1 = &het[j * nb..(j + 1) * nb];
            let b2 = &hom2[j * nb..(j + 1) * nb];
            let (hi, hj, hb, oh) = if ci && complete[j] {
                #[cfg(target_arch = "x86_64")]
                let (hb, oh) = if use_avx2 {
                    // SAFETY: runtime-verified `avx2` + `popcnt` above.
                    unsafe { king_complete_soa_avx2(a0, a1, a2, b0, b1, b2) }
                } else if use_popcnt {
                    // SAFETY: runtime-verified `popcnt` above.
                    unsafe { king_complete_soa_popcnt(a0, a1, a2, b0, b1, b2) }
                } else {
                    king_complete_soa_scalar(a0, a1, a2, b0, b1, b2)
                };
                #[cfg(target_arch = "aarch64")]
                // SAFETY: NEON is always available on `aarch64`.
                let (hb, oh) = unsafe { king_complete_soa_neon(a0, a1, a2, b0, b1, b2) };
                #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
                let (hb, oh) = king_complete_soa_scalar(a0, a1, a2, b0, b1, b2);
                (hi_i, het_counts[j], hb, oh)
            } else {
                #[cfg(target_arch = "x86_64")]
                let r = if use_popcnt {
                    // SAFETY: runtime-verified `popcnt` above.
                    unsafe { king_missing_soa_popcnt(a0, a1, a2, b0, b1, b2) }
                } else {
                    king_missing_soa_scalar(a0, a1, a2, b0, b1, b2)
                };
                #[cfg(not(target_arch = "x86_64"))]
                let r = king_missing_soa_scalar(a0, a1, a2, b0, b1, b2);
                r
            };
            row.push(finalize(hi, hj, hb, oh));
            j += 1;
        }
        pb.inc((n_samples - 1 - i) as u64);
        row
    };

    #[cfg(feature = "parallel")]
    if n_samples >= 32 {
        use rayon::prelude::*;
        let rows: Vec<Vec<f64>> = (0..n_samples.saturating_sub(1))
            .into_par_iter()
            .map(compute_row)
            .collect();
        return Ok(rows.into_iter().flatten().collect());
    }

    let mut out = Vec::with_capacity(pairs);
    for i in 0..n_samples.saturating_sub(1) {
        out.extend(compute_row(i));
    }
    Ok(out)
}

/// All-pairs Hudson's FST across `K >= 2` populations in condensed upper-triangle order (`i < j`).
///
/// Each entry in `populations` must have the same length (`n_variants`). Uses a branchless
/// auto-vectorizable allele-frequency fast path when all sites are biallelic with `complete >= 2`.
pub fn all_pairs_fst(populations: &[&[Counts]]) -> Result<Vec<f64>> {
    let k = populations.len();
    if k < 2 {
        return Err("all_pairs_fst requires at least two populations".into());
    }
    let n = populations[0].len();
    if populations.iter().any(|p| p.len() != n) {
        return Err("population allele count arrays must share length".into());
    }

    // Check fast path: every site in every population is biallelic with >= 2 called chromosomes.
    let all_biallelic_complete = populations.iter().all(|pop| {
        pop.iter()
            .all(|c| c.alleles[0] + c.alleles[1] >= 2 && c.alleles[2] == 0 && c.alleles[3] == 0)
    });

    let mut pairs = Vec::with_capacity(k * (k - 1) / 2);
    for i in 0..k {
        for j in (i + 1)..k {
            pairs.push((i, j));
        }
    }

    if all_biallelic_complete {
        // Precompute `p[i][v]` and `0.5 * pi[i][v]` once so each pair is pure branchless FMAs.
        let mut p_mat = vec![0.0f64; k * n];
        let mut hpi_mat = vec![0.0f64; k * n];
        for (pi, pop) in populations.iter().enumerate() {
            let p_row = &mut p_mat[pi * n..(pi + 1) * n];
            let h_row = &mut hpi_mat[pi * n..(pi + 1) * n];
            for (v, c) in pop.iter().enumerate() {
                let a0 = c.alleles[0] as f64;
                let a1 = c.alleles[1] as f64;
                let nf = a0 + a1;
                p_row[v] = a1 / nf;
                h_row[v] = (a0 * a1) / (nf * (nf - 1.0));
            }
        }
        let eval_fast = |(i, j): (usize, usize)| -> f64 {
            let pi = &p_mat[i * n..(i + 1) * n];
            let pj = &p_mat[j * n..(j + 1) * n];
            let hi = &hpi_mat[i * n..(i + 1) * n];
            let hj = &hpi_mat[j * n..(j + 1) * n];
            let mut d_sum = 0.0f64;
            let mut h_sum = 0.0f64;
            for v in 0..n {
                let a = pi[v];
                let b = pj[v];
                d_sum += a + b - 2.0 * a * b;
                h_sum += hi[v] + hj[v];
            }
            if d_sum == 0.0 {
                f64::NAN
            } else {
                (d_sum - h_sum) / d_sum
            }
        };
        #[cfg(feature = "parallel")]
        if pairs.len() >= 16 {
            use rayon::prelude::*;
            return Ok(pairs.into_par_iter().map(eval_fast).collect());
        }
        return Ok(pairs.into_iter().map(eval_fast).collect());
    }

    let within: Vec<Vec<Option<f64>>> = populations
        .iter()
        .map(|pop| pop.iter().map(Counts::within).collect())
        .collect();
    let eval = |(i, j): (usize, usize)| -> f64 {
        let mut num = 0.0f64;
        let mut den = 0.0f64;
        for v in 0..n {
            if let (Some(pa), Some(pb), Some(d)) = (
                within[i][v],
                within[j][v],
                populations[i][v].between(&populations[j][v]),
            ) {
                num += d - 0.5 * (pa + pb);
                den += d;
            }
        }
        if den == 0.0 { f64::NAN } else { num / den }
    };
    #[cfg(feature = "parallel")]
    if pairs.len() >= 16 {
        use rayon::prelude::*;
        return Ok(pairs.into_par_iter().map(eval).collect());
    }
    Ok(pairs.into_iter().map(eval).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn transpose_samples_and_scan_grm_row_match_scalar() {
        let mut seed = 0xfeed_face_cafe_babeu64;
        let mut next_u8 = || -> u8 {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 56) as u8
        };

        for nv in [0, 1, 7, 8, 9, 15, 16, 17, 31, 32, 33, 49] {
            for ns in [0, 1, 7, 8, 9, 15, 16, 17, 31, 32, 33, 49] {
                let x: Vec<i8> = (0..nv * ns).map(|_| next_u8() as i8).collect();
                let got = transpose_samples(&x, nv, ns);
                assert_eq!(got.len(), nv * ns);
                for v in 0..nv {
                    for s in 0..ns {
                        assert_eq!(
                            got[s * nv + v],
                            x[v * ns + s],
                            "nv={nv} ns={ns} v={v} s={s}"
                        );
                    }
                }
            }
        }

        // scan_grm_row_u8: every tail length 0..=140 plus BLOCK=127 boundary (8128, 8129).
        let ref_scan = |row: &[i8]| -> std::result::Result<(u64, usize, bool), ()> {
            let mut sum = 0u64;
            let mut called = 0usize;
            let mut miss = false;
            for &g in row {
                if g > 2 {
                    return Err(());
                }
                if g < 0 {
                    miss = true;
                } else {
                    sum += g as u64;
                    called += 1;
                }
            }
            Ok((sum, called, miss))
        };
        for len in (0..=140).chain([8127, 8128, 8129, 16256, 16257]) {
            let row: Vec<i8> = (0..len)
                .map(|_| match next_u8() % 4 {
                    0 => 0,
                    1 => 1,
                    2 => 2,
                    _ => -((next_u8() % 127) as i8 + 1),
                })
                .collect();
            assert_eq!(scan_grm_row_u8(&row).ok(), ref_scan(&row).ok(), "len={len}");
            if len > 0 {
                let mut bad = row.clone();
                bad[len - 1] = 3;
                assert!(scan_grm_row_u8(&bad).is_err(), "len={len} val=3");
                bad[len - 1] = 127;
                assert!(scan_grm_row_u8(&bad).is_err(), "len={len} val=127");
            }
        }
        // All-2s at BLOCK=127 boundary to verify zero u8 overflow (2 * 127 = 254 <= 255).
        let all2 = vec![2i8; 8128 + 64];
        assert_eq!(
            scan_grm_row_u8(&all2).unwrap(),
            ((all2.len() * 2) as u64, all2.len(), false)
        );
    }
}
