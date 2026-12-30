//! Linkage disequilibrium (Rogers & Huff 2008) over diploid genotype dosages.
use crate::{Result, dot_f64};

fn validate_dosages(dosages: &[i8], n_variants: usize, n_samples: usize) -> Result<()> {
    let expected = n_variants
        .checked_mul(n_samples)
        .ok_or("dosage shape overflow")?;
    if dosages.len() != expected {
        return Err("invalid dosage matrix shape".into());
    }
    Ok(())
}

#[cfg(target_arch = "aarch64")]
#[inline]
fn summarize_complete_row(row: &[i8]) -> Option<(i64, i64)> {
    use core::arch::aarch64::{
        vaddlvq_s8, vaddlvq_s16, vget_high_s8, vget_low_s8, vld1q_s8, vminvq_s8, vmull_s8,
    };
    const BLOCK: usize = 256;
    let mut sum = 0i64;
    let mut sum_squares = 0i64;
    let vector_end = row.len() & !15;
    let ptr = row.as_ptr();
    let mut j = 0usize;
    while j < vector_end {
        let block_end = j.saturating_add(BLOCK).min(vector_end);
        while j < block_end {
            // SAFETY: `j + 16 <= vector_end <= row.len()`. After `vminvq_s8 < 0` check,
            // every lane is in `0..=127`, so `vmull_s8` yields `<= 16_129 <= i16::MAX`.
            unsafe {
                let values = vld1q_s8(ptr.add(j));
                if vminvq_s8(values) < 0 {
                    return None;
                }
                sum += i64::from(vaddlvq_s8(values));
                let low = vget_low_s8(values);
                let high = vget_high_s8(values);
                sum_squares += i64::from(vaddlvq_s16(vmull_s8(low, low)));
                sum_squares += i64::from(vaddlvq_s16(vmull_s8(high, high)));
            }
            j += 16;
        }
    }
    while j < row.len() {
        let x = row[j];
        if x < 0 {
            return None;
        }
        let value = i64::from(x);
        sum += value;
        sum_squares += value * value;
        j += 1;
    }
    Some((sum, sum_squares))
}

#[cfg(target_arch = "aarch64")]
#[inline]
fn normalize_row_neon(row: &[i8], dst: &mut [f64], mean: f64, inv_norm: f64) {
    use core::arch::aarch64::{
        vcvtq_f64_s64, vdupq_n_f64, vfmaq_f64, vget_high_s8, vget_high_s16, vget_high_s32,
        vget_low_s8, vget_low_s16, vget_low_s32, vld1q_s8, vmovl_s8, vmovl_s16, vmovl_s32,
        vst1q_f64,
    };
    assert!(dst.len() >= row.len(), "normalize dst slice too short");
    // SAFETY: pure NEON register initialization.
    let (inv_v, offset_v) = unsafe { (vdupq_n_f64(inv_norm), vdupq_n_f64(-mean * inv_norm)) };
    let vector_end = row.len() & !15;
    let src = row.as_ptr();
    let out = dst.as_mut_ptr();
    let mut j = 0usize;
    while j < vector_end {
        // SAFETY: `j + 16 <= vector_end <= row.len() <= dst.len()`.
        unsafe {
            let values = vld1q_s8(src.add(j));
            let lo16 = vmovl_s8(vget_low_s8(values));
            let hi16 = vmovl_s8(vget_high_s8(values));
            let a = vmovl_s16(vget_low_s16(lo16));
            let b = vmovl_s16(vget_high_s16(lo16));
            let c = vmovl_s16(vget_low_s16(hi16));
            let d = vmovl_s16(vget_high_s16(hi16));
            vst1q_f64(
                out.add(j),
                vfmaq_f64(offset_v, vcvtq_f64_s64(vmovl_s32(vget_low_s32(a))), inv_v),
            );
            vst1q_f64(
                out.add(j + 2),
                vfmaq_f64(offset_v, vcvtq_f64_s64(vmovl_s32(vget_high_s32(a))), inv_v),
            );
            vst1q_f64(
                out.add(j + 4),
                vfmaq_f64(offset_v, vcvtq_f64_s64(vmovl_s32(vget_low_s32(b))), inv_v),
            );
            vst1q_f64(
                out.add(j + 6),
                vfmaq_f64(offset_v, vcvtq_f64_s64(vmovl_s32(vget_high_s32(b))), inv_v),
            );
            vst1q_f64(
                out.add(j + 8),
                vfmaq_f64(offset_v, vcvtq_f64_s64(vmovl_s32(vget_low_s32(c))), inv_v),
            );
            vst1q_f64(
                out.add(j + 10),
                vfmaq_f64(offset_v, vcvtq_f64_s64(vmovl_s32(vget_high_s32(c))), inv_v),
            );
            vst1q_f64(
                out.add(j + 12),
                vfmaq_f64(offset_v, vcvtq_f64_s64(vmovl_s32(vget_low_s32(d))), inv_v),
            );
            vst1q_f64(
                out.add(j + 14),
                vfmaq_f64(offset_v, vcvtq_f64_s64(vmovl_s32(vget_high_s32(d))), inv_v),
            );
        }
        j += 16;
    }
    while j < row.len() {
        dst[j] = (row[j] as f64 - mean) * inv_norm;
        j += 1;
    }
}

/// AVX2 summarize `(sum, sum_squares)` for a complete row of non-negative `i8` dosages.
///
/// # Safety
/// Caller must verify `avx2` support.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn summarize_complete_row_avx2(row: &[i8]) -> Option<(i64, i64)> {
    use core::arch::x86_64::*;
    const BATCH: usize = 16_384;
    let n = row.len();
    let ptr = row.as_ptr();
    let zero128 = _mm_setzero_si128();
    let mut sum = 0i64;
    let mut sum_sq = 0i64;
    let mut j = 0usize;
    let full = n & !15;
    while j < full {
        let batch_end = j.saturating_add(BATCH * 16).min(full);
        let mut acc_sq = _mm256_setzero_si256();
        let mut acc_s = _mm_setzero_si128();
        while j < batch_end {
            // SAFETY: `j + 16 <= full <= n`.
            unsafe {
                let v8 = _mm_loadu_si128(ptr.add(j).cast::<__m128i>());
                if _mm_movemask_epi8(v8) != 0 {
                    return None;
                }
                let v16 = _mm256_cvtepi8_epi16(v8);
                acc_sq = _mm256_add_epi32(acc_sq, _mm256_madd_epi16(v16, v16));
                acc_s = _mm_add_epi64(acc_s, _mm_sad_epu8(v8, zero128));
            }
            j += 16;
        }
        let mut sq_lanes = [0i32; 8];
        let mut s_lanes = [0i64; 2];
        // SAFETY: local arrays hold 32 and 16 bytes respectively.
        unsafe {
            _mm256_storeu_si256(sq_lanes.as_mut_ptr().cast::<__m256i>(), acc_sq);
            _mm_storeu_si128(s_lanes.as_mut_ptr().cast::<__m128i>(), acc_s);
        }
        for &v in &sq_lanes {
            sum_sq += i64::from(v as u32);
        }
        sum += s_lanes[0] + s_lanes[1];
    }
    while j < n {
        let x = row[j];
        if x < 0 {
            return None;
        }
        let v = i64::from(x);
        sum += v;
        sum_sq += v * v;
        j += 1;
    }
    Some((sum, sum_sq))
}

/// AVX2 pre-center and L2-normalize `row` into `dst`.
///
/// # Safety
/// Caller must verify `avx2` support; `row.len() == dst.len()`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn normalize_row_avx2(row: &[i8], dst: &mut [f64], mean: f64, inv_norm: f64) {
    use core::arch::x86_64::*;
    let v_mean = _mm256_set1_pd(mean);
    let v_inv = _mm256_set1_pd(inv_norm);
    let n = row.len();
    let mut j = 0usize;
    while n - j >= 4 {
        // SAFETY: `j + 4 <= n == dst.len()`.
        unsafe {
            let v32 = _mm_cvtepi8_epi32(_mm_loadu_si32(row.as_ptr().add(j).cast()));
            let vf = _mm256_cvtepi32_pd(v32);
            let out = _mm256_mul_pd(_mm256_sub_pd(vf, v_mean), v_inv);
            _mm256_storeu_pd(dst.as_mut_ptr().add(j), out);
        }
        j += 4;
    }
    while j < n {
        dst[j] = (row[j] as f64 - mean) * inv_norm;
        j += 1;
    }
}

/// Pre-center and L2-normalize complete rows so pairwise correlations reduce to dot products.
///
/// Uses a single-pass NEON summarize + normalize kernel on `aarch64` (discovered with
/// `ideavolve`, task `ld_normalize_complete_rows`, 7.25x holdout) and an AVX2 equivalent
/// on `x86_64`.
fn normalize_complete_rows(
    dosages: &[i8],
    n_variants: usize,
    n_samples: usize,
) -> (Vec<bool>, Vec<f64>, Vec<bool>) {
    #[cfg(target_arch = "aarch64")]
    {
        let output_len = n_variants * n_samples;
        assert!(dosages.len() >= output_len, "dosages slice too short");
        let mut complete = vec![false; n_variants];
        let mut normalized = vec![0.0f64; output_len];
        let mut valid_norm = vec![false; n_variants];
        if n_samples == 0 {
            complete.fill(true);
            return (complete, normalized, valid_norm);
        }
        let n = n_samples as f64;
        for i in 0..n_variants {
            let start = i * n_samples;
            let row = &dosages[start..start + n_samples];
            let Some((sum, sum_squares)) = summarize_complete_row(row) else {
                continue;
            };
            complete[i] = true;
            if n_samples < 2 {
                continue;
            }
            let sum_f = sum as f64;
            let mean = sum_f / n;
            let num = (n_samples as i128) * (sum_squares as i128) - (sum as i128) * (sum as i128);
            if num > 0 {
                let ss = (num as f64) / n;
                let inv_norm = 1.0 / ss.sqrt();
                normalize_row_neon(
                    row,
                    &mut normalized[start..start + n_samples],
                    mean,
                    inv_norm,
                );
                valid_norm[i] = true;
            }
        }
        (complete, normalized, valid_norm)
    }

    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") {
            let output_len = n_variants
                .checked_mul(n_samples)
                .expect("dosage shape overflow");
            assert!(dosages.len() >= output_len, "dosages slice too short");
            let mut complete = vec![false; n_variants];
            let mut normalized = vec![0.0f64; output_len];
            let mut valid_norm = vec![false; n_variants];
            if n_samples == 0 {
                complete.fill(true);
                return (complete, normalized, valid_norm);
            }
            let n = n_samples as f64;
            for i in 0..n_variants {
                let start = i * n_samples;
                let row = &dosages[start..start + n_samples];
                // SAFETY: runtime-verified `avx2` support above.
                let Some((sum, sum_squares)) = (unsafe { summarize_complete_row_avx2(row) }) else {
                    continue;
                };
                complete[i] = true;
                if n_samples < 2 {
                    continue;
                }
                let mean = (sum as f64) / n;
                let num =
                    (n_samples as i128) * (sum_squares as i128) - (sum as i128) * (sum as i128);
                if num > 0 {
                    let ss = (num as f64) / n;
                    let inv_norm = 1.0 / ss.sqrt();
                    // SAFETY: runtime-verified `avx2` support above.
                    unsafe {
                        normalize_row_avx2(
                            row,
                            &mut normalized[start..start + n_samples],
                            mean,
                            inv_norm,
                        );
                    }
                    valid_norm[i] = true;
                }
            }
            return (complete, normalized, valid_norm);
        }
    }

    #[cfg(not(target_arch = "aarch64"))]
    {
        let complete: Vec<bool> = dosages
            .chunks_exact(n_samples)
            .map(|row| row.iter().all(|&x| x >= 0))
            .collect();
        let mut normalized = vec![0.0f64; n_variants * n_samples];
        let mut valid_norm = vec![false; n_variants];
        let inv_n = if n_samples > 0 {
            1.0 / (n_samples as f64)
        } else {
            0.0
        };
        for i in 0..n_variants {
            if !complete[i] || n_samples < 2 {
                continue;
            }
            let src = &dosages[i * n_samples..(i + 1) * n_samples];
            let dst = &mut normalized[i * n_samples..(i + 1) * n_samples];
            let mean: f64 = src.iter().map(|&x| x as f64).sum::<f64>() * inv_n;
            let mut ss = 0.0f64;
            for (d, &x) in dst.iter_mut().zip(src) {
                let v = x as f64 - mean;
                *d = v;
                ss += v * v;
            }
            if ss > 0.0 {
                let inv_norm = 1.0 / ss.sqrt();
                for d in dst.iter_mut() {
                    *d *= inv_norm;
                }
                valid_norm[i] = true;
            }
        }
        (complete, normalized, valid_norm)
    }
}

#[inline]
fn pair_corrcoef(a: &[i8], b: &[i8], a_complete: bool, b_complete: bool) -> f64 {
    // Branchless i32 accumulation over 8-byte chunks for exact NEON/SSE2 vectorization.
    let mut n = 0i64;
    let mut sx = 0i64;
    let mut sy = 0i64;
    let mut sxx = 0i64;
    let mut syy = 0i64;
    let mut sxy = 0i64;
    if a_complete && b_complete {
        n = a.len() as i64;
        if a.len() <= 16_384 {
            let (ac, at) = a.as_chunks::<8>();
            let (bc, bt) = b.as_chunks::<8>();
            let (mut sxv, mut syv, mut sxxv, mut syyv, mut sxyv) =
                ([0i32; 8], [0i32; 8], [0i32; 8], [0i32; 8], [0i32; 8]);
            for (x, y) in ac.iter().zip(bc) {
                for k in 0..8 {
                    let xi = i32::from(x[k]);
                    let yi = i32::from(y[k]);
                    sxv[k] += xi;
                    syv[k] += yi;
                    sxxv[k] += xi * xi;
                    syyv[k] += yi * yi;
                    sxyv[k] += xi * yi;
                }
            }
            for k in 0..8 {
                sx += i64::from(sxv[k]);
                sy += i64::from(syv[k]);
                sxx += i64::from(sxxv[k]);
                syy += i64::from(syyv[k]);
                sxy += i64::from(sxyv[k]);
            }
            for (&x, &y) in at.iter().zip(bt) {
                let xi = i64::from(x);
                let yi = i64::from(y);
                sx += xi;
                sy += yi;
                sxx += xi * xi;
                syy += yi * yi;
                sxy += xi * yi;
            }
        } else {
            // Batch in chunks of 16,384 to prevent i32 overflow even on polyploid values up to 127.
            for (a_blk, b_blk) in a.chunks(16_384).zip(b.chunks(16_384)) {
                let (ac, at) = a_blk.as_chunks::<8>();
                let (bc, bt) = b_blk.as_chunks::<8>();
                let (mut sxv, mut syv, mut sxxv, mut syyv, mut sxyv) =
                    ([0i32; 8], [0i32; 8], [0i32; 8], [0i32; 8], [0i32; 8]);
                for (x, y) in ac.iter().zip(bc) {
                    for k in 0..8 {
                        let xi = i32::from(x[k]);
                        let yi = i32::from(y[k]);
                        sxv[k] += xi;
                        syv[k] += yi;
                        sxxv[k] += xi * xi;
                        syyv[k] += yi * yi;
                        sxyv[k] += xi * yi;
                    }
                }
                for k in 0..8 {
                    sx += i64::from(sxv[k]);
                    sy += i64::from(syv[k]);
                    sxx += i64::from(sxxv[k]);
                    syy += i64::from(syyv[k]);
                    sxy += i64::from(sxyv[k]);
                }
                for (&x, &y) in at.iter().zip(bt) {
                    let xi = i64::from(x);
                    let yi = i64::from(y);
                    sx += xi;
                    sy += yi;
                    sxx += xi * xi;
                    syy += yi * yi;
                    sxy += xi * yi;
                }
            }
        }
    } else if a.len() <= 16_384 {
        let (ac, at) = a.as_chunks::<8>();
        let (bc, bt) = b.as_chunks::<8>();
        let (mut nv, mut sxv, mut syv, mut sxxv, mut syyv, mut sxyv) = (
            [0i32; 8], [0i32; 8], [0i32; 8], [0i32; 8], [0i32; 8], [0i32; 8],
        );
        for (x, y) in ac.iter().zip(bc) {
            for k in 0..8 {
                let ok = i32::from((x[k] | y[k]) >= 0);
                let xi = i32::from(x[k]) * ok;
                let yi = i32::from(y[k]) * ok;
                nv[k] += ok;
                sxv[k] += xi;
                syv[k] += yi;
                sxxv[k] += xi * xi;
                syyv[k] += yi * yi;
                sxyv[k] += xi * yi;
            }
        }
        for k in 0..8 {
            n += i64::from(nv[k]);
            sx += i64::from(sxv[k]);
            sy += i64::from(syv[k]);
            sxx += i64::from(sxxv[k]);
            syy += i64::from(syyv[k]);
            sxy += i64::from(sxyv[k]);
        }
        for (&x, &y) in at.iter().zip(bt) {
            if x >= 0 && y >= 0 {
                let xi = i64::from(x);
                let yi = i64::from(y);
                n += 1;
                sx += xi;
                sy += yi;
                sxx += xi * xi;
                syy += yi * yi;
                sxy += xi * yi;
            }
        }
    } else {
        for (a_blk, b_blk) in a.chunks(16_384).zip(b.chunks(16_384)) {
            let (ac, at) = a_blk.as_chunks::<8>();
            let (bc, bt) = b_blk.as_chunks::<8>();
            let mut nv = [0i32; 8];
            let mut sxv = [0i32; 8];
            let mut syv = [0i32; 8];
            let mut sxxv = [0i32; 8];
            let mut syyv = [0i32; 8];
            let mut sxyv = [0i32; 8];
            for (x, y) in ac.iter().zip(bc) {
                for k in 0..8 {
                    let ok = i32::from((x[k] | y[k]) >= 0);
                    let xi = i32::from(x[k]) * ok;
                    let yi = i32::from(y[k]) * ok;
                    nv[k] += ok;
                    sxv[k] += xi;
                    syv[k] += yi;
                    sxxv[k] += xi * xi;
                    syyv[k] += yi * yi;
                    sxyv[k] += xi * yi;
                }
            }
            for k in 0..8 {
                n += i64::from(nv[k]);
                sx += i64::from(sxv[k]);
                sy += i64::from(syv[k]);
                sxx += i64::from(sxxv[k]);
                syy += i64::from(syyv[k]);
                sxy += i64::from(sxyv[k]);
            }
            for (&x, &y) in at.iter().zip(bt) {
                if x >= 0 && y >= 0 {
                    let xi = i64::from(x);
                    let yi = i64::from(y);
                    n += 1;
                    sx += xi;
                    sy += yi;
                    sxx += xi * xi;
                    syy += yi * yi;
                    sxy += xi * yi;
                }
            }
        }
    }
    if n < 2 {
        return f64::NAN;
    }
    let cov = (i128::from(n) * i128::from(sxy) - i128::from(sx) * i128::from(sy)) as f64;
    let vx = (i128::from(n) * i128::from(sxx) - i128::from(sx) * i128::from(sx)) as f64;
    let vy = (i128::from(n) * i128::from(syy) - i128::from(sy) * i128::from(sy)) as f64;
    if vx <= 0.0 || vy <= 0.0 {
        return f64::NAN;
    }
    (cov / (vx * vy).sqrt()).clamp(-1.0, 1.0)
}

/// SoA 64-sample bitboard per variant row (`h12: [het, hom2]` separated from `valid`)
/// for exact, branchless missing-aware Rogers & Huff `r` over diploid dosages (`0, 1, 2, <0`).
/// Keeping `[het, hom2]` separate from `valid` lets complete pairs in mixed-missingness
/// cohorts run at full 2-word bandwidth with zero `valid` cache pollution.
struct DosageBitboards {
    words: usize,
    n_samples: usize,
    all_complete: bool,
    /// Row-major `(n_variants, words)` pairs `[het, hom2]`.
    h12: Vec<[u64; 2]>,
    /// Row-major `(n_variants, words)` validity masks (empty when `all_complete`).
    valid: Vec<u64>,
    /// Per-variant completeness flag (`true` iff zero missing calls).
    complete: Vec<bool>,
    /// Precomputed `(sx, sxx, inv_sd)` for complete variants.
    sums: Vec<(i64, i64, f64)>,
}

/// AVX2 nibble-LUT `vpshufb` + `_mm256_sad_epu8` kernel for Rogers–Huff pair stats
/// with missingness. Processes 4 `[u64; 2]` pairs (= 4 `valid` words = 256 samples) per step,
/// keeping every `u8` lane `<= 31 * 8 = 248 <= 255` before widening to `u64`.
///
/// # Safety
/// Caller must verify `is_x86_feature_detected!("avx2")` and `popcnt`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "popcnt")]
unsafe fn pair_stats_missing_avx2(
    a_h12: &[[u64; 2]],
    a_val: &[u64],
    b_h12: &[[u64; 2]],
    b_val: &[u64],
) -> (i64, i64, i64, i64, i64, i64) {
    use core::arch::x86_64::*;
    let len = a_h12.len();
    assert!(
        a_val.len() >= len && b_h12.len() >= len && b_val.len() >= len,
        "bitboard slice length mismatch"
    );
    let lut = _mm256_setr_epi8(
        0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4, 0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3,
        3, 4,
    );
    let mask_lo = _mm256_set1_epi8(0x0f);
    let zero = _mm256_setzero_si256();
    // SAFETY: pure register initialization and bounds-checked `i + 2 <= len`.
    unsafe {
        let mut t_n = zero;
        let mut t_a = zero;
        let mut t_b = zero;
        let mut t_same = zero;
        let mut t_cross = zero;

        macro_rules! pop_add {
            ($acc:ident, $x:expr) => {{
                let v = $x;
                let lo = _mm256_shuffle_epi8(lut, _mm256_and_si256(v, mask_lo));
                let hi =
                    _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16::<4>(v), mask_lo));
                $acc = _mm256_add_epi8($acc, _mm256_add_epi8(lo, hi));
            }};
        }

        let mut i = 0usize;
        while len - i >= 2 {
            let steps = ((len - i) / 2).min(31);
            let mut acc_n = zero;
            let mut acc_a = zero;
            let mut acc_b = zero;
            let mut acc_same = zero;
            let mut acc_cross = zero;
            for _ in 0..steps {
                let av = _mm_loadu_si128(a_val.as_ptr().add(i).cast::<__m128i>());
                let bv = _mm_loadu_si128(b_val.as_ptr().add(i).cast::<__m128i>());
                let both128 = _mm_and_si128(av, bv);
                // Duplicate `[both0, both1]` into `[both0, both0, both1, both1]` so it aligns
                // with `[[a_h1, a_h2], [a_h1_next, a_h2_next]]`.
                let both_dup =
                    _mm256_permute4x64_epi64::<0b01_01_00_00>(_mm256_zextsi128_si256(both128));
                let ah = _mm256_and_si256(
                    _mm256_loadu_si256(a_h12.as_ptr().add(i).cast::<__m256i>()),
                    both_dup,
                );
                let bh = _mm256_and_si256(
                    _mm256_loadu_si256(b_h12.as_ptr().add(i).cast::<__m256i>()),
                    both_dup,
                );
                let bh_sw = _mm256_permute4x64_epi64::<0b10_11_00_01>(bh);
                let same = _mm256_and_si256(ah, bh);
                let cross = _mm256_and_si256(ah, bh_sw);
                pop_add!(acc_n, _mm256_zextsi128_si256(both128));
                pop_add!(acc_a, ah);
                pop_add!(acc_b, bh);
                pop_add!(acc_same, same);
                pop_add!(acc_cross, cross);
                i += 2;
            }
            t_n = _mm256_add_epi64(t_n, _mm256_sad_epu8(acc_n, zero));
            t_a = _mm256_add_epi64(t_a, _mm256_sad_epu8(acc_a, zero));
            t_b = _mm256_add_epi64(t_b, _mm256_sad_epu8(acc_b, zero));
            t_same = _mm256_add_epi64(t_same, _mm256_sad_epu8(acc_same, zero));
            t_cross = _mm256_add_epi64(t_cross, _mm256_sad_epu8(acc_cross, zero));
        }
        let mut vn = [0u64; 4];
        let mut va = [0u64; 4];
        let mut vb = [0u64; 4];
        let mut vs = [0u64; 4];
        let mut vc = [0u64; 4];
        _mm256_storeu_si256(vn.as_mut_ptr().cast::<__m256i>(), t_n);
        _mm256_storeu_si256(va.as_mut_ptr().cast::<__m256i>(), t_a);
        _mm256_storeu_si256(vb.as_mut_ptr().cast::<__m256i>(), t_b);
        _mm256_storeu_si256(vs.as_mut_ptr().cast::<__m256i>(), t_same);
        _mm256_storeu_si256(vc.as_mut_ptr().cast::<__m256i>(), t_cross);

        let mut n = (vn[0] + vn[1]) as i64;
        let mut c_a1 = (va[0] + va[2]) as i64;
        let mut c_a2 = (va[1] + va[3]) as i64;
        let mut c_b1 = (vb[0] + vb[2]) as i64;
        let mut c_b2 = (vb[1] + vb[3]) as i64;
        let mut c11 = (vs[0] + vs[2]) as i64;
        let mut c22 = (vs[1] + vs[3]) as i64;
        let mut cmid = (vc[0] + vc[1] + vc[2] + vc[3]) as i64;
        while i < len {
            let both = a_val[i] & b_val[i];
            let [h1i, h2i] = a_h12[i];
            let [h1j, h2j] = b_h12[i];
            let a1 = h1i & both;
            let a2 = h2i & both;
            let b1 = h1j & both;
            let b2 = h2j & both;
            n += both.count_ones() as i64;
            c_a1 += a1.count_ones() as i64;
            c_a2 += a2.count_ones() as i64;
            c_b1 += b1.count_ones() as i64;
            c_b2 += b2.count_ones() as i64;
            c11 += (a1 & b1).count_ones() as i64;
            cmid += (a1 & b2).count_ones() as i64 + (a2 & b1).count_ones() as i64;
            c22 += (a2 & b2).count_ones() as i64;
            i += 1;
        }
        (
            n,
            c_a1 + 2 * c_a2,
            c_b1 + 2 * c_b2,
            c_a1 + 4 * c_a2,
            c_b1 + 4 * c_b2,
            c11 + 2 * cmid + 4 * c22,
        )
    }
}

/// # Safety
/// Caller must verify `is_x86_feature_detected!("popcnt")`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "popcnt")]
unsafe fn pair_stats_missing_popcnt(
    a_h12: &[[u64; 2]],
    a_val: &[u64],
    b_h12: &[[u64; 2]],
    b_val: &[u64],
) -> (i64, i64, i64, i64, i64, i64) {
    let (mut n, mut sx, mut sy, mut sxx, mut syy, mut sxy) = (0i64, 0i64, 0i64, 0i64, 0i64, 0i64);
    for w in 0..a_h12.len() {
        let both = a_val[w] & b_val[w];
        let [h1i, h2i] = a_h12[w];
        let [h1j, h2j] = b_h12[w];
        let a1 = h1i & both;
        let a2 = h2i & both;
        let b1 = h1j & both;
        let b2 = h2j & both;
        let c_a1 = a1.count_ones() as i64;
        let c_a2 = a2.count_ones() as i64;
        let c_b1 = b1.count_ones() as i64;
        let c_b2 = b2.count_ones() as i64;
        n += both.count_ones() as i64;
        sx += c_a1 + 2 * c_a2;
        sy += c_b1 + 2 * c_b2;
        sxx += c_a1 + 4 * c_a2;
        syy += c_b1 + 4 * c_b2;
        sxy += (a1 & b1).count_ones() as i64
            + 2 * ((a1 & b2).count_ones() as i64 + (a2 & b1).count_ones() as i64)
            + 4 * (a2 & b2).count_ones() as i64;
    }
    (n, sx, sy, sxx, syy, sxy)
}

/// NEON `vld2q_u64` + `vcntq_u8` kernel for Rogers–Huff pair stats with missingness
/// (discovered with `ideavolve`, task `ld_pair_stats`). Unrolls two 2-word pairs per
/// iteration with bounded `u16` accumulators (`BLOCK = 2048` => max lane sum `32_768`).
#[cfg(target_arch = "aarch64")]
#[inline]
fn pair_stats_missing_neon(
    a_h12: &[[u64; 2]],
    a_val: &[u64],
    b_h12: &[[u64; 2]],
    b_val: &[u64],
) -> (i64, i64, i64, i64, i64, i64) {
    use core::arch::aarch64::*;
    const BLOCK: usize = 2048;

    let len = a_h12.len();
    assert!(
        a_val.len() >= len && b_h12.len() >= len && b_val.len() >= len,
        "bitboard slice length mismatch"
    );

    #[inline(always)]
    unsafe fn popcount_wide(x: uint64x2_t) -> uint16x8_t {
        // SAFETY: pure NEON popcount + pairwise widen.
        unsafe { vpaddlq_u8(vcntq_u8(vreinterpretq_u8_u64(x))) }
    }
    #[inline(always)]
    unsafe fn reduce_wide(x: uint16x8_t) -> i64 {
        // SAFETY: pure NEON horizontal sum.
        unsafe { vaddvq_u16(x) as i64 }
    }

    let (mut n, mut a1_count, mut a2_count, mut b1_count, mut b2_count) =
        (0i64, 0i64, 0i64, 0i64, 0i64);
    let (mut c11_count, mut c_mid_count, mut c22_count) = (0i64, 0i64, 0i64);
    let mut i = 0usize;

    // SAFETY: `assert!` above guarantees all four slices have length >= `len`.
    // Each `pairs` iteration reads 2 `[u64; 2]` pairs (or 4 in the unrolled loop)
    // strictly inside `0..len`. `pairs <= 2048` bounds each `u16` lane to <= `32_768`.
    // `h1` and `h2` are disjoint bitboards (set exclusively for dosage 1 and 2), so
    // `popcount((a1 & b2) | (a2 & b1)) == popcount(a1 & b2) + popcount(a2 & b1)`.
    unsafe {
        while len - i >= 2 {
            let pairs = ((len - i) / 2).min(BLOCK);
            let mut an = vdupq_n_u16(0);
            let mut aa1 = vdupq_n_u16(0);
            let mut aa2 = vdupq_n_u16(0);
            let mut ab1 = vdupq_n_u16(0);
            let mut ab2 = vdupq_n_u16(0);
            let mut ac11 = vdupq_n_u16(0);
            let mut ac_mid = vdupq_n_u16(0);
            let mut ac22 = vdupq_n_u16(0);

            let mut p = 0usize;
            while p + 1 < pairs {
                let ah0 = vld2q_u64(a_h12.as_ptr().add(i).cast::<u64>());
                let bh0 = vld2q_u64(b_h12.as_ptr().add(i).cast::<u64>());
                let av0 = vld1q_u64(a_val.as_ptr().add(i));
                let bv0 = vld1q_u64(b_val.as_ptr().add(i));
                let both0 = vandq_u64(av0, bv0);
                let a10 = vandq_u64(ah0.0, both0);
                let a20 = vandq_u64(ah0.1, both0);
                let b10 = vandq_u64(bh0.0, both0);
                let b20 = vandq_u64(bh0.1, both0);
                let c110 = vandq_u64(a10, b10);
                let cmid0 = vorrq_u64(vandq_u64(a10, b20), vandq_u64(a20, b10));
                let c220 = vandq_u64(a20, b20);

                let ah1 = vld2q_u64(a_h12.as_ptr().add(i + 2).cast::<u64>());
                let bh1 = vld2q_u64(b_h12.as_ptr().add(i + 2).cast::<u64>());
                let av1 = vld1q_u64(a_val.as_ptr().add(i + 2));
                let bv1 = vld1q_u64(b_val.as_ptr().add(i + 2));
                let both1 = vandq_u64(av1, bv1);
                let a11 = vandq_u64(ah1.0, both1);
                let a21 = vandq_u64(ah1.1, both1);
                let b11 = vandq_u64(bh1.0, both1);
                let b21 = vandq_u64(bh1.1, both1);
                let c111 = vandq_u64(a11, b11);
                let cmid1 = vorrq_u64(vandq_u64(a11, b21), vandq_u64(a21, b11));
                let c221 = vandq_u64(a21, b21);

                an = vaddq_u16(an, popcount_wide(both0));
                an = vaddq_u16(an, popcount_wide(both1));
                aa1 = vaddq_u16(aa1, popcount_wide(a10));
                aa1 = vaddq_u16(aa1, popcount_wide(a11));
                aa2 = vaddq_u16(aa2, popcount_wide(a20));
                aa2 = vaddq_u16(aa2, popcount_wide(a21));
                ab1 = vaddq_u16(ab1, popcount_wide(b10));
                ab1 = vaddq_u16(ab1, popcount_wide(b11));
                ab2 = vaddq_u16(ab2, popcount_wide(b20));
                ab2 = vaddq_u16(ab2, popcount_wide(b21));
                ac11 = vaddq_u16(ac11, popcount_wide(c110));
                ac11 = vaddq_u16(ac11, popcount_wide(c111));
                ac_mid = vaddq_u16(ac_mid, popcount_wide(cmid0));
                ac_mid = vaddq_u16(ac_mid, popcount_wide(cmid1));
                ac22 = vaddq_u16(ac22, popcount_wide(c220));
                ac22 = vaddq_u16(ac22, popcount_wide(c221));

                i += 4;
                p += 2;
            }
            if p < pairs {
                let ah = vld2q_u64(a_h12.as_ptr().add(i).cast::<u64>());
                let bh = vld2q_u64(b_h12.as_ptr().add(i).cast::<u64>());
                let av = vld1q_u64(a_val.as_ptr().add(i));
                let bv = vld1q_u64(b_val.as_ptr().add(i));
                let both = vandq_u64(av, bv);
                let a1 = vandq_u64(ah.0, both);
                let a2 = vandq_u64(ah.1, both);
                let b1 = vandq_u64(bh.0, both);
                let b2 = vandq_u64(bh.1, both);
                let c11 = vandq_u64(a1, b1);
                let c_mid = vorrq_u64(vandq_u64(a1, b2), vandq_u64(a2, b1));
                let c22 = vandq_u64(a2, b2);

                an = vaddq_u16(an, popcount_wide(both));
                aa1 = vaddq_u16(aa1, popcount_wide(a1));
                aa2 = vaddq_u16(aa2, popcount_wide(a2));
                ab1 = vaddq_u16(ab1, popcount_wide(b1));
                ab2 = vaddq_u16(ab2, popcount_wide(b2));
                ac11 = vaddq_u16(ac11, popcount_wide(c11));
                ac_mid = vaddq_u16(ac_mid, popcount_wide(c_mid));
                ac22 = vaddq_u16(ac22, popcount_wide(c22));
                i += 2;
            }

            n += reduce_wide(an);
            a1_count += reduce_wide(aa1);
            a2_count += reduce_wide(aa2);
            b1_count += reduce_wide(ab1);
            b2_count += reduce_wide(ab2);
            c11_count += reduce_wide(ac11);
            c_mid_count += reduce_wide(ac_mid);
            c22_count += reduce_wide(ac22);
        }
    }

    while i < len {
        let both = a_val[i] & b_val[i];
        let a1 = a_h12[i][0] & both;
        let a2 = a_h12[i][1] & both;
        let b1 = b_h12[i][0] & both;
        let b2 = b_h12[i][1] & both;
        n += both.count_ones() as i64;
        a1_count += a1.count_ones() as i64;
        a2_count += a2.count_ones() as i64;
        b1_count += b1.count_ones() as i64;
        b2_count += b2.count_ones() as i64;
        c11_count += (a1 & b1).count_ones() as i64;
        c_mid_count += ((a1 & b2) | (a2 & b1)).count_ones() as i64;
        c22_count += (a2 & b2).count_ones() as i64;
        i += 1;
    }

    (
        n,
        a1_count + 2 * a2_count,
        b1_count + 2 * b2_count,
        a1_count + 4 * a2_count,
        b1_count + 4 * b2_count,
        c11_count + 2 * c_mid_count + 4 * c22_count,
    )
}

#[cfg(not(target_arch = "aarch64"))]
#[inline]
fn pair_stats_missing_scalar(
    a_h12: &[[u64; 2]],
    a_val: &[u64],
    b_h12: &[[u64; 2]],
    b_val: &[u64],
) -> (i64, i64, i64, i64, i64, i64) {
    let (mut n, mut sx, mut sy, mut sxx, mut syy, mut sxy) = (0i64, 0i64, 0i64, 0i64, 0i64, 0i64);
    for w in 0..a_h12.len() {
        let both = a_val[w] & b_val[w];
        let [h1i, h2i] = a_h12[w];
        let [h1j, h2j] = b_h12[w];
        let a1 = h1i & both;
        let a2 = h2i & both;
        let b1 = h1j & both;
        let b2 = h2j & both;
        let c_a1 = a1.count_ones() as i64;
        let c_a2 = a2.count_ones() as i64;
        let c_b1 = b1.count_ones() as i64;
        let c_b2 = b2.count_ones() as i64;
        n += both.count_ones() as i64;
        sx += c_a1 + 2 * c_a2;
        sy += c_b1 + 2 * c_b2;
        sxx += c_a1 + 4 * c_a2;
        syy += c_b1 + 4 * c_b2;
        sxy += (a1 & b1).count_ones() as i64
            + 2 * ((a1 & b2).count_ones() as i64 + (a2 & b1).count_ones() as i64)
            + 4 * (a2 & b2).count_ones() as i64;
    }
    (n, sx, sy, sxx, syy, sxy)
}

#[inline]
fn finalize_r(n: i64, sx: i64, sy: i64, sxx: i64, syy: i64, sxy: i64) -> f64 {
    if n < 2 {
        return f64::NAN;
    }
    let cov = (i128::from(n) * i128::from(sxy) - i128::from(sx) * i128::from(sy)) as f64;
    let vx = (i128::from(n) * i128::from(sxx) - i128::from(sx) * i128::from(sx)) as f64;
    let vy = (i128::from(n) * i128::from(syy) - i128::from(sy) * i128::from(sy)) as f64;
    if vx <= 0.0 || vy <= 0.0 {
        return f64::NAN;
    }
    (cov / (vx * vy).sqrt()).clamp(-1.0, 1.0)
}

/// Pack one row of diploid dosages (`0, 1, 2`, negative = missing, `> 2` = invalid -> `None`)
/// into 64-sample bitboards `[het, hom2]` and `valid` using NEON on `aarch64`
/// (discovered with `ideavolve`, task `ld_pack_row`).
#[cfg(target_arch = "aarch64")]
#[inline]
fn pack_dosage_row_neon(
    row: &[i8],
    dst_h: &mut [[u64; 2]],
    dst_v: &mut [u64],
) -> Option<(bool, i64, i64)> {
    use core::arch::aarch64::*;
    const WEIGHTS: [u8; 8] = [1, 2, 4, 8, 16, 32, 64, 128];

    #[inline(always)]
    unsafe fn pack16(row: *const i8, weights: uint8x8_t) -> (u16, u16, u16, int8x16_t) {
        #[inline(always)]
        unsafe fn pack8(mask: uint8x8_t, weights: uint8x8_t) -> u8 {
            // SAFETY: pure NEON bitwise + horizontal sum intrinsics.
            unsafe { vaddv_u8(vand_u8(mask, weights)) }
        }
        // SAFETY: caller guarantees `row..row.add(16)` is in bounds.
        unsafe {
            let values = vld1q_s8(row);
            let has_missing = vminvq_s8(values) < 0;
            let valid_bits = if has_missing {
                let valid = vcgeq_s8(values, vdupq_n_s8(0));
                (pack8(vget_low_u8(valid), weights) as u16)
                    | ((pack8(vget_high_u8(valid), weights) as u16) << 8)
            } else {
                u16::MAX
            };
            let het = vceqq_s8(values, vdupq_n_s8(1));
            let hom2 = vceqq_s8(values, vdupq_n_s8(2));
            let het_bits = (pack8(vget_low_u8(het), weights) as u16)
                | ((pack8(vget_high_u8(het), weights) as u16) << 8);
            let hom2_bits = (pack8(vget_low_u8(hom2), weights) as u16)
                | ((pack8(vget_high_u8(hom2), weights) as u16) << 8);
            (valid_bits, het_bits, hom2_bits, values)
        }
    }

    let words = row.len().div_ceil(64);
    assert!(
        dst_h.len() >= words && dst_v.len() >= words,
        "bitboard destination slice too short"
    );
    // SAFETY: `WEIGHTS` is an 8-byte static array.
    let weights = unsafe { vld1_u8(WEIGHTS.as_ptr()) };
    let mut all_valid = true;
    let mut c1 = 0i64;
    let mut c2 = 0i64;
    let mut start = 0usize;
    let mut wi = 0usize;

    while start < row.len() {
        let len = (row.len() - start).min(64);
        let mut val = 0u64;
        let mut het = 0u64;
        let mut hom2 = 0u64;
        let mut offset = 0usize;
        // SAFETY: pure NEON register initialization.
        let mut max_values = unsafe { vdupq_n_s8(i8::MIN) };
        while offset + 16 <= len {
            // SAFETY: `offset + 16 <= len <= row.len() - start` guarantees 16 readable bytes.
            let (v, h, h2, values) = unsafe { pack16(row.as_ptr().add(start + offset), weights) };
            // SAFETY: pure NEON lane-wise max.
            max_values = unsafe { vmaxq_s8(max_values, values) };
            val |= (v as u64) << offset;
            het |= (h as u64) << offset;
            hom2 |= (h2 as u64) << offset;
            offset += 16;
        }
        // SAFETY: pure NEON horizontal max.
        if unsafe { vmaxvq_s8(max_values) } > 2 {
            return None;
        }
        while offset < len {
            let g = row[start + offset];
            if g > 2 {
                return None;
            }
            let bit = 1u64 << offset;
            if g >= 0 {
                val |= bit;
            }
            if g == 1 {
                het |= bit;
            }
            if g == 2 {
                hom2 |= bit;
            }
            offset += 1;
        }
        let used_mask = if len == 64 {
            u64::MAX
        } else {
            (1u64 << len) - 1
        };
        all_valid &= val == used_mask;
        dst_h[wi] = [het, hom2];
        dst_v[wi] = val;
        c1 += het.count_ones() as i64;
        c2 += hom2.count_ones() as i64;
        start += len;
        wi += 1;
    }
    Some((all_valid, c1, c2))
}

/// AVX2 bit-packing of one row allowing missing values (`< 0`).
/// Returns `None` if any value is `> 2`.
///
/// # Safety
/// Caller must verify `avx2` support; `dst_h.len() == dst_v.len() == row.len().div_ceil(64)`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn pack_dosage_row_avx2(
    row: &[i8],
    dst_h: &mut [[u64; 2]],
    dst_v: &mut [u64],
) -> Option<(bool, i64, i64)> {
    use core::arch::x86_64::*;
    let one = _mm256_set1_epi8(1);
    let two = _mm256_set1_epi8(2);
    let mut all_valid = true;
    let mut c1 = 0i64;
    let mut c2 = 0i64;
    let mut start = 0usize;
    let mut wi = 0usize;
    while start < row.len() {
        let len = (row.len() - start).min(64);
        let (val, het, hom2) = if len == 64 {
            // SAFETY: `len == 64` guarantees `row[start..start + 64]` is in bounds.
            unsafe {
                let ptr = row.as_ptr().add(start);
                let v0 = _mm256_loadu_si256(ptr.cast::<__m256i>());
                let v1 = _mm256_loadu_si256(ptr.add(32).cast::<__m256i>());
                let bad = _mm256_or_si256(_mm256_cmpgt_epi8(v0, two), _mm256_cmpgt_epi8(v1, two));
                if _mm256_movemask_epi8(bad) != 0 {
                    return None;
                }
                let val_lo = !(_mm256_movemask_epi8(v0) as u32) as u64;
                let val_hi = !(_mm256_movemask_epi8(v1) as u32) as u64;
                let h1_lo = _mm256_movemask_epi8(_mm256_cmpeq_epi8(v0, one)) as u32 as u64;
                let h1_hi = _mm256_movemask_epi8(_mm256_cmpeq_epi8(v1, one)) as u32 as u64;
                let h2_lo = _mm256_movemask_epi8(_mm256_cmpeq_epi8(v0, two)) as u32 as u64;
                let h2_hi = _mm256_movemask_epi8(_mm256_cmpeq_epi8(v1, two)) as u32 as u64;
                (
                    val_lo | (val_hi << 32),
                    h1_lo | (h1_hi << 32),
                    h2_lo | (h2_hi << 32),
                )
            }
        } else {
            let mut val = 0u64;
            let mut het = 0u64;
            let mut hom2 = 0u64;
            for (bit_i, &g) in row[start..start + len].iter().enumerate() {
                if g > 2 {
                    return None;
                }
                if g >= 0 {
                    let bit = 1u64 << bit_i;
                    val |= bit;
                    if g == 1 {
                        het |= bit;
                    } else if g == 2 {
                        hom2 |= bit;
                    }
                }
            }
            (val, het, hom2)
        };
        let used_mask = if len == 64 {
            u64::MAX
        } else {
            (1u64 << len) - 1
        };
        all_valid &= val == used_mask;
        dst_h[wi] = [het, hom2];
        dst_v[wi] = val;
        c1 += het.count_ones() as i64;
        c2 += hom2.count_ones() as i64;
        start += len;
        wi += 1;
    }
    Some((all_valid, c1, c2))
}

impl DosageBitboards {
    fn try_pack(dosages: &[i8], n_variants: usize, n_samples: usize) -> Option<Self> {
        let words = n_samples.div_ceil(64);
        let mut h12 = vec![[0u64; 2]; n_variants * words];
        let mut valid = vec![0u64; n_variants * words];
        let mut complete = vec![true; n_variants];
        let mut sums = vec![(0i64, 0i64, 0.0f64); n_variants];
        let ns_i64 = n_samples as i64;
        #[cfg(target_arch = "x86_64")]
        let use_avx2 = is_x86_feature_detected!("avx2");
        let pack_row = |v: usize,
                        dst_h: &mut [[u64; 2]],
                        dst_v: &mut [u64],
                        comp_out: &mut bool,
                        sum_out: &mut (i64, i64, f64)|
         -> bool {
            let row = &dosages[v * n_samples..(v + 1) * n_samples];
            #[cfg(target_arch = "aarch64")]
            let Some((all_valid, c1, c2)) = pack_dosage_row_neon(row, dst_h, dst_v) else {
                return false;
            };
            #[cfg(target_arch = "x86_64")]
            let Some((all_valid, c1, c2)) = (if use_avx2 {
                // SAFETY: runtime-verified `avx2` support above.
                unsafe { pack_dosage_row_avx2(row, dst_h, dst_v) }
            } else {
                let mut all_valid = true;
                let mut c1 = 0i64;
                let mut c2 = 0i64;
                let mut ok = true;
                for (wi, chunk) in row.chunks(64).enumerate() {
                    let mut val = 0u64;
                    let mut het = 0u64;
                    let mut hom2 = 0u64;
                    for (bit_i, &g) in chunk.iter().enumerate() {
                        if g > 2 {
                            ok = false;
                            break;
                        }
                        let bit = 1u64 << bit_i;
                        if g >= 0 {
                            val |= bit;
                            het |= bit * u64::from(g == 1);
                            hom2 |= bit * u64::from(g == 2);
                        } else {
                            all_valid = false;
                        }
                    }
                    if !ok {
                        break;
                    }
                    dst_h[wi] = [het, hom2];
                    dst_v[wi] = val;
                    c1 += het.count_ones() as i64;
                    c2 += hom2.count_ones() as i64;
                }
                if ok { Some((all_valid, c1, c2)) } else { None }
            }) else {
                return false;
            };
            #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
            let (all_valid, c1, c2) = {
                let mut all_valid = true;
                let mut c1 = 0i64;
                let mut c2 = 0i64;
                for (wi, chunk) in row.chunks(64).enumerate() {
                    let mut val = 0u64;
                    let mut het = 0u64;
                    let mut hom2 = 0u64;
                    for (bit_i, &g) in chunk.iter().enumerate() {
                        if g > 2 {
                            return false;
                        }
                        let bit = 1u64 << bit_i;
                        if g >= 0 {
                            val |= bit;
                            het |= bit * u64::from(g == 1);
                            hom2 |= bit * u64::from(g == 2);
                        } else {
                            all_valid = false;
                        }
                    }
                    dst_h[wi] = [het, hom2];
                    dst_v[wi] = val;
                    c1 += het.count_ones() as i64;
                    c2 += hom2.count_ones() as i64;
                }
                (all_valid, c1, c2)
            };
            *comp_out = all_valid;
            let sx = c1 + 2 * c2;
            let sxx = c1 + 4 * c2;
            let vx = (ns_i64 * sxx - sx * sx) as f64;
            let inv_sd = if all_valid && vx > 0.0 {
                1.0 / vx.sqrt()
            } else {
                0.0
            };
            *sum_out = (sx, sxx, inv_sd);
            true
        };
        #[cfg(feature = "parallel")]
        let ok = if n_variants >= 256 {
            use rayon::prelude::*;
            use std::sync::atomic::{AtomicBool, Ordering};
            let ok_flag = AtomicBool::new(true);
            h12.par_chunks_mut(words)
                .zip(valid.par_chunks_mut(words))
                .zip(complete.par_iter_mut())
                .zip(sums.par_iter_mut())
                .enumerate()
                .for_each(|(v, (((dh, dv), co), so))| {
                    if !pack_row(v, dh, dv, co, so) {
                        ok_flag.store(false, Ordering::Relaxed);
                    }
                });
            ok_flag.load(Ordering::Relaxed)
        } else {
            let mut ok = true;
            for v in 0..n_variants {
                if !pack_row(
                    v,
                    &mut h12[v * words..(v + 1) * words],
                    &mut valid[v * words..(v + 1) * words],
                    &mut complete[v],
                    &mut sums[v],
                ) {
                    ok = false;
                    break;
                }
            }
            ok
        };
        #[cfg(not(feature = "parallel"))]
        let ok = {
            let mut ok = true;
            for v in 0..n_variants {
                if !pack_row(
                    v,
                    &mut h12[v * words..(v + 1) * words],
                    &mut valid[v * words..(v + 1) * words],
                    &mut complete[v],
                    &mut sums[v],
                ) {
                    ok = false;
                    break;
                }
            }
            ok
        };
        if !ok {
            return None;
        }
        let cohort_complete = complete.iter().all(|&c| c);
        if cohort_complete {
            valid = Vec::new();
        }
        Some(Self {
            words,
            n_samples,
            all_complete: cohort_complete,
            h12,
            valid,
            complete,
            sums,
        })
    }

    #[inline(always)]
    fn row_h12(&self, v: usize) -> &[[u64; 2]] {
        let start = v * self.words;
        &self.h12[start..start + self.words]
    }

    #[inline(always)]
    fn row_valid(&self, v: usize) -> &[u64] {
        let start = v * self.words;
        &self.valid[start..start + self.words]
    }

    #[inline(always)]
    fn pair_r_complete(&self, i: usize, j: usize, use_popcnt: bool) -> f64 {
        let (sx, _, inv_x) = self.sums[i];
        let (sy, _, inv_y) = self.sums[j];
        if inv_x == 0.0 || inv_y == 0.0 {
            return f64::NAN;
        }
        let ra = self.row_h12(i);
        let rb = self.row_h12(j);
        #[cfg(target_arch = "x86_64")]
        let sxy = if use_popcnt {
            // SAFETY: caller verified `is_x86_feature_detected!("popcnt")`.
            unsafe { sxy_2word_popcnt(ra, rb) }
        } else {
            sxy_2word_scalar(ra, rb)
        };
        #[cfg(target_arch = "aarch64")]
        let sxy = {
            let _ = use_popcnt;
            sxy_2word_neon(ra, rb)
        };
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        let sxy = {
            let _ = use_popcnt;
            sxy_2word_scalar(ra, rb)
        };
        let cov = ((self.n_samples as i64) * sxy) as f64 - (sx as f64) * (sy as f64);
        (cov * inv_x * inv_y).clamp(-1.0, 1.0)
    }

    #[inline(always)]
    fn pair_r_missing(&self, i: usize, j: usize, use_popcnt: bool) -> f64 {
        let ra_h = self.row_h12(i);
        let ra_v = self.row_valid(i);
        let rb_h = self.row_h12(j);
        let rb_v = self.row_valid(j);
        #[cfg(target_arch = "x86_64")]
        let (n, sx, sy, sxx, syy, sxy) = if use_popcnt && is_x86_feature_detected!("avx2") {
            // SAFETY: caller verified `popcnt` and runtime check verified `avx2` above.
            unsafe { pair_stats_missing_avx2(ra_h, ra_v, rb_h, rb_v) }
        } else if use_popcnt {
            // SAFETY: caller verified `is_x86_feature_detected!("popcnt")`.
            unsafe { pair_stats_missing_popcnt(ra_h, ra_v, rb_h, rb_v) }
        } else {
            pair_stats_missing_scalar(ra_h, ra_v, rb_h, rb_v)
        };
        #[cfg(target_arch = "aarch64")]
        let (n, sx, sy, sxx, syy, sxy) = {
            let _ = use_popcnt;
            pair_stats_missing_neon(ra_h, ra_v, rb_h, rb_v)
        };
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        let (n, sx, sy, sxx, syy, sxy) = {
            let _ = use_popcnt;
            pair_stats_missing_scalar(ra_h, ra_v, rb_h, rb_v)
        };
        finalize_r(n, sx, sy, sxx, syy, sxy)
    }

    #[inline(always)]
    fn pair_r(&self, i: usize, j: usize, use_popcnt: bool) -> f64 {
        if self.all_complete || (self.complete[i] && self.complete[j]) {
            self.pair_r_complete(i, j, use_popcnt)
        } else {
            self.pair_r_missing(i, j, use_popcnt)
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn pack_16_unchecked(
    values: core::arch::aarch64::int8x16_t,
    weights: core::arch::aarch64::uint8x16_t,
) -> (u16, u16) {
    use core::arch::aarch64::*;

    // SAFETY: NEON is baseline on aarch64; inputs are register values.
    unsafe {
        let one = vdupq_n_s8(1);
        let two = vdupq_n_s8(2);

        let bits1 = vandq_u8(vceqq_s8(values, one), weights);
        let bits2 = vandq_u8(vceqq_s8(values, two), weights);

        let low1 = vaddv_u8(vget_low_u8(bits1)) as u16;
        let high1 = vaddv_u8(vget_high_u8(bits1)) as u16;
        let low2 = vaddv_u8(vget_low_u8(bits2)) as u16;
        let high2 = vaddv_u8(vget_high_u8(bits2)) as u16;

        (low1 | (high1 << 8), low2 | (high2 << 8))
    }
}

/// # Safety
/// Caller must ensure at least 64 `i8` values are readable from `ptr`.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn pack_64_complete_neon(ptr: *const i8) -> Option<[u64; 2]> {
    use core::arch::aarch64::*;

    const WEIGHTS: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];

    // SAFETY: `WEIGHTS` is 16 bytes; caller guarantees `ptr` has >= 64 readable bytes.
    // NEON is baseline on aarch64.
    unsafe {
        let weights = vld1q_u8(WEIGHTS.as_ptr());
        let v0 = vld1q_s8(ptr);
        let v1 = vld1q_s8(ptr.add(16));
        let v2 = vld1q_s8(ptr.add(32));
        let v3 = vld1q_s8(ptr.add(48));

        // Unsigned max > 2 simultaneously rejects negative (missing) and > 2 values.
        let max01 = vmaxq_u8(vreinterpretq_u8_s8(v0), vreinterpretq_u8_s8(v1));
        let max23 = vmaxq_u8(vreinterpretq_u8_s8(v2), vreinterpretq_u8_s8(v3));
        if vmaxvq_u8(vmaxq_u8(max01, max23)) > 2 {
            return None;
        }

        let p0 = pack_16_unchecked(v0, weights);
        let p1 = pack_16_unchecked(v1, weights);
        let p2 = pack_16_unchecked(v2, weights);
        let p3 = pack_16_unchecked(v3, weights);

        Some([
            (p0.0 as u64) | ((p1.0 as u64) << 16) | ((p2.0 as u64) << 32) | ((p3.0 as u64) << 48),
            (p0.1 as u64) | ((p1.1 as u64) << 16) | ((p2.1 as u64) << 32) | ((p3.1 as u64) << 48),
        ])
    }
}

/// # Safety
/// Caller must ensure at least 16 `i8` values are readable from `ptr`.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn pack_16_checked_neon(ptr: *const i8) -> Option<(u16, u16)> {
    use core::arch::aarch64::*;

    const WEIGHTS: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];

    // SAFETY: Caller guarantees `ptr` has >= 16 readable bytes; `WEIGHTS` is 16 bytes.
    // NEON is baseline on aarch64.
    unsafe {
        let values = vld1q_s8(ptr);
        if vmaxvq_u8(vreinterpretq_u8_s8(values)) > 2 {
            return None;
        }

        Some(pack_16_unchecked(values, vld1q_u8(WEIGHTS.as_ptr())))
    }
}

/// NEON bit-weight `vaddv_u8` complete-case 2-word row packer
/// (discovered with `ideavolve`, task `ld_pack_complete_2word`).
#[inline]
fn pack_complete_row_2word(row: &[i8], dst: &mut [[u64; 2]]) -> bool {
    let words = row.len().div_ceil(64);
    assert!(
        dst.len() >= words,
        "2-word bitboard destination slice too short"
    );

    let mut base = 0usize;
    let mut wi = 0usize;

    #[cfg(target_arch = "aarch64")]
    {
        while row.len() - base >= 64 {
            // SAFETY: Loop guard ensures `row[base..base + 64]` is in bounds.
            let packed = match unsafe { pack_64_complete_neon(row.as_ptr().add(base)) } {
                Some(packed) => packed,
                None => return false,
            };
            dst[wi] = packed;
            base += 64;
            wi += 1;
        }

        if row.len() - base >= 16 {
            // SAFETY: Guard ensures `row[base..base + 16]` is in bounds.
            let packed = match unsafe { pack_16_checked_neon(row.as_ptr().add(base)) } {
                Some(packed) => packed,
                None => return false,
            };

            let mut h1 = packed.0 as u64;
            let mut h2 = packed.1 as u64;
            base += 16;

            while base < row.len() {
                let g = row[base];
                if !(0..=2).contains(&g) {
                    return false;
                }
                let bit = 1u64 << (base & 63);
                if g == 1 {
                    h1 |= bit;
                } else if g == 2 {
                    h2 |= bit;
                }
                base += 1;
            }

            dst[wi] = [h1, h2];
            return true;
        }
    }

    while base < row.len() {
        let end = core::cmp::min(base + 64, row.len());
        let mut h1 = 0u64;
        let mut h2 = 0u64;
        let mut pos = base;

        while pos < end {
            let g = row[pos];
            if !(0..=2).contains(&g) {
                return false;
            }
            let bit = 1u64 << (pos - base);
            if g == 1 {
                h1 |= bit;
            } else if g == 2 {
                h2 |= bit;
            }
            pos += 1;
        }

        dst[wi] = [h1, h2];
        wi += 1;
        base = end;
    }

    true
}

/// AVX2 validation + bit-packing of 64 complete diploid dosages (`0, 1, 2`) into `[h1, h2]`.
///
/// # Safety
/// Caller must verify `avx2` support and that `ptr` is valid for reads of 64 bytes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn pack_64_complete_avx2(ptr: *const i8) -> Option<[u64; 2]> {
    use core::arch::x86_64::*;
    let one = _mm256_set1_epi8(1);
    let two = _mm256_set1_epi8(2);
    // SAFETY: caller guarantees `ptr` is valid for reads of 64 bytes.
    unsafe {
        let v0 = _mm256_loadu_si256(ptr.cast::<__m256i>());
        let v1 = _mm256_loadu_si256(ptr.add(32).cast::<__m256i>());
        let ok0 = _mm256_cmpeq_epi8(_mm256_max_epu8(v0, two), two);
        let ok1 = _mm256_cmpeq_epi8(_mm256_max_epu8(v1, two), two);
        if _mm256_movemask_epi8(_mm256_and_si256(ok0, ok1)) != -1 {
            return None;
        }
        let h1_lo = _mm256_movemask_epi8(_mm256_cmpeq_epi8(v0, one)) as u32 as u64;
        let h1_hi = _mm256_movemask_epi8(_mm256_cmpeq_epi8(v1, one)) as u32 as u64;
        let h2_lo = _mm256_movemask_epi8(_mm256_cmpeq_epi8(v0, two)) as u32 as u64;
        let h2_hi = _mm256_movemask_epi8(_mm256_cmpeq_epi8(v1, two)) as u32 as u64;
        Some([h1_lo | (h1_hi << 32), h2_lo | (h2_hi << 32)])
    }
}

#[inline]
fn pack_complete_2word(
    dosages: &[i8],
    n_variants: usize,
    n_samples: usize,
) -> Option<Vec<[u64; 2]>> {
    let words = n_samples.div_ceil(64);
    let mut data = vec![[0u64; 2]; n_variants * words];
    #[cfg(target_arch = "x86_64")]
    let use_avx2 = is_x86_feature_detected!("avx2");
    let pack_one = |v: usize, dst: &mut [[u64; 2]]| -> bool {
        let row = &dosages[v * n_samples..(v + 1) * n_samples];
        #[cfg(target_arch = "x86_64")]
        if use_avx2 {
            let mut base = 0usize;
            let mut wi = 0usize;
            while row.len() - base >= 64 {
                // SAFETY: runtime-verified `avx2` support; `row[base..base + 64]` is in bounds.
                let Some(packed) = (unsafe { pack_64_complete_avx2(row.as_ptr().add(base)) })
                else {
                    return false;
                };
                dst[wi] = packed;
                base += 64;
                wi += 1;
            }
            if base < row.len() {
                let mut h1 = 0u64;
                let mut h2 = 0u64;
                for (bit_i, &g) in row[base..].iter().enumerate() {
                    if !(0..=2).contains(&g) {
                        return false;
                    }
                    let bit = 1u64 << bit_i;
                    if g == 1 {
                        h1 |= bit;
                    } else if g == 2 {
                        h2 |= bit;
                    }
                }
                dst[wi] = [h1, h2];
            }
            return true;
        }
        pack_complete_row_2word(row, dst)
    };
    #[cfg(feature = "parallel")]
    if n_variants >= 256 {
        use rayon::prelude::*;
        use std::sync::atomic::{AtomicBool, Ordering};
        let ok_flag = AtomicBool::new(true);
        data.par_chunks_mut(words).enumerate().for_each(|(v, dst)| {
            if !ok_flag.load(Ordering::Relaxed) {
                return;
            }
            if !pack_one(v, dst) {
                ok_flag.store(false, Ordering::Relaxed);
            }
        });
        return if ok_flag.load(Ordering::Relaxed) {
            Some(data)
        } else {
            None
        };
    }
    for v in 0..n_variants {
        if !pack_one(v, &mut data[v * words..(v + 1) * words]) {
            return None;
        }
    }
    Some(data)
}

#[inline(always)]
/// NEON `vextq_u8` swap + 4-way interleaved `u8` popcount accumulator kernel
/// for complete-case Rogers–Huff `sxy` (discovered with `ideavolve`, task `ld_sxy_complete`).
#[cfg(target_arch = "aarch64")]
fn sxy_2word_neon(a: &[[u64; 2]], b: &[[u64; 2]]) -> i64 {
    use core::arch::aarch64::*;
    let len = a.len();
    assert!(b.len() >= len, "bitboard slice length mismatch");
    let mut c11 = 0u64;
    let mut cross = 0u64;
    let mut c22 = 0u64;
    let mut i = 0usize;

    while len - i >= 16 {
        // SAFETY: `assert!` ensures `a[i..i + 16]` and `b[i..i + 16]` are in bounds;
        // each of 4 interleaved `u8` lanes accumulates at most 4 * 8 = 32 (total sum <= 128 <= u8::MAX).
        unsafe {
            let mut same0 = vdupq_n_u8(0);
            let mut same1 = vdupq_n_u8(0);
            let mut same2 = vdupq_n_u8(0);
            let mut same3 = vdupq_n_u8(0);
            let mut cross0 = vdupq_n_u8(0);
            let mut cross1 = vdupq_n_u8(0);
            let mut cross2 = vdupq_n_u8(0);
            let mut cross3 = vdupq_n_u8(0);

            macro_rules! accum {
                ($off:expr, $same:ident, $cross:ident) => {{
                    let av = vld1q_u8(a.as_ptr().add(i + $off).cast::<u8>());
                    let bv = vld1q_u8(b.as_ptr().add(i + $off).cast::<u8>());
                    let swapped = vextq_u8::<8>(bv, bv);
                    $same = vaddq_u8($same, vcntq_u8(vandq_u8(av, bv)));
                    $cross = vaddq_u8($cross, vcntq_u8(vandq_u8(av, swapped)));
                }};
            }

            accum!(0, same0, cross0);
            accum!(1, same1, cross1);
            accum!(2, same2, cross2);
            accum!(3, same3, cross3);
            accum!(4, same0, cross0);
            accum!(5, same1, cross1);
            accum!(6, same2, cross2);
            accum!(7, same3, cross3);
            accum!(8, same0, cross0);
            accum!(9, same1, cross1);
            accum!(10, same2, cross2);
            accum!(11, same3, cross3);
            accum!(12, same0, cross0);
            accum!(13, same1, cross1);
            accum!(14, same2, cross2);
            accum!(15, same3, cross3);

            let same = vaddq_u8(vaddq_u8(same0, same1), vaddq_u8(same2, same3));
            let cross_v = vaddq_u8(vaddq_u8(cross0, cross1), vaddq_u8(cross2, cross3));
            c11 = c11.wrapping_add(u64::from(vaddlv_u8(vget_low_u8(same))));
            c22 = c22.wrapping_add(u64::from(vaddlv_u8(vget_high_u8(same))));
            cross = cross.wrapping_add(u64::from(vaddlvq_u8(cross_v)));
        }
        i += 16;
    }

    while i < len {
        let [h1i, h2i] = a[i];
        let [h1j, h2j] = b[i];
        c11 = c11.wrapping_add((h1i & h1j).count_ones() as u64);
        cross = cross
            .wrapping_add((h1i & h2j).count_ones() as u64)
            .wrapping_add((h2i & h1j).count_ones() as u64);
        c22 = c22.wrapping_add((h2i & h2j).count_ones() as u64);
        i += 1;
    }
    c11.wrapping_add(cross.wrapping_mul(2))
        .wrapping_add(c22.wrapping_mul(4)) as i64
}

#[cfg(not(target_arch = "aarch64"))]
fn sxy_2word_scalar(a: &[[u64; 2]], b: &[[u64; 2]]) -> i64 {
    let mut c11 = 0u64;
    let mut c12 = 0u64;
    let mut c22 = 0u64;
    for (&[h1i, h2i], &[h1j, h2j]) in a.iter().zip(b) {
        c11 += (h1i & h1j).count_ones() as u64;
        c12 += (h1i & h2j).count_ones() as u64 + (h2i & h1j).count_ones() as u64;
        c22 += (h2i & h2j).count_ones() as u64;
    }
    (c11 + 2 * c12 + 4 * c22) as i64
}

/// AVX-512F + AVX-512 VPOPCNTDQ kernel for complete-case Rogers–Huff `sxy`
/// (discovered with `ideavolve` `luna` + `astra` on Xeon, task `ld_sxy_complete`, 1.428x holdout).
///
/// # Safety
/// Caller must verify `is_x86_feature_detected!("avx512f")` and `avx512vpopcntdq`.
/// Bitboards must be disjoint (`h1 & h2 == 0` for every `[h1, h2]` pair) so
/// `(a1 & b2) | (a2 & b1)` matches `(a1 & b2).count_ones() + (a2 & b1).count_ones()`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vpopcntdq")]
unsafe fn sxy_2word_avx512(a: &[[u64; 2]], b: &[[u64; 2]]) -> i64 {
    use core::arch::x86_64::*;
    const BLOCK: usize = 32;
    let len = a.len();
    assert!(b.len() >= len, "bitboard slice length mismatch");
    let ap = a.as_ptr().cast::<i64>();
    let bp = b.as_ptr().cast::<i64>();
    let even = _mm512_setr_epi64(-1, 0, -1, 0, -1, 0, -1, 0);
    let odd = _mm512_setr_epi64(0, -1, 0, -1, 0, -1, 0, -1);
    let swap = _mm512_setr_epi64(1, 0, 3, 2, 5, 4, 7, 6);
    let mut sums = [_mm512_setzero_si512(); 4];
    let mut i = 0usize;
    // SAFETY: `i + BLOCK <= len <= b.len()`; each ZMM load reads 4 `[u64; 2]` pairs (64 bytes).
    unsafe {
        while len - i >= BLOCK {
            let mut j = 0usize;
            while j < BLOCK {
                let av = _mm512_loadu_si512(ap.add(2 * (i + j)).cast());
                let bv = _mm512_loadu_si512(bp.add(2 * (i + j)).cast());
                let asw = _mm512_permutexvar_epi64(swap, av);
                let bsw = _mm512_permutexvar_epi64(swap, bv);
                let same = _mm512_and_si512(av, bv);
                let cross = _mm512_or_si512(_mm512_and_si512(av, bsw), _mm512_and_si512(asw, bv));
                let c11 = _mm512_popcnt_epi64(_mm512_and_si512(same, even));
                let c12 = _mm512_popcnt_epi64(_mm512_and_si512(cross, even));
                let c22 = _mm512_popcnt_epi64(_mm512_and_si512(same, odd));
                let weighted = _mm512_add_epi64(
                    c11,
                    _mm512_add_epi64(_mm512_slli_epi64::<1>(c12), _mm512_slli_epi64::<2>(c22)),
                );
                let slot = (j / 4) & 3;
                sums[slot] = _mm512_add_epi64(sums[slot], weighted);
                j += 4;
            }
            i += BLOCK;
        }
        let total_vec = _mm512_add_epi64(
            _mm512_add_epi64(sums[0], sums[1]),
            _mm512_add_epi64(sums[2], sums[3]),
        );
        let mut total = _mm512_reduce_add_epi64(total_vec) as u64;
        while i < len {
            let [a1, a2] = a[i];
            let [b1, b2] = b[i];
            total = total.wrapping_add(
                (a1 & b1).count_ones() as u64
                    + 2 * ((a1 & b2) | (a2 & b1)).count_ones() as u64
                    + 4 * (a2 & b2).count_ones() as u64,
            );
            i += 1;
        }
        total as i64
    }
}

/// # Safety
/// Caller must verify `is_x86_feature_detected!("avx2")` and `popcnt`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "popcnt")]
unsafe fn sxy_2word_avx2(a: &[[u64; 2]], b: &[[u64; 2]]) -> i64 {
    use core::arch::x86_64::*;
    let len = a.len();
    assert!(b.len() >= len, "bitboard slice length mismatch");
    let lut = _mm256_setr_epi8(
        0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4, 0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3,
        3, 4,
    );
    let mask_lo = _mm256_set1_epi8(0x0f);
    let zero = _mm256_setzero_si256();
    let mut same_tot = _mm256_setzero_si256();
    let mut cross_tot = _mm256_setzero_si256();
    let mut i = 0usize;
    // Process 2 `[u64; 2]` pairs (= 32 bytes) per step. Each nibble lookup adds <= 4 (8 per byte),
    // so 31 steps keep every `u8` lane <= 248 <= 255 before `_mm256_sad_epu8`.
    while len - i >= 2 {
        let mut same_acc = _mm256_setzero_si256();
        let mut cross_acc = _mm256_setzero_si256();
        let steps = ((len - i) / 2).min(31);
        for _ in 0..steps {
            // SAFETY: `i + 2 <= len <= b.len()`.
            let av = unsafe { _mm256_loadu_si256(a.as_ptr().add(i).cast::<__m256i>()) };
            let bv = unsafe { _mm256_loadu_si256(b.as_ptr().add(i).cast::<__m256i>()) };
            let swapped = _mm256_permute4x64_epi64::<0b10_11_00_01>(bv);
            let s_and = _mm256_and_si256(av, bv);
            let c_and = _mm256_and_si256(av, swapped);
            let s_pop = _mm256_add_epi8(
                _mm256_shuffle_epi8(lut, _mm256_and_si256(s_and, mask_lo)),
                _mm256_shuffle_epi8(
                    lut,
                    _mm256_and_si256(_mm256_srli_epi16::<4>(s_and), mask_lo),
                ),
            );
            let c_pop = _mm256_add_epi8(
                _mm256_shuffle_epi8(lut, _mm256_and_si256(c_and, mask_lo)),
                _mm256_shuffle_epi8(
                    lut,
                    _mm256_and_si256(_mm256_srli_epi16::<4>(c_and), mask_lo),
                ),
            );
            same_acc = _mm256_add_epi8(same_acc, s_pop);
            cross_acc = _mm256_add_epi8(cross_acc, c_pop);
            i += 2;
        }
        same_tot = _mm256_add_epi64(same_tot, _mm256_sad_epu8(same_acc, zero));
        cross_tot = _mm256_add_epi64(cross_tot, _mm256_sad_epu8(cross_acc, zero));
    }
    let mut s_lanes = [0u64; 4];
    let mut c_lanes = [0u64; 4];
    // SAFETY: local 4-element `u64` arrays hold 32 bytes.
    unsafe {
        _mm256_storeu_si256(s_lanes.as_mut_ptr().cast::<__m256i>(), same_tot);
        _mm256_storeu_si256(c_lanes.as_mut_ptr().cast::<__m256i>(), cross_tot);
    }
    let mut c11 = s_lanes[0] + s_lanes[2];
    let mut c22 = s_lanes[1] + s_lanes[3];
    let mut cross = c_lanes[0] + c_lanes[1] + c_lanes[2] + c_lanes[3];
    while i < len {
        let [h1i, h2i] = a[i];
        let [h1j, h2j] = b[i];
        c11 += (h1i & h1j).count_ones() as u64;
        cross += (h1i & h2j).count_ones() as u64 + (h2i & h1j).count_ones() as u64;
        c22 += (h2i & h2j).count_ones() as u64;
        i += 1;
    }
    (c11 + 2 * cross + 4 * c22) as i64
}

/// # Safety
/// Caller must verify `is_x86_feature_detected!("popcnt")`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "popcnt")]
unsafe fn sxy_2word_popcnt(a: &[[u64; 2]], b: &[[u64; 2]]) -> i64 {
    let mut c11 = 0u64;
    let mut c12 = 0u64;
    let mut c22 = 0u64;
    for (&[h1i, h2i], &[h1j, h2j]) in a.iter().zip(b) {
        c11 += (h1i & h1j).count_ones() as u64;
        c12 += (h1i & h2j).count_ones() as u64 + (h2i & h1j).count_ones() as u64;
        c22 += (h2i & h2j).count_ones() as u64;
    }
    (c11 + 2 * c12 + 4 * c22) as i64
}

/// Pairwise Rogers & Huff `r` in condensed upper-triangle order (`i < j`).
/// Dosages are `0, 1, 2` with negative values treated as missing.
pub fn rogers_huff_r(dosages: &[i8], n_variants: usize, n_samples: usize) -> Result<Vec<f64>> {
    validate_dosages(dosages, n_variants, n_samples)?;
    let pairs = n_variants.saturating_mul(n_variants.saturating_sub(1)) / 2;
    if pairs == 0 {
        return Ok(Vec::new());
    }
    if n_samples == 0 {
        return Ok(vec![f64::NAN; pairs]);
    }
    // Complete diploid fast path: 2-word `[h1, h2]` bitboards (33% smaller than `[valid, h1, h2]`),
    // zero missing-check branches, and parallelised with Rayon for `n_variants >= 128`.
    if n_variants >= 16
        && let Some(data2) = pack_complete_2word(dosages, n_variants, n_samples)
    {
        let words = n_samples.div_ceil(64);
        let ns_i64 = n_samples as i64;
        let sums: Vec<(i64, i64, f64)> = (0..n_variants)
            .map(|v| {
                let row = &data2[v * words..(v + 1) * words];
                let mut c1 = 0i64;
                let mut c2 = 0i64;
                for &[h1, h2] in row {
                    c1 += h1.count_ones() as i64;
                    c2 += h2.count_ones() as i64;
                }
                let sx = c1 + 2 * c2;
                let sxx = c1 + 4 * c2;
                let vx = (ns_i64 * sxx - sx * sx) as f64;
                let inv_sd = if vx > 0.0 { 1.0 / vx.sqrt() } else { 0.0 };
                (sx, sxx, inv_sd)
            })
            .collect();
        #[cfg(target_arch = "x86_64")]
        let use_avx512 =
            is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512vpopcntdq");
        #[cfg(target_arch = "x86_64")]
        let use_avx2 = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("popcnt");
        #[cfg(target_arch = "x86_64")]
        let use_popcnt = is_x86_feature_detected!("popcnt");
        let row_fn = |i: usize| -> Vec<f64> {
            let ra = &data2[i * words..(i + 1) * words];
            let (sx, _, inv_x) = sums[i];
            let mut row = Vec::with_capacity(n_variants - i - 1);
            if inv_x == 0.0 {
                row.resize(n_variants - i - 1, f64::NAN);
                return row;
            }
            let sx_f = sx as f64;
            for j in (i + 1)..n_variants {
                let (sy, _, inv_y) = sums[j];
                if inv_y == 0.0 {
                    row.push(f64::NAN);
                    continue;
                }
                let rb = &data2[j * words..(j + 1) * words];
                #[cfg(target_arch = "x86_64")]
                let sxy = if use_avx512 && words >= 32 {
                    // SAFETY: guarded by runtime `avx512f` + `avx512vpopcntdq` detection above.
                    unsafe { sxy_2word_avx512(ra, rb) }
                } else if use_avx2 && words >= 8 {
                    // SAFETY: guarded by runtime `avx2` + `popcnt` detection above.
                    unsafe { sxy_2word_avx2(ra, rb) }
                } else if use_popcnt {
                    // SAFETY: guarded by runtime `popcnt` detection above.
                    unsafe { sxy_2word_popcnt(ra, rb) }
                } else {
                    sxy_2word_scalar(ra, rb)
                };
                #[cfg(target_arch = "aarch64")]
                let sxy = sxy_2word_neon(ra, rb);
                #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
                let sxy = sxy_2word_scalar(ra, rb);
                let cov = (ns_i64 * sxy) as f64 - sx_f * (sy as f64);
                row.push((cov * inv_x * inv_y).clamp(-1.0, 1.0));
            }
            row
        };
        #[cfg(feature = "parallel")]
        if n_variants >= 128 {
            use rayon::prelude::*;
            let rows: Vec<Vec<f64>> = (0..n_variants - 1).into_par_iter().map(row_fn).collect();
            return Ok(rows.into_iter().flatten().collect());
        }
        let mut out = Vec::with_capacity(pairs);
        for i in 0..n_variants - 1 {
            out.extend(row_fn(i));
        }
        return Ok(out);
    }
    // SoA diploid bitboards: complete pairs read only 2-word `[h1, h2]` with zero `valid`
    // cache pollution; missing pairs read `[h1, h2]` + `valid`.
    if n_variants >= 16
        && let Some(bb) = DosageBitboards::try_pack(dosages, n_variants, n_samples)
    {
        #[cfg(target_arch = "x86_64")]
        let use_popcnt = is_x86_feature_detected!("popcnt");
        #[cfg(not(target_arch = "x86_64"))]
        let use_popcnt = false;
        let all_complete = bb.all_complete;
        let row_fn = |i: usize| -> Vec<f64> {
            let mut row = Vec::with_capacity(n_variants - i - 1);
            if all_complete {
                for j in (i + 1)..n_variants {
                    row.push(bb.pair_r_complete(i, j, use_popcnt));
                }
            } else if bb.complete[i] {
                for j in (i + 1)..n_variants {
                    row.push(if bb.complete[j] {
                        bb.pair_r_complete(i, j, use_popcnt)
                    } else {
                        bb.pair_r_missing(i, j, use_popcnt)
                    });
                }
            } else {
                for j in (i + 1)..n_variants {
                    row.push(bb.pair_r_missing(i, j, use_popcnt));
                }
            }
            row
        };
        #[cfg(feature = "parallel")]
        if n_variants >= 128 {
            use rayon::prelude::*;
            let rows: Vec<Vec<f64>> = (0..n_variants - 1).into_par_iter().map(row_fn).collect();
            return Ok(rows.into_iter().flatten().collect());
        }
        let mut out = Vec::with_capacity(pairs);
        for i in 0..n_variants - 1 {
            out.extend(row_fn(i));
        }
        return Ok(out);
    }

    let (complete, normalized, valid_norm) =
        normalize_complete_rows(dosages, n_variants, n_samples);
    let row_fn = |i: usize| -> Vec<f64> {
        let ri = &dosages[i * n_samples..(i + 1) * n_samples];
        let ni = &normalized[i * n_samples..(i + 1) * n_samples];
        let mut row = Vec::with_capacity(n_variants - i - 1);
        for j in (i + 1)..n_variants {
            if complete[i] && complete[j] {
                if valid_norm[i] && valid_norm[j] {
                    let nj = &normalized[j * n_samples..(j + 1) * n_samples];
                    row.push(dot_f64(ni, nj).clamp(-1.0, 1.0));
                } else {
                    row.push(f64::NAN);
                }
            } else {
                let rj = &dosages[j * n_samples..(j + 1) * n_samples];
                row.push(pair_corrcoef(ri, rj, complete[i], complete[j]));
            }
        }
        row
    };
    #[cfg(feature = "parallel")]
    if n_variants >= 128 {
        use rayon::prelude::*;
        let rows: Vec<Vec<f64>> = (0..n_variants - 1).into_par_iter().map(row_fn).collect();
        return Ok(rows.into_iter().flatten().collect());
    }
    let mut out = Vec::with_capacity(pairs);
    for i in 0..n_variants - 1 {
        out.extend(row_fn(i));
    }
    Ok(out)
}

/// Cross-matrix Rogers & Huff `r` of shape `(n_a, n_b)` in row-major order.
pub fn rogers_huff_r_between(
    a: &[i8],
    b: &[i8],
    n_a: usize,
    n_b: usize,
    n_samples: usize,
) -> Result<Vec<f64>> {
    validate_dosages(a, n_a, n_samples)?;
    validate_dosages(b, n_b, n_samples)?;
    if n_a == 0 || n_b == 0 {
        return Ok(Vec::new());
    }
    if n_samples == 0 {
        return Ok(vec![f64::NAN; n_a * n_b]);
    }
    let (ca, na, va) = normalize_complete_rows(a, n_a, n_samples);
    let (cb, nb, vb) = normalize_complete_rows(b, n_b, n_samples);
    let mut out = vec![0.0f64; n_a * n_b];
    let fill_row = |i: usize, dst: &mut [f64]| {
        let ri = &a[i * n_samples..(i + 1) * n_samples];
        let ni = &na[i * n_samples..(i + 1) * n_samples];
        for (j, slot) in dst.iter_mut().enumerate() {
            if ca[i] && cb[j] {
                *slot = if va[i] && vb[j] {
                    let nj = &nb[j * n_samples..(j + 1) * n_samples];
                    dot_f64(ni, nj).clamp(-1.0, 1.0)
                } else {
                    f64::NAN
                };
            } else {
                let rj = &b[j * n_samples..(j + 1) * n_samples];
                *slot = pair_corrcoef(ri, rj, ca[i], cb[j]);
            }
        }
    };
    #[cfg(feature = "parallel")]
    if n_a * n_b >= 4096 {
        use rayon::prelude::*;
        out.par_chunks_mut(n_b)
            .enumerate()
            .for_each(|(i, row)| fill_row(i, row));
        return Ok(out);
    }
    for (i, row) in out.chunks_mut(n_b).enumerate() {
        fill_row(i, row);
    }
    Ok(out)
}

/// A variant pair within the bounded physical distance window passing `min_r2`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LdPair {
    pub i: usize,
    pub j: usize,
    pub distance: u64,
    pub r: f64,
}

/// Compute Rogers & Huff `r` for all pairs `(i, j)` with `positions[j] - positions[i] <= max_distance`
/// and `r * r >= min_r2`. Positions must be sorted ascending.
pub fn bounded_ld(
    dosages: &[i8],
    positions: &[u64],
    n_samples: usize,
    max_distance: u64,
    min_r2: f64,
) -> Result<Vec<LdPair>> {
    let n_variants = positions.len();
    validate_dosages(dosages, n_variants, n_samples)?;
    if positions.windows(2).any(|w| w[1] < w[0]) {
        return Err("positions must be sorted ascending".into());
    }
    if n_variants < 2 || n_samples == 0 {
        return Ok(Vec::new());
    }
    if n_variants >= 16
        && let Some(bb) = DosageBitboards::try_pack(dosages, n_variants, n_samples)
    {
        #[cfg(target_arch = "x86_64")]
        let use_popcnt = is_x86_feature_detected!("popcnt");
        #[cfg(not(target_arch = "x86_64"))]
        let use_popcnt = false;
        let mut out = Vec::new();
        for (i, &pi) in positions.iter().enumerate() {
            for (j, &pj) in positions.iter().enumerate().skip(i + 1) {
                let distance = pj - pi;
                if distance > max_distance {
                    break;
                }
                let r = bb.pair_r(i, j, use_popcnt);
                if r.is_finite() && r * r >= min_r2 {
                    out.push(LdPair { i, j, distance, r });
                }
            }
        }
        return Ok(out);
    }
    let complete: Vec<bool> = dosages
        .chunks_exact(n_samples)
        .map(|row| row.iter().all(|&x| x >= 0))
        .collect();
    let mut out = Vec::new();
    for i in 0..n_variants {
        let ri = &dosages[i * n_samples..(i + 1) * n_samples];
        let pi = positions[i];
        for j in (i + 1)..n_variants {
            let distance = positions[j] - pi;
            if distance > max_distance {
                break;
            }
            let rj = &dosages[j * n_samples..(j + 1) * n_samples];
            let r = pair_corrcoef(ri, rj, complete[i], complete[j]);
            if r.is_finite() && r * r >= min_r2 {
                out.push(LdPair { i, j, distance, r });
            }
        }
    }
    Ok(out)
}

/// Greedy windowed LD pruning matching `scikit-allel.ld_prune`.
/// Returns a boolean mask where `true` marks retained variants in approximate
/// linkage equilibrium (`r^2 <= threshold`).
pub fn ld_prune(
    dosages: &[i8],
    n_variants: usize,
    n_samples: usize,
    size: usize,
    step: usize,
    threshold: f64,
) -> Result<Vec<bool>> {
    validate_dosages(dosages, n_variants, n_samples)?;
    if size == 0 || step == 0 {
        return Err("window size and step must be positive".into());
    }
    if n_variants == 0 {
        return Ok(Vec::new());
    }
    if n_samples == 0 {
        return Ok(vec![true; n_variants]);
    }
    let pb = crate::progress::Task::bar(n_variants as u64, "ld_prune", "variants");
    // Bitboard fast path for diploid dosages: avoids O(V*N) f64 matrix allocation and
    // skips pairs `(i, j)` already checked in the previous overlapping window (`j < prev_stop`).
    if let Some(bb) = DosageBitboards::try_pack(dosages, n_variants, n_samples) {
        #[cfg(target_arch = "x86_64")]
        let use_popcnt = is_x86_feature_detected!("popcnt");
        #[cfg(not(target_arch = "x86_64"))]
        let use_popcnt = false;
        let mut keep = vec![true; n_variants];
        let mut start = 0usize;
        let mut prev_stop = 0usize;
        while start < n_variants {
            let stop = (start + size).min(n_variants);
            // Phase 1: Prune newly entered variants `j ∈ [prev_stop, stop)` against already
            // finalised active variants `i ∈ [start, prev_stop)`. Every `j` is completely
            // independent and stops at the first linked `i` (exact greedy semantics!).
            if prev_stop > start && stop > prev_stop {
                let active_i: Vec<usize> = (start..prev_stop).filter(|&i| keep[i]).collect();
                if !active_i.is_empty() {
                    let check_j = |j: usize, slot: &mut bool| {
                        for &i in &active_i {
                            let r = if bb.all_complete {
                                bb.pair_r_complete(i, j, use_popcnt)
                            } else {
                                bb.pair_r(i, j, use_popcnt)
                            };
                            if r.is_finite() && r * r > threshold {
                                *slot = false;
                                break;
                            }
                        }
                    };
                    #[cfg(feature = "parallel")]
                    if stop - prev_stop >= 16 && active_i.len() >= 16 {
                        use rayon::prelude::*;
                        keep[prev_stop..stop]
                            .par_iter_mut()
                            .enumerate()
                            .for_each(|(off, slot)| check_j(prev_stop + off, slot));
                    } else {
                        for (off, slot) in keep[prev_stop..stop].iter_mut().enumerate() {
                            check_j(prev_stop + off, slot);
                        }
                    }
                    #[cfg(not(feature = "parallel"))]
                    for (off, slot) in keep[prev_stop..stop].iter_mut().enumerate() {
                        check_j(prev_stop + off, slot);
                    }
                }
            }
            // Phase 2: Sequential greedy pruning inside the new tail `[prev_stop, stop)`.
            let tail_start = start.max(prev_stop);
            for i in tail_start..stop {
                if !keep[i] {
                    continue;
                }
                if bb.all_complete {
                    for (j, slot) in keep.iter_mut().enumerate().take(stop).skip(i + 1) {
                        if !*slot {
                            continue;
                        }
                        let r = bb.pair_r_complete(i, j, use_popcnt);
                        if r.is_finite() && r * r > threshold {
                            *slot = false;
                        }
                    }
                } else {
                    for (j, slot) in keep.iter_mut().enumerate().take(stop).skip(i + 1) {
                        if !*slot {
                            continue;
                        }
                        let r = bb.pair_r(i, j, use_popcnt);
                        if r.is_finite() && r * r > threshold {
                            *slot = false;
                        }
                    }
                }
            }
            pb.set_position(stop as u64);
            if stop == n_variants {
                break;
            }
            prev_stop = stop;
            start += step;
        }
        return Ok(keep);
    }

    let (complete, normalized, valid_norm) =
        normalize_complete_rows(dosages, n_variants, n_samples);
    let mut keep = vec![true; n_variants];
    let mut start = 0usize;
    let mut prev_stop = 0usize;
    while start < n_variants {
        let stop = (start + size).min(n_variants);
        for i in start..stop {
            if !keep[i] {
                continue;
            }
            let ri = &dosages[i * n_samples..(i + 1) * n_samples];
            let ni = &normalized[i * n_samples..(i + 1) * n_samples];
            let j_start = (i + 1).max(prev_stop);
            for j in j_start..stop {
                if !keep[j] {
                    continue;
                }
                let r = if complete[i] && complete[j] {
                    if valid_norm[i] && valid_norm[j] {
                        let nj = &normalized[j * n_samples..(j + 1) * n_samples];
                        dot_f64(ni, nj)
                    } else {
                        f64::NAN
                    }
                } else {
                    let rj = &dosages[j * n_samples..(j + 1) * n_samples];
                    pair_corrcoef(ri, rj, complete[i], complete[j])
                };
                if r.is_finite() && r * r > threshold {
                    keep[j] = false;
                }
            }
        }
        if stop == n_variants {
            break;
        }
        prev_stop = stop;
        start += step;
    }
    Ok(keep)
}

/// Exact phased haplotype linkage disequilibrium statistics for a biallelic SNP pair.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PhasedLd {
    /// Linkage disequilibrium coefficient `D = p_11 - p_i * p_j`.
    pub d: f64,
    /// Signed Lewontin's `D'` in `[-1, 1]` (`|D'|` is `d_prime.abs()`).
    pub d_prime: f64,
    /// Correlation `r = D / sqrt(p_i * q_i * p_j * q_j)` in `[-1, 1]`.
    pub r: f64,
    /// Squared correlation `r^2` in `[0, 1]`.
    pub r2: f64,
    /// Number of jointly called haplotypes.
    pub n: u64,
}

/// A phased variant pair within a physical distance window passing `min_r2`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PhasedLdPair {
    pub i: usize,
    pub j: usize,
    pub distance: u64,
    pub stats: PhasedLd,
}

/// Summary bin for phased LD decay curves.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LdDecayBin {
    /// Inclusive lower distance bound (bp).
    pub start: u64,
    /// Exclusive upper distance bound (bp).
    pub end: u64,
    /// Number of informative (finite `r^2`) variant pairs in this bin.
    pub count: u64,
    pub mean_r2: f64,
    pub mean_abs_d_prime: f64,
}

#[inline]
fn phased_stats_from_counts(n: u64, c_i: u64, c_j: u64, n11: u64) -> PhasedLd {
    if n < 2 {
        return PhasedLd {
            d: f64::NAN,
            d_prime: f64::NAN,
            r: f64::NAN,
            r2: f64::NAN,
            n,
        };
    }
    let m0_i = n - c_i;
    let m0_j = n - c_j;
    if c_i == 0 || m0_i == 0 || c_j == 0 || m0_j == 0 {
        return PhasedLd {
            d: 0.0,
            d_prime: f64::NAN,
            r: f64::NAN,
            r2: f64::NAN,
            n,
        };
    }
    let n10 = c_i - n11;
    let n01 = c_j - n11;
    let n00 = m0_i - n01;
    // Exact integer determinant prevents catastrophic cancellation near D = 0.
    let det =
        (u128::from(n00) * u128::from(n11)) as i128 - (u128::from(n01) * u128::from(n10)) as i128;
    let det_f = det as f64;
    let nf = n as f64;
    let d = det_f / (nf * nf);
    let ci_f = c_i as f64;
    let m0i_f = m0_i as f64;
    let cj_f = c_j as f64;
    let m0j_f = m0_j as f64;
    let prod = ci_f * m0i_f * cj_f * m0j_f;
    let r = (det_f / prod.sqrt()).clamp(-1.0, 1.0);
    let r2 = ((det_f * det_f) / prod).clamp(0.0, 1.0);
    let d_prime = if det > 0 {
        let d_max = (ci_f * m0j_f).min(m0i_f * cj_f);
        (det_f / d_max).clamp(0.0, 1.0)
    } else if det < 0 {
        let d_max = (ci_f * cj_f).min(m0i_f * m0j_f);
        (det_f / d_max).clamp(-1.0, 0.0)
    } else {
        0.0
    };
    PhasedLd {
        d,
        d_prime,
        r,
        r2,
        n,
    }
}

/// # Safety
/// Caller must verify `is_x86_feature_detected!("avx2")`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn phased_n11_complete_avx2(a: &[u64], b: &[u64]) -> u64 {
    use core::arch::x86_64::*;
    let len = a.len().min(b.len());
    let mut a_ptr = a.as_ptr() as *const __m256i;
    let mut b_ptr = b.as_ptr() as *const __m256i;
    let mut rem_vecs = len / 4;
    let mut total = 0u64;

    // 4-bit nibble popcount lookup table (duplicated across both 128-bit lanes).
    let lut = _mm256_setr_epi8(
        0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4, 0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3,
        3, 4,
    );
    let low_mask = _mm256_set1_epi8(0x0f);
    let zero = _mm256_setzero_si256();

    // Each iteration adds at most 8 per u8 lane (4 low nibble + 4 high nibble).
    // Batching `iters <= 30` (< 31) guarantees max 240 <= 255 with no u8 overflow.
    while rem_vecs > 0 {
        let iters = rem_vecs.min(30);
        let mut local = zero;
        for _ in 0..iters {
            // SAFETY: `rem_vecs = len / 4`, so `a_ptr` and `b_ptr` stay inside `a[..len]` and `b[..len]`.
            let va = unsafe { _mm256_loadu_si256(a_ptr) };
            let vb = unsafe { _mm256_loadu_si256(b_ptr) };
            let v = _mm256_and_si256(va, vb);
            let lo = _mm256_and_si256(v, low_mask);
            let hi = _mm256_and_si256(_mm256_srli_epi16(v, 4), low_mask);
            let cnt = _mm256_add_epi8(_mm256_shuffle_epi8(lut, lo), _mm256_shuffle_epi8(lut, hi));
            local = _mm256_add_epi8(local, cnt);
            a_ptr = unsafe { a_ptr.add(1) };
            b_ptr = unsafe { b_ptr.add(1) };
        }
        let sad = _mm256_sad_epu8(local, zero);
        let lo128 = _mm256_castsi256_si128(sad);
        let hi128 = _mm256_extracti128_si256(sad, 1);
        let sum128 = _mm_add_epi64(lo128, hi128);
        let mut lanes = [0u64; 2];
        // SAFETY: `lanes` holds 16 bytes for the unaligned 128-bit store.
        unsafe { _mm_storeu_si128(lanes.as_mut_ptr() as *mut __m128i, sum128) };
        total += lanes[0] + lanes[1];
        rem_vecs -= iters;
    }

    let tail_start = (len / 4) * 4;
    for i in tail_start..len {
        total += (a[i] & b[i]).count_ones() as u64;
    }
    total
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[inline]
fn phased_n11_complete_neon(a: &[u64], b: &[u64]) -> u64 {
    use core::arch::aarch64::*;

    // OpenEvolve (autonomous codex_app_server): 8-accumulator vaddq_u8 inner batch
    // (31 iters max per byte lane: 31 * 8 = 248 <= 255) widened into u16 (16 batches max:
    // 16 * 3968 = 63488 <= 65535), plus fast path for len == 32 and bitmask tail.
    let len = a.len().min(b.len());
    let mut left = a.as_ptr().cast::<u8>();
    let mut right = b.as_ptr().cast::<u8>();

    // SAFETY: guarded by `target_feature = "neon"`. `len = a.len().min(b.len())` ensures all
    // byte/u64 reads (`len == 16`, `len == 32`, `blocks * 16`, and tail bits 8/4/2/1) stay in
    // bounds. `batch <= 31` (`31 * 8 = 248 <= 255`) and `group <= 496` prevent u8/u16 overflow.
    unsafe {
        macro_rules! count {
            ($offset:expr) => {
                vcntq_u8(vandq_u8(
                    vld1q_u8(left.add($offset)),
                    vld1q_u8(right.add($offset)),
                ))
            };
        }

        macro_rules! count_four {
            ($base:expr) => {
                vaddq_u8(
                    vaddq_u8(count!($base), count!($base + 16)),
                    vaddq_u8(count!($base + 32), count!($base + 48)),
                )
            };
        }

        if len == 16 {
            let low = count_four!(0);
            let high = count_four!(64);
            return u64::from(vaddlvq_u8(vaddq_u8(low, high)));
        }

        if len == 32 {
            let low = vaddq_u8(count_four!(0), count_four!(64));
            let high = vaddq_u8(count_four!(128), count_four!(192));
            return u64::from(vaddlvq_u8(vaddq_u8(low, high)));
        }

        let zero = vdupq_n_u8(0);
        let mut blocks = len / 16;
        let mut total = 0u64;

        while blocks != 0 {
            let mut group = blocks.min(496);
            blocks -= group;
            let mut wide = vdupq_n_u16(0);

            while group != 0 {
                let batch = group.min(31);
                group -= batch;
                let (mut s0, mut s1, mut s2, mut s3) = (zero, zero, zero, zero);
                let (mut s4, mut s5, mut s6, mut s7) = (zero, zero, zero, zero);

                for _ in 0..batch {
                    s0 = vaddq_u8(s0, count!(0));
                    s1 = vaddq_u8(s1, count!(16));
                    s2 = vaddq_u8(s2, count!(32));
                    s3 = vaddq_u8(s3, count!(48));
                    s4 = vaddq_u8(s4, count!(64));
                    s5 = vaddq_u8(s5, count!(80));
                    s6 = vaddq_u8(s6, count!(96));
                    s7 = vaddq_u8(s7, count!(112));
                    left = left.add(128);
                    right = right.add(128);
                }

                let p0 = vpadalq_u8(vpaddlq_u8(s0), s1);
                let p1 = vpadalq_u8(vpaddlq_u8(s2), s3);
                let p2 = vpadalq_u8(vpaddlq_u8(s4), s5);
                let p3 = vpadalq_u8(vpaddlq_u8(s6), s7);
                let batch_sum = vaddq_u16(vaddq_u16(p0, p1), vaddq_u16(p2, p3));
                wide = vaddq_u16(wide, batch_sum);
            }

            total += u64::from(vaddlvq_u16(wide));
        }

        if len & 14 != 0 {
            let mut tail = zero;
            if len & 8 != 0 {
                tail = count_four!(0);
                left = left.add(64);
                right = right.add(64);
            }
            if len & 4 != 0 {
                tail = vaddq_u8(tail, vaddq_u8(count!(0), count!(16)));
                left = left.add(32);
                right = right.add(32);
            }
            if len & 2 != 0 {
                tail = vaddq_u8(tail, count!(0));
            }
            total += u64::from(vaddlvq_u8(tail));
        }

        if len & 1 != 0 {
            total +=
                u64::from((*a.get_unchecked(len - 1) & *b.get_unchecked(len - 1)).count_ones());
        }

        total
    }
}

/// # Safety
/// Caller must verify `is_x86_feature_detected!("popcnt")`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "popcnt")]
unsafe fn phased_n11_complete_popcnt(a: &[u64], b: &[u64]) -> u64 {
    let mut n11 = 0u64;
    for (&x, &y) in a.iter().zip(b) {
        n11 += (x & y).count_ones() as u64;
    }
    n11
}

/// NEON `vcntq_u8` + `vpadalq_u8` missing-data phased haplotype counter
/// (discovered with `ideavolve`, task `ld_phased_missing`).
#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[inline]
fn phased_counts_missing_neon(
    ai: &[u64],
    vi: &[u64],
    aj: &[u64],
    vj: &[u64],
) -> (u64, u64, u64, u64) {
    use core::arch::aarch64::*;

    const BLOCK: usize = 128;

    let len = ai.len();
    assert!(
        vi.len() >= len && aj.len() >= len && vj.len() >= len,
        "haplotype bitboard slice length mismatch"
    );
    let mut n = 0u64;
    let mut ci = 0u64;
    let mut cj = 0u64;
    let mut n11 = 0u64;
    let mut i = 0usize;

    // SAFETY: `assert!` guarantees all four slices have length >= `len`, so every
    // `i..i + 2` vector load is in bounds. Each `vpadalq_u8` adds at most 2 * 8 = 16
    // per `u16` lane; over `BLOCK = 128` pairs the lane sum is <= 2048 << u16::MAX.
    unsafe {
        while len - i >= 2 {
            let mut acc_n = vdupq_n_u16(0);
            let mut acc_ci = vdupq_n_u16(0);
            let mut acc_cj = vdupq_n_u16(0);
            let mut acc_n11 = vdupq_n_u16(0);
            let mut pairs = core::cmp::min(BLOCK, (len - i) / 2);

            macro_rules! process_pair {
                () => {{
                    let a0 = vld1q_u64(ai.as_ptr().add(i));
                    let v0 = vld1q_u64(vi.as_ptr().add(i));
                    let a1 = vld1q_u64(aj.as_ptr().add(i));
                    let v1 = vld1q_u64(vj.as_ptr().add(i));

                    let both = vandq_u64(v0, v1);
                    let x = vandq_u64(a0, both);
                    let y = vandq_u64(a1, both);

                    acc_n = vpadalq_u8(acc_n, vcntq_u8(vreinterpretq_u8_u64(both)));
                    acc_ci = vpadalq_u8(acc_ci, vcntq_u8(vreinterpretq_u8_u64(x)));
                    acc_cj = vpadalq_u8(acc_cj, vcntq_u8(vreinterpretq_u8_u64(y)));
                    acc_n11 = vpadalq_u8(acc_n11, vcntq_u8(vreinterpretq_u8_u64(vandq_u64(x, y))));

                    i += 2;
                }};
            }

            while pairs >= 4 {
                process_pair!();
                process_pair!();
                process_pair!();
                process_pair!();
                pairs -= 4;
            }

            while pairs != 0 {
                process_pair!();
                pairs -= 1;
            }

            n = n.wrapping_add(vaddlvq_u16(acc_n) as u64);
            ci = ci.wrapping_add(vaddlvq_u16(acc_ci) as u64);
            cj = cj.wrapping_add(vaddlvq_u16(acc_cj) as u64);
            n11 = n11.wrapping_add(vaddlvq_u16(acc_n11) as u64);
        }
    }

    if i < len {
        let both = vi[i] & vj[i];
        let x = ai[i] & both;
        let y = aj[i] & both;

        n = n.wrapping_add(both.count_ones() as u64);
        ci = ci.wrapping_add(x.count_ones() as u64);
        cj = cj.wrapping_add(y.count_ones() as u64);
        n11 = n11.wrapping_add((x & y).count_ones() as u64);
    }

    (n, ci, cj, n11)
}

/// # Safety
/// Caller must verify `is_x86_feature_detected!("popcnt")`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "popcnt")]
unsafe fn phased_counts_missing_popcnt(
    ai: &[u64],
    vi: &[u64],
    aj: &[u64],
    vj: &[u64],
) -> (u64, u64, u64, u64) {
    let mut n = 0u64;
    let mut ci = 0u64;
    let mut cj = 0u64;
    let mut n11 = 0u64;
    for (((&a0, &v0), &a1), &v1) in ai.iter().zip(vi).zip(aj).zip(vj) {
        let both = v0 & v1;
        n += both.count_ones() as u64;
        let x = a0 & both;
        let y = a1 & both;
        ci += x.count_ones() as u64;
        cj += y.count_ones() as u64;
        n11 += (x & y).count_ones() as u64;
    }
    (n, ci, cj, n11)
}

/// Bit-parallel packed binary haplotypes (`0`, `1`, negative = missing).
/// When no calls are missing, only `alt` and per-variant `alt_counts` are stored,
/// reducing pairwise LD to a single `AND + POPCNT` per 64 haplotypes.
struct HaplotypeBitboards {
    n_haplotypes: usize,
    n_blocks: usize,
    alt: Vec<u64>,
    valid: Vec<u64>,
    alt_counts: Vec<u64>,
    has_missing: bool,
    #[cfg(target_arch = "x86_64")]
    use_popcnt: bool,
    #[cfg(target_arch = "x86_64")]
    use_avx2: bool,
}

impl HaplotypeBitboards {
    fn pack(haplotypes: &[i8], n_variants: usize, n_haplotypes: usize) -> Result<Self> {
        use core::sync::atomic::{AtomicBool, Ordering};

        let expected = n_variants
            .checked_mul(n_haplotypes)
            .ok_or("haplotype matrix shape overflow")?;
        if haplotypes.len() != expected {
            return Err("invalid haplotype matrix shape".into());
        }
        let n_blocks = n_haplotypes.div_ceil(64);
        let total_blocks = n_variants * n_blocks;
        let mut alt = vec![0u64; total_blocks];
        let mut valid = vec![0u64; total_blocks];
        let mut alt_counts = vec![0u64; n_variants];
        let has_missing = AtomicBool::new(false);
        let invalid = AtomicBool::new(false);

        let pack_row = |row: &[i8], a_dst: &mut [u64], v_dst: &mut [u64], ac_dst: &mut u64| {
            if invalid.load(Ordering::Relaxed) {
                return;
            }
            let mut row_missing = false;
            let mut row_invalid = false;
            let mut total_alt = 0u64;
            for ((ab_dst, vb_dst), chunk) in
                a_dst.iter_mut().zip(v_dst.iter_mut()).zip(row.chunks(64))
            {
                let mut ab = 0u64;
                let mut vb = 0u64;
                for (k, &h) in chunk.iter().enumerate() {
                    let bit = 1u64 << k;
                    if h == 1 {
                        ab |= bit;
                        vb |= bit;
                    } else if h == 0 {
                        vb |= bit;
                    } else if h < 0 {
                        row_missing = true;
                    } else {
                        row_invalid = true;
                    }
                }
                *ab_dst = ab;
                *vb_dst = vb;
                total_alt += ab.count_ones() as u64;
            }
            if row_missing {
                has_missing.store(true, Ordering::Relaxed);
            }
            if row_invalid {
                invalid.store(true, Ordering::Relaxed);
            }
            *ac_dst = total_alt;
        };

        if n_blocks > 0 && n_variants > 0 {
            #[cfg(feature = "parallel")]
            if n_variants >= 64 {
                use rayon::prelude::*;
                alt.par_chunks_mut(n_blocks)
                    .zip(valid.par_chunks_mut(n_blocks))
                    .zip(alt_counts.par_iter_mut())
                    .zip(haplotypes.par_chunks(n_haplotypes))
                    .for_each(|(((a_dst, v_dst), ac_dst), row)| {
                        pack_row(row, a_dst, v_dst, ac_dst);
                    });
            } else {
                for (((a_dst, v_dst), ac_dst), row) in alt
                    .chunks_mut(n_blocks)
                    .zip(valid.chunks_mut(n_blocks))
                    .zip(alt_counts.iter_mut())
                    .zip(haplotypes.chunks(n_haplotypes))
                {
                    pack_row(row, a_dst, v_dst, ac_dst);
                }
            }
            #[cfg(not(feature = "parallel"))]
            for (((a_dst, v_dst), ac_dst), row) in alt
                .chunks_mut(n_blocks)
                .zip(valid.chunks_mut(n_blocks))
                .zip(alt_counts.iter_mut())
                .zip(haplotypes.chunks(n_haplotypes))
            {
                pack_row(row, a_dst, v_dst, ac_dst);
            }
        }

        if invalid.load(Ordering::Relaxed) {
            return Err("phased haplotype LD expects binary alleles in 0, 1, or <0".into());
        }
        let has_missing = has_missing.load(Ordering::Relaxed);
        if has_missing {
            alt_counts = Vec::new();
        } else {
            valid = Vec::new();
        }
        Ok(Self {
            n_haplotypes,
            n_blocks,
            alt,
            valid,
            alt_counts,
            has_missing,
            #[cfg(target_arch = "x86_64")]
            use_popcnt: is_x86_feature_detected!("popcnt"),
            #[cfg(target_arch = "x86_64")]
            use_avx2: is_x86_feature_detected!("avx2"),
        })
    }

    #[inline]
    fn pair(&self, i: usize, j: usize) -> PhasedLd {
        let nb = self.n_blocks;
        let ai = &self.alt[i * nb..(i + 1) * nb];
        let aj = &self.alt[j * nb..(j + 1) * nb];
        if !self.has_missing {
            #[cfg(target_arch = "x86_64")]
            let n11 = if self.use_avx2 {
                // SAFETY: runtime-verified `avx2` in `pack`.
                unsafe { phased_n11_complete_avx2(ai, aj) }
            } else if self.use_popcnt {
                // SAFETY: runtime-verified `popcnt` in `pack`.
                unsafe { phased_n11_complete_popcnt(ai, aj) }
            } else {
                ai.iter()
                    .zip(aj)
                    .map(|(&x, &y)| (x & y).count_ones() as u64)
                    .sum()
            };
            #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
            let n11 = phased_n11_complete_neon(ai, aj);
            #[cfg(not(any(
                target_arch = "x86_64",
                all(target_arch = "aarch64", target_feature = "neon")
            )))]
            let n11: u64 = ai
                .iter()
                .zip(aj)
                .map(|(&x, &y)| (x & y).count_ones() as u64)
                .sum();
            phased_stats_from_counts(
                self.n_haplotypes as u64,
                self.alt_counts[i],
                self.alt_counts[j],
                n11,
            )
        } else {
            let vi = &self.valid[i * nb..(i + 1) * nb];
            let vj = &self.valid[j * nb..(j + 1) * nb];
            #[cfg(target_arch = "x86_64")]
            let (n, ci, cj, n11) = if self.use_popcnt {
                // SAFETY: runtime-verified `popcnt` in `pack`.
                unsafe { phased_counts_missing_popcnt(ai, vi, aj, vj) }
            } else {
                let (mut n, mut ci, mut cj, mut n11) = (0u64, 0u64, 0u64, 0u64);
                for (((&a0, &v0), &a1), &v1) in ai.iter().zip(vi).zip(aj).zip(vj) {
                    let both = v0 & v1;
                    n += both.count_ones() as u64;
                    let x = a0 & both;
                    let y = a1 & both;
                    ci += x.count_ones() as u64;
                    cj += y.count_ones() as u64;
                    n11 += (x & y).count_ones() as u64;
                }
                (n, ci, cj, n11)
            };
            #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
            let (n, ci, cj, n11) = phased_counts_missing_neon(ai, vi, aj, vj);
            #[cfg(not(any(
                target_arch = "x86_64",
                all(target_arch = "aarch64", target_feature = "neon")
            )))]
            let (n, ci, cj, n11) = {
                let (mut n, mut ci, mut cj, mut n11) = (0u64, 0u64, 0u64, 0u64);
                for (((&a0, &v0), &a1), &v1) in ai.iter().zip(vi).zip(aj).zip(vj) {
                    let both = v0 & v1;
                    n += both.count_ones() as u64;
                    let x = a0 & both;
                    let y = a1 & both;
                    ci += x.count_ones() as u64;
                    cj += y.count_ones() as u64;
                    n11 += (x & y).count_ones() as u64;
                }
                (n, ci, cj, n11)
            };
            phased_stats_from_counts(n, ci, cj, n11)
        }
    }
}

/// Bit-parallel pairwise phased haplotype LD (`D`, `D'`, `r`, `r^2`, `n`) returned
/// as a condensed upper triangle (`i < j`).
///
/// Expects row-major binary haplotypes `(n_variants, n_haplotypes)` in `0, 1`, or `<0`
/// (missing). Uses a single `AND + POPCNT` per 64 haplotypes when no calls are missing.
pub fn phased_ld_matrix(
    haplotypes: &[i8],
    n_variants: usize,
    n_haplotypes: usize,
) -> Result<Vec<PhasedLd>> {
    let bb = HaplotypeBitboards::pack(haplotypes, n_variants, n_haplotypes)?;
    let pairs = n_variants.saturating_mul(n_variants.saturating_sub(1)) / 2;
    if pairs == 0 {
        return Ok(Vec::new());
    }
    if n_haplotypes == 0 {
        return Ok(vec![
            PhasedLd {
                d: f64::NAN,
                d_prime: f64::NAN,
                r: f64::NAN,
                r2: f64::NAN,
                n: 0,
            };
            pairs
        ]);
    }
    let pb = crate::progress::Task::bar(pairs as u64, "phased_ld_matrix", "pairs");
    let row_fn = |i: usize| -> Vec<PhasedLd> {
        let mut row = Vec::with_capacity(n_variants - i - 1);
        for j in (i + 1)..n_variants {
            row.push(bb.pair(i, j));
        }
        pb.inc((n_variants - 1 - i) as u64);
        row
    };
    #[cfg(feature = "parallel")]
    if n_variants >= 128 {
        use rayon::prelude::*;
        let rows: Vec<Vec<PhasedLd>> = (0..n_variants - 1).into_par_iter().map(row_fn).collect();
        return Ok(rows.into_iter().flatten().collect());
    }
    let mut out = Vec::with_capacity(pairs);
    for i in 0..n_variants - 1 {
        out.extend(row_fn(i));
    }
    Ok(out)
}

/// Compute exact phased haplotype LD for all variant pairs `(i, j)` with
/// `positions[j] - positions[i] <= max_distance` and `r^2 >= min_r2`.
pub fn phased_bounded_ld(
    haplotypes: &[i8],
    positions: &[u64],
    n_haplotypes: usize,
    max_distance: u64,
    min_r2: f64,
) -> Result<Vec<PhasedLdPair>> {
    let n_variants = positions.len();
    if positions.windows(2).any(|w| w[1] < w[0]) {
        return Err("positions must be sorted ascending".into());
    }
    let bb = HaplotypeBitboards::pack(haplotypes, n_variants, n_haplotypes)?;
    let pb = crate::progress::Task::bar(n_variants as u64, "phased_bounded_ld", "variants");
    let row_fn = |i: usize| -> Vec<PhasedLdPair> {
        let pi = positions[i];
        let mut local = Vec::new();
        for (j, &pj) in positions.iter().enumerate().skip(i + 1) {
            let distance = pj - pi;
            if distance > max_distance {
                break;
            }
            let stats = bb.pair(i, j);
            if stats.r2.is_finite() && stats.r2 >= min_r2 {
                local.push(PhasedLdPair {
                    i,
                    j,
                    distance,
                    stats,
                });
            }
        }
        pb.inc(1);
        local
    };
    #[cfg(feature = "parallel")]
    if n_variants >= 256 {
        use rayon::prelude::*;
        let rows: Vec<Vec<PhasedLdPair>> = (0..n_variants).into_par_iter().map(row_fn).collect();
        return Ok(rows.into_iter().flatten().collect());
    }
    let mut out = Vec::new();
    for i in 0..n_variants {
        out.extend(row_fn(i));
    }
    Ok(out)
}

/// Stream phased haplotype LD decay statistics directly into fixed `bin_size`-bp
/// distance bins over `[0, max_distance]` without materialising pair vectors.
pub fn phased_ld_decay(
    haplotypes: &[i8],
    positions: &[u64],
    n_haplotypes: usize,
    max_distance: u64,
    bin_size: u64,
) -> Result<Vec<LdDecayBin>> {
    let n_variants = positions.len();
    if bin_size == 0 {
        return Err("bin_size must be positive".into());
    }
    if positions.windows(2).any(|w| w[1] < w[0]) {
        return Err("positions must be sorted ascending".into());
    }
    let bb = HaplotypeBitboards::pack(haplotypes, n_variants, n_haplotypes)?;
    let pb = crate::progress::Task::bar(n_variants as u64, "phased_ld_decay", "variants");
    let n_bins = usize::try_from(max_distance / bin_size)
        .ok()
        .and_then(|b| b.checked_add(1))
        .ok_or("phased_ld_decay bin count overflow")?;
    let mut probe = Vec::<u64>::new();
    probe
        .try_reserve_exact(n_bins)
        .map_err(|_| "phased_ld_decay bin allocation overflow or out of memory")?;
    drop(probe);
    let fold_range = |start_i: usize, end_i: usize| -> (Vec<u64>, Vec<f64>, Vec<f64>) {
        let mut counts = vec![0u64; n_bins];
        let mut sum_r2 = vec![0.0f64; n_bins];
        let mut sum_dp = vec![0.0f64; n_bins];
        for i in start_i..end_i {
            let pi = positions[i];
            for (j, &pj) in positions.iter().enumerate().skip(i + 1) {
                let dist = pj - pi;
                if dist > max_distance {
                    break;
                }
                let stats = bb.pair(i, j);
                if stats.r2.is_finite() {
                    let b = (dist / bin_size) as usize;
                    counts[b] += 1;
                    sum_r2[b] += stats.r2;
                    if stats.d_prime.is_finite() {
                        sum_dp[b] += stats.d_prime.abs();
                    }
                }
            }
        }
        pb.inc((end_i - start_i) as u64);
        (counts, sum_r2, sum_dp)
    };
    #[cfg(feature = "parallel")]
    let (counts, sum_r2, sum_dp) = if n_variants >= 256 {
        use rayon::prelude::*;
        let chunk = 64usize;
        let parts: Vec<_> = (0..n_variants.div_ceil(chunk))
            .into_par_iter()
            .map(|c| {
                let s = c * chunk;
                let e = (s + chunk).min(n_variants);
                fold_range(s, e)
            })
            .collect();
        let mut c_tot = vec![0u64; n_bins];
        let mut r2_tot = vec![0.0f64; n_bins];
        let mut dp_tot = vec![0.0f64; n_bins];
        for (c, r2, dp) in parts {
            for b in 0..n_bins {
                c_tot[b] += c[b];
                r2_tot[b] += r2[b];
                dp_tot[b] += dp[b];
            }
        }
        (c_tot, r2_tot, dp_tot)
    } else {
        fold_range(0, n_variants)
    };
    #[cfg(not(feature = "parallel"))]
    let (counts, sum_r2, sum_dp) = fold_range(0, n_variants);

    let mut bins = Vec::with_capacity(n_bins);
    for b in 0..n_bins {
        let start = b as u64 * bin_size;
        let end = start.saturating_add(bin_size);
        let c = counts[b];
        bins.push(LdDecayBin {
            start,
            end,
            count: c,
            mean_r2: if c > 0 {
                sum_r2[b] / c as f64
            } else {
                f64::NAN
            },
            mean_abs_d_prime: if c > 0 {
                sum_dp[b] / c as f64
            } else {
                f64::NAN
            },
        });
    }
    Ok(bins)
}
