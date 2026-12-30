//! Genotype-dependent statistics: observed heterozygosity and Weir-Cockerham FST.
use crate::Result;

fn validate_shape(calls: &[i8], n_variants: usize, n_samples: usize, ploidy: usize) -> Result<()> {
    let expected = n_variants
        .checked_mul(n_samples)
        .and_then(|x| x.checked_mul(ploidy))
        .ok_or("genotype shape overflow")?;
    if ploidy == 0 || calls.len() != expected {
        return Err("invalid genotype block shape".into());
    }
    Ok(())
}

/// Classify a single sample call: `Ok(Some(is_het))` if called, `Ok(None)` if missing.
#[inline]
fn classify_call(call: &[i8]) -> Result<Option<bool>> {
    if call.len() == 2 {
        let (a, b) = (call[0], call[1]);
        if a < -2 || b < -2 {
            return Err("invalid allele index".into());
        }
        if a == -2 && b != -2 {
            return Err("non-trailing padding".into());
        }
        if a < 0 || b < 0 {
            return Ok(None);
        }
        return Ok(Some(a != b));
    }
    let mut first = None;
    let mut het = false;
    let mut padded = false;
    let mut missing = false;
    for &a in call {
        match a {
            -2 => {
                padded = true;
                missing = true;
            }
            _ if padded => return Err("non-trailing padding".into()),
            -1 => missing = true,
            x if x >= 0 => match first {
                None => first = Some(x),
                Some(f) if f != x => het = true,
                Some(_) => {}
            },
            _ => return Err("invalid allele index".into()),
        }
    }
    if missing || first.is_none() {
        Ok(None)
    } else {
        Ok(Some(het))
    }
}

/// Count diploid `(called, het)` calls with exact validation (`None` on invalid allele).
///
/// Uses a bounded NEON `vld2q_s8` batching kernel (discovered with `ideavolve`,
/// task `observed_het`) on `aarch64`, accumulating at most 128 vectors per `u8` lane
/// to prevent overflow before reducing with `vaddlvq_u8`.
#[cfg(target_arch = "aarch64")]
#[inline]
fn count_diploid_het_neon(row: &[i8]) -> Option<(u64, u64)> {
    use core::arch::aarch64::*;
    let samples = row.len() / 2;
    let mut called_total = 0u64;
    let mut het_total = 0u64;
    let mut i = 0usize;
    let vectors_per_batch = 128usize; // max 128 <= u8::MAX (255) per lane

    // SAFETY: pure NEON register initialization intrinsics (aarch64 always has NEON).
    let (minus_two, zero, mut bad_acc) = unsafe { (vdupq_n_s8(-2), vdupq_n_s8(0), vdupq_n_u8(0)) };

    while samples - i >= 16 {
        let batch_vectors = ((samples - i) / 16).min(vectors_per_batch);
        // SAFETY: pure NEON register initialization.
        let (mut called_acc, mut het_acc) = unsafe { (vdupq_n_u8(0), vdupq_n_u8(0)) };
        for _ in 0..batch_vectors {
            // SAFETY: `samples - i >= 16` guarantees `row[i * 2 .. i * 2 + 32]` is in bounds;
            // `batch_vectors <= 128` keeps each `u8` accumulator lane <= 128.
            unsafe {
                let pair = vld2q_s8(row.as_ptr().add(i * 2));
                let a = pair.0;
                let b = pair.1;
                let min_ab = vminq_s8(a, b);
                let below_range = vcltq_s8(min_ab, minus_two);
                let a_is_minus_two = vceqq_s8(a, minus_two);
                let b_is_not_minus_two = vmvnq_u8(vceqq_s8(b, minus_two));
                let invalid = vorrq_u8(below_range, vandq_u8(a_is_minus_two, b_is_not_minus_two));
                bad_acc = vorrq_u8(bad_acc, invalid);
                let called = vcgeq_s8(min_ab, zero);
                let different = vmvnq_u8(vceqq_s8(a, b));
                let het = vandq_u8(called, different);
                called_acc = vaddq_u8(called_acc, vshrq_n_u8::<7>(called));
                het_acc = vaddq_u8(het_acc, vshrq_n_u8::<7>(het));
            }
            i += 16;
        }
        // SAFETY: horizontal reduction on NEON registers.
        called_total += u64::from(unsafe { vaddlvq_u8(called_acc) });
        het_total += u64::from(unsafe { vaddlvq_u8(het_acc) });
    }
    // SAFETY: horizontal max on NEON register.
    if unsafe { vmaxvq_u8(bad_acc) } != 0 {
        return None;
    }
    while i < samples {
        let a = row[i * 2];
        let b = row[i * 2 + 1];
        if a < -2 || b < -2 || (a == -2 && b != -2) {
            return None;
        }
        let ok = a >= 0 && b >= 0;
        called_total += u64::from(ok);
        het_total += u64::from(ok && a != b);
        i += 1;
    }
    Some((called_total, het_total))
}

/// AVX2 diploid `(called, het)` row counter on `x86_64` (16 diploid samples per 32-byte load).
///
/// # Safety
/// Caller must verify `std::arch::is_x86_feature_detected!("avx2")`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn count_diploid_het_avx2(row: &[i8]) -> Option<(u64, u64)> {
    use core::arch::x86_64::*;
    let samples = row.len() / 2;
    let mut called_total = 0u64;
    let mut het_total = 0u64;
    let mut i = 0usize;
    let m2 = _mm256_set1_epi8(-2);
    let ptr = row.as_ptr();
    while samples - i >= 16 {
        // SAFETY: `samples - i >= 16` guarantees 32 readable bytes at `ptr.add(i * 2)`.
        let v = unsafe { _mm256_loadu_si256(ptr.add(i * 2).cast()) };
        let below = _mm256_cmpgt_epi8(m2, v);
        if _mm256_movemask_epi8(below) != 0 {
            return None;
        }
        let eq_m2 = _mm256_movemask_epi8(_mm256_cmpeq_epi8(v, m2)) as u32;
        if (eq_m2 & !(eq_m2 >> 1)) & 0x5555_5555 != 0 {
            return None;
        }
        let neg = _mm256_movemask_epi8(v) as u32;
        let both_nonneg = ((neg | (neg >> 1)) & 0x5555_5555) ^ 0x5555_5555;
        let swapped = _mm256_or_si256(_mm256_srli_epi16(v, 8), _mm256_slli_epi16(v, 8));
        let eq_pair = _mm256_movemask_epi8(_mm256_cmpeq_epi16(v, swapped)) as u32;
        let diff_mask = (!eq_pair) & 0x5555_5555;
        called_total += u64::from(both_nonneg.count_ones());
        het_total += u64::from((both_nonneg & diff_mask).count_ones());
        i += 16;
    }
    while i < samples {
        let a = row[i * 2];
        let b = row[i * 2 + 1];
        if a < -2 || b < -2 || (a == -2 && b != -2) {
            return None;
        }
        let ok = a >= 0 && b >= 0;
        called_total += u64::from(ok);
        het_total += u64::from(ok && a != b);
        i += 1;
    }
    Some((called_total, het_total))
}

/// Per-variant observed heterozygosity (matching `scikit-allel.heterozygosity_observed`).
/// Returns `NaN` for variants with zero complete called genotypes.
pub fn observed_heterozygosity(
    calls: &[i8],
    n_variants: usize,
    n_samples: usize,
    ploidy: usize,
) -> Result<Vec<f64>> {
    validate_shape(calls, n_variants, n_samples, ploidy)?;
    if n_samples == 0 {
        return Ok(vec![f64::NAN; n_variants]);
    }
    let stride = n_samples * ploidy;
    let row_fn = |row: &[i8]| -> Result<f64> {
        let mut het = 0u64;
        let mut called = 0u64;
        if ploidy == 2 {
            #[cfg(target_arch = "aarch64")]
            {
                if let Some((c, h)) = count_diploid_het_neon(row) {
                    called = c;
                    het = h;
                } else {
                    for &[a, b] in row.as_chunks::<2>().0 {
                        classify_call(&[a, b])?;
                    }
                }
            }
            #[cfg(target_arch = "x86_64")]
            {
                let res = if is_x86_feature_detected!("avx2") {
                    // SAFETY: runtime-verified `avx2` support above.
                    unsafe { count_diploid_het_avx2(row) }
                } else {
                    let mut bad = false;
                    let (mut c, mut h) = (0u64, 0u64);
                    for &[a, b] in row.as_chunks::<2>().0 {
                        if a < -2 || b < -2 || (a == -2 && b != -2) {
                            bad = true;
                            break;
                        }
                        let ok = a >= 0 && b >= 0;
                        c += u64::from(ok);
                        h += u64::from(ok && a != b);
                    }
                    if bad { None } else { Some((c, h)) }
                };
                if let Some((c, h)) = res {
                    called = c;
                    het = h;
                } else {
                    for &[a, b] in row.as_chunks::<2>().0 {
                        classify_call(&[a, b])?;
                    }
                }
            }
            #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
            {
                let mut bad = 0u8;
                for &[a, b] in row.as_chunks::<2>().0 {
                    bad |= u8::from(a < -2 || b < -2 || (a == -2 && b != -2));
                    let ok = a >= 0 && b >= 0;
                    called += u64::from(ok);
                    het += u64::from(ok && a != b);
                }
                if bad != 0 {
                    for &[a, b] in row.as_chunks::<2>().0 {
                        classify_call(&[a, b])?;
                    }
                }
            }
        } else {
            for call in row.chunks_exact(ploidy) {
                if let Some(is_het) = classify_call(call)? {
                    called += 1;
                    het += u64::from(is_het);
                }
            }
        }
        Ok(if called > 0 {
            het as f64 / called as f64
        } else {
            f64::NAN
        })
    };
    #[cfg(feature = "parallel")]
    if n_variants >= 256 {
        use rayon::prelude::*;
        return calls.par_chunks_exact(stride).map(row_fn).collect();
    }
    calls.chunks_exact(stride).map(row_fn).collect()
}

/// Accumulate per-sample diploid `(called, het)` counts across one variant row with
/// exact validation using NEON `vld2q_s8` + widening `vaddq_u64` on `aarch64`
/// (discovered with `ideavolve`, task `observed_het_per_sample`).
#[cfg(target_arch = "aarch64")]
#[inline]
fn accum_diploid_het_row_neon(row: &[i8], called: &mut [u64], het: &mut [u64]) -> bool {
    use core::arch::aarch64::*;
    let (blocks, tail) = row.as_chunks::<32>();
    assert!(
        called.len() >= row.len() / 2 && het.len() >= row.len() / 2,
        "per-sample accumulator slice too short"
    );
    // SAFETY: pure NEON register initialization.
    let (zero, minus_two, one, mut invalid_acc) =
        unsafe { (vdupq_n_s8(0), vdupq_n_s8(-2), vdupq_n_u8(1), vdupq_n_u8(0)) };
    let mut called_ptr = called.as_mut_ptr();
    let mut het_ptr = het.as_mut_ptr();

    for block in blocks {
        // SAFETY: `block` has 32 bytes; `assert!` above ensures `called_ptr` and `het_ptr`
        // have at least 16 `u64` elements remaining for each block.
        unsafe {
            let pairs = vld2q_s8(block.as_ptr());
            let a = pairs.0;
            let b = pairs.1;
            let called_mask = vcgeq_s8(vorrq_s8(a, b), zero);
            let het_mask = vandq_u8(called_mask, vmvnq_u8(vceqq_s8(a, b)));
            let invalid_mask = vorrq_u8(
                vorrq_u8(vcltq_s8(a, minus_two), vcltq_s8(b, minus_two)),
                vandq_u8(vceqq_s8(a, minus_two), vmvnq_u8(vceqq_s8(b, minus_two))),
            );
            invalid_acc = vorrq_u8(invalid_acc, invalid_mask);

            macro_rules! widen_add {
                ($mask:expr, $ptr:ident) => {{
                    let bytes = vandq_u8($mask, one);
                    let lo16 = vmovl_u8(vget_low_u8(bytes));
                    let hi16 = vmovl_u8(vget_high_u8(bytes));
                    let lo32a = vmovl_u16(vget_low_u16(lo16));
                    let lo32b = vmovl_u16(vget_high_u16(lo16));
                    let hi32a = vmovl_u16(vget_low_u16(hi16));
                    let hi32b = vmovl_u16(vget_high_u16(hi16));
                    let vals = [
                        vmovl_u32(vget_low_u32(lo32a)),
                        vmovl_u32(vget_high_u32(lo32a)),
                        vmovl_u32(vget_low_u32(lo32b)),
                        vmovl_u32(vget_high_u32(lo32b)),
                        vmovl_u32(vget_low_u32(hi32a)),
                        vmovl_u32(vget_high_u32(hi32a)),
                        vmovl_u32(vget_low_u32(hi32b)),
                        vmovl_u32(vget_high_u32(hi32b)),
                    ];
                    for (k, v) in vals.into_iter().enumerate() {
                        let p = $ptr.add(k * 2);
                        vst1q_u64(p, vaddq_u64(vld1q_u64(p), v));
                    }
                    $ptr = $ptr.add(16);
                }};
            }
            widen_add!(called_mask, called_ptr);
            widen_add!(het_mask, het_ptr);
        }
    }

    // SAFETY: horizontal max on NEON register.
    let mut bad = unsafe { vmaxvq_u8(invalid_acc) } != 0;
    let tail_base = blocks.len() * 16;
    for (lane, &[a, b]) in tail.as_chunks::<2>().0.iter().enumerate() {
        bad |= a < -2 || b < -2 || (a == -2 && b != -2);
        let is_called = a >= 0 && b >= 0;
        let sample = tail_base + lane;
        called[sample] = called[sample].wrapping_add(u64::from(is_called));
        het[sample] = het[sample].wrapping_add(u64::from(is_called && a != b));
    }
    !bad
}

/// Accumulate per-sample diploid `(called, het)` counts across one variant row with
/// exact validation using AVX2 `_mm256_shuffle_epi8` deinterleave on `x86_64`.
///
/// # Safety
/// Caller must verify `avx2` support.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn accum_diploid_het_row_avx2(row: &[i8], called: &mut [u64], het: &mut [u64]) -> bool {
    use core::arch::x86_64::*;
    let (blocks, tail) = row.as_chunks::<32>();
    assert!(
        called.len() >= row.len() / 2 && het.len() >= row.len() / 2,
        "per-sample accumulator slice too short"
    );
    let shuf_even = _mm256_setr_epi8(
        0, 2, 4, 6, 8, 10, 12, 14, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
        0, 2, 4, 6, 8, 10, 12, 14,
    );
    let shuf_odd = _mm256_setr_epi8(
        1, 3, 5, 7, 9, 11, 13, 15, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
        1, 3, 5, 7, 9, 11, 13, 15,
    );
    let minus_two = _mm_set1_epi8(-2);
    let mut bad = false;

    for (bi, block) in blocks.iter().enumerate() {
        // SAFETY: `block` has 32 bytes; `assert!` ensures 16 `u64` per block in `called`/`het`.
        let (called_m, het_m, invalid_m) = unsafe {
            let v = _mm256_loadu_si256(block.as_ptr().cast::<__m256i>());
            let ev = _mm256_shuffle_epi8(v, shuf_even);
            let od = _mm256_shuffle_epi8(v, shuf_odd);
            let a = _mm_or_si128(
                _mm256_castsi256_si128(ev),
                _mm256_extracti128_si256::<1>(ev),
            );
            let b = _mm_or_si128(
                _mm256_castsi256_si128(od),
                _mm256_extracti128_si256::<1>(od),
            );
            let a_ge0 = _mm_cmpgt_epi8(a, _mm_set1_epi8(-1));
            let b_ge0 = _mm_cmpgt_epi8(b, _mm_set1_epi8(-1));
            // Match scalar `classify_call`: only fully non-negative `[x, y]` (`x, y >= 0`) are called.
            let called_v = _mm_and_si128(a_ge0, b_ge0);
            let called_m = (_mm_movemask_epi8(called_v) as u32) & 0xFFFF;
            let het_v = _mm_and_si128(
                _mm_and_si128(a_ge0, b_ge0),
                _mm_xor_si128(_mm_cmpeq_epi8(a, b), _mm_set1_epi8(-1)),
            );
            let het_m = (_mm_movemask_epi8(het_v) as u32) & 0xFFFF;
            let lt_m2 = _mm_or_si128(_mm_cmpgt_epi8(minus_two, a), _mm_cmpgt_epi8(minus_two, b));
            let partial_m2 = _mm_andnot_si128(_mm_cmpeq_epi8(a, b), _mm_cmpeq_epi8(a, minus_two));
            let invalid_m = _mm_movemask_epi8(_mm_or_si128(lt_m2, partial_m2));
            (called_m, het_m, invalid_m)
        };
        bad |= invalid_m != 0;
        let base = bi * 16;
        let mut cm = called_m;
        while cm != 0 {
            let k = cm.trailing_zeros() as usize;
            called[base + k] = called[base + k].wrapping_add(1);
            cm &= cm - 1;
        }
        let mut hm = het_m;
        while hm != 0 {
            let k = hm.trailing_zeros() as usize;
            het[base + k] = het[base + k].wrapping_add(1);
            hm &= hm - 1;
        }
    }

    let tail_base = blocks.len() * 16;
    for (lane, &[a, b]) in tail.as_chunks::<2>().0.iter().enumerate() {
        bad |= a < -2 || b < -2 || (a == -2 && b != -2);
        let is_called = a >= 0 && b >= 0;
        let sample = tail_base + lane;
        called[sample] = called[sample].wrapping_add(u64::from(is_called));
        het[sample] = het[sample].wrapping_add(u64::from(a >= 0 && b >= 0 && a != b));
    }
    !bad
}

/// Per-sample observed heterozygosity across all variants.
pub fn observed_heterozygosity_per_sample(
    calls: &[i8],
    n_variants: usize,
    n_samples: usize,
    ploidy: usize,
) -> Result<Vec<f64>> {
    validate_shape(calls, n_variants, n_samples, ploidy)?;
    if n_samples == 0 {
        return Ok(Vec::new());
    }
    let mut het = vec![0u64; n_samples];
    let mut called = vec![0u64; n_samples];
    let stride = n_samples * ploidy;
    for row in calls.chunks_exact(stride) {
        if ploidy == 2 {
            #[cfg(target_arch = "aarch64")]
            {
                if !accum_diploid_het_row_neon(row, &mut called, &mut het) {
                    for &[a, b] in row.as_chunks::<2>().0 {
                        classify_call(&[a, b])?;
                    }
                }
            }
            #[cfg(target_arch = "x86_64")]
            {
                if is_x86_feature_detected!("avx2") {
                    // SAFETY: runtime-verified `avx2` support above.
                    if !unsafe { accum_diploid_het_row_avx2(row, &mut called, &mut het) } {
                        for &[a, b] in row.as_chunks::<2>().0 {
                            classify_call(&[a, b])?;
                        }
                    }
                } else {
                    for (s, call) in row.chunks_exact(ploidy).enumerate() {
                        if let Some(is_het) = classify_call(call)? {
                            called[s] += 1;
                            het[s] += u64::from(is_het);
                        }
                    }
                }
            }
            #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
            {
                for (s, call) in row.chunks_exact(ploidy).enumerate() {
                    if let Some(is_het) = classify_call(call)? {
                        called[s] += 1;
                        het[s] += u64::from(is_het);
                    }
                }
            }
        } else {
            for (s, call) in row.chunks_exact(ploidy).enumerate() {
                if let Some(is_het) = classify_call(call)? {
                    called[s] += 1;
                    het[s] += u64::from(is_het);
                }
            }
        }
    }
    Ok(het
        .into_iter()
        .zip(called)
        .map(|(h, c)| if c > 0 { h as f64 / c as f64 } else { f64::NAN })
        .collect())
}

/// Per-variant, per-allele Weir & Cockerham (1984) variance components `(a, b, c)`.
#[derive(Debug, Clone, PartialEq)]
pub struct WeirCockerham {
    pub a: Vec<Vec<f64>>,
    pub b: Vec<Vec<f64>>,
    pub c: Vec<Vec<f64>>,
}

impl WeirCockerham {
    /// Per-site FST ratio `sum(a) / sum(a + b + c)`.
    pub fn site_fst(&self, site: usize) -> f64 {
        let num: f64 = self.a[site].iter().sum();
        let den: f64 = self.a[site]
            .iter()
            .zip(&self.b[site])
            .zip(&self.c[site])
            .map(|((&x, &y), &z)| x + y + z)
            .sum();
        if den == 0.0 { f64::NAN } else { num / den }
    }

    /// Global ratio-of-sums FST across all variants and alleles, skipping NaN terms.
    pub fn fst(&self) -> f64 {
        let mut num = 0.0f64;
        let mut den = 0.0f64;
        for i in 0..self.a.len() {
            for j in 0..self.a[i].len() {
                let (a, b, c) = (self.a[i][j], self.b[i][j], self.c[i][j]);
                let s = a + b + c;
                if a.is_finite() && s.is_finite() {
                    num += a;
                    den += s;
                }
            }
        }
        if den == 0.0 { f64::NAN } else { num / den }
    }
}

/// Biallelic diploid allele-counting kernels adapted from `ideavolve`
/// (`fst_counts-haiku-2.rs`): dense 16-variant NEON `transpose16` + `vqtbl1q_u8`
/// lookup path and `TAB32` sparse path for sparse populations or `n_samples > 32767`.
mod fst_counts {
    pub(super) const DENSE_PCT: usize = 25;

    /// Members per flush on the sparse/dense byte-lane accumulators. A byte lane gains at most 2
    /// per member, so 127 members keep every lane sum at or below 254 (no carry into next lane).
    const CHUNK: usize = 127;

    /// Variant rows processed together on the sparse path. One member index load serves all rows.
    pub(super) const SP_LANES: usize = 8;

    /// Dense-path value for class pair `c = c0 * 4 + c1`, as four 8-bit lanes:
    /// `a0 | a1 << 8 | h0 << 16 | h1 << 24`.
    /// Classes: 0 = allele 0, 1 = allele 1, 2 = other non-negative allele, 3 = missing.
    const fn build_val32() -> [u32; 16] {
        let mut t = [0u32; 16];
        let mut c = 0usize;
        while c < 16 {
            let c0 = c >> 2;
            let c1 = c & 3;
            let zeros = (c0 == 0) as u32 + (c1 == 0) as u32;
            let ones = (c0 == 1) as u32 + (c1 == 1) as u32;
            let het = c0 < 3 && c1 < 3 && c0 != c1;
            let h0 = (het && (c0 == 0 || c1 == 0)) as u32;
            let h1 = (het && (c0 == 1 || c1 == 1)) as u32;
            t[c] = zeros | (ones << 8) | (h0 << 16) | (h1 << 24);
            c += 1;
        }
        t
    }

    const VAL32: [u32; 16] = build_val32();

    const fn byte_tab(shift: u32) -> [u8; 16] {
        let mut t = [0u8; 16];
        let mut c = 0usize;
        while c < 16 {
            t[c] = ((VAL32[c] >> shift) & 0xFF) as u8;
            c += 1;
        }
        t
    }

    static T_A0: [u8; 16] = byte_tab(0);
    static T_A1: [u8; 16] = byte_tab(8);
    static T_H0: [u8; 16] = byte_tab(16);
    static T_H1: [u8; 16] = byte_tab(24);

    /// Allele class of one byte: 0 for 0, 1 for 1, 2 for other non-negative values, 3 for negative.
    const fn cls_const(x: u8) -> u8 {
        let m = if x < 2 { x } else { 2 };
        m + (x >> 7)
    }

    const fn build_cls() -> [u8; 256] {
        let mut t = [0u8; 256];
        let mut b = 0usize;
        while b < 256 {
            t[b] = cls_const(b as u8);
            b += 1;
        }
        t
    }

    const CLS: [u8; 256] = build_cls();

    /// Sparse-path value for a little-endian `u16` holding two raw alleles (low byte = first allele).
    /// Entry = `VAL32[(cls(first) << 2) | cls(second)]`, laid out as four 8-bit lanes
    /// `a0 | a1 << 8 | h0 << 16 | h1 << 24`. Each lane holds at most 2 per member.
    const fn build_tab32() -> [u32; 65536] {
        let mut t = [0u32; 65536];
        let mut w = 0usize;
        while w < 65536 {
            let lo = CLS[w & 0xFF] as usize;
            let hi = CLS[w >> 8] as usize;
            t[w] = VAL32[(lo << 2) | hi];
            w += 1;
        }
        t
    }

    static TAB32: [u32; 65536] = build_tab32();

    /// Allele class: 0 for 0, 1 for 1, 2 for other non-negative values, 3 for negative (missing).
    #[inline(always)]
    fn cls(x: i8) -> usize {
        let u = x as u8;
        (u.min(2) + (u >> 7)) as usize
    }

    /// Dense code of one sample for one variant: `(class of allele 0) * 4 + (class of allele 1)`.
    #[inline(always)]
    fn code_of(a: i8, b: i8) -> u8 {
        ((cls(a) << 2) | cls(b)) as u8
    }

    /// Transposes a 16 x 16 byte matrix held in 16 NEON registers: output `j`, lane `i` equals
    /// input `i`, lane `j`. Stage `k` swaps row-index bit `k` with lane bit `k`.
    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    fn transpose16(
        mut r: [core::arch::aarch64::uint8x16_t; 16],
    ) -> [core::arch::aarch64::uint8x16_t; 16] {
        use core::arch::aarch64::*;
        // SAFETY: only register-to-register NEON intrinsics; no memory is accessed.
        unsafe {
            for p in (0..16).step_by(2) {
                let a = r[p];
                let b = r[p + 1];
                r[p] = vtrn1q_u8(a, b);
                r[p + 1] = vtrn2q_u8(a, b);
            }
            for p in 0..16 {
                if (p & 2) == 0 {
                    let q = p + 2;
                    let a = vreinterpretq_u16_u8(r[p]);
                    let b = vreinterpretq_u16_u8(r[q]);
                    r[p] = vreinterpretq_u8_u16(vtrn1q_u16(a, b));
                    r[q] = vreinterpretq_u8_u16(vtrn2q_u16(a, b));
                }
            }
            for p in 0..16 {
                if (p & 4) == 0 {
                    let q = p + 4;
                    let a = vreinterpretq_u32_u8(r[p]);
                    let b = vreinterpretq_u32_u8(r[q]);
                    r[p] = vreinterpretq_u8_u32(vtrn1q_u32(a, b));
                    r[q] = vreinterpretq_u8_u32(vtrn2q_u32(a, b));
                }
            }
            for p in 0..16 {
                if (p & 8) == 0 {
                    let q = p + 8;
                    let a = vreinterpretq_u64_u8(r[p]);
                    let b = vreinterpretq_u64_u8(r[q]);
                    r[p] = vreinterpretq_u8_u64(vcombine_u64(vget_low_u64(a), vget_low_u64(b)));
                    r[q] = vreinterpretq_u8_u64(vcombine_u64(vget_high_u64(a), vget_high_u64(b)));
                }
            }
        }
        r
    }

    /// NEON fill of `codes` for the first `span / 16 * 16` samples of the span starting at `lo`.
    /// Writes `codes[16 * s + l] = code of sample s for row l`. Returns span samples filled.
    #[cfg(target_arch = "aarch64")]
    fn fill_groups(rows: &[&[i8]; 16], lo: usize, span: usize, codes: &mut [u8]) -> usize {
        use core::arch::aarch64::*;
        let groups = span / 16;
        if groups == 0 {
            return 0;
        }
        assert!(codes.len() >= 16 * (lo + span));
        for row in rows.iter() {
            assert!(row.len() >= 2 * span);
        }
        let mut srcs = [core::ptr::null::<u8>(); 16];
        for l in 0..16 {
            srcs[l] = rows[l].as_ptr() as *const u8;
        }
        let dst = codes.as_mut_ptr();
        // SAFETY: for group `g < groups`, the 32 bytes read from each row start at `32 * g` and
        // end at `32 * (g + 1) <= 32 * groups <= 2 * span`, within the asserted row slice length.
        // The 16 stores of group `g` write `16` bytes at `16 * (lo + 16 * g + j)` for `j < 16`,
        // all ending at or before `16 * (lo + span) <= codes.len()`.
        unsafe {
            let two = vdupq_n_u8(2);
            for g in 0..groups {
                let mut cd = [vdupq_n_u8(0); 16];
                for l in 0..16 {
                    let pair = vld2q_u8(srcs[l].add(32 * g));
                    let c0 = vsraq_n_u8::<7>(vminq_u8(pair.0, two), pair.0);
                    let c1 = vsraq_n_u8::<7>(vminq_u8(pair.1, two), pair.1);
                    cd[l] = vsliq_n_u8::<2>(c1, c0);
                }
                let t = transpose16(cd);
                let s0 = lo + 16 * g;
                for (j, &tj) in t.iter().enumerate() {
                    vst1q_u8(dst.add(16 * (s0 + j)), tj);
                }
            }
        }
        groups * 16
    }

    /// Transposes a 16 x 16 byte matrix held in 16 SSE `__m128i` registers using the
    /// 4-stage butterfly (`unpacklo_epi8` / `unpackhi_epi8`): output `j`, lane `i` equals
    /// input `i`, lane `j`.
    ///
    /// # Safety
    /// Caller must verify `avx2` support.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn transpose16_x86(
        mut r: [core::arch::x86_64::__m128i; 16],
    ) -> [core::arch::x86_64::__m128i; 16] {
        use core::arch::x86_64::*;
        let mut t = [_mm_setzero_si128(); 16];
        // Stage 1: pair (p, p + 8)
        for p in 0..8 {
            t[p] = _mm_unpacklo_epi8(r[p], r[p + 8]);
            t[p + 8] = _mm_unpackhi_epi8(r[p], r[p + 8]);
        }
        // Stage 2: pair (p, p + 4) within each 8-register half
        for half in 0..2 {
            let base = half * 8;
            for p in 0..4 {
                r[base + p] = _mm_unpacklo_epi8(t[base + p], t[base + p + 4]);
                r[base + p + 4] = _mm_unpackhi_epi8(t[base + p], t[base + p + 4]);
            }
        }
        // Stage 3: pair (p, p + 2) within each 4-register group
        for grp in 0..4 {
            let base = grp * 4;
            for p in 0..2 {
                t[base + p] = _mm_unpacklo_epi8(r[base + p], r[base + p + 2]);
                t[base + p + 2] = _mm_unpackhi_epi8(r[base + p], r[base + p + 2]);
            }
        }
        // Stage 4: pair (2*p, 2*p + 1)
        for grp in 0..8 {
            let base = grp * 2;
            r[base] = _mm_unpacklo_epi8(t[base], t[base + 1]);
            r[base + 1] = _mm_unpackhi_epi8(t[base], t[base + 1]);
        }
        r
    }

    /// AVX2 fill of `codes` for the first `span / 16 * 16` samples of the span starting at `lo`.
    ///
    /// # Safety
    /// Caller must verify `avx2` support.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn fill_groups_avx2(
        rows: &[&[i8]; 16],
        lo: usize,
        span: usize,
        codes: &mut [u8],
    ) -> usize {
        use core::arch::x86_64::*;
        let groups = span / 16;
        if groups == 0 {
            return 0;
        }
        assert!(codes.len() >= 16 * (lo + span));
        for row in rows.iter() {
            assert!(row.len() >= 2 * span);
        }
        let mut srcs = [core::ptr::null::<u8>(); 16];
        for l in 0..16 {
            srcs[l] = rows[l].as_ptr() as *const u8;
        }
        let dst = codes.as_mut_ptr();
        let two = _mm_set1_epi8(2);
        let one_mask = _mm_set1_epi8(1);
        let shuf_even = _mm256_setr_epi8(
            0, 2, 4, 6, 8, 10, 12, 14, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
            -1, 0, 2, 4, 6, 8, 10, 12, 14,
        );
        let shuf_odd = _mm256_setr_epi8(
            1, 3, 5, 7, 9, 11, 13, 15, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
            -1, 1, 3, 5, 7, 9, 11, 13, 15,
        );
        // SAFETY: for group `g < groups`, the 32 bytes read from each row end at
        // `32 * (g + 1) <= 32 * groups <= 2 * span`, and the 16 stores write `16` bytes
        // at `16 * (lo + 16 * g + j)` ending at or before `16 * (lo + span) <= codes.len()`.
        unsafe {
            for g in 0..groups {
                let mut cd = [_mm_setzero_si128(); 16];
                for l in 0..16 {
                    let v = _mm256_loadu_si256(srcs[l].add(32 * g) as *const __m256i);
                    let ev = _mm256_shuffle_epi8(v, shuf_even);
                    let od = _mm256_shuffle_epi8(v, shuf_odd);
                    let a = _mm_or_si128(
                        _mm256_castsi256_si128(ev),
                        _mm256_extracti128_si256::<1>(ev),
                    );
                    let b = _mm_or_si128(
                        _mm256_castsi256_si128(od),
                        _mm256_extracti128_si256::<1>(od),
                    );
                    let c0 = _mm_add_epi8(
                        _mm_min_epu8(a, two),
                        _mm_and_si128(_mm_srli_epi16::<7>(a), one_mask),
                    );
                    let c1 = _mm_add_epi8(
                        _mm_min_epu8(b, two),
                        _mm_and_si128(_mm_srli_epi16::<7>(b), one_mask),
                    );
                    cd[l] = _mm_or_si128(_mm_slli_epi16::<2>(c0), c1);
                }
                let t = transpose16_x86(cd);
                let s0 = lo + 16 * g;
                for (j, &tj) in t.iter().enumerate() {
                    _mm_storeu_si128(dst.add(16 * (s0 + j)) as *mut __m128i, tj);
                }
            }
        }
        groups * 16
    }

    /// Fills `codes` for samples `lo..lo + span` and all 16 rows. Layout: `codes[16 * s + l]`.
    pub(super) fn fill_codes(rows: &[&[i8]; 16], lo: usize, span: usize, codes: &mut [u8]) {
        #[cfg(target_arch = "aarch64")]
        let done = fill_groups(rows, lo, span, codes);
        #[cfg(target_arch = "x86_64")]
        let done = if is_x86_feature_detected!("avx2") {
            // SAFETY: runtime-verified `avx2` support above.
            unsafe { fill_groups_avx2(rows, lo, span, codes) }
        } else {
            0usize
        };
        #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
        let done = 0usize;
        for i in done..span {
            let s = lo + i;
            for l in 0..16 {
                let row = rows[l];
                codes[16 * s + l] = code_of(row[2 * i], row[2 * i + 1]);
            }
        }
    }

    /// Sums the four fields over the members of one population for 16 variant lanes.
    /// Every member contributes one 16-byte code vector; each field is a table lookup per code.
    /// Returns `tot[field][lane]` with field order `a0, a1, h0, h1`.
    #[cfg(target_arch = "aarch64")]
    pub(super) fn dense_block_pop(codes: &[u8], m: &[u32]) -> [[u16; 16]; 4] {
        use core::arch::aarch64::*;
        let mut tot = [[0u16; 16]; 4];
        // SAFETY: callers validate every member index `s < n_samples` and allocate
        // `codes.len() == 16 * n_samples`, so the 16-byte load at `16 * s` lies inside `codes`.
        // Table pointers reference static 16-byte arrays, and stores target the local `tot` array.
        unsafe {
            let t0 = vld1q_u8(T_A0.as_ptr());
            let t1 = vld1q_u8(T_A1.as_ptr());
            let t2 = vld1q_u8(T_H0.as_ptr());
            let t3 = vld1q_u8(T_H1.as_ptr());
            let base = codes.as_ptr();
            let mut lo = [vdupq_n_u16(0); 4];
            let mut hi = [vdupq_n_u16(0); 4];
            for chunk in m.chunks(CHUNK) {
                let mut acc = [vdupq_n_u8(0); 4];
                for &s in chunk {
                    let c = vld1q_u8(base.add(16 * s as usize));
                    acc[0] = vaddq_u8(acc[0], vqtbl1q_u8(t0, c));
                    acc[1] = vaddq_u8(acc[1], vqtbl1q_u8(t1, c));
                    acc[2] = vaddq_u8(acc[2], vqtbl1q_u8(t2, c));
                    acc[3] = vaddq_u8(acc[3], vqtbl1q_u8(t3, c));
                }
                for f in 0..4 {
                    lo[f] = vaddq_u16(lo[f], vmovl_u8(vget_low_u8(acc[f])));
                    hi[f] = vaddq_u16(hi[f], vmovl_u8(vget_high_u8(acc[f])));
                }
            }
            for f in 0..4 {
                vst1q_u16(tot[f].as_mut_ptr(), lo[f]);
                vst1q_u16(tot[f].as_mut_ptr().add(8), hi[f]);
            }
        }
        tot
    }

    /// AVX2 `vpshufb` lookup accumulator over 16 variant lanes processing 2 samples per step.
    /// Each `u8` lane accumulates at most `127 * 2 = 254 <= u8::MAX` before widening to `u16`.
    ///
    /// # Safety
    /// Caller must verify `avx2` support and that every index in `m` satisfies `16 * (s + 1) <= codes.len()`.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn dense_block_pop_avx2(codes: &[u8], m: &[u32]) -> [[u16; 16]; 4] {
        use core::arch::x86_64::*;
        let mut tot = [[0u16; 16]; 4];
        // SAFETY: caller verifies `avx2` support and `16 * (s + 1) <= codes.len()` for all `s` in `m`.
        unsafe {
            let t0 = _mm256_broadcastsi128_si256(_mm_loadu_si128(T_A0.as_ptr().cast::<__m128i>()));
            let t1 = _mm256_broadcastsi128_si256(_mm_loadu_si128(T_A1.as_ptr().cast::<__m128i>()));
            let t2 = _mm256_broadcastsi128_si256(_mm_loadu_si128(T_H0.as_ptr().cast::<__m128i>()));
            let t3 = _mm256_broadcastsi128_si256(_mm_loadu_si128(T_H1.as_ptr().cast::<__m128i>()));
            let zero = _mm256_setzero_si256();
            let base = codes.as_ptr();
            let mut lo = [_mm256_setzero_si256(); 4];
            let mut hi = [_mm256_setzero_si256(); 4];
            // 127 pairs = 254 samples per chunk => max per-128-bit-lane u8 sum is 127 * 2 = 254 <= 255.
            for chunk in m.chunks(254) {
                let mut acc = [_mm256_setzero_si256(); 4];
                let (pairs, rem) = chunk.as_chunks::<2>();
                for &[s0, s1] in pairs {
                    let c0 = _mm_loadu_si128(base.add(16 * s0 as usize).cast::<__m128i>());
                    let c1 = _mm_loadu_si128(base.add(16 * s1 as usize).cast::<__m128i>());
                    let c = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(c0), c1);
                    acc[0] = _mm256_add_epi8(acc[0], _mm256_shuffle_epi8(t0, c));
                    acc[1] = _mm256_add_epi8(acc[1], _mm256_shuffle_epi8(t1, c));
                    acc[2] = _mm256_add_epi8(acc[2], _mm256_shuffle_epi8(t2, c));
                    acc[3] = _mm256_add_epi8(acc[3], _mm256_shuffle_epi8(t3, c));
                }
                if let Some(&s0) = rem.first() {
                    let c0 = _mm_loadu_si128(base.add(16 * s0 as usize).cast::<__m128i>());
                    let c = _mm256_zextsi128_si256(c0);
                    let mask = _mm256_set_m128i(_mm_setzero_si128(), _mm_set1_epi8(-1));
                    acc[0] =
                        _mm256_add_epi8(acc[0], _mm256_and_si256(_mm256_shuffle_epi8(t0, c), mask));
                    acc[1] =
                        _mm256_add_epi8(acc[1], _mm256_and_si256(_mm256_shuffle_epi8(t1, c), mask));
                    acc[2] =
                        _mm256_add_epi8(acc[2], _mm256_and_si256(_mm256_shuffle_epi8(t2, c), mask));
                    acc[3] =
                        _mm256_add_epi8(acc[3], _mm256_and_si256(_mm256_shuffle_epi8(t3, c), mask));
                }
                for f in 0..4 {
                    lo[f] = _mm256_add_epi16(lo[f], _mm256_unpacklo_epi8(acc[f], zero));
                    hi[f] = _mm256_add_epi16(hi[f], _mm256_unpackhi_epi8(acc[f], zero));
                }
            }
            for f in 0..4 {
                let lo_sum = _mm_add_epi16(
                    _mm256_castsi256_si128(lo[f]),
                    _mm256_extracti128_si256::<1>(lo[f]),
                );
                let hi_sum = _mm_add_epi16(
                    _mm256_castsi256_si128(hi[f]),
                    _mm256_extracti128_si256::<1>(hi[f]),
                );
                _mm_storeu_si128(tot[f].as_mut_ptr().cast::<__m128i>(), lo_sum);
                _mm_storeu_si128(tot[f].as_mut_ptr().add(8).cast::<__m128i>(), hi_sum);
            }
        }
        tot
    }

    #[cfg(not(target_arch = "aarch64"))]
    pub(super) fn dense_block_pop(codes: &[u8], m: &[u32]) -> [[u16; 16]; 4] {
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx2") {
            // SAFETY: runtime-verified `avx2` support; callers validate member bounds.
            return unsafe { dense_block_pop_avx2(codes, m) };
        }
        let mut tot = [[0u16; 16]; 4];
        for &s in m {
            let b = 16 * s as usize;
            for l in 0..16 {
                let c = codes[b + l] as usize;
                tot[0][l] = tot[0][l].wrapping_add(T_A0[c] as u16);
                tot[1][l] = tot[1][l].wrapping_add(T_A1[c] as u16);
                tot[2][l] = tot[2][l].wrapping_add(T_H0[c] as u16);
                tot[3][l] = tot[3][l].wrapping_add(T_H1[c] as u16);
            }
        }
        tot
    }

    /// Sparse kernel: for each chunk of at most `CHUNK` members, sums `TAB32` values of the
    /// members read directly from `L` variant rows at once. Each member index is loaded once and
    /// shared by all `L` rows. Results are added into `tot[l][field]`.
    ///
    /// # Safety
    /// Every index in `members` must be `< n_samples`, and every pointer in `rows` must be valid
    /// for reads of `2 * n_samples` bytes.
    #[inline(always)]
    pub(super) unsafe fn sparse_block<const L: usize>(
        rows: &[*const u8; L],
        members: &[u32],
        tot: &mut [[u64; 4]; L],
    ) {
        for chunk in members.chunks(CHUNK) {
            let mut acc = [0u32; L];
            for &s in chunk {
                let off = (s as usize) * 2;
                for l in 0..L {
                    // SAFETY: caller guarantees `s < n_samples` and `rows[l]` is valid for reads
                    // of `2 * n_samples` bytes, so `off + 2 <= 2 * n_samples`.
                    let w = u16::from_le(unsafe {
                        core::ptr::read_unaligned(rows[l].add(off) as *const u16)
                    });
                    acc[l] = acc[l].wrapping_add(TAB32[w as usize]);
                }
            }
            for l in 0..L {
                let a = acc[l];
                tot[l][0] += (a & 0xFF) as u64;
                tot[l][1] += ((a >> 8) & 0xFF) as u64;
                tot[l][2] += ((a >> 16) & 0xFF) as u64;
                tot[l][3] += (a >> 24) as u64;
            }
        }
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn write_wc_row(
    n_alleles: usize,
    r: usize,
    rf: f64,
    ac: &[u64],
    an: &[u64],
    n_pop: &[f64],
    het_allele: &[u64],
    ac_total: &[u64],
    a_row: &mut [f64],
    b_row: &mut [f64],
    c_row: &mut [f64],
) {
    let n_total: f64 = n_pop.iter().sum();
    let n_bar = n_total / rf;
    let n_sq_sum: f64 = n_pop.iter().map(|&x| x * x).sum();
    let n_c = (n_total - (n_sq_sum / n_total)) / (rf - 1.0);
    let an_total: u64 = an.iter().sum();
    let n_bar_m1 = n_bar - 1.0;
    let inv_n_bar_m1 = 1.0 / n_bar_m1;
    let n_bar_over_n_c = n_bar / n_c;
    let n_bar_over_n_bar_m1 = n_bar / n_bar_m1;
    let s_sq_denom = n_bar * (rf - 1.0);

    for k in 0..n_alleles {
        let p_bar = if an_total > 0 {
            ac_total[k] as f64 / an_total as f64
        } else {
            f64::NAN
        };
        let mut s_sq_num = 0.0f64;
        for p_idx in 0..r {
            let p = if an[p_idx] > 0 {
                ac[p_idx * n_alleles + k] as f64 / an[p_idx] as f64
            } else {
                f64::NAN
            };
            let diff = p - p_bar;
            s_sq_num += n_pop[p_idx] * diff * diff;
        }
        let s_sq = s_sq_num / s_sq_denom;
        let h_bar = if n_total > 0.0 {
            het_allele[k] as f64 / n_total
        } else {
            f64::NAN
        };
        let p_term = p_bar * (1.0 - p_bar);
        let pop_term = (rf - 1.0) * s_sq / rf;
        a_row[k] = n_bar_over_n_c * (s_sq - inv_n_bar_m1 * (p_term - pop_term - (h_bar / 4.0)));
        b_row[k] = n_bar_over_n_bar_m1
            * (p_term - pop_term - (((2.0 * n_bar) - 1.0) * h_bar / (4.0 * n_bar)));
        c_row[k] = h_bar / 2.0;
    }
}

type WcFlat = (usize, Vec<f64>, Vec<f64>, Vec<f64>);

fn weir_cockerham_fst_flat(
    calls: &[i8],
    n_variants: usize,
    n_samples: usize,
    subpops: &[&[usize]],
    max_allele: usize,
) -> Result<WcFlat> {
    validate_shape(calls, n_variants, n_samples, 2)?;
    let r = subpops.len();
    if r < 2 {
        return Err("Weir-Cockerham FST requires at least two populations".into());
    }
    let mut seen = vec![false; n_samples];
    let mut pop_total = 0usize;
    for pop in subpops {
        if pop.is_empty() {
            return Err("empty subpopulation".into());
        }
        for &s in *pop {
            if s >= n_samples {
                return Err("sample index out of range".into());
            }
            if seen[s] {
                return Err("duplicate or overlapping sample in subpopulations".into());
            }
            seen[s] = true;
            pop_total += 1;
        }
    }
    let n_alleles = max_allele
        .checked_add(1)
        .ok_or("max_allele overflow in weir_cockerham_fst")?;
    let total = n_variants
        .checked_mul(n_alleles)
        .ok_or("output size overflow in weir_cockerham_fst")?;
    let rf = r as f64;
    let stride = n_samples * 2;
    let mut a_flat = vec![0.0f64; total];
    let mut b_flat = vec![0.0f64; total];
    let mut c_flat = vec![0.0f64; total];
    if n_variants == 0 {
        return Ok((n_alleles, a_flat, b_flat, c_flat));
    }

    if n_alleles == 2 {
        assert!(n_samples <= u32::MAX as usize);
        let mut members: Vec<u32> = Vec::with_capacity(pop_total);
        let mut bounds: Vec<usize> = Vec::with_capacity(r + 1);
        bounds.push(0);
        for pop in subpops {
            for &s in *pop {
                members.push(s as u32);
            }
            bounds.push(members.len());
        }
        let lo = members.iter().copied().min().unwrap_or(0) as usize;
        let hi = members.iter().copied().max().map_or(0, |m| m as usize + 1);
        let span = hi - lo;
        let use_dense = n_samples <= 32767 && pop_total * 100 >= span * fst_counts::DENSE_PCT;

        if use_dense {
            let block_stride = stride * 16;
            let eval_dense = |block: &[i8],
                              a_blk: &mut [f64],
                              b_blk: &mut [f64],
                              c_blk: &mut [f64],
                              codes: &mut [u8],
                              pop_tots: &mut [[[u16; 16]; 4]],
                              ac: &mut [u64],
                              an: &mut [u64],
                              n_pop: &mut [f64]| {
                let lanes = block.len() / stride;
                // Missing lanes reuse the last real row; their results are never written out.
                let rows: [&[i8]; 16] = core::array::from_fn(|l| {
                    let base = l.min(lanes - 1) * stride;
                    &block[base + 2 * lo..base + 2 * hi]
                });
                fst_counts::fill_codes(&rows, lo, span, codes);
                for p in 0..r {
                    let m = &members[bounds[p]..bounds[p + 1]];
                    pop_tots[p] = fst_counts::dense_block_pop(codes, m);
                }
                for l in 0..lanes {
                    let mut tot0 = 0u64;
                    let mut tot1 = 0u64;
                    let mut het0 = 0u64;
                    let mut het1 = 0u64;
                    for p in 0..r {
                        let a0 = pop_tots[p][0][l] as u64;
                        let a1 = pop_tots[p][1][l] as u64;
                        let h0 = pop_tots[p][2][l] as u64;
                        let h1 = pop_tots[p][3][l] as u64;
                        ac[p * 2] = a0;
                        ac[p * 2 + 1] = a1;
                        tot0 += a0;
                        tot1 += a1;
                        het0 += h0;
                        het1 += h1;
                        let an_p = a0 + a1;
                        an[p] = an_p;
                        n_pop[p] = an_p as f64 * 0.5;
                    }
                    let off = l * 2;
                    write_wc_row(
                        2,
                        r,
                        rf,
                        ac,
                        an,
                        n_pop,
                        &[het0, het1],
                        &[tot0, tot1],
                        &mut a_blk[off..off + 2],
                        &mut b_blk[off..off + 2],
                        &mut c_blk[off..off + 2],
                    );
                }
            };

            #[cfg(feature = "parallel")]
            if n_variants >= 256 {
                use rayon::prelude::*;
                calls
                    .par_chunks(block_stride)
                    .zip(a_flat.par_chunks_mut(32))
                    .zip(b_flat.par_chunks_mut(32))
                    .zip(c_flat.par_chunks_mut(32))
                    .for_each_init(
                        || {
                            (
                                vec![0u8; 16 * n_samples],
                                vec![[[0u16; 16]; 4]; r],
                                vec![0u64; r * 2],
                                vec![0u64; r],
                                vec![0.0f64; r],
                            )
                        },
                        |(codes, pop_tots, ac, an, n_pop), (((blk, a_blk), b_blk), c_blk)| {
                            eval_dense(blk, a_blk, b_blk, c_blk, codes, pop_tots, ac, an, n_pop);
                        },
                    );
                return Ok((n_alleles, a_flat, b_flat, c_flat));
            }

            let mut codes = vec![0u8; 16 * n_samples];
            let mut pop_tots = vec![[[0u16; 16]; 4]; r];
            let mut ac = vec![0u64; r * 2];
            let mut an = vec![0u64; r];
            let mut n_pop = vec![0.0f64; r];
            for (((blk, a_blk), b_blk), c_blk) in calls
                .chunks(block_stride)
                .zip(a_flat.chunks_mut(32))
                .zip(b_flat.chunks_mut(32))
                .zip(c_flat.chunks_mut(32))
            {
                eval_dense(
                    blk,
                    a_blk,
                    b_blk,
                    c_blk,
                    &mut codes,
                    &mut pop_tots,
                    &mut ac,
                    &mut an,
                    &mut n_pop,
                );
            }
        } else {
            const L: usize = fst_counts::SP_LANES;
            let block_stride = stride * L;
            let eval_sparse = |block: &[i8],
                               a_blk: &mut [f64],
                               b_blk: &mut [f64],
                               c_blk: &mut [f64],
                               pop_tots: &mut [[[u64; 4]; L]],
                               ac: &mut [u64],
                               an: &mut [u64],
                               n_pop: &mut [f64]| {
                let lanes = block.len() / stride;
                let base = block.as_ptr() as *const u8;
                // Missing lanes reuse the last real row; their results are never written out.
                let mut rows = [base; L];
                for (l, row_ptr) in rows.iter_mut().enumerate() {
                    let v = l.min(lanes - 1);
                    // SAFETY: `v < lanes` and `block.len() == lanes * stride`, so `v * stride` is
                    // in bounds and addresses `2 * n_samples` readable bytes.
                    *row_ptr = unsafe { base.add(v * stride) };
                }
                for p in 0..r {
                    let m = &members[bounds[p]..bounds[p + 1]];
                    pop_tots[p] = [[0u64; 4]; L];
                    // SAFETY: `members` were validated `< n_samples`, and every pointer in `rows`
                    // addresses `2 * n_samples` readable bytes.
                    unsafe { fst_counts::sparse_block::<L>(&rows, m, &mut pop_tots[p]) };
                }
                for l in 0..lanes {
                    let mut tot0 = 0u64;
                    let mut tot1 = 0u64;
                    let mut het0 = 0u64;
                    let mut het1 = 0u64;
                    for (p, pt) in pop_tots.iter().enumerate().take(r) {
                        let t = pt[l];
                        ac[p * 2] = t[0];
                        ac[p * 2 + 1] = t[1];
                        tot0 += t[0];
                        tot1 += t[1];
                        het0 += t[2];
                        het1 += t[3];
                        let an_p = t[0] + t[1];
                        an[p] = an_p;
                        n_pop[p] = an_p as f64 * 0.5;
                    }
                    let off = l * 2;
                    write_wc_row(
                        2,
                        r,
                        rf,
                        ac,
                        an,
                        n_pop,
                        &[het0, het1],
                        &[tot0, tot1],
                        &mut a_blk[off..off + 2],
                        &mut b_blk[off..off + 2],
                        &mut c_blk[off..off + 2],
                    );
                }
            };

            #[cfg(feature = "parallel")]
            if n_variants >= 256 {
                use rayon::prelude::*;
                calls
                    .par_chunks(block_stride)
                    .zip(a_flat.par_chunks_mut(L * 2))
                    .zip(b_flat.par_chunks_mut(L * 2))
                    .zip(c_flat.par_chunks_mut(L * 2))
                    .for_each_init(
                        || {
                            (
                                vec![[[0u64; 4]; L]; r],
                                vec![0u64; r * 2],
                                vec![0u64; r],
                                vec![0.0f64; r],
                            )
                        },
                        |(pop_tots, ac, an, n_pop), (((blk, a_blk), b_blk), c_blk)| {
                            eval_sparse(blk, a_blk, b_blk, c_blk, pop_tots, ac, an, n_pop);
                        },
                    );
                return Ok((n_alleles, a_flat, b_flat, c_flat));
            }

            let mut pop_tots = vec![[[0u64; 4]; L]; r];
            let mut ac = vec![0u64; r * 2];
            let mut an = vec![0u64; r];
            let mut n_pop = vec![0.0f64; r];
            for (((blk, a_blk), b_blk), c_blk) in calls
                .chunks(block_stride)
                .zip(a_flat.chunks_mut(L * 2))
                .zip(b_flat.chunks_mut(L * 2))
                .zip(c_flat.chunks_mut(L * 2))
            {
                eval_sparse(
                    blk,
                    a_blk,
                    b_blk,
                    c_blk,
                    &mut pop_tots,
                    &mut ac,
                    &mut an,
                    &mut n_pop,
                );
            }
        }
        return Ok((n_alleles, a_flat, b_flat, c_flat));
    }

    let eval_row = |row: &[i8],
                    ac: &mut [u64],
                    an: &mut [u64],
                    n_pop: &mut [f64],
                    het_allele: &mut [u64],
                    ac_total: &mut [u64],
                    a_row: &mut [f64],
                    b_row: &mut [f64],
                    c_row: &mut [f64]| {
        ac.fill(0);
        an.fill(0);
        het_allele.fill(0);
        ac_total.fill(0);
        for (p_idx, pop) in subpops.iter().enumerate() {
            let ac_row = &mut ac[p_idx * n_alleles..(p_idx + 1) * n_alleles];
            for &s in *pop {
                let idx = s * 2;
                let g0 = row[idx];
                let g1 = row[idx + 1];
                if g0 >= 0 && (g0 as usize) < n_alleles {
                    ac_row[g0 as usize] += 1;
                    ac_total[g0 as usize] += 1;
                    an[p_idx] += 1;
                }
                if g1 >= 0 && (g1 as usize) < n_alleles {
                    ac_row[g1 as usize] += 1;
                    ac_total[g1 as usize] += 1;
                    an[p_idx] += 1;
                }
                if g0 >= 0 && g1 >= 0 && g0 != g1 {
                    if (g0 as usize) < n_alleles {
                        het_allele[g0 as usize] += 1;
                    }
                    if (g1 as usize) < n_alleles {
                        het_allele[g1 as usize] += 1;
                    }
                }
            }
            n_pop[p_idx] = an[p_idx] as f64 * 0.5;
        }
        write_wc_row(
            n_alleles, r, rf, ac, an, n_pop, het_allele, ac_total, a_row, b_row, c_row,
        );
    };

    let run_serial = |a_out: &mut [f64], b_out: &mut [f64], c_out: &mut [f64]| {
        let mut ac = vec![0u64; r * n_alleles];
        let mut an = vec![0u64; r];
        let mut n_pop = vec![0.0f64; r];
        let mut het_allele = vec![0u64; n_alleles];
        let mut ac_total = vec![0u64; n_alleles];
        for (((row, a_row), b_row), c_row) in calls
            .chunks_exact(stride)
            .zip(a_out.chunks_exact_mut(n_alleles))
            .zip(b_out.chunks_exact_mut(n_alleles))
            .zip(c_out.chunks_exact_mut(n_alleles))
        {
            eval_row(
                row,
                &mut ac,
                &mut an,
                &mut n_pop,
                &mut het_allele,
                &mut ac_total,
                a_row,
                b_row,
                c_row,
            );
        }
    };

    #[cfg(feature = "parallel")]
    if n_variants >= 256 {
        use rayon::prelude::*;
        calls
            .par_chunks_exact(stride)
            .zip(a_flat.par_chunks_exact_mut(n_alleles))
            .zip(b_flat.par_chunks_exact_mut(n_alleles))
            .zip(c_flat.par_chunks_exact_mut(n_alleles))
            .for_each_init(
                || {
                    (
                        vec![0u64; r * n_alleles],
                        vec![0u64; r],
                        vec![0.0f64; r],
                        vec![0u64; n_alleles],
                        vec![0u64; n_alleles],
                    )
                },
                |(ac, an, n_pop, het_allele, ac_total), (((row, a_row), b_row), c_row)| {
                    eval_row(
                        row, ac, an, n_pop, het_allele, ac_total, a_row, b_row, c_row,
                    );
                },
            );
    } else {
        run_serial(&mut a_flat, &mut b_flat, &mut c_flat);
    }
    #[cfg(not(feature = "parallel"))]
    run_serial(&mut a_flat, &mut b_flat, &mut c_flat);

    Ok((n_alleles, a_flat, b_flat, c_flat))
}

/// Diploid Weir & Cockerham (1984) FST variance components matching
/// `scikit-allel.weir_cockerham_fst`.
///
/// `calls` has shape `(n_variants, n_samples, 2)` in row-major order.
pub fn weir_cockerham_fst(
    calls: &[i8],
    n_variants: usize,
    n_samples: usize,
    subpops: &[&[usize]],
    max_allele: usize,
) -> Result<WeirCockerham> {
    let (n_alleles, a_flat, b_flat, c_flat) =
        weir_cockerham_fst_flat(calls, n_variants, n_samples, subpops, max_allele)?;
    let a_out = a_flat
        .chunks_exact(n_alleles)
        .map(|row| row.to_vec())
        .collect();
    let b_out = b_flat
        .chunks_exact(n_alleles)
        .map(|row| row.to_vec())
        .collect();
    let c_out = c_flat
        .chunks_exact(n_alleles)
        .map(|row| row.to_vec())
        .collect();
    Ok(WeirCockerham {
        a: a_out,
        b: b_out,
        c: c_out,
    })
}

/// Physical-coordinate windowed Weir & Cockerham (1984) FST (`sum(a) / sum(a + b + c)`),
/// matching `scikit-allel.windowed_weir_cockerham_fst`.
/// Returns `(win_start, win_end, fst)` for each non-overlapping window.
#[allow(clippy::too_many_arguments)]
pub fn windowed_weir_cockerham_fst(
    calls: &[i8],
    n_variants: usize,
    n_samples: usize,
    subpops: &[&[usize]],
    max_allele: usize,
    positions: &[u64],
    start: u64,
    end: u64,
    width: u64,
) -> Result<Vec<(u64, u64, f64)>> {
    if positions.len() != n_variants || start == 0 || end < start || width == 0 {
        return Err("invalid windowed_weir_cockerham_fst arguments".into());
    }
    if positions.windows(2).any(|w| w[1] < w[0]) {
        return Err("positions must be sorted ascending".into());
    }
    let (n_alleles, a_flat, b_flat, c_flat) =
        weir_cockerham_fst_flat(calls, n_variants, n_samples, subpops, max_allele)?;
    let mut out = Vec::new();
    let mut w_start = start;
    let mut lo = positions.partition_point(|&p| p < start);
    while w_start <= end {
        let w_end = w_start.saturating_add(width - 1).min(end);
        let hi = lo + positions[lo..].partition_point(|&p| p <= w_end);
        let mut num = 0.0f64;
        let mut den = 0.0f64;
        for site in lo..hi {
            let off = site * n_alleles;
            for ((&a, &b), &c) in a_flat[off..off + n_alleles]
                .iter()
                .zip(&b_flat[off..off + n_alleles])
                .zip(&c_flat[off..off + n_alleles])
            {
                let s = a + b + c;
                if a.is_finite() && s.is_finite() {
                    num += a;
                    den += s;
                }
            }
        }
        let fst = if den == 0.0 { f64::NAN } else { num / den };
        out.push((w_start, w_end, fst));
        lo = hi;
        if w_end == end {
            break;
        }
        w_start = w_end + 1;
    }
    Ok(out)
}

/// Expected heterozygosity per variant under Hardy-Weinberg equilibrium
/// (`1 - sum_k p_k^ploidy`), matching `scikit-allel.expected_heterozygosity`.
///
/// Uses interleaved NEON `vld4q_f64` loads for ploidies `1, 2, 3, 4, 6` on `aarch64`
/// (discovered with `ideavolve`, task `genotype_expected_het`, 4.53x holdout).
pub fn expected_heterozygosity(af: &[[f64; 4]], ploidy: u32) -> Vec<f64> {
    let p = ploidy as i32;
    let len = af.len();
    let mut out = Vec::<f64>::with_capacity(len);

    #[inline(always)]
    fn scalar_row(row: &[f64; 4], p: i32) -> f64 {
        let sum = (((0.0 + row[0]) + row[1]) + row[2]) + row[3];
        if !sum.is_finite() || sum < 1.0 - 1e-12 {
            f64::NAN
        } else {
            let q = (((0.0 + row[0].powi(p)) + row[1].powi(p)) + row[2].powi(p)) + row[3].powi(p);
            1.0 - q
        }
    }

    #[cfg(target_arch = "aarch64")]
    {
        use core::arch::aarch64::*;
        macro_rules! run_neon {
            ($power:expr) => {{
                let src = af.as_ptr().cast::<f64>();
                let dst = out.as_mut_ptr();
                let pairs = len / 2;
                macro_rules! process_pair {
                    ($i:expr) => {{
                        let i = $i;
                        // SAFETY: `i < pairs = len / 2` guarantees 8 `f64` elements read
                        // and 2 `f64` elements written strictly in bounds.
                        unsafe {
                            let loaded = vld4q_f64(src.add(i * 8));
                            let (a, b, c, d) = (loaded.0, loaded.1, loaded.2, loaded.3);
                            let sum = vaddq_f64(
                                vaddq_f64(vaddq_f64(vaddq_f64(vdupq_n_f64(0.0), a), b), c),
                                d,
                            );
                            let q = vaddq_f64(
                                vaddq_f64(
                                    vaddq_f64(
                                        vaddq_f64(vdupq_n_f64(0.0), ($power)(a)),
                                        ($power)(b),
                                    ),
                                    ($power)(c),
                                ),
                                ($power)(d),
                            );
                            let (s0, s1) = (vgetq_lane_f64(sum, 0), vgetq_lane_f64(sum, 1));
                            let (q0, q1) = (vgetq_lane_f64(q, 0), vgetq_lane_f64(q, 1));
                            dst.add(i * 2)
                                .write(if !s0.is_finite() || s0 < 1.0 - 1e-12 {
                                    f64::NAN
                                } else {
                                    1.0 - q0
                                });
                            dst.add(i * 2 + 1)
                                .write(if !s1.is_finite() || s1 < 1.0 - 1e-12 {
                                    f64::NAN
                                } else {
                                    1.0 - q1
                                });
                        }
                    }};
                }
                let bulk_pairs = pairs & !3;
                let mut i = 0usize;
                while i < bulk_pairs {
                    process_pair!(i);
                    process_pair!(i + 1);
                    process_pair!(i + 2);
                    process_pair!(i + 3);
                    i += 4;
                }
                while i < pairs {
                    process_pair!(i);
                    i += 1;
                }
                if len % 2 != 0 {
                    // SAFETY: `len - 1 < out.capacity()`.
                    unsafe {
                        dst.add(len - 1).write(scalar_row(&af[len - 1], p));
                    }
                }
            }};
        }
        match p {
            1 => run_neon!(|x| x),
            2 => run_neon!(|x| vmulq_f64(x, x)),
            3 => run_neon!(|x| vmulq_f64(vmulq_f64(x, x), x)),
            4 => run_neon!(|x| {
                let x2 = vmulq_f64(x, x);
                vmulq_f64(x2, x2)
            }),
            6 => run_neon!(|x| {
                let x2 = vmulq_f64(x, x);
                vmulq_f64(vmulq_f64(x2, x2), x2)
            }),
            _ => {
                for (i, row) in af.iter().enumerate() {
                    // SAFETY: `i < len == out.capacity()`.
                    unsafe { out.as_mut_ptr().add(i).write(scalar_row(row, p)) };
                }
            }
        }
    }

    #[cfg(not(target_arch = "aarch64"))]
    {
        for (i, row) in af.iter().enumerate() {
            // SAFETY: `i < len == out.capacity()`.
            unsafe { out.as_mut_ptr().add(i).write(scalar_row(row, p)) };
        }
    }

    // SAFETY: all `len` elements are initialized above.
    unsafe { out.set_len(len) };
    out
}

/// Per-variant inbreeding coefficient `F = 1 - Ho / He`, matching
/// `scikit-allel.inbreeding_coefficient`.
pub fn inbreeding_coefficient(
    calls: &[i8],
    n_variants: usize,
    n_samples: usize,
    ploidy: usize,
) -> Result<Vec<f64>> {
    validate_shape(calls, n_variants, n_samples, ploidy)?;
    if n_samples == 0 {
        return Ok(vec![f64::NAN; n_variants]);
    }
    let stride = n_samples * ploidy;
    let p_i32 = ploidy as i32;
    let row_fn = |row: &[i8]| -> Result<f64> {
        // Fast single-pass biallelic diploid path (16-byte SIMD lane accumulation).
        if ploidy == 2 {
            let (chunks, tail) = row.as_chunks::<16>();
            let mut inv = [0u8; 16];
            let mut alt = 0u64;
            let mut het = 0u64;
            for batch in chunks.chunks(255) {
                let mut l_alt = [0u8; 16];
                let mut l_het = [0u8; 8];
                for blk in batch {
                    for k in 0..8 {
                        let a = blk[2 * k] as u8;
                        let b = blk[2 * k + 1] as u8;
                        inv[2 * k] |= a;
                        inv[2 * k + 1] |= b;
                        l_alt[2 * k] = l_alt[2 * k].wrapping_add(a);
                        l_alt[2 * k + 1] = l_alt[2 * k + 1].wrapping_add(b);
                        l_het[k] = l_het[k].wrapping_add(a ^ b);
                    }
                }
                for x in l_alt {
                    alt += u64::from(x);
                }
                for x in l_het {
                    het += u64::from(x);
                }
            }
            let mut check = 0u8;
            for x in inv {
                check |= x;
            }
            for &[a_i, b_i] in tail.as_chunks::<2>().0 {
                let a = a_i as u8;
                let b = b_i as u8;
                check |= a | b;
                alt += u64::from(a) + u64::from(b);
                het += u64::from(a ^ b);
            }
            if check <= 1 {
                let n = n_samples as f64;
                let total = (n_samples * 2) as f64;
                let p1 = alt as f64 / total;
                let p0 = 1.0 - p1;
                let he = 1.0 - (p0 * p0 + p1 * p1);
                if he > 0.0 {
                    let ho = het as f64 / n;
                    return Ok(1.0 - ho / he);
                }
                return Ok(f64::NAN);
            }
        }
        // General fallback: validates calls (matching `observed_heterozygosity`) and handles
        // missing, padded, multiallelic, and polyploid genotypes.
        // Allele frequencies (`he`) include nonnegative alleles from incomplete calls to match
        // `Counts::add` semantics; `ho` counts complete calls only.
        let mut het = 0u64;
        let mut called = 0u64;
        let mut counts = [0u64; 4];
        let mut total = 0u64;
        let mut extra = false;
        for call in row.chunks_exact(ploidy) {
            if let Some(is_het) = classify_call(call)? {
                called += 1;
                het += u64::from(is_het);
            }
            if !extra {
                for &a in call {
                    if (0..4).contains(&a) {
                        counts[a as usize] += 1;
                        total += 1;
                    } else if a >= 4 {
                        extra = true;
                    }
                }
            }
        }
        let ho = if called > 0 {
            het as f64 / called as f64
        } else {
            f64::NAN
        };
        if total == 0 && !extra {
            return Ok(f64::NAN);
        }
        let he = if !extra {
            let inv = 1.0 / (total as f64);
            1.0 - counts
                .iter()
                .filter(|&&c| c > 0)
                .map(|&c| ((c as f64) * inv).powi(p_i32))
                .sum::<f64>()
        } else {
            let mut map = std::collections::HashMap::<i8, u64>::new();
            let mut tot = 0u64;
            for &a in row {
                if a >= 0 {
                    *map.entry(a).or_insert(0) += 1;
                    tot += 1;
                }
            }
            if tot == 0 {
                return Ok(f64::NAN);
            }
            let inv = 1.0 / (tot as f64);
            1.0 - map
                .values()
                .map(|&c| ((c as f64) * inv).powi(p_i32))
                .sum::<f64>()
        };
        Ok(if he > 0.0 { 1.0 - (ho / he) } else { f64::NAN })
    };
    #[cfg(feature = "parallel")]
    if n_variants >= 256 {
        use rayon::prelude::*;
        return calls.par_chunks_exact(stride).map(row_fn).collect();
    }
    calls.chunks_exact(stride).map(row_fn).collect()
}

/// Exact diploid biallelic Hardy-Weinberg Equilibrium p-value (Wigginton, Cutler & Abecasis 2005).
/// Returns `1.0` when all individuals are monomorphic or total sample count is zero.
pub fn hwe_exact_test(obs_hets: u64, obs_hom1: u64, obs_hom2: u64) -> f64 {
    let (obs_homr, obs_homc) = if obs_hom1 > obs_hom2 {
        (obs_hom2, obs_hom1)
    } else {
        (obs_hom1, obs_hom2)
    };
    let rare_copies = 2 * obs_homr + obs_hets;
    let genotypes = obs_hets + obs_homc + obs_homr;
    if genotypes == 0 || rare_copies == 0 || rare_copies == 2 * genotypes {
        return 1.0;
    }
    let mut probs = vec![0.0f64; (rare_copies + 1) as usize];
    // Midpoint with same parity as rare_copies
    let mut mid = ((rare_copies as f64 * (2 * genotypes - rare_copies) as f64)
        / (2 * genotypes) as f64) as u64;
    if (mid & 1) != (rare_copies & 1) {
        mid += 1;
    }
    let mut curr_hets = mid;
    let mut curr_homr = (rare_copies - mid) / 2;
    let mut curr_homc = genotypes - curr_hets - curr_homr;
    probs[mid as usize] = 1.0;
    let mut sum = 1.0f64;

    // Walk down from midpoint
    while curr_hets >= 2 {
        let p = probs[curr_hets as usize] * (curr_hets * (curr_hets - 1)) as f64
            / (4 * (curr_homr + 1) * (curr_homc + 1)) as f64;
        probs[(curr_hets - 2) as usize] = p;
        sum += p;
        curr_hets -= 2;
        curr_homr += 1;
        curr_homc += 1;
    }

    // Walk up from midpoint
    curr_hets = mid;
    curr_homr = (rare_copies - mid) / 2;
    curr_homc = genotypes - curr_hets - curr_homr;
    while curr_hets + 2 <= rare_copies {
        let p = probs[curr_hets as usize] * (4 * curr_homr * curr_homc) as f64
            / ((curr_hets + 2) * (curr_hets + 1)) as f64;
        probs[(curr_hets + 2) as usize] = p;
        sum += p;
        curr_hets += 2;
        curr_homr -= 1;
        curr_homc -= 1;
    }

    let target = probs[obs_hets as usize] * (1.0 + 1e-10);
    let p_sum: f64 = probs.iter().filter(|&&p| p <= target).sum();
    (p_sum / sum).min(1.0)
}
