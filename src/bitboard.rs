//! Shared 64-SNP interleaved diploid bitboard (`[hom0, het, hom2]`).
//!
//! Used by both `distance::king_kinship` and `ibis::find_ibd` so pair scans
//! read a single sequential memory stream per sample.
//!
//! NEON strip packing adapted from `ideavolve` (`pack_bitboards-haiku-1.rs`).
use crate::Result;

const S_STRIP: usize = 64;

#[cfg(target_arch = "aarch64")]
const NSG: usize = S_STRIP / 16;

/// Lookup table for vector code of one dosage byte `x`:
/// bit 7 = P (`x > 0`), bit 0 = Q (`x < 2`).
/// `0 -> 0x01`, `1 -> 0x81`, `2 -> 0x80`; `3..=15` and `>= 16` (including negatives) -> `0`.
#[cfg(target_arch = "aarch64")]
static CODE_TAB: [u8; 16] = [0x01, 0x81, 0x80, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];

/// Transposes eight 16-lane byte vectors (lane = sample, byte = variant group)
/// into eight vectors of two `u64` words each.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn transpose8(v: [core::arch::aarch64::uint8x16_t; 8]) -> [core::arch::aarch64::uint8x16_t; 8] {
    use core::arch::aarch64::*;
    // SAFETY: register-only NEON operations; no memory accesses.
    unsafe {
        let a0 = vzip1q_u8(v[0], v[1]);
        let a1 = vzip2q_u8(v[0], v[1]);
        let b0 = vzip1q_u8(v[2], v[3]);
        let b1 = vzip2q_u8(v[2], v[3]);
        let c0 = vzip1q_u8(v[4], v[5]);
        let c1 = vzip2q_u8(v[4], v[5]);
        let d0 = vzip1q_u8(v[6], v[7]);
        let d1 = vzip2q_u8(v[6], v[7]);

        let ab00 = vzip1q_u16(vreinterpretq_u16_u8(a0), vreinterpretq_u16_u8(b0));
        let ab01 = vzip2q_u16(vreinterpretq_u16_u8(a0), vreinterpretq_u16_u8(b0));
        let ab10 = vzip1q_u16(vreinterpretq_u16_u8(a1), vreinterpretq_u16_u8(b1));
        let ab11 = vzip2q_u16(vreinterpretq_u16_u8(a1), vreinterpretq_u16_u8(b1));
        let cd00 = vzip1q_u16(vreinterpretq_u16_u8(c0), vreinterpretq_u16_u8(d0));
        let cd01 = vzip2q_u16(vreinterpretq_u16_u8(c0), vreinterpretq_u16_u8(d0));
        let cd10 = vzip1q_u16(vreinterpretq_u16_u8(c1), vreinterpretq_u16_u8(d1));
        let cd11 = vzip2q_u16(vreinterpretq_u16_u8(c1), vreinterpretq_u16_u8(d1));

        let r = |x: uint16x8_t, y: uint16x8_t| -> [uint8x16_t; 2] {
            let x = vreinterpretq_u32_u16(x);
            let y = vreinterpretq_u32_u16(y);
            [
                vreinterpretq_u8_u32(vzip1q_u32(x, y)),
                vreinterpretq_u8_u32(vzip2q_u32(x, y)),
            ]
        };
        let p00 = r(ab00, cd00);
        let p01 = r(ab01, cd01);
        let p10 = r(ab10, cd10);
        let p11 = r(ab11, cd11);
        [
            p00[0], p00[1], p01[0], p01[1], p10[0], p10[1], p11[0], p11[1],
        ]
    }
}

/// Encodes one 64-variant block for a 16-sample window starting at `base`.
///
/// # Safety
/// Caller must ensure `base + 16 <= n_samples`, `p` points to at least `n_variants * n_samples`
/// readable `i8` elements, and when `CHECK == false`, `v0 + 64 <= n_variants`.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn planes64<const CHECK: bool>(
    p: *const i8,
    n_samples: usize,
    base: usize,
    v0: usize,
    n_variants: usize,
) -> (
    core::arch::aarch64::int8x16_t,
    [core::arch::aarch64::uint8x16_t; 8],
    [core::arch::aarch64::uint8x16_t; 8],
) {
    use core::arch::aarch64::*;
    // SAFETY: preconditions guarantee every load stays within `p[..n_variants * n_samples]`.
    unsafe {
        let zs = vdupq_n_s8(0);
        let zu = vdupq_n_u8(0);
        let tab = vld1q_u8(CODE_TAB.as_ptr());
        let mut mx = zs;
        let mut pp = [zu; 8];
        let mut pq = [zu; 8];
        for g in 0..8 {
            let mut codes = [zu; 8];
            let mut gm = zs;
            for (j, slot) in codes.iter_mut().enumerate() {
                let v = v0 + g * 8 + j;
                if CHECK && v >= n_variants {
                    *slot = zu;
                } else {
                    let row = vld1q_s8(p.add(v * n_samples + base));
                    gm = vmaxq_s8(gm, row);
                    *slot = vqtbl1q_u8(tab, vreinterpretq_u8_s8(row));
                }
            }
            let mut ap = zu;
            for &code in &codes {
                ap = vsriq_n_u8::<1>(code, ap);
            }
            let mut aq = zu;
            for j in (0..8).rev() {
                aq = vsliq_n_u8::<1>(codes[j], aq);
            }
            pp[g] = ap;
            pq[g] = aq;
            mx = vmaxq_s8(mx, gm);
        }
        (mx, pp, pq)
    }
}

#[cfg(target_arch = "aarch64")]
fn pack_strip_neon(
    dosages: &[i8],
    n_variants: usize,
    n_samples: usize,
    n_blocks: usize,
    s0: usize,
    out: &mut [[u64; 3]],
    caller: &str,
) -> Result<()> {
    use core::arch::aarch64::*;

    let slen = (n_samples - s0).min(S_STRIP);
    let nsg = slen.div_ceil(16);

    let mut base = [0usize; NSG];
    let mut off = [0usize; NSG];
    let mut len = [0usize; NSG];
    let mut lm = [[0u8; 16]; NSG];
    for sg in 0..nsg {
        let sg_s0 = s0 + 16 * sg;
        let l = (slen - 16 * sg).min(16);
        let bs = sg_s0.min(n_samples - 16);
        base[sg] = bs;
        off[sg] = sg_s0 - bs;
        len[sg] = l;
        for x in &mut lm[sg][off[sg]..off[sg] + l] {
            *x = 0xFF;
        }
    }

    let p = dosages.as_ptr();
    let optr = out.as_mut_ptr() as *mut u64;
    let mut t0 = [0u64; 16];
    let mut t1 = [0u64; 16];
    let mut t2 = [0u64; 16];

    // SAFETY: `n_samples >= 16` ensures `bs + 16 <= n_samples`; `out.len() >= slen * n_blocks`
    // ensures all destination writes stay inside `out`; NEON is baseline on aarch64.
    let ok = unsafe {
        let mut badv = vdupq_n_s8(0);
        for b in 0..n_blocks {
            let v0 = b * 64;
            let full_block = v0 + 64 <= n_variants;
            for sg in 0..nsg {
                let bs = base[sg];
                let (mx, pp, pq) = if full_block {
                    planes64::<false>(p, n_samples, bs, v0, n_variants)
                } else {
                    planes64::<true>(p, n_samples, bs, v0, n_variants)
                };
                let full = off[sg] == 0 && len[sg] == 16;
                let mx = if full {
                    mx
                } else {
                    let m = vreinterpretq_s8_u8(vld1q_u8(lm[sg].as_ptr()));
                    vandq_s8(mx, m)
                };
                badv = vmaxq_s8(badv, mx);

                let ta = transpose8(pp);
                let tb = transpose8(pq);
                let s_base = 16 * sg;
                if full {
                    for i in 0..8 {
                        let a = ta[i];
                        let bb = tb[i];
                        let h0 = vreinterpretq_u64_u8(vbicq_u8(bb, a));
                        let he = vreinterpretq_u64_u8(vandq_u8(a, bb));
                        let h2 = vreinterpretq_u64_u8(vbicq_u8(a, bb));
                        let d0 = optr.add(((s_base + 2 * i) * n_blocks + b) * 3);
                        let d1 = optr.add(((s_base + 2 * i + 1) * n_blocks + b) * 3);
                        vst1q_u64(d0, vcombine_u64(vget_low_u64(h0), vget_low_u64(he)));
                        vst1_u64(d0.add(2), vget_low_u64(h2));
                        vst1q_u64(d1, vcombine_u64(vget_high_u64(h0), vget_high_u64(he)));
                        vst1_u64(d1.add(2), vget_high_u64(h2));
                    }
                } else {
                    for i in 0..8 {
                        let a = ta[i];
                        let bb = tb[i];
                        let h0 = vreinterpretq_u64_u8(vbicq_u8(bb, a));
                        let he = vreinterpretq_u64_u8(vandq_u8(a, bb));
                        let h2 = vreinterpretq_u64_u8(vbicq_u8(a, bb));
                        vst1q_u64(t0.as_mut_ptr().add(2 * i), h0);
                        vst1q_u64(t1.as_mut_ptr().add(2 * i), he);
                        vst1q_u64(t2.as_mut_ptr().add(2 * i), h2);
                    }
                    for k in 0..len[sg] {
                        let l = off[sg] + k;
                        let d = optr.add(((s_base + k) * n_blocks + b) * 3);
                        *d = t0[l];
                        *d.add(1) = t1[l];
                        *d.add(2) = t2[l];
                    }
                }
            }
        }
        let bad = vcgtq_s8(badv, vdupq_n_s8(2));
        vmaxvq_u8(bad) == 0
    };
    if !ok {
        return Err(format!("{caller} expects diploid dosages in 0, 1, 2, or <0").into());
    }
    Ok(())
}

/// Portable scalar strip packer.
///
/// Maps `0, 1, 2` directly to slots `0, 1, 2` and any negative value (`< 0`) to missing
/// (multiplied by `0`), while rejecting any positive value `> 2`.
fn pack_strip_scalar(
    dosages: &[i8],
    n_variants: usize,
    n_samples: usize,
    n_blocks: usize,
    s0: usize,
    slice: &mut [[u64; 3]],
    caller: &str,
) -> Result<()> {
    let slen = (n_samples - s0).min(S_STRIP);
    let mut acc = [[0u64; 4]; S_STRIP];
    for b in 0..n_blocks {
        let v0 = b * 64;
        let v1 = (v0 + 64).min(n_variants);
        for slot in &mut acc[..slen] {
            *slot = [0; 4];
        }
        let mut invalid = 0u8;
        for v in v0..v1 {
            let bit = 1u64 << (v - v0);
            let row = &dosages[v * n_samples + s0..v * n_samples + s0 + slen];
            for (k, &g) in row.iter().enumerate() {
                let gu = g as u8;
                invalid |= u8::from(g > 2);
                acc[k][(gu & 3) as usize] |= bit * u64::from(gu <= 2);
            }
        }
        if invalid != 0 {
            return Err(format!("{caller} expects diploid dosages in 0, 1, 2, or <0").into());
        }
        for (k, a) in acc[..slen].iter().enumerate() {
            slice[k * n_blocks + b] = [a[0], a[1], a[2]];
        }
    }
    Ok(())
}

/// AVX2 strip packer using `_mm_shuffle_epi8` + 8×16 byte transpose.
///
/// # Safety
/// Caller must verify `avx2` support; `n_samples >= 16`; `out.len() >= slen * n_blocks`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn pack_strip_avx2(
    dosages: &[i8],
    n_variants: usize,
    n_samples: usize,
    n_blocks: usize,
    s0: usize,
    out: &mut [[u64; 3]],
    caller: &str,
) -> Result<()> {
    use core::arch::x86_64::*;

    #[target_feature(enable = "avx2")]
    unsafe fn transpose8_x86(mut v: [__m128i; 8]) -> [__m128i; 8] {
        let a0 = _mm_unpacklo_epi8(v[0], v[1]);
        let a1 = _mm_unpackhi_epi8(v[0], v[1]);
        let b0 = _mm_unpacklo_epi8(v[2], v[3]);
        let b1 = _mm_unpackhi_epi8(v[2], v[3]);
        let c0 = _mm_unpacklo_epi8(v[4], v[5]);
        let c1 = _mm_unpackhi_epi8(v[4], v[5]);
        let d0 = _mm_unpacklo_epi8(v[6], v[7]);
        let d1 = _mm_unpackhi_epi8(v[6], v[7]);

        let ab00 = _mm_unpacklo_epi16(a0, b0);
        let ab01 = _mm_unpackhi_epi16(a0, b0);
        let ab10 = _mm_unpacklo_epi16(a1, b1);
        let ab11 = _mm_unpackhi_epi16(a1, b1);
        let cd00 = _mm_unpacklo_epi16(c0, d0);
        let cd01 = _mm_unpackhi_epi16(c0, d0);
        let cd10 = _mm_unpacklo_epi16(c1, d1);
        let cd11 = _mm_unpackhi_epi16(c1, d1);

        v[0] = _mm_unpacklo_epi32(ab00, cd00);
        v[1] = _mm_unpackhi_epi32(ab00, cd00);
        v[2] = _mm_unpacklo_epi32(ab01, cd01);
        v[3] = _mm_unpackhi_epi32(ab01, cd01);
        v[4] = _mm_unpacklo_epi32(ab10, cd10);
        v[5] = _mm_unpackhi_epi32(ab10, cd10);
        v[6] = _mm_unpacklo_epi32(ab11, cd11);
        v[7] = _mm_unpackhi_epi32(ab11, cd11);
        v
    }

    const NSG: usize = S_STRIP / 16;
    let slen = (n_samples - s0).min(S_STRIP);
    let nsg = slen.div_ceil(16);

    let mut base = [0usize; NSG];
    let mut off = [0usize; NSG];
    let mut len = [0usize; NSG];
    let mut lm = [[0u8; 16]; NSG];
    for sg in 0..nsg {
        let sg_s0 = s0 + 16 * sg;
        let l = (slen - 16 * sg).min(16);
        let bs = sg_s0.min(n_samples - 16);
        base[sg] = bs;
        off[sg] = sg_s0 - bs;
        len[sg] = l;
        for x in &mut lm[sg][off[sg]..off[sg] + l] {
            *x = 0xFF;
        }
    }

    let p = dosages.as_ptr();
    let optr = out.as_mut_ptr() as *mut u64;
    let mut t0 = [0u64; 16];
    let mut t1 = [0u64; 16];
    let mut t2 = [0u64; 16];

    // SAFETY: caller ensures `n_samples >= 16` (`bs + 16 <= n_samples`), `out.len() >= slen * n_blocks`,
    // and `avx2` support.
    let ok = unsafe {
        let zero = _mm_setzero_si128();
        let two = _mm_set1_epi8(2);
        let tab = _mm_setr_epi8(0x01, -127, -128, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);
        let p_mask = _mm_set1_epi8(-128); // 0x80
        let q_mask = _mm_set1_epi8(0x01);
        let mut badv = zero;

        for b in 0..n_blocks {
            let v0 = b * 64;
            let full_block = v0 + 64 <= n_variants;
            for sg in 0..nsg {
                let bs = base[sg];
                let mut mx = zero;
                let mut pp = [zero; 8];
                let mut pq = [zero; 8];
                for g in 0..8 {
                    let mut ap = zero;
                    let mut aq = zero;
                    let mut gm = zero;
                    for j in (0..8).rev() {
                        ap = _mm_slli_epi16::<1>(ap);
                        aq = _mm_slli_epi16::<1>(aq);
                        let v = v0 + g * 8 + j;
                        if !full_block && v >= n_variants {
                            continue;
                        }
                        let row = _mm_loadu_si128(p.add(v * n_samples + bs).cast::<__m128i>());
                        gm = _mm_max_epi8(gm, row);
                        // For `row` outside `0..=15` (including negative values and `16..=127`),
                        // mask to `0` since `_mm_shuffle_epi8` ignores bits `4..=6`.
                        let valid_lo = _mm_cmpeq_epi8(_mm_max_epu8(row, two), two);
                        let code = _mm_and_si128(_mm_shuffle_epi8(tab, row), valid_lo);
                        // Bit 7 of `code` is P (`x > 0`), bit 0 is Q (`x < 2`).
                        let p_bit = _mm_srli_epi16::<7>(_mm_and_si128(code, p_mask));
                        let q_bit = _mm_and_si128(code, q_mask);
                        ap = _mm_or_si128(ap, p_bit);
                        aq = _mm_or_si128(aq, q_bit);
                    }
                    pp[g] = ap;
                    pq[g] = aq;
                    mx = _mm_max_epi8(mx, gm);
                }
                let full = off[sg] == 0 && len[sg] == 16;
                let mx = if full {
                    mx
                } else {
                    let m = _mm_loadu_si128(lm[sg].as_ptr().cast::<__m128i>());
                    _mm_and_si128(mx, m)
                };
                badv = _mm_max_epi8(badv, mx);

                let ta = transpose8_x86(pp);
                let tb = transpose8_x86(pq);
                let s_base = 16 * sg;
                for i in 0..8 {
                    let a = ta[i];
                    let bb = tb[i];
                    let h0 = _mm_andnot_si128(a, bb);
                    let he = _mm_and_si128(a, bb);
                    let h2 = _mm_andnot_si128(bb, a);
                    _mm_storeu_si128(t0.as_mut_ptr().add(2 * i).cast::<__m128i>(), h0);
                    _mm_storeu_si128(t1.as_mut_ptr().add(2 * i).cast::<__m128i>(), he);
                    _mm_storeu_si128(t2.as_mut_ptr().add(2 * i).cast::<__m128i>(), h2);
                }
                for k in 0..len[sg] {
                    let l = off[sg] + k;
                    let d = optr.add(((s_base + k) * n_blocks + b) * 3);
                    *d = t0[l];
                    *d.add(1) = t1[l];
                    *d.add(2) = t2[l];
                }
            }
        }
        _mm_movemask_epi8(_mm_cmpgt_epi8(badv, two)) == 0
    };
    if !ok {
        return Err(format!("{caller} expects diploid dosages in 0, 1, 2, or <0").into());
    }
    Ok(())
}

/// AVX-512F + AVX-512BW transpose-free strip packer using `_mm512_mask_or_epi64`
/// (discovered with `ideavolve` `luna` + `astra` on Xeon, task `pack_bitboards`, 3.952x holdout).
///
/// # Safety
/// Caller must verify `avx512f` + `avx512bw` + `avx512vl` support; `n_samples >= 16`; `out.len() >= slen * n_blocks`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
unsafe fn pack_strip_avx512(
    dosages: &[i8],
    n_variants: usize,
    n_samples: usize,
    n_blocks: usize,
    s0: usize,
    out: &mut [[u64; 3]],
    caller: &str,
) -> Result<()> {
    use core::arch::x86_64::*;

    let slen = (n_samples - s0).min(S_STRIP);
    if slen != S_STRIP {
        return pack_strip_scalar(dosages, n_variants, n_samples, n_blocks, s0, out, caller);
    }
    // SAFETY: caller guarantees `avx512f` + `avx512bw`, `slen == S_STRIP == 64`,
    // and `out.len() >= 64 * n_blocks`.
    unsafe {
        let zero128 = _mm_setzero_si128();
        let one128 = _mm_set1_epi8(1);
        let two128 = _mm_set1_epi8(2);
        let zero512 = _mm512_setzero_si512();
        let p = dosages.as_ptr();
        for b in 0..n_blocks {
            let v0 = b * 64;
            let v1 = v0 + (n_variants - v0).min(64);
            for sg in 0..(S_STRIP / 16) {
                let col0 = s0 + sg * 16;
                let mut acc = [[zero512; 2]; 3];
                for v in v0..v1 {
                    let raw = _mm_loadu_si128(p.add(v * n_samples + col0).cast::<__m128i>());
                    if _mm_cmpgt_epi8_mask(raw, two128) != 0 {
                        return Err(
                            format!("{caller} expects diploid dosages in 0, 1, 2, or <0").into(),
                        );
                    }
                    let bit = _mm512_set1_epi64(1i64 << (v - v0));
                    let m0 = _mm_cmpeq_epi8_mask(raw, zero128);
                    let m1 = _mm_cmpeq_epi8_mask(raw, one128);
                    let m2 = _mm_cmpeq_epi8_mask(raw, two128);
                    acc[0][0] = _mm512_mask_or_epi64(acc[0][0], m0 as u8, acc[0][0], bit);
                    acc[0][1] = _mm512_mask_or_epi64(acc[0][1], (m0 >> 8) as u8, acc[0][1], bit);
                    acc[1][0] = _mm512_mask_or_epi64(acc[1][0], m1 as u8, acc[1][0], bit);
                    acc[1][1] = _mm512_mask_or_epi64(acc[1][1], (m1 >> 8) as u8, acc[1][1], bit);
                    acc[2][0] = _mm512_mask_or_epi64(acc[2][0], m2 as u8, acc[2][0], bit);
                    acc[2][1] = _mm512_mask_or_epi64(acc[2][1], (m2 >> 8) as u8, acc[2][1], bit);
                }
                let mut lo = [[0u64; 8]; 3];
                let mut hi = [[0u64; 8]; 3];
                for d in 0..3 {
                    _mm512_storeu_si512(lo[d].as_mut_ptr().cast::<__m512i>(), acc[d][0]);
                    _mm512_storeu_si512(hi[d].as_mut_ptr().cast::<__m512i>(), acc[d][1]);
                }
                let s_base = sg * 16;
                for lane in 0..8 {
                    out[(s_base + lane) * n_blocks + b] = [lo[0][lane], lo[1][lane], lo[2][lane]];
                    out[(s_base + lane + 8) * n_blocks + b] =
                        [hi[0][lane], hi[1][lane], hi[2][lane]];
                }
            }
        }
    }
    Ok(())
}

#[inline]
fn pack_strip(
    dosages: &[i8],
    n_variants: usize,
    n_samples: usize,
    n_blocks: usize,
    s0: usize,
    slice: &mut [[u64; 3]],
    caller: &str,
) -> Result<()> {
    #[cfg(target_arch = "aarch64")]
    if n_samples >= 16 {
        return pack_strip_neon(dosages, n_variants, n_samples, n_blocks, s0, slice, caller);
    }
    #[cfg(target_arch = "x86_64")]
    {
        if n_samples - s0 >= S_STRIP
            && std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
            && std::arch::is_x86_feature_detected!("avx512vl")
        {
            // SAFETY: runtime-verified `avx512f` + `avx512bw` + `avx512vl` support and full strip.
            return unsafe {
                pack_strip_avx512(dosages, n_variants, n_samples, n_blocks, s0, slice, caller)
            };
        }
        if n_samples >= 16 && std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: runtime-verified `avx2` support and `n_samples >= 16`.
            return unsafe {
                pack_strip_avx2(dosages, n_variants, n_samples, n_blocks, s0, slice, caller)
            };
        }
    }
    pack_strip_scalar(dosages, n_variants, n_samples, n_blocks, s0, slice, caller)
}

pub(crate) struct DiploidBitboards {
    pub n_variants: usize,
    pub n_blocks: usize,
    /// Interleaved `[hom0, het, hom2]` per `(sample, block)`.
    pub blocks: Vec<[u64; 3]>,
}

impl DiploidBitboards {
    pub fn pack(dosages: &[i8], n_variants: usize, n_samples: usize, caller: &str) -> Result<Self> {
        let expected = n_variants
            .checked_mul(n_samples)
            .ok_or("dosage matrix shape overflow")?;
        if dosages.len() != expected {
            return Err("invalid dosage matrix shape".into());
        }
        let n_blocks = n_variants.div_ceil(64);
        let mut blocks = vec![[0u64; 3]; n_samples * n_blocks];
        if n_samples > 0 && n_blocks > 0 {
            #[cfg(feature = "parallel")]
            if n_samples >= 128 {
                use rayon::prelude::*;
                blocks
                    .par_chunks_mut(S_STRIP * n_blocks)
                    .enumerate()
                    .try_for_each(|(strip_idx, slice)| {
                        pack_strip(
                            dosages,
                            n_variants,
                            n_samples,
                            n_blocks,
                            strip_idx * S_STRIP,
                            slice,
                            caller,
                        )
                    })?;
            } else {
                for (strip_idx, slice) in blocks.chunks_mut(S_STRIP * n_blocks).enumerate() {
                    pack_strip(
                        dosages,
                        n_variants,
                        n_samples,
                        n_blocks,
                        strip_idx * S_STRIP,
                        slice,
                        caller,
                    )?;
                }
            }
            #[cfg(not(feature = "parallel"))]
            for (strip_idx, slice) in blocks.chunks_mut(S_STRIP * n_blocks).enumerate() {
                pack_strip(
                    dosages,
                    n_variants,
                    n_samples,
                    n_blocks,
                    strip_idx * S_STRIP,
                    slice,
                    caller,
                )?;
            }
        }
        Ok(Self {
            n_variants,
            n_blocks,
            blocks,
        })
    }

    #[inline]
    pub fn sample(&self, i: usize) -> &[[u64; 3]] {
        let start = i * self.n_blocks;
        &self.blocks[start..start + self.n_blocks]
    }
}
