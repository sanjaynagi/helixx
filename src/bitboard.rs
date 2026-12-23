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
