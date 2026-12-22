//! Shared 64-SNP interleaved diploid bitboard (`[hom0, het, hom2]`).
//!
//! Used by both `distance::king_kinship` and `ibis::find_ibd` so pair scans
//! read a single sequential memory stream per sample.
use crate::Result;

const S_STRIP: usize = 16;

/// L1-resident branchless 16-sample strip packer.
///
/// Maps `0, 1, 2` directly to slots `0, 1, 2` and any `-1` missing value (`0xff & 3 == 3`)
/// to dummy slot `3` without branching; validates all positive values > 2 and < -1 via
/// `(g as u8).wrapping_add(1) & 0xfc` (only `-1, 0, 1, 2` yield `0`).
fn pack_strip(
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
            if n_samples >= 32 {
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
