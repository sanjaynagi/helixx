//! Ancient DNA (aDNA) analysis utilities:
//!
//! * **Bit-parallel Pairwise Mismatch Rate (`pseudohaploid_pmr`)** and **`READ`-style**
//!   kinship degree classification (Kennett et al. 2017; Monroy Kuhn et al. 2018).
//! * **One-call `qp_dstat` and `qp_f3`** (`D(A, B; C, D)` and `f3(C; A, B)` / outgroup-`f3`)
//!   with genomic-position **block-jackknife SE, Z-score, and two-sided p-value**
//!   (matching `ADMIXTOOLS`, default 5 Mbp blocks).
//!
//! Complements [`crate::ancibd`] (low-coverage/ancient 5-state HMM IBD), [`crate::roh`]
//! (`hapROH`-style gap-skipping Viterbi ROH), [`crate::admixture`] (`f2`, `f3`, `D`,
//! `f4-ratio`, `admixture_em`), and [`crate::pca::PcaResult::transform`] (projection onto
//! modern reference PCs).
use crate::{Counts, Result, admixture, gwas};

/// Relatedness degree classification from `READ`-normalised PMR (`p0_norm = PMR / P0`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReadDegree {
    /// Identical individual / monozygotic twin (`p0_norm < 0.625`).
    Identical,
    /// First-degree relative: parent–offspring or full sibling (`0.625 <= p0_norm < 0.8125`).
    FirstDegree,
    /// Second-degree relative (`0.8125 <= p0_norm < 0.90625`).
    SecondDegree,
    /// Unrelated (`p0_norm >= 0.90625`).
    Unrelated,
    /// Fewer than `min_snps` jointly called markers or undefined `PMR`.
    InsufficientData,
}

impl ReadDegree {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Identical => "identical",
            Self::FirstDegree => "1st-degree",
            Self::SecondDegree => "2nd-degree",
            Self::Unrelated => "unrelated",
            Self::InsufficientData => "insufficient",
        }
    }
}

/// Pairwise `READ` relatedness call.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ReadPair {
    pub sample_a: usize,
    pub sample_b: usize,
    pub pmr: f64,
    pub p0_norm: f64,
    pub n_called: u64,
    pub degree: ReadDegree,
}

/// Cohort-level `READ` output including the normalisation baseline `P0`.
#[derive(Debug, Clone)]
pub struct ReadResult {
    pub p0: f64,
    pub pairs: Vec<ReadPair>,
}

/// Output of a block-jackknifed `qpDstat` or `qp3Pop` test.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BlockJackknifeStat {
    pub estimate: f64,
    pub se: f64,
    pub z_score: f64,
    pub n_sites: usize,
    pub n_blocks: usize,
}

impl BlockJackknifeStat {
    /// Two-sided normal *z*-test p-value (`|Z|`).
    pub fn p_value(&self) -> f64 {
        gwas::z_pvalue_two_sided(self.z_score)
    }
}

const S_STRIP: usize = 16;

/// L1-resident branchless 16-sample strip packer for pseudo-haploid calls (`0`, `1`,
/// negative = missing), writing contiguous sample-major SoA `alt` and `valid` bitboards.
/// Uses NEON `vcgeq_s8`/`vceqq_s8` on full 16-sample strips on `aarch64`
/// (discovered with `ideavolve`, task `adna_pack_pmr_strip`).
fn pack_pmr_strip(
    calls: &[i8],
    n_variants: usize,
    n_samples: usize,
    nb: usize,
    s0: usize,
    alt_slice: &mut [u64],
    valid_slice: &mut [u64],
) -> Result<()> {
    let slen = (n_samples - s0).min(S_STRIP);
    let mut a_acc = [0u64; S_STRIP];
    let mut v_acc = [0u64; S_STRIP];
    for b in 0..nb {
        let v0 = b * 64;
        let v1 = (v0 + 64).min(n_variants);
        let block_len = v1 - v0;
        if block_len == 0 {
            for k in 0..slen {
                alt_slice[k * nb + b] = 0;
                valid_slice[k * nb + b] = 0;
            }
            continue;
        }
        a_acc[..slen].fill(0);
        v_acc[..slen].fill(0);
        let mut invalid = false;

        #[cfg(target_arch = "aarch64")]
        if slen == S_STRIP {
            use core::arch::aarch64::{
                vceqq_s8, vcgeq_s8, vdupq_n_s8, vgetq_lane_u8, vld1q_s8, vmaxvq_s8,
            };
            let start = v0
                .checked_mul(n_samples)
                .and_then(|o| o.checked_add(s0))
                .expect("PMR strip offset overflow");
            let last_end = (v1 - 1)
                .checked_mul(n_samples)
                .and_then(|o| o.checked_add(s0))
                .and_then(|o| o.checked_add(S_STRIP))
                .expect("PMR strip offset overflow");
            assert!(
                last_end <= calls.len(),
                "calls slice too short for PMR strip"
            );

            // SAFETY: `assert!` guarantees every row `v` in `v0..v1` has 16 readable bytes
            // starting at `calls[v * n_samples + s0]`, and `row_ptr` is only advanced when
            // `v + 1 < block_len`.
            unsafe {
                let zero = vdupq_n_s8(0);
                let one = vdupq_n_s8(1);
                let mut row_ptr = calls.as_ptr().add(start);

                for v in 0..block_len {
                    let bit = 1u64 << v;
                    let row = vld1q_s8(row_ptr);
                    invalid |= vmaxvq_s8(row) > 1;

                    let valid_vec = vcgeq_s8(row, zero);
                    let alt_vec = vceqq_s8(row, one);

                    macro_rules! accumulate_lane {
                        ($lane:literal) => {{
                            let valid_bit = (vgetq_lane_u8(valid_vec, $lane) as u64) >> 7;
                            let alt_bit = (vgetq_lane_u8(alt_vec, $lane) as u64) >> 7;
                            v_acc[$lane] |= bit & 0u64.wrapping_sub(valid_bit);
                            a_acc[$lane] |= bit & 0u64.wrapping_sub(alt_bit);
                        }};
                    }

                    accumulate_lane!(0);
                    accumulate_lane!(1);
                    accumulate_lane!(2);
                    accumulate_lane!(3);
                    accumulate_lane!(4);
                    accumulate_lane!(5);
                    accumulate_lane!(6);
                    accumulate_lane!(7);
                    accumulate_lane!(8);
                    accumulate_lane!(9);
                    accumulate_lane!(10);
                    accumulate_lane!(11);
                    accumulate_lane!(12);
                    accumulate_lane!(13);
                    accumulate_lane!(14);
                    accumulate_lane!(15);

                    if v + 1 < block_len {
                        row_ptr = row_ptr.add(n_samples);
                    }
                }
            }
        } else {
            for v in v0..v1 {
                let bit = 1u64 << (v - v0);
                let row = &calls[v * n_samples + s0..v * n_samples + s0 + slen];
                for (k, &g) in row.iter().enumerate() {
                    invalid |= g > 1;
                    v_acc[k] |= bit & 0u64.wrapping_sub(u64::from(g >= 0));
                    a_acc[k] |= bit & 0u64.wrapping_sub(u64::from(g == 1));
                }
            }
        }

        #[cfg(not(target_arch = "aarch64"))]
        for v in v0..v1 {
            let bit = 1u64 << (v - v0);
            let row = &calls[v * n_samples + s0..v * n_samples + s0 + slen];
            for (k, &g) in row.iter().enumerate() {
                invalid |= g > 1;
                v_acc[k] |= bit & 0u64.wrapping_sub(u64::from(g >= 0));
                a_acc[k] |= bit & 0u64.wrapping_sub(u64::from(g == 1));
            }
        }

        if invalid {
            return Err(
                "pseudohaploid_pmr expects binary pseudo-haploid calls in 0, 1, or <0".into(),
            );
        }
        for k in 0..slen {
            alt_slice[k * nb + b] = a_acc[k];
            valid_slice[k * nb + b] = v_acc[k];
        }
    }
    Ok(())
}

/// AVX2 4-bit LUT popcnt (Muła's algorithm) for a single PMR pair on `x86_64`.
///
/// # Safety
/// Caller must verify `avx2` and `popcnt` support; all slices must have equal length.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "popcnt")]
unsafe fn pmr_pair_avx2(ai: &[u64], vi: &[u64], aj: &[u64], vj: &[u64]) -> (u64, u64) {
    use std::arch::x86_64::*;
    let lookup = _mm256_setr_epi8(
        0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4, 0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3,
        3, 4,
    );
    let low_mask = _mm256_set1_epi8(0x0f);
    let zero = _mm256_setzero_si256();
    let n = ai.len();
    let mut mm_tot = 0u64;
    let mut called_tot = 0u64;
    let mut w = 0usize;
    while w + 4 <= n {
        let mut mm_bytes = _mm256_setzero_si256();
        let mut c_bytes = _mm256_setzero_si256();
        let mut iters = 0usize;
        // Max 8 per byte per iter; 31 * 8 = 248 <= u8::MAX.
        while w + 4 <= n && iters < 31 {
            // SAFETY: bounds checked by `w + 4 <= n`; unaligned load accepts any alignment.
            unsafe {
                let a0 = _mm256_loadu_si256(ai.as_ptr().add(w) as *const __m256i);
                let v0 = _mm256_loadu_si256(vi.as_ptr().add(w) as *const __m256i);
                let a1 = _mm256_loadu_si256(aj.as_ptr().add(w) as *const __m256i);
                let v1 = _mm256_loadu_si256(vj.as_ptr().add(w) as *const __m256i);
                let both = _mm256_and_si256(v0, v1);
                let mm = _mm256_and_si256(_mm256_xor_si256(a0, a1), both);
                let c_lo = _mm256_shuffle_epi8(lookup, _mm256_and_si256(both, low_mask));
                let c_hi = _mm256_shuffle_epi8(
                    lookup,
                    _mm256_and_si256(_mm256_srli_epi16(both, 4), low_mask),
                );
                let m_lo = _mm256_shuffle_epi8(lookup, _mm256_and_si256(mm, low_mask));
                let m_hi = _mm256_shuffle_epi8(
                    lookup,
                    _mm256_and_si256(_mm256_srli_epi16(mm, 4), low_mask),
                );
                c_bytes = _mm256_add_epi8(c_bytes, _mm256_add_epi8(c_lo, c_hi));
                mm_bytes = _mm256_add_epi8(mm_bytes, _mm256_add_epi8(m_lo, m_hi));
            }
            w += 4;
            iters += 1;
        }
        let mut c_lane = [0i64; 4];
        let mut m_lane = [0i64; 4];
        // SAFETY: `c_lane` and `m_lane` each hold 32 bytes; unaligned store accepts any alignment.
        unsafe {
            _mm256_storeu_si256(
                c_lane.as_mut_ptr() as *mut __m256i,
                _mm256_sad_epu8(c_bytes, zero),
            );
            _mm256_storeu_si256(
                m_lane.as_mut_ptr() as *mut __m256i,
                _mm256_sad_epu8(mm_bytes, zero),
            );
        }
        called_tot += c_lane.iter().map(|&x| x as u64).sum::<u64>();
        mm_tot += m_lane.iter().map(|&x| x as u64).sum::<u64>();
    }
    while w < n {
        let both = vi[w] & vj[w];
        called_tot += both.count_ones() as u64;
        mm_tot += ((ai[w] ^ aj[w]) & both).count_ones() as u64;
        w += 1;
    }
    (mm_tot, called_tot)
}

/// 1×4 register-tiled AVX2 4-bit LUT popcnt for PMR pairs on `x86_64`.
/// Loads sample `i`'s 256-bit vectors once per 4 `j` samples.
///
/// # Safety
/// Caller must verify `avx2` and `popcnt` support; all slices must have equal length.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "popcnt")]
unsafe fn pmr_pair_avx2_4(
    ai: &[u64],
    vi: &[u64],
    aj: [&[u64]; 4],
    vj: [&[u64]; 4],
) -> [(u64, u64); 4] {
    use std::arch::x86_64::*;
    let lookup = _mm256_setr_epi8(
        0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4, 0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3,
        3, 4,
    );
    let low_mask = _mm256_set1_epi8(0x0f);
    let zero = _mm256_setzero_si256();
    let n = ai.len();
    let mut mm_tot = [0u64; 4];
    let mut called_tot = [0u64; 4];
    let mut w = 0usize;
    while w + 4 <= n {
        let mut mm_b = [_mm256_setzero_si256(); 4];
        let mut c_b = [_mm256_setzero_si256(); 4];
        let mut iters = 0usize;
        // Max 8 per byte per iter; 31 * 8 = 248 <= u8::MAX.
        while w + 4 <= n && iters < 31 {
            // SAFETY: bounds checked by `w + 4 <= n`; unaligned loads accept any alignment.
            unsafe {
                let a0 = _mm256_loadu_si256(ai.as_ptr().add(w) as *const __m256i);
                let v0 = _mm256_loadu_si256(vi.as_ptr().add(w) as *const __m256i);
                for k in 0..4 {
                    let a1 = _mm256_loadu_si256(aj[k].as_ptr().add(w) as *const __m256i);
                    let v1 = _mm256_loadu_si256(vj[k].as_ptr().add(w) as *const __m256i);
                    let both = _mm256_and_si256(v0, v1);
                    let mm = _mm256_and_si256(_mm256_xor_si256(a0, a1), both);
                    let c_lo = _mm256_shuffle_epi8(lookup, _mm256_and_si256(both, low_mask));
                    let c_hi = _mm256_shuffle_epi8(
                        lookup,
                        _mm256_and_si256(_mm256_srli_epi16(both, 4), low_mask),
                    );
                    let m_lo = _mm256_shuffle_epi8(lookup, _mm256_and_si256(mm, low_mask));
                    let m_hi = _mm256_shuffle_epi8(
                        lookup,
                        _mm256_and_si256(_mm256_srli_epi16(mm, 4), low_mask),
                    );
                    c_b[k] = _mm256_add_epi8(c_b[k], _mm256_add_epi8(c_lo, c_hi));
                    mm_b[k] = _mm256_add_epi8(mm_b[k], _mm256_add_epi8(m_lo, m_hi));
                }
            }
            w += 4;
            iters += 1;
        }
        for k in 0..4 {
            let mut c_lane = [0i64; 4];
            let mut m_lane = [0i64; 4];
            // SAFETY: `c_lane` and `m_lane` each hold 32 bytes; unaligned store accepts any alignment.
            unsafe {
                _mm256_storeu_si256(
                    c_lane.as_mut_ptr() as *mut __m256i,
                    _mm256_sad_epu8(c_b[k], zero),
                );
                _mm256_storeu_si256(
                    m_lane.as_mut_ptr() as *mut __m256i,
                    _mm256_sad_epu8(mm_b[k], zero),
                );
            }
            called_tot[k] += c_lane.iter().map(|&x| x as u64).sum::<u64>();
            mm_tot[k] += m_lane.iter().map(|&x| x as u64).sum::<u64>();
        }
    }
    while w < n {
        let a0 = ai[w];
        let v0 = vi[w];
        for k in 0..4 {
            let both = v0 & vj[k][w];
            called_tot[k] += both.count_ones() as u64;
            mm_tot[k] += ((a0 ^ aj[k][w]) & both).count_ones() as u64;
        }
        w += 1;
    }
    [
        (mm_tot[0], called_tot[0]),
        (mm_tot[1], called_tot[1]),
        (mm_tot[2], called_tot[2]),
        (mm_tot[3], called_tot[3]),
    ]
}

/// NEON `vcntq_u8` popcnt for a single PMR pair on `aarch64`.
///
/// # Safety
/// Requires NEON support (always available on `aarch64`); all slices must have equal length.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn pmr_pair_neon(ai: &[u64], vi: &[u64], aj: &[u64], vj: &[u64]) -> (u64, u64) {
    use std::arch::aarch64::*;
    let n = ai.len();
    let mut mm_tot = 0u64;
    let mut called_tot = 0u64;
    let mut w = 0usize;
    while w + 2 <= n {
        let mut mm_acc = vdupq_n_u16(0);
        let mut c_acc = vdupq_n_u16(0);
        let mut iters = 0usize;
        // Max 16 per u16 lane per iter; 255 * 16 = 4080 <= u16::MAX.
        while w + 2 <= n && iters < 255 {
            // SAFETY: bounds checked by `w + 2 <= n`.
            unsafe {
                let a0 = vld1q_u64(ai.as_ptr().add(w));
                let v0 = vld1q_u64(vi.as_ptr().add(w));
                let a1 = vld1q_u64(aj.as_ptr().add(w));
                let v1 = vld1q_u64(vj.as_ptr().add(w));
                let both = vandq_u64(v0, v1);
                let mm = vandq_u64(veorq_u64(a0, a1), both);
                c_acc = vpadalq_u8(c_acc, vcntq_u8(vreinterpretq_u8_u64(both)));
                mm_acc = vpadalq_u8(mm_acc, vcntq_u8(vreinterpretq_u8_u64(mm)));
            }
            w += 2;
            iters += 1;
        }
        called_tot += vaddlvq_u16(c_acc) as u64;
        mm_tot += vaddlvq_u16(mm_acc) as u64;
    }
    while w < n {
        let both = vi[w] & vj[w];
        called_tot += both.count_ones() as u64;
        mm_tot += ((ai[w] ^ aj[w]) & both).count_ones() as u64;
        w += 1;
    }
    (mm_tot, called_tot)
}

/// 1×4 register-tiled NEON `vcntq_u8` popcnt for PMR pairs on `aarch64`.
///
/// # Safety
/// Requires NEON support (always available on `aarch64`); all slices must have equal length.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn pmr_pair_neon_4(
    ai: &[u64],
    vi: &[u64],
    aj: [&[u64]; 4],
    vj: [&[u64]; 4],
) -> [(u64, u64); 4] {
    use std::arch::aarch64::*;
    let n = ai.len();
    let mut mm_tot = [0u64; 4];
    let mut called_tot = [0u64; 4];
    let mut w = 0usize;
    while w + 2 <= n {
        let mut mm_acc = [vdupq_n_u16(0); 4];
        let mut c_acc = [vdupq_n_u16(0); 4];
        let mut iters = 0usize;
        // Max 16 per u16 lane per iter; 255 * 16 = 4080 <= u16::MAX.
        while w + 2 <= n && iters < 255 {
            // SAFETY: bounds checked by `w + 2 <= n`; NEON enabled.
            unsafe {
                let a0 = vld1q_u64(ai.as_ptr().add(w));
                let v0 = vld1q_u64(vi.as_ptr().add(w));
                for k in 0..4 {
                    let a1 = vld1q_u64(aj[k].as_ptr().add(w));
                    let v1 = vld1q_u64(vj[k].as_ptr().add(w));
                    let both = vandq_u64(v0, v1);
                    let mm = vandq_u64(veorq_u64(a0, a1), both);
                    c_acc[k] = vpadalq_u8(c_acc[k], vcntq_u8(vreinterpretq_u8_u64(both)));
                    mm_acc[k] = vpadalq_u8(mm_acc[k], vcntq_u8(vreinterpretq_u8_u64(mm)));
                }
            }
            w += 2;
            iters += 1;
        }
        for k in 0..4 {
            called_tot[k] += vaddlvq_u16(c_acc[k]) as u64;
            mm_tot[k] += vaddlvq_u16(mm_acc[k]) as u64;
        }
    }
    while w < n {
        let a0 = ai[w];
        let v0 = vi[w];
        for k in 0..4 {
            let both = v0 & vj[k][w];
            called_tot[k] += both.count_ones() as u64;
            mm_tot[k] += ((a0 ^ aj[k][w]) & both).count_ones() as u64;
        }
        w += 1;
    }
    [
        (mm_tot[0], called_tot[0]),
        (mm_tot[1], called_tot[1]),
        (mm_tot[2], called_tot[2]),
        (mm_tot[3], called_tot[3]),
    ]
}

/// # Safety
/// Caller must verify `is_x86_feature_detected!("popcnt")`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "popcnt")]
unsafe fn pmr_pair_popcnt(ai: &[u64], vi: &[u64], aj: &[u64], vj: &[u64]) -> (u64, u64) {
    let mut called = 0u64;
    let mut mm = 0u64;
    for (((&a0, &v0), &a1), &v1) in ai.iter().zip(vi).zip(aj).zip(vj) {
        let both = v0 & v1;
        called += both.count_ones() as u64;
        mm += ((a0 ^ a1) & both).count_ones() as u64;
    }
    (mm, called)
}

/// # Safety
/// Caller must verify `is_x86_feature_detected!("popcnt")`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "popcnt")]
unsafe fn pmr_pair_popcnt_4(
    ai: &[u64],
    vi: &[u64],
    aj: [&[u64]; 4],
    vj: [&[u64]; 4],
) -> [(u64, u64); 4] {
    let mut called = [0u64; 4];
    let mut mm = [0u64; 4];
    for w in 0..ai.len() {
        let a0 = ai[w];
        let v0 = vi[w];
        for k in 0..4 {
            let both = v0 & vj[k][w];
            called[k] += both.count_ones() as u64;
            mm[k] += ((a0 ^ aj[k][w]) & both).count_ones() as u64;
        }
    }
    [
        (mm[0], called[0]),
        (mm[1], called[1]),
        (mm[2], called[2]),
        (mm[3], called[3]),
    ]
}

#[cfg(not(target_arch = "aarch64"))]
#[inline]
fn pmr_pair_scalar(ai: &[u64], vi: &[u64], aj: &[u64], vj: &[u64]) -> (u64, u64) {
    let mut called = 0u64;
    let mut mm = 0u64;
    for (((&a0, &v0), &a1), &v1) in ai.iter().zip(vi).zip(aj).zip(vj) {
        let both = v0 & v1;
        called += both.count_ones() as u64;
        mm += ((a0 ^ a1) & both).count_ones() as u64;
    }
    (mm, called)
}

/// Bit-parallel Pairwise Mismatch Rate (`PMR`) over pseudo-haploid calls (`0`, `1`,
/// negative = missing) of row-major shape `(n_variants, n_samples)`.
///
/// Returns `(pmr, n_called)` as condensed upper-triangle vectors (`i < j`).
/// Uses sample-major SoA `u64` bitboards packed in parallel L1-resident strips, with 1×4
/// register tiling and runtime-dispatched AVX2 4-bit LUT popcnt (`x86_64`) / NEON
/// `vcntq_u8` (`aarch64`).
pub fn pseudohaploid_pmr(
    calls: &[i8],
    n_variants: usize,
    n_samples: usize,
) -> Result<(Vec<f64>, Vec<u64>)> {
    let expected = n_variants
        .checked_mul(n_samples)
        .ok_or("pseudo-haploid matrix shape overflow")?;
    if calls.len() != expected {
        return Err("invalid pseudo-haploid matrix shape".into());
    }
    let pairs = n_samples.saturating_mul(n_samples.saturating_sub(1)) / 2;
    if pairs == 0 {
        return Ok((Vec::new(), Vec::new()));
    }
    if n_variants == 0 {
        return Ok((vec![f64::NAN; pairs], vec![0u64; pairs]));
    }

    // Pack sample-major `(n_samples, n_blocks)` SoA bitboards in parallel L1-resident strips,
    // validating `g <= 1` in the same pass.
    let pb = crate::progress::Task::bar(pairs as u64, "pseudohaploid_pmr", "pairs");
    let nb = n_variants.div_ceil(64);
    let mut alt = vec![0u64; n_samples * nb];
    let mut valid = vec![0u64; n_samples * nb];
    #[cfg(feature = "parallel")]
    if n_samples >= 32 {
        use rayon::prelude::*;
        alt.par_chunks_mut(S_STRIP * nb)
            .zip(valid.par_chunks_mut(S_STRIP * nb))
            .enumerate()
            .try_for_each(|(strip_idx, (a_slice, v_slice))| {
                pack_pmr_strip(
                    calls,
                    n_variants,
                    n_samples,
                    nb,
                    strip_idx * S_STRIP,
                    a_slice,
                    v_slice,
                )
            })?;
    } else {
        for (strip_idx, (a_slice, v_slice)) in alt
            .chunks_mut(S_STRIP * nb)
            .zip(valid.chunks_mut(S_STRIP * nb))
            .enumerate()
        {
            pack_pmr_strip(
                calls,
                n_variants,
                n_samples,
                nb,
                strip_idx * S_STRIP,
                a_slice,
                v_slice,
            )?;
        }
    }
    #[cfg(not(feature = "parallel"))]
    for (strip_idx, (a_slice, v_slice)) in alt
        .chunks_mut(S_STRIP * nb)
        .zip(valid.chunks_mut(S_STRIP * nb))
        .enumerate()
    {
        pack_pmr_strip(
            calls,
            n_variants,
            n_samples,
            nb,
            strip_idx * S_STRIP,
            a_slice,
            v_slice,
        )?;
    }

    #[cfg(target_arch = "x86_64")]
    let (use_avx2, use_popcnt) = (
        is_x86_feature_detected!("avx2") && is_x86_feature_detected!("popcnt"),
        is_x86_feature_detected!("popcnt"),
    );

    let row_fn = |i: usize| -> (Vec<f64>, Vec<u64>) {
        let ai = &alt[i * nb..(i + 1) * nb];
        let vi = &valid[i * nb..(i + 1) * nb];
        let len = n_samples - i - 1;
        let mut p_row = Vec::with_capacity(len);
        let mut c_row = Vec::with_capacity(len);
        let mut j = i + 1;
        while j + 4 <= n_samples {
            let aj = [
                &alt[j * nb..(j + 1) * nb],
                &alt[(j + 1) * nb..(j + 2) * nb],
                &alt[(j + 2) * nb..(j + 3) * nb],
                &alt[(j + 3) * nb..(j + 4) * nb],
            ];
            let vj = [
                &valid[j * nb..(j + 1) * nb],
                &valid[(j + 1) * nb..(j + 2) * nb],
                &valid[(j + 2) * nb..(j + 3) * nb],
                &valid[(j + 3) * nb..(j + 4) * nb],
            ];
            #[cfg(target_arch = "x86_64")]
            let res = if use_avx2 {
                // SAFETY: runtime-verified `avx2` + `popcnt` above.
                unsafe { pmr_pair_avx2_4(ai, vi, aj, vj) }
            } else if use_popcnt {
                // SAFETY: runtime-verified `popcnt` above.
                unsafe { pmr_pair_popcnt_4(ai, vi, aj, vj) }
            } else {
                [
                    pmr_pair_scalar(ai, vi, aj[0], vj[0]),
                    pmr_pair_scalar(ai, vi, aj[1], vj[1]),
                    pmr_pair_scalar(ai, vi, aj[2], vj[2]),
                    pmr_pair_scalar(ai, vi, aj[3], vj[3]),
                ]
            };
            #[cfg(target_arch = "aarch64")]
            let res = {
                // SAFETY: NEON is always available on `aarch64`.
                unsafe { pmr_pair_neon_4(ai, vi, aj, vj) }
            };
            #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
            let res = [
                pmr_pair_scalar(ai, vi, aj[0], vj[0]),
                pmr_pair_scalar(ai, vi, aj[1], vj[1]),
                pmr_pair_scalar(ai, vi, aj[2], vj[2]),
                pmr_pair_scalar(ai, vi, aj[3], vj[3]),
            ];
            for (mm, called) in res {
                p_row.push(if called > 0 {
                    mm as f64 / called as f64
                } else {
                    f64::NAN
                });
                c_row.push(called);
            }
            j += 4;
        }
        while j < n_samples {
            let aj = &alt[j * nb..(j + 1) * nb];
            let vj = &valid[j * nb..(j + 1) * nb];
            #[cfg(target_arch = "x86_64")]
            let (mm, called) = if use_avx2 {
                // SAFETY: runtime-verified `avx2` + `popcnt` above.
                unsafe { pmr_pair_avx2(ai, vi, aj, vj) }
            } else if use_popcnt {
                // SAFETY: runtime-verified `popcnt` above.
                unsafe { pmr_pair_popcnt(ai, vi, aj, vj) }
            } else {
                pmr_pair_scalar(ai, vi, aj, vj)
            };
            #[cfg(target_arch = "aarch64")]
            let (mm, called) = {
                // SAFETY: NEON is always available on `aarch64`.
                unsafe { pmr_pair_neon(ai, vi, aj, vj) }
            };
            #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
            let (mm, called) = pmr_pair_scalar(ai, vi, aj, vj);
            p_row.push(if called > 0 {
                mm as f64 / called as f64
            } else {
                f64::NAN
            });
            c_row.push(called);
            j += 1;
        }
        pb.inc((n_samples - 1 - i) as u64);
        (p_row, c_row)
    };

    #[cfg(feature = "parallel")]
    if n_samples >= 32 {
        use rayon::prelude::*;
        let rows: Vec<_> = (0..n_samples - 1).into_par_iter().map(row_fn).collect();
        let mut pmr = Vec::with_capacity(pairs);
        let mut cnt = Vec::with_capacity(pairs);
        for (pr, cr) in rows {
            pmr.extend(pr);
            cnt.extend(cr);
        }
        return Ok((pmr, cnt));
    }
    let mut pmr = Vec::with_capacity(pairs);
    let mut cnt = Vec::with_capacity(pairs);
    for i in 0..n_samples - 1 {
        let (pr, cr) = row_fn(i);
        pmr.extend(pr);
        cnt.extend(cr);
    }
    Ok((pmr, cnt))
}

/// Classify pairwise relatedness from pseudo-haploid `PMR` using `READ` normalisation
/// (Monroy Kuhn et al. 2018, *PLOS ONE*).
///
/// When `p0_ref` is `None`, `P0` is estimated as the median finite `PMR` over pairs with
/// `n_called >= min_snps`.
pub fn adna_read(
    n_samples: usize,
    pmr: &[f64],
    n_called: &[u64],
    p0_ref: Option<f64>,
    min_snps: u64,
) -> Result<ReadResult> {
    let expected = n_samples.saturating_mul(n_samples.saturating_sub(1)) / 2;
    if pmr.len() != expected || n_called.len() != expected {
        return Err("pmr and n_called lengths must match n_samples*(n_samples-1)/2".into());
    }
    let p0 = match p0_ref {
        Some(v) => {
            if !v.is_finite() || v <= 0.0 {
                return Err("p0_ref must be finite and positive".into());
            }
            v
        }
        None => {
            let mut vals: Vec<f64> = pmr
                .iter()
                .zip(n_called)
                .filter_map(|(&p, &c)| (c >= min_snps && p.is_finite()).then_some(p))
                .collect();
            if vals.is_empty() {
                return Err("no pairs meet min_snps to estimate READ P0".into());
            }
            vals.sort_by(|a, b| a.total_cmp(b));
            let m = vals.len() / 2;
            if vals.len().is_multiple_of(2) {
                0.5 * (vals[m - 1] + vals[m])
            } else {
                vals[m]
            }
        }
    };
    if !p0.is_finite() || p0 <= 0.0 {
        return Err("estimated READ P0 must be finite and positive".into());
    }

    let mut pairs = Vec::with_capacity(expected);
    let mut k = 0usize;
    for i in 0..n_samples {
        for j in (i + 1)..n_samples {
            let p = pmr[k];
            let c = n_called[k];
            k += 1;
            let (p0_norm, degree) = if c < min_snps || !p.is_finite() {
                (f64::NAN, ReadDegree::InsufficientData)
            } else {
                let norm = p / p0;
                let deg = if norm < 0.625 {
                    ReadDegree::Identical
                } else if norm < 0.8125 {
                    ReadDegree::FirstDegree
                } else if norm < 0.90625 {
                    ReadDegree::SecondDegree
                } else {
                    ReadDegree::Unrelated
                };
                (norm, deg)
            };
            pairs.push(ReadPair {
                sample_a: i,
                sample_b: j,
                pmr: p,
                p0_norm,
                n_called: c,
                degree,
            });
        }
    }
    Ok(ReadResult { p0, pairs })
}

/// Group per-site `(num, den)` pairs into genomic blocks of width `block_size_bp` and run
/// delete-one block jackknife via [`sfs::block_jackknife_ratio`].
fn jackknife_by_position(
    positions: &[u64],
    num: &[f64],
    den: &[f64],
    block_size_bp: u64,
) -> Result<BlockJackknifeStat> {
    if block_size_bp == 0 {
        return Err("block_size_bp must be positive".into());
    }
    if positions.len() != num.len() || positions.len() != den.len() {
        return Err("positions, numerator, and denominator must have equal length".into());
    }
    if positions.windows(2).any(|w| w[1] < w[0]) {
        return Err("positions must be sorted ascending".into());
    }
    let mut block_num: Vec<f64> = Vec::new();
    let mut block_den: Vec<f64> = Vec::new();
    let mut block_m: Vec<f64> = Vec::new();
    let mut cur_block: Option<u64> = None;
    let mut n_sites = 0usize;

    for ((&pos, &n), &d) in positions.iter().zip(num).zip(den) {
        if !n.is_finite() || !d.is_finite() {
            continue;
        }
        let bid = pos / block_size_bp;
        if cur_block != Some(bid) {
            block_num.push(0.0);
            block_den.push(0.0);
            block_m.push(0.0);
            cur_block = Some(bid);
        }
        *block_num.last_mut().unwrap() += n;
        *block_den.last_mut().unwrap() += d;
        *block_m.last_mut().unwrap() += 1.0;
        n_sites += 1;
    }

    // Drop zero-denominator blocks (e.g. monomorphic-only windows).
    let mut kept_num = Vec::with_capacity(block_num.len());
    let mut kept_den = Vec::with_capacity(block_den.len());
    let mut kept_m = Vec::with_capacity(block_m.len());
    for ((n, d), m) in block_num.into_iter().zip(block_den).zip(block_m) {
        if d != 0.0 {
            kept_num.push(n);
            kept_den.push(d);
            kept_m.push(m);
        }
    }
    let n_blocks = kept_num.len();
    if n_blocks < 2 {
        return Err("block jackknife requires at least two informative blocks".into());
    }
    let total_num: f64 = kept_num.iter().sum();
    let total_den: f64 = kept_den.iter().sum();
    if total_den == 0.0 {
        return Err("total denominator is zero in block jackknife".into());
    }
    // Busing et al. (1999) SNP-count weighted delete-block jackknife.
    let estimate = total_num / total_den;
    let m_total: f64 = kept_m.iter().sum();
    let g_f = n_blocks as f64;
    let mut theta_jk = 0.0f64;
    let mut var_terms = Vec::with_capacity(n_blocks);
    for j in 0..n_blocks {
        let h_j = m_total / kept_m[j];
        let leave_den = total_den - kept_den[j];
        if leave_den == 0.0 || !h_j.is_finite() || h_j <= 1.0 {
            return Err("degenerate block weight in weighted jackknife".into());
        }
        let theta_j = (total_num - kept_num[j]) / leave_den;
        let pseudo_j = h_j * estimate - (h_j - 1.0) * theta_j;
        theta_jk += pseudo_j / h_j;
        var_terms.push((h_j, pseudo_j));
    }
    let mut var = 0.0f64;
    for (h_j, pseudo_j) in var_terms {
        let diff = pseudo_j - theta_jk;
        var += (diff * diff) / (h_j - 1.0);
    }
    let se = (var / g_f).sqrt();
    let z_score = if se > 0.0 {
        estimate / se
    } else if estimate == 0.0 {
        0.0
    } else {
        f64::INFINITY * estimate.signum()
    };
    Ok(BlockJackknifeStat {
        estimate,
        se,
        z_score,
        n_sites,
        n_blocks,
    })
}

/// One-call `ADMIXTOOLS qpDstat`-style Patterson `D(A, B; C, D)` with genomic-position
/// block jackknife (default `block_size_bp = 5_000_000`).
pub fn qp_dstat(
    positions: &[u64],
    aca: &[Counts],
    acb: &[Counts],
    acc: &[Counts],
    acd: &[Counts],
    block_size_bp: u64,
) -> Result<BlockJackknifeStat> {
    let (num, den) = admixture::patterson_d(aca, acb, acc, acd)?;
    jackknife_by_position(positions, &num, &den, block_size_bp)
}

/// One-call `ADMIXTOOLS qp3Pop`-style Patterson `f3(C; A, B)` (admixture or outgroup-`f3`)
/// with genomic-position block jackknife (default `block_size_bp = 5_000_000`).
pub fn qp_f3(
    positions: &[u64],
    acc: &[Counts],
    aca: &[Counts],
    acb: &[Counts],
    block_size_bp: u64,
) -> Result<BlockJackknifeStat> {
    let (num, den) = admixture::patterson_f3(acc, aca, acb)?;
    jackknife_by_position(positions, &num, &den, block_size_bp)
}
