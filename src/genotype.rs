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
            -2 => padded = true,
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
        for (s, call) in row.chunks_exact(ploidy).enumerate() {
            if let Some(is_het) = classify_call(call)? {
                called[s] += 1;
                het[s] += u64::from(is_het);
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

    let eval_row = |row: &[i8],
                    ac: &mut [u64],
                    an: &mut [u64],
                    n_pop: &mut [f64],
                    het_allele: &mut [u64],
                    ac_total: &mut [u64],
                    a_row: &mut [f64],
                    b_row: &mut [f64],
                    c_row: &mut [f64]| {
        if n_alleles == 2 {
            let mut tot0 = 0u64;
            let mut tot1 = 0u64;
            let mut het0 = 0u64;
            let mut het1 = 0u64;
            for (p_idx, pop) in subpops.iter().enumerate() {
                let mut a0 = 0u64;
                let mut a1 = 0u64;
                let mut h0 = 0u64;
                let mut h1 = 0u64;
                for &s in *pop {
                    let idx = s * 2;
                    let g0 = row[idx];
                    let g1 = row[idx + 1];
                    let v0 = u64::from(g0 == 0);
                    let v1 = u64::from(g0 == 1);
                    let w0 = u64::from(g1 == 0);
                    let w1 = u64::from(g1 == 1);
                    let c0 = v0 + w0;
                    let c1 = v1 + w1;
                    a0 += c0;
                    a1 += c1;
                    // Count het when paired with any distinct valid allele (matching n_alleles > 2).
                    let is_het = u64::from(g0 >= 0 && g1 >= 0 && g0 != g1);
                    h0 += is_het & c0;
                    h1 += is_het & c1;
                }
                let ac_off = p_idx * 2;
                ac[ac_off] = a0;
                ac[ac_off + 1] = a1;
                tot0 += a0;
                tot1 += a1;
                het0 += h0;
                het1 += h1;
                let an_p = a0 + a1;
                an[p_idx] = an_p;
                n_pop[p_idx] = (an_p / 2) as f64;
            }
            ac_total[0] = tot0;
            ac_total[1] = tot1;
            het_allele[0] = het0;
            het_allele[1] = het1;
        } else {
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
                n_pop[p_idx] = (an[p_idx] / 2) as f64;
            }
        }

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
/// (`1 - sum_k p_k^ploidy`), matching `scikit-allel.heterozygosity_expected`.
pub fn heterozygosity_expected(af: &[[f64; 4]], ploidy: u32) -> Vec<f64> {
    let p = ploidy as i32;
    af.iter()
        .map(|row| {
            let sum: f64 = row.iter().sum();
            if !sum.is_finite() || sum < 1.0 - 1e-12 {
                return f64::NAN;
            }
            1.0 - row.iter().map(|&x| x.powi(p)).sum::<f64>()
        })
        .collect()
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
