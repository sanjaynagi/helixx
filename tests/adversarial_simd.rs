//! Differential & adversarial tests comparing optimized SIMD/algorithmic kernels
//! against textbook scalar reference implementations across tail lengths, unaligned
//! slice offsets, extreme values, and deterministic randomized inputs.

use helixx::{
    Counts,
    diversity::{observed_heterozygosity, observed_heterozygosity_per_sample},
    ld::{Clump, ld_clump},
    prs::prs_score,
    relatedness::{maximal_independent_set, unrelated_from_pairs},
    sfs::tajima_d,
};

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn usize(&mut self, n: usize) -> usize {
        (self.next() as usize) % n
    }
}

fn ref_unrelated_from_pairs(n_samples: usize, pairs: &[(usize, usize)]) -> Vec<usize> {
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n_samples];
    for &(i, j) in pairs {
        if i == j {
            continue;
        }
        adj[i].push(j);
        adj[j].push(i);
    }
    for nbrs in &mut adj {
        nbrs.sort_unstable();
        nbrs.dedup();
    }
    let mut degree: Vec<usize> = adj.iter().map(Vec::len).collect();
    let mut removed = vec![false; n_samples];
    let mut removal_order = Vec::new();
    let mut heap = std::collections::BinaryHeap::with_capacity(n_samples);
    for (i, &d) in degree.iter().enumerate() {
        if d > 0 {
            heap.push((d, std::cmp::Reverse(i)));
        }
    }
    while let Some((d, std::cmp::Reverse(target))) = heap.pop() {
        if removed[target] || d == 0 || degree[target] != d {
            continue;
        }
        removed[target] = true;
        degree[target] = 0;
        removal_order.push(target);
        for &nbr in &adj[target] {
            if !removed[nbr] && degree[nbr] > 0 {
                degree[nbr] -= 1;
                if degree[nbr] > 0 {
                    heap.push((degree[nbr], std::cmp::Reverse(nbr)));
                }
            }
        }
    }
    for target in removal_order.into_iter().rev() {
        if adj[target].iter().all(|&nbr| removed[nbr]) {
            removed[target] = false;
        }
    }
    (0..n_samples).filter(|&i| !removed[i]).collect()
}

fn ref_ld_clump(
    p_values: &[f64],
    edges: &[(usize, usize, f64)],
    p1: f64,
    p2: f64,
    r2_thresh: f64,
) -> Vec<Clump> {
    let m = p_values.len();
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); m];
    for &(i, j, r2) in edges {
        if i == j || !r2.is_finite() || r2 < r2_thresh {
            continue;
        }
        adj[i].push(j);
        adj[j].push(i);
    }
    let mut candidates: Vec<usize> = p_values
        .iter()
        .enumerate()
        .filter_map(|(i, &p)| (p.is_finite() && p <= p1).then_some(i))
        .collect();
    candidates.sort_by(|&a, &b| p_values[a].total_cmp(&p_values[b]).then_with(|| a.cmp(&b)));
    let mut claimed = vec![false; m];
    let mut clumps = Vec::new();
    for idx in candidates {
        if claimed[idx] {
            continue;
        }
        claimed[idx] = true;
        let mut members = Vec::new();
        for &nbr in &adj[idx] {
            if !claimed[nbr] && p_values[nbr].is_finite() && p_values[nbr] <= p2 {
                claimed[nbr] = true;
                members.push(nbr);
            }
        }
        members.sort_unstable();
        clumps.push(Clump {
            index: idx,
            p_value: p_values[idx],
            members,
        });
    }
    clumps
}

#[test]
fn statgen_mis_and_unrelated_match_binary_heap_reference() {
    let mut rng = Rng(0x2026_1227_cafe_0001);
    for n in [0, 1, 2, 7, 63, 64, 65, 127, 128, 129] {
        // Test empty, dense, sparse, duplicate edges, self-loops.
        let n_edges = if n == 0 { 0 } else { rng.usize(n * 3 + 1) };
        let mut pairs = Vec::with_capacity(n_edges);
        for _ in 0..n_edges {
            pairs.push((rng.usize(n), rng.usize(n)));
        }
        if n > 2 && n_edges > 2 {
            // Add deliberate duplicate edge.
            pairs.push(pairs[0]);
        }
        assert_eq!(
            unrelated_from_pairs(n, &pairs).unwrap(),
            ref_unrelated_from_pairs(n, &pairs),
            "n={n}"
        );

        let expected_len = n.saturating_mul(n.saturating_sub(1)) / 2;
        let mut rel = Vec::with_capacity(expected_len);
        let mut rel_pairs = Vec::new();
        for i in 0..n {
            for j in (i + 1)..n {
                let v = match rng.usize(10) {
                    0 => f64::NAN,
                    1..=3 => 0.5,
                    _ => 0.05,
                };
                rel.push(v);
                if v.is_finite() && v >= 0.25 {
                    rel_pairs.push((i, j));
                }
            }
        }
        assert_eq!(
            maximal_independent_set(n, &rel, 0.25).unwrap(),
            ref_unrelated_from_pairs(n, &rel_pairs),
            "mis n={n}"
        );
    }
    assert!(unrelated_from_pairs(4, &[(0, 4)]).is_err());
    assert!(maximal_independent_set(4, &[0.1], 0.2).is_err());
    assert!(maximal_independent_set(4, &[0.0; 6], f64::NAN).is_err());
}

#[test]
fn statgen_ld_clump_matches_reference_on_random_graphs() {
    let mut rng = Rng(0x2026_1227_cafe_0002);
    for _ in 0..30 {
        let m = rng.usize(120) + 1;
        let p_values: Vec<f64> = (0..m)
            .map(|_| match rng.usize(12) {
                0 => f64::NAN,
                1 => 0.0,
                2 => 1.0,
                _ => (rng.usize(1000) as f64) / 1000.0,
            })
            .collect();
        let n_edges = rng.usize(m * 4 + 1);
        let edges: Vec<(usize, usize, f64)> = (0..n_edges)
            .map(|_| {
                let r2 = match rng.usize(8) {
                    0 => f64::NAN,
                    _ => (rng.usize(100) as f64) / 100.0,
                };
                (rng.usize(m), rng.usize(m), r2)
            })
            .collect();
        assert_eq!(
            ld_clump(&p_values, &edges, 0.1, 0.5, 0.2).unwrap(),
            ref_ld_clump(&p_values, &edges, 0.1, 0.5, 0.2)
        );
    }
    assert!(ld_clump(&[0.1, 0.2], &[(0, 2, 0.9)], 0.5, 0.5, 0.2).is_err());
    assert!(ld_clump(&[1.1], &[], 0.5, 0.5, 0.2).is_err());
    assert!(ld_clump(&[0.1], &[], 0.6, 0.5, 0.2).is_err());
}

#[test]
fn statgen_prs_score_matches_scalar_all_tails_and_invalid_values() {
    let mut rng = Rng(0x2026_1227_cafe_0003);
    for n_samples in [0, 1, 7, 8, 9, 15, 16, 17, 31, 32, 33, 129] {
        let n_variants = 7;
        let dosages: Vec<i8> = (0..n_variants * n_samples)
            .map(|_| match rng.usize(5) {
                0 => 0,
                1 => 1,
                2 => 2,
                3 => -1,
                _ => -128,
            })
            .collect();
        let weights = [0.0, 0.5, -1.25, 0.0, 2.0, -0.1, 0.75];
        for impute_mean in [false, true] {
            let got = prs_score(&dosages, n_variants, n_samples, &weights, impute_mean).unwrap();
            let mut exp = vec![0.0f64; n_samples];
            for (v, &w) in weights.iter().enumerate() {
                if w == 0.0 {
                    continue;
                }
                let row = &dosages[v * n_samples..(v + 1) * n_samples];
                let mut called = 0usize;
                let mut sum = 0i64;
                if impute_mean {
                    for &g in row {
                        if g >= 0 {
                            called += 1;
                            sum += g as i64;
                        }
                    }
                }
                let fill = if called > 0 {
                    (sum as f64 / called as f64) * w
                } else {
                    0.0
                };
                for (s, &g) in exp.iter_mut().zip(row) {
                    if g >= 0 {
                        *s += g as f64 * w;
                    } else if impute_mean {
                        *s += fill;
                    }
                }
            }
            for (i, (&a, &b)) in got.iter().zip(&exp).enumerate() {
                assert!(
                    (a - b).abs() <= 1e-12 * b.abs().max(1.0),
                    "ns={n_samples} impute={impute_mean} i={i}: {a} vs {b}"
                );
            }
        }
        // Invalid dosage (> 2) must error when weight != 0, and be skipped when weight == 0.
        if n_samples > 0 {
            let mut bad = vec![0i8; n_samples];
            bad[n_samples - 1] = 3;
            assert!(prs_score(&bad, 1, n_samples, &[1.0], false).is_err());
            assert!(prs_score(&bad, 1, n_samples, &[1.0], true).is_err());
            assert!(prs_score(&bad, 1, n_samples, &[0.0], false).is_ok());
        }
    }
}

#[test]
fn genotype_het_and_sfs_tajima_boundary_checks() {
    let mut rng = Rng(0x2026_1227_cafe_0004);
    for n_samples in [1, 7, 8, 9, 15, 16, 17, 31, 32, 33, 129] {
        let n_variants = 19;
        let calls: Vec<i8> = (0..n_variants * n_samples * 2)
            .map(|_| match rng.usize(4) {
                0 => 0,
                1 => 1,
                2 => 2,
                _ => -1,
            })
            .collect();
        let got_site = observed_heterozygosity(&calls, n_variants, n_samples, 2).unwrap();
        let got_samp =
            observed_heterozygosity_per_sample(&calls, n_variants, n_samples, 2).unwrap();
        let mut s_called = vec![0u64; n_samples];
        let mut s_het = vec![0u64; n_samples];
        for v in 0..n_variants {
            let mut called = 0u64;
            let mut het = 0u64;
            for s in 0..n_samples {
                let a = calls[(v * n_samples + s) * 2];
                let b = calls[(v * n_samples + s) * 2 + 1];
                if a >= 0 && b >= 0 {
                    called += 1;
                    s_called[s] += 1;
                    if a != b {
                        het += 1;
                        s_het[s] += 1;
                    }
                }
            }
            let exp = if called == 0 {
                f64::NAN
            } else {
                het as f64 / called as f64
            };
            if exp.is_nan() {
                assert!(got_site[v].is_nan());
            } else {
                assert!((got_site[v] - exp).abs() < 1e-14);
            }
        }
        for s in 0..n_samples {
            let exp = if s_called[s] == 0 {
                f64::NAN
            } else {
                s_het[s] as f64 / s_called[s] as f64
            };
            if exp.is_nan() {
                assert!(got_samp[s].is_nan());
            } else {
                assert!((got_samp[s] - exp).abs() < 1e-14);
            }
        }
    }

    // Verify Euler-Maclaurin transition boundary at n = 64 -> 65 -> 66 -> 200 -> 1000.
    for n in [63u64, 64, 65, 66, 200, 1000] {
        let mut a1 = 0.0f64;
        let mut a2 = 0.0f64;
        for i in 1..n {
            let inv = 1.0 / i as f64;
            a1 += inv;
            a2 += inv * inv;
        }
        let ac = [
            [n - 1, 1],
            [n - 2, 2],
            [n / 2, n - n / 2],
            [n - 3, 3],
            [n - 1, 1],
        ];
        let s = ac.len() as f64;
        let nf = n as f64;
        let pi: f64 = ac
            .iter()
            .map(|&[c0, c1]| 2.0 * (c0 as f64) * (c1 as f64) / (nf * (nf - 1.0)))
            .sum();
        let e1 = (1.0 / a1) * ((nf + 1.0) / (3.0 * (nf - 1.0)) - 1.0 / a1);
        let e2 = (1.0 / (a1 * a1 + a2))
            * ((2.0 * (nf * nf + nf + 3.0)) / (9.0 * nf * (nf - 1.0)) - (nf + 2.0) / (nf * a1)
                + a2 / (a1 * a1));
        let exp = (pi - s / a1) / (e1 * s + e2 * s * (s - 1.0)).sqrt();
        let counts: Vec<Counts> = ac
            .iter()
            .map(|&[c0, c1]| Counts {
                alleles: [c0, c1, 0, 0],
                complete: c0 + c1,
                incomplete: 0,
            })
            .collect();
        let got = tajima_d(&counts, 3);
        assert!(
            (got - exp).abs() < 1e-12,
            "tajima_d mismatch at n={n}: got={got} exp={exp}"
        );
    }
}

#[test]
fn audit_regression_checks() {
    // 1. rare::beta_maf_weights returns 0.0 (not +inf) at maf == 0 for a > 1.
    let w23 = helixx::rare::beta_maf_weights(&[0.0, 1.0, 0.2], 2.0, 3.0);
    assert_eq!(w23[0], 0.0);
    assert_eq!(w23[1], 0.0);
    assert!(w23[2].is_finite() && w23[2] > 0.0);
    let w25 = helixx::rare::beta_maf_weights(&[0.0, 1.0], 2.0, 5.0);
    assert_eq!(w25, vec![0.0, 0.0]);
    let w_half = helixx::rare::beta_maf_weights(&[0.0], 0.5, 25.0);
    assert!(w_half[0].is_infinite() && w_half[0] > 0.0);

    // 2. diversity::weir_cockerham_fst handles half-called genotypes without FST > 1.0.
    let calls = [0i8, 0, 0, 0, 0, -1, 1, 1, 1, 1];
    let wc =
        helixx::diversity::weir_cockerham_fst(&calls, 1, 5, &[&[0, 1, 2], &[3, 4]], 1).unwrap();
    let (a, b, c) = (&wc.a[0], &wc.b[0], &wc.c[0]);
    let fst = (a[0] + a[1]) / (a[0] + a[1] + b[0] + b[1] + c[0] + c[1]);
    assert!(
        (fst - 1.0).abs() < 1e-12,
        "fixed SNP with half-call gave FST={fst}"
    );

    // 3. gwas::t_pvalue_two_sided avoids catastrophic rounding to 1.0 at huge df.
    let p_huge = helixx::gwas::t_pvalue_two_sided(10.0, 1e18);
    let z_ref = helixx::gwas::z_pvalue_two_sided(10.0);
    assert!(
        (p_huge - z_ref).abs() < 1e-30 && p_huge > 0.0,
        "t_pvalue_two_sided(10, 1e18)={p_huge:e} vs z={z_ref:e}"
    );
    let p_16 = helixx::gwas::t_pvalue_two_sided(1.0, 1e16);
    assert!((p_16 - 0.31731050786291415).abs() < 1e-10);

    // 4. admixture::h_hat / patterson_f2 / patterson_f3 avoid u64 overflow.
    let c_ov = Counts {
        alleles: [u64::MAX, 2, 0, 0],
        complete: 0,
        incomplete: 0,
    };
    let c_ok = Counts {
        alleles: [10, 10, 0, 0],
        complete: 10,
        incomplete: 0,
    };
    assert!(helixx::fstats::h_hat(&c_ov).is_finite());
    assert!(helixx::fstats::patterson_f2(&[c_ov], &[c_ok]).unwrap()[0].is_finite());
    let (f3n, f3d) = helixx::fstats::patterson_f3(&[c_ov], &[c_ok], &[c_ok]).unwrap();
    assert!(f3n[0].is_finite() && f3d[0].is_finite());

    // 5. sfs::watterson_theta handles full 1..=u64::MAX without overflow.
    let theta =
        helixx::sfs::watterson_theta(&[1, 2], &[c_ok, c_ok], 1, u64::MAX, helixx::Callable::All)
            .unwrap();
    assert!(theta.is_finite() && theta > 0.0);

    // 6. ibis::find_ibd validates min_cm_ibd2.
    assert!(
        helixx::ibis::find_ibd(
            &[0, 1, 2, 0],
            &[10, 20],
            2,
            helixx::ibis::IbisOptions {
                min_cm_ibd2: Some(f64::NAN),
                ..Default::default()
            }
        )
        .is_err()
    );
}
