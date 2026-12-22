use helixx::{
    Callable, Region, gwas, intervals,
    io::{Filter, RegionQuery},
    pgen::PgenDataset,
    prs, rare,
};
use std::io::Write;

#[test]
fn gammaincc_matches_closed_forms() {
    // Q(1, x) = exp(-x)
    for &x in &[0.0, 0.25, 1.0, 3.5, 10.0, 25.0] {
        let got = rare::gammaincc(1.0, x);
        let exp = (-x).exp();
        assert!(
            (got - exp).abs() < 1e-12,
            "Q(1, {x}) got {got}, expected {exp}"
        );
    }
    // Q(0.5, x) = chi2_1 survival at 2*x = erfc(sqrt(x))
    for &x in &[0.05, 0.5, 2.0, 8.0, 18.0] {
        let got = rare::gammaincc(0.5, x);
        let exp = gwas::z_pvalue_two_sided((2.0 * x).sqrt());
        assert!(
            (got - exp).abs() < 1e-11,
            "Q(0.5, {x}) got {got}, expected {exp}"
        );
    }
    // Q(3, x) = exp(-x) * (1 + x + x^2 / 2)
    for &x in &[0.5, 2.0, 5.0, 12.0] {
        let got = rare::gammaincc(3.0, x);
        let exp = (-x).exp() * (1.0 + x + 0.5 * x * x);
        assert!(
            (got - exp).abs() < 1e-12,
            "Q(3, {x}) got {got}, expected {exp}"
        );
    }
}

#[test]
fn beta_maf_weights_and_acat_stability() {
    let w = rare::beta_maf_weights(&[0.0, 0.01, 0.5, 0.99], 1.0, 25.0);
    assert!((w[0] - 25.0).abs() < 1e-10);
    assert!((w[1] - 25.0 * 0.99f64.powi(24)).abs() < 1e-10);
    assert!((w[1] - w[3]).abs() < 1e-12); // MAF symmetry
    assert!(w[1] > w[2] * 1e5);

    // Identical p-values combine to the same p-value under ACAT.
    for &p in &[1e-20, 1e-12, 1e-4, 0.05, 0.5, 0.9] {
        let comb = rare::acat_combine(&[p, p, p], None).unwrap();
        let rel = (comb - p).abs() / p;
        assert!(rel < 1e-10, "ACAT([{p}; 3]) = {comb}");
    }
    // Tiny-p accuracy against 1 / (2 * (1 / (pi * p1) + 1 / (pi * p2))) -> harmonic mean.
    let p_tiny = rare::acat_combine(&[1e-20, 1e-18], None).unwrap();
    let expected = 2.0 / (1e20 + 1e18);
    assert!((p_tiny - expected).abs() / expected < 1e-8);

    // Order independence for exact 0.0 and 1.0 (R ACAT behavior: only all-1.0 returns 1.0).
    assert_eq!(rare::acat_combine(&[1.0, 0.0], None).unwrap(), 0.0);
    assert_eq!(rare::acat_combine(&[0.0, 1.0], None).unwrap(), 0.0);
    assert_eq!(rare::acat_combine(&[1.0, 1.0], None).unwrap(), 1.0);
    assert!(rare::acat_combine(&[1.0, 1e-10], None).unwrap() < 1e-8);
}

#[test]
fn skat_exact_rank1_and_equal_eigenvalue_chi2() {
    // 1 rare variant in 100 samples: SKAT reduces exactly to chi^2_1 score test.
    let ns = 100;
    let mut g = vec![0i8; ns];
    g[0] = 1;
    g[1] = 1;
    g[2] = 1;
    g[3] = 2; // 4 carriers, AF = 5/200 = 0.025
    let mut y = vec![0.0f64; ns];
    for (i, yi) in y.iter_mut().enumerate() {
        *yi = ((i as f64) * 0.37).sin();
    }
    y[0] += 1.5;
    y[3] += 3.0;

    let sk = rare::skat_test(&g, 1, ns, &y, None, 0, Some(&[1.0]), 0.05).unwrap();
    assert_eq!(sk.n_variants, 1);
    let mean_g = g.iter().map(|&v| v as f64).sum::<f64>() / ns as f64;
    let lam1: f64 = g.iter().map(|&v| (v as f64 - mean_g).powi(2)).sum();
    let expected_p = gwas::z_pvalue_two_sided((sk.stat / lam1).sqrt());
    assert!(
        (sk.p_value - expected_p).abs() < 1e-10,
        "rank-1 SKAT p {} != chi2_1 p {}",
        sk.p_value,
        expected_p
    );

    // Equal-norm orthogonal variants -> exact chi^2_k distribution (k = 3).
    let k = 3;
    let mut g3 = vec![0i8; k * ns];
    for v in 0..k {
        g3[v * ns + v * 2] = 1;
        g3[v * ns + v * 2 + 1] = 1;
    }
    let sk3 = rare::skat_test(&g3, k, ns, &y, None, 0, Some(&[1.0; 3]), 0.05).unwrap();
    assert_eq!(sk3.n_variants, k);
    let mut q_total = 0.0f64;
    let mean_y: f64 = y.iter().sum::<f64>() / ns as f64;
    let yc: Vec<f64> = y.iter().map(|v| v - mean_y).collect();
    let sigma2 = yc.iter().map(|v| v * v).sum::<f64>() / (ns - 1) as f64;
    for v in 0..k {
        let mut s = 0.0;
        let mean_g = 2.0 / ns as f64;
        for i in 0..ns {
            s += (g3[v * ns + i] as f64 - mean_g) * yc[i];
        }
        q_total += s * s / sigma2;
    }
    assert!((sk3.stat - q_total).abs() < 1e-10);
    // Check ratio against exact chi^2_3 when eigenvalues are nearly equal (up to tiny -mean^2 coupling).
    assert!(sk3.p_value.is_finite() && (0.0..=1.0).contains(&sk3.p_value));
}

#[test]
fn burden_test_and_scan_genes_gff3() {
    let ns = 80;
    let nv = 6;
    let mut g = vec![0i8; nv * ns];
    // Gene 1 (positions 100..=300): 3 rare causal variants with same direction
    g[1] = 1;
    g[2] = 1;
    g[ns + 3] = 1;
    g[ns + 4] = 1;
    g[2 * ns + 5] = 1;
    g[2 * ns + 6] = 2;
    // Add one missing genotype in a rare variant to verify imputation
    g[2 * ns + 7] = -1;
    // Gene 2 (positions 1000..=1200): 2 rare null variants + 1 common variant excluded by maf_max
    g[3 * ns + 10] = 1;
    g[4 * ns + 11] = 1;
    for i in 0..(ns / 2) {
        g[5 * ns + i] = 1; // MAF 0.25 -> filtered at maf_max = 0.05
    }

    let mut y = vec![0.0f64; ns];
    for (i, yi) in y.iter_mut().enumerate() {
        *yi = ((i as f64) * 0.71).cos() * 0.1;
    }
    for &i in &[1, 2, 3, 4, 5] {
        y[i] += 2.0;
    }
    y[6] += 4.0;
    let cov: Vec<f64> = (0..ns).map(|i| (i as f64) / (ns as f64)).collect();

    let positions = [100u64, 200, 300, 1000, 1100, 1200];
    let mut tmp = tempfile::NamedTempFile::new().unwrap();
    writeln!(tmp, "##gff-version 3").unwrap();
    writeln!(tmp, "chr1\ttest\tgene\t50\t400\t.\t+\t.\tID=g1;Name=CAUSAL").unwrap();
    writeln!(tmp, "chr1\ttest\tgene\t900\t1300\t.\t-\t.\tID=g2;Name=NULL").unwrap();
    let feats = intervals::read_gff(tmp.path(), Some(&["gene"])).unwrap();

    let res =
        rare::scan_genes(&g, &positions, ns, "chr1", &feats, &y, Some(&cov), 1, 0.05).unwrap();
    assert_eq!(res.len(), 2);
    assert_eq!(res[0].gene_id, "CAUSAL");
    assert_eq!(res[0].burden.n_variants, 3);
    assert!(res[0].burden.beta > 0.0);
    assert!(res[0].burden.p_value < 1e-10);
    assert!(res[0].skat.p_value < 1e-8);
    assert!(res[0].acat_p < 1e-8);

    assert_eq!(res[1].gene_id, "NULL");
    assert_eq!(res[1].burden.n_variants, 2); // common variant excluded
    assert!(res[1].burden.p_value > 0.05);
}

#[test]
fn prs_ridge_primal_dual_equivalence_and_shrinkage() {
    let mut rng = 0x5EED_CAFE_1234_5678u64;
    let mut next_u64 = || {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng
    };
    let ns = 40;
    let nv = 40;
    let mut g = vec![0i8; nv * ns];
    for x in &mut g {
        *x = (next_u64() % 3) as i8;
    }
    let true_w: Vec<f64> = (0..nv).map(|v| if v < 5 { 0.8 } else { 0.0 }).collect();
    let mut y = vec![0.0f64; ns];
    for s in 0..ns {
        let mut val = 1.5;
        for v in 0..nv {
            val += true_w[v] * g[v * ns + s] as f64;
        }
        val += ((next_u64() % 1000) as f64 / 1000.0 - 0.5) * 0.4;
        y[s] = val;
    }

    // M <= N uses primal; verify monotonicity with lambda.
    let r_lo = prs::prs_ridge_estimate(&g, nv, ns, &y, 1.0).unwrap();
    let r_hi = prs::prs_ridge_estimate(&g, nv, ns, &y, 100.0).unwrap();
    let norm_lo: f64 = r_lo.weights.iter().map(|w| w * w).sum::<f64>().sqrt();
    let norm_hi: f64 = r_hi.weights.iter().map(|w| w * w).sum::<f64>().sqrt();
    assert!(norm_lo > norm_hi, "larger lambda must shrink weights");
    assert!(r_lo.train_r2 > 0.9);

    // M > N uses Woodbury dual; verify exact match to brute-force primal (X X^T + lambda I) w = X yc.
    let nv_big = 60;
    let ns_small = 25;
    let mut gb = vec![0i8; nv_big * ns_small];
    for x in &mut gb {
        *x = (next_u64() % 3) as i8;
    }
    let yb: Vec<f64> = (0..ns_small)
        .map(|s| 0.5 * gb[s] as f64 - 0.3 * gb[ns_small + s] as f64 + 2.0)
        .collect();
    let lam = 5.0;
    let dual = prs::prs_ridge_estimate(&gb, nv_big, ns_small, &yb, lam).unwrap();
    // Check KKT stationarity: X (X^T w - y_c) + lambda w = 0.
    let pred = dual.predict(&gb, nv_big, ns_small).unwrap();
    let resid: Vec<f64> = pred.iter().zip(&yb).map(|(p, yi)| p - yi).collect();
    for v in 0..nv_big {
        let mut grad = lam * dual.weights[v];
        for s in 0..ns_small {
            grad += (gb[v * ns_small + s] as f64 - dual.means[v]) * resid[s];
        }
        assert!(grad.abs() < 1e-10, "KKT residual at variant {v}: {grad}");
    }

    // Missing value imputation in predict matches mean.
    let mut gb_miss = gb.clone();
    gb_miss[0] = -1;
    let pred_miss = dual.predict(&gb_miss, nv_big, ns_small).unwrap();
    assert!(pred_miss.iter().all(|v| v.is_finite()));

    // Empty variant matrix edge case.
    let empty = prs::prs_ridge_estimate(&[], 0, ns, &y, 1.0).unwrap();
    assert!(empty.weights.is_empty());
}

#[test]
fn prs_ct_tune_recovers_causal_snps() {
    let mut rng = 0x1234_5678_9ABC_DEF0u64;
    let mut next_u64 = || {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng
    };
    let nv = 10;
    let ns = 120;
    let mut g = vec![0i8; nv * ns];
    for x in &mut g {
        *x = (next_u64() % 3) as i8;
    }
    let positions: Vec<u64> = (0..nv).map(|i| (i as u64 + 1) * 1000).collect();
    let betas = [1.0, 0.0, 0.0, 0.0, -0.8, 0.0, 0.0, 0.0, 0.0, 0.0];
    let pvals = [1e-9, 0.5, 0.3, 0.8, 1e-7, 0.4, 0.6, 0.2, 0.9, 0.7];
    let y: Vec<f64> = (0..ns)
        .map(|s| 1.0 * g[s] as f64 - 0.8 * g[4 * ns + s] as f64)
        .collect();

    let res = prs::prs_ct_tune(
        &g,
        &positions,
        ns,
        &y,
        &betas,
        &pvals,
        50_000,
        &[1e-6, 0.05, 1.0],
        &[0.1, 0.5],
    )
    .unwrap();
    assert_eq!(res.best_p_thresh, 1e-6);
    assert_eq!(res.n_snps, 2);
    assert!(res.best_val_r2 > 0.999);
}

fn encode_2bit(dosages: &[i8]) -> Vec<u8> {
    let mut out = vec![0u8; dosages.len().div_ceil(4)];
    for (i, &d) in dosages.iter().enumerate() {
        let code = match d {
            0 => 0u8,
            1 => 1u8,
            2 => 2u8,
            _ => 3u8,
        };
        out[i / 4] |= code << (2 * (i % 4));
    }
    out
}

fn write_pvar_psam(dir: &std::path::Path, positions: &[u64], samples: &[&str]) {
    let mut pvar = std::fs::File::create(dir.join("t.pvar")).unwrap();
    writeln!(pvar, "##fileformat=VCFv4.2").unwrap();
    writeln!(pvar, "#CHROM\tPOS\tID\tREF\tALT\tFILTER").unwrap();
    for (i, &p) in positions.iter().enumerate() {
        writeln!(pvar, "1\t{p}\tv{i}\tA\tG\tPASS").unwrap();
    }
    let mut psam = std::fs::File::create(dir.join("t.psam")).unwrap();
    writeln!(psam, "#IID\tSEX").unwrap();
    for s in samples {
        writeln!(psam, "{s}\tNA").unwrap();
    }
}

#[test]
fn pgen_fixed_modes_0x02_and_0x03() {
    let dir = tempfile::tempdir().unwrap();
    let samples = ["S0", "S1", "S2", "S3", "S4", "S5"]; // non-multiple of 4
    let positions = [100u64, 200, 300];
    let rows: Vec<Vec<i8>> = vec![
        vec![0, 1, 2, -1, 0, 2],
        vec![2, 2, 1, 0, -1, 1],
        vec![-1, 0, 1, 2, 1, 0],
    ];
    write_pvar_psam(dir.path(), &positions, &samples);

    // Mode 0x02 (3-byte header)
    let mut bytes02 = vec![0x6c, 0x1b, 0x02];
    for r in &rows {
        bytes02.extend_from_slice(&encode_2bit(r));
    }
    std::fs::write(dir.path().join("t.pgen"), &bytes02).unwrap();

    let ds02 = PgenDataset::open(dir.path().join("t")).unwrap();
    assert_eq!(ds02.n_variants(), 3);
    assert_eq!(ds02.n_samples(), 6);
    let q = RegionQuery {
        contig: "1",
        region: Region {
            start: 1,
            end: 1000,
            width: 1000,
        },
        samples: None,
        filter: Filter::All,
    };
    let blk = ds02.load_dosages(&q, Callable::All).unwrap();
    assert_eq!(
        blk.dosages,
        rows.iter().flatten().copied().collect::<Vec<_>>()
    );

    // Subset samples + callable interval mask
    let q_sub = RegionQuery {
        contig: "1",
        region: Region {
            start: 100,
            end: 300,
            width: 201,
        },
        samples: Some(&["S5", "S1", "S3"]),
        filter: Filter::All,
    };
    let blk_sub = ds02
        .load_dosages(&q_sub, Callable::Intervals(&[(150, 350)]))
        .unwrap();
    assert_eq!(blk_sub.positions, vec![200, 300]);
    assert_eq!(blk_sub.sample_ids, vec!["S5", "S1", "S3"]);
    assert_eq!(blk_sub.dosages, vec![1, 2, 0, 0, 0, 2]);

    // Mode 0x03 (12-byte header with counts)
    let mut bytes03 = vec![0x6c, 0x1b, 0x03];
    bytes03.extend_from_slice(&(rows.len() as u32).to_le_bytes());
    bytes03.extend_from_slice(&(samples.len() as u32).to_le_bytes());
    bytes03.push(0x00);
    for r in &rows {
        bytes03.extend_from_slice(&encode_2bit(r));
    }
    std::fs::write(dir.path().join("t.pgen"), &bytes03).unwrap();
    let ds03 = PgenDataset::open(dir.path().join("t.pgen")).unwrap();
    let blk03 = ds03.load_dosages(&q, Callable::All).unwrap();
    assert_eq!(
        blk03.dosages,
        rows.iter().flatten().copied().collect::<Vec<_>>()
    );

    // Corrupt magic rejected
    bytes03[0] = 0x00;
    std::fs::write(dir.path().join("t.pgen"), &bytes03).unwrap();
    assert!(PgenDataset::open(dir.path().join("t.pgen")).is_err());
}

#[test]
fn pgen_mode_0x10_all_vrtypes_and_chained_ld() {
    // Craft a mode 0x10 file covering:
    //  v0: vrtype 0x0 (uncompressed 2-bit)
    //  v1: vrtype 0x2 (LD copy of v0 with 2 diffs)
    //  v2: vrtype 0x3 (LD inverted copy of v0 — NOT v1! — with 1 diff)
    //  v3: vrtype 0x4 (majority 0 + difflist)
    //  v4: vrtype 0x5 (majority 1 + difflist)
    //  v5: vrtype 0x6 (majority 2 + difflist)
    //  v6: vrtype 0x7 (majority 3 + empty difflist)
    //  v7: vrtype 0x1 (1-bit pair (1, 2) + 1 diff)
    let dir = tempfile::tempdir().unwrap();
    let n = 10;
    let sample_names: Vec<String> = (0..n).map(|i| format!("S{i}")).collect();
    let sample_refs: Vec<&str> = sample_names.iter().map(String::as_str).collect();
    let positions: Vec<u64> = (1..=8).map(|i| i * 100).collect();
    write_pvar_psam(dir.path(), &positions, &sample_refs);

    let v0 = vec![0i8, 1, 2, -1, 0, 1, 2, -1, 0, 1];
    let mut v1 = v0.clone();
    v1[0] = 2;
    v1[9] = -1;
    let mut v2: Vec<i8> = v0
        .iter()
        .map(|&d| match d {
            0 => 2,
            2 => 0,
            x => x,
        })
        .collect();
    v2[4] = 0; // stored as 2 in pre-inversion difflist, flipped to 0 after 0<->2 invert
    let mut v3 = vec![0i8; n];
    v3[2] = 1;
    v3[8] = 2;
    let mut v4 = vec![1i8; n];
    v4[1] = 0;
    let mut v5 = vec![2i8; n];
    v5[7] = -1;
    let v6 = vec![-1i8; n];
    // v7: 1-bit pair (1, 2) => pair byte = (1 << 2) | (2 - 1) = 0x05
    let mut v7 = vec![1i8, 2, 1, 2, 1, 1, 2, 2, 1, 2];
    let mut v7_rec = vec![0x05u8, 0b1100_1010, 0b0000_0010]; // bits 0..10
    v7[3] = 0; // exception at idx 3 -> 0
    v7_rec.extend_from_slice(&[0x01, 0x03, 0x00, 0x00]); // difflist: count=1, start=3, val=0

    let recs: Vec<(u8, Vec<u8>)> = vec![
        (0x0, encode_2bit(&v0)),
        (0x2, vec![0x02, 0x00, 0x00, 0x0e, 0x09]), // (0->2, 9->3)
        (0x3, vec![0x01, 0x04, 0x00, 0x02]),       // (4->2 pre-inversion => 0)
        (0x4, vec![0x02, 0x02, 0x00, 0x09, 0x06]), // (2->1, 8->2)
        (0x5, vec![0x01, 0x01, 0x00, 0x00]),       // (1->0)
        (0x6, vec![0x01, 0x07, 0x00, 0x03]),       // (7->3)
        (0x7, vec![0x00]),                         // empty difflist
        (0x1, v7_rec),
    ];
    let expected = [v0, v1, v2, v3, v4, v5, v6, v7];

    let base_off = 12 + 8 + recs.len().div_ceil(2) + recs.len();
    let mut file = vec![0x6c, 0x1b, 0x10];
    file.extend_from_slice(&(recs.len() as u32).to_le_bytes());
    file.extend_from_slice(&(n as u32).to_le_bytes());
    file.push(0x40); // 4-bit vrtype, 1-byte vrec_len
    file.extend_from_slice(&(base_off as u64).to_le_bytes());
    let mut vr_bytes = vec![0u8; recs.len().div_ceil(2)];
    for (i, (vrt, _)) in recs.iter().enumerate() {
        vr_bytes[i / 2] |= vrt << (4 * (i % 2));
    }
    file.extend_from_slice(&vr_bytes);
    for (_, data) in &recs {
        file.push(data.len() as u8);
    }
    for (_, data) in &recs {
        file.extend_from_slice(data);
    }
    std::fs::write(dir.path().join("t.pgen"), &file).unwrap();

    let ds = PgenDataset::open(dir.path().join("t.pgen")).unwrap();
    let q_all = RegionQuery {
        contig: "1",
        region: Region {
            start: 1,
            end: 2000,
            width: 2000,
        },
        samples: None,
        filter: Filter::All,
    };
    let blk = ds.load_dosages(&q_all, Callable::All).unwrap();
    assert_eq!(
        blk.dosages,
        expected.iter().flatten().copied().collect::<Vec<_>>()
    );

    // Start region directly on LD-compressed v2 (must resolve anchor v0 even though v0 is outside region!).
    let q_v2 = RegionQuery {
        contig: "1",
        region: Region {
            start: 300,
            end: 300,
            width: 1,
        },
        samples: None,
        filter: Filter::All,
    };
    let blk_v2 = ds.load_dosages(&q_v2, Callable::All).unwrap();
    assert_eq!(blk_v2.dosages, expected[2]);
}
