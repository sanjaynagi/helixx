use helixx::{
    Callable, Counts, Result, diversity, ld,
    pca::{self, Scaler},
    selection::{self, XpehhOptions},
    sfs,
};

fn counts_from_rows(rows: &[[u64; 4]]) -> Vec<Counts> {
    rows.iter()
        .map(|&alleles| Counts {
            alleles,
            complete: 0,
            incomplete: 0,
        })
        .collect()
}

#[test]
fn sfs_watterson_tajima_and_jackknife() -> Result<()> {
    assert_eq!(sfs::sfs(&[0, 1, 1, 3, 4], Some(4))?, vec![1, 2, 0, 1, 1]);
    assert!(sfs::sfs(&[5], Some(4)).is_err());
    assert_eq!(
        sfs::sfs_folded(&[[4, 0], [3, 1], [2, 2], [1, 3], [0, 4]], Some(4))?,
        vec![2, 2, 1]
    );
    assert_eq!(
        sfs::sfs_scaled(&[1, 2, 2], Some(4))?,
        vec![0.0, 1.0, 4.0, 0.0, 0.0]
    );
    assert_eq!(
        sfs::sfs_folded_scaled(&[[4, 0], [3, 1], [2, 2]], Some(4))?,
        vec![0.0, 0.75, 1.0]
    );

    // Matches scikit-allel docstring example for watterson_theta (0.10557184750733138)
    let ac = counts_from_rows(&[
        [4, 0, 0, 0],
        [3, 1, 0, 0],
        [2, 2, 0, 0],
        [1, 3, 0, 0],
        [0, 4, 0, 0],
        [2, 1, 1, 0],
        [1, 2, 1, 0],
        [1, 1, 0, 0],
        [0, 0, 0, 0],
    ]);
    let pos = [2, 4, 7, 14, 15, 18, 19, 25, 27];
    let theta = sfs::watterson_theta(&pos, &ac, 1, 31, Callable::All)?;
    assert!((theta - 0.10557184750733138).abs() < 1e-12);
    let masked = sfs::watterson_theta(&pos, &ac, 1, 31, Callable::Intervals(&[(1, 10)]))?;
    assert!(masked.is_finite());

    let td = sfs::tajima_d(&ac, 3);
    assert!(td.is_finite());
    let moving = sfs::windowed_tajima_d(&ac, 4, 2, 2)?;
    assert_eq!(moving.len(), 3);
    for (i, &val) in moving.iter().enumerate() {
        let direct = sfs::tajima_d(&ac[i * 2..i * 2 + 4], 2);
        if direct.is_nan() {
            assert!(val.is_nan());
        } else {
            assert!((val - direct).abs() < 1e-12);
        }
    }

    let jk = sfs::block_jackknife(&[1.0, 2.0, 3.0, 4.0])?;
    assert!((jk.estimate - 2.5).abs() < 1e-12);
    assert!((jk.mean - 2.5).abs() < 1e-12);
    assert!(jk.bias.abs() < 1e-12);
    let jkr = sfs::block_jackknife_ratio(&[2.0, 3.0, 5.0], &[4.0, 6.0, 10.0])?;
    assert!((jkr.estimate - 0.5).abs() < 1e-12);
    assert!(jkr.standard_error.abs() < 1e-12);
    assert!(sfs::block_jackknife(&[1.0]).is_err());
    Ok(())
}

#[test]
fn heterozygosity_and_weir_cockerham() -> Result<()> {
    let calls: Vec<i8> = vec![
        0, 0, 0, 1, 1, 1, // het=1/3
        0, 1, 1, -1, -1, -1, // het=1/1
        -1, -1, -1, -1, -1, -1, // NaN
        0, 2, 1, 0, 1, 2, // het=3/3
    ];
    let ho = diversity::observed_heterozygosity(&calls, 4, 3, 2)?;
    assert!((ho[0] - 1.0 / 3.0).abs() < 1e-12);
    assert!((ho[1] - 1.0).abs() < 1e-12);
    assert!(ho[2].is_nan());
    assert!((ho[3] - 1.0).abs() < 1e-12);

    let hs = diversity::observed_heterozygosity_per_sample(&calls, 4, 3, 2)?;
    assert!((hs[0] - 2.0 / 3.0).abs() < 1e-12);
    assert!((hs[1] - 1.0).abs() < 1e-12);
    assert!((hs[2] - 0.5).abs() < 1e-12);

    let wc_calls: Vec<i8> = vec![
        0, 0, 0, 0, 1, 1, 1, 1, // fixed difference -> FST = 1.0
        0, 1, 0, 1, 0, 1, 0, 1, // identical hets
    ];
    let wc = diversity::weir_cockerham_fst(&wc_calls, 2, 4, &[&[0, 1], &[2, 3]], 1)?;
    assert!((wc.site_fst(0) - 1.0).abs() < 1e-12);
    assert!(wc.site_fst(1) <= 0.0);
    assert!(wc.fst().is_finite());
    assert!(diversity::weir_cockerham_fst(&wc_calls, 2, 4, &[&[0, 1]], 1).is_err());
    Ok(())
}

#[test]
fn rogers_huff_and_bounded_ld() -> Result<()> {
    let gn: Vec<i8> = vec![
        0, 2, 0, // row 0
        0, 2, 0, // row 1 (r=1 with 0)
        2, 0, 2, // row 2 (r=-1 with 0,1)
        0, 1, -1, // row 3 (missing last sample)
    ];
    let r = ld::rogers_huff_r(&gn, 4, 3)?;
    assert_eq!(r.len(), 6);
    for (actual, expected) in r.iter().zip([1.0, -1.0, 1.0, -1.0, 1.0, -1.0]) {
        assert!((actual - expected).abs() < 1e-12);
    }
    let between = ld::rogers_huff_r_between(&gn[..6], &gn[6..], 2, 2, 3)?;
    assert_eq!(between.len(), 4);
    assert!((between[0] + 1.0).abs() < 1e-12);
    assert!((between[1] - 1.0).abs() < 1e-12);

    let pairs = ld::bounded_ld(&gn, &[10, 20, 500, 510], 3, 20, 0.5)?;
    assert_eq!(pairs.len(), 2);
    assert_eq!((pairs[0].i, pairs[0].j, pairs[0].distance), (0, 1, 10));
    assert_eq!((pairs[1].i, pairs[1].j, pairs[1].distance), (2, 3, 10));
    Ok(())
}

#[test]
fn garud_pbs_ehh_and_xpehh() -> Result<()> {
    // 4 variants x 4 haplotypes: unique counts [2, 1, 1] -> f=[0.5, 0.25, 0.25]
    let h: Vec<i8> = vec![
        0, 0, 0, 1, //
        0, 0, 1, 0, //
        0, 0, 0, 0, //
        1, 1, 1, 1, //
    ];
    let g = selection::garud_h(&h, 4, 4)?;
    assert!((g.h1 - 0.375).abs() < 1e-12);
    assert!((g.h12 - 0.625).abs() < 1e-12);
    assert!((g.h123 - 1.0).abs() < 1e-12);
    assert!((g.h2_h1 - (0.125 / 0.375)).abs() < 1e-12);

    let mg = selection::windowed_garud_h(&h, 4, 4, 2, 1)?;
    assert_eq!(mg.len(), 3);
    assert_eq!(mg[0], selection::garud_h(&h[..8], 2, 4)?);

    // Unphased diploid dosage analog Garud G
    let d: Vec<i8> = vec![
        0, 0, 2, 1, //
        0, 0, 1, 2, //
    ];
    let gg = selection::garud_g(&d, 2, 4)?;
    assert!((gg.g1 - 0.375).abs() < 1e-12);
    assert!((gg.g12 - 0.625).abs() < 1e-12);
    assert!((gg.g123 - 1.0).abs() < 1e-12);
    assert!((gg.g2_g1 - (0.125 / 0.375)).abs() < 1e-12);
    assert_eq!(selection::windowed_garud_g(&d, 2, 4, 2, 1)?, vec![gg]);

    // PBS: ac2 and ac3 share a segregating site with equal allele freqs (fst23 = 0 -> t23 = 0)
    let ac1 = counts_from_rows(&[[0, 10, 0, 0], [0, 10, 0, 0]]);
    let ac2 = counts_from_rows(&[[9, 1, 0, 0], [9, 1, 0, 0]]);
    let ac3 = counts_from_rows(&[[9, 1, 0, 0], [9, 1, 0, 0]]);
    let p_raw = selection::pbs(&ac1, &ac2, &ac3, 2, 2, false)?;
    let p_norm = selection::pbs(&ac1, &ac2, &ac3, 2, 2, true)?;
    let pa = 0.0;
    let pb = 2.0 * 9.0 * 1.0 / (10.0 * 9.0);
    let d12 = 0.9;
    let f12: f64 = (d12 - 0.5 * (pa + pb)) / d12;
    let expected_t = -(1.0 - f12).ln();
    assert!((p_raw[0] - expected_t).abs() < 1e-12);
    assert!((p_norm[0] - expected_t / (1.0 + expected_t)).abs() < 1e-12);

    // EHH decay
    let hehh: Vec<i8> = vec![0, 0, 1, 1, 0, 0, 0, 1, 0, 1, 0, 1];
    let e = selection::ehh_decay(&hehh, 3, 4, false)?;
    assert!((e[0] - 1.0 / 3.0).abs() < 1e-12);
    assert!((e[1] - 1.0 / 6.0).abs() < 1e-12);
    assert_eq!(e[2], 0.0);
    assert_eq!(selection::ehh_decay(&hehh, 3, 4, true)?.len(), 2);

    // XP-EHH
    let h1: Vec<i8> = vec![0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 1, 1, 0, 1, 1, 1];
    let h2: Vec<i8> = vec![0, 0, 1, 1, 0, 1, 0, 1, 0, 1, 1, 0, 1, 0, 1, 0];
    let xp = selection::xpehh(
        &h1,
        &h2,
        4,
        4,
        &[10, 20, 40, 80],
        XpehhOptions {
            include_edges: true,
            ..Default::default()
        },
    )?;
    for (actual, expected) in xp.iter().zip([
        2.3513752571634776,
        1.0986122886681098,
        0.5108256237659907,
        0.8109302162163288,
    ]) {
        assert!((actual - expected).abs() < 1e-12, "{actual} vs {expected}");
    }
    Ok(())
}

#[test]
fn xpehh_stops_at_exact_min_ehh_boundary() -> Result<()> {
    // 4 haplotypes => C(4,2) = 6 pairs, so [0,0,0,1] yields EHH = 3/6 = 0.5 exactly.
    // With min_ehh = 0.5, integration must stop AT step 1 (<= min_ehh), so variant 2
    // must have zero effect on iHH centered at variant 0.
    let h1_a: Vec<i8> = vec![
        0, 0, 0, 0, // var 0: EHH = 1.0
        0, 0, 0, 1, // var 1: EHH = 3/6 = 0.5 (exact min_ehh)
        0, 0, 1, 1, // var 2: EHH = 1/6
    ];
    let h1_b: Vec<i8> = vec![
        0, 0, 0, 0, // var 0: EHH = 1.0
        0, 0, 0, 1, // var 1: EHH = 3/6 = 0.5 (exact min_ehh)
        0, 1, 2, 3, // var 2: EHH = 0.0
    ];
    let h2: Vec<i8> = vec![
        0, 0, 0, 0, //
        0, 0, 0, 0, //
        0, 0, 0, 1, //
    ];
    let opts = XpehhOptions {
        min_ehh: 0.5,
        include_edges: true,
        ..Default::default()
    };
    let pos = [0, 10, 100];
    let xp_a = selection::xpehh(&h1_a, &h2, 4, 4, &pos, opts)?;
    let xp_b = selection::xpehh(&h1_b, &h2, 4, 4, &pos, opts)?;
    assert_eq!(xp_a[0], xp_b[0]);
    // Core variant with EHH == min_ehh also yields iHH = 0.0 (both directions stop immediately).
    let h1_core_eq: Vec<i8> = vec![0, 0, 0, 1, 0, 0, 0, 1];
    let h2_core_eq: Vec<i8> = vec![0, 0, 0, 0, 0, 0, 0, 1];
    let xp_core = selection::xpehh(
        &h1_core_eq,
        &h2_core_eq,
        4,
        4,
        &[0, 10],
        XpehhOptions {
            min_ehh: 0.5,
            include_edges: true,
            ..Default::default()
        },
    )?;
    assert!(xp_core[0].is_infinite() && xp_core[0].is_sign_negative());
    Ok(())
}

#[test]
fn hwe_exact_test_matches_shifted_mode_at_mid() {
    // Regression test: for (499, 250, 251), mid rounds to 499 while the true mode is 501
    // (p[501] = 1.001996 > p[499] = 1.0), so obs_hets == mid must NOT shortcut to 1.0.
    let p = helixx::diversity::hwe_exact_test(499, 250, 251);
    assert!(
        (p - 0.9496192093037757).abs() < 1e-12,
        "expected 0.9496192093037757, got {p}"
    );
    // Also check large-N biobank counts don't allocate or overflow.
    let p_1m = helixx::diversity::hwe_exact_test(500_000 - 200, 250_100, 250_100);
    assert!(p_1m > 0.0 && p_1m < 1.0, "unexpected 1M HWE p={p_1m}");
}

#[test]
fn pca_exact_and_randomized() -> Result<()> {
    // 6 variants x 5 samples (both branches: n_samples <= n_variants and transposed)
    let gn = vec![
        0.0, 0.0, 1.0, 2.0, 2.0, //
        2.0, 2.0, 1.0, 0.0, 0.0, //
        0.0, 1.0, 1.0, 1.0, 2.0, //
        1.0, 0.0, 2.0, 0.0, 1.0, //
        0.0, 0.0, 0.0, 2.0, 2.0, //
        2.0, 1.0, 0.0, 1.0, 0.0, //
    ];
    let res = pca::pca(&gn, 6, 5, 3, Scaler::Patterson { ploidy: 2.0 })?;
    let rres = pca::randomized_pca(&gn, 6, 5, 3, 5, 42, Scaler::Patterson { ploidy: 2.0 })?;
    assert_eq!(res.coords.len(), 15);
    assert_eq!(res.components.len(), 18);
    // Transform must reproduce training coords
    let proj = res.transform(&gn, 6, 5)?;
    for (&a, &b) in res.coords.iter().zip(&proj) {
        assert!((a - b).abs() < 1e-10);
    }
    // Exact and randomized explained variance ratios agree closely
    for (&a, &b) in res
        .explained_variance_ratio
        .iter()
        .zip(&rres.explained_variance_ratio)
    {
        assert!((a - b).abs() < 1e-8);
    }
    // Monomorphic variant rejected under Patterson scaler
    let mono = vec![0.0; 5];
    assert!(pca::pca(&mono, 1, 5, 1, Scaler::default()).is_err());
    // Tall vs wide Gram branch equivalence
    let res_wide = pca::pca(&gn[..20], 4, 5, 3, Scaler::Standard)?;
    assert_eq!(res_wide.coords.len(), 15);
    let proj_wide = res_wide.transform(&gn[..20], 4, 5)?;
    for (&a, &b) in res_wide.coords.iter().zip(&proj_wide) {
        assert!((a - b).abs() < 1e-10);
    }
    Ok(())
}
