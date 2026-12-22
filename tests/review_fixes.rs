use helixx::{
    admixture::{AdmixtureOptions, admixture_em},
    gwas::{gwas_linear, gwas_logistic},
    ibis::{IbisOptions, find_ibd},
    intervals::{parse_bed, parse_gff},
    ld::{bounded_ld, locate_unlinked, rogers_huff_r, rogers_huff_r_between},
    roh::{RohOptions, roh_mhmm},
    statgen::{ld_clump, maximal_independent_set},
};

#[test]
fn c3_gwas_linear_constant_phenotype_returns_nan() {
    let g = vec![0i8, 1, 2, 0, 1, 2, 0, 1, 2, 0];
    let y = vec![5.0f64; 10];
    let res = gwas_linear(&g, 1, 10, &y, 1, None, 0).unwrap();
    assert_eq!(res.beta[0], 0.0);
    assert_eq!(res.se[0], 0.0);
    assert!(res.t_stat[0].is_nan());
    assert!(res.p_value[0].is_nan());
    assert!(res.lambda_gc(99).is_nan());
}

#[test]
fn h2_h3_h4_gwas_validation_collinear_and_subset_separation() {
    let g = vec![0i8, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2];
    let y_bin = vec![0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0];
    // NaN covariate must return Err (no fake convergence).
    let mut bad_cov = vec![0.0f64; 12];
    bad_cov[0] = f64::NAN;
    assert!(gwas_logistic(&g, 1, 12, &y_bin, Some(&bad_cov), 1, false).is_err());

    // Missing calls leaving only controls (y_sub all 0.0) must return NaN, not finite Firth fit.
    let mut g_ctrl = g.clone();
    for (i, &yi) in y_bin.iter().enumerate() {
        if yi == 1.0 {
            g_ctrl[i] = -1;
        }
    }
    let rl = gwas_logistic(&g_ctrl, 1, 12, &y_bin, None, 0, false).unwrap();
    assert!(rl.beta[0].is_nan());
    assert!(!rl.firth_used[0]);

    // Collinear covariate (constant column 1.0) + missing call in gwas_linear must still succeed.
    let mut g_miss = g.clone();
    g_miss[0] = -1;
    let y: Vec<f64> = g.iter().map(|&x| x as f64 * 0.5 + 1.0).collect();
    let dup_cov = vec![1.0f64; 12];
    let rlin = gwas_linear(&g_miss, 1, 12, &y, 1, Some(&dup_cov), 1).unwrap();
    assert!((rlin.beta[0] - 0.5).abs() < 1e-10);
}

#[test]
fn h5_ld_zero_samples_and_zero_targets_no_panic() {
    assert_eq!(rogers_huff_r(&[], 2, 0).unwrap().len(), 1);
    assert!(rogers_huff_r(&[], 2, 0).unwrap()[0].is_nan());
    assert_eq!(rogers_huff_r_between(&[], &[], 2, 3, 0).unwrap().len(), 6);
    assert!(
        rogers_huff_r_between(&[], &[], 2, 3, 0)
            .unwrap()
            .iter()
            .all(|x| x.is_nan())
    );
    assert!(
        rogers_huff_r_between(&[0; 6], &[], 2, 0, 3)
            .unwrap()
            .is_empty()
    );
    assert!(bounded_ld(&[], &[10, 20], 0, 100, 0.0).unwrap().is_empty());
    assert_eq!(
        locate_unlinked(&[], 2, 0, 2, 1, 0.2).unwrap(),
        vec![true, true]
    );
}

#[test]
fn h7_admixture_max_iter_zero_and_finite_ll() {
    let g = vec![0i8, 1, 2, 2, 1, 0, 0, 2, 1, 1, 0, 2];
    let res = admixture_em(
        &g,
        3,
        4,
        AdmixtureOptions {
            k: 2,
            max_iter: 0,
            tol: 1e-4,
            seed: 1,
            accelerate: true,
        },
    )
    .unwrap();
    assert_eq!(res.iterations, 0);
    assert!(!res.converged);
    assert!(res.log_likelihood.is_finite());
}

#[test]
fn h8_ibis_merges_split_segment_and_counts_tail_errors() {
    // 400 SNPs at 10 kb spacing (4 Mb total). Samples 0 and 1 share identically except for a
    // 3-error burst inside a single 64-SNP block in the middle (SNPs 195..198), leaving two
    // 1.9 Mb halves that individually fail `min_len_bp = 2_500_000` unless merged first.
    let nv = 400usize;
    let ns = 2usize;
    let positions: Vec<u64> = (0..nv).map(|v| (v as u64 + 1) * 10_000).collect();
    let mut dosages = vec![0i8; nv * ns];
    for v in 195..198 {
        dosages[v * ns] = 0;
        dosages[v * ns + 1] = 2;
    }
    let opts = IbisOptions {
        min_len_bp: 2_500_000,
        min_snps: 200,
        error_rate_ibd1: 0.02,
        max_block_errors: 1,
        call_ibd2: false,
        ..IbisOptions::default()
    };
    let segs = find_ibd(&dosages, &positions, ns, opts).unwrap();
    assert_eq!(segs.len(), 1, "expected merged segment across burst");
    assert_eq!(segs[0].n_errors, 3);
    assert!(
        find_ibd(
            &dosages,
            &positions,
            ns,
            IbisOptions {
                error_rate_ibd1: f64::NAN,
                ..opts
            }
        )
        .is_err()
    );

    // Verify tail error is counted when `max_block_errors = 2` and 2 errors fall in block 0.
    let mut d2 = vec![0i8; nv * ns];
    d2[5 * ns + 1] = 2;
    d2[20 * ns + 1] = 2;
    let s2 = find_ibd(
        &d2,
        &positions,
        ns,
        IbisOptions {
            min_len_bp: 1_000_000,
            min_snps: 100,
            max_block_errors: 2,
            error_rate_ibd1: 0.05,
            call_ibd2: false,
            ..IbisOptions::default()
        },
    )
    .unwrap();
    assert_eq!(s2.len(), 1);
    assert_eq!(s2[0].n_errors, 1); // first error excluded by start=6; second error at 20 counted!
}

#[test]
fn h9_intervals_gtf_quoted_and_bed_tab_header() {
    let bed = "track\tname=foo\nbrowser\tposition chr1:1-10\n1\t0\t10\ta\n";
    let ivs = parse_bed(bed).unwrap();
    assert_eq!(ivs.len(), 1);
    assert_eq!(ivs[0].start, 1);

    let gtf =
        "chr1\tsrc\tgene\t1\t100\t.\t+\t.\tgene_id \"G1\"; product \"Na+/K+=ATPase; alpha\";\n";
    let feats = parse_gff(gtf, None).unwrap();
    assert_eq!(feats.len(), 1);
    assert_eq!(feats[0].gene_id(), Some("G1"));
    assert_eq!(feats[0].attr("product"), Some("Na+/K+=ATPase; alpha"));
}

#[test]
fn l2_statgen_nan_thresholds_rejected_and_roh_smoke() {
    assert!(maximal_independent_set(3, &[0.1, 0.1, 0.1], f64::NAN).is_err());
    assert!(ld_clump(&[0.01, 0.02], &[(0, 1, 0.9)], f64::NAN, 0.1, 0.1).is_err());
    // Exact internal gap check: 2 het sites flanking a long hom gap.
    let res = roh_mhmm(
        &[1, 1],
        &[1, 10_000],
        RohOptions {
            phet_roh: 0.001,
            phet_nonroh: &[0.02],
            transition: 1e-4,
            min_roh: 0,
            contig_size: Some(10_000),
        },
    )
    .unwrap();
    assert!(!res.segments.is_empty());
}
