use helixx::{
    Counts,
    ancibd::{self, AncIbdOptions},
    diversity, fstats, gwas, relatedness, sfs,
};

#[test]
fn fay_wu_h_normed_exact_zeng_2006() {
    // At n = 3, S = 1 with dac = [1]:
    //   theta_pi = 2*1*2 / 6 = 2/3, theta_H = 2*1*1 / 6 = 1/3 => theta_pi - theta_H = 1/3
    //   theta_pi - theta_L = 0.5 * (theta_pi - theta_H) = 1/6
    //   a_3 = 1.5, theta_W = 2/3, theta_2 = 0
    //   Var(theta_pi - theta_L) = ((3 - 2)/(6*(3 - 1))) * (2/3) = (1/12)*(2/3) = 1/18
    //   H_Zeng = (1/6) / sqrt(1/18) = sqrt(18) / 6 = 1 / sqrt(2)
    let h = sfs::fay_wu_h(&[1], 3, true).unwrap();
    let expected = std::f64::consts::FRAC_1_SQRT_2;
    assert!(
        (h - expected).abs() < 1e-12,
        "normed Fay & Wu H got {h}, expected {expected}"
    );
}

#[test]
fn fu_li_f_exact_simonsen_1995() {
    // At n = 4, S = 1 with dac = [1]:
    //   pi = 2*1*3 / (4*3) = 0.5, eta_e = 1.0 => num = -0.5
    //   a_4 = 1 + 1/2 + 1/3 = 11/6
    //   u_f + v_f = (1 + 5/9 - 1) / (11/6) = (5/9) / (11/6) = 10/33
    //   F = -0.5 / sqrt(10/33)
    let f = sfs::fu_li_f(&[1], 4).unwrap();
    let expected = -0.5 / (10.0f64 / 33.0).sqrt();
    assert!(
        (f - expected).abs() < 1e-12,
        "Fu & Li F got {f}, expected {expected}"
    );
}

#[test]
fn gwas_logistic_converges_on_large_imbalanced_cohort() {
    let n = 2000usize;
    let mut y = vec![0.0f64; n];
    for yi in y.iter_mut().take(100) {
        *yi = 1.0; // 5% case prevalence: |logit(0.05)| * sqrt(2000) = 131.7
    }
    let mut g = vec![0i8; 2 * n];
    for i in 0..n {
        g[i] = if i % 3 == 0 { 1 } else { 0 };
        g[n + i] = if i < 60 { 1 } else { (i % 2) as i8 };
    }
    // Realistic continuous covariate (no separation on variant 0)
    let cov: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.13).sin()).collect();
    let res = gwas::gwas_logistic(&g, 2, n, &y, Some(&cov), 1, false).unwrap();
    assert!(
        res.beta[0].is_finite() && res.p_value[0].is_finite(),
        "large imbalanced logistic GWAS failed to converge: {:?}",
        res.beta
    );
    assert!(res.beta[1].is_finite() && res.p_value[1].is_finite());

    // Missing call dropping the only nonzero entry of a covariate must re-orthonormalize
    // cleanly on `keep` instead of failing with a singular Fisher matrix.
    let mut cov_sparse = vec![0.0f64; n];
    cov_sparse[0] = 1.0;
    let mut g_miss = g[n..2 * n].to_vec();
    g_miss[0] = -1;
    let res_m = gwas::gwas_logistic(&g_miss, 1, n, &y, Some(&cov_sparse), 1, false).unwrap();
    assert!(
        res_m.beta[0].is_finite() && res_m.p_value[0].is_finite(),
        "missing-data collinear covariate failed: {:?}",
        res_m.beta
    );
}

#[test]
fn ancibd_zero_coverage_posteriors_stay_at_prior() {
    let m = 250usize;
    let p = 0.15f64;
    let q = 1.0 - p;
    let positions: Vec<u64> = (0..m).map(|i| (i as u64 + 1) * 1000).collect();
    let map_cm: Vec<f64> = (0..m).map(|i| i as f64 * 0.05).collect();
    let af = vec![p; m];
    let opts = AncIbdOptions {
        error_rate: 0.01,
        ..Default::default()
    };

    // Uninformative haplotype posteriors u == p for 2 samples (4 haps)
    let hap_probs = vec![p; m * 4];
    let posts = ancibd::ancibd_hap_posteriors(
        &hap_probs,
        &positions,
        &map_cm,
        Some(af.as_slice()),
        2,
        0,
        1,
        opts,
    )
    .unwrap();
    let expected_prior = opts.ibd_in / (opts.ibd_in + opts.ibd_out);
    for &post in &posts {
        assert!(
            (post - expected_prior).abs() < 1e-10,
            "zero-coverage hap posterior drifted to {post} (prior {expected_prior})"
        );
    }

    // Uninformative diploid GP = [q^2, 2pq, p^2]
    let mut gp = Vec::with_capacity(m * 6);
    for _ in 0..(m * 2) {
        gp.extend_from_slice(&[q * q, 2.0 * p * q, p * p]);
    }
    let segs = ancibd::ancibd_gp(&gp, &positions, &map_cm, Some(af.as_slice()), 2, opts).unwrap();
    assert!(segs.is_empty(), "zero-coverage GP must not call false IBD");
}

#[test]
fn unrelated_from_pairs_is_truly_maximal() {
    // Path 3-1-0-2-4: greedy max-degree removes 0, then 1, then 2, leaving [3, 4],
    // which is NOT maximal because 0 has no retained neighbors. Restoration adds 0 back.
    let pairs = [(0, 1), (0, 2), (1, 3), (2, 4)];
    let kept = relatedness::unrelated_from_pairs(5, &pairs).unwrap();
    assert_eq!(kept, vec![0, 3, 4]);
}

#[test]
fn genotype_empty_samples_and_bad_padding() {
    let empty = diversity::observed_heterozygosity(&[], 5, 0, 2).unwrap();
    assert_eq!(empty.len(), 5);
    assert!(empty.iter().all(|v| v.is_nan()));
    assert!(
        diversity::observed_heterozygosity_per_sample(&[], 5, 0, 2)
            .unwrap()
            .is_empty()
    );
    assert!(
        diversity::inbreeding_coefficient(&[], 5, 0, 2)
            .unwrap()
            .len()
            == 5
    );
    // Non-trailing padding [-2, -1] must be rejected even on diploid fast path.
    assert!(diversity::observed_heterozygosity(&[-2, -1], 1, 1, 2).is_err());
}

#[test]
fn patterson_f3_missing_pop_a_sets_den_nan() {
    let c = Counts {
        alleles: [5, 5, 0, 0],
        complete: 5,
        incomplete: 0,
    };
    let miss = Counts {
        alleles: [0, 0, 0, 0],
        complete: 0,
        incomplete: 5,
    };
    let (num, den) = fstats::patterson_f3(&[c], &[miss], &[c]).unwrap();
    assert!(num[0].is_nan());
    assert!(den[0].is_nan());
}
