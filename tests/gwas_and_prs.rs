use helixx::{
    gwas::{gwas_linear, gwas_logistic, t_pvalue_two_sided, z_pvalue_two_sided},
    ld::ld_clump,
    prs::prs_score,
    relatedness::{maximal_independent_set, unrelated_from_pairs},
};

#[test]
fn pvalue_distributions_known_values() {
    // Normal: z = 1.9599639845 -> p ≈ 0.05; z = 0 -> p = 1.0; z = 5 -> p ≈ 5.733e-7
    assert!((z_pvalue_two_sided(0.0) - 1.0).abs() < 1e-12);
    assert!((z_pvalue_two_sided(1.959_963_984_540_054) - 0.05).abs() < 1e-10);
    assert!((z_pvalue_two_sided(5.0) - 5.733_031_437_583_866e-7).abs() < 1e-12);
    // Student's t: df = 1 (Cauchy) at t = 1 -> p = 0.5; df = 10 at t = 2.2281389 -> p = 0.05
    assert!((t_pvalue_two_sided(1.0, 1.0) - 0.5).abs() < 1e-12);
    assert!((t_pvalue_two_sided(2.228_138_851_964_938_5, 10.0) - 0.05).abs() < 1e-10);
}

#[test]
fn gwas_linear_exact_recovery_and_missing() {
    let ns = 80usize;
    let nv = 4usize;
    let mut seed = 0xdead_beef_cafe_babeu64;
    let mut next = || -> f64 {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((seed >> 11) as f64) / ((1u64 << 53) as f64)
    };
    let mut dosages = Vec::with_capacity(nv * ns);
    for v in 0..nv {
        for _ in 0..ns {
            if v == 3 {
                dosages.push(1); // monomorphic
            } else {
                let u = next();
                dosages.push(if u < 0.3 {
                    0
                } else if u < 0.8 {
                    1
                } else {
                    2
                });
            }
        }
    }
    // Missing calls in variant 2.
    dosages[2 * ns] = -1;
    dosages[2 * ns + 5] = -1;

    let mut covars = Vec::with_capacity(ns);
    let mut y = Vec::with_capacity(ns * 2);
    for i in 0..ns {
        let c = next() - 0.5;
        covars.push(c);
        // Trait 0: exact signal y = 1.5 + 0.8 * g_0 + 2.0 * c
        y.push(1.5 + 0.8 * (dosages[i] as f64) + 2.0 * c);
        // Trait 1: noisy signal y = -0.3 + 0.4 * g_2 + noise
        y.push(-0.3 + 0.4 * (dosages[2 * ns + i].max(0) as f64) + 0.1 * (next() - 0.5));
    }

    let res = gwas_linear(&dosages, nv, ns, &y, 2, Some(&covars), 1).unwrap();
    assert_eq!(res.df_complete, ns - 3);
    // Exact noiseless recovery on variant 0, trait 0.
    assert!((res.beta[0] - 0.8).abs() < 1e-10);
    assert!(res.se[0] < 1e-10);
    assert_eq!(res.p_value[0], 0.0);
    // Monomorphic variant 3 -> NaN.
    assert!(res.beta[3 * 2].is_nan());
    // Missing-call variant 2, trait 1: n_called = ns - 2 and beta ≈ 0.4.
    assert_eq!(res.n_called[2], (ns - 2) as u64);
    assert!((res.beta[2 * 2 + 1] - 0.4).abs() < 0.05);
    assert!(res.p_value[2 * 2 + 1] < 1e-20);
}

#[test]
fn gwas_logistic_and_firth_separation() {
    let ns = 40usize;
    // Variant 0: well-behaved moderate effect; Variant 1: perfect separation!
    let mut dosages = vec![0i8; 2 * ns];
    let mut y = vec![0.0f64; ns];
    for i in 0..ns {
        let is_case = i >= ns / 2;
        y[i] = if is_case { 1.0 } else { 0.0 };
        dosages[i] = if is_case {
            if i % 3 == 0 { 0 } else { 1 }
        } else if i % 4 == 0 {
            1
        } else {
            0
        };
        dosages[ns + i] = if is_case { 1 } else { 0 };
    }
    let res = gwas_logistic(&dosages, 2, ns, &y, None, 0, false).unwrap();
    assert!(res.beta[0] > 1.0 && res.p_value[0] < 0.05);
    assert!(!res.firth_used[0]);
    // Separated variant must fall back to Firth and yield finite estimates.
    assert!(res.firth_used[1]);
    assert!(res.beta[1].is_finite() && res.beta[1] > 2.0);
    assert!(res.se[1].is_finite() && res.se[1] > 0.0);
    assert!(res.p_value[1] < 1e-3);
}

#[test]
fn unrelated_prs_and_clump() {
    // Star graph: sample 0 related to 1, 2, 3 -> removing 0 keeps {1, 2, 3}.
    let keep = unrelated_from_pairs(4, &[(0, 1), (0, 2), (0, 3)]).unwrap();
    assert_eq!(keep, vec![1, 2, 3]);
    // Condensed matrix for 4 samples: (0,1)=0.2, (0,2)=0.0, (0,3)=0.0, (1,2)=0.2, (1,3)=0.0, (2,3)=0.0
    // Sample 1 has degree 2 -> removed first -> keeps {0, 2, 3}.
    let rel = [0.2, 0.0, 0.0, 0.2, 0.0, 0.0];
    assert_eq!(
        maximal_independent_set(4, &rel, 0.1).unwrap(),
        vec![0, 2, 3]
    );

    // PRS with and without mean imputation.
    let g = vec![0i8, 1, 2, -1, 2, 0, 1, 1];
    let w = [1.5, -0.5];
    // Variant 0 mean over [0,1,2] = 1.0 -> imputed missing = 1.0 * 1.5 = 1.5
    let s_no = prs_score(&g, 2, 4, &w, false).unwrap();
    let s_imp = prs_score(&g, 2, 4, &w, true).unwrap();
    assert_eq!(s_no, vec![-1.0, 1.5, 2.5, -0.5]);
    assert_eq!(s_imp, vec![-1.0, 1.5, 2.5, 1.0]);

    // LD clumping: variant 2 is top hit, absorbs variant 1 (r2=0.9), leaves variant 0 (r2=0.05).
    let pvals = [1e-6, 1e-4, 1e-9, 0.5];
    let edges = [(0, 2, 0.05), (1, 2, 0.9), (2, 3, 0.95)];
    let clumps = ld_clump(&pvals, &edges, 1e-5, 1e-2, 0.5).unwrap();
    assert_eq!(clumps.len(), 2);
    assert_eq!(clumps[0].index, 2);
    assert_eq!(clumps[0].members, vec![1]);
    assert_eq!(clumps[1].index, 0);
    assert!(clumps[1].members.is_empty());
}
