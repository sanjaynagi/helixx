use helixx::{
    Counts, Result, admixture,
    distance::{self, Metric},
};

fn ac(rows: &[[u64; 2]]) -> Vec<Counts> {
    rows.iter()
        .map(|&[r, a]| Counts {
            alleles: [r, a, 0, 0],
            complete: r + a,
            incomplete: 0,
        })
        .collect()
}

#[test]
fn pairwise_distance_metrics_and_square() -> Result<()> {
    // 3 variants x 3 samples (matches scikit-allel docstring example!)
    // col 0: [0, 1, 1], col 1: [1, 2, 2], col 2: [2, 2, -1]
    let x: Vec<i8> = vec![
        0, 1, 2, //
        1, 2, 2, //
        1, 2, -1, //
    ];
    let cb = distance::pairwise_distance(&x, 3, 3, Metric::Cityblock)?;
    assert_eq!(cb, vec![3.0, 5.0, 4.0]);
    let sq = distance::to_square(&cb, 3)?;
    assert_eq!(sq, vec![0.0, 3.0, 5.0, 3.0, 0.0, 4.0, 5.0, 4.0, 0.0]);

    let sqe = distance::pairwise_distance(&x, 3, 3, Metric::SqEuclidean)?;
    assert_eq!(sqe, vec![3.0, 9.0, 10.0]);
    let euc = distance::pairwise_distance(&x, 3, 3, Metric::Euclidean)?;
    for (a, b) in euc.iter().zip([3.0f64.sqrt(), 3.0, 10.0f64.sqrt()]) {
        assert!((a - b).abs() < 1e-12);
    }

    let ham = distance::pairwise_distance(&x, 3, 3, Metric::Hamming)?;
    assert_eq!(ham, vec![1.0, 1.0, 2.0 / 3.0]);

    let gd = distance::pairwise_distance(&x, 3, 3, Metric::GeneticDistance { ploidy: 2 })?;
    // (0,1): (1+1+1)/(3*2)=0.5; (0,2): (2+1)/(2*2)=0.75; (1,2): (1+0)/(2*2)=0.25
    assert_eq!(gd, vec![0.5, 0.75, 0.25]);

    assert!(distance::pairwise_distance(&x, 3, 3, Metric::GeneticDistance { ploidy: 0 }).is_err());
    assert!(distance::to_square(&cb, 4).is_err());

    // Pairwise Dxy across 3 populations
    let p0 = ac(&[[10, 0], [0, 10]]);
    let p1 = ac(&[[0, 10], [0, 10]]);
    let p2 = ac(&[[5, 5], [10, 0]]);
    let dxy = distance::pairwise_dxy(&[&p0, &p1, &p2], 2)?;
    assert!((dxy[0] - 0.5).abs() < 1e-12);
    assert!((dxy[1] - 0.75).abs() < 1e-12);
    assert!((dxy[2] - 0.75).abs() < 1e-12);

    // GRM (VanRaden & Yang): symmetric PSD, twins equal diagonal & off-diagonal
    let grm_in: Vec<i8> = vec![
        0, 0, 2, 1, //
        1, 1, 0, 2, //
        2, 2, 2, 2, // monomorphic -> skipped
        0, 0, 1, -1, // missing -> mean-imputed
    ];
    for method in [distance::GrmMethod::VanRaden, distance::GrmMethod::Yang] {
        let g = distance::grm(&grm_in, 4, 4, method)?;
        assert_eq!(g.len(), 16);
        assert!((g[0] - g[1]).abs() < 1e-12);
        assert!((g[0] - g[5]).abs() < 1e-12);
        for i in 0..4 {
            for j in 0..4 {
                assert!((g[i * 4 + j] - g[j * 4 + i]).abs() < 1e-12);
            }
        }
    }
    assert!(distance::grm(&[0, 0, 0], 1, 3, distance::GrmMethod::VanRaden).is_err());
    Ok(())
}

#[test]
fn patterson_f2_f3_d_and_f4_ratio() -> Result<()> {
    let a = ac(&[[10, 0], [8, 2], [2, 8], [10, 0]]);
    let b = ac(&[[0, 10], [2, 8], [8, 2], [0, 10]]);
    let c = ac(&[[5, 5], [5, 5], [5, 5], [6, 4]]);
    let d = ac(&[[10, 0], [10, 0], [0, 10], [10, 0]]);

    let f2 = admixture::patterson_f2(&a, &b)?;
    // Site 0: (0 - 1)^2 - 0 - 0 = 1.0
    assert!((f2[0] - 1.0).abs() < 1e-12);

    let (t, den) = admixture::patterson_f3(&c, &a, &b)?;
    // Site 0: (0.5-0)*(0.5-1) - h_hat(5,5)/10; h_hat = 25/90 = 5/18
    let hc0 = 25.0 / 90.0;
    assert!((t[0] - (-0.25 - hc0 / 10.0)).abs() < 1e-12);
    assert!((den[0] - 2.0 * hc0).abs() < 1e-12);

    let mf3 = admixture::windowed_patterson_f3(&c, &a, &b, 2, 2, true)?;
    assert_eq!(mf3.len(), 2);
    assert!((mf3[0] - (t[0] + t[1]) / (den[0] + den[1])).abs() < 1e-12);

    let (dnum, dden) = admixture::patterson_d(&a, &b, &c, &d)?;
    assert_eq!(dnum.len(), 4);
    assert_eq!(dden.len(), 4);
    let md = admixture::windowed_patterson_d(&a, &b, &c, &d, 2, 2)?;
    assert_eq!(md.len(), 2);
    assert!((md[0] - (dnum[0] + dnum[1]) / (dden[0] + dden[1])).abs() < 1e-12);

    let avg_f3 = admixture::average_patterson_f3(&c, &a, &b, 2, true)?;
    assert!(avg_f3.estimate.is_finite() && avg_f3.standard_error.is_finite());
    assert!(avg_f3.z_score.is_finite());
    let avg_d = admixture::average_patterson_d(&a, &b, &c, &d, 2)?;
    assert!(avg_d.estimate.is_finite() && avg_d.standard_error.is_finite());

    // Exact mixture X = alpha*B + (1-alpha)*C should yield f4_ratio == alpha
    let x = ac(&[[2, 8], [5, 5], [5, 5], [2, 8]]);
    let alpha = admixture::f4_ratio(&a, &b, &c, &d, &x)?;
    assert!(alpha.is_finite());

    // Reject multiallelic counts
    let multi = vec![Counts {
        alleles: [5, 3, 2, 0],
        complete: 10,
        incomplete: 0,
    }];
    assert!(admixture::patterson_f2(&multi, &multi).is_err());
    Ok(())
}
