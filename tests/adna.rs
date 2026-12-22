use helixx::{
    Counts,
    adna::{ReadDegree, pmr_pseudohaploid, qp_dstat, qp_f3, read_relatedness},
};

fn biallelic(n0: u64, n1: u64) -> Counts {
    Counts {
        alleles: [n0, n1, 0, 0],
        complete: (n0 + n1) / 2,
        incomplete: 0,
    }
}

#[test]
fn pmr_and_read_classify_degrees_with_missing() {
    // 200 SNPs x 5 pseudo-haploid samples:
    // - (0, 1): identical (0% mismatch)
    // - (0, 2): 1st-degree (~0.75 * P0 where P0 = 0.5 -> ~0.375 mismatch)
    // - (0, 3): 2nd-degree (~0.875 * P0 -> ~0.4375 mismatch)
    // - rest: unrelated (~0.5 mismatch)
    let nv = 256usize;
    let ns = 5usize;
    let mut calls = vec![0i8; nv * ns];
    for v in 0..nv {
        let base = (v % 2) as i8;
        let alt = 1 - base;
        calls[v * ns] = base;
        calls[v * ns + 1] = base;
        calls[v * ns + 2] = if v % 8 < 3 { alt } else { base }; // 0.375
        calls[v * ns + 3] = if v % 16 < 7 { alt } else { base }; // 0.4375
        calls[v * ns + 4] = if v % 4 < 2 { alt } else { base }; // 0.50
    }
    // Inject missing calls into sample 1.
    calls[0] = -1;
    calls[ns + 1] = -1;

    let (pmr, cnt) = pmr_pseudohaploid(&calls, nv, ns).unwrap();
    assert_eq!(pmr.len(), ns * (ns - 1) / 2);
    assert_eq!(cnt[0], (nv - 2) as u64);
    assert_eq!(pmr[0], 0.0);
    assert!((pmr[1] - 0.375).abs() < 0.01);
    assert!((pmr[2] - 0.4375).abs() < 0.01);

    let read = read_relatedness(ns, &pmr, &cnt, Some(0.5), 100).unwrap();
    assert_eq!(read.pairs[0].degree, ReadDegree::Identical);
    assert_eq!(read.pairs[1].degree, ReadDegree::FirstDegree);
    assert_eq!(read.pairs[2].degree, ReadDegree::SecondDegree);
    assert_eq!(read.pairs[3].degree, ReadDegree::Unrelated);

    // Invalid value (> 1) rejected.
    assert!(pmr_pseudohaploid(&[0, 2, 1, 0], 2, 2).is_err());
    // Auto-estimated P0 works when p0_ref = None.
    let read_auto = read_relatedness(ns, &pmr, &cnt, None, 100).unwrap();
    assert!(read_auto.p0 > 0.3 && read_auto.p0 < 0.55);
}

#[test]
fn qp_dstat_and_qp_f3_jackknife_detect_introgression() {
    // 5 genomic blocks of 5 Mbp each, 10 sites per block.
    // Strong ABBA excess (B shares derived allele with C) -> positive D?
    // Check sign: D = (pA - pB)(pC - pD) = (0 - 1)(1 - 0) = -1.0 (ABBA)!
    let mut positions = Vec::new();
    let (mut aca, mut acb, mut acc, mut acd) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for blk in 0..5u64 {
        for s in 0..10u64 {
            positions.push(blk * 5_000_000 + s * 100_000 + 1);
            aca.push(biallelic(100, 0));
            acb.push(biallelic(0, 100));
            acc.push(biallelic(0, 100));
            acd.push(biallelic(100, 0));
        }
    }
    let d = qp_dstat(&positions, &aca, &acb, &acc, &acd, 5_000_000).unwrap();
    assert_eq!(d.n_sites, 50);
    assert_eq!(d.n_blocks, 5);
    assert!((d.estimate + 1.0).abs() < 1e-12);
    assert_eq!(d.se, 0.0);
    assert!(d.z_score.is_infinite() && d.z_score < 0.0);
    assert_eq!(d.p_value(), 0.0);

    // Outgroup/admixture f3(C_poly; A, B): C is polymorphic mix of A and B -> negative f3.
    let acc_poly: Vec<Counts> = (0..50).map(|_| biallelic(50, 50)).collect();
    let f3_poly = qp_f3(&positions, &acc_poly, &aca, &acb, 5_000_000).unwrap();
    assert_eq!(f3_poly.n_blocks, 5);
    assert!(
        f3_poly.estimate < 0.0,
        "expected negative admixture f3, got {}",
        f3_poly.estimate
    );
    assert!(qp_dstat(&positions, &aca, &acb, &acc, &acd, 0).is_err());
}
