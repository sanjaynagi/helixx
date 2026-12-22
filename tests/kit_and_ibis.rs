use allel_rs::{
    Result, distance, genotype,
    ibis::{self, IbdKind, IbisOptions},
    ld, selection, sfs,
};

#[test]
fn joint_sfs_hw_and_hwe_exact() -> Result<()> {
    let dac1 = [0, 1, 2, 1, 0];
    let dac2 = [0, 0, 1, 2, 1];
    let (js, r, c) = sfs::joint_sfs(&dac1, &dac2, Some(2), Some(2))?;
    assert_eq!((r, c), (3, 3));
    assert_eq!(js.iter().sum::<u64>(), 5);
    let ac1 = [[2, 0], [1, 1], [0, 2], [1, 1], [2, 0]];
    let ac2 = [[2, 0], [2, 0], [1, 1], [0, 2], [1, 1]];
    let (jf, fr, fc) = sfs::joint_sfs_folded(&ac1, &ac2, Some(2), Some(2))?;
    assert_eq!((fr, fc), (2, 2));
    assert_eq!(jf.iter().sum::<u64>(), 5);
    let (jfs, _, _) = sfs::joint_sfs_scaled(&dac1, &dac2, Some(2), Some(2))?;
    assert_eq!(jfs.len(), 9);
    let (jffs, _, _) = sfs::joint_sfs_folded_scaled(&ac1, &ac2, Some(2), Some(2))?;
    assert_eq!(jffs.len(), 4);

    // Textbook HW/HWE checks
    assert!((genotype::hwe_exact_test(50, 25, 25) - 1.0).abs() < 1e-3);
    assert!(genotype::hwe_exact_test(0, 50, 50) < 1e-20);
    assert_eq!(genotype::hwe_exact_test(0, 0, 100), 1.0);
    assert_eq!(genotype::hwe_exact_test(0, 0, 0), 1.0);

    let af = [[1.0, 0.0, 0.0, 0.0], [0.5, 0.5, 0.0, 0.0]];
    let he = genotype::heterozygosity_expected(&af, 2);
    assert_eq!(he, vec![0.0, 0.5]);

    let calls: Vec<i8> = vec![
        0, 0, 0, 0, 0, 0, // monomorphic -> NaN
        0, 0, 0, 1, 1, 1, // Ho=1/3, He=0.5 -> F=1/3
    ];
    let f = genotype::inbreeding_coefficient(&calls, 2, 3, 2)?;
    assert!(f[0].is_nan());
    assert!((f[1] - 1.0 / 3.0).abs() < 1e-12);
    Ok(())
}

#[test]
fn ld_pruning_and_selection_helpers() -> Result<()> {
    let gn: Vec<i8> = vec![
        0, 1, 2, 0, 1, 2, // keep
        0, 1, 2, 0, 1, 2, // perfect LD -> drop
        2, 1, 0, 2, 1, 0, // r=-1 -> drop
        0, 0, 1, 2, 2, 1, // lower LD
    ];
    let keep = ld::locate_unlinked(&gn, 4, 6, 4, 2, 0.9)?;
    assert!(keep[0]);
    assert!(!keep[1]);
    assert!(!keep[2]);

    let z = selection::standardize(&[1.0, 2.0, 3.0, f64::NAN]);
    assert!((z[1] - 0.0).abs() < 1e-12);
    assert!(z[3].is_nan());
    let zb = selection::standardize_by_allele_count(&[1.0, 3.0, 10.0, 20.0], &[1, 1, 2, 2])?;
    assert!((zb[0] + 1.0).abs() < 1e-12);
    assert!((zb[1] - 1.0).abs() < 1e-12);
    assert!((zb[2] + 1.0).abs() < 1e-12);
    assert!((zb[3] - 1.0).abs() < 1e-12);
    Ok(())
}

#[test]
fn king_kinship_identifies_twins_parent_offspring_and_unrelated() -> Result<()> {
    let mut state = 777_u64;
    let mut draw = |n: usize| -> usize {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (state >> 32) as usize % n
    };
    let nv = 4000usize;
    let ns = 5usize; // 0: parent A, 1: parent B, 2: offspring of A+B, 3: twin of 0, 4: unrelated
    let mut gn = vec![0i8; nv * ns];
    for v in 0..nv {
        let p0 = draw(2) as i8;
        let p1 = draw(2) as i8;
        let q0 = draw(2) as i8;
        let q1 = draw(2) as i8;
        let u0 = draw(2) as i8;
        let u1 = draw(2) as i8;
        let g_a = p0 + p1;
        let g_b = q0 + q1;
        let g_c = (if draw(2) == 0 { p0 } else { p1 }) + (if draw(2) == 0 { q0 } else { q1 });
        gn[v * ns] = g_a;
        gn[v * ns + 1] = g_b;
        gn[v * ns + 2] = g_c;
        gn[v * ns + 3] = g_a;
        gn[v * ns + 4] = u0 + u1;
    }
    let phi = distance::king_kinship(&gn, nv, ns)?;
    // Pair index helper for n=5: (0,1)=0, (0,2)=1, (0,3)=2, (0,4)=3
    assert!((phi[2] - 0.5).abs() < 1e-12, "twin phi={}", phi[2]);
    assert!(
        (phi[1] - 0.25).abs() < 0.05,
        "parent-offspring phi={}",
        phi[1]
    );
    assert!(phi[3].abs() < 0.06, "unrelated phi={}", phi[3]);
    assert!(phi[0].abs() < 0.06, "unrelated parents phi={}", phi[0]);
    Ok(())
}

#[test]
fn ibis_planted_ibd1_ibd2_and_unrelated() -> Result<()> {
    let mut state = 2026_u64;
    let mut draw = |n: usize| -> usize {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (state >> 32) as usize % n
    };
    let nv = 12_000usize;
    let ns = 6usize;
    // 0 & 1: unrelated everywhere except planted IBD1 on [2000..6000)
    // 2 & 3: unrelated everywhere except planted IBD2 on [7000..9500)
    // 4 & 5: identical twins across whole chromosome (with 0.1% genotyping error)
    let mut gn = vec![0i8; nv * ns];
    let positions: Vec<u64> = (0..nv).map(|i| (i as u64 + 1) * 2000).collect(); // 24 Mb
    for v in 0..nv {
        let row = &mut gn[v * ns..(v + 1) * ns];
        // Unrelated draws
        for x in row.iter_mut() {
            *x = (draw(2) + draw(2)) as i8;
        }
        // Plant IBD1 between 0 and 1 on [2000..6000) (share one haplotype h)
        if (2000..6000).contains(&v) {
            let shared = draw(2) as i8;
            row[0] = shared + draw(2) as i8;
            row[1] = shared + draw(2) as i8;
            if draw(1000) == 0 {
                row[1] = 2 - row[0]; // inject 0.1% error
            }
        }
        // Plant IBD2 between 2 and 3 on [7000..9500)
        if (7000..9500).contains(&v) {
            row[3] = row[2];
            if draw(1000) == 0 {
                row[3] = (row[2] + 1) % 3;
            }
        }
        // Twins 4 and 5
        row[5] = row[4];
        if draw(1000) == 0 {
            row[5] = (row[4] + 1) % 3;
        }
    }

    let segs = ibis::find_ibd(
        &gn,
        &positions,
        ns,
        IbisOptions {
            min_len_bp: 2_000_000,
            min_snps: 256,
            error_rate_ibd1: 0.004,
            error_rate_ibd2: 0.008,
            max_block_errors: 1,
            call_ibd2: true,
            ..Default::default()
        },
    )?;

    let ibd1_01: Vec<_> = segs
        .iter()
        .filter(|s| s.sample_a == 0 && s.sample_b == 1 && s.kind == IbdKind::Ibd1)
        .collect();
    assert_eq!(
        ibd1_01.len(),
        1,
        "expected 1 IBD1 segment for (0,1), got {ibd1_01:?}"
    );
    assert!(ibd1_01[0].start_idx <= 2064 && ibd1_01[0].end_idx >= 5936);

    let ibd2_23: Vec<_> = segs
        .iter()
        .filter(|s| s.sample_a == 2 && s.sample_b == 3 && s.kind == IbdKind::Ibd2)
        .collect();
    assert_eq!(
        ibd2_23.len(),
        1,
        "expected 1 IBD2 segment for (2,3), got {ibd2_23:?}"
    );
    assert!(ibd2_23[0].start_idx <= 7064 && ibd2_23[0].end_idx >= 9436);

    let ibd2_45: Vec<_> = segs
        .iter()
        .filter(|s| s.sample_a == 4 && s.sample_b == 5 && s.kind == IbdKind::Ibd2)
        .collect();
    assert_eq!(ibd2_45.len(), 1, "expected full-chrom IBD2 for twins (4,5)");
    assert!(ibd2_45[0].n_snps >= nv - 64);

    // No false positives on unrelated pair (0, 2)
    assert!(!segs.iter().any(|s| s.sample_a == 0 && s.sample_b == 2));
    Ok(())
}
