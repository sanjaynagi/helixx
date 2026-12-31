use helixx::{
    Callable, Counts,
    bcf::{BcfDataset, BcfOptions},
    distance, diversity,
    io::{Filter, RegionQuery},
    pc_relate,
    roh::{self, RohOptions},
    sfs,
};
use std::fs;
use tempfile::tempdir;

fn counts(pairs: &[[u64; 2]]) -> Vec<Counts> {
    pairs
        .iter()
        .map(|&[a, b]| Counts {
            alleles: [a, b, 0, 0],
            complete: (a + b) / 2,
            incomplete: 0,
        })
        .collect()
}

#[test]
fn fay_wu_h_fu_li_d_f_and_windowed_watterson() {
    // High-frequency derived alleles produce negative Fay & Wu's H and positive Fu & Li's D.
    let dac = [9u64, 8, 9, 7, 8, 9, 9, 8];
    let h = sfs::fay_wu_h(&dac, 10, false).unwrap();
    let h_norm = sfs::fay_wu_h(&dac, 10, true).unwrap();
    assert!(h < 0.0, "expected negative Fay & Wu H, got {h}");
    assert!(h_norm < 0.0, "expected negative normalized H, got {h_norm}");

    // Singleton-heavy spectrum produces negative Fu & Li's D and F.
    let sing = [1u64, 1, 1, 1, 1, 1, 2, 1];
    let fld = sfs::fu_li_d(&sing, 10).unwrap();
    let flf = sfs::fu_li_f(&sing, 10).unwrap();
    assert!(fld < 0.0, "expected negative Fu & Li D, got {fld}");
    assert!(flf < 0.0, "expected negative Fu & Li F, got {flf}");

    // Hand check unnormalized Fay & Wu's H on one site with dac = 4, n = 5:
    // pi = 2*4*1 / 20 = 0.4, theta_H = 2*16 / 20 = 1.6, H = -1.2.
    let one = sfs::fay_wu_h(&[4], 5, false).unwrap();
    assert!((one - (-1.2)).abs() < 1e-12);

    // Monomorphic spectrum returns NaN.
    assert!(sfs::fay_wu_h(&[0, 10], 10, false).unwrap().is_nan());
    assert!(sfs::fu_li_d(&[0, 10], 10).unwrap().is_nan());
    assert!(sfs::fu_li_f(&[0, 10], 10).unwrap().is_nan());

    let pos = [10u64, 20, 150, 160];
    let ac = counts(&[[5, 5], [2, 8], [10, 0], [4, 6]]);
    let wins = sfs::windowed_watterson_theta(&pos, &ac, 1, 200, 100, Callable::All).unwrap();
    assert_eq!(wins.len(), 2);
    assert!(wins[0].2 > wins[1].2);
}

#[test]
fn windowed_weir_cockerham_and_all_pairs_fst() {
    let pop_a = counts(&[[10, 0], [10, 0], [8, 2]]);
    let pop_b = counts(&[[0, 10], [0, 10], [2, 8]]);
    let pop_c = counts(&[[10, 0], [0, 10], [5, 5]]);
    let fsts = distance::all_pairs_fst(&[&pop_a, &pop_b, &pop_c]).unwrap();
    assert_eq!(fsts.len(), 3);
    assert!(fsts[0] > 0.7); // A vs B strongly differentiated
    assert!(fsts[1] > 0.2 && fsts[1] < fsts[0]); // A vs C intermediate
    assert!(fsts[2] > 0.2 && fsts[2] < fsts[0]); // B vs C intermediate

    // Windowed Weir-Cockerham FST over 2 windows (first differentiated, second identical).
    let calls = vec![
        // Site 1 (pos 10): fixed diff
        0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, // Site 2 (pos 20): fixed diff
        0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, // Site 3 (pos 120): identical het across pops
        0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1,
    ];
    let pos = [10u64, 20, 120];
    let wins = diversity::windowed_weir_cockerham_fst(
        &calls,
        3,
        6,
        &[&[0, 1, 2], &[3, 4, 5]],
        1,
        &pos,
        1,
        200,
        100,
    )
    .unwrap();
    assert_eq!(wins.len(), 2);
    assert!((wins[0].2 - 1.0).abs() < 1e-12);
    assert!(wins[1].2 <= 0.0);
}

#[test]
fn roh_mhmm_detects_long_homozygous_run_with_bounded_memory() {
    // 100 kb contig: dense hets on [1..25k], completely hom on [25k..75k], dense hets on [75k..100k].
    let mut pos = Vec::new();
    let mut dos = Vec::new();
    let mut p = 100u64;
    while p < 100_000 {
        pos.push(p);
        if (25_000..=75_000).contains(&p) {
            dos.push(0i8);
        } else {
            dos.push(if (p / 100).is_multiple_of(2) { 1 } else { 0 });
        }
        p += 100;
    }
    let res = roh::find_roh(
        &dos,
        &pos,
        RohOptions {
            phet_roh: 0.001,
            phet_nonroh: &[0.005, 0.02],
            transition: 1e-5,
            min_roh: 10_000,
            contig_size: Some(100_000),
        },
    )
    .unwrap();
    assert_eq!(
        res.segments.len(),
        1,
        "expected 1 ROH, got {:?}",
        res.segments
    );
    let seg = res.segments[0];
    assert!(seg.start >= 24_000 && seg.start <= 25_500);
    assert!(seg.stop >= 74_500 && seg.stop <= 76_000);
    assert!(!seg.is_marginal);
    assert!(res.froh > 0.48 && res.froh < 0.52);
}

#[test]
fn pc_relate_recovers_twin_and_unrelated_pairs_with_structure() {
    let n_var = 1_000usize;
    let n_samp = 60usize;
    let mut rng = 123456789u64;
    let mut next_f = || {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        ((rng >> 11) as f64) / ((1u64 << 53) as f64)
    };
    let mut dos = vec![0i8; n_var * n_samp];
    // Two strongly differentiated populations (0..30 vs 30..60).
    for v in 0..n_var {
        let p_a = 0.15 + 0.55 * next_f();
        let p_b = (p_a + 0.35).min(0.92);
        for s in 0..n_samp {
            if s == 1 {
                dos[v * n_samp + s] = dos[v * n_samp]; // identical twin of sample 0
                continue;
            }
            let p = if s < 30 { p_a } else { p_b };
            let a = i8::from(next_f() < p);
            let b = i8::from(next_f() < p);
            dos[v * n_samp + s] = a + b;
        }
    }
    let pcs: Vec<f64> = (0..n_samp)
        .map(|i| if i < 30 { -1.0 } else { 1.0 })
        .collect();
    let res = pc_relate::pc_relate(&dos, n_var, n_samp, &pcs, 1, 0.02).unwrap();
    // Pair (0, 1) is index 0; (0, 2) same-pop unrelated is 1; (0, 30) cross-pop unrelated is 29.
    assert!(
        (res.phi[0] - 0.5).abs() < 0.05,
        "expected twin kinship ~0.5, got {}",
        res.phi[0]
    );
    assert!(res.k0[0] < 0.02, "expected twin k0 ~0, got {}", res.k0[0]);
    assert!(
        (res.k2[0] - 1.0).abs() < 0.2,
        "expected twin k2 ~1.0 (consistent with 4*phi-1+k0), got {}",
        res.k2[0]
    );
    assert!(
        res.phi[1].abs() < 0.08,
        "expected same-pop unrelated ~0, got {}",
        res.phi[1]
    );
    assert!(
        res.k2[1].abs() < 0.35,
        "expected same-pop unrelated k2 ~0, got {}",
        res.k2[1]
    );
    assert!(
        res.phi[29].abs() < 0.08,
        "expected cross-pop unrelated ~0 after PC adjustment, got {}",
        res.phi[29]
    );
}

#[test]
fn pc_relate_streaming_large_n_fallback_matches_twin_and_unrelated() {
    let n_var = 140usize; // > V_TILE (128) to exercise both full-tile and tail flushes
    let n_samp = 520usize; // > FUSED_MAX_SAMPLES (512) to hit streaming row-band fallback
    let mut rng = 987654321u64;
    let mut next_f = || {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        ((rng >> 11) as f64) / ((1u64 << 53) as f64)
    };
    let mut dos = vec![0i8; n_var * n_samp];
    for v in 0..n_var {
        let p = 0.2 + 0.6 * next_f();
        for s in 0..n_samp {
            if s == 1 {
                dos[v * n_samp + s] = dos[v * n_samp];
                continue;
            }
            dos[v * n_samp + s] = i8::from(next_f() < p) + i8::from(next_f() < p);
        }
    }
    let pcs: Vec<f64> = (0..n_samp)
        .map(|i| if i < n_samp / 2 { -1.0 } else { 1.0 })
        .collect();
    let res = pc_relate::pc_relate(&dos, n_var, n_samp, &pcs, 1, 0.02).unwrap();
    let expected_pairs = n_samp * (n_samp - 1) / 2;
    assert_eq!(res.phi.len(), expected_pairs);
    assert!(
        (res.phi[0] - 0.5).abs() < 0.08,
        "streaming twin phi ~0.5, got {}",
        res.phi[0]
    );
    assert!(res.k0[0] < 0.02, "streaming twin k0 ~0, got {}", res.k0[0]);
    assert!(
        res.phi[1].abs() < 0.15,
        "streaming unrelated phi ~0, got {}",
        res.phi[1]
    );
}

#[test]
fn pc_relate_masks_out_of_bounds_individual_frequencies() {
    // Variant 0 has constant predicted allele frequency mu = 0.5 for all 4 samples.
    // Variant 1 has mu = 0.0 for samples 0, 1 and mu = 1.0 for samples 2, 3, so all
    // four entries lie outside (maf_thresh, 1 - maf_thresh) and must be masked (not clipped).
    let pcs = [-1.0f64, -1.0, 1.0, 1.0];
    let dos_base = [0i8, 2, 0, 2];
    let dos_with_oob = [0i8, 2, 0, 2, 0, 0, 2, 2];
    let base = pc_relate::pc_relate(&dos_base, 1, 4, &pcs, 1, 0.05).unwrap();
    let with_oob = pc_relate::pc_relate(&dos_with_oob, 2, 4, &pcs, 1, 0.05).unwrap();
    assert_eq!(with_oob.phi, base.phi);
    assert_eq!(with_oob.k0, base.k0);
    assert_eq!(with_oob.k2, base.k2);

    // Partial masking: verify exact Conomos Eq. 4 masking when mu is out of bounds for only some samples.
    // With pcs = [-1, 0, 0, 1]:
    // - Variant 0: [2, 0, 0, 2] is orthogonal to pcs => mu = 0.5 for all 4 samples.
    // - Variant 1: [0, 0, 2, 2] gives mu = 0.5 + 0.5 * pc => 0.0 (masked), 0.5 (kept), 0.5 (kept), 1.0 (masked).
    let pcs_partial = [-1.0f64, 0.0, 0.0, 1.0];
    let dos_base_p = [2i8, 0, 0, 2];
    let dos_partial = [2i8, 0, 0, 2, 0, 0, 2, 2];
    let base_p = pc_relate::pc_relate(&dos_base_p, 1, 4, &pcs_partial, 1, 0.05).unwrap();
    let res = pc_relate::pc_relate(&dos_partial, 2, 4, &pcs_partial, 1, 0.05).unwrap();
    // Pairs involving sample 0 or 3 have variant 1 masked, so they match base_p exactly:
    // (0,1)=0, (0,2)=1, (0,3)=2, (1,3)=4, (2,3)=5.
    for idx in [0, 1, 2, 4, 5] {
        assert!((res.phi[idx] - base_p.phi[idx]).abs() < 1e-12);
        assert_eq!(res.k0[idx], base_p.k0[idx]);
    }
    // Pair (1, 2) is index 3: both variants are active.
    // Variant 0: z = (-1, -1), sd = 0.5 => z1*z2 = +1, sd1*sd2 = 0.25, n_opp = 0.
    // Variant 1: z = (-1, +1), sd = 0.5 => z1*z2 = -1, sd1*sd2 = 0.25, n_opp = 1.
    // phi = (1 - 1) / (4 * 0.5) = 0.0; k0 = 1 / (2 * 2 * 0.25^2) = 4.0 (within 1e-10 OLS ridge).
    assert!((res.phi[3] - 0.0).abs() < 1e-9, "got {}", res.phi[3]);
    assert!((res.k0[3] - 4.0).abs() < 1e-9, "got {}", res.k0[3]);
}

#[test]
fn bcf_uncompressed_v2_2_reads_dosages_and_filters() {
    let dir = tempdir().unwrap();
    let path = dir.path().join("tiny.bcf");
    let header = concat!(
        "##fileformat=VCFv4.2\n",
        "##contig=<ID=1,length=100>\n",
        "##FILTER=<ID=PASS,Description=\"All filters passed\",IDX=0>\n",
        "##FILTER=<ID=LOWQ,Description=\"Low quality\",IDX=1>\n",
        "##FORMAT=<ID=GT,Number=1,Type=String,Description=\"Genotype\",IDX=2>\n",
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tS0\tS1\tS2\n"
    );
    let mut bytes = Vec::new();
    bytes.extend_from_slice(b"BCF\x02\x02");
    let hdr_bytes = [header.as_bytes(), &[0u8]].concat();
    bytes.extend_from_slice(&(hdr_bytes.len() as u32).to_le_bytes());
    bytes.extend_from_slice(&hdr_bytes);

    let push_record =
        |out: &mut Vec<u8>, pos1: i32, ref_a: u8, alt_a: u8, filter_id: i8, gts: &[[u8; 2]]| {
            let mut shared = Vec::new();
            shared.extend_from_slice(&0i32.to_le_bytes()); // rid=0
            shared.extend_from_slice(&(pos1 - 1).to_le_bytes()); // pos 0-based
            shared.extend_from_slice(&1i32.to_le_bytes()); // rlen=1
            shared.extend_from_slice(&0f32.to_le_bytes()); // qual
            shared.extend_from_slice(&0u16.to_le_bytes()); // n_info=0
            shared.extend_from_slice(&2u16.to_le_bytes()); // n_allele=2
            shared.extend_from_slice(&[gts.len() as u8, 0, 0]); // n_sample
            shared.push(1); // n_fmt=1
            shared.push(0x07); // ID empty string (len 0)
            shared.extend_from_slice(&[0x17, ref_a, 0x17, alt_a]); // REF, ALT
            shared.extend_from_slice(&[0x11, filter_id as u8]); // FILTER int8 len 1

            let mut indiv = Vec::new();
            indiv.extend_from_slice(&[0x11, 2]); // fmt_id = 2 (GT)
            indiv.push(0x21); // int8 vector len 2 (diploid)
            for gt in gts {
                indiv.extend_from_slice(gt);
            }
            out.extend_from_slice(&(shared.len() as u32).to_le_bytes());
            out.extend_from_slice(&(indiv.len() as u32).to_le_bytes());
            out.extend_from_slice(&shared);
            out.extend_from_slice(&indiv);
        };

    // Encode BCF GT: (allele + 1) << 1 | phased; 0x00 = missing.
    push_record(&mut bytes, 10, b'A', b'G', 0, &[[2, 2], [2, 4], [4, 4]]); // 0, 1, 2
    push_record(&mut bytes, 20, b'C', b'T', 1, &[[2, 2], [2, 2], [2, 2]]); // LOWQ
    push_record(&mut bytes, 30, b'G', b'A', 0, &[[0, 0], [3, 5], [2, 5]]); // -1, 1, 1
    fs::write(&path, bytes).unwrap();

    let ds = BcfDataset::open(&path).unwrap();
    assert_eq!(ds.samples(), &["S0", "S1", "S2"]);
    let blk = ds
        .load_dosages(
            &RegionQuery {
                contig: "1",
                region: helixx::Region {
                    start: 1,
                    end: 50,
                    width: 50,
                },
                samples: None,
                filter: Filter::Pass,
            },
            BcfOptions::default(),
        )
        .unwrap();
    assert_eq!(blk.positions, vec![10, 30]);
    assert_eq!(blk.dosages, vec![0, 1, 2, -1, 1, 1]);
}
