use helixx::{
    Callable,
    intervals::{
        Strand, callable_for_contig, feature_callable_for_contig, merge_intervals, parse_bed,
        parse_gff,
    },
    ld::{PhasedLd, phased_bounded_ld, phased_ld_decay, phased_ld_matrix},
};

fn brute_phased_ld(a: &[i8], b: &[i8]) -> PhasedLd {
    let (mut n00, mut n01, mut n10, mut n11) = (0u64, 0u64, 0u64, 0u64);
    for (&x, &y) in a.iter().zip(b) {
        if x < 0 || y < 0 {
            continue;
        }
        match (x, y) {
            (0, 0) => n00 += 1,
            (0, 1) => n01 += 1,
            (1, 0) => n10 += 1,
            (1, 1) => n11 += 1,
            _ => unreachable!(),
        }
    }
    let n = n00 + n01 + n10 + n11;
    if n < 2 {
        return PhasedLd {
            d: f64::NAN,
            d_prime: f64::NAN,
            r: f64::NAN,
            r2: f64::NAN,
            n,
        };
    }
    let nf = n as f64;
    let p1 = (n10 + n11) as f64 / nf;
    let q1 = 1.0 - p1;
    let p2 = (n01 + n11) as f64 / nf;
    let q2 = 1.0 - p2;
    let d = n11 as f64 / nf - p1 * p2;
    let denom = p1 * q1 * p2 * q2;
    if denom == 0.0 {
        return PhasedLd {
            d: 0.0,
            d_prime: f64::NAN,
            r: f64::NAN,
            r2: f64::NAN,
            n,
        };
    }
    let r = d / denom.sqrt();
    let r2 = r * r;
    let d_prime = if d > 0.0 {
        d / (p1 * q2).min(q1 * p2)
    } else if d < 0.0 {
        d / (p1 * p2).min(q1 * q2)
    } else {
        0.0
    };
    PhasedLd {
        d,
        d_prime,
        r,
        r2,
        n,
    }
}

#[test]
fn bed_parse_merge_and_callable() {
    let text = "\
# comment
track name=accessible
browser position chr1:1-1000
1\t0\t10\tregA\t500\t+
1\t10\t20\tregB\t.\t-
1\t15\t30\tregC
2\t99\t200\tother\t10\t.
";
    let ivs = parse_bed(text).unwrap();
    assert_eq!(ivs.len(), 4);
    assert_eq!(ivs[0].start, 1);
    assert_eq!(ivs[0].end, 10);
    assert_eq!(ivs[0].name.as_deref(), Some("regA"));
    assert_eq!(ivs[0].score, Some(500.0));
    assert_eq!(ivs[0].strand, Strand::Plus);
    assert_eq!(ivs[1].strand, Strand::Minus);
    assert_eq!(ivs[1].score, None);
    assert_eq!(ivs[2].strand, Strand::Unstranded);
    assert_eq!(ivs[3].start, 100);
    assert_eq!(ivs[3].end, 200);

    let merged = callable_for_contig(&ivs, "1");
    assert_eq!(merged, vec![(1, 30)]);
    Callable::Intervals(&merged).validate().unwrap();
    assert_eq!(merge_intervals(&[(5, 10), (1, 3), (4, 6)]), vec![(1, 10)]);
    assert!(parse_bed("1\t10\t10\n").is_err());
    assert!(parse_bed("1\t20\t10\n").is_err());
}

#[test]
fn gff3_and_gtf_parsing() {
    let gff3 = "\
##gff-version 3
1\tvec\tgene\t100\t500\t.\t+\t.\tID=AGAP004707;Name=para%20gene;Note=kdr
1\tvec\texon\t100\t200\t99.5\t+\t0\tParent=AGAP004707
##FASTA
>1
ACGTACGT
";
    let genes = parse_gff(gff3, Some(&["gene"])).unwrap();
    assert_eq!(genes.len(), 1);
    assert_eq!(genes[0].start, 100);
    assert_eq!(genes[0].end, 500);
    assert_eq!(genes[0].gene_id(), Some("AGAP004707"));
    assert_eq!(genes[0].gene_name(), Some("para gene"));
    assert_eq!(genes[0].attr("Note"), Some("kdr"));

    let gtf = "chr2\thav\texon\t50\t150\t.\t-\t1\tgene_id \"ENSG001\"; gene_name \"BRCA1\";\n";
    let feats = parse_gff(gtf, None).unwrap();
    assert_eq!(feats.len(), 1);
    assert_eq!(feats[0].strand, Strand::Minus);
    assert_eq!(feats[0].phase, Some(1));
    assert_eq!(feats[0].gene_id(), Some("ENSG001"));
    assert_eq!(feats[0].gene_name(), Some("BRCA1"));
    assert_eq!(feature_callable_for_contig(&feats, "chr2"), vec![(50, 150)]);
    assert!(parse_gff("1\tsrc\tgene\t0\t10\t.\t+\t.\t.\n", None).is_err());
}

#[test]
fn phased_ld_matches_bruteforce_complete_and_missing() {
    // Simple deterministic LCG covering multi-word (>64) haplotypes.
    for &(nv, nh, missing) in &[(16usize, 40usize, false), (24, 150, false), (24, 150, true)] {
        let mut seed = 0x1234_5678_9abc_def0u64 ^ (nv as u64) ^ ((nh as u64) << 16);
        let mut next = || -> u64 {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            seed >> 33
        };
        let mut h = Vec::with_capacity(nv * nh);
        for v in 0..nv {
            for _ in 0..nh {
                let x = next() % 100;
                if v == 0 {
                    h.push(0); // monomorphic
                } else if missing && x < 10 {
                    h.push(-1);
                } else if v == 2 {
                    h.push(h[nh + (h.len() % nh)]); // perfect LD with row 1
                } else {
                    h.push(if x % 2 == 0 { 0 } else { 1 });
                }
            }
        }
        let got = phased_ld_matrix(&h, nv, nh).unwrap();
        assert_eq!(got.len(), nv * (nv - 1) / 2);
        let mut k = 0;
        for i in 0..nv {
            for j in (i + 1)..nv {
                let exp = brute_phased_ld(&h[i * nh..(i + 1) * nh], &h[j * nh..(j + 1) * nh]);
                let g = got[k];
                k += 1;
                assert_eq!(g.n, exp.n);
                if exp.r2.is_nan() {
                    assert!(g.r2.is_nan());
                } else {
                    assert!((g.d - exp.d).abs() < 1e-12);
                    assert!((g.d_prime - exp.d_prime).abs() < 1e-12);
                    assert!((g.r - exp.r).abs() < 1e-12);
                    assert!((g.r2 - exp.r2).abs() < 1e-12);
                }
            }
        }
    }
    assert!(phased_ld_matrix(&[0, 2, 1, 0], 2, 2).is_err());
}

#[test]
fn phased_ld_edge_cases_and_decay_consistency() {
    // Perfect negative LD: (0,1), (0,1), (1,0), (1,0) -> D = -0.25, D' = -1, r = -1, r2 = 1.
    let neg = vec![0i8, 0, 1, 1, 1, 1, 0, 0];
    let st = phased_ld_matrix(&neg, 2, 4).unwrap()[0];
    assert!((st.d + 0.25).abs() < 1e-12);
    assert!((st.d_prime + 1.0).abs() < 1e-12);
    assert!((st.r + 1.0).abs() < 1e-12);
    assert!((st.r2 - 1.0).abs() < 1e-12);

    // Linkage equilibrium: (0,0), (0,1), (1,0), (1,1) -> D = 0, D' = 0, r = 0, r2 = 0.
    let eq = vec![0i8, 0, 1, 1, 0, 1, 0, 1];
    let st_eq = phased_ld_matrix(&eq, 2, 4).unwrap()[0];
    assert_eq!(st_eq.d, 0.0);
    assert_eq!(st_eq.d_prime, 0.0);
    assert_eq!(st_eq.r, 0.0);
    assert_eq!(st_eq.r2, 0.0);

    // Consistency between bounded pairs and streaming decay bins.
    let positions = vec![10u64, 50, 120, 400, 900];
    let h = vec![
        0i8, 0, 1, 1, 0, 1, // v0
        0, 0, 1, 1, 0, 1, // v1
        1, 1, 0, 0, 1, 0, // v2
        0, 1, 0, 1, 0, 1, // v3
        1, 0, 1, 0, 1, 0, // v4
    ];
    let pairs = phased_bounded_ld(&h, &positions, 6, 500, 0.0).unwrap();
    let bins = phased_ld_decay(&h, &positions, 6, 500, 100).unwrap();
    let total_binned: u64 = bins.iter().map(|b| b.count).sum();
    assert_eq!(total_binned, pairs.len() as u64);
    for b in &bins {
        let in_bin: Vec<_> = pairs
            .iter()
            .filter(|p| p.distance >= b.start && p.distance < b.end)
            .collect();
        assert_eq!(in_bin.len() as u64, b.count);
        if !in_bin.is_empty() {
            let exp_r2: f64 = in_bin.iter().map(|p| p.stats.r2).sum::<f64>() / in_bin.len() as f64;
            assert!((b.mean_r2 - exp_r2).abs() < 1e-12);
        }
    }
}
