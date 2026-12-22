use allel_rs::{
    Callable, Region,
    io::{Filter, Query, RegionQuery},
    plink::{PlinkDataset, PlinkOptions, PlinkOrder},
    vcf::{VcfDataset, VcfOptions},
};
use std::fs;
use tempfile::tempdir;

fn pack_bed(rows: &[Vec<i8>]) -> Vec<u8> {
    // Expects PLINK A1-count dosages: 2=homA1(00), -1=miss(01), 1=het(10), 0=homA2(11).
    let mut out = vec![0x6c, 0x1b, 0x01];
    for row in rows {
        for chunk in row.chunks(4) {
            let mut byte = 0xffu8; // fill trailing padding bits with 1s to verify they are ignored
            for (k, &d) in chunk.iter().enumerate() {
                let code = match d {
                    2 => 0b00,
                    -1 => 0b01,
                    1 => 0b10,
                    0 => 0b11,
                    _ => panic!("unexpected dosage"),
                };
                byte &= !(0b11u8 << (k * 2));
                byte |= code << (k * 2);
            }
            out.push(byte);
        }
    }
    out
}

fn write_plink_fixture(
    dir: &std::path::Path,
    rows: &[Vec<i8>],
    positions: &[(&str, u64, &str, &str)],
) {
    let n_samples = rows[0].len();
    let mut fam = String::new();
    for i in 0..n_samples {
        fam.push_str(&format!("F{i} S{i} 0 0 1 -9\n"));
    }
    let mut bim = String::new();
    for (i, (chrom, pos, a1, a2)) in positions.iter().enumerate() {
        bim.push_str(&format!("{chrom} rs{i} 0.0 {pos} {a1} {a2}\n"));
    }
    fs::write(dir.join("cohort.fam"), fam).unwrap();
    fs::write(dir.join("cohort.bim"), bim).unwrap();
    fs::write(dir.join("cohort.bed"), pack_bed(rows)).unwrap();
}

#[test]
fn plink_dosages_qc_windows_and_cross_check_with_vcf() {
    let dir = tempdir().unwrap();
    // 5 samples -> 2 bytes per SNP, 3 trailing padding bits in byte 2.
    let rows = vec![
        vec![0, 1, 2, -1, 0], // chr1:10  A2=A, A1=G (transition)
        vec![1, 1, 0, 2, 1],  // chr1:20  A2=C, A1=G (transversion)
        vec![2, 0, 1, 0, 2],  // chr1:30  A2=T, A1=C (transition)
        vec![0, 0, 2, 2, 1],  // chr2:5   A2=G, A1=A (transition)
    ];
    let pos = vec![
        ("1", 10, "G", "A"),
        ("1", 20, "G", "C"),
        ("1", 30, "C", "T"),
        ("2", 5, "A", "G"),
    ];
    write_plink_fixture(dir.path(), &rows, &pos);

    // Open by prefix and by .bed/.bim/.fam extensions.
    let ds = PlinkDataset::open(dir.path().join("cohort")).unwrap();
    let _ds_bed = PlinkDataset::open(dir.path().join("cohort.bed")).unwrap();
    let _ds_bim = PlinkDataset::open(dir.path().join("cohort.bim")).unwrap();
    let _ds_fam = PlinkDataset::open(dir.path().join("cohort.fam")).unwrap();
    assert_eq!(ds.n_variants(), 4);
    assert_eq!(ds.n_samples(), 5);

    let r1 = Region {
        start: 1,
        end: 40,
        width: 20,
    };
    let rq_all = RegionQuery {
        contig: "1",
        region: r1,
        samples: None,
        filter: Filter::All,
    };
    let d1 = ds.load_dosages(&rq_all, PlinkOptions::default()).unwrap();
    assert_eq!(d1.positions, vec![10, 20, 30]);
    assert_eq!(
        d1.dosages,
        [rows[0].as_slice(), rows[1].as_slice(), rows[2].as_slice()].concat()
    );

    // CountA2 flips 0 <-> 2 and keeps 1 and -1 unchanged.
    let rq_sub = RegionQuery {
        contig: "1",
        region: r1,
        samples: Some(&["S2", "S0", "S3"]),
        filter: Filter::All,
    };
    let d2 = ds
        .load_dosages(
            &rq_sub,
            PlinkOptions {
                order: PlinkOrder::CountA2,
                callable: Callable::All,
            },
        )
        .unwrap();
    assert_eq!(d2.sample_ids, vec!["S2", "S0", "S3"]);
    assert_eq!(&d2.dosages[0..3], &[0, 2, -1]);

    // Contig seeking on chr2.
    let rq_chr2 = RegionQuery {
        contig: "2",
        region: Region {
            start: 1,
            end: 10,
            width: 10,
        },
        samples: None,
        filter: Filter::All,
    };
    let d_chr2 = ds.load_dosages(&rq_chr2, PlinkOptions::default()).unwrap();
    assert_eq!(d_chr2.positions, vec![5]);
    assert_eq!(d_chr2.dosages, vec![0, 0, 2, 2, 1]);

    // Write the exact same biallelic diploid data as a VCF with extra FORMAT fields and an indel.
    let vcf_path = dir.path().join("cohort.vcf");
    let mut vcf = String::from(
        "##fileformat=VCFv4.2\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tS0\tS1\tS2\tS3\tS4\n",
    );
    let gt = |d: i8| match d {
        0 => "0/0",
        1 => "0|1",
        2 => "1/1",
        _ => "./.",
    };
    for (i, (chrom, p, a1, a2)) in pos.iter().enumerate() {
        let gts: Vec<String> = rows[i].iter().map(|&d| format!("10:{}", gt(d))).collect();
        vcf.push_str(&format!(
            "{chrom}\t{p}\trs{i}\t{a2}\t{a1}\t.\tPASS\t.\tDP:GT\t{}\n",
            gts.join("\t")
        ));
        if i == 1 {
            // Filtered record + indel to exercise Filter::Pass and skip_non_snps.
            vcf.push_str("1\t25\tf1\tA\tG\t.\tLOWQ\t.\tGT\t0/0\t0/0\t0/0\t0/0\t0/0\n");
            vcf.push_str("1\t26\tin1\tAT\tA\t.\tPASS\t.\tGT\t0/0\t0/0\t0/0\t0/0\t0/0\n");
        }
    }
    fs::write(&vcf_path, vcf).unwrap();
    let vds = VcfDataset::open(&vcf_path).unwrap();

    // Strict mode errors on the indel at 1:26.
    let rq = RegionQuery {
        contig: "1",
        region: r1,
        samples: None,
        filter: Filter::Pass,
    };
    assert!(vds.qc_scan(&rq, VcfOptions::default()).is_err());

    let v_opts = VcfOptions {
        callable: Callable::All,
        skip_non_snps: true,
    };
    let vd = vds.load_dosages(&rq, v_opts).unwrap();
    assert_eq!(vd.positions, d1.positions);
    assert_eq!(vd.dosages, d1.dosages);

    let p_qc = ds.qc_scan(&rq_all, PlinkOptions::default()).unwrap();
    let v_qc = vds.qc_scan(&rq, v_opts).unwrap();
    assert_eq!(p_qc.positions, v_qc.positions);
    assert_eq!(p_qc.transitions, 2);
    assert_eq!(p_qc.transversions, 1);
    assert_eq!(p_qc.transitions, v_qc.transitions);
    assert_eq!(p_qc.transversions, v_qc.transversions);
    assert_eq!(p_qc.sfs_folded, v_qc.sfs_folded);
    assert_eq!(p_qc.samples.n_called, v_qc.samples.n_called);
    assert_eq!(p_qc.samples.n_missing, v_qc.samples.n_missing);
    assert!((p_qc.watterson_theta - v_qc.watterson_theta).abs() < 1e-12);
    assert!((p_qc.tajima_d - v_qc.tajima_d).abs() < 1e-12);
    assert_eq!(v_qc.excluded, 2); // LOWQ + indel

    // Windowed π, Dxy, Hudson's FST match identically between PLINK and VCF.
    let pop_a = ["S0", "S1"];
    let pop_b = ["S2", "S3", "S4"];
    let mut pw = Vec::new();
    ds.scan_windows("1", r1, [&pop_a, &pop_b], PlinkOptions::default(), |w| {
        pw.push(w)
    })
    .unwrap();
    let mut vw = Vec::new();
    vds.scan_windows(
        &Query {
            contig: "1",
            region: r1,
            populations: [&pop_a, &pop_b],
            filter: Filter::Pass,
        },
        v_opts,
        |w| vw.push(w),
    )
    .unwrap();
    assert_eq!(pw.len(), vw.len());
    for (a, b) in pw.iter().zip(&vw) {
        assert_eq!((a.start, a.end, a.sites), (b.start, b.end, b.sites));
        assert!((a.pi[0] - b.pi[0]).abs() < 1e-12);
        assert!((a.pi[1] - b.pi[1]).abs() < 1e-12);
        assert!((a.dxy - b.dxy).abs() < 1e-12);
        assert_eq!(a.fst(), b.fst());
    }

    // Multi-pop K = 3 counts match between PLINK and VCF.
    let mut pm = Vec::new();
    ds.multi_pop_counts(
        "1",
        r1,
        &[&["S0", "S1"], &["S2"], &["S3", "S4"]],
        PlinkOptions::default(),
        |p, cs| pm.push((p, cs.to_vec())),
    )
    .unwrap();
    let mut vm = Vec::new();
    vds.multi_pop_counts(
        "1",
        r1,
        &[&["S0", "S1"], &["S2"], &["S3", "S4"]],
        Filter::Pass,
        v_opts,
        |p, cs| vm.push((p, cs.to_vec())),
    )
    .unwrap();
    assert_eq!(pm, vm);
}

#[test]
fn plink_rejects_bad_magic_and_truncated_bed() {
    let dir = tempdir().unwrap();
    let rows = vec![vec![0, 1, 2]];
    let pos = vec![("1", 10, "G", "A")];
    write_plink_fixture(dir.path(), &rows, &pos);

    // Sample-major magic.
    fs::write(dir.path().join("cohort.bed"), [0x6c, 0x1b, 0x00, 0x00]).unwrap();
    assert!(PlinkDataset::open(dir.path().join("cohort")).is_err());

    // Invalid magic.
    fs::write(dir.path().join("cohort.bed"), [0x00, 0x00, 0x00, 0x00]).unwrap();
    assert!(PlinkDataset::open(dir.path().join("cohort")).is_err());

    // Truncated body.
    fs::write(dir.path().join("cohort.bed"), [0x6c, 0x1b, 0x01]).unwrap();
    assert!(PlinkDataset::open(dir.path().join("cohort")).is_err());
}

#[test]
fn vcf_handles_partial_multiallelic_haploid_and_rejects_unsorted() {
    let dir = tempdir().unwrap();
    let vcf_path = dir.path().join("mixed.vcf");
    let content = "\
##fileformat=VCFv4.2
#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tA\tB\tC
1\t10\t.\tA\t.\t.\tPASS\t.\tGT\t0\t0\t.
1\t15\t.\tC\tG,T\t.\tPASS\t.\tGT:DP\t0/2:10\t./1:5\t1|2:8
";
    fs::write(&vcf_path, content).unwrap();
    let ds = VcfDataset::open(&vcf_path).unwrap();
    let mut seen = Vec::new();
    ds.multi_pop_counts(
        "1",
        Region {
            start: 1,
            end: 20,
            width: 20,
        },
        &[&["A", "B"], &["C"]],
        Filter::Pass,
        VcfOptions::default(),
        |p, c| seen.push((p, c.to_vec())),
    )
    .unwrap();
    assert_eq!(seen.len(), 2);
    assert_eq!(seen[0].1[0].alleles, [2, 0, 0, 0]);
    assert_eq!(seen[0].1[0].complete, 2);
    assert_eq!(seen[0].1[1].incomplete, 1);
    assert_eq!(seen[1].1[0].alleles, [1, 1, 1, 0]);
    assert_eq!(seen[1].1[0].complete, 1);
    assert_eq!(seen[1].1[0].incomplete, 1);
    assert_eq!(seen[1].1[1].alleles, [0, 1, 1, 0]);

    // Unsorted positions must error.
    let bad_path = dir.path().join("unsorted.vcf");
    fs::write(
        &bad_path,
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tA\n1\t20\t.\tA\tC\t.\tPASS\t.\tGT\t0/0\n1\t10\t.\tA\tC\t.\tPASS\t.\tGT\t0/0\n",
    )
    .unwrap();
    let bad = VcfDataset::open(&bad_path).unwrap();
    assert!(
        bad.load_dosages(
            &RegionQuery {
                contig: "1",
                region: Region {
                    start: 1,
                    end: 30,
                    width: 30
                },
                samples: None,
                filter: Filter::Pass
            },
            VcfOptions::default()
        )
        .is_err()
    );
}
