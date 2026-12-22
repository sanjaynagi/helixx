#![cfg(feature = "vcz")]
use allel_rs::{
    Region, Result,
    vcz::{Dataset, Filter, Options, RegionQuery},
};

#[test]
fn qc_scan_multi_pop_and_load_dosages_on_tiny_store() -> Result<()> {
    let ds = Dataset::open("tests/tiny.vcz")?;
    let region = Region {
        start: 1,
        end: 100,
        width: 100,
    };
    let q = RegionQuery {
        contig: "1",
        region,
        samples: None,
        filter: Filter::Pass,
    };
    let qc = ds.qc_scan(&q, Options::default())?;
    assert_eq!(qc.sample_ids.len(), 5);
    assert_eq!(qc.positions, vec![1, 4, 5, 10]);
    assert_eq!(qc.genotype_chunks, 6);
    assert_eq!(qc.observed_het.len(), 4);
    assert_eq!(qc.hwe_p.len(), 4);
    assert!(!qc.sfs_folded.is_empty());
    assert!(qc.watterson_theta.is_finite());
    for i in 0..5 {
        let cr = qc.samples.call_rate(i);
        assert!((0.0..=1.0).contains(&cr));
    }

    // Multi-population counting (3 disjoint populations in a single pass!)
    let mut rows = Vec::new();
    let n = ds.multi_pop_counts(
        "1",
        region,
        &[&["s0", "s1"], &["s2", "s3"], &["s4"]],
        Filter::Pass,
        Options::default(),
        |pos, counts| rows.push((pos, counts.to_vec())),
    )?;
    assert_eq!(n, 4);
    assert_eq!(rows.len(), 4);
    assert_eq!(rows[0].0, 1);
    assert_eq!(rows[0].1.len(), 3);
    // Sum of all 3 populations' allele counts at site 0 matches qc_scan totals
    assert_eq!(rows[0].1.iter().map(|c| c.called()).sum::<u64>(), 10);

    // Load dosages for a sample subset and feed directly to KING kinship / IBIS
    let dq = RegionQuery {
        contig: "1",
        region,
        samples: Some(&["s0", "s1", "s2"]),
        filter: Filter::Pass,
    };
    let block = ds.load_dosages(&dq, Options::default())?;
    assert_eq!((block.n_variants, block.n_samples), (4, 3));
    assert_eq!(block.dosages.len(), 12);
    // Site 0 (pos 1): s0=(0,0)->0, s1=(0,1)->1, s2=(1,1)->2
    assert_eq!(&block.dosages[0..3], &[0, 1, 2]);
    // Site 1 (pos 4) is triallelic with s0=(1,2) -> marked -1 in biallelic dosage matrix
    assert_eq!(block.dosages[3], -1);
    Ok(())
}
