#![cfg(feature = "vcz")]
use allel_rs::{
    Region, Result,
    vcz::{Dataset, Filter, Query},
};

fn query() -> Query<'static> {
    Query {
        contig: "1",
        region: Region {
            start: 1,
            end: 100000,
            width: 100000,
        },
        populations: [&["s0", "s1"], &["s2", "s3", "s4"]],
        filter: Filter::Pass,
    }
}

#[test]
fn matches_scikit_allel_reference() -> Result<()> {
    let ds = Dataset::open("tests/tiny.vcz")?;
    let mut windows = Vec::new();
    let m = ds.scan_all_callable(&query(), |w| windows.push(w))?;
    assert_eq!((m.genotype_chunks, m.decoded_genotype_bytes), (6, 48));
    assert_eq!(windows.len(), 1);
    let w = windows[0];
    assert_eq!(w.contributing, [3, 4, 3, 3]);
    // scripts/reference.py tests/tiny.vcz
    let reference = [
        2.1666666666666664e-5,
        2.5333333333333334e-5,
        1.722222222222222e-5,
        -0.36111111111111116,
        1.722222222222222,
    ];
    for (actual, expected) in [w.pi[0], w.pi[1], w.dxy, w.numerator, w.denominator]
        .into_iter()
        .zip(reference)
    {
        assert!((actual - expected).abs() < 1e-12);
    }
    Ok(())
}

#[test]
fn sparse_region_reads_only_intersecting_tiles() -> Result<()> {
    let ds = Dataset::open("tests/tiny.vcz")?;
    let mut q = query();
    q.region = Region {
        start: 4,
        end: 5,
        width: 2,
    };
    q.populations = [&["s0"], &["s4"]];
    let mut calls = Vec::new();
    let m = ds.visit_calls(&q, |c| {
        calls.push((c.position, c.first_sample, c.values.to_vec()))
    })?;
    assert_eq!(
        calls,
        [
            (4, 0, vec![1, 2]),
            (4, 4, vec![0, 1]),
            (5, 0, vec![1, -2]),
            (5, 4, vec![-1, -1])
        ]
    );
    assert_eq!(m.genotype_chunks, 4);
    let mut out = vec![];
    ds.scan_all_callable(&q, |w| out.push(w))?;
    assert_eq!(out[0].contributing, [1, 1, 1, 1]);
    assert_eq!(out[0].pi, [0.5, 0.5]);
    assert_eq!(out[0].dxy, 0.375);
    Ok(())
}

#[test]
fn sample_ids_and_contigs() -> Result<()> {
    let ds = Dataset::open("tests/tiny.vcz")?;
    let mut q = query();
    q.contig = "2";
    q.populations = [&["s0", "s3"], &["s1", "s4"]];
    ds.scan_all_callable(&q, |w| {
        assert_eq!(w.sites, 1);
        assert_eq!(w.fst(), None);
    })?;
    for bad in ["s0", "absent"] {
        let group = [bad];
        let q = Query {
            populations: [&["s0"], &group],
            ..query()
        };
        assert!(ds.scan_all_callable(&q, |_| {}).is_err());
    }
    Ok(())
}

#[test]
fn equivalent_across_layouts_workers_and_in_memory() -> Result<()> {
    use allel_rs::{Genotypes, Windows, vcz::Options};
    let mut q = query();
    q.region = Region {
        start: 1,
        end: 13,
        width: 3,
    };
    let raw = [
        0, 0, 0, 1, 1, 1, 0, 0, 0, 1, 1, 2, 0, -1, 0, 0, 2, 2, 0, 1, 1, -2, 0, 0, 0, -2, 1, 1, -1,
        -1, -1, -1, -1, -1, 0, 1, 0, 1, 0, 0,
    ];
    let g = Genotypes::new(&raw, 5, 2)?;
    let mut expected = vec![];
    let mut windows = Windows::new(q.region, |w| expected.push(w))?;
    for (i, (pos, n)) in [(1, 2), (4, 3), (5, 2), (10, 2)].into_iter().enumerate() {
        // scikit-allel 1.3.13 GenotypeArray.count_alleles(max_allele=2), zero extended.
        let reference = [
            [[3, 1, 0, 0], [3, 3, 0, 0]],
            [[1, 1, 1, 0], [3, 1, 2, 0]],
            [[2, 1, 0, 0], [1, 2, 0, 0]],
            [[0, 0, 0, 0], [4, 2, 0, 0]],
        ];
        let counts = [g.count(i, 0..2, n)?, g.count(i, 2..5, n)?];
        assert_eq!(counts.map(|c| c.alleles), reference[i]);
        windows.push(pos, counts)?;
    }
    windows.finish();
    q.populations = [&["s1", "s0"], &["s4", "s2", "s3"]];
    for (path, chunks) in [("tests/tiny.vcz", 6), ("tests/alternate.vcz", 4)] {
        let ds = Dataset::open(path)?;
        for workers in [1, 2, 4] {
            for use_index in [false, true] {
                let mut out = vec![];
                let opts = Options {
                    workers,
                    use_index,
                    ..Default::default()
                };
                let m = ds.scan(&q, opts, |w| out.push(w))?;
                assert_eq!(out, expected);
                assert_eq!(m.genotype_chunks, chunks);
                assert_eq!(m.selected_genotypes, 20);
                assert!(m.peak_batch <= workers);
                assert_eq!(m.index_chunks, usize::from(use_index));
                if use_index {
                    assert_eq!(m.candidate_chunks, 2);
                }
            }
        }
    }
    Ok(())
}

#[test]
fn masking_and_filters_skip_reads() -> Result<()> {
    use allel_rs::{Callable, vcz::Options};
    let ds = Dataset::open("tests/alternate.vcz")?;
    let mut q = query();
    q.region = Region {
        start: 1,
        end: 12,
        width: 3,
    };
    let options = Options {
        workers: 2,
        callable: Callable::Intervals(&[(1, 2), (7, 9)]),
        ..Default::default()
    };
    let mut out = vec![];
    let m = ds.scan(&q, options, |w| out.push(w))?;
    assert_eq!((m.masked, m.genotype_chunks), (3, 2));
    assert_eq!(out[0].pi[0], 0.25);
    assert_eq!(out[1].accessible, 0);
    assert!(out[1].pi[0].is_nan() && out[1].dxy.is_nan());
    assert_eq!(out[1].fst(), None);
    assert_eq!(out[2].pi, [0., 0.]);
    q.contig = "2";
    let m = ds.scan_all_callable(&q, |_| {})?;
    assert_eq!(
        (m.excluded, m.genotype_chunks, m.candidate_chunks),
        (1, 0, 1)
    );
    q.filter = Filter::All;
    let m = ds.scan_all_callable(&q, |_| {})?;
    assert_eq!((m.excluded, m.genotype_chunks), (0, 2));
    Ok(())
}

#[test]
fn scratch_limit_caps_concurrency_or_errors() -> Result<()> {
    use allel_rs::vcz::Options;
    let ds = Dataset::open("tests/tiny.vcz")?;
    let m = ds.scan_all_callable(&query(), |_| {})?;
    let mut opts = Options {
        workers: 3,
        scratch_limit: m.scratch_bytes,
        ..Default::default()
    };
    assert_eq!(ds.decode(&query(), opts)?.workers, 1);
    opts.scratch_limit -= 1;
    assert!(ds.scan(&query(), opts, |_| panic!()).is_err());
    Ok(())
}
