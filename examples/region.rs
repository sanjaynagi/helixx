//! Inspect a sparse cross-chunk selection on the bundled fixture.
use allel_rs::{
    Region, Result,
    vcz::{Dataset, Filter, Query},
};

fn main() -> Result<()> {
    let ds = Dataset::open("tests/tiny.vcz")?;
    let q = Query {
        contig: "1",
        region: Region {
            start: 4,
            end: 5,
            width: 2,
        },
        populations: [&["s0"], &["s4"]],
        filter: Filter::Pass,
    };
    let mut expected = [
        (4, 0, [1, 2]),
        (4, 4, [0, 1]),
        (5, 0, [1, -2]),
        (5, 4, [-1, -1]),
    ]
    .into_iter();
    let metrics = ds.visit_calls(&q, |call| {
        let (position, sample, gt) = expected.next().unwrap();
        assert_eq!((call.position, call.first_sample), (position, sample));
        assert_eq!(call.values, gt);
        println!("{} {} {:?}", position, ds.samples()[sample], gt);
    })?;
    assert!(expected.next().is_none());
    println!(
        "{} genotype tiles, {} storage bytes",
        metrics.genotype_chunks, metrics.bytes_read
    );
    Ok(())
}
