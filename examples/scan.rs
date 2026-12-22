use allel_rs::{
    Region, Result,
    vcz::{Dataset, Filter, Options, Query},
};
use std::time::Instant;
fn main() -> Result<()> {
    let path = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "tests/tiny.vcz".into());
    let arg = |n, default: &str| {
        std::env::args()
            .nth(n)
            .unwrap_or_else(|| default.to_owned())
    };
    let mode = arg(2, "scan");
    let options = Options {
        workers: arg(3, "1").parse()?,
        ..Default::default()
    };
    let end = arg(4, "100000").parse()?;
    let start = Instant::now();
    let ds = Dataset::open(path)?;
    let open = start.elapsed();
    let ids: Vec<_> = ds.samples().iter().map(String::as_str).collect();
    let (a, b) = ids.split_at(ids.len() / 2);
    let q = Query {
        contig: "1",
        region: Region {
            start: 1,
            end,
            width: 100000,
        },
        populations: [a, b],
        filter: Filter::Pass,
    };
    let metrics = if mode == "decode" {
        ds.decode(&q, options)?
    } else {
        ds.scan(&q, options, |w| println!("{w:?} fst={:?}", w.fst()))?
    };
    eprintln!(
        "open_ns={} total_ns={} {metrics:?}",
        open.as_nanos(),
        start.elapsed().as_nanos()
    );
    Ok(())
}
