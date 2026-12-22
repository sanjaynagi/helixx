//! Called by scripts/panel.py with an anonymised haploid store.
use allel_rs::{
    HaplotypeMask, Region, Result, Windows,
    vcz::{Dataset, Filter, Options, Query},
};
use std::time::Instant;

fn main() -> Result<()> {
    let path = std::env::args().nth(1).ok_or("missing store")?;
    let workers = std::env::args().nth(2).ok_or("workers")?.parse()?;
    let region = Region {
        start: 2406079,
        end: 2448462,
        width: 10000,
    };
    let mut groups = [vec![], vec![]];
    let mut expected = vec![];
    let mut times = vec![];
    for rep in 0..11 {
        let t = Instant::now();
        let d = Dataset::open(&path)?;
        let ids = (*b"ab").map(|prefix| {
            d.samples()
                .iter()
                .filter(|s| s.as_bytes()[0] == prefix)
                .map(String::as_str)
                .collect::<Vec<_>>()
        });
        let q = Query {
            contig: "1",
            region,
            populations: [&ids[0], &ids[1]],
            filter: Filter::Pass,
        };
        let mut out = vec![];
        let m = d.scan(
            &q,
            Options {
                workers,
                ..Default::default()
            },
            |w| out.push(w),
        )?;
        let elapsed = t.elapsed().as_nanos();
        if rep == 0 {
            eprintln!("{m:?}");
            expected = out;
            groups = (*b"ab").map(|prefix| {
                d.samples()
                    .iter()
                    .enumerate()
                    .filter_map(|(i, s)| (s.as_bytes()[0] == prefix).then_some(i))
                    .collect()
            });
        } else {
            assert_eq!(out, expected);
            times.push(elapsed);
        }
    }
    for w in &expected {
        println!(
            "{} {} {} {} {} {} {}",
            w.sites,
            w.pi[0],
            w.pi[1],
            w.dxy,
            w.numerator,
            w.denominator,
            w.fst().unwrap_or(f64::NAN)
        );
    }
    println!("{times:?}");
    if workers != 1 {
        return Ok(());
    }
    let d = Dataset::open(&path)?;
    let ids: Vec<_> = d.samples().iter().map(String::as_str).collect();
    let q = Query {
        contig: "1",
        region,
        populations: [&ids[..1], &ids[1..]],
        filter: Filter::Pass,
    };
    let mut rows = std::collections::BTreeMap::new();
    d.visit_calls(&q, |c| {
        let row = rows.entry(c.position).or_insert_with(|| vec![0; ids.len()]);
        row[c.first_sample..c.first_sample + c.values.len()].copy_from_slice(c.values);
    })?;
    let positions: Vec<_> = rows.keys().copied().collect();
    let data: Vec<_> = rows.into_values().flatten().collect();
    times.clear();
    let mask = HaplotypeMask::new(ids.len(), [&groups[0], &groups[1]])?;
    for rep in 0..11 {
        let t = Instant::now();
        let mut out = vec![];
        let mut windows = Windows::new(region, |w| out.push(w))?;
        for (&pos, row) in positions.iter().zip(data.chunks_exact(ids.len())) {
            let mut counts = [Default::default(); 2];
            mask.add(row, 2, &mut counts)?;
            windows.push(pos, counts)?;
        }
        windows.finish();
        let elapsed = t.elapsed().as_nanos();
        assert_eq!(out, expected);
        if rep > 0 {
            times.push(elapsed)
        }
    }
    println!("{times:?}");
    Ok(())
}
