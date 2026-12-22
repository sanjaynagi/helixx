//! Benchmark-only materialisation of the seeded dense fixture.
use allel_rs::{
    AllCallable, Counts, Region, Result,
    vcz::{Dataset, Filter, Options, Query},
};
use stats_alloc::{INSTRUMENTED_SYSTEM, StatsAlloc};
use std::{alloc::System, time::Instant};

#[global_allocator]
static ALLOC: &StatsAlloc<System> = &INSTRUMENTED_SYSTEM;

fn main() -> Result<()> {
    let ds = Dataset::open("bench-data/dense.vcz")?;
    let samples: Vec<_> = ds.samples().iter().map(String::as_str).collect();
    assert_eq!(samples.len(), 1000);
    let q = Query {
        contig: "1",
        region: Region {
            start: 1,
            end: 100000,
            width: 100000,
        },
        populations: [&samples[..500], &samples[500..]],
        filter: Filter::Pass,
    };
    let mut calls = vec![0i8; 200_000_000];
    let mut baseline = None;
    let measure = stats_alloc::Region::new(ALLOC);
    let metrics = ds.scan(
        &q,
        Options {
            workers: 4,
            ..Default::default()
        },
        |w| baseline = Some(w),
    )?;
    println!("scan allocations {:?} {metrics:?}", measure.change());
    ds.visit_calls(&q, |c| {
        let offset = (c.position as usize - 1) * 2000 + c.first_sample * 2;
        calls[offset..offset + c.values.len()].copy_from_slice(c.values);
    })?;
    for scalar in [false, true] {
        let mut times = vec![];
        for _ in 0..6 {
            let mut result = None;
            let start = Instant::now();
            let mut windows = AllCallable::new(q.region, |w| result = Some(w))?;
            for (i, row) in calls.as_chunks::<2000>().0.iter().enumerate() {
                let mut groups = [Counts::default(); 2];
                for (group, values) in groups.iter_mut().zip(row.as_chunks::<1000>().0) {
                    if scalar {
                        group.add_scalar(values, 2, 2)?
                    } else {
                        group.add(values, 2, 2)?
                    }
                }
                windows.push(i as u64 + 1, groups)?;
            }
            windows.finish();
            times.push(start.elapsed());
            assert_eq!(result, baseline);
        }
        times.remove(0);
        times.sort();
        println!("scalar={scalar} times={times:?} median={:?}", times[2]);
    }
    Ok(())
}
