#![no_main]
use helixx::{
    Callable, Region,
    io::{Filter, RegionQuery},
    pgen::PgenDataset,
};
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let Ok(dir) = tempfile::tempdir() else { return };
    let base = dir.path().join("fuzz");
    let pgen = base.with_extension("pgen");
    let pvar = base.with_extension("pvar");
    let psam = base.with_extension("psam");
    if std::fs::write(&pgen, data).is_err() {
        return;
    }
    let _ = std::fs::write(&pvar, "#CHROM\tPOS\tID\tREF\tALT\n1\t10\t.\tA\tG\n");
    let _ = std::fs::write(&psam, "#IID\nS0\nS1\nS2\nS3\n");
    if let Ok(ds) = PgenDataset::open(&pgen) {
        let q = RegionQuery {
            contig: "1",
            region: Region {
                start: 1,
                end: 1_000,
                width: 1_000,
            },
            samples: None,
            filter: Filter::All,
        };
        let _ = ds.load_dosages(&q, Callable::All);
    }
});
