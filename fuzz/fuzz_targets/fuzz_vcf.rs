#![no_main]
use helixx::{
    Region,
    io::{Filter, RegionQuery},
    vcf::{VcfDataset, VcfOptions},
};
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let Ok(dir) = tempfile::tempdir() else { return };
    let path = dir.path().join("fuzz.vcf");
    if std::fs::write(&path, data).is_err() {
        return;
    }
    if let Ok(ds) = VcfDataset::open(&path) {
        let q = RegionQuery {
            contig: "1",
            region: Region {
                start: 1,
                end: 1_000_000,
                width: 1_000_000,
            },
            samples: None,
            filter: Filter::All,
        };
        let _ = ds.load_dosages(&q, VcfOptions::default());
        let _ = ds.qc_scan(&q, VcfOptions::default());
    }
});
