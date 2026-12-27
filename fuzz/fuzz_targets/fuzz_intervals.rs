#![no_main]
use helixx::intervals::{merge_intervals, parse_bed, parse_gff};
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    if let Ok(s) = std::str::from_utf8(data) {
        if let Ok(ivs) = parse_bed(s) {
            let pairs: Vec<(u64, u64)> = ivs.iter().map(|iv| (iv.start, iv.end)).collect();
            let merged = merge_intervals(&pairs);
            for w in merged.windows(2) {
                assert!(w[0].1.saturating_add(1) < w[1].0);
            }
        }
        let _ = parse_gff(s, None);
    }
});
