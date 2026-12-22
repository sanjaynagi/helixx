#![cfg(feature = "vcz")]
use allel_rs::{
    Callable, Region, Result,
    vcz::{Dataset, Filter, Options, Query},
};
use serde_json::{Value, json};
use std::{fs, path::Path};
use tempfile::TempDir;

fn copy(from: &Path, to: &Path) -> Result<()> {
    fs::create_dir_all(to)?;
    for entry in fs::read_dir(from)? {
        let src = entry?.path();
        let dst = to.join(src.file_name().unwrap());
        if src.is_dir() {
            copy(&src, &dst)?
        } else {
            fs::copy(src, dst)?;
        }
    }
    Ok(())
}
fn store() -> Result<TempDir> {
    let dir = tempfile::tempdir()?;
    copy(Path::new("tests/tiny.vcz"), dir.path())?;
    Ok(dir)
}
fn edit(root: &Path, field: &str, mutate: impl FnOnce(&mut Value)) -> Result<()> {
    let meta = root.join(field).join(".zarray");
    let mut v: Value = serde_json::from_slice(&fs::read(&meta)?)?;
    mutate(&mut v);
    fs::write(meta, serde_json::to_vec(&v)?)?;
    Ok(())
}
fn query() -> Query<'static> {
    Query {
        contig: "1",
        region: Region {
            start: 1,
            end: 4,
            width: 4,
        },
        populations: [&["s0"], &["s1"]],
        filter: Filter::All,
    }
}
#[test]
fn absent_filters_index_and_fill_values() -> Result<()> {
    let tmp = store()?;
    let p = tmp.path();
    for field in ["filter_id", "variant_filter", "region_index"] {
        fs::remove_dir_all(p.join(field))?;
    }
    fs::remove_file(p.join("call_genotype/0.0.0"))?;
    for fill in [0, -1] {
        edit(p, "call_genotype", |v| v["fill_value"] = json!(fill))?;
        let ds = Dataset::open(p)?;
        let m = ds.visit_calls(&query(), |c| assert_eq!(c.values, [fill as i8; 2]))?;
        assert_eq!((m.index_chunks, m.genotype_chunks), (0, 1));
        assert!(
            ds.scan_all_callable(
                &Query {
                    filter: Filter::Pass,
                    ..query()
                },
                |_| {}
            )
            .is_err()
        );
    }
    Ok(())
}
#[test]
fn empty_store_and_invalid_grid() -> Result<()> {
    let tmp = store()?;
    let p = tmp.path();
    for field in [
        "variant_contig",
        "variant_position",
        "variant_allele",
        "variant_filter",
        "region_index",
        "call_genotype",
    ] {
        edit(p, field, |v| v["shape"][0] = json!(0))?;
    }
    let ds = Dataset::open(p)?;
    let mut result = vec![];
    let m = ds.scan_all_callable(&query(), |w| result.push(w))?;
    assert_eq!(result[0].sites, 0);
    assert_eq!(m.genotype_chunks, 0);
    edit(p, "call_genotype", |v| {
        v["chunks"] = json!([usize::MAX, 2, 2])
    })?;
    assert!(Dataset::open(p).is_err());
    Ok(())
}
#[test]
fn uncompressed_wide_calls_and_malformed_index() -> Result<()> {
    let tmp = store()?;
    let p = tmp.path();
    edit(p, "call_genotype", |v| {
        v["compressor"] = Value::Null;
        v["dtype"] = json!("<i2")
    })?;
    let gt = p.join("call_genotype/0.0.0");
    fs::write(
        &gt,
        [0i16, 1, 0, 1, 0, 2, 1, -1].map(i16::to_le_bytes).concat(),
    )?;
    let ds = Dataset::open(p)?;
    let m = ds.scan_all_callable(&query(), |w| assert_eq!(w.sites, 2))?;
    assert_eq!(m.decoded_genotype_bytes, 16);
    fs::write(&gt, [128i16; 8].map(i16::to_le_bytes).concat())?;
    assert!(ds.scan_all_callable(&query(), |_| {}).is_err());
    edit(p, "region_index", |v| v["compressor"] = Value::Null)?;
    fs::write(
        p.join("region_index/0.0"),
        [1, 0, 1, 4, 4, 2, 0, 0, 5, 10, 10, 2, 2, 1, 1, 1, 1, 1],
    )?;
    assert!(
        Dataset::open(p)?
            .decode(&query(), Options::default())
            .is_err()
    );
    Ok(())
}
#[test]
fn reject_unsorted_before_filters_in_all_modes() -> Result<()> {
    let tmp = store()?;
    let p = tmp.path();
    fs::remove_dir_all(p.join("region_index"))?;
    edit(p, "variant_position", |v| v["compressor"] = Value::Null)?;
    let options = Options {
        callable: Callable::Intervals(&[(1, 3)]),
        workers: 2,
        ..Default::default()
    };
    for (first, second) in [([4, 1], [5, 10]), ([1, 4], [3, 10]), ([1, 1], [5, 10])] {
        fs::write(p.join("variant_position/0"), first)?;
        fs::write(p.join("variant_position/1"), second)?;
        let ds = Dataset::open(p)?;
        assert!(ds.scan(&query(), options, |_| {}).is_err());
        assert!(ds.visit_calls(&query(), |_| {}).is_err());
        assert!(ds.decode(&query(), options).is_err());
    }
    Ok(())
}

// Zarr v2 vlen-utf8 stores the element count then length-prefixed strings.
fn strings(values: &[&str]) -> Vec<u8> {
    let mut out = (values.len() as u32).to_le_bytes().to_vec();
    for v in values {
        out.extend((v.len() as u32).to_le_bytes());
        out.extend(v.as_bytes());
    }
    out
}
#[test]
fn only_pass_and_reject_invalid_retained_alleles() -> Result<()> {
    let temp = store()?;
    let p = temp.path();
    edit(p, "filter_id", |v| {
        v["compressor"] = Value::Null;
        v["shape"] = json!([2]);
        v["chunks"] = json!([2]);
    })?;
    fs::write(p.join("filter_id/0"), strings(&["PASS", "LowQual"]))?;
    edit(p, "variant_filter", |v| {
        v["compressor"] = Value::Null;
        v["shape"] = json!([5, 2]);
        v["chunks"] = json!([2, 2]);
    })?;
    fs::write(p.join("variant_filter/0.0"), [1, 0, 1, 1])?;
    edit(p, "variant_allele", |v| v["compressor"] = Value::Null)?;
    let ds = Dataset::open(p)?;
    for alt in ["AC", "A", "c", "*"] {
        fs::write(
            p.join("variant_allele/0.0"),
            strings(&["A", "C", "", "A", alt, ""]),
        )?;
        assert!(ds.scan_all_callable(&query(), |_| {}).is_err());
        let m = ds.scan_all_callable(
            &Query {
                filter: Filter::Pass,
                ..query()
            },
            |w| assert_eq!(w.sites, 1),
        )?;
        assert_eq!(m.excluded, 1);
    }
    fs::write(
        p.join("variant_allele/0.0"),
        strings(&["A", "", "", "A", "C", "G"]),
    )?;
    fs::remove_file(p.join("call_genotype/0.0.0"))?;
    ds.scan_all_callable(&query(), |w| assert_eq!(w.dxy, 0.))?;
    Ok(())
}

#[test]
fn independent_concurrent_metrics_and_worker_errors() -> Result<()> {
    let ds = Dataset::open("tests/tiny.vcz")?;
    assert!(
        ds.decode(
            &query(),
            Options {
                workers: 0,
                ..Default::default()
            }
        )
        .is_err()
    );
    let opts = Options {
        workers: 2,
        ..Default::default()
    };
    let expected = ds.decode(&query(), opts)?.bytes_read;
    std::thread::scope(|scope| {
        for _ in 0..4 {
            scope.spawn(|| {
                for _ in 0..10 {
                    assert_eq!(ds.decode(&query(), opts).unwrap().bytes_read, expected);
                }
            });
        }
    });
    Ok(())
}
