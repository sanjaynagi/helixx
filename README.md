# allel-rs

An experimental Rust library for high-performance population genetic statistics from local and cloud-native VCF Zarr (v2/v3, 0.4/0.5, `https://`, `http://`, `s3://`, `gs://`), PLINK 1 (`.bed`/`.bim`/`.fam`), plain or Tabix/CSI-indexed gzipped/BGZF VCF (`.vcf`/`.vcf.gz`), BCF (v2.1/v2.2), and `tskit` tree sequences (`.trees`). The default features enable `parallel` (`rayon`), VCF Zarr (`vcz`), gzip/BGZF (`gzip`), and cloud object storage (`cloud`). Disable default features for the zero-dependency in-memory, PLINK 1, plain VCF, uncompressed BCF, and `tskit` API (or enable `--no-default-features --features parallel` for multi-core compute without `zarrs`/`blosc-src`).

## Run the example

Use stable Rust (tested with 1.100.1). The tiny store is included.

```sh
cargo test --release
cargo test --no-default-features
cargo run --release --example region
cargo run --release --example scan
```

[The example](examples/scan.rs) splits samples in store order and scans bases 1 through 100,000 of contig 1. For an analysis, supply explicit sample IDs and interval bounds as below.

```rust
use allel_rs::{Callable, Region, Result, vcz::{Dataset, Filter, Options, Query}};

fn main() -> Result<()> {
    let ds = Dataset::open("tests/tiny.vcz")?;
    let query = Query {
        contig: "1",
        region: Region { start: 4, end: 10, width: 3 },
        populations: [&["s0", "s1"], &["s2", "s4"]],
        filter: Filter::Pass,
    };
    let options = Options {
        workers: 4,
        callable: Callable::Intervals(&[(4, 6), (9, 10)]),
        ..Options::default()
    };
    let metrics = ds.scan(&query, options, |w| {
        println!("{}-{} {:?} {} {:?}", w.start, w.end, w.pi, w.dxy, w.fst());
    })?;
    eprintln!("{metrics:?}");
    Ok(())
}
```

## Interpretation and limits

- Coordinates are one-based and inclusive. The last window may be shorter. Positions on the requested contig must be non-decreasing within and across inspected chunks, including masked and filtered records. Retained positions must be unique. An error late in the scan can occur after earlier windows have been emitted.
- Supply sorted, disjoint inclusive callable intervals or use `Callable::All` (the default). Both records and per-base denominators respect the mask. Unrecorded callable bases are treated as invariant. Verify the bounds yourself. A window with no callable bases returns NaN for π and Dxy. Missing estimates add zero to per-base sums. Inspect each window's contributing counts to distinguish insufficient calls from observed invariance.
- Observed alleles in partial calls count. A value of -1 is missing and -2 is trailing ploidy padding. Hudson’s FST uses a ratio of sums over sites with at least two called chromosomes in each group. A zero denominator returns None.
- Tested with bio2zarr 0.2.1, VCF Zarr 0.4 and 0.5, Zarr v2 and Zarr v3 (Blosc, CRC32C, Gzip, Zstd, and sharding codecs via `zarrs`), variable-length UTF-8 identifiers, signed positions and int8 or int16 genotypes. Requires aligned variant chunks and unsplit ploidy, filter and allele axes. Supports one to four distinct uppercase A/C/G/T alleles, including reference-only records with empty ALT slots. Selected int16 calls must fit the SNP representation. `Filter::Pass` requires a PASS column and excludes contradictory flags. `Filter::All` also works without filter metadata. Unsupported selected records cause errors.
- Cloud-native VCF Zarr ([src/vcz/cloud.rs](src/vcz/cloud.rs), `cloud` feature, enabled by default): pass `https://`, `http://`, `s3://`, or `gs://` directly to `Dataset::open` (or `Dataset::open_uri`) and the Python bindings (`scan_windows`, `qc_scan`, `load_dosages`).
  - Uses pooled keep-alive HTTP/HTTPS connections (`ureq` + `native-tls`) shared across `rayon` workers, bounded retry with exponential backoff on HTTP 429/5xx and transport errors (respects numeric `Retry-After`), and releases the Python GIL (`py.detach`) during all VCZ I/O.
  - Loads consolidated Zarr v2 `.zmetadata` in a single GET on open (with lazy metadata caching for individual `.zarray`/`.zattrs`/`.zgroup`/`zarr.json`).
  - Coalesces HTTP `Range` requests (`206 Partial Content`, gap ≤ 64 KiB) and caches Zarr v3 shard index footers via `ArrayShardedReadableExtCache` so sharded stores only transfer needed sub-chunks.
  - Supports public S3/GCS/HTTP buckets unsigned, private S3 with zero-dependency pure-Rust AWS SigV4 (`AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, optional `AWS_SESSION_TOKEN`, `AWS_REGION`/`AWS_DEFAULT_REGION`, and `AWS_ENDPOINT_URL` for R2/MinIO/LocalStack), and private GCS via bearer token (`GOOGLE_OAUTH_ACCESS_TOKEN` or `GCS_BEARER_TOKEN`).
  - Verify end-to-end against a local Range-capable HTTP server (Zarr v2 4-worker scan, 503 retry, consolidated `.zmetadata`, Zarr v3 sharding, and SigV4 headers) with `python scripts/test_cloud.py`.
  - Test against live MalariaGEN Ag3 *Vgsc* data (fetched into a temporary standard VCF Zarr 0.5 store via auxiliary script, keeping no MalariaGEN-specific adaptors in the library) with `python scripts/test_ag3_cloud.py` (requires `gcloud` credentials).
- Additional input readers sharing the same `io::{DosageBlock, QcSummary, SampleQc, Filter, Query, RegionQuery}` types:
  - PLINK 1 binary filesets ([src/plink.rs](src/plink.rs)): zero-dependency SNP-major `.bed`/`.bim`/`.fam` reader with 1 KB 2-bit lookup-table decoding (`PlinkOrder::CountA1` default or `CountA2`), direct region seeking, `load_dosages`, `qc_scan`, `multi_pop_counts`, and `scan_windows`. Always available, even with `--no-default-features`.
  - Plain and gzipped/BGZF VCF ([src/vcf.rs](src/vcf.rs)): streaming raw-byte parser with magic-byte gzip detection (multi-member BGZF via `flate2` + `zlib-rs` under the `gzip` feature), automatic sibling Tabix (`.tbi`) / CSI (`.csi`) random-access seeking ([src/vcf/index.rs](src/vcf/index.rs)), arbitrary `FORMAT` column ordering, phased/unphased/partial/haploid/multiallelic `GT`, optional `skip_non_snps`, `load_dosages`, `qc_scan`, `multi_pop_counts`, and `scan_windows`. Plain `.vcf` requires zero additional dependencies.
  - BCF v2.1 / v2.2 ([src/bcf.rs](src/bcf.rs)): pure-Rust reader supporting BGZF-compressed and uncompressed BCF files, automatic sibling `.csi` random-access seeking, `load_dosages`, `qc_scan`, `multi_pop_counts`, and `scan_windows`.
  - `tskit` `.trees` ([src/tskit.rs](src/tskit.rs)): pure-Rust, zero-dependency kastore v1.0 loader (`--no-default-features`) with direct $O(N + E + M)$ branch and site statistics (`diversity`, `divergence`, `fst`, `segregating_sites`, `tajimas_d`, `f2`, `f3`, `f4`, `allele_frequency_spectrum`), `site_counts`, and haploid/diploid `load_dosages`.
- An optional region index prunes variant chunks. Positions are checked within each candidate chunk. Set `use_index: false` to force coordinate scanning. Only selected genotype tiles are decoded. Use complete, trusted stores with accurate indexes. The reader checks index ordering, bounds and chunk coverage. Pruned chunks are not inspected. The index must accurately describe the data. Absent int8 Blosc tiles use the numeric fill value or zero for bio2zarr null fill. Keep stores immutable during scans.
- The default is one worker. Each worker slot holds one tile and one block of counts. The dataset caches the last parallel worker pool. An ordered queue reuses one buffer per active slot and delivers results on the calling thread. The default 256 MiB scratch estimate covers the index chunk, per-block buffers and codec allowances. Sample metadata, thread stacks, allocator retention and unusual variable-length strings can increase RSS. Index memory scales with the physical index chunk, which may cover the entire store. Use `use_index: false` to avoid that allocation. The budget controls concurrency and cannot enforce a process memory ceiling.
- The common C-order Blosc layouts (`call_genotype` int8, `variant_contig`/`variant_position` little-endian signed integers, `variant_filter` bool, and `vlen-utf8` `variant_allele`) decode directly into reused buffers via the C Blosc context API. Other supported layouts use zarrs. `Dataset::visit_calls` provides a serial raw-call callback in tile order. `Dataset::decode` measures selection and decoding without counting. Metrics exclude opening, track setup separately and sum stage times across workers. Storage byte counts are isolated per scan. The `peak_batch` field measures maximum queue depth.
- For in-memory data, use `Genotypes::new` with a flat variant-major buffer, `Counts::add` for partial sample tiles, `HaplotypeMask::new` for fused two-population binary haplotype counting, and `Windows::with_mask` for streaming reduction. Call `finish()` to emit the final and trailing empty windows.
- Additional pure-Rust, dependency-free modules (available even with `--no-default-features`):
  - `sfs`: `sfs`, `sfs_folded`, `sfs_scaled`, `sfs_folded_scaled`, `joint_sfs`, `joint_sfs_folded`, `joint_sfs_scaled`, `joint_sfs_folded_scaled`, `watterson_theta`, `windowed_watterson_theta`, `tajima_d`, `moving_tajima_d`, `fay_wu_h` (unnormalized and Zeng et al. 2006 normalized), `fu_li_d`, `fu_li_f`, `block_jackknife`, `block_jackknife_ratio`.
  - `genotype`: `observed_heterozygosity`, `observed_heterozygosity_per_sample`, `heterozygosity_expected`, `inbreeding_coefficient`, `hwe_exact_test` (Wigginton et al. 2005), `weir_cockerham_fst`, `windowed_weir_cockerham_fst`.
  - `ld`: `rogers_huff_r`, `rogers_huff_r_between`, `bounded_ld`, `locate_unlinked`.
  - `selection`: `garud_h`, `moving_garud_h`, `garud_g`, `moving_garud_g` (Harris et al. 2018 unphased multilocus genotype analog), `pbs` (normed or unnormed), `ehh_decay`, `xpehh`, `ihs`, `nsl`, `xpnsl`, `haplotype_diversity`, `moving_haplotype_diversity`, `standardize`, `standardize_by_allele_count`.
  - `pca`: `pca` (exact symmetric Gram Jacobi for `min(n_variants, n_samples) <= 512`) and `randomized_pca` (Halko–Martinsson–Tropp subspace iteration) with `Patterson`, `Standard`, and `Center` scalers plus `transform`.
  - `distance`: `pairwise_distance` (`Cityblock`, `Euclidean`, `SqEuclidean`, `Hamming`, missing-aware `GeneticDistance`), `pairwise_dxy`, `all_pairs_fst`, `grm` (`GrmMethod::{VanRaden, Yang}`), `king_kinship` (bit-parallel Manichaikul et al. 2010 Eq. 9), `to_square`.
  - `roh`: `roh_mhmm` — exact gap-skipping Multinomial HMM Viterbi (`O(M)` RAM) with precomputed power-of-two transition matrices.
  - `pc_relate`: `pc_relate` — Conomos et al. (2016) ancestry-adjusted kinship (`phi`), `k0`, and `k2` via `symmetric_gram` and `popcnt` bitboards.
  - `ibis`: `find_ibd` — phase-free, 64-SNP bit-parallel IBD1 and IBD2 segment calling (Seidman et al. 2020) with exact flanking-SNP boundary refinement and error-burst merging.
  - `admixture`: `h_hat`, `patterson_f2`, `patterson_f3`, `patterson_d`, `moving_patterson_f3`, `moving_patterson_d`, `average_patterson_f3`, `average_patterson_d`, `f4_ratio`.
  - Streaming VCZ ([src/vcz/stream.rs](src/vcz/stream.rs)): `Dataset::qc_scan` (sample/variant QC, Ti/Tv, exact HWE, folded SFS, Watterson's θ, Tajima's D), `Dataset::multi_pop_counts` (`K >= 2` disjoint populations in one pass), and `Dataset::load_dosages` (diploid dosage matrix ready for PCA/IBIS/KING/LD).
  - Cross-check against `scikit-allel 1.3.13` (and NumPy references when SciPy is absent) with `cargo build --release --example validate_stats --example bench_dist_adm --example bench_ibis_kit --locked && python scripts/validate_stats.py && python scripts/bench_dist_adm.py && python scripts/validate_kit.py && target/release/examples/bench_ibis_kit bench`.

## Python bindings (PyO3 + NumPy)

Enable the optional `python` feature to build a native `cdylib` exposing coarse-grained, zero-copy NumPy entry points (`sfs`, `sfs_folded`, `joint_sfs_folded`, `watterson_theta`, `windowed_watterson_theta`, `tajima_d`, `moving_tajima_d`, `fay_wu_h`, `fu_li_d`, `fu_li_f`, `observed_heterozygosity`, `inbreeding_coefficient`, `hwe_exact_test`, `weir_cockerham_fst`, `windowed_weir_cockerham_fst`, `all_pairs_fst`, `roh_mhmm`, `pc_relate`, `rogers_huff_r`, `locate_unlinked`, `moving_garud_h`, `moving_garud_g`, `pbs`, `ehh_decay`, `xpehh`, `ihs`, `nsl`, `xpnsl`, `pca`, `pairwise_distance`, `grm`, `king_kinship`, `find_ibd`, `patterson_f2`, `average_patterson_f3`, `average_patterson_d`, `scan_windows`, `qc_scan`, `load_dosages`, `read_plink_dosages`, `plink_qc_scan`, `plink_scan_windows`, `read_vcf_dosages`, `vcf_qc_scan`, `vcf_scan_windows`, `read_bcf_dosages`, `bcf_qc_scan`, `bcf_scan_windows`, `PyTreeSequence`, `tskit_info`, `tskit_diversity`, `tskit_divergence`, `tskit_fst`, `tskit_segregating_sites`, `tskit_tajimas_d`, `tskit_f2`, `tskit_f3`, `tskit_f4`, `tskit_afs`, `tskit_load_dosages`).

```sh
# With maturin:
maturin develop --release --features python

# Or directly via cargo on macOS (without installing maturin):
PYO3_PYTHON="$(pwd)/.venv/bin/python" \
  RUSTFLAGS="-C link-arg=-undefined -C link-arg=dynamic_lookup" \
  cargo build --release --features python --lib
python scripts/test_python.py
```

## Real haplotype benchmark

After installing the pinned Python environment and building the release examples below, run `python scripts/panel.py /path/to/f1529c`. The script expects `f1529c_origins_haplotypes.npz` and `f1529c_haplotype_background.csv` from the local Bouaké analysis. It creates a temporary haploid VCF Zarr store, checks the round trip and compares five windows with scikit-allel. No panel data are distributed here.

## Reproduce the local comparison

Python is only needed to regenerate stores and run comparisons. Run from the project root. The benchmark data are generated locally and ignored by Git. Skip generation for stores already present.

```sh
uv venv --python 3.12
source .venv/bin/activate
uv pip install -r scripts/requirements.txt
python scripts/reference.py tests/tiny.vcz
python scripts/fixture.py --large
python scripts/scale.py
cargo build --release --examples
python scripts/bench.py 1
python scripts/bench.py 4
target/release/examples/kernels
python scripts/rss.py  # macOS /usr/bin/time -l
```

The bundled test fixtures can be regenerated into absent output directories with `python scripts/fixture.py` and `python scripts/fixture.py --alternate`. The latter changes chunk shape and marks the second contig's record as unfiltered. Both use indexed VCF input and bio2zarr. See [benchmark results](BENCHMARKS.md) for measurements and limitations.
