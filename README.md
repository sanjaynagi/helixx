# helixx

**Ultrafast population & statistical genetics in Rust** with zero-copy Python/NumPy bindings (`abi3-py310`), a standalone CLI, and streaming local & cloud-native genomic I/O.

- **Streaming & Cloud I/O**: VCF Zarr (v2/v3, 0.4/0.5, local & `https://` / `s3://` / `gs://` with Range coalescing, SigV4, and Zarr v3 sharding), PLINK 1 (`.bed`/`.bim`/`.fam`), PLINK 2 (`.pgen`/`.pvar`/`.psam`), plain & Tabix/CSI-indexed gzipped/BGZF VCF, BCF v2.1/v2.2, `tskit` tree sequences (`.trees`), and BED / GFF3 / GTF intervals.
- **Population Genetics**: windowed $\pi$, $D_{xy}$, Hudson's & Weir–Cockerham $F_{ST}$, all-pairs $F_{ST}$, SFS / joint SFS, Watterson's $\theta$, Tajima's $D$, Fay & Wu's $H$, Fu & Li's $D/F$, Garud's $H$ & $G$, PBS, EHH, XP-EHH, iHS, nSL, XP-nSL, phased & diploid LD (`D`, `D'`, `r`, `r²`, decay, pruning, clumping), `find_roh`, and phase-free IBD (`find_ibd` / IBIS).
- **Statistical Genetics**: exact & randomized PCA, SQUAREM-accelerated ADMIXTURE EM, VanRaden/Yang GRM, bit-parallel KING kinship, PC-Relate, maximal unrelated sets, multi-trait FWL linear GWAS, IRLS + Firth logistic GWAS, rare-variant Burden / SKAT / ACAT gene scans, and PRS scoring, C+T tuning, & ridge estimation.
- **Ancient DNA**: `ancIBD` 5-state continuous-time HMM (phased haplotype & diploid `GP` posteriors), 3-state unphased diploid `{IBD0, IBD1, IBD2}` HMM (`ancibd_gp_ibd2` / `ancibd_gp_posteriors`), bit-parallel pseudo-haploid PMR & `READ` relatedness, and genomic-block-jackknifed `qp_dstat` & `qp_f3`.
- **Interactive UX**: automatic Braille + Line progress bars and spinners across CLI, terminal Python (`indicatif`), Marimo (`mo.status`), and Jupyter — with a 150 ms grace period so fast calls stay silent.

## Installation

### Python (requires Python ≥ 3.10 & NumPy)

```sh
# From PyPI (once published)
pip install helixx

# From source via maturin
pip install maturin numpy
maturin develop --release
```

### CLI binary

```sh
cargo install --path . --features cli
helixx --help
```

### Rust library

```toml
[dependencies]
helixx = "0.1"
# Or zero-dependency in-memory / PLINK 1 / plain VCF / BCF / tskit:
# helixx = { version = "0.1", default-features = false }
```

## Quick Start

### Python

```python
import numpy as np
import helixx

# Stream π, Dxy, and Hudson's FST directly from a local or cloud VCF Zarr store
wins = helixx.scan_windows(
    "tests/tiny.vcz", "1", 4, 10, 3,
    pop_a=["s0", "s1"], pop_b=["s2", "s4"],
    pass_only=True, workers=4,
)

# Zero-copy NumPy kernels (GIL released automatically)
gn = np.random.randint(0, 3, size=(50_000, 200), dtype=np.int8)
kinship = helixx.king_kinship(gn)
grm = helixx.grm(gn, method="vanraden")
coords, evr, _ = helixx.pca(gn.astype(np.float64), n_components=10, ploidy=2.0)

# Configure progress bars (auto | always | never)
helixx.set_progress(mode="auto", delay_ms=150, keep=True)
```

### CLI

```sh
helixx windows tests/tiny.vcz --contig 1 --start 4 --end 10 --window 3 \
  --pop1 s0,s1 --pop2 s2,s4 --filter pass --threads 4

helixx qc cohort.vcz --contig 2L --start 1 --end 5000000 --format json
helixx gwas cohort.pgen --contig 1 --pheno pheno.tsv --covar pcs.tsv --logistic --threads 8
helixx ibis cohort.bed --contig 1 --min-len 2000000 --threads 8
helixx admixture cohort.bed --contig 1 --k 3 --threads 8
```

Pass `--progress auto|always|never` or `--quiet` (`-q`), or set `HELIXX_PROGRESS=0|1|always|auto`.

### Rust

```rust
use helixx::{
    Callable, Region, Result,
    io::{Filter, Query},
    vcz::{Dataset, Options},
};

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
    ds.scan(&query, options, |w| {
        println!("{}-{} {:?} {} {:?}", w.start, w.end, w.pi, w.dxy, w.fst());
    })?;
    Ok(())
}
```

## Feature Flags

| Feature | Default | Description |
|---|---:|---|
| `parallel` | yes | Multi-core execution via `rayon` |
| `vcz` | yes | Local VCF Zarr v2/v3 reader (`zarrs` + Blosc/Zstd/Gzip/sharding) |
| `gzip` | yes | Gzipped/BGZF VCF & BCF decompression (`flate2` + `zlib-rs`) |
| `cloud` | yes | `https://`, `http://`, `s3://` (SigV4), `gs://` Range-coalesced VCZ |
| `progress` | off | Smooth `indicatif` progress bars & spinners (enabled by `cli` & `python`) |
| `cli` | off | Builds the `helixx` CLI binary |
| `python` | off | Builds the PyO3 + NumPy Python extension (`abi3-py310`) |

## Semantics & Compatibility Notes

- Coordinates are **1-based and inclusive** (BED files are converted automatically from 0-based half-open).
- Missing alleles are encoded as `-1` (`-2` for trailing ploidy padding in VCF Zarr).
- Cloud S3/GCS: public buckets work unsigned; private S3 uses pure-Rust AWS SigV4 (`AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, optional `AWS_SESSION_TOKEN`, `AWS_REGION`, `AWS_ENDPOINT_URL`); private GCS uses `GOOGLE_OAUTH_ACCESS_TOKEN` or `GCS_BEARER_TOKEN`.
- See [BENCHMARKS.md](BENCHMARKS.md) for methodology, hardware environment, and reproducibility scripts.

## Testing

```sh
cargo test --release --features cli
cargo test --no-default-features
python scripts/test_python.py --installed
```

## License

Licensed under the [MIT License](LICENSE).
