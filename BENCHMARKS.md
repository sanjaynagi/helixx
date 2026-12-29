# Benchmark results after evolutionary optimisation pass

## Optimisation summary

An OpenEvolve-style evaluate–verify–compare loop (isolated kernel benchmarks with exact differential checks before integration; `openevolve-run` is not installed locally) identified and resolved three bottlenecks:

1. **Scattered haplotype counting (`HaplotypeMask`)** — single-pass sequential 16-byte lane accumulation across two disjoint populations with exact fallback to 4-way unrolled `Counts::add_haplotypes` for non-binary or multiallelic rows. Zero `unsafe` code; portable auto-vectorisation on ARM64 and x86-64.
2. **Exact biallelic `u64` pairwise math (`Counts::within` / `Counts::between`)** — replaces `u128` 4-allele loops when `alleles[2..]` are zero and `n, m <= u32::MAX` (bit-for-bit identical `f64` output; falls back to `u128` otherwise).
3. **Metadata direct Blosc decoding & reusable chunk buffers** — extends direct Blosc decoding to `variant_contig`, `variant_position`, `variant_filter` and `vlen-utf8` `variant_allele` with strict header/typesize/size checks and reusable `Block` buffers via `Local::read_into`.

## Bouaké Ag3 haplotypes

The local F1529C panel contains 454 phased Anopheles coluzzii haplotypes at 6,810 positions. The query selects Ghana (113 haplotypes) and Burkina Faso (111) in their original column order. Each run computes both populations’ π, Dxy and Hudson’s FST in five non-overlapping 10 kb windows from 2,406,079 through 2,448,462 inclusive. The last window is clipped. This carrier and background-control panel was ascertained for a different analysis. Treat these measurements as computational benchmarks only.

Median milliseconds and observed min–max over ten measured calls after one warm-up on an Apple M4.

| Input and workers | Before | After | scikit-allel | Speedup vs scikit-allel |
| --- | ---: | ---: | ---: | ---: |
| Resident haplotypes, 1 | 0.577 (0.508–0.602) | **0.161 (0.158–0.167)** | 2.149 (2.122–2.231) | **13.32×** |
| Local VCF Zarr, 1 | 3.810 (3.574–4.234) | **3.626 (3.390–3.925)** | 32.199 (31.644–32.970) | **8.88×** |
| Local VCF Zarr, 4 | 1.584 (1.498–1.681) | **1.503 (1.470–1.659)** | 18.480 (18.319–18.834) | **12.30×** |

[The panel script](scripts/panel.py) aligns country labels through the saved subset indices. The archive supplies positions and binary allele codes. For the I/O benchmark, the script assigns placeholder contig 1, A/C labels, anonymised group-prefixed IDs and PASS flags. It converts via bio2zarr and checks every position and haplotype against the original. The temporary store uses 512 × 128 × 1 tiles. The Rust scan requests 56 tiles and selects 1,525,440 haploid calls. Conversion, verification and process startup are outside timing.

Each storage call opens the store, resolves samples, selects sites and computes summaries. Python reads the small panel in full using Zarr Python. Rust streams tiles. Resident calls start with the same variant-major matrix, known positions and group indices and include allele counting using `HaplotypeMask`. The [Rust executable](examples/panel.rs) checks every repetition and the resident result against its first scan. Python checks the Rust output against its independent reference, including site counts, both diversity estimates, divergence, numerator, denominator and FST, with absolute and relative tolerances of 1e-12. All five windows agreed.

## Dense synthetic comparison

The pinned synthetic input has 100,000 biallelic diploid SNPs, 1,000 samples in two contiguous groups and a single 100 kb window. The Python baseline validates ordering and allele labels. Both resident tests process consecutive rows from identical decoded arrays, with Python reducing 1,000-variant blocks. Five warm measurements follow one warm-up. Times are median milliseconds with min–max ranges.

| Workers | Python scan | Rust scan | Rust decode | Speedup | Scan / decode throughput |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 598.28 (597.92–608.94) | **94.57 (94.04–98.53)** | 90.81 (89.53–92.61) | **6.33×** | **96.0%** |
| 4 | 501.01 (500.04–503.04) | **28.01 (27.93–28.80)** | 26.90 (26.76–27.57) | **17.89×** | **96.0%** |

Both one-worker and four-worker scans now exceed the **95% decode-efficiency target**. The four-worker scan processes about 3.57 billion genotypes/s, decoding 400 genotype tiles (200 million bytes) and reading 20,106,936 storage bytes including selection fields and index, excluding open.

On the instrumented dense scan (`examples/kernels`), the `u64` fast path and direct metadata Blosc reduced:

| Metric | Before | After | Change |
| --- | ---: | ---: | ---: |
| Dense resident kernel | 4.38 ms (4.28–4.42) | **3.64 ms (3.62–3.67)** | **1.20× faster** (69.9× vs Python 254.0 ms) |
| Dense `selection_time` (sum 4w) | 56.35 ms | **11.45 ms** | **4.92× faster** |
| Heap allocations | 8,419 | **4,319** | **−48.7%** |
| Cumulative bytes allocated | 28.66 MB | **3.39 MB** | **−88.2%** |

The Rust scalar reference took 242.98 ms (239.73–244.67) and one-worker Python 253.97 ms (253.54–255.65).

## Corrected memory test

[The scale script](scripts/scale.py) repeats compressed tiles with shifted coordinates to measure sequence-length scaling. It recreates the index as one physical chunk, matching the converter. Its shape grows from 100 × 6 to 1,000 × 6. Four workers stream output, with 1,000 × 250 × 2 genotype tiles, a 256 MiB scratch estimate limit and four in-flight slots. [The RSS test](scripts/rss.py) checks 400 versus 4,000 genotype tile requests and equal summaries in all repeated windows. Each series uses five fresh macOS processes per size after warm-up.

| Series | 100k variants, median RSS | 1M variants, median RSS | Growth |
| --- | ---: | ---: | ---: |
| Before (series 1 / 2) | 16.38 MB / 15.37 MB | 16.79 MB / 17.53 MB | +2.50% / +14.07% |
| **After series 1** | **15,040,512 B** (14.20–15.37 MB) | **15,171,584 B** (14.35–15.32 MB) | **+0.87%** |
| **After series 2** | **14,483,456 B** (14.29–15.17 MB) | **15,302,656 B** (15.16–16.38 MB) | **+5.66%** |

Absolute peak RSS dropped by ~1–2 MB across both sizes. The 5% RSS growth target is nearly met on median (+0.87% and +5.66%), but macOS `maximum resident set size` varies ±1 MB across launches and the single-chunk `region_index` grows with variant block count.

## Post-0.1 statistics benchmarks

Measured via `cargo build --release --example bench_stats --locked && python scripts/bench_stats.py /path/to/f1529c` on Apple M4. Every benchmark output is numerically validated against `scikit-allel 1.3.13` (independent NumPy formula for `garud_g`, exact Patterson scaling + `np.linalg.svd` for PCA since `scipy` is not installed in `.venv`).

### Synthetic diploid cohort (2,000 variants × 200 samples, 3 pops)

| Workload | helixx ms (min–max) | scikit-allel / NumPy ms (min–max) | Speedup |
| --- | ---: | ---: | ---: |
| `windowed_tajima_d` (100/10) | 0.027 (0.027–0.030) | 3.954 (3.867–4.070) | **147.00×** |
| `pbs` (50/10, normed) | 0.018 (0.018–0.027) | 2.122 (2.071–2.202) | **115.95×** |
| `windowed_garud_g` (100/20, numpy) | 0.478 (0.470–0.589) | 15.583 (15.450–15.863) | **32.59×** |
| `sfs_folded` | 0.003 (0.003–0.006) | 0.027 (0.026–0.043) | **9.22×** |
| `weir_cockerham_fst` (3 pops) | 1.786 (1.725–2.051) | 10.196 (10.107–10.532) | **5.71×** |
| `observed_heterozygosity` | 0.663 (0.570–1.306) | 3.327 (3.229–3.491) | **5.02×** |
| `watterson_theta` | 0.008 (0.008–0.008) | 0.030 (0.029–0.042) | **3.88×** |
| `rogers_huff_r` (200×200) | 0.251 (0.235–0.274) | 4.049 (3.734–4.067) | **16.14×** |
| `rogers_huff_r` (5% missing) | 0.559 (0.507–0.638) | 4.775 (4.624–4.898) | **8.54×** |
| `pca` exact (2000×200, numpy svd) | 10.612 (10.064–11.092) | 12.893 (12.724–13.369) | **1.21×** |
| `pca` randomized (2000×200, numpy svd) | 10.915 (10.825–10.942) | 12.893 (12.724–13.369) | **1.18×** |

### Real Bouaké Ag3 haplotypes (6,810 variants × 454 haplotypes, GH=113, BF=111)

| Workload | helixx ms (min–max) | scikit-allel ms (min–max) | Speedup |
| --- | ---: | ---: | ---: |
| `windowed_tajima_d` (100/10) | 0.021 (0.020–0.029) | 12.012 (11.664–12.389) | **571.99×** |
| `ehh_decay` (500×454) | 0.215 (0.213–0.228) | 13.193 (13.024–13.935) | **61.33×** |
| `windowed_garud_h` (100/10) | 4.820 (4.751–4.856) | 84.932 (84.376–85.528) | **17.62×** |
| `xpehh` (1000 vars, GH vs BF) | 4.167 (4.147–4.189) | 15.061 (14.959–15.266) | **3.61×** |

Key optimisations from this benchmark pass: bit-parallel `u64` equivalence-class splitting in `xpehh` (54.57 → 4.93 ms, **11.1× faster**), `FxHasher` in `garud_h`/`garud_g` (1.7–2.3× faster), pre-centered normalized rows in `rogers_huff_r` (2.46 → 1.42 ms), and Householder tridiagonalization + implicit QL (`tred2`/`tqli`) with `rayon` Gram/matmul parallelization under feature `vcz` in `pca` (69.90 → 12.02 ms exact, 16.64 → 11.20 ms randomized).

## Pairwise distance & admixture (5,000 variants, 120 samples / 4 pops)

Measured via `cargo build --release --example bench_dist_adm --locked && python scripts/bench_dist_adm.py` on Apple M4. Every output matched `scikit-allel 1.3.13` (or NumPy `pdist` reference since `scipy` is not installed in `.venv`) to `rtol=1e-12, atol=1e-12`.

| Workload | helixx ms (min–max) | scikit-allel / NumPy ms (min–max) | Speedup |
| --- | ---: | ---: | ---: |
| `pdist` euclidean (numpy) | 0.636 (0.587–0.824) | 29.270 (28.919–29.353) | **46.05×** |
| `pdist` hamming (numpy) | 1.049 (0.987–1.210) | 37.943 (37.824–38.584) | **36.18×** |
| `pdist` cityblock (numpy) | 1.262 (0.588–1.581) | 29.225 (28.722–31.169) | **23.15×** |
| `windowed_patterson_d` (200/50) | 0.030 (0.030–0.034) | 0.531 (0.512–0.610) | **17.40×** |
| `windowed_patterson_f3` (200/50) | 0.035 (0.034–0.039) | 0.525 (0.504–0.570) | **15.23×** |
| `average_patterson_d` (blen=200) | 0.044 (0.043–0.067) | 0.472 (0.433–0.536) | **10.79×** |
| `average_patterson_f3` (blen=200) | 0.047 (0.047–0.053) | 0.459 (0.437–0.474) | **9.72×** |
| `patterson_f2` | 0.034 (0.034–0.044) | 0.212 (0.204–0.225) | **6.26×** |

## Bit-parallel IBIS IBD calling & KING kinship

Measured via `target/release/examples/bench_ibis_kit bench` on Apple M4 with 100 diploid samples × 20,000 SNPs (4,950 pairs, **99 million SNP-pair comparisons**; parallelized with `rayon` under feature `vcz`):

| Workload | Time | Throughput | Result |
| --- | ---: | ---: | --- |
| `ibis::find_ibd` (IBD1 + IBD2) | **6.88 ms** | **14.4B SNP-pairs/s** | 3 exact planted segments, 0 false positives |
| `distance::king_kinship` | **6.23 ms** | **15.9B SNP-pairs/s** | 4,950 pairs, twin = 0.5000 |

## Genomic Relationship Matrix (5,000 variants × 200 samples, 2% missing)

Pure safe Rust (64-variant cache-blocked transpose + shared 4×2 register-blocked `symmetric_gram` with `rayon` under feature `vcz`) compared against NumPy Apple Accelerate BLAS (`dgemm`). Both methods matched NumPy to `rtol=1e-12, atol=1e-12`.

| Method | helixx ms | NumPy Accelerate ms | Notes |
| --- | ---: | ---: | --- |
| `grm` VanRaden (2008) | **3.57 ms** | 2.26 ms | 0.63× vs AMX `dgemm` (zero BLAS dep) |
| `grm` Yang et al. (2010 / GCTA) | **3.46 ms** | 2.39 ms | 0.69× vs AMX `dgemm` (zero BLAS dep) |

## Additional input formats (PLINK 1, VCF, VCF.GZ)

Measured on an Apple M4 using [scripts/test_inputs.py](scripts/test_inputs.py) on a synthetic 10,000-variant × 500-sample diploid dataset (5 million genotypes, 2% missing; median ms over 7 repetitions after 1 warm-up for Rust, 3 for `scikit-allel`). All outputs match `scikit-allel` exactly.

| Format and operation | helixx | scikit-allel `read_vcf` | Speedup |
| --- | ---: | ---: | ---: |
| PLINK 1 `.bed` dosages | 4.95 ms | — | ~1.01B genotypes/s |
| PLINK 1 `.bed` windows (π, Dxy, FST) | 13.29 ms | — | branchless LUT |
| Plain `.vcf` dosages | 31.00 ms | 216.22 ms | 6.97× |
| Gzipped `.vcf.gz` dosages | 43.40 ms | 229.20 ms | 5.28× |

VCF Zarr 0.4 metadata and real Zarr v3 (`zarr 3.4.2`, `zstd` codec) stores also passed `scan_windows`, `qc_scan`, and `load_dosages` equivalence checks against `tests/tiny.vcz`.

## Live GCS MalariaGEN Ag3 (*Vgsc*, `2L:2,350,000–2,460,000`)

Tested via the auxiliary script [scripts/test_ag3_cloud.py](scripts/test_ag3_cloud.py) (no MalariaGEN-specific adaptors in the library). The script fetches `AG1000G-GH` (100 samples) and `AG1000G-BF-A` (181 samples) with `dt_20200416/gamb_colu` site filters from `gs://vo_agam_release_master_us_central1/v3` (62,592 passing and 43,181 filtered sites in the queried region) into a temporary standard consolidated VCF Zarr 0.5 store and serves it over HTTP to the generic `helixx` cloud reader (`scan_windows`, `qc_scan`, `load_dosages`).

Earlier prototype measurements with a removed in-library federated reader showed 2.82 s open (4 consolidated `.zmetadata` stores), 16.82 s serial vs 7.97 s `rayon`-parallel tile fetch (11 `POS` chunks, 12 `GT` tiles, 29.34 MB), and exact agreement with `scikit-allel` (`|ΔFST| ≤ 2.78 × 10⁻¹⁷`).

## Shared-kernel evolutionary optimisation

Three hot kernels shared across multiple statistics were optimised using an OpenEvolve-style two-round differential evaluator ([examples/evolve_shared.rs](examples/evolve_shared.rs); `openevolve-run` is not installed locally, so candidate generation followed the same manual-loop differential contract):

| Shared kernel & callers | Before | After | Speedup | Max error |
| --- | ---: | ---: | ---: | ---: |
| `DiploidBitboards::pack` 20k × 100 (`king_kinship`, `ibis::find_ibd`) | 6.878 ms | **0.274 ms** | **25.1×** | exact |
| `DiploidBitboards::pack` 20k × 500 (`king_kinship`, `ibis::find_ibd`) | 34.214 ms | **1.008 ms** | **33.9×** | exact |
| `bit_split_once` `w=4` (`ehh_decay`, `xpehh`, `ihs`, `nsl`, `xpnsl`) | 0.0773 ms | **0.0218 ms** | **3.55×** | exact |
| `bit_split_once` `w=8` (≤512 haplotypes, e.g. Ag3) | 0.1852 ms | **0.0965 ms** | **1.92×** | exact |
| `symmetric_gram` 200 × 5,000 (`pca`, `grm`) | 2.256 ms | **1.413 ms** | **1.60×** | 5.13 × 10⁻¹⁶ |
| `symmetric_gram` 500 × 2,000 (`pca`, `grm`) | 5.218 ms | **3.450 ms** | **1.51×** | 3.61 × 10⁻¹⁶ |

End-to-end impact on the real callers:
- `KING kinship` (100 × 20k SNPs): **6.23–6.77 ms → 0.70 ms** (**~9× faster**).
- `IBIS find_ibd` (100 × 20k SNPs, 99M SNP-pairs): **6.88–9.31 ms → 2.68 ms** (**~2.6–3.5× faster**).
- `GRM VanRaden` (5,000 × 200, 2% missing): **3.567 ms → 2.883 ms** (0.63× → **0.75×** vs NumPy AMX Accelerate).
- `GRM Yang` (5,000 × 200, 2% missing): **3.460 ms → 2.714 ms** (0.69× → **0.89×** vs NumPy AMX Accelerate).
- `xpehh` (real Ag3, 1,000 variants, GH vs BF): **4.209 ms (3.55×) → 3.921 ms (3.85×)**.
- `pca exact` (2,000 × 200): **10.612 ms (1.21×) → 10.349 ms (1.27×)**.

## Waves 1–3 targeted optimisations

All remaining compute and I/O bottlenecks identified after the shared-kernel pass were optimised in pure safe Rust and verified against `scikit-allel` / NumPy references (Apple M4, median ms):

| Workload | Before | After | Internal gain | vs `scikit-allel` / NumPy |
| --- | ---: | ---: | ---: | ---: |
| `observed_heterozygosity` (2,000 × 200) | 0.669 ms | **0.136 ms** | **4.92×** | **25.90×** |
| `weir_cockerham_fst` (2,000 × 200, 3 pops) | 1.743 ms | **0.413 ms** | **4.22×** | **25.08×** |
| `pdist hamming` (5,000 × 120) | 1.072 ms | **0.476 ms** | **2.25×** | **84.92×** |
| `pdist euclidean` (5,000 × 120) | 0.700 ms | **0.492 ms** | **1.42×** | **62.73×** |
| `windowed_garud_h` (real Ag3, 6,810 × 454) | 4.804 ms | **2.509 ms** | **1.91×** | **34.93×** |
| `windowed_garud_g` (2,000 × 200) | 0.486 ms | **0.389 ms** | **1.25×** | **43.51×** |
| `GRM VanRaden` (5,000 × 200, 2% missing) | 3.567 ms | **2.020 ms** | **1.77×** | **1.08×** (beats NumPy AMX) |
| `GRM Yang` (5,000 × 200, 2% missing) | 3.460 ms | **1.949 ms** | **1.78×** | **1.24×** (beats NumPy AMX) |
| `pca exact` (2,000 × 200) | 10.307 ms | **8.034 ms** | **1.28×** | **1.64×** (beats NumPy SVD) |
| Plain `.vcf` dosages (10,000 × 500, 5M genos) | 30.39 ms | **20.43 ms** | **1.49×** | **10.46×** |
| Gzipped `.vcf.gz` dosages (10,000 × 500) | 42.44 ms | **32.64 ms** | **1.30×** | **7.03×** |
| `rogers_huff_r` (200 × 200, 5% missing) | 0.598 ms | **0.169 ms** | **3.54×** | **28.51×** |
| Dense VCZ scan, 1 worker (100M genos) | 99.64 ms (94.4% eff.) | **94.12 ms (95.3% eff.)** | **1.06×** | **6.37×** |
| Dense VCZ scan, 4 workers (100M genos) | 28.72 ms (96.7% eff.) | **27.87 ms (97.1% eff.)** | **1.03×** | **17.96×** |

## Phase 5 additions & optimisations

Validated via `python scripts/validate_phase5.py` against `scikit-allel 1.3.13`, exact `O(contig_size)` per-base Viterbi DP (including non-empty detected ROH segment `[(2421, 7639)], froh=0.522`), and real HTSlib `.tbi`/`.csi`/BGZF BCF v2.2 files generated by `pysam 0.24.1`. Benchmarked via `scripts/bench_p56.py` on Apple M4 (median of 5 runs):

| Workload | Before | After | Internal gain | vs reference |
| --- | ---: | ---: | ---: | ---: |
| `find_roh` (50k SNPs, 50 Mbp) | 1.577 ms | **0.188–0.223 ms** | **7.1–8.4×** | `O(M)` RAM (exact match vs per-base Viterbi) |
| `pc_relate` (5k × 200, 4 PCs) | 45.466 ms | **13.302 ms** | **3.42×** | — |
| `all_pairs_fst` (16 pops × 10k) | 1.435 ms | **1.004 ms** | **1.43×** | — |
| `windowed_weir_cockerham_fst` (10k × 100) | 0.683 ms | **0.705–0.866 ms** | — | **34.6–44.1×** vs `scikit-allel` (29.93 ms) |
| `read_bcf_dosages` (10k × 200, BGZF) | — | **5.777 ms** | — | fixed unindexed BGZF header skip |

Key Phase 5 optimisations: precomputed `hom_step^{2^k}` power-of-two table + zero-allocation stack `3×3` fast path in `find_roh`; precomputed `X^T X` Cholesky reuse + flat preallocated OLS buffers + `gram_tile_4x4`-blocked `symmetric_gram` / `sym_cross_upper` + 64-variant `popcnt` bitboards + parallel sample packing in `pc_relate`; and branchless auto-vectorizable allele-frequency fast path in `all_pairs_fst`.

## Phase 6 `tskit` loader & direct branch/site engine

Validated via `uv run --no-project --with tskit --with msprime python scripts/validate_phase6.py` against `tskit 1.0.4` on a 4-population `msprime 1.4.5` demographic tree sequence (`4,862` nodes, `28,053` edges, `4,998` sites, `43,876` mutations — including 4,953 multiallelic sites and silent back-mutations). All statistics (`diversity`, `divergence`, `fst`, `segregating_sites`, `tajimas_d`, `f2`, `f3`, `f4`, polarised & unpolarised `afs`, and `load_dosages`) matched to `rtol=1e-11, atol=1e-12` (`1e-10` for `tajimas_d`/`f2`/`f3`/`f4`) in both `branch` and `site` modes, whole-genome and windowed.

Benchmarked via `scripts/bench_p56.py` on a larger 2,000-sample `msprime` tree sequence (`228,790` nodes, `1,477,059` edges, `100,000` sites, `2,034,987` mutations) on Apple M4:

| Stat (2,000 samples, 1.48M edges, 2.03M muts) | `tskit` C (in-mem) | `helixx` before (in-mem) | `helixx` after (in-mem) | vs `tskit` C (in-mem) | vs `tskit` C (incl. file load) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `diversity (branch)` | 280.70 ms | 206.02 ms | **34.47 ms** | **8.14×** | **5.61×** (50.02 ms) |
| `diversity (site)` | 129.33 ms | 127.55 ms | **46.07 ms** | **2.81×** | **2.10×** (61.61 ms) |
| `f4 (branch)` | 206.94 ms | 185.66 ms | **77.70 ms** | **2.66×** | **2.23×** (92.82 ms) |
| `f4 (site)` | 126.83 ms | 127.47 ms | **70.41 ms** | **1.80×** | **1.49×** (85.40 ms) |
| `afs (branch)` | 154.05 ms | 105.22 ms | **46.68 ms** | **3.30×** | **2.50×** (61.72 ms) |

Key Phase 6 optimisations: `u32` edge-order indexes (halves index memory), early zero-weight subtree skipping during edge removal/insertion, omitting `branch_len` and `node_time` reads in `Site` mode, zero-`node_contrib` zero-division `u32`/`[u32; 4]` fast paths for `diversity` (parallelized across populations via `rayon`) and `f4`, inline `[u8; 8]`/`[u32; 8]` stack allele caches for multi-mutation sites, and reusable `PyTreeSequence` handle (~14–16 ms `.trees` load amortized across queries).

## Phase 7 unified matrix & Linux x86-64 external benchmarks

### Unified Apple M4 matrix (`scripts/bench_matrix.py`)

Run via `uv run --no-project --with scikit-allel --with scipy --with sgkit --with pysam --with tskit --with msprime python scripts/bench_matrix.py` (writes `target/phase7_matrix.json`). All **45/45 rows passed parity** (noting `rogers_huff_r` compares against `scikit-allel`'s internal `float32`, `max_err = 3.8e-7`; `pc_relate` fixed `k2 = 4*phi - 1 + k0` and matched `sgkit 0.10.0` `stat_phi` to `4.2e-14`). Selected highlights (median ms):

| Group | Function | Reference | `helixx` ms | Ref ms | Speedup | Max err |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| Neutrality | `windowed_tajima_d` (100/10) | `scikit-allel` | 0.016 | 4.834 | **296.7×** | `3.9e-13` |
| Selection | `xpehh` (1k × 200) | `scikit-allel` | 1.356 | 175.624 | **129.5×** | `0.0` |
| Selection | `ihs` (1k × 200) | `scikit-allel` | 0.845 | 65.369 | **77.4×** | `0.0` |
| Selection | `pbs` (50/10, normed) | `scikit-allel` | 0.042 | 2.471 | **59.4×** | `1.1e-16` |
| FST | `win_weir_cockerham_fst` | `scikit-allel` | 0.235 | 11.382 | **48.5×** | `1.4e-18` |
| FST | `weir_cockerham_fst` (3p) | `scikit-allel` | 0.410 | 10.937 | **26.7×** | `3.5e-18` |
| LD | `rogers_huff_r` (5% miss) | `scikit-allel` | 0.164 | 4.845 | **29.6×** | `3.7e-7` |
| Selection | `ehh_decay` (400×200) | `scikit-allel` | 0.015 | 0.448 | **30.9×** | `0.0` |
| Distance | `pdist` `hamming` | `SciPy 1.18.1` | 0.212 | 6.357 | **30.0×** | `0.0` |
| Distance | `pdist` `cityblock` | `SciPy 1.18.1` | 0.243 | 6.856 | **28.2×** | `0.0` |
| Distance | `pdist` `euclidean` | `SciPy 1.18.1` | 0.247 | 6.356 | **25.7×** | `0.0` |
| Genotype | `observed_heterozygosity` | `scikit-allel` | 0.127 | 3.245 | **25.6×** | `0.0` |
| Relatedness | `pc_relate` (2k × 200) | `sgkit 0.10.0` | 4.132 | 20.068 | **4.86×** | `4.2e-14` |
| PCA | `pca` exact (2k × 200) | `NumPy SVD` | 7.197 | 11.887 | **1.65×** | `2.3e-17` |
| `tskit` | `diversity (branch)` | `tskit 1.0 C` | 33.381 | 274.599 | **8.23×** | `1.1e-10` |
| `tskit` | `afs (branch)` | `tskit 1.0 C` | 46.316 | 131.292 | **2.83×** | `4.2e-9` |
| `tskit` | `diversity (site)` | `tskit 1.0 C` | 45.179 | 125.230 | **2.77×** | `7.3e-15` |
| `tskit` | `f4 (branch)` | `tskit 1.0 C` | 76.042 | 198.574 | **2.61×** | `4.8e-12` |
| `tskit` | `f4 (site)` | `tskit 1.0 C` | 66.174 | 122.163 | **1.85×** | `1.8e-19` |

### Linux `x86_64` verification & external tool comparisons (Xeon Gold 6254, AVX-512)

Full test suites (`default` and `--no-default-features`) passed on Linux `x86_64` (Ubuntu 22.04, 72-core Intel Xeon Gold 6254, 1.5 TiB RAM). Head-to-head runs on an identical PLINK 1 `.bed`/`.bim`/`.fam` cohort (`20,000` SNPs × `1,000` samples, 1 planted twin pair, default Rust SSE2 release flags):

| Workload | Threads | `helixx` ms | Reference ms | Tool | Ratio |
| --- | ---: | ---: | ---: | --- | ---: |
| `king_kinship` (incl. load) | 4 | **206.93** (192.06 in-mem) | 261.15 | `PLINK v2.00a3` | **1.26–1.36× faster** |
| `king_kinship` (incl. load) | 1 | 759.30 | 547.33 | `PLINK v2.00a3` | 0.72× |
| `ibis::find_ibd` (IBD1+2) | 4 | **500.57** (521.05 incl. load) | 494.14 | `williamslab/ibis` C++ v1.21.0 `-ibd2` | **0.99× (parity)** |
| `ibis::find_ibd` (IBD1+2) | 1 | 1999.69 | 1414.59 | `williamslab/ibis` C++ v1.21.0 `-ibd2` | 0.71× |
| `grm` VanRaden | 4 | 1062.06 | 1085.85 | `PLINK v2.00a3` | 1.02× |
| `grm` VanRaden | 1 | 4384.12 | 235.71 | `PLINK v2.00a3` | **0.05× (Phase 8 target)** |
| `qc_scan` (incl. exact HWE/SFS/Tajima's D) | 4 | 218.65 | 67.82 | `PLINK v2.00a3 --freq` | extra stats computed |

Key Phase 8 finding discovered on `x86_64`: `symmetric_gram` lacks `K`-dimension cache blocking (`20,000 × 8 = 160 KB` per row overflows Xeon L1/L2 cache!) and uses default SSE2 instead of AVX2/AVX-512. Adding `BK = 256` cache blocking + SIMD microkernels targets an immediate order-of-magnitude speedup on wide cohorts.

## Phase 8 optimisations (SIMD, cache blocking, complete bitboards, GIL release)

Implemented in `src/lib.rs`, `src/ld.rs`, `src/distance.rs`, `src/ibis.rs`, `src/pc_relate.rs`, and `src/python.rs`:

1. **Outer `BK = 256` L3-packed `symmetric_gram` + runtime-dispatched x86-64 SIMD** (`src/lib.rs`): packs a single contiguous `(n_rows, bk)` panel (`2 MB` for `1,000` samples) per `k0` tile (parallelized across rows under `parallel` when `n_rows >= 256`), eliminating DRAM/TLB thrashing on wide cohorts. Adds zero-call-overhead block loops for **AVX-512F** (single-pass `4×4`, 16 `zmm` accumulators + 8 loads = 24/32 regs, 2.0 FMAs/load) and **AVX2+FMA** (two-pass `4×2`, 8 `ymm` accumulators + 6 loads = 14/16 regs), falling back cleanly to portable dual-lane `f64x2` on ARM64 / baseline targets.
2. **Complete diploid `DosageBitboards` in `ld.rs`**: routes both complete and missing diploid matrices (`n_variants >= 16`) through 64-sample bitboards, eliminating the `f64` normalized matrix allocation.
3. **Complete-cohort `king_kinship` + runtime `POPCNT`** (`src/distance.rs`): precomputes per-sample `N_Aa` once when no calls are missing (halving inner-loop `popcnt` work) and dispatches `#[target_feature(enable = "popcnt")]` on `x86_64`.
4. **Deferred `both` mask + runtime `POPCNT` in `ibis::find_ibd`** (`src/ibis.rs`): skips computing the joint-called mask in IBD1 blocks that fail `errs <= max_block_errors && !active`, and dispatches `scan_pair_mode_popcnt` on `x86_64`.
5. **GIL release (`py.detach`)** on all PLINK and VCF Python entry points (`src/python.rs`).

### Linux `x86_64` portable binary results (Xeon Gold 6254, default release flags, zero `RUSTFLAGS`)

Same `20,000` SNPs × `1,000` samples `cohort.bed` (1 planted twin pair, median of 5 runs). Note that `helixx` times are **in-memory** (excluding file load and process startup), whereas `PLINK v2.00a3` and `williamslab/ibis` are full CLI runs; `PLINK2`'s 4-thread `grm` (`1,085.85 ms` vs `235.71 ms` 1-thread) reflects BLAS/NUMA oversubscription on the 72-core Xeon host:

| Workload | Threads | Phase 7 ms | Phase 8 ms | Internal gain | External reference ms | Tool | Ratio |
| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| `grm` VanRaden (in-mem) | 4 | 1,062.06 | **350.53** (348.65–359.09) | **3.03×** | 1,085.85 | `PLINK v2.00a3` | **3.10× faster** |
| `grm` VanRaden (in-mem) | 1 | 4,384.12 | **1,030.61** (1,021.41–1,056.34) | **4.25×** | 235.71 | `PLINK v2.00a3` | 0.23× |
| `king_kinship` (in-mem) | 4 | 192.06 | **93.34** (91.91–95.58) | **2.06×** | 261.15 | `PLINK v2.00a3` | **2.80× faster** |
| `king_kinship` (in-mem) | 1 | 779.60 | **310.12** (307.58–313.54) | **2.51×** | 547.33 | `PLINK v2.00a3` | **1.76× faster** |
| `ibis::find_ibd` (IBD1+2) | 4 | 500.57 | **245.52** (245.40–254.39) | **2.04×** | 494.14 | `williamslab/ibis` C++ v1.21.0 `-ibd2` | **2.01× faster** |
| `ibis::find_ibd` (IBD1+2) | 1 | 1,999.69 | **971.08** (956.50–999.74) | **2.06×** | 1,414.59 | `williamslab/ibis` C++ v1.21.0 `-ibd2` | **1.46× faster** |

### Apple M4 matrix highlights after Phase 8 (`scripts/bench_matrix.py`, 45/45 PASS)

| Workload | Before | After | Ref ms | Speedup vs ref | Max err |
| --- | ---: | ---: | ---: | ---: | ---: |
| `rogers_huff_r` (200×200, complete) | 0.251 ms | **0.161 ms** | 3.676 (`scikit-allel`) | **22.83×** | `3.8e-7` |
| `rogers_huff_r` (5% missing) | 0.164 ms | **0.152 ms** | 4.740 (`scikit-allel`) | **31.16×** | `3.7e-7` |
| `weir_cockerham_fst` (3p) | 0.410 ms | **0.372 ms** | 10.951 (`scikit-allel`) | **29.42×** | `3.5e-18` |
| `xpehh` (1k × 200) | 1.356 ms | **1.351 ms** | 175.964 (`scikit-allel`) | **130.24×** | `0.0` |
| `windowed_tajima_d` (100/10) | 0.016 ms | **0.016 ms** | 4.655 (`scikit-allel`) | **294.76×** | `3.9e-13` |
| `pc_relate` (2k × 200) | 4.132 ms | **5.024 ms** | 20.082 (`sgkit 0.10.0`) | **4.00×** | `4.2e-14` |
| `grm vanraden` (2k × 200) | — | **1.239 ms** | 0.550 (NumPy AMX BLAS) | 0.44× | `1.1e-14` |
| `king_kinship` (2k × 100) | — | **0.209 ms** | — | — | — |
| `find_ibd` IBIS (2k × 100) | — | **0.200 ms** | — | — | — |
| `tskit` `diversity (branch)` | 33.381 ms | **33.191 ms** | 264.998 (`tskit 1.0 C`) | **7.98×** | `1.1e-10` |

Remaining Phase 8/9 note: `grm` materializes an `n_samples × m` `f64` matrix (`160 MB` for `20k × 1k`) before `symmetric_gram`, which accounts for the remaining single-thread gap versus `PLINK v2.00a3` (`1,030.61 ms` vs `235.71 ms`) and Apple AMX `dgemm` (`1.239 ms` vs `0.550 ms` on `2k × 200`). Fusing dosage decoding directly into `BK`-wide packed panels (avoiding the full `W` matrix allocation) or offering an optional `f32`/GPU backend are the highest-leverage next steps.

## Phase 8.5 phased haplotype LD (Apple M4)

Measured via Python binding (`helixx.phased_ld_matrix`, computing `D`, `D'`, `r`, `r²`, and `n` jointly with exact `i128` determinant and single `AND + POPCNT` per 64 haplotypes on complete cohorts) versus `scikit-allel 1.3.13` `rogers_huff_r` (`r` only, internal `float32`), median of 7 runs after warm-up:

| Workload | `helixx` ms | `scikit-allel` ms | Speedup | Max `|Δr|` |
| --- | ---: | ---: | ---: | ---: |
| `phased_ld_matrix` (`500 × 400` haps) | **1.237** | 46.778 | **37.8×** | `1.78e-7` |

## Head-to-head vs `sgkit 0.10.0` & Phase 10a statistical genetics (Apple M4)

Measured via [scripts/bench_sgkit.py](scripts/bench_sgkit.py) (note: in-memory `sgkit` rows ran under Dask `synchronous` scheduler while `helixx` used default Rayon parallelism; small-array ratios include Dask/xarray graph overhead; the `VCZ 100k × 1k` rows match `1t vs 1t` and `4t vs 4t`, with `sgkit` opening `consolidated=False` and skipping `PASS` filtering).

| Workload | `helixx` ms | `sgkit 0.10.0` ms | Speedup | Notes |
| --- | ---: | ---: | ---: | --- |
| VCZ `100k × 1k` `div+dxy+Fst` (1t) | **92.995** | 765.920 | **8.2×** | 100M genos from disk |
| VCZ `100k × 1k` `div+dxy+Fst` (4t) | **27.431** | 261.579 | **9.5×** | 100M genos from disk |
| `Tajimas_D` (win 100/10) | **0.017** | 20.294 | **1,220.7×** | in-mem (incl. Dask overhead) |
| `pbs` (win 50/10, 3 pops) | **0.046** | 5.506 | **119.9×** | in-mem (incl. Dask overhead) |
| `ld_matrix` (`200 × 200`) | **0.155** | 8.645 | **55.9×** | all pairs |
| `observed_heterozygosity` | **0.138** | 3.911 | **28.2×** | in-mem |
| `ld_prune` (`200 × 200`, thr=0.2) | **0.482** | 9.546 | **19.8×** | window=200 |
| `Garud_H` (win 100/20, 400 haps) | **0.642** | 10.571 | **16.5×** | in-mem |
| `gwas_linear` (`5k × 500`, 2 traits, 3 covs, 4t) | **1.70** | 22.76 | **13.4×** | `|Δβ|=5.0e-16`, `|Δp|=3.5e-11` |
| `gwas_linear` (`20k × 1k`, 2 traits, 5 covs, 4t) | **12.20** | 92.16 | **7.6×** | 20M genos, multi-trait FWL |
| `pc_relate` (`2k × 200`, 2 PCs) | **5.128** | 29.449 | **5.7×** | `|Δphi|=4.3e-14` |
| `pca` (10 PCs, `tsqr`) | **7.856** | 33.674 | **4.3×** | `2k × 200` |
| `genomic_relationship` (VanRaden) | **1.227** | 2.864 | **2.3×** | `2k × 200`, `|Δg|=8.9e-15` |
| `hardy_weinberg` vs `F_IS` (approx) | **1.221** | 1.859 | **1.5×** | `2k × 200` |

`gwas_linear` also matched exact NumPy `lstsq` + SciPy `stats.t.sf` to `|Δβ| = 2.5e-16`, `|ΔSE| = 1.4e-17`, `|Δp| = 4.4e-13`; `gwas_logistic` matched NumPy IRLS to `|Δβ| = 0.0e+00`, with automatic Firth penalised likelihood fallback on complete separation.

On synthetic `K=3` admixed diploid cohorts (`2,000` variants × `300` samples, `tol=1e-2`), `admixture_em` with SQUAREM-1 converged in **106 iterations (`606.1 ms`, `ll = -603,138.18`, `ll3 >= ll2` monotone safeguard)**, whereas plain EM (one `em_step`/iter) reached **200 iterations (`277.9 ms`, `ll = -603,183.20`)** without converging.

## `ancIBD` 5-state continuous-time HMM (Apple M4)

Exact Walsh–Hadamard eigen-decomposition of `exp(Q · r)` (`< 1e-13` vs 60-term dense Taylor `expm`), **factorised `O(N · M)` sample-major pre-packing** (each emission ratio becomes one branchless FMA `a0*b0 + a1*b1` with zero divisions/branches/`af`/`err` lookups in the `O(N² · M)` loop), **thresholded rescaling** (`1e-100..=1e100`), **cached emission ratios** in the backward pass, and **`any_hit` early-exit** skipping segment calling on unrelated pairs.

Head-to-head vs official **`ancIBD 0.8`** (`FiveStateTransitions` + `HaplotypeSharingEmissions` + Cython `fwd_bkwd_scaled`; `P(IBD)` correlation = **`1.000000`**):

| Dataset | Mode | `helixx` before | `helixx` after | `ancIBD 0.8` full | `ancIBD 0.8` Cython HMM only | vs full | vs HMM only |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `2,000 × 30` (`0.87M` mp) | 1t vs 1t | 25.16 ms | **13.07 ms** (`67M` mp/s) | 62.12 ms | 28.81 ms | **4.8×** | **2.2×** |
| `10,000 × 20` (`1.90M` mp) | 1t vs 1t | 53.09 ms | **26.45 ms** (`72M` mp/s) | 107.16 ms | 57.96 ms | **4.1×** | **2.2×** |
| `2,000 × 30` (`0.87M` mp) | multi-thread | 5.64 ms | **2.45 ms** (`355M` mp/s) | 62.12 ms | 28.81 ms | **25.4×** | **11.8×** |
| `10,000 × 20` (`1.90M` mp) | multi-thread | 10.60 ms | **5.17 ms** (`368M` mp/s) | 107.16 ms | 57.96 ms | **20.7×** | **11.2×** |

## Ancient DNA module (`src/adna.rs`, Apple M4)

- **`pseudohaploid_pmr`** (`20,000` SNPs × `200` pseudo-haploid samples, `20%` missing = `398M` SNP-pairs): **`15.21 ms`** median (**`26.2B` SNP-pairs/s**), `READ`-estimated baseline `P0 = 0.5000`.
- **`qp_dstat` / `qp_f3`**: one-call `ADMIXTOOLS`-style `D(A, B; C, D)` and `f3(C; A, B)` reusing `patterson_d`/`patterson_f3` and `block_jackknife_ratio` over configurable genomic blocks (default `5 Mbp`).

## Post-Waves 8–13 end-to-end Python snapshot (Apple M4, `c297e0e`)

Measured via PyO3 bindings against `scikit-allel 1.3.13` (median of 3–5 runs, 1 warmup, warm memory):

| Benchmark | Shape | Reference | `helixx` | Speedup |
| --- | --- | ---: | ---: | ---: |
| `observed_heterozygosity` | `10,000 × 1,246` | 110.60 ms | **0.30 ms** | **362.6×** |
| `rogers_huff_r` (complete) | `500 × 2,000` | 221.19 ms | **0.60 ms** | **365.8×** |
| `rogers_huff_r` (5% miss) | `500 × 2,000` | 310.62 ms | **1.06 ms** | **294.3×** |
| `xpehh` (`use_threads=True`) | `10,000 × 200` | 499.58 ms | **2.22 ms** | **224.7×** |
| `weir_cockerham_fst` (4 pops) | `20,000 × 400` | 237.58 ms | **1.24 ms** | **192.1×** |
| `pairwise_distance` (euclidean) | `2,000 × 500` | 103.47 ms | **1.33 ms** | **77.5×** |
| `xpehh` (`use_threads=True`) | `5,000 × 100` | 71.71 ms | **1.03 ms** | **69.5×** |
| `windowed_garud_h` (win=500) | `100,000 × 200` | 21.36 ms | **1.74 ms** | **12.3×** |
| `windowed_tajima_d` (win=500) | `100,000` sites, `n=100` | 6.30 ms | **0.57 ms** | **11.1×** |
| `tajima_d` | `1,000,000` sites, `n=100` | 21.21 ms | **5.20 ms** | **4.1×** |
| `prs_score` (no impute) | `10,000 × 1,000` | 3.70 ms (NumPy BLAS) | **3.34 ms** | **1.1×** |
| `gwas_linear` | `10,000 × 500` | — | **0.63 ms** | — |
| `gwas_logistic` | `2,000 × 500` | — | **1.69 ms** | — |
| `king_kinship` | `10,000 × 500` | — | **1.72 ms** | — |
| `grm` | `10,000 × 500` | — | **11.61 ms** | — |
| `ld_clump` | `4,000` vars, `32,000` edges | — | **0.16 ms** | — |
| `maximal_independent_set` | `256` samples, dense | — | **0.13 ms** | — |

## `x86_64` Xeon AVX-512/AVX2 snapshot & real 1000G chr22 validation (`382ceae`)

Measured on an ephemeral GCP Spot `n2-standard-8` VM (`Intel(R) Xeon(R) CPU @ 2.80GHz`, 8 vCPUs, 31 GiB RAM, Ubuntu 24.04, `avx avx2 avx512bw avx512dq avx512f avx512vl fma popcnt sse4_2`, `RUSTFLAGS="-C target-cpu=native"`, `rustls` wheel with zero OpenSSL dependency). `cargo test --features cli,cloud` passed in both **debug** (overflow checks enabled) and **release** profiles on real `x86_64` AVX2 hardware, as did `scripts/test_python.py --installed`.

### Synthetic end-to-end vs Apple M4 (same shapes, `scikit-allel 1.3.13`)

| Benchmark | Shape | `allel` (`x86_64`) | `helixx` (`x86_64`) | Speedup (`x86_64`) | `x86_64` vs M4 (`c297e0e`) |
| --- | --- | ---: | ---: | ---: | ---: |
| `observed_heterozygosity` | `10,000 × 1,246` | 411.77 ms | **1.20 ms** | **342.7×** | `342.7×` vs `362.6×` (AVX2 parity!) |
| `rogers_huff_r` (5% miss) | `500 × 2,000` | 876.29 ms | **6.06 ms** | **144.6×** | `144.6×` vs `294.3×` |
| `rogers_huff_r` (complete) | `500 × 2,000` | 708.55 ms | **10.41 ms** | **68.1×** | `68.1×` vs `365.8×` (slower than 5% miss!) |
| `weir_cockerham_fst` (4 pops) | `20,000 × 400` | 682.03 ms | **15.92 ms** | **42.8×** | `42.8×` vs `192.1×` |
| `pairwise_distance` (euclidean) | `2,000 × 500` | 579.23 ms | **20.41 ms** | **28.4×** | `28.4×` vs `77.5×` |
| `xpehh` (`use_threads=True`) | `5,000 × 100` | 318.05 ms | **12.05 ms** | **26.4×** | `26.4×` vs `69.5×` |
| `xpehh` (`use_threads=True`) | `10,000 × 200` | 629.21 ms | **24.37 ms** | **25.8×** | `25.8×` vs `224.7×` |
| `windowed_tajima_d` (win=500) | `100,000` sites, `n=100` | 25.14 ms | **1.95 ms** | **12.9×** | `12.9×` vs `11.1×` |
| `tajima_d` | `1,000,000` sites, `n=100` | 92.64 ms | **18.66 ms** | **5.0×** | `5.0×` vs `4.1×` |
| `prs_score` (no impute) | `10,000 × 1,000` | 25.60 ms (NumPy BLAS) | 29.82 ms | **0.9×** | `0.9×` vs `1.1×` |
| `windowed_garud_h` (win=500) | `100,000 × 200` | 61.83 ms | 86.69 ms | **0.7×** | `0.7×` vs `12.3×` (**`x86_64` regression**) |

Standalone `x86_64` timings: `grm(10k×500) = 31.16 ms`, `king_kinship(10k×500) = 8.01 ms`, `gwas_linear(10k×500) = 1.83 ms`, `gwas_logistic(2k×500) = 12.90 ms`, `ld_clump(4k/32k) = 0.84 ms`, `maximal_independent_set(256) = 0.31 ms`.

Key `x86_64` optimisation gaps uncovered: `selection::transpose` / `windowed_garud_h` (`0.7×` at `100k×200`), `ld::normalize_complete_rows` / `sxy_2word` (`rogers_huff_r` complete slower than 5% miss), `genotype::fst_counts` (`42.8×` vs `192.1×`), and `distance::transpose_samples` (`28.4×` vs `77.5×`).

### Real 1000 Genomes Phase 3 chr22 (`v5a`, 2,504 samples, `22:20,000,000–22,000,000`)

- **Exact bit-for-bit dosage parity** against `scikit-allel.read_vcf` across all **41,924 PASS biallelic SNPs × 2,504 samples = 104,977,696 genotype calls** (`0` mismatches).
- **Exact variant count match** with `pysam`/`htslib`: `helixx` `read_vcf_dosages(..., pass_only=True, skip_non_snps=True)` returned **42,083 SNPs** = `41,924` biallelic + `159` multiallelic SNPs (`0` duplicate positions).
- **Exact scientific parity** on real 1000G chr22 arrays: `observed_heterozygosity` (`1e-12`), `inbreeding_coefficient` (`1e-12`), 5-pop `weir_cockerham_fst` (`1e-11`), `windowed_tajima_d` (`1e-12`), `windowed_garud_h` (`1e-12`), `rogers_huff_r` (`1e-5`).
- **Biological sanity checks**: `Ti/Tv = 29,838 / 12,086 = 2.469`, `mean_obs_het = 0.0298`, `tajima_d = -1.927` (`mean_windowed = -1.900`), window 0 (`22:20,000,000–20,249,999`, `8,048` SNPs): `π_a = 0.001016`, `π_b = 0.001059`, `Dxy = 0.001047`, `Fst = 0.00897`.

| Workload (real 1000G chr22, `x86_64`) | Reference | `helixx` | Speedup |
| --- | ---: | ---: | ---: |
| `observed_heterozygosity` (`41,924 × 2,504`) | 3,375.4 ms (`allel`) | **6.47 ms** | **521.5×** |
| `rogers_huff_r` (`500 × 2,504`) | 856.9 ms (`allel`) | **7.91 ms** | **108.4×** |
| `read_vcf_dosages` vs `allel.read_vcf` (cold / warm)¹ | 68,356.3 / 67,768.4 ms | **1,193.9 / 1,198.2 ms** | **57.3× / 56.6×** |
| `weir_cockerham_fst` (5 pops, `41,924 × 2,504`) | 7,046.6 ms (`allel`) | **146.01 ms** | **48.3×** |
| `read_vcf_dosages` vs `pysam` (`htslib` tabix + GT) | 43,022.8 ms (`pysam`) | **1,193.9 ms** | **36.0×** |
| `windowed_tajima_d` (`win=500`) | 12.6 ms (`allel`) | **0.66 ms** | **19.1×** |
| `windowed_garud_h` (`2,000 × 200`, `win=200`) | 1.9 ms (`allel`) | **0.38 ms** | **4.9×** |
| `read_vcf_dosages` vs `pysam` (`htslib` tabix meta-only) | 4,508.7 ms (`pysam`) | **1,193.9 ms** | **3.8×** |
| `vcf_qc_scan` (full 2 Mb: HWE, MAF, SFS, Tajima D, Ti/Tv) | — | **3,131.6 ms** | — |
| `vcf_scan_windows` (9 × 250 kb, `π_a`/`π_b`/`Dxy`/`Fst`, 1k samples) | — | **2,183.9 ms** | — |

¹ `scikit-allel` emitted `tabix not found, falling back to scanning to region`; the `pysam` row uses embedded `htslib` tabix directly.

### Nightly `cargo-fuzz` smoke pass (`fuzz/`, `rustc 1.103.0-nightly`)

20s per target on `x86_64`, **910,678 total fuzzed inputs, 0 crashes / 0 panics / 0 ASan issues**: `fuzz_intervals` (**678,125** runs, `32,291 exec/s`), `fuzz_bcf` (**91,288** runs, `4,347 exec/s`), `fuzz_vcf` (**84,083** runs, `4,003 exec/s`), `fuzz_pgen` (**57,182** runs, `2,722 exec/s`).

## `x86_64` AVX2 gap-fill (14 modules) + `ideavolve` (`luna` + `astra`) AVX-512/AVX2 pass

Filled runtime-detected `x86_64` AVX2 fast paths across all 14 gap modules (`admixture`, `ancibd`, `bitboard`, `distance`, `genotype`, `gwas`, `intervals`, `ld`, `pca`, `plink`, `rare`, `selection`, `sfs`, `vcf`), then ran **`ideavolve` (`luna` + `astra`)** directly against the Xeon VM (`n2-standard-8`, `Intel(R) Xeon(R) CPU @ 2.80GHz`, `avx2`/`avx512f`/`avx512bw`/`avx512vl`/`avx512vpopcntdq`, `rustc 1.101.0`) and integrated the holdout-verified winners (`sxy_2word_avx512`, `pack_strip_avx512`, `8×16` `transpose_checked_strip_avx2`, `distance::transpose_samples_avx2` `BLOCK=128`). Two independent adversarial code reviews caught and fixed 9 issues (including `selection.rs` `spare_capacity_mut()[..len]`, `bitboard.rs` `avx512vl` guard, `rare.rs` `VMAXPD(-0.0, +0.0)`, `genotype.rs` trailing `-2` padding, and `vcf.rs` multi-digit GT truncation).

### `ideavolve` (`luna` + `astra`) `x86_64` Xeon holdout results

| Target | Programs | Holdout Speedup | Key Mechanism |
| --- | ---: | ---: | --- |
| `distance_transpose_samples` | 57 | **9.976×** | `16×16` SSE2 butterfly, `BLOCK=128` |
| `selection_transpose_checked` | 89 | **7.423×** (`10.431×` search) | `8×16` micro-tile, `COL_BLOCK=64`, `ROW_BLOCK=64/128` |
| `fst_counts` | 58 | **4.154×** | 65k-entry `PAIR_COUNTS` LUT with sorted offsets |
| `pack_bitboards` | 64 | **3.952×** | AVX-512F/BW/VL transpose-free `_mm512_mask_or_epi64` |
| `vcf_dosages` | 65 | **1.990×** | 32-byte AVX2 tab scan |
| `ld_sxy_complete` | 68 | **1.428×** | AVX-512F/`VPOPCNTDQ` `_mm512_popcnt_epi64` |
| `ld_pair_stats` | 53 | **1.217×** | `2*overlap - c11 + 2*c22` disjoint-mask identity |

### Before vs after on `x86_64` Xeon (`n2-standard-8`, `target-cpu=native`)

| Benchmark | Shape | Before (`382ceae`) | **After** | Gain vs Before | vs `scikit-allel` | M4 (`c297e0e`) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `observed_heterozygosity` | `10,000 × 1,246` | 1.20 ms | **0.80 ms** | **1.50×** | **475.5×** | `362.6×` |
| `rogers_huff_r` (complete) | `500 × 2,000` | 10.41 ms | **1.86 ms** | **5.60×** | **294.6×** | `365.8×` |
| `rogers_huff_r` (5% miss) | `500 × 2,000` | 6.06 ms | **3.66 ms** | **1.66×** | **192.7×** | `294.3×` |
| `weir_cockerham_fst` (4 pops) | `20,000 × 400` | 15.92 ms | **4.28 ms** | **3.72×** | **146.1×** | `192.1×` |
| `pairwise_distance` (euclidean) | `2,000 × 500` | 20.41 ms | **4.43 ms** | **4.61×** | **44.8×** | `77.5×` |
| `windowed_garud_h` (win=500) | `100,000 × 200` | 86.69 ms (`0.7×`) | **2.68 ms** | **32.35×** | **14.7×** | `12.3×` |
| `windowed_tajima_d` (win=500) | `100,000`, `n=100` | 1.95 ms | **1.40 ms** | **1.39×** | **11.8×** | `11.1×` |
| `king_kinship` (AVX-512BW/VL) | `10,000 × 500` | 8.01 ms | **4.39 ms** | **1.82×** | — | `1.72 ms` |
| `grm` | `10,000 × 500` | 31.16 ms | **26.13 ms** | **1.19×** | — | `11.61 ms` |

*Verified on `x86_64` Xeon: debug (overflow checks enabled) and release `cargo test --features cli,cloud`, `rustls` wheel build, `scripts/test_python.py --installed`, exact parity checks across all benchmarks above (`windowed_tajima_d` / `tajima_d` within `1e-11`), negative-call rejection on parallel `windowed_garud_h`, and `king_kinship` twin check (`0.5`).*

## Environment and limits

Apple M4, macOS 26.5.2, Rust 1.100.1 (aarch64, Cargo release defaults), Python 3.12, scikit-allel 1.3.13, bio2zarr 0.2.1. Cross-compilation for `x86_64-apple-darwin` passed (`cargo check --locked --release --target x86_64-apple-darwin --all-targets`). Runtime `x86_64` verification and external benchmarks were executed on Ubuntu 22.04, 72-core Intel Xeon Gold 6254 (AVX-512F). See [reproduction commands](README.md), [Cargo.lock](Cargo.lock) and [Python versions](scripts/requirements.txt). Both comparisons use warm local storage. Worker settings do not guarantee equal CPU utilisation. Cold caches, broad hardware coverage, very wide cohorts, and a public redistributable real-data store remain Phase 4 release checks.
