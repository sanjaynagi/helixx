# helixx implementation plan

Build a Rust library and CLI (`helixx`) that can answer population and statistical genetics questions in bounded-memory streaming scans across VCF Zarr, PLINK, VCF/BCF, and `tskit` tree sequences. Use `scikit-allel`, `sgkit`, `PLINK2`, and `tskit` as references for estimators, examples, and numerical tests. Design the API around the data each calculation needs and the work several calculations can share, keeping core numerical code zero-dependency (`--no-default-features`) and cleanly extensible toward full statistical genetics (`statgen`).

> **Naming note:** Named **`helixx`** for now (available on both crates.io and PyPI as of 2026-12-22). Confirm final branding/trademark clearance before Phase 9 public release.

## Ethos

1. **Performance**: build the most performant library for genetic analysis on **CPUs**, full stop. If someone finds a faster algorithm or implementation, our aim is to match or beat it. *(GPUs may be faster on massively parallel workloads, and that's OK — `helixx` targets best-in-class CPU performance across commodity laptops, workstations, and HPC nodes.)*
2. **Verified correctness**: every statistical output should be solidly verified against original datasets, independent mathematical definitions, and canonical reference implementations (`scikit-allel`, `sgkit`, `PLINK 2`, `tskit`, `ADMIXTOOLS`, `ancIBD`, `IBIS`, `READ`) — directly inspired by the `sgkit` authors and their validation-first approach.

## Progress

Phases 1–3 and 5–8.5 (CPU pass) are complete and verified on both Apple M4 (`arm64`) and Linux `x86_64` (Intel Xeon Gold 6254, AVX-512F). See [benchmark results and limitations](BENCHMARKS.md) and [reproduction commands](README.md). Phase 4 remains open pending a public redistributable real-data fixture (Dryad API download returned HTTP 401 without a bearer token), and the private NVIDIA GPU check (`kr-colab/pg_gpu`) awaits a CUDA host. Phase 9 (public release, CI, crates.io/PyPI, at-scale benchmarks, manuscript) and Phase 10 (modular `statgen` expansion) are next.

- [x] Phase 1. Verify selected raw calls, storage bytes and tile counts on bio2zarr output.
- [x] Phase 2. Match the serial and in-memory statistics across both chunk layouts and the Python reference.
- [x] Phase 3. Verify ordered parallel output, one read per selected tile and bounded memory through one million variants.
- [ ] Phase 4. Validate on a public redistributable real-data store, then prepare the release.

## First release

The flagship example selects two populations by sample ID and a genomic interval, then streams non-overlapping 100 kb windows with nucleotide diversity (π) for each population, absolute divergence (Dxy) and Hudson’s FST. Return window coordinates, accessible bases, contributing site counts for each estimate and the FST numerator and denominator. A user who only needs window summaries should never need to allocate a cohort-sized matrix or a table of every site's counts.

Start with local read-only [VCF Zarr 0.5](https://github.com/sgkit-dev/vcf-zarr-spec/blob/main/vcf_zarr_spec.md) on Zarr v2 and borrowed in-memory genotype blocks. Support sorted, single-base SNP records, including multiallelic SNPs, missing calls and mixed ploidy. Provide independent allele counts, frequencies and call summaries as reusable outputs. Document the tested encodings. Require an explicit filter policy and report excluded records. Defer conversion, writes, remote stores and language bindings until the Rust path is measured.

## Execution design

Begin with one crate and modules. Keep the storage dependency optional so in-memory users can run the same numerical code.

| Component | Responsibility | Performance constraint |
| --- | --- | --- |
| Dataset | Resolve contigs, sample IDs, field metadata and supported encodings once. | Avoid opening unrelated INFO and FORMAT fields. |
| Selection | Translate intervals, filters and populations into candidate variant chunks and per-sample-chunk memberships. | Skip untouched chunks. Use contiguous ranges for dense groups and benchmark index lists for sparse groups. |
| Block reader | Decode selected tiles into reusable buffers and expose borrowed views with shape and allele type. | Preserve native signed integer widths. Bound prefetch and account for codec scratch space. |
| Counting | Accumulate allele counts, called chromosomes and complete calls by site and population across sample tiles. | Reuse scratch buffers. Avoid a heap allocation per genotype or site. |
| Statistics | Consume completed counts once for all requested estimates. Expose the same functions for precomputed counts. | Never average sample-tile estimates. Discard counts after consumption unless requested. |
| Windows | Merge partial summaries in genomic order and emit completed windows to an iterator or sink. | Carry boundary state across chunks, reset at contig changes and bound out-of-order results. |

Parallelise independent variant blocks first. Limit concurrent reads, decompression and computation under one worker and memory budget. For very wide cohorts, test parallel sample tiles with integer reduction before estimating statistics. Use a stable merge order for floating-point sums. Return a clear error if the budget cannot accommodate the minimum decode unit.

## Scientific contract

- Use one-based inclusive genomic intervals and separate zero-based Rust array indices. Select by POS for SNPs. Reject unsorted input and duplicate retained positions for per-base estimates until a reconciliation policy exists.
- Count observed alleles in partial calls. In a diploid 0/. genotype, one chromosome contributes and the genotype is incomplete. In a haploid call encoded as [0, -2], the second slot is padding. Validate allele indices against the site's allele list. Require disjoint groups for the first between-population estimators.
- Compute within-population differences from distinct chromosome pairs and between-population differences from cross-population pairs. Test against explicit pair enumeration on tiny inputs. Use widened arithmetic before products to prevent overflow.
- Follow [scikit-allel diversity semantics](https://scikit-allel.readthedocs.io/en/stable/stats/diversity.html) for accessible bases. Require explicit interval bounds and either a callable mask or an explicit assumption that all bases are callable. Apply the mask to both sites and denominators. Document the assumption that unrecorded callable bases are invariant. Report sites with insufficient calls separately. Distinguish an accessible invariant window (zero diversity) from zero accessible bases (undefined).
- For [Hudson’s FST](https://scikit-allel.readthedocs.io/en/stable/stats/fst.html), sum Dxy minus the mean of the two within-population differences and divide by summed Dxy over the same eligible sites. Preserve negative estimates. Return an undefined value for a zero denominator. Pin any differences from scikit-allel’s missing-data handling in tests.

## Implementation sequence

### 1. Prove storage compatibility and establish baselines

- Set up stable Rust, Cargo, formatting, Clippy, tests and release benchmarks. Pin the specification revision and Python reference environment in fixture generation scripts.
- Create a tiny hand-checkable store and a larger seeded fixture using [bio2zarr](https://sgkit-dev.github.io/bio2zarr/vcf2zarr/overview.html). Include multiple contigs, uneven final chunks, population boundaries inside sample chunks and an interval crossing variant chunks.
- Try [zarrs](https://docs.rs/zarrs/latest/zarrs/) first. Its v2 support covers a subset. Verify actual sample and allele string codecs, compressed genotypes, fill values and metadata. If an encoding fails, isolate it behind a reader adapter and record the limitation before expanding support.
- Time metadata lookup, chunk reads and decoding alone. Build a chunked Python baseline that reads the same arrays and reuses scikit-allel counts across statistics.

**Exit when** a Rust example reads a region and selected samples from an independently generated store, matches expected raw calls and reports the chunks and bytes read.

### 2. Build a correct serial reference

- Implement validated block views, sample mapping, a general scalar counter and pure per-site estimators. Add fixed windows and a callable-interval iterator.
- Check exact integer counts, undefined values and floating-point results against hand calculations and pinned Python outputs. Start with absolute and relative tolerances of 1e-12 for small f64 cases. Investigate discrepancies before relaxing tolerances.
- Property-test random chunk boundaries, sample permutations with remapped groups, partial calls, padding, empty windows, monomorphic sites and rare multiallelic variants.

**Exit when** the flagship example runs serially end to end and gives equivalent results across different chunk shapes and in-memory inputs.

### 3. Make the scan efficient

- Use the optional region index to prune candidate chunks, then check positions. Without an index, scan contig and position arrays in blocks. Resolve filters before genotype reads where doing so saves work.
- Fuse counting with all requested summaries, reuse buffers and add bounded parallelism. Instrument allocations, queue depth, bytes decoded and time spent at each stage.
- Profile before specialising. First compare a branch-light diploid biallelic loop with the general counter. Test compiler vectorisation, then explicit SIMD only for persistent CPU bottlenecks. Keep a portable fallback and run identical randomized tests on each path.

**Exit when** combined statistics decode each needed genotype tile once in the aligned fixture, results agree across worker counts, and memory stays bounded as the number of variants grows.

### 4. Validate and release 0.1

Publish a runnable example, supported-format matrix, estimator definitions, error cases, benchmark scripts and results with hardware details. Test on x86-64 and ARM64. Include a public, redistributable real-data example alongside synthetic fixtures. Run small correctness tests on every change and larger performance checks on a dedicated machine.

**Exit when** another developer can reproduce both the results and the performance comparison from documented commands. Record missed performance targets and their measured causes before deciding whether to release.

## Performance scorecard

Measure three paths separately — decoded in-memory kernels, read/decode only, and the complete query including selection and output. Compare release builds with a tuned chunked scikit-allel baseline using identical input, filtering, outputs and CPU budgets. Compare single-thread runs separately from scaling runs. Include any layout conversion in end-to-end times.

| Experiment | What it reveals |
| --- | --- |
| 100k variants × 1k samples, then 1M × 1k, streamed output | Throughput and memory growth with sequence length |
| 10k variants × 100k samples, selecting 1%, 10% and all samples | Cost of sparse selection and unnecessary decompression |
| Dense diploid SNPs versus missing, mixed-ploidy and multiallelic data | Benefit and limits of specialised kernels |
| Short interval versus whole scan, multiple chunk shapes and compression settings | Read amplification, startup cost and codec bottlenecks |
| One worker through physical core count, separate warm and cold reads | Scaling limits and storage saturation |

Record median and spread over at least five measured runs, peak RSS, genotypes per second, compressed bytes read, decoded bytes and chunk counts. Record hardware, compiler flags, dependency versions, thread settings and cache procedure. Report selected and decoded genotypes separately.

### Performance targets for 0.1

Use the dense diploid biallelic flagship query with both populations covering all samples. Run the four estimates together on the same pinned benchmark machine. These are proposed goals, not measured results.

| Metric | Target | Measurement |
| --- | ---: | --- |
| End-to-end throughput | ≥5× | Versus tuned chunked scikit-allel on warm local storage, from opening the store through consuming all windows |
| In-memory throughput | ≥10× | Versus scikit-allel from identical decoded genotype blocks through window summaries, including counting and any repacking |
| Throughput relative to reading and decoding alone | ≥95% | Full Rust query divided by Rust read/decode-only throughput for the same fields, chunks, codecs, cache state and worker budget |
| Peak RSS growth | ≤5% | From 100k to 1M variants at 1k samples with fixed chunk shape, workers, buffer budget and streaming output |

Establish the Python and decode-only baselines in milestone 1. If the reader alone cannot reach 5× Python throughput, profile the reader and codecs first. Report both speedup and decode efficiency even when one target is missed. Investigate regressions above 5% when repeated runs show a change beyond normal benchmark variation.

## Expansion after 0.1

1. [x] Extend count-based analyses with site frequency spectra, Watterson’s θ, Tajima’s D and block jackknife uncertainty (`src/sfs.rs`).
2. [x] Add genotype-dependent analyses such as observed heterozygosity and Weir–Cockerham FST (`src/genotype.rs`).
3. [x] Add bounded-distance LD (`src/ld.rs`), selection scans (`garud_h`, `garud_g`, `pbs`, `ehh_decay`, `xpehh` in `src/selection.rs`) and exact/randomized PCA (`src/pca.rs`). All validated against scikit-allel 1.3.13 (NumPy SVD for PCA when SciPy is absent).
4. [x] Object storage (`https://`, `http://`, `s3://` with pure-Rust SigV4, `gs://` with bearer auth, `.zmetadata`, coalesced HTTP Range + Zarr v3 sharding), Python bindings via PyO3 + NumPy (`py.detach` GIL release), PLINK 1 (`.bed`/`.bim`/`.fam`), plain & gzipped/BGZF VCF (`.vcf`/`.vcf.gz`), and Zarr v3 support (`blosc`, `crc32c`, `gzip`, `sharding`, `zstd`).

## Roadmap to v1.0, at-scale benchmarks & manuscript

### 5. Focused `scikit-allel` / `sgkit` additions (Complete)
- [x] **Neutrality & diversity**: **Fay & Wu's H** (unnormalized + Zeng et al. 2006 normalized), **Fu & Li's D / F**, and **`windowed_watterson_theta`** (`src/sfs.rs`).
- [x] **Divergence**: **`windowed_weir_cockerham_fst`** (`src/genotype.rs`) and **`all_pairs_fst`** (`src/distance.rs`).
- [x] **Homozygosity & relatedness**: **`find_roh`** (`src/roh.rs`, exact gap-skipping tropical Viterbi in `O(M)` RAM) and **`pc_relate`** (`src/pc_relate.rs`, `symmetric_gram` + `popcnt` bitboards).
- [x] **Additional formats**: **tabix/CSI-indexed `.vcf.gz`** random access (`src/vcf/index.rs`) and **BCF v2.1/v2.2** (`src/bcf.rs`, BGZF + uncompressed + `.csi`).

### 6. Tree sequence (`tskit` / `.trees`) loader & native tree-sequence engine (Complete)
- [x] Pure-Rust **kastore v1.0** reader (`src/tskit.rs`) for `tskit` `.trees` files (nodes, edges, sites, mutations, individuals, populations, migrations, precomputed edge indexes) — zero C/HDF5 dependencies (`--no-default-features`).
- [x] **Materializing adapter** (`load_dosages` haploid/diploid `DosageBlock`, direct `site_counts`).
- [x] **Direct branch & site statistics** (`diversity`, `divergence`, `fst`, `segregating_sites`, `tajimas_d`, `f2`, `f3`, `f4`, `allele_frequency_spectrum` in $O(N + E + M)$) — validated to `1e-11` against `tskit 1.0.4` across multiallelic sites and silent back-mutations (`scripts/validate_phase6.py`, `tests/phase6.rs`), and faster than `tskit`'s C engine on every benchmark (1.80–8.14× in-mem, 1.49–5.61× incl. file load).

### 7. Systematic per-function benchmark & correctness matrix (Complete — GPU node pending)
- [x] One unified reproducible harness ([scripts/bench_matrix.py](scripts/bench_matrix.py)) outputting Markdown + `target/phase7_matrix.json` comparing **45 benchmark/parity rows** across:
  - `scikit-allel 1.3.13` (SFS, neutrality, diversity, FST, Tajima's D, Garud H, EHH/iHS/nSL/XP-EHH/XP-nSL, LD, admixture, `F_IS`)
  - `SciPy 1.18.1` (`pdist`: `cityblock`, `euclidean`, `hamming`) and `NumPy` (SVD PCA, VanRaden GRM, exact Fay & Wu H / per-base ROH Viterbi)
  - `sgkit 0.10.0` (`pc_relate` matched to `4.2e-14`, **4.86× faster**)
  - `PLINK v2.00a3` and `williamslab/ibis` C++ v1.21.0 on Linux `x86_64` (Intel Xeon Gold 6254, AVX-512; temporary staging deleted after benchmarking)
  - `tskit 1.0.4` (branch/site `diversity`, `f4`, polarised `afs` — **1.85–8.36× faster in-mem**)
- [x] **Linux `x86_64` full test suite** (`default` and `--no-default-features`) passed on Xeon Gold 6254.
- [ ] Private NVIDIA GPU comparison (`kr-colab/pg_gpu`) pending an L4/A100 host (no GPU on local M4 or `hyperion` login node).

### 8. Extreme optimisation rounds (CPU pass complete; deeper/GPU open)
- [x] Immediate CPU wins: complete diploid rows routed through `DosageBitboards` in `src/ld.rs` (`0.251 → 0.161 ms`, **22.83×** vs `scikit-allel`), complete-cohort `king_kinship` with precomputed `N_Aa` + runtime `POPCNT` (**2.80×** vs `PLINK v2.00a3` 4t), deferred `both` mask + runtime `POPCNT` in `ibis::find_ibd` (**2.01×** vs `williamslab/ibis` C++ v1.21.0 `-ibd2` 4t, **1.46×** 1t), and `py.detach` GIL release on PLINK/VCF Python bindings (`src/python.rs`).
- [x] `symmetric_gram` outer `BK = 256` L3-packed panel + runtime-dispatched **AVX2+FMA** (`4×2`) and **AVX-512F** (`4×4` single-pass) block loops (`grm` 4t **3.03× faster** / **3.10×** vs `PLINK v2.00a3`, 1t **4.25× faster**).
- [ ] Remaining CPU/I/O wins: fuse dosage decoding directly into `BK`-wide packed panels in `grm` (avoid full `160 MB` `W` allocation), `memchr`/word-level `\t` scanning in `src/vcf.rs`, runtime `POPCNT` in `DosageBitboards::pair_r`, `parallel` `get_partial_many` prefetching across Zarr v3 shards, and OpenEvolve-guided search.
- [ ] Optional **GPU backend** (`wgpu` / Metal on Apple Silicon, CUDA on Linux) for genuinely compute-bound `O(M²)`/`O(N²)` kernels (dense LD, local PCA, GRM at biobank scale), keeping CPU + streaming I/O dependency-free.

### 8.5. General-genetics usability & haplotype LD (Complete)
- [x] **BED / GFF3 / GTF parsers** (`src/intervals.rs`, zero-dep under `--no-default-features`): convert 0-based half-open BED and 1-based inclusive GFF3/GTF (`ID`/`gene_id`/`gene_name`, feature-type filters, `%XX` decoding, `##FASTA` stop) into `Region`, merged `Callable::Intervals` masks, and per-gene/feature windows.
- [x] **Phased haplotype LD** (`src/ld.rs`): bit-parallel `u64` packed haplotype representation (single `AND + POPCNT` per 64 haplotypes on complete cohorts, runtime-dispatched `POPCNT` on `x86_64`, exact `i128` determinant) for `D`, `D'`, `r`, and `r²` with missing masks, bounded-distance windows (`phased_bounded_ld`), and streaming LD decay curves (`phased_ld_decay`). **37.8× faster** than `scikit-allel` on `500 × 400` haplotypes.
- [x] **CLI binary** (`helixx`, feature-gated `cli` so library users pay zero extra compile cost): unified subcommands (`windows`, `qc`, `grm`, `king`, `ibis`, `pca`, `ld`, `roh`, `tskit`, `intervals`) across `.vcz`, PLINK `.bed`, `.vcf/.vcf.gz`, `.bcf`, and `.trees`, with `--bed`/`--gff` inputs and TSV/JSON stdout.

### 9. Public v0.1 / v1.0 release, at-scale testing & manuscript
- Confirm final public name (`helixx` or replacement) and trademark/ecosystem clearance.
- Initialise GitHub Actions CI (`linux-x86_64`, `linux-aarch64`, `macos-aarch64`, `windows-x86_64`).
- Publish crate on crates.io and prebuilt wheels on PyPI via `maturin` (`abi3-py310`, zero-copy NumPy/Arrow interop).
- **At-scale validation** on public biobank-scale cohorts (e.g. 1000 Genomes / HGDP+1kG / Ag3 full chromosomes / UKB-scale synthetic `.trees` + Zarr v3 sharded stores on S3/GCS) measuring cold/warm cloud throughput, peak RSS, and core scaling (1 → 128 cores).
- Draft **bioRxiv preprint + blog post** (*"Ultrafast population & statistical genetics for the post-biobank era"*): unified architecture (streaming Zarr v3 + PLINK + VCF + `tskit` + cloud + fused bit-parallel kernels), full reproducibility repo, and cross-ecosystem benchmark figures.

### 10. Modular statistical genetics (`statgen`) expansion
Keep core streaming I/O and `--no-default-features` lightweight while growing into a unified population + statistical genetics platform (opt-in feature or sibling workspace crate):
- **Phase 10a (Complete)**:
  - [x] **Linear & logistic/Firth GWAS** (`src/gwas.rs`): exact multi-trait FWL linear regression (`gwas_linear`, **7.6–13.4×** faster than `sgkit.gwas_linear_regression`, `|Δβ| = 5.0e-16`), IRLS binary logistic regression (`gwas_logistic`) with automatic Firth penalised likelihood fallback, self-contained exact `t`/`z` p-values, and `lambda_gc`.
  - [x] **Maximal unrelated pruning** (`statgen::maximal_independent_set` / `unrelated_from_pairs`, `--king-cutoff` / `sgkit.maximal_independent_set`).
  - [x] **Polygenic risk scoring** (`statgen::prs_score`, `--score`, optional mean imputation) and **greedy LD clumping** (`statgen::ld_clump`, `--clump` over dosage or phased LD pairs).
  - [x] Wired into `helixx` CLI (`gwas`, `unrelated`, `score`, `clump`) and PyO3 Python bindings (`py.detach`).
  - [x] **ADMIXTURE-style model-based ancestry estimation** (`admixture::admixture_em`, SQUAREM-1 accelerated EM with monotone log-likelihood safeguard, parallelized across variants, wired to `helixx admixture` CLI and Python `helixx.admixture_em`).
  - [x] **`ancIBD` 5-state continuous-time HMM** (`src/ancibd.rs`, Ringbauer et al. 2024): exact Walsh–Hadamard eigen-decomposition of `exp(Q · r)` (`< 1e-13` vs dense `expm`), phased haplotype (`ancibd_hap`) + unphased diploid `GP` (`ancibd_gp`) modes + `ancibd_posteriors_hap`, **`355–368M` marker-pairs/s** on Apple M4 (**20.7–25.4×** vs `ancIBD 0.8`, **4.1–4.8×** 1t, `corr = 1.000000`), Python bindings (`py.detach`). *(Streaming `GP` from GLIMPSE VCF/BCF/VCZ queued with Phase 10b.)*
  - [x] **Ancient DNA module** (`src/adna.rs`): bit-parallel pseudo-haploid **`pseudohaploid_pmr`** (**`26.2B` SNP-pairs/s** on `20k × 200` with 20% missing) + **`adna_read`** (`READ` degree calling), and one-call genomic-block-jackknifed **`qp_dstat`** & **`qp_f3`** (`ADMIXTOOLS`-style `5 Mbp` default blocks), wired to Python (`py.detach`).
- **Phase 10b — Biobank I/O, rare-variant tests & PRS estimation (Next)**: PLINK 2 `.pgen`/`.pvar`/`.psam` reader, gene-level rare-variant **burden / SKAT / ACAT** tests (reusing `src/intervals.rs` & FWL null residuals), **PRS estimation** (C+T tuning + ridge/SBLUP shrinkage weights beyond `prs_score`), BGEN v1.2/v1.3, continuous dosage/genotype probability (`DS`/`GP`) support, filtered store/Arrow/Parquet export, and sparse windowed LD matrices / LD scores.
- **Phase 10c — Heritability, mixed models & pedigree QC**: Haseman–Elston (`HE`) regression (reusing `grm`), whole-genome ridge regression (`REGENIE` Step 1+2 / `sgkit.regenie`), Ti/Tv + sex check + Mendelian error checking, and streaming `f4`/D-statistic block-jackknife tables.
