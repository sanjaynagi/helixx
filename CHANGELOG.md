# Changelog

All notable changes to **helixx** are documented here. Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] — Unreleased

### Added
- **Streaming I/O**: local & cloud VCF Zarr 0.5 (`src/vcz/`), tabix/CSI `.vcf.gz`, BCF, PLINK 1 (`.bed`/`.bim`/`.fam`), PLINK 2 (`.pgen`/`.pvar`/`.psam`), BED/GFF/GTF intervals, and `tskit` `.trees` loader.
- **Opt-in CloudStore disk chunk cache** (`HELIXX_CACHE_DIR`, `HELIXX_CACHE_REFRESH`) with atomic writes and SHA-256 fanout.
- **Auto-dispatch Python I/O**: `read_dosages`, `scan_windows`, and `qc_scan` detect format by URI/extension.
- **Opt-in Dask wrappers** (`python/helixx/dask.py`, extra `helixx[dask]`): lazy `map_blocks` wrappers for `observed_heterozygosity`, `inbreeding_coefficient`, `weir_cockerham_fst`, `sfs_folded`, `gwas_linear`, and `gwas_logistic`.
- **Population & statistical genetics suite**:
  - Diversity & differentiation: windowed π, $D_{xy}$, Hudson's $F_{ST}$, Weir–Cockerham $F_{ST}$, observed/expected heterozygosity, inbreeding `F`, HWE exact test, `all_pairs_fst`.
  - SFS & neutrality: 1D/joint SFS (unfolded/folded/scaled), Watterson's θ, Tajima's D, Fay & Wu's H, Fu & Li's D/F, block jackknife.
  - Selection & haplotypes: Garud's H/G, haplotype diversity, PBS, EHH decay, iHS, XP-EHH, nSL, XP-nSL.
  - LD & pruning: Rogers–Huff `r`, bounded LD, `ld_prune`, `ld_clump`, phased LD matrix/bounded/decay.
  - Structure, relatedness, IBD & ROH: PCA, randomized PCA, ADMIXTURE EM, pairwise distances, VanRaden GRM, KING kinship, PC-Relate, maximal independent set, IBIS IBD1/IBD2, `find_roh`.
  - Admixture & ancient DNA: Patterson's `f2`/`f3`/`D`/`f4`-ratio, `qp_dstat`, `qp_f3`, `pseudohaploid_pmr`, `adna_read`, ancIBD HMM.
  - Statistical genetics: linear & Firth logistic GWAS, beta-MAF weights, ACAT, burden test, SKAT (exact trace-moment `χ²`), gene scans, PRS scoring/C+T/ridge.
- **Progress bars & spinners** (`src/progress.rs`, `indicatif 0.17`) across Rust, CLI (`--progress`, `--quiet`), and Python (terminal, Jupyter, Marimo).
- **Packaging**: MIT license, `maturin` `abi3-py310` wheels, full `.pyi` type stubs, `py.typed`, GitHub Actions CI & release workflows.

### Changed
- Standardised public API names before release:
  - `locate_unlinked` → `ld_prune`
  - `read_relatedness` → `adna_read`
  - `roh_mhmm` → `find_roh`
  - `pmr_pseudohaploid` → `pseudohaploid_pmr`
  - `prs_ridge_estimate` → `prs_ridge`
  - `heterozygosity_expected` → `expected_heterozygosity`
  - `moving_*` → `windowed_*` (`windowed_tajima_d`, `windowed_garud_h`, `windowed_garud_g`, `windowed_haplotype_diversity`, `windowed_patterson_f3`, `windowed_patterson_d`)
- Performance optimisations across 12 modules (`adna.rs`, `ancibd.rs`, `distance.rs`, `genotype.rs`, `gwas.rs`, `ibis.rs`, `ld.rs`, `pc_relate.rs`, `pca.rs`, `rare.rs`, `roh.rs`, `selection.rs`), including autonomous OpenEvolve NEON/branchless kernels for Firth logistic `sigmoid_batch_clamped`, IBIS `scan_pair`, phased LD `phased_n11_complete`, and PC-Relate `count_opp`.
