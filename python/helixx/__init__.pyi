from collections.abc import Sequence
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

__version__: str

class PyTreeSequence:
    def __init__(self, path: str) -> None: ...
    def info(self) -> dict[str, Any]: ...
    def diversity(
        self,
        sample_sets: Sequence[Sequence[int]],
        mode: Literal["site", "branch"] = "site",
        windows: Sequence[float] | None = None,
        span_normalise: bool = True,
    ) -> NDArray[np.float64]: ...
    def divergence(
        self,
        sample_sets: Sequence[Sequence[int]],
        indexes: Sequence[tuple[int, int]],
        mode: Literal["site", "branch"] = "site",
        windows: Sequence[float] | None = None,
        span_normalise: bool = True,
    ) -> NDArray[np.float64]: ...
    def fst(
        self,
        sample_sets: Sequence[Sequence[int]],
        indexes: Sequence[tuple[int, int]],
        mode: Literal["site", "branch"] = "site",
        windows: Sequence[float] | None = None,
    ) -> NDArray[np.float64]: ...
    def segregating_sites(
        self,
        sample_sets: Sequence[Sequence[int]],
        mode: Literal["site", "branch"] = "site",
        windows: Sequence[float] | None = None,
        span_normalise: bool = True,
    ) -> NDArray[np.float64]: ...
    def tajima_d(
        self,
        sample_sets: Sequence[Sequence[int]],
        mode: Literal["site", "branch"] = "site",
        windows: Sequence[float] | None = None,
    ) -> NDArray[np.float64]: ...
    def f2(
        self,
        sample_sets: Sequence[Sequence[int]],
        indexes: Sequence[tuple[int, int]],
        mode: Literal["site", "branch"] = "site",
        windows: Sequence[float] | None = None,
        span_normalise: bool = True,
    ) -> NDArray[np.float64]: ...
    def f3(
        self,
        sample_sets: Sequence[Sequence[int]],
        indexes: Sequence[tuple[int, int, int]],
        mode: Literal["site", "branch"] = "site",
        windows: Sequence[float] | None = None,
        span_normalise: bool = True,
    ) -> NDArray[np.float64]: ...
    def f4(
        self,
        sample_sets: Sequence[Sequence[int]],
        indexes: Sequence[tuple[int, int, int, int]],
        mode: Literal["site", "branch"] = "site",
        windows: Sequence[float] | None = None,
        span_normalise: bool = True,
    ) -> NDArray[np.float64]: ...
    def afs(
        self,
        sample_set: Sequence[int],
        mode: Literal["site", "branch"] = "site",
        polarised: bool = True,
        span_normalise: bool = True,
    ) -> NDArray[np.float64]: ...
    def read_dosages(
        self, diploid: bool = False
    ) -> tuple[list[str], NDArray[np.uint64], NDArray[np.int8]]: ...

# Progress configuration
def set_progress(
    enabled: bool | None = None,
    mode: Literal["auto", "always", "never"] | None = None,
    delay_ms: int | None = None,
    keep: bool | None = None,
) -> None: ...
def get_progress() -> dict[str, Any]: ...

# SFS & Neutrality
def sfs(dac: NDArray[np.uint64], n: int | None = None) -> NDArray[np.uint64]: ...
def sfs_folded(ac: NDArray[np.uint64], n: int | None = None) -> NDArray[np.uint64]: ...
def joint_sfs_folded(
    ac1: NDArray[np.uint64],
    ac2: NDArray[np.uint64],
    n1: int | None = None,
    n2: int | None = None,
) -> NDArray[np.uint64]: ...
def watterson_theta(
    pos: NDArray[np.uint64], ac: NDArray[np.uint64], start: int, stop: int
) -> float: ...
def windowed_watterson_theta(
    pos: NDArray[np.uint64], ac: NDArray[np.uint64], start: int, end: int, width: int
) -> list[tuple[int, int, float]]: ...
def tajima_d(ac: NDArray[np.uint64], min_sites: int = 3) -> float: ...
def windowed_tajima_d(
    ac: NDArray[np.uint64], size: int, step: int, min_sites: int = 3
) -> NDArray[np.float64]: ...
def fay_wu_h(dac: NDArray[np.uint64], n: int, normed: bool = False) -> float: ...
def fu_li_d(dac: NDArray[np.uint64], n: int) -> float: ...
def fu_li_f(dac: NDArray[np.uint64], n: int) -> float: ...

# Genotype & FST
def observed_heterozygosity(g: NDArray[np.int8]) -> NDArray[np.float64]: ...
def inbreeding_coefficient(g: NDArray[np.int8]) -> NDArray[np.float64]: ...
def hwe_exact_test(obs_hets: int, obs_hom1: int, obs_hom2: int) -> float: ...
def weir_cockerham_fst(
    g: NDArray[np.int8], subpops: Sequence[Sequence[int]], max_allele: int
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]: ...
def windowed_weir_cockerham_fst(
    calls: NDArray[np.int8],
    subpops: Sequence[Sequence[int]],
    max_allele: int,
    pos: NDArray[np.uint64],
    start: int,
    end: int,
    width: int,
) -> list[tuple[int, int, float]]: ...
def all_pairs_fst(populations: Sequence[NDArray[np.uint64]]) -> NDArray[np.float64]: ...

# LD & Pruning
def rogers_huff_r(gn: NDArray[np.int8]) -> NDArray[np.float64]: ...
def ld_prune(
    gn: NDArray[np.int8], size: int = 100, step: int = 20, threshold: float = 0.1
) -> NDArray[np.bool_]: ...
def phased_ld_matrix(
    haplotypes: NDArray[np.int8],
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.uint64],
]: ...
def phased_bounded_ld(
    haplotypes: NDArray[np.int8],
    positions: NDArray[np.uint64],
    max_distance: int,
    min_r2: float = 0.0,
) -> tuple[
    NDArray[np.uintp],
    NDArray[np.uintp],
    NDArray[np.uint64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.uint64],
]: ...
def phased_ld_decay(
    haplotypes: NDArray[np.int8],
    positions: NDArray[np.uint64],
    max_distance: int,
    bin_size: int,
) -> tuple[
    NDArray[np.uint64],
    NDArray[np.uint64],
    NDArray[np.uint64],
    NDArray[np.float64],
    NDArray[np.float64],
]: ...
def ld_clump(
    p_values: NDArray[np.float64],
    i_idx: NDArray[np.uintp],
    j_idx: NDArray[np.uintp],
    r2_vals: NDArray[np.float64],
    p1: float = 5e-8,
    p2: float = 1e-2,
    r2: float = 0.1,
) -> list[dict[str, Any]]: ...

# Selection
def windowed_garud_h(h: NDArray[np.int8], size: int, step: int) -> NDArray[np.float64]: ...
def windowed_garud_g(gn: NDArray[np.int8], size: int, step: int) -> NDArray[np.float64]: ...
def pbs(
    ac1: NDArray[np.uint64],
    ac2: NDArray[np.uint64],
    ac3: NDArray[np.uint64],
    window_size: int,
    step: int,
    normed: bool = True,
) -> NDArray[np.float64]: ...
def ehh_decay(h: NDArray[np.int8], truncate: bool = False) -> NDArray[np.float64]: ...
def xpehh(
    h1: NDArray[np.int8],
    h2: NDArray[np.int8],
    pos: NDArray[np.uint64],
    min_ehh: float = 0.05,
    include_edges: bool = False,
    gap_scale: float | None = 20000.0,
    max_gap: float | None = 200000.0,
) -> NDArray[np.float64]: ...
def ihs(
    h: NDArray[np.int8],
    pos: NDArray[np.uint64],
    min_maf: float = 0.05,
    min_ehh: float = 0.05,
    include_edges: bool = False,
    gap_scale: float | None = 20000.0,
    max_gap: float | None = 200000.0,
) -> NDArray[np.float64]: ...
def nsl(h: NDArray[np.int8]) -> NDArray[np.float64]: ...
def xpnsl(h1: NDArray[np.int8], h2: NDArray[np.int8]) -> NDArray[np.float64]: ...

# Structure, Distance, Relatedness, IBD & ROH
def pca(
    gn: NDArray[np.float64], n_components: int = 10, ploidy: float = 2.0
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]: ...
def admixture_em(
    dosages: NDArray[np.int8],
    k: int,
    max_iter: int = 200,
    tol: float = 1e-4,
    seed: int = 42,
    accelerate: bool = True,
) -> dict[str, Any]: ...
def pairwise_distance(
    x: NDArray[np.int8],
    metric: Literal["cityblock", "euclidean", "sqeuclidean", "hamming"] = "cityblock",
) -> NDArray[np.float64]: ...
def grm(
    gn: NDArray[np.int8], method: Literal["vanraden", "yang"] = "vanraden"
) -> NDArray[np.float64]: ...
def king_kinship(gn: NDArray[np.int8]) -> NDArray[np.float64]: ...
def pc_relate(
    dosages: NDArray[np.int8], pcs: NDArray[np.float64], maf_thresh: float = 0.01
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]: ...
def maximal_independent_set(
    n_samples: int, condensed_rel: NDArray[np.float64], threshold: float
) -> NDArray[np.uintp]: ...
def find_ibd(
    gn: NDArray[np.int8],
    pos: NDArray[np.uint64],
    min_len_bp: int = 2000000,
    min_snps: int = 256,
    error_rate_ibd1: float = 0.004,
    error_rate_ibd2: float = 0.008,
    max_block_errors: int = 1,
    call_ibd2: bool = True,
) -> list[dict[str, Any]]: ...
def find_roh(
    dosages: NDArray[np.int8],
    pos: NDArray[np.uint64],
    phet_roh: float = 0.001,
    phet_nonroh: Sequence[float] | None = None,
    transition: float = 1e-6,
    min_roh: int = 0,
    contig_size: int | None = None,
) -> tuple[list[dict[str, Any]], float]: ...

# Admixture f-stats & Ancient DNA / ancIBD
def patterson_f2(
    aca: NDArray[np.uint64], acb: NDArray[np.uint64]
) -> NDArray[np.float64]: ...
def average_patterson_f3(
    acc: NDArray[np.uint64],
    aca: NDArray[np.uint64],
    acb: NDArray[np.uint64],
    blen: int,
    normed: bool = True,
) -> tuple[float, float, float]: ...
def average_patterson_d(
    aca: NDArray[np.uint64],
    acb: NDArray[np.uint64],
    acc: NDArray[np.uint64],
    acd: NDArray[np.uint64],
    blen: int,
) -> tuple[float, float, float]: ...
def qp_dstat(
    positions: NDArray[np.uint64],
    aca: NDArray[np.uint64],
    acb: NDArray[np.uint64],
    acc: NDArray[np.uint64],
    acd: NDArray[np.uint64],
    block_size_bp: int = 5000000,
) -> dict[str, Any]: ...
def qp_f3(
    positions: NDArray[np.uint64],
    acc: NDArray[np.uint64],
    aca: NDArray[np.uint64],
    acb: NDArray[np.uint64],
    block_size_bp: int = 5000000,
) -> dict[str, Any]: ...
def pseudohaploid_pmr(
    calls: NDArray[np.int8],
) -> tuple[NDArray[np.float64], NDArray[np.uint64]]: ...
def adna_read(
    n_samples: int,
    pmr: NDArray[np.float64],
    n_called: NDArray[np.uint64],
    p0_ref: float | None = None,
    min_snps: int = 100,
) -> dict[str, Any]: ...
def ancibd_hap(
    hap_probs: NDArray[np.float64],
    positions: NDArray[np.uint64],
    map_cm: NDArray[np.float64],
    af: NDArray[np.float64] | None = None,
    ibd_in: float = 1.0,
    ibd_out: float = 10.0,
    ibd_switch: float = 10.0,
    error_rate: float = 0.001,
    min_af: float = 0.01,
    post_thresh: float = 0.95,
    max_gap_cm: float = 0.75,
    min_cm: float = 8.0,
    min_snps: int = 220,
) -> list[dict[str, Any]]: ...
def ancibd_gp(
    gp: NDArray[np.float64],
    positions: NDArray[np.uint64],
    map_cm: NDArray[np.float64],
    af: NDArray[np.float64] | None = None,
    ibd_in: float = 1.0,
    ibd_out: float = 10.0,
    ibd_switch: float = 10.0,
    error_rate: float = 0.001,
    min_af: float = 0.01,
    post_thresh: float = 0.95,
    max_gap_cm: float = 0.75,
    min_cm: float = 8.0,
    min_snps: int = 220,
) -> list[dict[str, Any]]: ...
def ancibd_hap_posteriors(
    hap_probs: NDArray[np.float64],
    positions: NDArray[np.uint64],
    map_cm: NDArray[np.float64],
    i: int,
    j: int,
    af: NDArray[np.float64] | None = None,
    ibd_in: float = 1.0,
    ibd_out: float = 10.0,
    ibd_switch: float = 10.0,
    error_rate: float = 0.001,
    min_af: float = 0.01,
) -> NDArray[np.float64]: ...
def ancibd_gp_ibd2(
    gp: NDArray[np.float64],
    positions: NDArray[np.uint64],
    map_cm: NDArray[np.float64],
    af: NDArray[np.float64] | None = None,
    r01: float = 1.0,
    r10: float = 10.0,
    r12: float = 5.0,
    r21: float = 10.0,
    r02: float = 0.0,
    r20: float = 0.0,
    error_rate: float = 0.001,
    min_af: float = 0.01,
    post_thresh: float = 0.95,
    max_gap_cm: float = 0.75,
    min_cm: float = 8.0,
    min_snps: int = 220,
) -> list[dict[str, Any]]:
    """Call unphased diploid IBD1 (`IBD >= 1`) and IBD2 segments from GP triples `(n_variants, n_samples, 3)`.

    Uses a 3-state continuous-time HMM (`IBD0`, `IBD1`, `IBD2`) over full normalized `[g0, g1, g2]`
    genotype posteriors with exact HWE likelihood ratios (`L_tilde[g] = (1 - e) * (w[g] / P[g]) + e`).
    Segment contract:
    - ``kind == "IBD2"``: called where ``P(IBD2) >= post_thresh``.
    - ``kind == "IBD1"``: called where ``P(IBD1) + P(IBD2) >= post_thresh`` (total ``IBD >= 1``,
      matching ``ancibd_gp`` so full-sibling tracks do not fragment at ``IBD1 <-> IBD2`` switches).
    For mutually exclusive ``[P(IBD0), P(IBD1), P(IBD2)]`` tracks, use ``ancibd_gp_posteriors``.

    Provenance: Custom ``helixx`` method — **not** a direct port of ``hringbauer/ancIBD``
    (whose core model is a 5-state phased haplotype-sharing HMM, with optional phased
    ``IBD2=True`` in v0.6+, not an unphased 3-state diploid ``GP`` HMM). Combines classical
    3-state ``{IBD0, IBD1, IBD2}`` HMM modeling and genotype-uncertainty IBD-tract inference
    with the ``ancIBD`` segment-calling workflow, HWE-mixing error smoothing, and 5-float
    sample-major pre-packing.

    Citations:
    - Purcell et al. (2007), "PLINK: A Tool Set for Whole-Genome Association and Population-Based Linkage Analyses", DOI: ``10.1086/519795``.
    - Albrechtsen et al. (2009), "Relatedness mapping and tracts of relatedness for genome-wide data in the presence of linkage disequilibrium", DOI: ``10.1002/gepi.20378``.
    - Severson, Korneliussen & Moltke (2022), "LocalNgsRelate: a software tool for inferring IBD sharing along the genome between pairs of individuals from low-depth NGS data", DOI: ``10.1093/bioinformatics/btab732``.
    - Ringbauer et al. (2024), "Accurate detection of identity-by-descent segments in human ancient DNA", DOI: ``10.1038/s41588-023-01582-w``.
    """
def ancibd_gp_posteriors(
    gp: NDArray[np.float64],
    positions: NDArray[np.uint64],
    map_cm: NDArray[np.float64],
    i: int,
    j: int,
    af: NDArray[np.float64] | None = None,
    r01: float = 1.0,
    r10: float = 10.0,
    r12: float = 5.0,
    r21: float = 10.0,
    r02: float = 0.0,
    r20: float = 0.0,
    error_rate: float = 0.001,
    min_af: float = 0.01,
) -> NDArray[np.float64]:
    """Compute per-variant 3-state ``[P(IBD0), P(IBD1), P(IBD2)]`` posteriors of shape ``(n_variants, 3)``.

    Provenance: Custom ``helixx`` method — **not** a direct port of ``hringbauer/ancIBD``
    (whose core model is a 5-state phased haplotype-sharing HMM, with optional phased
    ``IBD2=True`` in v0.6+, not an unphased 3-state diploid ``GP`` HMM).

    Citations:
    - Purcell et al. (2007), "PLINK: A Tool Set for Whole-Genome Association and Population-Based Linkage Analyses", DOI: ``10.1086/519795``.
    - Albrechtsen et al. (2009), "Relatedness mapping and tracts of relatedness for genome-wide data in the presence of linkage disequilibrium", DOI: ``10.1002/gepi.20378``.
    - Severson, Korneliussen & Moltke (2022), "LocalNgsRelate: a software tool for inferring IBD sharing along the genome between pairs of individuals from low-depth NGS data", DOI: ``10.1093/bioinformatics/btab732``.
    - Ringbauer et al. (2024), "Accurate detection of identity-by-descent segments in human ancient DNA", DOI: ``10.1038/s41588-023-01582-w``.
    """

# GWAS, Rare-Variant Tests & PRS
def gwas_linear(
    dosages: NDArray[np.int8],
    y: NDArray[np.float64],
    covars: NDArray[np.float64] | None = None,
) -> dict[str, Any]: ...
def gwas_logistic(
    dosages: NDArray[np.int8],
    y: NDArray[np.float64],
    covars: NDArray[np.float64] | None = None,
    always_firth: bool = False,
) -> dict[str, Any]: ...
def beta_maf_weights(
    af: NDArray[np.float64], a: float = 1.0, b: float = 25.0
) -> NDArray[np.float64]: ...
def acat_combine(
    p_values: NDArray[np.float64], weights: NDArray[np.float64] | None = None
) -> float: ...
def burden_test(
    dosages: NDArray[np.int8],
    y: NDArray[np.float64],
    covars: NDArray[np.float64] | None = None,
    weights: NDArray[np.float64] | None = None,
    maf_max: float = 0.05,
) -> dict[str, Any]: ...
def skat_test(
    dosages: NDArray[np.int8],
    y: NDArray[np.float64],
    covars: NDArray[np.float64] | None = None,
    weights: NDArray[np.float64] | None = None,
    maf_max: float = 0.05,
) -> dict[str, Any]: ...
def scan_genes(
    dosages: NDArray[np.int8],
    positions: NDArray[np.uint64],
    contig: str,
    gff_path: str,
    y: NDArray[np.float64],
    covars: NDArray[np.float64] | None = None,
    feature_types: Sequence[str] | None = None,
    maf_max: float = 0.05,
) -> list[dict[str, Any]]: ...
def prs_score(
    dosages: NDArray[np.int8],
    weights: NDArray[np.float64],
    impute_mean: bool = True,
) -> NDArray[np.float64]: ...
def prs_ct_tune(
    val_dosages: NDArray[np.int8],
    positions: NDArray[np.uint64],
    y_val: NDArray[np.float64],
    betas: NDArray[np.float64],
    p_values: NDArray[np.float64],
    max_dist_bp: int = 250000,
    p_grid: Sequence[float] | None = None,
    r2_grid: Sequence[float] | None = None,
) -> dict[str, Any]: ...
def prs_ridge(
    dosages: NDArray[np.int8], y: NDArray[np.float64], lambda_val: float
) -> NDArray[np.float64]: ...

# Streaming I/O (VCZ, PLINK 1/2, VCF, BCF, BED/GFF, tskit)
def read_dosages(
    path: str,
    contig: str | None = None,
    start: int | None = None,
    end: int | None = None,
    samples: Sequence[str] | None = None,
    pass_only: bool = True,
    count_a1: bool = True,
    skip_non_snps: bool = False,
) -> Any: ...
def scan_windows(
    path: str,
    contig: str,
    start: int,
    end: int,
    width: int,
    pop_a: Sequence[str],
    pop_b: Sequence[str],
    pass_only: bool = True,
    workers: int = 4,
    count_a1: bool = True,
    skip_non_snps: bool = False,
) -> list[dict[str, Any]]: ...
def qc_scan(
    path: str,
    contig: str,
    start: int,
    end: int,
    samples: Sequence[str] | None = None,
    pass_only: bool = True,
    count_a1: bool = True,
    skip_non_snps: bool = False,
) -> dict[str, Any]: ...
def vcz_scan_windows(
    path: str,
    contig: str,
    start: int,
    end: int,
    width: int,
    pop_a: Sequence[str],
    pop_b: Sequence[str],
    pass_only: bool = True,
    workers: int = 4,
) -> list[dict[str, Any]]: ...
def vcz_qc_scan(
    path: str,
    contig: str,
    start: int,
    end: int,
    samples: Sequence[str] | None = None,
    pass_only: bool = True,
) -> dict[str, Any]: ...
def read_vcz_dosages(
    path: str,
    contig: str,
    start: int,
    end: int,
    samples: Sequence[str] | None = None,
    pass_only: bool = True,
) -> tuple[list[str], NDArray[np.uint64], NDArray[np.int8]]: ...
def read_plink_dosages(
    path: str,
    contig: str,
    start: int,
    end: int,
    samples: Sequence[str] | None = None,
    count_a1: bool = True,
) -> tuple[list[str], NDArray[np.uint64], NDArray[np.int8]]: ...
def plink_qc_scan(
    path: str,
    contig: str,
    start: int,
    end: int,
    samples: Sequence[str] | None = None,
    count_a1: bool = True,
) -> dict[str, Any]: ...
def plink_scan_windows(
    path: str,
    contig: str,
    start: int,
    end: int,
    width: int,
    pop_a: Sequence[str],
    pop_b: Sequence[str],
    count_a1: bool = True,
) -> list[dict[str, Any]]: ...
def read_pgen_dosages(
    path: str,
    contig: str,
    start: int,
    end: int,
    samples: Sequence[str] | None = None,
) -> tuple[list[str], NDArray[np.uint64], NDArray[np.int8]]: ...
def read_vcf_dosages(
    path: str,
    contig: str,
    start: int,
    end: int,
    samples: Sequence[str] | None = None,
    pass_only: bool = True,
    skip_non_snps: bool = False,
) -> tuple[list[str], NDArray[np.uint64], NDArray[np.int8]]: ...
def vcf_qc_scan(
    path: str,
    contig: str,
    start: int,
    end: int,
    samples: Sequence[str] | None = None,
    pass_only: bool = True,
    skip_non_snps: bool = False,
) -> dict[str, Any]: ...
def vcf_scan_windows(
    path: str,
    contig: str,
    start: int,
    end: int,
    width: int,
    pop_a: Sequence[str],
    pop_b: Sequence[str],
    pass_only: bool = True,
    skip_non_snps: bool = False,
) -> list[dict[str, Any]]: ...
def read_bcf_dosages(
    path: str,
    contig: str,
    start: int,
    end: int,
    samples: Sequence[str] | None = None,
    pass_only: bool = True,
    skip_non_snps: bool = False,
) -> tuple[list[str], NDArray[np.uint64], NDArray[np.int8]]: ...
def bcf_qc_scan(
    path: str,
    contig: str,
    start: int,
    end: int,
    samples: Sequence[str] | None = None,
    pass_only: bool = True,
    skip_non_snps: bool = False,
) -> dict[str, Any]: ...
def bcf_scan_windows(
    path: str,
    contig: str,
    start: int,
    end: int,
    width: int,
    pop_a: Sequence[str],
    pop_b: Sequence[str],
    pass_only: bool = True,
    skip_non_snps: bool = False,
) -> list[dict[str, Any]]: ...
def read_bed(path: str) -> list[dict[str, Any]]: ...
def read_gff(
    path: str, feature_types: Sequence[str] | None = None
) -> list[dict[str, Any]]: ...
def tskit_info(path: str) -> dict[str, Any]: ...
def tskit_diversity(
    path: str,
    sample_sets: Sequence[Sequence[int]],
    mode: Literal["site", "branch"] = "site",
    windows: Sequence[float] | None = None,
    span_normalise: bool = True,
) -> NDArray[np.float64]: ...
def tskit_divergence(
    path: str,
    sample_sets: Sequence[Sequence[int]],
    indexes: Sequence[tuple[int, int]],
    mode: Literal["site", "branch"] = "site",
    windows: Sequence[float] | None = None,
    span_normalise: bool = True,
) -> NDArray[np.float64]: ...
def tskit_fst(
    path: str,
    sample_sets: Sequence[Sequence[int]],
    indexes: Sequence[tuple[int, int]],
    mode: Literal["site", "branch"] = "site",
    windows: Sequence[float] | None = None,
) -> NDArray[np.float64]: ...
def tskit_segregating_sites(
    path: str,
    sample_sets: Sequence[Sequence[int]],
    mode: Literal["site", "branch"] = "site",
    windows: Sequence[float] | None = None,
    span_normalise: bool = True,
) -> NDArray[np.float64]: ...
def tskit_tajima_d(
    path: str,
    sample_sets: Sequence[Sequence[int]],
    mode: Literal["site", "branch"] = "site",
    windows: Sequence[float] | None = None,
) -> NDArray[np.float64]: ...
def tskit_f2(
    path: str,
    sample_sets: Sequence[Sequence[int]],
    indexes: Sequence[tuple[int, int]],
    mode: Literal["site", "branch"] = "site",
    windows: Sequence[float] | None = None,
    span_normalise: bool = True,
) -> NDArray[np.float64]: ...
def tskit_f3(
    path: str,
    sample_sets: Sequence[Sequence[int]],
    indexes: Sequence[tuple[int, int, int]],
    mode: Literal["site", "branch"] = "site",
    windows: Sequence[float] | None = None,
    span_normalise: bool = True,
) -> NDArray[np.float64]: ...
def tskit_f4(
    path: str,
    sample_sets: Sequence[Sequence[int]],
    indexes: Sequence[tuple[int, int, int, int]],
    mode: Literal["site", "branch"] = "site",
    windows: Sequence[float] | None = None,
    span_normalise: bool = True,
) -> NDArray[np.float64]: ...
def tskit_afs(
    path: str,
    sample_set: Sequence[int],
    mode: Literal["site", "branch"] = "site",
    polarised: bool = True,
    span_normalise: bool = True,
) -> NDArray[np.float64]: ...
def read_tskit_dosages(
    path: str, diploid: bool = False
) -> tuple[list[str], NDArray[np.uint64], NDArray[np.int8]]: ...
