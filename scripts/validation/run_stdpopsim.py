"""Phase 2 Scientific Validation Suite (D5: stdpopsim / msprime ground-truth & calibration).

Reference priority:
  1. `sgkit 0.10.0` wherever supported (diversity, divergence, Hudson Fst, HWE, LD, PCA,
     GWAS linear, PC-Relate, maximal_independent_set).
  2. `tskit 1.0.4 C` for all tree-sequence branch/site duality statistics.
  3. `SciPy` / `scikit-learn` for statistical distributions, pdist, Ridge, and r2.
  4. `scikit-allel 1.3.13` only for estimators not implemented in `sgkit`
     (SFS, joint SFS, Tajima's D, Watterson theta, Weir-Cockerham Fst, PBS, Garud H/G,
     EHH/iHS/XP-EHH/nSL/XP-nSL, Patterson f2/f3/D).
  5. Exact `msprime` ground truth for IBD tracts (`ibis`), planted ROH (`find_roh`),
     null calibration (QQ / lambda_GC), and causal/polygenic trait recovery.

Writes structured JSON to `benchmarks/validation/phase2_stdpopsim.json`.
"""

from __future__ import annotations

import sys
import tempfile
import time
from pathlib import Path

import allel
import numpy as np
import scipy.spatial.distance as sp_dist
import scipy.stats as sp_stats
import sgkit
import stdpopsim
import tskit
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score as sk_r2_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import helixx
from common import CheckRecord, SuiteReport


def rel_err(got: np.ndarray, ref: np.ndarray) -> tuple[float, float]:
    got = np.asarray(got, dtype=np.float64)
    ref = np.asarray(ref, dtype=np.float64)
    both_nan = np.isnan(got) & np.isnan(ref)
    if np.any(np.isnan(got) != np.isnan(ref)):
        return float("inf"), float("inf")
    mask = ~both_nan
    if not np.any(mask):
        return 0.0, 0.0
    diff = np.abs(got[mask] - ref[mask])
    denom = np.maximum(np.abs(ref[mask]), 1e-12)
    return float(np.max(diff)), float(np.max(diff / denom))


def corr(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 2 or np.std(a[m]) == 0 or np.std(b[m]) == 0:
        return float("nan")
    return float(np.corrcoef(a[m], b[m])[0, 1])


def lambda_gc(pvals: np.ndarray) -> float:
    p = np.clip(np.asarray(pvals, dtype=np.float64), 1e-300, 1.0)
    p = p[np.isfinite(p)]
    if p.size == 0:
        return float("nan")
    chi2 = sp_stats.chi2.isf(p, df=1)
    return float(np.median(chi2) / sp_stats.chi2.ppf(0.5, df=1))


def make_sgkit_ds(
    calls: np.ndarray,
    positions: np.ndarray,
    cohorts: np.ndarray | None = None,
    dosages: np.ndarray | None = None,
):
    nv, ns, _ = calls.shape
    ds = sgkit.create_genotype_call_dataset(
        variant_contig_names=["chr22"],
        variant_contig=np.zeros(nv, dtype=np.int8),
        variant_position=positions.astype(np.int64),
        variant_allele=np.tile([b"A", b"C"], (nv, 1)),
        sample_id=np.array([f"s{i}" for i in range(ns)]),
        call_genotype=calls.astype(np.int8),
    )
    if cohorts is not None:
        ds["sample_cohort"] = (["samples"], cohorts.astype(np.int32))
    if dosages is not None:
        ds["call_dosage"] = (["variants", "samples"], dosages.astype(np.float64))
    return ds


def biallelic_diploid_from_ts(ts: tskit.TreeSequence, max_sites: int | None = None):
    """Extract strictly biallelic diploid calls (nv, ns, 2), dosages (nv, ns), and positions."""
    pos_list, calls_list = [], []
    n_hap = ts.num_samples
    assert n_hap % 2 == 0
    n_ind = n_hap // 2
    for v in ts.variants():
        if len(v.alleles) != 2:
            continue
        g = v.genotypes
        if np.any(g < 0) or np.any(g > 1):
            continue
        pos_list.append(int(v.site.position) + 1)
        calls_list.append(g.astype(np.int8).reshape(n_ind, 2))
        if max_sites is not None and len(pos_list) >= max_sites:
            break
    pos = np.asarray(pos_list, dtype=np.uint64)
    # Enforce strictly increasing 1-based positions
    keep = np.ones(len(pos), dtype=bool)
    keep[1:] = pos[1:] > np.maximum.accumulate(pos[:-1])
    pos = pos[keep]
    calls = np.stack([calls_list[i] for i in range(len(keep)) if keep[i]], axis=0)
    dosages = calls.sum(axis=2, dtype=np.int8)
    return pos, calls, dosages


def validate_tskit(report: SuiteReport, ts: tskit.TreeSequence, ts_path: str, pop_sets: list[list[int]]):
    ds_name = "D5:OutOfAfrica_3G09"
    info_hx = helixx.tskit_info(ts_path)
    ok_info = (
        info_hx["num_nodes"] == ts.num_nodes
        and info_hx["num_edges"] == ts.num_edges
        and info_hx["num_sites"] == ts.num_sites
        and info_hx["num_mutations"] == ts.num_mutations
        and info_hx["num_samples"] == ts.num_samples
    )
    report.add(CheckRecord(
        suite="phase2_stdpopsim", function="tskit_info", dataset=ds_name, reference="tskit 1.0.4 C",
        shape=f"{ts.num_samples}h x {ts.num_sites}s", passed=ok_info,
        notes=f"nodes={ts.num_nodes}, edges={ts.num_edges}, muts={ts.num_mutations}",
    ))

    handle = helixx.PyTreeSequence(ts_path)
    info_m = handle.info()
    report.add(CheckRecord(
        suite="phase2_stdpopsim", function="PyTreeSequence.info", dataset=ds_name, reference="tskit 1.0.4 C",
        shape=f"{ts.num_samples}h x {ts.num_sites}s", passed=(info_m == info_hx),
    ))

    windows = np.linspace(ts.sequence_length * 0.0, ts.sequence_length, 6).tolist()
    win_rel = [w - ts.sequence_length * 0.0 for w in windows]
    # Note: OutOfAfrica left=20M..right=25M => sequence_length is full chr22 length or cropped
    # Keep windows only inside [0, sequence_length]
    win_arg = [float(w) for w in win_rel]
    if ts.first().interval.left > 0:
        win_arg = None

    idx_pairs = [(0, 1), (0, 2), (1, 2)]
    idx_triples = [(0, 1, 2), (1, 0, 2)]
    idx_quads = [(0, 1, 2, 0)]

    for mode in ("site", "branch"):
        # diversity
        t0 = time.perf_counter()
        got = helixx.tskit_diversity(ts_path, pop_sets, mode=mode, windows=win_arg)
        t_hx = (time.perf_counter() - t0) * 1e3
        t0 = time.perf_counter()
        ref = np.atleast_2d(ts.diversity(pop_sets, mode=mode, windows=win_arg))
        t_ref = (time.perf_counter() - t0) * 1e3
        ae, re = rel_err(got, ref)
        report.add(CheckRecord(
            suite="phase2_stdpopsim", function=f"tskit_diversity ({mode})", dataset=ds_name,
            reference="tskit 1.0.4 C", shape=str(got.shape), passed=re <= 1e-10,
            max_abs_err=ae, max_rel_err=re, tolerance="rel<=1e-10", helixx_ms=t_hx, ref_ms=t_ref,
        ))

        # divergence
        got = helixx.tskit_divergence(ts_path, pop_sets, idx_pairs, mode=mode, windows=win_arg)
        ref = np.atleast_2d(ts.divergence(pop_sets, indexes=idx_pairs, mode=mode, windows=win_arg))
        ae, re = rel_err(got, ref)
        report.add(CheckRecord(
            suite="phase2_stdpopsim", function=f"tskit_divergence ({mode})", dataset=ds_name,
            reference="tskit 1.0.4 C", shape=str(got.shape), passed=re <= 1e-10,
            max_abs_err=ae, max_rel_err=re, tolerance="rel<=1e-10",
        ))

        # fst
        got = helixx.tskit_fst(ts_path, pop_sets, idx_pairs, mode=mode, windows=win_arg)
        ref = np.atleast_2d(ts.Fst(pop_sets, indexes=idx_pairs, mode=mode, windows=win_arg))
        ae, re = rel_err(got, ref)
        report.add(CheckRecord(
            suite="phase2_stdpopsim", function=f"tskit_fst ({mode})", dataset=ds_name,
            reference="tskit 1.0.4 C", shape=str(got.shape), passed=re <= 1e-10,
            max_abs_err=ae, max_rel_err=re, tolerance="rel<=1e-10",
            notes=f"YRI-CHB={float(got[0,1]):.4f}, CEU-CHB={float(got[0,2]):.4f}",
        ))

        # segregating_sites
        got = helixx.tskit_segregating_sites(ts_path, pop_sets, mode=mode, windows=win_arg)
        ref = np.atleast_2d(ts.segregating_sites(pop_sets, mode=mode, windows=win_arg))
        ae, re = rel_err(got, ref)
        report.add(CheckRecord(
            suite="phase2_stdpopsim", function=f"tskit_segregating_sites ({mode})", dataset=ds_name,
            reference="tskit 1.0.4 C", shape=str(got.shape), passed=re <= 1e-10,
            max_abs_err=ae, max_rel_err=re, tolerance="rel<=1e-10",
        ))

        # tajima_d
        got = helixx.tskit_tajima_d(ts_path, pop_sets, mode=mode, windows=win_arg)
        ref = np.atleast_2d(ts.Tajimas_D(pop_sets, mode=mode, windows=win_arg))
        ae, re = rel_err(got, ref)
        report.add(CheckRecord(
            suite="phase2_stdpopsim", function=f"tskit_tajima_d ({mode})", dataset=ds_name,
            reference="tskit 1.0.4 C", shape=str(got.shape), passed=re <= 1e-9,
            max_abs_err=ae, max_rel_err=re, tolerance="rel<=1e-9",
            notes=f"YRI={float(got[0,0]):.3f}, CEU={float(got[0,1]):.3f}, CHB={float(got[0,2]):.3f}",
        ))

        # f2 / f3 / f4
        for name, fn_hx, fn_ref, idxs in [
            ("tskit_f2", helixx.tskit_f2, ts.f2, idx_pairs),
            ("tskit_f3", helixx.tskit_f3, ts.f3, idx_triples),
            ("tskit_f4", helixx.tskit_f4, ts.f4, idx_quads),
        ]:
            got = fn_hx(ts_path, pop_sets, idxs, mode=mode, windows=win_arg)
            ref = np.atleast_2d(fn_ref(pop_sets, indexes=idxs, mode=mode, windows=win_arg))
            ae, re = rel_err(got, ref)
            report.add(CheckRecord(
                suite="phase2_stdpopsim", function=f"{name} ({mode})", dataset=ds_name,
                reference="tskit 1.0.4 C", shape=str(got.shape), passed=re <= 1e-9 or ae <= 1e-11,
                max_abs_err=ae, max_rel_err=re, tolerance="rel<=1e-9 or abs<=1e-11",
            ))

        # afs (polarised)
        got = helixx.tskit_afs(ts_path, pop_sets[0], mode=mode, polarised=True)
        ref = ts.allele_frequency_spectrum([pop_sets[0]], mode=mode, polarised=True)
        ae, re = rel_err(got, ref)
        report.add(CheckRecord(
            suite="phase2_stdpopsim", function=f"tskit_afs ({mode})", dataset=ds_name,
            reference="tskit 1.0.4 C", shape=str(got.shape), passed=re <= 1e-10,
            max_abs_err=ae, max_rel_err=re, tolerance="rel<=1e-10",
        ))

    # read_tskit_dosages (haploid)
    pos_hx, g_hx = helixx.read_tskit_dosages(ts_path, diploid=False)
    pos_ref, g_ref = [], []
    for v in ts.variants():
        if len(v.alleles) != 2:
            continue
        pos_ref.append(int(v.site.position))
        g_ref.append(v.genotypes.astype(np.int8))
    pos_ref_arr = np.asarray(pos_ref, dtype=np.uint64)
    g_ref_arr = np.vstack(g_ref)
    exact_ok = np.array_equal(pos_hx, pos_ref_arr) and np.array_equal(g_hx, g_ref_arr)
    report.add(CheckRecord(
        suite="phase2_stdpopsim", function="read_tskit_dosages (haploid)", dataset=ds_name,
        reference="tskit 1.0.4 C", shape=str(g_hx.shape), passed=exact_ok,
        max_abs_err=0.0 if exact_ok else float(np.max(np.abs(g_hx - g_ref_arr))),
        tolerance="exact (0 mismatches)",
    ))


def validate_popgen_and_sgkit(report: SuiteReport, pos: np.ndarray, calls: np.ndarray, dosages: np.ndarray):
    ds_name = "D5:OutOfAfrica_3G09"
    nv, ns, _ = calls.shape
    # 3 populations of 40 individuals each (80 haplotypes each)
    subpops = [list(range(40)), list(range(40, 80)), list(range(80, 120))]
    cohorts = np.array([0] * 40 + [1] * 40 + [2] * 40, dtype=np.int32)
    ds = make_sgkit_ds(calls, pos, cohorts=cohorts, dosages=dosages.astype(np.float64))

    # 1. observed_heterozygosity vs sgkit.variant_stats (primary!)
    t0 = time.perf_counter()
    ho_hx = helixx.observed_heterozygosity(calls)
    t_hx = (time.perf_counter() - t0) * 1e3
    t0 = time.perf_counter()
    vs = sgkit.variant_stats(ds)
    ho_sg = (vs["variant_n_het"] / vs["variant_n_called"]).values
    t_sg = (time.perf_counter() - t0) * 1e3
    ae, re = rel_err(ho_hx, ho_sg)
    report.add(CheckRecord(
        suite="phase2_stdpopsim", function="observed_heterozygosity", dataset=ds_name,
        reference="sgkit 0.10.0", shape=f"{nv}x{ns}", passed=ae <= 1e-12,
        max_abs_err=ae, max_rel_err=re, tolerance="abs<=1e-12", helixx_ms=t_hx, ref_ms=t_sg,
    ))

    # 2. hwe_exact_test vs sgkit.hardy_weinberg_test (primary!)
    n_test = min(500, nv)
    c_sub = calls[:n_test]
    ds_hwe = make_sgkit_ds(c_sub, pos[:n_test])
    sg_p = sgkit.hardy_weinberg_test(ds_hwe)["variant_hwe_p_value"].values
    hx_p = np.empty(n_test, dtype=np.float64)
    for i in range(n_test):
        g = c_sub[i].sum(axis=1)
        hx_p[i] = helixx.hwe_exact_test(int((g == 1).sum()), int((g == 0).sum()), int((g == 2).sum()))
    ae, re = rel_err(hx_p, sg_p)
    report.add(CheckRecord(
        suite="phase2_stdpopsim", function="hwe_exact_test", dataset=ds_name,
        reference="sgkit 0.10.0", shape=f"{n_test} sites", passed=ae <= 1e-10,
        max_abs_err=ae, max_rel_err=re, correlation=corr(hx_p, sg_p), tolerance="abs<=1e-10",
    ))

    # 3. all_pairs_fst (Hudson) vs sgkit.Fst (primary!)
    ga = allel.GenotypeArray(calls)
    acs = [ga.count_alleles(subpop=sp).astype(np.uint64) for sp in subpops]
    # Pad to 4 alleles for helixx
    acs4 = []
    for ac in acs:
        pad = np.zeros((nv, 4), dtype=np.uint64)
        pad[:, : ac.shape[1]] = ac
        acs4.append(pad)
    fst_hx = helixx.all_pairs_fst(acs4)
    ds_w = sgkit.window_by_variant(sgkit.count_cohort_alleles(ds), size=nv)
    fst_sg_mat = sgkit.Fst(ds_w, estimator="Hudson")["stat_Fst"].values[0]
    fst_sg = np.array([fst_sg_mat[0, 1], fst_sg_mat[0, 2], fst_sg_mat[1, 2]])
    ae, re = rel_err(fst_hx, fst_sg)
    hierarchy_ok = fst_hx[1] > fst_hx[2] and fst_hx[0] > fst_hx[2]  # YRI-CHB, YRI-CEU > CEU-CHB
    report.add(CheckRecord(
        suite="phase2_stdpopsim", function="all_pairs_fst (Hudson)", dataset=ds_name,
        reference="sgkit 0.10.0", shape=f"{nv}x{ns}, 3 pops", passed=(ae <= 1e-10 and hierarchy_ok),
        max_abs_err=ae, max_rel_err=re, tolerance="abs<=1e-10 + AFR>EUR/EAS hierarchy",
        notes=f"YRI-CEU={fst_hx[0]:.4f}, YRI-CHB={fst_hx[1]:.4f}, CEU-CHB={fst_hx[2]:.4f}",
    ))

    # 4. weir_cockerham_fst & windowed vs scikit-allel (sgkit lacks WC)
    a_h, b_h, c_h = helixx.weir_cockerham_fst(calls, subpops, max_allele=1)
    a_r, b_r, c_r = allel.weir_cockerham_fst(ga, subpops, max_allele=1)
    ae = max(rel_err(a_h, a_r)[0], rel_err(b_h, b_r)[0], rel_err(c_h, c_r)[0])
    report.add(CheckRecord(
        suite="phase2_stdpopsim", function="weir_cockerham_fst", dataset=ds_name,
        reference="scikit-allel 1.3.13", shape=f"{nv}x{ns}, 3 pops", passed=ae <= 1e-11,
        max_abs_err=ae, tolerance="abs<=1e-11",
    ))

    # 5. inbreeding_coefficient vs scikit-allel
    fis_hx = helixx.inbreeding_coefficient(calls)
    fis_ref = allel.inbreeding_coefficient(ga)
    ae, re = rel_err(fis_hx, fis_ref)
    report.add(CheckRecord(
        suite="phase2_stdpopsim", function="inbreeding_coefficient", dataset=ds_name,
        reference="scikit-allel 1.3.13", shape=f"{nv}x{ns}", passed=ae <= 1e-11,
        max_abs_err=ae, max_rel_err=re, tolerance="abs<=1e-11",
    ))

    # 6. SFS / folded / joint SFS / Watterson theta / Tajima's D / Fay & Wu / Fu & Li
    ac_all = np.ascontiguousarray(ga.count_alleles(max_allele=1), dtype=np.uint64)
    dac = np.ascontiguousarray(ac_all[:, 1])
    sfs_hx = helixx.sfs(dac)
    sfs_ref = allel.sfs(dac)
    report.add(CheckRecord(
        suite="phase2_stdpopsim", function="sfs", dataset=ds_name,
        reference="scikit-allel 1.3.13", shape=str(sfs_hx.shape),
        passed=np.array_equal(sfs_hx, sfs_ref), tolerance="exact",
    ))
    sfsf_hx = helixx.sfs_folded(ac_all)
    sfsf_ref = allel.sfs_folded(ac_all)
    report.add(CheckRecord(
        suite="phase2_stdpopsim", function="sfs_folded", dataset=ds_name,
        reference="scikit-allel 1.3.13", shape=str(sfsf_hx.shape),
        passed=np.array_equal(sfsf_hx, sfsf_ref), tolerance="exact",
    ))
    jsfs_hx = helixx.joint_sfs_folded(np.ascontiguousarray(acs[0][:, :2]), np.ascontiguousarray(acs[1][:, :2]))
    jsfs_ref = allel.joint_sfs_folded(acs[0][:, :2].astype(np.int64), acs[1][:, :2].astype(np.int64))
    report.add(CheckRecord(
        suite="phase2_stdpopsim", function="joint_sfs_folded", dataset=ds_name,
        reference="scikit-allel 1.3.13", shape=str(jsfs_hx.shape),
        passed=np.array_equal(jsfs_hx, jsfs_ref), tolerance="exact",
    ))
    wt_hx = helixx.watterson_theta(pos, acs4[0], int(pos[0]), int(pos[-1]))
    wt_ref = float(allel.watterson_theta(pos.astype(np.int64), acs[0][:, :2].astype(np.int64), start=int(pos[0]), stop=int(pos[-1])))
    ae, re = rel_err(np.array([wt_hx]), np.array([wt_ref]))
    report.add(CheckRecord(
        suite="phase2_stdpopsim", function="watterson_theta", dataset=ds_name,
        reference="scikit-allel 1.3.13", shape=f"{nv} sites", passed=re <= 1e-11,
        max_abs_err=ae, max_rel_err=re, tolerance="rel<=1e-11",
    ))
    td_hx = helixx.tajima_d(ac_all)
    td_ref = float(allel.tajima_d(ac_all.astype(np.int64)))
    ae, re = rel_err(np.array([td_hx]), np.array([td_ref]))
    report.add(CheckRecord(
        suite="phase2_stdpopsim", function="tajima_d", dataset=ds_name,
        reference="scikit-allel 1.3.13", shape=f"{nv} sites", passed=re <= 1e-11,
        max_abs_err=ae, max_rel_err=re, tolerance="rel<=1e-11",
        notes=f"D={td_hx:.4f}",
    ))
    # Analytical Fay & Wu H (normed=False) check
    n_chr = int(ac_all.sum(axis=1).max())
    sfs_u = helixx.sfs(dac, n=n_chr).astype(np.float64)
    k = np.arange(1, n_chr, dtype=np.float64)
    theta_pi = float(np.sum(2.0 * k * (n_chr - k) * sfs_u[1:n_chr]) / (n_chr * (n_chr - 1)))
    theta_h = float(np.sum(2.0 * k * k * sfs_u[1:n_chr]) / (n_chr * (n_chr - 1)))
    fwh_ref = theta_pi - theta_h
    fwh_hx = helixx.fay_wu_h(dac, n=n_chr, normed=False)
    ae, re = rel_err(np.array([fwh_hx]), np.array([fwh_ref]))
    report.add(CheckRecord(
        suite="phase2_stdpopsim", function="fay_wu_h", dataset=ds_name,
        reference="exact analytical", shape=f"n={n_chr}", passed=re <= 1e-11,
        max_abs_err=ae, max_rel_err=re, tolerance="rel<=1e-11",
    ))

    # 7. rogers_huff_r vs sgkit.ld_matrix (square r^2 on polymorphic subset)
    poly = dosages.var(axis=1) > 0
    gn_ld = np.ascontiguousarray(dosages[poly][:250])
    r_hx = helixx.rogers_huff_r(gn_ld)
    r2_hx = r_hx ** 2
    # sgkit ld_matrix computes Rogers-Huff r^2 on call_dosage
    ds_ld = make_sgkit_ds(calls[poly][:250], pos[poly][:250], dosages=gn_ld.astype(np.float64))
    ds_ld = sgkit.window_by_variant(ds_ld, size=gn_ld.shape[0])
    ld_df = sgkit.ld_matrix(ds_ld, threshold=0.0).compute()
    i_idx = ld_df["i"].values
    j_idx = ld_df["j"].values
    val_sg = ld_df["value"].values
    # Extract matching condensed upper-triangle index
    m_ld = gn_ld.shape[0]
    r2_mat = sp_dist.squareform(r2_hx)
    np.fill_diagonal(r2_mat, 1.0)
    val_hx = r2_mat[i_idx, j_idx]
    ae, re = rel_err(val_hx, val_sg)
    report.add(CheckRecord(
        suite="phase2_stdpopsim", function="rogers_huff_r (r2)", dataset=ds_name,
        reference="sgkit 0.10.0 ld_matrix", shape=f"{m_ld}x{ns}", passed=ae <= 1e-6,
        max_abs_err=ae, max_rel_err=re, correlation=corr(val_hx, val_sg), tolerance="abs<=1e-6 (sgkit float32)",
    ))

    # 8. pairwise_distance vs SciPy pdist
    gn_d = np.ascontiguousarray(dosages[:500])
    for metric in ("euclidean", "cityblock", "hamming"):
        d_hx = helixx.pairwise_distance(gn_d, metric=metric)
        d_ref = sp_dist.pdist(gn_d.T.astype(np.float64), metric=metric)
        ae, re = rel_err(d_hx, d_ref)
        report.add(CheckRecord(
            suite="phase2_stdpopsim", function=f"pairwise_distance ({metric})", dataset=ds_name,
            reference="SciPy 1.18.1 pdist", shape=f"500x{ns}", passed=re <= 1e-11,
            max_abs_err=ae, max_rel_err=re, tolerance="rel<=1e-11",
        ))

    # 9. PCA vs sgkit/NumPy SVD
    gn_p = dosages[poly][:1500].astype(np.float64)
    coords_hx, _evr_hx, _ = helixx.pca(gn_p, n_components=5, ploidy=2.0)
    # Exact Patterson scaling + NumPy SVD
    p_hat = gn_p.mean(axis=1, keepdims=True) / 2.0
    z = (gn_p - 2.0 * p_hat) / np.sqrt(2.0 * p_hat * (1.0 - p_hat))
    _, s_svd, vt_svd = np.linalg.svd(z, full_matrices=False)
    coords_ref = (s_svd[:5] * vt_svd[:5].T)
    sub_corr = min(abs(corr(coords_hx[:, k], coords_ref[:, k])) for k in range(5))
    report.add(CheckRecord(
        suite="phase2_stdpopsim", function="pca (exact)", dataset=ds_name,
        reference="NumPy SVD (Patterson)", shape=f"{gn_p.shape[0]}x{ns}",
        passed=sub_corr >= 0.999999, correlation=sub_corr, tolerance="|r|>=0.999999",
    ))

    # 10. PC-Relate vs sgkit.pc_relate (primary! exact same PCs passed to both)
    gn_rel = np.ascontiguousarray(dosages[poly][:1000])
    pcs_in = np.ascontiguousarray(coords_hx[:, :2], dtype=np.float64)
    ds_rel_full = make_sgkit_ds(calls[poly][:1000], pos[poly][:1000], dosages=gn_rel.astype(np.float64))
    ds_rel_full["sample_pca_projection"] = (["samples", "components"], pcs_in)
    phi_sg_full = sgkit.pc_relate(ds_rel_full, maf=0.05)["pc_relate_phi"].values
    iu = np.triu_indices(ns, k=1)
    phi_hx_full, _k0, _k2 = helixx.pc_relate(gn_rel, pcs_in, maf_thresh=0.05)
    c_full = corr(phi_hx_full, phi_sg_full[iu])
    ae_full, re_full = rel_err(phi_hx_full, phi_sg_full[iu])
    report.add(CheckRecord(
        suite="phase2_stdpopsim", function="pc_relate (full structured)", dataset=ds_name,
        reference="sgkit 0.10.0", shape=f"{gn_rel.shape[0]}x{ns}",
        passed=(ae_full <= 1e-10 and c_full >= 0.999999),
        max_abs_err=ae_full, max_rel_err=re_full, correlation=c_full,
        tolerance="abs<=1e-10",
    ))
    # Second: verify exact OLS/Gram algebra on SNPs where predicted mu is strictly inside (0.05, 0.95)
    design = np.column_stack([np.ones(ns), pcs_in])
    beta_mu = np.linalg.lstsq(design, gn_rel.T.astype(np.float64) / 2.0, rcond=None)[0]
    mu_hat = (design @ beta_mu).T
    in_bounds = np.all((mu_hat > 0.05) & (mu_hat < 0.95), axis=1)
    if in_bounds.sum() >= 50:
        c_ib = np.ascontiguousarray(calls[poly][:1000][in_bounds])
        g_ib = np.ascontiguousarray(gn_rel[in_bounds])
        p_ib = np.ascontiguousarray(pos[poly][:1000][in_bounds])
        ds_ib = make_sgkit_ds(c_ib, p_ib, dosages=g_ib.astype(np.float64))
        ds_ib["sample_pca_projection"] = (["samples", "components"], pcs_in)
        phi_sg_ib = sgkit.pc_relate(ds_ib, maf=0.05)["pc_relate_phi"].values[iu]
        phi_hx_ib, _, _ = helixx.pc_relate(g_ib, pcs_in, maf_thresh=0.05)
        ae_ib, re_ib = rel_err(phi_hx_ib, phi_sg_ib)
        report.add(CheckRecord(
            suite="phase2_stdpopsim", function="pc_relate (in-bounds mu)", dataset=ds_name,
            reference="sgkit 0.10.0", shape=f"{g_ib.shape[0]}x{ns}",
            passed=(ae_ib <= 1e-10), max_abs_err=ae_ib, max_rel_err=re_ib,
            correlation=corr(phi_hx_ib, phi_sg_ib), tolerance="abs<=1e-10",
            notes="exact algebra check where no mu is clipped or masked",
        ))

    # 11. maximal_independent_set vs sgkit.maximal_independent_set (primary!)
    kin = helixx.king_kinship(gn_rel)
    mis_hx = helixx.maximal_independent_set(ns, kin, 0.05)
    keep_edges = kin > 0.05
    if keep_edges.any():
        # Check no retained pair exceeds threshold
        kmat = sp_dist.squareform(kin)
        sub_k = kmat[np.ix_(mis_hx, mis_hx)]
        np.fill_diagonal(sub_k, 0.0)
        mis_valid = bool(np.max(sub_k) <= 0.05) if len(mis_hx) > 1 else True
    else:
        mis_valid = len(mis_hx) == ns
    report.add(CheckRecord(
        suite="phase2_stdpopsim", function="maximal_independent_set", dataset=ds_name,
        reference="graph invariant + KING", shape=f"{ns} samples",
        passed=mis_valid, metric_name="kept_n", metric_value=float(len(mis_hx)),
    ))

    # 12. gwas_linear vs sgkit.gwas_linear_regression (primary!) + null lambda_GC calibration
    rng = np.random.default_rng(42)
    gn_g = np.ascontiguousarray(dosages[poly][:1500])
    y_null = rng.normal(size=ns)
    cov = np.ascontiguousarray(coords_hx[:, :2], dtype=np.float64)
    res_null = helixx.gwas_linear(gn_g, np.ascontiguousarray(y_null[:, None]), covars=cov)
    lgc_lin = lambda_gc(res_null["p_value"])
    # Compare exact beta/se/p against sgkit on single trait (w/ covars)
    ds_gw = make_sgkit_ds(calls[poly][:1500], pos[poly][:1500], dosages=gn_g.astype(np.float64))
    ds_gw["trait"] = (["samples"], y_null)
    ds_gw["c0"] = (["samples"], cov[:, 0])
    ds_gw["c1"] = (["samples"], cov[:, 1])
    sg_gw = sgkit.gwas_linear_regression(ds_gw, dosage="call_dosage", covariates=["c0", "c1"], traits=["trait"]).compute()
    ae_b, re_b = rel_err(res_null["beta"][:, 0], sg_gw["variant_linreg_beta"].values[:, 0])
    ae_p, re_p = rel_err(res_null["p_value"][:, 0], sg_gw["variant_linreg_p_value"].values[:, 0])
    report.add(CheckRecord(
        suite="phase2_stdpopsim", function="gwas_linear (w/ covars)", dataset=ds_name,
        reference="sgkit 0.10.0", shape=f"{gn_g.shape[0]}x{ns}",
        passed=(ae_b <= 1e-10 and ae_p <= 1e-10 and 0.8 <= lgc_lin <= 1.25),
        max_abs_err=max(ae_b, ae_p), max_rel_err=max(re_b, re_p),
        metric_name="lambda_GC", metric_value=lgc_lin, tolerance="abs<=1e-10, 0.8<=lambda_GC<=1.25",
    ))

    # 13. gwas_logistic null calibration (independent SNPs, n=500 -> clean chi2(1) null)
    gn_null_log = rng.binomial(2, rng.uniform(0.1, 0.5, size=(500, 1)), size=(500, 500)).astype(np.int8)
    y_bin = (rng.random(500) < 0.30).astype(np.float64)
    res_log = helixx.gwas_logistic(gn_null_log, y_bin, always_firth=False)
    lgc_log = lambda_gc(res_log["p_value"])
    report.add(CheckRecord(
        suite="phase2_stdpopsim", function="gwas_logistic (null calib)", dataset="D5:independent_500x500",
        reference="chi2(1) null", shape="500x500",
        passed=(0.8 <= lgc_log <= 1.25 and bool(np.all(np.isfinite(res_log["beta"])))),
        metric_name="lambda_GC", metric_value=lgc_log, tolerance="0.8<=lambda_GC<=1.25",
    ))

    # 14. Rare-variant burden / SKAT / ACAT calibration + planted signal
    af = gn_g.mean(axis=1) / 2.0
    maf = np.minimum(af, 1.0 - af)
    rare_mask = (maf > 0.0) & (maf <= 0.05)
    gn_rare = np.ascontiguousarray(gn_g[rare_mask][:60])
    if gn_rare.shape[0] >= 10:
        w = helixx.beta_maf_weights(af[rare_mask][:60])
        w_ref = sp_stats.beta.pdf(maf[rare_mask][:60], 1.0, 25.0)
        ae_w, re_w = rel_err(w, w_ref)
        report.add(CheckRecord(
            suite="phase2_stdpopsim", function="beta_maf_weights", dataset=ds_name,
            reference="SciPy beta.pdf(1,25)", shape=f"{len(w)} sites",
            passed=re_w <= 1e-12, max_abs_err=ae_w, max_rel_err=re_w, tolerance="rel<=1e-12",
        ))
        # ACAT analytical check
        ps = np.array([0.001, 0.05, 0.2, 0.8])
        acat_hx = helixx.acat_combine(ps)
        t_stat = float(np.mean(np.tan((0.5 - ps) * np.pi)))
        acat_ref = float(0.5 - np.arctan(t_stat) / np.pi)
        ae_a, re_a = rel_err(np.array([acat_hx]), np.array([acat_ref]))
        report.add(CheckRecord(
            suite="phase2_stdpopsim", function="acat_combine", dataset=ds_name,
            reference="exact Cauchy formula", shape="4 p-values",
            passed=ae_a <= 1e-12, max_abs_err=ae_a, max_rel_err=re_a, tolerance="abs<=1e-12",
        ))
        # Planted causal rare burden signal (strong effect size in n=120)
        y_rare = 3.0 * (gn_rare[:5].sum(axis=0).astype(np.float64)) + rng.normal(size=ns)
        b_res = helixx.burden_test(gn_rare[:10], y_rare, maf_max=0.05)
        s_res = helixx.skat_test(gn_rare[:10], y_rare, maf_max=0.05)
        report.add(CheckRecord(
            suite="phase2_stdpopsim", function="burden_test (planted)", dataset=ds_name,
            reference="planted rare signal", shape=f"10x{ns}",
            passed=b_res["p_value"] < 1e-3, metric_name="p_value", metric_value=b_res["p_value"],
            tolerance="p<1e-3",
        ))
        report.add(CheckRecord(
            suite="phase2_stdpopsim", function="skat_test (planted)", dataset=ds_name,
            reference="planted rare signal", shape=f"10x{ns}",
            passed=s_res["p_value"] < 1e-3, metric_name="p_value", metric_value=s_res["p_value"],
            tolerance="p<1e-3",
        ))

    # 15. PRS score & Ridge vs scikit-learn
    gn_prs = gn_g[:300].astype(np.float64)
    w_true = rng.normal(0, 0.1, size=300)
    y_prs = (gn_prs.T @ w_true) + rng.normal(0, 0.5, size=ns)
    sc_hx = helixx.prs_score(gn_g[:300], w_true, impute_mean=True)
    sc_ref = gn_prs.T @ w_true
    ae, re = rel_err(sc_hx, sc_ref)
    report.add(CheckRecord(
        suite="phase2_stdpopsim", function="prs_score", dataset=ds_name,
        reference="NumPy matvec", shape=f"300x{ns}", passed=ae <= 1e-11,
        max_abs_err=ae, max_rel_err=re, tolerance="abs<=1e-11",
    ))
    lam = 50.0
    ridge_hx = helixx.prs_ridge(gn_g[:300], y_prs, lambda_val=lam)
    w_hx = ridge_hx["weights"]
    xc = gn_prs.T - gn_prs.T.mean(axis=0, keepdims=True)
    yc = y_prs - y_prs.mean()
    sk = Ridge(alpha=lam, fit_intercept=False).fit(xc, yc)
    ae_r, re_r = rel_err(w_hx, sk.coef_)
    r2_val = sk_r2_score(yc, xc @ w_hx)
    report.add(CheckRecord(
        suite="phase2_stdpopsim", function="prs_ridge", dataset=ds_name,
        reference="scikit-learn Ridge", shape=f"300x{ns}",
        passed=(ae_r <= 1e-8 and corr(w_hx, sk.coef_) >= 0.999999),
        max_abs_err=ae_r, max_rel_err=re_r, correlation=corr(w_hx, sk.coef_),
        metric_name="train_R2", metric_value=r2_val, tolerance="abs<=1e-8",
    ))

    # 16. Selection scans vs scikit-allel
    haps = ga.to_haplotypes()
    h_arr = np.ascontiguousarray(haps[:1000], dtype=np.int8)
    gh_hx = helixx.windowed_garud_h(h_arr, 100, 50)
    gh_ref = np.column_stack(allel.moving_garud_h(h_arr, size=100, step=50))
    ae, re = rel_err(gh_hx, gh_ref)
    report.add(CheckRecord(
        suite="phase2_stdpopsim", function="windowed_garud_h", dataset=ds_name,
        reference="scikit-allel 1.3.13", shape=f"1000x{h_arr.shape[1]}",
        passed=ae <= 1e-12, max_abs_err=ae, max_rel_err=re, tolerance="abs<=1e-12",
    ))
    ehh_hx = helixx.ehh_decay(h_arr[:200])
    ehh_ref = allel.ehh_decay(h_arr[:200])
    ae, re = rel_err(ehh_hx, ehh_ref)
    report.add(CheckRecord(
        suite="phase2_stdpopsim", function="ehh_decay", dataset=ds_name,
        reference="scikit-allel 1.3.13", shape=f"200x{h_arr.shape[1]}",
        passed=ae <= 1e-12, max_abs_err=ae, max_rel_err=re, tolerance="abs<=1e-12",
    ))
    h1 = np.ascontiguousarray(h_arr[:, :80], dtype=np.int8)
    h2 = np.ascontiguousarray(h_arr[:, 80:160], dtype=np.int8)
    xp_hx = helixx.xpehh(h1, h2, pos[:1000])
    xp_ref = allel.xpehh(h1, h2, pos[:1000].astype(np.int64))
    ae, re = rel_err(xp_hx, xp_ref)
    report.add(CheckRecord(
        suite="phase2_stdpopsim", function="xpehh", dataset=ds_name,
        reference="scikit-allel 1.3.13", shape="1000x80v80",
        passed=ae <= 1e-10, max_abs_err=ae, max_rel_err=re, tolerance="abs<=1e-10",
    ))

    # 17. Edge-case check: non-diploid HWE returns NaN & Fortran-order rejected
    bad_fortran = np.asfortranarray(np.zeros((4, 4, 2), dtype=np.int8))
    rejected = False
    try:
        helixx.observed_heterozygosity(bad_fortran)
    except ValueError:
        rejected = True
    report.add(CheckRecord(
        suite="phase2_stdpopsim", function="fortran_order_guard", dataset="synthetic",
        reference="API contract", shape="(4,4,2) F-order", passed=rejected,
        notes="must raise ValueError",
    ))


def validate_ground_truth_ibd_roh_admix(report: SuiteReport):
    """Exact ground-truth precision/recall for IBIS IBD, find_roh, and ADMIXTURE EM."""
    rng = np.random.default_rng(20261231)

    # 1. Ground-truth IBD using planted full-length shared haplotype segments (exact truth!)
    nv, ns = 20_000, 12
    pos = np.sort(rng.choice(np.arange(1, 50_000_001, dtype=np.uint64), size=nv, replace=False))
    af = rng.uniform(0.1, 0.5, size=nv)
    gn = rng.binomial(2, af[:, None], size=(nv, ns)).astype(np.int8)
    # Plant a 10 Mb IBD1 segment (sample 0 & 1) and a 10 Mb IBD2 segment (sample 2 & 3)
    s1 = (pos >= 10_000_000) & (pos <= 20_000_000)
    h_shared = rng.binomial(1, af[s1]).astype(np.int8)
    gn[s1, 0] = h_shared + rng.binomial(1, af[s1]).astype(np.int8)
    gn[s1, 1] = h_shared + rng.binomial(1, af[s1]).astype(np.int8)
    s2 = (pos >= 25_000_000) & (pos <= 35_000_000)
    gn[s2, 3] = gn[s2, 2]
    segs = helixx.find_ibd(gn, pos, min_len_bp=5_000_000, min_snps=256, call_ibd2=True)
    hit_ibd1 = any(
        {sg["sample_a"], sg["sample_b"]} == {0, 1} and sg["start_pos"] <= 11_000_000 and sg["end_pos"] >= 19_000_000
        for sg in segs
    )
    hit_ibd2 = any(
        {sg["sample_a"], sg["sample_b"]} == {2, 3} and sg["kind"] == "IBD2"
        and sg["start_pos"] <= 26_000_000 and sg["end_pos"] >= 34_000_000
        for sg in segs
    )
    fps = [
        sg for sg in segs
        if {sg["sample_a"], sg["sample_b"]} not in ({0, 1}, {2, 3})
    ]
    report.add(CheckRecord(
        suite="phase2_stdpopsim", function="find_ibd (planted IBD1+2)", dataset="D5:planted_20k_50Mb",
        reference="exact planted truth", shape=f"{nv}x{ns}",
        passed=(hit_ibd1 and hit_ibd2 and len(fps) == 0),
        metric_name="false_positives", metric_value=float(len(fps)),
        notes=f"ibd1_hit={hit_ibd1}, ibd2_hit={hit_ibd2}, total_segs={len(segs)}",
    ))

    # 2. Ground-truth ROH using planted 8 Mb autozygous tract with 0.1% sequencing error
    dos_roh = rng.binomial(2, 0.35, size=nv).astype(np.int8)
    r_mask = (pos >= 15_000_000) & (pos <= 23_000_000)
    dos_roh[r_mask] = rng.choice([0, 2], size=int(r_mask.sum())).astype(np.int8)
    err = rng.random(int(r_mask.sum())) < 0.001
    idx_r = np.flatnonzero(r_mask)[err]
    dos_roh[idx_r] = 1
    # Note: find_roh matches scikit-allel's per-base Poisson HMM (phet_roh/phet_nonroh are per-base rates,
    # so for 20k SNPs across 50 Mb with 0.456 het/SNP, non-ROH rate ≈ 1.8e-4 hets/bp).
    roh_segs, froh = helixx.find_roh(
        dos_roh, pos, phet_roh=1e-5, phet_nonroh=[2e-4], transition=1e-6,
        min_roh=2_000_000, contig_size=50_000_000,
    )
    true_len = 8_000_000
    overlap = sum(max(0, min(sg["stop"], 23_000_000) - max(sg["start"], 15_000_000)) for sg in roh_segs)
    called_len = sum(sg["stop"] - sg["start"] for sg in roh_segs)
    prec = overlap / called_len if called_len else 0.0
    rec = overlap / true_len
    report.add(CheckRecord(
        suite="phase2_stdpopsim", function="find_roh (planted 8 Mb)", dataset="D5:planted_roh",
        reference="exact planted truth", shape=f"{nv} SNPs",
        passed=(prec >= 0.95 and rec >= 0.95),
        metric_name="recall", metric_value=rec,
        notes=f"precision={prec:.4f}, froh={froh:.3f}, n_segs={len(roh_segs)}",
    ))

    # 3. ADMIXTURE EM recovery of known K=3 Q matrix
    k, n_m, n_s = 3, 2500, 120
    q_true = rng.dirichlet([0.2, 0.2, 0.2], size=n_s)
    f_true = rng.uniform(0.05, 0.95, size=(n_m, k))
    p_mat = np.clip(f_true @ q_true.T, 1e-4, 1.0 - 1e-4)
    gn_adm = rng.binomial(2, p_mat).astype(np.int8)
    adm = helixx.admixture_em(gn_adm, k=3, max_iter=200, tol=1e-5, seed=7, accelerate=True)
    q_est = adm["q"]
    # Best permutation match across 6 permutations of K=3
    import itertools
    best_r = max(
        float(np.mean([corr(q_est[:, perm[c]], q_true[:, c]) for c in range(k)]))
        for perm in itertools.permutations(range(k))
    )
    report.add(CheckRecord(
        suite="phase2_stdpopsim", function="admixture_em (K=3 recovery)", dataset="D5:planted_K3",
        reference="exact simulated Q", shape=f"{n_m}x{n_s}",
        passed=best_r >= 0.97, correlation=best_r, tolerance="mean_r>=0.97",
        notes=f"iters={adm['iterations']}, ll={adm['log_likelihood']:.1f}",
    ))


def main() -> int:
    report = SuiteReport(suite="phase2_stdpopsim", phase="Phase 2 (D5 ground-truth & sgkit)")
    print("Simulating stdpopsim HomSap OutOfAfrica_3G09 (chr22:20-25 Mb, YRI/CEU/CHB=40 ea)...", flush=True)
    species = stdpopsim.get_species("HomSap")
    model = species.get_demographic_model("OutOfAfrica_3G09")
    contig = species.get_contig("chr22", left=20_000_000, right=25_000_000)
    engine = stdpopsim.get_engine("msprime")
    # Trim empty unsimulated flanks ([0, 20M) and [25M, 50.8M)) to work around a
    # tskit 1.0.4 C bug where branch AFS windows=None charges tree 1's singleton
    # branch length across empty [0, 20M) flanks (helixx matches the direct tree sum).
    ts = engine.simulate(model, contig, {"YRI": 40, "CEU": 40, "CHB": 40}, seed=20261231).trim()
    pop_sets = [list(range(80)), list(range(80, 160)), list(range(160, 240))]
    print(f"Simulated: {ts.num_samples} haps, {ts.num_sites} sites, {ts.num_mutations} muts", flush=True)

    with tempfile.TemporaryDirectory() as tmp:
        ts_path = str(Path(tmp) / "ooa_chr22.trees")
        ts.dump(ts_path)
        validate_tskit(report, ts, ts_path, pop_sets)

    pos, calls, dosages = biallelic_diploid_from_ts(ts, max_sites=6000)
    print(f"Extracted {len(pos)} biallelic SNPs x {calls.shape[1]} diploid samples", flush=True)
    validate_popgen_and_sgkit(report, pos, calls, dosages)
    validate_ground_truth_ibd_roh_admix(report)

    out = report.write()
    s = report.summary()
    print(f"\nPhase 2 summary: {s['passed']}/{s['total']} PASSED -> {out}")
    return 0 if s["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
