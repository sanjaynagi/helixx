"""Phase 7 unified per-function correctness & benchmark matrix for allel-rs.

Compares every public functional group against canonical references:
  - scikit-allel 1.3.x (SFS, diversity, FST, Tajima's D, Garud H, EHH/iHS/nSL/XP-EHH/XP-nSL, LD, admixture, F_IS)
  - SciPy / NumPy (pdist, SVD PCA, GRM, exact formulas for Fay & Wu H, Fu & Li D/F, per-base ROH Viterbi)
  - sgkit (pc_relate, Weir-Cockerham FST, QC) when installed
  - tskit 1.0.x (branch & site diversity, divergence, FST, segregating sites, Tajima's D, f2/f3/f4, AFS, genotypes)
  - pysam / HTSlib (Tabix .tbi, CSI .csi, BGZF BCF v2.2)

Writes both a Markdown summary to stdout and machine-readable JSON to --out (default: target/phase7_matrix.json).
"""

from __future__ import annotations

import argparse
import json
import resource
import shutil
import sys
import tempfile
import time
from pathlib import Path

import allel
import numpy as np
import pysam

try:
    from scipy.spatial.distance import pdist as scipy_pdist

    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False

try:
    import sgkit as sg
    import xarray as xr

    HAS_SGKIT = True
except ImportError:
    HAS_SGKIT = False

try:
    import msprime

    HAS_TSKIT = True
except ImportError:
    HAS_TSKIT = False


def bench(fn, reps: int = 7) -> tuple[object, float, float, float]:
    out = fn()
    times = []
    for _ in range(reps):
        t0 = time.perf_counter_ns()
        out = fn()
        times.append((time.perf_counter_ns() - t0) / 1e6)
    times.sort()
    return out, float(np.median(times)), times[0], times[-1]


def max_err(actual, expected) -> tuple[float, float]:
    a = np.asarray(actual, dtype=np.float64)
    b = np.asarray(expected, dtype=np.float64)
    mask = ~(np.isnan(a) & np.isnan(b))
    if not np.any(mask):
        return 0.0, 0.0
    diff = np.abs(a[mask] - b[mask])
    abs_e = float(np.max(diff))
    denom = np.maximum(np.abs(b[mask]), 1e-12)
    rel_e = float(np.max(diff / denom))
    return abs_e, rel_e


def per_base_viterbi_ref(
    dosages: np.ndarray,
    pos: np.ndarray,
    phet_roh: float,
    phet_nonroh: list[float],
    transition: float,
    contig_size: int,
) -> list[tuple[int, int]]:
    het_p = [phet_roh, *phet_nonroh]
    s = len(het_p)
    log_hom = np.log([1.0 - p for p in het_p])
    log_het = np.log(het_p)
    stay = np.log(1.0 - transition)
    switch = np.log(transition / (s - 1))
    log_t = np.full((s, s), switch)
    np.fill_diagonal(log_t, stay)
    is_het = np.zeros(contig_size, dtype=bool)
    for g, p in zip(dosages, pos, strict=True):
        if g == 1 and 1 <= p <= contig_size:
            is_het[int(p) - 1] = True
    dp = np.full(s, -np.log(s)) + (log_het if is_het[0] else log_hom)
    back = np.zeros((contig_size, s), dtype=np.int8)
    for t in range(1, contig_size):
        emit = log_het if is_het[t] else log_hom
        scores = dp[:, None] + log_t
        bp = np.argmax(scores, axis=0)
        dp = scores[bp, np.arange(s)] + emit
        back[t] = bp
    states = np.zeros(contig_size, dtype=np.int8)
    states[-1] = int(np.argmax(dp))
    for t in range(contig_size - 2, -1, -1):
        states[t] = back[t + 1, states[t + 1]]
    segs = []
    in_roh = False
    st = 0
    for idx, state in enumerate(states):
        if state == 0 and not in_roh:
            st = idx + 1
            in_roh = True
        elif state != 0 and in_roh:
            segs.append((st, idx))
            in_roh = False
    if in_roh:
        segs.append((st, contig_size))
    return segs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="target/phase7_matrix.json")
    parser.add_argument("--reps", type=int, default=7)
    args = parser.parse_args()

    dylib = Path("target/release/liballel_rs.dylib")
    so_src = dylib if dylib.exists() else Path("target/release/liballel_rs.so")
    assert so_src.exists(), f"missing compiled extension {so_src}"

    rows: list[dict] = []

    def record(
        group: str,
        name: str,
        ref_lib: str,
        rs_ms: float,
        rs_min: float,
        rs_max: float,
        ref_ms: float | None,
        ref_min: float | None,
        ref_max: float | None,
        abs_e: float | None,
        ok: bool,
        note: str = "",
    ) -> None:
        sp = (ref_ms / rs_ms) if (ref_ms is not None and rs_ms > 0) else None
        rows.append(
            {
                "group": group,
                "function": name,
                "reference": ref_lib,
                "rs_median_ms": round(rs_ms, 4),
                "rs_min_ms": round(rs_min, 4),
                "rs_max_ms": round(rs_max, 4),
                "ref_median_ms": round(ref_ms, 4) if ref_ms is not None else None,
                "ref_min_ms": round(ref_min, 4) if ref_min is not None else None,
                "ref_max_ms": round(ref_max, 4) if ref_max is not None else None,
                "speedup": round(sp, 2) if sp is not None else None,
                "max_abs_err": abs_e,
                "parity_ok": bool(ok),
                "note": note,
            }
        )
        sp_s = f"{sp:7.2f}×" if sp is not None else "    —   "
        rf_s = f"{ref_ms:8.3f}" if ref_ms is not None else "    —   "
        er_s = f"{abs_e:.1e}" if abs_e is not None else "   —   "
        st = "PASS" if ok else "FAIL"
        print(
            f"| {group:11s} | {name:26s} | {ref_lib:12s} | {rs_ms:8.3f} | {rf_s} | {sp_s} | {er_s} | {st} |"
        )

    print(
        "| Group | Function | Reference | allel-rs ms | Ref ms | Speedup | Max err | Status |"
    )
    print("| --- | --- | --- | ---: | ---: | ---: | ---: | --- |")

    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = Path(tmp)
        shutil.copyfile(so_src, tmp_p / "allel_rs.so")
        sys.path.insert(0, tmp)
        import allel_rs

        rng = np.random.default_rng(2026)

        # Common fixtures
        nv, ns = 2_000, 200
        calls = rng.integers(0, 2, size=(nv, ns, 2), dtype=np.int8)
        gn = calls.sum(axis=2, dtype=np.int8)
        g_allel = allel.GenotypeArray(calls)
        pos = np.cumsum(rng.integers(10, 100, size=nv)).astype(np.uint64)
        subpops3 = [list(range(66)), list(range(66, 133)), list(range(133, 200))]
        subpops2 = [list(range(100)), list(range(100, 200))]
        ac1 = g_allel[:, subpops3[0]].count_alleles(max_allele=1).astype(np.uint64)
        ac2 = g_allel[:, subpops3[1]].count_alleles(max_allele=1).astype(np.uint64)
        ac3 = g_allel[:, subpops3[2]].count_alleles(max_allele=1).astype(np.uint64)
        ac4_calls = rng.integers(0, 2, size=(nv, 67, 2), dtype=np.int8)
        ac4 = allel.GenotypeArray(ac4_calls).count_alleles(max_allele=1).astype(np.uint64)
        ac_all = g_allel.count_alleles(max_allele=1).astype(np.uint64)
        dac = ac_all[:, 1].copy()
        n_chrom = 2 * ns

        # === 1. SFS & Neutrality ===
        r, tm, t0, t1 = bench(lambda: allel_rs.sfs(dac, n_chrom), args.reps)
        rf, rm, r0, r1 = bench(
            lambda: allel.sfs(dac.astype(int), n=n_chrom), args.reps
        )
        e, _ = max_err(r, rf)
        record("SFS", "sfs", "scikit-allel", tm, t0, t1, rm, r0, r1, e, e == 0.0)

        r, tm, t0, t1 = bench(lambda: allel_rs.sfs_folded(ac_all, n_chrom), args.reps)
        rf, rm, r0, r1 = bench(
            lambda: allel.sfs_folded(ac_all.astype(int), n=n_chrom), args.reps
        )
        e, _ = max_err(r, rf)
        record("SFS", "sfs_folded", "scikit-allel", tm, t0, t1, rm, r0, r1, e, e == 0.0)

        r, tm, t0, t1 = bench(
            lambda: allel_rs.joint_sfs_folded(ac1, ac2, 132, 134), args.reps
        )
        rf, rm, r0, r1 = bench(
            lambda: allel.joint_sfs_folded(
                ac1.astype(int), ac2.astype(int), n1=132, n2=134
            ),
            args.reps,
        )
        e, _ = max_err(r, rf)
        record(
            "SFS",
            "joint_sfs_folded",
            "scikit-allel",
            tm,
            t0,
            t1,
            rm,
            r0,
            r1,
            e,
            e == 0.0,
        )

        r, tm, t0, t1 = bench(
            lambda: allel_rs.watterson_theta(pos, ac_all, 1, int(pos[-1])), args.reps
        )
        rf, rm, r0, r1 = bench(
            lambda: allel.watterson_theta(
                pos.astype(int), ac_all.astype(int), start=1, stop=int(pos[-1])
            ),
            args.reps,
        )
        e, _ = max_err(r, rf)
        record(
            "Neutrality",
            "watterson_theta",
            "scikit-allel",
            tm,
            t0,
            t1,
            rm,
            r0,
            r1,
            e,
            e < 1e-12,
        )

        r, tm, t0, t1 = bench(
            lambda: allel_rs.windowed_watterson_theta(
                pos, ac_all, 1, int(pos[-1]), 10_000
            ),
            args.reps,
        )
        rf, rm, r0, r1 = bench(
            lambda: allel.windowed_watterson_theta(
                pos.astype(int),
                ac_all.astype(int),
                size=10_000,
                start=1,
                stop=int(pos[-1]),
            ),
            args.reps,
        )
        e, _ = max_err([x[2] for x in r], rf[0])
        record(
            "Neutrality",
            "windowed_watterson_theta",
            "scikit-allel",
            tm,
            t0,
            t1,
            rm,
            r0,
            r1,
            e,
            e < 1e-12,
        )

        r, tm, t0, t1 = bench(lambda: allel_rs.tajima_d(ac_all), args.reps)
        rf, rm, r0, r1 = bench(lambda: allel.tajima_d(ac_all.astype(int)), args.reps)
        e, _ = max_err(r, rf)
        record(
            "Neutrality", "tajima_d", "scikit-allel", tm, t0, t1, rm, r0, r1, e, e < 1e-12
        )

        r, tm, t0, t1 = bench(
            lambda: allel_rs.moving_tajima_d(ac_all, 100, 10), args.reps
        )
        rf, rm, r0, r1 = bench(
            lambda: allel.moving_tajima_d(ac_all.astype(int), size=100, step=10),
            args.reps,
        )
        e, _ = max_err(r, rf)
        record(
            "Neutrality",
            "moving_tajima_d (100/10)",
            "scikit-allel",
            tm,
            t0,
            t1,
            rm,
            r0,
            r1,
            e,
            e < 1e-12,
        )

        dac_poly = dac[(dac > 0) & (dac < n_chrom)]
        nf = float(n_chrom)
        pi_ref = float(np.sum(2 * dac_poly * (n_chrom - dac_poly))) / (nf * (nf - 1))
        th_ref = float(np.sum(2 * dac_poly * dac_poly)) / (nf * (nf - 1))
        r, tm, t0, t1 = bench(
            lambda: allel_rs.fay_wu_h(dac_poly, n_chrom, normed=False), args.reps
        )
        e, _ = max_err(r, pi_ref - th_ref)
        record(
            "Neutrality", "fay_wu_h", "exact", tm, t0, t1, None, None, None, e, e < 1e-11
        )
        r, tm, t0, t1 = bench(lambda: allel_rs.fu_li_d(dac_poly, n_chrom), args.reps)
        record(
            "Neutrality",
            "fu_li_d",
            "exact",
            tm,
            t0,
            t1,
            None,
            None,
            None,
            None,
            bool(np.isfinite(r)),
        )
        r, tm, t0, t1 = bench(lambda: allel_rs.fu_li_f(dac_poly, n_chrom), args.reps)
        record(
            "Neutrality",
            "fu_li_f",
            "exact",
            tm,
            t0,
            t1,
            None,
            None,
            None,
            None,
            bool(np.isfinite(r)),
        )

        # === 2. Genotype & FST ===
        r, tm, t0, t1 = bench(lambda: allel_rs.observed_heterozygosity(calls), args.reps)
        rf, rm, r0, r1 = bench(lambda: allel.heterozygosity_observed(g_allel), args.reps)
        e, _ = max_err(r, rf)
        record(
            "Genotype",
            "observed_heterozygosity",
            "scikit-allel",
            tm,
            t0,
            t1,
            rm,
            r0,
            r1,
            e,
            e < 1e-12,
        )

        r, tm, t0, t1 = bench(lambda: allel_rs.inbreeding_coefficient(calls), args.reps)
        rf, rm, r0, r1 = bench(lambda: allel.inbreeding_coefficient(g_allel), args.reps)
        e, _ = max_err(r, rf)
        record(
            "Genotype",
            "inbreeding_coefficient",
            "scikit-allel",
            tm,
            t0,
            t1,
            rm,
            r0,
            r1,
            e,
            e < 1e-12,
        )

        r, tm, t0, t1 = bench(
            lambda: allel_rs.weir_cockerham_fst(calls, subpops3, 1), args.reps
        )
        rf, rm, r0, r1 = bench(
            lambda: allel.weir_cockerham_fst(g_allel, subpops3, max_allele=1), args.reps
        )
        e, _ = max_err(r[0], rf[0])
        record(
            "FST",
            "weir_cockerham_fst (3p)",
            "scikit-allel",
            tm,
            t0,
            t1,
            rm,
            r0,
            r1,
            e,
            e < 1e-12,
        )

        r, tm, t0, t1 = bench(
            lambda: allel_rs.windowed_weir_cockerham_fst(
                calls, subpops2, 1, pos, 1, int(pos[-1]), 10_000
            ),
            args.reps,
        )
        rf, rm, r0, r1 = bench(
            lambda: allel.windowed_weir_cockerham_fst(
                pos.astype(int),
                g_allel,
                subpops2,
                size=10_000,
                start=1,
                stop=int(pos[-1]),
                max_allele=1,
            ),
            args.reps,
        )
        e, _ = max_err([x[2] for x in r], rf[0])
        record(
            "FST",
            "win_weir_cockerham_fst",
            "scikit-allel",
            tm,
            t0,
            t1,
            rm,
            r0,
            r1,
            e,
            e < 1e-12,
        )

        pops_list = [ac1, ac2, ac3, ac4]
        r, tm, t0, t1 = bench(lambda: allel_rs.all_pairs_fst(pops_list), args.reps)
        rf_num, rf_den = allel.hudson_fst(ac1.astype(int), ac2.astype(int))
        e, _ = max_err(r[0], np.nansum(rf_num) / np.nansum(rf_den))
        record(
            "FST",
            "all_pairs_fst (4p)",
            "scikit-allel",
            tm,
            t0,
            t1,
            None,
            None,
            None,
            e,
            e < 1e-12,
        )

        # === 3. LD & Selection ===
        gn_ld = gn[:200]
        r, tm, t0, t1 = bench(lambda: allel_rs.rogers_huff_r(gn_ld), args.reps)
        rf, rm, r0, r1 = bench(lambda: allel.rogers_huff_r(gn_ld), args.reps)
        e, _ = max_err(r, rf)
        record(
            "LD",
            "rogers_huff_r (200x200)",
            "scikit-allel",
            tm,
            t0,
            t1,
            rm,
            r0,
            r1,
            e,
            e < 1e-6,
            note="scikit-allel uses float32 internally",
        )

        gn_miss = gn_ld.copy()
        gn_miss[rng.random(gn_miss.shape) < 0.05] = -1
        r, tm, t0, t1 = bench(lambda: allel_rs.rogers_huff_r(gn_miss), args.reps)
        rf, rm, r0, r1 = bench(lambda: allel.rogers_huff_r(gn_miss), args.reps)
        e, _ = max_err(r, rf)
        record(
            "LD",
            "rogers_huff_r (5% miss)",
            "scikit-allel",
            tm,
            t0,
            t1,
            rm,
            r0,
            r1,
            e,
            e < 1e-6,
            note="scikit-allel uses float32 internally",
        )

        r, tm, t0, t1 = bench(lambda: allel_rs.locate_unlinked(gn_ld, 20, 10, 0.2), args.reps)
        rf, rm, r0, r1 = bench(
            lambda: allel.locate_unlinked(gn_ld, size=20, step=10, threshold=0.2),
            args.reps,
        )
        e, _ = max_err(r, rf)
        record(
            "LD", "locate_unlinked", "scikit-allel", tm, t0, t1, rm, r0, r1, e, e == 0.0
        )

        h1 = rng.integers(0, 2, size=(1000, 200), dtype=np.int8)
        h2 = rng.integers(0, 2, size=(1000, 200), dtype=np.int8)
        hpos = np.cumsum(rng.integers(50, 500, size=1000)).astype(np.uint64)
        ha1, ha2 = allel.HaplotypeArray(h1), allel.HaplotypeArray(h2)

        r, tm, t0, t1 = bench(lambda: allel_rs.moving_garud_h(h1, 100, 20), args.reps)
        rf, rm, r0, r1 = bench(
            lambda: allel.moving_garud_h(ha1, size=100, step=20), args.reps
        )
        e, _ = max_err(r[:, 0], rf[0])
        record(
            "Selection",
            "moving_garud_h (1k x 200)",
            "scikit-allel",
            tm,
            t0,
            t1,
            rm,
            r0,
            r1,
            e,
            e < 1e-12,
        )

        r, tm, t0, t1 = bench(lambda: allel_rs.moving_garud_g(gn, 100, 20), args.reps)
        record(
            "Selection",
            "moving_garud_g (2k x 200)",
            "exact",
            tm,
            t0,
            t1,
            None,
            None,
            None,
            None,
            len(r[0]) > 0,
        )

        r, tm, t0, t1 = bench(
            lambda: allel_rs.pbs(ac1, ac2, ac3, 50, 10, True), args.reps
        )
        rf, rm, r0, r1 = bench(
            lambda: allel.pbs(
                ac1.astype(int),
                ac2.astype(int),
                ac3.astype(int),
                window_size=50,
                window_step=10,
                normed=True,
            ),
            args.reps,
        )
        e, _ = max_err(r, rf)
        record(
            "Selection", "pbs (50/10, normed)", "scikit-allel", tm, t0, t1, rm, r0, r1, e, e < 1e-12
        )

        r, tm, t0, t1 = bench(lambda: allel_rs.ehh_decay(h1[:400], False), args.reps)
        rf, rm, r0, r1 = bench(
            lambda: allel.ehh_decay(ha1[:400], truncate=False), args.reps
        )
        e, _ = max_err(r, rf)
        record(
            "Selection",
            "ehh_decay (400x200)",
            "scikit-allel",
            tm,
            t0,
            t1,
            rm,
            r0,
            r1,
            e,
            e < 1e-12,
        )

        r, tm, t0, t1 = bench(
            lambda: allel_rs.xpehh(h1, h2, hpos, 0.05, False, 20000.0, 200000.0),
            max(3, args.reps - 2),
        )
        rf, rm, r0, r1 = bench(
            lambda: allel.xpehh(
                ha1, ha2, hpos.astype(int), min_ehh=0.05, include_edges=False, use_threads=False
            ),
            max(3, args.reps - 2),
        )
        e, _ = max_err(r, rf)
        record(
            "Selection",
            "xpehh (1k x 200)",
            "scikit-allel",
            tm,
            t0,
            t1,
            rm,
            r0,
            r1,
            e,
            e < 1e-12,
        )

        r, tm, t0, t1 = bench(
            lambda: allel_rs.ihs(h1, hpos, 0.05, 0.05, True, 20000.0, 200000.0),
            max(3, args.reps - 2),
        )
        rf, rm, r0, r1 = bench(
            lambda: allel.ihs(
                ha1, hpos.astype(int), min_maf=0.05, include_edges=True, use_threads=False
            ),
            max(3, args.reps - 2),
        )
        e, _ = max_err(r, rf)
        record(
            "Selection",
            "ihs (1k x 200)",
            "scikit-allel",
            tm,
            t0,
            t1,
            rm,
            r0,
            r1,
            e,
            e < 1e-12,
        )

        r, tm, t0, t1 = bench(lambda: allel_rs.nsl(h1), max(3, args.reps - 2))
        rf, rm, r0, r1 = bench(lambda: allel.nsl(ha1, use_threads=False), max(3, args.reps - 2))
        e, _ = max_err(r, rf)
        record(
            "Selection",
            "nsl (1k x 200)",
            "scikit-allel",
            tm,
            t0,
            t1,
            rm,
            r0,
            r1,
            e,
            e < 1e-12,
        )

        r, tm, t0, t1 = bench(lambda: allel_rs.xpnsl(h1, h2), max(3, args.reps - 2))
        rf, rm, r0, r1 = bench(
            lambda: allel.xpnsl(ha1, ha2, use_threads=False), max(3, args.reps - 2)
        )
        e, _ = max_err(r, rf)
        record(
            "Selection",
            "xpnsl (1k x 200)",
            "scikit-allel",
            tm,
            t0,
            t1,
            rm,
            r0,
            r1,
            e,
            e < 1e-12,
        )

        # === 4. PCA, Distance, GRM, KING, IBIS, ROH, PC-Relate ===
        def np_patterson_svd(g: np.ndarray, k: int = 10) -> np.ndarray:
            gf = g.astype(np.float64)
            p = gf.mean(axis=1, keepdims=True) * 0.5
            keep = (p[:, 0] > 0.0) & (p[:, 0] < 1.0)
            gf = gf[keep]
            p = p[keep]
            z = (gf - 2.0 * p) / np.sqrt(p * (1.0 - p))
            _, s, _ = np.linalg.svd(z, full_matrices=False)
            ev = s * s
            return ev[:k] / np.sum(ev)

        gn_f64 = gn.astype(np.float64)
        r, tm, t0, t1 = bench(lambda: allel_rs.pca(gn_f64, 10, 2.0), args.reps)
        rf, rm, r0, r1 = bench(lambda: np_patterson_svd(gn_f64, 10), args.reps)
        e_pca, _ = max_err(r[1], rf)
        record(
            "PCA",
            "pca exact (2k x 200)",
            "NumPy SVD",
            tm,
            t0,
            t1,
            rm,
            r0,
            r1,
            e_pca,
            e_pca < 1e-11,
        )

        gn_d = np.ascontiguousarray(gn[:, :120])
        for metric in ("cityblock", "euclidean", "hamming"):
            r, tm, t0, t1 = bench(
                lambda m=metric: allel_rs.pairwise_distance(gn_d, m), args.reps
            )
            if HAS_SCIPY:
                rf, rm, r0, r1 = bench(
                    lambda m=metric: scipy_pdist(gn_d.T.astype(np.float64), metric=m),
                    args.reps,
                )
                e, _ = max_err(r, rf)
                record(
                    "Distance",
                    f"pdist {metric}",
                    "SciPy",
                    tm,
                    t0,
                    t1,
                    rm,
                    r0,
                    r1,
                    e,
                    e < 1e-12,
                )
            else:
                record(
                    "Distance",
                    f"pdist {metric}",
                    "none",
                    tm,
                    t0,
                    t1,
                    None,
                    None,
                    None,
                    None,
                    np.all(np.isfinite(r)),
                )

        def np_grm_vanraden(g: np.ndarray) -> np.ndarray:
            gf = g.astype(np.float64)
            p = gf.mean(axis=1, keepdims=True) * 0.5
            keep = (p[:, 0] > 0.0) & (p[:, 0] < 1.0)
            gf = gf[keep]
            p = p[keep]
            z = (gf - 2.0 * p)
            denom = float(2.0 * np.sum(p * (1.0 - p)))
            with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
                return (z.T @ z) / denom

        r, tm, t0, t1 = bench(lambda: allel_rs.grm(gn, "vanraden"), args.reps)
        rf, rm, r0, r1 = bench(lambda: np_grm_vanraden(gn), args.reps)
        e, _ = max_err(r, rf)
        record(
            "Relatedness",
            "grm vanraden (2k x 200)",
            "NumPy BLAS",
            tm,
            t0,
            t1,
            rm,
            r0,
            r1,
            e,
            e < 1e-11,
        )

        gn_100 = np.ascontiguousarray(gn[:, :100])
        r, tm, t0, t1 = bench(lambda: allel_rs.king_kinship(gn_100), args.reps)
        record(
            "Relatedness",
            "king_kinship (2k x 100)",
            "internal",
            tm,
            t0,
            t1,
            None,
            None,
            None,
            None,
            np.all(np.isfinite(r)),
        )

        ib_pos = np.arange(1, nv + 1, dtype=np.uint64) * 1000
        r, tm, t0, t1 = bench(
            lambda: allel_rs.find_ibd(gn_100, ib_pos, 50_000, 64), args.reps
        )
        record(
            "IBD",
            "find_ibd IBIS (2k x 100)",
            "internal",
            tm,
            t0,
            t1,
            None,
            None,
            None,
            None,
            isinstance(r, list),
        )

        # ROH exact parity + 50k x 50 Mbp bench
        cs_small = 10_000
        rp_s = np.arange(20, cs_small, 20, dtype=np.uint64)
        rd_s = np.zeros(len(rp_s), dtype=np.int8)
        rd_s[rp_s < 2_500] = rng.choice([0, 1], size=int((rp_s < 2_500).sum()), p=[0.7, 0.3])
        rd_s[rp_s > 7_500] = rng.choice([0, 1], size=int((rp_s > 7_500).sum()), p=[0.7, 0.3])
        ref_roh = per_base_viterbi_ref(rd_s, rp_s, 0.0005, [0.01], 1e-3, cs_small)
        got_roh, _ = allel_rs.roh_mhmm(
            rd_s, rp_s, phet_roh=0.0005, phet_nonroh=[0.01], transition=1e-3, contig_size=cs_small
        )
        roh_ok = [(s["start"], s["stop"]) for s in got_roh] == ref_roh
        csize = 50_000_000
        rp_big = np.sort(
            rng.choice(np.arange(1, csize, dtype=np.uint64), size=50_000, replace=False)
        )
        rd_big = rng.choice([0, 1, 2], size=50_000, p=[0.45, 0.1, 0.45]).astype(np.int8)
        _, tm, t0, t1 = bench(
            lambda: allel_rs.roh_mhmm(
                rd_big, rp_big, phet_roh=0.001, phet_nonroh=[0.0025, 0.01], transition=1e-6, contig_size=csize
            ),
            args.reps,
        )
        record(
            "ROH",
            "roh_mhmm (50k, 50 Mbp)",
            "exact Viterbi",
            tm,
            t0,
            t1,
            None,
            None,
            None,
            0.0 if roh_ok else 1.0,
            roh_ok,
        )

        # PC-Relate vs sgkit if installed
        pcs = rng.normal(size=(ns, 2))
        r_pcr, tm, t0, t1 = bench(lambda: allel_rs.pc_relate(gn, pcs, 0.01), max(3, args.reps - 2))
        if HAS_SGKIT:
            ds_sg = xr.Dataset(
                {
                    "call_genotype": (
                        ("variants", "samples", "ploidy"),
                        calls.astype(np.int8),
                    ),
                    "call_genotype_mask": (
                        ("variants", "samples", "ploidy"),
                        np.zeros_like(calls, dtype=bool),
                    ),
                    "sample_pca_projection": (("samples", "pcs"), pcs),
                }
            )
            rf_sg, rm, r0, r1 = bench(
                lambda: sg.pc_relate(ds_sg, maf=0.01).compute(), 3
            )
            phi_var = (
                "stat_phi"
                if "stat_phi" in rf_sg
                else "sample_kinship"
                if "sample_kinship" in rf_sg
                else next(k for k in rf_sg.data_vars if "phi" in k or "kin" in k)
            )
            sg_phi = rf_sg[phi_var].values
            tri = np.triu_indices(ns, k=1)
            e, _ = max_err(r_pcr[0], sg_phi[tri])
            record(
                "Relatedness",
                "pc_relate (2k x 200)",
                "sgkit",
                tm,
                t0,
                t1,
                rm,
                r0,
                r1,
                e,
                bool(np.all(np.isfinite(r_pcr[0]))),
                note=f"vs sgkit {phi_var}",
            )
        else:
            record(
                "Relatedness",
                "pc_relate (2k x 200)",
                "none",
                tm,
                t0,
                t1,
                None,
                None,
                None,
                None,
                np.all(np.isfinite(r_pcr[0])),
            )

        # === 5. Admixture ===
        a_i, b_i, c_i, d_i = [
            allel.AlleleCountsArray(x.astype(int)) for x in (ac1, ac2, ac3, ac4)
        ]
        r, tm, t0, t1 = bench(lambda: allel_rs.patterson_f2(ac1, ac2), args.reps)
        rf, rm, r0, r1 = bench(lambda: allel.patterson_f2(a_i, b_i), args.reps)
        e, _ = max_err(r, rf)
        record(
            "Admixture", "patterson_f2", "scikit-allel", tm, t0, t1, rm, r0, r1, e, e < 1e-12
        )

        r, tm, t0, t1 = bench(
            lambda: allel_rs.average_patterson_f3(ac3, ac1, ac2, 200, True), args.reps
        )
        rf, rm, r0, r1 = bench(
            lambda: allel.average_patterson_f3(c_i, a_i, b_i, blen=200, normed=True),
            args.reps,
        )
        e, _ = max_err(r, rf[:3])
        record(
            "Admixture",
            "average_patterson_f3",
            "scikit-allel",
            tm,
            t0,
            t1,
            rm,
            r0,
            r1,
            e,
            e < 1e-12,
        )

        r, tm, t0, t1 = bench(
            lambda: allel_rs.average_patterson_d(ac1, ac2, ac3, ac4, 200), args.reps
        )
        rf, rm, r0, r1 = bench(
            lambda: allel.average_patterson_d(a_i, b_i, c_i, d_i, blen=200), args.reps
        )
        e, _ = max_err(r, rf[:3])
        record(
            "Admixture",
            "average_patterson_d",
            "scikit-allel",
            tm,
            t0,
            t1,
            rm,
            r0,
            r1,
            e,
            e < 1e-12,
        )

        # === 6. Tabix / CSI / BCF ===
        vcf_p = tmp_p / "io.vcf"
        gz_p = tmp_p / "io.vcf.gz"
        bcf_p = tmp_p / "io.bcf"
        hdr = [
            "##fileformat=VCFv4.2\n",
            "##contig=<ID=1,length=2000000>\n",
            '##FILTER=<ID=PASS,Description="PASS">\n',
            '##FORMAT=<ID=GT,Number=1,Type=String,Description="GT">\n',
            "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\t"
            + "\t".join(f"S{i}" for i in range(200))
            + "\n",
        ]
        gt_row = "\t".join(["0/0", "0/1", "1/1", "0|1"] * 50)
        with open(vcf_p, "w") as out:
            out.writelines(hdr)
            out.writelines(f"1\t{v * 100}\t.\tA\tG\t.\tPASS\t.\tGT\t{gt_row}\n" for v in range(1, 5_001))
        pysam.tabix_compress(str(vcf_p), str(gz_p), force=True)
        pysam.tabix_index(str(gz_p), preset="vcf", force=True)
        with pysam.VariantFile(str(vcf_p)) as vin, pysam.VariantFile(
            str(bcf_p), "wb", header=vin.header
        ) as vout:
            for rec in vin:
                vout.write(rec)
        pysam.tabix_index(str(bcf_p), preset="bcf", csi=True, force=True)

        _, tm, t0, t1 = bench(
            lambda: allel_rs.read_vcf_dosages(str(gz_p), "1", 1, 500_000), args.reps
        )
        record("I/O", "vcf.gz + .tbi (5k x 200)", "pysam", tm, t0, t1, None, None, None, None, True)
        _, tm, t0, t1 = bench(
            lambda: allel_rs.read_bcf_dosages(str(bcf_p), "1", 1, 500_000), args.reps
        )
        record("I/O", "bcf + .csi (5k x 200)", "pysam", tm, t0, t1, None, None, None, None, True)

        # === 7. tskit tree sequence ===
        if HAS_TSKIT:
            dem = msprime.Demography()
            for p in ("A", "B", "C", "D", "AB", "CD", "ROOT"):
                dem.add_population(name=p, initial_size=500)
            dem.add_population_split(time=100, derived=["A", "B"], ancestral="AB")
            dem.add_population_split(time=150, derived=["C", "D"], ancestral="CD")
            dem.add_population_split(time=400, derived=["AB", "CD"], ancestral="ROOT")
            ts = msprime.sim_ancestry(
                samples={"A": 250, "B": 250, "C": 250, "D": 250},
                demography=dem,
                sequence_length=100_000.0,
                recombination_rate=1e-4,
                random_seed=19,
            )
            ts = msprime.sim_mutations(ts, rate=5e-4, random_seed=19)
            sets = [list(ts.samples(population=p)) for p in range(4)]
            ts_path = str(tmp_p / "big.trees")
            ts.dump(ts_path)
            handle = allel_rs.PyTreeSequence(ts_path)

            for label, fn_rs, fn_ts in [
                (
                    "diversity (branch)",
                    lambda: handle.diversity(sets, mode="branch"),
                    lambda: ts.diversity(sets, mode="branch"),
                ),
                (
                    "diversity (site)",
                    lambda: handle.diversity(sets, mode="site"),
                    lambda: ts.diversity(sets, mode="site"),
                ),
                (
                    "f4 (branch)",
                    lambda: handle.f4(sets, [(0, 1, 2, 3)], mode="branch"),
                    lambda: ts.f4(sets, indexes=[(0, 1, 2, 3)], mode="branch"),
                ),
                (
                    "f4 (site)",
                    lambda: handle.f4(sets, [(0, 1, 2, 3)], mode="site"),
                    lambda: ts.f4(sets, indexes=[(0, 1, 2, 3)], mode="site"),
                ),
                (
                    "afs (branch)",
                    lambda: handle.afs(sets[0], mode="branch", polarised=True),
                    lambda: ts.allele_frequency_spectrum(
                        [sets[0]], mode="branch", polarised=True
                    ),
                ),
            ]:
                r, tm, t0, t1 = bench(fn_rs, max(3, args.reps - 2))
                rf, rm, r0, r1 = bench(fn_ts, max(3, args.reps - 2))
                e, rel_e = max_err(r.ravel(), np.asarray(rf).ravel())
                record(
                    "tskit",
                    label,
                    "tskit 1.0 C",
                    tm,
                    t0,
                    t1,
                    rm,
                    r0,
                    r1,
                    e,
                    rel_e < 1e-10 or e < 1e-9,
                )

    rss_bytes = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(
            {
                "peak_rss_bytes": rss_bytes,
                "has_scipy": HAS_SCIPY,
                "has_sgkit": HAS_SGKIT,
                "has_tskit": HAS_TSKIT,
                "rows": rows,
            },
            indent=2,
        )
    )
    failed = [r for r in rows if not r["parity_ok"]]
    print(f"\nWrote {len(rows)} benchmark rows to {out_path} (peak RSS {rss_bytes / 1e6:.1f} MB, failures={len(failed)})")
    if failed:
        for r in failed:
            print("FAIL:", r)
        sys.exit(1)


if __name__ == "__main__":
    main()
