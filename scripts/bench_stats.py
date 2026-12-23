"""Benchmark post-0.1 helixx statistics vs scikit-allel 1.3.13 (and NumPy SVD for PCA)."""

import csv
import subprocess
import sys
import tempfile
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import allel
import numpy as np


def bench(fn, reps=9):
    out = fn()  # warmup
    times = []
    for _ in range(reps):
        t = perf_counter_ns()
        out = fn()
        times.append((perf_counter_ns() - t) / 1e6)
    times.sort()
    return out, (times[0], median(times), times[-1])


def parse_rust(text):
    res = {}
    for line in text.splitlines():
        parts = line.split()
        res[parts[0]] = tuple(map(float, parts[1:]))
    return res


def row(label, rust_t, py_t):
    speedup = py_t[1] / rust_t[1]
    print(
        f"| {label:32} | {rust_t[1]:8.3f} ({rust_t[0]:.3f}–{rust_t[2]:.3f}) "
        f"| {py_t[1]:8.3f} ({py_t[0]:.3f}–{py_t[2]:.3f}) | **{speedup:6.2f}×** |"
    )


def run_synthetic(tmp: Path):
    rng = np.random.default_rng(2026)
    nv, ns = 2000, 200
    # 3 subpopulations with mild allele-freq differentiation
    freqs = rng.uniform(0.05, 0.95, size=(nv, 3))
    g = np.empty((nv, ns, 2), dtype="i1")
    for k, (lo, hi) in enumerate([(0, 70), (70, 140), (140, 200)]):
        p = freqs[:, k : k + 1]
        g[:, lo:hi, 0] = rng.random((nv, hi - lo)) < p
        g[:, lo:hi, 1] = rng.random((nv, hi - lo)) < p
    ga = allel.GenotypeArray(g)
    gn_all = ga.to_n_alt().astype("i1")
    ac_all = ga.count_alleles(max_allele=1).astype("<u8")
    ac1 = ga.count_alleles(max_allele=1, subpop=range(70)).astype("<u8")
    ac2 = ga.count_alleles(max_allele=1, subpop=range(70, 140)).astype("<u8")
    ac3 = ga.count_alleles(max_allele=1, subpop=range(140, 200)).astype("<u8")
    pos = np.cumsum(rng.integers(50, 500, size=nv), dtype="<u8")
    ld_v = 200
    gn_ld = gn_all[:ld_v].copy()
    gn_ld_miss = gn_ld.copy()
    gn_ld_miss[rng.random(gn_ld_miss.shape) < 0.05] = -1
    gn_pca = gn_all.astype("<f8")
    # Ensure polymorphic for Patterson scaler
    mono = gn_pca.std(axis=1) == 0
    gn_pca[mono, 0] = 1.0

    (tmp / "syn_g.bin").write_bytes(g.tobytes())
    (tmp / "syn_gn_all.bin").write_bytes(gn_all.tobytes())
    (tmp / "syn_gn_ld.bin").write_bytes(gn_ld.tobytes())
    (tmp / "syn_gn_ld_miss.bin").write_bytes(gn_ld_miss.tobytes())
    (tmp / "syn_gn_pca.bin").write_bytes(gn_pca.tobytes())
    (tmp / "syn_pos.bin").write_bytes(pos.tobytes())
    (tmp / "syn_ac_all.bin").write_bytes(ac_all.tobytes())
    (tmp / "syn_ac1.bin").write_bytes(ac1.tobytes())
    (tmp / "syn_ac2.bin").write_bytes(ac2.tobytes())
    (tmp / "syn_ac3.bin").write_bytes(ac3.tobytes())

    rust_out = parse_rust(
        subprocess.check_output(
            ["target/release/examples/bench_stats", str(tmp), "synthetic"], text=True
        )
    )
    read_f = lambda n: np.fromfile(tmp / n, dtype="<f8")

    print("\n## Synthetic diploid cohort (2,000 variants × 200 samples, 3 pops)\n")
    print("| Workload | helixx ms (min–max) | scikit-allel ms (min–max) | Speedup |")
    print("| --- | ---: | ---: | ---: |")

    ac_i = allel.AlleleCountsArray(ac_all.astype(int))
    ac1_i = allel.AlleleCountsArray(ac1.astype(int))
    ac2_i = allel.AlleleCountsArray(ac2.astype(int))
    ac3_i = allel.AlleleCountsArray(ac3.astype(int))
    pos_i = pos.astype(int)
    subpops = [list(range(70)), list(range(70, 140)), list(range(140, 200))]

    sf_py, t_sf = bench(lambda: allel.sfs_folded(ac_i, n=ns * 2), reps=29)
    np.testing.assert_allclose(read_f("out_syn_sfs.bin"), sf_py, rtol=1e-12, atol=1e-12)
    row("sfs_folded", rust_out["syn_sfs_folded"], t_sf)

    wt_py, t_wt = bench(
        lambda: allel.watterson_theta(pos_i, ac_i, start=1, stop=int(pos_i[-1])),
        reps=29,
    )
    np.testing.assert_allclose(
        read_f("out_syn_wt.bin"), [wt_py], rtol=1e-12, atol=1e-12
    )
    row("watterson_theta", rust_out["syn_watterson_theta"], t_wt)

    td_py, t_td = bench(
        lambda: allel.moving_tajima_d(ac_i, size=100, step=10, min_sites=3), reps=19
    )
    np.testing.assert_allclose(
        read_f("out_syn_td.bin"), td_py, rtol=1e-12, atol=1e-12, equal_nan=True
    )
    row("windowed_tajima_d (100/10)", rust_out["syn_moving_tajima_d"], t_td)

    ho_py, t_ho = bench(lambda: allel.heterozygosity_observed(ga), reps=19)
    np.testing.assert_allclose(
        read_f("out_syn_ho.bin"), ho_py, rtol=1e-12, atol=1e-12, equal_nan=True
    )
    row("observed_heterozygosity", rust_out["syn_observed_het"], t_ho)

    (wc_a, _, _), t_wc = bench(
        lambda: allel.weir_cockerham_fst(ga, subpops, max_allele=1), reps=9
    )
    np.testing.assert_allclose(
        read_f("out_syn_wc_a.bin"), wc_a.ravel(), rtol=1e-12, atol=1e-12, equal_nan=True
    )
    row("weir_cockerham_fst (3 pops)", rust_out["syn_weir_cockerham_fst"], t_wc)

    pbs_py, t_pbs = bench(
        lambda: allel.pbs(
            ac1_i, ac2_i, ac3_i, window_size=50, window_step=10, normed=True
        ),
        reps=19,
    )
    np.testing.assert_allclose(
        read_f("out_syn_pbs.bin"), pbs_py, rtol=1e-12, atol=1e-12, equal_nan=True
    )
    row("pbs (50/10, normed)", rust_out["syn_pbs"], t_pbs)

    def py_garud_g():
        res = []
        for s in range(0, nv - 100 + 1, 20):
            _, cnt = np.unique(gn_all[s : s + 100].T, axis=0, return_counts=True)
            f = np.sort(cnt / ns)[::-1]
            g1 = float(np.sum(f**2))
            g12 = float(np.sum(f[:2]) ** 2 + np.sum(f[2:] ** 2))
            g123 = float(np.sum(f[:3]) ** 2 + np.sum(f[3:] ** 2))
            res.append([g1, g12, g123, (g1 - f[0] ** 2) / g1])
        return np.array(res)

    gg_py, t_gg = bench(py_garud_g, reps=9)
    np.testing.assert_allclose(
        read_f("out_syn_garud_g.bin"), gg_py.ravel(), rtol=1e-12, atol=1e-12
    )
    row("windowed_garud_g (100/20, numpy)", rust_out["syn_moving_garud_g"], t_gg)

    ldr_py, t_ldr = bench(lambda: allel.rogers_huff_r(gn_ld), reps=9)
    np.testing.assert_allclose(
        read_f("out_syn_ld_r.bin"), ldr_py, rtol=1e-6, atol=1e-6, equal_nan=True
    )
    row("rogers_huff_r (200×200)", rust_out["syn_rogers_huff_r"], t_ldr)

    ldm_py, t_ldm = bench(lambda: allel.rogers_huff_r(gn_ld_miss), reps=9)
    np.testing.assert_allclose(
        read_f("out_syn_ld_miss.bin"), ldm_py, rtol=1e-6, atol=1e-6, equal_nan=True
    )
    row("rogers_huff_r (5% missing)", rust_out["syn_rogers_huff_r_miss"], t_ldm)

    def np_pca():
        mean = gn_pca.mean(axis=1, keepdims=True)
        p = mean / 2.0
        x = ((gn_pca - mean) / np.sqrt(p * (1.0 - p))).T
        _, s, _ = np.linalg.svd(x, full_matrices=False)
        ev = s**2 / x.shape[0]
        return (ev / ev.sum())[:10]

    evr_py, t_pca = bench(np_pca, reps=5)
    np.testing.assert_allclose(
        read_f("out_syn_pca_evr.bin"), evr_py, rtol=1e-10, atol=1e-10
    )
    # Randomized SVD with flat noise tail (PC3..10 ~ 0.005) matches population PCs tightly
    np.testing.assert_allclose(
        read_f("out_syn_rpca_evr.bin")[:2], evr_py[:2], rtol=1e-5, atol=1e-5
    )
    np.testing.assert_allclose(read_f("out_syn_rpca_evr.bin"), evr_py, atol=1e-3)
    row("pca exact (2000×200, numpy svd)", rust_out["syn_pca_exact"], t_pca)
    row("pca rand (2000×200, numpy svd)", rust_out["syn_pca_randomized"], t_pca)


def run_ag3(tmp: Path, folder: Path):
    with np.load(folder / "f1529c_origins_haplotypes.npz") as f:
        h = np.ascontiguousarray(f["alleles"].T, dtype="i1")
        positions = f["positions"].astype("<u8")
        subset = f["subset"]
    with (folder / "f1529c_haplotype_background.csv").open() as f:
        country = np.array([r["country"] for r in csv.DictReader(f)])[subset]
    gh = np.flatnonzero(country == "Ghana")
    bf = np.flatnonzero(country == "Burkina Faso")
    ha = allel.HaplotypeArray(h)
    ac = ha.count_alleles(max_allele=1).astype("<u8")
    # First 1,000 variants for XP-EHH (GH vs BF)
    xp_v = 1000
    xp_h1 = np.ascontiguousarray(h[:xp_v, gh], dtype="i1")
    xp_h2 = np.ascontiguousarray(h[:xp_v, bf], dtype="i1")
    xp_pos = positions[:xp_v]

    (tmp / "ag3_h.bin").write_bytes(h.tobytes())
    (tmp / "ag3_ac.bin").write_bytes(ac.tobytes())
    (tmp / "ag3_xp_h1.bin").write_bytes(xp_h1.tobytes())
    (tmp / "ag3_xp_h2.bin").write_bytes(xp_h2.tobytes())
    (tmp / "ag3_xp_pos.bin").write_bytes(xp_pos.tobytes())

    rust_out = parse_rust(
        subprocess.check_output(
            ["target/release/examples/bench_stats", str(tmp), "ag3"], text=True
        )
    )
    read_f = lambda n: np.fromfile(tmp / n, dtype="<f8")

    print(
        "\n## Real Bouaké Ag3 haplotypes (6,810 variants × 454 haplotypes, GH=113, BF=111)\n"
    )
    print("| Workload | helixx ms (min–max) | scikit-allel ms (min–max) | Speedup |")
    print("| --- | ---: | ---: | ---: |")

    mgh_py, t_mgh = bench(lambda: allel.moving_garud_h(ha, size=100, step=10), reps=9)
    np.testing.assert_allclose(
        read_f("out_ag3_garud_h.bin"),
        np.column_stack(mgh_py).ravel(),
        rtol=1e-12,
        atol=1e-12,
    )
    row("windowed_garud_h (100/10)", rust_out["ag3_moving_garud_h"], t_mgh)

    ac_i = allel.AlleleCountsArray(ac.astype(int))
    td_py, t_td = bench(
        lambda: allel.moving_tajima_d(ac_i, size=100, step=10, min_sites=3), reps=19
    )
    np.testing.assert_allclose(
        read_f("out_ag3_tajima_d.bin"), td_py, rtol=1e-12, atol=1e-12, equal_nan=True
    )
    row("windowed_tajima_d (100/10)", rust_out["ag3_moving_tajima_d"], t_td)

    ehh_py, t_ehh = bench(lambda: allel.ehh_decay(ha[:500], truncate=False), reps=19)
    np.testing.assert_allclose(
        read_f("out_ag3_ehh.bin"), ehh_py, rtol=1e-12, atol=1e-12
    )
    row("ehh_decay (500×454)", rust_out["ag3_ehh_decay_500"], t_ehh)

    xp_py, t_xp = bench(
        lambda: allel.xpehh(
            xp_h1, xp_h2, xp_pos.astype(int), include_edges=True, use_threads=True
        ),
        reps=5,
    )
    np.testing.assert_allclose(
        read_f("out_ag3_xpehh.bin"), xp_py, rtol=1e-12, atol=1e-12, equal_nan=True
    )
    row("xpehh (1000 vars, GH vs BF)", rust_out["ag3_xpehh"], t_xp)


with tempfile.TemporaryDirectory() as tmpdir:
    tmp = Path(tmpdir)
    run_synthetic(tmp)
    if len(sys.argv) > 1:
        run_ag3(tmp, Path(sys.argv[1]))
