"""End-to-end validation & initial benchmark of Phase 6 (pure-Rust tskit loader & stats)
against tskit 1.0.4 using msprime-simulated coalescent tree sequences with demography,
recombination, recurrent mutations, and multiallelic sites.
"""

import shutil
import sys
import tempfile
import time
from pathlib import Path

import msprime
import numpy as np
import tskit

dylib = Path("target/release/liballel_rs.dylib")
so_src = dylib if dylib.exists() else Path("target/release/liballel_rs.so")
assert so_src.exists(), f"missing compiled extension {so_src}"


def make_demography_ts(
    n_per_pop: int, seq_len: float, seed: int
) -> tuple[tskit.TreeSequence, list[list[int]]]:
    dem = msprime.Demography()
    dem.add_population(name="A", initial_size=500)
    dem.add_population(name="B", initial_size=500)
    dem.add_population(name="C", initial_size=500)
    dem.add_population(name="D", initial_size=500)
    dem.add_population(name="AB", initial_size=500)
    dem.add_population(name="CD", initial_size=500)
    dem.add_population(name="ROOT", initial_size=500)
    dem.add_population_split(time=100, derived=["A", "B"], ancestral="AB")
    dem.add_population_split(time=150, derived=["C", "D"], ancestral="CD")
    dem.add_population_split(time=400, derived=["AB", "CD"], ancestral="ROOT")
    ts = msprime.sim_ancestry(
        samples={"A": n_per_pop, "B": n_per_pop, "C": n_per_pop, "D": n_per_pop},
        demography=dem,
        sequence_length=seq_len,
        recombination_rate=1e-4,
        random_seed=seed,
    )
    ts = msprime.sim_mutations(ts, rate=5e-4, random_seed=seed)
    sets = [list(ts.samples(population=p)) for p in range(4)]
    return ts, sets


with tempfile.TemporaryDirectory() as tmp:
    tmp_p = Path(tmp)
    shutil.copyfile(so_src, tmp_p / "allel_rs.so")
    sys.path.insert(0, tmp)
    import allel_rs

    # 1. Exact parity check across 4 populations, recurrent/multiallelic mutations, windows, branch & site modes
    ts, sets = make_demography_ts(n_per_pop=10, seq_len=5_000.0, seed=7)
    tree_path = str(tmp_p / "parity.trees")
    ts.dump(tree_path)

    info = allel_rs.tskit_info(tree_path)
    assert info["sequence_length"] == ts.sequence_length
    assert info["num_nodes"] == ts.num_nodes
    assert info["num_edges"] == ts.num_edges
    assert info["num_sites"] == ts.num_sites
    assert info["num_mutations"] == ts.num_mutations
    assert info["num_samples"] == ts.num_samples
    assert info["samples"] == list(ts.samples())

    wins = [0.0, 1000.0, 2500.0, 4000.0, 5000.0]
    for mode in ("branch", "site"):
        for w in (None, wins):
            got_div = allel_rs.tskit_diversity(tree_path, sets, mode=mode, windows=w)
            ref_div = ts.diversity(sets, mode=mode, windows=w)
            ref_div = np.atleast_2d(ref_div)
            np.testing.assert_allclose(
                got_div, ref_div, rtol=1e-11, atol=1e-12, err_msg=f"div {mode} {w}"
            )

            idx2 = [(0, 1), (0, 2), (2, 3), (1, 3)]
            got_dx = allel_rs.tskit_divergence(
                tree_path, sets, idx2, mode=mode, windows=w
            )
            ref_dx = np.atleast_2d(
                ts.divergence(sets, indexes=idx2, mode=mode, windows=w)
            )
            np.testing.assert_allclose(
                got_dx, ref_dx, rtol=1e-11, atol=1e-12, err_msg=f"divx {mode} {w}"
            )

            got_fst = allel_rs.tskit_fst(tree_path, sets, idx2, mode=mode, windows=w)
            ref_fst = np.atleast_2d(ts.Fst(sets, indexes=idx2, mode=mode, windows=w))
            np.testing.assert_allclose(
                got_fst,
                ref_fst,
                rtol=1e-11,
                atol=1e-12,
                equal_nan=True,
                err_msg=f"fst {mode} {w}",
            )

            got_seg = allel_rs.tskit_segregating_sites(
                tree_path, sets, mode=mode, windows=w
            )
            ref_seg = np.atleast_2d(ts.segregating_sites(sets, mode=mode, windows=w))
            np.testing.assert_allclose(
                got_seg, ref_seg, rtol=1e-11, atol=1e-12, err_msg=f"seg {mode} {w}"
            )

            got_td = allel_rs.tskit_tajimas_d(tree_path, sets, mode=mode, windows=w)
            ref_td = np.atleast_2d(ts.Tajimas_D(sets, mode=mode, windows=w))
            np.testing.assert_allclose(
                got_td,
                ref_td,
                rtol=1e-10,
                atol=1e-12,
                equal_nan=True,
                err_msg=f"td {mode} {w}",
            )

            got_f2 = allel_rs.tskit_f2(tree_path, sets, idx2, mode=mode, windows=w)
            ref_f2 = np.atleast_2d(ts.f2(sets, indexes=idx2, mode=mode, windows=w))
            np.testing.assert_allclose(
                got_f2, ref_f2, rtol=1e-10, atol=1e-12, err_msg=f"f2 {mode} {w}"
            )

            idx3 = [(0, 1, 2), (2, 0, 3)]
            got_f3 = allel_rs.tskit_f3(tree_path, sets, idx3, mode=mode, windows=w)
            ref_f3 = np.atleast_2d(ts.f3(sets, indexes=idx3, mode=mode, windows=w))
            np.testing.assert_allclose(
                got_f3, ref_f3, rtol=1e-10, atol=1e-12, err_msg=f"f3 {mode} {w}"
            )

            idx4 = [(0, 1, 2, 3), (0, 2, 1, 3)]
            got_f4 = allel_rs.tskit_f4(tree_path, sets, idx4, mode=mode, windows=w)
            ref_f4 = np.atleast_2d(ts.f4(sets, indexes=idx4, mode=mode, windows=w))
            np.testing.assert_allclose(
                got_f4, ref_f4, rtol=1e-10, atol=1e-12, err_msg=f"f4 {mode} {w}"
            )

        for pol in (True, False):
            got_afs = allel_rs.tskit_afs(
                tree_path, sets[0], mode=mode, polarised=pol, span_normalise=True
            )
            ref_afs = ts.allele_frequency_spectrum(
                [sets[0]], mode=mode, polarised=pol, span_normalise=True
            )
            np.testing.assert_allclose(
                got_afs,
                ref_afs,
                rtol=1e-11,
                atol=1e-12,
                err_msg=f"afs {mode} pol={pol}",
            )

    print(
        f"PASS: tskit exact parity across branch & site modes "
        f"(nodes={ts.num_nodes}, edges={ts.num_edges}, sites={ts.num_sites}, muts={ts.num_mutations})"
    )

    # 2. Materialized dosages parity vs tskit.genotype_matrix() on biallelic sites
    pos_rs, g_rs = allel_rs.tskit_load_dosages(tree_path, diploid=False)
    G_ref = ts.genotype_matrix()
    keep = []
    for i, var in enumerate(ts.variants()):
        if len(var.alleles) == 2:
            keep.append(i)
    assert g_rs.shape == (len(keep), ts.num_samples), (
        f"{g_rs.shape} vs {(len(keep), ts.num_samples)}"
    )
    np.testing.assert_array_equal(g_rs, G_ref[keep])
    print(
        f"PASS: tskit_load_dosages haploid exact match ({g_rs.shape[0]} biallelic sites)"
    )

    # 3. Benchmark on larger tree sequence (500 diploids = 1,000 samples, 100 kb)
    ts_big, sets_big = make_demography_ts(n_per_pop=250, seq_len=100_000.0, seed=19)
    big_path = str(tmp_p / "big.trees")
    ts_big.dump(big_path)
    print(
        f"Benchmark ts: samples={ts_big.num_samples}, nodes={ts_big.num_nodes}, "
        f"edges={ts_big.num_edges}, sites={ts_big.num_sites}, muts={ts_big.num_mutations}"
    )

    for label, fn_rs, fn_ts in [
        (
            "diversity (branch)",
            lambda: allel_rs.tskit_diversity(big_path, sets_big, mode="branch"),
            lambda: ts_big.diversity(sets_big, mode="branch"),
        ),
        (
            "diversity (site)",
            lambda: allel_rs.tskit_diversity(big_path, sets_big, mode="site"),
            lambda: ts_big.diversity(sets_big, mode="site"),
        ),
        (
            "f4 (branch)",
            lambda: allel_rs.tskit_f4(
                big_path, sets_big, [(0, 1, 2, 3)], mode="branch"
            ),
            lambda: ts_big.f4(sets_big, indexes=[(0, 1, 2, 3)], mode="branch"),
        ),
        (
            "f4 (site)",
            lambda: allel_rs.tskit_f4(big_path, sets_big, [(0, 1, 2, 3)], mode="site"),
            lambda: ts_big.f4(sets_big, indexes=[(0, 1, 2, 3)], mode="site"),
        ),
        (
            "afs (branch)",
            lambda: allel_rs.tskit_afs(big_path, sets_big[0], mode="branch"),
            lambda: ts_big.allele_frequency_spectrum([sets_big[0]], mode="branch"),
        ),
    ]:
        # Warm-up
        fn_rs()
        fn_ts()
        t_rs = []
        t_ts = []
        for _ in range(5):
            t0 = time.perf_counter()
            fn_rs()
            t_rs.append((time.perf_counter() - t0) * 1000)
            t0 = time.perf_counter()
            fn_ts()
            t_ts.append((time.perf_counter() - t0) * 1000)
        mr = float(np.median(t_rs))
        mt = float(np.median(t_ts))
        print(
            f"  {label:22s}: allel-rs {mr:6.2f} ms (incl. file load) | tskit {mt:6.2f} ms (in-mem) | {mt / mr:.2f}x"
        )
