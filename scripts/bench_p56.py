"""Before/after benchmark harness for Phase 5 and Phase 6 performance optimisations."""

import shutil
import sys
import tempfile
import time
from pathlib import Path

import allel
import msprime
import numpy as np
import pysam

dylib = Path("target/release/liballel_rs.dylib")
so_src = dylib if dylib.exists() else Path("target/release/liballel_rs.so")
assert so_src.exists(), f"missing compiled extension {so_src}"


def bench(label: str, fn, reps: int = 5) -> float:
    fn()
    times = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t0) * 1000.0)
    med = float(np.median(times))
    print(f"  {label:32s}: {med:7.3f} ms  (min {min(times):.3f}, max {max(times):.3f})")
    return med


with tempfile.TemporaryDirectory() as tmp:
    tmp_p = Path(tmp)
    shutil.copyfile(so_src, tmp_p / "allel_rs.so")
    sys.path.insert(0, tmp)
    import allel_rs

    rng = np.random.default_rng(42)
    print("=== Phase 5 benchmarks ===")

    # 1. pc_relate: 200 samples x 5,000 variants, 4 PCs
    nv, ns, npcs = 5_000, 200, 4
    dos = rng.choice([0, 1, 2, -1], size=(nv, ns), p=[0.44, 0.35, 0.19, 0.02]).astype(
        np.int8
    )
    pcs = rng.normal(size=(ns, npcs))
    bench("pc_relate (5k x 200, 4 PCs)", lambda: allel_rs.pc_relate(dos, pcs, 0.01))

    # 2. roh_mhmm: 50,000 SNPs across 50 Mbp contig
    csize = 50_000_000
    rpos = np.sort(
        rng.choice(np.arange(1, csize, dtype=np.uint64), size=50_000, replace=False)
    )
    rdos = rng.choice([0, 1, 2], size=50_000, p=[0.45, 0.10, 0.45]).astype(np.int8)
    rdos[(rpos > 10_000_000) & (rpos < 18_000_000)] = rng.choice(
        [0, 1],
        size=int(((rpos > 10_000_000) & (rpos < 18_000_000)).sum()),
        p=[0.999, 0.001],
    )
    bench(
        "roh_mhmm (50k SNPs, 50 Mbp)",
        lambda: allel_rs.roh_mhmm(
            rdos,
            rpos,
            phet_roh=0.001,
            phet_nonroh=[0.0025, 0.01],
            transition=1e-6,
            contig_size=csize,
        ),
    )

    # 3. all_pairs_fst: 16 populations x 10,000 variants
    pops = [
        np.column_stack(
            (c := rng.integers(0, 41, size=10_000, dtype=np.uint64), 40 - c)
        )
        for _ in range(16)
    ]
    bench("all_pairs_fst (16 pops x 10k)", lambda: allel_rs.all_pairs_fst(pops))

    # 4. windowed_weir_cockerham_fst: 10k variants x 100 samples
    calls = rng.integers(0, 2, size=(10_000, 100, 2), dtype=np.int8)
    wpos = np.arange(1, 10_001, dtype=np.uint64) * 100
    subpops = [list(range(50)), list(range(50, 100))]
    t_rs = bench(
        "win_wc_fst rs (10k x 100)",
        lambda: allel_rs.windowed_weir_cockerham_fst(
            calls, subpops, 1, wpos, 1, 1_000_000, 100_000
        ),
    )
    t_py = bench(
        "win_wc_fst py (10k x 100)",
        lambda: allel.windowed_weir_cockerham_fst(
            wpos.astype(int),
            allel.GenotypeArray(calls),
            subpops,
            size=100_000,
            start=1,
            stop=1_000_000,
            max_allele=1,
        ),
    )
    print(f"    -> speedup vs scikit-allel: {t_py / t_rs:.2f}x")

    # 5. BGZF BCF read: 10,000 variants x 200 samples
    vcf_p = tmp_p / "b.vcf"
    bcf_p = tmp_p / "b.bcf"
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
        out.writelines(
            f"1\t{v * 100}\t.\tA\tG\t.\tPASS\t.\tGT\t{gt_row}\n"
            for v in range(1, 10_001)
        )
    with (
        pysam.VariantFile(str(vcf_p)) as vin,
        pysam.VariantFile(str(bcf_p), "wb", header=vin.header) as vout,
    ):
        for rec in vin:
            vout.write(rec)
    bench(
        "read_bcf_dosages (10k x 200)",
        lambda: allel_rs.read_bcf_dosages(str(bcf_p), "1", 1, 1_000_000),
    )

    print("\n=== Phase 6 benchmarks (2,000 samples, ~1.5M edges, 100k sites) ===")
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
    print(
        f"  samples={ts.num_samples}, nodes={ts.num_nodes}, edges={ts.num_edges}, sites={ts.num_sites}, muts={ts.num_mutations}"
    )

    has_handle = hasattr(allel_rs, "PyTreeSequence")
    if has_handle:
        handle = allel_rs.PyTreeSequence(ts_path)

    for label, fn_rs, fn_inmem, fn_ts in [
        (
            "diversity (branch)",
            lambda: allel_rs.tskit_diversity(ts_path, sets, mode="branch"),
            (lambda: handle.diversity(sets, mode="branch")) if has_handle else None,
            lambda: ts.diversity(sets, mode="branch"),
        ),
        (
            "diversity (site)",
            lambda: allel_rs.tskit_diversity(ts_path, sets, mode="site"),
            (lambda: handle.diversity(sets, mode="site")) if has_handle else None,
            lambda: ts.diversity(sets, mode="site"),
        ),
        (
            "f4 (branch)",
            lambda: allel_rs.tskit_f4(ts_path, sets, [(0, 1, 2, 3)], mode="branch"),
            (lambda: handle.f4(sets, [(0, 1, 2, 3)], mode="branch"))
            if has_handle
            else None,
            lambda: ts.f4(sets, indexes=[(0, 1, 2, 3)], mode="branch"),
        ),
        (
            "f4 (site)",
            lambda: allel_rs.tskit_f4(ts_path, sets, [(0, 1, 2, 3)], mode="site"),
            (lambda: handle.f4(sets, [(0, 1, 2, 3)], mode="site"))
            if has_handle
            else None,
            lambda: ts.f4(sets, indexes=[(0, 1, 2, 3)], mode="site"),
        ),
        (
            "afs (branch)",
            lambda: allel_rs.tskit_afs(ts_path, sets[0], mode="branch"),
            (lambda: handle.afs(sets[0], mode="branch")) if has_handle else None,
            lambda: ts.allele_frequency_spectrum([sets[0]], mode="branch"),
        ),
    ]:
        mr = bench(f"rs load+run {label}", fn_rs, reps=3)
        mi = bench(f"rs in-mem   {label}", fn_inmem, reps=5) if fn_inmem else None
        mt = bench(f"tskit C     {label}", fn_ts, reps=5)
        if mi is not None:
            print(
                f"    -> in-mem speedup vs tskit: {mt / mi:.2f}x | incl. load: {mt / mr:.2f}x"
            )
        else:
            print(f"    -> incl. load vs tskit: {mt / mr:.2f}x")
