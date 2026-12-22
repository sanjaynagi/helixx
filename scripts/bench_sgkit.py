"""Head-to-head benchmark: helixx vs sgkit 0.10.0 (Apple M4)."""

from __future__ import annotations

import shutil
import sys
import tempfile
import time
from pathlib import Path

import dask
import dask.array as da
import numpy as np
import sgkit
import xarray as xr
import zarr


def load_helixx(tmp_dir: Path):
    dylib = Path("target/release/libhelixx.dylib")
    so_src = dylib if dylib.exists() else Path("target/release/libhelixx.so")
    if not so_src.exists():
        raise FileNotFoundError(
            "Build Python extension first: cargo build --release --features python --lib"
        )
    shutil.copyfile(so_src, tmp_dir / "helixx.so")
    sys.path.insert(0, str(tmp_dir))
    import helixx

    return helixx


def bench(fn, reps: int = 5):
    res = fn()  # warm-up
    times = []
    for _ in range(reps):
        t0 = time.perf_counter()
        res = fn()
        times.append((time.perf_counter() - t0) * 1e3)
    times.sort()
    return res, times[len(times) // 2], times[0], times[-1]


def main() -> None:
    print(f"sgkit version: {sgkit.__version__}")
    rows = []

    def record(name, rs_med, sg_med, note=""):
        sp = sg_med / rs_med if rs_med > 0 else float("nan")
        rows.append((name, rs_med, sg_med, sp, note))
        print(
            f"{name:38s} | helixx {rs_med:8.3f} ms | sgkit {sg_med:9.3f} ms | {sp:7.1f}x | {note}",
            flush=True,
        )

    with tempfile.TemporaryDirectory() as tmp:
        helixx = load_helixx(Path(tmp))
        rng = np.random.default_rng(123)

        # --- 1. End-to-end streaming VCF Zarr (100k variants x 1,000 samples = 100M genotypes) ---
        vcz = Path("bench-data/dense.vcz")
        if vcz.exists():
            root = zarr.open_group(vcz, mode="r")
            sids = [str(s) for s in root["sample_id"][:]]
            end_pos = int(root["variant_position"][-1])
            pop1 = sids[:500]
            pop2 = sids[500:]
            cohorts = np.array([0] * 500 + [1] * 500, dtype=np.int32)
            # Load minimal fields matching helixx's window scan
            for nw in (1, 4):
                sched = "synchronous" if nw == 1 else "threads"
                with dask.config.set(scheduler=sched, num_workers=nw):
                    _, t_rs, _, _ = bench(
                        lambda nw=nw: helixx.scan_windows(
                            str(vcz),
                            "1",
                            1,
                            end_pos,
                            end_pos,
                            pop1,
                            pop2,
                            True,
                            nw,
                        ),
                        reps=3,
                    )

                    def sg_vcz():
                        ds = sgkit.load_dataset(str(vcz), consolidated=False)
                        contigs = (
                            [str(c) for c in ds["contig_id"].values]
                            if "contig_id" in ds
                            else ["1"]
                        )
                        ds = ds[
                            [
                                "call_genotype",
                                "variant_position",
                                "variant_contig",
                                "variant_allele",
                            ]
                        ]
                        ds.attrs["contigs"] = contigs
                        ds["sample_cohort"] = (["samples"], cohorts)
                        ds = sgkit.count_cohort_alleles(ds)
                        ds = sgkit.window_by_variant(ds, size=ds.sizes["variants"])
                        ds = sgkit.diversity(ds)
                        ds = sgkit.divergence(ds)
                        ds = sgkit.Fst(ds, estimator="Hudson")
                        return dask.compute(
                            ds["stat_diversity"],
                            ds["stat_divergence"],
                            ds["stat_Fst"],
                        )

                    _, t_sg, _, _ = bench(sg_vcz, reps=3)
                    record(
                        f"VCZ 100k x 1k div+dxy+Fst ({nw}t)",
                        t_rs,
                        t_sg,
                        "100M genos from disk",
                    )

        # --- 2. In-memory pop-gen & relatedness suite (2,000 variants x 200 samples) ---
        nv, ns = 2_000, 200
        calls = rng.integers(0, 2, size=(nv, ns, 2), dtype=np.int8)
        gn = calls.sum(axis=2, dtype=np.int8)
        gn_f64 = gn.astype(np.float64)
        mask = calls < 0
        pos = np.cumsum(rng.integers(10, 100, size=nv)).astype(np.uint64)
        cohorts2 = np.array([0] * 100 + [1] * 100, dtype=np.int32)
        cohorts3 = np.array([0] * 66 + [1] * 67 + [2] * 67, dtype=np.int32)
        subpops3 = [list(range(66)), list(range(66, 133)), list(range(133, 200))]

        # Build sgkit datasets (eager numpy-backed xarray + single chunk dask for fairness)
        ds2 = sgkit.create_genotype_call_dataset(
            variant_contig_names=["1"],
            variant_contig=np.zeros(nv, dtype=np.int8),
            variant_position=pos.astype(np.int64),
            variant_allele=np.tile([b"A", b"C"], (nv, 1)),
            sample_id=np.array([f"s{i}" for i in range(ns)]),
            call_genotype=calls,
        )
        ds2["call_genotype_mask"] = (["variants", "samples", "ploidy"], mask)
        ds2["call_dosage"] = (["variants", "samples"], gn.astype(np.float64))
        ds2["call_alternate_allele_count"] = (["variants", "samples"], gn_f64)
        ds2["sample_cohort"] = (["samples"], cohorts3)
        ds2_dask = ds2.chunk({"variants": 500, "samples": 200})

        # Count cohort alleles once for stats that share it
        ds2_ac = sgkit.count_cohort_alleles(ds2_dask).compute()
        ds2_ac = ds2_ac.assign(
            variant_allele_count=(
                ["variants", "alleles"],
                ds2_ac["cohort_allele_count"].values.sum(axis=1),
            )
        )
        ac_all = ds2_ac["variant_allele_count"].values.astype(np.uint64)
        ac1 = ds2_ac["cohort_allele_count"].values[:, 0, :].astype(np.uint64)
        ac2 = ds2_ac["cohort_allele_count"].values[:, 1, :].astype(np.uint64)
        ac3 = ds2_ac["cohort_allele_count"].values[:, 2, :].astype(np.uint64)

        with dask.config.set(scheduler="synchronous"):
            # Tajima's D (windowed 100, step 10)
            ds_td = sgkit.window_by_variant(ds2_ac, size=100, step=10)
            _, t_rs, _, _ = bench(lambda: helixx.moving_tajima_d(ac_all, 100, 10))
            _, t_sg, _, _ = bench(lambda: sgkit.Tajimas_D(ds_td).compute())
            record("Tajimas_D (win 100/10)", t_rs, t_sg, "in-mem")

            # Garud's H (windowed 100, step 20)
            h_mat = calls.reshape(nv, ns * 2)
            ds_gh = sgkit.window_by_variant(
                ds2_dask.assign(sample_cohort=(["samples"], np.zeros(ns, dtype=np.int32))),
                size=100,
                step=20,
            )
            _, t_rs, _, _ = bench(lambda: helixx.moving_garud_h(h_mat, 100, 20))
            _, t_sg, _, _ = bench(lambda: sgkit.Garud_H(ds_gh, cohorts=[0]).compute())
            record("Garud_H (win 100/20, 400 haps)", t_rs, t_sg, "in-mem")

            # PBS (windowed 50, step 10, 3 pops)
            ds_pbs = sgkit.window_by_variant(ds2_ac, size=50, step=10)
            _, t_rs, _, _ = bench(lambda: helixx.pbs(ac1, ac2, ac3, 50, 10, False))
            _, t_sg, _, _ = bench(
                lambda: sgkit.pbs(ds_pbs, cohorts=[(0, 1, 2)]).compute()
            )
            record("PBS (win 50/10, 3 pops)", t_rs, t_sg, "in-mem")

            # Observed heterozygosity (per variant, 3 cohorts)
            ds_oh = ds2_dask.assign(
                call_heterozygosity=(
                    ["variants", "samples"],
                    (calls[:, :, 0] != calls[:, :, 1]).astype(np.float64),
                )
            )
            _, t_rs, _, _ = bench(lambda: helixx.observed_heterozygosity(calls))
            _, t_sg, _, _ = bench(
                lambda: sgkit.observed_heterozygosity(ds_oh).compute()
            )
            record("observed_heterozygosity", t_rs, t_sg, "in-mem")

            # LD matrix (200x200 complete)
            try:
                gn_ld = np.ascontiguousarray(gn[:200])
                ds_ld = sgkit.window_by_variant(
                    ds2.isel(variants=slice(0, 200)).chunk(
                        {"variants": 200, "samples": 200}
                    ),
                    size=200,
                )
                _, t_rs, _, _ = bench(lambda: helixx.rogers_huff_r(gn_ld))
                _, t_sg, _, _ = bench(lambda: sgkit.ld_matrix(ds_ld).compute())
                record("ld_matrix (200x200)", t_rs, t_sg, "all pairs")
            except Exception as e:
                print(f"SKIP ld_matrix: {e}")

            # LD prune (200x200, size=200 -> matches sgkit window)
            try:
                _, t_rs, _, _ = bench(
                    lambda: helixx.locate_unlinked(gn_ld, 200, 200, 0.2)
                )
                _, t_sg, _, _ = bench(
                    lambda: sgkit.ld_prune(ds_ld, threshold=0.2).compute()
                )
                record("ld_prune (200x200, thr=0.2)", t_rs, t_sg, "window=200")
            except Exception as e:
                print(f"SKIP ld_prune: {e}")

            # Pairwise distance (euclidean, 2k x 200)
            try:
                gn_d = np.ascontiguousarray(gn.T)
                da_d = da.from_array(gn_d, chunks=(200, 2000))
                _, t_rs, _, _ = bench(
                    lambda: helixx.pairwise_distance(gn, "euclidean")
                )
                _, t_sg, _, _ = bench(
                    lambda: sgkit.pairwise_distance(da_d, metric="euclidean").compute()
                )
                record("pairwise_distance (euclidean)", t_rs, t_sg, "200x2000")
            except Exception as e:
                print(f"SKIP pairwise_distance: {e}")

            # GRM (VanRaden, 2k x 200)
            try:
                af = gn_f64.mean(axis=1) / 2.0
                ds_grm = ds2.copy()
                ds_grm["call_dosage"] = (["variants", "samples"], gn_f64)
                ds_grm["ancestral_frequency"] = (["variants"], af)
                ds_grm = ds_grm.chunk({"variants": 2000, "samples": 200})
                g_rs, t_rs, _, _ = bench(lambda: helixx.grm(gn, "vanraden"))
                g_sg, t_sg, _, _ = bench(
                    lambda: sgkit.genomic_relationship(
                        ds_grm,
                        estimator="VanRaden",
                        ancestral_frequency="ancestral_frequency",
                        ploidy=2,
                    ).compute()
                )
                g_err = float(
                    np.nanmax(
                        np.abs(
                            g_rs - g_sg["stat_genomic_relationship"].values
                        )
                    )
                )
                record(
                    "genomic_relationship (VanRaden)",
                    t_rs,
                    t_sg,
                    f"2k x 200, max |dg|={g_err:.1e}",
                )
            except Exception as e:
                print(f"SKIP genomic_relationship: {e}")

            # PCA (10 components, 2k x 200)
            try:
                ds_pca = ds2_dask.copy()
                _, t_rs, _, _ = bench(lambda: helixx.pca(gn_f64, 10, 2.0))
                _, t_sg, _, _ = bench(
                    lambda: sgkit.pca(
                        ds_pca, n_components=10, ploidy=2, algorithm="tsqr"
                    ).compute()
                )
                record("pca (10 PCs, tsqr)", t_rs, t_sg, "2k x 200")
            except Exception as e:
                print(f"SKIP pca: {e}")

            # PC-Relate (2k x 200, 2 PCs)
            try:
                pcs = rng.normal(size=(ns, 2)).astype(np.float64)
                pcs -= pcs.mean(axis=0, keepdims=True)
                ds_pcr = ds2_dask.assign(
                    sample_pca_projection=(["samples", "pcs"], pcs)
                )
                r_rs, t_rs, _, _ = bench(
                    lambda: helixx.pc_relate(gn, pcs, 0.01), reps=3
                )
                r_sg, t_sg, _, _ = bench(
                    lambda: sgkit.pc_relate(ds_pcr, maf=0.01).compute(), reps=3
                )
                phi_sg = r_sg["pc_relate_phi"].values
                iu = np.triu_indices(ns, k=1)
                err = float(np.nanmax(np.abs(r_rs[0] - phi_sg[iu])))
                record("pc_relate (2k x 200, 2 PCs)", t_rs, t_sg, f"max |dphi|={err:.1e}")
            except Exception as e:
                print(f"SKIP pc_relate: {e}")

            # gwas_linear (multi-trait FWL)
            try:
                cov_g = rng.normal(size=(ns, 3)).astype(np.float64)
                y_g = rng.normal(size=(ns, 2)).astype(np.float64)
                y_g[:, 0] += 0.35 * gn_f64[10]
                ds_gw = ds2_dask.assign(
                    sample_covariate=(["samples", "covariates"], cov_g),
                    sample_trait=(["samples", "traits"], y_g),
                )
                r_rs_g, t_rs, _, _ = bench(lambda: helixx.gwas_linear(gn, y_g, cov_g))
                r_sg_g, t_sg, _, _ = bench(
                    lambda: sgkit.gwas_linear_regression(
                        ds_gw,
                        dosage="call_dosage",
                        covariates="sample_covariate",
                        traits="sample_trait",
                    ).compute()
                )
                db = float(
                    np.nanmax(np.abs(r_rs_g["beta"] - r_sg_g["variant_linreg_beta"].values))
                )
                record(
                    "gwas_linear (2k x 200, 2t, 3c)",
                    t_rs,
                    t_sg,
                    f"max |db|={db:.1e}",
                )
            except Exception as e:
                print(f"SKIP gwas_linear: {e}")

            # variant_stats + HWE
            try:
                ds_gc = sgkit.count_variant_genotypes(ds2_dask).compute()
                _, t_rs, _, _ = bench(lambda: helixx.inbreeding_coefficient(calls))
                _, t_sg, _, _ = bench(lambda: sgkit.hardy_weinberg_test(ds_gc).compute())
                record("hardy_weinberg vs F_IS (2k x 200)", t_rs, t_sg, "approx op")
            except Exception as e:
                print(f"SKIP hardy_weinberg: {e}")

    print("\nSummary (median speedup, sgkit / helixx):")
    sps = [r[3] for r in rows]
    print(f"  rows={len(rows)}, min={min(sps):.1f}x, median={float(np.median(sps)):.1f}x, max={max(sps):.1f}x")


if __name__ == "__main__":
    main()
