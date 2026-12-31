"""Colab / US-region benchmark separating I/O vs compute: `malariagen_data` (`ag3`) vs `helixx`.

Run on a US Google Colab VM (co-located with GCS `us-multi-region` where `gs://vo_agam_release` lives):

    # Cell 1 (install deps & build helixx with cloud support):
    !pip install -q malariagen_data scikit-allel numpy zarr maturin
    !curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y
    !git clone https://github.com/sanjaynagi/helixx.git
    %cd helixx
    !export PATH="$HOME/.cargo/bin:$PATH" && maturin develop --release --features python,cloud

    # Cell 2 (run benchmark):
    !python scripts/bench_colab_ag3.py --region 3L:1-5000000 --sample-sets AG1000G-BF-A

What this script isolates:
1. **Pure Compute** (in-memory NumPy arrays, zero network):
   - `observed_heterozygosity` (`helixx` vs `scikit-allel`)
   - `weir_cockerham_fst` (`helixx` vs `scikit-allel`)
   - `windowed_tajima_d` (`helixx` vs `scikit-allel`)
   - `rogers_huff_r` (`helixx` vs `scikit-allel`)
2. **Pure I/O vs End-to-End** (remote GCS -> in-memory arrays / summary stats):
   - `malariagen_data` `ag3.snp_calls(...).compute()` / `ag3.sample_cohort_allele_counts(...)`
   - Optional: if `--vcz-uri` is provided (e.g. a `.vcz` copy on GCS or local disk), also times
     `helixx.read_vcz_dosages` and `helixx.qc_scan` directly against `ag3` to separate
     `helixx`'s cloud Range-coalescing reader from `malariagen_data`'s `gcsfs` + `dask` loader.
"""

from __future__ import annotations

import argparse
import os
import statistics
import time
import urllib.request
from collections.abc import Callable
from typing import TypeVar

import numpy as np

T = TypeVar("T")


def detect_gce_zone() -> str:
    """Best-effort detection of Google Colab / GCE zone to confirm US proximity to GCS."""
    try:
        req = urllib.request.Request(
            "http://metadata.google.internal/computeMetadata/v1/instance/zone",
            headers={"Metadata-Flavor": "Google"},
        )
        with urllib.request.urlopen(req, timeout=1.0) as resp:
            return resp.read().decode().strip().split("/")[-1]
    except OSError:
        return "unknown (not GCE / metadata blocked)"


def bench(fn: Callable[[], T], repeats: int = 3, warmup: int = 0) -> tuple[float, T]:
    """Return `(median_ms, last_result)` across `repeats` runs."""
    out = None
    for _ in range(warmup):
        out = fn()
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        out = fn()
        times.append((time.perf_counter() - t0) * 1e3)
    return statistics.median(times), out  # type: ignore[return-value]


def fmt_row(label: str, ref_ms: float, hx_ms: float, extra: str = "") -> str:
    ratio = ref_ms / hx_ms if hx_ms > 0 else float("inf")
    return f"| {label:<30} | {ref_ms:>9.1f} | {hx_ms:>9.1f} | {ratio:>8.1f}x | {extra} |"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Benchmark malariagen_data vs helixx (I/O vs compute).")
    p.add_argument("--region", default="3L:1-5000000", help="Genomic region, e.g. 3L:1-5000000")
    p.add_argument("--sample-sets", default="AG1000G-BF-A", help="Comma-separated ag3 sample sets")
    p.add_argument("--max-sites", type=int, default=100_000, help="Cap sites for in-memory compute benchmarks")
    p.add_argument("--ld-sites", type=int, default=500, help="Cap sites for O(n^2) rogers_huff_r")
    p.add_argument("--repeats", type=int, default=3, help="Timing repeats per compute benchmark")
    p.add_argument(
        "--vcz-uri",
        default=None,
        help="Optional local path or gs:///https:// URI to a Zarr/VCZ store for helixx direct I/O timing",
    )
    p.add_argument(
        "--window-size",
        type=int,
        default=20_000,
        help="Window width in bp for helixx.scan_windows / Tajima's D",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    import allel
    import helixx
    import malariagen_data

    contig, span = args.region.split(":")
    start_s, end_s = span.replace(",", "").split("-")
    start, end = int(start_s), int(end_s)
    sample_sets = [s.strip() for s in args.sample_sets.split(",") if s.strip()]

    print(f"VM zone:        {detect_gce_zone()}")
    print(f"Region:         {contig}:{start:,}-{end:,}")
    print(f"Sample sets:    {sample_sets}")
    print(f"scikit-allel:   {allel.__version__}")
    print(f"malariagen:     {getattr(malariagen_data, '__version__', 'unknown')}")
    print(f"CPU count:      {os.cpu_count()}")
    print()

    # ------------------------------------------------------------------
    # 1. Pure I/O: malariagen_data (GCS -> in-memory NumPy arrays)
    # ------------------------------------------------------------------
    ag3 = malariagen_data.Ag3()

    t0 = time.perf_counter()
    ds = ag3.snp_calls(region=f"{contig}:{start}-{end}", sample_sets=sample_sets)
    meta_ms = (time.perf_counter() - t0) * 1e3

    t0 = time.perf_counter()
    gt_np = np.asarray(ds["call_genotype"].values, dtype=np.int8)
    _ = np.asarray(ds["variant_position"].values, dtype=np.uint64)
    io_ag3_ms = (time.perf_counter() - t0) * 1e3

    n_sites, n_samples, ploidy = gt_np.shape
    raw_bytes = gt_np.nbytes
    print(
        f"[I/O] malariagen_data snp_calls: meta={meta_ms:.1f} ms, "
        f"materialize={io_ag3_ms:.1f} ms | shape=({n_sites:,}, {n_samples:,}, {ploidy}) "
        f"({raw_bytes / 1e6:.1f} MB, {raw_bytes / 1e6 / (io_ag3_ms / 1e3):.1f} MB/s)"
    )

    # Optional: compare direct helixx cloud/local VCZ I/O when --vcz-uri is provided.
    io_hx_load_ms = None
    io_hx_qc_ms = None
    if args.vcz_uri:
        t0 = time.perf_counter()
        _samples, _pos, _dos = helixx.read_vcz_dosages(args.vcz_uri, contig, start, end)
        io_hx_load_ms = (time.perf_counter() - t0) * 1e3
        t0 = time.perf_counter()
        _qc = helixx.qc_scan(args.vcz_uri, contig, start, end)
        io_hx_qc_ms = (time.perf_counter() - t0) * 1e3
        print(
            f"[I/O] helixx ({args.vcz_uri}): "
            f"load_dosages={io_hx_load_ms:.1f} ms, qc_scan={io_hx_qc_ms:.1f} ms"
        )
    print()

    # ------------------------------------------------------------------
    # 2. Pure Compute (exact same in-memory arrays, zero network)
    # ------------------------------------------------------------------
    m = min(n_sites, args.max_sites)
    gt = np.ascontiguousarray(gt_np[:m])
    ga = allel.GenotypeArray(gt)
    gn = np.ascontiguousarray(ga.to_n_alt().astype(np.int8))
    ac = np.ascontiguousarray(ga.count_alleles(max_allele=3)[:, :2].astype(np.uint64))
    ac_int = ac.astype(np.int64)

    half = n_samples // 2
    subpops = [list(range(half)), list(range(half, n_samples))]

    rows = []

    het_ref, _ = bench(lambda: allel.heterozygosity_observed(ga), args.repeats, warmup=1)
    het_hx, _ = bench(lambda: helixx.observed_heterozygosity(gt), args.repeats, warmup=1)
    rows.append(fmt_row("observed_heterozygosity", het_ref, het_hx, f"{m:,}x{n_samples}"))

    fst_ref, _ = bench(
        lambda: allel.weir_cockerham_fst(ga, subpops, max_allele=1), args.repeats, warmup=1
    )
    fst_hx, _ = bench(
        lambda: helixx.weir_cockerham_fst(gt, subpops, 1), args.repeats, warmup=1
    )
    rows.append(fmt_row("weir_cockerham_fst", fst_ref, fst_hx, f"{m:,}x{n_samples}, 2 pops"))

    td_ref, _ = bench(
        lambda: allel.moving_tajima_d(ac_int, size=500, step=500, min_sites=10),
        args.repeats,
        warmup=1,
    )
    td_hx, _ = bench(
        lambda: helixx.windowed_tajima_d(ac, 500, 500, min_sites=10),
        args.repeats,
        warmup=1,
    )
    rows.append(fmt_row("windowed_tajima_d", td_ref, td_hx, f"{m:,} sites, win=500"))

    ld_m = min(m, args.ld_sites)
    gn_ld = np.ascontiguousarray(gn[:ld_m])
    ld_ref, _ = bench(lambda: allel.rogers_huff_r(gn_ld), args.repeats, warmup=1)
    ld_hx, _ = bench(lambda: helixx.rogers_huff_r(gn_ld), args.repeats, warmup=1)
    rows.append(fmt_row("rogers_huff_r", ld_ref, ld_hx, f"{ld_m}x{n_samples}"))

    print("### Pure Compute (in-memory, zero network)")
    print("| Operation                      | allel (ms) | helixx (ms) | Speedup  | Shape |")
    print("| ------------------------------ | ---------: | ----------: | -------: | ----- |")
    for r in rows:
        print(r)
    print()

    # ------------------------------------------------------------------
    # 3. I/O vs Compute share summary
    # ------------------------------------------------------------------
    scaled_het_ref = het_ref * (n_sites / m)
    scaled_het_hx = het_hx * (n_sites / m)
    scaled_fst_ref = fst_ref * (n_sites / m)
    scaled_fst_hx = fst_hx * (n_sites / m)

    print("### Estimated End-to-End Share (using measured ag3 I/O)")
    print("| Pipeline (full region)         | I/O (ms) | Compute (ms) | Total (ms) | Network/IO % |")
    print("| ------------------------------ | -------: | -----------: | ---------: | -----------: |")
    for name, comp in [
        ("ag3 I/O + allel obs_het", scaled_het_ref),
        ("ag3 I/O + helixx obs_het", scaled_het_hx),
        ("ag3 I/O + allel wc_fst", scaled_fst_ref),
        ("ag3 I/O + helixx wc_fst", scaled_fst_hx),
    ]:
        total = io_ag3_ms + comp
        pct = 100.0 * io_ag3_ms / total if total > 0 else 0.0
        print(f"| {name:<30} | {io_ag3_ms:>8.1f} | {comp:>12.1f} | {total:>10.1f} | {pct:>11.1f}% |")

    if io_hx_qc_ms is not None and io_hx_load_ms is not None:
        print()
        print("### Direct I/O Comparison (ag3 gcsfs/dask vs helixx cloud VCZ)")
        print(f"- `malariagen_data` materialize: **{io_ag3_ms:.1f} ms**")
        print(f"- `helixx.read_vcz_dosages`:         **{io_hx_load_ms:.1f} ms** ({io_ag3_ms / io_hx_load_ms:.2f}x)")
        print(f"- `helixx.qc_scan` (streaming):  **{io_hx_qc_ms:.1f} ms** ({io_ag3_ms / io_hx_qc_ms:.2f}x)")


if __name__ == "__main__":
    main()
