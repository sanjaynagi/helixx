"""Benchmark the local F1529C subset. Only timings and aggregate dimensions are printed."""

import csv
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from time import perf_counter_ns

import allel
import numpy as np
import pysam
import zarr
from numcodecs import blosc

start, end, width = 2406079, 2448462, 10000
folder = Path(sys.argv[1])
with np.load(folder / "f1529c_origins_haplotypes.npz") as f:
    h = allel.HaplotypeArray(np.ascontiguousarray(f["alleles"].T))
    positions = f["positions"]
    subset = f["subset"]
with (folder / "f1529c_haplotype_background.csv").open() as f:
    country = np.array([r["country"] for r in csv.DictReader(f)])[subset]
groups = [np.flatnonzero(country == c) for c in ("Ghana", "Burkina Faso")]
assert h.shape == (6810, 454) and list(map(len, groups)) == [113, 111]
assert h.min() == 0 and h.max() == 1 and np.all(np.diff(positions) > 0)
assert positions[0] == start and positions[-1] == end


def convert(tmp):
    # Preserve order, allele codes and POS. The archive has no REF/ALT bases.
    vcf = tmp / "panel.vcf"
    names = [
        ("a" if c == "Ghana" else "b" if c == "Burkina Faso" else "x") + str(i)
        for i, c in enumerate(country)
    ]
    with vcf.open("w") as out:
        print(
            """##fileformat=VCFv4.3
##contig=<ID=1,length=2448462>
##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">""",
            file=out,
        )
        print(
            "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT",
            *names,
            sep="\t",
            file=out,
        )
        for p, row in zip(positions, np.asarray(h), strict=True):
            print(
                "1", p, ".", "A", "C", ".", "PASS", ".", "GT", *row, sep="\t", file=out
            )
    gz = pysam.tabix_index(str(vcf), preset="vcf")
    path = tmp / "panel.vcz"
    subprocess.run(
        [
            "vcf2zarr",
            "convert",
            "--zarr-format",
            "2",
            "-Q",
            "-l",
            "512",
            "-w",
            "128",
            gz,
            path,
        ],
        check=True,
    )
    root = zarr.open_group(path, mode="r")
    np.testing.assert_array_equal(root["call_genotype"][:, :, 0], h)
    np.testing.assert_array_equal(root["variant_position"][:], positions)
    return path


def compute(calls, pos, indices):
    a, b = [calls.count_alleles(max_allele=1, subpop=g) for g in indices]
    pi_a, pi_b = map(allel.mean_pairwise_difference, (a, b))
    d = allel.mean_pairwise_difference_between(a, b)
    num = d - (pi_a + pi_b) / 2
    result = []
    for lo in range(start, end + 1, width):
        hi = min(end + 1, lo + width)
        i, j = np.searchsorted(pos, [lo, hi])
        n = num[i:j].sum()
        den = d[i:j].sum()
        result.append(
            [
                j - i,
                pi_a[i:j].sum() / (hi - lo),
                pi_b[i:j].sum() / (hi - lo),
                den / (hi - lo),
                n,
                den,
                n / den if den else np.nan,
            ]
        )
    return np.array(result)


def scan(path):
    root = zarr.open_group(path, mode="r")
    ids = root["sample_id"][:]
    indices = [np.flatnonzero([s.startswith(c) for s in ids]) for c in ("a", "b")]
    cid = list(root["contig_id"][:]).index("1")
    passed = list(root["filter_id"][:]).index("PASS")
    p = root["variant_position"][:]
    filt = root["variant_filter"][:]
    keep = (
        (root["variant_contig"][:] == cid)
        & (p >= start)
        & (p <= end)
        & filt[:, passed]
        & (filt.sum(axis=1) == 1)
    )
    assert keep.all() and np.all(np.diff(p) > 0)
    assert np.all(root["variant_allele"][:] == ["A", "C"])
    return compute(allel.HaplotypeArray(root["call_genotype"][:, :, 0]), p, indices)


reference = compute(h, positions, groups)


def measure(fn):
    times = []
    for i in range(11):
        t = perf_counter_ns()
        result = fn()
        elapsed = perf_counter_ns() - t
        np.testing.assert_allclose(result, reference, rtol=1e-12, atol=1e-12)
        if i:
            times.append(elapsed)
    return times


def report(name, rust, python):
    print(
        name,
        "ms min/median/max",
        *[
            np.round(np.percentile(t, [0, 50, 100]) / 1e6, 4).tolist()
            for t in (rust, python)
        ],
        "speedup",
        round(np.median(python) / np.median(rust), 3),
    )


blosc.set_nthreads(1)
with tempfile.TemporaryDirectory() as tmp:
    path = convert(Path(tmp))
    for workers in (1, 4):
        zarr.config.set(
            {"async.concurrency": workers, "threading.max_workers": workers}
        )
        output = subprocess.check_output(
            ["target/release/examples/panel", path, str(workers)], text=True
        ).splitlines()
        result = np.array(
            [list(map(float, line.split())) for line in output[: len(reference)]]
        )
        np.testing.assert_allclose(result, reference, rtol=1e-12, atol=1e-12)
        report(f"VCZ {workers}", json.loads(output[5]), measure(lambda: scan(path)))
        if workers == 1:
            report(
                "resident",
                json.loads(output[6]),
                measure(lambda: compute(h, positions, groups)),
            )
