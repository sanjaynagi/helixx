"""Run from the project root after building the release example."""

import re
import subprocess
import sys
from statistics import median
from time import perf_counter

import numpy as np
import zarr
from numcodecs import blosc
from reference import scan, statistics

workers = int(sys.argv[1]) if len(sys.argv) > 1 else 4
zarr.config.set({"async.concurrency": workers, "threading.max_workers": workers})
blosc.set_nthreads(1)

path = "bench-data/dense.vcz"


def rust(mode):
    run = subprocess.run(
        ["target/release/examples/scan", path, mode, str(workers)],
        check=True,
        capture_output=True,
        text=True,
    )
    elapsed = int(re.search(r"total_ns=(\d+)", run.stderr)[1]) / 1e9
    if mode == "scan":
        parts = re.search(
            r"pi: \[(.*?), (.*?)\], dxy: (.*?), numerator: (.*?), denominator: (.*?) }",
            run.stdout,
        )
        np.testing.assert_allclose(
            list(map(float, parts.groups())), expected, rtol=1e-12, atol=1e-12
        )
    return elapsed


expected = scan(path)
rust("scan")
rust("decode")
times = {"python": [], "scan": [], "decode": []}
for i in range(5):
    start = perf_counter()
    scan(path)
    times["python"].append(perf_counter() - start)
    for mode in ["scan", "decode"] if i % 2 else ["decode", "scan"]:
        times[mode].append(rust(mode))
for mode, values in times.items():
    print(mode, "seconds", values, "median", median(values))
print("speedup", median(times["python"]) / median(times["scan"]))
print("throughput relative to decode", median(times["decode"]) / median(times["scan"]))
calls = zarr.open_group(path, mode="r")["call_genotype"][:]
memory = []
for i in range(6):
    start = perf_counter()
    result = sum(
        statistics(calls[i : i + 1000], 500, 1) for i in range(0, len(calls), 1000)
    )
    result[:3] /= len(calls)
    elapsed = perf_counter() - start
    np.testing.assert_allclose(result, expected, rtol=1e-12, atol=1e-12)
    if i:
        memory.append(elapsed)
print("python in-memory", memory, "median", median(memory))
