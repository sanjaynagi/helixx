"""Measure peak RSS in fresh macOS processes. Warm both stores first."""

import re
import subprocess
from statistics import median


def run(name, end):
    p = subprocess.run(
        [
            "/usr/bin/time",
            "-l",
            "target/release/examples/scan",
            f"bench-data/{name}.vcz",
            "scan",
            "4",
            str(end),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert len(p.stdout.splitlines()) == end // 100000
    assert f"genotype_chunks: {end // 250}," in p.stderr
    assert "peak_batch: 4," in p.stderr
    assert len({line.split("accessible:")[1] for line in p.stdout.splitlines()}) == 1
    return int(re.search(r"(\d+)\s+maximum resident set size", p.stderr)[1])


sizes = {"dense": 100000, "million-single": 1000000}
rss = {name: [] for name in sizes}
for i in range(6):
    for name, end in sizes.items():
        sample = run(name, end)
        if i:
            rss[name].append(sample)
for name, values in rss.items():
    print(name, values, "median bytes", median(values))
print("RSS change", median(rss["million-single"]) / median(rss["dense"]) - 1)
