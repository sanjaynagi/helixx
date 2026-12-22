"""Independent chunked baseline for the two generated fixtures."""

import sys
from statistics import median
from time import perf_counter

import allel
import numpy as np
import zarr


def statistics(g, split, max_allele):
    ac = [
        allel.GenotypeArray(g[:, group]).count_alleles(max_allele=max_allele)
        for group in (slice(None, split), slice(split, None))
    ]
    a, b = map(allel.mean_pairwise_difference, ac)
    d = allel.mean_pairwise_difference_between(*ac)
    num = d - (a + b) / 2
    return np.array(
        [
            np.nansum(a),
            np.nansum(b),
            np.nansum(d),
            np.nansum(num),
            d[np.isfinite(num)].sum(),
        ]
    )


def scan(path):
    root = zarr.open_group(path, mode="r")
    samples = root["sample_id"][:]
    cid = list(root["contig_id"][:]).index("1")
    passed = list(root["filter_id"][:]).index("PASS")
    gt, chrom, pos, filters, alleles = (
        root[k]
        for k in (
            "call_genotype",
            "variant_contig",
            "variant_position",
            "variant_filter",
            "variant_allele",
        )
    )
    if len(set(samples)) != len(samples):
        raise ValueError("duplicate samples")
    split = len(samples) // 2
    last = 0
    sums = np.zeros(5)
    for i in range(0, gt.shape[0], gt.chunks[0]):
        block = slice(i, i + gt.chunks[0])
        p = pos[block]
        keep = (chrom[block] == cid) & (p >= 1) & (p <= 100000) & filters[block, passed]
        if not keep.any():
            continue
        selected = p[keep]
        if selected[0] <= last or np.any(np.diff(selected) <= 0):
            raise ValueError("unordered sites")
        last = selected[-1]
        names = alleles[block]
        if names.shape[1] == 2:
            if not np.all(names == ["A", "C"]):
                raise ValueError("unexpected dense fixture alleles")
        elif not np.all(np.isin(names, ["A", "C", "G", "T", ""])):
            raise ValueError("unsupported allele")
        g = gt[block]
        if not keep.all():
            g = g[keep]
        sums += statistics(g, split, names.shape[1] - 1)
    sums[:3] /= 100000
    return sums


if __name__ == "__main__":
    result = scan(sys.argv[1])
    print("pi_a pi_b dxy numerator denominator", result.tolist(), flush=True)
    times = []
    for _ in range(5):
        start = perf_counter()
        scan(sys.argv[1])
        times.append(perf_counter() - start)
    print("seconds", times, "median", median(times))
