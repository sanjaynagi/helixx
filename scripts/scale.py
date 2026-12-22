"""Repeat the dense fixture ten times with shifted coordinates for the RSS test."""

import shutil
from pathlib import Path

import numpy as np
import zarr

source = Path("bench-data/dense.vcz")
target = source.with_name("million-single.vcz")
shutil.copytree(source, target, ignore=shutil.ignore_patterns(".zmetadata"))
root = zarr.open_group(target, mode="r+", use_consolidated=False)
for name, arr in root.arrays():
    if not name.startswith(("call_", "variant_")):
        continue
    n = arr.shape[0]
    assert n == 100000 and arr.chunks[0] == 1000
    arr.resize((10 * n, *arr.shape[1:]))
    if name == "variant_position":
        arr[:] = np.arange(1, 10 * n + 1, dtype=arr.dtype)
        continue
    for f in (source / name).iterdir():
        if f.name.startswith("."):
            continue
        row, sep, tail = f.name.partition(".")
        for i in range(1, 10):
            shutil.copyfile(f, target / name / (str(int(row) + 100 * i) + sep + tail))
root["contig_length"][0] = 1000000
index = root["region_index"]
attrs = dict(index.attrs)
codec = index.compressors
del root["region_index"]
index = root.create_array(
    "region_index",
    shape=(1000, 6),
    chunks=(1000, 6),
    dtype=index.dtype,
    compressors=codec,
    attributes=attrs,
    fill_value=None,
)
k = np.arange(1000)
index[:] = np.column_stack(
    (k, k * 0, k * 1000 + 1, (k + 1) * 1000, (k + 1) * 1000, k * 0 + 1000)
)
zarr.consolidate_metadata(target)
