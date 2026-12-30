"""Opt-in Dask wrappers for helixx.

These helpers let scikit-allel / sgkit / malariagen_data users pass lazy
``dask.array.Array`` objects (including ``allel.GenotypeDaskArray``) directly
to chunk-parallel helixx kernels without calling ``.compute()`` up front.

Core ``helixx.*`` functions remain strictly eager and zero-copy on NumPy arrays.
For local or cloud VCF Zarr stores, ``helixx``'s native streaming reader is
usually faster and uses less memory than Dask scheduling.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

import helixx as _hx

try:
    import dask.array as da
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "helixx.dask requires dask. Install it with: pip install 'dask[array]'"
    ) from exc


def _unwrap_dask(x: Any) -> da.Array | None:
    """Return the underlying Dask array for ``da.Array`` or ``scikit-allel`` Dask wrappers."""
    if isinstance(x, da.Array):
        return x
    if type(x).__module__.startswith("allel."):
        vals = getattr(x, "values", None)
        if isinstance(vals, da.Array):
            return vals
    return None


def _is_dask(x: Any) -> bool:
    return _unwrap_dask(x) is not None


def _as_variant_chunked(x: Any) -> da.Array:
    """Rechunk along non-variant axes so each block holds all samples/alleles."""
    arr = _unwrap_dask(x)
    assert arr is not None
    if arr.ndim == 1:
        return arr
    chunks = (arr.chunks[0], *tuple(-1 for _ in range(arr.ndim - 1)))
    if any(len(c) > 1 for c in arr.chunks[1:]):
        return arr.rechunk(chunks)
    return arr


def observed_heterozygosity(g: Any) -> Any:
    """Per-variant observed heterozygosity on a NumPy or Dask genotype array."""
    if not _is_dask(g):
        return _hx.observed_heterozygosity(g)
    gc = _as_variant_chunked(g)
    return da.map_blocks(
        lambda blk: _hx.observed_heterozygosity(np.ascontiguousarray(blk, dtype=np.int8)),
        gc,
        drop_axis=(1, 2),
        dtype=np.float64,
        chunks=(gc.chunks[0],),
    )


def inbreeding_coefficient(g: Any) -> Any:
    """Per-variant inbreeding coefficient (F) on a NumPy or Dask genotype array."""
    if not _is_dask(g):
        return _hx.inbreeding_coefficient(g)
    gc = _as_variant_chunked(g)
    return da.map_blocks(
        lambda blk: _hx.inbreeding_coefficient(np.ascontiguousarray(blk, dtype=np.int8)),
        gc,
        drop_axis=(1, 2),
        dtype=np.float64,
        chunks=(gc.chunks[0],),
    )


def weir_cockerham_fst(
    g: Any,
    subpops: Sequence[Sequence[int]],
    max_allele: int,
) -> tuple[Any, Any, Any]:
    """Per-variant Weir-Cockerham (a, b, c) components on NumPy or Dask genotypes."""
    if not _is_dask(g):
        return _hx.weir_cockerham_fst(g, subpops, max_allele)
    subpops_tuple = tuple(tuple(int(i) for i in sp) for sp in subpops)
    gc = _as_variant_chunked(g)
    stacked = da.map_blocks(
        lambda blk: np.stack(
            _hx.weir_cockerham_fst(
                np.ascontiguousarray(blk, dtype=np.int8), subpops_tuple, max_allele
            ),
            axis=0,
        ),
        gc,
        dtype=np.float64,
        new_axis=(0, 2),
        drop_axis=(1, 2),
        chunks=((3,), gc.chunks[0], (max_allele + 1,)),
    )
    return stacked[0], stacked[1], stacked[2]


def sfs_folded(ac: Any, n: int | None = None) -> Any:
    """Folded site frequency spectrum on NumPy or Dask allele counts (variants, 2)."""
    if not _is_dask(ac):
        return _hx.sfs_folded(ac, n=n)
    ac_c = _as_variant_chunked(ac)
    if n is None:
        raise ValueError("n (total chromosome count) must be specified for lazy Dask sfs_folded")
    n_bins = n // 2 + 1
    parts = da.map_blocks(
        lambda blk: _hx.sfs_folded(np.ascontiguousarray(blk, dtype=np.uint64), n=n)[
            np.newaxis, :
        ],
        ac_c,
        dtype=np.uint64,
        chunks=((1,) * len(ac_c.chunks[0]), (n_bins,)),
    )
    return parts.sum(axis=0)


def gwas_linear(
    dosages: Any,
    y: np.ndarray,
    covars: np.ndarray | None = None,
) -> dict[str, Any]:
    """Chunk-parallel linear GWAS on NumPy or Dask dosages (variants, samples)."""
    if not _is_dask(dosages):
        return _hx.gwas_linear(dosages, y, covars=covars)
    dc = _as_variant_chunked(dosages)
    if dc.ndim != 2:
        raise ValueError("dosages must have shape (n_variants, n_samples)")
    y_arr = np.ascontiguousarray(y, dtype=np.float64)
    if y_arr.ndim != 2:
        raise ValueError("y must have shape (n_samples, n_traits)")
    n_samples, n_traits = y_arr.shape
    cov_arr = None if covars is None else np.ascontiguousarray(covars, dtype=np.float64)
    # Reuse the eager Rust path for exact covariate-rank / df_complete validation.
    df_complete = _hx.gwas_linear(
        np.empty((0, n_samples), dtype=np.int8), y_arr, covars=cov_arr
    )["df_complete"]
    width = 4 * n_traits + 2

    def _run_block(blk: np.ndarray) -> np.ndarray:
        res = _hx.gwas_linear(np.ascontiguousarray(blk, dtype=np.int8), y_arr, covars=cov_arr)
        beta = np.asarray(res["beta"], dtype=np.float64)
        se = np.asarray(res["se"], dtype=np.float64)
        t_stat = np.asarray(res["t_stat"], dtype=np.float64)
        p_val = np.asarray(res["p_value"], dtype=np.float64)
        n_called = np.asarray(res["n_called"], dtype=np.float64)[:, np.newaxis]
        af = np.asarray(res["af"], dtype=np.float64)[:, np.newaxis]
        return np.concatenate([beta, se, t_stat, p_val, n_called, af], axis=1)

    stacked = da.map_blocks(
        _run_block,
        dc,
        dtype=np.float64,
        chunks=(dc.chunks[0], (width,)),
    )
    return {
        "df_complete": df_complete,
        "beta": stacked[:, :n_traits],
        "se": stacked[:, n_traits : 2 * n_traits],
        "t_stat": stacked[:, 2 * n_traits : 3 * n_traits],
        "p_value": stacked[:, 3 * n_traits : 4 * n_traits],
        "n_called": stacked[:, 4 * n_traits].astype(np.uint64),
        "af": stacked[:, 4 * n_traits + 1],
    }


def gwas_logistic(
    dosages: Any,
    y: np.ndarray,
    covars: np.ndarray | None = None,
    always_firth: bool = False,
) -> dict[str, Any]:
    """Chunk-parallel logistic/Firth GWAS on NumPy or Dask dosages (variants, samples)."""
    if not _is_dask(dosages):
        return _hx.gwas_logistic(dosages, y, covars=covars, always_firth=always_firth)
    dc = _as_variant_chunked(dosages)
    if dc.ndim != 2:
        raise ValueError("dosages must have shape (n_variants, n_samples)")
    y_arr = np.ascontiguousarray(y, dtype=np.float64)
    cov_arr = None if covars is None else np.ascontiguousarray(covars, dtype=np.float64)

    def _run_block(blk: np.ndarray) -> np.ndarray:
        res = _hx.gwas_logistic(
            np.ascontiguousarray(blk, dtype=np.int8),
            y_arr,
            covars=cov_arr,
            always_firth=always_firth,
        )
        return np.stack(
            [
                np.asarray(res["beta"], dtype=np.float64),
                np.asarray(res["se"], dtype=np.float64),
                np.asarray(res["z_stat"], dtype=np.float64),
                np.asarray(res["p_value"], dtype=np.float64),
                np.asarray(res["n_called"], dtype=np.float64),
                np.asarray(res["af"], dtype=np.float64),
                np.asarray(res["firth_used"], dtype=np.float64),
            ],
            axis=0,
        )

    stacked = da.map_blocks(
        _run_block,
        dc,
        dtype=np.float64,
        new_axis=0,
        drop_axis=1,
        chunks=((7,), dc.chunks[0]),
    )
    return {
        "beta": stacked[0],
        "se": stacked[1],
        "z_stat": stacked[2],
        "p_value": stacked[3],
        "n_called": stacked[4].astype(np.uint64),
        "af": stacked[5],
        "firth_used": stacked[6].astype(bool),
    }


__all__ = [
    "gwas_linear",
    "gwas_logistic",
    "inbreeding_coefficient",
    "observed_heterozygosity",
    "sfs_folded",
    "weir_cockerham_fst",
]
