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


def _array_data(x: Any) -> tuple[Any, bool]:
    """Return ``(underlying_array, is_dask)`` for NumPy, Dask, ``xarray``, and ``scikit-allel``."""
    if isinstance(x, da.Array):
        return x, True
    mod = type(x).__module__
    if mod.startswith("xarray."):
        data = x.data
        return data, isinstance(data, da.Array)
    if mod.startswith("allel."):
        vals = getattr(x, "values", None)
        if isinstance(vals, da.Array):
            return vals, True
    return x, False


def _as_variant_chunked(x: da.Array) -> da.Array:
    """Rechunk along non-variant axes so each block holds all samples/alleles."""
    if x.ndim == 1:
        return x
    chunks = (x.chunks[0], *tuple(-1 for _ in range(x.ndim - 1)))
    if any(len(c) > 1 for c in x.chunks[1:]):
        return x.rechunk(chunks)
    return x


def _map_genotype_stat(fn: Any, g: Any) -> Any:
    data, is_dask = _array_data(g)
    if not is_dask:
        return fn(data)
    gc = _as_variant_chunked(data)
    return da.map_blocks(
        lambda blk: fn(np.ascontiguousarray(blk, dtype=np.int8)),
        gc,
        drop_axis=(1, 2),
        dtype=np.float64,
        chunks=(gc.chunks[0],),
    )


def observed_heterozygosity(g: Any) -> Any:
    """Per-variant observed heterozygosity on a NumPy, Dask, xarray, or scikit-allel array."""
    return _map_genotype_stat(_hx.observed_heterozygosity, g)


def inbreeding_coefficient(g: Any) -> Any:
    """Per-variant inbreeding coefficient (F) on a NumPy, Dask, xarray, or scikit-allel array."""
    return _map_genotype_stat(_hx.inbreeding_coefficient, g)


def weir_cockerham_fst(
    g: Any,
    subpops: Sequence[Sequence[int]],
    max_allele: int,
) -> tuple[Any, Any, Any]:
    """Per-variant Weir-Cockerham (a, b, c) components on NumPy or Dask genotypes."""
    data, is_dask = _array_data(g)
    if not is_dask:
        return _hx.weir_cockerham_fst(data, subpops, max_allele)
    subpops_tuple = tuple(tuple(int(i) for i in sp) for sp in subpops)
    gc = _as_variant_chunked(data)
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
    data, is_dask = _array_data(ac)
    if not is_dask:
        return _hx.sfs_folded(data, n=n)
    ac_c = _as_variant_chunked(data)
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
    data, is_dask = _array_data(dosages)
    if not is_dask:
        return _hx.gwas_linear(data, y, covars=covars)
    dc = _as_variant_chunked(data)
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
    data, is_dask = _array_data(dosages)
    if not is_dask:
        return _hx.gwas_logistic(data, y, covars=covars, always_firth=always_firth)
    dc = _as_variant_chunked(data)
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
