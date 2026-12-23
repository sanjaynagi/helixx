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


def _is_dask(x: Any) -> bool:
    return isinstance(x, da.Array)


def _as_variant_chunked(x: da.Array) -> da.Array:
    """Rechunk along non-variant axes so each block holds all samples/alleles."""
    if x.ndim == 1:
        return x
    chunks = (x.chunks[0], *tuple(-1 for _ in range(x.ndim - 1)))
    if any(len(c) > 1 for c in x.chunks[1:]):
        return x.rechunk(chunks)
    return x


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
    y_arr = np.ascontiguousarray(y, dtype=np.float64)
    cov_arr = None if covars is None else np.ascontiguousarray(covars, dtype=np.float64)

    def _run_block(blk: np.ndarray) -> np.ndarray:
        res = _hx.gwas_linear(np.ascontiguousarray(blk, dtype=np.int8), y_arr, covars=cov_arr)
        beta = np.asarray(res["beta"], dtype=np.float64)
        if beta.ndim == 2:
            beta = beta[:, 0]
            se = np.asarray(res["se"], dtype=np.float64)[:, 0]
            t_stat = np.asarray(res["t_stat"], dtype=np.float64)[:, 0]
            p_val = np.asarray(res["p_value"], dtype=np.float64)[:, 0]
        else:
            se = np.asarray(res["se"], dtype=np.float64)
            t_stat = np.asarray(res["t_stat"], dtype=np.float64)
            p_val = np.asarray(res["p_value"], dtype=np.float64)
        n_called = np.asarray(res["n_called"], dtype=np.float64)
        af = np.asarray(res["af"], dtype=np.float64)
        return np.stack([beta, se, t_stat, p_val, n_called, af], axis=0)

    stacked = da.map_blocks(
        _run_block,
        dc,
        dtype=np.float64,
        new_axis=0,
        drop_axis=1,
        chunks=((6,), dc.chunks[0]),
    )
    return {
        "beta": stacked[0],
        "se": stacked[1],
        "t_stat": stacked[2],
        "p_value": stacked[3],
        "n_called": stacked[4].astype(np.uint64),
        "af": stacked[5],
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
