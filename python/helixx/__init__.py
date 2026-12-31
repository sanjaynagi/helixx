"""Ultrafast population & statistical genetics in Rust with zero-copy NumPy bindings."""

from __future__ import annotations

from collections.abc import Sequence
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _pkg_version
from pathlib import Path
from typing import Any

from .helixx import *
from .helixx import (
    __all__ as _native_all,
)
from .helixx import (
    bcf_qc_scan,
    bcf_scan_windows,
    plink_qc_scan,
    plink_scan_windows,
    read_bcf_dosages,
    read_pgen_dosages,
    read_plink_dosages,
    read_tskit_dosages,
    read_vcf_dosages,
    read_vcz_dosages,
    vcf_qc_scan,
    vcf_scan_windows,
    vcz_qc_scan,
    vcz_scan_windows,
)

try:
    __version__ = _pkg_version("helixx")
except PackageNotFoundError:  # pragma: no cover
    __version__ = "0.1.2"


def _detect_format(path: str) -> str:
    lower = path.lower().rstrip("/")
    if lower.startswith(("http://", "https://", "s3://", "gs://")):
        return "vcz"
    if lower.endswith((".vcz", ".zarr")):
        return "vcz"
    if lower.endswith((".vcf.gz", ".vcf.bgz", ".vcf")):
        return "vcf"
    if lower.endswith((".bcf.gz", ".bcf.bgz", ".bcf")):
        return "bcf"
    if lower.endswith((".pgen", ".pvar", ".psam")):
        return "pgen"
    if lower.endswith((".bed", ".bim", ".fam")):
        return "plink"
    if lower.endswith(".trees"):
        return "tskit"
    p = Path(path)
    if p.is_dir():
        return "vcz"
    if p.with_suffix(".pgen").exists():
        return "pgen"
    if p.with_suffix(".bed").exists():
        return "plink"
    raise ValueError(
        f"Cannot infer genetic file format for {path!r}. "
        "Supported: .vcz/.zarr/cloud URIs, .vcf/.vcf.gz/.bcf/.bcf.gz, .bed/.pgen prefixes, .trees."
    )


def read_dosages(
    path: str,
    contig: str | None = None,
    start: int | None = None,
    end: int | None = None,
    samples: Sequence[str] | None = None,
    pass_only: bool = True,
    count_a1: bool = True,
    skip_non_snps: bool = False,
) -> Any:
    """Read dosages from VCZ/Zarr (local or cloud), VCF, BCF, PLINK 1/2, or tskit by auto-detecting format."""
    fmt = _detect_format(path)
    if fmt == "tskit":
        return read_tskit_dosages(path)
    if contig is None or start is None or end is None:
        raise ValueError(f"contig, start, and end are required when reading {fmt} files")
    if fmt == "vcz":
        return read_vcz_dosages(path, contig, start, end, samples=samples, pass_only=pass_only)
    if fmt in ("vcf", "bcf"):
        fn = read_vcf_dosages if fmt == "vcf" else read_bcf_dosages
        return fn(
            path,
            contig,
            start,
            end,
            samples=samples,
            pass_only=pass_only,
            skip_non_snps=skip_non_snps,
        )
    if fmt == "plink":
        return read_plink_dosages(
            path, contig, start, end, samples=samples, count_a1=count_a1
        )
    if fmt == "pgen":
        return read_pgen_dosages(path, contig, start, end, samples=samples)
    raise ValueError(f"Unsupported format: {fmt}")


def scan_windows(
    path: str,
    contig: str,
    start: int,
    end: int,
    width: int,
    pop_a: Sequence[str],
    pop_b: Sequence[str],
    pass_only: bool = True,
    workers: int = 4,
    count_a1: bool = True,
    skip_non_snps: bool = False,
) -> list[dict[str, Any]]:
    """Stream windowed pi, Dxy, and Hudson's FST from VCZ/Zarr, VCF, BCF, or PLINK 1 by auto-detecting format."""
    fmt = _detect_format(path)
    if fmt == "vcz":
        return vcz_scan_windows(
            path,
            contig,
            start,
            end,
            width,
            pop_a,
            pop_b,
            pass_only=pass_only,
            workers=workers,
        )
    if fmt in ("vcf", "bcf"):
        fn = vcf_scan_windows if fmt == "vcf" else bcf_scan_windows
        return fn(
            path,
            contig,
            start,
            end,
            width,
            pop_a,
            pop_b,
            pass_only=pass_only,
            skip_non_snps=skip_non_snps,
        )
    if fmt == "plink":
        return plink_scan_windows(
            path, contig, start, end, width, pop_a, pop_b, count_a1=count_a1
        )
    raise ValueError(f"scan_windows does not yet support format {fmt!r}")


def qc_scan(
    path: str,
    contig: str,
    start: int,
    end: int,
    samples: Sequence[str] | None = None,
    pass_only: bool = True,
    count_a1: bool = True,
    skip_non_snps: bool = False,
) -> dict[str, Any]:
    """Stream variant/sample QC summaries from VCZ/Zarr, VCF, BCF, or PLINK 1 by auto-detecting format."""
    fmt = _detect_format(path)
    if fmt == "vcz":
        return vcz_qc_scan(path, contig, start, end, samples=samples, pass_only=pass_only)
    if fmt in ("vcf", "bcf"):
        fn = vcf_qc_scan if fmt == "vcf" else bcf_qc_scan
        return fn(
            path,
            contig,
            start,
            end,
            samples=samples,
            pass_only=pass_only,
            skip_non_snps=skip_non_snps,
        )
    if fmt == "plink":
        return plink_qc_scan(
            path, contig, start, end, samples=samples, count_a1=count_a1
        )
    raise ValueError(f"qc_scan does not yet support format {fmt!r}")


__all__ = ["__version__", "read_dosages", "scan_windows", "qc_scan", *_native_all]  # noqa: PLE0604
