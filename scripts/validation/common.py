"""Shared reporting schema and environment capture for helixx scientific validation."""

from __future__ import annotations

import json
import math
import os
import platform
import subprocess
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = REPO_ROOT / "benchmarks" / "validation"
CACHE_DIR = REPO_ROOT / "bench-data" / "validation"


def git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT, text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def git_tag_or_ref() -> str:
    try:
        return subprocess.check_output(
            ["git", "describe", "--tags", "--always"], cwd=REPO_ROOT, text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def env_metadata() -> dict[str, Any]:
    versions: dict[str, str] = {}
    for mod in (
        "helixx",
        "numpy",
        "scipy",
        "sklearn",
        "sgkit",
        "allel",
        "tskit",
        "msprime",
        "stdpopsim",
        "pysam",
        "zarr",
        "dask",
    ):
        try:
            m = __import__(mod)
            versions[mod] = str(getattr(m, "__version__", "installed"))
        except ImportError:
            pass
    return {
        "git_sha": git_sha(),
        "git_describe": git_tag_or_ref(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "cpu_count": os.cpu_count(),
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "packages": versions,
    }


def _clean_float(v: float | None) -> float | None:
    if v is None:
        return None
    if math.isnan(v) or math.isinf(v):
        return None
    return float(v)


@dataclass
class CheckRecord:
    suite: str
    function: str
    dataset: str
    reference: str
    shape: str
    passed: bool
    max_abs_err: float | None = None
    max_rel_err: float | None = None
    correlation: float | None = None
    metric_name: str = ""
    metric_value: float | None = None
    tolerance: str = ""
    helixx_ms: float | None = None
    ref_ms: float | None = None
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["passed"] = bool(d["passed"])
        for k in ("max_abs_err", "max_rel_err", "correlation", "metric_value", "helixx_ms", "ref_ms"):
            d[k] = _clean_float(d[k])
        return d


@dataclass
class SuiteReport:
    suite: str
    phase: str
    metadata: dict[str, Any] = field(default_factory=env_metadata)
    checks: list[CheckRecord] = field(default_factory=list)

    def add(self, rec: CheckRecord) -> CheckRecord:
        self.checks.append(rec)
        status = "PASS" if rec.passed else "FAIL"
        detail = []
        if rec.max_abs_err is not None:
            detail.append(f"abs={rec.max_abs_err:.2e}")
        if rec.max_rel_err is not None:
            detail.append(f"rel={rec.max_rel_err:.2e}")
        if rec.correlation is not None:
            detail.append(f"r={rec.correlation:.6f}")
        if rec.metric_name and rec.metric_value is not None:
            detail.append(f"{rec.metric_name}={rec.metric_value:.4g}")
        if rec.helixx_ms is not None and rec.ref_ms is not None and rec.helixx_ms > 0:
            detail.append(f"{rec.ref_ms / rec.helixx_ms:.1f}x")
        msg = f"[{status}] {rec.function:<32} vs {rec.reference:<22} | {', '.join(detail)}"
        if rec.notes:
            msg += f" | {rec.notes}"
        print(msg, flush=True)
        return rec

    def summary(self) -> dict[str, int]:
        passed = sum(1 for c in self.checks if c.passed)
        return {"total": len(self.checks), "passed": passed, "failed": len(self.checks) - passed}

    def write(self, filename: str | None = None) -> Path:
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        path = OUT_DIR / (filename or f"{self.suite}.json")
        payload = {
            "suite": self.suite,
            "phase": self.phase,
            "summary": self.summary(),
            "metadata": self.metadata,
            "checks": [c.to_dict() for c in self.checks],
        }
        path.write_text(json.dumps(payload, indent=2) + "\n")
        return path
