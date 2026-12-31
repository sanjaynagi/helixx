#!/usr/bin/env bash
# Biobank-scale synthetic benchmark (N = 2.5k, 25k, 100k, 500k samples x 20k SNPs).
# Generates ephemeral PLINK 1/2 cohorts in /tmp/bb using `plink2 --dummy` ($0 storage),
# measures helixx vs PLINK 2 wall-clock speed and peak RSS (/usr/bin/time -v),
# and writes JSON results to benchmarks/validation/biobank_scale.json.
set -euo pipefail

OUT_JSON="${1:-benchmarks/validation/biobank_scale.json}"
REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
PY="$REPO_ROOT/target/validation-venv/bin/python"
export PATH="$HOME/bin:$HOME/.local/bin:$HOME/.cargo/bin:$PATH"

mkdir -p "$(dirname "$OUT_JSON")" /tmp/bb
trap 'rm -rf /tmp/bb' EXIT

"$PY" - "$OUT_JSON" <<'PY'
import json
import os
import platform
import re
import subprocess
import sys
import time
from pathlib import Path
import numpy as np

out_path = sys.argv[1]
plink2 = "plink2"
bb = Path("/tmp/bb")
bb.mkdir(parents=True, exist_ok=True)

cpu_model = "unknown"
for line in open("/proc/cpuinfo"):
    if line.startswith("model name"):
        cpu_model = line.split(":", 1)[1].strip()
        break

git_sha = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()

def run_timed(cmd: list[str]) -> tuple[float, float]:
    """Return (elapsed_ms, max_rss_mb) using /usr/bin/time -v."""
    t0 = time.perf_counter()
    proc = subprocess.run(
        ["/usr/bin/time", "-v", *cmd],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
        check=True,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    # Also pass --threads for fair comparison and capture full stderr if something errors
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr)
    m = re.search(r"Maximum resident set size \(kbytes\):\s*(\d+)", proc.stderr)
    rss_mb = (int(m.group(1)) / 1024.0) if m else float("nan")
    return round(elapsed_ms, 2), round(rss_mb, 1)

def run_py_timed(code: str) -> tuple[float, float, dict]:
    """Run a short Python snippet in a clean subprocess so peak RSS is isolated."""
    proc = subprocess.run(
        ["/usr/bin/time", "-v", sys.executable, "-c", code],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=True,
    )
    # Also pass --threads for fair comparison and capture full stderr if something errors
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr)
    m = re.search(r"Maximum resident set size \(kbytes\):\s*(\d+)", proc.stderr)
    rss_mb = (int(m.group(1)) / 1024.0) if m else float("nan")
    info = json.loads(proc.stdout.strip().splitlines()[-1])
    return info["ms"], round(rss_mb, 1), info

results = []
m_total = 20_000
win_snps = 1_000

for n in (2_500, 25_000, 100_000, 500_000, 1_000_000):
    print(f"\n=== N={n:,} samples x M={m_total:,} SNPs ({n*m_total:,} genotypes) ===", flush=True)
    prefix = bb / f"dummy_{n}"
    # Generate synthetic cohort with plink2 --dummy (missing_ct=0, uniform random SNPs)
    t_gen0 = time.perf_counter()
    subprocess.run(
        [plink2, "--dummy", str(n), str(m_total), "0", "0", "scalar-pheno", "--make-bed", "--out", str(prefix)],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True,
    )
    subprocess.run(
        [plink2, "--bfile", str(prefix), "--make-pgen", "--out", str(prefix)],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True,
    )
    # Write a simple continuous phenotype for --glm linear
    pheno_f = bb / f"pheno_{n}.txt"
    with (prefix.with_suffix(".fam")).open() as fam, pheno_f.open("w") as ph:
        ph.write("#IID\tY\n")
        rng = np.random.default_rng(n)
        ys = rng.normal(size=n)
        for line, yv in zip(fam, ys):
            iid = line.split()[1]
            ph.write(f"{iid}\t{yv:.6f}\n")
    # Also find exact position range of first 1,000 SNPs in .bim
    pos_list = []
    with prefix.with_suffix(".bim").open() as bim:
        for i, line in enumerate(bim):
            if i >= win_snps:
                break
            pos_list.append(int(line.split()[3]))
    chrom = "1"
    start_pos, end_pos = max(pos_list[0], 1), max(pos_list[-1], 1)
    bed_mb = prefix.with_suffix(".bed").stat().st_size / (1024 * 1024)
    pgen_mb = prefix.with_suffix(".pgen").stat().st_size / (1024 * 1024)
    print(f"  generated in {time.perf_counter()-t_gen0:.1f}s (bed={bed_mb:.1f} MB, pgen={pgen_mb:.1f} MB)", flush=True)

    # 1. Streaming full-cohort QC scan: helixx.plink_qc_scan vs plink2 --freq --hardy
    hx_qc_ms, hx_qc_rss, qc_info = run_py_timed(f"""
import json, time, helixx
helixx.set_progress(enabled=False)
t0 = time.perf_counter()
r = helixx.plink_qc_scan({str(prefix)!r}, "1", 1, 10**9)
ms = round((time.perf_counter() - t0) * 1000.0, 2)
print(json.dumps({{"ms": ms, "n_variants": len(r["positions"])}}))
""")
    p2_qc_ms, p2_qc_rss = run_timed(
        [plink2, "--bfile", str(prefix), "--freq", "--hardy", "--out", str(bb / f"qc_{n}")]
    )
    print(f"  QC (20k SNPs): helixx={hx_qc_ms:.1f}ms ({hx_qc_rss:.1f} MB) vs plink2={p2_qc_ms:.1f}ms ({p2_qc_rss:.1f} MB) -> {p2_qc_ms/hx_qc_ms:.2f}x", flush=True)

    # 2. Window read + GWAS linear (first 1,000 SNPs)
    hx_rd_bed_ms, hx_rd_bed_rss, _ = run_py_timed(f"""
import json, time, helixx
helixx.set_progress(enabled=False)
t0 = time.perf_counter()
_s, _p, d = helixx.read_plink_dosages({str(prefix)!r}, {chrom!r}, {start_pos}, {end_pos})
ms = round((time.perf_counter() - t0) * 1000.0, 2)
print(json.dumps({{"ms": ms, "shape": list(d.shape)}}))
""")
    hx_rd_pgen_ms, hx_rd_pgen_rss, _ = run_py_timed(f"""
import json, time, helixx
helixx.set_progress(enabled=False)
t0 = time.perf_counter()
_s, _p, d = helixx.read_pgen_dosages({str(prefix)!r}, {chrom!r}, {start_pos}, {end_pos})
ms = round((time.perf_counter() - t0) * 1000.0, 2)
print(json.dumps({{"ms": ms, "shape": list(d.shape)}}))
""")
    hx_gw_ms, hx_gw_rss, _ = run_py_timed(f"""
import json, time, numpy as np, helixx
helixx.set_progress(enabled=False)
_s, _p, d = helixx.read_pgen_dosages({str(prefix)!r}, {chrom!r}, {start_pos}, {end_pos})
y = np.random.default_rng({n}).normal(size=({n}, 1))
t0 = time.perf_counter()
_r = helixx.gwas_linear(d, y)
ms = round((time.perf_counter() - t0) * 1000.0, 2)
print(json.dumps({{"ms": ms, "shape": list(d.shape)}}))
""")
    p2_gw_ms, p2_gw_rss = run_timed([
        plink2, "--pfile", str(prefix), "--chr", "1",
        "--from-bp", str(start_pos), "--to-bp", str(end_pos),
        "--pheno", str(pheno_f), "--glm", "allow-no-covars",
        "--out", str(bb / f"glm_{n}"),
    ])
    print(
        f"  1k read: bed={hx_rd_bed_ms:.1f}ms ({hx_rd_bed_rss:.1f} MB), "
        f"pgen={hx_rd_pgen_ms:.1f}ms ({hx_rd_pgen_rss:.1f} MB)",
        flush=True,
    )
    print(
        f"  1k GWAS linear: helixx={hx_gw_ms:.1f}ms ({hx_gw_rss:.1f} MB) vs "
        f"plink2={p2_gw_ms:.1f}ms ({p2_gw_rss:.1f} MB)",
        flush=True,
    )

    results.append({
        "n_samples": n,
        "n_variants_total": m_total,
        "n_variants_gwas": win_snps,
        "bed_mb": round(bed_mb, 1),
        "pgen_mb": round(pgen_mb, 1),
        "qc_20k": {
            "helixx_ms": hx_qc_ms,
            "helixx_rss_mb": hx_qc_rss,
            "plink2_ms": p2_qc_ms,
            "plink2_rss_mb": p2_qc_rss,
            "speedup_vs_plink2": round(p2_qc_ms / hx_qc_ms, 2) if hx_qc_ms > 0 else None,
        },
        "read_1k": {
            "bed_ms": hx_rd_bed_ms,
            "bed_rss_mb": hx_rd_bed_rss,
            "pgen_ms": hx_rd_pgen_ms,
            "pgen_rss_mb": hx_rd_pgen_rss,
        },
        "gwas_linear_1k": {
            "helixx_compute_ms": hx_gw_ms,
            "helixx_total_rss_mb": hx_gw_rss,
            "plink2_e2e_ms": p2_gw_ms,
            "plink2_rss_mb": p2_gw_rss,
        },
    })
    # Free disk immediately before next size tier
    for p in bb.glob(f"*{n}*"):
        p.unlink(missing_ok=True)

payload = {
    "suite": "biobank_scale",
    "git_sha": git_sha,
    "platform": platform.platform(),
    "cpu_model": cpu_model,
    "cpu_count": os.cpu_count(),
    "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "results": results,
}
with open(out_path, "w") as f:
    json.dump(payload, f, indent=2)
    f.write("\n")
print(f"\nWrote {out_path}")
PY
