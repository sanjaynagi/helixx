#!/usr/bin/env bash
# 100-billion-genotype biobank benchmark: N = 1,000,000 samples x M = 100,000 SNPs.
# Generates ephemeral PLINK 1/2 files in /tmp/bb100b ($0 persistent storage), benchmarks:
#   1. plink_qc_scan (100k x 1M = 100B gt) vs plink2 --freq --hardy
#   2. plink_scan_windows (100k x 1M, 500k vs 500k = 100B gt)
#   3. chunked gwas_linear (100k x 1M = 100B gt, 20 x 5k chunks) vs plink2 --glm
#   4. chunked gwas_logistic (2k x 1M = 2B gt) vs plink2 --glm
#   5. chunked prs_score (100k x 1M = 100B gt, 20 x 5k chunks) vs plink2 --score
set -euo pipefail

OUT_JSON="${1:-benchmarks/validation/biobank_100b.json}"
REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
PY="$REPO_ROOT/target/validation-venv/bin/python"
export PATH="$HOME/bin:$HOME/.local/bin:$HOME/.cargo/bin:$PATH"

mkdir -p "$(dirname "$OUT_JSON")" /tmp/bb100b
trap 'rm -rf /tmp/bb100b' EXIT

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
bb = Path("/tmp/bb100b")
N = 1_000_000
M = 100_000
CHUNK = 5_000
LOG_M = 2_000

cpu_model = "unknown"
for line in open("/proc/cpuinfo"):
    if line.startswith("model name"):
        cpu_model = line.split(":", 1)[1].strip()
        break
git_sha = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()

def run_timed(cmd: list[str]) -> tuple[float, float]:
    t0 = time.perf_counter()
    proc = subprocess.run(
        ["/usr/bin/time", "-v", *cmd],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed: {cmd}\n{proc.stderr[-2000:]}")
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    m = re.search(r"Maximum resident set size \(kbytes\):\s*(\d+)", proc.stderr)
    rss_mb = (int(m.group(1)) / 1024.0) if m else float("nan")
    return round(elapsed_ms, 2), round(rss_mb, 1)

def run_py_timed(code: str) -> dict:
    proc = subprocess.run(
        ["/usr/bin/time", "-v", sys.executable, "-c", code],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Python snippet failed:\n{proc.stderr[-2000:]}")
    m = re.search(r"Maximum resident set size \(kbytes\):\s*(\d+)", proc.stderr)
    rss_mb = (int(m.group(1)) / 1024.0) if m else float("nan")
    info = json.loads(proc.stdout.strip().splitlines()[-1])
    info["rss_mb"] = round(rss_mb, 1)
    return info

prefix = bb / "ukb_1m_100k"
print(f"=== Generating N={N:,} x M={M:,} ({N*M:,} genotypes) ===", flush=True)
t0 = time.perf_counter()
subprocess.run(
    [plink2, "--dummy", str(N), str(M), "0", "0", "--make-bed", "--out", str(prefix)],
    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True,
)
t_bed_gen = time.perf_counter() - t0
t0 = time.perf_counter()
subprocess.run(
    [plink2, "--bfile", str(prefix), "--make-pgen", "--out", str(prefix)],
    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True,
)
t_pgen_gen = time.perf_counter() - t0
bed_gb = prefix.with_suffix(".bed").stat().st_size / (1024 ** 3)
pgen_gb = prefix.with_suffix(".pgen").stat().st_size / (1024 ** 3)
print(f"  .bed: {bed_gb:.2f} GB ({t_bed_gen:.1f}s), .pgen: {pgen_gb:.2f} GB ({t_pgen_gen:.1f}s)", flush=True)

# Write phenotypes (continuous & binary) and PRS weights file
pheno_lin = bb / "pheno_lin.txt"
pheno_bin = bb / "pheno_bin.txt"
rng = np.random.default_rng(42)
with prefix.with_suffix(".fam").open() as fam, pheno_lin.open("w") as fl, pheno_bin.open("w") as fb:
    fl.write("#IID\tY\n")
    fb.write("#IID\tCC\n")
    ys = rng.normal(size=N)
    cc = (rng.random(N) < 0.2).astype(np.int8) + 1  # PLINK 1/2 encoding
    for line, yv, cv in zip(fam, ys, cc):
        iid = line.split()[1]
        fl.write(f"{iid}\t{yv:.6f}\n")
        fb.write(f"{iid}\t{cv}\n")

score_f = bb / "weights.txt"
with prefix.with_suffix(".bim").open() as bim, score_f.open("w") as sf:
    sf.write("#ID\tA1\tBETA\n")
    ws = rng.normal(0.0, 0.01, size=M)
    first_pos = last_pos = None
    pos_log_end = None
    for i, line in enumerate(bim):
        parts = line.split()
        p = int(parts[3])
        if first_pos is None:
            first_pos = max(p, 1)
        last_pos = p
        if i == LOG_M - 1:
            pos_log_end = p
        sf.write(f"{parts[1]}\t{parts[4]}\t{ws[i]:.6f}\n")

# 1. plink_qc_scan (100k x 1M = 100B genotypes) vs plink2 --freq --hardy
print("\n[1/5] plink_qc_scan (100k x 1M = 100B gt) vs plink2 --freq --hardy...", flush=True)
hx_qc = run_py_timed(f"""
import json, time, helixx
helixx.set_progress(enabled=False)
t0 = time.perf_counter()
r = helixx.plink_qc_scan({str(prefix)!r}, "1", 1, {last_pos})
ms = round((time.perf_counter() - t0) * 1000.0, 2)
print(json.dumps({{"ms": ms, "n_variants": len(r["positions"])}}))
""")
p2_qc_ms, p2_qc_rss = run_timed([plink2, "--bfile", str(prefix), "--freq", "--hardy", "--out", str(bb / "qc")])
print(f"  helixx: {hx_qc['ms']/1000:.2f}s ({hx_qc['rss_mb']:.1f} MB) | plink2: {p2_qc_ms/1000:.2f}s ({p2_qc_rss:.1f} MB)", flush=True)

# 2. plink_scan_windows (100k x 1M, 500k vs 500k = 100B gt)
print("\n[2/5] plink_scan_windows (100k x 1M, 500k vs 500k = 100B gt)...", flush=True)
hx_win = run_py_timed(f"""
import json, time, helixx
helixx.set_progress(enabled=False)
with open({str(prefix.with_suffix('.fam'))!r}) as f:
    ids = [l.split()[1] for l in f]
half = len(ids) // 2
t0 = time.perf_counter()
w = helixx.plink_scan_windows({str(prefix)!r}, "1", 1, {last_pos}, 5000, ids[:half], ids[half:])
ms = round((time.perf_counter() - t0) * 1000.0, 2)
print(json.dumps({{"ms": ms, "n_windows": len(w)}}))
""")
print(f"  helixx: {hx_win['ms']/1000:.2f}s ({hx_win['rss_mb']:.1f} MB, {hx_win['n_windows']} windows)", flush=True)

# 3. Chunked gwas_linear (100k x 1M = 100B gt, 20 x 5k chunks) vs plink2 --glm
print("\n[3/5] Chunked gwas_linear (100k x 1M = 100B gt) vs plink2 --glm...", flush=True)
hx_lin = run_py_timed(f"""
import json, time, numpy as np, helixx
helixx.set_progress(enabled=False)
y = np.random.default_rng(42).normal(size=({N}, 1))
read_ms = 0.0
comp_ms = 0.0
n_done = 0
for s in range({first_pos}, {last_pos} + 1, {CHUNK}):
    e = min(s + {CHUNK} - 1, {last_pos})
    t0 = time.perf_counter()
    _s, _p, d = helixx.read_pgen_dosages({str(prefix)!r}, "1", s, e)
    read_ms += (time.perf_counter() - t0) * 1000.0
    if d.shape[0] == 0:
        continue
    t0 = time.perf_counter()
    _r = helixx.gwas_linear(d, y)
    comp_ms += (time.perf_counter() - t0) * 1000.0
    n_done += d.shape[0]
print(json.dumps({{"read_ms": round(read_ms, 2), "compute_ms": round(comp_ms, 2), "total_ms": round(read_ms + comp_ms, 2), "n_variants": n_done}}))
""")
p2_lin_ms, p2_lin_rss = run_timed([
    plink2, "--pfile", str(prefix), "--pheno", str(pheno_lin),
    "--glm", "allow-no-covars", "--out", str(bb / "glm_lin"),
])
print(
    f"  helixx: compute={hx_lin['compute_ms']/1000:.2f}s, read={hx_lin['read_ms']/1000:.2f}s, "
    f"e2e={hx_lin['total_ms']/1000:.2f}s ({hx_lin['rss_mb']:.1f} MB) | "
    f"plink2: {p2_lin_ms/1000:.2f}s ({p2_lin_rss:.1f} MB)",
    flush=True,
)

# 4. gwas_logistic (2k x 1M = 2B gt) vs plink2 --glm
print("\n[4/5] gwas_logistic (2k x 1M = 2B gt) vs plink2 --glm...", flush=True)
hx_log = run_py_timed(f"""
import json, time, numpy as np, helixx
helixx.set_progress(enabled=False)
y = (np.random.default_rng(42).random({N}) < 0.2).astype(np.float64)
t0 = time.perf_counter()
_s, _p, d = helixx.read_pgen_dosages({str(prefix)!r}, "1", {first_pos}, {pos_log_end})
read_ms = (time.perf_counter() - t0) * 1000.0
t0 = time.perf_counter()
_r = helixx.gwas_logistic(d, y)
comp_ms = (time.perf_counter() - t0) * 1000.0
print(json.dumps({{"read_ms": round(read_ms, 2), "compute_ms": round(comp_ms, 2), "total_ms": round(read_ms + comp_ms, 2), "n_variants": d.shape[0]}}))
""")
p2_log_ms, p2_log_rss = run_timed([
    plink2, "--pfile", str(prefix), "--chr", "1",
    "--from-bp", str(first_pos), "--to-bp", str(pos_log_end),
    "--pheno", str(pheno_bin), "--glm", "allow-no-covars",
    "--out", str(bb / "glm_log"),
])
print(
    f"  helixx: compute={hx_log['compute_ms']/1000:.2f}s, read={hx_log['read_ms']/1000:.2f}s, "
    f"e2e={hx_log['total_ms']/1000:.2f}s ({hx_log['rss_mb']:.1f} MB) | "
    f"plink2: {p2_log_ms/1000:.2f}s ({p2_log_rss:.1f} MB)",
    flush=True,
)

# 5. Chunked prs_score (100k x 1M = 100B gt, 20 x 5k chunks) vs plink2 --score
print("\n[5/5] Chunked prs_score (100k x 1M = 100B gt) vs plink2 --score...", flush=True)
hx_prs = run_py_timed(f"""
import json, time, numpy as np, helixx
helixx.set_progress(enabled=False)
w_all = np.random.default_rng(42).normal(0.0, 0.01, size={M})
scores = np.zeros({N}, dtype=np.float64)
read_ms = 0.0
comp_ms = 0.0
idx = 0
for s in range({first_pos}, {last_pos} + 1, {CHUNK}):
    e = min(s + {CHUNK} - 1, {last_pos})
    t0 = time.perf_counter()
    _s, _p, d = helixx.read_pgen_dosages({str(prefix)!r}, "1", s, e)
    read_ms += (time.perf_counter() - t0) * 1000.0
    m = d.shape[0]
    if m == 0:
        continue
    t0 = time.perf_counter()
    scores += helixx.prs_score(d, np.ascontiguousarray(w_all[idx:idx+m]))
    comp_ms += (time.perf_counter() - t0) * 1000.0
    idx += m
print(json.dumps({{"read_ms": round(read_ms, 2), "compute_ms": round(comp_ms, 2), "total_ms": round(read_ms + comp_ms, 2), "n_variants": idx, "score_std": round(float(scores.std()), 6)}}))
""")
p2_prs_ms, p2_prs_rss = run_timed([
    plink2, "--pfile", str(prefix), "--score", str(score_f), "1", "2", "3", "header",
    "--out", str(bb / "prs"),
])
print(
    f"  helixx: compute={hx_prs['compute_ms']/1000:.2f}s, read={hx_prs['read_ms']/1000:.2f}s, "
    f"e2e={hx_prs['total_ms']/1000:.2f}s ({hx_prs['rss_mb']:.1f} MB) | "
    f"plink2: {p2_prs_ms/1000:.2f}s ({p2_prs_rss:.1f} MB)",
    flush=True,
)

payload = {
    "suite": "biobank_100b",
    "git_sha": git_sha,
    "platform": platform.platform(),
    "cpu_model": cpu_model,
    "cpu_count": os.cpu_count(),
    "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "dataset": {"n_samples": N, "n_variants": M, "total_genotypes": N * M, "bed_gb": round(bed_gb, 2), "pgen_gb": round(pgen_gb, 2)},
    "plink_qc_scan_100b": {"helixx": hx_qc, "plink2_ms": p2_qc_ms, "plink2_rss_mb": p2_qc_rss},
    "plink_scan_windows_100b": {"helixx": hx_win},
    "gwas_linear_100b": {"helixx": hx_lin, "plink2_ms": p2_lin_ms, "plink2_rss_mb": p2_lin_rss},
    "gwas_logistic_2b": {"helixx": hx_log, "plink2_ms": p2_log_ms, "plink2_rss_mb": p2_log_rss},
    "prs_score_100b": {"helixx": hx_prs, "plink2_ms": p2_prs_ms, "plink2_rss_mb": p2_prs_rss},
}
with open(out_path, "w") as f:
    json.dump(payload, f, indent=2)
    f.write("\n")
print(f"\nWrote {out_path}")
PY
