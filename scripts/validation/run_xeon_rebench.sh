#!/usr/bin/env bash
# Phase 6b: Single-SHA x86_64 benchmark refresh (including fused BK=256 LUT grm + 1/4/8/16t scaling + 50k RSS).
set -euo pipefail

OUT_JSON="${1:-benchmarks/validation/phase6b_xeon_rebench.json}"
REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$REPO_ROOT"

mkdir -p "$(dirname "$OUT_JSON")"

PYTHON_BIN="${PYTHON_BIN:-$REPO_ROOT/target/validation-venv/bin/python}"

"$PYTHON_BIN" - "$OUT_JSON" <<'PY'
import json
import os
import platform
import subprocess
import sys
import time
import resource
import numpy as np
import helixx

helixx.set_progress(enabled=False)
out_path = sys.argv[1]

cpu_model = "unknown"
flags = []
try:
    for line in open("/proc/cpuinfo"):
        if line.startswith("model name") and cpu_model == "unknown":
            cpu_model = line.split(":", 1)[1].strip()
        if line.startswith("flags") and not flags:
            all_f = set(line.split(":", 1)[1].split())
            flags = sorted(f for f in ("sse4_2", "avx2", "fma", "popcnt", "avx512f", "avx512bw", "avx512vpopcntdq") if f in all_f)
except OSError:
    pass

git_sha = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
git_tag = subprocess.check_output(["git", "describe", "--tags", "--always"], text=True).strip()

rng = np.random.default_rng(42)

# Benchmark helper running in subprocess so RAYON_NUM_THREADS is cleanly honored
def bench_threads(threads: int) -> dict:
    env = os.environ.copy()
    env["RAYON_NUM_THREADS"] = str(threads)
    code = r"""
import json, time, numpy as np, helixx
helixx.set_progress(enabled=False)
rng = np.random.default_rng(42)
res = {}

# 1. GRM (VanRaden & Yang) — 20,000 SNPs x 2,000 samples (hits fused BK=256 LUT path on x86_64!)
gn = np.ascontiguousarray(rng.integers(0, 3, size=(20000, 2000), dtype=np.int8))
for m in ("vanraden", "yang"):
    _ = helixx.grm(gn[:512], method=m)  # warmup
    t0 = time.perf_counter()
    _ = helixx.grm(gn, method=m)
    res[f"grm_{m}_20kx2k_ms"] = round((time.perf_counter() - t0) * 1000, 2)

# 2. KING kinship — 20,000 SNPs x 2,000 samples
_ = helixx.king_kinship(gn[:512])
t0 = time.perf_counter()
_ = helixx.king_kinship(gn)
res["king_20kx2k_ms"] = round((time.perf_counter() - t0) * 1000, 2)

# 3. LD matrix (rogers_huff_r) — 2,000 SNPs x 2,000 samples
gn_ld = np.ascontiguousarray(gn[:2000])
_ = helixx.rogers_huff_r(gn_ld[:256])
t0 = time.perf_counter()
_ = helixx.rogers_huff_r(gn_ld)
res["ld_2kx2k_ms"] = round((time.perf_counter() - t0) * 1000, 2)

# 4. PCA (auto-randomized) — 10,000 SNPs x 2,000 samples
gn_f = np.ascontiguousarray(gn[:10000].astype(np.float64))
_ = helixx.pca(gn_f[:256], n_components=5)
t0 = time.perf_counter()
_ = helixx.pca(gn_f, n_components=5)
res["pca_10kx2k_ms"] = round((time.perf_counter() - t0) * 1000, 2)

# 5. ADMIXTURE EM (K=3, 50 iters) — 5,000 SNPs x 1,000 samples
gn_adm = np.ascontiguousarray(gn[:5000, :1000])
t0 = time.perf_counter()
_ = helixx.admixture_em(gn_adm, k=3, max_iter=50, tol=1e-9, seed=42)
res["admixture_5kx1k_50it_ms"] = round((time.perf_counter() - t0) * 1000, 2)

# 6. PC-Relate — 5,000 SNPs x 1,000 samples (streaming fallback >512)
pcs = rng.normal(size=(1000, 2))
t0 = time.perf_counter()
_ = helixx.pc_relate(gn_adm, pcs, maf_thresh=0.01)
res["pc_relate_5kx1k_ms"] = round((time.perf_counter() - t0) * 1000, 2)

# 7. GWAS linear — 20,000 SNPs x 2,000 samples
y = rng.normal(size=(2000, 1))
t0 = time.perf_counter()
_ = helixx.gwas_linear(gn, y)
res["gwas_linear_20kx2k_ms"] = round((time.perf_counter() - t0) * 1000, 2)

print(json.dumps(res))
"""
    out = subprocess.check_output([sys.executable, "-c", code], env=env, text=True)
    return json.loads(out.strip().splitlines()[-1])

ncpu = os.cpu_count() or 1
thread_list = [t for t in (1, 4, 8, 16) if t <= ncpu]
scaling = {}
for t in thread_list:
    print(f"Benchmarking {t} thread(s) on {cpu_model}...", flush=True)
    scaling[str(t)] = bench_threads(t)
    print(f"  {scaling[str(t)]}", flush=True)

# 50,000-sample grm/king streaming memory check (small variant block: 512 x 50,000 -> ~25 MB dosages)
rss_before_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
t0 = time.perf_counter()
gn_50k = np.ascontiguousarray(rng.integers(0, 3, size=(512, 50_000), dtype=np.int8))
# Run gwas_linear across 50k samples (streaming) to avoid allocating 20 GB square GRM
y_50k = rng.normal(size=(50_000, 1))
_ = helixx.gwas_linear(gn_50k, y_50k)
t_50k_ms = round((time.perf_counter() - t0) * 1000, 2)
rss_after_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0

payload = {
    "suite": "phase6b_xeon_rebench",
    "git_sha": git_sha,
    "git_describe": git_tag,
    "platform": platform.platform(),
    "cpu_model": cpu_model,
    "simd_flags": flags,
    "cpu_count": ncpu,
    "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "scaling_ms": scaling,
    "scale_50k_gwas_linear": {
        "shape": "512x50000",
        "elapsed_ms": t_50k_ms,
        "rss_before_mb": round(rss_before_mb, 1),
        "rss_after_mb": round(rss_after_mb, 1),
    },
}
with open(out_path, "w") as f:
    json.dump(payload, f, indent=2)
    f.write("\n")
print(f"Wrote {out_path}")
PY
