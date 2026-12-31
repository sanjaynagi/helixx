#!/usr/bin/env bash
# Reproducible runner for helixx v0.1.4 Xeon AVX2/AVX-512F native tests & benchmarks
# (produced phase6b_xeon_rebench_v014.json, phase3b_compiled_1000g_v014.json, and v014_xeon_extra.json).
set -euo pipefail

export HOME="${HOME:-/root}"
sudo shutdown -h +60 "helixx v0.1.4 xeon safety timeout" || true
exec > >(tee -a /tmp/hx_v014.log) 2>&1
echo "=== [$(date -u +%FT%TZ)] Starting helixx v0.1.4 Xeon benchmark ==="
lscpu | grep -E "Model name|CPU\(s\):|Flags:" | head -n 5 || true

export DEBIAN_FRONTEND=noninteractive
sudo apt-get update -qq
sudo apt-get install -y -qq \
  build-essential curl git pkg-config libssl-dev patchelf unzip \
  bcftools samtools tabix bedtools time

if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$HOME/bin:$PATH"
if ! command -v cargo >/dev/null 2>&1; then
  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
fi

mkdir -p "$HOME/bin"
if ! command -v plink2 >/dev/null 2>&1; then
  curl -fsSL "https://s3.amazonaws.com/plink2-assets/alpha6/plink2_linux_avx2_20250129.zip" -o /tmp/plink2.zip \
    || curl -fsSL "https://s3.amazonaws.com/plink2-assets/plink2_linux_x86_64_latest.zip" -o /tmp/plink2.zip
  unzip -qo /tmp/plink2.zip -d "$HOME/bin" && chmod +x "$HOME/bin/plink2"
fi

if ! command -v admixture >/dev/null 2>&1; then
  curl -fsSL "https://dalexander.github.io/admixture/binaries/admixture_linux-1.3.0.tar.gz" -o /tmp/adm.tgz \
    && tar -xzf /tmp/adm.tgz -C /tmp \
    && cp /tmp/dist/admixture_linux-1.3.0/admixture "$HOME/bin/admixture" && chmod +x "$HOME/bin/admixture"
fi

if ! command -v selscan >/dev/null 2>&1; then
  curl -fsSL "https://github.com/szpiech/selscan/releases/download/v3.2.0/selscan-3.2.0-linux-x86_64.tar.gz" -o /tmp/selscan.tgz \
    && mkdir -p /tmp/selscan_extract \
    && tar -xzf /tmp/selscan.tgz -C /tmp/selscan_extract \
    && find /tmp/selscan_extract -type f -name selscan -exec cp {} "$HOME/bin/selscan" \; && chmod +x "$HOME/bin/selscan" \
    || echo "WARN: selscan download failed; continuing without selscan"
fi

echo "Binaries: plink2=$(command -v plink2 || echo MISSING) admixture=$(command -v admixture || echo MISSING) selscan=$(command -v selscan || echo MISSING)"

WORKDIR="$HOME/helixx"
if [ ! -d "$WORKDIR" ]; then
  git clone --depth 1 --branch v0.1.4 https://github.com/sanjaynagi/helixx.git "$WORKDIR"
fi
cd "$WORKDIR"

echo "=== [$(date -u +%FT%TZ)] Native Xeon unit tests (AVX2/AVX-512F/SIMD) ==="
RUSTFLAGS="-C target-cpu=native" cargo test --release --lib --features cli,cloud -- \
  admixture pc_relate vcz::stream vcf bcf selection

echo "=== [$(date -u +%FT%TZ)] Building validation venv + native wheel ==="
uv venv --python 3.12 target/validation-venv
uv pip install --python target/validation-venv/bin/python \
  "numpy<2.3" "scipy" "scikit-learn" "scikit-allel" "sgkit>=0.10.0" \
  "pysam" "xarray" "dask" "maturin>=1.7,<2.0"
RUSTFLAGS="-C target-cpu=native" uv pip install --python target/validation-venv/bin/python \
  --no-deps --no-build-isolation -e .

echo "=== [$(date -u +%FT%TZ)] Running Phase 6b Xeon 1/4/8/16t rebench ==="
chmod +x scripts/validation/run_xeon_rebench.sh
bash scripts/validation/run_xeon_rebench.sh benchmarks/validation/phase6b_xeon_rebench_v014.json
cp benchmarks/validation/phase6b_xeon_rebench_v014.json /tmp/phase6b_xeon_rebench_v014.json

echo "=== [$(date -u +%FT%TZ)] Fetching D1 1000G chr22 + SLC24A5 ==="
target/validation-venv/bin/python scripts/validation/fetch_datasets.py --dataset D1_1000g_phase3
mkdir -p bench-data/validation/D1_1000g_phase3/remote_idx
(cd bench-data/validation/D1_1000g_phase3/remote_idx && \
  bcftools view -Oz -o ../SLC24A5.chr15_46_50Mb.vcf.gz \
    "https://ftp.1000genomes.ebi.ac.uk/vol1/ftp/release/20130502/ALL.chr15.phase3_shapeit2_mvncall_integrated_v5b.20130502.genotypes.vcf.gz" \
    15:46000000-50000000 && \
  tabix -p vcf ../SLC24A5.chr15_46_50Mb.vcf.gz)

echo "=== [$(date -u +%FT%TZ)] Running Phase 3b compiled refs (ADMIXTURE, PLINK2, optional selscan) ==="
target/validation-venv/bin/python scripts/validation/run_compiled_1000g.py || echo "WARN: phase3b had failures"
cp benchmarks/validation/phase3b_compiled_1000g.json /tmp/phase3b_compiled_1000g_v014.json

echo "=== [$(date -u +%FT%TZ)] Running full-chr22 VCF/BCF + pc_relate/xpehh/admixture extras ==="
target/validation-venv/bin/python - <<'PY'
import json, os, subprocess, sys, time
from pathlib import Path
import helixx

helixx.set_progress(enabled=False)
d1 = Path("bench-data/validation/D1_1000g_phase3")
vcf = d1 / "ALL.chr22.phase3_shapeit2_mvncall_integrated_v5b.20130502.genotypes.vcf.gz"
bcf = d1 / "ALL.chr22.phase3_shapeit2_mvncall_integrated_v5b.20130502.genotypes.bcf"
if not bcf.exists():
    subprocess.run(["bcftools", "view", "-Ob", "--threads", "8", "-o", str(bcf), str(vcf)], check=True)
    subprocess.run(["bcftools", "index", "--csi", "--threads", "8", str(bcf)], check=True)

panel = d1 / "integrated_call_samples_v3.20130502.ALL.panel"
yri, ceu = [], []
for line in panel.read_text().splitlines()[1:]:
    p = line.split()
    if p[1] == "YRI":
        yri.append(p[0])
    elif p[1] == "CEU":
        ceu.append(p[0])

# Split around the single unmerged duplicate SNP at 22:43236421 in raw 1000G v5b.
out = {"chr22_spans": ["1..43236420", "43236422..52000000"]}
spans = [(1, 43_236_420), (43_236_422, 52_000_000)]
for label, fn, path in [("bcf", helixx.bcf_qc_scan, str(bcf)), ("vcf", helixx.vcf_qc_scan, str(vcf))]:
    t0 = time.perf_counter()
    n = sum(len(fn(path, "22", a, b, pass_only=True, skip_non_snps=True)["positions"]) for a, b in spans)
    out[f"{label}_qc_chr22_s"] = round(time.perf_counter() - t0, 3)
    out[f"n_snps_{label}"] = n
assert out["n_snps_bcf"] == out["n_snps_vcf"]

for label, fn, path in [("bcf", helixx.bcf_scan_windows, str(bcf)), ("vcf", helixx.vcf_scan_windows, str(vcf))]:
    t0 = time.perf_counter()
    for a, b in spans:
        fn(path, "22", a, b, 100_000, yri, ceu, pass_only=True, skip_non_snps=True)
    out[f"{label}_win_chr22_s"] = round(time.perf_counter() - t0, 3)

pcr_scaling = {}
for t in (1, 4, 8, 16):
    env = os.environ.copy()
    env["RAYON_NUM_THREADS"] = str(t)
    code = r"""
import time, numpy as np, helixx
helixx.set_progress(enabled=False)
rng = np.random.default_rng(42)
nv, ns = 10000, 2000
p = rng.uniform(0.1, 0.9, (nv, 1))
g = (rng.random((nv, ns)) < p).astype(np.int8) + (rng.random((nv, ns)) < p).astype(np.int8)
pcs = rng.standard_normal((ns, 3))
_ = helixx.pc_relate(g[:200], pcs)
t0 = time.perf_counter(); _ = helixx.pc_relate(g, pcs); dt = (time.perf_counter() - t0) * 1000
print(f"{dt:.2f}")
"""
    pcr_scaling[str(t)] = float(subprocess.check_output([sys.executable, "-c", code], env=env, text=True).strip().splitlines()[-1])
out["pc_relate_10kx2k_ms"] = pcr_scaling

xp_scaling = {}
for t in (1, 4, 8, 16):
    env = os.environ.copy()
    env["RAYON_NUM_THREADS"] = str(t)
    code = r"""
import time, numpy as np, helixx
helixx.set_progress(enabled=False)
rng = np.random.default_rng(42)
nv, nh = 5000, 500
h1 = rng.integers(0, 2, (nv, nh), dtype=np.int8)
h2 = rng.integers(0, 2, (nv, nh), dtype=np.int8)
pos = np.cumsum(rng.integers(50, 500, nv, dtype=np.uint64))
_ = helixx.xpehh(h1[:200], h2[:200], pos[:200])
t0 = time.perf_counter(); _ = helixx.xpehh(h1, h2, pos); dt = (time.perf_counter() - t0) * 1000
print(f"{dt:.2f}")
"""
    xp_scaling[str(t)] = float(subprocess.check_output([sys.executable, "-c", code], env=env, text=True).strip().splitlines()[-1])
out["xpehh_5kx500_ms"] = xp_scaling

adm_scaling = {}
for t in (1, 4, 8, 16):
    env = os.environ.copy()
    env["RAYON_NUM_THREADS"] = str(t)
    code = r"""
import time, numpy as np, helixx
helixx.set_progress(enabled=False)
rng = np.random.default_rng(42)
g = np.ascontiguousarray(rng.integers(0, 3, (20000, 2000), dtype=np.int8))
_ = helixx.admixture_em(np.ascontiguousarray(g[:200, :200]), k=3, max_iter=3, tol=1e-9, seed=42)
t0 = time.perf_counter(); _ = helixx.admixture_em(g, k=3, max_iter=20, tol=1e-9, seed=42); dt = (time.perf_counter() - t0) * 1000
print(f"{dt:.2f}")
"""
    adm_scaling[str(t)] = float(subprocess.check_output([sys.executable, "-c", code], env=env, text=True).strip().splitlines()[-1])
out["admixture_20kx2k_20it_ms"] = adm_scaling

Path("/tmp/v014_xeon_extra.json").write_text(json.dumps(out, indent=2) + "\n")
print(json.dumps(out, indent=2))
PY

chmod 644 /tmp/phase6b_xeon_rebench_v014.json /tmp/phase3b_compiled_1000g_v014.json /tmp/v014_xeon_extra.json
echo "=== [$(date -u +%FT%TZ)] ALL DONE ==="
touch /tmp/hx_v014.done
