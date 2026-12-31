#!/usr/bin/env bash
# Self-contained bootstrap & runner for Phases 3b, 4, 5, and 6 on a GCP us-central1 VM.
# Always sets a 90-minute safety auto-shutdown guard.
set -euo pipefail

export HOME="${HOME:-/root}"
sudo shutdown -h +90 "helixx validation safety timeout" || true
exec > >(tee -a /tmp/hx_validation.log) 2>&1
echo "=== [$(date -u +%FT%TZ)] Starting helixx cloud validation ==="
lscpu | grep -E "Model name|CPU\(s\):|Flags:" | head -n 5 || true

export DEBIAN_FRONTEND=noninteractive
sudo apt-get update -qq
sudo apt-get install -y -qq \
  build-essential curl git pkg-config libssl-dev patchelf unzip \
  bcftools samtools tabix bedtools \
  r-base r-base-dev libcurl4-openssl-dev libxml2-dev libfontconfig1-dev \
  libharfbuzz-dev libfribidi-dev libfreetype6-dev libpng-dev libtiff5-dev libjpeg-dev \
  time

# Install uv + rustup
if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
if ! command -v cargo >/dev/null 2>&1; then
  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
fi

# Install compiled binaries: PLINK 2, GCTA, ADMIXTURE v1.3.0, selscan
mkdir -p "$HOME/bin"
export PATH="$HOME/bin:$PATH"

if ! command -v plink2 >/dev/null 2>&1; then
  curl -fsSL "https://s3.amazonaws.com/plink2-assets/alpha6/plink2_linux_avx2_20250129.zip" -o /tmp/plink2.zip \
    || curl -fsSL "https://s3.amazonaws.com/plink2-assets/plink2_linux_x86_64_latest.zip" -o /tmp/plink2.zip
  unzip -qo /tmp/plink2.zip -d "$HOME/bin" && chmod +x "$HOME/bin/plink2"
fi

if ! command -v gcta64 >/dev/null 2>&1; then
  curl -fsSL "https://yanglab.westlake.edu.cn/software/gcta/bin/gcta-1.94.1-linux-kernel-3-x86_64.zip" -o /tmp/gcta.zip \
    && unzip -qo /tmp/gcta.zip -d /tmp/gcta_extract \
    && cp /tmp/gcta_extract/*/gcta64 "$HOME/bin/gcta64" && chmod +x "$HOME/bin/gcta64" || echo "WARN: gcta64 install failed"
fi

if ! command -v admixture >/dev/null 2>&1; then
  curl -fsSL "https://dalexander.github.io/admixture/binaries/admixture_linux-1.3.0.tar.gz" -o /tmp/adm.tgz \
    && tar -xzf /tmp/adm.tgz -C /tmp \
    && cp /tmp/dist/admixture_linux-1.3.0/admixture "$HOME/bin/admixture" && chmod +x "$HOME/bin/admixture" || echo "WARN: admixture install failed"
fi

if ! command -v selscan >/dev/null 2>&1; then
  curl -fsSL "https://github.com/szpiech/selscan/releases/download/v3.2.0/selscan-3.2.0-linux-x86_64.tar.gz" -o /tmp/selscan.tgz \
    && mkdir -p /tmp/selscan_extract \
    && tar -xzf /tmp/selscan.tgz -C /tmp/selscan_extract \
    && find /tmp/selscan_extract -type f -name selscan -exec cp {} "$HOME/bin/selscan" \; && chmod +x "$HOME/bin/selscan" || echo "WARN: selscan install failed"
fi

echo "Installed binaries:"
for b in plink2 gcta64 admixture selscan bcftools bedtools Rscript; do
  echo "  $b: $(command -v "$b" || echo MISSING)"
done

# Install R packages (jsonlite, SKAT, logistf, ACAT from GitHub)
sudo Rscript -e '
  options(repos = c(CRAN = "https://cloud.r-project.org"))
  pkgs <- c("jsonlite", "SKAT", "logistf", "remotes")
  miss <- pkgs[!pkgs %in% rownames(installed.packages())]
  if (length(miss)) install.packages(miss, quiet = TRUE)
  if (!requireNamespace("ACAT", quietly = TRUE)) {
    try(remotes::install_github("yaowuliu/ACAT", quiet = TRUE, upgrade = "never"), silent = TRUE)
  }
  cat("R pkgs:", paste(c("jsonlite","SKAT","logistf","ACAT")[sapply(c("jsonlite","SKAT","logistf","ACAT"), requireNamespace, quietly=TRUE)], collapse=", "), "\n")
' || echo "WARN: some R packages failed"

# Clone helixx at latest master
WORKDIR="$HOME/helixx"
if [ ! -d "$WORKDIR" ]; then
  git clone --depth 1 https://github.com/sanjaynagi/helixx.git "$WORKDIR"
else
  git -C "$WORKDIR" pull --ff-only
fi
cd "$WORKDIR"
chmod +x scripts/validation/run_xeon_rebench.sh

# Build isolated validation venv + native x86_64 helixx wheel
uv venv --python 3.12 target/validation-venv
uv pip install --python target/validation-venv/bin/python \
  "numpy<2.3" "scipy" "scikit-learn" "scikit-allel" "sgkit>=0.10.0" \
  "pysam" "xarray" "dask" "msprime" "tskit" "stdpopsim" \
  "malariagen_data" "fsspec" "gcsfs" "maturin>=1.7,<2.0"

echo "=== [$(date -u +%FT%TZ)] Building helixx release (target-cpu=native) ==="
RUSTFLAGS="-C target-cpu=native" uv pip install --python target/validation-venv/bin/python --no-deps --no-build-isolation -e .

# Optional: install official ancIBD if clean
uv pip install --python target/validation-venv/bin/python "ancIBD" || echo "WARN: ancIBD pip install skipped"

echo "=== [$(date -u +%FT%TZ)] Fetching D1 1000G Phase 3 ==="
target/validation-venv/bin/python scripts/validation/fetch_datasets.py --dataset D1_1000g_phase3
mkdir -p bench-data/validation/D1_1000g_phase3/remote_idx
(cd bench-data/validation/D1_1000g_phase3/remote_idx && \
  bcftools view -Oz -o ../SLC24A5.chr15_46_50Mb.vcf.gz "https://ftp.1000genomes.ebi.ac.uk/vol1/ftp/release/20130502/ALL.chr15.phase3_shapeit2_mvncall_integrated_v5b.20130502.genotypes.vcf.gz" 15:46000000-50000000 && \
  tabix -p vcf ../SLC24A5.chr15_46_50Mb.vcf.gz && \
  bcftools view -Oz -o ../LCT.chr2_134_138Mb.vcf.gz "https://ftp.1000genomes.ebi.ac.uk/vol1/ftp/release/20130502/ALL.chr2.phase3_shapeit2_mvncall_integrated_v5b.20130502.genotypes.vcf.gz" 2:134000000-138000000 && \
  tabix -p vcf ../LCT.chr2_134_138Mb.vcf.gz)

echo "=== [$(date -u +%FT%TZ)] Running Phase 3b (compiled 1000G refs) ==="
target/validation-venv/bin/python scripts/validation/run_compiled_1000g.py || echo "WARN: phase3b had failures"

echo "=== [$(date -u +%FT%TZ)] Running Phase 4 (Ag3 / Ag1000G live GCS) ==="
target/validation-venv/bin/python scripts/validation/run_ag3_selection.py || echo "WARN: phase4 had failures"

echo "=== [$(date -u +%FT%TZ)] Running Phase 5 (R SKAT.example, ACAT, logistf & PRS) ==="
target/validation-venv/bin/python scripts/validation/run_rare_gwas_prs.py || echo "WARN: phase5 had failures"

echo "=== [$(date -u +%FT%TZ)] Running Phase 6a (aDNA, ancIBD, READ, qpDstat/f3) ==="
target/validation-venv/bin/python scripts/validation/run_adna_ancibd.py || echo "WARN: phase6a had failures"

echo "=== [$(date -u +%FT%TZ)] Running Phase 6b (x86_64 single-SHA re-benchmark) ==="
bash scripts/validation/run_xeon_rebench.sh benchmarks/validation/phase6b_xeon_rebench.json || echo "WARN: phase6b had failures"

target/validation-venv/bin/python scripts/validation/summarise_results.py || true
echo "=== [$(date -u +%FT%TZ)] ALL PHASES COMPLETE ==="
touch /tmp/hx_validation.done
