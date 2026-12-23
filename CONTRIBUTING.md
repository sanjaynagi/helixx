# Contributing to helixx

Thanks for your interest in contributing! The ethos of **helixx** is to build the most performant CPU library for population and statistical genetics without compromising scientific correctness.

## Prerequisites

- **Rust** ≥ 1.88 (`rustfmt` and `clippy` components)
- **Python** ≥ 3.10 with `maturin`, `numpy`, and (optionally) `dask[array]`, `scikit-allel`, `ruff`

## Common Commands

```sh
# Format & lint across feature matrices
cargo fmt --check
cargo clippy --features cli,cloud --all-targets -- -D warnings
cargo clippy --features python --lib -- -D warnings
cargo clippy --no-default-features -- -D warnings

# Run Rust tests
cargo test --release --features cli,cloud
cargo test --no-default-features

# Build & install the Python wheel
maturin build --release --out target/wheels
pip install --force-reinstall target/wheels/helixx-*.whl

# Python reference checks & lint
python scripts/test_python.py
ruff check python scripts
```

## Guidelines

1. **Scientific correctness first**: validate numerical changes against independent mathematical definitions or established reference implementations (`scikit-allel`, `sgkit`, `PLINK 2`, `tskit`, `ancIBD`).
2. **Credit prior art**: every published method should cite first author, paper title, and DOI in its docstring, and note any reference implementation it derives from.
3. **Keep core zero-dependency**: pure numerical code in `src/` should continue compiling with `--no-default-features`.
4. **Document `unsafe`**: every `unsafe` block should include a brief `// SAFETY:` comment explaining the upheld invariants.
5. **Measure performance changes**: include before/after reproducible timings when optimizing hot paths (CPU arch, compiler flags, input shape, and median over repeated runs), and append an entry to `benchmarks/optimizations.jsonl` (powers `benchmarks/timeline.html`).
