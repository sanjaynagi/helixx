# `helixx` Fuzz Targets

Standalone `cargo-fuzz` harness (excluded from the root crate build so stable CI stays unaffected).

## Running (requires nightly + `cargo-fuzz`)

```sh
rustup toolchain install nightly
cargo install cargo-fuzz

cargo +nightly fuzz run fuzz_intervals -- -max_total_time=60
cargo +nightly fuzz run fuzz_vcf       -- -max_total_time=60
cargo +nightly fuzz run fuzz_bcf       -- -max_total_time=60
cargo +nightly fuzz run fuzz_pgen      -- -max_total_time=60
```
