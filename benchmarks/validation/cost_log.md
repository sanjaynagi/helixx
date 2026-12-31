# Scientific Validation Cloud Spend Log

**Hard cap:** `$10.00`  
**Local Apple M4 runs (Phases 1–2):** `$0.00`

| Date (UTC) | Phase | VM / Region | Machine type (Spot) | Wall time | Est. rate ($/hr) | Est. cost ($) | Cumulative ($) |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| 2026-12-31 | Phase 1–2 | Local Apple M4 | — | — | 0.00 | 0.00 | 0.00 |
| 2026-12-31 | Phase 3 (local) | Local Apple M4 | — | — | 0.00 | 0.00 | 0.00 |
| 2026-12-31 | Phases 3b, 5, 6a, 6b (Phase 4 auth-blocked) | `helixx-val-20261231` / `us-central1-a` | `n2-standard-16` (Spot) | 17m 43s (0.295 hr) | ~0.20 (incl. 60 GB pd-balanced) | ~0.06 | ~0.06 |
| 2026-12-31 | Biobank-scale (`2.5k→500k`) + Linux HTTPS rustls check | `helixx-bb-20261231` / `us-central1-a` | `n2-standard-16` (Spot) | 6m 20s (0.106 hr) | ~0.20 (incl. 60 GB pd-balanced) | ~0.02 | ~0.08 |
| 2026-12-31 | Biobank-scale v0.1.2 (`2.5k→1M` samples) | `helixx-bb2-20261231` / `us-central1-a` | `n2-standard-16` (Spot) | 4m 24s (0.073 hr) | ~0.20 (incl. 60 GB pd-balanced) | ~0.02 | ~0.10 |
| 2026-12-31 | 100B-genotype biobank (`1M×100k`, 5 workloads) | `helixx-100b-20261231` / `us-central1-a` | `n2-standard-16` (Spot) | 32m 33s (0.543 hr) | ~0.20 (incl. 80 GB pd-balanced) | ~0.11 | ~0.21 |
| 2026-12-31 | 100B-genotype v0.1.3 re-bench (`1M×100k`) | `helixx-100b-v013` / `us-central1-a` | `n2-standard-16` (Spot) | 24m 49s (0.414 hr) | ~0.20 (incl. 80 GB pd-balanced) | ~0.08 | ~0.29 |
| 2026-12-31 | Wave B v0.1.4 Xeon AVX2/AVX-512F tests & re-bench | `helixx-v014-xeon` / `us-central1-a` | `n2-standard-16` (Spot) | 20m 01s (0.334 hr) | ~0.20 (incl. 60 GB pd-balanced) | ~0.07 | ~0.36 |
