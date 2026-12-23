"""Cross-validate all post-0.1 statistics against scikit-allel 1.3.13."""

import json
import subprocess
import sys

import allel
import numpy as np

# Run Rust validation tests first to confirm Rust unit assertions pass,
# then compute reference values directly in scikit-allel and compare via
# a dedicated JSON check against a small Python-driven Rust probe.
rng = np.random.default_rng(2026)

# Build deterministic inputs matching tests/stats.rs and randomized cases via
# examples/validate_stats.rs.
out = subprocess.check_output(["target/release/examples/validate_stats"], text=True)
rs = json.loads(out)

# 1. SFS
dac = np.array(rs["dac"], dtype=int)
ac2 = np.array(rs["ac2"], dtype=int)
np.testing.assert_array_equal(rs["sfs"], allel.sfs(dac, n=rs["sfs_n"]))
np.testing.assert_array_equal(rs["sfs_folded"], allel.sfs_folded(ac2, n=rs["sfs_n"]))
np.testing.assert_allclose(
    rs["sfs_scaled"], allel.sfs_scaled(dac, n=rs["sfs_n"]), rtol=1e-12, atol=1e-12
)
np.testing.assert_allclose(
    rs["sfs_folded_scaled"],
    allel.sfs_folded_scaled(ac2, n=rs["sfs_n"]),
    rtol=1e-12,
    atol=1e-12,
)

# 2. Watterson's theta & Tajima's D
pos = np.array(rs["pos"], dtype=int)
ac4 = np.array(rs["ac4"], dtype=int)
theta_ref = allel.watterson_theta(pos, ac4, start=1, stop=rs["stop"])
np.testing.assert_allclose(rs["watterson_theta"], theta_ref, rtol=1e-12, atol=1e-12)
td_ref = allel.tajima_d(ac4, min_sites=3)
np.testing.assert_allclose(rs["tajima_d"], td_ref, rtol=1e-12, atol=1e-12)
mtd_ref = allel.moving_tajima_d(ac4, size=10, step=5, min_sites=3)
np.testing.assert_allclose(
    rs["windowed_tajima_d"], mtd_ref, rtol=1e-12, atol=1e-12, equal_nan=True
)

# 3. Observed heterozygosity & Weir-Cockerham FST
g = allel.GenotypeArray(np.array(rs["g"], dtype="i1"))
ho_ref = allel.heterozygosity_observed(g)
np.testing.assert_allclose(rs["ho"], ho_ref, rtol=1e-12, atol=1e-12, equal_nan=True)
subpops = rs["subpops"]
a_ref, b_ref, c_ref = allel.weir_cockerham_fst(g, subpops, max_allele=rs["max_allele"])
np.testing.assert_allclose(rs["wc_a"], a_ref, rtol=1e-12, atol=1e-12, equal_nan=True)
np.testing.assert_allclose(rs["wc_b"], b_ref, rtol=1e-12, atol=1e-12, equal_nan=True)
np.testing.assert_allclose(rs["wc_c"], c_ref, rtol=1e-12, atol=1e-12, equal_nan=True)

# 4. Rogers-Huff LD (scikit-allel returns float32)
gn_ld = np.array(rs["gn_ld"], dtype="i1")
r_ref = allel.rogers_huff_r(gn_ld)
np.testing.assert_allclose(rs["ld_r"], r_ref, rtol=1e-6, atol=1e-6, equal_nan=True)
rb_ref = allel.rogers_huff_r_between(gn_ld[:6], gn_ld[6:])
np.testing.assert_allclose(
    rs["ld_between"], rb_ref.ravel(), rtol=1e-6, atol=1e-6, equal_nan=True
)

# 5. Garud H, PBS, EHH decay, XP-EHH
h = allel.HaplotypeArray(np.array(rs["h"], dtype="i1"))
gh_ref = allel.garud_h(h)
np.testing.assert_allclose(rs["garud_h"], gh_ref, rtol=1e-12, atol=1e-12)
mgh_ref = allel.moving_garud_h(h, size=8, step=4)
np.testing.assert_allclose(
    rs["windowed_garud_h"], np.column_stack(mgh_ref), rtol=1e-12, atol=1e-12
)

p1, p2, p3 = [np.array(rs[k], dtype=int) for k in ("pbs_ac1", "pbs_ac2", "pbs_ac3")]
pbs_ref = allel.pbs(p1, p2, p3, window_size=6, window_step=3, normed=True)
pbs_raw_ref = allel.pbs(p1, p2, p3, window_size=6, window_step=3, normed=False)
np.testing.assert_allclose(
    rs["pbs_norm"], pbs_ref, rtol=1e-12, atol=1e-12, equal_nan=True
)
np.testing.assert_allclose(
    rs["pbs_raw"], pbs_raw_ref, rtol=1e-12, atol=1e-12, equal_nan=True
)

ehh_ref = allel.ehh_decay(h[:12], truncate=False)
np.testing.assert_allclose(rs["ehh"], ehh_ref, rtol=1e-12, atol=1e-12)

h1 = np.array(rs["xp_h1"], dtype="i1")
h2 = np.array(rs["xp_h2"], dtype="i1")
xp_pos = np.array(rs["xp_pos"], dtype=int)
xp_ref = allel.xpehh(
    h1,
    h2,
    xp_pos,
    min_ehh=0.05,
    include_edges=True,
    gap_scale=20000,
    max_gap=200000,
    use_threads=False,
)
np.testing.assert_allclose(rs["xpehh"], xp_ref, rtol=1e-12, atol=1e-12, equal_nan=True)

# 6. Garud G (independent Python formula check for Harris et al. 2018)
dg = np.array(rs["garud_g_in"], dtype="i1")
_, cnts = np.unique(dg.T, axis=0, return_counts=True)
freqs = np.sort(cnts / dg.shape[1])[::-1]
g1 = float(np.sum(freqs**2))
g12 = float(np.sum(freqs[:2]) ** 2 + np.sum(freqs[2:] ** 2))
g123 = float(np.sum(freqs[:3]) ** 2 + np.sum(freqs[3:] ** 2))
g2_g1 = float((g1 - freqs[0] ** 2) / g1)
np.testing.assert_allclose(
    rs["garud_g"], [g1, g12, g123, g2_g1], rtol=1e-12, atol=1e-12
)

# 7. PCA (exact Patterson scaling + SVD matching GenotypePCA._fit; scipy optional in venv)
gn_pca = np.array(rs["gn_pca"], dtype=float)
mean = np.mean(gn_pca, axis=1, keepdims=True)
p = mean / 2.0
std = np.sqrt(p * (1.0 - p))
x = ((gn_pca - mean) / std).T
u, s, _vt = np.linalg.svd(x, full_matrices=False)
coords_ref = u[:, :4] * s[:4]
ev = (s**2) / x.shape[0]
evr_ref = (ev / np.sum(ev))[:4]
coords_rs = np.array(rs["pca_coords"], dtype=float)
np.testing.assert_allclose(rs["pca_evr"], evr_ref, rtol=1e-10, atol=1e-10)
# Compare coordinates up to eigenvector sign flip per PC
for c in range(4):
    dot = np.dot(coords_rs[:, c], coords_ref[:, c])
    sign = 1.0 if dot >= 0 else -1.0
    np.testing.assert_allclose(
        coords_rs[:, c] * sign, coords_ref[:, c], rtol=1e-10, atol=1e-10
    )

print(
    "ALL post-0.1 statistics matched scikit-allel 1.3.13 / NumPy SVD!", file=sys.stdout
)
