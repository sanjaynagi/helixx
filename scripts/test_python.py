"""End-to-end test for PyO3 Python bindings (`helixx`).

Build first with:
  PYO3_PYTHON="$(pwd)/.venv/bin/python" \\
  RUSTFLAGS="-C link-arg=-undefined -C link-arg=dynamic_lookup" \\
  cargo build --release --features python --lib
"""

import shutil
import sys
import tempfile
from pathlib import Path

import allel
import numpy as np

import contextlib

if "--installed" in sys.argv:
    import helixx

    cm = contextlib.nullcontext()
else:
    dylib = Path("target/release/libhelixx.dylib")
    so_src = dylib if dylib.exists() else Path("target/release/libhelixx.so")
    assert so_src.exists(), f"missing compiled extension {so_src}"
    cm = tempfile.TemporaryDirectory()

with cm as tmp:
    if tmp is not None:
        target = Path(tmp) / "helixx.so"
        shutil.copyfile(so_src, target)
        sys.path.insert(0, tmp)
        import helixx

    rng = np.random.default_rng(42)

    # 1. SFS / Watterson / Tajima
    dac = rng.integers(0, 11, size=40, dtype=np.uint64)
    np.testing.assert_array_equal(
        helixx.sfs(dac, n=10), allel.sfs(dac.astype(int), n=10)
    )
    ac2 = np.column_stack((dac, 10 - dac)).astype(np.uint64)
    np.testing.assert_array_equal(
        helixx.sfs_folded(ac2, n=10), allel.sfs_folded(ac2.astype(int), n=10)
    )
    ac2_b = np.column_stack((10 - dac, dac)).astype(np.uint64)
    np.testing.assert_array_equal(
        helixx.joint_sfs_folded(ac2, ac2_b, n1=10, n2=10),
        allel.joint_sfs_folded(ac2.astype(int), ac2_b.astype(int), n1=10, n2=10),
    )
    pos = np.cumsum(rng.integers(50, 200, size=40)).astype(np.uint64)
    np.testing.assert_allclose(
        helixx.watterson_theta(pos, ac2, 1, int(pos[-1])),
        allel.watterson_theta(
            pos.astype(int), ac2.astype(int), start=1, stop=int(pos[-1])
        ),
        rtol=1e-12,
    )
    np.testing.assert_allclose(
        helixx.windowed_tajima_d(ac2, 10, 5, min_sites=3),
        allel.moving_tajima_d(ac2.astype(int), size=10, step=5, min_sites=3),
        rtol=1e-12,
        equal_nan=True,
    )

    # 2. Genotype / HW / WC FST
    g = rng.integers(0, 2, size=(15, 20, 2), dtype=np.int8)
    ga = allel.GenotypeArray(g)
    np.testing.assert_allclose(
        helixx.observed_heterozygosity(g),
        allel.heterozygosity_observed(ga),
        rtol=1e-12,
    )
    np.testing.assert_allclose(
        helixx.inbreeding_coefficient(g),
        allel.inbreeding_coefficient(ga),
        rtol=1e-12,
        equal_nan=True,
    )
    assert helixx.hwe_exact_test(0, 50, 50) < 1e-20
    a, b, c = helixx.weir_cockerham_fst(g, [list(range(10)), list(range(10, 20))], 1)
    ar, br, cr = allel.weir_cockerham_fst(
        ga, [list(range(10)), list(range(10, 20))], max_allele=1
    )
    np.testing.assert_allclose(a, ar, rtol=1e-12, equal_nan=True)
    np.testing.assert_allclose(b, br, rtol=1e-12, equal_nan=True)
    np.testing.assert_allclose(c, cr, rtol=1e-12, equal_nan=True)

    # 3. LD
    gn = ga.to_n_alt().astype(np.int8)
    np.testing.assert_allclose(
        helixx.rogers_huff_r(gn), allel.rogers_huff_r(gn), rtol=1e-6, atol=1e-6
    )
    np.testing.assert_array_equal(
        helixx.ld_prune(gn, size=6, step=3, threshold=0.2),
        allel.locate_unlinked(gn, size=6, step=3, threshold=0.2),
    )

    # 4. Selection (Garud H/G, PBS, EHH, XP-EHH, iHS, nSL, xpNSL)
    h1 = rng.integers(0, 2, size=(20, 14), dtype=np.int8)
    h2 = rng.integers(0, 2, size=(20, 14), dtype=np.int8)
    hpos = np.cumsum(rng.integers(500, 1500, size=20)).astype(np.uint64)
    np.testing.assert_allclose(
        helixx.windowed_garud_h(h1, 8, 4),
        np.column_stack(allel.moving_garud_h(h1, size=8, step=4)),
        rtol=1e-12,
    )
    assert helixx.windowed_garud_g(gn, 6, 3).shape[1] == 4
    np.testing.assert_allclose(helixx.ehh_decay(h1), allel.ehh_decay(h1), rtol=1e-12)
    np.testing.assert_allclose(
        helixx.xpehh(h1, h2, hpos, include_edges=True),
        allel.xpehh(h1, h2, hpos.astype(int), include_edges=True, use_threads=False),
        rtol=1e-12,
        equal_nan=True,
    )
    np.testing.assert_allclose(
        helixx.ihs(h1, hpos, include_edges=True),
        allel.ihs(h1, hpos.astype(int), include_edges=True, use_threads=False),
        rtol=1e-12,
        equal_nan=True,
    )
    np.testing.assert_allclose(
        helixx.nsl(h1), allel.nsl(h1, use_threads=False), rtol=1e-12, equal_nan=True
    )
    np.testing.assert_allclose(
        helixx.xpnsl(h1, h2),
        allel.xpnsl(h1, h2, use_threads=False),
        rtol=1e-12,
        equal_nan=True,
    )

    # 5. PCA
    gnf = gn.astype(np.float64)
    coords, evr, comps = helixx.pca(gnf, n_components=4)
    assert coords.shape == (20, 4) and evr.shape == (4,) and comps.shape == (4, 15)

    # 6. Distance, GRM, KING kinship, IBIS
    assert helixx.pairwise_distance(gn, "euclidean").shape == (20 * 19 // 2,)
    assert helixx.king_kinship(gn).shape == (20 * 19 // 2,)
    # Validate VanRaden and Yang GRMs against exact NumPy matrix formulas
    gn_grm = gn.copy()
    gn_grm[0, 0] = -1  # test missing-value mean imputation
    gf = gn_grm.astype(np.float64)
    mask = gn_grm >= 0
    called = mask.sum(axis=1)
    mean = np.where(mask, gf, 0.0).sum(axis=1) / called
    p = mean / 2.0
    var = 2.0 * p * (1.0 - p)
    poly = var > 0
    z = np.where(mask[poly], gf[poly] - mean[poly, None], 0.0)
    vr_ref = (z.T @ z) / var[poly].sum()
    w = z / np.sqrt(var[poly, None])
    yang_ref = (w.T @ w) / poly.sum()
    np.testing.assert_allclose(
        helixx.grm(gn_grm, "vanraden"), vr_ref, rtol=1e-12, atol=1e-12
    )
    np.testing.assert_allclose(
        helixx.grm(gn_grm, "yang"), yang_ref, rtol=1e-12, atol=1e-12
    )
    twins = np.zeros((512, 2), dtype=np.int8)
    twins[:, 0] = rng.integers(0, 3, size=512, dtype=np.int8)
    twins[:, 1] = twins[:, 0]
    tpos = np.arange(1, 513, dtype=np.uint64) * 5000
    segs = helixx.find_ibd(twins, tpos, min_len_bp=1_000_000, min_snps=256)
    assert any(s["kind"] == "IBD2" for s in segs)

    # 7. Admixture
    f2 = helixx.patterson_f2(ac2, ac2_b)
    np.testing.assert_allclose(
        f2, allel.patterson_f2(ac2.astype(int), ac2_b.astype(int)), rtol=1e-12
    )

    # 8. Streaming VCF Zarr (scan_windows, qc_scan, load_dosages)
    wins = helixx.scan_windows(
        "tests/tiny.vcz", "1", 1, 100000, 100000, ["s0", "s1"], ["s2", "s3", "s4"]
    )
    assert len(wins) == 1 and wins[0]["sites"] == 4
    qc = helixx.qc_scan("tests/tiny.vcz", "1", 1, 100)
    assert list(qc["positions"]) == [1, 4, 5, 10]
    assert len(qc["sample_ids"]) == 5
    sids, dpos, dmat = helixx.read_vcz_dosages(
        "tests/tiny.vcz", "1", 1, 100, ["s0", "s1", "s2"]
    )
    assert sids == ["s0", "s1", "s2"]
    assert dpos.tolist() == [1, 4, 5, 10]
    assert dmat.shape == (4, 3)
    np.testing.assert_array_equal(dmat[0], [0, 1, 2])

print("ALL PyO3 Python bindings passed end-to-end checks against scikit-allel!")
