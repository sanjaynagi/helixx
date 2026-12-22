"""Cross-validate iHS, nSL, xpNSL, haplotype diversity, joint SFS, HW/F_IS, and LD pruning."""

import json
import subprocess

import allel
import numpy as np

rs = json.loads(
    subprocess.check_output(
        ["target/release/examples/bench_ibis_kit", "validate"], text=True
    )
)

h1 = np.array(rs["h1"], dtype="i1")
h2 = np.array(rs["h2"], dtype="i1")
pos = np.array(rs["pos"], dtype=int)

np.testing.assert_allclose(
    rs["ihs"],
    allel.ihs(h1, pos, min_maf=0.05, include_edges=True, use_threads=False),
    rtol=1e-12,
    atol=1e-12,
    equal_nan=True,
)
np.testing.assert_allclose(
    rs["nsl"],
    allel.nsl(h1, use_threads=False),
    rtol=1e-12,
    atol=1e-12,
    equal_nan=True,
)
np.testing.assert_allclose(
    rs["xpnsl"],
    allel.xpnsl(h1, h2, use_threads=False),
    rtol=1e-12,
    atol=1e-12,
    equal_nan=True,
)
np.testing.assert_allclose(
    rs["hd"], allel.haplotype_diversity(h1), rtol=1e-12, atol=1e-12
)
np.testing.assert_allclose(
    rs["mhd"],
    allel.moving_haplotype_diversity(h1, size=8, step=4),
    rtol=1e-12,
    atol=1e-12,
)
np.testing.assert_allclose(
    rs["std_z"],
    allel.standardize(np.array(rs["nsl"], dtype=float)),
    rtol=1e-12,
    atol=1e-12,
    equal_nan=True,
)

dac1, dac2 = np.array(rs["dac1"], dtype=int), np.array(rs["dac2"], dtype=int)
ac1, ac2 = np.array(rs["ac1"], dtype=int), np.array(rs["ac2"], dtype=int)
np.testing.assert_array_equal(
    np.array(rs["js"]).reshape(rs["js_shape"]),
    allel.joint_sfs(dac1, dac2, n1=6, n2=6),
)
np.testing.assert_array_equal(
    np.array(rs["jf"]).reshape(rs["jf_shape"]),
    allel.joint_sfs_folded(ac1, ac2, n1=6, n2=6),
)
np.testing.assert_array_equal(
    np.array(rs["jfs"]).reshape(rs["js_shape"]),
    allel.joint_sfs_scaled(dac1, dac2, n1=6, n2=6),
)
np.testing.assert_array_equal(
    np.array(rs["jffs"]).reshape(rs["jf_shape"]),
    allel.joint_sfs_folded_scaled(ac1, ac2, n1=6, n2=6),
)

g = allel.GenotypeArray(np.array(rs["g"], dtype="i1"))
np.testing.assert_allclose(
    rs["fis"],
    allel.inbreeding_coefficient(g),
    rtol=1e-12,
    atol=1e-12,
    equal_nan=True,
)

gn_ld = np.array(rs["gn_ld"], dtype="i1")
np.testing.assert_array_equal(
    rs["unlinked"],
    allel.locate_unlinked(gn_ld, size=6, step=3, threshold=0.2),
)

print(
    "ALL new selection, joint SFS, HW, and LD pruning stats matched scikit-allel 1.3.13!"
)
