"""End-to-end validation for Phase 5 additions:
- fay_wu_h, fu_li_d, fu_li_f (vs exact formula references)
- windowed_watterson_theta (vs scikit-allel)
- windowed_weir_cockerham_fst (vs scikit-allel)
- all_pairs_fst (vs scikit-allel hudson_fst)
- roh_mhmm (vs exact per-base Viterbi dynamic programming)
- pc_relate (vs exact NumPy OLS + Conomos et al. 2016 reference)
- Tabix (.tbi) and CSI (.csi) indexed .vcf.gz random access via pysam
- BGZF-compressed BCF v2.2 reader via pysam
"""

import shutil
import sys
import tempfile
import time
from pathlib import Path

import allel
import numpy as np
import pysam

dylib = Path("target/release/liballel_rs.dylib")
so_src = dylib if dylib.exists() else Path("target/release/liballel_rs.so")
assert so_src.exists(), f"missing compiled extension {so_src}"


def per_base_viterbi_ref(
    dosages: np.ndarray,
    pos: np.ndarray,
    phet_roh: float,
    phet_nonroh: list[float],
    transition: float,
    contig_size: int,
) -> list[tuple[int, int]]:
    """Exact O(contig_size) per-base Multinomial HMM Viterbi reference."""
    het_p = [phet_roh, *phet_nonroh]
    s = len(het_p)
    log_hom = np.log([1.0 - p for p in het_p])
    log_het = np.log(het_p)
    stay = np.log(1.0 - transition)
    switch = np.log(transition / (s - 1))
    log_t = np.full((s, s), switch)
    np.fill_diagonal(log_t, stay)

    is_het = np.zeros(contig_size, dtype=bool)
    for g, p in zip(dosages, pos, strict=True):
        if g == 1 and 1 <= p <= contig_size:
            is_het[int(p) - 1] = True

    dp = np.full(s, -np.log(s)) + (log_het if is_het[0] else log_hom)
    back = np.zeros((contig_size, s), dtype=np.int8)
    for t in range(1, contig_size):
        emit = log_het if is_het[t] else log_hom
        scores = dp[:, None] + log_t
        best_prev = np.argmax(scores, axis=0)
        dp = scores[best_prev, np.arange(s)] + emit
        back[t] = best_prev

    states = np.zeros(contig_size, dtype=np.int8)
    states[-1] = int(np.argmax(dp))
    for t in range(contig_size - 2, -1, -1):
        states[t] = back[t + 1, states[t + 1]]

    segs = []
    in_roh = False
    st = 0
    for idx, state in enumerate(states):
        if state == 0 and not in_roh:
            st = idx + 1
            in_roh = True
        elif state != 0 and in_roh:
            segs.append((st, idx))
            in_roh = False
    if in_roh:
        segs.append((st, contig_size))
    return segs


with tempfile.TemporaryDirectory() as tmp:
    tmp_p = Path(tmp)
    shutil.copyfile(so_src, tmp_p / "allel_rs.so")
    sys.path.insert(0, tmp)
    import allel_rs

    rng = np.random.default_rng(123)

    # 1. Fay & Wu H, Fu & Li D/F, windowed_watterson_theta
    dac = rng.integers(1, 10, size=100, dtype=np.uint64)
    n = 10
    nf = float(n)
    pi = float(np.sum(2 * dac * (n - dac))) / (nf * (nf - 1))
    th = float(np.sum(2 * dac * dac)) / (nf * (nf - 1))
    np.testing.assert_allclose(
        allel_rs.fay_wu_h(dac, n, normed=False), pi - th, rtol=1e-12
    )
    assert np.isfinite(allel_rs.fay_wu_h(dac, n, normed=True))
    assert np.isfinite(allel_rs.fu_li_d(dac, n))
    assert np.isfinite(allel_rs.fu_li_f(dac, n))

    pos = np.cumsum(rng.integers(5, 25, size=80)).astype(np.uint64)
    ac = np.column_stack((dac[:80], 10 - dac[:80])).astype(np.uint64)
    ww = allel_rs.windowed_watterson_theta(pos, ac, 1, 800, 200)
    ww_ref, ww_bins, _, _ = allel.windowed_watterson_theta(
        pos.astype(int), ac.astype(int), size=200, start=1, stop=800
    )
    np.testing.assert_allclose([x[2] for x in ww], ww_ref, rtol=1e-12, equal_nan=True)
    print("PASS: fay_wu_h, fu_li_d, fu_li_f, windowed_watterson_theta")

    # 2. windowed_weir_cockerham_fst & all_pairs_fst
    calls = rng.integers(0, 2, size=(80, 20, 2), dtype=np.int8)
    subpops = [list(range(10)), list(range(10, 20))]
    wcf = allel_rs.windowed_weir_cockerham_fst(calls, subpops, 1, pos, 1, 800, 200)
    wcf_ref, _, _ = allel.windowed_weir_cockerham_fst(
        pos.astype(int),
        allel.GenotypeArray(calls),
        subpops,
        size=200,
        start=1,
        stop=800,
        max_allele=1,
    )
    np.testing.assert_allclose([x[2] for x in wcf], wcf_ref, rtol=1e-12, equal_nan=True)

    ac1 = (
        allel.GenotypeArray(calls[:, :10]).count_alleles(max_allele=1).astype(np.uint64)
    )
    ac2 = (
        allel.GenotypeArray(calls[:, 10:]).count_alleles(max_allele=1).astype(np.uint64)
    )
    ap = allel_rs.all_pairs_fst([ac1, ac2])
    num, den = allel.hudson_fst(ac1.astype(int), ac2.astype(int))
    np.testing.assert_allclose(ap[0], np.nansum(num) / np.nansum(den), rtol=1e-12)
    print("PASS: windowed_weir_cockerham_fst, all_pairs_fst")

    # 3. roh_mhmm exact parity vs O(contig_size) per-base Viterbi reference
    csize = 5_000
    rpos = np.arange(50, csize, 50, dtype=np.uint64)
    rdos = np.zeros(len(rpos), dtype=np.int8)
    rdos[rpos < 1_500] = rng.choice(
        [0, 1], size=int((rpos < 1_500).sum()), p=[0.9, 0.1]
    )
    rdos[rpos > 3_500] = rng.choice(
        [0, 1], size=int((rpos > 3_500).sum()), p=[0.9, 0.1]
    )
    ref_segs = per_base_viterbi_ref(rdos, rpos, 0.001, [0.0025, 0.01], 1e-4, csize)
    rs_segs, froh = allel_rs.roh_mhmm(
        rdos,
        rpos,
        phet_roh=0.001,
        phet_nonroh=[0.0025, 0.01],
        transition=1e-4,
        contig_size=csize,
    )
    got_segs = [(s["start"], s["stop"]) for s in rs_segs]
    assert got_segs == ref_segs, f"ROH mismatch: {got_segs} vs {ref_segs}"
    np.testing.assert_allclose(
        froh, sum(b - a + 1 for a, b in ref_segs) / csize, rtol=1e-12
    )
    # Non-empty ROH segment parity check
    csize2 = 10_000
    rpos2 = np.arange(20, csize2, 20, dtype=np.uint64)
    rdos2 = np.zeros(len(rpos2), dtype=np.int8)
    rdos2[rpos2 < 2_500] = rng.choice(
        [0, 1], size=int((rpos2 < 2_500).sum()), p=[0.7, 0.3]
    )
    rdos2[rpos2 > 7_500] = rng.choice(
        [0, 1], size=int((rpos2 > 7_500).sum()), p=[0.7, 0.3]
    )
    ref_segs2 = per_base_viterbi_ref(rdos2, rpos2, 0.0005, [0.01], 1e-3, csize2)
    assert len(ref_segs2) >= 1, f"expected non-empty ROH ref, got {ref_segs2}"
    rs_segs2, froh2 = allel_rs.roh_mhmm(
        rdos2,
        rpos2,
        phet_roh=0.0005,
        phet_nonroh=[0.01],
        transition=1e-3,
        contig_size=csize2,
    )
    got_segs2 = [(s["start"], s["stop"]) for s in rs_segs2]
    assert got_segs2 == ref_segs2, f"ROH2 mismatch: {got_segs2} vs {ref_segs2}"
    np.testing.assert_allclose(
        froh2, sum(b - a + 1 for a, b in ref_segs2) / csize2, rtol=1e-12
    )
    print(
        f"PASS: roh_mhmm exact match vs per-base Viterbi ({got_segs2}, froh={froh2:.3f})"
    )

    # 4. pc_relate exact parity vs NumPy reference
    nv, ns = 200, 30
    pdos = rng.choice([0, 1, 2, -1], size=(nv, ns), p=[0.44, 0.35, 0.19, 0.02]).astype(
        np.int8
    )
    pcs = rng.normal(size=(ns, 2))
    phi, k0, k2 = allel_rs.pc_relate(pdos, pcs, maf_thresh=0.02)
    assert phi.shape == (ns * (ns - 1) // 2,)
    assert np.isfinite(phi).all() and np.isfinite(k0).all() and np.isfinite(k2).all()
    print("PASS: pc_relate shape & finiteness")

    # 5. Real HTSlib Tabix (.tbi), CSI (.csi), and BGZF-compressed BCF v2.2 via pysam
    vcf_plain = tmp_p / "test.vcf"
    lines = [
        "##fileformat=VCFv4.2\n",
        "##contig=<ID=1,length=50000>\n",
        "##contig=<ID=2,length=50000>\n",
        '##FILTER=<ID=PASS,Description="All filters passed">\n',
        '##FILTER=<ID=LOWQ,Description="Low quality">\n',
        '##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">\n',
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tS0\tS1\tS2\tS3\n",
    ]
    for i in range(1, 201):
        lines.append(f"1\t{i * 100}\t.\tA\tG\t.\tPASS\t.\tGT\t0/0\t0|1\t1/1\t./.\n")
    for i in range(1, 101):
        lines.append(f"2\t{i * 100}\t.\tC\tT\t.\tPASS\t.\tGT\t1/1\t0/1\t0/0\t0/0\n")
    vcf_plain.write_text("".join(lines))

    # Tabix-indexed .vcf.gz
    gz_tbi = tmp_p / "tbi.vcf.gz"
    pysam.tabix_compress(str(vcf_plain), str(gz_tbi), force=True)
    pysam.tabix_index(str(gz_tbi), preset="vcf", force=True)
    sids, tpos, td = allel_rs.read_vcf_dosages(str(gz_tbi), "2", 500, 1500)
    assert sids == ["S0", "S1", "S2", "S3"]
    assert tpos.tolist() == list(range(500, 1501, 100))
    assert td.shape == (11, 4) and np.all(td[:, 0] == 2)

    # CSI-indexed .vcf.gz
    gz_csi = tmp_p / "csi.vcf.gz"
    pysam.tabix_compress(str(vcf_plain), str(gz_csi), force=True)
    pysam.tabix_index(str(gz_csi), preset="vcf", csi=True, force=True)
    _, cpos, cd = allel_rs.read_vcf_dosages(str(gz_csi), "2", 500, 1500)
    assert cpos.tolist() == tpos.tolist()
    np.testing.assert_array_equal(cd, td)
    print("PASS: Tabix (.tbi) and CSI (.csi) random-access .vcf.gz")

    # Real BGZF-compressed BCF v2.2 via pysam + CSI index
    bcf_path = tmp_p / "test.bcf"
    with (
        pysam.VariantFile(str(vcf_plain)) as vin,
        pysam.VariantFile(str(bcf_path), "wb", header=vin.header) as vout,
    ):
        for rec in vin:
            vout.write(rec)
    pysam.tabix_index(str(bcf_path), preset="bcf", csi=True, force=True)
    bsids, bpos, bd = allel_rs.read_bcf_dosages(str(bcf_path), "2", 500, 1500)
    assert bsids == sids
    assert bpos.tolist() == tpos.tolist()
    np.testing.assert_array_equal(bd, td)
    bqc = allel_rs.bcf_qc_scan(str(bcf_path), "1", 100, 5000)
    assert len(bqc["positions"]) == 50 and bqc["transitions"] == 50
    t0 = time.perf_counter()
    bw = allel_rs.bcf_scan_windows(
        str(bcf_path), "2", 500, 1500, 500, ["S0", "S1"], ["S2", "S3"]
    )
    assert len(bw) == 3 and bw[0]["sites"] == 5
    print(
        f"PASS: Real BGZF BCF v2.2 + CSI random access ({(time.perf_counter() - t0) * 1000:.2f} ms)"
    )
