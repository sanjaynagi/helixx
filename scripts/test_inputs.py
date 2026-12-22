"""Validate and benchmark additional input formats (PLINK 1, VCF, VCF.GZ, VCF Zarr 0.4, Zarr v3)."""

import gzip
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path

import allel
import numpy as np
import zarr

dylib = Path("target/release/liballel_rs.dylib")
so_src = dylib if dylib.exists() else Path("target/release/liballel_rs.so")
assert so_src.exists(), f"missing compiled extension {so_src}"


def pack_bed(dosages: np.ndarray) -> bytes:
    """Pack (n_variants, n_samples) PLINK A1-count dosages into SNP-major .bed bytes."""
    # 0b00=homA1(2), 0b01=miss(-1), 0b10=het(1), 0b11=homA2(0)
    lut = np.full(4, 0b01, dtype=np.uint8)
    # map (d + 1): -1->0, 0->1, 1->2, 2->3
    lut[0] = 0b01
    lut[1] = 0b11
    lut[2] = 0b10
    lut[3] = 0b00
    n_var, n_samp = dosages.shape
    pad = (-n_samp) % 4
    codes = lut[np.clip(dosages + 1, 0, 3)]
    if pad:
        codes = np.pad(codes, ((0, 0), (0, pad)), constant_values=0)
    codes = codes.reshape(n_var, -1, 4)
    packed = (
        codes[:, :, 0]
        | (codes[:, :, 1] << 2)
        | (codes[:, :, 2] << 4)
        | (codes[:, :, 3] << 6)
    ).astype(np.uint8)
    return b"\x6c\x1b\x01" + packed.tobytes()


def write_vcz_v3(src_v2: Path, dst_v3: Path) -> None:
    """Copy a VCF Zarr v2 store into a real Zarr v3 store via zarr-python 3."""
    src = zarr.open_group(src_v2, mode="r")
    dst = zarr.open_group(dst_v3, mode="w", zarr_format=3)
    dst.attrs.update(dict(src.attrs))
    for name in src.array_keys():
        arr = src[name]
        data = arr[:]
        if arr.dtype == object:
            data = np.asarray(data, dtype=str)
        dst.create_array(
            name=name,
            data=data,
            chunks=arr.chunks,
            fill_value=arr.fill_value if arr.dtype != object else "",
        )


def median_ms(fn, reps=7, warmup=1) -> float:
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t0) * 1000.0)
    times.sort()
    return times[len(times) // 2]


with tempfile.TemporaryDirectory() as tmp:
    tmp_p = Path(tmp)
    target = tmp_p / "allel_rs.so"
    shutil.copyfile(so_src, target)
    sys.path.insert(0, tmp)
    import allel_rs

    # 1. VCF Zarr 0.4 compatibility
    v04 = tmp_p / "tiny_04.vcz"
    shutil.copytree("tests/tiny.vcz", v04)
    zattrs = v04 / ".zattrs"
    attrs = json.loads(zattrs.read_text())
    attrs["vcf_zarr_version"] = "0.4"
    zattrs.write_text(json.dumps(attrs))
    w_v05 = allel_rs.scan_windows(
        "tests/tiny.vcz", "1", 1, 100, 100, ["s0", "s1"], ["s2", "s3", "s4"]
    )
    w_v04 = allel_rs.scan_windows(
        str(v04), "1", 1, 100, 100, ["s0", "s1"], ["s2", "s3", "s4"]
    )
    assert w_v04 == w_v05, f"v0.4 mismatch: {w_v04} vs {w_v05}"
    print("PASS: VCF Zarr 0.4 compatibility")

    # 2. Real Zarr v3 compatibility
    v3 = tmp_p / "tiny_v3.vcz"
    write_vcz_v3(Path("tests/tiny.vcz"), v3)
    w_v3 = allel_rs.scan_windows(
        str(v3), "1", 1, 100, 100, ["s0", "s1"], ["s2", "s3", "s4"]
    )
    assert w_v3 == w_v05, f"Zarr v3 mismatch: {w_v3} vs {w_v05}"
    qc_v3 = allel_rs.qc_scan(str(v3), "1", 1, 100)
    qc_v2 = allel_rs.qc_scan("tests/tiny.vcz", "1", 1, 100)
    assert list(qc_v3["positions"]) == list(qc_v2["positions"])
    np.testing.assert_allclose(qc_v3["maf"], qc_v2["maf"], equal_nan=True)
    _, dpos_v3, dmat_v3 = allel_rs.load_dosages(str(v3), "1", 1, 100)
    _, dpos_v2, dmat_v2 = allel_rs.load_dosages("tests/tiny.vcz", "1", 1, 100)
    np.testing.assert_array_equal(dpos_v3, dpos_v2)
    np.testing.assert_array_equal(dmat_v3, dmat_v2)
    print("PASS: Zarr v3 compatibility (scan_windows, qc_scan, load_dosages)")

    # 3. PLINK 1 & VCF / VCF.GZ correctness + benchmark (10,000 variants x 500 samples)
    rng = np.random.default_rng(7)
    n_var, n_samp = 10_000, 500
    dos = rng.choice(
        [0, 1, 2, -1], size=(n_var, n_samp), p=[0.45, 0.35, 0.18, 0.02]
    ).astype(np.int8)
    pos = np.arange(1, n_var + 1, dtype=np.uint64) * 10
    sids = [f"S{i}" for i in range(n_samp)]
    pop_a = sids[: n_samp // 2]
    pop_b = sids[n_samp // 2 :]

    plink_prefix = tmp_p / "bench"
    (tmp_p / "bench.fam").write_text(
        "".join(f"F{i} {s} 0 0 1 -9\n" for i, s in enumerate(sids))
    )
    (tmp_p / "bench.bim").write_text(
        "".join(f"1 rs{i} 0.0 {p} G A\n" for i, p in enumerate(pos))
    )
    (tmp_p / "bench.bed").write_bytes(pack_bed(dos))

    gt_str = np.array(["./.", "0/0", "0/1", "1/1"])
    header = (
        "##fileformat=VCFv4.2\n"
        '##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">\n'
        + "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\t"
        + "\t".join(sids)
        + "\n"
    )
    vcf_lines = [header]
    for i in range(n_var):
        row = "\t".join(gt_str[dos[i] + 1])
        vcf_lines.append(f"1\t{pos[i]}\trs{i}\tA\tG\t.\tPASS\t.\tGT\t{row}\n")
    vcf_text = "".join(vcf_lines)
    vcf_path = tmp_p / "bench.vcf"
    vcf_path.write_text(vcf_text)
    vcf_gz_path = tmp_p / "bench.vcf.gz"
    with gzip.open(vcf_gz_path, "wb", compresslevel=1) as fh:
        fh.write(vcf_text.encode())

    # Correctness cross-checks across PLINK, VCF, VCF.GZ, and scikit-allel
    _, p_pos, p_dos = allel_rs.read_plink_dosages(
        str(plink_prefix), "1", 1, int(pos[-1])
    )
    _, v_pos, v_dos = allel_rs.read_vcf_dosages(str(vcf_path), "1", 1, int(pos[-1]))
    _, g_pos, g_dos = allel_rs.read_vcf_dosages(str(vcf_gz_path), "1", 1, int(pos[-1]))
    np.testing.assert_array_equal(p_pos, pos)
    np.testing.assert_array_equal(p_dos, dos)
    np.testing.assert_array_equal(v_pos, pos)
    np.testing.assert_array_equal(v_dos, dos)
    np.testing.assert_array_equal(g_pos, pos)
    np.testing.assert_array_equal(g_dos, dos)

    cs_ref = allel.read_vcf(str(vcf_gz_path), fields=["calldata/GT"])
    gt_ref = allel.GenotypeArray(cs_ref["calldata/GT"])
    ref_dos = np.where(gt_ref.is_called(), gt_ref.to_n_alt(), -1).astype(np.int8)
    np.testing.assert_array_equal(p_dos, ref_dos)

    pw = allel_rs.plink_scan_windows(
        str(plink_prefix), "1", 1, int(pos[-1]), int(pos[-1]), pop_a, pop_b
    )
    vw = allel_rs.vcf_scan_windows(
        str(vcf_path), "1", 1, int(pos[-1]), int(pos[-1]), pop_a, pop_b
    )
    assert pw == vw
    print("PASS: PLINK 1, VCF, VCF.GZ match scikit-allel exactly (10,000 x 500)")

    end = int(pos[-1])
    t_plink_dos = median_ms(
        lambda: allel_rs.read_plink_dosages(str(plink_prefix), "1", 1, end)
    )
    t_plink_win = median_ms(
        lambda: allel_rs.plink_scan_windows(
            str(plink_prefix), "1", 1, end, end, pop_a, pop_b
        )
    )
    t_vcf_dos = median_ms(lambda: allel_rs.read_vcf_dosages(str(vcf_path), "1", 1, end))
    t_vcfgz_dos = median_ms(
        lambda: allel_rs.read_vcf_dosages(str(vcf_gz_path), "1", 1, end)
    )
    t_py_vcf = median_ms(
        lambda: allel.read_vcf(str(vcf_path), fields=["calldata/GT"]), reps=3
    )
    t_py_vcfgz = median_ms(
        lambda: allel.read_vcf(str(vcf_gz_path), fields=["calldata/GT"]), reps=3
    )
    print("BENCH (10,000 x 500 diploid, 5M genotypes, median ms):")
    print(f"  allel-rs PLINK dosages: {t_plink_dos:.2f} ms")
    print(f"  allel-rs PLINK windows: {t_plink_win:.2f} ms")
    print(f"  allel-rs VCF dosages:   {t_vcf_dos:.2f} ms")
    print(f"  allel-rs VCF.GZ dosages:{t_vcfgz_dos:.2f} ms")
    print(f"  scikit-allel read_vcf:  {t_py_vcf:.2f} ms ({t_py_vcf / t_vcf_dos:.2f}x)")
    print(
        f"  scikit-allel read_vcf.gz:{t_py_vcfgz:.2f} ms ({t_py_vcfgz / t_vcfgz_dos:.2f}x)"
    )
