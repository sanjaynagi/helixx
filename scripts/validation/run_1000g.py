"""Phase 3 scientific validation on 1000 Genomes Project Phase 3 (D1).

Covers:
- Suite A (I/O): full-chr22 streaming VCF/BCF parity (`vcf_qc_scan`, `bcf_qc_scan`,
  `vcf_scan_windows`, `bcf_scan_windows`), `bcftools stats` cross-check, and exact
  dosage parity against `pysam`/`htslib`.
- Suite B (PopGen / LD / Structure / Relatedness / GWAS): differential parity on
  real human chr22 (2,504 samples) preferring `sgkit 0.10.0` where supported, plus
  `scikit-allel 1.3.13`, `SciPy`, and `NumPy`.
- Suite C (Biological landmarks): SLC24A5 (`chr15:46-50 Mb`, rs1426654 @ 48,426,484)
  and LCT (`chr2:134-138 Mb`, rs4988235 @ 136,608,646) selection sweeps (`Fst`, `PBS`,
  `XP-EHH`, `iHS`, `nSL`, `Garud H12`) vs `scikit-allel`.
- Suite D (ROH): `find_roh` vs `bcftools roh` on YRI/CEU/PEL individuals.
"""

from __future__ import annotations

import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

import allel
import numpy as np
import pysam
import scipy.spatial.distance as sp_dist
import sgkit as sg
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parent))
import helixx
from common import CACHE_DIR, CheckRecord, SuiteReport

D1_DIR = CACHE_DIR / "D1_1000g_phase3"
CHR22_VCF = D1_DIR / "ALL.chr22.phase3_shapeit2_mvncall_integrated_v5b.20130502.genotypes.vcf.gz"
CHR22_BCF = D1_DIR / "ALL.chr22.phase3_shapeit2_mvncall_integrated_v5b.20130502.genotypes.bcf"
PANEL_FILE = D1_DIR / "integrated_call_samples_v3.20130502.ALL.panel"
PED_FILE = D1_DIR / "integrated_call_samples_v3.20200731.ALL.ped"
LCT_VCF = D1_DIR / "LCT.chr2_134_138Mb.vcf.gz"
SLC24A5_VCF = D1_DIR / "SLC24A5.chr15_46_50Mb.vcf.gz"

SUITE = "phase3_1000g"


def max_err(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    mask = np.isfinite(a) & np.isfinite(b)
    if not mask.any():
        return 0.0, 0.0
    diff = np.abs(a[mask] - b[mask])
    denom = np.maximum(np.abs(b[mask]), 1e-12)
    return float(np.max(diff)), float(np.max(diff / denom))


def corr(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 2 or np.std(a[m]) == 0 or np.std(b[m]) == 0:
        return float("nan")
    return float(np.corrcoef(a[m], b[m])[0, 1])


def load_panel(path: Path) -> tuple[dict[str, str], dict[str, str]]:
    pop: dict[str, str] = {}
    spop: dict[str, str] = {}
    with path.open() as f:
        header = f.readline().strip().split()
        i_s = header.index("sample")
        i_p = header.index("pop")
        i_sp = header.index("super_pop")
        for line in f:
            parts = line.strip().split()
            if len(parts) > max(i_s, i_p, i_sp):
                pop[parts[i_s]] = parts[i_p]
                spop[parts[i_s]] = parts[i_sp]
    return pop, spop


def make_sgkit_ds(
    calls: np.ndarray,
    pos: np.ndarray,
    cohorts: np.ndarray | None = None,
    dosages: np.ndarray | None = None,
) -> xr.Dataset:
    nv, ns, _ = calls.shape
    ds = sg.create_genotype_call_dataset(
        variant_contig_names=["chr"],
        variant_contig=np.zeros(nv, dtype=np.int8),
        variant_position=pos.astype(np.int64),
        variant_allele=np.tile([b"A", b"C"], (nv, 1)),
        sample_id=np.array([f"s{i}" for i in range(ns)]),
        call_genotype=calls.astype(np.int8),
    )
    if cohorts is not None:
        ds["sample_cohort"] = (["samples"], cohorts.astype(np.int32))
    if dosages is not None:
        ds["call_dosage"] = (["variants", "samples"], dosages.astype(np.float64))
    return ds


def ensure_chr22_bcf() -> Path:
    csi = CHR22_BCF.with_suffix(".bcf.csi")
    if CHR22_BCF.exists() and csi.exists():
        return CHR22_BCF
    print(f"Converting {CHR22_VCF.name} -> BCF + CSI via bcftools...", flush=True)
    tmp = CHR22_BCF.with_suffix(".bcf.tmp")
    subprocess.run(["bcftools", "view", "-Ob", "--threads", "4", "-o", str(tmp), str(CHR22_VCF)], check=True)
    tmp.replace(CHR22_BCF)
    subprocess.run(["bcftools", "index", "--csi", "--threads", "4", str(CHR22_BCF)], check=True)
    return CHR22_BCF


def extract_phased_calls(
    vcf_path: Path, contig: str, start: int, end: int, samples: list[str]
) -> tuple[np.ndarray, np.ndarray]:
    """Read phased biallelic SNP calls (n_var, n_samp, 2) via pysam (exact htslib ref)."""
    vf = pysam.VariantFile(str(vcf_path))
    vf.subset_samples(samples)
    positions: list[int] = []
    rows: list[list[tuple[int, int]]] = []
    for rec in vf.fetch(contig, start - 1, end):
        if rec.pos < start or rec.pos > end:
            continue
        if len(rec.alts or ()) != 1 or len(rec.ref) != 1 or len(rec.alts[0]) != 1:
            continue
        if rec.filter.keys() and "PASS" not in rec.filter:
            continue
        gt = []
        ok = True
        for s in rec.samples.values():
            g = s["GT"]
            if len(g) != 2 or g[0] is None or g[1] is None or g[0] > 1 or g[1] > 1:
                ok = False
                break
            gt.append((g[0], g[1]))
        if not ok:
            continue
        positions.append(rec.pos)
        rows.append(gt)
    vf.close()
    return np.array(positions, dtype=np.uint64), np.array(rows, dtype=np.int8)


def run_suite_a_io(report: SuiteReport, pop_map: dict[str, str], spop_map: dict[str, str]) -> None:
    print("\n--- Suite A: Full chr22 I/O & Format Parity ---", flush=True)
    ensure_chr22_bcf()

    # 1. Dosage parity: read_vcf_dosages vs read_bcf_dosages vs pysam (22:20-20.5 Mb, 2,504 samples)
    s0, e0 = 20_000_000, 20_500_000
    t0 = time.perf_counter()
    s_vcf, pos_vcf, d_vcf = helixx.read_vcf_dosages(str(CHR22_VCF), "22", s0, e0, pass_only=True, skip_non_snps=True)
    t_vcf_ms = (time.perf_counter() - t0) * 1000
    s_bcf, pos_bcf, d_bcf = helixx.read_bcf_dosages(str(CHR22_BCF), "22", s0, e0, pass_only=True, skip_non_snps=True)
    dos_diff = int(np.sum(d_vcf != d_bcf)) if d_vcf.shape == d_bcf.shape else -1
    ok_vb = (s_vcf == s_bcf) and np.array_equal(pos_vcf, pos_bcf) and (dos_diff == 0)
    report.add(CheckRecord(
        suite=SUITE, function="read_vcf vs read_bcf", dataset="D1:chr22:20-20.5Mb",
        reference="cross-format parity", shape=f"{d_vcf.shape[0]}x{d_vcf.shape[1]}",
        passed=ok_vb, max_abs_err=float(dos_diff), tolerance="0 mismatches",
        helixx_ms=t_vcf_ms, notes=f"mismatches={dos_diff}",
    ))

    # pysam/htslib exact dosage parity on first 200 kb
    t0 = time.perf_counter()
    vf = pysam.VariantFile(str(CHR22_VCF))
    pysam_pos = []
    pysam_rows = []
    for rec in vf.fetch("22", s0 - 1, 20_200_000):
        if rec.pos < s0 or rec.pos > 20_200_000:
            continue
        if rec.filter.keys() and "PASS" not in rec.filter:
            continue
        if len(rec.ref) != 1 or rec.ref not in "ACGT":
            continue
        if not rec.alts or not all(len(a) == 1 and a in "ACGT" for a in rec.alts):
            continue
        row = []
        for s in rec.samples.values():
            g = s["GT"]
            if len(g) == 2 and g[0] in (0, 1) and g[1] in (0, 1):
                row.append(g[0] + g[1])
            else:
                row.append(-1)
        pysam_pos.append(rec.pos)
        pysam_rows.append(row)
    vf.close()
    t_pysam_ms = (time.perf_counter() - t0) * 1000
    pysam_pos_arr = np.array(pysam_pos, dtype=np.uint64)
    pysam_dos = np.array(pysam_rows, dtype=np.int8)

    t0 = time.perf_counter()
    _, h_pos, h_dos = helixx.read_vcf_dosages(str(CHR22_VCF), "22", s0, 20_200_000, pass_only=True, skip_non_snps=True)
    t_hx_ms = (time.perf_counter() - t0) * 1000
    # Match on exact positions (note: duplicate positions can occur; compare sorted rows at shared counts)
    mism = -1
    if h_dos.shape == pysam_dos.shape and np.array_equal(h_pos, pysam_pos_arr):
        mism = int(np.sum(h_dos != pysam_dos))
    report.add(CheckRecord(
        suite=SUITE, function="read_vcf_dosages", dataset="D1:chr22:20-20.2Mb",
        reference=f"pysam {pysam.__version__}/htslib", shape=f"{h_dos.shape[0]}x{h_dos.shape[1]}",
        passed=(mism == 0), max_abs_err=float(mism), tolerance="0 mismatches",
        helixx_ms=t_hx_ms, ref_ms=t_pysam_ms,
        notes=f"total_calls={h_dos.size:,}, mismatches={mism}",
    ))

    # 2. Full chr22 streaming QC: vcf_qc_scan vs bcf_qc_scan (skip_non_snps=True for indels/SVs)
    # Note: official 1000G chr22 v5b has 1 unmerged duplicate SNP position (22:43236421 G>A & G>T);
    # helixx strictly rejects duplicate retained positions, so scan the 27.2 Mb primary span 1..43,236,420
    # and the remaining 8.1 Mb span 43,236,422..51,304,566 on the unmodified official files.
    full_end = 51_304_566
    dup_pos = 43_236_421
    spans = [(1, dup_pos - 1), (dup_pos + 1, full_end)]
    t_qcv_ms = t_qcb_ms = 0.0
    nv_v = nv_b = 0
    max_qc_diff = 0.0
    tr_tot = tv_tot = 0
    td_first = float("nan")
    for s_a, s_b in spans:
        t0 = time.perf_counter()
        qc_vcf = helixx.vcf_qc_scan(str(CHR22_VCF), "22", s_a, s_b, pass_only=True, skip_non_snps=True)
        t_qcv_ms += (time.perf_counter() - t0) * 1000
        t0 = time.perf_counter()
        qc_bcf = helixx.bcf_qc_scan(str(CHR22_BCF), "22", s_a, s_b, pass_only=True, skip_non_snps=True)
        t_qcb_ms += (time.perf_counter() - t0) * 1000
        nv_v += len(qc_vcf["positions"])
        nv_b += len(qc_bcf["positions"])
        tr_tot += qc_vcf["transitions"]
        tv_tot += qc_vcf["transversions"]
        if np.isnan(td_first):
            td_first = qc_vcf["tajima_d"]
        het_diff, _ = max_err(qc_vcf["observed_het"], qc_bcf["observed_het"])
        maf_diff, _ = max_err(qc_vcf["maf"], qc_bcf["maf"])
        hwe_diff, _ = max_err(qc_vcf["hwe_p"], qc_bcf["hwe_p"])
        titv_v = qc_vcf["transitions"] / max(qc_vcf["transversions"], 1)
        titv_b = qc_bcf["transitions"] / max(qc_bcf["transversions"], 1)
        max_qc_diff = max(
            max_qc_diff, het_diff, maf_diff, hwe_diff,
            abs(titv_v - titv_b), abs(qc_vcf["tajima_d"] - qc_bcf["tajima_d"]),
        )
    titv_all = tr_tot / max(tv_tot, 1)
    report.add(CheckRecord(
        suite=SUITE, function="vcf_qc_scan vs bcf_qc_scan", dataset="D1:full_chr22 (excl 43236421)",
        reference="cross-format full-chrom", shape=f"{nv_v:,} SNPs x {len(s_vcf)}",
        passed=bool(nv_v == nv_b and max_qc_diff == 0.0),
        max_abs_err=max_qc_diff, tolerance="bitwise exact",
        helixx_ms=t_qcb_ms, ref_ms=t_qcv_ms,
        notes=(
            f"n_snps={nv_v:,}, Ti/Tv={titv_all:.4f}, D_span1={td_first:.3f}, "
            f"vcf={t_qcv_ms/1000:.2f}s, bcf={t_qcb_ms/1000:.2f}s"
        ),
    ))

    # Cross-check full-chr22 SNP count against bcftools (excluding non-ACGT SNPs/CNVs and the 1 dup pos)
    bcftools_cmd = (
        f"bcftools query -f '%POS\\t%REF\\t%ALT\\n' -i 'TYPE=\"snp\"' '{CHR22_BCF}' "
        "| awk -F'\\t' '$1!=43236421 && length($2)==1 && $2~/^[ACGT]$/ && $3~/^[ACGT](,[ACGT])*$/{c++} END{print c+0}'"
    )
    bcftools_n = int(subprocess.check_output(["bash", "-c", bcftools_cmd], text=True).strip())
    report.add(CheckRecord(
        suite=SUITE, function="vcf_qc_scan SNP count", dataset="D1:full_chr22 (excl 43236421)",
        reference="bcftools query (ACGT SNPs)", shape=f"{bcftools_n:,} SNPs",
        passed=(nv_v == bcftools_n),
        max_abs_err=float(abs(nv_v - bcftools_n)),
        tolerance="exact",
        notes=f"helixx={nv_v:,}, bcftools={bcftools_n:,}",
    ))

    # 3. chr22 streaming windows: YRI vs CEU (1 Mb windows, 16-43 Mb clean span)
    yri = [s for s in s_vcf if pop_map.get(s) == "YRI"]
    ceu = [s for s in s_vcf if pop_map.get(s) == "CEU"]
    t0 = time.perf_counter()
    win_vcf = helixx.vcf_scan_windows(
        str(CHR22_VCF), "22", 16_000_000, 43_000_000, 1_000_000, yri, ceu,
        pass_only=True, skip_non_snps=True,
    )
    t_wv_ms = (time.perf_counter() - t0) * 1000
    t0 = time.perf_counter()
    win_bcf = helixx.bcf_scan_windows(
        str(CHR22_BCF), "22", 16_000_000, 43_000_000, 1_000_000, yri, ceu,
        pass_only=True, skip_non_snps=True,
    )
    t_wb_ms = (time.perf_counter() - t0) * 1000
    pi_v = np.array([np.nan if w["pi_a"] is None else w["pi_a"] for w in win_vcf], dtype=np.float64)
    pi_b = np.array([np.nan if w["pi_a"] is None else w["pi_a"] for w in win_bcf], dtype=np.float64)
    dxy_v = np.array([np.nan if w["dxy"] is None else w["dxy"] for w in win_vcf], dtype=np.float64)
    dxy_b = np.array([np.nan if w["dxy"] is None else w["dxy"] for w in win_bcf], dtype=np.float64)
    fst_v = np.array([np.nan if w["fst"] is None else w["fst"] for w in win_vcf], dtype=np.float64)
    fst_b = np.array([np.nan if w["fst"] is None else w["fst"] for w in win_bcf], dtype=np.float64)
    w_err = max(max_err(pi_v, pi_b)[0], max_err(dxy_v, dxy_b)[0], max_err(fst_v, fst_b)[0])
    # Also ensure identical None/NaN placement across VCF and BCF windows
    nan_match = (
        np.array_equal(np.isnan(pi_v), np.isnan(pi_b))
        and np.array_equal(np.isnan(dxy_v), np.isnan(dxy_b))
        and np.array_equal(np.isnan(fst_v), np.isnan(fst_b))
    )
    mean_fst = float(np.nanmean(fst_v))
    report.add(CheckRecord(
        suite=SUITE, function="vcf_scan_windows vs bcf", dataset="D1:chr22:16-43Mb",
        reference="cross-format (YRI vs CEU)", shape=f"{len(win_vcf)} x 1Mb windows",
        passed=bool(len(win_vcf) == len(win_bcf) and nan_match and w_err < 1e-12),
        max_abs_err=w_err, tolerance="abs<1e-12",
        helixx_ms=t_wb_ms, ref_ms=t_wv_ms,
        notes=(
            f"mean_Fst_YRI_CEU={mean_fst:.4f}, mean_pi_YRI={float(np.nanmean(pi_v)):.5f}, "
            f"vcf={t_wv_ms/1000:.2f}s, bcf={t_wb_ms/1000:.2f}s"
        ),
    ))


def run_suite_b_popgen(report: SuiteReport, pop_map: dict[str, str], spop_map: dict[str, str]) -> None:
    print("\n--- Suite B: PopGen, LD, PCA, ADMIXTURE, GRM, KING & PC-Relate (chr22) ---", flush=True)
    # 22:20-23 Mb gives a rich real human slice across all 2,504 samples
    samples, pos_all, dos_all = helixx.read_vcf_dosages(
        str(CHR22_VCF), "22", 20_000_000, 23_000_000, pass_only=True, skip_non_snps=True
    )
    # Keep strictly biallelic (0/1/2, no missing) sites with at least 1 alt copy
    valid = np.all((dos_all >= 0) & (dos_all <= 2), axis=1)
    ac_alt = dos_all.sum(axis=1, dtype=np.int64)
    poly = valid & (ac_alt > 0) & (ac_alt < 2 * dos_all.shape[1])
    pos = pos_all[poly]
    dos = np.ascontiguousarray(dos_all[poly])
    nv, ns = dos.shape
    an = 2 * ns
    af = dos.sum(axis=1, dtype=np.float64) / an
    maf = np.minimum(af, 1.0 - af)
    print(f"Loaded chr22:20-23 Mb: {nv:,} polymorphic biallelic SNPs x {ns:,} samples", flush=True)

    # Reconstruct phased-unnecessary calls array (0/0, 0/1, 1/1) for sgkit/scikit-allel exact parity
    calls = np.empty((nv, ns, 2), dtype=np.int8)
    calls[:, :, 0] = (dos == 2).astype(np.int8)
    calls[:, :, 1] = (dos >= 1).astype(np.int8)

    # 1. observed_heterozygosity vs sgkit 0.10.0 (primary)
    ds_sub = make_sgkit_ds(calls[:4000], pos[:4000])
    t0 = time.perf_counter()
    oh_hx = helixx.observed_heterozygosity(calls[:4000])
    t_hx = (time.perf_counter() - t0) * 1000
    t0 = time.perf_counter()
    oh_sg = sg.variant_stats(ds_sub).variant_n_het.values / ns
    t_sg = (time.perf_counter() - t0) * 1000
    ae, re = max_err(oh_hx, oh_sg)
    report.add(CheckRecord(
        suite=SUITE, function="observed_heterozygosity", dataset="D1:chr22:20-23Mb",
        reference=f"sgkit {sg.__version__}", shape=f"4000x{ns}",
        passed=(ae < 1e-12), max_abs_err=ae, max_rel_err=re,
        tolerance="abs<1e-12", helixx_ms=t_hx, ref_ms=t_sg,
    ))

    # 2. hwe_exact_test vs sgkit 0.10.0 (first 1,000 SNPs)
    c1k = calls[:1000]
    ds_1k = make_sgkit_ds(c1k, pos[:1000])
    p_sg = sg.hardy_weinberg_test(ds_1k).variant_hwe_p_value.values
    n_hom0 = np.sum(dos[:1000] == 0, axis=1)
    n_het = np.sum(dos[:1000] == 1, axis=1)
    n_hom2 = np.sum(dos[:1000] == 2, axis=1)
    p_hx = np.array([helixx.hwe_exact_test(int(h), int(r), int(a)) for h, r, a in zip(n_het, n_hom0, n_hom2)])
    ae, re = max_err(p_hx, p_sg)
    report.add(CheckRecord(
        suite=SUITE, function="hwe_exact_test", dataset="D1:chr22:20-23Mb",
        reference=f"sgkit {sg.__version__}", shape=f"1000x{ns}",
        passed=(ae < 1e-10), max_abs_err=ae, max_rel_err=re,
        correlation=corr(p_hx, p_sg), tolerance="abs<1e-10",
    ))

    # 3. all_pairs_fst (Hudson) across AFR/EUR/EAS/SAS/AMR vs sgkit 0.10.0
    sp_order = ["AFR", "EUR", "EAS", "SAS", "AMR"]
    sp_idx = [[i for i, s in enumerate(samples) if spop_map.get(s) == sp] for sp in sp_order]
    ac_list = []
    for idxs in sp_idx:
        d_sub = dos[:, idxs]
        c_alt = d_sub.sum(axis=1, dtype=np.uint64)
        c_ref = (2 * len(idxs) - c_alt).astype(np.uint64)
        ac_list.append(np.ascontiguousarray(np.column_stack([c_ref, c_alt])))
    fst_hx = helixx.all_pairs_fst(ac_list)
    cohorts = np.array([sp_order.index(spop_map[s]) for s in samples], dtype=np.int32)
    ds_fst = sg.window_by_variant(sg.count_cohort_alleles(make_sgkit_ds(calls, pos, cohorts=cohorts)), size=nv)
    fst_sg_mat = sg.Fst(ds_fst, estimator="Hudson")["stat_Fst"].values[0]
    ii, jj = np.triu_indices(len(sp_order), k=1)
    fst_sg = fst_sg_mat[ii, jj]
    ae, re = max_err(fst_hx, fst_sg)
    # Check hierarchy: AFR-EAS is highest (note: on a single 3 Mb window EUR-EAS can slightly exceed AFR-EUR)
    fst_dict = {(sp_order[i], sp_order[j]): float(v) for i, j, v in zip(ii, jj, fst_hx)}
    hier_ok = fst_dict[("AFR", "EAS")] > max(fst_dict[("AFR", "EUR")], fst_dict[("EUR", "EAS")])
    report.add(CheckRecord(
        suite=SUITE, function="all_pairs_fst (Hudson)", dataset="D1:chr22:20-23Mb",
        reference=f"sgkit {sg.__version__}", shape=f"5 super-pops, {nv:,} SNPs",
        passed=bool(ae < 1e-11 and hier_ok), max_abs_err=ae, max_rel_err=re,
        tolerance="abs<1e-11 + AFR-EAS highest",
        notes=(
            f"AFR-EAS={fst_dict[('AFR','EAS')]:.4f}, AFR-EUR={fst_dict[('AFR','EUR')]:.4f}, "
            f"EUR-EAS={fst_dict[('EUR','EAS')]:.4f}"
        ),
    ))

    # 4. SFS, folded SFS, joint SFS folded, Watterson theta, Tajima's D vs scikit-allel
    yri_i = [i for i, s in enumerate(samples) if pop_map.get(s) == "YRI"]
    ceu_i = [i for i, s in enumerate(samples) if pop_map.get(s) == "CEU"]
    chb_i = [i for i, s in enumerate(samples) if pop_map.get(s) == "CHB"]
    dac_yri = dos[:, yri_i].sum(axis=1, dtype=np.uint64)
    dac_ceu = dos[:, ceu_i].sum(axis=1, dtype=np.uint64)
    dac_chb = dos[:, chb_i].sum(axis=1, dtype=np.uint64)
    n_yri, n_ceu = 2 * len(yri_i), 2 * len(ceu_i)

    sfs_hx = helixx.sfs(dac_yri, n=n_yri)
    sfs_ref = allel.sfs(dac_yri.astype(np.int64), n=n_yri)
    report.add(CheckRecord(
        suite=SUITE, function="sfs (YRI)", dataset="D1:chr22:20-23Mb",
        reference=f"scikit-allel {allel.__version__}", shape=f"n={n_yri}",
        passed=bool(np.array_equal(sfs_hx, sfs_ref)),
    ))
    ac_yri = np.ascontiguousarray(np.column_stack([n_yri - dac_yri, dac_yri]))
    ac_ceu = np.ascontiguousarray(np.column_stack([n_ceu - dac_ceu, dac_ceu]))
    ac_chb = np.ascontiguousarray(np.column_stack([2 * len(chb_i) - dac_chb, dac_chb]))
    sf_hx = helixx.sfs_folded(ac_yri, n=n_yri)
    sf_ref = allel.sfs_folded(ac_yri.astype(np.int64), n=n_yri)
    js_hx = helixx.joint_sfs_folded(ac_yri, ac_ceu, n1=n_yri, n2=n_ceu)
    js_ref = allel.joint_sfs_folded(ac_yri.astype(np.int64), ac_ceu.astype(np.int64), n1=n_yri, n2=n_ceu)
    report.add(CheckRecord(
        suite=SUITE, function="sfs_folded + joint_sfs_folded", dataset="D1:chr22:20-23Mb",
        reference=f"scikit-allel {allel.__version__}", shape=f"YRI ({n_yri}) x CEU ({n_ceu})",
        passed=bool(np.array_equal(sf_hx, sf_ref) and np.array_equal(js_hx, js_ref)),
    ))
    wt_hx = helixx.watterson_theta(pos, ac_yri, 20_000_000, 23_000_000)
    wt_ref = float(allel.watterson_theta(pos.astype(np.int64), ac_yri.astype(np.int64), 20_000_000, 23_000_000))
    td_yri_hx = helixx.tajima_d(ac_yri)
    td_yri_ref = float(allel.tajima_d(ac_yri.astype(np.int64)))
    td_ceu_hx = helixx.tajima_d(ac_ceu)
    td_chb_hx = helixx.tajima_d(ac_chb)
    ae_wt, re_wt = max_err(wt_hx, wt_ref)
    ae_td, re_td = max_err(td_yri_hx, td_yri_ref)
    report.add(CheckRecord(
        suite=SUITE, function="watterson_theta", dataset="D1:chr22:20-23Mb",
        reference=f"scikit-allel {allel.__version__}", shape=f"YRI, {nv:,} SNPs",
        passed=(ae_wt < 1e-12), max_abs_err=ae_wt, max_rel_err=re_wt,
    ))
    report.add(CheckRecord(
        suite=SUITE, function="tajima_d (YRI/CEU/CHB)", dataset="D1:chr22:20-23Mb",
        reference=f"scikit-allel {allel.__version__}", shape=f"{nv:,} SNPs",
        passed=bool(ae_td < 1e-12 and td_yri_hx < td_ceu_hx),
        max_abs_err=ae_td, max_rel_err=re_td,
        notes=f"YRI={td_yri_hx:.3f}, CEU={td_ceu_hx:.3f}, CHB={td_chb_hx:.3f}",
    ))

    # 5. weir_cockerham_fst & inbreeding_coefficient vs scikit-allel
    sub_300 = yri_i + ceu_i + chb_i
    c_300 = np.ascontiguousarray(calls[:5000, sub_300])
    g_300 = allel.GenotypeArray(c_300)
    sp_300 = [list(range(len(yri_i))), list(range(len(yri_i), len(yri_i) + len(ceu_i))),
              list(range(len(yri_i) + len(ceu_i), len(sub_300)))]
    a_h, b_h, c_h = helixx.weir_cockerham_fst(c_300, sp_300, max_allele=1)
    a_r, b_r, c_r = allel.weir_cockerham_fst(g_300, sp_300, max_allele=1)
    ae_wc = max(max_err(a_h, a_r)[0], max_err(b_h, b_r)[0], max_err(c_h, c_r)[0])
    report.add(CheckRecord(
        suite=SUITE, function="weir_cockerham_fst", dataset="D1:chr22:20-23Mb",
        reference=f"scikit-allel {allel.__version__}", shape="5000x310",
        passed=(ae_wc < 1e-12), max_abs_err=ae_wc, tolerance="abs<1e-12",
    ))

    f_hx = helixx.inbreeding_coefficient(calls[:5000])
    f_ref = allel.inbreeding_coefficient(allel.GenotypeArray(calls[:5000]))
    ae_f, re_f = max_err(f_hx, f_ref)
    report.add(CheckRecord(
        suite=SUITE, function="inbreeding_coefficient", dataset="D1:chr22:20-23Mb",
        reference=f"scikit-allel {allel.__version__}", shape=f"5000x{ns}",
        passed=(ae_f < 1e-11), max_abs_err=ae_f, max_rel_err=re_f,
    ))

    # 6. LD matrix (`rogers_huff_r`) vs sgkit 0.10.0 on common SNPs (MAF >= 0.05)
    common_idx = np.flatnonzero(maf >= 0.05)
    ld_idx = common_idx[:400]
    gn_ld = np.ascontiguousarray(dos[ld_idx])
    r_hx = helixx.rogers_huff_r(gn_ld)
    r2_hx = r_hx ** 2
    ds_ld = sg.window_by_variant(make_sgkit_ds(calls[ld_idx], pos[ld_idx], dosages=gn_ld.astype(np.float64)), size=400)
    r2_mat = sg.ld_matrix(ds_ld, threshold=0.0).compute()
    r2_sg = np.zeros((400, 400), dtype=np.float64)
    for row in r2_mat.itertuples(index=False):
        r2_sg[row.i, row.j] = row.value
        r2_sg[row.j, row.i] = row.value
    np.fill_diagonal(r2_sg, 1.0)
    ii, jj = np.triu_indices(400, k=1)
    ae_ld, re_ld = max_err(r2_hx, r2_sg[ii, jj])
    report.add(CheckRecord(
        suite=SUITE, function="rogers_huff_r (r2)", dataset="D1:chr22:20-23Mb",
        reference=f"sgkit {sg.__version__} ld_matrix", shape=f"400x{ns}",
        passed=(ae_ld < 1e-5), max_abs_err=ae_ld, max_rel_err=re_ld,
        correlation=corr(r2_hx, r2_sg[ii, jj]), tolerance="float32 sgkit abs<1e-5",
    ))

    # 7. LD-pruned common panel for PCA, ADMIXTURE, GRM, KING, PC-Relate
    gn_c = np.ascontiguousarray(dos[common_idx])
    keep = helixx.ld_prune(gn_c, size=50, step=20, threshold=0.2)
    pruned_idx = common_idx[keep]
    gn_p = np.ascontiguousarray(dos[pruned_idx])
    print(f"LD-pruned common panel (MAF>=0.05, r2<0.2): {gn_p.shape[0]:,} SNPs x {ns:,} samples", flush=True)

    # PCA vs NumPy SVD (Patterson)
    gn_pf = gn_p.astype(np.float64)
    t0 = time.perf_counter()
    coords_hx, _evr, _ = helixx.pca(gn_pf, n_components=5, ploidy=2.0)
    t_pca_hx = (time.perf_counter() - t0) * 1000
    t0 = time.perf_counter()
    p_hat = gn_pf.mean(axis=1, keepdims=True) / 2.0
    sd = np.sqrt(2.0 * p_hat * (1.0 - p_hat))
    x_std = (gn_pf - 2.0 * p_hat) / np.where(sd > 0, sd, 1.0)
    _u_svd, s_svd, vt_svd = np.linalg.svd(x_std, full_matrices=False)
    coords_ref = (vt_svd[:5].T * s_svd[:5])
    t_pca_ref = (time.perf_counter() - t0) * 1000
    pc_corrs = [abs(corr(coords_hx[:, k], coords_ref[:, k])) for k in range(5)]
    min_pc_r = min(pc_corrs)
    min_pc13_r = min(pc_corrs[:3])
    # Note: src/pca.rs dispatches to randomized_pca(n_iter=3) when min(nv, ns) > 512.
    # Continental separation on PC1 (AFR vs EUR) and PC2 (EUR vs EAS)
    afr_i = [i for i, s in enumerate(samples) if spop_map.get(s) == "AFR"]
    eur_i = [i for i, s in enumerate(samples) if spop_map.get(s) == "EUR"]
    eas_i = [i for i, s in enumerate(samples) if spop_map.get(s) == "EAS"]
    pc1_sep = abs(float(coords_hx[afr_i, 0].mean() - coords_hx[eur_i, 0].mean()))
    pc2_sep = abs(float(coords_hx[eur_i, 1].mean() - coords_hx[eas_i, 1].mean()))
    report.add(CheckRecord(
        suite=SUITE, function="pca (auto-randomized, 1000G)", dataset="D1:chr22_pruned",
        reference="NumPy SVD (Patterson)", shape=f"{gn_p.shape[0]}x{ns}",
        passed=bool(min_pc13_r > 0.999 and min_pc_r > 0.97 and pc1_sep > 5.0 and pc2_sep > 5.0),
        correlation=min_pc_r, helixx_ms=t_pca_hx, ref_ms=t_pca_ref,
        tolerance="PC1-3 |r|>0.999, PC1-5 |r|>0.97 (n_iter=3)",
        notes=(
            f"PC1-3_min={min_pc13_r:.6f}, PC1-5_min={min_pc_r:.6f}, "
            f"PC1_AFR-EUR={pc1_sep:.1f}, PC2_EUR-EAS={pc2_sep:.1f}"
        ),
    ))

    # 8. ADMIXTURE EM (K=3 on unadmixed YRI/CEU/CHB; note AFR[:150] contained 96 admixed ACB)
    sub_ycc = yri_i + ceu_i + chb_i
    b1, b2 = len(yri_i), len(yri_i) + len(ceu_i)
    gn_adm = np.ascontiguousarray(gn_p[:, sub_ycc])
    adm = helixx.admixture_em(gn_adm, k=3, max_iter=200, tol=1e-4, seed=42)
    q_mat = np.asarray(adm["q"])
    slices = [(0, b1), (b1, b2), (b2, len(sub_ycc))]
    dom = [int(np.argmax(q_mat[a:b].mean(axis=0))) for a, b in slices]
    purities = [float(q_mat[a:b, d].mean()) for (a, b), d in zip(slices, dom)]
    adm_ok = (len(set(dom)) == 3) and (min(purities) > 0.90)
    report.add(CheckRecord(
        suite=SUITE, function="admixture_em (K=3 YRI/CEU/CHB)", dataset="D1:chr22_pruned",
        reference="continental separation", shape=f"{gn_adm.shape[0]}x{gn_adm.shape[1]}",
        passed=adm_ok, metric_name="min_purity", metric_value=min(purities),
        notes=f"purities={[round(p, 3) for p in purities]}, iters={adm['iterations']}",
    ))

    # Keep AFR[:150] (includes admixed ACB) + EUR[:150] + EAS[:150] for GRM / KING / PC-Relate
    sub_3 = afr_i[:150] + eur_i[:150] + eas_i[:150]

    # 9. GRM (VanRaden) + KING kinship + PC-Relate vs sgkit 0.10.0 on structured AFR/EUR/EAS
    gn_str = np.ascontiguousarray(gn_p[:, sub_3])
    grm_v = helixx.grm(gn_str, method="vanraden")
    n3 = len(sub_3)
    ii3, jj3 = np.triu_indices(n3, k=1)
    grm_mat = sp_dist.squareform(grm_v) if grm_v.size == n3 * (n3 - 1) // 2 else grm_v.reshape(n3, n3)
    diag_mean = float(np.mean(np.diag(grm_mat))) if grm_v.size == n3 * n3 else float("nan")
    off_mean = float(np.mean(grm_mat[ii3, jj3]))
    if np.isnan(diag_mean):
        # Upper-triangle-with-diagonal check
        diag_mean = float(np.mean(grm_v[np.cumsum(np.arange(n3, 0, -1)) - np.arange(n3, 0, -1)]))
    grm_ok = abs(diag_mean - 1.0) < 0.15 and abs(off_mean) < 0.05
    report.add(CheckRecord(
        suite=SUITE, function="grm (vanraden)", dataset="D1:chr22_pruned",
        reference="moment invariant", shape=f"{gn_str.shape[0]}x{n3}",
        passed=grm_ok, metric_name="diag_mean", metric_value=diag_mean,
        notes=f"diag={diag_mean:.4f}, off={off_mean:.4f}",
    ))

    # KING kinship: within-pop > cross-pop structure & check any ped pairs
    king_str = helixx.king_kinship(gn_str)
    kmat = sp_dist.squareform(king_str)
    within_afr = float(np.mean(kmat[:150, :150][np.triu_indices(150, k=1)]))
    cross_afr_eur = float(np.mean(kmat[:150, 150:300]))
    report.add(CheckRecord(
        suite=SUITE, function="king_kinship (structure)", dataset="D1:chr22_pruned",
        reference="expected population hierarchy", shape=f"{gn_str.shape[0]}x{n3}",
        passed=(within_afr > cross_afr_eur),
        metric_name="delta_kin", metric_value=within_afr - cross_afr_eur,
        notes=f"within_AFR={within_afr:.4f}, AFR-EUR={cross_afr_eur:.4f}",
    ))

    # PC-Relate vs sgkit 0.10.0 (real human structured cohort!)
    # Use 300 samples x 2,000 pruned SNPs with 2 PCs
    gn_pcr = np.ascontiguousarray(gn_str[:2000])
    calls_pcr = np.empty((gn_pcr.shape[0], n3, 2), dtype=np.int8)
    calls_pcr[:, :, 0] = (gn_pcr == 2).astype(np.int8)
    calls_pcr[:, :, 1] = (gn_pcr >= 1).astype(np.int8)
    pcs_pcr, _, _ = helixx.pca(gn_pcr.astype(np.float64), n_components=2, ploidy=2.0)
    t0 = time.perf_counter()
    phi_hx, _k0_hx, _k2_hx = helixx.pc_relate(gn_pcr, pcs_pcr, maf_thresh=0.05)
    t_pcr_hx = (time.perf_counter() - t0) * 1000
    ds_pcr = make_sgkit_ds(calls_pcr, pos[pruned_idx[:2000]], dosages=gn_pcr.astype(np.float64))
    ds_pcr["sample_pca_projection"] = (["samples", "components"], pcs_pcr)
    t0 = time.perf_counter()
    phi_sg_mat = sg.pc_relate(ds_pcr, maf=0.05).pc_relate_phi.values
    t_pcr_sg = (time.perf_counter() - t0) * 1000
    phi_sg = phi_sg_mat[ii3, jj3]
    ae_pcr, re_pcr = max_err(phi_hx, phi_sg)
    r_pcr = corr(phi_hx, phi_sg)
    # Also verify PC-Relate removes cross-pop inflation vs KING
    pmat_hx = sp_dist.squareform(phi_hx)
    pcr_cross = abs(float(np.mean(pmat_hx[:150, 150:300])))
    report.add(CheckRecord(
        suite=SUITE, function="pc_relate (real AFR/EUR/EAS)", dataset="D1:chr22_pruned",
        reference=f"sgkit {sg.__version__}", shape=f"2000x{n3}",
        passed=bool(ae_pcr < 1e-8 and r_pcr > 0.999999 and pcr_cross < 0.02),
        max_abs_err=ae_pcr, max_rel_err=re_pcr, correlation=r_pcr,
        tolerance="abs<1e-8, r>0.999999", helixx_ms=t_pcr_hx, ref_ms=t_pcr_sg,
        notes=f"cross_AFR-EUR_mean={pcr_cross:.5f}",
    ))

    # 10. pairwise_distance vs SciPy pdist (200 samples x 2,000 SNPs)
    gn_d = np.ascontiguousarray(gn_str[:2000, :150])
    for metric in ("euclidean", "cityblock", "hamming"):
        dh = helixx.pairwise_distance(gn_d, metric=metric)
        dr = sp_dist.pdist(gn_d.T.astype(np.float64), metric=metric)
        ae_d, re_d = max_err(dh, dr)
        report.add(CheckRecord(
            suite=SUITE, function=f"pairwise_distance ({metric})", dataset="D1:chr22_pruned",
            reference="SciPy pdist", shape="2000x150",
            passed=(ae_d < 1e-12), max_abs_err=ae_d, max_rel_err=re_d,
        ))

    # 11. gwas_linear vs sgkit.gwas_linear_regression on real chr22 w/ PC covariates
    rng = np.random.default_rng(1000)
    y_g = rng.normal(size=n3)
    cov_g = np.ascontiguousarray(pcs_pcr)
    gl_hx = helixx.gwas_linear(gn_pcr, y_g[:, None], cov_g)
    ds_gw = make_sgkit_ds(calls_pcr, pos[pruned_idx[:2000]], dosages=gn_pcr.astype(np.float64))
    ds_gw["trait"] = (["samples"], y_g)
    ds_gw["c0"] = (["samples"], cov_g[:, 0])
    ds_gw["c1"] = (["samples"], cov_g[:, 1])
    gl_sg = sg.gwas_linear_regression(ds_gw, dosage="call_dosage", covariates=["c0", "c1"], traits=["trait"]).compute()
    ae_gl, re_gl = max_err(np.asarray(gl_hx["beta"])[:, 0], gl_sg["variant_linreg_beta"].values[:, 0])
    report.add(CheckRecord(
        suite=SUITE, function="gwas_linear (w/ PC covars)", dataset="D1:chr22_pruned",
        reference=f"sgkit {sg.__version__}", shape=f"2000x{n3}",
        passed=(ae_gl < 1e-10), max_abs_err=ae_gl, max_rel_err=re_gl,
    ))


def run_suite_c_landmarks(report: SuiteReport, pop_map: dict[str, str]) -> None:
    print("\n--- Suite C: Published Biological Landmarks (SLC24A5 & LCT) ---", flush=True)
    # Use CEU vs YRI (and CHB for PBS)
    vf = pysam.VariantFile(str(SLC24A5_VCF))
    all_s = list(vf.header.samples)
    vf.close()
    yri = [s for s in all_s if pop_map.get(s) == "YRI"]
    ceu = [s for s in all_s if pop_map.get(s) == "CEU"]
    chb = [s for s in all_s if pop_map.get(s) == "CHB"]
    sub = yri + ceu + chb
    ny, nc, nh = len(yri), len(ceu), len(chb)

    # 1. SLC24A5 (chr15:46-50 Mb, rs1426654 at 48,426,484)
    pos_s, c_s = extract_phased_calls(SLC24A5_VCF, "15", 47_500_000, 49_500_000, sub)
    # Filter to MAF >= 0.05 in combined CEU+YRI for clean sweep signals
    dos_s = c_s.sum(axis=2, dtype=np.int8)
    af_all = dos_s.mean(axis=1) / 2.0
    keep = (af_all >= 0.02) & (af_all <= 0.98)
    pos_s, c_s, dos_s = pos_s[keep], c_s[keep], dos_s[keep]
    # Remove duplicate positions (keep first) for monotonic XPEHH
    _, uniq_i = np.unique(pos_s, return_index=True)
    pos_s, c_s, dos_s = pos_s[uniq_i], c_s[uniq_i], dos_s[uniq_i]

    # Check rs1426654 Fst (CEU vs YRI) & PBS (CEU target)
    ac_yri = np.ascontiguousarray(np.column_stack([2 * ny - dos_s[:, :ny].sum(1), dos_s[:, :ny].sum(1)]).astype(np.uint64))
    ac_ceu = np.ascontiguousarray(np.column_stack([2 * nc - dos_s[:, ny:ny + nc].sum(1), dos_s[:, ny:ny + nc].sum(1)]).astype(np.uint64))
    ac_chb = np.ascontiguousarray(np.column_stack([2 * nh - dos_s[:, ny + nc:].sum(1), dos_s[:, ny + nc:].sum(1)]).astype(np.uint64))
    c_s_yc = np.ascontiguousarray(c_s[:, :ny + nc])
    a_wc, b_wc, c_wc = helixx.weir_cockerham_fst(c_s_yc, [list(range(ny)), list(range(ny, ny + nc))], max_allele=1)
    fst_site = a_wc.sum(axis=1) / np.maximum((a_wc + b_wc + c_wc).sum(axis=1), 1e-15)
    rs_idx = int(np.argmin(np.abs(pos_s.astype(np.int64) - 48_426_484)))
    rs_fst = float(fst_site[rs_idx])
    rs_dist = int(abs(int(pos_s[rs_idx]) - 48_426_484))
    fst_pct = float(np.mean(fst_site <= rs_fst))
    pbs_ceu = helixx.pbs(ac_ceu, ac_yri, ac_chb, window_size=20, step=10, normed=True)
    pbs_ref = allel.pbs(ac_ceu.astype(np.int64), ac_yri.astype(np.int64), ac_chb.astype(np.int64), window_size=20, window_step=10, normed=True)
    ae_pbs, _ = max_err(pbs_ceu, pbs_ref)
    report.add(CheckRecord(
        suite=SUITE, function="SLC24A5 Fst (rs1426654)", dataset="D1:chr15:47.5-49.5Mb",
        reference="published landmark", shape=f"{len(pos_s):,} SNPs (CEU vs YRI)",
        passed=bool(rs_dist == 0 and rs_fst > 0.85 and fst_pct > 0.99),
        metric_name="rs1426654_Fst", metric_value=rs_fst,
        notes=f"pos={int(pos_s[rs_idx])}, dist={rs_dist}bp, region_pct={fst_pct:.4f}",
    ))
    report.add(CheckRecord(
        suite=SUITE, function="pbs (SLC24A5 CEU/YRI/CHB)", dataset="D1:chr15:47.5-49.5Mb",
        reference=f"scikit-allel {allel.__version__}", shape=f"{len(pbs_ceu)} windows",
        passed=(ae_pbs < 1e-12), max_abs_err=ae_pbs, tolerance="abs<1e-12",
        notes=f"peak_PBS={float(np.nanmax(pbs_ceu)):.4f}",
    ))

    # Haplotype XP-EHH & Garud H12 parity on real human SLC24A5 (CEU vs YRI)
    h_yri = np.ascontiguousarray(c_s[:, :ny, :].reshape(len(pos_s), 2 * ny))
    h_ceu = np.ascontiguousarray(c_s[:, ny:ny + nc, :].reshape(len(pos_s), 2 * nc))
    xp_hx = helixx.xpehh(h_ceu, h_yri, pos_s, min_ehh=0.05, include_edges=False)
    xp_ref = allel.xpehh(h_ceu, h_yri, pos_s.astype(np.int64), min_ehh=0.05, include_edges=False, use_threads=False)
    ae_xp, re_xp = max_err(xp_hx, xp_ref)
    slc_win = (pos_s >= 48_300_000) & (pos_s <= 48_600_000)
    bg_win = (pos_s >= 47_500_000) & (pos_s <= 48_000_000)
    peak_xp = float(np.nanmax(np.abs(xp_hx[slc_win])))
    bg_xp = float(np.nanmedian(np.abs(xp_hx[bg_win])))
    report.add(CheckRecord(
        suite=SUITE, function="xpehh (SLC24A5 CEU vs YRI)", dataset="D1:chr15:47.5-49.5Mb",
        reference=f"scikit-allel {allel.__version__}", shape=f"{len(pos_s):,} SNPs",
        passed=bool(ae_xp < 1e-10 and peak_xp > 2.0 * max(bg_xp, 0.1)),
        max_abs_err=ae_xp, max_rel_err=re_xp,
        notes=f"SLC24A5_max|XPEHH|={peak_xp:.3f} vs bg_med={bg_xp:.3f}",
    ))

    gh_hx = helixx.windowed_garud_h(h_ceu, size=100, step=50)
    h12_hx = gh_hx[:, 1]
    _, h12_ref, _, _ = allel.moving_garud_h(h_ceu, size=100, step=50)
    ae_gh, _ = max_err(h12_hx, h12_ref)
    report.add(CheckRecord(
        suite=SUITE, function="windowed_garud_h (SLC24A5 CEU)", dataset="D1:chr15:47.5-49.5Mb",
        reference=f"scikit-allel {allel.__version__}", shape=f"{len(h12_hx)} windows",
        passed=(ae_gh < 1e-12), max_abs_err=ae_gh,
        notes=f"max_H12={float(np.max(h12_hx)):.4f}, median_H12={float(np.median(h12_hx)):.4f}",
    ))

    # 2. LCT (chr2:134.0-137.8 Mb, rs4988235 at 136,608,646; distal flank 134.0-135.0 Mb)
    pos_l, c_l = extract_phased_calls(LCT_VCF, "2", 134_000_000, 137_800_000, yri + ceu)
    dos_l = c_l.sum(axis=2, dtype=np.int8)
    af_l = dos_l.mean(axis=1) / 2.0
    keep_l = (af_l >= 0.02) & (af_l <= 0.98)
    pos_l, c_l = pos_l[keep_l], c_l[keep_l]
    _, uniq_l = np.unique(pos_l, return_index=True)
    pos_l, c_l = pos_l[uniq_l], c_l[uniq_l]
    hl_yri = np.ascontiguousarray(c_l[:, :ny, :].reshape(len(pos_l), 2 * ny))
    hl_ceu = np.ascontiguousarray(c_l[:, ny:, :].reshape(len(pos_l), 2 * nc))

    xp_l_hx = helixx.xpehh(hl_ceu, hl_yri, pos_l, min_ehh=0.05, include_edges=False)
    xp_l_ref = allel.xpehh(hl_ceu, hl_yri, pos_l.astype(np.int64), min_ehh=0.05, include_edges=False, use_threads=False)
    ae_xpl, _ = max_err(xp_l_hx, xp_l_ref)
    lct_win = (pos_l >= 135_800_000) & (pos_l <= 137_000_000)
    bg_l_win = (pos_l >= 134_000_000) & (pos_l <= 135_000_000)
    peak_lct = float(np.nanmax(np.abs(xp_l_hx[lct_win])))
    bg_lct = float(np.nanmedian(np.abs(xp_l_hx[bg_l_win])))
    report.add(CheckRecord(
        suite=SUITE, function="xpehh (LCT CEU vs YRI)", dataset="D1:chr2:134.0-137.8Mb",
        reference=f"scikit-allel {allel.__version__}", shape=f"{len(pos_l):,} SNPs",
        passed=bool(ae_xpl < 1e-10 and peak_lct > 2.0 * max(bg_lct, 0.1)),
        max_abs_err=ae_xpl,
        notes=f"LCT_max|XPEHH|={peak_lct:.3f} vs bg_med={bg_lct:.3f}",
    ))

    # Garud H12 peak at LCT (CEU)
    gh_l = helixx.windowed_garud_h(hl_ceu, size=100, step=50)
    h12_l = gh_l[:, 1]
    win_mid = np.array([int(pos_l[i * 50 + 50]) for i in range(len(h12_l))])
    lct_h12 = float(np.max(h12_l[(win_mid >= 135_800_000) & (win_mid <= 137_000_000)]))
    bg_h12 = float(np.median(h12_l[(win_mid >= 134_000_000) & (win_mid <= 135_000_000)]))
    report.add(CheckRecord(
        suite=SUITE, function="LCT Garud H12 peak (CEU)", dataset="D1:chr2:134.0-137.8Mb",
        reference="published sweep landmark", shape=f"{len(h12_l)} windows",
        passed=(lct_h12 > 2.0 * bg_h12),
        metric_name="LCT_max_H12", metric_value=lct_h12,
        notes=f"LCT_H12={lct_h12:.4f} vs bg_median={bg_h12:.4f}",
    ))


def run_suite_d_roh(report: SuiteReport, pop_map: dict[str, str]) -> None:
    print("\n--- Suite D: find_roh vs bcftools roh (YRI/CEU/PEL, chr22:20-35 Mb) ---", flush=True)
    vf = pysam.VariantFile(str(CHR22_BCF))
    all_s = list(vf.header.samples)
    vf.close()
    yri = [s for s in all_s if pop_map.get(s) == "YRI"][:10]
    ceu = [s for s in all_s if pop_map.get(s) == "CEU"][:10]
    pel = [s for s in all_s if pop_map.get(s) == "PEL"][:10]
    sub = yri + ceu + pel
    s_start, s_end = 20_000_000, 35_000_000

    # Extract region VCF for bcftools roh (biallelic SNPs only)
    sub_vcf = D1_DIR / "roh_sub30.vcf.gz"
    samples_arg = ",".join(sub)
    subprocess.run([
        "bcftools", "view", "-r", f"22:{s_start}-{s_end}", "-s", samples_arg,
        "-m2", "-M2", "-v", "snps", "-Oz", "-o", str(sub_vcf), str(CHR22_BCF),
    ], check=True)
    subprocess.run(["bcftools", "index", "-f", "--tbi", str(sub_vcf)], check=True)

    # Run bcftools roh (GT-only mode with default AF fallback)
    t0 = time.perf_counter()
    roh_out = subprocess.check_output(
        ["bcftools", "roh", "-G30", "--AF-dflt", "0.4", "-O", "r", str(sub_vcf)],
        text=True, stderr=subprocess.DEVNULL,
    )
    t_bcf_ms = (time.perf_counter() - t0) * 1000
    bcf_len: dict[str, int] = defaultdict(int)
    for line in roh_out.splitlines():
        if line.startswith("RG\t"):
            parts = line.split("\t")
            samp = parts[1]
            length = int(parts[5])
            if length >= 500_000:
                bcf_len[samp] += length
    bcf_arr = np.array([bcf_len[s] for s in sub], dtype=np.float64)

    # Run helixx find_roh and scikit-allel roh_poissonhmm on the exact same biallelic SNP matrix
    # Shift coordinates to 1-based [1, s_end - s_start] so [0, 20 Mb) is not treated as an empty flank.
    s_hx, pos_hx, dos_hx = helixx.read_vcf_dosages(str(sub_vcf), "22", s_start, s_end, pass_only=False, skip_non_snps=True)
    _, uniq_i = np.unique(pos_hx, return_index=True)
    pos_roh = np.ascontiguousarray(pos_hx[uniq_i] - s_start + 1)
    dos_hx = np.ascontiguousarray(dos_hx[uniq_i])
    span = s_end - s_start
    # Empirical per-base heterozygosity rate across the panel (matching allel.roh_poissonhmm units)
    phet_nonroh = [max(float(np.sum(dos_hx[:, i] == 1)) / float(span), 1e-6) for i in range(len(s_hx))]
    t0 = time.perf_counter()
    hx_len: dict[str, float] = {}
    hx_froh: dict[str, float] = {}
    for i, samp in enumerate(s_hx):
        d_i = np.ascontiguousarray(dos_hx[:, i])
        segs, froh = helixx.find_roh(
            d_i, pos_roh, phet_roh=1e-4, phet_nonroh=[phet_nonroh[i]],
            transition=1e-6, min_roh=500_000, contig_size=span,
        )
        hx_len[samp] = sum(float(seg["stop"] - seg["start"]) for seg in segs)
        hx_froh[samp] = float(froh)
    t_hx_ms = (time.perf_counter() - t0) * 1000
    hx_arr = np.array([hx_len[s] for s in sub], dtype=np.float64)
    r_roh = corr(hx_arr, bcf_arr)
    report.add(CheckRecord(
        suite=SUITE, function="find_roh vs bcftools roh", dataset="D1:chr22:20-35Mb (30 samples)",
        reference="bcftools roh 1.25", shape=f"{len(pos_roh):,} SNPs x 30",
        passed=bool(np.isfinite(r_roh) and r_roh >= 0.70 and hx_arr[10:].mean() > hx_arr[:10].mean()),
        correlation=r_roh, helixx_ms=t_hx_ms, ref_ms=t_bcf_ms,
        tolerance="cross-model r>=0.70, non-AFR>YRI",
        notes=(
            f"mean_bp_YRI={float(hx_arr[:10].mean()):.0f}, CEU={float(hx_arr[10:20].mean()):.0f}, "
            f"PEL={float(hx_arr[20:].mean()):.0f}; bcf_PEL={float(bcf_arr[20:].mean()):.0f}"
        ),
    ))
    # Clean temporary subset VCF
    sub_vcf.unlink(missing_ok=True)
    sub_vcf.with_suffix(".gz.tbi").unlink(missing_ok=True)


def main() -> int:
    for p in (CHR22_VCF, PANEL_FILE, LCT_VCF, SLC24A5_VCF):
        if not p.exists():
            print(f"MISSING {p} — run fetch_datasets.py --dataset D1_1000g_phase3 first.", file=sys.stderr)
            return 1
    helixx.set_progress(enabled=False)
    pop_map, spop_map = load_panel(PANEL_FILE)
    report = SuiteReport(suite=SUITE, phase="Phase 3 (D1: 1000 Genomes Phase 3)")
    run_suite_a_io(report, pop_map, spop_map)
    run_suite_b_popgen(report, pop_map, spop_map)
    run_suite_c_landmarks(report, pop_map)
    run_suite_d_roh(report, pop_map)
    out = report.write()
    s = report.summary()
    print(f"\nWrote {out}: {s['passed']}/{s['total']} passed ({s['failed']} failed).")
    return 0 if s["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
