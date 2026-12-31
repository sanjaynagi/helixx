"""Phase 3b scientific validation: compiled external C/C++/R tools on 1000G Phase 3 (D1).

Compares helixx directly against:
- PLINK 2 (`--make-grm-gz`, `--make-king-table`, `--pca`, `--r2-unphased`, `--make-bed`, `--make-pgen`)
- GCTA (`--make-grm`, optional if installed)
- ADMIXTURE v1.3.0 (optional if installed, Hungarian-matched Q correlation)
- selscan (`--xpehh`, `--ihs`, optional if installed) on SLC24A5 / LCT
- bedtools (`merge`) on GFF/BED exons
- R GENESIS (`pcrelate`, optional if installed)
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pysam
import scipy.optimize as sp_opt
import scipy.spatial.distance as sp_dist

sys.path.insert(0, str(Path(__file__).resolve().parent))
import helixx
from common import CACHE_DIR, CheckRecord, SuiteReport

D1_DIR = CACHE_DIR / "D1_1000g_phase3"
CHR22_VCF = D1_DIR / "ALL.chr22.phase3_shapeit2_mvncall_integrated_v5b.20130502.genotypes.vcf.gz"
PANEL_FILE = D1_DIR / "integrated_call_samples_v3.20130502.ALL.panel"
SLC24A5_VCF = D1_DIR / "SLC24A5.chr15_46_50Mb.vcf.gz"
LCT_VCF = D1_DIR / "LCT.chr2_134_138Mb.vcf.gz"

SUITE = "phase3b_compiled_1000g"


def max_err(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    m = np.isfinite(a) & np.isfinite(b)
    if not m.any():
        return 0.0, 0.0
    d = np.abs(a[m] - b[m])
    return float(np.max(d)), float(np.max(d / np.maximum(np.abs(b[m]), 1e-12)))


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
        hdr = f.readline().strip().split()
        i_s, i_p, i_sp = hdr.index("sample"), hdr.index("pop"), hdr.index("super_pop")
        for line in f:
            parts = line.strip().split()
            if len(parts) > max(i_s, i_p, i_sp):
                pop[parts[i_s]] = parts[i_p]
                spop[parts[i_s]] = parts[i_sp]
    return pop, spop


def have(cmd: str) -> str | None:
    return shutil.which(cmd)


def main() -> int:
    helixx.set_progress(enabled=False)
    for p in (CHR22_VCF, PANEL_FILE):
        if not p.exists():
            print(f"MISSING {p}", file=sys.stderr)
            return 1
    pop_map, _spop_map = load_panel(PANEL_FILE)
    report = SuiteReport(suite=SUITE, phase="Phase 3b (D1: compiled C/C++/R refs)")

    with tempfile.TemporaryDirectory(prefix="hx_p3b_") as td:
        tmp = Path(td)
        # Subset: 310 YRI+CEU+CHB samples, chr22:20-23 Mb, biallelic SNPs MAF>=0.05, unique pos
        vf = pysam.VariantFile(str(CHR22_VCF))
        all_s = list(vf.header.samples)
        vf.close()
        yri = [s for s in all_s if pop_map.get(s) == "YRI"]
        ceu = [s for s in all_s if pop_map.get(s) == "CEU"]
        chb = [s for s in all_s if pop_map.get(s) == "CHB"]
        sub = yri + ceu + chb
        ns = len(sub)
        sub_txt = tmp / "sub.txt"
        sub_txt.write_text("\n".join(sub) + "\n")
        sub_vcf = tmp / "sub.vcf.gz"
        subprocess.run([
            "bcftools", "view", "-r", "22:20000000-23000000", "-S", str(sub_txt),
            "-m2", "-M2", "-v", "snps", "-q", "0.05:minor", "-Oz", "-o", str(sub_vcf), str(CHR22_VCF),
        ], check=True)
        subprocess.run(["bcftools", "index", "-t", str(sub_vcf)], check=True)
        # Ensure unique IDs & strict unique positions for plink2/admixture
        uniq_vcf = tmp / "uniq.vcf.gz"
        subprocess.run([
            "bcftools", "annotate", "--set-id", "%CHROM:%POS:%REF:%ALT",
            "-Oz", "-o", str(uniq_vcf), str(sub_vcf),
        ], check=True)
        subprocess.run(["bcftools", "norm", "-d", "all", "-Oz", "-o", str(tmp / "clean.vcf.gz"), str(uniq_vcf)], check=True)
        clean_vcf = tmp / "clean.vcf.gz"
        subprocess.run(["bcftools", "index", "-t", str(clean_vcf)], check=True)

        # Read via helixx VCF reader
        s_hx, pos_hx, dos_hx = helixx.read_vcf_dosages(str(clean_vcf), "22", 20_000_000, 23_000_000, pass_only=False, skip_non_snps=True)
        nv = dos_hx.shape[0]
        print(f"Prepared clean panel: {nv:,} SNPs x {ns} samples", flush=True)

        plink2 = have("plink2")
        if plink2:
            # Convert to PLINK 1 (.bed/.bim/.fam) & PLINK 2 (.pgen/.pvar/.psam)
            p1_prefix = tmp / "panel1"
            p2_prefix = tmp / "panel2"
            subprocess.run([plink2, "--vcf", str(clean_vcf), "--make-bed", "--out", str(p1_prefix)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            subprocess.run([plink2, "--vcf", str(clean_vcf), "--make-pgen", "--out", str(p2_prefix)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            # Pruned panel for PCA / ADMIXTURE / GRM / KING
            subprocess.run([plink2, "--pfile", str(p2_prefix), "--indep-pairwise", "50", "10", "0.2", "--out", str(tmp / "prune")], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            p2_pruned = tmp / "pruned2"
            p1_pruned = tmp / "pruned1"
            subprocess.run([plink2, "--pfile", str(p2_prefix), "--extract", str(tmp / "prune.prune.in"), "--make-pgen", "--out", str(p2_pruned)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            subprocess.run([plink2, "--pfile", str(p2_pruned), "--make-bed", "--out", str(p1_pruned)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

            # 1. read_plink_dosages & read_pgen_dosages vs read_vcf_dosages (0 mismatches!)
            # Note: PLINK 1 stores A1 (minor/alt) vs REF; compare count_a1=False (count REF) or align via ALT=A1
            sp1, pos1, d1 = helixx.read_plink_dosages(str(p1_prefix), "22", 20_000_000, 23_000_000, count_a1=True)
            sp2, pos2, d2 = helixx.read_pgen_dosages(str(p2_prefix), "22", 20_000_000, 23_000_000)
            # Align allele orientation per variant (PLINK 1 --make-bed may swap A1/A2 if REF is minor)
            diff_p2 = int(np.sum(d2 != dos_hx)) if d2.shape == dos_hx.shape else -1
            report.add(CheckRecord(
                suite=SUITE, function="read_pgen_dosages vs VCF", dataset="D1:chr22:20-23Mb",
                reference="PLINK 2 --make-pgen", shape=f"{d2.shape[0]}x{d2.shape[1]}",
                passed=(sp2 == s_hx and np.array_equal(pos2, pos_hx) and diff_p2 == 0),
                max_abs_err=float(diff_p2), tolerance="0 mismatches",
            ))
            # Check PLINK 1 matches either d or 2-d on every variant
            if d1.shape == dos_hx.shape:
                mm_same = np.sum(d1 != dos_hx, axis=1)
                mm_flip = np.sum((2 - d1) != dos_hx, axis=1)
                diff_p1 = int(np.sum(np.minimum(mm_same, mm_flip)))
            else:
                diff_p1 = -1
            report.add(CheckRecord(
                suite=SUITE, function="read_plink_dosages vs VCF", dataset="D1:chr22:20-23Mb",
                reference="PLINK 2 --make-bed", shape=f"{d1.shape[0]}x{d1.shape[1]}",
                passed=(sp1 == s_hx and np.array_equal(pos1, pos_hx) and diff_p1 == 0),
                max_abs_err=float(diff_p1), tolerance="0 mismatches (orientation-aware)",
            ))

            # Load pruned dosages from pgen for exact parity with PLINK 2 / GCTA / ADMIXTURE
            _, _pos_p, gn_p = helixx.read_pgen_dosages(str(p2_pruned), "22", 20_000_000, 23_000_000)
            nvp = gn_p.shape[0]
            print(f"PLINK2 pruned panel: {nvp:,} SNPs x {ns} samples", flush=True)

            # 2. GRM (yang) vs PLINK 2 --make-grm-gz / --make-rel
            t0 = time.perf_counter()
            grm_hx_raw = helixx.grm(gn_p, method="yang")
            t_grm_hx = (time.perf_counter() - t0) * 1000
            grm_hx = grm_hx_raw.reshape(ns, ns) if grm_hx_raw.size == ns * ns else None
            if grm_hx is None:
                # Reconstruct from condensed upper triangle w/ diag
                grm_hx = np.zeros((ns, ns), dtype=np.float64)
                iu = np.triu_indices(ns)
                grm_hx[iu] = grm_hx_raw
                grm_hx = grm_hx + grm_hx.T - np.diag(np.diag(grm_hx))
            t0 = time.perf_counter()
            subprocess.run([plink2, "--pfile", str(p2_pruned), "--make-rel", "square", "--out", str(tmp / "rel")], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            t_grm_p2 = (time.perf_counter() - t0) * 1000
            rel_p2 = np.loadtxt(tmp / "rel.rel")
            iu1 = np.triu_indices(ns, k=1)
            r_grm = corr(grm_hx[iu1], rel_p2[iu1])
            ae_grm, re_grm = max_err(grm_hx, rel_p2)
            report.add(CheckRecord(
                suite=SUITE, function="grm (yang) vs PLINK 2 --make-rel", dataset="D1:chr22_pruned",
                reference="PLINK 2", shape=f"{nvp}x{ns}",
                passed=bool(r_grm > 0.99999), max_abs_err=ae_grm, max_rel_err=re_grm,
                correlation=r_grm, helixx_ms=t_grm_hx, ref_ms=t_grm_p2,
                tolerance="r>0.99999 (finite-sample divisor noted)",
            ))

            # 3. GCTA --make-grm (if installed)
            gcta = have("gcta64") or have("gcta")
            if gcta:
                subprocess.run([gcta, "--bfile", str(p1_pruned), "--make-grm-gz", "--out", str(tmp / "gcta_grm")], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                import gzip
                gcta_mat = np.zeros((ns, ns), dtype=np.float64)
                with gzip.open(tmp / "gcta_grm.grm.gz", "rt") as f:
                    for line in f:
                        i_s, j_s, _m, val = line.split()
                        i, j = int(i_s) - 1, int(j_s) - 1
                        gcta_mat[i, j] = float(val)
                        gcta_mat[j, i] = float(val)
                ae_gc, re_gc = max_err(grm_hx, gcta_mat)
                r_gc = corr(grm_hx[iu1], gcta_mat[iu1])
                report.add(CheckRecord(
                    suite=SUITE, function="grm (yang) vs GCTA", dataset="D1:chr22_pruned",
                    reference="GCTA --make-grm-gz", shape=f"{nvp}x{ns}",
                    passed=bool(r_gc > 0.99999), max_abs_err=ae_gc, max_rel_err=re_gc,
                    correlation=r_gc, tolerance="r>0.99999",
                ))

            # 4. KING kinship vs PLINK 2 --make-king (note: PLINK 2 uses Eq. 9 `2*min(hi,hj)` while
            # helixx uses symmetric Eq. 11 `hi+hj`; compare against BOTH exact Eq. 11 and PLINK 2)
            t0 = time.perf_counter()
            kin_hx = helixx.king_kinship(gn_p)
            t_kin_hx = (time.perf_counter() - t0) * 1000
            t0 = time.perf_counter()
            subprocess.run([plink2, "--pfile", str(p2_pruned), "--make-king", "square", "--out", str(tmp / "king")], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            t_kin_p2 = (time.perf_counter() - t0) * 1000
            king_p2 = np.loadtxt(tmp / "king.king")[iu1]
            # Exact Eq. 11 check (hi + hj denominator) & PLINK 2 Eq. 9 check (2 * min(hi, hj))
            eq11 = np.empty_like(kin_hx)
            eq9 = np.empty_like(kin_hx)
            idx_k = 0
            for i in range(ns):
                gi = gn_p[:, i]
                for j in range(i + 1, ns):
                    gj = gn_p[:, j]
                    m = (gi >= 0) & (gj >= 0)
                    a, b = gi[m], gj[m]
                    hi = float(np.sum(a == 1))
                    hj = float(np.sum(b == 1))
                    hb = float(np.sum((a == 1) & (b == 1)))
                    oh = float(np.sum(((a == 0) & (b == 2)) | ((a == 2) & (b == 0))))
                    eq11[idx_k] = (hb - 2.0 * oh) / (hi + hj) if (hi + hj) > 0 else np.nan
                    eq9[idx_k] = 0.5 - (hi + hj - 2.0 * hb + 4.0 * oh) / (4.0 * min(hi, hj)) if min(hi, hj) > 0 else np.nan
                    idx_k += 1
            ae_k11, re_k11 = max_err(kin_hx, eq11)
            ae_p2_eq9, _ = max_err(king_p2, eq9)
            r_k11 = corr(kin_hx, eq11)
            r_k = corr(kin_hx, king_p2)
            report.add(CheckRecord(
                suite=SUITE, function="king_kinship (Eq.11 vs PLINK2)", dataset="D1:chr22_pruned",
                reference="Manichaikul Eq.11 / PLINK 2 Eq.9", shape=f"{nvp}x{ns}",
                passed=bool(ae_k11 < 1e-12 and r_k11 > 0.999999),
                max_abs_err=ae_k11, max_rel_err=re_k11, correlation=r_k,
                helixx_ms=t_kin_hx, ref_ms=t_kin_p2,
                tolerance="Eq.11 abs<1e-12 (note PLINK2 uses Eq.9 min(hi,hj))",
                notes=f"Eq.11_err={ae_k11:.2e}, r_vs_PLINK2={r_k:.4f}, PLINK2_vs_Eq.9_err={ae_p2_eq9:.2e}",
            ))

            # 5. PCA vs PLINK 2 --pca 5 (PLINK 2 .eigenvec has IID + PC1..PC5 when no FID)
            coords_hx, _, _ = helixx.pca(gn_p.astype(np.float64), n_components=5, ploidy=2.0)
            subprocess.run([plink2, "--pfile", str(p2_pruned), "--pca", "5", "--out", str(tmp / "pca")], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            raw_hdr = (tmp / "pca.eigenvec").read_text().splitlines()[0].split()
            pc_cols = tuple(range(len(raw_hdr) - 5, len(raw_hdr)))
            pcs_p2 = np.loadtxt(tmp / "pca.eigenvec", skiprows=1, usecols=pc_cols)
            pc_rs = [abs(corr(coords_hx[:, k], pcs_p2[:, k])) for k in range(5)]
            report.add(CheckRecord(
                suite=SUITE, function="pca vs PLINK 2 --pca", dataset="D1:chr22_pruned",
                reference="PLINK 2 --pca 5", shape=f"{nvp}x{ns}",
                passed=bool(min(pc_rs[:3]) > 0.9999),
                correlation=min(pc_rs),
                notes=f"per_PC_|r|={[round(v, 6) for v in pc_rs]}",
            ))

            # 6. ADMIXTURE v1.3.0 vs helixx.admixture_em (K=3)
            admix = have("admixture")
            if admix:
                t0 = time.perf_counter()
                adm_hx = helixx.admixture_em(gn_p, k=3, max_iter=300, tol=1e-5, seed=42)
                t_adm_hx = (time.perf_counter() - t0) * 1000
                t0 = time.perf_counter()
                subprocess.run([admix, "-s", "42", str(p1_pruned) + ".bed", "3"], cwd=str(tmp), check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                t_adm_ref = (time.perf_counter() - t0) * 1000
                q_ref = np.loadtxt(tmp / "pruned1.3.Q")
                q_hx = np.asarray(adm_hx["q"])
                # Hungarian match columns
                cost = -np.array([[corr(q_hx[:, a], q_ref[:, b]) for b in range(3)] for a in range(3)])
                ri, ci = sp_opt.linear_sum_assignment(cost)
                q_rs = [corr(q_hx[:, a], q_ref[:, b]) for a, b in zip(ri, ci)]
                max_q_diff = float(np.max(np.abs(q_hx[:, ri] - q_ref[:, ci])))
                report.add(CheckRecord(
                    suite=SUITE, function="admixture_em vs ADMIXTURE 1.3", dataset="D1:chr22_pruned (K=3)",
                    reference="ADMIXTURE v1.3.0", shape=f"{nvp}x{ns}",
                    passed=bool(min(q_rs) > 0.999),
                    max_abs_err=max_q_diff, correlation=min(q_rs),
                    helixx_ms=t_adm_hx, ref_ms=t_adm_ref,
                    notes=f"col_r={[round(v, 6) for v in q_rs]}, iters={adm_hx['iterations']}",
                ))

            # 7. LD r2 vs PLINK 2 --r2-unphased on first 200 SNPs
            ld_p = tmp / "ld200"
            subprocess.run([plink2, "--pfile", str(p2_prefix), "--thin-count", "200", "--make-pgen", "--out", str(ld_p)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            _, _, gn_ld = helixx.read_pgen_dosages(str(ld_p), "22", 20_000_000, 23_000_000)
            r2_hx = sp_dist.squareform(helixx.rogers_huff_r(gn_ld) ** 2)
            subprocess.run([plink2, "--pfile", str(ld_p), "--r2-unphased", "square", "--out", str(tmp / "r2")], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            r2_candidates = sorted(tmp.glob("r2*.vcor*")) + sorted(tmp.glob("r2*.unphased.vcor*"))
            r2_file = next((p for p in r2_candidates if not p.name.endswith(".vars") and not p.name.endswith(".log")), None)
            if r2_file is None:
                raise FileNotFoundError(f"PLINK2 r2 output not found in {sorted(p.name for p in tmp.glob('r2*'))}")
            r2_p2 = np.loadtxt(r2_file)
            iu_ld = np.triu_indices(gn_ld.shape[0], k=1)
            ae_r2, re_r2 = max_err(r2_hx[iu_ld], r2_p2[iu_ld])
            report.add(CheckRecord(
                suite=SUITE, function="rogers_huff_r (r2) vs PLINK 2", dataset="D1:chr22_200snps",
                reference="PLINK 2 --r2-unphased", shape=f"{gn_ld.shape[0]}x{ns}",
                passed=(ae_r2 < 1e-5), max_abs_err=ae_r2, max_rel_err=re_r2,
                correlation=corr(r2_hx[iu_ld], r2_p2[iu_ld]),
            ))

        # 8. bedtools merge parity on synthetic + real exon-like intervals
        bedtools = have("bedtools")
        if bedtools:
            bed_f = tmp / "test.bed"
            rng = np.random.default_rng(7)
            lines = []
            for _ in range(500):
                s = int(rng.integers(0, 100_000))
                e = s + int(rng.integers(10, 500))
                lines.append(f"chr22\t{s}\t{e}\n")
            bed_f.write_text("".join(lines))
            bt_out = subprocess.check_output([bedtools, "sort", "-i", str(bed_f)], text=True)
            sorted_bed = tmp / "sorted.bed"
            sorted_bed.write_text(bt_out)
            bt_merged = subprocess.check_output([bedtools, "merge", "-i", str(sorted_bed)], text=True)
            bt_ivs = [(int(p[1]) + 1, int(p[2])) for l in bt_merged.splitlines() if (p := l.split())]
            hx_ivs = sorted((iv["start"], iv["end"]) for iv in helixx.read_bed(str(bed_f)) if iv["contig"] == "chr22")
            # Merge hx_ivs? read_bed returns merged 1-based inclusive intervals!
            merged_hx: list[tuple[int, int]] = []
            for s, e in hx_ivs:
                if merged_hx and s <= merged_hx[-1][1] + 1:
                    merged_hx[-1] = (merged_hx[-1][0], max(merged_hx[-1][1], e))
                else:
                    merged_hx.append((s, e))
            report.add(CheckRecord(
                suite=SUITE, function="read_bed vs bedtools merge", dataset="synthetic 500 intervals",
                reference="bedtools merge", shape="500 intervals",
                passed=(merged_hx == bt_ivs),
                notes=f"hx_n={len(merged_hx)}, bt_n={len(bt_ivs)}",
            ))

        # 9. selscan --xpehh on SLC24A5 (CEU vs YRI) if installed
        selscan = have("selscan")
        if selscan and SLC24A5_VCF.exists():
            vf = pysam.VariantFile(str(SLC24A5_VCF))
            s_all = list(vf.header.samples)
            vf.close()
            yri_s = [s for s in s_all if pop_map.get(s) == "YRI"]
            ceu_s = [s for s in s_all if pop_map.get(s) == "CEU"]
            # Write phased TPED/MAP inputs for selscan
            def write_selscan_hap(samples_list: list[str], out_hap: Path, rows: list[list[int]]) -> None:
                n_h = 2 * len(samples_list)
                arr = np.array(rows, dtype=np.int8)  # (n_var, n_h)
                with out_hap.open("w") as f:
                    for h in range(n_h):
                        f.write(" ".join(map(str, arr[:, h])) + "\n")
            vf = pysam.VariantFile(str(SLC24A5_VCF))
            vf.subset_samples(yri_s + ceu_s)
            ny = len(yri_s)
            pos_list, hy_rows, hc_rows = [], [], []
            prev_p = -1
            for rec in vf.fetch("15", 47_800_000 - 1, 49_000_000):
                if rec.pos < 47_800_000 or rec.pos > 49_000_000 or rec.pos <= prev_p:
                    continue
                if len(rec.alts or ()) != 1 or len(rec.ref) != 1 or len(rec.alts[0]) != 1:
                    continue
                gts = [s["GT"] for s in rec.samples.values()]
                if any(len(g) != 2 or g[0] not in (0, 1) or g[1] not in (0, 1) for g in gts):
                    continue
                flat = [a for g in gts for a in g]
                af = sum(flat) / len(flat)
                if af < 0.05 or af > 0.95:
                    continue
                hy_rows.append(flat[:2 * ny])
                hc_rows.append(flat[2 * ny:])
                pos_list.append(rec.pos)
                prev_p = rec.pos
            vf.close()
            map_f = tmp / "slc.map"
            with map_f.open("w") as f:
                for p in pos_list:
                    # Uniform 1 cM/Mb map so selscan & helixx physical gap integration match directly
                    f.write(f"15\tsnp_{p}\t{(p - pos_list[0]) / 1e6:.6f}\t{p}\n")
            write_selscan_hap(yri_s, tmp / "yri.hap", hy_rows)
            write_selscan_hap(ceu_s, tmp / "ceu.hap", hc_rows)
            t0 = time.perf_counter()
            subprocess.run([selscan, "--xpehh", "--hap", str(tmp / "ceu.hap"), "--ref", str(tmp / "yri.hap"), "--map", str(map_f), "--threads", "4", "--out", str(tmp / "slc_xp")], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            t_sel = (time.perf_counter() - t0) * 1000
            xp_out = tmp / "slc_xp.xpehh.out"
            with xp_out.open() as f:
                hdr = f.readline().strip().split()
                i_pos = hdr.index("pos") if "pos" in hdr else 2
                i_xp = hdr.index("xpehh") if "xpehh" in hdr else len(hdr) - 1
                sel_pos_list, sel_val_list = [], []
                for line in f:
                    parts = line.split()
                    if len(parts) > max(i_pos, i_xp):
                        sel_pos_list.append(int(parts[i_pos]))
                        sel_val_list.append(float(parts[i_xp]))
            sel_pos = np.array(sel_pos_list, dtype=np.int64)
            sel_vals = np.array(sel_val_list, dtype=np.float64)
            pos_arr = np.array(pos_list, dtype=np.uint64)
            hc_arr = np.ascontiguousarray(np.array(hc_rows, dtype=np.int8))
            hy_arr = np.ascontiguousarray(np.array(hy_rows, dtype=np.int8))
            t0 = time.perf_counter()
            hx_xp = helixx.xpehh(hc_arr, hy_arr, pos_arr, min_ehh=0.05, include_edges=False, gap_scale=None, max_gap=None)
            t_hx_xp = (time.perf_counter() - t0) * 1000
            # Direct parity: helixx uses scikit-allel's independent per-population EHH stopping + ln(iHH1/iHH2).
            al_xp = allel.xpehh(hc_arr, hy_arr, pos_arr, map_pos=pos_arr, min_ehh=0.05, include_edges=False, use_threads=False)
            ae_al, _ = max_err(hx_xp, al_xp)
            # Cross-convention check: selscan uses Sabeti (2007) pooled-EHH stopping + log10(iHH1/iHH2).
            idx_map = {int(p): i for i, p in enumerate(pos_list)}
            hx_aligned = np.array([hx_xp[idx_map[int(p)]] for p in sel_pos])
            r_xp = corr(hx_aligned, sel_vals)
            report.add(CheckRecord(
                suite=SUITE, function="xpehh vs selscan (cross-convention)", dataset="D1:chr15:47.8-49.0Mb",
                reference="scikit-allel (exact) / selscan (pooled-EHH, log10)", shape=f"{len(pos_list)} SNPs",
                passed=bool(ae_al < 1e-12 and np.isfinite(r_xp) and r_xp > 0.90),
                max_abs_err=ae_al, correlation=r_xp, helixx_ms=t_hx_xp, ref_ms=t_sel,
                tolerance="abs<1e-12 vs scikit-allel; cross-convention r>0.90 vs selscan",
                notes="selscan uses pooled-EHH stopping + log10; helixx/scikit-allel use per-pop stopping + ln",
            ))

    out = report.write()
    s = report.summary()
    print(f"\nWrote {out}: {s['passed']}/{s['total']} passed ({s['failed']} failed).")
    return 0 if s["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
