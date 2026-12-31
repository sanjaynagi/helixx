"""Generate Figure 4: Scientific validation, 100B-genotype biobank scale,
v0.1.4 Xeon thread scaling, and real SLC24A5 selection scan.

Reads directly from committed JSONs in benchmarks/validation/ and the
cached local D1 track bench-data/validation/fig4_slc24a5_tracks.npz.
"""

from pathlib import Path
import itertools
import json
import os

D = Path(__file__).resolve().parent
R = D.parents[1]
os.environ["MPLCONFIGDIR"] = str(D / ".mpl")
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch

mpl.rcParams.update(
    {
        "font.family": ["Arial", "DejaVu Sans"],
        "pdf.fonttype": 42,
        "lines.solid_capstyle": "round",
    }
)

# Match Figures 1-3 palette and geometry exactly
T, U, S, G, A, C, P, K = (
    "#0F766E",  # teal (helixx primary)
    "#2563EB",  # blue (Xeon / secondary)
    "#94A3B8",  # muted slate
    "#64748B",  # label grey
    "#D97706",  # amber
    "#C2410C",  # burnt orange (fail / highlight)
    "#7C3AED",  # violet
    "#172C40",  # navy ink
)
L = "#DDE6EC"

VAL = R / "benchmarks" / "validation"
TRACK = R / "bench-data" / "validation" / "fig4_slc24a5_tracks.npz"


def load_json(name):
    return json.loads((VAL / name).read_text())


def start(W=528, H=432):
    f = plt.figure(figsize=(W / 72, H / 72), dpi=300)
    a = f.add_axes([0, 0, 1, 1], xlim=(0, W), ylim=(H, 0))
    a.axis("off")
    return f, a, []


def t(a, labels, x, y, s, z=7, c=K, b=False, h="left", va="center"):
    labels.append(
        a.text(
            x,
            y,
            s,
            fontsize=z,
            color=c,
            weight="bold" if b else "normal",
            ha=h,
            va=va,
            linespacing=1.25,
        )
    )


def line(a, x, y, X, Y, c=L, w=0.65, d=False, alpha=None):
    a.plot(
        [x, X],
        [y, Y],
        color=c,
        lw=w,
        ls="--" if d else "-",
        alpha=(0.35 if d else 1.0) if alpha is None else alpha,
    )


def box(a, x, y, w, h, c="#F1F6F8", ec="none", r=2.0, lw=0.5):
    a.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle=f"round,pad=0,rounding_size={r}",
            fc=c,
            ec=ec,
            lw=lw,
        )
    )


def title(a, labels, x, y, l, s, sub):
    t(a, labels, x, y, l, 11.5, K, True)
    t(a, labels, x + 13, y, s, 8.8, K, True)
    if sub:
        t(a, labels, x + 13, y + 11.5, sub, 6.2, G)


def main():
    p2 = load_json("phase2_stdpopsim.json")
    p3 = load_json("phase3_1000g.json")
    p3b = load_json("phase3b_compiled_1000g.json")
    p4 = load_json("phase4_ag3_cloud.json")
    p5 = load_json("phase5_rare_gwas_prs.json")
    p6a = load_json("phase6a_adna_ancibd.json")
    p6b_old = load_json("phase6b_xeon_rebench.json")
    p6b_new = load_json("phase6b_xeon_rebench_v014.json")
    extra = load_json("v014_xeon_extra.json")
    bb = load_json("biobank_100b_v013.json")

    f, a, labels = start(W=528, H=438)

    # Panel separators
    line(a, 264, 14, 264, 424, L, 0.7)
    line(a, 10, 224, 518, 224, L, 0.7)

    # =========================================================================
    # Panel a: Scientific validation summary (113/117 checks across 6 suites)
    # =========================================================================
    title(
        a,
        labels,
        10,
        15,
        "a",
        "Multi-ecosystem validation",
        "113/117 checks passed across 6 suites (v0.1.0–v0.1.4)",
    )
    suites = [
        ("Phase 2 · stdpopsim", p2["summary"], "tskit, sgkit, allel"),
        ("Phase 3 · 1000G chr22", p3["summary"], "0 gt err vs htslib"),
        ("Phase 3b · Compiled*", p3b["summary"], "PLINK2, ADMIXTURE"),
        ("Phase 4 · Ag1000G GCS†", p4["summary"], "GH, BF-A, UG live"),
        ("Phase 5 · R & PRS", p5["summary"], "SKAT, ACAT, logistf"),
        ("Phase 6a · aDNA & IBD", p6a["summary"], "ancIBD, READ, qp"),
    ]
    bar_x, bar_w = 104, 104
    for idx, (name, summ, note) in enumerate(suites):
        y = 53 + idx * 24.5
        passed = summ["passed"]
        total = summ["total"]
        frac = passed / total
        t(a, labels, 12, y - 3.5, name, 6.4, K, True)
        t(a, labels, 12, y + 5.5, note, 5.6, G)
        box(a, bar_x, y - 5.5, bar_w, 10.5, "#EDF2F7", r=2.0)
        box(a, bar_x, y - 5.5, bar_w * frac, 10.5, T, r=2.0)
        if passed < total:
            box(
                a,
                bar_x + bar_w * frac,
                y - 5.5,
                bar_w * (1 - frac),
                10.5,
                C,
                r=1.5,
            )
        t(
            a,
            labels,
            bar_x + bar_w + 5,
            y - 0.3,
            f"{passed}/{total}",
            6.5,
            K,
            True,
        )
    # Concise footnotes for caveats (exact numbers from JSONs)
    t(
        a,
        labels,
        12,
        198,
        "*selscan r=0.9404 (bitwise exact vs allel)  ·  †pre-rustls probe",
        5.5,
        G,
    )
    t(
        a,
        labels,
        12,
        208,
        "  & Ace1 H12=0.036  ·  Phase 5: prs_ct_tune R²=0.248 vs 0.25",
        5.5,
        G,
    )

    # =========================================================================
    # Panel b: 100B-genotype biobank scale (1M x 100k, v0.1.3 vs PLINK 2)
    # =========================================================================
    title(
        a,
        labels,
        274,
        15,
        "b",
        "100B-genotype biobank scale",
        "1M × 100k (23.3 GB .bed / 13.6 GB .pgen), Xeon 16 vCPU",
    )
    # Legend
    box(a, 378, 39, 8, 5, T, r=1)
    t(a, labels, 389, 41.5, "helixx v0.1.3", 5.8, K, True)
    box(a, 444, 39, 8, 5, S, r=1)
    t(a, labels, 455, 41.5, "PLINK 2", 5.8, G, True)

    bb_rows = [
        (
            "Linear GWAS",
            "100B gt e2e",
            bb["gwas_linear_100b"]["helixx"]["total_ms"] / 1000,
            bb["gwas_linear_100b"]["plink2_ms"] / 1000,
            "27.5× faster",
        ),
        (
            "Logistic GWAS",
            "2B gt e2e",
            bb["gwas_logistic_2b"]["helixx"]["total_ms"] / 1000,
            bb["gwas_logistic_2b"]["plink2_ms"] / 1000,
            "2.8× faster",
        ),
        (
            "PRS score",
            "100B gt e2e",
            bb["prs_score_100b"]["helixx"]["total_ms"] / 1000,
            bb["prs_score_100b"]["plink2_ms"] / 1000,
            "1.7× (50× comp)",
        ),
        (
            "PLINK QC scan",
            "272 MB vs 15.7 GB",
            bb["plink_qc_scan_100b"]["helixx"]["ms"] / 1000,
            bb["plink_qc_scan_100b"]["plink2_ms"] / 1000,
            "57.5× less RAM",
        ),
        (
            "Window scan",
            "500k vs 500k (no ref)",
            bb["plink_scan_windows_100b"]["helixx"]["ms"] / 1000,
            None,
            "27.5B gt/s",
        ),
    ]
    bx0, bx1 = 352, 466
    log_min, log_max = np.log10(2), np.log10(1200)

    def bpx(sec):
        return bx0 + (bx1 - bx0) * (np.log10(sec) - log_min) / (log_max - log_min)

    for tick in [2, 10, 100, 1000]:
        tx = bpx(tick)
        line(a, tx, 50, tx, 196, G, 0.45, True, alpha=0.28)
        t(a, labels, tx, 204, f"{tick}s", 5.8, G, h="center")
    line(a, bx0, 196, bx1, 196, S, 0.6)

    for idx, (lbl, sub, hx_s, pl_s, tag) in enumerate(bb_rows):
        y = 63 + idx * 28.5
        t(a, labels, 276, y - 3.5, lbl, 6.4, K, True)
        t(a, labels, 276, y + 5.0, sub, 5.5, G)
        # helixx bar
        hw = max(2.0, bpx(hx_s) - bx0)
        box(a, bx0, y - 6.0, hw, 6.0, T, r=1.0)
        # plink2 bar if present
        if pl_s is not None:
            pw = max(2.0, bpx(pl_s) - bx0)
            box(a, bx0, y + 1.5, pw, 6.0, S, r=1.0)
        t(a, labels, bx1 + 4, y - 3.0, f"{hx_s:.1f}s", 5.8, T, True)
        t(a, labels, bx1 + 4, y + 5.2, tag, 5.3, G)

    # =========================================================================
    # Panel c: v0.1.4 Xeon 1->16 thread scaling (8 phys cores / 16 vCPU)
    # =========================================================================
    title(
        a,
        labels,
        10,
        241,
        "c",
        "Xeon multi-core scaling (v0.1.4)",
        "Speedup vs 1 thread · n2-standard-16 (8 phys cores / 16 vCPU)",
    )
    cx0, cx1, cy0, cy1 = 36, 206, 270, 400
    threads = [1, 4, 8, 16]
    xs = [cx0 + (cx1 - cx0) * (i / 3.0) for i in range(4)]

    def cpy(sp):
        return cy1 - (cy1 - cy0) * (sp - 0.0) / 9.2

    for sp in [1, 4, 8]:
        yy = cpy(sp)
        line(a, cx0, yy, cx1, yy, G, 0.45, True, alpha=0.3)
        t(a, labels, cx0 - 4, yy, f"{sp}×", 6.0, G, h="right")
    for x, th in zip(xs, threads):
        t(a, labels, x, cy1 + 9, str(th), 6.0, G, h="center")
    t(a, labels, (cx0 + cx1) / 2, cy1 + 20, "Threads (RAYON_NUM_THREADS)", 6.0, G, h="center")
    line(a, cx0, cy1, cx1, cy1, S, 0.65)
    line(a, cx0, cy0, cx0, cy1, S, 0.65)

    # Ideal physical-core reference (1->4->8->8)
    ideal_y = [cpy(min(th, 8)) for th in threads]
    a.plot(xs, ideal_y, color=K, lw=0.75, ls=":", alpha=0.45)
    t(a, labels, xs[2], cpy(8.45), "8 phys cores", 5.3, G, h="center")

    def series(d_map, key=None):
        vals = [d_map[str(th)][key] if key else d_map[str(th)] for th in threads]
        return [vals[0] / v for v in vals]

    curves = [
        ("grm_yang", series(p6b_new["scaling_ms"], "grm_yang_20kx2k_ms"), T, "-", "o"),
        ("pc_relate*", series(extra["pc_relate_10kx2k_ms"]), U, "-", "s"),
        ("admixture*", series(extra["admixture_20kx2k_20it_ms"]), P, "-", "^"),
        ("king", series(p6b_new["scaling_ms"], "king_20kx2k_ms"), A, "-", "D"),
        ("gwas_lin", series(p6b_new["scaling_ms"], "gwas_linear_20kx2k_ms"), "#0D9488", "-", "v"),
        ("pcr v0.1.1", series(p6b_old["scaling_ms"], "pc_relate_5kx1k_ms"), C, "--", "o"),
    ]
    for name, sp_vals, col, ls, mk in curves:
        ys = [cpy(s) for s in sp_vals]
        a.plot(xs, ys, color=col, lw=1.25 if ls == "-" else 0.95, ls=ls, marker=mk, ms=3.0, mec="white", mew=0.35)

    # Right-hand legend for panel c (well separated from plot)
    lx = 213
    legend_order = [
        ("grm_yang", curves[0][1][-1], T, "-"),
        ("pc_relate*", curves[1][1][-1], U, "-"),
        ("admixture*", curves[2][1][-1], P, "-"),
        ("gwas_lin", curves[4][1][-1], "#0D9488", "-"),
        ("king", curves[3][1][-1], A, "-"),
        ("pcr v0.1.1", curves[5][1][-1], C, "--"),
    ]
    for i, (lbl, end_sp, col, ls) in enumerate(legend_order):
        ly = 279 + i * 16.5
        a.plot([lx, lx + 10], [ly, ly], color=col, lw=1.3 if ls == "-" else 1.0, ls=ls)
        t(a, labels, lx + 12, ly - 3.0, lbl, 5.4, K, True)
        t(a, labels, lx + 12, ly + 4.3, f"{end_sp:.1f}×", 5.3, col)
    t(a, labels, 213, 391, "*10k/20k×2k", 5.2, G)
    t(a, labels, 213, 400, "v0.1.4 SIMD", 5.2, G)

    # =========================================================================
    # Panel d: Real SLC24A5 selection scan (1000G Phase 3, CEU vs YRI / CHB)
    # =========================================================================
    title(
        a,
        labels,
        274,
        241,
        "d",
        "SLC24A5 sweep (1000G Phase 3)",
        "chr15:47.5–49.5 Mb · 5,987 PASS SNPs · rs1426654 #1 in region",
    )
    trk = np.load(TRACK)
    pos_mb = trk["pos"] / 1e6
    fst_wc = np.clip(trk["fst_wc"], 0.0, 1.0)
    pbs_mb = trk["pbs_pos"] / 1e6
    pbs_ceu = np.clip(trk["pbs_ceu"], 0.0, 0.25)

    dx0, dx1, dy0, dy1 = 299, 496, 272, 400

    def dpx(mb):
        return dx0 + (dx1 - dx0) * (mb - 47.5) / 2.0

    def dpy_fst(val):
        return dy1 - (dy1 - dy0) * val / 1.0

    def dpy_pbs(val):
        return dy1 - (dy1 - dy0) * val / 0.25

    for fv in [0.0, 0.25, 0.5, 0.75, 1.0]:
        yy = dpy_fst(fv)
        line(a, dx0, yy, dx1, yy, G, 0.4, True, alpha=0.25)
        t(a, labels, dx0 - 4, yy, f"{fv:.2f}", 5.6, G, h="right")
    for pv in [0.0, 0.12, 0.25]:
        t(a, labels, dx1 + 3, dpy_pbs(pv), f"{pv:.2f}", 5.2, A, h="left")
    t(a, labels, dx1 + 18, (dy0 + dy1) / 2, "P\nB\nS", 5.0, A, True, h="center")
    for mb in [47.5, 48.0, 48.5, 49.0, 49.5]:
        xx = dpx(mb)
        t(a, labels, xx, dy1 + 9, f"{mb:.1f}", 5.8, G, h="center")
    t(a, labels, (dx0 + dx1) / 2, dy1 + 20, "Chromosome 15 position (Mb)", 6.0, G, h="center")
    line(a, dx0, dy1, dx1, dy1, S, 0.65)
    line(a, dx0, dy0, dx0, dy1, S, 0.65)
    line(a, dx1, dy0, dx1, dy1, A, 0.45, alpha=0.5)

    # Downsample background Fst points smoothly so vector PDF stays light & crisp
    hi = fst_wc >= 0.35
    lo_idx = np.where(~hi)[0][::3]
    a.scatter(
        [dpx(m) for m in pos_mb[lo_idx]],
        [dpy_fst(v) for v in fst_wc[lo_idx]],
        s=1.8,
        color=S,
        alpha=0.35,
        linewidths=0,
        rasterized=True,
    )
    a.scatter(
        [dpx(m) for m in pos_mb[hi]],
        [dpy_fst(v) for v in fst_wc[hi]],
        s=4.5,
        color=T,
        alpha=0.8,
        linewidths=0,
    )
    # 20-SNP windowed CEU PBS curve (scaled 0..0.25 -> right axis)
    a.plot(
        [dpx(m) for m in pbs_mb],
        [dpy_pbs(v) for v in pbs_ceu],
        color=A,
        lw=1.05,
        alpha=0.88,
    )
    # Highlight rs1426654 peak
    rs_mb = 48.426484
    rs_idx = int(np.argmin(np.abs(pos_mb - rs_mb)))
    rs_fst = float(fst_wc[rs_idx])
    line(a, dpx(rs_mb), dy0, dpx(rs_mb), dy1, C, 0.65, True, alpha=0.55)
    a.plot(dpx(rs_mb), dpy_fst(rs_fst), marker="D", ms=4.5, color=C, mec="white", mew=0.5, zorder=5)
    t(a, labels, dpx(rs_mb) - 6, dpy_fst(rs_fst) + 1, f"rs1426654\nFst={rs_fst:.4f}", 5.5, C, True, h="right")

    # Inline legend top-right of panel d
    box(a, 417, 275, 76, 26, "#FFFFFF", ec=L, r=2.0, lw=0.5)
    a.plot([422], [283], marker="o", ms=3.2, color=T, mec="none")
    t(a, labels, 428, 283, "WC Fst (CEU–YRI)", 5.2, K)
    a.plot([420, 426], [293, 293], color=A, lw=1.1)
    t(a, labels, 428, 293, "PBS (20-SNP)", 5.2, K)

    # Save with automated overlap & clipping verification
    f.canvas.draw()
    bounds = [o.get_window_extent() for o in labels]
    issues = []
    for o, b in zip(labels, bounds):
        if not f.bbox.contains(*b.min) or not f.bbox.contains(*b.max):
            issues.append(("CLIP", o.get_text()))
    for i, j in itertools.combinations(range(len(labels)), 2):
        if bounds[i].overlaps(bounds[j]):
            issues.append(("OVERLAP", labels[i].get_text(), labels[j].get_text()))
    if issues:
        for item in issues:
            print("ISSUE:", item)
        raise SystemExit(1)

    for ext in ("pdf", "png"):
        out = D / f"fig4_validation_scale_biology.{ext}"
        f.savefig(out, dpi=300)
        print("Wrote", out)
    plt.close(f)


if __name__ == "__main__":
    main()
