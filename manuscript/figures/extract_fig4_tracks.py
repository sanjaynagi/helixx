"""Extract SLC24A5 Weir-Cockerham Fst and 20-SNP PBS tracks for Figure 4d.

Run with target/validation-venv/bin/python manuscript/figures/extract_fig4_tracks.py
after fetching the cached 1000 Genomes Phase 3 slice in
bench-data/validation/D1_1000g_phase3/.
"""

from pathlib import Path

import numpy as np
import pysam

import helixx

ROOT = Path(__file__).resolve().parents[2]
D1 = ROOT / "bench-data" / "validation" / "D1_1000g_phase3"
OUT = D1.parent / "fig4_slc24a5_tracks.npz"


def main() -> None:
    panel = D1 / "integrated_call_samples_v3.20130502.ALL.panel"
    pop = {line.split()[0]: line.split()[1] for line in panel.read_text().splitlines()[1:]}

    vcf = pysam.VariantFile(str(D1 / "SLC24A5.chr15_46_50Mb.vcf.gz"))
    all_s = list(vcf.header.samples)
    yri = [s for s in all_s if pop.get(s) == "YRI"]
    ceu = [s for s in all_s if pop.get(s) == "CEU"]
    chb = [s for s in all_s if pop.get(s) == "CHB"]
    vcf.subset_samples(yri + ceu + chb)
    ny, nc = len(yri), len(ceu)

    pos_list, calls_list = [], []
    prev = -1
    for rec in vcf.fetch("15", 47_500_000, 49_500_000):
        if rec.pos <= prev or len(rec.alleles) != 2 or any(len(a) != 1 for a in rec.alleles):
            continue
        if "PASS" not in rec.filter:
            continue
        gts = [s["GT"] for s in rec.samples.values()]
        if any(len(g) != 2 or g[0] not in (0, 1) or g[1] not in (0, 1) for g in gts):
            continue
        pos_list.append(rec.pos)
        calls_list.append(gts)
        prev = rec.pos
    vcf.close()

    pos_s = np.array(pos_list, dtype=np.uint64)
    c_s = np.array(calls_list, dtype=np.int8)
    dos_s = c_s.sum(axis=2, dtype=np.int8)
    af_all = dos_s.mean(axis=1) / 2.0
    keep = (af_all >= 0.02) & (af_all <= 0.98)
    pos_s, c_s, dos_s = pos_s[keep], c_s[keep], dos_s[keep]

    c_yc = np.ascontiguousarray(c_s[:, : ny + nc])
    a_wc, b_wc, c_wc = helixx.weir_cockerham_fst(
        c_yc, [list(range(ny)), list(range(ny, ny + nc))], max_allele=1
    )
    fst_wc = a_wc.sum(axis=1) / np.maximum((a_wc + b_wc + c_wc).sum(axis=1), 1e-15)

    ac_yri = np.ascontiguousarray(
        np.column_stack([2 * ny - dos_s[:, :ny].sum(1), dos_s[:, :ny].sum(1)]).astype(np.uint64)
    )
    ac_ceu = np.ascontiguousarray(
        np.column_stack([2 * nc - dos_s[:, ny : ny + nc].sum(1), dos_s[:, ny : ny + nc].sum(1)]).astype(np.uint64)
    )
    ac_chb = np.ascontiguousarray(
        np.column_stack([2 * len(chb) - dos_s[:, ny + nc :].sum(1), dos_s[:, ny + nc :].sum(1)]).astype(np.uint64)
    )
    pbs_ceu = helixx.pbs(ac_ceu, ac_yri, ac_chb, window_size=20, step=10, normed=True)
    pbs_pos = np.array(
        [pos_s[i : i + 20].mean() for i in range(0, len(pos_s) - 20 + 1, 10)],
        dtype=np.float64,
    )

    rs_idx = int(np.argmin(np.abs(pos_s.astype(np.int64) - 48_426_484)))
    print(
        f"n={len(pos_s)}, rs1426654 pos={pos_s[rs_idx]}, "
        f"WC_Fst={fst_wc[rs_idx]:.4f}, max_WC={fst_wc.max():.4f}, "
        f"peak_PBS={np.nanmax(pbs_ceu):.4f}"
    )

    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT, pos=pos_s, fst_wc=fst_wc, pbs_pos=pbs_pos, pbs_ceu=pbs_ceu)
    print(f"Saved {OUT}")


if __name__ == "__main__":
    main()
