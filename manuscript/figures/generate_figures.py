"""Run with .venv/bin/python manuscript/figures/generate_figures.py.
Coordinates are print points from the top left. Table references use one-based
BENCHMARKS.md lines for this manuscript snapshot; fail on table drift.
"""

from pathlib import Path
import os, re, itertools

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

B = [""] + (R / "BENCHMARKS.md").read_text().replace("*", "").replace(
    "`", ""
).splitlines()


def cell(i, j):
    assert B[i].startswith("|"), i
    return B[i].split("|")[j].strip()


def nums(s):
    return list(map(float, re.findall(r"\d+(?:\.\d+)?", s.replace(",", ""))))


def v(i, j, k=0):
    return nums(cell(i, j))[k]


T, U, S, G, A, C, P, K = (
    "#0F766E",
    "#2563EB",
    "#94A3B8",
    "#64748B",
    "#D97706",
    "#C2410C",
    "#7C3AED",
    "#172C40",
)
L = "#DDE6EC"


def start(W=528, H=414):
    global f, a, labels
    f = plt.figure(figsize=(W / 72, H / 72), dpi=300)
    a = f.add_axes([0, 0, 1, 1], xlim=(0, W), ylim=(H, 0))
    a.axis("off")
    labels = []


def t(x, y, s, z=7, c=K, b=False, h="left"):
    labels.append(
        a.text(
            x,
            y,
            s,
            fontsize=z,
            color=c,
            weight="bold" if b else "normal",
            ha=h,
            va="center",
            linespacing=1.3,
        )
    )


def line(x, y, X, Y, c=L, w=0.65, d=False):
    a.plot([x, X], [y, Y], color=c, lw=w, ls="--" if d else "-", alpha=0.32 if d else 1)


def box(x, y, w, h, c="#F1F6F8", r=3):
    a.add_patch(
        FancyBboxPatch(
            (x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=c, ec="none"
        )
    )


def dot(x, y, c, m="o", s=4.7):
    a.plot(x, y, marker=m, ms=s, mec="white", mew=0.45, color=c)


def title(x, y, l, s, sub):
    t(x, y, l, 12, K, 1)
    t(x + 15, y, s, 9.5, K, 1)
    if sub:
        t(x + 15, y + 13, sub, 7, G)


def axis(x, X, y, Y, ticks, lim, logarithmic=False):
    fun = np.log10 if logarithmic else float

    def p(n):
        return x + (X - x) * (fun(n) - fun(lim[0])) / (fun(lim[1]) - fun(lim[0]))

    for n in ticks:
        q = p(n)
        line(
            q,
            y,
            q,
            Y,
            K if logarithmic and n == 1 else G,
            1 if logarithmic and n == 1 else 0.5,
            True,
        )
        t(q, Y + 8, str(n) + ("×" if logarithmic else ""), 6.6, G, h="center")
    line(x, Y, X, Y, S)
    return p


def save(name):
    f.canvas.draw()
    bounds = [o.get_window_extent() for o in labels]
    issues = []
    for o, b in zip(labels, bounds):
        if not f.bbox.contains(*b.min) or not f.bbox.contains(*b.max):
            issues.append(o.get_text())
    for i, j in itertools.combinations(range(len(labels)), 2):
        if bounds[i].overlaps(bounds[j]):
            issues.append((labels[i].get_text(), labels[j].get_text()))
    assert not issues, (name, issues)
    for ext in ["pdf", "png"]:
        f.savefig(D / (name + "." + ext), dpi=300)
    plt.close(f)
    return issues


def benchmarks():
    start(H=462)
    title(
        10,
        13,
        "a",
        "End-to-end speedup over scikit-allel 1.3.13",
        "Apple M4 and Linux x86_64 Xeon (AVX2 / AVX-512)   ·   Reference time / helixx time   ·   Dashed line at parity",
    )
    for x, s in [(10, "Workload"), (143, "Shape"), (230, "Speedup (log scale)")]:
        t(x, 44, s, 7, G, 1)
    p = axis(225, 415, 53, 221, [1, 10, 100, 500], (0.8, 600), True)
    for x, s, c, m in [(447, "M4", T, "o"), (497, "Xeon", U, "D")]:
        dot(x - 12, 44, c, m)
        t(x - 6, 44, s, 7, K, 1)
    rows = [
        (
            cell(i, 1)
            .split(" (win")[0]
            .replace(" (euclidean)", " · L2")
            .replace(" (4 pops)", " · 4p"),
            cell(i, 2).replace("100,000", "100k").replace("0,000", "0k"),
            v(i, 7),
            v(i, 6),
        )
        for i in range(445, 452)
    ]
    rows.extend(
        [
            ("xpehh", "10k × 200", v(360, 5), v(389, 5)),
            ("tajima_d", "1M, n=100", v(366, 5), v(391, 5)),
        ]
    )
    for j, (name, shape, m4, xeon) in enumerate(rows):
        y = 62 + 18.5 * j
        t(10, y, name, 7.2)
        t(143, y, shape, 7, G)
        for n, x, c, m, dy in [(m4, 465, T, "o", -3), (xeon, 518, U, "D", 3)]:
            line(p(1), y + dy, p(n), y + dy, c, 1)
            dot(p(n), y + dy, c, m)
            t(x, y, f"{n:.1f}×", 7.5, c, True, "right")
    line(10, 242, 518, 242)
    title(
        10,
        257,
        "b",
        "Reference libraries on Apple M4",
        "Speedup by workload and reference implementation",
    )
    title(
        288,
        257,
        "c",
        "Compiled tools on Xeon Gold 6254",
        "Portable build · no RUSTFLAGS · 20k × 1,000 BED",
    )
    p = axis(154, 245, 283, 428, [1, 3, 10, 30, 60], (0.9, 65), True)
    refs = [
        ("sgkit 0.10.0 · VCZ 100k × 1k, 4t", 315, 4, A),
        ("sgkit · gwas_linear 5k × 500", 322, 4, A),
        ("sgkit · pc_relate", 324, 4, A),
        ("sgkit · ld_matrix", 318, 4, A),
        ("tskit 1.0 C · diversity, branch", 238, 6, T),
        ("tskit · afs, branch", 239, 6, T),
        ("tskit · f4, site", 242, 6, T),
        ("ancIBD 0.8 · full, 10k × 20, multi", 344, 7, P),
        ("ancIBD · Cython HMM, 10k × 20, multi", 344, 8, P),
        ("ancIBD · full, 10k × 20, 1t", 342, 7, P),
        ("SciPy 1.18.1 · pdist Hamming", 232, 6, G),
    ]
    for j, (s, i, col, c) in enumerate(refs):
        n = v(i, col)
        y = 290 + 13 * j
        t(10, y, s, 7, c, 1)
        line(p(1), y, p(n), y, c, 1.6)
        dot(p(n), y, c)
        t(278, y, cell(i, col), 7.1, K, 1, "right")
    p = axis(387, 485, 283, 398, [0.25, 0.5, 1, 2, 4], (0.2, 4), True)
    for j, i in enumerate([278, 279, 280, 281, 276, 277]):
        y = 291 + 19 * j
        n = v(i, 8)
        c = U if n > 1 else C
        t(
            288,
            y,
            ["KING / PLINK2", "IBD / IBIS", "GRM / PLINK2"][j // 2]
            + "   ·   "
            + cell(i, 2)
            + "t",
            7.2,
        )
        line(p(1), y, p(n), y, c, 3)
        dot(p(n), y, c)
        t(518, y, f"{n:.2f}×", 7.2, c, 1, "right")
    t(10, 451, "Reference / helixx wall time · 1× indicates parity", 7, G)
    t(
        288,
        435,
        "helixx in memory · CLI load included for PLINK v2.00a3\nand williamslab/ibis C++ v1.21.0. PLINK2 wins on 1t GRM.",
        6.9,
        G,
    )
    return save("fig2_benchmarks")


def io():
    start()
    title(
        10,
        13,
        "a",
        "1000 Genomes Phase 3 · chr22",
        "22:20–22 Mb · 41,924 PASS biallelic SNPs × 2,504 samples",
    )
    title(
        272,
        13,
        "b",
        "Dense VCF Zarr scan",
        "100k variants × 1k samples · wall time (ms)",
    )
    p = axis(95, 232, 40, 128, [0, 20, 40, 60], (0, 70))
    for j, (s, n, c) in enumerate(
        zip(
            [
                "scikit-allel cold",
                "scikit-allel warm",
                "pysam / htslib + GT",
                "pysam metadata",
                "helixx dosages (cold)",
            ],
            [v(410, 2), v(410, 2, 1), v(412, 2), v(415, 2), v(410, 3)],
            [G, S, A, A, T],
        )
    ):
        y = 48 + j * 17
        t(10, y, s, 7.3, K, j == 4)
        box(95, y - 4, p(n / 1000) - 95, 8, c, 0)
        t(p(n / 1000) + 4, y, f"{n / 1000:.2f}", 7, c if j == 4 else K, 1)
    t(10, 136, "Wall time (s)", 7, G)
    box(10, 149, 248, 44, "#E5F5F1")
    t(
        16,
        158,
        re.search(r"[\d,]+ genotype calls", B[401])[0]
        + " · 0 mismatches · Ti/Tv "
        + re.search(r"= (2\.\d+)", B[404])[1],
        7.1,
        T,
        1,
    )
    t(
        16,
        171,
        "   ·   ".join(
            f"{s} {v(i, 4):.1f}×"
            for s, i in zip(["Cold allel", "GT", "Metadata"], [410, 412, 415])
        ),
        7,
    )
    t(
        16,
        184,
        "   ·   ".join(
            f"{s} {v(i, 4):.1f}×"
            for s, i in zip(["Obs. het.", "WC FST", "Rogers–Huff"], [408, 411, 409])
        ),
        7,
    )
    t(10, 201, "scikit-allel scanned to the region after tabix lookup failed.", 6.7, G)
    p = axis(351, 492, 40, 128, [0, 200, 400, 600], (0, 610))
    for j in range(2):
        for k, (s, n, c) in enumerate(
            zip(
                ["Python", "helixx", "Decode"],
                [v(33 + j, 2), v(183 + j, 3), v(33 + j, 4)],
                [G, T, S],
            )
        ):
            y = 47 + j * 47 + k * 14
            t(297, y, s, 7)
            box(351, y - 3.5, p(n) - 351, 7, c, 0)
            t(p(n) + 4, y, f"{n:.1f}", 7, K, 1)
        t(272, 61 + j * 47, cell(33 + j, 1) + "t", 8, T, 1)
    box(272, 149, 246, 44, "#E5F5F1")
    t(
        279,
        159,
        f"Decode efficiency     {v(183, 3, 1):.1f}% (1t)    /    {v(184, 3, 1):.1f}% (4t)",
        7.4,
        T,
        1,
    )
    t(
        279,
        178,
        "Python and decode times come from the original dense run,\nwhich reached "
        + re.search(r"[\d.]+ billion", B[36])[0]
        + " genotypes/s with four workers.",
        7,
    )
    line(10, 212, 518, 212)
    title(
        10,
        226,
        "c",
        "Peak resident memory",
        "Four workers · 400 vs 4,000 tile requests · median RSS (MB)",
    )
    title(
        272,
        226,
        "d",
        "Tree-sequence statistics",
        "2,000 samples · 228,790 nodes · 1.48M edges · 100k sites",
    )
    for x, s, c in [(13, "100k variants", G), (103, "1M variants", T)]:
        dot(x + 2, 257, c, "o" if c == G else "D")
        t(x + 9, 257, s, 7, c, 1)
    t(258, 257, "Growth", 7, G, 1, "right")
    p = axis(80, 217, 270, 364, [14, 15, 16, 16.5], (14, 16.6))
    for j, i in enumerate([56, 57]):
        y = 294 + 45 * j
        t(10, y, f"Series {j + 1}", 7.3, K, True)
        t(258, y, cell(i, 4), 7, T, True, "right")
        for k, c in enumerate([G, T]):
            n, lo, hi = nums(cell(i, k + 2))
            yy = y - 8 + k * 16
            line(p(lo), yy, p(hi), yy, c, 1)
            for q in [lo, hi]:
                line(p(q), yy - 2, p(q), yy + 2, c)
            dot(p(n / 1e6), yy, c, ["o", "D"][k])
            t(74, yy, f"{n / 1e6:.2f}", 7, c, 1, "right")
    t(
        10,
        395,
        "Whiskers show reported minima and maxima.\nEach series used five fresh processes per size after warm-up.",
        6.9,
        G,
    )
    for x, s, c in [
        (272, "tskit 1.0 C", G),
        (342, "helixx (memory)", T),
        (407, "helixx + .trees load", S),
    ]:
        box(x, 254, 7, 7, c, 0)
        t(x + 11, 257, s, 7)
    p = axis(344, 490, 268, 382, [0, 100, 200, 300], (0, 300))
    for j in range(5):
        i = 208 + j
        y = 279 + j * 22.5
        t(272, y, cell(i, 1), 7)
        for k, (n, c) in enumerate(zip([v(i, 2), v(i, 4), v(i, 6, 1)], [G, T, S])):
            yy = y + 7.55 * (k - 1)
            box(344, yy - 2.6, p(n) - 344, 5.2, c, 0)
            t(p(n) + 3, yy, f"{n:.2f}", 6.1)
    t(272, 404, "Wall time (ms) · 2.03M mutations · Apple M4", 7, G)
    return save("fig3_io_memory_realdata")


def architecture():
    start(548, 386)
    rng = np.random.default_rng(13)
    navy, mint, sky, white = "#0F172A", "#5EEAD4", "#72ADFF", "#FFFFFF"

    def center(x, y, s, z=7, c=K, b=True):
        t(x, y, s, z, c, b, "center")

    def poly(points, c):
        a.add_patch(plt.Polygon(points, fc=c, ec="none"))

    def path(xs, ys, c, w=1):
        a.plot(xs, ys, color=c, lw=w)

    def flow(x, y, X, Y, c, w):
        u = np.linspace(0, 1, 60)
        path(x + (X - x) * u, y + (Y - y) * u * u * (3 - 2 * u), c, w)

    cols = [73, 207, 341, 475]
    for x, label, sub, c in zip(
        cols,
        ["Cloud VCF Zarr", "VCF / BGZF / BCF", "PLINK 1 / 2", "tskit & intervals"],
        [
            "v2 / v3   ·   HTTP Range",
            "Tabix query",
            ".bed / .pgen   ·   2-bit calls",
            "Trees   ·   BED / GFF",
        ],
        [T, A, U, P],
    ):
        center(x, 66, label, 9)
        center(x, 78, sub, 7, G, False)
        line(x, 86, x, 96, c, 1.3)
        poly([(x - 3, 93), (x + 3, 93), (x, 97)], c)
    # Cloud silhouette, byte ranges and three projected faces of a chunk.
    for x, y, r in [(80, 30, 11), (94, 24, 17), (108, 31, 10)]:
        a.add_patch(plt.Circle((x, y), r, color="#DBEAFE"))
    box(78, 30, 31, 11, "#DBEAFE")
    for x, w, c in [(80, 6, U), (88, 9, U), (99, 4, T), (105, 11, T)]:
        box(x, 46, w, 3, c, 1)
    for x in [80, 99]:
        box(x, 51, 17, 2, S, 1)
    for origin, d1, d2, palette in [
        ((54, 6), (6, 3), (-6, 3), ["#99F6E4", "#5EEAD4"]),
        ((30, 18), (6, 3), (0, 6), ["#0D9488", T]),
        ((54, 30), (6, -3), (0, 6), ["#1D4ED8", U]),
    ]:
        for i, j in itertools.product(range(4), repeat=2):
            poly(
                [
                    np.array(origin) + (i + u) * np.array(d1) + (j + v) * np.array(d2)
                    for u, v in [(0.04, 0.04), (0.96, 0.04), (0.96, 0.96), (0.04, 0.96)]
                ],
                "#FBBF24" if i == 2 and j == 1 else palette[(i + j) % 2],
            )
    # VCF / BGZF / BCF file stack with Tabix query slice (col 2: x=207).
    for i, c in enumerate(["#94A3B8", "#CBD5E1", "#EFF6FF"]):
        box(170 + i * 5, 17 - i * 5, 64, 40, c, 3)
    for j in range(5):
        line(185, 13 + j * 7, 239, 13 + j * 7, "#CBD5E1")
        for x in rng.choice(np.arange(185, 237, 6), 5, replace=False):
            box(x, 11 + j * 7, 4, 4, U if j % 2 else T, 0.5)
    box(209, 5, 9, 44, "#FCD34D", 1)
    for j in range(5):
        box(211, 11 + j * 7, 5, 4, A, 1)
    line(213, 49, 213, 55, A, 1.5)
    # Two bits per genotype (PLINK 1 / 2, col 3: x=341).
    box(304, 10, 74, 44, navy, 5)
    for i, j in itertools.product(range(6), range(5)):
        for k in range(2):
            box(
                309 + i * 11 + k * 4.7,
                15 + j * 7,
                4,
                5,
                ["#334966", mint if j != 2 else "#FBBF24"][rng.integers(2)],
                0.7,
            )
    for x, X, y, Y in [
        (444, 460, 24, 40),
        (478, 498, 29, 40),
        (488, 520, 17, 29),
        (452, 504, 9, 17),
    ]:
        # Branch lengths are schematic.
        line(x, y, X, y, P, 1.5)
    for x, y, Y in [
        (452, 9, 24),
        (504, 9, 17),
        (488, 17, 29),
        (520, 17, 40),
        (444, 24, 40),
        (460, 24, 40),
        (478, 29, 40),
        (498, 29, 40),
    ]:
        line(x, y, x, Y, P, 1.5)
    for x in [444, 460, 478, 498, 520]:
        dot(x, 40, P)
    for j in range(2):
        for x, w in [(438, 19), (459, 7), (468, 28), (498, 22)]:
            box(x, 46 + j * 5, w, 3, [T, U, P, S][rng.integers(4)], 1)
    # Continuous engine band.
    box(6, 98, 536, 133, navy, 9)
    center(274, 113, "helixx   /   Rust engine", 12, white)
    for x, X in [(22, 200), (348, 526)]:
        line(x, 113, X, 113, "#40536D")
    for x in [182, 362]:
        line(x, 130, x, 217, "#334155")
    for x, s in [
        (94, "Double-buffered prefetch"),
        (272, "Bitboard packing"),
        (452, "L3 cache   ·   BK = 256"),
    ]:
        center(x, 134, s, 8.3, white)
    for j, c in enumerate([mint, sky]):
        for i in range(3):
            y = 158 + 23 * ((i + j) % 2)
            x = 23 + i * 52
            if i < 2:
                flow(x + 34, y, x + 52, 339 - y, c, 4)
            box(x, y - 6, 35, 12, c, 3)
            center(
                x + 17.5,
                y,
                ["k", "k + 1", "k + 2", "k + 3"][i + 1 - (i + j) % 2],
                6.6,
                navy,
            )
    center(94, 201, "Fetch k + 1   /   Decode & compute k", 7, mint)
    center(94, 216, "O(1) streaming memory", 7, white, False)
    for i, j in itertools.product(range(8), repeat=2):
        bit = rng.integers(2)
        x, y = 200 + i * 6.4, 148 + j * 6.4
        box(x, y, 5.9, 5.9, ("#1F3654", mint)[bit], 0.7)
        center(x + 3, y + 3, str(bit), 5, navy if bit else "#AED2FF")
    for j in range(8):
        flow(253, 151 + j * 6.4, 291, 156 + j * 5.1, [sky, mint][j % 2], 0.85)
        for i in range(8):
            box(
                292 + i * 6.4,
                154 + j * 5.1,
                5.7,
                3.9,
                [mint, sky, "#395475"][(i + j * j) % 3],
                0.6,
            )
    box(255, 167, 34, 12, "#2854A2", 6)
    a.patches[-1].set_zorder(2.5)
    center(272, 173, "POPCNT", 6.2, white)
    center(272, 211, "Allele bitplanes   →   packed u64 words", 7, white, False)
    for i, j in itertools.product(range(8), repeat=2):
        box(
            376 + i * 5.6,
            150 + j * 5.6,
            5,
            5,
            mint if i // 3 == j // 3 else "#34547C",
            0.5,
        )
    for j in range(8):
        c = mint if j < 4 else sky
        y = 153 + 5.5 * j
        flow(424, y, 450, y, c, 2)
        flow(450, y, 489, 151 + 14 * (j // 2), c, 1.4)
        if j % 2 == 0:
            Y = 151 + 7 * j
            poly([(487, Y - 3), (492, Y), (487, Y + 3)], c)
            box(495, Y - 5, 22, 10, "#304868", 2)
            for i in range(4):
                box(498 + i * 4.2, Y - 3, 3, 6, c, 0.5)
    center(451, 204, "Rayon   ·   parallel SIMD lanes", 7, white)
    for x, s, c in [
        (389, "NEON", mint),
        (449, "AVX2 / AVX-512", sky),
        (511, "Safe fallback", "#CBD5E1"),
    ]:
        center(x, 218, s, 6.6, c)
    # Illustrative plots only. All paths and markers remain vector in PDF.
    for x, s, caption in zip(
        cols,
        ["PopGen & selection", "LD, IBD & ROH", "StatGen & GWAS", "Ancient DNA & tree seqs"],
        [
            "π   ·   FST   ·   XP-EHH",
            "LD r²   ·   IBD segments",
            "PCA   ·   Manhattan plot",
            "PMR   ·   qpDstat   ·   ancIBD",
        ],
    ):
        box(x - 63, 241, 126, 94, "#F4F8FC", 6)
        center(x, 253, s, 8.5)
        center(x, 325, caption, 7, G)
        poly([(x - 4, 231), (x + 4, 231), (x, 236)], navy)
    u = np.linspace(0, 1, 240)
    for j, c in enumerate([T, U, A]):
        y = (
            302
            - j * 6
            + 3 * np.sin(18 * u + j)
            + 2 * np.sin(42 * u + j * 2)
            + np.cos(78 * u)
        )
        if j == 2:
            y -= 28 * np.exp(-(((u - 0.62) / 0.035) ** 2))
        a.fill_between(21 + 104 * u, y, 311, color=c, alpha=0.08)
        path(21 + 104 * u, y, c, 1.35)
    for i in range(22):
        for j in range(i, 22):
            value = np.exp(-(j - i) / 5) * (0.5 + 0.5 * rng.random()) + 0.28 * (
                i // 6 == j // 6
            )
            box(
                157 + (i + j) * 2.3,
                304 - (j - i) * 1.85,
                3,
                2.5,
                plt.cm.Blues(0.12 + 0.85 * min(value, 1)),
                0,
            )
    for x, w, c in [(156, 26, T), (184, 9, S), (195, 32, P), (229, 27, T)]:
        box(x, 310, w, 4, c, 1)
    for x, y, c in [(299, 279, T), (320, 290, P), (298, 302, U)]:
        a.scatter(x + rng.normal(0, 4, 24), y + rng.normal(0, 3, 24), s=3, c=c, lw=0)
    line(331, 266, 331, 313)
    for j in range(8):
        x = 338 + 7 * j + rng.uniform(0, 6, 22)
        y = 311 - rng.exponential(4, 22) - 32 * np.exp(-(((x - 374) / 1.7) ** 2))
        a.scatter(x, np.maximum(y, 265), s=2.3, c=A if j == 5 else [U, T][j % 2], lw=0)
    line(338, 283, 394, 283, A, 0.7, True)
    for j in range(3):
        cuts = [0, 15 + j * 3, 28, 42 - j * 2, 70 + j * 4, 88, 104]
        for i, (l, r) in enumerate(zip(cuts, cuts[1:])):
            box(423 + l, 266 + j * 7, r - l - 0.6, 5, [S, T, S, P, T, S][i], 1)
    y = (
        312
        - 12 * np.exp(-(((u - 0.21) / 0.06) ** 4))
        - 21 * np.exp(-(((u - 0.55) / 0.2) ** 6))
        - 6 * np.exp(-(((u - 0.8) / 0.05) ** 2))
    )
    a.fill_between(423 + 104 * u, y, 313, color=P, alpha=0.16)
    path(423 + 104 * u, y, P, 1.3)
    t(424, 294, "P(IBD)", 6.5, P, True)
    for x, s, sub, c in zip(
        cols,
        ["Python / NumPy", "Dask / xarray", "Standalone CLI", "Rust crate"],
        ["Zero-copy · abi3 · GIL-free", "Chunked arrays", "helixx", "rlib"],
        [T, U, T, U],
    ):
        box(x - 62, 346, 124, 32, "#E5F6F2" if c == T else "#EAF2FF", 16)
        center(x, 356, s, 8.2, c)
        center(x, 368, sub, 7, K, False)
    return save("fig1_architecture")


if __name__ == "__main__":
    architecture()
    benchmarks()
    io()
