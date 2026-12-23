"""Validate and benchmark pairwise distance and Patterson admixture stats vs scikit-allel."""

import subprocess
import tempfile
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import allel
import numpy as np


def bench(fn, reps=9):
    out = fn()
    times = []
    for _ in range(reps):
        t = perf_counter_ns()
        out = fn()
        times.append((perf_counter_ns() - t) / 1e6)
    times.sort()
    return out, (times[0], median(times), times[-1])


def parse_rust(text):
    return {
        parts[0]: tuple(map(float, parts[1:]))
        for parts in (line.split() for line in text.splitlines())
    }


def row(label, rust_t, py_t):
    speedup = py_t[1] / rust_t[1]
    print(
        f"| {label:32} | {rust_t[1]:8.3f} ({rust_t[0]:.3f}–{rust_t[2]:.3f}) "
        f"| {py_t[1]:8.3f} ({py_t[0]:.3f}–{py_t[2]:.3f}) | **{speedup:6.2f}×** |"
    )


def np_pdist(x, metric):
    # x is (n_variants, n_samples); NumPy reference since scipy is optional in .venv.
    t = x.T.astype(float)
    n = t.shape[0]
    out = []
    for i in range(n):
        diff = t[i + 1 :] - t[i]
        if metric == "cityblock":
            out.append(np.sum(np.abs(diff), axis=1))
        elif metric == "euclidean":
            out.append(np.sqrt(np.sum(diff * diff, axis=1)))
        elif metric == "hamming":
            out.append(np.mean(diff != 0, axis=1))
    return np.concatenate(out)


with tempfile.TemporaryDirectory() as tmpdir:
    tmp = Path(tmpdir)
    rng = np.random.default_rng(2026)
    nv, ns = 5000, 120
    gn = rng.integers(0, 3, size=(nv, ns), dtype="i1")
    mk_ac = lambda: np.column_stack(
        (p := rng.integers(1, 99, size=nv), 100 - p)
    ).astype("<u8")
    aca, acb, acc, acd = mk_ac(), mk_ac(), mk_ac(), mk_ac()
    # Add occasional completely-called/high-drift sites
    (tmp / "gn.bin").write_bytes(gn.tobytes())
    for name, arr in [("aca", aca), ("acb", acb), ("acc", acc), ("acd", acd)]:
        (tmp / f"{name}.bin").write_bytes(arr.tobytes())

    rust = parse_rust(
        subprocess.check_output(
            ["target/release/examples/bench_dist_adm", str(tmp)], text=True
        )
    )
    read_f = lambda n: np.fromfile(tmp / n, dtype="<f8")

    print("\n## Pairwise distance & admixture (5,000 variants, 120 samples / 4 pops)\n")
    print(
        "| Workload | helixx ms (min–max) | scikit-allel / NumPy ms (min–max) | Speedup |"
    )
    print("| --- | ---: | ---: | ---: |")

    for metric, key, fname in [
        ("cityblock", "pdist_cityblock", "out_cb.bin"),
        ("euclidean", "pdist_euclidean", "out_euc.bin"),
        ("hamming", "pdist_hamming", "out_ham.bin"),
    ]:
        ref, pt = bench(lambda m=metric: np_pdist(gn, m), reps=5)
        np.testing.assert_allclose(read_f(fname), ref, rtol=1e-12, atol=1e-12)
        row(f"pdist {metric} (numpy)", rust[key], pt)

    a_i, b_i, c_i, d_i = [
        allel.AlleleCountsArray(x.astype(int)) for x in (aca, acb, acc, acd)
    ]

    f2_ref, t_f2 = bench(lambda: allel.patterson_f2(a_i, b_i), reps=19)
    np.testing.assert_allclose(read_f("out_f2.bin"), f2_ref, rtol=1e-12, atol=1e-12)
    row("patterson_f2", rust["patterson_f2"], t_f2)

    af3_ref, t_af3 = bench(
        lambda: allel.average_patterson_f3(c_i, a_i, b_i, blen=200, normed=True),
        reps=19,
    )
    np.testing.assert_allclose(
        read_f("out_f3.bin"), af3_ref[:3], rtol=1e-12, atol=1e-12
    )
    row("average_patterson_f3 (blen=200)", rust["average_patterson_f3"], t_af3)

    ad_ref, t_ad = bench(
        lambda: allel.average_patterson_d(a_i, b_i, c_i, d_i, blen=200), reps=19
    )
    np.testing.assert_allclose(read_f("out_d.bin"), ad_ref[:3], rtol=1e-12, atol=1e-12)
    row("average_patterson_d (blen=200)", rust["average_patterson_d"], t_ad)

    mf3_ref, t_mf3 = bench(
        lambda: allel.moving_patterson_f3(
            c_i, a_i, b_i, size=200, step=50, normed=True
        ),
        reps=19,
    )
    np.testing.assert_allclose(read_f("out_mf3.bin"), mf3_ref, rtol=1e-12, atol=1e-12)
    row("windowed_patterson_f3 (200/50)", rust["windowed_patterson_f3"], t_mf3)

    md_ref, t_md = bench(
        lambda: allel.moving_patterson_d(a_i, b_i, c_i, d_i, size=200, step=50), reps=19
    )
    np.testing.assert_allclose(read_f("out_md.bin"), md_ref, rtol=1e-12, atol=1e-12)
    row("windowed_patterson_d (200/50)", rust["windowed_patterson_d"], t_md)

    fa, fb, fc, fd = [x[:, 1] / x.sum(axis=1) for x in (aca, acb, acc, acd)]
    f4r_ref = float(np.sum((fa - fd) * (fc - fc)) / np.sum((fa - fd) * (fb - fc)))
    np.testing.assert_allclose(read_f("out_f4r.bin"), [f4r_ref], rtol=1e-12, atol=1e-12)
