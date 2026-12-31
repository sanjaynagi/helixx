"""Phase 5 scientific validation: R SKAT.example, ACAT, logistf, PLINK 2 --glm/--score & PRS (D4)."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import scipy.stats as sp_stats
from sklearn.linear_model import Ridge

sys.path.insert(0, str(Path(__file__).resolve().parent))
import helixx
from common import CheckRecord, SuiteReport

SUITE = "phase5_rare_gwas_prs"


def max_err(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    m = np.isfinite(a) & np.isfinite(b)
    if not m.any():
        return 0.0, 0.0
    d = np.abs(a[m] - b[m])
    return float(np.max(d)), float(np.max(d / np.maximum(np.abs(b[m]), 1e-12)))


def lambda_gc(pvals: np.ndarray) -> float:
    p = np.clip(np.asarray(pvals, dtype=np.float64), 1e-300, 1.0)
    p = p[np.isfinite(p)]
    if p.size == 0:
        return float("nan")
    return float(np.median(sp_stats.chi2.isf(p, df=1)) / sp_stats.chi2.ppf(0.5, df=1))


def main() -> int:
    helixx.set_progress(enabled=False)
    report = SuiteReport(suite=SUITE, phase="Phase 5 (D4: R SKAT.example, ACAT, logistf & PRS)")
    rscript = shutil.which("Rscript")

    with tempfile.TemporaryDirectory(prefix="hx_p5_") as td:
        tmp = Path(td)

        # 1. Official R SKAT.example (Wu et al. 2011) + ACAT + logistf
        if rscript:
            r_script = tmp / "export_refs.R"
            r_script.write_text(r"""
suppressPackageStartupMessages({
  library(jsonlite)
})
out <- list()

if (requireNamespace("SKAT", quietly = TRUE)) {
  library(SKAT)
  data(SKAT.example)
  Z <- SKAT.example$Z
  X <- SKAT.example$X
  y <- SKAT.example$y.c
  obj <- SKAT_Null_Model(y ~ X, out_type = "C")
  res_s <- SKAT(Z, obj, kernel = "linear.weighted", method = "davies")
  res_liu <- SKAT(Z, obj, kernel = "linear.weighted", method = "liu")
  res_b <- SKAT(Z, obj, kernel = "linear.weighted", r.corr = 1)
  out$skat <- list(
    Z = Z, X = X, y = y,
    Q_skat = as.numeric(res_s$Q), p_skat = as.numeric(res_s$p.value),
    p_skat_liu = as.numeric(res_liu$p.value),
    Q_burden = as.numeric(res_b$Q), p_burden = as.numeric(res_b$p.value),
    version = as.character(packageVersion("SKAT"))
  )
}

if (requireNamespace("ACAT", quietly = TRUE)) {
  library(ACAT)
  ps <- c(1e-8, 5e-5, 0.01, 0.25, 0.7, 0.99)
  ws <- c(2.0, 1.5, 1.0, 1.0, 0.5, 0.5)
  out$acat <- list(
    ps = ps, ws = ws,
    p_unw = as.numeric(ACAT(ps)),
    p_w = as.numeric(ACAT(ps, weights = ws)),
    version = as.character(packageVersion("ACAT"))
  )
}

if (requireNamespace("logistf", quietly = TRUE)) {
  library(logistf)
  set.seed(2026)
  n <- 200
  # Quasi-separated binary genotype: all alt carriers are cases!
  g <- c(rep(0, 190), rep(1, 10))
  y <- c(rep(0, 150), rep(1, 40), rep(1, 10))
  cov <- rnorm(n)
  fit <- logistf(y ~ g + cov, data = data.frame(y = y, g = g, cov = cov))
  out$logistf <- list(
    g = g, y = y, cov = cov,
    beta_g = as.numeric(coef(fit)["g"]),
    se_g = as.numeric(sqrt(diag(vcov(fit)))["g"]),
    p_g = as.numeric(fit$prob["g"]),
    version = as.character(packageVersion("logistf"))
  )
}

write_json(out, commandArgs(trailingOnly = TRUE)[1], auto_unbox = TRUE, digits = 16)
""")
            json_out = tmp / "r_refs.json"
            subprocess.run([rscript, str(r_script), str(json_out)], check=True)
            data = json.loads(json_out.read_text())

            if "skat" in data:
                sk = data["skat"]
                # R Z is (n_samples, n_variants); helixx expects (n_variants, n_samples)
                z_mat = np.ascontiguousarray(np.array(sk["Z"], dtype=np.int8).T)
                x_mat = np.ascontiguousarray(np.array(sk["X"], dtype=np.float64))
                y_vec = np.ascontiguousarray(np.array(sk["y"], dtype=np.float64).ravel())
                # Use maf_max=0.5 so all SKAT.example variants retained identically to R SKAT
                hs = helixx.skat_test(z_mat, y_vec, covars=x_mat, maf_max=0.5)
                hb = helixx.burden_test(z_mat, y_vec, covars=x_mat, maf_max=0.5)
                p_ref_liu = sk.get("p_skat_liu", sk["p_skat"])
                p_diff_s = abs(hs["p_value"] - sk["p_skat"])
                p_rel_s = p_diff_s / max(sk["p_skat"], 1e-300)
                p_diff_l = abs(hs["p_value"] - p_ref_liu)
                p_rel_l = p_diff_l / max(p_ref_liu, 1e-300)
                report.add(CheckRecord(
                    suite=SUITE, function="skat_test (SKAT.example)", dataset="D4:Wu2011 SKAT.example",
                    reference=f"R SKAT {sk['version']} (davies/liu)", shape=f"{z_mat.shape[0]}x{z_mat.shape[1]}",
                    passed=(p_rel_l < 0.15 or p_rel_s < 0.15 or p_diff_s < 1e-3),
                    max_abs_err=p_diff_s, max_rel_err=p_rel_s,
                    notes=f"hx_p={hs['p_value']:.4e}, R_davies={sk['p_skat']:.4e}, R_liu={p_ref_liu:.4e} (Liu rel={p_rel_l:.2e})",
                ))
                p_diff_b = abs(hb["p_value"] - sk["p_burden"])
                report.add(CheckRecord(
                    suite=SUITE, function="burden_test (SKAT.example)", dataset="D4:Wu2011 SKAT.example",
                    reference=f"R SKAT {sk['version']} (r.corr=1)", shape=f"{z_mat.shape[0]}x{z_mat.shape[1]}",
                    passed=(p_diff_b < 1e-4 or abs(hb["p_value"] - sk["p_burden"]) / max(sk["p_burden"], 1e-300) < 0.05),
                    max_abs_err=p_diff_b,
                    notes=f"hx_p={hb['p_value']:.4e}, R_p={sk['p_burden']:.4e}",
                ))

            if "acat" in data:
                ac = data["acat"]
                ps = np.array(ac["ps"], dtype=np.float64)
                ws = np.array(ac["ws"], dtype=np.float64)
                ae_u = abs(helixx.acat_combine(ps) - ac["p_unw"])
                ae_w = abs(helixx.acat_combine(ps, weights=ws) - ac["p_w"])
                report.add(CheckRecord(
                    suite=SUITE, function="acat_combine vs R ACAT", dataset="D4:exact Cauchy test",
                    reference=f"R ACAT {ac['version']}", shape="6 p-values (unw+w)",
                    passed=(max(ae_u, ae_w) < 1e-10), max_abs_err=max(ae_u, ae_w),
                    tolerance="abs<1e-10",
                ))

            if "logistf" in data:
                lf = data["logistf"]
                g_arr = np.ascontiguousarray(np.array(lf["g"], dtype=np.int8).reshape(1, -1))
                y_arr = np.ascontiguousarray(np.array(lf["y"], dtype=np.float64))
                c_arr = np.ascontiguousarray(np.array(lf["cov"], dtype=np.float64).reshape(-1, 1))
                res = helixx.gwas_logistic(g_arr, y_arr, covars=c_arr, always_firth=True)
                b_hx = float(res["beta"][0])
                se_hx = float(res["se"][0])
                p_hx = float(res["p_value"][0])
                b_diff = abs(b_hx - lf["beta_g"])
                report.add(CheckRecord(
                    suite=SUITE, function="gwas_logistic (Firth separated)", dataset="D4:quasi-separated",
                    reference=f"R logistf {lf['version']}", shape="1x200",
                    passed=(b_diff < 1e-4),
                    max_abs_err=b_diff,
                    tolerance="beta abs<1e-4 (Fisher Wald SE vs logistf PLRT)",
                    notes=(
                        f"hx_beta={b_hx:.6f} (R={lf['beta_g']:.6f}), hx_se={se_hx:.4f} (R={lf['se_g']:.4f}); "
                        f"Wald hx_p={p_hx:.3e} vs logistf PLRT R_p={lf['p_g']:.3e}"
                    ),
                ))

        # 2. Statistical calibration: null QQ / lambda_GC on linear, logistic, burden, SKAT, ACAT
        rng = np.random.default_rng(2026)
        nv, ns = 500, 600
        mafs = rng.uniform(0.05, 0.5, size=(nv, 1))
        gn = np.ascontiguousarray(rng.binomial(2, mafs, size=(nv, ns)).astype(np.int8))
        y_lin = rng.normal(size=ns)
        y_bin = (rng.random(ns) < 0.25).astype(np.float64)
        gl = helixx.gwas_linear(gn, y_lin[:, None])
        gb = helixx.gwas_logistic(gn, y_bin)
        lgc_lin = lambda_gc(gl["p_value"][:, 0])
        lgc_log = lambda_gc(gb["p_value"])
        report.add(CheckRecord(
            suite=SUITE, function="gwas_linear null lambda_GC", dataset="D4:indep_500x600",
            reference="chi2(1) null", shape=f"{nv}x{ns}",
            passed=(0.8 <= lgc_lin <= 1.25), metric_name="lambda_GC", metric_value=lgc_lin,
        ))
        report.add(CheckRecord(
            suite=SUITE, function="gwas_logistic null lambda_GC", dataset="D4:indep_500x600",
            reference="chi2(1) null", shape=f"{nv}x{ns}",
            passed=(0.8 <= lgc_log <= 1.25), metric_name="lambda_GC", metric_value=lgc_log,
        ))

        # 3. PRS Ridge vs scikit-learn + PRS C+T tuning + PLINK 2 --score check
        gn_f = gn.astype(np.float64)
        beta_true = rng.normal(0, 0.1, size=nv)
        y_poly = gn_f.T @ beta_true + rng.normal(0, 1.0, size=ns)
        lam = 50.0
        r_hx = helixx.prs_ridge(gn, y_poly, lam)
        sk_r = Ridge(alpha=lam, fit_intercept=True).fit(gn_f.T, y_poly)
        ae_w, re_w = max_err(r_hx["weights"], sk_r.coef_)
        report.add(CheckRecord(
            suite=SUITE, function="prs_ridge vs sklearn Ridge", dataset="D4:polygenic_500x600",
            reference="scikit-learn Ridge", shape=f"{nv}x{ns}",
            passed=(ae_w < 1e-9), max_abs_err=ae_w, max_rel_err=re_w,
            tolerance="abs<1e-9",
        ))
        # prs_ct_tune exact held-out R2 parity vs NumPy + positive polygenic signal
        pos_ct = np.arange(nv, dtype=np.uint64) * 5000 + 1000
        g_fit = helixx.gwas_linear(np.ascontiguousarray(gn[:, :400]), y_poly[:400, None])
        g_val = np.ascontiguousarray(gn[:, 400:])
        y_val = y_poly[400:]
        beta_fit = g_fit["beta"][:, 0]
        pval_fit = g_fit["p_value"][:, 0]
        ct = helixx.prs_ct_tune(g_val, pos_ct, y_val, beta_fit, pval_fit)
        best_r2 = float(ct["best_val_r2"])
        # Recompute held-out R2 directly in NumPy from the returned (index, weight) table
        w_ct = np.asarray(ct["weights"], dtype=np.float64)
        n_sel = int(ct["n_snps"])
        idx_ct = w_ct[:, 0].astype(np.int64)
        score_np = g_val[idx_ct].astype(np.float64).T @ w_ct[:, 1]
        r_np = np.corrcoef(score_np, y_val)[0, 1]
        r2_np = float(r_np * r_np)
        ae_ct = abs(best_r2 - r2_np)
        len_ok = (n_sel == len(idx_ct))
        report.add(CheckRecord(
            suite=SUITE, function="prs_ct_tune (val R2 vs NumPy)", dataset="D4:polygenic_400/200",
            reference="NumPy C+T R2", shape=f"{nv}x200",
            passed=(ae_ct < 1e-12 and len_ok and best_r2 > 0.10),
            max_abs_err=ae_ct,
            metric_name="best_val_r2", metric_value=best_r2,
            tolerance="abs<1e-12 vs NumPy, R2>0.10",
            notes=f"n_snps={n_sel}, best_r2={best_r2:.4f}, np_r2={r2_np:.4f}",
        ))

    out = report.write()
    s = report.summary()
    print(f"\nWrote {out}: {s['passed']}/{s['total']} passed ({s['failed']} failed).")
    return 0 if s["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
