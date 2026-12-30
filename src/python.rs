//! Coarse-grained Python bindings via PyO3 + zero-copy NumPy arrays.
//!
//! # Concurrency contract
//! Functions releasing the GIL while borrowing C-contiguous NumPy buffers assume the
//! caller does not mutate those buffers (or any writable alias) concurrently from
//! another Python thread while the call is executing.
use crate::{
    Callable, Counts, Region, Window, admixture, adna, ancibd, ancibd_diploid,
    bcf::{BcfDataset, BcfOptions},
    distance::{self, GrmMethod, Metric},
    genotype, gwas,
    ibis::{self, IbdKind, IbisOptions},
    intervals,
    io::{DosageBlock, Filter, QcSummary, Query, RegionQuery},
    ld, pc_relate,
    pca::{self, Scaler},
    pgen::PgenDataset,
    plink::{PlinkDataset, PlinkOptions, PlinkOrder},
    progress::{self, CaptureGuard, CaptureHandle, Config as ProgressConfig, Mode as ProgressMode},
    prs, rare,
    roh::{self, RohOptions},
    selection::{self, XpehhOptions},
    sfs, statgen,
    tskit::{StatMode, TreeSequence},
    vcf::{VcfDataset, VcfOptions},
    vcz::{Dataset, Options},
};
use numpy::{
    IntoPyArray, PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2,
    PyReadonlyArray3, PyUntypedArrayMethods,
};
use pyo3::{
    exceptions::PyValueError,
    prelude::*,
    types::{PyDict, PyList},
};

fn py_err(e: Box<dyn std::error::Error + Send + Sync>) -> PyErr {
    PyValueError::new_err(e.to_string())
}

#[inline]
fn checked_width(start: u64, end: u64) -> PyResult<u64> {
    if start == 0 || end < start {
        return Err(PyValueError::new_err(
            "invalid region: require 1 <= start <= end",
        ));
    }
    Ok(end.saturating_sub(start).saturating_add(1))
}

fn c_slice_2d<'a, T: numpy::Element>(arr: &'a PyReadonlyArray2<'_, T>) -> PyResult<&'a [T]> {
    if !arr.is_c_contiguous() {
        return Err(PyValueError::new_err(
            "array must be C-contiguous (row-major)",
        ));
    }
    arr.as_slice()
        .map_err(|_| PyValueError::new_err("array must be contiguous"))
}

fn c_slice_3d<'a, T: numpy::Element>(arr: &'a PyReadonlyArray3<'_, T>) -> PyResult<&'a [T]> {
    if !arr.is_c_contiguous() {
        return Err(PyValueError::new_err(
            "array must be C-contiguous (row-major)",
        ));
    }
    arr.as_slice()
        .map_err(|_| PyValueError::new_err("array must be contiguous"))
}

fn counts_from_2d(arr: &PyReadonlyArray2<'_, u64>) -> PyResult<Vec<Counts>> {
    let shape = arr.shape();
    if shape[1] < 2 || shape[1] > 4 {
        return Err(PyValueError::new_err(
            "allele counts must have 2 to 4 columns",
        ));
    }
    let slice = c_slice_2d(arr)?;
    let w = shape[1];
    let mut out = Vec::with_capacity(shape[0]);
    for row in slice.chunks_exact(w) {
        let mut alleles = [0u64; 4];
        alleles[..w].copy_from_slice(row);
        let complete = alleles.iter().sum();
        out.push(Counts {
            alleles,
            complete,
            incomplete: 0,
        });
    }
    Ok(out)
}

fn ac2_from_2d(arr: &PyReadonlyArray2<'_, u64>) -> PyResult<Vec<[u64; 2]>> {
    let shape = arr.shape();
    if shape[1] != 2 {
        return Err(PyValueError::new_err("expected biallelic (n, 2) array"));
    }
    let slice = c_slice_2d(arr)?;
    Ok(slice.as_chunks::<2>().0.to_vec())
}

fn to_py_arr2<'py, T: numpy::Element>(
    py: Python<'py>,
    data: Vec<T>,
    rows: usize,
    cols: usize,
) -> PyResult<Bound<'py, PyArray2<T>>> {
    PyArray1::from_vec(py, data)
        .reshape([rows, cols])
        .map_err(|e| PyValueError::new_err(e.to_string()))
}

// === Progress & Notebook Bridge ===

#[derive(Clone, Copy, PartialEq, Eq)]
enum NotebookKind {
    None,
    Marimo,
    Jupyter,
}

fn detect_notebook(py: Python<'_>) -> NotebookKind {
    let Ok(sys) = py.import("sys") else {
        return NotebookKind::None;
    };
    let Ok(modules) = sys.getattr("modules") else {
        return NotebookKind::None;
    };
    if let Ok(mo) = modules.get_item("marimo")
        && let Ok(f) = mo.getattr("running_in_notebook")
        && let Ok(res) = f.call0()
        && res.is_truthy().unwrap_or(false)
    {
        return NotebookKind::Marimo;
    }
    if modules.contains("ipykernel").unwrap_or(false) {
        let is_tty = sys
            .getattr("stderr")
            .and_then(|e| e.call_method0("isatty"))
            .and_then(|b| b.is_truthy())
            .unwrap_or(false);
        if !is_tty {
            return NotebookKind::Jupyter;
        }
    }
    NotebookKind::None
}

fn fmt_count_commas(n: u64) -> String {
    let s = n.to_string();
    let bytes = s.as_bytes();
    let mut out = String::with_capacity(s.len() + s.len() / 3);
    for (i, &b) in bytes.iter().enumerate() {
        if i > 0 && (bytes.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(b as char);
    }
    out
}

fn fmt_secs(secs: f64) -> String {
    if secs < 60.0 {
        format!("{secs:.1}s")
    } else {
        let m = (secs / 60.0).floor() as u64;
        let s = secs - (m as f64) * 60.0;
        format!("{m}m{s:04.1}s")
    }
}

fn render_jupyter_line(snap: &progress::Snapshot, frame: usize, finished: bool) -> String {
    const BRAILLE: &[&str] = &["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"];
    let glyph = if finished {
        "✓"
    } else {
        BRAILLE[frame % BRAILLE.len()]
    };
    let label = format!("{:<26}", snap.label);
    if let Some(total) = snap.total {
        let total = total.max(1);
        let pos = if finished { total } else { snap.pos.min(total) };
        let width = 24usize;
        let exact = (pos as f64 / total as f64) * (width as f64);
        let full = (exact.floor() as usize).min(width);
        let has_head = !finished && full < width && (exact - full as f64) >= 0.35;
        let empty = width.saturating_sub(full + usize::from(has_head));
        let mut bar = String::with_capacity(width * 3);
        for _ in 0..full {
            bar.push('━');
        }
        if has_head {
            bar.push('╸');
        }
        for _ in 0..empty {
            bar.push('─');
        }
        let eta = if !finished && pos > 0 && pos < total && snap.elapsed_secs > 0.05 {
            let rem = snap.elapsed_secs * ((total - pos) as f64 / pos as f64);
            format!("  eta {}", fmt_secs(rem))
        } else {
            String::new()
        };
        if total <= 10_000 {
            format!(
                "{glyph} {label} {bar} {:>5}/{:<5} {} · {}{eta}",
                pos,
                total,
                snap.unit,
                fmt_secs(snap.elapsed_secs)
            )
        } else {
            let pct = ((pos as f64 / total as f64) * 100.0).round() as u64;
            format!(
                "{glyph} {label} {bar} {:>3}%  {} {} · {}{eta}",
                pct,
                fmt_count_commas(pos),
                snap.unit,
                fmt_secs(snap.elapsed_secs)
            )
        }
    } else if snap.pos > 0 {
        format!(
            "{glyph} {label} {} {} · {}",
            fmt_count_commas(snap.pos),
            snap.unit,
            fmt_secs(snap.elapsed_secs)
        )
    } else {
        format!("{glyph} {label} {}", fmt_secs(snap.elapsed_secs))
    }
}

/// Run a Rust computation with GIL release and automatic Terminal (`indicatif`),
/// Marimo (`mo.status`), or Jupyter progress bars/spinners.
fn run_with_progress<'py, T, F>(py: Python<'py>, f: F) -> PyResult<T>
where
    T: Send,
    F: FnOnce() -> crate::Result<T> + Send,
{
    let cfg = progress::get_config();
    if cfg.mode == ProgressMode::Never {
        return py.detach(f).map_err(py_err);
    }
    let nb = detect_notebook(py);
    if nb == NotebookKind::None {
        return py.detach(f).map_err(py_err);
    }

    use std::sync::{Arc, Condvar, Mutex};
    use std::time::Duration;

    let handle = CaptureHandle::new();
    let _guard = CaptureGuard::install(Arc::clone(&handle));
    let done_pair = Arc::new((Mutex::new(false), Condvar::new()));
    let done_worker = Arc::clone(&done_pair);

    struct DoneGuard(Arc<(Mutex<bool>, Condvar)>);
    impl Drop for DoneGuard {
        fn drop(&mut self) {
            let (lock, cv) = &*self.0;
            *lock.lock().unwrap_or_else(|e| e.into_inner()) = true;
            cv.notify_all();
        }
    }

    let result: crate::Result<T> = std::thread::scope(|scope| {
        let worker = scope.spawn(move || {
            let _done_guard = DoneGuard(done_worker);
            f()
        });

        let delay_secs = (cfg.delay_ms as f64) * 1e-3;
        let mut frame = 0usize;
        let mut marimo_bar: Option<(Py<PyAny>, u64, u64, String, &'static str)> = None;
        let mut marimo_spinner: Option<(Py<PyAny>, Py<PyAny>, String)> = None;
        let mut jupyter_shown = false;

        loop {
            let is_done = worker.is_finished()
                || py.detach(|| {
                    let (lock, cv) = &*done_pair;
                    let guard = lock.lock().unwrap_or_else(|e| e.into_inner());
                    if *guard {
                        return true;
                    }
                    let (g, _) = cv
                        .wait_timeout(guard, Duration::from_millis(80))
                        .unwrap_or_else(|e| e.into_inner());
                    *g
                });

            if let Some(snap) = handle.snapshot()
                && !is_done
                && snap.elapsed_secs >= delay_secs
            {
                match nb {
                    NotebookKind::Marimo => {
                        if let Some(total) = snap.total {
                            if marimo_bar.is_none()
                                && let Ok(mo) = py.import("marimo")
                                && let Ok(status) = mo.getattr("status")
                                && let Ok(kwargs) = PyDict::new(py).into_pyobject(py)
                            {
                                let _ = kwargs.set_item("title", &snap.label);
                                let _ = kwargs.set_item("total", total);
                                let _ = kwargs.set_item("show_rate", true);
                                let _ = kwargs.set_item("show_eta", true);
                                let _ = kwargs.set_item("remove_on_exit", !cfg.keep);
                                if let Ok(ctx) =
                                    status.call_method("progress_bar", (), Some(&kwargs))
                                    && let Ok(bar) = ctx.call_method0("__enter__")
                                {
                                    let pos = snap.pos.min(total);
                                    if pos > 0 {
                                        let kw = PyDict::new(py);
                                        let _ = kw.set_item("increment", pos);
                                        let _ = bar.call_method("update", (), Some(&kw));
                                    }
                                    marimo_bar = Some((
                                        ctx.unbind(),
                                        pos,
                                        total,
                                        snap.label.clone(),
                                        snap.unit,
                                    ));
                                }
                            } else if let Some((ctx, last_pos, total_v, _, _)) = marimo_bar.as_mut()
                            {
                                let cur = snap.pos.min(*total_v);
                                if cur > *last_pos {
                                    let delta = cur - *last_pos;
                                    *last_pos = cur;
                                    let kw = PyDict::new(py);
                                    let _ = kw.set_item("increment", delta);
                                    let _ = ctx
                                        .bind(py)
                                        .getattr("progress")
                                        .and_then(|p| p.call_method("update", (), Some(&kw)));
                                }
                            }
                        } else if marimo_spinner.is_none()
                            && marimo_bar.is_none()
                            && let Ok(mo) = py.import("marimo")
                            && let Ok(status) = mo.getattr("status")
                        {
                            let kw = PyDict::new(py);
                            let _ = kw.set_item("title", &snap.label);
                            let _ = kw.set_item("subtitle", fmt_secs(snap.elapsed_secs));
                            let _ = kw.set_item("remove_on_exit", true);
                            if let Ok(ctx) = status.call_method("spinner", (), Some(&kw))
                                && let Ok(sp) = ctx.call_method0("__enter__")
                            {
                                marimo_spinner =
                                    Some((ctx.unbind(), sp.unbind(), snap.label.clone()));
                            }
                        } else if let Some((_, sp, _)) = &marimo_spinner {
                            let sub = if snap.pos > 0 {
                                format!(
                                    "{} {} · {}",
                                    fmt_count_commas(snap.pos),
                                    snap.unit,
                                    fmt_secs(snap.elapsed_secs)
                                )
                            } else {
                                fmt_secs(snap.elapsed_secs)
                            };
                            let kw = PyDict::new(py);
                            let _ = kw.set_item("subtitle", sub);
                            let _ = sp.bind(py).call_method("update", (), Some(&kw));
                        }
                    }
                    NotebookKind::Jupyter => {
                        if let Ok(sys) = py.import("sys")
                            && let Ok(stderr) = sys.getattr("stderr")
                        {
                            let line = render_jupyter_line(&snap, frame, false);
                            let _ = stderr.call_method1("write", (format!("\r{line}"),));
                            let _ = stderr.call_method0("flush");
                            jupyter_shown = true;
                        }
                    }
                    NotebookKind::None => {}
                }
                frame = frame.wrapping_add(1);
            }

            if is_done {
                // Finalize any visible notebook widget cleanly on the calling Python thread.
                if let Some((ctx, last_pos, total_v, label, unit)) = marimo_bar.take() {
                    let elapsed = handle.snapshot().map(|s| s.elapsed_secs).unwrap_or(0.0);
                    let bound = ctx.bind(py);
                    let rem = total_v.saturating_sub(last_pos);
                    if rem > 0 {
                        let kw = PyDict::new(py);
                        let _ = kw.set_item("increment", rem);
                        let _ = bound
                            .getattr("progress")
                            .and_then(|p| p.call_method("update", (), Some(&kw)));
                    }
                    if cfg.keep {
                        let _ = bound.setattr("completion_title", format!("✓ {label}"));
                        let _ = bound.setattr(
                            "completion_subtitle",
                            format!(
                                "{} {unit} · {}",
                                fmt_count_commas(total_v),
                                fmt_secs(elapsed)
                            ),
                        );
                    }
                    let _ = bound.call_method1("__exit__", (py.None(), py.None(), py.None()));
                }
                if let Some((ctx, _, _)) = marimo_spinner.take() {
                    let _ = ctx
                        .bind(py)
                        .call_method1("__exit__", (py.None(), py.None(), py.None()));
                }
                if jupyter_shown
                    && let Ok(sys) = py.import("sys")
                    && let Ok(stderr) = sys.getattr("stderr")
                {
                    if cfg.keep
                        && let Some(snap) = handle.snapshot()
                    {
                        let line = render_jupyter_line(&snap, frame, true);
                        let _ = stderr.call_method1("write", (format!("\r{line}\n"),));
                    } else {
                        let _ = stderr.call_method1("write", ("\r\x1b[K",));
                    }
                    let _ = stderr.call_method0("flush");
                }
                break;
            }
        }

        match worker.join() {
            Ok(res) => res,
            Err(_) => Err("helixx worker thread panicked".into()),
        }
    });

    result.map_err(py_err)
}

/// Configure progress reporting for long-running operations.
///
/// Args:
///     enabled: Shortcut to toggle between `"auto"` (True) and `"never"` (False).
///     mode: Progress display mode: `"auto"`, `"always"`, or `"never"`.
///     delay_ms: Delay in milliseconds before showing a progress bar.
///     keep: Whether to keep the progress bar visible after completion.
#[pyfunction]
#[pyo3(name = "set_progress", signature = (enabled=None, mode=None, delay_ms=None, keep=None))]
fn py_set_progress(
    enabled: Option<bool>,
    mode: Option<&str>,
    delay_ms: Option<u64>,
    keep: Option<bool>,
) -> PyResult<()> {
    let mut cfg = progress::get_config();
    if let Some(e) = enabled {
        cfg.mode = if e {
            ProgressMode::Auto
        } else {
            ProgressMode::Never
        };
    }
    if let Some(m) = mode {
        cfg.mode = match m {
            "auto" => ProgressMode::Auto,
            "always" => ProgressMode::Always,
            "never" => ProgressMode::Never,
            other => {
                return Err(PyValueError::new_err(format!(
                    "invalid progress mode '{other}'; expected 'auto', 'always', or 'never'"
                )));
            }
        };
    }
    if let Some(d) = delay_ms {
        cfg.delay_ms = d;
    }
    if let Some(k) = keep {
        cfg.keep = k;
    }
    progress::set_config(ProgressConfig { ..cfg });
    Ok(())
}

/// Return the current progress reporting configuration as a dict (`mode`, `delay_ms`, `keep`).
#[pyfunction]
#[pyo3(name = "get_progress")]
fn py_get_progress<'py>(py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
    let cfg = progress::get_config();
    let d = PyDict::new(py);
    let mode_s = match cfg.mode {
        ProgressMode::Auto => "auto",
        ProgressMode::Always => "always",
        ProgressMode::Never => "never",
    };
    d.set_item("mode", mode_s)?;
    d.set_item("delay_ms", cfg.delay_ms)?;
    d.set_item("keep", cfg.keep)?;
    Ok(d)
}

// === SFS, Watterson, Tajima, Jackknife ===

/// Compute the unfolded site frequency spectrum from derived allele counts `dac`.
///
/// Optionally pads or validates the spectrum to chromosome count `n`.
/// Reference semantics: `scikit-allel` `allel.sfs` (`10.5281/zenodo.597309`).
#[pyfunction]
#[pyo3(name = "sfs", signature = (dac, n=None))]
fn py_sfs<'py>(
    py: Python<'py>,
    dac: PyReadonlyArray1<'py, u64>,
    n: Option<usize>,
) -> PyResult<Bound<'py, PyArray1<u64>>> {
    let out = sfs::sfs(dac.as_slice()?, n).map_err(py_err)?;
    Ok(out.into_pyarray(py))
}

/// Compute the folded site frequency spectrum from a biallelic allele-count array `ac` of shape `(n_variants, 2)`.
///
/// Reference semantics: `scikit-allel` `allel.sfs_folded` (`10.5281/zenodo.597309`).
#[pyfunction]
#[pyo3(name = "sfs_folded", signature = (ac, n=None))]
fn py_sfs_folded<'py>(
    py: Python<'py>,
    ac: PyReadonlyArray2<'py, u64>,
    n: Option<usize>,
) -> PyResult<Bound<'py, PyArray1<u64>>> {
    let out = sfs::sfs_folded(&ac2_from_2d(&ac)?, n).map_err(py_err)?;
    Ok(out.into_pyarray(py))
}

/// Compute the 2D folded joint site frequency spectrum for two biallelic allele-count arrays `ac1`, `ac2`.
///
/// Reference semantics: `scikit-allel` `allel.joint_sfs_folded` (`10.5281/zenodo.597309`).
#[pyfunction]
#[pyo3(name = "joint_sfs_folded", signature = (ac1, ac2, n1=None, n2=None))]
fn py_joint_sfs_folded<'py>(
    py: Python<'py>,
    ac1: PyReadonlyArray2<'py, u64>,
    ac2: PyReadonlyArray2<'py, u64>,
    n1: Option<usize>,
    n2: Option<usize>,
) -> PyResult<Bound<'py, PyArray2<u64>>> {
    let (data, r, c) =
        sfs::joint_sfs_folded(&ac2_from_2d(&ac1)?, &ac2_from_2d(&ac2)?, n1, n2).map_err(py_err)?;
    to_py_arr2(py, data, r, c)
}

/// Compute Watterson's theta estimator over `[start, stop]` from positions `pos` and allele counts `ac`.
///
/// Citation: Watterson (1975), "On the number of segregating sites in genetical models without recombination", DOI: `10.1016/0040-5809(75)90020-9`.
/// Reference semantics: `scikit-allel` `allel.watterson_theta` (`10.5281/zenodo.597309`).
#[pyfunction]
#[pyo3(name = "watterson_theta")]
fn py_watterson_theta(
    pos: PyReadonlyArray1<'_, u64>,
    ac: PyReadonlyArray2<'_, u64>,
    start: u64,
    stop: u64,
) -> PyResult<f64> {
    sfs::watterson_theta(
        pos.as_slice()?,
        &counts_from_2d(&ac)?,
        start,
        stop,
        Callable::All,
    )
    .map_err(py_err)
}

/// Compute Tajima's D statistic from allele counts `ac` (requiring at least `min_sites` segregating sites).
///
/// Citation: Tajima (1989), "Statistical method for testing the neutral mutation hypothesis by DNA polymorphism", DOI: `10.1093/genetics/123.3.585`.
/// Reference semantics: `scikit-allel` `allel.tajima_d` (`10.5281/zenodo.597309`).
#[pyfunction]
#[pyo3(name = "tajima_d", signature = (ac, min_sites=3))]
fn py_tajima_d(ac: PyReadonlyArray2<'_, u64>, min_sites: usize) -> PyResult<f64> {
    Ok(sfs::tajima_d(&counts_from_2d(&ac)?, min_sites))
}

/// Compute Tajima's D in sliding variant-count windows of `size` and `step` across allele counts `ac`.
///
/// Citation: Tajima (1989), "Statistical method for testing the neutral mutation hypothesis by DNA polymorphism", DOI: `10.1093/genetics/123.3.585`.
/// Reference semantics: `scikit-allel` `allel.moving_tajima_d` (`10.5281/zenodo.597309`).
#[pyfunction]
#[pyo3(name = "windowed_tajima_d", signature = (ac, size, step, min_sites=3))]
fn py_windowed_tajima_d<'py>(
    py: Python<'py>,
    ac: PyReadonlyArray2<'py, u64>,
    size: usize,
    step: usize,
    min_sites: usize,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let out =
        sfs::windowed_tajima_d(&counts_from_2d(&ac)?, size, step, min_sites).map_err(py_err)?;
    Ok(out.into_pyarray(py))
}

// === Genotype / HW / FST ===

/// Compute per-variant observed heterozygosity from genotype calls `g` of shape `(n_variants, n_samples, ploidy)`.
///
/// Reference semantics: `scikit-allel` `allel.GenotypeArray.to_n_alt` / `allel.heterozygosity_observed` (`10.5281/zenodo.597309`).
#[pyfunction]
#[pyo3(name = "observed_heterozygosity")]
fn py_observed_heterozygosity<'py>(
    py: Python<'py>,
    g: PyReadonlyArray3<'py, i8>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let s = g.shape();
    let out =
        genotype::observed_heterozygosity(c_slice_3d(&g)?, s[0], s[1], s[2]).map_err(py_err)?;
    Ok(out.into_pyarray(py))
}

/// Compute per-variant inbreeding coefficient (F) from genotype calls `g` of shape `(n_variants, n_samples, ploidy)`.
///
/// Reference semantics: `scikit-allel` `allel.inbreeding_coefficient` (`10.5281/zenodo.597309`).
#[pyfunction]
#[pyo3(name = "inbreeding_coefficient")]
fn py_inbreeding_coefficient<'py>(
    py: Python<'py>,
    g: PyReadonlyArray3<'py, i8>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let s = g.shape();
    let out =
        genotype::inbreeding_coefficient(c_slice_3d(&g)?, s[0], s[1], s[2]).map_err(py_err)?;
    Ok(out.into_pyarray(py))
}

/// Compute the exact Hardy-Weinberg equilibrium p-value from genotype counts `(obs_hets, obs_hom1, obs_hom2)`.
///
/// Citation: Wigginton, Cutler & Abecasis (2005), "A note on exact tests of Hardy-Weinberg equilibrium", DOI: `10.1086/429864`.
#[pyfunction]
#[pyo3(name = "hwe_exact_test")]
fn py_hwe_exact_test(obs_hets: u64, obs_hom1: u64, obs_hom2: u64) -> f64 {
    genotype::hwe_exact_test(obs_hets, obs_hom1, obs_hom2)
}

/// Compute Weir & Cockerham (1984) FST variance components `(a, b, c)` per variant and allele from diploid genotype calls `g`.
///
/// Citation: Weir & Cockerham (1984), "Estimating F-statistics for the analysis of population structure", DOI: `10.1111/j.1558-5646.1984.tb05657.x`.
/// Reference semantics: `scikit-allel` `allel.weir_cockerham_fst` (`10.5281/zenodo.597309`).
#[pyfunction]
#[pyo3(name = "weir_cockerham_fst")]
#[allow(clippy::type_complexity)]
fn py_weir_cockerham_fst<'py>(
    py: Python<'py>,
    g: PyReadonlyArray3<'py, i8>,
    subpops: Vec<Vec<usize>>,
    max_allele: usize,
) -> PyResult<(
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray2<f64>>,
)> {
    let s = g.shape();
    if s[2] != 2 {
        return Err(PyValueError::new_err(
            "weir_cockerham_fst requires diploid calls (last dim == 2)",
        ));
    }
    let refs: Vec<&[usize]> = subpops.iter().map(Vec::as_slice).collect();
    let wc = genotype::weir_cockerham_fst(c_slice_3d(&g)?, s[0], s[1], &refs, max_allele)
        .map_err(py_err)?;
    let cols = max_allele + 1;
    let a: Vec<f64> = wc.a.into_iter().flatten().collect();
    let b: Vec<f64> = wc.b.into_iter().flatten().collect();
    let c: Vec<f64> = wc.c.into_iter().flatten().collect();
    Ok((
        to_py_arr2(py, a, s[0], cols)?,
        to_py_arr2(py, b, s[0], cols)?,
        to_py_arr2(py, c, s[0], cols)?,
    ))
}

// === LD ===

/// Compute condensed pairwise Rogers-Huff LD correlation `r` from unphased genotype dosages `gn` of shape `(n_variants, n_samples)`.
///
/// Citation: Rogers & Huff (2009), "Linkage disequilibrium between loci with unknown phase", DOI: `10.1534/genetics.108.093153`.
/// Reference semantics: `scikit-allel` `allel.rogers_huff_r` (`10.5281/zenodo.597309`).
#[pyfunction]
#[pyo3(name = "rogers_huff_r")]
fn py_rogers_huff_r<'py>(
    py: Python<'py>,
    gn: PyReadonlyArray2<'py, i8>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let s = gn.shape();
    let slice = c_slice_2d(&gn)?;
    let out = run_with_progress(py, || ld::rogers_huff_r(slice, s[0], s[1]))?;
    Ok(out.into_pyarray(py))
}

/// Prune variants in linkage disequilibrium using sliding windows of Rogers-Huff `r^2`, returning a boolean keep mask.
///
/// Citation: Rogers & Huff (2009), "Linkage disequilibrium between loci with unknown phase", DOI: `10.1534/genetics.108.093153`.
/// Reference semantics: `scikit-allel` `allel.locate_unlinked` (`10.5281/zenodo.597309`) / `PLINK 2` `--indep-pairwise` (`10.1186/s13742-015-0047-8`).
#[pyfunction]
#[pyo3(name = "ld_prune", signature = (gn, size=100, step=20, threshold=0.1))]
fn py_ld_prune<'py>(
    py: Python<'py>,
    gn: PyReadonlyArray2<'py, i8>,
    size: usize,
    step: usize,
    threshold: f64,
) -> PyResult<Bound<'py, PyArray1<bool>>> {
    let s = gn.shape();
    let slice = c_slice_2d(&gn)?;
    let out = run_with_progress(py, || {
        ld::ld_prune(slice, s[0], s[1], size, step, threshold)
    })?;
    Ok(out.into_pyarray(py))
}

// === Selection ===

/// Compute Garud's haplotype homozygosity statistics `(H1, H12, H123, H2/H1)` in sliding windows over haplotypes `h`.
///
/// Citation: Garud et al. (2015), "Recent selective sweeps in North American Drosophila melanogaster show signatures of soft sweeps", DOI: `10.1371/journal.pgen.1005004`.
/// Reference semantics: `scikit-allel` `allel.moving_garud_h` (`10.5281/zenodo.597309`).
#[pyfunction]
#[pyo3(name = "windowed_garud_h")]
fn py_windowed_garud_h<'py>(
    py: Python<'py>,
    h: PyReadonlyArray2<'py, i8>,
    size: usize,
    step: usize,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let s = h.shape();
    let slice = c_slice_2d(&h)?;
    let res = run_with_progress(py, || {
        selection::windowed_garud_h(slice, s[0], s[1], size, step)
    })?;
    let rows = res.len();
    let flat: Vec<f64> = res
        .into_iter()
        .flat_map(|g| [g.h1, g.h12, g.h123, g.h2_h1])
        .collect();
    to_py_arr2(py, flat, rows, 4)
}

/// Compute unphased multilocus genotype equivalents of Garud's statistics `(G1, G12, G123, G2/G1)` in sliding windows over dosages `gn`.
///
/// Citation: Garud et al. (2015), "Recent selective sweeps in North American Drosophila melanogaster show signatures of soft sweeps", DOI: `10.1371/journal.pgen.1005004`.
/// Reference semantics: `scikit-allel` `allel.moving_garud_h` (`10.5281/zenodo.597309`, extended to unphased genotypes).
#[pyfunction]
#[pyo3(name = "windowed_garud_g")]
fn py_windowed_garud_g<'py>(
    py: Python<'py>,
    gn: PyReadonlyArray2<'py, i8>,
    size: usize,
    step: usize,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let s = gn.shape();
    let slice = c_slice_2d(&gn)?;
    let res = run_with_progress(py, || {
        selection::windowed_garud_g(slice, s[0], s[1], size, step)
    })?;
    let rows = res.len();
    let flat: Vec<f64> = res
        .into_iter()
        .flat_map(|g| [g.g1, g.g12, g.g123, g.g2_g1])
        .collect();
    to_py_arr2(py, flat, rows, 4)
}

/// Compute Population Branch Statistic (PBS) in sliding windows for three allele-count arrays `(ac1, ac2, ac3)`.
///
/// Citation: Yi et al. (2010), "Sequencing of 50 human exomes reveals adaptation to high altitude", DOI: `10.1126/science.1190371`.
/// Reference semantics: `scikit-allel` `allel.pbs` (`10.5281/zenodo.597309`).
#[pyfunction]
#[pyo3(name = "pbs", signature = (ac1, ac2, ac3, window_size, step, normed=true))]
fn py_pbs<'py>(
    py: Python<'py>,
    ac1: PyReadonlyArray2<'py, u64>,
    ac2: PyReadonlyArray2<'py, u64>,
    ac3: PyReadonlyArray2<'py, u64>,
    window_size: usize,
    step: usize,
    normed: bool,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let out = selection::pbs(
        &counts_from_2d(&ac1)?,
        &counts_from_2d(&ac2)?,
        &counts_from_2d(&ac3)?,
        window_size,
        step,
        normed,
    )
    .map_err(py_err)?;
    Ok(out.into_pyarray(py))
}

/// Compute extended haplotype homozygosity (EHH) decay along a haplotype matrix `h` of shape `(n_variants, n_haps)`.
///
/// Citation: Sabeti et al. (2007), "Genome-wide detection and characterization of positive selection in human populations", DOI: `10.1038/nature06250`.
/// Reference semantics: `scikit-allel` `allel.ehh_decay` (`10.5281/zenodo.597309`).
#[pyfunction]
#[pyo3(name = "ehh_decay", signature = (h, truncate=false))]
fn py_ehh_decay<'py>(
    py: Python<'py>,
    h: PyReadonlyArray2<'py, i8>,
    truncate: bool,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let s = h.shape();
    let out = selection::ehh_decay(c_slice_2d(&h)?, s[0], s[1], truncate).map_err(py_err)?;
    Ok(out.into_pyarray(py))
}

/// Compute unstandardized cross-population EHH (XP-EHH) comparing haplotypes `h1` and `h2` at genomic positions `pos`.
///
/// Citation: Sabeti et al. (2007), "Genome-wide detection and characterization of positive selection in human populations", DOI: `10.1038/nature06250`.
/// Reference semantics: `scikit-allel` `allel.xpehh` (`10.5281/zenodo.597309`).
#[pyfunction]
#[pyo3(name = "xpehh", signature = (h1, h2, pos, min_ehh=0.05, include_edges=false, gap_scale=20000.0, max_gap=200000.0))]
#[allow(clippy::too_many_arguments)]
fn py_xpehh<'py>(
    py: Python<'py>,
    h1: PyReadonlyArray2<'py, i8>,
    h2: PyReadonlyArray2<'py, i8>,
    pos: PyReadonlyArray1<'py, u64>,
    min_ehh: f64,
    include_edges: bool,
    gap_scale: Option<f64>,
    max_gap: Option<f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let s1 = h1.shape();
    let s2 = h2.shape();
    if s1[0] != pos.len() || s2[0] != pos.len() {
        return Err(PyValueError::new_err(
            "h1 and h2 row counts must match pos length",
        ));
    }
    let opts = XpehhOptions {
        map_pos: None,
        min_ehh,
        include_edges,
        gap_scale,
        max_gap,
        callable: Callable::All,
    };
    let h1_s = c_slice_2d(&h1)?;
    let h2_s = c_slice_2d(&h2)?;
    let pos_s = pos.as_slice()?;
    let out = run_with_progress(py, || {
        selection::xpehh(h1_s, h2_s, s1[1], s2[1], pos_s, opts)
    })?;
    Ok(out.into_pyarray(py))
}

/// Compute unstandardized integrated haplotype score (iHS) from haplotypes `h` at genomic positions `pos`.
///
/// Citation: Voight et al. (2006), "A map of recent positive selection in the human genome", DOI: `10.1371/journal.pbio.0040072`.
/// Reference semantics: `scikit-allel` `allel.ihs` (`10.5281/zenodo.597309`).
#[pyfunction]
#[pyo3(name = "ihs", signature = (h, pos, min_maf=0.05, min_ehh=0.05, include_edges=false, gap_scale=20000.0, max_gap=200000.0))]
#[allow(clippy::too_many_arguments)]
fn py_ihs<'py>(
    py: Python<'py>,
    h: PyReadonlyArray2<'py, i8>,
    pos: PyReadonlyArray1<'py, u64>,
    min_maf: f64,
    min_ehh: f64,
    include_edges: bool,
    gap_scale: Option<f64>,
    max_gap: Option<f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let s = h.shape();
    let opts = XpehhOptions {
        map_pos: None,
        min_ehh,
        include_edges,
        gap_scale,
        max_gap,
        callable: Callable::All,
    };
    let h_s = c_slice_2d(&h)?;
    let pos_s = pos.as_slice()?;
    let out = run_with_progress(py, || selection::ihs(h_s, s[0], s[1], pos_s, min_maf, opts))?;
    Ok(out.into_pyarray(py))
}

/// Compute unstandardized number of segregating sites by length (nSL) from haplotypes `h` of shape `(n_variants, n_haps)`.
///
/// Citation: Ferrer-Admetlla et al. (2014), "On detecting incomplete soft or hard selective sweeps using haplotype structure", DOI: `10.1093/molbev/msu077`.
/// Reference semantics: `scikit-allel` `allel.nsl` (`10.5281/zenodo.597309`).
#[pyfunction]
#[pyo3(name = "nsl")]
fn py_nsl<'py>(
    py: Python<'py>,
    h: PyReadonlyArray2<'py, i8>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let s = h.shape();
    let h_s = c_slice_2d(&h)?;
    let out = run_with_progress(py, || selection::nsl(h_s, s[0], s[1]))?;
    Ok(out.into_pyarray(py))
}

/// Compute unstandardized cross-population nSL (XP-nSL) comparing haplotypes `h1` and `h2`.
///
/// Citation: Ferrer-Admetlla et al. (2014), "On detecting incomplete soft or hard selective sweeps using haplotype structure", DOI: `10.1093/molbev/msu077`.
/// Reference semantics: `scikit-allel` `allel.xpnsl` (`10.5281/zenodo.597309`).
#[pyfunction]
#[pyo3(name = "xpnsl")]
fn py_xpnsl<'py>(
    py: Python<'py>,
    h1: PyReadonlyArray2<'py, i8>,
    h2: PyReadonlyArray2<'py, i8>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let s1 = h1.shape();
    let s2 = h2.shape();
    if s1[0] != s2[0] {
        return Err(PyValueError::new_err("h1 and h2 row counts must match"));
    }
    let h1_s = c_slice_2d(&h1)?;
    let h2_s = c_slice_2d(&h2)?;
    let out = run_with_progress(py, || selection::xpnsl(h1_s, h2_s, s1[0], s1[1], s2[1]))?;
    Ok(out.into_pyarray(py))
}

// === PCA ===

/// Run PCA with Patterson scaling on genotype matrix `gn`, returning `(coords, explained_variance_ratio, components)`.
///
/// Reference semantics: `scikit-allel` `allel.pca` (`10.5281/zenodo.597309`).
#[pyfunction]
#[pyo3(name = "pca", signature = (gn, n_components=10, ploidy=2.0))]
#[allow(clippy::type_complexity)]
fn py_pca<'py>(
    py: Python<'py>,
    gn: PyReadonlyArray2<'py, f64>,
    n_components: usize,
    ploidy: f64,
) -> PyResult<(
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray2<f64>>,
)> {
    let s = gn.shape();
    let gn_s = c_slice_2d(&gn)?;
    let res = run_with_progress(py, || {
        pca::pca(gn_s, s[0], s[1], n_components, Scaler::Patterson { ploidy })
    })?;
    Ok((
        to_py_arr2(py, res.coords, res.n_samples, res.n_components)?,
        res.explained_variance_ratio.into_pyarray(py),
        to_py_arr2(py, res.components, res.n_components, res.n_features)?,
    ))
}

// === Distance, KING, IBIS ===

/// Compute condensed pairwise distances between columns (samples) of matrix `x` using `metric` (`cityblock`, `euclidean`, `sqeuclidean`, or `hamming`).
///
/// Reference semantics: `scikit-allel` `allel.pairwise_distance` (`10.5281/zenodo.597309`).
#[pyfunction]
#[pyo3(name = "pairwise_distance", signature = (x, metric="cityblock"))]
fn py_pairwise_distance<'py>(
    py: Python<'py>,
    x: PyReadonlyArray2<'py, i8>,
    metric: &str,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let m = match metric {
        "cityblock" => Metric::Cityblock,
        "euclidean" => Metric::Euclidean,
        "sqeuclidean" => Metric::SqEuclidean,
        "hamming" => Metric::Hamming,
        _ => return Err(PyValueError::new_err(format!("unknown metric {metric}"))),
    };
    let s = x.shape();
    let x_s = c_slice_2d(&x)?;
    let out = run_with_progress(py, || distance::pairwise_distance(x_s, s[0], s[1], m))?;
    Ok(out.into_pyarray(py))
}

/// Compute the genomic relationship matrix (GRM) from dosages `gn` of shape `(n_variants, n_samples)` using `"vanraden"` or `"yang"`.
///
/// Citation: VanRaden (2008), "Efficient methods to compute genomic predictions", DOI: `10.3168/jds.2007-0980`.
/// Reference semantics: `PLINK 2` `--make-rel` (`10.1186/s13742-015-0047-8`).
#[pyfunction]
#[pyo3(name = "grm", signature = (gn, method="vanraden"))]
fn py_grm<'py>(
    py: Python<'py>,
    gn: PyReadonlyArray2<'py, i8>,
    method: &str,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let m = match method {
        "vanraden" => GrmMethod::VanRaden,
        "yang" => GrmMethod::Yang,
        _ => {
            return Err(PyValueError::new_err(format!(
                "unknown GRM method {method}"
            )));
        }
    };
    let s = gn.shape();
    let gn_s = c_slice_2d(&gn)?;
    let out = run_with_progress(py, || distance::grm(gn_s, s[0], s[1], m))?;
    to_py_arr2(py, out, s[1], s[1])
}

/// Compute condensed pairwise KING-robust kinship coefficients from genotype dosages `gn` of shape `(n_variants, n_samples)`.
///
/// Citation: Manichaikul et al. (2010), "Robust relationship inference in genome-wide association studies", DOI: `10.1093/bioinformatics/btq559`.
/// Reference semantics: `PLINK 2` `--make-king-table` (`10.1186/s13742-015-0047-8`).
#[pyfunction]
#[pyo3(name = "king_kinship")]
fn py_king_kinship<'py>(
    py: Python<'py>,
    gn: PyReadonlyArray2<'py, i8>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let s = gn.shape();
    let gn_s = c_slice_2d(&gn)?;
    let out = run_with_progress(py, || distance::king_kinship(gn_s, s[0], s[1]))?;
    Ok(out.into_pyarray(py))
}

/// Detect unphased IBD1/IBD2 segments using the IBIS algorithm from genotype dosages `gn` and positions `pos`.
///
/// Citation: Seidman et al. (2020), "Rapid, phase-free detection of long identity-by-descent segments enables effective relationship classification", DOI: `10.1016/j.ajhg.2020.02.012`.
#[pyfunction]
#[pyo3(name = "find_ibd", signature = (gn, pos, min_len_bp=2000000, min_snps=256, error_rate_ibd1=0.004, error_rate_ibd2=0.008, max_block_errors=1, call_ibd2=true))]
#[allow(clippy::too_many_arguments)]
fn py_find_ibd<'py>(
    py: Python<'py>,
    gn: PyReadonlyArray2<'py, i8>,
    pos: PyReadonlyArray1<'py, u64>,
    min_len_bp: u64,
    min_snps: usize,
    error_rate_ibd1: f64,
    error_rate_ibd2: f64,
    max_block_errors: u32,
    call_ibd2: bool,
) -> PyResult<Bound<'py, PyList>> {
    let s = gn.shape();
    if s[0] != pos.len() {
        return Err(PyValueError::new_err("gn row count must match pos length"));
    }
    let gn_s = c_slice_2d(&gn)?;
    let pos_s = pos.as_slice()?;
    let segs = run_with_progress(py, || {
        ibis::find_ibd(
            gn_s,
            pos_s,
            s[1],
            IbisOptions {
                min_len_bp,
                min_snps,
                error_rate_ibd1,
                error_rate_ibd2,
                max_block_errors,
                call_ibd2,
                ..Default::default()
            },
        )
    })?;
    let list = PyList::empty(py);
    for seg in segs {
        let d = PyDict::new(py);
        d.set_item("sample_a", seg.sample_a)?;
        d.set_item("sample_b", seg.sample_b)?;
        d.set_item(
            "kind",
            if seg.kind == IbdKind::Ibd2 {
                "IBD2"
            } else {
                "IBD1"
            },
        )?;
        d.set_item("start_idx", seg.start_idx)?;
        d.set_item("end_idx", seg.end_idx)?;
        d.set_item("start_pos", seg.start_pos)?;
        d.set_item("end_pos", seg.end_pos)?;
        d.set_item("n_snps", seg.n_snps)?;
        d.set_item("n_called", seg.n_called)?;
        d.set_item("n_errors", seg.n_errors)?;
        list.append(d)?;
    }
    Ok(list)
}

// === Admixture ===

/// Compute per-site Patterson f2 statistic between allele-count arrays `aca` and `acb`.
///
/// Citation: Patterson et al. (2012), "Ancient admixture in human history", DOI: `10.1534/genetics.112.145037`.
/// Reference semantics: `scikit-allel` `allel.patterson_f2` (`10.5281/zenodo.597309`).
#[pyfunction]
#[pyo3(name = "patterson_f2")]
fn py_patterson_f2<'py>(
    py: Python<'py>,
    aca: PyReadonlyArray2<'py, u64>,
    acb: PyReadonlyArray2<'py, u64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let out =
        admixture::patterson_f2(&counts_from_2d(&aca)?, &counts_from_2d(&acb)?).map_err(py_err)?;
    Ok(out.into_pyarray(py))
}

/// Compute block-jackknife average Patterson f3(C; A, B) returning `(estimate, standard_error, z_score)`.
///
/// Citation: Patterson et al. (2012), "Ancient admixture in human history", DOI: `10.1534/genetics.112.145037`.
/// Reference semantics: `scikit-allel` `allel.average_patterson_f3` (`10.5281/zenodo.597309`).
#[pyfunction]
#[pyo3(name = "average_patterson_f3", signature = (acc, aca, acb, blen, normed=true))]
fn py_average_patterson_f3(
    acc: PyReadonlyArray2<'_, u64>,
    aca: PyReadonlyArray2<'_, u64>,
    acb: PyReadonlyArray2<'_, u64>,
    blen: usize,
    normed: bool,
) -> PyResult<(f64, f64, f64)> {
    let s = admixture::average_patterson_f3(
        &counts_from_2d(&acc)?,
        &counts_from_2d(&aca)?,
        &counts_from_2d(&acb)?,
        blen,
        normed,
    )
    .map_err(py_err)?;
    Ok((s.estimate, s.standard_error, s.z_score))
}

/// Compute block-jackknife average Patterson D(A, B; C, D) returning `(estimate, standard_error, z_score)`.
///
/// Citation: Patterson et al. (2012), "Ancient admixture in human history", DOI: `10.1534/genetics.112.145037`.
/// Reference semantics: `scikit-allel` `allel.average_patterson_d` (`10.5281/zenodo.597309`).
#[pyfunction]
#[pyo3(name = "average_patterson_d")]
fn py_average_patterson_d(
    aca: PyReadonlyArray2<'_, u64>,
    acb: PyReadonlyArray2<'_, u64>,
    acc: PyReadonlyArray2<'_, u64>,
    acd: PyReadonlyArray2<'_, u64>,
    blen: usize,
) -> PyResult<(f64, f64, f64)> {
    let s = admixture::average_patterson_d(
        &counts_from_2d(&aca)?,
        &counts_from_2d(&acb)?,
        &counts_from_2d(&acc)?,
        &counts_from_2d(&acd)?,
        blen,
    )
    .map_err(py_err)?;
    Ok((s.estimate, s.standard_error, s.z_score))
}

// === Streaming I/O helpers & bindings ===

fn windows_to_pylist<'py>(py: Python<'py>, windows: Vec<Window>) -> PyResult<Bound<'py, PyList>> {
    let list = PyList::empty(py);
    for w in windows {
        let d = PyDict::new(py);
        d.set_item("start", w.start)?;
        d.set_item("end", w.end)?;
        d.set_item("accessible", w.accessible)?;
        d.set_item("sites", w.sites)?;
        d.set_item("pi_a", w.pi[0])?;
        d.set_item("pi_b", w.pi[1])?;
        d.set_item("dxy", w.dxy)?;
        d.set_item("fst", w.fst())?;
        list.append(d)?;
    }
    Ok(list)
}

fn qc_to_pydict<'py>(py: Python<'py>, qc: QcSummary) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("sample_ids", qc.sample_ids)?;
    d.set_item("positions", qc.positions.into_pyarray(py))?;
    d.set_item("maf", qc.maf.into_pyarray(py))?;
    d.set_item("observed_het", qc.observed_het.into_pyarray(py))?;
    d.set_item("hwe_p", qc.hwe_p.into_pyarray(py))?;
    d.set_item("sample_called", qc.samples.n_called.into_pyarray(py))?;
    d.set_item("sample_missing", qc.samples.n_missing.into_pyarray(py))?;
    d.set_item("sfs_folded", qc.sfs_folded.into_pyarray(py))?;
    d.set_item("watterson_theta", qc.watterson_theta)?;
    d.set_item("tajima_d", qc.tajima_d)?;
    d.set_item("transitions", qc.transitions)?;
    d.set_item("transversions", qc.transversions)?;
    Ok(d)
}

#[allow(clippy::type_complexity)]
fn dosages_to_pytuple<'py>(
    py: Python<'py>,
    blk: DosageBlock,
) -> PyResult<(
    Vec<String>,
    Bound<'py, PyArray1<u64>>,
    Bound<'py, PyArray2<i8>>,
)> {
    Ok((
        blk.sample_ids,
        blk.positions.into_pyarray(py),
        to_py_arr2(py, blk.dosages, blk.n_variants, blk.n_samples)?,
    ))
}

/// Stream a dataset over genomic windows and compute per-window pi, dxy, and Hudson's FST between `pop_a` and `pop_b`.
///
/// Citation: Hudson, Slatkin & Maddison (1992), "Estimation of levels of gene flow from DNA sequence data", DOI: `10.1093/genetics/132.2.583`.
/// Reference semantics: `scikit-allel` `allel.windowed_diversity`, `allel.windowed_divergence`, `allel.windowed_hudson_fst` (`10.5281/zenodo.597309`).
#[pyfunction]
#[pyo3(name = "scan_windows", signature = (path, contig, start, end, width, pop_a, pop_b, pass_only=true, workers=4))]
#[allow(clippy::too_many_arguments)]
fn py_scan_windows<'py>(
    py: Python<'py>,
    path: &str,
    contig: &str,
    start: u64,
    end: u64,
    width: u64,
    pop_a: Vec<String>,
    pop_b: Vec<String>,
    pass_only: bool,
    workers: usize,
) -> PyResult<Bound<'py, PyList>> {
    let windows = run_with_progress(py, || {
        let ds = Dataset::open(path)?;
        let a: Vec<&str> = pop_a.iter().map(String::as_str).collect();
        let b: Vec<&str> = pop_b.iter().map(String::as_str).collect();
        let q = Query {
            contig,
            region: Region { start, end, width },
            populations: [&a, &b],
            filter: if pass_only { Filter::Pass } else { Filter::All },
        };
        let mut windows = Vec::new();
        ds.scan(
            &q,
            Options {
                workers,
                ..Default::default()
            },
            |w| windows.push(w),
        )?;
        Ok(windows)
    })?;
    windows_to_pylist(py, windows)
}

/// Stream a dataset region and return a dict of QC metrics (MAF, heterozygosity, HWE p-values, sample call rates, SFS, theta, Tajima's D, Ti/Tv).
#[pyfunction]
#[pyo3(name = "qc_scan", signature = (path, contig, start, end, samples=None, pass_only=true))]
fn py_qc_scan<'py>(
    py: Python<'py>,
    path: &str,
    contig: &str,
    start: u64,
    end: u64,
    samples: Option<Vec<String>>,
    pass_only: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let region = Region {
        start,
        end,
        width: checked_width(start, end)?,
    };
    let qc = py
        .detach(|| {
            let ds = Dataset::open(path)?;
            let srefs: Option<Vec<&str>> = samples
                .as_ref()
                .map(|v| v.iter().map(String::as_str).collect());
            let q = RegionQuery {
                contig,
                region,
                samples: srefs.as_deref(),
                filter: if pass_only { Filter::Pass } else { Filter::All },
            };
            ds.qc_scan(&q, Options::default())
        })
        .map_err(py_err)?;
    qc_to_pydict(py, qc)
}

/// Load genotype dosages from a dataset region, returning `(sample_ids, positions, dosages)`.
#[pyfunction]
#[pyo3(name = "load_dosages", signature = (path, contig, start, end, samples=None, pass_only=true))]
#[allow(clippy::type_complexity)]
fn py_load_dosages<'py>(
    py: Python<'py>,
    path: &str,
    contig: &str,
    start: u64,
    end: u64,
    samples: Option<Vec<String>>,
    pass_only: bool,
) -> PyResult<(
    Vec<String>,
    Bound<'py, PyArray1<u64>>,
    Bound<'py, PyArray2<i8>>,
)> {
    let region = Region {
        start,
        end,
        width: checked_width(start, end)?,
    };
    let blk = py
        .detach(|| {
            let ds = Dataset::open(path)?;
            let srefs: Option<Vec<&str>> = samples
                .as_ref()
                .map(|v| v.iter().map(String::as_str).collect());
            let q = RegionQuery {
                contig,
                region,
                samples: srefs.as_deref(),
                filter: if pass_only { Filter::Pass } else { Filter::All },
            };
            ds.load_dosages(&q, Options::default())
        })
        .map_err(py_err)?;
    dosages_to_pytuple(py, blk)
}

// === PLINK 1 (.bed/.bim/.fam) ===

/// Read genotype dosages for a region from a PLINK 1 `.bed`/`.bim`/`.fam` fileset, returning `(sample_ids, positions, dosages)`.
///
/// Citation: Chang et al. (2015), "Second-generation PLINK: rising to the challenge of larger and richer datasets", DOI: `10.1186/s13742-015-0047-8`.
#[pyfunction]
#[pyo3(name = "read_plink_dosages", signature = (path, contig, start, end, samples=None, count_a1=true))]
#[allow(clippy::type_complexity)]
fn py_read_plink_dosages<'py>(
    py: Python<'py>,
    path: &str,
    contig: &str,
    start: u64,
    end: u64,
    samples: Option<Vec<String>>,
    count_a1: bool,
) -> PyResult<(
    Vec<String>,
    Bound<'py, PyArray1<u64>>,
    Bound<'py, PyArray2<i8>>,
)> {
    let region = Region {
        start,
        end,
        width: checked_width(start, end)?,
    };
    let blk = py
        .detach(|| {
            let ds = PlinkDataset::open(path)?;
            let srefs: Option<Vec<&str>> = samples
                .as_ref()
                .map(|v| v.iter().map(String::as_str).collect());
            let opts = PlinkOptions {
                order: if count_a1 {
                    PlinkOrder::CountA1
                } else {
                    PlinkOrder::CountA2
                },
                callable: Callable::All,
            };
            let q = RegionQuery {
                contig,
                region,
                samples: srefs.as_deref(),
                filter: Filter::All,
            };
            ds.load_dosages(&q, opts)
        })
        .map_err(py_err)?;
    dosages_to_pytuple(py, blk)
}

/// Stream a PLINK 1 `.bed`/`.bim`/`.fam` region and return a dict of QC metrics.
///
/// Citation: Chang et al. (2015), "Second-generation PLINK: rising to the challenge of larger and richer datasets", DOI: `10.1186/s13742-015-0047-8`.
#[pyfunction]
#[pyo3(name = "plink_qc_scan", signature = (path, contig, start, end, samples=None, count_a1=true))]
fn py_plink_qc_scan<'py>(
    py: Python<'py>,
    path: &str,
    contig: &str,
    start: u64,
    end: u64,
    samples: Option<Vec<String>>,
    count_a1: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let region = Region {
        start,
        end,
        width: checked_width(start, end)?,
    };
    let qc = py
        .detach(|| {
            let ds = PlinkDataset::open(path)?;
            let srefs: Option<Vec<&str>> = samples
                .as_ref()
                .map(|v| v.iter().map(String::as_str).collect());
            let opts = PlinkOptions {
                order: if count_a1 {
                    PlinkOrder::CountA1
                } else {
                    PlinkOrder::CountA2
                },
                callable: Callable::All,
            };
            let q = RegionQuery {
                contig,
                region,
                samples: srefs.as_deref(),
                filter: Filter::All,
            };
            ds.qc_scan(&q, opts)
        })
        .map_err(py_err)?;
    qc_to_pydict(py, qc)
}

/// Stream a PLINK 1 `.bed`/`.bim`/`.fam` region over genomic windows and compute pi, dxy, and Hudson's FST.
///
/// Citations: Hudson, Slatkin & Maddison (1992), "Estimation of levels of gene flow from DNA sequence data", DOI: `10.1093/genetics/132.2.583`; Chang et al. (2015), "Second-generation PLINK: rising to the challenge of larger and richer datasets", DOI: `10.1186/s13742-015-0047-8`.
/// Reference semantics: `scikit-allel` `allel.windowed_diversity`, `allel.windowed_divergence`, `allel.windowed_hudson_fst` (`10.5281/zenodo.597309`).
#[pyfunction]
#[pyo3(name = "plink_scan_windows", signature = (path, contig, start, end, width, pop_a, pop_b, count_a1=true))]
#[allow(clippy::too_many_arguments)]
fn py_plink_scan_windows<'py>(
    py: Python<'py>,
    path: &str,
    contig: &str,
    start: u64,
    end: u64,
    width: u64,
    pop_a: Vec<String>,
    pop_b: Vec<String>,
    count_a1: bool,
) -> PyResult<Bound<'py, PyList>> {
    let windows = py
        .detach(|| {
            let ds = PlinkDataset::open(path)?;
            let a: Vec<&str> = pop_a.iter().map(String::as_str).collect();
            let b: Vec<&str> = pop_b.iter().map(String::as_str).collect();
            let region = Region { start, end, width };
            let opts = PlinkOptions {
                order: if count_a1 {
                    PlinkOrder::CountA1
                } else {
                    PlinkOrder::CountA2
                },
                callable: Callable::All,
            };
            let mut windows = Vec::new();
            ds.scan_windows(contig, region, [&a, &b], opts, |w| windows.push(w))?;
            Ok::<_, Box<dyn std::error::Error + Send + Sync>>(windows)
        })
        .map_err(py_err)?;
    windows_to_pylist(py, windows)
}

// === Streaming VCF / VCF.GZ ===

/// Read genotype dosages for a region from a VCF or VCF.GZ file, returning `(sample_ids, positions, dosages)`.
#[pyfunction]
#[pyo3(name = "read_vcf_dosages", signature = (path, contig, start, end, samples=None, pass_only=true, skip_non_snps=false))]
#[allow(clippy::type_complexity, clippy::too_many_arguments)]
fn py_read_vcf_dosages<'py>(
    py: Python<'py>,
    path: &str,
    contig: &str,
    start: u64,
    end: u64,
    samples: Option<Vec<String>>,
    pass_only: bool,
    skip_non_snps: bool,
) -> PyResult<(
    Vec<String>,
    Bound<'py, PyArray1<u64>>,
    Bound<'py, PyArray2<i8>>,
)> {
    let region = Region {
        start,
        end,
        width: checked_width(start, end)?,
    };
    let blk = py
        .detach(|| {
            let ds = VcfDataset::open(path)?;
            let srefs: Option<Vec<&str>> = samples
                .as_ref()
                .map(|v| v.iter().map(String::as_str).collect());
            let q = RegionQuery {
                contig,
                region,
                samples: srefs.as_deref(),
                filter: if pass_only { Filter::Pass } else { Filter::All },
            };
            let opts = VcfOptions {
                callable: Callable::All,
                skip_non_snps,
            };
            ds.load_dosages(&q, opts)
        })
        .map_err(py_err)?;
    dosages_to_pytuple(py, blk)
}

/// Stream a VCF or VCF.GZ region and return a dict of QC metrics.
#[pyfunction]
#[pyo3(name = "vcf_qc_scan", signature = (path, contig, start, end, samples=None, pass_only=true, skip_non_snps=false))]
#[allow(clippy::too_many_arguments)]
fn py_vcf_qc_scan<'py>(
    py: Python<'py>,
    path: &str,
    contig: &str,
    start: u64,
    end: u64,
    samples: Option<Vec<String>>,
    pass_only: bool,
    skip_non_snps: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let region = Region {
        start,
        end,
        width: checked_width(start, end)?,
    };
    let qc = py
        .detach(|| {
            let ds = VcfDataset::open(path)?;
            let srefs: Option<Vec<&str>> = samples
                .as_ref()
                .map(|v| v.iter().map(String::as_str).collect());
            let q = RegionQuery {
                contig,
                region,
                samples: srefs.as_deref(),
                filter: if pass_only { Filter::Pass } else { Filter::All },
            };
            let opts = VcfOptions {
                callable: Callable::All,
                skip_non_snps,
            };
            ds.qc_scan(&q, opts)
        })
        .map_err(py_err)?;
    qc_to_pydict(py, qc)
}

/// Stream a VCF or VCF.GZ region over genomic windows and compute pi, dxy, and Hudson's FST between `pop_a` and `pop_b`.
///
/// Citation: Hudson, Slatkin & Maddison (1992), "Estimation of levels of gene flow from DNA sequence data", DOI: `10.1093/genetics/132.2.583`.
/// Reference semantics: `scikit-allel` `allel.windowed_diversity`, `allel.windowed_divergence`, `allel.windowed_hudson_fst` (`10.5281/zenodo.597309`).
#[pyfunction]
#[pyo3(name = "vcf_scan_windows", signature = (path, contig, start, end, width, pop_a, pop_b, pass_only=true, skip_non_snps=false))]
#[allow(clippy::too_many_arguments)]
fn py_vcf_scan_windows<'py>(
    py: Python<'py>,
    path: &str,
    contig: &str,
    start: u64,
    end: u64,
    width: u64,
    pop_a: Vec<String>,
    pop_b: Vec<String>,
    pass_only: bool,
    skip_non_snps: bool,
) -> PyResult<Bound<'py, PyList>> {
    let windows = py
        .detach(|| {
            let ds = VcfDataset::open(path)?;
            let a: Vec<&str> = pop_a.iter().map(String::as_str).collect();
            let b: Vec<&str> = pop_b.iter().map(String::as_str).collect();
            let q = Query {
                contig,
                region: Region { start, end, width },
                populations: [&a, &b],
                filter: if pass_only { Filter::Pass } else { Filter::All },
            };
            let opts = VcfOptions {
                callable: Callable::All,
                skip_non_snps,
            };
            let mut windows = Vec::new();
            ds.scan_windows(&q, opts, |w| windows.push(w))?;
            Ok::<_, Box<dyn std::error::Error + Send + Sync>>(windows)
        })
        .map_err(py_err)?;
    windows_to_pylist(py, windows)
}

// === Phase 5 additions ===

/// Compute Fay & Wu's H statistic (optionally normalized) from derived allele counts `dac` and sample size `n`.
///
/// Citation: Fay & Wu (2000), "Hitchhiking under positive Darwinian selection", DOI: `10.1093/genetics/155.3.1405`.
#[pyfunction]
#[pyo3(name = "fay_wu_h", signature = (dac, n, normed=false))]
fn py_fay_wu_h(dac: PyReadonlyArray1<'_, u64>, n: usize, normed: bool) -> PyResult<f64> {
    sfs::fay_wu_h(dac.as_slice()?, n, normed).map_err(py_err)
}

/// Compute Fu & Li's D statistic from derived allele counts `dac` and sample size `n`.
///
/// Citation: Fu & Li (1993), "Statistical tests of neutrality of mutations", DOI: `10.1093/genetics/133.3.693`.
#[pyfunction]
#[pyo3(name = "fu_li_d")]
fn py_fu_li_d(dac: PyReadonlyArray1<'_, u64>, n: usize) -> PyResult<f64> {
    sfs::fu_li_d(dac.as_slice()?, n).map_err(py_err)
}

/// Compute Fu & Li's F statistic from derived allele counts `dac` and sample size `n`.
///
/// Citation: Fu & Li (1993), "Statistical tests of neutrality of mutations", DOI: `10.1093/genetics/133.3.693`.
#[pyfunction]
#[pyo3(name = "fu_li_f")]
fn py_fu_li_f(dac: PyReadonlyArray1<'_, u64>, n: usize) -> PyResult<f64> {
    sfs::fu_li_f(dac.as_slice()?, n).map_err(py_err)
}

/// Compute Watterson's theta in fixed-width genomic windows over `[start, end)`, returning a list of `(win_start, win_end, theta)`.
///
/// Citation: Watterson (1975), "On the number of segregating sites in genetical models without recombination", DOI: `10.1016/0040-5809(75)90020-9`.
/// Reference semantics: `scikit-allel` `allel.windowed_watterson_theta` (`10.5281/zenodo.597309`).
#[pyfunction]
#[pyo3(name = "windowed_watterson_theta")]
fn py_windowed_watterson_theta<'py>(
    py: Python<'py>,
    pos: PyReadonlyArray1<'py, u64>,
    ac: PyReadonlyArray2<'py, u64>,
    start: u64,
    end: u64,
    width: u64,
) -> PyResult<Bound<'py, PyList>> {
    let counts = counts_from_2d(&ac)?;
    let wins =
        sfs::windowed_watterson_theta(pos.as_slice()?, &counts, start, end, width, Callable::All)
            .map_err(py_err)?;
    let list = PyList::empty(py);
    for (s, e, val) in wins {
        list.append((s, e, val))?;
    }
    Ok(list)
}

/// Compute Weir & Cockerham (1984) FST in fixed-width genomic windows over `[start, end)`, returning `(win_start, win_end, fst)`.
///
/// Citation: Weir & Cockerham (1984), "Estimating F-statistics for the analysis of population structure", DOI: `10.1111/j.1558-5646.1984.tb05657.x`.
/// Reference semantics: `scikit-allel` `allel.windowed_weir_cockerham_fst` (`10.5281/zenodo.597309`).
#[pyfunction]
#[pyo3(name = "windowed_weir_cockerham_fst", signature = (calls, subpops, max_allele, pos, start, end, width))]
#[allow(clippy::too_many_arguments)]
fn py_windowed_weir_cockerham_fst<'py>(
    py: Python<'py>,
    calls: PyReadonlyArray3<'py, i8>,
    subpops: Vec<Vec<usize>>,
    max_allele: usize,
    pos: PyReadonlyArray1<'py, u64>,
    start: u64,
    end: u64,
    width: u64,
) -> PyResult<Bound<'py, PyList>> {
    let shape = calls.shape();
    if shape[2] != 2 {
        return Err(PyValueError::new_err(
            "weir_cockerham_fst requires diploid calls",
        ));
    }
    let refs: Vec<&[usize]> = subpops.iter().map(Vec::as_slice).collect();
    let wins = genotype::windowed_weir_cockerham_fst(
        c_slice_3d(&calls)?,
        shape[0],
        shape[1],
        &refs,
        max_allele,
        pos.as_slice()?,
        start,
        end,
        width,
    )
    .map_err(py_err)?;
    let list = PyList::empty(py);
    for (s, e, val) in wins {
        list.append((s, e, val))?;
    }
    Ok(list)
}

/// Compute condensed pairwise Hudson's FST between all pairs of population allele-count arrays.
///
/// Citation: Hudson, Slatkin & Maddison (1992), "Estimation of levels of gene flow from DNA sequence data", DOI: `10.1093/genetics/132.2.583`.
/// Reference semantics: `scikit-allel` `allel.hudson_fst` (`10.5281/zenodo.597309`).
#[pyfunction]
#[pyo3(name = "all_pairs_fst")]
fn py_all_pairs_fst<'py>(
    py: Python<'py>,
    populations: Vec<PyReadonlyArray2<'py, u64>>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let owned: Vec<Vec<Counts>> = populations
        .iter()
        .map(counts_from_2d)
        .collect::<PyResult<_>>()?;
    let refs: Vec<&[Counts]> = owned.iter().map(Vec::as_slice).collect();
    let out = distance::all_pairs_fst(&refs).map_err(py_err)?;
    Ok(out.into_pyarray(py))
}

/// Detect runs of homozygosity (ROH) for a single sample using a Poisson HMM, returning `(segments, froh)`.
///
/// Reference semantics: `scikit-allel` `allel.roh_mhmm` (`10.5281/zenodo.597309`).
#[pyfunction]
#[pyo3(name = "find_roh", signature = (dosages, pos, phet_roh=0.001, phet_nonroh=None, transition=1e-6, min_roh=0, contig_size=None))]
#[allow(clippy::too_many_arguments)]
fn py_find_roh<'py>(
    py: Python<'py>,
    dosages: PyReadonlyArray1<'py, i8>,
    pos: PyReadonlyArray1<'py, u64>,
    phet_roh: f64,
    phet_nonroh: Option<Vec<f64>>,
    transition: f64,
    min_roh: u64,
    contig_size: Option<u64>,
) -> PyResult<(Bound<'py, PyList>, f64)> {
    let nonroh = phet_nonroh.unwrap_or_else(|| vec![0.0025, 0.01]);
    let d_s = dosages.as_slice()?;
    let p_s = pos.as_slice()?;
    let res = run_with_progress(py, || {
        roh::find_roh(
            d_s,
            p_s,
            RohOptions {
                phet_roh,
                phet_nonroh: &nonroh,
                transition,
                min_roh,
                contig_size,
            },
        )
    })?;
    let list = PyList::empty(py);
    for seg in res.segments {
        let d = PyDict::new(py);
        d.set_item("start", seg.start)?;
        d.set_item("stop", seg.stop)?;
        d.set_item("length", seg.length)?;
        d.set_item("is_marginal", seg.is_marginal)?;
        list.append(d)?;
    }
    Ok((list, res.froh))
}

/// Estimate ancestry-adjusted kinship and IBD sharing `(phi, k0, k2)` via PC-Relate from dosages and top PCs.
///
/// Citation: Conomos et al. (2016), "Model-free estimation of recent genetic relatedness", DOI: `10.1016/j.ajhg.2015.11.022`.
/// Reference semantics: `sgkit` `pc_relate` / GENESIS `pcrelate`.
#[pyfunction]
#[pyo3(name = "pc_relate", signature = (dosages, pcs, maf_thresh=0.01))]
#[allow(clippy::type_complexity)]
fn py_pc_relate<'py>(
    py: Python<'py>,
    dosages: PyReadonlyArray2<'py, i8>,
    pcs: PyReadonlyArray2<'py, f64>,
    maf_thresh: f64,
) -> PyResult<(
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
)> {
    let ds = dosages.shape();
    let ps = pcs.shape();
    if ps[0] != ds[1] {
        return Err(PyValueError::new_err(
            "pcs row count must match dosages sample count",
        ));
    }
    let d_s = c_slice_2d(&dosages)?;
    let pc_s = c_slice_2d(&pcs)?;
    let res = run_with_progress(py, || {
        pc_relate::pc_relate(d_s, ds[0], ds[1], pc_s, ps[1], maf_thresh)
    })?;
    Ok((
        res.phi.into_pyarray(py),
        res.k0.into_pyarray(py),
        res.k2.into_pyarray(py),
    ))
}

/// Read genotype dosages for a region from a BCF file, returning `(sample_ids, positions, dosages)`.
#[pyfunction]
#[pyo3(name = "read_bcf_dosages", signature = (path, contig, start, end, samples=None, pass_only=true, skip_non_snps=false))]
#[allow(clippy::type_complexity, clippy::too_many_arguments)]
fn py_read_bcf_dosages<'py>(
    py: Python<'py>,
    path: &str,
    contig: &str,
    start: u64,
    end: u64,
    samples: Option<Vec<String>>,
    pass_only: bool,
    skip_non_snps: bool,
) -> PyResult<(
    Vec<String>,
    Bound<'py, PyArray1<u64>>,
    Bound<'py, PyArray2<i8>>,
)> {
    let region = Region {
        start,
        end,
        width: checked_width(start, end)?,
    };
    let blk = py
        .detach(|| {
            let ds = BcfDataset::open(path)?;
            let srefs: Option<Vec<&str>> = samples
                .as_ref()
                .map(|v| v.iter().map(String::as_str).collect());
            let q = RegionQuery {
                contig,
                region,
                samples: srefs.as_deref(),
                filter: if pass_only { Filter::Pass } else { Filter::All },
            };
            ds.load_dosages(
                &q,
                BcfOptions {
                    callable: Callable::All,
                    skip_non_snps,
                },
            )
        })
        .map_err(py_err)?;
    dosages_to_pytuple(py, blk)
}

/// Stream a BCF region and return a dict of QC metrics.
#[pyfunction]
#[pyo3(name = "bcf_qc_scan", signature = (path, contig, start, end, samples=None, pass_only=true, skip_non_snps=false))]
#[allow(clippy::too_many_arguments)]
fn py_bcf_qc_scan<'py>(
    py: Python<'py>,
    path: &str,
    contig: &str,
    start: u64,
    end: u64,
    samples: Option<Vec<String>>,
    pass_only: bool,
    skip_non_snps: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let region = Region {
        start,
        end,
        width: checked_width(start, end)?,
    };
    let qc = py
        .detach(|| {
            let ds = BcfDataset::open(path)?;
            let srefs: Option<Vec<&str>> = samples
                .as_ref()
                .map(|v| v.iter().map(String::as_str).collect());
            let q = RegionQuery {
                contig,
                region,
                samples: srefs.as_deref(),
                filter: if pass_only { Filter::Pass } else { Filter::All },
            };
            ds.qc_scan(
                &q,
                BcfOptions {
                    callable: Callable::All,
                    skip_non_snps,
                },
            )
        })
        .map_err(py_err)?;
    qc_to_pydict(py, qc)
}

/// Stream a BCF region over genomic windows and compute pi, dxy, and Hudson's FST between `pop_a` and `pop_b`.
///
/// Citation: Hudson, Slatkin & Maddison (1992), "Estimation of levels of gene flow from DNA sequence data", DOI: `10.1093/genetics/132.2.583`.
/// Reference semantics: `scikit-allel` `allel.windowed_diversity`, `allel.windowed_divergence`, `allel.windowed_hudson_fst` (`10.5281/zenodo.597309`).
#[pyfunction]
#[pyo3(name = "bcf_scan_windows", signature = (path, contig, start, end, width, pop_a, pop_b, pass_only=true, skip_non_snps=false))]
#[allow(clippy::too_many_arguments)]
fn py_bcf_scan_windows<'py>(
    py: Python<'py>,
    path: &str,
    contig: &str,
    start: u64,
    end: u64,
    width: u64,
    pop_a: Vec<String>,
    pop_b: Vec<String>,
    pass_only: bool,
    skip_non_snps: bool,
) -> PyResult<Bound<'py, PyList>> {
    let windows = py
        .detach(|| {
            let ds = BcfDataset::open(path)?;
            let a: Vec<&str> = pop_a.iter().map(String::as_str).collect();
            let b: Vec<&str> = pop_b.iter().map(String::as_str).collect();
            let q = Query {
                contig,
                region: Region { start, end, width },
                populations: [&a, &b],
                filter: if pass_only { Filter::Pass } else { Filter::All },
            };
            let mut windows = Vec::new();
            ds.scan_windows(
                &q,
                BcfOptions {
                    callable: Callable::All,
                    skip_non_snps,
                },
                |w| windows.push(w),
            )?;
            Ok::<_, Box<dyn std::error::Error + Send + Sync>>(windows)
        })
        .map_err(py_err)?;
    windows_to_pylist(py, windows)
}

// === Phase 6: tskit .trees kastore loader & branch/site statistics ===

fn parse_stat_mode(mode: &str) -> PyResult<StatMode> {
    match mode {
        "branch" => Ok(StatMode::Branch),
        "site" => Ok(StatMode::Site),
        other => Err(PyValueError::new_err(format!(
            "invalid mode '{other}': expected 'branch' or 'site'"
        ))),
    }
}

/// Open a tskit `.trees` kastore file and return summary metadata (sequence length, node/edge/site/mutation/sample counts, UUID, samples).
///
/// Citation: Ralph, Thornton & Kelleher (2020), "Efficiently summarizing relationships in large samples: a general duality between statistics of genealogies and genomes", DOI: `10.1534/genetics.120.303253`.
/// Reference semantics: `tskit` `TreeSequence` metadata properties.
#[pyfunction]
#[pyo3(name = "tskit_info")]
fn py_tskit_info<'py>(py: Python<'py>, path: &str) -> PyResult<Bound<'py, PyDict>> {
    let ts = py.detach(|| TreeSequence::open(path)).map_err(py_err)?;
    let d = PyDict::new(py);
    d.set_item("sequence_length", ts.sequence_length)?;
    d.set_item("num_nodes", ts.num_nodes())?;
    d.set_item("num_edges", ts.num_edges())?;
    d.set_item("num_sites", ts.num_sites())?;
    d.set_item("num_mutations", ts.num_mutations())?;
    d.set_item("num_samples", ts.num_samples())?;
    d.set_item("num_individuals", ts.num_individuals)?;
    d.set_item("num_populations", ts.num_populations)?;
    d.set_item("num_migrations", ts.num_migrations)?;
    d.set_item("time_units", ts.time_units)?;
    d.set_item("uuid", ts.uuid)?;
    d.set_item(
        "samples",
        ts.samples.into_iter().map(|x| x as u64).collect::<Vec<_>>(),
    )?;
    Ok(d)
}

/// Compute nucleotide diversity (pi) for each sample set across windows on a tskit `.trees` file (`mode="site"` or `"branch"`).
///
/// Citation: Ralph, Thornton & Kelleher (2020), "Efficiently summarizing relationships in large samples: a general duality between statistics of genealogies and genomes", DOI: `10.1534/genetics.120.303253`.
/// Reference semantics: `tskit` `TreeSequence.diversity`.
#[pyfunction]
#[pyo3(name = "tskit_diversity", signature = (path, sample_sets, mode="site", windows=None, span_normalise=true))]
fn py_tskit_diversity<'py>(
    py: Python<'py>,
    path: &str,
    sample_sets: Vec<Vec<usize>>,
    mode: &str,
    windows: Option<Vec<f64>>,
    span_normalise: bool,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let st = parse_stat_mode(mode)?;
    let k = sample_sets.len();
    let (data, n_win) = py
        .detach(|| {
            let ts = TreeSequence::open(path)?;
            let refs: Vec<&[usize]> = sample_sets.iter().map(Vec::as_slice).collect();
            let v = ts.diversity(&refs, st, windows.as_deref(), span_normalise)?;
            let n_win = v.len() / k.max(1);
            Ok::<_, Box<dyn std::error::Error + Send + Sync>>((v, n_win))
        })
        .map_err(py_err)?;
    to_py_arr2(py, data, n_win, k)
}

/// Compute pairwise sequence divergence (dxy) for indexed pairs of sample sets on a tskit `.trees` file.
///
/// Citation: Ralph, Thornton & Kelleher (2020), "Efficiently summarizing relationships in large samples: a general duality between statistics of genealogies and genomes", DOI: `10.1534/genetics.120.303253`.
/// Reference semantics: `tskit` `TreeSequence.divergence`.
#[pyfunction]
#[pyo3(name = "tskit_divergence", signature = (path, sample_sets, indexes, mode="site", windows=None, span_normalise=true))]
fn py_tskit_divergence<'py>(
    py: Python<'py>,
    path: &str,
    sample_sets: Vec<Vec<usize>>,
    indexes: Vec<(usize, usize)>,
    mode: &str,
    windows: Option<Vec<f64>>,
    span_normalise: bool,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let st = parse_stat_mode(mode)?;
    let m = indexes.len();
    let (data, n_win) = py
        .detach(|| {
            let ts = TreeSequence::open(path)?;
            let refs: Vec<&[usize]> = sample_sets.iter().map(Vec::as_slice).collect();
            let v = ts.divergence(&refs, &indexes, st, windows.as_deref(), span_normalise)?;
            let n_win = v.len() / m.max(1);
            Ok::<_, Box<dyn std::error::Error + Send + Sync>>((v, n_win))
        })
        .map_err(py_err)?;
    to_py_arr2(py, data, n_win, m)
}

/// Compute FST for indexed pairs of sample sets on a tskit `.trees` file (`mode="site"` or `"branch"`).
///
/// Citation: Ralph, Thornton & Kelleher (2020), "Efficiently summarizing relationships in large samples: a general duality between statistics of genealogies and genomes", DOI: `10.1534/genetics.120.303253`.
/// Reference semantics: `tskit` `TreeSequence.Fst`.
#[pyfunction]
#[pyo3(name = "tskit_fst", signature = (path, sample_sets, indexes, mode="site", windows=None))]
fn py_tskit_fst<'py>(
    py: Python<'py>,
    path: &str,
    sample_sets: Vec<Vec<usize>>,
    indexes: Vec<(usize, usize)>,
    mode: &str,
    windows: Option<Vec<f64>>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let st = parse_stat_mode(mode)?;
    let m = indexes.len();
    let (data, n_win) = py
        .detach(|| {
            let ts = TreeSequence::open(path)?;
            let refs: Vec<&[usize]> = sample_sets.iter().map(Vec::as_slice).collect();
            let v = ts.fst(&refs, &indexes, st, windows.as_deref())?;
            let n_win = v.len() / m.max(1);
            Ok::<_, Box<dyn std::error::Error + Send + Sync>>((v, n_win))
        })
        .map_err(py_err)?;
    to_py_arr2(py, data, n_win, m)
}

/// Compute segregating sites (or total branch length) for each sample set across windows on a tskit `.trees` file.
///
/// Citation: Ralph, Thornton & Kelleher (2020), "Efficiently summarizing relationships in large samples: a general duality between statistics of genealogies and genomes", DOI: `10.1534/genetics.120.303253`.
/// Reference semantics: `tskit` `TreeSequence.segregating_sites`.
#[pyfunction]
#[pyo3(name = "tskit_segregating_sites", signature = (path, sample_sets, mode="site", windows=None, span_normalise=true))]
fn py_tskit_segregating_sites<'py>(
    py: Python<'py>,
    path: &str,
    sample_sets: Vec<Vec<usize>>,
    mode: &str,
    windows: Option<Vec<f64>>,
    span_normalise: bool,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let st = parse_stat_mode(mode)?;
    let k = sample_sets.len();
    let (data, n_win) = py
        .detach(|| {
            let ts = TreeSequence::open(path)?;
            let refs: Vec<&[usize]> = sample_sets.iter().map(Vec::as_slice).collect();
            let v = ts.segregating_sites(&refs, st, windows.as_deref(), span_normalise)?;
            let n_win = v.len() / k.max(1);
            Ok::<_, Box<dyn std::error::Error + Send + Sync>>((v, n_win))
        })
        .map_err(py_err)?;
    to_py_arr2(py, data, n_win, k)
}

/// Compute Tajima's D for each sample set across windows on a tskit `.trees` file (`mode="site"` or `"branch"`).
///
/// Citation: Ralph, Thornton & Kelleher (2020), "Efficiently summarizing relationships in large samples: a general duality between statistics of genealogies and genomes", DOI: `10.1534/genetics.120.303253`.
/// Reference semantics: `tskit` `TreeSequence.Tajimas_D`.
#[pyfunction]
#[pyo3(name = "tskit_tajimas_d", signature = (path, sample_sets, mode="site", windows=None))]
fn py_tskit_tajimas_d<'py>(
    py: Python<'py>,
    path: &str,
    sample_sets: Vec<Vec<usize>>,
    mode: &str,
    windows: Option<Vec<f64>>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let st = parse_stat_mode(mode)?;
    let k = sample_sets.len();
    let (data, n_win) = py
        .detach(|| {
            let ts = TreeSequence::open(path)?;
            let refs: Vec<&[usize]> = sample_sets.iter().map(Vec::as_slice).collect();
            let v = ts.tajimas_d(&refs, st, windows.as_deref())?;
            let n_win = v.len() / k.max(1);
            Ok::<_, Box<dyn std::error::Error + Send + Sync>>((v, n_win))
        })
        .map_err(py_err)?;
    to_py_arr2(py, data, n_win, k)
}

/// Compute Patterson's f2 statistic for indexed pairs of sample sets on a tskit `.trees` file.
///
/// Citation: Ralph, Thornton & Kelleher (2020), "Efficiently summarizing relationships in large samples: a general duality between statistics of genealogies and genomes", DOI: `10.1534/genetics.120.303253`.
/// Reference semantics: `tskit` `TreeSequence.f2`.
#[pyfunction]
#[pyo3(name = "tskit_f2", signature = (path, sample_sets, indexes, mode="site", windows=None, span_normalise=true))]
fn py_tskit_f2<'py>(
    py: Python<'py>,
    path: &str,
    sample_sets: Vec<Vec<usize>>,
    indexes: Vec<(usize, usize)>,
    mode: &str,
    windows: Option<Vec<f64>>,
    span_normalise: bool,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let st = parse_stat_mode(mode)?;
    let m = indexes.len();
    let (data, n_win) = py
        .detach(|| {
            let ts = TreeSequence::open(path)?;
            let refs: Vec<&[usize]> = sample_sets.iter().map(Vec::as_slice).collect();
            let v = ts.f2(&refs, &indexes, st, windows.as_deref(), span_normalise)?;
            let n_win = v.len() / m.max(1);
            Ok::<_, Box<dyn std::error::Error + Send + Sync>>((v, n_win))
        })
        .map_err(py_err)?;
    to_py_arr2(py, data, n_win, m)
}

/// Compute Patterson's f3 statistic for indexed triples of sample sets on a tskit `.trees` file.
///
/// Citation: Ralph, Thornton & Kelleher (2020), "Efficiently summarizing relationships in large samples: a general duality between statistics of genealogies and genomes", DOI: `10.1534/genetics.120.303253`.
/// Reference semantics: `tskit` `TreeSequence.f3`.
#[pyfunction]
#[pyo3(name = "tskit_f3", signature = (path, sample_sets, indexes, mode="site", windows=None, span_normalise=true))]
fn py_tskit_f3<'py>(
    py: Python<'py>,
    path: &str,
    sample_sets: Vec<Vec<usize>>,
    indexes: Vec<(usize, usize, usize)>,
    mode: &str,
    windows: Option<Vec<f64>>,
    span_normalise: bool,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let st = parse_stat_mode(mode)?;
    let m = indexes.len();
    let (data, n_win) = py
        .detach(|| {
            let ts = TreeSequence::open(path)?;
            let refs: Vec<&[usize]> = sample_sets.iter().map(Vec::as_slice).collect();
            let v = ts.f3(&refs, &indexes, st, windows.as_deref(), span_normalise)?;
            let n_win = v.len() / m.max(1);
            Ok::<_, Box<dyn std::error::Error + Send + Sync>>((v, n_win))
        })
        .map_err(py_err)?;
    to_py_arr2(py, data, n_win, m)
}

/// Compute Patterson's f4 statistic for indexed quadruples of sample sets on a tskit `.trees` file.
///
/// Citation: Ralph, Thornton & Kelleher (2020), "Efficiently summarizing relationships in large samples: a general duality between statistics of genealogies and genomes", DOI: `10.1534/genetics.120.303253`.
/// Reference semantics: `tskit` `TreeSequence.f4`.
#[pyfunction]
#[pyo3(name = "tskit_f4", signature = (path, sample_sets, indexes, mode="site", windows=None, span_normalise=true))]
fn py_tskit_f4<'py>(
    py: Python<'py>,
    path: &str,
    sample_sets: Vec<Vec<usize>>,
    indexes: Vec<(usize, usize, usize, usize)>,
    mode: &str,
    windows: Option<Vec<f64>>,
    span_normalise: bool,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let st = parse_stat_mode(mode)?;
    let m = indexes.len();
    let (data, n_win) = py
        .detach(|| {
            let ts = TreeSequence::open(path)?;
            let refs: Vec<&[usize]> = sample_sets.iter().map(Vec::as_slice).collect();
            let v = ts.f4(&refs, &indexes, st, windows.as_deref(), span_normalise)?;
            let n_win = v.len() / m.max(1);
            Ok::<_, Box<dyn std::error::Error + Send + Sync>>((v, n_win))
        })
        .map_err(py_err)?;
    to_py_arr2(py, data, n_win, m)
}

/// Compute the allele frequency spectrum for a sample set on a tskit `.trees` file (`mode="site"` or `"branch"`).
///
/// Citation: Ralph, Thornton & Kelleher (2020), "Efficiently summarizing relationships in large samples: a general duality between statistics of genealogies and genomes", DOI: `10.1534/genetics.120.303253`.
/// Reference semantics: `tskit` `TreeSequence.allele_frequency_spectrum`.
#[pyfunction]
#[pyo3(name = "tskit_afs", signature = (path, sample_set, mode="site", polarised=true, span_normalise=true))]
fn py_tskit_afs<'py>(
    py: Python<'py>,
    path: &str,
    sample_set: Vec<usize>,
    mode: &str,
    polarised: bool,
    span_normalise: bool,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let st = parse_stat_mode(mode)?;
    let v = py
        .detach(|| {
            let ts = TreeSequence::open(path)?;
            ts.allele_frequency_spectrum(&sample_set, st, polarised, span_normalise)
        })
        .map_err(py_err)?;
    Ok(v.into_pyarray(py))
}

/// Extract variant positions and haploid (or paired diploid) genotype dosages from a tskit `.trees` file.
///
/// Citation: Ralph, Thornton & Kelleher (2020), "Efficiently summarizing relationships in large samples: a general duality between statistics of genealogies and genomes", DOI: `10.1534/genetics.120.303253`.
/// Reference semantics: `tskit` `TreeSequence.genotype_matrix`.
#[pyfunction]
#[pyo3(name = "tskit_load_dosages", signature = (path, diploid=false))]
#[allow(clippy::type_complexity)]
fn py_tskit_load_dosages<'py>(
    py: Python<'py>,
    path: &str,
    diploid: bool,
) -> PyResult<(Bound<'py, PyArray1<u64>>, Bound<'py, PyArray2<i8>>)> {
    let blk = py
        .detach(|| {
            let ts = TreeSequence::open(path)?;
            ts.load_dosages(diploid)
        })
        .map_err(py_err)?;
    Ok((
        blk.positions.into_pyarray(py),
        to_py_arr2(py, blk.dosages, blk.n_variants, blk.n_samples)?,
    ))
}

#[pyclass(name = "PyTreeSequence")]
struct PyTreeSequence {
    inner: TreeSequence,
}

#[pymethods]
impl PyTreeSequence {
    #[new]
    fn new(py: Python<'_>, path: &str) -> PyResult<Self> {
        let inner = py.detach(|| TreeSequence::open(path)).map_err(py_err)?;
        Ok(Self { inner })
    }

    fn info<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let ts = &self.inner;
        let d = PyDict::new(py);
        d.set_item("sequence_length", ts.sequence_length)?;
        d.set_item("num_nodes", ts.num_nodes())?;
        d.set_item("num_edges", ts.num_edges())?;
        d.set_item("num_sites", ts.num_sites())?;
        d.set_item("num_mutations", ts.num_mutations())?;
        d.set_item("num_samples", ts.num_samples())?;
        d.set_item("num_individuals", ts.num_individuals)?;
        d.set_item("num_populations", ts.num_populations)?;
        d.set_item("num_migrations", ts.num_migrations)?;
        d.set_item("time_units", ts.time_units.clone())?;
        d.set_item("uuid", ts.uuid.clone())?;
        d.set_item(
            "samples",
            ts.samples.iter().map(|&x| x as u64).collect::<Vec<_>>(),
        )?;
        Ok(d)
    }

    #[pyo3(signature = (sample_sets, mode="site", windows=None, span_normalise=true))]
    fn diversity<'py>(
        &self,
        py: Python<'py>,
        sample_sets: Vec<Vec<usize>>,
        mode: &str,
        windows: Option<Vec<f64>>,
        span_normalise: bool,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let st = parse_stat_mode(mode)?;
        let k = sample_sets.len();
        let (data, n_win) = py
            .detach(|| {
                let refs: Vec<&[usize]> = sample_sets.iter().map(Vec::as_slice).collect();
                let v = self
                    .inner
                    .diversity(&refs, st, windows.as_deref(), span_normalise)?;
                let n_win = v.len() / k.max(1);
                Ok::<_, Box<dyn std::error::Error + Send + Sync>>((v, n_win))
            })
            .map_err(py_err)?;
        to_py_arr2(py, data, n_win, k)
    }

    #[pyo3(signature = (sample_sets, indexes, mode="site", windows=None, span_normalise=true))]
    fn divergence<'py>(
        &self,
        py: Python<'py>,
        sample_sets: Vec<Vec<usize>>,
        indexes: Vec<(usize, usize)>,
        mode: &str,
        windows: Option<Vec<f64>>,
        span_normalise: bool,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let st = parse_stat_mode(mode)?;
        let m = indexes.len();
        let (data, n_win) = py
            .detach(|| {
                let refs: Vec<&[usize]> = sample_sets.iter().map(Vec::as_slice).collect();
                let v = self.inner.divergence(
                    &refs,
                    &indexes,
                    st,
                    windows.as_deref(),
                    span_normalise,
                )?;
                let n_win = v.len() / m.max(1);
                Ok::<_, Box<dyn std::error::Error + Send + Sync>>((v, n_win))
            })
            .map_err(py_err)?;
        to_py_arr2(py, data, n_win, m)
    }

    #[pyo3(signature = (sample_sets, indexes, mode="site", windows=None))]
    fn fst<'py>(
        &self,
        py: Python<'py>,
        sample_sets: Vec<Vec<usize>>,
        indexes: Vec<(usize, usize)>,
        mode: &str,
        windows: Option<Vec<f64>>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let st = parse_stat_mode(mode)?;
        let m = indexes.len();
        let (data, n_win) = py
            .detach(|| {
                let refs: Vec<&[usize]> = sample_sets.iter().map(Vec::as_slice).collect();
                let v = self.inner.fst(&refs, &indexes, st, windows.as_deref())?;
                let n_win = v.len() / m.max(1);
                Ok::<_, Box<dyn std::error::Error + Send + Sync>>((v, n_win))
            })
            .map_err(py_err)?;
        to_py_arr2(py, data, n_win, m)
    }

    #[pyo3(signature = (sample_sets, mode="site", windows=None, span_normalise=true))]
    fn segregating_sites<'py>(
        &self,
        py: Python<'py>,
        sample_sets: Vec<Vec<usize>>,
        mode: &str,
        windows: Option<Vec<f64>>,
        span_normalise: bool,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let st = parse_stat_mode(mode)?;
        let k = sample_sets.len();
        let (data, n_win) = py
            .detach(|| {
                let refs: Vec<&[usize]> = sample_sets.iter().map(Vec::as_slice).collect();
                let v =
                    self.inner
                        .segregating_sites(&refs, st, windows.as_deref(), span_normalise)?;
                let n_win = v.len() / k.max(1);
                Ok::<_, Box<dyn std::error::Error + Send + Sync>>((v, n_win))
            })
            .map_err(py_err)?;
        to_py_arr2(py, data, n_win, k)
    }

    #[pyo3(signature = (sample_sets, mode="site", windows=None))]
    fn tajimas_d<'py>(
        &self,
        py: Python<'py>,
        sample_sets: Vec<Vec<usize>>,
        mode: &str,
        windows: Option<Vec<f64>>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let st = parse_stat_mode(mode)?;
        let k = sample_sets.len();
        let (data, n_win) = py
            .detach(|| {
                let refs: Vec<&[usize]> = sample_sets.iter().map(Vec::as_slice).collect();
                let v = self.inner.tajimas_d(&refs, st, windows.as_deref())?;
                let n_win = v.len() / k.max(1);
                Ok::<_, Box<dyn std::error::Error + Send + Sync>>((v, n_win))
            })
            .map_err(py_err)?;
        to_py_arr2(py, data, n_win, k)
    }

    #[pyo3(signature = (sample_sets, indexes, mode="site", windows=None, span_normalise=true))]
    fn f2<'py>(
        &self,
        py: Python<'py>,
        sample_sets: Vec<Vec<usize>>,
        indexes: Vec<(usize, usize)>,
        mode: &str,
        windows: Option<Vec<f64>>,
        span_normalise: bool,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let st = parse_stat_mode(mode)?;
        let m = indexes.len();
        let (data, n_win) = py
            .detach(|| {
                let refs: Vec<&[usize]> = sample_sets.iter().map(Vec::as_slice).collect();
                let v = self
                    .inner
                    .f2(&refs, &indexes, st, windows.as_deref(), span_normalise)?;
                let n_win = v.len() / m.max(1);
                Ok::<_, Box<dyn std::error::Error + Send + Sync>>((v, n_win))
            })
            .map_err(py_err)?;
        to_py_arr2(py, data, n_win, m)
    }

    #[pyo3(signature = (sample_sets, indexes, mode="site", windows=None, span_normalise=true))]
    fn f3<'py>(
        &self,
        py: Python<'py>,
        sample_sets: Vec<Vec<usize>>,
        indexes: Vec<(usize, usize, usize)>,
        mode: &str,
        windows: Option<Vec<f64>>,
        span_normalise: bool,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let st = parse_stat_mode(mode)?;
        let m = indexes.len();
        let (data, n_win) = py
            .detach(|| {
                let refs: Vec<&[usize]> = sample_sets.iter().map(Vec::as_slice).collect();
                let v = self
                    .inner
                    .f3(&refs, &indexes, st, windows.as_deref(), span_normalise)?;
                let n_win = v.len() / m.max(1);
                Ok::<_, Box<dyn std::error::Error + Send + Sync>>((v, n_win))
            })
            .map_err(py_err)?;
        to_py_arr2(py, data, n_win, m)
    }

    #[pyo3(signature = (sample_sets, indexes, mode="site", windows=None, span_normalise=true))]
    fn f4<'py>(
        &self,
        py: Python<'py>,
        sample_sets: Vec<Vec<usize>>,
        indexes: Vec<(usize, usize, usize, usize)>,
        mode: &str,
        windows: Option<Vec<f64>>,
        span_normalise: bool,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let st = parse_stat_mode(mode)?;
        let m = indexes.len();
        let (data, n_win) = py
            .detach(|| {
                let refs: Vec<&[usize]> = sample_sets.iter().map(Vec::as_slice).collect();
                let v = self
                    .inner
                    .f4(&refs, &indexes, st, windows.as_deref(), span_normalise)?;
                let n_win = v.len() / m.max(1);
                Ok::<_, Box<dyn std::error::Error + Send + Sync>>((v, n_win))
            })
            .map_err(py_err)?;
        to_py_arr2(py, data, n_win, m)
    }

    #[pyo3(signature = (sample_set, mode="site", polarised=true, span_normalise=true))]
    fn afs<'py>(
        &self,
        py: Python<'py>,
        sample_set: Vec<usize>,
        mode: &str,
        polarised: bool,
        span_normalise: bool,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let st = parse_stat_mode(mode)?;
        let v = py
            .detach(|| {
                self.inner
                    .allele_frequency_spectrum(&sample_set, st, polarised, span_normalise)
            })
            .map_err(py_err)?;
        Ok(v.into_pyarray(py))
    }

    #[pyo3(signature = (diploid=false))]
    #[allow(clippy::type_complexity)]
    fn load_dosages<'py>(
        &self,
        py: Python<'py>,
        diploid: bool,
    ) -> PyResult<(Bound<'py, PyArray1<u64>>, Bound<'py, PyArray2<i8>>)> {
        let blk = py
            .detach(|| self.inner.load_dosages(diploid))
            .map_err(py_err)?;
        Ok((
            blk.positions.into_pyarray(py),
            to_py_arr2(py, blk.dosages, blk.n_variants, blk.n_samples)?,
        ))
    }
}

/// Compute condensed upper-triangular phased LD statistics `(D, D', r, r^2, n)` from binary haplotypes `(n_variants, n_haps)`.
#[pyfunction]
#[pyo3(name = "phased_ld_matrix")]
#[allow(clippy::type_complexity)]
fn py_phased_ld_matrix<'py>(
    py: Python<'py>,
    haplotypes: PyReadonlyArray2<'py, i8>,
) -> PyResult<(
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<u64>>,
)> {
    let s = haplotypes.shape();
    let data = c_slice_2d(&haplotypes)?;
    let rows = run_with_progress(py, || ld::phased_ld_matrix(data, s[0], s[1]))?;
    let n = rows.len();
    let mut d = Vec::with_capacity(n);
    let mut dp = Vec::with_capacity(n);
    let mut r = Vec::with_capacity(n);
    let mut r2 = Vec::with_capacity(n);
    let mut cnt = Vec::with_capacity(n);
    for st in rows {
        d.push(st.d);
        dp.push(st.d_prime);
        r.push(st.r);
        r2.push(st.r2);
        cnt.push(st.n);
    }
    Ok((
        d.into_pyarray(py),
        dp.into_pyarray(py),
        r.into_pyarray(py),
        r2.into_pyarray(py),
        cnt.into_pyarray(py),
    ))
}

/// Compute phased LD statistics for variant pairs within `max_distance` bp and `r^2 >= min_r2`, returning `(i, j, dist, D, D', r, r^2, n)`.
#[pyfunction]
#[pyo3(name = "phased_bounded_ld", signature = (haplotypes, positions, max_distance, min_r2=0.0))]
#[allow(clippy::type_complexity)]
fn py_phased_bounded_ld<'py>(
    py: Python<'py>,
    haplotypes: PyReadonlyArray2<'py, i8>,
    positions: PyReadonlyArray1<'py, u64>,
    max_distance: u64,
    min_r2: f64,
) -> PyResult<(
    Bound<'py, PyArray1<usize>>,
    Bound<'py, PyArray1<usize>>,
    Bound<'py, PyArray1<u64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<u64>>,
)> {
    let s = haplotypes.shape();
    let data = c_slice_2d(&haplotypes)?;
    let pos = positions.as_slice()?;
    let pairs = run_with_progress(py, || {
        ld::phased_bounded_ld(data, pos, s[1], max_distance, min_r2)
    })?;
    let n = pairs.len();
    let mut ii = Vec::with_capacity(n);
    let mut jj = Vec::with_capacity(n);
    let mut dist = Vec::with_capacity(n);
    let mut d = Vec::with_capacity(n);
    let mut dp = Vec::with_capacity(n);
    let mut r = Vec::with_capacity(n);
    let mut r2 = Vec::with_capacity(n);
    let mut cnt = Vec::with_capacity(n);
    for p in pairs {
        ii.push(p.i);
        jj.push(p.j);
        dist.push(p.distance);
        d.push(p.stats.d);
        dp.push(p.stats.d_prime);
        r.push(p.stats.r);
        r2.push(p.stats.r2);
        cnt.push(p.stats.n);
    }
    Ok((
        ii.into_pyarray(py),
        jj.into_pyarray(py),
        dist.into_pyarray(py),
        d.into_pyarray(py),
        dp.into_pyarray(py),
        r.into_pyarray(py),
        r2.into_pyarray(py),
        cnt.into_pyarray(py),
    ))
}

/// Compute binned phased LD decay up to `max_distance` bp, returning `(starts, ends, counts, mean_r2, mean_abs_d_prime)`.
#[pyfunction]
#[pyo3(name = "phased_ld_decay")]
#[allow(clippy::type_complexity)]
fn py_phased_ld_decay<'py>(
    py: Python<'py>,
    haplotypes: PyReadonlyArray2<'py, i8>,
    positions: PyReadonlyArray1<'py, u64>,
    max_distance: u64,
    bin_size: u64,
) -> PyResult<(
    Bound<'py, PyArray1<u64>>,
    Bound<'py, PyArray1<u64>>,
    Bound<'py, PyArray1<u64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
)> {
    let s = haplotypes.shape();
    let data = c_slice_2d(&haplotypes)?;
    let pos = positions.as_slice()?;
    let bins = run_with_progress(py, || {
        ld::phased_ld_decay(data, pos, s[1], max_distance, bin_size)
    })?;
    let n = bins.len();
    let mut starts = Vec::with_capacity(n);
    let mut ends = Vec::with_capacity(n);
    let mut counts = Vec::with_capacity(n);
    let mut mean_r2 = Vec::with_capacity(n);
    let mut mean_dp = Vec::with_capacity(n);
    for b in bins {
        starts.push(b.start);
        ends.push(b.end);
        counts.push(b.count);
        mean_r2.push(b.mean_r2);
        mean_dp.push(b.mean_abs_d_prime);
    }
    Ok((
        starts.into_pyarray(py),
        ends.into_pyarray(py),
        counts.into_pyarray(py),
        mean_r2.into_pyarray(py),
        mean_dp.into_pyarray(py),
    ))
}

/// Parse genomic intervals from a BED file into a list of dicts (`contig`, `start`, `end`, `name`, `score`, `strand`).
#[pyfunction]
#[pyo3(name = "read_bed")]
fn py_read_bed<'py>(py: Python<'py>, path: &str) -> PyResult<Bound<'py, PyList>> {
    let ivs = py.detach(|| intervals::read_bed(path)).map_err(py_err)?;
    let out = PyList::empty(py);
    for iv in ivs {
        let d = PyDict::new(py);
        d.set_item("contig", iv.contig)?;
        d.set_item("start", iv.start)?;
        d.set_item("end", iv.end)?;
        d.set_item("name", iv.name)?;
        d.set_item("score", iv.score)?;
        d.set_item("strand", iv.strand.as_str())?;
        out.append(d)?;
    }
    Ok(out)
}

/// Parse genomic features from a GFF3 file (optionally filtered by `feature_types`) into a list of feature dicts.
#[pyfunction]
#[pyo3(name = "read_gff", signature = (path, feature_types=None))]
fn py_read_gff<'py>(
    py: Python<'py>,
    path: &str,
    feature_types: Option<Vec<String>>,
) -> PyResult<Bound<'py, PyList>> {
    let feats = py
        .detach(|| {
            let refs: Option<Vec<&str>> = feature_types
                .as_ref()
                .map(|v| v.iter().map(String::as_str).collect());
            intervals::read_gff(path, refs.as_deref())
        })
        .map_err(py_err)?;
    let out = PyList::empty(py);
    for f in feats {
        let d = PyDict::new(py);
        d.set_item("contig", &f.contig)?;
        d.set_item("source", &f.source)?;
        d.set_item("type", &f.feature_type)?;
        d.set_item("start", f.start)?;
        d.set_item("end", f.end)?;
        d.set_item("score", f.score)?;
        d.set_item("strand", f.strand.as_str())?;
        d.set_item("gene_id", f.gene_id())?;
        d.set_item("gene_name", f.gene_name())?;
        out.append(d)?;
    }
    Ok(out)
}

/// Run multi-trait OLS linear GWAS with optional covariates on dosages `(n_variants, n_samples)` and traits `y`.
///
/// Returns a dict with `df_complete`, `beta`, `se`, `t_stat`, `p_value`, `n_called`, and `af`.
/// Reference semantics: `sgkit` `gwas_linear_regression` / `PLINK 2` `--glm` (`10.1186/s13742-015-0047-8`).
#[pyfunction]
#[pyo3(name = "gwas_linear", signature = (dosages, y, covars=None))]
fn py_gwas_linear<'py>(
    py: Python<'py>,
    dosages: PyReadonlyArray2<'py, i8>,
    y: PyReadonlyArray2<'py, f64>,
    covars: Option<PyReadonlyArray2<'py, f64>>,
) -> PyResult<Bound<'py, PyDict>> {
    let gs = dosages.shape();
    let ys = y.shape();
    if ys[0] != gs[1] {
        return Err(PyValueError::new_err(
            "y row count must match dosages sample count",
        ));
    }
    let g_data = c_slice_2d(&dosages)?;
    let y_data = c_slice_2d(&y)?;
    let c_pair = match &covars {
        Some(c) => {
            if c.shape()[0] != gs[1] {
                return Err(PyValueError::new_err(
                    "covars row count must match dosages sample count",
                ));
            }
            Some((c_slice_2d(c)?, c.shape()[1]))
        }
        None => None,
    };
    let res = run_with_progress(py, || {
        gwas::gwas_linear(
            g_data,
            gs[0],
            gs[1],
            y_data,
            ys[1],
            c_pair.map(|(s, _)| s),
            c_pair.map(|(_, k)| k).unwrap_or(0),
        )
    })?;
    let d = PyDict::new(py);
    d.set_item("df_complete", res.df_complete)?;
    d.set_item(
        "beta",
        to_py_arr2(py, res.beta, res.n_variants, res.n_traits)?,
    )?;
    d.set_item("se", to_py_arr2(py, res.se, res.n_variants, res.n_traits)?)?;
    d.set_item(
        "t_stat",
        to_py_arr2(py, res.t_stat, res.n_variants, res.n_traits)?,
    )?;
    d.set_item(
        "p_value",
        to_py_arr2(py, res.p_value, res.n_variants, res.n_traits)?,
    )?;
    d.set_item("n_called", res.n_called.into_pyarray(py))?;
    d.set_item("af", res.af.into_pyarray(py))?;
    Ok(d)
}

/// Run logistic GWAS with optional Firth bias-reduced fallback on binary trait `y` and optional covariates.
///
/// Citation: Firth (1993), "Bias reduction of maximum likelihood estimates", DOI: `10.1093/biomet/80.1.27`.
/// Reference semantics: `PLINK 2` `--glm firth-fallback` (`10.1186/s13742-015-0047-8`).
#[pyfunction]
#[pyo3(name = "gwas_logistic", signature = (dosages, y, covars=None, always_firth=false))]
fn py_gwas_logistic<'py>(
    py: Python<'py>,
    dosages: PyReadonlyArray2<'py, i8>,
    y: PyReadonlyArray1<'py, f64>,
    covars: Option<PyReadonlyArray2<'py, f64>>,
    always_firth: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let gs = dosages.shape();
    if y.len() != gs[1] {
        return Err(PyValueError::new_err(
            "y length must match dosages sample count",
        ));
    }
    let g_data = c_slice_2d(&dosages)?;
    let y_data = y.as_slice()?;
    let c_pair = match &covars {
        Some(c) => {
            if c.shape()[0] != gs[1] {
                return Err(PyValueError::new_err(
                    "covars row count must match dosages sample count",
                ));
            }
            Some((c_slice_2d(c)?, c.shape()[1]))
        }
        None => None,
    };
    let res = run_with_progress(py, || {
        gwas::gwas_logistic(
            g_data,
            gs[0],
            gs[1],
            y_data,
            c_pair.map(|(s, _)| s),
            c_pair.map(|(_, k)| k).unwrap_or(0),
            always_firth,
        )
    })?;
    let d = PyDict::new(py);
    d.set_item("beta", res.beta.into_pyarray(py))?;
    d.set_item("se", res.se.into_pyarray(py))?;
    d.set_item("z_stat", res.z_stat.into_pyarray(py))?;
    d.set_item("p_value", res.p_value.into_pyarray(py))?;
    d.set_item("n_called", res.n_called.into_pyarray(py))?;
    d.set_item("af", res.af.into_pyarray(py))?;
    d.set_item("firth_used", res.firth_used.into_pyarray(py))?;
    Ok(d)
}

/// Select a maximal independent set of unrelated samples whose condensed pairwise relatedness stays below `threshold`.
#[pyfunction]
#[pyo3(name = "maximal_independent_set")]
fn py_maximal_independent_set<'py>(
    py: Python<'py>,
    n_samples: usize,
    condensed_rel: PyReadonlyArray1<'py, f64>,
    threshold: f64,
) -> PyResult<Bound<'py, PyArray1<usize>>> {
    let rel = condensed_rel.as_slice()?.to_vec();
    let keep = py
        .detach(move || statgen::maximal_independent_set(n_samples, &rel, threshold))
        .map_err(py_err)?;
    Ok(keep.into_pyarray(py))
}

/// Compute polygenic risk scores across samples from dosages `(n_variants, n_samples)` and per-variant `weights`.
#[pyfunction]
#[pyo3(name = "prs_score", signature = (dosages, weights, impute_mean=true))]
fn py_prs_score<'py>(
    py: Python<'py>,
    dosages: PyReadonlyArray2<'py, i8>,
    weights: PyReadonlyArray1<'py, f64>,
    impute_mean: bool,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let s = dosages.shape();
    let d = c_slice_2d(&dosages)?;
    let w = weights.as_slice()?;
    let scores = py
        .detach(move || statgen::prs_score(d, s[0], s[1], w, impute_mean))
        .map_err(py_err)?;
    Ok(scores.into_pyarray(py))
}

/// Greedily clump association signals using sparse LD edges `(i_idx, j_idx, r2_vals)` and p-value/r^2 thresholds `(p1, p2, r2)`.
///
/// Citation: Rogers & Huff (2009), "Linkage disequilibrium between loci with unknown phase", DOI: `10.1534/genetics.108.093153`.
/// Reference semantics: `PLINK 2` `--clump` (`10.1186/s13742-015-0047-8`).
#[pyfunction]
#[pyo3(name = "ld_clump", signature = (p_values, i_idx, j_idx, r2_vals, p1=5e-8, p2=1e-2, r2=0.1))]
#[allow(clippy::too_many_arguments)]
fn py_ld_clump<'py>(
    py: Python<'py>,
    p_values: PyReadonlyArray1<'py, f64>,
    i_idx: PyReadonlyArray1<'py, usize>,
    j_idx: PyReadonlyArray1<'py, usize>,
    r2_vals: PyReadonlyArray1<'py, f64>,
    p1: f64,
    p2: f64,
    r2: f64,
) -> PyResult<Bound<'py, PyList>> {
    let p = p_values.as_slice()?.to_vec();
    let ii = i_idx.as_slice()?;
    let jj = j_idx.as_slice()?;
    let rr = r2_vals.as_slice()?;
    if ii.len() != jj.len() || ii.len() != rr.len() {
        return Err(PyValueError::new_err("edge arrays must have equal length"));
    }
    let edges: Vec<(usize, usize, f64)> = ii
        .iter()
        .zip(jj)
        .zip(rr)
        .map(|((&i, &j), &v)| (i, j, v))
        .collect();
    let clumps = py
        .detach(move || statgen::ld_clump(&p, &edges, p1, p2, r2))
        .map_err(py_err)?;
    let out = PyList::empty(py);
    for c in clumps {
        let d = PyDict::new(py);
        d.set_item("index", c.index)?;
        d.set_item("p_value", c.p_value)?;
        d.set_item("members", c.members)?;
        out.append(d)?;
    }
    Ok(out)
}

/// Estimate global ancestry proportions `q` and ancestral allele frequencies `f` via EM (optionally SQUAREM-accelerated).
///
/// Citation: Alexander, Novembre & Lange (2009), "Fast model-based estimation of ancestry in unrelated individuals", DOI: `10.1101/gr.094052.109`.
#[pyfunction]
#[pyo3(name = "admixture_em", signature = (dosages, k, max_iter=200, tol=1e-4, seed=42, accelerate=true))]
#[allow(clippy::too_many_arguments)]
fn py_admixture_em<'py>(
    py: Python<'py>,
    dosages: PyReadonlyArray2<'py, i8>,
    k: usize,
    max_iter: usize,
    tol: f64,
    seed: u64,
    accelerate: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let s = dosages.shape();
    let data = c_slice_2d(&dosages)?;
    let opts = admixture::AdmixtureOptions {
        k,
        max_iter,
        tol,
        seed,
        accelerate,
    };
    let res = run_with_progress(py, || admixture::admixture_em(data, s[0], s[1], opts))?;
    let d = PyDict::new(py);
    d.set_item("q", to_py_arr2(py, res.q, res.n_samples, res.k)?)?;
    d.set_item("f", to_py_arr2(py, res.f, res.n_variants, res.k)?)?;
    d.set_item("log_likelihood", res.log_likelihood)?;
    d.set_item("iterations", res.iterations)?;
    d.set_item("converged", res.converged)?;
    Ok(d)
}

/// Detect ancient DNA IBD segments from phased haplotype allele probabilities `hap_probs` of shape `(n_variants, 2 * n_samples)`.
///
/// Citation: Ringbauer et al. (2024), "Accurate detection of identity-by-descent segments in human ancient DNA", DOI: `10.1038/s41588-023-01582-w`.
#[pyfunction]
#[pyo3(name = "ancibd_hap", signature = (hap_probs, positions, map_cm, af=None, ibd_in=1.0, ibd_out=10.0, ibd_switch=10.0, error_rate=0.001, min_af=0.01, post_thresh=0.95, max_gap_cm=0.75, min_cm=8.0, min_snps=220))]
#[allow(clippy::too_many_arguments)]
fn py_ancibd_hap<'py>(
    py: Python<'py>,
    hap_probs: PyReadonlyArray2<'py, f64>,
    positions: PyReadonlyArray1<'py, u64>,
    map_cm: PyReadonlyArray1<'py, f64>,
    af: Option<PyReadonlyArray1<'py, f64>>,
    ibd_in: f64,
    ibd_out: f64,
    ibd_switch: f64,
    error_rate: f64,
    min_af: f64,
    post_thresh: f64,
    max_gap_cm: f64,
    min_cm: f64,
    min_snps: usize,
) -> PyResult<Bound<'py, PyList>> {
    let s = hap_probs.shape();
    if !s[1].is_multiple_of(2) {
        return Err(PyValueError::new_err(
            "hap_probs must have 2 * n_samples columns",
        ));
    }
    let n_samples = s[1] / 2;
    let hp = c_slice_2d(&hap_probs)?;
    let pos = positions.as_slice()?;
    let cm = map_cm.as_slice()?;
    let af_s = af.as_ref().map(|a| a.as_slice()).transpose()?;
    let opts = ancibd::AncIbdOptions {
        ibd_in,
        ibd_out,
        ibd_switch,
        error_rate,
        min_af,
        post_thresh,
        max_gap_cm,
        min_cm,
        min_snps,
    };
    let segs = run_with_progress(py, || {
        ancibd::ancibd_hap(hp, pos, cm, af_s, n_samples, opts)
    })?;
    let out = PyList::empty(py);
    for seg in segs {
        let d = PyDict::new(py);
        d.set_item("sample_a", seg.sample_a)?;
        d.set_item("sample_b", seg.sample_b)?;
        d.set_item("start_idx", seg.start_idx)?;
        d.set_item("end_idx", seg.end_idx)?;
        d.set_item("start_pos", seg.start_pos)?;
        d.set_item("end_pos", seg.end_pos)?;
        d.set_item("start_cm", seg.start_cm)?;
        d.set_item("end_cm", seg.end_cm)?;
        d.set_item("length_cm", seg.length_cm)?;
        d.set_item("n_snps", seg.n_snps)?;
        d.set_item("max_post", seg.max_post)?;
        d.set_item("mean_post", seg.mean_post)?;
        out.append(d)?;
    }
    Ok(out)
}

/// Detect ancient DNA IBD segments from genotype posterior probabilities `gp` of shape `(n_variants, n_samples, 3)`.
///
/// Citation: Ringbauer et al. (2024), "Accurate detection of identity-by-descent segments in human ancient DNA", DOI: `10.1038/s41588-023-01582-w`.
#[pyfunction]
#[pyo3(name = "ancibd_gp", signature = (gp, positions, map_cm, af=None, ibd_in=1.0, ibd_out=10.0, ibd_switch=10.0, error_rate=0.001, min_af=0.01, post_thresh=0.95, max_gap_cm=0.75, min_cm=8.0, min_snps=220))]
#[allow(clippy::too_many_arguments)]
fn py_ancibd_gp<'py>(
    py: Python<'py>,
    gp: PyReadonlyArray3<'py, f64>,
    positions: PyReadonlyArray1<'py, u64>,
    map_cm: PyReadonlyArray1<'py, f64>,
    af: Option<PyReadonlyArray1<'py, f64>>,
    ibd_in: f64,
    ibd_out: f64,
    ibd_switch: f64,
    error_rate: f64,
    min_af: f64,
    post_thresh: f64,
    max_gap_cm: f64,
    min_cm: f64,
    min_snps: usize,
) -> PyResult<Bound<'py, PyList>> {
    let s = gp.shape();
    if s[2] != 3 {
        return Err(PyValueError::new_err(
            "gp must have shape (n_variants, n_samples, 3)",
        ));
    }
    let n_samples = s[1];
    let gp_s = c_slice_3d(&gp)?;
    let pos = positions.as_slice()?;
    let cm = map_cm.as_slice()?;
    let af_s = af.as_ref().map(|a| a.as_slice()).transpose()?;
    let opts = ancibd::AncIbdOptions {
        ibd_in,
        ibd_out,
        ibd_switch,
        error_rate,
        min_af,
        post_thresh,
        max_gap_cm,
        min_cm,
        min_snps,
    };
    let segs = run_with_progress(py, || {
        ancibd::ancibd_gp(gp_s, pos, cm, af_s, n_samples, opts)
    })?;
    let out = PyList::empty(py);
    for seg in segs {
        let d = PyDict::new(py);
        d.set_item("sample_a", seg.sample_a)?;
        d.set_item("sample_b", seg.sample_b)?;
        d.set_item("start_idx", seg.start_idx)?;
        d.set_item("end_idx", seg.end_idx)?;
        d.set_item("start_pos", seg.start_pos)?;
        d.set_item("end_pos", seg.end_pos)?;
        d.set_item("start_cm", seg.start_cm)?;
        d.set_item("end_cm", seg.end_cm)?;
        d.set_item("length_cm", seg.length_cm)?;
        d.set_item("n_snps", seg.n_snps)?;
        d.set_item("max_post", seg.max_post)?;
        d.set_item("mean_post", seg.mean_post)?;
        out.append(d)?;
    }
    Ok(out)
}

/// Compute per-variant HMM posterior IBD probabilities for sample pair `(i, j)` from phased haplotype probabilities `hap_probs`.
///
/// Citation: Ringbauer et al. (2024), "Accurate detection of identity-by-descent segments in human ancient DNA", DOI: `10.1038/s41588-023-01582-w`.
#[pyfunction]
#[pyo3(name = "ancibd_posteriors_hap", signature = (hap_probs, positions, map_cm, i, j, af=None, ibd_in=1.0, ibd_out=10.0, ibd_switch=10.0, error_rate=0.001, min_af=0.01))]
#[allow(clippy::too_many_arguments)]
fn py_ancibd_posteriors_hap<'py>(
    py: Python<'py>,
    hap_probs: PyReadonlyArray2<'py, f64>,
    positions: PyReadonlyArray1<'py, u64>,
    map_cm: PyReadonlyArray1<'py, f64>,
    i: usize,
    j: usize,
    af: Option<PyReadonlyArray1<'py, f64>>,
    ibd_in: f64,
    ibd_out: f64,
    ibd_switch: f64,
    error_rate: f64,
    min_af: f64,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let s = hap_probs.shape();
    if !s[1].is_multiple_of(2) {
        return Err(PyValueError::new_err(
            "hap_probs must have 2 * n_samples columns",
        ));
    }
    let n_samples = s[1] / 2;
    let hp = c_slice_2d(&hap_probs)?;
    let pos = positions.as_slice()?;
    let cm = map_cm.as_slice()?;
    let af_s = af.as_ref().map(|a| a.as_slice()).transpose()?;
    let opts = ancibd::AncIbdOptions {
        ibd_in,
        ibd_out,
        ibd_switch,
        error_rate,
        min_af,
        ..ancibd::AncIbdOptions::default()
    };
    let post = py
        .detach(move || ancibd::ancibd_posteriors_hap(hp, pos, cm, af_s, n_samples, i, j, opts))
        .map_err(py_err)?;
    Ok(post.into_pyarray(py))
}

/// Detect unphased diploid IBD1 (`IBD >= 1`) and IBD2 segments from genotype posterior triples `gp` of shape `(n_variants, n_samples, 3)`.
///
/// Retains the full `[P(0/0), P(0/1), P(1/1)]` triple (no dosage collapse), using exact HWE-weighted
/// likelihood ratios with symmetric HWE-mixing error smoothing and a 3-state continuous-time HMM
/// (`IBD0`, `IBD1`, `IBD2`). `"IBD2"` segments are called where `P(IBD2) >= post_thresh`, and
/// `"IBD1"` segments are called where `P(IBD1) + P(IBD2) >= post_thresh` (total `IBD >= 1`,
/// matching `ancibd_gp` so true full-sibling tracks are not fragmented at `IBD1 <-> IBD2` switches).
/// Use `ancibd_gp_posteriors` for mutually exclusive `[P(IBD0), P(IBD1), P(IBD2)]` tracks.
///
/// Provenance: Custom `helixx` method — **not** a direct port of `hringbauer/ancIBD`
/// (whose core model is a 5-state phased haplotype-sharing HMM, with optional phased
/// `IBD2=True` in v0.6+, not an unphased 3-state diploid `GP` HMM). Combines classical
/// 3-state `{IBD0, IBD1, IBD2}` HMM modeling and genotype-uncertainty IBD-tract inference
/// with the `ancIBD` segment-calling workflow, HWE-mixing error smoothing, and 5-float
/// sample-major pre-packing.
///
/// Citation: Purcell et al. (2007), "PLINK: A Tool Set for Whole-Genome Association and Population-Based Linkage Analyses", DOI: `10.1086/519795`.
/// Citation: Albrechtsen et al. (2009), "Relatedness mapping and tracts of relatedness for genome-wide data in the presence of linkage disequilibrium", DOI: `10.1002/gepi.20378`.
/// Citation: Severson, Korneliussen & Moltke (2022), "LocalNgsRelate: a software tool for inferring IBD sharing along the genome between pairs of individuals from low-depth NGS data", DOI: `10.1093/bioinformatics/btab732`.
/// Citation: Ringbauer et al. (2024), "Accurate detection of identity-by-descent segments in human ancient DNA", DOI: `10.1038/s41588-023-01582-w`.
#[pyfunction]
#[pyo3(name = "ancibd_gp_ibd2", signature = (gp, positions, map_cm, af=None, r01=1.0, r10=10.0, r12=5.0, r21=10.0, r02=0.0, r20=0.0, error_rate=0.001, min_af=0.01, post_thresh=0.95, max_gap_cm=0.75, min_cm=8.0, min_snps=220))]
#[allow(clippy::too_many_arguments)]
fn py_ancibd_gp_ibd2<'py>(
    py: Python<'py>,
    gp: PyReadonlyArray3<'py, f64>,
    positions: PyReadonlyArray1<'py, u64>,
    map_cm: PyReadonlyArray1<'py, f64>,
    af: Option<PyReadonlyArray1<'py, f64>>,
    r01: f64,
    r10: f64,
    r12: f64,
    r21: f64,
    r02: f64,
    r20: f64,
    error_rate: f64,
    min_af: f64,
    post_thresh: f64,
    max_gap_cm: f64,
    min_cm: f64,
    min_snps: usize,
) -> PyResult<Bound<'py, PyList>> {
    let s = gp.shape();
    if s[2] != 3 {
        return Err(py_err(
            "gp must have shape (n_variants, n_samples, 3)".into(),
        ));
    }
    let n_samples = s[1];
    let gp_s = c_slice_3d(&gp)?;
    let pos = positions.as_slice()?;
    let cm = map_cm.as_slice()?;
    let af_s = af.as_ref().map(|a| a.as_slice()).transpose()?;
    let opts = ancibd_diploid::AncIbdDiploidOptions {
        r01,
        r10,
        r12,
        r21,
        r02,
        r20,
        error_rate,
        min_af,
        post_thresh,
        max_gap_cm,
        min_cm,
        min_snps,
    };
    let segs = run_with_progress(py, || {
        ancibd_diploid::ancibd_gp_ibd2(gp_s, pos, cm, af_s, n_samples, opts)
    })?;
    let out = PyList::empty(py);
    for seg in segs {
        let d = PyDict::new(py);
        d.set_item("kind", seg.kind.as_str())?;
        d.set_item("sample_a", seg.sample_a)?;
        d.set_item("sample_b", seg.sample_b)?;
        d.set_item("start_idx", seg.start_idx)?;
        d.set_item("end_idx", seg.end_idx)?;
        d.set_item("start_pos", seg.start_pos)?;
        d.set_item("end_pos", seg.end_pos)?;
        d.set_item("start_cm", seg.start_cm)?;
        d.set_item("end_cm", seg.end_cm)?;
        d.set_item("length_cm", seg.length_cm)?;
        d.set_item("n_snps", seg.n_snps)?;
        d.set_item("max_post", seg.max_post)?;
        d.set_item("mean_post", seg.mean_post)?;
        out.append(d)?;
    }
    Ok(out)
}

/// Compute per-variant 3-state `[P(IBD0), P(IBD1), P(IBD2)]` posteriors of shape `(n_variants, 3)`
/// for sample pair `(i, j)` from unphased diploid genotype posterior triples `gp` of shape `(n_variants, n_samples, 3)`.
///
/// Provenance: Custom `helixx` method — **not** a direct port of `hringbauer/ancIBD`
/// (whose core model is a 5-state phased haplotype-sharing HMM, with optional phased
/// `IBD2=True` in v0.6+, not an unphased 3-state diploid `GP` HMM).
///
/// Citation: Purcell et al. (2007), "PLINK: A Tool Set for Whole-Genome Association and Population-Based Linkage Analyses", DOI: `10.1086/519795`.
/// Citation: Albrechtsen et al. (2009), "Relatedness mapping and tracts of relatedness for genome-wide data in the presence of linkage disequilibrium", DOI: `10.1002/gepi.20378`.
/// Citation: Severson, Korneliussen & Moltke (2022), "LocalNgsRelate: a software tool for inferring IBD sharing along the genome between pairs of individuals from low-depth NGS data", DOI: `10.1093/bioinformatics/btab732`.
/// Citation: Ringbauer et al. (2024), "Accurate detection of identity-by-descent segments in human ancient DNA", DOI: `10.1038/s41588-023-01582-w`.
#[pyfunction]
#[pyo3(name = "ancibd_gp_posteriors", signature = (gp, positions, map_cm, i, j, af=None, r01=1.0, r10=10.0, r12=5.0, r21=10.0, r02=0.0, r20=0.0, error_rate=0.001, min_af=0.01))]
#[allow(clippy::too_many_arguments)]
fn py_ancibd_gp_posteriors<'py>(
    py: Python<'py>,
    gp: PyReadonlyArray3<'py, f64>,
    positions: PyReadonlyArray1<'py, u64>,
    map_cm: PyReadonlyArray1<'py, f64>,
    i: usize,
    j: usize,
    af: Option<PyReadonlyArray1<'py, f64>>,
    r01: f64,
    r10: f64,
    r12: f64,
    r21: f64,
    r02: f64,
    r20: f64,
    error_rate: f64,
    min_af: f64,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let s = gp.shape();
    if s[2] != 3 {
        return Err(py_err(
            "gp must have shape (n_variants, n_samples, 3)".into(),
        ));
    }
    let n_samples = s[1];
    let gp_s = c_slice_3d(&gp)?;
    let pos = positions.as_slice()?;
    let cm = map_cm.as_slice()?;
    let af_s = af.as_ref().map(|a| a.as_slice()).transpose()?;
    let opts = ancibd_diploid::AncIbdDiploidOptions {
        r01,
        r10,
        r12,
        r21,
        r02,
        r20,
        error_rate,
        min_af,
        ..ancibd_diploid::AncIbdDiploidOptions::default()
    };
    let post = py
        .detach(move || {
            ancibd_diploid::ancibd_gp_posteriors(gp_s, pos, cm, af_s, n_samples, i, j, opts)
        })
        .map_err(py_err)?;
    let nv = post.len();
    let flat: Vec<f64> = post.into_iter().flatten().collect();
    let arr = PyArray1::from_vec(py, flat);
    arr.reshape([nv, 3])
}

/// Compute condensed pairwise mismatch rates (PMR) and overlapping called-site counts from pseudohaploid calls `(n_variants, n_samples)`.
#[pyfunction]
#[pyo3(name = "pseudohaploid_pmr")]
#[allow(clippy::type_complexity)]
fn py_pseudohaploid_pmr<'py>(
    py: Python<'py>,
    calls: PyReadonlyArray2<'py, i8>,
) -> PyResult<(Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<u64>>)> {
    let s = calls.shape();
    let data = c_slice_2d(&calls)?;
    let (pmr, cnt) = run_with_progress(py, || adna::pseudohaploid_pmr(data, s[0], s[1]))?;
    Ok((pmr.into_pyarray(py), cnt.into_pyarray(py)))
}

/// Classify ancient DNA pairwise kinship degrees from PMR and overlapping SNP counts using the READ method.
///
/// Citation: Monroy Kuhn, Jakobsson & Günther (2018), "Estimating genetic kin relationships in prehistoric populations", DOI: `10.1371/journal.pone.0195491`.
#[pyfunction]
#[pyo3(name = "adna_read", signature = (n_samples, pmr, n_called, p0_ref=None, min_snps=100))]
fn py_adna_read<'py>(
    py: Python<'py>,
    n_samples: usize,
    pmr: PyReadonlyArray1<'py, f64>,
    n_called: PyReadonlyArray1<'py, u64>,
    p0_ref: Option<f64>,
    min_snps: u64,
) -> PyResult<Bound<'py, PyDict>> {
    let pv = pmr.as_slice()?.to_vec();
    let cv = n_called.as_slice()?.to_vec();
    let res = py
        .detach(move || adna::adna_read(n_samples, &pv, &cv, p0_ref, min_snps))
        .map_err(py_err)?;
    let out = PyDict::new(py);
    out.set_item("p0", res.p0)?;
    let rows = PyList::empty(py);
    for pair in res.pairs {
        let d = PyDict::new(py);
        d.set_item("sample_a", pair.sample_a)?;
        d.set_item("sample_b", pair.sample_b)?;
        d.set_item("pmr", pair.pmr)?;
        d.set_item("p0_norm", pair.p0_norm)?;
        d.set_item("n_called", pair.n_called)?;
        d.set_item("degree", pair.degree.as_str())?;
        rows.append(d)?;
    }
    out.set_item("pairs", rows)?;
    Ok(out)
}

/// Compute genomic-block-jackknifed Patterson D(A, B; C, D) statistic returning `estimate`, `se`, `z_score`, `p_value`, `n_sites`, and `n_blocks`.
///
/// Citation: Patterson et al. (2012), "Ancient admixture in human history", DOI: `10.1534/genetics.112.145037`.
/// Reference semantics: `ADMIXTOOLS` `qpDstat` / `scikit-allel` `allel.blockwise_patterson_d`.
#[pyfunction]
#[pyo3(name = "qp_dstat", signature = (positions, aca, acb, acc, acd, block_size_bp=5_000_000))]
#[allow(clippy::too_many_arguments)]
fn py_qp_dstat<'py>(
    py: Python<'py>,
    positions: PyReadonlyArray1<'py, u64>,
    aca: PyReadonlyArray2<'py, u64>,
    acb: PyReadonlyArray2<'py, u64>,
    acc: PyReadonlyArray2<'py, u64>,
    acd: PyReadonlyArray2<'py, u64>,
    block_size_bp: u64,
) -> PyResult<Bound<'py, PyDict>> {
    let pos = positions.as_slice()?.to_vec();
    let a = counts_from_2d(&aca)?;
    let b = counts_from_2d(&acb)?;
    let c = counts_from_2d(&acc)?;
    let d = counts_from_2d(&acd)?;
    let st = py
        .detach(move || adna::qp_dstat(&pos, &a, &b, &c, &d, block_size_bp))
        .map_err(py_err)?;
    let out = PyDict::new(py);
    out.set_item("estimate", st.estimate)?;
    out.set_item("se", st.se)?;
    out.set_item("z_score", st.z_score)?;
    out.set_item("p_value", st.p_value())?;
    out.set_item("n_sites", st.n_sites)?;
    out.set_item("n_blocks", st.n_blocks)?;
    Ok(out)
}

/// Compute genomic-block-jackknifed Patterson f3(C; A, B) statistic returning `estimate`, `se`, `z_score`, `p_value`, `n_sites`, and `n_blocks`.
///
/// Citation: Patterson et al. (2012), "Ancient admixture in human history", DOI: `10.1534/genetics.112.145037`.
/// Reference semantics: `ADMIXTOOLS` `qp3Pop` / `scikit-allel` `allel.blockwise_patterson_f3`.
#[pyfunction]
#[pyo3(name = "qp_f3", signature = (positions, acc, aca, acb, block_size_bp=5_000_000))]
fn py_qp_f3<'py>(
    py: Python<'py>,
    positions: PyReadonlyArray1<'py, u64>,
    acc: PyReadonlyArray2<'py, u64>,
    aca: PyReadonlyArray2<'py, u64>,
    acb: PyReadonlyArray2<'py, u64>,
    block_size_bp: u64,
) -> PyResult<Bound<'py, PyDict>> {
    let pos = positions.as_slice()?.to_vec();
    let c = counts_from_2d(&acc)?;
    let a = counts_from_2d(&aca)?;
    let b = counts_from_2d(&acb)?;
    let st = py
        .detach(move || adna::qp_f3(&pos, &c, &a, &b, block_size_bp))
        .map_err(py_err)?;
    let out = PyDict::new(py);
    out.set_item("estimate", st.estimate)?;
    out.set_item("se", st.se)?;
    out.set_item("z_score", st.z_score)?;
    out.set_item("p_value", st.p_value())?;
    out.set_item("n_sites", st.n_sites)?;
    out.set_item("n_blocks", st.n_blocks)?;
    Ok(out)
}

/// Compute Beta(a, b) MAF-based variant weights evaluated at minor allele frequencies folded from `af`.
#[pyfunction]
#[pyo3(name = "beta_maf_weights", signature = (af, a=1.0, b=25.0))]
fn py_beta_maf_weights<'py>(
    py: Python<'py>,
    af: PyReadonlyArray1<'py, f64>,
    a: f64,
    b: f64,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let freqs = af.as_slice()?.to_vec();
    let w = py.detach(move || rare::beta_maf_weights(&freqs, a, b));
    Ok(w.into_pyarray(py))
}

/// Combine p-values (optionally weighted) using the Aggregated Cauchy Association Test (ACAT).
///
/// Citation: Liu et al. (2019), "ACAT: A fast and powerful p value combination method for rare-variant analysis in sequencing studies", DOI: `10.1016/j.ajhg.2019.01.002`.
#[pyfunction]
#[pyo3(name = "acat_combine", signature = (p_values, weights=None))]
fn py_acat_combine<'py>(
    py: Python<'py>,
    p_values: PyReadonlyArray1<'py, f64>,
    weights: Option<PyReadonlyArray1<'py, f64>>,
) -> PyResult<f64> {
    let ps = p_values.as_slice()?.to_vec();
    let ws = match weights {
        Some(w) => Some(w.as_slice()?.to_vec()),
        None => None,
    };
    py.detach(move || rare::acat_combine(&ps, ws.as_deref()))
        .map_err(py_err)
}

fn set_test_to_dict<'py>(py: Python<'py>, r: rare::SetTestResult) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    out.set_item("n_variants", r.n_variants)?;
    out.set_item("stat", r.stat)?;
    out.set_item("beta", r.beta)?;
    out.set_item("se", r.se)?;
    out.set_item("p_value", r.p_value)?;
    Ok(out)
}

/// Run a weighted rare-variant burden association test for variants with `MAF <= maf_max`, adjusting for optional covariates.
#[pyfunction]
#[pyo3(name = "burden_test", signature = (dosages, y, covars=None, weights=None, maf_max=0.05))]
#[allow(clippy::too_many_arguments)]
fn py_burden_test<'py>(
    py: Python<'py>,
    dosages: PyReadonlyArray2<'py, i8>,
    y: PyReadonlyArray1<'py, f64>,
    covars: Option<PyReadonlyArray2<'py, f64>>,
    weights: Option<PyReadonlyArray1<'py, f64>>,
    maf_max: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let shape = dosages.shape();
    let (nv, ns) = (shape[0], shape[1]);
    let g = c_slice_2d(&dosages)?;
    let yv = y.as_slice()?;
    let (cov, n_cov) = match &covars {
        Some(c) => {
            let cs = c.shape();
            if cs[0] != ns {
                return Err(PyValueError::new_err("covars rows must match n_samples"));
            }
            (Some(c_slice_2d(c)?), cs[1])
        }
        None => (None, 0),
    };
    let ws = weights.as_ref().map(|w| w.as_slice()).transpose()?;
    let res = py
        .detach(move || rare::burden_test(g, nv, ns, yv, cov, n_cov, ws, maf_max))
        .map_err(py_err)?;
    set_test_to_dict(py, res)
}

/// Run the Sequence Kernel Association Test (SKAT) for rare variants with `MAF <= maf_max`, adjusting for optional covariates.
///
/// Citation: Wu et al. (2011), "Rare-variant association testing for sequencing data with the sequence kernel association test", DOI: `10.1016/j.ajhg.2011.05.029`.
#[pyfunction]
#[pyo3(name = "skat_test", signature = (dosages, y, covars=None, weights=None, maf_max=0.05))]
#[allow(clippy::too_many_arguments)]
fn py_skat_test<'py>(
    py: Python<'py>,
    dosages: PyReadonlyArray2<'py, i8>,
    y: PyReadonlyArray1<'py, f64>,
    covars: Option<PyReadonlyArray2<'py, f64>>,
    weights: Option<PyReadonlyArray1<'py, f64>>,
    maf_max: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let shape = dosages.shape();
    let (nv, ns) = (shape[0], shape[1]);
    let g = c_slice_2d(&dosages)?;
    let yv = y.as_slice()?;
    let (cov, n_cov) = match &covars {
        Some(c) => {
            let cs = c.shape();
            if cs[0] != ns {
                return Err(PyValueError::new_err("covars rows must match n_samples"));
            }
            (Some(c_slice_2d(c)?), cs[1])
        }
        None => (None, 0),
    };
    let ws = weights.as_ref().map(|w| w.as_slice()).transpose()?;
    let res = py
        .detach(move || rare::skat_test(g, nv, ns, yv, cov, n_cov, ws, maf_max))
        .map_err(py_err)?;
    set_test_to_dict(py, res)
}

/// Scan GFF3 gene intervals on `contig` and run burden, SKAT, and ACAT-combined rare-variant tests per gene.
///
/// Citations: Wu et al. (2011), "Rare-variant association testing for sequencing data with the sequence kernel association test", DOI: `10.1016/j.ajhg.2011.05.029`; Liu et al. (2019), "ACAT: A fast and powerful p value combination method for rare-variant analysis in sequencing studies", DOI: `10.1016/j.ajhg.2019.01.002`.
#[pyfunction]
#[pyo3(name = "scan_genes", signature = (dosages, positions, contig, gff_path, y, covars=None, feature_types=None, maf_max=0.05))]
#[allow(clippy::too_many_arguments)]
fn py_scan_genes<'py>(
    py: Python<'py>,
    dosages: PyReadonlyArray2<'py, i8>,
    positions: PyReadonlyArray1<'py, u64>,
    contig: &str,
    gff_path: &str,
    y: PyReadonlyArray1<'py, f64>,
    covars: Option<PyReadonlyArray2<'py, f64>>,
    feature_types: Option<Vec<String>>,
    maf_max: f64,
) -> PyResult<Bound<'py, PyList>> {
    let shape = dosages.shape();
    let (nv, ns) = (shape[0], shape[1]);
    let pos = positions.as_slice()?;
    if pos.len() != nv {
        return Err(PyValueError::new_err(
            "positions length must match dosages rows",
        ));
    }
    let g = c_slice_2d(&dosages)?;
    let yv = y.as_slice()?;
    let (cov, n_cov) = match &covars {
        Some(c) => {
            let cs = c.shape();
            if cs[0] != ns {
                return Err(PyValueError::new_err("covars rows must match n_samples"));
            }
            (Some(c_slice_2d(c)?), cs[1])
        }
        None => (None, 0),
    };
    let contig_owned = contig.to_owned();
    let gff_owned = gff_path.to_owned();
    let results = py
        .detach(move || {
            let ft_refs: Option<Vec<&str>> = feature_types
                .as_ref()
                .map(|v| v.iter().map(String::as_str).collect());
            let feats = intervals::read_gff(&gff_owned, ft_refs.as_deref())?;
            rare::scan_genes(g, pos, ns, &contig_owned, &feats, yv, cov, n_cov, maf_max)
        })
        .map_err(py_err)?;
    let out = PyList::empty(py);
    for r in results {
        let d = PyDict::new(py);
        d.set_item("gene_id", r.gene_id)?;
        d.set_item("contig", r.contig)?;
        d.set_item("start", r.start)?;
        d.set_item("end", r.end)?;
        d.set_item("burden", set_test_to_dict(py, r.burden)?)?;
        d.set_item("skat", set_test_to_dict(py, r.skat)?)?;
        d.set_item("acat_p", r.acat_p)?;
        out.append(d)?;
    }
    Ok(out)
}

/// Tune clumping-and-thresholding (C+T) PRS hyperparameters over `(p_grid, r2_grid)` on validation dosages and phenotype `y_val`.
#[pyfunction]
#[pyo3(name = "prs_ct_tune", signature = (val_dosages, positions, y_val, betas, p_values, max_dist_bp=250_000, p_grid=None, r2_grid=None))]
#[allow(clippy::too_many_arguments)]
fn py_prs_ct_tune<'py>(
    py: Python<'py>,
    val_dosages: PyReadonlyArray2<'py, i8>,
    positions: PyReadonlyArray1<'py, u64>,
    y_val: PyReadonlyArray1<'py, f64>,
    betas: PyReadonlyArray1<'py, f64>,
    p_values: PyReadonlyArray1<'py, f64>,
    max_dist_bp: u64,
    p_grid: Option<Vec<f64>>,
    r2_grid: Option<Vec<f64>>,
) -> PyResult<Bound<'py, PyDict>> {
    let vs = val_dosages.shape();
    if vs[0] != positions.len() {
        return Err(PyValueError::new_err(
            "val_dosages row count must match positions length",
        ));
    }
    let n_val = vs[1];
    let g = c_slice_2d(&val_dosages)?;
    let pos = positions.as_slice()?;
    let yv = y_val.as_slice()?;
    let bs = betas.as_slice()?;
    let ps = p_values.as_slice()?;
    let pg = p_grid.unwrap_or_else(|| vec![5e-8, 1e-6, 1e-4, 1e-3, 1e-2, 0.05, 0.1, 0.5, 1.0]);
    let rg = r2_grid.unwrap_or_else(|| vec![0.1, 0.2, 0.5]);
    let res = py
        .detach(move || prs::prs_ct_tune(g, pos, n_val, yv, bs, ps, max_dist_bp, &pg, &rg))
        .map_err(py_err)?;
    let out = PyDict::new(py);
    out.set_item("best_p_thresh", res.best_p_thresh)?;
    out.set_item("best_r2_thresh", res.best_r2_thresh)?;
    out.set_item("best_val_r2", res.best_val_r2)?;
    out.set_item("n_snps", res.n_snps)?;
    out.set_item("weights", res.weights)?;
    Ok(out)
}

/// Fit an L2-regularized (ridge) polygenic risk score model on genotype dosages and continuous trait `y`.
#[pyfunction]
#[pyo3(name = "prs_ridge", signature = (dosages, y, lambda_val))]
fn py_prs_ridge<'py>(
    py: Python<'py>,
    dosages: PyReadonlyArray2<'py, i8>,
    y: PyReadonlyArray1<'py, f64>,
    lambda_val: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let shape = dosages.shape();
    let (nv, ns) = (shape[0], shape[1]);
    let g = c_slice_2d(&dosages)?;
    let yv = y.as_slice()?;
    let res = py
        .detach(move || prs::prs_ridge(g, nv, ns, yv, lambda_val))
        .map_err(py_err)?;
    let out = PyDict::new(py);
    out.set_item("lambda", res.lambda)?;
    out.set_item("intercept", res.intercept)?;
    out.set_item("weights", res.weights.into_pyarray(py))?;
    out.set_item("means", res.means.into_pyarray(py))?;
    out.set_item("train_r2", res.train_r2)?;
    Ok(out)
}

/// Read genotype dosages for a region from a PLINK 2 `.pgen`/`.pvar`/`.psam` fileset, returning `(sample_ids, positions, dosages)`.
///
/// Citation: Chang et al. (2015), "Second-generation PLINK: rising to the challenge of larger and richer datasets", DOI: `10.1186/s13742-015-0047-8`.
#[pyfunction]
#[pyo3(name = "read_pgen_dosages", signature = (path, contig, start, end, samples=None))]
#[allow(clippy::type_complexity)]
fn py_read_pgen_dosages<'py>(
    py: Python<'py>,
    path: &str,
    contig: &str,
    start: u64,
    end: u64,
    samples: Option<Vec<String>>,
) -> PyResult<(
    Vec<String>,
    Bound<'py, PyArray1<u64>>,
    Bound<'py, PyArray2<i8>>,
)> {
    let region = Region {
        start,
        end,
        width: checked_width(start, end)?,
    };
    let blk = py
        .detach(|| {
            let ds = PgenDataset::open(path)?;
            let srefs: Option<Vec<&str>> = samples
                .as_ref()
                .map(|v| v.iter().map(String::as_str).collect());
            let q = RegionQuery {
                contig,
                region,
                samples: srefs.as_deref(),
                filter: Filter::All,
            };
            ds.load_dosages(&q, Callable::All)
        })
        .map_err(py_err)?;
    dosages_to_pytuple(py, blk)
}

#[pymodule]
fn helixx(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyTreeSequence>()?;
    let mut exports: Vec<String> = vec!["PyTreeSequence".to_owned()];
    macro_rules! add {
        ($($fn:ident),+ $(,)?) => {
            $(
                let f = wrap_pyfunction!($fn, m)?;
                exports.push(f.getattr("__name__")?.extract::<String>()?);
                m.add_function(f)?;
            )+
        };
    }
    add!(
        py_sfs,
        py_sfs_folded,
        py_joint_sfs_folded,
        py_watterson_theta,
        py_tajima_d,
        py_windowed_tajima_d,
        py_observed_heterozygosity,
        py_inbreeding_coefficient,
        py_hwe_exact_test,
        py_weir_cockerham_fst,
        py_rogers_huff_r,
        py_ld_prune,
        py_windowed_garud_h,
        py_windowed_garud_g,
        py_pbs,
        py_ehh_decay,
        py_xpehh,
        py_ihs,
        py_nsl,
        py_xpnsl,
        py_pca,
        py_pairwise_distance,
        py_grm,
        py_king_kinship,
        py_find_ibd,
        py_patterson_f2,
        py_average_patterson_f3,
        py_average_patterson_d,
        py_scan_windows,
        py_qc_scan,
        py_load_dosages,
        py_read_plink_dosages,
        py_plink_qc_scan,
        py_plink_scan_windows,
        py_read_vcf_dosages,
        py_vcf_qc_scan,
        py_vcf_scan_windows,
        py_fay_wu_h,
        py_fu_li_d,
        py_fu_li_f,
        py_windowed_watterson_theta,
        py_windowed_weir_cockerham_fst,
        py_all_pairs_fst,
        py_find_roh,
        py_pc_relate,
        py_read_bcf_dosages,
        py_bcf_qc_scan,
        py_bcf_scan_windows,
        py_tskit_info,
        py_tskit_diversity,
        py_tskit_divergence,
        py_tskit_fst,
        py_tskit_segregating_sites,
        py_tskit_tajimas_d,
        py_tskit_f2,
        py_tskit_f3,
        py_tskit_f4,
        py_tskit_afs,
        py_tskit_load_dosages,
        py_phased_ld_matrix,
        py_phased_bounded_ld,
        py_phased_ld_decay,
        py_read_bed,
        py_read_gff,
        py_gwas_linear,
        py_gwas_logistic,
        py_maximal_independent_set,
        py_prs_score,
        py_ld_clump,
        py_admixture_em,
        py_ancibd_hap,
        py_ancibd_gp,
        py_ancibd_posteriors_hap,
        py_ancibd_gp_ibd2,
        py_ancibd_gp_posteriors,
        py_pseudohaploid_pmr,
        py_adna_read,
        py_qp_dstat,
        py_qp_f3,
        py_beta_maf_weights,
        py_acat_combine,
        py_burden_test,
        py_skat_test,
        py_scan_genes,
        py_prs_ct_tune,
        py_prs_ridge,
        py_read_pgen_dosages,
        py_set_progress,
        py_get_progress,
    );
    m.add("__all__", exports)?;
    Ok(())
}
