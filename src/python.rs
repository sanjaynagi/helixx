//! Coarse-grained Python bindings via PyO3 + zero-copy NumPy arrays.
use crate::{
    Callable, Counts, Region, Window, admixture, adna, ancibd,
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

fn counts_from_2d(arr: &PyReadonlyArray2<'_, u64>) -> PyResult<Vec<Counts>> {
    let shape = arr.shape();
    if shape[1] < 2 || shape[1] > 4 {
        return Err(PyValueError::new_err(
            "allele counts must have 2 to 4 columns",
        ));
    }
    let slice = arr
        .as_slice()
        .map_err(|_| PyValueError::new_err("array must be contiguous"))?;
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
    let slice = arr
        .as_slice()
        .map_err(|_| PyValueError::new_err("array must be contiguous"))?;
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

// === SFS, Watterson, Tajima, Jackknife ===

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

#[pyfunction]
#[pyo3(name = "tajima_d", signature = (ac, min_sites=3))]
fn py_tajima_d(ac: PyReadonlyArray2<'_, u64>, min_sites: usize) -> PyResult<f64> {
    Ok(sfs::tajima_d(&counts_from_2d(&ac)?, min_sites))
}

#[pyfunction]
#[pyo3(name = "moving_tajima_d", signature = (ac, size, step, min_sites=3))]
fn py_moving_tajima_d<'py>(
    py: Python<'py>,
    ac: PyReadonlyArray2<'py, u64>,
    size: usize,
    step: usize,
    min_sites: usize,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let out = sfs::moving_tajima_d(&counts_from_2d(&ac)?, size, step, min_sites).map_err(py_err)?;
    Ok(out.into_pyarray(py))
}

// === Genotype / HW / FST ===

#[pyfunction]
#[pyo3(name = "observed_heterozygosity")]
fn py_observed_heterozygosity<'py>(
    py: Python<'py>,
    g: PyReadonlyArray3<'py, i8>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let s = g.shape();
    let out = genotype::observed_heterozygosity(g.as_slice()?, s[0], s[1], s[2]).map_err(py_err)?;
    Ok(out.into_pyarray(py))
}

#[pyfunction]
#[pyo3(name = "inbreeding_coefficient")]
fn py_inbreeding_coefficient<'py>(
    py: Python<'py>,
    g: PyReadonlyArray3<'py, i8>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let s = g.shape();
    let out = genotype::inbreeding_coefficient(g.as_slice()?, s[0], s[1], s[2]).map_err(py_err)?;
    Ok(out.into_pyarray(py))
}

#[pyfunction]
#[pyo3(name = "hwe_exact_test")]
fn py_hwe_exact_test(obs_hets: u64, obs_hom1: u64, obs_hom2: u64) -> f64 {
    genotype::hwe_exact_test(obs_hets, obs_hom1, obs_hom2)
}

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
    let wc = genotype::weir_cockerham_fst(g.as_slice()?, s[0], s[1], &refs, max_allele)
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

#[pyfunction]
#[pyo3(name = "rogers_huff_r")]
fn py_rogers_huff_r<'py>(
    py: Python<'py>,
    gn: PyReadonlyArray2<'py, i8>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let s = gn.shape();
    let out = ld::rogers_huff_r(gn.as_slice()?, s[0], s[1]).map_err(py_err)?;
    Ok(out.into_pyarray(py))
}

#[pyfunction]
#[pyo3(name = "locate_unlinked", signature = (gn, size=100, step=20, threshold=0.1))]
fn py_locate_unlinked<'py>(
    py: Python<'py>,
    gn: PyReadonlyArray2<'py, i8>,
    size: usize,
    step: usize,
    threshold: f64,
) -> PyResult<Bound<'py, PyArray1<bool>>> {
    let s = gn.shape();
    let out =
        ld::locate_unlinked(gn.as_slice()?, s[0], s[1], size, step, threshold).map_err(py_err)?;
    Ok(out.into_pyarray(py))
}

// === Selection ===

#[pyfunction]
#[pyo3(name = "moving_garud_h")]
fn py_moving_garud_h<'py>(
    py: Python<'py>,
    h: PyReadonlyArray2<'py, i8>,
    size: usize,
    step: usize,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let s = h.shape();
    let res = selection::moving_garud_h(h.as_slice()?, s[0], s[1], size, step).map_err(py_err)?;
    let rows = res.len();
    let flat: Vec<f64> = res
        .into_iter()
        .flat_map(|g| [g.h1, g.h12, g.h123, g.h2_h1])
        .collect();
    to_py_arr2(py, flat, rows, 4)
}

#[pyfunction]
#[pyo3(name = "moving_garud_g")]
fn py_moving_garud_g<'py>(
    py: Python<'py>,
    gn: PyReadonlyArray2<'py, i8>,
    size: usize,
    step: usize,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let s = gn.shape();
    let res = selection::moving_garud_g(gn.as_slice()?, s[0], s[1], size, step).map_err(py_err)?;
    let rows = res.len();
    let flat: Vec<f64> = res
        .into_iter()
        .flat_map(|g| [g.g1, g.g12, g.g123, g.g2_g1])
        .collect();
    to_py_arr2(py, flat, rows, 4)
}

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

#[pyfunction]
#[pyo3(name = "ehh_decay", signature = (h, truncate=false))]
fn py_ehh_decay<'py>(
    py: Python<'py>,
    h: PyReadonlyArray2<'py, i8>,
    truncate: bool,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let s = h.shape();
    let out = selection::ehh_decay(h.as_slice()?, s[0], s[1], truncate).map_err(py_err)?;
    Ok(out.into_pyarray(py))
}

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
    let out = selection::xpehh(
        h1.as_slice()?,
        h2.as_slice()?,
        s1[1],
        s2[1],
        pos.as_slice()?,
        opts,
    )
    .map_err(py_err)?;
    Ok(out.into_pyarray(py))
}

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
    let out = selection::ihs(h.as_slice()?, s[0], s[1], pos.as_slice()?, min_maf, opts)
        .map_err(py_err)?;
    Ok(out.into_pyarray(py))
}

#[pyfunction]
#[pyo3(name = "nsl")]
fn py_nsl<'py>(
    py: Python<'py>,
    h: PyReadonlyArray2<'py, i8>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let s = h.shape();
    let out = selection::nsl(h.as_slice()?, s[0], s[1]).map_err(py_err)?;
    Ok(out.into_pyarray(py))
}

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
    let out =
        selection::xpnsl(h1.as_slice()?, h2.as_slice()?, s1[0], s1[1], s2[1]).map_err(py_err)?;
    Ok(out.into_pyarray(py))
}

// === PCA ===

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
    let res = pca::pca(
        gn.as_slice()?,
        s[0],
        s[1],
        n_components,
        Scaler::Patterson { ploidy },
    )
    .map_err(py_err)?;
    Ok((
        to_py_arr2(py, res.coords, res.n_samples, res.n_components)?,
        res.explained_variance_ratio.into_pyarray(py),
        to_py_arr2(py, res.components, res.n_components, res.n_features)?,
    ))
}

// === Distance, KING, IBIS ===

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
    let out = distance::pairwise_distance(x.as_slice()?, s[0], s[1], m).map_err(py_err)?;
    Ok(out.into_pyarray(py))
}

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
    let out = distance::grm(gn.as_slice()?, s[0], s[1], m).map_err(py_err)?;
    to_py_arr2(py, out, s[1], s[1])
}

#[pyfunction]
#[pyo3(name = "king_kinship")]
fn py_king_kinship<'py>(
    py: Python<'py>,
    gn: PyReadonlyArray2<'py, i8>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let s = gn.shape();
    let out = distance::king_kinship(gn.as_slice()?, s[0], s[1]).map_err(py_err)?;
    Ok(out.into_pyarray(py))
}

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
    let segs = ibis::find_ibd(
        gn.as_slice()?,
        pos.as_slice()?,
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
    .map_err(py_err)?;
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
    let windows = py
        .detach(|| {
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
            Ok::<_, Box<dyn std::error::Error + Send + Sync>>(windows)
        })
        .map_err(py_err)?;
    windows_to_pylist(py, windows)
}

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

#[pyfunction]
#[pyo3(name = "fay_wu_h", signature = (dac, n, normed=false))]
fn py_fay_wu_h(dac: PyReadonlyArray1<'_, u64>, n: usize, normed: bool) -> PyResult<f64> {
    sfs::fay_wu_h(dac.as_slice()?, n, normed).map_err(py_err)
}

#[pyfunction]
#[pyo3(name = "fu_li_d")]
fn py_fu_li_d(dac: PyReadonlyArray1<'_, u64>, n: usize) -> PyResult<f64> {
    sfs::fu_li_d(dac.as_slice()?, n).map_err(py_err)
}

#[pyfunction]
#[pyo3(name = "fu_li_f")]
fn py_fu_li_f(dac: PyReadonlyArray1<'_, u64>, n: usize) -> PyResult<f64> {
    sfs::fu_li_f(dac.as_slice()?, n).map_err(py_err)
}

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
        calls.as_slice()?,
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

#[pyfunction]
#[pyo3(name = "roh_mhmm", signature = (dosages, pos, phet_roh=0.001, phet_nonroh=None, transition=1e-6, min_roh=0, contig_size=None))]
#[allow(clippy::too_many_arguments)]
fn py_roh_mhmm<'py>(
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
    let res = roh::roh_mhmm(
        dosages.as_slice()?,
        pos.as_slice()?,
        RohOptions {
            phet_roh,
            phet_nonroh: &nonroh,
            transition,
            min_roh,
            contig_size,
        },
    )
    .map_err(py_err)?;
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
    let res = pc_relate::pc_relate(
        dosages.as_slice()?,
        ds[0],
        ds[1],
        pcs.as_slice()?,
        ps[1],
        maf_thresh,
    )
    .map_err(py_err)?;
    Ok((
        res.phi.into_pyarray(py),
        res.k0.into_pyarray(py),
        res.k2.into_pyarray(py),
    ))
}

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
    // Copy owned buffer before releasing the GIL to prevent Python-side aliasing/data races.
    let data = haplotypes.as_slice()?.to_vec();
    let rows = py
        .detach(move || ld::phased_ld_matrix(&data, s[0], s[1]))
        .map_err(py_err)?;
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
    let data = haplotypes.as_slice()?.to_vec();
    let pos = positions.as_slice()?.to_vec();
    let pairs = py
        .detach(move || ld::phased_bounded_ld(&data, &pos, s[1], max_distance, min_r2))
        .map_err(py_err)?;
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
    let data = haplotypes.as_slice()?.to_vec();
    let pos = positions.as_slice()?.to_vec();
    let bins = py
        .detach(move || ld::phased_ld_decay(&data, &pos, s[1], max_distance, bin_size))
        .map_err(py_err)?;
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
    let g_data = dosages.as_slice()?.to_vec();
    let y_data = y.as_slice()?.to_vec();
    let c_pair = match &covars {
        Some(c) => {
            if c.shape()[0] != gs[1] {
                return Err(PyValueError::new_err(
                    "covars row count must match dosages sample count",
                ));
            }
            Some((c.as_slice()?.to_vec(), c.shape()[1]))
        }
        None => None,
    };
    let res = py
        .detach(move || {
            gwas::gwas_linear(
                &g_data,
                gs[0],
                gs[1],
                &y_data,
                ys[1],
                c_pair.as_ref().map(|(s, _)| s.as_slice()),
                c_pair.as_ref().map(|(_, k)| *k).unwrap_or(0),
            )
        })
        .map_err(py_err)?;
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
    let g_data = dosages.as_slice()?.to_vec();
    let y_data = y.as_slice()?.to_vec();
    let c_pair = match &covars {
        Some(c) => {
            if c.shape()[0] != gs[1] {
                return Err(PyValueError::new_err(
                    "covars row count must match dosages sample count",
                ));
            }
            Some((c.as_slice()?.to_vec(), c.shape()[1]))
        }
        None => None,
    };
    let res = py
        .detach(move || {
            gwas::gwas_logistic(
                &g_data,
                gs[0],
                gs[1],
                &y_data,
                c_pair.as_ref().map(|(s, _)| s.as_slice()),
                c_pair.as_ref().map(|(_, k)| *k).unwrap_or(0),
                always_firth,
            )
        })
        .map_err(py_err)?;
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

#[pyfunction]
#[pyo3(name = "prs_score", signature = (dosages, weights, impute_mean=true))]
fn py_prs_score<'py>(
    py: Python<'py>,
    dosages: PyReadonlyArray2<'py, i8>,
    weights: PyReadonlyArray1<'py, f64>,
    impute_mean: bool,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let s = dosages.shape();
    let d = dosages.as_slice()?.to_vec();
    let w = weights.as_slice()?.to_vec();
    let scores = py
        .detach(move || statgen::prs_score(&d, s[0], s[1], &w, impute_mean))
        .map_err(py_err)?;
    Ok(scores.into_pyarray(py))
}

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
    let data = dosages.as_slice()?.to_vec();
    let opts = admixture::AdmixtureOptions {
        k,
        max_iter,
        tol,
        seed,
        accelerate,
    };
    let res = py
        .detach(move || admixture::admixture_em(&data, s[0], s[1], opts))
        .map_err(py_err)?;
    let d = PyDict::new(py);
    d.set_item("q", to_py_arr2(py, res.q, res.n_samples, res.k)?)?;
    d.set_item("f", to_py_arr2(py, res.f, res.n_variants, res.k)?)?;
    d.set_item("log_likelihood", res.log_likelihood)?;
    d.set_item("iterations", res.iterations)?;
    d.set_item("converged", res.converged)?;
    Ok(d)
}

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
    let hp = hap_probs.as_slice()?.to_vec();
    let pos = positions.as_slice()?.to_vec();
    let cm = map_cm.as_slice()?.to_vec();
    let af_vec = af.map(|a| a.as_slice().map(<[f64]>::to_vec)).transpose()?;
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
    let segs = py
        .detach(move || ancibd::ancibd_hap(&hp, &pos, &cm, af_vec.as_deref(), n_samples, opts))
        .map_err(py_err)?;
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
    let gp_vec = gp.as_slice()?.to_vec();
    let pos = positions.as_slice()?.to_vec();
    let cm = map_cm.as_slice()?.to_vec();
    let af_vec = af.map(|a| a.as_slice().map(<[f64]>::to_vec)).transpose()?;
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
    let segs = py
        .detach(move || ancibd::ancibd_gp(&gp_vec, &pos, &cm, af_vec.as_deref(), n_samples, opts))
        .map_err(py_err)?;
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
    let hp = hap_probs.as_slice()?.to_vec();
    let pos = positions.as_slice()?.to_vec();
    let cm = map_cm.as_slice()?.to_vec();
    let af_vec = af.map(|a| a.as_slice().map(<[f64]>::to_vec)).transpose()?;
    let opts = ancibd::AncIbdOptions {
        ibd_in,
        ibd_out,
        ibd_switch,
        error_rate,
        min_af,
        ..ancibd::AncIbdOptions::default()
    };
    let post = py
        .detach(move || {
            ancibd::ancibd_posteriors_hap(&hp, &pos, &cm, af_vec.as_deref(), n_samples, i, j, opts)
        })
        .map_err(py_err)?;
    Ok(post.into_pyarray(py))
}

#[pyfunction]
#[pyo3(name = "pmr_pseudohaploid")]
#[allow(clippy::type_complexity)]
fn py_pmr_pseudohaploid<'py>(
    py: Python<'py>,
    calls: PyReadonlyArray2<'py, i8>,
) -> PyResult<(Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<u64>>)> {
    let s = calls.shape();
    let data = calls.as_slice()?.to_vec();
    let (pmr, cnt) = py
        .detach(move || adna::pmr_pseudohaploid(&data, s[0], s[1]))
        .map_err(py_err)?;
    Ok((pmr.into_pyarray(py), cnt.into_pyarray(py)))
}

#[pyfunction]
#[pyo3(name = "read_relatedness", signature = (n_samples, pmr, n_called, p0_ref=None, min_snps=100))]
fn py_read_relatedness<'py>(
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
        .detach(move || adna::read_relatedness(n_samples, &pv, &cv, p0_ref, min_snps))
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
    let g = dosages.as_slice()?.to_vec();
    let yv = y.as_slice()?.to_vec();
    let (cov, n_cov) = match covars {
        Some(c) => {
            let cs = c.shape();
            if cs[0] != ns {
                return Err(PyValueError::new_err("covars rows must match n_samples"));
            }
            (Some(c.as_slice()?.to_vec()), cs[1])
        }
        None => (None, 0),
    };
    let ws = match weights {
        Some(w) => Some(w.as_slice()?.to_vec()),
        None => None,
    };
    let res = py
        .detach(move || {
            rare::burden_test(
                &g,
                nv,
                ns,
                &yv,
                cov.as_deref(),
                n_cov,
                ws.as_deref(),
                maf_max,
            )
        })
        .map_err(py_err)?;
    set_test_to_dict(py, res)
}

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
    let g = dosages.as_slice()?.to_vec();
    let yv = y.as_slice()?.to_vec();
    let (cov, n_cov) = match covars {
        Some(c) => {
            let cs = c.shape();
            if cs[0] != ns {
                return Err(PyValueError::new_err("covars rows must match n_samples"));
            }
            (Some(c.as_slice()?.to_vec()), cs[1])
        }
        None => (None, 0),
    };
    let ws = match weights {
        Some(w) => Some(w.as_slice()?.to_vec()),
        None => None,
    };
    let res = py
        .detach(move || {
            rare::skat_test(
                &g,
                nv,
                ns,
                &yv,
                cov.as_deref(),
                n_cov,
                ws.as_deref(),
                maf_max,
            )
        })
        .map_err(py_err)?;
    set_test_to_dict(py, res)
}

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
    let pos = positions.as_slice()?.to_vec();
    if pos.len() != nv {
        return Err(PyValueError::new_err(
            "positions length must match dosages rows",
        ));
    }
    let g = dosages.as_slice()?.to_vec();
    let yv = y.as_slice()?.to_vec();
    let (cov, n_cov) = match covars {
        Some(c) => {
            let cs = c.shape();
            if cs[0] != ns {
                return Err(PyValueError::new_err("covars rows must match n_samples"));
            }
            (Some(c.as_slice()?.to_vec()), cs[1])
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
            rare::scan_genes(
                &g,
                &pos,
                ns,
                &contig_owned,
                &feats,
                &yv,
                cov.as_deref(),
                n_cov,
                maf_max,
            )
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
    let g = val_dosages.as_slice()?.to_vec();
    let pos = positions.as_slice()?.to_vec();
    let yv = y_val.as_slice()?.to_vec();
    let bs = betas.as_slice()?.to_vec();
    let ps = p_values.as_slice()?.to_vec();
    let pg = p_grid.unwrap_or_else(|| vec![5e-8, 1e-6, 1e-4, 1e-3, 1e-2, 0.05, 0.1, 0.5, 1.0]);
    let rg = r2_grid.unwrap_or_else(|| vec![0.1, 0.2, 0.5]);
    let res = py
        .detach(move || prs::prs_ct_tune(&g, &pos, n_val, &yv, &bs, &ps, max_dist_bp, &pg, &rg))
        .map_err(py_err)?;
    let out = PyDict::new(py);
    out.set_item("best_p_thresh", res.best_p_thresh)?;
    out.set_item("best_r2_thresh", res.best_r2_thresh)?;
    out.set_item("best_val_r2", res.best_val_r2)?;
    out.set_item("n_snps", res.n_snps)?;
    out.set_item("weights", res.weights)?;
    Ok(out)
}

#[pyfunction]
#[pyo3(name = "prs_ridge_estimate", signature = (dosages, y, lambda_val))]
fn py_prs_ridge_estimate<'py>(
    py: Python<'py>,
    dosages: PyReadonlyArray2<'py, i8>,
    y: PyReadonlyArray1<'py, f64>,
    lambda_val: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let shape = dosages.shape();
    let (nv, ns) = (shape[0], shape[1]);
    let g = dosages.as_slice()?.to_vec();
    let yv = y.as_slice()?.to_vec();
    let res = py
        .detach(move || prs::prs_ridge_estimate(&g, nv, ns, &yv, lambda_val))
        .map_err(py_err)?;
    let out = PyDict::new(py);
    out.set_item("lambda", res.lambda)?;
    out.set_item("intercept", res.intercept)?;
    out.set_item("weights", res.weights.into_pyarray(py))?;
    out.set_item("means", res.means.into_pyarray(py))?;
    out.set_item("train_r2", res.train_r2)?;
    Ok(out)
}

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
    macro_rules! add {
        ($($fn:ident),+ $(,)?) => {
            $(m.add_function(wrap_pyfunction!($fn, m)?)?;)+
        };
    }
    add!(
        py_sfs,
        py_sfs_folded,
        py_joint_sfs_folded,
        py_watterson_theta,
        py_tajima_d,
        py_moving_tajima_d,
        py_observed_heterozygosity,
        py_inbreeding_coefficient,
        py_hwe_exact_test,
        py_weir_cockerham_fst,
        py_rogers_huff_r,
        py_locate_unlinked,
        py_moving_garud_h,
        py_moving_garud_g,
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
        py_roh_mhmm,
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
        py_pmr_pseudohaploid,
        py_read_relatedness,
        py_qp_dstat,
        py_qp_f3,
        py_beta_maf_weights,
        py_acat_combine,
        py_burden_test,
        py_skat_test,
        py_scan_genes,
        py_prs_ct_tune,
        py_prs_ridge_estimate,
        py_read_pgen_dosages,
    );
    Ok(())
}
