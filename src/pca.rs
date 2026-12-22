//! Principal components analysis (Patterson 2006 / Standard / Centered),
//! implemented in pure safe Rust with exact Gram Jacobi and randomized SVD.
use crate::{Result, dot_f64, symmetric_gram};

/// Scaling strategy matching `scikit-allel.pca`.
#[derive(Clone, Copy, Debug)]
pub enum Scaler {
    /// Center by mean and divide by `sqrt(p * (1 - p))`, where `p = mean / ploidy`.
    Patterson { ploidy: f64 },
    /// Center by mean and divide by population standard deviation.
    Standard,
    /// Center by mean only.
    Center,
}

impl Default for Scaler {
    fn default() -> Self {
        Self::Patterson { ploidy: 2.0 }
    }
}

/// Fitted PCA model and sample coordinates.
#[derive(Debug, Clone)]
pub struct PcaResult {
    /// Row-major `(n_samples, n_components)` sample coordinates.
    pub coords: Vec<f64>,
    /// Row-major `(n_components, n_features)` principal component loadings.
    pub components: Vec<f64>,
    pub singular_values: Vec<f64>,
    pub explained_variance: Vec<f64>,
    pub explained_variance_ratio: Vec<f64>,
    pub n_samples: usize,
    pub n_features: usize,
    pub n_components: usize,
    pub mean: Vec<f64>,
    pub std: Vec<f64>,
}

impl PcaResult {
    /// Project additional `(n_features, n_samples)` genotype dosages into this PC space.
    pub fn transform(&self, gn: &[f64], n_features: usize, n_samples: usize) -> Result<Vec<f64>> {
        if n_features != self.n_features || gn.len() != n_features * n_samples {
            return Err("invalid dosage matrix shape for PCA transform".into());
        }
        let mut coords = vec![0.0f64; n_samples * self.n_components];
        for f in 0..n_features {
            let m = self.mean[f];
            let inv_s = 1.0 / self.std[f];
            let row = &gn[f * n_samples..(f + 1) * n_samples];
            for s in 0..n_samples {
                let x = (row[s] - m) * inv_s;
                for c in 0..self.n_components {
                    coords[s * self.n_components + c] += x * self.components[c * n_features + f];
                }
            }
        }
        Ok(coords)
    }
}

/// Center and scale `(n_variants, n_samples)` into sample-major `X` of shape `(n_samples, n_variants)`.
fn scale_matrix(
    gn: &[f64],
    n_variants: usize,
    n_samples: usize,
    scaler: Scaler,
) -> Result<(Vec<f64>, Vec<f64>, Vec<f64>)> {
    let expected = n_variants
        .checked_mul(n_samples)
        .ok_or("genotype matrix shape overflow")?;
    if gn.len() != expected || n_variants == 0 || n_samples == 0 {
        return Err("invalid genotype matrix shape".into());
    }
    let mut x = vec![0.0f64; n_samples * n_variants];
    let mut mean = Vec::with_capacity(n_variants);
    let mut std_out = Vec::with_capacity(n_variants);
    let inv_n = 1.0 / (n_samples as f64);

    let stats_res: Vec<Result<(f64, f64)>> = (0..n_variants)
        .map(|v| {
            let row = &gn[v * n_samples..(v + 1) * n_samples];
            let mut sum = 0.0f64;
            for &val in row {
                if !val.is_finite() {
                    return Err("PCA input contains non-finite value".into());
                }
                sum += val;
            }
            let m = sum * inv_n;
            let s = match scaler {
                Scaler::Patterson { ploidy } => {
                    if !ploidy.is_finite() || ploidy <= 0.0 {
                        return Err("ploidy must be finite and positive".into());
                    }
                    let p = m / ploidy;
                    let var = p * (1.0 - p);
                    if var <= 0.0 {
                        return Err(
                            "monomorphic variant cannot be scaled with Patterson scaler".into()
                        );
                    }
                    var.sqrt()
                }
                Scaler::Standard => {
                    let var = row.iter().map(|&val| (val - m) * (val - m)).sum::<f64>() * inv_n;
                    if var <= 0.0 {
                        return Err(
                            "zero-variance variant cannot be scaled with Standard scaler".into(),
                        );
                    }
                    var.sqrt()
                }
                Scaler::Center => 1.0,
            };
            Ok((m, s))
        })
        .collect();
    for res in stats_res {
        let (m, s) = res?;
        mean.push(m);
        std_out.push(s);
    }
    let inv_std: Vec<f64> = std_out.iter().map(|&s| 1.0 / s).collect();

    // Parallel sample-strip blocked transpose into sample-major `(n_samples, n_variants)`.
    const S_STRIP: usize = 16;
    let fill_strip = |s0: usize, slice: &mut [f64]| {
        let slen = slice.len() / n_variants;
        let mut v0 = 0usize;
        while v0 < n_variants {
            let v1 = (v0 + 64).min(n_variants);
            for v in v0..v1 {
                let m = mean[v];
                let inv_s = inv_std[v];
                let row = &gn[v * n_samples + s0..v * n_samples + s0 + slen];
                for (k, &val) in row.iter().enumerate() {
                    slice[k * n_variants + v] = (val - m) * inv_s;
                }
            }
            v0 = v1;
        }
    };
    #[cfg(feature = "parallel")]
    if n_samples >= 32 {
        use rayon::prelude::*;
        x.par_chunks_mut(S_STRIP * n_variants)
            .enumerate()
            .for_each(|(si, slice)| fill_strip(si * S_STRIP, slice));
    } else {
        for (si, slice) in x.chunks_mut(S_STRIP * n_variants).enumerate() {
            fill_strip(si * S_STRIP, slice);
        }
    }
    #[cfg(not(feature = "parallel"))]
    for (si, slice) in x.chunks_mut(S_STRIP * n_variants).enumerate() {
        fill_strip(si * S_STRIP, slice);
    }
    Ok((x, mean, std_out))
}

/// Householder tridiagonalization (`tred2`) followed by implicit QL with Wilkinson shifts
/// (`tqli`) for a real symmetric matrix `a` of shape `(m, m)`.
/// Returns `(eigenvalues_desc, eigenvectors_cols)` where column `k` is stored at
/// `vecs[r * m + k]`.
pub(crate) fn sym_eigen(mut z: Vec<f64>, m: usize) -> (Vec<f64>, Vec<f64>) {
    if m == 0 {
        return (Vec::new(), Vec::new());
    }
    if m == 1 {
        return (vec![z[0].max(0.0)], vec![1.0]);
    }
    let mut d = vec![0.0f64; m];
    let mut e = vec![0.0f64; m];

    // Householder reduction to tridiagonal form (tred2).
    for i in (1..m).rev() {
        let l = i - 1;
        let mut h = 0.0f64;
        let mut scale = 0.0f64;
        if l > 0 {
            for k in 0..=l {
                scale += z[i * m + k].abs();
            }
            if scale == 0.0 {
                e[i] = z[i * m + l];
            } else {
                let inv_scale = 1.0 / scale;
                for k in 0..=l {
                    z[i * m + k] *= inv_scale;
                    h += z[i * m + k] * z[i * m + k];
                }
                let f = z[i * m + l];
                let g = if f >= 0.0 { -h.sqrt() } else { h.sqrt() };
                e[i] = scale * g;
                h -= f * g;
                z[i * m + l] = f - g;
                let mut f_acc = 0.0f64;
                for j in 0..=l {
                    z[j * m + i] = z[i * m + j] / h;
                    let mut g_acc = 0.0f64;
                    for k in 0..=j {
                        g_acc += z[j * m + k] * z[i * m + k];
                    }
                    for k in (j + 1)..=l {
                        g_acc += z[k * m + j] * z[i * m + k];
                    }
                    e[j] = g_acc / h;
                    f_acc += e[j] * z[i * m + j];
                }
                let hh = f_acc / (h + h);
                for j in 0..=l {
                    let f_j = z[i * m + j];
                    let g_j = e[j] - hh * f_j;
                    e[j] = g_j;
                    for k in 0..=j {
                        z[j * m + k] -= f_j * e[k] + g_j * z[i * m + k];
                    }
                }
            }
        } else {
            e[i] = z[i * m + l];
        }
        d[i] = h;
    }
    d[0] = 0.0;
    e[0] = 0.0;
    for i in 0..m {
        if d[i] != 0.0 {
            for j in 0..i {
                let mut g = 0.0f64;
                for k in 0..i {
                    g += z[i * m + k] * z[k * m + j];
                }
                for k in 0..i {
                    z[k * m + j] -= g * z[k * m + i];
                }
            }
        }
        d[i] = z[i * m + i];
        z[i * m + i] = 1.0;
        for j in 0..i {
            z[j * m + i] = 0.0;
            z[i * m + j] = 0.0;
        }
    }

    // Shift e so e[i] holds the off-diagonal (i, i+1).
    for i in 1..m {
        e[i - 1] = e[i];
    }
    e[m - 1] = 0.0;

    // Transpose eigenvector matrix so each Givens rotation updates two contiguous rows
    // (sequential SIMD vector ops instead of stride-m column accesses).
    let mut zt = vec![0.0f64; m * m];
    for r in 0..m {
        for c in 0..m {
            zt[c * m + r] = z[r * m + c];
        }
    }

    // Implicit QL iteration with Wilkinson shifts (tqli).
    for l in 0..m {
        let mut iter = 0usize;
        loop {
            let mut mm = l;
            while mm < m - 1 {
                let dd = d[mm].abs() + d[mm + 1].abs();
                if e[mm].abs() <= f64::EPSILON * dd {
                    break;
                }
                mm += 1;
            }
            if mm == l {
                break;
            }
            iter += 1;
            if iter > 60 {
                break;
            }
            let mut g = (d[l + 1] - d[l]) / (2.0 * e[l]);
            let mut r = g.hypot(1.0);
            g = d[mm] - d[l] + e[l] / (g + r.copysign(g));
            let mut s = 1.0f64;
            let mut c = 1.0f64;
            let mut p = 0.0f64;
            let mut i_hit = false;
            for i in (l..mm).rev() {
                let f = s * e[i];
                let b = c * e[i];
                r = f.hypot(g);
                e[i + 1] = r;
                if r == 0.0 {
                    d[i + 1] -= p;
                    e[mm] = 0.0;
                    i_hit = true;
                    break;
                }
                s = f / r;
                c = g / r;
                g = d[i + 1] - p;
                r = (d[i] - g) * s + 2.0 * c * b;
                p = s * r;
                d[i + 1] = g + p;
                g = c * r - b;
                let (left, right) = zt.split_at_mut((i + 1) * m);
                let col_i = &mut left[i * m..(i + 1) * m];
                let col_i1 = &mut right[..m];
                for (a, b) in col_i.iter_mut().zip(col_i1.iter_mut()) {
                    let av = *a;
                    let bv = *b;
                    *b = s * av + c * bv;
                    *a = c * av - s * bv;
                }
            }
            if !i_hit {
                d[l] -= p;
                e[l] = g;
                e[mm] = 0.0;
            }
        }
    }

    let mut order: Vec<usize> = (0..m).collect();
    order.sort_by(|&i, &j| d[j].total_cmp(&d[i]));
    let evals: Vec<f64> = order.iter().map(|&i| d[i].max(0.0)).collect();
    let mut evecs = vec![0.0f64; m * m];
    for (new_c, &old_c) in order.iter().enumerate() {
        let src = &zt[old_c * m..(old_c + 1) * m];
        for (r, &val) in src.iter().enumerate() {
            evecs[r * m + new_c] = val;
        }
    }
    (evals, evecs)
}

/// Orthonormalize columns of row-major `(rows, cols)` matrix in place via modified Gram-Schmidt
/// with one re-orthogonalization pass.
fn orthonormalize_columns(q: &mut [f64], rows: usize, cols: usize) {
    for c in 0..cols {
        for _pass in 0..2 {
            for prev in 0..c {
                let mut dot = 0.0f64;
                for r in 0..rows {
                    dot += q[r * cols + prev] * q[r * cols + c];
                }
                for r in 0..rows {
                    q[r * cols + c] -= dot * q[r * cols + prev];
                }
            }
        }
        let norm = (0..rows)
            .map(|r| {
                let val = q[r * cols + c];
                val * val
            })
            .sum::<f64>()
            .sqrt();
        if norm > 0.0 {
            let inv = 1.0 / norm;
            for r in 0..rows {
                q[r * cols + c] *= inv;
            }
        }
    }
}

/// Exact PCA via symmetric Gram eigendecomposition (falls back to randomized SVD when
/// `min(n_samples, n_variants) > 512`).
///
/// `gn` has shape `(n_variants, n_samples)` in row-major order.
pub fn pca(
    gn: &[f64],
    n_variants: usize,
    n_samples: usize,
    n_components: usize,
    scaler: Scaler,
) -> Result<PcaResult> {
    let max_k = n_variants.min(n_samples);
    if n_components == 0 || n_components > max_k {
        return Err("n_components must be in 1..=min(n_variants, n_samples)".into());
    }
    if max_k > 512 {
        return randomized_pca(gn, n_variants, n_samples, n_components, 3, 42, scaler);
    }
    let (x, mean, std) = scale_matrix(gn, n_variants, n_samples, scaler)?;

    let (coords, components, singular_values, total_var) = if n_samples <= n_variants {
        // Gram G = X X^T (n_samples x n_samples) via shared 4x4 dual-lane kernel.
        let g = symmetric_gram(&x, n_samples, n_variants, 1.0);
        let (evals, u_full) = sym_eigen(g, n_samples);
        let total_var: f64 = evals.iter().sum::<f64>() / (n_samples as f64);
        let mut singular_values = Vec::with_capacity(n_components);
        let mut coords = vec![0.0f64; n_samples * n_components];
        let mut components = vec![0.0f64; n_components * n_variants];
        for c in 0..n_components {
            let s = evals[c].sqrt();
            singular_values.push(s);
            for i in 0..n_samples {
                coords[i * n_components + c] = u_full[i * n_samples + c] * s;
            }
            if s > 0.0 {
                let inv_s = 1.0 / s;
                let comp = &mut components[c * n_variants..(c + 1) * n_variants];
                for i in 0..n_samples {
                    let w = u_full[i * n_samples + c] * inv_s;
                    let xi = &x[i * n_variants..(i + 1) * n_variants];
                    for f in 0..n_variants {
                        comp[f] += w * xi[f];
                    }
                }
            }
        }
        (coords, components, singular_values, total_var)
    } else {
        // Gram G = X^T X (n_variants x n_variants) via shared symmetric_gram.
        let mut xt = vec![0.0f64; n_variants * n_samples];
        for s in 0..n_samples {
            let xs = &x[s * n_variants..(s + 1) * n_variants];
            for f in 0..n_variants {
                xt[f * n_samples + s] = xs[f];
            }
        }
        let g = symmetric_gram(&xt, n_variants, n_samples, 1.0);
        let (evals, v_full) = sym_eigen(g, n_variants);
        let total_var: f64 = evals.iter().sum::<f64>() / (n_samples as f64);
        let mut singular_values = Vec::with_capacity(n_components);
        let mut coords = vec![0.0f64; n_samples * n_components];
        let mut components = vec![0.0f64; n_components * n_variants];
        for c in 0..n_components {
            let s = evals[c].sqrt();
            singular_values.push(s);
            let comp = &mut components[c * n_variants..(c + 1) * n_variants];
            for f in 0..n_variants {
                comp[f] = v_full[f * n_variants + c];
            }
            for i in 0..n_samples {
                let xi = &x[i * n_variants..(i + 1) * n_variants];
                let dot: f64 = xi.iter().zip(comp.iter()).map(|(&a, &b)| a * b).sum();
                coords[i * n_components + c] = dot;
            }
        }
        (coords, components, singular_values, total_var)
    };

    let explained_variance: Vec<f64> = singular_values
        .iter()
        .map(|&s| (s * s) / (n_samples as f64))
        .collect();
    let explained_variance_ratio: Vec<f64> = explained_variance
        .iter()
        .map(|&ev| if total_var > 0.0 { ev / total_var } else { 0.0 })
        .collect();

    Ok(PcaResult {
        coords,
        components,
        singular_values,
        explained_variance,
        explained_variance_ratio,
        n_samples,
        n_features: n_variants,
        n_components,
        mean,
        std,
    })
}

/// Randomized PCA via Halko-Martinsson-Tropp subspace iteration with deterministic seeding.
pub fn randomized_pca(
    gn: &[f64],
    n_variants: usize,
    n_samples: usize,
    n_components: usize,
    iterated_power: usize,
    seed: u64,
    scaler: Scaler,
) -> Result<PcaResult> {
    let max_k = n_variants.min(n_samples);
    if n_components == 0 || n_components > max_k {
        return Err("n_components must be in 1..=min(n_variants, n_samples)".into());
    }
    let (x, mean, std) = scale_matrix(gn, n_variants, n_samples, scaler)?;
    let l = (n_components + 10).min(max_k);

    // Total Frobenius norm squared equals sum of all explained variances * n_samples.
    let total_frob_sq: f64 = x.iter().map(|&v| v * v).sum();
    let total_var = total_frob_sq / (n_samples as f64);

    // Deterministic Box-Muller standard normals for Omega (n_variants x l).
    let mut state = seed.wrapping_add(0x9e3779b97f4a7c15);
    let mut next_u = || -> f64 {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let u = ((state >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
        u.max(1e-12)
    };
    let mut omega = vec![0.0f64; n_variants * l];
    let mut idx = 0usize;
    while idx < omega.len() {
        let u1 = next_u();
        let u2 = next_u();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = 2.0 * std::f64::consts::PI * u2;
        omega[idx] = r * theta.cos();
        if idx + 1 < omega.len() {
            omega[idx + 1] = r * theta.sin();
        }
        idx += 2;
    }

    // Helper: Q = X * Z (n_samples x l)
    let mul_x_z = |q: &mut [f64], z: &[f64]| {
        #[cfg(feature = "parallel")]
        {
            use rayon::prelude::*;
            q.par_chunks_mut(l).enumerate().for_each(|(s, qs)| {
                qs.fill(0.0);
                let xs = &x[s * n_variants..(s + 1) * n_variants];
                for v in 0..n_variants {
                    let xv = xs[v];
                    let zv = &z[v * l..(v + 1) * l];
                    for c in 0..l {
                        qs[c] += xv * zv[c];
                    }
                }
            });
        }
        #[cfg(not(feature = "parallel"))]
        {
            q.fill(0.0);
            for s in 0..n_samples {
                let xs = &x[s * n_variants..(s + 1) * n_variants];
                let qs = &mut q[s * l..(s + 1) * l];
                for v in 0..n_variants {
                    let xv = xs[v];
                    let zv = &z[v * l..(v + 1) * l];
                    for c in 0..l {
                        qs[c] += xv * zv[c];
                    }
                }
            }
        }
    };

    // Helper: Z = X^T * Q (n_variants x l)
    let mul_xt_q = |z: &mut [f64], q: &[f64]| {
        #[cfg(feature = "parallel")]
        {
            use rayon::prelude::*;
            const V_TILE: usize = 256;
            z.par_chunks_mut(V_TILE * l)
                .enumerate()
                .for_each(|(ti, zblk)| {
                    zblk.fill(0.0);
                    let v0 = ti * V_TILE;
                    let vlen = zblk.len() / l;
                    for s in 0..n_samples {
                        let xs = &x[s * n_variants + v0..s * n_variants + v0 + vlen];
                        let qs = &q[s * l..(s + 1) * l];
                        for (lv, &xv) in xs.iter().enumerate() {
                            let zv = &mut zblk[lv * l..(lv + 1) * l];
                            for c in 0..l {
                                zv[c] += xv * qs[c];
                            }
                        }
                    }
                });
        }
        #[cfg(not(feature = "parallel"))]
        {
            z.fill(0.0);
            for s in 0..n_samples {
                let xs = &x[s * n_variants..(s + 1) * n_variants];
                let qs = &q[s * l..(s + 1) * l];
                for v in 0..n_variants {
                    let xv = xs[v];
                    let zv = &mut z[v * l..(v + 1) * l];
                    for c in 0..l {
                        zv[c] += xv * qs[c];
                    }
                }
            }
        }
    };

    // Q = X * Omega (n_samples x l)
    let mut q = vec![0.0f64; n_samples * l];
    mul_x_z(&mut q, &omega);
    orthonormalize_columns(&mut q, n_samples, l);

    // Power iterations: Z = X^T Q, Q = X Z
    let mut z = vec![0.0f64; n_variants * l];
    for _ in 0..iterated_power {
        mul_xt_q(&mut z, &q);
        orthonormalize_columns(&mut z, n_variants, l);
        mul_x_z(&mut q, &z);
        orthonormalize_columns(&mut q, n_samples, l);
    }

    // B = Q^T X (l x n_variants)
    let mut b = vec![0.0f64; l * n_variants];
    for s in 0..n_samples {
        let xs = &x[s * n_variants..(s + 1) * n_variants];
        let qs = &q[s * l..(s + 1) * l];
        for c in 0..l {
            let qc = qs[c];
            let bc = &mut b[c * n_variants..(c + 1) * n_variants];
            for v in 0..n_variants {
                bc[v] += qc * xs[v];
            }
        }
    }

    // Small Gram matrix G = B B^T (l x l)
    let mut g = vec![0.0f64; l * l];
    for i in 0..l {
        let bi = &b[i * n_variants..(i + 1) * n_variants];
        for j in i..l {
            let bj = &b[j * n_variants..(j + 1) * n_variants];
            let dot = dot_f64(bi, bj);
            g[i * l + j] = dot;
            g[j * l + i] = dot;
        }
    }
    let (evals, u_hat) = sym_eigen(g, l);

    let mut singular_values = Vec::with_capacity(n_components);
    let mut coords = vec![0.0f64; n_samples * n_components];
    let mut components = vec![0.0f64; n_components * n_variants];
    for c in 0..n_components {
        let s = evals[c].sqrt();
        singular_values.push(s);
        // coords[:, c] = (Q * u_hat[:, c]) * s
        for i in 0..n_samples {
            let mut sum = 0.0f64;
            for j in 0..l {
                sum += q[i * l + j] * u_hat[j * l + c];
            }
            coords[i * n_components + c] = sum * s;
        }
        // components[c, :] = (u_hat[:, c]^T * B) / s
        if s > 0.0 {
            let inv_s = 1.0 / s;
            let comp = &mut components[c * n_variants..(c + 1) * n_variants];
            for j in 0..l {
                let w = u_hat[j * l + c] * inv_s;
                let bj = &b[j * n_variants..(j + 1) * n_variants];
                for v in 0..n_variants {
                    comp[v] += w * bj[v];
                }
            }
        }
    }

    let explained_variance: Vec<f64> = singular_values
        .iter()
        .map(|&s| (s * s) / (n_samples as f64))
        .collect();
    let explained_variance_ratio: Vec<f64> = explained_variance
        .iter()
        .map(|&ev| if total_var > 0.0 { ev / total_var } else { 0.0 })
        .collect();

    Ok(PcaResult {
        coords,
        components,
        singular_values,
        explained_variance,
        explained_variance_ratio,
        n_samples,
        n_features: n_variants,
        n_components,
        mean,
        std,
    })
}
