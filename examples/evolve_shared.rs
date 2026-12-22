//! OpenEvolve Round 2: mutate Round 1 winners for `symmetric_gram`, `bit_split_once`,
//! and `DiploidBitboards::pack` under strict output-invariance checks.
use std::time::Instant;

fn xorshift(state: &mut u64) -> u64 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    x
}

fn median_ms(mut f: impl FnMut()) -> f64 {
    for _ in 0..2 {
        f();
    }
    let mut times = Vec::with_capacity(11);
    for _ in 0..11 {
        let t0 = Instant::now();
        f();
        times.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    times.sort_by(f64::total_cmp);
    times[times.len() / 2]
}

// ---------- Target 1: symmetric_gram Round 2 ----------

fn gram_ref(w: &[f64], n_rows: usize, n_cols: usize, scale: f64) -> Vec<f64> {
    let mut out = vec![0.0f64; n_rows * n_rows];
    for i in 0..n_rows {
        let ri = &w[i * n_cols..(i + 1) * n_cols];
        for j in i..n_rows {
            let rj = &w[j * n_cols..(j + 1) * n_cols];
            let s: f64 = ri.iter().zip(rj).map(|(x, y)| x * y).sum::<f64>() * scale;
            out[i * n_rows + j] = s;
            out[j * n_rows + i] = s;
        }
    }
    out
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn kernel_4x4_vec2(
    r0: &[f64],
    r1: &[f64],
    r2: &[f64],
    r3: &[f64],
    c0: &[f64],
    c1: &[f64],
    c2: &[f64],
    c3: &[f64],
) -> [[f64; 4]; 4] {
    let (r0c, r0t) = r0.as_chunks::<2>();
    let (r1c, r1t) = r1.as_chunks::<2>();
    let (r2c, r2t) = r2.as_chunks::<2>();
    let (r3c, r3t) = r3.as_chunks::<2>();
    let (c0c, c0t) = c0.as_chunks::<2>();
    let (c1c, c1t) = c1.as_chunks::<2>();
    let (c2c, c2t) = c2.as_chunks::<2>();
    let (c3c, c3t) = c3.as_chunks::<2>();
    let mut v = [[[0.0f64; 2]; 4]; 4];
    for k in 0..r0c.len() {
        let (x0, x1, x2, x3) = (r0c[k], r1c[k], r2c[k], r3c[k]);
        let (y0, y1, y2, y3) = (c0c[k], c1c[k], c2c[k], c3c[k]);
        for lane in 0..2 {
            v[0][0][lane] += x0[lane] * y0[lane];
            v[0][1][lane] += x0[lane] * y1[lane];
            v[0][2][lane] += x0[lane] * y2[lane];
            v[0][3][lane] += x0[lane] * y3[lane];
            v[1][0][lane] += x1[lane] * y0[lane];
            v[1][1][lane] += x1[lane] * y1[lane];
            v[1][2][lane] += x1[lane] * y2[lane];
            v[1][3][lane] += x1[lane] * y3[lane];
            v[2][0][lane] += x2[lane] * y0[lane];
            v[2][1][lane] += x2[lane] * y1[lane];
            v[2][2][lane] += x2[lane] * y2[lane];
            v[2][3][lane] += x2[lane] * y3[lane];
            v[3][0][lane] += x3[lane] * y0[lane];
            v[3][1][lane] += x3[lane] * y1[lane];
            v[3][2][lane] += x3[lane] * y2[lane];
            v[3][3][lane] += x3[lane] * y3[lane];
        }
    }
    let mut acc = [[0.0f64; 4]; 4];
    for r in 0..4 {
        for c in 0..4 {
            acc[r][c] = v[r][c][0] + v[r][c][1];
        }
    }
    if !r0t.is_empty() {
        let xs = [r0t[0], r1t[0], r2t[0], r3t[0]];
        let ys = [c0t[0], c1t[0], c2t[0], c3t[0]];
        for r in 0..4 {
            for c in 0..4 {
                acc[r][c] += xs[r] * ys[c];
            }
        }
    }
    acc
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn kernel_4x4_vec2_kb<const KB: usize>(
    r0: &[f64],
    r1: &[f64],
    r2: &[f64],
    r3: &[f64],
    c0: &[f64],
    c1: &[f64],
    c2: &[f64],
    c3: &[f64],
) -> [[f64; 4]; 4] {
    let n = r0.len();
    let mut v = [[[0.0f64; 2]; 4]; 4];
    let mut kb = 0usize;
    while kb + KB <= n {
        let (x0s, x1s, x2s, x3s) = (
            r0[kb..kb + KB].as_chunks::<2>().0,
            r1[kb..kb + KB].as_chunks::<2>().0,
            r2[kb..kb + KB].as_chunks::<2>().0,
            r3[kb..kb + KB].as_chunks::<2>().0,
        );
        let (y0s, y1s, y2s, y3s) = (
            c0[kb..kb + KB].as_chunks::<2>().0,
            c1[kb..kb + KB].as_chunks::<2>().0,
            c2[kb..kb + KB].as_chunks::<2>().0,
            c3[kb..kb + KB].as_chunks::<2>().0,
        );
        for k in 0..x0s.len() {
            let (x0, x1, x2, x3) = (x0s[k], x1s[k], x2s[k], x3s[k]);
            let (y0, y1, y2, y3) = (y0s[k], y1s[k], y2s[k], y3s[k]);
            for lane in 0..2 {
                v[0][0][lane] += x0[lane] * y0[lane];
                v[0][1][lane] += x0[lane] * y1[lane];
                v[0][2][lane] += x0[lane] * y2[lane];
                v[0][3][lane] += x0[lane] * y3[lane];
                v[1][0][lane] += x1[lane] * y0[lane];
                v[1][1][lane] += x1[lane] * y1[lane];
                v[1][2][lane] += x1[lane] * y2[lane];
                v[1][3][lane] += x1[lane] * y3[lane];
                v[2][0][lane] += x2[lane] * y0[lane];
                v[2][1][lane] += x2[lane] * y1[lane];
                v[2][2][lane] += x2[lane] * y2[lane];
                v[2][3][lane] += x2[lane] * y3[lane];
                v[3][0][lane] += x3[lane] * y0[lane];
                v[3][1][lane] += x3[lane] * y1[lane];
                v[3][2][lane] += x3[lane] * y2[lane];
                v[3][3][lane] += x3[lane] * y3[lane];
            }
        }
        kb += KB;
    }
    let mut acc = [[0.0f64; 4]; 4];
    for r in 0..4 {
        for c in 0..4 {
            acc[r][c] = v[r][c][0] + v[r][c][1];
        }
    }
    for k in kb..n {
        let xs = [r0[k], r1[k], r2[k], r3[k]];
        let ys = [c0[k], c1[k], c2[k], c3[k]];
        for r in 0..4 {
            for c in 0..4 {
                acc[r][c] += xs[r] * ys[c];
            }
        }
    }
    acc
}

fn gram_driver<const MODE: usize>(w: &[f64], n_rows: usize, n_cols: usize, scale: f64) -> Vec<f64> {
    let mut out = vec![0.0f64; n_rows * n_rows];
    let compute_block = |i0: usize, block_len: usize, out_rows: &mut [f64]| {
        if block_len == 4 {
            let r0 = &w[i0 * n_cols..(i0 + 1) * n_cols];
            let r1 = &w[(i0 + 1) * n_cols..(i0 + 2) * n_cols];
            let r2 = &w[(i0 + 2) * n_cols..(i0 + 3) * n_cols];
            let r3 = &w[(i0 + 3) * n_cols..(i0 + 4) * n_cols];
            let mut j = i0;
            while j + 3 < n_rows {
                let c0 = &w[j * n_cols..(j + 1) * n_cols];
                let c1 = &w[(j + 1) * n_cols..(j + 2) * n_cols];
                let c2 = &w[(j + 2) * n_cols..(j + 3) * n_cols];
                let c3 = &w[(j + 3) * n_cols..(j + 4) * n_cols];
                let acc = match MODE {
                    0 => kernel_4x4_vec2(r0, r1, r2, r3, c0, c1, c2, c3),
                    1 => kernel_4x4_vec2_kb::<256>(r0, r1, r2, r3, c0, c1, c2, c3),
                    2 => kernel_4x4_vec2_kb::<512>(r0, r1, r2, r3, c0, c1, c2, c3),
                    _ => unreachable!(),
                };
                for r in 0..4 {
                    for c in 0..4 {
                        if j + c >= i0 + r {
                            out_rows[r * n_rows + j + c] = acc[r][c] * scale;
                        }
                    }
                }
                j += 4;
            }
            while j < n_rows {
                let rj = &w[j * n_cols..(j + 1) * n_cols];
                for r in 0..4 {
                    if j >= i0 + r {
                        let ri = &w[(i0 + r) * n_cols..(i0 + r + 1) * n_cols];
                        out_rows[r * n_rows + j] =
                            ri.iter().zip(rj).map(|(x, y)| x * y).sum::<f64>() * scale;
                    }
                }
                j += 1;
            }
        } else {
            for r in 0..block_len {
                let i = i0 + r;
                let ri = &w[i * n_cols..(i + 1) * n_cols];
                for j in i..n_rows {
                    let rj = &w[j * n_cols..(j + 1) * n_cols];
                    out_rows[r * n_rows + j] =
                        ri.iter().zip(rj).map(|(x, y)| x * y).sum::<f64>() * scale;
                }
            }
        }
    };
    #[cfg(feature = "vcz")]
    {
        use rayon::prelude::*;
        out.par_chunks_mut(4 * n_rows)
            .enumerate()
            .for_each(|(blk, slice)| {
                let i0 = blk * 4;
                compute_block(i0, (n_rows - i0).min(4), slice);
            });
    }
    for i in 0..n_rows {
        for j in (i + 1)..n_rows {
            out[j * n_rows + i] = out[i * n_rows + j];
        }
    }
    out
}

/// Candidate: 4x4 vec2 with flat upper-triangle work-stealing via `AtomicUsize` / `rayon::scope`?
/// Simpler & 100% safe: `vec![0.0; n_rows * n_rows]` + fold into row slices using `par_iter` over
/// balanced row indices `0..n_blk` paired `(b, n_blk - 1 - b)`!
fn gram_4x4_vec2_balanced(w: &[f64], n_rows: usize, n_cols: usize, scale: f64) -> Vec<f64> {
    let mut out = vec![0.0f64; n_rows * n_rows];
    let n_blk = n_rows.div_ceil(4);
    let pairs: Vec<(usize, usize)> = (0..n_blk.div_ceil(2)).map(|b| (b, n_blk - 1 - b)).collect();
    #[cfg(feature = "vcz")]
    {
        use rayon::prelude::*;
        let eval_row_blk = |bi: usize| -> Vec<f64> {
            let i0 = bi * 4;
            let block_len = (n_rows - i0).min(4);
            let mut buf = vec![0.0f64; block_len * n_rows];
            if block_len == 4 {
                let r0 = &w[i0 * n_cols..(i0 + 1) * n_cols];
                let r1 = &w[(i0 + 1) * n_cols..(i0 + 2) * n_cols];
                let r2 = &w[(i0 + 2) * n_cols..(i0 + 3) * n_cols];
                let r3 = &w[(i0 + 3) * n_cols..(i0 + 4) * n_cols];
                let mut j = i0;
                while j + 3 < n_rows {
                    let c0 = &w[j * n_cols..(j + 1) * n_cols];
                    let c1 = &w[(j + 1) * n_cols..(j + 2) * n_cols];
                    let c2 = &w[(j + 2) * n_cols..(j + 3) * n_cols];
                    let c3 = &w[(j + 3) * n_cols..(j + 4) * n_cols];
                    let acc = kernel_4x4_vec2(r0, r1, r2, r3, c0, c1, c2, c3);
                    for r in 0..4 {
                        for c in 0..4 {
                            if j + c >= i0 + r {
                                buf[r * n_rows + j + c] = acc[r][c] * scale;
                            }
                        }
                    }
                    j += 4;
                }
                while j < n_rows {
                    let rj = &w[j * n_cols..(j + 1) * n_cols];
                    for r in 0..4 {
                        if j >= i0 + r {
                            let ri = &w[(i0 + r) * n_cols..(i0 + r + 1) * n_cols];
                            buf[r * n_rows + j] =
                                ri.iter().zip(rj).map(|(x, y)| x * y).sum::<f64>() * scale;
                        }
                    }
                    j += 1;
                }
            } else {
                for r in 0..block_len {
                    let i = i0 + r;
                    let ri = &w[i * n_cols..(i + 1) * n_cols];
                    for j in i..n_rows {
                        let rj = &w[j * n_cols..(j + 1) * n_cols];
                        buf[r * n_rows + j] =
                            ri.iter().zip(rj).map(|(x, y)| x * y).sum::<f64>() * scale;
                    }
                }
            }
            buf
        };
        type RowBlock = (usize, Vec<f64>);
        let done: Vec<(RowBlock, Option<RowBlock>)> = pairs
            .into_par_iter()
            .map(|(a, b)| {
                let ra = eval_row_blk(a);
                let rb = (a != b).then(|| (b, eval_row_blk(b)));
                ((a, ra), rb)
            })
            .collect();
        for ((a, ra), rb) in done {
            let i0 = a * 4;
            out[i0 * n_rows..i0 * n_rows + ra.len()].copy_from_slice(&ra);
            if let Some((b, rb)) = rb {
                let i0 = b * 4;
                out[i0 * n_rows..i0 * n_rows + rb.len()].copy_from_slice(&rb);
            }
        }
    }
    for i in 0..n_rows {
        for j in (i + 1)..n_rows {
            out[j * n_rows + i] = out[i * n_rows + j];
        }
    }
    out
}

/// Candidate: 4x4 vec2 with `rayon::par_iter` over **column strips** inside a single shared row-block?
/// No — try **8x2 vec2** (still 16 vector accumulators = 32 f64!) with `par_chunks_mut(8 * n_rows)`!
fn gram_4x2_vec2_par(w: &[f64], n_rows: usize, n_cols: usize, scale: f64) -> Vec<f64> {
    let mut out = vec![0.0f64; n_rows * n_rows];
    #[cfg(feature = "vcz")]
    {
        use rayon::prelude::*;
        out.par_chunks_mut(4 * n_rows)
            .enumerate()
            .for_each(|(blk, out_rows)| {
                let i0 = blk * 4;
                let block_len = (n_rows - i0).min(4);
                if block_len == 4 {
                    let r0 = &w[i0 * n_cols..(i0 + 1) * n_cols];
                    let r1 = &w[(i0 + 1) * n_cols..(i0 + 2) * n_cols];
                    let r2 = &w[(i0 + 2) * n_cols..(i0 + 3) * n_cols];
                    let r3 = &w[(i0 + 3) * n_cols..(i0 + 4) * n_cols];
                    let (r0c, r0t) = r0.as_chunks::<2>();
                    let (r1c, r1t) = r1.as_chunks::<2>();
                    let (r2c, r2t) = r2.as_chunks::<2>();
                    let (r3c, r3t) = r3.as_chunks::<2>();
                    let mut j = i0;
                    while j + 1 < n_rows {
                        let c0 = &w[j * n_cols..(j + 1) * n_cols];
                        let c1 = &w[(j + 1) * n_cols..(j + 2) * n_cols];
                        let (c0c, c0t) = c0.as_chunks::<2>();
                        let (c1c, c1t) = c1.as_chunks::<2>();
                        let mut v = [[[0.0f64; 2]; 2]; 4];
                        for k in 0..r0c.len() {
                            let (x0, x1, x2, x3) = (r0c[k], r1c[k], r2c[k], r3c[k]);
                            let (y0, y1) = (c0c[k], c1c[k]);
                            for lane in 0..2 {
                                v[0][0][lane] += x0[lane] * y0[lane];
                                v[0][1][lane] += x0[lane] * y1[lane];
                                v[1][0][lane] += x1[lane] * y0[lane];
                                v[1][1][lane] += x1[lane] * y1[lane];
                                v[2][0][lane] += x2[lane] * y0[lane];
                                v[2][1][lane] += x2[lane] * y1[lane];
                                v[3][0][lane] += x3[lane] * y0[lane];
                                v[3][1][lane] += x3[lane] * y1[lane];
                            }
                        }
                        for r in 0..4 {
                            for c in 0..2 {
                                if j + c >= i0 + r {
                                    let mut s = v[r][c][0] + v[r][c][1];
                                    if !r0t.is_empty() {
                                        let xs = [r0t[0], r1t[0], r2t[0], r3t[0]];
                                        let ys = [c0t[0], c1t[0]];
                                        s += xs[r] * ys[c];
                                    }
                                    out_rows[r * n_rows + j + c] = s * scale;
                                }
                            }
                        }
                        j += 2;
                    }
                    if j < n_rows {
                        let rj = &w[j * n_cols..(j + 1) * n_cols];
                        for r in 0..4 {
                            if j >= i0 + r {
                                let ri = &w[(i0 + r) * n_cols..(i0 + r + 1) * n_cols];
                                out_rows[r * n_rows + j] =
                                    ri.iter().zip(rj).map(|(x, y)| x * y).sum::<f64>() * scale;
                            }
                        }
                    }
                } else {
                    for r in 0..block_len {
                        let i = i0 + r;
                        let ri = &w[i * n_cols..(i + 1) * n_cols];
                        for j in i..n_rows {
                            let rj = &w[j * n_cols..(j + 1) * n_cols];
                            out_rows[r * n_rows + j] =
                                ri.iter().zip(rj).map(|(x, y)| x * y).sum::<f64>() * scale;
                        }
                    }
                }
            });
    }
    for i in 0..n_rows {
        for j in (i + 1)..n_rows {
            out[j * n_rows + i] = out[i * n_rows + j];
        }
    }
    out
}

/// Candidate: `4x4` with `as_chunks::<4>()` (unrolled 2x per NEON pair = 32 accumulators? Let's test!).
fn gram_4x4_f32_noop_check(_: &[f64]) {}

// ---------- Target 3: DiploidBitboards::pack Round 2 ----------

fn pack_ref(dosages: &[i8], n_variants: usize, n_samples: usize) -> Vec<[u64; 3]> {
    let n_blocks = n_variants.div_ceil(64);
    let mut blocks = vec![[0u64; 3]; n_samples * n_blocks];
    for v in 0..n_variants {
        let b = v / 64;
        let bit = 1u64 << (v % 64);
        let row = &dosages[v * n_samples..(v + 1) * n_samples];
        for (s, &g) in row.iter().enumerate() {
            let gu = g as u8;
            if gu <= 2 {
                blocks[s * n_blocks + b][gu as usize] |= bit;
            }
        }
    }
    blocks
}

fn pack_strip_branchless<const S_STRIP: usize>(
    dosages: &[i8],
    n_variants: usize,
    n_samples: usize,
) -> Vec<[u64; 3]> {
    let n_blocks = n_variants.div_ceil(64);
    let mut blocks = vec![[0u64; 3]; n_samples * n_blocks];
    #[cfg(feature = "vcz")]
    {
        use rayon::prelude::*;
        blocks
            .par_chunks_mut(S_STRIP * n_blocks)
            .enumerate()
            .for_each(|(strip_idx, slice)| {
                let s0 = strip_idx * S_STRIP;
                let slen = (n_samples - s0).min(S_STRIP);
                let mut acc = [[0u64; 4]; S_STRIP];
                for b in 0..n_blocks {
                    let v0 = b * 64;
                    let v1 = (v0 + 64).min(n_variants);
                    for slot in &mut acc[..slen] {
                        *slot = [0; 4];
                    }
                    let mut invalid = 0u8;
                    for v in v0..v1 {
                        let bit = 1u64 << (v - v0);
                        let row = &dosages[v * n_samples + s0..v * n_samples + s0 + slen];
                        for (k, &g) in row.iter().enumerate() {
                            let gu = g as u8;
                            invalid |= gu.wrapping_add(1) & 0xfc;
                            acc[k][(gu & 3) as usize] |= bit;
                        }
                    }
                    assert_eq!(invalid, 0);
                    for k in 0..slen {
                        let a = acc[k];
                        slice[k * n_blocks + b] = [a[0], a[1], a[2]];
                    }
                }
            });
    }
    blocks
}

fn pack_strip_branched<const S_STRIP: usize>(
    dosages: &[i8],
    n_variants: usize,
    n_samples: usize,
) -> Vec<[u64; 3]> {
    let n_blocks = n_variants.div_ceil(64);
    let mut blocks = vec![[0u64; 3]; n_samples * n_blocks];
    #[cfg(feature = "vcz")]
    {
        use rayon::prelude::*;
        blocks
            .par_chunks_mut(S_STRIP * n_blocks)
            .enumerate()
            .for_each(|(strip_idx, slice)| {
                let s0 = strip_idx * S_STRIP;
                let slen = (n_samples - s0).min(S_STRIP);
                let mut acc = [[0u64; 3]; S_STRIP];
                for b in 0..n_blocks {
                    let v0 = b * 64;
                    let v1 = (v0 + 64).min(n_variants);
                    for slot in &mut acc[..slen] {
                        *slot = [0; 3];
                    }
                    for v in v0..v1 {
                        let bit = 1u64 << (v - v0);
                        let row = &dosages[v * n_samples + s0..v * n_samples + s0 + slen];
                        for (k, &g) in row.iter().enumerate() {
                            let gu = g as u8;
                            if gu <= 2 {
                                acc[k][gu as usize] |= bit;
                            }
                        }
                    }
                    for k in 0..slen {
                        slice[k * n_blocks + b] = acc[k];
                    }
                }
            });
    }
    blocks
}

fn max_abs_diff(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f64, f64::max)
}

fn main() {
    let _ = gram_4x4_f32_noop_check;
    let mut rng = 0xdead_beef_cafe_babeu64;

    println!("=== Round 2 Target 1: symmetric_gram ===");
    for &(n_rows, n_cols) in &[(200, 5000), (500, 2000), (120, 5000)] {
        let mut w = vec![0.0f64; n_rows * n_cols];
        for x in &mut w {
            *x = ((xorshift(&mut rng) >> 11) as f64) / ((1u64 << 53) as f64) - 0.5;
        }
        let scale = 1.0 / (n_cols as f64);
        let r = gram_ref(&w, n_rows, n_cols, scale);
        for (name, f) in [
            (
                "4x4 vec2 inplace",
                gram_driver::<0> as fn(&[f64], usize, usize, f64) -> Vec<f64>,
            ),
            ("4x4 vec2 kb=256", gram_driver::<1>),
            ("4x4 vec2 kb=512", gram_driver::<2>),
            ("4x4 vec2 balanced", gram_4x4_vec2_balanced),
            ("4x2 vec2 inplace", gram_4x2_vec2_par),
        ] {
            let got = f(&w, n_rows, n_cols, scale);
            let err = max_abs_diff(&r, &got);
            assert!(err < 1e-12, "{name} err={err}");
            let ms = median_ms(|| {
                std::hint::black_box(f(&w, n_rows, n_cols, scale));
            });
            println!("  {n_rows}x{n_cols} {name:18}: {ms:.3} ms (err={err:.2e})");
        }
    }

    println!("\n=== Round 2 Target 3: DiploidBitboards::pack ===");
    for &(n_var, n_samp) in &[(20_000, 100), (20_000, 500)] {
        let mut dos = vec![0i8; n_var * n_samp];
        for d in &mut dos {
            let r = (xorshift(&mut rng) % 100) as u8;
            *d = if r < 2 {
                -1
            } else if r < 47 {
                0
            } else if r < 82 {
                1
            } else {
                2
            };
        }
        let rb = pack_ref(&dos, n_var, n_samp);
        for (name, f) in [
            (
                "strip=16 branch",
                pack_strip_branched::<16> as fn(&[i8], usize, usize) -> Vec<[u64; 3]>,
            ),
            ("strip=32 branch", pack_strip_branched::<32>),
            ("strip=64 branch", pack_strip_branched::<64>),
            ("strip=16 bl", pack_strip_branchless::<16>),
            ("strip=32 bl", pack_strip_branchless::<32>),
            ("strip=64 bl", pack_strip_branchless::<64>),
        ] {
            let got = f(&dos, n_var, n_samp);
            assert_eq!(rb, got, "{name} mismatch");
            let ms = median_ms(|| {
                std::hint::black_box(f(&dos, n_var, n_samp));
            });
            println!("  {n_var}x{n_samp} {name:16}: {ms:.3} ms");
        }
    }
}
