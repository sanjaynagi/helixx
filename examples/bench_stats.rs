//! Benchmark all post-0.1 statistics on binary fixtures written by scripts/bench_stats.py.
use helixx::{
    Callable, Counts, Result, diversity, ld,
    pca::{self, Scaler},
    selection::{self, XpehhOptions},
    sfs,
};
use std::{fs, path::Path, time::Instant};

fn read_bytes(dir: &Path, name: &str) -> Result<Vec<u8>> {
    Ok(fs::read(dir.join(name))?)
}
fn read_i8(dir: &Path, name: &str) -> Result<Vec<i8>> {
    Ok(read_bytes(dir, name)?
        .into_iter()
        .map(|b| b as i8)
        .collect())
}
fn read_u64(dir: &Path, name: &str) -> Result<Vec<u64>> {
    let b = read_bytes(dir, name)?;
    Ok(b.as_chunks::<8>()
        .0
        .iter()
        .map(|&c| u64::from_le_bytes(c))
        .collect())
}
fn read_f64(dir: &Path, name: &str) -> Result<Vec<f64>> {
    let b = read_bytes(dir, name)?;
    Ok(b.as_chunks::<8>()
        .0
        .iter()
        .map(|&c| f64::from_le_bytes(c))
        .collect())
}
fn read_ac(dir: &Path, name: &str) -> Result<Vec<Counts>> {
    let raw = read_u64(dir, name)?;
    Ok(raw
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&[r, a]| Counts {
            alleles: [r, a, 0, 0],
            complete: r + a,
            incomplete: 0,
        })
        .collect())
}
fn write_f64(dir: &Path, name: &str, vals: &[f64]) -> Result<()> {
    let mut bytes = Vec::with_capacity(vals.len() * 8);
    for &v in vals {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    fs::write(dir.join(name), bytes)?;
    Ok(())
}

fn bench<T>(reps: usize, mut f: impl FnMut() -> T) -> (T, Vec<u128>) {
    let mut out = f(); // warmup
    let mut times = Vec::with_capacity(reps);
    for _ in 0..reps {
        let t = Instant::now();
        out = std::hint::black_box(f());
        times.push(t.elapsed().as_nanos());
    }
    (out, times)
}

fn median_ms(mut t: Vec<u128>) -> (f64, f64, f64) {
    t.sort_unstable();
    let f = |x: u128| x as f64 / 1e6;
    (f(t[0]), f(t[t.len() / 2]), f(*t.last().unwrap()))
}

fn emit(name: &str, t: Vec<u128>) {
    let (mn, md, mx) = median_ms(t);
    println!("{name} {mn:.4} {md:.4} {mx:.4}");
}

fn main() -> Result<()> {
    let dir_arg = std::env::args().nth(1).ok_or("missing fixture dir")?;
    let dir = Path::new(&dir_arg);
    let mode = std::env::args()
        .nth(2)
        .unwrap_or_else(|| "synthetic".into());

    if mode == "ag3" {
        let nv = 6810usize;
        let nh = 454usize;
        let h = read_i8(dir, "ag3_h.bin")?;
        let ac = read_ac(dir, "ag3_ac.bin")?;
        let xp_h1 = read_i8(dir, "ag3_xp_h1.bin")?;
        let xp_h2 = read_i8(dir, "ag3_xp_h2.bin")?;
        let xp_pos = read_u64(dir, "ag3_xp_pos.bin")?;
        let xp_v = xp_pos.len();
        let nh1 = xp_h1.len() / xp_v;
        let nh2 = xp_h2.len() / xp_v;

        let (mg, t) = bench(9, || {
            selection::windowed_garud_h(&h, nv, nh, 100, 10).unwrap()
        });
        emit("ag3_moving_garud_h", t);
        let mg_flat: Vec<f64> = mg
            .iter()
            .flat_map(|g| [g.h1, g.h12, g.h123, g.h2_h1])
            .collect();
        write_f64(dir, "out_ag3_garud_h.bin", &mg_flat)?;

        let (td, t) = bench(19, || sfs::windowed_tajima_d(&ac, 100, 10, 3).unwrap());
        emit("ag3_moving_tajima_d", t);
        write_f64(dir, "out_ag3_tajima_d.bin", &td)?;

        let (ehh, t) = bench(19, || {
            selection::ehh_decay(&h[..500 * nh], 500, nh, false).unwrap()
        });
        emit("ag3_ehh_decay_500", t);
        write_f64(dir, "out_ag3_ehh.bin", &ehh)?;

        let opts = XpehhOptions {
            include_edges: true,
            ..Default::default()
        };
        let (xp, t) = bench(5, || {
            selection::xpehh(&xp_h1, &xp_h2, nh1, nh2, &xp_pos, opts).unwrap()
        });
        emit("ag3_xpehh", t);
        write_f64(dir, "out_ag3_xpehh.bin", &xp)?;
        return Ok(());
    }

    // Synthetic diploid cohort: 2000 variants x 200 samples (3 subpops: 70, 70, 60)
    let nv = 2000usize;
    let ns = 200usize;
    let g = read_i8(dir, "syn_g.bin")?;
    let gn_ld = read_i8(dir, "syn_gn_ld.bin")?;
    let gn_ld_miss = read_i8(dir, "syn_gn_ld_miss.bin")?;
    let ld_v = gn_ld.len() / ns;
    let gn_pca = read_f64(dir, "syn_gn_pca.bin")?;
    let pos = read_u64(dir, "syn_pos.bin")?;
    let ac1 = read_ac(dir, "syn_ac1.bin")?;
    let ac2 = read_ac(dir, "syn_ac2.bin")?;
    let ac3 = read_ac(dir, "syn_ac3.bin")?;
    let ac_all = read_ac(dir, "syn_ac_all.bin")?;
    let ac2_all: Vec<[u64; 2]> = ac_all
        .iter()
        .map(|c| [c.alleles[0], c.alleles[1]])
        .collect();
    let d_all = read_i8(dir, "syn_gn_all.bin")?;
    let p1: Vec<usize> = (0..70).collect();
    let p2: Vec<usize> = (70..140).collect();
    let p3: Vec<usize> = (140..200).collect();
    let subpops: [&[usize]; 3] = [&p1, &p2, &p3];

    let (sf, t) = bench(29, || sfs::sfs_folded(&ac2_all, Some(ns * 2)).unwrap());
    emit("syn_sfs_folded", t);
    write_f64(
        dir,
        "out_syn_sfs.bin",
        &sf.iter().map(|&x| x as f64).collect::<Vec<_>>(),
    )?;

    let (wt, t) = bench(29, || {
        sfs::watterson_theta(&pos, &ac_all, 1, *pos.last().unwrap(), Callable::All).unwrap()
    });
    emit("syn_watterson_theta", t);
    write_f64(dir, "out_syn_wt.bin", &[wt])?;

    let (td, t) = bench(19, || sfs::windowed_tajima_d(&ac_all, 100, 10, 3).unwrap());
    emit("syn_moving_tajima_d", t);
    write_f64(dir, "out_syn_td.bin", &td)?;

    let (ho, t) = bench(19, || {
        diversity::observed_heterozygosity(&g, nv, ns, 2).unwrap()
    });
    emit("syn_observed_het", t);
    write_f64(dir, "out_syn_ho.bin", &ho)?;

    let (wc, t) = bench(9, || {
        diversity::weir_cockerham_fst(&g, nv, ns, &subpops, 1).unwrap()
    });
    emit("syn_weir_cockerham_fst", t);
    let wc_flat: Vec<f64> = wc.a.iter().flatten().copied().collect();
    write_f64(dir, "out_syn_wc_a.bin", &wc_flat)?;

    let (pb, t) = bench(19, || {
        selection::pbs(&ac1, &ac2, &ac3, 50, 10, true).unwrap()
    });
    emit("syn_pbs", t);
    write_f64(dir, "out_syn_pbs.bin", &pb)?;

    let (gg, t) = bench(9, || {
        selection::windowed_garud_g(&d_all, nv, ns, 100, 20).unwrap()
    });
    emit("syn_moving_garud_g", t);
    let gg_flat: Vec<f64> = gg
        .iter()
        .flat_map(|x| [x.g1, x.g12, x.g123, x.g2_g1])
        .collect();
    write_f64(dir, "out_syn_garud_g.bin", &gg_flat)?;

    let (ldr, t) = bench(9, || ld::rogers_huff_r(&gn_ld, ld_v, ns).unwrap());
    emit("syn_rogers_huff_r", t);
    write_f64(dir, "out_syn_ld_r.bin", &ldr)?;

    let (ldm, t) = bench(9, || ld::rogers_huff_r(&gn_ld_miss, ld_v, ns).unwrap());
    emit("syn_rogers_huff_r_miss", t);
    write_f64(dir, "out_syn_ld_miss.bin", &ldm)?;

    let (pr, t) = bench(5, || {
        pca::pca(&gn_pca, nv, ns, 10, Scaler::Patterson { ploidy: 2.0 }).unwrap()
    });
    emit("syn_pca_exact", t);
    write_f64(dir, "out_syn_pca_evr.bin", &pr.explained_variance_ratio)?;

    let (rpr, t) = bench(5, || {
        pca::randomized_pca(
            &gn_pca,
            nv,
            ns,
            10,
            3,
            42,
            Scaler::Patterson { ploidy: 2.0 },
        )
        .unwrap()
    });
    emit("syn_pca_randomized", t);
    write_f64(dir, "out_syn_rpca_evr.bin", &rpr.explained_variance_ratio)?;

    Ok(())
}
