//! Validation and benchmark runner for distance and admixture modules.
use helixx::{
    Counts, Result, admixture,
    distance::{self, Metric},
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
fn read_ac(dir: &Path, name: &str) -> Result<Vec<Counts>> {
    let b = read_bytes(dir, name)?;
    Ok(b.as_chunks::<8>()
        .0
        .iter()
        .map(|&c| u64::from_le_bytes(c))
        .collect::<Vec<_>>()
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
    let mut out = f();
    let mut times = Vec::with_capacity(reps);
    for _ in 0..reps {
        let t = Instant::now();
        out = std::hint::black_box(f());
        times.push(t.elapsed().as_nanos());
    }
    (out, times)
}
fn emit(name: &str, mut t: Vec<u128>) {
    t.sort_unstable();
    let f = |x: u128| x as f64 / 1e6;
    println!(
        "{name} {:.4} {:.4} {:.4}",
        f(t[0]),
        f(t[t.len() / 2]),
        f(*t.last().unwrap())
    );
}

fn main() -> Result<()> {
    let dir_arg = std::env::args().nth(1).ok_or("missing fixture dir")?;
    let dir = Path::new(&dir_arg);

    let gn = read_i8(dir, "gn.bin")?;
    let aca = read_ac(dir, "aca.bin")?;
    let acb = read_ac(dir, "acb.bin")?;
    let acc = read_ac(dir, "acc.bin")?;
    let acd = read_ac(dir, "acd.bin")?;
    let nv = aca.len();
    let ns = gn.len() / nv;

    let (cb, t) = bench(9, || {
        distance::pairwise_distance(&gn, nv, ns, Metric::Cityblock).unwrap()
    });
    emit("pdist_cityblock", t);
    write_f64(dir, "out_cb.bin", &cb)?;

    let (euc, t) = bench(9, || {
        distance::pairwise_distance(&gn, nv, ns, Metric::Euclidean).unwrap()
    });
    emit("pdist_euclidean", t);
    write_f64(dir, "out_euc.bin", &euc)?;

    let (ham, t) = bench(9, || {
        distance::pairwise_distance(&gn, nv, ns, Metric::Hamming).unwrap()
    });
    emit("pdist_hamming", t);
    write_f64(dir, "out_ham.bin", &ham)?;

    let (f2, t) = bench(19, || admixture::patterson_f2(&aca, &acb).unwrap());
    emit("patterson_f2", t);
    write_f64(dir, "out_f2.bin", &f2)?;

    let (af3, t) = bench(19, || {
        admixture::average_patterson_f3(&acc, &aca, &acb, 200, true).unwrap()
    });
    emit("average_patterson_f3", t);
    write_f64(
        dir,
        "out_f3.bin",
        &[af3.estimate, af3.standard_error, af3.z_score],
    )?;

    let (ad, t) = bench(19, || {
        admixture::average_patterson_d(&aca, &acb, &acc, &acd, 200).unwrap()
    });
    emit("average_patterson_d", t);
    write_f64(
        dir,
        "out_d.bin",
        &[ad.estimate, ad.standard_error, ad.z_score],
    )?;

    let (mf3, t) = bench(19, || {
        admixture::windowed_patterson_f3(&acc, &aca, &acb, 200, 50, true).unwrap()
    });
    emit("windowed_patterson_f3", t);
    write_f64(dir, "out_mf3.bin", &mf3)?;

    let (md, t) = bench(19, || {
        admixture::windowed_patterson_d(&aca, &acb, &acc, &acd, 200, 50).unwrap()
    });
    emit("windowed_patterson_d", t);
    write_f64(dir, "out_md.bin", &md)?;

    let (r4, t) = bench(19, || {
        admixture::f4_ratio(&aca, &acb, &acc, &acd, &acc).unwrap()
    });
    emit("f4_ratio", t);
    write_f64(dir, "out_f4r.bin", &[r4])?;

    Ok(())
}
