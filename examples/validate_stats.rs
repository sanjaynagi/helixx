//! Emits JSON results of all post-0.1 statistics for scripts/validate_stats.py.
use helixx::{
    Callable, Counts, Result, diversity, ld,
    pca::{self, Scaler},
    selection::{self, XpehhOptions},
    sfs,
};

fn fmt_f64(v: f64) -> String {
    if v.is_finite() {
        format!("{v:.17e}")
    } else {
        "null".into()
    }
}
fn fmt_f64_slice(vs: &[f64]) -> String {
    let inner: Vec<String> = vs.iter().map(|&v| fmt_f64(v)).collect();
    format!("[{}]", inner.join(","))
}
fn fmt_f64_2d(vs: &[Vec<f64>]) -> String {
    let inner: Vec<String> = vs.iter().map(|r| fmt_f64_slice(r)).collect();
    format!("[{}]", inner.join(","))
}

fn main() -> Result<()> {
    let mut state = 0x1234_5678_9abc_def0_u64;
    let mut draw = |n: usize| -> usize {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (state >> 32) as usize % n
    };

    // 1. SFS / Watterson / Tajima
    let n_sites = 30usize;
    let n_chrom = 16usize;
    let mut pos = Vec::with_capacity(n_sites);
    let mut cur = 5u64;
    let mut ac4 = Vec::with_capacity(n_sites);
    let mut ac2 = Vec::with_capacity(n_sites);
    let mut dac = Vec::with_capacity(n_sites);
    for _ in 0..n_sites {
        cur += 1 + draw(15) as u64;
        pos.push(cur);
        let a = draw(n_chrom + 1) as u64;
        let r = n_chrom as u64 - a;
        dac.push(a);
        ac2.push([r, a]);
        ac4.push(Counts {
            alleles: [r, a, 0, 0],
            complete: 0,
            incomplete: 0,
        });
    }
    let stop = cur + 10;
    let sfs_u = sfs::sfs(&dac, Some(n_chrom))?;
    let sfs_f = sfs::sfs_folded(&ac2, Some(n_chrom))?;
    let sfs_s = sfs::sfs_scaled(&dac, Some(n_chrom))?;
    let sfs_fs = sfs::sfs_folded_scaled(&ac2, Some(n_chrom))?;
    let wt = sfs::watterson_theta(&pos, &ac4, 1, stop, Callable::All)?;
    let td = sfs::tajima_d(&ac4, 3);
    let mtd = sfs::windowed_tajima_d(&ac4, 10, 5, 3)?;

    // 2. Observed heterozygosity & Weir-Cockerham FST (3 pops, diploid, triallelic)
    let nv = 12usize;
    let ns = 15usize;
    let mut g = vec![0i8; nv * ns * 2];
    for v in 0..nv {
        for s in 0..ns {
            if draw(12) == 0 {
                g[(v * ns + s) * 2] = -1;
                g[(v * ns + s) * 2 + 1] = -1;
            } else {
                g[(v * ns + s) * 2] = draw(3) as i8;
                g[(v * ns + s) * 2 + 1] = draw(3) as i8;
            }
        }
    }
    let ho = diversity::observed_heterozygosity(&g, nv, ns, 2)?;
    let subpops: [&[usize]; 3] = [&[0, 1, 2, 3, 4], &[5, 6, 7, 8, 9], &[10, 11, 12, 13, 14]];
    let wc = diversity::weir_cockerham_fst(&g, nv, ns, &subpops, 2)?;

    // 3. LD
    let ld_v = 12usize;
    let ld_s = 20usize;
    let mut gn_ld = vec![0i8; ld_v * ld_s];
    for x in &mut gn_ld {
        let r = draw(10);
        *x = if r == 0 { -1 } else { draw(3) as i8 };
    }
    let ld_r = ld::rogers_huff_r(&gn_ld, ld_v, ld_s)?;
    let ld_between = ld::rogers_huff_r_between(&gn_ld[..6 * ld_s], &gn_ld[6 * ld_s..], 6, 6, ld_s)?;

    // 4. Garud H, Garud G, PBS, EHH, XP-EHH
    let hv = 24usize;
    let hh = 16usize;
    let h: Vec<i8> = (0..hv * hh).map(|_| draw(2) as i8).collect();
    let gh = selection::garud_h(&h, hv, hh)?;
    let mgh = selection::windowed_garud_h(&h, hv, hh, 8, 4)?;
    let dg: Vec<i8> = (0..10 * 14).map(|_| draw(3) as i8).collect();
    let gg = selection::garud_g(&dg, 10, 14)?;

    let mk_ac = |s: &mut dyn FnMut(usize) -> usize, len: usize| -> Vec<Counts> {
        (0..len)
            .map(|_| {
                let a = s(11) as u64;
                Counts {
                    alleles: [10 - a, a, 0, 0],
                    complete: 0,
                    incomplete: 0,
                }
            })
            .collect()
    };
    let pbs_ac1 = mk_ac(&mut draw, 18);
    let pbs_ac2 = mk_ac(&mut draw, 18);
    let pbs_ac3 = mk_ac(&mut draw, 18);
    let pbs_norm = selection::pbs(&pbs_ac1, &pbs_ac2, &pbs_ac3, 6, 3, true)?;
    let pbs_raw = selection::pbs(&pbs_ac1, &pbs_ac2, &pbs_ac3, 6, 3, false)?;

    let ehh = selection::ehh_decay(&h[..12 * hh], 12, hh, false)?;

    let xpv = 20usize;
    let xph = 12usize;
    let xp_h1: Vec<i8> = (0..xpv * xph).map(|_| draw(2) as i8).collect();
    let xp_h2: Vec<i8> = (0..xpv * xph).map(|_| draw(2) as i8).collect();
    let mut xp_pos = Vec::with_capacity(xpv);
    let mut xp_cur = 100u64;
    for _ in 0..xpv {
        xp_cur += 500 + draw(1500) as u64;
        xp_pos.push(xp_cur);
    }
    let xp = selection::xpehh(
        &xp_h1,
        &xp_h2,
        xph,
        xph,
        &xp_pos,
        XpehhOptions {
            include_edges: true,
            ..Default::default()
        },
    )?;

    // 5. PCA (polymorphic variants only)
    let pv = 25usize;
    let ps = 14usize;
    let mut gn_pca = Vec::with_capacity(pv * ps);
    for _ in 0..pv {
        let mut row: Vec<f64> = (0..ps).map(|_| draw(3) as f64).collect();
        if row.iter().all(|&x| x == row[0]) {
            row[0] = (row[0] + 1.0) % 3.0;
        }
        gn_pca.extend(row);
    }
    let pca_res = pca::pca(&gn_pca, pv, ps, 4, Scaler::Patterson { ploidy: 2.0 })?;

    // Emit JSON
    let ac4_json: Vec<String> = ac4
        .iter()
        .map(|c| {
            format!(
                "[{},{},{},{}]",
                c.alleles[0], c.alleles[1], c.alleles[2], c.alleles[3]
            )
        })
        .collect();
    let ac2_json: Vec<String> = ac2.iter().map(|c| format!("[{},{}]", c[0], c[1])).collect();
    let g_json: Vec<String> = (0..nv)
        .map(|v| {
            let s: Vec<String> = (0..ns)
                .map(|j| format!("[{},{}]", g[(v * ns + j) * 2], g[(v * ns + j) * 2 + 1]))
                .collect();
            format!("[{}]", s.join(","))
        })
        .collect();
    let ld_json: Vec<String> = (0..ld_v)
        .map(|v| format!("{:?}", &gn_ld[v * ld_s..(v + 1) * ld_s]))
        .collect();
    let h_json: Vec<String> = (0..hv)
        .map(|v| format!("{:?}", &h[v * hh..(v + 1) * hh]))
        .collect();
    let dg_json: Vec<String> = (0..10)
        .map(|v| format!("{:?}", &dg[v * 14..(v + 1) * 14]))
        .collect();
    let mgh_json: Vec<String> = mgh
        .iter()
        .map(|x| fmt_f64_slice(&[x.h1, x.h12, x.h123, x.h2_h1]))
        .collect();
    let pbs_json = |v: &[Counts]| -> String {
        let inner: Vec<String> = v
            .iter()
            .map(|c| format!("[{},{}]", c.alleles[0], c.alleles[1]))
            .collect();
        format!("[{}]", inner.join(","))
    };
    let xp_h_json = |m: &[i8]| -> String {
        let inner: Vec<String> = (0..xpv)
            .map(|v| format!("{:?}", &m[v * xph..(v + 1) * xph]))
            .collect();
        format!("[{}]", inner.join(","))
    };
    let pca_in_json: Vec<String> = (0..pv)
        .map(|v| fmt_f64_slice(&gn_pca[v * ps..(v + 1) * ps]))
        .collect();
    let pca_coords_json: Vec<String> = (0..ps)
        .map(|s| fmt_f64_slice(&pca_res.coords[s * 4..(s + 1) * 4]))
        .collect();

    println!(
        "{{\"sfs_n\":{n_chrom},\"dac\":{dac:?},\"ac2\":[{}],\"ac4\":[{}],\"pos\":{pos:?},\"stop\":{stop},\
         \"sfs\":{sfs_u:?},\"sfs_folded\":{sfs_f:?},\"sfs_scaled\":{},\"sfs_folded_scaled\":{},\
         \"watterson_theta\":{},\"tajima_d\":{},\"windowed_tajima_d\":{},\
         \"g\":[{}],\"subpops\":[[0,1,2,3,4],[5,6,7,8,9],[10,11,12,13,14]],\"max_allele\":2,\
         \"ho\":{},\"wc_a\":{},\"wc_b\":{},\"wc_c\":{},\
         \"gn_ld\":[{}],\"ld_r\":{},\"ld_between\":{},\
         \"h\":[{}],\"garud_h\":{},\"windowed_garud_h\":[{}],\
         \"garud_g_in\":[{}],\"garud_g\":{},\
         \"pbs_ac1\":{},\"pbs_ac2\":{},\"pbs_ac3\":{},\"pbs_norm\":{},\"pbs_raw\":{},\
         \"ehh\":{},\
         \"xp_h1\":{},\"xp_h2\":{},\"xp_pos\":{xp_pos:?},\"xpehh\":{},\
         \"gn_pca\":[{}],\"pca_coords\":[{}],\"pca_evr\":{}}}",
        ac2_json.join(","),
        ac4_json.join(","),
        fmt_f64_slice(&sfs_s),
        fmt_f64_slice(&sfs_fs),
        fmt_f64(wt),
        fmt_f64(td),
        fmt_f64_slice(&mtd),
        g_json.join(","),
        fmt_f64_slice(&ho),
        fmt_f64_2d(&wc.a),
        fmt_f64_2d(&wc.b),
        fmt_f64_2d(&wc.c),
        ld_json.join(","),
        fmt_f64_slice(&ld_r),
        fmt_f64_slice(&ld_between),
        h_json.join(","),
        fmt_f64_slice(&[gh.h1, gh.h12, gh.h123, gh.h2_h1]),
        mgh_json.join(","),
        dg_json.join(","),
        fmt_f64_slice(&[gg.g1, gg.g12, gg.g123, gg.g2_g1]),
        pbs_json(&pbs_ac1),
        pbs_json(&pbs_ac2),
        pbs_json(&pbs_ac3),
        fmt_f64_slice(&pbs_norm),
        fmt_f64_slice(&pbs_raw),
        fmt_f64_slice(&ehh),
        xp_h_json(&xp_h1),
        xp_h_json(&xp_h2),
        fmt_f64_slice(&xp),
        pca_in_json.join(","),
        pca_coords_json.join(","),
        fmt_f64_slice(&pca_res.explained_variance_ratio),
    );
    Ok(())
}
