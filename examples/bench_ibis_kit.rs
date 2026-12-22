//! Cross-validation JSON emitter and IBIS/KING benchmark runner.
use allel_rs::{
    Result, distance, genotype,
    ibis::{self, IbisOptions},
    ld,
    selection::{self, XpehhOptions},
    sfs,
};
use std::time::Instant;

fn fmt_f64(v: f64) -> String {
    if v.is_finite() {
        format!("{v:.17e}")
    } else {
        "null".into()
    }
}
fn fmt_slice(vs: &[f64]) -> String {
    format!(
        "[{}]",
        vs.iter().map(|&v| fmt_f64(v)).collect::<Vec<_>>().join(",")
    )
}

fn main() -> Result<()> {
    let mode = std::env::args().nth(1).unwrap_or_else(|| "validate".into());
    if mode == "bench" {
        // 100 samples x 20,000 SNPs = 4,950 pairs x 20,000 SNPs = 99M SNP-pair comparisons!
        let mut state = 42_u64;
        let mut draw = |n: usize| -> usize {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 32) as usize % n
        };
        let nv = 20_000usize;
        let ns = 100usize;
        let positions: Vec<u64> = (0..nv).map(|i| (i as u64 + 1) * 2000).collect();
        let mut gn: Vec<i8> = (0..nv * ns).map(|_| (draw(2) + draw(2)) as i8).collect();
        // Plant an IBD1 segment between sample 0 & 1 and twins 2 & 3
        for v in 0..nv {
            if (5000..12000).contains(&v) {
                let s = draw(2) as i8;
                gn[v * ns] = s + draw(2) as i8;
                gn[v * ns + 1] = s + draw(2) as i8;
            }
            gn[v * ns + 3] = gn[v * ns + 2];
        }
        let t0 = Instant::now();
        let segs = ibis::find_ibd(&gn, &positions, ns, IbisOptions::default())?;
        let ibis_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let t1 = Instant::now();
        let phi = distance::king_kinship(&gn, nv, ns)?;
        let king_ms = t1.elapsed().as_secs_f64() * 1000.0;
        println!(
            "IBIS (100 samples x 20k SNPs = 99M SNP-pairs): {ibis_ms:.2} ms ({} segments)",
            segs.len()
        );
        println!(
            "KING kinship (100 samples x 20k SNPs):         {king_ms:.2} ms ({} pairs, twin={:.4})",
            phi.len(),
            phi[2 * ns - 3]
        );
        return Ok(());
    }

    // Deterministic cross-validation fixtures for scripts/validate_kit.py
    let mut state = 0xfeed_face_cafe_beef_u64;
    let mut draw = |n: usize| -> usize {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (state >> 32) as usize % n
    };

    let nv = 24usize;
    let nh = 16usize;
    let h1: Vec<i8> = (0..nv * nh).map(|_| draw(2) as i8).collect();
    let h2: Vec<i8> = (0..nv * nh).map(|_| draw(2) as i8).collect();
    let mut pos = Vec::with_capacity(nv);
    let mut cur = 100u64;
    for _ in 0..nv {
        cur += 400 + draw(1000) as u64;
        pos.push(cur);
    }
    let ihs = selection::ihs(
        &h1,
        nv,
        nh,
        &pos,
        0.05,
        XpehhOptions {
            include_edges: true,
            ..Default::default()
        },
    )?;
    let nsl = selection::nsl(&h1, nv, nh)?;
    let xpnsl = selection::xpnsl(&h1, &h2, nv, nh, nh)?;
    let hd = selection::haplotype_diversity(&h1, nv, nh)?;
    let mhd = selection::moving_haplotype_diversity(&h1, nv, nh, 8, 4)?;
    let std_z = selection::standardize(&nsl);

    let dac1: Vec<u64> = (0..30).map(|_| draw(7) as u64).collect();
    let dac2: Vec<u64> = (0..30).map(|_| draw(7) as u64).collect();
    let ac1: Vec<[u64; 2]> = dac1.iter().map(|&a| [6 - a, a]).collect();
    let ac2: Vec<[u64; 2]> = dac2.iter().map(|&a| [6 - a, a]).collect();
    let (js, jsr, jsc) = sfs::joint_sfs(&dac1, &dac2, Some(6), Some(6))?;
    let (jf, jfr, jfc) = sfs::joint_sfs_folded(&ac1, &ac2, Some(6), Some(6))?;
    let (jfs, _, _) = sfs::joint_sfs_scaled(&dac1, &dac2, Some(6), Some(6))?;
    let (jffs, _, _) = sfs::joint_sfs_folded_scaled(&ac1, &ac2, Some(6), Some(6))?;

    let gv = 10usize;
    let gs = 12usize;
    let g: Vec<i8> = (0..gv * gs * 2).map(|_| draw(2) as i8).collect();
    let fis = genotype::inbreeding_coefficient(&g, gv, gs, 2)?;
    let gn_ld: Vec<i8> = (0..20 * 24).map(|_| draw(3) as i8).collect();
    let unlinked = ld::locate_unlinked(&gn_ld, 20, 24, 6, 3, 0.2)?;

    let to_2d = |v: &[i8], rows: usize, cols: usize| -> String {
        let s: Vec<String> = (0..rows)
            .map(|r| format!("{:?}", &v[r * cols..(r + 1) * cols]))
            .collect();
        format!("[{}]", s.join(","))
    };
    let g_json: String = {
        let s: Vec<String> = (0..gv)
            .map(|r| {
                let inner: Vec<String> = (0..gs)
                    .map(|j| format!("[{},{}]", g[(r * gs + j) * 2], g[(r * gs + j) * 2 + 1]))
                    .collect();
                format!("[{}]", inner.join(","))
            })
            .collect();
        format!("[{}]", s.join(","))
    };
    let ac_json = |v: &[[u64; 2]]| -> String {
        format!(
            "[{}]",
            v.iter()
                .map(|&[a, b]| format!("[{a},{b}]"))
                .collect::<Vec<_>>()
                .join(",")
        )
    };

    println!(
        "{{\"h1\":{},\"h2\":{},\"pos\":{pos:?},\
         \"ihs\":{},\"nsl\":{},\"xpnsl\":{},\"hd\":{},\"mhd\":{},\"std_z\":{},\
         \"dac1\":{dac1:?},\"dac2\":{dac2:?},\"ac1\":{},\"ac2\":{},\
         \"js\":{js:?},\"js_shape\":[{jsr},{jsc}],\"jf\":{jf:?},\"jf_shape\":[{jfr},{jfc}],\
         \"jfs\":{jfs:?},\"jffs\":{jffs:?},\
         \"g\":{g_json},\"fis\":{},\"gn_ld\":{},\"unlinked\":{unlinked:?}}}",
        to_2d(&h1, nv, nh),
        to_2d(&h2, nv, nh),
        fmt_slice(&ihs),
        fmt_slice(&nsl),
        fmt_slice(&xpnsl),
        fmt_f64(hd),
        fmt_slice(&mhd),
        fmt_slice(&std_z),
        ac_json(&ac1),
        ac_json(&ac2),
        fmt_slice(&fis),
        to_2d(&gn_ld, 20, 24),
    );
    Ok(())
}
