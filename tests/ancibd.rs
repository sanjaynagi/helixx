use helixx::ancibd::{AncIbdOptions, ancibd_gp, ancibd_hap, ancibd_posteriors_hap};

fn mat_mul_5(a: &[[f64; 5]; 5], b: &[[f64; 5]; 5]) -> [[f64; 5]; 5] {
    let mut out = [[0.0f64; 5]; 5];
    for i in 0..5 {
        for j in 0..5 {
            for k in 0..5 {
                out[i][j] += a[i][k] * b[k][j];
            }
        }
    }
    out
}

/// Independent dense Taylor-series matrix exponential `exp(Q * r)` for validation.
fn dense_expm_q(r: f64, ibd_in: f64, ibd_out: f64, sw: f64) -> [[f64; 5]; 5] {
    let q = [
        [
            -ibd_in,
            ibd_in / 4.0,
            ibd_in / 4.0,
            ibd_in / 4.0,
            ibd_in / 4.0,
        ],
        [ibd_out, -(ibd_out + 2.0 * sw), sw, sw, 0.0],
        [ibd_out, sw, -(ibd_out + 2.0 * sw), 0.0, sw],
        [ibd_out, sw, 0.0, -(ibd_out + 2.0 * sw), sw],
        [ibd_out, 0.0, sw, sw, -(ibd_out + 2.0 * sw)],
    ];
    let mut qr = [[0.0f64; 5]; 5];
    for i in 0..5 {
        for j in 0..5 {
            qr[i][j] = q[i][j] * r;
        }
    }
    let mut res = [[0.0f64; 5]; 5];
    let mut term = [[0.0f64; 5]; 5];
    for i in 0..5 {
        res[i][i] = 1.0;
        term[i][i] = 1.0;
    }
    for k in 1..40 {
        term = mat_mul_5(&term, &qr);
        let inv = 1.0 / k as f64;
        for i in 0..5 {
            for j in 0..5 {
                term[i][j] *= inv;
                res[i][j] += term[i][j];
            }
        }
    }
    res
}

#[test]
fn ancibd_recovers_ibd_with_phase_switches_errors_and_missing() {
    // Verify independent dense exp(Q*r) rows sum to 1 (sanity on model generator).
    let t_ref = dense_expm_q(0.01, 1.0, 10.0, 10.0);
    for row in &t_ref {
        assert!((row.iter().sum::<f64>() - 1.0).abs() < 1e-13);
    }

    let nv = 1_200usize;
    let ns = 4usize; // sample 0 & 1 share 15 cM IBD (snps 300..900) with phase switch at 600
    let mut seed = 0xabcdef01_23456789u64;
    let mut next = || -> f64 {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((seed >> 11) as f64) / ((1u64 << 53) as f64)
    };
    let positions: Vec<u64> = (0..nv).map(|l| (l as u64 + 1) * 20_000).collect();
    let map_cm: Vec<f64> = (0..nv).map(|l| l as f64 * 0.025).collect(); // 0..30 cM
    let af: Vec<f64> = (0..nv).map(|_| 0.1 + 0.8 * next()).collect();

    let mut hp = vec![0.0f64; nv * 2 * ns];
    for l in 0..nv {
        let p = af[l];
        let row = &mut hp[l * 2 * ns..(l + 1) * 2 * ns];
        for slot in row.iter_mut() {
            *slot = if next() < p { 1.0 } else { 0.0 };
        }
        // Plant IBD between sample 0 and sample 1 across markers 300..900 (7.5..22.5 cM = 15 cM).
        if (300..600).contains(&l) {
            row[2] = row[0]; // 1a == 2a
        } else if (600..900).contains(&l) {
            row[3] = row[1]; // phase switch on both -> 1b == 2b
        }
        // Inject 15% missingness & 1% genotyping error on pair (0,1).
        for slot in row.iter_mut().take(4) {
            let u = next();
            if u < 0.15 {
                *slot = f64::NAN;
            } else if u < 0.16 {
                *slot = 1.0 - *slot;
            }
        }
    }

    let opts = AncIbdOptions {
        error_rate: 0.01,
        min_cm: 8.0,
        min_snps: 200,
        post_thresh: 0.90,
        ..AncIbdOptions::default()
    };
    let post = ancibd_posteriors_hap(&hp, &positions, &map_cm, Some(&af), ns, 0, 1, opts).unwrap();
    assert!(post[500] > 0.99, "mid-IBD posterior was {}", post[500]);
    assert!(post[100] < 0.1, "non-IBD posterior was {}", post[100]);

    let segs = ancibd_hap(&hp, &positions, &map_cm, Some(&af), ns, opts).unwrap();
    let hit = segs
        .iter()
        .find(|s| s.sample_a == 0 && s.sample_b == 1)
        .expect("expected planted IBD segment between 0 and 1");
    assert!(
        hit.start_cm >= 6.0 && hit.start_cm <= 8.5,
        "start_cm={}",
        hit.start_cm
    );
    assert!(
        hit.end_cm >= 21.5 && hit.end_cm <= 24.0,
        "end_cm={}",
        hit.end_cm
    );
    assert!(hit.length_cm >= 13.0, "length_cm={}", hit.length_cm);
    // Ensure unrelated pairs produce no false positives.
    assert_eq!(
        segs.len(),
        1,
        "unexpected false positive segments: {segs:?}"
    );

    // Verify unphased GP mode also detects the exact same planted IBD segment!
    let mut gp = vec![0.0f64; nv * 3 * ns];
    for l in 0..nv {
        for s in 0..ns {
            let h0 = hp[l * 2 * ns + 2 * s];
            let h1 = hp[l * 2 * ns + 2 * s + 1];
            let dst = &mut gp[l * 3 * ns + 3 * s..l * 3 * ns + 3 * s + 3];
            if h0.is_nan() || h1.is_nan() {
                dst.copy_from_slice(&[0.0, 0.0, 0.0]); // missing
            } else {
                let dos = (h0 + h1) as usize;
                dst[dos] = 1.0;
            }
        }
    }
    let gp_segs = ancibd_gp(&gp, &positions, &map_cm, Some(&af), ns, opts).unwrap();
    let gp_hit = gp_segs
        .iter()
        .find(|s| s.sample_a == 0 && s.sample_b == 1)
        .expect("expected GP ancIBD segment between 0 and 1");
    assert!(
        gp_hit.length_cm >= 12.0,
        "gp length_cm={}",
        gp_hit.length_cm
    );
}
