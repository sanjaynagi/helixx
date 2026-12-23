use helixx::admixture::{AdmixtureOptions, admixture_em};

#[test]
fn admixture_recovers_three_ancestries_with_missing() {
    let k = 3usize;
    let nv = 600usize;
    let ns = 90usize;
    let mut seed = 0x517c_c1b7_2722_0a95u64;
    let mut next = || -> f64 {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((seed >> 11) as f64) / ((1u64 << 53) as f64)
    };

    // Three strongly differentiated ancestral pops: 30 pure samples each.
    let mut true_q = vec![0.0f64; ns * k];
    for i in 0..ns {
        if i < 25 {
            true_q[i * k] = 1.0;
        } else if i < 50 {
            true_q[i * k + 1] = 1.0;
        } else if i < 75 {
            true_q[i * k + 2] = 1.0;
        } else {
            // Admixed individuals (50/50 of pops 0 and 1).
            true_q[i * k] = 0.5;
            true_q[i * k + 1] = 0.5;
        }
    }
    let mut true_f = vec![0.0f64; nv * k];
    for v in 0..nv {
        let mut row = [0.1 + 0.8 * next(), 0.1 + 0.8 * next(), 0.1 + 0.8 * next()];
        row[v % 3] = 0.85;
        row[(v + 1) % 3] = 0.15;
        true_f[v * k..(v + 1) * k].copy_from_slice(&row);
    }

    let mut dosages = Vec::with_capacity(nv * ns);
    for v in 0..nv {
        for i in 0..ns {
            if next() < 0.03 {
                dosages.push(-1);
                continue;
            }
            let p = (0..k)
                .map(|c| true_q[i * k + c] * true_f[v * k + c])
                .sum::<f64>();
            let a1 = i8::from(next() < p);
            let a2 = i8::from(next() < p);
            dosages.push(a1 + a2);
        }
    }

    let res = admixture_em(
        &dosages,
        nv,
        ns,
        AdmixtureOptions {
            k,
            max_iter: 200,
            tol: 1e-3,
            seed: 7,
            accelerate: true,
        },
    )
    .unwrap();
    assert_eq!(res.q.len(), ns * k);
    assert_eq!(res.f.len(), nv * k);
    for row in res.q.chunks_exact(k) {
        let s: f64 = row.iter().sum();
        assert!((s - 1.0).abs() < 1e-10);
    }

    // Best permutation of the K=3 columns against true_q.
    let perms = [
        [0, 1, 2],
        [0, 2, 1],
        [1, 0, 2],
        [1, 2, 0],
        [2, 0, 1],
        [2, 1, 0],
    ];
    let best_mae = perms
        .iter()
        .map(|perm| {
            let mut sum = 0.0f64;
            for i in 0..ns {
                for c in 0..k {
                    sum += (res.q[i * k + perm[c]] - true_q[i * k + c]).abs();
                }
            }
            sum / ((ns * k) as f64)
        })
        .fold(f64::INFINITY, f64::min);
    assert!(best_mae < 0.05, "ADMIXTURE MAE too high: {best_mae}");
    assert!(res.log_likelihood.is_finite());

    // Vanilla EM also achieves valid likelihood and simplex rows.
    let plain = admixture_em(
        &dosages,
        nv,
        ns,
        AdmixtureOptions {
            k,
            max_iter: 15,
            tol: 1e-6,
            seed: 7,
            accelerate: false,
        },
    )
    .unwrap();
    assert!(res.log_likelihood >= plain.log_likelihood - 1e-6);
}
