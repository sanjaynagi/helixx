use allel_rs::{AllCallable, Counts, Region, Result};

#[test]
fn partial_calls_and_padding() -> Result<()> {
    let mut c = Counts::default();
    c.add(&[0, -1, 1, -2, -1, -1, 2, 2], 2, 3)?;
    assert_eq!(c.alleles, [1, 1, 2, 0]);
    assert_eq!((c.complete, c.incomplete), (2, 2));
    assert_eq!(c.frequencies(), Some([0.25, 0.25, 0.5, 0.]));
    assert_eq!(c.within(), Some(5. / 6.));
    let saved = c;
    for bad in [&[-2, 1][..], &[0, 3], &[-3, -1], &[1]] {
        assert!(c.add(bad, 2, 3).is_err());
        assert_eq!(c, saved);
    }
    Ok(())
}

#[test]
fn dense_tiles_match_individual_calls() -> Result<()> {
    for n in 1..=128 {
        let mut calls: Vec<_> = (0..2 * n).map(|i| (i % 3 == 1) as i8).collect();
        for last in [1, -1, -2] {
            calls[2 * n - 1] = last;
            let mut all = Counts::default();
            all.add(&calls, 2, 2)?;
            let mut single = Counts::default();
            for call in calls.as_chunks::<2>().0 {
                single.add(call, 2, 2)?;
            }
            assert_eq!(all, single);
        }
    }
    Ok(())
}

#[test]
fn explicit_pairs_match_count_estimates() -> Result<()> {
    for bits in 0..256 {
        let a: Vec<i8> = (0..5).map(|i| (bits >> i & 1) as i8).collect();
        let b: Vec<i8> = (5..8).map(|i| (bits >> i & 1) as i8).collect();
        let (mut x, mut y) = (Counts::default(), Counts::default());
        x.add(&a, 1, 2)?;
        y.add(&b, 1, 2)?;
        let differences = |other: &[i8]| {
            a.iter()
                .map(|i| other.iter().filter(|&j| i != j).count())
                .sum::<usize>() as f64
        };
        assert_eq!(x.within(), Some(differences(&a) / 20.));
        assert_eq!(x.between(&y), Some(differences(&b) / 15.));
    }
    Ok(())
}

#[test]
fn inclusive_windows_and_undefined_fst() -> Result<()> {
    let mut out = vec![];
    let mut w = AllCallable::new(
        Region {
            start: 2,
            end: 8,
            width: 3,
        },
        |x| out.push(x),
    )?;
    let mut a = Counts::default();
    a.add(&[0, 1], 2, 2)?;
    w.push(4, [a, a])?;
    assert!(w.push(4, [a, a]).is_err());
    w.push(8, [Counts::default(), a])?;
    w.finish();
    assert_eq!(out.len(), 3);
    assert_eq!(out[0].fst(), Some(-1.));
    assert_eq!(out[1].sites, 0);
    assert_eq!(out[1].fst(), None);
    assert_eq!(out[2].accessible, 1);
    assert_eq!(out[2].contributing, [0, 1, 0, 0]);
    Ok(())
}

#[test]
fn randomized_rechunking_and_sample_remapping() -> Result<()> {
    let mut state = 42_u64;
    let mut draw = |n: usize| {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        (state >> 32) as usize % n
    };
    for round in 0..500 {
        let samples = 2 + draw(150);
        let n = if round % 17 == 0 { 4 } else { 2 };
        let mut calls = Vec::new();
        let mut expected = [Counts::default(); 2];
        for i in 0..samples {
            let mut call = [draw(n) as i8, draw(n) as i8];
            if round % 3 == 0 {
                call[1] = [-2, -1, 0, 1][draw(4)]
            }
            if round % 13 == 0 {
                call = [0, 0]
            }
            expected[i % 2].add_scalar(&call, 2, n)?;
            calls.push((i % 2, call));
        }
        for i in 1..samples {
            calls.swap(i, draw(i + 1));
        }
        let mut actual = [Counts::default(); 2];
        for block in calls.chunks(1 + draw(samples)) {
            for (g, c) in actual.iter_mut().enumerate() {
                let values: Vec<_> = block
                    .iter()
                    .filter(|x| x.0 == g)
                    .flat_map(|x| x.1)
                    .collect();
                c.add(&values, 2, n)?;
            }
        }
        assert_eq!(actual, expected);
    }
    Ok(())
}

#[test]
fn clipped_intervals_and_invalid_inputs() -> Result<()> {
    use allel_rs::{Callable, Genotypes, Windows};
    let region = Region {
        start: 4,
        end: 11,
        width: 3,
    };
    let mut out = vec![];
    Windows::with_mask(
        region,
        Callable::Intervals(&[(1, 4), (6, 7), (9, 20)]),
        |w| out.push(w.accessible),
    )?
    .finish();
    assert_eq!(out, [2, 2, 2]);
    for bad in [&[(0, 2)][..], &[(2, 1)], &[(1, 3), (3, 4)]] {
        assert!(Windows::with_mask(region, Callable::Intervals(bad), |_| {}).is_err());
    }
    assert!(Genotypes::new(&[1, 0, 1], 2, 2).is_err());
    let g = Genotypes::new(&[0, 1], 1, 2)?;
    assert!(g.count(1, 0..1, 2).is_err());
    assert!(g.count(0, 0..2, 2).is_err());
    Ok(())
}

#[test]
fn hudson_excludes_singletons_from_both_sums() -> Result<()> {
    // The first site has Dxy=1 but no within-A pairs. It contributes
    // to Dxy and is excluded from both Hudson components.
    let mut out = vec![];
    let mut windows = AllCallable::new(
        Region {
            start: 1,
            end: 2,
            width: 2,
        },
        |w| out.push(w),
    )?;
    let mut single = Counts::default();
    single.add(&[0, -1], 2, 2)?;
    let mut alt = Counts::default();
    alt.add(&[1, 1], 2, 2)?;
    let mut het = Counts::default();
    het.add(&[0, 1], 2, 2)?;
    windows.push(1, [single, alt])?;
    windows.push(2, [het, het])?;
    windows.finish();
    assert_eq!(out[0].dxy, 0.75);
    assert_eq!((out[0].numerator, out[0].denominator), (-0.5, 0.5));
    assert_eq!(out[0].fst(), Some(-1.));
    Ok(())
}

#[test]
fn masked_order_and_sparse_calls() -> Result<()> {
    use allel_rs::{Callable, Windows};
    let mut w = Windows::with_mask(
        Region {
            start: 1,
            end: 20,
            width: 5,
        },
        Callable::Intervals(&[(1, 5)]),
        |_| {},
    )?;
    w.push(10, Default::default())?;
    assert!(w.push(5, Default::default()).is_err());
    let mut c = Counts::default();
    c.add_haplotypes(&[0, -1, 0, 1, -2], &[1, 3, 4, 0], 2)?;
    assert_eq!(c.alleles, [1, 1, 0, 0]);
    assert_eq!((c.complete, c.incomplete), (2, 2));
    c.add(&[-1, 0, 1, -1, -2, -2, -2, -2, -2], 3, 2)?;
    assert_eq!((c.complete, c.incomplete), (2, 5));
    let orig = c;
    for invalid in [-3, 2, 127] {
        let mut values = [0; 32];
        values[31] = invalid;
        assert!(c.add(&values, 2, 2).is_err());
        assert_eq!(c, orig);
    }
    assert!(c.add_haplotypes(&[1], &[0, 1], 2).is_err());
    assert_eq!(c, orig);
    Ok(())
}

#[test]
fn dense_word_boundaries_and_invalid_lanes() -> Result<()> {
    for n in [16, 17, 2039, 2040, 2041, 4080, 8177] {
        let mut input = vec![1; n];
        for i in [0, n / 2, n - 1] {
            for value in [1, 0, -1, -2, 2, -3] {
                input[i] = value;
                let mut dense = Counts::default();
                let mut scalar = Counts::default();
                assert_eq!(
                    dense.add(&input, 1, 2).is_ok(),
                    scalar.add_scalar(&input, 1, 2).is_ok()
                );
                assert_eq!(dense, scalar);
            }
            input[i] = 1;
        }
    }
    Ok(())
}

#[test]
fn haplotype_mask_matches_gather_and_handles_edges() -> Result<()> {
    use allel_rs::HaplotypeMask;
    assert!(HaplotypeMask::new(4, [&[0, 0], &[1]]).is_err());
    assert!(HaplotypeMask::new(4, [&[0, 1], &[1, 2]]).is_err());
    assert!(HaplotypeMask::new(4, [&[4], &[0]]).is_err());
    let mut state = 99_u64;
    let mut draw = |n: usize| {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        (state >> 32) as usize % n
    };
    for len in [2, 15, 16, 17, 454, 4080, 4097] {
        let mut order: Vec<usize> = (0..len).collect();
        for i in 1..len {
            order.swap(i, draw(i + 1));
        }
        let na = (len / 3).max(1);
        let nb = (len / 3).max(1);
        let ga = &order[..na];
        let gb = &order[na..na + nb];
        let mask = HaplotypeMask::new(len, [ga, gb])?;
        for n_alleles in [1, 2, 3] {
            let mut row: Vec<i8> = (0..len).map(|_| draw(n_alleles.min(2)) as i8).collect();
            let mut expected = [Counts::default(); 2];
            expected[0].add_haplotypes(&row, ga, n_alleles)?;
            expected[1].add_haplotypes(&row, gb, n_alleles)?;
            let mut actual = [Counts::default(); 2];
            mask.add(&row, n_alleles, &mut actual)?;
            assert_eq!(actual, expected);
            if len > na + nb {
                // Invalid unselected value must trigger fallback without error.
                row[order[len - 1]] = -1;
                let mut actual = [Counts::default(); 2];
                mask.add(&row, n_alleles, &mut actual)?;
                assert_eq!(actual, expected);
                row[order[len - 1]] = 2;
                let mut actual = [Counts::default(); 2];
                mask.add(&row, n_alleles, &mut actual)?;
                assert_eq!(actual, expected);
                row[order[len - 1]] = 0;
            }
            // Invalid selected value must leave outputs untouched.
            row[ga[0]] = -3;
            let saved = actual;
            assert!(mask.add(&row, n_alleles, &mut actual).is_err());
            assert_eq!(actual, saved);
        }
    }
    Ok(())
}

#[test]
fn biallelic_u64_within_between_match_u128_and_large_n() {
    let mut a = Counts {
        alleles: [113, 0, 0, 0],
        complete: 113,
        incomplete: 0,
    };
    let b = Counts {
        alleles: [50, 61, 0, 0],
        complete: 111,
        incomplete: 0,
    };
    assert_eq!(a.within(), Some(0.0));
    a.alleles = [40, 73, 0, 0];
    let exact_within = (2u128 * 40 * 73) as f64 / (113u128 * 112) as f64;
    let exact_between = (40u128 * 61 + 73u128 * 50) as f64 / (113u128 * 111) as f64;
    assert_eq!(a.within(), Some(exact_within));
    assert_eq!(a.between(&b), Some(exact_between));
    // Exercise the > u32::MAX fallback path.
    let big = Counts {
        alleles: [u32::MAX as u64, 1, 0, 0],
        complete: u32::MAX as u64 + 1,
        incomplete: 0,
    };
    let n = big.called() as u128;
    let expected = (2u128 * u32::MAX as u128) as f64 / (n * (n - 1)) as f64;
    assert_eq!(big.within(), Some(expected));
    assert!(big.between(&b).unwrap().is_finite());
}
