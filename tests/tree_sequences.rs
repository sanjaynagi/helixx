//! Pure-Rust integration tests for Phase 6 (`tskit` kastore v1.0 loader & direct stats).
//! Works with `--no-default-features` (zero external dependencies).
use helixx::tskit::{StatMode, TreeSequence};

/// Minimal kastore v1.0 writer for synthetic test tree sequences.
fn build_kastore(items: &[(&str, u8, &[u8], usize)]) -> Vec<u8> {
    let header_size = 64usize;
    let item_size = 64usize;
    let mut keys_buf = Vec::new();
    let mut arrays_buf = Vec::new();
    let mut desc = Vec::with_capacity(items.len());

    let keys_base = header_size + items.len() * item_size;
    for &(key, dtype, raw, len) in items {
        let k_off = keys_base + keys_buf.len();
        keys_buf.extend_from_slice(key.as_bytes());
        desc.push((dtype, k_off, key.len(), raw, len));
    }
    let mut arrays_base = keys_base + keys_buf.len();
    while !arrays_base.is_multiple_of(8) {
        keys_buf.push(0);
        arrays_base += 1;
    }

    let mut final_desc = Vec::with_capacity(desc.len());
    for (dtype, k_off, k_len, raw, len) in desc {
        while !(arrays_base + arrays_buf.len()).is_multiple_of(8) {
            arrays_buf.push(0);
        }
        let a_off = arrays_base + arrays_buf.len();
        arrays_buf.extend_from_slice(raw);
        final_desc.push((dtype, k_off, k_len, a_off, len));
    }
    let total = arrays_base + arrays_buf.len();
    let mut out = vec![0u8; header_size + items.len() * item_size];
    out[..8].copy_from_slice(b"\x89KAS\r\n\x1a\n");
    out[8..10].copy_from_slice(&1u16.to_le_bytes());
    out[10..12].copy_from_slice(&0u16.to_le_bytes());
    out[12..16].copy_from_slice(&(items.len() as u32).to_le_bytes());
    out[16..24].copy_from_slice(&(total as u64).to_le_bytes());
    for (i, (dtype, k_off, k_len, a_off, len)) in final_desc.into_iter().enumerate() {
        let off = header_size + i * item_size;
        out[off] = dtype;
        out[off + 8..off + 16].copy_from_slice(&(k_off as u64).to_le_bytes());
        out[off + 16..off + 24].copy_from_slice(&(k_len as u64).to_le_bytes());
        out[off + 24..off + 32].copy_from_slice(&(a_off as u64).to_le_bytes());
        out[off + 32..off + 40].copy_from_slice(&(len as u64).to_le_bytes());
    }
    out.extend_from_slice(&keys_buf);
    out.extend_from_slice(&arrays_buf);
    out
}

fn le_i32(xs: &[i32]) -> Vec<u8> {
    xs.iter().flat_map(|x| x.to_le_bytes()).collect()
}
fn le_u32(xs: &[u32]) -> Vec<u8> {
    xs.iter().flat_map(|x| x.to_le_bytes()).collect()
}
fn le_f64(xs: &[f64]) -> Vec<u8> {
    xs.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn make_four_sample_tree() -> TreeSequence {
    // Two trees over [0, 100):
    //   [0, 50):  ((0,1):4[t=1], (2,3):5[t=1]):6[t=3]
    //   [50,100): ((0,2):4[t=1], (1,3):5[t=1]):6[t=3]
    // Sites:
    //   pos=10: anc='A', mut on node 4 -> 'C' (so 0,1='C', 2,3='A')
    //   pos=60: anc='G', mut on node 0 -> 'T', mut on node 2 -> 'C' (triallelic: T, G, C, G)
    let fmt = b"tskit.trees";
    let seq_len = le_f64(&[100.0]);
    let n_flags = le_u32(&[1, 1, 1, 1, 0, 0, 0]);
    let n_time = le_f64(&[0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 3.0]);
    let n_pop = le_i32(&[0, 0, 1, 1, -1, -1, -1]);
    let n_ind = le_i32(&[-1; 7]);

    let e_left = le_f64(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 50.0, 50.0, 50.0, 50.0]);
    let e_right = le_f64(&[
        100.0, 100.0, 50.0, 50.0, 50.0, 50.0, 100.0, 100.0, 100.0, 100.0,
    ]);
    let e_parent = le_i32(&[6, 6, 4, 4, 5, 5, 4, 4, 5, 5]);
    let e_child = le_i32(&[4, 5, 0, 1, 2, 3, 0, 2, 1, 3]);

    let s_pos = le_f64(&[10.0, 60.0]);
    let s_anc = b"AG";
    let s_anc_off = le_u32(&[0, 1, 2]);

    let m_site = le_i32(&[0, 1, 1]);
    let m_node = le_i32(&[4, 0, 2]);
    let m_parent = le_i32(&[-1, -1, -1]);
    let m_time = le_f64(&[2.0, 0.5, 0.5]);
    let m_der = b"CTC";
    let m_der_off = le_u32(&[0, 1, 2, 3]);

    let bytes = build_kastore(&[
        ("format/name", 0, fmt, fmt.len()),
        ("sequence_length", 9, &seq_len, 1),
        ("nodes/flags", 5, &n_flags, 7),
        ("nodes/time", 9, &n_time, 7),
        ("nodes/population", 4, &n_pop, 7),
        ("nodes/individual", 4, &n_ind, 7),
        ("edges/left", 9, &e_left, 10),
        ("edges/right", 9, &e_right, 10),
        ("edges/parent", 4, &e_parent, 10),
        ("edges/child", 4, &e_child, 10),
        ("sites/position", 9, &s_pos, 2),
        ("sites/ancestral_state", 1, s_anc, s_anc.len()),
        ("sites/ancestral_state_offset", 5, &s_anc_off, 3),
        ("mutations/site", 4, &m_site, 3),
        ("mutations/node", 4, &m_node, 3),
        ("mutations/parent", 4, &m_parent, 3),
        ("mutations/time", 9, &m_time, 3),
        ("mutations/derived_state", 1, m_der, m_der.len()),
        ("mutations/derived_state_offset", 5, &m_der_off, 4),
    ]);
    TreeSequence::from_bytes(&bytes).expect("parse synthetic kastore")
}

#[test]
fn tskit_branch_and_site_stats_exact() {
    let ts = make_four_sample_tree();
    assert_eq!(ts.num_nodes(), 7);
    assert_eq!(ts.num_edges(), 10);
    assert_eq!(ts.num_sites(), 2);
    assert_eq!(ts.num_mutations(), 3);
    assert_eq!(ts.samples, vec![0, 1, 2, 3]);

    let pop0 = [0usize, 1];
    let pop1 = [2usize, 3];
    let sets = [&pop0[..], &pop1[..]];

    // Branch diversity:
    //   [0, 50):  pop0 MRCA time=1 -> pi_0 = 2.0; pop1 MRCA time=1 -> pi_1 = 2.0
    //   [50,100): pop0 MRCA time=3 -> pi_0 = 6.0; pop1 MRCA time=3 -> pi_1 = 6.0
    //   Mean over [0,100) = 4.0
    let div_b = ts.diversity(&sets, StatMode::Branch, None, true).unwrap();
    assert!((div_b[0] - 4.0).abs() < 1e-12);
    assert!((div_b[1] - 4.0).abs() < 1e-12);

    // Site diversity:
    //   site 0 (C,C vs A,A): pi_0=0, pi_1=0
    //   site 1 (T,G vs C,G): pi_0=1, pi_1=1
    //   Over span 100: 0.01
    let div_s = ts.diversity(&sets, StatMode::Site, None, true).unwrap();
    assert!((div_s[0] - 0.01).abs() < 1e-12);
    assert!((div_s[1] - 0.01).abs() < 1e-12);

    // Divergence (site):
    //   site 0: d = 1.0
    //   site 1 (T,G vs C,G): pairs (T,C)=1, (T,G)=1, (G,C)=1, (G,G)=0 => 3/4 = 0.75
    //   Sum = 1.75 / 100 = 0.0175
    let dxy = ts
        .divergence(&sets, &[(0, 1)], StatMode::Site, None, true)
        .unwrap();
    assert!((dxy[0] - 0.0175).abs() < 1e-12);

    // Segregating sites (site): only site 1 segregates in pop0 (2 alleles -> 1) and pop1 (2 alleles -> 1)
    let seg = ts
        .segregating_sites(&sets, StatMode::Site, None, false)
        .unwrap();
    assert_eq!(seg, vec![1.0, 1.0]);

    // Windowed diversity matches separate halves
    let win_b = ts
        .diversity(&sets, StatMode::Branch, Some(&[0.0, 50.0, 100.0]), true)
        .unwrap();
    assert!((win_b[0] - 2.0).abs() < 1e-12);
    assert!((win_b[2] - 6.0).abs() < 1e-12);

    // Direct site counts emit all 3 alleles at site 1 without materializing matrix
    let counts = ts.site_counts(&[0, 1, 2, 3]).unwrap();
    assert_eq!(counts.len(), 2);
    assert_eq!(counts[0].alleles, [2, 2, 0, 0]);
    assert_eq!(counts[1].alleles, [2, 1, 1, 0]);

    // Materialize biallelic dosages (keeps site 0 only)
    let blk = ts.load_dosages(true).unwrap();
    assert_eq!(blk.positions, vec![10]);
    assert_eq!(blk.dosages, vec![2, 0]);
}

#[test]
fn tskit_rejects_parent_cycles_and_invalid_sites() {
    let make = |n_time: &[f64], e_parent: &[i32], e_child: &[i32], s_pos: &[f64]| {
        let fmt = b"tskit.trees";
        let seq_len = le_f64(&[100.0]);
        let n_flags = le_u32(&vec![1u32; n_time.len()]);
        let nt = le_f64(n_time);
        let npop = le_i32(&vec![0i32; n_time.len()]);
        let nind = le_i32(&vec![-1i32; n_time.len()]);
        let el = le_f64(&vec![0.0; e_parent.len()]);
        let er = le_f64(&vec![100.0; e_parent.len()]);
        let ep = le_i32(e_parent);
        let ec = le_i32(e_child);
        let sp = le_f64(s_pos);
        let sa = vec![b'A'; s_pos.len()];
        let so: Vec<u32> = (0..=s_pos.len() as u32).collect();
        let sob = le_u32(&so);
        let mo = le_u32(&[0u32]);
        let bytes = build_kastore(&[
            ("format/name", 0, fmt, fmt.len()),
            ("sequence_length", 9, &seq_len, 1),
            ("nodes/flags", 5, &n_flags, n_time.len()),
            ("nodes/time", 9, &nt, n_time.len()),
            ("nodes/population", 4, &npop, n_time.len()),
            ("nodes/individual", 4, &nind, n_time.len()),
            ("edges/left", 9, &el, e_parent.len()),
            ("edges/right", 9, &er, e_parent.len()),
            ("edges/parent", 4, &ep, e_parent.len()),
            ("edges/child", 4, &ec, e_parent.len()),
            ("sites/position", 9, &sp, s_pos.len()),
            ("sites/ancestral_state", 1, &sa, sa.len()),
            ("sites/ancestral_state_offset", 5, &sob, so.len()),
            ("mutations/site", 4, &[], 0),
            ("mutations/node", 4, &[], 0),
            ("mutations/parent", 4, &[], 0),
            ("mutations/time", 9, &[], 0),
            ("mutations/derived_state", 1, &[], 0),
            ("mutations/derived_state_offset", 5, &mo, 1),
            ("time_units", 0, b"gen", 3),
            ("uuid", 0, b"x", 1),
        ]);
        TreeSequence::from_bytes(&bytes)
    };
    // 2-node parent cycle (0 -> 1 -> 0) must be rejected.
    assert!(make(&[0.0, 1.0], &[1, 0], &[0, 1], &[10.0]).is_err());
    // Equal parent/child time must be rejected.
    assert!(make(&[1.0, 1.0], &[1], &[0], &[10.0]).is_err());
    // Non-finite node time must be rejected.
    assert!(make(&[0.0, f64::NAN], &[1], &[0], &[10.0]).is_err());
    // NaN and out-of-range site positions must be rejected.
    assert!(make(&[0.0, 1.0], &[1], &[0], &[f64::NAN]).is_err());
    assert!(make(&[0.0, 1.0], &[1], &[0], &[100.0]).is_err());
    assert!(make(&[0.0, 1.0], &[1], &[0], &[-1.0]).is_err());
    // Valid baseline succeeds.
    assert!(make(&[0.0, 1.0], &[1], &[0], &[10.0]).is_ok());
}
