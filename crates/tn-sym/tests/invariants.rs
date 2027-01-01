//! Property tests for the #733/#734 invariants.

use proptest::prelude::*;
use tn_sym::{Flow, Symmetry, TensorIndex};

fn arb_symmetry() -> impl Strategy<Value = Symmetry> {
    prop_oneof![
        Just(Symmetry::U1),
        (2u32..7).prop_map(Symmetry::Zn),
        Just(Symmetry::FermionParity),
        Just(Symmetry::FermionicU1),
        (2u32..5).prop_map(|n| Symmetry::product(Symmetry::Zn(n), Symmetry::U1).unwrap()),
    ]
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(128))]

    #[test]
    fn construction_yields_sorted_unique_canonical(
        sym in arb_symmetry(),
        raw in proptest::collection::vec((-6i64..7, 1u32..4), 1..8),
    ) {
        let (sectors, mults): (Vec<i64>, Vec<u32>) = raw.into_iter().unzip();
        let total: u32 = mults.iter().sum();
        let idx = TensorIndex::new(sym.clone(), sectors, mults, Flow::In, "p").unwrap();
        let s = idx.sectors();
        prop_assert!(s.windows(2).all(|w| w[0] < w[1]), "sorted+unique");
        prop_assert!(s.iter().all(|&q| sym.canonicalize(q) == q), "canonical");
        prop_assert_eq!(idx.dim() as u32, total, "dim preserved through merge");
    }

    #[test]
    fn dual_is_involution_on_sectors(
        sym in arb_symmetry(),
        charges in proptest::collection::vec(-6i64..7, 1..8),
    ) {
        let idx = TensorIndex::from_charges(sym, &charges, Flow::In, "p").unwrap();
        let dd = idx.dual().dual();
        prop_assert_eq!(dd.sectors(), idx.sectors());
        prop_assert_eq!(dd.multiplicities(), idx.multiplicities());
        prop_assert_eq!(dd.flow(), idx.flow());
        prop_assert_eq!(dd.charges(), idx.charges());
    }

    #[test]
    fn product_pack_roundtrip(q1 in -32768i64..32768, q2 in -32768i64..32768) {
        let (a, b) = Symmetry::product_decode(Symmetry::product_encode(q1, q2));
        prop_assert_eq!((a, b), (q1, q2));
    }

    #[test]
    fn closing_leg_restores_conservation(
        sym in arb_symmetry(),
        legs in proptest::collection::vec((-6i64..7, any::<bool>()), 1..6),
    ) {
        // net_charge gives the closed form for the leg that balances the law.
        let legs: Vec<(i64, Flow)> = legs
            .into_iter()
            .map(|(q, f)| (sym.canonicalize(q), if f { Flow::In } else { Flow::Out }))
            .collect();
        let net = sym.net_charge(&legs);
        let mut closed = legs.clone();
        closed.push((net, Flow::Out));
        prop_assert!(sym.is_conserved(&closed, None));
    }
}

// ---- M8: SymmetricTensor invariants ----

use tn_sym::{SymmetricTensor, fuse_indices, split_index};

fn arb_bosonic() -> impl Strategy<Value = Symmetry> {
    prop_oneof![
        Just(Symmetry::U1),
        (2u32..5).prop_map(Symmetry::Zn),
        (2u32..4).prop_map(|n| Symmetry::product(Symmetry::Zn(n), Symmetry::U1).unwrap()),
    ]
}

fn arb_indices(sym: Symmetry, rank: usize, seed: u64) -> Vec<TensorIndex> {
    let mut st = seed.wrapping_mul(0x9E3779B97F4A7C15).wrapping_add(1);
    let mut next = move || {
        st ^= st << 13;
        st ^= st >> 7;
        st ^= st << 17;
        st
    };
    (0..rank)
        .map(|leg| {
            let n = (next() as usize % 3) + 2;
            let charges: Vec<i64> = (0..n)
                .map(|_| sym.canonicalize((next() % 5) as i64 - 2))
                .collect();
            let flow = if next() % 2 == 0 { Flow::In } else { Flow::Out };
            TensorIndex::from_charges(sym.clone(), &charges, flow, &format!("l{leg}")).unwrap()
        })
        .collect()
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(48))]

    #[test]
    fn every_stored_block_conserves(sym in arb_bosonic(), seed in 0u64..500) {
        let indices = arb_indices(sym.clone(), 3, seed);
        let t = SymmetricTensor::<f64>::rand_normal(indices.clone(), seed).unwrap();
        let flows: Vec<Flow> = indices.iter().map(|i| i.flow()).collect();
        for key in t.block_keys() {
            let legs: Vec<(i64, Flow)> = key.into_iter().zip(flows.iter().copied()).collect();
            prop_assert!(sym.is_conserved(&legs, None));
        }
    }

    #[test]
    fn dense_roundtrip_is_identity(sym in arb_bosonic(), seed in 0u64..500) {
        let indices = arb_indices(sym.clone(), 2, seed);
        let t = SymmetricTensor::<f64>::rand_normal(indices.clone(), seed).unwrap();
        let d = t.todense();
        let back = SymmetricTensor::from_dense(&d, indices, 1e-10).unwrap();
        prop_assert_eq!(back.block_keys(), t.block_keys());
        prop_assert!((&back.todense() - &d).norm() < 1e-12);
    }

    #[test]
    fn fuse_then_split_is_identity(sym in arb_bosonic(), seed in 0u64..300) {
        let indices = arb_indices(sym.clone(), 3, seed);
        let t = SymmetricTensor::<f64>::rand_normal(indices, seed).unwrap();
        let f = fuse_indices(&t, 0, 1, "f", Flow::In).unwrap();
        let s = split_index(&f, 0).unwrap();
        prop_assert!((&s.todense() - &t.todense()).norm() < 1e-10);
        prop_assert_eq!(s.block_keys(), t.block_keys());
    }
}

// ---- M9: the #834 densify-parity invariant (the crown jewel) ----

use tn_sym::contract;

proptest! {
    #![proptest_config(ProptestConfig::with_cases(64))]

    /// todense(contract(A, B)) must equal the dense tensordot of the
    /// densified operands — the exact property whose violation is the
    /// tenax #834 silent-wrong-answer class.
    #[test]
    fn densify_parity(sym in arb_bosonic(), seed in 0u64..400) {
        let a_idx = arb_indices(sym.clone(), 3, seed);
        let a = SymmetricTensor::<f64>::rand_normal(a_idx.clone(), seed).unwrap();
        // B shares A's legs 1 and 2 via flip_flow (relabeled to match), plus
        // one fresh free leg.
        let extra = arb_indices(sym.clone(), 1, seed.wrapping_add(999))
            .pop()
            .unwrap()
            .relabel("free_b");
        let b_idx = vec![
            a_idx[1].flip_flow(),
            a_idx[2].flip_flow(),
            extra,
        ];
        let b = SymmetricTensor::<f64>::rand_normal(b_idx, seed.wrapping_add(1)).unwrap();

        let c = contract(&a, &b, None).unwrap();
        let dense = tn_core::tensordot(
            &a.todense(),
            &b.todense(),
            &[1, 2],
            &[0, 1],
        ).unwrap();
        prop_assert!((&c.todense() - &dense).norm() < 1e-10 * (1.0 + dense.norm()));

        // every result key conserves
        let flows: Vec<Flow> = c.indices().iter().map(|i| i.flow()).collect();
        for key in c.block_keys() {
            let legs: Vec<(i64, Flow)> = key.into_iter().zip(flows.iter().copied()).collect();
            prop_assert!(sym.is_conserved(&legs, None));
        }
    }
}
