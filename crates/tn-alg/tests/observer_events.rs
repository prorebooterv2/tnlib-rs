//! MV1: the DMRG observer event stream — the data source for the
//! interactive visualizer. Asserts the stream is complete, consistent
//! with the returned result, and abortable.

use tn_alg::ops::{sm, sp, sz};
use tn_alg::{AutoMpo, Dmrg, DmrgConfig, DmrgEvent, Mpo, Mps, SymDmrg, SymMps, symmetrize_mpo};

fn heisenberg(l: usize) -> Mpo<f64> {
    let mut h = AutoMpo::<f64>::new(l, 2);
    for i in 0..l - 1 {
        h.add_term(1.0, &[(i, &sz()), (i + 1, &sz())]).unwrap();
        h.add_term(0.5, &[(i, &sp()), (i + 1, &sm())]).unwrap();
        h.add_term(0.5, &[(i, &sm()), (i + 1, &sp())]).unwrap();
    }
    h.build().unwrap()
}

#[test]
fn dense_observer_stream_is_complete_and_consistent() {
    let l = 8;
    let mpo = heisenberg(l);
    let psi0 = Mps::<f64>::random(l, 2, 8, 5).unwrap();
    let cfg = DmrgConfig {
        max_bond_dim: 8,
        num_sweeps: 4,
        convergence_tol: 0.0, // run all sweeps
        ..Default::default()
    };
    let mut events = Vec::new();
    let res = Dmrg::run_observed(&mpo, &psi0, &cfg, &mut |e| {
        events.push(e);
        true
    })
    .unwrap();

    let bonds: Vec<_> = events
        .iter()
        .filter_map(|e| match e {
            DmrgEvent::Bond(b) => Some(b),
            _ => None,
        })
        .collect();
    let sweep_dones: Vec<_> = events
        .iter()
        .filter_map(|e| match e {
            DmrgEvent::SweepDone { energy, .. } => Some(*energy),
            _ => None,
        })
        .collect();

    // 2·(L−1) bond updates per sweep, one SweepDone per sweep, one Done
    assert_eq!(bonds.len(), cfg.num_sweeps * 2 * (l - 1));
    assert_eq!(sweep_dones.len(), cfg.num_sweeps);
    match events.last().unwrap() {
        DmrgEvent::Done { energy } => assert_eq!(*energy, res.energy),
        other => panic!("last event should be Done, got {other:?}"),
    }

    for b in &bonds {
        assert!(b.bond < l - 1, "bond index out of range");
        assert!(b.sweep < cfg.num_sweeps);
        assert_eq!(b.bond_dim, b.spectrum.len());
        assert!(!b.spectrum.is_empty());
        let n2: f64 = b.spectrum.iter().map(|s| s * s).sum();
        assert!((n2 - 1.0).abs() < 1e-10, "spectrum not normalized: {n2}");
        assert!(b.truncation_err >= 0.0);
        assert!(b.sectors.is_none(), "dense run must not report sectors");
        let (sz1, sz2) = b.site_sz.expect("dense d=2 run reports site <Sz>");
        assert!(sz1.abs() <= 0.5 + 1e-12 && sz2.abs() <= 0.5 + 1e-12);
        let (sx1, sx2) = b.site_sx.expect("dense d=2 run reports site <Sx>");
        assert!(sx1.abs() <= 0.5 + 1e-12 && sx2.abs() <= 0.5 + 1e-12);
    }
    // sweeps improve (variational): last sweep's energy ≤ first sweep's
    assert!(sweep_dones.last().unwrap() <= &(sweep_dones[0] + 1e-12));

    // run() (no observer) reaches the same energy — API unchanged
    let plain = Dmrg::run(&mpo, &psi0, &cfg).unwrap();
    assert!((plain.energy - res.energy).abs() < 1e-12);
}

#[test]
fn dense_observer_abort_stops_early() {
    let l = 6;
    let mpo = heisenberg(l);
    let psi0 = Mps::<f64>::random(l, 2, 4, 5).unwrap();
    let cfg = DmrgConfig {
        max_bond_dim: 8,
        num_sweeps: 10,
        convergence_tol: 0.0,
        ..Default::default()
    };
    let mut count = 0usize;
    let res = Dmrg::run_observed(&mpo, &psi0, &cfg, &mut |_| {
        count += 1;
        count < 7 // abort on the 7th event
    });
    assert!(res.is_ok(), "abort must not be an error");
    assert_eq!(count, 7, "no events after the abort signal");
}

#[test]
fn symmetric_observer_emits_charge_sectors() {
    let l = 8;
    let mpo = heisenberg(l);
    let sym_mpo = symmetrize_mpo(&mpo, &[1, -1], 1e-12).unwrap();
    let neel: Vec<usize> = (0..l).map(|i| i % 2).collect();
    let psi0 = SymMps::<f64>::product_state(&[1, -1], &neel).unwrap();
    let cfg = DmrgConfig {
        max_bond_dim: 16,
        num_sweeps: 6,
        convergence_tol: 0.0,
        ..Default::default()
    };
    let mut events = Vec::new();
    let (e, _psi) = SymDmrg::run_observed(&sym_mpo, &psi0, &cfg, &mut |ev| {
        events.push(ev);
        true
    })
    .unwrap();

    let bonds: Vec<_> = events
        .iter()
        .filter_map(|ev| match ev {
            DmrgEvent::Bond(b) => Some(b),
            _ => None,
        })
        .collect();
    assert_eq!(bonds.len(), cfg.num_sweeps * 2 * (l - 1));
    match events.last().unwrap() {
        DmrgEvent::Done { energy } => assert_eq!(*energy, e),
        other => panic!("last event should be Done, got {other:?}"),
    }
    let mut saw_multi_sector = false;
    for b in &bonds {
        let sectors = b
            .sectors
            .as_ref()
            .expect("symmetric run must report sectors");
        let total: usize = sectors.iter().map(|(_, d)| d).sum();
        assert_eq!(total, b.bond_dim, "sector dims must sum to χ");
        if sectors.len() > 1 {
            saw_multi_sector = true;
        }
        let (sz1, sz2) = b.site_sz.expect("symmetric run reports site <Sz>");
        assert!(sz1.abs() <= 0.5 + 1e-12 && sz2.abs() <= 0.5 + 1e-12);
        assert!(
            b.site_sx.is_none(),
            "<Sx> is identically 0 in a fixed sector — must be None"
        );
    }
    // Néel start: the very first bond update still shows staggered signs
    if let Some((a, b2)) = bonds[0].site_sz {
        assert!(a * b2 < 0.0, "Néel signs should alternate early: {a} {b2}");
    }
    assert!(saw_multi_sector, "expected multi-sector bonds mid-chain");
}
