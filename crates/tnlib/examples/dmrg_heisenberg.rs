//! Ground state of the L=16 Heisenberg chain (2-site DMRG), plus the
//! thermodynamic limit via iDMRG. Run: cargo run --release --example dmrg_heisenberg
use tnlib::tn_alg::ops::{sm, sp, sz};
use tnlib::tn_alg::{AutoMpo, Dmrg, DmrgConfig, Idmrg, IdmrgConfig, Mps, bulk_w_heisenberg};

fn main() {
    let (l, chi) = (16, 32);
    let mut h = AutoMpo::<f64>::new(l, 2);
    for i in 0..l - 1 {
        h.add_term(1.0, &[(i, &sz()), (i + 1, &sz())]).unwrap();
        h.add_term(0.5, &[(i, &sp()), (i + 1, &sm())]).unwrap();
        h.add_term(0.5, &[(i, &sm()), (i + 1, &sp())]).unwrap();
    }
    let mpo = h.build().unwrap();
    let psi0 = Mps::<f64>::random(l, 2, chi, 1).unwrap();
    let cfg = DmrgConfig {
        max_bond_dim: chi,
        num_sweeps: 14,
        ..Default::default()
    };
    let res = Dmrg::run(&mpo, &psi0, &cfg).unwrap();
    println!("L={l} chi={chi}: E0 = {:.12}", res.energy);

    let w = bulk_w_heisenberg(1.0, 1.0, 0.0);
    let icfg = IdmrgConfig {
        max_bond_dim: 16,
        max_sweeps: 400,
        ..Default::default()
    };
    let ires = Idmrg::run(&w, &icfg).unwrap();
    println!(
        "iDMRG e/site = {:.8}  (Bethe ansatz {:.8})",
        ires.energy_per_site,
        0.25 - std::f64::consts::LN_2
    );
}
