//! 2D Heisenberg AFM: iPEPS simple update + CTM energy (rotated gate).
//! Run: cargo run --release --example ipeps_heisenberg
use tnlib::tn_alg::ctmrg::CtmConfig;
use tnlib::tn_alg::tebd::two_site_gate;
use tnlib::tn_alg::{IpepsSu, heisenberg_rotated_bond};

fn main() {
    let h = heisenberg_rotated_bond();
    let gate = two_site_gate(&h, -0.05).unwrap();
    let mut su = IpepsSu::<f64>::low_entanglement(2, 2, 0, 0.1, 7).unwrap();
    let (cycles, converged) = su.evolve(&gate, 2, 600, 1e-11).unwrap();
    let e_gate = h.reshape(&[2, 2, 2, 2]).unwrap();
    let cfg = CtmConfig {
        chi: 16,
        ..Default::default()
    };
    let (e, info) = su.ctm_energy(true, &e_gate, &cfg).unwrap();
    println!(
        "D=2: e/site = {e:.9}  (variPEPS ref -0.6593; SU {cycles} cycles conv={converged}, CTM {info:?})"
    );
}
