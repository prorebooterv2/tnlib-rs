//! 2D Ising: TRG/HOTRG free energy vs Onsager, CTM magnetization vs Yang.
//! Run: cargo run --release --example ising_classical
use tnlib::tn_alg::ctmrg::{CtmConfig, CtmEnv, ProjectorMethod};
use tnlib::tn_alg::{Hotrg, Trg, TrgConfig, ising_free_energy_exact, ising_tensor};
use tnlib::tn_core::Tensor;

fn main() {
    for beta in [1.0 / 3.0, 0.5] {
        let t = ising_tensor(beta, 1.0).unwrap();
        let cfg = TrgConfig {
            max_bond_dim: 16,
            num_steps: 30,
            svd_trunc_err: None,
        };
        let f_trg = Trg::free_energy(&t, beta, &cfg).unwrap();
        let f_hotrg = Hotrg::free_energy(&t, beta, &cfg).unwrap();
        let f_exact = ising_free_energy_exact(beta, 1.0);
        println!("beta={beta:.4}: f_TRG={f_trg:.8} f_HOTRG={f_hotrg:.8} Onsager={f_exact:.8}");
    }

    // magnetization below T_c (impurity tensor with a σ insertion)
    let beta = 0.5f64;
    let spins = [1.0f64, -1.0];
    let mut q = Tensor::<f64>::zeros(&[2, 2]);
    for a in 0..2 {
        for b in 0..2 {
            q.set(&[a, b], (beta * spins[a] * spins[b]).exp()).unwrap();
        }
    }
    let e = tnlib::tn_linalg::eigh(&q).unwrap();
    let mut sq = Tensor::<f64>::zeros(&[2, 2]);
    for a in 0..2 {
        for s in 0..2 {
            let mut acc = 0.0;
            for k in 0..2 {
                acc += e.vectors.get(&[a, k]).unwrap()
                    * e.values.get(&[k]).unwrap().max(0.0).sqrt()
                    * e.vectors.get(&[s, k]).unwrap();
            }
            sq.set(&[a, s], acc).unwrap();
        }
    }
    let mut imp = Tensor::<f64>::zeros(&[2, 2, 2, 2]);
    for u in 0..2 {
        for d in 0..2 {
            for l in 0..2 {
                for r in 0..2 {
                    let mut acc = 0.0;
                    for (s, &sv) in spins.iter().enumerate() {
                        acc += sv
                            * sq.get(&[u, s]).unwrap()
                            * sq.get(&[d, s]).unwrap()
                            * sq.get(&[l, s]).unwrap()
                            * sq.get(&[r, s]).unwrap();
                    }
                    imp.set(&[u, d, l, r], acc).unwrap();
                }
            }
        }
    }
    let a = ising_tensor(beta, 1.0).unwrap();
    let cfg = CtmConfig {
        chi: 16,
        projector: ProjectorMethod::Eigh,
        ..Default::default()
    };
    let (env, _) = CtmEnv::converge(&a, &cfg).unwrap();
    let m = env.expect_bulk(&a, &imp).unwrap().abs();
    let yang = (1.0 - (2.0f64 * beta).sinh().powi(-4)).powf(0.125);
    println!("beta={beta}: |m|_CTM = {m:.10}   Yang exact = {yang:.10}");
}
