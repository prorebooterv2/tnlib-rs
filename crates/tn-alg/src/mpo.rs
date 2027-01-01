//! Matrix product operators and AutoMPO-lite: build MPOs from 1- and
//! 2-site (incl. long-range) terms via a lower-triangular finite-state
//! machine with greedy interval-colored channels.
//!
//! MPO site legs: (wl, phys_out, phys_in, wr); boundary w-dims are 1;
//! site 0 is the most significant factor in the dense kron ordering.

use tn_core::scalar::Scalar;
use tn_core::{Tensor, TnError, tensordot};
use tn_linalg::LinalgScalar;

use crate::mps::Mps;

fn err(msg: impl Into<String>) -> TnError {
    TnError::Parse(msg.into())
}

#[derive(Debug, Clone)]
pub struct Mpo<T: Scalar> {
    sites: Vec<Tensor<T>>,
}

impl<T: LinalgScalar> Mpo<T> {
    pub fn from_sites(sites: Vec<Tensor<T>>) -> Result<Self, TnError> {
        if sites.is_empty() {
            return Err(err("MPO needs at least one site"));
        }
        for (k, s) in sites.iter().enumerate() {
            if s.ndim() != 4 {
                return Err(err(format!("MPO site {k} must be rank-4")));
            }
        }
        Ok(Mpo { sites })
    }

    pub fn n_sites(&self) -> usize {
        self.sites.len()
    }

    pub fn site(&self, k: usize) -> &Tensor<T> {
        &self.sites[k]
    }

    /// Materialize the full (d^L, d^L) operator; testing/small systems only.
    pub fn to_dense(&self) -> Result<Tensor<T>, TnError> {
        // carry (P, Q, w)
        let s0 = &self.sites[0]; // (1, d, d, R)
        let (d, r) = (s0.shape()[1], s0.shape()[3]);
        let mut acc = s0.reshape(&[d, d, r])?;
        for s in &self.sites[1..] {
            // (P,Q,w) × (w,po,pi,w') → (P,Q,po,pi,w') → (P,po,Q,pi,w') → (P·d, Q·d, w')
            let t = tensordot(&acc, s, &[2], &[0])?;
            let (p, q, po, pi, wp) = (
                t.shape()[0],
                t.shape()[1],
                t.shape()[2],
                t.shape()[3],
                t.shape()[4],
            );
            acc = t
                .permute(&[0, 2, 1, 3, 4])?
                .contiguous()
                .reshape(&[p * po, q * pi, wp])?;
        }
        let (p, q) = (acc.shape()[0], acc.shape()[1]);
        acc.reshape(&[p, q])
    }

    /// ⟨ψ|H|ψ⟩ via the standard bra–MPO–ket sandwich.
    pub fn expectation(&self, psi: &Mps<T>) -> Result<T, TnError> {
        if psi.n_sites() != self.n_sites() {
            return Err(err("MPO/MPS site count mismatch"));
        }
        // E(bra_r, w_r, ket_r)
        let mut e = Tensor::<T>::ones(&[1, 1, 1]);
        for (k, w) in self.sites.iter().enumerate() {
            let a = psi.site(k);
            // E(b,w,k) × conj(a)(b,pb,b') → (w,k,pb,b')
            let t1 = tensordot(&e, &a.conj(), &[0], &[0])?;
            // × W(w,po,pi,w') over (w,pb)~(w,po) → (k,b',pi,w')
            let t2 = tensordot(&t1, w, &[0, 2], &[0, 1])?;
            // × a(k,pk,k') over (k,pi)~(k,pk) → (b',w',k')
            e = tensordot(&t2, a, &[0, 2], &[0, 1])?;
        }
        Ok(e.get(&[0, 0, 0]).expect("1x1x1 environment"))
    }
}

/// One term: coefficient × product of local operators at distinct sites.
struct Term<T: Scalar> {
    coeff: T,
    ops: Vec<(usize, Tensor<T>)>,
}

/// AutoMPO-lite: collect 1- and 2-site terms, then build the MPO.
pub struct AutoMpo<T: Scalar> {
    n_sites: usize,
    d: usize,
    terms: Vec<Term<T>>,
}

impl<T: LinalgScalar> AutoMpo<T> {
    pub fn new(n_sites: usize, d: usize) -> Self {
        AutoMpo {
            n_sites,
            d,
            terms: Vec::new(),
        }
    }

    /// Add `coeff · op_1(site_1) · op_2(site_2)…` (1 or 2 distinct sites;
    /// long-range pairs welcome — identities fill the gap).
    pub fn add_term(&mut self, coeff: T, ops: &[(usize, &Tensor<T>)]) -> Result<(), TnError> {
        if ops.is_empty() || ops.len() > 2 {
            return Err(err("AutoMPO-lite supports 1- and 2-site terms"));
        }
        let mut sorted: Vec<(usize, Tensor<T>)> =
            ops.iter().map(|(s, o)| (*s, (*o).clone())).collect();
        sorted.sort_by_key(|(s, _)| *s);
        if sorted.len() == 2 && sorted[0].0 == sorted[1].0 {
            return Err(err("the two operators must act on distinct sites"));
        }
        for (s, o) in &sorted {
            if *s >= self.n_sites {
                return Err(err(format!("site {s} out of range (L={})", self.n_sites)));
            }
            if o.shape() != [self.d, self.d] {
                return Err(err(format!("operator on site {s} must be {0}×{0}", self.d)));
            }
        }
        self.terms.push(Term { coeff, ops: sorted });
        Ok(())
    }

    /// Build the MPO. Channels for two-site terms are assigned by greedy
    /// interval coloring, so the bond dimension is 2 + (max number of
    /// simultaneously in-flight terms) — e.g. 5 for a Heisenberg chain.
    pub fn build(&self) -> Result<Mpo<T>, TnError> {
        let l = self.n_sites;
        let d = self.d;
        // Greedy interval coloring over [i, j) for 2-site terms.
        let mut two_site: Vec<(usize, usize, usize)> = Vec::new(); // (term idx, i, j)
        for (t, term) in self.terms.iter().enumerate() {
            if term.ops.len() == 2 {
                two_site.push((t, term.ops[0].0, term.ops[1].0));
            }
        }
        two_site.sort_by_key(|&(_, i, _)| i);
        let mut color_end: Vec<usize> = Vec::new(); // per color: first free site
        let mut color_of: std::collections::HashMap<usize, usize> =
            std::collections::HashMap::new();
        for &(t, i, j) in &two_site {
            let c = match color_end.iter().position(|&end| end <= i) {
                Some(c) => c,
                None => {
                    color_end.push(0);
                    color_end.len() - 1
                }
            };
            color_end[c] = j;
            color_of.insert(t, c);
        }
        let n_colors = color_end.len();
        let r = n_colors + 2; // 0 = ready, 1..=C channels, C+1 = done
        let done = r - 1;

        // Full R×R W per site, sliced at the boundaries afterwards.
        let mut ws: Vec<Tensor<T>> = Vec::with_capacity(l);
        for _ in 0..l {
            ws.push(Tensor::<T>::zeros(&[r, d, d, r]));
        }
        let add_op = |w: &mut Tensor<T>, a: usize, b: usize, op: &Tensor<T>, c: T| {
            for po in 0..d {
                for pi in 0..d {
                    let cur = w.get(&[a, po, pi, b]).unwrap();
                    let v = op.get(&[po, pi]).unwrap();
                    w.set(&[a, po, pi, b], cur + c * v).unwrap();
                }
            }
        };
        let ident = {
            let mut t = Tensor::<T>::zeros(&[d, d]);
            for i in 0..d {
                t.set(&[i, i], T::one()).unwrap();
            }
            t
        };
        for w in ws.iter_mut() {
            add_op(w, 0, 0, &ident, T::one()); // nothing started yet
            add_op(w, done, done, &ident, T::one()); // finished
        }
        for (t, term) in self.terms.iter().enumerate() {
            match term.ops.as_slice() {
                [(k, a)] => add_op(&mut ws[*k], 0, done, a, term.coeff),
                [(i, a), (j, b)] => {
                    let ch = color_of[&t] + 1;
                    add_op(&mut ws[*i], 0, ch, a, term.coeff);
                    for w in ws.iter_mut().take(*j).skip(i + 1) {
                        // identity pass-through set at most once per color/site
                        if w.get(&[ch, 0, 0, ch]) == Some(T::zero()) {
                            add_op(w, ch, ch, &ident, T::one());
                        }
                    }
                    add_op(&mut ws[*j], ch, done, b, T::one());
                }
                _ => unreachable!("validated in add_term"),
            }
        }
        // Slice boundaries: site 0 keeps row 0; site L−1 keeps column `done`.
        let mut sites: Vec<Tensor<T>> = Vec::with_capacity(l);
        for (k, w) in ws.into_iter().enumerate() {
            let (row_lo, row_n) = if k == 0 { (0, 1) } else { (0, r) };
            let (col, col_n) = if k == l - 1 { (done, 1) } else { (0, r) };
            let mut s = Tensor::<T>::zeros(&[row_n, d, d, col_n]);
            for a in 0..row_n {
                for po in 0..d {
                    for pi in 0..d {
                        for b in 0..col_n {
                            let v = w
                                .get(&[row_lo + a, po, pi, if col_n == 1 { col } else { b }])
                                .unwrap();
                            s.set(&[a, po, pi, b], v).unwrap();
                        }
                    }
                }
            }
            sites.push(s);
        }
        Mpo::from_sites(sites)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::{id2, kron, sm, sp, sx, sz};

    type Terms = Vec<(f64, Vec<(usize, Tensor<f64>)>)>;

    /// ED reference: Σ coeff · (I ⊗ … op_i … ⊗ I ⊗ … op_j … ⊗ I).
    fn ed_hamiltonian(l: usize, terms: &Terms) -> Tensor<f64> {
        let dim = 1usize << l;
        let mut h = Tensor::<f64>::zeros(&[dim, dim]);
        for (c, ops) in terms {
            let mut m = Tensor::from_vec(vec![*c], &[1, 1]).unwrap();
            for site in 0..l {
                let op = ops
                    .iter()
                    .find(|(s, _)| *s == site)
                    .map(|(_, o)| o.clone())
                    .unwrap_or_else(id2);
                m = kron(&m, &op).unwrap();
            }
            h = h.zip_map(&m, |x, y| x + y).unwrap();
        }
        h
    }

    fn heisenberg_terms(l: usize, j: f64) -> Terms {
        let mut terms = Vec::new();
        for i in 0..l - 1 {
            terms.push((j, vec![(i, sz()), (i + 1, sz())]));
            terms.push((0.5 * j, vec![(i, sp()), (i + 1, sm())]));
            terms.push((0.5 * j, vec![(i, sm()), (i + 1, sp())]));
        }
        terms
    }

    fn build_auto(l: usize, terms: &Terms) -> Mpo<f64> {
        let mut am = AutoMpo::<f64>::new(l, 2);
        for (c, ops) in terms {
            let refs: Vec<(usize, &Tensor<f64>)> = ops.iter().map(|(s, o)| (*s, o)).collect();
            am.add_term(*c, &refs).unwrap();
        }
        am.build().unwrap()
    }

    #[test]
    fn heisenberg_mpo_matches_ed_l4_l6_l8() {
        for l in [4usize, 6, 8] {
            let terms = heisenberg_terms(l, 1.0);
            let mpo = build_auto(l, &terms);
            // channel coloring keeps the bond dimension at 5
            assert_eq!(mpo.site(1).shape()[0], 5, "L={l} bond dim");
            let dense = mpo.to_dense().unwrap();
            let ed = ed_hamiltonian(l, &terms);
            assert!(
                (&dense - &ed).norm() < 1e-12 * (1.0 + ed.norm()),
                "L={l} dev {}",
                (&dense - &ed).norm()
            );
        }
    }

    #[test]
    fn tfim_and_long_range_match_ed() {
        let l = 5;
        let mut terms = Vec::new();
        for i in 0..l - 1 {
            terms.push((-1.0, vec![(i, sx()), (i + 1, sx())]));
        }
        for i in 0..l {
            terms.push((-0.7, vec![(i, sz())]));
        }
        // a genuinely long-range pair with identities in between
        terms.push((0.3, vec![(0, sp()), (3, sm())]));
        let mpo = build_auto(l, &terms);
        let dense = mpo.to_dense().unwrap();
        let ed = ed_hamiltonian(l, &terms);
        assert!((&dense - &ed).norm() < 1e-12 * (1.0 + ed.norm()));
    }

    #[test]
    fn expectation_matches_dense_quadratic_form() {
        let l = 5;
        let terms = heisenberg_terms(l, 1.0);
        let mpo = build_auto(l, &terms);
        let psi = Mps::<f64>::random(l, 2, 4, 33).unwrap();
        let e = mpo.expectation(&psi).unwrap();
        let v = psi.to_dense().unwrap();
        let h = mpo.to_dense().unwrap();
        let hv = tn_core::matmul(&h, &v.reshape(&[1 << l, 1]).unwrap()).unwrap();
        let want: f64 = v
            .iter_logical()
            .zip(hv.iter_logical())
            .map(|(a, b)| a * b)
            .sum();
        assert!((e - want).abs() < 1e-10 * (1.0 + want.abs()));
    }

    #[test]
    fn autompo_validation() {
        let mut am = AutoMpo::<f64>::new(4, 2);
        assert!(am.add_term(1.0, &[]).is_err());
        assert!(am.add_term(1.0, &[(0, &sz()), (0, &sz())]).is_err()); // same site
        assert!(am.add_term(1.0, &[(9, &sz())]).is_err()); // out of range
        let bad = Tensor::<f64>::zeros(&[3, 3]);
        assert!(am.add_term(1.0, &[(0, &bad)]).is_err()); // wrong dims
    }
}
