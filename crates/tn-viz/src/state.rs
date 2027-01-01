//! Pure, headless-testable visualizer state: the latest per-bond info and
//! observable traces, updated by applying `DmrgEvent`s.

use tn_alg::{BondUpdate, DmrgEvent};

/// Latest knowledge about one bond of the chain.
#[derive(Debug, Clone)]
pub struct BondInfo {
    pub chi: usize,
    /// Kept Schmidt values, descending, Σs² = 1.
    pub spectrum: Vec<f64>,
    /// Von Neumann entanglement entropy S = −Σ s²·ln s².
    pub entropy: f64,
    pub truncation_err: f64,
    /// (charge, dimension) table — symmetric runs only.
    pub sectors: Option<Vec<(i64, usize)>>,
    /// How many times this bond has been optimized.
    pub updates: usize,
}

/// Entanglement entropy of a normalized Schmidt spectrum.
pub fn entanglement_entropy(spectrum: &[f64]) -> f64 {
    spectrum
        .iter()
        .filter(|&&s| s > 0.0)
        .map(|&s| {
            let p = s * s;
            -p * p.ln()
        })
        .sum()
}

/// Latest per-site knowledge (from the wavefront passing over it).
#[derive(Debug, Clone, Default)]
pub struct SiteInfo {
    pub sz: Option<f64>,
    pub sx: Option<f64>,
    pub updates: usize,
}

/// Canonical role of a site relative to the sweep wavefront.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SiteRole {
    LeftCanonical,
    ActiveCenter,
    RightCanonical,
}

#[derive(Debug, Clone, Default)]
pub struct VizState {
    pub n_sites: usize,
    /// One slot per bond (L−1); None until first optimized.
    pub bonds: Vec<Option<BondInfo>>,
    pub sites: Vec<SiteInfo>,
    /// (bond index, moving_right) of the last update — the sweep wavefront.
    pub active: Option<(usize, bool)>,
    pub sweep: usize,
    /// Energy after every bond update, in order.
    pub energy_trace: Vec<f64>,
    pub sweep_energies: Vec<f64>,
    pub final_energy: Option<f64>,
}

impl VizState {
    pub fn new(n_sites: usize) -> Self {
        VizState {
            n_sites,
            bonds: vec![None; n_sites.saturating_sub(1)],
            sites: vec![SiteInfo::default(); n_sites],
            ..Default::default()
        }
    }

    /// Canonical role of site `i` given the current wavefront position.
    pub fn site_role(&self, i: usize) -> Option<SiteRole> {
        let (k, _) = self.active?;
        Some(if i == k || i == k + 1 {
            SiteRole::ActiveCenter
        } else if i < k {
            SiteRole::LeftCanonical
        } else {
            SiteRole::RightCanonical
        })
    }

    /// (χ_left, χ_right) of site `i` from the adjacent bonds (1 at edges).
    pub fn site_dims(&self, i: usize) -> (usize, usize) {
        let chi = |b: Option<&Option<BondInfo>>| b.and_then(|x| x.as_ref()).map_or(1, |x| x.chi);
        let left = if i == 0 {
            1
        } else {
            chi(self.bonds.get(i - 1))
        };
        (left, chi(self.bonds.get(i)))
    }

    pub fn apply_event(&mut self, ev: &DmrgEvent) {
        match ev {
            DmrgEvent::Bond(BondUpdate {
                sweep,
                bond,
                moving_right,
                energy,
                spectrum,
                truncation_err,
                bond_dim,
                sectors,
                site_sz,
                site_sx,
            }) => {
                self.sweep = *sweep;
                self.active = Some((*bond, *moving_right));
                self.energy_trace.push(*energy);
                for off in [0usize, 1] {
                    if let Some(s) = self.sites.get_mut(*bond + off) {
                        s.sz = site_sz.map(|p| if off == 0 { p.0 } else { p.1 });
                        s.sx = site_sx.map(|p| if off == 0 { p.0 } else { p.1 });
                        s.updates += 1;
                    }
                }
                if let Some(slot) = self.bonds.get_mut(*bond) {
                    let updates = slot.as_ref().map_or(0, |b| b.updates) + 1;
                    *slot = Some(BondInfo {
                        chi: *bond_dim,
                        entropy: entanglement_entropy(spectrum),
                        spectrum: spectrum.clone(),
                        truncation_err: *truncation_err,
                        sectors: sectors.clone(),
                        updates,
                    });
                }
            }
            DmrgEvent::SweepDone { energy, .. } => {
                self.sweep_energies.push(*energy);
            }
            DmrgEvent::Done { energy } => {
                self.final_energy = Some(*energy);
                self.active = None;
            }
        }
    }

    /// |E_k − E_best| convergence trace (best = minimum seen), for the
    /// log-axis plot; zero distances are clamped to `floor`.
    pub fn convergence_trace(&self, floor: f64) -> Vec<[f64; 2]> {
        let best = self
            .energy_trace
            .iter()
            .cloned()
            .fold(f64::INFINITY, f64::min);
        self.energy_trace
            .iter()
            .enumerate()
            .map(|(i, &e)| [i as f64, (e - best).max(floor)])
            .collect()
    }
}

// ---------------------------------------------------------------- iTEBD

/// Events produced by the iTEBD worker (one per full Vidal step).
#[derive(Debug, Clone)]
pub enum ItebdEvent {
    Step {
        step: usize,
        dt: f64,
        /// λ spectra of the A–B and B–A bonds after this step.
        spectra: [Vec<f64>; 2],
        e_per_site: f64,
    },
    Stage {
        dt: f64,
    },
    Done {
        e_per_site: f64,
    },
}

#[derive(Debug, Clone, Default)]
pub struct ItebdState {
    pub step: usize,
    pub dt: f64,
    pub spectra: [Vec<f64>; 2],
    pub entropies: [f64; 2],
    /// (step, S) traces for both bonds.
    pub entropy_traces: [Vec<[f64; 2]>; 2],
    /// (step, e/site).
    pub e_trace: Vec<[f64; 2]>,
    /// Exact reference energy for the chosen model, if known.
    pub reference: Option<f64>,
    pub done: Option<f64>,
}

impl ItebdState {
    pub fn apply_event(&mut self, ev: &ItebdEvent) {
        match ev {
            ItebdEvent::Step {
                step,
                dt,
                spectra,
                e_per_site,
            } => {
                self.step = *step;
                self.dt = *dt;
                for (i, spec) in spectra.iter().enumerate() {
                    self.entropies[i] = entanglement_entropy(spec);
                    self.entropy_traces[i].push([*step as f64, self.entropies[i]]);
                }
                self.spectra = spectra.clone();
                self.e_trace.push([*step as f64, *e_per_site]);
            }
            ItebdEvent::Stage { dt } => self.dt = *dt,
            ItebdEvent::Done { e_per_site } => self.done = Some(*e_per_site),
        }
    }
}

// ---------------------------------------------------------------- iPEPS

pub use tn_alg::Bond as SuBond;

pub const SU_BOND_NAMES: [&str; 4] = ["h_AB", "v_AB", "h_BA", "v_BA"];

pub fn su_bond_index(b: SuBond) -> usize {
    match b {
        SuBond::HAb => 0,
        SuBond::VAb => 1,
        SuBond::HBa => 2,
        SuBond::VBa => 3,
    }
}

/// Events produced by the iPEPS simple-update worker.
#[derive(Debug, Clone)]
pub enum SuEvent {
    Bond {
        cycle: usize,
        bond: SuBond,
        spectrum: Vec<f64>,
    },
    CycleDone {
        cycle: usize,
        lambda_diff: f64,
    },
    /// A CTM energy measurement (on request or at completion).
    Energy {
        cycle: usize,
        e: f64,
    },
    Done {
        cycles: usize,
        converged: bool,
    },
}

#[derive(Debug, Clone, Default)]
pub struct IpepsState {
    pub cycle: usize,
    pub lambdas: [Vec<f64>; 4],
    pub entropies: [f64; 4],
    pub entropy_traces: [Vec<[f64; 2]>; 4],
    /// (cycle, Δλ) — the convergence metric.
    pub diff_trace: Vec<[f64; 2]>,
    /// CTM energy measurements (cycle, e).
    pub energies: Vec<(usize, f64)>,
    pub active: Option<SuBond>,
    pub done: Option<(usize, bool)>,
    /// True while a CTM measurement is running in the worker.
    pub measuring: bool,
}

impl IpepsState {
    pub fn apply_event(&mut self, ev: &SuEvent) {
        match ev {
            SuEvent::Bond {
                cycle,
                bond,
                spectrum,
            } => {
                self.cycle = *cycle;
                self.active = Some(*bond);
                let i = su_bond_index(*bond);
                self.entropies[i] = entanglement_entropy(spectrum);
                self.entropy_traces[i].push([*cycle as f64, self.entropies[i]]);
                self.lambdas[i] = spectrum.clone();
            }
            SuEvent::CycleDone { cycle, lambda_diff } => {
                self.diff_trace.push([*cycle as f64, *lambda_diff]);
            }
            SuEvent::Energy { cycle, e } => {
                self.energies.push((*cycle, *e));
                self.measuring = false;
            }
            SuEvent::Done { cycles, converged } => {
                self.done = Some((*cycles, *converged));
                self.active = None;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bond_ev(bond: usize, spectrum: Vec<f64>, energy: f64) -> DmrgEvent {
        let chi = spectrum.len();
        DmrgEvent::Bond(BondUpdate {
            sweep: 0,
            bond,
            moving_right: true,
            energy,
            spectrum,
            truncation_err: 1e-9,
            bond_dim: chi,
            sectors: Some(vec![(1, 1), (-1, chi - 1)]),
            site_sz: None,
            site_sx: None,
        })
    }

    #[test]
    fn entropy_of_known_spectra() {
        assert!(entanglement_entropy(&[1.0]).abs() < 1e-15);
        let h = std::f64::consts::FRAC_1_SQRT_2;
        let s = entanglement_entropy(&[h, h]);
        assert!((s - 2.0f64.ln()).abs() < 1e-12, "S = {s}");
        assert!(entanglement_entropy(&[1.0, 0.0]).abs() < 1e-15);
    }

    #[test]
    fn apply_event_tracks_bonds_and_traces() {
        let mut st = VizState::new(4);
        assert_eq!(st.bonds.len(), 3);
        let h = std::f64::consts::FRAC_1_SQRT_2;
        st.apply_event(&bond_ev(1, vec![h, h], -1.0));
        assert_eq!(st.active, Some((1, true)));
        let b = st.bonds[1].as_ref().unwrap();
        assert_eq!(b.chi, 2);
        assert!((b.entropy - 2.0f64.ln()).abs() < 1e-12);
        assert_eq!(b.updates, 1);
        assert_eq!(b.sectors.as_ref().unwrap().len(), 2);

        st.apply_event(&bond_ev(1, vec![1.0], -1.5));
        assert_eq!(st.bonds[1].as_ref().unwrap().updates, 2);
        assert_eq!(st.energy_trace, vec![-1.0, -1.5]);

        st.apply_event(&DmrgEvent::SweepDone {
            sweep: 0,
            energy: -1.5,
        });
        st.apply_event(&DmrgEvent::Done { energy: -1.5 });
        assert_eq!(st.sweep_energies, vec![-1.5]);
        assert_eq!(st.final_energy, Some(-1.5));
        assert_eq!(st.active, None);

        let conv = st.convergence_trace(1e-16);
        assert_eq!(conv.len(), 2);
        assert!((conv[0][1] - 0.5).abs() < 1e-12);
        assert_eq!(conv[1][1], 1e-16);
    }

    #[test]
    fn site_records_roles_and_dims() {
        let mut st = VizState::new(4);
        let mut ev = bond_ev(1, vec![1.0], -1.0);
        if let DmrgEvent::Bond(b) = &mut ev {
            b.site_sz = Some((0.4, -0.4));
            b.site_sx = None;
        }
        st.apply_event(&ev);
        assert_eq!(st.sites[1].sz, Some(0.4));
        assert_eq!(st.sites[2].sz, Some(-0.4));
        assert_eq!(st.sites[1].updates, 1);
        assert_eq!(st.site_role(0), Some(SiteRole::LeftCanonical));
        assert_eq!(st.site_role(1), Some(SiteRole::ActiveCenter));
        assert_eq!(st.site_role(3), Some(SiteRole::RightCanonical));
        // bond 1 has chi 1; edges default to 1
        assert_eq!(st.site_dims(1), (1, 1));
        assert_eq!(st.site_dims(0), (1, 1));
    }

    #[test]
    fn itebd_state_tracks_traces() {
        let mut st = ItebdState::default();
        let h = std::f64::consts::FRAC_1_SQRT_2;
        st.apply_event(&ItebdEvent::Step {
            step: 0,
            dt: 0.1,
            spectra: [vec![1.0], vec![h, h]],
            e_per_site: -1.2,
        });
        assert!((st.entropies[1] - 2.0f64.ln()).abs() < 1e-12);
        assert!(st.entropies[0].abs() < 1e-15);
        assert_eq!(st.e_trace.len(), 1);
        st.apply_event(&ItebdEvent::Done { e_per_site: -1.27 });
        assert_eq!(st.done, Some(-1.27));
    }

    #[test]
    fn ipeps_state_tracks_bonds_and_measurements() {
        let mut st = IpepsState::default();
        st.apply_event(&SuEvent::Bond {
            cycle: 3,
            bond: SuBond::VBa,
            spectrum: vec![1.0, 0.5],
        });
        assert_eq!(st.active, Some(SuBond::VBa));
        assert!(st.entropies[3] > 0.0);
        st.apply_event(&SuEvent::CycleDone {
            cycle: 3,
            lambda_diff: 1e-4,
        });
        st.measuring = true;
        st.apply_event(&SuEvent::Energy { cycle: 3, e: -0.65 });
        assert!(!st.measuring);
        assert_eq!(st.energies, vec![(3, -0.65)]);
        st.apply_event(&SuEvent::Done {
            cycles: 4,
            converged: true,
        });
        assert_eq!(st.done, Some((4, true)));
        assert_eq!(st.active, None);
    }
}
