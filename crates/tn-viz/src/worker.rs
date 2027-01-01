//! Algorithm worker threads + animation pacing. Each observer/loop sends
//! events over a channel and then blocks on the pacing gate — so the UI's
//! play/pause/step/speed controls directly pace the algorithm.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, SyncSender, sync_channel};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

use tn_alg::ctmrg::CtmConfig;
use tn_alg::ops::{kron, sm, sp, sx, sz};
use tn_alg::tebd::two_site_gate;
use tn_alg::{
    AutoMpo, Dmrg, DmrgConfig, DmrgEvent, ITebd, ITebdState, IpepsSu, Mps, SU_CYCLE, SymDmrg,
    SymMps, heisenberg_rotated_bond, symmetrize_mpo,
};
use tn_core::Tensor;

use crate::state::{ItebdEvent, SuEvent, su_bond_index};

/// Which Hamiltonian + arm to run (DMRG tab).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Model {
    /// Transverse-field Ising −Σ σᶻσᶻ − g Σ σˣ (Pauli convention).
    Tfim { g: f64 },
    /// Spin-½ Heisenberg, dense arm.
    Heisenberg,
    /// Spin-½ Heisenberg, U(1)-symmetric arm (charge sectors on bonds).
    HeisenbergU1,
}

#[derive(Debug, Clone, Copy)]
pub struct RunSpec {
    pub model: Model,
    pub n_sites: usize,
    pub max_bond_dim: usize,
    pub num_sweeps: usize,
    pub seed: u64,
}

impl Default for RunSpec {
    fn default() -> Self {
        RunSpec {
            model: Model::Heisenberg,
            n_sites: 24,
            max_bond_dim: 32,
            num_sweeps: 12,
            seed: 1,
        }
    }
}

#[derive(Debug)]
struct PaceInner {
    playing: bool,
    /// Single-step budget granted while paused.
    steps: u32,
    /// Delay between events while playing (animation speed).
    delay: Duration,
}

/// Shared pacing gate: the worker blocks in `gate()`, the UI flips the
/// controls. Dropping to `abort` unblocks immediately.
#[derive(Debug)]
pub struct Pacing {
    inner: Mutex<PaceInner>,
    cv: Condvar,
    abort: AtomicBool,
}

impl Pacing {
    pub fn new(playing: bool, events_per_sec: f64) -> Self {
        Pacing {
            inner: Mutex::new(PaceInner {
                playing,
                steps: 0,
                delay: Self::delay_of(events_per_sec),
            }),
            cv: Condvar::new(),
            abort: AtomicBool::new(false),
        }
    }

    fn delay_of(events_per_sec: f64) -> Duration {
        Duration::from_secs_f64(1.0 / events_per_sec.clamp(0.5, 10_000.0))
    }

    pub fn set_playing(&self, on: bool) {
        self.inner.lock().unwrap().playing = on;
        self.cv.notify_all();
    }

    pub fn step(&self) {
        self.inner.lock().unwrap().steps += 1;
        self.cv.notify_all();
    }

    pub fn set_speed(&self, events_per_sec: f64) {
        self.inner.lock().unwrap().delay = Self::delay_of(events_per_sec);
        self.cv.notify_all();
    }

    pub fn abort(&self) {
        self.abort.store(true, Ordering::SeqCst);
        self.cv.notify_all();
    }

    pub fn aborted(&self) -> bool {
        self.abort.load(Ordering::SeqCst)
    }

    /// Block until the next event may fire. Returns false on abort.
    pub fn gate(&self) -> bool {
        let mut inner = self.inner.lock().unwrap();
        loop {
            if self.aborted() {
                return false;
            }
            if inner.steps > 0 {
                inner.steps -= 1;
                return true;
            }
            if inner.playing {
                // pace by the configured delay, staying abort-responsive
                let delay = inner.delay;
                let (guard, _timeout) = self.cv.wait_timeout(inner, delay).unwrap();
                inner = guard;
                if self.aborted() {
                    return false;
                }
                if inner.playing || inner.steps > 0 {
                    if inner.steps > 0 {
                        inner.steps -= 1;
                    }
                    return true;
                }
                continue; // paused while sleeping
            }
            inner = self.cv.wait(inner).unwrap();
        }
    }
}

/// Handle to a running algorithm worker (generic over its event type).
pub struct AlgoWorker<E> {
    pub rx: Receiver<E>,
    pub pacing: Arc<Pacing>,
    handle: Option<std::thread::JoinHandle<()>>,
}

impl<E: Send + 'static> AlgoWorker<E> {
    fn spawn_with(
        pacing: Arc<Pacing>,
        body: impl FnOnce(SyncSender<E>, Arc<Pacing>) + Send + 'static,
    ) -> Self {
        let (tx, rx) = sync_channel::<E>(64);
        let p = pacing.clone();
        let handle = std::thread::spawn(move || body(tx, p));
        AlgoWorker {
            rx,
            pacing,
            handle: Some(handle),
        }
    }
}

impl<E> AlgoWorker<E> {
    /// Signal abort and join. The worker may be BLOCKED in `send` on a
    /// full channel (the UI stopped draining, e.g. on window close) —
    /// `abort` cannot wake that, so keep draining the channel until the
    /// thread actually exits. Joining without draining deadlocks.
    pub fn stop(&mut self) {
        self.pacing.abort();
        if let Some(h) = self.handle.take() {
            while !h.is_finished() {
                while self.rx.try_recv().is_ok() {}
                std::thread::sleep(Duration::from_millis(1));
            }
            let _ = h.join();
        }
    }
}

impl<E> Drop for AlgoWorker<E> {
    fn drop(&mut self) {
        self.stop();
    }
}

pub type Worker = AlgoWorker<DmrgEvent>;

/// Spawn a DMRG run (dense or symmetric per `spec.model`).
pub fn spawn_dmrg(spec: RunSpec, pacing: Arc<Pacing>) -> Worker {
    AlgoWorker::spawn_with(pacing, move |tx, p| run_dmrg(spec, tx, p))
}

fn run_dmrg(spec: RunSpec, tx: SyncSender<DmrgEvent>, pacing: Arc<Pacing>) {
    let cfg = DmrgConfig {
        max_bond_dim: spec.max_bond_dim,
        num_sweeps: spec.num_sweeps,
        convergence_tol: 1e-12,
        ..Default::default()
    };
    let l = spec.n_sites;
    let mut obs = |ev: DmrgEvent| -> bool { tx.send(ev).is_ok() && pacing.gate() };

    let result = match spec.model {
        Model::Tfim { g } => build_tfim(l, g).build().and_then(|mpo| {
            let psi0 = Mps::<f64>::random(l, 2, spec.max_bond_dim, spec.seed)?;
            Dmrg::run_observed(&mpo, &psi0, &cfg, &mut obs).map(|_| ())
        }),
        Model::Heisenberg => build_heisenberg(l).build().and_then(|mpo| {
            let psi0 = Mps::<f64>::random(l, 2, spec.max_bond_dim, spec.seed)?;
            Dmrg::run_observed(&mpo, &psi0, &cfg, &mut obs).map(|_| ())
        }),
        Model::HeisenbergU1 => build_heisenberg(l).build().and_then(|mpo| {
            let sym_mpo = symmetrize_mpo(&mpo, &[1, -1], 1e-12)?;
            let neel: Vec<usize> = (0..l).map(|i| i % 2).collect();
            let psi0 = SymMps::<f64>::product_state(&[1, -1], &neel)?;
            SymDmrg::run_observed(&sym_mpo, &psi0, &cfg, &mut obs).map(|_| ())
        }),
    };
    if let Err(e) = result {
        eprintln!("tn-viz worker: DMRG run failed: {e:?}");
    }
}

fn build_heisenberg(l: usize) -> AutoMpo<f64> {
    let mut h = AutoMpo::<f64>::new(l, 2);
    for i in 0..l - 1 {
        h.add_term(1.0, &[(i, &sz()), (i + 1, &sz())]).unwrap();
        h.add_term(0.5, &[(i, &sp()), (i + 1, &sm())]).unwrap();
        h.add_term(0.5, &[(i, &sm()), (i + 1, &sp())]).unwrap();
    }
    h
}

fn build_tfim(l: usize, g: f64) -> AutoMpo<f64> {
    let mut h = AutoMpo::<f64>::new(l, 2);
    for i in 0..l - 1 {
        // −σᶻσᶻ = −4·SzSz
        h.add_term(-4.0, &[(i, &sz()), (i + 1, &sz())]).unwrap();
    }
    for i in 0..l {
        // −g·σˣ = −2g·Sx
        h.add_term(-2.0 * g, &[(i, &sx())]).unwrap();
    }
    h
}

// ---------------------------------------------------------------- iTEBD

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ItebdModel {
    /// Critical-line TFIM (Pauli): −σˣσˣ − (g/2)(σᶻ⊗1 + 1⊗σᶻ) per bond.
    Tfim {
        g: f64,
    },
    Heisenberg,
}

#[derive(Debug, Clone, Copy)]
pub struct ItebdSpec {
    pub model: ItebdModel,
    pub max_bond_dim: usize,
}

impl Default for ItebdSpec {
    fn default() -> Self {
        ItebdSpec {
            model: ItebdModel::Tfim { g: 1.0 },
            max_bond_dim: 16,
        }
    }
}

impl ItebdSpec {
    /// Exact reference energy per site, when known in closed form.
    pub fn reference(&self) -> Option<f64> {
        match self.model {
            ItebdModel::Tfim { g } if (g - 1.0).abs() < 1e-12 => Some(-4.0 / std::f64::consts::PI),
            ItebdModel::Heisenberg => Some(0.25 - std::f64::consts::LN_2),
            _ => None,
        }
    }

    fn bond_h(&self) -> Tensor<f64> {
        match self.model {
            ItebdModel::Tfim { g } => {
                let x = Tensor::from_vec(vec![0.0, 1.0, 1.0, 0.0], &[2, 2]).unwrap();
                let z = Tensor::from_vec(vec![1.0, 0.0, 0.0, -1.0], &[2, 2]).unwrap();
                let i2 = Tensor::from_vec(vec![1.0, 0.0, 0.0, 1.0], &[2, 2]).unwrap();
                let xx = kron(&x, &x).unwrap().scale(-1.0);
                let zi = kron(&z, &i2).unwrap().scale(-g / 2.0);
                let iz = kron(&i2, &z).unwrap().scale(-g / 2.0);
                &(&xx + &zi) + &iz
            }
            ItebdModel::Heisenberg => {
                let mut h = kron(&sz(), &sz()).unwrap();
                h = &h + &kron(&sp(), &sm()).unwrap().scale(0.5);
                &h + &kron(&sm(), &sp()).unwrap().scale(0.5)
            }
        }
    }
}

/// The imaginary-time dt schedule (from the M14 iTEBD AC).
pub const ITEBD_SCHEDULE: [(f64, usize); 5] = [
    (0.1, 500),
    (0.05, 200),
    (0.02, 250),
    (0.01, 300),
    (0.005, 400),
];

/// Spawn an iTEBD ground-state search, one event per Vidal step.
pub fn spawn_itebd(spec: ItebdSpec, pacing: Arc<Pacing>) -> AlgoWorker<ItebdEvent> {
    AlgoWorker::spawn_with(pacing, move |tx, p| run_itebd(spec, tx, p))
}

fn run_itebd(spec: ItebdSpec, tx: SyncSender<ItebdEvent>, pacing: Arc<Pacing>) {
    use tn_linalg::TruncationSpec;
    let h = spec.bond_h();
    let trunc = TruncationSpec {
        max_singular_values: Some(spec.max_bond_dim),
        max_truncation_err: None,
        normalize: false,
    };
    let mut st = match ITebdState::<f64>::product(2, [0, 0]) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("tn-viz worker: iTEBD init failed: {e:?}");
            return;
        }
    };
    let mut step = 0usize;
    let mut last_e = 0.0;
    'outer: for (dt, n) in ITEBD_SCHEDULE {
        if tx.send(ItebdEvent::Stage { dt }).is_err() {
            return;
        }
        let gate = match two_site_gate(&h, -dt) {
            Ok(g) => g,
            Err(e) => {
                eprintln!("tn-viz worker: gate build failed: {e:?}");
                return;
            }
        };
        for _ in 0..n {
            if ITebd::step(&mut st, &gate, &trunc).is_err() {
                break 'outer;
            }
            let e = st.energy_per_site(&h).unwrap_or(f64::NAN);
            last_e = e;
            let ev = ItebdEvent::Step {
                step,
                dt,
                spectra: [st.lambdas[0].clone(), st.lambdas[1].clone()],
                e_per_site: e,
            };
            step += 1;
            if !(tx.send(ev).is_ok() && pacing.gate()) {
                return;
            }
        }
    }
    let _ = tx.send(ItebdEvent::Done { e_per_site: last_e });
}

// ---------------------------------------------------------------- iPEPS

#[derive(Debug, Clone, Copy)]
pub struct IpepsSpec {
    pub d_bond: usize,
    pub chi_ctm: usize,
    pub dt: f64,
    pub max_cycles: usize,
    pub tol: f64,
    pub seed: u64,
}

impl Default for IpepsSpec {
    fn default() -> Self {
        IpepsSpec {
            d_bond: 2,
            chi_ctm: 16,
            dt: 0.05,
            max_cycles: 600,
            tol: 1e-11,
            seed: 7,
        }
    }
}

/// iPEPS worker handle: the base worker plus the CTM-measure request flag.
pub struct IpepsWorker {
    pub w: AlgoWorker<SuEvent>,
    pub measure: Arc<AtomicBool>,
}

impl IpepsWorker {
    pub fn request_measure(&self) {
        self.measure.store(true, Ordering::SeqCst);
    }
}

/// Spawn a rotated-Heisenberg simple-update run. CTM energies are
/// computed only when requested (flag, checked between cycles) and once
/// at completion.
pub fn spawn_ipeps(spec: IpepsSpec, pacing: Arc<Pacing>) -> IpepsWorker {
    let measure = Arc::new(AtomicBool::new(false));
    let m = measure.clone();
    let w = AlgoWorker::spawn_with(pacing, move |tx, p| run_ipeps(spec, tx, p, m));
    IpepsWorker { w, measure }
}

fn run_ipeps(
    spec: IpepsSpec,
    tx: SyncSender<SuEvent>,
    pacing: Arc<Pacing>,
    measure: Arc<AtomicBool>,
) {
    let h = heisenberg_rotated_bond();
    let gate = match two_site_gate(&h, -spec.dt) {
        Ok(g) => g,
        Err(e) => {
            eprintln!("tn-viz worker: iPEPS gate failed: {e:?}");
            return;
        }
    };
    let e_gate = h.reshape(&[2, 2, 2, 2]).unwrap();
    let ctm_cfg = CtmConfig {
        chi: spec.chi_ctm,
        max_iter: 400,
        conv_tol: 1e-10,
        ..Default::default()
    };
    let mut su = match IpepsSu::<f64>::low_entanglement(spec.d_bond, 2, 0, 0.1, spec.seed) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("tn-viz worker: iPEPS init failed: {e:?}");
            return;
        }
    };
    let snapshot = |s: &IpepsSu<f64>| -> [Vec<f64>; 4] {
        [
            s.h_ab.clone(),
            s.v_ab.clone(),
            s.h_ba.clone(),
            s.v_ba.clone(),
        ]
    };
    let mut prev = snapshot(&su);
    let mut converged = false;
    let mut cycles_run = 0usize;
    'outer: for cycle in 0..spec.max_cycles {
        for b in SU_CYCLE {
            if su.su_step(b, &gate, spec.d_bond).is_err() {
                break 'outer;
            }
            let lam = &snapshot(&su)[su_bond_index(b)];
            let ev = SuEvent::Bond {
                cycle,
                bond: b,
                spectrum: lam.clone(),
            };
            if !(tx.send(ev).is_ok() && pacing.gate()) {
                return;
            }
        }
        cycles_run = cycle + 1;
        let now = snapshot(&su);
        let mut diff = 0.0f64;
        for (a, b) in prev.iter().zip(now.iter()) {
            let n = a.len().max(b.len());
            for i in 0..n {
                let x = a.get(i).cloned().unwrap_or(0.0);
                let y = b.get(i).cloned().unwrap_or(0.0);
                diff = diff.max((x - y).abs());
            }
        }
        prev = now;
        if tx
            .send(SuEvent::CycleDone {
                cycle,
                lambda_diff: diff,
            })
            .is_err()
        {
            return;
        }
        if measure.swap(false, Ordering::SeqCst) {
            if let Ok((e, _info)) = su.ctm_energy(true, &e_gate, &ctm_cfg) {
                if tx.send(SuEvent::Energy { cycle, e }).is_err() {
                    return;
                }
            }
        }
        if diff < spec.tol {
            converged = true;
            break;
        }
        if pacing.aborted() {
            return;
        }
    }
    // final CTM measurement (skipped when closing/restarting)
    if pacing.aborted() {
        return;
    }
    if let Ok((e, _info)) = su.ctm_energy(true, &e_gate, &ctm_cfg) {
        let _ = tx.send(SuEvent::Energy {
            cycle: cycles_run,
            e,
        });
    }
    let _ = tx.send(SuEvent::Done {
        cycles: cycles_run,
        converged,
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn worker_streams_a_full_run_when_unpaced() {
        let pacing = Arc::new(Pacing::new(true, 10_000.0));
        let spec = RunSpec {
            model: Model::Tfim { g: 1.0 },
            n_sites: 6,
            max_bond_dim: 8,
            num_sweeps: 3,
            seed: 2,
        };
        let w = spawn_dmrg(spec, pacing);
        let events: Vec<_> = w.rx.iter().collect();
        assert!(matches!(events.last(), Some(DmrgEvent::Done { .. })));
        let bonds = events
            .iter()
            .filter(|e| matches!(e, DmrgEvent::Bond(_)))
            .count();
        assert!(bonds >= 2 * (spec.n_sites - 1), "bonds = {bonds}");
    }

    #[test]
    fn symmetric_worker_reports_sectors() {
        let pacing = Arc::new(Pacing::new(true, 10_000.0));
        let spec = RunSpec {
            model: Model::HeisenbergU1,
            n_sites: 8,
            max_bond_dim: 8,
            num_sweeps: 2,
            seed: 1,
        };
        let w = spawn_dmrg(spec, pacing);
        let saw_sectors = w.rx.iter().any(
            |e| matches!(e, DmrgEvent::Bond(b) if b.sectors.as_ref().is_some_and(|s| s.len() > 1)),
        );
        assert!(saw_sectors);
    }

    #[test]
    fn paused_gate_blocks_until_step_and_abort_unblocks() {
        let pacing = Arc::new(Pacing::new(false, 100.0));
        let spec = RunSpec {
            model: Model::Tfim { g: 1.0 },
            n_sites: 4,
            max_bond_dim: 4,
            num_sweeps: 2,
            seed: 3,
        };
        let mut w = spawn_dmrg(spec, pacing.clone());
        let first = w.rx.recv_timeout(Duration::from_secs(5));
        assert!(first.is_ok(), "first event must arrive");
        assert!(
            w.rx.recv_timeout(Duration::from_millis(150)).is_err(),
            "paused worker must not emit"
        );
        pacing.step();
        assert!(w.rx.recv_timeout(Duration::from_secs(5)).is_ok());
        assert!(w.rx.recv_timeout(Duration::from_millis(150)).is_err());
        pacing.abort();
        while w.rx.recv_timeout(Duration::from_secs(5)).is_ok() {}
        w.stop();
    }

    #[test]
    fn stop_does_not_deadlock_when_channel_is_full() {
        // Reproduces the close-hang: a fast unpaced worker fills the
        // bounded channel while nobody drains, then blocks in `send`.
        // `stop()` must still return (the old drain-free join deadlocked).
        let pacing = Arc::new(Pacing::new(true, 10_000.0));
        let spec = RunSpec {
            model: Model::Heisenberg,
            n_sites: 10,
            max_bond_dim: 16,
            num_sweeps: 50,
            seed: 1,
        };
        let mut w = spawn_dmrg(spec, pacing);
        std::thread::sleep(Duration::from_millis(300)); // channel fills (64 slots)
        let (done_tx, done_rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            w.stop();
            let _ = done_tx.send(());
        });
        assert!(
            done_rx.recv_timeout(Duration::from_secs(10)).is_ok(),
            "stop() deadlocked with a full channel"
        );
    }

    #[test]
    fn itebd_worker_streams_steps_and_energy() {
        let pacing = Arc::new(Pacing::new(true, 10_000.0));
        let spec = ItebdSpec {
            model: ItebdModel::Heisenberg,
            max_bond_dim: 4,
        };
        let w = spawn_itebd(spec, pacing.clone());
        let mut steps = 0;
        for ev in w.rx.iter() {
            if let crate::state::ItebdEvent::Step { e_per_site, .. } = ev {
                steps += 1;
                assert!(e_per_site.is_finite());
                if steps > 40 {
                    pacing.abort();
                }
            }
        }
        assert!(steps > 40);
    }

    #[test]
    fn ipeps_worker_measures_on_request_and_at_done() {
        let pacing = Arc::new(Pacing::new(true, 10_000.0));
        let spec = IpepsSpec {
            d_bond: 2,
            chi_ctm: 8,
            dt: 0.05,
            max_cycles: 40,
            tol: 1e-9,
            seed: 7,
        };
        let w = spawn_ipeps(spec, pacing);
        w.request_measure();
        let events: Vec<_> = w.w.rx.iter().collect();
        let energies = events
            .iter()
            .filter(|e| matches!(e, SuEvent::Energy { .. }))
            .count();
        assert!(
            energies >= 2,
            "expected on-request + final measurement, got {energies}"
        );
        assert!(matches!(events.last(), Some(SuEvent::Done { .. })));
        for ev in &events {
            if let SuEvent::Energy { e, .. } = ev {
                assert!((*e + 0.6).abs() < 0.2, "implausible energy {e}");
            }
        }
    }
}
