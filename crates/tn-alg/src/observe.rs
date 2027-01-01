//! Observer events for algorithm drivers (MV1): a driver with an observer
//! emits one event per elementary update, giving UIs and loggers a live,
//! structured view of the run. A BLOCKING observer callback is the pacing
//! mechanism for animation; returning `false` aborts the run cleanly.

/// One optimized bond during a DMRG sweep.
#[derive(Debug, Clone)]
pub struct BondUpdate {
    pub sweep: usize,
    /// Bond index k (between sites k and k+1).
    pub bond: usize,
    pub moving_right: bool,
    /// Lanczos ground energy of the effective 2-site problem.
    pub energy: f64,
    /// Kept Schmidt spectrum, renormalized to Σs² = 1.
    pub spectrum: Vec<f64>,
    /// Relative 2-norm truncation error of this SVD.
    pub truncation_err: f64,
    /// χ actually kept on this bond.
    pub bond_dim: usize,
    /// (charge, dimension) per sector — symmetric runs only.
    pub sectors: Option<Vec<(i64, usize)>>,
    /// ⟨Sz⟩ of the two active sites (d = 2 runs).
    pub site_sz: Option<(f64, f64)>,
    /// ⟨Sx⟩ of the two active sites (dense d = 2 runs; None in a fixed
    /// U(1) sector, where it is identically zero).
    pub site_sx: Option<(f64, f64)>,
}

/// Event stream of a DMRG run.
#[derive(Debug, Clone)]
pub enum DmrgEvent {
    Bond(BondUpdate),
    SweepDone { sweep: usize, energy: f64 },
    Done { energy: f64 },
}
