# Visualizer: watching algorithms run

`tn-viz` is a native desktop window (egui, CPU-friendly OpenGL) that
animates tensor-network algorithms live instead of printing numbers.
Three tabs: **DMRG** (finite chain), **iTEBD** (infinite chain), and
**iPEPS SU** (2D checkerboard).

```sh
cargo run --release -p tn-viz
```

(The binary needs a display; on a headless box build it with
`cargo build --release -p tn-viz` and run it where a window can open.)

## The geometry canvas

Every tab's central canvas supports **drag to pan, scroll to zoom**
("reset view" restores the fit), and carries a colorbar legend: bond
*color* is a sequential ramp over that bond's entanglement entropy,
bond *width* tracks log χ, and the orange accent marks what the
algorithm is doing right now (the DMRG sweep wavefront with its
direction arrow, the iTEBD gate pulse, the iPEPS phase being gated).

- **DMRG** — hover a *bond* for χ, S, truncation error, Schmidt values
  and (on the U(1) run) the charge-sector table; hover a *site* for its
  local dims χl × d × χr, canonical role relative to the wavefront,
  update count, and the live ⟨Sz⟩/⟨Sx⟩ read off the optimized two-site
  wavefunction. Site fill is tinted by ⟨Sz⟩ (diverging blue/orange).
  Click a bond to pin its spectrum; the middle plot toggles between the
  S(bond) profile and the ⟨Sz⟩(site) profile.
- **iTEBD** — the repeating Γ_A–λ–Γ_B unit cell (edges faded to suggest
  infinity); hover either bond TYPE for its λ spectrum; the energy plot
  carries the exact reference as a dashed line (−4/π for critical TFIM,
  1/4 − ln 2 for Heisenberg).
- **iPEPS SU** — the checkerboard with all four inequivalent bonds
  (h_AB, v_AB, h_BA, v_BA); hover for the λ table. CTM energy is never
  computed in the hot loop: press **⚖ measure energy (CTM)** to run a
  measurement between cycles (and one always runs at completion),
  reported against the variPEPS reference.

## Controls

Play / pause / single-step / events-per-second pace the algorithm
itself — the observer callback inside the driver blocks on these, so
pause freezes the algorithm mid-sweep. Model, size, and χ sliders
restart the run. Keyboard: **space** play/pause, **n** step, **r**
restart, **e** export. The top bar has a light/dark theme switch.

## Export

**💾 export** (or `e`) writes a snapshot of the current step to
`tn-viz-exports/<algo>-<timestamp>/`: `convergence.csv`, `profile.csv`
(per-bond S/χ/truncation/sectors), `spectra.csv` (every bond's full
spectrum), `metadata.json`, plus publication-style vector plots
(`convergence.svg`, `profile.svg`, `spectrum.svg` for the pinned bond).
Pause first if you want a snapshot at an exact step.

## How it works

The DMRG drivers in `tn-alg` accept an observer
(`Dmrg::run_observed` / `SymDmrg::run_observed`) that receives a
`DmrgEvent` per bond optimization — energy, kept spectrum, truncation
error, sector table, and the active sites' ⟨Sz⟩/⟨Sx⟩. Returning
`false` aborts the run cleanly. The iTEBD and iPEPS tabs need no
special hooks at all: their workers compose the public `ITebd::step`
and `IpepsSu::su_step` APIs directly. Each tab runs its algorithm on a
worker thread and feeds events through a bounded channel at your chosen
pace; the same event streams are usable headlessly for structured
logging (see `crates/tn-alg/tests/observer_events.rs` and the
`crates/tn-viz/src/state.rs` tests).
