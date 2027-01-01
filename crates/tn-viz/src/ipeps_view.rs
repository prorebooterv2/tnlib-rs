//! iPEPS simple-update tab: checkerboard cell, 4-phase bond animation,
//! λ tooltips, on-demand CTM energy measurement.

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use eframe::egui::{self, Align2, FontId, Rect, Sense, Stroke, StrokeKind, Ui, pos2, vec2};
use egui_plot::{Line, Plot, PlotPoints, Points};

use crate::app::AlgoView;
use crate::export::{Series, Snapshot, write_snapshot};
use crate::state::{IpepsState, SU_BOND_NAMES, entanglement_entropy, su_bond_index};
use crate::ui::{colorbar, palette, scene_canvas, seq_color};
use crate::worker::{IpepsSpec, IpepsWorker, Pacing, spawn_ipeps};

pub struct IpepsView {
    spec: IpepsSpec,
    playing: bool,
    speed: f64,
    worker: Option<IpepsWorker>,
    state: IpepsState,
    running: bool,
    /// Selected bond TYPE (0..4).
    pinned: Option<usize>,
    hovered: Option<usize>,
    scene_rect: Rect,
    reset_view: bool,
    started: Instant,
    last_export: Option<PathBuf>,
}

impl Default for IpepsView {
    fn default() -> Self {
        IpepsView {
            spec: IpepsSpec::default(),
            playing: true,
            speed: 60.0,
            worker: None,
            state: IpepsState::default(),
            running: false,
            pinned: None,
            hovered: None,
            scene_rect: Rect::ZERO,
            reset_view: false,
            started: Instant::now(),
            last_export: None,
        }
    }
}

impl IpepsView {
    fn restart(&mut self) {
        if let Some(w) = &mut self.worker {
            w.w.stop();
        }
        self.state = IpepsState::default();
        self.pinned = None;
        self.reset_view = true;
        self.started = Instant::now();
        let pacing = Arc::new(Pacing::new(self.playing, self.speed));
        self.worker = Some(spawn_ipeps(self.spec, pacing));
        self.running = true;
    }

    fn snapshot(&self) -> Snapshot<'_> {
        let conv = Series {
            name: "Δλ per cycle",
            points: self
                .state
                .diff_trace
                .iter()
                .map(|[x, y]| [*x, y.max(1e-16).log10()])
                .collect(),
        };
        let profile: Vec<_> = (0..4)
            .map(|i| {
                (
                    i,
                    self.state.entropies[i],
                    self.state.lambdas[i].len(),
                    0.0,
                    SU_BOND_NAMES[i].to_string(),
                )
            })
            .collect();
        let spectra: Vec<_> = (0..4)
            .flat_map(|i| {
                self.state.lambdas[i]
                    .iter()
                    .enumerate()
                    .map(move |(j, s)| (i, j, *s))
                    .collect::<Vec<_>>()
            })
            .collect();
        let sel = self
            .pinned
            .or(self.hovered)
            .map(|i| (i, self.state.lambdas[i].clone()));
        Snapshot {
            algo: "ipeps-su",
            metadata: vec![
                (
                    "algorithm",
                    "iPEPS simple update (rotated Heisenberg)".into(),
                ),
                ("D", self.spec.d_bond.to_string()),
                ("chi_ctm", self.spec.chi_ctm.to_string()),
                ("dt", self.spec.dt.to_string()),
                ("cycle", self.state.cycle.to_string()),
                (
                    "last_ctm_energy",
                    self.state
                        .energies
                        .last()
                        .map_or("none".into(), |(_, e)| e.to_string()),
                ),
            ],
            convergence: (conv, "cycle", "log10 Δλ"),
            profile,
            spectra,
            selected_spectrum: sel,
        }
    }
}

impl AlgoView for IpepsView {
    fn tick(&mut self) {
        if self.worker.is_none() {
            self.restart();
        }
        if let Some(w) = &self.worker {
            while let Ok(ev) = w.w.rx.try_recv() {
                self.state.apply_event(&ev);
            }
        }
        if self.state.done.is_some() {
            self.running = false;
        }
    }

    fn running(&self) -> bool {
        self.running
    }

    fn toggle_play(&mut self) {
        self.playing = !self.playing;
        if let Some(w) = &self.worker {
            w.w.pacing.set_playing(self.playing);
        }
    }

    fn step_once(&mut self) {
        if let Some(w) = &self.worker {
            w.w.pacing.step();
        }
    }

    fn restart_now(&mut self) {
        self.restart();
    }

    fn export_now(&mut self) -> Option<PathBuf> {
        let dir = write_snapshot(std::path::Path::new("tn-viz-exports"), &self.snapshot()).ok()?;
        self.last_export = Some(dir.clone());
        Some(dir)
    }

    fn controls(&mut self, ui: &mut Ui) {
        let mut restart = false;
        ui.horizontal_wrapped(|ui| {
            ui.label("Heisenberg (sublattice-rotated)");
            restart |= ui
                .add(egui::Slider::new(&mut self.spec.d_bond, 2..=4).text("D"))
                .drag_stopped();
            restart |= ui
                .add(egui::Slider::new(&mut self.spec.chi_ctm, 8..=32).text("χ_CTM"))
                .drag_stopped();
            ui.separator();
            let label = if self.playing {
                "⏸ pause"
            } else {
                "▶ play"
            };
            if ui.button(label).clicked() {
                self.toggle_play();
            }
            if ui.button("⏭ step").clicked() {
                self.step_once();
            }
            if ui
                .add(
                    egui::Slider::new(&mut self.speed, 1.0..=2000.0)
                        .logarithmic(true)
                        .text("events/s"),
                )
                .changed()
            {
                if let Some(w) = &self.worker {
                    w.w.pacing.set_speed(self.speed);
                }
            }
            if ui.button("⟳ restart").clicked() {
                restart = true;
            }
            let measure = ui.add_enabled(
                !self.state.measuring && self.running,
                egui::Button::new("⚖ measure energy (CTM)"),
            );
            if measure.clicked() {
                if let Some(w) = &self.worker {
                    w.request_measure();
                    self.state.measuring = true;
                }
            }
            if self.state.measuring {
                ui.spinner();
            }
            if ui.button("💾 export").clicked() {
                self.export_now();
            }
            if ui.button("⌂ reset view").clicked() {
                self.reset_view = true;
            }
        });
        if restart {
            self.restart();
        }

        ui.horizontal(|ui| {
            let status = if let Some((cycles, conv)) = self.state.done {
                format!("DONE — {cycles} cycles, converged = {conv}")
            } else if self.running {
                format!(
                    "cycle {} | Δλ = {} | {:.1}s",
                    self.state.cycle,
                    self.state
                        .diff_trace
                        .last()
                        .map_or("—".into(), |p| format!("{:.2e}", p[1])),
                    self.started.elapsed().as_secs_f32(),
                )
            } else {
                "press restart to run".into()
            };
            let e_txt = self.state.energies.last().map_or(String::new(), |(c, e)| {
                format!(" | e/site(CTM @ cycle {c}) = {e:.9} (variPEPS ref −0.6593)")
            });
            ui.label(egui::RichText::new(format!("{status}{e_txt}")).monospace());
            if let Some(dir) = &self.last_export {
                ui.weak(format!("exported → {}", dir.display()));
            }
        });
    }

    fn canvas(&mut self, ui: &mut Ui) {
        let p = palette(ui.visuals().dark_mode);
        let s_max = self.state.entropies.iter().cloned().fold(1e-9, f64::max);
        colorbar(
            ui,
            &p,
            s_max,
            "bond color: entanglement S of the bond's λ — accent flash: phase being gated",
        );

        let n = 4usize; // 4×4 tile grid
        let dx = 64.0f32;
        let margin = 40.0f32;
        let logical = vec2(
            2.0 * margin + dx * (n as f32 - 1.0),
            2.0 * margin + dx * (n as f32 - 1.0),
        );
        // bond type of grid edges: horizontal from (r,c): A→h_AB else h_BA;
        // vertical from (r,c) downward: A→v_AB else v_BA
        let h_type = |r: usize, c: usize| if (r + c) % 2 == 0 { 0usize } else { 2 };
        let v_type = |r: usize, c: usize| if (r + c) % 2 == 0 { 1usize } else { 3 };

        let reset = std::mem::take(&mut self.reset_view);
        let mut hovered = None;
        let mut clicked = None;
        let state = &self.state;
        let pinned = self.pinned;
        scene_canvas(ui, &mut self.scene_rect, reset, |ui| {
            let (resp, painter) = ui.allocate_painter(logical, Sense::click());
            let rect = resp.rect;
            let tile = |r: usize, c: usize| {
                pos2(
                    rect.left() + margin + dx * c as f32,
                    rect.top() + margin + dx * r as f32,
                )
            };

            // hit-test: nearest bond midpoint
            if let Some(pt) = resp.hover_pos() {
                let mut best: Option<(usize, f32)> = None;
                for r in 0..n {
                    for c in 0..n {
                        if c + 1 < n {
                            let mid = pos2(tile(r, c).x + dx / 2.0, tile(r, c).y);
                            let d = (pt - mid).length();
                            if d < 18.0 && best.is_none_or(|(_, bd)| d < bd) {
                                best = Some((h_type(r, c), d));
                            }
                        }
                        if r + 1 < n {
                            let mid = pos2(tile(r, c).x, tile(r, c).y + dx / 2.0);
                            let d = (pt - mid).length();
                            if d < 18.0 && best.is_none_or(|(_, bd)| d < bd) {
                                best = Some((v_type(r, c), d));
                            }
                        }
                    }
                }
                hovered = best.map(|(t, _)| t);
            }
            if resp.clicked() {
                clicked = hovered;
            }

            let active_idx = state.active.map(su_bond_index);
            let draw_bond = |a: egui::Pos2, b: egui::Pos2, t: usize| {
                let entropy = state.entropies[t];
                let chi = state.lambdas[t].len().max(1);
                let color = seq_color(&p, entropy / s_max);
                let w = 1.5 + 4.0 * ((chi as f32).ln() / 6f32.ln()).min(1.3);
                painter.line_segment([a, b], Stroke::new(w, color));
                if active_idx == Some(t) {
                    painter.line_segment([a, b], Stroke::new(6.0, p.accent.gamma_multiply(0.6)));
                }
                if hovered == Some(t) || pinned == Some(t) {
                    let mid = pos2((a.x + b.x) / 2.0, (a.y + b.y) / 2.0);
                    painter.rect_stroke(
                        Rect::from_center_size(mid, vec2(20.0, 20.0)),
                        4.0,
                        Stroke::new(1.0, ui.visuals().text_color()),
                        StrokeKind::Outside,
                    );
                }
            };
            for r in 0..n {
                for c in 0..n {
                    if c + 1 < n {
                        draw_bond(tile(r, c), tile(r, c + 1), h_type(r, c));
                    }
                    if r + 1 < n {
                        draw_bond(tile(r, c), tile(r + 1, c), v_type(r, c));
                    }
                }
            }

            // tiles
            for r in 0..n {
                for c in 0..n {
                    let pt = tile(r, c);
                    let is_a = (r + c) % 2 == 0;
                    let fill = if is_a { p.seq_hi } else { p.accent };
                    painter.circle(
                        pt,
                        10.0,
                        fill.gamma_multiply(0.85),
                        Stroke::new(1.0, ui.visuals().widgets.active.bg_stroke.color),
                    );
                    painter.text(
                        pt,
                        Align2::CENTER_CENTER,
                        if is_a { "A" } else { "B" },
                        FontId::proportional(10.0),
                        egui::Color32::WHITE,
                    );
                }
            }

            if let Some(t) = hovered {
                let lam = &state.lambdas[t];
                resp.clone().on_hover_ui_at_pointer(|ui| {
                    ui.label(
                        egui::RichText::new(format!("bond {} (λ)", SU_BOND_NAMES[t])).strong(),
                    );
                    ui.monospace(format!("D        {}", lam.len()));
                    ui.monospace(format!("S(vN)    {:.6}", entanglement_entropy(lam)));
                    let vals: Vec<String> = lam.iter().map(|s| format!("{s:.5}")).collect();
                    ui.monospace(format!("λ        [{}]", vals.join(", ")));
                    ui.weak("click to pin this bond's spectrum");
                });
            }
        });
        self.hovered = hovered;
        if let Some(t) = clicked {
            self.pinned = Some(t);
        }
    }

    fn plots(&mut self, ui: &mut Ui) {
        let p = palette(ui.visuals().dark_mode);
        // Plot heights are measured per column AFTER its header row so the
        // content exactly fits the resizable panel. Sizing plots from the
        // panel height minus a guessed header height overflowed the panel
        // by a few pixels, which made the panel auto-grow every frame (and
        // fight manual resizing) until it swallowed the whole window.
        let plot_h = |ui: &Ui| (ui.available_height() - 8.0).max(80.0);
        ui.columns(3, |cols| {
            cols[0].label("λ convergence  log₁₀ Δλ per cycle");
            let plot_h_val = plot_h(&cols[0]);
            let conv: PlotPoints = self
                .state
                .diff_trace
                .iter()
                .map(|[x, y]| [*x, y.max(1e-16).log10()])
                .collect::<Vec<_>>()
                .into();
            Plot::new("ipeps-conv")
                .height(plot_h_val)
                .allow_scroll(false)
                .show(&mut cols[0], |pl| {
                    pl.line(Line::new("log₁₀ Δλ", conv).color(p.seq_hi).width(2.0));
                });

            cols[1].label("bond entropies vs cycle");
            let plot_h_val = plot_h(&cols[1]);
            Plot::new("ipeps-s")
                .height(plot_h_val)
                .allow_scroll(false)
                .legend(egui_plot::Legend::default())
                .show(&mut cols[1], |pl| {
                    for (i, name) in SU_BOND_NAMES.iter().enumerate() {
                        let pts: PlotPoints = self.state.entropy_traces[i].clone().into();
                        pl.line(Line::new(*name, pts).color(p.series[i]).width(2.0));
                    }
                });

            let sel = self.pinned.or(self.hovered);
            cols[2].label(match sel {
                Some(t) => format!("λ spectrum  log₁₀ — {}", SU_BOND_NAMES[t]),
                None => "λ spectrum — hover/click a bond".into(),
            });
            let plot_h_val = plot_h(&cols[2]);
            let pts: PlotPoints = sel
                .map(|t| {
                    self.state.lambdas[t]
                        .iter()
                        .enumerate()
                        .filter(|(_, s)| **s > 0.0)
                        .map(|(i, s)| [i as f64, s.log10()])
                        .collect::<Vec<_>>()
                })
                .unwrap_or_default()
                .into();
            Plot::new("ipeps-spec")
                .height(plot_h_val)
                .allow_scroll(false)
                .show(&mut cols[2], |pl| {
                    pl.points(Points::new("log₁₀ λ", pts).color(p.seq_hi).radius(4.0));
                });
        });
    }
}
