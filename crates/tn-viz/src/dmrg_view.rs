//! DMRG tab: animated sweep over the chain, site + bond tooltips,
//! live plots, snapshot export.

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use eframe::egui::{self, Align2, FontId, Rect, Sense, Stroke, StrokeKind, Ui, pos2, vec2};
use egui_plot::{Bar, BarChart, Line, Plot, PlotPoints, Points};

use crate::app::AlgoView;
use crate::export::{Series, Snapshot, write_snapshot};
use crate::state::{SiteRole, VizState};
use crate::ui::{colorbar, div_color, palette, scene_canvas, seq_color};
use crate::worker::{Model, Pacing, RunSpec, Worker, spawn_dmrg};

#[derive(Clone, Copy, PartialEq)]
enum MidPlot {
    Entropy,
    SzProfile,
}

pub struct DmrgView {
    spec: RunSpec,
    tfim_g: f64,
    playing: bool,
    speed: f64,
    worker: Option<Worker>,
    state: VizState,
    running: bool,
    pinned: Option<usize>,
    hovered_bond: Option<usize>,
    hovered_site: Option<usize>,
    mid_plot: MidPlot,
    scene_rect: Rect,
    reset_view: bool,
    started: Instant,
    last_export: Option<PathBuf>,
}

impl Default for DmrgView {
    fn default() -> Self {
        DmrgView {
            spec: RunSpec::default(),
            tfim_g: 1.0,
            playing: true,
            speed: 40.0,
            worker: None,
            state: VizState::new(RunSpec::default().n_sites),
            running: false,
            pinned: None,
            hovered_bond: None,
            hovered_site: None,
            mid_plot: MidPlot::Entropy,
            scene_rect: Rect::ZERO,
            reset_view: false,
            started: Instant::now(),
            last_export: None,
        }
    }
}

impl DmrgView {
    fn model_name(m: &Model) -> &'static str {
        match m {
            Model::Tfim { .. } => "TFIM (dense)",
            Model::Heisenberg => "Heisenberg (dense)",
            Model::HeisenbergU1 => "Heisenberg (U(1) symmetric)",
        }
    }

    fn restart(&mut self) {
        if let Some(w) = &mut self.worker {
            w.stop();
        }
        if let Model::Tfim { g } = &mut self.spec.model {
            *g = self.tfim_g;
        }
        self.state = VizState::new(self.spec.n_sites);
        self.pinned = None;
        self.reset_view = true;
        self.started = Instant::now();
        let pacing = Arc::new(Pacing::new(self.playing, self.speed));
        self.worker = Some(spawn_dmrg(self.spec, pacing));
        self.running = true;
    }

    fn snapshot(&self) -> Snapshot<'_> {
        let conv = Series {
            name: "|E − E_best|",
            points: self
                .state
                .convergence_trace(1e-14)
                .into_iter()
                .map(|[x, y]| [x, y.log10()])
                .collect(),
        };
        let profile: Vec<_> = self
            .state
            .bonds
            .iter()
            .enumerate()
            .filter_map(|(k, b)| b.as_ref().map(|bi| (k, bi)))
            .map(|(k, b)| {
                let sectors = b.sectors.as_ref().map_or(String::new(), |s| {
                    s.iter()
                        .map(|(q, d)| format!("{q:+}:{d}"))
                        .collect::<Vec<_>>()
                        .join(" ")
                });
                (k, b.entropy, b.chi, b.truncation_err, sectors)
            })
            .collect();
        let spectra: Vec<_> = self
            .state
            .bonds
            .iter()
            .enumerate()
            .filter_map(|(k, b)| b.as_ref().map(|bi| (k, bi)))
            .flat_map(|(k, b)| {
                b.spectrum
                    .iter()
                    .enumerate()
                    .map(move |(i, s)| (k, i, *s))
                    .collect::<Vec<_>>()
            })
            .collect();
        let sel = self.pinned.or(self.hovered_bond).and_then(|k| {
            self.state
                .bonds
                .get(k)?
                .as_ref()
                .map(|b| (k, b.spectrum.clone()))
        });
        Snapshot {
            algo: "dmrg",
            metadata: vec![
                ("algorithm", "DMRG (2-site)".into()),
                ("model", Self::model_name(&self.spec.model).into()),
                ("L", self.spec.n_sites.to_string()),
                ("chi_max", self.spec.max_bond_dim.to_string()),
                ("sweep", self.state.sweep.to_string()),
                (
                    "energy",
                    self.state
                        .energy_trace
                        .last()
                        .map_or("nan".into(), |e| e.to_string()),
                ),
            ],
            convergence: (conv, "bond update", "log10 |E - E_best|"),
            profile,
            spectra,
            selected_spectrum: sel,
        }
    }
}

impl AlgoView for DmrgView {
    fn tick(&mut self) {
        if self.worker.is_none() {
            self.restart();
        }
        if let Some(w) = &self.worker {
            while let Ok(ev) = w.rx.try_recv() {
                self.state.apply_event(&ev);
            }
        }
        if self.state.final_energy.is_some() {
            self.running = false;
        }
    }

    fn running(&self) -> bool {
        self.running
    }

    fn toggle_play(&mut self) {
        self.playing = !self.playing;
        if let Some(w) = &self.worker {
            w.pacing.set_playing(self.playing);
        }
    }

    fn step_once(&mut self) {
        if let Some(w) = &self.worker {
            w.pacing.step();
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
            egui::ComboBox::from_id_salt("dmrg-model")
                .selected_text(Self::model_name(&self.spec.model))
                .show_ui(ui, |ui| {
                    for m in [
                        Model::Tfim { g: 1.0 },
                        Model::Heisenberg,
                        Model::HeisenbergU1,
                    ] {
                        if ui
                            .selectable_label(
                                std::mem::discriminant(&self.spec.model)
                                    == std::mem::discriminant(&m),
                                Self::model_name(&m),
                            )
                            .clicked()
                        {
                            self.spec.model = m;
                            restart = true;
                        }
                    }
                });
            if matches!(self.spec.model, Model::Tfim { .. }) {
                restart |= ui
                    .add(egui::Slider::new(&mut self.tfim_g, 0.2..=2.0).text("g"))
                    .drag_stopped();
            }
            restart |= ui
                .add(egui::Slider::new(&mut self.spec.n_sites, 4..=48).text("L"))
                .drag_stopped();
            restart |= ui
                .add(egui::Slider::new(&mut self.spec.max_bond_dim, 2..=64).text("χ"))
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
                    w.pacing.set_speed(self.speed);
                }
            }
            if ui.button("⟳ restart").clicked() {
                restart = true;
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
            let e = self.state.energy_trace.last();
            let max_chi = self
                .state
                .bonds
                .iter()
                .flatten()
                .map(|b| b.chi)
                .max()
                .unwrap_or(1);
            let status = if let Some(ef) = self.state.final_energy {
                format!("DONE — E = {ef:.10} | max χ = {max_chi}")
            } else if self.running {
                format!(
                    "sweep {} | E = {} | max χ = {max_chi} | {:.1}s",
                    self.state.sweep + 1,
                    e.map_or("—".into(), |v| format!("{v:.10}")),
                    self.started.elapsed().as_secs_f32(),
                )
            } else {
                "press restart to run".into()
            };
            ui.label(egui::RichText::new(status).monospace());
            if let Some(dir) = &self.last_export {
                ui.weak(format!("exported → {}", dir.display()));
            }
        });
    }

    fn canvas(&mut self, ui: &mut Ui) {
        let p = palette(ui.visuals().dark_mode);
        let s_max = self
            .state
            .bonds
            .iter()
            .flatten()
            .map(|b| b.entropy)
            .fold(0.0f64, f64::max)
            .max(1e-9);
        colorbar(
            ui,
            &p,
            s_max,
            "bond color: entanglement S — width: log χ — site tint: ⟨Sz⟩ (blue +, orange −)",
        );

        let l = self.state.n_sites.max(2);
        let dx = 44.0f32;
        let margin = 30.0f32;
        let logical = vec2(2.0 * margin + dx * (l as f32 - 1.0), 170.0);
        let chi_max = self.spec.max_bond_dim.max(2);

        let reset = std::mem::take(&mut self.reset_view);
        let mut hovered_bond = None;
        let mut hovered_site = None;
        let mut clicked_bond = None;

        let state = &self.state;
        let pinned = self.pinned;
        scene_canvas(ui, &mut self.scene_rect, reset, |ui| {
            let (resp, painter) = ui.allocate_painter(logical, Sense::click());
            let rect = resp.rect;
            let cy = rect.center().y;
            let site_pos = |i: usize| pos2(rect.left() + margin + dx * i as f32, cy);

            if let Some(pt) = resp.hover_pos() {
                for i in 0..l {
                    if (pt - site_pos(i)).length() < 10.0 {
                        hovered_site = Some(i);
                    }
                }
                if hovered_site.is_none() {
                    hovered_bond = (0..l - 1)
                        .map(|k| {
                            let mid = pos2(site_pos(k).x + dx / 2.0, cy);
                            (k, (pt - mid).length())
                        })
                        .filter(|(_, d)| *d < dx / 2.0 + 6.0)
                        .min_by(|a, b| a.1.partial_cmp(&b.1).unwrap())
                        .map(|(k, _)| k);
                }
            }
            if resp.clicked() {
                clicked_bond = hovered_bond;
            }

            // bonds
            for (k, bond) in state.bonds.iter().enumerate().take(l - 1) {
                let a = site_pos(k);
                let b = site_pos(k + 1);
                let (color, thickness) = match bond {
                    Some(bi) => {
                        let t = bi.entropy / s_max;
                        let w = 1.5 + 5.0 * ((bi.chi as f32).ln() / (chi_max as f32).ln());
                        (seq_color(&p, t), w)
                    }
                    None => (p.seq_lo, 1.0),
                };
                painter.line_segment([a, b], Stroke::new(thickness, color));
                if hovered_bond == Some(k) || pinned == Some(k) {
                    let mid = pos2(a.x + dx / 2.0, cy);
                    painter.rect_stroke(
                        Rect::from_center_size(mid, vec2(dx * 0.7, 26.0)),
                        4.0,
                        Stroke::new(1.0, ui.visuals().text_color()),
                        StrokeKind::Outside,
                    );
                }
            }

            // wavefront
            if let Some((k, right)) = state.active {
                if k + 1 < l {
                    let a = site_pos(k);
                    painter.line_segment([a, site_pos(k + 1)], Stroke::new(6.0, p.accent));
                    let mid = pos2(a.x + dx / 2.0, cy - 22.0);
                    let dir = if right { 1.0 } else { -1.0 };
                    let tip = pos2(mid.x + 9.0 * dir, mid.y);
                    let back = pos2(mid.x - 7.0 * dir, mid.y);
                    painter.add(egui::Shape::convex_polygon(
                        vec![tip, pos2(back.x, back.y - 6.0), pos2(back.x, back.y + 6.0)],
                        p.accent,
                        Stroke::NONE,
                    ));
                }
            }

            // sites: fill tinted by ⟨Sz⟩, accent ring when active
            let neutral = ui.visuals().widgets.inactive.bg_fill;
            for i in 0..l {
                let pt = site_pos(i);
                let fill = match state.sites.get(i).and_then(|s| s.sz) {
                    Some(sz) => div_color(&p, sz / 0.5, neutral),
                    None => neutral,
                };
                let active = state.active.is_some_and(|(k, _)| i == k || i == k + 1);
                let ring = if active {
                    Stroke::new(2.5, p.accent)
                } else {
                    Stroke::new(1.0, ui.visuals().widgets.active.bg_stroke.color)
                };
                painter.circle(pt, 7.0, fill, ring);
                if l <= 32 {
                    painter.text(
                        pt + vec2(0.0, 16.0),
                        Align2::CENTER_CENTER,
                        format!("{i}"),
                        FontId::proportional(10.0),
                        ui.visuals().weak_text_color(),
                    );
                }
            }

            // tooltips
            if let Some(i) = hovered_site {
                let s = &state.sites[i];
                let (cl, cr) = state.site_dims(i);
                let role = match state.site_role(i) {
                    Some(SiteRole::LeftCanonical) => "left-canonical",
                    Some(SiteRole::ActiveCenter) => "ACTIVE (center)",
                    Some(SiteRole::RightCanonical) => "right-canonical",
                    None => "—",
                };
                resp.clone().on_hover_ui_at_pointer(|ui| {
                    ui.label(egui::RichText::new(format!("site {i}")).strong());
                    ui.monospace(format!("dims     {cl} × d=2 × {cr}"));
                    ui.monospace(format!("role     {role}"));
                    ui.monospace(format!(
                        "⟨Sz⟩     {}",
                        s.sz.map_or("—".into(), |v| format!("{v:+.6}"))
                    ));
                    ui.monospace(format!(
                        "⟨Sx⟩     {}",
                        s.sx.map_or("— (U(1): ≡ 0)".into(), |v| format!("{v:+.6}"))
                    ));
                    ui.monospace(format!("updates  {}", s.updates));
                });
            } else if let Some(k) = hovered_bond {
                if let Some(Some(b)) = state.bonds.get(k) {
                    let chi_cap = chi_max;
                    resp.clone().on_hover_ui_at_pointer(|ui| {
                        ui.label(egui::RichText::new(format!("bond {k} — {k}·{}", k + 1)).strong());
                        ui.monospace(format!("χ        {} / {chi_cap}", b.chi));
                        ui.monospace(format!("S(vN)    {:.6}", b.entropy));
                        ui.monospace(format!("ε_trunc  {:.3e}", b.truncation_err));
                        ui.monospace(format!("updates  {}", b.updates));
                        let top: Vec<String> = b
                            .spectrum
                            .iter()
                            .take(8)
                            .map(|s| format!("{s:.4}"))
                            .collect();
                        ui.monospace(format!(
                            "s        [{}{}]",
                            top.join(", "),
                            if b.spectrum.len() > 8 { ", …" } else { "" }
                        ));
                        if let Some(sectors) = &b.sectors {
                            ui.separator();
                            ui.label(egui::RichText::new("U(1) sectors (2Sz : dim)").strong());
                            for (q, d) in sectors {
                                ui.monospace(format!("  {q:+3} : {d}"));
                            }
                        }
                        ui.weak("click to pin this bond's spectrum");
                    });
                }
            }
        });
        self.hovered_bond = hovered_bond;
        self.hovered_site = hovered_site;
        if let Some(k) = clicked_bond {
            self.pinned = Some(k);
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
            cols[0].label("energy convergence  log₁₀|E − E_best|");
            let plot_h_val = plot_h(&cols[0]);
            let conv: PlotPoints = self
                .state
                .convergence_trace(1e-14)
                .into_iter()
                .map(|[x, y]| [x, y.log10()])
                .collect();
            Plot::new("dmrg-conv")
                .height(plot_h_val)
                .allow_scroll(false)
                .show(&mut cols[0], |pl| {
                    pl.line(Line::new("|E − E_best|", conv).color(p.seq_hi).width(2.0));
                });

            cols[1].horizontal(|ui| {
                ui.selectable_value(&mut self.mid_plot, MidPlot::Entropy, "S(bond)");
                ui.selectable_value(&mut self.mid_plot, MidPlot::SzProfile, "⟨Sz⟩(site)");
            });
            let plot_h_val = plot_h(&cols[1]);
            match self.mid_plot {
                MidPlot::Entropy => {
                    let bars: Vec<Bar> = self
                        .state
                        .bonds
                        .iter()
                        .enumerate()
                        .filter_map(|(k, b)| b.as_ref().map(|bi| (k, bi.entropy)))
                        .map(|(k, s)| Bar::new(k as f64, s).fill(p.seq_hi).width(0.7))
                        .collect();
                    Plot::new("dmrg-entropy")
                        .height(plot_h_val)
                        .allow_scroll(false)
                        .show(&mut cols[1], |pl| {
                            pl.bar_chart(BarChart::new("S(bond)", bars));
                        });
                }
                MidPlot::SzProfile => {
                    let bars: Vec<Bar> = self
                        .state
                        .sites
                        .iter()
                        .enumerate()
                        .filter_map(|(i, s)| s.sz.map(|v| (i, v)))
                        .map(|(i, v)| {
                            let c = div_color(&p, v / 0.5, p.seq_lo);
                            Bar::new(i as f64, v).fill(c).width(0.7)
                        })
                        .collect();
                    Plot::new("dmrg-sz")
                        .height(plot_h_val)
                        .allow_scroll(false)
                        .show(&mut cols[1], |pl| {
                            pl.bar_chart(BarChart::new("⟨Sz⟩", bars));
                        });
                }
            }

            let sel = self.pinned.or(self.hovered_bond);
            cols[2].label(match sel {
                Some(k) => format!("Schmidt spectrum  log₁₀ s — bond {k}"),
                None => "Schmidt spectrum — hover/click a bond".into(),
            });
            let plot_h_val = plot_h(&cols[2]);
            let pts: PlotPoints = sel
                .and_then(|k| self.state.bonds.get(k).cloned().flatten())
                .map(|b| {
                    b.spectrum
                        .iter()
                        .enumerate()
                        .filter(|(_, s)| **s > 0.0)
                        .map(|(i, s)| [i as f64, s.log10()])
                        .collect::<Vec<_>>()
                })
                .unwrap_or_default()
                .into();
            Plot::new("dmrg-spectrum")
                .height(plot_h_val)
                .allow_scroll(false)
                .show(&mut cols[2], |pl| {
                    pl.points(Points::new("log₁₀ s", pts).color(p.seq_hi).radius(4.0));
                });
        });
    }
}
