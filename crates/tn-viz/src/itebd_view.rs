//! iTEBD tab: infinite-chain unit cell, gate-pulse animation, λ
//! tooltips, live energy vs the exact reference.

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use eframe::egui::{self, Align2, FontId, Rect, Sense, Stroke, StrokeKind, Ui, pos2, vec2};
use egui_plot::{HLine, Line, Plot, PlotPoints, Points};

use crate::app::AlgoView;
use crate::export::{Series, Snapshot, write_snapshot};
use crate::state::{ItebdState, entanglement_entropy};
use crate::ui::{colorbar, palette, scene_canvas, seq_color};
use crate::worker::{AlgoWorker, ItebdModel, ItebdSpec, Pacing, spawn_itebd};

use crate::state::ItebdEvent;

pub struct ItebdView {
    spec: ItebdSpec,
    tfim_g: f64,
    playing: bool,
    speed: f64,
    worker: Option<AlgoWorker<ItebdEvent>>,
    state: ItebdState,
    running: bool,
    /// 0 = A–B bond, 1 = B–A bond; hover/pin selects a TYPE.
    pinned: Option<usize>,
    hovered: Option<usize>,
    scene_rect: Rect,
    reset_view: bool,
    started: Instant,
    last_event: Instant,
    last_export: Option<PathBuf>,
}

impl Default for ItebdView {
    fn default() -> Self {
        ItebdView {
            spec: ItebdSpec::default(),
            tfim_g: 1.0,
            playing: true,
            speed: 60.0,
            worker: None,
            state: ItebdState::default(),
            running: false,
            pinned: None,
            hovered: None,
            scene_rect: Rect::ZERO,
            reset_view: false,
            started: Instant::now(),
            last_event: Instant::now(),
            last_export: None,
        }
    }
}

impl ItebdView {
    fn model_name(m: &ItebdModel) -> &'static str {
        match m {
            ItebdModel::Tfim { .. } => "TFIM (Pauli)",
            ItebdModel::Heisenberg => "Heisenberg",
        }
    }

    fn restart(&mut self) {
        if let Some(w) = &mut self.worker {
            w.stop();
        }
        if let ItebdModel::Tfim { g } = &mut self.spec.model {
            *g = self.tfim_g;
        }
        self.state = ItebdState {
            reference: self.spec.reference(),
            ..Default::default()
        };
        self.pinned = None;
        self.reset_view = true;
        self.started = Instant::now();
        let pacing = Arc::new(Pacing::new(self.playing, self.speed));
        self.worker = Some(spawn_itebd(self.spec, pacing));
        self.running = true;
    }

    fn snapshot(&self) -> Snapshot<'_> {
        let conv = Series {
            name: "e per site",
            points: self.state.e_trace.clone(),
        };
        let profile: Vec<_> = (0..2)
            .map(|i| {
                (
                    i,
                    self.state.entropies[i],
                    self.state.spectra[i].len(),
                    0.0,
                    ["A–B", "B–A"][i].to_string(),
                )
            })
            .collect();
        let spectra: Vec<_> = (0..2)
            .flat_map(|i| {
                self.state.spectra[i]
                    .iter()
                    .enumerate()
                    .map(move |(j, s)| (i, j, *s))
                    .collect::<Vec<_>>()
            })
            .collect();
        let sel = self
            .pinned
            .or(self.hovered)
            .map(|i| (i, self.state.spectra[i].clone()));
        Snapshot {
            algo: "itebd",
            metadata: vec![
                ("algorithm", "iTEBD (imaginary time)".into()),
                ("model", Self::model_name(&self.spec.model).into()),
                ("chi_max", self.spec.max_bond_dim.to_string()),
                ("step", self.state.step.to_string()),
                ("dt", self.state.dt.to_string()),
                (
                    "energy_per_site",
                    self.state
                        .e_trace
                        .last()
                        .map_or("nan".into(), |p| p[1].to_string()),
                ),
                (
                    "reference",
                    self.state
                        .reference
                        .map_or("none".into(), |r| r.to_string()),
                ),
            ],
            convergence: (conv, "step", "e per site"),
            profile,
            spectra,
            selected_spectrum: sel,
        }
    }
}

impl AlgoView for ItebdView {
    fn tick(&mut self) {
        if self.worker.is_none() {
            self.restart();
        }
        if let Some(w) = &self.worker {
            let mut any = false;
            while let Ok(ev) = w.rx.try_recv() {
                self.state.apply_event(&ev);
                any = true;
            }
            if any {
                self.last_event = Instant::now();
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
            egui::ComboBox::from_id_salt("itebd-model")
                .selected_text(Self::model_name(&self.spec.model))
                .show_ui(ui, |ui| {
                    for m in [ItebdModel::Tfim { g: 1.0 }, ItebdModel::Heisenberg] {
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
            if matches!(self.spec.model, ItebdModel::Tfim { .. }) {
                restart |= ui
                    .add(egui::Slider::new(&mut self.tfim_g, 0.2..=2.0).text("g"))
                    .drag_stopped();
            }
            restart |= ui
                .add(egui::Slider::new(&mut self.spec.max_bond_dim, 2..=32).text("χ"))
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
            let e = self.state.e_trace.last().map(|p| p[1]);
            let status = if let Some(ef) = self.state.done {
                format!("DONE — e/site = {ef:.10}")
            } else if self.running {
                format!(
                    "step {} | dt = {} | e/site = {} | {:.1}s",
                    self.state.step,
                    self.state.dt,
                    e.map_or("—".into(), |v| format!("{v:.10}")),
                    self.started.elapsed().as_secs_f32(),
                )
            } else {
                "press restart to run".into()
            };
            if let Some(r) = self.state.reference {
                ui.label(egui::RichText::new(format!("{status} | exact = {r:.10}")).monospace());
            } else {
                ui.label(egui::RichText::new(status).monospace());
            }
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
            "bond color: entanglement S — the two bond TYPES alternate; pulse = latest gate",
        );

        let tiles = 8usize;
        let dx = 56.0f32;
        let margin = 42.0f32;
        let logical = vec2(2.0 * margin + dx * (tiles as f32 - 1.0), 150.0);
        // gate pulse decays over 400 ms after the latest step event
        let pulse = (1.0 - self.last_event.elapsed().as_secs_f32() / 0.4).clamp(0.0, 1.0);

        let reset = std::mem::take(&mut self.reset_view);
        let mut hovered = None;
        let mut clicked = None;
        let state = &self.state;
        let pinned = self.pinned;
        scene_canvas(ui, &mut self.scene_rect, reset, |ui| {
            let (resp, painter) = ui.allocate_painter(logical, Sense::click());
            let rect = resp.rect;
            let cy = rect.center().y;
            let site_pos = |i: usize| pos2(rect.left() + margin + dx * i as f32, cy);

            if let Some(pt) = resp.hover_pos() {
                hovered = (0..tiles - 1)
                    .map(|k| {
                        let mid = pos2(site_pos(k).x + dx / 2.0, cy);
                        (k % 2, (pt - mid).length())
                    })
                    .filter(|(_, d)| *d < dx / 2.0)
                    .min_by(|a, b| a.1.partial_cmp(&b.1).unwrap())
                    .map(|(t, _)| t);
            }
            if resp.clicked() {
                clicked = hovered;
            }

            painter.text(
                pos2(rect.left() + 12.0, cy),
                Align2::CENTER_CENTER,
                "⋯",
                FontId::proportional(18.0),
                ui.visuals().weak_text_color(),
            );
            painter.text(
                pos2(rect.right() - 12.0, cy),
                Align2::CENTER_CENTER,
                "⋯",
                FontId::proportional(18.0),
                ui.visuals().weak_text_color(),
            );

            // bonds (type = k % 2)
            for k in 0..tiles - 1 {
                let t = k % 2;
                let a = site_pos(k);
                let b = site_pos(k + 1);
                let entropy = state.entropies[t];
                let chi = state.spectra[t].len().max(1);
                let color = seq_color(&p, entropy / s_max);
                let w = 1.5 + 5.0 * ((chi as f32).ln() / 12f32.ln().max(1.0)).min(1.2);
                painter.line_segment([a, b], Stroke::new(w, color));
                if pulse > 0.0 {
                    let mut c = p.accent;
                    c = egui::Color32::from_rgba_unmultiplied(
                        c.r(),
                        c.g(),
                        c.b(),
                        (150.0 * pulse) as u8,
                    );
                    painter.line_segment([a, b], Stroke::new(6.0, c));
                }
                if hovered == Some(t) || pinned == Some(t) {
                    let mid = pos2(a.x + dx / 2.0, cy);
                    painter.rect_stroke(
                        Rect::from_center_size(mid, vec2(dx * 0.6, 24.0)),
                        4.0,
                        Stroke::new(1.0, ui.visuals().text_color()),
                        StrokeKind::Outside,
                    );
                }
            }

            // sites A/B alternately; edge tiles faded
            for i in 0..tiles {
                let pt = site_pos(i);
                let is_a = i % 2 == 0;
                let mut fill = if is_a { p.seq_hi } else { p.accent };
                if i == 0 || i == tiles - 1 {
                    fill = egui::Color32::from_rgba_unmultiplied(fill.r(), fill.g(), fill.b(), 90);
                }
                painter.circle(
                    pt,
                    8.0,
                    fill,
                    Stroke::new(1.0, ui.visuals().widgets.active.bg_stroke.color),
                );
                painter.text(
                    pt + vec2(0.0, 18.0),
                    Align2::CENTER_CENTER,
                    if is_a { "Γ_A" } else { "Γ_B" },
                    FontId::proportional(10.0),
                    ui.visuals().weak_text_color(),
                );
            }

            if let Some(t) = hovered {
                let spec = &state.spectra[t];
                let name = ["λ (A–B bond)", "λ (B–A bond)"][t];
                resp.clone().on_hover_ui_at_pointer(|ui| {
                    ui.label(egui::RichText::new(name).strong());
                    ui.monospace(format!("χ        {}", spec.len()));
                    ui.monospace(format!("S(vN)    {:.6}", entanglement_entropy(spec)));
                    let top: Vec<String> = spec.iter().take(8).map(|s| format!("{s:.4}")).collect();
                    ui.monospace(format!(
                        "λ        [{}{}]",
                        top.join(", "),
                        if spec.len() > 8 { ", …" } else { "" }
                    ));
                    ui.weak("click to pin this bond type's spectrum");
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
            cols[0].label("energy per site (dashed = exact)");
            let plot_h_val = plot_h(&cols[0]);
            let e: PlotPoints = self.state.e_trace.clone().into();
            let reference = self.state.reference;
            Plot::new("itebd-e")
                .height(plot_h_val)
                .allow_scroll(false)
                .show(&mut cols[0], |pl| {
                    pl.line(Line::new("e/site", e).color(p.seq_hi).width(2.0));
                    if let Some(r) = reference {
                        pl.hline(
                            HLine::new("exact", r)
                                .color(p.series[2])
                                .style(egui_plot::LineStyle::dashed_loose()),
                        );
                    }
                });

            cols[1].label("bond entropies vs step");
            let plot_h_val = plot_h(&cols[1]);
            let s0: PlotPoints = self.state.entropy_traces[0].clone().into();
            let s1: PlotPoints = self.state.entropy_traces[1].clone().into();
            Plot::new("itebd-s")
                .height(plot_h_val)
                .allow_scroll(false)
                .legend(egui_plot::Legend::default())
                .show(&mut cols[1], |pl| {
                    pl.line(Line::new("S(A–B)", s0).color(p.series[0]).width(2.0));
                    pl.line(Line::new("S(B–A)", s1).color(p.series[1]).width(2.0));
                });

            let sel = self.pinned.or(self.hovered);
            cols[2].label(match sel {
                Some(t) => format!("λ spectrum  log₁₀ — {}", ["A–B", "B–A"][t]),
                None => "λ spectrum — hover/click a bond".into(),
            });
            let plot_h_val = plot_h(&cols[2]);
            let pts: PlotPoints = sel
                .map(|t| {
                    self.state.spectra[t]
                        .iter()
                        .enumerate()
                        .filter(|(_, s)| **s > 0.0)
                        .map(|(i, s)| [i as f64, s.log10()])
                        .collect::<Vec<_>>()
                })
                .unwrap_or_default()
                .into();
            Plot::new("itebd-spec")
                .height(plot_h_val)
                .allow_scroll(false)
                .show(&mut cols[2], |pl| {
                    pl.points(Points::new("log₁₀ λ", pts).color(p.seq_hi).radius(4.0));
                });
        });
    }
}
