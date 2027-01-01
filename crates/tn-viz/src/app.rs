//! Tabbed application shell: per-algorithm views behind a common trait,
//! keyboard shortcuts, theme switch, resizable plot panel.

use std::path::PathBuf;
use std::time::Duration;

use eframe::egui::{self, Key, Ui};

use crate::dmrg_view::DmrgView;
use crate::ipeps_view::IpepsView;
use crate::itebd_view::ItebdView;

/// One algorithm tab. `tick` drains worker events (and lazily starts the
/// first run); the shortcut actions mirror the on-screen buttons.
pub trait AlgoView {
    fn tick(&mut self);
    fn running(&self) -> bool;
    fn controls(&mut self, ui: &mut Ui);
    fn canvas(&mut self, ui: &mut Ui);
    fn plots(&mut self, ui: &mut Ui);
    fn toggle_play(&mut self);
    fn step_once(&mut self);
    fn restart_now(&mut self);
    fn export_now(&mut self) -> Option<PathBuf>;
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Tab {
    Dmrg,
    Itebd,
    Ipeps,
}

pub struct VizApp {
    tab: Tab,
    dmrg: DmrgView,
    itebd: Option<ItebdView>,
    ipeps: Option<IpepsView>,
}

impl Default for VizApp {
    fn default() -> Self {
        VizApp {
            tab: Tab::Dmrg,
            dmrg: DmrgView::default(),
            itebd: None,
            ipeps: None,
        }
    }
}

impl VizApp {
    fn active(&mut self) -> &mut dyn AlgoView {
        match self.tab {
            Tab::Dmrg => &mut self.dmrg,
            Tab::Itebd => self.itebd.get_or_insert_with(ItebdView::default),
            Tab::Ipeps => self.ipeps.get_or_insert_with(IpepsView::default),
        }
    }
}

impl eframe::App for VizApp {
    fn ui(&mut self, ui: &mut Ui, _frame: &mut eframe::Frame) {
        // keyboard shortcuts (skip while a text widget wants input)
        if !ui.ctx().egui_wants_keyboard_input() {
            let (space, n, r, e) = ui.input(|i| {
                (
                    i.key_pressed(Key::Space),
                    i.key_pressed(Key::N),
                    i.key_pressed(Key::R),
                    i.key_pressed(Key::E),
                )
            });
            let v = self.active();
            if space {
                v.toggle_play();
            }
            if n {
                v.step_once();
            }
            if r {
                v.restart_now();
            }
            if e {
                v.export_now();
            }
        }

        self.active().tick();

        egui::Panel::top("tnviz-top").show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.selectable_value(&mut self.tab, Tab::Dmrg, "DMRG");
                ui.selectable_value(&mut self.tab, Tab::Itebd, "iTEBD");
                ui.selectable_value(&mut self.tab, Tab::Ipeps, "iPEPS SU");
                ui.separator();
                egui::global_theme_preference_switch(ui);
                ui.separator();
                ui.weak(
                    "space: play/pause · n: step · r: restart · e: export · drag/scroll: pan & zoom",
                );
            });
            ui.separator();
            self.active().controls(ui);
            ui.add_space(4.0);
        });

        // hard cap: the analysis panel may never swallow the simulation,
        // whatever its content demands
        let max_plots = ui.ctx().content_rect().height() * 0.6;
        egui::Panel::bottom("tnviz-plots")
            .resizable(true)
            .default_size(230.0)
            .min_size(120.0)
            .max_size(max_plots)
            .show(ui, |ui| {
                // An in-Ui panel persists its size from the CONTENT's rect
                // each frame. Pin the content to the allocated height so the
                // stored size always equals the dragged size — otherwise any
                // over-/underfill ratchets the border every frame and
                // overrides manual drags.
                ui.set_min_height(ui.available_height());
                self.active().plots(ui);
            });

        egui::CentralPanel::default().show(ui, |ui| {
            self.active().canvas(ui);
        });

        if self.active().running() {
            ui.ctx().request_repaint_after(Duration::from_millis(33));
        } else {
            // keep pulse animations settling briefly after completion
            ui.ctx().request_repaint_after(Duration::from_millis(250));
        }
    }
}
