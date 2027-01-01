//! tnlib algorithm visualizer: animated, interactive tensor-network runs.
//! Run on a machine with a display: `cargo run --release -p tn-viz`.

mod app;
mod dmrg_view;
mod export;
mod ipeps_view;
mod itebd_view;
mod state;
mod ui;
mod worker;

fn main() -> eframe::Result {
    let options = eframe::NativeOptions {
        viewport: eframe::egui::ViewportBuilder::default()
            .with_inner_size([1240.0, 800.0])
            .with_title("tnlib visualizer"),
        ..Default::default()
    };
    eframe::run_native(
        "tnlib visualizer",
        options,
        Box::new(|_cc| Ok(Box::new(app::VizApp::default()))),
    )
}
