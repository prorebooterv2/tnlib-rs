//! Shared UI helpers: theme-aware palette (reference-palette slots),
//! sequential/diverging color maps, the canvas colorbar legend, and the
//! pan/zoom scene wrapper.

use eframe::egui::{self, Align2, Color32, FontId, Rect, Ui, pos2, vec2};

/// The two chart hues (reference palette slots 1–2, per theme) plus the
/// diverging pair used for site ⟨Sz⟩ tint.
pub struct Palette {
    pub seq_hi: Color32,
    pub seq_lo: Color32,
    pub accent: Color32,
    pub series: [Color32; 4],
}

pub fn palette(dark: bool) -> Palette {
    if dark {
        Palette {
            seq_hi: Color32::from_rgb(0x39, 0x87, 0xe5),
            seq_lo: Color32::from_rgb(0x3a, 0x41, 0x4d),
            accent: Color32::from_rgb(0xd9, 0x59, 0x26),
            series: [
                Color32::from_rgb(0x39, 0x87, 0xe5), // blue
                Color32::from_rgb(0xd9, 0x59, 0x26), // orange
                Color32::from_rgb(0x19, 0x9e, 0x70), // aqua
                Color32::from_rgb(0xc9, 0x85, 0x00), // yellow
            ],
        }
    } else {
        Palette {
            seq_hi: Color32::from_rgb(0x2a, 0x78, 0xd6),
            seq_lo: Color32::from_rgb(0xc9, 0xd2, 0xde),
            accent: Color32::from_rgb(0xeb, 0x68, 0x34),
            series: [
                Color32::from_rgb(0x2a, 0x78, 0xd6),
                Color32::from_rgb(0xeb, 0x68, 0x34),
                Color32::from_rgb(0x1b, 0xaf, 0x7a),
                Color32::from_rgb(0xed, 0xa1, 0x00),
            ],
        }
    }
}

fn lerp8(a: u8, b: u8, t: f32) -> u8 {
    (a as f32 + (b as f32 - a as f32) * t) as u8
}

/// Sequential single-hue ramp (magnitude), t ∈ [0, 1].
pub fn seq_color(p: &Palette, t: f64) -> Color32 {
    let t = t.clamp(0.0, 1.0) as f32;
    Color32::from_rgb(
        lerp8(p.seq_lo.r(), p.seq_hi.r(), t),
        lerp8(p.seq_lo.g(), p.seq_hi.g(), t),
        lerp8(p.seq_lo.b(), p.seq_hi.b(), t),
    )
}

/// Diverging map for polarity, t ∈ [−1, 1]: seq-hue ← gray → accent-hue.
pub fn div_color(p: &Palette, t: f64, neutral: Color32) -> Color32 {
    let t = t.clamp(-1.0, 1.0) as f32;
    let (target, m) = if t >= 0.0 {
        (p.seq_hi, t)
    } else {
        (p.accent, -t)
    };
    Color32::from_rgb(
        lerp8(neutral.r(), target.r(), m),
        lerp8(neutral.g(), target.g(), m),
        lerp8(neutral.b(), target.b(), m),
    )
}

/// One-line colorbar legend: gradient strip, 0 → max labels, caption.
pub fn colorbar(ui: &mut Ui, p: &Palette, max_label: f64, caption: &str) {
    ui.horizontal(|ui| {
        let (rect, _) = ui.allocate_exact_size(vec2(120.0, 12.0), egui::Sense::hover());
        let painter = ui.painter_at(rect);
        let n = 48;
        let w = rect.width() / n as f32;
        for i in 0..n {
            let t = i as f64 / (n - 1) as f64;
            painter.rect_filled(
                Rect::from_min_size(
                    pos2(rect.left() + i as f32 * w, rect.top()),
                    vec2(w + 0.5, rect.height()),
                ),
                0.0,
                seq_color(p, t),
            );
        }
        painter.text(
            rect.left_bottom() + vec2(0.0, 2.0),
            Align2::LEFT_TOP,
            "0",
            FontId::proportional(9.0),
            ui.visuals().weak_text_color(),
        );
        painter.text(
            rect.right_bottom() + vec2(0.0, 2.0),
            Align2::RIGHT_TOP,
            format!("{max_label:.2}"),
            FontId::proportional(9.0),
            ui.visuals().weak_text_color(),
        );
        ui.add_space(6.0);
        ui.weak(caption);
    });
    ui.add_space(6.0);
}

/// Pan/zoom canvas: fixed logical size inside an `egui::Scene`.
/// Returns the closure result; `reset` re-fits the view.
pub fn scene_canvas<R>(
    ui: &mut Ui,
    scene_rect: &mut Rect,
    reset: bool,
    draw: impl FnOnce(&mut Ui) -> R,
) -> R {
    if reset {
        *scene_rect = Rect::ZERO;
    }
    egui::Scene::new()
        .zoom_range(0.2..=8.0)
        .show(ui, scene_rect, draw)
        .inner
}
