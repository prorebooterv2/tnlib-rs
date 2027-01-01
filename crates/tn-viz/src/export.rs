//! Snapshot export: CSV data + hand-rendered SVG plots of the current
//! step, written to `tn-viz-exports/<algo>-<timestamp>/`. All builders
//! are pure (data → String) and unit-tested headlessly; only
//! `write_snapshot` touches the filesystem.

use std::fmt::Write as _;
use std::path::PathBuf;

/// One exportable plot series.
pub struct Series<'a> {
    pub name: &'a str,
    /// (x, y) points, already in the coordinates to plot (log applied
    /// by the caller if wanted).
    pub points: Vec<[f64; 2]>,
}

/// Everything a tab hands to the exporter.
pub struct Snapshot<'a> {
    /// e.g. "dmrg-heisenberg-u1"; becomes part of the directory name.
    pub algo: &'a str,
    /// Free-form key/value metadata (model, sizes, step counters, energy).
    pub metadata: Vec<(&'a str, String)>,
    /// Convergence-style trace (x, y) with axis captions.
    pub convergence: (Series<'a>, &'a str, &'a str),
    /// Per-bond profile rows: (bond, S, chi, trunc_err, sectors-as-text).
    pub profile: Vec<(usize, f64, usize, f64, String)>,
    /// All bond spectra: (bond, i, s).
    pub spectra: Vec<(usize, usize, f64)>,
    /// The selected bond's spectrum for the SVG, if any.
    pub selected_spectrum: Option<(usize, Vec<f64>)>,
}

// ---------------------------------------------------------------- CSV

pub fn csv_convergence(s: &Series, xlab: &str, ylab: &str) -> String {
    let mut out = format!("{xlab},{ylab}\n");
    for [x, y] in &s.points {
        let _ = writeln!(out, "{x},{y}");
    }
    out
}

pub fn csv_profile(rows: &[(usize, f64, usize, f64, String)]) -> String {
    let mut out = String::from("bond,entropy,chi,truncation_err,sectors\n");
    for (b, s, chi, terr, sec) in rows {
        let _ = writeln!(out, "{b},{s},{chi},{terr},\"{sec}\"");
    }
    out
}

pub fn csv_spectra(rows: &[(usize, usize, f64)]) -> String {
    let mut out = String::from("bond,index,s\n");
    for (b, i, s) in rows {
        let _ = writeln!(out, "{b},{i},{s}");
    }
    out
}

pub fn json_metadata(pairs: &[(&str, String)]) -> String {
    let mut out = String::from("{\n");
    for (i, (k, v)) in pairs.iter().enumerate() {
        let comma = if i + 1 == pairs.len() { "" } else { "," };
        // numbers pass through bare; everything else is quoted
        if v.parse::<f64>().is_ok() {
            let _ = writeln!(out, "  \"{k}\": {v}{comma}");
        } else {
            let escaped = v.replace('\\', "\\\\").replace('"', "\\\"");
            let _ = writeln!(out, "  \"{k}\": \"{escaped}\"{comma}");
        }
    }
    out.push('}');
    out.push('\n');
    out
}

// ---------------------------------------------------------------- SVG

const W: f64 = 640.0;
const H: f64 = 400.0;
const ML: f64 = 64.0; // margins
const MR: f64 = 16.0;
const MT: f64 = 28.0;
const MB: f64 = 48.0;
const BLUE: &str = "#2a78d6";
const INK: &str = "#0b0b0b";
const MUTED: &str = "#52514e";
const GRID: &str = "#d9d8d4";

#[derive(Clone, Copy, PartialEq)]
pub enum Mark {
    Line,
    Bars,
    Dots,
}

fn nice_ticks(lo: f64, hi: f64, n: usize) -> Vec<f64> {
    if !(hi - lo).is_finite() || hi <= lo {
        return vec![lo];
    }
    let raw = (hi - lo) / n as f64;
    let mag = 10f64.powf(raw.log10().floor());
    let step = [1.0, 2.0, 5.0, 10.0]
        .iter()
        .map(|m| m * mag)
        .find(|s| (hi - lo) / s <= n as f64 + 0.5)
        .unwrap_or(mag * 10.0);
    let start = (lo / step).ceil() * step;
    let mut t = Vec::new();
    let mut v = start;
    while v <= hi + 1e-12 * step {
        t.push(v);
        v += step;
    }
    t
}

fn fmt_tick(v: f64) -> String {
    if v == 0.0 {
        "0".into()
    } else if v.abs() >= 1e4 || v.abs() < 1e-3 {
        format!("{v:.1e}")
    } else {
        let s = format!("{v:.4}");
        s.trim_end_matches('0').trim_end_matches('.').to_string()
    }
}

/// A single-series plot as a standalone SVG document (light styling,
/// reference-palette hues, one axis, recessive grid).
pub fn svg_plot(title: &str, xlab: &str, ylab: &str, s: &Series, mark: Mark) -> String {
    let pts = &s.points;
    let (mut xlo, mut xhi) = (f64::INFINITY, f64::NEG_INFINITY);
    let (mut ylo, mut yhi) = (f64::INFINITY, f64::NEG_INFINITY);
    for [x, y] in pts {
        xlo = xlo.min(*x);
        xhi = xhi.max(*x);
        ylo = ylo.min(*y);
        yhi = yhi.max(*y);
    }
    if pts.is_empty() {
        xlo = 0.0;
        xhi = 1.0;
        ylo = 0.0;
        yhi = 1.0;
    }
    if xhi == xlo {
        xhi = xlo + 1.0;
    }
    if yhi == ylo {
        yhi = ylo + 1.0;
    }
    if mark == Mark::Bars {
        ylo = ylo.min(0.0);
        xlo -= 0.5;
        xhi += 0.5;
    }
    let pad = (yhi - ylo) * 0.06;
    let (ylo, yhi) = (ylo - pad, yhi + pad);

    let px = |x: f64| ML + (x - xlo) / (xhi - xlo) * (W - ML - MR);
    let py = |y: f64| H - MB - (y - ylo) / (yhi - ylo) * (H - MT - MB);

    let mut svg = format!(
        r##"<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" font-family="sans-serif">
<rect width="{W}" height="{H}" fill="#fcfcfb"/>
<text x="{ML}" y="18" font-size="13" fill="{INK}">{title}</text>
"##
    );
    // grid + ticks
    for ty in nice_ticks(ylo, yhi, 5) {
        let y = py(ty);
        let _ = writeln!(
            svg,
            r#"<line x1="{ML}" y1="{y:.1}" x2="{:.1}" y2="{y:.1}" stroke="{GRID}" stroke-width="1"/>
<text x="{:.1}" y="{:.1}" font-size="10" fill="{MUTED}" text-anchor="end">{}</text>"#,
            W - MR,
            ML - 6.0,
            y + 3.0,
            fmt_tick(ty)
        );
    }
    for tx in nice_ticks(xlo, xhi, 6) {
        let x = px(tx);
        let _ = writeln!(
            svg,
            r#"<text x="{x:.1}" y="{:.1}" font-size="10" fill="{MUTED}" text-anchor="middle">{}</text>"#,
            H - MB + 16.0,
            fmt_tick(tx)
        );
    }
    // axes
    let _ = writeln!(
        svg,
        r#"<line x1="{ML}" y1="{MT}" x2="{ML}" y2="{:.1}" stroke="{MUTED}" stroke-width="1"/>
<line x1="{ML}" y1="{:.1}" x2="{:.1}" y2="{:.1}" stroke="{MUTED}" stroke-width="1"/>
<text x="{:.1}" y="{:.1}" font-size="11" fill="{INK}" text-anchor="middle">{xlab}</text>
<text x="14" y="{:.1}" font-size="11" fill="{INK}" text-anchor="middle" transform="rotate(-90 14 {:.1})">{ylab}</text>"#,
        H - MB,
        H - MB,
        W - MR,
        H - MB,
        (ML + W - MR) / 2.0,
        H - 10.0,
        (MT + H - MB) / 2.0,
        (MT + H - MB) / 2.0,
    );

    match mark {
        Mark::Line => {
            let mut d = String::new();
            for (i, [x, y]) in pts.iter().enumerate() {
                let cmd = if i == 0 { 'M' } else { 'L' };
                let _ = write!(d, "{cmd}{:.1},{:.1} ", px(*x), py(*y));
            }
            let _ = writeln!(
                svg,
                r#"<path d="{d}" fill="none" stroke="{BLUE}" stroke-width="2"/>"#
            );
        }
        Mark::Bars => {
            let bw = ((W - ML - MR) / pts.len().max(1) as f64 * 0.7).max(1.0);
            let y0 = py(0.0);
            for [x, y] in pts {
                let xc = px(*x);
                let yt = py(*y);
                let (top, hgt) = if yt < y0 {
                    (yt, y0 - yt)
                } else {
                    (y0, yt - y0)
                };
                let _ = writeln!(
                    svg,
                    r#"<rect x="{:.1}" y="{top:.1}" width="{bw:.1}" height="{hgt:.1}" rx="2" fill="{BLUE}"/>"#,
                    xc - bw / 2.0
                );
            }
        }
        Mark::Dots => {
            for [x, y] in pts {
                let _ = writeln!(
                    svg,
                    r#"<circle cx="{:.1}" cy="{:.1}" r="4" fill="{BLUE}"/>"#,
                    px(*x),
                    py(*y)
                );
            }
        }
    }
    svg.push_str("</svg>\n");
    svg
}

// ---------------------------------------------------------------- write

/// Write the snapshot; returns the created directory.
pub fn write_snapshot(base: &std::path::Path, snap: &Snapshot) -> std::io::Result<PathBuf> {
    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let dir = base.join(format!("{}-{stamp}", snap.algo));
    std::fs::create_dir_all(&dir)?;

    let (conv, xlab, ylab) = &snap.convergence;
    std::fs::write(
        dir.join("convergence.csv"),
        csv_convergence(conv, xlab, ylab),
    )?;
    std::fs::write(dir.join("profile.csv"), csv_profile(&snap.profile))?;
    std::fs::write(dir.join("spectra.csv"), csv_spectra(&snap.spectra))?;
    std::fs::write(dir.join("metadata.json"), json_metadata(&snap.metadata))?;

    std::fs::write(
        dir.join("convergence.svg"),
        svg_plot(conv.name, xlab, ylab, conv, Mark::Line),
    )?;
    let profile_series = Series {
        name: "entanglement profile",
        points: snap
            .profile
            .iter()
            .map(|(b, s, ..)| [*b as f64, *s])
            .collect(),
    };
    std::fs::write(
        dir.join("profile.svg"),
        svg_plot(
            "entanglement profile",
            "bond",
            "S (von Neumann)",
            &profile_series,
            Mark::Bars,
        ),
    )?;
    if let Some((k, spec)) = &snap.selected_spectrum {
        let series = Series {
            name: "schmidt spectrum",
            points: spec
                .iter()
                .enumerate()
                .filter(|(_, s)| **s > 0.0)
                .map(|(i, s)| [i as f64, s.log10()])
                .collect(),
        };
        std::fs::write(
            dir.join("spectrum.svg"),
            svg_plot(
                &format!("Schmidt spectrum — bond {k}"),
                "index",
                "log10 s",
                &series,
                Mark::Dots,
            ),
        )?;
    }
    Ok(dir)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn series() -> Series<'static> {
        Series {
            name: "test",
            points: (0..40).map(|i| [i as f64, (-(i as f64)).exp()]).collect(),
        }
    }

    #[test]
    fn csv_builders_are_well_formed() {
        let s = series();
        let c = csv_convergence(&s, "step", "value");
        assert!(c.starts_with("step,value\n"));
        assert_eq!(c.lines().count(), 41);

        let p = csv_profile(&[(0, 0.69, 4, 1e-8, "{+1:2,-1:2}".into())]);
        assert!(p.contains("0,0.69,4,"));

        let sp = csv_spectra(&[(0, 0, 1.0), (0, 1, 0.5)]);
        assert_eq!(sp.lines().count(), 3);

        let j = json_metadata(&[("model", "TFIM \"g=1\"".into()), ("chi", "32".into())]);
        assert!(j.contains("\"chi\": 32"));
        assert!(j.contains("\\\"g=1\\\""));
    }

    #[test]
    fn svg_plots_are_valid_and_finite() {
        for mark in [Mark::Line, Mark::Bars, Mark::Dots] {
            let s = series();
            let svg = svg_plot("t", "x", "y", &s, mark);
            assert!(svg.starts_with("<svg"));
            assert!(svg.ends_with("</svg>\n"));
            assert!(!svg.contains("NaN") && !svg.contains("inf"));
        }
        // empty series must not panic
        let empty = Series {
            name: "e",
            points: vec![],
        };
        let svg = svg_plot("t", "x", "y", &empty, Mark::Line);
        assert!(svg.contains("</svg>"));
    }

    #[test]
    fn write_snapshot_creates_all_files() {
        let tmp = std::env::temp_dir().join(format!("tnviz-export-test-{}", std::process::id()));
        let snap = Snapshot {
            algo: "dmrg-test",
            metadata: vec![("model", "Heisenberg".into()), ("L", "8".into())],
            convergence: (series(), "update", "|E - E_best|"),
            profile: vec![(0, 0.5, 2, 1e-9, String::new())],
            spectra: vec![(0, 0, 1.0)],
            selected_spectrum: Some((0, vec![0.9, 0.1])),
        };
        let dir = write_snapshot(&tmp, &snap).unwrap();
        for f in [
            "convergence.csv",
            "profile.csv",
            "spectra.csv",
            "metadata.json",
            "convergence.svg",
            "profile.svg",
            "spectrum.svg",
        ] {
            assert!(dir.join(f).exists(), "{f} missing");
        }
        std::fs::remove_dir_all(&tmp).ok();
    }
}
