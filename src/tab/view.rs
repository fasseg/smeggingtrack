//! Tab staff / drum grid renderer with playback cursor.

use super::{TabBeat, TabDoc, TabScore, TabTrack, TrackKind};
use eframe::egui::{self, Align2, Color32, FontId, Pos2, Rect, ScrollArea, Sense, Stroke, Vec2};

const LINE_GAP: f32 = 15.0;
const HEADER: f32 = 24.0;
const FOOTER: f32 = 14.0;
const LABEL_W: f32 = 52.0;
const BEAT_W: f32 = 26.0;
const MIN_MEASURE_W: f32 = 90.0;
const NOTE_NAMES: [&str; 12] = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"];

pub struct TabView {
    pub track: usize,
    pub follow: bool,
    /// Seconds added to audio time to get tab time.
    pub offset: f32,
    last_measure: Option<usize>,
}

impl Default for TabView {
    fn default() -> Self {
        Self::new(0, 0.0)
    }
}

/// Drum row: (sort order, label, glyph).
fn drum_row(note: u8) -> (u8, &'static str, &'static str) {
    match note {
        49 | 52 | 55 | 57 => (0, "Crash", "x"),
        51 | 53 | 59 => (1, "Ride", "x"),
        46 => (2, "Hi-hat", "o"),
        42 | 44 => (2, "Hi-hat", "x"),
        48 | 50 => (3, "Tom 1", "●"),
        45 | 47 => (4, "Tom 2", "●"),
        41 | 43 => (5, "Floor", "●"),
        37 => (6, "Snare", "x"),
        38..=40 => (6, "Snare", "●"),
        35 | 36 => (7, "Kick", "●"),
        _ => (8, "Perc", "●"),
    }
}

/// Staff rows: label + mapping from note key to row index.
struct Lanes {
    labels: Vec<String>,
    row_of: Box<dyn Fn(u8) -> Option<usize>>,
    drums: bool,
}

fn lanes(track: &TabTrack) -> Lanes {
    match &track.kind {
        TrackKind::Strings(tuning) => {
            let n: usize = tuning.len();
            Lanes {
                labels: tuning.iter().map(|m| NOTE_NAMES[usize::from(*m) % 12].to_string()).collect(),
                row_of: Box::new(move |k: u8| (usize::from(k) < n).then_some(usize::from(k))),
                drums: false,
            }
        }
        TrackKind::Drums => {
            let mut used: Vec<(u8, &'static str)> = track
                .measures
                .iter()
                .flatten()
                .flat_map(|b| b.notes.iter())
                .map(|n| {
                    let (o, l, _) = drum_row(n.key);
                    (o, l)
                })
                .collect();
            used.sort_unstable();
            used.dedup();
            let orders: Vec<u8> = used.iter().map(|(o, _)| *o).collect();
            Lanes {
                labels: used.iter().map(|(_, l)| (*l).to_string()).collect(),
                row_of: Box::new(move |k: u8| orders.iter().position(|o| *o == drum_row(k).0)),
                drums: true,
            }
        }
    }
}

fn measure_width(beats: &[TabBeat]) -> f32 {
    (beats.len() as f32 * BEAT_W + 24.0).max(MIN_MEASURE_W)
}

impl TabView {
    pub fn new(track: usize, offset: f32) -> Self {
        Self { track, follow: true, offset, last_measure: None }
    }

    pub fn show(&mut self, ui: &mut egui::Ui, doc: &TabDoc, audio_secs: f64, playing: bool) {
        match doc {
            TabDoc::Text(t) => {
                ScrollArea::both().auto_shrink(false).show(ui, |ui| {
                    ui.add(egui::Label::new(egui::RichText::new(t).monospace()).extend());
                });
            }
            TabDoc::Score(s) => self.show_score(ui, s, audio_secs, playing),
        }
    }

    fn show_score(&mut self, ui: &mut egui::Ui, score: &TabScore, audio_secs: f64, playing: bool) {
        let Some(track) = score.tracks.get(self.track) else {
            ui.label("This tab has no tracks.");
            return;
        };
        let lanes: Lanes = lanes(track);
        let n_lanes: usize = lanes.labels.len().max(1);
        let row_h: f32 = HEADER + (n_lanes as f32 - 1.0) * LINE_GAP + FOOTER + 10.0;
        let cursor: Option<(usize, f32)> = score.locate(audio_secs + f64::from(self.offset));

        ScrollArea::vertical().auto_shrink(false).show(ui, |ui| {
            let avail: f32 = ui.available_width() - LABEL_W - 4.0;
            // Greedy line breaking, then justify.
            let mut rows: Vec<Vec<(usize, f32)>> = vec![Vec::new()];
            let mut used: f32 = 0.0;
            for (i, beats) in track.measures.iter().enumerate() {
                let w: f32 = measure_width(beats).min(avail);
                if used + w > avail && !rows.last().unwrap().is_empty() {
                    rows.push(Vec::new());
                    used = 0.0;
                }
                rows.last_mut().unwrap().push((i, w));
                used += w;
            }
            let last_row: usize = rows.len() - 1;
            for (ri, row) in rows.iter().enumerate() {
                let total: f32 = row.iter().map(|(_, w)| w).sum();
                let scale: f32 = if ri < last_row && total > 0.0 { avail / total } else { 1.0 };
                let (rect, _) = ui.allocate_exact_size(Vec2::new(ui.available_width(), row_h), Sense::hover());
                if !ui.is_rect_visible(rect) && cursor.is_none_or(|(m, _)| !row.iter().any(|(i, _)| *i == m)) {
                    continue;
                }
                let painter: egui::Painter = ui.painter_at(rect);
                let fg: Color32 = ui.visuals().text_color();
                let dim: Color32 = ui.visuals().weak_text_color();
                let bg: Color32 = ui.visuals().panel_fill;
                let top: f32 = rect.top() + HEADER;
                let lane_y = |r: usize| top + r as f32 * LINE_GAP;
                let x0: f32 = rect.left() + LABEL_W;
                let x_end: f32 = x0 + total * scale;

                for (r, l) in lanes.labels.iter().enumerate() {
                    painter.text(Pos2::new(rect.left() + 4.0, lane_y(r)), Align2::LEFT_CENTER, l, FontId::monospace(10.0), dim);
                    let stroke: Stroke = if lanes.drums { Stroke::new(0.5, dim.gamma_multiply(0.5)) } else { Stroke::new(1.0, dim) };
                    painter.line_segment([Pos2::new(x0, lane_y(r)), Pos2::new(x_end, lane_y(r))], stroke);
                }

                let mut x: f32 = x0;
                for (mi, w) in row {
                    let mw: f32 = w * scale;
                    let info = &score.measures[*mi];
                    let m_rect: Rect = Rect::from_min_max(Pos2::new(x, top - 6.0), Pos2::new(x + mw, lane_y(n_lanes - 1) + 6.0));
                    let is_cur: bool = cursor.is_some_and(|(m, _)| m == *mi);
                    if is_cur {
                        painter.rect_filled(m_rect, 2.0, ui.visuals().selection.bg_fill.gamma_multiply(0.25));
                    }
                    painter.line_segment([Pos2::new(x, top), Pos2::new(x, lane_y(n_lanes - 1))], Stroke::new(1.0, fg));
                    painter.text(Pos2::new(x + 2.0, top - 16.0), Align2::LEFT_CENTER, format!("{}", mi + 1), FontId::proportional(9.0), dim);
                    let prev = mi.checked_sub(1).map(|p| &score.measures[p]);
                    let mut label_x: f32 = x + 18.0;
                    if prev.is_none_or(|p| p.num != info.num || p.den != info.den) {
                        let t: String = format!("{}/{}", info.num, info.den);
                        painter.text(Pos2::new(label_x, top - 16.0), Align2::LEFT_CENTER, &t, FontId::proportional(9.0), fg);
                        label_x += 26.0;
                    }
                    if prev.is_none_or(|p| (p.tempo - info.tempo).abs() > 0.01) {
                        let t: String = format!("♩={}", info.tempo.round());
                        painter.text(Pos2::new(label_x, top - 16.0), Align2::LEFT_CENTER, &t, FontId::proportional(9.0), fg);
                        label_x += 40.0;
                    }
                    if let Some(mk) = &info.marker {
                        painter.text(Pos2::new(label_x, top - 16.0), Align2::LEFT_CENTER, mk, FontId::proportional(11.0), Color32::from_rgb(230, 170, 60));
                    }
                    if info.repeat_open {
                        painter.text(Pos2::new(x + 4.0, top + (n_lanes as f32 - 1.0) * LINE_GAP * 0.5), Align2::LEFT_CENTER, "‖:", FontId::proportional(12.0), fg);
                    }
                    if info.repeat_close > 1 {
                        let t: String = format!(":‖×{}", info.repeat_close);
                        painter.text(Pos2::new(x + mw - 2.0, top - 16.0), Align2::RIGHT_CENTER, &t, FontId::proportional(9.0), fg);
                    }

                    let pad: f32 = 12.0;
                    let inner: f32 = mw - 2.0 * pad;
                    let beat_x = |pos: f32| x + pad + pos * inner;
                    for beat in &track.measures[*mi] {
                        let bx: f32 = beat_x(beat.pos);
                        for n in &beat.notes {
                            let Some(r) = (lanes.row_of)(n.key) else { continue };
                            let y: f32 = lane_y(r);
                            if lanes.drums {
                                let glyph: &str = drum_row(n.key).2;
                                painter.text(Pos2::new(bx, y), Align2::CENTER_CENTER, glyph, FontId::proportional(12.0), fg);
                            } else {
                                let t: String = if n.dead {
                                    "x".into()
                                } else if n.tie {
                                    format!("({})", n.fret)
                                } else {
                                    n.fret.to_string()
                                };
                                let font: FontId = FontId::monospace(11.0);
                                let wide: f32 = 7.0 * t.len() as f32;
                                painter.rect_filled(Rect::from_center_size(Pos2::new(bx, y), Vec2::new(wide + 2.0, 12.0)), 0.0, bg);
                                painter.text(Pos2::new(bx, y), Align2::CENTER_CENTER, t, font, if n.tie { dim } else { fg });
                            }
                        }
                        // Rhythm hint: stem length shrinks with note value.
                        if !beat.notes.is_empty() {
                            let stem: f32 = (beat.len * 4.0).clamp(0.25, 1.0) * 8.0 + 2.0;
                            let y0: f32 = lane_y(n_lanes - 1) + 6.0;
                            painter.line_segment([Pos2::new(bx, y0), Pos2::new(bx, y0 + stem)], Stroke::new(1.0, dim));
                        }
                    }
                    if let Some((_, frac)) = cursor.filter(|(m, _)| m == mi) {
                        let cx: f32 = beat_x(frac);
                        painter.line_segment(
                            [Pos2::new(cx, top - 8.0), Pos2::new(cx, lane_y(n_lanes - 1) + 8.0)],
                            Stroke::new(2.0, Color32::from_rgb(90, 170, 255)),
                        );
                        if self.follow && playing && self.last_measure != Some(*mi) {
                            ui.scroll_to_rect(rect, Some(egui::Align::Center));
                        }
                    }
                    x += mw;
                }
                painter.line_segment([Pos2::new(x_end, top), Pos2::new(x_end, lane_y(n_lanes - 1))], Stroke::new(1.0, fg));
            }
        });
        self.last_measure = cursor.map(|(m, _)| m);
    }
}
