//! Paginated score page: stacked instrument staves, collapsed repeats, auto-fit.

use super::notation::{self, Clef, MeasureCtx, Pen};
use super::{TabBeat, TabDoc, TabScore, TabTrack, TrackKind};
use crate::theme::{self, icon};
use eframe::egui::{self, Align2, Color32, FontId, Painter, Pos2, Rect, ScrollArea, Sense, Stroke, Vec2};

const LINE_GAP: f32 = 13.0;
const SYS_HEADER: f32 = 22.0;
const STAFF_PAD: f32 = 10.0;
const STAFF_GAP: f32 = 16.0;
const SYS_GAP: f32 = 12.0;
const LABEL_W: f32 = 58.0;
const BEAT_W: f32 = 22.0;
/// Notation needs room for accidentals and note heads.
const BEAT_W_NOTATION: f32 = 30.0;
/// Room for a stacked time signature at the start of a measure (notation).
const TIME_SIG_W: f32 = 18.0;
const REPEAT_W: f32 = 10.0;
const MIN_CELL_W: f32 = 70.0;
const MAX_SCALE: f32 = 1.3;
/// Below this the page gets hard to read; paginate instead.
pub const MIN_SCALE: f32 = 0.75;
const NAV_H: f32 = 26.0;
const NOTE_NAMES: [&str; 12] = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"];

pub struct TabView {
    /// Selected tracks, drawn top to bottom.
    pub tracks: Vec<usize>,
    pub follow: bool,
    pub collapse: bool,
    /// Standard notation instead of tab.
    pub notation: bool,
    /// Seconds added to audio time to get tab time.
    pub offset: f32,
    pub page: usize,
    pub pages: usize,
    last_cursor_page: Option<usize>,
}

impl Default for TabView {
    fn default() -> Self {
        Self::new(Vec::new(), 0.0)
    }
}

/// A written measure range played `reps` times in a row.
#[derive(Debug, PartialEq)]
struct Unit {
    start: usize,
    len: usize,
    reps: usize,
}

/// One displayed measure.
struct Cell {
    measure: usize,
    unit: usize,
    width: f32,
}

struct Lanes {
    labels: Vec<String>,
    drums: bool,
    /// Drum row order codes (drums only).
    orders: Vec<u8>,
    /// Set in notation mode.
    clef: Option<Clef>,
    top_pad: f32,
    bot_pad: f32,
}

impl Lanes {
    fn of(track: &TabTrack, notation_view: bool) -> Self {
        if notation_view {
            let clef: Clef = notation::clef_for(track);
            let (lo, hi) = notation::extent(track, clef);
            // Half-gaps beyond the staff plus room for stems/beams.
            let pad = |steps: i32| ((steps.max(0) + 7) as f32 * notation::GAP * 0.5).min(90.0);
            return Self { labels: Vec::new(), drums: false, orders: Vec::new(), clef: Some(clef), top_pad: pad(hi - 8), bot_pad: pad(-lo) };
        }
        let tab = |labels: Vec<String>, drums: bool, orders: Vec<u8>| Self { labels, drums, orders, clef: None, top_pad: STAFF_PAD, bot_pad: STAFF_PAD };
        match &track.kind {
            TrackKind::Strings(tuning) => tab(tuning.iter().map(|m| NOTE_NAMES[usize::from(*m) % 12].to_string()).collect(), false, Vec::new()),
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
                tab(used.iter().map(|(_, l)| (*l).to_string()).collect(), true, used.iter().map(|(o, _)| *o).collect())
            }
        }
    }

    fn row(&self, key: u8) -> Option<usize> {
        if self.drums {
            self.orders.iter().position(|o| *o == drum_row(key).0)
        } else {
            (usize::from(key) < self.labels.len()).then_some(usize::from(key))
        }
    }

    fn staff_h(&self) -> f32 {
        if self.clef.is_some() {
            4.0 * notation::GAP
        } else {
            (self.labels.len().max(1) as f32 - 1.0) * LINE_GAP
        }
    }

    fn height(&self) -> f32 {
        self.top_pad + self.staff_h() + self.bot_pad
    }
}

/// Drum row: (sort order, label, glyph).
fn drum_row(note: u8) -> (u8, &'static str, &'static str) {
    match note {
        49 | 52 | 55 | 57 => (0, "Crash", "x"),
        51 | 53 | 59 => (1, "Ride", "x"),
        46 => (2, "Hi-hat", "o"),
        42 | 44 => (2, "Hi-hat", "x"),
        48 | 50 => (3, "Tom 1", "*"),
        45 | 47 => (4, "Tom 2", "*"),
        41 | 43 => (5, "Floor", "*"),
        37 => (6, "Snare", "x"),
        38..=40 => (6, "Snare", "*"),
        35 | 36 => (7, "Kick", "*"),
        _ => (8, "Perc", "*"),
    }
}

/// Sensible default parts: first guitar-ish, first bass-ish, first drum track.
pub fn default_tracks(score: &TabScore) -> Vec<usize> {
    let is_bass = notation::is_bass;
    let gtr: Option<usize> = score.tracks.iter().position(|t| matches!(t.kind, TrackKind::Strings(_)) && !is_bass(t));
    let bass: Option<usize> = score.tracks.iter().position(|t| matches!(t.kind, TrackKind::Strings(_)) && is_bass(t));
    let drums: Option<usize> = score.tracks.iter().position(|t| matches!(t.kind, TrackKind::Drums));
    let picked: Vec<usize> = [gtr, bass, drums].into_iter().flatten().collect();
    if picked.is_empty() && !score.tracks.is_empty() { vec![0] } else { picked }
}

fn same_measure(score: &TabScore, tracks: &[usize], a: usize, b: usize) -> bool {
    let (ma, mb) = (&score.measures[a], &score.measures[b]);
    ma.num == mb.num
        && ma.den == mb.den
        && tracks.iter().all(|t| {
            let tr: &TabTrack = &score.tracks[*t];
            tr.measures.get(a) == tr.measures.get(b)
        })
}

/// Group consecutive identical measures / short patterns (up to 4 bars).
fn units(score: &TabScore, tracks: &[usize], collapse: bool) -> Vec<Unit> {
    let n: usize = score.measures.len();
    let mut out: Vec<Unit> = Vec::new();
    let mut i: usize = 0;
    while i < n {
        let mut best: Unit = Unit { start: i, len: 1, reps: 1 };
        if collapse {
            for k in 1..=4usize {
                let mut reps: usize = 1;
                'grow: while i + (reps + 1) * k <= n {
                    for j in 0..k {
                        let (a, b) = (i + j, i + reps * k + j);
                        // Don't swallow section markers or repeat signs.
                        let m = &score.measures[b];
                        if m.marker.is_some() || m.repeat_open || m.repeat_close > 0 || score.measures[b - 1].repeat_close > 0 {
                            break 'grow;
                        }
                        if !same_measure(score, tracks, a, b) {
                            break 'grow;
                        }
                    }
                    reps += 1;
                }
                if reps >= 2 && reps * k > best.reps * best.len {
                    best = Unit { start: i, len: k, reps };
                }
            }
        }
        i += best.len * best.reps;
        out.push(best);
    }
    out
}

struct Layout {
    scale: f32,
    /// systems[page][system] = cell index range.
    pages: Vec<Vec<std::ops::Range<usize>>>,
    sys_h: f32,
}

fn break_systems(cells: &[Cell], avail_w: f32) -> Vec<std::ops::Range<usize>> {
    let mut out: Vec<std::ops::Range<usize>> = Vec::new();
    let mut start: usize = 0;
    let mut used: f32 = 0.0;
    for (i, c) in cells.iter().enumerate() {
        let w: f32 = c.width.min(avail_w);
        if used + w > avail_w && i > start {
            out.push(start..i);
            start = i;
            used = 0.0;
        }
        used += w;
    }
    if start < cells.len() {
        out.push(start..cells.len());
    }
    out
}

/// Largest scale where everything fits one page; else paginate at MIN_SCALE.
fn layout(cells: &[Cell], sys_h: f32, size: Vec2) -> Layout {
    let mut scale: f32 = MAX_SCALE;
    while scale >= MIN_SCALE - 1e-3 {
        let avail_w: f32 = size.x / scale - LABEL_W;
        let systems = break_systems(cells, avail_w);
        if systems.len() as f32 * sys_h * scale <= size.y {
            return Layout { scale, pages: vec![systems], sys_h };
        }
        scale -= 0.05;
    }
    let scale: f32 = MIN_SCALE;
    let systems = break_systems(cells, size.x / scale - LABEL_W);
    let per_page: usize = ((size.y / (sys_h * scale)).floor() as usize).max(1);
    Layout { scale, pages: systems.chunks(per_page).map(<[_]>::to_vec).collect(), sys_h }
}

impl TabView {
    pub fn new(tracks: Vec<usize>, offset: f32) -> Self {
        Self { tracks, follow: true, collapse: true, notation: false, offset, page: 0, pages: 1, last_cursor_page: None }
    }

    pub fn turn(&mut self, delta: i32) {
        let p: i32 = (self.page as i32 + delta).clamp(0, self.pages.saturating_sub(1) as i32);
        self.page = p as usize;
    }

    pub fn show(&mut self, ui: &mut egui::Ui, doc: &TabDoc, audio_secs: f64, playing: bool) {
        match doc {
            TabDoc::Text(t) => {
                self.pages = 1;
                ScrollArea::both().auto_shrink(false).show(ui, |ui| {
                    ui.add(egui::Label::new(egui::RichText::new(t).monospace()).extend());
                });
            }
            TabDoc::Score(s) => self.show_score(ui, s, audio_secs, playing),
        }
    }

    fn show_score(&mut self, ui: &mut egui::Ui, score: &TabScore, audio_secs: f64, playing: bool) {
        self.tracks.retain(|t| *t < score.tracks.len());
        if self.tracks.is_empty() || score.measures.is_empty() {
            ui.label("No parts selected.");
            return;
        }
        let tracks: Vec<usize> = self.tracks.clone();
        let lanes: Vec<Lanes> = tracks.iter().map(|t| Lanes::of(&score.tracks[*t], self.notation)).collect();
        let beat_w: f32 = if self.notation { BEAT_W_NOTATION } else { BEAT_W };
        let units: Vec<Unit> = units(score, &tracks, self.collapse);
        let mut cells: Vec<Cell> = Vec::new();
        let mut cell_of: Vec<usize> = vec![0; score.measures.len()];
        for (ui_idx, u) in units.iter().enumerate() {
            let first: usize = cells.len();
            for m in u.start..u.start + u.len {
                let beats: usize = tracks.iter().map(|t| score.tracks[*t].measures.get(m).map_or(0, Vec::len)).max().unwrap_or(0);
                let lead: f32 = if self.notation { sig_lead(score, m) } else { 0.0 };
                cells.push(Cell { measure: m, unit: ui_idx, width: (beats as f32 * beat_w + 24.0).max(MIN_CELL_W) + lead });
            }
            for r in 0..u.reps {
                for j in 0..u.len {
                    cell_of[u.start + r * u.len + j] = first + j;
                }
            }
        }
        let sys_h: f32 = SYS_HEADER + lanes.iter().map(Lanes::height).sum::<f32>()
            + STAFF_GAP * (lanes.len() as f32 - 1.0)
            + SYS_GAP;

        let full: Rect = ui.available_rect_before_wrap();
        let page_size: Vec2 = Vec2::new(full.width(), full.height() - NAV_H);
        let lay: Layout = layout(&cells, sys_h, page_size);
        self.pages = lay.pages.len();

        // Playback cursor → cell / page.
        let cursor: Option<(usize, usize, f32)> =
            score.locate(audio_secs + f64::from(self.offset)).map(|(m, f)| (m, cell_of[m], f));
        let cursor_page: Option<usize> = cursor.and_then(|(_, c, _)| lay.pages.iter().position(|p| p.iter().any(|r| r.contains(&c))));
        if self.follow && playing && cursor_page.is_some() && cursor_page != self.last_cursor_page {
            self.page = cursor_page.unwrap_or(0);
        }
        self.last_cursor_page = cursor_page;
        self.page = self.page.min(self.pages - 1);

        // Page navigation bar.
        ui.horizontal(|ui| {
            ui.set_height(NAV_H - 4.0);
            if ui.add_enabled(self.page > 0, egui::Button::new(theme::ic(icon::CARET_LEFT))).clicked() {
                self.turn(-1);
            }
            ui.label(format!("Page {} / {}", self.page + 1, self.pages));
            if ui.add_enabled(self.page + 1 < self.pages, egui::Button::new(theme::ic(icon::CARET_RIGHT))).clicked() {
                self.turn(1);
            }
            ui.weak(format!("zoom {:.0}%", lay.scale * 100.0));
            if self.collapse {
                let hidden: usize = score.measures.len() - cells.len();
                if hidden > 0 {
                    ui.weak(format!("· {hidden} repeated bars collapsed"));
                }
            }
        });

        let (rect, _) = ui.allocate_exact_size(page_size, Sense::hover());
        let painter: Painter = ui.painter_at(rect);
        let pal: std::sync::Arc<theme::Palette> = theme::palette(ui.ctx());
        let ctx = Ctx {
            painter: &painter,
            s: lay.scale,
            fg: pal.ink.into(),
            dim: pal.ink_dim.into(),
            bg: pal.paper.into(),
            sel: pal.cursor.alpha(if pal.dark { 0.25 } else { 0.14 }),
            cursor: pal.cursor.into(),
            marker: pal.marker.into(),
        };
        let Some(systems) = lay.pages.get(self.page) else { return };
        let mut y: f32 = rect.top();
        let last_sys: usize = systems.len().saturating_sub(1);
        for (si, range) in systems.iter().enumerate() {
            let sys_cells: &[Cell] = &cells[range.clone()];
            let natural: f32 = sys_cells.iter().map(|c| c.width).sum::<f32>();
            let avail: f32 = rect.width() / lay.scale - LABEL_W;
            // Justify all but a short final system.
            let stretch: f32 = if si < last_sys || natural > avail * 0.7 || self.page + 1 < self.pages {
                avail / natural.max(1.0)
            } else {
                1.0
            };
            let widths: Vec<f32> = sys_cells.iter().map(|c| c.width.min(avail) * stretch * lay.scale).collect();
            ctx.system(score, &tracks, &lanes, &units, sys_cells, &widths, rect.left(), y, cursor);
            y += lay.sys_h * lay.scale;
        }
    }
}

struct Ctx<'a> {
    painter: &'a Painter,
    s: f32,
    fg: Color32,
    dim: Color32,
    bg: Color32,
    sel: Color32,
    cursor: Color32,
    marker: Color32,
}

impl Ctx<'_> {
    fn pen(&self, top: f32) -> Pen<'_> {
        Pen { painter: self.painter, s: self.s, fg: self.fg, dim: self.dim, top }
    }

    fn text(&self, pos: Pos2, anchor: Align2, t: impl ToString, size: f32, color: Color32) {
        self.painter.text(pos, anchor, t, FontId::proportional(size * self.s), color);
    }

    #[allow(clippy::too_many_arguments)]
    fn system(
        &self,
        score: &TabScore,
        tracks: &[usize],
        lanes: &[Lanes],
        units: &[Unit],
        cells: &[Cell],
        widths: &[f32],
        left: f32,
        top: f32,
        cursor: Option<(usize, usize, f32)>,
    ) {
        let s: f32 = self.s;
        let x0: f32 = left + LABEL_W * s;
        let x_end: f32 = x0 + widths.iter().sum::<f32>();
        let head_y: f32 = top + 8.0 * s;

        // Staff y-ranges.
        let mut staff_tops: Vec<f32> = Vec::with_capacity(lanes.len());
        let mut y: f32 = top + SYS_HEADER * s;
        for l in lanes {
            staff_tops.push(y + l.top_pad * s);
            y += (l.height() + STAFF_GAP) * s;
        }
        let sys_bottom: f32 = staff_tops.last().copied().unwrap_or(y) + lanes.last().map_or(0.0, Lanes::staff_h) * s;

        // Cursor highlight first (behind everything).
        let mut cell_x: Vec<f32> = Vec::with_capacity(cells.len());
        let mut x: f32 = x0;
        for w in widths {
            cell_x.push(x);
            x += w;
        }
        let first_cell_global: Option<usize> = cells.first().map(|c| units[..c.unit].iter().map(|u| u.len).sum::<usize>() + (c.measure - units[c.unit].start));
        if let (Some((m, ci, _)), Some(base)) = (cursor, first_cell_global)
            && ci >= base
            && ci < base + cells.len()
        {
            let k: usize = ci - base;
            let r: Rect = Rect::from_min_max(Pos2::new(cell_x[k], top + 2.0 * s), Pos2::new(cell_x[k] + widths[k], sys_bottom + lanes.last().map_or(STAFF_PAD, |l| l.bot_pad) * s));
            self.painter.rect_filled(r, 3.0, self.sel);
            let _ = m;
        }

        // Track + lane labels.
        for ((ti, l), sy) in tracks.iter().zip(lanes).zip(&staff_tops) {
            let name: &str = &score.tracks[*ti].name;
            if let Some(clef) = l.clef {
                self.text(Pos2::new(left + 2.0 * s, sy - 1.4 * notation::GAP * s), Align2::LEFT_BOTTOM, name, 9.0, self.fg);
                let pen: Pen<'_> = self.pen(*sy);
                pen.staff(x0, x_end);
                pen.clef(clef, x0 - 10.0 * s);
                continue;
            }
            self.text(Pos2::new(left + 2.0 * s, sy - 3.0 * s), Align2::LEFT_BOTTOM, name, 9.0, self.fg);
            for (r, lab) in l.labels.iter().enumerate() {
                let ly: f32 = sy + r as f32 * LINE_GAP * s;
                self.text(Pos2::new(x0 - 4.0 * s, ly), Align2::RIGHT_CENTER, lab, 8.5, self.dim);
                let stroke: Stroke = if l.drums { Stroke::new(0.5, self.dim.gamma_multiply(0.5)) } else { Stroke::new(1.0, self.dim) };
                self.painter.line_segment([Pos2::new(x0, ly), Pos2::new(x_end, ly)], stroke);
            }
        }

        let mut prev_unit: Option<usize> = None;
        for (k, cell) in cells.iter().enumerate() {
            let (cx, cw): (f32, f32) = (cell_x[k], widths[k]);
            let m: usize = cell.measure;
            let info = &score.measures[m];
            let unit: &Unit = &units[cell.unit];

            // Header: number, time sig, tempo, marker.
            let mut hx: f32 = cx + 2.0 * s;
            self.text(Pos2::new(hx, head_y), Align2::LEFT_CENTER, m + 1, 8.0, self.dim);
            hx += 16.0 * s;
            let prev = m.checked_sub(1).map(|p| &score.measures[p]);
            let notation_view: bool = lanes.iter().any(|l| l.clef.is_some());
            let lead: f32 = if notation_view { sig_lead(score, m) * s } else { 0.0 };
            if !notation_view && time_sig_shown(score, m) {
                self.text(Pos2::new(hx, head_y), Align2::LEFT_CENTER, format!("{}/{}", info.num, info.den), 9.0, self.fg);
                hx += 24.0 * s;
            }
            if prev.is_none_or(|p| (p.tempo - info.tempo).abs() > 0.01) {
                self.text(Pos2::new(hx, head_y), Align2::LEFT_CENTER, format!("♩={}", info.tempo.round()), 9.0, self.fg);
                hx += 38.0 * s;
            }
            if let Some(mk) = &info.marker {
                self.text(Pos2::new(hx, head_y), Align2::LEFT_CENTER, mk, 11.0, self.marker);
            }

            // Collapsed block bracket "×N" (drawn once per unit per system).
            if unit.reps > 1 && prev_unit != Some(cell.unit) {
                let span: f32 = (k..cells.len()).take_while(|j| cells[*j].unit == cell.unit).map(|j| widths[j]).sum();
                let by: f32 = top + SYS_HEADER * s - 3.0 * s;
                let stroke: Stroke = Stroke::new(1.5, self.marker);
                self.painter.line_segment([Pos2::new(cx + 3.0 * s, by), Pos2::new(cx + span - 3.0 * s, by)], stroke);
                self.painter.line_segment([Pos2::new(cx + 3.0 * s, by), Pos2::new(cx + 3.0 * s, by + 4.0 * s)], stroke);
                self.painter.line_segment([Pos2::new(cx + span - 3.0 * s, by), Pos2::new(cx + span - 3.0 * s, by + 4.0 * s)], stroke);
                let mut label: String = format!("×{}", unit.reps);
                if let Some((pm, ci, _)) = cursor
                    && cells.iter().any(|c| c.unit == cell.unit && cell_index_matches(units, c, ci))
                {
                    label = format!("{}/{}", (pm - unit.start) / unit.len + 1, unit.reps);
                }
                self.text(Pos2::new(cx + span - 6.0 * s, head_y), Align2::RIGHT_CENTER, label, 10.0, self.marker);
            }
            prev_unit = Some(cell.unit);

            for ((ti, l), sy) in tracks.iter().zip(lanes).zip(&staff_tops) {
                let bottom: f32 = sy + l.staff_h() * s;
                self.painter.line_segment([Pos2::new(cx, *sy), Pos2::new(cx, bottom)], Stroke::new(1.0, self.fg));
                if info.repeat_open {
                    self.repeat_sign(cx, *sy, bottom, true);
                }
                if info.repeat_close > 1 {
                    self.repeat_sign(cx + cw, *sy, bottom, false);
                }
                if let Some(clef) = l.clef {
                    let pen: Pen<'_> = self.pen(*sy);
                    if time_sig_shown(score, m) {
                        let rep_w: f32 = if info.repeat_open { REPEAT_W * s } else { 0.0 };
                        pen.time_sig(cx + 4.0 * s + rep_w + TIME_SIG_W * s * 0.5, info.num, info.den);
                    }
                    let beats: &[TabBeat] = score.tracks[*ti].measures.get(m).map_or(&[], Vec::as_slice);
                    let ctx: MeasureCtx<'_> = MeasureCtx { track: &score.tracks[*ti], clef, beats, num: info.num, den: info.den };
                    notation::draw_measure(&pen, &ctx, &|f: f32| beat_x(cx, cw, lead, s, f));
                    continue;
                }
                let Some(beats) = score.tracks[*ti].measures.get(m) else { continue };
                self.beats(beats, l, cx, cw, *sy, bottom);
                // Tuplet numbers under the stems, grouped as in notation.
                for (a, b, n) in notation::tuplet_spans(beats, info.num, info.den, l.drums) {
                    let x: f32 = (beat_x(cx, cw, 0.0, s, a) + beat_x(cx, cw, 0.0, s, b)) * 0.5;
                    self.text(Pos2::new(x, bottom + 18.0 * s), Align2::CENTER_CENTER, n, 8.0, self.dim);
                }
            }

            if let Some((_, ci, frac)) = cursor
                && cell_index_matches(units, cell, ci)
            {
                let px: f32 = beat_x(cx, cw, lead, s, frac);
                self.painter.line_segment([Pos2::new(px, top + SYS_HEADER * s), Pos2::new(px, sys_bottom + 6.0 * s)], Stroke::new(2.0 * s.max(0.8), self.cursor));
            }
        }
        for (l, sy) in lanes.iter().zip(&staff_tops) {
            self.painter.line_segment([Pos2::new(x_end, *sy), Pos2::new(x_end, sy + l.staff_h() * s)], Stroke::new(1.0, self.fg));
        }
    }

    /// Thick + thin bar with two dots, facing into the repeated section.
    fn repeat_sign(&self, x: f32, top: f32, bottom: f32, open: bool) {
        let s: f32 = self.s;
        let dir: f32 = if open { 1.0 } else { -1.0 };
        self.painter.line_segment([Pos2::new(x + dir * 1.5 * s, top), Pos2::new(x + dir * 1.5 * s, bottom)], Stroke::new(3.0 * s, self.fg));
        self.painter.line_segment([Pos2::new(x + dir * 5.0 * s, top), Pos2::new(x + dir * 5.0 * s, bottom)], Stroke::new(1.0, self.fg));
        let mid: f32 = (top + bottom) * 0.5;
        // Five-line staff: dots in the 2nd and 3rd spaces.
        let five: bool = ((bottom - top) - 4.0 * notation::GAP * s).abs() < 0.5;
        let gap: f32 = if five { notation::GAP * s * 0.5 } else { ((bottom - top) * 0.18).max(3.0 * s) };
        for y in [mid - gap, mid + gap] {
            self.painter.circle_filled(Pos2::new(x + dir * 9.0 * s, y), 1.8 * s, self.fg);
        }
    }

    fn beats(&self, beats: &[TabBeat], l: &Lanes, cx: f32, cw: f32, top: f32, bottom: f32) {
        let s: f32 = self.s;
        for beat in beats {
            let bx: f32 = beat_x(cx, cw, 0.0, s, beat.pos);
            for n in &beat.notes {
                let Some(r) = l.row(n.key) else { continue };
                let y: f32 = top + r as f32 * LINE_GAP * s;
                if l.drums {
                    // "*" = filled note head (drawn; not every font has U+25CF).
                    match drum_row(n.key).2 {
                        "*" => {
                            self.painter.circle_filled(Pos2::new(bx, y), 3.4 * s, self.fg);
                        }
                        g => self.text(Pos2::new(bx, y), Align2::CENTER_CENTER, g, 11.0, self.fg),
                    }
                } else {
                    let t: String = if n.dead {
                        "x".into()
                    } else if n.tie {
                        format!("({})", n.fret)
                    } else {
                        n.fret.to_string()
                    };
                    let wide: f32 = 6.5 * s * t.len() as f32;
                    self.painter.rect_filled(Rect::from_center_size(Pos2::new(bx, y), Vec2::new(wide + 2.0, 11.0 * s)), 0.0, self.bg);
                    self.painter.text(Pos2::new(bx, y), Align2::CENTER_CENTER, t, FontId::monospace(10.0 * s), if n.tie { self.dim } else { self.fg });
                }
            }
            if !beat.notes.is_empty() {
                let stem: f32 = ((beat.len * 4.0).clamp(0.25, 1.0) * 7.0 + 2.0) * s;
                let y0: f32 = bottom + 4.0 * s;
                self.painter.line_segment([Pos2::new(bx, y0), Pos2::new(bx, y0 + stem)], Stroke::new(1.0, self.dim));
            }
        }
    }
}

/// x of a measure fraction inside a cell; `lead` reserves room for a time signature.
fn beat_x(cx: f32, cw: f32, lead: f32, s: f32, frac: f32) -> f32 {
    let pad: f32 = 10.0 * s;
    cx + pad + lead + frac * (cw - 2.0 * pad - lead)
}

/// Room before the first note: repeat sign and/or time signature (notation).
fn sig_lead(score: &TabScore, m: usize) -> f32 {
    let sig: f32 = if time_sig_shown(score, m) { TIME_SIG_W } else { 0.0 };
    let rep: f32 = if score.measures[m].repeat_open { REPEAT_W } else { 0.0 };
    sig + rep
}

/// First measure or a meter change.
fn time_sig_shown(score: &TabScore, m: usize) -> bool {
    m.checked_sub(1).map(|p| &score.measures[p]).is_none_or(|p| p.num != score.measures[m].num || p.den != score.measures[m].den)
}

/// Global cell index of `c` equals `ci`.
fn cell_index_matches(units: &[Unit], c: &Cell, ci: usize) -> bool {
    let base: usize = units[..c.unit].iter().map(|u| u.len).sum::<usize>();
    base + (c.measure - units[c.unit].start) == ci
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tab::{MeasureInfo, TabNote};

    fn score(pattern: &[u8]) -> TabScore {
        let beats = |f: u8| vec![TabBeat { pos: 0.0, len: 0.25, notes: vec![TabNote { key: 0, fret: f, tie: false, dead: false }], tuplet: None }];
        TabScore {
            title: String::new(),
            artist: String::new(),
            measures: pattern
                .iter()
                .map(|_| MeasureInfo { num: 4, den: 4, tempo: 120.0, marker: None, repeat_open: false, repeat_close: 0 })
                .collect(),
            tracks: vec![TabTrack { name: "G".into(), kind: TrackKind::Strings(vec![64]), measures: pattern.iter().map(|f| beats(*f)).collect() }],
            timeline: Vec::new(),
        }
    }

    #[test]
    fn collapses_bars_and_patterns() {
        // a a a b c b c b c d
        let s: TabScore = score(&[1, 1, 1, 2, 3, 2, 3, 2, 3, 4]);
        let u: Vec<Unit> = units(&s, &[0], true);
        assert_eq!(
            u,
            vec![
                Unit { start: 0, len: 1, reps: 3 },
                Unit { start: 3, len: 2, reps: 3 },
                Unit { start: 9, len: 1, reps: 1 }
            ]
        );
        assert_eq!(units(&s, &[0], false).len(), 10);
    }

    #[test]
    fn markers_break_collapse() {
        let mut s: TabScore = score(&[1, 1, 1, 1]);
        s.measures[2].marker = Some("Verse".into());
        let u: Vec<Unit> = units(&s, &[0], true);
        assert_eq!(u, vec![Unit { start: 0, len: 1, reps: 2 }, Unit { start: 2, len: 1, reps: 2 }]);
    }

    #[test]
    fn repeat_signs_break_collapse() {
        let mut s: TabScore = score(&[1, 1, 1]);
        s.measures[1].repeat_close = 2;
        let u: Vec<Unit> = units(&s, &[0], true);
        assert_eq!(u, vec![Unit { start: 0, len: 1, reps: 1 }, Unit { start: 1, len: 1, reps: 1 }, Unit { start: 2, len: 1, reps: 1 }]);
    }

    #[test]
    fn fits_or_paginates() {
        let cells = |n: usize| -> Vec<Cell> { (0..n).map(|i| Cell { measure: i, unit: i, width: 100.0 }).collect() };
        let small: Layout = layout(&cells(8), 100.0, Vec2::new(1000.0, 800.0));
        assert_eq!(small.pages.len(), 1);
        assert!(small.scale > 1.0);
        let big: Layout = layout(&cells(400), 100.0, Vec2::new(1000.0, 800.0));
        assert!(big.pages.len() > 1);
        assert!((big.scale - MIN_SCALE).abs() < 1e-6);
        let total: usize = big.pages.iter().flatten().map(|r| r.len()).sum();
        assert_eq!(total, 400);
    }
}
