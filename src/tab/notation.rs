//! Standard notation: staff positions, durations, and drawing of one measure on a 5-line staff.

use super::{TabBeat, TabNote, TabTrack, TrackKind};
use eframe::egui::{Align2, Color32, FontId, Painter, Pos2, Rect, Shape, Stroke, Vec2};
use std::collections::HashMap;

/// Unscaled distance between staff lines.
pub const GAP: f32 = 8.0;
/// Notated values (whole notes), largest first; dotted ones included.
const VALUES: [f32; 10] = [1.0, 0.75, 0.5, 0.375, 0.25, 0.1875, 0.125, 0.09375, 0.0625, 0.03125];
/// Dotted entries of `VALUES`.
const DOTTED: [f32; 4] = [0.75, 0.375, 0.1875, 0.09375];
const REST_VALUES: [f32; 6] = [1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125];
const EPS: f32 = 1e-4;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Clef {
    /// Treble clef sounding an octave lower (guitar).
    Treble8,
    /// Bass clef sounding an octave lower (bass guitar).
    Bass8,
    Perc,
}

pub fn is_bass(t: &TabTrack) -> bool {
    matches!(&t.kind, TrackKind::Strings(s) if s.iter().min().is_some_and(|m| *m < 36)) || t.name.to_lowercase().contains("bass")
}

pub fn clef_for(t: &TabTrack) -> Clef {
    match t.kind {
        TrackKind::Drums => Clef::Perc,
        TrackKind::Strings(_) if is_bass(t) => Clef::Bass8,
        TrackKind::Strings(_) => Clef::Treble8,
    }
}

/// Staff step (0 = bottom line, 8 = top line, odd = spaces) and sharp for a sounding MIDI pitch.
pub fn staff_pos(midi: u8, clef: Clef) -> (i32, bool) {
    const LETTER: [(i32, bool); 12] =
        [(0, false), (0, true), (1, false), (1, true), (2, false), (3, false), (3, true), (4, false), (4, true), (5, false), (5, true), (6, false)];
    let written: i32 = i32::from(midi) + 12; // both clefs are written an octave up
    let (letter, sharp) = LETTER[(written % 12) as usize];
    let diatonic: i32 = (written / 12 - 1) * 7 + letter;
    let bottom: i32 = match clef {
        Clef::Treble8 | Clef::Perc => 4 * 7 + 2, // E4
        Clef::Bass8 => 2 * 7 + 4,                // G2
    };
    (diatonic - bottom, sharp)
}

/// Drum kit position: (step, x head, feet voice).
fn drum_pos(note: u8) -> (i32, bool, bool) {
    match note {
        35 | 36 => (1, false, true),
        44 => (-1, true, true),
        38 | 40 => (5, false, false),
        37 | 39 => (5, true, false),
        42 | 46 => (9, true, false),
        49 | 52 | 55 | 57 => (10, true, false),
        51 | 53 | 59 => (8, true, false),
        48 | 50 => (7, false, false),
        45 | 47 => (6, false, false),
        43 => (3, false, false),
        41 => (2, false, false),
        _ => (7, true, false),
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct Head {
    step: i32,
    sharp: bool,
    cross: bool,
    tie: bool,
    open: bool,
}

/// `n` notes in the time of `m`.
pub type Tuplet = (u8, u8);

/// Tuplet group membership of an item: (group id, number shown).
type Tg = Option<(usize, u8)>;

/// `start` and the sounding position are in whole notes; `dur` is the notated (nominal) value.
#[derive(Debug, PartialEq)]
enum Item {
    Chord { start: f32, dur: f32, heads: Vec<Head>, tg: Tg },
    Rest { start: f32, dur: f32, tg: Tg },
}

impl Item {
    fn tg(&self) -> Tg {
        match self {
            Item::Chord { tg, .. } | Item::Rest { tg, .. } => *tg,
        }
    }
}

fn note_value(d: f32) -> Option<f32> {
    VALUES.iter().copied().find(|v| *v <= d + EPS)
}

fn is_one_of(d: f32, set: &[f32]) -> bool {
    set.iter().any(|v| (v - d).abs() < EPS)
}

/// On the 32nd-note grid.
fn on_grid(t: f32) -> bool {
    ((t * 32.0) - (t * 32.0).round()).abs() < 1e-3
}

fn valid(t: Option<Tuplet>) -> Option<Tuplet> {
    t.filter(|(n, m)| *n > 0 && *m > 0 && n != m)
}

/// Notated value and tuplet for a sounding length: the written tuplet, else an inferred triplet
/// when the length is no plain/dotted value but 3/2 of it is a plain one.
fn notate(len: f32, tuplet: Option<Tuplet>) -> (f32, Option<Tuplet>) {
    if let Some((n, m)) = valid(tuplet) {
        return (note_value(len * f32::from(n) / f32::from(m)).unwrap_or(0.03125), Some((n, m)));
    }
    if !is_one_of(len, &VALUES)
        && let Some(v) = REST_VALUES.iter().copied().find(|v| (v - len * 1.5).abs() < EPS)
    {
        return (v, Some((3, 2)));
    }
    (note_value(len).unwrap_or(0.03125), None)
}

/// Tuplet groups of a measure as notation shows them, for the tab view:
/// (first beat's position, last beat's position, number), positions as measure fractions.
pub fn tuplet_spans(beats: &[TabBeat], num: u8, den: u8, drums: bool) -> Vec<(f32, f32, u8)> {
    let mlen: f32 = f32::from(num) / f32::from(den.max(1));
    let b: Vec<(f32, f32, Option<Tuplet>, Vec<Head>)> = beats.iter().map(|b| (b.pos, b.len, b.tuplet, Vec::new())).collect();
    let mut out: Vec<(usize, f32, f32, u8)> = Vec::new();
    for it in items(&b, mlen, false, drums) {
        let Item::Chord { start, tg: Some((id, n)), .. } = it else { continue };
        let f: f32 = start / mlen.max(EPS);
        match out.iter_mut().find(|g| g.0 == id) {
            Some(g) => g.2 = f,
            None => out.push((id, f, f, n)),
        }
    }
    out.into_iter().map(|(_, a, b, n)| (a, b, n)).collect()
}

/// Rests covering `from..to` (whole notes): largest values that fit and start on their own grid.
fn rests(mut from: f32, to: f32, out: &mut Vec<Item>) {
    while to - from >= 1.0 / 64.0 {
        let aligned = |v: f32| ((from / v) - (from / v).round()).abs() < 1e-3;
        let Some(v) = REST_VALUES.iter().copied().find(|v| *v <= to - from + EPS && aligned(*v)) else { break };
        out.push(Item::Rest { start: from, dur: v, tg: None });
        from += v;
    }
}

/// Rests for `from..to`: tuplet rests inside a tuplet group's span, plain ones elsewhere.
fn gap(from: f32, to: f32, groups: &[(f32, f32, Tuplet)], out: &mut Vec<Item>) {
    let mut at: f32 = from;
    while to - at >= 1.0 / 64.0 {
        if let Some((id, &(_, end, (n, m)))) = groups.iter().enumerate().find(|(_, g)| g.0 - EPS <= at && at < g.1 - EPS) {
            let end: f32 = end.min(to);
            let mut left: f32 = (end - at) * f32::from(n) / f32::from(m);
            let mut t: f32 = at;
            while left >= 1.0 / 32.0 - EPS {
                let Some(v) = REST_VALUES.iter().copied().find(|v| *v <= left + EPS) else { break };
                out.push(Item::Rest { start: t, dur: v, tg: Some((id, n)) });
                t += v * f32::from(m) / f32::from(n);
                left -= v;
            }
            at = end;
        } else {
            let end: f32 = groups.iter().map(|g| g.0).filter(|s| *s > at + EPS).fold(to, f32::min);
            rests(at, end, out);
            at = end;
        }
    }
}

/// Chords and rests of one voice in a measure of `mlen` whole notes; beats are
/// (position, length, written tuplet, heads). Drum hits last until the next hit (at most a
/// quarter, or to the next beat when off the binary grid); their written length is meaningless.
fn items(beats: &[(f32, f32, Option<Tuplet>, Vec<Head>)], mlen: f32, with_rests: bool, drums: bool) -> Vec<Item> {
    // (start, notated value, sounding length, tuplet)
    let mut notes: Vec<(f32, f32, f32, Option<Tuplet>)> = Vec::with_capacity(beats.len());
    for (i, (pos, len, tuplet, _)) in beats.iter().enumerate() {
        let start: f32 = pos * mlen;
        let room: f32 = (beats.get(i + 1).map_or(mlen, |b| b.0 * mlen) - start).max(0.0);
        // Drums: the written tuplet goes with the meaningless written length; infer from spacing.
        let written: Option<Tuplet> = if drums { None } else { valid(*tuplet) };
        let len: f32 = if drums {
            if room > 0.25 + EPS && !on_grid(start) {
                // Off-grid hit before a gap: run to the next beat.
                ((start / 0.25 + EPS).floor() + 1.0) * 0.25 - start
            } else {
                0.25f32.min(room)
            }
        } else {
            len.min(room)
        };
        let (dur, tuplet) = notate(len, written);
        let sounding: f32 = tuplet.map_or(dur, |(n, m)| dur * f32::from(m) / f32::from(n));
        notes.push((start, dur, sounding, tuplet));
    }
    // Tuplet groups (start, end, ratio): from a note, `m` of the shortest value starting inside the
    // span, shrunk until stable (a quarter + eighth triplet is one triplet-eighth group).
    let mut groups: Vec<(f32, f32, Tuplet)> = Vec::new();
    let mut tg: Vec<Tg> = vec![None; notes.len()];
    let mut i: usize = 0;
    while i < notes.len() {
        let Some((n, m)) = notes[i].3 else {
            i += 1;
            continue;
        };
        let mut span: f32 = (notes[i].1 * f32::from(m)).max(1.0 / 64.0);
        // Off the binary grid (e.g. after a tuplet rest), the group starts at the span's grid point.
        let prev_end: f32 = groups.last().map_or(0.0, |g| g.1);
        let start = |span: f32| if on_grid(notes[i].0) { notes[i].0 } else { ((notes[i].0 / span + EPS).floor() * span).max(prev_end) };
        loop {
            let gs: f32 = start(span);
            let base: f32 = notes[i..]
                .iter()
                .take_while(|x| x.3 == Some((n, m)) && x.0 < gs + span - EPS)
                .map(|x| x.1)
                .fold(f32::MAX, f32::min);
            let shorter: f32 = (base * f32::from(m)).max(1.0 / 64.0);
            if shorter >= span - EPS {
                break;
            }
            span = shorter;
        }
        let gs: f32 = start(span);
        let j: usize = i + notes[i..].iter().take_while(|x| x.3 == Some((n, m)) && x.0 < gs + span - EPS).count().max(1);
        groups.push((gs, (gs + span).min(mlen.max(gs + EPS)), (n, m)));
        for t in &mut tg[i..j] {
            *t = Some((groups.len() - 1, n));
        }
        i = j;
    }
    let mut out: Vec<Item> = Vec::new();
    let mut t: f32 = 0.0;
    for (k, ((start, dur, sounding, _), beat)) in notes.iter().zip(beats).enumerate() {
        if with_rests {
            gap(t, *start, &groups, &mut out);
        }
        out.push(Item::Chord { start: *start, dur: *dur, heads: beat.3.clone(), tg: tg[k] });
        t = start + sounding;
    }
    if with_rests {
        if out.is_empty() {
            out.push(Item::Rest { start: 0.0, dur: mlen.max(1.0), tg: None });
        } else {
            gap(t, mlen, &groups, &mut out);
        }
    }
    out
}

fn flags(dur: f32) -> usize {
    match dur {
        d if d >= 0.25 - EPS => 0,
        d if d >= 0.125 - EPS => 1,
        d if d >= 0.0625 - EPS => 2,
        _ => 3,
    }
}

/// Pen for one staff: `top` is the y of the top line.
pub struct Pen<'a> {
    pub painter: &'a Painter,
    pub s: f32,
    pub fg: Color32,
    pub dim: Color32,
    pub top: f32,
}

impl Pen<'_> {
    fn g(&self) -> f32 {
        GAP * self.s
    }

    pub fn y(&self, step: i32) -> f32 {
        self.top + (8 - step) as f32 * self.g() * 0.5
    }

    fn line(&self, a: Pos2, b: Pos2, w: f32) {
        self.painter.line_segment([a, b], Stroke::new(w, self.fg));
    }

    pub fn staff(&self, x0: f32, x1: f32) {
        for k in 0..5 {
            let y: f32 = self.y(k * 2);
            self.painter.line_segment([Pos2::new(x0, y), Pos2::new(x1, y)], Stroke::new(1.0, self.dim));
        }
    }

    /// Smooth polyline through points given in gaps relative to `origin` (y up).
    fn curve(&self, origin: Pos2, pts: &[(f32, f32)], w: f32) {
        let g: f32 = self.g();
        let p: Vec<Pos2> = pts.iter().map(|(x, y)| Pos2::new(origin.x + x * g, origin.y - y * g)).collect();
        let mut out: Vec<Pos2> = Vec::new();
        for i in 0..p.len().saturating_sub(1) {
            let (p0, p1, p2, p3) = (p[i.saturating_sub(1)], p[i], p[i + 1], p[(i + 2).min(p.len() - 1)]);
            for k in 0..8 {
                let t: f32 = k as f32 / 8.0;
                let (t2, t3) = (t * t, t * t * t);
                let f = |a: f32, b: f32, c: f32, d: f32| 0.5 * (2.0 * b + (c - a) * t + (2.0 * a - 5.0 * b + 4.0 * c - d) * t2 + (3.0 * b - a - 3.0 * c + d) * t3);
                out.push(Pos2::new(f(p0.x, p1.x, p2.x, p3.x), f(p0.y, p1.y, p2.y, p3.y)));
            }
        }
        out.extend(p.last());
        self.painter.add(Shape::line(out, Stroke::new(w, self.fg)));
    }

    /// Clef centred at `x`.
    pub fn clef(&self, clef: Clef, x: f32) {
        let s: f32 = self.s;
        match clef {
            Clef::Treble8 => {
                let o: Pos2 = Pos2::new(x, self.y(0));
                let pts: [(f32, f32); 19] = [
                    (0.3, 1.1),
                    (0.0, 1.45),
                    (-0.45, 1.0),
                    (-0.2, 0.4),
                    (0.45, 0.35),
                    (0.8, 1.0),
                    (0.5, 1.9),
                    (-0.3, 2.6),
                    (-0.7, 3.4),
                    (-0.55, 4.5),
                    (-0.1, 5.1),
                    (0.15, 4.6),
                    (0.0, 3.6),
                    (-0.15, 2.0),
                    (-0.05, 0.0),
                    (0.05, -1.2),
                    (-0.2, -1.7),
                    (-0.55, -1.55),
                    (-0.5, -1.25),
                ];
                self.curve(o, &pts, 1.6 * s);
                self.painter.circle_filled(Pos2::new(x - 0.45 * self.g(), o.y + 1.4 * self.g()), 1.8 * s, self.fg);
                self.painter.text(Pos2::new(x, o.y + 2.1 * self.g()), Align2::CENTER_TOP, "8", FontId::proportional(7.0 * s), self.fg);
            }
            Clef::Bass8 => {
                let o: Pos2 = Pos2::new(x - 0.5 * self.g(), self.y(6));
                self.curve(o, &[(0.15, -0.1), (0.0, 0.3), (0.5, 0.5), (1.1, 0.1), (1.0, -1.0), (0.0, -2.4)], 1.8 * s);
                self.painter.circle_filled(Pos2::new(o.x + 0.15 * self.g(), o.y), 2.0 * s, self.fg);
                for st in [7, 5] {
                    self.painter.circle_filled(Pos2::new(o.x + 1.55 * self.g(), self.y(st)), 1.4 * s, self.fg);
                }
                self.painter.text(Pos2::new(x, self.y(0) + 0.6 * self.g()), Align2::CENTER_TOP, "8", FontId::proportional(7.0 * s), self.fg);
            }
            Clef::Perc => {
                for dx in [-2.5, 2.5] {
                    self.line(Pos2::new(x + dx * s, self.y(6)), Pos2::new(x + dx * s, self.y(2)), 3.0 * s);
                }
            }
        }
    }

    /// Stacked time signature centred at `x`.
    pub fn time_sig(&self, x: f32, num: u8, den: u8) {
        let f: FontId = FontId::proportional(2.2 * self.g());
        self.painter.text(Pos2::new(x, self.y(6)), Align2::CENTER_CENTER, num, f.clone(), self.fg);
        self.painter.text(Pos2::new(x, self.y(2)), Align2::CENTER_CENTER, den, f, self.fg);
    }

    fn ledgers(&self, x: f32, step: i32, half_w: f32) {
        let w: f32 = half_w + 0.35 * self.g();
        let mut k: i32 = -2;
        while k >= step {
            self.line(Pos2::new(x - w, self.y(k)), Pos2::new(x + w, self.y(k)), 1.0);
            k -= 2;
        }
        k = 10;
        while k <= step {
            self.line(Pos2::new(x - w, self.y(k)), Pos2::new(x + w, self.y(k)), 1.0);
            k += 2;
        }
    }

    fn sharp(&self, x: f32, y: f32) {
        let (g, s) = (self.g(), self.s);
        for dx in [-0.2, 0.2] {
            self.line(Pos2::new(x + dx * g, y - 0.9 * g), Pos2::new(x + dx * g, y + 0.9 * g), 1.0);
        }
        for dy in [-0.3, 0.3] {
            self.line(Pos2::new(x - 0.45 * g, y + dy * g + 0.12 * g), Pos2::new(x + 0.45 * g, y + dy * g - 0.12 * g), 2.0 * s);
        }
    }

    fn natural(&self, x: f32, y: f32) {
        let (g, s) = (self.g(), self.s);
        self.line(Pos2::new(x - 0.25 * g, y - 0.9 * g), Pos2::new(x - 0.25 * g, y + 0.4 * g), 1.0);
        self.line(Pos2::new(x + 0.25 * g, y - 0.4 * g), Pos2::new(x + 0.25 * g, y + 0.9 * g), 1.0);
        for dy in [-0.3, 0.3] {
            self.line(Pos2::new(x - 0.25 * g, y + dy * g + 0.1 * g), Pos2::new(x + 0.25 * g, y + dy * g - 0.1 * g), 1.8 * s);
        }
    }

    fn head(&self, c: Pos2, h: &Head, hollow: bool) {
        let g: f32 = self.g();
        let r: Vec2 = Vec2::new(0.62 * g, 0.45 * g);
        if h.cross {
            let d: f32 = 0.42 * g;
            self.line(Pos2::new(c.x - d, c.y - d), Pos2::new(c.x + d, c.y + d), 1.4 * self.s);
            self.line(Pos2::new(c.x - d, c.y + d), Pos2::new(c.x + d, c.y - d), 1.4 * self.s);
            if h.open {
                self.painter.circle_stroke(Pos2::new(c.x, self.y(12).min(c.y - 1.5 * g)), 0.35 * g, Stroke::new(1.0, self.fg));
            }
        } else if hollow {
            self.painter.add(Shape::ellipse_stroke(c, r, Stroke::new(1.5 * self.s, self.fg)));
        } else {
            self.painter.add(Shape::ellipse_filled(c, r, self.fg));
        }
    }

    fn rest(&self, x: f32, dur: f32) {
        let (g, s) = (self.g(), self.s);
        if dur >= 0.5 - EPS {
            // Whole rest hangs from line 4, half rest sits on line 3.
            let (y0, y1) = if dur >= 1.0 - EPS { (self.y(6), self.y(6) + 0.5 * g) } else { (self.y(4) - 0.5 * g, self.y(4)) };
            self.painter.rect_filled(Rect::from_x_y_ranges(x - 0.6 * g..=x + 0.6 * g, y0..=y1), 0.0, self.fg);
            return;
        }
        let o: Pos2 = Pos2::new(x, self.y(4));
        if dur >= 0.25 - EPS {
            self.curve(o, &[(-0.25, 1.5), (0.3, 0.85), (-0.2, 0.2), (0.3, -0.45), (-0.25, -0.6), (0.05, -1.25)], 2.0 * s);
            return;
        }
        let n: usize = flags(dur);
        let top: (f32, f32) = (0.35, 0.9);
        let bottom: (f32, f32) = (-0.25, 0.9 - 1.1 - n as f32 * 0.7);
        self.line(Pos2::new(o.x + top.0 * g, o.y - top.1 * g), Pos2::new(o.x + bottom.0 * g, o.y - bottom.1 * g), 1.4 * s);
        for k in 0..n {
            let fy: f32 = top.1 - k as f32 * 0.8;
            let fx: f32 = top.0 - k as f32 * 0.8 * 0.6 / (1.1 + n as f32 * 0.7);
            self.painter.circle_filled(Pos2::new(o.x + (fx - 0.55) * g, o.y - (fy - 0.15) * g), 0.25 * g, self.fg);
            self.line(Pos2::new(o.x + (fx - 0.55) * g, o.y - (fy - 0.25) * g), Pos2::new(o.x + fx * g, o.y - fy * g), 1.2 * s);
        }
    }
}

/// Everything needed to draw one measure of one track.
pub struct MeasureCtx<'a> {
    pub track: &'a TabTrack,
    pub clef: Clef,
    pub beats: &'a [TabBeat],
    pub num: u8,
    pub den: u8,
}

fn heads_of(track: &TabTrack, clef: Clef, n: &TabNote, feet: Option<bool>) -> Option<Head> {
    match &track.kind {
        TrackKind::Drums => {
            let (step, cross, is_feet) = drum_pos(n.key);
            (feet == Some(is_feet)).then_some(Head { step, sharp: false, cross, tie: false, open: n.key == 46 })
        }
        TrackKind::Strings(t) => {
            let midi: u8 = t.get(usize::from(n.key))?.saturating_add(n.fret);
            let (step, sharp) = staff_pos(midi, clef);
            Some(Head { step, sharp, cross: n.dead, tie: n.tie, open: false })
        }
    }
}

/// Draw one measure; `x_of` maps a measure fraction to x.
pub fn draw_measure(pen: &Pen<'_>, m: &MeasureCtx<'_>, x_of: &dyn Fn(f32) -> f32) {
    let mlen: f32 = f32::from(m.num) / f32::from(m.den.max(1));
    // Beam groups: a quarter, or a dotted quarter in compound x/8.
    let group: f32 = if m.den == 8 && m.num.is_multiple_of(3) { 0.375 } else { 0.25 };
    let voices: Vec<(Option<bool>, Option<bool>)> = match m.clef {
        Clef::Perc => vec![(Some(false), Some(true)), (Some(true), Some(false))],
        _ => vec![(None, None)],
    };
    let mut sharps: HashMap<i32, bool> = HashMap::new();
    for (feet, up) in voices {
        let beats: Vec<(f32, f32, Option<Tuplet>, Vec<Head>)> = m
            .beats
            .iter()
            .filter_map(|b| {
                let mut h: Vec<Head> = b.notes.iter().filter_map(|n| heads_of(m.track, m.clef, n, feet)).collect();
                h.sort_by_key(|x| x.step);
                // F and F♯ share a staff step; keep both.
                h.dedup_by_key(|x| (x.step, x.sharp));
                (!h.is_empty()).then_some((b.pos, b.len, b.tuplet, h))
            })
            .collect();
        let items: Vec<Item> = items(&beats, mlen, feet != Some(true), feet.is_some());
        draw_voice(pen, &items, up, group, mlen, x_of, &mut sharps);
    }
}

fn draw_voice(pen: &Pen<'_>, items: &[Item], up: Option<bool>, group: f32, mlen: f32, x_of: &dyn Fn(f32) -> f32, sharps: &mut HashMap<i32, bool>) {
    let g: f32 = pen.g();
    let s: f32 = pen.s;
    let frac = |t: f32| x_of(t / mlen.max(EPS));
    // Beamed runs: consecutive flagged chords in one beat group, or in one tuplet group.
    let mut runs: Vec<Vec<usize>> = Vec::new();
    for (i, it) in items.iter().enumerate() {
        let Item::Chord { start, dur, tg, .. } = it else { continue };
        if flags(*dur) == 0 {
            continue;
        }
        let gid: i32 = (start / group + EPS).floor() as i32;
        let joins: bool = runs.last().and_then(|r| r.last()).is_some_and(|&j| {
            let prev_tg: Option<usize> = items[j].tg().map(|t| t.0);
            j + 1 == i
                && match (prev_tg, tg.map(|t| t.0)) {
                    (None, None) => matches!(&items[j], Item::Chord { start: s0, .. } if (s0 / group + EPS).floor() as i32 == gid),
                    (a, b) => a == b,
                }
        });
        if joins {
            runs.last_mut().unwrap().push(i);
        } else {
            runs.push(vec![i]);
        }
    }
    runs.retain(|r| r.len() > 1);
    let run_of: HashMap<usize, usize> = runs.iter().enumerate().flat_map(|(k, r)| r.iter().map(move |i| (*i, k))).collect();

    let steps = |i: usize| -> (i32, i32) {
        match &items[i] {
            Item::Chord { heads, .. } => (heads[0].step, heads[heads.len() - 1].step),
            Item::Rest { .. } => (4, 4),
        }
    };
    let dir_up = |lo: i32, hi: i32| up.unwrap_or(hi - 4 < 4 - lo || hi + lo < 8);
    // Per run: direction and flat beam step.
    let run_geo: Vec<(bool, f32)> = runs
        .iter()
        .map(|r| {
            let lo: i32 = r.iter().map(|i| steps(*i).0).min().unwrap_or(4);
            let hi: i32 = r.iter().map(|i| steps(*i).1).max().unwrap_or(4);
            let u: bool = dir_up(lo, hi);
            let tip: i32 = if u { (hi + 7).max(4) } else { (lo - 7).min(4) };
            (u, pen.y(tip))
        })
        .collect();

    let mut last_x: HashMap<i32, f32> = HashMap::new();
    let mut stems: HashMap<usize, (f32, f32)> = HashMap::new();
    // Per item, for tuplet marks: x range, stem up, top and bottom y.
    let mut extent: HashMap<usize, (f32, f32, bool, f32, f32)> = HashMap::new();
    for (i, it) in items.iter().enumerate() {
        match it {
            Item::Rest { start, dur, .. } => {
                let x: f32 = if *dur >= mlen - EPS { (frac(0.0) + frac(mlen)) * 0.5 } else { frac(*start) + 0.5 * g };
                pen.rest(x, *dur);
                extent.insert(i, (x - 0.5 * g, x + 0.5 * g, true, pen.y(7), pen.y(1)));
            }
            Item::Chord { start, dur, heads, .. } => {
                let x: f32 = frac(*start) + 0.6 * g;
                let (lo, hi) = steps(i);
                let (u, beam_y) = run_of.get(&i).map_or((dir_up(lo, hi), None), |k| (run_geo[*k].0, Some(run_geo[*k].1)));
                let hollow: bool = *dur >= 0.5 - EPS;
                let rx: f32 = 0.62 * g;
                // Seconds go to the other side of the stem.
                let mut shift: Vec<f32> = vec![0.0; heads.len()];
                for k in 1..heads.len() {
                    if heads[k].step - heads[k - 1].step <= 1 && shift[k - 1] == 0.0 {
                        shift[k] = if u { 2.0 * rx } else { -2.0 * rx };
                    }
                }
                let mut acc_col: f32 = 0.0;
                for (k, h) in heads.iter().enumerate().rev() {
                    let c: Pos2 = Pos2::new(x + shift[k], pen.y(h.step));
                    pen.ledgers(c.x, h.step, rx);
                    pen.head(c, h, hollow);
                    let prev: Option<bool> = sharps.get(&h.step).copied();
                    if !h.cross && !h.tie && prev.unwrap_or(false) != h.sharp {
                        let ax: f32 = x - rx - 0.7 * g - acc_col;
                        if h.sharp { pen.sharp(ax, c.y) } else { pen.natural(ax, c.y) }
                        acc_col = if acc_col > 0.0 { 0.0 } else { 0.9 * g };
                    }
                    // A tie carries its accidental only for the tied note itself.
                    if !h.cross && !h.tie {
                        sharps.insert(h.step, h.sharp);
                    }
                    if DOTTED.iter().any(|v| (v - dur).abs() < EPS) {
                        let dy: f32 = if h.step % 2 == 0 { -0.5 * g } else { 0.0 };
                        pen.painter.circle_filled(Pos2::new(x + rx + 0.55 * g + shift.iter().cloned().fold(0.0, f32::max), c.y + dy), 1.4 * s, pen.fg);
                    }
                    if h.tie {
                        let x0: f32 = last_x.get(&h.step).copied().unwrap_or(frac(0.0) - 1.5 * g);
                        let side: f32 = if u { 1.0 } else { -1.0 };
                        let y: f32 = c.y + side * 0.7 * g;
                        let mid: f32 = y + side * 0.6 * g;
                        let pts: Vec<Pos2> = (0..=10)
                            .map(|j| {
                                let t: f32 = j as f32 / 10.0;
                                let px: f32 = (x0 + rx) + t * (c.x - rx - x0 - rx);
                                Pos2::new(px, y + (mid - y) * 4.0 * t * (1.0 - t))
                            })
                            .collect();
                        pen.painter.add(Shape::line(pts, Stroke::new(1.2 * s, pen.fg)));
                    }
                    last_x.insert(h.step, c.x);
                }
                extent.insert(i, (x - rx, x + rx, u, pen.y(hi) - 0.5 * g, pen.y(lo) + 0.5 * g));
                if *dur >= 1.0 - EPS {
                    continue;
                }
                let sx: f32 = if u { x + rx - 0.6 } else { x - rx + 0.6 };
                let (from, tip) = if u {
                    (pen.y(lo), beam_y.unwrap_or(pen.y((hi + 7).max(4))))
                } else {
                    (pen.y(hi), beam_y.unwrap_or(pen.y((lo - 7).min(4))))
                };
                pen.line(Pos2::new(sx, from), Pos2::new(sx, tip), 1.2 * s);
                stems.insert(i, (sx, tip));
                if let Some(e) = extent.get_mut(&i) {
                    if u { e.3 = e.3.min(tip) } else { e.4 = e.4.max(tip) }
                }
                let n: usize = flags(*dur);
                if beam_y.is_none() {
                    let dir: f32 = if u { 1.0 } else { -1.0 };
                    for f in 0..n {
                        let y0: f32 = tip + dir * f as f32 * 0.8 * g;
                        let o: Pos2 = Pos2::new(sx, y0);
                        pen.curve(o, &[(0.0, 0.0), (0.45, -dir * 0.9), (0.85, -dir * 1.6), (0.6, -dir * 2.4)], 1.4 * s);
                    }
                }
            }
        }
    }
    // Beams: full primary beam, secondary beams between neighbours that both need them, stubs otherwise.
    for (k, r) in runs.iter().enumerate() {
        let (u, y) = run_geo[k];
        let dir: f32 = if u { 1.0 } else { -1.0 };
        let th: f32 = 0.45 * g;
        let bar = |x0: f32, x1: f32, level: usize| {
            let y0: f32 = y + dir * level as f32 * 0.75 * g;
            let y1: f32 = y0 + dir * th;
            pen.painter.add(Shape::convex_polygon(
                vec![Pos2::new(x0, y0), Pos2::new(x1, y0), Pos2::new(x1, y1), Pos2::new(x0, y1)],
                pen.fg,
                Stroke::NONE,
            ));
        };
        let xs: Vec<f32> = r.iter().filter_map(|i| stems.get(i).map(|p| p.0)).collect();
        let nf: Vec<usize> = r.iter().map(|i| if let Item::Chord { dur, .. } = &items[*i] { flags(*dur) } else { 0 }).collect();
        if xs.len() != r.len() {
            continue;
        }
        bar(xs[0], xs[xs.len() - 1], 0);
        for level in 1..3 {
            for j in 0..xs.len() {
                if nf[j] <= level {
                    continue;
                }
                let next: bool = j + 1 < xs.len() && nf[j + 1] > level;
                let prev: bool = j > 0 && nf[j - 1] > level;
                if next {
                    bar(xs[j], xs[j + 1], level);
                } else if !prev {
                    let stub: f32 = 0.9 * g;
                    if j + 1 < xs.len() { bar(xs[j], xs[j] + stub, level) } else { bar(xs[j] - stub, xs[j], level) }
                }
            }
        }
    }
    tuplet_marks(pen, items, &runs, &extent);
}

/// Tuplet number on the stem side of each group; a bracket unless one beam spans exactly the group.
fn tuplet_marks(pen: &Pen<'_>, items: &[Item], runs: &[Vec<usize>], extent: &HashMap<usize, (f32, f32, bool, f32, f32)>) {
    let g: f32 = pen.g();
    let mut groups: Vec<(usize, u8, Vec<usize>)> = Vec::new();
    for (i, it) in items.iter().enumerate() {
        let Some((id, n)) = it.tg() else { continue };
        match groups.iter_mut().find(|x| x.0 == id) {
            Some(gr) => gr.2.push(i),
            None => groups.push((id, n, vec![i])),
        }
    }
    for (_, n, members) in groups {
        let ext: Vec<&(f32, f32, bool, f32, f32)> = members.iter().filter_map(|i| extent.get(i)).collect();
        if ext.is_empty() {
            continue;
        }
        let chords: Vec<&&(f32, f32, bool, f32, f32)> = members.iter().zip(&ext).filter(|(i, _)| matches!(items[**i], Item::Chord { .. })).map(|(_, e)| e).collect();
        let up: bool = chords.iter().filter(|e| e.2).count() * 2 >= chords.len();
        let x0: f32 = ext.iter().map(|e| e.0).fold(f32::MAX, f32::min);
        let x1: f32 = ext.iter().map(|e| e.1).fold(f32::MIN, f32::max);
        let y: f32 = if up {
            ext.iter().map(|e| e.3).fold(pen.y(8), f32::min) - 0.9 * g
        } else {
            ext.iter().map(|e| e.4).fold(pen.y(0), f32::max) + 0.9 * g
        };
        let mid: f32 = (x0 + x1) * 0.5;
        pen.painter.text(Pos2::new(mid, y), Align2::CENTER_CENTER, n, FontId::proportional(1.5 * g), pen.fg);
        let beamed: bool = runs.contains(&members);
        if !beamed && x1 - x0 > 2.0 * g {
            let hook: f32 = if up { 0.5 * g } else { -0.5 * g };
            let st: Stroke = Stroke::new(1.0, pen.fg);
            pen.painter.line_segment([Pos2::new(x0, y + hook), Pos2::new(x0, y)], st);
            pen.painter.line_segment([Pos2::new(x0, y), Pos2::new(mid - 0.8 * g, y)], st);
            pen.painter.line_segment([Pos2::new(mid + 0.8 * g, y), Pos2::new(x1, y)], st);
            pen.painter.line_segment([Pos2::new(x1, y), Pos2::new(x1, y + hook)], st);
        }
    }
}

/// (min, max) staff step a track reaches, for vertical spacing.
pub fn extent(track: &TabTrack, clef: Clef) -> (i32, i32) {
    let steps = track.measures.iter().flatten().flat_map(|b| b.notes.iter()).filter_map(|n| match &track.kind {
        TrackKind::Drums => Some(drum_pos(n.key).0),
        TrackKind::Strings(t) => Some(staff_pos(t.get(usize::from(n.key))?.saturating_add(n.fret), clef).0),
    });
    steps.fold((0, 8), |(lo, hi), s| (lo.min(s), hi.max(s)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_dotted_values_get_dots() {
        assert!(DOTTED.iter().all(|d| VALUES.contains(d)));
        assert!(!DOTTED.contains(&0.03125) && !DOTTED.contains(&0.0625));
    }

    #[test]
    fn staff_positions() {
        // Guitar low E (E2) is written E3: below the third ledger line.
        assert_eq!(staff_pos(40, Clef::Treble8), (-7, false));
        // Guitar C3 is written middle C: first ledger line below.
        assert_eq!(staff_pos(48, Clef::Treble8), (-2, false));
        // Open high E (E4) is written E5: top space.
        assert_eq!(staff_pos(64, Clef::Treble8), (7, false));
        assert_eq!(staff_pos(42, Clef::Treble8), (-6, true)); // F#2 → F#3
        // Bass low E (E1) is written E2: first ledger line below the bass staff.
        assert_eq!(staff_pos(28, Clef::Bass8), (-2, false));
        // Bass open G (G2) is written G3: the space below the top line.
        assert_eq!(staff_pos(43, Clef::Bass8), (7, false));
    }

    #[test]
    fn durations_and_rests() {
        let h = vec![Head { step: 0, sharp: false, cross: false, tie: false, open: false }];
        let b = |pos: f32, len: f32| (pos, len, None, h.clone());
        // Quarter at beat 1, eighth at beat 3 in 4/4.
        let it: Vec<Item> = items(&[b(0.0, 0.25), b(0.5, 0.125)], 1.0, true, false);
        assert_eq!(
            it,
            vec![
                Item::Chord { start: 0.0, dur: 0.25, heads: h.clone(), tg: None },
                Item::Rest { start: 0.25, dur: 0.25, tg: None },
                Item::Chord { start: 0.5, dur: 0.125, heads: h.clone(), tg: None },
                Item::Rest { start: 0.625, dur: 0.125, tg: None },
                Item::Rest { start: 0.75, dur: 0.25, tg: None },
            ]
        );
        // Dotted quarter is kept, an empty measure is one whole rest.
        assert!(matches!(items(&[b(0.0, 0.375)], 1.0, true, false)[0], Item::Chord { dur, .. } if dur == 0.375));
        assert_eq!(items(&[], 0.75, true, false), vec![Item::Rest { start: 0.0, dur: 1.0, tg: None }]);
        // Rests snap to their own grid: 16th, 8th, then a half from the bar's middle.
        let r: Vec<Item> = items(&[b(0.0, 0.25), b(0.25, 0.0625)], 1.0, true, false);
        let durs: Vec<f32> = r.iter().filter_map(|i| if let Item::Rest { dur, .. } = i { Some(*dur) } else { None }).collect();
        assert_eq!(durs, vec![0.0625, 0.125, 0.5]);
        // Drum hits run to the next hit: two 1/16-long hits an eighth apart are eighths.
        let d: Vec<Item> = items(&[b(0.0, 0.0625), b(0.125, 0.0625)], 1.0, true, true);
        assert!(matches!(d[0], Item::Chord { dur, .. } if dur == 0.125));
    }

    fn chord_values(it: &[Item]) -> Vec<(f32, Tg)> {
        it.iter().filter_map(|i| if let Item::Chord { dur, tg, .. } = i { Some((*dur, *tg)) } else { None }).collect()
    }

    #[test]
    fn written_and_inferred_triplets() {
        let h = vec![Head { step: 0, sharp: false, cross: false, tie: false, open: false }];
        let t3: Option<Tuplet> = Some((3, 2));
        // Written triplet eighths on beat 1, a plain quarter, then a quarter-note triplet over beats 3-4.
        let beats = [
            (0.0, 1.0 / 12.0, t3, h.clone()),
            (1.0 / 12.0, 1.0 / 12.0, t3, h.clone()),
            (2.0 / 12.0, 1.0 / 12.0, t3, h.clone()),
            (0.25, 0.25, None, h.clone()),
            (0.5, 1.0 / 6.0, t3, h.clone()),
            (0.5 + 1.0 / 6.0, 1.0 / 6.0, t3, h.clone()),
            (0.5 + 2.0 / 6.0, 1.0 / 6.0, t3, h.clone()),
        ];
        let it: Vec<Item> = items(&beats, 1.0, true, false);
        let v: Vec<(f32, Tg)> = chord_values(&it);
        assert_eq!(v.iter().map(|x| x.0).collect::<Vec<f32>>(), vec![0.125, 0.125, 0.125, 0.25, 0.25, 0.25, 0.25]);
        assert_eq!(v.iter().map(|x| x.1).collect::<Vec<Tg>>(), vec![Some((0, 3)), Some((0, 3)), Some((0, 3)), None, Some((1, 3)), Some((1, 3)), Some((1, 3))]);
        assert!(it.iter().all(|i| matches!(i, Item::Chord { .. })), "no rests in a full bar");

        // Same lengths without tuplet data are inferred; written length wins over the next onset.
        let plain: Vec<(f32, f32, Option<Tuplet>, Vec<Head>)> = beats.iter().map(|b| (b.0, b.1, None, b.3.clone())).collect();
        assert_eq!(chord_values(&items(&plain, 1.0, true, false)), v);

        // Triplet eighth, triplet rest, triplet eighth: the rest is a tuplet eighth in the group.
        let gapped = [(0.0, 1.0 / 12.0, t3, h.clone()), (2.0 / 12.0, 1.0 / 12.0, t3, h.clone())];
        let it: Vec<Item> = items(&gapped, 1.0, true, false);
        assert_eq!(it[1], Item::Rest { start: 1.0 / 12.0, dur: 0.125, tg: Some((0, 3)) });
        assert!(it[3..].iter().all(|i| matches!(i, Item::Rest { tg: None, .. })), "plain rests after the group");

        // Drum hits on a triplet grid are triplet eighths, also the last one before a gap.
        let drums = [(0.0, 0.01, None, h.clone()), (1.0 / 12.0, 0.01, None, h.clone()), (2.0 / 12.0, 0.01, None, h.clone()), (0.5, 0.01, None, h.clone())];
        let v: Vec<(f32, Tg)> = chord_values(&items(&drums, 1.0, true, true));
        assert_eq!(v[..3].iter().map(|x| (x.0, x.1.is_some())).collect::<Vec<_>>(), vec![(0.125, true); 3]);
        assert_eq!(v[3], (0.25, None));
    }

    #[test]
    fn odd_tuplets_do_not_panic() {
        let h = vec![Head { step: 0, sharp: false, cross: false, tie: false, open: false }];
        for t in [Some((0, 2)), Some((3, 0)), Some((2, 2)), Some((5, 4)), Some((7, 4)), Some((255, 1))] {
            let beats = [(0.0, 0.05, t, h.clone()), (0.3, 0.07, t, h.clone()), (0.31, 0.0, Some((3, 2)), h.clone()), (0.9, 0.5, t, h.clone())];
            for drums in [false, true] {
                let it: Vec<Item> = items(&beats, 1.0, true, drums);
                assert!(it.iter().filter(|i| matches!(i, Item::Chord { .. })).count() == 4);
            }
        }
        // 5:4 sixteenths: nominal sixteenths, one group of five.
        let five: Vec<(f32, f32, Option<Tuplet>, Vec<Head>)> = (0..5).map(|k| (k as f32 * 0.05, 0.05, Some((5, 4)), h.clone())).collect();
        let v: Vec<(f32, Tg)> = chord_values(&items(&five, 1.0, true, false));
        assert!(v.iter().all(|x| x.0 == 0.0625 && x.1 == Some((0, 5))));
    }
}
