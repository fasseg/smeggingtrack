//! MT3-style token vocabulary and streaming detokenizer (port of upstream `events.py`).

use std::collections::{BTreeMap, BTreeSet};

pub const EOS: i64 = 1;
const SHIFT0: i64 = 3;
const PITCH0: i64 = 1004;
const VELOCITY0: i64 = 1132;
pub const TIE: i64 = 1134;
const PROGRAM0: i64 = 1135;
const DRUM0: i64 = 1265;
/// Logits at or above this id are reserved.
pub const VOCAB: usize = 1393;
/// Shortest note, also used for drum hits.
const MIN_NOTE: f64 = 0.01;
const FRAME_RATE: f64 = 100.0;

#[derive(Clone, Copy, Debug, PartialEq)]
enum Token {
    Shift(i64),
    Pitch(u8),
    Velocity(u8),
    Tie,
    Program(u8),
    Drum(u8),
    Other,
}

fn decode(id: i64) -> Token {
    match id {
        SHIFT0..PITCH0 => Token::Shift(id - SHIFT0),
        PITCH0..VELOCITY0 => Token::Pitch((id - PITCH0) as u8),
        VELOCITY0..TIE => Token::Velocity((id - VELOCITY0) as u8),
        TIE => Token::Tie,
        PROGRAM0..DRUM0 => Token::Program((id - PROGRAM0) as u8),
        DRUM0..1393 => Token::Drum((id - DRUM0) as u8),
        _ => Token::Other,
    }
}

pub fn program_token(program: u8) -> i64 {
    PROGRAM0 + i64::from(program)
}

pub fn is_program(id: i64) -> bool {
    (PROGRAM0..DRUM0).contains(&id)
}

pub fn is_drum(id: i64) -> bool {
    (DRUM0..VOCAB as i64).contains(&id)
}

#[derive(Clone, Debug, PartialEq)]
pub struct Note {
    pub onset: f64,
    pub offset: f64,
    /// MIDI pitch, or GM percussion key for drums.
    pub pitch: u8,
    /// Representative GM program; unused for drums.
    pub program: u8,
    pub drum: bool,
}

/// Turns the token stream of consecutive 5 s chunks into notes, carrying sustained notes across chunks.
#[derive(Default)]
pub struct Tracker {
    open: BTreeMap<(u8, u8), f64>,
    notes: Vec<Note>,
    started: bool,
    seek: f64,
    next_seek: Option<f64>,
    start_tick: i64,
    tick: i64,
    program: Option<u8>,
    velocity: Option<u8>,
    in_prologue: bool,
    skip_rest: bool,
    tie_set: BTreeSet<(u8, u8)>,
}

impl Tracker {
    fn close(&mut self, key: (u8, u8), at: f64) {
        if let Some(onset) = self.open.remove(&key) {
            self.notes.push(Note { onset, offset: at, pitch: key.1, program: key.0, drum: false });
        }
    }

    fn close_all(&mut self, at: f64) {
        for key in self.open.keys().copied().collect::<Vec<_>>() {
            self.close(key, at);
        }
    }

    /// Start a chunk at `seek` seconds; `next_seek` is None for the last chunk.
    pub fn boundary(&mut self, seek: f64, next_seek: Option<f64>) {
        if self.started && self.in_prologue {
            self.close_all(self.seek);
        }
        self.started = true;
        self.seek = seek;
        self.next_seek = next_seek;
        self.start_tick = (seek * FRAME_RATE).round() as i64;
        self.tick = self.start_tick;
        self.program = None;
        self.velocity = None;
        self.in_prologue = true;
        self.skip_rest = false;
        self.tie_set.clear();
    }

    /// Forced tie prologue for the current chunk: open notes as program/pitch runs, then `tie`.
    pub fn prologue(&self) -> Vec<i64> {
        let mut out: Vec<i64> = Vec::new();
        let mut last: Option<u8> = None;
        for &(program, pitch) in self.open.keys() {
            if last != Some(program) {
                out.push(program_token(program));
                last = Some(program);
            }
            out.push(PITCH0 + i64::from(pitch));
        }
        out.push(TIE);
        out
    }

    pub fn feed(&mut self, id: i64) {
        let tok: Token = decode(id);
        if self.in_prologue {
            match tok {
                Token::Tie => {
                    self.in_prologue = false;
                    self.velocity = None;
                    let stale: Vec<(u8, u8)> = self.open.keys().filter(|k| !self.tie_set.contains(k)).copied().collect();
                    for k in stale {
                        self.close(k, self.seek);
                    }
                }
                Token::Shift(_) => {
                    self.in_prologue = false;
                    self.skip_rest = true;
                    self.close_all(self.seek);
                }
                Token::Program(p) => self.program = Some(p),
                Token::Pitch(n) => {
                    if let Some(p) = self.program {
                        self.tie_set.insert((p, n));
                    }
                }
                _ => {}
            }
            return;
        }
        if self.skip_rest {
            return;
        }
        let in_chunk = |t: f64, next: Option<f64>| next.is_none_or(|n| t < n);
        match tok {
            Token::Shift(v) if v > 0 => self.tick = self.start_tick + v,
            Token::Program(p) => self.program = Some(p),
            Token::Velocity(v) => self.velocity = Some(v),
            Token::Drum(d) => {
                let t: f64 = self.tick as f64 / FRAME_RATE;
                if in_chunk(t, self.next_seek) {
                    self.notes.push(Note { onset: t, offset: t + MIN_NOTE, pitch: d, program: 0, drum: true });
                }
            }
            Token::Pitch(n) => {
                let (Some(p), Some(v)) = (self.program, self.velocity) else { return };
                let t: f64 = self.tick as f64 / FRAME_RATE;
                if !in_chunk(t, self.next_seek) {
                    return;
                }
                self.close((p, n), t);
                if v > 0 {
                    self.open.insert((p, n), t);
                }
            }
            _ => {}
        }
    }

    /// Close what is still open and return cleaned, sorted notes.
    pub fn finish(mut self) -> Vec<Note> {
        if self.started && self.in_prologue {
            self.close_all(self.seek);
        } else {
            for (key, onset) in std::mem::take(&mut self.open) {
                self.notes.push(Note { onset, offset: onset + MIN_NOTE, pitch: key.1, program: key.0, drum: false });
            }
        }
        clean(self.notes)
    }
}

/// `validate_notes` + `trim_overlapping_notes` + sort, as upstream does before MIDI export.
fn clean(mut notes: Vec<Note>) -> Vec<Note> {
    for n in &mut notes {
        if n.onset > n.offset || n.offset - n.onset < MIN_NOTE {
            n.offset = n.onset + MIN_NOTE;
        }
    }
    let mut groups: BTreeMap<(u8, u8, bool), Vec<usize>> = BTreeMap::new();
    for (i, n) in notes.iter().enumerate() {
        groups.entry((n.program, n.pitch, n.drum)).or_default().push(i);
    }
    for idx in groups.values_mut() {
        idx.sort_by(|a, b| notes[*a].onset.total_cmp(&notes[*b].onset));
        for w in idx.windows(2) {
            let next_onset: f64 = notes[w[1]].onset;
            if notes[w[0]].offset > next_onset {
                notes[w[0]].offset = next_onset;
            }
        }
    }
    notes.retain(|n| n.onset < n.offset);
    notes.sort_by(|a, b| {
        a.onset
            .total_cmp(&b.onset)
            .then(a.drum.cmp(&b.drum))
            .then(a.program.cmp(&b.program))
            .then(a.pitch.cmp(&b.pitch))
            .then(a.offset.total_cmp(&b.offset))
    });
    notes
}

#[cfg(test)]
mod tests {
    use super::*;

    const ON: i64 = VELOCITY0 + 1;
    const OFF: i64 = VELOCITY0;
    fn shift(v: i64) -> i64 {
        SHIFT0 + v
    }
    fn pitch(n: i64) -> i64 {
        PITCH0 + n
    }

    #[test]
    fn prologue_matches_upstream_example() {
        let mut t: Tracker = Tracker::default();
        t.open.insert((5, 62), 0.0);
        t.open.insert((5, 60), 0.0);
        t.open.insert((2, 40), 0.0);
        assert_eq!(t.prologue(), vec![1137, 1044, 1140, 1064, 1066, 1134]);
        assert_eq!(Tracker::default().prologue(), vec![TIE]);
    }

    #[test]
    fn notes_tie_across_chunks_and_drums_are_hits() {
        let mut t: Tracker = Tracker::default();
        t.boundary(0.0, Some(5.0));
        // tie, program 33, on, pitch 40 @1.00s, drum 36 @2.00s, pitch 45 @4.00s
        for id in [TIE, shift(100), program_token(33), ON, pitch(40), shift(200), DRUM0 + 36, shift(400), program_token(33), ON, pitch(45)] {
            t.feed(id);
        }
        t.boundary(5.0, None);
        let pro: Vec<i64> = t.prologue();
        assert_eq!(pro, vec![program_token(33), pitch(40), pitch(45), TIE]);
        // Model keeps only 40 sustained; 45 should end at the boundary.
        for id in [program_token(33), pitch(40), TIE, shift(50), program_token(33), OFF, pitch(40)] {
            t.feed(id);
        }
        let notes: Vec<Note> = t.finish();
        let summary: Vec<(f64, f64, u8, bool)> = notes.iter().map(|n| (n.onset, n.offset, n.pitch, n.drum)).collect();
        assert_eq!(summary, vec![(1.0, 5.5, 40, false), (2.0, 2.01, 36, true), (4.0, 5.0, 45, false)]);
    }

    #[test]
    fn malformed_chunk_closes_open_notes_and_events_past_chunk_end_drop() {
        let mut t: Tracker = Tracker::default();
        t.boundary(0.0, Some(5.0));
        for id in [TIE, shift(10), program_token(24), ON, pitch(52), shift(600), pitch(55)] {
            t.feed(id);
        }
        t.boundary(5.0, Some(10.0));
        t.feed(shift(5)); // shift inside prologue → malformed
        t.feed(pitch(60));
        let notes: Vec<Note> = t.finish();
        assert_eq!(notes.len(), 1);
        assert_eq!((notes[0].onset, notes[0].offset, notes[0].pitch), (0.1, 5.0, 52));
    }
}
