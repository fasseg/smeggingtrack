//! Quantized parts → Guitar Pro song (one 4/4 measure per grid bar, tempo map from the grid).

use super::fret;
use super::rhythm::{Grid, SLOTS_PER_MEASURE as BAR};
use guitarpro::model::legacy::key_signature::Duration;
use guitarpro::model::legacy::mix_table::{MixTableChange, MixTableItem};
use guitarpro::{Beat, BeatStatus, Measure, MeasureHeader, Note, NoteType, Song, Track, Voice};
use std::collections::BTreeMap;

pub enum PartKind {
    /// MIDI tuning, highest string first.
    Strings(Vec<u8>),
    Drums,
}

pub struct Part {
    pub name: String,
    pub kind: PartKind,
    /// (onset slot, end slot, pitch or GM drum key), slots counted from the grid start.
    pub notes: Vec<(i64, i64, u8)>,
}

/// Note lengths in sixteenths → (GP duration value, dotted), longest first.
const LENGTHS: [(i64, u16, bool); 8] = [(16, 1, false), (12, 2, true), (8, 2, false), (6, 4, true), (4, 4, false), (3, 8, true), (2, 8, false), (1, 16, false)];
const DRUM_STRINGS: usize = 6;

struct Event {
    slot: i64,
    len: i64,
    /// (GP string number, fret or drum key)
    notes: Vec<(i8, i16)>,
}

fn split(mut len: i64) -> Vec<(i64, u16, bool)> {
    let mut out: Vec<(i64, u16, bool)> = Vec::new();
    while len > 0 {
        let l: (i64, u16, bool) = LENGTHS.iter().copied().find(|(s, _, _)| *s <= len).unwrap_or(LENGTHS[7]);
        out.push(l);
        len -= l.0;
    }
    out
}

fn events(part: &Part, measures: usize) -> Vec<Vec<Event>> {
    let total: i64 = measures as i64 * BAR;
    let mut by_slot: BTreeMap<i64, Vec<(i64, u8)>> = BTreeMap::new();
    for &(on, end, p) in &part.notes {
        if (0..total).contains(&on) {
            by_slot.entry(on).or_default().push((end, p));
        }
    }
    let slots: Vec<i64> = by_slot.keys().copied().collect();
    let mut out: Vec<Vec<Event>> = (0..measures).map(|_| Vec::new()).collect();
    let mut chords: Vec<Vec<u8>> = Vec::with_capacity(slots.len());
    let mut lens: Vec<i64> = Vec::with_capacity(slots.len());
    for (i, slot) in slots.iter().enumerate() {
        let notes: &Vec<(i64, u8)> = &by_slot[slot];
        let next: i64 = slots.get(i + 1).copied().unwrap_or(total);
        let bar_end: i64 = (slot / BAR + 1) * BAR;
        let end: i64 = notes.iter().map(|(e, _)| *e).max().unwrap_or(slot + 1).min(next).min(bar_end);
        lens.push((end - slot).max(1));
        let mut pitches: Vec<u8> = notes.iter().map(|(_, p)| *p).collect();
        pitches.sort_unstable();
        pitches.dedup();
        chords.push(pitches);
    }
    let notes: Vec<Vec<(i8, i16)>> = match &part.kind {
        PartKind::Strings(tuning) => fret::assign(&chords, tuning)
            .into_iter()
            .map(|shape| shape.into_iter().map(|(s, f)| (s as i8 + 1, i16::from(f))).collect())
            .collect(),
        PartKind::Drums => chords
            .iter()
            .map(|keys| keys.iter().take(DRUM_STRINGS).enumerate().map(|(i, k)| (i as i8 + 1, i16::from(*k))).collect())
            .collect(),
    };
    for ((slot, len), notes) in slots.into_iter().zip(lens).zip(notes) {
        if !notes.is_empty() {
            out[(slot / BAR) as usize].push(Event { slot, len, notes });
        }
    }
    out
}

fn beat(len: (i64, u16, bool), notes: Vec<Note>) -> Beat {
    Beat {
        duration: Duration { value: len.1, dotted: len.2, ..Duration::default() },
        status: if notes.is_empty() { BeatStatus::Rest } else { BeatStatus::Normal },
        notes,
        ..Beat::default()
    }
}

fn note(string: i8, value: i16, kind: NoteType) -> Note {
    Note { string, value, velocity: 95, kind, ..Note::default() }
}

fn voice(evts: &[Event], m: usize, drums: bool) -> Voice {
    let mut v: Voice = Voice::default();
    let mut cursor: i64 = m as i64 * BAR;
    let rests = |v: &mut Voice, len: i64| v.beats.extend(split(len).into_iter().map(|l| beat(l, Vec::new())));
    for e in evts {
        rests(&mut v, e.slot - cursor);
        for (i, l) in split(e.len).into_iter().enumerate() {
            let notes: Vec<Note> = match (i, drums) {
                (0, _) => e.notes.iter().map(|(s, val)| note(*s, *val, NoteType::Normal)).collect(),
                (_, false) => e.notes.iter().map(|(s, val)| note(*s, *val, NoteType::Tie)).collect(),
                (_, true) => Vec::new(),
            };
            v.beats.push(beat(l, notes));
        }
        cursor = e.slot + e.len;
    }
    rests(&mut v, (m as i64 + 1) * BAR - cursor);
    v
}

pub fn build(title: &str, artist: &str, grid: &Grid, parts: &[Part]) -> Song {
    let measures: usize = grid.measures();
    let tempos: Vec<u8> = grid.tempos();
    let mut song: Song = Song {
        name: title.to_owned(),
        artist: artist.to_owned(),
        transcriber: "SmeggingTrack (MuScriptor)".into(),
        tempo: i16::from(tempos.first().copied().unwrap_or(120)),
        measure_headers: (0..measures).map(|i| MeasureHeader { number: i as u16 + 1, repeat_close: -1, ..MeasureHeader::default() }).collect(),
        tracks: Vec::new(),
        ..Song::default()
    };
    for (ti, part) in parts.iter().enumerate() {
        let drums: bool = matches!(part.kind, PartKind::Drums);
        let strings: Vec<(i8, i8)> = match &part.kind {
            PartKind::Strings(tuning) => tuning.iter().enumerate().map(|(i, p)| (i as i8 + 1, *p as i8)).collect(),
            PartKind::Drums => (1..=DRUM_STRINGS as i8).map(|s| (s, 0)).collect(),
        };
        let measures: Vec<Measure> = events(part, measures)
            .iter()
            .enumerate()
            .map(|(m, evts)| Measure { header_index: m, voices: vec![voice(evts, m, drums)], ..Measure::default() })
            .collect();
        song.tracks.push(Track {
            name: part.name.clone(),
            percussion_track: drums,
            channel_index: if drums { 9 } else { ti },
            strings,
            measures,
            ..Track::default()
        });
    }
    // Tempo changes ride on the first beat of the first track.
    if let Some(t) = song.tracks.first_mut() {
        for m in 1..measures {
            if tempos[m] != tempos[m - 1]
                && let Some(b) = t.measures[m].voices[0].beats.first_mut()
            {
                b.effect.mix_table_change = Some(MixTableChange {
                    tempo: Some(MixTableItem { value: tempos[m], duration: 0, all_tracks: true }),
                    ..MixTableChange::default()
                });
            }
        }
    }
    song
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tab::{TabDoc, TrackKind};

    #[test]
    fn gp5_roundtrip_keeps_notes_and_tempo_map() {
        // Two bars at 120 BPM, then two at 100 BPM.
        let mut beats: Vec<f64> = (0..=8).map(|i| f64::from(i) * 0.5).collect();
        beats.extend((1..=8).map(|i| 4.0 + f64::from(i) * 0.6));
        let grid: Grid = Grid { beats };
        let parts: Vec<Part> = vec![
            Part {
                name: "Guitar".into(),
                kind: PartKind::Strings(vec![64, 59, 55, 50, 45, 40]),
                notes: vec![(0, 4, 40), (0, 4, 47), (4, 6, 45), (18, 40, 57)],
            },
            Part { name: "Drums".into(), kind: PartKind::Drums, notes: vec![(0, 1, 36), (0, 1, 42), (8, 9, 38), (63, 64, 49)] },
        ];
        let song: Song = build("T", "A", &grid, &parts);
        let dir: std::path::PathBuf = std::env::temp_dir().join("smeggingtrack-scoretest");
        std::fs::create_dir_all(&dir).unwrap();
        let path: std::path::PathBuf = dir.join("tab.gp5");
        std::fs::write(&path, song.write((5, 1, 0), None).unwrap()).unwrap();
        let TabDoc::Score(s) = crate::tab::load::load(&path).unwrap() else { panic!("not a score") };
        assert_eq!(s.measures.len(), 4);
        assert_eq!(s.measures.iter().map(|m| m.tempo as u32).collect::<Vec<_>>(), vec![120, 120, 100, 100]);
        let starts: Vec<f64> = s.timeline.iter().map(|(_, t)| *t).collect();
        assert!(starts.iter().zip([0.0, 2.0, 4.0, 6.4]).all(|(a, b)| (a - b).abs() < 1e-6), "{starts:?}");
        let gtr = &s.tracks[0];
        assert!(matches!(gtr.kind, TrackKind::Strings(_)));
        let first: Vec<(u8, u8)> = gtr.measures[0][0].notes.iter().map(|n| (n.key, n.fret)).collect();
        assert_eq!(first.len(), 2, "{first:?}");
        // Bar 2 holds the tied A3 from slot 18 (bar 1, second sixteenth).
        assert!((gtr.measures[1][0].pos - 2.0 / 16.0).abs() < 1e-6);
        let drums = &s.tracks[1];
        assert!(matches!(drums.kind, TrackKind::Drums));
        let keys: Vec<u8> = drums.measures[0][0].notes.iter().map(|n| n.key).collect();
        assert_eq!(keys, vec![36, 42]);
        assert_eq!(drums.measures[3].last().unwrap().notes[0].key, 49);
    }
}
