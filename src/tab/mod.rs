//! Format-independent tab model used by the viewer.

pub mod load;
pub mod notation;
pub mod view;

pub enum TrackKind {
    /// MIDI tuning per string, index 0 = highest string.
    Strings(Vec<u8>),
    Drums,
}

#[derive(Clone, PartialEq)]
pub struct TabNote {
    /// String index (0 = highest) or GM drum note for drum tracks.
    pub key: u8,
    pub fret: u8,
    pub tie: bool,
    pub dead: bool,
}

#[derive(Clone, PartialEq)]
pub struct TabBeat {
    /// Position and length as fraction of the measure (0..1).
    pub pos: f32,
    pub len: f32,
    pub notes: Vec<TabNote>,
    /// Written tuplet: `n` notes in the time of `m` (e.g. (3, 2) for a triplet).
    pub tuplet: Option<(u8, u8)>,
}

pub struct TabTrack {
    pub name: String,
    pub kind: TrackKind,
    /// beats[measure]
    pub measures: Vec<Vec<TabBeat>>,
}

pub struct MeasureInfo {
    pub num: u8,
    pub den: u8,
    pub tempo: f32,
    pub marker: Option<String>,
    pub repeat_open: bool,
    /// Total plays if this measure closes a repeat (0 = none).
    pub repeat_close: u8,
}

impl MeasureInfo {
    pub fn seconds(&self) -> f64 {
        let quarters: f64 = f64::from(self.num) * 4.0 / f64::from(self.den.max(1));
        quarters * 60.0 / f64::from(self.tempo.max(1.0))
    }
}

pub struct TabScore {
    pub title: String,
    pub artist: String,
    pub measures: Vec<MeasureInfo>,
    pub tracks: Vec<TabTrack>,
    /// Playback order: (measure index, start seconds), repeats expanded.
    pub timeline: Vec<(usize, f64)>,
}

/// Plain-text (ASCII) tab or a parsed score.
pub enum TabDoc {
    Text(String),
    Score(TabScore),
}

impl TabScore {
    /// (measure index, fraction within measure) at `secs`.
    pub fn locate(&self, secs: f64) -> Option<(usize, f32)> {
        if secs < 0.0 {
            return None;
        }
        let idx: usize = self.timeline.partition_point(|(_, s)| *s <= secs).checked_sub(1)?;
        let (m, start): (usize, f64) = self.timeline[idx];
        let dur: f64 = self.measures[m].seconds();
        let frac: f64 = (secs - start) / dur;
        (frac <= 1.0).then_some((m, frac as f32))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn locate_follows_timeline() {
        let m = |tempo: f32| MeasureInfo { num: 4, den: 4, tempo, marker: None, repeat_open: false, repeat_close: 0 };
        // 120 bpm 4/4 = 2 s per measure; order 0,1,0.
        let s: TabScore = TabScore {
            title: String::new(),
            artist: String::new(),
            measures: vec![m(120.0), m(120.0)],
            tracks: Vec::new(),
            timeline: vec![(0, 0.0), (1, 2.0), (0, 4.0)],
        };
        assert_eq!(s.locate(1.0), Some((0, 0.5)));
        assert_eq!(s.locate(3.0), Some((1, 0.5)));
        assert_eq!(s.locate(5.0), Some((0, 0.5)));
        assert_eq!(s.locate(7.0), None);
        assert_eq!(s.locate(-1.0), None);
    }
}
