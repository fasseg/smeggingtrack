use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

pub const SAMPLE_RATE: u32 = 44_100;
pub const STEM_NAMES: [&str; 6] = ["drums", "bass", "other", "vocals", "guitar", "piano"];

/// Separated stems, planar stereo at 44.1 kHz: stems[stem][channel][sample].
pub struct StemSet {
    pub stems: Vec<[Vec<f32>; 2]>,
    pub len: usize,
}

impl StemSet {
    pub fn new(stems: Vec<[Vec<f32>; 2]>) -> Self {
        let len: usize = stems.first().map(|s| s[0].len()).unwrap_or(0);
        Self { stems, len }
    }

    pub fn duration_secs(&self) -> f64 {
        self.len as f64 / f64::from(SAMPLE_RATE)
    }
}

/// Lock-free f32 for the audio thread.
pub struct AtomicF32(AtomicU32);

impl AtomicF32 {
    pub fn new(v: f32) -> Self {
        Self(AtomicU32::new(v.to_bits()))
    }
    pub fn get(&self) -> f32 {
        f32::from_bits(self.0.load(Ordering::Relaxed))
    }
    pub fn set(&self, v: f32) {
        self.0.store(v.to_bits(), Ordering::Relaxed);
    }
}

pub struct Channel {
    pub volume: AtomicF32,
    pub mute: AtomicBool,
    pub solo: AtomicBool,
}

/// Mixer state shared between UI, audio callback and exporter.
pub struct Mixer {
    pub channels: Vec<Channel>,
    pub master: AtomicF32,
    pub playing: AtomicBool,
    pub looping: AtomicBool,
    /// Playback position in source (44.1 kHz) frames, 32.32 fixed point.
    pub pos_fp: AtomicU64,
    pub stems: Mutex<Option<Arc<StemSet>>>,
}

impl Mixer {
    pub fn new() -> Self {
        let channels: Vec<Channel> = STEM_NAMES
            .iter()
            .map(|_| Channel {
                volume: AtomicF32::new(1.0),
                mute: AtomicBool::new(false),
                solo: AtomicBool::new(false),
            })
            .collect();
        Self {
            channels,
            master: AtomicF32::new(1.0),
            playing: AtomicBool::new(false),
            looping: AtomicBool::new(false),
            pos_fp: AtomicU64::new(0),
            stems: Mutex::new(None),
        }
    }

    /// Effective per-stem gains honoring mute/solo/volume/master.
    pub fn gains(&self) -> [f32; 6] {
        let any_solo: bool = self.channels.iter().any(|c| c.solo.load(Ordering::Relaxed));
        let master: f32 = self.master.get();
        let mut g: [f32; 6] = [0.0; 6];
        for (i, c) in self.channels.iter().enumerate() {
            let audible: bool = if any_solo {
                c.solo.load(Ordering::Relaxed)
            } else {
                !c.mute.load(Ordering::Relaxed)
            };
            g[i] = if audible { c.volume.get() * master } else { 0.0 };
        }
        g
    }

    pub fn position_frames(&self) -> usize {
        (self.pos_fp.load(Ordering::Relaxed) >> 32) as usize
    }

    pub fn seek_frames(&self, frame: usize) {
        self.pos_fp.store((frame as u64) << 32, Ordering::Relaxed);
    }

    pub fn set_stems(&self, set: Option<Arc<StemSet>>) {
        self.playing.store(false, Ordering::Relaxed);
        self.seek_frames(0);
        *self.stems.lock().unwrap() = set;
    }
}

/// Mix one stereo frame at `frame`.
#[inline]
pub fn mix_frame(set: &StemSet, gains: &[f32; 6], frame: usize) -> (f32, f32) {
    let mut l: f32 = 0.0;
    let mut r: f32 = 0.0;
    for (s, g) in set.stems.iter().zip(gains.iter()) {
        if *g != 0.0 {
            l += s[0][frame] * g;
            r += s[1][frame] * g;
        }
    }
    (l, r)
}
