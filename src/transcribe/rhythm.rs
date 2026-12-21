//! Beat grid from transcribed onsets: tempo by autocorrelation, beats by dynamic programming
//! (Ellis 2007, as in librosa), downbeat from kick/bass emphasis. 4/4 only.

/// Onset envelope rate (matches MuScriptor's 10 ms ticks).
const RATE: f64 = 100.0;
/// Grid slots per beat (sixteenths).
pub const SUB: i64 = 4;
pub const SLOTS_PER_MEASURE: i64 = 4 * SUB;
/// Beat-tracking tightness (librosa default).
const TIGHTNESS: f64 = 100.0;

/// An onset: time, strength, downbeat emphasis (kick/bass).
pub struct Onset {
    pub time: f64,
    pub strength: f32,
    pub accent: f32,
}

/// Beat times; `beats[4*m]` starts measure `m`, length is `4*measures + 1`.
pub struct Grid {
    pub beats: Vec<f64>,
}

impl Grid {
    pub fn measures(&self) -> usize {
        (self.beats.len() - 1) / 4
    }

    /// Audio time of the first measure (the tab offset).
    pub fn start(&self) -> f64 {
        self.beats[0]
    }

    /// Fractional beat index at `t`, extrapolated linearly outside the grid.
    fn beat_pos(&self, t: f64) -> f64 {
        let b: &[f64] = &self.beats;
        let n: usize = b.len();
        let i: usize = b.partition_point(|x| *x <= t).saturating_sub(1).min(n - 2);
        i as f64 + (t - b[i]) / (b[i + 1] - b[i]).max(1e-6)
    }

    /// Nearest sixteenth slot from the grid start.
    pub fn slot(&self, t: f64) -> i64 {
        (self.beat_pos(t) * SUB as f64).round() as i64
    }

    /// Integer BPM per measure; rounding error is carried forward so measure starts stay on the beats.
    pub fn tempos(&self) -> Vec<u8> {
        let mut written: f64 = 0.0;
        (0..self.measures())
            .map(|m| {
                let target: f64 = self.beats[4 * (m + 1)] - self.beats[0];
                let bpm: u8 = (240.0 / (target - written).max(0.24)).round().clamp(30.0, 250.0) as u8;
                written += 240.0 / f64::from(bpm);
                bpm
            })
            .collect()
    }
}

fn envelope(onsets: &[Onset], len: usize, accent: bool) -> Vec<f64> {
    let mut env: Vec<f64> = vec![0.0; len];
    for o in onsets {
        let i: usize = (o.time * RATE).round().max(0.0) as usize;
        if i < len {
            env[i] += f64::from(if accent { o.accent } else { o.strength });
        }
    }
    // Gaussian smoothing (sigma 2 frames).
    let kernel: Vec<f64> = (-6i32..=6).map(|k| (-0.5 * (f64::from(k) / 2.0).powi(2)).exp()).collect();
    (0..len)
        .map(|i| {
            kernel
                .iter()
                .enumerate()
                .filter_map(|(k, w)| (i + k).checked_sub(6).and_then(|j| env.get(j)).map(|v| v * w))
                .sum()
        })
        .collect()
}

/// Beat period in frames: autocorrelation over 60–200 BPM, weighted towards 120 BPM.
fn period(env: &[f64]) -> f64 {
    let ac = |l: usize| -> f64 { env.iter().zip(&env[l.min(env.len())..]).map(|(a, b)| a * b).sum() };
    let weight = |l: f64| (-0.5 * ((l / 50.0).log2() / 0.9).powi(2)).exp();
    let (lo, hi): (usize, usize) = (30, 100);
    let scores: Vec<f64> = (lo - 1..=hi + 1).map(|l| ac(l) * weight(l as f64)).collect();
    let best: usize = (1..scores.len() - 1).max_by(|a, b| scores[*a].total_cmp(&scores[*b])).unwrap_or(21);
    let (a, b, c): (f64, f64, f64) = (scores[best - 1], scores[best], scores[best + 1]);
    let denom: f64 = a - 2.0 * b + c;
    let frac: f64 = if denom.abs() > 1e-12 { (0.5 * (a - c) / denom).clamp(-0.5, 0.5) } else { 0.0 };
    (lo - 1 + best) as f64 + frac
}

/// Beat frames by dynamic programming.
fn track(env: &[f64], p: f64) -> Vec<usize> {
    let n: usize = env.len();
    let mean: f64 = env.iter().sum::<f64>() / n as f64;
    let sd: f64 = (env.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / n as f64).sqrt().max(1e-9);
    let local: Vec<f64> = env.iter().map(|v| v / sd).collect();
    let mut score: Vec<f64> = vec![0.0; n];
    let mut back: Vec<Option<usize>> = vec![None; n];
    for t in 0..n {
        let lo: f64 = (t as f64 - 2.0 * p).max(0.0).ceil();
        let hi: f64 = (t as f64 - p / 2.0).floor();
        let mut best: Option<(f64, usize)> = None;
        if hi >= lo {
            for (tau, prev) in score.iter().enumerate().take(hi as usize + 1).skip(lo as usize) {
                let v: f64 = prev - TIGHTNESS * ((t - tau) as f64 / p).ln().powi(2);
                if best.is_none_or(|(b, _)| v > b) {
                    best = Some((v, tau));
                }
            }
        }
        score[t] = local[t] + best.map_or(0.0, |(v, _)| v);
        back[t] = best.map(|(_, tau)| tau);
    }
    let tail: usize = n.saturating_sub(p.ceil() as usize);
    let mut t: usize = (tail..n).max_by(|a, b| score[*a].total_cmp(&score[*b])).unwrap_or(n - 1);
    let mut beats: Vec<usize> = vec![t];
    while let Some(prev) = back[t] {
        beats.push(prev);
        t = prev;
    }
    beats.reverse();
    beats
}

/// Remove 10 ms quantization jitter: each beat moves onto a linear fit of its ±4 neighbours.
fn smooth(beats: &[f64]) -> Vec<f64> {
    const W: usize = 4;
    (0..beats.len())
        .map(|i| {
            let (lo, hi): (usize, usize) = (i.saturating_sub(W), (i + W).min(beats.len() - 1));
            let n: f64 = (hi - lo + 1) as f64;
            if n < 3.0 {
                return beats[i];
            }
            let mx: f64 = (lo..=hi).map(|j| j as f64).sum::<f64>() / n;
            let my: f64 = beats[lo..=hi].iter().sum::<f64>() / n;
            let sxy: f64 = (lo..=hi).map(|j| (j as f64 - mx) * (beats[j] - my)).sum();
            let sxx: f64 = (lo..=hi).map(|j| (j as f64 - mx).powi(2)).sum();
            my + sxy / sxx * (i as f64 - mx)
        })
        .collect()
}

/// Build a 4/4 grid covering `[first onset, end]`.
pub fn grid(onsets: &[Onset], end: f64) -> Grid {
    let first: f64 = onsets.iter().map(|o| o.time).fold(f64::INFINITY, f64::min);
    let last: f64 = end.max(onsets.iter().map(|o| o.time).fold(0.0, f64::max));
    let len: usize = (last * RATE).ceil() as usize + 200;
    let env: Vec<f64> = envelope(onsets, len, false);

    let (mut beats, p): (Vec<f64>, f64) = if onsets.len() < 4 {
        ((0..=4).map(|i| f64::from(i) * 0.5).collect(), 50.0)
    } else {
        let p: f64 = period(&env);
        (smooth(&track(&env, p).into_iter().map(|f| f as f64 / RATE).collect::<Vec<f64>>()), p)
    };
    // The envelope is padded past the audio; don't track beats there.
    beats.truncate(beats.partition_point(|b| *b <= last).max(2));
    if beats.len() < 2 {
        beats = vec![0.0, p / RATE];
    }

    // Downbeat phase: the beat class with the most kick/bass emphasis.
    let accents: Vec<f64> = envelope(onsets, len, true);
    let near = |e: &[f64], t: f64| -> f64 {
        let i: usize = (t * RATE).round().max(0.0) as usize;
        (i.saturating_sub(5)..(i + 6).min(e.len())).map(|j| e[j]).fold(0.0, f64::max)
    };
    let phase_score = |e: &[f64], k: usize| -> f64 { beats.iter().skip(k).step_by(4).map(|t| near(e, *t)).sum() };
    let use_accents: bool = accents.iter().any(|v| *v > 0.0);
    let src: &[f64] = if use_accents { &accents } else { &env };
    let scores: Vec<f64> = (0..4).map(|k| phase_score(src, k)).collect();
    let top: f64 = scores.iter().copied().fold(0.0, f64::max);
    // Near-ties (kick on 1 and 3): prefer the phase that puts the first onset on beat 1.
    let first: f64 = if first.is_finite() { first } else { 0.0 };
    let j0: usize = beats.partition_point(|b| *b < first - 0.07);
    let mut down: usize = (0..4).filter(|k| scores[*k] >= 0.85 * top).min_by_key(|k| (k + 4 - j0 % 4) % 4).unwrap_or(0);

    // Extend backwards so measure 0 starts on a downbeat at or before the first onset.
    let k: usize = (beats.len() - 1).min(8);
    let step0: f64 = (beats[k] - beats[0]) / k as f64;
    while beats[0] > first + 0.05 {
        beats.insert(0, beats[0] - step0);
        down += 1;
    }
    for _ in 0..(4 - down % 4) % 4 {
        beats.insert(0, beats[0] - step0);
    }
    // Drop leading bars that end before the first onset (within half a sixteenth).
    while beats.len() > 5 && beats[4] - (beats[4] - beats[3]) / 8.0 <= first {
        beats.drain(..4);
    }

    // Extend forwards to whole measures covering `last`.
    let (n, k): (usize, usize) = (beats.len(), (beats.len() - 1).min(8));
    let step1: f64 = (beats[n - 1] - beats[n - 1 - k]) / k as f64;
    while *beats.last().unwrap_or(&0.0) < last || (beats.len() - 1) % 4 != 0 {
        beats.push(beats[beats.len() - 1] + step1);
    }
    Grid { beats }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_tempo_and_downbeat() {
        // 100 BPM (0.6 s), kick on beat 1 of each bar starting at 0.9 s, hats on every beat.
        let mut onsets: Vec<Onset> = Vec::new();
        for i in 0..64 {
            let t: f64 = 0.3 + f64::from(i) * 0.6;
            onsets.push(Onset { time: t, strength: 0.5, accent: 0.0 });
            if (i + 3) % 4 == 0 {
                onsets.push(Onset { time: t, strength: 1.0, accent: 1.0 });
            }
        }
        let g: Grid = grid(&onsets, 40.0);
        let interval: f64 = g.beats[8] - g.beats[4];
        assert!((interval - 2.4).abs() < 0.05, "bar length {interval}");
        // First downbeat at 0.9 s: the 0.3 s pickup lands in measure 0, beat 4.
        let d: f64 = (g.start() - (0.9 - 2.4)).abs();
        assert!(d < 0.03, "grid start {}", g.start());
        assert_eq!(g.slot(0.9), SLOTS_PER_MEASURE);
        assert_eq!(g.slot(0.9 + 0.15), SLOTS_PER_MEASURE + 1);
        assert!(g.tempos().iter().all(|t| (99..=101).contains(t)), "{:?}", g.tempos());
    }

    #[test]
    fn tempo_rounding_does_not_drift() {
        let g: Grid = Grid { beats: (0..=400).map(|i| f64::from(i) * 0.4944).collect() };
        let total: f64 = g.tempos().iter().map(|t| 240.0 / f64::from(*t)).sum();
        assert!((total - (g.beats[400] - g.beats[0])).abs() < 0.03, "drift {total}");
    }
}
