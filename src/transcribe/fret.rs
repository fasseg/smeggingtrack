//! Pitch → (string, fret) assignment: Viterbi over playable chord shapes, minimising
//! hand movement and stretch.

const MAX_FRET: u8 = 20;
const MAX_CANDIDATES: usize = 48;

/// One fingering: (string index, 0 = highest; fret) per note.
pub type Shape = Vec<(usize, u8)>;

struct Candidate {
    shape: Shape,
    cost: f32,
    /// Lowest fretted fret; None if all open strings.
    pos: Option<u8>,
}

fn shapes(pitches: &[u8], tuning: &[u8], max_span: u8) -> Vec<Candidate> {
    fn dfs(i: usize, pitches: &[u8], tuning: &[u8], max_span: u8, used: &mut Vec<bool>, cur: &mut Shape, out: &mut Vec<Shape>) {
        if out.len() >= 4096 {
            return;
        }
        if i == pitches.len() {
            out.push(cur.clone());
            return;
        }
        for s in 0..tuning.len() {
            if used[s] || pitches[i] < tuning[s] || pitches[i] - tuning[s] > MAX_FRET {
                continue;
            }
            let fret: u8 = pitches[i] - tuning[s];
            let fretted = cur.iter().map(|(_, f)| *f).chain([fret]).filter(|f| *f > 0);
            let (lo, hi): (u8, u8) = fretted.fold((u8::MAX, 0), |(lo, hi), f| (lo.min(f), hi.max(f)));
            if hi > 0 && hi - lo > max_span {
                continue;
            }
            used[s] = true;
            cur.push((s, fret));
            dfs(i + 1, pitches, tuning, max_span, used, cur, out);
            cur.pop();
            used[s] = false;
        }
    }
    let mut raw: Vec<Shape> = Vec::new();
    dfs(0, pitches, tuning, max_span, &mut vec![false; tuning.len()], &mut Vec::new(), &mut raw);
    let mut out: Vec<Candidate> = raw
        .into_iter()
        .map(|shape| {
            let fretted: Vec<u8> = shape.iter().map(|(_, f)| *f).filter(|f| *f > 0).collect();
            let pos: Option<u8> = fretted.iter().min().copied();
            let span: f32 = pos.map_or(0.0, |lo| f32::from(fretted.iter().max().unwrap_or(&lo) - lo));
            let height: f32 = fretted.iter().map(|f| f32::from(*f)).sum::<f32>() / pitches.len() as f32;
            Candidate { shape, cost: span * 0.8 + height * 0.08, pos }
        })
        .collect();
    out.sort_by(|a, b| a.cost.total_cmp(&b.cost));
    out.truncate(MAX_CANDIDATES);
    out
}

/// Fit pitches onto the instrument: octave-shift out-of-range notes, dedupe, limit to the string count.
fn playable(pitches: &[u8], tuning: &[u8]) -> Vec<u8> {
    let lo: u8 = tuning.iter().copied().min().unwrap_or(40);
    let hi: u8 = tuning.iter().copied().max().unwrap_or(64) + MAX_FRET;
    let mut p: Vec<u8> = pitches
        .iter()
        .map(|&n| {
            let mut n: u8 = n;
            while n < lo {
                n += 12;
            }
            while n > hi {
                n -= 12;
            }
            n
        })
        .collect();
    p.sort_unstable();
    p.dedup();
    if p.len() > tuning.len() {
        // Keep the bass note and the top voices.
        let top: Vec<u8> = p[p.len() - (tuning.len() - 1)..].to_vec();
        p.truncate(1);
        p.extend(top);
    }
    p
}

fn candidates(pitches: &[u8], tuning: &[u8]) -> Vec<Candidate> {
    let mut p: Vec<u8> = playable(pitches, tuning);
    while !p.is_empty() {
        for span in [4, 6] {
            let c: Vec<Candidate> = shapes(&p, tuning, span);
            if !c.is_empty() {
                return c;
            }
        }
        p.pop();
    }
    vec![Candidate { shape: Vec::new(), cost: 0.0, pos: None }]
}

/// Fingering for each chord in order.
pub fn assign(chords: &[Vec<u8>], tuning: &[u8]) -> Vec<Shape> {
    let layers: Vec<Vec<Candidate>> = chords.iter().map(|c| candidates(c, tuning)).collect();
    let moved = |a: Option<u8>, b: Option<u8>| -> f32 {
        match (a, b) {
            (Some(a), Some(b)) => f32::from(a.abs_diff(b)) * 0.5 + if a.abs_diff(b) > 4 { 2.0 } else { 0.0 },
            _ => 0.0,
        }
    };
    let mut cost: Vec<f32> = Vec::new();
    let mut back: Vec<Vec<usize>> = Vec::with_capacity(layers.len());
    for (li, layer) in layers.iter().enumerate() {
        let mut next: Vec<f32> = Vec::with_capacity(layer.len());
        let mut from: Vec<usize> = Vec::with_capacity(layer.len());
        for c in layer {
            if li == 0 {
                next.push(c.cost);
                from.push(0);
                continue;
            }
            let (bi, bc): (usize, f32) = layers[li - 1]
                .iter()
                .enumerate()
                .map(|(pi, p)| (pi, cost[pi] + moved(p.pos, c.pos)))
                .min_by(|a, b| a.1.total_cmp(&b.1))
                .unwrap_or((0, 0.0));
            next.push(bc + c.cost);
            from.push(bi);
        }
        cost = next;
        back.push(from);
    }
    let mut out: Vec<Shape> = vec![Vec::new(); layers.len()];
    let Some(mut i) = (0..cost.len()).min_by(|a, b| cost[*a].total_cmp(&cost[*b])) else { return out };
    for li in (0..layers.len()).rev() {
        out[li] = layers[li][i].shape.clone();
        i = back[li][i];
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    const GUITAR: [u8; 6] = [64, 59, 55, 50, 45, 40];

    #[test]
    fn open_e_major_and_low_e() {
        // E major chord: E2 B2 E3 G#3 B3 E4 → 0 2 2 1 0 0.
        let s: Vec<Shape> = assign(&[vec![40, 47, 52, 56, 59, 64], vec![40]], &GUITAR);
        let mut frets: Vec<(usize, u8)> = s[0].clone();
        frets.sort_unstable();
        assert_eq!(frets, vec![(0, 0), (1, 0), (2, 1), (3, 2), (4, 2), (5, 0)]);
        assert_eq!(s[1], vec![(5, 0)]);
    }

    #[test]
    fn stays_in_position_and_handles_range() {
        // A scale run stays in one hand position.
        let run: Vec<Vec<u8>> = [57, 60, 62, 64, 67, 69, 72, 74].iter().map(|p| vec![*p]).collect();
        let s: Vec<Shape> = assign(&run, &GUITAR);
        let frets: Vec<u8> = s.iter().map(|c| c[0].1).filter(|f| *f > 0).collect();
        assert!(frets.windows(2).all(|w| w[0].abs_diff(w[1]) <= 4), "{s:?}");
        // Below range → octave up; above → down; too many notes → trimmed.
        assert_eq!(assign(&[vec![30]], &GUITAR)[0].len(), 1);
        assert_eq!(assign(&[vec![100]], &GUITAR)[0].len(), 1);
        assert!(assign(&[(40..50).collect()], &GUITAR)[0].len() <= 6);
    }
}
