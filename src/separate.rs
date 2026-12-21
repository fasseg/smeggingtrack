//! Chunked HT-Demucs inference with overlap-add (mirrors demucs.apply_model).

use crate::mixer::StemSet;
use anyhow::Result;

pub const SEGMENT: usize = 343_980; // 7.8 s @ 44.1 kHz, fixed by the ONNX export
pub const N_STEMS: usize = 6;
const OVERLAP: f64 = 0.25;

/// Triangular transition weights, like demucs.
fn weights() -> Vec<f32> {
    let half: usize = SEGMENT / 2;
    let mut w: Vec<f32> = (1..=half).map(|v| v as f32).collect();
    w.extend((1..=SEGMENT - half).rev().map(|v| v as f32));
    let max: f32 = w.iter().cloned().fold(0.0, f32::max);
    w.iter_mut().for_each(|v| *v /= max);
    w
}

/// `mix` is planar stereo at 44.1 kHz. `infer` maps a [2*SEGMENT] planar chunk
/// to [N_STEMS*2*SEGMENT] planar stems. `progress` gets values in 0..=1.
pub fn separate(
    mix: &[Vec<f32>; 2],
    mut infer: impl FnMut(&[f32]) -> Result<Vec<f32>>,
    mut progress: impl FnMut(f32),
    cancelled: impl Fn() -> bool,
) -> Result<StemSet> {
    let total: usize = mix[0].len();

    // Normalize like demucs: zero-mean, unit-std on the mono reference.
    let n: f64 = total.max(1) as f64;
    let mono = |i: usize| -> f64 { (f64::from(mix[0][i]) + f64::from(mix[1][i])) * 0.5 };
    let mean: f64 = (0..total).map(mono).sum::<f64>() / n;
    let var: f64 = (0..total).map(|i| (mono(i) - mean).powi(2)).sum::<f64>() / (n - 1.0).max(1.0);
    let std: f32 = (var.sqrt() as f32).max(1e-8);
    let mean: f32 = mean as f32;

    let stride: usize = ((1.0 - OVERLAP) * SEGMENT as f64) as usize;
    let n_chunks: usize = total.div_ceil(stride).max(1);
    let w: Vec<f32> = weights();

    let mut out: Vec<[Vec<f32>; 2]> = (0..N_STEMS).map(|_| [vec![0.0f32; total], vec![0.0f32; total]]).collect();
    let mut wsum: Vec<f32> = vec![0.0; total];
    let mut chunk: Vec<f32> = vec![0.0; 2 * SEGMENT];

    for c in 0..n_chunks {
        if cancelled() {
            anyhow::bail!("cancelled");
        }
        let start: usize = c * stride;
        if start >= total {
            break;
        }
        let end: usize = (start + SEGMENT).min(total);
        let len: usize = end - start;
        chunk.fill(0.0);
        for ch in 0..2 {
            for i in 0..len {
                chunk[ch * SEGMENT + i] = (mix[ch][start + i] - mean) / std;
            }
        }
        let y: Vec<f32> = infer(&chunk)?;
        anyhow::ensure!(y.len() == N_STEMS * 2 * SEGMENT, "unexpected model output size {}", y.len());
        for (s, stem) in out.iter_mut().enumerate() {
            for (ch, dst) in stem.iter_mut().enumerate() {
                let src: &[f32] = &y[(s * 2 + ch) * SEGMENT..][..len];
                for i in 0..len {
                    dst[start + i] += src[i] * w[i];
                }
            }
        }
        for i in 0..len {
            wsum[start + i] += w[i];
        }
        progress((c + 1) as f32 / n_chunks as f32);
    }

    for stem in out.iter_mut() {
        for dst in stem.iter_mut() {
            for (v, ws) in dst.iter_mut().zip(wsum.iter()) {
                *v = *v / ws.max(1e-8) * std + mean;
            }
        }
    }
    Ok(StemSet::new(out))
}
