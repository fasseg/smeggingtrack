//! MuScriptor ONNX inference: `cond.onnx` (audio → prefix) + `lm-int8.onnx` (greedy decoder, explicit KV cache).

use super::events::{self, Tracker, EOS, VOCAB};
use super::Size;
use crate::engine;
use anyhow::{anyhow, Context, Result};
use ort::session::builder::GraphOptimizationLevel;
use ort::session::{Session, SessionOutputs};
use ort::value::{DynValue, Tensor, TensorRef};
use std::path::Path;

pub const SAMPLE_RATE: u32 = 16_000;
pub const CHUNK: usize = 80_000;
const CHUNK_SECS: f64 = 5.0;
/// Forced prompt + generated tokens per chunk.
const MAX_TOKENS: usize = 2000;
/// Chunks quieter than this (RMS) are skipped as silence.
const SILENCE_RMS: f32 = 1e-3;

struct Dims {
    dim: usize,
    heads: usize,
    layers: usize,
    /// Logit width; also the initial token id.
    card: i64,
}

fn dims(size: Size) -> Dims {
    match size {
        Size::Small => Dims { dim: 768, heads: 12, layers: 14, card: 1393 },
        Size::Medium => Dims { dim: 1024, heads: 16, layers: 24, card: 1395 },
        Size::Large => Dims { dim: 1536, heads: 24, layers: 48, card: 1395 },
    }
}

/// What to transcribe: MT3_FULL_PLUS group ids for conditioning plus the hard output restriction.
pub struct Instruments<'a> {
    pub groups: &'a [i64],
    /// Representative GM programs allowed in the output.
    pub programs: &'a [u8],
    pub drums: bool,
}

pub struct Transcriber {
    cond: Session,
    lm: Session,
    dims: Dims,
}

fn session(path: &Path) -> Result<Session> {
    let threads: usize = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4);
    Session::builder(&engine::environment()?)?
        .with_optimization_level(GraphOptimizationLevel::All)
        .map_err(ort::Error::<()>::from)?
        .with_intra_threads(threads)
        .map_err(ort::Error::<()>::from)?
        .commit_from_file(path)
        .with_context(|| format!("loading model {}", path.display()))
}

fn take(out: &mut SessionOutputs<'_>, name: &str) -> Result<DynValue> {
    out.remove(name).ok_or_else(|| anyhow!("model has no '{name}' output"))
}

impl Transcriber {
    pub fn new(size: Size) -> Result<Self> {
        let (cond, lm) = size.paths()?;
        Ok(Self { cond: session(&cond)?, lm: session(&lm)?, dims: dims(size) })
    }

    fn empty_cache(&self) -> Result<DynValue> {
        let d: &Dims = &self.dims;
        Ok(Tensor::from_array(([d.layers, 1, 0, d.heads, 64], Vec::<f32>::new()))?.into_dyn())
    }

    fn prefix(&mut self, chunk: &[f32], groups: &[i64]) -> Result<DynValue> {
        let groups: Vec<i64> = if groups.is_empty() { vec![-1] } else { groups.to_vec() };
        let audio: TensorRef<'_, f32> = TensorRef::from_array_view(([1usize, CHUNK], chunk))?;
        let inst: Tensor<i64> = Tensor::from_array(([1usize, groups.len()], groups))?;
        let dataset: Tensor<i64> = Tensor::from_array(([1usize, 1], vec![-1i64]))?;
        let mut out = self.cond.run(ort::inputs!["audio" => audio, "instrument" => inst, "dataset" => dataset])?;
        take(&mut out, "prefix")
    }

    /// One decoder call; returns masked argmax and the grown KV cache.
    fn step(&mut self, tokens: Vec<i64>, prefix: DynValue, past: (DynValue, DynValue), forbidden: &[bool]) -> Result<(i64, (DynValue, DynValue))> {
        let n: usize = tokens.len();
        let tokens: Tensor<i64> = Tensor::from_array(([1usize, n], tokens))?;
        let mut out = self.lm.run(ort::inputs![
            "tokens" => tokens,
            "prefix" => prefix,
            "past_k" => past.0,
            "past_v" => past.1,
        ])?;
        let (_, logits): (&ort::value::Shape, &[f32]) = out
            .get("logits")
            .ok_or_else(|| anyhow!("model has no 'logits' output"))?
            .try_extract_tensor::<f32>()?;
        let best: i64 = logits
            .iter()
            .take(VOCAB)
            .enumerate()
            .filter(|(i, _)| !forbidden[*i])
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i as i64)
            .unwrap_or(EOS);
        Ok((best, (take(&mut out, "present_k")?, take(&mut out, "present_v")?)))
    }

    /// Transcribe 16 kHz mono audio; `progress` gets 0..=1.
    pub fn transcribe(
        &mut self,
        audio: &[f32],
        inst: &Instruments<'_>,
        progress: &dyn Fn(f32),
        cancelled: &dyn Fn() -> bool,
    ) -> Result<Vec<events::Note>> {
        let forbidden: Vec<bool> = (0..VOCAB as i64)
            .map(|id| (events::is_program(id) && !inst.programs.iter().any(|p| events::program_token(*p) == id)) || (events::is_drum(id) && !inst.drums))
            .collect();
        let n_chunks: usize = audio.len().div_ceil(CHUNK).max(1);
        let mut tracker: Tracker = Tracker::default();
        let mut chunk: Vec<f32> = vec![0.0; CHUNK];
        for i in 0..n_chunks {
            anyhow::ensure!(!cancelled(), "cancelled");
            progress(i as f32 / n_chunks as f32);
            let src: &[f32] = &audio[(i * CHUNK).min(audio.len())..((i + 1) * CHUNK).min(audio.len())];
            chunk.fill(0.0);
            chunk[..src.len()].copy_from_slice(src);
            let seek: f64 = i as f64 * CHUNK_SECS;
            tracker.boundary(seek, (i + 1 < n_chunks).then_some(seek + CHUNK_SECS));

            let rms: f32 = (chunk.iter().map(|x| x * x).sum::<f32>() / CHUNK as f32).sqrt();
            if rms < SILENCE_RMS {
                // Empty tie section: everything still sounding ends here.
                tracker.feed(events::TIE);
                continue;
            }

            let mut prompt: Vec<i64> = vec![self.dims.card];
            if i > 0 {
                prompt.extend(tracker.prologue());
            }
            prompt[1..].iter().for_each(|t| tracker.feed(*t));
            let mut len: usize = prompt.len() - 1;
            let prefix: DynValue = self.prefix(&chunk, inst.groups)?;
            let past: (DynValue, DynValue) = (self.empty_cache()?, self.empty_cache()?);
            let (mut tok, mut past) = self.step(prompt, prefix, past, &forbidden)?;
            let no_prefix: Vec<f32> = Vec::new();
            let trace: bool = std::env::var_os("SMEGGINGTRACK_TRACE").is_some();
            let mut emitted: Vec<i64> = Vec::new();
            while tok != EOS && len < MAX_TOKENS {
                if trace {
                    emitted.push(tok);
                }
                anyhow::ensure!(!cancelled(), "cancelled");
                tracker.feed(tok);
                len += 1;
                if len >= MAX_TOKENS {
                    break;
                }
                let prefix: DynValue = Tensor::from_array(([1usize, 0, self.dims.dim], no_prefix.clone()))?.into_dyn();
                (tok, past) = self.step(vec![tok], prefix, past, &forbidden)?;
            }
            if trace {
                eprintln!("chunk {i} rms {rms:.4}: {emitted:?}");
            }
        }
        progress(1.0);
        Ok(tracker.finish())
    }
}
