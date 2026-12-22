//! MuScriptor ONNX inference: `cond.onnx` (audio → prefix) + `lm-int8.onnx` (greedy decoder, explicit KV cache).
//! Local exports also carry a fixed-shape fp16 decoder for GPUs (`gpu.rs`), used when one works.

use super::events::{self, Tracker, EOS, VOCAB};
use super::gpu::{self, GpuLm};
use super::Size;
use crate::compute::Device;
use anyhow::{anyhow, Context, Result};
use ort::session::{Session, SessionOutputs};
use ort::value::{DynValue, Tensor, TensorRef};
use std::path::{Path, PathBuf};
use std::rc::Rc;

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
    /// The decoder takes several rows per call (`tools/muscriptor-export.sh`); the hosted
    /// conversion is fixed to one.
    batched: bool,
    /// Where the GPU decoder files are, if this model has them.
    gpu_dir: Option<PathBuf>,
    /// For the current decoding settings; rebuilt when they change.
    gpu: Option<GpuLm>,
    /// Why the GPU decoder isn't used after it failed; it isn't tried again.
    gpu_failed: Option<String>,
}

/// CPU: the decoder's shapes change every step, which GPU graph compilers would recompile.
fn session(path: &Path) -> Result<Session> {
    crate::compute::cpu_session(path)
}

fn take(out: &mut SessionOutputs<'_>, name: &str) -> Result<DynValue> {
    out.remove(name).ok_or_else(|| anyhow!("model has no '{name}' output"))
}

/// Decoder options, as upstream MuScriptor's `beam_size` and `cfg_coef`.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct Decoding {
    /// Beam search width; 1 = greedy.
    pub beam: usize,
    /// Classifier-free guidance; 1 = off, higher follows the instrument conditioning harder.
    pub cfg: f32,
}

impl Default for Decoding {
    fn default() -> Self {
        Self { beam: 1, cfg: 1.0 }
    }
}

impl Decoding {
    pub const MAX_BEAM: usize = 8;
    pub const MAX_CFG: f32 = 4.0;

    pub fn guided(self) -> bool {
        (self.cfg - 1.0).abs() > 1e-3
    }

    /// Decoder runs per token relative to greedy.
    pub fn cost(self) -> usize {
        self.beam.max(1) * if self.guided() { 2 } else { 1 }
    }

    /// Peak KV-cache memory for one chunk of `positions` (prefix + tokens): one cache per beam,
    /// two with CFG, and the parents alive while the children are built.
    pub fn peak_bytes(self, size: Size, positions: usize) -> u64 {
        let d: Dims = dims(size);
        let per_cache: u64 = (d.layers * d.dim * 4 * 2 * positions) as u64;
        per_cache * self.cost() as u64 * 2
    }

    pub fn clamped(self) -> Self {
        // 0.1 steps, as in the cache key.
        let cfg: f32 = (self.cfg.clamp(1.0, Self::MAX_CFG) * 10.0).round() / 10.0;
        Self { beam: self.beam.clamp(1, Self::MAX_BEAM), cfg }
    }
}

/// Conditioning frames in the prefix (5 s at 100 Hz, plus one).
const FRAMES: usize = 501;
/// Upstream `beam_length_score_alpha`.
const LENGTH_ALPHA: f32 = 0.75;

type Cache = Rc<(DynValue, DynValue)>;

/// One beam: generated tokens, summed log-prob, next-token log-probs, and where its KV cache
/// lives (`S`); ended beams have no cache.
struct Hyp<S> {
    tokens: Vec<i64>,
    score: f32,
    ended: bool,
    logp: Vec<f32>,
    state: Option<S>,
}

/// Upstream's length normalization.
fn norm(score: f32, len: usize) -> f32 {
    score / (len.max(1) as f32).powf(LENGTH_ALPHA)
}

/// Next beams as (parent, token or None to carry an ended beam, raw score): top-`width` by
/// length-normalized score over every live beam's top-`width` tokens.
fn select<S>(beams: &[Hyp<S>], forced: usize, width: usize) -> Vec<(usize, Option<i64>, f32)> {
    let mut cands: Vec<(f32, usize, Option<i64>, f32)> = Vec::new();
    for (bi, h) in beams.iter().enumerate() {
        if h.ended {
            cands.push((norm(h.score, forced + h.tokens.len()), bi, None, h.score));
            continue;
        }
        let mut top: Vec<(usize, f32)> = h.logp.iter().copied().enumerate().filter(|(_, l)| l.is_finite()).collect();
        let k: usize = width.min(top.len());
        if k == 0 {
            cands.push((norm(h.score, forced + h.tokens.len()), bi, Some(EOS), h.score));
            continue;
        }
        top.select_nth_unstable_by(k - 1, |a, b| b.1.total_cmp(&a.1));
        for &(tok, lp) in &top[..k] {
            let raw: f32 = h.score + lp;
            cands.push((norm(raw, forced + h.tokens.len() + 1), bi, Some(tok as i64), raw));
        }
    }
    cands.sort_by(|a, b| b.0.total_cmp(&a.0));
    cands.truncate(width);
    cands.into_iter().map(|(_, bi, tok, raw)| (bi, tok, raw)).collect()
}

/// Best beam by length-normalized score (upstream compares raw sums here), without EOS.
fn best<S>(beams: Vec<Hyp<S>>, forced: usize) -> Result<Vec<i64>> {
    let best: Hyp<S> = beams
        .into_iter()
        .max_by(|a, b| norm(a.score, forced + a.tokens.len()).total_cmp(&norm(b.score, forced + b.tokens.len())))
        .context("no beam")?;
    let mut tokens: Vec<i64> = best.tokens;
    if tokens.last() == Some(&EOS) {
        tokens.pop();
    }
    Ok(tokens)
}

/// Guidance, forbidden-token mask and log-softmax over one row of logits.
fn guide(mut logits: Vec<f32>, uncond: Option<&[f32]>, dec: Decoding, forbidden: &[bool]) -> Vec<f32> {
    if let Some(u) = uncond {
        logits.iter_mut().zip(u).for_each(|(l, u)| *l = u + (*l - u) * dec.cfg);
    }
    logits.iter_mut().zip(forbidden).filter(|(_, f)| **f).for_each(|(l, _)| *l = f32::NEG_INFINITY);
    let max: f32 = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let lse: f32 = max + logits.iter().map(|l| (l - max).exp()).sum::<f32>().ln();
    logits.iter_mut().for_each(|l| *l -= lse);
    logits
}

/// Make row `i` of a [L, R, T, H, Dh] tensor a copy of row `idx[i]`, in place; only changed
/// rows are copied (sources are read before anything is overwritten).
fn reorder_rows(v: &mut DynValue, idx: &[usize]) -> Result<()> {
    let (shape, data): (&ort::value::Shape, &mut [f32]) = v.try_extract_tensor_mut::<f32>()?;
    let d: Vec<usize> = shape.iter().map(|x| *x as usize).collect();
    anyhow::ensure!(d.len() == 5 && idx.len() == d[1] && idx.iter().all(|i| *i < d[1]), "unexpected KV cache shape {d:?}");
    let row: usize = d[2] * d[3] * d[4];
    let changed: Vec<(usize, usize)> = idx.iter().copied().enumerate().filter(|(i, r)| i != r).collect();
    for l in 0..d[0] {
        let base: usize = l * d[1] * row;
        let saved: Vec<Vec<f32>> = changed.iter().map(|(_, r)| data[base + r * row..base + (r + 1) * row].to_vec()).collect();
        for ((i, _), src) in changed.iter().zip(saved) {
            data[base + i * row..base + (i + 1) * row].copy_from_slice(&src);
        }
    }
    Ok(())
}

/// Rows `idx` of a [L, R, T, H, Dh] tensor.
fn gather_rows(v: &DynValue, idx: &[usize]) -> Result<DynValue> {
    let (shape, data): (&ort::value::Shape, &[f32]) = v.try_extract_tensor::<f32>()?;
    let d: Vec<usize> = shape.iter().map(|x| *x as usize).collect();
    anyhow::ensure!(d.len() == 5 && idx.iter().all(|i| *i < d[1]), "unexpected KV cache shape {d:?}");
    let row: usize = d[2] * d[3] * d[4];
    let mut out: Vec<f32> = Vec::with_capacity(d[0] * idx.len() * row);
    for l in 0..d[0] {
        for &r in idx {
            let at: usize = (l * d[1] + r) * row;
            out.extend_from_slice(&data[at..at + row]);
        }
    }
    Ok(Tensor::from_array(([d[0], idx.len(), d[2], d[3], d[4]], out))?.into_dyn())
}

impl Transcriber {
    pub fn new(size: Size) -> Result<Self> {
        let (cond, lm) = size.paths()?;
        let gpu_dir: Option<PathBuf> = lm.parent().filter(|d| gpu::present(d)).map(Path::to_path_buf);
        let lm: Session = session(&lm)?;
        let batched: bool = lm
            .inputs()
            .iter()
            .find(|i| i.name() == "tokens")
            .is_some_and(|i| matches!(i.dtype(), ort::value::ValueType::Tensor { shape, .. } if shape.first().is_some_and(|d| *d < 0)));
        Ok(Self { cond: session(&cond)?, lm, dims: dims(size), batched, gpu_dir, gpu: None, gpu_failed: None })
    }

    /// Where the decoder runs, e.g. "GPU (MIGraphX)", or "CPU" with the reason.
    pub fn placement(&self) -> String {
        match (&self.gpu, &self.gpu_failed, &self.gpu_dir) {
            (Some(g), _, _) => g.backend().to_owned(),
            (None, Some(why), _) => format!("CPU (GPU decoder failed: {why})"),
            (None, None, None) => "CPU (this model has no GPU decoder; export it with tools/muscriptor-export.sh)".into(),
            (None, None, Some(_)) => "CPU".into(),
        }
    }

    /// Load (or compile) the GPU decoder for `dec`, unless the CPU is wanted. With GPU only,
    /// failing is an error; otherwise the CPU decoder is used and the reason kept.
    fn prepare_gpu(&mut self, dec: Decoding, stage: &dyn Fn(&str)) -> Result<()> {
        let pref: Device = crate::compute::preference();
        let Some(dir) = self.gpu_dir.clone() else { return Ok(()) };
        if pref == Device::Cpu || self.gpu_failed.is_some() {
            self.gpu = None;
            return Ok(());
        }
        let branches: usize = if dec.guided() { 2 } else { 1 };
        if self.gpu.as_ref().is_some_and(|g| g.beams == dec.beam && g.branches == branches) {
            return Ok(());
        }
        // Free the old sessions' device memory first.
        self.gpu = None;
        match GpuLm::new(&dir, dec.beam, branches, stage) {
            Ok(g) => self.gpu = Some(g),
            Err(e) => self.gpu_lost(e)?,
        }
        Ok(())
    }

    /// The GPU decoder failed: an error with GPU only, else remember why and use the CPU.
    fn gpu_lost(&mut self, e: anyhow::Error) -> Result<()> {
        self.gpu = None;
        if crate::compute::preference() == Device::Gpu {
            return Err(e.context("GPU decoder (Settings → Processing is set to GPU only)"));
        }
        let why: String = format!("{e:#}").split("\nStacktrace:").next().unwrap_or_default().trim().to_owned();
        eprintln!("GPU decoder unavailable, decoding on the CPU: {why}");
        self.gpu_failed = Some(why);
        Ok(())
    }

    fn empty_cache(&self, rows: usize) -> Result<Cache> {
        let d: &Dims = &self.dims;
        let empty = || Tensor::from_array(([d.layers, rows, 0, d.heads, 64], Vec::<f32>::new())).map(|t| t.into_dyn());
        Ok(Rc::new((empty()?, empty()?)))
    }

    fn prefix(&mut self, chunk: &[f32], groups: &[i64]) -> Result<DynValue> {
        let groups: Vec<i64> = if groups.is_empty() { vec![-1] } else { groups.to_vec() };
        let audio: TensorRef<'_, f32> = TensorRef::from_array_view(([1usize, CHUNK], chunk))?;
        let inst: Tensor<i64> = Tensor::from_array(([1usize, groups.len()], groups))?;
        let dataset: Tensor<i64> = Tensor::from_array(([1usize, 1], vec![-1i64]))?;
        let mut out = self.cond.run(ort::inputs!["audio" => audio, "instrument" => inst, "dataset" => dataset])?;
        take(&mut out, "prefix")
    }

    /// Upstream's null condition for CFG: audio of length 0 (all frames zero) and
    /// instrument/dataset "none", padded to the conditional prefix's length.
    fn null_prefix(&mut self, groups: usize) -> Result<DynValue> {
        let silent: Vec<f32> = vec![0.0; CHUNK];
        let p: DynValue = self.prefix(&silent, &vec![-1; groups.max(1)])?;
        let (shape, data): (&ort::value::Shape, &[f32]) = p.try_extract_tensor::<f32>()?;
        let dims: Vec<usize> = shape.iter().map(|d| *d as usize).collect();
        anyhow::ensure!(data.len() >= FRAMES * self.dims.dim, "conditioner output doesn't match the model size");
        let mut data: Vec<f32> = data.to_vec();
        data[..FRAMES * self.dims.dim].fill(0.0);
        Ok(Tensor::from_array((dims, data))?.into_dyn())
    }

    /// One decoder call: logits (first `VOCAB`) and the grown KV cache.
    fn run_lm(&mut self, tokens: Vec<i64>, prefix: &DynValue, past: &Cache) -> Result<(Vec<f32>, Cache)> {
        let n: usize = tokens.len();
        let tokens: Tensor<i64> = Tensor::from_array(([1usize, n], tokens))?;
        let mut out = self.lm.run(ort::inputs![
            "tokens" => tokens,
            "prefix" => prefix,
            "past_k" => &past.0,
            "past_v" => &past.1,
        ])?;
        let (_, logits): (&ort::value::Shape, &[f32]) = out
            .get("logits")
            .ok_or_else(|| anyhow!("model has no 'logits' output"))?
            .try_extract_tensor::<f32>()?;
        anyhow::ensure!(logits.len() >= VOCAB, "decoder output doesn't match the model size");
        let logits: Vec<f32> = logits[..VOCAB].to_vec();
        Ok((logits, Rc::new((take(&mut out, "present_k")?, take(&mut out, "present_v")?))))
    }

    /// Feed `tokens` to the conditional (and with CFG the unconditional) decoder; returns
    /// guided, masked next-token log-probs.
    #[allow(clippy::too_many_arguments)]
    fn advance(
        &mut self,
        tokens: Vec<i64>,
        prefix: (&DynValue, Option<&DynValue>),
        cond: &Cache,
        uncond: Option<&Cache>,
        dec: Decoding,
        forbidden: &[bool],
    ) -> Result<(Vec<f32>, Cache, Option<Cache>)> {
        let (logits, cond) = self.run_lm(tokens.clone(), prefix.0, cond)?;
        let (u, uncond): (Option<Vec<f32>>, Option<Cache>) = match (prefix.1, uncond) {
            (Some(p), Some(c)) => {
                let (u, c) = self.run_lm(tokens, p, c)?;
                (Some(u), Some(c))
            }
            _ => (None, None),
        };
        let logits: Vec<f32> = guide(logits, u.as_deref(), dec, forbidden);
        Ok((logits, cond, uncond))
    }

    /// Decode one chunk after the forced `prompt`; returns the generated tokens without EOS.
    /// One decoder call per beam (and per CFG branch) and step.
    #[allow(clippy::too_many_arguments)]
    fn decode_chunk(
        &mut self,
        prompt: Vec<i64>,
        prefix: &DynValue,
        null: Option<&DynValue>,
        dec: Decoding,
        forbidden: &[bool],
        cancelled: &dyn Fn() -> bool,
    ) -> Result<Vec<i64>> {
        let forced: usize = prompt.len() - 1;
        let empty: Cache = self.empty_cache(1)?;
        let (logp, cond, uncond) = self.advance(prompt, (prefix, null), &empty, null.map(|_| &empty), dec, forbidden)?;
        let no_prefix: DynValue = Tensor::from_array(([1usize, 0, self.dims.dim], Vec::<f32>::new()))?.into_dyn();
        let step_prefix: (&DynValue, Option<&DynValue>) = (&no_prefix, null.map(|_| &no_prefix));
        let mut beams: Vec<Hyp<(Cache, Option<Cache>)>> = vec![Hyp { tokens: Vec::new(), score: 0.0, ended: false, logp, state: Some((cond, uncond)) }];
        while !beams.iter().all(|h| h.ended) {
            anyhow::ensure!(!cancelled(), "cancelled");
            let mut next: Vec<Hyp<(Cache, Option<Cache>)>> = Vec::with_capacity(dec.beam);
            for (bi, tok, raw) in select(&beams, forced, dec.beam) {
                let parent: &Hyp<(Cache, Option<Cache>)> = &beams[bi];
                let mut tokens: Vec<i64> = parent.tokens.clone();
                let Some(tok) = tok else {
                    next.push(Hyp { tokens, logp: Vec::new(), state: None, ..*parent });
                    continue;
                };
                tokens.push(tok);
                if tok == EOS || forced + tokens.len() >= MAX_TOKENS {
                    next.push(Hyp { tokens, score: raw, ended: true, logp: Vec::new(), state: None });
                    continue;
                }
                let (cond, uncond) = parent.state.clone().context("live beam without cache")?;
                let (logp, cond, uncond) = self.advance(vec![tok], step_prefix, &cond, uncond.as_ref(), dec, forbidden)?;
                next.push(Hyp { tokens, score: raw, ended: false, logp, state: Some((cond, uncond)) });
            }
            beams = next;
        }
        best(beams, forced)
    }

    /// Same as `decode_chunk`, but all beams go through one decoder call per step (per CFG
    /// branch: batching the branches together would let INT8's per-batch activation scale
    /// shift the guided logits). Cache rows follow the live beams.
    #[allow(clippy::too_many_arguments)]
    fn decode_chunk_batched(
        &mut self,
        prompt: Vec<i64>,
        prefix: &DynValue,
        null: Option<&DynValue>,
        dec: Decoding,
        forbidden: &[bool],
        cancelled: &dyn Fn() -> bool,
    ) -> Result<Vec<i64>> {
        let forced: usize = prompt.len() - 1;
        let row = |l: &[f32], r: usize| l[r * VOCAB..(r + 1) * VOCAB].to_vec();
        // Per branch (conditional, then unconditional): KV cache and the latest logits.
        let mut caches: Vec<Cache> = Vec::new();
        let mut logits: Vec<Vec<f32>> = Vec::new();
        for p in std::iter::once(prefix).chain(null) {
            let (l, c) = self.run_rows(prompt.clone(), 1, prompt.len(), p, &self.empty_cache(1)?)?;
            logits.push(l);
            caches.push(c);
        }
        let logp: Vec<f32> = guide(row(&logits[0], 0), logits.get(1).map(|u| row(u, 0)).as_deref(), dec, forbidden);
        let mut beams: Vec<Hyp<usize>> = vec![Hyp { tokens: Vec::new(), score: 0.0, ended: false, logp, state: Some(0) }];
        let mut live: usize = 1;
        while !beams.iter().all(|h| h.ended) {
            anyhow::ensure!(!cancelled(), "cancelled");
            let mut next: Vec<Hyp<usize>> = Vec::with_capacity(dec.beam);
            // Live children hold their parent's cache row until rows are assigned below.
            for (bi, tok, raw) in select(&beams, forced, dec.beam) {
                let parent: &Hyp<usize> = &beams[bi];
                let mut tokens: Vec<i64> = parent.tokens.clone();
                let Some(tok) = tok else {
                    next.push(Hyp { tokens, logp: Vec::new(), state: None, ..*parent });
                    continue;
                };
                tokens.push(tok);
                let ended: bool = tok == EOS || forced + tokens.len() >= MAX_TOKENS;
                let state: Option<usize> = if ended { None } else { Some(parent.state.context("live beam without cache")?) };
                next.push(Hyp { tokens, score: raw, ended, logp: Vec::new(), state });
            }
            // Rows in parent order, so a beam that just extends itself keeps its row (no copy).
            let mut order: Vec<usize> = (0..next.len()).filter(|i| !next[*i].ended).collect();
            order.sort_by_key(|i| next[*i].state);
            let idx: Vec<usize> = order.iter().map(|i| next[*i].state.unwrap_or(0)).collect();
            let toks: Vec<i64> = order.iter().map(|i| *next[*i].tokens.last().unwrap_or(&EOS)).collect();
            for (r, i) in order.iter().enumerate() {
                next[*i].state = Some(r);
            }
            if !idx.is_empty() {
                let rows: usize = idx.len();
                let no_prefix: DynValue = Tensor::from_array(([rows, 0, self.dims.dim], Vec::<f32>::new()))?.into_dyn();
                for (cache, l) in caches.iter_mut().zip(logits.iter_mut()) {
                    let c: Cache = std::mem::replace(cache, self.empty_cache(0)?);
                    let c: Cache = if rows == live {
                        if idx.iter().enumerate().all(|(i, r)| i == *r) {
                            c
                        } else {
                            let (mut k, mut v) = Rc::try_unwrap(c).map_err(|_| anyhow!("KV cache still shared"))?;
                            reorder_rows(&mut k, &idx)?;
                            reorder_rows(&mut v, &idx)?;
                            Rc::new((k, v))
                        }
                    } else {
                        Rc::new((gather_rows(&c.0, &idx)?, gather_rows(&c.1, &idx)?))
                    };
                    (*l, *cache) = self.run_rows(toks.clone(), rows, 1, &no_prefix, &c)?;
                }
                live = rows;
                for h in next.iter_mut().filter(|h| !h.ended) {
                    let r: usize = h.state.context("live beam without row")?;
                    h.logp = guide(row(&logits[0], r), logits.get(1).map(|u| row(u, r)).as_deref(), dec, forbidden);
                }
            }
            beams = next;
        }
        best(beams, forced)
    }

    /// `decode_chunk_batched` on the GPU decoder: a fixed number of cache rows (beams × CFG
    /// branches, both branches in one call), reordered on the device by `src`; rows of ended
    /// beams idle.
    #[allow(clippy::too_many_arguments)]
    fn decode_chunk_gpu(
        &mut self,
        prompt: Vec<i64>,
        prefix: &DynValue,
        null: Option<&DynValue>,
        dec: Decoding,
        forbidden: &[bool],
        cancelled: &dyn Fn() -> bool,
    ) -> Result<Vec<i64>> {
        let dim: usize = self.dims.dim;
        let g: &mut GpuLm = self.gpu.as_mut().context("no GPU decoder")?;
        let forced: usize = prompt.len() - 1;
        let cond: &[f32] = prefix.try_extract_tensor::<f32>()?.1;
        let uncond: Option<&[f32]> = null.map(|n| n.try_extract_tensor::<f32>()).transpose()?.map(|t| t.1);
        let embeds: Vec<&[f32]> = std::iter::once(cond).chain(uncond).collect();
        anyhow::ensure!(embeds.len() == g.branches, "GPU decoder prepared for other decoding settings");
        let (width, branches, rows): (usize, usize, usize) = (g.beams, g.branches, g.rows());
        let (logits, card) = g.prefill(&embeds, dim, &prompt)?;
        anyhow::ensure!(card >= VOCAB && logits.len() == branches * card, "GPU decoder output doesn't match the model size");
        let row = |l: &[f32], r: usize| l[r * card..r * card + VOCAB].to_vec();
        let logp: Vec<f32> = guide(row(&logits, 0), (branches == 2).then(|| row(&logits, 1)).as_deref(), dec, forbidden);
        let mut pos: usize = cond.len() / dim + prompt.len();
        let mut beams: Vec<Hyp<usize>> = vec![Hyp { tokens: Vec::new(), score: 0.0, ended: false, logp, state: Some(0) }];
        while !beams.iter().all(|h| h.ended) {
            anyhow::ensure!(!cancelled(), "cancelled");
            let mut next: Vec<Hyp<usize>> = Vec::with_capacity(width);
            for (bi, tok, raw) in select(&beams, forced, width) {
                let parent: &Hyp<usize> = &beams[bi];
                let mut tokens: Vec<i64> = parent.tokens.clone();
                let Some(tok) = tok else {
                    next.push(Hyp { tokens, logp: Vec::new(), state: None, ..*parent });
                    continue;
                };
                tokens.push(tok);
                let ended: bool = tok == EOS || forced + tokens.len() >= MAX_TOKENS;
                let state: Option<usize> = if ended { None } else { Some(parent.state.context("live beam without cache")?) };
                next.push(Hyp { tokens, score: raw, ended, logp: Vec::new(), state });
            }
            // Live beams take rows 0.., continuing their parent's row; idle rows keep their own.
            let mut tokens: Vec<i64> = vec![EOS; rows];
            let mut src: Vec<i64> = (0..rows as i64).collect();
            let mut live: usize = 0;
            for h in next.iter_mut().filter(|h| !h.ended) {
                let parent: usize = h.state.context("live beam without row")?;
                for b in 0..branches {
                    tokens[b * width + live] = *h.tokens.last().unwrap_or(&EOS);
                    src[b * width + live] = (b * width + parent) as i64;
                }
                h.state = Some(live);
                live += 1;
            }
            if live > 0 {
                let (l, _) = g.step(&tokens, &src, pos)?;
                pos += 1;
                for h in next.iter_mut().filter(|h| !h.ended) {
                    let r: usize = h.state.context("live beam without row")?;
                    h.logp = guide(row(&l, r), (branches == 2).then(|| row(&l, width + r)).as_deref(), dec, forbidden);
                }
            }
            beams = next;
        }
        best(beams, forced)
    }

    /// One batched decoder call: `rows` × `s` tokens; logits are `rows` × `VOCAB`.
    fn run_rows(&mut self, tokens: Vec<i64>, rows: usize, s: usize, prefix: &DynValue, past: &Cache) -> Result<(Vec<f32>, Cache)> {
        let tokens: Tensor<i64> = Tensor::from_array(([rows, s], tokens))?;
        let mut out = self.lm.run(ort::inputs![
            "tokens" => tokens,
            "prefix" => prefix,
            "past_k" => &past.0,
            "past_v" => &past.1,
        ])?;
        let (shape, logits): (&ort::value::Shape, &[f32]) = out
            .get("logits")
            .ok_or_else(|| anyhow!("model has no 'logits' output"))?
            .try_extract_tensor::<f32>()?;
        let card: usize = shape.get(1).map_or(0, |c| *c as usize);
        anyhow::ensure!(shape.first() == Some(&(rows as i64)) && card >= VOCAB, "decoder output doesn't match the model size");
        let logits: Vec<f32> = logits.chunks(card).flat_map(|r| r[..VOCAB].iter().copied()).collect();
        Ok((logits, Rc::new((take(&mut out, "present_k")?, take(&mut out, "present_v")?))))
    }

    /// Transcribe 16 kHz mono audio; `progress` gets 0..=1.
    pub fn transcribe(
        &mut self,
        audio: &[f32],
        inst: &Instruments<'_>,
        dec: Decoding,
        stage: &dyn Fn(&str),
        progress: &dyn Fn(f32),
        cancelled: &dyn Fn() -> bool,
    ) -> Result<Vec<events::Note>> {
        let dec: Decoding = dec.clamped();
        self.prepare_gpu(dec, stage)?;
        if std::env::var_os("SMEGGINGTRACK_TRACE").is_some() || std::env::var_os("SMEGGINGTRACK_DECODER_INFO").is_some() {
            eprintln!("transcription decoder: {}", self.placement());
        }
        let forbidden: Vec<bool> = (0..VOCAB as i64)
            .map(|id| (events::is_program(id) && !inst.programs.iter().any(|p| events::program_token(*p) == id)) || (events::is_drum(id) && !inst.drums))
            .collect();
        let null: Option<DynValue> = if dec.guided() { Some(self.null_prefix(inst.groups.len())?) } else { None };
        let n_chunks: usize = audio.len().div_ceil(CHUNK).max(1);
        let mut tracker: Tracker = Tracker::default();
        let mut chunk: Vec<f32> = vec![0.0; CHUNK];
        let trace: bool = std::env::var_os("SMEGGINGTRACK_TRACE").is_some();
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
            let prefix: DynValue = self.prefix(&chunk, inst.groups)?;
            let mut emitted: Option<Vec<i64>> = None;
            if self.gpu.is_some() {
                match self.decode_chunk_gpu(prompt.clone(), &prefix, null.as_ref(), dec, &forbidden, cancelled) {
                    Ok(t) => emitted = Some(t),
                    Err(e) if cancelled() => return Err(e),
                    Err(e) => self.gpu_lost(e)?,
                }
            }
            let emitted: Vec<i64> = match emitted {
                Some(t) => t,
                None if self.batched && dec.beam > 1 => self.decode_chunk_batched(prompt, &prefix, null.as_ref(), dec, &forbidden, cancelled)?,
                None => self.decode_chunk(prompt, &prefix, null.as_ref(), dec, &forbidden, cancelled)?,
            };
            emitted.iter().for_each(|t| tracker.feed(*t));
            if trace {
                eprintln!("chunk {i} rms {rms:.4}: {emitted:?}");
            }
        }
        progress(1.0);
        Ok(tracker.finish())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decoding_rounds_cfg_and_estimates_memory() {
        let d: Decoding = Decoding { beam: 20, cfg: 1.25 }.clamped();
        assert_eq!((d.beam, d.cfg), (Decoding::MAX_BEAM, 1.3));
        assert!(!Decoding { beam: 1, cfg: 1.04 }.clamped().guided());
        let greedy: u64 = Decoding::default().peak_bytes(Size::Small, 1000);
        assert_eq!(Decoding { beam: 4, cfg: 2.0 }.peak_bytes(Size::Small, 1000), greedy * 8);
        assert!(Decoding { beam: 8, cfg: 2.0 }.peak_bytes(Size::Large, 1000) > 10_000_000_000);
    }

    #[test]
    fn gather_rows_reorders_the_batch_axis() {
        // The system-ort build needs an installed runtime (e.g. LD_LIBRARY_PATH=…).
        if let Err(e) = crate::engine::environment() {
            eprintln!("skipped, no ONNX Runtime: {e:#}");
            return;
        }
        // [L=2, R=3, T=1, H=1, Dh=2]: value = 100·layer + 10·row + i
        let data: Vec<f32> = (0..2).flat_map(|l| (0..3).flat_map(move |r| (0..2).map(move |i| (100 * l + 10 * r + i) as f32))).collect();
        let v: DynValue = Tensor::from_array(([2usize, 3, 1, 1, 2], data)).unwrap().into_dyn();
        let g: DynValue = gather_rows(&v, &[2, 0, 0]).unwrap();
        let (shape, out): (&ort::value::Shape, &[f32]) = g.try_extract_tensor::<f32>().unwrap();
        assert_eq!(&shape[..], &[2, 3, 1, 1, 2]);
        assert_eq!(out, &[20.0, 21.0, 0.0, 1.0, 0.0, 1.0, 120.0, 121.0, 100.0, 101.0, 100.0, 101.0]);
        assert!(gather_rows(&v, &[3]).is_err());
        let mut w: DynValue = gather_rows(&v, &[0, 1, 2]).unwrap();
        reorder_rows(&mut w, &[2, 0, 0]).unwrap();
        assert_eq!(w.try_extract_tensor::<f32>().unwrap().1, out);
    }

    #[test]
    fn beam_selection_and_guidance() {
        let lp = |v: &[f32]| guide(v.to_vec(), None, Decoding::default(), &[false; 4]);
        // Two live beams and one ended; width 3 keeps the best three by normalized score.
        let beams: Vec<Hyp<()>> = vec![
            Hyp { tokens: vec![2], score: -1.0, ended: false, logp: lp(&[0.0, 0.0, 5.0, 4.0]), state: Some(()) },
            Hyp { tokens: vec![3], score: -0.5, ended: false, logp: lp(&[0.0, 0.0, 0.0, 9.0]), state: Some(()) },
            Hyp { tokens: vec![2, EOS], score: -20.0, ended: true, logp: Vec::new(), state: None },
        ];
        let picked: Vec<(usize, Option<i64>)> = select(&beams, 0, 3).into_iter().map(|(b, t, _)| (b, t)).collect();
        assert_eq!(picked, vec![(1, Some(3)), (0, Some(2)), (0, Some(3))]);
        assert_eq!(best(beams, 0).unwrap(), vec![3]);
        // Guidance pushes away from the unconditional prediction; forbidden tokens vanish.
        let g: Vec<f32> = guide(vec![1.0, 2.0, 0.0], Some(&[2.0, 1.0, 0.0]), Decoding { beam: 1, cfg: 3.0 }, &[false, false, true]);
        assert!(g[1] > g[0] && g[2] == f32::NEG_INFINITY);
        assert!((g.iter().filter(|x| x.is_finite()).map(|x| x.exp()).sum::<f32>() - 1.0).abs() < 1e-5);
    }
}
