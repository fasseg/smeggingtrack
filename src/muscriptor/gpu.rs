//! The transcription decoder on a GPU: the fixed-shape fp16 graphs `tools/muscriptor-export.sh`
//! writes next to `lm-int8.onnx`. Graph compilers (MIGraphX) compile each graph once for its
//! shapes, and the KV cache stays in device memory between steps; only logits come back.
//!
//! Cache rows are `branch * beams + beam` (branch 1 = the unconditional CFG branch).

use crate::compute::{self, GpuSession};
use anyhow::{anyhow, Context, Result};
use ort::memory::{AllocationDevice, AllocatorType, MemoryInfo, MemoryType};
use ort::session::{IoBinding, SessionOutputs};
use ort::value::{DynValue, Tensor};
use std::path::Path;

const PREFILL: &str = "lm-gpu-prefill.onnx";
const STEP: &str = "lm-gpu-step.onnx";
const WEIGHTS: &str = "lm-gpu.weights";
pub const FILES: [&str; 3] = [PREFILL, STEP, WEIGHTS];
/// Prefill length the export uses (`NPRE` in tools/muscriptor_export.py).
const NPRE: usize = 1024;

/// The GPU decoder files are in `dir` (local exports only).
pub fn present(dir: &Path) -> bool {
    FILES.iter().all(|f| dir.join(f).is_file())
}

pub struct GpuLm {
    prefill: GpuSession,
    step: GpuSession,
    pub beams: usize,
    pub branches: usize,
    /// Cache positions: prefix + prompt + generated tokens must fit.
    pub tmax: usize,
    /// Prefill length: prefix + forced prompt must fit.
    pub npre: usize,
    cache: Option<(DynValue, DynValue)>,
}

fn cpu_memory() -> Result<MemoryInfo<'static>> {
    Ok(MemoryInfo::new(AllocationDevice::CPU, 0, AllocatorType::Device, MemoryType::Default)?)
}

/// Logits as `rows` × `card`, and the new cache.
fn finish(mut out: SessionOutputs<'_>) -> Result<(Vec<f32>, usize, (DynValue, DynValue))> {
    let (shape, logits): (&ort::value::Shape, &[f32]) = out
        .get("logits")
        .ok_or_else(|| anyhow!("model has no 'logits' output"))?
        .try_extract_tensor::<f32>()?;
    let card: usize = shape.get(1).map_or(0, |c| *c as usize);
    let logits: Vec<f32> = logits.to_vec();
    let k: DynValue = out.remove("present_k").context("model has no 'present_k' output")?;
    let v: DynValue = out.remove("present_v").context("model has no 'present_v' output")?;
    Ok((logits, card, (k, v)))
}

impl GpuLm {
    /// Sessions for `beams` beams and `branches` CFG branches (1 or 2); compiles on first use.
    pub fn new(dir: &Path, beams: usize, branches: usize, stage: &dyn Fn(&str)) -> Result<Self> {
        let rows: usize = beams * branches;
        let prefill: GpuSession = compute::gpu_only_session(&dir.join(PREFILL), &[("b", branches), ("r", rows)], stage)?;
        let step: GpuSession = compute::gpu_only_session(&dir.join(STEP), &[("r", rows)], stage)?;
        let prop = |name: &str| -> Result<usize> {
            prefill
                .session
                .metadata()?
                .custom(name)
                .and_then(|v| v.parse().ok())
                .with_context(|| format!("{PREFILL} has no '{name}' property; export the model again"))
        };
        let (tmax, npre): (usize, usize) = (prop("tmax")?, prop("npre")?);
        anyhow::ensure!(npre == NPRE, "{PREFILL} was exported with a prefill length of {npre}, expected {NPRE}; export the model again");
        Ok(Self { prefill, step, beams, branches, tmax, npre, cache: None })
    }

    pub fn backend(&self) -> &str {
        &self.step.backend
    }

    pub fn rows(&self) -> usize {
        self.beams * self.branches
    }

    /// Prefix + prompt for each branch (`embeds[b]` is that branch's prefix, P × `dim`, the same P
    /// for all); every cache row starts from its branch. Returns `branches` × card logits.
    pub fn prefill(&mut self, embeds: &[&[f32]], dim: usize, prompt: &[i64]) -> Result<(Vec<f32>, usize)> {
        anyhow::ensure!(embeds.len() == self.branches, "expected {} prefixes", self.branches);
        let (b, n): (usize, usize) = (self.branches, self.npre);
        let p: usize = embeds[0].len() / dim;
        anyhow::ensure!(p + prompt.len() <= n, "prefix and prompt ({} positions) exceed the GPU prefill length {n}", p + prompt.len());
        let mut tokens: Vec<i64> = vec![0; b * n];
        let mut emb: Vec<f32> = vec![0.0; b * n * dim];
        for (r, e) in embeds.iter().enumerate() {
            anyhow::ensure!(e.len() == p * dim, "prefixes differ in length");
            tokens[r * n + p..r * n + p + prompt.len()].copy_from_slice(prompt);
            emb[r * n * dim..(r * n + p) * dim].copy_from_slice(e);
        }
        let expand: Vec<i64> = (0..self.rows()).map(|i| (i / self.beams) as i64).collect();
        let last: i64 = (p + prompt.len() - 1) as i64;
        let mut io: IoBinding = self.prefill.session.create_binding()?;
        io.bind_input("tokens", &Tensor::from_array(([b, n], tokens))?)?;
        io.bind_input("embeds", &Tensor::from_array(([b, n, dim], emb))?)?;
        io.bind_input("n_embed", &Tensor::from_array(([1usize], vec![p as i64]))?)?;
        io.bind_input("last", &Tensor::from_array(([1usize], vec![last]))?)?;
        io.bind_input("expand", &Tensor::from_array(([expand.len()], expand))?)?;
        io.bind_output_to_device("logits", &cpu_memory()?)?;
        let device: MemoryInfo<'static> = self.prefill.device_memory()?;
        io.bind_output_to_device("present_k", &device)?;
        io.bind_output_to_device("present_v", &device)?;
        let t: std::time::Instant = std::time::Instant::now();
        let (logits, card, cache) = finish(self.prefill.session.run_binding(&io)?)?;
        timing("prefill", t);
        self.cache = Some(cache);
        Ok((logits, card))
    }

    /// One token per cache row: row r continues row `src[r]` and writes at `pos`. Returns
    /// `rows` × card logits.
    pub fn step(&mut self, tokens: &[i64], src: &[i64], pos: usize) -> Result<(Vec<f32>, usize)> {
        let rows: usize = self.rows();
        anyhow::ensure!(tokens.len() == rows && src.len() == rows, "expected {rows} rows");
        anyhow::ensure!(pos < self.tmax, "the chunk is longer than the GPU cache ({} positions)", self.tmax);
        let (k, v): (DynValue, DynValue) = self.cache.take().context("GPU decoder step before prefill")?;
        let mut io: IoBinding = self.step.session.create_binding()?;
        io.bind_input("tokens", &Tensor::from_array(([rows, 1usize], tokens.to_vec()))?)?;
        io.bind_input("src", &Tensor::from_array(([rows], src.to_vec()))?)?;
        io.bind_input("pos", &Tensor::from_array(([1usize], vec![pos as i64]))?)?;
        io.bind_input("past_k", &k)?;
        io.bind_input("past_v", &v)?;
        io.bind_output_to_device("logits", &cpu_memory()?)?;
        let device: MemoryInfo<'static> = self.step.device_memory()?;
        io.bind_output_to_device("present_k", &device)?;
        io.bind_output_to_device("present_v", &device)?;
        let t: std::time::Instant = std::time::Instant::now();
        let (logits, card, cache) = finish(self.step.session.run_binding(&io)?)?;
        timing("step", t);
        self.cache = Some(cache);
        Ok((logits, card))
    }
}

/// SMEGGINGTRACK_GPU_TIMING: time of each decoder call on stderr.
fn timing(what: &str, since: std::time::Instant) {
    if std::env::var_os("SMEGGINGTRACK_GPU_TIMING").is_some() {
        eprintln!("gpu {what}: {:.1} ms", since.elapsed().as_secs_f64() * 1000.0);
    }
}
