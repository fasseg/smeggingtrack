//! HT-Demucs 6-stem ONNX model: locate/download and run.

use crate::separate::{N_STEMS, SEGMENT};
use anyhow::{anyhow, Context, Result};
use ort::environment::Environment;
use ort::session::Session;
use ort::value::TensorRef;
use sha2::{Digest, Sha256};
use std::fmt::Write as _;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

const MODEL_FILE: &str = "htdemucs_6s.onnx";
const MODEL_URL: &str = "https://huggingface.co/StemSplitio/htdemucs-6s-onnx/resolve/main/htdemucs_6s.onnx";
const MODEL_SHA256: &str = "48f8e84945579f8ab340e083339e9221e03785dbe733a52c388200b6d3ca779a";
/// Packaged model dir; Flatpak builds set SMEGGINGTRACK_DATADIR=/app/share.
const DATA_DIR: &str = match option_env!("SMEGGINGTRACK_DATADIR") {
    Some(d) => d,
    None => "/usr/share",
};

fn user_model_path() -> Result<PathBuf> {
    Ok(dirs::data_dir().context("no data dir")?.join("smeggingtrack").join(MODEL_FILE))
}

/// Returns a usable model path, downloading it on first run.
pub fn ensure_model(progress: &dyn Fn(f32), cancelled: &dyn Fn() -> bool) -> Result<PathBuf> {
    if let Some(p) = std::env::var_os("SMEGGINGTRACK_MODEL").map(PathBuf::from) {
        return Ok(p);
    }
    let system: PathBuf = Path::new(DATA_DIR).join("smeggingtrack").join(MODEL_FILE);
    if system.is_file() {
        return Ok(system);
    }
    let dest: PathBuf = user_model_path()?;
    if dest.is_file() {
        return Ok(dest);
    }
    std::fs::create_dir_all(dest.parent().context("bad model path")?)?;
    download_verified(MODEL_URL, MODEL_SHA256, &dest, progress, cancelled)?;
    Ok(dest)
}

/// Download `url` to `dest` via a `.part` file, checking its SHA256.
pub fn download_verified(url: &str, sha256: &str, dest: &Path, progress: &dyn Fn(f32), cancelled: &dyn Fn() -> bool) -> Result<()> {
    let mut name: std::ffi::OsString = dest.file_name().context("bad download path")?.to_owned();
    name.push(".part");
    let part: PathBuf = dest.with_file_name(name);
    download(url, sha256, &part, progress, cancelled).inspect_err(|_| {
        let _ = std::fs::remove_file(&part);
    })?;
    std::fs::rename(&part, dest)?;
    Ok(())
}

fn download(url: &str, sha256: &str, dest: &Path, progress: &dyn Fn(f32), cancelled: &dyn Fn() -> bool) -> Result<()> {
    let mut resp = ureq::get(url).header("Accept-Encoding", "identity").call().with_context(|| format!("download {url}"))?;
    let total: Option<u64> = resp.body().content_length();
    let mut reader = resp.body_mut().as_reader();
    let mut file: std::io::BufWriter<std::fs::File> = std::io::BufWriter::new(std::fs::File::create(dest)?);
    let mut hasher: Sha256 = Sha256::new();
    let mut buf: Vec<u8> = vec![0u8; 256 * 1024];
    let mut done: u64 = 0;
    loop {
        anyhow::ensure!(!cancelled(), "cancelled");
        let n: usize = reader.read(&mut buf)?;
        if n == 0 {
            break;
        }
        file.write_all(&buf[..n])?;
        hasher.update(&buf[..n]);
        done += n as u64;
        if let Some(t) = total {
            progress(done as f32 / t as f32);
        }
    }
    file.flush()?;
    let hex: String = hasher.finalize().iter().fold(String::with_capacity(64), |mut s, b| {
        let _ = write!(s, "{b:02x}");
        s
    });
    anyhow::ensure!(hex == sha256, "checksum mismatch for {url} ({hex})");
    Ok(())
}

pub fn environment() -> Result<Environment> {
    static ENV: OnceLock<Environment> = OnceLock::new();
    if let Some(e) = ENV.get() {
        return Ok(e.clone());
    }
    let env: Environment = builder()?.with_name("smeggingtrack").build()?;
    Ok(ENV.get_or_init(|| env).clone())
}

/// The bundled runtime is linked in.
#[cfg(not(feature = "system-ort"))]
fn builder() -> Result<ort::environment::EnvironmentBuilder> {
    Ok(ort::init())
}

/// The system runtime: `ORT_DYLIB_PATH`, else the versioned soname, else the plain one.
#[cfg(feature = "system-ort")]
fn builder() -> Result<ort::environment::EnvironmentBuilder> {
    let candidates: Vec<String> = match std::env::var("ORT_DYLIB_PATH") {
        Ok(p) if !p.is_empty() => vec![p],
        _ => vec!["libonnxruntime.so.1".into(), "libonnxruntime.so".into()],
    };
    let mut errors: Vec<String> = Vec::new();
    for c in &candidates {
        match ort::init_from(c) {
            Ok(b) => return Ok(b),
            Err(e) => errors.push(format!("{c}: {e}")),
        }
    }
    anyhow::bail!(
        "ONNX Runtime not found. Install onnxruntime-rocm (AMD GPU), onnxruntime-cuda (NVIDIA GPU) or onnxruntime-cpu, or set ORT_DYLIB_PATH.\n{}",
        errors.join("\n")
    )
}

pub struct Separator {
    session: Session,
}

impl Separator {
    /// On the GPU when Settings → Processing allows it; `stage` reports slow steps.
    pub fn new(model: &Path, stage: &dyn Fn(&str)) -> Result<(Self, crate::compute::Placement)> {
        let (session, placement) = crate::compute::separation_session(model, stage).with_context(|| format!("loading model {}", model.display()))?;
        Ok((Self { session }, placement))
    }

    /// Planar [2*SEGMENT] chunk → planar [N_STEMS*2*SEGMENT] stems.
    pub fn infer(&mut self, chunk: &[f32]) -> Result<Vec<f32>> {
        let input: TensorRef<'_, f32> = TensorRef::from_array_view(([1usize, 2, SEGMENT], chunk))?;
        let outputs = self.session.run(ort::inputs!["mix" => input])?;
        let stems = outputs.get("stems").ok_or_else(|| anyhow!("model has no 'stems' output"))?;
        let (_shape, data): (&ort::value::Shape, &[f32]) = stems.try_extract_tensor::<f32>()?;
        anyhow::ensure!(data.len() == N_STEMS * 2 * SEGMENT, "unexpected output size {}", data.len());
        Ok(data.to_vec())
    }
}
