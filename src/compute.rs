//! Where models run: the CPU, or a GPU through ONNX Runtime's execution providers.
//!
//! GPU backends need the `system-ort` build, which loads the system's libonnxruntime at run time
//! (Arch: onnxruntime-rocm uses MIGraphX on AMD, onnxruntime-cuda uses CUDA on NVIDIA). The
//! default build links a CPU-only runtime.

#[cfg(all(feature = "system-ort", feature = "bundled-ort"))]
compile_error!("pick one ONNX Runtime: build with `--no-default-features --features system-ort` for the system library");

use crate::engine;
use anyhow::{Context, Result};
use ort::session::builder::GraphOptimizationLevel;
use ort::session::Session;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::Mutex;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum Device {
    /// GPU if one works, else the CPU.
    #[default]
    Auto,
    /// GPU or fail, to see why it doesn't work.
    Gpu,
    Cpu,
}

impl Device {
    pub const ALL: [Device; 3] = [Device::Auto, Device::Gpu, Device::Cpu];

    pub fn label(self) -> &'static str {
        match self {
            Device::Auto => "Auto (GPU if available)",
            Device::Gpu => "GPU only",
            Device::Cpu => "CPU only",
        }
    }

    fn from_env(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Some(Device::Auto),
            "gpu" => Some(Device::Gpu),
            "cpu" => Some(Device::Cpu),
            _ => None,
        }
    }
}

static PREFERENCE: AtomicU8 = AtomicU8::new(0);
static LAST: Mutex<Option<Placement>> = Mutex::new(None);
/// Set when a GPU backend was there but failed, until the UI has shown it.
static FALLBACK: Mutex<Option<String>> = Mutex::new(None);

/// The setting; `SMEGGINGTRACK_DEVICE=auto|gpu|cpu` overrides it.
pub fn preference() -> Device {
    if let Some(d) = std::env::var("SMEGGINGTRACK_DEVICE").ok().as_deref().and_then(Device::from_env) {
        return d;
    }
    match PREFERENCE.load(Ordering::Relaxed) {
        1 => Device::Gpu,
        2 => Device::Cpu,
        _ => Device::Auto,
    }
}

pub fn set_preference(d: Device) {
    PREFERENCE.store(
        match d {
            Device::Auto => 0,
            Device::Gpu => 1,
            Device::Cpu => 2,
        },
        Ordering::Relaxed,
    );
}

/// Where a session ended up.
#[derive(Clone, Debug, PartialEq)]
pub struct Placement {
    /// e.g. "GPU (MIGraphX)" or "CPU".
    pub backend: String,
    pub gpu: bool,
    /// Why a GPU wasn't used, if one was wanted.
    pub note: Option<String>,
}

/// Why the last separation fell back to the CPU although a GPU backend exists; reported once.
pub fn take_fallback() -> Option<String> {
    FALLBACK.lock().unwrap().take()
}

/// ONNX Runtime errors end in a native stack trace; keep the message.
fn short(e: &anyhow::Error) -> String {
    let s: String = format!("{e:#}");
    s.split("\nStacktrace:").next().unwrap_or(&s).trim().to_owned()
}

/// Placement of the last stem separation, for the settings dialog.
pub fn last_separation() -> Option<Placement> {
    LAST.lock().unwrap().clone()
}

/// GPU backends this build can try, in order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Backend {
    #[cfg(feature = "system-ort")]
    MiGraphX,
    #[cfg(feature = "system-ort")]
    Cuda,
}

impl Backend {
    fn all() -> &'static [Backend] {
        #[cfg(feature = "system-ort")]
        {
            &[Backend::MiGraphX, Backend::Cuda]
        }
        #[cfg(not(feature = "system-ort"))]
        {
            &[]
        }
    }

    #[allow(unreachable_code, unused_variables)]
    fn name(self) -> &'static str {
        #[cfg(feature = "system-ort")]
        return match self {
            Backend::MiGraphX => "MIGraphX",
            Backend::Cuda => "CUDA",
        };
        unreachable!()
    }

    /// Compiled into the loaded ONNX Runtime (says nothing about a usable GPU).
    #[allow(unreachable_code)]
    fn available(self) -> bool {
        #[cfg(feature = "system-ort")]
        {
            use ort::ep::ExecutionProvider;
            return match self {
                Backend::MiGraphX => ort::ep::MIGraphX::is_available().unwrap_or(false),
                Backend::Cuda => ort::ep::CUDA::is_available().unwrap_or(false),
            };
        }
        false
    }
}

/// Runtime version and GPU backends, for `--compute-info` and the settings dialog.
pub fn runtime_info() -> Result<RuntimeInfo> {
    engine::environment()?;
    let backends: Vec<&'static str> = Backend::all().iter().filter(|b| b.available()).map(|b| b.name()).collect();
    Ok(RuntimeInfo { build: ort::info().to_owned(), system: cfg!(feature = "system-ort"), backends })
}

#[derive(Clone, Debug, PartialEq)]
pub struct RuntimeInfo {
    pub build: String,
    /// Loaded from the system rather than linked in.
    pub system: bool,
    pub backends: Vec<&'static str>,
}

impl RuntimeInfo {
    /// One line for the UI.
    pub fn summary(&self) -> String {
        let origin: &str = if self.system { "system library" } else { "built in" };
        match self.backends.as_slice() {
            [] => format!("ONNX Runtime ({origin}), CPU only"),
            b => format!("ONNX Runtime ({origin}) with {}", b.join(", ")),
        }
    }
}

/// What a missing GPU backend needs, for the UI.
pub fn gpu_hint() -> &'static str {
    if cfg!(feature = "system-ort") {
        "No GPU backend in the installed ONNX Runtime. Install onnxruntime-rocm (AMD) or onnxruntime-cuda (NVIDIA) instead of onnxruntime-cpu."
    } else {
        "This build runs on the CPU only. The Arch package can use the GPU: build it with `--no-default-features --features system-ort` and install onnxruntime-rocm (AMD) or onnxruntime-cuda (NVIDIA)."
    }
}

fn cpu_builder() -> Result<ort::session::builder::SessionBuilder> {
    let threads: usize = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4);
    Ok(Session::builder(&engine::environment()?)?
        .with_optimization_level(GraphOptimizationLevel::All)
        .map_err(ort::Error::<()>::from)?
        .with_intra_threads(threads)
        .map_err(ort::Error::<()>::from)?)
}

/// A CPU-only session (models with input shapes that change every call, which GPU compilers
/// such as MIGraphX would recompile each time).
pub fn cpu_session(model: &Path) -> Result<Session> {
    cpu_builder()?.commit_from_file(model).with_context(|| format!("loading model {}", model.display()))
}

/// A session on the preferred device. `stage` reports slow steps (GPU compilation).
pub fn separation_session(model: &Path, stage: &dyn Fn(&str)) -> Result<(Session, Placement)> {
    let pref: Device = preference();
    let mut notes: Vec<String> = Vec::new();
    if pref != Device::Cpu {
        engine::environment()?;
        let usable: Vec<Backend> = Backend::all().iter().copied().filter(|b| b.available()).collect();
        // No backend at all is shown with the runtime in Settings; notes are for failures.
        let tried: bool = !usable.is_empty();
        for b in usable {
            match gpu_session(b, model, stage) {
                Ok(s) => {
                    let p: Placement = Placement { backend: format!("GPU ({})", b.name()), gpu: true, note: None };
                    *LAST.lock().unwrap() = Some(p.clone());
                    return Ok((s, p));
                }
                Err(e) => notes.push(format!("{}: {}", b.name(), short(&e))),
            }
        }
        anyhow::ensure!(pref != Device::Gpu, "no GPU backend worked (Settings → Processing is set to GPU only):\n{}", notes.join("\n"));
        if tried {
            *FALLBACK.lock().unwrap() = Some(notes.join("\n"));
        }
    }
    let s: Session = cpu_session(model)?;
    let p: Placement = Placement { backend: "CPU".into(), gpu: false, note: (!notes.is_empty()).then(|| notes.join("\n")) };
    *LAST.lock().unwrap() = Some(p.clone());
    Ok((s, p))
}

/// Compiled models are cached per model file; MIGraphX compiling HT-Demucs takes minutes.
#[allow(dead_code)]
fn compiled_cache(model: &Path, backend: &str) -> Result<PathBuf> {
    let meta: std::fs::Metadata = std::fs::metadata(model)?;
    let stem: String = model.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
    let dir: PathBuf = dirs::cache_dir().context("no cache dir")?.join("smeggingtrack").join(backend.to_lowercase());
    std::fs::create_dir_all(&dir)?;
    Ok(dir.join(format!("{stem}-{}.mxr", meta.len())))
}

#[allow(unused_variables, unreachable_code)]
fn gpu_session(b: Backend, model: &Path, stage: &dyn Fn(&str)) -> Result<Session> {
    #[cfg(feature = "system-ort")]
    {
        let commit = |ep: ort::ep::ExecutionProviderDispatch| -> Result<Session> {
            Ok(cpu_builder()?
                .with_execution_providers([ep.error_on_failure()])
                .map_err(ort::Error::<()>::from)?
                .commit_from_file(model)?)
        };
        return match b {
            Backend::MiGraphX => {
                let cache: PathBuf = compiled_cache(model, "migraphx")?;
                let path: String = cache.to_string_lossy().into_owned();
                if cache.is_file() {
                    stage("Loading the model compiled for your GPU");
                    match commit(ort::ep::MIGraphX::default().with_load_model(&path).build()) {
                        Ok(s) => return Ok(s),
                        // Stale after a ROCm update: compile again.
                        Err(e) => {
                            eprintln!("compiled model {} unusable ({e:#}), recompiling", cache.display());
                            let _ = std::fs::remove_file(&cache);
                        }
                    }
                }
                stage("Compiling the model for your GPU (first run only, can take a few minutes)");
                commit(ort::ep::MIGraphX::default().with_save_model(&path).build())
            }
            Backend::Cuda => commit(ort::ep::CUDA::default().build()),
        };
    }
    anyhow::bail!("no GPU backends in this build")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn env_names_and_summary() {
        assert_eq!(Device::from_env(" GPU "), Some(Device::Gpu));
        assert_eq!(Device::from_env("vulkan"), None);
        let i: RuntimeInfo = RuntimeInfo { build: "ORT Build Info: git-branch=rel-1.32.0, build type=Release".into(), system: true, backends: vec!["MIGraphX"] };
        assert_eq!(i.summary(), "ONNX Runtime (system library) with MIGraphX");
    }

    /// The default build falls back to the CPU and says why.
    #[cfg(not(feature = "system-ort"))]
    #[test]
    fn bundled_build_reports_cpu_only() {
        let info: RuntimeInfo = runtime_info().unwrap();
        assert!(info.backends.is_empty() && !info.system);
        assert!(info.summary().contains("CPU only"));
    }
}
