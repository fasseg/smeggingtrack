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

    /// ONNX Runtime's name for the backend's device memory (MIGraphX uses HIP memory; bindings
    /// match it by device, and ONNX Runtime 1.32 only accepts the standard names here).
    #[allow(unreachable_code)]
    fn device_memory(self) -> &'static str {
        #[cfg(feature = "system-ort")]
        return match self {
            Backend::MiGraphX => "Hip",
            Backend::Cuda => "Cuda",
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

/// Where the backend keeps compiled models for `model` (one directory per model file, version
/// and input shapes, `variant`); MIGraphX compiling HT-Demucs takes minutes. ONNX Runtime names
/// the files inside.
#[allow(dead_code)]
fn compiled_cache(model: &Path, backend: &str, variant: &str) -> Result<PathBuf> {
    let meta: std::fs::Metadata = std::fs::metadata(model)?;
    let stem: String = model.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
    // Weights may live in a shared external file that is replaced with the model: the model
    // file's modification time stands in for them.
    let modified: u64 = meta.modified().ok().and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok()).map_or(0, |d| d.as_secs());
    let name: String = if variant.is_empty() { format!("{stem}-{}-{modified}", meta.len()) } else { format!("{stem}-{variant}-{}-{modified}", meta.len()) };
    let dir: PathBuf = dirs::cache_dir().context("no cache dir")?.join("smeggingtrack").join(backend.to_lowercase()).join(name);
    std::fs::create_dir_all(&dir)?;
    Ok(dir)
}

/// MIGraphX with string options: ONNX Runtime 1.32 caches compiled models in a directory
/// (`migraphx_model_cache_dir`), which ort's typed MIGraphX options can't set.
#[cfg(feature = "system-ort")]
fn append_migraphx(builder: &mut ort::session::builder::SessionBuilder, cache_dir: &Path) -> Result<()> {
    use ort::AsPointer;
    use std::ffi::{c_char, CString};
    let options: [(CString, CString); 2] = [
        (CString::new("device_id")?, CString::new("0")?),
        (CString::new("migraphx_model_cache_dir")?, CString::new(cache_dir.to_string_lossy().into_owned())?),
    ];
    let keys: Vec<*const c_char> = options.iter().map(|(k, _)| k.as_ptr()).collect();
    let values: Vec<*const c_char> = options.iter().map(|(_, v)| v.as_ptr()).collect();
    let name: CString = CString::new("MIGraphX")?;
    // SAFETY: the builder's options pointer is live; names and values outlive the call, which copies them.
    let status = unsafe { (ort::api().SessionOptionsAppendExecutionProvider)(builder.ptr_mut(), name.as_ptr(), keys.as_ptr(), values.as_ptr(), keys.len()) };
    // SAFETY: the status comes straight from the ONNX Runtime API.
    unsafe { ort::Error::result_from_status(status) }?;
    Ok(())
}

/// A session placed entirely on a GPU, with where its device memory lives.
pub struct GpuSession {
    pub session: Session,
    /// e.g. "GPU (MIGraphX)".
    pub backend: String,
    device: &'static str,
}

impl GpuSession {
    /// Memory on the session's GPU, for outputs that stay there between runs.
    pub fn device_memory(&self) -> Result<ort::memory::MemoryInfo<'static>> {
        use ort::memory::{AllocationDevice, AllocatorType, MemoryInfo, MemoryType};
        Ok(MemoryInfo::new(AllocationDevice::new(self.device), 0, AllocatorType::Device, MemoryType::Default)?)
    }
}

/// A session for `model` on the first GPU backend that takes the whole graph, or an error
/// (nothing falls back to the CPU here). `dims` fixes the graph's symbolic dimensions, so its
/// shapes are static: shape computations fold away and graph compilers specialise once.
/// Honours Settings → Processing (CPU only: error).
pub fn gpu_only_session(model: &Path, dims: &[(&str, usize)], stage: &dyn Fn(&str)) -> Result<GpuSession> {
    anyhow::ensure!(preference() != Device::Cpu, "Settings → Processing is set to CPU only");
    engine::environment()?;
    let mut notes: Vec<String> = Vec::new();
    for b in Backend::all().iter().copied().filter(|b| b.available()) {
        match gpu_session_variant(b, model, dims, true, stage) {
            Ok(session) => return Ok(GpuSession { session, backend: format!("GPU ({})", b.name()), device: b.device_memory() }),
            Err(e) => notes.push(format!("{}: {}", b.name(), short(&e))),
        }
    }
    anyhow::ensure!(!notes.is_empty(), "{}", gpu_hint());
    anyhow::bail!("no GPU backend worked:\n{}", notes.join("\n"))
}

fn gpu_session(b: Backend, model: &Path, stage: &dyn Fn(&str)) -> Result<Session> {
    gpu_session_variant(b, model, &[], false, stage)
}

/// Serialises changes of the working directory (see `in_model_dir`).
static CWD: Mutex<()> = Mutex::new(());

/// Run `f` with the working directory set to `model`'s directory, then restore it. MIGraphX
/// reads a model's external weight files relative to the working directory (ONNX Runtime doesn't
/// pass it the model's directory), and it parses the model while the session is created.
#[allow(dead_code)]
fn in_model_dir<T>(model: &Path, f: impl FnOnce() -> Result<T>) -> Result<T> {
    let Some(dir) = model.parent().filter(|d| !d.as_os_str().is_empty()) else { return f() };
    let _guard = CWD.lock().unwrap_or_else(|e| e.into_inner());
    let before: PathBuf = std::env::current_dir()?;
    std::env::set_current_dir(dir).with_context(|| format!("entering {}", dir.display()))?;
    let out: Result<T> = f();
    std::env::set_current_dir(&before).with_context(|| format!("returning to {}", before.display()))?;
    out
}

/// `dims`: symbolic dimensions fixed to these sizes (also part of the compiled-model cache key).
/// `whole`: every node on the GPU, or fail (no silent per-node CPU fallback).
#[allow(unused_variables, unreachable_code)]
fn gpu_session_variant(b: Backend, model: &Path, dims: &[(&str, usize)], whole: bool, stage: &dyn Fn(&str)) -> Result<Session> {
    #[cfg(feature = "system-ort")]
    {
        let variant: String = dims.iter().map(|(n, v)| format!("{n}{v}")).collect::<Vec<String>>().join("-");
        let commit = |cache_dir: Option<&Path>| -> Result<Session> {
            let mut builder: ort::session::builder::SessionBuilder = cpu_builder()?;
            for (name, size) in dims {
                builder = builder.with_dimension_override(*name, *size as i64).map_err(ort::Error::<()>::from)?;
            }
            // SMEGGINGTRACK_GPU_CPU_NODES: let single nodes run on the CPU (diagnostics).
            if whole && std::env::var_os("SMEGGINGTRACK_GPU_CPU_NODES").is_none() {
                builder = builder.with_disable_cpu_fallback().map_err(ort::Error::<()>::from)?;
            }
            // Diagnostics: ONNX Runtime's own log (node placement, compiler messages) on stderr.
            if std::env::var_os("SMEGGINGTRACK_ORT_LOG").is_some() {
                builder = builder
                    .with_logger(std::sync::Arc::new(|level: ort::logging::LogLevel, _: &str, _: &str, at: &str, message: &str| {
                        eprintln!("[ort {level:?}] {at}: {message}");
                    }))
                    .map_err(ort::Error::<()>::from)?
                    .with_log_level(ort::logging::LogLevel::Verbose)
                    .map_err(ort::Error::<()>::from)?;
            }
            match (b, cache_dir) {
                (Backend::MiGraphX, Some(dir)) => append_migraphx(&mut builder, dir)?,
                _ => builder = builder.with_execution_providers([ort::ep::CUDA::default().build().error_on_failure()]).map_err(ort::Error::<()>::from)?,
            }
            let model: PathBuf = std::path::absolute(model)?;
            in_model_dir(&model, || Ok(builder.commit_from_file(&model)?))
        };
        return match b {
            Backend::MiGraphX => {
                let cache: PathBuf = compiled_cache(model, "migraphx", &variant)?;
                let cached: bool = std::fs::read_dir(&cache).is_ok_and(|mut d| d.next().is_some());
                if cached {
                    stage("Loading the model compiled for your GPU");
                    match commit(Some(&cache)) {
                        Ok(s) => return Ok(s),
                        // Stale after a ROCm update: compile again.
                        Err(e) => {
                            eprintln!("compiled model in {} unusable ({e:#}), recompiling", cache.display());
                            let _ = std::fs::remove_dir_all(&cache);
                            std::fs::create_dir_all(&cache)?;
                        }
                    }
                }
                stage("Compiling the model for your GPU (first run only, can take a few minutes)");
                commit(Some(&cache))
            }
            Backend::Cuda => commit(None),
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
