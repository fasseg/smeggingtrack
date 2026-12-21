//! Background job: model → decode → separate → cache.

use crate::mixer::StemSet;
use crate::{decode, engine, separate, store};
use anyhow::Result;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

#[derive(Default)]
pub struct Status {
    pub stage: String,
    pub progress: f32,
    /// Stems plus the per-song cache directory.
    pub result: Option<Result<(StemSet, PathBuf)>>,
}

pub struct Job {
    pub status: Arc<Mutex<Status>>,
    pub cancel: Arc<AtomicBool>,
    pub input: PathBuf,
}

impl Job {
    pub fn spawn(input: PathBuf, ctx: eframe::egui::Context) -> Self {
        let status: Arc<Mutex<Status>> = Arc::new(Mutex::new(Status::default()));
        let cancel: Arc<AtomicBool> = Arc::new(AtomicBool::new(false));
        let (st, cn, path) = (status.clone(), cancel.clone(), input.clone());
        std::thread::spawn(move || {
            let set_stage = |stage: &str, p: f32| {
                let mut s = st.lock().unwrap();
                s.stage = stage.to_owned();
                s.progress = p;
                ctx.request_repaint();
            };
            let res: Result<(StemSet, PathBuf)> = run(&path, &set_stage, &cn);
            st.lock().unwrap().result = Some(res);
            ctx.request_repaint();
        });
        Self { status, cancel, input }
    }
}

pub fn run(path: &Path, set_stage: &dyn Fn(&str, f32), cancel: &AtomicBool) -> Result<(StemSet, PathBuf)> {
    set_stage("Hashing input", 0.0);
    let hash: String = store::hash_file(path)?;
    let cache: PathBuf = store::cache_dir(&hash)?;
    set_stage("Checking stem cache", 0.0);
    if let Some(set) = store::load_stems(&cache)? {
        return Ok((set, cache));
    }

    let model: PathBuf = engine::ensure_model(&|p: f32| set_stage("Downloading model (first run only)", p), &|| {
        cancel.load(Ordering::Relaxed)
    })?;

    set_stage("Decoding audio", 0.0);
    let mix: [Vec<f32>; 2] = decode::load_stereo_44k(path)?;
    anyhow::ensure!(!mix[0].is_empty(), "file contains no audio");

    set_stage("Loading model", 0.0);
    let (mut sep, placement) = engine::Separator::new(&model, &|s: &str| set_stage(s, 0.0))?;
    let label: String = format!("Separating stems on the {}", placement.backend);
    set_stage(&label, 0.0);
    let set: StemSet = separate::separate(
        &mix,
        |chunk: &[f32]| sep.infer(chunk),
        |p: f32| set_stage(&label, p),
        || cancel.load(Ordering::Relaxed),
    )?;

    set_stage("Caching stems", 1.0);
    store::save_stems(&cache, &set)?;
    Ok((set, cache))
}

/// Headless separation; writes the six stem WAVs to `out`.
pub fn run_cli(input: &Path, out: &Path) -> Result<()> {
    let last: Mutex<String> = Mutex::new(String::new());
    let report = |stage: &str, p: f32| {
        let line: String = format!("{stage}: {:.0}%", p * 100.0);
        let mut l = last.lock().unwrap();
        if *l != line {
            eprintln!("{line}");
            *l = line;
        }
    };
    let never: AtomicBool = AtomicBool::new(false);
    let started: std::time::Instant = std::time::Instant::now();
    let (set, _): (StemSet, PathBuf) = run(input, &report, &never)?;
    store::save_stems(out, &set)?;
    eprintln!("done in {:.1}s ({:.1}s of audio) -> {}", started.elapsed().as_secs_f32(), set.duration_secs(), out.display());
    Ok(())
}
