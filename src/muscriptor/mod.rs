//! MuScriptor (Mirelo × Kyutai) multi-instrument transcription: optional model download.
//!
//! The ONNX conversion (`fpp-ableton/muscriptor-onnx`) is CC BY-NC 4.0 plus upstream conditions of
//! use, so it is never bundled: the user downloads it after accepting the terms. Ported logic follows
//! the MIT-licensed upstream code (github.com/muscriptor/muscriptor).

pub mod events;
pub mod gpu;
pub mod model;

use crate::engine;
use anyhow::{Context, Result};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

/// Pinned commit of the ONNX repo; files are SHA256-verified.
const REPO: &str = "https://huggingface.co/fpp-ableton/muscriptor-onnx/resolve/bedfc1d1bdca5fa55219ba68f04a5bca296c2a37";
pub const LICENSE_URL: &str = "https://huggingface.co/fpp-ableton/muscriptor-onnx/blob/main/NOTICE.md";
pub const CONDITIONS: &str = "MuScriptor weights are licensed CC BY-NC 4.0 (non-commercial use only) with extra \
conditions of use: you may only transcribe music you hold all necessary rights to, the model and its output come \
without any warranty, and you indemnify Mirelo and Kyutai against claims from non-compliant use.";
pub const CREDIT: &str = "MuScriptor by Mirelo and Kyutai (with IRCAM), arXiv:2607.08168. ONNX/INT8 conversion by fpp-ableton.";

struct ModelFile {
    name: &'static str,
    bytes: u64,
    sha256: &'static str,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum Size {
    #[default]
    Small,
    Medium,
    /// Not hosted as ONNX: exported locally with `tools/muscriptor-export.sh`.
    Large,
}

impl Size {
    pub const ALL: [Size; 3] = [Size::Small, Size::Medium, Size::Large];

    pub fn label(self) -> &'static str {
        match self {
            Size::Small => "Small (126 MB, faster)",
            Size::Medium => "Medium (325 MB, more accurate)",
            Size::Large => "Large (1.4 GB, slowest, most accurate; convert yourself)",
        }
    }

    /// Stable id for file names.
    pub fn key(self) -> &'static str {
        self.dir_name()
    }

    pub fn from_key(k: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|s| s.key() == k)
    }

    fn dir_name(self) -> &'static str {
        match self {
            Size::Small => "small",
            Size::Medium => "medium",
            Size::Large => "large",
        }
    }

    /// Small and medium are downloaded from a pinned ONNX conversion; large is not hosted.
    pub fn downloadable(self) -> bool {
        !self.files().is_empty()
    }

    fn files(self) -> &'static [ModelFile] {
        match self {
            Size::Small => &[
                ModelFile { name: "cond.onnx", bytes: 23_565_559, sha256: "566d51d0460bb521af32891f75a7a052e4c21d2b3ee2540b851873de3b4fcd3b" },
                ModelFile { name: "lm-int8.onnx", bytes: 108_492_863, sha256: "a81e10580de32d45f88fc280c36107e507c89164aee6d1e87b7e74d43e880926" },
            ],
            Size::Medium => &[
                ModelFile { name: "cond.onnx", bytes: 25_121_019, sha256: "27a26d8339ab971558f2402d303a1c9533a310678d34834f9aefe13fb6484c3f" },
                ModelFile { name: "lm-int8.onnx", bytes: 315_231_060, sha256: "514409bb224d02850b8ce4f14336c58a8c6dc38470417ec7fb29c80951c1c104" },
            ],
            Size::Large => &[],
        }
    }

    /// Model directory; SMEGGINGTRACK_MUSCRIPTOR_DIR overrides the base.
    pub fn dir(self) -> Result<PathBuf> {
        let base: PathBuf = match std::env::var_os("SMEGGINGTRACK_MUSCRIPTOR_DIR") {
            Some(d) => PathBuf::from(d),
            None => dirs::data_dir().context("no data dir")?.join("smeggingtrack").join("muscriptor"),
        };
        Ok(base.join(self.dir_name()))
    }

    /// Exported locally by `tools/muscriptor-export.sh` (marker file next to the model).
    pub fn exported(self) -> bool {
        self.dir().is_ok_and(|d| d.join("exported").is_file())
    }

    /// Both files present with the expected size (checksums are verified at download).
    /// Local exports have no pinned size: present and non-empty is enough.
    pub fn installed(self) -> bool {
        let Ok((cond, lm)) = self.paths() else { return false };
        let present = || [&cond, &lm].iter().all(|p| std::fs::metadata(p).is_ok_and(|m| m.is_file() && m.len() > 0));
        match self.files() {
            [] => present(),
            _ if self.exported() => present(),
            files => {
                let dir: &Path = cond.parent().unwrap_or(Path::new("."));
                files.iter().all(|f| std::fs::metadata(dir.join(f.name)).is_ok_and(|m| m.len() == f.bytes))
            }
        }
    }

    pub fn download(self, progress: &dyn Fn(f32), cancelled: &dyn Fn() -> bool) -> Result<()> {
        anyhow::ensure!(
            self.downloadable(),
            "the large MuScriptor model is not hosted as ONNX; export it with tools/muscriptor-export.sh large, which puts cond.onnx and lm-int8.onnx in {}",
            self.dir()?.display()
        );
        let dir: PathBuf = self.dir()?;
        std::fs::create_dir_all(&dir)?;
        // Downloaded files replace a local export.
        let _ = std::fs::remove_file(dir.join("exported"));
        let files: &[ModelFile] = self.files();
        let total: f32 = files.iter().map(|f| f.bytes as f32).sum();
        let mut done: f32 = 0.0;
        for f in files {
            let dest: PathBuf = dir.join(f.name);
            if !std::fs::metadata(&dest).is_ok_and(|m| m.len() == f.bytes) {
                let url: String = format!("{REPO}/{}/{}", self.dir_name(), f.name);
                let (base, size): (f32, f32) = (done, f.bytes as f32);
                engine::download_verified(&url, f.sha256, &dest, &|p: f32| progress((base + p * size) / total), cancelled)?;
            }
            done += f.bytes as f32;
        }
        progress(1.0);
        Ok(())
    }

    pub fn remove(self) -> Result<()> {
        let dir: PathBuf = self.dir()?;
        if dir.is_dir() {
            std::fs::remove_dir_all(&dir)?;
        }
        Ok(())
    }

    fn paths(self) -> Result<(PathBuf, PathBuf)> {
        let dir: PathBuf = self.dir()?;
        Ok((dir.join("cond.onnx"), dir.join("lm-int8.onnx")))
    }
}

/// Persisted transcription settings.
#[derive(Clone, Debug, Default, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct Settings {
    pub size: Size,
    /// User accepted CC BY-NC 4.0 and the conditions of use.
    pub accepted: bool,
    pub source: crate::transcribe::Source,
    pub decoding: model::Decoding,
}

/// Model download running in the background.
pub struct Download {
    pub size: Size,
    pub progress: Arc<Mutex<f32>>,
    pub result: Arc<Mutex<Option<Result<(), String>>>>,
    pub cancel: Arc<AtomicBool>,
}

impl Download {
    pub fn spawn(size: Size, ctx: eframe::egui::Context) -> Self {
        let (progress, result, cancel) = (Arc::new(Mutex::new(0.0)), Arc::new(Mutex::new(None)), Arc::new(AtomicBool::new(false)));
        let (p, r, c) = (progress.clone(), result.clone(), cancel.clone());
        std::thread::spawn(move || {
            let res: Result<()> = size.download(
                &|v: f32| {
                    *p.lock().unwrap() = v;
                    ctx.request_repaint();
                },
                &|| c.load(Ordering::Relaxed),
            );
            *r.lock().unwrap() = Some(res.map_err(|e| format!("{e:#}")));
            ctx.request_repaint();
        });
        Self { size, progress, result, cancel }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_small_and_medium_are_downloadable() {
        assert!(Size::Small.downloadable() && Size::Medium.downloadable());
        assert!(!Size::Large.downloadable());
        assert!(Size::Large.download(&|_| {}, &|| false).unwrap_err().to_string().contains("muscriptor-export.sh"));
        assert_eq!(Size::Large.key(), "large");
    }

    /// In-memory eframe storage, to read settings the way the app does.
    struct Mem(std::collections::HashMap<String, String>);

    impl eframe::Storage for Mem {
        fn get_string(&self, key: &str) -> Option<String> {
            self.0.get(key).cloned()
        }
        fn set_string(&mut self, key: &str, value: String) {
            self.0.insert(key.into(), value);
        }
        fn remove_string(&mut self, key: &str) {
            self.0.remove(key);
        }
        fn flush(&mut self) {}
    }

    #[test]
    fn settings_saved_before_new_options_still_load() {
        use crate::transcribe::Source;
        let mut mem: Mem = Mem([("k".to_owned(), "(size:Medium,accepted:true)".to_owned())].into());
        let old: Settings = eframe::get_value(&mem, "k").unwrap();
        assert_eq!((old.size, old.accepted, old.source), (Size::Medium, true, Source::Stem));
        assert_eq!(old.decoding, model::Decoding::default());
        let new: Settings = Settings { source: Source::NoVocals, decoding: model::Decoding { beam: 4, cfg: 2.5 }, ..old };
        eframe::set_value(&mut mem, "k", &new);
        assert_eq!(eframe::get_value::<Settings>(&mem, "k"), Some(new));
    }
}
