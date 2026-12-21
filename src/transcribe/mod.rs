//! Tab/notation transcription: guitar, bass and drum stems → MuScriptor → beat grid → Guitar Pro 5.

mod fret;
pub mod rhythm;
mod score;

use crate::mixer::{StemSet, STEM_NAMES};
use crate::muscriptor::events::Note;
use crate::muscriptor::model::{Instruments, Transcriber, SAMPLE_RATE};
use crate::muscriptor::Size;
use crate::{decode, pipeline};
use anyhow::{Context, Result};
use rhythm::{Grid, Onset};
use score::{Part, PartKind};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

pub const FILE_NAME: &str = "MuScriptor transcription.gp5";
const GUITAR: [u8; 6] = [64, 59, 55, 50, 45, 40];
const GUITAR_DROP_D: [u8; 6] = [64, 59, 55, 50, 45, 38];
const BASS: [u8; 4] = [43, 38, 33, 28];
const BASS_5: [u8; 5] = [43, 38, 33, 28, 23];

struct Spec {
    name: &'static str,
    stem: &'static str,
    /// MT3_FULL_PLUS groups: acoustic/clean/distorted guitar, acoustic/electric bass, drums.
    groups: &'static [i64],
    programs: &'static [u8],
    drums: bool,
}

const SPECS: [Spec; 3] = [
    Spec { name: "Guitar", stem: "guitar", groups: &[4, 5, 6], programs: &[24, 26, 29], drums: false },
    Spec { name: "Bass", stem: "bass", groups: &[7, 8], programs: &[32, 33], drums: false },
    Spec { name: "Drums", stem: "drums", groups: &[36], programs: &[], drums: true },
];

pub struct Output {
    pub path: PathBuf,
    /// Audio time of the first measure (tab offset).
    pub offset: f64,
}

#[derive(Default)]
pub struct Status {
    pub stage: String,
    pub progress: f32,
    pub result: Option<Result<Output>>,
}

pub struct Job {
    pub status: Arc<Mutex<Status>>,
    pub cancel: Arc<AtomicBool>,
}

impl Job {
    pub fn spawn(set: Arc<StemSet>, size: Size, dir: PathBuf, meta: (String, String), ctx: eframe::egui::Context) -> Self {
        let status: Arc<Mutex<Status>> = Arc::new(Mutex::new(Status::default()));
        let cancel: Arc<AtomicBool> = Arc::new(AtomicBool::new(false));
        let (st, cn) = (status.clone(), cancel.clone());
        std::thread::spawn(move || {
            let set_stage = |stage: &str, p: f32| {
                let mut s = st.lock().unwrap();
                s.stage = stage.to_owned();
                s.progress = p;
                ctx.request_repaint();
            };
            let res: Result<Output> = run(&set, size, &dir.join(FILE_NAME), &meta, &set_stage, &cn);
            st.lock().unwrap().result = Some(res);
            ctx.request_repaint();
        });
        Self { status, cancel }
    }
}

fn onset(n: &Note, part: usize) -> Onset {
    let (strength, accent): (f32, f32) = match (part, n.pitch) {
        (2, 35 | 36) => (1.0, 1.0),
        (2, 37..=40) => (1.0, 0.0),
        (2, _) => (0.4, 0.0),
        (1, _) => (0.7, 0.5),
        _ => (0.5, 0.1),
    };
    Onset { time: n.onset, strength, accent }
}

/// Drop notes starting where the stem is silent: the decoder tends to keep a pattern going
/// through silence and the zero-padded end of the last chunk.
fn gate(notes: Vec<Note>, audio: &[f32]) -> Vec<Note> {
    const HOP: usize = (SAMPLE_RATE / 100) as usize;
    let frames: Vec<f32> = audio.chunks(HOP).map(|c| (c.iter().map(|x| x * x).sum::<f32>() / c.len() as f32).sqrt()).collect();
    let mean: f32 = (audio.iter().map(|x| x * x).sum::<f32>() / audio.len().max(1) as f32).sqrt();
    let floor: f32 = (mean * 0.03).max(3e-4);
    notes
        .into_iter()
        .filter(|n| {
            let i: usize = (n.onset * 100.0).round().max(0.0) as usize;
            frames.get(i.saturating_sub(3)..(i + 8).min(frames.len())).is_some_and(|w| w.iter().any(|v| *v >= floor))
        })
        .collect()
}

fn tuning(spec: &Spec, notes: &[Note]) -> PartKind {
    if spec.drums {
        return PartKind::Drums;
    }
    let low: u8 = notes.iter().map(|n| n.pitch).min().unwrap_or(127);
    let below = |p: u8| notes.iter().filter(|n| n.pitch < p).count() * 20 > notes.len();
    PartKind::Strings(match spec.name {
        "Bass" if below(28) => BASS_5.to_vec(),
        "Bass" => BASS.to_vec(),
        _ if (38..40).contains(&low) => GUITAR_DROP_D.to_vec(),
        _ => GUITAR.to_vec(),
    })
}

/// Transcribe the stems and write a Guitar Pro 5 file to `out`.
pub fn run(set: &StemSet, size: Size, out: &Path, meta: &(String, String), stage: &dyn Fn(&str, f32), cancel: &AtomicBool) -> Result<Output> {
    anyhow::ensure!(size.installed(), "the MuScriptor model is not installed (⚙ Settings → Transcription)");
    let cancelled = || cancel.load(Ordering::Relaxed);
    stage("Loading MuScriptor", 0.0);
    let mut model: Transcriber = Transcriber::new(size)?;
    let mut found: Vec<(&Spec, Vec<Note>)> = Vec::new();
    for (i, spec) in SPECS.iter().enumerate() {
        let label: String = format!("Transcribing {} ({}/{})", spec.name.to_lowercase(), i + 1, SPECS.len());
        stage(&label, 0.0);
        let idx: usize = STEM_NAMES.iter().position(|n| *n == spec.stem).context("missing stem")?;
        let audio: Vec<f32> = decode::mono_resampled(&set.stems[idx], SAMPLE_RATE)?;
        let inst: Instruments<'_> = Instruments { groups: spec.groups, programs: spec.programs, drums: spec.drums };
        let notes: Vec<Note> = model.transcribe(&audio, &inst, &|p: f32| stage(&label, p), &cancelled)?;
        found.push((spec, gate(notes, &audio)));
    }
    stage("Building tab", 1.0);
    let onsets: Vec<Onset> = found
        .iter()
        .enumerate()
        .flat_map(|(i, (_, notes))| notes.iter().map(move |n| onset(n, i)))
        .collect();
    anyhow::ensure!(!onsets.is_empty(), "no guitar, bass or drum notes were found");
    let grid: Grid = rhythm::grid(&onsets, set.duration_secs());
    if std::env::var_os("SMEGGINGTRACK_TRACE").is_some() {
        eprintln!("beats: {:?}", grid.beats.iter().map(|b| (b * 100.0).round() / 100.0).collect::<Vec<f64>>());
        for (spec, notes) in &found {
            eprintln!("{}: {:?}", spec.name, notes.iter().map(|n| (n.onset, n.pitch)).collect::<Vec<_>>());
        }
    }
    let parts: Vec<Part> = found
        .iter()
        .filter(|(_, notes)| !notes.is_empty())
        .map(|(spec, notes)| Part {
            name: spec.name.into(),
            kind: tuning(spec, notes),
            notes: notes.iter().map(|n| (grid.slot(n.onset), grid.slot(n.offset), n.pitch)).collect(),
        })
        .collect();
    let song = score::build(&meta.1, &meta.0, &grid, &parts);
    let bytes: Vec<u8> = song.write((5, 1, 0), None).map_err(|e| anyhow::anyhow!("writing Guitar Pro file: {e}"))?;
    if let Some(dir) = out.parent() {
        std::fs::create_dir_all(dir)?;
    }
    std::fs::write(out, bytes)?;
    Ok(Output { path: out.to_path_buf(), offset: grid.start() })
}

/// (artist, title) for the score header.
pub fn meta_for(path: &Path) -> (String, String) {
    let (artist, title) = decode::read_tags(path).unwrap_or((None, None));
    let stem: String = path.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
    (artist.unwrap_or_default(), title.unwrap_or(stem))
}

/// Headless: `--transcribe <audio> <out.gp5> [--medium] [--accept-model-license]`.
pub fn run_cli(args: &[std::ffi::OsString]) -> Result<()> {
    let flag = |f: &str| args.iter().any(|a| a == f);
    let pos: Vec<&std::ffi::OsString> = args.iter().filter(|a| !a.to_string_lossy().starts_with("--")).collect();
    let (Some(input), Some(out)) = (pos.first(), pos.get(1)) else {
        anyhow::bail!("usage: smeggingtrack --transcribe <audio> <out.gp5> [--medium] [--accept-model-license]");
    };
    let (input, out): (PathBuf, PathBuf) = (PathBuf::from(input), PathBuf::from(out));
    let size: Size = if flag("--medium") { Size::Medium } else { Size::Small };
    let never: AtomicBool = AtomicBool::new(false);
    let last: Mutex<String> = Mutex::new(String::new());
    let report = |stage: &str, p: f32| {
        let line: String = format!("{stage}: {:.0}%", p * 100.0);
        let mut l = last.lock().unwrap();
        if *l != line {
            eprintln!("{line}");
            *l = line;
        }
    };
    if !size.installed() {
        anyhow::ensure!(
            flag("--accept-model-license"),
            "{}\nDetails: {}\nRe-run with --accept-model-license to download the model.",
            crate::muscriptor::CONDITIONS,
            crate::muscriptor::LICENSE_URL
        );
        size.download(&|p: f32| report("Downloading MuScriptor", p), &|| false)?;
    }
    let started: std::time::Instant = std::time::Instant::now();
    let (set, _) = pipeline::run(&input, &report, &never)?;
    let t_sep: f32 = started.elapsed().as_secs_f32();
    let res: Output = run(&set, size, &out, &meta_for(&input), &report, &never)?;
    eprintln!(
        "done: separation {t_sep:.1}s, transcription {:.1}s ({:.1}s of audio), tab offset {:.2}s -> {}",
        started.elapsed().as_secs_f32() - t_sep,
        set.duration_secs(),
        res.offset,
        res.path.display()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    /// Model on an unseparated file: `MUSCRIPTOR_WAV=song.wav cargo test raw_model -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn raw_model() {
        use super::*;
        let path: String = std::env::var("MUSCRIPTOR_WAV").expect("set MUSCRIPTOR_WAV");
        let mix: [Vec<f32>; 2] = decode::load_stereo_44k(Path::new(&path)).unwrap();
        let audio: Vec<f32> = decode::mono_resampled(&mix, SAMPLE_RATE).unwrap();
        let mut model: Transcriber = Transcriber::new(Size::Small).unwrap();
        for spec in &SPECS {
            let inst: Instruments<'_> = Instruments { groups: spec.groups, programs: spec.programs, drums: spec.drums };
            let notes: Vec<Note> = model.transcribe(&audio, &inst, &|_| {}, &|| false).unwrap();
            let head: Vec<String> = notes.iter().take(16).map(|n| format!("{:.2}-{:.2}:{}/p{}", n.onset, n.offset, n.pitch, n.program)).collect();
            eprintln!("{}: {} notes; {}", spec.name, notes.len(), head.join(" "));
        }
    }

    /// Dump a transcribed tab: `TAB_DUMP=/path/file.gp5 cargo test dump_tab -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn dump_tab() {
        use crate::tab::{TabDoc, TrackKind};
        let path: String = std::env::var("TAB_DUMP").expect("set TAB_DUMP");
        let TabDoc::Score(s) = crate::tab::load::load(std::path::Path::new(&path)).unwrap() else { panic!("not a score") };
        eprintln!("{} measures, tempos {:?}", s.measures.len(), s.measures.iter().map(|m| m.tempo).collect::<Vec<_>>());
        for t in &s.tracks {
            eprintln!("== {} ({})", t.name, if matches!(t.kind, TrackKind::Drums) { "drums" } else { "strings" });
            for (m, beats) in t.measures.iter().enumerate().take(6) {
                let b: Vec<String> = beats
                    .iter()
                    .map(|b| format!("{:.0}:{}", b.pos * 16.0, b.notes.iter().map(|n| format!("{}/{}{}", n.key, n.fret, if n.tie { "~" } else { "" })).collect::<Vec<_>>().join(",")))
                    .collect();
                eprintln!("  m{m}: {}", b.join("  "));
            }
        }
    }
}
