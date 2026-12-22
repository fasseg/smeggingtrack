//! Tab/notation transcription: guitar, bass and drum stems → MuScriptor → beat grid → Guitar Pro 5.

mod fret;
pub mod rhythm;
mod score;
pub mod tuning;

use crate::mixer::{StemSet, STEM_NAMES};
use crate::muscriptor::events::Note;
use crate::muscriptor::model::{Decoding, Instruments, Transcriber, SAMPLE_RATE};
use crate::muscriptor::Size;
use crate::{decode, pipeline};
use anyhow::{Context, Result};
use rhythm::{Grid, Onset};
use score::{Part, PartKind};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use tuning::Tuning;

pub const FILE_NAME: &str = "MuScriptor transcription.gp5";
/// Per-song tuning choice, next to the saved tab.
pub const TUNING_FILE: &str = "tab.tuning";
/// Settings that produced the saved transcription tab.
const SETTINGS_FILE: &str = "tab.transcription";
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

/// Which stems 🎼 Transcribe writes, in `SPECS` order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct Parts(pub [bool; 3]);

impl Default for Parts {
    fn default() -> Self {
        Self([true; 3])
    }
}

impl Parts {
    pub const NAMES: [&'static str; 3] = [SPECS[0].name, SPECS[1].name, SPECS[2].name];

    pub fn any(self) -> bool {
        self.0.iter().any(|b| *b)
    }

    /// "Guitar + Drums", "All parts", "No parts".
    pub fn summary(self) -> String {
        match self.0.iter().filter(|b| **b).count() {
            0 => "No parts".into(),
            3 => "All parts".into(),
            _ => self.selected().map(|(_, s)| s.name).collect::<Vec<&str>>().join(" + "),
        }
    }

    fn selected(self) -> impl Iterator<Item = (usize, &'static Spec)> {
        SPECS.iter().enumerate().filter(move |(i, _)| self.0[*i])
    }

    /// Inverse of `parse`.
    pub fn key(self) -> String {
        self.selected().map(|(_, s)| s.stem).collect::<Vec<&str>>().join(",")
    }

    /// CLI form: `guitar,drums`.
    pub fn parse(s: &str) -> Result<Self> {
        let mut p: [bool; 3] = [false; 3];
        for name in s.split(',').map(str::trim).filter(|n| !n.is_empty()) {
            let i: usize = SPECS
                .iter()
                .position(|sp| sp.stem.eq_ignore_ascii_case(name))
                .with_context(|| format!("unknown part '{name}'; one of: guitar, bass, drums"))?;
            p[i] = true;
        }
        anyhow::ensure!(p.iter().any(|b| *b), "no parts given");
        Ok(Self(p))
    }
}

/// What audio the model hears for each part.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum Source {
    /// The part's own Demucs stem.
    #[default]
    Stem,
    /// All stems except vocals.
    NoVocals,
    /// All stems (≈ the original song).
    Mix,
}

impl Source {
    pub const ALL: [Source; 3] = [Source::Stem, Source::NoVocals, Source::Mix];

    pub fn label(self) -> &'static str {
        match self {
            Source::Stem => "Separated stem",
            Source::NoVocals => "Song without vocals",
            Source::Mix => "Full song",
        }
    }

    pub fn key(self) -> &'static str {
        match self {
            Source::Stem => "stem",
            Source::NoVocals => "no-vocals",
            Source::Mix => "mix",
        }
    }

    pub fn from_key(k: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|s| s.key() == k)
    }
}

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

/// What to transcribe and how to write it.
#[derive(Clone)]
pub struct Request {
    pub size: Size,
    pub source: Source,
    pub decoding: Decoding,
    pub tuning: Tuning,
    pub parts: Parts,
    /// (artist, title)
    pub meta: (String, String),
}

pub struct Job {
    pub status: Arc<Mutex<Status>>,
    pub cancel: Arc<AtomicBool>,
    /// What this job transcribes.
    pub req: Request,
}

impl Job {
    /// `dir` is the song's cache dir: model notes are kept there, the tab is written there.
    pub fn spawn(set: Arc<StemSet>, req: Request, dir: PathBuf, ctx: eframe::egui::Context) -> Self {
        let status: Arc<Mutex<Status>> = Arc::new(Mutex::new(Status::default()));
        let cancel: Arc<AtomicBool> = Arc::new(AtomicBool::new(false));
        let (st, cn, job_req) = (status.clone(), cancel.clone(), req.clone());
        std::thread::spawn(move || {
            let set_stage = |stage: &str, p: f32| {
                let mut s = st.lock().unwrap();
                s.stage = stage.to_owned();
                s.progress = p;
                ctx.request_repaint();
            };
            // A panic must still end the job, or the UI waits forever.
            let res: Result<Output> = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| run(&set, &req, &dir, &dir.join(FILE_NAME), &set_stage, &cn)))
                .unwrap_or_else(|p| {
                    let msg: &str = p.downcast_ref::<String>().map(String::as_str).or_else(|| p.downcast_ref::<&str>().copied()).unwrap_or("unknown");
                    Err(anyhow::anyhow!("transcription crashed: {msg}"))
                });
            st.lock().unwrap().result = Some(res);
            ctx.request_repaint();
        });
        Self { status, cancel, req: job_req }
    }
}

/// `part` is the `SPECS` index.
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

fn strings(spec: &Spec, notes: &[Note], choice: Tuning) -> PartKind {
    if spec.drums {
        return PartKind::Drums;
    }
    let preset: Option<Vec<u8>> = if spec.name == "Bass" { choice.bass() } else { choice.guitar() };
    if let Some(t) = preset {
        return PartKind::Strings(t);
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

/// Model notes depend on size, source and decoding; defaults keep the plain size name.
fn variant(req: &Request) -> String {
    let mut v: String = req.size.key().to_owned();
    if req.source != Source::Stem {
        v += &format!("-{}", req.source.key());
    }
    let dec: Decoding = req.decoding.clamped();
    if dec.beam > 1 {
        v += &format!("-beam{}", dec.beam);
    }
    if dec.guided() {
        v += &format!("-cfg{:.1}", dec.cfg);
    }
    v
}

/// One file per part, so adding a part later doesn't rerun the others.
fn part_cache(dir: &Path, req: &Request, part: usize) -> PathBuf {
    dir.join(format!("muscriptor-{}-{}.notes", variant(req), SPECS[part].stem))
}

/// Older cache holding all three parts (default source and decoding only).
fn legacy_cache(dir: &Path, req: &Request) -> Option<PathBuf> {
    (variant(req) == req.size.key()).then(|| dir.join(format!("muscriptor-{}.notes", req.size.key())))
}

fn cached_part(dir: &Path, req: &Request, part: usize) -> Option<Vec<Note>> {
    let mut parts: Vec<Vec<Note>> = load_notes(&part_cache(dir, req, part)).or_else(|| load_notes(&legacy_cache(dir, req)?))?;
    Some(std::mem::take(&mut parts[part]))
}

fn save_part(dir: &Path, req: &Request, part: usize, notes: &[Note]) -> Result<()> {
    let mut parts: Vec<Vec<Note>> = vec![Vec::new(); SPECS.len()];
    parts[part] = notes.to_vec();
    save_notes(&part_cache(dir, req, part), &parts)
}

/// The model already ran on these parts with these settings, so transcribing again needs no model.
pub fn has_saved_notes(dir: &Path, req: &Request) -> bool {
    legacy_cache(dir, req).is_some_and(|p| p.is_file()) || req.parts.selected().all(|(i, _)| part_cache(dir, req, i).is_file())
}

/// Remember what produced the saved transcription tab (re-fingering after a restart).
pub fn save_settings(dir: &Path, req: &Request) -> std::io::Result<()> {
    let dec: Decoding = req.decoding.clamped();
    let text: String = format!(
        "size={}\nsource={}\nbeam={}\ncfg={:.1}\nparts={}\ntuning={}\n",
        req.size.key(),
        req.source.key(),
        dec.beam,
        dec.cfg,
        req.parts.key(),
        req.tuning.key()
    );
    std::fs::write(dir.join(SETTINGS_FILE), text)
}

/// Settings of the saved transcription tab; `None` if missing or unreadable.
pub fn load_settings(dir: &Path, meta: (String, String)) -> Option<Request> {
    let text: String = std::fs::read_to_string(dir.join(SETTINGS_FILE)).ok()?;
    let get = |k: &str| text.lines().find_map(|l| l.strip_prefix(k)?.strip_prefix('='));
    Some(Request {
        size: Size::from_key(get("size")?)?,
        source: Source::from_key(get("source")?)?,
        decoding: Decoding { beam: get("beam")?.parse().ok()?, cfg: get("cfg")?.parse().ok()? }.clamped(),
        tuning: Tuning::from_key(get("tuning")?)?,
        parts: Parts::parse(get("parts")?).ok()?,
        meta,
    })
}

pub fn load_tuning(dir: &Path) -> Tuning {
    std::fs::read_to_string(dir.join(TUNING_FILE)).ok().and_then(|s| Tuning::from_key(&s)).unwrap_or_default()
}

pub fn save_tuning(dir: &Path, t: Tuning) -> std::io::Result<()> {
    std::fs::write(dir.join(TUNING_FILE), t.key())
}

/// Raw model notes per part: `part onset offset pitch program drum` per line.
fn save_notes(path: &Path, parts: &[Vec<Note>]) -> Result<()> {
    use std::fmt::Write as _;
    let mut s: String = String::from("smeggingtrack-notes 1\n");
    for (i, notes) in parts.iter().enumerate() {
        for n in notes {
            let _ = writeln!(s, "{i} {} {} {} {} {}", n.onset, n.offset, n.pitch, n.program, u8::from(n.drum));
        }
    }
    // Unique: a cancelled job may still be finishing while a new one writes.
    static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let tmp: PathBuf = path.with_extension(format!("notes.{}-{}.part", std::process::id(), SEQ.fetch_add(1, Ordering::Relaxed)));
    std::fs::write(&tmp, s)?;
    std::fs::rename(tmp, path)?;
    Ok(())
}

fn load_notes(path: &Path) -> Option<Vec<Vec<Note>>> {
    let text: String = std::fs::read_to_string(path).ok()?;
    let mut lines = text.lines();
    if lines.next()? != "smeggingtrack-notes 1" {
        return None;
    }
    let mut parts: Vec<Vec<Note>> = vec![Vec::new(); SPECS.len()];
    for line in lines {
        let f: Vec<&str> = line.split_whitespace().collect();
        let [part, onset, offset, pitch, program, drum] = f[..] else { return None };
        parts.get_mut(part.parse::<usize>().ok()?)?.push(Note {
            onset: onset.parse().ok()?,
            offset: offset.parse().ok()?,
            pitch: pitch.parse().ok()?,
            program: program.parse().ok()?,
            drum: drum == "1",
        });
    }
    Some(parts)
}

/// Transcribe the stems (or reuse the notes saved in `dir`) and write a Guitar Pro 5 file to `out`.
pub fn run(set: &StemSet, req: &Request, dir: &Path, out: &Path, stage: &dyn Fn(&str, f32), cancel: &AtomicBool) -> Result<Output> {
    let cancelled = || cancel.load(Ordering::Relaxed);
    let selected: Vec<(usize, &Spec)> = req.parts.selected().collect();
    anyhow::ensure!(!selected.is_empty(), "no parts selected to transcribe");
    // Loaded only if a selected part isn't cached yet.
    let mut model: Option<Transcriber> = None;
    // Shared by all parts when the source is a mix.
    let mut mix: Option<Vec<f32>> = None;
    // (SPECS index, spec, gated notes)
    let mut found: Vec<(usize, &Spec, Vec<Note>)> = Vec::new();
    for (n, &(i, spec)) in selected.iter().enumerate() {
        anyhow::ensure!(!cancelled(), "cancelled");
        let audio: Vec<f32> = match req.source {
            Source::Stem => stem_16k(set, spec)?,
            src => match &mix {
                Some(a) => a.clone(),
                None => mix.insert(mix_16k(set, src == Source::NoVocals)?).clone(),
            },
        };
        let notes: Vec<Note> = match cached_part(dir, req, i) {
            Some(notes) => notes,
            None => {
                anyhow::ensure!(req.size.installed(), "the MuScriptor model is not installed (⚙ Settings → Transcription)");
                let m: &mut Transcriber = match &mut model {
                    Some(m) => m,
                    None => {
                        stage("Loading MuScriptor", 0.0);
                        model.insert(Transcriber::new(req.size)?)
                    }
                };
                let label: String = format!("Transcribing {} ({}/{})", spec.name.to_lowercase(), n + 1, selected.len());
                stage(&label, 0.0);
                let inst: Instruments<'_> = Instruments { groups: spec.groups, programs: spec.programs, drums: spec.drums };
                let notes: Vec<Note> = m.transcribe(&audio, &inst, req.decoding, &|s: &str| stage(s, 0.0), &|p: f32| stage(&label, p), &cancelled)?;
                // Saved right away: cancelling a later part keeps this one.
                if let Err(e) = save_part(dir, req, i, &notes) {
                    eprintln!("could not save transcription notes: {e:#}");
                }
                notes
            }
        };
        stage(&format!("Checking {}", spec.name.to_lowercase()), 1.0);
        found.push((i, spec, gate(notes, &audio)));
    }
    stage("Building tab", 1.0);
    let onsets: Vec<Onset> = found.iter().flat_map(|(i, _, notes)| notes.iter().map(move |n| onset(n, *i))).collect();
    anyhow::ensure!(!onsets.is_empty(), "no {} notes were found", req.parts.summary().to_lowercase().replace(" + ", " or "));
    let grid: Grid = rhythm::grid(&onsets, set.duration_secs());
    if std::env::var_os("SMEGGINGTRACK_TRACE").is_some() {
        eprintln!("beats: {:?}", grid.beats.iter().map(|b| (b * 100.0).round() / 100.0).collect::<Vec<f64>>());
        for (_, spec, notes) in &found {
            eprintln!("{}: {:?}", spec.name, notes.iter().map(|n| (n.onset, n.pitch)).collect::<Vec<_>>());
        }
    }
    let parts: Vec<Part> = found
        .iter()
        .filter(|(_, _, notes)| !notes.is_empty())
        .map(|(_, spec, notes)| Part {
            name: spec.name.into(),
            kind: strings(spec, notes, req.tuning),
            notes: notes.iter().map(|n| (grid.slot(n.onset), grid.slot(n.offset), n.pitch)).collect(),
        })
        .collect();
    let song = score::build(&req.meta.1, &req.meta.0, &grid, &parts);
    let bytes: Vec<u8> = song.write((5, 1, 0), None).map_err(|e| anyhow::anyhow!("writing Guitar Pro file: {e}"))?;
    if let Some(dir) = out.parent() {
        std::fs::create_dir_all(dir)?;
    }
    std::fs::write(out, bytes)?;
    Ok(Output { path: out.to_path_buf(), offset: grid.start() })
}

fn stem_16k(set: &StemSet, spec: &Spec) -> Result<Vec<f32>> {
    let idx: usize = STEM_NAMES.iter().position(|n| *n == spec.stem).context("missing stem")?;
    decode::mono_resampled(&set.stems[idx], SAMPLE_RATE)
}

/// Sum of all stems (optionally without vocals), 16 kHz mono.
fn mix_16k(set: &StemSet, no_vocals: bool) -> Result<Vec<f32>> {
    let len: usize = set.stems.iter().map(|s| s[0].len()).max().unwrap_or(0);
    let mut sum: [Vec<f32>; 2] = [vec![0.0; len], vec![0.0; len]];
    for (name, stem) in STEM_NAMES.iter().zip(set.stems.iter()) {
        if no_vocals && *name == "vocals" {
            continue;
        }
        for (acc, ch) in sum.iter_mut().zip(stem.iter()) {
            acc.iter_mut().zip(ch).for_each(|(a, x)| *a += x);
        }
    }
    decode::mono_resampled(&sum, SAMPLE_RATE)
}

/// (artist, title) for the score header.
pub fn meta_for(path: &Path) -> (String, String) {
    let (artist, title) = decode::read_tags(path).unwrap_or((None, None));
    let stem: String = path.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
    (artist.unwrap_or_default(), title.unwrap_or(stem))
}

/// Headless: `--transcribe <audio> <out.gp5> [--medium|--large] [--source=stem|no-vocals|mix] [--beam=N] [--cfg=X]
/// [--tuning=<key>] [--parts=guitar,drums] [--accept-model-license]`.
pub fn run_cli(args: &[std::ffi::OsString]) -> Result<()> {
    let flag = |f: &str| args.iter().any(|a| a == f);
    let pos: Vec<&std::ffi::OsString> = args.iter().filter(|a| !a.to_string_lossy().starts_with("--")).collect();
    let (Some(input), Some(out)) = (pos.first(), pos.get(1)) else {
        anyhow::bail!(
            "usage: smeggingtrack --transcribe <audio> <out.gp5> [--medium|--large] [--source=stem|no-vocals|mix] [--beam=N] [--cfg=X] [--tuning=<key>] [--parts=guitar,bass,drums] [--accept-model-license]"
        );
    };
    let opt = |name: &str| args.iter().find_map(|a| a.to_str()?.strip_prefix(name).map(str::to_owned));
    let source: Source = match opt("--source=") {
        None => Source::Stem,
        Some(k) => Source::from_key(&k).with_context(|| format!("unknown source '{k}'; one of: stem, no-vocals, mix"))?,
    };
    let mut decoding: Decoding = Decoding::default();
    if let Some(b) = opt("--beam=") {
        decoding.beam = b.parse().with_context(|| format!("--beam={b}: not a number"))?;
        anyhow::ensure!((1..=Decoding::MAX_BEAM).contains(&decoding.beam), "--beam must be 1..={}", Decoding::MAX_BEAM);
    }
    if let Some(c) = opt("--cfg=") {
        decoding.cfg = c.parse().with_context(|| format!("--cfg={c}: not a number"))?;
        anyhow::ensure!((1.0..=Decoding::MAX_CFG).contains(&decoding.cfg), "--cfg must be 1.0..={}", Decoding::MAX_CFG);
    }
    let parts: Parts = match args.iter().find_map(|a| a.to_str()?.strip_prefix("--parts=")) {
        None => Parts::default(),
        Some(p) => Parts::parse(p)?,
    };
    let tuning: Tuning = match args.iter().find_map(|a| a.to_str()?.strip_prefix("--tuning=")) {
        None => Tuning::Auto,
        Some(k) => Tuning::from_key(k).with_context(|| {
            let keys: Vec<&str> = Tuning::all().map(Tuning::key).collect();
            format!("unknown tuning '{k}'; one of: {}", keys.join(", "))
        })?,
    };
    let (input, out): (PathBuf, PathBuf) = (PathBuf::from(input), PathBuf::from(out));
    let size: Size = match (flag("--medium"), flag("--large")) {
        (_, true) => Size::Large,
        (true, _) => Size::Medium,
        _ => Size::Small,
    };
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
    let req: Request = Request { size, source, decoding, tuning, parts, meta: meta_for(&input) };
    // Cached notes need no model; checked before the (slow) separation.
    let cached: bool = has_saved_notes(&crate::store::cache_dir(&crate::store::hash_file(&input)?)?, &req);
    if !size.installed() && !cached {
        if !size.downloadable() {
            size.download(&|_| {}, &|| false)?; // fails with the conversion instructions
        }
        anyhow::ensure!(
            flag("--accept-model-license"),
            "{}\nDetails: {}\nRe-run with --accept-model-license to download the model.",
            crate::muscriptor::CONDITIONS,
            crate::muscriptor::LICENSE_URL
        );
        size.download(&|p: f32| report("Downloading MuScriptor", p), &|| false)?;
    }
    let started: std::time::Instant = std::time::Instant::now();
    let (set, dir) = pipeline::run(&input, &report, &never)?;
    let t_sep: f32 = started.elapsed().as_secs_f32();
    let res: Output = run(&set, &req, &dir, &out, &report, &never)?;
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
    #[test]
    fn notes_cache_roundtrip_and_tuning_choice() {
        use super::*;
        let dir: PathBuf = std::env::temp_dir().join(format!("smeggingtrack-notes-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let n = |onset: f64, pitch: u8, drum: bool| Note { onset, offset: onset + 0.25, pitch, program: if drum { 0 } else { 29 }, drum };
        let parts: Vec<Vec<Note>> = vec![vec![n(0.5, 40, false), n(1.0, 47, false)], vec![n(0.5, 28, false)], vec![n(0.5, 36, true)]];
        let all: Parts = Parts::default();
        let guitar_drums: Parts = Parts::parse("guitar, Drums").unwrap();
        assert_eq!(guitar_drums, Parts([true, false, true]));
        assert_eq!(guitar_drums.summary(), "Guitar + Drums");
        assert!(Parts::parse("kazoo").is_err() && Parts::parse("").is_err());
        let req = |size: Size, parts: Parts| Request {
            size,
            source: Source::Stem,
            decoding: Decoding::default(),
            tuning: Tuning::Auto,
            parts,
            meta: Default::default(),
        };
        let small = |parts: Parts| req(Size::Small, parts);
        // Per part: guitar alone doesn't count as drums.
        save_part(&dir, &small(all), 0, &parts[0]).unwrap();
        assert!(has_saved_notes(&dir, &small(Parts([true, false, false]))));
        assert!(!has_saved_notes(&dir, &small(guitar_drums)));
        assert_eq!(cached_part(&dir, &small(all), 0), Some(parts[0].clone()));
        assert_eq!(cached_part(&dir, &small(all), 2), None);
        // Other source/decoding settings are separate transcriptions.
        let tuned: Request = Request { source: Source::Mix, decoding: Decoding { beam: 4, cfg: 2.0 }, ..small(Parts([true, false, false])) };
        assert_eq!(variant(&tuned), "small-mix-beam4-cfg2.0");
        assert!(!has_saved_notes(&dir, &tuned) && legacy_cache(&dir, &tuned).is_none());
        // The older all-parts cache still works.
        let path: PathBuf = legacy_cache(&dir, &small(all)).unwrap();
        save_notes(&path, &parts).unwrap();
        assert_eq!(load_notes(&path), Some(parts.clone()));
        assert!(has_saved_notes(&dir, &small(all)) && !has_saved_notes(&dir, &req(Size::Medium, all)));
        assert_eq!(cached_part(&dir, &small(all), 2), Some(parts[2].clone()));
        let c: Tuning = Tuning::from_key("c-standard").unwrap();
        assert!(matches!(strings(&SPECS[0], &parts[0], c), PartKind::Strings(t) if t == vec![60, 55, 51, 46, 41, 36]));
        assert!(matches!(strings(&SPECS[1], &parts[1], c), PartKind::Strings(t) if t == vec![39, 34, 29, 24]));
        assert!(matches!(strings(&SPECS[1], &parts[1], Tuning::Auto), PartKind::Strings(t) if t == BASS.to_vec()));
        save_tuning(&dir, c).unwrap();
        assert_eq!(load_tuning(&dir), c);
        let made: Request = Request { tuning: c, ..tuned };
        assert!(load_settings(&dir, Default::default()).is_none());
        save_settings(&dir, &made).unwrap();
        let back: Request = load_settings(&dir, Default::default()).unwrap();
        assert_eq!((back.size, back.source, back.decoding, back.parts, back.tuning), (made.size, made.source, made.decoding, made.parts, c));
        let _ = std::fs::remove_dir_all(&dir);
    }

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
            let notes: Vec<Note> = model.transcribe(&audio, &inst, Decoding::default(), &|_: &str| {}, &|_| {}, &|| false).unwrap();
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
