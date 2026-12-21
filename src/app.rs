use crate::mixer::{Mixer, StemSet, SAMPLE_RATE, STEM_NAMES};
use crate::muscriptor::{self, Download};
use crate::pipeline::{Job, Status};
use crate::player::{AudioSettings, Player};
use crate::settings::{Action, SettingsDialog, View as SettingsView};
use crate::store;
use crate::theme::{self, icon, Appearance, Palette, Themes};
use crate::toast::{Kind, Toasts};
use crate::tab::load::{is_tab_file, TAB_EXT};
use crate::tab::view::TabView;
use crate::tab::{TabDoc, TrackKind};
use crate::transcribe::tuning::Tuning;
use crate::transcribe::Parts;
use crate::{tab, transcribe};
use eframe::egui::{self, Button, Color32, DragValue, ProgressBar, RichText, Slider};
use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;
use std::sync::{Arc, MutexGuard};

const AUDIO_KEY: &str = "audio_settings";
const MODEL_KEY: &str = "transcription_settings";
const PARTS_KEY: &str = "transcribe_parts";
const NOTATION_KEY: &str = "notation_view";
const APPEARANCE_KEY: &str = "appearance";
const RECENT_KEY: &str = "recent_songs";
const DEVICE_KEY: &str = "compute_device";
const MAX_RECENT: usize = 8;
const AUDIO_EXT: [&str; 3] = ["wav", "mp3", "flac"];

pub struct App {
    mixer: Arc<Mixer>,
    player: Result<Player, String>,
    audio: AudioSettings,
    settings: Option<SettingsDialog>,
    job: Option<Job>,
    track: Option<(PathBuf, Arc<StemSet>)>,
    seek_pos: f64,
    toasts: Toasts,
    /// Per-song cache dir (stems, saved tab, offset).
    song_dir: Option<PathBuf>,
    tabs: Tabs,
    show_mixer: bool,
    ctx: egui::Context,
    model: muscriptor::Settings,
    download: Option<Download>,
    transcription: Option<transcribe::Job>,
    /// A cancelled transcription still winding down; no new one starts until it has.
    stopping: Option<transcribe::Job>,
    /// Settings that produced the shown transcription, for re-fingering it in another tuning.
    shown: Option<transcribe::Request>,
    /// Guitar/bass tuning for transcribing the current song.
    tuning: Tuning,
    /// Stems 🎼 Transcribe writes; remembered across songs.
    parts: Parts,
    /// Standard notation instead of tab; remembered across sessions.
    notation: bool,
    appearance: Appearance,
    themes: Themes,
    /// Palette and scale currently in the egui style.
    applied: Option<(Palette, f32)>,
    /// Recently opened songs, newest first.
    recent: Vec<PathBuf>,
    /// Height of the bottom bar, kept free of notices.
    bottom_h: f32,
    device: crate::compute::Device,
    /// Loaded once, when Settings first opens.
    runtime: Option<Result<crate::compute::RuntimeInfo, String>>,
}

#[derive(Default)]
struct Tabs {
    doc: Option<TabDoc>,
    /// Loaded tab file not yet copied into the song dir.
    pending: Option<PathBuf>,
    name: String,
    view: TabView,
}

impl App {
    pub fn new(cc: &eframe::CreationContext<'_>, files: Vec<PathBuf>) -> Self {
        let audio: AudioSettings =
            cc.storage.and_then(|s| eframe::get_value(s, AUDIO_KEY)).unwrap_or_default();
        let model: muscriptor::Settings = cc.storage.and_then(|s| eframe::get_value(s, MODEL_KEY)).unwrap_or_default();
        let mut app: Self = Self::create(&cc.egui_ctx, audio, files);
        app.model = model;
        app.parts = cc.storage.and_then(|s| eframe::get_value(s, PARTS_KEY)).unwrap_or_default();
        app.notation = cc.storage.and_then(|s| eframe::get_value(s, NOTATION_KEY)).unwrap_or_default();
        app.appearance = cc.storage.and_then(|s| eframe::get_value(s, APPEARANCE_KEY)).unwrap_or_default();
        app.recent = cc.storage.and_then(|s| eframe::get_value(s, RECENT_KEY)).unwrap_or_default();
        app.device = cc.storage.and_then(|s| eframe::get_value(s, DEVICE_KEY)).unwrap_or_default();
        crate::compute::set_preference(app.device);
        app
    }

    /// Songs and tab files are routed by extension.
    pub fn create(ctx: &egui::Context, audio: AudioSettings, files: Vec<PathBuf>) -> Self {
        theme::install_fonts(ctx);
        let mixer: Arc<Mixer> = Arc::new(Mixer::new());
        let player: Result<Player, String> = Player::start(mixer.clone(), &audio).map_err(|e| format!("{e:#}"));
        let mut app: Self = Self {
            mixer,
            player,
            audio,
            settings: None,
            job: None,
            track: None,
            seek_pos: 0.0,
            toasts: Toasts::default(),
            song_dir: None,
            tabs: Tabs::default(),
            show_mixer: true,
            ctx: ctx.clone(),
            model: muscriptor::Settings::default(),
            download: None,
            transcription: None,
            stopping: None,
            shown: None,
            tuning: Tuning::Auto,
            parts: Parts::default(),
            notation: false,
            appearance: Appearance::default(),
            themes: Themes::load(),
            applied: None,
            recent: Vec::new(),
            bottom_h: 0.0,
            device: crate::compute::Device::default(),
            runtime: None,
        };
        let (tabs, songs): (Vec<PathBuf>, Vec<PathBuf>) = files.into_iter().partition(|p| is_tab_file(p));
        if let Some(p) = songs.into_iter().last() {
            app.open(p, ctx);
        }
        if let Some(p) = tabs.last() {
            app.open_tab(p);
        }
        app
    }

    fn apply_audio(&mut self, audio: AudioSettings) {
        // Drop the old stream first so exclusive devices are released.
        self.player = Err("restarting".into());
        self.player = Player::start(self.mixer.clone(), &audio).map_err(|e| format!("{e:#}"));
        self.audio = audio;
    }

    fn audio_error(&self) -> Option<String> {
        match &self.player {
            Err(e) => Some(e.clone()),
            Ok(p) => p.error.lock().unwrap().clone(),
        }
    }

    fn open(&mut self, path: PathBuf, ctx: &egui::Context) {
        if let Some(job) = &self.job {
            job.cancel.store(true, Ordering::Relaxed);
        }
        self.mixer.set_stems(None);
        self.track = None;
        self.song_dir = None;
        self.toasts.clear();
        self.tabs = Tabs::default();
        self.cancel_transcription();
        self.shown = None;
        self.tuning = Tuning::Auto;
        self.job = Some(Job::spawn(path, ctx.clone()));
    }

    fn open_tab(&mut self, path: &Path) {
        match tab::load::load(path) {
            Ok(doc) => {
                self.set_tab(doc, path);
                self.tabs.pending = Some(path.to_path_buf());
                self.persist_tab();
            }
            Err(e) => self.toast(format!("Cannot read tab {}: {e:#}", path.display()), Kind::Error),
        }
    }

    fn set_tab(&mut self, doc: TabDoc, path: &Path) {
        let tracks: Vec<usize> = match &doc {
            TabDoc::Score(s) => crate::tab::view::default_tracks(s),
            TabDoc::Text(_) => Vec::new(),
        };
        let offset: f32 = self.load_offset();
        self.tabs.view = TabView::new(tracks, offset);
        self.tabs.name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        self.tabs.doc = Some(doc);
    }

    /// Copy a freshly loaded tab next to the song's stems so it's restored next time.
    fn persist_tab(&mut self) {
        let (Some(dir), Some(src)) = (&self.song_dir, &self.tabs.pending) else { return };
        let ext: String = src.extension().and_then(|e| e.to_str()).unwrap_or("txt").to_ascii_lowercase();
        let res: std::io::Result<()> = (|| {
            for old in saved_tabs(dir) {
                std::fs::remove_file(old)?;
            }
            std::fs::copy(src, dir.join(format!("tab.{ext}")))?;
            std::fs::write(dir.join("tab.name"), &self.tabs.name)
        })();
        match res {
            Ok(()) => self.tabs.pending = None,
            Err(e) => self.toast(format!("Could not remember tab: {e}"), Kind::Error),
        }
    }

    fn restore_tab(&mut self) {
        let Some(dir) = self.song_dir.clone() else { return };
        let Some(path) = saved_tabs(&dir).into_iter().next() else { return };
        if let Ok(doc) = tab::load::load(&path) {
            self.set_tab(doc, &path);
            if let Ok(n) = std::fs::read_to_string(dir.join("tab.name")) {
                self.tabs.name = n;
            }
        }
    }

    fn load_offset(&self) -> f32 {
        self.song_dir
            .as_ref()
            .and_then(|d| std::fs::read_to_string(d.join("tab.offset")).ok())
            .and_then(|s| s.trim().parse().ok())
            .unwrap_or(0.0)
    }

    fn save_offset(&self) {
        if let Some(d) = &self.song_dir {
            let _ = std::fs::write(d.join("tab.offset"), self.tabs.view.offset.to_string());
        }
    }

    fn cancel_transcription(&mut self) {
        if let Some(t) = self.transcription.take() {
            t.cancel.store(true, Ordering::Relaxed);
            // An older one still stopping is simply dropped; its thread ends on its own.
            self.stopping = Some(t);
        }
    }

    fn start_transcription(&mut self) {
        let Some((input, _)) = &self.track else { return };
        let req: transcribe::Request = self.transcription_request(transcribe::meta_for(input));
        self.spawn_transcription(req);
    }

    fn spawn_transcription(&mut self, req: transcribe::Request) {
        let (Some((_, set)), Some(dir)) = (&self.track, &self.song_dir) else { return };
        if self.transcription.is_some() || self.stopping.is_some() {
            return;
        }
        if !req.size.installed() && !transcribe::has_saved_notes(dir, &req) {
            self.toast("Download the MuScriptor model in Settings → Transcription first.", Kind::Error);
            self.open_settings();
            if let Some(d) = &mut self.settings {
                d.section = crate::settings::Section::Transcription;
            }
            return;
        }
        self.transcription = Some(transcribe::Job::spawn(set.clone(), req, dir.clone(), self.ctx.clone()));
    }

    fn transcription_request(&self, meta: (String, String)) -> transcribe::Request {
        transcribe::Request {
            size: self.model.size,
            source: self.model.source,
            decoding: self.model.decoding,
            tuning: self.tuning,
            parts: self.parts,
            meta,
        }
    }

    /// Remember the tuning; re-finger a loaded transcription right away (the model notes are cached).
    fn set_tuning(&mut self, t: Tuning) {
        self.tuning = t;
        if let Some(dir) = &self.song_dir
            && let Err(e) = transcribe::save_tuning(dir, t)
        {
            self.toast(format!("Could not remember the tuning: {e}"), Kind::Error);
        }
        // A running job picks the new tuning up when it finishes (poll_transcription).
        if self.transcription.is_none() {
            self.refinger();
        }
    }

    /// Re-write the shown transcription in the current tuning from its cached notes; never runs
    /// the model. Uses the settings that made it, not whatever Settings say now.
    fn refinger(&mut self) {
        if self.tabs.name != transcribe::FILE_NAME {
            return;
        }
        let Some((input, _)) = &self.track else { return };
        let base: transcribe::Request = match &self.shown {
            Some(r) => r.clone(),
            // Saved before settings were recorded: assume the current ones.
            None => self.transcription_request(transcribe::meta_for(input)),
        };
        let req: transcribe::Request = transcribe::Request { tuning: self.tuning, ..base };
        if self.song_dir.as_ref().is_some_and(|d| transcribe::has_saved_notes(d, &req)) {
            self.spawn_transcription(req);
        } else {
            self.toast("The tuning applies to the next transcription.", Kind::Info);
        }
    }

    fn poll_transcription(&mut self) {
        if self.stopping.as_ref().is_some_and(|j| j.status.lock().unwrap().result.is_some()) {
            self.stopping = None;
        }
        let Some(job) = &self.transcription else { return };
        let Some(res) = job.status.lock().unwrap().result.take() else { return };
        let req: transcribe::Request = job.req.clone();
        self.transcription = None;
        match res {
            Ok(out) => {
                self.open_tab(&out.path);
                if self.tabs.doc.is_some() {
                    self.tabs.view.offset = out.offset as f32;
                    self.save_offset();
                    self.toast("Transcription loaded. It's a draft: check it against the recording.", Kind::Success);
                }
                let _ = std::fs::remove_file(&out.path);
                if let Some(dir) = &self.song_dir
                    && let Err(e) = transcribe::save_settings(dir, &req)
                {
                    eprintln!("could not save transcription settings: {e}");
                }
                let changed: bool = req.tuning != self.tuning;
                self.shown = Some(req);
                // Tuning changed while it ran.
                if changed {
                    self.refinger();
                }
            }
            Err(e) if e.to_string() == "cancelled" => {}
            Err(e) => self.toast(format!("Transcription failed: {e:#}"), Kind::Error),
        }
    }

    fn poll_download(&mut self) {
        let Some(dl) = &self.download else { return };
        let Some(res) = dl.result.lock().unwrap().take() else { return };
        let size: muscriptor::Size = dl.size;
        self.download = None;
        match res {
            Ok(()) => {
                self.model.size = size;
                self.model.accepted = true;
                if let Some(d) = &mut self.settings {
                    d.set_model(&self.model);
                }
                self.toast("MuScriptor model installed. Press Transcribe on a loaded song.", Kind::Success);
            }
            Err(e) if e == "cancelled" => {}
            Err(e) => self.toast(format!("Model download failed: {e}"), Kind::Error),
        }
    }

    fn open_settings(&mut self) {
        if self.runtime.is_none() {
            self.runtime = Some(crate::compute::runtime_info().map_err(|e| format!("{e:#}")));
        }
        if self.settings.is_none() {
            self.settings = Some(SettingsDialog::new(&self.audio, &self.model));
        }
    }

    fn pick_tab(&mut self) {
        if let Some(p) = rfd::FileDialog::new().add_filter("Tabs", &TAB_EXT).pick_file() {
            self.open_tab(&p);
        }
    }

    fn poll_job(&mut self) {
        let Some(job) = &self.job else { return };
        let result = job.status.lock().unwrap().result.take();
        if let Some(res) = result {
            let input: PathBuf = job.input.clone();
            self.job = None;
            match res {
                Ok((set, dir)) => {
                    let set: Arc<StemSet> = Arc::new(set);
                    self.mixer.set_stems(Some(set.clone()));
                    self.shown = transcribe::load_settings(&dir, transcribe::meta_for(&input));
                    self.recent.retain(|p| *p != input);
                    self.recent.insert(0, input.clone());
                    self.recent.truncate(MAX_RECENT);
                    self.track = Some((input, set));
                    self.seek_pos = 0.0;
                    self.tuning = transcribe::load_tuning(&dir);
                    if let Some(why) = crate::compute::take_fallback() {
                        let first: &str = why.lines().next().unwrap_or_default();
                        self.toast(format!("Separated on the CPU because the GPU backend failed: {first}. Details in Settings → Processing."), Kind::Error);
                    }
                    self.song_dir = Some(dir);
                    if self.tabs.pending.is_some() {
                        self.persist_tab();
                        self.save_offset();
                    } else if self.tabs.doc.is_none() {
                        self.restore_tab();
                    }
                }
                Err(e) if e.to_string() == "cancelled" => {}
                Err(e) => self.toast(format!("Failed: {e:#}"), Kind::Error),
            }
        }
    }

    fn pick_file(&mut self, ctx: &egui::Context) {
        if let Some(p) = rfd::FileDialog::new().add_filter("Audio", &AUDIO_EXT).pick_file() {
            self.open(p, ctx);
        }
    }

    fn export_mix(&mut self) {
        let Some((input, set)) = &self.track else { return };
        let name: String = format!("{} - backing.wav", stem_of(input));
        let Some(out) = rfd::FileDialog::new().add_filter("WAV", &["wav"]).set_file_name(name).save_file() else {
            return;
        };
        let res: anyhow::Result<()> = store::export_mix(&out, set, &self.mixer.gains());
        match res {
            Ok(()) => self.toast(format!("Exported {}", out.display()), Kind::Success),
            Err(e) => self.toast(format!("Export failed: {e:#}"), Kind::Error),
        }
    }

    fn export_stems(&mut self) {
        let Some((input, set)) = &self.track else { return };
        let Some(dir) = rfd::FileDialog::new().pick_folder() else { return };
        let dir: PathBuf = dir.join(format!("{} - stems", stem_of(input)));
        let res: anyhow::Result<()> = store::save_stems(&dir, set);
        match res {
            Ok(()) => self.toast(format!("Stems written to {}", dir.display()), Kind::Success),
            Err(e) => self.toast(format!("Export failed: {e:#}"), Kind::Error),
        }
    }

    fn toggle_play(&self) {
        let p: &std::sync::atomic::AtomicBool = &self.mixer.playing;
        p.store(!p.load(Ordering::Relaxed), Ordering::Relaxed);
    }

    fn toast(&mut self, text: impl Into<String>, kind: Kind) {
        self.toasts.push(&self.ctx, text, kind);
    }

    /// Follow theme changes, the desktop's light/dark switch and the UI scale.
    fn sync_theme(&mut self, ctx: &egui::Context) -> Arc<Palette> {
        let system_dark: Option<bool> = ctx.system_theme().map(|t| t == egui::Theme::Dark);
        let want: (Palette, f32) = (self.themes.resolve(&self.appearance, system_dark), self.appearance.scale);
        if self.applied.as_ref() != Some(&want) {
            theme::apply(ctx, &want.0, want.1);
            self.applied = Some(want);
            ctx.request_repaint();
        }
        theme::palette(ctx)
    }

    fn can_transcribe(&self) -> bool {
        self.track.is_some() && self.transcription.is_none() && self.stopping.is_none() && self.parts.any()
    }

    fn header(&mut self, ui: &mut egui::Ui, ctx: &egui::Context, p: &Palette) {
        ui.horizontal(|ui| {
            ui.label(theme::ic(icon::WAVEFORM).size(22.0).color(Color32::from(p.accent)));
            ui.label(theme::strong("SmeggingTrack").size(16.0));
            ui.add_space(10.0);
            if ui.button((theme::ic(icon::FOLDER_OPEN), "Open song")).on_hover_text("WAV, MP3 or FLAC (Ctrl+O). You can also drop files on the window.").clicked() {
                self.pick_file(ctx);
            }
            if ui.button((theme::ic(icon::FILE_TEXT), "Load tab")).on_hover_text("Guitar Pro, MusicXML, MuseScore or text").clicked() {
                self.pick_tab();
            }
            let has_track: bool = self.track.is_some();
            ui.add_enabled_ui(has_track, |ui| {
                ui.menu_button((theme::ic(icon::EXPORT), "Export", theme::ic(icon::CARET_DOWN)), |ui| {
                    if ui.button((theme::ic(icon::FILE_AUDIO), "Backing track (current mix)…")).clicked() {
                        ui.close();
                        self.export_mix();
                    }
                    if ui.button((theme::ic(icon::FOLDER), "All stems…")).clicked() {
                        ui.close();
                        self.export_stems();
                    }
                })
                .response
                .on_disabled_hover_text("Open a song first");
            });
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui.button(theme::ic(icon::GEAR)).on_hover_text("Settings").clicked() {
                    self.open_settings();
                }
                let (sym, tip, other): (&str, &str, &str) =
                    if p.dark { (icon::SUN, "Light theme", "Light") } else { (icon::MOON, "Dark theme", "Dark") };
                if ui.button(theme::ic(sym)).on_hover_text(tip).clicked() {
                    self.appearance.theme = other.into();
                }
                let title: Option<String> = self.track.as_ref().map(|(i, _)| stem_of(i)).or_else(|| self.job.as_ref().map(|j| stem_of(&j.input)));
                if let Some(t) = title {
                    ui.add(egui::Label::new(theme::strong(t).size(15.0)).truncate());
                }
            });
        });
    }

    /// Separation progress.
    fn progress_bar(ui: &mut egui::Ui, job: &Job) {
        let (stage, progress): (String, f32) = {
            let s: MutexGuard<'_, Status> = job.status.lock().unwrap();
            (s.stage.clone(), s.progress)
        };
        theme::card(ui).show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.spinner();
                ui.label(theme::strong(stem_of(&job.input)));
                ui.weak(stage);
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui.button("Cancel").clicked() {
                        job.cancel.store(true, Ordering::Relaxed);
                    }
                    ui.add(ProgressBar::new(progress).show_percentage().desired_width(ui.available_width()));
                });
            });
        });
    }

    /// Bottom bar: play controls, position, master volume.
    fn transport(&mut self, ui: &mut egui::Ui, set: &StemSet, p: &Palette) {
        let playing: bool = self.mixer.playing.load(Ordering::Relaxed);
        let duration: f64 = set.duration_secs();
        let now: f64 = self.mixer.position_frames() as f64 / f64::from(SAMPLE_RATE);
        ui.horizontal(|ui| {
            let round = |t: RichText| Button::new(t).min_size(egui::vec2(38.0, 38.0)).corner_radius(19);
            let play: Button<'_> = Button::new(theme::ic(if playing { icon::PAUSE } else { icon::PLAY }).size(20.0).color(Color32::from(p.on_accent)))
                .fill(Color32::from(p.accent))
                .min_size(egui::vec2(46.0, 38.0))
                .corner_radius(19);
            if ui.add(play).on_hover_text("Play / pause (Space)").clicked() {
                self.toggle_play();
            }
            if ui.add(round(theme::ic(icon::STOP).size(18.0))).on_hover_text("Stop and rewind").clicked() {
                self.mixer.playing.store(false, Ordering::Relaxed);
                self.mixer.seek_frames(0);
            }
            let mut looping: bool = self.mixer.looping.load(Ordering::Relaxed);
            if ui.add(round(theme::ic(icon::REPEAT).size(18.0)).selected(looping)).on_hover_text("Loop").clicked() {
                looping = !looping;
                self.mixer.looping.store(looping, Ordering::Relaxed);
            }
            ui.add_space(6.0);
            ui.label(RichText::new(fmt_time(now)).monospace());
            let right_w: f32 = 300.0;
            ui.spacing_mut().slider_width = (ui.available_width() - right_w).max(120.0);
            let r: egui::Response = ui.add(Slider::new(&mut self.seek_pos, 0.0..=duration).show_value(false)).on_hover_text("Position");
            if r.dragged() {
                // keep the user's value while dragging
            } else if r.drag_stopped() || r.changed() {
                self.mixer.seek_frames((self.seek_pos * f64::from(SAMPLE_RATE)) as usize);
            } else {
                self.seek_pos = now;
            }
            ui.label(RichText::new(fmt_time(duration)).monospace().color(Color32::from(p.text_dim)));
            ui.add_space(10.0);
            ui.label(theme::ic(icon::SPEAKER_HIGH).size(16.0).color(Color32::from(p.text_dim)));
            ui.spacing_mut().slider_width = 90.0;
            let mut master: f32 = self.mixer.master.get();
            if ui.add(Slider::new(&mut master, 0.0..=1.5).show_value(false)).on_hover_text(format!("Master volume {:.0}%", master * 100.0)).changed() {
                self.mixer.master.set(master);
            }
            ui.toggle_value(&mut self.show_mixer, (theme::ic(icon::SLIDERS_HORIZONTAL), "Mixer")).on_hover_text("Show or hide the stem mixer");
        });
    }

    /// One card per stem, in one row so the notation keeps the full width.
    fn mixer_strip(&self, ui: &mut egui::Ui, p: &Palette) {
        let any_solo: bool = self.mixer.channels.iter().any(|c| c.solo.load(Ordering::Relaxed));
        ui.horizontal(|ui| {
            let presets_w: f32 = 104.0;
            let gap: f32 = ui.spacing().item_spacing.x;
            // Card = content + 2 × 8 margin + 2 × 1 border.
            let content_w: f32 = ((ui.available_width() - presets_w - gap * 6.0) / 6.0 - 18.0).max(110.0);
            for (i, (name, ch)) in STEM_NAMES.iter().zip(self.mixer.channels.iter()).enumerate() {
                let col: theme::Rgb = p.stems.get(i);
                let mute: bool = ch.mute.load(Ordering::Relaxed);
                let solo: bool = ch.solo.load(Ordering::Relaxed);
                let audible: bool = !mute && (!any_solo || solo);
                theme::card(ui).show(ui, |ui| {
                    ui.set_width(content_w);
                    ui.vertical(|ui| {
                    ui.spacing_mut().button_padding = egui::vec2(6.0, 2.0);
                    ui.spacing_mut().item_spacing.y = 4.0;
                    if !audible {
                        ui.multiply_opacity(0.45);
                    }
                    // Row 1: colour, name, M/S on the right. Row 2: volume across the card.
                    ui.horizontal(|ui| {
                        let (chip, _) = ui.allocate_exact_size(egui::vec2(4.0, 18.0), egui::Sense::hover());
                        ui.painter().rect_filled(chip, 2.0, Color32::from(col));
                        ui.label(theme::strong(capitalize(name)));
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            ui.spacing_mut().item_spacing.x = 3.0;
                            if toggle(ui, p, "S", solo, p.warning, "Solo") {
                                ch.solo.store(!solo, Ordering::Relaxed);
                            }
                            if toggle(ui, p, "M", mute, p.error, "Mute") {
                                ch.mute.store(!mute, Ordering::Relaxed);
                            }
                        });
                    });
                    // The handle overhangs the rail by its radius on both ends.
                    ui.spacing_mut().slider_width = (content_w - 14.0).max(40.0);
                    ui.spacing_mut().interact_size.y = 18.0;
                    let mut vol: f32 = ch.volume.get();
                    if ui.add(Slider::new(&mut vol, 0.0..=1.5).show_value(false)).on_hover_text(format!("{} volume {:.0}%", capitalize(name), vol * 100.0)).changed() {
                        ch.volume.set(vol);
                    }
                    });
                });
            }
            ui.menu_button(("Presets", theme::ic(icon::CARET_DOWN)), |ui| {
                if ui.button("Full mix").clicked() {
                    self.reset_channels();
                }
                for (i, name) in STEM_NAMES.iter().enumerate() {
                    if ui.button(format!("No {name}")).clicked() {
                        self.reset_channels();
                        self.mixer.channels[i].mute.store(true, Ordering::Relaxed);
                    }
                }
            });
        });
    }

    /// Transcription controls and tab view options, as two groups.
    fn tab_bar(&mut self, ui: &mut egui::Ui, p: &Palette) {
        ui.horizontal_wrapped(|ui| {
            theme::card(ui).show(ui, |ui| ui.horizontal(|ui| self.transcribe_group(ui, p)));
            theme::card(ui).show(ui, |ui| {
                ui.set_width(ui.available_width().max(200.0));
                ui.horizontal_wrapped(|ui| self.view_group(ui, p));
            });
        });
    }

    fn transcribe_group(&mut self, ui: &mut egui::Ui, p: &Palette) {
        ui.add_enabled_ui(self.transcription.is_none(), |ui| {
            ui.menu_button((theme::ic(icon::STACK), self.parts.summary(), theme::ic(icon::CARET_DOWN)), |ui| {
                for (i, name) in Parts::NAMES.iter().enumerate() {
                    ui.checkbox(&mut self.parts.0[i], *name);
                }
            })
            .response
            .on_hover_text("Parts to transcribe. Each is kept, so adding one later only runs that one.");
        });
        let mut tuning: Tuning = self.tuning;
        egui::ComboBox::from_id_salt("tuning")
            .selected_text((theme::ic(icon::GUITAR), tuning.name()))
            .width(112.0)
            .show_ui(ui, |ui| {
                for t in Tuning::all() {
                    ui.selectable_value(&mut tuning, t, t.label());
                }
            })
            .response
            .on_hover_text("Guitar and bass tuning; remembered per song");
        if tuning != self.tuning {
            self.set_tuning(tuning);
        }
        if let Some(job) = &self.transcription {
            let (stage, f): (String, f32) = {
                let st = job.status.lock().unwrap();
                (st.stage.clone(), st.progress)
            };
            ui.add(ProgressBar::new(f).desired_width(150.0).show_percentage());
            ui.label(RichText::new(stage).color(Color32::from(p.text_dim)));
            if ui.button("Cancel").clicked() {
                self.cancel_transcription();
            }
        } else if self.stopping.is_some() {
            ui.spinner();
            ui.weak("Stopping…");
        } else {
            let btn = ui
                .add_enabled(self.can_transcribe(), theme::primary(ui, Some(icon::MUSIC_NOTES), "Transcribe"))
                .on_hover_text(format!("Write a tab for {} from the stems with MuScriptor (replaces the current tab)", self.parts.summary().to_lowercase()))
                .on_disabled_hover_text(if self.parts.any() { "Open a song first" } else { "Pick at least one part" });
            if btn.clicked() {
                self.start_transcription();
            }
        }
    }

    fn view_group(&mut self, ui: &mut egui::Ui, p: &Palette) {
        ui.label(theme::ic(icon::FILE_TEXT).color(Color32::from(p.text_dim)));
        if self.tabs.doc.is_none() {
            ui.weak("No tab loaded");
            return;
        }
        let meta: String = match &self.tabs.doc {
            Some(TabDoc::Score(s)) => [s.artist.trim(), s.title.trim()].iter().filter(|x| !x.is_empty()).copied().collect::<Vec<&str>>().join(" – "),
            _ => String::new(),
        };
        let tip: String = if meta.is_empty() { self.tabs.name.clone() } else { format!("{}\n{meta}", self.tabs.name) };
        ui.scope(|ui| {
            ui.set_max_width(170.0);
            ui.add(egui::Label::new(theme::strong(&self.tabs.name)).truncate()).on_hover_text(tip);
        });
        if let Some(TabDoc::Score(s)) = &self.tabs.doc {
            ui.separator();
            let view: &mut TabView = &mut self.tabs.view;
            ui.menu_button((theme::ic(icon::EYE), format!("Show {}", view.tracks.len()), theme::ic(icon::CARET_DOWN)), |ui| {
                for (i, t) in s.tracks.iter().enumerate() {
                    let kind: &str = if matches!(t.kind, TrackKind::Drums) { " (drums)" } else { "" };
                    let mut on: bool = view.tracks.contains(&i);
                    if ui.checkbox(&mut on, format!("{}{kind}", t.name)).changed() {
                        if on {
                            view.tracks.push(i);
                            view.tracks.sort_unstable();
                        } else {
                            view.tracks.retain(|x| *x != i);
                        }
                    }
                }
            })
            .response
            .on_hover_text("Parts shown on the page");
            // Segmented Tab | Notation switch.
            ui.spacing_mut().item_spacing.x = 0.0;
            ui.selectable_value(&mut self.notation, false, "Tab").on_hover_text("Tablature");
            ui.selectable_value(&mut self.notation, true, "Notation").on_hover_text("Standard notation");
            ui.spacing_mut().item_spacing.x = 8.0;
            view.notation = self.notation;
            ui.toggle_value(&mut view.collapse, (theme::ic(icon::ARROWS_IN_LINE_HORIZONTAL), "Collapse")).on_hover_text("Show repeated bars once, with ×N");
            ui.toggle_value(&mut view.follow, "Follow").on_hover_text("Turn pages with playback");
            let r: egui::Response = ui
                .add(DragValue::new(&mut view.offset).speed(0.02).range(-60.0..=60.0).suffix(" s").fixed_decimals(2).prefix((theme::ic(icon::CROSSHAIR), "")))
                .on_hover_text("Offset: shift if the tab starts earlier or later than the recording (drag or type)");
            if r.changed() {
                self.save_offset();
            }
        }
        if ui.button(theme::ic(icon::X)).on_hover_text("Close tab").clicked() {
            self.tabs.doc = None;
            self.tabs.pending = None;
            if let Some(d) = &self.song_dir {
                saved_tabs(d).into_iter().for_each(|p| drop(std::fs::remove_file(p)));
            }
        }
    }

    /// Shown where the notation goes when there's none.
    fn empty_state(&mut self, ui: &mut egui::Ui, ctx: &egui::Context, p: &Palette) {
        let has_song: bool = self.job.is_some() || self.track.is_some();
        ui.vertical_centered(|ui| {
            ui.add_space((ui.available_height() * 0.16).max(16.0));
            ui.set_max_width(460.0);
            let big = |sym: &str| theme::ic(sym).size(52.0).color(Color32::from(p.accent));
            if !has_song {
                ui.label(big(icon::WAVEFORM));
                ui.add_space(6.0);
                ui.heading("Drop a song to start");
                ui.add(egui::Label::new(RichText::new("WAV, MP3 or FLAC. It's split into drums, bass, vocals, guitar, piano and other, so you can mute your part and play along.").color(Color32::from(p.text_dim))).wrap());
                ui.add_space(10.0);
                if ui.add(theme::primary(ui, Some(icon::FOLDER_OPEN), "Open song…").min_size(egui::vec2(160.0, 34.0))).clicked() {
                    self.pick_file(ctx);
                }
                self.recent.retain(|p| p.is_file());
                if !self.recent.is_empty() {
                    ui.add_space(22.0);
                    ui.label(RichText::new("Recent").color(Color32::from(p.text_dim)));
                    let mut pick: Option<PathBuf> = None;
                    theme::card(ui).show(ui, |ui| {
                        ui.set_width(ui.available_width());
                        for r in &self.recent {
                            let text = (theme::ic(icon::FILE_AUDIO), stem_of(r));
                            let b = ui.add(Button::new(text).frame(false).min_size(egui::vec2(ui.available_width(), 26.0)).right_text(""));
                            if b.on_hover_text(r.display().to_string()).clicked() {
                                pick = Some(r.clone());
                            }
                        }
                    });
                    if let Some(r) = pick {
                        self.open(r, ctx);
                    }
                }
            } else {
                ui.label(big(icon::MUSIC_NOTES));
                ui.add_space(6.0);
                ui.heading("No tab for this song yet");
                ui.add(
                    egui::Label::new(
                        RichText::new("Load a Guitar Pro, MusicXML, MuseScore or text tab, drop one on the window, or let MuScriptor write one from the stems.")
                            .color(Color32::from(p.text_dim)),
                    )
                    .wrap(),
                );
                ui.add_space(10.0);
                ui.horizontal(|ui| {
                    // Centre the two buttons.
                    let w: f32 = 140.0 + 190.0 + ui.spacing().item_spacing.x;
                    ui.add_space(((ui.available_width() - w) / 2.0).max(0.0));
                    if ui.add(Button::new((theme::ic(icon::FILE_TEXT), "Load tab…")).min_size(egui::vec2(140.0, 34.0))).clicked() {
                        self.pick_tab();
                    }
                    let label: String = format!("Transcribe {}", self.parts.summary().to_lowercase());
                    let btn = ui
                        .add_enabled(self.can_transcribe(), theme::primary(ui, Some(icon::MUSIC_NOTES), label).min_size(egui::vec2(190.0, 34.0)))
                        .on_disabled_hover_text("Available once the stems are ready");
                    if btn.clicked() {
                        self.start_transcription();
                    }
                });
            }
        });
    }

    /// Highlight the window while files are dragged over it.
    fn drop_overlay(ctx: &egui::Context, p: &Palette) {
        if ctx.input(|i| i.raw.hovered_files.is_empty()) {
            return;
        }
        let painter: egui::Painter = ctx.layer_painter(egui::LayerId::new(egui::Order::Foreground, egui::Id::unique("drop-overlay")));
        let rect: egui::Rect = ctx.content_rect().shrink(14.0);
        painter.rect_filled(ctx.content_rect(), 0.0, p.bg.alpha(0.88));
        painter.rect_stroke(rect, 14.0, egui::Stroke::new(2.5, Color32::from(p.accent)), egui::StrokeKind::Inside);
        painter.text(rect.center() - egui::vec2(0.0, 22.0), egui::Align2::CENTER_CENTER, icon::DOWNLOAD_SIMPLE, theme::icon_font(48.0), Color32::from(p.accent));
        painter.text(rect.center() + egui::vec2(0.0, 26.0), egui::Align2::CENTER_CENTER, "Drop to open: songs and tabs", egui::FontId::proportional(18.0), Color32::from(p.text));
    }

    fn reset_channels(&self) {
        for ch in &self.mixer.channels {
            ch.mute.store(false, Ordering::Relaxed);
            ch.solo.store(false, Ordering::Relaxed);
            ch.volume.set(1.0);
        }
    }
}

/// Small on/off button filled with `on_col` while on.
fn toggle(ui: &mut egui::Ui, p: &Palette, label: &str, on: bool, on_col: theme::Rgb, tip: &str) -> bool {
    let text: RichText = theme::strong(label).color(Color32::from(if on { on_col.text_on() } else { p.text_dim }));
    let mut b: Button<'_> = Button::new(text).min_size(egui::vec2(22.0, 20.0)).corner_radius(4);
    if on {
        b = b.fill(Color32::from(on_col));
    }
    ui.add(b).on_hover_text(tip).clicked()
}

impl eframe::App for App {
    fn save(&mut self, storage: &mut dyn eframe::Storage) {
        eframe::set_value(storage, AUDIO_KEY, &self.audio);
        eframe::set_value(storage, MODEL_KEY, &self.model);
        eframe::set_value(storage, PARTS_KEY, &self.parts);
        eframe::set_value(storage, NOTATION_KEY, &self.notation);
        eframe::set_value(storage, APPEARANCE_KEY, &self.appearance);
        eframe::set_value(storage, RECENT_KEY, &self.recent);
        eframe::set_value(storage, DEVICE_KEY, &self.device);
    }

    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        self.draw(ui);
    }
}

impl App {
    fn handle_keys(&mut self, ctx: &egui::Context) {
        if ctx.input_mut(|i| i.consume_key(egui::Modifiers::COMMAND, egui::Key::O)) {
            self.pick_file(ctx);
        }
        if ctx.egui_wants_keyboard_input() {
            return;
        }
        // Consume before widgets see them; a focused button would treat Space as a click.
        let key = |k: egui::Key| ctx.input_mut(|i| i.consume_key(egui::Modifiers::NONE, k));
        if key(egui::Key::Space) && self.track.is_some() {
            self.toggle_play();
        }
        if self.tabs.doc.is_some() {
            if key(egui::Key::PageDown) || key(egui::Key::ArrowRight) {
                self.tabs.view.turn(1);
            }
            if key(egui::Key::PageUp) || key(egui::Key::ArrowLeft) {
                self.tabs.view.turn(-1);
            }
        }
    }

    fn settings_dialog(&mut self, ctx: &egui::Context, audio_err: Option<&str>) {
        let action: Action = match &mut self.settings {
            None => return,
            Some(dlg) => {
                let view: SettingsView<'_> = SettingsView {
                    info: self.player.as_ref().ok().map(|p| &p.info),
                    audio_error: audio_err,
                    download: self.download.as_ref().map(|d| (d.size, *d.progress.lock().unwrap())),
                    themes: &self.themes,
                    appearance: &self.appearance,
                    device: self.device,
                    runtime: self.runtime.as_ref(),
                    last: crate::compute::last_separation(),
                };
                dlg.show(ctx, &view)
            }
        };
        match action {
            Action::None => {}
            Action::Audio(a) => {
                if a != self.audio || self.player.is_err() {
                    self.apply_audio(a);
                }
            }
            Action::Model(m) => self.model = m,
            Action::Device(d) => {
                self.device = d;
                crate::compute::set_preference(d);
            }
            Action::Appearance(a) => self.appearance = a,
            Action::ReloadThemes => {
                self.themes = Themes::load();
                self.applied = None;
                let n: usize = self.themes.list.len() - self.themes.builtin;
                match self.themes.errors.len() {
                    0 => self.toast(format!("Reloaded: {n} theme file{}", if n == 1 { "" } else { "s" }), Kind::Success),
                    e => self.toast(format!("{e} theme file{} could not be read; see Settings → Appearance", if e == 1 { "" } else { "s" }), Kind::Error),
                }
            }
            Action::SaveTheme => {
                let system_dark: Option<bool> = ctx.system_theme().map(|t| t == egui::Theme::Dark);
                let res: anyhow::Result<PathBuf> = theme::save_theme_file(&self.themes.resolve(&self.appearance, system_dark));
                match res {
                    Ok(path) => {
                        self.themes = Themes::load();
                        self.toast(format!("Saved {}. Edit it, then press Reload.", path.display()), Kind::Success);
                    }
                    Err(e) => self.toast(format!("Could not save the theme: {e:#}"), Kind::Error),
                }
            }
            Action::Download(size) => {
                if self.download.is_none() {
                    self.model.accepted = true;
                    self.download = Some(Download::spawn(size, ctx.clone()));
                }
            }
            Action::CancelDownload => {
                if let Some(d) = &self.download {
                    d.cancel.store(true, Ordering::Relaxed);
                }
            }
            Action::RemoveModel(size) => {
                if let Err(e) = size.remove() {
                    self.toast(format!("Could not remove the model: {e:#}"), Kind::Error);
                }
            }
            Action::Close => self.settings = None,
        }
    }

    pub fn draw(&mut self, ui: &mut egui::Ui) {
        let ctx: egui::Context = ui.ctx().clone();
        let p: Arc<Palette> = self.sync_theme(&ctx);
        self.poll_job();
        self.poll_download();
        self.poll_transcription();

        let dropped: Vec<PathBuf> = ctx.input(|i| i.raw.dropped_files.iter().map(|f| f.path().to_path_buf()).collect());
        for path in dropped {
            if is_tab_file(&path) {
                self.open_tab(&path);
            } else {
                self.open(path, &ctx);
            }
        }
        self.handle_keys(&ctx);

        let bar = |fill: theme::Rgb| egui::Frame::new().fill(Color32::from(fill)).inner_margin(egui::Margin::symmetric(12, 8));
        egui::Panel::top("header").frame(bar(p.surface)).show(ui, |ui| self.header(ui, &ctx, &p));

        let audio_err: Option<String> = self.audio_error();
        self.settings_dialog(&ctx, audio_err.as_deref());

        if let Some(job) = &self.job {
            egui::Panel::top("progress").frame(bar(p.bg)).show_separator_line(false).show(ui, |ui| Self::progress_bar(ui, job));
        } else if let Some((_, set)) = self.track.clone() {
            let r = egui::Panel::bottom("transport").frame(bar(p.surface)).show(ui, |ui| self.transport(ui, &set, &p));
            self.bottom_h = r.response.rect.height();
            if self.show_mixer {
                egui::Panel::top("mixer").frame(bar(p.bg)).show_separator_line(false).show(ui, |ui| self.mixer_strip(ui, &p));
            }
        }
        if self.track.is_none() {
            self.bottom_h = 0.0;
        }

        let has_song: bool = self.job.is_some() || self.track.is_some();
        if has_song || self.tabs.doc.is_some() {
            egui::Panel::top("tabbar").frame(bar(p.bg)).show(ui, |ui| self.tab_bar(ui, &p));
        }

        let page = egui::Frame::new().fill(Color32::from(p.paper)).inner_margin(egui::Margin::symmetric(14, 10));
        egui::CentralPanel::default().frame(page).show(ui, |ui| {
            if let Some(doc) = &self.tabs.doc {
                let secs: f64 = self.mixer.position_frames() as f64 / f64::from(SAMPLE_RATE);
                let playing: bool = self.mixer.playing.load(Ordering::Relaxed);
                self.tabs.view.show(ui, doc, secs, playing);
            } else {
                self.empty_state(ui, &ctx, &p);
            }
        });

        let pinned: Option<String> = audio_err.map(|e| format!("Audio output problem: {e}. Check Settings → Audio."));
        self.toasts.show(&ctx, pinned.as_deref(), self.bottom_h);
        Self::drop_overlay(&ctx, &p);

        if self.mixer.playing.load(Ordering::Relaxed) {
            ctx.request_repaint_after(std::time::Duration::from_millis(50));
        }
    }
}

#[cfg(test)]
#[path = "shots.rs"]
mod shots;

fn saved_tabs(dir: &Path) -> Vec<PathBuf> {
    TAB_EXT.iter().map(|e| dir.join(format!("tab.{e}"))).filter(|p| p.is_file()).collect()
}

fn stem_of(p: &Path) -> String {
    p.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default()
}

fn capitalize(s: &str) -> String {
    let mut c = s.chars();
    c.next().map(|f| f.to_uppercase().chain(c).collect()).unwrap_or_default()
}

fn fmt_time(secs: f64) -> String {
    let s: u64 = secs.max(0.0) as u64;
    format!("{}:{:02}", s / 60, s % 60)
}
