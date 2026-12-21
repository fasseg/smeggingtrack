use crate::mixer::{Mixer, StemSet, SAMPLE_RATE, STEM_NAMES};
use crate::muscriptor::{self, Download};
use crate::pipeline::{Job, Status};
use crate::player::{AudioSettings, Player};
use crate::settings::{Action, SettingsDialog};
use crate::store;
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
const AUDIO_EXT: [&str; 3] = ["wav", "mp3", "flac"];

pub struct App {
    mixer: Arc<Mixer>,
    player: Result<Player, String>,
    audio: AudioSettings,
    settings: Option<SettingsDialog>,
    job: Option<Job>,
    track: Option<(PathBuf, Arc<StemSet>)>,
    seek_pos: f64,
    message: Option<(String, bool)>,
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
        app
    }

    /// Songs and tab files are routed by extension.
    pub fn create(ctx: &egui::Context, audio: AudioSettings, files: Vec<PathBuf>) -> Self {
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
            message: None,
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
        self.message = None;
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
            Err(e) => self.message = Some((format!("Cannot read tab {}: {e:#}", path.display()), true)),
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
            Err(e) => self.message = Some((format!("Could not remember tab: {e}"), true)),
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
            self.message = Some(("Download the MuScriptor model in ⚙ Settings → Transcription first.".into(), true));
            self.open_settings();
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
            self.message = Some((format!("Could not remember the tuning: {e}"), true));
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
            self.message = Some(("The tuning applies to the next 🎼 Transcribe.".into(), false));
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
                    self.message = Some(("Transcription loaded. It's a draft: check it against the recording.".into(), false));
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
            Err(e) => self.message = Some((format!("Transcription failed: {e:#}"), true)),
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
                self.message = Some(("MuScriptor model installed. Use 🎼 Transcribe on a loaded song.".into(), false));
            }
            Err(e) if e == "cancelled" => {}
            Err(e) => self.message = Some((format!("Model download failed: {e}"), true)),
        }
    }

    fn open_settings(&mut self) {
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
                    self.track = Some((input, set));
                    self.seek_pos = 0.0;
                    self.tuning = transcribe::load_tuning(&dir);
                    self.song_dir = Some(dir);
                    if self.tabs.pending.is_some() {
                        self.persist_tab();
                        self.save_offset();
                    } else if self.tabs.doc.is_none() {
                        self.restore_tab();
                    }
                }
                Err(e) if e.to_string() == "cancelled" => {}
                Err(e) => self.message = Some((format!("Failed: {e:#}"), true)),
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
        self.message = Some(match store::export_mix(&out, set, &self.mixer.gains()) {
            Ok(()) => (format!("Exported {}", out.display()), false),
            Err(e) => (format!("Export failed: {e:#}"), true),
        });
    }

    fn export_stems(&mut self) {
        let Some((input, set)) = &self.track else { return };
        let Some(dir) = rfd::FileDialog::new().pick_folder() else { return };
        let dir: PathBuf = dir.join(format!("{} - stems", stem_of(input)));
        self.message = Some(match store::save_stems(&dir, set) {
            Ok(()) => (format!("Stems written to {}", dir.display()), false),
            Err(e) => (format!("Export failed: {e:#}"), true),
        });
    }

    fn toggle_play(&self) {
        let p: &std::sync::atomic::AtomicBool = &self.mixer.playing;
        p.store(!p.load(Ordering::Relaxed), Ordering::Relaxed);
    }

    fn transport(&mut self, ui: &mut egui::Ui, input: &Path, set: &StemSet) {
        let playing: bool = self.mixer.playing.load(Ordering::Relaxed);
        let duration: f64 = set.duration_secs();
        let now: f64 = self.mixer.position_frames() as f64 / f64::from(SAMPLE_RATE);
        ui.horizontal(|ui| {
            ui.label(RichText::new(stem_of(input)).strong().size(15.0));
            ui.separator();
            if ui.add(Button::new(if playing { "⏸" } else { "▶" }).min_size(egui::vec2(34.0, 26.0))).on_hover_text("Play/pause (Space)").clicked() {
                self.toggle_play();
            }
            if ui.add(Button::new("⏹").min_size(egui::vec2(34.0, 26.0))).on_hover_text("Stop").clicked() {
                self.mixer.playing.store(false, Ordering::Relaxed);
                self.mixer.seek_frames(0);
            }
            let mut looping: bool = self.mixer.looping.load(Ordering::Relaxed);
            if ui.toggle_value(&mut looping, "🔁").on_hover_text("Loop").changed() {
                self.mixer.looping.store(looping, Ordering::Relaxed);
            }
            ui.label(RichText::new(format!("{} / {}", fmt_time(now), fmt_time(duration))).monospace());
            let right_w: f32 = 260.0;
            ui.spacing_mut().slider_width = (ui.available_width() - right_w).max(120.0);
            let r: egui::Response = ui.add(Slider::new(&mut self.seek_pos, 0.0..=duration).show_value(false));
            if r.dragged() {
                // keep user value while dragging
            } else if r.drag_stopped() || r.changed() {
                self.mixer.seek_frames((self.seek_pos * f64::from(SAMPLE_RATE)) as usize);
            } else {
                self.seek_pos = now;
            }
            ui.spacing_mut().slider_width = 90.0;
            let mut master: f32 = self.mixer.master.get();
            if ui.add(Slider::new(&mut master, 0.0..=1.5).text("Master").show_value(false)).changed() {
                self.mixer.master.set(master);
            }
            ui.toggle_value(&mut self.show_mixer, "🔊 Mixer");
        });
    }

    /// Compact one-row channel strip.
    fn mixer_strip(&self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            // Six strips + preset menu in one row.
            ui.spacing_mut().slider_width = ((ui.available_width() - 90.0) / 6.0 - 130.0).clamp(30.0, 140.0);
            for (name, ch) in STEM_NAMES.iter().zip(self.mixer.channels.iter()) {
                egui::Frame::group(ui.style()).inner_margin(4.0).show(ui, |ui| {
                    ui.label(RichText::new(capitalize(name)).strong());
                    let mut mute: bool = ch.mute.load(Ordering::Relaxed);
                    let mute_btn: Button<'_> =
                        Button::new("M").selected(mute).fill(if mute { Color32::from_rgb(170, 60, 60) } else { Color32::TRANSPARENT });
                    if ui.add(mute_btn.min_size(egui::vec2(22.0, 20.0))).on_hover_text("Mute").clicked() {
                        mute = !mute;
                        ch.mute.store(mute, Ordering::Relaxed);
                    }
                    let mut solo: bool = ch.solo.load(Ordering::Relaxed);
                    let solo_btn: Button<'_> =
                        Button::new("S").selected(solo).fill(if solo { Color32::from_rgb(200, 160, 40) } else { Color32::TRANSPARENT });
                    if ui.add(solo_btn.min_size(egui::vec2(22.0, 20.0))).on_hover_text("Solo").clicked() {
                        solo = !solo;
                        ch.solo.store(solo, Ordering::Relaxed);
                    }
                    let mut vol: f32 = ch.volume.get();
                    if ui.add(Slider::new(&mut vol, 0.0..=1.5).show_value(false)).on_hover_text(format!("{:.0}%", vol * 100.0)).changed() {
                        ch.volume.set(vol);
                    }
                });
            }
            ui.menu_button("Preset", |ui| {
                if ui.selectable_label(false, "Full mix").clicked() {
                    self.reset_channels();
                }
                for (i, name) in STEM_NAMES.iter().enumerate() {
                    if ui.selectable_label(false, format!("No {name}")).clicked() {
                        self.reset_channels();
                        self.mixer.channels[i].mute.store(true, Ordering::Relaxed);
                    }
                }
            });
        });
    }

    fn tab_bar(&mut self, ui: &mut egui::Ui) {
        ui.horizontal_wrapped(|ui| {
            ui.add_enabled_ui(self.transcription.is_none(), |ui| {
                ui.menu_button(format!("Transcribe: {}", self.parts.summary()), |ui| {
                    for (i, name) in Parts::NAMES.iter().enumerate() {
                        ui.checkbox(&mut self.parts.0[i], *name);
                    }
                })
                .response
                .on_hover_text("Stems 🎼 Transcribe runs through the model; each part is kept, so adding one later only runs that one");
            });
            let can: bool = self.track.is_some() && self.transcription.is_none() && self.stopping.is_none() && self.parts.any();
            let btn = ui
                .add_enabled(can, Button::new("🎼 Transcribe").small())
                .on_hover_text(format!("Write a tab for {} from the stems with MuScriptor (replaces the current tab)", self.parts.summary().to_lowercase()))
                .on_disabled_hover_text(if self.parts.any() { "Open a song first" } else { "Pick at least one part" });
            if btn.clicked() {
                self.start_transcription();
            }
            let mut tuning: Tuning = self.tuning;
            egui::ComboBox::from_id_salt("tuning")
                .selected_text(format!("Tuning: {}", tuning.name()))
                .width(150.0)
                .show_ui(ui, |ui| {
                    for t in Tuning::all() {
                        ui.selectable_value(&mut tuning, t, t.label());
                    }
                })
                .response
                .on_hover_text("Guitar and bass tuning for 🎼 Transcribe; remembered per song");
            if tuning != self.tuning {
                self.set_tuning(tuning);
            }
            if let Some(job) = &self.transcription {
                let (stage, p): (String, f32) = {
                    let st = job.status.lock().unwrap();
                    (st.stage.clone(), st.progress)
                };
                ui.add(ProgressBar::new(p).desired_width(160.0).show_percentage());
                ui.weak(stage);
                if ui.small_button("Cancel").clicked() {
                    self.cancel_transcription();
                }
            } else if self.stopping.is_some() {
                ui.spinner();
                ui.weak("Stopping…");
            }
            ui.separator();
            ui.label("📄 Tab:");
            if self.tabs.doc.is_none() {
                ui.weak("none – drop a tab file here.");
                return;
            }
            ui.separator();
            ui.label(RichText::new(&self.tabs.name).strong());
            if let Some(TabDoc::Score(s)) = &self.tabs.doc {
                let meta: String = [s.artist.trim(), s.title.trim()].iter().filter(|x| !x.is_empty()).copied().collect::<Vec<&str>>().join(" – ");
                if !meta.is_empty() {
                    ui.weak(meta);
                }
                let view: &mut TabView = &mut self.tabs.view;
                ui.menu_button(format!("Parts ({})", view.tracks.len()), |ui| {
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
                });
                ui.selectable_value(&mut self.notation, false, "Tab").on_hover_text("Show tablature");
                ui.selectable_value(&mut self.notation, true, "Notation").on_hover_text("Show standard notation");
                view.notation = self.notation;
                ui.checkbox(&mut view.collapse, "Collapse repeats");
                ui.checkbox(&mut view.follow, "Follow");
                let r: egui::Response = ui
                    .add(DragValue::new(&mut view.offset).speed(0.02).range(-60.0..=60.0).suffix(" s").fixed_decimals(2).prefix("Offset "))
                    .on_hover_text("Shift if the tab starts earlier/later than the recording");
                if r.changed() {
                    self.save_offset();
                }
            }
            if ui.small_button("✖").on_hover_text("Close tab").clicked() {
                self.tabs.doc = None;
                self.tabs.pending = None;
                if let Some(d) = &self.song_dir {
                    saved_tabs(d).into_iter().for_each(|p| drop(std::fs::remove_file(p)));
                }
            }
        });
    }

    fn reset_channels(&self) {
        for ch in &self.mixer.channels {
            ch.mute.store(false, Ordering::Relaxed);
            ch.solo.store(false, Ordering::Relaxed);
            ch.volume.set(1.0);
        }
    }
}

impl eframe::App for App {
    fn save(&mut self, storage: &mut dyn eframe::Storage) {
        eframe::set_value(storage, AUDIO_KEY, &self.audio);
        eframe::set_value(storage, MODEL_KEY, &self.model);
        eframe::set_value(storage, PARTS_KEY, &self.parts);
        eframe::set_value(storage, NOTATION_KEY, &self.notation);
    }

    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        self.draw(ui);
    }
}

impl App {
    fn handle_keys(&mut self, ctx: &egui::Context) {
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

    pub fn draw(&mut self, ui: &mut egui::Ui) {
        let ctx: egui::Context = ui.ctx().clone();
        self.poll_job();
        self.poll_download();
        self.poll_transcription();

        let dropped: Vec<PathBuf> = ctx.input(|i| i.raw.dropped_files.iter().map(|f| f.path().to_path_buf()).collect());
        for p in dropped {
            if is_tab_file(&p) {
                self.open_tab(&p);
            } else {
                self.open(p, &ctx);
            }
        }
        self.handle_keys(&ctx);

        egui::Panel::top("toolbar").show(ui, |ui| {
            ui.horizontal(|ui| {
                if ui.button("📂 Open song…").clicked() {
                    self.pick_file(&ctx);
                }
                if ui.button("📄 Load tab…").clicked() {
                    self.pick_tab();
                }
                let has_track: bool = self.track.is_some();
                if ui.add_enabled(has_track, Button::new("💾 Export backing track…")).clicked() {
                    self.export_mix();
                }
                if ui.add_enabled(has_track, Button::new("📁 Export stems…")).clicked() {
                    self.export_stems();
                }
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui.button("⚙ Settings").clicked() {
                        self.open_settings();
                    }
                });
            });
        });

        let audio_err: Option<String> = self.audio_error();
        if let Some(dlg) = &mut self.settings {
            let info = self.player.as_ref().ok().map(|p| &p.info);
            let dl: Option<(muscriptor::Size, f32)> = self.download.as_ref().map(|d| (d.size, *d.progress.lock().unwrap()));
            match dlg.show(&ctx, info, audio_err.as_deref(), dl) {
                Action::None => {}
                Action::Apply(a, m) => {
                    if a != self.audio || self.player.is_err() {
                        self.apply_audio(a);
                    }
                    self.model = m;
                }
                Action::Model(m) => self.model = m,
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
                        self.message = Some((format!("Could not remove the model: {e:#}"), true));
                    }
                }
                Action::Close => self.settings = None,
            }
        }

        egui::Panel::bottom("status").show(ui, |ui| {
            if let Some(e) = &audio_err {
                ui.colored_label(Color32::LIGHT_RED, format!("Audio output problem: {e} (check ⚙ Settings)"));
            }
            if let Some((m, err)) = &self.message {
                ui.colored_label(if *err { Color32::LIGHT_RED } else { Color32::LIGHT_GREEN }, m);
            } else if audio_err.is_none() {
                ui.label("Drop a song (WAV/MP3/FLAC) or a tab (GP/MusicXML/MuseScore/TXT) anywhere, or 🎼 Transcribe one. Space = play/pause, PgUp/PgDn = turn page.");
            }
        });

        if let Some(job) = &self.job {
            let (stage, progress): (String, f32) = {
                let s: MutexGuard<'_, Status> = job.status.lock().unwrap();
                (s.stage.clone(), s.progress)
            };
            let cancel: Arc<std::sync::atomic::AtomicBool> = job.cancel.clone();
            let title: String = stem_of(&job.input);
            egui::Panel::top("progress").show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.label(RichText::new(title).strong().size(15.0));
                    ui.label(stage);
                    ui.add(ProgressBar::new(progress).show_percentage().animate(true).desired_width(ui.available_width() - 80.0));
                    if ui.button("Cancel").clicked() {
                        cancel.store(true, Ordering::Relaxed);
                    }
                });
            });
        } else if let Some((input, set)) = self.track.clone() {
            egui::Panel::top("transport").show(ui, |ui| self.transport(ui, &input, &set));
            if self.show_mixer {
                egui::Panel::top("mixer").show(ui, |ui| self.mixer_strip(ui));
            }
        }

        let busy: bool = self.job.is_some() || self.track.is_some() || self.tabs.doc.is_some();
        if busy {
            egui::Panel::top("tabbar").show(ui, |ui| self.tab_bar(ui));
        }

        egui::CentralPanel::default().show(ui, |ui| {
            if let Some(doc) = &self.tabs.doc {
                let secs: f64 = self.mixer.position_frames() as f64 / f64::from(SAMPLE_RATE);
                let playing: bool = self.mixer.playing.load(Ordering::Relaxed);
                self.tabs.view.show(ui, doc, secs, playing);
            } else {
                ui.centered_and_justified(|ui| {
                    let hint: &str = if busy {
                        "Load or drop a tab file (Guitar Pro, MusicXML, MuseScore, text), or press 🎼 Transcribe, to see the notation here."
                    } else {
                        "Open or drop an audio file to split it into stems."
                    };
                    ui.label(RichText::new(hint).size(17.0));
                });
            }
        });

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
