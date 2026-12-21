use crate::mixer::{Mixer, StemSet, SAMPLE_RATE, STEM_NAMES};
use crate::pipeline::{Job, Status};
use crate::player::{AudioSettings, Player};
use crate::settings::{Action, SettingsDialog};
use crate::store;
use crate::tab::load::{is_tab_file, TAB_EXT};
use crate::tab::search::{query_for, SITES};
use crate::tab::view::TabView;
use crate::tab::{TabDoc, TrackKind};
use crate::{decode, tab};
use eframe::egui::{self, Button, Color32, ComboBox, DragValue, Grid, ProgressBar, RichText, Slider, TextEdit};
use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;
use std::sync::{Arc, MutexGuard};

const AUDIO_KEY: &str = "audio_settings";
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
}

#[derive(Default)]
struct Tabs {
    query: String,
    doc: Option<TabDoc>,
    /// Loaded tab file not yet copied into the song dir.
    pending: Option<PathBuf>,
    name: String,
    view: TabView,
}

impl App {
    pub fn new(cc: &eframe::CreationContext<'_>, initial: Option<PathBuf>) -> Self {
        let audio: AudioSettings =
            cc.storage.and_then(|s| eframe::get_value(s, AUDIO_KEY)).unwrap_or_default();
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
        };
        if let Some(p) = initial {
            app.open(p, &cc.egui_ctx);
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
        self.tabs = Tabs { query: query_for(&path, decode::read_tags(&path)), ..Tabs::default() };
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
        // Default to the first stringed track.
        let track: usize = match &doc {
            TabDoc::Score(s) => s.tracks.iter().position(|t| matches!(t.kind, TrackKind::Strings(_))).unwrap_or(0),
            TabDoc::Text(_) => 0,
        };
        let offset: f32 = self.load_offset();
        self.tabs.view = TabView::new(track, offset);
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
                    self.track = Some((input, set));
                    self.seek_pos = 0.0;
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

    fn transport(&mut self, ui: &mut egui::Ui, set: &StemSet) {
        let playing: bool = self.mixer.playing.load(Ordering::Relaxed);
        let duration: f64 = set.duration_secs();
        ui.horizontal(|ui| {
            if ui.add(Button::new(if playing { "⏸ Pause" } else { "▶ Play" }).min_size(egui::vec2(80.0, 28.0))).clicked() {
                self.toggle_play();
            }
            if ui.add(Button::new("⏹ Stop").min_size(egui::vec2(70.0, 28.0))).clicked() {
                self.mixer.playing.store(false, Ordering::Relaxed);
                self.mixer.seek_frames(0);
            }
            let mut looping: bool = self.mixer.looping.load(Ordering::Relaxed);
            if ui.checkbox(&mut looping, "Loop").changed() {
                self.mixer.looping.store(looping, Ordering::Relaxed);
            }
            let mut master: f32 = self.mixer.master.get();
            if ui.add(Slider::new(&mut master, 0.0..=1.5).text("Master")).changed() {
                self.mixer.master.set(master);
            }
        });
        ui.horizontal(|ui| {
            let now: f64 = self.mixer.position_frames() as f64 / f64::from(SAMPLE_RATE);
            ui.label(format!("{} / {}", fmt_time(now), fmt_time(duration)));
            ui.spacing_mut().slider_width = (ui.available_width() - 10.0).max(100.0);
            let r: egui::Response = ui.add(Slider::new(&mut self.seek_pos, 0.0..=duration).show_value(false));
            if r.dragged() {
                // keep user value while dragging
            } else if r.drag_stopped() || r.changed() {
                self.mixer.seek_frames((self.seek_pos * f64::from(SAMPLE_RATE)) as usize);
            } else {
                self.seek_pos = now;
            }
        });
    }

    fn stem_grid(&self, ui: &mut egui::Ui) {
        Grid::new("stems").num_columns(4).spacing([16.0, 10.0]).striped(true).show(ui, |ui| {
            for (name, ch) in STEM_NAMES.iter().zip(self.mixer.channels.iter()) {
                ui.label(RichText::new(capitalize(name)).strong().size(16.0));
                let mut mute: bool = ch.mute.load(Ordering::Relaxed);
                let mute_btn: Button<'_> =
                    Button::new("M").selected(mute).fill(if mute { Color32::from_rgb(170, 60, 60) } else { Color32::TRANSPARENT });
                if ui.add(mute_btn.min_size(egui::vec2(32.0, 24.0))).on_hover_text("Mute").clicked() {
                    mute = !mute;
                    ch.mute.store(mute, Ordering::Relaxed);
                }
                let mut solo: bool = ch.solo.load(Ordering::Relaxed);
                let solo_btn: Button<'_> =
                    Button::new("S").selected(solo).fill(if solo { Color32::from_rgb(200, 160, 40) } else { Color32::TRANSPARENT });
                if ui.add(solo_btn.min_size(egui::vec2(32.0, 24.0))).on_hover_text("Solo").clicked() {
                    solo = !solo;
                    ch.solo.store(solo, Ordering::Relaxed);
                }
                let mut vol: f32 = ch.volume.get();
                if ui.add(Slider::new(&mut vol, 0.0..=1.5).text("Vol")).changed() {
                    ch.volume.set(vol);
                }
                ui.end_row();
            }
        });
        ui.add_space(6.0);
        ui.horizontal(|ui| {
            ui.label("Quick:");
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
    }

    fn tabs_section(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            ui.label("🔎 Find tabs:");
            ui.add(TextEdit::singleline(&mut self.tabs.query).desired_width(240.0).hint_text("Artist Title"));
            let q: String = self.tabs.query.trim().to_owned();
            for site in &SITES {
                if ui.add_enabled(!q.is_empty(), Button::new(site.label)).on_hover_text("Opens in your browser").clicked()
                    && let Err(e) = open::that_detached((site.url)(&q))
                {
                    self.message = Some((format!("Cannot open browser: {e}"), true));
                }
            }
        });
        ui.horizontal(|ui| {
            if ui.button("📄 Load tab file…").on_hover_text("Guitar Pro, MusicXML, MuseScore or text tab").clicked() {
                self.pick_tab();
            }
            if self.tabs.doc.is_none() {
                ui.weak("…or drop one onto the window.");
                return;
            }
            ui.label(RichText::new(&self.tabs.name).strong());
            if let Some(TabDoc::Score(s)) = &self.tabs.doc {
                let meta: String = [s.artist.trim(), s.title.trim()].iter().filter(|x| !x.is_empty()).copied().collect::<Vec<&str>>().join(" – ");
                if !meta.is_empty() {
                    ui.weak(meta);
                }
                let view: &mut TabView = &mut self.tabs.view;
                let label = |i: usize| -> String {
                    s.tracks.get(i).map_or_else(String::new, |t| {
                        let icon: &str = if matches!(t.kind, TrackKind::Drums) { "🥁" } else { "🎸" };
                        format!("{icon} {}", t.name)
                    })
                };
                ComboBox::from_id_salt("tab_track").width(200.0).selected_text(label(view.track)).show_ui(ui, |ui| {
                    for i in 0..s.tracks.len() {
                        ui.selectable_value(&mut view.track, i, label(i));
                    }
                });
                ui.checkbox(&mut view.follow, "Follow");
                let r: egui::Response = ui
                    .add(DragValue::new(&mut view.offset).speed(0.02).range(-60.0..=60.0).suffix(" s").fixed_decimals(2))
                    .on_hover_text("Tab offset: shift if the tab starts earlier/later than the recording");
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
        if let Some(doc) = &self.tabs.doc {
            ui.separator();
            let secs: f64 = self.mixer.position_frames() as f64 / f64::from(SAMPLE_RATE);
            let playing: bool = self.mixer.playing.load(Ordering::Relaxed);
            self.tabs.view.show(ui, doc, secs, playing);
        }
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
    }

    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx: egui::Context = ui.ctx().clone();
        self.poll_job();

        let dropped: Vec<PathBuf> = ctx.input(|i| i.raw.dropped_files.iter().map(|f| f.path().to_path_buf()).collect());
        for p in dropped {
            if is_tab_file(&p) {
                self.open_tab(&p);
            } else {
                self.open(p, &ctx);
            }
        }
        if self.track.is_some() && !ctx.egui_wants_keyboard_input() && ctx.input(|i| i.key_pressed(egui::Key::Space)) {
            self.toggle_play();
        }

        egui::Panel::top("toolbar").show(ui, |ui| {
            ui.horizontal(|ui| {
                if ui.button("📂 Open…").clicked() {
                    self.pick_file(&ctx);
                }
                let has_track: bool = self.track.is_some();
                if ui.add_enabled(has_track, Button::new("💾 Export backing track…")).clicked() {
                    self.export_mix();
                }
                if ui.add_enabled(has_track, Button::new("📁 Export stems…")).clicked() {
                    self.export_stems();
                }
                if ui.button("📄 Load tab…").clicked() {
                    self.pick_tab();
                }
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui.button("⚙ Settings").clicked() && self.settings.is_none() {
                        self.settings = Some(SettingsDialog::new(&self.audio));
                    }
                });
            });
        });

        let audio_err: Option<String> = self.audio_error();
        if let Some(dlg) = &mut self.settings {
            let info = self.player.as_ref().ok().map(|p| &p.info);
            match dlg.show(&ctx, info, audio_err.as_deref()) {
                Action::None => {}
                Action::Apply(a) => self.apply_audio(a),
                Action::Close => self.settings = None,
            }
        }

        egui::Panel::bottom("status").show(ui, |ui| match (&self.message, &audio_err) {
            (Some((m, err)), _) => {
                ui.colored_label(if *err { Color32::LIGHT_RED } else { Color32::LIGHT_GREEN }, m);
            }
            (None, Some(e)) => {
                ui.colored_label(Color32::LIGHT_RED, format!("Audio output problem: {e} (check ⚙ Settings)"));
            }
            (None, None) => {
                ui.label("Drop a song (WAV/MP3/FLAC) or a tab (GP/MusicXML/MuseScore/TXT) anywhere. Space = play/pause.");
            }
        });

        egui::CentralPanel::default().show(ui, |ui| {
            if let Some(job) = &self.job {
                let (stage, progress): (String, f32) = {
                    let s: MutexGuard<'_, Status> = job.status.lock().unwrap();
                    (s.stage.clone(), s.progress)
                };
                ui.heading(stem_of(&job.input));
                ui.add_space(8.0);
                ui.label(stage);
                ui.horizontal(|ui| {
                    ui.add(ProgressBar::new(progress).show_percentage().animate(true).desired_width(ui.available_width() - 80.0));
                    if ui.button("Cancel").clicked() {
                        job.cancel.store(true, Ordering::Relaxed);
                    }
                });
            } else if let Some((input, set)) = self.track.clone() {
                ui.heading(stem_of(&input));
                ui.add_space(8.0);
                self.transport(ui, &set);
                egui::CollapsingHeader::new("🎚 Mixer").default_open(true).show(ui, |ui| self.stem_grid(ui));
            } else if self.tabs.doc.is_none() {
                ui.centered_and_justified(|ui| {
                    ui.label(RichText::new("Open or drop an audio file to split it into stems").size(18.0));
                });
                return;
            }
            ui.separator();
            self.tabs_section(ui);
        });

        if self.mixer.playing.load(Ordering::Relaxed) {
            ctx.request_repaint_after(std::time::Duration::from_millis(50));
        }
    }
}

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
