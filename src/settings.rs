//! Audio settings dialog.

use crate::finder::{self, FinderConfig};
use crate::player::{self, AudioSettings, StreamInfo};
use std::sync::{Arc, Mutex};
use eframe::egui::{self, Color32, ComboBox, Grid, RichText, TextEdit};

const BUFFER_SIZES: [u32; 6] = [128, 256, 512, 1024, 2048, 4096];

pub enum Action {
    None,
    Apply(AudioSettings, FinderConfig),
    Close,
}

type Pending<T> = Arc<Mutex<Option<Result<T, String>>>>;

/// Run a blocking network call off the UI thread.
fn background<T: Send + 'static>(ctx: &egui::Context, f: impl FnOnce() -> anyhow::Result<T> + Send + 'static) -> Pending<T> {
    let slot: Pending<T> = Arc::new(Mutex::new(None));
    let (out, ctx) = (slot.clone(), ctx.clone());
    std::thread::spawn(move || {
        *out.lock().unwrap() = Some(f().map_err(|e| format!("{e:#}")));
        ctx.request_repaint();
    });
    slot
}

pub struct SettingsDialog {
    draft: AudioSettings,
    finder: FinderConfig,
    models: Option<Pending<Vec<String>>>,
    model_list: Vec<String>,
    test: Option<Pending<String>>,
    hosts: Vec<String>,
    devices: Result<Vec<(String, String)>, String>,
}

impl SettingsDialog {
    pub fn new(current: &AudioSettings, finder: &FinderConfig) -> Self {
        let mut d: Self = Self {
            draft: current.clone(),
            finder: finder.clone(),
            models: None,
            model_list: Vec::new(),
            test: None,
            hosts: player::host_names(),
            devices: Ok(Vec::new()),
        };
        d.refresh_devices();
        d
    }

    fn refresh_devices(&mut self) {
        self.devices = player::output_devices(self.draft.host.as_deref()).map_err(|e| e.to_string());
    }

    pub fn show(&mut self, ctx: &egui::Context, info: Option<&StreamInfo>, error: Option<&str>) -> Action {
        let mut action: Action = Action::None;
        let mut open: bool = true;
        egui::Window::new("⚙ Settings")
            .open(&mut open)
            .collapsible(false)
            .resizable(false)
            .default_width(460.0)
            .pivot(egui::Align2::CENTER_CENTER)
            .default_pos(ctx.content_rect().center())
            .show(ctx, |ui| {
                Grid::new("audio_settings").num_columns(2).spacing([12.0, 8.0]).show(ui, |ui| {
                    ui.label("Audio system");
                    let host_label: String = self.draft.host.clone().unwrap_or_else(|| "System default".into());
                    let mut host_changed: bool = false;
                    ComboBox::from_id_salt("host").width(300.0).selected_text(host_label).show_ui(ui, |ui| {
                        host_changed |= ui.selectable_value(&mut self.draft.host, None, "System default").changed();
                        for h in &self.hosts {
                            host_changed |= ui.selectable_value(&mut self.draft.host, Some(h.clone()), h).changed();
                        }
                    });
                    if host_changed {
                        self.draft.device = None;
                        self.refresh_devices();
                    }
                    ui.end_row();

                    ui.label("Output device");
                    ui.horizontal(|ui| {
                        let devices: &[(String, String)] = self.devices.as_deref().unwrap_or(&[]);
                        let dev_label: String = match &self.draft.device {
                            None => "System default".into(),
                            Some(id) => devices
                                .iter()
                                .find(|(i, _)| i == id)
                                .map(|(_, n)| n.clone())
                                .unwrap_or_else(|| format!("{id} (not found)")),
                        };
                        ComboBox::from_id_salt("device").width(240.0).selected_text(dev_label).show_ui(ui, |ui| {
                            ui.selectable_value(&mut self.draft.device, None, "System default");
                            for (id, name) in devices {
                                ui.selectable_value(&mut self.draft.device, Some(id.clone()), name)
                                    .on_hover_text(id);
                            }
                        });
                        if ui.button("🔄").on_hover_text("Rescan devices").clicked() {
                            self.refresh_devices();
                        }
                    });
                    ui.end_row();

                    ui.label("Buffer size");
                    let buf_label: String =
                        self.draft.buffer_frames.map_or_else(|| "Default".into(), |n| format!("{n} frames"));
                    ComboBox::from_id_salt("buffer").width(300.0).selected_text(buf_label).show_ui(ui, |ui| {
                        ui.selectable_value(&mut self.draft.buffer_frames, None, "Default");
                        for n in BUFFER_SIZES {
                            ui.selectable_value(&mut self.draft.buffer_frames, Some(n), format!("{n} frames"));
                        }
                    });
                    ui.end_row();
                });

                if let Err(e) = &self.devices {
                    ui.colored_label(Color32::LIGHT_RED, format!("Cannot list devices: {e}"));
                }

                ui.separator();
                ui.label(RichText::new("Active output").strong());
                match (info, error) {
                    (_, Some(e)) => {
                        ui.colored_label(Color32::LIGHT_RED, e);
                    }
                    (Some(i), None) => {
                        ui.label(format!("{} · {}", i.host, i.device));
                        ui.label(format!(
                            "{} Hz · {} ch · {} · buffer {}",
                            i.sample_rate, i.channels, i.format, i.buffer
                        ));
                        if i.fell_back {
                            ui.colored_label(Color32::YELLOW, "Saved device not found – using default.");
                        }
                    }
                    (None, None) => {
                        ui.label("none");
                    }
                }

                ui.separator();
                self.finder_section(ui);

                ui.separator();
                ui.horizontal(|ui| {
                    if ui.button("Apply").clicked() {
                        action = Action::Apply(self.draft.clone(), self.finder.clone());
                    }
                    if ui.button("Close").clicked() {
                        action = Action::Close;
                    }
                });
            });
        if !open {
            action = Action::Close;
        }
        action
    }

    fn finder_section(&mut self, ui: &mut egui::Ui) {
        ui.label(RichText::new("Tab finder (local model)").strong());
        ui.weak("Ranks web results with a local LLM and downloads only from sites whose robots.txt allows it.");
        if let Some(Some(res)) = self.models.as_ref().map(|p| p.lock().unwrap().take()) {
            match res {
                Ok(m) => self.model_list = m,
                Err(e) => self.model_list = vec![format!("⚠ {e}")],
            }
            self.models = None;
        }
        Grid::new("finder_settings").num_columns(2).spacing([12.0, 8.0]).show(ui, |ui| {
            ui.label("LLM endpoint");
            ui.add(TextEdit::singleline(&mut self.finder.llm_url).desired_width(300.0).hint_text("http://localhost:11434/v1"))
                .on_hover_text("OpenAI-compatible API: Ollama, llama.cpp server, LM Studio…");
            ui.end_row();

            ui.label("Model");
            ui.horizontal(|ui| {
                ui.add(TextEdit::singleline(&mut self.finder.llm_model).desired_width(200.0).hint_text("e.g. qwen3:8b"));
                let list: Vec<String> = self.model_list.clone();
                ComboBox::from_id_salt("models").width(24.0).selected_text("").show_ui(ui, |ui| {
                    for m in list.iter().filter(|m| !m.starts_with('⚠')) {
                        ui.selectable_value(&mut self.finder.llm_model, m.clone(), m);
                    }
                });
                if ui.button("🔄").on_hover_text("Fetch installed models").clicked() && self.models.is_none() {
                    let url: String = self.finder.llm_url.clone();
                    self.models = Some(background(ui.ctx(), move || finder::list_models(&url)));
                }
                if self.models.is_some() {
                    ui.spinner();
                }
            });
            ui.end_row();

            ui.label("Search (SearXNG)");
            ui.add(TextEdit::singleline(&mut self.finder.search_url).desired_width(300.0).hint_text("http://localhost:8888"))
                .on_hover_text("Needs `formats: [html, json]` in SearXNG's settings.yml");
            ui.end_row();
        });
        if let Some(err) = self.model_list.iter().find(|m| m.starts_with('⚠')) {
            ui.colored_label(Color32::LIGHT_RED, err);
        }
        ui.horizontal(|ui| {
            if ui.button("Test connection").clicked() {
                let cfg: FinderConfig = self.finder.clone();
                self.test = Some(background(ui.ctx(), move || finder::check(&cfg)));
            }
            if let Some(t) = &self.test {
                match &*t.lock().unwrap() {
                    None => {
                        ui.spinner();
                    }
                    Some(Ok(msg)) => {
                        ui.colored_label(Color32::LIGHT_GREEN, msg);
                    }
                    Some(Err(e)) => {
                        ui.colored_label(Color32::LIGHT_RED, e);
                    }
                }
            }
        });
    }
}
