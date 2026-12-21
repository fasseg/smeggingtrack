//! Audio settings dialog.

use crate::player::{self, AudioSettings, StreamInfo};
use eframe::egui::{self, Color32, ComboBox, Grid, RichText};

const BUFFER_SIZES: [u32; 6] = [128, 256, 512, 1024, 2048, 4096];

pub enum Action {
    None,
    Apply(AudioSettings),
    Close,
}

pub struct SettingsDialog {
    draft: AudioSettings,
    hosts: Vec<String>,
    devices: Result<Vec<(String, String)>, String>,
}

impl SettingsDialog {
    pub fn new(current: &AudioSettings) -> Self {
        let mut d: Self = Self { draft: current.clone(), hosts: player::host_names(), devices: Ok(Vec::new()) };
        d.refresh_devices();
        d
    }

    fn refresh_devices(&mut self) {
        self.devices = player::output_devices(self.draft.host.as_deref()).map_err(|e| e.to_string());
    }

    pub fn show(&mut self, ctx: &egui::Context, info: Option<&StreamInfo>, error: Option<&str>) -> Action {
        let mut action: Action = Action::None;
        let mut open: bool = true;
        egui::Window::new("⚙ Audio settings")
            .open(&mut open)
            .collapsible(false)
            .resizable(false)
            .default_width(460.0)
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
                ui.horizontal(|ui| {
                    if ui.button("Apply").clicked() {
                        action = Action::Apply(self.draft.clone());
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
}
