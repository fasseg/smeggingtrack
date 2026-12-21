//! Settings dialog: audio output and the optional MuScriptor transcription model.

use crate::muscriptor::model::Decoding;
use crate::muscriptor::{self, Size};
use crate::transcribe::Source;
use crate::player::{self, AudioSettings, StreamInfo};
use eframe::egui::{self, Color32, ComboBox, Grid, ProgressBar, RichText, Slider};

const BUFFER_SIZES: [u32; 6] = [128, 256, 512, 1024, 2048, 4096];

pub enum Action {
    None,
    Apply(AudioSettings, muscriptor::Settings),
    /// Transcription settings changed; they take effect at once (no Apply needed).
    Model(muscriptor::Settings),
    Download(Size),
    CancelDownload,
    RemoveModel(Size),
    Close,
}

pub struct SettingsDialog {
    draft: AudioSettings,
    model: muscriptor::Settings,
    hosts: Vec<String>,
    devices: Result<Vec<(String, String)>, String>,
}

impl SettingsDialog {
    pub fn new(current: &AudioSettings, model: &muscriptor::Settings) -> Self {
        let mut d: Self = Self {
            draft: current.clone(),
            model: model.clone(),
            hosts: player::host_names(),
            devices: Ok(Vec::new()),
        };
        d.refresh_devices();
        d
    }

    fn refresh_devices(&mut self) {
        self.devices = player::output_devices(self.draft.host.as_deref()).map_err(|e| e.to_string());
    }

    /// The app changed the transcription settings itself (e.g. a finished download).
    pub fn set_model(&mut self, model: &muscriptor::Settings) {
        self.model = model.clone();
    }

    /// `download`: size and progress of a running model download.
    pub fn show(&mut self, ctx: &egui::Context, info: Option<&StreamInfo>, error: Option<&str>, download: Option<(Size, f32)>) -> Action {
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
                let before: muscriptor::Settings = self.model.clone();
                self.model_section(ui, download, &mut action);
                if self.model != before && matches!(action, Action::None) {
                    action = Action::Model(self.model.clone());
                }

                ui.separator();
                ui.horizontal(|ui| {
                    if ui.button("Apply").clicked() {
                        action = Action::Apply(self.draft.clone(), self.model.clone());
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

    fn model_section(&mut self, ui: &mut egui::Ui, download: Option<(Size, f32)>, action: &mut Action) {
        ui.label(RichText::new("Transcription (MuScriptor, optional)").strong());
        ui.weak("Turns the guitar, bass and drum stems into a Guitar Pro tab. Runs locally; the model is a one-time download.");
        Grid::new("model_settings").num_columns(2).spacing([12.0, 8.0]).show(ui, |ui| {
            ui.label("Model");
            ComboBox::from_id_salt("model_size").width(300.0).selected_text(self.model.size.label()).show_ui(ui, |ui| {
                for s in Size::ALL {
                    let mark: &str = if s.installed() { "  ✔" } else { "" };
                    ui.selectable_value(&mut self.model.size, s, format!("{}{mark}", s.label()));
                }
            });
            ui.end_row();

            ui.label("Status");
            let size: Size = self.model.size;
            ui.horizontal(|ui| match download {
                Some((s, p)) => {
                    ui.add(ProgressBar::new(p).show_percentage().desired_width(200.0));
                    ui.weak(s.label());
                    if ui.button("Cancel").clicked() {
                        *action = Action::CancelDownload;
                    }
                }
                None if size.installed() => {
                    ui.colored_label(Color32::LIGHT_GREEN, "✔ Installed");
                    if size.exported() {
                        ui.weak("local export, beams decode together");
                    }
                    if ui.small_button("🗑 Remove").clicked() {
                        *action = Action::RemoveModel(size);
                    }
                }
                None if !size.downloadable() => {
                    ui.vertical(|ui| {
                        ui.weak("Not installed. Not hosted as ONNX: export it with tools/muscriptor-export.sh large");
                        ui.weak("(needs a Hugging Face account), then reopen Settings. Files go in:");
                        let dir: String = size.dir().map(|d| d.display().to_string()).unwrap_or_default();
                        ui.label(RichText::new(dir).monospace().small());
                    });
                }
                None => {
                    ui.weak("Not downloaded");
                    let btn = ui
                        .add_enabled(self.model.accepted, egui::Button::new("⬇ Download"))
                        .on_disabled_hover_text("Accept the license terms below first");
                    if btn.clicked() {
                        *action = Action::Download(size);
                    }
                }
            });
            ui.end_row();

            ui.label("Listen to");
            ComboBox::from_id_salt("model_source").width(300.0).selected_text(self.model.source.label()).show_ui(ui, |ui| {
                for s in Source::ALL {
                    ui.selectable_value(&mut self.model.source, s, s.label());
                }
            })
            .response
            .on_hover_text(
                "What the model hears for each part. Separated stems can be smeared by the separation; \
                 the full song is what MuScriptor was trained on, with the part picked by instrument conditioning.",
            );
            ui.end_row();

            let size: Size = self.model.size;
            let dec: &mut Decoding = &mut self.model.decoding;
            ui.label("Beam size");
            ui.add(Slider::new(&mut dec.beam, 1..=Decoding::MAX_BEAM))
                .on_hover_text("Beam search: keeps several candidate transcriptions instead of the first guess. 1 = greedy (fastest).");
            ui.end_row();

            ui.label("Guidance (CFG)");
            ui.add(Slider::new(&mut dec.cfg, 1.0..=Decoding::MAX_CFG).step_by(0.1).fixed_decimals(1)).on_hover_text(
                "Classifier-free guidance: above 1 the model sticks harder to the requested instrument, \
                 so other instruments leak in less. 1 = off. Try 1.5–3.",
            );
            ui.end_row();

            ui.label("");
            let cost: usize = dec.cost();
            // A busy 5 s chunk: ~505 prefix frames + ~500 tokens.
            let gb: f64 = dec.peak_bytes(size, 1000) as f64 / 1e9;
            ui.vertical(|ui| {
                ui.weak(if cost == 1 { "Decoding speed: normal".to_owned() } else { format!("Decoding takes about {cost}× as long") });
                let mem: String = format!("Decoder memory up to about {gb:.1} GB");
                if gb > 4.0 {
                    ui.colored_label(Color32::YELLOW, format!("{mem}: lower the beam size or guidance if the system starts swapping"));
                } else {
                    ui.weak(mem);
                }
            });
            ui.end_row();
        });
        ui.weak("Each combination of model and these options is cached per song separately.");
        ui.add(egui::Label::new(RichText::new(muscriptor::CONDITIONS).small()).wrap());
        ui.horizontal(|ui| {
            ui.checkbox(&mut self.model.accepted, "I accept CC BY-NC 4.0 and these conditions");
            ui.hyperlink_to("Full terms", muscriptor::LICENSE_URL);
        });
        ui.weak(RichText::new(muscriptor::CREDIT).small());
    }
}
