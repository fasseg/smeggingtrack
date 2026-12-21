//! Settings dialog: audio output, the optional MuScriptor model, and appearance. Changes apply at once.

use crate::compute::{self, Device, Placement, RuntimeInfo};
use crate::muscriptor::model::Decoding;
use crate::muscriptor::{self, Size};
use crate::player::{self, AudioSettings, StreamInfo};
use crate::theme::{self, icon, Appearance, Palette, Rgb, Themes};
use crate::transcribe::Source;
use eframe::egui::{self, Color32, ComboBox, CornerRadius, Grid, ProgressBar, RichText, Sense, Slider, Stroke, Vec2};
use std::sync::Arc;

const BUFFER_SIZES: [u32; 6] = [128, 256, 512, 1024, 2048, 4096];
const WIDTH: f32 = 560.0;
/// Width of combo boxes and wrapped values in the right column.
const VALUE_WIDTH: f32 = 360.0;
const SWATCH: Vec2 = Vec2::new(168.0, 58.0);

pub enum Action {
    None,
    Audio(AudioSettings),
    Device(Device),
    Model(muscriptor::Settings),
    Appearance(Appearance),
    ReloadThemes,
    /// Write the current palette as an editable theme file.
    SaveTheme,
    Download(Size),
    CancelDownload,
    RemoveModel(Size),
    Close,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Section {
    Audio,
    Processing,
    Transcription,
    Appearance,
}

/// What the dialog shows besides its own drafts.
pub struct View<'a> {
    pub info: Option<&'a StreamInfo>,
    pub audio_error: Option<&'a str>,
    /// Size and progress of a running model download.
    pub download: Option<(Size, f32)>,
    pub themes: &'a Themes,
    pub appearance: &'a Appearance,
    pub device: Device,
    /// Loaded ONNX Runtime, or why it couldn't be loaded.
    pub runtime: Option<&'a Result<RuntimeInfo, String>>,
    pub last: Option<Placement>,
}

pub struct SettingsDialog {
    pub section: Section,
    draft: AudioSettings,
    model: muscriptor::Settings,
    hosts: Vec<String>,
    devices: Result<Vec<(String, String)>, String>,
}

impl SettingsDialog {
    pub fn new(current: &AudioSettings, model: &muscriptor::Settings) -> Self {
        let mut d: Self = Self {
            section: Section::Audio,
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

    pub fn show(&mut self, ctx: &egui::Context, v: &View<'_>) -> Action {
        let mut action: Action = Action::None;
        let mut open: bool = true;
        egui::Window::new((theme::ic(icon::GEAR), "Settings"))
            .open(&mut open)
            .collapsible(false)
            .resizable(false)
            .fixed_size([WIDTH, 0.0])
            .pivot(egui::Align2::CENTER_CENTER)
            .default_pos(ctx.content_rect().center())
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    for (s, sym, label) in [
                        (Section::Audio, icon::SPEAKER_HIGH, "Audio"),
                        (Section::Processing, icon::CPU, "Processing"),
                        (Section::Transcription, icon::MUSIC_NOTES, "Transcription"),
                        (Section::Appearance, icon::PALETTE, "Appearance"),
                    ] {
                        ui.selectable_value(&mut self.section, s, (theme::ic(sym), label));
                    }
                });
                ui.separator();
                ui.add_space(4.0);
                match self.section {
                    Section::Audio => self.audio_section(ui, v, &mut action),
                    Section::Processing => processing_section(ui, v, &mut action),
                    Section::Transcription => {
                        let before: muscriptor::Settings = self.model.clone();
                        self.model_section(ui, v.download, &mut action);
                        if self.model != before && matches!(action, Action::None) {
                            action = Action::Model(self.model.clone());
                        }
                    }
                    Section::Appearance => appearance_section(ui, v, &mut action),
                }
                ui.add_space(4.0);
                ui.separator();
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui.add(theme::primary(ui, None, "Done")).clicked() {
                        action = Action::Close;
                    }
                    ui.weak("Changes apply right away.");
                });
            });
        if !open {
            action = Action::Close;
        }
        action
    }

    fn audio_section(&mut self, ui: &mut egui::Ui, v: &View<'_>, action: &mut Action) {
        let p: Arc<Palette> = theme::palette(ui.ctx());
        let before: AudioSettings = self.draft.clone();
        Grid::new("audio_settings").num_columns(2).spacing([16.0, 10.0]).show(ui, |ui| {
            ui.label("Audio system");
            let host_label: String = self.draft.host.clone().unwrap_or_else(|| "System default".into());
            let mut host_changed: bool = false;
            ComboBox::from_id_salt("host").width(VALUE_WIDTH).selected_text(host_label).show_ui(ui, |ui| {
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
                    Some(id) => devices.iter().find(|(i, _)| i == id).map(|(_, n)| n.clone()).unwrap_or_else(|| format!("{id} (not found)")),
                };
                ComboBox::from_id_salt("device").width(VALUE_WIDTH - 40.0).selected_text(dev_label).show_ui(ui, |ui| {
                    ui.selectable_value(&mut self.draft.device, None, "System default");
                    for (id, name) in devices {
                        ui.selectable_value(&mut self.draft.device, Some(id.clone()), name).on_hover_text(id);
                    }
                });
                if ui.button(theme::ic(icon::ARROWS_CLOCKWISE)).on_hover_text("Rescan devices").clicked() {
                    self.refresh_devices();
                }
            });
            ui.end_row();

            ui.label("Buffer size");
            let buf_label: String = self.draft.buffer_frames.map_or_else(|| "Default".into(), |n| format!("{n} frames"));
            ComboBox::from_id_salt("buffer").width(VALUE_WIDTH).selected_text(buf_label).show_ui(ui, |ui| {
                ui.selectable_value(&mut self.draft.buffer_frames, None, "Default");
                for n in BUFFER_SIZES {
                    ui.selectable_value(&mut self.draft.buffer_frames, Some(n), format!("{n} frames"));
                }
            })
            .response
            .on_hover_text("Smaller is more responsive; raise it if playback crackles");
            ui.end_row();

            ui.label("Active output");
            ui.vertical(|ui| match (v.info, v.audio_error) {
                (_, Some(e)) => {
                    theme::icon_label(ui, icon::WARNING, e.to_string(), Color32::from(p.error));
                }
                (Some(i), None) => {
                    ui.label(format!("{} · {}", i.host, i.device));
                    ui.weak(format!("{} Hz · {} ch · {} · buffer {}", i.sample_rate, i.channels, i.format, i.buffer));
                    if i.fell_back {
                        ui.colored_label(Color32::from(p.warning), "Saved device not found – using the default.");
                    }
                }
                (None, None) => {
                    ui.weak("none");
                }
            });
            ui.end_row();
        });
        if let Err(e) = &self.devices {
            ui.colored_label(Color32::from(p.error), format!("Cannot list devices: {e}"));
        }
        if self.draft != before {
            *action = Action::Audio(self.draft.clone());
        }
    }

    fn model_section(&mut self, ui: &mut egui::Ui, download: Option<(Size, f32)>, action: &mut Action) {
        let p: Arc<Palette> = theme::palette(ui.ctx());
        ui.add(egui::Label::new(RichText::new("MuScriptor turns the guitar, bass and drum stems into a Guitar Pro tab. It runs locally; the model is a one-time download.").weak()).wrap());
        ui.add_space(4.0);
        Grid::new("model_settings").num_columns(2).spacing([16.0, 10.0]).show(ui, |ui| {
            ui.label("Model");
            ComboBox::from_id_salt("model_size").width(VALUE_WIDTH).selected_text(self.model.size.label()).show_ui(ui, |ui| {
                for s in Size::ALL {
                    if s.installed() {
                        ui.selectable_value(&mut self.model.size, s, (s.label(), theme::ic(icon::CHECK_CIRCLE)));
                    } else {
                        ui.selectable_value(&mut self.model.size, s, s.label());
                    }
                }
            });
            ui.end_row();

            ui.label("Status");
            let size: Size = self.model.size;
            // Each arm is one cell. A tall block inside `horizontal` is centred on the row and
            // spills into its neighbours, so the export help is a `vertical` of its own.
            match download {
                Some((s, f)) => {
                    ui.horizontal(|ui| {
                        ui.add(ProgressBar::new(f).show_percentage().desired_width(200.0));
                        ui.weak(s.label());
                        if ui.button("Cancel").clicked() {
                            *action = Action::CancelDownload;
                        }
                    });
                }
                None if size.installed() => {
                    ui.horizontal(|ui| {
                        theme::icon_label(ui, icon::CHECK_CIRCLE, "Installed", Color32::from(p.success));
                        if size.exported() {
                            ui.weak("local export, beams decode together");
                        }
                        if ui.small_button((theme::ic(icon::TRASH), "Remove")).clicked() {
                            *action = Action::RemoveModel(size);
                        }
                    });
                }
                None if !size.downloadable() => {
                    ui.vertical(|ui| {
                        ui.set_max_width(VALUE_WIDTH);
                        let wrapped = |ui: &mut egui::Ui, t: RichText| ui.add(egui::Label::new(t).wrap());
                        ui.colored_label(Color32::from(p.warning), "Not installed");
                        wrapped(ui, RichText::new("This size has no download. Export it once from a checkout of SmeggingTrack:"));
                        let cmd: String = format!("tools/muscriptor-export.sh {}", size.key());
                        ui.horizontal(|ui| {
                            ui.label(RichText::new(&cmd).monospace().strong());
                            if ui.small_button((theme::ic(icon::COPY), "Copy")).on_hover_text("Copy the command").clicked() {
                                ui.ctx().copy_text(cmd.clone());
                            }
                        });
                        wrapped(ui, RichText::new("It needs a Hugging Face account that accepted the model's terms, and installs to:"));
                        let dir: String = size.dir().map(|d| d.display().to_string()).unwrap_or_default();
                        wrapped(ui, RichText::new(dir).font(egui::FontId::monospace(11.0)));
                        wrapped(ui, RichText::new("This shows Installed once it's done.").weak());
                    });
                }
                None => {
                    ui.horizontal(|ui| {
                        ui.weak("Not downloaded");
                        let btn = ui
                            .add_enabled(self.model.accepted, theme::primary(ui, Some(icon::DOWNLOAD_SIMPLE), "Download"))
                            .on_disabled_hover_text("Accept the license terms below first");
                        if btn.clicked() {
                            *action = Action::Download(size);
                        }
                    });
                }
            }
            ui.end_row();

            ui.label("Listen to");
            ComboBox::from_id_salt("model_source").width(VALUE_WIDTH).selected_text(self.model.source.label()).show_ui(ui, |ui| {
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
                    ui.colored_label(Color32::from(p.warning), format!("{mem}: lower the beam size or guidance if the system starts swapping"));
                } else {
                    ui.weak(mem);
                }
            });
            ui.end_row();
        });
        ui.add_space(4.0);
        ui.weak("Each combination of model and these options is cached per song separately.");
        ui.add(egui::Label::new(RichText::new(muscriptor::CONDITIONS).small()).wrap());
        ui.horizontal(|ui| {
            ui.checkbox(&mut self.model.accepted, "I accept CC BY-NC 4.0 and these conditions");
            ui.hyperlink_to("Full terms", muscriptor::LICENSE_URL);
        });
        ui.weak(RichText::new(muscriptor::CREDIT).small());
    }
}

fn processing_section(ui: &mut egui::Ui, v: &View<'_>, action: &mut Action) {
    let p: Arc<Palette> = theme::palette(ui.ctx());
    let (warn, err): (Color32, Color32) = (p.warning.into(), p.error.into());
    Grid::new("processing").num_columns(2).spacing([16.0, 10.0]).show(ui, |ui| {
        ui.label("Stem separation");
        let mut d: Device = v.device;
        ComboBox::from_id_salt("device").width(VALUE_WIDTH).selected_text(d.label()).show_ui(ui, |ui| {
            for x in Device::ALL {
                ui.selectable_value(&mut d, x, x.label());
            }
        })
        .response
        .on_hover_text("Applies to the next separation. SMEGGINGTRACK_DEVICE=auto|gpu|cpu overrides it.");
        if d != v.device {
            *action = Action::Device(d);
        }
        ui.end_row();

        ui.label("ONNX Runtime");
        ui.vertical(|ui| {
            ui.set_max_width(VALUE_WIDTH);
            match v.runtime {
                None => {
                    ui.spinner();
                }
                Some(Err(e)) => {
                    theme::icon_label(ui, icon::WARNING, e.clone(), err);
                }
                Some(Ok(info)) => {
                    ui.add(egui::Label::new(info.summary()).wrap());
                    if info.backends.is_empty() {
                        theme::icon_label(ui, icon::INFO, compute::gpu_hint(), warn);
                    }
                }
            }
        });
        ui.end_row();

        ui.label("Last separation");
        ui.vertical(|ui| {
            ui.set_max_width(VALUE_WIDTH);
            match &v.last {
                None => {
                    ui.weak("none yet (cached songs don't run the model)");
                }
                Some(pl) => {
                    let col: Color32 = if pl.gpu { p.success.into() } else { p.text.into() };
                    theme::icon_label(ui, if pl.gpu { icon::LIGHTNING } else { icon::CPU }, format!("ran on the {}", pl.backend), col);
                    if let Some(n) = &pl.note {
                        theme::icon_label(ui, icon::WARNING, n.clone(), warn);
                    }
                }
            }
        });
        ui.end_row();
    });
    ui.add_space(6.0);
    let dim = |t: &str| egui::Label::new(RichText::new(t).color(Color32::from(p.text_dim))).wrap();
    ui.add(dim("The first separation on an AMD GPU compiles the model for it, which can take a few minutes. The result is kept in ~/.cache/smeggingtrack/migraphx, so later songs start right away."));
    ui.add(dim("Transcription (MuScriptor) runs on the CPU: its decoder changes shape every step, which the GPU backends would recompile each time."));
}

fn appearance_section(ui: &mut egui::Ui, v: &View<'_>, action: &mut Action) {
    let p: Arc<Palette> = theme::palette(ui.ctx());
    let mut a: Appearance = v.appearance.clone();
    ui.label(theme::strong("Theme"));
    ui.add_space(2.0);
    let per_row: usize = 3;
    let system: Option<Palette> = None;
    let entries: Vec<(String, Option<&Palette>)> = std::iter::once((theme::SYSTEM.to_owned(), system.as_ref()))
        .chain(v.themes.list.iter().map(|t| (t.name.clone(), Some(t))))
        .collect();
    let (light, dark): (Palette, Palette) = (theme::builtins()[1].clone(), theme::builtins()[0].clone());
    for row in entries.chunks(per_row) {
        ui.horizontal(|ui| {
            for (name, pal) in row {
                let user: bool = pal.is_some_and(|t| !theme::builtins().iter().any(|b| b == t));
                let label: String = match (name.as_str(), user) {
                    (theme::SYSTEM, _) => "Follow system".to_owned(),
                    (n, true) => format!("{n} (file)"),
                    (n, false) => n.to_owned(),
                };
                let selected: bool = a.theme == *name;
                if swatch(ui, &p, &label, (*pal).unwrap_or(&dark), pal.is_none().then_some(&light), selected).clicked() {
                    a.theme = name.clone();
                }
            }
        });
    }
    ui.add_space(8.0);
    Grid::new("appearance").num_columns(2).spacing([16.0, 10.0]).show(ui, |ui| {
        ui.label("Accent colour");
        ui.horizontal(|ui| {
            let mut custom: bool = a.accent.is_some();
            if ui.checkbox(&mut custom, "Custom").changed() {
                a.accent = custom.then_some(p.accent);
            }
            if let Some(acc) = &mut a.accent {
                let mut rgb: [u8; 3] = [acc.0, acc.1, acc.2];
                if ui.color_edit_button_srgb(&mut rgb).changed() {
                    *acc = Rgb(rgb[0], rgb[1], rgb[2]);
                }
            } else {
                ui.weak("from the theme");
            }
        });
        ui.end_row();

        ui.label("Size");
        ui.horizontal(|ui| {
            // Applied on release: zooming while dragging moves the slider under the pointer.
            let id: egui::Id = egui::Id::unique("ui-scale-draft");
            let mut pct: f32 = ui.data(|d| d.get_temp(id)).unwrap_or(a.scale * 100.0);
            let r: egui::Response =
                ui.add(Slider::new(&mut pct, theme::MIN_SCALE * 100.0..=theme::MAX_SCALE * 100.0).step_by(5.0).suffix(" %").fixed_decimals(0));
            if r.dragged() {
                ui.data_mut(|d| d.insert_temp(id, pct));
            } else {
                ui.data_mut(|d| d.remove::<f32>(id));
                if r.changed() || r.drag_stopped() {
                    a.scale = pct / 100.0;
                }
            }
            if ui.small_button("Reset").clicked() {
                a.scale = 1.0;
            }
        });
        ui.end_row();

        ui.label("Theme files");
        ui.vertical(|ui| {
            ui.horizontal(|ui| {
                if ui.button((theme::ic(icon::FOLDER_OPEN), "Open folder")).on_hover_text("Themes are TOML files; the file name is the theme name").clicked() {
                    if let Some(d) = theme::user_dir() {
                        let _ = std::fs::create_dir_all(&d);
                        let _ = open::that_detached(d);
                    }
                }
                if ui.button((theme::ic(icon::ARROWS_CLOCKWISE), "Reload")).clicked() {
                    *action = Action::ReloadThemes;
                }
                if ui.button((theme::ic(icon::COPY), "Save current as file")).on_hover_text("A starting point for your own theme").clicked() {
                    *action = Action::SaveTheme;
                }
            });
            let dir: String = theme::user_dir().map(|d| d.display().to_string()).unwrap_or_default();
            ui.add(egui::Label::new(RichText::new(dir).font(egui::FontId::monospace(11.0)).weak()).wrap());
            for e in &v.themes.errors {
                theme::icon_label(ui, icon::WARNING, e.to_string(), Color32::from(p.error));
            }
        });
        ui.end_row();
    });
    if a != *v.appearance && matches!(action, Action::None) {
        *action = Action::Appearance(a);
    }
}

/// A clickable theme preview: its colours, its name in its own text colour. `split`: the
/// right half shows a second palette ("Follow system").
fn swatch(ui: &mut egui::Ui, cur: &Palette, label: &str, t: &Palette, split: Option<&Palette>, selected: bool) -> egui::Response {
    let (rect, resp) = ui.allocate_exact_size(SWATCH, Sense::click());
    let painter: &egui::Painter = ui.painter();
    let r: CornerRadius = CornerRadius::same(8);
    painter.rect_filled(rect, r, Color32::from(t.bg));
    if let Some(o) = split {
        let half: egui::Rect = egui::Rect::from_min_max(egui::pos2(rect.center().x, rect.top()), rect.max);
        painter.rect_filled(half, CornerRadius { nw: 0, sw: 0, ne: 8, se: 8 }, Color32::from(o.bg));
    }
    // A bar of the theme's surface, accent and stem colours.
    let bar: egui::Rect = egui::Rect::from_min_size(rect.min + Vec2::new(10.0, 10.0), Vec2::new(rect.width() - 20.0, 8.0));
    painter.rect_filled(bar, CornerRadius::same(4), Color32::from(t.surface));
    let dots: [Rgb; 5] = [t.accent, t.stems.drums, t.stems.bass, t.stems.vocals, t.stems.guitar];
    for (i, c) in dots.iter().enumerate() {
        painter.circle_filled(egui::pos2(bar.left() + 6.0 + i as f32 * 12.0, bar.center().y), 3.5, Color32::from(*c));
    }
    let at: egui::Pos2 = egui::pos2(rect.left() + 10.0, rect.bottom() - 10.0);
    let font: egui::FontId = egui::FontId::proportional(13.0);
    match split {
        // Each half of the label in the text colour of the half it's on.
        Some(o) => {
            let mid: f32 = rect.center().x;
            let left: egui::Rect = egui::Rect::from_min_max(rect.min, egui::pos2(mid, rect.bottom()));
            let right: egui::Rect = egui::Rect::from_min_max(egui::pos2(mid, rect.top()), rect.max);
            painter.with_clip_rect(left).text(at, egui::Align2::LEFT_BOTTOM, label, font.clone(), Color32::from(t.text));
            painter.with_clip_rect(right).text(at, egui::Align2::LEFT_BOTTOM, label, font, Color32::from(o.text));
        }
        None => {
            painter.text(at, egui::Align2::LEFT_BOTTOM, label, font, Color32::from(t.text));
        }
    }
    let (w, col): (f32, Color32) = if selected {
        (2.5, Color32::from(cur.accent))
    } else if resp.hovered() {
        (1.5, Color32::from(cur.text_dim))
    } else {
        (1.0, Color32::from(cur.border))
    };
    painter.rect_stroke(rect, r, Stroke::new(w, col), egui::StrokeKind::Inside);
    if selected {
        painter.text(rect.right_bottom() + Vec2::new(-9.0, -8.0), egui::Align2::RIGHT_BOTTOM, icon::CHECK_CIRCLE, theme::icon_font(16.0), Color32::from(cur.accent));
    }
    resp.on_hover_text(label.to_owned())
}
