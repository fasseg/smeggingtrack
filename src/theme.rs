//! Themes: named colours → egui style. Built-in palettes plus user themes from TOML files.

use eframe::egui::{self, Color32, CornerRadius, FontFamily, FontId, Margin, RichText, Stroke, TextStyle, Vec2};
use std::path::PathBuf;
use std::sync::Arc;

pub use egui_phosphor::regular as icon;

/// Follow the desktop's light/dark preference.
pub const SYSTEM: &str = "System";
const SEMIBOLD: &str = "semibold";
const ICONS: &str = "phosphor";
pub const MIN_SCALE: f32 = 0.8;
pub const MAX_SCALE: f32 = 1.6;

/// Opaque colour, written `"#rrggbb"` in theme files.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rgb(pub u8, pub u8, pub u8);

const fn hex(v: u32) -> Rgb {
    Rgb((v >> 16) as u8, (v >> 8) as u8, v as u8)
}

impl Rgb {
    pub fn parse(s: &str) -> Option<Self> {
        let h: &str = s.trim().strip_prefix('#')?;
        if h.len() != 6 || !h.is_ascii() {
            return None;
        }
        let b = |i: usize| u8::from_str_radix(&h[i..i + 2], 16).ok();
        Some(Self(b(0)?, b(2)?, b(4)?))
    }

    pub fn mix(self, other: Rgb, t: f32) -> Rgb {
        let m = |a: u8, b: u8| (f32::from(a) + (f32::from(b) - f32::from(a)) * t).round().clamp(0.0, 255.0) as u8;
        Rgb(m(self.0, other.0), m(self.1, other.1), m(self.2, other.2))
    }

    /// WCAG relative luminance.
    fn luminance(self) -> f32 {
        let c = |v: u8| {
            let x: f32 = f32::from(v) / 255.0;
            if x <= 0.04045 { x / 12.92 } else { ((x + 0.055) / 1.055).powf(2.4) }
        };
        0.2126 * c(self.0) + 0.7152 * c(self.1) + 0.0722 * c(self.2)
    }

    /// WCAG contrast ratio, 1..=21.
    pub fn contrast(self, other: Rgb) -> f32 {
        let (a, b): (f32, f32) = (self.luminance(), other.luminance());
        (a.max(b) + 0.05) / (a.min(b) + 0.05)
    }

    /// Black or white, whichever reads better on this colour.
    pub fn text_on(self) -> Rgb {
        let (black, white): (Rgb, Rgb) = (hex(0x101216), hex(0xffffff));
        if self.contrast(black) >= self.contrast(white) { black } else { white }
    }

    pub fn alpha(self, a: f32) -> Color32 {
        Color32::from(self).gamma_multiply(a)
    }
}

impl From<Rgb> for Color32 {
    fn from(c: Rgb) -> Self {
        Color32::from_rgb(c.0, c.1, c.2)
    }
}

impl std::fmt::Display for Rgb {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "#{:02x}{:02x}{:02x}", self.0, self.1, self.2)
    }
}

impl serde::Serialize for Rgb {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        s.collect_str(self)
    }
}

impl<'de> serde::Deserialize<'de> for Rgb {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let s: String = String::deserialize(d)?;
        Rgb::parse(&s).ok_or_else(|| serde::de::Error::custom(format!("'{s}' is not a colour like \"#1e90ff\"")))
    }
}

/// One colour per stem, in mixer order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct Stems {
    pub drums: Rgb,
    pub bass: Rgb,
    pub other: Rgb,
    pub vocals: Rgb,
    pub guitar: Rgb,
    pub piano: Rgb,
}

impl Stems {
    /// By `mixer::STEM_NAMES` index.
    pub fn get(&self, i: usize) -> Rgb {
        [self.drums, self.bass, self.other, self.vocals, self.guitar, self.piano][i.min(5)]
    }
}

/// Every colour the UI uses, by role.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct Palette {
    pub name: String,
    pub dark: bool,
    /// Window background.
    pub bg: Rgb,
    /// Bars, cards, dialogs.
    pub surface: Rgb,
    /// Buttons, inputs.
    pub raised: Rgb,
    pub border: Rgb,
    pub text: Rgb,
    pub text_dim: Rgb,
    pub accent: Rgb,
    /// Text on an accent-filled button.
    pub on_accent: Rgb,
    pub success: Rgb,
    pub warning: Rgb,
    pub error: Rgb,
    /// Notation page.
    pub paper: Rgb,
    pub ink: Rgb,
    pub ink_dim: Rgb,
    /// Playback position on the page.
    pub cursor: Rgb,
    /// Section names and repeat brackets.
    pub marker: Rgb,
    pub stems: Stems,
}

impl Default for Palette {
    fn default() -> Self {
        dark()
    }
}

fn dark() -> Palette {
    Palette {
        name: "Dark".into(),
        dark: true,
        bg: hex(0x14161b),
        surface: hex(0x1c1f26),
        raised: hex(0x2a2e38),
        border: hex(0x363b47),
        text: hex(0xe6e8ee),
        text_dim: hex(0xa0a7b6),
        accent: hex(0x5b9dff),
        on_accent: hex(0x0b1220),
        success: hex(0x5fd38d),
        warning: hex(0xf2c14e),
        error: hex(0xff7b7b),
        paper: hex(0x191c22),
        ink: hex(0xe6e8ee),
        ink_dim: hex(0x8f97a8),
        cursor: hex(0x5b9dff),
        marker: hex(0xf2c14e),
        stems: Stems { drums: hex(0xff9f43), bass: hex(0xa78bfa), other: hex(0x94a3b8), vocals: hex(0xf472b6), guitar: hex(0x34d399), piano: hex(0x38bdf8) },
    }
}

fn light() -> Palette {
    Palette {
        name: "Light".into(),
        dark: false,
        bg: hex(0xf1f3f6),
        surface: hex(0xffffff),
        raised: hex(0xe7eaf0),
        border: hex(0xcfd4dd),
        text: hex(0x1c2026),
        text_dim: hex(0x566070),
        accent: hex(0x2563eb),
        on_accent: hex(0xffffff),
        success: hex(0x15803d),
        warning: hex(0x9a5b00),
        error: hex(0xc62828),
        paper: hex(0xffffff),
        ink: hex(0x1c2026),
        ink_dim: hex(0x6b7382),
        cursor: hex(0x2563eb),
        marker: hex(0xb45309),
        stems: Stems { drums: hex(0xd9660f), bass: hex(0x6d4fd6), other: hex(0x64748b), vocals: hex(0xc0267f), guitar: hex(0x0f8a5f), piano: hex(0x0b7fb8) },
    }
}

fn high_contrast() -> Palette {
    Palette {
        name: "High contrast".into(),
        dark: true,
        bg: hex(0x000000),
        surface: hex(0x0b0b0b),
        raised: hex(0x242424),
        border: hex(0x9a9a9a),
        text: hex(0xffffff),
        text_dim: hex(0xd6d6d6),
        accent: hex(0xffd60a),
        on_accent: hex(0x000000),
        success: hex(0x4dff88),
        warning: hex(0xffd60a),
        error: hex(0xff8080),
        paper: hex(0x000000),
        ink: hex(0xffffff),
        ink_dim: hex(0xc8c8c8),
        cursor: hex(0x4dd2ff),
        marker: hex(0xffd60a),
        stems: Stems { drums: hex(0xffa64d), bass: hex(0xb794ff), other: hex(0xcccccc), vocals: hex(0xff80c0), guitar: hex(0x4dff88), piano: hex(0x4dd2ff) },
    }
}

fn catppuccin_mocha() -> Palette {
    Palette {
        name: "Catppuccin Mocha".into(),
        dark: true,
        bg: hex(0x181825),
        surface: hex(0x1e1e2e),
        raised: hex(0x313244),
        border: hex(0x45475a),
        text: hex(0xcdd6f4),
        text_dim: hex(0xa6adc8),
        accent: hex(0x89b4fa),
        on_accent: hex(0x11111b),
        success: hex(0xa6e3a1),
        warning: hex(0xf9e2af),
        error: hex(0xf38ba8),
        paper: hex(0x1e1e2e),
        ink: hex(0xcdd6f4),
        ink_dim: hex(0x9399b2),
        cursor: hex(0x89b4fa),
        marker: hex(0xf9e2af),
        stems: Stems { drums: hex(0xfab387), bass: hex(0xcba6f7), other: hex(0x9399b2), vocals: hex(0xf5c2e7), guitar: hex(0xa6e3a1), piano: hex(0x89dceb) },
    }
}

fn catppuccin_latte() -> Palette {
    Palette {
        name: "Catppuccin Latte".into(),
        dark: false,
        bg: hex(0xe6e9ef),
        surface: hex(0xeff1f5),
        raised: hex(0xdce0e8),
        border: hex(0xbcc0cc),
        text: hex(0x4c4f69),
        text_dim: hex(0x5c5f77),
        accent: hex(0x1e66f5),
        on_accent: hex(0xffffff),
        // Status colours darkened from the stock palette to stay readable as text.
        success: hex(0x2a7419),
        warning: hex(0x8f5600),
        error: hex(0xc40e35),
        paper: hex(0xeff1f5),
        ink: hex(0x4c4f69),
        ink_dim: hex(0x7c7f93),
        cursor: hex(0x1e66f5),
        marker: hex(0xc2500a),
        stems: Stems { drums: hex(0xfe640b), bass: hex(0x8839ef), other: hex(0x7c7f93), vocals: hex(0xea76cb), guitar: hex(0x40a02b), piano: hex(0x04a5e5) },
    }
}

fn gruvbox() -> Palette {
    Palette {
        name: "Gruvbox Dark".into(),
        dark: true,
        bg: hex(0x1d2021),
        surface: hex(0x282828),
        raised: hex(0x3c3836),
        border: hex(0x504945),
        text: hex(0xebdbb2),
        text_dim: hex(0xbdae93),
        accent: hex(0xfabd2f),
        on_accent: hex(0x1d2021),
        success: hex(0xb8bb26),
        warning: hex(0xfe8019),
        error: hex(0xfc6654),
        paper: hex(0x282828),
        ink: hex(0xebdbb2),
        ink_dim: hex(0xa89984),
        cursor: hex(0x83a598),
        marker: hex(0xfe8019),
        stems: Stems { drums: hex(0xfe8019), bass: hex(0x83a598), other: hex(0xa89984), vocals: hex(0xd3869b), guitar: hex(0xb8bb26), piano: hex(0x8ec07c) },
    }
}

fn nord() -> Palette {
    Palette {
        name: "Nord".into(),
        dark: true,
        bg: hex(0x2e3440),
        surface: hex(0x3b4252),
        raised: hex(0x434c5e),
        border: hex(0x56617a),
        text: hex(0xeceff4),
        text_dim: hex(0xc5cedd),
        accent: hex(0x88c0d0),
        on_accent: hex(0x2e3440),
        success: hex(0xa3be8c),
        warning: hex(0xebcb8b),
        // Aurora red lightened: the stock one is too dark for text on Polar Night.
        error: hex(0xeba5ac),
        paper: hex(0x2e3440),
        ink: hex(0xeceff4),
        ink_dim: hex(0xa7b1c2),
        cursor: hex(0x88c0d0),
        marker: hex(0xebcb8b),
        stems: Stems { drums: hex(0xd08770), bass: hex(0x81a1c1), other: hex(0xa7b1c2), vocals: hex(0xb48ead), guitar: hex(0xa3be8c), piano: hex(0x8fbcbb) },
    }
}

pub fn builtins() -> Vec<Palette> {
    vec![dark(), light(), high_contrast(), catppuccin_mocha(), catppuccin_latte(), gruvbox(), nord()]
}

/// Persisted look settings.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct Appearance {
    /// `SYSTEM` or a theme name.
    pub theme: String,
    /// Replaces the theme's accent.
    pub accent: Option<Rgb>,
    pub scale: f32,
}

impl Default for Appearance {
    fn default() -> Self {
        Self { theme: SYSTEM.into(), accent: None, scale: 1.0 }
    }
}

/// Built-in and user themes.
pub struct Themes {
    pub list: Vec<Palette>,
    /// Number of built-ins at the start of `list`.
    pub builtin: usize,
    /// Theme files that could not be read.
    pub errors: Vec<String>,
}

impl Themes {
    pub fn load() -> Self {
        let mut list: Vec<Palette> = builtins();
        let builtin: usize = list.len();
        let mut errors: Vec<String> = Vec::new();
        let mut files: Vec<PathBuf> = user_dir()
            .and_then(|d| std::fs::read_dir(d).ok())
            .map(|rd| rd.flatten().map(|e| e.path()).filter(|p| p.extension().is_some_and(|x| x == "toml")).collect())
            .unwrap_or_default();
        files.sort();
        for path in files {
            let file: String = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
            let parsed: Result<Palette, String> = std::fs::read_to_string(&path)
                .map_err(|e| e.to_string())
                .and_then(|text| parse_theme(&text, &path.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default(), &list[..builtin]));
            match parsed {
                // A user theme may replace a built-in or an earlier file of the same name.
                Ok(p) => match list.iter().position(|x| x.name == p.name) {
                    Some(i) => list[i] = p,
                    None => list.push(p),
                },
                Err(e) => errors.push(format!("{file}: {e}")),
            }
        }
        Self { list, builtin, errors }
    }

    /// The palette to draw with. `system_dark`: the desktop preference, if known.
    pub fn resolve(&self, a: &Appearance, system_dark: Option<bool>) -> Palette {
        let name: &str = match a.theme.as_str() {
            SYSTEM if system_dark == Some(false) => "Light",
            SYSTEM => "Dark",
            n => n,
        };
        let mut p: Palette = self.list.iter().find(|p| p.name == name).cloned().unwrap_or_default();
        if let Some(acc) = a.accent {
            p.accent = acc;
            p.on_accent = acc.text_on();
            p.cursor = acc;
        }
        p
    }
}

/// `~/.config/smeggingtrack/themes`
pub fn user_dir() -> Option<PathBuf> {
    Some(dirs::config_dir()?.join("smeggingtrack").join("themes"))
}

/// A theme file lists only what it changes; the rest comes from `base = "<built-in>"`, or from
/// Dark/Light according to `dark`.
fn parse_theme(text: &str, file_stem: &str, builtins: &[Palette]) -> Result<Palette, String> {
    let user: toml::Table = toml::from_str(text).map_err(|e| e.to_string())?;
    let base: &Palette = match user.get("base") {
        Some(toml::Value::String(b)) => builtins.iter().find(|p| p.name.eq_ignore_ascii_case(b)).ok_or_else(|| {
            let names: Vec<&str> = builtins.iter().map(|p| p.name.as_str()).collect();
            format!("unknown base \"{b}\"; one of: {}", names.join(", "))
        })?,
        Some(_) => return Err("`base` must be a theme name in quotes".into()),
        None => {
            let want_dark: bool = user.get("dark").and_then(toml::Value::as_bool).unwrap_or(true);
            builtins.iter().find(|p| p.dark == want_dark).ok_or("no built-in theme to start from")?
        }
    };
    let mut merged: toml::Table = toml::Table::try_from(base).map_err(|e| e.to_string())?;
    merged.insert("name".into(), toml::Value::String(file_stem.to_owned()));
    let known: Vec<String> = merged.keys().cloned().collect();
    for (k, v) in user {
        if k == "base" {
            continue;
        }
        if !known.contains(&k) {
            return Err(format!("unknown key `{k}`"));
        }
        match (merged.get_mut(&k), v) {
            (Some(toml::Value::Table(dst)), toml::Value::Table(src)) => {
                for (sk, sv) in src {
                    if !dst.contains_key(&sk) {
                        return Err(format!("unknown key `{k}.{sk}`"));
                    }
                    dst.insert(sk, sv);
                }
            }
            (_, v) => {
                merged.insert(k, v);
            }
        }
    }
    merged.try_into::<Palette>().map_err(|e| e.to_string())
}

/// Write `p` as an editable theme file; returns its path.
pub fn save_theme_file(p: &Palette) -> anyhow::Result<PathBuf> {
    use anyhow::Context as _;
    let dir: PathBuf = user_dir().context("no config dir")?;
    std::fs::create_dir_all(&dir)?;
    let stem: String = p.name.chars().map(|c| if c.is_ascii_alphanumeric() { c.to_ascii_lowercase() } else { '-' }).collect();
    let mut path: PathBuf = dir.join(format!("my-{stem}.toml"));
    let mut n: u32 = 2;
    while path.exists() {
        path = dir.join(format!("my-{stem}-{n}.toml"));
        n += 1;
    }
    let mut table: toml::Table = toml::Table::try_from(p)?;
    // The file name is the theme name.
    table.remove("name");
    let body: String = toml::to_string_pretty(&table)?;
    let head: &str = "# SmeggingTrack theme. The file name is the theme name.\n\
                      # Delete any line to inherit it; add `base = \"Nord\"` to inherit from that theme instead.\n\
                      # Reload in Settings → Appearance.\n\n";
    std::fs::write(&path, format!("{head}{body}"))?;
    Ok(path)
}

fn palette_id() -> egui::Id {
    egui::Id::unique("smeggingtrack-palette")
}

/// The palette set by the last `apply`.
pub fn palette(ctx: &egui::Context) -> Arc<Palette> {
    ctx.data(|d| d.get_temp::<Arc<Palette>>(palette_id())).unwrap_or_default()
}

/// Inter for text, Phosphor for icons; egui's fonts stay as fallbacks.
pub fn install_fonts(ctx: &egui::Context) {
    let mut fonts: egui::FontDefinitions = egui::FontDefinitions::default();
    let add = |fonts: &mut egui::FontDefinitions, name: &str, bytes: &'static [u8]| {
        fonts.font_data.insert(name.to_owned(), Arc::new(egui::FontData::from_static(bytes)));
    };
    add(&mut fonts, "Inter", include_bytes!("../assets/fonts/Inter-Regular.ttf"));
    add(&mut fonts, "Inter-SemiBold", include_bytes!("../assets/fonts/Inter-SemiBold.ttf"));
    // Icons are a family of their own: Inter has glyphs in Phosphor's private-use range, and
    // Phosphor has Latin letters (for ligatures), so neither can fall back to the other.
    add(&mut fonts, ICONS, egui_phosphor::Variant::Regular.font_bytes());
    let rest: Vec<String> = fonts.families.get(&FontFamily::Proportional).cloned().unwrap_or_default();
    let with = |main: &str| -> Vec<String> { std::iter::once(main.to_owned()).chain(rest.iter().cloned()).collect() };
    let (text, strong): (Vec<String>, Vec<String>) = (with("Inter"), with("Inter-SemiBold"));
    fonts.families.insert(FontFamily::Name(ICONS.into()), vec![ICONS.to_owned(), "Inter".to_owned()]);
    fonts.families.insert(FontFamily::Proportional, text);
    fonts.families.insert(FontFamily::Name(SEMIBOLD.into()), strong);
    ctx.set_fonts(fonts);
}

/// Turn the palette into the egui style and remember it for custom-painted widgets.
pub fn apply(ctx: &egui::Context, p: &Palette, scale: f32) {
    let c = |x: Rgb| Color32::from(x);
    let mut style: egui::Style = egui::Style::default();
    let mut v: egui::Visuals = if p.dark { egui::Visuals::dark() } else { egui::Visuals::light() };
    v.panel_fill = c(p.bg);
    v.window_fill = c(p.surface);
    v.window_stroke = Stroke::new(1.0, c(p.border));
    v.window_corner_radius = CornerRadius::same(10);
    v.menu_corner_radius = CornerRadius::same(8);
    v.extreme_bg_color = c(p.bg.mix(if p.dark { hex(0x000000) } else { hex(0xffffff) }, 0.35));
    v.faint_bg_color = c(p.surface);
    v.code.bg_color = c(p.raised);
    v.hyperlink_color = c(p.accent);
    v.warn_fg_color = c(p.warning);
    v.error_fg_color = c(p.error);
    v.weak_text_color = Some(c(p.text_dim));
    v.selection.bg_fill = c(p.surface.mix(p.accent, 0.55));
    v.selection.stroke = Stroke::new(1.0, c(p.text));
    v.slider_trailing_fill = true;
    v.handle_shape = egui::style::HandleShape::Circle;
    v.window_shadow.color = Color32::from_black_alpha(if p.dark { 110 } else { 45 });
    v.popup_shadow.color = Color32::from_black_alpha(if p.dark { 90 } else { 35 });
    let radius: CornerRadius = CornerRadius::same(6);
    let hover: Rgb = p.raised.mix(p.text, 0.10);
    let w = &mut v.widgets;
    w.noninteractive.bg_fill = c(p.surface);
    w.noninteractive.weak_bg_fill = c(p.surface);
    w.noninteractive.bg_stroke = Stroke::new(1.0, c(p.border));
    w.noninteractive.fg_stroke = Stroke::new(1.0, c(p.text));
    w.inactive.bg_fill = c(p.raised);
    w.inactive.weak_bg_fill = c(p.raised);
    w.inactive.bg_stroke = Stroke::NONE;
    w.inactive.fg_stroke = Stroke::new(1.0, c(p.text));
    w.hovered.bg_fill = c(hover);
    w.hovered.weak_bg_fill = c(hover);
    w.hovered.bg_stroke = Stroke::new(1.0, c(p.border.mix(p.accent, 0.6)));
    w.hovered.fg_stroke = Stroke::new(1.5, c(p.text));
    w.active.bg_fill = c(p.raised.mix(p.accent, 0.45));
    w.active.weak_bg_fill = c(p.raised.mix(p.accent, 0.45));
    w.active.bg_stroke = Stroke::new(1.0, c(p.accent));
    w.active.fg_stroke = Stroke::new(1.5, c(p.text));
    w.open.bg_fill = c(hover);
    w.open.weak_bg_fill = c(hover);
    w.open.bg_stroke = Stroke::new(1.0, c(p.border));
    w.open.fg_stroke = Stroke::new(1.0, c(p.text));
    for wv in [&mut w.noninteractive, &mut w.inactive, &mut w.hovered, &mut w.active, &mut w.open] {
        wv.corner_radius = radius;
        wv.expansion = 0.0;
    }
    style.visuals = v;
    style.spacing.item_spacing = Vec2::new(8.0, 6.0);
    style.spacing.button_padding = Vec2::new(10.0, 5.0);
    style.spacing.interact_size.y = 26.0;
    style.spacing.window_margin = Margin::same(14);
    style.spacing.menu_margin = Margin::same(8);
    style.text_styles = [
        (TextStyle::Small, FontId::proportional(11.5)),
        (TextStyle::Body, FontId::proportional(14.0)),
        (TextStyle::Button, FontId::proportional(14.0)),
        (TextStyle::Heading, FontId::new(19.0, FontFamily::Name(SEMIBOLD.into()))),
        (TextStyle::Monospace, FontId::monospace(13.0)),
    ]
    .into();
    let theme: egui::Theme = if p.dark { egui::Theme::Dark } else { egui::Theme::Light };
    ctx.set_style_of(theme, style);
    ctx.set_theme(theme);
    ctx.set_zoom_factor(scale.clamp(MIN_SCALE, MAX_SCALE));
    ctx.data_mut(|d| d.insert_temp(palette_id(), Arc::new(p.clone())));
}

/// An icon, for use next to text in a widget's atoms: `ui.button((ic(icon::GEAR), "Settings"))`.
pub fn ic(sym: &str) -> RichText {
    RichText::new(sym).family(FontFamily::Name(ICONS.into()))
}

pub fn icon_font(size: f32) -> FontId {
    FontId::new(size, FontFamily::Name(ICONS.into()))
}

/// Icon and wrapped text in one colour.
pub fn icon_label(ui: &mut egui::Ui, sym: &str, text: impl Into<String>, color: Color32) -> egui::Response {
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 5.0;
        ui.label(ic(sym).color(color));
        ui.add(egui::Label::new(RichText::new(text).color(color)).wrap());
    })
    .response
}

/// Semibold text in the body size.
pub fn strong(text: impl Into<String>) -> RichText {
    RichText::new(text).family(FontFamily::Name(SEMIBOLD.into()))
}

/// Accent-filled button for the main action of a group.
pub fn primary(ui: &egui::Ui, sym: Option<&str>, text: impl Into<String>) -> egui::Button<'static> {
    let p: Arc<Palette> = palette(ui.ctx());
    let on: Color32 = p.on_accent.into();
    let label: RichText = strong(text).color(on);
    match sym {
        Some(s) => egui::Button::new((ic(s).color(on), label)),
        None => egui::Button::new(label),
    }
    .fill(Color32::from(p.accent))
}

/// Bar or card background.
pub fn card(ui: &egui::Ui) -> egui::Frame {
    let p: Arc<Palette> = palette(ui.ctx());
    egui::Frame::new()
        .fill(p.surface.into())
        .stroke(Stroke::new(1.0, Color32::from(p.border)))
        .corner_radius(CornerRadius::same(8))
        .inner_margin(Margin::symmetric(8, 5))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hex_roundtrip() {
        assert_eq!(Rgb::parse("#1E90ff"), Some(Rgb(0x1e, 0x90, 0xff)));
        assert_eq!(Rgb(0x1e, 0x90, 0xff).to_string(), "#1e90ff");
        assert!(Rgb::parse("1e90ff").is_none() && Rgb::parse("#12345").is_none() && Rgb::parse("#12345é").is_none());
        assert!((hex(0xffffff).contrast(hex(0x000000)) - 21.0).abs() < 0.01);
    }

    /// WCAG AA: 4.5 for text, 3 for status colours and page graphics.
    #[test]
    fn builtin_themes_are_readable() {
        let mut bad: Vec<String> = Vec::new();
        for p in builtins() {
            let mut check = |what: &str, fg: Rgb, bg: Rgb, min: f32| {
                let r: f32 = fg.contrast(bg);
                if r < min {
                    bad.push(format!("{}: {what} {fg} on {bg} = {r:.2} < {min}", p.name));
                }
            };
            for (bg_name, bg) in [("bg", p.bg), ("surface", p.surface), ("raised", p.raised)] {
                check(&format!("text/{bg_name}"), p.text, bg, 4.5);
                check(&format!("text_dim/{bg_name}"), p.text_dim, bg, 4.5);
            }
            check("on_accent/accent", p.on_accent, p.accent, 4.5);
            for (n, col) in [("success", p.success), ("warning", p.warning), ("error", p.error)] {
                check(&format!("{n}/surface"), col, p.surface, 4.5);
                check(&format!("{n}/bg"), col, p.bg, 4.5);
            }
            check("ink/paper", p.ink, p.paper, 4.5);
            check("ink_dim/paper", p.ink_dim, p.paper, 3.0);
            check("cursor/paper", p.cursor, p.paper, 3.0);
            check("marker/paper", p.marker, p.paper, 3.0);
        }
        assert!(bad.is_empty(), "\n{}", bad.join("\n"));
    }

    #[test]
    fn builtin_names_are_unique_and_system_resolves() {
        let t: Themes = Themes { list: builtins(), builtin: builtins().len(), errors: Vec::new() };
        let mut names: Vec<&str> = t.list.iter().map(|p| p.name.as_str()).collect();
        names.sort_unstable();
        names.dedup();
        assert_eq!(names.len(), t.list.len());
        let sys: Appearance = Appearance::default();
        assert_eq!(t.resolve(&sys, Some(false)).name, "Light");
        assert_eq!(t.resolve(&sys, Some(true)).name, "Dark");
        assert_eq!(t.resolve(&sys, None).name, "Dark");
        let gone: Appearance = Appearance { theme: "Deleted theme".into(), ..sys.clone() };
        assert_eq!(t.resolve(&gone, None).name, "Dark");
        let pink: Appearance = Appearance { theme: "Nord".into(), accent: Some(hex(0xff2d95)), scale: 1.0 };
        let p: Palette = t.resolve(&pink, None);
        assert_eq!((p.name.as_str(), p.accent), ("Nord", hex(0xff2d95)));
        assert!(p.on_accent.contrast(p.accent) >= 4.5);
    }

    #[test]
    fn theme_files_overlay_a_base() {
        let b: Vec<Palette> = builtins();
        let p: Palette = parse_theme("base = \"nord\"\naccent = \"#ff00aa\"\n[stems]\ndrums = \"#010203\"\n", "mine", &b).unwrap();
        let nord: &Palette = b.iter().find(|x| x.name == "Nord").unwrap();
        assert_eq!((p.name.as_str(), p.accent, p.stems.drums), ("mine", hex(0xff00aa), hex(0x010203)));
        assert_eq!((p.bg, p.stems.bass, p.dark), (nord.bg, nord.stems.bass, true));
        // Without a base, `dark` picks the starting point.
        assert_eq!(parse_theme("dark = false", "l", &b).unwrap().bg, b[1].bg);
        assert_eq!(parse_theme("", "d", &b).unwrap().bg, b[0].bg);
        assert!(parse_theme("acent = \"#ff00aa\"", "x", &b).unwrap_err().contains("unknown key `acent`"));
        assert!(parse_theme("[stems]\nkazoo = \"#ff00aa\"", "x", &b).unwrap_err().contains("stems.kazoo"));
        assert!(parse_theme("accent = \"blue\"", "x", &b).unwrap_err().contains("not a colour"));
        assert!(parse_theme("base = \"Solarized\"", "x", &b).unwrap_err().contains("unknown base"));
        // A saved file reads back as the same palette.
        let mut table: toml::Table = toml::Table::try_from(nord).unwrap();
        table.remove("name");
        let back: Palette = parse_theme(&toml::to_string_pretty(&table).unwrap(), "Nord", &b).unwrap();
        assert_eq!(&back, nord);
    }
}
