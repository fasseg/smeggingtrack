//! Notices in the bottom-right corner: info fades out after a few seconds, errors stay until closed.

use crate::theme::{self, icon, Palette};
use eframe::egui::{self, Align2, Color32, CornerRadius, Margin, Order, RichText, Stroke};
use std::sync::Arc;

const SHOW_SECS: f64 = 5.0;
const MAX: usize = 4;
const WIDTH: f32 = 380.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Info,
    Success,
    Error,
}

#[derive(Debug)]
struct Toast {
    text: String,
    kind: Kind,
    /// egui time it disappears; `None` for errors.
    until: Option<f64>,
}

#[derive(Debug, Default)]
pub struct Toasts {
    items: Vec<Toast>,
}

impl Toasts {
    pub fn push(&mut self, ctx: &egui::Context, text: impl Into<String>, kind: Kind) {
        let text: String = text.into();
        let now: f64 = ctx.input(|i| i.time);
        self.items.retain(|t| t.text != text);
        self.items.push(Toast { text, kind, until: (kind != Kind::Error).then_some(now + SHOW_SECS) });
        if self.items.len() > MAX {
            self.items.remove(0);
        }
        ctx.request_repaint();
    }

    pub fn clear(&mut self) {
        self.items.clear();
    }

    /// Last message, for test diagnostics.
    #[cfg(test)]
    pub fn last(&self) -> Option<&str> {
        self.items.last().map(|t| t.text.as_str())
    }

    /// `pinned`: shown first and not closable while it lasts (e.g. a broken audio device).
    /// `bottom`: height kept free at the bottom of the window.
    pub fn show(&mut self, ctx: &egui::Context, pinned: Option<&str>, bottom: f32) {
        let now: f64 = ctx.input(|i| i.time);
        self.items.retain(|t| t.until.is_none_or(|u| u > now));
        if let Some(next) = self.items.iter().filter_map(|t| t.until).reduce(f64::min) {
            ctx.request_repaint_after(std::time::Duration::from_secs_f64((next - now).max(0.0)));
        }
        if self.items.is_empty() && pinned.is_none() {
            return;
        }
        let p: Arc<Palette> = theme::palette(ctx);
        let mut close: Option<usize> = None;
        egui::Area::new(egui::Id::unique("toasts"))
            .order(Order::Foreground)
            .anchor(Align2::RIGHT_BOTTOM, [-16.0, -16.0 - bottom])
            .show(ctx, |ui| {
                ui.set_max_width(WIDTH);
                if let Some(text) = pinned {
                    card(ui, &p, Kind::Error, text, false);
                }
                for (i, t) in self.items.iter().enumerate() {
                    if card(ui, &p, t.kind, &t.text, true) {
                        close = Some(i);
                    }
                }
            });
        if let Some(i) = close {
            self.items.remove(i);
        }
    }
}

/// One notice; returns true when its close button was clicked.
fn card(ui: &mut egui::Ui, p: &Palette, kind: Kind, text: &str, closable: bool) -> bool {
    let (sym, col): (&str, Color32) = match kind {
        Kind::Info => (icon::INFO, p.accent.into()),
        Kind::Success => (icon::CHECK_CIRCLE, p.success.into()),
        Kind::Error => (icon::WARNING, p.error.into()),
    };
    let mut closed: bool = false;
    egui::Frame::new()
        .fill(p.surface.into())
        .stroke(Stroke::new(1.0, col))
        .corner_radius(CornerRadius::same(8))
        .inner_margin(Margin::symmetric(12, 9))
        .shadow(ui.visuals().popup_shadow)
        .show(ui, |ui| {
            ui.set_width(WIDTH - 24.0);
            ui.horizontal_top(|ui| {
                ui.label(theme::ic(sym).size(18.0).color(col));
                // Fixed text column so the close button stays on the right edge.
                let text_w: f32 = WIDTH - 24.0 - 30.0 - if closable { 30.0 } else { 0.0 };
                ui.allocate_ui_with_layout(egui::Vec2::new(text_w, 0.0), egui::Layout::top_down(egui::Align::Min), |ui| {
                    ui.set_width(text_w);
                    ui.add(egui::Label::new(RichText::new(text).color(Color32::from(p.text))).wrap());
                });
                if closable {
                    closed = ui.add(egui::Button::new(theme::ic(icon::X)).frame(false)).on_hover_text("Dismiss").clicked();
                }
            });
        });
    ui.add_space(6.0);
    closed
}
