use crate::font::{draw_text, measure_text};
use core_types::{AppState, Language};
use tiny_skia::{Color, FillRule, Paint, Path, PathBuilder, Pixmap, Rect, Stroke, Transform};

pub const PILL_WIDTH: u32 = 256;
pub const PILL_HEIGHT: u32 = 44;

/// Returns whether the floating pill window should be visible for `state`.
pub fn should_show_pill(state: &AppState) -> bool {
    matches!(
        state,
        AppState::Recording { .. }
            | AppState::Transcribing { .. }
            | AppState::Downloading { .. }
            | AppState::Done { .. }
    )
}

/// Animation and smoothing state for the floating pill.
#[derive(Debug, Clone)]
pub struct PillVisualState {
    pub state: AppState,
    pub rms_bars: [f32; 7],
    pub phase: f32,
    pub elapsed_secs: f32,
    pub morph: f32,
}

impl Default for PillVisualState {
    fn default() -> Self {
        Self {
            state: AppState::Idle,
            rms_bars: [0.0; 7],
            phase: 0.0,
            elapsed_secs: 0.0,
            morph: 0.0,
        }
    }
}

impl PillVisualState {
    pub fn set_state(&mut self, next: AppState) {
        let entering_recording =
            matches!(next, AppState::Recording { .. }) && !matches!(self.state, AppState::Recording { .. });
        if entering_recording {
            self.elapsed_secs = 0.0;
            self.phase = 0.0;
            self.morph = 0.15;
            self.rms_bars = [0.0; 7];
        }
        if let AppState::Recording { rms, .. } = &next {
            self.push_rms(*rms);
        } else {
            self.rms_bars = [0.0; 7];
        }
        if !should_show_pill(&next) {
            self.morph = 0.0;
            self.elapsed_secs = 0.0;
            self.phase = 0.0;
            self.rms_bars = [0.0; 7];
        }
        self.state = next;
    }

    pub fn advance(&mut self, dt_secs: f32) {
        self.phase = (self.phase + dt_secs * std::f32::consts::TAU) % (std::f32::consts::TAU * 4.0);
        if should_show_pill(&self.state) {
            self.morph = (self.morph + dt_secs * 9.0).min(1.0);
        }
        if let AppState::Recording { rms, .. } = &self.state {
            self.elapsed_secs += dt_secs;
            self.push_rms(*rms);
        }
    }

    fn push_rms(&mut self, rms: f32) {
        let clamped = rms.clamp(0.0, 1.0);
        for i in 0..6 {
            self.rms_bars[i] = self.rms_bars[i] * 0.42 + self.rms_bars[i + 1] * 0.58;
        }
        self.rms_bars[6] = self.rms_bars[6] * 0.30 + clamped * 0.70;
    }
}

fn rounded_rect_path(x: f32, y: f32, w: f32, h: f32, r: f32) -> Option<Path> {
    let r = r.min(w * 0.5).min(h * 0.5);
    let k = r * 0.552_284_8;
    let mut pb = PathBuilder::new();
    pb.move_to(x + r, y);
    pb.line_to(x + w - r, y);
    pb.cubic_to(x + w - r + k, y, x + w, y + r - k, x + w, y + r);
    pb.line_to(x + w, y + h - r);
    pb.cubic_to(x + w, y + h - r + k, x + w - r + k, y + h, x + w - r, y + h);
    pb.line_to(x + r, y + h);
    pb.cubic_to(x + r - k, y + h, x, y + h - r + k, x, y + h - r);
    pb.line_to(x, y + r);
    pb.cubic_to(x, y + r - k, x + r - k, y, x + r, y);
    pb.close();
    pb.finish()
}

fn circle_path(cx: f32, cy: f32, r: f32) -> Option<Path> {
    rounded_rect_path(cx - r, cy - r, r * 2.0, r * 2.0, r)
}

fn fill_circle(pixmap: &mut Pixmap, cx: f32, cy: f32, r: f32, color: Color) {
    if let Some(path) = circle_path(cx, cy, r) {
        let mut paint = Paint::default();
        paint.set_color(color);
        paint.anti_alias = true;
        pixmap.fill_path(&path, &paint, FillRule::Winding, Transform::identity(), None);
    }
}

fn draw_lang_badge(pixmap: &mut Pixmap, lang: Language, x: f32, y: f32, w: f32, h: f32) {
    if let Some(bg) = rounded_rect_path(x, y, w, h, 8.0) {
        let mut paint = Paint::default();
        paint.set_color(Color::from_rgba8(39, 39, 42, 245));
        paint.anti_alias = true;
        pixmap.fill_path(&bg, &paint, FillRule::Winding, Transform::identity(), None);

        let mut border = Paint::default();
        border.set_color(Color::from_rgba8(82, 82, 91, 220));
        border.anti_alias = true;
        let stroke = Stroke {
            width: 1.0,
            ..Default::default()
        };
        pixmap.stroke_path(&bg, &border, &stroke, Transform::identity(), None);
    }

    let label = format!("[{}]", lang.as_code());
    let scale = 1.5;
    let text_w = measure_text(&label, scale);
    let text_h = 7.0 * scale;
    let tx = x + (w - text_w) * 0.5;
    let ty = y + (h - text_h) * 0.5;
    draw_text(
        pixmap,
        &label,
        tx,
        ty,
        scale,
        Color::from_rgba8(244, 244, 245, 255),
    );
}

/// Renders the floating indicator pill into `pixmap` (expected size `PILL_WIDTH` x `PILL_HEIGHT`).
pub fn render_pill(pixmap: &mut Pixmap, visual: &PillVisualState) {
    pixmap.fill(Color::TRANSPARENT);
    if !should_show_pill(&visual.state) {
        return;
    }

    let w = pixmap.width() as f32;
    let h = pixmap.height() as f32;
    let ease = 1.0 - (1.0 - visual.morph.clamp(0.0, 1.0)).powi(3);
    let draw_w = (w * (0.72 + 0.28 * ease)).max(h);
    let offset_x = (w - draw_w) * 0.5;

    // Dark Dynamic Island pill background + subtle luminous rim
    if let Some(pill_path) =
        rounded_rect_path(offset_x + 1.0, 1.0, draw_w - 2.0, h - 2.0, (h - 2.0) * 0.5)
    {
        let mut bg = Paint::default();
        bg.set_color(Color::from_rgba8(18, 18, 22, 244));
        bg.anti_alias = true;
        pixmap.fill_path(&pill_path, &bg, FillRule::Winding, Transform::identity(), None);

        let mut border = Paint::default();
        border.set_color(Color::from_rgba8(255, 255, 255, 48));
        border.anti_alias = true;
        let stroke = Stroke {
            width: 1.0,
            ..Default::default()
        };
        pixmap.stroke_path(&pill_path, &border, &stroke, Transform::identity(), None);
    }

    match &visual.state {
        AppState::Recording { lang, .. } => {
            // Glowing mic aura + pulsing red dot
            let pulse = (visual.phase * 1.5).sin() * 0.5 + 0.5;
            let outer_alpha = (25.0 + pulse * 55.0) as u8;
            let glow_alpha = (55.0 + pulse * 85.0) as u8;
            fill_circle(
                pixmap,
                22.0,
                h * 0.5,
                11.0 + pulse * 3.5,
                Color::from_rgba8(239, 68, 68, outer_alpha),
            );
            fill_circle(
                pixmap,
                22.0,
                h * 0.5,
                7.5 + pulse * 2.2,
                Color::from_rgba8(239, 68, 68, glow_alpha),
            );
            fill_circle(
                pixmap,
                22.0,
                h * 0.5,
                5.0,
                Color::from_rgba8(248, 81, 73, 255),
            );

            // 7-bar gradient reactive waveform
            let bar_w = 5.0;
            let bar_gap = 4.5;
            let start_x = 42.0;
            let center_y = h * 0.5;
            let weights = [0.55_f32, 0.75, 0.92, 1.0, 0.92, 0.75, 0.55];

            for (i, (&level, &weight)) in visual.rms_bars.iter().zip(weights.iter()).enumerate() {
                let effective = (level * weight * 1.45).clamp(0.10, 1.0);
                let bar_h = 5.0 + effective * 22.0;
                let bx = start_x + (i as f32) * (bar_w + bar_gap);
                let by = center_y - bar_h * 0.5;
                if let Some(bar_path) = rounded_rect_path(bx, by, bar_w, bar_h, 2.5) {
                    let mut paint = Paint::default();
                    let t = i as f32 / 6.0;
                    let r = (248.0 - t * 14.0) as u8;
                    let g = (113.0 + t * 72.0 + effective * 30.0).min(255.0) as u8;
                    let b = (113.0 - t * 35.0) as u8;
                    paint.set_color(Color::from_rgba8(r, g, b, 245));
                    paint.anti_alias = true;
                    pixmap.fill_path(&bar_path, &paint, FillRule::Winding, Transform::identity(), None);
                }
            }

            // Live timer (0:04)
            let total_secs = visual.elapsed_secs.floor() as u32;
            let timer_str = format!("{}:{:02}", total_secs / 60, total_secs % 60);
            draw_text(
                pixmap,
                &timer_str,
                114.0,
                (h - 7.0 * 1.45) * 0.5,
                1.45,
                Color::from_rgba8(212, 212, 216, 245),
            );

            // [VI] / [EN] badge on the right
            draw_lang_badge(pixmap, *lang, w - 60.0, 10.0, 48.0, 24.0);
        }
        AppState::Transcribing { lang } => {
            // Animated 3-dot wave on the left
            for i in 0..3 {
                let wave = ((visual.phase * 2.0) - (i as f32) * 0.8).sin() * 0.5 + 0.5;
                let alpha = (110.0 + wave * 145.0) as u8;
                let r = 2.6 + wave * 1.1;
                fill_circle(
                    pixmap,
                    16.0 + (i as f32) * 9.0,
                    h * 0.5,
                    r,
                    Color::from_rgba8(56, 189, 248, alpha),
                );
            }

            // English status label
            draw_text(
                pixmap,
                "TRANSCRIBING",
                46.0,
                (h - 7.0 * 1.4) * 0.5,
                1.4,
                Color::from_rgba8(244, 244, 245, 255),
            );

            draw_lang_badge(pixmap, *lang, w - 58.0, 10.0, 48.0, 24.0);
        }
        AppState::Downloading { progress, .. } => {
            let clamped = progress.clamp(0.0, 1.0);
            let pct = (clamped * 100.0).round() as u32;

            // Cyan indicator dot
            fill_circle(
                pixmap,
                19.0,
                16.0,
                4.5,
                Color::from_rgba8(34, 211, 238, 255),
            );

            let label = format!("DOWNLOADING {}%", pct);
            draw_text(
                pixmap,
                &label,
                32.0,
                11.0,
                1.35,
                Color::from_rgba8(244, 244, 245, 255),
            );

            // Progress bar track + fill
            let track_x = 18.0;
            let track_y = 29.0;
            let track_w = w - 36.0;
            let track_h = 6.0;
            if let Some(track) = rounded_rect_path(track_x, track_y, track_w, track_h, 3.0) {
                let mut paint = Paint::default();
                paint.set_color(Color::from_rgba8(39, 39, 42, 255));
                paint.anti_alias = true;
                pixmap.fill_path(&track, &paint, FillRule::Winding, Transform::identity(), None);
            }

            let fill_w = (track_w * clamped).max(if clamped > 0.0 { 6.0 } else { 0.0 });
            if fill_w > 0.0 {
                if let Some(fill) = rounded_rect_path(track_x, track_y, fill_w, track_h, 3.0) {
                    let mut paint = Paint::default();
                    paint.set_color(Color::from_rgba8(34, 211, 238, 255));
                    paint.anti_alias = true;
                    pixmap.fill_path(&fill, &paint, FillRule::Winding, Transform::identity(), None);
                } else if let Some(rect) = Rect::from_xywh(track_x, track_y, fill_w, track_h) {
                    let mut paint = Paint::default();
                    paint.set_color(Color::from_rgba8(34, 211, 238, 255));
                    pixmap.fill_rect(rect, &paint, Transform::identity(), None);
                }
            }
        }
        AppState::Done { .. } => {
            // Emerald checkmark flash on paste
            fill_circle(
                pixmap,
                26.0,
                h * 0.5,
                10.0,
                Color::from_rgba8(16, 185, 129, 255),
            );
            let mut pb = PathBuilder::new();
            pb.move_to(21.5, h * 0.5 + 0.5);
            pb.line_to(24.8, h * 0.5 + 3.8);
            pb.line_to(31.0, h * 0.5 - 3.2);
            if let Some(check) = pb.finish() {
                let mut paint = Paint::default();
                paint.set_color(Color::from_rgba8(255, 255, 255, 255));
                paint.anti_alias = true;
                let stroke = Stroke {
                    width: 2.2,
                    ..Default::default()
                };
                pixmap.stroke_path(&check, &paint, &stroke, Transform::identity(), None);
            }
            draw_text(
                pixmap,
                "PASTED",
                46.0,
                (h - 7.0 * 1.55) * 0.5,
                1.55,
                Color::from_rgba8(167, 243, 208, 255),
            );
        }
        AppState::Idle
        | AppState::SyncLanguage(_)
        | AppState::Error(_)
        | AppState::UpdateAvailable { .. }
        | AppState::Shutdown => {}
    }
}

/// Converts a `tiny_skia::Pixmap` (premultiplied RGBA) into `0xAARRGGBB` `u32` pixels for `softbuffer`.
pub fn pixmap_to_argb_u32(pixmap: &Pixmap, dst: &mut [u32]) {
    for (dst_px, src_px) in dst.iter_mut().zip(pixmap.pixels().iter()) {
        let a = src_px.alpha() as u32;
        let r = src_px.red() as u32;
        let g = src_px.green() as u32;
        let b = src_px.blue() as u32;
        *dst_px = (a << 24) | (r << 16) | (g << 8) | b;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pill_visual_state_resets_cleanly_across_multiple_cycles() {
        let mut visual = PillVisualState::default();
        assert_eq!(visual.morph, 0.0);
        assert_eq!(visual.elapsed_secs, 0.0);

        // Cycle 1: Idle -> Recording -> advance -> 30Hz tick -> Transcribing -> Done -> Idle
        visual.set_state(AppState::Recording {
            lang: Language::Vi,
            rms: 0.8,
        });
        assert!((visual.morph - 0.15).abs() < 1e-6);
        assert_eq!(visual.elapsed_secs, 0.0);
        assert_eq!(visual.phase, 0.0);
        assert!(visual.rms_bars[6] > 0.0);

        visual.advance(0.5);
        assert!((visual.morph - 1.0).abs() < 1e-6);
        assert!(visual.elapsed_secs >= 0.5);
        assert!(visual.phase > 0.0);

        // Mid-recording 30Hz rms tick must preserve morph, elapsed_secs, and phase.
        let prev_elapsed = visual.elapsed_secs;
        let prev_phase = visual.phase;
        visual.set_state(AppState::Recording {
            lang: Language::Vi,
            rms: 0.4,
        });
        assert!((visual.morph - 1.0).abs() < 1e-6);
        assert_eq!(visual.elapsed_secs, prev_elapsed);
        assert_eq!(visual.phase, prev_phase);

        visual.set_state(AppState::Transcribing { lang: Language::Vi });
        assert_eq!(visual.rms_bars, [0.0; 7]);
        assert!((visual.morph - 1.0).abs() < 1e-6);

        visual.set_state(AppState::Done {
            text_preview: "xin chao".into(),
        });
        assert_eq!(visual.rms_bars, [0.0; 7]);

        visual.set_state(AppState::Idle);
        assert_eq!(visual.morph, 0.0);
        assert_eq!(visual.elapsed_secs, 0.0);
        assert_eq!(visual.phase, 0.0);
        assert_eq!(visual.rms_bars, [0.0; 7]);

        // Cycle 2: Idle -> Recording -> advance -> Error -> Recording (no Idle in between)
        visual.set_state(AppState::Recording {
            lang: Language::En,
            rms: 0.2,
        });
        assert!((visual.morph - 0.15).abs() < 1e-6);
        assert_eq!(visual.elapsed_secs, 0.0);
        assert_eq!(visual.phase, 0.0);
        // Must not carry Cycle 1's 0.8/0.4 rms history.
        assert!((visual.rms_bars[6] - 0.14).abs() < 1e-5);

        visual.advance(0.3);
        assert!((visual.morph - 1.0).abs() < 1e-6);
        assert!(visual.elapsed_secs > 0.0);

        visual.set_state(AppState::Error("mic error".into()));
        assert_eq!(visual.morph, 0.0);
        assert_eq!(visual.elapsed_secs, 0.0);
        assert_eq!(visual.phase, 0.0);
        assert_eq!(visual.rms_bars, [0.0; 7]);

        // Cycle 3: Error -> Recording -> Done -> Recording directly
        visual.set_state(AppState::Recording {
            lang: Language::Vi,
            rms: 0.5,
        });
        assert!((visual.morph - 0.15).abs() < 1e-6);
        assert_eq!(visual.elapsed_secs, 0.0);
        visual.advance(0.4);
        visual.set_state(AppState::Done {
            text_preview: "ok".into(),
        });
        visual.set_state(AppState::Recording {
            lang: Language::Vi,
            rms: 0.6,
        });
        assert!((visual.morph - 0.15).abs() < 1e-6);
        assert_eq!(visual.elapsed_secs, 0.0);
        assert_eq!(visual.phase, 0.0);
    }
}
