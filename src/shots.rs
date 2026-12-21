//! README screenshots: runs the real UI offscreen and rasterizes egui's meshes on the CPU.
//! Run: SHOTS_DIR=docs/screenshots DEMO_SONG=a.flac DEMO_SONG2=b.flac cargo test --release shots -- --ignored

use super::*;
use eframe::egui::epaint::{ClippedPrimitive, ImageData, Primitive, Vertex};
use eframe::egui::{Pos2, RawInput, TextureId, ViewportId};
use guitarpro::model::legacy::headers::Marker;
use guitarpro::{Beat, BeatStatus, Measure, MeasureHeader, Note, NoteType, Song, Track, Voice};
use std::collections::HashMap;
use std::io::Write;
use std::time::{Duration, Instant};

const SIZE: [f32; 2] = [1120.0, 900.0];
const PPP: f32 = 1.5;

/// 8-bar demo: power-chord riff, bass line, rock beat.
fn demo_song() -> Song {
    let mut song: Song = Song::default();
    song.name = "Midnight Riff".into();
    song.artist = "Demo Band".into();
    song.tempo = 120;
    song.tracks.clear();
    song.measure_headers.clear();
    for i in 0..8 {
        let mut h: MeasureHeader = MeasureHeader::default();
        h.number = i + 1;
        h.repeat_open = i == 0;
        h.repeat_close = if i == 3 { 1 } else { -1 };
        h.marker = match i {
            0 => Some(Marker { title: "Intro".into(), ..Default::default() }),
            4 => Some(Marker { title: "Verse".into(), ..Default::default() }),
            _ => None,
        };
        song.measure_headers.push(h);
    }
    // Chord root fret per measure; bars 5-8 repeat a 2-bar pattern.
    let roots: [i16; 8] = [0, 0, 3, 5, 5, 7, 5, 7];
    let eighth = |notes: Vec<(i8, i16)>| -> Beat {
        let mut b: Beat = Beat::default();
        b.duration.value = 8;
        b.status = BeatStatus::Normal;
        for (s, v) in notes {
            let mut n: Note = Note::default();
            n.string = s;
            n.value = v;
            n.kind = NoteType::Normal;
            b.notes.push(n);
        }
        b
    };
    let track = |name: &str, perc: bool, strings: Vec<(i8, i8)>, beats: &dyn Fn(usize) -> Vec<Beat>| -> Track {
        let mut t: Track = Track::default();
        t.name = name.into();
        t.percussion_track = perc;
        t.strings = strings;
        t.measures = (0..8)
            .map(|m| {
                let mut ms: Measure = Measure::default();
                ms.header_index = m;
                let mut v: Voice = Voice::default();
                v.beats = beats(m);
                ms.voices = vec![v];
                ms
            })
            .collect();
        t
    };
    let std_tuning: Vec<(i8, i8)> = vec![(1, 64), (2, 59), (3, 55), (4, 50), (5, 45), (6, 40)];
    song.tracks.push(track("Rhythm Guitar", false, std_tuning, &|m| {
        let r: i16 = roots[m];
        (0..8)
            .map(|e| match e {
                3 | 7 => eighth(vec![(6, r), (5, r + 2), (4, r + 2)]),
                6 if m == 3 => eighth(vec![(4, r + 4)]),
                _ => eighth(vec![(6, r), (5, r + 2)]),
            })
            .collect()
    }));
    song.tracks.push(track("Bass", false, vec![(1, 43), (2, 38), (3, 33), (4, 28)], &|m| {
        let r: i16 = roots[m];
        (0..8).map(|e| eighth(vec![(4, if e == 7 { r + 2 } else { r })])).collect()
    }));
    song.tracks.push(track("Drums", true, vec![(1, 0), (2, 0), (3, 0), (4, 0), (5, 0), (6, 0)], &|m| {
        (0..8)
            .map(|e| {
                let mut n: Vec<(i8, i16)> = vec![(1, if e == 0 && m == 0 { 49 } else { 42 })];
                if e == 0 || e == 5 {
                    n.push((3, 36));
                }
                if e == 2 || e == 6 {
                    n.push((2, 38));
                }
                if m == 3 && e >= 6 {
                    n = vec![(4, 48), (3, 36)];
                }
                eighth(n)
            })
            .collect()
    }));
    song
}

struct Tex {
    w: usize,
    h: usize,
    px: Vec<Color32>,
}

struct Canvas {
    w: usize,
    h: usize,
    px: Vec<[f32; 4]>,
}

impl Canvas {
    fn new(w: usize, h: usize) -> Self {
        Self { w, h, px: vec![[0.0, 0.0, 0.0, 1.0]; w * h] }
    }

    fn sample(t: &Tex, u: f32, v: f32) -> [f32; 4] {
        let x: f32 = (u * t.w as f32 - 0.5).clamp(0.0, (t.w - 1) as f32);
        let y: f32 = (v * t.h as f32 - 0.5).clamp(0.0, (t.h - 1) as f32);
        let (x0, y0): (usize, usize) = (x as usize, y as usize);
        let (x1, y1): (usize, usize) = ((x0 + 1).min(t.w - 1), (y0 + 1).min(t.h - 1));
        let (fx, fy): (f32, f32) = (x - x0 as f32, y - y0 as f32);
        let get = |xx: usize, yy: usize| t.px[yy * t.w + xx].to_array().map(f32::from);
        let (a, b, c, d) = (get(x0, y0), get(x1, y0), get(x0, y1), get(x1, y1));
        std::array::from_fn(|i| {
            let top: f32 = a[i] + (b[i] - a[i]) * fx;
            let bot: f32 = c[i] + (d[i] - c[i]) * fx;
            (top + (bot - top) * fy) / 255.0
        })
    }

    fn triangle(&mut self, v: [&Vertex; 3], tex: &Tex, clip: [usize; 4]) {
        let p: [Pos2; 3] = v.map(|x| Pos2::new(x.pos.x * PPP, x.pos.y * PPP));
        let edge = |a: Pos2, b: Pos2, c: Pos2| (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
        let area: f32 = edge(p[0], p[1], p[2]);
        if area.abs() < 1e-6 {
            return;
        }
        let minx: usize = (p.iter().map(|q| q.x).fold(f32::MAX, f32::min).floor().max(0.0) as usize).max(clip[0]);
        let miny: usize = (p.iter().map(|q| q.y).fold(f32::MAX, f32::min).floor().max(0.0) as usize).max(clip[1]);
        let maxx: usize = (p.iter().map(|q| q.x).fold(f32::MIN, f32::max).ceil().max(0.0) as usize).min(clip[2]);
        let maxy: usize = (p.iter().map(|q| q.y).fold(f32::MIN, f32::max).ceil().max(0.0) as usize).min(clip[3]);
        let cols: [[f32; 4]; 3] = v.map(|x| x.color.to_array().map(|c| f32::from(c) / 255.0));
        for y in miny..maxy {
            for x in minx..maxx {
                let c: Pos2 = Pos2::new(x as f32 + 0.5, y as f32 + 0.5);
                let w0: f32 = edge(p[1], p[2], c) / area;
                let w1: f32 = edge(p[2], p[0], c) / area;
                let w2: f32 = 1.0 - w0 - w1;
                if w0 < 0.0 || w1 < 0.0 || w2 < 0.0 {
                    continue;
                }
                let u: f32 = v[0].uv.x * w0 + v[1].uv.x * w1 + v[2].uv.x * w2;
                let vv: f32 = v[0].uv.y * w0 + v[1].uv.y * w1 + v[2].uv.y * w2;
                let t: [f32; 4] = Self::sample(tex, u, vv);
                let src: [f32; 4] = std::array::from_fn(|i| (cols[0][i] * w0 + cols[1][i] * w1 + cols[2][i] * w2) * t[i]);
                let dst: &mut [f32; 4] = &mut self.px[y * self.w + x];
                for i in 0..4 {
                    dst[i] = src[i] + dst[i] * (1.0 - src[3]);
                }
            }
        }
    }

    fn paint(&mut self, prims: &[ClippedPrimitive], textures: &HashMap<TextureId, Tex>) {
        for cp in prims {
            let Primitive::Mesh(mesh) = &cp.primitive else { continue };
            let Some(tex) = textures.get(&mesh.texture_id) else { continue };
            let r = cp.clip_rect;
            let clip: [usize; 4] = [
                (r.min.x * PPP).max(0.0) as usize,
                (r.min.y * PPP).max(0.0) as usize,
                ((r.max.x * PPP).ceil().max(0.0) as usize).min(self.w),
                ((r.max.y * PPP).ceil().max(0.0) as usize).min(self.h),
            ];
            for tri in mesh.indices.chunks_exact(3) {
                let vs: [&Vertex; 3] = [0, 1, 2].map(|i| &mesh.vertices[tri[i] as usize]);
                self.triangle(vs, tex, clip);
            }
        }
    }

    fn save_png(&self, path: &Path) {
        let rgba: Vec<u8> = self.px.iter().flat_map(|p| p.map(|c| (c.clamp(0.0, 1.0) * 255.0).round() as u8)).collect();
        let mut child = std::process::Command::new("ffmpeg")
            .args(["-loglevel", "error", "-y", "-f", "rawvideo", "-pixel_format", "rgba", "-video_size"])
            .arg(format!("{}x{}", self.w, self.h))
            .args(["-i", "-", "-frames:v", "1"])
            .arg(path)
            .stdin(std::process::Stdio::piped())
            .spawn()
            .expect("ffmpeg");
        child.stdin.take().unwrap().write_all(&rgba).unwrap();
        assert!(child.wait().unwrap().success(), "ffmpeg failed");
    }
}

struct Harness {
    ctx: egui::Context,
    textures: HashMap<TextureId, Tex>,
    last: Vec<ClippedPrimitive>,
    frames: u32,
}

impl Harness {
    fn new() -> Self {
        Self { ctx: egui::Context::default(), textures: HashMap::new(), last: Vec::new(), frames: 0 }
    }

    fn frame(&mut self, app: &mut App) {
        let mut raw: RawInput = RawInput {
            screen_rect: Some(egui::Rect::from_min_size(Pos2::ZERO, SIZE.into())),
            // Fake 20 fps clock so animations (window fade-in) complete.
            time: Some(f64::from(self.frames) * 0.05),
            predicted_dt: 0.05,
            ..Default::default()
        };
        raw.viewports.entry(ViewportId::ROOT).or_default().native_pixels_per_point = Some(PPP);
        self.frames += 1;
        let mut out = self.ctx.run_ui(raw, |ui| app.draw(ui));
        for (id, deltas) in &out.textures_delta.set {
            for d in deltas {
                let ImageData::Color(img) = &d.image;
                let [w, h]: [usize; 2] = img.resolution();
                match d.pos {
                    None => {
                        self.textures.insert(*id, Tex { w, h, px: img.pixels().to_vec() });
                    }
                    Some([x0, y0]) => {
                        let t: &mut Tex = self.textures.get_mut(id).expect("patch to unknown texture");
                        for y in 0..h {
                            let dst: usize = (y0 + y) * t.w + x0;
                            t.px[dst..dst + w].copy_from_slice(&img.pixels()[y * w..(y + 1) * w]);
                        }
                    }
                }
            }
        }
        // epaint asserts that every delta was handled.
        out.textures_delta.clear();
        self.last = self.ctx.tessellate(out.shapes, out.pixels_per_point);
    }

    fn shot(&mut self, app: &mut App, path: &Path) {
        for _ in 0..12 {
            self.frame(app);
        }
        let mut c: Canvas = Canvas::new((SIZE[0] * PPP) as usize, (SIZE[1] * PPP) as usize);
        c.paint(&self.last, &self.textures);
        c.save_png(path);
        eprintln!("wrote {}", path.display());
    }

    fn until(&mut self, app: &mut App, secs: u64, done: impl Fn(&App) -> bool) {
        let end: Instant = Instant::now() + Duration::from_secs(secs);
        while !done(app) {
            assert!(Instant::now() < end, "timeout");
            self.frame(app);
            std::thread::sleep(Duration::from_millis(50));
        }
    }
}

#[test]
#[ignore]
fn shots() {
    let out: PathBuf = PathBuf::from(std::env::var("SHOTS_DIR").expect("SHOTS_DIR"));
    let song: PathBuf = PathBuf::from(std::env::var("DEMO_SONG").expect("DEMO_SONG"));
    let fresh: PathBuf = PathBuf::from(std::env::var("DEMO_SONG2").expect("DEMO_SONG2"));
    std::fs::create_dir_all(&out).unwrap();
    let tab: PathBuf = std::env::temp_dir().join("Midnight Riff.gp5");
    std::fs::write(&tab, demo_song().write((5, 1, 0), None).unwrap()).unwrap();

    let mut h: Harness = Harness::new();

    // 1. Separation in progress (uncached song).
    let mut app: App = App::create(&h.ctx, AudioSettings::default(), vec![fresh]);
    h.until(&mut app, 120, |a| a.job.as_ref().is_some_and(|j| j.status.lock().unwrap().progress > 0.4));
    h.shot(&mut app, &out.join("separating.png"));
    if let Some(j) = &app.job {
        j.cancel.store(true, Ordering::Relaxed);
    }

    // 2. Mixer + guitar tab with playback cursor.
    let mut app: App = App::create(&h.ctx, AudioSettings::default(), vec![song, tab]);
    h.until(&mut app, 300, |a| a.track.is_some() && a.tabs.doc.is_some());
    app.mixer.channels[4].mute.store(true, Ordering::Relaxed);
    app.mixer.channels[3].volume.set(0.6);
    app.mixer.seek_frames((19.3 * f64::from(SAMPLE_RATE)) as usize);
    app.message = None;
    h.shot(&mut app, &out.join("main.png"));

    // 3. Drum notation alone.
    app.tabs.view.tracks = vec![2];
    app.mixer.seek_frames((5.1 * f64::from(SAMPLE_RATE)) as usize);
    h.shot(&mut app, &out.join("drums.png"));

    // 4. Audio settings.
    app.tabs.view.tracks = vec![0, 1, 2];
    app.settings = Some(SettingsDialog::new(&app.audio, &app.model));
    h.shot(&mut app, &out.join("settings.png"));
}

/// `SHOTS_DIR=… DEMO_SONG=… cargo test transcription_shots -- --ignored` (needs the MuScriptor model).
#[test]
#[ignore]
fn transcription_shots() {
    let out: PathBuf = PathBuf::from(std::env::var("SHOTS_DIR").expect("SHOTS_DIR"));
    let song: PathBuf = PathBuf::from(std::env::var("DEMO_SONG").expect("DEMO_SONG"));
    std::fs::create_dir_all(&out).unwrap();
    let mut h: Harness = Harness::new();
    let mut app: App = App::create(&h.ctx, AudioSettings::default(), vec![song]);
    h.until(&mut app, 300, |a| a.track.is_some());
    if let Some(d) = &app.song_dir {
        saved_tabs(d).into_iter().for_each(|p| drop(std::fs::remove_file(p)));
    }
    app.tabs = Tabs::default();
    app.start_transcription();
    h.until(&mut app, 120, |a| a.transcription.as_ref().is_some_and(|j| j.status.lock().unwrap().progress > 0.3));
    h.shot(&mut app, &out.join("transcribing.png"));
    h.until(&mut app, 600, |a| a.transcription.is_none());
    assert!(app.tabs.doc.is_some(), "no tab: {:?}", app.message);
    h.shot(&mut app, &out.join("transcribed.png"));
    app.set_tuning(crate::transcribe::tuning::Tuning::from_key("c-standard").unwrap());
    h.until(&mut app, 60, |a| a.transcription.is_none());
    h.shot(&mut app, &out.join("transcribed-c-standard.png"));
    app.settings = Some(SettingsDialog::new(&app.audio, &app.model));
    h.shot(&mut app, &out.join("settings-transcription.png"));
}
