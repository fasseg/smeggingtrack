//! Load tab files (Guitar Pro 3-8, MusicXML, MuseScore, ASCII) into `TabDoc`.

use super::{MeasureInfo, TabBeat, TabDoc, TabNote, TabScore, TabTrack, TrackKind};
use anyhow::{anyhow, bail, Context, Result};
use guitarpro::convert::optimized::legacy::build_timeline;
use guitarpro::model::legacy::key_signature::{Duration, DURATION_QUARTER_TIME as Q};
use guitarpro::model::optimized::timeline::{Arrangement, MeasureDef};
use guitarpro::{BeatStatus, MeasureHeader, NoteType, Song};
use std::collections::BTreeMap;
use std::io::Read;
use std::path::Path;

pub const TAB_EXT: [&str; 10] = ["gp", "gp3", "gp4", "gp5", "gpx", "xml", "musicxml", "mxl", "mscz", "txt"];
const MAX_FILE: u64 = 32 << 20;
const MAX_XML: u64 = 64 << 20;

pub fn is_tab_file(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| TAB_EXT.contains(&e.to_ascii_lowercase().as_str()))
}

pub fn load(path: &Path) -> Result<TabDoc> {
    let size: u64 = std::fs::metadata(path)?.len();
    anyhow::ensure!(size <= MAX_FILE, "tab file too large ({size} bytes)");
    let data: Vec<u8> = std::fs::read(path)?;
    let ext: String = path.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
    if ext == "txt" {
        return Ok(TabDoc::Text(String::from_utf8_lossy(&data).into_owned()));
    }
    // The parser may panic on malformed input.
    let res: std::thread::Result<Result<TabScore>> =
        std::panic::catch_unwind(|| load_score(&ext, &data));
    match res {
        Ok(r) => r.map(TabDoc::Score),
        Err(_) => bail!("the tab file is malformed (parser crashed)"),
    }
}

fn load_score(ext: &str, data: &[u8]) -> Result<TabScore> {
    let mut song: Song = Song::default();
    // These store total passes; the crate expects passes - 1.
    let gpif: bool = matches!(ext, "gp" | "gpx" | "xml" | "musicxml" | "mxl");
    match ext {
        "gp3" | "gp4" | "gp5" => read_legacy(&mut song, data)?,
        "gpx" => {
            anyhow::ensure!(data.len() >= 8 && &data[..4] == b"BCFZ", "not a GP6 file");
            let claimed: i32 = i32::from_le_bytes([data[4], data[5], data[6], data[7]]);
            anyhow::ensure!((0..=256 << 20).contains(&claimed), "implausible GP6 size");
            song.read_gpx(data).map_err(|e| anyhow!("{e}"))?
        }
        "gp" => song.read_gp(data).map_err(|e| anyhow!("{e}"))?,
        "mscz" => {
            let f = guitarpro::read_mscz_bytes(data).map_err(|e| anyhow!("{e}"))?;
            song = guitarpro::convert::legacy::loaded_score_to_legacy_song(
                &guitarpro::convert::mscz::mscx_to_loaded_score(&f.mscx).score,
            );
        }
        "xml" | "musicxml" => song = musicxml(std::str::from_utf8(data)?)?,
        "mxl" => song = musicxml(&mxl_root(data)?)?,
        _ => bail!("unsupported tab format .{ext}"),
    }
    let mut score: TabScore = convert(&mut song, gpif);
    if ext == "gp" {
        overlay_gpif_drums(&mut score, &song, data);
    }
    Ok(score)
}

fn read_legacy(song: &mut Song, data: &[u8]) -> Result<()> {
    anyhow::ensure!(data.len() > 31, "file too short");
    let n: usize = usize::from(data[0]).min(30);
    let ver: String = String::from_utf8_lossy(&data[1..1 + n]).into_owned();
    let r = if ver.contains("v3.") {
        song.read_gp3(data)
    } else if ver.contains("v4.") {
        song.read_gp4(data)
    } else if ver.contains("v5.") {
        song.read_gp5(data)
    } else {
        bail!("unknown Guitar Pro version '{ver}'");
    };
    r.map_err(|e| anyhow!("{e}"))
}

fn musicxml(s: &str) -> Result<Song> {
    use guitarpro::convert::guitarpro::{musicxml_timewise_to_legacy_song, musicxml_to_legacy_song};
    use guitarpro::model::musicxml::{ScorePartwise, ScoreTimewise};
    // quick-xml serde can't handle DOCTYPE.
    let s: String = match s.find("<!DOCTYPE") {
        Some(i) => {
            let j: usize = i + s[i..].find('>').map_or(0, |k| k + 1);
            format!("{}{}", &s[..i], &s[j..])
        }
        None => s.to_owned(),
    };
    Ok(if s.contains("<score-timewise") {
        musicxml_timewise_to_legacy_song(quick_xml::de::from_str::<ScoreTimewise>(&s)?)
    } else {
        musicxml_to_legacy_song(&quick_xml::de::from_str::<ScorePartwise>(&s)?)
    })
}

fn zip_entry(zip: &mut zip::ZipArchive<std::io::Cursor<&[u8]>>, name: &str) -> Result<String> {
    let f = zip.by_name(name)?;
    let mut s: String = String::new();
    f.take(MAX_XML).read_to_string(&mut s)?;
    Ok(s)
}

/// Compressed MusicXML: root file named in META-INF/container.xml.
fn mxl_root(data: &[u8]) -> Result<String> {
    let mut zip: zip::ZipArchive<std::io::Cursor<&[u8]>> = zip::ZipArchive::new(std::io::Cursor::new(data))?;
    let container: String = zip_entry(&mut zip, "META-INF/container.xml")?;
    let doc: roxmltree::Document<'_> = roxmltree::Document::parse(&container)?;
    let root: String = doc
        .descendants()
        .find(|n| n.has_tag_name("rootfile"))
        .and_then(|n| n.attribute("full-path"))
        .context("no rootfile in .mxl")?
        .to_owned();
    zip_entry(&mut zip, &root)
}

fn beat_ticks(d: &Duration) -> i64 {
    let mut t: i64 = Q * 4 / i64::from(d.value.max(1));
    if d.dotted {
        t += t / 2;
    } else if d.double_dotted {
        t += t * 3 / 4;
    }
    t * i64::from(d.tuplet_times.max(1)) / i64::from(d.tuplet_enters.max(1))
}

fn measure_ticks(h: &MeasureHeader) -> i64 {
    (i64::from(h.time_signature.numerator.max(1)) * Q * 4 / i64::from(h.time_signature.denominator.value.max(1))).max(1)
}

fn convert(song: &mut Song, gpif: bool) -> TabScore {
    // Normalize GPIF repeat counts to the crate's "passes - 1" convention.
    if gpif {
        for h in song.measure_headers.iter_mut() {
            if h.repeat_close > 0 {
                h.repeat_close -= 1;
            }
        }
    }

    // Tempo map: header tempos (GPIF/XML) + GP3-5 mix-table changes.
    let mut tempo: f32 = f32::from(song.tempo.max(1));
    let mut measures: Vec<MeasureInfo> = Vec::with_capacity(song.measure_headers.len());
    for (m, h) in song.measure_headers.iter().enumerate() {
        if h.tempo > 0 {
            tempo = h.tempo as f32;
        }
        let mix: Option<f32> = song
            .tracks
            .iter()
            .filter_map(|t| t.measures.get(m))
            .flat_map(|ms| ms.voices.iter().flat_map(|v| v.beats.iter()))
            .find_map(|b| b.effect.mix_table_change.as_ref().and_then(|c| c.tempo.as_ref()))
            .map(|it| f32::from(it.value))
            .filter(|v| *v > 0.0);
        if let Some(t) = mix {
            tempo = t;
        }
        measures.push(MeasureInfo {
            num: h.time_signature.numerator.max(1) as u8,
            den: h.time_signature.denominator.value.clamp(1, 64) as u8,
            tempo,
            marker: h.marker.as_ref().map(|mk| mk.title.clone()).filter(|s| !s.is_empty()),
            repeat_open: h.repeat_open,
            repeat_close: if h.repeat_close >= 0 { (h.repeat_close as u8).saturating_add(1) } else { 0 },
        });
    }

    let tracks: Vec<TabTrack> = song.tracks.iter().map(|t| convert_track(t, &song.measure_headers)).collect();

    // Playback order with repeats/voltas/D.C./D.S. expanded.
    let defs: Vec<MeasureDef> = build_timeline(song);
    let order: Vec<usize> = Arrangement::resolve(&defs).order.iter().map(|i| usize::from(i.0)).collect();
    let mut timeline: Vec<(usize, f64)> = Vec::with_capacity(order.len());
    let mut t: f64 = 0.0;
    for m in order.into_iter().filter(|m| *m < measures.len()) {
        timeline.push((m, t));
        t += measures[m].seconds();
    }

    TabScore { title: song.name.clone(), artist: song.artist.clone(), measures, tracks, timeline }
}

fn convert_track(t: &guitarpro::Track, headers: &[MeasureHeader]) -> TabTrack {
    let drums: bool = t.percussion_track;
    // Staff lines ordered by pitch, highest first.
    let mut strings: Vec<(i8, i8)> = t.strings.clone();
    strings.sort_by(|a, b| b.1.cmp(&a.1));
    let kind: TrackKind = if drums {
        TrackKind::Drums
    } else {
        TrackKind::Strings(strings.iter().map(|s| s.1.max(0) as u8).collect())
    };
    let measures: Vec<Vec<TabBeat>> = headers
        .iter()
        .enumerate()
        .map(|(m, h)| {
            let len: i64 = measure_ticks(h);
            let mut by_tick: BTreeMap<i64, TabBeat> = BTreeMap::new();
            let Some(measure) = t.measures.get(m) else { return Vec::new() };
            for voice in &measure.voices {
                let mut tick: i64 = 0;
                for b in &voice.beats {
                    if b.status == BeatStatus::Empty {
                        continue;
                    }
                    let d: i64 = beat_ticks(&b.duration);
                    let (n, m): (u8, u8) = (b.duration.tuplet_enters, b.duration.tuplet_times);
                    let tuplet: Option<(u8, u8)> = (n > 0 && m > 0 && n != m).then_some((n, m));
                    let notes: Vec<TabNote> = b
                        .notes
                        .iter()
                        .filter(|n| !matches!(n.kind, NoteType::Rest))
                        .filter_map(|n| {
                            let key: u8 = if drums {
                                n.value.clamp(0, 127) as u8
                            } else {
                                strings.iter().position(|s| s.0 == n.string)? as u8
                            };
                            Some(TabNote {
                                key,
                                fret: n.value.clamp(0, 99) as u8,
                                tie: matches!(n.kind, NoteType::Tie),
                                dead: matches!(n.kind, NoteType::Dead),
                            })
                        })
                        .collect();
                    if b.status != BeatStatus::Rest && !notes.is_empty() && tick < len {
                        let e: &mut TabBeat = by_tick.entry(tick).or_insert_with(|| TabBeat {
                            pos: tick as f32 / len as f32,
                            len: 1.0,
                            notes: Vec::new(),
                            tuplet: None,
                        });
                        // Voices sharing a tick: the shortest beat sets length and tuplet.
                        let l: f32 = d as f32 / (4 * Q) as f32;
                        if l < e.len - 1e-6 {
                            (e.len, e.tuplet) = (l, tuplet);
                        } else if (l - e.len).abs() <= 1e-6 && e.tuplet.is_none() {
                            e.tuplet = tuplet;
                        }
                        e.notes.extend(notes);
                    }
                    tick += d;
                }
            }
            by_tick.into_values().collect()
        })
        .collect();
    TabTrack { name: if t.name.trim().is_empty() { "Track".into() } else { t.name.trim().to_owned() }, kind, measures }
}

/// GP7/8 drum notes: the crate drops the drum identity, so read it from score.gpif.
fn overlay_gpif_drums(score: &mut TabScore, song: &Song, data: &[u8]) {
    if !song.tracks.iter().any(|t| t.percussion_track) {
        return;
    }
    let Ok(xml) = zip::ZipArchive::new(std::io::Cursor::new(data))
        .map_err(anyhow::Error::from)
        .and_then(|mut z| zip_entry(&mut z, "Content/score.gpif"))
    else {
        return;
    };
    let Ok(doc) = roxmltree::Document::parse_with_options(
        &xml,
        roxmltree::ParsingOptions { allow_dtd: true, ..Default::default() },
    ) else {
        return;
    };
    let Some(parsed) = GpifDrums::parse(&doc) else { return };
    if parsed.tracks.len() != score.tracks.len() {
        return;
    }
    for (ti, track) in score.tracks.iter_mut().enumerate() {
        if let (TrackKind::Drums, Some(Some(measures))) = (&track.kind, parsed.tracks.get(ti)) {
            track.measures = measures.clone_beats();
        }
    }
}

fn child<'a, 'i>(n: roxmltree::Node<'a, 'i>, tag: &str) -> Option<roxmltree::Node<'a, 'i>> {
    n.children().find(|c| c.has_tag_name(tag))
}

fn text(n: Option<roxmltree::Node<'_, '_>>) -> String {
    n.and_then(|x| x.text()).unwrap_or("").trim().to_owned()
}

struct DrumMeasures(Vec<Vec<(f32, f32, Vec<u8>)>>);

impl DrumMeasures {
    fn clone_beats(&self) -> Vec<Vec<TabBeat>> {
        self.0
            .iter()
            .map(|m| {
                m.iter()
                    .map(|(pos, len, keys)| TabBeat {
                        pos: *pos,
                        len: *len,
                        notes: keys.iter().map(|k| TabNote { key: *k, fret: 0, tie: false, dead: false }).collect(),
                        tuplet: None,
                    })
                    .collect()
            })
            .collect()
    }
}

struct GpifDrums {
    /// Per track: Some(measures) for drum kits.
    tracks: Vec<Option<DrumMeasures>>,
}

impl GpifDrums {
    fn parse(doc: &roxmltree::Document<'_>) -> Option<Self> {
        use std::collections::HashMap;
        let root = doc.root_element();
        let ids = |s: &str| -> Vec<i64> { s.split_whitespace().filter_map(|x| x.parse().ok()).collect() };
        let by_id = |section: &str, tag: &str| -> HashMap<i64, roxmltree::Node<'_, '_>> {
            child(root, section)
                .map(|s| {
                    s.children()
                        .filter(|c| c.has_tag_name(tag))
                        .filter_map(|c| Some((c.attribute("id")?.parse().ok()?, c)))
                        .collect()
                })
                .unwrap_or_default()
        };

        // Per-track articulation → MIDI note table (None if not a drum kit).
        let tracks_node = child(root, "Tracks")?;
        let art_maps: Vec<Option<Vec<u8>>> = tracks_node
            .children()
            .filter(|c| c.has_tag_name("Track"))
            .map(|t| {
                let set = t.descendants().find(|d| d.has_tag_name("InstrumentSet"))?;
                if text(child(set, "Type")) != "drumKit" {
                    return None;
                }
                Some(
                    set.descendants()
                        .filter(|d| d.has_tag_name("Articulation"))
                        .map(|a| {
                            let out: String = text(child(a, "OutputMidiNumber"));
                            let inp: String = text(child(a, "InputMidiNumbers"));
                            out.parse::<u8>()
                                .ok()
                                .or_else(|| inp.split_whitespace().next().and_then(|x| x.parse().ok()))
                                .unwrap_or(0)
                        })
                        .collect(),
                )
            })
            .collect();

        let bars = by_id("Bars", "Bar");
        let voices = by_id("Voices", "Voice");
        let beats = by_id("Beats", "Beat");
        let notes = by_id("Notes", "Note");
        let rhythms = by_id("Rhythms", "Rhythm");

        let rhythm_len = |rid: i64| -> f64 {
            let Some(r) = rhythms.get(&rid) else { return 0.25 };
            let base: f64 = match text(child(*r, "NoteValue")).as_str() {
                "Whole" => 1.0,
                "Half" => 0.5,
                "Quarter" => 0.25,
                "Eighth" => 0.125,
                "16th" => 0.0625,
                "32nd" => 0.03125,
                "64th" => 0.015625,
                "128th" => 0.0078125,
                _ => 0.25,
            };
            let dots: u32 = child(*r, "AugmentationDot").and_then(|d| d.attribute("count")?.parse().ok()).unwrap_or(0);
            let mut len: f64 = base * (2.0 - 0.5f64.powi(dots as i32));
            if let Some(tp) = child(*r, "PrimaryTuplet") {
                let num: f64 = tp.attribute("num").and_then(|x| x.parse().ok()).unwrap_or(1.0);
                let den: f64 = tp.attribute("den").and_then(|x| x.parse().ok()).unwrap_or(1.0);
                if num > 0.0 {
                    len *= den / num;
                }
            }
            len
        };
        let note_midi = |nid: i64, arts: &[u8]| -> Option<u8> {
            let n = notes.get(&nid)?;
            // Older files carry an explicit Midi property.
            let midi: Option<u8> = n
                .descendants()
                .find(|d| d.has_tag_name("Property") && d.attribute("name") == Some("Midi"))
                .and_then(|p| text(child(p, "Number")).parse().ok());
            midi.or_else(|| {
                let idx: usize = text(child(*n, "InstrumentArticulation")).parse().ok()?;
                arts.get(idx).copied()
            })
        };

        let master = child(root, "MasterBars")?;
        let mut out: Vec<Option<Vec<Vec<(f32, f32, Vec<u8>)>>>> =
            art_maps.iter().map(|a| a.as_ref().map(|_| Vec::new())).collect();
        for mb in master.children().filter(|c| c.has_tag_name("MasterBar")) {
            let time: String = text(child(mb, "Time"));
            let (n, d): (f64, f64) = time
                .split_once('/')
                .and_then(|(a, b)| Some((a.parse().ok()?, b.parse().ok()?)))
                .unwrap_or((4.0, 4.0));
            let measure_len: f64 = (n / d.max(1.0)).max(1e-6);
            let bar_ids: Vec<i64> = ids(&text(child(mb, "Bars")));
            for (ti, arts) in art_maps.iter().enumerate() {
                let (Some(arts), Some(Some(dst))) = (arts, out.get_mut(ti)) else { continue };
                let mut by_pos: BTreeMap<u32, (f32, f32, Vec<u8>)> = BTreeMap::new();
                if let Some(bar) = bar_ids.get(ti).and_then(|b| bars.get(b)) {
                    for vid in ids(&text(child(*bar, "Voices"))).into_iter().filter(|v| *v >= 0) {
                        let Some(voice) = voices.get(&vid) else { continue };
                        let mut pos: f64 = 0.0;
                        for bid in ids(&text(child(*voice, "Beats"))) {
                            let Some(beat) = beats.get(&bid) else { continue };
                            let rid: i64 = child(*beat, "Rhythm").and_then(|r| r.attribute("ref")?.parse().ok()).unwrap_or(-1);
                            let len: f64 = rhythm_len(rid);
                            let keys: Vec<u8> =
                                ids(&text(child(*beat, "Notes"))).into_iter().filter_map(|nid| note_midi(nid, arts)).collect();
                            if !keys.is_empty() && pos < measure_len {
                                let frac: f32 = (pos / measure_len) as f32;
                                let e = by_pos.entry((frac * 100_000.0) as u32).or_insert((frac, 1.0, Vec::new()));
                                e.1 = e.1.min(len as f32);
                                e.2.extend(keys);
                            }
                            pos += len;
                        }
                    }
                }
                dst.push(by_pos.into_values().collect());
            }
        }
        Some(Self { tracks: out.into_iter().map(|o| o.map(DrumMeasures)).collect() })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use guitarpro::{Beat, Measure, MeasureHeader, Note, Track, Voice};
    use std::path::PathBuf;

    fn synth_song() -> Song {
        let mut song: Song = Song::default();
        song.name = "Test Song".into();
        song.artist = "Test Artist".into();
        song.tempo = 100;
        song.tracks.clear();
        song.measure_headers.clear();
        for i in 0..4 {
            let mut h: MeasureHeader = MeasureHeader::default();
            h.number = i + 1;
            h.repeat_open = i == 1;
            h.repeat_close = if i == 2 { 1 } else { -1 };
            song.measure_headers.push(h);
        }
        // (name, percussion, strings, notes per beat: (string, value))
        let specs: [(&str, bool, Vec<(i8, i8)>, Vec<(i8, i16)>); 3] = [
            ("Guitar", false, vec![(1, 64), (2, 59), (3, 55), (4, 50), (5, 45), (6, 40)], vec![(6, 0), (5, 2), (4, 2), (3, 1)]),
            ("Bass", false, vec![(1, 43), (2, 38), (3, 33), (4, 28)], vec![(4, 0), (4, 3), (3, 2), (3, 0)]),
            ("Drums", true, vec![(1, 0), (2, 0), (3, 0), (4, 0), (5, 0), (6, 0)], vec![(1, 36), (1, 38), (1, 36), (1, 42)]),
        ];
        for (ci, (name, perc, strings, notes)) in specs.into_iter().enumerate() {
            let mut t: Track = Track::default();
            t.name = name.into();
            t.percussion_track = perc;
            t.strings = strings;
            t.channel_index = if perc { 9 } else { ci };
            t.measures.clear();
            for hi in 0..4 {
                let mut m: Measure = Measure::default();
                m.header_index = hi;
                let mut v: Voice = Voice::default();
                for (s, val) in &notes {
                    let mut b: Beat = Beat::default();
                    b.duration.value = 4;
                    b.status = BeatStatus::Normal;
                    let mut n: Note = Note::default();
                    n.string = *s;
                    n.value = *val;
                    n.kind = NoteType::Normal;
                    b.notes.push(n);
                    v.beats.push(b);
                }
                m.voices = vec![v];
                t.measures.push(m);
            }
            song.tracks.push(t);
        }
        song
    }

    fn check(doc: TabDoc, fmt: &str) {
        let TabDoc::Score(s) = doc else { panic!("{fmt}: not a score") };
        assert_eq!(s.tracks.len(), 3, "{fmt}: tracks");
        assert_eq!(s.measures.len(), 4, "{fmt}: measures");
        let order: Vec<usize> = s.timeline.iter().map(|(m, _)| *m).collect();
        eprintln!("{fmt}: tempo {} order {order:?}", s.measures[0].tempo);
        for t in &s.tracks {
            let first: Vec<String> = t.measures[0]
                .iter()
                .map(|b| format!("{:.2}:{:?}", b.pos, b.notes.iter().map(|n| (n.key, n.fret)).collect::<Vec<_>>()))
                .collect();
            eprintln!("  {} {:?} -> {}", t.name, matches!(t.kind, TrackKind::Drums), first.join(" "));
            assert_eq!(t.measures[0].len(), 4, "{fmt}/{}: beats", t.name);
        }
        let drums: &TabTrack = &s.tracks[2];
        assert!(matches!(drums.kind, TrackKind::Drums), "{fmt}: drum kind");
        let keys: Vec<u8> = drums.measures[0].iter().map(|b| b.notes[0].key).collect();
        assert_eq!(keys, vec![36, 38, 36, 42], "{fmt}: drum keys");
        let gtr: Vec<(u8, u8)> = s.tracks[0].measures[0].iter().map(|b| (b.notes[0].key, b.notes[0].fret)).collect();
        assert_eq!(gtr, vec![(5, 0), (4, 2), (3, 2), (2, 1)], "{fmt}: guitar strings/frets");
        assert_eq!(order, vec![0, 1, 2, 1, 2, 3], "{fmt}: repeat order");
    }

    #[test]
    fn roundtrip_gp5_and_gp7() {
        let dir: PathBuf = std::env::temp_dir().join("smeggingtrack-tabtest");
        std::fs::create_dir_all(&dir).unwrap();
        let song: Song = synth_song();
        let gp5: PathBuf = dir.join("t.gp5");
        std::fs::write(&gp5, song.write((5, 1, 0), None).unwrap()).unwrap();
        check(load(&gp5).unwrap(), "gp5");
        // Guitar Pro writes the total pass count; the crate's writer doesn't.
        let mut gp_song: Song = synth_song();
        gp_song.measure_headers[2].repeat_close = 2;
        let gp7: PathBuf = dir.join("t.gp");
        std::fs::write(&gp7, gp_song.write_gp().unwrap()).unwrap();
        check(load(&gp7).unwrap(), "gp7");
    }

    #[test]
    fn tuplets_survive_gp5_and_gp7() {
        let dir: PathBuf = std::env::temp_dir().join("smeggingtrack-tabtest");
        std::fs::create_dir_all(&dir).unwrap();
        let mut song: Song = synth_song();
        // Guitar bar 4: a quarter-note triplet, then two triplet eighths and a triplet-eighth rest, then a quarter.
        let beat = |value: u16, tuplet: bool, rest: bool| {
            let mut b: Beat = Beat::default();
            b.duration.value = value;
            if tuplet {
                (b.duration.tuplet_enters, b.duration.tuplet_times) = (3, 2);
            }
            b.status = if rest { BeatStatus::Rest } else { BeatStatus::Normal };
            if !rest {
                let mut n: Note = Note::default();
                (n.string, n.value, n.kind) = (6, 3, NoteType::Normal);
                b.notes.push(n);
            }
            b
        };
        song.tracks[0].measures[3].voices[0].beats =
            vec![beat(4, true, false), beat(4, true, false), beat(4, true, false), beat(8, true, false), beat(8, true, true), beat(8, true, false), beat(4, false, false)];
        for (name, bytes) in [("u.gp5", song.write((5, 1, 0), None).unwrap()), ("u.gp", song.write_gp().unwrap())] {
            let path: PathBuf = dir.join(name);
            std::fs::write(&path, bytes).unwrap();
            let TabDoc::Score(s) = load(&path).unwrap() else { panic!("{name}: not a score") };
            let got: Vec<(f32, Option<(u8, u8)>)> = s.tracks[0].measures[3].iter().map(|b| ((b.pos * 24.0).round(), b.tuplet)).collect();
            let t: Option<(u8, u8)> = Some((3, 2));
            assert_eq!(got, vec![(0.0, t), (4.0, t), (8.0, t), (12.0, t), (16.0, t), (18.0, None)], "{name}");
        }
    }

    #[test]
    fn mscz_samples_load() {
        // Set CARGO_HOME_SAMPLES to guitarpro's samples/mscz dir to run.
        let Some(base) = option_env!("CARGO_HOME_SAMPLES").map(PathBuf::from) else { return };
        for f in std::fs::read_dir(base).unwrap() {
            let p: PathBuf = f.unwrap().path();
            match load(&p) {
                Ok(TabDoc::Score(s)) => eprintln!(
                    "{}: {} tracks, {} measures, order {:?}, kinds {:?}",
                    p.file_name().unwrap().display(),
                    s.tracks.len(),
                    s.measures.len(),
                    s.timeline.iter().map(|(m, _)| *m).collect::<Vec<usize>>(),
                    s.tracks.iter().map(|t| (t.name.clone(), matches!(t.kind, TrackKind::Drums), t.measures.iter().map(Vec::len).sum::<usize>())).collect::<Vec<_>>()
                ),
                Ok(TabDoc::Text(_)) => panic!("text?"),
                Err(e) => eprintln!("{}: ERR {e:#}", p.display()),
            }
        }
    }
}
