//! Decode wav/mp3/flac to planar stereo f32 at 44.1 kHz.

use crate::mixer::SAMPLE_RATE;
use anyhow::{anyhow, Context, Result};
use std::fs::File;
use std::path::Path;
use symphonia::core::codecs::audio::{AudioDecoder, AudioDecoderOptions};
use symphonia::core::errors::Error;
use symphonia::core::formats::probe::Hint;
use symphonia::core::formats::{FormatOptions, FormatReader, TrackType};
use symphonia::core::io::MediaSourceStream;
use symphonia::core::meta::MetadataOptions;

pub fn load_stereo_44k(path: &Path) -> Result<[Vec<f32>; 2]> {
    let (chans, rate): (Vec<Vec<f32>>, u32) = decode(path)?;
    let mut it = chans.into_iter();
    let l: Vec<f32> = it.next().ok_or_else(|| anyhow!("no channels"))?;
    let r: Vec<f32> = it.next().unwrap_or_else(|| l.clone());
    let stereo: [Vec<f32>; 2] = [l, r];
    if rate == SAMPLE_RATE {
        Ok(stereo)
    } else {
        resample(stereo, rate, SAMPLE_RATE)
    }
}

/// Returns planar samples [channel][frame] and the sample rate.
fn decode(path: &Path) -> Result<(Vec<Vec<f32>>, u32)> {
    let file: File = File::open(path).with_context(|| format!("open {}", path.display()))?;
    let mss: MediaSourceStream<'_> = MediaSourceStream::new(Box::new(file), Default::default());
    let mut hint: Hint = Hint::new();
    if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
        hint.with_extension(ext);
    }
    let mut format: Box<dyn FormatReader> =
        symphonia::default::get_probe().probe(&hint, mss, FormatOptions::default(), MetadataOptions::default())?;

    let (track_id, mut sample_rate, n_channels, mut decoder): (u32, u32, usize, Box<dyn AudioDecoder>) = {
        let track = format.default_track(TrackType::Audio).ok_or_else(|| anyhow!("no audio track"))?;
        let params = track.codec_params.as_ref().and_then(|p| p.audio()).ok_or_else(|| anyhow!("no audio codec params"))?;
        let decoder: Box<dyn AudioDecoder> =
            symphonia::default::get_codecs().make_audio_decoder(params, &AudioDecoderOptions::default())?;
        (track.id, params.sample_rate.unwrap_or(0), params.channels.as_ref().map(|c| c.count()).unwrap_or(0), decoder)
    };

    let mut out: Vec<Vec<f32>> = vec![Vec::new(); n_channels];
    let mut scratch: Vec<Vec<f32>> = Vec::new();
    loop {
        let packet = match format.next_packet() {
            Ok(Some(p)) => p,
            Ok(None) | Err(Error::ResetRequired) => break,
            Err(e) => return Err(e.into()),
        };
        if packet.track_id != track_id {
            continue;
        }
        match decoder.decode(&packet) {
            Ok(buf) => {
                if buf.frames() == 0 {
                    continue;
                }
                if sample_rate == 0 {
                    sample_rate = buf.spec().rate();
                }
                buf.copy_to_vecs_planar::<f32>(&mut scratch);
                if scratch.len() > out.len() {
                    out.resize(scratch.len(), Vec::new());
                }
                for (dst, src) in out.iter_mut().zip(scratch.iter()) {
                    dst.extend_from_slice(src);
                }
            }
            Err(Error::DecodeError(_)) | Err(Error::IoError(_)) => continue,
            Err(e) => return Err(e.into()),
        }
    }
    anyhow::ensure!(sample_rate != 0, "unknown sample rate");
    Ok((out, sample_rate))
}

/// Planar stereo at 44.1 kHz → mono at `fs_out` (channel average).
pub fn mono_resampled(stereo: &[Vec<f32>; 2], fs_out: u32) -> Result<Vec<f32>> {
    use rubato::audioadapter::Adapter;
    use rubato::audioadapter_buffers::direct::SequentialSliceOfVecs;
    use rubato::{Fft, FixedSync, Resampler};

    let mono: Vec<Vec<f32>> = vec![stereo[0].iter().zip(&stereo[1]).map(|(l, r)| 0.5 * (l + r)).collect()];
    let frames: usize = mono[0].len();
    if frames == 0 {
        return Ok(Vec::new());
    }
    let mut rs: Fft<f32> = Fft::<f32>::new(SAMPLE_RATE as usize, fs_out as usize, 1024, 1, FixedSync::Both)?;
    let input = SequentialSliceOfVecs::new(&mono[..], 1, frames)?;
    let out = rs.process_all(&input, frames, None)?;
    let mut res: Vec<f32> = vec![0.0; out.frames()];
    out.copy_from_channel_to_slice(0, 0, &mut res);
    Ok(res)
}

fn resample(planar: [Vec<f32>; 2], fs_in: u32, fs_out: u32) -> Result<[Vec<f32>; 2]> {
    use rubato::audioadapter::Adapter;
    use rubato::audioadapter_buffers::direct::SequentialSliceOfVecs;
    use rubato::{Fft, FixedSync, Resampler};

    let frames: usize = planar[0].len();
    let mut rs: Fft<f32> = Fft::<f32>::new(fs_in as usize, fs_out as usize, 1024, 2, FixedSync::Both)?;
    let input = SequentialSliceOfVecs::new(&planar[..], 2, frames)?;
    let out = rs.process_all(&input, frames, None)?;
    let n: usize = out.frames();
    let mut res: [Vec<f32>; 2] = [vec![0.0; n], vec![0.0; n]];
    for (c, v) in res.iter_mut().enumerate() {
        out.copy_from_channel_to_slice(c, 0, v);
    }
    Ok(res)
}

/// (artist, title) from ID3 / Vorbis comments / RIFF INFO, without decoding audio.
pub fn read_tags(path: &Path) -> Option<(Option<String>, Option<String>)> {
    use symphonia::core::meta::{Metadata, StandardTag};

    let file: File = File::open(path).ok()?;
    let mss: MediaSourceStream<'_> = MediaSourceStream::new(Box::new(file), Default::default());
    let mut hint: Hint = Hint::new();
    if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
        hint.with_extension(ext);
    }
    let mut format: Box<dyn FormatReader> = symphonia::default::get_probe()
        .probe(&hint, mss, FormatOptions::default(), MetadataOptions::default())
        .ok()?;
    let (mut artist, mut title): (Option<String>, Option<String>) = (None, None);
    let mut md: Metadata<'_> = format.metadata();
    loop {
        if let Some(rev) = md.current() {
            for tag in &rev.media.tags {
                match &tag.std {
                    Some(StandardTag::Artist(v)) => artist = Some(v.trim().to_owned()),
                    Some(StandardTag::TrackTitle(v)) => title = Some(v.trim().to_owned()),
                    _ => {}
                }
            }
        }
        if md.pop().is_none() {
            break;
        }
    }
    // symphonia 0.6.1 drops WAV INFO tags; read them directly.
    if title.is_none()
        && let Some((a, t)) = wav_info(path)
    {
        artist = artist.or(a);
        title = t;
    }
    let artist: Option<String> = artist.filter(|s| !s.is_empty());
    let title: Option<String> = title.filter(|s| !s.is_empty());
    Some((artist, title))
}

/// Minimal RIFF LIST/INFO reader (IART = artist, INAM = title).
fn wav_info(path: &Path) -> Option<(Option<String>, Option<String>)> {
    use std::io::{Read, Seek, SeekFrom};
    let mut f: File = File::open(path).ok()?;
    let mut hdr: [u8; 12] = [0; 12];
    f.read_exact(&mut hdr).ok()?;
    if &hdr[0..4] != b"RIFF" || &hdr[8..12] != b"WAVE" {
        return None;
    }
    let (mut artist, mut title): (Option<String>, Option<String>) = (None, None);
    let mut ch: [u8; 8] = [0; 8];
    while f.read_exact(&mut ch).is_ok() {
        let len: u64 = u64::from(u32::from_le_bytes([ch[4], ch[5], ch[6], ch[7]]));
        if &ch[0..4] == b"LIST" && (4..=1 << 20).contains(&len) {
            let mut body: Vec<u8> = vec![0; len as usize];
            f.read_exact(&mut body).ok()?;
            if &body[0..4] == b"INFO" {
                let mut p: usize = 4;
                while p + 8 <= body.len() {
                    let n: usize = u32::from_le_bytes([body[p + 4], body[p + 5], body[p + 6], body[p + 7]]) as usize;
                    let end: usize = (p + 8).saturating_add(n).min(body.len());
                    let s: String = String::from_utf8_lossy(&body[p + 8..end]).trim_end_matches('\0').trim().to_owned();
                    match &body[p..p + 4] {
                        b"IART" => artist = Some(s),
                        b"INAM" => title = Some(s),
                        _ => {}
                    }
                    p = end + (n & 1);
                }
            }
            if len & 1 == 1 {
                f.seek(SeekFrom::Current(1)).ok()?;
            }
        } else {
            f.seek(SeekFrom::Current((len + (len & 1)) as i64)).ok()?;
        }
    }
    Some((artist, title))
}

#[cfg(test)]
mod tests {
    #[test]
    fn tags_from_files() {
        // Set TAGTEST_DIR to a dir with tagged.{mp3,flac,wav} to run.
        let Some(dir) = option_env!("TAGTEST_DIR") else { return };
        for e in ["mp3", "flac", "wav"] {
            let p: std::path::PathBuf = std::path::Path::new(dir).join(format!("tagged.{e}"));
            let tags = super::read_tags(&p);
            eprintln!("{e}: {tags:?}");
            assert_eq!(tags, Some((Some("Iron Testers".into()), Some("Run to the Tests".into()))), "{e}");
        }
    }
}
