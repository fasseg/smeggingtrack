//! Stem cache (keyed by input file hash) and WAV export.

use crate::mixer::{mix_frame, StemSet, SAMPLE_RATE, STEM_NAMES};
use anyhow::{Context, Result};
use sha2::{Digest, Sha256};
use std::fs::File;
use std::io::{BufReader, Read};
use std::path::{Path, PathBuf};

pub fn hash_file(path: &Path) -> Result<String> {
    let mut reader: BufReader<File> = BufReader::new(File::open(path)?);
    let mut hasher: Sha256 = Sha256::new();
    let mut buf: Vec<u8> = vec![0u8; 1 << 20];
    loop {
        let n: usize = reader.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hasher.finalize().iter().map(|b| format!("{b:02x}")).collect())
}

pub fn cache_dir(hash: &str) -> Result<PathBuf> {
    let base: PathBuf = dirs::cache_dir().context("no cache dir")?;
    Ok(base.join("smeggingtrack").join(hash))
}

fn wav_spec() -> hound::WavSpec {
    hound::WavSpec {
        channels: 2,
        sample_rate: SAMPLE_RATE,
        bits_per_sample: 32,
        sample_format: hound::SampleFormat::Float,
    }
}

pub fn save_stems(dir: &Path, set: &StemSet) -> Result<()> {
    std::fs::create_dir_all(dir)?;
    for (name, stem) in STEM_NAMES.iter().zip(set.stems.iter()) {
        let tmp: PathBuf = dir.join(format!("{name}.wav.part"));
        let mut w: hound::WavWriter<_> = hound::WavWriter::create(&tmp, wav_spec())?;
        for i in 0..set.len {
            w.write_sample(stem[0][i])?;
            w.write_sample(stem[1][i])?;
        }
        w.finalize()?;
        std::fs::rename(&tmp, dir.join(format!("{name}.wav")))?;
    }
    Ok(())
}

pub fn load_stems(dir: &Path) -> Result<Option<StemSet>> {
    if !STEM_NAMES.iter().all(|n| dir.join(format!("{n}.wav")).is_file()) {
        return Ok(None);
    }
    let mut stems: Vec<[Vec<f32>; 2]> = Vec::with_capacity(STEM_NAMES.len());
    for name in STEM_NAMES {
        let mut r: hound::WavReader<BufReader<File>> = hound::WavReader::open(dir.join(format!("{name}.wav")))?;
        let n: usize = r.duration() as usize;
        let mut l: Vec<f32> = Vec::with_capacity(n);
        let mut rr: Vec<f32> = Vec::with_capacity(n);
        for (i, s) in r.samples::<f32>().enumerate() {
            let s: f32 = s?;
            if i % 2 == 0 { l.push(s) } else { rr.push(s) }
        }
        stems.push([l, rr]);
    }
    Ok(Some(StemSet::new(stems)))
}

/// Render the current mix to a 16-bit WAV.
pub fn export_mix(path: &Path, set: &StemSet, gains: &[f32; 6]) -> Result<()> {
    let spec: hound::WavSpec = hound::WavSpec {
        channels: 2,
        sample_rate: SAMPLE_RATE,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut w: hound::WavWriter<_> = hound::WavWriter::create(path, spec)?;
    let to_i16 = |v: f32| -> i16 { (v.clamp(-1.0, 1.0) * f32::from(i16::MAX)) as i16 };
    for i in 0..set.len {
        let (l, r): (f32, f32) = mix_frame(set, gains, i);
        w.write_sample(to_i16(l))?;
        w.write_sample(to_i16(r))?;
    }
    w.finalize()?;
    Ok(())
}
