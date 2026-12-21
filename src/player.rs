//! cpal output stream that renders the live stem mix.

use crate::mixer::{mix_frame, Mixer, StemSet, SAMPLE_RATE};
use anyhow::{anyhow, Result};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{
    BufferSize, DeviceId, FromSample, HostId, OutputCallbackInfo, SampleFormat, SizedSample, Stream, StreamConfig,
    SupportedStreamConfig,
};
use serde::{Deserialize, Serialize};
use std::str::FromStr;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex, MutexGuard, TryLockError};

/// Persisted output selection; `None` means system default.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct AudioSettings {
    pub host: Option<String>,
    pub device: Option<String>,
    pub buffer_frames: Option<u32>,
}

/// What the running stream actually uses.
pub struct StreamInfo {
    pub host: String,
    pub device: String,
    pub sample_rate: u32,
    pub channels: u16,
    pub format: String,
    pub buffer: String,
    pub fell_back: bool,
}

pub struct Player {
    _stream: Stream,
    pub info: StreamInfo,
    /// Last runtime stream error (e.g. device unplugged).
    pub error: Arc<Mutex<Option<String>>>,
}

pub fn host_names() -> Vec<String> {
    cpal::available_hosts().iter().map(|h| h.to_string()).collect()
}

fn resolve_host(name: Option<&str>) -> Result<cpal::Host> {
    match name {
        Some(n) => Ok(cpal::host_from_id(HostId::from_str(n)?)?),
        None => Ok(cpal::default_host()),
    }
}

/// (device id, display name) of all output devices of a host.
pub fn output_devices(host: Option<&str>) -> Result<Vec<(String, String)>> {
    let host: cpal::Host = resolve_host(host)?;
    let mut out: Vec<(String, String)> = Vec::new();
    for d in host.output_devices()? {
        let Ok(id) = d.id() else { continue };
        let name: String = d.description().map(|x| x.name().to_owned()).unwrap_or_else(|_| id.id().to_owned());
        out.push((id.to_string(), name));
    }
    Ok(out)
}

impl Player {
    pub fn start(mixer: Arc<Mixer>, settings: &AudioSettings) -> Result<Self> {
        let host: cpal::Host = resolve_host(settings.host.as_deref())?;
        let wanted: Option<cpal::Device> = settings
            .device
            .as_deref()
            .and_then(|s| DeviceId::from_str(s).ok())
            .and_then(|id| host.device_by_id(&id));
        let fell_back: bool = settings.device.is_some() && wanted.is_none();
        let device: cpal::Device = match wanted {
            Some(d) => d,
            None => host.default_output_device().ok_or_else(|| anyhow!("no audio output device"))?,
        };
        // Prefer native 44.1 kHz to avoid resampling.
        let supported: SupportedStreamConfig = device
            .supported_output_configs()?
            .filter(|c| c.channels() >= 2)
            .find_map(|c| c.try_with_sample_rate(SAMPLE_RATE))
            .map_or_else(|| device.default_output_config(), Ok)?;
        let fmt: SampleFormat = supported.sample_format();
        let mut config: StreamConfig = supported.into();
        if let Some(n) = settings.buffer_frames {
            config.buffer_size = BufferSize::Fixed(n);
        }
        let error: Arc<Mutex<Option<String>>> = Arc::new(Mutex::new(None));
        let err: Arc<Mutex<Option<String>>> = error.clone();
        let stream: Stream = match fmt {
            SampleFormat::F32 => build::<f32>(&device, config, mixer, err)?,
            SampleFormat::F64 => build::<f64>(&device, config, mixer, err)?,
            SampleFormat::I16 => build::<i16>(&device, config, mixer, err)?,
            SampleFormat::I32 => build::<i32>(&device, config, mixer, err)?,
            SampleFormat::U16 => build::<u16>(&device, config, mixer, err)?,
            SampleFormat::U8 => build::<u8>(&device, config, mixer, err)?,
            SampleFormat::I8 => build::<i8>(&device, config, mixer, err)?,
            other => anyhow::bail!("unsupported sample format {other}"),
        };
        stream.play()?;
        let info: StreamInfo = StreamInfo {
            host: host.id().to_string(),
            device: device.description().map(|d| d.name().to_owned()).unwrap_or_else(|_| "unknown".into()),
            sample_rate: config.sample_rate,
            channels: config.channels,
            format: fmt.to_string(),
            buffer: match config.buffer_size {
                BufferSize::Fixed(n) => format!("{n} frames"),
                _ => "default".into(),
            },
            fell_back,
        };
        Ok(Self { _stream: stream, info, error })
    }
}

fn build<T>(
    device: &cpal::Device,
    config: StreamConfig,
    mixer: Arc<Mixer>,
    error: Arc<Mutex<Option<String>>>,
) -> Result<Stream>
where
    T: SizedSample + FromSample<f32>,
{
    let channels: usize = usize::from(config.channels);
    // Source frames per output frame, 32.32 fixed point.
    let step: u64 = (u64::from(SAMPLE_RATE) << 32) / u64::from(config.sample_rate);
    let stream: Stream = device.build_output_stream(
        config,
        move |data: &mut [T], _: &OutputCallbackInfo| render(&mixer, data, channels, step),
        move |err: cpal::Error| {
            eprintln!("audio stream error: {err}");
            *error.lock().unwrap() = Some(err.to_string());
        },
        None,
    )?;
    Ok(stream)
}

fn render<T: SizedSample + FromSample<f32>>(mixer: &Mixer, data: &mut [T], channels: usize, step: u64) {
    let silence = |data: &mut [T]| data.iter_mut().for_each(|d| *d = T::from_sample(0.0f32));
    if !mixer.playing.load(Ordering::Relaxed) {
        return silence(data);
    }
    let guard: MutexGuard<'_, Option<Arc<StemSet>>> = match mixer.stems.try_lock() {
        Ok(g) => g,
        Err(TryLockError::WouldBlock) | Err(TryLockError::Poisoned(_)) => return silence(data),
    };
    let Some(set) = guard.as_ref() else { return silence(data) };
    if set.len < 2 {
        return silence(data);
    }
    let gains: [f32; 6] = mixer.gains();
    let looping: bool = mixer.looping.load(Ordering::Relaxed);
    let end_fp: u64 = ((set.len - 1) as u64) << 32;
    let start: u64 = mixer.pos_fp.load(Ordering::Relaxed);
    let mut pos: u64 = start;

    let mut ended: bool = false;
    for frame in data.chunks_mut(channels) {
        if !ended && pos >= end_fp {
            if looping {
                pos = 0;
            } else {
                mixer.playing.store(false, Ordering::Relaxed);
                pos = 0;
                ended = true;
            }
        }
        if ended {
            frame.iter_mut().for_each(|d| *d = T::from_sample(0.0f32));
            continue;
        }
        let i: usize = (pos >> 32) as usize;
        let t: f32 = (pos & 0xFFFF_FFFF) as f32 / 4_294_967_296.0;
        let (l0, r0): (f32, f32) = mix_frame(set, &gains, i);
        let (l, r): (f32, f32) = if t > 0.0 {
            let (l1, r1): (f32, f32) = mix_frame(set, &gains, i + 1);
            (l0 + (l1 - l0) * t, r0 + (r1 - r0) * t)
        } else {
            (l0, r0)
        };
        for (c, d) in frame.iter_mut().enumerate() {
            let v: f32 = match c {
                0 => l,
                1 => r,
                _ => 0.0,
            };
            *d = T::from_sample(v.clamp(-1.0, 1.0));
        }
        pos += step;
    }
    // Only commit if the UI didn't seek meanwhile.
    let _ = mixer.pos_fp.compare_exchange(start, pos, Ordering::Relaxed, Ordering::Relaxed);
}
