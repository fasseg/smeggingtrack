<p align="center">
  <img src="packaging/io.github.smeggingtrack.SmeggingTrack.svg" width="96" alt="SmeggingTrack icon">
</p>

<h1 align="center">SmeggingTrack</h1>

<p align="center">
  Split any song into stems, mute what you play, and read the tab while you practice.
</p>

---

## Table of contents

- [Overview](#overview)
- [Features](#features)
- [Screenshots](#screenshots)
- [Installation](#installation)
  - [Arch Linux](#arch-linux)
  - [Flatpak](#flatpak)
  - [From source](#from-source)
- [Usage](#usage)
  - [Command line](#command-line)
  - [Keyboard shortcuts](#keyboard-shortcuts)
- [Transcription (MuScriptor)](#transcription-muscriptor)
- [Themes](#themes)
- [GPU acceleration](#gpu-acceleration)
- [Configuration and data locations](#configuration-and-data-locations)
- [Supported formats](#supported-formats)
- [Limitations](#limitations)
- [Credits and licenses](#credits-and-licenses)
- [License](#license)

## Overview

SmeggingTrack is a native Linux desktop app for musicians. Drop a WAV, MP3 or FLAC file onto
the window and it separates the song into six stems with the
[HT-Demucs](https://github.com/facebookresearch/demucs) neural network: drums, bass, vocals,
guitar, piano and other. This runs locally on your CPU. Mute your own instrument and you have a
backing track. Load a tab or score and it is shown next to the mixer, following playback.

Everything runs offline, except the one-time model downloads.

## Features

- **Six-stem separation.** HT-Demucs 6s runs through ONNX Runtime. Results are cached per song,
  so reopening a song is instant.
- **Mixer.** Mute, solo and volume for each stem, plus a master volume and one-click "No guitar",
  "No vocals" and similar presets.
- **Export.** Save the current mix as a backing track (16-bit WAV), or export all six stems.
- **Playback.** Play, pause, stop, loop and seek. You choose the output device and buffer size,
  using PipeWire, PulseAudio or ALSA.
- **Tab viewer.**
  - Reads Guitar Pro 3–8, MusicXML (`.xml`, `.musicxml`, `.mxl`), MuseScore 4 and plain-text
    tabs.
  - Stacks several instruments as one score sharing a bar grid, for example guitar, bass and
    drums together.
  - Collapses repeats: identical bars and sections are shown once with a `×N` marker.
  - Scales the page to fit, down to a readable minimum, then splits into pages that turn
    automatically during playback.
  - Draws drum parts as a drum grid (crash, ride, hi-hat, toms, snare, kick).
  - **Tab / Notation** switch: standard notation with clefs (guitar and bass written an octave
    up), accidentals, beams, rests, ties, triplets and other tuplets, and a percussion staff for
    drums. The choice is remembered.
  - Has an adjustable offset for each song, so the tab lines up with the recording.
- **Tab transcription (optional).** [MuScriptor](https://github.com/muscriptor/muscriptor) turns
  the guitar, bass and drum stems into a Guitar Pro tab: notes are fitted to a detected beat grid
  and guitar and bass notes get string and fret positions. It runs locally; the model is a
  separate download you opt into, because its license is non-commercial.
- **Themes.** Dark, Light, High contrast, Catppuccin Mocha and Latte, Gruvbox Dark and Nord
  built in, or follow the desktop's light/dark setting. Pick your own accent colour and UI size,
  or write a theme file. Every built-in theme passes WCAG AA contrast for its text.

## Screenshots

![Mixer, transcription controls and a stacked guitar, bass and drum tab](docs/screenshots/main.png)

| Start screen | Drum notation |
| --- | --- |
| ![Drop zone with recent songs](docs/screenshots/empty.png) | ![Drum grid notation](docs/screenshots/drums.png) |

| Stem separation | A song without a tab |
| --- | --- |
| ![Separation progress](docs/screenshots/separating.png) | ![Load or transcribe a tab](docs/screenshots/no-tab.png) |

| Appearance settings | Transcription settings |
| --- | --- |
| ![Theme picker, accent colour and UI size](docs/screenshots/settings.png) | ![MuScriptor model and decoding options](docs/screenshots/settings-transcription.png) |

All built-in themes:

![Dark, Light, High contrast, Catppuccin Mocha, Catppuccin Latte, Gruvbox Dark, Nord, and the theme picker](docs/screenshots/themes.png)

The screenshots are rendered headlessly from the real UI by a test (CPU rasterizer, no display
needed). To regenerate them, give the test two songs: the first is shown fully separated, and
the second, a song that hasn't been separated yet, is captured mid-separation:

```sh
SHOTS_DIR=docs/screenshots DEMO_SONG=song.flac DEMO_SONG2=other.flac \
  cargo test --release shots -- --ignored
```

## Installation

### Arch Linux

A `PKGBUILD` that builds from the local checkout is in `packaging/arch`:

```sh
cd packaging/arch
makepkg -si
```

The package bundles the separation model (about 258 MB, SHA256-verified), so nothing is
downloaded on first run.
It uses the system's ONNX Runtime: pacman asks which `onnxruntime` provider to install. Pick
`onnxruntime-rocm` or `onnxruntime-cuda` to separate on the GPU (see
[GPU acceleration](#gpu-acceleration)), or `onnxruntime-cpu`.

### Flatpak

The manifest is in `packaging/flatpak`. It builds offline: crates, ONNX Runtime and the model
are all pinned sources with checksums.

```sh
flatpak install flathub org.freedesktop.Sdk//26.08 \
    org.freedesktop.Sdk.Extension.rust-stable//26.08 \
    org.freedesktop.Sdk.Extension.llvm23//26.08
flatpak-builder --user --install --force-clean build-dir \
    packaging/flatpak/io.github.smeggingtrack.SmeggingTrack.yml
flatpak run io.github.smeggingtrack.SmeggingTrack
```

After changing dependencies, regenerate the vendored crate list. This needs `bash`, `awk` and
`jq`:

```sh
packaging/flatpak/gen-cargo-sources.sh   # rewrites packaging/flatpak/cargo-sources.json
```

### From source

Requirements:

- Rust 1.95 or newer
- `clang` (bindgen for PipeWire)
- `pkgconf`
- `alsa-lib`
- `libpipewire`
- a Vulkan or OpenGL capable driver

```sh
cargo build --release
./target/release/smeggingtrack
```

The `ort` crate downloads a prebuilt, hash-verified ONNX Runtime from `cdn.pyke.io` at build
time. It is cached in `~/.cache/ort.pyke.io`.
That build runs on the CPU. To use the system's ONNX Runtime and its GPU backends instead:

```sh
cargo build --release --no-default-features --features system-ort
```

## Usage

1. Drop a song (WAV, MP3 or FLAC) onto the window, or use **Open song** (`Ctrl+O`); recent songs
   are listed on the start screen. The first run downloads the model unless a packaged copy is
   installed. After that, separation runs at about 0.65× real time on an 8-core CPU.
2. Mute (**M**) or solo (**S**) stems in the mixer; **Presets** has one-click "No guitar" and
   similar. **Export → Backing track** saves the current mix. **Mixer** in the bottom bar hides
   the mixer to give the notation more room.
3. Drop a tab file onto the window, or use **Load tab**. **Show** picks the instruments on the
   page; **Tab** / **Notation** switches the view; **Collapse** shows repeated bars once and
   **Follow** turns pages with playback; the offset field aligns the tab with the recording. The
   page auto-fits; when it would get too small it splits into pages. SmeggingTrack remembers the
   tab and offset for each song.
4. Optional: **Transcribe** writes a tab from the stems (see
   [Transcription](#transcription-muscriptor)). The gear button opens the settings: audio
   output, the transcription model and [themes](#themes). Changes apply right away.

### Command line

```sh
smeggingtrack [song] [tab]                  # open a song and/or a tab file
smeggingtrack --separate <input> <outdir>   # headless: write the six stem WAVs
smeggingtrack --list-devices                # list audio systems and output devices
smeggingtrack --compute-info                # ONNX Runtime in use and its GPU backends
smeggingtrack --transcribe <song> <out.gp5> [--medium|--large] [--source=mix] [--beam=4] [--cfg=2]
              [--tuning=c-standard] [--parts=guitar,drums] [--accept-model-license]
                                            # headless: separate + transcribe to Guitar Pro 5
```

### Keyboard shortcuts

| Key | Action |
| --- | --- |
| `Ctrl+O` | Open a song |
| `Space` | Play / pause |
| `PageDown` / `→` | Next notation page |
| `PageUp` / `←` | Previous notation page |

## Transcription (MuScriptor)

**Transcribe** writes a draft tab for the loaded song. It needs the MuScriptor model, which
is not bundled:

1. Open **Settings → Transcription**, pick a model size and read the terms.
   - **Small** (126 MB) is faster; **Medium** (325 MB) is more accurate.
   - **Large** (1.4 GB) is not hosted as ONNX, so there is no download button; export it
     yourself (see [Exporting models](#exporting-models)). Large transcribes about 6× slower than
     small on a CPU, and on synthetic test audio it reported overtones as extra notes, so try
     medium first.
2. Tick **I accept CC BY-NC 4.0 and these conditions** and press **Download**. The files come
   from [`fpp-ableton/muscriptor-onnx`](https://huggingface.co/fpp-ableton/muscriptor-onnx)
   (pinned revision, SHA256-verified). No Hugging Face account is needed.
3. Load a song, choose the parts in the menu left of the tuning (any mix of guitar, bass and
   drums; remembered across songs), pick the tuning, and press **Transcribe**. The result
   replaces the current tab, is saved with the song like any other tab, and its offset is set
   to the first detected downbeat.

**Options** (Settings → Transcription, and command-line flags):

| Option | Values | Effect |
| --- | --- | --- |
| Listen to (`--source=`) | Separated stem (`stem`), Song without vocals (`no-vocals`), Full song (`mix`) | What the model hears for each part. The part is still picked by instrument conditioning. Stems can carry separation artifacts; the full song is closer to what MuScriptor was trained on, but other instruments may leak in. |
| Beam size (`--beam=`) | 1–8, default 1 | Beam search keeps several candidate transcriptions instead of committing to the first guess. Takes about N× as long with downloaded models; a [local export](#exporting-models) decodes the beams together, about 20% faster. |
| Guidance (`--cfg=`) | 1.0–4.0, default 1.0 (off) | Classifier-free guidance: values above 1 make the model stick harder to the requested instrument. Takes about 2× as long. Try 1.5–3. |

Each combination of model size, source, beam and guidance is cached per song separately, so
switching back to one you already ran is instant. Which settings work best depends on the song:
compare a few on a short section. With `SMEGGINGTRACK_TRACE=1` the raw model notes and the beat
grid are printed, which tells you whether a wrong note comes from the model or from the
tab layout.

The settings that produced a transcription are saved with the song, so changing the tuning
later, even after a restart, re-fingers exactly those notes.

**Exporting models.** <a id="exporting-models"></a> `tools/muscriptor-export.sh <small|medium|large>`
builds the ONNX/INT8 files from the original MuScriptor weights and installs them where
SmeggingTrack finds them. Large is only available this way. For small and medium it replaces the
downloaded files with an export whose decoder takes several rows at once, so beam search runs
all beams per step (same results, about 1.2× faster with beam 4; guidance branches still run
separately to keep results identical). It needs Python 3.10+, git, a Hugging Face account that
accepted the terms of `MuScriptor/muscriptor-<size>` (each size has its own gate; log in with
`hf auth login`), and about 3× the checkpoint size in disk and RAM (20 GB for large). The
script (`tools/muscriptor_export.py`) checks that batched decoding matches single-row decoding
before installing. Set `MUSCRIPTOR_CKPT=/path/model.safetensors` to reuse a downloaded checkpoint.

**Tunings.** Auto (E standard, or drop D / 5-string bass when the notes go that low), E♭, D, C♯,
C and B standard, their drop variants (drop D down to drop A), DADGAD, Open G and Open D. The
bass gets the matching 4-string tuning. The choice is remembered per song. The model's notes are
saved with the song, so switching the tuning re-fingers the transcription within a second, without
running the model again.

**Parts.** Only the ticked stems go through the model, so transcribing just the guitar takes
about a third of the time. Each part's notes are saved separately: adding drums to a song whose
guitar is already transcribed runs the model on the drums only. The beat grid comes from the
parts you transcribe; drums give the steadiest grid.

How it works:

- The selected guitar, bass and drum stems are resampled to 16 kHz mono and transcribed in 5-second
  chunks. Each pass is restricted to the matching MuScriptor instrument groups (guitar:
  acoustic, clean and distorted; bass: acoustic and electric; drums). Notes that start where
  the stem is silent are dropped.
- A beat grid is estimated from the onsets (tempo by autocorrelation, beats by dynamic
  programming, downbeat from kick and bass emphasis). Notes are quantized to sixteenths in 4/4.
  The tempo map follows the song, so the tab stays in sync with playback.
- Guitar and bass notes get string and fret positions in the chosen tuning that keep the hand in
  one place and avoid wide stretches. Notes below the lowest string are moved up an octave.

**License of the model.** The MuScriptor weights are licensed
[CC BY-NC 4.0](https://huggingface.co/fpp-ableton/muscriptor-onnx/blob/main/NOTICE.md), for
non-commercial use only. Their conditions of use also require that you hold all the necessary
rights to the music you transcribe. SmeggingTrack itself remains MIT-licensed and does not
ship the weights.

## Themes

**Settings → Appearance** picks the theme, an optional custom accent colour and the UI size
(80–160 %). "Follow system" switches between Dark and Light with the desktop. The sun/moon button
in the header flips between Light and Dark. Everything applies at once and is remembered.

Your own themes are TOML files in `~/.config/smeggingtrack/themes/`; the file name is the theme
name. **Save current as file** writes the current theme there as a starting point, and **Reload**
picks up your edits. A file lists only what it changes. The rest comes from `base`, or from Dark
or Light depending on `dark`:

```toml
# ~/.config/smeggingtrack/themes/Midnight.toml
base = "Nord"
accent = "#ff6ac1"
paper = "#20242c"

[stems]
guitar = "#7ee787"
```

| Key | What it colours |
| --- | --- |
| `dark` | Whether it's a dark theme (also picks egui's defaults) |
| `bg`, `surface`, `raised`, `border` | Window background, bars and cards, buttons and inputs, outlines |
| `text`, `text_dim` | Normal and secondary text |
| `accent`, `on_accent` | Main buttons and highlights, and the text on them |
| `success`, `warning`, `error` | Notices and status text |
| `paper`, `ink`, `ink_dim` | The notation page, its notes and lines, and its labels |
| `cursor`, `marker` | Playback position, and section names and repeat brackets |
| `[stems]` `drums`, `bass`, `other`, `vocals`, `guitar`, `piano` | Stem colours in the mixer |

Colours are `"#rrggbb"`. A file with a typo or an unknown key is listed with the error under
**Theme files** in the settings, and the other themes still load.

## GPU acceleration

Stem separation can run on the GPU through ONNX Runtime's MIGraphX (AMD) or CUDA (NVIDIA)
backends. This needs the Arch package, or a source build with `--features system-ort`, which
loads the system's ONNX Runtime at run time instead of linking a CPU-only one in. Which runtime
you install decides the device:

| GPU | Install | Backend |
| --- | --- | --- |
| AMD with ROCm support (e.g. RX 7800 XT) | `onnxruntime-rocm` (pulls in ROCm, about 9 GB) | MIGraphX |
| NVIDIA | `onnxruntime-cuda` | CUDA |
| none | `onnxruntime-cpu` | CPU |

Check what was found with `smeggingtrack --compute-info`. **Settings → Processing** picks
**Auto** (GPU if it works, else CPU, with a notice saying why), **GPU only** (fail with the
reason instead) or **CPU only**, and shows where the last separation ran. The environment variable
`SMEGGINGTRACK_DEVICE=auto|gpu|cpu` overrides the setting.

The first separation on an AMD GPU compiles the model for it, which can take a few minutes. The
result is cached in `~/.cache/smeggingtrack/migraphx/`, and recompiled automatically after a
ROCm update makes it unusable.

Transcription (MuScriptor) always runs on the CPU: its decoder changes tensor shapes on every
step, which MIGraphX would recompile each time. The Flatpak uses the CPU, since it bundles its
own runtime.

## Configuration and data locations

| What | Where |
| --- | --- |
| Separated stems, saved tab, tab offset and tuning, transcribed notes | `~/.cache/smeggingtrack/<sha256 of song>/` |
| Model, if not packaged | `~/.local/share/smeggingtrack/htdemucs_6s.onnx` (downloaded on first run, SHA256-verified) |
| Packaged model | `/usr/share/smeggingtrack/` (Arch), `/app/share/smeggingtrack/` (Flatpak) |
| MuScriptor model (optional) | `~/.local/share/smeggingtrack/muscriptor/{small,medium,large}/` |
| Models compiled for an AMD GPU | `~/.cache/smeggingtrack/migraphx/` |
| Window, audio, transcription and appearance settings, recent songs | eframe storage in `~/.local/share/smeggingtrack/` |
| Your themes | `~/.config/smeggingtrack/themes/*.toml` |

Set `SMEGGINGTRACK_MODEL=/path/to/htdemucs_6s.onnx` to use a different separation model, and
`SMEGGINGTRACK_MUSCRIPTOR_DIR` to keep the MuScriptor models somewhere else.

## Supported formats

| Kind | Formats | Notes |
| --- | --- | --- |
| Audio input | WAV, MP3, FLAC | Any sample rate; resampled to 44.1 kHz. Mono is upmixed. |
| Audio export | WAV | Mix as 16-bit PCM, stems as 32-bit float. |
| Guitar Pro | `.gp3` `.gp4` `.gp5` `.gpx` `.gp` | Strings, bass and drums. |
| MusicXML | `.xml` `.musicxml` `.mxl` | Pitched parts only. |
| MuseScore | `.mscz` (4.x) | Pitched parts only. |
| Text | `.txt` | Shown as monospaced ASCII tab. |

## Limitations

- **Separation on the CPU is slow.** About 0.65× real time on 8 cores, so a 4-minute song takes
  around 2.5 minutes. See [GPU acceleration](#gpu-acceleration); its speed-up hasn't been measured yet.
- **Drums in MuseScore and MusicXML files are not imported.** Use Guitar Pro files for drum parts.
- **Guitar Pro 8 audio sync points are not used.** Align the tab with the offset control instead.
- **Notation is simplified.** No key signatures (everything is spelled with sharps), beams and
  tuplet brackets are horizontal, nested tuplets are not supported, and notes held across a
  barline are cut at the bar instead of tied.
- **Transcriptions are drafts.** They are 4/4 only, quantized to sixteenths, without bends,
  slides or other techniques, and inherit any stem-separation bleed. Guitar suffers most,
  because the guitar stem is the weakest. Fast passages and dense chords need checking by ear.
- **Guitar and piano are the weakest stems.** Drums, bass and vocals separate more cleanly.

## Credits and licenses

- [HT-Demucs](https://github.com/facebookresearch/demucs): Simon Rouard, Francisco Massa and
  Alexandre Défossez, Meta AI Research (MIT).
- [htdemucs-6s ONNX export](https://huggingface.co/StemSplitio/htdemucs-6s-onnx): StemSplit (MIT).
- [ONNX Runtime](https://onnxruntime.ai) (MIT), via the [`ort`](https://ort.pyke.io) crate
  (MIT/Apache-2.0).
- [egui / eframe](https://github.com/emilk/egui) (MIT/Apache-2.0).
- [Inter](https://rsms.me/inter/) by Rasmus Andersson (SIL Open Font License 1.1): the UI font,
  bundled; see `assets/fonts/Inter-LICENSE.txt`.
- [Phosphor Icons](https://phosphoricons.com) (MIT), via [`egui-phosphor`](https://crates.io/crates/egui-phosphor) (MIT/Apache-2.0).
- [guitarpro](https://crates.io/crates/guitarpro) (MIT): Guitar Pro, MusicXML and MuseScore parsing.
- [Symphonia](https://github.com/pdeljanov/Symphonia) (MPL-2.0): audio decoding.
- [cpal](https://github.com/RustAudio/cpal) (Apache-2.0): audio output.
- [rubato](https://github.com/HEnquist/rubato) (MIT): resampling.
- [MuScriptor](https://github.com/muscriptor/muscriptor): Rouard, Krause, Roebel, Simon-Gabriel and
  Défossez; Mirelo and Kyutai with IRCAM
  ([arXiv:2607.08168](https://arxiv.org/abs/2607.08168)). The token decoding in
  `src/muscriptor/` follows the upstream code (MIT, © 2026 Kyutai x Mirelo). The weights are
  CC BY-NC 4.0 and are downloaded only on request, from the ONNX/INT8 conversion by fpp-ableton.

## License

MIT. See [LICENSE](LICENSE).
