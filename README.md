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
- [Tab finder setup](#tab-finder-setup)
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

Everything runs offline, except the optional tab finder and the one-time model download.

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
  - Has an adjustable offset for each song, so the tab lines up with the recording.
- **Tab search links.** The song's artist and title come from its tags or file name. One click
  searches Songsterr, Ultimate Guitar or the web in your browser.
- **Local-LLM tab finder (optional).** A local model, served through any OpenAI-compatible
  endpoint (Ollama, llama.cpp, LM Studio), ranks the results of your own SearXNG instance.
  SmeggingTrack downloads a tab only from sites whose `robots.txt` allows it. Songsterr,
  Ultimate Guitar and MuseScore forbid automated access, so it never downloads from them; their
  results open in your browser instead.

## Screenshots

| Mixer and stacked tab page | Drum notation |
| --- | --- |
| ![Mixer with stacked guitar and bass tab](docs/screenshots/main.png) | ![Drum grid notation](docs/screenshots/drums.png) |

| Stem separation | Settings |
| --- | --- |
| ![Separation progress](docs/screenshots/separating.png) | ![Audio device and tab finder settings](docs/screenshots/settings.png) |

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

## Usage

1. Drop a song (WAV, MP3 or FLAC) onto the window, or use **📂 Open song…**. The first run downloads
   the model unless a packaged copy is installed. After that, separation runs at about 0.65×
   real time on an 8-core CPU.
2. Mute or solo stems in the mixer. **💾 Export backing track…** saves the current mix.
3. Drop a tab file onto the window, or use **📄 Load tab…**. Choose the instruments under
   **Parts**, toggle **Collapse repeats** and **Follow**, and use **Offset** to align the tab
   with the recording. The page auto-fits; when it would get too small it splits into pages
   that turn with playback. SmeggingTrack remembers the tab and offset for each song.
4. Optional: **⚙ Settings** selects the audio output and configures the tab finder.

### Command line

```sh
smeggingtrack [song] [tab]                  # open a song and/or a tab file
smeggingtrack --separate <input> <outdir>   # headless: write the six stem WAVs
smeggingtrack --list-devices                # list audio systems and output devices
```

### Keyboard shortcuts

| Key | Action |
| --- | --- |
| `Space` | Play / pause |
| `PageDown` / `→` | Next notation page |
| `PageUp` / `←` | Previous notation page |

## Tab finder setup

The tab finder is optional and fully local. It needs two services:

1. **A model server with an OpenAI-compatible API.** For example, with
   [Ollama](https://ollama.com):

   ```sh
   ollama pull qwen3:8b
   ollama serve            # endpoint: http://localhost:11434/v1
   ```

   llama.cpp's `llama-server` and LM Studio work too.

2. **A [SearXNG](https://docs.searxng.org) instance with JSON output enabled.** Add this to
   `settings.yml`:

   ```yaml
   search:
     formats:
       - html
       - json
   ```

Then enter both URLs and the model name under **⚙ Settings → Tab finder** (use **Test
connection** to check them). Once a model is set, the finder runs automatically after a song
without a saved tab finishes loading; **💡 Find with local model** starts it by hand.

For each search, SmeggingTrack sends the results to the model, which ranks them and picks the
best candidates. A file is downloaded only when the site's `robots.txt` allows it and the site
is not on the built-in blocklist (Songsterr, Ultimate Guitar, MuseScore). Every other candidate
gets an **Open in browser** button.

## Configuration and data locations

| What | Where |
| --- | --- |
| Separated stems, saved tab, tab offset | `~/.cache/smeggingtrack/<sha256 of song>/` |
| Model, if not packaged | `~/.local/share/smeggingtrack/htdemucs_6s.onnx` (downloaded on first run, SHA256-verified) |
| Packaged model | `/usr/share/smeggingtrack/` (Arch), `/app/share/smeggingtrack/` (Flatpak) |
| Window, audio and tab finder settings | eframe storage in `~/.local/share/smeggingtrack/` |

Set `SMEGGINGTRACK_MODEL=/path/to/htdemucs_6s.onnx` to use a different model file.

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

- **CPU only.** Separation runs at about 0.65× real time on 8 cores, so a 4-minute song takes
  around 2.5 minutes. There is no GPU acceleration yet.
- **Drums in MuseScore and MusicXML files are not imported.** Use Guitar Pro files for drum parts.
- **Guitar Pro 8 audio sync points are not used.** Align the tab with the offset control instead.
- **Rhythm is shown by spacing.** Note positions and short stems show the rhythm; full standard
  notation (beams, rests, note heads) is not drawn.
- **Guitar and piano are the weakest stems.** Drums, bass and vocals separate more cleanly.

## Credits and licenses

- [HT-Demucs](https://github.com/facebookresearch/demucs): Simon Rouard, Francisco Massa and
  Alexandre Défossez, Meta AI Research (MIT).
- [htdemucs-6s ONNX export](https://huggingface.co/StemSplitio/htdemucs-6s-onnx): StemSplit (MIT).
- [ONNX Runtime](https://onnxruntime.ai) (MIT), via the [`ort`](https://ort.pyke.io) crate
  (MIT/Apache-2.0).
- [egui / eframe](https://github.com/emilk/egui) (MIT/Apache-2.0).
- [guitarpro](https://crates.io/crates/guitarpro) (MIT): Guitar Pro, MusicXML and MuseScore parsing.
- [Symphonia](https://github.com/pdeljanov/Symphonia) (MPL-2.0): audio decoding.
- [cpal](https://github.com/RustAudio/cpal) (Apache-2.0): audio output.
- [rubato](https://github.com/HEnquist/rubato) (MIT): resampling.

## License

MIT. See [LICENSE](LICENSE).
