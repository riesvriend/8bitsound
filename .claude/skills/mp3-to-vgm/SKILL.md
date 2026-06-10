---
name: mp3-to-vgm
description: Convert MP3/WAV/audio recordings into AY-3-8910 VGM chiptunes (.vgm/.vgz) playable by the MSX VGM Analyzer, and modify the converter itself. Use when the user wants to turn audio into a VGM/chiptune file, transcribe music to the AY-3-8910/YM2149 PSG, tune the conversion (voices, noise, gain, fps), debug bad output, or extend the mp3_to_vgm package or its VGM/AY register handling.
---

# MP3 → AY-3-8910 VGM

Transcribe an audio recording into a 3-voice + noise chiptune for the
General Instrument **AY-3-8910/YM2149 PSG** and emit a VGM container playable by
the [MSX VGM Analyzer](https://hrubix.github.io/VGM_Analyzer/).

## Core fact (do not lose sight of this)

A `.vgm` file is **not audio** — it is a timed log of register writes to the
sound chip. "Converting MP3 to VGM" is therefore lossy **automatic music
transcription**: full polyphonic audio is reduced to 3 square waves + 1 noise
generator (16 volume levels each). Set this expectation with the user. Sparse,
melodic material transcribes well; dense mixes and vocals come out approximate.

## Setup

```bash
pip install -r requirements.txt   # numpy, librosa, soundfile
# ffmpeg must be on PATH (macOS: brew install ffmpeg) — required to decode MP3
```

## Converting

```bash
python -m mp3_to_vgm.cli song.mp3                  # -> song.vgm and song.vgz
python -m mp3_to_vgm.cli song.mp3 out.vgm --self-check
```

Hand `out.vgm` or `out.vgz` to the user to load at
<https://hrubix.github.io/VGM_Analyzer/>. **Always run with `--self-check`** when
producing a deliverable — it validates the header and command stream.

### Tuning (when output sounds wrong)

| Symptom | Try |
| --- | --- |
| Too quiet / silent channels | `--gain 2.0` (raises pre-quantisation volume) |
| Muddy, harmonics fighting for voices | `--max-voices 1` or `2` |
| Spurious drums / hiss | `--no-noise` |
| Missing drums | source may be too tonal; noise needs broadband+onset frames |
| Wrong pitch/timing region | use `--fps 60` for NTSC timing |

Defaults are MSX standard: clock `1789772` Hz, 50 fps (`--clock`, `--fps`).

## Verifying output

Beyond `--self-check`, confirm the transcription is musically sensible by
parsing the stream back and decoding channel A's tone period to a frequency.
**Mixer logic is the easy trap:** in register R7, enable bits are **active LOW**.
A channel's noise is ON when `(R7 & 0x38) != 0x38`, not when it equals 0.
See `reference.md` for a ready-to-paste verification snippet.

## Modifying the converter

The pipeline is four stages — change the one that owns the behaviour:

- `mp3_to_vgm/audio.py` — decode + STFT framing (hop = sr/fps, one column/frame)
- `mp3_to_vgm/transcribe.py` — peak-pick pitches, voice continuity, percussion→noise
- `mp3_to_vgm/ay.py` — freq→period, amplitude→4-bit log volume, register delta model
- `mp3_to_vgm/vgm.py` — VGM v1.51 header + `A0`/`63`/`66` command stream + `.vgz`

For exact VGM header offsets, AY register map, and conversion formulas, read
**`reference.md`** in this skill directory before editing `ay.py` or `vgm.py`.

## Workflow checklist

1. Confirm ffmpeg + deps are installed.
2. Run the converter (default params first).
3. Run `--self-check`; if producing a deliverable, also parse-verify the stream.
4. If output is poor, tune per the table above before changing code.
5. Tell the user the exact `.vgm`/`.vgz` paths and the Analyzer URL.
