# mp3_to_vgm

Convert an MP3 (or WAV/FLAC/...) recording into an **AY-3-8910 VGM chiptune**
that plays in the [MSX AY-3-8910/YM2149 VGM Analyzer](https://hrubix.github.io/VGM_Analyzer/).

A `.vgm` file is **not** audio — it is a timed log of register writes to the
AY-3-8910 PSG (3 square-wave tone channels + 1 noise generator, 16 volume
levels). This tool performs automatic music transcription: it analyses the
recording frame-by-frame and re-synthesises it as a 3-voice chiptune.

## Install

```bash
pip install -r requirements.txt
# ffmpeg must be on PATH for MP3 decoding:
#   macOS: brew install ffmpeg
```

## Usage

```bash
python -m mp3_to_vgm.cli song.mp3            # -> song.vgm and song.vgz
python -m mp3_to_vgm.cli song.mp3 out.vgm --self-check
```

Options: `--fps {50|60}`, `--clock HZ`, `--max-voices {1..3}`, `--no-noise`,
`--gain X`, `--no-vgz`, `--self-check`.

Load the resulting `.vgm` or `.vgz` at <https://hrubix.github.io/VGM_Analyzer/>.

## How it works

1. **audio.py** — decode to mono PCM, STFT one column per VGM frame
   (50 fps → 882-sample hop, matching the VGM `0x63` wait).
2. **transcribe.py** — per frame: peak-pick the 3 strongest distinct pitches,
   assign them to channels A/B/C with continuity vs. the previous frame, and
   route percussive/broadband frames to the noise generator.
3. **ay.py** — map frequency → 12-bit tone period and amplitude → 4-bit log
   volume; track the 14 registers and emit only changed values (delta encoding).
4. **vgm.py** — write the VGM v1.51 header (AY8910 clock at `0x74`) plus the
   `A0 aa dd` / `63` / `66` command stream; also gzip to `.vgz`.

## Limitations

Reducing full polyphonic audio to 3 squares + 1 noise is inherently lossy.
Sparse, melodic source material transcribes best; dense mixes and vocals come
out approximate. Tune results with `--gain`, `--max-voices`, and `--no-noise`.
