# VGM + AY-3-8910 reference

Technical detail for editing `mp3_to_vgm/vgm.py`, `mp3_to_vgm/ay.py`,
`mp3_to_vgm/transcribe.py` and `mp3_to_vgm/separate.py`.
Sources: [VGM Specification](https://vgmrips.net/wiki/VGM_Specification),
[AY-3-8910 datasheet](https://f.rdw.se/AY-3-8910-datasheet.pdf),
[Demucs](https://github.com/adefossez/demucs).

## VGM container (v1.51, little-endian)

AY8910 support was added in VGM v1.51, so the version field must be `0x00000151`.

| Offset | Field | Value used here |
| --- | --- | --- |
| `0x00` | magic | `"Vgm "` (`56 67 6D 20`) |
| `0x04` | EOF offset | `filesize - 4` (relative to `0x04`) |
| `0x08` | version | `0x00000151` |
| `0x18` | total # samples | sum of frame waits (at 44100 Hz base) |
| `0x1C` / `0x20` | loop offset / loop # samples | `0` (no loop) |
| `0x34` | VGM data offset | `data_start - 0x34`; data at `0x100` ⇒ `0xCC` |
| `0x74` | AY8910 clock | `1789772` (MSX = 3.579545 MHz / 2) |
| `0x78` | AY8910 chip type | `0x00` (AY-3-8910) |

Header block is 256 bytes (`0x100`); the command stream follows.

### Command stream opcodes used

| Bytes | Meaning |
| --- | --- |
| `A0 aa dd` | write value `dd` to AY register `aa` |
| `63` | wait 882 samples = one 1/50 s frame (PAL) |
| `62` | wait 735 samples = one 1/60 s frame (NTSC) |
| `61 nn nn` | wait `nnnn` samples (little-endian) |
| `66` | end of sound data |

Sample time is **always** counted at 44100 Hz regardless of frame rate. A `.vgz`
is just a gzip of the `.vgm` bytes.

## AY-3-8910 register map (14 registers)

| Reg | Purpose |
| --- | --- |
| R0/R1 | channel A tone period — fine (8 bits) / coarse (4 bits) = 12-bit |
| R2/R3 | channel B tone period |
| R4/R5 | channel C tone period |
| R6 | noise period (5-bit, 0–31) |
| R7 | mixer — bits 0–2 tone enable A/B/C, bits 3–5 noise enable A/B/C |
| R8/R9/R10 | volume A/B/C — bits 0–3 level (0–15), bit 4 = use envelope |
| R11/R12 | envelope period (16-bit) — unused here |
| R13 | envelope shape — unused here |

**Mixer is active LOW.** A `0` bit enables, a `1` bit disables. `R7 = 0x3F`
mutes everything (all six enable bits high). To enable tone on channel `c`:
`mixer &= ~(1 << c)`. To enable noise on channel `c`: `mixer &= ~(1 << (3 + c))`.

## Conversion formulas

Both tone and noise divide the clock by 16 then by the period:

```
freq = clock / (16 * period)   =>   period = round(clock / (16 * freq))
```

- Tone period: clamp to `1..4095` (12-bit). At clock 1789772 this spans
  ≈27 Hz (period 4095) up to ≈112 kHz (period 1).
- Noise period: clamp to `0..31` (5-bit), derived from spectral centroid.
- Volume: the DAC is ~logarithmic, so map amplitude in **dB**, not linearly.
  `volume()` maps a chosen floor (default −36 dB) → level 1 and 0 dBFS → level
  15; quieter than the floor → level 0 (silent).

## Stem separation (`separate.py`, used by `--separate`)

Demucs `htdemucs` returns four stems; `model.sources` orders them
`['drums', 'bass', 'other', 'vocals']`. They map to the chip as:

| Stem | Chip target | How |
| --- | --- | --- |
| vocals | lead tone voice (first free channel) | monophonic dominant peak, 80–4000 Hz |
| other | remaining tone voices | polyphonic peak-pick + voice continuity, 55–5000 Hz |
| bass | lowest tone voice | monophonic dominant peak, 28–520 Hz (low-clamped) |
| drums | noise generator (R6 + mixer) | gated; see below |

The plan is **adaptive** (`transcribe.transcribe_stems`): a stem is only used if
its total energy clears a presence threshold, so an instrumental (silent vocals
stem) falls back to `other` covering both lead and harmony. Each melodic stem is
amplitude-normalised against **its own** loudest bin, so a quiet bass still gets
a fair share of the 16-level volume range. Output is the same `Frame` list
(from `ay.py`) the mix path produces — `RegisterFile`/`VgmWriter` are unchanged.

### Noise gating (kit detection)

Demucs always emits a drums stem; on a kit-less acoustic track it is just
breath/bow/bleed. Normalising it against its own max (as melodic stems are)
would turn that bleed into constant noise. Constants live at the top of
`transcribe.py`:

- `DRUMS_PRESENCE_FRAC` (0.08) — **global**: drums must be ≥8% of whole-mix
  energy or noise is disabled entirely. This is what kills the hiss on acoustic
  tracks. (Real bug: an acoustic trio came out as 12015/12127 noise frames.)
- `NOISE_RATIO_THRESH` (0.18) — per-frame: drums must dominate ≥18% of that
  frame's summed-stem energy.
- `NOISE_AMP_THRESH` (0.10) — per-frame: relative broadband floor.
- `NOISE_ONSET_FRAC` (0.15) — per-frame: must sit on a drums-stem onset.

The CLI logs `drums share of mix = X%`; check it first when drums are
missing/over-present.

### Demucs install gotchas (demucs 4.0.1 / torch 2.12)

`separate.py` deliberately avoids two breakages by going low-level
(`get_model` → `apply_model` → write stems with `soundfile`):

- **No `demucs.api`** in this build — that module doesn't exist; use
  `demucs.pretrained.get_model` + `demucs.apply.apply_model` +
  `demucs.separate.load_track`.
- **`torchaudio.save` needs TorchCodec** in torch 2.12 (the demucs CLI fails
  with `ImportError: TorchCodec is required`). Writing stems with `soundfile`
  sidesteps it. The normalisation must match the CLI: subtract mix mean, divide
  by std before `apply_model`, then scale back.

Device auto-detect: prefer `mps` (Apple Silicon), else `cuda`, else `cpu`.

## Verification snippet (parse a written .vgm back)

```python
import struct
blob = open("out.vgm", "rb").read()
i = struct.unpack_from("<I", blob, 0x34)[0] + 0x34   # data start
clock = struct.unpack_from("<I", blob, 0x74)[0]
regs = [0] * 14; regs[7] = 0x3F; frame = 0
while i < len(blob):
    op = blob[i]
    if op == 0xA0:
        regs[blob[i + 1]] = blob[i + 2]; i += 3
    elif op in (0x63, 0x62):
        if not (regs[7] & 1):                          # channel A tone enabled
            p = regs[0] | ((regs[1] & 0xF) << 8)
            f = clock / (16 * p) if p else 0
            # ... inspect f, regs[8] (vol A), etc.
        noise_on = (regs[7] & 0x38) != 0x38            # any noise enable bit low
        frame += 1; i += 1
    elif op == 0x66:
        break
```

## Common pitfalls

- **Noise volume normalisation.** Noise loudness must scale off per-frame
  broadband energy (`mag.sum(axis=0)`), not off the single loudest spectral bin
  in the file — the latter underflows to volume 0. (This was a real bug.)
- **Mixer polarity.** Checking `(R7 & 0x38) == 0` for "noise on" is wrong; that
  is true only when all three noise channels are enabled. Use `!= 0x38`.
- **Feature-array length mismatch.** `librosa.onset.onset_strength` can return a
  different column count than the STFT; `audio.py._fit_length` aligns them. Keep
  every per-frame feature on the same `hop_length`. In stem mode also slice
  every stem's per-frame arrays to the shared `n = min(n_frames)`.
- **Drums stem ≠ drums.** Demucs emits a drums stem even when there is no kit;
  it is bleed/breath. Gate noise on the stem's share of the *whole mix*, not its
  own max, or kit-less tracks become constant hiss (see noise gating above).
