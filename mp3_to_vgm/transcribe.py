"""Turn the spectral analysis into per-frame AY chip states.

For each frame we:
  1. find spectral peaks and reduce them to the few strongest distinct pitches,
  2. assign those pitches to channels A/B/C with continuity vs. the prior frame,
  3. detect percussive/broadband frames and route them to the noise generator.
"""

from __future__ import annotations

import numpy as np

from .audio import Analysis
from .ay import Frame, Voice, volume

# Audible pitch range we bother transcribing (Hz). The AY can go below this,
# but sub-bass peaks are usually noise.
FREQ_MIN = 50.0
FREQ_MAX = 8000.0
SEMITONE = 2.0 ** (1.0 / 12.0)


def _peaks_in(col: np.ndarray, freqs: np.ndarray, fmin: float, fmax: float) -> list:
    """Return parabolically-interpolated (freq, magnitude) peaks within [fmin, fmax]."""
    peaks = []
    df = freqs[1] - freqs[0]
    # Local maxima, ignoring the DC/Nyquist edges.
    for i in range(1, len(col) - 1):
        if col[i] > col[i - 1] and col[i] >= col[i + 1] and col[i] > 0:
            # Parabolic interpolation for a sub-bin frequency estimate.
            a, b, c = col[i - 1], col[i], col[i + 1]
            denom = a - 2 * b + c
            shift = 0.5 * (a - c) / denom if denom != 0 else 0.0
            freq = (i + shift) * df
            mag = b - 0.25 * (a - c) * shift
            if fmin <= freq <= fmax:
                peaks.append((freq, float(mag)))
    return peaks


def _peaks(col: np.ndarray, freqs: np.ndarray) -> list:
    """Peaks across the default audible range (mix-path helper)."""
    return _peaks_in(col, freqs, FREQ_MIN, FREQ_MAX)


def _distinct_pitches(peaks: list, max_voices: int) -> list:
    """Collapse peaks within ~half a semitone and keep the strongest few."""
    peaks.sort(key=lambda p: p[1], reverse=True)
    chosen: list = []
    for freq, mag in peaks:
        if any(abs(np.log2(freq / cf)) < (1.0 / 24.0) for cf, _ in chosen):
            continue  # within a quarter-tone of an already-chosen pitch
        chosen.append((freq, mag))
        if len(chosen) >= max_voices:
            break
    return chosen


def _assign(prev: list, pitches: list) -> list:
    """Greedily place ``pitches`` into 3 channel slots, minimising pitch jumps.

    ``prev`` is the previous frame's list of 3 channel frequencies (0 if idle).
    Returns a list of 3 (freq, mag) or None entries indexed by channel.
    """
    slots: list = [None, None, None]
    remaining = list(pitches)

    # First, match each pitch to its nearest active previous channel.
    for freq, mag in list(remaining):
        best_ch, best_dist = None, None
        for ch in range(3):
            if slots[ch] is not None or prev[ch] <= 0:
                continue
            dist = abs(np.log2(freq / prev[ch]))
            if best_dist is None or dist < best_dist:
                best_ch, best_dist = ch, dist
        # Only keep the match if it's reasonably close (within ~7 semitones).
        if best_ch is not None and best_dist is not None and best_dist < (7.0 / 12.0):
            slots[best_ch] = (freq, mag)
            remaining.remove((freq, mag))

    # Place any leftover pitches into the first free slots.
    for freq, mag in remaining:
        for ch in range(3):
            if slots[ch] is None:
                slots[ch] = (freq, mag)
                break
    return slots


def transcribe(
    analysis: Analysis,
    max_voices: int = 3,
    use_noise: bool = True,
    gain: float = 1.0,
    noise_flatness: float = 0.2,
    noise_onset_pct: float = 75.0,
) -> list:
    """Produce a list of :class:`Frame`, one per analysis frame."""
    mag = analysis.mag
    freqs = analysis.freqs
    n_frames = analysis.n_frames

    # Normalise tone magnitudes so volume mapping is relative to the loudest peak.
    peak_ref = float(mag.max()) or 1.0
    # Separate reference for noise: total broadband energy per frame, scaled by
    # the loudest frame, so a percussive hit maps to a meaningful volume.
    frame_energy = mag.sum(axis=0)
    energy_ref = float(frame_energy.max()) or 1.0

    onset_thresh = (
        float(np.percentile(analysis.onset, noise_onset_pct)) if use_noise else float("inf")
    )

    frames: list = []
    prev_freqs = [0.0, 0.0, 0.0]

    for t in range(n_frames):
        col = mag[:, t]
        pitches = _distinct_pitches(_peaks(col, freqs), max_voices)
        slots = _assign(prev_freqs, pitches)

        frame = Frame()
        cur_freqs = [0.0, 0.0, 0.0]
        for ch in range(3):
            if slots[ch] is not None:
                freq, peak_mag = slots[ch]
                amp = min(1.0, gain * peak_mag / peak_ref)
                vol = volume(amp)
                if vol > 0:
                    frame.voices[ch] = Voice(freq=freq, vol=vol)
                    cur_freqs[ch] = freq

        # Percussion -> noise generator.
        if use_noise:
            is_perc = (
                analysis.flatness[t] >= noise_flatness and analysis.onset[t] >= onset_thresh
            )
            if is_perc:
                # Route noise to the quietest tone channel so we steal the least.
                ch = min(range(3), key=lambda c: frame.voices[c].vol)
                band_amp = min(1.0, gain * float(frame_energy[t]) / energy_ref)
                nvol = volume(band_amp)
                if nvol > 0:
                    frame.noise_channel = ch
                    frame.noise_freq = float(analysis.centroid[t])
                    frame.noise_vol = nvol

        frames.append(frame)
        prev_freqs = cur_freqs

    return frames


# ---------------------------------------------------------------------------
# Stem-separated transcription (used by --separate)
#
# Given Demucs stems (vocals/drums/bass/other), give each its own AY voice
# instead of peak-picking the whole mix. Produces the same list[Frame] the mix
# path does, so vgm.py / ay.py are unchanged.
# ---------------------------------------------------------------------------

# Per-stem pitch search windows (Hz). Bass reaches below FREQ_MIN deliberately.
BASS_FMIN, BASS_FMAX = 28.0, 520.0
LEAD_FMIN, LEAD_FMAX = 80.0, 4000.0
OTHER_FMIN, OTHER_FMAX = 55.0, 5000.0

# Noise gating for the drums stem. Demucs always emits a drums stem; on a
# kit-less acoustic track it holds only bleed/breath, which must NOT become a
# constant hiss — hence a global presence gate plus a per-frame transient gate.
DRUMS_PRESENCE_FRAC = 0.08  # min drums share of whole-mix energy to use noise
NOISE_RATIO_THRESH = 0.18   # per-frame: drums must dominate this share of energy
NOISE_AMP_THRESH = 0.10     # per-frame: relative broadband floor
NOISE_ONSET_FRAC = 0.15     # per-frame: drums onset must exceed this x its peak

STEM_NAMES = ("vocals", "drums", "bass", "other")


def _dominant_in(col, freqs, fmin: float, fmax: float):
    """Strongest single peak in [fmin, fmax], for monophonic stems (bass/lead)."""
    peaks = _peaks_in(col, freqs, fmin, fmax)
    return max(peaks, key=lambda p: p[1]) if peaks else None


def _assign_other(prev_freqs: list, pitches: list, n_slots: int) -> list:
    """Place ``pitches`` into ``n_slots`` harmony channels, favouring continuity."""
    slots: list = [None] * n_slots
    remaining = list(pitches)
    for freq, mag in list(remaining):
        best, best_d = None, None
        for s in range(n_slots):
            if slots[s] is not None or prev_freqs[s] <= 0:
                continue
            d = abs(np.log2(freq / prev_freqs[s]))
            if best_d is None or d < best_d:
                best, best_d = s, d
        if best is not None and best_d is not None and best_d < (7.0 / 12.0):
            slots[best] = (freq, mag)
            remaining.remove((freq, mag))
    for freq, mag in remaining:
        for s in range(n_slots):
            if slots[s] is None:
                slots[s] = (freq, mag)
                break
    return slots


def transcribe_stems(
    stems: dict,
    max_voices: int = 3,
    use_noise: bool = True,
    gain: float = 1.0,
) -> list:
    """Transcribe pre-separated stems, one source per AY voice.

    ``stems`` maps 'vocals'/'drums'/'bass'/'other' -> :class:`Analysis`. The
    channel plan is adaptive (an instrumental has a silent vocals stem, so
    'other' covers both lead and harmony). Each melodic stem is normalised
    against its own loudest bin so a quiet bass still gets a fair share of the
    16-level volume range. Returns ``list[Frame]``.
    """
    n = min(a.n_frames for a in stems.values())
    energy = {k: float(stems[k].mag.sum()) for k in stems}
    max_e = max(energy.values()) or 1.0
    total_e = sum(energy.values()) or 1.0
    drums_frac = energy.get("drums", 0.0) / total_e

    has_bass = "bass" in stems and energy["bass"] > 0.02 * max_e
    has_voc = "vocals" in stems and energy["vocals"] > 0.05 * max_e
    has_other = "other" in stems and energy.get("other", 0.0) > 0.0
    has_drums = use_noise and "drums" in stems and drums_frac > DRUMS_PRESENCE_FRAC

    # --- channel plan ---------------------------------------------------------
    bass_ch = None
    melodic = list(range(max_voices))
    if has_bass and max_voices >= 2:
        bass_ch = max_voices - 1
        melodic = list(range(max_voices - 1))
    lead_ch = None
    other_chs = list(melodic)
    if has_voc and melodic:
        lead_ch = melodic[0]
        other_chs = melodic[1:]
    if not has_other:
        other_chs = []

    def _ref(name: str) -> float:
        return float(stems[name].mag.max()) or 1.0

    bass_ref = _ref("bass") if has_bass else 1.0
    voc_ref = _ref("vocals") if has_voc else 1.0
    other_ref = _ref("other") if has_other else 1.0

    if has_drums:
        drums = stems["drums"]
        d_broad = drums.mag.sum(axis=0)[:n]
        d_ref = float(d_broad.max()) or 1.0
        total_broad = np.zeros(n)
        for a in stems.values():
            total_broad += a.mag.sum(axis=0)[:n]
        total_broad = np.maximum(total_broad, 1e-9)
        d_onset = drums.onset[:n]
        d_onset_ref = float(d_onset.max()) or 1.0

    freqs = next(iter(stems.values())).freqs

    plan = []
    if lead_ch is not None:
        plan.append(f"vocals->ch{lead_ch}")
    if other_chs:
        plan.append("other->ch" + "/".join(str(c) for c in other_chs))
    if bass_ch is not None:
        plan.append(f"bass->ch{bass_ch}")
    if has_drums:
        plan.append("drums->noise")
    print("  stem plan:", ", ".join(plan) or "(empty)")
    print(f"  drums share of mix = {drums_frac:.1%} "
          f"({'noise on' if has_drums else 'no kit -> noise off'})")

    frames: list = []
    prev_other = [0.0] * len(other_chs)

    for t in range(n):
        frame = Frame()

        if bass_ch is not None:
            p = _dominant_in(stems["bass"].mag[:, t], freqs, BASS_FMIN, BASS_FMAX)
            if p is not None:
                vol = volume(min(1.0, gain * p[1] / bass_ref))
                if vol > 0:
                    frame.voices[bass_ch] = Voice(freq=p[0], vol=vol)

        if lead_ch is not None:
            p = _dominant_in(stems["vocals"].mag[:, t], freqs, LEAD_FMIN, LEAD_FMAX)
            if p is not None:
                vol = volume(min(1.0, gain * p[1] / voc_ref))
                if vol > 0:
                    frame.voices[lead_ch] = Voice(freq=p[0], vol=vol)

        if other_chs:
            pks = _peaks_in(stems["other"].mag[:, t], freqs, OTHER_FMIN, OTHER_FMAX)
            pks = _distinct_pitches(pks, len(other_chs))
            slots = _assign_other(prev_other, pks, len(other_chs))
            new_prev = []
            for s, ch in enumerate(other_chs):
                f0 = 0.0
                if slots[s] is not None:
                    freq, peak_mag = slots[s]
                    vol = volume(min(1.0, gain * peak_mag / other_ref))
                    if vol > 0:
                        frame.voices[ch] = Voice(freq=freq, vol=vol)
                        f0 = freq
                new_prev.append(f0)
            prev_other = new_prev

        if has_drums:
            namp = float(d_broad[t] / d_ref)
            ratio = float(d_broad[t] / total_broad[t])
            onset_ok = float(d_onset[t] / d_onset_ref) > NOISE_ONSET_FRAC
            if ratio > NOISE_RATIO_THRESH and namp > NOISE_AMP_THRESH and onset_ok:
                nvol = volume(min(1.0, gain * namp))
                if nvol > 0:
                    ch = min(range(3), key=lambda c: frame.voices[c].vol)
                    frame.noise_channel = ch
                    frame.noise_freq = float(drums.centroid[t])
                    frame.noise_vol = nvol

        frames.append(frame)

    return frames
