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


def _peaks(col: np.ndarray, freqs: np.ndarray) -> list:
    """Return parabolically-interpolated (freq, magnitude) peaks of one column."""
    peaks = []
    # Local maxima, ignoring the DC/Nyquist edges.
    for i in range(1, len(col) - 1):
        if col[i] > col[i - 1] and col[i] >= col[i + 1] and col[i] > 0:
            # Parabolic interpolation for a sub-bin frequency estimate.
            a, b, c = col[i - 1], col[i], col[i + 1]
            denom = a - 2 * b + c
            shift = 0.5 * (a - c) / denom if denom != 0 else 0.0
            bin_f = i + shift
            df = freqs[1] - freqs[0]
            freq = bin_f * df
            mag = b - 0.25 * (a - c) * shift
            if FREQ_MIN <= freq <= FREQ_MAX:
                peaks.append((freq, float(mag)))
    return peaks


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
