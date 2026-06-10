"""Audio loading and frame analysis.

Decodes an MP3 (or any format ffmpeg/soundfile can read) to mono PCM and
produces one STFT magnitude column per VGM frame. At 44100 Hz / 50 fps the
hop is 882 samples, matching the VGM ``0x63`` "wait 882 samples" command.
"""

from __future__ import annotations

from dataclasses import dataclass

import librosa
import numpy as np

N_FFT = 4096


@dataclass
class Analysis:
    """Per-frame spectral data for the whole recording."""

    sr: int
    fps: int
    hop: int
    freqs: np.ndarray  # (n_bins,) frequency of each STFT bin, in Hz
    mag: np.ndarray  # (n_bins, n_frames) magnitude spectrum
    flatness: np.ndarray  # (n_frames,) spectral flatness, 0..1
    onset: np.ndarray  # (n_frames,) onset strength
    centroid: np.ndarray  # (n_frames,) spectral centroid in Hz

    @property
    def n_frames(self) -> int:
        return self.mag.shape[1]

    @property
    def duration(self) -> float:
        return self.n_frames / self.fps


def load_audio(path: str, sr: int = 44100) -> np.ndarray:
    """Load ``path`` as a mono float waveform resampled to ``sr``."""
    y, _ = librosa.load(path, sr=sr, mono=True)
    return y


def analyze(y: np.ndarray, sr: int = 44100, fps: int = 50) -> Analysis:
    """Run the STFT and per-frame features needed for transcription.

    All feature matrices are computed with the same ``hop_length`` so that
    column *i* of every array refers to the same VGM frame.
    """
    hop = sr // fps
    stft = librosa.stft(y, n_fft=N_FFT, hop_length=hop, window="hann")
    mag = np.abs(stft)
    freqs = librosa.fft_frequencies(sr=sr, n_fft=N_FFT)

    flatness = librosa.feature.spectral_flatness(S=mag)[0]
    centroid = librosa.feature.spectral_centroid(S=mag, sr=sr)[0]
    onset = librosa.onset.onset_strength(S=librosa.amplitude_to_db(mag + 1e-10), sr=sr, hop_length=hop)

    # onset_strength can return a different length than mag; align by trimming.
    n = mag.shape[1]
    onset = _fit_length(onset, n)
    flatness = _fit_length(flatness, n)
    centroid = _fit_length(centroid, n)

    return Analysis(
        sr=sr,
        fps=fps,
        hop=hop,
        freqs=freqs,
        mag=mag,
        flatness=flatness,
        onset=onset,
        centroid=centroid,
    )


def _fit_length(a: np.ndarray, n: int) -> np.ndarray:
    """Pad with zeros or truncate ``a`` to exactly ``n`` samples."""
    if a.shape[0] == n:
        return a
    if a.shape[0] > n:
        return a[:n]
    return np.pad(a, (0, n - a.shape[0]))
