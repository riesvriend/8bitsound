"""AY-3-8910 register model and value mapping.

The chip has 14 useful registers:

==== =================================================
R0/1 channel A tone period (12-bit, fine/coarse)
R2/3 channel B tone period
R4/5 channel C tone period
R6   noise period (5-bit)
R7   mixer: bits 0-2 tone enable A/B/C, bits 3-5 noise
     enable A/B/C -- all **active LOW** (1 = off)
R8/9/10 volume A/B/C (bits 0-3 level, bit 4 = envelope)
R11/12  envelope period (unused here)
R13     envelope shape (unused here)
==== =================================================

Tone:  freq = clock / (16 * period)  ->  period = clock / (16 * freq)
Noise: freq = clock / (16 * period)  ->  period = clock / (16 * freq)
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

# Register indices.
R_TONE_FINE = (0, 2, 4)
R_TONE_COARSE = (1, 3, 5)
R_NOISE = 6
R_MIXER = 7
R_VOL = (8, 9, 10)

TONE_MIN, TONE_MAX = 1, 4095
NOISE_MIN, NOISE_MAX = 0, 31


def tone_period(freq: float, clock: int) -> int:
    """Convert a tone frequency (Hz) to a clamped 12-bit AY tone period."""
    if freq <= 0:
        return TONE_MAX
    period = round(clock / (16.0 * freq))
    return max(TONE_MIN, min(TONE_MAX, period))


def noise_period(freq: float, clock: int) -> int:
    """Convert a noise centre frequency (Hz) to a clamped 5-bit noise period."""
    if freq <= 0:
        return NOISE_MAX
    period = round(clock / (16.0 * freq))
    return max(NOISE_MIN, min(NOISE_MAX, period))


def volume(amp: float, floor_db: float = -36.0) -> int:
    """Map a normalised amplitude (0..1) to the AY's 4-bit log volume (0..15).

    The AY DAC is roughly logarithmic, so we work in dB: ``floor_db`` maps to
    level 1 and 0 dBFS maps to level 15. Anything quieter than the floor is
    silenced (level 0).
    """
    if amp <= 0:
        return 0
    db = 20.0 * math.log10(min(amp, 1.0))
    if db <= floor_db:
        return 0
    level = round(1 + (db - floor_db) / (0.0 - floor_db) * 14)
    return max(0, min(15, level))


@dataclass
class Voice:
    """A single tone channel's target for one frame."""

    freq: float = 0.0
    vol: int = 0  # 0..15


@dataclass
class Frame:
    """The full chip state requested for one VGM frame."""

    voices: list = field(default_factory=lambda: [Voice(), Voice(), Voice()])
    noise_freq: float = 0.0  # centre frequency for the noise generator, Hz
    noise_vol: int = 0  # 0..15; >0 enables noise on the noise channel
    noise_channel: int = 2  # which of A/B/C carries the noise hit


class RegisterFile:
    """Tracks the 14 AY registers and emits only the values that change.

    ``apply(frame, clock)`` updates the model from a :class:`Frame` and returns
    the list of ``(reg, value)`` pairs that differ from the previous frame, so
    the VGM stream stays compact (delta encoding).
    """

    def __init__(self) -> None:
        # Start all registers at 0 except the mixer, which mutes everything
        # (all enable bits high = off).
        self.regs = [0] * 14
        self.regs[R_MIXER] = 0x3F

    def apply(self, frame: Frame, clock: int) -> list:
        target = list(self.regs)

        mixer = 0x3F  # everything off by default
        for ch in range(3):
            v = frame.voices[ch]
            if v.vol > 0 and v.freq > 0:
                period = tone_period(v.freq, clock)
                target[R_TONE_FINE[ch]] = period & 0xFF
                target[R_TONE_COARSE[ch]] = (period >> 8) & 0x0F
                mixer &= ~(1 << ch)  # enable tone on this channel
            target[R_VOL[ch]] = v.vol & 0x0F

        if frame.noise_vol > 0:
            ch = frame.noise_channel
            target[R_NOISE] = noise_period(frame.noise_freq, clock)
            mixer &= ~(1 << (3 + ch))  # enable noise on this channel
            # Ensure the noise channel is audible even if it had no tone.
            target[R_VOL[ch]] = max(target[R_VOL[ch]], frame.noise_vol) & 0x0F

        target[R_MIXER] = mixer

        changes = [(r, val) for r, val in enumerate(target) if val != self.regs[r]]
        self.regs = target
        return changes

    def silence(self) -> list:
        """Return register changes that mute all channels (used at end)."""
        changes = []
        for r in R_VOL:
            if self.regs[r] != 0:
                changes.append((r, 0))
                self.regs[r] = 0
        if self.regs[R_MIXER] != 0x3F:
            changes.append((R_MIXER, 0x3F))
            self.regs[R_MIXER] = 0x3F
        return changes
