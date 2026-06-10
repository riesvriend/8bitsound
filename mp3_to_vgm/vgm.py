"""VGM v1.51 container writer for the AY-3-8910.

A VGM file is a small fixed header followed by a byte stream of commands:
  ``A0 aa dd``  write value ``dd`` to AY register ``aa``
  ``63``        wait 882 samples (one 50 Hz frame)
  ``62``        wait 735 samples (one 60 Hz frame)
  ``61 nn nn``  wait nnnn samples
  ``66``        end of sound data

Sample time is always counted at 44100 Hz regardless of frame rate.
"""

from __future__ import annotations

import gzip
import struct

SAMPLE_RATE = 44100
HEADER_SIZE = 0x100
DATA_OFFSET = HEADER_SIZE  # absolute byte offset where the command stream starts


class VgmWriter:
    """Accumulates VGM commands and serialises them with a valid header."""

    def __init__(self, clock: int, fps: int) -> None:
        self.clock = clock
        self.fps = fps
        self.samples_per_frame = SAMPLE_RATE // fps
        self.data = bytearray()
        self.total_samples = 0

    def write_reg(self, reg: int, value: int) -> None:
        self.data += bytes((0xA0, reg & 0xFF, value & 0xFF))

    def wait_frame(self) -> None:
        # Use the dedicated 1/50 (0x63) or 1/60 (0x62) opcode when it matches,
        # otherwise fall back to the explicit sample wait.
        if self.samples_per_frame == 882:
            self.data += b"\x63"
        elif self.samples_per_frame == 735:
            self.data += b"\x62"
        else:
            self.data += b"\x61" + struct.pack("<H", self.samples_per_frame)
        self.total_samples += self.samples_per_frame

    def end(self) -> None:
        self.data += b"\x66"

    def _header(self) -> bytes:
        h = bytearray(HEADER_SIZE)
        file_size = HEADER_SIZE + len(self.data)
        struct.pack_into("<4s", h, 0x00, b"Vgm ")
        struct.pack_into("<I", h, 0x04, file_size - 4)  # EOF offset (relative to 0x04)
        struct.pack_into("<I", h, 0x08, 0x00000151)  # version 1.51
        struct.pack_into("<I", h, 0x18, self.total_samples)  # total # samples
        struct.pack_into("<I", h, 0x34, DATA_OFFSET - 0x34)  # data offset (relative)
        struct.pack_into("<I", h, 0x74, self.clock)  # AY8910 clock
        struct.pack_into("<B", h, 0x78, 0x00)  # AY8910 chip type = AY-3-8910
        return bytes(h)

    def to_bytes(self) -> bytes:
        return self._header() + bytes(self.data)

    def save(self, path: str) -> int:
        blob = self.to_bytes()
        with open(path, "wb") as f:
            f.write(blob)
        return len(blob)

    def save_vgz(self, path: str) -> int:
        blob = self.to_bytes()
        # .vgz is simply a gzip of the .vgm bytes; mtime=0 for reproducibility.
        with gzip.GzipFile(path, "wb", mtime=0) as f:
            f.write(blob)
        import os

        return os.path.getsize(path)
