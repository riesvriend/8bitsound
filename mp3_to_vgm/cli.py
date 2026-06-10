"""Command-line entry point: MP3 -> AY-3-8910 VGM.

    python -m mp3_to_vgm.cli input.mp3 [output.vgm] [options]
"""

from __future__ import annotations

import argparse
import os
import struct
import sys

from . import DEFAULT_FPS, MSX_AY_CLOCK, __version__
from .audio import analyze, load_audio
from .ay import RegisterFile
from .transcribe import transcribe
from .vgm import VgmWriter


def build_vgm(frames, clock: int, fps: int) -> VgmWriter:
    """Render transcribed frames into a VGM command stream (delta-encoded)."""
    writer = VgmWriter(clock=clock, fps=fps)
    regs = RegisterFile()
    for frame in frames:
        for reg, val in regs.apply(frame, clock):
            writer.write_reg(reg, val)
        writer.wait_frame()
    for reg, val in regs.silence():
        writer.write_reg(reg, val)
    writer.end()
    return writer


def self_check(path: str) -> bool:
    """Validate the structural invariants of a written .vgm file."""
    with open(path, "rb") as f:
        blob = f.read()
    ok = True

    def check(cond: bool, msg: str) -> None:
        nonlocal ok
        status = "ok " if cond else "FAIL"
        print(f"  [{status}] {msg}")
        ok = ok and cond

    magic = blob[0:4]
    version = struct.unpack_from("<I", blob, 0x08)[0]
    eof = struct.unpack_from("<I", blob, 0x04)[0]
    ay_clock = struct.unpack_from("<I", blob, 0x74)[0]
    data_off = struct.unpack_from("<I", blob, 0x34)[0] + 0x34

    check(magic == b"Vgm ", f'magic = {magic!r}')
    check(version == 0x151, f"version = 0x{version:X}")
    check(eof == len(blob) - 4, f"EOF offset = {eof} (file {len(blob)})")
    check(ay_clock > 0, f"AY8910 clock = {ay_clock}")
    check(data_off == 0x100, f"data offset = 0x{data_off:X}")
    check(blob[-1] == 0x66, "stream ends with 0x66")
    return ok


def main(argv=None) -> int:
    p = argparse.ArgumentParser(
        prog="mp3_to_vgm",
        description="Convert an MP3 into an AY-3-8910 VGM chiptune playable by the VGM Analyzer.",
    )
    p.add_argument("input", help="input audio file (mp3/wav/...)")
    p.add_argument("output", nargs="?", help="output .vgm path (default: input name)")
    p.add_argument("--fps", type=int, default=DEFAULT_FPS, help="frames per second (50=PAL, 60=NTSC)")
    p.add_argument("--clock", type=int, default=MSX_AY_CLOCK, help="AY-3-8910 input clock in Hz")
    p.add_argument("--max-voices", type=int, default=3, help="max simultaneous tone channels (1-3)")
    p.add_argument("--no-noise", action="store_true", help="disable percussion -> noise generator")
    p.add_argument("--gain", type=float, default=1.0, help="volume scaling before quantisation")
    p.add_argument("--no-vgz", action="store_true", help="do not also write a gzipped .vgz")
    p.add_argument("--self-check", action="store_true", help="validate the written .vgm header")
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    args = p.parse_args(argv)

    out_vgm = args.output or (os.path.splitext(args.input)[0] + ".vgm")
    max_voices = max(1, min(3, args.max_voices))

    print(f"Loading {args.input} ...")
    y = load_audio(args.input, sr=44100)
    analysis = analyze(y, sr=44100, fps=args.fps)
    print(f"  {analysis.duration:.1f}s, {analysis.n_frames} frames @ {args.fps} fps")

    print("Transcribing to 3 AY voices + noise ...")
    frames = transcribe(
        analysis,
        max_voices=max_voices,
        use_noise=not args.no_noise,
        gain=args.gain,
    )

    writer = build_vgm(frames, clock=args.clock, fps=args.fps)
    vgm_size = writer.save(out_vgm)
    print(f"Wrote {out_vgm} ({vgm_size} bytes)")

    if not args.no_vgz:
        out_vgz = os.path.splitext(out_vgm)[0] + ".vgz"
        vgz_size = writer.save_vgz(out_vgz)
        print(f"Wrote {out_vgz} ({vgz_size} bytes)")

    if args.self_check:
        print("Self-check:")
        if not self_check(out_vgm):
            return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
