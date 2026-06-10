"""Optional pre-stage: split a mix into stems with Demucs (``--separate``).

htdemucs yields four stems — vocals / drums / bass / other — which map naturally
onto the AY's three tone voices plus the noise generator:

    vocals  -> lead voice        (channel A)
    other   -> harmony / chords  (remaining tone channels, polyphonic)
    bass    -> bass voice        (lowest channel, monophonic, low-clamped)
    drums   -> noise generator   (R6 period + mixer, gated)

Separation is the expensive part of the chain, so stems are cached on disk next
to the output and reused on re-runs (e.g. when only tuning --max-voices).

Demucs and torch are imported lazily inside :func:`separate_stems` so the rest
of the package works without them when --separate is not used.
"""

from __future__ import annotations

import os

STEMS = ("vocals", "drums", "bass", "other")


def _cache_dir(out_path: str, model: str, track: str) -> str:
    base = os.path.dirname(os.path.abspath(out_path)) or "."
    return os.path.join(base, ".stems_cache", model, track)


def _existing(cache: str):
    paths = {s: os.path.join(cache, f"{s}.wav") for s in STEMS}
    if all(os.path.isfile(p) for p in paths.values()):
        return paths
    return None


def separate_stems(
    input_path: str,
    out_path: str,
    model: str = "htdemucs",
    device: str | None = None,
) -> dict:
    """Return ``{stem_name: wav_path}`` for the four htdemucs stems.

    A cache hit (all four WAVs present) skips separation entirely.
    """
    track = os.path.splitext(os.path.basename(input_path))[0]
    cache = _cache_dir(out_path, model, track)

    hit = _existing(cache)
    if hit:
        print(f"  stems cache hit -> {cache}")
        return hit

    os.makedirs(cache, exist_ok=True)

    # Go via Demucs' lower-level functions and write the stems ourselves with
    # soundfile. demucs 4.0.1 has no demucs.api module, and torchaudio.save in
    # torch 2.12 routes through the optional TorchCodec backend — both avoided
    # by using get_model / apply_model / soundfile directly.
    import soundfile as sf
    import torch as th
    from demucs.pretrained import get_model
    from demucs.apply import apply_model
    from demucs.separate import load_track

    if device is None:
        if th.backends.mps.is_available():
            device = "mps"
        elif th.cuda.is_available():
            device = "cuda"
        else:
            device = "cpu"

    print(f"  running demucs ({model}) on {device} — this can take a minute ...")
    net = get_model(name=model)
    net.to(device)
    net.eval()

    wav = load_track(input_path, net.audio_channels, net.samplerate)
    ref = wav.mean(0)
    std = ref.std()
    if float(std) == 0.0:
        std = std + 1e-8
    wav = (wav - ref.mean()) / std

    with th.no_grad():
        sources = apply_model(net, wav[None], device=device, progress=True)[0]
    sources = sources * std + ref.mean()

    sr = net.samplerate
    by_name = {name: sources[i] for i, name in enumerate(net.sources)}

    paths: dict = {}
    for s in STEMS:
        if s not in by_name:
            raise RuntimeError(
                f"demucs model {model!r} has no stem {s!r}; got {list(net.sources)}"
            )
        # tensor is (channels, samples); soundfile wants (samples, channels)
        arr = by_name[s].detach().cpu().numpy().T
        dst = os.path.join(cache, f"{s}.wav")
        sf.write(dst, arr, sr)
        paths[s] = dst
    return paths
