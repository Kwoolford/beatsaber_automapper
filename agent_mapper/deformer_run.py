#!/usr/bin/env python
"""Separate songs into DeFormer's 12 stems. Runs inside DeFormer's OWN environment, never this repo's.

DeFormer (Meta, CC-BY-NC 4.0, https://github.com/facebookresearch/DeFormer) splits a mix into
drums, bass, vocals, piano, ac_guitar, e_guitar, wind, pitched_perc, keys, sitar, sfx, strings.
It lives in its own checkout with its own venv so its torch pins never touch the automapper's.
`stemcache.stems_deformer()` calls this script through that venv; you can also run it directly:

    $DEFORMER_HOME/.venv/bin/python agent_mapper/deformer_run.py OUT_DIR song.ogg [song2.mp3 ...]

Writes OUT_DIR/<song stem>.npz: each stem as mono float16 at 22 050 Hz (the `stemcache` format),
plus `rms_db` per stem (whole-song loudness, for a quick "is anything here" check).
Weights: `$DEFORMER_HOME/checkpoints/deformer_m.pt`, loaded with `weights_only=True` by DeFormer's own
`load_model`. Verify it against the Hugging Face `checksums.sha256` before first use.
"""

from __future__ import annotations

import os
import pathlib
import sys
import time

import numpy as np
import torch
import torchaudio

from deformer.inference import Separator, load_model, read_audio

SR_OUT = 22050


def _slot_at_a_time(model):
    """Make `model(mix)` decode the 12 slots one by one instead of all at once.

    DeFormer's forward folds all K slots onto the batch axis for the shared decoder. On a 32 GB card
    one 4 s window then runs out of memory (the authors ran it on 80 GB H100s). The decoder treats each
    slot independently except the last readout, which has its own module per slot (`readout.slots[k]`),
    so decoding slot k alone with that module gives the same result with ~1/12 of the decoder memory.
    """
    from deformer.model.blocks import PerSlotReadout

    def forward(mix):
        B, _, L = mix.shape
        spec = model._stft(torch.nn.functional.pad(mix, (0, model.cfg.stft_padding())))
        outs = []
        with model._body_autocast(spec):
            latent, levels = model._encode(spec)
            slots = model.bottleneck(latent)                         # [B, K, Fr, T, C]
            for k in range(model.n_slots):
                x = slots[:, k].permute(0, 3, 1, 2)                  # [B, C, Fr, T]
                for fusion, up, (skip, sizes, sizes_in) in zip(model.fusions, model.upsamplers, reversed(levels)):
                    x = fusion(x, skip)
                    x = (up.slots[k] if isinstance(up, PerSlotReadout) else up)(x, sizes, sizes_in)
                outs.append(model._istft(x, B)[..., :L])             # [B, 1, C, L]
        return torch.cat(outs, dim=1)                                # [B, K, C, L]

    model.forward = forward
    return model


def main(argv: list[str]) -> None:
    out_dir = pathlib.Path(argv[0])
    out_dir.mkdir(parents=True, exist_ok=True)
    home = pathlib.Path(os.environ.get("DEFORMER_HOME", pathlib.Path(__file__).resolve().parents[2] / "DeFormer"))
    ckpt = os.environ.get("DEFORMER_CKPT", str(home / "checkpoints" / "deformer_m.pt"))
    dev = os.environ.get("DEFORMER_DEVICE", "cuda" if torch.cuda.is_available() else "cpu")
    if dev.startswith("cuda"):
        # Without this, fp32 attention can fall back to the math kernel, which materialises the full
        # attention matrix: one 4 s window then needed >23 GB. The memory-efficient kernel is exact fp32.
        torch.backends.cuda.enable_math_sdp(False)
    t0 = time.time()
    sep = Separator(_slot_at_a_time(load_model(ckpt, dev)), overlap=0.5, batch_size=int(os.environ.get("DEFORMER_BATCH", "1")))
    print(f"loaded {pathlib.Path(ckpt).name} on {dev} in {time.time() - t0:.1f}s", flush=True)
    for p in map(pathlib.Path, argv[1:]):
        t0 = time.time()
        wav, sr = read_audio(p)
        stems = sep.separate(wav, sr)
        out, rms = {}, {}
        for name, sig in stems.items():
            mono = sig.mean(0)
            if sr != SR_OUT:
                mono = torchaudio.functional.resample(mono, sr, SR_OUT)
            a = mono.numpy()
            rms[name] = float(20 * np.log10(np.sqrt(np.mean(a.astype("float64") ** 2)) + 1e-9))
            out[name] = a.astype("float16")
        np.savez_compressed(out_dir / f"{p.stem}.npz", **out,
                            rms_names=np.array(list(rms)), rms_db=np.array(list(rms.values()), "float32"))
        print(f"{p.name}: {wav.shape[-1] / sr:.0f}s in {time.time() - t0:.1f}s  "
              + "  ".join(f"{k} {v:.0f}" for k, v in rms.items()), flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
