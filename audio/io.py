"""Audio loading shared by every audio model, so all of them see the same input:
16 kHz mono, first 64600 samples (~4 s, AASIST's eval setting), short clips tiled."""
from __future__ import annotations

import numpy as np
import soundfile as sf

SR = 16000
CUT = 64600


def load_wave(path: str, cut: int = CUT) -> np.ndarray:
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    if sr != SR:
        import torch
        import torchaudio.functional as AF
        x = AF.resample(torch.from_numpy(x), sr, SR).numpy()
    if len(x) == 0:
        raise ValueError(f"empty audio: {path}")
    if len(x) >= cut:
        return x[:cut]
    return np.tile(x, cut // len(x) + 1)[:cut]
