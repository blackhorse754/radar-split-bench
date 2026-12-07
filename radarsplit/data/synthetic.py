"""Synthetic stand-ins for Soli and TinyRadar, written in the real on-disk formats.

They are only for testing the pipeline without the real data. Each user gets a
personal "signature" (a shift and scale of the gesture pattern), so a model can
partly recognise users. That makes leakage visible: random splits should score
higher than leave-one-subject-out, as in real data.
"""
from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np

from .soli import MULTI_USER_SESSIONS, SINGLE_USER_SESSIONS
from .tinyradar import ALL_CLASSES


def _user_sig(rng, strength=3.0):
    return dict(dr=rng.normal(0, strength), dv=rng.normal(0, strength), scale=rng.uniform(0.6, 1.4))


def _blob_frames(g, T, sig, rng, H=32, W=32):
    """A blob moving along a class-specific path in (range, velocity)."""
    t = np.linspace(0, 1, T)
    ang = 2 * np.pi * g / 11
    r = H / 2 + sig["dr"] + 8 * np.cos(ang) * (t - 0.5) * 2
    v = W / 2 + sig["dv"] + 8 * np.sin(ang) * np.sin(np.pi * t * (1 + g % 3))
    R, V = np.mgrid[0:H, 0:W]
    out = np.stack([np.exp(-((R - r_) ** 2 + (V - v_) ** 2) / 6.0) for r_, v_ in zip(r, v)])
    return sig["scale"] * out + 0.3 * rng.random((T, H, W))


def make_synthetic_soli(root: str | Path, instances: int = 4, seed: int = 0) -> Path:
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    for s in MULTI_USER_SESSIONS + SINGLE_USER_SESSIONS:
        sig = _user_sig(rng)
        for g in range(11):
            for i in range(instances):
                T = int(rng.integers(30, 50))
                x = _blob_frames(g, T, sig, rng).reshape(T, 1024).astype(np.float32)
                with h5py.File(root / f"{g}_{s}_{i}.h5", "w") as f:
                    for c in range(4):
                        f.create_dataset(f"ch{c}", data=x * (1 + 0.1 * c))
                    f.create_dataset("label", data=np.full((T, 1), g))
    return root


def make_synthetic_tinyradar(root: str | Path, people: int = 6, single_sessions: int = 3,
                             instances: int = 4, sweeps: int = 96, range_points: int = 128,
                             seed: int = 0) -> Path:
    root = Path(root)
    rng = np.random.default_rng(seed)
    dirs = [f"p{k}" for k in range(1, people + 1)] + [f"p0_{k}" for k in range(1, single_sessions + 1)]
    t = np.arange(sweeps)[:, None]
    rr = np.arange(range_points)[None, :]
    for d in dirs:
        (root / d).mkdir(parents=True, exist_ok=True)
        sig = _user_sig(rng, strength=4.0)
        for ci, name in enumerate(ALL_CLASSES):
            arr = np.zeros((instances, sweeps, range_points, 2), np.complex64)
            for i in range(instances):
                for k in range(2):
                    noise = 0.3 * (rng.normal(size=(sweeps, range_points)) + 1j * rng.normal(size=(sweeps, range_points)))
                    if name == "NoHand":
                        arr[i, :, :, k] = noise
                        continue
                    r0 = 30 + 6 * (ci % 6) + sig["dr"]
                    f = (ci - 6) / 40 + sig["dv"] / 100
                    env = np.exp(-((rr - r0) ** 2) / 20.0)
                    arr[i, :, :, k] = sig["scale"] * env * np.exp(2j * np.pi * f * t) + noise
            np.save(root / d / f"{name}_1s.npy", arr)
    return root
