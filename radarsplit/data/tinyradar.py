"""Loader for the ETH TinyRadar 11-gesture dataset (Acconeer A1 radar).

Expected layout. This is the per-person NumPy layout used by the TinyRadarNN
preprocessing, and by the thesis code:

    root/p1/PinchIndex_1s.npy, root/p1/Push_1s.npy, ...   (multi-user people)
    root/p0_1/..., root/p0_2/...                           (single user, sessions)

Each file holds an array (instances, sweeps, range_points, sensors) of raw
sweeps, one row per gesture instance.

IMPORTANT: check that your download matches this layout with
``python scripts/inspect_data.py <folder>``. If it differs, adapt
``_iter_files``. Everything else stays the same.

Each instance is turned into a short sequence of Range-Doppler frames: an FFT
over ``fft_window`` sweeps (hop ``fft_hop``), magnitude, log, and average
pooling of the range axis down to ``range_bins``.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from .base import Recording, RecordingSet

ALL_CLASSES = [
    "PinchIndex", "PinchPinky", "FingerSlider", "FingerRub", "SlowSwipeRL",
    "FastSwipeRL", "Push", "Pull", "PalmTilt", "Circle", "PalmHold",
    "NoHand", "RandomGesture",
]
GESTURES = ALL_CLASSES[:11]
_DIR = re.compile(r"^p(\d+)(?:_(\d+))?$")


def _iter_files(root: Path):
    for d in sorted(p for p in root.iterdir() if p.is_dir() and _DIR.match(p.name)):
        person, sess = _DIR.match(d.name).groups()
        for f in sorted(d.glob("*_1s.npy")):
            yield person, sess, f.name[: -len("_1s.npy")], f  # sess is None for p1..pN


def range_doppler(sweeps: np.ndarray, fft_window: int, fft_hop: int, range_bins: int) -> np.ndarray:
    """(S, R, K) sweeps -> (T, K, fft_window, range_bins) log-magnitude frames."""
    S, R, K = sweeps.shape
    starts = range(0, max(S - fft_window, 0) + 1, fft_hop)
    pool = R // range_bins
    frames = []
    for s in starts:
        seg = sweeps[s : s + fft_window]
        seg = seg - seg.mean(axis=0, keepdims=True)  # remove static clutter
        spec = np.abs(np.fft.fftshift(np.fft.fft(seg, axis=0), axes=0))  # (D, R, K)
        spec = spec[:, : pool * range_bins].reshape(fft_window, range_bins, pool, K).mean(2)
        frames.append(np.log1p(spec).transpose(2, 0, 1))  # (K, D, range_bins)
    return np.stack(frames)


def load_tinyradar(
    root: str | Path,
    task: str = "gesture",
    pool: str = "multi",
    fft_window: int = 32,
    fft_hop: int = 16,
    range_bins: int = 64,
) -> RecordingSet:
    """task="gesture": the 11 gestures. task="presence": NoHand (0) vs any hand (1).
    pool="multi": people p1..pN (user = person). pool="single": person 0, sessions."""
    root = Path(root)
    if task == "gesture":
        classes = GESTURES
    elif task == "presence":
        classes = ["no_hand", "hand"]
    else:
        raise ValueError(task)
    recs = []
    for person, sess, gesture, f in _iter_files(root):
        is_single = sess is not None  # folders p0_1, p0_2, ...
        if (pool == "single") != is_single or gesture not in ALL_CLASSES:
            continue
        if task == "gesture" and gesture not in GESTURES:
            continue
        label = GESTURES.index(gesture) if task == "gesture" else int(gesture != "NoHand")
        data = np.load(f, mmap_mode="r")
        for i in range(data.shape[0]):
            x = range_doppler(np.asarray(data[i]), fft_window, fft_hop, range_bins)
            recs.append(Recording(x.astype(np.float16), label, f"p{person}", f"s{sess or 1}",
                                  f"{f.parent.name}/{gesture}/{i}"))
    if not recs:
        raise ValueError(f"No TinyRadar recordings for pool={pool!r} under {root}")
    return RecordingSet(recs, classes, name=f"tinyradar-{task}-{pool}",
                        info=dict(fft_window=fft_window, fft_hop=fft_hop, range_bins=range_bins))
