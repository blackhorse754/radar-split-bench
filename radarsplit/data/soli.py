"""Loader for the Google Soli dataset (deep-soli).

Format (from github.com/simonwsw/deep-soli README):
  * one HDF5 file per sequence, named ``[gesture]_[session]_[instance].h5``
  * datasets ``ch0`` .. ``ch3`` with shape (frames, 1024) -> 32x32 Range-Doppler
    images, plus ``label``
  * gesture IDs 0-10 are gestures, 11 is background (no hand)

Session arrangement (same README):
  * cross-user evaluation: sessions 2, 3, 5, 6, 8, 9, 10, 11, 12, 13,
    one user per session, 25 instances per gesture
  * single-user cross-session evaluation: sessions 0, 1, 4, 7 (50 instances)
    and 13, 14 (25 instances)

Note: session 13 is listed under both arrangements in the README. We put it in
the multi-user pool, because that pool needs 10 users. The single-user pool
uses 0, 1, 4, 7, 14.

Note: the official split file ``config/file_half.json`` puts all 10 users in
both train and eval, so the widely quoted 87% is a *within-user* result.
"""
from __future__ import annotations

import re
from pathlib import Path

import h5py
import numpy as np

from .base import Recording, RecordingSet

GESTURES = [f"g{i}" for i in range(11)]  # label order of the released data
BACKGROUND_ID = 11
MULTI_USER_SESSIONS = [2, 3, 5, 6, 8, 9, 10, 11, 12, 13]
SINGLE_USER_SESSIONS = [0, 1, 4, 7, 14]

_NAME = re.compile(r"^(\d+)_(\d+)_(\d+)\.h5$")


def load_soli(
    root: str | Path,
    pool: str = "multi",
    channels: tuple[int, ...] = (0, 1, 2, 3),
    log_scale: bool = False,
) -> RecordingSet:
    """Load Soli gestures 0-10.

    pool="multi":  users = sessions 2,3,5,6,8,9,10,11,12,13 (one user each)
    pool="single": one user, sessions 0,1,4,7,14 (for cross-session tests)
    """
    root = Path(root)
    files = sorted(p for p in root.rglob("*.h5") if _NAME.match(p.name))
    if not files:
        raise FileNotFoundError(f"No Soli files named g_s_i.h5 found under {root}")
    sessions = MULTI_USER_SESSIONS if pool == "multi" else SINGLE_USER_SESSIONS
    recs = []
    for p in files:
        g, s, i = map(int, _NAME.match(p.name).groups())
        if g == BACKGROUND_ID or s not in sessions:
            continue
        with h5py.File(p, "r") as f:
            chans = [f[f"ch{c}"][()].reshape(-1, 32, 32) for c in channels]
        x = np.stack(chans, axis=1).astype(np.float32)  # (T, C, 32, 32)
        if log_scale:
            x = np.log1p(np.maximum(x, 0))
        user = f"s{s}" if pool == "multi" else "single"
        recs.append(Recording(x.astype(np.float16), g, user, f"s{s}", f"{g}_{s}_{i}"))
    if not recs:
        raise ValueError(f"No recordings for pool={pool!r} under {root}")
    return RecordingSet(recs, GESTURES, name=f"soli-{pool}", info={"channels": list(channels)})
