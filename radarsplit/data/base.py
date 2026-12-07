"""Core data structures shared by all datasets.

A dataset is loaded as a list of ``Recording`` objects (one gesture instance or
sequence each, with its user and session). Training samples are fixed-length
*windows* of consecutive frames cut from recordings. Windows are never copied:
``WindowIndex`` only stores (recording, start) pairs, and frames are sliced on
the fly. This keeps memory low and makes the split protocols easy to define,
because every window knows which recording, session and user it came from.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass
class Recording:
    frames: np.ndarray  # (T, C, H, W), float16 or float32
    label: int
    user: str
    session: str
    rec_id: str


@dataclass
class RecordingSet:
    recordings: list[Recording]
    class_names: list[str]
    name: str = ""
    info: dict = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.recordings)

    @property
    def frame_shape(self) -> tuple[int, int, int]:
        return tuple(self.recordings[0].frames.shape[1:])

    # ---- simple on-disk cache (preprocessing TinyRadar is slow) ----
    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        lengths = np.array([len(r.frames) for r in self.recordings])
        np.savez(
            path,
            frames=np.concatenate([r.frames for r in self.recordings]).astype(np.float16),
            lengths=lengths,
            label=np.array([r.label for r in self.recordings]),
            user=np.array([r.user for r in self.recordings]),
            session=np.array([r.session for r in self.recordings]),
            rec_id=np.array([r.rec_id for r in self.recordings]),
            class_names=np.array(self.class_names),
            name=np.array(self.name),
        )

    @classmethod
    def load(cls, path: str | Path) -> "RecordingSet":
        z = np.load(path, allow_pickle=False)
        ends = np.cumsum(z["lengths"])
        starts = ends - z["lengths"]
        frames = z["frames"]
        recs = [
            Recording(frames[s:e], int(lab), str(u), str(se), str(rid))
            for s, e, lab, u, se, rid in zip(
                starts, ends, z["label"], z["user"], z["session"], z["rec_id"]
            )
        ]
        return cls(recs, [str(c) for c in z["class_names"]], str(z["name"]))


@dataclass
class WindowIndex:
    """All windows of ``length`` frames, taken every ``stride`` frames."""

    rec: np.ndarray  # index into RecordingSet.recordings
    start: np.ndarray
    y: np.ndarray
    user: np.ndarray
    session: np.ndarray
    rec_id: np.ndarray
    length: int
    stride: int

    def __len__(self) -> int:
        return len(self.rec)


def make_windows(rs: RecordingSet, length: int, stride: int) -> WindowIndex:
    """Cut every recording into windows. Recordings shorter than ``length``
    give one window, which is zero-padded at the end when sliced."""
    rec, start = [], []
    for i, r in enumerate(rs.recordings):
        T = len(r.frames)
        starts = [0] if T <= length else list(range(0, T - length + 1, stride))
        rec += [i] * len(starts)
        start += starts
    rec = np.array(rec)
    recs = rs.recordings
    return WindowIndex(
        rec=rec,
        start=np.array(start),
        y=np.array([recs[i].label for i in rec]),
        user=np.array([recs[i].user for i in rec]),
        session=np.array([recs[i].session for i in rec]),
        rec_id=np.array([recs[i].rec_id for i in rec]),
        length=length,
        stride=stride,
    )


def slice_window(rs: RecordingSet, idx: WindowIndex, k: int) -> np.ndarray:
    """Return window ``k`` as float32 (L, C, H, W), zero-padded if needed."""
    frames = rs.recordings[idx.rec[k]].frames
    s = idx.start[k]
    w = frames[s : s + idx.length].astype(np.float32)
    if len(w) < idx.length:
        pad = np.zeros((idx.length - len(w),) + w.shape[1:], np.float32)
        w = np.concatenate([w, pad])
    return w


def filter_recordings(rs: RecordingSet, keep) -> RecordingSet:
    return RecordingSet([r for r in rs.recordings if keep(r)], rs.class_names, rs.name, rs.info)
