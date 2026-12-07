"""Classical (non-ML) presence detector: motion energy + threshold.

The same idea as the thesis's range-FFT / clutter-removal / movement-threshold
pipeline. Feature = mean absolute frame-to-frame change plus mean energy. The
threshold is chosen on training data to maximise balanced accuracy.
"""
from __future__ import annotations

import numpy as np


def motion_feature(windows: np.ndarray) -> np.ndarray:
    """windows: (N, L, C, H, W) -> (N,)"""
    w = windows.astype(np.float32)
    diff = np.abs(np.diff(w, axis=1)).mean(axis=(1, 2, 3, 4)) if w.shape[1] > 1 else 0
    return diff + w.mean(axis=(1, 2, 3, 4))


class EnergyThreshold:
    n_params = 1

    def fit(self, feat: np.ndarray, y: np.ndarray) -> "EnergyThreshold":
        best = (-1.0, 0.0)
        for t in np.quantile(feat, np.linspace(0.01, 0.99, 199)):
            p = feat > t
            bal = 0.5 * ((p[y == 1]).mean() + (~p[y == 0]).mean())
            best = max(best, (bal, t))
        self.threshold = float(best[1])
        return self

    def predict(self, feat: np.ndarray) -> np.ndarray:
        return (feat > self.threshold).astype(int)
