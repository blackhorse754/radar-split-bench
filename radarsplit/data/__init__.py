from .base import Recording, RecordingSet, WindowIndex, make_windows, slice_window
from .soli import load_soli
from .tinyradar import load_tinyradar


def load_dataset(name: str, root: str, task: str = "gesture", pool: str = "multi", **kw) -> RecordingSet:
    if name == "soli":
        if task != "gesture":
            raise ValueError("Soli supports task='gesture' only (its background class has no user).")
        return load_soli(root, pool=pool, **kw)
    if name == "tinyradar":
        return load_tinyradar(root, task=task, pool=pool, **kw)
    raise ValueError(f"unknown dataset {name!r}")
