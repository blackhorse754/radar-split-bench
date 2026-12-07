"""Print the folder layout and array shapes of a downloaded dataset.

  python scripts/inspect_data.py /kaggle/input/tinyradar

Run this first on the real data and compare it with the layout each loader
expects (see radarsplit/data/soli.py and tinyradar.py). If the layout is
different, paste the output to whoever is adapting the loader.
"""
import sys
from collections import Counter
from pathlib import Path

import numpy as np


def main(root: str, max_dirs: int = 8, max_files: int = 6) -> None:
    root = Path(root)
    exts = Counter(p.suffix for p in root.rglob("*") if p.is_file())
    print(f"{root}: file types {dict(exts)}")
    dirs = sorted({p.parent for p in root.rglob("*") if p.is_file()})
    print(f"{len(dirs)} folders containing files; first {max_dirs}:")
    for d in dirs[:max_dirs]:
        files = sorted(p for p in d.iterdir() if p.is_file())
        print(f"  {d.relative_to(root) if d != root else '.'}/  ({len(files)} files)")
        for f in files[:max_files]:
            info = ""
            if f.suffix == ".npy":
                a = np.load(f, mmap_mode="r")
                info = f"shape={a.shape} dtype={a.dtype}"
            elif f.suffix in (".h5", ".hdf5"):
                import h5py
                with h5py.File(f, "r") as h:
                    info = ", ".join(f"{k}{h[k].shape}" for k in h.keys())
            print(f"      {f.name}  {info}")


if __name__ == "__main__":
    main(sys.argv[1])
