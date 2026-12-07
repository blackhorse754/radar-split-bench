"""Collect result JSONs into tables and the main figure.

  python -m radarsplit.aggregate --results results --out report

Writes:
  report/runs.csv           one row per run
  report/summary.csv        mean +- std over folds and seeds
  report/inflation.csv      gap between each protocol and the honest one
                            (loso for multi-user pools, cross_session for single)
  report/summary.md         the same as Markdown tables
  report/inflation_<name>.png
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

ORDER = ["random_window", "random_recording", "cross_session", "loso"]


def load_runs(results: str | Path) -> pd.DataFrame:
    rows = []
    for f in Path(results).rglob("*_seed*.json"):  # training runs only (not efficiency files)
        r = json.loads(f.read_text())
        rows.append(dict(
            dataset=r["dataset"], task=r["task"], pool=r["pool"], protocol=r["protocol"], model=r["model"],
            fold=r["fold"], seed=r["seed"], params=r.get("n_params"),
            accuracy=r["test"]["accuracy"], balanced_accuracy=r["test"]["balanced_accuracy"],
            macro_f1=r["test"]["macro_f1"], shared_users=r["leakage"]["shared_users"],
            overlap_windows=r["leakage"]["test_windows_overlapping_train"]))
    if not rows:
        raise SystemExit(f"no result files under {results}")
    return pd.DataFrame(rows)


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    # average over folds first, then mean/std across seeds
    per_seed = df.groupby(["dataset", "task", "pool", "model", "protocol", "seed"], as_index=False)[
        ["accuracy", "balanced_accuracy", "macro_f1"]].mean()
    g = per_seed.groupby(["dataset", "task", "pool", "model", "protocol"])
    s = g[["accuracy", "balanced_accuracy", "macro_f1"]].agg(["mean", "std"])
    s.columns = [f"{a}_{b}" for a, b in s.columns]
    s["n_seeds"] = g.size()
    return s.reset_index()


def inflation(summary: pd.DataFrame, metric: str = "macro_f1") -> pd.DataFrame:
    rows = []
    for key, grp in summary.groupby(["dataset", "task", "pool", "model"]):
        honest = "loso" if key[2] == "multi" else "cross_session"
        ref = grp[grp.protocol == honest]
        if ref.empty:
            continue
        ref_v = ref[f"{metric}_mean"].iloc[0]
        for _, r in grp.iterrows():
            rows.append(dict(zip(["dataset", "task", "pool", "model"], key), protocol=r.protocol,
                             honest_protocol=honest, value=r[f"{metric}_mean"], honest=ref_v,
                             inflation_points=100 * (r[f"{metric}_mean"] - ref_v)))
    return pd.DataFrame(rows)


def plot(summary: pd.DataFrame, out: Path, metric: str = "macro_f1") -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for key, grp in summary.groupby(["dataset", "task", "pool"]):
        protos = [p for p in ORDER if p in set(grp.protocol)]
        models = sorted(grp.model.unique())
        fig, ax = plt.subplots(figsize=(1.6 + 1.3 * len(models), 3.2))
        w = 0.8 / len(protos)
        for i, p in enumerate(protos):
            sub = grp[grp.protocol == p].set_index("model").reindex(models)
            ax.bar([m + i * w for m in range(len(models))], sub[f"{metric}_mean"] * 100,
                   w, yerr=sub[f"{metric}_std"].fillna(0) * 100, label=p, capsize=2)
        ax.set_xticks([m + w * (len(protos) - 1) / 2 for m in range(len(models))], models)
        ax.set_ylabel(f"test {metric} (%)")
        ax.set_ylim(0, 100)
        ax.set_title("-".join(key))
        ax.legend(fontsize=8, frameon=False)
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        fig.savefig(out / f"inflation_{'-'.join(key)}.png", dpi=200)
        plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="report")
    ap.add_argument("--metric", default="macro_f1")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    runs = load_runs(a.results)
    runs.to_csv(out / "runs.csv", index=False)
    s = summarise(runs)
    s.to_csv(out / "summary.csv", index=False)
    inf = inflation(s, a.metric)
    inf.to_csv(out / "inflation.csv", index=False)
    with open(out / "summary.md", "w") as f:
        f.write(s.to_markdown(index=False, floatfmt=".3f") + "\n\n" + inf.to_markdown(index=False, floatfmt=".2f"))
    plot(s, out, a.metric)
    print(s.to_string(index=False))
    print(inf.to_string(index=False))
