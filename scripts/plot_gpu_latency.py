"""Figure for the GPU check (Deviation 6): time per batch against batch size.

Points: fine sweep (every batch size 1..64). Solid line: the two-parameter
form fitted on batch <= 8, extrapolated. Drawn from results/real_latency_gpu/.

Usage:
    python scripts/plot_gpu_latency.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DIR = ROOT / "results/real_latency_gpu"
SURFACE, TEXT, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
LENGTH_COLORS = {"128": "#2a78d6", "384": "#eb6834"}


def main() -> None:
    plt.rcParams.update({"font.size": 9, "text.color": TEXT, "axes.labelcolor": MUTED,
                         "xtick.color": MUTED, "ytick.color": MUTED})
    fit = json.loads((DIR / "fit.json").read_text())
    gpus = list(fit["gpus"].items())
    models = list(next(iter(fit["gpus"].values()))["models"])
    fig, axes = plt.subplots(len(gpus), len(models), figsize=(5.2 * len(models), 3.6 * len(gpus)),
                             facecolor=SURFACE, squeeze=False)
    cut = fit["measured_max_batch_for_extrapolation"]
    for r, (_, info) in enumerate(gpus):
        raw = json.loads((ROOT / info["source"]).read_text())
        for c, model in enumerate(models):
            ax = axes[r][c]
            ax.set_facecolor(SURFACE)
            ax.grid(True, color=GRID, linewidth=0.8, zorder=0)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            small = info["models"][model]["product_small_batches"]
            xs = np.arange(1, 65)
            for length, color in LENGTH_COLORS.items():
                pts = sorted((m["batch_size"], m["median_s"]) for m in raw["fine_sweep"]
                             if m["model"] == model and m["seq_len"] == int(length))
                ax.plot([b for b, _ in pts], [1e3 * t for _, t in pts], "o", color=color,
                        markersize=3, zorder=3, label=f"measured, length {length}")
                pred = small["fixed_s"] + small["per_token_s"] * xs * int(length)
                ax.plot(xs, 1e3 * pred, color=color, linewidth=1.5, zorder=2,
                        label=f"fit on b <= {cut}, length {length}")
            ax.axvline(cut, color=MUTED, linewidth=1.0, linestyle=(0, (4, 3)), zorder=1)
            ax.set_title(f"{info['gpu'].replace('NVIDIA ', '')}: {model}", fontsize=10)
            ax.set_xlabel("batch size")
            if c == 0:
                ax.set_ylabel("time per batch (ms)")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False,
               bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(DIR / "gpu_latency.png", dpi=150, facecolor=SURFACE)
    print(f"wrote {(DIR / 'gpu_latency.png').relative_to(ROOT)}")


if __name__ == "__main__":
    main()
