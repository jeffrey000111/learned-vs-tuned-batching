"""Figure for the 2024 replication: mean latency of the best RL over the rule.

One row per condition: the ratio in each of the 14 windows (peak and trough
windows in two colours), pooled over the windows, and on the 2023 test split.
Drawn from results/replication/evaluation/window/ and results/test/.

Usage:
    python scripts/plot_replication.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

from adaptive_batching.experiment import PRIMARY, SECONDARY  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results/replication/evaluation/ratios.png"
SURFACE, TEXT, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
PEAK, TROUGH = "#2a78d6", "#eb6834"


def main() -> None:
    plt.rcParams.update({"font.size": 9, "text.color": TEXT, "axes.labelcolor": MUTED,
                         "xtick.color": MUTED, "ytick.color": MUTED})
    conditions = list(PRIMARY + SECONDARY)
    fig, ax = plt.subplots(figsize=(8.5, 0.42 * len(conditions) + 1.4), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    labels = []
    for row, c in enumerate(conditions):
        y = len(conditions) - 1 - row
        record = json.loads((ROOT / f"results/replication/evaluation/window/{c.id}.json")
                            .read_text())
        best = record["best_rl_algorithm"]
        for info in record["windows"].values():
            rule = info["policies"]["rule"]["metrics"]["mean_latency_s"]
            rl = np.mean([info["policies"][f"{best}_seed{s}"]["metrics"]["mean_latency_s"]
                          for s in range(1, 6)])
            ax.plot(rl / rule, y, "o", markersize=4.5, alpha=0.8, zorder=3,
                    color=PEAK if info["kind"] == "peak" else TROUGH,
                    markeredgecolor=SURFACE, markeredgewidth=0.6)
        pooled = record["comparisons"][best]["all_windows"]["ratio_to_rule"]
        ax.plot(pooled, y, "|", markersize=14, markeredgewidth=2.2, color=TEXT, zorder=4)
        ax.plot(record["ratio_2023_test"], y, "D", markersize=5, fillstyle="none",
                markeredgewidth=1.3, color=MUTED, zorder=4)
        labels.append(f"{c.scenario_name}, {c.trace}, {c.load} ({best.upper()})")
    ax.axvline(1.0, color=MUTED, linewidth=1.2, linestyle=(0, (4, 3)), zorder=2)
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_yticks(range(len(conditions)))
    ax.set_yticklabels(labels[::-1])
    ax.set_xlabel("mean latency, best RL (mean of 5 seeds) / strongest rule")
    ax.grid(True, axis="x", color=GRID, linewidth=0.8, zorder=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    handles = [
        plt.Line2D([], [], color=PEAK, marker="o", linestyle="", label="peak window"),
        plt.Line2D([], [], color=TROUGH, marker="o", linestyle="", label="trough window"),
        plt.Line2D([], [], color=TEXT, marker="|", markersize=12, markeredgewidth=2,
                   linestyle="", label="pooled, 14 windows"),
        plt.Line2D([], [], color=MUTED, marker="D", fillstyle="none", linestyle="",
                   label="2023 test split"),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False,
               bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(OUT, dpi=150, facecolor=SURFACE)
    print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
