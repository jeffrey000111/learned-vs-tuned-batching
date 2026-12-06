"""Figures for the failed-seed analysis (Deviation 5), drawn from results/ only.

Called by ``scripts/seed_failures.py --stage figures``; can also run alone.
Writes three PNG files to results/posthoc/seed_failures/.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results/posthoc/seed_failures"
SURFACE, TEXT, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
NORMAL, FAILED = "#2a78d6", "#eb6834"
SMOOTH_EPISODES = 15
QUEUE_CONDITIONS = ("pipeline-conv-load0.7", "pipeline-conv-load0.9")


def read(path: Path) -> Any:  # noqa: ANN401
    return json.loads(path.read_text())


def label(cid: str) -> str:
    scenario, trace, load = cid.split("-")
    return f"{scenario}, {trace}, {load.replace('load', 'load ')}"


def style(ax: Any) -> None:  # noqa: ANN401
    ax.set_facecolor(SURFACE)
    ax.grid(True, color=GRID, linewidth=0.8, zorder=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)


def plain_log(ax: Any) -> None:  # noqa: ANN401
    ax.set_yscale("log")
    plain = FuncFormatter(lambda value, _: f"{value:g}")
    ax.yaxis.set_major_formatter(plain)
    ax.yaxis.set_minor_formatter(plain)
    ax.tick_params(axis="y", which="minor", labelsize=7)


def legend_handles(rule_color: str = MUTED) -> list[Any]:
    return [
        plt.Line2D([], [], color=NORMAL, linewidth=2, label="normal seed"),
        plt.Line2D([], [], color=FAILED, linewidth=2, label="failed seed"),
        plt.Line2D([], [], color=rule_color, linewidth=1.5, linestyle=(0, (4, 3)),
                   label="strongest rule"),
    ]


def training(summary: dict[str, Any]) -> None:
    conditions = summary["conditions"]
    fig, axes = plt.subplots(2, len(conditions), figsize=(3.6 * len(conditions), 6.4),
                             facecolor=SURFACE, squeeze=False)
    for col, cid in enumerate(conditions):
        algorithm = summary["per_condition"][cid]["algorithm"]
        rule_dev = summary["per_condition"][cid]["rule"]["dev"]["mean_latency_s"]
        top, bottom = axes[0][col], axes[1][col]
        for seed_row in summary["per_condition"][cid]["seeds"]:
            seed, color = seed_row["seed"], FAILED if seed_row["failed"] else NORMAL
            log = read(OUT / "training" / cid / f"{algorithm}_seed{seed}.json")
            ep = np.array(log["episodes"]["rows"], dtype=float).reshape(-1, 3)
            per_decision = ep[:, 1] / ep[:, 2]
            kernel = np.ones(SMOOTH_EPISODES) / SMOOTH_EPISODES
            smooth = np.convolve(per_decision, kernel, mode="valid")
            top.plot(ep[SMOOTH_EPISODES - 1:, 0] / 1e3, smooth, color=color, linewidth=1.2,
                     alpha=0.9, zorder=3)
            curve = log["dev_curve"]
            bottom.plot([p["steps"] / 1e3 for p in curve],
                        [p["dev_mean_latency_s"] / rule_dev for p in curve],
                        color=color, linewidth=1.5, marker="o", markersize=3, zorder=3)
        bottom.axhline(1.0, color=MUTED, linewidth=1.5, linestyle=(0, (4, 3)), zorder=2)
        plain_log(bottom)
        for ax in (top, bottom):
            style(ax)
        top.set_title(f"{label(cid)} ({algorithm.upper()})", fontsize=10, color=TEXT)
        bottom.set_xlabel("training decisions (thousands)")
        if col == 0:
            top.set_ylabel(f"training reward per decision\n(mean of {SMOOTH_EPISODES} episodes)")
            bottom.set_ylabel("dev mean latency / rule's")
    fig.legend(handles=legend_handles(), loc="upper center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(OUT / "training.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)


def queues(summary: dict[str, Any]) -> None:
    rows = [c for c in QUEUE_CONDITIONS if c in summary["conditions"]]
    stage_names = ("stage 1 (BERT-base)", "stage 2 (BERT-large)", "stage 3 (BERT-base)")
    fig, axes = plt.subplots(len(rows), 3, figsize=(12, 3.2 * len(rows)), facecolor=SURFACE,
                             squeeze=False)
    for r, cid in enumerate(rows):
        behaviour = read(OUT / "behaviour" / f"{cid}.json")
        failed = {s["seed"]: s["failed"] for s in summary["per_condition"][cid]["seeds"]}
        series = [("rule", behaviour["rule"]["test"]["queue_series"], TEXT, (0, (4, 3)))]
        series += [(f"seed {s}", behaviour["seeds"][str(s)]["test"]["queue_series"],
                    FAILED if failed[s] else NORMAL, "-") for s in failed]
        for stage in range(3):
            ax = axes[r][stage]
            style(ax)
            for name, data, color, dash in series:
                ax.plot(np.array(data["time_s"]) / 60, data["queue_len_by_stage"][stage],
                        color=color, linewidth=1.2 if name == "rule" else 1.0, linestyle=dash,
                        alpha=0.85, zorder=5 if name == "rule" else 3)
            ax.set_title(f"{label(cid)}: {stage_names[stage]}", fontsize=9, color=TEXT)
            if stage == 0:
                ax.set_ylabel("queued requests (test split)")
            if r == len(rows) - 1:
                ax.set_xlabel("simulated time (minutes)")
    fig.legend(handles=legend_handles(TEXT), loc="upper center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(OUT / "queues_test.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)


def best_of_k(summary: dict[str, Any]) -> None:
    conditions = summary["conditions"]
    fig, axes = plt.subplots(1, len(conditions), figsize=(3.4 * len(conditions), 3.6),
                             facecolor=SURFACE, squeeze=False)
    for col, cid in enumerate(conditions):
        ax = axes[0][col]
        style(ax)
        info = summary["best_of_k"][cid]
        ks = [row["k"] for row in info["by_k"]]
        ax.plot(ks, [row["expected_test_ratio"] for row in info["by_k"]], color=NORMAL,
                linewidth=2, marker="o", markersize=5, zorder=3, label="expected")
        ax.plot(ks, [row["worst_test_ratio"] for row in info["by_k"]], color=FAILED,
                linewidth=2, marker="s", markersize=5, zorder=3, label="worst subset")
        ax.axhline(1.0, color=MUTED, linewidth=1.5, linestyle=(0, (4, 3)), zorder=2)
        plain_log(ax)
        ax.set_xticks(ks)
        ax.set_xticklabels([f"{k}\n({k}x)" for k in ks])
        ax.set_title(label(cid), fontsize=10, color=TEXT)
        ax.set_xlabel("seeds trained, k\n(training cost)")
        if col == 0:
            ax.set_ylabel("test mean latency / rule's\nof the seed best on dev")
    handles = [
        plt.Line2D([], [], color=NORMAL, linewidth=2, marker="o", label="expected over subsets"),
        plt.Line2D([], [], color=FAILED, linewidth=2, marker="s", label="worst subset"),
        plt.Line2D([], [], color=MUTED, linewidth=1.5, linestyle=(0, (4, 3)),
                   label="strongest rule"),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(OUT / "best_of_k.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)


def main() -> None:
    plt.rcParams.update({"font.size": 9, "text.color": TEXT, "axes.labelcolor": MUTED,
                         "xtick.color": MUTED, "ytick.color": MUTED})
    summary = read(OUT / "summary.json")
    training(summary)
    queues(summary)
    best_of_k(summary)


if __name__ == "__main__":
    main()
