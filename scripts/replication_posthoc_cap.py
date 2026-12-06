"""Post-hoc check (exploratory, no verdict): does the RL advantage survive a rule with cap 32?

Added after the replication results were seen (replication pre-registration,
Deviation 2). In the week-scaled analysis, the conditions whose interval for
the best RL lies entirely below zero are re-simulated on the same windows
with three kinds of policy: the frozen 2023 strongest rule, the same rule
family's "never wait" rule with the largest cap (greedy, cap 32), and the
five frozen seeds of the best RL algorithm. Only single-stage conditions are
checked; a pipeline condition that qualifies is listed as not checked.

The frozen rule and the RL seeds are re-run, not read back, and must equal
the stored runs exactly (the simulator is deterministic). Intervals use the
same stratified paired block bootstrap as the replication, without verdicts.

Runs go to artifacts/replication/posthoc/cap32/ (one file per run, skipped
when present, so an interrupted run resumes); the summary to
results/replication/posthoc/cap32.json.

Usage:
    python scripts/replication_posthoc_cap.py [--workers N]
"""

from __future__ import annotations

import argparse
import json
import os
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import numpy as np
import replication_evaluate as ev

from adaptive_batching.experiment import BY_ID, PRIMARY, SECONDARY
from adaptive_batching.scenarios import MAX_BATCH
from adaptive_batching.stats import stratified_paired_block_bootstrap
from adaptive_batching.training import SEEDS
from adaptive_batching.tuning import build_policies

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "artifacts/replication/posthoc/cap32"
OUT = ROOT / "results/replication/posthoc/cap32.json"
CAP = f"greedy_cap{MAX_BATCH}"
_frozen_make_policy = ev.make_policy


def make_policy(condition: Any, name: str) -> Any:  # noqa: ANN401
    if name == CAP:
        return build_policies([{"family": "greedy", "cap": MAX_BATCH}], condition.scenario)
    return _frozen_make_policy(condition, name)


ev.make_policy = make_policy  # simulate_unit looks the name up at call time


def selected() -> tuple[list[str], list[str]]:
    """Conditions whose week-scaled interval lies entirely below zero."""
    chosen, skipped = [], []
    for c in PRIMARY + SECONDARY:
        record = json.loads((ev.OUT / "week" / f"{c.id}.json").read_text())
        comp = record["comparisons"][record["best_rl_algorithm"]]["all_windows"]
        if comp["intervals"]["mean_latency_relative_difference"]["high"] < 0:
            (chosen if len(c.scenario.stages) == 1 else skipped).append(c.id)
    return chosen, skipped


def policies(cid: str) -> list[str]:
    best = json.loads((ROOT / f"results/selection/{cid}.json").read_text())["best_rl_algorithm"]
    return ["rule", CAP] + [f"{best}_seed{s}" for s in SEEDS]


def path_for(cid: str, window: str, policy: str) -> Path:
    return RUNS / cid / window / f"{policy}.json"


def run_one(job: tuple[str, str, str, str]) -> str:
    import torch

    torch.set_num_threads(1)
    cid, window_name, policy, commit = job
    path = path_for(cid, window_name, policy)
    if path.exists():
        return f"skip {path.relative_to(RUNS)}"
    condition = BY_ID[cid]
    window = ev.load_window(condition.trace, window_name)
    factor = ev.scale_factor("week", window, condition, ev.checks())
    record: dict[str, Any] = {"commit": commit, "condition": cid, "window": window_name,
                              "policy": policy, "requests": len(window),
                              "time_scale_factor": factor}
    try:
        record.update(ev.simulate_unit(window.time_scaled(factor), condition, policy))
    except Exception as error:  # reported, never silently dropped  # noqa: BLE001
        record["error"] = f"{type(error).__name__}: {error}"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(record) + "\n")
    os.replace(tmp, path)
    return f"done {path.relative_to(RUNS)} {record.get('cpu_s', float('nan')):.0f}s"


def summarise(cid: str) -> dict[str, Any]:
    windows = list(ev.checks()["windows"][BY_ID[cid].trace])
    names = policies(cid)
    runs = {(w, p): json.loads(path_for(cid, w, p).read_text()) for w in windows for p in names}
    errors = {f"{w}/{p}": r["error"] for (w, p), r in runs.items() if "error" in r}
    if errors:
        return {"errors": errors, "note": "some runs failed; no interval computed"}
    stored = {(w, p): json.loads(ev.unit_path("week", cid, w, p).read_text())
              for w in windows for p in names if p != CAP}
    keys = ("metrics", "batches_per_stage", "block_counts", "block_latency_sum_s",
            "block_slo_violations")
    identical = all(runs[k][f] == stored[k][f] for k in stored for f in keys)
    week = json.loads((ev.OUT / "week" / f"{cid}.json").read_text())
    loads = {w: week["windows"][w]["realised_load"] for w in windows}
    heavy = [w for w in windows if loads[w] >= 1]
    seeds = names[2:]

    def blocks(policy: str) -> list[tuple[np.ndarray, np.ndarray]]:
        return [(np.array([runs[(w, policy)]["block_latency_sum_s"]]),
                 np.array([runs[(w, policy)]["block_slo_violations"]])) for w in windows]

    def learned() -> list[tuple[np.ndarray, np.ndarray]]:
        return [(np.array([runs[(w, p)]["block_latency_sum_s"] for p in seeds]),
                 np.array([runs[(w, p)]["block_slo_violations"] for p in seeds]))
                for w in windows]

    def base(policy: str) -> list[tuple[np.ndarray, np.ndarray]]:
        return [(np.array(runs[(w, policy)]["block_latency_sum_s"]),
                 np.array(runs[(w, policy)]["block_slo_violations"])) for w in windows]

    counts = [np.array(runs[(w, "rule")]["block_counts"], dtype=np.float64) for w in windows]

    def interval(lrn: list, bas: list) -> dict[str, Any]:  # noqa: ANN401
        out = stratified_paired_block_bootstrap(lrn, bas, counts, verdicts=False)
        return {k: v.to_dict() for k, v in out.items()}

    def pooled_mean(policy: str, subset: list[str]) -> float:
        n = sum(runs[(w, policy)]["requests"] for w in subset)
        return sum(sum(runs[(w, policy)]["block_latency_sum_s"]) for w in subset) / n

    def mean_batch(policy: str, subset: list[str]) -> float:
        n = sum(runs[(w, policy)]["requests"] for w in subset)
        return n / sum(runs[(w, policy)]["batches_per_stage"][0] for w in subset)

    cap_mean = pooled_mean(CAP, windows)
    rule_mean = pooled_mean("rule", windows)
    return {
        "frozen_rule": json.loads((ROOT / f"results/baselines/{cid}.json").read_text())
        ["strongest"]["config"],
        "cap_rule": {"family": "greedy", "cap": MAX_BATCH},
        "reruns_identical_to_stored_runs": identical,
        "windows": len(windows),
        "windows_at_load_1_or_more": heavy,
        "pooled_mean_latency_s": {p: pooled_mean(p, windows) for p in names},
        "cap_over_frozen_rule": cap_mean / rule_mean,
        "per_seed_over_frozen_rule": [pooled_mean(p, windows) / rule_mean for p in seeds],
        "per_seed_over_cap_rule": [pooled_mean(p, windows) / cap_mean for p in seeds],
        "mean_batch_size_at_load_1_or_more": {p: mean_batch(p, heavy) for p in names},
        "mean_batch_size_below_load_1": {
            p: mean_batch(p, [w for w in windows if w not in heavy]) for p in names},
        "rl_vs_frozen_rule": interval(learned(), base("rule")),
        "rl_vs_cap_rule": interval(learned(), base(CAP)),
        "cap_rule_vs_frozen_rule": interval(blocks(CAP), base("rule")),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if ev.git("status", "--porcelain", "--", *ev.SIM_CODE, "scripts/replication_posthoc_cap.py"):
        raise SystemExit("simulation code has uncommitted changes; commit it first")
    commit = ev.git("rev-parse", "HEAD")
    chosen, skipped = selected()
    todo = [(cid, w, p, commit) for cid in chosen
            for w in ev.checks()["windows"][BY_ID[cid].trace] for p in policies(cid)
            if not path_for(cid, w, p).exists()]
    print(f"conditions {chosen}; not checked (pipeline) {skipped}; {len(todo)} runs to do",
          flush=True)
    with get_context("spawn").Pool(args.workers, maxtasksperchild=50) as pool:
        for i, message in enumerate(pool.imap_unordered(run_one, todo), 1):
            print(f"[{i}/{len(todo)}] {message}", flush=True)
    record = {
        "purpose": "post-hoc, exploratory, no verdict (replication pre-registration, "
                   "Deviation 2)",
        "selection": "week-scaled conditions whose interval for the best RL lies entirely "
                     "below zero; single-stage only",
        "checked": chosen,
        "not_checked_pipeline": skipped,
        "conditions": {cid: summarise(cid) for cid in chosen},
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(record, indent=2) + "\n")
    print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
