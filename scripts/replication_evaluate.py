"""Evaluate the frozen 2023 policies and rules on the 2024 windows.

Sections 5, 7 and 8 of docs/preregistration_replication.md. Stages:

- ``windows``: cut the windows listed in results/replication/data_checks.json
  out of the 2024 files once and cache them under artifacts/replication/.
- ``simulate``: simulate every frozen policy and every strongest rule on
  every window, once per scaling ("window": each window scaled to the
  nominal load by its own rate, confirmatory; "week": one factor per file
  for the whole week, exploratory). Each run is written to its own file
  under artifacts/replication/runs/ as soon as it finishes, with the commit
  it ran from; an existing run file is never overwritten, so an interrupted
  run continues where it stopped. Runs from a commit whose simulation code
  differs from the current one are refused.
- ``aggregate``: per-condition results (per-window metrics, block sums,
  stratified bootstrap and verdicts) to results/replication/evaluation/,
  and a summary to results/replication/evaluation/summary.json.

Usage:
    python scripts/replication_evaluate.py --stage windows
    python scripts/replication_evaluate.py --stage simulate --workers 6
    python scripts/replication_evaluate.py --stage aggregate
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import numpy as np

from adaptive_batching.experiment import BY_ID, PRIMARY, SECONDARY, Condition, run
from adaptive_batching.load import capacity_rps, offered_load, time_scale_for_load
from adaptive_batching.metrics import slo_violation_rate, summarize
from adaptive_batching.rl_env import LearnedPolicy
from adaptive_batching.scenarios import MAX_BATCH
from adaptive_batching.stats import (
    block_ids,
    condition_verdict,
    stratified_paired_block_bootstrap,
)
from adaptive_batching.traces import Trace, read_windows
from adaptive_batching.training import ALGORITHMS, SEEDS, load_model
from adaptive_batching.tuning import build_policies

ROOT = Path(__file__).resolve().parent.parent
CHECKS = ROOT / "results/replication/data_checks.json"
CACHE = ROOT / "artifacts/replication/windows"
RUNS = ROOT / "artifacts/replication/runs"
OUT = ROOT / "results/replication/evaluation"
PREREG = ROOT / "docs/preregistration_replication.md"
SIM_CODE = ["src", "scripts/replication_evaluate.py"]
SCALINGS = ("window", "week")  # confirmatory first
POLICIES = ["rule"] + [f"{a}_seed{s}" for a in ALGORITHMS for s in SEEDS]
NUM_BLOCKS = 20
# Log-spaced latency histogram for pooled percentiles (descriptive only):
# 1 ms to 100,000 s, bins about 0.9% wide.
HIST_EDGES = np.logspace(-3, 5, 2001)


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, check=True, capture_output=True,
                          text=True).stdout.strip()


def checks() -> dict[str, Any]:
    return json.loads(CHECKS.read_text())


def conditions() -> list[Condition]:
    return list(PRIMARY + SECONDARY)


# ------------------------------------------------------------------ windows

def cut_windows() -> None:
    info = checks()
    if info["stop_rules_triggered"]:
        raise SystemExit(f"stop rules triggered: {info['stop_rules_triggered']}")
    for trace, windows in info["windows"].items():
        folder = CACHE / trace
        folder.mkdir(parents=True, exist_ok=True)
        spans = {name: (np.datetime64(w["start"]), np.datetime64(w["end"]))
                 for name, w in windows.items()}
        path = ROOT / "data/2024" / info["files"][trace]["file"]
        for name, cut in read_windows(path, spans).items():
            if len(cut) != windows[name]["requests"]:
                raise SystemExit(f"{trace} {name}: request count differs from the data checks")
            np.savez(folder / f"{name}.npz", arrival_s=cut.arrival_s,
                     context_tokens=cut.context_tokens, generated_tokens=cut.generated_tokens,
                     end_s=np.array(cut.end_s))
        print(f"cached {len(windows)} {trace} windows", flush=True)


def load_window(trace: str, name: str) -> Trace:
    data = np.load(CACHE / trace / f"{name}.npz")
    return Trace(name=f"{trace}/{name}", arrival_s=data["arrival_s"],
                 context_tokens=data["context_tokens"],
                 generated_tokens=data["generated_tokens"], start_s=0.0,
                 end_s=float(data["end_s"]))


# ----------------------------------------------------------------- simulate

def scale_factor(scaling: str, window: Trace, condition: Condition, info: dict[str, Any]) -> float:
    stages = condition.scenario.stages
    if scaling == "window":
        return time_scale_for_load(window, condition.load, stages, MAX_BATCH)
    file = info["files"][condition.trace]
    week_rate = file["requests"] / float(np.nextafter(file["duration_s"], np.inf))
    return week_rate / capacity_rps(stages, MAX_BATCH) / condition.load


def make_policy(condition: Condition, name: str) -> Any:  # noqa: ANN401
    scenario = condition.scenario
    if name == "rule":
        config = json.loads((ROOT / f"results/baselines/{condition.id}.json").read_text())
        return build_policies(config["strongest"]["config"], scenario)
    algorithm, seed = name.split("_seed")
    path = ROOT / f"artifacts/models/{condition.id}/{algorithm}_seed{seed}.zip"
    return LearnedPolicy(load_model(algorithm, path), scenario)


def simulate_unit(trace: Trace, condition: Condition, policy_name: str) -> dict[str, Any]:
    """Simulate one policy over one (already scaled) trace; small summary only."""
    scenario = condition.scenario
    start = time.process_time()
    result = run(trace, scenario, make_policy(condition, policy_name))
    cpu_s = time.process_time() - start
    latency = result.latency_s
    if np.isnan(latency).any():
        raise RuntimeError("a request did not complete")
    blocks = block_ids(len(latency), NUM_BLOCKS)

    def sums(values: np.ndarray) -> list[float]:
        return np.bincount(blocks, weights=values, minlength=NUM_BLOCKS).tolist()

    metrics = summarize(result, slo_s=scenario.slo_s).to_dict()
    metrics["tight_slo_violation_rate"] = slo_violation_rate(result, scenario.tight_slo_s)
    batches = [0] * result.num_stages
    for batch in result.batches:
        batches[batch.stage] += 1
    return {
        "metrics": metrics,
        "batches_per_stage": batches,
        "block_counts": np.bincount(blocks, minlength=NUM_BLOCKS).tolist(),
        "block_latency_sum_s": sums(latency),
        "block_slo_violations": sums((latency > scenario.slo_s).astype(np.float64)),
        "block_tight_slo_violations": sums((latency > scenario.tight_slo_s).astype(np.float64)),
        "histogram": np.histogram(np.clip(latency, HIST_EDGES[0], HIST_EDGES[-1]),
                                  bins=HIST_EDGES)[0].tolist(),
        "cpu_s": cpu_s,
    }


def unit_path(scaling: str, cid: str, window: str, policy: str) -> Path:
    return RUNS / scaling / cid / window / f"{policy}.json"


def run_unit(job: tuple[str, str, str, str, str]) -> str:
    import torch

    torch.set_num_threads(1)
    scaling, cid, window_name, policy, commit = job
    path = unit_path(scaling, cid, window_name, policy)
    if path.exists():
        return f"skip {path.relative_to(RUNS)}"
    info = checks()
    condition = BY_ID[cid]
    window = load_window(condition.trace, window_name)
    factor = scale_factor(scaling, window, condition, info)
    scaled = window.time_scaled(factor)
    record: dict[str, Any] = {
        "commit": commit, "scaling": scaling, "condition": cid, "window": window_name,
        "policy": policy, "requests": len(window), "time_scale_factor": factor,
        "realised_load": offered_load(scaled, condition.scenario.stages, MAX_BATCH),
    }
    try:
        record.update(simulate_unit(scaled, condition, policy))
    except Exception as error:  # reported, never silently dropped  # noqa: BLE001
        record["error"] = f"{type(error).__name__}: {error}"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(record) + "\n")
    os.replace(tmp, path)
    return f"done {path.relative_to(RUNS)} {record.get('cpu_s', float('nan')):.0f}s"


def jobs(commit: str) -> list[tuple[str, str, str, str, str]]:
    info = checks()
    plan = json.loads((ROOT / "results/replication/plan.json").read_text())
    cost = plan["cpu_s_per_request_2023_test"]
    out = []
    for scaling in SCALINGS:
        phase = []
        for condition in conditions():
            for window, w in info["windows"][condition.trace].items():
                for policy in POLICIES:
                    estimate = cost[condition.id]["cpu_s_per_request"][policy] * w["requests"]
                    phase.append((estimate, (scaling, condition.id, window, policy, commit)))
        out += [job for _, job in sorted(phase, key=lambda x: -x[0])]  # longest first
    return out


def check_existing_runs(commit: str) -> None:
    """Refuse to mix runs from code that simulates differently."""
    seen = set()
    for path in RUNS.rglob("*.json"):
        seen.add(json.loads(path.read_text())["commit"])
    for old in seen - {commit}:
        diff = subprocess.run(["git", "diff", "--quiet", old, commit, "--", *SIM_CODE], cwd=ROOT)
        if diff.returncode != 0:
            raise SystemExit(f"existing runs come from {old[:8]}, whose simulation code "
                             "differs from the current commit; refusing to mix them")


def simulate_all(workers: int) -> None:
    if "Status: **approved" not in PREREG.read_text():
        raise SystemExit("the replication pre-registration is not approved")
    if checks()["stop_rules_triggered"]:
        raise SystemExit("a stop rule of the data checks is triggered")
    if git("status", "--porcelain", "--", *SIM_CODE):
        raise SystemExit("simulation code has uncommitted changes; commit it first")
    commit = git("rev-parse", "HEAD")
    check_existing_runs(commit)
    todo = [j for j in jobs(commit) if not unit_path(*j[:4]).exists()]
    print(f"{len(todo)} runs to do", flush=True)
    with get_context("spawn").Pool(workers, maxtasksperchild=50) as pool:
        for i, message in enumerate(pool.imap_unordered(run_unit, todo), 1):
            print(f"[{i}/{len(todo)}] {message}", flush=True)


# ---------------------------------------------------------------- aggregate

def percentiles_from(histogram: np.ndarray) -> dict[str, float]:
    cumulative = np.cumsum(histogram) / histogram.sum()
    centres = np.sqrt(HIST_EDGES[:-1] * HIST_EDGES[1:])
    return {f"p{q}_latency_s": float(centres[np.searchsorted(cumulative, q / 100)])
            for q in (50, 95, 99)}


def aggregate_condition(scaling: str, condition: Condition, info: dict[str, Any]) -> dict[str, Any]:
    cid = condition.id
    windows = list(info["windows"][condition.trace])
    selection = json.loads((ROOT / f"results/selection/{cid}.json").read_text())
    recorded = json.loads((ROOT / f"results/test/{cid}.json").read_text())
    runs = {(w, p): json.loads(unit_path(scaling, cid, w, p).read_text())
            for w in windows for p in POLICIES}
    errors = {f"{w}/{p}": r["error"] for (w, p), r in runs.items() if "error" in r}
    record: dict[str, Any] = {
        "condition": cid, "scaling": scaling,
        "role": "confirmatory" if scaling == "window" else "exploratory, no verdict",
        "commits": sorted({r["commit"] for r in runs.values()}),
        "best_rl_algorithm": selection["best_rl_algorithm"],
        "errors": errors,
        "windows": {},
    }
    for w in windows:
        record["windows"][w] = {
            "kind": info["windows"][condition.trace][w]["kind"],
            "requests": runs[(w, "rule")]["requests"],
            "time_scale_factor": runs[(w, "rule")]["time_scale_factor"],
            "realised_load": runs[(w, "rule")]["realised_load"],
            "busiest_minute_load": runs[(w, "rule")]["realised_load"]
            * info["windows"][condition.trace][w]["busiest_minute_over_mean"],
            "policies": {p: {k: runs[(w, p)].get(k) for k in (
                "metrics", "batches_per_stage", "block_counts", "block_latency_sum_s",
                "block_slo_violations", "block_tight_slo_violations", "cpu_s", "error")}
                for p in POLICIES},
        }
    if errors:
        record["note"] = "some runs failed; no interval computed"
        return record

    def pooled(policy: str, subset: list[str]) -> dict[str, Any]:
        n = sum(runs[(w, policy)]["requests"] for w in subset)
        lat = sum(sum(runs[(w, policy)]["block_latency_sum_s"]) for w in subset)
        late = sum(sum(runs[(w, policy)]["block_slo_violations"]) for w in subset)
        tight = sum(sum(runs[(w, policy)]["block_tight_slo_violations"]) for w in subset)
        hist = np.sum([runs[(w, policy)]["histogram"] for w in subset], axis=0)
        stages = len(runs[(subset[0], policy)]["batches_per_stage"])
        batches = [sum(runs[(w, policy)]["batches_per_stage"][s] for w in subset)
                   for s in range(stages)]
        return {"requests": n, "mean_latency_s": lat / n, "slo_violation_rate": late / n,
                "tight_slo_violation_rate": tight / n,
                "mean_batch_size": [n / b if b else 0.0 for b in batches],
                **percentiles_from(hist)}

    def compare(algorithm: str, subset: list[str]) -> dict[str, Any]:
        seeds = [f"{algorithm}_seed{s}" for s in SEEDS]
        learned = [(np.array([runs[(w, p)]["block_latency_sum_s"] for p in seeds]),
                    np.array([runs[(w, p)]["block_slo_violations"] for p in seeds]))
                   for w in subset]
        base = [(np.array(runs[(w, "rule")]["block_latency_sum_s"]),
                 np.array(runs[(w, "rule")]["block_slo_violations"])) for w in subset]
        counts = [np.array(runs[(w, "rule")]["block_counts"], dtype=np.float64) for w in subset]
        for w in subset:
            if any(runs[(w, p)]["block_counts"] != runs[(w, "rule")]["block_counts"]
                   for p in seeds):
                raise SystemExit(f"{cid} {w}: block counts differ between policies")
        intervals = stratified_paired_block_bootstrap(learned, base, counts,
                                                      verdicts=scaling == "window")
        out: dict[str, Any] = {"intervals": {k: v.to_dict() for k, v in intervals.items()}}
        rule_mean = pooled("rule", subset)["mean_latency_s"]
        per_seed = [pooled(p, subset)["mean_latency_s"] for p in seeds]
        out["ratio_to_rule"] = float(np.mean(per_seed)) / rule_mean
        out["per_seed_ratio_to_rule"] = [m / rule_mean for m in per_seed]
        out["failed_seeds"] = int(sum(m > 2 * rule_mean for m in per_seed))
        if scaling == "window":
            out["verdict"] = condition_verdict(
                intervals["mean_latency_relative_difference"].verdict,
                intervals["slo_violation_difference_points"].verdict)
        return out

    peaks = [w for w in windows if info["windows"][condition.trace][w]["kind"] == "peak"]
    troughs = [w for w in windows if w not in peaks]
    record["pooled"] = {p: pooled(p, windows) for p in POLICIES}
    record["comparisons"] = {}
    for algorithm in ALGORITHMS:
        record["comparisons"][algorithm] = {
            "role": "best RL (primary role)" if algorithm == selection["best_rl_algorithm"]
            else "other algorithm (secondary)",
            "all_windows": compare(algorithm, windows),
            "peak_windows": compare(algorithm, peaks),
            "trough_windows": compare(algorithm, troughs),
            "per_window": {w: compare(algorithm, [w]) for w in windows},
        }
    best = recorded["best_rl_algorithm"]
    record["ratio_2023_test"] = recorded["algorithms"][best]["ratio_to_strongest_baseline"]
    return record


def aggregate() -> None:
    info = checks()
    summary: dict[str, Any] = {"conditions": {}}
    for scaling in SCALINGS:
        folder = OUT / scaling
        folder.mkdir(parents=True, exist_ok=True)
        for condition in conditions():
            missing = [(w, p) for w in info["windows"][condition.trace] for p in POLICIES
                       if not unit_path(scaling, condition.id, w, p).exists()]
            if missing:
                print(f"{scaling} {condition.id}: {len(missing)} runs missing; skipped")
                continue
            record = aggregate_condition(scaling, condition, info)
            (folder / f"{condition.id}.json").write_text(json.dumps(record, indent=2) + "\n")
            best = record["best_rl_algorithm"]
            if "comparisons" in record:
                c = record["comparisons"][best]["all_windows"]
                summary["conditions"].setdefault(condition.id, {})[scaling] = {
                    "best_rl_algorithm": best,
                    "ratio_to_rule": c["ratio_to_rule"],
                    "mean_latency": c["intervals"]["mean_latency_relative_difference"],
                    "slo": c["intervals"]["slo_violation_difference_points"],
                    "verdict": c.get("verdict"),
                    "failed_seeds": c["failed_seeds"],
                    "ratio_2023_test": record["ratio_2023_test"],
                }
            print(f"aggregated {scaling} {condition.id}", flush=True)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--stage", choices=["windows", "simulate", "aggregate"], required=True)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if args.stage == "windows":
        cut_windows()
    elif args.stage == "simulate":
        simulate_all(args.workers)
    else:
        aggregate()


if __name__ == "__main__":
    main()
