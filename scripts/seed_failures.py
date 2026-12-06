"""Why some seeds fail: post-hoc analysis (pre-registration, Deviation 5).

Exploratory; it changes no registered result and writes only under
results/posthoc/seed_failures/ (and checkpoints under artifacts/, which is
not tracked). A seed *failed* if its test mean latency is more than twice
the strongest rule's (Deviation 3). The conditions analysed are the ones with
at least one failed seed of the best RL algorithm
(results/posthoc/per_seed/).

Stages (run in this order; ``all`` runs them all):

retrain      Re-train every seed of the best RL algorithm in those
             conditions with the registered settings, logging episode
             returns and the actions taken during training, and keeping
             every 30,000-step checkpoint. The run is only used if its dev
             curve and selected metrics are identical to the recorded run
             (training is deterministic on CPU with one thread).
checkpoints  Simulate dev with every kept checkpoint (actions per stage over
             training) and test with the re-trained selected checkpoint,
             which must reproduce the recorded test mean latency.
behaviour    For the strongest rule and each seed's selected checkpoint
             (artifacts/models/, the frozen policies): actions, batch sizes
             and queues per stage on dev and test.
summarise    Pre-deployment detectability, "train k seeds and keep the best
             on dev" for k = 1..5 (from recorded results only, all 16
             conditions), figures and summary.json for REPORT.md.

Usage:
    python scripts/seed_failures.py --stage all [--workers 6]
"""

from __future__ import annotations

import argparse
import itertools
import json
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import numpy as np

from adaptive_batching.engine import Dispatch, SimulationResult, StageView, Wait
from adaptive_batching.experiment import BY_ID, PRIMARY, SECONDARY, Condition, load_splits, run
from adaptive_batching.rl_env import NUM_ACTIONS, WAIT_ACTION, observe, to_decision
from adaptive_batching.scenarios import MAX_BATCH
from adaptive_batching.training import SEEDS, RunSpec, load_model, train_run
from adaptive_batching.tuning import build_policies

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results/posthoc/seed_failures"
CKPT = ROOT / "artifacts/seed_failures"
ACTION_WINDOW = 10_000  # training decisions per bin of the action log
QUEUE_GRID = 600  # points of the queue-length time series kept for figures
ALL = PRIMARY + SECONDARY


def read(path: str | Path) -> Any:  # noqa: ANN401 - parsed JSON
    return json.loads((ROOT / path).read_text())


def write(path: Path, record: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2) + "\n")


def failure_conditions() -> list[str]:
    out = []
    for c in ALL:
        record = read(f"results/posthoc/per_seed/{c.id}.json")
        if record["algorithms"][record["best_rl_algorithm"]]["failed_seeds"] > 0:
            out.append(c.id)
    return out


def best_algorithm(condition_id: str) -> str:
    return read(f"results/selection/{condition_id}.json")["best_rl_algorithm"]


def failed_flags(condition_id: str) -> list[bool]:
    record = read(f"results/posthoc/per_seed/{condition_id}.json")
    info = record["algorithms"][record["best_rl_algorithm"]]
    limit = record["failure_ratio"] * record["strongest_baseline"]["mean_latency_s"]
    return [s > limit for s in info["mean_latency_s_by_seed"]]


# ---------------------------------------------------------------- retrain


def make_logger(num_stages: int, checkpoint_dir: Path, every: int) -> Any:  # noqa: ANN401
    from stable_baselines3.common.callbacks import BaseCallback

    class TrainingLog(BaseCallback):
        """Logs episodes and actions and keeps checkpoints; draws no random numbers."""

        def __init__(self) -> None:
            super().__init__()
            self.episodes: list[list[float]] = []
            self.actions: list[list[list[int]]] = []

        def _on_step(self) -> bool:
            # At this point model._last_obs is still the observation the action was taken on.
            obs = self.model._last_obs[0]
            stage = int(np.argmax(obs[:num_stages]))
            window = (self.num_timesteps - 1) // ACTION_WINDOW
            while len(self.actions) <= window:
                self.actions.append([[0] * NUM_ACTIONS for _ in range(num_stages)])
            self.actions[window][stage][int(self.locals["actions"][0])] += 1
            for info in self.locals["infos"]:
                if "episode" in info:
                    self.episodes.append(
                        [self.num_timesteps, float(info["episode"]["r"]), int(info["episode"]["l"])]
                    )
            if self.num_timesteps % every == 0:
                self.model.save(str(checkpoint_dir / f"step{self.num_timesteps:06d}.zip"))
            return True

    return TrainingLog()


def retrain_job(task: tuple[str, str, int]) -> str:
    condition_id, algorithm, seed = task
    original = read(f"results/rl/runs/{condition_id}/{algorithm}_seed{seed}.json")
    chosen = read("results/rl/hyperparameters.json")[algorithm]
    workdir = CKPT / condition_id / f"{algorithm}_seed{seed}"
    workdir.mkdir(parents=True, exist_ok=True)
    spec = RunSpec(
        condition_id=condition_id,
        algorithm=algorithm,
        seed=seed,
        hyperparameters=chosen["hyperparameters"],
        out_path=str(workdir / "record.json"),
        model_path=str(workdir / "selected.zip"),
        total_steps=chosen["total_steps"],
    )
    num_stages = len(BY_ID[condition_id].scenario.stages)
    logger = make_logger(num_stages, workdir, spec.checkpoint_every)
    # Compare as stored on disk (the in-memory record holds tuples where JSON has lists).
    record = json.loads(json.dumps(train_run(spec, extra_callback=logger)))
    log = {
        "condition": condition_id,
        "algorithm": algorithm,
        "seed": seed,
        "exploratory": True,
        "reproduces_recorded_run": {
            "dev_curve_identical": record["curve"] == original["curve"],
            "selected_checkpoint_identical":
                record["selected_checkpoint_steps"] == original["selected_checkpoint_steps"],
            "selected_train_and_dev_metrics_identical":
                record["selected_metrics"] == original["selected_metrics"],
        },
        "dev_curve": record["curve"],
        "selected_checkpoint_steps": record["selected_checkpoint_steps"],
        "episodes": {"columns": ["steps_at_end", "return", "decisions"],
                     "rows": logger.episodes},
        "training_actions": {
            "window_decisions": ACTION_WINDOW,
            "layout": "window x deciding stage x action (0 = wait, 1..6 = dispatch <= 1..32)",
            "counts": logger.actions,
        },
    }
    write(OUT / "training" / condition_id / f"{algorithm}_seed{seed}.json", log)
    ok = all(log["reproduces_recorded_run"].values())
    return f"{condition_id} {algorithm} seed {seed}: reproduces recorded run: {ok}"


# ------------------------------------------------------------ simulation


class Recorder:
    """Wraps a learned model or a rule and logs every decision it makes."""

    def __init__(self, condition: Condition, model: Any = None, rule: Any = None) -> None:  # noqa: ANN401
        self.scenario = condition.scenario
        self.model, self.rule = model, rule
        self.log: list[tuple[int, int, int, bool]] = []  # stage, action, size sent, forced

    def decide(self, view: StageView) -> Dispatch | Wait:
        if self.model is not None:
            obs = observe(view, self.scenario)
            action = int(self.model.predict(obs, deterministic=True)[0])
            decision = to_decision(action, view, self.scenario)
        else:
            decision = self.rule[view.stage].decide(view)
            action = WAIT_ACTION if isinstance(decision, Wait) else -1
        sent = decision.size if isinstance(decision, Dispatch) else 0
        forced = action == WAIT_ACTION and sent > 0
        self.log.append((view.stage, action, sent, forced))
        return decision


def queue_series(result: SimulationResult, stage: int, grid: np.ndarray) -> np.ndarray:
    enq = np.sort(result.enqueue_s[stage][~np.isnan(result.enqueue_s[stage])])
    start = np.sort(result.start_s[stage][~np.isnan(result.start_s[stage])])
    return np.searchsorted(enq, grid, side="right") - np.searchsorted(start, grid, side="right")


def max_queue(result: SimulationResult, stage: int) -> int:
    enq = result.enqueue_s[stage][~np.isnan(result.enqueue_s[stage])]
    start = result.start_s[stage][~np.isnan(result.start_s[stage])]
    times = np.concatenate([enq, start])
    delta = np.concatenate([np.ones(len(enq)), -np.ones(len(start))])
    order = np.lexsort((delta, times))  # at equal times, starts (-1) first
    return int(np.cumsum(delta[order]).max())


def behaviour_of(
    condition: Condition, result: SimulationResult, recorder: Recorder, keep_series: bool
) -> dict[str, Any]:
    stages = len(condition.scenario.stages)
    log = np.array(recorder.log, dtype=np.int64).reshape(-1, 4)
    duration = float(result.end_s - np.nanmin(result.arrival_s))
    per_stage = []
    for s in range(stages):
        rows = log[log[:, 0] == s]
        sizes = rows[rows[:, 2] > 0, 2]
        queue_delay = result.start_s[s] - result.enqueue_s[s]
        service = result.finish_s[s] - result.start_s[s]
        per_stage.append({
            "decisions": int(len(rows)),
            "wait_share": float(np.mean(rows[:, 2] == 0)) if len(rows) else 0.0,
            "forced_dispatches": int(rows[:, 3].sum()),
            "batches": int(len(sizes)),
            "mean_batch_size": float(sizes.mean()) if len(sizes) else 0.0,
            "batch_size_counts": {str(b): int((sizes == b).sum()) for b in range(1, MAX_BATCH + 1)
                                  if (sizes == b).any()},
            "action_counts": {str(a): int((rows[:, 1] == a).sum()) for a in range(NUM_ACTIONS)}
            if recorder.model is not None else None,
            "mean_queue_delay_s": float(np.nanmean(queue_delay)),
            "mean_service_s": float(np.nanmean(service)),
            "time_avg_queue_len": float(np.nansum(queue_delay) / duration),
            "max_queue_len": max_queue(result, s),
        })
    record = {
        "mean_latency_s": float(np.nanmean(result.latency_s)),
        "completed": int(np.sum(~np.isnan(result.latency_s))),
        "duration_s": duration,
        "per_stage": per_stage,
    }
    if keep_series:
        grid = np.linspace(0.0, result.end_s, QUEUE_GRID)
        record["queue_series"] = {
            "time_s": grid.tolist(),
            "queue_len_by_stage": [queue_series(result, s, grid).tolist() for s in range(stages)],
        }
    return record


def simulate_recorded(
    condition: Condition, split: str, model: Any = None, keep_series: bool = False  # noqa: ANN401
) -> dict[str, Any]:
    scenario = condition.scenario
    trace = load_splits(condition)[split]
    if model is None:
        config = read(f"results/baselines/{condition.id}.json")["strongest"]["config"]
        rule = build_policies(config, scenario)
        recorder = Recorder(condition, rule=rule)
    else:
        recorder = Recorder(condition, model=model)
    result = run(trace, scenario, recorder)
    return behaviour_of(condition, result, recorder, keep_series)


# ----------------------------------------------------------- checkpoints


def checkpoint_job(task: tuple[str, str, int]) -> tuple[str, str, int, dict[str, Any]]:
    condition_id, algorithm, seed = task
    condition = BY_ID[condition_id]
    workdir = CKPT / condition_id / f"{algorithm}_seed{seed}"
    log = read(OUT / "training" / condition_id / f"{algorithm}_seed{seed}.json")
    recorded_dev = {p["steps"]: p["dev_mean_latency_s"] for p in log["dev_curve"]}
    points = []
    for path in sorted(workdir.glob("step*.zip")):
        steps = int(path.stem[4:])
        info = simulate_recorded(condition, "dev", load_model(algorithm, path))
        points.append({
            "steps": steps,
            "dev_mean_latency_s": info["mean_latency_s"],
            "matches_recorded_dev_curve": info["mean_latency_s"] == recorded_dev.get(steps),
            "wait_share_by_stage": [s["wait_share"] for s in info["per_stage"]],
            "mean_batch_size_by_stage": [s["mean_batch_size"] for s in info["per_stage"]],
            "mean_queue_delay_s_by_stage": [s["mean_queue_delay_s"] for s in info["per_stage"]],
        })
    test = load_splits(condition)["test"]
    retrained = load_model(algorithm, workdir / "selected.zip")
    from adaptive_batching.rl_env import LearnedPolicy

    test_mean = float(np.nanmean(run(test, condition.scenario,
                                     LearnedPolicy(retrained, condition.scenario)).latency_s))
    recorded = read(f"results/posthoc/per_seed/{condition_id}.json")
    recorded_test = recorded["algorithms"][algorithm]["mean_latency_s_by_seed"][SEEDS.index(seed)]
    return condition_id, algorithm, seed, {
        "checkpoints": points,
        "retrained_selected_test_mean_latency_s": test_mean,
        "recorded_test_mean_latency_s": recorded_test,
        "test_identical": test_mean == recorded_test,
    }


# ------------------------------------------------------------- behaviour


def behaviour_job(task: tuple[str, str, int | None]) -> tuple[str, str, int | None, dict]:
    condition_id, algorithm, seed = task
    condition = BY_ID[condition_id]
    model = None
    if seed is not None:
        model = load_model(algorithm, ROOT / f"artifacts/models/{condition_id}/"
                                            f"{algorithm}_seed{seed}.zip")
    out = {split: simulate_recorded(condition, split, model, keep_series=(split == "test"))
           for split in ("dev", "test")}
    return condition_id, algorithm, seed, out


# ------------------------------------------------------------- summarise


def best_of_k() -> dict[str, Any]:
    """Train k seeds, keep the one with the lowest dev mean latency (recorded results only)."""
    out = {}
    for c in ALL:
        algorithm = best_algorithm(c.id)
        selection = read(f"results/selection/{c.id}.json")
        seeds = read(f"results/posthoc/per_seed/{c.id}.json")
        dev = selection["algorithms"][algorithm]["dev_mean_latency_s_by_seed"]
        test = seeds["algorithms"][algorithm]["mean_latency_s_by_seed"]
        rule = seeds["strongest_baseline"]["mean_latency_s"]
        ratio = [t / rule for t in test]
        failed = [r > seeds["failure_ratio"] for r in ratio]
        run_seconds = [read(f"results/rl/runs/{c.id}/{algorithm}_seed{s}.json")["train_seconds"]
                       for s in SEEDS]
        by_k = []
        for k in range(1, len(SEEDS) + 1):
            picks = [min(subset, key=lambda i: (dev[i], i))
                     for subset in itertools.combinations(range(len(SEEDS)), k)]
            chosen = [ratio[i] for i in picks]
            by_k.append({
                "k": k,
                "subsets": len(picks),
                "expected_test_ratio": float(np.mean(chosen)),
                "worst_test_ratio": float(np.max(chosen)),
                "share_of_subsets_picking_a_failed_seed": float(np.mean([failed[i]
                                                                         for i in picks])),
                "training_seconds": float(k * np.mean(run_seconds)),
            })
        out[c.id] = {
            "algorithm": algorithm,
            "test_ratio_by_seed": ratio,
            "dev_mean_latency_s_by_seed": dev,
            "failed_by_seed": failed,
            "mean_training_seconds_per_run": float(np.mean(run_seconds)),
            "rule_search_seconds": read(f"results/baselines/{c.id}.json")["search_seconds"],
            "by_k": by_k,
        }
    return out


def separation(seeds: list[dict[str, Any]], key: str, higher_is_worse: bool) -> dict[str, Any]:
    """Are all failed seeds worse on ``key`` than every normal seed of the condition?"""
    bad = [s[key] for s in seeds if s["failed_on_test"]]
    good = [s[key] for s in seeds if not s["failed_on_test"]]
    if higher_is_worse:
        ok, failed_best, normal_worst = min(bad) > max(good), min(bad), max(good)
    else:  # rewards are negative; higher is better
        ok, failed_best, normal_worst = max(bad) < min(good), max(bad), min(good)
    return {"failed_all_worse_than_every_normal_seed": bool(ok),
            "failed_best": failed_best, "normal_worst": normal_worst}


def detectability(conditions: list[str]) -> dict[str, Any]:
    """Could the failed seeds have been told apart before test?"""
    out = {}
    for cid in conditions:
        algorithm = best_algorithm(cid)
        selection = read(f"results/selection/{cid}.json")
        rule_dev = selection["strongest_baseline_mean_latency_s"]["dev"]
        failed = failed_flags(cid)
        seeds = []
        for i, seed in enumerate(SEEDS):
            run_record = read(f"results/rl/runs/{cid}/{algorithm}_seed{seed}.json")
            log = read(OUT / "training" / cid / f"{algorithm}_seed{seed}.json")
            episodes = np.array(log["episodes"]["rows"], dtype=float).reshape(-1, 3)
            total = run_record["total_steps"]
            late = episodes[episodes[:, 0] > total - 30_000]
            per_decision = late[:, 1].sum() / late[:, 2].sum() if len(late) else float("nan")
            seeds.append({
                "seed": seed,
                "failed_on_test": failed[i],
                "dev_ratio": selection["algorithms"][algorithm]["dev_mean_latency_s_by_seed"][i]
                / rule_dev,
                "train_ratio": run_record["selected_metrics"]["train"]["mean_latency_s"]
                / selection["strongest_baseline_mean_latency_s"]["train"],
                "late_training_reward_per_decision": float(per_decision),
                "late_training_episodes": int(len(late)),
            })

        dev_flag = [s["dev_ratio"] > 2.0 for s in seeds]
        out[cid] = {
            "algorithm": algorithm,
            "seeds": seeds,
            "dev_ratio": separation(seeds, "dev_ratio", True),
            "train_ratio": separation(seeds, "train_ratio", True),
            "late_training_reward_per_decision": separation(
                seeds, "late_training_reward_per_decision", False),
            "dev_screen_2x": {
                "flagged": int(sum(dev_flag)),
                "flagged_and_failed": int(sum(f and d for f, d in zip(failed, dev_flag,
                                                                       strict=True))),
                "failed": int(sum(failed)),
            },
        }
    return out


def first_bad_checkpoint(points: list[dict[str, Any]], rule_dev: float) -> int | None:
    for p in points:
        if p["dev_mean_latency_s"] > 2.0 * rule_dev:
            return p["steps"]
    return None


def summarise(conditions: list[str]) -> dict[str, Any]:
    checkpoints = {cid: read(OUT / "checkpoints" / f"{cid}.json") for cid in conditions}
    behaviour = {cid: read(OUT / "behaviour" / f"{cid}.json") for cid in conditions}
    training = {
        cid: {seed: read(OUT / "training" / cid / f"{best_algorithm(cid)}_seed{seed}.json")
              for seed in SEEDS}
        for cid in conditions
    }
    verification = {
        "retrained_runs": sum(len(v) for v in training.values()),
        "dev_curve_identical": all(t["reproduces_recorded_run"]["dev_curve_identical"]
                                   for v in training.values() for t in v.values()),
        "selected_metrics_identical": all(
            t["reproduces_recorded_run"]["selected_train_and_dev_metrics_identical"]
            for v in training.values() for t in v.values()),
        "test_identical": all(s["test_identical"] for v in checkpoints.values()
                              for s in v["seeds"].values()),
        "checkpoint_dev_matches_curve": all(
            p["matches_recorded_dev_curve"] for v in checkpoints.values()
            for s in v["seeds"].values() for p in s["checkpoints"]),
        "frozen_policies_reproduce_test": all(
            b["seeds"][str(seed)]["test"]["mean_latency_s"]
            == read(f"results/posthoc/per_seed/{cid}.json")["algorithms"][best_algorithm(cid)][
                "mean_latency_s_by_seed"][i]
            for cid, b in behaviour.items() for i, seed in enumerate(SEEDS)),
    }
    per_condition = {}
    for cid in conditions:
        rule_dev = read(f"results/selection/{cid}.json")["strongest_baseline_mean_latency_s"]["dev"]
        failed = failed_flags(cid)
        rows = []
        for i, seed in enumerate(SEEDS):
            b = behaviour[cid]["seeds"][str(seed)]
            pts = checkpoints[cid]["seeds"][str(seed)]["checkpoints"]
            rows.append({
                "seed": seed,
                "failed": failed[i],
                "selected_checkpoint_steps": training[cid][seed]["selected_checkpoint_steps"],
                "first_checkpoint_above_2x_rule_on_dev": first_bad_checkpoint(pts, rule_dev),
                "checkpoints_above_2x_rule_on_dev": sum(
                    p["dev_mean_latency_s"] > 2.0 * rule_dev for p in pts),
                "test": {k: b["test"][k] for k in ("mean_latency_s", "completed")}
                | {"per_stage": b["test"]["per_stage"]},
                "dev": {"mean_latency_s": b["dev"]["mean_latency_s"],
                        "per_stage": b["dev"]["per_stage"]},
            })
        rule = behaviour[cid]["rule"]
        per_condition[cid] = {
            "algorithm": best_algorithm(cid),
            "rule": {"test": {"mean_latency_s": rule["test"]["mean_latency_s"],
                              "per_stage": rule["test"]["per_stage"]},
                     "dev": {"mean_latency_s": rule["dev"]["mean_latency_s"],
                             "per_stage": rule["dev"]["per_stage"]}},
            "seeds": rows,
        }
    return {
        "exploratory": True,
        "failure_definition": "test mean latency above 2x the strongest rule's (Deviation 3)",
        "conditions": conditions,
        "verification": verification,
        "per_condition": per_condition,
        "detectability": detectability(conditions),
        "best_of_k": best_of_k(),
    }


# ------------------------------------------------------------------ main


def parallel(job: Any, tasks: list, workers: int) -> list:  # noqa: ANN401
    with get_context("spawn").Pool(workers) as pool:
        out = []
        for done, item in enumerate(pool.imap_unordered(job, tasks), start=1):
            out.append(item)
            print(f"[{done}/{len(tasks)}] {item if isinstance(item, str) else item[:3]}",
                  flush=True)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--stage", required=True,
                        choices=["retrain", "checkpoints", "behaviour", "summarise", "figures",
                                 "all"])
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    conditions = failure_conditions()
    tasks = [(cid, best_algorithm(cid), seed) for cid in conditions for seed in SEEDS]
    stages = (["retrain", "checkpoints", "behaviour", "summarise", "figures"]
              if args.stage == "all" else [args.stage])

    if "retrain" in stages:
        todo = [t for t in tasks
                if not (OUT / "training" / t[0] / f"{t[1]}_seed{t[2]}.json").exists()]
        parallel(retrain_job, todo, args.workers)
    if "checkpoints" in stages:
        by_condition: dict[str, dict[str, Any]] = {}
        for cid, algorithm, seed, info in parallel(checkpoint_job, tasks, args.workers):
            by_condition.setdefault(cid, {"condition": cid, "algorithm": algorithm,
                                          "exploratory": True, "seeds": {}})
            by_condition[cid]["seeds"][str(seed)] = info
        for cid, record in by_condition.items():
            record["seeds"] = dict(sorted(record["seeds"].items()))
            write(OUT / "checkpoints" / f"{cid}.json", record)
    if "behaviour" in stages:
        jobs = tasks + [(cid, best_algorithm(cid), None) for cid in conditions]
        by_condition = {}
        for cid, algorithm, seed, info in parallel(behaviour_job, jobs, args.workers):
            entry = by_condition.setdefault(cid, {"condition": cid, "algorithm": algorithm,
                                                  "exploratory": True, "seeds": {}})
            if seed is None:
                entry["rule"] = info
            else:
                entry["seeds"][str(seed)] = info
        for cid, record in by_condition.items():
            record["seeds"] = dict(sorted(record["seeds"].items()))
            write(OUT / "behaviour" / f"{cid}.json", record)
    if "summarise" in stages:
        write(OUT / "summary.json", summarise(conditions))
    if "figures" in stages:
        from plot_seed_failures import main as plot

        plot()


if __name__ == "__main__":
    main()
