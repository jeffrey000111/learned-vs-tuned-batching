"""Freeze manifest for the replication (docs/preregistration_replication.md).

Lists, for each of the 16 conditions, everything the replication will reuse
unchanged: the strongest rule's per-stage configuration (chosen on the 2023
dev split), the best RL algorithm (chosen on the 2023 dev split), and the
SHA-256 of every trained checkpoint (2 algorithms x 5 seeds). Each
checkpoint and each rule is re-simulated on the 2023 test split and must
reproduce the recorded test mean latency exactly; this reads no new data.

Writes results/replication/freeze_manifest.json. Stops with an error if any
file is missing or does not reproduce its recorded result.

Usage:
    python scripts/replication_freeze.py [--workers 6]
"""

from __future__ import annotations

import argparse
import hashlib
import json
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import numpy as np

from adaptive_batching.experiment import BY_ID, PRIMARY, SECONDARY, load_splits, run
from adaptive_batching.rl_env import LearnedPolicy
from adaptive_batching.training import ALGORITHMS, SEEDS, load_model
from adaptive_batching.tuning import build_policies

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results/replication/freeze_manifest.json"


def read(path: str) -> Any:  # noqa: ANN401
    return json.loads((ROOT / path).read_text())


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(condition_id: str) -> dict[str, Any]:
    condition = BY_ID[condition_id]
    scenario = condition.scenario
    test = load_splits(condition)["test"]
    recorded = read(f"results/test/{condition_id}.json")
    config = read(f"results/baselines/{condition_id}.json")["strongest"]["config"]
    rule_mean = float(np.mean(run(test, scenario, build_policies(config, scenario)).latency_s))
    entry: dict[str, Any] = {
        "strongest_rule_config": config,
        "rule_reproduces_recorded_test":
            rule_mean == recorded["strongest_baseline"]["metrics"]["mean_latency_s"],
        "best_rl_algorithm": read(f"results/selection/{condition_id}.json")["best_rl_algorithm"],
        "checkpoints": {},
    }
    for algorithm in ALGORITHMS:
        for index, seed in enumerate(SEEDS):
            rel = f"artifacts/models/{condition_id}/{algorithm}_seed{seed}.zip"
            path = ROOT / rel
            if not path.exists():
                raise SystemExit(f"missing checkpoint {rel}")
            model = load_model(algorithm, path)
            mean = float(np.mean(run(test, scenario, LearnedPolicy(model, scenario)).latency_s))
            target = recorded["algorithms"][algorithm]["metrics_by_seed"][index]["mean_latency_s"]
            entry["checkpoints"][f"{algorithm}_seed{seed}"] = {
                "path": rel, "sha256": sha256(path), "bytes": path.stat().st_size,
                "reproduces_recorded_test": mean == target,
            }
    return {condition_id: entry}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    ids = [c.id for c in PRIMARY + SECONDARY]
    conditions: dict[str, Any] = {}
    with get_context("spawn").Pool(args.workers) as pool:
        for item in pool.imap_unordered(check, ids):
            conditions.update(item)
            print(f"checked {next(iter(item))}", flush=True)
    conditions = {cid: conditions[cid] for cid in ids}
    ok = all(e["rule_reproduces_recorded_test"] for e in conditions.values()) and all(
        c["reproduces_recorded_test"] for e in conditions.values()
        for c in e["checkpoints"].values())
    record = {
        "purpose": "everything the replication reuses unchanged",
        "hyperparameters": read("results/rl/hyperparameters.json"),
        "all_reproduce_recorded_test": ok,
        "conditions": conditions,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(record, indent=2) + "\n")
    print(f"wrote {OUT.relative_to(ROOT)}; all reproduce recorded test: {ok}")
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
