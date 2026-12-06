"""Planning numbers for the replication (docs/preregistration_replication.md).

Reads no 2024 data beyond the first and last 64 KB of each 2024 file (the
samples passed on the command line), and simulates nothing on 2024 data.
It writes results/replication/plan.json with three things:

1. Scale of the 2024 files: rows per byte from the samples, file size from
   the release metadata, hence an estimated request count and mean requests
   per clock hour.
2. Simulation cost: CPU seconds per request of every frozen policy and every
   strongest rule, measured on its own condition's 2023 test split (one
   thread), and from it an estimate of the total CPU time of the evaluation
   for 60- and 30-minute windows, assuming every window holds the file's
   mean hourly request count.
3. The 2023 reference for the conversation-file spike check: the share of
   requests with ContextTokens in 490-510 and in the two neighbouring bands,
   for both 2023 files.

Usage:
    python scripts/replication_plan.py --samples <dir with conv_head.csv,
        conv_tail.csv, code_head.csv, code_tail.csv> [--workers 4]
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import numpy as np

from adaptive_batching.experiment import BY_ID, DATA_DIR, PRIMARY, SECONDARY, load_splits, run
from adaptive_batching.rl_env import LearnedPolicy
from adaptive_batching.traces import load_trace
from adaptive_batching.training import ALGORITHMS, SEEDS, load_model
from adaptive_batching.tuning import build_policies

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results/replication/plan.json"
# From the GitHub release "dataset-llm-2024" of Azure/AzurePublicDataset (asset sizes).
FILE_BYTES = {"conv": 1_135_195_393, "code": 691_989_454}
DAYS = 7
WINDOWS_PER_FILE = 2 * DAYS  # one peak and one trough window per UTC day
CPU_HOURS_LIMIT = 48.0
SPIKE_BAND = (490, 510)
NEIGHBOUR_BANDS = {"below": (469, 489), "above": (511, 531)}


def sample_scale(samples: Path, trace: str) -> dict[str, Any]:
    """Bytes per row and first/last timestamp from the 64 KB head and tail samples."""
    out: dict[str, Any] = {"file_bytes": FILE_BYTES[trace]}
    per_row = []
    for part in ("head", "tail"):
        lines = (samples / f"{trace}_{part}.csv").read_bytes().split(b"\n")
        # Drop the header and the partial rows cut by the byte range.
        rows = lines[1:-1] if part == "head" else lines[1:]
        rows = [r for r in rows if r.count(b",") == 2]
        per_row.append(sum(len(r) + 1 for r in rows) / len(rows))
        stamps = [r.split(b",")[0].decode() for r in rows]
        out[f"{part}_rows"] = len(rows)
        out["first_timestamp" if part == "head" else "last_timestamp"] = (
            stamps[0] if part == "head" else stamps[-1])
        span = (datetime.fromisoformat(stamps[-1]) - datetime.fromisoformat(stamps[0]))
        out[f"{part}_span_s"] = span.total_seconds()
    out["bytes_per_row"] = float(np.mean(per_row))
    out["estimated_requests"] = int(FILE_BYTES[trace] / out["bytes_per_row"])
    out["mean_requests_per_hour"] = out["estimated_requests"] / (DAYS * 24)
    return out


def timing(condition_id: str) -> dict[str, Any]:
    import torch

    torch.set_num_threads(1)
    condition = BY_ID[condition_id]
    scenario = condition.scenario
    test = load_splits(condition)["test"]
    config = json.loads((ROOT / f"results/baselines/{condition_id}.json").read_text())
    policies: dict[str, Any] = {
        "rule": lambda: build_policies(config["strongest"]["config"], scenario)}
    for algorithm in ALGORITHMS:
        for seed in SEEDS:
            path = ROOT / f"artifacts/models/{condition_id}/{algorithm}_seed{seed}.zip"
            model = load_model(algorithm, path)
            policies[f"{algorithm}_seed{seed}"] = (
                lambda m=model: LearnedPolicy(m, scenario))
    seconds = {}
    for name, make in policies.items():
        policy = make()
        start = time.process_time()
        run(test, scenario, policy)
        seconds[name] = (time.process_time() - start) / len(test)
    return {condition_id: {"test_requests": len(test), "cpu_s_per_request": seconds}}


def band_share(tokens: np.ndarray, band: tuple[int, int]) -> float:
    return float(np.mean((tokens >= band[0]) & (tokens <= band[1])))


def spike_reference() -> dict[str, Any]:
    out = {}
    for trace in ("conv", "code"):
        tokens = load_trace(DATA_DIR / f"AzureLLMInferenceTrace_{trace}.csv").context_tokens
        out[trace] = {
            "requests": len(tokens),
            "share_490_510": band_share(tokens, SPIKE_BAND),
            **{f"share_{lo}_{hi}": band_share(tokens, (lo, hi))
               for lo, hi in NEIGHBOUR_BANDS.values()},
        }
    return out


def estimate(scale: dict[str, Any], cost: dict[str, Any], minutes: int) -> dict[str, Any]:
    requests = {t: WINDOWS_PER_FILE * s["mean_requests_per_hour"] * minutes / 60
                for t, s in scale.items()}
    per_trace = {"conv": 0.0, "code": 0.0}
    for cid, info in cost.items():
        per_trace[BY_ID[cid].trace] += sum(info["cpu_s_per_request"].values()) * requests[
            BY_ID[cid].trace]
    hours = sum(per_trace.values()) / 3600
    return {
        "window_minutes": minutes,
        "requests_per_file": requests,
        "simulations": sum(len(i["cpu_s_per_request"]) for i in cost.values()) * WINDOWS_PER_FILE,
        "cpu_hours_by_trace": {t: v / 3600 for t, v in per_trace.items()},
        "cpu_hours_confirmatory": hours,
        "cpu_hours_with_exploratory": 2 * hours,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--samples", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    scale = {t: sample_scale(args.samples, t) for t in ("conv", "code")}
    ids = [c.id for c in PRIMARY + SECONDARY]
    cost: dict[str, Any] = {}
    with get_context("spawn").Pool(args.workers) as pool:
        for item in pool.imap_unordered(timing, ids):
            cost.update(item)
            print(f"timed {next(iter(item))}", flush=True)
    cost = {cid: cost[cid] for cid in ids}
    record = {
        "purpose": "planning numbers for the replication; no 2024 data simulated",
        "scale_2024": scale,
        "cpu_s_per_request_2023_test": cost,
        "estimate_assumption": "every window holds its file's mean hourly request count, "
                               "scaled to the window length; per-request cost as on the "
                               "condition's 2023 test split; one thread",
        "cpu_hours_limit": CPU_HOURS_LIMIT,
        "estimates": [estimate(scale, cost, m) for m in (60, 30)],
        "spike_reference_2023": spike_reference(),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(record, indent=2) + "\n")
    for e in record["estimates"]:
        print(e["window_minutes"], "min:", round(e["cpu_hours_confirmatory"], 1), "CPU-h,",
              round(e["cpu_hours_with_exploratory"], 1), "with exploratory")
    print(json.dumps(record["spike_reference_2023"], indent=1))


if __name__ == "__main__":
    main()
