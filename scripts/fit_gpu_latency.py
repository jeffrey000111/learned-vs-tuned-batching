"""Fit the processing-time model to the GPU measurements (post-hoc, Deviation 6).

For every GPU file under results/real_latency_gpu/ (written by
scripts/measure_gpu_latency.py) and every model in it, the same fits as the
CPU check (scripts/fit_cpu_latency.py), with batch sizes up to 64:

* the two-parameter form ``fixed + per_token * batch * length`` on all points;
* a straight line in batch size per sequence length, on all points and on
  batch sizes <= 8 only, the latter extrapolated to 16, 32 and 64;
* the two-parameter form on batch sizes <= 8 only, extrapolated the same way
  (this mirrors how the simulator extrapolates the published T4 data).

Shape descriptors: time at batch 8 over batch 1 (flat start?) and at batch 64
over batch 32 (2.0 means proportional to the batch at large batches), the
batching gain, and peak memory.

Step check, on the fine sweep (every batch size 1..64): a straight line in
batch size over batch sizes 16..64, its largest relative residual, and the
largest increase between consecutive batch sizes in that range, against the
median increase.

Onset (added after the H100 data had been seen, because on that GPU the range
16..64 at length 128 still contains the end of the flat part): the first
batch size in the fine sweep whose time exceeds ONSET_FACTOR times the mean
time of batch sizes 1..4, also given in tokens per batch. The step check is
marked as describing steps only where the onset lies at or below batch 16.

Writes results/real_latency_gpu/fit.json. Nothing here changes the
simulator's T4 parameters.

Usage:
    python scripts/fit_gpu_latency.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from adaptive_batching.service_time import MEASURED_MAX_BATCH, fit_two_parameter

ROOT = Path(__file__).resolve().parent.parent
DIR = ROOT / "results/real_latency_gpu"
OUT = DIR / "fit.json"
STEP_RANGE = (16, 64)
ONSET_FACTOR = 1.25


def product_fit(points: list[tuple[int, int, float]], subset: list[tuple[int, int, float]]
                ) -> dict[str, Any]:
    fit = fit_two_parameter(subset)
    fitted = {(b, length) for b, length, _ in subset}
    errors = {
        f"{b}x{length}": (fit.fixed_s + fit.per_token_s * b * length) / t - 1
        for b, length, t in points
    }
    inside = [abs(e) for (b, length, _), e in zip(points, errors.values(), strict=True)
              if (b, length) in fitted]
    outside = [abs(e) for (b, length, _), e in zip(points, errors.values(), strict=True)
               if (b, length) not in fitted]
    return {
        "fixed_s": fit.fixed_s, "per_token_s": fit.per_token_s, "n_points": fit.n_points,
        "r_squared": fit.r_squared, "rel_error_by_point": errors,
        "max_abs_rel_error_inside": float(max(inside)),
        "max_abs_rel_error_extrapolated": float(max(outside)) if outside else None,
    }


def line_fit(xs: np.ndarray, ys: np.ndarray, fit_mask: np.ndarray) -> dict[str, Any]:
    slope, intercept = np.polyfit(xs[fit_mask], ys[fit_mask], 1)
    errors = (intercept + slope * xs) / ys - 1
    return {
        "fixed_s": float(intercept), "per_request_s": float(slope),
        "rel_error_by_batch": {str(int(b)): float(e) for b, e in zip(xs, errors, strict=True)},
        "max_abs_rel_error_inside": float(np.max(np.abs(errors[fit_mask]))),
        "max_abs_rel_error_extrapolated":
            float(np.max(np.abs(errors[~fit_mask]))) if (~fit_mask).any() else None,
    }


def step_check(fine: list[dict[str, Any]], length: int) -> dict[str, Any]:
    rows = sorted((m["batch_size"], m["median_s"]) for m in fine if m["seq_len"] == length)
    xs = np.array([b for b, _ in rows if STEP_RANGE[0] <= b <= STEP_RANGE[1]], dtype=float)
    ys = np.array([t for b, t in rows if STEP_RANGE[0] <= b <= STEP_RANGE[1]])
    slope, intercept = np.polyfit(xs, ys, 1)
    residual = ys / (intercept + slope * xs) - 1
    jumps = np.diff(ys)
    worst = int(np.argmax(jumps))
    small = np.mean([t for b, t in rows if b <= 4])
    onset = next((b for b, t in rows if t > ONSET_FACTOR * small), None)
    return {
        "onset_factor": ONSET_FACTOR,
        "onset_batch": onset,
        "onset_tokens_per_batch": onset * length if onset is not None else None,
        "range_after_onset": onset is not None and onset <= STEP_RANGE[0],
        "batch_range": list(STEP_RANGE),
        "line_per_request_s": float(slope),
        "max_abs_rel_residual": float(np.max(np.abs(residual))),
        "largest_jump_s": float(jumps[worst]),
        "largest_jump_at_batch": int(xs[worst + 1]),
        "largest_jump_rel": float(jumps[worst] / ys[worst]),
        "median_increase_s": float(np.median(jumps)),
    }


def analyse(record: dict[str, Any], model: str) -> dict[str, Any]:
    rows = [m for m in record["measurements"] if m["model"] == model]
    points = [(m["batch_size"], m["seq_len"], m["median_s"]) for m in rows]
    small = [p for p in points if p[0] <= MEASURED_MAX_BATCH]
    lengths = sorted({p[1] for p in points})
    per_length = {}
    for length in lengths:
        by_batch = {b: t for b, s_len, t in points if s_len == length}
        xs = np.array(sorted(by_batch), dtype=float)
        ys = np.array([by_batch[int(b)] for b in xs])
        largest = int(xs[-1])
        per_length[str(length)] = {
            "measured_s_by_batch": {str(int(b)): float(t) for b, t in zip(xs, ys, strict=True)},
            "line_all_points": line_fit(xs, ys, np.ones_like(xs, dtype=bool)),
            "line_small_batches": line_fit(xs, ys, xs <= MEASURED_MAX_BATCH),
            "time_ratio_8_over_1": by_batch[8] / by_batch[1],
            "time_ratio_64_over_32": by_batch[64] / by_batch[32],
            "batching_gain_at_largest": largest * by_batch[1] / by_batch[largest],
            "largest_batch": largest,
            "peak_memory_bytes_at_largest": max(
                m["peak_memory_bytes"] for m in rows
                if m["seq_len"] == length and m["batch_size"] == largest),
        }
        if record.get("fine_sweep"):
            fine = [m for m in record["fine_sweep"] if m["model"] == model]
            per_length[str(length)]["step_check"] = step_check(fine, length)
    return {
        "product_all_points": product_fit(points, points),
        "product_small_batches": product_fit(points, small),
        "per_length": per_length,
    }


def main() -> None:
    gpus = {}
    for path in sorted(DIR.glob("*.json")):
        if path == OUT:
            continue
        record = json.loads(path.read_text())
        gpus[path.stem] = {
            "source": f"results/real_latency_gpu/{path.name}",
            "gpu": record["environment"]["gpu"],
            "models": {m: analyse(record, m) for m in record["models"]},
        }
    out = {"exploratory": True, "measured_max_batch_for_extrapolation": MEASURED_MAX_BATCH,
           "gpus": gpus}
    OUT.write_text(json.dumps(out, indent=2) + "\n")
    for tag, info in gpus.items():
        for model, fit in info["models"].items():
            small = fit["product_small_batches"]
            print(f"{tag} {model}: product fit all R^2 {fit['product_all_points']['r_squared']:.3f}"
                  f" max err {100 * fit['product_all_points']['max_abs_rel_error_inside']:.0f}%;"
                  f" b<=8 fit extrapolated max err "
                  f"{100 * small['max_abs_rel_error_extrapolated']:.0f}%")
            for length, p in fit["per_length"].items():
                print(f"   L={length}: 8/1 {p['time_ratio_8_over_1']:.2f}, 64/32 "
                      f"{p['time_ratio_64_over_32']:.2f}, line(all) max err "
                      f"{100 * p['line_all_points']['max_abs_rel_error_inside']:.0f}%, line(b<=8)"
                      f" extrap max err "
                      f"{100 * p['line_small_batches']['max_abs_rel_error_extrapolated']:.0f}%"
                      + (f", step resid {100 * p['step_check']['max_abs_rel_residual']:.1f}%"
                         f" jump {1e3 * p['step_check']['largest_jump_s']:.2f} ms at b="
                         f"{p['step_check']['largest_jump_at_batch']} (median "
                         f"{1e3 * p['step_check']['median_increase_s']:.2f} ms)"
                         if "step_check" in p else ""))


if __name__ == "__main__":
    main()
