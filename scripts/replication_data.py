"""Data checks and window selection for the replication (no simulation).

Sections 3.1, 3.4 and 4 of docs/preregistration_replication.md. For each
2024 file: SHA-256 against the digest GitHub gives, request count, first and
last timestamp, out-of-order and exactly repeated rows, spike-band shares;
then the peak and trough window of each UTC day (60 minutes, at least 2,000
requests), per-window statistics, and the compute estimate recomputed with
the real window counts. Reads token counts and timestamps only.

Writes results/replication/data_checks.json and prints every stop rule that
is triggered. Exits with status 3 if any is.

Usage:
    python scripts/replication_data.py
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from adaptive_batching.experiment import BY_ID
from adaptive_batching.traces import iter_chunks, read_windows

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data/2024"
OUT = ROOT / "results/replication/data_checks.json"
FILES = {
    "conv": ("AzureLLMInferenceTrace_conv_1week.csv",
             "a0cc9b969a9bbf0fd811802cbf4323edd3a209ace791e3799ad4f9207f213941"),
    "code": ("AzureLLMInferenceTrace_code_1week.csv",
             "71de5c55cbc35f8f1ed0b6b7806b4cd1e9764b0058469725a6aac98023a1448f"),
}
DAYS = 7
MIN_REQUESTS = 2_000
CPU_HOURS_LIMIT = 48.0
SPIKE = (490, 510)
NEIGHBOURS = ((469, 489), (511, 531))
SPIKE_SHARE_LIMIT = 0.05
SPIKE_RATIO_LIMIT = 10.0
MAX_LENGTH = 384
NS = 1_000_000_000


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def band(tokens: np.ndarray, lo: int, hi: int) -> int:
    return int(np.count_nonzero((tokens >= lo) & (tokens <= hi)))


def scan(path: Path) -> dict[str, Any]:
    """One pass: counts per half-hour, ordering, exact repeats, token bands."""
    first = last = None
    day0 = None
    half_hours = np.zeros(DAYS * 48, dtype=np.int64)
    n = out_of_order = repeats = at_most_384 = 0
    bands = {"490_510": 0, "469_489": 0, "511_531": 0}
    carry = np.empty((0, 3), dtype=np.int64)
    for stamps, context, generated in iter_chunks(path):
        ns = stamps.astype(np.int64)
        if first is None:
            first = stamps[0]
            day0 = np.datetime64(str(stamps[0])[:10], "ns").astype(np.int64)
        else:
            out_of_order += int(ns[0] < last.astype(np.int64))
        out_of_order += int(np.count_nonzero(np.diff(ns) < 0))
        last = stamps[-1]
        n += len(ns)
        index = (ns - day0) // (1800 * NS)
        if index.min() < 0 or index.max() >= len(half_hours):
            raise SystemExit(f"{path.name}: timestamps outside the {DAYS} UTC days")
        half_hours += np.bincount(index, minlength=len(half_hours))
        at_most_384 += int(np.count_nonzero(context <= MAX_LENGTH))
        for (lo, hi), key in zip(((*SPIKE,), *NEIGHBOURS), bands, strict=True):
            bands[key] += band(context, lo, hi)
        # Exact repeats: identical (timestamp, context, generated). Rows that
        # share the chunk's last timestamp are carried into the next chunk so
        # a group split by the chunk boundary is compared as a whole.
        rows = np.concatenate([carry, np.stack([ns, context, generated], axis=1)])
        tail = rows[:, 0] == rows[-1, 0]
        done, carry = rows[~tail], rows[tail]
        repeats += count_repeats(done)
    repeats += count_repeats(carry)
    return {
        "requests": n,
        "first_timestamp": str(first),
        "last_timestamp": str(last),
        "duration_s": float((last - first) / np.timedelta64(1, "s")),
        "out_of_order_rows": out_of_order,
        "exactly_repeated_rows": repeats,
        "share_context_at_most_384": at_most_384 / n,
        "band_counts": bands,
        "band_shares": {k: v / n for k, v in bands.items()},
        "day0": str(np.datetime64(int(day0), "ns"))[:10],
        "half_hour_counts": half_hours.tolist(),
    }


def count_repeats(rows: np.ndarray) -> int:
    if len(rows) < 2:
        return 0
    order = np.lexsort((rows[:, 2], rows[:, 1], rows[:, 0]))
    ordered = rows[order]
    return int(np.count_nonzero(np.all(ordered[1:] == ordered[:-1], axis=1)))


def choose(counts: list[int]) -> tuple[int | None, int | None]:
    """Peak and trough slot of one day under the pre-registered rules."""
    slots = range(len(counts))
    by_most = sorted(slots, key=lambda s: (-counts[s], s))
    by_fewest = sorted(slots, key=lambda s: (counts[s], s))
    peak = next((s for s in by_most if counts[s] >= MIN_REQUESTS), None)
    trough = next((s for s in by_fewest if counts[s] >= MIN_REQUESTS and s != peak), None)
    return peak, trough


def windows_for(info: dict[str, Any], minutes: int) -> tuple[dict[str, Any], list[str]]:
    per_slot = minutes // 30
    halves = np.array(info["half_hour_counts"]).reshape(DAYS, 48)
    counts = halves.reshape(DAYS, 48 // per_slot, per_slot).sum(axis=2)
    day0 = np.datetime64(info["day0"], "D")
    out, problems = {}, []
    for d in range(DAYS):
        day = day0 + np.timedelta64(d, "D")
        peak, trough = choose(counts[d].tolist())
        for kind, slot in (("peak", peak), ("trough", trough)):
            if slot is None:
                problems.append(f"{day} {kind}: no slot with at least {MIN_REQUESTS} requests")
                continue
            start = np.datetime64(day, "m") + np.timedelta64(slot * minutes, "m")
            out[f"{day}-{kind}"] = {
                "kind": kind,
                "start": str(start),
                "end": str(start + np.timedelta64(minutes, "m")),
                "requests": int(counts[d][slot]),
                "replaced": bool(
                    slot != (int(np.argmax(counts[d])) if kind == "peak"
                             else int(np.argmin(counts[d])))),
            }
    return out, problems


def window_stats(path: Path, windows: dict[str, Any], week_rate: float) -> None:
    spans = {name: (np.datetime64(w["start"]), np.datetime64(w["end"]))
             for name, w in windows.items()}
    for name, trace in read_windows(path, spans).items():
        w = windows[name]
        if len(trace) != w["requests"]:
            raise SystemExit(f"{name}: {len(trace)} requests read, {w['requests']} counted")
        busiest = max(len(s) for s in trace.slices(60.0)) / 60.0
        context = trace.context_tokens
        w.update({
            "mean_rate_rps": trace.mean_rate,
            "busiest_minute_rate_rps": busiest,
            "busiest_minute_over_mean": busiest / trace.mean_rate,
            "share_context_at_most_384": float(np.mean(context <= MAX_LENGTH)),
            "mean_clipped_context": float(np.mean(np.minimum(context, MAX_LENGTH))),
            "share_context_490_510": band(context, *SPIKE) / len(context),
            "week_scaled_load_over_nominal": trace.mean_rate / week_rate,
        })


def estimate(windows: dict[str, dict[str, Any]]) -> dict[str, Any]:
    plan = json.loads((ROOT / "results/replication/plan.json").read_text())
    total = {t: sum(w["requests"] for w in ws.values()) for t, ws in windows.items()}
    hours = {"conv": 0.0, "code": 0.0}
    for cid, info in plan["cpu_s_per_request_2023_test"].items():
        trace = BY_ID[cid].trace
        hours[trace] += sum(info["cpu_s_per_request"].values()) * total[trace] / 3600
    return {"requests_per_file": total, "cpu_hours_by_trace": hours,
            "cpu_hours_confirmatory": sum(hours.values()),
            "cpu_hours_with_exploratory": 2 * sum(hours.values())}


def main() -> None:
    stops: list[str] = []
    files: dict[str, Any] = {}
    for trace, (name, digest) in FILES.items():
        path = DATA / name
        info = {"file": name, "bytes": path.stat().st_size, "sha256": sha256(path),
                "github_digest": digest}
        info["digest_matches"] = info["sha256"] == digest
        if not info["digest_matches"]:
            stops.append(f"{trace}: SHA-256 differs from the GitHub digest")
        info.update(scan(path))
        if info["out_of_order_rows"]:
            stops.append(f"{trace}: {info['out_of_order_rows']} rows out of time order")
        files[trace] = info
        print(f"scanned {trace}: {info['requests']} requests", flush=True)

    shares = files["conv"]["band_shares"]
    neighbour_mean = (shares["469_489"] + shares["511_531"]) / 2
    spike = {
        "share_490_510": shares["490_510"],
        "neighbour_mean_share": neighbour_mean,
        "ratio_to_neighbours": shares["490_510"] / neighbour_mean if neighbour_mean else None,
        "share_limit": SPIKE_SHARE_LIMIT,
        "ratio_limit": SPIKE_RATIO_LIMIT,
        "reference_2023": json.loads(
            (ROOT / "results/replication/plan.json").read_text())["spike_reference_2023"],
    }
    spike["share_rule_triggered"] = spike["share_490_510"] > SPIKE_SHARE_LIMIT
    spike["ratio_rule_triggered"] = (spike["ratio_to_neighbours"] is None
                                     or spike["ratio_to_neighbours"] > SPIKE_RATIO_LIMIT)
    if spike["share_rule_triggered"] or spike["ratio_rule_triggered"]:
        stops.append("conv: spike-band rule triggered")

    windows, problems = {}, []
    for trace, info in files.items():
        windows[trace], p = windows_for(info, 60)
        problems += [f"{trace} {x}" for x in p]
    stops += problems
    compute = estimate(windows)
    minutes = 60
    if compute["cpu_hours_confirmatory"] > CPU_HOURS_LIMIT:
        stops.append(f"compute estimate {compute['cpu_hours_confirmatory']:.1f} CPU-hours "
                     f"> {CPU_HOURS_LIMIT}; windows become 30 minutes")
        minutes = 30
        windows = {t: windows_for(info, 30)[0] for t, info in files.items()}
    for trace, info in files.items():
        week_rate = info["requests"] / info["duration_s"]
        info["week_mean_rate_rps"] = week_rate
        window_stats(DATA / info["file"], windows[trace], week_rate)

    record = {
        "purpose": "data checks and window list for the replication; no simulation",
        "files": files,
        "spike_band": spike,
        "window_minutes": minutes,
        "min_requests_per_window": MIN_REQUESTS,
        "windows": windows,
        "compute_estimate_60_minutes": compute,
        "cpu_hours_limit": CPU_HOURS_LIMIT,
        "stop_rules_triggered": stops,
    }
    OUT.write_text(json.dumps(record, indent=2) + "\n")
    print(f"wrote {OUT.relative_to(ROOT)}")
    print(f"conv spike band {100 * spike['share_490_510']:.3f}% "
          f"(neighbours {100 * neighbour_mean:.3f}%, 2023 "
          f"{100 * spike['reference_2023']['conv']['share_490_510']:.3f}%)")
    print(f"compute estimate {compute['cpu_hours_confirmatory']:.1f} CPU-hours")
    for line in stops:
        print("STOP:", line)
    if stops:
        raise SystemExit(3)


if __name__ == "__main__":
    main()
