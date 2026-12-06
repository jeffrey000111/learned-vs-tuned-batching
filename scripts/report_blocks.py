"""Renderers for the generated blocks of REPORT.md (and the README summary).

Every number comes from a file under results/, from data/ via the package's
own loaders, or from a constant defined in the package. Nothing is typed in.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

from adaptive_batching.experiment import (
    ABLATION_BASE,
    ABLATION_LEN128,
    PRIMARY,
    PRIMARY_COMPARISON,
    SECONDARY,
    Condition,
    _raw_splits,
)
from adaptive_batching.load import capacity_rps
from adaptive_batching.scenarios import LOADS, MAX_BATCH, SCENARIOS
from adaptive_batching.service_time import MEASURED_MAX_BATCH

ROOT = Path(__file__).resolve().parent.parent
ALL = PRIMARY + SECONDARY


def _training_settings() -> tuple[int, int]:
    """(seeds per configuration, decisions per run), read from the results."""
    chosen = json.loads((ROOT / "results/rl/hyperparameters.json").read_text())
    steps = {entry["total_steps"] for entry in chosen.values()}
    if len(steps) != 1:
        raise ValueError("algorithms were trained with different budgets")
    seeds = len(next(iter(json.loads(
        (ROOT / f"results/test/{PRIMARY_COMPARISON.id}.json").read_text()
    )["algorithms"].values()))["metrics_by_seed"])
    return seeds, steps.pop()


NUM_SEEDS, TOTAL_STEPS = _training_settings()
SEEDS = range(NUM_SEEDS)
VERDICTS = {
    "rl_better": "RL better",
    "rl_worse": "RL worse",
    "trade_off": "trade-off, not a win",
    "no_difference": "no difference",
}


def read(path: str) -> Any:  # noqa: ANN401 - parsed JSON
    return json.loads((ROOT / path).read_text())


def ms(seconds: float) -> str:
    value = 1e3 * seconds
    return f"{value:.1f}" if value < 100 else f"{value:.0f}"


def interval(entry: dict[str, float], scale: float, unit: str, digits: int = 1) -> str:
    return (
        f"{scale * entry['estimate']:+.{digits}f}{unit} "
        f"[{scale * entry['low']:+.{digits}f}, {scale * entry['high']:+.{digits}f}]"
    )


def latency_interval(result: dict[str, Any]) -> str:
    return interval(result["intervals"]["mean_latency_relative_difference"], 100, "%")


def slo_interval(result: dict[str, Any]) -> str:
    return interval(result["intervals"]["slo_violation_difference_points"], 1, " pt", 2)


def verdict(result: dict[str, Any]) -> str:
    text = VERDICTS[result["verdict"]]
    if result["verdict"] == "no_difference":
        text += f" ({result['intervals']['mean_latency_relative_difference']['verdict']})"
    return text


def times(count: int) -> str:
    return "once" if count == 1 else f"{count} times"


def label(condition: Condition) -> str:
    return f"{condition.scenario_name}, {condition.trace}, load {condition.load}"


def spec_text(spec: dict[str, Any]) -> str:
    family = spec["family"]
    if family == "greedy":
        return f"greedy(cap {spec['cap']})"
    if family == "full":
        return f"full(b {spec['batch']}, wait {spec['wait_mult']}x)"
    if family == "threshold":
        return f"threshold(k {spec['k']}, wait {spec['wait_mult']}x)"
    return f"downstream(k {spec['k']}, wait {spec['wait_mult']}x, hold {spec['hold_at']})"


def config_text(config: list[dict[str, Any]]) -> str:
    return " / ".join(spec_text(spec) for spec in config)


def test(condition: Condition) -> dict[str, Any]:
    return read(f"results/test/{condition.id}.json")


def best(condition: Condition) -> dict[str, Any]:
    record = test(condition)
    return record["algorithms"][record["best_rl_algorithm"]]


def table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------- blocks


def conclusion() -> str:
    """Three to four sentences: single stage, pipeline, scope and data limits."""
    verdicts = {c.id: best(c)["verdict"] for c in ALL}
    better = [c for c in ALL if verdicts[c.id] == "rl_better"]
    single = [c for c in ALL if c.scenario_name == "single"]
    single_conv = [c for c in single if c.trace == "conv"]
    single_counts = Counter(verdicts[c.id] for c in single)
    conv_gap = max(
        abs(best(c)["intervals"]["mean_latency_relative_difference"]["estimate"])
        for c in single_conv
    )

    primary = test(PRIMARY_COMPARISON)
    primary_best = best(PRIMARY_COMPARISON)
    seeds = read(f"results/posthoc/per_seed/{PRIMARY_COMPARISON.id}.json")
    seed_info = seeds["algorithms"][primary["best_rl_algorithm"]]
    base_latency = primary["strongest_baseline"]["metrics"]["mean_latency_s"]
    ok = [
        abs(s / base_latency - 1)
        for s in seed_info["mean_latency_s_by_seed"]
        if s <= seeds["failure_ratio"] * base_latency
    ]
    pipeline = [c for c in ALL if c.scenario_name == "pipeline"]
    pipeline_counts = Counter(verdicts[c.id] for c in pipeline)

    conv_test_loads = [test(c)["test_split"]["load"] for c in PRIMARY if c.load == max(LOADS)]
    code_requests = test(next(c for c in SECONDARY if c.trace == "code"))["test_split"]["requests"]
    hours = max(sum(s.duration_s for s in _raw_splits(t).values()) for t in ("conv", "code")) / 3600

    if better:
        raise ValueError("the conclusion text assumes no condition with verdict 'RL better'")
    if primary_best["verdict"] != "rl_worse":
        raise ValueError("the conclusion text assumes the primary comparison is 'RL worse'")

    return (
        f"**Single stage.** With one server the learned policy never beat the tuned rule: in "
        f"{len(single)} single-stage conditions the pre-registered verdict was \"no difference\" "
        f"{times(single_counts['no_difference'])} and \"RL worse\" "
        f"{times(single_counts['rl_worse'])}, and on the conversation trace the best learned "
        f"policy reproduced the rule \"never wait\" almost exactly (largest difference in "
        f"mean latency {100 * conv_gap:.1f}%).\n\n"
        f"**Pipeline.** In the three-stage pipeline the pre-registered primary comparison "
        f"({PRIMARY_COMPARISON.trace}, load {PRIMARY_COMPARISON.load}, mean latency, "
        f"{primary['best_rl_algorithm'].upper()} against the strongest rule) found the learned "
        f"policy **worse**: {latency_interval(primary_best)} on the test split. The cause is "
        f"unstable training rather than a uniformly bad policy: {seed_info['failed_seeds']} of "
        f"{len(SEEDS)} seeds failed (test mean latency above {seeds['failure_ratio']:.0f}x the "
        f"rule's), while the other {len(ok)} were within {100 * max(ok):.1f}% of the rule. "
        f"Over all {len(pipeline)} pipeline conditions the verdict was \"RL worse\" "
        f"{times(pipeline_counts['rl_worse'])} and \"no difference\" "
        f"{times(pipeline_counts['no_difference'])}. **In none of the {len(ALL)} conditions was "
        f"the learned policy better than the tuned rule.**\n\n"
        f"**Scope and data limits.** Arrival times come from about {hours:.0f} hour of one day "
        f"of an LLM-service trace; the test split is lighter than its nominal load (realised "
        f"load {min(conv_test_loads):.2f} at nominal {max(LOADS)} on the conversation trace) and "
        f"the code trace's test split has only {code_requests} requests; the processing-time "
        f"model describes whole-batch inference of an encoder model and is a linear "
        f"extrapolation above batch size {MEASURED_MAX_BATCH}. The result is for DQN and PPO "
        f"with a budget of {TOTAL_STEPS:,} decisions per run.\n"
    )


def setup() -> str:
    rows = []
    for trace in ("conv", "code"):
        for name, split in _raw_splits(trace).items():
            rows.append(
                [trace, name, f"{len(split):,}", f"{split.duration_s / 60:.1f}",
                 f"{split.mean_rate:.2f}"]
            )
    out = "Trace splits (by time, before load scaling):\n\n"
    out += table(["Trace", "Split", "Requests", "Minutes", "Requests/s"], rows)
    out += "\nScenarios:\n\n"
    out += table(
        ["Scenario", "Stages", "Capacity (requests/s)", "Primary SLO (ms)", "Tight SLO (ms)"],
        [
            [s.name, s.description, f"{capacity_rps(s.stages, MAX_BATCH):.1f}",
             f"{1e3 * s.slo_s:.0f}", f"{1e3 * s.tight_slo_s:.0f}"]
            for s in SCENARIOS.values()
        ],
    )
    return out


def results_table(conditions: tuple[Condition, ...]) -> str:
    rows = []
    for c in conditions:
        record, result = test(c), best(c)
        base = record["strongest_baseline"]["metrics"]
        split = record["test_split"]
        rows.append(
            [
                label(c),
                f"{split['load']:.2f} ({split['peak_load']:.2f})",
                f"{ms(base['mean_latency_s'])} ms, {100 * base['slo_violation_rate']:.1f}%",
                f"{record['best_rl_algorithm'].upper()}: {ms(result['mean_latency_s'])} ms",
                latency_interval(result),
                slo_interval(result),
                verdict(result),
            ]
        )
    return table(
        ["Condition", "Realised test load (busiest minute)",
         "Strongest rule: mean latency, SLO misses", "Best RL: mean of 5 seeds",
         "Mean latency, RL vs rule [95% CI]", "SLO misses, RL vs rule [95% CI]", "Verdict"],
        rows,
    )


def primary_comparison() -> str:
    record, result = test(PRIMARY_COMPARISON), best(PRIMARY_COMPARISON)
    base = record["strongest_baseline"]
    seeds = ", ".join(ms(m["mean_latency_s"]) for m in result["metrics_by_seed"])
    return (
        f"- Condition: {label(PRIMARY_COMPARISON)}; test split of "
        f"{record['test_split']['requests']:,} requests.\n"
        f"- Strongest rule (chosen on dev): {config_text(base['config'])}; test mean latency "
        f"{ms(base['metrics']['mean_latency_s'])} ms.\n"
        f"- Best RL (chosen on dev): {record['best_rl_algorithm'].upper()}; test mean latency "
        f"of the five seeds: {seeds} ms (average {ms(result['mean_latency_s'])} ms).\n"
        f"- Mean latency, RL relative to the rule: **{latency_interval(result)}**.\n"
        f"- SLO violation rate, RL minus rule: {slo_interval(result)}.\n"
        f"- Pre-registered verdict: **{verdict(result)}**.\n"
    )


def both_algorithms() -> str:
    rows = []
    for c in ALL:
        record = test(c)
        cells = [label(c), record["best_rl_algorithm"].upper()]
        for algorithm in ("ppo", "dqn"):
            result = record["algorithms"][algorithm]
            cells.append(f"{latency_interval(result)}, {verdict(result)}")
        rows.append(cells)
    return table(["Condition", "Best RL (by dev)", "PPO vs rule", "DQN vs rule"], rows)


def baselines() -> str:
    rows = []
    for c in ALL:
        record = read(f"results/baselines/{c.id}.json")
        families = record["best_by_family"]
        rows.append(
            [label(c), config_text(record["strongest"]["config"]),
             ms(record["strongest"]["dev_mean_latency_s"])]
            + [
                ms(families[f]["dev_mean_latency_s"]) if f in families else "n/a"
                for f in ("greedy", "full", "threshold", "downstream")
            ]
        )
    return table(
        ["Condition", "Strongest rule (per stage)", "Dev mean (ms)", "Best greedy",
         "Best full-batch", "Best threshold", "Best downstream-aware"],
        rows,
    )


def sufficiency() -> str:
    history = read("results/rl/sufficiency_check.json")
    lines = []
    for entry in history:
        values = ", ".join(
            f"{a.upper()} {ms(v)} ms" for a, v in entry["dev_mean_latency_s_by_algorithm"].items()
        )
        lines.append(
            f"- Budget {entry['training_budget']:,} decisions: selected tuning configurations "
            f"reached {values} on dev; the untuned rule \"{entry['reference_rule']}\" reached "
            f"{ms(entry['reference_dev_mean_latency_s'])} ms. Ratio of the better algorithm "
            f"{entry['ratio']:.2f} against a threshold of {entry['threshold_ratio']}: "
            f"**{'passed' if entry['passed'] else 'failed'}**."
        )
    escalated = len(history) > 1
    lines.append(
        f"- Escalation of the training budget: **{'triggered' if escalated else 'not triggered'}**."
    )
    return "\n".join(lines) + "\n"


def memorisation() -> str:
    rows = []
    for c in ALL:
        record = read(f"results/selection/{c.id}.json")
        algorithm = record["best_rl_algorithm"]
        info = record["algorithms"][algorithm]
        ratio = info["ratio_to_strongest_baseline"]
        rows.append(
            [label(c), algorithm.upper(), f"{ratio['train']:.3f}", f"{ratio['dev']:.3f}",
             f"{best(c)['ratio_to_strongest_baseline']:.3f}",
             "flagged" if info["possible_overfitting"] else "no"]
        )
    return table(
        ["Condition", "Best RL", "Train ratio", "Dev ratio", "Test ratio", "Possible overfitting"],
        rows,
    )


def seeds_table() -> str:
    rows = []
    for c in ALL:
        record = read(f"results/posthoc/per_seed/{c.id}.json")
        info = record["algorithms"][record["best_rl_algorithm"]]
        one = info["best_seed_by_dev"]
        rows.append(
            [label(c), ms(record["strongest_baseline"]["mean_latency_s"]),
             record["best_rl_algorithm"].upper(),
             " / ".join(ms(s) for s in info["mean_latency_s_by_seed"]),
             ms(info["mean_over_seeds_s"]), ms(info["median_over_seeds_s"]),
             f"{info['failed_seeds']} of {len(SEEDS)}",
             f"{latency_interval(one)}, {verdict(one)}"]
        )
    return table(
        ["Condition", "Rule (ms)", "Best RL", "Test mean latency per seed (ms)", "Mean", "Median",
         "Failed seeds", "Best seed by dev vs rule [95% CI]"],
        rows,
    )


def stress() -> str:
    rows = []
    for condition in PRIMARY:
        path = ROOT / f"results/posthoc/stress/{condition.id}.json"
        if not path.exists():
            continue
        record = json.loads(path.read_text())
        info = record["algorithms"][record["best_rl_algorithm"]]
        registered = read(f"results/test/{record['condition']}.json")["test_split"]["load"]
        rows.append(
            [label(condition), f"{registered:.2f}", f"{record['realised_load']:.2f}",
             ms(record["strongest_baseline"]["mean_latency_s"]),
             " / ".join(ms(s) for s in info["mean_latency_s_by_seed"]),
             f"{info['failed_seeds']} of {len(SEEDS)}",
             latency_interval(info["five_seed_average"]),
             latency_interval(info["best_seed_by_dev"])]
        )
    return table(
        ["Condition", "Registered test load", "Stress-test load", "Rule (ms)",
         "RL per seed (ms)", "Failed seeds", "5-seed average vs rule [95% CI]",
         "Best seed by dev vs rule [95% CI]"],
        rows,
    )


def cost() -> str:
    record = read("results/posthoc/cost.json")
    conditions = [c.id for c in ALL]
    search = sum(record["per_condition"][c]["baseline_search_seconds"] for c in conditions)
    training = sum(record["per_condition"][c]["rl_training_seconds_10_runs"] for c in conditions)
    tuning = record["rl_tuning_seconds_8_runs"]
    rows = [
        [f"Rule grid search on dev, {len(conditions)} conditions", f"{search:,.0f}"],
        ["RL hyper-parameter tuning, 8 runs", f"{tuning:,.0f}"],
        [f"RL training, {len(conditions)} conditions x 2 algorithms x {len(SEEDS)} seeds",
         f"{training:,.0f}"],
        ["RL total", f"{tuning + training:,.0f}"],
        ["Discarded first tuning round (reward before Deviation 1)",
         f"{record['rl_tuning_seconds_discarded_first_round']:,.0f}"],
    ]
    out = table(["Item", "Seconds"], rows)
    out += (
        f"\nRL tuning plus training took {(tuning + training) / search:.0f} times as long as "
        f"the rule search ({record['note']}, on one laptop CPU).\n"
    )
    return out


def ablations() -> str:
    rows = []
    for base in ABLATION_BASE:
        record, result = test(base), best(base)
        rows.append(
            ["main experiment", label(base), record["best_rl_algorithm"].upper(),
             ms(record["strongest_baseline"]["metrics"]["mean_latency_s"]),
             " / ".join(ms(m["mean_latency_s"]) for m in result["metrics_by_seed"]),
             latency_interval(result), slo_interval(result), verdict(result)]
        )
    variants = [
        ("slo_penalty_10", "reward + SLO penalty 10", ABLATION_BASE),
        ("slo_penalty_100", "reward + SLO penalty 100", ABLATION_BASE),
        ("no_arrival_rate", "state without arrival rate", ABLATION_BASE),
        ("fixed_length_128", "fixed sequence length 128 (rules re-tuned)", ABLATION_LEN128),
        ("tight_slo", "main policies scored under the tight SLO", ABLATION_BASE),
    ]
    for variant, name, conditions in variants:
        for c in conditions:
            record = read(f"results/ablations/test/{variant}/{c.id}.json")
            rows.append(
                [name, label(c), record["algorithm"].upper(),
                 ms(record["strongest_baseline"]["mean_latency_s"]),
                 " / ".join(ms(s) for s in record["mean_latency_s_by_seed"]),
                 latency_interval(record), slo_interval(record), verdict(record)]
            )
    return table(
        ["Variant", "Condition", "Algorithm", "Rule (ms)", "RL per seed (ms)",
         "Mean latency, RL vs rule [95% CI]", "SLO misses, RL vs rule [95% CI]", "Verdict"],
        rows,
    )


def limitations() -> str:
    hours = {t: sum(s.duration_s for s in _raw_splits(t).values()) / 3600 for t in ("conv", "code")}
    conv = {c.load: test(c)["test_split"]["load"] for c in PRIMARY if c.scenario_name == "single"}
    code = {
        c.load: test(c)["test_split"]
        for c in SECONDARY
        if c.scenario_name == "single" and c.trace == "code"
    }
    loads = ", ".join(f"{realised:.2f} at nominal {nominal}" for nominal, realised in conv.items())
    code_loads = ", ".join(f"{s['load']:.2f} at nominal {n}" for n, s in code.items())
    code_requests = next(iter(code.values()))["requests"]
    cpu = read("results/real_latency/fit.json")
    cpu_small = cpu["small_batch_fit"]["max_abs_rel_error_extrapolated"]
    cpu_linear = max(
        abs(e) for info in cpu["per_length_linear_in_batch"].values()
        for e in info["extrapolation_rel_error_by_batch"].values()
    )
    gpu = _gpu_ranges()
    names = [info["gpu"].replace("NVIDIA ", "").split("-")[0]
             for info in _gpu_fit()["gpus"].values()]
    gpu_names = " and ".join(names)
    return (
        f"- **One hour of one day.** The traces cover {hours['conv']:.2f} h (conversation) and "
        f"{hours['code']:.2f} h (code) of a single day. Nothing here speaks to daily cycles, "
        f"other days or other services.\n"
        f"- **The test split is light.** Its arrival rate is below the train split's, and the "
        f"load scaling is fixed on train, so the realised test load on the conversation trace "
        f"is {loads}. The registered test never puts the system into overload; the stress test "
        f"in the exploratory section is the only evidence at realised loads of 0.7 and 0.9.\n"
        f"- **The code trace's test split has {code_requests} requests** (realised load "
        f"{code_loads}). Its P99 rests on a handful of requests and its intervals are wide.\n"
        f"- **Processing-time model.** Parameters are fitted to NVIDIA's published BERT "
        f"measurements on a T4 from 2020 (TensorFlow 20.06 container), batch sizes 1 to "
        f"{MEASURED_MAX_BATCH}. Batch sizes above {MEASURED_MAX_BATCH} (up to {MAX_BATCH}) are "
        f"a linear extrapolation. A post-hoc CPU measurement (section above) supports linearity "
        f"in batch size up to {MAX_BATCH} (extrapolation error at most "
        f"{100 * cpu_linear:.1f}%) but shows the `batch x length` form extrapolating with an "
        f"error of up to {100 * cpu_small:.1f}%. On {gpu_names} GPUs (FP16, eager PyTorch) "
        f"the time stays nearly constant up to an onset of a few thousand tokens per batch "
        f"and then grows roughly linearly with the batch, so a fit on batch <= "
        f"{MEASURED_MAX_BATCH} misses larger batches by up to "
        f"{100 * max(gpu['product_small']):.0f}% (section above). Neither check was "
        f"done on a T4, so the T4 parameters above batch size {MEASURED_MAX_BATCH} remain "
        f"unchecked, and the GPU check shows that the shape of the curve depends on the "
        f"hardware and software.\n"
        f"- **What the simulator leaves out.** No GPU memory limit (in the GPU check, peak "
        f"memory at batch 64 was at most {max(gpu['memory']):.1f} GiB), no step-like changes "
        f"of processing time (past the onset, the GPU check found small steps, within "
        f"{100 * max(x['max_abs_rel_residual'] for x in gpu['after']):.0f}% of a straight "
        f"line), no "
        f"random variation of processing time, one model instance per stage, and an "
        f"illustrative pipeline rather than a measured one.\n"
        f"- **Narrow RL coverage.** Only DQN and PPO from Stable-Baselines3, "
        f"{TOTAL_STEPS:,} decisions per run, hyper-parameters tuned on one condition, one "
        f"observation and action design. A different algorithm, a larger budget or a better "
        f"state design might do better; this study cannot rule that out.\n"
        f"- **Dev was used more than planned.** Two tuning rounds and a set of diagnostic "
        f"runs looked at dev (pre-registration, Deviation 1).\n"
    )


def real_latency() -> str:
    """Post-hoc CPU check of the processing-time model's shape."""
    raw = read("results/real_latency/cpu_bert_base.json")
    fit = read("results/real_latency/fit.json")
    env = raw["environment"]
    method = raw["method"]
    cut = fit["measured_max_batch_for_extrapolation"]
    rows = [
        [str(r["batch_size"]), str(r["seq_len"]), ms(r["measured_s"]),
         f"{100 * r['full_fit_rel_error']:+.1f}%",
         f"{100 * r['small_batch_fit_rel_error']:+.1f}%" + (" (extrapolated)" if r["extrapolated"]
                                                            else "")]
        for r in fit["points"]
    ]
    per_length = fit["per_length_linear_in_batch"]
    worst_linear = max(
        abs(e) for info in per_length.values()
        for e in info["extrapolation_rel_error_by_batch"].values()
    )
    gains = []
    for length in sorted({r["seq_len"] for r in fit["points"]}):
        by_batch = {r["batch_size"]: r["measured_s"] for r in fit["points"]
                    if r["seq_len"] == length}
        largest = max(by_batch)
        gains.append(f"{largest * by_batch[1] / by_batch[largest]:.2f} at length {length}")
    small = fit["small_batch_fit"]
    full = fit["full_fit"]
    return (
        f"Model `{raw['model']}` (encoder only) with PyTorch {env['torch']} and transformers "
        f"{env['transformers']} on a {env['system']} {env['machine']} laptop CPU, "
        f"{env['intra_op_threads']} intra-op threads, {method['warmup_per_config']} warm-up "
        f"runs per configuration, then {method['rounds']} rounds with the configuration order "
        f"{method['order']}; the median per configuration is reported.\n\n"
        + table(
            ["Batch", "Length", "Measured median (ms)", "Fit on all points: error",
             f"Fit on batch <= {cut}: error"],
            rows,
        )
        + f"\n- **Fit on all {full['n_points']} points:** fixed {ms(full['fixed_s'])} ms, "
        f"{1e3 * full['per_token_s']:.4f} ms per token; R^2 {full['r_squared']:.4f}; largest "
        f"error {100 * full['max_abs_rel_error']:.1f}%.\n"
        f"- **Fit on batch <= {cut}, extrapolated to larger batches:** largest error "
        f"{100 * small['max_abs_rel_error_inside']:.1f}% inside the fitted range and "
        f"{100 * small['max_abs_rel_error_extrapolated']:.1f}% on the extrapolated points.\n"
        f"- **Linearity in batch size alone** (a straight line per sequence length, fitted on "
        f"batch <= {cut}): largest extrapolation error {100 * worst_linear:.1f}%. The weaker "
        f"part of the model is the product `batch x length`: the per-call fixed cost itself "
        f"grows with length (fitted intercepts "
        + ", ".join(f"{ms(info['fixed_s'])} ms at length {length}"
                    for length, info in per_length.items())
        + ").\n"
        f"- **Batching gain on this CPU** (throughput at the largest batch over batch 1): "
        f"{', '.join(gains)}. Batching helps far less on this CPU than on the T4 data.\n\n"
        f"This measures the shape of the formula on a CPU. It does not measure, and does not "
        f"replace, the T4 parameters the simulator uses.\n"
    )


def _gpu_fit() -> dict[str, Any]:
    return read("results/real_latency_gpu/fit.json")


def _gpu_ranges() -> dict[str, Any]:
    """Summary quantities over GPUs, models and lengths for the GPU text."""
    out: dict[str, Any] = {"onset": {}, "not_reached": [], "after": [], "product_small": [],
                           "memory": [], "r81": [], "same_at_b1": []}
    for info in _gpu_fit()["gpus"].values():
        gpu = info["gpu"].replace("NVIDIA ", "")
        for model, fit in info["models"].items():
            out["product_small"].append(
                fit["product_small_batches"]["max_abs_rel_error_extrapolated"])
            per_length = fit["per_length"]
            b1 = [p["measured_s_by_batch"]["1"] for p in per_length.values()]
            out["same_at_b1"].append(max(b1) / min(b1))
            for length, p in per_length.items():
                step = p["step_check"]
                out["r81"].append(p["time_ratio_8_over_1"])
                out["memory"].append(p["peak_memory_bytes_at_largest"] / 2**30)
                if step["onset_tokens_per_batch"] is None:
                    out["not_reached"].append(f"{gpu}, {model}, length {length}")
                else:
                    out["onset"].setdefault(gpu, []).append(step["onset_tokens_per_batch"])
                if step["range_after_onset"]:
                    out["after"].append(step)
    return out


def real_latency_gpu() -> str:
    """Post-hoc GPU check of the processing-time model's shape (Deviation 6)."""
    fit = _gpu_fit()
    cut = fit["measured_max_batch_for_extrapolation"]
    lines = []
    median_rows, fit_rows = [], []
    batches: list[str] = []
    for info in fit["gpus"].values():
        raw = read(info["source"])
        env, method = raw["environment"], raw["method"]
        lines.append(
            f"- **{env['gpu']}**: driver {env['driver']} (CUDA {env['driver_cuda_version']}), "
            f"PyTorch {env['torch']} built for CUDA {env['torch_cuda']}, transformers "
            f"{env['transformers']}, attention `{env['attention_implementation']}`."
        )
        for model, mfit in info["models"].items():
            for length, p in mfit["per_length"].items():
                measured = p["measured_s_by_batch"]
                batches = list(measured)
                median_rows.append([env["gpu"].replace("NVIDIA ", ""), model, length]
                                   + [ms(measured[b]) for b in batches])
            small_line = max(p["line_small_batches"]["max_abs_rel_error_extrapolated"]
                             for p in mfit["per_length"].values())
            all_line = max(p["line_all_points"]["max_abs_rel_error_inside"]
                           for p in mfit["per_length"].values())
            step = max(p["step_check"]["max_abs_rel_residual"]
                       for p in mfit["per_length"].values())
            fit_rows.append([
                env["gpu"].replace("NVIDIA ", ""), model,
                f"{mfit['product_all_points']['r_squared']:.3f}, "
                f"{100 * mfit['product_all_points']['max_abs_rel_error_inside']:.0f}%",
                f"{100 * mfit['product_small_batches']['max_abs_rel_error_extrapolated']:.0f}%",
                f"{100 * all_line:.0f}%", f"{100 * small_line:.0f}%", f"{100 * step:.1f}%",
            ])
    first = read(next(iter(fit["gpus"].values()))["source"])
    method = first["method"]
    r = _gpu_ranges()
    after = r["after"]
    resid = max(x["max_abs_rel_residual"] for x in after)
    jumps = [x["largest_jump_rel"] for x in after]
    onset = "; ".join(f"{gpu} {min(v):,} to {max(v):,}" for gpu, v in r["onset"].items())
    not_reached = (f" ({'; '.join(r['not_reached'])}: not reached by batch 64)"
                   if r["not_reached"] else "")
    # The sentences below are only true while these hold.
    if not (max(r["r81"]) < 2.0 and max(r["same_at_b1"]) < 1.25 and after
            and min(r["product_small"]) > 0.2 and resid < 0.15 and max(r["memory"]) < 8.0):
        raise ValueError("the GPU summary text no longer matches the measurements")
    return (
        f"Hugging Face `BertModel` (encoder only) in FP16 for bert-base-uncased and "
        f"bert-large-uncased, batch sizes {', '.join(batches)} at sequence lengths "
        f"{' and '.join(str(x) for x in method['lengths'])}. Timing with CUDA events, "
        f"{method['main']['warmup_per_config']} warm-up runs per configuration, then "
        f"{method['main']['rounds']} rounds with the configuration order {method['order']}; "
        f"the median is reported. A second sweep over every batch size from "
        f"{method['fine']['batch_sizes'][0]} to {method['fine']['batch_sizes'][1]} "
        f"({method['fine']['rounds']} rounds) is used for the onset and step checks. The "
        f"cluster had no internet access, so the models were built from the two checkpoints' "
        f"published configurations with {first['weights']}ly initialised weights; the "
        f"computation depends on the shapes, not on the weight values.\n\n"
        + "\n".join(lines) + "\n\n"
        "Measured median time per batch (ms):\n\n"
        + table(["GPU", "Model", "Length"] + [f"b={b}" for b in batches], median_rows)
        + "\nFits (largest relative error over the points named):\n\n"
        + table(
            ["GPU", "Model", "`fixed + per_token x b x L`, all points: R^2, max error",
             f"same form fitted on b <= {cut}: max error at b > {cut}",
             "line in b per length, all points: max error",
             f"line in b per length fitted on b <= {cut}: max error at b > {cut}",
             "max deviation from a line over b = 16..64"],
            fit_rows,
        )
        + f"\n- **Two regimes.** The time stays close to its batch-1 value up to an onset and "
        f"then grows roughly linearly with the batch. Time at batch {cut} is "
        f"{min(r['r81']):.2f} to {max(r['r81']):.2f} times the time at batch 1, for {cut} times "
        f"as many tokens, and at batch 1 the two lengths differ by at most "
        f"{100 * (max(r['same_at_b1']) - 1):.0f}%, so the flat part is not set by the "
        f"arithmetic; per-call overhead of running the model eagerly from Python is a likely "
        f"cause, which was not tested. The onset (first batch size whose time exceeds "
        f"{after[0]['onset_factor']} times the mean over batch sizes 1 to 4; this descriptor "
        f"was added after the H100 data had been seen) lies at these tokens per batch: "
        f"{onset}{not_reached}.\n"
        f"- **Extrapolation from batch <= {cut} fails on these GPUs.** The two-parameter form "
        f"fitted on batch <= {cut} misses the larger batches by "
        f"{100 * min(r['product_small']):.0f}% to {100 * max(r['product_small']):.0f}% at "
        f"worst, because the fitted range lies mostly in the flat part. The form "
        f"`fixed + c x b` does not describe a flat part followed by a rise with one pair of "
        f"constants (see the columns fitted on all points).\n"
        f"- **Steps.** In the {len(after)} cases where batch sizes 16 to 64 all lie past the "
        f"onset, the time stays within {100 * resid:.0f}% of a straight line and rises in small "
        f"steps (largest increase between consecutive batch sizes {100 * min(jumps):.0f}% to "
        f"{100 * max(jumps):.0f}% of the time). In the other cases that range contains the "
        f"bend at the onset, so the deviation in the last column measures the bend, not steps. "
        f"No large step-like slowdown appeared up to batch 64.\n"
        f"- **Memory.** Peak allocated memory at batch 64 was at most "
        f"{max(r['memory']):.1f} GiB, far below the memory of these GPUs.\n\n"
        f"These are not T4 measurements. They test the shape of the formula on newer GPUs "
        f"and a different software stack; they do not replace the T4 parameters the "
        f"simulator uses, and no result above is re-computed with them.\n"
    )


RENDERERS: dict[str, Callable[[], str]] = {
    "report-real-latency": real_latency,
    "report-real-latency-gpu": real_latency_gpu,
    "report-conclusion": conclusion,
    "report-setup": setup,
    "report-primary-comparison": primary_comparison,
    "report-primary-table": lambda: results_table(PRIMARY),
    "report-secondary-table": lambda: results_table(SECONDARY),
    "report-both-algorithms": both_algorithms,
    "report-baselines": baselines,
    "report-sufficiency": sufficiency,
    "report-memorisation": memorisation,
    "report-ablations": ablations,
    "report-posthoc-seeds": seeds_table,
    "report-posthoc-stress": stress,
    "report-posthoc-cost": cost,
    "report-limitations": limitations,
}
