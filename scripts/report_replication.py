"""Renderers for the REPORT section on the 2024 replication.

Every number comes from results/replication/ (written by
scripts/replication_plan.py, replication_data.py and replication_evaluate.py),
from results/test/ (the 2023 study), or from the 2023 data via the package's
loader. Nothing is typed in. A renderer raises ValueError when the data no
longer supports its wording.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from adaptive_batching.experiment import BY_ID, DATA_DIR, PRIMARY, PRIMARY_COMPARISON, SECONDARY
from adaptive_batching.scenarios import MAX_BATCH
from adaptive_batching.stats import LATENCY_MARGIN, SLO_MARGIN_POINTS, classify
from adaptive_batching.traces import load_trace

ROOT = Path(__file__).resolve().parent.parent
REP = ROOT / "results/replication"
ALL = PRIMARY + SECONDARY
VERDICTS = {"rl_better": "RL better", "rl_worse": "RL worse",
            "trade_off": "trade-off, not a win", "no_difference": "no difference"}
METRIC = {"rl_better": "RL better", "rl_worse": "RL worse", "equivalent": "equivalent",
          "inconclusive": "inconclusive"}
ANSWER = {"rl_worse": "replicated", "equivalent": "replicated", "rl_better": "not replicated",
          "inconclusive": "cannot tell"}


def read(path: Path) -> Any:  # noqa: ANN401
    return json.loads(path.read_text())


def evaluation(scaling: str, cid: str) -> dict[str, Any]:
    return read(REP / "evaluation" / scaling / f"{cid}.json")


def label(c: Any) -> str:  # noqa: ANN401
    return f"{c.scenario_name}, {c.trace}, load {c.load}"


def ms(seconds: float) -> str:
    value = 1e3 * seconds
    return f"{value:.1f}" if value < 100 else f"{value:,.0f}"


def pct(entry: dict[str, float]) -> str:
    return (f"{100 * entry['estimate']:+.1f}% [{100 * entry['low']:+.1f}, "
            f"{100 * entry['high']:+.1f}]")


def pts(entry: dict[str, float]) -> str:
    return f"{entry['estimate']:+.2f} pt [{entry['low']:+.2f}, {entry['high']:+.2f}]"


def verdict_text(comparison: dict[str, Any]) -> str:
    text = VERDICTS[comparison["verdict"]]
    if comparison["verdict"] == "no_difference":
        text += f" ({comparison['intervals']['mean_latency_relative_difference']['verdict']})"
    return text


def table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines) + "\n"


def test_2023(cid: str) -> dict[str, Any]:
    record = read(ROOT / f"results/test/{cid}.json")
    return record["algorithms"][record["best_rl_algorithm"]]


def best_latency(scaling: str, cid: str) -> dict[str, Any]:
    """Pooled mean-latency interval of the best RL algorithm over all windows."""
    record = evaluation(scaling, cid)
    return (record["comparisons"][record["best_rl_algorithm"]]["all_windows"]["intervals"]
            ["mean_latency_relative_difference"])


def complete() -> None:
    for scaling in ("window", "week"):
        for c in ALL:
            record = evaluation(scaling, c.id)
            if record["errors"]:
                raise ValueError(f"{scaling} {c.id}: failed runs {sorted(record['errors'])}")


# ------------------------------------------------------------------- blocks

def data() -> str:
    """Data, checks and windows."""
    checks = read(REP / "data_checks.json")
    plan = read(REP / "plan.json")
    if checks["stop_rules_triggered"]:
        raise ValueError("a stop rule was triggered; the section's wording assumes none")
    conv, code = checks["files"]["conv"], checks["files"]["code"]
    spike = checks["spike_band"]
    ref = spike["reference_2023"]["conv"]
    lengths = {}
    for trace in ("conv", "code"):
        old = load_trace(DATA_DIR / f"AzureLLMInferenceTrace_{trace}.csv").context_tokens
        ws = checks["windows"][trace].values()
        lengths[trace] = {
            "short_2023": float(np.mean(old <= 384)),
            "short_2024": checks["files"][trace]["share_context_at_most_384"],
            "clipped_2023": float(np.mean(np.minimum(old, 384))),
            "clipped_2024": sum(w["mean_clipped_context"] * w["requests"] for w in ws)
            / sum(w["requests"] for w in ws),
        }
    windows = [w for ws in checks["windows"].values() for w in ws.values()]
    sizes = [w["requests"] for w in windows]
    per_file = {len(ws) for ws in checks["windows"].values()}
    if len(per_file) != 1:
        raise ValueError("the wording assumes the same number of windows per file")
    replaced = sum(w["replaced"] for w in windows)
    cpu = sum(
        sum(p["cpu_s"] for p in w["policies"].values())
        for c in ALL for w in evaluation("window", c.id)["windows"].values()) / 3600
    estimate = checks["compute_estimate_60_minutes"]["cpu_hours_confirmatory"]
    loads_2023 = [read(ROOT / f"results/test/{c.id}.json")["test_split"]["load"] for c in PRIMARY]
    for v in lengths.values():
        if max(v["short_2023"], v["short_2024"]) >= 0.5:
            raise ValueError("the wording assumes most requests are longer than 384 tokens")
        if abs(v["clipped_2024"] / v["clipped_2023"] - 1) >= 0.1:
            raise ValueError("the wording assumes clipped lengths within 10% of 2023")
    if not (conv["digest_matches"] and code["digest_matches"]):
        raise ValueError("digest mismatch")
    if conv["out_of_order_rows"] or code["out_of_order_rows"]:
        raise ValueError("rows out of order")
    return (
        f"- **Files.** Azure LLM inference trace 2024: conversation "
        f"{conv['requests']:,} requests ({conv['first_timestamp'][:10]} to "
        f"{conv['last_timestamp'][:10]}), code {code['requests']:,} requests "
        f"({code['first_timestamp'][:10]} to {code['last_timestamp'][:10]}). Both SHA-256 "
        f"match the digests GitHub gives; no row is out of time order; "
        f"{conv['exactly_repeated_rows'] + code['exactly_repeated_rows']} rows are exact "
        f"repeats.\n"
        f"- **Spike band** (ContextTokens 490-510, the region named when the conversation file "
        f"was withdrawn in 2024): {100 * spike['share_490_510']:.2f}% of conversation "
        f"requests, against {100 * spike['neighbour_mean_share']:.2f}% on average in the two "
        f"neighbouring bands (ratio {spike['ratio_to_neighbours']:.2f}) and "
        f"{100 * ref['share_490_510']:.3f}% in the 2023 conversation file. Neither stop rule "
        f"(above 5%, or above 10 times the neighbours) was triggered.\n"
        f"- **Request lengths.** In both years most requests are longer than the simulator's "
        f"maximum of 384 context tokens and are clipped to it: at most 384 tokens in "
        + "; ".join(f"{t} {100 * v['short_2024']:.1f}% in 2024, {100 * v['short_2023']:.1f}% "
                    f"in 2023" for t, v in lengths.items())
        + ". Mean clipped length, 2024 windows against the 2023 file: "
        + "; ".join(f"{t} {v['clipped_2024']:.0f} against {v['clipped_2023']:.0f} tokens"
                    for t, v in lengths.items())
        + ". The load definition counts every request at 384 tokens in both years, so the "
        f"work per request differs little between the years.\n"
        f"- **Windows.** The busiest and the quietest clock hour of each UTC day, "
        f"{per_file.pop()} per file, "
        f"{min(sizes):,} to {max(sizes):,} requests each ({replaced} replaced under the "
        f"2,000-request minimum). Each window is scaled to the nominal load by its own rate, "
        f"so the realised load equals the nominal load (the 2023 conversation test split "
        f"reached only {min(loads_2023):.2f} to {max(loads_2023):.2f}).\n"
        f"- **Compute.** Estimated before any simulation at {estimate:.1f} CPU-hours for the "
        f"confirmatory runs (limit {checks['cpu_hours_limit']:.0f}), so 60-minute windows "
        f"were used; the runs took {cpu:.1f} CPU-hours. "
        f"The planning estimate from file samples was "
        f"{plan['estimates'][0]['cpu_hours_confirmatory']:.1f}.\n"
    )


def primary() -> str:
    """Primary comparison and the answer."""
    complete()
    record = evaluation("window", PRIMARY_COMPARISON.id)
    best = record["best_rl_algorithm"]
    comparison = record["comparisons"][best]["all_windows"]
    latency = comparison["intervals"]["mean_latency_relative_difference"]
    rule = record["pooled"]["rule"]
    seeds = [record["pooled"][f"{best}_seed{s}"]["mean_latency_s"] for s in range(1, 6)]
    answer = ANSWER[latency["verdict"]]
    agree = Counter(
        evaluation("window", c.id)["comparisons"][evaluation("window", c.id)
                                                  ["best_rl_algorithm"]]["all_windows"]
        ["intervals"]["mean_latency_relative_difference"]["verdict"] for c in PRIMARY)
    requests = sum(w["requests"] for w in record["windows"].values())
    return (
        f"- Condition: {label(PRIMARY_COMPARISON)}; {len(record['windows'])} conversation windows, "
        f"{requests:,} requests, each window at realised load {PRIMARY_COMPARISON.load}.\n"
        f"- Frozen 2023 strongest rule: pooled mean latency {ms(rule['mean_latency_s'])} ms, "
        f"SLO misses {100 * rule['slo_violation_rate']:.2f}%.\n"
        f"- Frozen 2023 best RL: {best.upper()}; pooled mean latency of the five seeds: "
        f"{', '.join(ms(s) for s in seeds)} ms; {comparison['failed_seeds']} of {len(seeds)} "
        f"above twice the rule's.\n"
        f"- Mean latency, RL relative to the rule: **{pct(latency)}**.\n"
        f"- SLO violation rate, RL minus rule: "
        f"{pts(comparison['intervals']['slo_violation_difference_points'])}.\n"
        f"- Verdict on mean latency: **{METRIC[latency['verdict']]}**; condition verdict: "
        f"{verdict_text(comparison)}. Under Section 8 of the replication's pre-registration "
        f"this means **{answer}**.\n"
        f"- The six primary conditions, mean latency: "
        + ", ".join(f"{METRIC[k]} {v}" for k, v in sorted(agree.items())) + ".\n"
    )


def conditions_table() -> str:
    """All 16 conditions, pooled over the 14 windows, next to the 2023 test verdict."""
    complete()
    rows = []
    for c in ALL:
        record = evaluation("window", c.id)
        best = record["best_rl_algorithm"]
        comp = record["comparisons"][best]["all_windows"]
        rule = record["pooled"]["rule"]
        rl = np.mean([record["pooled"][f"{best}_seed{s}"]["mean_latency_s"] for s in range(1, 6)])
        old = test_2023(c.id)
        rows.append([
            label(c),
            f"{ms(rule['mean_latency_s'])} ms, {100 * rule['slo_violation_rate']:.1f}%",
            f"{best.upper()}: {ms(rl)} ms",
            pct(comp["intervals"]["mean_latency_relative_difference"]),
            pts(comp["intervals"]["slo_violation_difference_points"]),
            verdict_text(comp),
            str(comp["failed_seeds"]),
            f"{old['ratio_to_strongest_baseline']:.2f} / {comp['ratio_to_rule']:.2f}",
            verdict_text(old),
        ])
    return table(["Condition", "Rule: mean latency, SLO misses", "Best RL: mean of 5 seeds",
                  "Mean latency, RL vs rule [95% CI]", "SLO misses, RL vs rule [95% CI]",
                  "Verdict 2024", "Failed seeds (of 5)", "RL/rule ratio 2023 / 2024",
                  "Verdict 2023"], rows)


def summary_sentences() -> str:
    """Counts across the 16 conditions, both algorithms, peaks and troughs, windows."""
    complete()
    best_verdicts, other_verdicts = Counter(), Counter()
    window_counts, peak_trough = Counter(), {"peak_windows": Counter(), "trough_windows": Counter()}
    better_windows = []
    windows_per_condition = set()
    for c in ALL:
        record = evaluation("window", c.id)
        best = record["best_rl_algorithm"]
        other = next(a for a in record["comparisons"] if a != best)
        best_verdicts[record["comparisons"][best]["all_windows"]["verdict"]] += 1
        other_verdicts[record["comparisons"][other]["all_windows"]["verdict"]] += 1
        for kind in peak_trough:
            peak_trough[kind][record["comparisons"][best][kind]["intervals"]
                              ["mean_latency_relative_difference"]["verdict"]] += 1
        windows_per_condition.add(len(record["windows"]))
        for w, comp in record["comparisons"][best]["per_window"].items():
            v = comp["intervals"]["mean_latency_relative_difference"]["verdict"]
            window_counts[v] += 1
            if v == "rl_better":
                better_windows.append(f"{label(c)}, {w}")

    def counts(counter: Counter) -> str:
        return ", ".join(f"{(VERDICTS | METRIC)[k]} {v}" for k, v in sorted(counter.items()))

    if len(windows_per_condition) != 1:
        raise ValueError("conditions have different numbers of windows")
    text = (
        f"- **Best RL, all {len(ALL)} conditions (condition verdicts):** {counts(best_verdicts)}.\n"
        f"- **Other algorithm (secondary):** {counts(other_verdicts)}.\n"
        f"- **Peak windows pooled, best RL, mean latency:** {counts(peak_trough['peak_windows'])}"
        f"; **trough windows pooled:** {counts(peak_trough['trough_windows'])}.\n"
        f"- **Single windows** ({len(ALL)} conditions x {windows_per_condition.pop()} windows, "
        f"best RL, mean latency, same bootstrap within the window; secondary, uncorrected): "
        f"{counts(window_counts)}.\n"
    )
    if better_windows:
        text += ("- Windows where the interval lies entirely below zero: "
                 + "; ".join(better_windows) + ".\n")
    return text


def primary_windows() -> str:
    """Per-window results of the primary condition (secondary)."""
    complete()
    record = evaluation("window", PRIMARY_COMPARISON.id)
    best = record["best_rl_algorithm"]
    rows = []
    for w, info in record["windows"].items():
        comp = record["comparisons"][best]["per_window"][w]
        rule = info["policies"]["rule"]["metrics"]
        rl = np.mean([info["policies"][f"{best}_seed{s}"]["metrics"]["mean_latency_s"]
                      for s in range(1, 6)])
        rows.append([w[:10], info["kind"], f"{info['requests']:,}",
                     f"{info['busiest_minute_load']:.2f}", f"{ms(rule['mean_latency_s'])} ms",
                     f"{ms(rl)} ms", pct(comp["intervals"]["mean_latency_relative_difference"]),
                     METRIC[comp["intervals"]["mean_latency_relative_difference"]["verdict"]],
                     str(comp["failed_seeds"])])
    return table(["Day (UTC)", "Window", "Requests", "Busiest-minute load", "Rule",
                  f"{best.upper()} (mean of 5 seeds)", "Mean latency, RL vs rule [95% CI]",
                  "Interval", "Failed seeds"], rows)


def exploratory() -> str:
    """Week-scaled windows: intervals without verdicts."""
    complete()
    rows = []
    for c in ALL:
        record = evaluation("week", c.id)
        best = record["best_rl_algorithm"]
        comp = record["comparisons"][best]["all_windows"]
        loads = [w["realised_load"] for w in record["windows"].values()]
        over = sum(load >= 1 for load in loads)
        rows.append([label(c), f"{min(loads):.2f} to {max(loads):.2f}", str(over),
                     f"{ms(record['pooled']['rule']['mean_latency_s'])} ms",
                     f"{comp['ratio_to_rule']:.2f}",
                     pct(comp["intervals"]["mean_latency_relative_difference"]),
                     pts(comp["intervals"]["slo_violation_difference_points"]),
                     str(comp["failed_seeds"])])
    text = table(["Condition", "Realised load of the windows", "Windows at load >= 1",
                  "Rule: pooled mean latency", "Best RL / rule",
                  "Mean latency, RL vs rule [95% CI]", "SLO misses, RL vs rule [95% CI]",
                  "Failed seeds"], rows)
    for c in ALL:
        record = evaluation("week", c.id)
        best = record["best_rl_algorithm"]
        comp = record["comparisons"][best]["all_windows"]
        if comp["intervals"]["mean_latency_relative_difference"]["high"] >= 0:
            continue
        heavy = [w for w, info in record["windows"].items() if info["realised_load"] >= 1]

        def mean_batch(policy: str, ws: list[str] = heavy, rec: dict = record) -> str:
            n = sum(rec["windows"][w]["requests"] for w in ws)
            stages = zip(*(rec["windows"][w]["policies"][policy]["batches_per_stage"]
                           for w in ws), strict=True)
            return "/".join(f"{n / sum(b):.1f}" for b in stages)

        seeds = [f"{best}_seed{s}" for s in range(1, 6)]
        text += (
            f"\n- **{label(c)}: the interval lies entirely below zero.** Per seed, pooled mean "
            f"latency over the rule's: "
            + ", ".join(f"{r:.2f}" for r in comp["per_seed_ratio_to_rule"])
            + f". In the {len(heavy)} windows at realised load >= 1, the mean batch size is "
            f"{mean_batch('rule')} for the frozen rule and "
            + ", ".join(mean_batch(p) for p in seeds)
            + f" for the {len(seeds)} {best.upper()} seeds. These windows lie outside the "
            f"loads at which the rules were tuned and the policies trained.\n")
    return text


def rounding_flips() -> list[str]:
    """Verdicts that rest on a bound within 1e-12 of zero.

    When every drawn seed equals the rule in every drawn block, the
    difference is exactly zero, but averaging identical seed values leaves a
    rounding residue of about 1e-16 whose sign can decide the verdict. Lists
    the confirmatory intervals whose verdict would differ with that bound
    set to exactly zero.
    """
    margins = {"mean_latency_relative_difference": LATENCY_MARGIN,
               "slo_violation_difference_points": SLO_MARGIN_POINTS}
    out = []
    for c in ALL:
        record = evaluation("window", c.id)
        for algorithm, comps in record["comparisons"].items():
            subsets = {k: comps[k] for k in ("all_windows", "peak_windows", "trough_windows")}
            subsets |= {f"window {w}": v for w, v in comps["per_window"].items()}
            for subset, comp in subsets.items():
                for metric, margin in margins.items():
                    entry = comp["intervals"][metric]
                    low, high = (0.0 if 0 < abs(b) < 1e-12 else b
                                 for b in (entry["low"], entry["high"]))
                    exact = classify(low, high, margin)
                    if exact != entry["verdict"]:
                        out.append(f"{label(c)}, {algorithm.upper()}, "
                                   f"{subset.replace('_', ' ')}, "
                                   f"{metric.split('_')[0]} {metric.split('_')[1]}: "
                                   f"{METRIC[entry['verdict']]} as computed, "
                                   f"{METRIC[exact]} with the bound at zero")
    return out


def comparison_2023() -> str:
    """Condition verdicts of the best RL, 2024 pooled windows against the 2023 test split."""
    complete()
    same, changed = 0, []
    for c in ALL:
        new = evaluation("window", c.id)
        new = new["comparisons"][new["best_rl_algorithm"]]["all_windows"]
        old = test_2023(c.id)
        if new["verdict"] == old["verdict"]:
            same += 1
        else:
            changed.append(f"{label(c)} ({VERDICTS[old['verdict']]} in 2023, "
                           f"{VERDICTS[new['verdict']]} in 2024)")
    pooled = [evaluation("window", c.id)["comparisons"][a]["all_windows"]["verdict"]
              for c in ALL for a in evaluation("window", c.id)["comparisons"]]
    better = sum(v in ("rl_better", "trade_off") for v in pooled)
    text = (f"- **Against 2023:** the condition verdict of the best RL is the same in {same} of "
            f"{len(ALL)} conditions. Changed: " + ("; ".join(changed) or "none") + ".\n"
            f"- Pooled comparisons ({len(ALL)} conditions, both algorithms, {len(pooled)} in all) "
            f"in which RL is better or a trade-off: {better}.\n")
    flips = rounding_flips()
    if flips:
        text += (
            "- **Rounding check (added after the results were seen).** When every drawn seed "
            "equals the rule in every drawn block, the difference is exactly zero, but "
            "averaging the identical seed values leaves a residue of about 1e-16 whose sign "
            "the verdict rule then reads. The verdicts above are reported as computed under "
            "the pre-registered rule; these would differ with that bound at exactly zero: "
            + "; ".join(flips) + ".\n")
    return text


def posthoc_cap() -> str:
    """Post-hoc check of Deviation 2: frozen rule, cap-32 rule and the best RL."""
    record = read(REP / "posthoc/cap32.json")
    expected = [c.id for c in ALL if c.id in record["checked"] + record["not_checked_pipeline"]]
    below = [c.id for c in ALL if best_latency("week", c.id)["high"] < 0]
    if expected != below:
        raise ValueError("the post-hoc check does not cover every interval below zero")
    text = (
        "**Post-hoc check (added after the results were seen; replication pre-registration, "
        "Deviation 2; exploratory, no verdict).** Every week-scaled condition whose interval "
        "lies entirely below zero, single-stage only, was simulated again on the same windows "
        "with the frozen rule, the same family's rule with the largest cap (greedy, cap "
        f"{MAX_BATCH}) and the five frozen seeds. Checked: "
        + (", ".join(label(BY_ID[c]) for c in record["checked"]) or "none")
        + "; pipeline conditions not checked: "
        + (", ".join(label(BY_ID[c]) for c in record["not_checked_pipeline"]) or "none")
        + ".\n")
    for cid in record["checked"]:
        info = record["conditions"][cid]
        if "errors" in info:
            raise ValueError(f"{cid}: failed post-hoc runs")
        if not info["reruns_identical_to_stored_runs"]:
            raise ValueError(f"{cid}: re-runs differ from the stored runs")
        best = read(ROOT / f"results/selection/{cid}.json")["best_rl_algorithm"]
        cap = f"greedy_cap{MAX_BATCH}"
        frozen = ", ".join(f"{k} {v}" for k, v in info["frozen_rule"][0].items()
                           if k != "family")
        names = ["rule", cap] + [f"{best}_seed{s}" for s in range(1, 6)]
        shown = {"rule": f"frozen rule ({info['frozen_rule'][0]['family']}, {frozen})",
                 cap: f"greedy, cap {MAX_BATCH}"} | {
                     f"{best}_seed{s}": f"{best.upper()} seed {s}" for s in range(1, 6)}
        rule_mean = info["pooled_mean_latency_s"]["rule"]
        cap_mean = info["pooled_mean_latency_s"][cap]
        rows = [[shown[n], f"{ms(info['pooled_mean_latency_s'][n])} ms",
                 f"{info['pooled_mean_latency_s'][n] / rule_mean:.3f}",
                 f"{info['pooled_mean_latency_s'][n] / cap_mean:.3f}",
                 f"{info['mean_batch_size_at_load_1_or_more'][n]:.1f}",
                 f"{info['mean_batch_size_below_load_1'][n]:.2f}"] for n in names]
        vs_cap = info["rl_vs_cap_rule"]["mean_latency_relative_difference"]
        text += (
            f"\n{label(BY_ID[cid])}, {info['windows']} week-scaled windows, "
            f"{len(info['windows_at_load_1_or_more'])} of them at realised load >= 1. The re-runs "
            f"of the frozen rule and of the seeds equal the stored runs exactly.\n\n"
            + table(["Policy", "Pooled mean latency", "Over frozen rule",
                     f"Over cap-{MAX_BATCH} rule", "Mean batch size, windows at load >= 1",
                     "Mean batch size, other windows"], rows)
            + f"\n- Cap-{MAX_BATCH} rule against the frozen rule: "
            f"{pct(info['cap_rule_vs_frozen_rule']['mean_latency_relative_difference'])}.\n"
            f"- {best.upper()} (five seeds) against the frozen rule: "
            f"{pct(info['rl_vs_frozen_rule']['mean_latency_relative_difference'])}.\n"
            f"- {best.upper()} (five seeds) against the cap-{MAX_BATCH} rule: "
            f"**{pct(vs_cap)}**. " + cap_reading(vs_cap) + "\n")
    return text


def cap_reading(entry: dict[str, float]) -> str:
    if entry["low"] > 0:
        return (f"The advantage over the frozen rule disappears with cap {MAX_BATCH} and "
                f"reverses: it came from the frozen rule's cap, and the cap-{MAX_BATCH} rule "
                f"does better than the learned policy.")
    if entry["high"] < 0:
        return f"The advantage remains with cap {MAX_BATCH}."
    return f"With cap {MAX_BATCH} the interval includes zero; the advantage is not shown."


def conclusion_replication() -> str:
    """Conclusion paragraph on the 2024 replication (follows the 2023 paragraphs)."""
    complete()
    checks = read(REP / "data_checks.json")
    record = evaluation("window", PRIMARY_COMPARISON.id)
    best = record["best_rl_algorithm"]
    latency = record["comparisons"][best]["all_windows"]["intervals"][
        "mean_latency_relative_difference"]
    answer = ANSWER[latency["verdict"]]
    primary_verdicts = Counter(best_latency("window", c.id)["verdict"] for c in PRIMARY)
    agree = sum(v for k, v in primary_verdicts.items() if ANSWER[k] == answer)
    pooled = [evaluation("window", c.id)["comparisons"][a]["all_windows"]["verdict"]
              for c in ALL for a in evaluation("window", c.id)["comparisons"]]
    better = sum(v in ("rl_better", "trade_off") for v in pooled)
    windows = {len(ws) for ws in checks["windows"].values()}.pop()
    days = {len({n[:10] for n in ws}) for ws in checks["windows"].values()}.pop()
    if answer != "replicated" or better:
        raise ValueError("the paragraph assumes a replicated primary result and no RL win")
    text = (
        f"**Replication on 2024 data.** A separate pre-registered replication evaluated the "
        f"frozen policies and rules, without retraining or retuning, on {windows} one-hour "
        f"windows per file, spread over {days} days of the 2024 trace, each scaled to its "
        f"nominal load. The primary comparison was **replicated**: {best.upper()}'s mean latency "
        f"relative to the rule, pooled over the windows, was {pct(latency)} "
        f"(\"{METRIC[latency['verdict']]}\"), and {agree} of the {len(PRIMARY)} primary "
        f"conditions agree. In none of the {len(pooled)} pooled comparisons ({len(ALL)} "
        f"conditions, both algorithms) was RL better or a trade-off."
    )
    cap = read(REP / "posthoc/cap32.json")
    exceptions = cap["checked"] + cap["not_checked_pipeline"]
    if cap["not_checked_pipeline"] or len(exceptions) > 1:
        raise ValueError("the paragraph assumes at most one exploratory exception, checked")
    for cid in cap["checked"]:
        info = cap["conditions"][cid]
        alg = evaluation("week", cid)["best_rl_algorithm"]
        seeds = info["per_seed_over_frozen_rule"]
        helped = [i for i, r in enumerate(seeds) if r < 0.99]
        if any(abs(seeds[i] - 1) > 0.01 for i in range(len(seeds)) if i not in helped):
            raise ValueError("the paragraph assumes the other seeds match the frozen rule")
        batch = info["mean_batch_size_at_load_1_or_more"]
        helped_batch = [batch[f"{alg}_seed{i + 1}"] for i in helped]
        vs_cap = info["rl_vs_cap_rule"]["mean_latency_relative_difference"]
        if vs_cap["low"] <= 0:
            raise ValueError("the paragraph assumes the advantage reverses with cap 32")
        text += (
            f" The one exception is exploratory: with the windows scaled by the whole week's "
            f"rate, {label(BY_ID[cid])} gave {pct(best_latency('week', cid))} "
            f"for {alg.upper()}, entirely from {len(helped)} of {len(seeds)} seeds that used "
            f"batches of {min(helped_batch):.1f} on average in the "
            f"{len(info['windows_at_load_1_or_more'])} windows above load 1, where the frozen "
            f"rule's cap is {info['frozen_rule'][0]['cap']}. Against the same rule family with "
            f"cap {MAX_BATCH} (post-hoc), {alg.upper()} was {pct(vs_cap)}: the advantage came "
            f"from the frozen rule's cap of {info['frozen_rule'][0]['cap']}, and a rule of the "
            f"same family with cap {MAX_BATCH} does better than {alg.upper()}."
        )
    return text + "\n"


def readme_replication() -> str:
    """One sentence for the README."""
    complete()
    record = evaluation("window", PRIMARY_COMPARISON.id)
    best = record["best_rl_algorithm"]
    latency = record["comparisons"][best]["all_windows"]["intervals"][
        "mean_latency_relative_difference"]
    pooled = [evaluation("window", c.id)["comparisons"][a]["all_windows"]["verdict"]
              for c in ALL for a in evaluation("window", c.id)["comparisons"]]
    better = sum(v in ("rl_better", "trade_off") for v in pooled)
    cap = read(REP / "posthoc/cap32.json")
    if ANSWER[latency["verdict"]] != "replicated" or better or len(cap["checked"]) != 1:
        raise ValueError("the sentence assumes a replicated result, no RL win, one exception")
    vs_cap = cap["conditions"][cap["checked"][0]]["rl_vs_cap_rule"][
        "mean_latency_relative_difference"]
    if vs_cap["low"] <= 0:
        raise ValueError("the sentence assumes the exception reverses with cap 32")
    return (
        f"**2024 replication.** A separate pre-registered replication on one week of the 2024 "
        f"trace reproduced the primary result ({best.upper()} against the rule {pct(latency)}, "
        f"\"{METRIC[latency['verdict']]}\"); RL was better in none of {len(pooled)} pooled "
        f"comparisons, and the one exploratory exception reversed against the same rule family "
        f"with cap {MAX_BATCH}. Details in [REPORT.md](REPORT.md).\n"
    )


RENDERERS = {
    "report-replication-data": data,
    "report-replication-primary": primary,
    "report-replication-table": conditions_table,
    "report-replication-summary": summary_sentences,
    "report-replication-vs-2023": comparison_2023,
    "report-replication-windows": primary_windows,
    "report-replication-exploratory": exploratory,
    "report-replication-posthoc-cap": posthoc_cap,
    "report-conclusion-replication": conclusion_replication,
    "readme-replication": readme_replication,
}
