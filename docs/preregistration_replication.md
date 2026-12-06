# Pre-registration: replication on the Azure LLM inference trace 2024

Status: **approved by the repository owner on 2026-12-05.** When this
commit was made, no policy or rule had been simulated on any 2024 data and
the full 2024 files had not been downloaded. This commit is the reference
point; nothing above "Deviations" is edited after it.

This is a separate study from [preregistration.md](preregistration.md). It
reuses that study's frozen policies, rule parameters, simulator, load
definition, metrics and decision rules, and changes only the data and how
the data is scaled to a load level. Every difference is listed in Section 9
with its reason.

## 1. Question

Do the policies and rule parameters frozen in the 2023 study give the same
answer on a different week of arrivals? Specifically: on the 2024 trace,
does the learned policy still fail to beat the tuned rule, and does that
still hold at realised loads of 0.7 and 0.9?

The 2023 test split reached realised loads of only 0.35 to 0.63 at nominal
0.5 to 0.9 (conversation trace), so the registered result never put the
system under the loads its labels named. Closing that gap is the second
purpose of this replication.

## 2. What has been looked at so far

- The dataset page and the GitHub release metadata (file names and sizes).
- The first and last 64 KB of each 2024 file, fetched with HTTP range
  requests: the header, the first and last timestamps, and roughly 1,600
  rows from the first and the last minute of each file. They were used only
  for the header, the timestamp format, the bytes per row and the time span
  (Section 10.1). No token count or arrival pattern in them was analysed.
- On the 2023 data only: the simulation cost per request of every frozen
  policy and rule (Section 10.1) and the share of 2023 requests in the
  spike band (Section 3.4).
- No 2024 data has been simulated with any policy or rule.

## 3. Data

### 3.1 Sources (status checked on 2026-12-05)

| | Conversation (primary) | Code (secondary) |
|---|---|---|
| File | `AzureLLMInferenceTrace_conv_1week.csv` | `AzureLLMInferenceTrace_code_1week.csv` |
| Where | GitHub release `dataset-llm-2024` of Azure/AzurePublicDataset | same |
| Download | `https://github.com/Azure/AzurePublicDataset/releases/download/dataset-llm-2024/AzureLLMInferenceTrace_conv_1week.csv` | `https://github.com/Azure/AzurePublicDataset/releases/download/dataset-llm-2024/AzureLLMInferenceTrace_code_1week.csv` |
| Size | 1,135,195,393 bytes | 691,989,454 bytes |
| SHA-256 given by GitHub | `a0cc9b969a9bbf0fd811802cbf4323edd3a209ace791e3799ad4f9207f213941` | `71de5c55cbc35f8f1ed0b6b7806b4cd1e9764b0058469725a6aac98023a1448f` |
| Fields | `TIMESTAMP` (UTC, microseconds, `+00:00` suffix), `ContextTokens`, `GeneratedTokens` | same |
| Time span | 2024-05-12 00:00 to 2024-05-18 23:59 UTC (7 days) | 2024-05-10 00:00 to 2024-05-16 23:59 UTC (7 days) |
| Requests | about 27 million (from bytes per row in the samples; exact count after download) | about 17 million (same) |
| Licence | CC-BY 4.0; cite Stojkovic et al., DynamoLLM, HPCA 2025 | same |

The dataset page says the collection ran from 10 to 19 May 2024; the two
files cover different seven-day stretches inside it. Both assets were last
updated on 2026-06-02 (when the files moved from Azure Blob storage to the
GitHub release). After download, the SHA-256 of each file is computed and
committed with the data checks; if it differs from the digest above, work
stops and the owner is asked.

**History of the conversation file.** It was removed from the dataset page
on 2024-09-28 with the note "We need to investigate the spikes at around 500
input tokens" and listed again on 2024-12-03. Neither the commit that
re-listed it nor the page says whether the file was changed or the spikes
explained. Section 3.4 deals with this.

**Fallback (not used unless Section 3.4 rules out the conversation file):**
BurstGPT (HPMLL/BurstGPT, release v2.0, CC-BY 4.0), about 5.3 million rows
per 110-121 days. Its timestamps are whole seconds and its mean rate is
about 0.5 requests per second, so compressing it to a load level would turn
many requests into exact ties. It would need its own pre-registration; it is
not an equivalent of the Azure trace.

### 3.2 Which file feeds which condition

As in 2023: the eight `conv` conditions use the 2024 conversation file and
the eight `code` conditions use the 2024 code file.

### 3.3 Preprocessing, identical to 2023

- A request's arrival time is its `TIMESTAMP` in seconds, measured from the
  start of its evaluation window (Section 4).
- A request's length is `min(ContextTokens, 384)`, applied by the
  simulator's processing-time model exactly as in 2023 (decision D7).
  `GeneratedTokens` is not used.
- No request is removed, merged or re-ordered. If the file is not sorted by
  time, the evaluation stops and the owner is asked; nothing is sorted
  silently.

Two engineering changes are needed and change no number for the 2023 data:
the loader must accept the `+00:00` suffix, and a 27-million-row file must
be read window by window instead of whole. They are made in their own
commit after this document (Section 10), with a test that loads both 2023
files through the new path and requires arrays identical to the current
loader's.

### 3.4 Data checks, fixed in advance

Run on the full files after download and committed before any simulation:

- request count, first and last timestamp per file; number of
  out-of-order and of exactly repeated rows;
- per evaluation window: request count, mean rate, busiest-minute rate,
  share of requests with `ContextTokens` at most 384, and mean
  `min(ContextTokens, 384)`;
- **spike band**, for each whole file: the share of requests with
  `ContextTokens` from 490 to 510 inclusive (the region named when the
  conversation file was withdrawn), and, to show whether it stands out from
  its surroundings, the shares in the neighbouring bands 469-489 and
  511-531.

The spike-band shares of the conversation file are **always reported**,
whether or not they cross the threshold below, next to the same shares in
the 2023 conversation file as the reference. That reference is computed
now, from the 2023 file only (`results/replication/plan.json`, field
`spike_reference_2023`): 0.057% of the 19,366 requests of 2023 lie in
490-510 (0.134% in 469-489, 0.046% in 511-531). The 2023 code file's shares
are recorded there too.

Rule: the data is used as published, unless either of the following holds
for the 2024 conversation file, in which case work stops and the owner is
asked before any simulation whether to proceed:

- more than 5% of its requests have `ContextTokens` from 490 to 510
  (such requests would then be a large part of the arrivals); or
- the share in 490-510 is more than 10 times the mean of the shares in the
  two neighbouring bands, 469-489 and 511-531 (a spike that stands out from
  its surroundings, whatever its absolute size).

The check reads token counts and timestamps only.

## 4. Evaluation windows

The 2023 study cut one trace into train, dev and test by time. Here nothing
is trained, tuned or selected, so every window is evaluation data.

For each file and each of its seven UTC calendar days, from request counts
alone:

- the **peak window**: the clock hour (UTC, `hh:00` to `hh+1:00`) of that
  day with the most requests;
- the **trough window**: the clock hour of that day with the fewest
  requests.

Ties go to the earlier hour. That gives 14 windows per file, 7 peak and 7
trough.

**Minimum size.** Every window must hold at least 2,000 requests (the 2023
conversation test split had 2,871, and each window is cut into 20 blocks).
A trough window below the minimum is replaced by the hour of the same day
with the next-fewest requests, and so on, until one has at least 2,000; a
peak window below the minimum is replaced by the hour with the next-most
requests in the same way, which can only happen if no hour of that day
reaches the minimum. The peak and trough windows of a day are always
different hours. If no eligible hour remains, work stops and the owner
is asked before any simulation. At the mean rates estimated from the samples (about
160,000 and 100,000 requests per hour) no replacement is expected, but the
rule is fixed now.

**Window length: 60 minutes, unless the compute rule switches to 30.**
After download and before any simulation, the CPU time of the confirmatory
evaluation (Section 10.1) is recomputed with the actual request counts of
the selected 60-minute windows and the per-request costs already recorded
in `results/replication/plan.json`. If it exceeds **48 CPU-hours**, every
window becomes 30 minutes, and the owner is told before any simulation
starts: the clock half-hour (`hh:00` or `hh:30`) of the
day with the most, or the fewest, requests, with the same tie rule and the
same 2,000-request minimum. This uses request counts and the 2023 timing
only, never a simulation result. The estimate from the samples is 21.3
CPU-hours, so 60 minutes is expected.

The window list, with each window's request count, and the recomputed
estimate are produced by a script and committed with the data checks
before any simulation.

Why peak and trough hours: they differ in burstiness and in the mix of
request lengths, which is what the policies see once every window is scaled
to the same mean load (Section 5).

## 5. Load levels

### 5.1 Load definition, as in 2023 (decision D9)

Nominal loads 0.3, 0.5, 0.7 and 0.9. For a window W of length T seconds
(the whole clock window, idle time included) holding n requests:

    realised load(W) = (n / T) / capacity

- **Capacity** is computed exactly as in 2023 (`load.capacity_rps`): the
  throughput of the slowest stage of the condition's scenario running
  back-to-back batches of the largest allowed size (32) with every request
  at the reference length of 384 tokens, using the frozen processing-time
  model (the T4 parameters of the 2023 study).
- **No token distribution enters the load.** In 2023 the processing time
  used for capacity was that of the reference length 384, not the mean over
  any trace's token counts, and the same holds here: neither the 2023 nor
  the 2024 token distribution is used. As in 2023, the work actually offered
  is therefore lower than the nominal load whenever requests are shorter
  than 384 tokens; the share of requests at or below 384 and the mean
  `min(ContextTokens, 384)` of every window are reported (Section 3.4) so
  that this can be compared with 2023.
- **Busiest-minute load**, as in 2023: the realised load times the ratio of
  the busiest 60-second slice's rate to the window's mean rate, slices
  measured on the unscaled clock.

### 5.2 Scaling a window to a load level (confirmatory)

**Each window is time-scaled by its own mean arrival rate:** factor =
(offered load of the unscaled window) / (nominal load), applied to every
timestamp of the window. Its realised load then equals the nominal load,
which guarantees realised loads of 0.7 and 0.9. This is the scaling of the
2023 overload stress test (Deviation 3 of the 2023 pre-registration). It
uses only arrival counts, never a policy's outcome.

This is the one difference from the 2023 load definition: there, the factor
came from the train split and was applied to test. Section 9 gives the
reason.

### 5.3 Week-scaled windows (exploratory, no verdict)

**Exploratory, not part of any verdict or of the answer in Section 8.** For
each file, one factor for the whole week: factor = (offered load of the
whole file, from its first to just after its last request) / (nominal
load), applied to the same 14 windows. Peak windows then run above the
nominal load and trough windows below it, as the trace's own load swings
would have it; at nominal 0.9 some peak windows may exceed load 1, where no
policy is stable, and they are still simulated and reported. Each window's
realised and busiest-minute loads are reported. Results are shown as
intervals computed the same way as the confirmatory ones, without verdict
labels, in a section marked exploratory.

## 6. What is frozen

Nothing below is re-tuned, re-trained or re-selected.

- **Rules:** for each condition, the strongest rule chosen on the 2023 dev
  split, with its per-stage parameters (`results/baselines/<condition>.json`,
  field `strongest.config`).
- **Learned policies:** for each condition, both algorithms, seeds 1 to 5,
  with the checkpoints selected on the 2023 dev split
  (`artifacts/models/<condition>/<algorithm>_seed<seed>.zip`): 160
  checkpoints.
- **Best RL algorithm per condition:** as chosen on the 2023 dev split
  (`results/selection/<condition>.json`).
- **Simulator, observation, action mapping, SLOs, processing-time
  parameters, load definition:** the code at the commit that approves this
  document.

`results/replication/freeze_manifest.json` (written by
`scripts/replication_freeze.py`) lists the rule configuration, the best
algorithm and the SHA-256 of every checkpoint, and records that each one
reproduces its recorded 2023 test mean latency exactly.

**Publication of the checkpoints.** The checkpoints are not tracked in git
(they are under `artifacts/`). After this document is pushed, the 160
checkpoint files are published unchanged as a GitHub release of this
repository, tagged on the approving commit, with a `SHA256SUMS` file
(one line per checkpoint, checkable with `shasum -a 256 -c`) whose hashes
match the freeze manifest. The release notes state that these are the
policies used in the original study: the checkpoints selected on the 2023
dev split that produced the results in `results/test/`, byte for byte, and
that no 2024 data was used to make or choose them. The files contain no
paths, user names or host names (checked: the pickled objects hold no file
paths, and `system_info.txt` holds only OS and library versions).

## 7. Evaluation and statistics (as in the 2023 study, Section 8)

- Each frozen policy and each rule is simulated once over each window,
  continuously, starting from an empty system (the simulator is
  deterministic).
- Each window is cut into 20 consecutive blocks of equal request count;
  each request belongs to the block it arrived in.
- **Stratified paired block bootstrap**, 10,000 resamples, fixed random
  seed. In every resample: within each window separately, draw its 20
  blocks with replacement (the same blocks for the learned policy and the
  rule); for the learned policy, draw its five seeds with replacement once
  per resample (the same draw for every window, since a seed is one
  policy); pool the requests of all drawn blocks of all windows of the
  file; compute the metric. Stratifying by window keeps every window's
  share of the pooled data fixed, so the pooled mean is request-weighted
  and peak windows, which hold more requests, weigh more than trough
  windows. Per-window results show both.
- Metrics, as in 2023: mean latency (relative difference, learned minus
  rule, over the rule) and SLO violation rate (difference in points),
  primary SLO. Also reported, without decision rules: P50/P95/P99,
  tight-SLO violations, mean batch size, per-seed means, the number of
  failed seeds (Deviation 3 definition).
- 95% percentile intervals; verdict per metric and per condition exactly as
  in the 2023 pre-registration, Section 8 (RL better / RL worse / equivalent
  within +/-5% or +/-1 point / inconclusive).

## 8. Primary comparison and how the question is answered

**One primary comparison:** pipeline, `conv`, load 0.7, mean latency of the
14 conversation windows pooled (Section 7), the best RL algorithm of 2023
(PPO) against the 2023 strongest rule, with the stratified block bootstrap
and the 2023 verdict rule. It keeps its 2023 role: it was the primary
comparison there.

- **Replicated** if its verdict is "RL worse" or "equivalent": the learned
  policy does not beat the tuned rule on the new data either.
- **Not replicated** if its verdict is "RL better".
- **Cannot tell** if it is "inconclusive".

As in 2023, the answer is qualified by how many of the six primary
conditions agree.

All other comparisons are secondary and reported uncorrected: the other 15
conditions; the other algorithm; the SLO metric; **each window separately**
(14 per condition, same bootstrap within the window); peak windows and
trough windows pooled separately; each condition at loads 0.7 and 0.9 as the
direct answer to the load gap. None of them enters the primary verdict.
With this many comparisons some intervals may exclude zero by chance; a
single secondary "RL better" does not overturn the answer, and every one is
reported. The week-scaled analysis (Section 5.3) is exploratory and carries
no verdict.

## 9. Differences from the 2023 pre-registration, with reasons

1. **No train or dev split.** Nothing is trained, tuned or selected, so all
   data is evaluation data.
2. **Load scaling factor from each window's own rate**, not from a train
   split (Section 5.2). The definition of load and capacity is unchanged;
   only the period the factor is computed on differs. There is no train
   split here, and computing the factor on another period is what left the
   2023 test lighter than its nominal load.
3. **Several windows instead of one contiguous test split,** pooled for the
   primary comparison with a bootstrap stratified by window. This keeps
   each window's share of the pooled data fixed, as one contiguous split's
   blocks would be; per-window results are secondary.
4. **Window choice and minimum size** (Section 4) have no 2023
   counterpart; they are fixed from request counts before any simulation.
5. **Window length set by a compute rule** (60 minutes, or 30 if the
   estimate exceeds 48 CPU-hours), fixed before any result exists.
6. **Different data:** another year, another week, and the two files cover
   different days.
7. **Memorisation check (2023 Section 10) and ablations (Section 11) are
   not repeated:** no policy is trained on 2024 data, and the ablations
   would need new training. The 2023 test ratio is reported next to the new
   ratio for every condition.
8. **Week-scaled analysis added** (Section 5.3), exploratory, to show the
   policies under the trace's own load swings, which per-window scaling
   removes.
9. **Spike-band check** (Section 3.4) on the conversation file, because of
   the file's withdrawal history.
10. **Loader changes** (Section 3.3), which leave the 2023 data unchanged.

Same as 2023: conditions, scenarios, nominal loads, load and capacity
definition, rule families, frozen policies, metrics, blocks, bootstrap
resampling of blocks and seeds, verdict rules, primary comparison, five
seeds per algorithm.

## 10. Procedure

### 10.1 Compute estimate (done before approval)

`scripts/replication_plan.py` wrote `results/replication/plan.json`. It
measured the CPU time per request of every frozen policy and every rule on
its own condition's 2023 test split, one thread, and assumed every window
holds its file's mean hourly request count (estimated from the file size
and the bytes per row of the samples). The confirmatory evaluation is 2,464
window simulations: 16 conditions x 11 policies (10 checkpoints and the
rule) x 14 windows.

| Window length | Requests per file (conv / code) | Confirmatory | With week-scaled exploratory |
|---|---|---|---|
| 60 minutes | about 2.28 M / 1.40 M | 21.3 CPU-hours | 42.7 CPU-hours |
| 30 minutes | about 1.14 M / 0.70 M | 10.7 CPU-hours | 21.3 CPU-hours |

Caveats: peak hours hold more requests than the mean hour and trough hours
fewer, which the estimate cannot see; and the per-request cost ranges from
about 2 microseconds (rules) to about 1.8 milliseconds (learned pipeline
policies that wait often), so it may differ at the higher realised loads. This is why the 48-hour rule (Section 4) is applied
to the estimate recomputed with the real window counts.

### 10.2 Order of work

1. This document is approved by the owner. It is committed **on its own**,
   together only with the files it cites as already existing
   (`scripts/replication_freeze.py`, `results/replication/freeze_manifest.json`,
   `scripts/replication_plan.py`, `results/replication/plan.json`), and
   pushed. The public commit time is the evidence that everything below
   came after it.
2. The frozen checkpoints are published as a GitHub release tagged on that
   commit (Section 6).
3. The loader changes and their test (Section 3.3) are committed as a
   separate commit after it.
4. Only then are the two files downloaded (on a workstation or a compute
   node, never a login node) from the addresses in Section 3.1. Their
   SHA-256, the data checks, the spike-band shares, the window list and the
   recomputed compute estimate (Sections 3.1, 3.4, 4) are produced by a
   script and committed. No simulation yet. If any stop rule is triggered
   (a digest that does not match, either spike-band rule, a window that
   cannot reach 2,000 requests, an estimate above 48 CPU-hours), work stops
   here until the owner decides.
5. One script simulates every frozen policy and rule on every window, once,
   writes the commit hash it ran from, and refuses to overwrite an existing
   result.
6. A new section of `REPORT.md` is generated from those files.

If a run fails or a policy does badly, it is still reported. Nothing is
changed after results exist; later changes go to "Deviations" below.

## 11. Points settled by the owner (2026-12-05)

1. Window length 60 minutes, with the 48-CPU-hour rule for 30 minutes.
2. Frozen checkpoints published as a GitHub release with a SHA-256 list.
3. The 5% spike-band threshold kept, joined by a second stop rule (more
   than 10 times the neighbouring bands); the shares always reported, with
   2023 as the reference.
4. Week-scaled analysis added as exploratory, outside every verdict.
5. Download addresses, sizes and GitHub digests written down; SHA-256
   computed after download and committed with the data checks.
6. The four files cited as existing are committed with this document.

## Deviations

Both entries were made after every confirmatory and exploratory run of
Section 10.2 had finished and its results had been seen. Requested by the
repository owner. Neither changes a registered rule, a registered result, a
frozen policy or rule, or any file under `results/` written before them.

### Deviation 1 (2026-12-06): rounding check on verdicts

**Added after the results were seen.** When every seed drawn in a resample
equals the rule in every drawn block, the difference in that resample is
exactly zero, but averaging the identical seed values leaves a rounding
residue of the order of 1e-16 whose sign the verdict rule (Section 7) then
reads. The report lists every confirmatory interval whose verdict would
differ if a bound within 1e-12 of zero were exactly zero. **The verdicts are
reported as computed under the registered rule; the rule is not changed.**
The check is computed by `scripts/report_replication.py` from the
evaluation files.

### Deviation 2 (2026-12-06): post-hoc check with the rule's cap raised to 32

**Added after the results were seen; exploratory, no verdict.** In the
week-scaled analysis (Section 5.3) the best RL's interval in one condition
lies entirely below zero, in windows above load 1 where the frozen rule's
batch cap lies below the largest batch size. To see whether the advantage
comes from the cap, every week-scaled condition whose interval lies
entirely below zero, single-stage only, is simulated again on the same
windows with the frozen 2023 rule, the same family's rule with the largest
cap (greedy, cap 32, a point of the registered 2023 grid that was not
selected on dev) and the five frozen seeds of the best RL algorithm. The
frozen rule and the seeds are re-run and must equal the stored runs
exactly. Intervals use the stratified paired block bootstrap of Section 7
without verdicts. The cap-32 rule is not tuned and does not replace the
frozen rule anywhere. Script: `scripts/replication_posthoc_cap.py`; results:
`results/replication/posthoc/cap32.json`.
