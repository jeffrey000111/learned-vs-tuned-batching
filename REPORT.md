# Report: learned versus rule-based batching for inference serving

**Question.** Under real arrival patterns, when does a learned batching
policy beat a well-tuned rule?

**Scope.** Arrival times are replayed from a production LLM-service trace,
but the processing-time model describes whole-batch inference of an
encoder-type service (embedding, classification, re-ranking). It does not
represent the continuous, token-level batching used to serve generative LLMs.
Everything below is simulation.

## Conclusion

<!-- BEGIN GENERATED: report-conclusion -->
**Single stage.** With one server the learned policy never beat the tuned rule: in 8 single-stage conditions the pre-registered verdict was "no difference" 6 times and "RL worse" 2 times, and on the conversation trace the best learned policy reproduced the rule "never wait" almost exactly (largest difference in mean latency 0.0%).

**Pipeline.** In the three-stage pipeline the pre-registered primary comparison (conv, load 0.7, mean latency, PPO against the strongest rule) found the learned policy **worse**: +399.2% [+0.5, +947.8] on the test split. The cause is unstable training rather than a uniformly bad policy: 2 of 5 seeds failed (test mean latency above 2x the rule's), while the other 3 were within 0.8% of the rule. Over all 8 pipeline conditions the verdict was "RL worse" 7 times and "no difference" once. **In none of the 16 conditions was the learned policy better than the tuned rule.**

**Scope and data limits.** Arrival times come from about 1 hour of one day of an LLM-service trace; the test split is lighter than its nominal load (realised load 0.63 at nominal 0.9 on the conversation trace) and the code trace's test split has only 751 requests; the processing-time model describes whole-batch inference of an encoder model and is a linear extrapolation above batch size 8. The result is for DQN and PPO with a budget of 300,000 decisions per run.
<!-- END GENERATED: report-conclusion -->

<!-- BEGIN GENERATED: report-conclusion-replication -->
**Replication on 2024 data.** A separate pre-registered replication evaluated the frozen policies and rules, without retraining or retuning, on 14 one-hour windows per file, spread over 7 days of the 2024 trace, each scaled to its nominal load. The primary comparison was **replicated**: PPO's mean latency relative to the rule, pooled over the windows, was +233.1% [+2.5, +606.4] ("RL worse"), and 6 of the 6 primary conditions agree. In none of the 32 pooled comparisons (16 conditions, both algorithms) was RL better or a trade-off. The one exception is exploratory: with the windows scaled by the whole week's rate, single, conv, load 0.7 gave -8.8% [-18.0, -0.0] for PPO, entirely from 2 of 5 seeds that used batches of 31.9 on average in the 4 windows above load 1, where the frozen rule's cap is 16. Against the same rule family with cap 32 (post-hoc), PPO was +17.0% [+5.6, +28.7]: the advantage came from the frozen rule's cap of 16, and a rule of the same family with cap 32 does better than PPO.
<!-- END GENERATED: report-conclusion-replication -->

## Setup

- **Simulator.** Discrete-event; a server is occupied while it processes a
  batch; latency is queueing plus processing. Batch time is
  `fixed + per_token x batch_size x longest_sequence`, fitted to published
  BERT measurements ([docs/decisions.md](docs/decisions.md), D7, D8).
- **Load.** Arrival rate divided by the capacity of the slowest stage at the
  largest batch. A load level is reached by compressing the trace's time
  axis with one factor computed on the train split (D9).
- **Rules.** Never wait (greedy, with a cap); wait for a full batch with a
  maximum delay; threshold (serve everything once k requests wait, with a
  maximum delay); and, for the pipeline, a threshold rule that also holds
  back while the next stage is backed up. All parameters are grid-searched
  on the dev split, per condition and per stage.
- **Learned policies.** DQN and PPO from Stable-Baselines3. Actions: wait,
  or dispatch at most 1, 2, 4, 8, 16 or 32 requests. The reward is minus the
  time integral of the number of requests in the system, so the return is
  the total latency. One policy per condition, five seeds, checkpoint chosen
  on dev.
- **Statistics.** Paired block bootstrap over request blocks and seeds, 95%
  intervals, verdicts defined in advance
  ([docs/preregistration.md](docs/preregistration.md)).

<!-- BEGIN GENERATED: report-setup -->
Trace splits (by time, before load scaling):

| Trace | Split | Requests | Minutes | Requests/s |
|---|---|---|---|---|
| conv | train | 12,340 | 35.0 | 5.87 |
| conv | dev | 4,155 | 11.7 | 5.93 |
| conv | test | 2,871 | 11.7 | 4.10 |
| code | train | 6,521 | 34.4 | 3.16 |
| code | dev | 1,547 | 11.5 | 2.25 |
| code | test | 751 | 11.5 | 1.09 |

Scenarios:

| Scenario | Stages | Capacity (requests/s) | Primary SLO (ms) | Tight SLO (ms) |
|---|---|---|---|---|
| single | one BERT-base server | 116.5 | 550 | 160 |
| pipeline | illustrative 3-stage pipeline: BERT-base, BERT-large, BERT-base | 40.6 | 2674 | 726 |
<!-- END GENERATED: report-setup -->

## Pre-registered results

The protocol was fixed and published before any policy was run on a test
split. Three deviations are recorded in the pre-registration: the reward was
re-expressed in a different unit after the first tuning round collapsed to
"always wait" (Deviation 1), a training-sufficiency check was added
(Deviation 2), and the exploratory analyses further below were added after
the primary test results had been seen (Deviation 3).

### Primary comparison

<!-- BEGIN GENERATED: report-primary-comparison -->
- Condition: pipeline, conv, load 0.7; test split of 2,871 requests.
- Strongest rule (chosen on dev): greedy(cap 1) / greedy(cap 16) / greedy(cap 2); test mean latency 119 ms.
- Best RL (chosen on dev): PPO; test mean latency of the five seeds: 796, 119, 1817, 120, 120 ms (average 595 ms).
- Mean latency, RL relative to the rule: **+399.2% [+0.5, +947.8]**.
- SLO violation rate, RL minus rule: +0.72 pt [+0.00, +2.52].
- Pre-registered verdict: **RL worse**.
<!-- END GENERATED: report-primary-comparison -->

### Primary conditions

Negative differences favour the learned policy. An interval entirely above
zero is "RL worse"; one containing zero is "no difference", marked
"equivalent" if it lies within +/-5% and "inconclusive" otherwise.

<!-- BEGIN GENERATED: report-primary-table -->
| Condition | Realised test load (busiest minute) | Strongest rule: mean latency, SLO misses | Best RL: mean of 5 seeds | Mean latency, RL vs rule [95% CI] | SLO misses, RL vs rule [95% CI] | Verdict |
|---|---|---|---|---|---|---|
| single, conv, load 0.5 | 0.35 (0.39) | 25.2 ms, 0.0% | PPO: 25.2 ms | +0.0% [-0.0, +0.0] | +0.00 pt [+0.00, +0.00] | no difference (equivalent) |
| single, conv, load 0.7 | 0.49 (0.54) | 33.5 ms, 0.0% | PPO: 33.5 ms | +0.0% [-0.0, +0.0] | +0.00 pt [+0.00, +0.00] | no difference (equivalent) |
| single, conv, load 0.9 | 0.63 (0.69) | 48.0 ms, 0.0% | PPO: 48.0 ms | +0.0% [-0.0, +0.0] | +0.00 pt [+0.00, +0.00] | no difference (equivalent) |
| pipeline, conv, load 0.5 | 0.35 (0.39) | 94.1 ms, 0.0% | DQN: 97.7 ms | +3.8% [+1.3, +9.7] | +0.02 pt [+0.00, +0.13] | RL worse |
| pipeline, conv, load 0.7 | 0.49 (0.54) | 119 ms, 0.0% | PPO: 595 ms | +399.2% [+0.5, +947.8] | +0.72 pt [+0.00, +2.52] | RL worse |
| pipeline, conv, load 0.9 | 0.63 (0.69) | 163 ms, 0.0% | PPO: 636 ms | +289.8% [-0.7, +887.9] | +10.16 pt [+0.00, +31.46] | no difference (inconclusive) |
<!-- END GENERATED: report-primary-table -->

### Secondary conditions

These cannot upgrade or downgrade the answer (pre-registration, Section 4).
The code trace is so bursty and its test split so small that it separates
policies poorly.

<!-- BEGIN GENERATED: report-secondary-table -->
| Condition | Realised test load (busiest minute) | Strongest rule: mean latency, SLO misses | Best RL: mean of 5 seeds | Mean latency, RL vs rule [95% CI] | SLO misses, RL vs rule [95% CI] | Verdict |
|---|---|---|---|---|---|---|
| single, conv, load 0.3 | 0.21 (0.23) | 19.6 ms, 0.0% | PPO: 19.6 ms | +0.0% [-0.1, +0.1] | +0.00 pt [+0.00, +0.00] | no difference (equivalent) |
| pipeline, conv, load 0.3 | 0.21 (0.23) | 78.8 ms, 0.0% | DQN: 79.6 ms | +1.0% [+0.6, +1.6] | +0.00 pt [+0.00, +0.00] | RL worse |
| single, code, load 0.3 | 0.10 (0.25) | 176 ms, 5.7% | PPO: 180 ms | +2.4% [-0.5, +6.0] | +1.76 pt [+0.00, +5.21] | no difference (inconclusive) |
| single, code, load 0.5 | 0.17 (0.42) | 309 ms, 17.6% | PPO: 359 ms | +16.0% [-0.1, +39.4] | +3.30 pt [+0.00, +10.07] | no difference (inconclusive) |
| single, code, load 0.7 | 0.24 (0.59) | 399 ms, 20.0% | PPO: 531 ms | +33.1% [+8.6, +63.3] | +15.47 pt [+3.13, +32.40] | RL worse |
| single, code, load 0.9 | 0.31 (0.75) | 515 ms, 32.6% | PPO: 667 ms | +29.4% [+7.6, +57.2] | +12.76 pt [+2.57, +25.86] | RL worse |
| pipeline, code, load 0.3 | 0.10 (0.25) | 535 ms, 0.0% | PPO: 560 ms | +4.7% [+1.6, +8.9] | +0.03 pt [+0.00, +0.16] | RL worse |
| pipeline, code, load 0.5 | 0.17 (0.42) | 928 ms, 10.3% | PPO: 1302 ms | +40.4% [+9.7, +84.5] | +7.83 pt [+0.21, +20.05] | RL worse |
| pipeline, code, load 0.7 | 0.24 (0.59) | 1198 ms, 13.7% | PPO: 2243 ms | +87.2% [+19.9, +224.4] | +16.40 pt [+0.64, +43.44] | RL worse |
| pipeline, code, load 0.9 | 0.31 (0.75) | 1479 ms, 14.8% | PPO: 2543 ms | +71.9% [+30.8, +130.1] | +23.12 pt [+8.33, +41.28] | RL worse |
<!-- END GENERATED: report-secondary-table -->

### Both algorithms (secondary)

<!-- BEGIN GENERATED: report-both-algorithms -->
| Condition | Best RL (by dev) | PPO vs rule | DQN vs rule |
|---|---|---|---|
| single, conv, load 0.5 | PPO | +0.0% [-0.0, +0.0], no difference (equivalent) | +0.8% [+0.0, +3.0], no difference (equivalent) |
| single, conv, load 0.7 | PPO | +0.0% [-0.0, +0.0], no difference (equivalent) | +3.1% [+0.7, +7.2], RL worse |
| single, conv, load 0.9 | PPO | +0.0% [-0.0, +0.0], no difference (equivalent) | +549.0% [+38.3, +1573.7], RL worse |
| pipeline, conv, load 0.5 | DQN | +167.2% [+0.9, +363.9], RL worse | +3.8% [+1.3, +9.7], RL worse |
| pipeline, conv, load 0.7 | PPO | +399.2% [+0.5, +947.8], RL worse | +174.4% [+2.0, +521.2], RL worse |
| pipeline, conv, load 0.9 | PPO | +289.8% [-0.7, +887.9], no difference (inconclusive) | +1433.7% [+193.9, +2786.8], RL worse |
| single, conv, load 0.3 | PPO | +0.0% [-0.1, +0.1], no difference (equivalent) | +0.0% [-0.0, +0.1], no difference (equivalent) |
| pipeline, conv, load 0.3 | DQN | +327.7% [+158.5, +434.1], RL worse | +1.0% [+0.6, +1.6], RL worse |
| single, code, load 0.3 | PPO | +2.4% [-0.5, +6.0], no difference (inconclusive) | +87.3% [+43.4, +112.1], RL worse |
| single, code, load 0.5 | PPO | +16.0% [-0.1, +39.4], no difference (inconclusive) | +142.7% [+119.8, +190.6], RL worse |
| single, code, load 0.7 | PPO | +33.1% [+8.6, +63.3], RL worse | +176.5% [+136.8, +250.5], RL worse |
| single, code, load 0.9 | PPO | +29.4% [+7.6, +57.2], RL worse | +139.8% [+120.3, +171.4], RL worse |
| pipeline, code, load 0.3 | PPO | +4.7% [+1.6, +8.9], RL worse | +181.5% [+118.8, +248.5], RL worse |
| pipeline, code, load 0.5 | PPO | +40.4% [+9.7, +84.5], RL worse | +105.3% [+73.0, +148.2], RL worse |
| pipeline, code, load 0.7 | PPO | +87.2% [+19.9, +224.4], RL worse | +121.3% [+92.6, +161.0], RL worse |
| pipeline, code, load 0.9 | PPO | +71.9% [+30.8, +130.1], RL worse | +132.8% [+94.3, +182.4], RL worse |
<!-- END GENERATED: report-both-algorithms -->

### Strongest rule per condition

Chosen on dev. `wait Nx` is a maximum queue delay of N single-request
processing times; the per-family columns are the best dev mean latency (ms)
with the same parameters at every stage.

<!-- BEGIN GENERATED: report-baselines -->
| Condition | Strongest rule (per stage) | Dev mean (ms) | Best greedy | Best full-batch | Best threshold | Best downstream-aware |
|---|---|---|---|---|---|---|
| single, conv, load 0.5 | greedy(cap 8) | 34.6 | 34.6 | 39.9 | 34.6 | n/a |
| single, conv, load 0.7 | greedy(cap 16) | 70.8 | 70.8 | 73.9 | 70.9 | n/a |
| single, conv, load 0.9 | greedy(cap 32) | 326 | 326 | 328 | 326 | n/a |
| pipeline, conv, load 0.5 | downstream(k 1, wait 8x, hold 2) / greedy(cap 4) / greedy(cap 1) | 120 | 122 | 148 | 123 | 121 |
| pipeline, conv, load 0.7 | greedy(cap 1) / greedy(cap 16) / greedy(cap 2) | 230 | 237 | 269 | 238 | 237 |
| pipeline, conv, load 0.9 | downstream(k 1, wait 4x, hold 16) / downstream(k 1, wait 1x, hold 2) / greedy(cap 4) | 1016 | 1052 | 1073 | 1052 | 1052 |
| single, conv, load 0.3 | greedy(cap 4) | 22.6 | 22.6 | 24.7 | 22.6 | n/a |
| pipeline, conv, load 0.3 | downstream(k 1, wait 2x, hold 1) / greedy(cap 2) / greedy(cap 1) | 86.2 | 86.6 | 86.6 | 87.6 | 86.7 |
| single, code, load 0.3 | greedy(cap 16) | 246 | 246 | 250 | 260 | n/a |
| single, code, load 0.5 | greedy(cap 16) | 480 | 480 | 481 | 500 | n/a |
| single, code, load 0.7 | greedy(cap 16) | 642 | 642 | 644 | 668 | n/a |
| single, code, load 0.9 | greedy(cap 32) | 860 | 860 | 863 | 860 | n/a |
| pipeline, code, load 0.3 | greedy(cap 2) / greedy(cap 8) / greedy(cap 2) | 753 | 763 | 793 | 882 | 865 |
| pipeline, code, load 0.5 | greedy(cap 1) / greedy(cap 8) / greedy(cap 2) | 1429 | 1446 | 1467 | 1610 | 1591 |
| pipeline, code, load 0.7 | greedy(cap 2) / greedy(cap 8) / greedy(cap 2) | 1923 | 1940 | 1956 | 2137 | 2119 |
| pipeline, code, load 0.9 | greedy(cap 2) / greedy(cap 16) / greedy(cap 4) | 2547 | 2586 | 2601 | 2722 | 2708 |
<!-- END GENERATED: report-baselines -->

### Training-sufficiency check

<!-- BEGIN GENERATED: report-sufficiency -->
- Budget 300,000 decisions: selected tuning configurations reached PPO 235 ms, DQN 235 ms on dev; the untuned rule "GreedyBatch(32) at every stage" reached 238 ms. Ratio of the better algorithm 0.99 against a threshold of 1.5: **passed**.
- Escalation of the training budget: **not triggered**.
<!-- END GENERATED: report-sufficiency -->

### Memorisation check

Ratio of mean latency, best RL over strongest rule, on each split. A train
ratio more than 0.10 below the dev ratio is flagged.

<!-- BEGIN GENERATED: report-memorisation -->
| Condition | Best RL | Train ratio | Dev ratio | Test ratio | Possible overfitting |
|---|---|---|---|---|---|
| single, conv, load 0.5 | PPO | 1.000 | 1.000 | 1.000 | no |
| single, conv, load 0.7 | PPO | 0.995 | 1.000 | 1.000 | no |
| single, conv, load 0.9 | PPO | 1.276 | 1.188 | 1.000 | no |
| pipeline, conv, load 0.5 | DQN | 1.013 | 1.029 | 1.038 | no |
| pipeline, conv, load 0.7 | PPO | 4.015 | 3.954 | 4.992 | no |
| pipeline, conv, load 0.9 | PPO | 1.928 | 3.081 | 3.898 | flagged |
| single, conv, load 0.3 | PPO | 1.002 | 1.000 | 1.000 | no |
| pipeline, conv, load 0.3 | DQN | 1.006 | 1.012 | 1.010 | no |
| single, code, load 0.3 | PPO | 1.109 | 1.029 | 1.024 | no |
| single, code, load 0.5 | PPO | 1.259 | 1.173 | 1.160 | no |
| single, code, load 0.7 | PPO | 1.573 | 1.408 | 1.331 | no |
| single, code, load 0.9 | PPO | 3.714 | 2.314 | 1.294 | no |
| pipeline, code, load 0.3 | PPO | 1.084 | 1.055 | 1.047 | no |
| pipeline, code, load 0.5 | PPO | 1.555 | 1.378 | 1.404 | no |
| pipeline, code, load 0.7 | PPO | 2.101 | 1.737 | 1.872 | no |
| pipeline, code, load 0.9 | PPO | 2.729 | 2.123 | 1.719 | no |
<!-- END GENERATED: report-memorisation -->

### Learning curves

![Learning curves, primary conditions](results/rl/learning_curves_primary.png)

![Learning curves, secondary conditions](results/rl/learning_curves_secondary.png)

### Ablations (exploratory, pre-registered)

Conversation trace, load 0.7, both scenarios, five seeds each. Load and
burstiness are covered by the tables above.

<!-- BEGIN GENERATED: report-ablations -->
| Variant | Condition | Algorithm | Rule (ms) | RL per seed (ms) | Mean latency, RL vs rule [95% CI] | SLO misses, RL vs rule [95% CI] | Verdict |
|---|---|---|---|---|---|---|---|
| main experiment | single, conv, load 0.7 | PPO | 33.5 | 33.5 / 33.5 / 33.5 / 33.5 / 33.5 | +0.0% [-0.0, +0.0] | +0.00 pt [+0.00, +0.00] | no difference (equivalent) |
| main experiment | pipeline, conv, load 0.7 | PPO | 119 | 796 / 119 / 1817 / 120 / 120 | +399.2% [+0.5, +947.8] | +0.72 pt [+0.00, +2.52] | RL worse |
| reward + SLO penalty 10 | single, conv, load 0.7 | PPO | 33.5 | 33.5 / 33.5 / 33.5 / 33.5 / 33.5 | +0.0% [-0.0, +0.0] | +0.00 pt [+0.00, +0.00] | no difference (equivalent) |
| reward + SLO penalty 10 | pipeline, conv, load 0.7 | PPO | 119 | 119 / 120 / 120 / 120 / 1188 | +179.9% [+0.2, +546.3] | +0.01 pt [+0.00, +0.04] | RL worse |
| reward + SLO penalty 100 | single, conv, load 0.7 | PPO | 33.5 | 33.6 / 33.5 / 33.5 / 33.5 / 33.6 | +0.1% [+0.0, +0.3] | +0.00 pt [+0.00, +0.00] | no difference (equivalent) |
| reward + SLO penalty 100 | pipeline, conv, load 0.7 | PPO | 119 | 808 / 119 / 125 / 120 / 120 | +116.9% [+0.4, +376.0] | +0.04 pt [+0.00, +0.21] | RL worse |
| state without arrival rate | single, conv, load 0.7 | PPO | 33.5 | 33.5 / 33.5 / 33.5 / 33.5 / 33.5 | +0.0% [-0.0, +0.0] | +0.00 pt [+0.00, +0.00] | no difference (equivalent) |
| state without arrival rate | pipeline, conv, load 0.7 | PPO | 119 | 120 / 119 / 119 / 476 / 119 | +60.1% [-0.3, +181.8] | +0.00 pt [+0.00, +0.00] | no difference (inconclusive) |
| fixed sequence length 128 (rules re-tuned) | single-len128, conv, load 0.7 | PPO | 25.6 | 25.6 / 25.6 / 25.6 / 25.6 / 25.6 | -0.1% [-1.3, +1.1] | +0.00 pt [+0.00, +0.00] | no difference (equivalent) |
| fixed sequence length 128 (rules re-tuned) | pipeline-len128, conv, load 0.7 | PPO | 91.6 | 96.1 / 148 / 90.3 / 838 / 90.3 | +175.7% [-0.2, +498.8] | +6.97 pt [+0.00, +21.09] | no difference (inconclusive) |
| main policies scored under the tight SLO | single, conv, load 0.7 | PPO | 33.5 | 33.5 / 33.5 / 33.5 / 33.5 / 33.5 | +0.0% [-0.0, +0.0] | +0.00 pt [+0.00, +0.00] | no difference (equivalent) |
| main policies scored under the tight SLO | pipeline, conv, load 0.7 | PPO | 119 | 796 / 119 / 1817 / 120 / 120 | +399.2% [+0.5, +947.8] | +33.79 pt [+0.00, +72.32] | RL worse |
<!-- END GENERATED: report-ablations -->

## Post-hoc, exploratory analyses (added after the primary test results were seen)

Nothing in this section was planned before the primary test results were
known, and nothing in it changes a verdict above.

### Per-seed results and the best seed by dev

A seed counts as failed if its test mean latency is more than twice the
strongest rule's. "Best seed by dev" is what one would deploy after training
five seeds and keeping the one that did best on dev.

<!-- BEGIN GENERATED: report-posthoc-seeds -->
| Condition | Rule (ms) | Best RL | Test mean latency per seed (ms) | Mean | Median | Failed seeds | Best seed by dev vs rule [95% CI] |
|---|---|---|---|---|---|---|---|
| single, conv, load 0.5 | 25.2 | PPO | 25.2 / 25.2 / 25.2 / 25.2 / 25.2 | 25.2 | 25.2 | 0 of 5 | +0.0% [+0.0, +0.0], no difference (equivalent) |
| single, conv, load 0.7 | 33.5 | PPO | 33.5 / 33.5 / 33.5 / 33.5 / 33.5 | 33.5 | 33.5 | 0 of 5 | +0.0% [+0.0, +0.0], no difference (equivalent) |
| single, conv, load 0.9 | 48.0 | PPO | 48.0 / 48.0 / 48.0 / 48.0 / 48.0 | 48.0 | 48.0 | 0 of 5 | +0.0% [+0.0, +0.0], no difference (equivalent) |
| pipeline, conv, load 0.5 | 94.1 | DQN | 95.2 / 95.7 / 103 / 95.3 / 98.8 | 97.7 | 95.7 | 0 of 5 | +1.7% [+1.0, +2.6], RL worse |
| pipeline, conv, load 0.7 | 119 | PPO | 796 / 119 / 1817 / 120 / 120 | 595 | 120 | 2 of 5 | +0.7% [+0.5, +0.9], RL worse |
| pipeline, conv, load 0.9 | 163 | PPO | 162 / 163 / 171 / 2524 / 162 | 636 | 163 | 1 of 5 | -0.3% [-0.9, +0.2], no difference (equivalent) |
| single, conv, load 0.3 | 19.6 | PPO | 19.6 / 19.6 / 19.6 / 19.6 / 19.6 | 19.6 | 19.6 | 0 of 5 | -0.0% [-0.1, +0.1], no difference (equivalent) |
| pipeline, conv, load 0.3 | 78.8 | DQN | 79.2 / 79.5 / 79.6 / 79.8 / 79.9 | 79.6 | 79.6 | 0 of 5 | +0.5% [+0.3, +0.7], RL worse |
| single, code, load 0.3 | 176 | PPO | 175 / 177 / 178 / 178 / 190 | 180 | 178 | 0 of 5 | -0.4% [-1.1, +0.0], no difference (equivalent) |
| single, code, load 0.5 | 309 | PPO | 494 / 326 / 310 / 353 / 311 | 359 | 326 | 0 of 5 | +0.2% [+0.0, +0.6], no difference (equivalent) |
| single, code, load 0.7 | 399 | PPO | 690 / 405 / 646 / 472 / 441 | 531 | 472 | 0 of 5 | +1.6% [-1.6, +3.6], no difference (equivalent) |
| single, code, load 0.9 | 515 | PPO | 923 / 662 / 577 / 522 / 651 | 667 | 651 | 0 of 5 | +1.3% [-4.7, +5.6], no difference (inconclusive) |
| pipeline, code, load 0.3 | 535 | PPO | 544 / 546 / 580 / 581 / 547 | 560 | 547 | 0 of 5 | +2.0% [+0.2, +5.1], RL worse |
| pipeline, code, load 0.5 | 928 | PPO | 974 / 1429 / 990 / 1172 / 1944 | 1302 | 1172 | 1 of 5 | +5.0% [+1.1, +7.0], RL worse |
| pipeline, code, load 0.7 | 1198 | PPO | 1405 / 1667 / 1427 / 5136 / 1579 | 2243 | 1579 | 1 of 5 | +19.1% [+12.8, +30.4], RL worse |
| pipeline, code, load 0.9 | 1479 | PPO | 2734 / 2182 / 1779 / 1983 / 4035 | 2543 | 2182 | 1 of 5 | +34.1% [+23.8, +45.9], RL worse |
<!-- END GENERATED: report-posthoc-seeds -->

### Overload stress test

The test split re-scaled by its own arrival rate so that its realised load
equals the nominal load. Every policy and every rule parameter is frozen;
nothing is retrained or re-selected.

<!-- BEGIN GENERATED: report-posthoc-stress -->
| Condition | Registered test load | Stress-test load | Rule (ms) | RL per seed (ms) | Failed seeds | 5-seed average vs rule [95% CI] | Best seed by dev vs rule [95% CI] |
|---|---|---|---|---|---|---|---|
| single, conv, load 0.7 | 0.49 | 0.70 | 60.1 | 60.1 / 60.1 / 60.1 / 60.1 / 60.1 | 0 of 5 | +0.0% [-0.0, +0.0] | +0.0% [+0.0, +0.0] |
| single, conv, load 0.9 | 0.63 | 0.90 | 164 | 168 / 164 / 273 / 168 / 178 | 0 of 5 | +15.8% [+0.2, +46.4] | +0.0% [+0.0, +0.0] |
| pipeline, conv, load 0.7 | 0.49 | 0.70 | 200 | 744 / 203 / 2638 / 203 / 203 | 2 of 5 | +299.6% [+1.6, +775.9] | +1.8% [+1.7, +2.0] |
| pipeline, conv, load 0.9 | 0.63 | 0.90 | 515 | 540 / 537 / 753 / 6781 / 1583 | 2 of 5 | +295.7% [+12.8, +786.7] | +4.2% [+2.8, +5.3] |
<!-- END GENERATED: report-posthoc-stress -->

### Cost

<!-- BEGIN GENERATED: report-posthoc-cost -->
| Item | Seconds |
|---|---|
| Rule grid search on dev, 16 conditions | 862 |
| RL hyper-parameter tuning, 8 runs | 947 |
| RL training, 16 conditions x 2 algorithms x 5 seeds | 17,488 |
| RL total | 18,436 |
| Discarded first tuning round (reward before Deviation 1) | 1,028 |

RL tuning plus training took 21 times as long as the rule search (wall-clock seconds per process, measured with up to six processes in parallel, on one laptop CPU).
<!-- END GENERATED: report-posthoc-cost -->

### Why some seeds fail

Added after all test evaluations (pre-registration, Deviation 5, part 1;
[docs/decisions.md](docs/decisions.md), D19). It covers the conditions where
at least one seed of the best RL algorithm failed (test mean latency above
twice the strongest rule's). Each seed was re-trained with its registered
settings to log training; the frozen policies themselves were not changed.

<!-- BEGIN GENERATED: report-seed-failures-findings -->
**Where the latency builds up.** The strongest rules almost never wait (at most 0.25% of the decisions at any stage on test). For each failed seed, the stage whose queueing delay exceeds the rule's most (rule in brackets):

| Condition | Seed | Stage | Mean queueing delay (ms) | Decisions that wait | Mean batch size | Waits overridden after a full SLO |
|---|---|---|---|---|---|---|
| pipeline, conv, load 0.7 | 1 | 3 | 684 (2.4) | 83% (0%) | 1.0 (1.3) | 0 |
| pipeline, conv, load 0.7 | 3 | 1 | 945 (3.6) | 95% (0%) | 3.5 (1.0) | 0 |
| pipeline, conv, load 0.9 | 4 | 3 | 1661 (2.5) | 99% (0%) | 25.2 (1.7) | 57 |
| pipeline, code, load 0.5 | 5 | 2 | 1509 (497) | 28% (0%) | 1.2 (4.0) | 3 |
| pipeline, code, load 0.7 | 4 | 2 | 2542 (739) | 64% (0%) | 1.6 (5.8) | 10 |
| pipeline, code, load 0.9 | 5 | 1 | 1855 (275) | 76% (0%) | 1.5 (1.7) | 4 |

5 of the 6 failed seeds wait on more than 50% of the decisions at some stage, and the queue at that stage grows while the other stages stay close to the rule's. Waiting is not specific to failed seeds: 5 of the 19 normal seeds also wait on more than 50% of the decisions at some stage without failing.

**When in training.** Most failed seeds were bad from the first checkpoint on: 5 of 6 had all ten checkpoints above twice the rule's dev mean latency, so dev selection had no good checkpoint to keep (1 normal seed(s) also had none, yet stayed within twice the rule on the lighter test split). Normal seeds were also unstable: 18 of 19 had at least one checkpoint above twice the rule on dev, and came out normal because dev selection kept their best checkpoint. Over all 250 checkpoints, those that wait on more than 90% of the decisions at some stage had a median dev latency of 4.8 times the rule's, the others 2.3 times.

**Could it be seen before test?** The dev mean latency put every failed seed above every normal seed of its condition in 5 of 5 conditions; the train mean latency did so in 4; the training reward over the last 30,000 decisions in 0. A screen "dev mean latency above twice the rule's" flagged 6 seeds, 5 of the 6 failed ones. The training reward is measured on short episodes with random starts and backlogs and did not separate the failed seeds; a full simulation of the dev split did, although a fixed threshold of twice the rule's dev latency missed 1 failed seed(s) and flagged 1 normal one(s).

**Train k seeds, keep the best on dev.** With k = 3 or more, no subset of seeds in any of the 16 conditions kept a failed seed (with k = 2, only pipeline, conv, load 0.7 could). It removes failures but does not make the learned policy better than the rule: with k = 5 the kept seed's test mean latency is 1.00 to 1.34 times the rule's. The cost is k training runs of 87 to 129 s each.
<!-- END GENERATED: report-seed-failures-findings -->

![Training reward and dev latency over training](results/posthoc/seed_failures/training.png)

![Queue length per stage on the test split](results/posthoc/seed_failures/queues_test.png)

![Train k seeds and keep the best on dev](results/posthoc/seed_failures/best_of_k.png)

<!-- BEGIN GENERATED: report-seed-failures -->
**Reproduction.** All 25 re-trained runs reproduced the recorded runs exactly (dev curve, selected checkpoint, train and dev metrics, test mean latency), and the frozen policies reproduced their recorded test results.

Training and what was visible before test (ratios are to the strongest rule):

| Condition | Seed | Test | Dev ratio | Train ratio | Reward per decision, last 30k decisions | Selected checkpoint | Checkpoints above 2x rule on dev |
|---|---|---|---|---|---|---|---|
| pipeline, conv, load 0.7 | 1 | **failed** | 3.37 | 2.89 | -0.002 | 270k | 10 of 10 (first 30k) |
| pipeline, conv, load 0.7 | 2 | normal | 1.02 | 1.04 | -0.002 | 90k | 6 of 10 (first 150k) |
| pipeline, conv, load 0.7 | 3 | **failed** | 13.30 | 13.90 | -0.004 | 300k | 10 of 10 (first 30k) |
| pipeline, conv, load 0.7 | 4 | normal | 1.02 | 1.06 | -0.003 | 30k | 5 of 10 (first 150k) |
| pipeline, conv, load 0.7 | 5 | normal | 1.06 | 1.19 | -0.003 | 120k | 6 of 10 (first 150k) |
| pipeline, conv, load 0.9 | 1 | normal | 1.53 | 1.24 | -0.014 | 300k | 9 of 10 (first 30k) |
| pipeline, conv, load 0.9 | 2 | normal | 1.05 | 1.02 | -0.009 | 90k | 9 of 10 (first 30k) |
| pipeline, conv, load 0.9 | 3 | normal | 1.67 | 1.38 | -0.026 | 60k | 9 of 10 (first 30k) |
| pipeline, conv, load 0.9 | 4 | **failed** | 7.18 | 2.93 | -0.021 | 30k | 10 of 10 (first 30k) |
| pipeline, conv, load 0.9 | 5 | normal | 3.97 | 3.08 | -0.036 | 180k | 10 of 10 (first 30k) |
| pipeline, code, load 0.5 | 1 | normal | 1.09 | 1.12 | -0.039 | 120k | 2 of 10 (first 270k) |
| pipeline, code, load 0.5 | 2 | normal | 1.54 | 1.63 | -0.021 | 90k | 6 of 10 (first 150k) |
| pipeline, code, load 0.5 | 3 | normal | 1.13 | 1.41 | -0.025 | 150k | 3 of 10 (first 240k) |
| pipeline, code, load 0.5 | 4 | normal | 1.35 | 1.42 | -0.033 | 240k | 4 of 10 (first 30k) |
| pipeline, code, load 0.5 | 5 | **failed** | 1.78 | 2.20 | -0.032 | 30k | 8 of 10 (first 60k) |
| pipeline, code, load 0.7 | 1 | normal | 1.26 | 1.80 | -0.076 | 210k | 5 of 10 (first 30k) |
| pipeline, code, load 0.7 | 2 | normal | 1.33 | 1.40 | -0.065 | 30k | 4 of 10 (first 210k) |
| pipeline, code, load 0.7 | 3 | normal | 1.17 | 1.21 | -0.033 | 90k | 8 of 10 (first 30k) |
| pipeline, code, load 0.7 | 4 | **failed** | 3.69 | 4.86 | -0.027 | 90k | 10 of 10 (first 30k) |
| pipeline, code, load 0.7 | 5 | normal | 1.23 | 1.24 | -0.046 | 30k | 0 of 10 |
| pipeline, code, load 0.9 | 1 | normal | 1.93 | 2.73 | -0.032 | 30k | 9 of 10 (first 60k) |
| pipeline, code, load 0.9 | 2 | normal | 1.91 | 2.75 | -0.059 | 60k | 6 of 10 (first 30k) |
| pipeline, code, load 0.9 | 3 | normal | 1.87 | 2.77 | -0.033 | 90k | 9 of 10 (first 30k) |
| pipeline, code, load 0.9 | 4 | normal | 1.70 | 1.66 | -0.036 | 120k | 9 of 10 (first 30k) |
| pipeline, code, load 0.9 | 5 | **failed** | 3.21 | 3.74 | -0.034 | 120k | 10 of 10 (first 30k) |

Behaviour on the test split, per stage (stage 1 / 2 / 3):

| Condition | Policy | Mean latency (ms) | Mean batch size | Decisions that wait | Mean queueing delay (ms) | Longest queue |
|---|---|---|---|---|---|---|
| pipeline, conv, load 0.7 | rule | 119 | 1.0 / 1.4 / 1.3 | 0% / 0% / 0% | 3.6 / 20.8 / 2.4 | 5 / 9 / 7 |
| pipeline, conv, load 0.7 | seed 1 (failed) | 796 | 1.0 / 1.4 / 1.0 | 0% / 0% / 83% | 3.6 / 20.8 / 684 | 5 / 9 / 25 |
| pipeline, conv, load 0.7 | seed 2 | 119 | 1.0 / 1.4 / 1.0 | 0% / 0% / 0% | 2.6 / 20.1 / 6.6 | 4 / 8 / 7 |
| pipeline, conv, load 0.7 | seed 3 (failed) | 1817 | 3.5 / 3.5 / 3.9 | 95% / 0% / 95% | 945 / 48.1 / 636 | 54 / 12 / 40 |
| pipeline, conv, load 0.7 | seed 4 | 120 | 1.0 / 1.4 / 1.4 | 0% / 0% / 0% | 3.6 / 20.8 / 0.1 | 5 / 9 / 3 |
| pipeline, conv, load 0.7 | seed 5 | 120 | 1.0 / 1.4 / 1.4 | 0% / 0% / 0% | 2.5 / 20.0 / 0.1 | 3 / 8 / 2 |
| pipeline, conv, load 0.9 | rule | 163 | 1.1 / 1.8 / 1.7 | 0% / 0% / 0% | 3.3 / 33.0 / 2.5 | 4 / 10 / 6 |
| pipeline, conv, load 0.9 | seed 1 | 162 | 1.1 / 1.8 / 1.4 | 0% / 0% / 0% | 3.3 / 33.3 / 7.1 | 4 / 10 / 8 |
| pipeline, conv, load 0.9 | seed 2 | 163 | 1.0 / 1.8 / 1.0 | 0% / 0% / 0% | 5.4 / 33.9 / 13.1 | 6 / 10 / 9 |
| pipeline, conv, load 0.9 | seed 3 | 171 | 1.1 / 1.8 / 1.0 | 0% / 0% / 12% | 3.3 / 33.3 / 21.2 | 4 / 10 / 22 |
| pipeline, conv, load 0.9 | seed 4 (failed) | 2524 | 1.8 / 4.1 / 25.2 | 78% / 1% / 99% | 149 / 116 / 1661 | 30 / 28 / 96 |
| pipeline, conv, load 0.9 | seed 5 | 162 | 1.1 / 1.8 / 1.4 | 0% / 0% / 0% | 3.3 / 33.3 / 7.1 | 4 / 10 / 8 |
| pipeline, code, load 0.5 | rule | 928 | 1.0 / 4.0 / 1.8 | 0% / 0% / 0% | 197 / 497 / 26.9 | 74 / 99 / 6 |
| pipeline, code, load 0.5 | seed 1 | 974 | 2.1 / 3.0 / 2.8 | 0% / 0% / 0% | 21.7 / 756 / 1.5 | 23 / 136 / 4 |
| pipeline, code, load 0.5 | seed 2 | 1429 | 1.5 / 1.4 / 1.0 | 26% / 11% / 48% | 164 / 1113 / 58.7 | 74 / 132 / 16 |
| pipeline, code, load 0.5 | seed 3 | 990 | 2.0 / 2.9 / 1.8 | 49% / 0% / 16% | 265 / 544 / 19.5 | 72 / 83 / 16 |
| pipeline, code, load 0.5 | seed 4 | 1172 | 1.9 / 4.4 / 2.7 | 43% / 0% / 64% | 210 / 428 / 206 | 57 / 88 / 54 |
| pipeline, code, load 0.5 | seed 5 (failed) | 1944 | 1.0 / 1.2 / 1.2 | 0% / 28% / 10% | 197 / 1509 / 48.8 | 74 / 147 / 43 |
| pipeline, code, load 0.7 | rule | 1198 | 1.6 / 5.8 / 1.9 | 0% / 0% / 0% | 193 / 739 / 31.3 | 88 / 127 / 6 |
| pipeline, code, load 0.7 | seed 1 | 1405 | 2.2 / 2.9 / 1.1 | 0% / 43% / 0% | 113 / 1100 / 22.1 | 67 / 149 / 28 |
| pipeline, code, load 0.7 | seed 2 | 1667 | 1.7 / 2.5 / 2.5 | 22% / 15% / 18% | 268 / 1227 / 5.8 | 103 / 149 / 10 |
| pipeline, code, load 0.7 | seed 3 | 1427 | 2.6 / 3.5 / 3.5 | 54% / 0% / 0% | 181 / 1065 / 0.0 | 70 / 147 / 1 |
| pipeline, code, load 0.7 | seed 4 (failed) | 5136 | 1.7 / 1.6 / 1.6 | 73% / 64% / 90% | 1339 / 2542 / 792 | 205 / 162 / 63 |
| pipeline, code, load 0.7 | seed 5 | 1579 | 1.1 / 2.8 / 1.1 | 0% / 0% / 0% | 300 / 963 / 57.7 | 114 / 145 / 15 |
| pipeline, code, load 0.9 | rule | 1479 | 1.7 / 9.0 / 3.6 | 0% / 0% / 0% | 275 / 748 / 50.6 | 116 / 122 / 13 |
| pipeline, code, load 0.9 | seed 1 | 2734 | 1.9 / 1.5 / 2.7 | 0% / 0% / 92% | 255 / 1499 / 806 | 115 / 148 / 46 |
| pipeline, code, load 0.9 | seed 2 | 2182 | 1.2 / 1.6 / 1.4 | 3% / 0% / 76% | 408 / 1464 / 214 | 139 / 144 / 15 |
| pipeline, code, load 0.9 | seed 3 | 1779 | 1.8 / 2.6 / 1.0 | 0% / 0% / 0% | 265 / 1280 / 37.2 | 112 / 146 / 31 |
| pipeline, code, load 0.9 | seed 4 | 1983 | 2.4 / 5.5 / 1.5 | 0% / 0% / 77% | 166 / 1027 / 463 | 87 / 145 / 59 |
| pipeline, code, load 0.9 | seed 5 (failed) | 4035 | 1.5 / 2.0 / 1.0 | 76% / 56% / 65% | 1855 / 1899 / 87.9 | 230 / 169 / 32 |

Train k seeds and keep the one with the lowest dev mean latency: test mean latency of the kept seed over the rule's, expected / worst over all subsets of k of the five seeds. Training cost is k runs.

| Condition | Algorithm | Failed seeds | k=1 | k=2 | k=3 | k=4 | k=5 | Seconds per training run | Seconds for the rule search |
|---|---|---|---|---|---|---|---|---|---|
| single, conv, load 0.5 | PPO | 0 of 5 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 87 | 3 |
| single, conv, load 0.7 | PPO | 0 of 5 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 89 | 2 |
| single, conv, load 0.9 | PPO | 0 of 5 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 90 | 2 |
| pipeline, conv, load 0.5 | DQN | 0 of 5 | 1.04 / 1.10 | 1.02 / 1.10 | 1.01 / 1.02 | 1.02 / 1.02 | 1.02 / 1.02 | 129 | 188 |
| pipeline, conv, load 0.7 | PPO | 2 of 5 | 4.99 / 15.26 | 1.57 / 6.69 | 1.01 / 1.01 | 1.01 / 1.01 | 1.01 / 1.01 | 124 | 154 |
| pipeline, conv, load 0.9 | PPO | 1 of 5 | 3.90 / 15.46 | 1.00 / 1.05 | 1.00 / 1.05 | 1.00 / 1.00 | 1.00 / 1.00 | 120 | 115 |
| single, conv, load 0.3 | PPO | 0 of 5 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 87 | 4 |
| pipeline, conv, load 0.3 | DQN | 0 of 5 | 1.01 / 1.01 | 1.01 / 1.01 | 1.01 / 1.01 | 1.01 / 1.01 | 1.00 / 1.00 | 124 | 225 |
| single, code, load 0.3 | PPO | 0 of 5 | 1.02 / 1.08 | 1.01 / 1.02 | 1.00 / 1.02 | 1.00 / 1.02 | 1.00 / 1.00 | 91 | 1 |
| single, code, load 0.5 | PPO | 0 of 5 | 1.16 / 1.60 | 1.03 / 1.14 | 1.01 / 1.05 | 1.00 / 1.01 | 1.00 / 1.00 | 94 | 1 |
| single, code, load 0.7 | PPO | 0 of 5 | 1.33 / 1.73 | 1.15 / 1.73 | 1.06 / 1.18 | 1.03 / 1.11 | 1.02 / 1.02 | 99 | 1 |
| single, code, load 0.9 | PPO | 0 of 5 | 1.29 / 1.79 | 1.12 / 1.28 | 1.07 / 1.28 | 1.03 / 1.12 | 1.01 / 1.01 | 94 | 1 |
| pipeline, code, load 0.3 | PPO | 0 of 5 | 1.05 / 1.09 | 1.03 / 1.09 | 1.02 / 1.02 | 1.02 / 1.02 | 1.02 / 1.02 | 99 | 52 |
| pipeline, code, load 0.5 | PPO | 1 of 5 | 1.40 / 2.10 | 1.15 / 1.54 | 1.08 / 1.26 | 1.05 / 1.07 | 1.05 / 1.05 | 106 | 45 |
| pipeline, code, load 0.7 | PPO | 1 of 5 | 1.87 / 4.29 | 1.25 / 1.39 | 1.23 / 1.32 | 1.22 / 1.32 | 1.19 / 1.19 | 109 | 36 |
| pipeline, code, load 0.9 | PPO | 1 of 5 | 1.72 / 2.73 | 1.38 / 1.85 | 1.31 / 1.48 | 1.31 / 1.34 | 1.34 / 1.34 | 109 | 33 |
<!-- END GENERATED: report-seed-failures -->

**What could not be determined.** The analysis shows where a failed seed's
latency accumulates, and that heavy waiting at one stage goes with high
latency, in failed and normal seeds alike. It does not show why PPO training
ended in such a policy for some seeds and not for others. No mechanism (for
example in the value estimates, the reward scale or how episodes are built)
was tested, and none is claimed. It covers six failed seeds in five pipeline
conditions, all of them PPO.

### Post-hoc check of the processing-time model on a real CPU

Added after all test evaluations (pre-registration, Deviation 4). It does
not change any result above; it tests whether the formula's shape, and in
particular the linear extrapolation beyond batch size 8, holds on real
hardware.

<!-- BEGIN GENERATED: report-real-latency -->
Model `bert-base-uncased` (encoder only) with PyTorch 2.14.1 and transformers 5.20.2 on a Darwin arm64 laptop CPU, 4 intra-op threads, 5 warm-up runs per configuration, then 20 rounds with the configuration order shuffled every round; the median per configuration is reported.

| Batch | Length | Measured median (ms) | Fit on all points: error | Fit on batch <= 8: error |
|---|---|---|---|---|
| 1 | 128 | 40.1 | -13.6% | -5.9% |
| 1 | 384 | 100 | -7.9% | -3.3% |
| 2 | 128 | 64.8 | -2.1% | +3.9% |
| 2 | 384 | 195 | -8.6% | -5.0% |
| 4 | 128 | 119 | +1.7% | +6.3% |
| 4 | 384 | 373 | -5.9% | -2.7% |
| 8 | 128 | 232 | +2.0% | +5.8% |
| 8 | 384 | 716 | -2.7% | +0.3% |
| 16 | 128 | 449 | +3.9% | +7.2% (extrapolated) |
| 16 | 384 | 1389 | -0.1% | +2.8% (extrapolated) |
| 32 | 128 | 863 | +7.5% | +10.7% (extrapolated) |
| 32 | 384 | 2787 | -0.6% | +2.2% (extrapolated) |

- **Fit on all 12 points:** fixed 5.8 ms, 0.2251 ms per token; R^2 0.9991; largest error 13.6%.
- **Fit on batch <= 8, extrapolated to larger batches:** largest error 6.3% inside the fitted range and 10.7% on the extrapolated points.
- **Linearity in batch size alone** (a straight line per sequence length, fitted on batch <= 8): largest extrapolation error 3.2%. The weaker part of the model is the product `batch x length`: the per-call fixed cost itself grows with length (fitted intercepts 10.8 ms at length 128, 17.6 ms at length 384).
- **Batching gain on this CPU** (throughput at the largest batch over batch 1): 1.49 at length 128, 1.15 at length 384. Batching helps far less on this CPU than on the T4 data.

This measures the shape of the formula on a CPU. It does not measure, and does not replace, the T4 parameters the simulator uses.
<!-- END GENERATED: report-real-latency -->

### Post-hoc check of the processing-time model on data-centre GPUs

Added after all test evaluations (pre-registration, Deviation 5, part 2;
[docs/decisions.md](docs/decisions.md), D18). It does not change any result
above. It asks whether the formula's shape, and its linear extrapolation
beyond batch size 8, holds on GPUs, and whether time rises in steps at
large batches.

![Time per batch on A100 and H100](results/real_latency_gpu/gpu_latency.png)

<!-- BEGIN GENERATED: report-real-latency-gpu -->
Hugging Face `BertModel` (encoder only) in FP16 for bert-base-uncased and bert-large-uncased, batch sizes 1, 2, 4, 8, 16, 32, 64 at sequence lengths 128 and 384. Timing with CUDA events, 10 warm-up runs per configuration, then 30 rounds with the configuration order shuffled every round; the median is reported. A second sweep over every batch size from 1 to 64 (10 rounds) is used for the onset and step checks. The cluster had no internet access, so the models were built from the two checkpoints' published configurations with randomly initialised weights; the computation depends on the shapes, not on the weight values.

- **NVIDIA A100-PCIE-40GB**: driver 590.44.01 (CUDA 13.1), PyTorch 2.6.0+cu126 built for CUDA 12.6, transformers 4.57.3, attention `sdpa`.
- **NVIDIA H100 NVL**: driver 590.44.01 (CUDA 13.1), PyTorch 2.6.0+cu126 built for CUDA 12.6, transformers 4.57.3, attention `sdpa`.

Measured median time per batch (ms):

| GPU | Model | Length | b=1 | b=2 | b=4 | b=8 | b=16 | b=32 | b=64 |
|---|---|---|---|---|---|---|---|---|---|
| A100-PCIE-40GB | bert-base-uncased | 128 | 4.7 | 4.3 | 4.5 | 4.2 | 4.2 | 6.6 | 11.9 |
| A100-PCIE-40GB | bert-base-uncased | 384 | 4.5 | 4.4 | 4.7 | 5.7 | 9.7 | 18.0 | 33.6 |
| A100-PCIE-40GB | bert-large-uncased | 128 | 8.0 | 8.6 | 8.3 | 9.1 | 11.6 | 19.8 | 36.5 |
| A100-PCIE-40GB | bert-large-uncased | 384 | 8.7 | 8.3 | 8.4 | 14.9 | 27.8 | 56.2 | 113 |
| H100 NVL | bert-base-uncased | 128 | 5.3 | 5.2 | 5.3 | 5.1 | 5.2 | 5.3 | 5.5 |
| H100 NVL | bert-base-uncased | 384 | 5.3 | 5.2 | 5.2 | 5.2 | 5.3 | 8.6 | 16.5 |
| H100 NVL | bert-large-uncased | 128 | 9.8 | 9.9 | 9.7 | 9.9 | 9.9 | 10.2 | 15.3 |
| H100 NVL | bert-large-uncased | 384 | 10.1 | 9.8 | 9.9 | 10.0 | 13.0 | 24.3 | 49.5 |

Fits (largest relative error over the points named):

| GPU | Model | `fixed + per_token x b x L`, all points: R^2, max error | same form fitted on b <= 8: max error at b > 8 | line in b per length, all points: max error | line in b per length fitted on b <= 8: max error at b > 8 | max deviation from a line over b = 16..64 |
|---|---|---|---|---|---|---|
| A100-PCIE-40GB | bert-base-uncased | 0.986, 32% | 58% | 31% | 89% | 7.3% |
| A100-PCIE-40GB | bert-large-uncased | 0.993, 40% | 48% | 43% | 58% | 10.0% |
| H100 NVL | bert-base-uncased | 0.872, 41% | 72% | 30% | 70% | 10.2% |
| H100 NVL | bert-large-uncased | 0.939, 32% | 77% | 29% | 79% | 17.9% |

- **Two regimes.** The time stays close to its batch-1 value up to an onset and then grows roughly linearly with the batch. Time at batch 8 is 0.89 to 1.72 times the time at batch 1, for 8 times as many tokens, and at batch 1 the two lengths differ by at most 8%, so the flat part is not set by the arithmetic; per-call overhead of running the model eagerly from Python is a likely cause, which was not tested. The onset (first batch size whose time exceeds 1.25 times the mean over batch sizes 1 to 4; this descriptor was added after the H100 data had been seen) lies at these tokens per batch: A100-PCIE-40GB 1,792 to 3,072; H100 NVL 5,376 to 8,064 (H100 NVL, bert-base-uncased, length 128: not reached by batch 64).
- **Extrapolation from batch <= 8 fails on these GPUs.** The two-parameter form fitted on batch <= 8 misses the larger batches by 48% to 77% at worst, because the fitted range lies mostly in the flat part. The form `fixed + c x b` does not describe a flat part followed by a rise with one pair of constants (see the columns fitted on all points).
- **Steps.** In the 4 cases where batch sizes 16 to 64 all lie past the onset, the time stays within 10% of a straight line and rises in small steps (largest increase between consecutive batch sizes 4% to 11% of the time). In the other cases that range contains the bend at the onset, so the deviation in the last column measures the bend, not steps. No large step-like slowdown appeared up to batch 64.
- **Memory.** Peak allocated memory at batch 64 was at most 1.4 GiB, far below the memory of these GPUs.

These are not T4 measurements. They test the shape of the formula on newer GPUs and a different software stack; they do not replace the T4 parameters the simulator uses, and no result above is re-computed with them.
<!-- END GENERATED: report-real-latency-gpu -->

## Replication on the 2024 trace (separate pre-registration)

Pre-registered in
[docs/preregistration_replication.md](docs/preregistration_replication.md)
before the 2024 files were downloaded. The 2023 policies and rules were
frozen (release `policies-2023`, with SHA-256 sums) and evaluated without
retraining or retuning on one-hour windows of the one-week Azure LLM
Inference Trace 2024. Nothing in the sections above was changed by it.

### Data and windows

<!-- BEGIN GENERATED: report-replication-data -->
- **Files.** Azure LLM inference trace 2024: conversation 27,303,999 requests (2024-05-12 to 2024-05-18), code 16,803,695 requests (2024-05-10 to 2024-05-16). Both SHA-256 match the digests GitHub gives; no row is out of time order; 0 rows are exact repeats.
- **Spike band** (ContextTokens 490-510, the region named when the conversation file was withdrawn in 2024): 1.07% of conversation requests, against 1.07% on average in the two neighbouring bands (ratio 1.00) and 0.057% in the 2023 conversation file. Neither stop rule (above 5%, or above 10 times the neighbours) was triggered.
- **Request lengths.** In both years most requests are longer than the simulator's maximum of 384 context tokens and are clipped to it: at most 384 tokens in conv 15.5% in 2024, 19.1% in 2023; code 11.5% in 2024, 20.0% in 2023. Mean clipped length, 2024 windows against the 2023 file: conv 363 against 354 tokens; code 362 against 339 tokens. The load definition counts every request at 384 tokens in both years, so the work per request differs little between the years.
- **Windows.** The busiest and the quietest clock hour of each UTC day, 14 per file, 9,086 to 301,105 requests each (0 replaced under the 2,000-request minimum). Each window is scaled to the nominal load by its own rate, so the realised load equals the nominal load (the 2023 conversation test split reached only 0.35 to 0.63).
- **Compute.** Estimated before any simulation at 22.9 CPU-hours for the confirmatory runs (limit 48), so 60-minute windows were used; the runs took 44.6 CPU-hours. The planning estimate from file samples was 21.3.
<!-- END GENERATED: report-replication-data -->

### Primary comparison

<!-- BEGIN GENERATED: report-replication-primary -->
- Condition: pipeline, conv, load 0.7; 14 conversation windows, 2,307,281 requests, each window at realised load 0.7.
- Frozen 2023 strongest rule: pooled mean latency 244 ms, SLO misses 0.00%.
- Frozen 2023 best RL: PPO; pooled mean latency of the five seeds: 776, 250, 2,530, 248, 253 ms; 2 of 5 above twice the rule's.
- Mean latency, RL relative to the rule: **+233.1% [+2.5, +606.4]**.
- SLO violation rate, RL minus rule: +7.37 pt [+0.00, +22.25].
- Verdict on mean latency: **RL worse**; condition verdict: RL worse. Under Section 8 of the replication's pre-registration this means **replicated**.
- The six primary conditions, mean latency: equivalent 1, RL worse 5.
<!-- END GENERATED: report-replication-primary -->

### All conditions, pooled over the windows

Secondary comparisons, reported uncorrected (pre-registration, Section 8).
"Failed seeds" counts seeds whose pooled mean latency is above twice the
rule's.

<!-- BEGIN GENERATED: report-replication-table -->
| Condition | Rule: mean latency, SLO misses | Best RL: mean of 5 seeds | Mean latency, RL vs rule [95% CI] | SLO misses, RL vs rule [95% CI] | Verdict 2024 | Failed seeds (of 5) | RL/rule ratio 2023 / 2024 | Verdict 2023 |
|---|---|---|---|---|---|---|---|---|
| single, conv, load 0.5 | 52.2 ms, 0.0% | PPO: 52.2 ms | +0.0% [+0.0, +0.0] | -0.00 pt [-0.00, +0.00] | RL worse | 0 | 1.00 / 1.00 | no difference (equivalent) |
| single, conv, load 0.7 | 72.3 ms, 0.0% | PPO: 72.3 ms | +0.0% [-0.0, +0.0] | +0.00 pt [+0.00, +0.00] | no difference (equivalent) | 0 | 1.00 / 1.00 | no difference (equivalent) |
| single, conv, load 0.9 | 299 ms, 14.2% | PPO: 1,132 ms | +278.3% [+30.3, +747.9] | +16.72 pt [+5.49, +31.85] | RL worse | 1 | 1.00 / 3.78 | no difference (equivalent) |
| pipeline, conv, load 0.5 | 179 ms, 0.0% | DQN: 1,991 ms | +1012.3% [+195.5, +1914.7] | +25.67 pt [+5.06, +48.25] | RL worse | 4 | 1.04 / 11.12 | RL worse |
| pipeline, conv, load 0.7 | 244 ms, 0.0% | PPO: 811 ms | +233.1% [+2.5, +606.4] | +7.37 pt [+0.00, +22.25] | RL worse | 2 | 4.99 / 3.33 | RL worse |
| pipeline, conv, load 0.9 | 955 ms, 7.2% | PPO: 82,889 ms | +8582.2% [+46.0, +26016.4] | +41.79 pt [+8.52, +75.61] | RL worse | 2 | 3.90 / 86.82 | no difference (inconclusive) |
| single, conv, load 0.3 | 40.4 ms, 0.0% | PPO: 41.3 ms | +2.3% [+0.9, +3.6] | +0.00 pt [+0.00, +0.00] | RL worse | 0 | 1.00 / 1.02 | no difference (equivalent) |
| pipeline, conv, load 0.3 | 141 ms, 0.0% | DQN: 149 ms | +5.3% [+2.7, +8.5] | +0.00 pt [+0.00, +0.01] | RL worse | 0 | 1.01 / 1.05 | RL worse |
| single, code, load 0.3 | 42.5 ms, 0.0% | PPO: 44.6 ms | +4.7% [-0.4, +14.7] | +0.00 pt [+0.00, +0.00] | no difference (inconclusive) | 0 | 1.02 / 1.05 | no difference (inconclusive) |
| single, code, load 0.5 | 54.8 ms, 0.0% | PPO: 75.1 ms | +37.0% [-1.0, +114.0] | +0.11 pt [+0.00, +0.35] | no difference (inconclusive) | 1 | 1.16 / 1.37 | no difference (inconclusive) |
| single, code, load 0.7 | 80.9 ms, 0.1% | PPO: 891 ms | +1002.0% [+24.5, +2894.7] | +22.74 pt [+0.91, +58.55] | RL worse | 2 | 1.33 / 11.02 | RL worse |
| single, code, load 0.9 | 390 ms, 20.9% | PPO: 271,312 ms | +69550.1% [+20719.2, +130407.0] | +73.88 pt [+65.41, +80.45] | RL worse | 5 | 1.29 / 696.50 | RL worse |
| pipeline, code, load 0.3 | 149 ms, 0.0% | PPO: 150 ms | +0.5% [-0.9, +1.7] | +0.00 pt [+0.00, +0.00] | no difference (equivalent) | 0 | 1.05 / 1.00 | RL worse |
| pipeline, code, load 0.5 | 184 ms, 0.0% | PPO: 259 ms | +40.2% [+0.4, +94.4] | +0.07 pt [+0.00, +0.22] | RL worse | 1 | 1.40 / 1.40 | RL worse |
| pipeline, code, load 0.7 | 271 ms, 0.1% | PPO: 89,083 ms | +32723.5% [+38.7, +100251.0] | +23.89 pt [+0.32, +60.61] | RL worse | 2 | 1.87 / 328.24 | RL worse |
| pipeline, code, load 0.9 | 1,757 ms, 19.2% | PPO: 435,187 ms | +24664.7% [+12065.5, +34827.8] | +69.81 pt [+48.69, +83.15] | RL worse | 5 | 1.72 / 247.65 | RL worse |
<!-- END GENERATED: report-replication-table -->

<!-- BEGIN GENERATED: report-replication-summary -->
- **Best RL, all 16 conditions (condition verdicts):** no difference 4, RL worse 12.
- **Other algorithm (secondary):** no difference 1, RL worse 15.
- **Peak windows pooled, best RL, mean latency:** equivalent 2, inconclusive 2, RL worse 12; **trough windows pooled:** equivalent 3, inconclusive 2, RL worse 11.
- **Single windows** (16 conditions x 14 windows, best RL, mean latency, same bootstrap within the window; secondary, uncorrected): equivalent 46, inconclusive 27, RL worse 151.
<!-- END GENERATED: report-replication-summary -->

<!-- BEGIN GENERATED: report-replication-vs-2023 -->
- **Against 2023:** the condition verdict of the best RL is the same in 11 of 16 conditions. Changed: single, conv, load 0.5 (no difference in 2023, RL worse in 2024); single, conv, load 0.9 (no difference in 2023, RL worse in 2024); pipeline, conv, load 0.9 (no difference in 2023, RL worse in 2024); single, conv, load 0.3 (no difference in 2023, RL worse in 2024); pipeline, code, load 0.3 (RL worse in 2023, no difference in 2024).
- Pooled comparisons (16 conditions, both algorithms, 32 in all) in which RL is better or a trade-off: 0.
- **Rounding check (added after the results were seen).** When every drawn seed equals the rule in every drawn block, the difference is exactly zero, but averaging the identical seed values leaves a residue of about 1e-16 whose sign the verdict rule then reads. The verdicts above are reported as computed under the pre-registered rule; these would differ with that bound at exactly zero: single, conv, load 0.5, PPO, all windows, mean latency: RL worse as computed, equivalent with the bound at zero; single, conv, load 0.5, PPO, peak windows, mean latency: RL worse as computed, equivalent with the bound at zero.
<!-- END GENERATED: report-replication-vs-2023 -->

![Mean latency of the best RL over the rule, per window, pooled, and on the 2023 test split](results/replication/evaluation/ratios.png)

### Each window of the primary condition (secondary)

<!-- BEGIN GENERATED: report-replication-windows -->
| Day (UTC) | Window | Requests | Busiest-minute load | Rule | PPO (mean of 5 seeds) | Mean latency, RL vs rule [95% CI] | Interval | Failed seeds |
|---|---|---|---|---|---|---|---|---|
| 2024-05-12 | peak | 132,590 | 0.77 | 216 ms | 790 ms | +266.1% [+2.1, +690.9] | RL worse | 2 |
| 2024-05-12 | trough | 75,636 | 0.83 | 207 ms | 800 ms | +287.3% [+1.8, +747.1] | RL worse | 2 |
| 2024-05-13 | peak | 266,955 | 0.78 | 269 ms | 812 ms | +201.3% [+3.2, +518.0] | RL worse | 2 |
| 2024-05-13 | trough | 147,516 | 0.79 | 221 ms | 785 ms | +254.5% [+2.2, +658.0] | RL worse | 2 |
| 2024-05-14 | peak | 269,237 | 0.80 | 277 ms | 836 ms | +201.3% [+2.7, +521.4] | RL worse | 2 |
| 2024-05-14 | trough | 138,771 | 0.84 | 228 ms | 803 ms | +252.1% [+2.1, +649.6] | RL worse | 2 |
| 2024-05-15 | peak | 247,164 | 0.78 | 266 ms | 832 ms | +212.7% [+2.7, +551.2] | RL worse | 2 |
| 2024-05-15 | trough | 123,202 | 0.80 | 216 ms | 790 ms | +266.5% [+2.0, +689.8] | RL worse | 2 |
| 2024-05-16 | peak | 249,182 | 0.78 | 264 ms | 825 ms | +212.4% [+2.7, +550.5] | RL worse | 2 |
| 2024-05-16 | trough | 126,815 | 0.76 | 215 ms | 788 ms | +266.9% [+2.0, +693.3] | RL worse | 2 |
| 2024-05-17 | peak | 209,072 | 0.79 | 248 ms | 821 ms | +231.2% [+2.7, +598.4] | RL worse | 2 |
| 2024-05-17 | trough | 95,487 | 0.82 | 211 ms | 809 ms | +282.8% [+1.8, +733.1] | RL worse | 2 |
| 2024-05-18 | peak | 141,475 | 0.83 | 226 ms | 801 ms | +255.2% [+2.2, +660.0] | RL worse | 2 |
| 2024-05-18 | trough | 84,179 | 0.85 | 210 ms | 799 ms | +281.2% [+1.7, +726.7] | RL worse | 2 |
<!-- END GENERATED: report-replication-windows -->

### Week-scaled windows (exploratory, no verdict)

Every window is compressed by one factor computed from the whole week's
rate, so busy hours run above the nominal load and quiet hours below it
(pre-registration, Section 5.3). Intervals are shown without verdicts.

<!-- BEGIN GENERATED: report-replication-exploratory -->
| Condition | Realised load of the windows | Windows at load >= 1 | Rule: pooled mean latency | Best RL / rule | Mean latency, RL vs rule [95% CI] | SLO misses, RL vs rule [95% CI] | Failed seeds |
|---|---|---|---|---|---|---|---|
| single, conv, load 0.5 | 0.23 to 0.83 | 0 | 92.0 ms | 0.97 | -3.3% [-9.7, +0.0] | -0.29 pt [-0.91, +0.00] | 0 |
| single, conv, load 0.7 | 0.33 to 1.16 | 4 | 62,092 ms | 0.91 | -8.8% [-18.0, -0.0] | -0.48 pt [-1.14, -0.00] | 0 |
| single, conv, load 0.9 | 0.42 to 1.49 | 5 | 159,026 ms | 1.10 | +10.1% [+2.0, +20.3] | +0.00 pt [-0.00, +0.01] | 0 |
| pipeline, conv, load 0.5 | 0.23 to 0.83 | 0 | 1,087 ms | 171.11 | +17010.6% [+280.8, +40324.9] | +47.97 pt [+34.24, +64.21] | 5 |
| pipeline, conv, load 0.7 | 0.33 to 1.16 | 4 | 168,593 ms | 1.94 | +94.4% [-12.6, +252.7] | +4.51 pt [+1.02, +8.62] | 2 |
| pipeline, conv, load 0.9 | 0.42 to 1.49 | 5 | 456,019 ms | 1.28 | +28.2% [+4.2, +71.1] | +7.88 pt [+0.03, +22.97] | 1 |
| single, conv, load 0.3 | 0.14 to 0.50 | 0 | 44.3 ms | 1.03 | +3.4% [+1.9, +4.7] | +0.00 pt [-0.00, +0.00] | 0 |
| pipeline, conv, load 0.3 | 0.14 to 0.50 | 0 | 157 ms | 1.14 | +13.9% [+4.0, +31.3] | +0.10 pt [+0.00, +0.28] | 0 |
| single, code, load 0.3 | 0.03 to 0.90 | 0 | 274 ms | 3.07 | +207.3% [+30.8, +418.9] | +9.17 pt [+1.87, +16.87] | 3 |
| single, code, load 0.5 | 0.05 to 1.51 | 5 | 305,349 ms | 1.46 | +45.6% [+17.2, +74.4] | +0.42 pt [+0.00, +1.40] | 0 |
| single, code, load 0.7 | 0.06 to 2.11 | 5 | 510,651 ms | 1.29 | +29.0% [+15.2, +44.0] | +0.58 pt [+0.00, +1.54] | 0 |
| single, code, load 0.9 | 0.08 to 2.71 | 5 | 597,711 ms | 1.73 | +72.9% [+46.8, +106.7] | +1.80 pt [+0.13, +4.78] | 1 |
| pipeline, code, load 0.3 | 0.03 to 0.90 | 0 | 1,875 ms | 9.61 | +860.6% [+0.7, +2002.8] | +12.21 pt [+0.11, +26.91] | 2 |
| pipeline, code, load 0.5 | 0.05 to 1.51 | 5 | 974,644 ms | 1.64 | +63.8% [+27.1, +112.7] | +0.12 pt [+0.01, +0.42] | 1 |
| pipeline, code, load 0.7 | 0.06 to 2.11 | 5 | 1,565,473 ms | 1.27 | +27.3% [+15.5, +40.7] | +2.33 pt [+0.00, +7.00] | 0 |
| pipeline, code, load 0.9 | 0.08 to 2.71 | 5 | 1,773,753 ms | 1.43 | +43.2% [+20.6, +61.8] | +0.96 pt [+0.03, +2.04] | 0 |

- **single, conv, load 0.7: the interval lies entirely below zero.** Per seed, pooled mean latency over the rule's: 0.78, 0.78, 1.00, 1.00, 1.00. In the 4 windows at realised load >= 1, the mean batch size is 16.0 for the frozen rule and 31.9, 31.9, 16.0, 16.0, 16.0 for the 5 PPO seeds. These windows lie outside the loads at which the rules were tuned and the policies trained.
<!-- END GENERATED: report-replication-exploratory -->

<!-- BEGIN GENERATED: report-replication-posthoc-cap -->
**Post-hoc check (added after the results were seen; replication pre-registration, Deviation 2; exploratory, no verdict).** Every week-scaled condition whose interval lies entirely below zero, single-stage only, was simulated again on the same windows with the frozen rule, the same family's rule with the largest cap (greedy, cap 32) and the five frozen seeds. Checked: single, conv, load 0.7; pipeline conditions not checked: none.

single, conv, load 0.7, 14 week-scaled windows, 4 of them at realised load >= 1. The re-runs of the frozen rule and of the seeds equal the stored runs exactly.

| Policy | Pooled mean latency | Over frozen rule | Over cap-32 rule | Mean batch size, windows at load >= 1 | Mean batch size, other windows |
|---|---|---|---|---|---|
| frozen rule (greedy, cap 16) | 62,092 ms | 1.000 | 1.284 | 16.0 | 2.29 |
| greedy, cap 32 | 48,370 ms | 0.779 | 1.000 | 31.9 | 2.29 |
| PPO seed 1 | 48,370 ms | 0.779 | 1.000 | 31.9 | 2.29 |
| PPO seed 2 | 48,385 ms | 0.779 | 1.000 | 31.9 | 2.29 |
| PPO seed 3 | 62,092 ms | 1.000 | 1.284 | 16.0 | 2.29 |
| PPO seed 4 | 62,092 ms | 1.000 | 1.284 | 16.0 | 2.29 |
| PPO seed 5 | 62,091 ms | 1.000 | 1.284 | 16.0 | 2.29 |

- Cap-32 rule against the frozen rule: -22.1% [-23.0, -21.3].
- PPO (five seeds) against the frozen rule: -8.8% [-18.0, -0.0].
- PPO (five seeds) against the cap-32 rule: **+17.0% [+5.6, +28.7]**. The advantage over the frozen rule disappears with cap 32 and reverses: it came from the frozen rule's cap, and the cap-32 rule does better than the learned policy.
<!-- END GENERATED: report-replication-posthoc-cap -->


## Limitations

<!-- BEGIN GENERATED: report-limitations -->
- **One hour of one day.** The traces cover 0.97 h (conversation) and 0.95 h (code) of a single day. Nothing in the 2023 study speaks to daily cycles, other days or other services. The 2024 replication (section above) covers 14 one-hour windows on 7 days per trace; it is still the same service, the same simulator and one week of 2024 data.
- **The test split is light.** Its arrival rate is below the train split's, and the load scaling is fixed on train, so the realised test load on the conversation trace is 0.35 at nominal 0.5, 0.49 at nominal 0.7, 0.63 at nominal 0.9. The registered test never puts the system into overload; within the 2023 study the stress test in the exploratory section is the only evidence at realised loads of 0.7 and 0.9. In the 2024 replication every window is scaled by its own rate, so its realised load equals the nominal load (up to 0.9); it is still the same service, the same simulator and one week of 2024 data.
- **The code trace's test split has 751 requests** (realised load 0.10 at nominal 0.3, 0.17 at nominal 0.5, 0.24 at nominal 0.7, 0.31 at nominal 0.9). Its P99 rests on a handful of requests and its intervals are wide.
- **Processing-time model.** Parameters are fitted to NVIDIA's published BERT measurements on a T4 from 2020 (TensorFlow 20.06 container), batch sizes 1 to 8. Batch sizes above 8 (up to 32) are a linear extrapolation. A post-hoc CPU measurement (section above) supports linearity in batch size up to 32 (extrapolation error at most 3.2%) but shows the `batch x length` form extrapolating with an error of up to 10.7%. On A100 and H100 NVL GPUs (FP16, eager PyTorch) the time stays nearly constant up to an onset of a few thousand tokens per batch and then grows roughly linearly with the batch, so a fit on batch <= 8 misses larger batches by up to 77% (section above). Neither check was done on a T4, so the T4 parameters above batch size 8 remain unchecked, and the GPU check shows that the shape of the curve depends on the hardware and software.
- **What the simulator leaves out.** No GPU memory limit (in the GPU check, peak memory at batch 64 was at most 1.4 GiB), no step-like changes of processing time (past the onset, the GPU check found small steps, within 10% of a straight line), no random variation of processing time, one model instance per stage, and an illustrative pipeline rather than a measured one.
- **Narrow RL coverage.** Only DQN and PPO from Stable-Baselines3, 300,000 decisions per run, hyper-parameters tuned on one condition, one observation and action design. A different algorithm, a larger budget or a better state design might do better; this study cannot rule that out.
- **Dev was used more than planned.** Two tuning rounds and a set of diagnostic runs looked at dev (pre-registration, Deviation 1).
<!-- END GENERATED: report-limitations -->

## Relation to the original course project

The original course project reported that PPO clearly beat the strongest
heuristic on average job completion time in a multi-stage pipeline. That
result came from two flaws, not from learning:

- **Batches cost no time.** The old environment computed a batch's
  processing time and never used it, so the largest batch was always best.
- **Weak baselines.** The only fixed batch size in the comparison was 8, and
  the threshold rule's cut-offs were hand-picked.

Re-running every fixed batch size in the old environment with its own
evaluation protocol shows that a constant policy beats the reported PPO
result:

<!-- BEGIN GENERATED: legacy-fixed-batch -->
| Policy | Avg JCT (steps) | P99 JCT (steps) | Source |
|---|---|---|---|
| Fixed batch 1 | 439.32 | 868.63 | re-run |
| Fixed batch 2 | 379.41 | 749.34 | re-run |
| Fixed batch 4 | 260.32 | 516.53 | re-run |
| Fixed batch 8 | 34.30 | 63.70 | re-run |
| Fixed batch 16 | 2.38 | 4.30 | re-run |
| Fixed batch 32 | 2.04 | 3.00 | re-run |
| Fixed batch 64 | 2.00 | 2.00 | re-run |
| Threshold | 4.81 | 7.00 | re-run |
| Downstream-Aware | 5.32 | 7.90 | re-run |
| PPO (original run, not retrained) | 2.30 | 3.10 | stored |
<!-- END GENERATED: legacy-fixed-batch -->

With a simulator in which batches occupy the server, rules tuned on held-out
data and several training seeds, the conclusion reverses: the learned
policies did not beat the tuned rules in any condition, and were less
stable. The old code and results are kept under [legacy/](legacy/).

## Data and sources

- **Arrival trace.** Azure LLM inference trace 2023, files
  `AzureLLMInferenceTrace_code.csv` and `AzureLLMInferenceTrace_conv.csv`
  ([dataset page](https://github.com/Azure/AzurePublicDataset/blob/master/AzureLLMInferenceDataset2023.md)),
  released under CC-BY. Accompanying paper: P. Patel, E. Choukse, C. Zhang,
  A. Shah, I. Goiri, S. Maleki, R. Bianchini, "Splitwise: Efficient
  generative LLM inference using phase splitting", ISCA 2024
  ([publication page](https://www.microsoft.com/en-us/research/publication/splitwise-efficient-generative-llm-inference-using-phase-splitting/)).
  The dataset page gives 11 November 2023 as the collection date; the
  timestamps in the files read 2023-11-16.
- **Processing-time measurements.** NVIDIA DeepLearningExamples, TensorFlow
  BERT README, "Inference performance: NVIDIA Tesla T4" table
  ([README](https://github.com/NVIDIA/DeepLearningExamples/blob/master/TensorFlow/LanguageModeling/BERT/README.md));
  transcribed rows in `data/public_measurements/`.
- **Linear batch-latency model and the half-SLO rule.** H. Shen et al.,
  "Nexus: A GPU Cluster Engine for Accelerating DNN-Based Video Analysis",
  SOSP 2019 ([DOI](https://doi.org/10.1145/3341301.3359658),
  [PDF](https://homes.cs.washington.edu/~arvind/papers/nexus.pdf)),
  Equation 1 and Section 4.1.
- **Linear batch-latency model, later use.** "Symphony: Optimized DNN Model
  Serving using Deferred Batch Scheduling"
  ([arXiv:2308.07470](https://arxiv.org/abs/2308.07470)), Section 2.1.
- **Threshold-form batching rule (motivation only).** R. K. Deb and
  R. F. Serfozo, "Optimal control of batch service queues", Advances in
  Applied Probability 5(2), 1973 ([DOI](https://doi.org/10.2307/1426040)).
  Only the abstract was checked; its assumptions were not verified against
  the full text and no optimality is claimed here.
- **Queueing with dynamic batching.** Y. Inoue, "Queueing Analysis of
  GPU-Based Inference Servers with Dynamic Batching: A Closed-Form
  Characterization" ([arXiv:1912.06322](https://arxiv.org/abs/1912.06322)).
- **RL algorithms.** A. Raffin et al., "Stable-Baselines3: Reliable
  Reinforcement Learning Implementations", JMLR 22(268), 2021
  ([code](https://github.com/DLR-RM/stable-baselines3)). DQN and PPO are used
  as implemented there.

## Reproducing

```bash
make setup        # Python 3.10 virtual environment with all extras
make check        # lint and tests
make sweep        # fixed-batch sweep and figures
make baselines    # rule grid search on dev
make train        # RL tuning and training (the longest step)
make figures      # summary figure and learning curves
make docs         # regenerate every generated block from results/
```

The test evaluations (`scripts/evaluate_test.py`,
`scripts/run_ablations.py --stage test`) refuse to overwrite existing
results; they were each run once. Every number in this report is written by
`scripts/render_docs.py` from files under `results/`, from the trace files
via the package's loaders, or from constants defined in the package.
