# Pre-registration: success margins for H1–H10

**Status:** Confirmed by the project owner on 2026-12-03, unchanged from the 2026-12-02 proposal (decision D23). Confirmation came before any hypothesis experiment ran.

**Changes since confirmation:** D30 (2026-12-03, after Phase 2) added 1e-2 to the learning-rate grid in rule 3, from Phase 3 on. No margin has changed.

**After confirmation:**

- A margin may change only through an entry in the spec's decision log (§15) that states the reason.
- No margin may change after seeing the results it would affect.

This document fixes, for each hypothesis in spec §9.5:

- the metric
- the comparators
- the margin
- the decision rule

The Tier 2+ margins (H8–H10) are provisional. They may be refined before Phase 6 starts, never after its runs.

## General rules

1. **Seeds.** Seeds 0–4 at Tier 1 and 3 seeds at Tier 2 and above. Every configuration in a comparison uses the same seed list.
2. **Model selection.** Model selection uses validation data only. The test set is evaluated once per run, at the selected checkpoint.
3. **Equal tuning budget.** Each model in a comparison gets the same tuning budget (§9.1):
   - Learning rate is chosen from {3e-4, 1e-3, 3e-3, 1e-2} by mean validation metric over seeds. Phases 1–2 used {3e-4, 1e-3, 3e-3}; 1e-2 was added from Phase 3 on by decision D30, because most configurations selected the top of the old grid.
   - The grid is fixed before the runs and is not extended during a comparison.
   - An unstable variant (rule 6) is never selected.
   - Other hyperparameters stay at their §11 defaults unless the hypothesis names them.
4. **Matching.** Every comparison is run twice: once at matched learned-parameter count and once at matched inference compute (MACs per example).
   - If the hypothesis names a matching, that one decides the verdict.
   - Otherwise, both must pass.
5. **Statistics.** The test is Welch's t-test on per-seed values, as implemented by `abpnn compare`.
   - **Superiority claims** ("improves", "reduces", "speeds"): supported if the mean difference is at least the margin **and** the one-sided p < 0.05.
     ```
     abpnn compare <A> <B> --metric M --margin X
     ```
   - **Non-inferiority claims** ("matches", "within", "competitive with"): supported if the lower one-sided 95% confidence bound of (A − B) is above −margin.
     ```
     abpnn compare <A> <B> --metric M --margin X --noninferiority
     ```
   - When a hypothesis names several comparators, it must hold against each one.
6. **Stability.** A configuration that diverges in more than 1 of 5 seeds fails the hypothesis, whatever its accuracy (§7.3).
7. **Reporting.** Every verdict is recorded in the decision log with the exact command that produced it. Negative verdicts are recorded too.

"pp" means percentage points of accuracy.

## Hypotheses

### H1: Feedback helps on occluded inputs (Phases 1–2)

- **Metric:** occluded-digit test accuracy. The protocol is in [README.md](README.md#data).
- **Comparison:** ABPNN with lateral and backward edges against each of:
  - (a) forward-only ABPNN, at the same E_max = 12,288 and the same K
  - (b) `occluded_mlp`
  - (c) `occluded_rnn` and `occluded_gru`, which are compute-matched
- **Rule:** superiority, with a margin of +1.0 pp against each comparator.

### H2: Long-range edges reduce the inner steps needed (Phase 1)

- **Metric:** clean-digit test accuracy at K = 3 (primary) and K = 10 (secondary).
- **Comparison:** ABPNN with long-range edges against ABPNN without them, at the same edge budget. The long-range share is reallocated to forward-adjacent edges.
- **Rule:** superiority, with a margin of +2.0 pp at K = 3. The K = 10 result is reported, with a margin of +0.5 pp, but is not required.
- **Rationale:** with L = 4 layers, adjacent edges alone need 3 inner steps to carry the input to layer 4. Long-range edges should matter most when K is small, so K = 3 tests the mechanism directly.

### H3: More inner steps help more on harder inputs (Phases 2 and 6)

- **(a) Metric:** occluded-digit test accuracy at K = 20 and at K = 5, each model trained at its own K.
- **(a) Rule:** two conditions, both required:
  - Superiority: K = 20 beats K = 5 by at least +1.0 pp.
  - The gain from K = 5 to K = 20 is larger on occluded digits than on clean digits. Test this difference of differences one-sided, with p < 0.05.
- **(b) Metric:** mean inner steps per input, and occluded-digit accuracy, for adaptive halting against fixed K = 20.
- **(b) Rule:** two conditions, both required:
  - Mean inner steps fall by at least 25%.
  - Accuracy is non-inferior, with a margin of 0.5 pp.

### H4: Fast traces give in-context memory (Phase 4)

- **Metric:** associative-recall test accuracy, averaged over the sizes n at which the network without traces scores below 90%.
- **Comparison:** ABPNN with fast traces against the identical network with fast traces disabled, at matched learned parameters. The network without traces gets extra edges to make up for the c_ij parameters.
- **Rule:** superiority, with a margin of +10 pp.
- **Secondary result (reported, not required):** the largest n solved at 90% or more is at least twice as large.

### H5: Prune-and-grow beats fixed structure (Phase 5)

- **Metric:** clean-digit test accuracy at E_max = 12,288.
- **Comparison:** ABPNN with prune-and-grow against:
  - (a) the same ABPNN with a static random topology
  - (b) the same ABPNN rewired by RigL. `digits_sparse_rigl` is reported as an external reference.
- **Rule:**
  - Against (a): superiority, with a margin of +0.5 pp.
  - Against (b): non-inferiority, with a margin of 0.5 pp.

### H6: Consolidation reduces forgetting (Phase 5)

- **Metrics:** BWT (primary) and ACC on split digits, task-incremental.
- **Comparison:** ABPNN with permanence consolidation against:
  - ABPNN with no protection (κ_lr = 0, and no permanence protection)
  - ABPNN with EWC, with λ tuned on validation over {10, 100, 1000, 10000}
- **Rule:**
  - Against no protection: forgetting (−BWT) falls by at least 50% of the unprotected network's forgetting, with one-sided p < 0.05 on BWT.
  - Against EWC: ACC is non-inferior, with a margin of 2.0 pp.

### H7: Novelty-triggered growth speeds adaptation (Phase 5)

- **Metric:** training steps to reach 90% of each task's final validation accuracy, averaged over tasks 2–5 of split digits. BWT is also measured.
- **Comparison:** novelty-triggered growth on, against the same network with the trigger off.
- **Rule:** two conditions, both required:
  - Steps fall by at least 20% (superiority, relative margin).
  - BWT is non-inferior, with a margin of 1.0 pp.

### H8: Competitive small language model (Phase 6, provisional)

- **Metric:** validation bits per byte on byte-level TinyStories, at equal training compute and at most 30M parameters.
- **Comparison:** ABPNN against a compute-matched Transformer.
- **Rule:** non-inferiority, with a margin of 5% of the Transformer's bits per byte. In other words, the one-sided 95% upper bound of the ABPNN value must be at most 1.05 × the Transformer's value, over 3 seeds.

### H9: The gap does not widen with scale (Phase 8, provisional)

- **Metric:** fit log(loss) = a + b · log(training compute) separately for each architecture, over at least 3 model sizes that span at least 10× compute.
- **Rule:** two conditions, both required:
  - ABPNN's slope b is at most the Transformer's slope + 0.01, so ABPNN improves with compute at least as fast, within tolerance.
  - The ratio of ABPNN loss to Transformer loss at the largest size is no larger than at the smallest size.

### H10: Less forgetting in continual language learning (Phase 7, provisional)

- **Metric:** forgetting, defined as the increase in domain-A validation loss after training on domain B, at matched compute.
- **Comparison:** ABPNN against a Transformer fine-tuned on A and then on B.
- **Rule:** two conditions, both required:
  - ABPNN's forgetting is at most 50% of the Transformer's.
  - ABPNN's final domain-B loss is at most 1.03 × the Transformer's.
