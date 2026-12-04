# Phase 2: Feedback and iterative inference

This page tracks Phase 2 of the roadmap (spec §10):

- stability safeguards and monitoring (§7)
- the three feedback modes (§7.2)
- a K sweep and adaptive halting (§4.6)

It also records the H1 retest and H3.

## Status

| Deliverable (spec §10) | State |
| --- | --- |
| Add the stability safeguards and monitoring (§7) | Done (see [What was added](#what-was-added)) |
| Compare the three feedback modes (§7.2) | Done: [Stage A](#stage-a-feedback-design-o7) |
| Sweep K, and add adaptive halting | Done: [K sweep](#k-sweep-exploratory) and [H3](#h3-more-inner-steps-on-harder-inputs--not-supported) |
| **Exit:** training stable in at least 4 of 5 seeds; results for H1 and H3 recorded; default feedback mode and halting rule chosen (O7, O8) | **Met on 2026-12-03.** All 180 runs are stable (none diverged). H1 (second test) and H3 are recorded, both not supported. O7: modulatory feedback (D28). O8: fixed K (D29). |

## What was added

All of the following is in `src/abpnn/models/abpnn_net.cpp` and tested in `tests/test_feedback.cpp`.

### Feedback modes (`model.feedback`, §7.2)

The update is x(t+1) = (1 − α) x(t) + α g(x(t)). In the formulas below:

- S_f, S_l and S_b are the forward, lateral and backward edges, by the direction of their layers.
- *drive* is the bias plus the input on layer 1.

| Mode | g(x) | Linearization at rest |
| --- | --- | --- |
| Driving (Phase 1) | tanh(S x + drive) | S |
| Modulatory | tanh(S_f x + drive) · (1 + γ ∘ tanh((S_l + S_b) x)), with one learned γ_i ∈ (0, 1) per neuron, starting at 0.5 | S_f, which is nilpotent, so the radius is 0 |
| Predictive | tanh(S_f e + S_l x + drive), where e = x − S_b x | S_f − S_f S_b + S_l |

- **Modulatory:** lateral and backward signals scale the forward drive but cannot create activity on their own. This is the cortical top-down idea of Larkum (2013).
- **Predictive:** backward edges predict each neuron's activity, and forward edges carry the part that was not predicted. This is one concrete form of Rao & Ballard (1999); others are possible.
- **Compute:** every edge is used once per step in every mode, so the MACs are unchanged at K × E plus the readout.

### Spectral constraint during training (`model.constrain_radius`)

This is the safeguard that Phase 1's instability calls for.

- **What it bounds:** the spectral radius of the mode's linearization at rest, kept at or below the bound by scaling the lateral and backward strengths. Forward strengths are never changed.
- **When it acts:** every `constrain_every` (20) optimizer steps, and before every evaluation, so every evaluated or saved checkpoint satisfies it exactly. Between enforcements it drifts by up to about 0.1.
- **Cost:** an eigenvalue computation takes about 21 ms, against about 5 ms per training step.
- **Modulatory mode:** its linearization has radius 0, so the constraint never acts.

### Monitoring (§7.3)

Each evaluation records, on the validation set:

- the spectral radius
- the residual RMS(x(t) − x(t−1)) at every inner step (`residual_curve`)
- the final-step residual
- the activation RMS
- the oscillation fraction
- the number of enforcements that changed the weights

### Adaptive halting (§4.6; `eval.halt_thresholds`)

- **Rule:** each example stops at the first inner step where RMS(x(t) − x(t−1)) falls below the threshold, or at K, and is read out from that state.
- **When it applies:** only at inference; training always runs K steps. The trained model is evaluated at each threshold, giving `val_acc@halt=ε`, `test_acc@halt=ε` and the mean steps `test_steps@halt=ε`.

### Comparison tool

`abpnn compare` gained two forms:

- `abpnn compare A B C D` tests the difference of differences (A − B) − (C − D), with Welch–Satterthwaite degrees of freedom. H3(a) needs this.
- `--metric-b` reads a different metric from B, for example accuracy with and without halting in the same runs. H3(b) needs this.

## Selection rules, fixed before any Phase 2 result

1. **Stage A: the Phase 2 default design (O7).** Each of the five Stage A configurations in `configs/phase2/stage_a/` is first taken at its validation-selected learning rate (D26). These are full ABPNN on occluded digits, K = 10, 300 epochs, with feedback driving, modulatory or predictive, each with and without the constraint, except modulatory.
   - Among the configurations stable in at least 4 of 5 seeds, the one with the highest mean validation accuracy becomes the Phase 2 default.
   - If two are within 0.1 points, the one with the lower final-step residual wins.
   - The test set plays no part in this choice.
2. **H1 retest.** The selected configuration's test accuracy is compared with Phase 1's five H1 comparators, using the pre-registered rule (+1.0 point, p < 0.05, against each). This is the **second test of H1**; the first was negative and stays on record.
   - Fairness caveat: ABPNN's design was chosen among five variants on validation data, while each comparator got only the learning-rate sweep. Selection used validation data only, so the test comparison remains valid, but the tuning budgets are not equal.
3. **Stage B: H3 and the K sweep.** The selected design is trained at K = 5 and K = 20 on occluded and on clean digits, with the learning-rate sweep. The K = 20 runs are also evaluated with halting at ε ∈ {0.001, 0.003, 0.01, 0.03, 0.1}. K = 3 (both tasks) and K = 10 (clean) complete the sweep as exploratory runs.
4. **Halting threshold (O8).** ε\* is the largest threshold whose mean validation accuracy is at least the fixed-K = 20 mean validation accuracy minus 0.25 points, which is half the H3(b) margin. If no threshold qualifies, the smallest is used.
   - H3(b) then compares `test_acc@halt=ε*` with fixed-K `test_acc` in the same runs, as non-inferiority with a 0.5-point margin.
   - These are the same runs, so treating them as independent groups is conservative.
   - It also requires the mean test steps at ε\* to be at most 15, which is a 25% reduction from 20.
5. **O8 decision.** Adaptive halting becomes the default if H3(b) is supported; otherwise fixed K stays the default.

## Results

Run on 2026-12-03 with LibTorch 2.12.1 on a CPU: 75 runs in Stage A and 105 in Stage B. All 180 finished, and none diverged or failed.

- The exact verdict output is in [verdicts.txt](verdicts.txt), produced by `python scripts/phase2_select.py verdicts runs/phase2`. That command re-applies rules 1 and 4 from the run directories before running each comparison.
- The full tables are in [report.md](report.md).
- Values are mean ± standard deviation over 5 seeds, at the learning rate selected on validation data.

### Stage A: feedback design (O7)

No run diverged, so every design is stable by the §7.3 definition. The stability columns are the §7.3 statistics on the validation set at the selected checkpoint.

| Design (K = 10, occluded digits) | Learning rate | Validation accuracy | Test accuracy | Radius of the linearization | Final-step residual | Neurons reversing direction |
| --- | --- | --- | --- | --- | --- | --- |
| **Modulatory** | 3e-3 | **95.94 ± 0.44** | 91.78 ± 0.59 | 0 at rest (see below) | 0.074 | 11.8% |
| Driving, constrained | 3e-3 | 95.07 ± 0.23 | 90.93 ± 1.10 | 0.899 | 0.019 | 4.3% |
| Driving, free (Phase 1's design) | 3e-3 | 94.86 ± 0.10 | 90.82 ± 1.03 | 2.79 (2.31–3.01) | 0.135 | 11.4% |
| Predictive, free | 1e-3 | 94.83 ± 0.20 | 90.27 ± 0.66 | 2.45 (2.24–2.63) | 0.102 | 10.0% |
| Predictive, constrained | 3e-3 | 94.58 ± 0.28 | 90.22 ± 0.54 | 0.899 | 0.020 | 2.5% |

**Rule 1 selects modulatory feedback.** It leads the next design by 0.87 validation points, so the residual tie-break did not apply. The test column played no part in the choice.

- **Reproduction check:** driving-free is Phase 1's `h1_abpnn_full` run through the Phase 2 engine. It reproduces Phase 1 to every digit (90.82 ± 1.03), so the Phase 2 changes left the Phase 1 model untouched.
- **The constraint works as a safeguard, not as an accuracy gain.** With it, both driving and predictive networks settle by step 10 (residual about 0.02, against 0.10–0.14 without it), and the radius stays at the 0.9 bound. Accuracy is unchanged within noise.
- **Modulatory's radius of 0 says less than it seems.** The radius is that of the linearization at x = 0, where the multiplicative feedback term vanishes. Around the trained operating point the feedback does act: the residual is 0.074 at step 10 and about 12% of neurons still reverse direction. Its residual is falling steadily, though, rather than levelling off as driving-free's does:

  | Inner step | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
  | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
  | Driving, free | 0.074 | 0.104 | 0.156 | 0.199 | 0.194 | 0.170 | 0.151 | 0.141 | 0.137 | 0.135 |
  | Driving, constrained | 0.087 | 0.113 | 0.152 | 0.171 | 0.139 | 0.095 | 0.062 | 0.040 | 0.027 | 0.019 |
  | Modulatory | 0.085 | 0.110 | 0.147 | 0.174 | 0.164 | 0.137 | 0.112 | 0.094 | 0.082 | 0.074 |
  | Predictive, free | 0.075 | 0.070 | 0.095 | 0.135 | 0.154 | 0.141 | 0.122 | 0.111 | 0.105 | 0.102 |
  | Predictive, constrained | 0.090 | 0.113 | 0.142 | 0.156 | 0.133 | 0.096 | 0.065 | 0.044 | 0.029 | 0.020 |

  Mean residual RMS(x(t) − x(t−1)) at each inner step, validation set.
- **Learning rate:** four of the five designs again selected the largest rate in the grid, as 8 of 10 configurations did in Phase 1. The grid is pre-registered and was not changed during Phase 2. Afterwards, D30 added 1e-2 to it from Phase 3 on.
- **Wall-clock times** were measured with 4 runs sharing the CPU and are only indicative. Constrained runs took 1.0–2.6× as long as the free ones. The overhead grew with the learning rate, for reasons not yet investigated.

### H1, second test — not supported

The selected modulatory design reached **91.78 ± 0.59%**. Each row is the pre-registered superiority test (margin +1.0 point, p < 0.05), against the same Phase 1 comparator runs as the first test.

| Comparator | Comparator accuracy | Modulatory minus comparator (points) | One-sided p | First test (Phase 1), for reference |
| --- | --- | --- | --- | --- |
| (a) Forward-only ABPNN, same budget and K | 91.13 ± 0.14 | +0.65 | 0.034 | −0.31 |
| (b) MLP, parameter-matched | 91.88 ± 0.60 | −0.10 | 0.60 | −1.06 |
| (b) MLP, compute-matched | 92.73 ± 0.20 | −0.96 | 0.99 | −1.91 |
| (c) RNN | 90.78 ± 0.74 | +0.99 | 0.025 | +0.03 |
| (c) GRU | 92.20 ± 0.49 | −0.42 | 0.87 | −1.38 |

H1 must hold against every comparator, and it holds against none.

- **Against forward-only ABPNN, the cleanest test of feedback:** with its lateral and backward edges removed, the modulatory network is exactly the forward-only network, so this row isolates what feedback adds. The gain is now positive and statistically detectable (p = 0.034), where Phase 1's driving feedback gave −0.31. It is below the pre-registered margin, so it does not count as support.
- **Against the RNN:** +0.9905 points, just under the 1.0-point margin. The rule is applied as written.
- **Caveats, both favouring ABPNN:**
  - The design was chosen among five on validation data, while each comparator had only the learning-rate sweep (rule 2).
  - Modulatory feedback adds 256 learned gains, giving 13.4k learned parameters against the 13.2k of the parameter-matched comparators.

  Neither changes the verdict, since the result is negative.

### H3: more inner steps on harder inputs — not supported

Stage B trained the selected design (modulatory, rule 1) separately at each K, with the learning-rate sweep. Every configuration selected 3e-3.

**H3(a): K = 20 against K = 5.** Both conditions fail.

| Comparison | Result | Verdict |
| --- | --- | --- |
| Occluded digits, K = 20 minus K = 5 (margin +1.0, p < 0.05) | 91.21 ± 0.26 vs. 92.06 ± 0.83: **−0.86 points** (p = 0.96) | Not supported |
| Interaction: (occluded K = 20 − K = 5) − (clean K = 20 − K = 5), one-sided p < 0.05 | (−0.86) − (+0.54): **−1.39 points** (p = 0.99) | Not supported |

More steps did not help on occluded digits; if anything, K = 20 is the worse of the two. The gain from extra steps was slightly larger on clean digits, the opposite of the prediction.

**H3(b): adaptive halting at K = 20.** Rule 4 chose ε\* = 0.01 on validation data, the largest threshold within 0.25 points of fixed K.

| Condition | Result | Verdict |
| --- | --- | --- |
| Accuracy non-inferior to fixed K = 20 (margin 0.5) | 91.22 vs. 91.21: +0.01 points, lower 95% bound −0.30 | Met |
| Mean inner steps at most 15 (25% fewer) | 19.80 steps (1.0% fewer) | **Not met** |

H3(b) needs both conditions, so it is **not supported**. Halting kept accuracy only by almost never halting.

All five thresholds, for transparency (selection used the validation columns only):

| ε | Validation accuracy | Validation steps | Test accuracy | Test steps |
| --- | --- | --- | --- | --- |
| 0.001 | 95.94 | 20.00 | 91.21 | 20.00 |
| 0.003 | 95.94 | 20.00 | 91.21 | 20.00 |
| **0.01** (ε\*) | 95.94 | 19.77 | 91.22 | 19.80 |
| 0.03 | 95.14 | 15.03 | 91.00 | 15.07 |
| 0.1 | 41.08 | 3.80 | 39.60 | 3.69 |
| Fixed K = 20 | 95.94 | 20 | 91.21 | 20 |

No threshold would have passed: ε = 0.03 falls 0.80 points on validation, beyond rule 4's 0.25, and its 15.07 steps miss the 15-step bound in any case.

**Why the residual rule halts too early or not at all.** The residual does not fall steadily from step 1. It rises for the first few steps while the input spreads through the layers, then decays:

| Inner step | 1 | 2 | 3 | 4 | 5 | 6 | 8 | 10 | 12 | 14 | 16 | 18 | 20 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Occluded, K = 20 | 0.098 | 0.117 | 0.134 | 0.147 | 0.139 | 0.119 | 0.081 | 0.057 | 0.042 | 0.032 | 0.025 | 0.019 | 0.015 |
| Clean, K = 20 | 0.091 | 0.074 | 0.079 | 0.096 | 0.107 | 0.104 | 0.072 | 0.043 | 0.026 | 0.016 | 0.010 | 0.007 | 0.005 |

- **Large thresholds stop at step 1.** After one step only layer 1 has moved, so the residual is small, and the readout layer has received nothing yet. At ε = 0.1, clean-digit examples stop after 1.04 steps on average and score 10.7%, which is chance.
- **Small thresholds never stop.** The occluded network is still changing by 0.015 at step 20.
- **A fix needs a minimum step count.** For example, the rule could refuse to halt before the input can reach the readout layer. That is a change to the rule, so it needs a decision-log entry and new runs. It was not applied here.
- **Harder inputs did use more steps (exploratory).** At ε = 0.01 the occluded network averaged 19.80 test steps against 16.62 for the clean one, and at ε = 0.03, 15.07 against 11.94. The models differ as well as the inputs, so this is suggestive only.

### K sweep (exploratory)

The selected design trained at each K, at the validation-selected learning rate (3e-3 in every case). Occluded K = 10 is Stage A's `p2_modulatory_free`.

| K | MACs per image | Occluded test | Occluded validation | Occluded residual | Clean test | Clean validation | Clean residual |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 3 | 37,504 | 90.41 ± 0.65 | 94.93 ± 0.39 | 0.462 | 96.17 ± 0.34 | 98.81 ± 0.26 | 0.395 |
| 5 | 62,080 | **92.06 ± 0.83** | 95.73 ± 0.44 | 0.227 | 95.97 ± 0.10 | 98.78 ± 0.17 | 0.234 |
| 10 | 123,520 | 91.78 ± 0.59 | 95.94 ± 0.44 | 0.074 | 96.44 ± 0.30 | 98.85 ± 0.20 | 0.041 |
| 20 | 246,400 | 91.21 ± 0.26 | 95.94 ± 0.26 | 0.015 | 96.51 ± 0.35 | 98.78 ± 0.12 | 0.005 |

- **Occluded digits:** K = 3 is 1.4–1.7 points behind. From K = 5 on, test accuracy stays within about one point and does not rise. Validation accuracy levels off at K = 10.
- **Clean digits:** accuracy is flat across K (95.97–96.51), as in Phase 1.
- **Settling:** with more steps the network does settle; the residual falls from 0.46 at K = 3 to 0.015 at K = 20. Settling is not what limits accuracy here.
- **Compute:** on occluded digits, K = 5 is as accurate as K = 10 at half the inference compute. On clean digits every K is within 0.6 points of the others.

### Stability (exit criterion)

All 180 Phase 2 runs finished without divergence, so every configuration is stable in 5 of 5 seeds; the exit criterion needs 4. With the constraint, the radius was at or below the 0.9 bound at every evaluation (0.84–0.90 at the end of training). Without it, driving and predictive feedback again drifted to radii of 1.9–3.8.

## Decisions

These are recorded in the spec's decision log (§15).

- **D28 (resolves O7): modulatory feedback is the default for new configurations.** It is the rule 1 selection.
  - The code's default for `model.feedback` stays `driving`, so Phase 0 and Phase 1 configurations keep their meaning and their finished runs stay valid. New configurations set `"feedback": "modulatory"` explicitly.
  - The spectral constraint stays available but off by default. It made the networks settle without changing accuracy, and modulatory feedback was the best design without it.
- **D29 (resolves O8): fixed K stays the default.** This follows rule 5, because H3(b) is not supported. Adaptive halting stays available as an evaluation option.

## Observations that affect the next phases

1. **Feedback has not yet earned its place.** Two tests of H1 and one of H3 are negative. The strongest positive sign is modulatory feedback's +0.65 points over the identical network without feedback (p = 0.034), which is below the pre-registered margin. 8×8 digits may be too easy to show a benefit; Phase 3's sequence tasks test different mechanisms. The spec makes no later phase conditional on H1 or H3.
2. **On occluded digits, K = 5 is as good as K = 10 at half the compute.** The §11 default of K = 10 was not changed. Changing it would need a decision-log entry.
3. **Halting needs a minimum step count** before it can be retested (H3 is retested in Phase 6).
4. **The learning-rate grid** was again at its upper edge for most configurations (all 7 in Stage B selected 3e-3). **Resolved by D30:** from Phase 3 on, the grid is {3e-4, 1e-3, 3e-3, 1e-2}, and a variant that diverges or fails in more than 1 of 5 seeds is never selected. That rule previously existed only in the report's expectation checks; selection now enforces it too. No Phase 0–2 selection changes.

## Next: Phase 3

Phase 3 (spec §10) extends the engine from single images to sequences:

- The token × inner-step loop with state carried between tokens (§4.7), and truncated BPTT.
- Copy, associative recall, and parity, compared with the RNN, GRU, and small Transformer baselines from Phase 0.
- **Exit:** recall-vs-length curves are recorded, and ABPNN solves the tasks at every length the RNN solves.

Phase 3 configurations use modulatory feedback (D28), fixed K (D29), and the learning-rate grid {3e-4, 1e-3, 3e-3, 1e-2} for every model (D30).
