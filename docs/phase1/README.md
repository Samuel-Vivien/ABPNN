# Phase 1: Core recurrent engine

This page tracks Phase 1 of the roadmap (spec §10): the ABPNN engine with a fixed topology, trained with BPTT, and the first hypothesis results.

## Status

| Deliverable (spec §10) | State |
| --- | --- |
| Implement §4 with a fixed topology, without fast traces or structural plasticity, trained with BPTT | Done: `src/abpnn/models/abpnn_net.cpp` and `topology.cpp` |
| Pass all invariants in §4.9 | Done: `tests/test_abpnn.cpp` (see [Tests](#tests)) |
| Topology ablations at a fixed budget | Done: see [Results](#results) |
| Optional: reservoir baseline | Done: `reservoir_full` |
| **Exit:** invariants pass, and first-pass results for H1 and H2 are recorded | **Met on 2026-12-03.** H1 is not supported. H2 is supported only by construction at K = 3 and not supported at K = 10. See [Results](#results). |

## The engine

ABPNN at Tier 1 has N = 4 layers × 64 neurons = 256 neurons. A fixed set of E_max = 12,288 directed edges connects them, and every edge has its own slow weight w_ij. For each input, the state starts at 0 and runs K inner steps (§4.4):

```
z(t)   = S x(t) + b + I          S = W ∘ M   (weights masked by the edge set)
x(t+1) = (1 − α) x(t) + α tanh(z(t))
logits = R x_L(K) + b_out        (linear readout from layer 4)
```

- **Input (§4.5).**
  - Drive mode (default): each pixel is added to the pre-activation of one layer-1 neuron, so I is the image on layer 1 and 0 elsewhere.
  - Clamp mode (`model.input = "clamp"`): layer 1 is fixed to the image. No edges end in layer 1, because they would have no effect.
- **Edge set (§4.2, §11).** Every possible edge belongs to one of five topology classes: forward-adjacent, forward long-range, lateral, backward-adjacent, and backward long-range.
  - The budget is split across classes by weight; the default is 50 / 10 / 15 / 15 / 10%.
  - Each class's edges are drawn uniformly from its possible edges with the run's topology seed.
  - There are no self-connections.
  - The default split gives 6,144 / 1,229 / 1,843 / 1,843 / 1,229 edges.
  - Ablations set class weights to 0. The rest are rescaled proportionally at the same budget (D24).
- **Initialization (§11).** Glorot uniform per edge, using the target's fan-in and the source's fan-out.
  - Forward edges alone form no cycle, so the spectral radius of S comes from lateral and backward edges.
  - Those edges are scaled down until the spectral radius is at most 0.9. With the default topology, the radius starts at about 1.01 and the recurrent edges are scaled by about 0.77.
- **Training.** BPTT through all K steps, done by LibTorch's automatic differentiation. Optimizer: AdamW. Absent edges receive exactly zero gradient and stay at exactly zero weight.
- **Implementation (§12.2).** A dense, masked 256 × 256 matrix, so each inner step is one matrix product.
  - MACs are counted for active edges only: K × 12,288 + 640 for the readout = 123,520 per image at K = 10. The dense product actually computes 65,536 per step.
- **Stability statistics (§7.3).** Recorded on evaluation batches and logged every epoch:
  - the spectral radius of S
  - the final-step residual RMS(x(K) − x(K−1))
  - the activation RMS
  - the oscillation fraction: neurons whose change reverses direction between the last two steps

  Full monitoring and the stability safeguards are Phase 2.
- **Reservoir variant** (`model.train_edges = false`): strengths and biases stay at their initial values, and only the readout is trained.

### Configuration keys

`model.type = "abpnn"` with:

| Key | Default |
| --- | --- |
| `layers` | 4 |
| `width` | 64 (must equal the number of input features) |
| `steps` (K) | 10 |
| `alpha` | 0.5 |
| `activation` | tanh |
| `input` | drive |
| `edge_budget` | 12288 |
| `allocation.{forward_adjacent, forward_long, lateral, backward_adjacent, backward_long}` | 0.5, 0.1, 0.15, 0.15, 0.1 |
| `spectral_radius` | 0.9 |
| `train_edges` | true |

## Tests

All tests are in `tests/test_abpnn.cpp` and pass.

| Requirement | Test |
| --- | --- |
| §4.9.1 MLP equivalence: clamped input, forward-adjacent edges only, α = 1. After L − 1 steps, layer L equals the MLP with the same weights. | `invariant_mlp_equivalence` (double precision, tolerance 1e-12) |
| §4.9.2 Acyclic settling: with forward edges only, the state stops changing after L − 1 steps (clamp), or after L steps in drive mode, where the input takes one step to enter layer 1 | `invariant_acyclic_settling` (bit-exact) |
| §4.9.3 Masking: absent edges carry no signal and receive no gradient | `invariant_masking` |
| §4.9.4 Budgets: exactly E_max edges with slow weights | `invariant_budget`, `allocation_matches_the_tier1_defaults` |
| §4.9.5 Determinism | `invariant_determinism`, plus the harness test `same_seed_gives_identical_results` |
| §12.4 Gradient check of BPTT against finite differences, N ≈ 8 | `bptt_gradient_matches_finite_differences` (N = 9, all 81 weights and 9 biases, error < 1e-8) |
| §12.4 Stability smoke test: activations bounded over 10,000 inner steps at initialization | `stability_smoke_10000_steps` |

## Experiments

All runs use 5 seeds (0–4) and 12,288 edges. Configurations are in `configs/phase1/`, and the full report is [report.md](report.md).

| Group | Configurations | Task and budget | Tuning |
| --- | --- | --- | --- |
| H1 | `h1_abpnn_full` (subject), `h1_abpnn_forward`, `h1_mlp`, `h1_mlp_wide`, `h1_rnn`, `h1_gru` | Occluded digits, 300 epochs, K = 10 | Learning rate ∈ {3e-4, 1e-3, 3e-3}, selected on validation (D26) |
| H2 | `h2_abpnn_full_k3` vs. `h2_abpnn_nolong_k3` (primary); the same pair at K = 10 (secondary) | Clean digits, 100 epochs | Same sweep |
| Ablations | `ablation_fa`, `ablation_long`, `ablation_lateral`, `ablation_backward`, `ablation_full` | Clean digits, K = 10, 100 epochs | Learning rate 1e-3 (exploratory) |
| Inner steps | `steps_{full,nolong}_k{4,5}` | Clean digits, 100 epochs | Learning rate 1e-3 (exploratory) |
| Baselines | `reservoir_full`, `digits_mlp_wide` (compute-matched MLP on clean digits) | Clean digits, 100 epochs | Learning rate 1e-3 |

### Note on H2, recorded before any result

In drive mode, the input reaches layer 1 in the first inner step and then needs three more steps through adjacent edges to reach layer 4.

- Without long-range edges, the readout at K = 3 therefore cannot depend on the input at all, so the comparator is at chance by construction.
- H2's pre-registered primary comparison, at K = 3, is decided by this path-length argument (§4.7) rather than by learning. The pre-registration's rationale counted 3 steps, which holds for clamp mode, not for the drive mode used here.
- The verdict is recorded as pre-registered.
- The informative evidence is the K = 4, 5, and 10 comparisons, where both networks can see the input.

## Results

Run on 2026-12-03 with LibTorch 2.12.1 on a CPU. All 205 runs finished, and none diverged or failed.

- The exact verdict output is in [verdicts.txt](verdicts.txt).
- The full tables are in [report.md](report.md).
- Values below are test accuracy, mean ± standard deviation over 5 seeds, for the learning rate selected on validation data.

### H1: lateral and backward edges on occluded digits — not supported

Full ABPNN reached **90.82 ± 1.03%**. Each row is a separate pre-registered superiority test, with a margin of +1.0 point and p < 0.05.

| Comparator | Comparator accuracy | Full ABPNN minus comparator (points) | One-sided p |
| --- | --- | --- | --- |
| (a) Forward-only ABPNN, same budget and K | 91.13 ± 0.14 | −0.31 | 0.73 |
| (b) MLP, parameter-matched | 91.88 ± 0.60 | −1.06 | 0.95 |
| (b) MLP, compute-matched (64-230-230-230) | 92.73 ± 0.20 | −1.91 | 0.99 |
| (c) RNN | 90.78 ± 0.74 | +0.03 | 0.48 |
| (c) GRU | 92.20 ± 0.49 | −1.38 | 0.98 |

Adding lateral and backward edges did not help on occluded digits. Full ABPNN is below three of the comparators and ties the other two.

### H2: long-range edges when inner steps are few

| Comparison | Full topology | No long-range edges | Difference (points) | Verdict |
| --- | --- | --- | --- | --- |
| Primary, K = 3 (margin +2.0) | 96.17 ± 0.27 | 10.12 ± 0.05 (chance) | +86.05 | **Supported**, by construction (see [the note above](#note-on-h2-recorded-before-any-result)) |
| Secondary, K = 10 (margin +0.5) | 96.22 ± 0.43 | 96.43 ± 0.30 | −0.21 | **Not supported** |
| Exploratory, K = 4 | 95.90 ± 0.27 | 95.70 ± 0.32 | +0.20 | — |
| Exploratory, K = 5 | 96.00 ± 0.23 | 95.83 ± 0.32 | +0.17 | — |

- **What the long-range edges did:** they made a small K workable, as §4.7 predicts. Once the network without them can reach layer 4 (K ≥ 4), it does as well within noise.
- **K and accuracy:** on clean digits, accuracy barely changes with K. The full topology scores 96.17% at K = 3 and 96.22% at K = 10, at less than a third of the compute.

### Topology ablations on clean digits (exploratory, K = 10)

| Topology (12,288 edges each) | Test accuracy |
| --- | --- |
| Forward-adjacent only | 96.14 ± 0.38 |
| + forward long-range | 96.22 ± 0.45 |
| + lateral | 96.05 ± 0.23 |
| + backward | 96.14 ± 0.28 |
| Full (§11) | 96.24 ± 0.46 |
| Reservoir (fixed random strengths, trained readout) | 90.95 ± 1.16 |
| Compute-matched MLP (`digits_mlp_wide`) | 96.52 ± 0.26 |

Every topology is within noise of every other one and of the MLP baselines from Phase 0 (96.0–96.5%). Clean 8×8 digits do not separate these mechanisms. Training the strengths is worth about 5 points over the reservoir.

### Stability: training pushes feedback into a regime that does not settle

These are the §7.3 statistics on the validation set at the end of training. (An earlier version of this page said test set; the trainer evaluates validation last, so the statistics describe validation data.) The spectral radius of S starts at or below 0.9 in every configuration.

| Configuration | Spectral radius after training | Final-step residual | Neurons reversing direction on the last step |
| --- | --- | --- | --- |
| H1 full ABPNN (occluded, learning rate 3e-3) | 2.79 ± 0.28 | 0.135 | 11.4% |
| H1 forward-only ABPNN | 0.00 (no cycles) | 0.020 | 0.7% |
| Ablation: + lateral only | 0.91 ± 0.11 | 0.038 | 4.8% |
| Ablation: + backward | 2.28 ± 0.12 | 0.066 | 5.0% |
| Ablation: full | 2.13 ± 0.12 | 0.066 | 5.8% |
| H2 full, K = 3 | 3.10 ± 0.18 | 0.227 | 31.9% |

- **What happens:** gradient descent drives the spectral radius well above 1 whenever backward edges exist, and nothing in Phase 1 constrains it during training.
- **Consequence:** at readout time the network with feedback has not settled; it is still moving and partly oscillating. Activations stay bounded because tanh saturates, and no run diverged.
- **What H1 tested:** feedback in this unconstrained regime. That fits the result, but it is not proven to be the cause.

### Observations that affect the next phases

1. **The H1 result calls for Phase 2's safeguards first.** Phase 2 adds the stability safeguards of §7 and compares three feedback modes:
   - Driving (the current mode).
   - Modulatory, where feedback scales activity rather than adding to it.
   - Predictive.

   The safeguards include keeping the spectral radius constrained during training, not only at initialization. The roadmap already retests H1 in Phase 2. That will be a second test of the same hypothesis, so it must be reported as such, with both results kept.
2. **H2's pre-registered primary metric is degenerate**, as recorded before the runs. For future rounds, consider amending it through the decision log to an informative K, such as K = 4 or 5 in drive mode. The current verdict stands.
3. **The learning-rate grid may be too low.** Eight of ten tuned configurations selected the largest rate, 3e-3. That includes both ABPNN H1 variants and the GRU and RNN comparators, so the bias does not favor one side. Extending the grid upward should be decided in the decision log before the next hypothesis runs, not after.
4. **Clean digits are saturated at about 96%** for every model. Topology effects need a harder task: occluded digits, the sequence tasks of Phase 3, or a smaller budget.
5. **ABPNN costs about 10× the MLP's compute at K = 10 for no gain so far.** ABPNN uses 123,520 MACs per image, against 12,928 for the parameter-matched MLP. Training time per run:
   - Clean digits: 35 s, against 6.6 s for the MLP and 12.5 s for the compute-matched MLP.
   - Occluded digits: 151 s, against 21 s for the MLP, 48 s for the compute-matched MLP, and 100 s for the GRU.

   The compute-matched MLP is the strongest baseline so far.

## Next: Phase 2

Phase 2 (spec §10) adds the following, then retests H1 and tests H3:

- Stability safeguards and full monitoring (§7), including a spectral constraint during training.
- The modulatory and predictive feedback modes, compared with driving (decision O7).
- A K sweep and adaptive halting (decision O8).
