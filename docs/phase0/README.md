# Phase 0: Foundations

This page tracks Phase 0 of the roadmap (spec §10) and fixes the evaluation protocol that later phases reuse. All protocol details below are implemented in code; file references point to the implementation.

## Status

| Deliverable (spec §10) | State |
| --- | --- |
| Literature review (§14): record what has been tested and what remains novel | First pass done: [literature_review.md](literature_review.md). The novelty statement holds provisionally; follow-up items are listed there. |
| Evaluation harness: Tier 1 datasets, metrics, seeds, logging (§12.3) | Done |
| Baselines: MLP, dense RNN/GRU, static sparse network, RigL, EWC, small Transformer | Done. SET, replay, and MLPs with skip connections are also implemented. |
| Pre-register success margins for H1–H10 | Drafted in [preregistration.md](preregistration.md). **Awaiting confirmation.** |
| Resolve O3 and O4 | Done: D19 and D20 in the spec's decision log |
| **Exit:** baselines reach their expected accuracy, and the harness produces comparable reports | **Met on 2026-12-02.** 100 of 100 runs succeeded, and 15 of 15 configurations with an expectation met it. See [Results](#results) and [baseline_report.md](baseline_report.md). |

## Decisions made in Phase 0

These are recorded in the spec's decision log (§15).

- **D19, gradients (was O3).** LibTorch, the PyTorch C++ API, version 2.12 or later. It requires C++20, so the project builds as C++20.
- **D20, prototyping (was O4).** No separate Python prototype. All model, training, and evaluation code is C++.
- **D21, Tier 1 digit data.** The full UCI optdigits set rather than scikit-learn's 1,797-image subset. That subset is the UCI test file, so using it alone would leave no independent test set.
- **D22, split-digits scenario.** Task-incremental is the primary scenario and class-incremental the secondary one.
- **Custom AdamW.** The optimizer is a local AdamW (`src/abpnn/train/optim.cpp`) that matches `torch::optim::AdamW` (a test checks this). It also adds two operations:
  - resetting the optimizer state of individual weights, needed for rewiring
  - per-weight learning-rate scales, needed for the protected learning rate in §5.5

## Protocol

### Data

- **Digits:** UCI optdigits, 8×8 images with pixel counts 0–16, scaled to [0, 1] (`src/abpnn/data/digits.cpp`).
  - The test set is `optdigits.tes`: 1,797 images written by people who do not appear in the training file.
  - The validation set is a 15% split of `optdigits.tra`, stratified by class and drawn with `task.split_seed` = 0. This seed is independent of the run seed, so every model and seed sees the same split.
  - Each run records a fingerprint of the parsed data.
- **Occluded digits (H1, H3):** one 4×4 patch per image, a quarter of the image, set to 0 ("erased").
  - Training images get a new patch in every batch, drawn from the run seed.
  - Validation and test patches are fixed by `task.occlusion.seed`, so every model is evaluated on identical images.
- **Split digits (H6, H7):** five tasks, {0,1}, {2,3}, {4,5}, {6,7}, {8,9}, trained one after another for 20 epochs each.
  - The optimizer is reset at the start of each task.
  - Task-incremental: predictions are restricted to the current task's two classes.
  - Class-incremental (`task.scenario = "class"`): all ten classes, always.
- **Sequence tasks (Phase 3, H4):** generated sequences (`src/abpnn/data/sequence_tasks.cpp`). Each task has a size n.

  | Task | Input | Target | Configured sizes |
  | --- | --- | --- | --- |
  | Copy | n symbols (alphabet 8), a delimiter, blanks | The n symbols, after the delimiter | n = 2, 4, 6, 8 |
  | Associative recall | n key-value pairs (16 keys, 16 values), then 4 queried keys | Each queried key's value | n = 2, 4, 6, 8 |
  | Parity | n random bits | Their parity, at the last position | Train n = 2–12, evaluate n = 4, 8, 12 |

  Each batch is drawn at one size, chosen uniformly from the training sizes. The evaluation sets are fixed per size (1,000 sequences each), independent of the run seed.

### Training and model selection

- **Defaults (§11):** AdamW with learning rate 1e-3, weight decay 1e-4 on weight matrices only, gradient-norm clip 1.0, and batch size 64. Single-threaded LibTorch.
- **Weight initialization:** Glorot uniform. Sparse layers use the fan-in and fan-out of their active weights.
- **Digits:** 100 epochs for clean digits and 300 for occluded digits. Occluded runs were still improving at 100 epochs. The checkpoint with the best validation accuracy is restored before testing, so the test set is used once per run.
- **Split digits:** a fixed number of epochs per task, with no early stopping. Hyperparameters such as the EWC λ are tuned on the validation accuracy matrix, never on the test matrix.
- **Sequences:** 20,000 steps. The model is evaluated every 1,000 steps on validation data, and the best checkpoint is restored before testing.
- **Seeds:** 0–4 for every configuration.
  - With the same seed, configuration, build, and thread count, results are bit-identical (tested).
  - Every random stream (shuffling, occlusion, masks, sequence generation) has its own seed, derived from the run seed and a label (`src/abpnn/common/rng.cpp`).

### Metrics

- **Classification:** test accuracy (primary), test loss, and validation accuracy.
- **Continual learning:** R[i][j] is the test accuracy on task j after training on tasks 0..i. From R (`src/abpnn/eval/metrics.cpp`):
  - ACC, the average final accuracy (primary)
  - BWT, backward transfer, where negative values mean forgetting (Lopez-Paz & Ranzato 2017)
  - FWT, forward transfer, measured against the untrained model
  - forgetting (Chaudhry et al. 2018)

  The full matrix is stored in each run's `summary.json`.
- **Sequences:** token accuracy on target positions, which is the primary metric averaged over sizes. Also sequence accuracy (all targets in a sequence correct), and both metrics at every size. Accuracy at each size gives the "recall vs. length" curve.
- **Stability:** a run whose loss stops being finite is marked "diverged". The report fails any configuration where more than 1 run in 5 diverges or fails (§7.3). The largest gradient norm is logged.

### Compute accounting (§9.3)

- **Inference MACs:** multiply-accumulates in matrix products, per example (digits) or per token (sequences). Elementwise operations are not counted.
- **Training compute:** estimated as 3 × inference MACs × examples seen, because forward plus backward is about three forward passes.
- **Wall-clock time** is reported separately.

### Baselines and matching

At Tier 1 the ABPNN budget is E_max = 12,288 edges. With K = 10 inner steps, that is about 123,000 MACs per digit image.

| Configuration | Model | Learned parameters | MACs per image | Isolates |
| --- | --- | --- | --- | --- |
| `digits_mlp` | 64-64-64-64 tanh MLP | 13,130 | 12,928 | Value of recurrence and feedback. Matches ABPNN on parameters, not on compute. |
| `digits_mlp_residual` | Same, identity skips | 13,130 | 12,928 | Same, with skip connections |
| `digits_mlp_dense` | Same, learned skips from all earlier layers | 25,418 | 25,216 | Feedforward analogue of long-range edges |
| `digits_rnn` | tanh RNN, hidden 83, 10 steps | 13,207 | 122,840 | Generic recurrence. Matches on parameters and compute. |
| `digits_gru` | GRU, hidden 40, 10 steps | 13,130 | 125,200 | Same, with gating |
| `digits_sparse_static` | Sparse 64-128-128-128, 12,288 random fixed edges | 13,962 | 13,568 | Value of learned structure |
| `digits_sparse_set`, `digits_sparse_rigl` | Same, rewired every 100 steps (SET, RigL) | 13,962 | 13,568 | Structural plasticity vs. established methods |
| `occluded_*` | MLP, RNN, GRU on occluded digits | as above | as above | Comparators for H1 |
| `split_naive`, `split_ewc`, `split_replay` | MLP with no protection, EWC (λ = 1000), replay (50 examples per task) | 13,130 | 12,928 | Comparators for H6 and H7 |
| `copy_*`, `recall_*`, `parity_*` | GRU (hidden 56) and Transformer (d_model 24, 2 layers) | about 12–14k | about 11–13k per token | Comparators for Phase 3 and H4 |

## Running the exit check

```sh
build/bin/abpnn suite configs/phase0 --jobs 4
```

This takes roughly 30 minutes on a 4-core laptop CPU and writes `runs/phase0/report.md`.

- A finished run is reused only if its configuration, including overrides, is unchanged. Editing a configuration re-runs its seeds.

- The report's **Expectation checks** table is the exit criterion.
- The thresholds in each configuration's `expect` block are sanity floors below published results, with the source quoted in the configuration.
- The occluded-digit runs, `recall_gru`, and `parity_transformer` have no published reference, so Phase 0 records their values without checking them.

When the run is done:

1. Copy the report to `docs/phase0/baseline_report.md`.
2. Add any failed expectation to the decision log, as revise, drop, or continue with a reason (§10).

## Results

Run on 2026-12-02: 20 configurations × 5 seeds, CPU, LibTorch 2.12.1. All 100 runs finished, none diverged, and all 15 expectation checks passed. The full tables are in [baseline_report.md](baseline_report.md).

Test results are the mean ± standard deviation over 5 seeds.

| Task | Results |
| --- | --- |
| Clean digits | MLP 96.44 ± 0.31; residual MLP 95.98 ± 0.26; dense-skip MLP 96.25 ± 0.30; RNN 96.16 ± 0.41; GRU 95.56 ± 0.28; sparse static, SET, and RigL 96.04 ± 0.48, 96.00 ± 0.21, and 96.13 ± 0.23 |
| Occluded digits (300 epochs) | MLP 91.88 ± 0.60; GRU 91.89 ± 0.85; RNN 90.51 ± 0.73 |
| Split digits, task-incremental | No protection: ACC 94.58 ± 1.56, BWT −5.38 ± 1.96. EWC: ACC 98.31 ± 0.18, BWT −0.17 ± 0.13. Replay: ACC 98.02 ± 0.55, BWT −1.24 ± 0.58. |
| Copy (n ≤ 8) | GRU 99.75 ± 0.12; Transformer 100.00 ± 0.00 |
| Parity (n ≤ 12) | GRU 100.00 ± 0.00; Transformer 99.01 ± 2.15 (one seed reached 85.5% at n = 12) |
| Associative recall (n ≤ 8) | Transformer 99.99 ± 0.01. GRU 36.75 ± 2.04, falling from 57% at n = 2 to 25% at n = 8. |

### Observations that affect later phases

1. **Validation and test differ by about 2.5 points on digits.** Validation accuracy is about 98.6% and test about 96.1%. The validation images come from the training writers, while the test writers are new. Model selection is unaffected because every model faces the same shift, but quote results on test only.
2. **Recurrence alone does not help on occluded digits.** The GRU ties the MLP (91.89 vs. 91.88), and the RNN is 1.4 points lower. To support H1, ABPNN therefore needs about 92.9% or more.
3. **The occluded budget may still be short for the MLP.** At 300 epochs the GRU and RNN have levelled off, but the MLP was still improving slowly: on seed 0, validation accuracy rose 2.3 points from epoch 200 to 300. Before H1, consider a learning-rate schedule such as cosine decay, so that every model converges within the budget.
4. **Rewiring shows no measurable benefit at this budget.** Static sparse, SET, and RigL are within one standard deviation of each other and of the dense MLP. H5 is then unlikely to show a difference on clean digits at E_max = 12,288. Consider adding a harder setting before Phase 5: a lower budget (RigL's gains appear at high sparsity) or occluded digits.
5. **EWC almost eliminates forgetting in the task-incremental setting** (BWT −0.17). This makes it a strong comparator for H6. Class-incremental evaluation (D22) is where methods are likely to differ.
6. **Copy and parity are saturated at these sizes.** Both models solve them within the first 1,000 steps. Phase 3 needs larger sizes and a length-generalization split (train short, test long) for these tasks to separate models.
7. **The GRU fails associative recall at every size.** Its validation accuracy stopped improving by step 1,000. That matches the known recall gap of fixed-size recurrent states (Arora et al. 2023), and the Transformer solves the same data, so the data are not at fault. Before H4, give the GRU the pre-registered learning-rate sweep, and add the plastic-LSTM baseline from the literature review.
8. **Throughput on the development laptop (Intel i5-1130G7, no GPU):** 2–80 s per digit run, 1.5–3 min per GRU sequence run, and 2.5–4.5 min per Transformer sequence run, single-threaded.

**Record-keeping note:** the summaries from the first run predate the `config_input` field. That field was added afterwards, and only after checking every value against the configuration that run had recorded in its own `config.json`.

## Configuration reference

Configurations are JSON. Every key has a default, and the defaults actually used are written to each run's `config.json`.

| Key | Default | Meaning |
| --- | --- | --- |
| `name`, `description`, `seeds`, `threads`, `expect` | file name, "", [0..4], 1, none | Run identity, seeds, LibTorch threads, and expectation floors (`{"metric": {"min": x}}`) |
| `task.type` | digits | `digits`, `split_digits`, `copy`, `recall`, or `parity` |
| `task.val_fraction`, `task.split_seed` | 0.15, 0 | Digit validation split |
| `task.occlusion.{patch, fill, train, eval, seed}` | 4, 0.0, true, true, 0 | Occlusion. It is enabled when the section is present. |
| `task.tasks`, `task.scenario` | five pairs, task | Split digits |
| `task.{train_sizes, eval_sizes, eval_count, data_seed}` | [2,4,6,8], train sizes, 1000, 0 | Sequence tasks |
| `task.alphabet` / `task.{keys, values, queries}` / `task.mode` | 8 / 16, 16, 4 / final | Copy / recall / parity |
| `model.type` | mlp | `mlp`, `sparse_mlp`, `rnn`, `gru`, or `transformer` |
| `model.{hidden, activation, skip}` | [64,64,64], tanh, none | MLP |
| `model.{hidden, edge_budget, distribution, mode, update_interval, drop_fraction, end_fraction}` | [128,128,128], 12288, erk, static, 100, 0.3, 0.75 | Sparse MLP |
| `model.{hidden_size, steps, embed_dim}` | 40, 10, 16 | RNN/GRU. `steps` applies to images, `embed_dim` to tokens. |
| `model.{d_model, layers, heads, d_ff}` | 24, 2, 2, 64 | Transformer |
| `train.{batch_size, lr, weight_decay, grad_clip}` | 64, 1e-3, 1e-4, 1.0 | All trainers |
| `train.{epochs, select, log_every}` | 100, best_val, 10 | Digits |
| `train.{steps, eval_every}` | 10000, 500 | Sequences |
| `train.save_checkpoint` | true | Write `model.pt` |
| `continual.{strategy, epochs_per_task, reset_optimizer}` | naive, 20, true | Split digits: `naive`, `ewc`, or `replay` |
| `continual.ewc.{lambda, fisher, samples, mode, gamma}` | 100, expected, 500, separate, 1.0 | EWC. `fisher` is `expected` or `empirical`; `mode` is `separate` or `online`. |
| `continual.replay.{per_task, batch_size}` | 50, 64 | Replay memory per task, and replayed examples per batch |
