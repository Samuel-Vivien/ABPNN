# ABPNN experiment report

- Runs directory: `runs/phase0`
- Generated: 2026-12-02T21:54:52Z
- Runs: 100 (100 ok, 0 diverged, 0 failed)
- Code versions: `c7fae731610e (uncommitted changes)`
- Values are mean ± standard deviation over seeds. Accuracies are percentages.

## Expectation checks

| Configuration | Expectation | Mean | Runs ok | Result |
| --- | --- | --- | --- | --- |
| copy_gru | test_acc ≥ 90.00% | 99.75% | 5/5 | PASS |
| copy_transformer | test_acc ≥ 90.00% | 100.00% | 5/5 | PASS |
| digits_gru | test_acc ≥ 93.00% | 95.56% | 5/5 | PASS |
| digits_mlp | test_acc ≥ 93.00% | 96.44% | 5/5 | PASS |
| digits_mlp_dense | test_acc ≥ 93.00% | 96.25% | 5/5 | PASS |
| digits_mlp_residual | test_acc ≥ 93.00% | 95.98% | 5/5 | PASS |
| digits_rnn | test_acc ≥ 93.00% | 96.16% | 5/5 | PASS |
| digits_sparse_rigl | test_acc ≥ 93.00% | 96.13% | 5/5 | PASS |
| digits_sparse_set | test_acc ≥ 93.00% | 96.00% | 5/5 | PASS |
| digits_sparse_static | test_acc ≥ 93.00% | 96.04% | 5/5 | PASS |
| parity_gru | test_acc ≥ 90.00% | 100.00% | 5/5 | PASS |
| recall_transformer | test_acc ≥ 90.00% | 99.99% | 5/5 | PASS |
| split_ewc | acc ≥ 90.00% | 98.31% | 5/5 | PASS |
| split_naive | acc ≥ 80.00% | 94.58% | 5/5 | PASS |
| split_replay | acc ≥ 90.00% | 98.02% | 5/5 | PASS |

**15 of 15 configurations meet their expectations.**

## Overview

MACs are inference multiply-accumulates per example (digits) or per token at the longest evaluated length (sequences); only matrix products are counted (§9.3).

| Configuration | Task | Model | Params | MACs | Primary | Mean ± SD | Runs ok | Train time (s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| copy_gru | copy | gru hidden 56, embedding 16 | 13k | 12.5k | test_acc | 99.75 ± 0.12 | 5/5 | 113.9 ± 2.4 |
| copy_transformer | copy | transformer d_model 24, 2 layers, 2 heads, d_ff 64, max_len 16 | 12.2k | 11.8k | test_acc | 100.00 ± 0.00 | 5/5 | 205.8 ± 25 |
| digits_gru | digits | gru hidden 40, 10 steps on a static input | 13.1k | 125k | test_acc | 95.56 ± 0.28 | 5/5 | 31.36 ± 0.85 |
| digits_mlp | digits | mlp 64-64-64-64 -> 10 (tanh, skip none) | 13.1k | 12.9k | test_acc | 96.44 ± 0.31 | 5/5 | 6.604 ± 0.53 |
| digits_mlp_dense | digits | mlp 64-64-64-64 -> 10 (tanh, skip dense) | 25.4k | 25.2k | test_acc | 96.25 ± 0.30 | 5/5 | 7.861 ± 0.33 |
| digits_mlp_residual | digits | mlp 64-64-64-64 -> 10 (tanh, skip residual) | 13.1k | 12.9k | test_acc | 95.98 ± 0.26 | 5/5 | 7.039 ± 0.28 |
| digits_rnn | digits | rnn hidden 83, 10 steps on a static input | 13.2k | 123k | test_acc | 96.16 ± 0.41 | 5/5 | 19.43 ± 1.3 |
| digits_sparse_rigl | digits | sparse_mlp 64-128-128-128 -> 10 (12288 edges, erk, rigl, tanh) | 14k | 13.6k | test_acc | 96.13 ± 0.23 | 5/5 | 12.13 ± 0.68 |
| digits_sparse_set | digits | sparse_mlp 64-128-128-128 -> 10 (12288 edges, erk, set, tanh) | 14k | 13.6k | test_acc | 96.00 ± 0.21 | 5/5 | 11.96 ± 0.15 |
| digits_sparse_static | digits | sparse_mlp 64-128-128-128 -> 10 (12288 edges, erk, static, tanh) | 14k | 13.6k | test_acc | 96.04 ± 0.48 | 5/5 | 11.32 ± 0.24 |
| occluded_gru | digits | gru hidden 40, 10 steps on a static input | 13.1k | 125k | test_acc | 91.89 ± 0.85 | 5/5 | 78.91 ± 2.7 |
| occluded_mlp | digits | mlp 64-64-64-64 -> 10 (tanh, skip none) | 13.1k | 12.9k | test_acc | 91.88 ± 0.60 | 5/5 | 16.74 ± 0.41 |
| occluded_rnn | digits | rnn hidden 83, 10 steps on a static input | 13.2k | 123k | test_acc | 90.51 ± 0.73 | 5/5 | 43.19 ± 7.4 |
| parity_gru | parity | gru hidden 56, embedding 16 | 12.6k | 12.2k | test_acc | 100.00 ± 0.00 | 5/5 | 87.96 ± 4.5 |
| parity_transformer | parity | transformer d_model 24, 2 layers, 2 heads, d_ff 64, max_len 12 | 11.7k | 11.4k | test_acc | 99.01 ± 2.15 | 5/5 | 150.6 ± 6.8 |
| recall_gru | recall | gru hidden 56, embedding 16 | 13.9k | 13k | test_acc | 36.75 ± 2.04 | 5/5 | 180.8 ± 13 |
| recall_transformer | recall | transformer d_model 24, 2 layers, 2 heads, d_ff 64, max_len 20 | 13k | 12.1k | test_acc | 99.99 ± 0.01 | 5/5 | 269.4 ± 25 |
| split_ewc | split_digits | mlp 64-64-64-64 -> 10 (tanh, skip none) | 13.1k | 12.9k | acc | 98.31 ± 0.18 | 5/5 | 5.912 ± 0.2 |
| split_naive | split_digits | mlp 64-64-64-64 -> 10 (tanh, skip none) | 13.1k | 12.9k | acc | 94.58 ± 1.56 | 5/5 | 1.456 ± 0.046 |
| split_replay | split_digits | mlp 64-64-64-64 -> 10 (tanh, skip none) | 13.1k | 12.9k | acc | 98.02 ± 0.55 | 5/5 | 1.636 ± 0.038 |

## Digit classification

| Configuration | test_acc | val_acc | test_loss | best_epoch | grad_norm_max |
| --- | --- | --- | --- | --- | --- |
| digits_gru | 95.56 ± 0.28 | 98.67 ± 0.20 | 0.2154 ± 0.023 | 45 ± 13 | 15.82 ± 3.2 |
| digits_mlp | 96.44 ± 0.31 | 98.64 ± 0.23 | 0.1389 ± 0.012 | 40.6 ± 16 | 1.912 ± 0.46 |
| digits_mlp_dense | 96.25 ± 0.30 | 98.71 ± 0.20 | 0.1501 ± 0.028 | 59 ± 29 | 2.321 ± 0.71 |
| digits_mlp_residual | 95.98 ± 0.26 | 98.46 ± 0.19 | 0.1412 ± 0.0088 | 32.8 ± 8.6 | 3.383 ± 0.59 |
| digits_rnn | 96.16 ± 0.41 | 98.81 ± 0.19 | 0.2009 ± 0.031 | 46 ± 15 | 18.99 ± 4.5 |
| digits_sparse_rigl | 96.13 ± 0.23 | 98.78 ± 0.12 | 0.1452 ± 0.0098 | 43.6 ± 16 | 1.747 ± 0.19 |
| digits_sparse_set | 96.00 ± 0.21 | 98.64 ± 0.36 | 0.146 ± 0.0089 | 37.8 ± 10 | 1.262 ± 0.13 |
| digits_sparse_static | 96.04 ± 0.48 | 98.64 ± 0.31 | 0.1449 ± 0.0059 | 42 ± 14 | 1.217 ± 0.1 |
| occluded_gru | 91.89 ± 0.85 | 95.31 ± 0.40 | 0.3034 ± 0.029 | 278 ± 14 | 8.667 ± 1.4 |
| occluded_mlp | 91.88 ± 0.60 | 95.49 ± 0.38 | 0.2879 ± 0.023 | 265 ± 20 | 2.975 ± 0.27 |
| occluded_rnn | 90.51 ± 0.73 | 94.48 ± 0.49 | 0.3438 ± 0.018 | 248.2 ± 45 | 8.775 ± 0.92 |

## Continual learning (split digits)

| Configuration | acc | bwt | fwt | forgetting | val_acc | val_bwt |
| --- | --- | --- | --- | --- | --- | --- |
| split_ewc | 98.31 ± 0.18 | -0.17 ± 0.13 | -1.57 ± 3.78 | 0.26 ± 0.12 | 98.98 ± 0.19 | -0.18 ± 0.36 |
| split_naive | 94.58 ± 1.56 | -5.38 ± 1.96 | -1.88 ± 4.85 | 5.38 ± 1.96 | 95.34 ± 1.63 | -5.56 ± 2.15 |
| split_replay | 98.02 ± 0.55 | -1.24 ± 0.58 | -0.79 ± 5.31 | 1.29 ± 0.60 | 98.88 ± 0.32 | -1.13 ± 0.28 |

## Sequence task: copy

Token accuracy on target positions, by task size n.

| Configuration | test_acc | test_seq_acc | n = 2 | n = 4 | n = 6 | n = 8 |
| --- | --- | --- | --- | --- | --- | --- |
| copy_gru | 99.75 ± 0.12 | 98.14 ± 0.85 | 100.00 ± 0.00 | 100.00 ± 0.01 | 99.95 ± 0.05 | 99.04 ± 0.45 |
| copy_transformer | 100.00 ± 0.00 | 100.00 ± 0.00 | 100.00 ± 0.00 | 100.00 ± 0.00 | 100.00 ± 0.00 | 100.00 ± 0.00 |

## Sequence task: parity

Token accuracy on target positions, by task size n.

| Configuration | test_acc | test_seq_acc | n = 4 | n = 8 | n = 12 |
| --- | --- | --- | --- | --- | --- |
| parity_gru | 100.00 ± 0.00 | 100.00 ± 0.00 | 100.00 ± 0.00 | 100.00 ± 0.00 | 100.00 ± 0.00 |
| parity_transformer | 99.01 ± 2.15 | 99.01 ± 2.15 | 100.00 ± 0.00 | 100.00 ± 0.00 | 97.04 ± 6.45 |

## Sequence task: recall

Token accuracy on target positions, by task size n.

| Configuration | test_acc | test_seq_acc | n = 2 | n = 4 | n = 6 | n = 8 |
| --- | --- | --- | --- | --- | --- | --- |
| recall_gru | 36.75 ± 2.04 | 6.01 ± 1.92 | 57.08 ± 4.42 | 35.98 ± 2.87 | 29.33 ± 0.70 | 24.62 ± 0.22 |
| recall_transformer | 99.99 ± 0.01 | 99.98 ± 0.04 | 100.00 ± 0.00 | 99.99 ± 0.01 | 100.00 ± 0.00 | 99.98 ± 0.04 |

