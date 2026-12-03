# ABPNN experiment report

- Runs directory: `runs/phase1`
- Generated: 2026-12-03T19:36:22Z
- Runs: 205 (205 ok, 0 diverged, 0 failed)
- Code versions: `fdf4fe4a5950 (uncommitted changes)`
- Values are mean ± standard deviation over seeds. Accuracies are percentages.

## Expectation checks

| Configuration | Expectation | Mean | Runs ok | Result |
| --- | --- | --- | --- | --- |
| digits_mlp_wide | test_acc ≥ 93.00% | 96.52% | 5/5 | PASS |

**1 of 1 configurations meet their expectations.**

## Tuned configurations

Each configuration was run at every value of its `tune` settings. The selected setting has the best mean validation accuracy; its test results are the ones used in comparisons.

| Configuration | Selected setting | val_acc | Test result | Variants |
| --- | --- | --- | --- | --- |
| h1_abpnn_forward | train.lr=0.003 | 95.35 ± 0.40 | test_acc 91.13 ± 0.14 | 3 |
| h1_abpnn_full | train.lr=0.003 | 94.86 ± 0.10 | test_acc 90.82 ± 1.03 | 3 |
| h1_gru | train.lr=0.003 | 96.08 ± 0.46 | test_acc 92.20 ± 0.49 | 3 |
| h1_mlp | train.lr=0.001 | 95.49 ± 0.38 | test_acc 91.88 ± 0.60 | 3 |
| h1_mlp_wide | train.lr=0.0003 | 96.05 ± 0.34 | test_acc 92.73 ± 0.20 | 3 |
| h1_rnn | train.lr=0.003 | 95.14 ± 0.26 | test_acc 90.78 ± 0.74 | 3 |
| h2_abpnn_full_k10 | train.lr=0.003 | 98.81 ± 0.08 | test_acc 96.22 ± 0.43 | 3 |
| h2_abpnn_full_k3 | train.lr=0.003 | 98.74 ± 0.34 | test_acc 96.17 ± 0.27 | 3 |
| h2_abpnn_nolong_k10 | train.lr=0.003 | 98.85 ± 0.20 | test_acc 96.43 ± 0.30 | 3 |
| h2_abpnn_nolong_k3 | train.lr=0.0003 | 10.14 ± 0.00 | test_acc 10.12 ± 0.05 | 3 |

## Overview

MACs are inference multiply-accumulates per example (digits) or per token at the longest evaluated length (sequences); only matrix products are counted (§9.3).

| Configuration | Task | Model | Params | MACs | Primary | Mean ± SD | Runs ok | Train time (s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ablation_backward | digits | abpnn 4x64, K 10, alpha 0.5, tanh, drive, 12288 edges (forward_adjacent 8192 forward_long 0 lateral 0 backward_adjacent 2458 backward_long 1638) | 13.2k | 124k | test_acc | 96.14 ± 0.28 | 5/5 | 32.54 ± 0.71 |
| ablation_fa | digits | abpnn 4x64, K 10, alpha 0.5, tanh, drive, 12288 edges (forward_adjacent 12288 forward_long 0 lateral 0 backward_adjacent 0 backward_long 0) | 13.2k | 124k | test_acc | 96.14 ± 0.38 | 5/5 | 30.76 ± 0.23 |
| ablation_full | digits | abpnn 4x64, K 10, alpha 0.5, tanh, drive, 12288 edges (forward_adjacent 6144 forward_long 1229 lateral 1843 backward_adjacent 1843 backward_long 1229) | 13.2k | 124k | test_acc | 96.24 ± 0.46 | 5/5 | 35.15 ± 0.82 |
| ablation_lateral | digits | abpnn 4x64, K 10, alpha 0.5, tanh, drive, 12288 edges (forward_adjacent 9452 forward_long 0 lateral 2836 backward_adjacent 0 backward_long 0) | 13.2k | 124k | test_acc | 96.05 ± 0.23 | 5/5 | 36.84 ± 1 |
| ablation_long | digits | abpnn 4x64, K 10, alpha 0.5, tanh, drive, 12288 edges (forward_adjacent 10240 forward_long 2048 lateral 0 backward_adjacent 0 backward_long 0) | 13.2k | 124k | test_acc | 96.22 ± 0.45 | 5/5 | 34.64 ± 1.1 |
| digits_mlp_wide | digits | mlp 64-230-230-230 -> 10 (tanh, skip none) | 124k | 123k | test_acc | 96.52 ± 0.26 | 5/5 | 12.48 ± 0.18 |
| h1_abpnn_forward__train.lr=0.0003 | digits | abpnn 4x64, K 10, alpha 0.5, tanh, drive, 12288 edges (forward_adjacent 10240 forward_long 2048 lateral 0 backward_adjacent 0 backward_long 0) | 13.2k | 124k | test_acc | 88.71 ± 0.83 | 5/5 | 115.5 ± 6.9 |
| h1_abpnn_forward__train.lr=0.001 | digits | abpnn 4x64, K 10, alpha 0.5, tanh, drive, 12288 edges (forward_adjacent 10240 forward_long 2048 lateral 0 backward_adjacent 0 backward_long 0) | 13.2k | 124k | test_acc | 91.75 ± 0.48 | 5/5 | 136.5 ± 6 |
| h1_abpnn_forward__train.lr=0.003 | digits | abpnn 4x64, K 10, alpha 0.5, tanh, drive, 12288 edges (forward_adjacent 10240 forward_long 2048 lateral 0 backward_adjacent 0 backward_long 0) | 13.2k | 124k | test_acc | 91.13 ± 0.14 | 5/5 | 118.4 ± 20 |
| h1_abpnn_full__train.lr=0.0003 | digits | abpnn 4x64, K 10, alpha 0.5, tanh, drive, 12288 edges (forward_adjacent 6144 forward_long 1229 lateral 1843 backward_adjacent 1843 backward_long 1229) | 13.2k | 124k | test_acc | 88.67 ± 0.51 | 5/5 | 118.1 ± 3.8 |
| h1_abpnn_full__train.lr=0.001 | digits | abpnn 4x64, K 10, alpha 0.5, tanh, drive, 12288 edges (forward_adjacent 6144 forward_long 1229 lateral 1843 backward_adjacent 1843 backward_long 1229) | 13.2k | 124k | test_acc | 91.04 ± 0.41 | 5/5 | 132.1 ± 9.4 |
| h1_abpnn_full__train.lr=0.003 | digits | abpnn 4x64, K 10, alpha 0.5, tanh, drive, 12288 edges (forward_adjacent 6144 forward_long 1229 lateral 1843 backward_adjacent 1843 backward_long 1229) | 13.2k | 124k | test_acc | 90.82 ± 1.03 | 5/5 | 150.7 ± 2.3 |
| h1_gru__train.lr=0.0003 | digits | gru hidden 40, 10 steps on a static input | 13.1k | 125k | test_acc | 89.49 ± 0.44 | 5/5 | 109.4 ± 2.6 |
| h1_gru__train.lr=0.001 | digits | gru hidden 40, 10 steps on a static input | 13.1k | 125k | test_acc | 91.89 ± 0.85 | 5/5 | 109.2 ± 2.4 |
| h1_gru__train.lr=0.003 | digits | gru hidden 40, 10 steps on a static input | 13.1k | 125k | test_acc | 92.20 ± 0.49 | 5/5 | 100.4 ± 1.7 |
| h1_mlp__train.lr=0.0003 | digits | mlp 64-64-64-64 -> 10 (tanh, skip none) | 13.1k | 12.9k | test_acc | 90.25 ± 0.37 | 5/5 | 20.86 ± 1.7 |
| h1_mlp__train.lr=0.001 | digits | mlp 64-64-64-64 -> 10 (tanh, skip none) | 13.1k | 12.9k | test_acc | 91.88 ± 0.60 | 5/5 | 20.72 ± 1.6 |
| h1_mlp__train.lr=0.003 | digits | mlp 64-64-64-64 -> 10 (tanh, skip none) | 13.1k | 12.9k | test_acc | 91.34 ± 0.50 | 5/5 | 22.24 ± 0.39 |
| h1_mlp_wide__train.lr=0.0003 | digits | mlp 64-230-230-230 -> 10 (tanh, skip none) | 124k | 123k | test_acc | 92.73 ± 0.20 | 5/5 | 48.32 ± 3.5 |
| h1_mlp_wide__train.lr=0.001 | digits | mlp 64-230-230-230 -> 10 (tanh, skip none) | 124k | 123k | test_acc | 91.85 ± 0.62 | 5/5 | 56.29 ± 1.1 |
| h1_mlp_wide__train.lr=0.003 | digits | mlp 64-230-230-230 -> 10 (tanh, skip none) | 124k | 123k | test_acc | 90.75 ± 0.27 | 5/5 | 54.12 ± 2.5 |
| h1_rnn__train.lr=0.0003 | digits | rnn hidden 83, 10 steps on a static input | 13.2k | 123k | test_acc | 89.48 ± 0.26 | 5/5 | 62.2 ± 2.3 |
| h1_rnn__train.lr=0.001 | digits | rnn hidden 83, 10 steps on a static input | 13.2k | 123k | test_acc | 90.51 ± 0.73 | 5/5 | 57.22 ± 0.8 |
| h1_rnn__train.lr=0.003 | digits | rnn hidden 83, 10 steps on a static input | 13.2k | 123k | test_acc | 90.78 ± 0.74 | 5/5 | 59.83 ± 2.5 |
| h2_abpnn_full_k10__train.lr=0.0003 | digits | abpnn 4x64, K 10, alpha 0.5, tanh, drive, 12288 edges (forward_adjacent 6144 forward_long 1229 lateral 1843 backward_adjacent 1843 backward_long 1229) | 13.2k | 124k | test_acc | 95.96 ± 0.16 | 5/5 | 55.16 ± 4.4 |
| h2_abpnn_full_k10__train.lr=0.001 | digits | abpnn 4x64, K 10, alpha 0.5, tanh, drive, 12288 edges (forward_adjacent 6144 forward_long 1229 lateral 1843 backward_adjacent 1843 backward_long 1229) | 13.2k | 124k | test_acc | 96.24 ± 0.46 | 5/5 | 59.79 ± 0.91 |
| h2_abpnn_full_k10__train.lr=0.003 | digits | abpnn 4x64, K 10, alpha 0.5, tanh, drive, 12288 edges (forward_adjacent 6144 forward_long 1229 lateral 1843 backward_adjacent 1843 backward_long 1229) | 13.2k | 124k | test_acc | 96.22 ± 0.43 | 5/5 | 57.96 ± 1.2 |
| h2_abpnn_full_k3__train.lr=0.0003 | digits | abpnn 4x64, K 3, alpha 0.5, tanh, drive, 12288 edges (forward_adjacent 6144 forward_long 1229 lateral 1843 backward_adjacent 1843 backward_long 1229) | 13.2k | 37.5k | test_acc | 94.78 ± 0.27 | 5/5 | 28.83 ± 1.6 |
| h2_abpnn_full_k3__train.lr=0.001 | digits | abpnn 4x64, K 3, alpha 0.5, tanh, drive, 12288 edges (forward_adjacent 6144 forward_long 1229 lateral 1843 backward_adjacent 1843 backward_long 1229) | 13.2k | 37.5k | test_acc | 95.83 ± 0.26 | 5/5 | 27.09 ± 0.37 |
| h2_abpnn_full_k3__train.lr=0.003 | digits | abpnn 4x64, K 3, alpha 0.5, tanh, drive, 12288 edges (forward_adjacent 6144 forward_long 1229 lateral 1843 backward_adjacent 1843 backward_long 1229) | 13.2k | 37.5k | test_acc | 96.17 ± 0.27 | 5/5 | 27.54 ± 0.55 |
| h2_abpnn_nolong_k10__train.lr=0.0003 | digits | abpnn 4x64, K 10, alpha 0.5, tanh, drive, 12288 edges (forward_adjacent 8602 forward_long 0 lateral 1843 backward_adjacent 1843 backward_long 0) | 13.2k | 124k | test_acc | 95.88 ± 0.42 | 5/5 | 59.6 ± 1.6 |
| h2_abpnn_nolong_k10__train.lr=0.001 | digits | abpnn 4x64, K 10, alpha 0.5, tanh, drive, 12288 edges (forward_adjacent 8602 forward_long 0 lateral 1843 backward_adjacent 1843 backward_long 0) | 13.2k | 124k | test_acc | 96.08 ± 0.44 | 5/5 | 53.53 ± 2.5 |
| h2_abpnn_nolong_k10__train.lr=0.003 | digits | abpnn 4x64, K 10, alpha 0.5, tanh, drive, 12288 edges (forward_adjacent 8602 forward_long 0 lateral 1843 backward_adjacent 1843 backward_long 0) | 13.2k | 124k | test_acc | 96.43 ± 0.30 | 5/5 | 48.9 ± 0.89 |
| h2_abpnn_nolong_k3__train.lr=0.0003 | digits | abpnn 4x64, K 3, alpha 0.5, tanh, drive, 12288 edges (forward_adjacent 8602 forward_long 0 lateral 1843 backward_adjacent 1843 backward_long 0) | 13.2k | 37.5k | test_acc | 10.12 ± 0.05 | 5/5 | 23.57 ± 1.1 |
| h2_abpnn_nolong_k3__train.lr=0.001 | digits | abpnn 4x64, K 3, alpha 0.5, tanh, drive, 12288 edges (forward_adjacent 8602 forward_long 0 lateral 1843 backward_adjacent 1843 backward_long 0) | 13.2k | 37.5k | test_acc | 10.07 ± 0.07 | 5/5 | 23.96 ± 0.96 |
| h2_abpnn_nolong_k3__train.lr=0.003 | digits | abpnn 4x64, K 3, alpha 0.5, tanh, drive, 12288 edges (forward_adjacent 8602 forward_long 0 lateral 1843 backward_adjacent 1843 backward_long 0) | 13.2k | 37.5k | test_acc | 10.12 ± 0.05 | 5/5 | 23.96 ± 0.48 |
| reservoir_full | digits | abpnn 4x64, K 10, alpha 0.5, tanh, drive, 12288 edges (forward_adjacent 6144 forward_long 1229 lateral 1843 backward_adjacent 1843 backward_long 1229), reservoir | 650 | 124k | test_acc | 90.95 ± 1.16 | 5/5 | 19.96 ± 0.32 |
| steps_full_k4 | digits | abpnn 4x64, K 4, alpha 0.5, tanh, drive, 12288 edges (forward_adjacent 6144 forward_long 1229 lateral 1843 backward_adjacent 1843 backward_long 1229) | 13.2k | 49.8k | test_acc | 95.90 ± 0.27 | 5/5 | 26.69 ± 0.43 |
| steps_full_k5 | digits | abpnn 4x64, K 5, alpha 0.5, tanh, drive, 12288 edges (forward_adjacent 6144 forward_long 1229 lateral 1843 backward_adjacent 1843 backward_long 1229) | 13.2k | 62.1k | test_acc | 96.00 ± 0.23 | 5/5 | 29.48 ± 0.29 |
| steps_nolong_k4 | digits | abpnn 4x64, K 4, alpha 0.5, tanh, drive, 12288 edges (forward_adjacent 8602 forward_long 0 lateral 1843 backward_adjacent 1843 backward_long 0) | 13.2k | 49.8k | test_acc | 95.70 ± 0.32 | 5/5 | 26.22 ± 0.48 |
| steps_nolong_k5 | digits | abpnn 4x64, K 5, alpha 0.5, tanh, drive, 12288 edges (forward_adjacent 8602 forward_long 0 lateral 1843 backward_adjacent 1843 backward_long 0) | 13.2k | 62.1k | test_acc | 95.83 ± 0.32 | 5/5 | 30.21 ± 1.5 |

## Digit classification

| Configuration | test_acc | val_acc | test_loss | best_epoch | grad_norm_max |
| --- | --- | --- | --- | --- | --- |
| ablation_backward | 96.14 ± 0.28 | 98.67 ± 0.32 | 0.1544 ± 0.018 | 56.2 ± 23 | 3.846 ± 1.1 |
| ablation_fa | 96.14 ± 0.38 | 98.74 ± 0.08 | 0.1405 ± 0.0096 | 45.4 ± 15 | 1.831 ± 0.26 |
| ablation_full | 96.24 ± 0.46 | 98.78 ± 0.00 | 0.1565 ± 0.014 | 57 ± 22 | 3.343 ± 1.3 |
| ablation_lateral | 96.05 ± 0.23 | 98.60 ± 0.28 | 0.1471 ± 0.011 | 43.2 ± 10 | 1.958 ± 0.3 |
| ablation_long | 96.22 ± 0.45 | 98.71 ± 0.20 | 0.1363 ± 0.007 | 57.2 ± 15 | 1.658 ± 0.47 |
| digits_mlp_wide | 96.52 ± 0.26 | 98.74 ± 0.15 | 0.1457 ± 0.0076 | 21 ± 3 | 2.529 ± 0.71 |
| h1_abpnn_forward__train.lr=0.0003 | 88.71 ± 0.83 | 91.54 ± 0.87 | 0.3577 ± 0.017 | 278 ± 25 | 3.14 ± 0.2 |
| h1_abpnn_forward__train.lr=0.001 | 91.75 ± 0.48 | 95.07 ± 0.47 | 0.2823 ± 0.0069 | 268.2 ± 13 | 3.383 ± 0.24 |
| h1_abpnn_forward__train.lr=0.003 | 91.13 ± 0.14 | 95.35 ± 0.40 | 0.3076 ± 0.0078 | 159 ± 52 | 3.769 ± 0.38 |
| h1_abpnn_full__train.lr=0.0003 | 88.67 ± 0.51 | 91.08 ± 0.39 | 0.3618 ± 0.0094 | 287.2 ± 11 | 4.929 ± 0.27 |
| h1_abpnn_full__train.lr=0.001 | 91.04 ± 0.41 | 94.76 ± 0.54 | 0.3018 ± 0.018 | 273.8 ± 17 | 4.815 ± 0.29 |
| h1_abpnn_full__train.lr=0.003 | 90.82 ± 1.03 | 94.86 ± 0.10 | 0.3147 ± 0.032 | 192.8 ± 70 | 4.557 ± 0.22 |
| h1_gru__train.lr=0.0003 | 89.49 ± 0.44 | 92.62 ± 0.34 | 0.3415 ± 0.0093 | 264.4 ± 30 | 10.58 ± 1.4 |
| h1_gru__train.lr=0.001 | 91.89 ± 0.85 | 95.31 ± 0.40 | 0.3034 ± 0.029 | 278 ± 14 | 8.667 ± 1.4 |
| h1_gru__train.lr=0.003 | 92.20 ± 0.49 | 96.08 ± 0.46 | 0.301 ± 0.023 | 217 ± 72 | 5.489 ± 2.1 |
| h1_mlp__train.lr=0.0003 | 90.25 ± 0.37 | 92.66 ± 0.51 | 0.315 ± 0.0081 | 282.6 ± 13 | 2.957 ± 0.11 |
| h1_mlp__train.lr=0.001 | 91.88 ± 0.60 | 95.49 ± 0.38 | 0.2879 ± 0.023 | 265 ± 20 | 2.975 ± 0.27 |
| h1_mlp__train.lr=0.003 | 91.34 ± 0.50 | 95.17 ± 0.32 | 0.3236 ± 0.0038 | 151.4 ± 34 | 2.55 ± 0.11 |
| h1_mlp_wide__train.lr=0.0003 | 92.73 ± 0.20 | 96.05 ± 0.34 | 0.2426 ± 0.0055 | 266 ± 21 | 2.742 ± 0.2 |
| h1_mlp_wide__train.lr=0.001 | 91.85 ± 0.62 | 95.91 ± 0.38 | 0.2932 ± 0.017 | 202.8 ± 80 | 2.696 ± 0.23 |
| h1_mlp_wide__train.lr=0.003 | 90.75 ± 0.27 | 95.24 ± 0.42 | 0.3527 ± 0.024 | 220.6 ± 33 | 2.943 ± 0.3 |
| h1_rnn__train.lr=0.0003 | 89.48 ± 0.26 | 93.15 ± 0.54 | 0.3447 ± 0.0048 | 276 ± 25 | 11.59 ± 0.88 |
| h1_rnn__train.lr=0.001 | 90.51 ± 0.73 | 94.48 ± 0.49 | 0.3438 ± 0.018 | 248.2 ± 45 | 8.775 ± 0.92 |
| h1_rnn__train.lr=0.003 | 90.78 ± 0.74 | 95.14 ± 0.26 | 0.3263 ± 0.022 | 261 ± 36 | 5.045 ± 0.82 |
| h2_abpnn_full_k10__train.lr=0.0003 | 95.96 ± 0.16 | 98.46 ± 0.15 | 0.1408 ± 0.0042 | 87 ± 14 | 1.842 ± 0.044 |
| h2_abpnn_full_k10__train.lr=0.001 | 96.24 ± 0.46 | 98.78 ± 0.00 | 0.1565 ± 0.014 | 57 ± 22 | 3.343 ± 1.3 |
| h2_abpnn_full_k10__train.lr=0.003 | 96.22 ± 0.43 | 98.81 ± 0.08 | 0.1453 ± 0.02 | 29 ± 7.9 | 2.602 ± 0.5 |
| h2_abpnn_full_k3__train.lr=0.0003 | 94.78 ± 0.27 | 97.38 ± 0.25 | 0.1636 ± 0.0065 | 89.2 ± 7 | 0.956 ± 0.1 |
| h2_abpnn_full_k3__train.lr=0.001 | 95.83 ± 0.26 | 98.50 ± 0.32 | 0.1284 ± 0.0086 | 83.8 ± 5.3 | 0.9816 ± 0.072 |
| h2_abpnn_full_k3__train.lr=0.003 | 96.17 ± 0.27 | 98.74 ± 0.34 | 0.1337 ± 0.015 | 49.8 ± 11 | 0.9212 ± 0.029 |
| h2_abpnn_nolong_k10__train.lr=0.0003 | 95.88 ± 0.42 | 98.57 ± 0.38 | 0.1358 ± 0.016 | 78.8 ± 17 | 2.029 ± 0.14 |
| h2_abpnn_nolong_k10__train.lr=0.001 | 96.08 ± 0.44 | 98.71 ± 0.38 | 0.1417 ± 0.017 | 39.6 ± 18 | 2.949 ± 0.47 |
| h2_abpnn_nolong_k10__train.lr=0.003 | 96.43 ± 0.30 | 98.85 ± 0.20 | 0.1548 ± 0.022 | 27.2 ± 6.7 | 3.248 ± 0.64 |
| h2_abpnn_nolong_k3__train.lr=0.0003 | 10.12 ± 0.05 | 10.14 ± 0.00 | 2.303 ± 1.1e-05 | 1.4 ± 0.55 | 0.3749 ± 0.023 |
| h2_abpnn_nolong_k3__train.lr=0.001 | 10.07 ± 0.07 | 10.14 ± 0.00 | 2.303 ± 1.9e-05 | 1.2 ± 0.45 | 0.3538 ± 0.029 |
| h2_abpnn_nolong_k3__train.lr=0.003 | 10.12 ± 0.05 | 10.14 ± 0.00 | 2.303 ± 0.0002 | 1.6 ± 1.3 | 0.3343 ± 0.026 |
| reservoir_full | 90.95 ± 1.16 | 94.51 ± 0.96 | 0.3295 ± 0.026 | 94.6 ± 5.1 | 0.4548 ± 0.018 |
| steps_full_k4 | 95.90 ± 0.27 | 98.67 ± 0.20 | 0.1332 ± 0.0067 | 70.4 ± 18 | 1.454 ± 0.16 |
| steps_full_k5 | 96.00 ± 0.23 | 98.67 ± 0.16 | 0.1458 ± 0.0072 | 78 ± 11 | 1.513 ± 0.094 |
| steps_nolong_k4 | 95.70 ± 0.32 | 98.50 ± 0.29 | 0.1512 ± 0.0077 | 77.8 ± 13 | 1.733 ± 0.06 |
| steps_nolong_k5 | 95.83 ± 0.32 | 98.60 ± 0.25 | 0.1476 ± 0.014 | 64 ± 15 | 1.685 ± 0.19 |

