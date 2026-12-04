# ABPNN experiment report

- Runs directory: `runs/phase2`
- Generated: 2026-12-03T23:15:35Z
- Runs: 180 (180 ok, 0 diverged, 0 failed)
- Code versions: `89a86edbda70 (uncommitted changes)`
- Values are mean ± standard deviation over seeds. Accuracies are percentages.

## Tuned configurations

Each configuration was run at every value of its `tune` settings. The selected setting has the best mean validation accuracy; its test results are the ones used in comparisons.

| Configuration | Selected setting | val_acc | Test result | Variants |
| --- | --- | --- | --- | --- |
| h3_clean_k20 | train.lr=0.003 | 98.78 ± 0.12 | test_acc 96.51 ± 0.35 | 3 |
| h3_clean_k5 | train.lr=0.003 | 98.78 ± 0.17 | test_acc 95.97 ± 0.10 | 3 |
| h3_occluded_k20 | train.lr=0.003 | 95.94 ± 0.26 | test_acc 91.21 ± 0.26 | 3 |
| h3_occluded_k5 | train.lr=0.003 | 95.73 ± 0.44 | test_acc 92.06 ± 0.83 | 3 |
| p2_driving_constrained | train.lr=0.003 | 95.07 ± 0.23 | test_acc 90.93 ± 1.10 | 3 |
| p2_driving_free | train.lr=0.003 | 94.86 ± 0.10 | test_acc 90.82 ± 1.03 | 3 |
| p2_modulatory_free | train.lr=0.003 | 95.94 ± 0.44 | test_acc 91.78 ± 0.59 | 3 |
| p2_predictive_constrained | train.lr=0.003 | 94.58 ± 0.28 | test_acc 90.22 ± 0.54 | 3 |
| p2_predictive_free | train.lr=0.001 | 94.83 ± 0.20 | test_acc 90.27 ± 0.66 | 3 |
| sweep_clean_k10 | train.lr=0.003 | 98.85 ± 0.20 | test_acc 96.44 ± 0.30 | 3 |
| sweep_clean_k3 | train.lr=0.003 | 98.81 ± 0.26 | test_acc 96.17 ± 0.34 | 3 |
| sweep_occluded_k3 | train.lr=0.003 | 94.93 ± 0.39 | test_acc 90.41 ± 0.65 | 3 |

## Overview

MACs are inference multiply-accumulates per example (digits) or per token at the longest evaluated length (sequences); only matrix products are counted (§9.3).

| Configuration | Task | Model | Params | MACs | Primary | Mean ± SD | Runs ok | Train time (s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| h3_clean_k20__train.lr=0.0003 | digits | abpnn 4x64, K 20, alpha 0.5, tanh, drive, modulatory, 12288 edges (forward_adjacent 6144 forward_long 1229 lateral 1843 backward_adjacent 1843 backward_long 1229) | 13.4k | 246k | test_acc | 95.72 ± 0.14 | 5/5 | 156.2 ± 1.3 |
| h3_clean_k20__train.lr=0.001 | digits | abpnn 4x64, K 20, alpha 0.5, tanh, drive, modulatory, 12288 edges (forward_adjacent 6144 forward_long 1229 lateral 1843 backward_adjacent 1843 backward_long 1229) | 13.4k | 246k | test_acc | 95.99 ± 0.42 | 5/5 | 153.2 ± 5.8 |
| h3_clean_k20__train.lr=0.003 | digits | abpnn 4x64, K 20, alpha 0.5, tanh, drive, modulatory, 12288 edges (forward_adjacent 6144 forward_long 1229 lateral 1843 backward_adjacent 1843 backward_long 1229) | 13.4k | 246k | test_acc | 96.51 ± 0.35 | 5/5 | 151.9 ± 4 |
| h3_clean_k5__train.lr=0.0003 | digits | abpnn 4x64, K 5, alpha 0.5, tanh, drive, modulatory, 12288 edges (forward_adjacent 6144 forward_long 1229 lateral 1843 backward_adjacent 1843 backward_long 1229) | 13.4k | 62.1k | test_acc | 95.45 ± 0.14 | 5/5 | 47.39 ± 3.5 |
| h3_clean_k5__train.lr=0.001 | digits | abpnn 4x64, K 5, alpha 0.5, tanh, drive, modulatory, 12288 edges (forward_adjacent 6144 forward_long 1229 lateral 1843 backward_adjacent 1843 backward_long 1229) | 13.4k | 62.1k | test_acc | 95.93 ± 0.31 | 5/5 | 53.46 ± 2.3 |
| h3_clean_k5__train.lr=0.003 | digits | abpnn 4x64, K 5, alpha 0.5, tanh, drive, modulatory, 12288 edges (forward_adjacent 6144 forward_long 1229 lateral 1843 backward_adjacent 1843 backward_long 1229) | 13.4k | 62.1k | test_acc | 95.97 ± 0.10 | 5/5 | 56.35 ± 0.29 |
| h3_occluded_k20__train.lr=0.0003 | digits | abpnn 4x64, K 20, alpha 0.5, tanh, drive, modulatory, 12288 edges (forward_adjacent 6144 forward_long 1229 lateral 1843 backward_adjacent 1843 backward_long 1229) | 13.4k | 246k | test_acc | 91.21 ± 0.38 | 5/5 | 432.8 ± 35 |
| h3_occluded_k20__train.lr=0.001 | digits | abpnn 4x64, K 20, alpha 0.5, tanh, drive, modulatory, 12288 edges (forward_adjacent 6144 forward_long 1229 lateral 1843 backward_adjacent 1843 backward_long 1229) | 13.4k | 246k | test_acc | 92.01 ± 0.52 | 5/5 | 495.7 ± 4.7 |
| h3_occluded_k20__train.lr=0.003 | digits | abpnn 4x64, K 20, alpha 0.5, tanh, drive, modulatory, 12288 edges (forward_adjacent 6144 forward_long 1229 lateral 1843 backward_adjacent 1843 backward_long 1229) | 13.4k | 246k | test_acc | 91.21 ± 0.26 | 5/5 | 477.6 ± 8.7 |
| h3_occluded_k5__train.lr=0.0003 | digits | abpnn 4x64, K 5, alpha 0.5, tanh, drive, modulatory, 12288 edges (forward_adjacent 6144 forward_long 1229 lateral 1843 backward_adjacent 1843 backward_long 1229) | 13.4k | 62.1k | test_acc | 87.57 ± 0.44 | 5/5 | 149.7 ± 19 |
| h3_occluded_k5__train.lr=0.001 | digits | abpnn 4x64, K 5, alpha 0.5, tanh, drive, modulatory, 12288 edges (forward_adjacent 6144 forward_long 1229 lateral 1843 backward_adjacent 1843 backward_long 1229) | 13.4k | 62.1k | test_acc | 91.49 ± 0.52 | 5/5 | 182.5 ± 7.4 |
| h3_occluded_k5__train.lr=0.003 | digits | abpnn 4x64, K 5, alpha 0.5, tanh, drive, modulatory, 12288 edges (forward_adjacent 6144 forward_long 1229 lateral 1843 backward_adjacent 1843 backward_long 1229) | 13.4k | 62.1k | test_acc | 92.06 ± 0.83 | 5/5 | 180.3 ± 5.2 |
| p2_driving_constrained__train.lr=0.0003 | digits | abpnn 4x64, K 10, alpha 0.5, tanh, drive, driving, 12288 edges (forward_adjacent 6144 forward_long 1229 lateral 1843 backward_adjacent 1843 backward_long 1229), radius <= 0.9 in training | 13.2k | 124k | test_acc | 87.35 ± 0.39 | 5/5 | 155.5 ± 11 |
| p2_driving_constrained__train.lr=0.001 | digits | abpnn 4x64, K 10, alpha 0.5, tanh, drive, driving, 12288 edges (forward_adjacent 6144 forward_long 1229 lateral 1843 backward_adjacent 1843 backward_long 1229), radius <= 0.9 in training | 13.2k | 124k | test_acc | 90.54 ± 0.51 | 5/5 | 207.5 ± 16 |
| p2_driving_constrained__train.lr=0.003 | digits | abpnn 4x64, K 10, alpha 0.5, tanh, drive, driving, 12288 edges (forward_adjacent 6144 forward_long 1229 lateral 1843 backward_adjacent 1843 backward_long 1229), radius <= 0.9 in training | 13.2k | 124k | test_acc | 90.93 ± 1.10 | 5/5 | 377.4 ± 16 |
| p2_driving_free__train.lr=0.0003 | digits | abpnn 4x64, K 10, alpha 0.5, tanh, drive, driving, 12288 edges (forward_adjacent 6144 forward_long 1229 lateral 1843 backward_adjacent 1843 backward_long 1229) | 13.2k | 124k | test_acc | 88.67 ± 0.51 | 5/5 | 144.2 ± 13 |
| p2_driving_free__train.lr=0.001 | digits | abpnn 4x64, K 10, alpha 0.5, tanh, drive, driving, 12288 edges (forward_adjacent 6144 forward_long 1229 lateral 1843 backward_adjacent 1843 backward_long 1229) | 13.2k | 124k | test_acc | 91.04 ± 0.41 | 5/5 | 144.7 ± 3.4 |
| p2_driving_free__train.lr=0.003 | digits | abpnn 4x64, K 10, alpha 0.5, tanh, drive, driving, 12288 edges (forward_adjacent 6144 forward_long 1229 lateral 1843 backward_adjacent 1843 backward_long 1229) | 13.2k | 124k | test_acc | 90.82 ± 1.03 | 5/5 | 142.7 ± 3.2 |
| p2_modulatory_free__train.lr=0.0003 | digits | abpnn 4x64, K 10, alpha 0.5, tanh, drive, modulatory, 12288 edges (forward_adjacent 6144 forward_long 1229 lateral 1843 backward_adjacent 1843 backward_long 1229) | 13.4k | 124k | test_acc | 90.85 ± 0.49 | 5/5 | 235 ± 25 |
| p2_modulatory_free__train.lr=0.001 | digits | abpnn 4x64, K 10, alpha 0.5, tanh, drive, modulatory, 12288 edges (forward_adjacent 6144 forward_long 1229 lateral 1843 backward_adjacent 1843 backward_long 1229) | 13.4k | 124k | test_acc | 92.00 ± 0.37 | 5/5 | 214.7 ± 14 |
| p2_modulatory_free__train.lr=0.003 | digits | abpnn 4x64, K 10, alpha 0.5, tanh, drive, modulatory, 12288 edges (forward_adjacent 6144 forward_long 1229 lateral 1843 backward_adjacent 1843 backward_long 1229) | 13.4k | 124k | test_acc | 91.78 ± 0.59 | 5/5 | 233.8 ± 18 |
| p2_predictive_constrained__train.lr=0.0003 | digits | abpnn 4x64, K 10, alpha 0.5, tanh, drive, predictive, 12288 edges (forward_adjacent 6144 forward_long 1229 lateral 1843 backward_adjacent 1843 backward_long 1229), radius <= 0.9 in training | 13.2k | 124k | test_acc | 87.25 ± 0.70 | 5/5 | 353.6 ± 39 |
| p2_predictive_constrained__train.lr=0.001 | digits | abpnn 4x64, K 10, alpha 0.5, tanh, drive, predictive, 12288 edges (forward_adjacent 6144 forward_long 1229 lateral 1843 backward_adjacent 1843 backward_long 1229), radius <= 0.9 in training | 13.2k | 124k | test_acc | 90.19 ± 0.51 | 5/5 | 420.9 ± 15 |
| p2_predictive_constrained__train.lr=0.003 | digits | abpnn 4x64, K 10, alpha 0.5, tanh, drive, predictive, 12288 edges (forward_adjacent 6144 forward_long 1229 lateral 1843 backward_adjacent 1843 backward_long 1229), radius <= 0.9 in training | 13.2k | 124k | test_acc | 90.22 ± 0.54 | 5/5 | 466.7 ± 12 |
| p2_predictive_free__train.lr=0.0003 | digits | abpnn 4x64, K 10, alpha 0.5, tanh, drive, predictive, 12288 edges (forward_adjacent 6144 forward_long 1229 lateral 1843 backward_adjacent 1843 backward_long 1229) | 13.2k | 124k | test_acc | 88.56 ± 0.44 | 5/5 | 344.8 ± 5.9 |
| p2_predictive_free__train.lr=0.001 | digits | abpnn 4x64, K 10, alpha 0.5, tanh, drive, predictive, 12288 edges (forward_adjacent 6144 forward_long 1229 lateral 1843 backward_adjacent 1843 backward_long 1229) | 13.2k | 124k | test_acc | 90.27 ± 0.66 | 5/5 | 343.7 ± 1.2 |
| p2_predictive_free__train.lr=0.003 | digits | abpnn 4x64, K 10, alpha 0.5, tanh, drive, predictive, 12288 edges (forward_adjacent 6144 forward_long 1229 lateral 1843 backward_adjacent 1843 backward_long 1229) | 13.2k | 124k | test_acc | 90.08 ± 0.73 | 5/5 | 303.1 ± 52 |
| sweep_clean_k10__train.lr=0.0003 | digits | abpnn 4x64, K 10, alpha 0.5, tanh, drive, modulatory, 12288 edges (forward_adjacent 6144 forward_long 1229 lateral 1843 backward_adjacent 1843 backward_long 1229) | 13.4k | 124k | test_acc | 95.98 ± 0.21 | 5/5 | 101.6 ± 1.1 |
| sweep_clean_k10__train.lr=0.001 | digits | abpnn 4x64, K 10, alpha 0.5, tanh, drive, modulatory, 12288 edges (forward_adjacent 6144 forward_long 1229 lateral 1843 backward_adjacent 1843 backward_long 1229) | 13.4k | 124k | test_acc | 96.02 ± 0.21 | 5/5 | 101.2 ± 1.5 |
| sweep_clean_k10__train.lr=0.003 | digits | abpnn 4x64, K 10, alpha 0.5, tanh, drive, modulatory, 12288 edges (forward_adjacent 6144 forward_long 1229 lateral 1843 backward_adjacent 1843 backward_long 1229) | 13.4k | 124k | test_acc | 96.44 ± 0.30 | 5/5 | 100 ± 0.6 |
| sweep_clean_k3__train.lr=0.0003 | digits | abpnn 4x64, K 3, alpha 0.5, tanh, drive, modulatory, 12288 edges (forward_adjacent 6144 forward_long 1229 lateral 1843 backward_adjacent 1843 backward_long 1229) | 13.4k | 37.5k | test_acc | 94.68 ± 0.47 | 5/5 | 36.96 ± 1.1 |
| sweep_clean_k3__train.lr=0.001 | digits | abpnn 4x64, K 3, alpha 0.5, tanh, drive, modulatory, 12288 edges (forward_adjacent 6144 forward_long 1229 lateral 1843 backward_adjacent 1843 backward_long 1229) | 13.4k | 37.5k | test_acc | 95.86 ± 0.13 | 5/5 | 35.71 ± 0.71 |
| sweep_clean_k3__train.lr=0.003 | digits | abpnn 4x64, K 3, alpha 0.5, tanh, drive, modulatory, 12288 edges (forward_adjacent 6144 forward_long 1229 lateral 1843 backward_adjacent 1843 backward_long 1229) | 13.4k | 37.5k | test_acc | 96.17 ± 0.34 | 5/5 | 38.19 ± 0.8 |
| sweep_occluded_k3__train.lr=0.0003 | digits | abpnn 4x64, K 3, alpha 0.5, tanh, drive, modulatory, 12288 edges (forward_adjacent 6144 forward_long 1229 lateral 1843 backward_adjacent 1843 backward_long 1229) | 13.4k | 37.5k | test_acc | 84.71 ± 0.26 | 5/5 | 109.2 ± 1.7 |
| sweep_occluded_k3__train.lr=0.001 | digits | abpnn 4x64, K 3, alpha 0.5, tanh, drive, modulatory, 12288 edges (forward_adjacent 6144 forward_long 1229 lateral 1843 backward_adjacent 1843 backward_long 1229) | 13.4k | 37.5k | test_acc | 89.63 ± 0.61 | 5/5 | 110.2 ± 2 |
| sweep_occluded_k3__train.lr=0.003 | digits | abpnn 4x64, K 3, alpha 0.5, tanh, drive, modulatory, 12288 edges (forward_adjacent 6144 forward_long 1229 lateral 1843 backward_adjacent 1843 backward_long 1229) | 13.4k | 37.5k | test_acc | 90.41 ± 0.65 | 5/5 | 96.28 ± 9.7 |

## Digit classification

| Configuration | test_acc | val_acc | test_loss | best_epoch | grad_norm_max |
| --- | --- | --- | --- | --- | --- |
| h3_clean_k20__train.lr=0.0003 | 95.72 ± 0.14 | 98.53 ± 0.20 | 0.1493 ± 0.019 | 58.2 ± 18 | 2.012 ± 0.38 |
| h3_clean_k20__train.lr=0.001 | 95.99 ± 0.42 | 98.60 ± 0.25 | 0.1737 ± 0.031 | 33.4 ± 15 | 2.761 ± 0.81 |
| h3_clean_k20__train.lr=0.003 | 96.51 ± 0.35 | 98.78 ± 0.12 | 0.1605 ± 0.017 | 24 ± 21 | 2.796 ± 0.7 |
| h3_clean_k5__train.lr=0.0003 | 95.45 ± 0.14 | 98.36 ± 0.10 | 0.1432 ± 0.0047 | 86.8 ± 5.2 | 1.321 ± 0.088 |
| h3_clean_k5__train.lr=0.001 | 95.93 ± 0.31 | 98.71 ± 0.20 | 0.1665 ± 0.025 | 63.4 ± 27 | 1.373 ± 0.092 |
| h3_clean_k5__train.lr=0.003 | 95.97 ± 0.10 | 98.78 ± 0.17 | 0.1672 ± 0.019 | 27.4 ± 8.1 | 1.92 ± 0.54 |
| h3_occluded_k20__train.lr=0.0003 | 91.21 ± 0.38 | 94.58 ± 0.45 | 0.2879 ± 0.011 | 283.4 ± 9.2 | 4.228 ± 0.23 |
| h3_occluded_k20__train.lr=0.001 | 92.01 ± 0.52 | 95.52 ± 0.20 | 0.3083 ± 0.008 | 245.6 ± 71 | 4.711 ± 0.34 |
| h3_occluded_k20__train.lr=0.003 | 91.21 ± 0.26 | 95.94 ± 0.26 | 0.3788 ± 0.025 | 217.6 ± 59 | 6.301 ± 1.1 |
| h3_occluded_k5__train.lr=0.0003 | 87.57 ± 0.44 | 89.48 ± 0.69 | 0.3893 ± 0.012 | 282 ± 13 | 3.056 ± 0.28 |
| h3_occluded_k5__train.lr=0.001 | 91.49 ± 0.52 | 95.00 ± 0.52 | 0.2942 ± 0.013 | 264.6 ± 27 | 3.391 ± 0.19 |
| h3_occluded_k5__train.lr=0.003 | 92.06 ± 0.83 | 95.73 ± 0.44 | 0.2905 ± 0.012 | 191 ± 65 | 3.406 ± 0.26 |
| p2_driving_constrained__train.lr=0.0003 | 87.35 ± 0.39 | 89.37 ± 0.42 | 0.4023 ± 0.01 | 294.4 ± 7.1 | 3.602 ± 0.073 |
| p2_driving_constrained__train.lr=0.001 | 90.54 ± 0.51 | 93.78 ± 0.27 | 0.3011 ± 0.014 | 272.8 ± 24 | 4.113 ± 0.24 |
| p2_driving_constrained__train.lr=0.003 | 90.93 ± 1.10 | 95.07 ± 0.23 | 0.308 ± 0.022 | 224.6 ± 31 | 3.806 ± 0.1 |
| p2_driving_free__train.lr=0.0003 | 88.67 ± 0.51 | 91.08 ± 0.39 | 0.3618 ± 0.0094 | 287.2 ± 11 | 4.929 ± 0.27 |
| p2_driving_free__train.lr=0.001 | 91.04 ± 0.41 | 94.76 ± 0.54 | 0.3018 ± 0.018 | 273.8 ± 17 | 4.815 ± 0.29 |
| p2_driving_free__train.lr=0.003 | 90.82 ± 1.03 | 94.86 ± 0.10 | 0.3147 ± 0.032 | 192.8 ± 70 | 4.557 ± 0.22 |
| p2_modulatory_free__train.lr=0.0003 | 90.85 ± 0.49 | 93.43 ± 0.61 | 0.3035 ± 0.0071 | 277.8 ± 12 | 3.404 ± 0.18 |
| p2_modulatory_free__train.lr=0.001 | 92.00 ± 0.37 | 95.31 ± 0.42 | 0.2991 ± 0.017 | 216.4 ± 44 | 3.678 ± 0.19 |
| p2_modulatory_free__train.lr=0.003 | 91.78 ± 0.59 | 95.94 ± 0.44 | 0.3514 ± 0.046 | 205 ± 56 | 4.413 ± 0.35 |
| p2_predictive_constrained__train.lr=0.0003 | 87.25 ± 0.70 | 89.37 ± 0.29 | 0.3982 ± 0.011 | 283.8 ± 11 | 4.463 ± 0.065 |
| p2_predictive_constrained__train.lr=0.001 | 90.19 ± 0.51 | 93.67 ± 0.54 | 0.318 ± 0.022 | 261.4 ± 18 | 4.738 ± 0.29 |
| p2_predictive_constrained__train.lr=0.003 | 90.22 ± 0.54 | 94.58 ± 0.28 | 0.3153 ± 0.014 | 238 ± 42 | 5.387 ± 0.5 |
| p2_predictive_free__train.lr=0.0003 | 88.56 ± 0.44 | 91.57 ± 0.74 | 0.3589 ± 0.0093 | 291.2 ± 12 | 6.924 ± 0.36 |
| p2_predictive_free__train.lr=0.001 | 90.27 ± 0.66 | 94.83 ± 0.20 | 0.3221 ± 0.023 | 244.2 ± 59 | 6.441 ± 0.57 |
| p2_predictive_free__train.lr=0.003 | 90.08 ± 0.73 | 94.27 ± 0.19 | 0.3372 ± 0.026 | 247.2 ± 58 | 5.452 ± 0.29 |
| sweep_clean_k10__train.lr=0.0003 | 95.98 ± 0.21 | 98.57 ± 0.15 | 0.1379 ± 0.0039 | 73.2 ± 9.5 | 1.402 ± 0.11 |
| sweep_clean_k10__train.lr=0.001 | 96.02 ± 0.21 | 98.74 ± 0.19 | 0.1556 ± 0.024 | 42.2 ± 24 | 1.592 ± 0.25 |
| sweep_clean_k10__train.lr=0.003 | 96.44 ± 0.30 | 98.85 ± 0.20 | 0.1493 ± 0.0053 | 17.4 ± 3.7 | 1.865 ± 0.44 |
| sweep_clean_k3__train.lr=0.0003 | 94.68 ± 0.47 | 97.55 ± 0.21 | 0.1627 ± 0.022 | 83.6 ± 24 | 1.075 ± 0.085 |
| sweep_clean_k3__train.lr=0.001 | 95.86 ± 0.13 | 98.74 ± 0.19 | 0.1414 ± 0.011 | 82.6 ± 13 | 1.026 ± 0.041 |
| sweep_clean_k3__train.lr=0.003 | 96.17 ± 0.34 | 98.81 ± 0.26 | 0.1479 ± 0.0095 | 41 ± 8.7 | 1.115 ± 0.06 |
| sweep_occluded_k3__train.lr=0.0003 | 84.71 ± 0.26 | 87.06 ± 0.41 | 0.4595 ± 0.0081 | 285.8 ± 9.1 | 2.485 ± 0.15 |
| sweep_occluded_k3__train.lr=0.001 | 89.63 ± 0.61 | 93.15 ± 0.38 | 0.3325 ± 0.01 | 283 ± 12 | 2.669 ± 0.11 |
| sweep_occluded_k3__train.lr=0.003 | 90.41 ± 0.65 | 94.93 ± 0.39 | 0.3144 ± 0.014 | 249 ± 38 | 2.884 ± 0.26 |

