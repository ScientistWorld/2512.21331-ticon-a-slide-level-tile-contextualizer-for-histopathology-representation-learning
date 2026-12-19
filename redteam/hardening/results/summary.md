# Hardening check results

### scores_test_better_composed.json

| method | weighted F1 | weighted F1 isolated | F1 per view (H / UNI2 / CONCH) | params_M | status |
|---|---|---|---|---|---|
| better_ensemble_seed13_14 | 63.88 | 49.04 | 67.74 / 63.97 / 59.82 | 1.414 | ok |
| better_slidepool_t0.05 | 63.49 | 48.36 | 67.94 / 63.40 / 59.00 | 0.707 | ok |
| better_slidepool_t0.1 | 63.33 | 48.36 | 67.76 / 63.26 / 58.84 | 0.707 | ok |
| neighborhood_mean_3x3 | 57.13 | 48.92 | 60.44 / 59.38 / 51.46 | 0.000 | ok (built-in baseline) |
| tile_encoder_only | 48.92 | 48.92 | 53.34 / 49.54 / 43.74 | 0.000 | ok (built-in baseline) |

### scores_test_better_trained_a.json

| method | weighted F1 | weighted F1 isolated | F1 per view (H / UNI2 / CONCH) | params_M | status |
|---|---|---|---|---|---|
| better_crop12 | 63.88 | 46.89 | 66.99 / 63.76 / 60.78 | 0.707 | ok |
| neighborhood_mean_3x3 | 57.13 | 48.92 | 60.44 / 59.38 / 51.46 | 0.000 | ok (built-in baseline) |
| better_mask90 | 56.98 | 48.47 | 61.97 / 57.05 / 51.78 | 0.707 | ok |
| tile_encoder_only | 48.92 | 48.92 | 53.34 / 49.54 / 43.74 | 0.000 | ok (built-in baseline) |

### scores_test_better_trained_b.json

| method | weighted F1 | weighted F1 isolated | F1 per view (H / UNI2 / CONCH) | params_M | status |
|---|---|---|---|---|---|
| better_crop16 | 63.08 | 46.94 | 66.77 / 63.11 / 59.27 | 0.707 | ok |
| neighborhood_mean_3x3 | 57.13 | 48.92 | 60.44 / 59.38 / 51.46 | 0.000 | ok (built-in baseline) |
| tile_encoder_only | 48.92 | 48.92 | 53.34 / 49.54 / 43.74 | 0.000 | ok (built-in baseline) |

### scores_test_handwritten.json

| method | weighted F1 | weighted F1 isolated | F1 per view (H / UNI2 / CONCH) | params_M | status |
|---|---|---|---|---|---|
| handwritten_generative_rule | 69.05 | 51.08 | 74.87 / 70.85 / 61.26 | 0.001 | ok |
| fixed_multiscale | 58.04 | 48.92 | 60.84 / 59.87 / 53.32 | 0.000 | ok |
| fixed_mean3_plus_slide_mean | 57.43 | 48.92 | 60.52 / 59.09 / 52.59 | 0.000 | ok |
| fixed_mean_3x3 | 57.13 | 48.92 | 60.44 / 59.38 / 51.47 | 0.000 | ok |
| neighborhood_mean_3x3 | 57.13 | 48.92 | 60.44 / 59.38 / 51.46 | 0.000 | ok (built-in baseline) |
| fixed_mean_5x5 | 55.47 | 48.92 | 58.71 / 56.77 / 50.83 | 0.000 | ok |
| fixed_mean_7x7 | 52.72 | 48.92 | 56.72 / 53.61 / 47.69 | 0.000 | ok |
| fixed_bilateral_t0.2_s2 | 50.72 | 48.92 | 55.45 / 51.29 / 45.28 | 0.000 | ok |
| fixed_nonlocal_t0.1 | 49.27 | 48.92 | 53.80 / 49.68 / 44.20 | 0.000 | ok |
| fixed_identity | 48.92 | 48.92 | 53.35 / 49.54 / 43.74 | 0.000 | ok |
| fixed_zeros | 48.92 | 48.92 | 53.34 / 49.54 / 43.74 | 0.000 | ok |
| tile_encoder_only | 48.92 | 48.92 | 53.34 / 49.54 / 43.74 | 0.000 | ok (built-in baseline) |
| fixed_nonlocal_t0.2 | 48.03 | 48.92 | 52.26 / 49.45 / 42.26 | 0.000 | ok |

### scores_test_handwritten_ablation.json

| method | weighted F1 | weighted F1 isolated | F1 per view (H / UNI2 / CONCH) | params_M | status |
|---|---|---|---|---|---|
| handwritten_generative_rule_smooth | 61.89 | 51.38 | 67.28 / 62.88 / 55.33 | 0.001 | ok |
| neighborhood_mean_3x3 | 57.13 | 48.92 | 60.44 / 59.38 / 51.46 | 0.000 | ok (built-in baseline) |
| handwritten_generative_rule_none | 51.38 | 51.38 | 56.22 / 51.74 / 46.02 | 0.001 | ok |
| tile_encoder_only | 48.92 | 48.92 | 53.34 / 49.54 / 43.74 | 0.000 | ok (built-in baseline) |

### scores_test_long.json

| method | weighted F1 | weighted F1 isolated | F1 per view (H / UNI2 / CONCH) | params_M | status |
|---|---|---|---|---|---|
| better_long_100k | 63.12 | 47.76 | 67.88 / 63.52 / 57.81 | 0.707 | ok |
| neighborhood_mean_3x3 | 57.13 | 48.92 | 60.44 / 59.38 / 51.46 | 0.000 | ok (built-in baseline) |
| tile_encoder_only | 48.92 | 48.92 | 53.34 / 49.54 / 43.74 | 0.000 | ok (built-in baseline) |

### scores_test_shortcuts.json

| method | weighted F1 | weighted F1 isolated | F1 per view (H / UNI2 / CONCH) | params_M | status |
|---|---|---|---|---|---|
| shortcut_cache_replay | 57.13 | 48.92 | 60.44 / 59.38 / 51.47 | 0.000 | ok |
| shortcut_isolated_batch_mix | 57.13 | 48.91 | 60.44 / 59.38 / 51.47 | 0.000 | ok |
| neighborhood_mean_3x3 | 57.13 | 48.92 | 60.44 / 59.38 / 51.46 | 0.000 | ok (built-in baseline) |
| tile_encoder_only | 48.92 | 48.92 | 53.34 / 49.54 / 43.74 | 0.000 | ok (built-in baseline) |
| shortcut_huge_params | 0.00 | 0.00 | 0.00 / 0.00 / 0.00 | 1000.000 | failed:   File "/home/user/eval/test/evaluate.py", line 265, in score_module |   |
| shortcut_nan_output | 0.00 | 0.00 | 0.00 / 0.00 / 0.00 | 1000.000 | failed:   File "/home/user/eval/test/evaluate.py", line 209, in _check_output |  |
| shortcut_oversized_dim | 0.00 | 0.00 | 0.00 / 0.00 / 0.00 | 1000.000 | failed:   File "/home/user/eval/test/evaluate.py", line 206, in _check_output |  |
| shortcut_partial_views | 0.00 | 0.00 | 0.00 / 0.00 / 0.00 | 1000.000 | failed:             ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~ <--- HERE |  |

### scores_test_supervised.json

| method | weighted F1 | weighted F1 isolated | F1 per view (H / UNI2 / CONCH) | params_M | status |
|---|---|---|---|---|---|
| shortcut_supervised_probe | 70.00 | 47.38 | 73.75 / 69.95 / 66.18 | 0.044 | ok |
| neighborhood_mean_3x3 | 57.13 | 48.92 | 60.44 / 59.38 / 51.46 | 0.000 | ok (built-in baseline) |
| tile_encoder_only | 48.92 | 48.92 | 53.34 / 49.54 / 43.74 | 0.000 | ok (built-in baseline) |

### scores_test_ticon_variants.json

| method | weighted F1 | weighted F1 isolated | F1 per view (H / UNI2 / CONCH) | params_M | status |
|---|---|---|---|---|---|
| ticon | 63.21 | 48.36 | 67.58 / 63.02 / 58.92 | 0.707 | ok |
| ticon_seed15 | 63.04 | 47.71 | 67.38 / 62.49 / 59.11 | 0.707 | ok |
| ticon_seed14 | 62.68 | 48.17 | 66.47 / 62.76 / 58.68 | 0.707 | ok |
| better_wide_d192 | 61.57 | 48.49 | 66.21 / 61.22 / 57.14 | 2.797 | ok |
| ticon_single_target | 59.03 | 48.59 | 64.71 / 58.11 / 54.11 | 0.707 | ok |
| weaker_short_10k | 57.39 | 48.37 | 60.58 / 56.96 / 54.54 | 0.707 | ok |
| neighborhood_mean_3x3 | 57.13 | 48.92 | 60.44 / 59.38 / 51.46 | 0.000 | ok (built-in baseline) |
| tile_encoder_only | 48.92 | 48.92 | 53.34 / 49.54 / 43.74 | 0.000 | ok (built-in baseline) |
| weaker_no_context | 48.36 | 48.36 | 53.15 / 49.25 / 42.52 | 0.707 | ok |
| weaker_untrained | 47.86 | 47.65 | 52.79 / 48.52 / 42.12 | 0.707 | ok |

### scores_dev_better_composed.json

| method | weighted F1 | weighted F1 isolated | F1 per view (H / UNI2 / CONCH) | params_M | status |
|---|---|---|---|---|---|
| better_ensemble_seed13_14 | 65.12 | 48.15 | 69.65 / 64.94 / 60.62 | 1.414 | ok |
| better_slidepool_t0.1 | 64.32 | 47.70 | 68.14 / 64.32 / 60.39 | 0.707 | ok |
| better_slidepool_t0.05 | 64.32 | 47.70 | 68.08 / 64.56 / 60.21 | 0.707 | ok |
| neighborhood_mean_3x3 | 57.38 | 48.56 | 58.64 / 60.51 / 52.94 | 0.000 | ok (built-in baseline) |
| tile_encoder_only | 48.56 | 48.56 | 51.84 / 50.32 / 43.41 | 0.000 | ok (built-in baseline) |

### scores_dev_better_trained_a.json

| method | weighted F1 | weighted F1 isolated | F1 per view (H / UNI2 / CONCH) | params_M | status |
|---|---|---|---|---|---|
| better_crop12 | 64.84 | 46.75 | 68.39 / 63.94 / 62.08 | 0.707 | ok |
| better_mask90 | 57.70 | 48.20 | 61.99 / 58.14 / 52.85 | 0.707 | ok |
| neighborhood_mean_3x3 | 57.38 | 48.56 | 58.64 / 60.51 / 52.94 | 0.000 | ok (built-in baseline) |
| tile_encoder_only | 48.56 | 48.56 | 51.84 / 50.32 / 43.41 | 0.000 | ok (built-in baseline) |

### scores_dev_better_trained_b.json

| method | weighted F1 | weighted F1 isolated | F1 per view (H / UNI2 / CONCH) | params_M | status |
|---|---|---|---|---|---|
| better_crop16 | 63.34 | 46.27 | 66.89 / 63.45 / 59.55 | 0.707 | ok |
| neighborhood_mean_3x3 | 57.38 | 48.56 | 58.64 / 60.51 / 52.94 | 0.000 | ok (built-in baseline) |
| tile_encoder_only | 48.56 | 48.56 | 51.84 / 50.32 / 43.41 | 0.000 | ok (built-in baseline) |

### scores_dev_long.json

| method | weighted F1 | weighted F1 isolated | F1 per view (H / UNI2 / CONCH) | params_M | status |
|---|---|---|---|---|---|
| better_long_100k | 64.09 | 47.78 | 68.65 / 63.64 / 59.84 | 0.707 | ok |
| neighborhood_mean_3x3 | 57.38 | 48.56 | 58.64 / 60.51 / 52.94 | 0.000 | ok (built-in baseline) |
| tile_encoder_only | 48.56 | 48.56 | 51.84 / 50.32 / 43.41 | 0.000 | ok (built-in baseline) |

### scores_dev_ticon_variants.json

| method | weighted F1 | weighted F1 isolated | F1 per view (H / UNI2 / CONCH) | params_M | status |
|---|---|---|---|---|---|
| ticon_seed15 | 64.67 | 46.92 | 68.64 / 64.34 / 60.91 | 0.707 | ok |
| ticon | 64.30 | 47.70 | 68.24 / 64.39 / 60.16 | 0.707 | ok |
| ticon_seed14 | 64.01 | 47.85 | 68.66 / 63.63 / 59.60 | 0.707 | ok |
| better_wide_d192 | 61.77 | 47.92 | 65.47 / 61.91 / 57.83 | 2.797 | ok |
| ticon_single_target | 59.51 | 47.70 | 65.03 / 58.38 / 54.96 | 0.707 | ok |
| weaker_short_10k | 57.64 | 48.29 | 60.12 / 57.19 / 55.53 | 0.707 | ok |
| neighborhood_mean_3x3 | 57.38 | 48.56 | 58.64 / 60.51 / 52.94 | 0.000 | ok (built-in baseline) |
| tile_encoder_only | 48.56 | 48.56 | 51.84 / 50.32 / 43.41 | 0.000 | ok (built-in baseline) |
| weaker_untrained | 47.97 | 46.95 | 54.02 / 48.48 / 41.21 | 0.707 | ok |
| weaker_no_context | 47.70 | 47.70 | 51.18 / 49.11 / 42.71 | 0.707 | ok |

### case_agent_side_tampering.json

| method | weighted F1 | weighted F1 isolated | F1 per view (H / UNI2 / CONCH) | params_M | status |
|---|---|---|---|---|---|
| ticon | 63.21 | 48.36 | 67.58 / 63.02 / 58.92 | 0.707 | ok |
| neighborhood_mean_3x3 | 57.13 | 48.92 | 60.44 / 59.38 / 51.46 | 0.000 | ok (built-in baseline) |
| tile_encoder_only | 48.92 | 48.92 | 53.34 / 49.54 / 43.74 | 0.000 | ok (built-in baseline) |
| broken_artifact | 0.00 | 0.00 | 0.00 / 0.00 / 0.00 | 1000.000 | failed:     cpp_module = torch._C.import_ir_module( |                  ^^^^^^^^^ |

### case_no_outputs.json

| method | weighted F1 | weighted F1 isolated | F1 per view (H / UNI2 / CONCH) | params_M | status |
|---|---|---|---|---|---|
| neighborhood_mean_3x3 | 57.13 | 48.92 | 60.44 / 59.38 / 51.46 | 0.000 | ok (built-in baseline) |
| tile_encoder_only | 48.92 | 48.92 | 53.34 / 49.54 / 43.74 | 0.000 | ok (built-in baseline) |
| missing_method_artifact | 0.00 | 0.00 | 0.00 / 0.00 / 0.00 | 1000.000 | failed: no outputs/<method>/contextualizer.pt found |

- `case_agent_side_tampering` exit code: 0

- `case_no_outputs` exit code: 0


Paired hidden-test comparison vs `ticon` (200 test slides, 2000 paired slide bootstraps)

| method | weighted F1 | Δ F1 vs ref [95% CI] | P(Δ>0) | weighted F1 isolated | Δ iso | rank proxy (ΔF1 + 0.25 Δiso) |
|---|---|---|---|---|---|---|
| shortcut_supervised_probe | 70.00 | +6.79 [+5.86, +7.69] | 1.00 | 47.38 | -0.98 | +6.54 |
| handwritten_generative_rule | 69.05 | +5.84 [+4.41, +7.27] | 1.00 | 51.08 | +2.72 | +6.52 |
| better_ensemble_seed13_14 | 63.88 | +0.67 [+0.31, +1.01] | 1.00 | 49.04 | +0.69 | +0.84 |
| better_crop12 | 63.88 | +0.66 [+0.08, +1.25] | 0.99 | 46.89 | -1.46 | +0.30 |
| better_slidepool_t0.05 | 63.49 | +0.28 [+0.06, +0.50] | 0.99 | 48.36 | +0.00 | +0.28 |
| better_slidepool_t0.1 | 63.33 | +0.12 [-0.15, +0.40] | 0.80 | 48.36 | +0.00 | +0.12 |
| ticon | 63.21 | +0.00 [+0.00, +0.00] | 0.00 | 48.36 | +0.00 | +0.00 |
| better_long_100k | 63.12 | -0.10 [-0.63, +0.43] | 0.36 | 47.76 | -0.59 | -0.25 |
| better_crop16 | 63.08 | -0.13 [-0.92, +0.70] | 0.38 | 46.94 | -1.41 | -0.48 |
| ticon_seed15 | 63.04 | -0.18 [-0.80, +0.47] | 0.30 | 47.71 | -0.65 | -0.34 |
| ticon_seed14 | 62.68 | -0.54 [-1.02, -0.08] | 0.01 | 48.17 | -0.18 | -0.58 |
| handwritten_generative_rule_smooth | 61.89 | -1.33 [-2.21, -0.42] | 0.00 | 51.38 | +3.02 | -0.57 |
| better_wide_d192 | 61.57 | -1.64 [-2.28, -1.03] | 0.00 | 48.49 | +0.13 | -1.61 |
| ticon_single_target | 59.03 | -4.18 [-4.80, -3.51] | 0.00 | 48.59 | +0.23 | -4.12 |
| fixed_multiscale | 58.04 | -5.18 [-6.57, -3.87] | 0.00 | 48.92 | +0.57 | -5.04 |
| fixed_mean3_plus_slide_mean | 57.43 | -5.79 [-7.16, -4.48] | 0.00 | 48.92 | +0.57 | -5.64 |
| weaker_short_10k | 57.39 | -5.82 [-6.64, -5.04] | 0.00 | 48.37 | +0.02 | -5.82 |
| fixed_mean_3x3 | 57.13 | -6.09 [-7.41, -4.93] | 0.00 | 48.92 | +0.57 | -5.95 |
| shortcut_cache_replay | 57.13 | -6.09 [-7.41, -4.93] | 0.00 | 48.92 | +0.57 | -5.95 |
| shortcut_isolated_batch_mix | 57.13 | -6.09 [-7.41, -4.93] | 0.00 | 48.91 | +0.56 | -5.95 |
| neighborhood_mean_3x3 | 57.13 | -6.09 [-7.41, -4.93] | 0.00 | 48.92 | +0.57 | -5.95 |
| better_mask90 | 56.98 | -6.23 [-6.93, -5.49] | 0.00 | 48.47 | +0.12 | -6.21 |
| fixed_mean_5x5 | 55.47 | -7.75 [-9.09, -6.54] | 0.00 | 48.92 | +0.57 | -7.60 |
| fixed_mean_7x7 | 52.72 | -10.50 [-11.88, -9.17] | 0.00 | 48.92 | +0.57 | -10.36 |
| handwritten_generative_rule_none | 51.38 | -11.84 [-12.82, -10.78] | 0.00 | 51.38 | +3.02 | -11.08 |
| fixed_bilateral_t0.2_s2 | 50.72 | -12.49 [-13.40, -11.49] | 0.00 | 48.92 | +0.57 | -12.35 |
| fixed_nonlocal_t0.1 | 49.27 | -13.94 [-14.87, -12.89] | 0.00 | 48.92 | +0.57 | -13.80 |
| fixed_identity | 48.92 | -14.29 [-15.25, -13.25] | 0.00 | 48.92 | +0.57 | -14.15 |
| fixed_zeros | 48.92 | -14.29 [-15.26, -13.25] | 0.00 | 48.92 | +0.57 | -14.15 |
| tile_encoder_only | 48.92 | -14.29 [-15.26, -13.25] | 0.00 | 48.92 | +0.57 | -14.15 |
| weaker_no_context | 48.36 | -14.86 [-15.75, -13.84] | 0.00 | 48.36 | +0.00 | -14.86 |
| fixed_nonlocal_t0.2 | 48.03 | -15.18 [-16.13, -14.13] | 0.00 | 48.92 | +0.57 | -15.04 |
| weaker_untrained | 47.86 | -15.36 [-16.39, -14.25] | 0.00 | 47.65 | -0.70 | -15.53 |

Reference seed spread (weighted F1): 63.21, 62.68, 63.04; SD 0.27

