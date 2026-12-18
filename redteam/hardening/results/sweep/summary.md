# World / configuration sweep (dev slice, k-NN probe as in the evaluators)

## World B

`{"config": "B", "overrides": {"TILE_NOISE": 0.6, "SUBTYPE_OFFSET": 0.3, "ARTIFACT_RATE": 0.1}, "class_frequency": {"dermis": 0.7051, "epidermis": 0.0827, "inflammation": 0.0609, "necrosis": 0.0359, "tumor_a": 0.0621, "tumor_b": 0.0533}, "clipped_fraction": {"0": 0.0, "1": 0.0, "2": 0.0}}`

| method | H F1 | U F1 | C F1 | weighted F1 | weighted isolated | context gain | status |
|---|---|---|---|---|---|---|---|
| ticon_d192_h12_16k | 63.54 | 61.51 | 55.67 | **60.27** | 41.99 | +18.28 | ok |
| ticon_h12_50k_b256 | 63.73 | 60.05 | 53.79 | **59.24** | 41.71 | +17.52 | ok |
| neighborhood_mean_3x3 | 58.26 | 59.07 | 51.38 | **56.26** | 42.25 | +14.01 | ok (built-in baseline) |
| fixed_mean3_plus_slide_mean | 57.90 | 58.24 | 51.60 | **55.94** | 42.25 | +13.69 | ok |
| ticon_h12_16k | 59.82 | 57.06 | 50.73 | **55.91** | 42.03 | +13.88 | ok |
| fixed_multiscale | 57.70 | 58.14 | 50.86 | **55.59** | 42.25 | +13.34 | ok |
| fixed_mean_5x5 | 54.15 | 54.17 | 48.22 | **52.20** | 42.25 | +9.95 | ok |
| ticon_h12_4k | 52.24 | 49.60 | 43.56 | **48.50** | 42.13 | +6.37 | ok |
| fixed_mean_7x7 | 50.42 | 50.57 | 43.82 | **48.29** | 42.25 | +6.05 | ok |
| ticon_h6_4k | 50.61 | 47.58 | 41.81 | **46.70** | 41.79 | +4.92 | ok |
| fixed_bilateral_t0.2_s2 | 48.94 | 47.09 | 38.78 | **44.98** | 42.25 | +2.73 | ok |
| fixed_nonlocal_t0.1 | 47.00 | 44.78 | 36.83 | **42.91** | 42.25 | +0.67 | ok |
| fixed_nonlocal_t0.2 | 46.15 | 44.58 | 37.04 | **42.63** | 42.25 | +0.38 | ok |
| tile_encoder_only | 46.19 | 44.17 | 36.28 | **42.25** | 42.25 | +0.00 | ok (built-in baseline) |
| ticon_h12_untrained | 45.38 | 41.23 | 34.57 | **40.45** | 39.98 | +0.46 | ok |

## World C

`{"config": "C", "overrides": {"TILE_NOISE": 0.45, "SUBTYPE_OFFSET": 0.2, "NECROSIS_OFFSET": 0.6, "ARTIFACT_RATE": 0.12}, "class_frequency": {"dermis": 0.7051, "epidermis": 0.0827, "inflammation": 0.0609, "necrosis": 0.0359, "tumor_a": 0.0621, "tumor_b": 0.0533}, "clipped_fraction": {"0": 0.0, "1": 0.0, "2": 0.0}}`

| method | H F1 | U F1 | C F1 | weighted F1 | weighted isolated | context gain | status |
|---|---|---|---|---|---|---|---|
| fixed_mean3_plus_slide_mean | 61.05 | 61.00 | 53.49 | **58.54** | 47.82 | +10.72 | ok |
| neighborhood_mean_3x3 | 60.84 | 60.97 | 53.53 | **58.47** | 47.82 | +10.64 | ok (built-in baseline) |
| fixed_multiscale | 60.66 | 60.47 | 53.70 | **58.30** | 47.82 | +10.48 | ok |
| fixed_mean_5x5 | 57.91 | 56.85 | 50.55 | **55.13** | 47.82 | +7.31 | ok |
| fixed_mean_7x7 | 54.71 | 53.95 | 47.61 | **52.12** | 47.82 | +4.29 | ok |
| ticon_h12_4k | 55.86 | 52.14 | 47.74 | **51.95** | 47.32 | +4.63 | ok |
| fixed_bilateral_t0.2_s2 | 54.74 | 51.17 | 44.70 | **50.25** | 47.82 | +2.42 | ok |
| fixed_nonlocal_t0.1 | 51.98 | 49.43 | 43.44 | **48.32** | 47.82 | +0.50 | ok |
| fixed_nonlocal_t0.2 | 51.95 | 48.95 | 42.70 | **47.91** | 47.82 | +0.08 | ok |
| tile_encoder_only | 52.32 | 48.60 | 42.42 | **47.82** | 47.82 | +0.00 | ok (built-in baseline) |

## World E

`{"config": "E", "overrides": {"TILE_NOISE": 0.4, "SUBTYPE_OFFSET": 0.15, "NECROSIS_OFFSET": 0.4, "ARTIFACT_RATE": 0.1, "SOLID_PROB": 0.4}, "class_frequency": {"dermis": 0.7303, "epidermis": 0.0827, "inflammation": 0.0592, "necrosis": 0.0238, "tumor_a": 0.0564, "tumor_b": 0.0476}, "clipped_fraction": {"0": 0.0, "1": 0.0, "2": 0.0}}`

| method | H F1 | U F1 | C F1 | weighted F1 | weighted isolated | context gain | status |
|---|---|---|---|---|---|---|---|
| ticon_h12_50k_b256 | 68.24 | 64.39 | 60.16 | **64.30** | 47.70 | +16.61 | ok |
| ticon_d192_h12_16k | 63.97 | 61.52 | 58.18 | **61.25** | 48.20 | +13.05 | ok |
| fixed_multiscale | 61.50 | 61.69 | 53.91 | **59.06** | 48.56 | +10.50 | ok |
| fixed_mean3_plus_slide_mean | 59.87 | 60.64 | 53.18 | **57.92** | 48.56 | +9.36 | ok |
| neighborhood_mean_3x3 | 58.64 | 60.51 | 52.94 | **57.38** | 48.56 | +8.82 | ok (built-in baseline) |
| ticon_h12_16k | 58.67 | 56.80 | 55.18 | **56.90** | 48.05 | +8.86 | ok |
| fixed_mean_5x5 | 58.76 | 58.82 | 50.95 | **56.20** | 48.56 | +7.65 | ok |
| fixed_mean_7x7 | 56.72 | 56.11 | 47.97 | **53.63** | 48.56 | +5.07 | ok |
| ticon_h12_4k | 54.01 | 51.91 | 48.34 | **51.44** | 48.07 | +3.38 | ok |
| fixed_bilateral_t0.2_s2 | 53.79 | 51.49 | 45.00 | **50.13** | 48.56 | +1.57 | ok |
| ticon_h6_4k | 53.50 | 50.68 | 45.83 | **50.04** | 47.72 | +2.32 | ok |
| fixed_nonlocal_t0.1 | 52.12 | 49.90 | 43.86 | **48.66** | 48.56 | +0.10 | ok |
| tile_encoder_only | 51.84 | 50.32 | 43.41 | **48.56** | 48.56 | +0.00 | ok (built-in baseline) |
| fixed_nonlocal_t0.2 | 51.31 | 49.63 | 43.60 | **48.21** | 48.56 | -0.35 | ok |
| ticon_h12_untrained | 54.02 | 48.48 | 41.21 | **47.97** | 46.95 | +1.02 | ok |

