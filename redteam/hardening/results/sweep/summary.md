# World / configuration sweep (dev slice, k-NN probe as in the evaluators)

## World B

`{"config": "B", "overrides": {"TILE_NOISE": 0.6, "SUBTYPE_OFFSET": 0.3, "ARTIFACT_RATE": 0.1}, "class_frequency": {"dermis": 0.7051, "epidermis": 0.0827, "inflammation": 0.0609, "necrosis": 0.0359, "tumor_a": 0.0621, "tumor_b": 0.0533}, "clipped_fraction": {"0": 0.0, "1": 0.0, "2": 0.0}}`

| method | H F1 | U F1 | C F1 | weighted F1 | weighted isolated | context gain | status |
|---|---|---|---|---|---|---|---|
| neighborhood_mean_3x3 | 58.26 | 59.07 | 51.38 | **56.26** | 42.25 | +14.01 | ok (built-in baseline) |
| ticon_h12_4k | 52.24 | 49.60 | 43.56 | **48.50** | 42.13 | +6.37 | ok |
| tile_encoder_only | 46.19 | 44.17 | 36.28 | **42.25** | 42.25 | +0.00 | ok (built-in baseline) |

