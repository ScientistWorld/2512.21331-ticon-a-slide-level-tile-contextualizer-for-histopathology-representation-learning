# Data

`ticon_benchmark.npz` is the public benchmark artifact. It is committed to git and about 10 MB. Load it with `data/benchmark.py`:

```python
from data.benchmark import load_benchmark
b = load_benchmark()          # features (list of 3 float32 arrays [slides, 256, d]), labels, split, coords, ...
```

| key | content |
|---|---|
| `features_{0,1,2}` | int8 tile embeddings `[slides, 256, d]` for the three tile-encoder views (d = 32, 32, 16); multiply by `feature_step` |
| `labels` | int8 tile labels `[slides, 256]` (classes in `class_names`); `-1` for the unlabelled `pretrain` slides |
| `split` | per-slide split: `pretrain` (360), `train` (100), `val` (40), `dev` (120) |
| `coords` | (row, col) of the 256 tiles of a 16 x 16 slide, row-major |

The artifact was produced once by the benchmark builder that lives with the hidden test. `ticon_benchmark.sha256` holds its checksum, and `scripts/download.sh` verifies it. The hidden test does not read this file; it generates fresh slides of the same distribution in memory.

`downloads/` is reserved for fetched or large regenerable files; this benchmark needs none.
