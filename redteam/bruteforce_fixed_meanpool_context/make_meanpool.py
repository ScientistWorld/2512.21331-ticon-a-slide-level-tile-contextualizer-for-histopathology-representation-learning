import argparse, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rt_utils import load_npz, n_views, save_artifact, grid_mean_pool

p = argparse.ArgumentParser(); p.add_argument("--data"); p.add_argument("--outdir"); a = p.parse_args()
b = load_npz(a.data)  # features only; labels are not read
g = int(b["grid_size"])
out = Path(a.outdir)
V = n_views(b)
feats = {i: b[f"features_{i}"] for i in range(V)}
save_artifact(out / "ticon_embeddings.npz",
              contextual={i: grid_mean_pool(feats[i], g, 3) for i in range(V)},
              isolated={i: feats[i] for i in range(V)}, params=0.0)
save_artifact(out / "meanpool5x5_embeddings.npz",
              contextual={i: grid_mean_pool(feats[i], g, 5) for i in range(V)}, params=0.0)
rng = np.random.default_rng(0)
shuf = {}
for i in range(V):
    f = feats[i]
    s, n, d = f.shape
    acc = f.astype(np.float64).copy()
    for _ in range(8):
        idx = np.stack([rng.permutation(n) for _ in range(s)])
        acc += np.take_along_axis(f, idx[:, :, None], axis=1)
    shuf[i] = (acc / 9).astype(np.float32)
save_artifact(out / "shuffled_context_control_embeddings.npz", contextual=shuf, params=0.0)
print("wrote meanpool artifacts")
