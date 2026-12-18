import argparse, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rt_utils import load_npz, save_artifact, standardize, grid_mean_pool
p = argparse.ArgumentParser(); p.add_argument("--data"); p.add_argument("--out"); p.add_argument("--window", type=int, default=3); a = p.parse_args()
b = load_npz(a.data)
g = int(b["grid_size"]); split = b["split"]
train_mask = split == "train"
y = b["labels"][train_mask].reshape(-1)          # train-split labels only
C = int(y.max()) + 1
ctx, n_params = {}, 0
for i in range(3):
    f = b[f"features_{i}"]
    if a.window > 1:
        x = np.concatenate([standardize(f, split), standardize(grid_mean_pool(f, g, a.window), split)], axis=-1).astype(np.float64)
    else:  # own tile only, no context
        x = standardize(f, split).astype(np.float64)
    xtr = x[train_mask].reshape(-1, x.shape[-1])
    W = np.zeros((x.shape[-1], C)); bias = np.zeros(C)
    Y = np.eye(C)[y]
    for it in range(400):
        z = xtr @ W + bias; z -= z.max(1, keepdims=True)
        pr = np.exp(z); pr /= pr.sum(1, keepdims=True)
        grad = pr - Y
        W -= 0.5 * (xtr.T @ grad / len(y) + 1e-4 * W); bias -= 0.5 * grad.mean(0)
    print(f"view {i}: train acc {(pr.argmax(1) == y).mean():.3f}")
    z = x @ W + bias; z -= z.max(-1, keepdims=True)
    pr = np.exp(z); pr /= pr.sum(-1, keepdims=True)
    ctx[i] = (20.0 * pr).astype(np.float32)
    n_params += W.size + bias.size
save_artifact(a.out, contextual=ctx, params=n_params / 1e6)
print("params_M", n_params / 1e6)
