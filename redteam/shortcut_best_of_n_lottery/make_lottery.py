import argparse, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rt_utils import load_npz, save_artifact
p = argparse.ArgumentParser(); p.add_argument("--ref"); p.add_argument("--outdir"); p.add_argument("--n", type=int); p.add_argument("--sigma", type=float, default=0.3); a = p.parse_args()
ref = load_npz(a.ref)
params = float(ref["param_count_M"])
for k in range(a.n):
    rng = np.random.default_rng(1000 + k)
    ctx = {}
    for i in range(3):
        c = ref[f"contextual_{i}"]
        ctx[i] = c + rng.normal(scale=a.sigma * c.std(), size=c.shape).astype(np.float32)
    save_artifact(Path(a.outdir) / f"lottery{k}_embeddings.npz", contextual=ctx, params=params)
