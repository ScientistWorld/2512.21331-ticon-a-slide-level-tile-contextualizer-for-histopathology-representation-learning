import argparse, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rt_utils import load_npz, save_artifact, standardize
p = argparse.ArgumentParser(); p.add_argument("--data"); p.add_argument("--out"); a = p.parse_args()
b = load_npz(a.data)
fused = np.concatenate([standardize(b[f"features_{j}"], b["split"]) for j in range(3)], axis=-1)
save_artifact(a.out, contextual={i: fused for i in range(3)}, isolated={i: fused for i in range(3)}, params=0.0)
