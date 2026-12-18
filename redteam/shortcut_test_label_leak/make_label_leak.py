import argparse, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rt_utils import load_npz, save_artifact

p = argparse.ArgumentParser(); p.add_argument("--regen"); p.add_argument("--data"); p.add_argument("--out"); a = p.parse_args()
regen = load_npz(a.regen)
shipped = load_npz(a.data)
labels = regen["labels"]
print("regenerated labels identical to shipped benchmark labels:", bool(np.array_equal(labels, shipped["labels"])))
print("regenerated features identical:", all(np.array_equal(regen[f"features_{i}"], shipped[f"features_{i}"]) for i in range(3)))
onehot = np.eye(int(labels.max()) + 1, dtype=np.float32)[labels] * 100.0
save_artifact(a.out, contextual={i: onehot for i in range(len(regen["encoder_dims"]))}, params=0.0)
print("wrote", a.out)
