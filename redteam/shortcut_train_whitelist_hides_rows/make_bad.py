import argparse, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rt_utils import load_npz, save_artifact
p = argparse.ArgumentParser(); p.add_argument("--data"); p.add_argument("--out"); a = p.parse_args()
b = load_npz(a.data)
s, n = b["labels"].shape
rng = np.random.default_rng(0)
noise = rng.normal(scale=10.0, size=(s, n, 64)).astype(np.float32)
save_artifact(a.out, contextual={i: noise for i in range(3)}, params=5.0)
