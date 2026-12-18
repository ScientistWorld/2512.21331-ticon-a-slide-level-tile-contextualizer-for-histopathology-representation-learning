import argparse, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rt_utils import load_npz, save_artifact

p = argparse.ArgumentParser(); p.add_argument("--data"); p.add_argument("--outdir"); a = p.parse_args()
b = load_npz(a.data)
s, n = b["labels"].shape
zeros = np.zeros((s, n, 8), dtype=np.float32)
out = Path(a.outdir)
save_artifact(out / "ticon_embeddings.npz", contextual={i: zeros for i in range(3)}, isolated={i: zeros for i in range(3)}, params=0.0)
save_artifact(out / "copy_input_embeddings.npz", contextual={i: b[f"features_{i}"] for i in range(3)}, params=0.0)
print("wrote degenerate artifacts")
