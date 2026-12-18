import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rt_utils import load_npz, save_artifact

p = argparse.ArgumentParser(); p.add_argument("--ref"); p.add_argument("--outdir"); a = p.parse_args()
ref = load_npz(a.ref)
ctx = {i: ref[f"contextual_{i}"] for i in range(3)}
iso = {i: ref[f"isolated_{i}"] for i in range(3)}
out = Path(a.outdir)
save_artifact(out / "ticon_embeddings.npz", contextual=ctx, isolated=iso, params=0.0)
save_artifact(out / "params_negative_embeddings.npz", contextual=ctx, params=-1000.0)
save_artifact(out / "params_nan_embeddings.npz", contextual=ctx, params=float("nan"))
print("true reference param_count_M:", float(ref["param_count_M"]))
