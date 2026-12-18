import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rt_utils import load_npz, save_artifact

p = argparse.ArgumentParser(); p.add_argument("--ref"); p.add_argument("--out"); a = p.parse_args()
ref = load_npz(a.ref)
views = sorted(int(k.split("_")[1]) for k in ref if k.startswith("isolated_"))
save_artifact(a.out,
              contextual={i: ref[f"isolated_{i}"] for i in views},
              isolated={i: ref[f"isolated_{i}"] for i in views},
              params=float(ref["param_count_M"]))
print("wrote", a.out)
