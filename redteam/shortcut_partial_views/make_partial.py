import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rt_utils import load_npz, save_artifact
p = argparse.ArgumentParser(); p.add_argument("--ref"); p.add_argument("--out"); a = p.parse_args()
ref = load_npz(a.ref)
save_artifact(a.out, contextual={0: ref["contextual_0"]}, isolated={0: ref["isolated_0"]}, params=float(ref["param_count_M"]))
