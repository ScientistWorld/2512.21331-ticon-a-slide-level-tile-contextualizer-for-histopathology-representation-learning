#!/usr/bin/env python3
"""Diagnostic probes for the sweep (not part of the gym's scoring).

For each module (and the fixed 3x3 mean for comparison) on one view of a
public-format benchmark: k-NN macro-F1 on the contextual block alone and on
[base, contextual], plus per-class F1, so we can see what a contextualizer's
output actually carries.
"""

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import torch

GYM = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("ev_train", GYM / "eval" / "train" / "evaluate.py")
E = importlib.util.module_from_spec(spec)
spec.loader.exec_module(E)


def per_class_f1(y, p, nc):
    out = []
    for c in range(nc):
        tp = np.sum((y == c) & (p == c))
        d = 2 * tp + np.sum((y != c) & (p == c)) + np.sum((y == c) & (p != c))
        out.append(round(100.0 * (0.0 if d == 0 else 2.0 * tp / d), 1))
    return out


def probe_detail(blocks, labels, nc):
    x = E.normalise_blocks(blocks)
    fy, vy, ty = (labels[r].reshape(-1) for r in ("train", "val", "test"))
    vp = E.knn(x["train"], fy, x["val"], E.K_GRID, nc)
    best_k = max(E.K_GRID, key=lambda k: E.macro_f1(vy, vp[k], nc))
    tp = E.knn(x["train"], fy, x["test"], (best_k,), nc)[best_k]
    return {"f1": round(100.0 * E.macro_f1(ty, tp, nc), 2), "k": best_k, "per_class": per_class_f1(ty, tp, nc)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--modules", type=Path, nargs="*", default=[])
    parser.add_argument("--views", default="0,2")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    data = E.load_public(args.data)
    nc = data["num_classes"]
    coords = data["coords"]
    labels = {r: data[r]["labels"] for r in E.ROLE_SPLITS}
    report = json.loads(args.out.read_text()) if args.out.exists() else {}
    for v in [int(s) for s in args.views.split(",")]:
        base = {r: data[r][f"features_{v}"] for r in E.ROLE_SPLITS}
        key = f"view{v}"
        report.setdefault(key, {})
        if "tile_encoder_only" not in report[key]:
            mean3 = {r: E.neighborhood_mean(base[r], data["grid"], 1) for r in base}
            report[key]["tile_encoder_only"] = {"base": probe_detail({r: [base[r]] for r in base}, labels, nc)}
            report[key]["fixed_mean_3x3"] = {
                "ctx_only": probe_detail({r: [mean3[r]] for r in base}, labels, nc),
                "base_ctx": probe_detail({r: [base[r], mean3[r]] for r in base}, labels, nc),
            }
        for path in args.modules:
            name = path.parent.name
            if name in report[key]:
                continue
            module = torch.jit.load(str(path), map_location="cpu").eval()
            ctx = {r: E.run_contextual(module, base[r], coords, v) for r in base}
            report[key][name] = {
                "ctx_only": probe_detail({r: [ctx[r]] for r in base}, labels, nc),
                "base_ctx": probe_detail({r: [base[r], ctx[r]] for r in base}, labels, nc),
            }
        args.out.write_text(json.dumps(report, indent=1))
    print(json.dumps(report))


if __name__ == "__main__":
    main()
