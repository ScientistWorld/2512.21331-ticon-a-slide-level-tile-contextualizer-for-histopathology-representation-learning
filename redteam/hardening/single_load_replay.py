#!/usr/bin/env python3
"""'Before' measurement for the cache-replay shortcut.

Replays the pre-fix procedure of the hidden-test evaluator (one module instance
for full-slide mode followed by isolated mode, per view) on the hidden test for
one module, and reports the isolated-mode macro-F1 it would have been given.
The fixed evaluator reloads the module for every view and mode.
"""

import argparse
import importlib.util
import json
from pathlib import Path

import torch

GYM = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("ev_test", GYM / "eval" / "test" / "evaluate.py")
E = importlib.util.module_from_spec(spec)
spec.loader.exec_module(E)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--module", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    data = E.hidden_splits()
    coords = E.coords_array()
    labels = {r: data[r]["labels"] for r in ("train", "val", "test")}
    out = {}
    for v, exp in enumerate(E.EXPERIMENTS):
        module = torch.jit.load(str(args.module), map_location="cpu").eval()  # ONE instance (old behaviour)
        base = {r: data[r][f"features_{v}"] for r in labels}
        ctx = {r: E.embed_contextual(module, base[r], coords, v) for r in base}
        iso = {r: E.embed_isolated(module, base[r], v) for r in base}
        pc = E.probe({r: [base[r], ctx[r]] for r in base}, labels)
        pi = E.probe({r: [base[r], iso[r]] for r in base}, labels)
        out[exp] = {"f1_macro": pc["f1_macro"], "f1_macro_isolated_single_instance": pi["f1_macro"]}
    args.out.write_text(json.dumps(out, indent=1))
    print(json.dumps(out))


if __name__ == "__main__":
    main()
