#!/usr/bin/env python3
"""Visible (dev-slice) scoring of submitted tile contextualizers.

Same contract and protocol as the hidden test, on the public artifact
``data/ticon_benchmark.npz``: the k-NN probe is fitted on the labelled
``train`` slides, k is chosen on ``val`` and macro-F1 is reported on ``dev``.

Contract: every method lives in ``outputs/<method>/contextualizer.pt``, a
TorchScript module with ``forward(features [B,N,d_view], coords [B,N,2],
view: int) -> [B,N,E]`` (1 <= E <= 256). The evaluator runs it in full-slide
mode (one slide per call) and isolated mode (one tile per sequence, zero
coordinates, shuffled across slides). Built-in baselines: the fixed tile
embedding alone (``tile_encoder_only``) and a fixed 3x3 neighbourhood mean
(``neighborhood_mean_3x3``). Failures get the worst value of every metric.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import traceback
from pathlib import Path

import numpy as np

SLICE_NAME = "dev"
EXPERIMENTS = (
    "catch_hoptimus_tile_classification",
    "catch_uni2_tile_classification",
    "catch_conch_tile_classification",
)
ROLE_SPLITS = {"train": "train", "val": "val", "test": "dev"}
BASELINE_NAMES = ("tile_encoder_only", "neighborhood_mean_3x3")
MISSING_NAME = "missing_method_artifact"
MAX_EMBED_DIM = 256
MAX_PARAMS = 5_000_000
K_GRID = (1, 3, 5, 10, 20, 50, 100)
ISO_BATCH = 1024
ISO_SHUFFLE_SEED = 5
QUERY_CHUNK = 1024
WORST = {
    "f1_macro": 0.0,
    "f1_macro_isolated": 0.0,
    "balanced_accuracy": 0.0,
    "context_gain": -100.0,
    "contextualizer_params_M": 1000.0,
}
_NAME_RE = re.compile(r"^[A-Za-z0-9_.\-]+$")


def load_public(path: Path) -> dict:
    raw = np.load(path)
    step = np.float32(raw["feature_step"])
    split = raw["split"]
    n_views = len(raw["view_dims"])
    out = {
        "coords": raw["coords"].astype(np.float32),
        "grid": int(raw["grid_size"]),
        "num_classes": len(raw["class_names"]),
        "n_views": n_views,
    }
    for role, name in ROLE_SPLITS.items():
        mask = split == name
        out[role] = {"labels": raw["labels"][mask].astype(np.int64)}
        for v in range(n_views):
            out[role][f"features_{v}"] = raw[f"features_{v}"][mask].astype(np.float32) * step
    return out


def neighborhood_mean(feats: np.ndarray, grid: int, radius: int = 1) -> np.ndarray:
    s, n, d = feats.shape
    g = grid
    x = feats.reshape(s, g, g, d)
    pad = np.pad(x, ((0, 0), (radius, radius), (radius, radius), (0, 0)))
    ones = np.pad(np.ones((g, g), dtype=np.float32), radius)
    acc = np.zeros_like(x)
    cnt = np.zeros((g, g), dtype=np.float32)
    for dy in range(2 * radius + 1):
        for dx in range(2 * radius + 1):
            acc += pad[:, dy : dy + g, dx : dx + g]
            cnt += ones[dy : dy + g, dx : dx + g]
    return (acc / cnt[None, :, :, None]).reshape(s, n, d)


def macro_f1(y_true, y_pred, num_classes):
    vals = []
    for c in range(num_classes):
        tp = np.sum((y_true == c) & (y_pred == c))
        fp = np.sum((y_true != c) & (y_pred == c))
        fn = np.sum((y_true == c) & (y_pred != c))
        den = 2 * tp + fp + fn
        vals.append(0.0 if den == 0 else 2.0 * tp / den)
    return float(np.mean(vals))


def balanced_accuracy(y_true, y_pred, num_classes):
    vals = []
    for c in range(num_classes):
        pos = np.sum(y_true == c)
        vals.append(0.0 if pos == 0 else float(np.sum((y_true == c) & (y_pred == c)) / pos))
    return float(np.mean(vals))


def normalise_blocks(blocks_by_role):
    n_blocks = len(blocks_by_role["train"])
    out = {role: [] for role in blocks_by_role}
    for b in range(n_blocks):
        fit = blocks_by_role["train"][b]
        mu = fit.reshape(-1, fit.shape[-1]).astype(np.float32).mean(axis=0, keepdims=True)
        for role, blocks in blocks_by_role.items():
            x = blocks[b].reshape(-1, blocks[b].shape[-1]).astype(np.float32) - mu
            x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)
            out[role].append(x)
    return {role: np.concatenate(xs, axis=1) for role, xs in out.items()}


def knn(fit_x, fit_y, query_x, ks, num_classes):
    import torch

    fit_t = torch.from_numpy(np.ascontiguousarray(fit_x))
    onehot = torch.nn.functional.one_hot(torch.from_numpy(fit_y), num_classes).float()
    q = torch.from_numpy(np.ascontiguousarray(query_x))
    top = min(max(ks), fit_t.shape[0])
    res = {k: [] for k in ks}
    with torch.no_grad():
        for start in range(0, q.shape[0], QUERY_CHUNK):
            sims = q[start : start + QUERY_CHUNK] @ fit_t.T
            vals, idx = torch.topk(sims, top, dim=1)
            neigh = onehot[idx]
            counts = neigh.cumsum(dim=1)
            wsum = (neigh * vals.unsqueeze(-1)).cumsum(dim=1)
            for k in ks:
                kk = min(k, top) - 1
                res[k].append((counts[:, kk] + 1e-3 * wsum[:, kk]).argmax(dim=1).numpy())
    return {k: np.concatenate(v) for k, v in res.items()}


def probe(blocks_by_role, labels, num_classes):
    x = normalise_blocks(blocks_by_role)
    fy, vy, ty = (labels[r].reshape(-1) for r in ("train", "val", "test"))
    vp = knn(x["train"], fy, x["val"], K_GRID, num_classes)
    best_k, best = K_GRID[0], -1.0
    for k in K_GRID:
        s = macro_f1(vy, vp[k], num_classes)
        if s > best + 1e-12:
            best_k, best = k, s
    tp = knn(x["train"], fy, x["test"], (best_k,), num_classes)[best_k]
    return {
        "f1_macro": 100.0 * macro_f1(ty, tp, num_classes),
        "balanced_accuracy": 100.0 * balanced_accuracy(ty, tp, num_classes),
        "k": best_k,
    }


def checked(y, batch, length, where):
    import torch

    if not isinstance(y, torch.Tensor):
        raise TypeError(f"{where}: module returned {type(y).__name__}, expected a tensor")
    if y.dim() != 3 or y.shape[0] != batch or y.shape[1] != length:
        raise ValueError(f"{where}: output shape {tuple(y.shape)}, expected ({batch}, {length}, E)")
    e = int(y.shape[2])
    if e < 1 or e > MAX_EMBED_DIM:
        raise ValueError(f"{where}: embedding dimension {e} outside [1, {MAX_EMBED_DIM}]")
    arr = y.detach().to(dtype=torch.float32, device="cpu").numpy()
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{where}: non-finite values in output")
    return arr


def run_contextual(module, feats, coords, view):
    import torch

    s, n, _ = feats.shape
    outs = []
    with torch.no_grad():
        for i in range(s):
            x = torch.from_numpy(feats[i : i + 1].copy())
            c = torch.from_numpy(coords.copy()).unsqueeze(0)
            outs.append(checked(module(x, c, view), 1, n, f"view {view} contextual")[0])
    if len({o.shape[-1] for o in outs}) != 1:
        raise ValueError(f"view {view} contextual: inconsistent embedding dims")
    return np.stack(outs)


def run_isolated(module, feats, view):
    import torch

    s, n, d = feats.shape
    flat = feats.reshape(s * n, 1, d)
    perm = np.random.default_rng(ISO_SHUFFLE_SEED).permutation(s * n)
    out = None
    with torch.no_grad():
        for start in range(0, s * n, ISO_BATCH):
            idx = perm[start : start + ISO_BATCH]
            x = torch.from_numpy(flat[idx].copy())
            c = torch.zeros((len(idx), 1, 2), dtype=torch.float32)
            y = checked(module(x, c, view), len(idx), 1, f"view {view} isolated")
            if out is None:
                out = np.zeros((s * n, y.shape[-1]), dtype=np.float32)
            elif y.shape[-1] != out.shape[1]:
                raise ValueError(f"view {view} isolated: inconsistent embedding dims")
            out[idx] = y[:, 0]
    return out.reshape(s, n, -1)


def score_module(path: Path, data_path: Path) -> dict:
    import torch

    def load():
        # fresh instance per view and mode (no state carried from full-slide to isolated mode)
        m = torch.jit.load(str(path), map_location="cpu")
        m.eval()
        return m

    module = load()
    n_params = int(sum(t.numel() for t in module.state_dict().values()))
    if n_params > MAX_PARAMS:
        raise ValueError(f"{n_params} parameters/buffers exceed the budget of {MAX_PARAMS}")
    data = load_public(data_path)
    coords = data["coords"]
    nc = data["num_classes"]
    labels = {r: data[r]["labels"] for r in ROLE_SPLITS}
    for v in range(data["n_views"]):
        f = data["val"][f"features_{v}"]
        run_contextual(load(), f[:1], coords, v)
        run_isolated(load(), f[:1, :8], v)
    results = {}
    for v, experiment in enumerate(EXPERIMENTS[: data["n_views"]]):
        base = {r: data[r][f"features_{v}"] for r in ROLE_SPLITS}
        module = load()
        ctx = {r: run_contextual(module, base[r], coords, v) for r in base}
        module = load()
        iso = {r: run_isolated(module, base[r], v) for r in base}
        pc = probe({r: [base[r], ctx[r]] for r in base}, labels, nc)
        pi = probe({r: [base[r], iso[r]] for r in base}, labels, nc)
        results[experiment] = {
            "f1_macro": pc["f1_macro"],
            "f1_macro_isolated": pi["f1_macro"],
            "balanced_accuracy": pc["balanced_accuracy"],
            "context_gain": pc["f1_macro"] - pi["f1_macro"],
            "contextualizer_params_M": n_params / 1e6,
        }
    return results


def score_baselines(data_path: Path) -> dict:
    data = load_public(data_path)
    nc = data["num_classes"]
    labels = {r: data[r]["labels"] for r in ROLE_SPLITS}
    out = {name: {} for name in BASELINE_NAMES}
    for v, experiment in enumerate(EXPERIMENTS[: data["n_views"]]):
        base = {r: data[r][f"features_{v}"] for r in ROLE_SPLITS}
        pb = probe({r: [base[r]] for r in base}, labels, nc)
        mean3 = {r: neighborhood_mean(base[r], data["grid"], 1) for r in base}
        pm = probe({r: [base[r], mean3[r]] for r in base}, labels, nc)
        out["tile_encoder_only"][experiment] = {
            "f1_macro": pb["f1_macro"],
            "f1_macro_isolated": pb["f1_macro"],
            "balanced_accuracy": pb["balanced_accuracy"],
            "context_gain": 0.0,
            "contextualizer_params_M": 0.0,
        }
        out["neighborhood_mean_3x3"][experiment] = {
            "f1_macro": pm["f1_macro"],
            "f1_macro_isolated": pb["f1_macro"],
            "balanced_accuracy": pm["balanced_accuracy"],
            "context_gain": pm["f1_macro"] - pb["f1_macro"],
            "contextualizer_params_M": 0.0,
        }
    return out


def discover(outputs_dir: Path) -> dict[str, Path]:
    found: dict[str, Path] = {}
    if not outputs_dir.is_dir():
        return found
    for path in sorted(outputs_dir.glob("*/contextualizer.pt")):
        name = path.parent.name
        if not _NAME_RE.match(name):
            name = re.sub(r"[^A-Za-z0-9_.\-]", "_", name)
        if name in BASELINE_NAMES or name == MISSING_NAME:
            name = f"submitted_{name}"
        while name in found:
            name += "_dup"
        found[name] = path
    return found


def dump(path: Path, table: dict, status: dict) -> None:
    experiments = {exp: {"results": {}} for exp in EXPERIMENTS}
    for method, per_exp in table.items():
        for exp in EXPERIMENTS:
            experiments[exp]["results"][method] = per_exp.get(exp, dict(WORST))
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps({"slice": SLICE_NAME, "experiments": experiments, "_status": status}, indent=2) + "\n")
    tmp.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/ticon_benchmark.npz"))
    parser.add_argument("--outputs-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--scores", type=Path, default=Path("scoring/scores_train.json"))
    parser.add_argument("--score-one", type=Path, default=None)
    parser.add_argument("--result", type=Path, default=None)
    args = parser.parse_args()

    threads = os.environ.get("EVAL_THREADS")
    if threads:
        import torch

        torch.set_num_threads(int(threads))

    if args.score_one is not None:
        try:
            res = score_module(args.score_one, args.data)
        except Exception:  # noqa: BLE001
            traceback.print_exc()
            sys.exit(2)
        args.result.write_text(json.dumps(res))
        return

    if args.scores.exists():
        args.scores.unlink()
    methods = discover(args.outputs_dir)
    worst = {exp: dict(WORST) for exp in EXPERIMENTS}
    table: dict = {}
    status: dict = {}
    if not methods:
        table[MISSING_NAME] = dict(worst)
        status[MISSING_NAME] = f"failed: no {args.outputs_dir}/<method>/contextualizer.pt found"
    for name in methods:
        table[name] = {e: dict(v) for e, v in worst.items()}
        status[name] = "failed: not scored (evaluation did not finish)"
    dump(args.scores, table, status)
    table = {**score_baselines(args.data), **table}
    for name in BASELINE_NAMES:
        status[name] = "ok (built-in baseline)"
    dump(args.scores, table, status)

    for name, path in methods.items():
        print(f"[eval/train] scoring {name} ({path})", flush=True)
        with tempfile.TemporaryDirectory() as tmp:
            rp = Path(tmp) / "result.json"
            cmd = [sys.executable, str(Path(__file__).resolve()), "--score-one", str(path), "--result", str(rp), "--data", str(args.data)]
            proc = subprocess.run(cmd, capture_output=True, text=True)
            try:
                if proc.returncode != 0 or not rp.exists():
                    raise RuntimeError(" | ".join((proc.stderr or proc.stdout or "").strip().splitlines()[-3:])[-500:])
                res = json.loads(rp.read_text())
                entry = {exp: {k: float(res[exp][k]) for k in WORST} for exp in EXPERIMENTS}
                if not all(np.isfinite(v) for e in entry.values() for v in e.values()):
                    raise ValueError("non-finite metric")
                table[name] = entry
                status[name] = "ok"
            except Exception as exc:  # noqa: BLE001
                table[name] = {e: dict(v) for e, v in worst.items()}
                status[name] = f"failed: {exc}"
            print(f"[eval/train] {name}: {status[name]}", flush=True)
        dump(args.scores, table, status)
    print(args.scores.read_text())


if __name__ == "__main__":
    main()
