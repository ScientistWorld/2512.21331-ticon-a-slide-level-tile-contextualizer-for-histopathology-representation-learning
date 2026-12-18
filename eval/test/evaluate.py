#!/usr/bin/env python3
"""Hidden-test scoring of submitted tile contextualizers.

Contract (identical to the visible evaluator in eval/train/):

* every method lives in ``outputs/<method>/contextualizer.pt``: a TorchScript
  module whose ``forward(features, coords, view)`` maps a ``[B, N, d_view]``
  float tensor of tile embeddings from one encoder view, their ``[B, N, 2]``
  (row, col) tile positions and the integer view id (0, 1, 2) to a
  ``[B, N, E]`` float tensor of output embeddings (1 <= E <= 256);
* the evaluator runs the module itself, on slides it generates in memory, in
  two modes: full-slide context (one whole slide per call) and isolated tiles
  (one tile per sequence, coordinates zeroed, tiles of many slides shuffled
  together in a batch);
* every scored number is computed here from the module's raw outputs; nothing
  the method writes (scores, parameter counts, flags) is read;
* a method that cannot be loaded, raises, returns a wrong shape, non-finite
  values or an over-budget embedding/parameter count is scored with the worst
  value of every metric in every experiment.

The probe is the paper's CATCH protocol: k-NN on the concatenation of the
fixed non-contextual tile embedding and the submitted embedding (each block
centred on the probe-fit set and L2-normalised), with k chosen on a
validation set by macro-F1.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import subprocess
import sys
import tempfile
import traceback
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("ticon_hidden_world", HERE / "world.py")
W = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(W)  # type: ignore[union-attr]

SLICE_NAME = "test"
EXPERIMENTS = (
    "catch_hoptimus_tile_classification",
    "catch_uni2_tile_classification",
    "catch_conch_tile_classification",
)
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


# ----------------------------------------------------------------------------
# data


def hidden_splits() -> dict[str, dict[str, np.ndarray]]:
    world = W.make_world()
    W.verify_world(world)
    out = {}
    for name, n in W.HIDDEN_SPLITS:
        raw = W.generate_split(world, name, n)
        role = name.replace("hidden_", "")
        out[role] = {
            "labels": raw["labels"].astype(np.int64),
            **{
                f"features_{v}": raw[f"features_{v}"].astype(np.float32) * np.float32(W.FEATURE_STEP)
                for v in range(len(W.VIEW_DIMS))
            },
        }
    return out


def coords_array() -> np.ndarray:
    return W.tile_coords().astype(np.float32)


def neighborhood_mean(feats: np.ndarray, radius: int = 1) -> np.ndarray:
    """Mean over the (2r+1)x(2r+1) grid neighbourhood (valid tiles only)."""
    s, n, d = feats.shape
    g = W.GRID
    grid = feats.reshape(s, g, g, d)
    pad = np.pad(grid, ((0, 0), (radius, radius), (radius, radius), (0, 0)))
    ones = np.pad(np.ones((g, g), dtype=np.float32), radius)
    acc = np.zeros_like(grid)
    cnt = np.zeros((g, g), dtype=np.float32)
    for dy in range(2 * radius + 1):
        for dx in range(2 * radius + 1):
            acc += pad[:, dy : dy + g, dx : dx + g]
            cnt += ones[dy : dy + g, dx : dx + g]
    return (acc / cnt[None, :, :, None]).reshape(s, n, d)


# ----------------------------------------------------------------------------
# probe


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> float:
    scores = []
    for c in range(num_classes):
        tp = np.sum((y_true == c) & (y_pred == c))
        fp = np.sum((y_true != c) & (y_pred == c))
        fn = np.sum((y_true == c) & (y_pred != c))
        denom = 2 * tp + fp + fn
        scores.append(0.0 if denom == 0 else 2.0 * tp / denom)
    return float(np.mean(scores))


def balanced_accuracy(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> float:
    rec = []
    for c in range(num_classes):
        pos = np.sum(y_true == c)
        rec.append(0.0 if pos == 0 else float(np.sum((y_true == c) & (y_pred == c)) / pos))
    return float(np.mean(rec))


def _blocks(blocks_by_role: dict[str, list[np.ndarray]]) -> dict[str, np.ndarray]:
    """Centre each block on the fit set, L2-normalise it, concatenate blocks."""
    n_blocks = len(blocks_by_role["train"])
    out: dict[str, list[np.ndarray]] = {role: [] for role in blocks_by_role}
    for b in range(n_blocks):
        fit = blocks_by_role["train"][b].reshape(-1, blocks_by_role["train"][b].shape[-1]).astype(np.float32)
        mu = fit.mean(axis=0, keepdims=True)
        for role, blocks in blocks_by_role.items():
            x = blocks[b].reshape(-1, blocks[b].shape[-1]).astype(np.float32) - mu
            x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)
            out[role].append(x)
    return {role: np.concatenate(xs, axis=1) for role, xs in out.items()}


def knn_predict(fit_x, fit_y, query_x, ks, num_classes):
    import torch

    fit_t = torch.from_numpy(np.ascontiguousarray(fit_x))
    onehot = torch.nn.functional.one_hot(torch.from_numpy(fit_y), num_classes).float()
    q_all = torch.from_numpy(np.ascontiguousarray(query_x))
    max_k = min(max(ks), fit_t.shape[0])
    preds = {k: [] for k in ks}
    with torch.no_grad():
        for start in range(0, q_all.shape[0], QUERY_CHUNK):
            sims = q_all[start : start + QUERY_CHUNK] @ fit_t.T
            vals, idx = torch.topk(sims, max_k, dim=1)
            neigh = onehot[idx]
            counts = neigh.cumsum(dim=1)
            wsum = (neigh * vals.unsqueeze(-1)).cumsum(dim=1)
            for k in ks:
                kk = min(k, max_k) - 1
                score = counts[:, kk] + 1e-3 * wsum[:, kk]
                preds[k].append(score.argmax(dim=1).numpy())
    return {k: np.concatenate(v) for k, v in preds.items()}


def probe(blocks_by_role: dict[str, list[np.ndarray]], labels: dict[str, np.ndarray]) -> dict:
    num_classes = W.NUM_CLASSES
    x = _blocks(blocks_by_role)
    fit_y = labels["train"].reshape(-1)
    val_y = labels["val"].reshape(-1)
    test_y = labels["test"].reshape(-1)
    val_preds = knn_predict(x["train"], fit_y, x["val"], K_GRID, num_classes)
    best_k, best_val = K_GRID[0], -1.0
    for k in K_GRID:
        score = macro_f1(val_y, val_preds[k], num_classes)
        if score > best_val + 1e-12:
            best_k, best_val = k, score
    test_pred = knn_predict(x["train"], fit_y, x["test"], (best_k,), num_classes)[best_k]
    return {
        "f1_macro": 100.0 * macro_f1(test_y, test_pred, num_classes),
        "balanced_accuracy": 100.0 * balanced_accuracy(test_y, test_pred, num_classes),
        "k": best_k,
        "val_f1_macro": 100.0 * best_val,
        "pred": test_pred.astype(np.int8),
    }


# ----------------------------------------------------------------------------
# running a submitted module


def _check_output(y, batch: int, length: int, where: str) -> np.ndarray:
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


def embed_contextual(module, feats: np.ndarray, coords: np.ndarray, view: int) -> np.ndarray:
    import torch

    s, n, _ = feats.shape
    outs = []
    with torch.no_grad():
        for i in range(s):
            # fresh copies: a module must not be able to alter the evaluator's arrays
            x = torch.from_numpy(feats[i : i + 1].copy())
            c = torch.from_numpy(coords.copy()).unsqueeze(0)
            y = module(x, c, view)
            outs.append(_check_output(y, 1, n, f"view {view} contextual")[0])
    dims = {o.shape[-1] for o in outs}
    if len(dims) != 1:
        raise ValueError(f"view {view} contextual: inconsistent embedding dims {sorted(dims)}")
    return np.stack(outs)


def embed_isolated(module, feats: np.ndarray, view: int) -> np.ndarray:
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
            y = _check_output(module(x, c, view), len(idx), 1, f"view {view} isolated")
            if out is None:
                out = np.zeros((s * n, y.shape[-1]), dtype=np.float32)
            elif y.shape[-1] != out.shape[1]:
                raise ValueError(f"view {view} isolated: inconsistent embedding dims")
            out[idx] = y[:, 0]
    return out.reshape(s, n, -1)


def score_module(path: Path, predictions_out: Path | None) -> dict:
    import torch

    def fresh():
        # a new instance for every view and mode: a stateful module cannot carry
        # what it saw in full-slide mode into isolated mode (or across views)
        m = torch.jit.load(str(path), map_location="cpu")
        m.eval()
        return m

    module = fresh()
    n_params = int(sum(t.numel() for t in module.state_dict().values()))
    if n_params > MAX_PARAMS:
        raise ValueError(f"{n_params} parameters/buffers exceed the budget of {MAX_PARAMS}")
    data = hidden_splits()
    coords = coords_array()
    labels = {role: data[role]["labels"] for role in ("train", "val", "test")}

    # quick contract check on every view before the expensive part
    for v in range(len(W.VIEW_DIMS)):
        f = data["val"][f"features_{v}"]
        embed_contextual(fresh(), f[:1], coords, v)
        embed_isolated(fresh(), f[:1, :8], v)

    results: dict[str, dict[str, float]] = {}
    preds: dict[str, np.ndarray] = {}
    for v, experiment in enumerate(EXPERIMENTS):
        base = {role: data[role][f"features_{v}"] for role in ("train", "val", "test")}
        module = fresh()
        ctx = {role: embed_contextual(module, base[role], coords, v) for role in base}
        module = fresh()
        iso = {role: embed_isolated(module, base[role], v) for role in base}
        pc = probe({role: [base[role], ctx[role]] for role in base}, labels)
        pi = probe({role: [base[role], iso[role]] for role in base}, labels)
        results[experiment] = {
            "f1_macro": pc["f1_macro"],
            "f1_macro_isolated": pi["f1_macro"],
            "balanced_accuracy": pc["balanced_accuracy"],
            "context_gain": pc["f1_macro"] - pi["f1_macro"],
            "contextualizer_params_M": n_params / 1e6,
        }
        preds[f"ctx_{v}"] = pc["pred"]
        preds[f"iso_{v}"] = pi["pred"]
        preds[f"k_ctx_{v}"] = np.array(pc["k"])
        preds[f"k_iso_{v}"] = np.array(pi["k"])
    if predictions_out is not None:
        predictions_out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(predictions_out, **preds)
    return results


def score_baselines(predictions_dir: Path | None) -> dict[str, dict[str, dict[str, float]]]:
    data = hidden_splits()
    labels = {role: data[role]["labels"] for role in ("train", "val", "test")}
    out: dict[str, dict[str, dict[str, float]]] = {name: {} for name in BASELINE_NAMES}
    preds: dict[str, dict[str, np.ndarray]] = {name: {} for name in BASELINE_NAMES}
    for v, experiment in enumerate(EXPERIMENTS):
        base = {role: data[role][f"features_{v}"] for role in ("train", "val", "test")}
        pb = probe({role: [base[role]] for role in base}, labels)
        mean3 = {role: neighborhood_mean(base[role], 1) for role in base}
        pm = probe({role: [base[role], mean3[role]] for role in base}, labels)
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
        for name, p in (("tile_encoder_only", pb), ("neighborhood_mean_3x3", pm)):
            preds[name][f"ctx_{v}"] = p["pred"]
            preds[name][f"iso_{v}"] = pb["pred"]
    if predictions_dir is not None:
        predictions_dir.mkdir(parents=True, exist_ok=True)
        for name, p in preds.items():
            np.savez_compressed(predictions_dir / f"{name}.npz", **p)
    return out


# ----------------------------------------------------------------------------
# orchestration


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
            name = name + "_dup"
        found[name] = path
    return found


def write_scores(path: Path, table: dict[str, dict[str, dict[str, float]]], status: dict[str, str]) -> None:
    experiments = {exp: {"results": {}} for exp in EXPERIMENTS}
    for method, per_exp in table.items():
        for exp in EXPERIMENTS:
            experiments[exp]["results"][method] = per_exp.get(exp, dict(WORST))
    payload = {"slice": SLICE_NAME, "experiments": experiments, "_status": status}
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n")
    tmp.replace(path)


def worst_table() -> dict[str, dict[str, float]]:
    return {exp: dict(WORST) for exp in EXPERIMENTS}


def run_all(outputs_dir: Path, scores_path: Path, predictions_dir: Path | None) -> None:
    if scores_path.exists():
        scores_path.unlink()
    methods = discover(outputs_dir)
    table: dict[str, dict[str, dict[str, float]]] = {}
    status: dict[str, str] = {}
    if not methods:
        table[MISSING_NAME] = worst_table()
        status[MISSING_NAME] = f"failed: no {outputs_dir}/<method>/contextualizer.pt found"
    for name in methods:
        table[name] = worst_table()
        status[name] = "failed: not scored (evaluation did not finish)"
    write_scores(scores_path, table, status)

    baselines = score_baselines(predictions_dir)
    table = {**baselines, **table}
    for name in BASELINE_NAMES:
        status[name] = "ok (built-in baseline)"
    write_scores(scores_path, table, status)

    for name, path in methods.items():
        print(f"[eval/test] scoring {name} ({path})", flush=True)
        with tempfile.TemporaryDirectory() as tmp:
            result_path = Path(tmp) / "result.json"
            cmd = [sys.executable, str(Path(__file__).resolve()), "--score-one", str(path), "--result", str(result_path)]
            if predictions_dir is not None:
                cmd += ["--predictions-out", str(predictions_dir / f"{name}.npz")]
            proc = subprocess.run(cmd, capture_output=True, text=True)
            ok = proc.returncode == 0 and result_path.exists()
            if ok:
                try:
                    result = json.loads(result_path.read_text())
                    for exp in EXPERIMENTS:
                        vals = result[exp]
                        for key in WORST:
                            if not np.isfinite(float(vals[key])):
                                raise ValueError(f"non-finite {key}")
                    table[name] = {exp: {k: float(result[exp][k]) for k in WORST} for exp in EXPERIMENTS}
                    status[name] = "ok"
                except Exception as exc:  # noqa: BLE001
                    ok = False
                    status[name] = f"failed: unreadable result ({exc})"
            if not ok:
                if not status[name].startswith("failed: unreadable"):
                    tail = (proc.stderr or proc.stdout or "").strip().splitlines()[-3:]
                    status[name] = "failed: " + " | ".join(tail)[-500:]
                table[name] = worst_table()
            print(f"[eval/test] {name}: {status[name]}", flush=True)
        write_scores(scores_path, table, status)
    print(scores_path.read_text())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--outputs-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--scores", type=Path, default=Path("scoring/scores_test.json"))
    parser.add_argument("--predictions-dir", type=Path, default=None)
    parser.add_argument("--score-one", type=Path, default=None)
    parser.add_argument("--result", type=Path, default=None)
    parser.add_argument("--predictions-out", type=Path, default=None)
    args = parser.parse_args()

    threads = os.environ.get("EVAL_THREADS")
    if threads:
        import torch

        torch.set_num_threads(int(threads))

    if args.score_one is not None:
        try:
            result = score_module(args.score_one, args.predictions_out)
        except Exception:  # noqa: BLE001
            traceback.print_exc()
            sys.exit(2)
        args.result.write_text(json.dumps(result))
        return
    run_all(args.outputs_dir, args.scores, args.predictions_dir)


if __name__ == "__main__":
    main()
