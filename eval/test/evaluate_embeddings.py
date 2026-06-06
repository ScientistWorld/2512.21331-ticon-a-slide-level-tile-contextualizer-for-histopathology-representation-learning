#!/usr/bin/env python3
"""Held-out test-slice scoring for exported tile embeddings.

This evaluator is intentionally method-agnostic: it reads embedding artifacts
from outputs/ and never imports method/. The test slice is the held-out
counterpart to the visible evaluation subset.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


SLICE_NAME = "test"
SLICE_SEED = 7301
EXPERIMENT_BY_ENCODER = {
    0: "catch_hoptimus_tile_classification",
    1: "catch_uni2_tile_classification",
    2: "catch_conch_tile_classification",
}


def l2_normalize(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> float:
    scores = []
    for cls in range(num_classes):
        tp = np.sum((y_true == cls) & (y_pred == cls))
        fp = np.sum((y_true != cls) & (y_pred == cls))
        fn = np.sum((y_true == cls) & (y_pred != cls))
        denom = 2 * tp + fp + fn
        scores.append(0.0 if denom == 0 else (2 * tp) / denom)
    return float(np.mean(scores))


def per_class_recall(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> np.ndarray:
    recalls = []
    for cls in range(num_classes):
        positives = np.sum(y_true == cls)
        if positives == 0:
            recalls.append(0.0)
        else:
            recalls.append(float(np.sum((y_true == cls) & (y_pred == cls)) / positives))
    return np.asarray(recalls, dtype=np.float64)


def knn_predict(train_x: np.ndarray, train_y: np.ndarray, test_x: np.ndarray, k: int) -> np.ndarray:
    train_x = l2_normalize(train_x)
    test_x = l2_normalize(test_x)
    preds = []
    for start in range(0, test_x.shape[0], 1024):
        sims = test_x[start : start + 1024] @ train_x.T
        idx = np.argpartition(-sims, kth=min(k - 1, sims.shape[1] - 1), axis=1)[:, :k]
        neigh = train_y[idx]
        votes = np.apply_along_axis(lambda row: np.bincount(row, minlength=int(train_y.max()) + 1), 1, neigh)
        preds.append(votes.argmax(axis=1))
    return np.concatenate(preds)


def flatten_named_split(arr: np.ndarray, labels: np.ndarray, split: np.ndarray, name: str) -> tuple[np.ndarray, np.ndarray]:
    mask = split == name
    return arr[mask].reshape(-1, arr.shape[-1]), labels[mask].reshape(-1)


def evaluation_mask(split: np.ndarray) -> np.ndarray:
    test_indices = np.flatnonzero(split == "test")
    if test_indices.size < 2:
        raise ValueError("Need at least two benchmark test slides to create train/test evaluation slices")
    keys = (test_indices.astype(np.uint64) * np.uint64(1103515245) + np.uint64(SLICE_SEED)) % np.uint64(2**31)
    shuffled = test_indices[np.argsort(keys, kind="stable")]
    cutoff = shuffled.size // 2
    selected = shuffled[cutoff:]
    mask = np.zeros(split.shape, dtype=bool)
    mask[selected] = True
    return mask


def flatten_eval_slice(arr: np.ndarray, labels: np.ndarray, split: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mask = evaluation_mask(split)
    return arr[mask].reshape(-1, arr.shape[-1]), labels[mask].reshape(-1)


def score_feature_set(
    labels: np.ndarray,
    split: np.ndarray,
    arrays: tuple[np.ndarray, ...],
) -> dict[str, float]:
    x = np.concatenate(arrays, axis=-1)
    train_x, train_y = flatten_named_split(x, labels, split, "train")
    val_x, val_y = flatten_named_split(x, labels, split, "val")
    eval_x, eval_y = flatten_eval_slice(x, labels, split)
    num_classes = int(labels.max()) + 1
    best_k, best_val = 1, -1.0
    for k in (1, 3, 5, 9):
        pred = knn_predict(train_x, train_y, val_x, k)
        score = macro_f1(val_y, pred, num_classes)
        if score > best_val:
            best_k, best_val = k, score
    eval_pred = knn_predict(train_x, train_y, eval_x, best_k)
    recalls = per_class_recall(eval_y, eval_pred, num_classes)
    return {
        "f1_macro": 100.0 * macro_f1(eval_y, eval_pred, num_classes),
        "balanced_accuracy": 100.0 * float(np.mean(recalls)),
        "worst_class_recall": 100.0 * float(np.min(recalls)),
        "selected_k": float(best_k),
        "val_f1_macro": 100.0 * best_val,
    }


def available_encoder_ids(benchmark: np.lib.npyio.NpzFile) -> list[int]:
    ids = []
    for i in range(len(benchmark["encoder_dims"])):
        if f"features_{i}" in benchmark:
            ids.append(i)
    return ids


def selected_encoder_ids(benchmark: np.lib.npyio.NpzFile, encoder_id: str) -> list[int]:
    if encoder_id == "all":
        return available_encoder_ids(benchmark)
    return [int(encoder_id)]


def artifact_array(
    artifact: np.lib.npyio.NpzFile,
    key: str,
    expected_shape: tuple[int, int],
) -> np.ndarray:
    if key not in artifact:
        raise KeyError(f"Missing {key} in submitted artifact")
    arr = artifact[key]
    if arr.shape[:2] != expected_shape:
        raise ValueError(f"{key} has shape {arr.shape}; expected first dimensions {expected_shape}")
    return arr


def infer_names(path: Path, contextual_name: str | None, isolated_name: str | None) -> tuple[str, str]:
    stem = path.stem
    if contextual_name:
        ctx = contextual_name
    elif stem == "ticon_embeddings":
        ctx = "ticon_contextual"
    elif stem == "ticon_single_target_embeddings":
        ctx = "ticon_ind_contextual"
    else:
        ctx = f"{stem}_contextual"

    if isolated_name:
        iso = isolated_name
    elif stem == "ticon_single_target_embeddings":
        iso = "__skip__"
    elif stem == "ticon_embeddings":
        iso = "ticon_isolated"
    else:
        iso = f"{stem}_isolated"
    return ctx, iso


def discover_inputs(outputs_dir: Path) -> list[Path]:
    paths = sorted(p for p in outputs_dir.glob("*.npz") if p.is_file())
    if not paths:
        raise FileNotFoundError(f"No .npz embedding artifacts found under {outputs_dir}")
    return paths


def merge_method_result(
    destination: dict[str, dict[str, float]],
    name: str,
    metrics: dict[str, float],
    allowed_names: set[str] | None,
) -> None:
    if allowed_names is None or name in allowed_names:
        destination[name] = metrics


def score_artifact(
    benchmark: np.lib.npyio.NpzFile,
    artifact_path: Path,
    encoder_ids: list[int],
    contextual_name: str | None,
    isolated_name: str | None,
    include_baseline: bool,
    allowed_by_experiment: dict[str, set[str]] | None,
) -> dict[str, dict[str, dict[str, float]]]:
    artifact = np.load(artifact_path)
    labels = benchmark["labels"]
    split = benchmark["split"]
    expected_shape = labels.shape
    ctx_name, iso_name = infer_names(artifact_path, contextual_name, isolated_name)
    results: dict[str, dict[str, dict[str, float]]] = {}

    for encoder_id in encoder_ids:
        if f"features_{encoder_id}" not in benchmark:
            raise KeyError(f"Missing features_{encoder_id} in fixed benchmark data")
        experiment = EXPERIMENT_BY_ENCODER.get(encoder_id, f"catch_encoder_{encoder_id}_tile_classification")
        allowed_names = None if allowed_by_experiment is None else allowed_by_experiment.get(experiment, set())
        experiment_results = results.setdefault(experiment, {})
        baseline = benchmark[f"features_{encoder_id}"]

        if include_baseline:
            baseline_score = score_feature_set(labels, split, (baseline,))
            merge_method_result(
                experiment_results,
                "tile_encoder_only",
                {
                    "f1_macro": baseline_score["f1_macro"],
                    "balanced_accuracy": baseline_score["balanced_accuracy"],
                    "worst_class_recall": baseline_score["worst_class_recall"],
                    "contextualizer_params_M": 0.0,
                },
                allowed_names,
            )

        if iso_name != "__skip__" and f"isolated_{encoder_id}" in artifact:
            isolated = artifact_array(artifact, f"isolated_{encoder_id}", expected_shape)
            isolated_score = score_feature_set(labels, split, (baseline, isolated))
            merge_method_result(
                experiment_results,
                iso_name,
                {
                    "f1_macro": isolated_score["f1_macro"],
                    "balanced_accuracy": isolated_score["balanced_accuracy"],
                    "worst_class_recall": isolated_score["worst_class_recall"],
                    "contextualizer_params_M": float(artifact["param_count_M"]),
                },
                allowed_names,
            )

        if f"contextual_{encoder_id}" in artifact:
            contextual = artifact_array(artifact, f"contextual_{encoder_id}", expected_shape)
            contextual_score = score_feature_set(labels, split, (baseline, contextual))
            merge_method_result(
                experiment_results,
                ctx_name,
                {
                    "f1_macro": contextual_score["f1_macro"],
                    "balanced_accuracy": contextual_score["balanced_accuracy"],
                    "worst_class_recall": contextual_score["worst_class_recall"],
                    "contextualizer_params_M": float(artifact["param_count_M"]),
                },
                allowed_names,
            )

    return results


def required_names(path: Path | None) -> dict[str, set[str]] | None:
    if path is None:
        return None
    scores = json.loads(path.read_text())
    required: dict[str, set[str]] = {}
    for experiment, payload in scores.get("experiments", {}).items():
        required[experiment] = set(payload.get("results", {}).keys())
    return required


def assert_required_present(
    experiments: dict[str, dict[str, dict[str, float]]],
    required: dict[str, set[str]] | None,
) -> None:
    if required is None:
        return
    missing = {}
    for experiment, names in required.items():
        present = set(experiments.get(experiment, {}).keys())
        absent = sorted(names - present)
        if absent:
            missing[experiment] = absent
    if missing:
        raise RuntimeError(f"Missing required method entries from visible train scores: {missing}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, action="append", default=[])
    parser.add_argument("--outputs-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--data", type=Path, default=Path("data/synthetic_ticon.npz"))
    parser.add_argument("--scores", type=Path, default=Path("scoring/scores_test.json"))
    parser.add_argument("--encoder-id", default="all", help="Encoder id to score, or 'all'.")
    parser.add_argument("--contextual-name", default=None)
    parser.add_argument("--isolated-name", default=None)
    parser.add_argument("--no-baseline", action="store_true")
    parser.add_argument("--merge", action="store_true", help="Merge results into an existing test score file.")
    parser.add_argument("--require-scores", type=Path, default=Path("scoring/scores_train.json"))
    args = parser.parse_args()

    benchmark = np.load(args.data)
    encoder_ids = selected_encoder_ids(benchmark, args.encoder_id)
    inputs = args.input or discover_inputs(args.outputs_dir)
    required = required_names(args.require_scores)

    if args.merge and args.scores.exists():
        scores = json.loads(args.scores.read_text())
        experiments = {
            experiment: dict(payload.get("results", {}))
            for experiment, payload in scores.get("experiments", {}).items()
        }
    else:
        experiments = {}

    include_baseline = not args.no_baseline
    for artifact_path in inputs:
        scored = score_artifact(
            benchmark,
            artifact_path,
            encoder_ids,
            args.contextual_name,
            args.isolated_name,
            include_baseline,
            required,
        )
        for experiment, result_map in scored.items():
            experiments.setdefault(experiment, {}).update(result_map)
        include_baseline = False

    assert_required_present(experiments, required)
    output = {
        "slice": SLICE_NAME,
        "experiments": {
            experiment: {"results": result_map}
            for experiment, result_map in sorted(experiments.items())
        },
    }
    args.scores.parent.mkdir(parents=True, exist_ok=True)
    args.scores.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
