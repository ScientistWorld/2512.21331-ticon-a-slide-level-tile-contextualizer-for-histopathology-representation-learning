#!/usr/bin/env python3
"""Evaluate exported tile embeddings without importing the method package."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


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


def class_recall_stats(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> dict[str, float]:
    recalls = []
    for cls in range(num_classes):
        mask = y_true == cls
        recalls.append(0.0 if not np.any(mask) else float(np.mean(y_pred[mask] == cls)))
    return {
        "balanced_accuracy": 100.0 * float(np.mean(recalls)),
        "worst_class_recall": 100.0 * float(np.min(recalls)),
    }


def knn_predict(train_x: np.ndarray, train_y: np.ndarray, test_x: np.ndarray, k: int) -> np.ndarray:
    train_x = l2_normalize(train_x)
    test_x = l2_normalize(test_x)
    preds = []
    for start in range(0, test_x.shape[0], 1024):
        sims = test_x[start : start + 1024] @ train_x.T
        idx = np.argpartition(-sims, kth=min(k - 1, sims.shape[1] - 1), axis=1)[:, :k]
        neigh = train_y[idx]
        # Deterministic majority vote with smallest class id as tie break.
        votes = np.apply_along_axis(lambda row: np.bincount(row, minlength=int(train_y.max()) + 1), 1, neigh)
        preds.append(votes.argmax(axis=1))
    return np.concatenate(preds)


def flatten_split(arr: np.ndarray, labels: np.ndarray, split: np.ndarray, name: str) -> tuple[np.ndarray, np.ndarray]:
    mask = split == name
    return arr[mask].reshape(-1, arr.shape[-1]), labels[mask].reshape(-1)


def score_feature_set(
    labels: np.ndarray,
    split: np.ndarray,
    arrays: tuple[np.ndarray, ...],
) -> dict[str, float]:
    x = np.concatenate(arrays, axis=-1)
    train_x, train_y = flatten_split(x, labels, split, "train")
    val_x, val_y = flatten_split(x, labels, split, "val")
    test_x, test_y = flatten_split(x, labels, split, "test")
    num_classes = int(labels.max()) + 1
    best_k, best_val = 1, -1.0
    for k in (1, 3, 5, 9):
        pred = knn_predict(train_x, train_y, val_x, k)
        score = macro_f1(val_y, pred, num_classes)
        if score > best_val:
            best_k, best_val = k, score
    test_pred = knn_predict(train_x, train_y, test_x, best_k)
    metrics = {
        "f1_macro": 100.0 * macro_f1(test_y, test_pred, num_classes),
        "selected_k": float(best_k),
        "val_f1_macro": 100.0 * best_val,
    }
    metrics.update(class_recall_stats(test_y, test_pred, num_classes))
    return metrics


EXPERIMENT_BY_ENCODER = {
    0: "catch_hoptimus_tile_classification",
    1: "catch_uni2_tile_classification",
    2: "catch_conch_tile_classification",
}


def available_encoder_ids(benchmark: np.lib.npyio.NpzFile) -> list[int]:
    ids = []
    for i in range(len(benchmark["encoder_dims"])):
        if f"features_{i}" in benchmark:
            ids.append(i)
    return ids


def _artifact_array(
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


def score_encoder(
    benchmark: np.lib.npyio.NpzFile,
    artifact: np.lib.npyio.NpzFile,
    encoder_id: int,
    contextual_name: str,
    isolated_name: str,
    include_baseline: bool,
) -> dict[str, dict[str, float]]:
    results = {}
    labels = benchmark["labels"]
    split = benchmark["split"]
    expected_shape = labels.shape
    baseline = benchmark[f"features_{encoder_id}"]
    if include_baseline:
        baseline_score = score_feature_set(labels, split, (baseline,))
        results["tile_encoder_only"] = {
            "f1_macro": baseline_score["f1_macro"],
            "balanced_accuracy": baseline_score["balanced_accuracy"],
            "worst_class_recall": baseline_score["worst_class_recall"],
            "contextualizer_params_M": 0.0,
        }
    if isolated_name != "__skip__" and f"isolated_{encoder_id}" in artifact:
        isolated = _artifact_array(artifact, f"isolated_{encoder_id}", expected_shape)
        iso = score_feature_set(labels, split, (baseline, isolated))
        results[isolated_name] = {
            "f1_macro": iso["f1_macro"],
            "balanced_accuracy": iso["balanced_accuracy"],
            "worst_class_recall": iso["worst_class_recall"],
            "contextualizer_params_M": float(artifact["param_count_M"]),
        }
    if f"contextual_{encoder_id}" in artifact:
        contextual = _artifact_array(artifact, f"contextual_{encoder_id}", expected_shape)
        ctx = score_feature_set(labels, split, (baseline, contextual))
        results[contextual_name] = {
            "f1_macro": ctx["f1_macro"],
            "balanced_accuracy": ctx["balanced_accuracy"],
            "worst_class_recall": ctx["worst_class_recall"],
            "contextualizer_params_M": float(artifact["param_count_M"]),
        }
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path("outputs/ticon_embeddings.npz"))
    parser.add_argument("--data", type=Path, default=Path("data/synthetic_ticon.npz"))
    parser.add_argument("--scores", type=Path, default=Path("scoring/scores.json"))
    parser.add_argument("--encoder-id", default="all", help="Encoder id to score, or 'all'.")
    parser.add_argument("--contextual-name", default="ticon_contextual")
    parser.add_argument("--isolated-name", default="ticon_isolated")
    parser.add_argument("--no-baseline", action="store_true")
    parser.add_argument("--merge", action="store_true", help="Merge results into an existing scores.json.")
    args = parser.parse_args()

    benchmark = np.load(args.data)
    artifact = np.load(args.input)
    if args.encoder_id == "all":
        encoder_ids = available_encoder_ids(benchmark)
    else:
        encoder_ids = [int(args.encoder_id)]

    if args.merge and args.scores.exists():
        scores = json.loads(args.scores.read_text())
        experiments = scores.setdefault("experiments", {})
    else:
        experiments = {}
    for encoder_id in encoder_ids:
        if f"features_{encoder_id}" not in benchmark:
            raise KeyError(f"Missing features_{encoder_id} in fixed benchmark data {args.data}")
        experiment = EXPERIMENT_BY_ENCODER.get(encoder_id, f"catch_encoder_{encoder_id}_tile_classification")
        experiment_scores = experiments.setdefault(experiment, {"results": {}})
        experiment_scores.setdefault("results", {}).update(
            score_encoder(
                benchmark,
                artifact,
                encoder_id,
                args.contextual_name,
                args.isolated_name,
                include_baseline=not args.no_baseline,
            )
        )

    scores = {"experiments": experiments}
    args.scores.parent.mkdir(parents=True, exist_ok=True)
    args.scores.write_text(json.dumps(scores, indent=2) + "\n")
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
