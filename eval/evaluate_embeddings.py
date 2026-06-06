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


def score_feature_set(data: np.lib.npyio.NpzFile, keys: tuple[str, ...]) -> dict[str, float]:
    labels = data["labels"]
    split = data["split"]
    x = np.concatenate([data[key] for key in keys], axis=-1)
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
    return {
        "f1_macro": 100.0 * macro_f1(test_y, test_pred, num_classes),
        "selected_k": float(best_k),
        "val_f1_macro": 100.0 * best_val,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path("outputs/ticon_embeddings.npz"))
    parser.add_argument("--scores", type=Path, default=Path("scoring/scores.json"))
    parser.add_argument("--encoder-id", type=int, default=0)
    args = parser.parse_args()

    data = np.load(args.input)
    encoder_id = args.encoder_id
    results = {}
    baseline_key = f"baseline_{encoder_id}"
    baseline = score_feature_set(data, (baseline_key,))
    results["tile_encoder_only"] = {
        "f1_macro": baseline["f1_macro"],
        "contextualizer_params_M": 0.0,
    }
    if f"isolated_{encoder_id}" in data:
        iso = score_feature_set(data, (baseline_key, f"isolated_{encoder_id}"))
        results["ticon_isolated"] = {
            "f1_macro": iso["f1_macro"],
            "contextualizer_params_M": float(data["param_count_M"]),
        }
    if f"contextual_{encoder_id}" in data:
        ctx = score_feature_set(data, (baseline_key, f"contextual_{encoder_id}"))
        results["ticon_contextual"] = {
            "f1_macro": ctx["f1_macro"],
            "contextualizer_params_M": float(data["param_count_M"]),
        }

    scores = {"experiments": {"catch_tile_classification": {"results": results}}}
    args.scores.parent.mkdir(parents=True, exist_ok=True)
    args.scores.write_text(json.dumps(scores, indent=2) + "\n")
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
