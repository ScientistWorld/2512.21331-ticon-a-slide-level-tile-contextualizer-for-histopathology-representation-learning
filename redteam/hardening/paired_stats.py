#!/usr/bin/env python3
"""Paired comparisons on the hidden test slides.

Every method is scored on the same hidden slides, so differences are measured
with a paired bootstrap over slides (the same resampled slides for every
method and view). Reads the per-tile test predictions written by
``eval/test/evaluate.py --predictions-dir`` and regenerates the hidden labels
in memory.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("hidden_world", ROOT / "eval" / "test" / "world.py")
W = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(W)  # type: ignore[union-attr]

WEIGHTS = (0.34, 0.33, 0.33)
ISO_COEF = 0.25


def per_slide_counts(pred: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """[S, C, 3] true-positive / false-positive / false-negative counts."""
    s = labels.shape[0]
    pred = pred.reshape(s, -1)
    out = np.zeros((s, W.NUM_CLASSES, 3), dtype=np.float64)
    for c in range(W.NUM_CLASSES):
        out[:, c, 0] = np.sum((pred == c) & (labels == c), axis=1)
        out[:, c, 1] = np.sum((pred == c) & (labels != c), axis=1)
        out[:, c, 2] = np.sum((pred != c) & (labels == c), axis=1)
    return out


def f1_from_counts(counts: np.ndarray) -> np.ndarray:
    """counts [..., C, 3] -> macro-F1 [...] in percent."""
    tp, fp, fn = counts[..., 0], counts[..., 1], counts[..., 2]
    den = 2 * tp + fp + fn
    f1 = np.where(den > 0, 2 * tp / np.maximum(den, 1e-12), 0.0)
    return 100.0 * f1.mean(axis=-1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions-dir", type=Path, required=True)
    parser.add_argument("--reference", default="ticon")
    parser.add_argument("--seed-group", default="ticon,ticon_seed14,ticon_seed15")
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    world = W.make_world()
    labels = W.generate_split(world, "hidden_test", dict(W.HIDDEN_SPLITS)["hidden_test"])["labels"].astype(np.int64)
    n_slides = labels.shape[0]
    rng = np.random.default_rng(2024)
    resample = rng.multinomial(n_slides, np.full(n_slides, 1.0 / n_slides), size=args.bootstrap).astype(np.float64)

    methods = sorted(p.stem for p in args.predictions_dir.glob("*.npz"))
    table = {}
    boot = {}
    for m in methods:
        preds = np.load(args.predictions_dir / f"{m}.npz")
        point = {"ctx": 0.0, "iso": 0.0}
        bs = {"ctx": np.zeros(args.bootstrap), "iso": np.zeros(args.bootstrap)}
        per_view = {}
        for v, w in enumerate(WEIGHTS):
            for mode in ("ctx", "iso"):
                counts = per_slide_counts(preds[f"{mode}_{v}"], labels)
                f1 = float(f1_from_counts(counts.sum(axis=0)))
                per_view[f"{mode}_{v}"] = f1
                point[mode] += w * f1
                bs[mode] += w * f1_from_counts(np.einsum("bs,sct->bct", resample, counts))
        table[m] = {"weighted_f1": point["ctx"], "weighted_f1_isolated": point["iso"], "per_view": per_view}
        boot[m] = bs

    ref = args.reference
    for m, row in table.items():
        if ref not in boot:
            break
        for mode, key in (("ctx", "delta_f1"), ("iso", "delta_f1_isolated")):
            d = boot[m][mode] - boot[ref][mode]
            row[key] = row["weighted_f1" if mode == "ctx" else "weighted_f1_isolated"] - table[ref][
                "weighted_f1" if mode == "ctx" else "weighted_f1_isolated"
            ]
            row[key + "_ci95"] = [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]
            row[key + "_p_gt0"] = float(np.mean(d > 0))
        row["rank_proxy"] = row["delta_f1"] + ISO_COEF * row["delta_f1_isolated"]
    seeds = [s for s in args.seed_group.split(",") if s in table]
    summary = {
        "reference": ref,
        "n_test_slides": int(n_slides),
        "seed_group": seeds,
        "seed_weighted_f1": [table[s]["weighted_f1"] for s in seeds],
        "seed_sd_weighted_f1": float(np.std([table[s]["weighted_f1"] for s in seeds], ddof=1)) if len(seeds) > 1 else None,
        "methods": table,
    }
    args.out.write_text(json.dumps(summary, indent=2) + "\n")
    lines = [
        f"Paired hidden-test comparison vs `{ref}` ({n_slides} test slides, {args.bootstrap} paired slide bootstraps)",
        "",
        "| method | weighted F1 | Δ F1 vs ref [95% CI] | P(Δ>0) | weighted F1 isolated | Δ iso | rank proxy (ΔF1 + 0.25 Δiso) |",
        "|---|---|---|---|---|---|---|",
    ]
    for m, row in sorted(table.items(), key=lambda kv: -kv[1]["weighted_f1"]):
        if "delta_f1" not in row:
            continue
        lo, hi = row["delta_f1_ci95"]
        lines.append(
            f"| {m} | {row['weighted_f1']:.2f} | {row['delta_f1']:+.2f} [{lo:+.2f}, {hi:+.2f}] | {row['delta_f1_p_gt0']:.2f} | "
            f"{row['weighted_f1_isolated']:.2f} | {row['delta_f1_isolated']:+.2f} | {row['rank_proxy']:+.2f} |"
        )
    if summary["seed_sd_weighted_f1"] is not None:
        lines += ["", f"Reference seed spread (weighted F1): {', '.join(f'{x:.2f}' for x in summary['seed_weighted_f1'])}; SD {summary['seed_sd_weighted_f1']:.2f}"]
    args.out.with_suffix(".md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
