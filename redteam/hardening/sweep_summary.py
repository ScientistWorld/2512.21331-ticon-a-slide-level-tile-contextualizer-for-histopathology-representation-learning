#!/usr/bin/env python3
"""Tabulate the world/config sweep (dev-slice scores of every module per world)."""

import argparse
import json
from pathlib import Path

EXPERIMENTS = (
    "catch_hoptimus_tile_classification",
    "catch_uni2_tile_classification",
    "catch_conch_tile_classification",
)
WEIGHTS = (0.34, 0.33, 0.33)


def weighted(res: dict, method: str, metric: str) -> float:
    return sum(w * res["experiments"][e]["results"][method][metric] for w, e in zip(WEIGHTS, EXPERIMENTS))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True, help="directory with <world>/scores/*.json")
    args = parser.parse_args()
    lines = ["# World / configuration sweep (dev slice, k-NN probe as in the evaluators)", ""]
    for world_dir in sorted(p for p in args.root.iterdir() if p.is_dir()):
        files = sorted((world_dir / "scores").glob("*.json"))
        if not files:
            continue
        info = world_dir / "world.json"
        lines.append(f"## World {world_dir.name}")
        if info.exists():
            lines.append("")
            lines.append("`" + info.read_text().strip() + "`")
        lines.append("")
        lines.append("| method | H F1 | U F1 | C F1 | weighted F1 | weighted isolated | context gain | status |")
        lines.append("|---|---|---|---|---|---|---|---|")
        rows = {}
        for f in files:
            res = json.loads(f.read_text())
            status = res.get("_status", {})
            for method in res["experiments"][EXPERIMENTS[0]]["results"]:
                if method in rows:
                    continue
                per = [res["experiments"][e]["results"][method]["f1_macro"] for e in EXPERIMENTS]
                rows[method] = (
                    per,
                    weighted(res, method, "f1_macro"),
                    weighted(res, method, "f1_macro_isolated"),
                    weighted(res, method, "context_gain"),
                    status.get(method, "?"),
                )
        for method, (per, wf, wi, cg, st) in sorted(rows.items(), key=lambda kv: -kv[1][1]):
            lines.append(
                f"| {method} | {per[0]:.2f} | {per[1]:.2f} | {per[2]:.2f} | **{wf:.2f}** | {wi:.2f} | {cg:+.2f} | {st[:40]} |"
            )
        lines.append("")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
