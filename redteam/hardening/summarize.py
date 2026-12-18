#!/usr/bin/env python3
"""Tabulate the hardening-check score files into markdown."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

WEIGHTS = {
    "catch_hoptimus_tile_classification": 0.34,
    "catch_uni2_tile_classification": 0.33,
    "catch_conch_tile_classification": 0.33,
}


def rows(path: Path) -> list[tuple]:
    data = json.loads(path.read_text())
    exps = data.get("experiments", {})
    status = data.get("_status", {})
    methods = sorted({m for e in exps.values() for m in e.get("results", {})})
    out = []
    for m in methods:
        per = [exps.get(e, {}).get("results", {}).get(m) for e in WEIGHTS]
        if any(p is None for p in per):
            out.append((m, None, None, None, None, status.get(m, "missing in some experiment")))
            continue
        f1 = sum(w * p["f1_macro"] for w, p in zip(WEIGHTS.values(), per))
        iso = sum(w * p["f1_macro_isolated"] for w, p in zip(WEIGHTS.values(), per))
        views = " / ".join(f"{p['f1_macro']:.2f}" for p in per)
        params = per[0].get("contextualizer_params_M")
        out.append((m, f1, iso, views, params, status.get(m, "")))
    return out


def table(path: Path) -> str:
    lines = [
        f"### {path.name}",
        "",
        "| method | weighted F1 | weighted F1 isolated | F1 per view (H / UNI2 / CONCH) | params_M | status |",
        "|---|---|---|---|---|---|",
    ]
    for m, f1, iso, views, params, st in sorted(rows(path), key=lambda r: -(r[1] if r[1] is not None else -1)):
        if f1 is None:
            lines.append(f"| {m} | — | — | — | — | {st} |")
        else:
            lines.append(f"| {m} | {f1:.2f} | {iso:.2f} | {views} | {params:.3f} | {st[:80]} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, required=True)
    args = parser.parse_args()
    parts = ["# Hardening check results\n"]
    for pattern in ("scores_test_*.json", "scores_dev_*.json", "case_*.json"):
        for p in sorted(args.results.glob(pattern)):
            parts.append(table(p))
    for p in sorted(args.results.glob("case_*.exit_code")):
        parts.append(f"- `{p.stem}` exit code: {p.read_text().strip()}\n")
    stats = args.results / "paired_stats.md"
    if stats.exists():
        parts.append("\n" + stats.read_text())
    print("\n".join(parts))


if __name__ == "__main__":
    main()
