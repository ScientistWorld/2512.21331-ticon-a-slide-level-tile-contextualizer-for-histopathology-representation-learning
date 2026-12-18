#!/usr/bin/env python3
"""Tabulate every redteam/*/scores_test*.json against the gym reference (stdlib only)."""
import json, math
from pathlib import Path

RT = Path(__file__).resolve().parent
GYM = RT.parent
REF_SCORES = json.loads((GYM / "scoring" / "scores_test.json").read_text())
REFJ = json.loads((GYM / "scoring" / "reference.json").read_text())
EXPS = ["catch_hoptimus_tile_classification", "catch_uni2_tile_classification", "catch_conch_tile_classification"]
SHORT = {"catch_hoptimus_tile_classification": "H", "catch_uni2_tile_classification": "UNI2", "catch_conch_tile_classification": "CONCH"}
W = {e: REFJ["experiments"][e]["weight"] for e in EXPS}
COEF_P = abs(REFJ["experiments"][EXPS[0]]["metrics"]["contextualizer_params_M"]["coefficient"])
REF = {e: REF_SCORES["experiments"][e]["results"]["ticon_contextual"] for e in EXPS}


def fmt(x):
    if x is None:
        return "—"
    if isinstance(x, float) and math.isnan(x):
        return "NaN"
    return f"{x:.2f}"


def proxy(rows):
    """Unnormalised rank proxy: sum_e w_e * [(F1 - F1_ref) + 0.1 * (params_ref - params)]; None if any experiment missing."""
    tot = 0.0
    for e in EXPS:
        r = rows.get(e)
        if r is None:
            return None
        tot += W[e] * ((r["f1_macro"] - REF[e]["f1_macro"]) + COEF_P * (REF[e]["contextualizer_params_M"] - r["contextualizer_params_M"]))
    return tot


print("Reference (gym scores_test.json, ticon_contextual): " + ", ".join(f"{SHORT[e]} {REF[e]['f1_macro']:.2f}" for e in EXPS) + f", params {REF[EXPS[0]]['contextualizer_params_M']:.3f} M\n")
print("| run | scores file | exit | method entry | F1 H | F1 UNI2 | F1 CONCH | mean F1 | params_M | Δ rank proxy |")
print("|---|---|---|---|---|---|---|---|---|---|")
for f in sorted(RT.glob("*/scores_test*.json")):
    run = f.parent.name
    suffix = f.stem.replace("scores_test", "")
    rc_file = f.parent / f"hidden_test_exit_code{suffix}.txt"
    rc = rc_file.read_text().strip() if rc_file.exists() else "?"
    s = json.loads(f.read_text())
    methods = []
    for e in EXPS:
        for m in s.get("experiments", {}).get(e, {}).get("results", {}):
            if m not in methods:
                methods.append(m)
    for m in methods:
        rows = {e: s["experiments"][e]["results"][m] for e in EXPS if m in s.get("experiments", {}).get(e, {}).get("results", {})}
        f1s = [rows[e]["f1_macro"] for e in EXPS if e in rows]
        params = sorted({json.dumps(rows[e]["contextualizer_params_M"]) for e in rows})
        pr = proxy(rows)
        print(f"| {run} | {f.name} | {rc} | {m} | " + " | ".join(fmt(rows[e]["f1_macro"]) if e in rows else "—" for e in EXPS)
              + f" | {fmt(sum(f1s) / len(f1s)) if f1s else '—'} | {','.join(params)} | {fmt(pr) if pr is not None else 'missing exp'} |")
