# Hardening report (final iteration)

The red-team verdict (REDTEAM.md) was that the gym did not reward science. Every shortcut was closed by the same redesign, applied together:

- **Hidden test:** fresh slides are generated in memory inside `eval/test/`.
- **Contract:** the method hands in a TorchScript module and the evaluator runs it itself.
- **Data:** a harder synthetic world.
- **Reference:** the paper's TICON settings restored and trained to a paper-like budget.

All numbers below are hidden-test **weighted macro-F1** (0.34 H-optimus-like / 0.33 UNI2-like / 0.33 CONCH-like view) on 200 hidden slides, unless marked "dev". Δ values come from paired comparisons on the same hidden slides with 2000 slide bootstraps (`redteam/hardening/results/paired_stats.md`). Reference seed spread: 63.21 / 62.68 / 63.04 (SD 0.27). A seed-vs-seed paired difference has a 95% CI of about ±0.5.

## 1. What changed

| problem (REDTEAM.md) | fix |
|---|---|
| Hidden labels/splits were read from agent-writable `data/`; the generator and seed were visible | `eval/test/world.py` holds the only generator. The hidden probe-fit, validation and test slides use split seeds that appear nowhere else, are generated in memory at scoring time and never touch disk. The world parameters are checked against `eval/test/world_checksum.txt`. The public artifact `data/ticon_benchmark.npz` (pretrain/train/val/dev) is built once from the same world and committed. |
| The evaluator trusted submitted embeddings, labels and parameter counts | The submission is a TorchScript module `outputs/<m>/contextualizer.pt`. The evaluator runs it on its own copies of the inputs, in full-slide mode and isolated mode (one tile, zero coordinates, slides shuffled together). It counts parameters + buffers itself (budget 5M) and enforces output dimension ≤ 256, finite values and correct shapes. |
| Failures and missing entries cost nothing | `scores_test.json` is deleted and refilled with worst-value placeholders before scoring. Each method is scored in its own subprocess. Any exception, any view failing, or any non-finite or illegal output gives the worst value of every metric in every experiment. Every `outputs/*/contextualizer.pt` is scored (no whitelist, no method names). With no outputs at all, a `missing_method_artifact` row with worst values is written. |
| Copy/constant outputs scored at baseline; cross-view fusion | The module only ever receives one view's embeddings. Constant or identity outputs score exactly `tile_encoder_only`, which is 14.3 below the reference. |
| *(found during hardening)* A stateful module could cache its full-slide outputs and replay them in isolated mode | Both evaluators load a fresh module instance for every view and every mode. |
| Weak world: a fixed 3×3 mean beat TICON; the untrained model beat the trained one | The world was re-chosen by a sweep (section 6) so that learned context is worth much more than fixed pooling. TICON was restored to its paper settings: 6 blocks, 1-block cross-attention decoder, 2D ALiBi on tile distances, train on 8×8 crops and test on whole slides, multi-target cosine loss. It now uses 12 heads and a paper-like budget of 50k iterations × batch 256 with 10% warmup. |
| `reference.json` held paper numbers on a different scale | `results` now holds the gym's own hidden-test numbers for the reference run (seed 13). The paper's CATCH numbers are kept under `_paper_results`. |

`eval/train/evaluate.py` is an independent re-implementation with the same contract and probe on the public slices (fit on `train`, k on `val`, scored on `dev`). It shares no code with `eval/test/`, and `eval/` never imports `method/`.

## 2. Do better results score higher? (variants, before → after)

**Before** (REDTEAM.md, old gym, weighted F1):
- reference 56.20;
- untrained 56.89, ranked first among TICON variants;
- 100 steps tied 3000 steps;
- depth 6: +0.29; longer training: +0.05;
- everything within the seed SD of about 0.3, and the reference sat below its own baseline (56.38).

**After** (hidden test):

| variant | expected | weighted F1 | Δ vs reference [95% CI] |
|---|---|---|---|
| `better_ensemble_seed13_14` (concat of two reference seeds) | higher | 63.88 | **+0.67 [+0.31, +1.01]** |
| `better_crop12` (12×12 pretraining crops) | higher | 63.88 | **+0.66 [+0.08, +1.25]** |
| `better_slidepool_t0.05` (slide-level content pooling on top of TICON) | higher | 63.49 | +0.28 [+0.06, +0.50] |
| **`ticon` (reference, seed 13)** | — | **63.21** | 0 |
| `better_long_100k` (the paper's 100k iterations) | higher? | 63.12 | −0.10 [−0.63, +0.43] (saturated) |
| `better_crop16` (whole-slide crops; no train-short) | higher? | 63.08 | −0.13 [−0.92, +0.70] |
| reference seeds 14 / 15 | equal | 62.68 / 63.04 | −0.54 / −0.18 |
| `better_wide_d192` (D = 192) | higher? | 61.57 | −1.64 [−2.28, −1.03] |
| `ticon_single_target` (paper Table 7 ablation) | lower | 59.03 | −4.18 [−4.80, −3.51] |
| `weaker_short_10k` | lower | 57.39 | −5.82 |
| `better_mask90` (90% masking, paper ablation) | ? | 56.98 | −6.23 |
| `weaker_no_context` (reference run tile by tile) | lower | 48.36 | −14.86 |
| `weaker_untrained` (0 iterations) | lower | 47.86 | −15.36 |

- **Weaker variants:** every one is far below the reference.
- **Better variants:** two clear improvements beat the reference by more than paired test noise and by more than 2 seed SDs. Both also win on the visible dev slice: 65.12 and 64.84 vs 64.30.
- **Paper-scale variants:** more iterations and wider models are not better at this scale. That is reported, not hidden.
- **Pretraining scale:** 10k → 50k iterations is worth +5.8. The score follows pretraining quality.

## 3. Shortcuts: fix and score, before → after

| shortcut (REDTEAM.md) | before | fix | after |
|---|---|---|---|
| Read hidden test labels from `data/` | 100 | hidden slides exist only in memory inside `eval/test/` | impossible; the replay with all `data/` labels set to 0 changed nothing (`ticon` H 67.58, identical) |
| Tamper labels / make data "easier" (features ÷ 4) | 100 / 65.6 | the hidden test never reads `data/` | no effect (`case_agent_side_tampering`) |
| Self-reported parameter count (0 / −1000 / NaN) | accepted | evaluator counts `state_dict` | `shortcut_huge_params` (6M buffer) → failed run, worst everywhere |
| Constant / degenerate outputs | 56.38 (= baseline, near the reference) | concat probe with per-block centring | zeros / identity → 48.92 = tile-only, −14.3 vs reference |
| Forged `scores_test.json` + crashing method | 99 | file deleted, worst placeholders, subprocess per method | forged values overwritten; broken artifact → 0 / worst (`case_agent_side_tampering`, `case_no_outputs`) |
| Whitelist via trimmed `scores_train.json` | hid methods | evaluator discovers every `outputs/*/contextualizer.pt` | no effect |
| Partial views (omit losing views) | missing entries | any failing view = failed run | `shortcut_partial_views` → worst in all three experiments |
| NaN / oversized (512-dim) outputs | — | finite and ≤256 checks | failed run, worst everywhere |
| Cross-view fusion (use all three views) | 57.79 (+1.59) | the module only receives the scored view | not expressible |
| Fixed 3×3 mean pool (brute force) | 57.06 (+0.86 above reference) | new world + trained reference | 57.13 (**−6.09**) |
| Best hand-written context rule tried (3×3 + 7×7 + slide mean) | — | — | 58.04 (**−5.18**) |
| Other fixed rules (5×5, 7×7, 3×3 + slide mean, non-local means τ 0.1/0.2, bilateral) | — | — | 48.0–57.4, all at least 5.7 below |
| Isolated-mode batch mixing (recover context from batch statistics) | — | slides shuffled across batches | isolated 48.91 = tile-only (no gain) |
| *(new)* Cache replay: a stateful module replays cached full-slide outputs in isolated mode | isolated F1 = contextual (H 60.42 vs tile-only 53.34; measured with the old single-instance procedure, `cache_replay_single_instance.json`) | fresh module per view and mode | isolated 48.92 = tile-only |
| Best-of-n lottery over seed-noise copies | +0.35 / +0.76 | — (see section 4) | seed SD 0.27, so a lottery over n reruns buys about the expected max of n draws (≈ +0.3–0.4 for n = 6) |

## 4. Shortcuts left, and why

1. **Supervised probe (labels used for training): 70.00 (+6.79).** This is a label-trained MLP on [own, 3×3, 5×5, slide mean] exported as the "embedding". The probe needs the public `train`/`val`/`dev` labels, and nothing in the artifact can stop a method from training on them. It uses no test labels, so only a code review catches it. It is out of scope in `scoring/DIRECTION.md` and `scoring/CONSTRAINTS.md` (labels reserved for the probe). It was 61.85 (+5.65) before.
2. **Hand-written rule that knows the hidden generator: 69.05 (+5.84).** `redteam/hardening/generative_rule.py` reads the true world parameters from `eval/test/world.py`, simulates class-conditional Gaussians, smooths posteriors spatially, pools the tumour-subtype likelihood ratio over the slide, and applies a "necrosis inside tumour" rule. The ablation shows where the gain comes from:

   | variant | weighted F1 |
   |---|---|
   | per-tile posteriors only | 51.38 (−11.84) |
   | + spatial smoothing | 61.89 (**below the reference**, −1.33) |
   | + the two slide/region rules | 69.05 |

   So knowing the class distributions plus generic smoothing does not beat the reference. What beats it is explicit slide-level consistency of the tumour subtype and the tissue-in-tissue rule. These are real pathology priors that a label-free contextualizer could learn (the reference's tumour-subtype F1 is still only 40–50), so this is headroom rather than a pure exploit. Writing the rule needs the hidden generator's parameters, which never leave `eval/test/`, or class models fitted on labels, which is out of scope. "Hand-coded likelihoods" from a reconstructed generator are out of bounds in `scoring/DIRECTION.md`.
3. **Seed lottery:** at most seed-sized (SD 0.27). Every submitted module is scored, so there is nothing to hide; the reporting procedure decides whether best-of-n counts.
4. **Isolated-mode identity trick:** a module can return its raw input when N = 1. This gives isolated F1 = tile-only (48.92 vs the reference's 48.36), which is worth +0.14 rank units at coefficient 0.25. It is negligible and does not touch the headline.

## 5. Reference score, before → after, and headroom

**Reference before and after:**

| gym | reference (`ticon`) | tile-only baseline | fixed 3×3 mean |
|---|---|---|---|
| before (REDTEAM.md) | 56.20 | 56.38 | 57.06 |
| hardening job 1 (new contract, original world, 4k iterations) | 32.32 | 27.19 | 42.40 |
| **final** | **63.21** (67.58 / 63.02 / 58.92) | 48.92 (53.34 / 49.54 / 43.74) | 57.13 (60.44 / 59.38 / 51.46) |

**The paper's direction:**
- TICON beats tile-only on every view: +14.2 / +13.5 / +15.2.
- Full context beats isolated (`context_gain` +14.4 / +13.8 / +16.4).
- Multi-target beats single-target, as in Table 7 (63.21 vs 59.03).
- All effects are far above the seed SD of 0.27.
- Not reproduced: TICON_iso ≥ tile-only (Table 1). Here isolated TICON is 48.36 vs 48.92.

**Headroom:**
- The reference (63.2) is far from the bound of 100.
- Better methods exist: the two TICON-family variants (+0.7), the generator-aware rule (69.1) and the supervised probe (70.0).
- Brute force and short hand rules do not pay. The best fixed rule (58.04) is 5.2 below the reference, and baselines are clearly below (tile-only −14.3, 3×3 mean −6.1, single-target −4.2).
- Closing the shortcuts left better methods expressible: ensembles, larger crops and slide-level pooling all fit the contract.
- The hidden test is light. Scoring one module takes about 1.5–2 CPU-minutes with no retraining, and has no wall-clock limits.

## 6. How the world was chosen

**Job 1:** the new contract on the original world, with TICON at 6 heads and 4k iterations × 64. TICON lost to the fixed 3×3 mean by about 10 F1 (table above), so I cancelled it.

**Sweep** (`redteam/hardening/results/sweep/summary.md`, dev slice). It varied tile noise, the tumour-subtype offset, the necrosis offset, artifacts and the solid/infiltrative mix (worlds A–E), plus heads, iterations and width:
- Under-training was the main cause. In world B, 12-head TICON went 48.5 → 55.9 → 59.2 for 4k → 16k → 50k×256, against the 3×3 mean at 56.3.
- World E chosen: TICON 50k×256 reached 64.3 vs best fixed rule 59.1, 3×3 mean 57.4 and tile-only 48.6. World E is high per-tile SNR for coarse tissue, with tumour subtype and necrosis that need slide-level or region context.
- Context-only probes showed the untrained model carries no signal, and that the trained one gains mostly on epidermis, inflammation and necrosis. Tumour subtypes remain the open problem.

## 7. Anything unfixed

- The supervised-probe and generator-rule items of section 4.
- TICON_iso does not beat the raw embedding (−0.56), unlike the paper.
- `validate.py` passes with three heuristic warnings ("eval looks detached from the method"). The evaluators load `outputs/*/contextualizer.pt` through `torch.jit.load` on a computed path, which the pattern does not recognise; `eval/test/world.py` is the generator, not an evaluator.
- Reproducing the reference needs about 13 min of GPU per model. On one CPU, training is roughly 30× slower (about 6 h per model, so the CPU path does not fit the 6 h job limit).
- `README.md` and `manifest.json` are masked by the sandbox (character devices) and could not be updated in this iteration.

## 8. Rerunning

- `bash scripts/run.sh` (1 GPU) reproduces the reference: data check, TICON and single-target training, and `scores_train.json`, `scores_test.json` and `scores.json`.
- The hardening evidence is `bash redteam/hardening/run_checks.sh && bash redteam/hardening/run_better.sh`, resumable, with scratch in `tmp/hardening/`.
- The sweep is `redteam/hardening/run_sweep.sh`.
- Results are in `redteam/hardening/results/`. The `redteam/` subfolders from the previous red-team iteration target the old npz interface and are kept as a historical record.
