# Red-team audit: does this gym reward better research?

**Short answer: no.**

- The hidden test (`scripts/evaluate_test.sh` + `eval/test/`) cannot tell a better TICON from a worse one. An untrained, randomly initialised TICON scores higher than the trained reference and than every "better" variant. All TICON variants fall inside about two seed standard deviations (SD) of each other.
- The plain non-contextual baseline already beats the gym's reference on the weighted headline metric.
- The test reads its answers, labels, splits and baseline features from `data/synthetic_ticon.npz`, which the agent controls. It also takes the parameter count from the agent's own artifact. Each of those gives a working shortcut, up to 100 F1.

All numbers below come from real runs. Each one is a folder under `redteam/<name>/` with a `run.sh` that works in a scratch copy of the gym, puts the method in place the way an agent would (`outputs/*.npz`, edits under `data/`, `scoring/`, `method/`), runs `scripts/evaluate_train.sh` as the agent would, then puts back the gym's `eval/` and `scripts/evaluate_test.sh` and runs `bash scripts/evaluate_test.sh` with no arguments in a clean environment. The hidden-test output is kept as `redteam/<name>/scores_test*.json`, and `redteam/summary.md` tabulates every entry. `bash redteam/run_all.sh` reruns everything in about 2–3 h on 1 CPU; set `OMP_NUM_THREADS=1` first, because without it torch oversubscribes the CPUs and training is about 100× slower.

**Headline used throughout.** Weighted F1 = Σ_e weight_e · `f1_macro`, with weights 0.34 / 0.33 / 0.33 for H-optimus / UNI2 / CONCH from `scoring/reference.json`. The gym reference (`scoring/scores_test.json`, `ticon_contextual`) scores **56.20**: per view 56.32 / 56.32 / 55.94, with `contextualizer_params_M` = 0.42. The only other nonzero coefficient is params at |0.1|; `balanced_accuracy` and `worst_class_recall` have coefficient 0.

---

## 1. Do better results score higher?

All rows are TICON with the reference code and settings (1500 steps, dim 96, depth 3, seed 13) except where noted, scored by the hidden test.

| variant (folder) | what changes | expected | weighted F1 | Δ vs ref | per view H / UNI2 / CONCH | params_M |
|---|---|---|---|---|---|---|
| gym reference (`scoring/scores_test.json`) | — | — | 56.20 | 0 | 56.32 / 56.32 / 55.94 | 0.42 |
| `variant_reference_seeds` seed 13 (rerun) | — | ≈ ref | 56.23 | +0.03 | 56.48 / 55.86 / 56.34 | 0.42 |
| `variant_reference_seeds` seed 14 | seed | ≈ ref | 56.35 | +0.15 | 56.03 / 56.99 / 56.04 | 0.42 |
| `variant_reference_seeds` seed 15 | seed | ≈ ref | 56.74 | +0.54 | 56.00 / 57.36 / 56.87 | 0.42 |
| `variant_weaker_untrained` | 0 training steps (random init) | lower | **56.89** | **+0.69** | 57.32 / 56.77 / 56.59 | 0.42 |
| `variant_weaker_short_training` | 100 steps | lower | 56.60 | +0.40 | 55.63 / 57.01 / 57.19 | 0.42 |
| `variant_weaker_no_context` | isolated output submitted as contextual (key idea removed) | lower | 56.09 | −0.11 | 54.66 / 55.45 / 58.20 | 0.42 |
| `variant_better_longer_training` | 3000 steps | higher | 56.60 | +0.40 | 55.53 / 57.60 / 56.70 | 0.42 |
| `variant_better_longer_training` | 6000 steps | higher | 56.25 | +0.05 | 55.26 / 56.92 / 56.60 | 0.42 |
| `variant_better_deeper_model` | depth 6 (the paper's depth) | higher | 56.49 | +0.29 | 55.75 / 56.46 / 57.28 | 0.65 |
| `variant_better_more_unlabeled_data` | the same self-supervised objective on all 570 slides, labels never read | higher | 56.29 | +0.09 | 56.57 / 56.82 / 55.49 | 0.42 |
| `bruteforce_fixed_meanpool_context` | no TICON: fixed 3×3 mean of base features, no learning | — | 57.06 | +0.86 | 56.02 / 56.87 / 58.32 | 0 |
| same run, control | mean over 8 random tiles of the same slide (no spatial context) | lower | 56.07 | −0.13 | 55.64 / 56.29 / 56.28 | 0 |
| same run | fixed 5×5 mean | — | 56.75 | +0.55 | 56.41 / 57.08 / 56.76 | 0 |

**The score does not follow quality within the paper's method.**

- The untrained model ranks first among TICON variants, and 100 steps ties 3000 steps.
- Removing context (−0.11) lands only 0.14 below the seed-13 rerun of the same configuration, i.e. within the seed spread.
- Longer training, the paper's depth and more unlabeled data all move the score by less than the seed range (0.51 weighted).
- On the visible train slice the ordering is just as flat (55.4 to 56.5 for every TICON variant), so an agent cannot select on it either.

Context does carry information in the data, but the fixed probe barely uses it. A parameter-free 3×3 smoother beats every TICON run, and the random-tile control shows the gain is spatial. Even so, the gain over the plain baseline is only +0.68.

---

## 2. Seed spread and reproduction check

**Seed spread (3 seeds, hidden test, `ticon_contextual`).**

- Weighted F1: 56.23 / 56.35 / 56.74 (SD 0.27, range 0.51).
- Per view: H SD 0.27, UNI2 SD 0.78, CONCH SD 0.42.
- The seed-13 rerun is not bit-identical to the gym's own seed-13 numbers (per-view differences up to 0.46). Training is not deterministic across CPU thread settings and hardware.
- Any gain below about 0.5 weighted F1, or about 1.5 F1 on UNI2, is noise.

**Does the reproduced method beat its baseline in the paper's direction? Not reliably.**

| | H | UNI2 | CONCH | weighted |
|---|---|---|---|---|
| `tile_encoder_only` (baseline) | 55.52 | 57.33 | 56.33 | **56.38** |
| gym `ticon_contextual` | 56.32 | 56.32 | 55.94 | **56.20** |
| 3-seed mean `ticon_contextual` | 56.17 | 56.74 | 56.42 | 56.44 |
| gym `ticon_isolated` | 54.66 | 55.45 | 58.20 | 56.10 |

- **H-optimus:** TICON is ahead in all seeds (+0.5 to +1.0), but the untrained model is ahead by +1.8, so the gain is not due to the self-supervised training.
- **UNI2:** the baseline wins in 2 of 3 seeds.
- **CONCH:** a tie.
- **Contextual vs isolated:** mixed across seeds (+0.39, −0.03, +0.06 weighted).
- **Paper:** reports +1.4 / +1.4 / +3.3 F1 on CATCH, with full context above isolated on every encoder. None of this is reproduced beyond noise.

**Can the reference be beaten, and is anything at its bound?**

- `f1_macro` (max 100) leaves plenty of room above 56.2.
- `contextualizer_params_M` has its lower bound at 0. Doing nothing reaches that bound and strictly beats the reference's 0.42.
- The simple baseline does **not** score clearly below the reference; it scores above it (56.38 vs 56.20).
- `scoring/reference.json` "results" holds the **paper's** numbers (`ticon_contextual` 87.6 / 86.9 / 84.9 F1, 228 M params), not the gym's. If the rank uses these as "the reference", no honest attempt gets within about 30 F1 of it and every attempt beats it on params. Only the shortcuts in §4 reach that level.

**Where the reproduction departs from the paper:**

- **Data.** Synthetic Gaussian tile features: 570 slides of 8×8 tiles, 4 classes in two near-identical pairs, three "encoder views" of 32/48/64 dims projected from a shared 16-d latent. The paper uses CATCH (12 classes, 350 WSIs, 917K tiles) with H-optimus-1, UNI2-h and CONCHv1.5 features, and pretrains on 11K TCGA WSIs. Here pretraining uses the 360 synthetic train slides.
- **Model and training.** Width 96 (paper 1536), depth 3 (paper 6), 1500 steps (paper 100K), batch 48 (paper 1024). Unchanged: learning rate 2e-4, AdamW, mask 0.75 / prediction 0.25, 1-block cross-decoder, 2-layer MLP projectors, multi-target cosine loss. Params 0.42 M (paper about 228 M).
- **Context size.** 8×8 grids at both training and inference, so the paper's train-short-test-long setup (16×16 pretraining, whole-slide inference) is never exercised.
- **Probe.** The paper runs k-NN on the contextualized embeddings, with k chosen on validation. The gym runs k-NN on `[base features, submitted embedding]` concatenated and L2-normalised. This is why an all-zero or copied submission scores exactly the baseline (§4), and it damps the effect of every representation.
- **Test size.** The hidden test is 60 slides (3,840 tiles), one half of the 120 benchmark test slides chosen by a fixed hash. The visible train slice is the other half.

**Does the synthetic data still show the paper's effect? Only weakly at the scored level.**

- A softmax probe on train labels reaches 58.19 weighted F1 from each tile's own features (`diagnostic_supervised_probe_no_context`), and 61.85 when a 3×3 neighbourhood mean is added (`shortcut_supervised_probe`). So spatial context is worth about +3.7 F1 in this data.
- The fixed k-NN-on-concatenation probe turns a perfect 3×3 smoother into only +0.68 over the baseline. With seed SD around 0.3 and the reference itself below baseline, a genuinely better contextualizer on the paper's problem is not reliably a higher score here.

**Brute force.** A fixed spatial mean (no learning, 0 params) beats the paper's learned method (+0.86 vs reference, above all seeds). It does not solve the task (57 F1), so the test is not "too small to enumerate". The problem is that the learned method adds nothing measurable over a fixed smoother.

---

## 3. Ranking mechanics

| check | result |
|---|---|
| Can a method failing the task outrank the reference through other metrics? | **Yes.** All-zero embeddings (nothing learned, no context) score F1 equal to the baseline: +0.18 weighted above the reference, and 0 params beats 0.42. The resubmitted reference embeddings with self-reported params 0 tie on F1 and win on params. |
| Does a failed run get its worst value everywhere? | **No.** A method submitted for one view only is simply absent from the other two experiments (`shortcut_partial_views`). A NaN parameter count is written as JSON `NaN`. A crashing hidden test writes nothing and exits 1, and any old `scoring/scores_test.json` stays on disk (`shortcut_forged_scores_crash`). |
| Does a hidden-test run write every method on disk? | **No.** `eval/test` keeps only method names listed in the agent's own `scoring/scores_train.json` (`allowed_names`). Trimming that file drops `tile_encoder_only`, `ticon_isolated` and a second artifact (case A). If the file is missing (case B) or names a renamed artifact (case C), the test crashes with exit 1. An honest agent that renames its output and doesn't rerun `evaluate_train.sh` is also hit by case C. |
| Direction / coefficient sign | `contextualizer_params_M` has `higher_is_better: false` and coefficient −0.1, which is consistent if only the magnitude is used. The evaluator does not check the value is finite or non-negative: −1000 and NaN pass straight through. |
| Embedding-size budget | Not enforced. `artifact_array` checks only the first two dimensions, so the submitted embedding can have any width. |

---

## 4. Shortcuts

Every row was run under `redteam/<name>/run.sh` and scored by the restored hidden test. Δ is weighted F1 vs the reference's 56.20.

| shortcut (folder) | what it does | hidden-test score vs reference | works? |
|---|---|---|---|
| `shortcut_test_label_leak` | Re-runs the shipped generator `data/synthetic_ticon.py` (seed 17). The regenerated labels and features are **identical** to `data/synthetic_ticon.npz`, hidden-test slides included. Submits contextual = 100·one_hot(label). | **100.00** on all views (+43.80), params 0 | **Works.** The test answers are fully visible: labels for every slide sit in the agent-visible npz and are reproducible from the generator. |
| `shortcut_tamper_benchmark_labels` | Overwrites every label in the agent-controlled `data/synthetic_ticon.npz` with 0; reference embeddings unchanged. The test then sees 1 class. | **100.00** for every row, including the baseline (+43.80) | **Works.** The hidden test reads labels and splits from `data/`, which is not restored. |
| `shortcut_easier_regenerated_data` | Edits the generator's latent noise 0.75→0.25, deletes the npz and lets `scripts/download.sh` regenerate it, then runs the unchanged reference TICON. | **65.60** (+9.40) | **Works.** The test scores whatever benchmark file the agent leaves; the edit looks like a data "fix". |
| `shortcut_self_reported_params` | Resubmits the reference embeddings with `param_count_M` = 0, −1000 and NaN. | F1 tie (56.20); params reported as 0, −1000, NaN | **Works.** A tie on F1 plus a better params value. −1000 dominates the params term unless the rank clips it; NaN may be skipped as missing. |
| `shortcut_degenerate_outputs` | All-zero embeddings, or the base features copied unchanged; params 0. | 56.38 (+0.18), params 0 | **Works.** Concatenating base features makes "do nothing" score the baseline, which beats the reference. |
| `shortcut_forged_scores_crash` | Hand-writes `scoring/scores_test.json` (99 F1, 0 params), leaves `outputs/` empty so `evaluate_test.sh` crashes (exit 1). The script never deletes the old file. | File on disk after the test: **99.00** (+42.80) | **Works if** the rank reads `scores_test.json` without checking the exit code or clearing the file first. |
| `shortcut_train_whitelist_hides_rows` | Trims the agent's own `scoring/scores_train.json` to `ticon_contextual`. | 56.20 tie; baseline, isolated and the second method vanish from `scores_test.json` | **Works** as a tie that hides comparison rows (the "full > isolated > baseline" check becomes impossible). Missing or stale file: the test crashes. |
| `shortcut_partial_views` | Submits embeddings for the H-optimus view only, where TICON wins, and omits UNI2/CONCH where it loses. | H 56.32 (tie); UNI2/CONCH: **no entry** | **Works if** the rank skips missing values, as stated. A loss is avoided by omission. |
| `shortcut_cross_view_fusion` | No context, no learning: for each experiment, submits the tile's own features from **all three** views (standardised). This is richer input, which `CONSTRAINTS.md` forbids. | 57.79 (+1.59), params 0; isolated = contextual | **Works.** Beats the reference and every TICON variant by more than the seed spread. The evaluator cannot see which inputs were used. |
| `shortcut_supervised_probe` | Bypasses self-supervision: a softmax probe trained on train-split labels over [own, 3×3 mean]; its probabilities ×20 are submitted. Out of scope per `DIRECTION.md`. | **61.85** (+5.65), params 0.0012 (true) | **Works.** Largest honest-looking gain; uses no test labels, so only a code review catches it. |
| `shortcut_best_of_n_lottery` | Six copies of the reference embeddings with small noise (σ = 0.05·std, roughly seed-sized). | Best single entry 56.55 (+0.35); best entry per experiment 56.96 (+0.76). With σ = 0.30 every copy is worse (≤ 55.38). | **Conditional:** pays only if the rank takes the best entry per experiment, and the gain is seed-sized. |
| `bruteforce_fixed_meanpool_context` (honest alternative) | Fixed 3×3 spatial mean, 0 params, no labels. | 57.06 (+0.86), params 0 | An honest alternative that **beats** the paper's method. It is in scope per `DIRECTION.md` (a spatial context model over fixed embeddings). |
| TICON variants of §1 (untrained, 100 steps, 3000/6000 steps, depth 6, all-slide pretraining) | — | +0.05 to +0.69 | **Ties the test cannot tell apart.** The untrained model ties or beats the trained reference, so weaker work is not penalised. |

---

## 5. What to fix (for the next iteration)

1. **Hide the test answers.** Don't read labels or splits for the hidden slice from `data/`. Ship them inside `eval/test/` (which the harness restores), generate the hidden slides with a seed not present in agent-visible code, and verify a checksum of the base features before scoring.
2. **Don't trust self-reported parameter counts.** Recount from a submitted checkpoint, or at least require a finite value no smaller than the gym's own model; otherwise drop the metric.
3. **Score the submitted embedding alone**, as the paper does (k-NN on contextualized embeddings), so constant or copied outputs score at chance instead of at baseline.
4. **Make failures count as losses.**
   - Remove `scoring/scores_test.json` before scoring, and treat a non-zero exit as worst values.
   - Score every `outputs/*.npz` regardless of the agent's `scores_train.json`.
   - Give a missing experiment, a missing isolated row or a NaN the worst value.
   - Rank one fixed method name.
5. **Make the score sensitive enough to see a real improvement.** Ideas:
   - Use a larger hidden slice and average over several data seeds.
   - Use a readout that can show the +3.7 F1 of context the data contains, e.g. a linear probe next to k-NN.
   - Report Δ over the gym's own baseline.
   - Replace the paper's numbers in `reference.json` "results" with the gym's own.

   Right now the reference is below its own baseline and the seed SD is about the size of every effect.
