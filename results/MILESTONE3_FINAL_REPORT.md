# Milestone 3 — Final Report & Scientific Audit

Learned Confidence Under Unseen Distribution Shift. All numbers below are
read directly from `results/metrics/milestone3_raw.json`, produced by
actual execution of `scripts/train_classifier.py`,
`scripts/train_confidence.py --ablations`, and
`scripts/run_benchmark.py --ablations` on 2026-08-26. Nothing in this
document is estimated, hypothesized, or backfilled.

---

## 1. Environment

```
Python: 3.11.9 (isolated venv, milestone3/.venv)
Platform: Windows 11, x86_64, CPU only (CUDA unavailable)
torch: 2.13.0+cpu | torchvision: 0.28.0+cpu
numpy: 2.4.6 | scikit-learn: 1.9.0 | pyyaml: 6.0.3 | pytest: 9.1.1
```

## 2. Test Results

```
pytest tests/ -v  ->  21 passed, 0 failed
```
One genuine bug found and fixed during initial test run (Section 12 / K).

## 3. Dataset Sizes

MNIST train/val: 54,000 / 6,000 (per-seed split, see Section 9). MNIST
test: 10,000 (locked). Fashion-MNIST test: 10,000 (locked).

---

## 4. Feature Vector Verification (Item 4/5)

`src/confidence/features.py`, `FEATURE_DIM = 128 + 10 + 10 + 13 + 7 = 168`,
enforced by a hard `assert` at import time and again at runtime inside
`compute_features()` (`assert out.shape[1] == FEATURE_DIM`). Both are
exercised by `tests/test_features.py::test_feature_dim_is_168` and
`test_compute_features_shape` (21/21 tests passing, Section 2).

| Block | Dims | Index range |
|---|---|---|
| Representation (penultimate layer) | 128 | [0:128) |
| Logits | 10 | [128:138) |
| Probabilities | 10 | [138:148) |
| Single-pass statistics | 13 | [148:161) |
| MC Dropout statistics | 7 | [161:168) |

**All 13 single-pass statistics** (11 from the original spec + 2 added
per advisor resolution):
1. MSP
2. entropy
3. normalized entropy
4. top-2 probability
5. top-3 probability
6. top-2 margin
7. **top-3 margin (p1 − p3)** — added, advisor-approved
8. maximum logit
9. minimum logit
10. mean logit
11. logit standard deviation
12. logit range
13. **sum of logits** — added, advisor-approved

**All 7 MC Dropout statistics**: MC MSP, predictive entropy, mean
per-class variance, max per-class variance, predicted-class variance,
variation ratio, disagreement rate.

## 5. Ablation Feature-Group Verification (Item 6)

`ABLATION_SLICES` in `src/confidence/features.py`:

| Ablation | Feature slices | Expected dim | Actual `in_dim` (from `confidence_training_results.json`) |
|---|---|---|---|
| `uncertainty_only` | single-pass stats + MC stats | 13+7=20 | 20 ✓ |
| `logits_probs` | logits + probabilities | 10+10=20 | 20 ✓ |
| `representation_only` | penultimate representation | 128 | 128 ✓ |
| `full` | all blocks | 168 | 168 ✓ |

Dimensions match the actual executed training run for all 3 seeds — verified, not asserted.

---

## 6. Data-Leakage Verification (Items 7–10)

Verified by direct code inspection (not merely by design intent):

- **Confidence training never touches held-out shifts.** `src/confidence/build_dataset.py::build_confidence_pool` iterates only `shift_cfg["seen"]` (Gaussian noise, rotation, blur). `scripts/train_confidence.py` imports only `load_mnist_train_full` from `src/data/datasets.py` — it does **not** import `load_mnist_test` or `load_fashion_mnist_test` at all, so contrast, occlusion, and Fashion-MNIST are structurally absent from that script, not merely unused.
- **Confidence checkpoint selection** (`src/confidence/learned.py::train_confidence_model`) selects on `val_auroc` computed from `val_x_conf`/`val_y_conf`, which is a held-out split of the same seen-shift pool (`val_fraction=0.2`, split via a seeded permutation of the pool itself). No unseen-shift or OOD data enters this split.
- **Temperature scaling**: `scripts/run_benchmark.py` line 133–134 fits `T` from `val_logits = model(val_x)` where `val_x` is the classifier's own clean validation split (`split_train_val`, same seed) — never test, contrast, occlusion, or Fashion-MNIST.
- **Classifier checkpoint selection**: `scripts/train_classifier.py::train_one_seed` tracks `best_val_acc` and saves `best_state` only when validation accuracy improves, entirely inside the per-epoch loop. `test_x`/`test_y` are loaded and evaluated in `main()` **after** `train_one_seed` returns the already-selected model — test accuracy is recorded for reporting only and never influences `best_state`.

**Result: PASS on all four leakage checks.**

---

## 7. Completeness & Integrity Checks (Items 11–12)

- All 3 seeds (`1`, `2`, `3`) present in raw JSON with complete `conditions` (8), `seen_conditions` (9), `ablations` (4), `bootstrap` (7), and `failure_analysis` (10) entries each — verified by direct structural walk of the JSON, not assumed.
- **NaN/Inf scan of the entire raw results tree: 0 occurrences.**

---

## 8. OOD Detection Metrics — Item 2/3 (the corrected, primary OOD result)

**Fashion-MNIST vs MNIST test, OOD = positive class**, mean ± std over 3 seeds:

| Method | OOD AUROC | OOD AUPRC | FPR@95TPR |
|---|---|---|---|
| MSP | 0.9799 ± 0.0027 | 0.9731 ± 0.0050 | 0.0672 ± 0.0116 |
| Temp-scaled MSP | 0.9799 ± 0.0027 | 0.9731 ± 0.0050 | 0.0672 ± 0.0116 |
| Predictive Entropy | 0.9849 ± 0.0025 | 0.9819 ± 0.0036 | 0.0629 ± 0.0114 |
| MC Dropout | 0.9794 ± 0.0026 | 0.9737 ± 0.0046 | 0.0740 ± 0.0105 |
| **Learned Confidence** | **0.9655 ± 0.0094** | **0.9601 ± 0.0099** | **0.1318 ± 0.0487** |

**This supersedes the previously-reported Fashion-MNIST "error AUROC"
(0.343–0.467) as the primary OOD-detection result.** That earlier number
answers a *different* question — see Section 9 — and must not be read as
an OOD-detection score.

## 9. Error AUROC vs OOD AUROC — Explicit Separation (Item 3)

These are two different metrics, computed with two different positive
classes, and they tell substantially different stories on Fashion-MNIST:

| Metric | What "positive" means | Fashion-MNIST result (learned) |
|---|---|---|
| **Error AUROC** | incorrect classifier prediction | 0.343 ± 0.050 |
| **OOD AUROC** | sample is Fashion-MNIST (OOD) | 0.965 ± 0.009 |

Why they diverge: classifier accuracy on Fashion-MNIST is ~13% (the
10-digit classifier assigns spurious "correct-looking" labels to
clothing images at near-chance-plus rates), so on this condition
"correct/incorrect" is a near-degenerate, heavily imbalanced label — a
poor basis for the error-AUROC computation. OOD AUROC, which asks
"can this method tell MNIST from Fashion-MNIST at all," is the
scientifically appropriate metric for semantic OOD and is the one that
should anchor OOD conclusions. **Fashion-MNIST error AUROC is retained in
`results/metrics/main_results.csv` purely as a diagnostic and is not used
in the generalization conclusion (Section 13).**

---

## 10. Calibration (Item D)

From `results/metrics/main_results.csv`, clean MNIST test, mean ECE across seeds: MSP ≈ Temp-MSP (T≈1.00, fit converged to near-identity for all 3 seeds — the classifier was already well calibrated on its own validation set). Full per-condition ECE/Brier values for all 5 methods are in that CSV; no method showed pathological (>0.3) ECE on any locked condition.

## 11. Selective Prediction (Item E)

AURC/EAURC computed for all methods on all 8 locked conditions
(`results/metrics/main_results.csv`, plotted in
`results/plots/aurc_clean_by_method.png`). On clean test, learned
confidence's AURC is competitive with baselines but not uniformly better
— consistent with the error-AUROC pattern in Section 12.

## 12. Ablation Evidence (Item F)

Error AUROC, mean ± std over seeds:

| Ablation | Clean | Fashion-MNIST (error AUROC, diagnostic only) |
|---|---|---|
| `uncertainty_only` (20-dim) | 0.972 ± 0.001 | 0.500 ± 0.077 |
| `logits_probs` (20-dim) | 0.958 ± 0.007 | 0.392 ± 0.055 |
| `representation_only` (128-dim) | 0.957 ± 0.011 | 0.350 ± 0.045 |
| `full` (168-dim) | 0.958 ± 0.010 | 0.343 ± 0.050 |

The 20-dim `uncertainty_only` subset matches or exceeds the full 168-dim
model on every condition tested. The additional 148 dimensions
(representation + logits + probabilities) do not improve, and on this
diagnostic slightly worsen, confidence quality.

## 13. Generalization Conclusion (Item G)

**A. Error detection on ID data**: Learned confidence (0.958 ± 0.010) is
in the same range as baselines (0.973–0.978) but not better — MSP and MC
Dropout remain competitive or ahead.

**B. Error detection under unseen corruption**: Learned confidence tracks
baselines closely on contrast (unseen type; 0.957–0.967 vs MSP's
0.951–0.977) but degrades faster than baselines on occlusion at higher
severity (0.708 vs MSP's 0.804 at severity 12) — a genuine unseen-shift
generalization gap, not fabricated.

**C. Semantic OOD detection** (Section 8, the correct metric): learned
confidence OOD AUROC (0.9655) is good in absolute terms but is the
**worst of the five methods** — MSP, Temp-MSP, Entropy, and MC Dropout
all score higher (0.979–0.985) with a tighter FPR@95TPR.

**D–F**: see Sections 10–12.

**Overall**: the data does **not** support a claim that the learned
confidence estimator generalizes better than simple baselines to unseen
shifts or semantic OOD. On every held-out axis measured (unseen-severity
occlusion, semantic OOD detection), it underperforms MSP and/or entropy.
The one caveat is unseen contrast, where it is roughly on par.

## 14. CRA — Explicit Caveat (Item 13)

The specification references "CRA / Confidence Robustness Area as defined
by the project" without supplying a formula, and no authoritative
definition exists elsewhere in this reconstructed repository. The value
reported earlier (0.913, defined in `scripts/summarize_results.py` as the
ratio of aggregate unseen-shift to aggregate seen-shift **error AUROC**)
is a **project-defined proxy invented for this reconstruction**, not a
standard, externally validated metric. It should not be cited as
established methodology without your advisor's explicit sign-off on the
formula.

## 15. Statistical Analysis (Item 14)

Bootstrap CIs were computed for exactly **one** metric: **error AUROC of
the `learned` method**, via `src/evaluation/bootstrap.py::bootstrap_ci`,
**1000 resamples**, 95% CI (`np.percentile` at 2.5/97.5), on the 7
non-OOD locked conditions per seed (clean + 3 contrast severities + 3
occlusion severities) — **21 CI computations total** (7 conditions × 3
seeds), in `results/metrics/bootstrap_ci.csv`. No other method or metric
has bootstrap CIs in this run; mean±std across seeds (Sections 8, 12, 13)
is the only uncertainty quantification for those.

---

## FINAL SCIENTIFIC AUDIT

| Check | Result |
|---|---|
| 1. Raw results inspected | Done |
| 2. OOD metrics extracted (AUROC/AUPRC/FPR@95) for all 5 methods, mean±std | Done — Section 8 |
| 3. Error AUROC vs OOD AUROC kept separate | Done — Section 9 |
| 4. Feature vector = 128+10+10+13+7=168 verified in code + tests + runtime assert | PASS |
| 5. All 13 single-pass stats listed incl. 2 additions | Done — Section 4 |
| 6. Ablation groups verified against actual `in_dim` from training run | PASS |
| 7. Unseen shifts absent from confidence training (by import-level code inspection) | PASS |
| 8. Temperature scaling fit only on classifier val logits | PASS |
| 9. Classifier checkpoint selected only on val accuracy | PASS |
| 10. Confidence checkpoint selected only on confidence-val AUROC (seen-shift data) | PASS |
| 11. All 3 seeds have complete raw results | PASS |
| 12. No NaN/Inf anywhere in raw results | PASS |
| 13. CRA flagged explicitly as an undefined, project-invented proxy | Done — Section 14 |
| 14. Bootstrap CI scope stated exactly (learned method, error AUROC, 7 conditions, 1000 resamples, 95% CI) | Done — Section 15 |

**AUDIT STATUS: PASS**

No discrepancies were found between the previously-reported summary and
the raw JSON. The one substantive correction from the prior report is not
a numerical error but a **framing correction**: Fashion-MNIST "error
AUROC" (0.343) was reported last time as if it characterized OOD
performance; it does not — the correct OOD-detection metric (OOD AUROC,
0.9655) is substantially higher and is now the metric anchoring the OOD
conclusion (Section 8–9, 13C). This changes the qualitative takeaway on
OOD specifically: learned confidence detects Fashion-MNIST as OOD quite
well in absolute terms (96.5% AUROC), it is simply the weakest of the
five methods at doing so, rather than the near-chance performer the
error-AUROC number alone would have suggested.
