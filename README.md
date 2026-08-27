# Milestone 3 — Learned Confidence Under Unseen Distribution Shift

Research question: does a learned confidence estimator trained on a limited
set of distribution shifts (Gaussian noise, rotation, blur) generalize its
error prediction to unseen distribution shifts (contrast, occlusion) and
semantic OOD data (Fashion-MNIST)?

## Finding

**Learned confidence did not outperform simple uncertainty baselines on
unseen distribution shifts.**

Fashion-MNIST OOD AUROC:
- Entropy: 0.985
- MSP: 0.980
- Learned: 0.966

The learned estimator was competitive on contrast but degraded
substantially as occlusion severity increased. A 20-dimensional
uncertainty-statistics-only ablation outperformed the full 168-dimensional
model, indicating that the additional representation/logit features did
not improve robustness and may have hurt generalization.

**Bottom line**: in this experimental setting, simpler uncertainty
signals were more robust across distribution shifts than the learned
confidence estimator.

**Caveat**: CRA is an internally defined project proxy (unseen/seen
AUROC ratio). It is not an established standard metric and should not be
presented as one.

## Setup

```bash
python -m venv .venv
./.venv/Scripts/python.exe -m pip install --upgrade pip
./.venv/Scripts/python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
./.venv/Scripts/python.exe -m pip install numpy scikit-learn pyyaml pytest pandas matplotlib
```

## Reproduction

```bash
./.venv/Scripts/python.exe -m pytest tests/ -v
./.venv/Scripts/python.exe scripts/train_classifier.py --config configs/milestone3.yaml
./.venv/Scripts/python.exe scripts/train_confidence.py --config configs/milestone3.yaml --ablations
./.venv/Scripts/python.exe scripts/run_benchmark.py --config configs/milestone3.yaml --ablations
```

Raw results are written to `results/metrics/milestone3_raw.json`.

## Environment

- Python 3.11.9
- PyTorch 2.13.0+cpu
- torchvision 0.28.0+cpu
- CPU execution (CUDA unavailable)

## Experiment configuration

**Seeds**: 1, 2, 3

**Classifier** (`src/models/classifier.py`): SmallCNN
(Conv(1,16,3)→ReLU→Pool→Conv(16,32,3)→ReLU→Pool→Linear(1568,128)→ReLU→
Dropout(0.5)→Linear(128,10)), 3 epochs, Adam, lr 0.001, batch size 128.
Checkpoint selected on validation accuracy only.

**Confidence model** (`src/confidence/learned.py`): 168-dim input →
Linear(128) → LayerNorm → ReLU → Dropout(0.2) → Linear(64) → ReLU →
Linear(1), trained with weighted `BCEWithLogitsLoss` and early stopping
on confidence-validation AUROC.

**Seen shifts** (used in confidence training): Gaussian noise, rotation, blur.

**Unseen shifts** (locked, evaluation-only): contrast, occlusion.

**OOD** (locked, evaluation-only): Fashion-MNIST.

## Known spec resolution — 168-dim feature vector

The source specification names 13 single-pass statistics but only
enumerated 11, leaving the total ambiguous between 166 and 168
dimensions. Per explicit advisor resolution, the two additional
statistics are **top-3 margin (p1 − p3)** and **sum of logits**, giving
128 (representation) + 10 (logits) + 10 (probabilities) + 13 (single-pass) +
7 (MC Dropout) = **168**. All 13 single-pass statistics
(`src/confidence/features.py::SINGLE_PASS_STAT_NAMES`):

1. MSP
2. entropy
3. normalized entropy
4. top-2 probability
5. top-3 probability
6. top-2 margin
7. **top-3 margin (p1 − p3)** — added to resolve the ambiguity
8. maximum logit
9. minimum logit
10. mean logit
11. logit standard deviation
12. logit range
13. **sum of logits** — added to resolve the ambiguity

## Data leakage controls

- Classifier checkpoint selection uses validation accuracy only.
- Confidence model training/early stopping uses only clean MNIST validation
  + seen shifts (Gaussian noise, rotation, blur), all drawn from the
  classifier's own validation split.
- Temperature scaling is fit on the classifier's own clean validation logits only.
- Contrast, occlusion, and Fashion-MNIST are used exclusively in
  `scripts/run_benchmark.py` for final, locked evaluation.

## Scientific conclusion

The learned confidence estimator did **not** outperform the simple
confidence baselines (MSP, temperature-scaled MSP, predictive entropy,
MC Dropout) on unseen distribution shifts or Fashion-MNIST OOD detection.
It performed roughly comparably to baselines on contrast but degraded
substantially on high-severity occlusion, and was weaker than MSP/entropy
for OOD detection (OOD AUROC: learned 0.966 vs. entropy 0.985, MSP 0.980).
This is what this specific experiment demonstrates on this classifier,
these shift types, and these severities — it is not a claim that learned
confidence estimation is universally inferior to simple baselines.

Full metrics, ablations, bootstrap CIs, and the complete audit trail are
in [`results/MILESTONE3_FINAL_REPORT.md`](results/MILESTONE3_FINAL_REPORT.md)
and `results/metrics/milestone3_raw.json`.

**CRA note**: "Confidence Robustness Area" is reported in the results as
an **internal project-defined proxy** (ratio of aggregate unseen-shift to
aggregate seen-shift error AUROC, `scripts/summarize_results.py`), not a
standard, externally established metric — no formal CRA definition was
supplied in the original specification.
