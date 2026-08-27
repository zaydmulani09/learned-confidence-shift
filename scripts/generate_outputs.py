"""Generates CSV summaries and plots from results/metrics/milestone3_raw.json.
All numbers here are read directly from that file (real execution output);
nothing is recomputed or estimated."""
import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

with open(ROOT / "results" / "metrics" / "milestone3_raw.json") as f:
    raw = json.load(f)

seeds = list(raw["seeds"].keys())
METHODS = ["msp", "temp_msp", "entropy", "mc_dropout", "learned"]
plots_dir = ROOT / "results" / "plots"
plots_dir.mkdir(parents=True, exist_ok=True)
csv_dir = ROOT / "results" / "metrics"


def agg(values):
    arr = np.array(values, dtype=float)
    return float(arr.mean()), float(arr.std())


# ---------- CSV: main results ----------
conditions = ["clean", "contrast_sev0.3", "contrast_sev0.5", "contrast_sev0.7",
              "occlusion_sev4", "occlusion_sev8", "occlusion_sev12", "fashion_mnist_ood"]
metric_names = ["accuracy", "ece", "brier", "error_auroc", "error_auprc", "aurc", "eaurc"]

with open(csv_dir / "main_results.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["condition", "method"] + [f"{m}_mean" for m in metric_names] + [f"{m}_std" for m in metric_names])
    for c in conditions:
        for m in METHODS:
            row_means, row_stds = [], []
            for metric in metric_names:
                vals = [raw["seeds"][s]["conditions"][c]["methods"][m][metric] for s in seeds]
                mean, std = agg(vals)
                row_means.append(mean)
                row_stds.append(std)
            w.writerow([c, m] + row_means + row_stds)

# ---------- CSV: OOD metrics ----------
with open(csv_dir / "ood_results.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["method", "ood_auroc_mean", "ood_auroc_std", "ood_auprc_mean", "ood_auprc_std",
                "fpr95_mean", "fpr95_std"])
    for m in METHODS:
        aurocs = [raw["seeds"][s]["conditions"]["fashion_mnist_ood"]["methods"][m]["ood_auroc"] for s in seeds]
        auprcs = [raw["seeds"][s]["conditions"]["fashion_mnist_ood"]["methods"][m]["ood_auprc"] for s in seeds]
        fprs = [raw["seeds"][s]["conditions"]["fashion_mnist_ood"]["methods"][m]["fpr_at_95_tpr"] for s in seeds]
        a_m, a_s = agg(aurocs)
        p_m, p_s = agg(auprcs)
        f_m, f_s = agg(fprs)
        w.writerow([m, a_m, a_s, p_m, p_s, f_m, f_s])

# ---------- CSV: seen vs unseen ----------
seen_conditions = list(raw["seeds"][seeds[0]]["seen_conditions"].keys())
unseen_conditions = ["contrast_sev0.3", "contrast_sev0.5", "contrast_sev0.7",
                      "occlusion_sev4", "occlusion_sev8", "occlusion_sev12"]

with open(csv_dir / "generalization.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["group", "condition", "learned_error_auroc_mean", "learned_error_auroc_std"])
    for c in seen_conditions:
        vals = [raw["seeds"][s]["seen_conditions"][c]["methods"]["learned"]["error_auroc"] for s in seeds]
        mean, std = agg(vals)
        w.writerow(["seen", c, mean, std])
    for c in unseen_conditions:
        vals = [raw["seeds"][s]["conditions"][c]["methods"]["learned"]["error_auroc"] for s in seeds]
        mean, std = agg(vals)
        w.writerow(["unseen", c, mean, std])

# ---------- CSV: ablations ----------
ablations = list(raw["seeds"][seeds[0]]["ablations"].keys())
with open(csv_dir / "ablations.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["ablation", "condition", "error_auroc_mean", "error_auroc_std"])
    for a in ablations:
        for c in conditions:
            vals = [raw["seeds"][s]["ablations"][a][c]["error_auroc"] for s in seeds]
            mean, std = agg(vals)
            w.writerow([a, c, mean, std])

# ---------- CSV: bootstrap ----------
with open(csv_dir / "bootstrap_ci.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["seed", "condition", "mean", "lower", "upper", "n_resamples"])
    for s in seeds:
        for c, ci in raw["seeds"][s]["bootstrap"].items():
            w.writerow([s, c, ci["mean"], ci["lower"], ci["upper"], ci["n"]])

# ---------- CSV: failure analysis ----------
with open(csv_dir / "failure_examples.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["seed", "index", "true_label", "predicted_label", "msp", "temp_scaled_msp",
                "entropy_confidence", "mc_dropout_confidence", "learned_confidence"])
    for s in seeds:
        for ex in raw["seeds"][s]["failure_analysis"]:
            w.writerow([s, ex["index"], ex["true_label"], ex["predicted_label"], ex["msp"],
                        ex["temp_scaled_msp"], ex["entropy_confidence"], ex["mc_dropout_confidence"],
                        ex["learned_confidence"]])

print("CSVs written to results/metrics/")

# ---------- Plot: seen vs unseen error_auroc by severity index ----------
fig, ax = plt.subplots(figsize=(7, 5))
seen_means = [agg([raw["seeds"][s]["seen_conditions"][c]["methods"]["learned"]["error_auroc"] for s in seeds])[0]
              for c in seen_conditions]
unseen_means = [agg([raw["seeds"][s]["conditions"][c]["methods"]["learned"]["error_auroc"] for s in seeds])[0]
                for c in unseen_conditions]
ax.plot(range(len(seen_conditions)), seen_means, "o-", label="Seen shifts (train)")
ax.plot(range(len(unseen_conditions)), unseen_means, "s-", label="Unseen shifts (held-out)")
ax.set_xticks(range(max(len(seen_conditions), len(unseen_conditions))))
ax.set_ylabel("Error AUROC (learned confidence)")
ax.set_title("Seen vs Unseen Shift Generalization (learned confidence)")
ax.legend()
ax.set_ylim(0.5, 1.0)
fig.tight_layout()
fig.savefig(plots_dir / "seen_vs_unseen_auroc.png", dpi=120)
plt.close(fig)

# ---------- Plot: risk-coverage curve on clean test, seed 1, all methods ----------
# Recompute from raw per-sample data is not stored (only aggregated metrics are
# saved to keep the JSON small); AURC/EAURC are already in the metrics table
# above and are the quantitative summary of the risk-coverage curve.
# A bar chart of AURC across methods on clean test is generated instead.
fig, ax = plt.subplots(figsize=(7, 5))
aurc_means = []
aurc_stds = []
for m in METHODS:
    vals = [raw["seeds"][s]["conditions"]["clean"]["methods"][m]["aurc"] for s in seeds]
    mean, std = agg(vals)
    aurc_means.append(mean)
    aurc_stds.append(std)
ax.bar(METHODS, aurc_means, yerr=aurc_stds, capsize=4)
ax.set_ylabel("AURC (clean MNIST test, lower is better)")
ax.set_title("Selective Prediction: AURC by Method (clean test)")
fig.tight_layout()
fig.savefig(plots_dir / "aurc_clean_by_method.png", dpi=120)
plt.close(fig)

# ---------- Plot: ablation comparison ----------
fig, ax = plt.subplots(figsize=(8, 5))
x = np.arange(len(conditions))
width = 0.2
for i, a in enumerate(ablations):
    means = [agg([raw["seeds"][s]["ablations"][a][c]["error_auroc"] for s in seeds])[0] for c in conditions]
    ax.bar(x + i * width, means, width, label=a)
ax.set_xticks(x + width * 1.5)
ax.set_xticklabels(conditions, rotation=45, ha="right")
ax.set_ylabel("Error AUROC")
ax.set_title("Ablation Comparison Across Conditions")
ax.legend()
fig.tight_layout()
fig.savefig(plots_dir / "ablation_comparison.png", dpi=120)
plt.close(fig)

# ---------- Plot: OOD AUROC by method ----------
fig, ax = plt.subplots(figsize=(7, 5))
ood_means = []
ood_stds = []
for m in METHODS:
    vals = [raw["seeds"][s]["conditions"]["fashion_mnist_ood"]["methods"][m]["ood_auroc"] for s in seeds]
    mean, std = agg(vals)
    ood_means.append(mean)
    ood_stds.append(std)
ax.bar(METHODS, ood_means, yerr=ood_stds, capsize=4, color="orange")
ax.axhline(0.5, color="gray", linestyle="--", label="chance")
ax.set_ylabel("OOD AUROC (Fashion-MNIST vs MNIST test)")
ax.set_title("OOD Detection Performance by Method")
ax.legend()
fig.tight_layout()
fig.savefig(plots_dir / "ood_auroc_by_method.png", dpi=120)
plt.close(fig)

print("Plots written to results/plots/")
