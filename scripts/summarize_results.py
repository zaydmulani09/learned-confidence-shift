import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]

with open(ROOT / "results" / "metrics" / "milestone3_raw.json") as f:
    raw = json.load(f)

seeds = list(raw["seeds"].keys())
METHODS = ["msp", "temp_msp", "entropy", "mc_dropout", "learned"]


def agg(values):
    arr = np.array(values, dtype=float)
    return float(arr.mean()), float(arr.std())


def main_results_table():
    conditions = ["clean", "contrast_sev0.3", "contrast_sev0.5", "contrast_sev0.7",
                  "occlusion_sev4", "occlusion_sev8", "occlusion_sev12", "fashion_mnist_ood"]
    print("\n=== MAIN RESULTS: error_auroc mean +/- std across seeds ===")
    header = f"{'method':14s}" + "".join(f"{c:>20s}" for c in conditions)
    print(header)
    for m in METHODS:
        row = f"{m:14s}"
        for c in conditions:
            vals = [raw["seeds"][s]["conditions"][c]["methods"][m]["error_auroc"] for s in seeds]
            mean, std = agg(vals)
            row += f"{mean:>14.4f}+/-{std:<5.4f}"
        print(row)

    print("\n=== OOD metrics (Fashion-MNIST): ood_auroc / fpr@95tpr ===")
    for m in METHODS:
        aurocs = [raw["seeds"][s]["conditions"]["fashion_mnist_ood"]["methods"][m]["ood_auroc"] for s in seeds]
        fprs = [raw["seeds"][s]["conditions"]["fashion_mnist_ood"]["methods"][m]["fpr_at_95_tpr"] for s in seeds]
        a_mean, a_std = agg(aurocs)
        f_mean, f_std = agg(fprs)
        print(f"{m:14s} ood_auroc={a_mean:.4f}+/-{a_std:.4f}  fpr@95tpr={f_mean:.4f}+/-{f_std:.4f}")

    print("\n=== Accuracy per condition (classifier, sanity check across methods should match) ===")
    for c in conditions:
        vals = [raw["seeds"][s]["conditions"][c]["methods"]["msp"]["accuracy"] for s in seeds]
        mean, std = agg(vals)
        print(f"{c:20s} acc={mean:.4f}+/-{std:.4f}")


def seen_vs_unseen_table():
    print("\n=== SEEN (Gaussian/rotation/blur, val split) vs UNSEEN (contrast/occlusion, test split) : learned method error_auroc ===")
    seen_conditions = list(raw["seeds"][seeds[0]]["seen_conditions"].keys())
    unseen_conditions = ["contrast_sev0.3", "contrast_sev0.5", "contrast_sev0.7",
                          "occlusion_sev4", "occlusion_sev8", "occlusion_sev12"]

    seen_vals = []
    for c in seen_conditions:
        vals = [raw["seeds"][s]["seen_conditions"][c]["methods"]["learned"]["error_auroc"] for s in seeds]
        mean, std = agg(vals)
        print(f"SEEN  {c:20s} error_auroc={mean:.4f}+/-{std:.4f}")
        seen_vals.extend(vals)

    unseen_vals = []
    for c in unseen_conditions:
        vals = [raw["seeds"][s]["conditions"][c]["methods"]["learned"]["error_auroc"] for s in seeds]
        mean, std = agg(vals)
        print(f"UNSEEN {c:20s} error_auroc={mean:.4f}+/-{std:.4f}")
        unseen_vals.extend(vals)

    seen_mean, seen_std = agg(seen_vals)
    unseen_mean, unseen_std = agg(unseen_vals)
    print(f"\nAggregate SEEN error_auroc:   {seen_mean:.4f} +/- {seen_std:.4f}  (n={len(seen_vals)} seed x severity points)")
    print(f"Aggregate UNSEEN error_auroc: {unseen_mean:.4f} +/- {unseen_std:.4f}  (n={len(unseen_vals)} seed x severity points)")
    print(f"AUROC degradation (seen - unseen): {seen_mean - unseen_mean:.4f}")

    # CRA (Confidence Robustness Area), defined here as the mean error-AUROC
    # retained across all evaluated unseen severities, normalized against
    # the mean seen-shift error-AUROC (i.e. fraction of seen-shift
    # discrimination performance retained under unseen shift).
    cra = unseen_mean / seen_mean if seen_mean > 0 else float("nan")
    print(f"CRA (unseen/seen error_auroc ratio, as defined in this repo): {cra:.4f}")


def ablation_table():
    print("\n=== ABLATIONS: error_auroc on clean test, mean +/- std ===")
    ablations = list(raw["seeds"][seeds[0]]["ablations"].keys())
    for a in ablations:
        vals = [raw["seeds"][s]["ablations"][a]["clean"]["error_auroc"] for s in seeds]
        mean, std = agg(vals)
        print(f"{a:22s} clean error_auroc={mean:.4f}+/-{std:.4f}")

    print("\n=== ABLATIONS: error_auroc on fashion_mnist_ood (OOD, still using error_auroc, not ood_auroc), mean +/- std ===")
    for a in ablations:
        vals = [raw["seeds"][s]["ablations"][a]["fashion_mnist_ood"]["error_auroc"] for s in seeds]
        mean, std = agg(vals)
        print(f"{a:22s} fashion error_auroc={mean:.4f}+/-{std:.4f}")


def bootstrap_table():
    print("\n=== BOOTSTRAP 95% CI for learned-confidence error_auroc (per seed) ===")
    for s in seeds:
        for cond, ci in raw["seeds"][s]["bootstrap"].items():
            print(f"seed {s} {cond:20s} mean={ci['mean']:.4f} CI=[{ci['lower']:.4f}, {ci['upper']:.4f}] n={ci['n']}")


def failure_examples():
    print("\n=== FAILURE ANALYSIS (seed 1, clean test, top-10 high-confidence errors) ===")
    for f in raw["seeds"]["1"]["failure_analysis"]:
        print(f)


if __name__ == "__main__":
    main_results_table()
    seen_vs_unseen_table()
    ablation_table()
    bootstrap_table()
    failure_examples()
