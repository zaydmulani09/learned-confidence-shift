import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.confidence.features import ABLATION_SLICES, STAT_COLUMN, compute_features, select_ablation_features
from src.confidence.learned import LearnedConfidence
from src.confidence.temperature import fit_temperature
from src.data.datasets import (
    dataset_to_tensors,
    load_fashion_mnist_test,
    load_mnist_test,
    load_mnist_train_full,
    split_train_val,
)
from src.evaluation.bootstrap import bootstrap_ci
from src.evaluation.conditions import build_eval_conditions, build_seen_shift_conditions
from src.evaluation.metrics import (
    accuracy,
    brier_score,
    error_auprc,
    error_auroc,
    expected_calibration_error,
)
from src.evaluation.ood import fpr_at_95_tpr, ood_auprc, ood_auroc
from src.evaluation.selective import aurc, eaurc
from src.models.classifier import SmallCNN
from src.utils.seed import set_seed

METHODS = ["msp", "temp_msp", "entropy", "mc_dropout", "learned"]


def compute_condition_features(model, images, labels, mc_passes, batch_size=1000):
    """One batched pass computing the full 168-dim feature tensor and
    classifier correctness for a condition. Reused for all baseline
    methods, the full learned model, and every ablation subset, so the
    (expensive) MC-Dropout forward passes only happen once per condition."""
    all_feats = []
    all_correct = []
    for start in range(0, images.shape[0], batch_size):
        batch_x = images[start:start + batch_size]
        batch_y = labels[start:start + batch_size]
        feats = compute_features(model, batch_x, n_mc_passes=mc_passes)
        with torch.no_grad():
            preds = model(batch_x).argmax(dim=1)
        all_correct.append((preds == batch_y).float().numpy())
        all_feats.append(feats)
    return torch.cat(all_feats, dim=0), np.concatenate(all_correct)


def method_confidences(feats: torch.Tensor, T: float, conf_model) -> dict:
    """Confidence score (higher = more confident) for each method, given
    a precomputed feature tensor."""
    logits = feats[:, 128:138]
    msp = feats[:, STAT_COLUMN["msp"]].numpy()
    norm_entropy = feats[:, STAT_COLUMN["normalized_entropy"]].numpy()
    mc_msp = feats[:, STAT_COLUMN["mc_msp"]].numpy()

    with torch.no_grad():
        temp_probs = F.softmax(logits / T, dim=-1)
        temp_msp = temp_probs.max(dim=-1).values.numpy()
        learned = conf_model.predict_proba(feats).numpy()

    entropy_conf = 1.0 - norm_entropy  # higher = more confident (lower entropy)

    return {
        "msp": msp,
        "temp_msp": temp_msp,
        "entropy": entropy_conf,
        "mc_dropout": mc_msp,
        "learned": learned,
    }


def compute_all_metrics(confidences: np.ndarray, correct: np.ndarray) -> dict:
    return {
        "accuracy": accuracy(correct),
        "ece": expected_calibration_error(confidences, correct),
        "brier": brier_score(confidences, correct),
        "error_auroc": error_auroc(confidences, correct),
        "error_auprc": error_auprc(confidences, correct),
        "aurc": aurc(confidences, correct),
        "eaurc": eaurc(confidences, correct),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--ablations", action="store_true")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    ckpt_dir = ROOT / "results" / "checkpoints"
    metrics_dir = ROOT / "results" / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)

    full_train = load_mnist_train_full()
    test_ds = load_mnist_test()
    test_x, test_y = dataset_to_tensors(test_ds)
    fmnist_ds = load_fashion_mnist_test()
    fmnist_x, fmnist_y = dataset_to_tensors(fmnist_ds)

    mc_passes = cfg["mc_dropout"]["n_passes"]
    T_cfg = cfg["temperature_scaling"]

    raw_results = {"seeds": {}}
    ablation_names = list(ABLATION_SLICES.keys()) if args.ablations else ["full"]

    for seed in cfg["seed_list"]:
        set_seed(seed)
        print(f"=== seed {seed} ===")

        model = SmallCNN()
        model.load_state_dict(torch.load(ckpt_dir / f"classifier_seed{seed}.pt", map_location="cpu"))
        model.eval()

        _, val_ds = split_train_val(full_train, cfg["classifier"]["val_size"], seed)
        val_x, val_y = dataset_to_tensors(val_ds)

        # Temperature scaling: fit on classifier's own clean validation logits only.
        with torch.no_grad():
            val_logits = model(val_x)
        T = fit_temperature(val_logits, val_y, max_iter=T_cfg["max_iter"], lr=T_cfg["lr"])
        print(f"[seed {seed}] fitted temperature T={T:.4f}")

        conf_models = {}
        for ablation_name in ablation_names:
            suffix = "" if ablation_name == "full" else f"_{ablation_name}"
            in_dim = sum(s.stop - s.start for s in ABLATION_SLICES[ablation_name])
            cm = LearnedConfidence(in_dim=in_dim, hidden1=cfg["confidence"]["hidden1"],
                                    hidden2=cfg["confidence"]["hidden2"], dropout=cfg["confidence"]["dropout"])
            cm.load_state_dict(torch.load(ckpt_dir / f"confidence_seed{seed}{suffix}.pt", map_location="cpu"))
            cm.eval()
            conf_models[ablation_name] = cm

        # Locked eval conditions: clean, contrast, occlusion, fashion-mnist
        eval_conditions = build_eval_conditions(test_x, test_y, fmnist_x, fmnist_y, cfg["shifts"], seed)
        # Seen-shift conditions for generalization comparison (on classifier val split)
        seen_conditions = build_seen_shift_conditions(val_x, val_y, cfg["shifts"], seed)

        seed_result = {"temperature": T, "conditions": {}, "seen_conditions": {}, "ablations": {}}

        clean_conf = None
        condition_conf_cache = {}  # name -> {method: conf array}, correct array
        for cond in eval_conditions:
            print(f"[seed {seed}] evaluating condition: {cond['name']} (n={cond['images'].shape[0]})")
            feats, correct = compute_condition_features(model, cond["images"], cond["labels"], mc_passes)
            conf = method_confidences(feats, T, conf_models["full"])
            condition_conf_cache[cond["name"]] = {"conf": conf, "correct": correct, "feats": feats}
            if cond["name"] == "clean":
                clean_conf = conf

            cond_out = {"is_ood": cond["is_ood"], "n": int(len(correct)), "methods": {}}
            for m in METHODS:
                m_metrics = compute_all_metrics(conf[m], correct)
                if cond["is_ood"]:
                    m_metrics["ood_auroc"] = ood_auroc(clean_conf[m], conf[m])
                    m_metrics["ood_auprc"] = ood_auprc(clean_conf[m], conf[m])
                    m_metrics["fpr_at_95_tpr"] = fpr_at_95_tpr(clean_conf[m], conf[m])
                cond_out["methods"][m] = m_metrics
            seed_result["conditions"][cond["name"]] = cond_out

            if args.ablations:
                for ablation_name in ablation_names:
                    if ablation_name == "full":
                        continue
                    sub_feats = select_ablation_features(feats, ablation_name)
                    with torch.no_grad():
                        probs = conf_models[ablation_name].predict_proba(sub_feats).numpy()
                    seed_result["ablations"].setdefault(ablation_name, {})[cond["name"]] = compute_all_metrics(probs, correct)
                seed_result["ablations"].setdefault("full", {})[cond["name"]] = compute_all_metrics(conf["learned"], correct)

        for cond in seen_conditions:
            print(f"[seed {seed}] evaluating SEEN condition: {cond['name']} (n={cond['images'].shape[0]})")
            feats, correct = compute_condition_features(model, cond["images"], cond["labels"], mc_passes)
            conf = method_confidences(feats, T, conf_models["full"])
            cond_out = {"n": int(len(correct)), "methods": {}}
            for m in METHODS:
                cond_out["methods"][m] = compute_all_metrics(conf[m], correct)
            seed_result["seen_conditions"][cond["name"]] = cond_out

        # Bootstrap CIs for error_auroc on clean + each unseen (non-OOD) condition, learned method
        seed_result["bootstrap"] = {}
        for cond in eval_conditions:
            if cond["is_ood"]:
                continue
            cached = condition_conf_cache[cond["name"]]
            ci = bootstrap_ci(error_auroc, cached["conf"]["learned"], cached["correct"],
                               n_resamples=cfg["bootstrap"]["n_resamples"], ci=cfg["bootstrap"]["ci"], seed=seed)
            seed_result["bootstrap"][cond["name"]] = ci

        # Failure analysis on clean test: incorrect predictions with highest learned confidence
        clean_cached = condition_conf_cache["clean"]
        with torch.no_grad():
            preds = model(test_x).argmax(dim=1).numpy()
        incorrect_mask = (preds != test_y.numpy())
        conf = clean_cached["conf"]

        incorrect_idx = np.where(incorrect_mask)[0]
        order = incorrect_idx[np.argsort(-conf["learned"][incorrect_idx])][:10]
        failures = []
        for idx in order:
            failures.append({
                "index": int(idx),
                "true_label": int(test_y[idx].item()),
                "predicted_label": int(preds[idx]),
                "msp": float(conf["msp"][idx]),
                "temp_scaled_msp": float(conf["temp_msp"][idx]),
                "entropy_confidence": float(conf["entropy"][idx]),
                "mc_dropout_confidence": float(conf["mc_dropout"][idx]),
                "learned_confidence": float(conf["learned"][idx]),
            })
        seed_result["failure_analysis"] = failures

        raw_results["seeds"][str(seed)] = seed_result

        with open(metrics_dir / "milestone3_raw.json", "w") as f:
            json.dump(raw_results, f, indent=2)
        print(f"[seed {seed}] saved intermediate results")

    with open(metrics_dir / "milestone3_raw.json", "w") as f:
        json.dump(raw_results, f, indent=2)
    print("Benchmark complete. Results saved to results/metrics/milestone3_raw.json")


if __name__ == "__main__":
    main()
