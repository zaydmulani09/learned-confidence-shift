import argparse
import json
import sys
from pathlib import Path

import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.confidence.build_dataset import build_confidence_pool
from src.confidence.features import ABLATION_SLICES, select_ablation_features
from src.confidence.learned import train_confidence_model
from src.data.datasets import dataset_to_tensors, load_mnist_train_full, split_train_val
from src.models.classifier import SmallCNN
from src.utils.seed import set_seed


def get_classifier_val_split(seed, cfg, full_train):
    """Reconstruct the exact validation split used during classifier
    training for this seed (same seeded permutation)."""
    _, val_ds = split_train_val(full_train, cfg["classifier"]["val_size"], seed)
    return dataset_to_tensors(val_ds)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--ablations", action="store_true",
                         help="Also train ablation feature-subset confidence models")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    ckpt_dir = ROOT / "results" / "checkpoints"
    metrics_dir = ROOT / "results" / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)

    full_train = load_mnist_train_full()

    ablation_names = list(ABLATION_SLICES.keys()) if args.ablations else ["full"]

    all_records = []
    for seed in cfg["seed_list"]:
        set_seed(seed)

        model = SmallCNN()
        model.load_state_dict(torch.load(ckpt_dir / f"classifier_seed{seed}.pt", map_location="cpu"))
        model.eval()
        for p in model.parameters():
            p.requires_grad = False

        val_x, val_y = get_classifier_val_split(seed, cfg, full_train)

        print(f"[seed {seed}] building confidence pool (clean + seen shifts) from "
              f"{val_x.shape[0]} classifier-validation images...")
        pool_feats, pool_labels = build_confidence_pool(
            model, val_x, val_y, cfg["shifts"], cfg["mc_dropout"]["n_passes"], seed
        )
        print(f"[seed {seed}] confidence pool size: {pool_feats.shape[0]} "
              f"(pos={int(pool_labels.sum().item())}, neg={int((1 - pool_labels).sum().item())})")

        # Split the confidence pool (itself built only from allowed data)
        # into a confidence-train / confidence-val split, used ONLY for
        # early stopping of the confidence model. Held-out shifts never enter here.
        g = torch.Generator().manual_seed(seed)
        n = pool_feats.shape[0]
        perm = torch.randperm(n, generator=g)
        val_frac = cfg["confidence"]["val_fraction"]
        n_val = int(n * val_frac)
        val_idx = perm[:n_val]
        train_idx = perm[n_val:]

        for ablation_name in ablation_names:
            sub_feats = select_ablation_features(pool_feats, ablation_name)
            in_dim = sub_feats.shape[1]

            train_x_conf = sub_feats[train_idx]
            train_y_conf = pool_labels[train_idx]
            val_x_conf = sub_feats[val_idx]
            val_y_conf = pool_labels[val_idx]

            print(f"[seed {seed}][{ablation_name}] training confidence model "
                  f"(in_dim={in_dim}, train={train_x_conf.shape[0]}, val={val_x_conf.shape[0]})...")
            conf_model, history, best_val_auroc = train_confidence_model(
                train_x_conf, train_y_conf, val_x_conf, val_y_conf, cfg["confidence"], in_dim=in_dim
            )

            suffix = "" if ablation_name == "full" else f"_{ablation_name}"
            torch.save(conf_model.state_dict(), ckpt_dir / f"confidence_seed{seed}{suffix}.pt")

            record = {
                "seed": seed,
                "ablation": ablation_name,
                "in_dim": in_dim,
                "pool_size": int(n),
                "confidence_train_size": int(train_x_conf.shape[0]),
                "confidence_val_size": int(val_x_conf.shape[0]),
                "best_val_auroc": best_val_auroc,
                "epochs_trained": len(history),
            }
            all_records.append(record)
            print(f"[seed {seed}][{ablation_name}] DONE best_val_auroc={best_val_auroc:.4f} "
                  f"epochs={len(history)}")

    with open(metrics_dir / "confidence_training_results.json", "w") as f:
        json.dump(all_records, f, indent=2)

    print("Confidence training complete. Results saved to results/metrics/confidence_training_results.json")


if __name__ == "__main__":
    main()
