import argparse
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.datasets import dataset_to_tensors, load_mnist_test, load_mnist_train_full, split_train_val
from src.models.classifier import SmallCNN
from src.utils.seed import set_seed


def train_one_seed(seed: int, cfg: dict, full_train):
    set_seed(seed)

    train_ds, val_ds = split_train_val(full_train, cfg["classifier"]["val_size"], seed)
    train_x, train_y = dataset_to_tensors(train_ds)
    val_x, val_y = dataset_to_tensors(val_ds)

    model = SmallCNN()
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["classifier"]["lr"])
    criterion = nn.CrossEntropyLoss()

    batch_size = cfg["classifier"]["batch_size"]
    n = train_x.shape[0]

    best_val_acc = -1.0
    best_state = None
    start_time = time.time()

    for epoch in range(cfg["classifier"]["epochs"]):
        model.train()
        perm = torch.randperm(n)
        for start in range(0, n, batch_size):
            idx = perm[start:start + batch_size]
            xb, yb = train_x[idx], train_y[idx]
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_logits = model(val_x)
            val_pred = val_logits.argmax(dim=1)
            val_acc = (val_pred == val_y).float().mean().item()

        print(f"[seed {seed}] epoch {epoch + 1}/{cfg['classifier']['epochs']} val_acc={val_acc:.4f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

    training_time = time.time() - start_time
    final_val_acc = val_acc

    model.load_state_dict(best_state)
    model.eval()

    return {
        "model": model,
        "seed": seed,
        "training_time_sec": training_time,
        "best_val_acc": best_val_acc,
        "final_val_acc": final_val_acc,
        "param_count": model.count_parameters(),
        "val_indices": val_ds.indices,
        "train_indices": train_ds.indices,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    ckpt_dir = ROOT / "results" / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir = ROOT / "results" / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)

    full_train = load_mnist_train_full()
    test_ds = load_mnist_test()
    test_x, test_y = dataset_to_tensors(test_ds)

    all_results = []
    for seed in cfg["seed_list"]:
        result = train_one_seed(seed, cfg, full_train)
        torch.save(result["model"].state_dict(), ckpt_dir / f"classifier_seed{seed}.pt")
        with open(ckpt_dir / f"classifier_seed{seed}_split.json", "w") as f:
            json.dump({"val_indices": result["val_indices"], "train_indices": result["train_indices"]}, f)

        # Test accuracy recorded here for reporting ONLY, never used for
        # checkpoint selection (selection already happened using val_acc above).
        model = result["model"]
        model.eval()
        with torch.no_grad():
            test_pred = model(test_x).argmax(dim=1)
            test_acc = (test_pred == test_y).float().mean().item()

        record = {
            "seed": seed,
            "training_time_sec": result["training_time_sec"],
            "best_val_acc": result["best_val_acc"],
            "final_val_acc": result["final_val_acc"],
            "test_acc": test_acc,
            "param_count": result["param_count"],
        }
        all_results.append(record)
        print(f"[seed {seed}] DONE best_val_acc={result['best_val_acc']:.4f} "
              f"test_acc={test_acc:.4f} params={result['param_count']} time={result['training_time_sec']:.1f}s")

    with open(metrics_dir / "classifier_training_results.json", "w") as f:
        json.dump(all_results, f, indent=2)

    print("Classifier training complete. Results saved to results/metrics/classifier_training_results.json")


if __name__ == "__main__":
    main()
