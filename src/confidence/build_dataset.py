"""Builds the confidence-training feature/label dataset from ONLY allowed
data: clean MNIST classifier-validation split + seen shifts (gaussian
noise, rotation, blur) applied to that same split. Held-out shifts
(contrast, occlusion, fashion-mnist) never appear here."""
import torch

from src.confidence.features import compute_features
from src.data.shifts import apply_shift


def build_confidence_pool(model, val_x, val_y, shift_cfg, n_mc_passes, seed):
    """Returns (features [M,168], labels [M] correctness) for clean val +
    all seen shift x severity combinations, all drawn from the classifier's
    own validation split (never test, never held-out shifts)."""
    model.eval()
    all_feats = []
    all_labels = []

    def add_condition(images, labels, shift_seed):
        feats = compute_features(model, images, n_mc_passes=n_mc_passes)
        with torch.no_grad():
            preds = model(images).argmax(dim=1)
        correct = (preds == labels).float()
        all_feats.append(feats)
        all_labels.append(correct)

    # clean
    add_condition(val_x, val_y, seed)

    # seen shifts
    for shift_name, shift_spec in shift_cfg["seen"].items():
        for severity in shift_spec["severities"]:
            shifted = apply_shift(shift_name, val_x, severity, seed=seed)
            add_condition(shifted, val_y, seed)

    return torch.cat(all_feats, dim=0), torch.cat(all_labels, dim=0)
