"""Defines the locked evaluation conditions: clean MNIST test, contrast
(all severities), occlusion (all severities), and Fashion-MNIST OOD.
None of this data may be used for training or model selection."""
from src.data.shifts import apply_shift


def build_eval_conditions(test_x, test_y, fmnist_x, fmnist_y, shift_cfg, seed):
    conditions = []
    conditions.append({"name": "clean", "images": test_x, "labels": test_y, "is_ood": False})

    for shift_name, shift_spec in shift_cfg["unseen"].items():
        for severity in shift_spec["severities"]:
            shifted = apply_shift(shift_name, test_x, severity, seed=seed)
            conditions.append({
                "name": f"{shift_name}_sev{severity}",
                "shift_type": shift_name,
                "severity": severity,
                "images": shifted,
                "labels": test_y,
                "is_ood": False,
            })

    conditions.append({
        "name": "fashion_mnist_ood", "images": fmnist_x, "labels": fmnist_y, "is_ood": True,
    })

    return conditions


def build_seen_shift_conditions(val_x, val_y, shift_cfg, seed):
    """Seen-shift conditions (same shift TYPES used in confidence training),
    but evaluated here on the classifier's own validation split at each
    configured severity, for the seen-vs-unseen generalization comparison."""
    conditions = []
    for shift_name, shift_spec in shift_cfg["seen"].items():
        for severity in shift_spec["severities"]:
            shifted = apply_shift(shift_name, val_x, severity, seed=seed)
            conditions.append({
                "name": f"{shift_name}_sev{severity}",
                "shift_type": shift_name,
                "severity": severity,
                "images": shifted,
                "labels": val_y,
                "is_ood": False,
            })
    return conditions
