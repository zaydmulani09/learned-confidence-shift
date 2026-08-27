import copy

import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score


class LearnedConfidence(nn.Module):
    """168 -> Linear(128) -> LayerNorm -> ReLU -> Dropout(0.2) -> Linear(64)
    -> ReLU -> Linear(1). Outputs a raw logit; apply sigmoid only at
    inference time to get a probability."""

    def __init__(self, in_dim: int = 168, hidden1: int = 128, hidden2: int = 64, dropout: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden1),
            nn.LayerNorm(hidden1),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden1, hidden2),
            nn.ReLU(),
            nn.Linear(hidden2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)

    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            return torch.sigmoid(self.forward(x))


def train_confidence_model(train_x, train_y, val_x, val_y, cfg, in_dim: int = 168):
    """Train LearnedConfidence with weighted BCEWithLogitsLoss, early
    stopping on validation AUROC computed ONLY on the supplied
    (allowed, seen-shift) validation split. Returns (model, history)."""
    model = LearnedConfidence(
        in_dim=in_dim,
        hidden1=cfg["hidden1"],
        hidden2=cfg["hidden2"],
        dropout=cfg["dropout"],
    )

    n_pos = train_y.sum().item()
    n_neg = (train_y.numel() - n_pos)
    pos_weight = torch.tensor(n_neg / max(n_pos, 1.0))
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg.get("weight_decay", 0.0))

    best_val_auroc = -1.0
    best_state = copy.deepcopy(model.state_dict())
    epochs_no_improve = 0
    history = []

    n = train_x.shape[0]
    batch_size = cfg["batch_size"]

    for epoch in range(cfg["epochs"]):
        model.train()
        perm = torch.randperm(n)
        epoch_loss = 0.0
        for start in range(0, n, batch_size):
            idx = perm[start:start + batch_size]
            xb, yb = train_x[idx], train_y[idx]
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * xb.shape[0]
        epoch_loss /= n

        model.eval()
        with torch.no_grad():
            val_logits = model(val_x)
            val_probs = torch.sigmoid(val_logits).numpy()
        val_labels = val_y.numpy()
        if val_labels.min() == val_labels.max():
            val_auroc = float("nan")
        else:
            val_auroc = roc_auc_score(val_labels, val_probs)

        history.append({"epoch": epoch, "train_loss": epoch_loss, "val_auroc": val_auroc})

        if val_auroc == val_auroc and val_auroc > best_val_auroc:  # NaN-safe check
            best_val_auroc = val_auroc
            best_state = copy.deepcopy(model.state_dict())
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= cfg["patience"]:
                break

    model.load_state_dict(best_state)
    model.eval()
    return model, history, best_val_auroc
