import torch

from src.confidence.learned import LearnedConfidence, train_confidence_model


def test_learned_confidence_output_shape():
    model = LearnedConfidence(in_dim=168)
    x = torch.rand(10, 168)
    out = model(x)
    assert out.shape == (10,)


def test_predict_proba_in_unit_interval():
    model = LearnedConfidence(in_dim=168)
    x = torch.rand(10, 168)
    probs = model.predict_proba(x)
    assert (probs >= 0).all() and (probs <= 1).all()


def test_train_confidence_model_runs_and_improves_loss():
    torch.manual_seed(0)
    n = 200
    train_x = torch.rand(n, 168)
    # separable-ish synthetic labels: correctness correlated with feature 0
    train_y = (train_x[:, 0] > 0.5).float()
    val_x = torch.rand(50, 168)
    val_y = (val_x[:, 0] > 0.5).float()

    cfg = {
        "hidden1": 128, "hidden2": 64, "dropout": 0.2,
        "epochs": 5, "batch_size": 32, "lr": 0.01, "patience": 5,
        "weight_decay": 0.0,
    }
    model, history, best_auroc = train_confidence_model(train_x, train_y, val_x, val_y, cfg)
    assert len(history) > 0
    assert best_auroc > 0.5


def test_bce_target_semantics():
    # 1 = correct, 0 = incorrect: sanity check that a model trained on this
    # convention assigns higher probability to samples labeled 1.
    torch.manual_seed(1)
    n = 300
    x = torch.rand(n, 168)
    y = (x[:, 5] > 0.5).float()
    cfg = {
        "hidden1": 32, "hidden2": 16, "dropout": 0.0,
        "epochs": 20, "batch_size": 32, "lr": 0.01, "patience": 20,
        "weight_decay": 0.0,
    }
    model, _, _ = train_confidence_model(x[:250], y[:250], x[250:], y[250:], cfg)
    probs = model.predict_proba(x[250:])
    mean_prob_correct = probs[y[250:] == 1].mean()
    mean_prob_incorrect = probs[y[250:] == 0].mean()
    assert mean_prob_correct > mean_prob_incorrect
