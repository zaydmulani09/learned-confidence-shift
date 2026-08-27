import torch

from src.confidence.features import FEATURE_DIM, compute_features
from src.models.classifier import SmallCNN


def test_feature_dim_is_168():
    assert FEATURE_DIM == 168


def test_compute_features_shape():
    torch.manual_seed(0)
    model = SmallCNN()
    model.eval()
    images = torch.rand(16, 1, 28, 28)
    feats = compute_features(model, images, n_mc_passes=3)
    assert feats.shape == (16, 168)


def test_compute_features_no_nan_inf():
    torch.manual_seed(0)
    model = SmallCNN()
    model.eval()
    images = torch.rand(8, 1, 28, 28)
    feats = compute_features(model, images, n_mc_passes=3)
    assert torch.isfinite(feats).all()


def test_model_restored_to_original_mode():
    torch.manual_seed(0)
    model = SmallCNN()
    model.eval()
    images = torch.rand(4, 1, 28, 28)
    compute_features(model, images, n_mc_passes=2)
    assert model.training is False

    model.train()
    compute_features(model, images, n_mc_passes=2)
    assert model.training is True
