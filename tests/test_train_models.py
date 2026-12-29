"""Offline checks for transfer learning and checkpoint loading."""

import json
from pathlib import Path

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from torchvision.models import MobileNet_V2_Weights, MobileNetV2

from src import train_models as train


def test_mobilenet_training_only_changes_classifier(monkeypatch: pytest.MonkeyPatch) -> None:
    original = train.mobilenet_v2

    def offline_model(*, weights: MobileNet_V2_Weights | None) -> MobileNetV2:
        assert weights is MobileNet_V2_Weights.IMAGENET1K_V2
        return original(weights=None)

    monkeypatch.setattr(train, "mobilenet_v2", offline_model)
    model = train.build_model("mobilenetv2", pretrained=True)
    assert not any(p.requires_grad for p in model.features.parameters())
    before = model.classifier[1].weight.detach().clone()
    stats = model.features[0][1].running_mean.clone()
    batch = TensorDataset(torch.randn(2, 3, 64, 64), torch.tensor([0, 1]))
    train.run_epoch(
        model, DataLoader(batch, batch_size=2), nn.CrossEntropyLoss(),
        torch.device("cpu"), torch.optim.AdamW(model.classifier.parameters()),
    )
    assert not model.features.training and model.classifier.training
    assert torch.equal(stats, model.features[0][1].running_mean)
    assert not torch.equal(before, model.classifier[1].weight)


def test_resnet_training_only_changes_fc(monkeypatch: pytest.MonkeyPatch) -> None:
    original = train.resnet50

    def offline_model(*, weights):
        assert weights is train.ResNet50_Weights.IMAGENET1K_V2
        return original(weights=None)

    monkeypatch.setattr(train, "resnet50", offline_model)
    model = train.build_model("resnet50", pretrained=True)
    trainable = {name for name, p in model.named_parameters() if p.requires_grad}
    assert trainable == {"fc.weight", "fc.bias"}
    assert sum(p.numel() for p in model.fc.parameters()) == 10245

    before = model.fc.weight.detach().clone()
    stats = model.bn1.running_mean.clone()
    batch = TensorDataset(torch.randn(2, 3, 64, 64), torch.tensor([0, 1]))
    train.run_epoch(
        model, DataLoader(batch, batch_size=2), nn.CrossEntropyLoss(),
        torch.device("cpu"), torch.optim.AdamW(model.fc.parameters()),
    )
    assert model.fc.training
    assert all(not m.training for m in model.modules() if isinstance(m, nn.BatchNorm2d))
    assert torch.equal(stats, model.bn1.running_mean)
    assert not torch.equal(before, model.fc.weight)


@pytest.mark.parametrize("name", ["custom_cnn", "mobilenetv2", "resnet50"])
def test_checkpoint_round_trip(
    name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(train, "_inference_model", None)
    model = train.build_model(name).eval()
    torch.save(model.state_dict(), tmp_path / "best_model.pth")
    if name != "custom_cnn":
        (tmp_path / "config.json").write_text(json.dumps({"backbone": name}))
    loaded = train.load_model(tmp_path)
    images = torch.randn(1, 3, 64, 64)
    with torch.inference_mode():
        logits = loaded(images)
        assert logits.shape == (1, len(train.CLASS_NAMES))
        torch.testing.assert_close(logits, model(images))
