"""Checks for the shared evaluation contract and log parsing."""

import json
from pathlib import Path

import pytest

from src.evaluate import evaluate_predictions, main, read_train_history


def test_metrics_keep_class_order_and_include_absent_classes() -> None:
    labels = ["plastic", "paper", "glass"]
    truth = [0, 0, 0, 1]
    predictions = ["plastic", "paper", "paper", "paper"]
    metrics = evaluate_predictions(truth, predictions, inference_times_ms=[5, 15], class_names=labels)

    assert metrics["accuracy"] == 0.5
    assert metrics["n_samples"] == 4
    assert list(metrics["per_class"]) == labels
    assert metrics["per_class"]["glass"] == {"precision": 0, "recall": 0, "f1": 0, "support": 0}
    assert metrics["confusion_matrix"] == [[1, 2, 0], [0, 1, 0], [0, 0, 0]]
    assert metrics["precision_macro"] == pytest.approx(4 / 9)
    assert metrics["recall_macro"] == pytest.approx(4 / 9)
    assert metrics["f1_macro"] == pytest.approx(1 / 3)
    assert metrics["precision_weighted"] == pytest.approx(5 / 6)
    assert metrics["recall_weighted"] == 0.5
    assert metrics["f1_weighted"] == 0.5
    assert metrics["latency_ms_per_image"] == 10
    assert metrics["fps"] == 100


def test_train_log_accepts_decimal_accuracies_and_percentages(tmp_path: Path) -> None:
    log = tmp_path / "train.log"
    log.write_text(
        "Device: CPU\n"
        "Epoch 1/3 | train loss 1.056, acc 0.679 | val loss 0.701, acc 0.8295 | patience 0/5\n"
        "Epoch 03/03 | train loss 5.09e-1, acc 84.25% | val loss 0.422, acc 87.87%\n",
        encoding="utf-8",
    )

    epochs, history = read_train_history(log)

    assert epochs == [1, 3]
    assert history["train_loss"] == [1.056, 0.509]
    assert history["val_loss"] == [0.701, 0.422]
    assert history["train_accuracy"] == pytest.approx([0.679, 0.8425])
    assert history["val_accuracy"] == pytest.approx([0.8295, 0.8787])


def test_cli_evaluates_wrapped_checkpoint_and_plots_log(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import torch
    from PIL import Image

    from src import train_models as train

    run = tmp_path / "custom_run"
    run.mkdir()
    image = tmp_path / "paper.png"
    Image.new("RGB", (40, 32), "white").save(image)
    manifest = tmp_path / "splits.csv"
    manifest.write_text("filepath,label,split\npaper.png,paper,test\n", encoding="utf-8")
    tables = tmp_path / "tables"
    monkeypatch.setattr(train, "ROOT", tmp_path)
    monkeypatch.setattr(train, "MANIFEST", manifest)
    monkeypatch.setattr(train, "TABLES_DIR", tables)
    monkeypatch.setattr(train, "_inference_model", None)
    (run / "config.json").write_text('{"backbone":"custom_cnn"}', encoding="utf-8")
    (run / "class_names.json").write_text(json.dumps(train.CLASS_NAMES), encoding="utf-8")
    (run / "train.log").write_text(
        "Epoch 1/1 | train loss 1.20, acc 0.5 | val loss 1.10, acc 0.6\n",
        encoding="utf-8",
    )
    torch.save({"state_dict": train.build_model("custom_cnn").state_dict()}, run / "best_model.pth")

    main(["--run-dir", str(run), "--device", "cpu"])

    metrics = json.loads((tables / "custom_run_metrics.json").read_text(encoding="utf-8"))
    assert set(metrics) == {
        "model_name", "dataset_version", "split", "n_samples", "accuracy",
        "precision_macro", "recall_macro", "f1_macro", "precision_weighted",
        "recall_weighted", "f1_weighted", "per_class", "confusion_matrix",
        "latency_ms_per_image", "fps",
    }
    assert metrics["model_name"] == "custom_run"
    assert metrics["split"] == "test"
    assert metrics["dataset_version"].startswith("sha256:")
    assert metrics["n_samples"] == 1
    assert metrics["per_class"]["paper"]["support"] == 1
    assert sum(map(sum, metrics["confusion_matrix"])) == 1
    assert metrics["fps"] == pytest.approx(1000 / metrics["latency_ms_per_image"])
    assert (run / "learning_curves.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
