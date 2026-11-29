"""CNN training + ONNX export (runs only where the optional ML requirements are installed)."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("onnxscript")

from hmi_testbench.acoustic.augment import CLASSES, AugmentConfig  # noqa: E402
from hmi_testbench.acoustic.cnn import CnnChimeClassifier  # noqa: E402
from hmi_testbench.acoustic.features import MelConfig  # noqa: E402
from hmi_testbench.ml.train_chime_cnn import ChimeCNN, build_dataset, export, train  # noqa: E402


def test_model_output_shape():
    mel = MelConfig()
    logits = ChimeCNN(len(CLASSES))(torch.zeros(3, 1, mel.n_mels, mel.frames))
    assert logits.shape == (3, len(CLASSES))


def test_training_is_seeded_and_learns(tmp_path):
    logs = []
    model, val_acc = train(per_class=150, epochs=4, seed=1, log=logs.append)
    _, val_acc_again = train(per_class=150, epochs=4, seed=1, log=lambda _: None)
    assert val_acc == val_acc_again
    assert val_acc > 0.8  # chance is 0.2
    assert len(logs) == 5


def test_onnx_export_matches_torch(tmp_path):
    mel = MelConfig()
    model, _ = train(per_class=10, epochs=1, seed=2, log=lambda _: None)
    path = export(model, tmp_path / "tiny.onnx", mel, {"val_accuracy": 0.0})
    assert path.with_suffix(".json").exists() and path.with_suffix(".pt").exists()

    x, _ = build_dataset(2, np.random.default_rng(0), AugmentConfig(), mel)
    with torch.no_grad():
        expected = model(torch.from_numpy(x)).numpy()
    assert CnnChimeClassifier(path).logits(x) == pytest.approx(expected, abs=1e-4)
