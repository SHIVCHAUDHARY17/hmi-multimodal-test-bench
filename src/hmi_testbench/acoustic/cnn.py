"""Learned chime classifier: small CNN on log-mel windows, run via onnxruntime.

The model is trained by ``hmi_testbench.ml.train_chime_cnn`` (PyTorch, optional
dependency) and shipped as ONNX + a JSON sidecar with the class list and the
feature configuration, so inference needs no PyTorch.
"""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import onnxruntime as ort

from hmi_testbench.acoustic.features import MelConfig, log_mel, window_at
from hmi_testbench.events import Event

DEFAULT_MODEL = Path(__file__).parent / "models" / "chime_cnn.onnx"
NO_CHIME = "none"


class CnnChimeClassifier:
    def __init__(self, model_path: Path = DEFAULT_MODEL):
        meta = json.loads(Path(model_path).with_suffix(".json").read_text(encoding="utf-8"))
        self.classes: list[str] = meta["classes"]
        self.mel = MelConfig(**meta["mel"])
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        self._session = ort.InferenceSession(str(model_path), options, providers=["CPUExecutionProvider"])
        self._input = self._session.get_inputs()[0].name

    def logits(self, features: np.ndarray) -> np.ndarray:
        """Raw model output for a (batch, 1, n_mels, frames) log-mel batch."""
        return self._session.run(None, {self._input: features.astype(np.float32)})[0]

    def predict(self, windows: list[np.ndarray]) -> list[tuple[str, float]]:
        """Class and softmax probability for each 1 s window."""
        if not windows:
            return []
        logits = self.logits(np.stack([log_mel(w, self.mel) for w in windows])[:, None])
        probs = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        return [(self.classes[i], float(p[i])) for i, p in zip(probs.argmax(axis=1), probs)]

    def relabel(self, y: np.ndarray, sr: int, events: list[Event], unknown: str) -> list[Event]:
        """Replace the label of detected chime events with the CNN prediction."""
        if sr != self.mel.sr:
            raise ValueError(f"model expects {self.mel.sr} Hz audio, got {sr} Hz")
        predictions = self.predict([window_at(y, e.onset_s, self.mel) for e in events])
        return [
            replace(e, label=unknown if label == NO_CHIME else label, confidence=prob,
                    details={**e.details, "classifier": "cnn"})
            for e, (label, prob) in zip(events, predictions)
        ]
