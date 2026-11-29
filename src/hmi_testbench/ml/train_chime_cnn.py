"""Train the chime CNN on augmented synthetic chimes and export it to ONNX.

    python -m hmi_testbench.ml.train_chime_cnn [--per-class 1000] [--epochs 6] [--seed 0] [--out DIR]

Writes ``chime_cnn.onnx`` (inference), ``chime_cnn.json`` (classes, feature
config, validation accuracy) and ``chime_cnn.pt`` (PyTorch weights).
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from hmi_testbench.acoustic.augment import CLASSES, AugmentConfig, make_example
from hmi_testbench.acoustic.cnn import DEFAULT_MODEL
from hmi_testbench.acoustic.features import MelConfig, log_mel


class ChimeCNN(nn.Module):
    """Three conv blocks, then a coarse (4 frequency x 7 time) grid so both pitch
    and pulse pattern reach the classifier head."""

    def __init__(self, n_classes: int):
        super().__init__()

        def block(c_in: int, c_out: int) -> nn.Sequential:
            return nn.Sequential(nn.Conv2d(c_in, c_out, 3, padding=1), nn.BatchNorm2d(c_out), nn.ReLU(), nn.MaxPool2d(2))

        self.features = nn.Sequential(block(1, 16), block(16, 32), block(32, 48), nn.AdaptiveAvgPool2d((4, 7)))
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(0.3), nn.Linear(48 * 4 * 7, 64), nn.ReLU(), nn.Linear(64, n_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x))


def build_dataset(per_class: int, rng: np.random.Generator, aug: AugmentConfig, mel: MelConfig) -> tuple[np.ndarray, np.ndarray]:
    labels = np.repeat(np.arange(len(CLASSES)), per_class)
    x = np.stack([log_mel(make_example(CLASSES[k], rng, aug, mel), mel) for k in labels])[:, None]
    return x.astype(np.float32), labels.astype(np.int64)


def _accuracy(model: nn.Module, x: np.ndarray, y: np.ndarray) -> float:
    model.eval()
    with torch.no_grad():
        pred = model(torch.from_numpy(x)).argmax(dim=1).numpy()
    return float((pred == y).mean())


def train(
    per_class: int = 1000,
    epochs: int = 6,
    seed: int = 0,
    batch_size: int = 64,
    lr: float = 2e-3,
    aug: AugmentConfig = AugmentConfig(),
    mel: MelConfig = MelConfig(),
    log=print,
) -> tuple[ChimeCNN, float]:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    x_train, y_train = build_dataset(per_class, rng, aug, mel)
    x_val, y_val = build_dataset(max(per_class // 5, 4), rng, aug, mel)
    log(f"dataset: {len(y_train)} train / {len(y_val)} val windows ({time.perf_counter() - t0:.0f} s)")

    model = ChimeCNN(len(CLASSES))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=lr, total_steps=epochs * int(np.ceil(len(y_train) / batch_size))
    )
    loss_fn = nn.CrossEntropyLoss()
    xt, yt = torch.from_numpy(x_train), torch.from_numpy(y_train)
    for epoch in range(1, epochs + 1):
        model.train()
        order = torch.randperm(len(yt))
        total = 0.0
        for i in range(0, len(order), batch_size):
            idx = order[i : i + batch_size]
            optimizer.zero_grad()
            loss = loss_fn(model(xt[idx]), yt[idx])
            loss.backward()
            optimizer.step()
            scheduler.step()
            total += loss.item() * len(idx)
        val_acc = _accuracy(model, x_val, y_val)
        log(f"epoch {epoch:2d}  loss {total / len(yt):.3f}  val acc {val_acc:.3f}  ({time.perf_counter() - t0:.0f} s)")
    return model.eval(), val_acc


def export(model: ChimeCNN, out: Path, mel: MelConfig, info: dict) -> Path:
    """Write ONNX model, JSON sidecar and PyTorch weights next to each other."""
    out.parent.mkdir(parents=True, exist_ok=True)
    example = torch.zeros(1, 1, mel.n_mels, mel.frames)
    torch.onnx.export(
        model, (example,), str(out), input_names=["log_mel"], output_names=["logits"],
        dynamic_shapes=({0: torch.export.Dim("batch")},), dynamo=True, external_data=False, verbose=False,
    )
    out.with_suffix(".json").write_text(
        json.dumps({"classes": list(CLASSES), "mel": mel.to_dict(), **info}, indent=2), encoding="utf-8"
    )
    torch.save(model.state_dict(), out.with_suffix(".pt"))
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--per-class", type=int, default=1000)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=DEFAULT_MODEL)
    args = parser.parse_args(argv)
    start = time.perf_counter()
    model, val_acc = train(args.per_class, args.epochs, args.seed)
    info = {"val_accuracy": round(val_acc, 4), "per_class": args.per_class, "epochs": args.epochs, "seed": args.seed,
            "train_seconds": round(time.perf_counter() - start, 1)}
    print(f"exported {export(model, args.out, MelConfig(), info)} ({info['train_seconds']} s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
