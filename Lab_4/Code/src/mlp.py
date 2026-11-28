"""
Лабораторна робота 4 — повнозв'язна нейронна мережа (MLP) для класифікації активності.

Архітектура: 12 ознак -> Dense 32 + ReLU -> Dense 16 + ReLU -> Dense K (logits).
Функція втрат — CrossEntropyLoss (отримує logits, softmax перед нею не додається).
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import torch
from torch import nn


class ActivityMLP(nn.Module):
    def __init__(self, n_features: int = 12, n_classes: int = 3, h1: int = 32, h2: int = 16):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_features, h1), nn.ReLU(),
            nn.Linear(h1, h2), nn.ReLU(),
            nn.Linear(h2, n_classes),          # logits
        )

    def forward(self, x):
        return self.net(x)


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def save_artifacts(model: ActivityMLP, scaler, meta: dict, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out_dir / "mlp_state_dict.pt")
    joblib.dump(scaler, out_dir / "scaler.joblib")
    (out_dir / "mlp_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")


def load_artifacts(out_dir: Path):
    """Повертає (модель у режимі eval, scaler, meta)."""
    meta = json.loads((out_dir / "mlp_meta.json").read_text(encoding="utf-8"))
    a = meta["architecture"]
    model = ActivityMLP(a["n_features"], a["n_classes"], a["hidden"][0], a["hidden"][1])
    model.load_state_dict(torch.load(out_dir / "mlp_state_dict.pt", weights_only=True))
    model.eval()
    scaler = joblib.load(out_dir / "scaler.joblib")
    return model, scaler, meta


def predict_raw(model: ActivityMLP, scaler, X_raw: np.ndarray):
    """Прогноз для НЕстандартизованих ознак: scaler застосовується рівно один раз."""
    with torch.no_grad():
        logits = model(torch.tensor(scaler.transform(X_raw), dtype=torch.float32))
        proba = torch.softmax(logits, dim=1)
    return logits.numpy(), proba.numpy(), proba.argmax(1).numpy()
