"""
Три підходи розпізнавання з єдиним інтерфейсом:
    statistical — порогові правила ЛР2 (artifacts/statistical_rules.json);
    ml          — Pipeline StandardScaler + LogisticRegression з ЛР3 (artifacts/ml_model.joblib);
    mlp         — MLP 12-32-16-3 з ЛР4, PyTorch (artifacts/mlp_state_dict.pt + mlp_scaler.joblib).
Моделі лише застосовуються: fit / fit_transform у сервісі не викликаються, масштабування — один раз.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import numpy as np
import torch
from torch import nn

from .preprocessing import ML_FEATURES, ml_features, rule_features

METHODS = ["statistical", "ml", "mlp"]


class ActivityMLP(nn.Module):
    """Та сама архітектура, що й у ЛР4: 12 -> 32 ReLU -> 16 ReLU -> K logits."""
    def __init__(self, n_features=12, n_classes=3, h1=32, h2=16):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_features, h1), nn.ReLU(), nn.Linear(h1, h2), nn.ReLU(), nn.Linear(h2, n_classes))

    def forward(self, x):
        return self.net(x)


class StatisticalPredictor:
    name = "statistical"

    def __init__(self, art: Path):
        self.cfg = json.loads((art / "statistical_rules.json").read_text(encoding="utf-8"))
        self.T = self.cfg["thresholds"]
        self.version = "rules-lab2-v1 (вікно %.0f с; %s)" % (self.cfg["window_s"], ", ".join(f"{k}={v}" for k, v in self.T.items()))

    def prepare(self, block):
        return rule_features(block)

    def predict_one(self, f: dict):
        if not f["valid"]:
            return "invalid_input", None
        rest = [f[x] >= self.T[f"rest:{x}"] for x in self.cfg["rest_features"]]
        if not any(rest):
            return "stand", None
        if not all(rest):
            return "unknown", None
        fast = [f[x] >= self.T[f"move:{x}"] for x in self.cfg["move_features"]]
        if all(fast):
            return "run", None
        if not any(fast):
            return "walk", None
        return "unknown", None                        # оцінок класів немає -> null


class MLPredictor:
    name = "ml"

    def __init__(self, art: Path):
        self.model = joblib.load(art / "ml_model.joblib")
        self.meta = json.loads((art / "ml_meta.json").read_text(encoding="utf-8"))
        assert self.meta["feature_order"] == ML_FEATURES
        self.classes = list(self.model.classes_)
        self.version = f"lab3-logreg-C{self.meta['params'].split('=')[1]}"

    def prepare(self, block):
        return ml_features(block)

    def predict_batch(self, X: np.ndarray):
        proba = self.model.predict_proba(X)
        return [self.classes[i] for i in proba.argmax(1)], proba

    def predict_one(self, x):
        labels, proba = self.predict_batch(x[None, :])
        return labels[0], {c: float(p) for c, p in zip(self.classes, proba[0])}


class MLPPredictor:
    name = "mlp"

    def __init__(self, art: Path):
        self.meta = json.loads((art / "mlp_meta.json").read_text(encoding="utf-8"))
        a = self.meta["architecture"]
        self.model = ActivityMLP(a["n_features"], a["n_classes"], *a["hidden"])
        self.model.load_state_dict(torch.load(art / "mlp_state_dict.pt", weights_only=True))
        self.model.eval()                              # inference без оновлення ваг
        self.scaler = joblib.load(art / "mlp_scaler.joblib")
        assert self.meta["feature_order"] == ML_FEATURES
        self.classes = self.meta["classes"]
        self.version = f"lab4-mlp-12-32-16-3-epoch{self.meta['training']['best_epoch']}"

    def prepare(self, block):
        return ml_features(block)

    def predict_batch(self, X: np.ndarray):
        with torch.no_grad():
            logits = self.model(torch.tensor(self.scaler.transform(X), dtype=torch.float32))
            proba = torch.softmax(logits, 1).numpy()
        return [self.classes[i] for i in proba.argmax(1)], proba

    def predict_one(self, x):
        labels, proba = self.predict_batch(x[None, :])
        return labels[0], {c: float(p) for c, p in zip(self.classes, proba[0])}


def load_all(art: Path) -> tuple[dict, dict]:
    """Завантажує всі доступні підходи. Помилку завантаження фіксує, щоб повернути 503 для цього підходу."""
    preds, errors = {}, {}
    for cls in (StatisticalPredictor, MLPredictor, MLPPredictor):
        try:
            p = cls(art)
            preds[p.name] = p
        except Exception as e:  # noqa: BLE001
            errors[cls.name] = f"{type(e).__name__}: {e}"
    return preds, errors


def run_method(pred, blocks: list[dict]) -> list[dict]:
    """Прогноз для кожного вікна; processing_ms = підготовка входу підходу + прогноз (без читання CSV і HTTP)."""
    out = []
    for b in blocks:
        t0 = time.perf_counter()
        x = pred.prepare(b)
        label, scores = pred.predict_one(x)
        out.append(dict(method=pred.name, predicted_label=label, model_version=pred.version,
                        processing_ms=round((time.perf_counter() - t0) * 1000, 4), scores=scores))
    return out
