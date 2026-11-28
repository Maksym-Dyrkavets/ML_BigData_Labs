"""Метрики якості та однакове вимірювання часу для трьох підходів."""
from __future__ import annotations

import platform
import time

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support

PRED_LABELS_EXTRA = ["unknown", "invalid_input"]


def metrics(y_true: list[str], y_pred: list[str], classes: list[str]) -> dict:
    """accuracy, macro-F1, precision/recall/F1/support кожного класу, матриця помилок (рядки — справжній клас)."""
    cols = classes + PRED_LABELS_EXTRA
    pr, rc, f1, sup = precision_recall_fscore_support(y_true, y_pred, labels=classes, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=cols)[: len(classes)]
    return {
        "n_windows": len(y_true),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=classes, average="macro", zero_division=0)),
        "per_class": {c: {"precision": float(p), "recall": float(r), "f1": float(f), "support": int(s)}
                      for c, p, r, f, s in zip(classes, pr, rc, f1, sup)},
        "confusion_matrix": {"rows_true": classes, "cols_pred": cols, "values": cm.tolist()},
        "classes_without_predictions": [c for c in classes if c not in set(y_pred)],
        "classes_without_examples": [c for c in classes if c not in set(y_true)],
    }


def benchmark(pred, blocks: list[dict], reps: int = 10) -> dict:
    """Прогрів, потім reps проходів по тому самому пакету вікон; медіана часу проходу / кількість вікон (мс/вікно).

    Межі вимірювання: підготовка входу підходу (ознаки) + прогноз для вже сформованих вікон;
    без завантаження моделі, читання CSV, HTTP, графіків і метрик.
    """
    def one_pass():
        for b in blocks:
            pred.predict_one(pred.prepare(b))
    one_pass()                                            # прогрів
    times = []
    for _ in range(reps):
        t0 = time.perf_counter(); one_pass(); times.append(time.perf_counter() - t0)
    return {"median_ms_per_window": float(np.median(times) / len(blocks) * 1000), "batch_windows": len(blocks),
            "reps": reps, "device": "CPU", "processor": platform.processor() or platform.machine()}
