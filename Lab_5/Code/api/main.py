"""
FastAPI-сервіс розпізнавання фізичної активності (ЛР5).

Запуск з кореня проєкту:
    python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
Документація: http://127.0.0.1:8000/docs
"""
from __future__ import annotations

import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile

from core import evaluation as EV
from core import preprocessing as PP
from core.predictors import METHODS, load_all, run_method

ART = Path(__file__).resolve().parents[1] / "artifacts"


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Моделі завантажуються ОДИН раз під час запуску сервісу
    app.state.meta = json.loads((ART / "metadata.json").read_text(encoding="utf-8"))
    app.state.predictors, app.state.load_errors = load_all(ART)
    yield
    app.state.predictors = {}


app = FastAPI(title="Activity Recognition API", version="1.0",
              description="Розпізнавання стояння / ходьби / бігу за CSV акселерометра та гіроскопа: "
                          "статистичні правила (ЛР2), логістична регресія (ЛР3), MLP (ЛР4).",
              lifespan=lifespan)


def _cfg(request: Request) -> dict:
    m = request.app.state.meta
    return {"window_s": m["window"]["window_s"], "step_s": m["window"]["step_s"], "fs_hz": m["sensors"]["fs_hz"],
            "gap_factor": m["window"]["gap_factor"], "classes": m["classes"]}


def _require(request: Request, methods: list[str]):
    missing = [m for m in methods if m not in request.app.state.predictors]
    if missing:
        raise HTTPException(503, detail={"error": "model_unavailable", "methods": missing,
                                         "message": f"Модель недоступна: {', '.join(missing)}",
                                         "load_errors": {m: request.app.state.load_errors.get(m) for m in missing}})


async def _load(request: Request, file: UploadFile, need_labels: bool, for_eval: bool):
    content = await file.read()
    cfg = _cfg(request)
    try:
        df = PP.read_csv(content)
        df, warns = PP.validate(df, cfg, need_labels=need_labels)
        win = PP.make_windows(df, cfg, for_evaluation=for_eval)
    except PP.InputError as e:
        raise HTTPException(400, detail={"error": "invalid_input", "message": str(e)}) from e
    win.warnings = warns + win.warnings
    return win


def _response(win: PP.Windows, results: dict[str, list[dict]]) -> dict:
    windows = []
    for i, row in win.meta.iterrows():
        item = {k: row[k] for k in ["window_id", "participant_id", "session_id", "t_start", "t_end"]}
        if row["true_label"] is not None:
            item["true_label"] = row["true_label"]
        item["results"] = [results[m][i] for m in results]
        windows.append(item)
    return {"windows": windows, "accepted_windows": len(windows), "rejected_windows": win.rejected,
            "rejected_reasons": win.rejected_reasons, "warnings": win.warnings}


@app.get("/health")
def health(request: Request):
    p = request.app.state.predictors
    return {"status": "ok" if len(p) == len(METHODS) else "degraded",
            "methods": {m: {"available": m in p, "version": p[m].version if m in p else None,
                            "error": request.app.state.load_errors.get(m)} for m in METHODS},
            "window": request.app.state.meta["window"], "classes": request.app.state.meta["classes"]}


@app.post("/predict")
async def predict(request: Request, file: UploadFile = File(..., description="CSV з сенсорними даними"),
                  method: Literal["statistical", "ml", "mlp", "all"] = Form("all")):
    """Прогноз для кожного прийнятого вікна; label не потрібен."""
    methods = METHODS if method == "all" else [method]
    _require(request, methods)
    win = await _load(request, file, need_labels=False, for_eval=False)
    res = {m: run_method(request.app.state.predictors[m], win.blocks) for m in methods}
    return _response(win, res)


@app.post("/evaluate")
async def evaluate(request: Request, file: UploadFile = File(..., description="Розмічений CSV (стовпець label)")):
    """Запуск усіх трьох підходів на спільних вікнах розміченого набору + метрики й час."""
    _require(request, METHODS)
    win = await _load(request, file, need_labels=True, for_eval=True)
    preds = request.app.state.predictors
    res = {m: run_method(preds[m], win.blocks) for m in METHODS}
    out = _response(win, res)
    y_true = win.meta.true_label.tolist()
    classes = request.app.state.meta["classes"]
    out["metrics"] = {}
    for m in METHODS:
        mt = EV.metrics(y_true, [r["predicted_label"] for r in res[m]], classes)
        mt.update(EV.benchmark(preds[m], win.blocks))
        mt["model_version"] = preds[m].version
        out["metrics"][m] = mt
    return out
