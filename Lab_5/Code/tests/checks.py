"""
Перевірки завершеного застосунку (крок 11). Кожна перевірка повертає
(сценарій, очікувано, фактично, пройдено). Використовуються в tests/test_service.py (pytest)
і в run_checks.py (таблиця «сценарій — очікувано — фактично»).
"""
from __future__ import annotations

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from api.main import app  # noqa: E402
from core import evaluation as EV  # noqa: E402
from core import preprocessing as PP  # noqa: E402
from core.predictors import METHODS, load_all  # noqa: E402

DATA = ROOT / "data"
LABS = ROOT.parents[1]
TOL = 1e-6


def _post(c, path, fname, method=None):
    data = {"method": method} if method else None
    with open(fname, "rb") as fh:
        return c.post(path, files={"file": (Path(fname).name, fh, "text/csv")}, data=data)


def _local(fname, cfg, evaluation=False):
    df = PP.read_csv(Path(fname).read_bytes())
    df, _ = PP.validate(df, cfg, need_labels=evaluation)
    return PP.make_windows(df, cfg, for_evaluation=evaluation)


def run_all() -> list[tuple]:
    out = []
    with TestClient(app) as c:
        st = app.state
        cfg = {"window_s": st.meta["window"]["window_s"], "step_s": st.meta["window"]["step_s"], "fs_hz": st.meta["sensors"]["fs_hz"],
               "gap_factor": st.meta["window"]["gap_factor"], "classes": st.meta["classes"]}
        preds = st.predictors

        # 1. Контрольне вікно: локальна функція == API для кожного підходу, числові виходи близькі
        api = _post(c, "/predict", DATA / "test_unlabeled.csv", "all").json()
        win = _local(DATA / "test_unlabeled.csv", cfg)
        i = 40
        w_api = api["windows"][i]
        for r in w_api["results"]:
            lab, sc = preds[r["method"]].predict_one(preds[r["method"]].prepare(win.blocks[i]))
            diff = 0.0 if sc is None else max(abs(sc[k] - r["scores"][k]) for k in sc)
            ok = lab == r["predicted_label"] and diff < TOL
            out.append((f"Контрольне вікно {w_api['window_id']}: локальна функція vs API ({r['method']})",
                        f"однаковий клас, |Δ оцінок| < {TOL:g}", f"{lab} = {r['predicted_label']}, |Δ| = {diff:.1e}", ok))

        # 2. Режим одного методу і all дають однаковий прогноз
        same = True
        for m in METHODS:
            single = _post(c, "/predict", DATA / "test_unlabeled.csv", m).json()
            a = [w["results"][0]["predicted_label"] for w in single["windows"]]
            b = [next(x for x in w["results"] if x["method"] == m)["predicted_label"] for w in api["windows"]]
            same &= a == b
        out.append(("Режим одного методу vs all (усі вікна test)", "прогнози збігаються для кожного методу",
                    "збігаються" if same else "розбіжність", same))

        # 3. CSV без label -> прогнози; /evaluate пояснює відсутність міток
        out.append(("CSV без label -> POST /predict", "200, прогноз для кожного вікна",
                    f"{200 if api['accepted_windows'] else 'помилка'}, вікон: {api['accepted_windows']}", api["accepted_windows"] > 0))
        r = _post(c, "/evaluate", DATA / "test_unlabeled.csv")
        out.append(("CSV без label -> POST /evaluate", "400 з поясненням про відсутність міток",
                    f"{r.status_code}: {r.json()['detail']['message']}", r.status_code == 400 and "label" in r.json()["detail"]["message"]))

        # 4. Некоректні файли
        for f, exp in [("empty", "порожній"), ("missing_ax", "ax"), ("non_numeric", "нечислові"), ("too_short", "коротка")]:
            r = _post(c, "/predict", DATA / "bad" / f"{f}.csv", "all")
            msg = r.json()["detail"]["message"]
            out.append((f"Некоректний CSV: {f}.csv", f"400, повідомлення містить «{exp}»", f"{r.status_code}: {msg}",
                        r.status_code == 400 and exp.lower() in msg.lower()))
        r = _post(c, "/evaluate", DATA / "bad" / "unknown_label.csv")
        out.append(("Невідомий клас у label (/evaluate)", "400 з переліком невідомих класів",
                    f"{r.status_code}: {r.json()['detail']['message']}", r.status_code == 400))
        r = _post(c, "/predict", DATA / "test_unlabeled.csv", "knn")
        out.append(("Невідомий method = knn", "422 (помилка валідації параметра)", f"{r.status_code}", r.status_code == 422))

        # 5. Розмічений test: однакові window_id і кількість вікон; метрики == прямий виклик
        ev = _post(c, "/evaluate", DATA / "test_labeled.csv").json()
        ids = {m: [w["window_id"] for w in ev["windows"]] for m in METHODS}
        ns = {m: ev["metrics"][m]["n_windows"] for m in METHODS}
        out.append(("Розмічений test: window_id і кількість вікон", "однакові для всіх трьох підходів",
                    f"вікон: {ns}", len(set(ns.values())) == 1 and all(ids[m] == ids[METHODS[0]] for m in METHODS)))
        winl = _local(DATA / "test_labeled.csv", cfg, evaluation=True)
        okm = True
        for m in METHODS:
            yp = [preds[m].predict_one(preds[m].prepare(b))[0] for b in winl.blocks]
            mt = EV.metrics(winl.meta.true_label.tolist(), yp, cfg["classes"])
            okm &= abs(mt["macro_f1"] - ev["metrics"][m]["macro_f1"]) < 1e-12 and mt["confusion_matrix"] == ev["metrics"][m]["confusion_matrix"]
        out.append(("Метрики /evaluate vs прямий виклик core.evaluation", "однакові accuracy, macro-F1, матриці", "однакові" if okm else "різні", okm))

        # 6. Інтеграція не змінила прогноз: сервіс vs збережені результати ЛР2–ЛР4
        lab3 = pd.read_csv(LABS / "Lab_3" / "Code" / "data" / "features.csv")
        lab3 = lab3[lab3.split == "test"].set_index("window_id")
        svc = {w["window_id"]: {x["method"]: x for x in w["results"]} for w in ev["windows"]}
        common = [w for w in svc if w in lab3.index]
        m3 = joblib.load(LABS / "Lab_3" / "Code" / "artifacts" / "model.joblib")
        p3 = dict(zip(common, m3.predict(lab3.loc[common, PP.ML_FEATURES].to_numpy())))
        X_svc = np.array([PP.ml_features(b) for b in winl.blocks])
        fdiff = float(np.abs(X_svc - lab3.loc[winl.meta.window_id, PP.ML_FEATURES].to_numpy()).max())
        ok3 = all(svc[w]["ml"]["predicted_label"] == p3[w] for w in common)
        out.append(("ML: сервіс vs локальна модель ЛР3 на features.csv ЛР3", f"ті самі {len(lab3)} вікон, ознаки й класи",
                    f"вікон: {len(common)}, max |Δ ознак| = {fdiff:.1e}, класи збігаються: {ok3}", ok3 and len(common) == len(lab3) and fdiff < 1e-9))
        sys.path.insert(0, str(LABS / "Lab_4" / "Code" / "src"))
        import mlp as M4  # noqa: E402
        mdl, scl, meta4 = M4.load_artifacts(LABS / "Lab_4" / "Code" / "artifacts")
        _, pr4, c4 = M4.predict_raw(mdl, scl, lab3.loc[common, PP.ML_FEATURES].to_numpy())
        d4 = max(abs(pr4[k][meta4["classes"].index(cl)] - svc[w]["mlp"]["scores"][cl]) for k, w in enumerate(common) for cl in meta4["classes"])
        ok4 = all(meta4["classes"][c4[k]] == svc[w]["mlp"]["predicted_label"] for k, w in enumerate(common))
        out.append(("MLP: сервіс vs локальна модель ЛР4", "однакові класи, |Δ softmax| < 1e-5",
                    f"класи збігаються: {ok4}, max |Δ| = {d4:.1e}", ok4 and d4 < 1e-5))
        lab2 = pd.read_csv(LABS / "Lab_2" / "Code" / "data" / "predictions_test.csv")
        lab2["wid"] = lab2.window_id.str.replace("_b0_", "_", regex=False)
        p2 = dict(zip(lab2.wid, lab2.predicted_activity))
        ok2 = all(svc[w]["statistical"]["predicted_label"] == p2[w] for w in svc)
        out.append(("Статистичні правила: сервіс vs програма ЛР2 (predictions_test.csv)", f"ті самі {len(lab2)} вікон і класи",
                    f"вікон: {len(svc)} / {len(lab2)}, класи збігаються: {ok2}", ok2 and len(svc) == len(lab2)))

        # 7. Недоступна модель -> 503
        saved = st.predictors.pop("mlp")
        r = _post(c, "/predict", DATA / "test_unlabeled.csv", "mlp")
        st.predictors["mlp"] = saved
        out.append(("Модель mlp недоступна", "503 model_unavailable", f"{r.status_code}: {r.json()['detail']['message']}", r.status_code == 503))
        control = (w_api["window_id"], [x["predicted_label"] for x in w_api["results"]], [x["scores"] for x in w_api["results"]])

    # 8. Після перезапуску моделі завантажуються, контрольний прогноз відтворюється
    with TestClient(app) as c2:
        api2 = _post(c2, "/predict", DATA / "test_unlabeled.csv", "all").json()
        w2 = api2["windows"][i]
        same_lab = [x["predicted_label"] for x in w2["results"]] == control[1]
        d = max((abs(a[k] - b[k]) for a, b in zip([x["scores"] for x in w2["results"]], control[2]) if a for k in a), default=0)
        out.append(("Перезапуск сервісу: повторне завантаження моделей", "контрольний прогноз відтворюється",
                    f"{w2['window_id']}: класи збігаються = {same_lab}, max |Δ| = {d:.1e}", same_lab and d < TOL and c2.get('/health').json()['status'] == 'ok'))
    return out
