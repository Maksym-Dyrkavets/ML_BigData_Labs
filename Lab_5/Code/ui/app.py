"""
Streamlit-інтерфейс для тестування сервісу (ЛР5). Усі обчислення — на сервері FastAPI;
UI лише надсилає HTTP-запити і показує результати. Графік сирого сигналу будується з завантаженого файла.

Запуск з кореня проєкту:  python -m streamlit run ui/app.py
"""
import io
import json
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import streamlit as st

API = os.environ.get("ACTIVITY_API", "http://127.0.0.1:8000")
TIMEOUT = 60
UA = {"stand": "стояння", "walk": "ходьба", "run": "біг", "unknown": "unknown", "invalid_input": "invalid_input"}
METHOD_UA = {"statistical": "статистичні правила (ЛР2)", "ml": "логістична регресія (ЛР3)", "mlp": "MLP (ЛР4)"}
C3 = ["#257de0", "#f47230", "#00b894"]

st.set_page_config(page_title="Розпізнавання активності", layout="wide")
st.title("Розпізнавання фізичної активності")
st.caption("FastAPI + Streamlit · статистичні правила, логістична регресія та MLP · вікно 3 с, крок 1,5 с")


def call(path, files=None, data=None, method="post"):
    try:
        r = requests.request(method, f"{API}{path}", files=files, data=data, timeout=TIMEOUT)
    except requests.exceptions.ConnectionError:
        st.error(f"API недоступний: не вдалося під'єднатися до {API}. Запустіть сервер командою "
                 "`python -m uvicorn api.main:app --host 127.0.0.1 --port 8000`.")
        return None
    except requests.exceptions.Timeout:
        st.error(f"Сервер не відповів за {TIMEOUT} с (timeout).")
        return None
    if r.status_code >= 400:
        det = r.json().get("detail", r.text) if r.headers.get("content-type", "").startswith("application/json") else r.text
        msg = det.get("message", det) if isinstance(det, dict) else det
        st.error(f"Помилка {r.status_code}: {msg}")
        return None
    return r.json()


with st.sidebar:
    st.subheader("Стан сервісу")
    h = call("/health", method="get")
    if h:
        st.success(f"API доступний ({h['status']})")
        for m, v in h["methods"].items():
            st.write(("✅ " if v["available"] else "❌ ") + f"**{m}** — {v['version']}")

up = st.file_uploader("Завантажте CSV (timestamp, ax, ay, az, gx, gy, gz, participant_id, session_id[, label])", type="csv")
if up is None:
    st.info("Оберіть файл для початку роботи.")
    st.stop()

raw = up.getvalue()
try:
    df = pd.read_csv(io.BytesIO(raw))
    st.write(f"**Файл:** {up.name} · рядків: {len(df)} · стовпців: {df.shape[1]}")
    st.dataframe(df.head(5), use_container_width=True)
except Exception as e:  # noqa: BLE001
    df = None
    st.error(f"Не вдалося прочитати файл для попереднього перегляду: {e}")

if df is not None and {"timestamp", "ax", "ay", "az", "session_id"} <= set(df.columns):
    sess = st.selectbox("Сесія для графіка", sorted(df.session_id.astype(str).unique()))
    g = df[df.session_id.astype(str) == sess]
    t = (pd.to_numeric(g.timestamp, errors="coerce") - pd.to_numeric(g.timestamp, errors="coerce").min()) / 1e9
    fig, ax = plt.subplots(figsize=(12, 2.6))
    for c, col in zip(["ax", "ay", "az"], C3):
        ax.plot(t, pd.to_numeric(g[c], errors="coerce"), lw=0.7, color=col, label=c)
    ax.set_xlabel("Час, с"); ax.set_ylabel("м/с²"); ax.legend(ncol=3, loc="upper right"); ax.grid(alpha=0.3)
    ax.set_title(f"ax, ay, az у часі — {sess}")
    st.pyplot(fig, use_container_width=True)

method = st.radio("Підхід", ["all", "statistical", "ml", "mlp"], horizontal=True,
                  format_func=lambda m: "усі три" if m == "all" else METHOD_UA[m])
c1, c2 = st.columns(2)
do_pred = c1.button("Розпізнати", type="primary", use_container_width=True)
do_eval = c2.button("Оцінити розмічений набір", use_container_width=True)

if do_pred:
    with st.spinner("Обробка на сервері…"):
        res = call("/predict", files={"file": (up.name, raw, "text/csv")}, data={"method": method})
    if res:
        st.session_state["pred"] = res; st.session_state.pop("eval", None)
if do_eval:
    with st.spinner("Оцінювання всіх трьох підходів…"):
        res = call("/evaluate", files={"file": (up.name, raw, "text/csv")})
    if res:
        st.session_state["eval"] = res; st.session_state.pop("pred", None)

res = st.session_state.get("eval") or st.session_state.get("pred")
if res:
    st.success(f"Прийнято вікон: {res['accepted_windows']} · відхилено: {res['rejected_windows']}"
               + (f" ({', '.join(f'{k}: {v}' for k, v in res['rejected_reasons'].items())})" if res["rejected_reasons"] else ""))
    for w in res["warnings"]:
        st.warning(w)
    rows = []
    for w in res["windows"]:
        r = {"window_id": w["window_id"], "session_id": w["session_id"], "t_start": w["t_start"], "t_end": w["t_end"]}
        if "true_label" in w:
            r["справжній"] = UA.get(w["true_label"], w["true_label"])
        for x in w["results"]:
            r[f"{x['method']}"] = UA.get(x["predicted_label"], x["predicted_label"])
            r[f"{x['method']} мс"] = x["processing_ms"]
        rows.append(r)
    table = pd.DataFrame(rows)
    st.subheader("Прогнози за вікнами")
    st.dataframe(table, use_container_width=True, height=300)
    d1, d2 = st.columns(2)
    d1.download_button("Завантажити CSV", table.to_csv(index=False).encode("utf-8-sig"), "predictions.csv", "text/csv")
    d2.download_button("Завантажити JSON", json.dumps(res, ensure_ascii=False, indent=1).encode("utf-8"), "response.json", "application/json")
    if "metrics" in res:
        st.subheader("Метрики на розміченому наборі")
        M = res["metrics"]
        summ = pd.DataFrame([{"підхід": METHOD_UA[m], "версія": v["model_version"], "вікон": v["n_windows"],
                              "accuracy": round(v["accuracy"], 4), "macro-F1": round(v["macro_f1"], 4),
                              "мс/вікно (медіана)": round(v["median_ms_per_window"], 4)} for m, v in M.items()])
        st.dataframe(summ, use_container_width=True, hide_index=True)
        cols = st.columns(3)
        for col, (m, v) in zip(cols, M.items()):
            cm = np.array(v["confusion_matrix"]["values"])
            fig, ax = plt.subplots(figsize=(4.2, 3.2))
            ax.imshow(cm, cmap="Blues")
            ax.set_xticks(range(cm.shape[1]), [UA[c] for c in v["confusion_matrix"]["cols_pred"]], rotation=30, fontsize=8)
            ax.set_yticks(range(cm.shape[0]), [UA[c] for c in v["confusion_matrix"]["rows_true"]], fontsize=8)
            for i in range(cm.shape[0]):
                for j in range(cm.shape[1]):
                    ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
            ax.set_title(METHOD_UA[m], fontsize=9); ax.set_xlabel("прогноз", fontsize=8); ax.set_ylabel("справжній", fontsize=8)
            col.pyplot(fig, use_container_width=True)
            pc = pd.DataFrame(v["per_class"]).T.round(4); pc.index = [UA[i] for i in pc.index]
            col.dataframe(pc, use_container_width=True)
    else:
        st.info("Файл оброблено в режимі прогнозу: метрики якості недоступні без правильних міток (label). "
                "Для метрик натисніть «Оцінити розмічений набір» з розміченим CSV.")
