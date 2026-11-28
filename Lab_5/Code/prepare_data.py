"""
Підготовка демонстраційних CSV та metadata.json для сервісу ЛР5.

Правило перетворення старих файлів ЛР1 у формат сервісу:
    acc_x/acc_y/acc_z -> ax/ay/az, gyro_x/gyro_y/gyro_z -> gx/gy/gz, activity -> label;
    беруться лише рядки активних ділянок (segment = active або transition), рух руки відкидається;
    рядки перехідних ділянок отримують label = transition.
"""
import json
import platform
import shutil
from pathlib import Path

import fastapi
import joblib
import numpy as np
import pandas as pd
import sklearn
import streamlit
import torch

ROOT = Path(__file__).resolve().parent
LABS = ROOT.parents[1]
DATA, ART = ROOT / "data", ROOT / "artifacts"
(DATA / "bad").mkdir(parents=True, exist_ok=True)

full = pd.read_csv(LABS / "Lab_1" / "Code" / "data_processed" / "dataset_full.csv")
full = full[full.segment.isin(["active", "transition"])].copy()
full["label"] = np.where(full.segment == "transition", "transition", full.activity)
full = full.rename(columns={"acc_x": "ax", "acc_y": "ay", "acc_z": "az", "gyro_x": "gx", "gyro_y": "gy", "gyro_z": "gz"})
COLS = ["timestamp", "ax", "ay", "az", "gx", "gy", "gz", "participant_id", "session_id"]

split = pd.read_csv(LABS / "Lab_3" / "Code" / "data" / "split.csv")
split.to_csv(DATA / "split.csv", index=False)
test_ids = split.loc[split.split == "test", "session_id"].tolist()

test = full[full.session_id.isin(test_ids)]
test[COLS + ["label"]].to_csv(DATA / "test_labeled.csv", index=False)          # спільний test (сесії 05)
test[COLS].to_csv(DATA / "test_unlabeled.csv", index=False)                    # той самий test без міток
mixed = full[full.session_kind == "mixed"]
mixed[COLS + ["label"]].to_csv(DATA / "mixed_labeled.csv", index=False)       # переходи стояння-ходьба-біг
mixed[COLS].to_csv(DATA / "demo_unlabeled.csv", index=False)                   # демо без міток

# Некоректні файли для перевірки обробки помилок
(DATA / "bad" / "empty.csv").write_text("", encoding="utf-8")
test[COLS].drop(columns="ax").head(500).to_csv(DATA / "bad" / "missing_ax.csv", index=False)
nn = test[COLS].head(500).astype({"ay": object}); nn.iloc[10, nn.columns.get_loc("ay")] = "abc"
nn.to_csv(DATA / "bad" / "non_numeric.csv", index=False)
test[COLS].head(100).to_csv(DATA / "bad" / "too_short.csv", index=False)
tl = test[COLS + ["label"]].head(600).copy(); tl.loc[tl.index[:50], "label"] = "jumping"
tl.to_csv(DATA / "bad" / "unknown_label.csv", index=False)

fs = float(1e9 / np.median(np.diff(test[test.session_id == test_ids[0]].timestamp)))
rules = json.loads((ART / "statistical_rules.json").read_text(encoding="utf-8"))
ml_meta = json.loads((ART / "ml_meta.json").read_text(encoding="utf-8"))
mlp_meta = json.loads((ART / "mlp_meta.json").read_text(encoding="utf-8"))
meta = {
    "models": {
        "statistical": {"source": "ЛР2", "file": "statistical_rules.json", "window_s": rules["window_s"],
                        "thresholds": rules["thresholds"], "fitted_on": "сесії 01–04 (development ЛР2)"},
        "ml": {"source": "ЛР3", "file": "ml_model.joblib", "model": ml_meta["model"], "params": ml_meta["params"],
               "fitted_on": "train (групи 1–3)"},
        "mlp": {"source": "ЛР4", "file": "mlp_state_dict.pt + mlp_scaler.joblib", "framework": "PyTorch",
                "architecture": mlp_meta["architecture"], "best_epoch": mlp_meta["training"]["best_epoch"],
                "fitted_on": "train (групи 1–3)"},
    },
    "sensors": {"channels": ["ax", "ay", "az", "gx", "gy", "gz"], "units": {"acc": "м/с²", "gyro": "рад/с", "timestamp": "нс від епохи Unix"},
                "acceleration_type": "лінійне (без гравітації)", "fs_hz": round(fs, 3), "fs_declared_hz": 50,
                "device": "iPhone 13 Pro, Sensor Logger", "position": "ліва передня кишеня"},
    "window": {"window_s": 3.0, "step_s": 1.5, "gap_factor": 3.0, "session_key": ["participant_id", "session_id"]},
    "features_ml": ml_meta["feature_order"],
    "features_statistical": sorted(set(rules["rest_features"] + rules["move_features"])),
    "classes": ["stand", "walk", "run"],
    "csv": {"separator": ",", "required": COLS, "label_for_evaluation": "label"},
    "versions": {"python": platform.python_version(), "fastapi": fastapi.__version__, "streamlit": streamlit.__version__,
                 "scikit_learn": sklearn.__version__, "torch": torch.__version__, "numpy": np.__version__,
                 "pandas": pd.__version__, "joblib": joblib.__version__},
}
(ART / "metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
print("test:", test.session_id.unique(), len(test), "| mixed:", len(mixed), "| fs:", round(fs, 3))
