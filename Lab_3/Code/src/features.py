"""
Лабораторна робота 3 — формування часових вікон і таблиці ознак.

Один рядок таблиці = одне вікно. Ознаки (мінімальний набір методички, 12 шт.):
    mean, std (ddof=0), RMS для ax, ay, az та модуля прискорення a = sqrt(ax²+ay²+az²).
Додатково (необов'язковий експеримент): ті самі статистики для gx, gy, gz та |g| — ще 12 ознак.
participant_id, session_id, label і номер вікна до X НЕ входять — це метадані.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

WINDOW_S, STEP_S = 3.0, 1.5
ACC_SIGNALS = ["ax", "ay", "az", "a"]
GYRO_SIGNALS = ["gx", "gy", "gz", "g"]
STATS = ["mean", "std", "rms"]
ACC_FEATURES = [f"{s}_{st}" for s in ACC_SIGNALS for st in STATS]          # 12 ознак
GYRO_FEATURES = [f"{s}_{st}" for s in GYRO_SIGNALS for st in STATS]        # +12 ознак
CLASSES = ["stand", "walk", "run"]
RENAME = {"acc_x": "ax", "acc_y": "ay", "acc_z": "az", "gyro_x": "gx", "gyro_y": "gy", "gyro_z": "gz"}


def add_magnitudes(df: pd.DataFrame) -> pd.DataFrame:
    df = df.rename(columns={k: v for k, v in RENAME.items() if k in df.columns}).copy()
    df["a"] = np.sqrt(df.ax ** 2 + df.ay ** 2 + df.az ** 2)
    df["g"] = np.sqrt(df.gx ** 2 + df.gy ** 2 + df.gz ** 2)
    return df


def window_features(block: dict[str, np.ndarray]) -> dict:
    out = {}
    for s, x in block.items():
        out[f"{s}_mean"] = float(x.mean())
        out[f"{s}_std"] = float(x.std(ddof=0))
        out[f"{s}_rms"] = float(np.sqrt(np.mean(x ** 2)))
    return out


def make_windows(df: pd.DataFrame, win_s: float = WINDOW_S, step_s: float = STEP_S, gap_factor: float = 3.0):
    """Вікна всередині кожної сесії; вікно не перетинає межу сесії чи розрив запису.

    Повертає (таблиця вікон, лічильники). Мітка вікна — activity, якщо вона однакова для всіх рядків;
    змішані вікна позначаються 'mixed' і відкладаються.
    """
    df = add_magnitudes(df)
    rows, info = [], {"windows": 0, "mixed_windows": 0, "gaps": 0, "tail_samples_dropped": 0}
    for (pid, sid), g in df.sort_values("timestamp").groupby(["participant_id", "session_id"], sort=False):
        ts = g.timestamp.to_numpy()
        dt = np.diff(ts) / 1e9
        fs = 1.0 / np.median(dt)
        n, step = int(round(win_s * fs)), int(round(step_s * fs))
        brk = np.concatenate([[0], np.cumsum(dt > gap_factor * np.median(dt))])
        info["gaps"] += int(brk[-1])
        sig = {s: g[s].to_numpy() for s in ACC_SIGNALS + GYRO_SIGNALS}
        lab = g["activity"].to_numpy()
        for b in np.unique(brk):
            idx = np.where(brk == b)[0]
            lo, hi = idx[0], idx[-1] + 1
            k = 0
            for s in range(lo, hi - n + 1, step):
                e = s + n
                labs = set(lab[s:e])
                label = lab[s] if len(labs) == 1 else "mixed"
                if label == "mixed":
                    info["mixed_windows"] += 1
                w = {"participant_id": pid, "session_id": sid, "window_id": f"{sid}_w{k:03d}", "label": label,
                     "t_start": (ts[s] - ts[0]) / 1e9, "t_end": (ts[e - 1] - ts[0]) / 1e9, "n_samples": n}
                w.update(window_features({c: sig[c][s:e] for c in sig}))
                rows.append(w)
                k += 1
            info["tail_samples_dropped"] += int((hi - lo - n) % step) if hi - lo >= n else hi - lo
    feats = pd.DataFrame(rows)
    info["windows"] = int(len(feats))
    info["fs_hz"] = float(fs)
    info["window_samples"], info["step_samples"] = n, step
    return feats, info
