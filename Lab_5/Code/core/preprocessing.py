"""
Перевірка CSV, формування вікон і розрахунок ознак (спільні для всіх трьох підходів).

Формат CSV: timestamp (нс від епохи Unix), ax, ay, az (лінійне прискорення, м/с²),
gx, gy, gz (кутова швидкість, рад/с), participant_id, session_id; label — лише для оцінювання.
Роздільник — кома. Старі файли ЛР1 (acc_x…, gyro_x…, activity) перетворюються автоматично.
"""
from __future__ import annotations

import io
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

REQUIRED = ["timestamp", "ax", "ay", "az", "gx", "gy", "gz", "participant_id", "session_id"]
NUMERIC = ["timestamp", "ax", "ay", "az", "gx", "gy", "gz"]
LEGACY = {"acc_x": "ax", "acc_y": "ay", "acc_z": "az", "gyro_x": "gx", "gyro_y": "gy", "gyro_z": "gz", "activity": "label"}
ML_FEATURES = ["ax_mean", "ax_std", "ax_rms", "ay_mean", "ay_std", "ay_rms",
               "az_mean", "az_std", "az_rms", "a_mean", "a_std", "a_rms"]


class InputError(ValueError):
    """Помилка вхідних даних — повертається клієнту як 4xx."""


@dataclass
class Windows:
    meta: pd.DataFrame                     # window_id, participant_id, session_id, t_start, t_end, true_label
    blocks: list[dict[str, np.ndarray]]    # сирі сигнали кожного вікна (ax..gz, a, g)
    rejected: int = 0
    rejected_reasons: dict = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


def read_csv(content: bytes) -> pd.DataFrame:
    if not content or not content.strip():
        raise InputError("Порожній файл: CSV не містить даних.")
    try:
        df = pd.read_csv(io.BytesIO(content))
    except Exception as e:  # noqa: BLE001
        raise InputError(f"Не вдалося прочитати CSV: {e}") from e
    if df.empty:
        raise InputError("CSV містить лише заголовок без жодного рядка даних.")
    return df.rename(columns={k: v for k, v in LEGACY.items() if k in df.columns and v not in df.columns})


def validate(df: pd.DataFrame, cfg: dict, need_labels: bool = False) -> tuple[pd.DataFrame, list[str]]:
    """Перевіряє стовпці, числові скінченні значення, порядок часу, достатню довжину."""
    warnings = []
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise InputError(f"Відсутні обов'язкові стовпці: {', '.join(missing)}.")
    for c in NUMERIC:
        v = pd.to_numeric(df[c], errors="coerce")
        bad = v.isna() | ~np.isfinite(v)
        if bad.any():
            raise InputError(f"Стовпець {c} містить нечислові або нескінченні значення (рядків: {int(bad.sum())}, "
                             f"перший — рядок {int(np.where(bad)[0][0]) + 2} файлу).")
        df[c] = v
    df["timestamp"] = df["timestamp"].astype("int64")
    df["participant_id"] = df["participant_id"].astype(str)
    df["session_id"] = df["session_id"].astype(str)
    if need_labels:
        if "label" not in df.columns or df["label"].isna().all():
            raise InputError("Для оцінювання потрібен стовпець label з правильними мітками.")
        unknown = sorted(set(df["label"].dropna().astype(str)) - set(cfg["classes"]) - {"transition", "mixed"})
        if unknown:
            raise InputError(f"Невідомі класи в label: {unknown}. Допустимі: {cfg['classes']}.")
        if df["label"].isna().any():
            raise InputError(f"Стовпець label має пропуски ({int(df['label'].isna().sum())} рядків).")
    # порядок часу і дублікати — правила як у попередній підготовці
    unsorted = sum(int((np.diff(g.timestamp.to_numpy()) < 0).any()) for _, g in df.groupby(["participant_id", "session_id"]))
    if unsorted:
        warnings.append(f"Записи {unsorted} сесій були не впорядковані за часом — відсортовано.")
    df = df.sort_values(["participant_id", "session_id", "timestamp"])
    dup = df.duplicated(["participant_id", "session_id", "timestamp"])
    if dup.any():
        warnings.append(f"Видалено технічних дублікатів міток часу: {int(dup.sum())}.")
        df = df[~dup]
    n_need = int(round(cfg["window_s"] * cfg["fs_hz"]))
    sizes = df.groupby(["participant_id", "session_id"]).size()
    if (sizes < n_need).all():
        raise InputError(f"Занадто коротка сесія: потрібно щонайменше {n_need} вимірювань ({cfg['window_s']} с при "
                         f"{cfg['fs_hz']:.1f} Гц), найдовша сесія має {int(sizes.max())}.")
    short = sizes[sizes < n_need]
    if len(short):
        warnings.append(f"Сесії, коротші за одне вікно, пропущено: {', '.join(map(str, short.index.get_level_values(1)))}.")
    return df.reset_index(drop=True), warnings


def make_windows(df: pd.DataFrame, cfg: dict, for_evaluation: bool = False) -> Windows:
    """Однакові вікна для всіх підходів: межа сесії = (participant_id, session_id); розриви не перетинаються.

    Для оцінювання вікна зі змішаними або невідомими мітками відхиляються за єдиним правилом.
    """
    df = df.copy()
    df["a"] = np.sqrt(df.ax ** 2 + df.ay ** 2 + df.az ** 2)
    df["g"] = np.sqrt(df.gx ** 2 + df.gy ** 2 + df.gz ** 2)
    has_label = "label" in df.columns
    rows, blocks, rejected, reasons, warns = [], [], 0, {}, []
    for (pid, sid), g in df.groupby(["participant_id", "session_id"], sort=False):
        ts = g.timestamp.to_numpy()
        dt = np.diff(ts) / 1e9
        if len(ts) < 2:
            continue
        fs = 1.0 / np.median(dt)
        if abs(fs - cfg["fs_hz"]) / cfg["fs_hz"] > 0.1:
            warns.append(f"Сесія {sid}: фактична частота {fs:.1f} Гц відрізняється від очікуваної {cfg['fs_hz']:.1f} Гц.")
        n = int(round(cfg["window_s"] * fs)); step = int(round(cfg["step_s"] * fs))
        brk = np.concatenate([[0], np.cumsum(dt > cfg["gap_factor"] * np.median(dt))])
        if brk[-1]:
            warns.append(f"Сесія {sid}: знайдено розривів запису — {int(brk[-1])}; вікна їх не перетинають.")
        sig = {c: g[c].to_numpy() for c in ["ax", "ay", "az", "gx", "gy", "gz", "a", "g"]}
        lab = g["label"].astype(str).to_numpy() if has_label else None
        k = 0
        for b in np.unique(brk):
            idx = np.where(brk == b)[0]
            lo, hi = idx[0], idx[-1] + 1
            for s in range(lo, hi - n + 1, step):
                e = s + n
                true = None
                if has_label:
                    labs = set(lab[s:e])
                    true = lab[s] if len(labs) == 1 and lab[s] in cfg["classes"] else "mixed"
                    if for_evaluation and true == "mixed":
                        rejected += 1
                        reasons["змішані або перехідні мітки"] = reasons.get("змішані або перехідні мітки", 0) + 1
                        k += 1
                        continue
                rows.append(dict(window_id=f"{sid}_w{k:03d}", participant_id=pid, session_id=sid,
                                 t_start=round((ts[s] - ts[0]) / 1e9, 3), t_end=round((ts[e - 1] - ts[0]) / 1e9, 3),
                                 true_label=true))
                blocks.append({c: v[s:e] for c, v in sig.items()})
                k += 1
            tail = (hi - lo - n) % step if hi - lo >= n else hi - lo
            if tail:
                reasons["неповний хвіст сесії (вимірювань)"] = reasons.get("неповний хвіст сесії (вимірювань)", 0) + int(tail)
    meta = pd.DataFrame(rows, columns=["window_id", "participant_id", "session_id", "t_start", "t_end", "true_label"])
    if meta.empty:
        raise InputError("Не сформовано жодного валідного вікна: " +
                         ("усі вікна мають змішані мітки." if rejected else "сесії закороткі або переривчасті."))
    return Windows(meta, blocks, rejected, reasons, warns)


# ---------------------------------------------------------------------------
# Ознаки
# ---------------------------------------------------------------------------
def ml_features(block: dict[str, np.ndarray]) -> np.ndarray:
    """12 ознак ЛР3 у фіксованому порядку: mean, std (ddof=0), RMS для ax, ay, az, |a|."""
    out = []
    for s in ["ax", "ay", "az", "a"]:
        x = block[s]
        out += [x.mean(), x.std(ddof=0), np.sqrt(np.mean(x ** 2))]
    return np.asarray(out, dtype=np.float64)


def rule_features(block: dict[str, np.ndarray]) -> dict:
    """Ознаки статистичних правил ЛР2 з того самого вікна."""
    a, g = block["a"], block["g"]
    q75, q25 = np.percentile(a, [75, 25])
    valid = bool(all(np.isfinite(v).all() for v in block.values()))
    return {"a_iqr": float(q75 - q25), "a_mean": float(a.mean()), "g_mean": float(g.mean()), "valid": valid}
