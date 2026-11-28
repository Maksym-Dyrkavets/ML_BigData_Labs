"""
Лабораторна робота 1 — завантаження, об'єднання та розмітка записів Sensor Logger (iOS).

Кожен zip-архів = одна сесія запису і містить:
    Accelerometer.csv  — лінійне прискорення (без гравітації), м/с²
    Gravity.csv        — вектор гравітації, м/с²
    Gyroscope.csv      — кутова швидкість, рад/с
    Metadata.csv       — модель пристрою, версія iOS, частота тощо
Колонки сенсорних файлів: time (нс від епохи Unix), seconds_elapsed, z, y, x.

Сирі zip-файли НЕ змінюються: усі перетворення виконуються в пам'яті,
а результат зберігається окремо в data_processed/.
"""
from __future__ import annotations

import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Константи протоколу
# ---------------------------------------------------------------------------
PARTICIPANT = "P01"
ACTIVITY_UA = {"stand": "стояння", "walk": "ходьба", "run": "біг", "mixed": "змішаний", "transition": "перехід"}
POSITION = {
    "pocket": "ліва передня кишеня (екран до ноги, верх донизу)",
    "hand": "ліва рука",
}
STILL_STD = 0.15      # м/с²: поріг rolling std |a| для «нерухомого» стану
MOVE_STD = 0.5       # м/с²: поріг rolling std |a| для «руху»
STILL_MIN_S = 2.0    # мінімальна тривалість ділянки спокою, с
TRIM_S = 1.0          # додатковий відступ від меж активної ділянки, с
ROLL_S = 1.0          # вікно rolling std для пошуку спокою, с

SENSORS = {"Accelerometer": "acc", "Gravity": "grav", "Gyroscope": "gyro"}


# ---------------------------------------------------------------------------
# Читання одного архіву
# ---------------------------------------------------------------------------
def parse_session_name(zip_name: str) -> dict:
    """'P02_run_02-2026-11-28_13-50-37.zip' -> activity=run, rep=2.

    Префікс P0X у назві файлу — це номер сесії (учасник один, P01).
    """
    m = re.match(r"P\d+_([a-z]+)_(\d+)", zip_name)
    if not m:
        raise ValueError(f"Невідома назва файлу: {zip_name}")
    kind, rep = m.group(1), int(m.group(2))
    activity = "walk" if kind == "walkhand" else kind
    position = "hand" if kind == "walkhand" else "pocket"
    return dict(session_id=f"{PARTICIPANT}_{kind}_{rep:02d}", kind=kind, activity=activity,
                repetition=rep, position_code=position, device_position=POSITION[position])


def read_zip(path: Path) -> tuple[pd.DataFrame, dict]:
    """Повертає об'єднаний (за timestamp) DataFrame трьох сенсорів і метадані."""
    frames = {}
    with zipfile.ZipFile(path) as zf:
        meta = pd.read_csv(zf.open("Metadata.csv")).iloc[0].to_dict()
        for fname, prefix in SENSORS.items():
            d = pd.read_csv(zf.open(f"{fname}.csv"))
            d = d.rename(columns={"time": "timestamp", "x": f"{prefix}_x", "y": f"{prefix}_y", "z": f"{prefix}_z"})
            keep = ["timestamp", f"{prefix}_x", f"{prefix}_y", f"{prefix}_z"]
            if prefix == "acc":
                keep.insert(1, "seconds_elapsed")
            frames[prefix] = d[keep]
    n_raw = {k: len(v) for k, v in frames.items()}
    # Об'єднання за точною міткою часу: усі сенсори Sensor Logger мають спільний такт
    df = frames["acc"].merge(frames["gyro"], on="timestamp", how="inner").merge(frames["grav"], on="timestamp", how="inner")
    info = dict(file=path.name, device=meta.get("device name"), platform=meta.get("platform"),
                platform_version=str(meta.get("platform version")), app_version=str(meta.get("appVersion")),
                sample_rate_ms=str(meta.get("sampleRateMs")), timezone=meta.get("recording timezone"),
                standardisation=meta.get("standardisation"),
                rows_acc=n_raw["acc"], rows_gyro=n_raw["gyro"], rows_grav=n_raw["grav"], rows_merged=len(df))
    return df, info


# ---------------------------------------------------------------------------
# Пошук ділянок спокою та активної частини запису
# ---------------------------------------------------------------------------
def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Індекси [start, end) суцільних ділянок, де mask == True."""
    m = np.concatenate([[False], mask, [False]]).astype(int)
    d = np.diff(m)
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))


def still_segments(t: np.ndarray, a_mag: np.ndarray, fs: float) -> list[tuple[int, int]]:
    win = max(3, int(round(ROLL_S * fs)))
    rs = pd.Series(a_mag).rolling(win, center=True, min_periods=win // 3).std().to_numpy()
    runs = _runs(rs < STILL_STD)
    # короткі (< 1 с) «вибиті» фрагменти всередині спокою (переступання, поправлений одяг) об'єднуємо
    merged: list[list[int]] = []
    for s, e in runs:
        if merged and t[s] - t[merged[-1][1] - 1] < 1.0:
            merged[-1][1] = e
        else:
            merged.append([s, e])
    return [(s, e) for s, e in merged if t[e - 1] - t[s] >= STILL_MIN_S]


def active_bounds(kind: str, t: np.ndarray, a_mag: np.ndarray, fs: float) -> tuple[float, float, str]:
    """Межі (с) активної ділянки сесії за протоколом:
    рух руки -> спокій >= 5 с -> активність -> спокій -> рух руки.
    """
    st = still_segments(t, a_mag, fs)
    if not st:
        return t[0] + 5, t[-1] - 5, "fallback: ділянок спокою не знайдено, відрізано по 5 с"
    if kind == "stand":
        s, e = max(st, key=lambda r: t[r[1] - 1] - t[r[0]])
        return t[s] + TRIM_S, t[e - 1] - TRIM_S, "найдовша ділянка спокою"
    # рух: найдовша суцільна ділянка руху (rolling std |a| > MOVE_STD); паузи < 1,5 с усередині
    # не розривають ділянку. Рух руки на початку/в кінці відділений від неї спокоєм (>= 5 с).
    win = max(3, int(round(ROLL_S * fs)))
    rs = pd.Series(a_mag).rolling(win, center=True, min_periods=win // 3).std().to_numpy()
    merged: list[list[int]] = []
    for s, e in _runs(rs > MOVE_STD):
        if merged and t[s] - t[merged[-1][1] - 1] < 1.5:
            merged[-1][1] = e
        else:
            merged.append([s, e])
    s, e = max(merged, key=lambda r: t[r[1] - 1] - t[r[0]])
    return t[s] + TRIM_S, t[e - 1] - TRIM_S, "найдовша суцільна ділянка руху"


# ---------------------------------------------------------------------------
# Розмітка змішаної сесії (стояння -> ходьба -> біг -> ходьба -> стояння)
# ---------------------------------------------------------------------------
def label_mixed(df: pd.DataFrame, fs: float, run_thr: float, trans_s: float = 1.5) -> tuple[pd.Series, dict]:
    t = df["t"].to_numpy()
    a = df["acc_mag"].to_numpy()
    st = still_segments(t, a, fs)
    head, tail = st[0], st[-1]
    lab = np.array(["handling"] * len(df), dtype=object)
    lab[head[0]:head[1]] = "stand"
    lab[tail[0]:tail[1]] = "stand"
    move = np.arange(head[1], tail[0])
    # Біг виділяється за rolling std |a| у вікні 2 с (поріг — між медіанами ходьби та бігу)
    win = int(round(2 * fs))
    rs = pd.Series(a).rolling(win, center=True, min_periods=win // 2).std().to_numpy()
    is_run = np.zeros(len(df), bool)
    is_run[move] = rs[move] > run_thr
    runs = _runs(is_run)
    r0, r1 = max(runs, key=lambda r: r[1] - r[0])
    lab[move] = "walk"
    lab[r0:r1] = "run"
    bounds = {"stand→walk": t[head[1] - 1], "walk→run": t[r0], "run→walk": t[r1 - 1], "walk→stand": t[tail[0]]}
    for b in bounds.values():
        lab[(t > b - trans_s) & (t < b + trans_s)] = "transition"
    # рух руки до першого спокою та після останнього
    lab[: head[0]] = "handling"
    lab[tail[1]:] = "handling"
    return pd.Series(lab, index=df.index), {k: round(float(v), 2) for k, v in bounds.items()}


# ---------------------------------------------------------------------------
# Головна функція: усі сесії -> повний датасет + метадані
# ---------------------------------------------------------------------------
def build_dataset(raw_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    parts, metas = [], []
    for z in sorted(raw_dir.glob("*.zip")):
        name = parse_session_name(z.name)
        df, info = read_zip(z)
        df = df.sort_values("timestamp").reset_index(drop=True)
        df["t"] = (df["timestamp"] - df["timestamp"].iloc[0]) / 1e9
        df["acc_mag"] = np.sqrt(df.acc_x ** 2 + df.acc_y ** 2 + df.acc_z ** 2)
        df["gyro_mag"] = np.sqrt(df.gyro_x ** 2 + df.gyro_y ** 2 + df.gyro_z ** 2)
        df["accg_mag"] = np.sqrt((df.acc_x + df.grav_x) ** 2 + (df.acc_y + df.grav_y) ** 2 + (df.acc_z + df.grav_z) ** 2)
        fs = 1 / np.median(np.diff(df["t"]))
        for k, v in name.items():
            if k != "kind":
                df[k] = v
        df["participant_id"] = PARTICIPANT
        df["session_kind"] = name["kind"]
        meta = {**name, **info, "fs_hz": round(fs, 3), "duration_raw_s": round(df.t.iloc[-1], 2)}
        if name["kind"] == "mixed":
            df["segment"] = "pending"   # розмічається пізніше, коли відомий поріг біг/ходьба
            meta.update(active_start_s=np.nan, active_end_s=np.nan, rule="розмітка фаз за енергією сигналу")
        else:
            s, e, rule = active_bounds(name["kind"], df.t.to_numpy(), df.acc_mag.to_numpy(), fs)
            df["segment"] = np.where((df.t >= s) & (df.t <= e), "active", "edge")
            meta.update(active_start_s=round(s, 2), active_end_s=round(e, 2), rule=rule)
        meta["active_duration_s"] = round(meta["active_end_s"] - meta["active_start_s"], 2) if name["kind"] != "mixed" else np.nan
        parts.append(df)
        metas.append(meta)
    full = pd.concat(parts, ignore_index=True)
    meta = pd.DataFrame(metas)

    # поріг біг/ходьба для змішаної сесії: середина між медіанами rolling std у чистих сесіях
    clean = full[(full.segment == "active") & (full.position_code == "pocket")]
    med = {}
    for act in ("walk", "run"):
        vals = []
        for _, g in clean[clean.activity == act].groupby("session_id"):
            vals.append(g.acc_mag.rolling(100, min_periods=50).std().median())
        med[act] = float(np.median(vals))
    run_thr = (med["walk"] + med["run"]) / 2
    mixed_bounds = {}
    for sid, g in full[full.session_kind == "mixed"].groupby("session_id"):
        fs = 1 / np.median(np.diff(g["t"]))
        lab, bounds = label_mixed(g, fs, run_thr)
        full.loc[g.index, "activity"] = np.where(lab.isin(["stand", "walk", "run"]), lab, full.loc[g.index, "activity"])
        full.loc[g.index, "segment"] = np.where(lab.isin(["stand", "walk", "run"]), "active", lab)
        full.loc[g.index, "phase"] = lab
        mixed_bounds[sid] = bounds
    extra = {"run_threshold_std": round(run_thr, 3), "walk_median_std": round(med["walk"], 3),
             "run_median_std": round(med["run"], 3), "mixed_bounds": mixed_bounds}
    return full, meta, extra


COLUMNS_OUT = ["timestamp", "time_iso", "t", "acc_x", "acc_y", "acc_z", "gyro_x", "gyro_y", "gyro_z",
               "grav_x", "grav_y", "grav_z", "acc_mag", "gyro_mag", "accg_mag",
               "activity", "participant_id", "session_id", "session_kind", "device_position", "position_code", "segment"]


def finalize(full: pd.DataFrame) -> pd.DataFrame:
    full = full.copy()
    full["time_iso"] = pd.to_datetime(full["timestamp"], unit="ns", utc=True).dt.strftime("%Y-%m-%dT%H:%M:%S.%f").str[:-3] + "Z"
    return full[COLUMNS_OUT]
